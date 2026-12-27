"""Partial sequence-parallel prefill (profile field `psp`): which pieces a prefill step runs.

Every DP group with prefill work runs one piece of its own request with the least prompt left (shortest first). Every
group without prefill work helps one request of another group: a request with h helpers prefills its next
<= (h + 1) x prefill_chunk tokens, as h + 1 contiguous pieces, the owner group's first, then the helpers' in the order
they joined. A request older than `psp_age_s` goes before every younger one, oldest admission first, so a long prompt
cannot starve behind short ones.

A helper group holds a local ring of the request (`Request.sp_rings`) that covers the step's whole window. It keeps
helping the same request while it can. A helper that joins at position > 0 first gets the owner's window through one
"lsync" KV op per request and step (every helper that joins in the step is in that op). The drafter's rings stay in the
owner's group: it writes the context of all pieces from the all-gathered rows, so a joining group has none to copy.

Local pages: a helper needs a free ring + the step's window, and the owner's group the pages by which its own window
grows. Helper rings hold no reservation. Admission counts them as free and a request placed in a group ends that
group's helping, so own work never waits for a helper.
"""

from __future__ import annotations

from merlin.serving.ergo.neuron.engine.batch import PAGE_TOKENS as PAGE, RING_PAGES, SeqRows, window_first_page

# A request takes one more helper only if at least this many tokens lie beyond its current pieces' full chunks. With 4,
# every piece of a 1,024-token chunk that is shared has at least 514 rows, so its local window always falls into the
# bucket that the warm-up compiled for steps that also hold a one-row piece.
MIN_SPILL = 4


def helper_pages(sched, g: int) -> int:
    """Local pages of group g that hold other groups' requests: free for admission (`detach`)."""
    return sum(len(r.sp_rings.get(g, ())) for r in sched.reqs.values() if r.group != g)


def drop(sched, r, g: int) -> None:
    """Group g stops helping r. A step that is built again after a preemption may still hold the copy into this ring:
    it goes too, or it would write into pages that have a new owner."""
    for p in r.sp_rings.pop(g).values():
        sched.kv[g].decref_l(p)
    ops = []
    for rid, (kind, src, moves) in sched.lsync_ops:
        if rid == r.rid:
            moves = {d: m for d, m in moves.items() if d != g}
        if moves:
            ops.append((rid, (kind, src, moves)))
    sched.lsync_ops = ops


def detach(sched, g: int) -> None:
    """Own work first: group g stops helping. No step is in flight here: schedule_ahead declines while any request
    prefills, and only prefilling requests have helpers."""
    for r in list(sched.reqs.values()):
        if g in r.sp_rings and r.group != g:
            drop(sched, r, g)
            sched.stats["psp_detach_admit"] = sched.stats.get("psp_detach_admit", 0) + 1


def _assign(sched, pre: list) -> list:
    """-> [(request, its helper groups)], one request per group with prefill work."""
    C, G = sched.prof.prefill_chunk, sched.groups
    age_s, now = sched.prof.psp_age_s, sched._clock()
    helpers: dict = {}

    def key(r):
        if age_s > 0 and now - r.t_add > age_s:
            return (0, r.admit_no, 0)
        return (1, r.L - r.pos - C * len(helpers.get(r.rid, ())), r.admit_no)

    def room(g: int) -> int:
        return sched.kv[g].available_l() - sched.out_l[g]

    def can_help(g: int, r) -> bool:
        h = len(helpers[r.rid])
        return (r.L - r.pos - C * (1 + h) >= MIN_SPILL
                and room(g) >= RING_PAGES + -(-(h + 2) * C // PAGE) + 1
                and room(r.group) >= (h + 1) * -(-C // PAGE))

    own = [min(rs, key=key) for rs in pre if rs]
    helpers.update({r.rid: [] for r in own})
    idle = [g for g in range(G) if not pre[g]]
    for r in own:  # a helper stays with its request: no new ring copy
        for g in r.sp_rings:
            if g in idle and can_help(g, r):
                helpers[r.rid].append(g)
                idle.remove(g)
    for g in idle:
        cands = [r for r in own if can_help(g, r)]
        if cands:
            helpers[min(cands, key=key).rid].append(g)
    return [(r, helpers[r.rid]) for r in own]


def _join(sched, r, joins: list) -> None:
    """New helper rings for r; at position > 0 they start as copies of the owner's window. All or nothing: a pool that
    runs out leaves no ring without its copy behind for the step's next attempt."""
    idx = range(window_first_page(r.pos), (r.pos - 1) // PAGE + 1) if r.pos > 0 else ()
    rings: dict = {g: {} for g in joins}
    try:
        for g in joins:
            for j in idx:
                rings[g][j] = sched.kv[g].alloc_l()
    except Exception:
        for g, ring in rings.items():
            for p in ring.values():
                sched.kv[g].decref_l(p)
        raise
    r.sp_rings.update(rings)
    if idx:
        moves = {g: [(r.ring[j], rings[g][j]) for j in idx] for g in joins}
        sched.lsync_ops.append((r.rid, ("lsync", r.group, moves)))
        sched.stats["psp_joins"] = sched.stats.get("psp_joins", 0) + len(joins)
        sched.stats["psp_lsyncs"] = sched.stats.get("psp_lsyncs", 0) + 1


def pieces(sched, pre: list) -> list[SeqRows]:
    """The step's prefill pieces; pre[g] = group g's prefilling requests."""
    C = sched.prof.prefill_chunk
    plan = _assign(sched, pre)
    used = {r.rid: hs for r, hs in plan}
    for r in [q for rs in pre for q in rs]:
        for g in [g for g in r.sp_rings if g not in used.get(r.rid, ())]:
            drop(sched, r, g)
    out: list[SeqRows] = []
    for r, hs in plan:
        if not hs:
            end = min(r.L, r.pos + C)
            out.append(sched._rows(r, r.pos, end, end == r.L))
            continue
        gl = [r.group] + hs
        rem = min(r.L - r.pos, len(gl) * C)
        last = (r.pos + rem - 1) // PAGE
        sched._alloc_g(r, last)
        joins = [g for g in hs if g not in r.sp_rings]
        if joins:
            _join(sched, r, joins)
        lbase, a = window_first_page(r.pos), r.pos
        for i, g in enumerate(gl):
            ring = r.ring if g == r.group else r.sp_rings[g]
            for j in range(lbase, last + 1):
                if j not in ring:
                    ring[j] = sched.kv[g].alloc_l()
            b = a + rem // len(gl) + (1 if i < rem % len(gl) else 0)
            out.append(SeqRows(r.rid, g, a, r.prompt[a:b], r.gpages[:(b - 1) // PAGE + 1], lbase,
                               [ring[j] for j in range(lbase, last + 1)], b == r.L))
            a = b
        sched.stats["psp_spans"] = sched.stats.get("psp_spans", 0) + 1
        sched.stats["psp_helper_pieces"] = sched.stats.get("psp_helper_pieces", 0) + len(hs)
    return out
