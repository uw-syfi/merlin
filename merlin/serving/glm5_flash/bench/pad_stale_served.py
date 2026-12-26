"""glm-agentx-uc-c64 plan 15: does a padded prefill chunk depend on what an earlier request left in the arena past its valid
end, and what did that do to answers? On the served prefill regions, untimed.

    python -m merlin.serving.glm5_flash.bench.pad_stale_served --out DIR --text FILE ...
                                                                               (32 cores: NEURON_RT_VISIBLE_CORES)

--text: 524,288 tokens or more of real text, plain text files (any source code and prose do; the model's tokenizer reads
them) or one .npz with the token ids in "tokens". Part 2 needs it; with --decode 0 part 1 can run on made-up ids.

One 32-rank replica that prefills and decodes (`hybrid_config`): the prefill regions, tables and shapes of C64's prefill
pool, the k 2 verify iteration of its decode pool. Two arms, BOTH ON ONE COMPILED GRAPH per shape: every prefill graph takes
the last position a row may take as an input tensor (`Engine.last_pos`, `dsa.valid_end_pos`).
  fixed  the served value: padded rows at the last valid row's position
  grown  start + T - 1: the padded rows' former, growing positions
Start-up: the self-test cases of the prefill DSA routes (TESTS: each against the fp32 reference), then the service's own
start-up cases of this flaw (service/selftest_pad.py).
Part 1. One request of that text in every DP group, its context filled once, chunk by chunk, to
524,288. At the first start of every warmed (T, C) from 32,768 on the fill stops: from one saved KDA state, per arm and
content k, a full chunk of text k (it leaves text k past the cut), then the cut chunk (`selftest_pad.CUT` valid rows, the same
ids for every k). Kept of a cut chunk: its ids, the valid rows' final streams, the KDA state, and what a hand-off to the
decode pool takes: the latents and pooled keys of the chunk's valid rows and the indexer rings, every DSA layer and the MTP
layer. At MASK_SHAPES the pool masks of every DSA layer too (the front alone, run beside the served region on its inputs).
Part 2. WAVE requests of 34,816 to 65,000 tokens of real text, each ending in a cut chunk: prefilled, then decoded greedily
for --max-tokens tokens at k 2 with real acceptance. Before each run the whole arena is set to other requests' rows (part 1's
pages, moved by the content's number). Runs: grown 0, 1, 2 and 0 again, fixed 0, 1, and fixed 0 with every request in
another DP group ("moved": the placement rounding the contract accepts, as a yardstick).
j45's part 2 is void: without continuous admission all requests of a group shared arena base 0 and "moved" moved nothing; now
`check_extents` stops such a run. If a repeat or the fixed arm differs, a third run reads the top two logits where the texts
part. --part2-only: part 2 alone, the arena filled by the first FILL chunks of the text.
LINES judge; everything else is reported."""

from __future__ import annotations

import argparse
import dataclasses
import functools
import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path

from merlin.serving.glm5_flash.bench import deep_premium_probe as DP
from merlin.serving.glm5_flash.bench import pd_fuse_ladder as FL
from merlin.serving.glm5_flash.service import selftest_pad as SP

MOD = "merlin.serving.glm5_flash.bench.pad_stale_served"
PROFILE, K = "AGENTX_UC_C32_COLO", 2
ROWS, PAGES, CONTENTS, SLOT = 24, 72, 3, SP.SLOT
SEGS, SEG = 128, 4096  # the text: segments x token ids
SCAN = (2048, 32768)  # below the union buckets: neither arm may differ there
MASK_SHAPES = ((2048, 131072), (2048, 1048576), (512, 1048576))
TESTS = ("dsa_t512_union", "dsa_union_t", "dsa_union_seg")
D_FIELDS = ("mtp_k", "slots", "lm_head_vp", "dsa_cp_fuse", "dsa_cp_combine", "dsa_cp_combine_buckets", "moe_local",
            "spec_context_buckets")  # the decode pool's own fields
RUNS = (("grown", 0, 0), ("grown", 1, 0), ("grown", 2, 0), ("grown", 0, 0), ("fixed", 0, 0), ("fixed", 1, 0),
        ("fixed", 0, 1))  # part 2: (arm, content, DP groups moved)
KEYS = ("ids", "streams", "kda", "export")
FILL = 256  # --part2-only: the 2,048-row chunks that fill the arena's pages in part 1's place
SHOW = 40  # tokens of every text in the log
LINES = (
    "frozen before data (plan 15). Bitwise, on every rank. "
    "INVALID if a graph is compiled in the grown arm; or a repeat over the same content differs, in either part; or two "
    "contents' full chunks leave the same KDA state everywhere. "
    "KILL if (a) in the fixed arm a cut chunk's ids, valid rows' streams, KDA state or exported rows differ between two "
    "contents at any shape, or a request's state or tokens do in part 2; or (b) a full chunk differs between the arms at any "
    "shape; or (d) a self-test case against the fp32 reference fails (the run then ends at start-up). "
    "NOT SHOWN if (c) the grown arm's cut chunk never differs between contents at a pool-union shape. Else PASS")
T0 = time.time()


# ---------------------------------------------------------------------------------------------- pure (CPU-tested)


def hybrid_config(S, world: int | None = None):
    """The colocated replica's engine config with C64's k 2 decode iteration and the prefill pool's shape rule (2,048-row
    steps at every depth, 512-row ones for short chunks)."""
    mtp, S.MTP_K = S.MTP_K, K
    try:
        kw = dict(world=world) if world else {}
        colo = S.engine_config(prof=S.PROFILES[PROFILE], **kw)
        d = S.engine_config(prof=S.PROFILES["AGENTX_UC_C64_K2_PD_D"], **kw)
        p = S.engine_config(prof=S.PROFILES["AGENTX_UC_C64_K2_PD_P"], **kw)
    finally:
        S.MTP_K = mtp
    return dataclasses.replace(colo, **{f: getattr(d, f) for f in D_FIELDS}, spec_rows=(ROWS,), dsa_cp_fuse_rows=(ROWS,),
                               kda_snaps=2, arena_tokens=PAGES * 2048, long_chunk_from=colo.cmax,
                               huge_chunk_from=0, moe_prefill_m8192_bf16=p.moe_prefill_m8192_bf16)


def points(ecfg) -> list[tuple[int, int, int]]:
    """[(T, C, start)] of part 1 in the order of the fill: every warmed prefill shape from 32,768 on, at its first start."""
    from merlin.serving.glm5_flash.service import settings as S

    out = []
    for kind, T, C, *_ in S.warm_shapes(ecfg):
        if kind == "prefill" and T in SP.CUT and C >= SCAN[1]:
            st = SP.start_of(ecfg, T, C, SP.CUT[T], deepest=False)
            if st is None:
                raise RuntimeError(f"no start runs {T} and {SP.CUT[T]} rows at ({T}, {C})")
            out.append((T, C, st))
    return sorted(out, key=lambda x: (x[2], x[1], x[0]))


def verdict(shapes: dict, runs: dict | None) -> str:
    """LINES. shapes: {"TxC": dict(union, graphs (the grown arm's), repeat, contents, full, fixed, grown: any rank's KEYS
    that differ)}; runs: `decode_summary`."""
    inv, kill, seen = [], [], []
    for s, z in shapes.items():
        if z["graphs"]:
            inv.append(f"{s}: the grown arm compiled {z['graphs']} graphs")
        if z["repeat"]:
            inv.append(f"{s}: a repeat differs in {z['repeat']}")
        if not z["contents"]:
            inv.append(f"{s}: the contents do not differ")
        if z["fixed"]:
            kill.append(f"{s}: (a) stale rows move the fixed arm's {z['fixed']}")
        if z["full"]:
            kill.append(f"{s}: (b) a full chunk differs between the arms in {z['full']}")
        if not z["union"] and z["grown"]:
            kill.append(f"{s}: stale rows move a scan bucket's {z['grown']}")
        if z["union"] and z["grown"]:
            seen.append(s)
    if runs is not None:
        if runs["repeat"]["states"] or runs["repeat"]["texts"]:
            inv.append(f"part 2: the repeated run differs: {runs['repeat']}")
        if runs["fixed"]["states"] or runs["fixed"]["texts"]:
            kill.append(f"part 2: (a) stale rows move the fixed arm: {runs['fixed']}")
    if inv:
        return "INVALID " + "; ".join(inv) + (" (not judged: " + "; ".join(kill) + ")" if kill else "")
    if kill:
        return "KILL " + "; ".join(kill)
    if not shapes and runs is not None:  # (--part2-only: (c) on part 2's hand-off states)
        seen = ["part 2"] if any(x["states"] for x in runs["grown"]) else []
    return f"PASS, the flaw is seen at {', '.join(seen)}" if seen else "NOT SHOWN"


def compare_runs(a: dict, b: dict) -> dict:
    """Two runs {rid: dict(state, tokens)} -> requests whose hand-off state / whose text differs, where the texts part."""
    at = {r: next((i for i, (x, y) in enumerate(zip(a[r]["tokens"], b[r]["tokens"])) if x != y), None) for r in a}
    return dict(requests=len(a), states=sum(a[r]["state"] != b[r]["state"] for r in a),
                texts=sum(v is not None for v in at.values()), first=sorted(v for v in at.values() if v is not None))


def decode_summary(runs: list[dict]) -> dict:
    """runs: RUNS' results in order. The moved run's states sit on other ranks in the same shard order: comparable."""
    g0, g1, g2, g0b, f0, f1, fm = runs
    return dict(repeat=compare_runs(g0, g0b), fixed=compare_runs(f0, f1), moved=compare_runs(f0, fm),
                grown=[compare_runs(g0, g1), compare_runs(g0, g2), compare_runs(g1, g2)], grown_fixed=compare_runs(g0, f0))


def admission(n: int, dp: int, moved: int) -> list:
    """The requests in the order of admission: the scheduler deals them out one group after another, so that request r runs in
    group (r + moved) % dp, in slot r // dp + 1 whatever `moved` is."""
    return [row + (g - moved) % dp for row in range(0, n, dp) for g in range(dp)]


def check_extents(groups: list, moved: int, stripe: int, tokens: int, tail: int) -> list:
    """The admitted requests: every one in its group, on an arena extent of its own that holds its prompt and `tail` more
    tokens, outside the scratch stripe -> per group [(rid, slot, base, end)]. Raises otherwise."""
    out = []
    for g, grp in enumerate(groups):
        ext = sorted((s.base, s.base + s.alloc, s.rid, s.slot, len(s.prompt)) for s in grp)
        at = stripe
        for lo, hi, rid, slot, n in ext:
            if (rid + moved) % len(groups) != g:
                raise RuntimeError(f"request {rid} runs in group {g}, not {(rid + moved) % len(groups)}")
            if lo < at or hi > tokens or hi - lo < n + tail:
                raise RuntimeError(f"group {g}: request {rid} ({n} tokens) on [{lo}, {hi}), the extent before ends at {at}")
            at = hi
        out.append([(rid, slot, lo, hi) for lo, hi, rid, slot, _ in ext])
    return out


def parted(a: dict, b: dict) -> dict:
    """{rid: the first token at which two runs' texts part}, of the requests whose texts do."""
    at = {r: next((i for i, (x, y) in enumerate(zip(a[r]["tokens"], b[r]["tokens"])) if x != y), None) for r in a}
    return {r: v for r, v in at.items() if v is not None}


def wave(n: int, seed: int = 15, lo: int = 17, hi: int = 31) -> list[tuple[int, int, list]]:
    """n requests [(full chunks, rows of the cut chunk, the text's segment numbers)]: a cut chunk that starts past 32,768 with
    valid and padded rows in one block."""
    rng, out = random.Random(seed), []
    for _ in range(n):
        full, cut = rng.randint(lo, hi), rng.randrange(1, 2048)
        cut += cut % 128 == 0
        out.append((full, cut, rng.sample(range(SEGS), (full + 2) // 2 + 1)))
    return out


def segments(ids) -> list:
    """The first SEGS segments of SEG token ids."""
    if len(ids) < SEGS * SEG:
        raise ValueError(f"--text holds {len(ids)} tokens; {SEGS * SEG} are needed")
    return [ids[i * SEG:(i + 1) * SEG] for i in range(SEGS)]


def text(files: list) -> list:
    """--text's files, joined in their order -> `segments`: an .npz's "tokens", any other file through the tokenizer."""
    import numpy as np

    ids, tok = [], None
    for f in files:
        if str(f).endswith(".npz"):
            ids += np.load(f)["tokens"].reshape(-1).tolist()
            continue
        tok = tok or tokenizer()
        ids += tok(Path(f).read_text(errors="replace"), add_special_tokens=False).input_ids
    return segments(ids)


def made_up(seed: int = 15) -> list:
    """`segments` of random token ids, for part 1 without --text."""
    rng = random.Random(seed)
    return segments([rng.randrange(100000) for _ in range(SEGS * SEG)])


def tokenizer():
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(os.environ.get("GLM_MODEL_DIR", "/model"))


# ---------------------------------------------------------------------------------------------------- the regions


def r_masks(y_prev, s_prev, cf_prev, w, lat, ik, ig, pk, slots, start, n_valid, B, T, Cb, mix, eps, own_rows, base, end):
    """`engine.r_attn_dsa_mhc2` up to the gathered pool mask -> its packed rows (`dsa.pack_rows_t`)."""
    from merlin.serving.glm5_flash.neuron.engine import engine as E
    from merlin.serving.glm5_flash.neuron.ops import dsa, mhc

    streams = mhc.hc_post_cf(y_prev, s_prev, cf_prev)
    hn, _ = mhc.hc_pre_norm(streams, w["hc"]["attn"], w["hc"]["in_norm"], eps, mix_dtype=mix)
    out = dsa.arena_forward(E._ag(hn, "tp").view(B, T, -1), w["attn"], lat, pk, ik, ig, slots, base, start, n_valid, Cb,
                            own_rows=own_rows, mask_gather=E._tp_gather, coll=E._cp_coll(), front_only=True, end=end)
    return out["sel_t"]


class Masks:
    """While on: after each DSA region of a prefill step, the front alone on the same inputs (it writes the same rows)."""

    def __init__(self, eng):
        self.eng, self.orig, self.got = eng, eng._compiled, []

    def __enter__(self):
        self.got, self.eng._compiled = [], self.compiled
        return self

    def __exit__(self, *exc):
        self.eng._compiled = self.orig

    def compiled(self, name, fn):
        f = self.orig(name, fn)
        if name != "dsa_attn_mhc2":
            return f

        def both(*args):
            out = f(*args)
            m = self.orig("pad_masks", r_masks)(*args)
            import torch

            self.got.append(m.cpu().to(torch.uint8))  # (values 0..255)
            return out

        return both


def mask_diff(a, b, T: int, n: int, vis: int, row_tp: int) -> dict:
    """Two packed masks [T / 128 * P, 16] uint8 (block g of the gather: chunk block (g % (nblk / row_tp)) * row_tp + ..) ->
    how many valid rows' selections differ, in how many pools at most, and the picks past the valid end."""
    import torch

    nblk = T // 128
    P, nk = a.shape[0] // nblk, nblk // row_tp
    x, a = (a ^ b).view(nblk, P, 16), a.view(nblk, P, 16)
    rows, pools, past, past_valid = 0, 0, 0, 0
    for cb in range(nblk):
        g = (cb % row_tp) * nk + cb // row_tp
        bits = lambda t: torch.stack([(t >> j) & 1 for j in range(8)], -1).view(-1, 128)  # noqa: E731, B023
        d, late = bits(x[g]).sum(0, dtype=torch.int32), bits(a[g, vis:]).sum(0, dtype=torch.int32)
        v = max(0, min(128, n - 128 * cb))
        rows += int((d[:v] > 0).sum())
        pools = max(pools, int(d[:v].max()) if v else 0)
        past, past_valid = past + int(late[v:].sum()), past_valid + int(late[:v].sum())
    return dict(valid_rows=rows, max_pools=pools, past_end=past, past_end_valid=past_valid)


# ---------------------------------------------------------------------------------------------------- rank side


def differing(a: dict, b: dict) -> list:
    """The KEYS whose bits differ on this rank."""
    from merlin.serving.glm5_flash.service.selftest import bits_equal

    return [k for k in KEYS if (a[k] != b[k] if k == "ids" else not all(bits_equal(p, q) for p, q in zip(a[k], b[k])))]


def norms(a: dict, b: dict) -> list:
    """Per KDA layer (|a - b|^2, |b|^2) of this rank's conv and ssm shard."""
    out = []
    for x, y in zip(a["kda"], b["kda"]):
        x, y = x.double().flatten(1), y.double().flatten(1)
        out.append(((x - y).pow(2).sum(1).tolist(), y.pow(2).sum(1).tolist()))
    return out


def rel_by_layer(rows: list) -> list:
    """The ranks' `norms` of one group -> per layer (conv rel, ssm rel), rounded."""
    out = []
    for i in range(len(rows[0][0][0])):
        out.append([round((sum(r[t][0][i] for r in rows) / max(sum(r[t][1][i] for r in rows), 1e-300)) ** 0.5, 6)
                    for t in (0, 1)])
    return out


class Rank:
    def __init__(self, a, eng, ecfg, log, say):
        import torch.distributed as dist

        from merlin.serving.glm5_flash.service import worker as W

        self.a, self.eng, self.ecfg, self.say, self.gather = a, eng, ecfg, say, W.replica_gather
        self.kda = [L for L in eng.layers if L in eng.sconv]
        self.base = 2048 * ecfg.arena_cp
        self.Z, self.SPARE = 1, 2
        for t in range(ecfg.tp):  # the ranks that hold the same shard in every DP group
            g = dist.new_group([p * ecfg.tp + t for p in range(ecfg.dp)])
            if a.rank % ecfg.tp == t:
                self.peers = g
        self.seg = text(a.text) if a.text else made_up()

    def op(self, *o) -> None:
        self.eng.run_ops([[o]] * self.ecfg.dp)

    def ids(self, start: int, n: int, content: int = 0) -> list:
        """Rows [start, start + n) of the text and the token after them; content k > 0: the text k * 61 segments on."""
        s = self.seg
        return [s[(p // 4096 + 61 * content) % len(s)][p % 4096] for p in range(start, start + n + 1)]

    def read_kda(self, entry: int) -> tuple:
        from merlin.serving.glm5_flash.neuron.engine.engine import r_kda_gather

        e = self.eng
        got = e._compiled("kda_gather", r_kda_gather)([e.sconv[L] for L in self.kda], [e.sssm[L] for L in self.kda],
                                                      e._i32([entry]))
        return tuple(x.cpu() for x in got)

    def launch(self, st: int, n: int, content: int = 0):
        from merlin.serving.glm5_flash.service.scheduler import PrefillChunk

        ids = self.ids(st, n, content)
        return self.eng.prefill_launch([PrefillChunk(SLOT, st, ids[:n], ids[n], self.base)] * self.ecfg.dp)

    def step(self, shape: tuple, st: int, n: int, content: int = 0) -> dict:
        """One chunk from the saved KDA state -> the KEYS' values on the CPU ("pad": the padded rows' streams)."""
        from merlin.serving.glm5_flash.service import selftest as ST

        e = self.eng
        self.op("restore", self.Z, SLOT)
        h = self.launch(st, n, content)
        if tuple(h.shape)[1:3] != shape:
            raise RuntimeError(f"launched {h.shape}, expected {shape}")
        streams, ids = ST.det_step_outputs(e, h)
        v = SP.local_valid(self.a.rank, self.ecfg.tp, shape[0], n)
        self.op("snap", SLOT, self.SPARE)
        page = (self.base + st) // 2048
        self.op("spill", -1, 0, [page])
        got = e.host.pop(-1)[0]
        lat, pk = (got[0][:, :n], got[1][:, :n // 4]) if got is not None else ((streams[:0],) * 2)
        rings = [t.cpu()[SLOT] for ts in e._ring_lists() for t in ts]
        return dict(ids=list(ids), streams=[streams[:v]], pad=streams[v:], kda=self.read_kda(self.SPARE),
                    export=[lat, pk, *rings])

    def arm(self, arm: str):
        import contextlib

        @contextlib.contextmanager
        def on():
            if arm == "grown":
                self.eng.last_pos = SP.grown
            try:
                yield
            finally:
                self.eng.__dict__.pop("last_pos", None)

        return on()

    def spread(self, x: dict) -> list:
        """The same chunk of the same request in this DP group against group 0's: `norms`."""
        import torch
        import torch.distributed as dist

        ref = []
        for t in x["kda"]:
            b = t.contiguous().view(-1).view(torch.uint8).clone()
            dist.broadcast(b, src=self.a.rank % self.ecfg.tp, group=self.peers)
            ref.append(b.view(t.dtype).view(t.shape))
        return norms(x, dict(kda=ref))

    def masks(self, T: int, C: int, st: int) -> dict:
        n, tp, out = SP.CUT[T], self.ecfg.tp, {}
        for arm in ("fixed", "grown"):
            got = []
            with self.arm(arm):
                for k in (0, 1):
                    self.step((T, C), st, T, k)
                    self.op("restore", self.Z, SLOT)
                    with Masks(self.eng) as m:
                        self.eng.collect(self.launch(st, n))
                    got.append(m.got if self.a.rank % tp == 0 else [])
            out[arm] = [mask_diff(y, x, T, n, (st + n) // 4, tp if T >= 128 * tp else 1) for x, y in zip(*got)]
        return out

    def shape(self, T: int, C: int, st: int) -> dict:
        from merlin.serving.glm5_flash.neuron.ops import dsa

        n, tp = SP.CUT[T], self.ecfg.tp
        rec, fulls, graphs = {}, {}, 0
        for arm in ("fixed", "grown"):
            g0 = FL.graphs()
            with self.arm(arm):
                cut0, sent = None, []
                for k in range(CONTENTS):
                    f = self.step((T, C), st, T, k)
                    x = self.step((T, C), st, n)
                    if k == 0:
                        fulls[arm], cut0 = f, x
                        rec["contents"] = False
                        continue
                    rec["contents"] |= "kda" in differing(f, fulls[arm])
                    sent.append(dict(keys=differing(x, cut0), norms=norms(x, cut0),
                                     pad=not bool((x["pad"] == cut0["pad"]).all())))
                again = self.step((T, C), st, n)
            graphs = FL.graphs() - g0
            rec[arm] = dict(sent=sent, repeat=differing(again, x), spread=self.spread(cut0), ids=cut0["ids"])
        rec["full"] = differing(fulls["fixed"], fulls["grown"])
        if (T, C) in MASK_SHAPES:
            rec["masks"] = self.masks(T, C, st)
        rows, all_keys = self.gather(rec), lambda f: sorted({k for r in rows for k in f(r)})  # noqa: E731
        out = dict(union=dsa.union_t_on(C), start=st, graphs=max(self.gather(graphs)), full=all_keys(lambda r: r["full"]),
                   contents=any(r["contents"] for r in rows),
                   repeat=all_keys(lambda r: r["fixed"]["repeat"] + r["grown"]["repeat"]))
        grp = [rows[p * tp:(p + 1) * tp] for p in range(self.ecfg.dp)]
        for arm in ("fixed", "grown"):
            out[arm] = all_keys(lambda r: [k for s in r[arm]["sent"] for k in s["keys"]])  # noqa: B023
            out[arm + "_ranks"] = sum(any(s["keys"] for s in r[arm]["sent"]) for r in rows)
            out[arm + "_padded_rows_move"] = sum(any(s["pad"] for s in r[arm]["sent"]) for r in rows)
            out[arm + "_rel"] = [[rel_by_layer([r[arm]["sent"][i]["norms"] for r in p]) for i in range(CONTENTS - 1)]
                                 for p in grp]  # [group][content pair][KDA layer] (conv, ssm)
            out[arm + "_ids"] = [p[0][arm]["ids"] for p in grp]
        out["group_spread"] = [rel_by_layer([r["fixed"]["spread"] for r in p]) for p in grp]
        out["masks"] = [p[0].get("masks") for p in grp]
        top = lambda v: max((x for p in v for c in p for lay in c for x in lay), default=0.0)  # noqa: E731
        self.say(f"PPAD {T}x{C} start {st}: " + "; ".join(
            f"{arm}: {', '.join(out[arm]) or 'nothing'} differs, on {out[arm + '_ranks']} of {len(rows)} ranks, KDA rel max "
            f"{top(out[arm + '_rel']):.2e}" for arm in ("fixed", "grown"))
            + f"; full chunk across the arms {out['full'] or 'equal'}; between DP groups KDA rel max "
            f"{top([out['group_spread']]):.2e}")
        return out

    def part1(self) -> dict:
        out, at = {}, 0
        for T, C, st in points(self.ecfg):
            t0 = time.time()
            while at < st:
                self.eng.collect(self.launch(at, 2048))
                at += 2048
            self.op("snap", SLOT, self.Z)
            t1 = time.time()
            out[f"{T}x{C}"] = self.shape(T, C, st)
            self.say(f"PPAD {T}x{C}: fill {t1 - t0:.0f} s, check {time.time() - t1:.0f} s")
            self.op("restore", self.Z, SLOT)
            if self.a.rank == 0:
                (Path(self.a.out) / "part1.json").write_text(json.dumps(dict(kda_layers=self.kda, shapes=out)))
        return out

    # ---- part 2
    def pages(self) -> list:
        lats, pks = self.eng._arena_lists()
        return [t.to("cpu", copy=True) for t in lats + pks]

    def set_arena(self, keep: list, content: int, used: int) -> None:
        """Every page of the arena but the scratch one: part 1's pages 1 .. used, moved by the content's number."""
        import torch

        lats, pks = self.eng._arena_lists()
        idx = torch.tensor([0] + [1 + (p + 7 * content) % used for p in range(1, PAGES)])
        for t, x in zip(lats + pks, keep):
            t.copy_(x.view(PAGES, -1, x.shape[-1])[idx].view_as(x).to(t.device))

    def top2(self, h) -> list:
        """Every verify row's two best tokens and their logits' gap, of this group: [(id, id, gap)]."""
        from merlin.serving.glm5_flash.neuron.engine import engine as E

        rows = self.eng._i32(list(range(h.B)))
        x = self.eng._compiled("pad_logits", E.r_head_logits)(h.streams, self.eng.w_head, rows).cpu().float().topk(2)
        return [(int(i[0]), int(i[1]), round(float(v[0] - v[1]), 4)) for v, i in zip(*x)]

    def serve(self, reqs: list, arm: str, moved: int, gaps: bool = False) -> dict:
        """One wave: every prompt prefilled, then decoded -> {rid: dict(state, tokens)} (the same on every rank). gaps: also
        "top2", per token (the two best ids, the gap) of the row it came from, by one more launch per verify."""
        import torch

        from merlin.serving.glm5_flash.service import settings as S
        from merlin.serving.glm5_flash.service.scheduler import ReplicaScheduler

        e, dp, tp = self.ecfg, self.ecfg.dp, self.ecfg.tp
        g, P = self.a.rank // tp, ROWS // e.spec_n
        sched = ReplicaScheduler(e, S.EOS_IDS, chunk=2048, max_rows=P, spec=dict(mode="real", al=1.0, k=K),
                                 continuous=True)  # (as served: only this admission gives a request arena pages)
        order = range(len(reqs))
        sched.apply_events([("add", r, reqs[r], self.a.max_tokens, True) for r in admission(len(reqs), dp, moved)])
        if sum(map(len, sched.groups)) != len(reqs):
            raise RuntimeError(f"{sum(map(len, sched.groups))} of {len(reqs)} requests admitted")
        ext = check_extents(sched.groups, moved, sched.gran, sched.arena, self.a.max_tokens + K)
        tokens, state, home, top = {r: [] for r in order}, {}, {}, {r: [] for r in order}
        with self.arm(arm):
            while (plan := sched.plan()) is not None:
                if plan.kind == "prefill":
                    sched.apply_tokens(plan, self.eng.collect(self.eng.prefill_launch(plan.items)))
                    sched.last_kind = "decode"  # (every prompt before the first verify: the same steps in every run)
                    continue
                if not state:
                    for j in range(1, P + 1):
                        self.op("snap", j, self.SPARE)
                        h = hashlib.blake2b(digest_size=8)
                        for x in self.read_kda(self.SPARE):
                            h.update(x.contiguous().view(-1).view(torch.uint8).numpy().tobytes())
                        mine = [s.rid for s in sched.groups[g] if s.slot == j]
                        for rid, t, d in ((r[0][0], r[1], r[2]) for r in self.gather((mine, self.a.rank % tp, h.hexdigest()))
                                          if r[0]):
                            state.setdefault(rid, {})[t] = d
                    home = {s.rid: i for i, grp in enumerate(sched.groups) for s in grp}
                    if len(state) != len(reqs):
                        raise RuntimeError(f"a verify before every prompt was prefilled: {len(state)} of {len(reqs)}")
                tail = {s.rid: int(s.tail) for row in plan.seqs for s in row if s is not None}
                at = {s.rid: i * e.spec_n for i, s in enumerate(plan.seqs[g]) if s is not None}
                h, seen = self.eng.spec_launch(plan), {}
                info = self.eng.spec_read(h)
                rows = self.top2(h) if gaps else None
                for r, t, _ in sched.apply_spec(plan, info):
                    tokens[r].append(t)
                    if rows is not None and r in at:
                        top[r].append(rows[at[r] + tail[r] + seen.setdefault(r, 0)])
                        seen[r] += 1
        self.say(f"PPAD wave {arm}, moved {moved}: group 0 (request, slot, extent) {ext[0]}")
        out = {r: dict(state=[state[r][t] for t in range(tp)], tokens=tokens[r], group=home[r]) for r in order}
        if gaps:
            for x in self.gather({r: v for r, v in top.items() if v}):
                for r, v in x.items():
                    out[r]["top2"] = v
        return out

    def show(self, name: str, run: dict) -> None:
        """The first SHOW tokens of every text, in the log."""
        if self.a.rank == 0:
            for r, x in run.items():
                self.say(f"PPAD text {name} request {r}: {self.tok.decode(x['tokens'][:SHOW])!r}")

    def fill(self) -> int:
        """--part2-only: the text's first FILL chunks prefilled over the arena -> the pages they fill."""
        for c in range(FILL):
            self.eng.collect(self.launch(c * 2048, 2048))
        return FILL // self.ecfg.arena_cp

    def first_gaps(self, reqs: list, keep: list, used: int, runs: list) -> dict:
        """For the pairs of runs that must agree and do not: the first run again, with the top two of the row that gave each
        text's first different token (None where this third run itself parts from both before that)."""
        out, again = {}, {}
        for name, i, j in (("repeat", 0, 3), ("fixed", 4, 5)):
            at = parted(runs[i], runs[j])
            if not at:
                continue
            arm, content, moved = RUNS[i]
            self.set_arena(keep, content, used)
            again = self.serve(reqs, arm, moved, gaps=True)
            out[name] = []
            for r, k in sorted(at.items()):
                a, b, c = (x[r]["tokens"] for x in (runs[i], runs[j], again))
                row = dict(request=r, at=k, tokens=[a[k], b[k]], top2=again[r]["top2"][k] if c[:k] == a[:k] else None)
                out[name].append(row)
                self.say(f"PPAD {name}: request {r} parts at token {k}: {a[k]} / {b[k]}; the third run {c[k]}, its top two and "
                         f"gap {row['top2']}")
        return out

    def part2(self, used: int | None = None) -> tuple[dict, list]:
        n = ROWS // self.ecfg.spec_n * self.ecfg.dp
        reqs = [[t for s in segs for t in self.seg[s]][:full * 2048 + cut + 2] for full, cut, segs in wave(n)]
        keep, used, runs = self.pages(), used or points(self.ecfg)[-1][2] // (2048 * self.ecfg.arena_cp), []
        for arm, content, moved in RUNS:
            t0 = time.time()
            self.set_arena(keep, content, used)
            runs.append(self.serve(reqs, arm, moved))
            self.say(f"PPAD part 2: {arm} arm, content {content}, moved {moved}: {time.time() - t0:.0f} s")
            self.show(f"{arm} content {content} moved {moved}", runs[-1])
        out = decode_summary(runs)
        gaps = self.first_gaps(reqs, keep, used, runs)
        return dict(out, gaps=gaps) if gaps else out, runs


def selftests(eng, a, log) -> list:
    """The prefill DSA routes against the fp32 reference, then the service's start-up cases of the flaw."""
    from merlin.serving.glm5_flash.service import selftest as ST
    from merlin.serving.glm5_flash.service import worker as W

    cases = [c for c in ST.device_cases(eng, a.rank, a.world, log) if c.test in TESTS]
    if {c.test for c in cases} != set(TESTS):
        raise RuntimeError(f"self-test cases missing: {[c.name for c in cases]}")
    out = ST.run(cases, log, release=W._release_quiet)
    W._release(log, "self-test")
    return out


def pad_cases(eng, ecfg, a, log) -> list:
    """service/selftest_pad.py's start-up cases, at the deepest chunks (no fill: whatever the arena holds)."""
    out = []
    for T, C, st in SP.shapes(ecfg):
        local, d = SP.case(eng, ecfg, a.rank, T, C, st)()
        out.append(dict(shape=f"{T}x{C}", differs=local, **d))
    return out


def worker(a) -> None:
    import torch
    import torch.distributed as dist

    log = DP._init(a)
    out = Path(a.out)
    from merlin.serving.glm5_flash.service import settings as S
    from merlin.serving.glm5_flash.service import worker as W

    say = functools.partial(log, DP.ECHO_TAG) if a.rank == 0 else lambda *x: None
    ecfg = hybrid_config(S, a.world if S.stub_enabled() else None)
    if S.stub_enabled():  # (the CPU stub holds no state: the script's plumbing only)
        say(f"points {points(ecfg)}")
        return
    t = [time.time()]
    eng = W.build_engine(ecfg, a.rank, a.world, log)
    t.append(time.time())
    st = [] if a.part2_only else selftests(eng, a, say if a.rank == 0 else log)
    eng.alloc_pools()
    t.append(time.time())
    r = Rank(a, eng, ecfg, log, say)
    if a.rank == 0:
        r.tok = tokenizer()
    shapes, used = ({}, r.fill()) if a.part2_only else (r.part1(), None)
    t.append(time.time())
    pad = r.gather([] if a.part2_only else pad_cases(eng, ecfg, a, log))
    start_up = [dict(shape=c[0]["shape"], differ=sum(x["differs"] for x in c), sighted=sum(x["sighted"] for x in c))
                for c in zip(*pad)]
    say(f"PPAD start-up cases (ranks that differ; ranks that would have seen the flaw): {start_up}")
    t.append(time.time())
    summary, runs = r.part2(used) if a.decode else (None, [])
    t.append(time.time())
    if a.rank == 0:
        v = verdict(shapes, summary)
        if any(c["differ"] for c in start_up) and not v.startswith("INVALID"):
            v = f"KILL (a) the start-up case differs: {start_up}" + (f"; {v}" if v.startswith("KILL") else "")
        res = dict(summary=dict(verdict=v, rounds=1, counting_rounds=1), lines=LINES, start_up=start_up, decode=summary,
                   shapes=shapes, kda_layers=r.kda, selftest=st, runs=runs, seconds=dict(zip(
                       ("engine", "selftest", "part1", "start_up", "part2"), (round(y - x) for x, y in zip(t, t[1:])))))
        (out / "result.json").write_text(json.dumps(res, default=str))
        say(f"PPAD decode: {json.dumps(summary)}")
        say(f"PPAD seconds {res['seconds']}")
        say(f"VERDICT {v}")
    DP._barrier(dist, torch)
    say("done")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=os.environ.get("VIBESYS_ARTIFACTS_DIR") or ".")
    ap.add_argument("--text", nargs="+", metavar="FILE", help="plain text files, or an .npz with \"tokens\"; part 2 needs it")
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--decode", type=int, default=1)  # 0: part 1 alone
    ap.add_argument("--part2-only", action="store_true", help="no self-test, part 1 or start-up case (j45 has them)")
    ap.add_argument("--world", type=int, default=32)
    ap.add_argument("--t0", type=float, default=None)
    ap.add_argument("--timeout-s", type=float, default=9000.0, help="the ranks are killed past this")
    ap.add_argument("--warm-stall-s", type=float, default=1800.0)
    ap.add_argument("--stall-s", type=float, default=1800.0)
    ap.add_argument("--comm-port", type=int, default=None)
    for f, d in (("--rounds", 0), ("--max-rounds", 0), ("--rank", 0), ("--port", 0)):  # (pd_fuse_ladder.spawn's)
        ap.add_argument(f, type=int, default=d, help=argparse.SUPPRESS)
    for f in ("--time-end-s", "--gate-line", "--gate-max-wait-s"):
        ap.add_argument(f, type=float, default=0.0, help=argparse.SUPPRESS)
    ap.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.decode and not a.text:
        ap.error("part 2 needs --text (--decode 0 runs part 1 alone)")
    a.t0 = a.t0 or T0
    a.extra_argv = ("--max-tokens", str(a.max_tokens), "--decode", str(a.decode)) + (("--part2-only",) if a.part2_only else ())
    if a.text:
        a.extra_argv += ("--text", *(str(Path(f).resolve()) for f in a.text))
    FL.PROFILE, FL.MOD = PROFILE, MOD
    os.environ["GLM_MTP"] = str(K)  # (the ranks' k: `settings.apply_profile_mtp` keeps a value that is set)
    if a.worker:
        worker(a)
        return 0
    rc = FL.launch(a)
    f = Path(a.out) / "result.json"
    return rc or int(not (f.exists() and json.loads(f.read_text())["summary"]["verdict"].startswith("PASS")))


if __name__ == "__main__":
    sys.exit(main())
