"""glm-agentx-uc-c64 plan 14: are answers after a host-tier reload right, end to end on the served C64 stack (64 cores)?

The start-up self-tests compare a reload's bytes and the protected check never reloads (0 host hits in j31). Here the real
service (AGENTX_UC_C64: both pools, every start-up check, greedy, real acceptance) answers the same question about the same
prefix served three ways, and the output tokens are compared:
  C  cold: a cache_salt of its own, prefill from 0.
  D  a device hit: the prefix is still in its DP group's arena.
  H  a reload: the prefix was spilled to the host tier and its device copy dropped.
The prompts are a made-up shipping ledger over many chat turns (`Ledger`); a question asks for some of its records.

Same pages, same chunks. Every question on a document reuses it up to the same point r, a multiple of 2048 and the same
KDA snapshot, and prefills the same N rows after it: one chunk [r, r + N) whether D or H (the prompt ends inside r's page,
so an answer leaves no deeper snapshot, and D and H can be asked again and again). D and H of a document therefore start
from one prefill's bytes. A cold prompt runs the same 2048-row grid from 0. What can still differ: the other DP groups' rows
in the step (its compiled shape, the MoE's tiles) and the other requests in the decode step. So D and H are asked in the same
three ways: alone; 4 at once (one per DP group, one document size); 24 at once (6 per group: two questions on each of three
documents, so two reloads read one host entry at a time).
At once, an answer may move without any reload (the rows beside it in the step). A prompt whose D answers differ is therefore
reported on its own (`MATES`); the reloads of the other prompts are still held to their D answers.
The long document (L) is the same in every group, and its three questions are ones the fp32 CPU reference answers with a stated
margin (REFERENCE): one of j53's asked for a record that the model itself holds 0.03 logits from another, and an answer like
that says nothing about a reload. The groups' other documents differ, and each group's L has a cache salt of its own.
Second generation (`chain`): documents S and M exist three times (salts a, b and c). b's and c's next turns are served from
the device; a's is served by a reload, spilled again, and reloaded again. b's answers are the reference, b against c the
control without a reload. The three are separate prefills, so each of their builds runs alone, one request at a time: built
four at once, the group whose request came first ran one chunk ahead, in another context bucket than the others (j53: the
groups that went first were not the same for a and b, and exactly those answers differed). The builds' chunks and compiled
shapes are recorded and must be equal.

Eviction. A prefill DP group has 16 snapshot slots, so FILLERS prompts of one chunk each push every older entry out
of the device (each is spilled first). The tier is --tier-gb instead of the profile's 768 GiB, with the same proportions
(half per NUMA node, a node's budget as each group's cap), so that the cold runs' entries fill it, the documents' spills drop
them and land in their memory. Only that size differs from the served profile.

The ranks and the frontend run through this module (`rank_worker`, `serve`), which only listens: every admission as the
prefix cache decided it, each request's prefill chunks, each rank's host-buffer counters, each request's token ids. At the
very end a planted fault (one stale page, or one stale KDA state, on one rank's host copy) shows that the comparison sees one.

The KDA faults are asked `FREE`, a question whose answer hangs on that state, on the M documents; it is asked of a, b and c
like the chain's other questions, and as it asks for no record the 90% line leaves it out.

Bytes (`ReadBack`, LINES_BYTES). An answer is a weak witness of a stale KDA state (j58: it moved in 1 of 4 groups), so each
prefill rank also reads the bytes back from the device: a spill's pages and KDA snapshot slot, and the pages and KDA slot of
the request that a reload filled. That covers, on every rank: the spill's gathers, the copies to the host, the entry's host
memory for as long as it is kept, the staging buffers and the scatters. It does not cover: how a request's KDA state came into
the snapshot slot (the same for a device hit), what the prefill does with the reloaded bytes afterwards, the P->D hand-off, or
a fault that the pages' gather region makes alike on both sides (the start-up self-test compares that one with known bytes).
"""

from __future__ import annotations

import argparse
import collections
import dataclasses
import hashlib
import itertools
import json
import os
import pickle
import random
import signal
import subprocess
import sys
import time
from array import array
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from merlin.serving.glm5_flash.bench.host_tier_full import http
from merlin.serving.glm5_flash.service import settings as S
from merlin.serving.glm5_flash.service.prefix_cache import HOST_PAGES

MODULE, WORKER = "merlin.serving.glm5_flash.bench.reload_answers", "merlin.serving.glm5_flash.service.worker"
MARK, FAULT, TIER_ENV, TOKENS_ENV = "RELOAD ", "reload-fault:", "RELOAD_TIER_GB", "RELOAD_TOKENS"
PAGE, GROUPS = 2048, range(4)
N = 1200  # rows prefilled after the reuse point (> 512: the 512-row shape is not used)
KEEP = 400  # tokens past r that every question on a document shares (r itself must match)
NEW = 96  # output tokens per answer
PAGES = dict(S=20, M=49, L=164)  # reuse points in pages: 40,960, 100,352 and 335,872 tokens (L reloads in two waves)
REFERENCE = Path(__file__).with_name("data") / "reload_reference.json"
SALTS = "abc"  # the chain documents' copies: a is reloaded; b and c stay on the device
GROW = 3  # pages a chain's next turn adds
FILLERS, FILL_AT_ONCE = 20, 4
CONTROLS = 2
LINES = (
    "frozen before data. Pairs are answers to one prompt in one DP group, compared token id by token id. FLOOR, read before "
    "anything is reloaded: C against C, C against D, D against D alone, 4 at once and 24 at once, and each of those against D "
    "alone. A way of asking whose D answers never differ (among themselves and from D alone) gets the line EXACT: every H "
    "equals D; one difference is FAIL. The chain gets EXACT if also C against C, b against b and b against c never differ. A way "
    "whose D answers do differ gets the line OPEN: FAIL if an H answer is none of D's and lacks the record asked for while "
    "every D has it; otherwise no verdict for that way. On an OPEN way of asking at once, a prompt whose D answers never differ "
    "is still EXACT; the others moved without a reload, are listed on their own (MATES) and are no reload failure. FAIL also if "
    "two answers to one prompt asked alone (D or b) differ, or under 90% of the C, D and b answers hold the code asked for. "
    "INVALID: an H not admitted as a host hit at r (or a D not as a device hit at r, a C "
    "not as a miss), H and D of a pair with other prefill chunks (asked alone: or compiled shapes), a, b and c built with other "
    "chunks or compiled shapes or not alone, the server's counters off the requests sent, no host entry "
    "dropped or a rank that reused no host memory, an error. The planted faults must change the answer in at least "
    f"{CONTROLS} of 4 groups for each kind, else INCONCLUSIVE. PASS: every way EXACT and equal, faults seen")


# ---------------------------------------------------------------------------------------------- the prompts
NAMES = ("Alder Birch Cedar Dunes Ember Fjord Grove Heron Inlet Juniper Kestrel Larch Marlow Nettle Osprey Pebble Quarry "
         "Rowan Sable Tarn Umber Vale Willow Yarrow").split()
GOODS = ("copper wire, oak planks, glass jars, wool blankets, lamp oil, brass hinges, clay tiles, rope coils, tin plates, "
         "paper reams, iron nails, linen sheets").split(", ")
PER_TURN = 40


class Ledger:
    """A conversation in token ids: turns of PER_TURN records, each filed by the assistant. at[i]: record i's first token."""

    def __init__(self, tok, seed: int, need: int, ids=(), first: int = 1):
        self.rng, self.tok, self.ids, self.at, self.code = random.Random(seed), tok, list(ids), {}, {}
        i = first
        if not self.ids:
            self._add("[gMASK]<sop><|system|>You keep the ledger of a shipping office.")
        while len(self.ids) < need:
            rows = [self._row(k) for k in range(i, i + PER_TURN)]
            self._add("<|user|>Please file these records.\n")
            for k, t in zip(range(i, i + PER_TURN), tok(rows, add_special_tokens=False).input_ids, strict=True):
                self.at[k] = len(self.ids)
                self.ids += t
            self._add(f"<|assistant|><think></think>Records {i:05d} to {i + PER_TURN - 1:05d} are filed.")
            i += PER_TURN

    def _add(self, text: str) -> None:
        self.ids += self.tok(text, add_special_tokens=False).input_ids

    def _row(self, i: int) -> str:
        r = self.rng
        self.code[i] = f"{''.join(r.choice('BCDFGHKLMNPRTVX') for _ in range(3))}-{r.randrange(1000, 10000)}"
        return (f"Record {i:05d}: depot {r.choice(NAMES)}, clerk {r.choice(NAMES)}, {r.randrange(2, 90)} crates of "
                f"{r.choice(GOODS)}, code {self.code[i]}.\n")


def ask_text(i: int) -> str:
    return (f"\n<|user|>Copy records {i:05d} to {i + 3:05d} from the ledger word for word, one per line, and nothing else."
            "<|assistant|><think></think>")


@dataclasses.dataclass
class Prompt:
    ids: list
    want: str | None  # the code of the first record asked for (None: `free`)
    page: int  # the page that record starts in


FREE = "Make up the next ten records of the ledger, in the same form, one per line, and nothing else."
# (Chosen on the fp32 CPU reference, group 0's M document: with one rank's KDA state another entry's, the first 48 tokens of its
# answer move for 8 of 8 ranks, those of the copy question for 1 of 8. The names it makes up are near ties.)


def free(tok, led: Ledger, r: int) -> Prompt:
    """The prompt of r + N + 2 tokens that asks for no record (FREE): its answer hangs on the KDA state."""
    q = tok(f"\n<|user|>{FREE}<|assistant|><think></think>", add_special_tokens=False).input_ids
    return Prompt(led.ids[:r + N + 2 - len(q)] + q, None, r // PAGE - 1)


def question(tok, led: Ledger, r: int, where: float, among=None, record: int | None = None) -> Prompt:
    """The prompt of r + N + 2 tokens (its prefill ends at r + N) about a record, default the one at `where` of [0, r)."""
    recs = [i for i, p in led.at.items() if p < r - PAGE // 4 and (among is None or i in among)]
    i = recs[min(len(recs) - 1, int(where * len(recs)))] if record is None else record
    assert i in recs, i
    q = tok(ask_text(i), add_special_tokens=False).input_ids
    cut = r + N + 2 - len(q)
    assert r + KEEP <= cut <= len(led.ids), (r, len(q), len(led.ids))
    return Prompt(led.ids[:cut] + q, led.code[i], led.at[i] // PAGE)


class Doc:
    """One group's document of one size: three questions at r, and (chain) the next turn with two questions at r3."""

    def __init__(self, tok, seed: int, pages: int, records=(None, None, None)):
        self.r = pages * PAGE
        a = Ledger(tok, seed, self.r + N + 2)
        self.first = question(tok, a, self.r, 0.3)  # the turn that builds the prefix
        self.qs = [question(tok, a, self.r, f, record=i) for f, i in zip((0.1, 0.5, 0.95), records, strict=True)]
        self.r3 = self.r + GROW * PAGE
        # (more records on the same ledger; an earlier question with a canned reply here was copied as the answer: j53)
        b = Ledger(tok, seed + 1, self.r3 + N + 2, first=max(a.at) + 1, ids=a.ids)
        old, new = {i for i, p in a.at.items() if p < self.r}, set(b.at)
        b.at, b.code = {**a.at, **b.at}, {**a.code, **b.code}
        self.turn = question(tok, b, self.r3, 0.6, new)
        self.next = [question(tok, b, self.r3, 0.4, old), question(tok, b, self.r3, 0.3, new)]
        self.free = free(tok, b, self.r3)


def reference() -> dict:
    """REFERENCE: what the fp32 CPU reference model chooses on the long document, and the questions taken from it."""
    return json.loads(REFERENCE.read_text())


def documents(tok, pages: dict, ref: dict | None = None) -> dict:
    """{(group, size): Doc}: S and M a document per group, L (the last size) one document for all; ref: its questions."""
    *own, long = pages
    out = {(g, s): Doc(tok, 1000 * g + 10 * i, pages[s]) for i, s in enumerate(own) for g in GROUPS}
    one = Doc(tok, 10 * len(own), pages[long], *([ref["questions"]] if ref else []))
    return out | {(g, long): one for g in GROUPS}


def unlike(ref: dict, doc: Doc) -> list:
    """The questions whose prompts are not, token for token, the ones the reference answered."""
    by = {x["record"]: x["prompt"] for x in ref["asked"] if "prompt" in x}
    return [i for i, p in zip(ref["questions"], doc.qs, strict=True) if key_of(p.ids, "") != by.get(i)]


def filler(seed: int) -> list:
    """2,050 random ids: one chunk [0, 2048) and one snapshot, below the length that is spilled."""
    r = random.Random(seed)
    return [r.randrange(1000, 100000) for _ in range(PAGE + 2)]


def key_of(ids, salt) -> str:
    return hashlib.blake2b(array("i", ids).tobytes() + str(salt).encode(), digest_size=12).hexdigest()


# ---------------------------------------------------------------------------------------------- the service's side
def small_tier() -> None:
    """The prefill pool's host tier at TIER_ENV GiB, in the served proportions, in this process."""
    gb = float(os.environ[TIER_ENV])
    for name in {p.pd[0] for p in S.PROFILES.values() if p.pd}:
        p = S.PROFILES[name]
        if p.host_node_gb is not None:
            S.PROFILES[name] = dataclasses.replace(p, host_pool_gb=gb, host_node_gb=gb / 2, host_tier_gb=gb / 16)


def plant(cache, xfer, spec: dict) -> dict | None:
    """One rank's host copy of one entry made stale: a page gets the bytes of the rank's next page of the entry, or the KDA
    state another entry's. Runs on the helper thread, which owns the store."""
    if xfer.g != spec["group"] or xfer.t != spec["rank"]:
        return None
    hid = next(h.hid for h in cache.hosts[xfer.g].values() if h.salt == spec["salt"] and h.valid == spec["valid"])
    store = xfer.host.lanes[xfer.g].store

    def act() -> bool:
        ent = store[hid]
        if spec["fault"] == "page":
            mine = [p for c in sorted(ent["pages"]) for p in ent["pages"][c]]
            pairs = [(mine[spec["index"]], mine[(spec["index"] + 1) % len(mine)])]
        else:
            other = next(e for h, e in store.items() if h != hid)
            pairs = list(zip(ent["kda"], other["kda"], strict=True))
        changed = any(not bool((d == s).all()) for d, s in pairs)
        for d, s in pairs:
            d.copy_(s)
        return changed

    return dict(planted=spec["fault"], hid=hid, changed=xfer.pool().submit(act).result(timeout=120))


class ReadBack:
    """One host-tier lane's bytes read back from the device, beside the served copies: what a spill took, right after its own
    gathers and before anything can write those pages or that snapshot slot; and what a reload left in the request's own pages
    and KDA slot, right after its last scatter and before any prefill reads them. The two must be the same bytes. Read
    through gathers and host copies of its own (`.cpu()`), so a wrong host copy, a lost or late scatter, another entry's
    memory or another slot shows. The first, third, ... reload of an entry is read; the ones in between run as served."""

    def __init__(self, lane, rank: int, say):
        self.lane, self.dev, self.rank, self.say = lane, lane.dev, rank, say
        self.took, self.left, self.n = {}, {}, collections.Counter()  # {hid: {page | "kda": digest}}; {rid: [hid, forced, ..]}
        self.forced = False  # (from the first planted fault on: every reload is read, and marked)
        self.run_, self.spill_, self.land_ = lane.run, lane._spill, lane._land
        lane.run, lane._spill, lane._land = self.run, self.spill, self.land

    def run(self, ops: list) -> None:
        for op in ops:
            if op[0] == "fill_open":
                self.n[op[2]] += 1
                if self.forced or self.n[op[2]] % 2:
                    self.left[op[1]] = [op[2], self.forced, {}]
            elif op[0] == "fill_cancel":
                self.left.pop(op[1], None)
        self.run_(ops)

    def spill(self, units: list) -> None:
        self.spill_(units)
        for u in units:
            kind, hid, k, phys = u
            self.took.setdefault(hid, {}).update(self.pages(k, phys) if kind == "pages" else {"kda": self.kda(u)})

    def land(self, rid: int) -> None:
        wave, slot = self.lane.reloads[rid].wave
        self.land_(rid)
        if rid not in self.left:
            return
        hid, forced, got = self.left[rid]
        for k, phys, _ in wave:
            got.update(self.pages(k, phys))
        if slot is None:
            return
        del self.left[rid]
        got["kda"], took = self.kda_slot(slot), self.took.get(hid, {})
        self.say(dict(ev="bytes", rank=self.rank, g=self.lane.g, rid=rid, hid=hid, forced=forced, pages=len(got) - 1,
                      bad=sorted((str(k) for k in {**took, **got} if took.get(k) != got.get(k)))))

    # -- the reads
    def _digests(self, outs, per: int) -> list:
        import torch

        raw = [o if isinstance(o, bytes) else o.cpu().reshape(-1).view(torch.uint8).numpy() for o in outs]
        out = []
        for i in range(0, len(raw), per):
            h = hashlib.sha256()
            for x in raw[i:i + per]:
                h.update(x)
            out.append(h.hexdigest())
        return out

    def _room(self, unit) -> None:
        self.lane.rx._reap(room=self.dev.nbytes(unit))  # (within the export's bound on gather outputs)

    def pages(self, chunk: int, phys: list) -> dict:
        """{the rank's page of the entry: digest}."""
        if not phys:
            return {}
        self._room(u := ("pages", None, chunk, phys))
        outs, idx = self.dev.gather(u)
        n = len(phys) if hasattr(self.dev, "x") else 1  # (the stub's chunk holds the whole stripe: one digest)
        got = self._digests(outs, len(outs) // n)
        del outs, idx
        return {chunk * HOST_PAGES + i: d for i, d in enumerate(got)}

    def kda(self, unit) -> str:
        self._room(unit)
        outs, idx = self.dev.gather(unit)
        (got,) = self._digests(outs, len(outs))
        del idx
        return got

    def kda_slot(self, slot: int) -> str:
        """The same bytes from a request's KDA slot: the P->D export's region (conv, then the ssm by runs of layers)."""
        if not hasattr(self.dev, "x"):
            outs, idx = [pickle.dumps(self.dev.eng.kstate.get((self.dev.g, slot), "dirty"))], None
        else:
            self._room(("kda", None, None, None))
            outs, idx = self.dev.x.pack_kda(slot)
        (got,) = self._digests(outs, len(outs))
        del idx
        return got


def listen(attach, say):
    """pd_xfer.attach_rank with the prefill pool's admissions and prefill chunks reported. Rank 0 reports every group; the
    others their own group's admissions, for their host buffers' counters."""

    def attach_rank(sched, eng, ecfg, rank, *a, **kw):
        x = attach(sched, eng, ecfg, rank, *a, **kw)
        if sched.role != "prefill":
            return x
        cache, admit, launch = sched.cache, sched.cache.admit, eng.prefill_launch
        live: dict = {}  # (group, extent base) -> [rid, prefill end, chunks]
        reads = [ReadBack(lane, rank, say) for g, lane in x.host.lanes.items() if g == x.g] if x.host is not None else []

        def admitted(rid, prompt, salt, pre, *b, **kb):
            d = admit(rid, prompt, salt, pre, *b, **kb)
            if d.kind == "wait":
                return d
            if isinstance(salt, str) and salt.startswith(FAULT):
                for b in reads:
                    b.forced = True
                if out := plant(cache, x, json.loads(salt[len(FAULT):])):
                    say(dict(out, ev="fault", rank=rank))
            if rank == 0:
                live[d.group, d.entry.base] = [rid, pre, []]
            if rank == 0 or d.group == x.g:
                bufs = getattr(x.host.lanes[x.g].dev, "bufs", None) if x.host is not None else None
                say(dict(ev="admit", rid=rid, kind=d.kind, group=d.group, r=d.r, rank=rank,
                         hid=d.ops[0][1] if d.kind == "host" else None, host_drops=cache.stats["host_drops"],
                         bufs=dict(bufs.stats) if bufs is not None else None))
            return d

        def launched(items):
            shape = list(ecfg.prefill_shape([(it.start, len(it.ids)) for it in items if it is not None]))
            for g, it in enumerate(items):
                s = live.get((g, it.base)) if it is not None else None
                if s is not None:
                    s[2].append([it.start, len(it.ids), *shape])
                    if it.start + len(it.ids) >= s[1]:
                        say(dict(ev="chunks", rid=s[0], chunks=s[2]))
                        del live[g, it.base]
            return launch(items)

        cache.admit = admitted
        if rank == 0:
            eng.prefill_launch = launched
        return x

    return attach_rank


def rank_worker(argv: list) -> None:
    from merlin.serving.glm5_flash.service import pd_xfer, worker

    small_tier()

    def say(d: dict) -> None:
        sys.stdout.write(MARK + json.dumps(d) + "\n")
        sys.stdout.flush()

    pd_xfer.attach_rank = listen(pd_xfer.attach_rank, say)
    worker.main(argv)


def note_tokens(service, path: str) -> None:
    """Service.submit / on_tokens, with one line per finished request: its rid, its prompt's key and its token ids."""
    submit, on_tokens, live = service.submit, service.on_tokens, {}
    f = open(path, "a")  # noqa: SIM115 - for the process's life

    def submitted(self, ids, max_tokens, ignore_eos, safe=None, salt=None, place=None):
        req = submit(self, ids, max_tokens, ignore_eos, safe, salt, place)
        live[req.rid] = (key_of(ids, salt), [])
        return req

    def tokens(self, items):
        for rid, tok, fin in items:
            if rid in live:
                live[rid][1].append(tok)
                if fin is not None:
                    k, out = live.pop(rid)
                    f.write(json.dumps(dict(rid=rid, key=k, tokens=out, finish=fin)) + "\n")
                    f.flush()
        return on_tokens(self, items)

    service.submit, service.on_tokens = submitted, tokens


def serve(argv: list) -> None:
    """The service's own main, its ranks started through this module."""
    from merlin.serving.glm5_flash.service import frontend

    small_tier()
    note_tokens(frontend.Service, os.environ[TOKENS_ENV])
    popen = subprocess.Popen

    def spawn(cmd, *a, **kw):
        cmd = list(cmd)
        if WORKER in cmd:
            i = cmd.index(WORKER)
            cmd[i:i + 1] = [MODULE, "rank"]
        return popen(cmd, *a, **kw)

    frontend.subprocess = type("P", (), {**vars(subprocess), "Popen": staticmethod(spawn)})
    frontend.main(argv)


# ---------------------------------------------------------------------------------------------- the lines
def differ(a: list, b: list) -> int | None:
    """The first index at which two answers differ, None: equal."""
    if a == b:
        return None
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))


def pairs(xs: list, ys: list | None = None) -> dict:
    """Pairs of answers to the same prompt in the same group, within xs or of xs against ys."""
    by: dict = collections.defaultdict(lambda: ([], []))
    for k, rows in enumerate((xs, ys or [])):
        for a in rows:
            by[a["case"]][k].append(a)
    ps = [p for u, v in by.values() for p in (itertools.product(u, v) if ys is not None else itertools.combinations(u, 2))]
    bad = [dict(case=a["case"], at=i) for a, b in ps if (i := differ(a["tokens"], b["tokens"])) is not None]
    return dict(pairs=len(ps), differ=len(bad), which=bad[:12])


def pick(answers: list, arm: str, way: str | None = None) -> list:
    return [a for a in answers if a["arm"] == arm and (way is None or a["way"] == way)]


WAYS = ("alone", "four", "all")


def moved(answers: list, way: str) -> dict:
    """The prompts whose device-hit answers differ, at once among themselves or from the ones asked alone: {case: [which
    distinct answer each D at once is, 0: the one asked alone]}. No reload took part."""
    out = {}
    for case in dict.fromkeys(a["case"] for a in pick(answers, "D", way)):
        seen: list = []
        for a in pick(answers, "D", "alone") + pick(answers, "D", way):
            if a["case"] == case and a["tokens"] not in seen:
                seen.append(a["tokens"])
        if len(seen) > 1:
            out[case] = [seen.index(a["tokens"]) for a in pick(answers, "D", way) if a["case"] == case]
    return out


def floor(answers: list) -> dict:
    """The FLOOR's counts, the prompts that moved without a reload, and the line each way gets from them."""
    d = {w: pick(answers, "D", w) for w in WAYS}
    c, b = pick(answers, "C"), pick(answers, "Db")
    out = {"C-C": pairs(c), "C-D": pairs(c, d["alone"]), "b-b": pairs(b), "b-c": pairs(b, pick(answers, "Dc"))}
    out |= {f"D-D {w}": pairs(d[w]) for w in WAYS} | {f"D {w}-D alone": pairs(d[w], d["alone"]) for w in WAYS[1:]}
    clean = lambda *ks: all(out[k]["pairs"] and not out[k]["differ"] for k in ks)  # noqa: E731
    mates = {w: moved(answers, w) for w in WAYS[1:]}
    lines = {"alone": clean("D-D alone")} | {w: clean("D-D alone", f"D-D {w}", f"D {w}-D alone") for w in WAYS[1:]}
    lines["chain"] = clean("D-D alone", "C-C", "b-b", "b-c")
    return dict(counts=out, mates=mates, lines={k: "EXACT" if v else "OPEN" for k, v in lines.items()})


def way_result(line: str, ds: list, hs: list, apart=None) -> dict:
    """One way's reloads against its device hits under its line. apart (the ways of asking at once): the prompts that moved
    without a reload; the others are EXACT on an OPEN line too."""
    p = pairs(hs, ds)
    if not p["pairs"]:
        return dict(p, line=line, result="NONE")
    if line == "EXACT":
        return dict(p, line=line, result="FAIL" if p["differ"] else "EQUAL")
    seen: dict = collections.defaultdict(list)
    for a in ds:
        seen[a["case"]].append(a)
    new = [h for h in hs if all(h["tokens"] != d["tokens"] for d in seen[h["case"]])]
    lost = [h["case"] for h in new if (apart is not None and h["case"] not in apart)
            or (not h["ok"] and all(d["ok"] for d in seen[h["case"]]))]
    return dict(p, line=line, lost=lost[:12], result="FAIL" if lost else "OPEN")


REPEATS = {"cold": ("C", "four"), "alone": ("D", "alone"), "next turn": ("Db", "alone"), "four": ("D", "four"),
           "all": ("D", "all")}
READ = 0.9  # the share of the cold and device-hit answers that hold the code asked for


def repeats(answers: list, stub: bool = False) -> dict:
    """The plain control, without a reload (plan 15, after j45): the same prompt asked again with others in between.
    LINES, before data: FAIL if two answers to one prompt asked alone differ ("alone", "next turn": the same chunks, slot and
    rows, so nothing but a leftover can move them), or if under READ of the C, D and Db answers hold the code asked for. A
    difference of "cold", "four" or "all" is reported: there the other groups' rows and the decode steps' mates may differ.
    (stub: its answers are no text, so READ does not apply.)"""
    out = {}
    for name, (arm, way) in REPEATS.items():
        first, bad, n = {}, [], 0
        for a in pick(answers, arm, way):
            b = first.setdefault(a["case"], a)
            if b is not a:
                n += 1
                if (at := differ(b["tokens"], a["tokens"])) is not None:
                    bad.append(dict(case=a["case"], at=at, texts=[b.get("text"), a.get("text")]))
        out[name] = dict(pairs=n, differ=bad)
    asked = [a["ok"] for arm in ("C", "D", "Db") for a in pick(answers, arm) if a["ok"] is not None]
    out["right"] = [sum(asked), len(asked)]
    sizes: dict = collections.defaultdict(list)
    for a in answers:
        if a["arm"] in ("C", "D", "Db") and a["ok"] is not None:
            sizes[a["case"].split()[1] + (" next turn" if a["arm"] == "Db" else "")].append(a["ok"])
    out["right_by_size"] = {k: [sum(v), len(v)] for k, v in sizes.items()}  # (where a low share comes from)
    why = [f"repeats {k}: {len(out[k]['differ'])} of {out[k]['pairs']} differ" for k in ("alone", "next turn")
           if out[k]["differ"]]
    if not stub and sum(asked) < READ * len(asked):
        why.append(f"only {sum(asked)} of {len(asked)} answers hold the code asked for")
    short = [k for k in REPEATS if not out[k]["pairs"]]
    return dict(out, why=why, result="FAIL" if why else f"NONE: no pairs of {short}" if short else "PASS")


def show(answers: list, rep: dict) -> None:
    """The log's readable part: the first answer to every prompt, then every pair of repeats that differs."""
    seen = set()
    for a in answers:
        if (k := (a["arm"], a["case"])) not in seen:
            seen.add(k)
            print("TEXT", a["arm"], a["case"], {True: "right", False: "NOT RIGHT", None: "free"}[a["ok"]],
                  repr(a.get("text", "")[:160]), flush=True)
    for name in REPEATS:
        print("REPEAT", name, rep[name]["pairs"], "pairs,", len(rep[name]["differ"]), "differ", flush=True)
        for d in rep[name]["differ"]:
            print("  ", d["case"], "at token", d["at"], *(repr(x) for x in d["texts"]), flush=True)
    for way in WAYS[1:]:
        for case, which in moved(answers, way).items():
            ds, hs = ([a for a in pick(answers, arm, way) if a["case"] == case] for arm in "DH")
            one = [a for a in pick(answers, "D", "alone") if a["case"] == case]
            print("MATES", way, case, "moved without a reload: D at once", which, "(0: as alone), right",
                  [a["ok"] for a in one + ds], "reloads equal to a D", [any(h["tokens"] == a["tokens"] for a in one + ds)
                                                                      for h in hs], flush=True)
    print("REPEATS", rep["result"], rep["why"], "right", rep["right"], json.dumps(rep["right_by_size"]), flush=True)


DEVICE = ("inplace", "copy")
KINDS = {"C": ("miss",), "D": DEVICE, "Db": DEVICE, "Dc": DEVICE, "Da": DEVICE, "H": ("host",), "Ha": ("host",)}
BUILT = {("a", "first"): ("miss",), ("a", "turn"): ("host",)}  # how a chain document's turns are admitted (b, c: below)


def builds_off(builds: list) -> list:
    """What is wrong with the chain documents' builds: a, b and c must have run alone, through the same chunks in the same
    compiled shapes, a's next turn from a reload and the others' from the device."""
    bad, by = [], collections.defaultdict(dict)
    for x in builds:
        by[x["case"], x["what"]][x["salt"]] = json.dumps(x["chunks"])
        want = BUILT.get((x["salt"], x["what"]), ("miss",) if x["what"] == "first" else DEVICE)
        if x["kind"] not in want or x["r"] != x["want_r"] or x["mates"]:
            bad.append(f"build {x['salt']} {x['case']} {x['what']}: {x['kind']} at {x['r']}, {x['mates']} beside it")
    for k, v in by.items():
        if set(v) != set(SALTS) or len(set(v.values())) > 1:
            bad.append(f"builds {k}: other chunks or compiled shapes {sorted(v.items())}")
    return bad if by else ["no builds recorded"]


def invalid(res: dict, answers: list) -> list:
    bad = []
    for a in answers:
        if a["kind"] not in KINDS[a["arm"]] or a["r"] != a["want_r"] or a["cached"] != a["want_r"] \
                or a["group"] != a["g"] or a["place"] != [a["g"], a["g"]]:
            bad.append(f"{a['arm']} {a['case']}: admitted {a['kind']} at {a['r']} in group {a['group']}, not at {a['want_r']}")
    chunks: dict = collections.defaultdict(set)
    for a in answers:
        if a["arm"] != "C":
            chunks[a["case"]].add(json.dumps([c[:2] for c in a["chunks"]]))
            if a["way"] == "alone":  # (nothing beside it: the compiled shapes too)
                chunks[a["case"] + " alone"].add(json.dumps(a["chunks"]))
    bad += [f"{k}: other prefill chunks {sorted(v)}" for k, v in chunks.items() if len(v) > 1]
    bad += builds_off(res["builds"])
    bad += [f"counters of {k}: {v}" for k, v in res["counters"].items() if v["sent"] != v["server"]]
    if not res["host"]["drops"]:
        bad.append("no host entry was dropped")
    if not res["stub"] and not (res["host"]["reused"] and all(v > 0 for v in res["host"]["reused"].values())
                                and len(res["host"]["reused"]) == 32):
        bad.append(f"ranks that reused host memory: {res['host']['reused']}")
    return bad


def verdict(res: dict, answers: list) -> dict:
    """LINES on the results."""
    if res.get("error"):
        return dict(verdict="INVALID", why=[res["error"]])
    if bad := invalid(res, answers):
        return dict(verdict="INVALID", why=bad[:20], n=len(bad))
    lines = res["floor"]["lines"]
    ways = {w: way_result(lines[w], pick(answers, "D", w) + (pick(answers, "D", "alone") if w != "alone" else []),
                          pick(answers, "H", w), res["floor"]["mates"].get(w)) for w in WAYS}
    b = pick(answers, "Db")
    ways["chain"] = way_result(lines["chain"], b + pick(answers, "Dc"), pick(answers, "Da") + pick(answers, "Ha"))
    out = dict(ways=ways, mates=res["floor"]["mates"], cold=pairs(pick(answers, "C"), pick(answers, "H", "alone")))
    fails = [w for w, v in ways.items() if v["result"] == "FAIL"]
    if fails or (again := repeats(answers, res["stub"])["why"]):
        why = [f"{w}: {ways[w]['which']} {ways[w].get('lost', '')}" for w in fails]
        return dict(out, verdict="FAIL", why=why or again)
    why = [f"{w}: {v['result']}" for w, v in ways.items() if v["result"] != "EQUAL"]
    if not res["stub"]:
        for k in ("page", "kda"):
            n = sum(1 for f in res["faults"] if f["fault"] == k and f["changed"] and f["kind"] == "host"
                    and f["at"] is not None)
            if n < CONTROLS:
                why.append(f"planted {k} faults seen in {n} groups")
    return dict(out, verdict="INCONCLUSIVE" if why else "PASS", why=why)


LINES_BYTES = (
    "frozen before data; beside LINES, which it does not change. Every rank reads back from the device what a spill took from "
    "its pages and its KDA snapshot slot, and what the first, third, ... reload of that entry left in the request's own pages "
    "and KDA slot. FAIL: one page or KDA state of one reload on one rank that is not the bytes its spill took. INVALID: a "
    "document's entry that a compared answer was reloaded from without a read on each of its group's 8 ranks. The planted "
    "faults: at the reload after each, the planted rank must report exactly the planted page, or the KDA state, and the "
    "group's other ranks nothing, else INCONCLUSIVE. PASS: none of these")


def bytes_result(answers: list, reads: list, faults: list, tp: int = 8) -> dict:
    """LINES_BYTES on the ranks' reports (tp: a group's ranks, 1 on the stub)."""
    clean, bad = [e for e in reads if not e["forced"]], []
    wrong = [e for e in clean if e["bad"] or not e["pages"]]
    seen = collections.defaultdict(set)
    for e in clean:
        seen[e["g"], e["hid"]].add(e["rank"] % tp)
    want = sorted({(a["g"], a["hid"]) for a in answers if a["kind"] == "host"})
    short = [dict(g=g, hid=h, ranks=sorted(seen[g, h])) for g, h in want if len(seen[g, h]) < tp]
    for f in faults:
        got = {e["rank"] % tp: e["bad"] for e in reads if e["forced"] and e["rid"] == f.get("rid")}
        exp = {t: ([str(f["index"]) if f["fault"] == "page" else "kda"] if t == f["rank"] else []) for t in range(tp)}
        if got != exp:
            bad.append(dict(fault=f["fault"], group=f["group"], got=got))
    out = dict(reloads=len({(e["g"], e["rid"]) for e in clean}), reads=len(clean), pages=sum(e["pages"] for e in clean),
               entries=len(want), wrong=wrong[:12], short=short[:12], faults=len(faults) - len(bad), unseen=bad)
    return dict(out, result="FAIL" if wrong else "INVALID" if short or not want else "INCONCLUSIVE" if bad or not faults
                else "PASS")


# ---------------------------------------------------------------------------------------------- the client
class Records:
    """What the service reported, read as it grows."""

    def __init__(self, logs: Path):
        self.logs, self.pos, self.rest = logs, collections.Counter(), {}
        self.admits, self.chunks, self.tokens = {}, {}, collections.defaultdict(list)
        self.bufs: dict = {}
        self.faults: list = []
        self.bytes: list = []
        self.drops = 0

    def _new(self, path: Path) -> list:
        if not path.is_file():
            return []
        with open(path, "rb") as f:
            f.seek(self.pos[path])
            data = self.rest.get(path, b"") + f.read()
            self.pos[path] = f.tell()
        *lines, self.rest[path] = data.split(b"\n")
        return [x.decode(errors="replace") for x in lines]

    def read(self, ranks: bool = False) -> None:
        for p in sorted(self.logs.glob("rank_r0_*.log")) if ranks else [self.logs / "rank_r0_00.log"]:
            for line in self._new(p):
                if not line.startswith(MARK):
                    continue
                d = json.loads(line[len(MARK):])
                if d["ev"] == "fault":
                    self.faults.append(d)
                elif d["ev"] == "bytes":
                    self.bytes.append(d)
                elif d["ev"] == "chunks":
                    self.chunks[d["rid"]] = d["chunks"]
                else:
                    if d["rank"] == 0:
                        self.admits[d["rid"]] = d
                        self.drops = max(self.drops, d["host_drops"])
                    if d["bufs"] is not None:
                        self.bufs[d["rank"]] = d["bufs"]
        for line in self._new(self.logs / "tokens.jsonl"):
            d = json.loads(line)
            self.tokens[d["key"]].append(d)

    def of(self, key: str, nth: int, wait_s: float = 20.0) -> tuple[dict, dict, list]:
        t0 = time.time()
        while True:
            self.read()
            if len(self.tokens[key]) > nth and (t := self.tokens[key][nth])["rid"] in self.chunks:
                return t, self.admits[t["rid"]], self.chunks[t["rid"]]
            if time.time() - t0 > wait_s:
                raise RuntimeError(f"no record of request {key} #{nth}")
            time.sleep(0.05)


class Client:
    def __init__(self, base: str, logs: Path, out: Path, new: int = NEW):
        self.base, self.rec, self.out, self.new = base, Records(logs), out, new
        self.count, self.answers = collections.Counter(), []
        self.pool = ThreadPoolExecutor(32)
        self.sent = collections.Counter()

    def _post(self, ids, salt, g, n) -> dict:
        return http(self.base + "/v1/completions", dict(
            model=S.MODEL_ID, prompt=ids, max_tokens=n, temperature=0, ignore_eos=True, cache_salt=salt, glm_place=[g, g]),
            timeout=1800)

    def _all(self, reqs: list, n: int) -> list:
        """reqs [(ids, salt, group)] at once -> [(response, tokens, admission, chunks)]."""
        keys = [key_of(ids, salt) for ids, salt, _ in reqs]
        assert len(set(keys)) == len(keys)
        futs = [self.pool.submit(self._post, ids, salt, g, n) for ids, salt, g in reqs]
        out = []
        for k, f in zip(keys, futs, strict=True):
            r = f.result()
            out.append((r, *self.rec.of(k, self.count[k])))
            self.count[k] += 1
            self.sent[{"miss": "misses", "host": "host_hits"}.get(out[-1][2]["kind"], "device_hits")] += 1
        return out

    def ask(self, arm: str, way: str, cases: list) -> None:
        """cases [(group, case name, Prompt, salt, r)], asked at once."""
        got = self._all([(p.ids, salt, g) for g, _, p, salt, _ in cases], self.new)
        with open(self.out / "answers.jsonl", "a") as f:
            for (g, name, p, _, r), (resp, t, a, ch) in zip(cases, got, strict=True):
                text, use = resp["choices"][0]["text"], resp["usage"]
                row = dict(arm=arm, way=way, case=f"g{g} {name}", g=g, tokens=t["tokens"], ok=None if p.want is None else p.want in text, kind=a["kind"],
                           r=a["r"], want_r=0 if arm == "C" else r, group=a["group"], hid=a["hid"], rid=a["rid"],
                           cached=use["prompt_tokens_details"]["cached_tokens"], place=use["glm_place"], chunks=ch, text=text)
                self.answers.append(row)
                f.write(json.dumps(row) + "\n")

    def plain(self, reqs: list) -> list:
        return [dict(kind=a["kind"], r=a["r"], chunks=ch) for _, _, a, ch in self._all(reqs, 1)]

    def server(self) -> dict:
        s = http(self.base + "/state", timeout=60)["replicas"][0].get("prefix_cache") or {}
        return dict(misses=s.get("misses", 0), host_hits=s.get("host_hits", 0),
                    device_hits=s.get("inplace", 0) + s.get("copies", 0))


def plan(docs: dict) -> dict:
    """The asks by phase: {phase: [(arm, way, cases)]}. docs {(group, size): Doc}."""
    sizes = list(dict.fromkeys(s for _, s in docs))
    q = lambda g, s, k, salt="a": (g, f"{s} q{k}", docs[g, s].qs[k], f"g{g}{salt}", docs[g, s].r)  # noqa: E731
    n = lambda g, s, k, salt: (g, f"{s} next{k}", docs[g, s].next[k], f"g{g}{salt}", docs[g, s].r3)  # noqa: E731
    cold = []
    for s in sizes:
        for k in range(3 if s == sizes[0] else 1):
            for rep in range(2):
                cold.append(("C", "four", [(g, f"{s} q{k}", docs[g, s].qs[k], f"g{g}cold{s}{k}{rep}", docs[g, s].r)
                                           for g in GROUPS]))
    same = {}
    for arm in "DH":
        same[arm] = [(arm, "alone", [q(g, s, k)]) for _ in range(2) for s in sizes for k in range(3) for g in GROUPS]
        same[arm] += [(arm, "four", [q(g, s, 0) for g in GROUPS]) for _ in range(2) for s in sizes]
        same[arm] += [(arm, "all", [q(g, s, k) for k in (1, 2) for s in sizes for g in GROUPS])
                      for _ in range(3 if arm == "D" else 2)]
    w = lambda g, salt: (g, f"{sizes[1]} free", docs[g, sizes[1]].free, f"g{g}{salt}", docs[g, sizes[1]].r3)  # noqa: E731
    chain = lambda arm, salt, reps: [(arm, "alone", [x]) for _ in range(reps) for x in  # noqa: E731
                                     [n(g, s, k, salt) for s in sizes[:2] for k in range(2) for g in GROUPS]
                                     + [w(g, salt) for g in GROUPS]]
    return dict(cold=cold, D=same["D"], H=same["H"], Db=chain("Db", "b", 2), Dc=chain("Dc", "c", 1), Da=chain("Da", "a", 1),
                Ha=chain("Ha", "a", 2))


def run(c: Client, docs: dict, res: dict, faults: bool, save, at_once: int = 1) -> None:
    """The phases, in order; res gets the floor before the first reload. at_once: the chain documents built together (1; the
    tests show what 4 did)."""
    todo, seeds = plan(docs), itertools.count(10 ** 6)
    sizes = list(dict.fromkeys(s for _, s in docs))

    def phase(name: str, fn) -> None:
        t0, s0, c.sent = time.time(), c.server(), collections.Counter()
        fn()
        want = {k: c.sent[k] for k in s0}
        t1 = time.time()
        while (got := {k: v - s0[k] for k, v in c.server().items()}) != want and time.time() - t1 < 20:
            time.sleep(0.2)  # (the leader sends its counters when its pool turns idle)
        res["counters"][name] = dict(sent=want, server=got)
        res["seconds"][name] = round(t1 - t0, 1)
        print("phase", name, res["seconds"][name], "s", json.dumps(res["counters"][name]), flush=True)
        save()

    def asks(name: str) -> None:
        phase(name, lambda: [c.ask(*x) for x in todo[name]])

    def evict() -> None:
        for _ in range(FILLERS // FILL_AT_ONCE):
            c.plain([(filler(next(seeds)), "fill", g) for g in GROUPS for _ in range(FILL_AT_ONCE)])

    def turns(salt: str, what: str, at_once: int = 1) -> None:
        """A turn of every chain document of one salt, each request on its own: the chunks' compiled shapes depend on every
        group in the step, and the salts' builds must have the same ones."""
        for s in sizes[:2]:
            for i in range(0, len(GROUPS), at_once):
                gs = GROUPS[i:i + at_once]
                got = c.plain([(getattr(docs[g, s], what).ids, f"g{g}{salt}", g) for g in gs])
                res["builds"] += [dict(x, salt=salt, case=f"g{g} {s}", what=what, mates=len(gs) - 1,
                                       want_r=0 if what == "first" else docs[g, s].r) for g, x in zip(gs, got, strict=True)]

    asks("cold")
    for x in SALTS:
        phase(f"build {x}", lambda: turns(x, "first", at_once))  # noqa: B023 - called at once
    phase("build a, long", lambda: c.plain([(docs[g, sizes[2]].first.ids, f"g{g}a", g) for g in GROUPS]))
    for x in SALTS[1:]:
        phase(f"next turn {x}", lambda: turns(x, "turn", at_once))  # noqa: B023
    asks("Db")
    asks("Dc")
    asks("D")
    res["floor"] = floor(c.answers)
    print("FLOOR", json.dumps(res["floor"]), flush=True)
    save()
    phase("evict", evict)
    asks("H")
    c.rec.read(ranks=True)
    res["bufs_after_reloads"] = dict(c.rec.bufs)
    phase("next turn a, reloaded", lambda: turns("a", "turn", at_once))
    asks("Da")
    phase("evict again", evict)
    asks("Ha")
    c.rec.read(ranks=True)
    res["host"] = dict(drops=c.rec.drops, reused={r: b["reused"] for r, b in sorted(c.rec.bufs.items())}, bufs=c.rec.bufs)
    save()
    if not faults:
        return
    ref = {a["case"]: a for a in pick(c.answers, "Ha")}  # (the same reload, before the fault)
    asked, c.answers = c.answers, []  # (these answers are no evidence for the lines)
    try:
        for g in GROUPS:
            for fault, s in (("page", sizes[0]), ("kda", sizes[1])):
                d = docs[g, s]
                spec = dict(fault=fault, group=g, salt=f"g{g}a", valid=d.r3, rank=d.next[0].page % 8 if fault == "page" else
                            (2 * g + 1) % 8, index=d.next[0].page // 8)
                c.plain([(filler(next(seeds)), FAULT + json.dumps(spec), g)])
                c.ask("fault", "alone", [(g, f"{s} next0", d.next[0], f"g{g}a", d.r3) if fault == "page" else
                                         (g, f"{s} free", d.free, f"g{g}a", d.r3)])
                a = c.answers[-1]
                c.rec.read(ranks=True)
                done = c.rec.faults[-1] if len(c.rec.faults) == len(res["faults"]) + 1 else {}
                res["faults"].append(dict(spec, changed=done.get("changed", False), kind=a["kind"], ok=a["ok"],
                                          rid=a["rid"], at=differ(a["tokens"], ref[a["case"]]["tokens"])))
                save()
    finally:
        c.answers = asked


def unfit(profile: str) -> list:
    """What of this commit's profile the phases do not fit (the service is not started then)."""
    prof = S.PROFILES[profile]
    if not prof.pd:
        return [f"{profile} is no P/D deployment"]
    p = S.PROFILES[prof.pd[0]]
    need = {"snapshot slots < fillers": 0 < p.kda_snaps < FILLERS, "chunk": p.chunk == PAGE,
            "one chunk past the prefix, not a small one": max(p.small_prefill, default=0) < N <= p.chunk,
            "one chunk size at every depth": not p.long_from, "a node budget": p.host_node_gb is not None,
            "threaded host tier": bool(p.host_threads), "MTP": prof.mtp_k > 0}
    return [k for k, ok in need.items() if not ok]


def service_command(profile: str, port: int, logs: Path) -> list:
    return [sys.executable, "-m", MODULE, "serve", "--profile", profile, "--host", "127.0.0.1", "--port", str(port),
            "--log-dir", str(logs)]


def main(a) -> int:
    out = Path(a.out).resolve()
    logs = out / "service"
    logs.mkdir(parents=True)
    print("LINES", LINES, flush=True)
    print("LINES BYTES", LINES_BYTES, flush=True)
    if bad := unfit(a.profile):
        print(f"{a.profile} does not fit this bench: {bad}")
        return 2
    stub = S.stub_enabled()
    res: dict = dict(lines=LINES, lines_bytes=LINES_BYTES, profile=a.profile, tier_gb=a.tier_gb, stub=stub, counters={},
                     seconds={}, faults=[], builds=[], floor=None, host=None)
    save = lambda: (out / "result.json").write_text(json.dumps(res, indent=1))  # noqa: E731
    from transformers import AutoTokenizer

    from merlin.serving.glm5_flash.service.frontend import _free_port

    tok = AutoTokenizer.from_pretrained(os.environ.get("GLM_MODEL_DIR", "/model"))
    pages = dict(zip(PAGES, (int(x) for x in a.pages.split(",")), strict=True))
    ref = reference()
    docs = documents(tok, pages, ref if pages["L"] == ref["pages"] else None)
    if pages["L"] == ref["pages"] and (bad := unlike(ref, docs[0, "L"])):
        print(f"the prompts about records {bad} are not the ones the reference answered")
        return 2
    port = _free_port()
    base = f"http://127.0.0.1:{port}"
    env = dict(os.environ, GLM_MTP_ACCEPT="real", GLM_DEBUG_PLACE="1")
    env |= {TIER_ENV: str(a.tier_gb), TOKENS_ENV: str(logs / "tokens.jsonl")}
    for k in ("GLM_MTP", "GLM_HOST_TIER_GB"):  # (the profile's own draft length; the tier is TIER_ENV's)
        env.pop(k, None)
    t0 = time.time()
    with open(out / "service.log", "w") as f:
        svc = subprocess.Popen(service_command(a.profile, port, logs), stdout=f, stderr=subprocess.STDOUT,
                               start_new_session=True, env=env)
    c = Client(base, logs, out)
    try:
        while True:
            if svc.poll() is not None:
                raise RuntimeError(f"the service exited {svc.returncode} before it was ready")
            if time.time() - t0 > a.ready_s:
                raise RuntimeError(f"the service was not ready after {a.ready_s:.0f} s")
            try:
                if http(base + "/health")["ready"]:
                    break
            except OSError:  # (not listening yet, or 503: warming up)
                pass
            time.sleep(3)
        res["ready_s"] = round(time.time() - t0)
        res["spec"] = http(base + "/state", timeout=60).get("spec")
        if (res["spec"] or {}).get("accept_mode") != "real":
            raise RuntimeError(f"not real acceptance: {res['spec']}")
        run(c, docs, res, not stub, save)
    except Exception as e:  # noqa: BLE001 - the verdict says what is missing
        res["error"] = f"{type(e).__name__}: {e}"
    finally:
        if svc.poll() is None:
            os.killpg(svc.pid, signal.SIGTERM)
            try:
                svc.wait(90)
            except subprocess.TimeoutExpired:
                os.killpg(svc.pid, signal.SIGKILL)
    res["right"] = {arm: [sum(xs), len(xs)] for arm in KINDS
                    if (xs := [x["ok"] for x in pick(c.answers, arm) if x["ok"] is not None])}
    res["repeats"] = repeats(c.answers, stub)
    res["result"] = verdict(res, c.answers)
    c.rec.read(ranks=True)
    res["bytes"] = bytes_result(c.answers, c.rec.bytes, res["faults"], 1 if stub else 8)
    save()
    show(c.answers, res["repeats"])
    print("RESULT", json.dumps(res["result"]), "right answers", json.dumps(res["right"]), "faults", json.dumps(res["faults"]),
          "seconds", json.dumps(res["seconds"]), flush=True)
    print("RESULT BYTES", json.dumps(res["bytes"]), flush=True)
    return 0 if res["result"]["verdict"] == "PASS" and res["bytes"]["result"] in ("PASS", "INCONCLUSIVE" if stub else "PASS") \
        else 1  # (the stub plants no fault)


if __name__ == "__main__":
    if sys.argv[1:2] == ["rank"]:
        rank_worker(sys.argv[2:])
    elif sys.argv[1:2] == ["serve"]:
        serve(sys.argv[2:])
    else:
        ap = argparse.ArgumentParser()
        ap.add_argument("--out", required=True)
        ap.add_argument("--profile", default="AGENTX_UC_C64")
        ap.add_argument("--tier-gb", type=float, default=32.0)
        ap.add_argument("--pages", default=",".join(map(str, PAGES.values())))  # the reuse points of S, M, L
        ap.add_argument("--ready-s", type=float, default=4200)
        sys.exit(main(ap.parse_args()))
