"""TEST-ONLY CPU stand-in for `glmflash.neuron.engine.engine.Engine`, used only when GLM_SERVICE_TEST_STUB=1.

Same launch/collect API and shapes as the engine, no model: request r's output is its own prompt P repeated (output
index k is P[k % len(P)]), so outputs depend only on the request itself and an EOS id inside the prompt produces a
natural EOS stop. The worker registers each slot's full prompt at admission (`on_admit`, wired only under the test
flag), and every launch is checked against it: prefill chunks must carry P[start:start + n] in order from 0 and cover
P[:L-1] (P when L == 1); every decode row must feed the next position of its slot with the token the model would see
there: P[L-1] at position L-1 (whose output is generated token 1), then output k-1 at position L-1+k. A prefill head
output is the first token only for a one-token prompt; any other chunk returns POISON, which no correct schedule
emits or feeds. Launch returns at once and `collect` sleeps until a fixed step time has passed, like a device step
overlapping host work.

AgentX stage 1 (prefix reuse, an engine config with kda_snaps): the stub also models what the device would read. Per
DP group a token arena (arena index -> the token whose KV sits there: prefill chunks, decode rows and verify rows write
it at base + position) and per KDA slot / snapshot slot a state (the token tuple it has consumed; "dirty" once a decode
or verify touched it). A prefill chunk at start > 0 must find its prompt's tokens [0, start) at base + p in the arena
and its slot's KDA state equal to prompt[:start]; `run_ops` applies the scheduler's ops (page copies, snapshots,
restores) to this model. So a reuse that would let a request read another request's (or a stale) prefix fails here.

Round 13: a handle also carries `streams`, a stand-in for the rank's final residual streams of its rows (bf16 [rows, 4]
from the fed tokens and positions of its tp row slice: slot-independent, so the startup determinism self-test sees
equal outputs for equal inputs). TEST-ONLY: GLM_SELFTEST_INJECT=<determinism case>:fail makes the LAST rank flip one
bit of its streams on every second launch of that case's kind (prefill / decode bucket 16 / 8, on slots > 0), i.e. a
nondeterministic rank the test must catch on every rank (combined over the replica).
"""

from __future__ import annotations

import os
import time

POISON = 0  # prefill head output of a chunk that does not end the prompt: never emitted, never fed back
INJECT_ENV = "GLM_SELFTEST_INJECT"  # = selftest.INJECT_ENV (this module stays importable without the self-test)
_NONDET_KINDS = {"determinism_prefill": "prefill", "determinism_decode_b16": "decode16",
                 "determinism_decode_b8": "decode8"}


class _Handle:
    __slots__ = ("kind", "out", "shape", "deadline", "streams", "collected", "blocks")

    def __init__(self, kind, out, shape, deadline, streams=None):
        self.kind, self.out, self.shape, self.deadline, self.streams = kind, out, shape, deadline, streams
        self.collected = False
        self.blocks = None  # spec: per group, each block's request slot (plan 15: a pipelined row stays in its block)


class StubEngine:
    halves, l64, l64spec = 1, None, None  # (no latency layout: the CPU stub decodes on its "dp" layout)

    def __init__(self, ecfg, rank: int, world: int, log=print):
        assert world == ecfg.world
        self.ecfg, self.rank, self.world, self.dp, self.log = ecfg, rank, world, ecfg.dp, log
        self.prompts: dict[tuple[int, int], list[int]] = {}  # (group, slot) -> full prompt of its request
        self.next_pos: dict[tuple[int, int], int] = {}  # (group, slot) -> next position to fill
        self.step_s = {"prefill": float(os.environ.get("GLM_STUB_PREFILL_MS", "40")) / 1e3,
                       "decode": float(os.environ.get("GLM_STUB_DECODE_MS", "20")) / 1e3}
        # decode steps of the 16-row bucket (the cap probe times them): default = the 8-row bucket's step time
        self.step_s["decode16"] = float(os.environ.get("GLM_STUB_DECODE16_MS", "0") or 0) / 1e3 or self.step_s["decode"]
        self.weight_bytes = 0
        self.pool_bytes = 0
        self.fail_warmup = os.environ.get("GLM_STUB_FAIL") == "warmup" and rank == world - 1
        bad, _, kind = os.environ.get(INJECT_ENV, "").partition(":")
        self.nondet = _NONDET_KINDS.get(bad) if (kind == "fail" and rank == world - 1) else None
        self.launches: dict[str, int] = {}  # launch kind -> launches on slots > 0 (the nondeterminism injection)
        self.model_state = bool(getattr(ecfg, "kda_snaps", 0))  # AgentX stage 1: arena / KDA state model
        self.arena: list[dict[int, int]] = [{} for _ in range(self.dp)]
        self.kstate: dict[tuple[int, int], object] = {}  # (group, KDA slot) -> consumed tokens (tuple) | "dirty"
        self.snapst: dict[tuple[int, int], object] = {}  # (group, snapshot slot) -> a copied state
        self.ops_run: list = []
        self.host: dict[int, dict] = {}  # plan 2: host tier entry -> {chunk: page token lists, "snap": state}

    def on_admit(self, group: int, slot: int, prompt, start: int = 0) -> None:
        """Test-only hook: the scheduler admitted a request with `prompt` to (group, slot); AgentX stage 1: its prefill
        starts at `start` (a reused prefix)."""
        assert 0 <= group < self.dp and slot > 0 and len(prompt) >= 1
        self.prompts[(group, slot)] = list(prompt)
        self.next_pos[(group, slot)] = start

    # ------------------------------------------------------------------ AgentX stage 1: the device-state model
    def run_ops(self, ops, sync: bool = True) -> None:
        assert len(ops) == self.dp
        for g, lst in enumerate(ops):
            for op in lst:
                self.ops_run.append((g,) + tuple(op))
                if not self.model_state:
                    continue
                kind = op[0]
                if kind == "copy":
                    ar = self.arena[g]
                    vals = {}
                    for sp, dp_ in zip(op[1], op[2]):
                        for t in range(2048):
                            vals[dp_ * 2048 + t] = ar.get(sp * 2048 + t)
                    for k, v in vals.items():
                        if v is None:
                            ar.pop(k, None)
                        else:
                            ar[k] = v
                elif kind == "snap":
                    self.snapst[(g, op[2])] = self.kstate.get((g, op[1]), "dirty")
                elif kind == "restore":
                    self.kstate[(g, op[2])] = self.snapst.get((g, op[1]), "dirty")
                elif kind == "spill":  # plan 2 (host tier): logical pages -> host chunk op[2] of entry op[1]
                    ar = self.arena[g]
                    self.host.setdefault(op[1], {})[op[2]] = [[ar.get(p * 2048 + t) for t in range(2048)]
                                                              for p in op[3]]
                elif kind == "spill_snap":
                    self.host.setdefault(op[1], {})["snap"] = self.snapst.get((g, op[2]), "dirty")
                elif kind == "fill":
                    pages = self.host[op[1]][op[2]]
                    assert len(pages) == len(op[3]), op
                    ar = self.arena[g]
                    for p, vals in zip(op[3], pages):
                        for t, v in enumerate(vals):
                            if v is None:
                                ar.pop(p * 2048 + t, None)
                            else:
                                ar[p * 2048 + t] = v
                elif kind == "fill_snap":  # (read: the entry is kept until its "hdrop", as the engine's)
                    self.kstate[(g, op[2])] = self.host[op[1]]["snap"]
                elif kind == "hdrop":  # (one store for every group here, unlike a rank's: the self-test's round
                    self.host.pop(op[1], None)  # trip drops the same entry ids in each group)
                else:
                    raise AssertionError(op)

    def _write(self, g: int, base: int, pos: int, tok: int) -> None:
        if self.model_state:
            self.arena[g][base + pos] = tok

    def _touch(self, g: int, slots) -> None:
        if self.model_state:
            for k in slots:
                if k:
                    self.kstate[(g, k)] = "dirty"

    def _check_prefix(self, g: int, it, p) -> None:
        """A prefill chunk at start > 0 reads the arena [base, base + start) and continues its slot's KDA state."""
        if not self.model_state or it.slot == 0:
            return
        base = int(getattr(it, "base", 0) or 0)
        if it.start > 0:
            ar = self.arena[g]
            bad = [q for q in range(it.start) if ar.get(base + q) != p[q]]
            assert not bad, ("arena prefix differs from the prompt", g, it.slot, base, it.start, bad[:5],
                             [ar.get(base + q) for q in bad[:5]], [p[q] for q in bad[:5]])
            st = self.kstate.get((g, it.slot))
            assert st == tuple(p[:it.start]), ("KDA state is not the prompt prefix", g, it.slot, it.start,
                                               st if st == "dirty" or st is None else len(st))
        for i, t in enumerate(it.ids):
            self._write(g, base, it.start + i, t)
        self.kstate[(g, it.slot)] = tuple(p[:it.start + len(it.ids)])

    def prefill_launch(self, items) -> _Handle:
        assert len(items) == self.dp
        if self.fail_warmup:
            raise RuntimeError("GLM_STUB_FAIL=warmup: injected warm-up failure")
        shape = ("prefill",) + self.ecfg.prefill_shape([(it.start, len(it.ids)) for it in items if it])
        out = []
        for g, it in enumerate(items):
            if it is None:
                out.append(None)
                continue
            if it.slot == 0:  # warm-up on the scratch slot
                out.append(0)
                continue
            p, key = self.prompts[(g, it.slot)], (g, it.slot)
            n, pre = len(it.ids), len(p) - 1 if len(p) >= 2 else len(p)
            assert it.start == self.next_pos[key], ("chunk out of order", g, it.slot, self.next_pos[key], it.start)
            assert 0 < n <= shape[1] and it.start + n <= pre, ("chunk beyond prompt[:L-1]", g, it.slot, it.start, n)
            assert list(it.ids) == p[it.start:it.start + n], ("chunk ids differ from the prompt", g, it.slot)
            self._check_prefix(g, it, p)
            self.next_pos[key] = it.start + n
            out.append(p[0] if it.start + n == len(p) else POISON)
        mine = items[self.rank // self.ecfg.tp]
        rows = [] if mine is None else [(t, mine.start + i) for i, t in enumerate(mine.ids)]
        streams = self._streams(rows + [(0, 0)] * (shape[1] - len(rows)), "prefill",
                                mine is not None and mine.slot > 0)
        return _Handle("prefill", out, shape, time.monotonic() + self.step_s["prefill"], streams)

    def decode_launch_fb(self, batches, prev: _Handle, src_rows) -> _Handle:
        """Plan 4: the pipelined decode launch (`glmflash.neuron.engine.pipeline.decode_launch_fb`): each row's fed
        token is `prev`'s output at the row's `src_rows` index (the stub's stand-in for the on-device gather), checked
        like any decode row; `prev` must not have been collected, and the step runs after it (serial device)."""
        assert prev.kind == "decode" and not getattr(prev, "collected", False), "prev must be uncollected decode"
        assert len(src_rows) == self.dp
        fed = []
        for g, rows in enumerate(batches):
            assert len(src_rows[g]) == len(rows)
            fed.append([r._replace(token=prev.out[g][j]) for r, j in zip(rows, src_rows[g])])
        h = self.decode_launch(fed)
        h.deadline = max(time.monotonic(), prev.deadline) + (h.deadline - time.monotonic())
        return h

    def decode_launch(self, batches) -> _Handle:
        assert len(batches) == self.dp
        shape = ("decode",) + self.ecfg.decode_shape(max(len(b) for b in batches),
                                                     max((r.pos for b in batches for r in b), default=0))
        assert max(len(b) for b in batches) <= shape[1]
        out = []
        for g, rows in enumerate(batches):
            res = []
            for r in rows:
                if r.slot == 0:  # warm-up
                    res.append(0)
                    continue
                p, key = self.prompts[(g, r.slot)], (g, r.slot)
                L, pre = len(p), len(p) - 1 if len(p) >= 2 else len(p)
                self._pd_check(g, r.slot, 0)  # (plan 15: an imported request's first decode row)
                assert self.next_pos[key] >= pre and r.pos == self.next_pos[key], \
                    ("decode position out of order", g, r, self.next_pos[key], pre)
                k = r.pos - (L - 1)  # output index produced by feeding position r.pos
                want = p[L - 1] if k == 0 else p[(k - 1) % L]  # last prompt token, then output k-1
                assert r.token == want, ("fed token/position mismatch", g, r, L, want)
                assert r.pos < self.ecfg.cmax
                self._write(g, int(getattr(r, "base", 0) or 0), r.pos, r.token)
                self._touch(g, [r.slot])
                self.next_pos[key] = r.pos + 1
                res.append(p[k % L])
            out.append(res)
        step = self.step_s["decode16" if shape[1] >= 16 else "decode"]
        mine = batches[self.rank // self.ecfg.tp]
        rows = [(r.token, r.pos) for r in mine]
        streams = self._streams(rows + [(0, 0)] * (shape[1] - len(rows)), f"decode{shape[1]}",
                                any(r.slot > 0 for r in mine))
        return _Handle("decode", out, shape, time.monotonic() + step, streams)

    # ------------------------------------------------------------------ gpu-mtp plan 4: MTP k = 1 spec iterations
    def _model(self, g: int, slot: int, pos: int) -> int:
        """The stub model's greedy id after feeding position pos (output index pos - (L - 1))."""
        p = self.prompts[(g, slot)]
        return p[(pos - (len(p) - 1)) % len(p)]

    def _draft(self, g: int, slot: int, pos: int) -> int:
        """The stub MTP layer's draft for position pos: the model's token, deliberately wrong at every third
        position (so both acceptance outcomes occur)."""
        t = self._model(g, slot, pos - 1)
        return t if pos % 3 else 150000 + pos % 1000

    def spec_launch(self, plan, prev=None):
        """The engine's `spec_launch` (engine/spec.py) on the stub model: per live block of n = k + 1 rows (c - 1, y,
        d1 .. dk) from the host (fresh, checked like a decode row) or from prev's device state; a = the leading run of
        d_{j+1} == g_j (real) or a_in (synthetic); info (a, toks); next state (c + a, g_a, the stub's chained drafts)."""
        sp = plan.spec
        B, C = plan.shape[1], plan.shape[2]
        n = self.ecfg.mtp_k + 1
        k = n - 1
        P = B // n
        if prev is not None:
            assert prev.kind == "spec" and not prev.collected and prev.shape[1] >= B, "prev must be an unread spec"
        solo = len(plan.shape) > 3 and plan.shape[3] == "solo"  # uc-c1 plan 4 (engine/spec.py: only block 0 live)
        if solo:
            assert P > 1 and all(not any(grp[1:]) for grp in sp["live"]), ("solo plan with a live block > 0", sp["live"])
        info, state = [], {}
        for g in range(self.dp):
            res = []
            for i in range(P):
                slot = sp["slots"][g][i]
                if not sp["live"][g][i] or slot == 0:
                    res.append((0,) * (n + 1))
                    continue
                key = (g, slot)
                if prev is None:
                    c1, y, *ds, _kj = sp["fresh"][g][i]
                    assert len(ds) == k, ("fresh row width", len(ds), k)
                    if (sp.get("cont") or [()] * self.dp)[g][i:i + 1] == (1,):  # AL fix: the request's real drafts
                        ds = list(self.spec_drafts[key])
                    p = self.prompts[key]
                    L = len(p)
                    self._pd_check(g, slot, _kj)  # (plan 15: an imported request's first iteration)
                    if c1 < L - 1:  # stage 3c: the prompt-tail pair (prompt[L - 2], prompt[L - 1])
                        assert (c1, y, ds[0]) == (L - 2, p[L - 2], p[L - 1]) and self.next_pos[key] == L - 2, \
                            ("prompt-tail pair", g, slot, c1, y, ds[0], self.next_pos[key])
                    else:
                        want = p[L - 1] if c1 == L - 1 else self._model(g, slot, c1 - 1)
                        assert y == want, ("fresh spec row token", g, slot, c1, y, want)
                else:  # (the device feeds row r from prev's row r: engine/spec.py's src_idx)
                    assert prev.blocks[g][i] == slot, ("pipelined request left its block", g, i, slot, prev.blocks[g])
                    c1, y, ds = prev.streams[key]
                assert c1 >= self.next_pos[key] - 1, ("spec position went back", g, slot, c1, self.next_pos[key])
                gs = [self._model(g, slot, c1 + r) for r in range(n)]  # (c1 = L - 2: g0 = p[L - 1])
                if sp["use"][g][i]:
                    a = int(sp["a_in"][g][i])
                else:
                    a = 0
                    while a < k and ds[a] == gs[a]:
                        a += 1
                toks = tuple(ds[r] if r < a else gs[a] for r in range(n))
                res.append((a,) + toks)
                b = int((sp.get("base") or [[0] * P] * self.dp)[g][i])
                for r, t in enumerate((y,) + tuple(ds)):  # the verify rows' cache writes at c1 .. c1 + k
                    self._write(g, b, c1 + r, t)
                self._touch(g, sp["kall"][g][i])
                c2 = c1 + a + 1
                self.next_pos[key] = c2
                state[key] = (c2, toks[a], [self._draft(g, slot, c2 + 1 + j) for j in range(k)])
            info.append(res)
        h = _Handle("spec", info, ("spec", B, C) + (("solo",) if solo else ()), time.monotonic() + self.step_s["decode16"], state)
        h.blocks = [tuple(sp["slots"][g][:P]) for g in range(self.dp)]
        if prev is not None:
            h.deadline = max(time.monotonic(), prev.deadline) + self.step_s["decode16"]
        return h

    def spec_read(self, h) -> list:
        out = self.collect(h)
        # AL fix (as engine/spec.spec_read): keep each request slot's next drafts for a fresh launch after a prefill
        self.__dict__.setdefault("spec_drafts", {}).update({key: st[2] for key, st in h.streams.items()})
        return out

    def _streams(self, rows, kind: str, real: bool):
        """This rank's stand-in final streams: its tp slice of the group's (token, position) rows (padded to the
        bucket) as bf16 [rows / tp, 4]. TEST-ONLY nondeterminism (`self.nondet`): every second launch of that kind on
        slots > 0 flips the lowest bit of the first element."""
        import torch

        n = len(rows) // self.ecfg.tp
        t = self.rank % self.ecfg.tp
        mine = rows[t * n:(t + 1) * n]
        v = torch.tensor([[tok, pos, tok + pos, tok - pos] for tok, pos in mine], dtype=torch.float32)
        st = v.to(torch.bfloat16).view(n, 4)
        if real:
            c = self.launches[kind] = self.launches.get(kind, 0) + 1
            if kind == self.nondet and c % 2 == 0:
                bits = st.view(torch.int16).view(-1)
                bits[0] = bits[0] ^ 1
        return st

    def collect(self, h: _Handle) -> list:
        h.collected = True
        dt = h.deadline - time.monotonic()
        if dt > 0:
            time.sleep(dt)
        return h.out

    # ------------------------------------------------------------------ glm-agentx-uc-c32 plan 15: the P/D hand-off
    # A pool rank's record of a request (pd_xfer.RankXfer): this rank's pages of the request's arena extent (the CP
    # stripe residues of its TP rank, every position of each page, None as -1) and its slot's KDA state (the tokens it
    # consumed; -1 "dirty", -2 none), from the modeled device state. The decode rank's import writes them into its
    # seat, and the seat's first launch checks what the device would read: the arena [base, base + n) of this rank's
    # pages and the KDA slot equal to prompt[:n] (a corrupted record fails it there, as a missing one would).
    def pd_model(self) -> None:
        self.model_state = True  # (a pool rank models the record's state whatever its kda_snaps)
        self.__dict__.setdefault("pd_imported", {})

    def pd_geometry(self) -> dict:
        from .pd_xfer import PAGE

        return {"kind": "stub", "cp": self._pd_cp(), "tp": self.ecfg.tp, "page": PAGE}

    def _pd_cp(self) -> int:
        return int(getattr(self.ecfg, "arena_cp", 1) or 1) if getattr(self.ecfg, "arena_tokens", 0) else 1

    def _pd_pages(self, n: int) -> list[int]:
        from .pd_xfer import PAGE, own_pages

        return own_pages(-(-n // PAGE), self._pd_cp(), self.ecfg.tp, self.rank % self.ecfg.tp)

    def pd_pack(self, group: int, slot: int, base: int, n: int) -> bytes:
        import struct
        from array import array

        from .pd_xfer import PAGE

        ar = self.arena[group]
        pages = self._pd_pages(n)
        out = [struct.pack("<II", n, len(pages))]
        for p in pages:
            out.append(struct.pack("<I", p))
            out.append(array("i", (ar.get(base + p * PAGE + i, -1) for i in range(PAGE))).tobytes())
        st = self.kstate.get((group, self.ecfg.kslot(slot, 0)))
        if isinstance(st, tuple):
            out += [struct.pack("<i", len(st)), array("i", st).tobytes()]
        else:
            out.append(struct.pack("<i", -1 if st == "dirty" else -2))
        return b"".join(out)

    def pd_unpack(self, group: int, slot: int, base: int, n: int, body: bytes) -> None:
        import struct
        from array import array

        from .pd_xfer import PAGE

        self.pd_model()
        n0, k = struct.unpack_from("<II", body, 0)
        assert n0 == n, ("record of another length", n0, n)
        ar, off = self.arena[group], 8
        for _ in range(k):
            (p,) = struct.unpack_from("<I", body, off)
            vals = array("i")
            vals.frombytes(body[off + 4:off + 4 + 4 * PAGE])
            off += 4 + 4 * PAGE
            for i, v in enumerate(vals):
                if v < 0:
                    ar.pop(base + p * PAGE + i, None)
                else:
                    ar[base + p * PAGE + i] = v
        (ln,) = struct.unpack_from("<i", body, off)
        key = (group, self.ecfg.kslot(slot, 0))
        if ln >= 0:
            st = array("i")
            st.frombytes(body[off + 4:off + 4 + 4 * ln])
            self.kstate[key] = tuple(st)
        elif ln == -1:
            self.kstate[key] = "dirty"
        else:
            self.kstate.pop(key, None)
        self.pd_imported[(group, slot)] = (base, n)

    def _pd_check(self, g: int, slot: int, kj: int) -> None:
        """An imported request's first launch reads the imported state: its arena positions [0, n) of this rank's pages
        and its KDA slot must equal its prompt's (the record is the device state the prefill pool wrote)."""
        imp = self.__dict__.get("pd_imported", {}).pop((g, slot), None)
        if imp is None:
            return
        from .pd_xfer import PAGE

        base, n = imp
        p, ar = self.prompts[(g, slot)], self.arena[g]
        bad = [q for pg in self._pd_pages(n) for q in range(pg * PAGE, min((pg + 1) * PAGE, n))
               if ar.get(base + q) != p[q]]
        assert not bad, ("imported arena differs from the prompt", g, slot, base, n, bad[:5],
                         [ar.get(base + q) for q in bad[:5]], [p[q] for q in bad[:5]])
        st = self.kstate.get((g, self.ecfg.kslot(slot, kj)))
        assert st == tuple(p[:n]), ("imported KDA state is not the prompt prefix", g, slot, n,
                                    st if st == "dirty" or st is None else len(st))
