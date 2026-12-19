"""CPU, weightless: the sharded QSA cache (ops/qsa_sharded.py, profile X) against the unsharded ops (ops/qsa.py).

The 4 shards of one KV head run in 4 threads (`ThreadGroup` stands in for the "kv" collectives; `run_tp8` adds the
two-KV-head TP group). Random QSA weights of the real shapes; no checkpoint, no NKI.

- prefill chunks and decode batches against `qsa.qsa_prefill` / `qsa.qsa_decode` (select "torch", attention
  "torch_sparse"): identical selections as global token sets (up to exact fp32 ties at the 512th value, which the
  unsharded torch.topk orders arbitrarily), per-rank y within BF16 tolerance, owner-only writes (unowned and spare
  blocks untouched, nothing below the chunk start rewritten, written rows equal to the unsharded cache);
- forced exact ties: every selection variant (`select_count`, `select_split`, `select_count3`, `select_count4`)
  under three exact local top-k tie orders keeps min(visible, 512) groups, equals the reference's stable order
  (lower gid first) whenever every tied group is a candidate, and the variants agree bitwise with each other;
- the counting forms (`count_threshold`, `count_threshold_r16`) agree bit for bit; `ntile`; local addressing;
- the prefill selection's group-bias form (`group_bias`, what the device front emits): the back on it equals the back
  on the bool mask bit for bit, it equals the masked kernel's former in-back bias build, and the NKI kernel
  (`qsa_sharded_mask_nki`) equals it under the CPU simulator (when nki is installed); the key-tile layout.
"""

from __future__ import annotations

import threading

import pytest
import torch

from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa as Q
from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_sharded as SH
from merlin.serving.qwen3_8_flash_next.neuron.tests import qsa_harness as H

try:
    import nki
    import numpy as np

    HAVE_SIM = True
except ImportError:  # pragma: no cover
    HAVE_SIM = False

S = SH.KV_SHARDS
TP = 2 * S
SPARE = 3          # extra local blocks per shard that no request owns (must stay untouched)
TOL_Y = 2e-2       # per-rank o_proj partial, sharded (fp32 LSE merge) vs unsharded (bf16 kernels), relative
GID_N = 262144 // 16


# ----------------------------------------------------------------------------- collectives in threads
class ThreadGroup:
    """In-process stand-in for a collective group: all-gather / sum reduce-scatter along dim 0, rank order."""

    def __init__(self, n):
        self.n, self.bar, self.buf = n, threading.Barrier(n), [None] * n

    def all_gather(self, s, x):
        self.buf[s] = x
        self.bar.wait()
        out = torch.cat([self.buf[i] for i in range(self.n)], 0)
        self.bar.wait()
        return out

    def reduce_scatter(self, s, x):
        self.buf[s] = x
        self.bar.wait()
        tot = self.buf[0].clone()
        for i in range(1, self.n):
            tot = tot + self.buf[i]
        out = tot.chunk(self.n, 0)[s].clone()
        self.bar.wait()
        return out


def _run_threads(keys, body, groups):
    res, err = {}, []

    def run(k):
        try:
            res[k] = body(k)
        except BaseException as e:  # noqa: BLE001
            err.append(e)
            for g in groups:
                g.bar.abort()

    th = [threading.Thread(target=run, args=(k,)) for k in keys]
    for t in th:
        t.start()
    for t in th:
        t.join()
    if err:
        raise err[0]
    return res


def run_shards(fn):
    """fn(s, ag, rs) for the 4 shards of one KV head in threads -> [result per shard]."""
    g = ThreadGroup(S)
    res = _run_threads(range(S), lambda s: fn(s, lambda x: g.all_gather(s, x), lambda x: g.reduce_scatter(s, x)),
                       [g])
    return [res[s] for s in range(S)]


def run_tp8(fn):
    """fn(h, s, ag, ag_tp) for the 8 ranks of a TP group (rank 4 h + s): ag = KV head h's all-gather, ag_tp = the
    8-rank all-gather -> {(h, s): result}."""
    kv, tp = [ThreadGroup(S), ThreadGroup(S)], ThreadGroup(TP)
    keys = [(h, s) for h in range(2) for s in range(S)]
    return _run_threads(keys, lambda k: fn(k[0], k[1], lambda x: kv[k[0]].all_gather(k[1], x),
                                           lambda x: tp.all_gather(S * k[0] + k[1], x)), [*kv, tp])


# ----------------------------------------------------------------------------- weightless setup
def random_qsa_weights(seed=0):
    """QSA layer weights of the real shapes (bf16), random."""
    g = torch.Generator().manual_seed(seed)

    def lin(o, i, scale=1.0):
        return (torch.randn(o, i, generator=g) * (scale / i ** 0.5)).to(torch.bfloat16)

    def ln(n):
        return (torch.randn(n, generator=g) * 0.1).to(torch.bfloat16)

    D, Hd = 2560, Q.HEAD_DIM
    return {"q_proj": lin(Q.NUM_HEADS * 2 * Hd, D), "k_proj": lin(Q.NUM_KV_HEADS * Hd, D),
            "v_proj": lin(Q.NUM_KV_HEADS * Hd, D), "o_proj": lin(D, Q.NUM_HEADS * Hd), "q_norm": ln(Hd),
            "k_norm": ln(Hd), "idx_qk": lin(Q.IDX_HEADS * Q.IDX_DIM + Q.IDX_DIM, D, 2.0), "idx_q_ln": ln(Q.IDX_DIM),
            "idx_k_ln": ln(Q.IDX_DIM)}


@pytest.fixture(scope="module")
def W():
    w = random_qsa_weights()
    return {"w": w, "ranks": [Q.shard_qsa_weights(w, r, TP) for r in range(S)],
            "tab": Q.make_rope_table(262144 + 2048)}


class Setup:
    """Requests (one block table each) over a global head-0 cache and 4 local caches, context [0, L) filled."""

    def __init__(self, W, C, ctx_lens, seed=0):
        self.C, self.tab = C, W["tab"]
        g = torch.Generator().manual_seed(seed)
        nlog = C // Q.BLOCK_SIZE
        R = len(ctx_lens)
        self.gcache = Q.new_cache(R * nlog + 1 + SPARE, 1)
        self.gbt = (torch.randperm(R * nlog, generator=g) + 1).view(R, nlog).to(torch.int32)
        nloc = nlog // S
        self.lcache = [Q.new_cache(R * nloc + 1 + SPARE, 1) for _ in range(S)]
        self.lbt = [(torch.randperm(R * nloc, generator=g) + 1 + SPARE).view(R, nloc).to(torch.int32)
                    for _ in range(S)]  # spare local ids 1..SPARE stay unowned
        for r, L in enumerate(ctx_lens):
            self._fill(r, L, g, W["w"])
        self.lcache0 = [{k: v.clone() for k, v in c.items()} for c in self.lcache]

    def _fill(self, r, L, g, w):
        if L == 0:
            return
        k = torch.randn(L, 1, 256, generator=g).to(torch.bfloat16)
        v = torch.randn(L, 1, 256, generator=g).to(torch.bfloat16)
        raw = (torch.randn(L, 128, generator=g) * 2).to(torch.bfloat16)
        ng = L // 4
        cos, sin = Q.rope_lookup(self.tab, torch.arange(ng) * 4)
        comp = Q.indexer_compress(raw[: ng * 4].view(ng, 4, 128), cos, sin, w["idx_k_ln"])
        pos = torch.arange(L)
        gs = self.gbt[r].long()[pos // 32] * 32 + pos % 32
        for name, val in (("k", k), ("v", v)):
            self.gcache[name].view(-1, *self.gcache[name].shape[2:])[gs] = val
        ring = pos >= ng * 4  # the raw-key ring holds the open group at L
        self.gcache["raw"].view(-1, 128)[self.gbt[r].long()[pos[ring] // 32] * 4 + pos[ring] % 4] = raw[ring]
        gg = torch.arange(ng)
        self.gcache["comp"].view(-1, 128)[self.gbt[r].long()[gg // 8] * 8 + gg % 8] = comp
        j = pos // 32
        for s in range(S):  # logical block j -> shard j % 4, local table index j // 4
            m = (j % S) == s
            ls = self.lbt[s][r].long()[(j[m] // S)] * 32 + pos[m] % 32
            for name, val in (("k", k), ("v", v)):
                self.lcache[s][name].view(-1, *self.lcache[s][name].shape[2:])[ls] = val[m]
            mr = m & ring
            self.lcache[s]["raw"].view(-1, 128)[self.lbt[s][r].long()[j[mr] // S] * 4 + pos[mr] % 4] = raw[mr]
            jm = (gg // 8) % S == s
            lgi = (gg[jm] // (8 * S)) * 8 + gg[jm] % 8
            self.lcache[s]["comp"].view(-1, 128)[self.lbt[s][r].long()[lgi // 8] * 8 + lgi % 8] = comp[jm]


def _decode_sets(groups_s, valid_s):
    """Per-shard decode selection ([.., 513] local groups / [.., 2052] flags) -> per row the global token set."""
    out = None
    for s in range(S):
        gr, va = groups_s[s].reshape(-1, groups_s[s].shape[-1]).long(), valid_s[s].reshape(-1, valid_s[s].shape[-1])
        gid = (gr // 8) * (8 * S) + s * 8 + gr % 8
        toks = (gid[..., None] * 4 + torch.arange(4)).reshape(gr.shape[0], -1)
        rows = [set(t[v].tolist()) for t, v in zip(toks, va)]
        out = rows if out is None else [a | b for a, b in zip(out, rows)]
    return out


def _mask_sets(masks_s, pos):
    """Per-shard prefill group masks [1, T, NL] -> per row the global token set (+ the open group's causal tail)."""
    out = None
    for s in range(S):
        m = masks_s[s][0]
        gid = SH.local_group_ids(m.shape[-1], torch.tensor([s]), "cpu")
        rows = [{4 * int(g) + t for g in gid[mr].tolist() for t in range(4)} for mr in m]
        out = rows if out is None else [a | b for a, b in zip(out, rows)]
    return [a | set(range((int(p) + 1) // 4 * 4, int(p) + 1)) for a, p in zip(out, pos)]


def _boundary_ties(scores, pos, sh_sets, u_sets):
    """Rows whose selections differ ONLY by groups exactly at the 512th masked value (torch.topk's order among
    equal values is unspecified). Any other difference raises."""
    n = 0
    for i, (a, b) in enumerate(zip(sh_sets, u_sets)):
        if a == b:
            continue
        vis = (int(pos[i]) + 1) // 4
        sc = scores[i].float()
        col = torch.arange(sc.numel())
        m = torch.where(col < vis, sc - col.float() * Q._TIE_EPS, torch.full_like(sc, Q._NEG))
        kth = torch.sort(m, descending=True).values[Q.TOPK_GROUPS - 1]
        diff = {t // 4 for t in a ^ b}
        assert len(a) == len(b) and all(float(m[g]) == float(kth) for g in diff), (i, sorted(diff)[:8])
        n += 1
    return n


def _compare(outs_u, res, pos, n_rows, sets, tag):
    errs = [H.rel(res[r][0][:n_rows], outs_u[r]["y"][:n_rows]) for r in range(S)]
    u_sets = H.dev_rows_to_sets(outs_u[0]["groups"], outs_u[0]["valid"])[:n_rows]
    exact = sum(a == b for a, b in zip(sets[:n_rows], u_sets))
    ties = _boundary_ties(outs_u[0]["scores"][0], pos, sets[:n_rows], u_sets)
    assert exact + ties == n_rows, f"{tag}: selection differs in {n_rows - exact} rows"
    assert max(errs) < TOL_Y, f"{tag}: y rel err {errs}"


def _check_writes(st, rows_pos, n_valid_rows):
    """Owner-only writes, against the snapshot before the step and the unsharded cache after it."""
    for s in range(S):
        c, c0 = st.lcache[s], st.lcache0[s]
        owned = set(st.lbt[s].reshape(-1).tolist())
        for name in ("k", "v", "raw", "comp"):
            for blk in range(1, c[name].shape[0]):
                if blk not in owned:
                    assert torch.equal(c[name][blk], c0[name][blk]), f"shard {s} wrote unowned block {blk} ({name})"
        for r, (p0, p1) in enumerate(rows_pos):
            for p in range(max(0, p0 - 64), p1):
                j = p // 32
                if j % S != s:
                    continue
                lb, gb = int(st.lbt[s][r, j // S]), int(st.gbt[r, j])
                for name in ("k", "v"):
                    got = c[name][lb, p % 32]
                    if p < p0:
                        assert torch.equal(got, c0[name][lb, p % 32]), f"rewrote position {p} below the chunk start"
                    elif p < p0 + n_valid_rows[r]:
                        assert torch.equal(got, st.gcache_after[name][gb, p % 32]), (s, p, name)
                assert torch.equal(c["raw"][lb], st.gcache_after["raw"][gb]), (s, p, "raw ring")


# ----------------------------------------------------------------------------- against the unsharded ops
@pytest.mark.parametrize("C,start,n,T", [
    (2048, 0, 1500, 2048),          # dense regime, chunk from position 0
    (2048, 1001, 500, 512),         # dense regime, unaligned start
    (16384, 9001, 100, 128),        # sparse, crosses 32 / 128-token block boundaries
])
def test_prefill_chunk(W, C, start, n, T):
    st = Setup(W, C, [start], seed=C + start)
    pos, seq_end, x = torch.arange(start, start + T), torch.tensor([start + n]), H.make_x(T, seed=start + 7)
    outs_u = []
    for r in range(S):
        cache = {k: v.clone() for k, v in st.gcache.items()}
        outs_u.append(Q.qsa_prefill(x, W["ranks"][r], cache, st.tab, pos, seq_end, st.gbt[0],
                                    attn_impl="torch_sparse", select_impl="torch", scores_impl="torch", debug=True))
        st.gcache_after = cache

    def shard(s, ag, rs):
        shv = torch.tensor([s])
        q, gate, groups, valid = SH.prefill_front(x, W["ranks"][s], st.lcache[s], st.tab, pos, seq_end,
                                                  st.lbt[s][0], shv, ag=ag, select_impl="torch")
        y = SH.prefill_back(q, gate, groups, valid, st.lcache[s], pos, st.lbt[s][0], shv, W["ranks"][s]["o_proj"],
                            ag=ag, rs=rs, attn_impl="torch")
        if not SH.dense(C):  # the device front's output form (group bias, open group included): the same back
            gb = SH.group_bias(groups, SH.open_group_local(pos.view(1, T), shv))
            yb = SH.prefill_back(q, gate, gb, valid, st.lcache[s], pos, st.lbt[s][0], shv, W["ranks"][s]["o_proj"],
                                 ag=ag, rs=rs, attn_impl="torch")
            assert torch.equal(yb, y), f"group-bias back differs on shard {s}"
        return y, groups

    res = run_shards(shard)
    sets = ([set(range(int(p) + 1)) for p in pos] if SH.dense(C) else _mask_sets([r[1] for r in res], pos))
    _compare(outs_u, res, pos, n, sets, f"prefill C={C} start={start}")
    _check_writes(st, [(start, start + T)], [n])


@pytest.mark.parametrize("C,ctx", [
    (2048, [5, 1031, 2040]),                   # dense regime
    (16384, [40]),                             # B = 1: select_count3 + count_threshold_r16; shards 2 / 3 empty
    (16384, [9003, 16000, 2047, 12345]),       # B = 4: select_count4 (int32 tail) + count_threshold
    (16384, [9003, 16000, 4100]),              # B = 3: select_count3 + count_threshold
])
def test_decode_rows(W, C, ctx):
    st = Setup(W, C, ctx, seed=C + len(ctx))
    B, pos, x = len(ctx), torch.tensor(ctx), H.make_x(len(ctx), seed=C + 3)
    outs_u = []
    for r in range(S):
        cache = {k: v.clone() for k, v in st.gcache.items()}
        outs_u.append(Q.qsa_decode(x, W["ranks"][r], cache, st.tab, pos, st.gbt, attn_impl="torch_sparse",
                                   select_impl="torch", scores_impl="torch", debug=True))
        st.gcache_after = cache

    def shard(s, ag, rs):
        shv = torch.tensor([s])
        q, gate, groups, valid = SH.decode_front(x, W["ranks"][s], st.lcache[s], st.tab, pos, st.lbt[s], shv,
                                                 ag=ag, gid_tab=SH.gid_table(GID_N, s), select_impl="torch")
        y = SH.decode_back(q, gate, groups, valid, st.lcache[s], pos, st.lbt[s], shv, W["ranks"][s]["o_proj"],
                           ag=ag, rs=rs)
        return y, groups, valid

    res = run_shards(shard)
    sets = ([set(range(int(p) + 1)) for p in pos] if SH.dense(C)
            else _decode_sets([r[1] for r in res], [r[2] for r in res]))
    _compare(outs_u, res, pos, B, sets, f"decode C={C} pos={ctx}")
    _check_writes(st, [(p, p + 1) for p in ctx], [1] * B)
    if ctx == [40]:  # only shards 0 / 1 own visible groups at position 40
        for s in (2, 3):
            assert not res[s][2].any(), s


def test_shared_prefix_rows_never_written(W):
    """A restored request (blocks below start shared, read-only) writes nothing below its 32-aligned chunk start."""
    C, start, n = 16384, 4096, 300
    st = Setup(W, C, [start], seed=5)
    pos, seq_end, x = torch.arange(start, start + 512), torch.tensor([start + n]), H.make_x(512, seed=9)

    def shard(s, ag, rs):
        shv = torch.tensor([s])
        SH.prefill_front(x, W["ranks"][s], st.lcache[s], st.tab, pos, seq_end, st.lbt[s][0], shv, ag=ag,
                         select_impl="torch")

    run_shards(shard)
    for s in range(S):
        for j in range(start // 32):
            if j % S == s:
                lb = int(st.lbt[s][0, j // S])
                for name in ("k", "v", "raw", "comp"):
                    assert torch.equal(st.lcache[s][name][lb], st.lcache0[s][name][lb]), (s, j, name)


# ----------------------------------------------------------------------------- raw-key ring
class RingRun:
    """Drives `Q.indexer_compress_write` (one global cache) and `SH.compress_write` (4 shards) through a request's
    steps as the engine issues them, keeping the reference: every position's latest raw key. dev: the writes run
    compiled on that device (test_qsa_ring_device.py), with the same inputs."""

    def __init__(self, W, mtp_k, n_req=2, C=2048, seed=0, dev=None):
        self.w, self.tab, self.L = W["w"], W["tab"], mtp_k + 1
        self.g = torch.Generator().manual_seed(seed)
        nlog, ring = C // 32, Q.ring_width(mtp_k)
        self.gc = Q.new_cache(n_req * nlog + 1, 1, ring=ring)
        self.gbt = (torch.randperm(n_req * nlog, generator=self.g) + 1).view(n_req, nlog).to(torch.int32)
        self.lc = [Q.new_cache(n_req * nlog // S + 1, 1, ring=ring) for _ in range(S)]
        self.lbt = [(torch.randperm(n_req * nlog // S, generator=self.g) + 1).view(n_req, nlog // S).to(torch.int32)
                    for _ in range(S)]
        self.raw = [dict() for _ in range(n_req)]
        self.seq = [0] * n_req
        self.dev = dev
        self.qw, self.sw, self.wd, self.tabd = Q.indexer_compress_write, SH.compress_write, self.w, self.tab
        if dev is not None:
            from merlin.serving.qwen3_8_flash_next.neuron import runtime as rt

            self.rt = rt
            self.gc = {k: v.to(dev) for k, v in self.gc.items()}
            self.lc = [{k: v.to(dev) for k, v in c.items()} for c in self.lc]
            self.qw, self.sw = rt.compile(Q.indexer_compress_write), rt.compile(SH.compress_write)
            self.wd, self.tabd = {"idx_k_ln": self.w["idx_k_ln"].to(dev)}, self.tab.to(dev)

    def _write(self, rows, pos, raw, g_first, n_groups, seq_end):
        """rows [N] request per row (-1: padded), pos [N, Tq]."""
        d = (lambda t: t) if self.dev is None else (lambda t: t.to(self.dev))
        pad = rows < 0
        bt = torch.where(pad[:, None], 0, self.gbt[rows.clamp_min(0)])
        args = (d(pos), d(raw), d(g_first), n_groups, d(seq_end))
        outs = [self.qw(self.gc, self.wd, self.tabd, d(bt), *args)]
        for s in range(S):
            lbt = torch.where(pad[:, None], 0, self.lbt[s][rows.clamp_min(0)])
            outs.append(self.sw(self.lc[s], self.wd, self.tabd, d(lbt), d(torch.tensor([s])), *args))
        if self.dev is not None:
            for o in outs:
                self.rt.wait(o)

    def chunk(self, r, n, T):
        """Prefill chunk of n tokens (T >= n rows, padding past n) from the request's current length."""
        start = self.seq[r]
        raw = (torch.randn(T, 128, generator=self.g) * 2).to(torch.bfloat16)
        pos = torch.arange(start, start + T).view(1, T)
        self._write(torch.tensor([r]), pos, raw, pos[:, 0] // 4, T // 4 + 1, torch.tensor([start + n]))
        for i in range(n):
            self.raw[r][start + i] = raw[i]
        self.seq[r] = start + n

    def verify(self, accept: dict, pad: int = 1):
        """One decode step: L rows per request at seq .. seq + L - 1 (+ padded requests), then each request keeps
        accept[r] of them (the rest are rejected drafts: rewritten by a later step)."""
        rows, pos = [], []
        for r in accept:
            rows += [r] * self.L
            pos += [self.seq[r] + j for j in range(self.L)]
        rows += [-1] * (self.L * pad)
        pos += [0] * (self.L * pad)
        rows, pos = torch.tensor(rows), torch.tensor(pos)
        raw = (torch.randn(len(rows), 128, generator=self.g) * 2).to(torch.bfloat16)
        g_first = ((pos + 1) // 4 - 1).clamp_min(0)
        self._write(rows, pos.view(-1, 1), raw, g_first, 1, pos + 1)
        for i, (r, p) in enumerate(zip(rows.tolist(), pos.tolist())):
            if r >= 0:
                self.raw[r][p] = raw[i]
        for r, a in accept.items():
            assert 1 <= a <= self.L
            self.seq[r] += a

    def check(self, tol: float = 0.0):
        """Every complete group of every request: global and owner-shard compressed keys == the reference
        compression of its tokens' latest raw keys (tol 0: bitwise; else per-group max abs error <= tol x the
        group's max abs value: a wrong raw key moves a group's key by O(1))."""
        gc = {k: v.cpu() for k, v in self.gc.items()}
        lc = [{k: v.cpu() for k, v in c.items()} for c in self.lc]

        def same(got, want, tag):
            if tol == 0.0:
                assert torch.equal(got, want), (tag, (got != want).any(-1).nonzero().flatten()[:8].tolist())
                return
            err = (got.float() - want.float()).abs().amax(-1) / want.float().abs().amax(-1).clamp_min(1e-6)
            assert bool((err <= tol).all()), (tag, float(err.max()), (err > tol).nonzero().flatten()[:8].tolist())

        for r, n in enumerate(self.seq):
            ng = n // 4
            raw = torch.stack([self.raw[r][p] for p in range(ng * 4)]).view(ng, 4, 128)
            g = torch.arange(ng)
            cos, sin = Q.rope_lookup(self.tab, g * 4)
            want = Q.indexer_compress(raw, cos, sin, self.w["idx_k_ln"])
            same(gc["comp"].view(-1, 128)[self.gbt[r].long()[g // 8] * 8 + g % 8], want, (r, "global"))
            lg, owner = SH.gid_to_local(g)
            for s in range(S):
                m = owner == s
                same(lc[s]["comp"].view(-1, 128)[self.lbt[s][r].long()[lg[m] // 8] * 8 + lg[m] % 8], want[m],
                     (r, s))


def ring_script(st: RingRun):
    """The step sequence of test_raw_ring_compressed_keys (also run on the device)."""
    L = st.L
    st.chunk(0, 42, 64)                  # ends mid-group: 40, 41 open
    st.chunk(1, 7, 16)                   # 4, 5, 6 open
    st.verify({0: 1, 1: L})              # request 0 keeps 1 of L (the rest rejected)
    st.chunk(0, 10, 16)                  # resumes mid-group at 43: group 10 from the ring + this chunk
    for i in range(9):
        st.verify({0: L if i % 2 else 1, 1: 1 if i % 3 else L})
    st.chunk(1, 61, 64)                  # crosses into the next 32-token block (owner shard changes)
    for i in range(6):
        st.verify({0: max(1, L - 1), 1: L}, pad=2)
    assert min(st.seq) > 64


@pytest.mark.parametrize("mtp_k", [0, 1, 3])
def test_raw_ring_compressed_keys(W, mtp_k):
    """Compressed keys through the raw-key ring equal the reference compression of every complete group: chunks
    ending mid-group and the request resuming mid-group (next chunk, decode), decode rows completing groups, MTP
    verify rows of one request completing a group together, rejected drafts rewritten, padded rows, groups crossing
    the shards' 32-token blocks."""
    st = RingRun(W, mtp_k)
    ring_script(st)
    st.check()


@pytest.mark.parametrize("k,R", [(0, 4), (1, 4), (2, 8), (3, 8), (4, 16), (7, 16), (8, 32), (40, 32)])
def test_ring_width(k, R):
    assert Q.ring_width(k) == R


# ----------------------------------------------------------------------------- forced ties (synthetic scores)
def _vi(fn):
    """An index-only exact top-k with a custom tie order -> (values, indices)."""
    def f(x, k):
        i = fn(x, k)
        return torch.gather(x, -1, i), i
    return f


def _topk_lower(x, k):
    """Exact top-k, ties lower index first (the reference's stable order)."""
    return torch.sort(x, dim=-1, descending=True, stable=True).indices[..., :k]


def _topk_higher(x, k):
    """Exact top-k, ties HIGHER index first (valid: the NKI kernel's tie order is unspecified)."""
    return x.shape[-1] - 1 - torch.sort(x.flip(-1), dim=-1, descending=True, stable=True).indices[..., :k]


TOPKS = {"torch": Q._topk_torch_vi, "lower": _vi(_topk_lower), "higher": _vi(_topk_higher)}


def _vi32(vi):
    def f(x, k):
        v, i = vi(x, k)
        return v, i.to(torch.int32)
    return f


def _tie_rows():
    """C = 16,384 (4,096 groups, 1,024 per shard): fp32 scores with exact ties at the 512th value, +-0, few visible
    groups, edge positions, random rows -> (scores [R, 4096], positions [R], concentrated [R] bool: rows where one
    shard holds >= 512 groups >= the 512th value, so its local top-512 boundary cuts the tie)."""
    NG, g = 4096, torch.Generator().manual_seed(11)
    gid = torch.arange(NG)
    shard = (gid // 8) % S
    rows, pos, conc = [], [], []

    def rnd(lo, hi):
        return lo + (hi - lo) * torch.rand(NG, generator=g)

    def add(sc, p=4 * NG - 1, c=False):
        rows.append(sc), pos.append(p), conc.append(c)

    add(rnd(0.0, 3.0))
    perm = torch.randperm(NG, generator=g)
    sc = rnd(0.0, 0.4)                                   # 500 above, 20 tied over the shards: need 12
    sc[perm[:500]], sc[perm[500:520]] = rnd(0.6, 3.0)[perm[:500]], 0.5
    add(sc)
    sc = rnd(0.0, 0.4)                                   # 510 above, 5 tied on shard 2: need 2
    sc[perm[:510]] = rnd(0.6, 3.0)[perm[:510]]
    sc[torch.nonzero((shard == 2) & ~torch.isin(gid, perm[:510]))[:5, 0]] = 0.5
    add(sc)
    sc = rnd(0.0, 0.4)                                   # shard 0: 400 above + 300 tied (cut by its local boundary)
    s0, s1 = torch.nonzero(shard == 0)[:, 0], torch.nonzero(shard == 1)[:, 0]
    sc[s0[:400]], sc[s0[400:700]] = rnd(2.0, 3.0)[s0[:400]], 0.5
    sc[s1[:20]], sc[s1[20:70]] = rnd(2.0, 3.0)[s1[:20]], 0.5
    add(sc, c=True)
    add(torch.zeros(NG))                                 # all zero (ReLU): the _TIE_EPS order
    add(torch.full((NG,), 0.75), c=True)                 # all equal: every shard's boundary inside the tie
    sz = torch.zeros(NG)
    sz[torch.randperm(NG, generator=g)[:2048]] = -0.0
    add(sz)                                              # +-0 mixed
    add(gid.float() * Q._TIE_EPS, c=True)                # masked values all exactly 0: one tie over every shard
    for nvis in (150, 511, 512, 513):
        add(rnd(0.0, 3.0), 4 * nvis - 1)
    for nvis in (511, 512, 513):
        add(torch.full((NG,), 0.25), 4 * nvis - 1)
    for p in (0, 1, 2, 6, 2047, 4092, 4093, 4094, 4095, 4096, 4097, 4099, 4223, 4224):  # open-group tails per owner
        add(rnd(-1.0, 1.0), p)
    for _ in range(9):
        add(rnd(-0.5, 1.5), int(torch.randint(2000, 4 * NG, (1,), generator=g)))
    return torch.stack(rows), torch.tensor(pos), torch.tensor(conc)


def _reference_masks(glob, pos):
    """The reference's selection (stable sort, lower gid first) on global scores [R, NG] -> [R, NG] bool, and per
    row whether the 512th masked value is an exact tie."""
    R, NG = glob.shape
    col = torch.arange(NG)
    vis = (pos.long() + 1) // Q.RATIO
    m = torch.where(col[None] < vis[:, None], glob - col.float()[None] * Q._TIE_EPS, torch.full_like(glob, Q._NEG))
    srt = torch.sort(m, dim=-1, descending=True, stable=True)
    ref = torch.zeros(R, NG, dtype=torch.bool)
    for i in range(R):
        ref[i, srt.indices[i, :min(int(vis[i]), Q.TOPK_GROUPS)]] = True
    tie = (vis > Q.TOPK_GROUPS) & (srt.values[:, Q.TOPK_GROUPS] == srt.values[:, Q.TOPK_GROUPS - 1])
    return ref, tie


def _gid_masks(NG, per_shard):
    """per_shard[s] = [R, NL] bool over shard s's local groups -> [R, NG] bool in global group order."""
    out = torch.zeros(per_shard[0].shape[0], NG, dtype=torch.bool)
    for s, m in enumerate(per_shard):
        out[:, SH.local_group_ids(m.shape[1], torch.tensor([s]), "cpu")] |= m
    return out


def _slots_to_local(groups, valid, NL):
    """Decode format [R, 513] / [R, 2052] -> [R, NL] bool (selected local groups, open group excluded)."""
    g, v = groups[:, :Q.TOPK_GROUPS].long(), valid[:, :Q.TOPK_GROUPS * Q.RATIO:Q.RATIO]
    return torch.zeros(g.shape[0], NL, dtype=torch.int32).scatter_add_(1, g, v.int()) > 0


def _shard_scores(glob):
    gid = torch.arange(glob.shape[1])
    return [glob[:, ((gid // 8) % S) == s].contiguous() for s in range(S)]


@pytest.mark.parametrize("topk", list(TOPKS))
def test_prefill_selection_forced_ties(topk):
    """select_count and select_split (both KV heads, rows in either half) give the same masks; exactly
    min(visible, 512) groups; the reference's stable order unless a shard's local boundary cuts the tie."""
    vi = TOPKS[topk]
    glob, pos, conc = _tie_rows()
    if glob.shape[0] % 2:
        glob, pos, conc = glob[:-1], pos[:-1], conc[:-1]
    R, NG = glob.shape
    ref, tie = _reference_masks(glob, pos)
    assert int(tie.sum()) >= 4
    for order in (torch.arange(R), torch.roll(torch.arange(R), R // 2)):
        sc, P = [x[None] for x in _shard_scores(glob[order])], pos[order].view(1, -1)

        def body(h, s, ag, ag_tp):
            shv = torch.tensor([s])
            return (SH.select_count(sc[s], P, shv, vi, ag),
                    SH.select_split(sc[s], P, shv, torch.tensor([S * h + s]), vi, ag, ag_tp))

        res = run_tp8(body)
        for s in range(S):
            for h in range(2):
                assert torch.equal(res[(h, s)][0], res[(0, s)][0]) and torch.equal(res[(h, s)][1], res[(0, s)][0])
        m = _gid_masks(NG, [res[(0, s)][0][0] for s in range(S)])
        assert torch.equal(m.sum(-1), torch.clamp((pos[order] + 1) // 4, max=Q.TOPK_GROUPS))
        exact = ~tie[order] | ~conc[order] | (topk == "lower")
        assert torch.equal(m[exact], ref[order][exact])


@pytest.mark.parametrize("topk", list(TOPKS))
def test_decode_selection_forced_ties(topk):
    """select_count3 (binary and radix-16 counting) and select_count4 (int32 tail) agree bitwise in decode batches of
    B = 1 / 4 / 8, keep min(visible, 512) groups and equal the prefill mask (select_count) unless a shard's local
    boundary cuts the tie (decode keeps that shard's tied candidates, prefill its lowest-gid tied groups)."""
    vi = TOPKS[topk]
    glob, pos, conc = _tie_rows()
    R, NG = glob.shape
    _, tie = _reference_masks(glob, pos)
    same = ~(tie & conc) | (topk == "lower")
    tabs = [SH.gid_table(GID_N, s)[:NG // S] for s in range(S)]
    shard_sc = _shard_scores(glob)

    def ref_body(s, ag, rs):
        return SH.select_count(shard_sc[s][None], pos.view(1, -1), torch.tensor([s]), vi, ag)[0]
    mask = _gid_masks(NG, run_shards(ref_body))
    for B in (1, 4, 8):
        for r0 in range(0, R - B + 1, B):
            sc, P = [x[r0:r0 + B, None] for x in shard_sc], pos[r0:r0 + B].view(B, 1)

            def body(s, ag, rs):
                shv = torch.tensor([s])
                return [f(sc[s], P, shv, tabs[s], t, ag, cf)
                        for f, t, cf in ((SH.select_count3, vi, SH.count_threshold),
                                         (SH.select_count3, vi, SH.count_threshold_r16),
                                         (SH.select_count4, _vi32(vi), SH.count_threshold),
                                         (SH.select_count4, _vi32(vi), SH.count_threshold_r16))]
            res = run_shards(body)
            for s in range(S):
                g0, v0 = res[s][0]
                for g1, v1 in res[s][1:]:
                    assert torch.equal(g0.to(torch.int32), g1) and torch.equal(v0, v1), (topk, B, r0, s)
            m = _gid_masks(NG, [_slots_to_local(res[s][0][0][:, 0], res[s][0][1][:, 0], NG // S) for s in range(S)])
            sl = slice(r0, r0 + B)
            assert torch.equal(m.sum(-1), torch.clamp((pos[sl] + 1) // 4, max=Q.TOPK_GROUPS)), (topk, B, r0)
            assert torch.equal(m[same[sl]], mask[sl][same[sl]]), (topk, B, r0)


def _cands(B, gid_bits, seed, ties=True, sparse_rows=False):
    """[B, 1, 2048] candidate values (forced ties near the 512th, +-0, rows with < 512 visible) and distinct gids."""
    g = torch.Generator().manual_seed(seed)
    N = S * SH.K_SEL
    cv = torch.randn(B, 1, N, generator=g)
    if ties:
        srt = cv.sort(dim=-1, descending=True).values
        for b in range(B):
            k = int(torch.randint(1, 40, (1,), generator=g))
            cv[b, 0, torch.randperm(N, generator=g)[:k]] = srt[b, 0, 511 - int(torch.randint(0, k, (1,), generator=g))]
        cv[:, 0, :3], cv[:, 0, 3:5] = 0.0, -0.0
    if sparse_rows:
        for b in range(0, B, 2):
            nvis = int(torch.randint(1, 600, (1,), generator=g))
            cv[b, 0, torch.randperm(N, generator=g)[: N - nvis]] = Q._NEG
    cg = torch.randperm(1 << gid_bits, generator=g)[:N].to(torch.float32).view(1, 1, N).expand(B, 1, N).contiguous()
    return cv.contiguous(), cg


def test_count_threshold_forms_agree():
    """count_threshold_r16 == count_threshold bit for bit (thr incl. the zero's sign, on, G*), and both equal a sort
    reference, on random / tied / sparse candidate sets at every gid width and on hand-built rows."""
    for t in range(120):
        B, gb = (1, 4, 8)[t % 3], SH.NKI_GID_BITS[(t // 3) % 4]
        cv, cg = _cands(B, gb, seed=1000 + t, ties=t % 3 != 0 or t % 7 == 0, sparse_rows=t % 5 == 0)
        a, b = SH.count_threshold(cv, cg, gb), SH.count_threshold_r16(cv, cg, gb)
        assert all(torch.equal(x, y) for x, y in zip(a, b)) and torch.equal(a[0].view(torch.int32),
                                                                             b[0].view(torch.int32)), (t, B, gb)
    g = torch.Generator().manual_seed(9)
    rows = [torch.randn(2048, generator=g) * sc for sc in (1e-30, 1e-3, 1.0, 1e6, 1e30)]
    r = torch.randn(2048, generator=g)
    r[:700] = Q._NEG
    rows.append(r)
    r = torch.full((2048,), Q._NEG)
    r[:300] = torch.rand(300, generator=g)
    rows.append(r)                                       # fewer than 512 above _NEG: on = False
    r = torch.zeros(2048)
    r[::2] = -0.0
    rows.append(r)
    r = torch.randn(2048, generator=g)
    r[100:900] = -2.5                                    # a big tie below zero
    rows.append(r)
    r = torch.randn(2048, generator=g).abs() + 1
    r[1000:1300], r[1300:1400] = 0.0, -0.0
    rows.append(r)
    cv = torch.stack(rows)[None]
    cg = torch.stack([torch.randperm(65536, generator=g)[:2048].float() for _ in rows])[None]
    thr, on, gs = SH.count_threshold(cv, cg, 16)
    assert all(torch.equal(x, y) for x, y in zip((thr, on, gs), SH.count_threshold_r16(cv, cg, 16)))
    for i in range(cv.shape[1]):
        want = torch.sort(cv[0, i], descending=True).values[SH.K_SEL - 1]
        assert float(thr[0, i, 0]) == float(want) and bool(on[0, i, 0]) == bool(want > Q._NEG), i
        if bool(on[0, i, 0]):
            need = SH.K_SEL - int((cv[0, i] > want).sum())
            assert float(gs[0, i, 0]) == float(torch.sort(cg[0, i][cv[0, i] == want]).values[need - 1]), i
    assert SH._digits(16) == [(12, 4), (8, 4), (4, 4), (0, 4)] and SH._digits(14)[0] == (12, 2)


def test_decode_selection_table():
    assert SH.decode_selection(1, "nki") == (SH.select_count3, Q._topk_nki_vi, SH.count_threshold_r16)
    assert SH.decode_selection(4, "nki") == (SH.select_count4, SH._topk_nki_vi32, SH.count_threshold_nki)
    assert SH.decode_selection(8, "torch") == (SH.select_count4, SH._topk_torch_vi32, SH.count_threshold)
    assert SH.decode_selection(2, "nki") == (SH.select_count3, Q._topk_nki_vi, SH.count_threshold)
    for B in (16, 32, 64):
        assert SH.decode_selection(B, "radix") == (SH.select_count4, SH._topk_radix_vi32, SH.count_threshold_nki)
    assert SH.decode_selection(1, "radix") == (SH.select_count4, SH._topk_radix_vi32, SH.count_threshold_r16)
    if not SH._COUNT_NKI:  # CPU-only host: no silent fallback
        with pytest.raises(RuntimeError, match="NKI kernel"):
            SH.count_threshold_nki(*_cands(4, 12, 0), 12)


# ----------------------------------------------------------------------------- decode kernel arguments
def _attn_case(B, C, seed, shard, nblk=300, frac=0.3):
    g = torch.Generator().manual_seed(seed)
    NLB = C // SH.TOK_PER_SB
    NL = NLB * SH.GPB
    cache = Q.new_cache(nblk, 1)
    for k in ("k", "v"):
        cache[k].copy_((torch.randn(cache[k].shape, generator=g) * 0.7).to(torch.bfloat16))
    lbt = torch.randint(0, nblk, (B, NLB), generator=g, dtype=torch.int32)
    pos = torch.tensor([C - 1 - (r * 997) % 4096 for r in range(B)], dtype=torch.int64)
    li = torch.stack([torch.randperm(NL, generator=g)[:SH.K_SEL] for _ in range(B)]).to(torch.int32)
    gvalid = torch.rand(B, SH.K_SEL, generator=g) < frac
    gvalid[1] = False
    pos[1] = 4 * 64 * 8 + 3                                            # (p + 1) % 4 == 0: no tail either
    p1 = pos.to(torch.int32) + 1
    og = p1 >> 2
    og_local = ((og >> 2) & -8) + (og & 7)
    own = ((og >> 3) & 3) == shard
    tail = torch.where(own, p1 & 3, 0)
    groups = torch.cat([torch.where(gvalid, li, 0), og_local[:, None]], -1)[:, None]
    lim = torch.cat([gvalid.int() * Q.RATIO, tail[:, None]], -1)
    valid = (torch.arange(Q.RATIO, dtype=torch.int32) < lim[..., None]).reshape(B, 1, -1)
    return cache, lbt, pos, groups, valid



def test_attn_draws():
    """Plan 56's self-test patterns: `attn_draw` is seeded, ids distinct per row and in the table, unselected slots
    group 0 and masked, an open group with 0 .. 3 tail tokens; `regression_draw` is `_decode_self_test`'s own
    seed-4321 draw (the same tables and q12) with the self-test's validity edits, its ids folded into a smaller pool."""
    NLB, R, nblk = 256, 12, 500
    q12, lbt, gs, vs = SH.attn_draw(5, R, nblk, NLB)
    assert all(torch.equal(a, b) for a, b in zip((q12, lbt, gs, vs), SH.attn_draw(5, R, nblk, NLB)))
    assert not torch.equal(lbt, SH.attn_draw(6, R, nblk, NLB)[1])
    assert int(lbt.min()) >= 1 and int(lbt.max()) < nblk and int(gs.max()) < NLB * SH.GPB and int(gs.min()) >= 0
    for r in range(R):
        sel = vs[r, 0, :SH.K_SEL * Q.RATIO].view(SH.K_SEL, Q.RATIO)
        nv = int(sel[:, 0].sum())
        assert bool(sel[:nv].all()) and not bool(sel[nv:].any()) and not bool(gs[r, 0, nv:SH.K_SEL].any())
        assert len(set(gs[r, 0, :nv].tolist())) == nv
        tail = vs[r, 0, SH.K_SEL * Q.RATIO:]
        assert int(tail.sum()) < Q.RATIO and bool(tail[:int(tail.sum())].all())
    SH.configure(2, sink=True)
    try:
        n_local = 16384 // (SH.KV_SHARDS * Q.RATIO)
        q12, lbt, gs, vs = SH.regression_draw(600, 12, n_local, 600)
        NLB = 16384 // SH.TOK_PER_SB
        lbt0, _, _, q0 = SH._selftest_draw(torch.Generator().manual_seed(SH.ATTN_SEED), 600, 12, NLB, 16384)
        assert torch.equal(lbt, lbt0) and torch.equal(q12, q0)
        assert not bool(vs[0].any()) and bool(vs[2, 0, :SH.K_SEL * Q.RATIO].all())
        q2, lbt2, gs2, vs2 = SH.regression_draw(600, 12, n_local, 200)
        assert torch.equal(gs2, gs) and torch.equal(vs2, vs) and int(lbt2.max()) < 200 and int(lbt2.min()) >= 1
        assert torch.equal(lbt2, (lbt - 1) % 199 + 1)
    finally:
        SH.configure(4)


def test_decode_attn_args_layout():
    """The attention kernel takes the selection as it is (no layout work in the graph): lbt / groups int32, valid as a
    0 / 1 bf16 [B, 2052] mask, the pools untouched."""
    B = 8
    cache, lbt, pos, groups, valid = _attn_case(B, 16384, seed=3, shard=0, nblk=64)
    q12 = torch.zeros(B, 12, Q.HEAD_DIM, dtype=torch.bfloat16)
    q, k, v, lb, gr, vm = SH.decode_attn_args(q12, cache, lbt, groups.long(), valid)
    assert k is cache["k"] and v is cache["v"] and q.shape == q12.shape
    assert lb.dtype == torch.int32 and torch.equal(lb, lbt.int())
    assert gr.dtype == torch.int32 and torch.equal(gr, groups[:, 0].int())
    assert vm.dtype == torch.bfloat16 and vm.shape == (B, (SH.K_SEL + 1) * Q.RATIO)
    assert torch.equal(vm > 0.5, valid[:, 0])


# ----------------------------------------------------------------------------- the prefill group bias
def test_group_bias_forms():
    """group_bias(mask, open_group_local) == the masked kernel's former in-back build from global ids, on every shard,
    rows whose open group lies on another shard or past the bucket (p = C - 1); the select hook passes it through."""
    C = 16384
    NL = C // (4 * S)
    g = torch.Generator().manual_seed(7)
    pos = torch.cat([torch.randint(0, C, (60,), generator=g), torch.tensor([C - 1, C - 2, 3, 0])]).view(1, -1)
    gm = torch.rand(1, pos.shape[1], NL, generator=g) < 0.3
    for s in range(S):
        shv = torch.tensor([s])
        og = ((pos.view(-1) + 1) // Q.RATIO).to(torch.int32)
        gid = SH.local_group_ids(NL, shv, "cpu").to(torch.int32)
        old = (~(gm[0] | (gid[None, :] == og[:, None]))).to(torch.bfloat16) * SH.GROUP_BIAS
        got = SH.group_bias(gm, SH.open_group_local(pos, shv))
        assert got.dtype == torch.bfloat16 and torch.equal(got[0], old), s
    assert SH.selection_output("torch", pos, torch.tensor([0])) is SH._mask_from


def test_mask_inputs_cover_cases():
    """The self-test inputs exercise what the kernel's chunked scan must get right (2,048-column chunks)."""
    v, thr, on, quota, og = SH.mask_inputs(12, 8192)
    m = SH._mask_from(v, thr, on, quota)[0]
    tied = ((v == thr) & on)[0]
    n_tied = tied.sum(-1)
    assert bool((tied[0].view(4, 2048).sum(-1) > 0).all()), "row 0's tie spans every chunk"
    assert 0 < int(quota[0, 0, 0]) < int(n_tied[0])
    assert int((m[1] & tied[1]).sum()) == 0 and bool((~on[0, 2]).all()) and int(n_tied[3]) < int(quota[0, 3, 0])
    assert bool((v[0, 4][tied[4]] == 0).all()) and bool(torch.signbit(v[0, 4][tied[4]]).any())
    assert bool(tied[5, :6144].sum() == 0) and int((m[5] & tied[5]).sum()) == int(n_tied[5]) - 1
    assert bool((og[0, ::4] == -1).all()) and bool((og[0, 1::4] >= 0).all())


@pytest.mark.skipif(not HAVE_SIM, reason="needs nki (CPU simulator)")
@pytest.mark.parametrize("R,NL", [(128, 1024), (512, 4096), (256, 8192)])
def test_group_bias_kernel_simulated(R, NL):
    from merlin.serving.qwen3_8_flash_next.neuron.ops.qsa_sharded_mask_nki import qsa_group_bias

    f = nki.simulate(nki.jit(qsa_group_bias))[2]
    v, thr, on, quota, og = SH.mask_inputs(R, NL, seed=R + NL)
    st = torch.cat([thr, on.float(), quota, og], dim=-1).reshape(R, 4)
    out = np.asarray(f(v.reshape(R, NL).numpy(), st.numpy())).astype(np.float32)
    want = SH.group_bias(SH._mask_from(v, thr, on, quota), og)[0]
    assert torch.equal(torch.from_numpy(out).to(torch.bfloat16), want)


def test_key_tiles_layout():
    K = torch.randn(8192, Q.HEAD_DIM).to(torch.bfloat16)
    kT = SH.key_tiles(K)
    assert tuple(kT.shape) == (4, Q.HEAD_DIM, 2048) and torch.equal(kT[2, 5, 77], K[2 * 2048 + 77, 5])


# ----------------------------------------------------------------------------- addressing and helpers
def test_ntile():
    """ntile: key tiles past the row tile's last position (relative to the shard's first own token) are skipped."""
    KB, nit = 2048, 8
    for shard in range(S):
        for start in (0, 50, 8191, 8192 + 31, 8192 + 32 * shard, 30000, 65536 - 128, 70000):
            pos = (start + torch.arange(256)).to(torch.int32)
            nt = SH.ntile(pos, torch.tensor([shard]), KB, nit)
            assert nt.dtype == torch.int32 and tuple(nt.shape) == (2, 1)
            for rt in range(2):
                top = int(pos[rt * 128:(rt + 1) * 128].max())
                want = max(1, sum(1 for i in range(nit) if 4 * KB * i + 32 * shard <= top))
                assert int(nt[rt, 0]) == want, (shard, start, rt)


def test_local_addressing():
    for s in range(S):
        shv = torch.tensor([s])
        gid = SH.local_group_ids(64, shv, "cpu")
        back, owner = SH.gid_to_local(gid)
        assert torch.equal(back, torch.arange(64)) and bool((owner == s).all())
        assert torch.equal(SH.gid_table(64, s), gid.float())
        p = SH.local_positions(256, shv, "cpu")
        assert bool(((p // 32) % S == s).all()) and torch.equal(p // 4 // 8 % S, torch.full((256,), s))
        lbt = torch.tensor([[7, 9, 11]])
        slots, own = SH.local_token_slots(lbt, torch.tensor([[32 * s, 32 * (s + 4) + 5, 32 * ((s + 1) % S)]]), shv)
        assert own.tolist() == [[True, True, False]]
        assert slots.tolist() == [[7 * 32, 9 * 32 + 5, 0]]
    assert SH.pool_bytes(8193) == 8193 * 35 * 1024 * 12 and SH.pool_bytes(8193) / 2**30 <= 3.29
    assert sum(t.numel() * t.element_size() for t in Q.new_cache(8193, 1, device="meta").values()) * 12 == \
        SH.pool_bytes(8193)
    assert not SH.dense(16384) and SH.dense(2048)


def test_configure_once_and_ring_gather(monkeypatch):
    """qsa's process-global settings (EngineConfig.qsa_ring_gather, kv_k_scale / kv_v_scale) are configured once per
    process: the same value again is a no-op, another raises; `kv_scales_override` scopes a self-test's scales. The
    ring gathers ("flat": origin/main's, "2idx") read the same keys."""
    monkeypatch.setattr(Q, "_CONFIGURED", {})
    for name in ("RING_GATHER", "KV_K_SCALE", "KV_V_SCALE"):
        monkeypatch.setattr(Q, name, getattr(Q, name))
    Q.configure_ring_gather("2idx")
    Q.configure_ring_gather("2idx")
    with pytest.raises(RuntimeError, match="ring_gather"):
        Q.configure_ring_gather("flat")
    with pytest.raises(ValueError):
        Q.configure_ring_gather("2index")
    assert Q.RING_GATHER == "2idx"
    Q.configure_kv_scales(1.0, 2.0)
    Q.configure_kv_scales(1, 2)
    with pytest.raises(RuntimeError, match="kv_scales"):
        Q.configure_kv_scales(1.0, 1.0)
    with Q.kv_scales_override(1.5, 3.0):
        assert (Q.KV_K_SCALE, Q.KV_V_SCALE) == (1.5, 3.0)
    assert (Q.KV_K_SCALE, Q.KV_V_SCALE) == (1.0, 2.0)
    with pytest.raises(ValueError), Q.kv_scales_override(0.0, 1.0):
        pass
    assert (Q.KV_K_SCALE, Q.KV_V_SCALE) == (1.0, 2.0)

    g = torch.Generator().manual_seed(11)
    nblk, R, B = 6, 8, 3
    ring = torch.randn(nblk, R, Q.IDX_DIM, generator=g).to(torch.bfloat16)
    bt = torch.randperm(nblk, generator=g)[:4].view(1, 4).expand(B, 4).contiguous()
    positions = torch.tensor([[17], [40], [101]])
    tok = (positions // Q.RATIO * Q.RATIO - 8).clamp_min(0) + torch.arange(12).view(1, 12)
    raw_k = torch.randn(B, Q.IDX_DIM, generator=g).to(torch.bfloat16)
    own = Q.token_slots(bt, positions, width=R)
    slots = Q.token_slots(bt, tok, width=R)
    out = {}
    for m in Q.RING_GATHERS:
        monkeypatch.setattr(Q, "RING_GATHER", m)
        out[m] = Q.ring_raw(ring, slots, tok, raw_k, positions, own)
    assert torch.equal(out["flat"].view(torch.int16), out["2idx"].view(torch.int16))
    assert torch.equal(out["flat"][0, 0], ring.view(-1, Q.IDX_DIM)[slots[0, 0]])
