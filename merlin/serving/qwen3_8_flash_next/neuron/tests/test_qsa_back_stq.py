"""Plan 138: K_ATTN_V2's stq revision (ops/qsa_back_stq_nki.py), the union back's served attention, on the CPU.

stq = rev 8's body (`qsa_prefill_v2_union_attn`) with three store-side changes, measured on device in plan 138 stage 1
(j735): r4 (o_run / mlT as 4-slot rings), ml1 (m and l packed into one output `mlo [NTP + 2, 2 * 120]`, one store per
trip) and mla (that store on the compiler-chosen DMA queue). `union_kernel_outputs_v2` unpacks mlo (`unpack_ml`), so
every consumer (the served `qsa_pf_pack_olm_rows_s2`, `union_merge_v2`) sees rev 8's layout.

These tests run the real NKI kernels on both LNC2 programs (`_nki_cpu_verifier`, trip counts checked equal, B08):
  - stq bit for bit rev 8 on (o, m, l) over the NTP tiles, FP8 and BF16 KV, u ~ 2208 and u ~ 907 with Sort-2
    overflow tiles and partial windows;
  - `union_kernel_outputs_v2` calls stq (no fallback to rev 8) and returns rev 8's (o, m, l);
  - the start-up self-test: passes, and raises on a one-bit difference;
  - the 4-rank TP4 V2.7 front + back (plan 104's trim pair, as served): the layer output bit for bit rev 8's;
  - the module is rev 8's source plus exactly the three changes, under the SDK 2.33 invariants; distinct NEFF keys.
The device proof was plan 138's bench (the engine self-test on 16 ranks and the timed A/B, j735 / j756).
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest
import torch

from merlin.serving.qwen3_8_flash_next.neuron import nki_cache_key
from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa as Q
from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_prefill_v2 as V2
from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_prefill_v27 as V27
from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_sharded as SH
from merlin.serving.qwen3_8_flash_next.neuron.tests import _nki_cpu_verifier as CV
from merlin.serving.qwen3_8_flash_next.neuron.tests.test_qsa_prefill_v27 import ThreadGroup, _run_threads

if torch.get_num_threads() > 2:
    torch.set_num_threads(2)

FP8 = torch.float8_e4m3fn
OPS = Path(__file__).resolve().parents[1] / "ops"


@pytest.fixture(autouse=True)
def _ks2_layout():
    prev = SH.KV_SHARDS
    SH.configure(2)
    try:
        yield
    finally:
        SH.configure(prev)


def _modules():
    return CV.load_v2_nki_module(), CV.load_back_stq_nki_module()


def _case(K, T, window, NL, u, *, overflow=False, partial=False, kv_dtype=FP8, n_blk=64):
    inp = back_inputs(T, window, NL, 1, u, overflow=overflow, partial=partial, n_blk=n_blk, kv_dtype=kv_dtype)
    rc, uc = K["union_prep"](inp["sel_gid"], inp["lbt"], inp["pos"], inp["se"], inp["sh"])
    args = (inp["q_tiles"], inp["k_pool"], inp["v_pool"], *K["union_plan"](rc, uc, inp["pbase"]))
    return inp, args, inp["q_tiles"].shape[0], uc


def _bitwise(cmp):
    return all(cmp[f"{x}_bitwise"] for x in "oml")


def back_inputs(T: int, window: int, NL: int, shard: int, u_target: int, *, overflow: bool = False,
                partial: bool = True, n_blk: int = 1024, kv_dtype=None, seed: int = 125) -> dict:
    """K_PREP_V2 -> K_PLAN_V2 -> K_ATTN_V2 inputs on the CPU (plan 138 stage 1's bench inputs): W staggered windows
    over the context bucket (C = 8 NL tokens), per-window block tables, and a selection whose per-tile union on this
    shard is ~u_target groups: row r of a tile picks the shard's local groups
    [base + r * step, base + r * step + 256) (union 256 + 9 step) plus 256 groups of the other shard, all below the
    tile's first position. partial: a partial window in each half (all-masked tiles past seq_end); overflow: one tile
    per half with ~2,300 groups (K_PREP_V2's Sort-2 exact fallback). Also the served composition's own inputs: q12
    [T, 12, 256], positions / seq_end int64, sel_gid [1, T, 512], kv_shard [1] int64."""
    kv_dtype = Q.FP8 if kv_dtype is None else kv_dtype
    GPB, TOPK, TR, HQ, D = V2.GPB, V2.TOPK, V2.TR, V2.HQ, V2.D
    W = T // window
    LB = NL // GPB
    C = NL * Q.RATIO * 2
    g = torch.Generator().manual_seed(seed * 1000003 + NL * 7 + T * 3 + shard + u_target * 11)
    starts = []
    for w in range(W):
        st = (((C - window) * (w + 1)) // W // 4) * 4 + 2
        starts.append(min(st, C - window))
    pos = torch.cat([torch.arange(st, st + window, dtype=torch.int32) for st in starts], dim=0)
    se_l = [st + window for st in starts]
    if partial:
        se_l[W // 2 - 1] = starts[W // 2 - 1] + (3 * window) // 4
        se_l[W - 1] = starts[W - 1] + window // 2
    se = torch.tensor(se_l, dtype=torch.int32).reshape(W, 1)
    lbt = torch.stack([(torch.arange(LB, dtype=torch.int32) * 7 + w * 13) % (n_blk - 1) + 1 for w in range(W)], dim=0)
    step = max(0, min(256, round((u_target - 256) / 9)))
    span = 256 + 9 * step

    def gid(lg, sh):
        return ((lg >> 3) << 4) | (sh * GPB) | (lg & 7)

    sg = torch.empty((T, TOPK), dtype=torch.int32)
    for t0 in range(0, T, TR):
        vis_l = ((int(pos[t0].item()) + 1) // Q.RATIO) // 2  # this shard's local groups below the tile's first row
        hi = max(vis_l - span, 1)
        base = int(torch.randint(0, hi, (1,), generator=g).item())
        base_o = int(torch.randint(0, max(vis_l - 256, 1), (1,), generator=g).item())
        for r in range(min(TR, T - t0)):
            lg = (torch.arange(256, dtype=torch.int32) + base + r * step).clamp(max=max(vis_l - 1, 0))
            lo = (torch.arange(256, dtype=torch.int32) + base_o).clamp(max=max(vis_l - 1, 0))
            sg[t0 + r, :256] = gid(lg, shard)
            sg[t0 + r, 256:] = gid(lo, 1 - shard)
    if overflow:
        lg_ov = torch.arange(3000, dtype=torch.int32)
        for w, tj in ((1, 0), (W - 2, 3)):
            r0 = w * window + tj * TR
            for r in range(TR):
                sg[r0 + r, :320] = gid(lg_ov[r * 220:r * 220 + 320], shard)
    q12 = (torch.randn(T, HQ, D, generator=g) * 0.5).to(torch.bfloat16)
    k_pool = Q.to_pool_dtype((torch.randn(n_blk, Q.BLOCK_SIZE, 1, D, generator=g) * 0.25).to(torch.bfloat16), kv_dtype)
    v_pool = Q.to_pool_dtype((torch.randn(n_blk, Q.BLOCK_SIZE, 1, D, generator=g) * 0.25).to(torch.bfloat16), kv_dtype)
    k_pool[0].zero_()
    v_pool[0].zero_()
    sh = torch.tensor([shard], dtype=torch.int64)
    ks = Q.KV_K_SCALE if kv_dtype == Q.FP8 else 1.0
    q_tiles, pbase = V2.v2_back_glue(q12, pos, sh, W, k_scale=ks)
    return dict(sel_gid=sg, lbt=lbt, pos=pos.reshape(T, 1).contiguous(), se=se, sh=sh.reshape(1, 1).to(torch.int32),
                q_tiles=q_tiles, k_pool=k_pool, v_pool=v_pool, pbase=pbase, q12=q12,
                pos64=pos.to(torch.int64), se64=se.reshape(W).to(torch.int64), sel3=sg.reshape(1, T, TOPK).contiguous(),
                sh64=sh)


def _rev8_packed(K):
    """Rev 8 behind the stq call's contract: (o, mlo) with mlo = [m | l], so `union_kernel_outputs_v2` returns rev 8's
    (o, m, l) through `unpack_ml`."""
    def call(*a):
        o, m, l = K["union_attn"](*a)
        return o, torch.cat([m, l], dim=1)
    return call


# ----------------------------------------------------------------------------- module and registry
def test_module_constants_and_keys():
    V2K, STQ = _modules()
    assert "union_attn_stq" in CV.make_v2_cpu_kernels()
    for k in ("PMAX", "TR", "HQ", "PR", "D", "NTOK", "GW", "KC_ATTN", "NSUB_ATTN", "KT_ATTN", "U_ATTN", "UN_ATTN",
              "MF_ATTN", "PADROW", "RESET", "REP", "NEG"):
        assert getattr(STQ, k) == getattr(V2K, k), k
    assert STQ.NRING == V2K.U_ATTN == 4
    entries = [STQ.qsa_prefill_v2_union_attn_stq, V2K.qsa_prefill_v2_union_attn]
    qnames = [fn.__qualname__ for fn in entries]
    assert len(set(qnames)) == 2, qnames
    keys = [nki_cache_key.salted_key(fn.__qualname__, fn) for fn in entries]
    assert len(set(keys)) == 2, f"B03: colliding cache keys {keys}"


# ----------------------------------------------------------------------------- the kernel
@pytest.mark.parametrize("kv_dtype,u,overflow,partial", [(FP8, 2208, False, False), (FP8, 907, True, True),
                                                          (torch.bfloat16, 907, True, True)],
                         ids=["fp8_u2208", "fp8_u907_overflow_partial", "bf16_u907_overflow_partial"])
def test_stq_bitwise_vs_rev8(kv_dtype, u, overflow, partial):
    """T = 256, W = 4 windows of 64, NL = 8192 (C = 65k): stq against rev 8 on the same K_PLAN_V2 outputs, bit for
    bit on (o, m, l) over the NTP tiles after `unpack_ml` (u ~ 2208: ~9 trips per tile; Sort-2 overflow tiles with
    ~2,300 groups and all-masked rows past a partial window's end)."""
    V2K, STQ = _modules()
    K = CV.make_v2_cpu_kernels()
    _, args, NTP, uc = _case(K, 256, 64, 8192, u, overflow=overflow, partial=partial, kv_dtype=kv_dtype)
    n_iter = int(args[-1].reshape(-1)[0])
    assert n_iter > 8, f"case too small: one unrolled loop body (n_iter {n_iter})"
    if overflow:
        assert int(uc.max()) > 2048, int(uc.max())
    ref = CV.run_nki_lnc2(V2K.qsa_prefill_v2_union_attn, *args)
    o, mlo = CV.run_nki_lnc2(STQ.qsa_prefill_v2_union_attn_stq, *args)
    assert tuple(mlo.shape) == (NTP + 2, 2 * V2.PR) and mlo.dtype == torch.float32
    cmp = V2.compare_oml(ref, (o, *V2.unpack_ml(mlo)), NTP)
    assert _bitwise(cmp), cmp


def test_unpack_ml():
    mlo = torch.arange(6 * 240, dtype=torch.float32).reshape(6, 240)
    m, l = V2.unpack_ml(mlo)
    assert m.shape == l.shape == (6, 120) and m.is_contiguous() and l.is_contiguous()
    assert torch.equal(m, mlo[:, :120]) and torch.equal(l, mlo[:, 120:])
    assert m.view(-1).shape == (720,)  # union_merge_v2 views m / l; pack_olm_rows reshapes them


# ----------------------------------------------------------------------------- union_kernel_outputs_v2
def _union_args(inp, T, W):
    return (inp["q12"], inp["k_pool"], inp["v_pool"], inp["lbt"], inp["pos64"], inp["se64"], inp["sel3"],
            inp["sh64"], W)


def test_union_outputs_use_stq():
    """union_kernel_outputs_v2 calls the stq kernel once (rev 8 never) and returns (o, unpacked m, unpacked l) of that
    call: bit for bit rev 8's (o, m, l) over the NTP tiles."""
    K = CV.make_v2_cpu_kernels()
    calls, outs = [], {}

    def spy(name):
        def call(*a):
            calls.append(name)
            outs[name] = K[name](*a)
            return outs[name]
        return call

    kern = dict(K) | {n: spy(n) for n in ("union_attn", "union_attn_stq")}
    T, window, NL = 128, 64, 8192
    inp = back_inputs(T, window, NL, 1, 907, overflow=False, partial=True, n_blk=64, kv_dtype=FP8)
    ua = _union_args(inp, T, T // window)
    ks = Q.KV_K_SCALE
    r1 = V2.union_kernel_outputs_v2(*ua, kernels=kern, k_scale=ks)
    assert calls == ["union_attn_stq"]
    o, mlo = outs["union_attn_stq"]
    assert r1[0] is o and torch.equal(r1[1], mlo[:, :V2.PR]) and torch.equal(r1[2], mlo[:, V2.PR:])
    r8 = V2.union_kernel_outputs_v2(*ua, kernels=dict(K) | {"union_attn_stq": _rev8_packed(K)}, k_scale=ks)
    assert _bitwise(V2.compare_oml(r8, r1, inp["q_tiles"].shape[0]))


def test_missing_stq_kernel_raises(monkeypatch):
    """No CPU stq kernel and no NKI: the union back raises (never a silent fallback to rev 8)."""
    K = CV.make_v2_cpu_kernels()
    kern = {k: v for k, v in K.items() if k != "union_attn_stq"}
    monkeypatch.setattr(V2, "_TEST_KERNELS", None)
    monkeypatch.setattr(V2, "_JIT_V2", {})  # no NKI kernels either, whether or not nki imports on this host
    T, window = 128, 64
    inp = back_inputs(T, window, 8192, 1, 907, n_blk=64, kv_dtype=FP8)
    with pytest.raises(RuntimeError):
        V2.union_kernel_outputs_v2(*_union_args(inp, T, T // window), kernels=kern)


# ----------------------------------------------------------------------------- the start-up self-test
def test_self_test_cpu():
    """Clean and Sort-2 overflow, partial windows, the pool embedded into a larger block count (the engine passes
    the served pool's)."""
    rep = V2.union_attn_stq_self_test("cpu", 256, 64, (8192,), 1, kernels=CV.make_v2_cpu_kernels(), kv_dtype=FP8,
                                      n_blk=64, pool_blocks=96, log=lambda m: None)
    assert rep["ok"] and rep["pool_blocks"] == 96 and rep["entries"] == ["union_attn_stq"]
    assert set(k for k in rep if k.startswith("NL")) == {"NL8192_clean", "NL8192_overflow"}
    assert rep["NL8192_overflow"]["u_max"] > 2048 and rep["NL8192_clean"]["u_max"] < 2048


def test_self_test_raises_on_a_bit():
    """One flipped bit of one l value in one packed row: strict raises; not strict reports it."""
    K = CV.make_v2_cpu_kernels()

    def broken(*a):
        o, mlo = K["union_attn_stq"](*a)
        mlo = mlo.clone()
        mlo.view(torch.int32)[3, V2.PR + 7] ^= 1
        return o, mlo

    kern = dict(K) | {"union_attn_stq": broken}
    with pytest.raises(RuntimeError, match="self-test failed"):
        V2.union_attn_stq_self_test("cpu", 256, 64, (8192,), 1, kernels=kern, kv_dtype=FP8, n_blk=64,
                                    cases=("clean",), log=lambda m: None)
    rep = V2.union_attn_stq_self_test("cpu", 256, 64, (8192,), 1, kernels=kern, kv_dtype=FP8, n_blk=64,
                                      cases=("clean",), strict=False, log=lambda m: None)
    c = rep["NL8192_clean"]["union_attn_stq"]
    assert not rep["ok"] and c["o_bitwise"] and c["m_bitwise"] and not c["l_bitwise"] and c["l_ndiff"] == 1


def test_engine_runs_the_self_test():
    """engine.py calls the self-test at start-up for the V2.7 union back, at every union bucket, strict (it raises)
    and on the served pool's block count."""
    src = (Path(__file__).resolve().parents[1] / "engine" / "engine.py").read_text()
    i = src.index("qsa_v2.union_attn_stq_self_test(")
    block = src[src.rindex("\n        if ", 0, i):src.index("\n        if ", i)]
    for s in ('"chunk_v27"', "C >= qsa_sh.UNION_PD_MIN_C", "strict=True", "pool_blocks=ecfg.num_blocks",
              "kv_dtype=kv_dt", "self.kv_shard"):
        assert s in block, s


# ----------------------------------------------------------------------------- 4-rank TP4: stq == rev 8
def _tp4_setup(C, T, window, starts, n_valids, seed):
    """Sharded caches, weights and inputs of the 4 TP ranks (kv_shards 2), as test_qsa_prefill_v27's e2e test."""
    W = T // window
    TP, S_SH = 4, 2
    LB = C // (Q.BLOCK_SIZE * S_SH)
    D_MODEL, HKV, D_HEAD = 2560, Q.NUM_KV_HEADS, Q.HEAD_DIM
    g = torch.Generator().manual_seed(seed)
    lin = lambda o, i, s=1.0: (torch.randn(o, i, generator=g) * (s / i ** 0.5)).to(torch.bfloat16)  # noqa: E731
    ln = lambda n: (torch.randn(n, generator=g) * 0.1).to(torch.bfloat16)  # noqa: E731
    w_full = {
        "q_proj": lin(Q.NUM_HEADS * 2 * D_HEAD, D_MODEL), "k_proj": lin(HKV * D_HEAD, D_MODEL),
        "v_proj": lin(HKV * D_HEAD, D_MODEL), "o_proj": lin(D_MODEL, Q.NUM_HEADS * D_HEAD),
        "q_norm": ln(D_HEAD), "k_norm": ln(D_HEAD), "idx_qk": lin(Q.IDX_HEADS * Q.IDX_DIM + Q.IDX_DIM, D_MODEL, 2.0),
        "idx_q_ln": ln(Q.IDX_DIM), "idx_k_ln": ln(Q.IDX_DIM),
    }
    NBLK = W * LB + 16
    caches = []
    for _ in range(TP):
        cc = {"k": (torch.randn(NBLK, Q.BLOCK_SIZE, 1, D_HEAD, generator=g) * 0.2).to(torch.bfloat16),
              "v": (torch.randn(NBLK, Q.BLOCK_SIZE, 1, D_HEAD, generator=g) * 0.2).to(torch.bfloat16),
              "comp": (torch.randn(NBLK, Q.BLOCK_SIZE // Q.RATIO, 128, generator=g) * 0.2).to(torch.bfloat16),
              "raw": (torch.randn(NBLK, Q.BLOCK_SIZE, 128, generator=g) * 0.2).to(torch.bfloat16)}
        for t in cc.values():
            t[0].zero_()
        caches.append(cc)
    bt = torch.stack([torch.arange(1 + w * LB, 1 + (w + 1) * LB, dtype=torch.int32) for w in range(W)], dim=0)
    x = (torch.randn(T, D_MODEL, generator=g) * 0.3).to(torch.bfloat16)
    rope_tab = Q.make_rope_table(C + window)
    positions = torch.cat([torch.arange(st, st + window, dtype=torch.int64) for st in starts], dim=0)
    seq_end = torch.tensor([starts[w] + n_valids[w] for w in range(W)], dtype=torch.int64)
    ws = [Q.prepare_qsa_weights(Q.shard_qsa_weights(w_full, r, TP)) for r in range(TP)]
    return dict(W=W, TP=TP, S_SH=S_SH, caches=caches, bt=bt, x=x, rope_tab=rope_tab, positions=positions,
                seq_end=seq_end, ws=ws)


def _tp4_run(s, kernels):
    kv_groups = [ThreadGroup(s["S_SH"]), ThreadGroup(s["S_SH"])]
    tp_group = ThreadGroup(s["TP"])
    window = s["x"].shape[0] // s["W"]

    def run_rank(r):
        h, sh = r // s["S_SH"], r % s["S_SH"]
        ag_kv = lambda t: kv_groups[h].all_gather(sh, t)  # noqa: E731
        rs_kv = lambda t: kv_groups[h].reduce_scatter(sh, t)  # noqa: E731
        a2a_kv = lambda t: kv_groups[h].all_to_all(sh, t)  # noqa: E731
        ag_tp = lambda t: tp_group.all_gather(r, t)  # noqa: E731
        tr = torch.tensor([r], dtype=torch.int64)
        q, gate, sel_gid, valid = V27.prefill_front_v27(
            s["x"], s["ws"][r], s["caches"][r], s["rope_tab"], s["positions"], s["seq_end"], s["bt"],
            torch.tensor([sh], dtype=torch.int64), ag=ag_kv, ag_tp=ag_tp, tp_rank=tr, window=window,
            kernels=kernels)
        return V27.prefill_back_v27(
            q, gate, sel_gid, valid, s["caches"][r], s["positions"], s["bt"], torch.tensor([sh], dtype=torch.int64),
            s["ws"][r]["o_proj"], ag=ag_kv, rs=rs_kv, a2a=a2a_kv, window=window, seq_end=s["seq_end"],
            kernels=kernels, pair=(tr, ag_tp))

    return _run_threads(range(s["TP"]), run_rank, kv_groups + [tp_group])


def test_tp4_front_back_stq_bitwise_rev8():
    """C = 65k (NL 8192), T = 256, W = 4 (a short, a deep, a padded and an empty-tail window), the served V2.7 back
    (union + zero-copy pack_olm_rows + a2a merge + gate + o_proj) with plan 104's trim pair: every rank's layer
    output with stq is bit for bit the one with rev 8 in its place."""
    s = _tp4_setup(65536, 256, 64, [100, 12000, 40000, 64000], [64, 64, 64, 32], seed=1381)
    kern = CV.make_v27_cpu_kernels()
    K2 = CV.make_v2_cpu_kernels()
    calls = []

    def stq_spy(*a):
        calls.append("union_attn_stq")
        return kern_stq_base(*a)

    kern_stq_base = kern["v2_union_attn_stq"]
    on = _tp4_run(s, dict(kern) | {"v2_union_attn_stq": stq_spy})
    assert calls.count("union_attn_stq") == s["TP"]
    rev8 = _tp4_run(s, dict(kern) | {"v2_union_attn_stq": _rev8_packed(K2)})
    for r in range(s["TP"]):
        assert torch.equal(rev8[r], on[r]), (r, (rev8[r].float() - on[r].float()).abs().max())


# ----------------------------------------------------------------------------- the source: rev 8 + r4 + ml1 + mla
REV8_TO_STQ = (  # (rev 8's text, stq's text) in the function body: plan 138's three changes, nothing else
    ("    m = nl.ndarray((NO, PR), dtype=f32, buffer=nl.shared_hbm)\n"
     "    l = nl.ndarray((NO, PR), dtype=f32, buffer=nl.shared_hbm)\n",
     "    mlo = nl.ndarray((NO, 2 * PR), dtype=f32, buffer=nl.shared_hbm)  # ml1: row t = [m | l] of tile t\n"),
    ('f"qsa_prefill_v2_union_attn: bad shapes', 'f"qsa_prefill_v2_union_attn_stq: bad shapes'),
    ("    o_run = [nl.ndarray((PR, D), dtype=f32, buffer=nl.sbuf) for _ in range(2)]\n",
     "    o_run = [nl.ndarray((PR, D), dtype=f32, buffer=nl.sbuf) for _ in range(NRING)]  # r4: 4-slot ring\n"),
    ("    mlT = [nl.ndarray((2, PR), dtype=f32, buffer=nl.sbuf) for _ in range(2)]\n",
     "    mlT = [nl.ndarray((2, PR), dtype=f32, buffer=nl.sbuf) for _ in range(NRING)]  # r4: 4-slot ring\n"),
    ("        nisa.memset(dst=Ro[h], value=0, engine=vec)\n",
     "        nisa.memset(dst=Ro[h], value=0, engine=vec)\n"
     "    for r in range(2, NRING):  # r4: the rings' slots 2 and 3\n"
     "        nisa.memset(dst=o_run[r], value=0.0, engine=vec)\n"
     "        nisa.memset(dst=mlT[r], value=0.0, engine=vec)\n"),
    ("syncpk store.", "the stores."),
    ("        c, b = u % 2, (u - 1) % 2\n",
     "        c, b = u % 2, (u - 1) % 2\n"
     "        co, bo = u % NRING, (u - 1) % NRING  # r4: o_run / mlT ring slots (rev 8: c, b)\n"),
    ("dst=o_run[c], data=o_run[b],", "dst=o_run[co], data=o_run[bo],"),
    ("src=o_run[c], dge_mode=hw, engine=sync,", "src=o_run[co], dge_mode=hw, engine=sync,"),
    ("nisa.tensor_copy(dst=mlT[c], src=mlT_ps,", "nisa.tensor_copy(dst=mlT[co], src=mlT_ps,"),
    ("        nisa.dma_copy(dst=m.ap(pattern=[[PR, 1], [1, PR]], offset=0, scalar_offset=orow, indirect_dim=0),\n"
     "                      src=mlT[c][0:1, :], dge_mode=hw, engine=sync, oob_mode=nisa.oob_mode.error)\n"
     "        nisa.dma_copy(dst=l.ap(pattern=[[PR, 1], [1, PR]], offset=0, scalar_offset=orow, indirect_dim=0),\n"
     "                      src=mlT[c][1:2, :], dge_mode=hw, engine=sync, oob_mode=nisa.oob_mode.error)\n",
     "        # ml1 + mla: both rows of mlT (m, l) in ONE store into the packed row, on the compiler-chosen DMA queue\n"
     "        nisa.dma_copy(dst=mlo.ap(pattern=[[PR, 2], [1, PR]], offset=0, scalar_offset=orow, indirect_dim=0),\n"
     "                      src=mlT[co], oob_mode=nisa.oob_mode.error)\n"),
    ("    nisa.dma_copy(dst=l.ap(pattern=[[PR, 1], [1, PR]], offset=sink_r * PR), src=mlT[0][1:2, :],\n"
     "                  dge_mode=hw, engine=sync, oob_mode=nisa.oob_mode.error)\n"
     "    nisa.memset(dst=mlT[0][0:1, :], value=NEG, engine=vec)\n"
     "    nisa.dma_copy(dst=m.ap(pattern=[[PR, 1], [1, PR]], offset=sink_r * PR), src=mlT[0][0:1, :],\n"
     "                  dge_mode=hw, engine=sync, oob_mode=nisa.oob_mode.error)\n",
     "    nisa.memset(dst=mlT[0][0:1, :], value=NEG, engine=vec)\n"
     "    nisa.dma_copy(dst=mlo.ap(pattern=[[PR, 2], [1, PR]], offset=sink_r * 2 * PR), src=mlT[0],\n"
     "                  dge_mode=hw, engine=sync, oob_mode=nisa.oob_mode.error)\n"),
    ("    return o, m, l\n", "    return o, mlo\n"),
)


def _body(path: Path, name: str) -> str:
    """The function's source after its docstring."""
    src = path.read_text()
    fn = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == name)
    lines = src.splitlines(keepends=True)
    return "".join(lines[fn.body[1].lineno - 1:fn.end_lineno])


def test_stq_is_rev8_plus_the_three_changes():
    rev8 = _body(OPS / "qsa_prefill_v2_nki.py", "qsa_prefill_v2_union_attn")
    for old, new in REV8_TO_STQ:
        assert rev8.count(old) == 1, old
        rev8 = rev8.replace(old, new)
    assert rev8 == _body(OPS / "qsa_back_stq_nki.py", "_union_attn_stq_body")


def test_static_source_invariants():
    """SDK 2.33: no oob_mode.skip (B07) and every access-pattern DMA with oob_mode=error, no nl.power (B14), no
    mixed bit / arith tensor_scalar, no `.view(` on a dst, all SBUF hoisted out of loops and closures (NCC_IGCA040),
    one flat fori_loop; the per-trip ml store has no queue (mla) and writes both mlT rows ([[PR, 2], [1, PR]], ml1)."""
    src = (OPS / "qsa_back_stq_nki.py").read_text()
    tree = ast.parse(src)
    assert src.count("hw, oob_err = nisa.dge_mode.hwdge, nisa.oob_mode.error") == 1  # the alias the body uses
    ERR = ("nisa.oob_mode.error", "oob_err")
    bit_ops = {"bitwise_and", "bitwise_or", "bitwise_xor", "left_shift", "right_shift"}
    n_dma = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            assert not (node.attr == "skip" and isinstance(node.value, ast.Attribute)
                        and node.value.attr == "oob_mode"), "B07: oob_mode.skip"
            assert not (node.attr == "power" and isinstance(node.value, ast.Name) and node.value.id == "nl"), "B14"
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            kw = {k.arg: ast.unparse(k.value) for k in node.keywords}
            if node.func.attr == "tensor_scalar" and kw.get("op0") and kw.get("op1"):
                assert any(b in kw["op0"] for b in bit_ops) == any(b in kw["op1"] for b in bit_ops), node.lineno
            if isinstance(node.func.value, ast.Name) and node.func.value.id == "nisa" and "dst" in kw:
                assert ".view(" not in kw["dst"], node.lineno
            if node.func.attr == "dma_copy":
                n_dma += 1
                dyn = any(x in kw.get("dst", "") + kw.get("src", "") for x in ("scalar_offset", "vector_offset", "ap("))
                assert kw.get("oob_mode", ERR[0]) in ERR, (node.lineno, kw)
                assert not dyn or kw.get("oob_mode") in ERR, (node.lineno, kw)
                if kw["dst"].startswith("mlo.ap(") and "scalar_offset" in kw["dst"]:
                    assert "dge_mode" not in kw and "engine" not in kw and "[[PR, 2], [1, PR]]" in kw["dst"]
                    assert kw["src"] == "mlT[co]"
    assert n_dma >= 8, n_dma
    body = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_union_attn_stq_body")
    for sub in ast.walk(body):
        if isinstance(sub, (ast.FunctionDef, ast.For)) and sub is not body:
            for call in ast.walk(sub):
                if isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute) and call.func.attr == "ndarray":
                    kw = {k.arg: ast.unparse(k.value) for k in call.keywords}
                    assert kw.get("buffer") != "nl.sbuf", f"L{call.lineno}: SBUF alloc inside a loop / closure"
    fori = [c for c in ast.walk(body) if isinstance(c, ast.Call) and isinstance(c.func, ast.Attribute)
            and c.func.attr == "fori_loop"]
    assert len(fori) == 1


# ----------------------------------------------------------------------------- served-shape compile (the task image)
def _nki_cc_ready() -> bool:
    import importlib.util
    import shutil

    mods = all(importlib.util.find_spec(m) is not None for m in ("nki", "ml_dtypes"))
    return mods and bool(shutil.which("neuronx-cc"))


@pytest.mark.skipif(not _nki_cc_ready(), reason="needs nki + ml_dtypes + neuronx-cc (the task image)")
@pytest.mark.parametrize("nblk", [8192, 31000])
@pytest.mark.parametrize("entry", ["qsa_prefill_v2_union_attn_stq"])
def test_served_shape_compiles(entry, nblk, tmp_path, monkeypatch):
    """The stq entry compiles with neuronx-cc at the served back's shape (T = 4096, W = 8, NL = 32,768, FP8 KV, LNC2)
    on stage 1's 8,192-block pool and the served prefill pool's 31,000 blocks: no DMA lowered to skip out of bounds
    (`oob_is_err=false`), one loop per program, the two programs' instruction stats equal (printed: STATS)."""
    import importlib
    import re

    import ml_dtypes
    import nki
    import numpy as np
    from nki.framework.compiled import StandaloneKernel

    monkeypatch.setenv("NEURON_LOGICAL_NC_CONFIG", "2")
    monkeypatch.setenv("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")
    monkeypatch.chdir(tmp_path)  # neuronx-cc writes into its cwd
    V2K = importlib.import_module("merlin.serving.qwen3_8_flash_next.neuron.ops.qsa_prefill_v2_nki")
    STQ = importlib.import_module("merlin.serving.qwen3_8_flash_next.neuron.ops.qsa_back_stq_nki")
    T, W, NL = 4096, 8, 32768
    NTP, _, RT = V2.v2_prep_geometry(T, W, NL)
    _, _, NIT, KF = V2K.plan_v2_geometry(NTP, RT)
    bf, f8 = ml_dtypes.bfloat16, ml_dtypes.float8_e4m3
    args = [np.zeros((NTP, V2.PR * V2.D), dtype=bf), np.zeros((nblk, 32, 1, V2.D), dtype=f8),
            np.zeros((nblk, 32, 1, V2.D), dtype=f8), np.zeros((2 * NIT, 128 * 8), dtype=np.int32),
            np.zeros((2 * NIT, 16), dtype=np.int32), np.zeros((2 * KF, V2.TR * 1024), dtype=bf),
            np.full((1, 1), 8, dtype=np.int32)]
    k = nki.jit(getattr(STQ, entry))._to_subclass(StandaloneKernel, target="trn2", _enable_simulation=False,
                                                  _executor=lambda *a, **kw: None, artifacts_dir=str(tmp_path))
    k[2](*args)
    mlir = (tmp_path / "module.mlir").read_text()
    assert mlir.count("oob_is_err=false") == 0 and mlir.count("oob_is_err=true") > 0
    assert mlir.count("func.func") == 2 and mlir.count("scf.for") == 2, (mlir.count("func.func"), mlir.count("scf.for"))
    stats = []
    for nc in ("nc00", "nc01"):
        st = (tmp_path / f"{nc}/sg00/instruction_stats.txt").read_text()
        stats.append({k_: int(v) for k_, v in re.findall(r"│ (\S+)\s*│ (\d+)", st)})
    assert stats[0] == stats[1], stats
    print(f"STATS {entry}@{nblk} {stats[0]}")
