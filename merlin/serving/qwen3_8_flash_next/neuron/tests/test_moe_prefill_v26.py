"""Plan 134 (CPU): the served V2.6 prefill MoE experts arm `v26_p2_m4` against its control `v25_ovl_pre_r1`.

1. Host schedule: the p2x pair / tail trips visit exactly the control's phase-2 tiles, and every trip count comes
   from the shared cnt row (identical on both programs, B08).
2. NKI simulator: v26_p2_m4 writes buf[0 : T + 256] bitwise equal to `v25_ovl_pre_r1` (custom routing with odd and
   even phase-2 tile counts, kg up to 10, zero-local and single-local tokens; hot; skew; uniform), on the tables of
   its device K2; the garbage-HBM harness catches a missing write.
3. neuronx-cc at the served shape (T=16384, E_L=32, EP16), in a fresh temp dir: no DMA lowered with oob skip.
4. Static audit of the kernel source (B01/B07/B08).
5. The served config: engine/config.moe_v24_opts serves v26_p2_m4 on its K2's M4 tables (chunk-tail at EP16); the
   engine-start check (bitwise against v25_ovl_pre_r1 at the served shape) fails on any difference; the served
   chunk-tail layout bitwise in the simulator.
"""

from __future__ import annotations

import ast
import functools
import os
import re
from pathlib import Path

import numpy as np
import pytest
import torch

from merlin.serving.qwen3_8_flash_next.neuron.ops import fp8_dynamic as FD
from merlin.serving.qwen3_8_flash_next.neuron.ops import moe as M
from merlin.serving.qwen3_8_flash_next.neuron.ops import moe_esplit as E
from merlin.serving.qwen3_8_flash_next.neuron.ops import moe_prefill_v2 as V2

NPROG = 2
PMAX = 128
CNT_FIXED = 14
OPS_DIR = Path(__file__).resolve().parents[1] / "ops"


def _has_nki() -> bool:
    try:
        import nki  # noqa: F401
        return True
    except ImportError:
        return False


def _edge_rows(T: int, H: int, seed: int = 7) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(T, H, generator=g)
    x[1] = 0.0
    x[2] *= 1e-30
    x[3] *= 3e4
    x[4, 7] = 900.0
    x[5] = torch.where(torch.rand(H, generator=g) < 0.5, 1e-3, -2.0)
    return x.bfloat16()


def class_routing(T: int, EL: int, es: int, sizes: dict, seed: int = 5):
    """Top-10 routing with exactly `sizes[n]` tokens holding n local experts (the rest hold none)."""
    g = torch.Generator().manual_seed(seed)
    tw = torch.softmax(torch.randn(T, M.TOP_K, generator=g), dim=-1).float()
    oth = torch.tensor([e for e in range(M.N_EXPERTS) if not es <= e < es + EL])
    perm = torch.randperm(T, generator=g)
    nloc = torch.zeros(T, dtype=torch.int64)
    pos = 0
    for n, c in sizes.items():
        nloc[perm[pos:pos + c]] = n
        pos += c
    assert pos <= T
    tid = torch.empty(T, M.TOP_K, dtype=torch.int64)
    for t in range(T):
        n = int(nloc[t])
        near = es + torch.randperm(EL, generator=g)[:n]  # drawn before `far`, as one expression drew them
        far = oth[torch.randperm(len(oth), generator=g)[:M.TOP_K - n]]
        ids = torch.cat([near, far])
        tid[t] = ids[torch.randperm(M.TOP_K, generator=g)]
    return tw, tid


def hot4_routing(T: int, EL: int, es: int, seed: int = 9):
    """Local experts 3 and 7 on every token, 1 and 5 on every other token (M4 quads: 16 + 16 + 8 + 8 blocks at
    T = 2048), the other ids non-local."""
    g = torch.Generator().manual_seed(seed)
    tw = torch.softmax(torch.randn(T, M.TOP_K, generator=g), dim=-1).float()
    oth = torch.tensor([e for e in range(M.N_EXPERTS) if not es <= e < es + EL])
    tid = torch.empty(T, M.TOP_K, dtype=torch.int64)
    for t in range(T):
        loc = torch.tensor([3, 7] + ([1, 5] if t % 2 == 0 else [])) + es
        ids = torch.cat([loc, oth[torch.randperm(len(oth), generator=g)[:M.TOP_K - len(loc)]]])
        tid[t] = ids[torch.randperm(M.TOP_K, generator=g)]
    return tw, tid


# T=2048, E_L=16 (K=10, groups 2/3/5/10): 300 zero-local, 200 single, phase-2 classes of 700 (3 tiles: pair + tail),
# 300 (2 tiles), 300 (2 tiles) and 248 tokens with 6..10 local experts (incl. kg = 10).
CLASSES_2048 = {0: 300, 1: 200, 2: 700, 3: 300, 4: 150, 5: 150, 6: 50, 7: 50, 8: 50, 9: 48, 10: 50}
# Many zero-local tokens (5 zero tiles per program) and one pair trip (the garbage-HBM negative control's case:
# 1200 zero-local rows).
CLASSES_2048B = {0: 1200, 1: 100, 2: 600, 10: 148}

CASES = {
    "classes2048": (2048, 16, "classes"),
    "classes2048b": (2048, 16, "classes_b"),
    "hot4_2048": (2048, 16, "hot4"),
    "hot1024": (1024, 16, "hot"),
    "skew1024": (1024, 8, "skew"),
    "uniform512": (512, 8, "uniform"),
}


@functools.lru_cache(maxsize=None)
def _case(case: str):
    from merlin.serving.qwen3_8_flash_next.neuron.tests.test_moe_active_fp8 import _fp8_experts

    T, EL, kind = CASES[case]
    es = 16 if EL == 16 else 8
    if kind == "classes":
        tw, tid = class_routing(T, EL, es, CLASSES_2048, seed=T + 5)
    elif kind == "classes_b":
        tw, tid = class_routing(T, EL, es, CLASSES_2048B, seed=T + 6)
    elif kind == "hot4":
        tw, tid = hot4_routing(T, EL, es, seed=T + 9)
    else:
        tw, tid = E.self_test_routing(T, EL, es, kind, seed=T + 191)
    w = _fp8_experts(EL, M.HIDDEN, M.INTER, seed=T + 191)
    pc = FD.pc_weights(w)
    x = _edge_rows(T, M.HIDDEN, seed=T + 191)
    pkt = V2.pack_x8_routes_ref(x, tw, tid)
    tw_eff = V2.unpack_x8_routes_ref(pkt, M.HIDDEN)[3]
    aff = E.local_affinities(tw_eff, tid, es, EL)
    nmb = V2.v2_tables(aff, world=16)[1]["stage_nmb"]
    forms = V2.v2_pc_forms(pc, wlay="r1")
    return dict(T=T, EL=EL, es=es, pkt=pkt, aff=aff, nmb=nmb, forms=forms)


def arm_tables(aff, nmb: int, variant: str, world: int = 16, flat_out: bool = True):
    from merlin.serving.qwen3_8_flash_next.neuron.ops import moe_prefill_v26_nki as KV26

    return V2.v2_tables(aff, nmb_=nmb, world=world, flat_out=flat_out,
                        skip_zt=KV26.V26_ZMODE[variant] != "zt_ovl", m4=KV26.V26_M4[variant])


# ==================================================================================================== 1. host schedule
def p2x_schedule(tabs: dict) -> dict:
    """Emulate the p2x trip structure from the shared cnt row: per group, (count >> 1) pair trips over rows
    (2m, 2m + 1) prefetched with clamped starts, then (count & 1) tail trips on the last prefetched A row."""
    cnt = tabs["cnt"][0].tolist()
    mt = tabs["mt"]
    nmt = mt.shape[0] // NPROG
    K = len(cnt) - CNT_FIXED
    kgs = tuple(g for g in (2, 3, 5) if g < K) + (K,)
    ng = len(kgs)
    nmtg = nmt // ng
    rows = {g: [] for g in range(ng)}
    for g in range(ng):
        c = cnt[CNT_FIXED + g]
        h, o = c >> 1, c & 1
        mpos = 0
        nxt = (mpos, mpos + 1)
        mpos = min(mpos + 2, nmtg - 2)
        for _ in range(h):
            cur = nxt
            nxt = (mpos, mpos + 1)
            mpos = min(mpos + 2, nmtg - 2)
            rows[g] += list(cur)
            assert max(cur) <= nmtg - 1
        for _ in range(o):
            rows[g].append(nxt[0])
    return dict(rows=rows, ng=ng, nmtg=nmtg)


@pytest.mark.parametrize("case", list(CASES))
def test_p2x_schedule_covers_control_tiles(case):
    c = _case(case)
    for flat_out in (True, False):
        tabs, _ = arm_tables(c["aff"], c["nmb"], "v26_p2_m4", flat_out=flat_out)
        sch = p2x_schedule(tabs)
        cnt = tabs["cnt"][0].tolist()
        for g in range(sch["ng"]):
            # exactly the control's rows 0 .. count - 1, each once (the control visits them in order)
            assert sch["rows"][g] == list(range(cnt[CNT_FIXED + g])), (flat_out, g, sch["rows"][g])
        # B08: every trip count of the arm is a function of the one shared cnt row
        assert tabs["cnt"].shape[0] == 1


def test_cases_cover_every_v26_p2_m4_path():
    hit = dict(pairs=0, tails=0, m4=0, kg10=0)
    for case in CASES:
        c = _case(case)
        tabs, _ = arm_tables(c["aff"], c["nmb"], "v26_p2_m4")
        cnt = tabs["cnt"][0].tolist()
        p2 = cnt[CNT_FIXED:]
        hit["pairs"] += sum(x >> 1 for x in p2)
        hit["tails"] += sum(x & 1 for x in p2)
        hit["m4"] += cnt[8]
        hit["kg10"] += int(len(p2) == 10 and p2[3] > 0)
    assert all(v > 0 for v in hit.values()), hit


# ==================================================================================================== 2. simulator
_GARBAGE = {"on": False, "active": False, "seen": {}}


def _install_garbage_hbm():
    """The LNC2 simulator zero-fills kernel-allocated shared_hbm tensors; inside `_sim` (experts kernels only) fill
    them with NaN (ints: 4) instead, so a row that no stage writes, or a stage row read before it is written, shows
    up in the compare. Both programs get the same handle for one allocation: only its first request in a simulation
    run fills it (`seen` is per run)."""
    if _GARBAGE["on"]:
        return
    import threading

    from nki._backends.simulator import lnc as L

    orig = L.LncContext.allocate_shared_storage
    lock = threading.Lock()

    def patched(self, shape, dtype, name="", address=None):
        with lock:
            h = orig(self, shape, dtype, name, address)
            if _GARBAGE["active"] and id(h) not in _GARBAGE["seen"]:
                _GARBAGE["seen"][id(h)] = h
                if np.issubdtype(h.data.dtype, np.integer):
                    h.data[...] = 4
                else:
                    h.data[...] = np.nan
            return h

    L.LncContext.allocate_shared_storage = patched
    _GARBAGE["on"] = True


def _sim(fn, args):
    os.environ.setdefault("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")
    nki = pytest.importorskip("nki")
    from merlin.serving.qwen3_8_flash_next.neuron.tests import test_moe_esplit as TE

    _install_garbage_hbm()
    _GARBAGE["seen"].clear()
    _GARBAGE["active"] = True
    try:
        _, a = TE._np_args(args)
        out = np.asarray(nki.simulate(nki.jit(fn))[NPROG](*a))
    finally:
        _GARBAGE["active"] = False
        _GARBAGE["seen"].clear()
    return out


@pytest.mark.skipif(not _has_nki(), reason="nki not installed on CPU-only host")
def test_garbage_hbm_catches_a_missing_zero_write():
    """Negative control of the garbage-HBM harness `_sim` (the served arm's bitwise checks lean on it): the
    zero-in-phase-2 arm v26_res_zt with its zero slots pointed at the junk rows leaves the zero-local rows NaN."""
    from merlin.serving.qwen3_8_flash_next.neuron.ops import moe_prefill_v26_nki as KV26

    c = _case("classes2048b")
    T = c["T"]
    tabs, _ = arm_tables(c["aff"], c["nmb"], "v26_res_zt")
    tabs = dict(tabs)
    zt = tabs["zt"].clone()
    nzr = zt.shape[0] // NPROG
    for p in range(NPROG):
        zt[p * nzr:(p + 1) * nzr] = (T + p * PMAX + torch.arange(PMAX)).view(1, PMAX)
    tabs["zt"] = zt
    got = _sim(KV26.V26_VARIANTS["v26_res_zt"], (c["pkt"], *c["forms"], *V2.table_args(tabs)))
    zero_rows = torch.nonzero((c["aff"] != 0).sum(1) == 0).flatten().numpy()
    assert len(zero_rows) == 1200 and bool(np.isnan(got[zero_rows].astype(np.float32)).any(1).all())


@pytest.mark.skipif(not _has_nki(), reason="nki not installed on CPU-only host")
def test_arm_tables_from_device_k2():
    """Table equality: the served arm reads the tables of its device K2, k2_v24_m4_pre (flat) / k2_v24_m4_pre_ct
    (chunk tail, served at EP16), bitwise equal to `arm_tables`."""
    from merlin.serving.qwen3_8_flash_next.neuron.ops import moe_prep as P
    from merlin.serving.qwen3_8_flash_next.neuron.ops import moe_prep_v2_nki as KPV2
    from merlin.serving.qwen3_8_flash_next.neuron.tests import test_moe_prefill_v2 as TV2

    T, EL, es, world = 512, 16, 16, 16
    x = _edge_rows(T, M.HIDDEN, seed=303)
    tw, tid = E.self_test_routing(T, EL, es, "hot", seed=303)
    live = (torch.arange(T) < 420).float().view(T, 1)
    src = V2.pack_x8_routes_ref(x, tw, tid)
    aff = E.local_affinities(V2.unpack_x8_routes_ref(src, M.HIDDEN)[3] * live, tid, es, EL)
    nmb_ = V2.nmb(T, EL)
    args = (src, live, torch.tensor([[es]], dtype=torch.int32), torch.zeros(1, nmb_, dtype=torch.int32),
            torch.zeros(world, EL, dtype=torch.int32))
    names = V2.TABLE_NAMES[:8]

    def run(kern):
        outs = TV2._sim_v2_raw(kern, args)
        return {n: torch.from_numpy(np.asarray(outs[i], dtype=np.int32).copy()) for i, n in enumerate(names)}

    for kname, flat_out in (("k2_v24_m4_pre", True), ("k2_v24_m4_pre_ct", False)):
        got = run(KPV2.PREP_VARIANTS[kname])
        want, _ = arm_tables(aff, nmb_, "v26_p2_m4", world=world, flat_out=flat_out)
        diff = P.tables_equal(got, want, names=names)
        assert all(v is None for v in diff.values()), (kname, diff)


@functools.lru_cache(maxsize=None)
def _control_buf(case: str):
    from merlin.serving.qwen3_8_flash_next.neuron.ops import moe_prefill_v24_nki as KV24

    c = _case(case)
    tabs, _ = V2.v2_tables(c["aff"], nmb_=c["nmb"], world=16, flat_out=True, skip_zt=True)
    raw = _sim(KV24.V24_VARIANTS["v25_ovl_pre_r1"], (c["pkt"], *c["forms"], *V2.table_args(tabs)))
    return raw[:c["T"] + NPROG * PMAX].copy()


@pytest.mark.skipif(not _has_nki(), reason="nki not installed on CPU-only host")
@pytest.mark.parametrize("case", list(CASES))
@pytest.mark.parametrize("variant", list(V2.V26_SERVED))
def test_v26_simulator_bitwise_vs_served(variant, case):
    from merlin.serving.qwen3_8_flash_next.neuron.ops import moe_prefill_v26_nki as KV26

    c = _case(case)
    T = c["T"]
    ref = _control_buf(case)
    tabs, _ = arm_tables(c["aff"], c["nmb"], variant)
    got = _sim(KV26.V26_VARIANTS[variant], (c["pkt"], *c["forms"], *V2.table_args(tabs)))[:T + NPROG * PMAX]
    # output rows [0, T): bitwise
    a, b = ref[:T].view(np.uint16), got[:T].view(np.uint16)
    bad = np.argwhere(a != b)
    assert bad.size == 0, f"{variant} {case}: {len(bad)} bf16 words differ, first rows {sorted(set(bad[:20, 0]))}"
    f = ref[:T].astype(np.float32)
    assert np.isfinite(f).all() and float(np.abs(f).max()) > 0.0
    # junk rows T .. T + 255: scratch that never reaches the output (RS(buf[:T]); chunk tails dropped by [:S]). Both
    # hold zeros by value; the sign of a zero is not compared: phase-1 pad rows write 0 * y (-0.0 when y < 0) there.
    jr, jg = ref[T:].astype(np.float32), got[T:].astype(np.float32)
    assert bool((jr == 0.0).all()) and bool((jg == 0.0).all()), (variant, case, "junk rows not zero")


# ==================================================================================================== 3. lowering
@pytest.mark.skipif(not _has_nki(), reason="nki not installed on CPU-only host")
@pytest.mark.parametrize("variant", list(V2.V26_SERVED))
def test_v26_lowering_served_shape_no_oob_skip(variant, tmp_path, monkeypatch):
    import ml_dtypes

    from merlin.serving.qwen3_8_flash_next.neuron.ops import moe_prefill_v26_nki as KV26
    from merlin.serving.qwen3_8_flash_next.neuron.tests import test_moe_esplit as TE

    T, EL, world = 16384, 32, 16
    H, I = M.HIDDEN, M.INTER
    pkt = np.zeros((T, V2.pkt_cols(H)), ml_dtypes.bfloat16)
    wg = np.zeros((EL, H * 2 * I), np.uint8).view(ml_dtypes.float8_e4m3)
    wd = np.zeros((EL, I * H), np.uint8).view(ml_dtypes.float8_e4m3)
    cg = np.ones((EL, 2 * I // PMAX), np.float32)
    cd = np.ones((EL, H // PMAX), np.float32)
    tw, tid = E.self_test_routing(T, EL, 0, "uniform", seed=1)
    tabs, _ = arm_tables(E.local_affinities(tw, tid, 0, EL), V2.nmb(T, EL), variant, world=world)
    tab_np = [v.numpy() for v in V2.table_args(tabs)]
    counts, mlir = TE._lower(KV26.V26_VARIANTS[variant], [pkt, wg, cg, wd, cd] + tab_np, tmp_path, monkeypatch)
    assert mlir.count("oob_is_err=true") > 0 and mlir.count("oob_is_err=false") == 0
    print(f"LOWER {variant}: {sorted(counts.items())[:40]}")


@pytest.mark.skipif(not _has_nki(), reason="nki not installed on CPU-only host")
@pytest.mark.parametrize("kname", ["k2_v24_m4_pre_ct", "k2_v24_m4_pre_ct_d"])
def test_k2_lowering_served_shape_no_oob_skip(kname, tmp_path, monkeypatch):
    """The served arm's K2 (k2_v24_m4_pre_ct and its delayed twin, the skew self-test's) at T=16384, E_L=32,
    EP16."""
    import ml_dtypes

    from merlin.serving.qwen3_8_flash_next.neuron.ops import moe_prep_v2_nki as KPV2
    from merlin.serving.qwen3_8_flash_next.neuron.tests import test_moe_esplit as TE

    T, EL, world = 16384, 32, 16
    kern = KPV2.PREP_VARIANTS[kname]
    args = [np.zeros((T, V2.pkt_cols(M.HIDDEN)), ml_dtypes.bfloat16), np.ones((T, 1), np.float32),
            np.array([[0]], np.int32), np.zeros((1, V2.nmb(T, EL)), np.int32), np.zeros((world, EL), np.int32)]
    counts, mlir = TE._lower(kern, args, tmp_path, monkeypatch)
    assert mlir.count("oob_is_err=true") > 0 and mlir.count("oob_is_err=false") == 0
    print(f"LOWER {kname}: {sorted(counts.items())[:40]}")


# ==================================================================================================== 4. static audit
def test_v26_static_audit():
    src = (OPS_DIR / "moe_prefill_v26_nki.py").read_text()
    tree = ast.parse(src)
    attrs = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
    assert "skip" not in attrs and "oob_mode" not in attrs
    assert "nc_n_gather" not in attrs and "nc_n_gather" not in names
    assert "SRC_TAG" in names and "__qualname__" in attrs
    assert not re.search(r"\bif\s+p\s*==", src)
    from merlin.serving.qwen3_8_flash_next.neuron.ops import moe_prefill_v24_nki as KV24
    from merlin.serving.qwen3_8_flash_next.neuron.ops import moe_prefill_v26_nki as KV26

    q26 = {f.__qualname__ for f in KV26.V26_VARIANTS.values()}
    q24 = {f.__qualname__ for f in KV24.V24_VARIANTS.values()}
    assert len(q26) == len(KV26.V26_VARIANTS) and not (q26 & q24)
    assert all(q.startswith("moe_prefill_v26_") and q.endswith(KV26.SRC_TAG) for q in q26)


# ==================================================================================================== 5. served config


def _prep_keys() -> set:
    tree = ast.parse((OPS_DIR / "moe_prep_v2_nki.py").read_text())
    node = next(n.value for n in tree.body if isinstance(n, ast.Assign)
                and any(isinstance(t, ast.Name) and t.id == "PREP_SPECS" for t in n.targets))
    return {ast.literal_eval(k) for k in node.keys}


def test_v26_served_opts():
    """engine/config.moe_v24_opts: the arm on its K2's M4 tables (test_moe_prefill_v2's SERVED_OPTS: the chunk-tail
    layout at EP16, flat at EP32), every k2 a PREP_SPECS kernel; the served T (4096 rows x 4 DP groups) fits the
    arm's M4 layout."""
    from merlin.serving.qwen3_8_flash_next.neuron.engine import config as CFG
    from merlin.serving.qwen3_8_flash_next.neuron.tests.test_moe_prefill_v2 import SERVED_OPTS

    keys = _prep_keys()
    for world in (16, 32):
        o = CFG.moe_v24_opts(world)
        assert o == SERVED_OPTS[world], world
        assert o["exp"] == "v26_p2_m4" and o["v26"] == "p2_m4" and o["m4"] and o["ovl"] and o["flat_ag"]
        assert o["k2"] in keys and o["k2_d"] in keys and "_m4_" in o["k2"]
    V2.check_layout(16384, 16, 32, m4=True)  # the served T (4096 rows x 4 DP groups) on the arm's M4 layout


def test_v26_registered_for_the_served_path():
    """moe_prefill_v2 carries the served arm (kernel, x / weight / table modes) outside ABLATE: VARIANTS and CORRECT
    (the V2.4 / V2.5 kernels) do not list it."""
    assert V2.V26_SERVED == ("v26_p2_m4",) and V2.V26_CONTROL == "v25_ovl_pre_r1"
    for n in V2.V26_SERVED:
        assert (V2.XMODE[n], V2.WLAY[n], V2.V24_M4[n], V2.V24_ZMODE[n]) == ("fp8", "r1", True, "static_pre")
        assert n not in V2.VARIANTS and n not in V2.CORRECT
        if V2.KV26 is not None:
            sp = V2.KV26.V26_SPECS[n]
            assert (sp["x_mode"], sp["wlay"], sp["m4"], sp["zero_mode"]) == ("fp8", "r1", True, "static_pre")
        if V2._KERNELS:
            assert n in V2._KERNELS and V2.V26_CONTROL in V2._KERNELS


@pytest.mark.parametrize("flat_out", [False, True])
def test_v26_compare_bitwise_rows_and_zero_junk(flat_out):
    """The engine-start compare: served rows word for word (a one-ulp flip or a zero's sign counts), the other rows
    zero by value in both (a -0.0 there passes, a nonzero fails), the control's rows finite."""
    T, world, H = 512, 16, 64
    rows = torch.arange(T) if flat_out else E.out_rows(torch.arange(T), T, world)
    junk = torch.ones(T + NPROG * PMAX, dtype=torch.bool)
    junk[rows] = False
    j0 = int(junk.nonzero()[0, 0])
    y = torch.zeros(T + NPROG * PMAX, H, dtype=torch.bfloat16)
    y[rows] = torch.randn(T, H, generator=torch.Generator().manual_seed(1)).bfloat16()
    y[rows[9]] = 0.0
    assert V2.v26_compare(y, y.clone(), T, world, flat_out) == dict(
        rows=T, bad_words=0, bad_rows=0, junk_nonzero=0, nonfinite=0, live_rows=T - 1)
    z = y.clone()
    z[j0] = -0.0
    assert V2.v26_compare(y, z, T, world, flat_out)["junk_nonzero"] == 0
    b = y.clone()
    b.view(torch.int16)[rows[7], 3] ^= 1
    b[rows[9], 5] = -0.0
    r = V2.v26_compare(y, b, T, world, flat_out)
    assert (r["bad_words"], r["bad_rows"]) == (2, 2)
    j = y.clone()
    j[j0, 5] = 1.0
    assert V2.v26_compare(y, j, T, world, flat_out)["junk_nonzero"] == 1
    n = y.clone()
    n[rows[3], 0] = float("nan")
    assert V2.v26_compare(n, n.clone(), T, world, flat_out)["nonfinite"] == 1


def test_v26_self_test_negative_control(monkeypatch):
    """The engine-start check on CPU with stand-in kernels: equal outputs pass (4 cases, every served row compared,
    the arm and the control each on its own K2); one flipped bit in one served row, a nonzero junk row, a kernel
    error, or a failure on another rank (the all-reduce) raises."""
    from merlin.serving.qwen3_8_flash_next.neuron import runtime as rt

    T, world, EL, es, H = 512, 16, 32, 32, M.HIDDEN
    rows = E.out_rows(torch.arange(T), T, world)
    gate = torch.randn(M.N_EXPERTS, H, generator=torch.Generator().manual_seed(2)).bfloat16()
    calls, plant = [], {}

    def tables_v2(pkt, lv, w, world_, variant):
        calls.append(("k2", variant, world_))
        return variant, lv

    def experts_v2(pkt, w, tabs, variant, flat_out=False):
        calls.append(("exp", variant, tabs[0]))
        assert not flat_out and pkt.shape[0] == T
        g = torch.Generator().manual_seed(int(tabs[1].sum()))
        buf = torch.zeros(T + NPROG * PMAX, H, dtype=torch.bfloat16)
        buf[rows] = (torch.randn(T, H, generator=g) * tabs[1].view(T, 1)).bfloat16()
        if variant == plant.get("variant"):
            plant["fn"](buf)
        return buf

    monkeypatch.setattr(rt, "compile", lambda fn, **kw: fn)
    monkeypatch.setattr(V2, "tables_v2", tables_v2)
    monkeypatch.setattr(V2, "experts_v2", experts_v2)

    def run(ar=lambda t: t):
        logs = []
        res = V2.v26_self_test({}, "cpu", world, 0, T, es, EL, H, gate, ar, "v26_p2_m4", False, log=logs.append)
        return res, logs

    res, logs = run()
    assert res["fails"] == 0 and res["ranks_failed_sum"] == 0.0 and "self-test passed" in logs[0]
    assert [c for c, _ in V2.v26_cases(T)] == ["router", "skew", "hot", "padded"]
    for case, n_live in V2.v26_cases(T):
        assert res[case]["rows"] == T and res[case]["bad_words"] == 0 and res[case]["live_rows"] == n_live
    assert calls[:4] == [("k2", "k2_v24_pre_ct", world), ("exp", "v25_ovl_pre_r1", "k2_v24_pre_ct"),
                         ("k2", "k2_v24_m4_pre_ct", world), ("exp", "v26_p2_m4", "k2_v24_m4_pre_ct")]

    def flip(buf):
        buf.view(torch.int16)[rows[100], 17] ^= 1

    def junk(buf):
        buf[T // world, 0] = 1.0  # chunk 0's first junk row

    def boom(buf):
        raise RuntimeError("kernel fault")

    for fn in (flip, junk, boom):
        plant.update(variant="v26_p2_m4", fn=fn)
        with pytest.raises(RuntimeError, match="self-test failed on 4 check"):
            run()
    plant.clear()
    with pytest.raises(RuntimeError, match="self-test failed on 1 check"):
        run(ar=lambda t: t + 1)  # another rank's failure


@functools.lru_cache(maxsize=None)
def _control_buf_ct(case: str):
    from merlin.serving.qwen3_8_flash_next.neuron.ops import moe_prefill_v24_nki as KV24

    c = _case(case)
    tabs, _ = V2.v2_tables(c["aff"], nmb_=c["nmb"], world=16, flat_out=False, skip_zt=True)
    raw = _sim(KV24.V24_VARIANTS["v25_ovl_pre_r1"], (c["pkt"], *c["forms"], *V2.table_args(tabs)))
    return raw[:c["T"] + NPROG * PMAX].copy()


def _bf16(a: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(a).view(np.int16).copy()).view(torch.bfloat16)


@pytest.mark.skipif(not _has_nki(), reason="nki not installed on CPU-only host")
@pytest.mark.parametrize("case", list(CASES))
def test_v26_served_arm_chunk_tail_bitwise(case):
    """The served layout (chunk tails at EP16; the stage 0-1b simulator checks ran flat): v26_p2_m4 on the M4 tables
    against v25_ovl_pre_r1 on the served tables, read by the engine-start check's own compare."""
    from merlin.serving.qwen3_8_flash_next.neuron.ops import moe_prefill_v26_nki as KV26

    c = _case(case)
    T = c["T"]
    tabs, _ = arm_tables(c["aff"], c["nmb"], "v26_p2_m4", flat_out=False)
    got = _sim(KV26.V26_VARIANTS["v26_p2_m4"], (c["pkt"], *c["forms"], *V2.table_args(tabs)))[:T + NPROG * PMAX]
    r = V2.v26_compare(_bf16(_control_buf_ct(case)), _bf16(got), T, 16, flat_out=False)
    assert (r["rows"], r["bad_words"], r["junk_nonzero"], r["nonfinite"]) == (T, 0, 0, 0), (case, r)
    assert r["live_rows"] > 0
