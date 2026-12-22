"""CPU emulation (no device) of the startup self-test's device cases (`glmflash.service.selftest.device_cases`): the
same case builders, references and rel-err rules, with the regions run on CPU instead of compiled for a NeuronCore
(the routed-row MoE kernel and the fused mHC kernels under the NKI CPU simulator, the DSA decode with the pooled-key
cache in torch, bf16 as on device).

    python3 -m pytest -q glmflash/neuron/tests/test_selftest_cpu.py

Checks: every case passes with a margin (rel err well below TOL = 2e-2) on two EP / TP shards, including the critical
EP32 rank of layer 3's router traffic; the MoE cases cover the real router routing, all 9 experts active and a hot
expert (several work items of one expert); the DSA cases select the exact top-512 (> 512 visible pools) and complete
pools, and (round 8) run the production decode path, the sparse NKI attention kernel (under the simulator) after the
compaction, also on the `_edge` rows (fresh slot, first pool, < 512 / exactly 512 / 513 visible pools, the last
position, a padded row); the mHC cases run the fused kernels at 1 / 2 / 8 / 16 rows with attention and FFN weights; and
the checks catch broken device paths: a pooled-key cache that is not written (the completing pool keeps garbage), not
read (zeros), a kernel that drops a work item, a fused mHC that skips the Sinkhorn or the post-mix, a selection that is
not exact, and a sparse decode kernel that drops the open pool's tail, reads the cache before the step's write, drops
a pool tile or gathers from the wrong slot base -> rel err > TOL (or inf) -> FAIL with the test's exit code.
Round 9: the kda_prefill cases (appended after the round 3-8 cases) run the production `kda.kda_prefill` (the NKI kernel
under the simulator) at T 2048 on layer 4 with a non-zero state, full and padded inside a chunk, against today's torch
math in fp32; the checks catch a KDA prefill kernel that drops the state update, lets the padding into the state,
ignores the incoming state, writes a non-finite padded row, or a front that keeps the old conv state -> FAIL with code
39.
Round 10: the kda_vs_torch cases (appended after kda_prefill) run the production NKI block and the torch block
(`kda.kda_prefill(..., impl="torch")`) on the same shard and inputs. On device that torch block is compiled with fp32
gate products; on CPU impl "torch" rounds them to bf16 (the source's semantics), so these tests run the case under the
CPU stand-in for the compiled block (`kda_compiled_torch.gate32`): the case passes far below its limits (score <= 0.35
of state rel 1e-4 / partial rel 1.5e-3), and FAILs with code 42 a kernel that rounds the gate products to bf16 (round
9's kernel, which still passes kda_prefill), a kernel that writes a non-finite padded row and a front whose conv state
differs; without the stand-in (the source's bf16 products) the repaired kernel fails it too.
Round 11: the kda_decode_vs_torch cases (appended after kda_vs_torch) run the production KDA decode region (the NKI
decode kernel under the simulator, reading the rows' slots from fresh test pools, + the pool writes) and the torch
decode region (impl "torch", gathering the slots) at B 8 and 16 on layer 4: against the stand-in (`gate32`) they pass
far below their limits, and a decode kernel that rounds the gate products to bf16, writes a NaN into a row or returns
a different conv state FAILs with code 45 (every earlier test and code unchanged); without the stand-in the production
kernel fails too; each case launches the kernel once and gathers the slots only in the torch region.
Round 13: the shards hold each rank's 9 experts of the placement table; the MoE router cases run the production slot
mapping (`moe.local_affinities_dense` on the rank's table `slot_ids`) inside the case's region and its affinities equal
the plain-Python table mapping bit for bit, while a mapping on the contiguous placement or a permuted slot order FAILs
(inf, the MoE test's code); the mHC cases feed hc_post the fp32 y (the fused kernel loads it in fp32 under the
simulator).
Round 16: the prefill MoE tests moe_prefill_m4096 / moe_prefill_m16384 (appended after dsa_front_vs_torch; round 18
merges rounds 16 and 17: after mhc_norm_vs_torch, codes 63 / 66) run the production slot mapping, the nkilib mapping
kernels and the FP8 prefill kernel under the simulator on the real layer-3 experts at both shapes: every case passes
far below TOL with every unrouted row the shared partial bit for bit, and a kernel that drops a tile, loses the shared
partial or writes a NaN, or a permuted slot mapping, FAILs with the test's code (the M 16384 fault checks run on a fast
CPU stand-in of the kernel with its interface).
"""

from __future__ import annotations

import contextlib
import dataclasses
import os
from pathlib import Path

os.environ.setdefault("NKI_SIMULATOR", "1")
os.environ.setdefault("NEURON_LOGICAL_NC_CONFIG", "2")
os.environ.setdefault("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")

import pytest  # noqa: E402
import torch  # noqa: E402

from merlin.serving.glm5_flash.neuron.ops import dsa, kda, mhc, moe  # noqa: E402
from merlin.serving.glm5_flash.neuron.tests.dsa_compiled_torch import (nan_row_front, pk_before_write_front,  # noqa: E402
                                                      qidx32, reversed_ties_front, wrong_slot_front)
from merlin.serving.glm5_flash.neuron.tests.kda_compiled_torch import (bf16_gate_fused_decode_kernel, bf16_gate_kernel,  # noqa: E402
                                                      gate32)
from merlin.serving.glm5_flash.service import selftest  # noqa: E402
from merlin.serving.glm5_flash.service import settings as S  # noqa: E402

MODEL_DIR = os.environ.get("GLM_MODEL_DIR", "/model")
NEG = -1.0e30


class CpuEngine:
    """The attributes `device_cases` reads from an Engine, with the rank's layer-3 weights on CPU. `mtp_k` 0 (the
    default): the plain engine, whose cases are exactly `case_names` over `ALL_TESTS`; an MTP engine adds its verify
    cases (test_mtp_engine_adds_its_verify_cases). prof: the service profile (default: this process's); its
    expert_scales encode the FFN shard as the Engine does (`moe.shard_ffn` scales=EngineConfig.expert_scales: C128 is
    per-channel)."""

    def __init__(self, rank: int, world: int = 32, tp: int = 8, mtp_k: int = 0, prof=None):
        from merlin.serving.glm5_flash.reference.config import TextConfig
        from merlin.serving.glm5_flash.reference.weights import Checkpoint

        self.cfg = TextConfig.from_model_dir(MODEL_DIR)
        ck = Checkpoint(self.cfg.model_dir)
        self.ecfg = dataclasses.replace(S.engine_config(world=world, tp=tp, prof=prof), mtp_k=mtp_k)
        self.tp, self.tp_rank, self.dev = tp, rank % tp, torch.device("cpu")
        L = selftest.LAYER
        ffn = moe.shard_ffn(ck, L, rank, world, self.cfg, scales=self.ecfg.expert_scales)
        self.w = {L: {"ffn": ffn, "attn": dsa.shard_dsa(ck, L, rank % tp, tp),
                      "hc": mhc.shard_hc(ck, L)},
                  selftest.KDA_LAYER: {"attn": kda.shard_kda(ck, selftest.KDA_LAYER, rank % tp, tp)}}  # round 9


@pytest.fixture(scope="module", params=[0, 16])
def cases(request):
    if not Path(MODEL_DIR, "config.json").exists():
        pytest.skip(f"checkpoint not mounted at {MODEL_DIR}")
    rank = request.param
    eng = CpuEngine(rank)
    logs = []
    cs = selftest.device_cases(eng, rank, 32, logs.append, compile_fn=lambda f: f)
    return rank, eng, cs, logs


def test_cases_pass_with_margin(cases):
    rank, eng, cs_all, logs = cases
    assert [c.name for c in cs_all] == [n for t in selftest.ALL_TESTS for n in selftest.case_names(t)]  # round 9: + kda
    cs = [c for c in cs_all if c.test in selftest.TESTS]  # the round 3-8 cases (test_kda_cases_pass_with_margin: kda)
    assert [c.name for c in cs] == [n for t in selftest.TESTS for n in selftest.case_names(t)]
    assert len(cs) == 18 and [c.name for c in cs][:10] == ["moe_m32_router", "moe_m32_all9", "moe_m32_hot",
                                                           "moe_m64_router", "moe_m64_all9", "moe_m64_hot", "dsa_b8",
                                                           "dsa_b8_edge", "dsa_b16", "dsa_b16_edge"]
    lines = []
    recs = selftest.run(cs, lines.append, exit=False)
    print(rank, [(r["name"], r["rel_err"]) for r in recs], logs)
    assert [r["ok"] for r in recs] == [True] * 18
    for r in recs:  # the device has bf16 rounding the references emulate (MoE) or bound (DSA, mHC): far below TOL
        assert r["rel_err"] <= (2e-3 if r["test"].startswith("moe") else 1e-2), r
    assert [ln.split()[:3] for ln in lines if ln.startswith("SELFTEST")] == \
        [["SELFTEST", "PASS", c.name] for c in cs]
    active = [ln for ln in logs if "local experts active" in ln]
    assert any(" 9 of 9 " in ln for ln in active)  # the all-9 cases (and the router cases at M 64 on rank 16)
    hot = [ln for ln in logs if "moe M=64 hot" in ln]
    assert hot and "64 rows per expert" in hot[0]  # the hot expert spans 4 work items of 16 rows
    _record(rank, recs)



def test_mtp_engine_adds_its_verify_cases():
    """An MTP k = 1 engine (R1: verify rows 16 / 32 per DP group, 128 gathered MoE rows) adds the M 128 MoE cases after
    moe_m64 (under its codes) and the KDA pair cases at its verify buckets, last; every other case is the plain
    engine's, in order."""
    if not Path(MODEL_DIR, "config.json").exists():
        pytest.skip(f"checkpoint not mounted at {MODEL_DIR}")
    eng = CpuEngine(0, mtp_k=1)
    assert eng.ecfg.spec_rows == (16, 32) and eng.ecfg.dp == 4
    cs = selftest.device_cases(eng, 0, 32, lambda _: None, compile_fn=lambda f: f)
    plain = [n for t in selftest.ALL_TESTS for n in selftest.case_names(t)]
    m128 = [f"moe_m128_{r}" for r in selftest.MOE_ROUTINGS]
    assert [c.name for c in cs] == plain[:6] + m128 + plain[6:] + ["kda_pair_b16", "kda_pair_b32"]
    assert {c.test for c in cs if c.name in m128} == {"moe_m64"}
    assert {c.test for c in cs if c.name.startswith("kda_pair")} == set(selftest.PAIR_TESTS)

def test_dsa_inputs_exercise_selection_and_pool_completion():
    B, nv, S_, cmax = 16, 16, 17, 9216
    x, c, slots, start, n_valid = selftest.dsa_case_inputs(B, nv, S_, cmax, cmax, 3016, torch.zeros(4, 128))
    pos = start[n_valid > 0]
    assert bool(((pos + 1) // 4 > dsa.TOPK_POOLS).all())  # every row selects the top 512 of > 512 visible pools
    assert int((pos % 4 == 3).sum()) == 8 and int((pos % 4 != 3).sum()) == 8
    assert slots.tolist() == list(range(1, 17)) and int(pos.max()) < cmax - 4
    x8, c8, slots8, start8, nv8 = selftest.dsa_case_inputs(8, 7, S_, cmax, cmax, 3008, torch.zeros(4, 128))
    assert slots8.tolist()[-1] == 0 and nv8.tolist() == [1] * 7 + [0]


def test_dsa_edge_inputs_cover_the_kernel_edges():
    S_, cmax = 17, 9216
    for B in (8, 16):
        x, c, slots, start, n_valid = selftest.dsa_edge_inputs(B, S_, cmax, cmax, 6000 + B, torch.zeros(4, 128))
        pos = start[n_valid > 0].tolist()
        assert pos[:7] == [(6000 + B) % 3, 3, 1200, 2045, 2047, 2051, cmax - 1] and pos[0] <= 2  # fresh slot: tail only
        assert slots.tolist() == list(range(1, B)) + [0] and n_valid.tolist() == [1] * (B - 1) + [0]  # + a padded row
        nvis = [(p + 1) // 4 for p in pos]
        assert min(nvis) == 0 and any(0 < n < 512 for n in nvis) and 512 in nvis and any(n > 512 for n in nvis)
        assert sum(p % 4 == 3 for p in pos) >= 4 and len({p % 4 for p in pos}) == 4 and max(pos) == cmax - 1


def _dsa_case(cs, name):
    return next(c for c in cs if c.name == name)


def _dsa_test(cs, test):
    return [c for c in cs if c.test == test]


@pytest.mark.parametrize("fault", ["tail_dropped", "tile_dropped", "wrong_slot_base", "pre_write_lat"])
@pytest.mark.parametrize("test", ["dsa_b8", "dsa_b16"])
def test_broken_sparse_decode_kernel_is_caught(cases, monkeypatch, fault, test):
    """A sparse decode kernel that ignores the open pool's tail, drops one 128-pool tile of every row, gathers from the
    next slot's rows, or reads the latent cache before the step's own write -> the DSA test (normal + edge case) FAILs
    with its code (the tail and the pre-write faults only show on the edge rows: fresh slot, first pool)."""
    _, eng, cs, _ = cases
    real = dsa._DECODE_ATTN[dsa.DECODE_PROGS]
    P4 = eng.ecfg.cmax // dsa.KPOOL

    def broken(q_lat, rows, idxT, orow, bias):
        b = bias.clone().view(128, -1, dsa.DECODE_TILES + 1)
        if fault == "tail_dropped":
            b[:, :, dsa.DECODE_TILES] = NEG
        elif fault == "tile_dropped":
            b[:, :, 1] = NEG
        elif fault == "wrong_slot_base":
            n = rows.shape[0]
            idxT, orow = (idxT + P4) % n, (orow + P4) % n
        return real(q_lat, rows, idxT.contiguous(), orow.contiguous(), b.reshape(128, -1))

    if fault == "pre_write_lat":  # the step's latent row never lands in the cache the kernel reads
        real_write = dsa.cache_write
        monkeypatch.setattr(dsa, "cache_write", lambda cache, slots, start, n_valid, vals: cache
                            if cache.dtype == torch.bfloat16 and cache.shape[-1] == dsa.KV_LORA
                            else real_write(cache, slots, start, n_valid, vals))
    prev = dsa.use_decode_kernel(None if fault == "pre_write_lat" else broken)
    try:
        with pytest.raises(selftest.SelfTestExit) as ex:
            selftest.run(_dsa_test(cs, test), lambda *a: None, exit=False)
    finally:
        dsa.use_decode_kernel(prev)
    assert ex.value.code == selftest.exit_code(test, "fail")


def test_dsa_cases_run_the_production_decode_kernel(cases, monkeypatch):
    """The self-test's DSA region is the production decode path: per case one NKI front call (round 14: scores, exact
    top-512 and compaction in the kernel; no torch compaction) and one attention kernel call on the LNC2 grid, and no
    dense lat[slots][:, :C] read on the device side."""
    _, _, cs, _ = cases
    calls = []

    class Count:
        def __init__(self, real, name):
            self.real, self.name = real, name

        def __getitem__(self, grid):
            def run(*a, **kw):
                calls.append((self.name, grid))
                return self.real[grid](*a, **kw)
            return run

    monkeypatch.setattr(dsa, "_DECODE_ATTN", Count(dsa._DECODE_ATTN, "attn"))
    monkeypatch.setattr(dsa, "_NONZERO", Count(dsa._NONZERO, "compact"))
    monkeypatch.setattr(dsa, "_FRONT", Count(dsa._FRONT, "front"))
    monkeypatch.setattr(dsa, "_FRONT_B16", Count(dsa._FRONT_B16, "front"))  # plan 6: the bf16 cache's entry
    recs = selftest.run(_dsa_test(cs, "dsa_b8") + _dsa_test(cs, "dsa_b16"), lambda *a: None, exit=False)
    assert [r["ok"] for r in recs] == [True] * 4
    assert calls == [("front", 2), ("attn", 2)] * 4, calls


def test_broken_pk_write_is_caught(cases, monkeypatch):
    """Decode that never writes its own pool reads the garbage the completing rows' pools hold -> FAIL."""
    _, _, cs, _ = cases
    monkeypatch.setattr(dsa, "pk_write", lambda pk, ws, j, vals: pk)
    with pytest.raises(selftest.SelfTestExit) as ex:
        selftest.run([_dsa_case(cs, "dsa_b16")], lambda *a: None, exit=False)
    assert ex.value.code == selftest.exit_code("dsa_b16", "fail")


def test_broken_pk_read_is_caught(cases):
    """A decode front that reads zeros instead of the pooled-key cache (round 14: the NKI front's pk read; the
    reference reads ik / ig) -> FAIL."""
    _, _, cs, _ = cases
    real = dsa._FRONT[dsa.DECODE_PROGS]
    prev = dsa.use_front_kernel(lambda q, w, pk_rows, *a, **kw: real(q, w, pk_rows * 0, *a, **kw))
    try:
        with pytest.raises(selftest.SelfTestExit) as ex:
            selftest.run([_dsa_case(cs, "dsa_b8")], lambda *a: None, exit=False)
    finally:
        dsa.use_front_kernel(prev)
    assert ex.value.code == selftest.exit_code("dsa_b8", "fail")


def test_dropped_expert_is_caught(cases):
    """A kernel that skips the last work item (its assignments lost) -> FAIL with the MoE test's code."""
    _, _, cs, _ = cases

    def drop_last(x, w_gu, w_gu_sc, w_dn, w_dn_sc, G, GT, affR, item_e, n_items, e_first):  # the refined kernel
        return moe._FP8_ACTIVE[2](x, w_gu, w_gu_sc, w_dn, w_dn_sc, G, GT, affR, item_e, (n_items - 1).clamp_min(0),
                                  e_first)

    prev = moe.use_fp8_active_kernel(drop_last)
    try:
        with pytest.raises(selftest.SelfTestExit) as ex:
            selftest.run([c for c in cs if c.name == "moe_m64_all9"], lambda *a: None, exit=False)
    finally:
        moe.use_fp8_active_kernel(prev)
    assert ex.value.code == selftest.exit_code("moe_m64", "fail")


def test_moe_router_cases_run_the_production_mapping(cases, monkeypatch):
    """Round 13: each router case maps the CPU router's ids to the rank's 9 table slots with the production
    `moe.local_affinities_dense(wts, ids, slot_ids)` inside the region (the rank's table `slot_ids`, in table order) and
    passes only because that mapping equals the plain-Python table mapping bit for bit."""
    from merlin.serving.glm5_flash.neuron.ops import moe_placement as PL

    rank, eng, cs, logs = cases
    assert eng.w[selftest.LAYER]["ffn"]["slot_ids"].tolist() == [float(e) for e in PL.experts(selftest.LAYER, rank)]
    assert "e0" not in eng.w[selftest.LAYER]["ffn"]
    calls = []
    real = moe.local_affinities_dense
    monkeypatch.setattr(moe, "local_affinities_dense",
                        lambda wts, ids, sid: calls.append((tuple(ids.shape), sid.tolist())) or real(wts, ids, sid))
    lines = []
    recs = selftest.run([c for c in cs if c.name.endswith("_router") and c.test in ("moe_m32", "moe_m64")],
                        lambda *a: None, exit=False)  # (round 16's moe_prefill_*_router: test_moe_prefill_*)
    assert [(r["name"], r["ok"]) for r in recs] == [("moe_m32_router", True), ("moe_m64_router", True)]
    table = [float(e) for e in PL.experts(selftest.LAYER, rank)]
    assert calls == [((32, 8), table), ((64, 8), table)]
    assert sum("device mapping equals the table: True" in ln for ln in logs) >= 2


def test_moe_decode_cases_pass_on_a_shard_without_decode_copies():
    """The latency layout's prefill halves load no decode copy slots (`EngineConfig.dp_decode`): the MoE decode cases
    build their CPU reference in the device shard's form (`moe.owner_on`) and pass on the 9-slot shard, without the
    owner stage."""
    if not Path(MODEL_DIR, "config.json").exists():
        pytest.skip(f"checkpoint not mounted at {MODEL_DIR}")
    from merlin.serving.glm5_flash.reference.weights import Checkpoint

    rank = 16
    eng = CpuEngine(rank)
    eng.w[selftest.LAYER]["ffn"] = moe.shard_ffn(Checkpoint(eng.cfg.model_dir), selftest.LAYER, rank, 32, eng.cfg,
                                                 decode_copies=False)
    assert not moe.owner_on(eng.w[selftest.LAYER]["ffn"])
    logs = []
    cs = [c for c in selftest.device_cases(eng, rank, 32, logs.append, compile_fn=lambda f: f)
          if c.name.startswith(("moe_m32_", "moe_m64_"))]
    recs = selftest.run(cs, lambda *a: None, exit=False)
    assert [(r["name"], r["ok"]) for r in recs] == [(f"moe_m{M}_{r}", True) for M in (32, 64)
                                                    for r in selftest.MOE_ROUTINGS], recs
    assert not any("owner stage" in ln for ln in logs)
    assert sum("device mapping equals the table: True" in ln for ln in logs) == 2


@pytest.mark.parametrize("broken", ["contiguous", "slot_order"])
def test_wrong_slot_mapping_is_caught(cases, monkeypatch, broken):
    """A device mapping on the contiguous placement (slot s = expert 9r + s, round 11's) or on a permuted slot order
    differs from the table's -> the router case scores inf -> FAIL with the MoE test's code."""
    rank, _, cs, _ = cases
    real = moe.local_affinities_dense

    def wrong(wts, ids, sid):
        sid = torch.arange(9, dtype=torch.float32) + 9 * rank if broken == "contiguous" else sid.flip(0)
        return real(wts, ids, sid)

    monkeypatch.setattr(moe, "local_affinities_dense", wrong)
    lines = []
    with pytest.raises(selftest.SelfTestExit) as ex:
        selftest.run([c for c in cs if c.name == "moe_m64_router"], lines.append, exit=False)
    assert ex.value.code == selftest.exit_code("moe_m64", "fail")
    assert any(ln.startswith("SELFTEST FAIL moe_m64_router inf") for ln in lines), lines


def test_reference_in_another_encoding_is_a_setup_error():
    """glm-8k1k-c128 j6: an engine whose layer-3 shard held per-channel experts was checked against a block-scaled CPU
    reference, and every rank failed moe_m32_router at 4.2-4.8e-2 (the re-encoding's own distance, not a kernel
    error). `device_cases` now refuses a reference shard whose encoding differs from the device shard's (`moe.is_pc`;
    run_engine: setup error, exit 38): here the device shard is re-encoded per channel (`moe.to_pc`) and the reference
    is the checkpoint's block-scaled shard."""
    if not Path(MODEL_DIR, "config.json").exists():
        pytest.skip(f"checkpoint not mounted at {MODEL_DIR}")
    eng = CpuEngine(6)
    L = selftest.LAYER
    assert not moe.is_pc(eng.w[L]["ffn"])
    selftest.device_cases(eng, 6, 32, lambda *a: None, compile_fn=lambda f: f)  # same encoding: builds its cases
    eng.w[L]["ffn"] = moe.to_pc(eng.w[L]["ffn"])
    with pytest.raises(ValueError, match="reference shard per-channel False .* shard per-channel True"):
        selftest.device_cases(eng, 6, 32, lambda *a: None, compile_fn=lambda f: f)


# glm-8k1k-c128 j6 (PR #115, C128 on per-channel experts): every rank failed moe_m32_router at 4.2-4.8e-2 because the
# self-test's CPU reference shard kept the block scales while the engine served the re-encoded bytes. Rank 6 of
# replica 0 (its log: "SELFTEST FAIL moe_m32_router 4.360e-02") on the C128 profile, as the Engine builds it.
PC_RANK = 6
J6_RANK6_M32_ROUTER = 4.360e-2  # rank_r0_06.log: the 9-slot router case's rel err against the block reference


@pytest.fixture(scope="module")
def pc_cases():
    if not Path(MODEL_DIR, "config.json").exists():
        pytest.skip(f"checkpoint not mounted at {MODEL_DIR}")
    eng = CpuEngine(PC_RANK, mtp_k=S.PROFILES["C128"].mtp_k, prof=S.PROFILES["C128"])  # C128 as served: MTP k = 1
    logs = []
    cs = selftest.device_cases(eng, PC_RANK, 32, logs.append, compile_fn=lambda f: f)
    return eng, cs, logs


def test_pc_block_reference_is_the_j6_failure(pc_cases):
    """The j6 figure is the per-channel re-encoding's own distance from the block-scaled checkpoint numerics, not a
    kernel error: on rank 6's 9 table experts the fp32 per-channel reference (`moe_pc.emul_decode`, what the device
    computes) differs from the block-scaled reference by exactly the rel err j6 logged (4.360e-02 > TOL), so a
    per-channel engine checked against a block reference fails on every rank whatever its kernel does."""
    from merlin.serving.glm5_flash.neuron.ops import moe_placement as PL
    from merlin.serving.glm5_flash.reference.weights import Checkpoint

    eng, _, _ = pc_cases
    L, M = selftest.LAYER, 32
    w_pc = eng.w[L]["ffn"]
    w_blk = moe.shard_ffn(Checkpoint(eng.cfg.model_dir), L, PC_RANK, 32, eng.cfg)  # the reference before the fix
    assert moe.is_pc(w_pc) and not moe.is_pc(w_blk) and eng.ecfg.expert_scales == "channel"
    norm_w = Checkpoint(eng.cfg.model_dir).get(f"layers.{L}.post_attention_layernorm.weight")
    x = selftest._normed_rows(M, moe.HIDDEN, seed=1000 + M, norm_w=norm_w)  # the case's rows (moe_case)
    wts, ids = moe.router(x, w_blk)
    aff = PL.python_affinities(wts, ids, L, PC_RANK)
    err = selftest._rel(selftest.moe_reference(x, w_pc, aff), selftest.moe_reference(x, w_blk, aff))
    assert abs(err - J6_RANK6_M32_ROUTER) < 5e-5 and err > selftest.TOL, err


def test_pc_moe_cases_pass_against_the_served_encoding(pc_cases):
    """The fix: on a per-channel engine the reference shard is per-channel too (`device_cases` builds it with
    EngineConfig.expert_scales), so the decode MoE cases (the 9-slot router path, the route kernel, the fused 12-slot
    owner-stage path, all 9 active, a hot expert) at M 32 and 64 pass far below TOL with the per-channel decode kernel
    (`moe_fp8_rows_tkg_m128_pc`) under the simulator."""
    _, cs, logs = pc_cases
    lines = []
    try:  # before the fix: "SELFTEST FAIL moe_m32_router 4.360e-02", exit 20 (j6's rank_r0_06.log)
        recs = selftest.run([c for c in cs if c.name.startswith(("moe_m32_", "moe_m64_"))], lines.append, exit=False)
    except selftest.SelfTestExit as ex:
        pytest.fail(f"self-test exit {ex.code}: {lines}")
    print([(r["name"], r["rel_err"]) for r in recs])
    assert any("expert scales channel" in ln for ln in logs)
    assert [r["name"] for r in recs] == [f"moe_m{M}_{r}" for M in (32, 64) for r in selftest.MOE_ROUTINGS]
    assert all(r["ok"] and r["rel_err"] <= 2e-3 for r in recs), recs
    fused = [ln for ln in logs if "fused 12-slot routed path vs fp32" in ln]
    assert len(fused) == 2, logs  # the owner-stage path ran at M 32 and 64
    assert all(float(ln.rsplit(" ", 1)[1]) <= 2e-3 for ln in fused), fused


def test_pc_reference_in_another_encoding_is_a_setup_error(pc_cases):
    """A reference shard whose encoding differs from the device shard's (the j6 bug: EngineConfig says block, the
    engine's shard is per-channel, or the reverse) raises in `device_cases` (run_engine: setup error, exit 38) instead
    of scoring the encodings' ~4e-2 distance as a kernel error."""
    import dataclasses

    eng, _, _ = pc_cases
    bad = CpuEngine.__new__(CpuEngine)
    bad.__dict__.update(eng.__dict__, ecfg=dataclasses.replace(eng.ecfg, expert_scales="block"))
    with pytest.raises(ValueError, match="per-channel False .* per-channel True"):
        selftest.device_cases(bad, PC_RANK, 32, lambda *a: None, compile_fn=lambda f: f)


def test_mhc_cases_feed_hc_post_the_fp32_y(cases, monkeypatch):
    """Round 13: the mHC cases run hc_post on the production fp32 block output (the engine's fp32 reduce-scatter sum):
    the fused kernel (simulated) receives an fp32 y in every case and the cases pass."""
    _, _, cs, _ = cases
    seen = []
    real = mhc.hc_post_fused
    monkeypatch.setattr(mhc, "hc_post_fused", lambda y, s, post, comb: seen.append(y.dtype) or real(y, s, post, comb))
    # the round-4 mHC tests (round 17's mhc_norm_vs_torch runs the round-4 hc_post kernel in its reference region too:
    # test_mhc_norm_cases_pass_with_margin)
    recs = selftest.run([c for c in cs if c.test in selftest.MHC_ROWS], lambda *a: None, exit=False)
    assert len(recs) == 8 and all(r["ok"] for r in recs) and seen == [torch.float32] * 8
    _, y = selftest.mhc_case_inputs(2, 5000)
    assert y.dtype == torch.float32 and not torch.equal(y, y.to(torch.bfloat16).float())  # full fp32 values


def test_non_exact_selection_is_caught():
    """dsa_check returns inf when the device's selection is not the exact top-512 rule on its own scores."""
    B, P = 2, 1024
    sc = torch.randn(B, 1, P)
    start = torch.tensor([4000, 4001], dtype=torch.int32)
    sel = dsa.select_pools(sc, start[:, None]).float()
    j = int(torch.nonzero(sel[0, 0])[0])
    sel[0, 0, j] = 0.0  # one selected pool dropped
    err = selftest.dsa_check(None, None, None, start, torch.ones(B, dtype=torch.int32), 4 * P, None, sc, sel, None)
    assert err == float("inf")


@pytest.mark.parametrize("broken", ["no_sinkhorn", "no_post_mix"])
def test_broken_fused_mhc_is_caught(cases, monkeypatch, broken):
    """A fused mHC that returns un-normalized comb (the Sinkhorn skipped) or passes the streams through hc_post (the
    post-mix skipped) -> FAIL with the mHC test's code."""
    _, _, cs, _ = cases
    real_pre = mhc.hc_pre_fused
    if broken == "no_sinkhorn":
        def pre(s, w, **kw):
            col, post, comb = real_pre(s, w, **kw)
            return col, post, comb * 1.5  # rows / columns no longer sum to 1
        monkeypatch.setattr(mhc, "hc_pre_fused", pre)
    else:
        monkeypatch.setattr(mhc, "hc_post_fused", lambda y, s, post, comb: s.clone())
    case = next(c for c in cs if c.name == "mhc_b16_n2_attn")
    with pytest.raises(selftest.SelfTestExit) as ex:
        selftest.run([case], lambda *a: None, exit=False)
    assert ex.value.code == selftest.exit_code("mhc_b16", "fail")


def _kda_cases(cs):
    return [c for c in cs if c.test == "kda_prefill"]


def test_kda_cases_pass_with_margin(cases):
    """Round 9: the two kda_prefill cases (appended after the round 3-8 cases) pass far below TOL: the kernel path
    differs from today's torch math in fp32 by the bf16 roundings both bf16 paths share (~3e-3)."""
    rank, _, cs, _ = cases
    assert [c.name for c in cs][18:20] == ["kda_prefill_t2048", "kda_prefill_pad1500"]
    lines = []
    recs = selftest.run(_kda_cases(cs), lines.append, exit=False)
    assert [r["ok"] for r in recs] == [True, True] and all(r["rel_err"] <= 1e-2 for r in recs), recs
    assert [ln.split()[:3] for ln in lines if ln.startswith("SELFTEST")] == \
        [["SELFTEST", "PASS", "kda_prefill_t2048"], ["SELFTEST", "PASS", "kda_prefill_pad1500"]]
    _record(rank, recs)


@pytest.mark.parametrize("fault", ["no_state_update", "padding_leaks", "state_ignored", "nan_padded_row",
                                   "conv_state_stale"])
def test_broken_kda_prefill_is_caught(cases, monkeypatch, fault):
    """A KDA prefill kernel that returns the incoming state (no update), keeps the padded tokens valid (n_valid ignored:
    the padding enters the state), starts from a zero state, writes a NaN into a padded output row, or a front that
    returns the old conv state -> the kda_prefill test FAILs with its code (39)."""
    _, _, cs, _ = cases
    real = kda._PREFILL_K[kda.PREFILL_PROGS]

    def broken(y, yin, f_b, g_b, aux, ssm):
        if fault == "padding_leaks":
            aux = aux.clone()
            aux[:, -1] = float(y.shape[0])
        if fault == "state_ignored":
            ssm = torch.zeros_like(ssm)
        z, s = real(y, yin, f_b, g_b, aux, ssm)
        if fault == "no_state_update":
            s = ssm.clone()
        if fault == "nan_padded_row":
            z = z.clone()
            z[-1, 0] = float("nan")
        return z, s

    if fault == "conv_state_stale":  # the device path only (the fp32 reference runs impl "torch")
        real_block = kda._prefill_block_nki
        monkeypatch.setattr(kda, "_prefill_block_nki", lambda x, w, conv, ssm, nv, bars, **kw:
                            (lambda o, c, s: (o, conv, s))(*real_block(x, w, conv, ssm, nv, bars, **kw)))
        prev = kda.use_prefill_kernel(None)
    else:
        prev = kda.use_prefill_kernel(broken)
    try:
        with pytest.raises(selftest.SelfTestExit) as ex:
            selftest.run(_kda_cases(cs), lambda *a: None, exit=False)
    finally:
        kda.use_prefill_kernel(prev)
    assert ex.value.code == selftest.exit_code("kda_prefill", "fail") == 39


def test_kda_cases_run_the_production_prefill_kernel(cases, monkeypatch):
    """The self-test's KDA region is the production prefill path: one kernel launch on the LNC2 grid per case (T 2048 is
    one token block at tp 8) and no torch chunk core on the device side (the only `kda_chunked` calls are the CPU fp32
    references', one per case)."""
    _, _, cs, _ = cases
    calls, core = [], []

    class Count:
        def __init__(self, real):
            self.real = real

        def __getitem__(self, grid):
            def run(*a):
                calls.append((grid, tuple(a[0].shape)))
                return self.real[grid](*a)
            return run

    real_chunked = kda.kda_chunked
    monkeypatch.setattr(kda, "_PREFILL_K", Count(kda._PREFILL_K))
    monkeypatch.setattr(kda, "kda_chunked", lambda q, *a, **kw: core.append(q.dtype) or real_chunked(q, *a, **kw))
    recs = selftest.run(_kda_cases(cs), lambda *a: None, exit=False)
    assert [r["ok"] for r in recs] == [True, True]
    assert calls == [(2, (2048, 3 * 1024))] * 2, calls
    assert core == [torch.float32] * 2, core  # the two fp32 references only


def _kda_vs_torch_cases(cs):
    return [c for c in cs if c.test == "kda_vs_torch"]


def test_kda_vs_torch_cases_pass_with_the_compiled_torch_stand_in(cases):
    """Round 10: the two kda_vs_torch cases (after kda_prefill) pass far below their limits against the CPU stand-in for
    the compiled torch block; each logs the state / partial rel errs and the conv check, and its score."""
    rank, _, cs, logs = cases
    assert [c.name for c in cs][20:22] == ["kda_vs_torch_t2048", "kda_vs_torch_pad1500"]
    lines, n0 = [], len(logs)
    with gate32():
        recs = selftest.run(_kda_vs_torch_cases(cs), lines.append, exit=False)
    assert [r["ok"] for r in recs] == [True, True] and all(r["rel_err"] <= 0.35 for r in recs), recs
    assert [ln.split()[:3] for ln in lines if ln.startswith("SELFTEST")] == \
        [["SELFTEST", "PASS", "kda_vs_torch_t2048"], ["SELFTEST", "PASS", "kda_vs_torch_pad1500"]]
    detail = [ln for ln in logs[n0:] if ln.startswith("selftest kda_vs_torch")]
    assert len(detail) == 2 and all("conv equal True, finite True" in ln for ln in detail), detail
    assert "n_valid 2048 (input rows x5)" in detail[0] and "n_valid 1500 (input rows x5)" in detail[1], detail
    print(rank, detail)
    _record(rank, recs)


@pytest.mark.parametrize("fault", ["bf16_gate_products", "nan_padded_row", "conv_state_differs"])
def test_broken_kda_vs_torch_is_caught(cases, monkeypatch, fault):
    """A kernel that rounds the gate products to bf16 (round 9's kernel: state rel > 6x the limit), writes a NaN into a
    padded output row, or a front whose conv state differs from the torch block's -> the kda_vs_torch test FAILs with
    its code (42), against the compiled-torch stand-in."""
    _, _, cs, _ = cases
    real = kda._PREFILL_K[kda.PREFILL_PROGS]
    if fault == "bf16_gate_products":
        prev = kda.use_prefill_kernel(bf16_gate_kernel()[kda.PREFILL_PROGS])
    elif fault == "nan_padded_row":
        def nan_row(*args):
            z, s = real(*args)
            z = z.clone()
            z[-1, 0] = float("nan")
            return z, s
        prev = kda.use_prefill_kernel(nan_row)
    else:  # the NKI block's front only
        real_block = kda._prefill_block_nki
        monkeypatch.setattr(kda, "_prefill_block_nki", lambda x, w, conv, ssm, nv, bars, **kw:
                            (lambda o, c, s: (o, c.clone().index_fill_(1, torch.tensor([0]), 1.0), s))(
                                *real_block(x, w, conv, ssm, nv, bars, **kw)))
        prev = kda.use_prefill_kernel(None)
    try:
        with gate32(), pytest.raises(selftest.SelfTestExit) as ex:
            selftest.run(_kda_vs_torch_cases(cs), lambda *a: None, exit=False)
    finally:
        kda.use_prefill_kernel(prev)
    assert ex.value.code == selftest.exit_code("kda_vs_torch", "fail") == 42


def test_bf16_gate_kernel_passes_kda_prefill_but_not_kda_vs_torch(cases):
    """Why round 10 adds kda_vs_torch: round 9's kernel (bf16 gate products) passes round 9's kda_prefill test (rel err
    vs the fp32 math well below TOL), and only the comparison with the compiled torch block catches it."""
    _, _, cs, _ = cases
    prev = kda.use_prefill_kernel(bf16_gate_kernel()[kda.PREFILL_PROGS])
    try:
        recs = selftest.run(_kda_cases(cs), lambda *a: None, exit=False)
        with gate32(), pytest.raises(selftest.SelfTestExit) as ex:
            selftest.run(_kda_vs_torch_cases(cs)[:1], lambda *a: None, exit=False)
    finally:
        kda.use_prefill_kernel(prev)
    assert [r["ok"] for r in recs] == [True, True], recs
    assert ex.value.code == 42


def test_kda_vs_torch_needs_the_compiled_torch_semantics(cases):
    """On CPU impl "torch" keeps the source's bf16-rounded gate products, which is not what runs on device: against it
    the repaired kernel (fp32 products) FAILs the case. The check separates the two gate precisions either way, and the
    CPU harness must use the stand-in (`gate32`)."""
    _, _, cs, _ = cases
    with pytest.raises(selftest.SelfTestExit) as ex:
        selftest.run(_kda_vs_torch_cases(cs)[:1], lambda *a: None, exit=False)
    assert ex.value.code == 42


def test_kda_vs_torch_runs_both_blocks(cases, monkeypatch):
    """Each kda_vs_torch case runs the production NKI block (one kernel launch on the LNC2 grid, no torch chunk core)
    and the torch block (one `kda_chunked` call in fp32, no kernel), and no CPU fp32 reference."""
    _, _, cs, _ = cases
    calls, core, refs = [], [], []

    class Count:
        def __init__(self, real):
            self.real = real

        def __getitem__(self, grid):
            def run(*a):
                calls.append((grid, tuple(a[0].shape)))
                return self.real[grid](*a)
            return run

    real_chunked, real_ref = kda.kda_chunked, kda.kda_prefill_reference
    monkeypatch.setattr(kda, "_PREFILL_K", Count(kda._PREFILL_K))
    monkeypatch.setattr(kda, "kda_chunked", lambda q, *a, **kw: core.append(q.dtype) or real_chunked(q, *a, **kw))
    monkeypatch.setattr(kda, "kda_prefill_reference", lambda *a, **kw: refs.append(1) or real_ref(*a, **kw))
    with gate32():
        recs = selftest.run(_kda_vs_torch_cases(cs), lambda *a: None, exit=False)
    assert [r["ok"] for r in recs] == [True, True]
    assert calls == [(2, (2048, 3 * 1024))] * 2, calls
    assert core == [torch.float32] * 2 and refs == [], (core, refs)


def _kda_decode_cases(cs):
    return [c for c in cs if c.test == "kda_decode_vs_torch"]


def test_kda_decode_vs_torch_cases_pass_with_the_compiled_torch_stand_in(cases):
    """Round 11: the two kda_decode_vs_torch cases (after kda_vs_torch: B 8, B 16) pass far below their limits against
    the CPU stand-in for the compiled torch decode block; each logs the state / partial rel errs, the conv check, its
    distinct slots and its score."""
    rank, _, cs, logs = cases
    assert [c.name for c in cs][22:24] == ["kda_decode_vs_torch_b8", "kda_decode_vs_torch_b16"]
    lines, n0 = [], len(logs)
    with gate32():
        recs = selftest.run(_kda_decode_cases(cs), lines.append, exit=False)
    assert [r["ok"] for r in recs] == [True, True] and all(r["rel_err"] <= 0.35 for r in recs), recs
    assert [ln.split()[:3] for ln in lines if ln.startswith("SELFTEST")] == \
        [["SELFTEST", "PASS", "kda_decode_vs_torch_b8"], ["SELFTEST", "PASS", "kda_decode_vs_torch_b16"]]
    detail = [ln for ln in logs[n0:] if ln.startswith("selftest kda_decode_vs_torch")]
    assert len(detail) == 2 and all("conv equal True, finite True" in ln for ln in detail), detail
    assert "B 8 (input rows x10" in detail[0] and "B 16 (input rows x10" in detail[1], detail
    print(rank, detail)
    _record(rank, recs)


@pytest.mark.parametrize("fault", ["bf16_gate_products", "nan_row", "conv_state_differs", "permuted_inproj_layout",
                                   "wrong_b_rows"])
def test_broken_kda_decode_is_caught(cases, fault):
    """Round 17 (the fused kernel): a kernel that rounds the gate products to bf16 (state > 5x its limit), writes a NaN
    into a row of its partial, returns a different conv state, reads a permuted in-projection layout (two weight tiles
    swapped: q and k of head 0; its yin, conv and states are then consistent with each other, so only the in-projection
    check sees it), or the wrong b rows -> the kda_decode_vs_torch test FAILs with its code (45), against the
    compiled-torch stand-in run from the kernel's own yin."""
    _, _, cs, _ = cases
    real = kda._FUSED_K[kda.DECODE_PROGS]
    if fault == "bf16_gate_products":
        broken = bf16_gate_fused_decode_kernel()[kda.DECODE_PROGS]
    else:
        def broken(*args):
            args = list(args)
            if fault == "permuted_inproj_layout":
                wt = args[1].clone()
                wt[:, [1, 2]] = args[1][:, [2, 1]]  # tiles 1 / 2 of each program: q / k of its head 0
                args[1] = wt
            if fault == "wrong_b_rows":
                args[2] = args[2].flip(0)  # program 0 reads program 1's b rows and vice versa
            p, c, s, y = real(*args)
            if fault == "nan_row":
                p = p.clone()
                p[0, p.shape[1] // 2, 3] = float("nan")
            elif fault == "conv_state_differs":
                c = c.clone()
                c[0, 0, 0] = c[0, 0, 0] + 1.0
            return p, c, s, y
    prev = kda.use_fused_decode_kernel(broken)
    try:
        with gate32(), pytest.raises(selftest.SelfTestExit) as ex:
            selftest.run(_kda_decode_cases(cs), lambda *a: None, exit=False)
    finally:
        kda.use_fused_decode_kernel(prev)
    assert ex.value.code == selftest.exit_code("kda_decode_vs_torch", "fail") == 45


def test_kda_decode_vs_torch_needs_the_compiled_torch_semantics(cases):
    """On CPU impl "torch" keeps the source's bf16-rounded gate products, which is not what runs on device: against it
    the production decode kernel (fp32 products) FAILs the case: the check separates the two gate precisions."""
    _, _, cs, _ = cases
    with pytest.raises(selftest.SelfTestExit) as ex:
        selftest.run(_kda_decode_cases(cs)[:1], lambda *a: None, exit=False)
    assert ex.value.code == 45


def test_kda_decode_vs_torch_runs_both_regions(cases, monkeypatch):
    """Each case runs the production decode region (one kernel launch on the LNC2 grid with the test pools' 2-D views
    and the case's distinct slots, no torch gather) and the torch decode region (which gathers the slots), each on fresh
    copies of the case's pools."""
    _, _, cs, _ = cases
    calls, gathers = [], []

    class Count:
        def __init__(self, real):
            self.real = real

        def __getitem__(self, grid):
            def run(*a):
                calls.append((grid, tuple(a[4].shape), a[5].tolist()))
                return self.real[grid](*a)
            return run

    real_block = kda._decode_block_torch_yin
    monkeypatch.setattr(kda, "_FUSED_K", Count(kda._FUSED_K))  # round 17: the production kernel is the fused one
    monkeypatch.setattr(kda, "_decode_block_torch_yin", lambda yin, w, c, s, barrier=True:
                        gathers.append(tuple(c.shape)) or real_block(yin, w, c, s, barrier=barrier))
    with gate32():
        recs = selftest.run(_kda_decode_cases(cs), lambda *a: None, exit=False)
    assert [r["ok"] for r in recs] == [True, True]
    assert [(g, shp) for g, shp, _ in calls] == [(2, (17, 8 * 128 * 128))] * 2, calls
    for (_, _, sl), B in zip(calls, (8, 16)):
        assert len(sl[0]) == B and len(set(sl[0])) == B and min(sl[0]) >= 1, sl
    assert gathers == [(8, 3, 3072), (16, 3, 3072)], gathers  # the torch block gets the gathered conv slots


# --------------------------------------------------------------------------------------------- round 17: mHC norm


def _mhc_norm_cases(cs):
    return [c for c in cs if c.test == "mhc_norm_vs_torch"]


def test_mhc_norm_cases_pass_with_margin(cases):
    """Round 17: the eight mhc_norm_vs_torch cases (after dsa_front_vs_torch) pass far below TOL against the fp32
    reference. Round 19: the production kernels are fused20 (`mhc.DECODE_IMPL`): coefficients the same on every
    partition bit for bit and within MHC_COEF_LIMIT of round 4's on the same streams, every new stream element (both
    hc_posts) bitwise the round-4 hc_post kernel on the same coefficients, h within rel 1e-2 of the torch norm."""
    rank, _, cs, logs = cases
    assert mhc.DECODE_IMPL == "fused20"
    n0 = len(logs)
    recs = selftest.run(_mhc_norm_cases(cs), lambda *a: None, exit=False)
    assert [r["name"] for r in recs] == list(selftest.case_names("mhc_norm_vs_torch"))
    assert all(r["ok"] and r["rel_err"] <= 5e-3 for r in recs), recs
    detail = [ln for ln in logs[n0:] if ln.startswith("selftest mhc_norm_vs_torch")]
    assert len(detail) == 8 and all("partitions equal True" in ln and "streams bitwise True" in ln for ln in detail)
    _record(rank, recs)


@pytest.mark.parametrize("fault", ["no_norm_weight", "post_mix_skipped", "coef_perturbed", "permuted_norm_weight",
                                   "post_cf_skipped", "coef_partition"])
def test_broken_fused_mhc_norm_is_caught(cases, monkeypatch, fault):
    """A production block-boundary kernel (round 19: the fused20 kernels, `mhc.DECODE_IMPLS["fused20"]`) that skips
    the norm weight, skips the post-mix (returns the input streams), perturbs a coefficient (round 19: by 1e-4
    relative, 10x MHC_COEF_LIMIT: the coefficients are no longer bitwise round 4's, so round 17's 1e-6 is inside the
    summation-order tolerance), reads the norm weight in another layout, skips block b's hc_post (round 19: the third
    kernel), or writes one partition's coefficient copy differently -> mhc_norm_vs_torch FAILs with its code (60)."""
    _, _, cs, _ = cases
    real_pre, real_pp, real_post = mhc.decode_kernels("fused20")

    def pre(streams, w, norm_w, eps=1e-5):
        if fault == "no_norm_weight":
            return real_pre(streams, w, torch.ones_like(norm_w), eps)
        if fault == "permuted_norm_weight":
            return real_pre(streams, w, norm_w.view(128, 32).t().reshape(-1).contiguous(), eps)
        h, cf = real_pre(streams, w, norm_w, eps)
        if fault == "coef_perturbed":
            cf = cf.clone()
            cf[:, :, 5] = cf[:, :, 5] * (1 + 1e-4)
        if fault == "coef_partition":
            cf = cf.clone()
            cf[77, :, 9] = cf[77, :, 9] * (1 + 1e-6)
        return h, cf

    def post_pre(y, streams, coef, w, norm_w, eps=1e-5):
        s2, h2, cf2 = real_pp(y, streams, coef, w, norm_w, eps)
        if fault == "post_mix_skipped":
            s2 = streams.clone()
        return s2, h2, cf2

    def post(y, streams, coef):
        return streams.clone() if fault == "post_cf_skipped" else real_post(y, streams, coef)

    monkeypatch.setitem(mhc.DECODE_IMPLS, "fused20", (pre, post_pre, post))
    with pytest.raises(selftest.SelfTestExit) as ex:
        selftest.run(_mhc_norm_cases(cs)[:2], lambda *a: None, exit=False)
    assert ex.value.code == selftest.exit_code("mhc_norm_vs_torch", "fail") == 60


def test_kda_inputs():
    x, conv, ssm = selftest.kda_case_inputs(2048, 8, 7000)
    assert x.shape == (2048, 4096) and x.dtype == torch.bfloat16
    assert conv.shape == (3, 3072) and conv.dtype == torch.bfloat16 and float(conv.float().abs().mean()) > 0.1
    assert ssm.shape == (8, 128, 128) and ssm.dtype == torch.float32 and float(ssm.abs().mean()) > 0.01
    # round 10: kda_vs_torch's inputs are kda_prefill's with the in-projection input rows x5 (deterministic)
    x5, conv5, ssm5 = selftest.kda_vs_torch_inputs(2048, 8, 7000)
    assert selftest.KDA_VS_TORCH_SCALE == 5.0 and x5.dtype == torch.bfloat16
    assert torch.equal(x5, (x.float() * 5.0).to(torch.bfloat16)) and torch.equal(conv5, conv) and torch.equal(ssm5, ssm)
    assert torch.equal(x5, selftest.kda_vs_torch_inputs(2048, 8, 7000)[0])


# --------------------------------------------------------------------------------------------- round 14: DSA front


def _front_cases(cs):
    return [c for c in cs if c.test == "dsa_front_vs_torch"]


@pytest.mark.parametrize("standin", ["source", "qidx32"])
def test_dsa_front_vs_torch_cases_pass(cases, standin):
    """Round 14: the five dsa_front_vs_torch cases (after kda_decode_vs_torch) pass: on CPU both blocks run (the NKI
    front under the simulator, the torch front in torch) on fresh copies of the same caches, with the source's bf16
    q_idx and under the fp32-q_idx stand-in; equal selections give the same attention inputs, so the score is 0; each
    logs its checks and the probe diagnostics."""
    rank, _, cs, logs = cases
    assert [c.name for c in cs][24:29] == list(selftest.DSA_FRONT_CASES)  # rounds 17 / 16 append mhc_norm / moe_prefill
    lines, n0 = [], len(logs)
    with (qidx32() if standin == "qidx32" else contextlib.nullcontext()):
        recs = selftest.run(_front_cases(cs), lines.append, exit=False)
    assert [r["ok"] for r in recs] == [True] * 5 and all(r["rel_err"] == 0.0 for r in recs), recs
    assert [ln.split()[:3] for ln in lines if ln.startswith("SELFTEST")] == \
        [["SELFTEST", "PASS", n] for n in selftest.DSA_FRONT_CASES]
    detail = [ln for ln in logs[n0:] if ln.startswith("selftest dsa_front_vs_torch") and "sets equal" in ln]
    assert len(detail) == 5, detail
    for ln in detail:
        assert "sets equal True (0 rows differ), exact on its own scores True" in ln, ln
        assert "caches equal {'lat': True, 'ik': True, 'ig': True, 'pk': True}, finite True" in ln, ln
        assert "max |dscore|" in ln and "smallest boundary gap" in ln and "bf16 q_idx" in ln, ln
    assert "designed ties [(0, " in detail[0] and "(1, " in detail[0]  # the long cases carry exact ties
    assert "prefill-state rows [5, 6]" in detail[2] and "prefill-state rows [6, 7, 8, 9]" in detail[3]
    print(rank, standin, detail)
    _record(rank, recs)


@pytest.mark.parametrize("fault", ["reversed_ties", "pk_before_write", "wrong_slot", "nan_row"])
def test_broken_dsa_front_is_caught(cases, monkeypatch, fault):
    """A front that keeps the higher-index ties, reads the pooled-key cache before the step's own-pool write, reads the
    next slot, or puts a NaN into a row -> the dsa_front_vs_torch test FAILs with its code (57); every earlier code is
    unchanged. (Round 14's bf16-q fault is the served numerics since plan 6: with the bf16 pooled-key cache the front
    and `dsa.scores` both round q to bf16 once.)"""
    _, _, cs, _ = cases
    pre = []
    if fault == "pk_before_write":
        real_inputs = selftest.dsa_front_inputs

        def record(*a, **kw):
            out = real_inputs(*a, **kw)
            pre.append(out[1]["pk"])  # the host cache before the step (the regions write fresh copies)
            return out

        monkeypatch.setattr(selftest, "dsa_front_inputs", record)
    broken = {"reversed_ties": reversed_ties_front, "wrong_slot": wrong_slot_front,
              "nan_row": nan_row_front, "pk_before_write": lambda: pk_before_write_front(lambda: pre[-1])}[fault]()
    prev = dsa.use_front_kernel(broken)
    try:
        with pytest.raises(selftest.SelfTestExit) as ex:
            selftest.run(_front_cases(cs), lambda *a: None, exit=False)
    finally:
        dsa.use_front_kernel(prev)
    assert ex.value.code == selftest.exit_code("dsa_front_vs_torch", "fail") == 57


def test_dsa_front_vs_torch_runs_both_blocks(cases, monkeypatch):
    """Each case runs the NKI region (one front kernel call on the LNC2 grid with the pooled-key cache's 2-D view) and
    the torch region (torch scores / select_pools / compact_pools, no front kernel), the torch one first (the near-tie
    guard reads only its scores)."""
    _, _, cs, _ = cases
    calls = []
    real_scores = dsa.scores

    class Count:
        def __init__(self, real):
            self.real = real

        def __getitem__(self, grid):
            def run(*a, **kw):
                calls.append(("front", grid, tuple(a[2].shape), kw["n_pools"], kw["debug"]))
                return self.real[grid](*a, **kw)
            return run

    monkeypatch.setattr(dsa, "_FRONT", Count(dsa._FRONT))
    monkeypatch.setattr(dsa, "_FRONT_B16", Count(dsa._FRONT_B16))  # plan 6: the bf16 cache's entry
    monkeypatch.setattr(dsa, "scores", lambda *a: calls.append(("torch_scores",)) or real_scores(*a))
    recs = selftest.run(_front_cases(cs), lambda *a: None, exit=False)
    assert [r["ok"] for r in recs] == [True] * 5
    fronts = [c for c in calls if c[0] == "front"]
    assert [(c[1], c[2], c[3], c[4]) for c in fronts] == [(2, (17, 2304 * 128), P, 1) for P in (2304,) * 4 + (512,)]
    assert calls[0] == ("torch_scores",)  # the torch block runs first in every case


def test_dsa_front_inputs_cover_the_handoff_rows():
    """Every case's rows: long contexts at every pool phase with designed exact ties at the boundary; the edge rows
    (pos 0-2, 3, < 512 / = 512 / 513 visible, the last position, the first decode after a pool-aligned and a mid-pool
    prefill chunk end); the C 2048 bucket; a padded last row; garbage pk beyond the complete pools."""
    if not Path(MODEL_DIR, "config.json").exists():
        pytest.skip(f"checkpoint not mounted at {MODEL_DIR}")
    from merlin.serving.glm5_flash.reference.weights import Checkpoint

    w = dsa.shard_dsa(Checkpoint(MODEL_DIR), selftest.LAYER, 0, 8)
    for name, (B, kind) in selftest.DSA_FRONT_CASES.items():
        C = 2048 if kind == "c2048" else S.CMAX
        x, c, slots, start, nv, info = selftest.dsa_front_inputs(B, S.SLOTS, S.CMAX, C, 12345, kind, w)
        assert x.shape == (B, 1, 4096) and int(nv[-1]) == 0 and int(slots[-1]) == 0 and int(start[-1]) == 0, name
        pos = start[:-1]
        assert bool((pos < C).all()) and len(set(slots.tolist())) == B, name
        if kind == "long":
            assert {int(p) % 4 for p in pos} == {0, 1, 2, 3} and bool(((pos + 1) // 4 > 600).all()), name
            assert [r for r, _, _ in info["ties"]] == [0, 1], info
            for r, src, dst in info["ties"]:
                assert all(torch.equal(c["pk"][r + 1, d], c["pk"][r + 1, src]) for d in dst)
                assert len(dst) == selftest.DSA_FRONT_TIES - 1
        if kind == "edge":
            need = {0, 1, 2} & {int(p) for p in pos}
            assert need and {3, 2047, 2051, C - 1, 4096, 4099} <= {int(p) for p in pos}, pos
            assert (1200 in pos.tolist()) == (B >= 16)
            for i in info["prefill_rows"]:  # pk as a prefill chunk ending at pos leaves it
                s = int(slots[i])
                full = dsa.pool_keys(c["ik"][s:s + 1, :C], c["ig"][s:s + 1, :C], w["idx_ape"])[0]
                assert torch.equal(c["pk"][s, :C // 4], full.to(c["pk"].dtype))  # plan 6: rounded once on write
        if kind == "c2048":
            assert C == 2048 and 2047 in pos.tolist() and bool(((pos + 1) // 4 <= 512).all())


# --------------------------------------------------------------------------------------------- round 16: prefill MoE


def _prefill_cases(cs, test=None):
    return [c for c in cs if c.test in selftest.MOE_PREFILL_TESTS and test in (None, c.test)]


def _kernel_standin(x, sh, aff, w_gu, w_gu_s, w_dn, w_dn_s, tok, trips):
    """A fast CPU stand-in of the prefill kernel with its interface (inputs -> (out, h0, h1, h2)): the compiled torch
    routed-expert math over the (row, slot) pairs of the kernel's own tile list and trip counts, onto sh. Used where a
    case's checks are under test (the injected faults, the slot mapping); the cases themselves run the kernel under the
    simulator (test_moe_prefill_m4096_cases_pass_with_margin, test_moe_prefill_m16384_cases_pass)."""
    M, H = x.shape
    EL = w_gu.shape[0]
    I = w_dn.shape[1] // H
    t = trips.view(-1)
    out = sh.clone()
    for e in range(EL):
        if int(t[e]) == 0:
            continue
        rows = tok[int(t[2 * EL + e]):int(t[2 * EL + e]) + int(t[EL + e])].reshape(-1).long()
        rows = rows[rows >= 0]
        gu = moe.dequant_blk(w_gu[e].view(H, 2 * I), w_gu_s[e].view(H // 128, 2 * I // 128), torch.bfloat16).float()
        dn = moe.dequant_blk(w_dn[e].view(I, H), w_dn_s[e].view(I // 128, H // 128), torch.bfloat16).float()
        a = aff.view(M, EL)[rows, e:e + 1]
        h = (moe.swiglu(x[rows].float() @ gu) * a).to(torch.bfloat16).float()
        out[rows] += h @ dn
    planes = [torch.zeros(M, I, dtype=x.dtype) for _ in range(3)]
    return (out, *planes)


def _standin_override(*args):
    """`_kernel_standin` as the `moe.use_fp8_prefill_kernel` hook (which returns the output alone)."""
    return _kernel_standin(*args)[0]


def test_moe_prefill_cases_appended_after_dsa_front():
    """Round 16: the prefill MoE tests (M 4096, M 16384; two cases each) come after dsa_front_vs_torch in the
    pre-warm-up run order (round 18, rounds 16 + 17 merged: after round 17's mhc_norm_vs_torch, last), with codes
    63-65 / 66-68."""
    names = [n for t in selftest.ALL_TESTS for n in selftest.case_names(t)]
    assert names[29:37] == list(selftest.case_names("mhc_norm_vs_torch"))
    assert names[37:44] == ["moe_prefill_m4096_router", "moe_prefill_m4096_hot", "moe_prefill_m16384_router",
                            "moe_prefill_m16384_hot", "moe_prefill_m16384_pad",  # i15 plan 2: + the padded-rows case
                            "moe_prefill_m16384_bf16",  # i15 plan 30: + the BF16-partial kernel case
                            "moe_prefill_m16384_map"]  # i15 plan 36: + the prefill routing map kernel case
    assert names[44:47] == list(selftest.MOE_PREFILL_M32_CASES)  # i15 plan 41: the served M 32768 (codes 66-68)
    assert names[47:] == ["dsa_prefill_c8192", "dsa_prefill_c9216_pad"]  # plan 6 appends dsa_prefill (codes 69-71)
    assert selftest.MOE_PREFILL_M == {"moe_prefill_m4096": 4096, "moe_prefill_m16384": 16384}
    assert [selftest.exit_code(t, "fail") for t in selftest.MOE_PREFILL_TESTS] == [63, 66]


def test_moe_prefill_m4096_cases_pass_with_margin(cases):
    """The two M 4096 cases (after dsa_front_vs_torch) run the production prefill path (the slot mapping, the nkilib
    mapping kernels and the FP8 prefill kernel under the simulator) on the rank's real layer-3 experts and pass far
    below TOL; the router case has several active experts and the hot case one expert from all 4096 rows (32 tiles);
    every unrouted row is the shared partial bit for bit."""
    rank, _, cs, logs = cases
    assert [c.name for c in cs][37:47] == [n for t in selftest.MOE_PREFILL_TESTS for n in selftest.case_names(t)]
    lines, n0 = [], len(logs)
    recs = selftest.run(_prefill_cases(cs, "moe_prefill_m4096"), lines.append, exit=False)
    names = list(selftest.case_names("moe_prefill_m4096"))
    assert [(r["name"], r["ok"]) for r in recs] == [(n, True) for n in names], recs
    for r in recs:
        assert r["rel_err"] <= 1e-3, r
    detail = [ln for ln in logs[n0:] if ln.startswith("selftest moe_prefill")]
    assert len(detail) == 2, detail
    for ln in detail:
        assert "M=4096" in ln and "device mapping equals the table: True" in ln and "equal sh bit for bit: True" in ln
    assert "4096 rows per expert" in detail[1] and " 32 tiles" not in detail[0]  # the hot expert: every row
    print(rank, [(r["name"], r["rel_err"]) for r in recs], detail)
    _record(rank, recs)


def test_moe_prefill_m16384_cases_pass(cases):
    """The two M 16384 cases (the engine's shape) through the production mapping and the FP8 prefill kernel under the
    simulator on the rank's real layer-3 experts: both pass far below TOL, the hot expert holds all 16384 rows (128
    tiles), every unrouted row is the shared partial bit for bit."""
    rank, _, cs, logs = cases
    lines, n0 = [], len(logs)
    # i15 plan 41: + the three M 32768 cases: under the CPU simulator the test runs ~30 min (device: ~1-2 min, TIMEOUT_S)
    recs = selftest.run(_prefill_cases(cs, "moe_prefill_m16384"), lines.append, exit=False, timeout_s=4 * 3600)
    names = list(selftest.case_names("moe_prefill_m16384"))
    assert [(r["name"], r["ok"]) for r in recs] == [(n, True) for n in names], recs
    for r in recs:  # i15 plan 30: the BF16-partial case (bf16 output, one rounding per touch) at the engine
        # self-test's own bound for it (tol_of: TOL); the fp32 kernel's cases far below it
        assert r["rel_err"] <= (selftest.tol_of(r["test"]) if r["name"] == selftest.MOE_PREFILL_BF16_CASE else 1e-3), r
    detail = [ln for ln in logs[n0:] if ln.startswith("selftest moe_prefill")
              and not ln.startswith(tuple(f"selftest {c}" for c in (selftest.MOE_PREFILL_PAD_CASE,
                                                                    selftest.MOE_PREFILL_BF16_CASE,
                                                                    selftest.MOE_PREFILL_MAP_CASE)
                                                                   + selftest.MOE_PREFILL_M32_CASES))]
    assert len(detail) == 2 and all("M=16384" in ln and "device mapping equals the table: True" in ln
                                    and "equal sh bit for bit: True" in ln for ln in detail), detail
    assert "16384 rows per expert" in detail[1] and " 128 tiles" not in detail[0]
    # i15 plan 2: the padded-rows case (masked mapping exact, padded rows = sh, valid rows = the unmasked call)
    pad = [ln for ln in logs[n0:] if ln.startswith(f"selftest {selftest.MOE_PREFILL_PAD_CASE}")]
    assert len(pad) == 1 and all(f"{k}: True" in pad[0] for k in (
        "masked mapping equals the table", "padded rows equal sh bit for bit",
        "valid rows equal the unmasked call bit for bit")), pad
    # i15 plan 36: the map kernel vs the torch mapping, bit for bit (router and hot routings)
    mp = [ln for ln in logs[n0:] if ln.startswith(f"selftest {selftest.MOE_PREFILL_MAP_CASE} M=")]
    assert len(mp) == 2 and all("aff True, tok True, trips True" in ln and "equals the table: True" in ln
                                for ln in mp), mp
    # i15 plan 41: the served M 32768 (native: map kernel in two pieces + one kernel call) vs split, and its map
    m32 = [ln for ln in logs[n0:] if ln.startswith(tuple(f"selftest {c} M=" for c in selftest.MOE_PREFILL_M32_CASES[:2]))]
    assert len(m32) == 2 and all(f"{k}: True" in ln for ln in m32 for k in (
        "mapping equals the table", "native equals split (two M 16384 calls) bit for bit")), m32
    m32m = [ln for ln in logs[n0:] if ln.startswith(f"selftest {selftest.MOE_PREFILL_M32_CASES[2]} M=")]
    assert len(m32m) == 2 and all("aff True, tok True, trips True" in ln for ln in m32m), m32m
    print(rank, [(r["name"], r["rel_err"]) for r in recs], detail)
    _record(rank, recs)


@pytest.mark.parametrize("fault", ["drop_tile", "lose_sh", "nan_row"])
def test_broken_prefill_kernel_is_caught(cases, fault):
    """A prefill kernel that drops the hot expert's last tile, starts its output from zeros instead of the shared
    partial, or writes a NaN into a row -> the M 4096 test FAILs with its code (63), the M 16384 test with its own
    (66); every earlier code is unchanged."""
    _, _, cs, _ = cases
    for test, code, kernel in (("moe_prefill_m4096", 63, moe._PREFILL[moe.prefill_kernel_name(4096)][2]),
                               ("moe_prefill_m16384", 66, _kernel_standin)):

        def broken(x, sh, aff, w_gu, w_gu_s, w_dn, w_dn_s, tok, trips, kernel=kernel):
            if fault == "drop_tile":
                t = trips.clone().view(-1)
                el = len(t) // 3
                hot = int(torch.argmax(t[el:2 * el]))
                t[el + hot] -= 1
                return kernel(x, sh, aff, w_gu, w_gu_s, w_dn, w_dn_s, tok, t.view(-1, 1))[0]
            if fault == "lose_sh":
                return kernel(x, torch.zeros_like(sh), aff, w_gu, w_gu_s, w_dn, w_dn_s, tok, trips)[0]
            out = kernel(x, sh.clone(), aff, w_gu, w_gu_s, w_dn, w_dn_s, tok, trips)[0].clone()
            out[int(tok[0, 0])] = float("nan")
            return out

        prev = moe.use_fp8_prefill_kernel(broken)
        lines = []
        try:
            with pytest.raises(selftest.SelfTestExit) as ex:
                selftest.run([c for c in cs if c.name == f"{test}_hot"], lines.append, exit=False)
        finally:
            moe.use_fp8_prefill_kernel(prev)
        assert ex.value.code == selftest.exit_code(test, "fail") == code
        assert any(ln.startswith(f"SELFTEST FAIL {test}_hot") for ln in lines), lines


def test_wrong_prefill_slot_mapping_is_caught(cases, monkeypatch):
    """A device slot mapping on a permuted slot order differs from the table's -> inf -> FAIL with the test's code (63
    at M 4096, 66 at M 16384)."""
    _, _, cs, _ = cases
    real = moe.local_affinities
    monkeypatch.setattr(moe, "local_affinities", lambda wts, ids, sid: real(wts, ids, sid.flip(0)))
    prev = moe.use_fp8_prefill_kernel(_standin_override)
    try:
        for test in selftest.MOE_PREFILL_TESTS:
            lines = []
            with pytest.raises(selftest.SelfTestExit) as ex:
                selftest.run([c for c in cs if c.name == f"{test}_router"], lines.append, exit=False)
            assert ex.value.code == selftest.exit_code(test, "fail")
            assert any(ln.startswith(f"SELFTEST FAIL {test}_router inf") for ln in lines), lines
    finally:
        moe.use_fp8_prefill_kernel(prev)


def test_prefill_reference_rows_cover_every_tile():
    """The sampled reference rows hold the first row of every 128-row tile of every active expert and its last row."""
    g = torch.Generator().manual_seed(0)
    aff = torch.zeros(4096, 9)
    aff[:, 4] = 1.0
    aff[torch.rand(4096, generator=g) < 0.1, 2] = 0.5
    rows = set(selftest.prefill_reference_rows(aff).tolist())
    for e in (2, 4):
        r = torch.nonzero(aff[:, e] != 0).view(-1).tolist()
        assert {r[j] for j in range(0, len(r), 128)} | {r[-1]} <= rows
    wts, ids = selftest.prefill_hot_routing(64, 7, seed=1)
    assert bool((ids[:, 0] == 7).all()) and all(len(set(row.tolist())) == 8 for row in ids)
    assert torch.allclose(wts.sum(-1), torch.full((64,), 2.5)) and bool((wts > 0).all())


def test_m96_native_case_on_the_decode_pool():
    """glm-agentx-uc-c32 plan 34: the decode-only replica (AGENTX_UC_C32_PD_D, MTP k = 3, verify M 64 / 96) registers
    moe_m96_native under moe_m64's codes after its moe_m96_<routing> cases; on real layer-3 weights with the decode
    copies (the fused path: the routing kernel's owner form + the routed kernel on the 13-row stack, simulated) the
    native M 96 partial is bit for bit its padded 128-row control's and far below TOL against fp32; a native kernel
    off by 2^-10 relative on one element FAILs it (inf, exit 23)."""
    if not Path(MODEL_DIR, "config.json").exists():
        pytest.skip(f"checkpoint not mounted at {MODEL_DIR}")
    rank = 0
    eng = CpuEngine(rank, mtp_k=3, prof=S.PROFILES["AGENTX_UC_C32_PD_D"])
    assert moe.owner_on(eng.w[selftest.LAYER]["ffn"]) and eng.ecfg.dp * 24 == 96
    logs = []
    all_cs = selftest.device_cases(eng, rank, 32, logs.append, compile_fn=lambda f: f)
    names = [c.name for c in all_cs]
    assert names.index("moe_m96_native") == names.index("moe_m96_hot") + 1
    cs = [c for c in all_cs if c.name == "moe_m96_native"]
    assert [(c.name, c.test) for c in cs] == [("moe_m96_native", "moe_m64")]
    lines = []
    recs = selftest.run(cs, lines.append, exit=False)
    assert recs[0]["ok"] and recs[0]["rel_err"] <= 2e-3, recs
    native = [ln for ln in logs if "selftest moe M=96 native vs padded to 128 rows (fused 12-slot routed path" in ln]
    assert len(native) == 1 and "bitwise True" in native[0], native
    real = moe._FP8_ACTIVE_M128[moe.KERNEL_PROGS]
    hit = {}

    def off(*args):  # the native call (96 kernel rows) only: its first nonzero partial element x (1 + 2^-10)
        parts = real(*args)
        if args[0].shape[0] == 96:
            parts = parts.clone()
            j = int(parts[0].reshape(-1).nonzero()[0])
            hit["row"] = j % 96
            parts[0].view(-1)[j] *= 1.0 + 2.0 ** -10
        return parts

    prev = moe.use_fp8_active_kernel(off)
    try:
        with pytest.raises(selftest.SelfTestExit) as ex:
            selftest.run(cs, lines.append, exit=False)
    finally:
        moe.use_fp8_active_kernel(prev)
    assert ex.value.code == selftest.exit_code("moe_m64", "fail") == 23
    assert any(ln.startswith("SELFTEST FAIL moe_m96_native inf") for ln in lines), lines
    assert any(f"rows differing [{hit['row']}]" in ln for ln in logs), logs[-4:]


def _record(rank, recs):
    import json

    out = Path(os.environ.get("GLM_SELFTEST_ROWS", Path(__file__).resolve().parents[5] / "logs/selftest/cpu.jsonl"))
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("a") as fh:
        for r in recs:
            fh.write(json.dumps(dict(kind="selftest_cpu", rank=rank, **r)) + "\n")
