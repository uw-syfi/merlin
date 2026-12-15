"""CPU tests for decode-chain MTP Pass-1 post-write row compaction (`FLASHNEXT_MTP_P1_COMPACT`).

In `decode_chain`, `chain.accept` already computes `acc[b]` on device before MTP Pass 1, and `Lmtp` has no
cross-token state other than its QSA KV / raw / comp cache. Compacting Pass 1 from `B*L -> B` accepted rows
immediately after `Lmtp.qsa_front_write` (`_decode_project_write`) keeps `qsa_cache.Lmtp` 100% bit-identical while
running `K_F`, `ag_kv`, `K_S'`, `Q3.2`, `qsa_back`, `attn.ar`, `mlp_mix`, `Lmtp.moe` (on `chain.moe_live`),
`mlp_combine`, `final_mix`, and `lm_head` on `B` rows (`L=1`) instead of `B*L`.

Covers:
  1. Env toggle (`FLASHNEXT_MTP_P1_COMPACT=1` default vs `=0` fallback), stage graph structure, region cuts at
     `step` / `block` / `block_front` / `layer` / `mixer` / `op` (zero pass-through tensors at `block_front`),
     B03 tag uniqueness (`m1..mK`), B05 collective isolation, and `kv_shards=1` / `seq_parallel` / `k=1` fallbacks.
  2. Real 8-rank (DP2 x TP4, `kv_shards=2`) end-to-end execution of `program.build_chain_stages` MTP stages
     (`chain.accept` through `chain.out`) across sparse (`C=8192`) and dense (`C=1024`), FP8 and BF16 KV/comp,
     `K=2` and `K=3`, all `acc in {0..K}`, forced acceptance, padded rows, and all 4 group-boundary offsets
     `pos % 4 in {0, 1, 2, 3}`: asserts BIT-FOR-BIT equality of `chain.out`, `Lmtp.out`, and all 4 `qsa_cache.Lmtp`
     pools vs uncompacted Pass 1 (`FLASHNEXT_MTP_P1_COMPACT=0`), plus verifies row counts (`B*L` write, `B` rest).
  3. Multi-step chained execution (3 consecutive steps reading `qsa_cache.Lmtp` written by prior steps, including
     overwritten rejected draft positions and newly completed compressed groups) -> bit-for-bit parity every step.
  4. `scores_impl="fused_pd"` stand-in verifying Pass 1 dispatches `qsa_dec_front_l1` at `R=B` (matching Pass 2/3)
     instead of `qsa_dec_front_l4` at `R=B*L`, with bit-for-bit `chain.out` and cache parity.
  5. `pd_geometry.check` passing with 0 diffs and 0 program errors across `AGENTX_PD16` and all 4
     `AGENTX_PD16_200M_*` deployment profiles.
"""

from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest
import torch

from merlin.serving.qwen3_8_flash_next.neuron.engine import program as prog
from merlin.serving.qwen3_8_flash_next.neuron.engine.config import DEFAULT_IMPLS, EngineConfig
from merlin.serving.qwen3_8_flash_next.neuron.ops import (
    head as head_ops,
    hyperconnection as hc_ops,
    moe as moe_ops,
    moe_decode_fused as MF,
    qsa as Q,
    qsa_decode_front_pd as FPD,
    qsa_sharded as QS,
)
from merlin.serving.qwen3_8_flash_next.service import pd_geometry
from merlin.serving.qwen3_8_flash_next.service.profiles import PROFILES

BF16 = torch.bfloat16
FP8 = torch.float8_e4m3fn
F32 = torch.float32
I32 = torch.int32
I64 = torch.int64


# ============================================================================================= multi-rank CPU harness
class _CpuCollectives:
    """Thread-safe barrier-synchronized collective mock for `world=8 (dp=2, tp=4, kv_shards=2)`."""

    def __init__(self, world: int = 8, tp: int = 4, kv_shards: int = 2):
        self.world = world
        self.tp = tp
        self.kv_shards = kv_shards
        self.tls = threading.local()
        self._groups: dict[tuple[str, int], tuple[threading.Barrier, list]] = {}
        self._groups[("world", 0)] = (threading.Barrier(world), [None] * world)
        for g in range(world // tp):
            self._groups[("tp", g)] = (threading.Barrier(tp), [None] * tp)
        for kh in range(world // kv_shards):
            self._groups[("kv", kh)] = (threading.Barrier(kv_shards), [None] * kv_shards)

    def _slot(self, scope: str):
        r = self.tls.rank
        if scope == "world":
            return r, self._groups[("world", 0)]
        if scope == "tp":
            return r % self.tp, self._groups[("tp", r // self.tp)]
        if scope == "kv":
            return r % self.kv_shards, self._groups[("kv", r // self.kv_shards)]
        raise ValueError(f"unknown collective scope {scope!r}")

    def _exchange(self, scope: str, x: torch.Tensor):
        idx, (bar, buf) = self._slot(scope)
        buf[idx] = x.detach().clone()
        bar.wait()
        snap = list(buf)
        bar.wait()
        return idx, snap

    def all_reduce(self, x: torch.Tensor, scope: str = "tp") -> torch.Tensor:
        _, snap = self._exchange(scope, x)
        return torch.stack(snap, dim=0).sum(dim=0)

    def all_gather(self, x: torch.Tensor, scope: str = "tp") -> torch.Tensor:
        _, snap = self._exchange(scope, x)
        return torch.cat(snap, dim=0)

    def reduce_scatter(self, x: torch.Tensor, scope: str = "world") -> torch.Tensor:
        idx, snap = self._exchange(scope, x)
        summed = torch.stack(snap, dim=0).sum(dim=0)
        return summed.chunk(len(snap), dim=0)[idx].contiguous()


def _tiny_cfg():
    return SimpleNamespace(
        hidden_size=64,
        hc_count=4,
        rms_norm_eps=1e-6,
        num_hidden_layers=1,
        ple_layer_ids=(),
        is_attention=lambda i: True,
    )


def _tiny_ecfg(k: int, *, scores_impl: str = "torch", kv_dtype: str = "fp8", comp_dtype: str = "fp8"):
    imp = dict(
        DEFAULT_IMPLS,
        hc_mix="torch",
        qsa_decode_scores=scores_impl,
        qsa_decode_select="radix" if scores_impl == "fused_pd" else "torch",
        qsa_decode_attn="nki" if scores_impl == "fused_pd" else "torch_sparse",
        moe_router="torch",
        moe_routed="torch_dense",
        moe_shared="torch",
        lm_head_argmax="torch",
    )
    return EngineConfig(
        world=8,
        tp=4,
        ep=8,
        dp_mode="split",
        kv_shards=2,
        kv_sink=True,
        kv_dtype=kv_dtype,
        comp_dtype=comp_dtype,
        mtp_k=k,
        decode_chain="block",
        decode_buckets=(8,),
        context_buckets=(1024, 8192),
        prefill_buckets=(128,),
        impls=imp,
    )


def _make_rank_weights(seed: int = 123, world: int = 8, tp: int = 4, kv_shards: int = 2):
    """Consistent sharded MTP + head weights for all `world` ranks (`H=64, HC=4, hl=1, D=256, E=16, V=64`)."""
    g = torch.Generator().manual_seed(seed)
    H, HC, D, E, I, Is, V, R_hc = 64, 4, Q.HEAD_DIM, 16, 32, 32, 64, 16

    def rn(*sh, sc=0.1):
        return (torch.randn(*sh, generator=g) * sc).to(BF16)

    head_full = {"embed": rn(V, H, sc=0.5), "lm_head": rn(V, H, sc=0.5)}
    pre_full = {
        "norm_embedding": rn(H, sc=0.1),
        "fc_embedding": rn(H, H, sc=0.2),
        "norm_hidden": rn(HC * H, sc=0.1),
        "fc_hidden": rn(H, H, sc=0.2),
    }

    def _hc(has_inj: bool):
        w = {"norm": rn(HC * H, sc=0.1), "down": rn(R_hc, HC * H, sc=0.15), "up": rn(HC * H, R_hc, sc=0.15),
             "inject": rn(HC, HC * H, sc=0.15) if has_inj else None}
        return hc_ops.shard_hc_weights(w)

    attn_hc, mlp_hc, final_hc = _hc(True), _hc(True), _hc(False)

    # 2 KV heads, 4 Q heads (1 Q head per TP rank, KV head h = tp_rank // 2 shared across kv_shards=2)
    q_full = [rn(2 * D, H, sc=0.2) for _ in range(tp)]
    k_full = [rn(D, H, sc=0.2) for _ in range(tp // kv_shards)]
    v_full = [rn(D, H, sc=0.2) for _ in range(tp // kv_shards)]
    o_full = [rn(H, D, sc=0.2) for _ in range(tp)]
    q_norm, k_norm = rn(D, sc=0.1), rn(D, sc=0.1)
    idx_qk = rn(Q.IDX_PROJ_ROWS, H, sc=0.2)
    idx_q_ln, idx_k_ln = rn(Q.IDX_DIM, sc=0.1), rn(Q.IDX_DIM, sc=0.1)

    moe_full = {
        "gate": rn(E, H, sc=0.3),
        "gate_up": rn(E, 2 * I, H, sc=0.15),
        "down": rn(E, H, I, sc=0.15),
        "sh_gate": rn(Is, H, sc=0.15),
        "sh_up": rn(Is, H, sc=0.15),
        "sh_down": rn(H, Is, sc=0.15),
        "sh_gate_w": rn(1, H, sc=0.15),
    }

    per_rank = []
    for r in range(world):
        tp_r = r % tp
        kvh = tp_r // kv_shards
        qsa_raw = {
            "q_proj": q_full[tp_r].clone(),
            "k_proj": k_full[kvh].clone(),
            "v_proj": v_full[kvh].clone(),
            "o_proj": o_full[tp_r].clone(),
            "q_norm": q_norm.clone(),
            "k_norm": k_norm.clone(),
            "idx_qk": idx_qk.clone(),
            "idx_q_ln": idx_q_ln.clone(),
            "idx_k_ln": idx_k_ln.clone(),
        }
        per_rank.append({
            "w.head": head_ops.shard_head_weights(head_full, rank=tp_r, size=tp),
            "w.Lmtp.pre": {k: v.clone() for k, v in pre_full.items()},
            "w.Lmtp.attn_hc": {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in attn_hc.items()},
            "w.Lmtp.mlp_hc": {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in mlp_hc.items()},
            "w.Lmtp.final_hc": {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in final_hc.items()},
            "w.Lmtp.qsa": Q.prepare_qsa_weights(qsa_raw),
            "w.Lmtp.moe": moe_ops.shard_moe_weights(moe_full, rank=r, size=world, ep=world, shared="split"),
        })
    return per_rank


def _make_initial_caches(num_blocks: int, kv_dtype, comp_dtype, ring: int, world: int = 8, seed: int = 456):
    """Per-rank pre-populated `qsa_cache.Lmtp` (blocks 2..num_blocks-1 filled; blocks 0=NULL, 1=SINK zero)."""
    g = torch.Generator().manual_seed(seed)
    caches = []
    for _ in range(world):
        c = Q.new_cache(num_blocks, 1, device="cpu", dtype=kv_dtype, ring=ring, comp_dtype=comp_dtype)
        c["k"][2:] = Q.to_pool_dtype(torch.randn(num_blocks - 2, Q.BLOCK_SIZE, 1, Q.HEAD_DIM, generator=g) * 0.5,
                                     kv_dtype)
        c["v"][2:] = Q.to_pool_dtype(torch.randn(num_blocks - 2, Q.BLOCK_SIZE, 1, Q.HEAD_DIM, generator=g) * 0.5,
                                     kv_dtype)
        c["raw"][2:] = (torch.randn(num_blocks - 2, ring, Q.IDX_DIM, generator=g) * 0.5).to(BF16)
        c["comp"][2:] = Q.to_pool_dtype(torch.randn(num_blocks - 2, QS.GPB, Q.IDX_DIM, generator=g) * 0.5, comp_dtype)
        caches.append(c)
    return caches


def _clone_caches(caches):
    return [{k: v.clone() for k, v in c.items()} for c in caches]


def _make_step_inputs(B: int, k: int, C: int, num_blocks: int, step_pos: list[list[int]], seed: int = 789,
                      dp: int = 2, V: int = 64, H: int = 64, HC: int = 4):
    """Build per-DP-group step inputs exercising all `acc in {0..k}`, forced accept, padded rows, and all `pos % 4`."""
    L = k + 1
    NLB = C // QS.TOK_PER_SB
    g = torch.Generator().manual_seed(seed)

    # Per-group target acceptance patterns (last row b = B-1 is padded!)
    # Covers exact acc = 0, 1, ..., k, forced acceptance, and padded row (acc = 0, pos = 0)
    per_group = []
    live_counts = []
    for dp_g in range(dp):
        y = torch.randint(0, V, (B, L), generator=g, dtype=I32)
        drafts = torch.zeros(B, k, dtype=I32)
        ndrafts = torch.full((B,), k, dtype=I64)
        acc_force = torch.full((B,), -1, dtype=I64)
        positions = torch.zeros(B * L, dtype=I64)
        # Per-shard local block tables (consistent across TP ranks sharing the same kv_shard)
        lbt_by_shard = [torch.full((B * L, NLB), QS.SINK_BLOCK, dtype=I32) for _ in range(QS.KV_SHARDS)]

        n_real = B - 1  # b = B - 1 is padded
        live_counts.append(n_real)
        want_accs = [(b + dp_g) % L for b in range(n_real)]
        for b in range(n_real):
            a = want_accs[b]
            for j in range(k):
                if j < a:
                    drafts[b, j] = y[b, j]
                else:
                    drafts[b, j] = (y[b, j] + 1) % V
            # Exercise forced acceptance on b == 4 (overrides exact match with forced count)
            if b == 4:
                drafts[b] = y[b, :k]  # exact would be k, force to 1 (dp 0) or 0 (dp 1)
                acc_force[b] = 1 if dp_g == 0 else 0
            p0 = step_pos[dp_g][b]
            for j in range(L):
                positions[b * L + j] = p0 + j
            # Unique active tail blocks per request (2..39) at the exact decode columns + random prefix blocks (40..)
            col0 = p0 // QS.TOK_PER_SB
            n_blks = min(NLB, col0 + 3)
            tail0 = 2 + dp_g * 16 + b * 2
            for s in range(QS.KV_SHARDS):
                blks = torch.randint(40, num_blocks, (n_blks,), generator=g, dtype=I32)
                if col0 < n_blks:
                    blks[col0] = tail0
                if col0 + 1 < n_blks:
                    blks[col0 + 1] = tail0 + 1
                for j in range(L):
                    lbt_by_shard[s][b * L + j, :n_blks] = blks
        # Padded request b = B - 1: pos = 0, ndrafts = 0, lbt = all SINK_BLOCK
        ndrafts[B - 1] = 0
        drafts[B - 1] = 0

        h_verify = (torch.randn(B * L, HC * H, generator=g) * 0.4).to(BF16)
        per_group.append({
            "next_ids.local": y.reshape(-1),
            "L0.out": h_verify,
            "drafts": drafts,
            "ndrafts": ndrafts,
            "acc_force": acc_force,
            "positions": positions,
            "lbt_by_shard": lbt_by_shard,
        })
    return per_group, live_counts


def _run_mtp_chain_8ranks(ecfg, cfg, stages, per_rank_w, caches, per_group, live_counts, rope_tab, C: int, B: int,
                          L: int, monkeypatch, spy_rows: dict | None = None):
    """Execute `stages` starting at `chain.accept` concurrently on 8 simulated ranks, returning `(envs, caches)`."""
    coll = _CpuCollectives(world=ecfg.world, tp=ecfg.tp, kv_shards=ecfg.kv_shards)
    monkeypatch.setattr(prog, "_all_reduce", coll.all_reduce)
    monkeypatch.setattr(prog, "_all_gather", coll.all_gather)
    monkeypatch.setattr(prog, "_reduce_scatter", coll.reduce_scatter)

    idx_acc = next(i for i, s in enumerate(stages) if s.name == "chain.accept")
    mtp_stages = stages[idx_acc:]
    lay = prog.layout_of(ecfg)
    moe_live_full = prog.moe_live_rows(lay, [n * L for n in live_counts], B * L)
    chain_moe_live = prog.moe_live_rows(lay, live_counts, B)
    NL = C // (Q.RATIO * ecfg.kv_shards)

    def _run_rank(r: int):
        coll.tls.rank = r
        dp_g = r // ecfg.tp
        tp_r = r % ecfg.tp
        s = r % ecfg.kv_shards
        gd = per_group[dp_g]
        env = dict(per_rank_w[r])
        env.update({
            "next_ids.local": gd["next_ids.local"].clone(),
            "L0.out": gd["L0.out"].clone(),
            "drafts": gd["drafts"].clone(),
            "ndrafts": gd["ndrafts"].clone(),
            "acc_force": gd["acc_force"].clone(),
            "positions": gd["positions"].clone(),
            "block_tables": gd["lbt_by_shard"][s].clone(),
            "rope_tab": rope_tab,
            "kv_shard": torch.tensor([s], dtype=I64),
            "tp_rank": torch.tensor([tp_r], dtype=I64),
            "qsa_gid": QS.gid_table(NL, s),
            "moe_live": moe_live_full,
            "chain.moe_live": chain_moe_live,
            "qsa_cache.Lmtp": caches[r],
        })
        if "comp_slots" in gd:
            env["comp_slots"] = gd["comp_slots"].clone()
        for st in mtp_stages:
            st.fn(env)
            if spy_rows is not None and r == 0:
                if st.name in ("Lmtp.qsa_front_write", "Lmtp.qsa_front", "Lmtp.qsa_back", "Lmtp.mlp_mix",
                               "Lmtp.moe", "mtp.next_ids.lm_head"):
                    key = st.writes[0]
                    spy_rows[st.name] = int(env[key].shape[0])
        return env

    with ThreadPoolExecutor(max_workers=ecfg.world) as pool:
        futs = [pool.submit(_run_rank, r) for r in range(ecfg.world)]
        envs = [f.result() for f in futs]
    return envs


# ============================================================================================= Test 1: structure & env
def test_mtp_p1_compact_env_toggle_and_stage_structure(monkeypatch):
    """Env toggle, stage closure, zero pass-through at block_front, B03 tags, B05 safety, and clean fallbacks."""
    from merlin.serving.qwen3_8_flash_next.neuron.tests.test_decode_chain import CHAIN_INPUTS, _free, _moe_tag, _weights

    cfg, _ = pd_geometry.text_config(None)
    w = _weights(cfg)

    # Env toggle parsing
    assert prog.mtp_p1_compact_enabled({}) is True
    assert prog.mtp_p1_compact_enabled({prog.MTP_P1_COMPACT_ENV: "1"}) is True
    for off in ("0", "false", "no", "off", " FALSE "):
        assert prog.mtp_p1_compact_enabled({prog.MTP_P1_COMPACT_ENV: off}) is False

    for prof_name, k in (
        ("PD_DECODE_8C_B16_V2G_K2_FP8KV_LA", 2),
        ("PD_DECODE_8C_B16_V2G_K3_FP8KV_LA", 3),
        ("PD_DECODE_8C_B24_V2G_K3_FP8KV_LA", 3),
    ):
        ecfg = EngineConfig(**PROFILES[prof_name].engine_kwargs())
        L = k + 1
        monkeypatch.delenv(prog.MTP_P1_COMPACT_ENV, raising=False)
        st_on = prog.build_chain_stages(ecfg, cfg, w, L)
        monkeypatch.setenv(prog.MTP_P1_COMPACT_ENV, "0")
        st_off = prog.build_chain_stages(ecfg, cfg, w, L)
        monkeypatch.delenv(prog.MTP_P1_COMPACT_ENV, raising=False)

        by_on = {s.name: s for s in st_on}
        by_off = {s.name: s for s in st_off}

        # Pass-1 compaction stages present when ON, absent when OFF
        assert "Lmtp.qsa_front_write" in by_on and "p1.chain.compact" in by_on
        assert "Lmtp.qsa_front_write" not in by_off and "p1.chain.compact" not in by_off
        want_front_reads = (
            "Lmtp.q_idx_c", "qsa_cache.Lmtp", "p1.positions", "p1.block_tables", "kv_shard", "qsa_gid",
        ) + (("comp_slots",) if FPD.comp_slot_enabled(ecfg) else ())
        assert by_on["Lmtp.qsa_front"].reads == want_front_reads
        assert by_on["Lmtp.qsa_front"].writes == ("Lmtp.groups", "Lmtp.valid")
        assert "p1.positions" in by_on["Lmtp.qsa_back"].reads and "p1.block_tables" in by_on["Lmtp.qsa_back"].reads
        assert "p1.mtp.s0" in by_on["Lmtp.mlp_mix"].reads and "p1.Lmtp.ainj" in by_on["Lmtp.mlp_mix"].reads
        assert "chain.moe_live" in by_on["Lmtp.moe"].reads and "moe_live" not in by_on["Lmtp.moe"].reads
        assert "moe_live" in by_off["Lmtp.moe"].reads

        # Passes 2..k untouched
        for p in range(2, k + 1):
            assert f"p{p}.Lmtp.qsa_front_write" not in by_on
            assert f"p{p}.Lmtp.qsa_front" in by_on
            assert by_on[f"p{p}.Lmtp.qsa_front"].writes == (f"p{p}.Lmtp.q", f"p{p}.Lmtp.gate",
                                                            f"p{p}.Lmtp.groups", f"p{p}.Lmtp.valid")

        # Unique stage names, unique writes, closure over CHAIN_INPUTS
        names = [s.name for s in st_on]
        writes = [x for s in st_on for x in s.writes]
        assert len(names) == len(set(names)) and len(writes) == len(set(writes))
        assert CHAIN_INPUTS <= _free(st_on)

        # Region groupings across every granularity
        blk_on = prog.group_regions(st_on, "block", ("chain.out",))
        blk_off = prog.group_regions(st_off, "block", ("chain.out",))
        assert len(blk_on) == len(blk_off), (prof_name, len(blk_on), len(blk_off))
        # In `block`, qsa_front_write + p1.chain.compact + qsa_front stay in the SAME region
        r_p1f = next(r for r in blk_on if any(s.name == "Lmtp.qsa_front" for s in r.stages))
        p1f_names = [s.name for s in r_p1f.stages]
        assert "Lmtp.qsa_front_write" in p1f_names and "p1.chain.compact" in p1f_names

        # In `block_front` (used for padded B=10/12), Lmtp.qsa_front has ZERO pass-through tensors
        bf_on = prog.group_regions(st_on, "block_front", ("chain.out",))
        r_bf_qsa = next(r for r in bf_on if [s.name for s in r.stages] == ["Lmtp.qsa_front"])
        assert not (set(r_bf_qsa.inputs) & set(r_bf_qsa.outputs)), (r_bf_qsa.inputs, r_bf_qsa.outputs)
        assert r_bf_qsa.outputs == ("Lmtp.groups", "Lmtp.valid")

        # Producer-before-consumer + B03 tag uniqueness across all granularities
        tags = {s.name: _moe_tag(s.fn) for s in st_on if s.kind == "moe_block"}
        assert tags["Lmtp.moe"] == "m1"
        for p in range(2, k + 1):
            assert tags[f"p{p}.Lmtp.moe"] == f"m{p}"
        for gran in ("step", "block", "block_front", "layer", "mixer", "op"):
            regs = prog.group_regions(st_on, gran, ("chain.out",))
            produced = set()
            for r in regs:
                assert not (set(r.inputs) & (set(writes) - produced)), (prof_name, gran, r.name)
                produced.update(r.outputs)
                if gran != "step":
                    r_tags = [tags[s.name] for s in r.stages if s.name in tags]
                    assert len(r_tags) == len(set(r_tags)), (prof_name, gran, r.name, r_tags)
        assert all(t in MF.V2_TAGS for t in tags.values())

    # Fallbacks: k=1 (L=2), kv_shards=1, and seq_parallel=True
    kw = PROFILES["PD_DECODE_8C"].engine_kwargs()
    ecfg_k1 = EngineConfig(**dict(
        kw,
        decode_chain="block",
        mtp_k=1,
        impls=dict(kw["impls"], qsa_decode_scores="torch", qsa_decode_select="torch", qsa_decode_attn="torch_sparse"),
    ))
    st_k1 = prog.build_chain_stages(ecfg_k1, cfg, w, 2)
    assert any(s.name == "p1.chain.compact" for s in st_k1)
    assert CHAIN_INPUTS <= _free(st_k1)

    ecfg_sp = EngineConfig(**dict(kw, decode_chain="block", mtp_k=2, tp_collective="reduce_scatter_all_gather"))
    st_sp = prog.build_chain_stages(ecfg_sp, cfg, w, 3)
    assert not any(s.name == "p1.chain.compact" for s in st_sp)

    ecfg_unsh = EngineConfig(
        world=8, tp=4, ep=8, dp_mode="split", kv_shards=1, kv_sink=False, mtp_k=2,
        decode_chain="block", impls=dict(DEFAULT_IMPLS, hc_mix="torch"),
    )
    st_unsh = prog.build_chain_stages(ecfg_unsh, cfg, w, 3)
    assert not any(s.name == "p1.chain.compact" for s in st_unsh)


# ============================================================================================= Test 2: bit-exact parity
@pytest.mark.parametrize("C,kv_dt,comp_dt,k", [
    (8192, FP8, FP8, 3),     # sparse + FP8 KV/comp + K=3 (target 200M regime!)
    (8192, BF16, BF16, 3),   # sparse + BF16 KV/comp + K=3
    (8192, FP8, FP8, 2),     # sparse + FP8 KV/comp + K=2
    (1024, FP8, FP8, 3),     # dense regime (C <= 2048) + FP8 KV/comp + K=3
])
def test_mtp_p1_compact_bit_exact_sparse_and_dense_fp8_bf16(monkeypatch, C, kv_dt, comp_dt, k):
    """End-to-end 8-rank execution of `build_chain_stages` MTP passes: `compact=1` matches `compact=0` BIT-FOR-BIT
    on `chain.out`, `Lmtp.out`, and all 4 `qsa_cache.Lmtp` pools while executing post-write Pass 1 on B rows."""
    saved = (QS.KV_SHARDS, QS.TOK_PER_SB, QS.SINK_BLOCK)
    try:
        QS.configure(2, sink=True)
        cfg = _tiny_cfg()
        ecfg = _tiny_ecfg(k, kv_dtype="fp8" if kv_dt == FP8 else "bf16",
                          comp_dtype="fp8" if comp_dt == FP8 else "bf16")
        w_skel = {"layers": {0: {"kind": "qsa"}}, "mtp": {"kind": "qsa"}}
        B, L = 8, k + 1
        num_blocks = 260
        ring = Q.ring_width(k)
        rope_tab = Q.make_rope_table(C + 64)
        per_rank_w = _make_rank_weights(seed=101 + k + C)
        caches0 = _make_initial_caches(num_blocks, kv_dt, comp_dt, ring, seed=202 + k + C)

        # Cover all 4 group-boundary offsets pos % 4 in {0, 1, 2, 3}, including > 2048 in sparse mode
        base = 2100 if C >= 8192 else 200
        step_pos = [
            [400, 401, 402, 403, base + 11, base + 400, base + 402, 0],
            [403, 402, 401, 400, base + 10, base + 399, base + 401, 0],
        ]
        per_group, live_counts = _make_step_inputs(B, k, C, num_blocks, step_pos, seed=303 + k + C)

        monkeypatch.setenv(prog.MTP_P1_COMPACT_ENV, "1")
        st_on = prog.build_chain_stages(ecfg, cfg, w_skel, L)
        monkeypatch.setenv(prog.MTP_P1_COMPACT_ENV, "0")
        st_off = prog.build_chain_stages(ecfg, cfg, w_skel, L)
        monkeypatch.delenv(prog.MTP_P1_COMPACT_ENV, raising=False)

        c_on, c_off = _clone_caches(caches0), _clone_caches(caches0)
        spy_on, spy_off = {}, {}
        envs_on = _run_mtp_chain_8ranks(ecfg, cfg, st_on, per_rank_w, c_on, per_group, live_counts, rope_tab, C, B, L,
                                        monkeypatch, spy_rows=spy_on)
        envs_off = _run_mtp_chain_8ranks(ecfg, cfg, st_off, per_rank_w, c_off, per_group, live_counts, rope_tab, C, B,
                                         L, monkeypatch, spy_rows=spy_off)

        # Row-count check: write runs on B*L, everything after p1.chain.compact runs on B (MoE on dp*B)
        assert spy_on["Lmtp.qsa_front_write"] == B * L
        assert spy_on["Lmtp.qsa_front"] == B
        assert spy_on["Lmtp.qsa_back"] == B
        assert spy_on["Lmtp.mlp_mix"] == B
        assert spy_on["Lmtp.moe"] == (ecfg.world // ecfg.tp) * B
        assert spy_on["mtp.next_ids.lm_head"] == B
        assert spy_off["Lmtp.qsa_front"] == B * L
        assert spy_off["Lmtp.moe"] == (ecfg.world // ecfg.tp) * B * L

        # Bit-for-bit parity on EVERY rank: chain.out, Lmtp.out, and ALL 4 Lmtp cache pools (k, v, raw, comp)
        for r in range(ecfg.world):
            assert torch.equal(envs_on[r]["chain.out"], envs_off[r]["chain.out"]), (r, C, k)
            acc = envs_on[r]["chain.acc"]
            sel = torch.arange(B, dtype=I64) * L + acc
            assert torch.equal(envs_on[r]["Lmtp.groups"], envs_off[r]["Lmtp.groups"].index_select(0, sel))
            assert torch.equal(envs_on[r]["Lmtp.valid"], envs_off[r]["Lmtp.valid"].index_select(0, sel))
            assert torch.equal(envs_on[r]["Lmtp.out"], envs_off[r]["Lmtp.out"].index_select(0, sel))
            for pname in ("k", "v", "raw", "comp"):
                a, b_t = c_on[r][pname], c_off[r][pname]
                if a.dtype == FP8:
                    assert torch.equal(a.view(torch.uint8), b_t.view(torch.uint8)), (r, pname)
                else:
                    assert torch.equal(a, b_t), (r, pname)
            # NULL block (0) stays untouched zero on both paths (kv_sink hygiene)
            for pname in ("k", "v", "raw", "comp"):
                assert not bool(c_on[r][pname][0].to(F32).any()), (r, pname)
    finally:
        QS.KV_SHARDS, QS.TOK_PER_SB, QS.SINK_BLOCK = saved


# ============================================================================================= Test 3: multi-step
def test_mtp_p1_compact_multistep_chained_cache_parity(monkeypatch):
    """3 consecutive MTP decode steps (sparse C=8192, FP8 KV+comp, K=3): step t+1 advances positions by acc+1,
    overwriting step t's rejected draft slots and reading newly completed `comp` groups -> bit-exact every step."""
    saved = (QS.KV_SHARDS, QS.TOK_PER_SB, QS.SINK_BLOCK)
    try:
        QS.configure(2, sink=True)
        cfg = _tiny_cfg()
        k, B, C = 3, 8, 8192
        L = k + 1
        ecfg = _tiny_ecfg(k, kv_dtype="fp8", comp_dtype="fp8")
        w_skel = {"layers": {0: {"kind": "qsa"}}, "mtp": {"kind": "qsa"}}
        num_blocks = 260
        ring = Q.ring_width(k)
        rope_tab = Q.make_rope_table(C + 64)
        per_rank_w = _make_rank_weights(seed=777)
        caches0 = _make_initial_caches(num_blocks, FP8, FP8, ring, seed=888)
        c_on, c_off = _clone_caches(caches0), _clone_caches(caches0)

        monkeypatch.setenv(prog.MTP_P1_COMPACT_ENV, "1")
        st_on = prog.build_chain_stages(ecfg, cfg, w_skel, L)
        monkeypatch.setenv(prog.MTP_P1_COMPACT_ENV, "0")
        st_off = prog.build_chain_stages(ecfg, cfg, w_skel, L)
        monkeypatch.delenv(prog.MTP_P1_COMPACT_ENV, raising=False)

        step_pos = [
            [2200, 2201, 2202, 2203, 2500, 2501, 2502, 0],
            [2303, 2302, 2301, 2300, 2602, 2601, 2600, 0],
        ]
        # Reuse the same per-request block tables across all 3 steps so step t+1 reads step t's written blocks!
        base_group, live_counts = _make_step_inputs(B, k, C, num_blocks, step_pos, seed=900)
        fixed_lbt = [g["lbt_by_shard"] for g in base_group]

        for step in range(3):
            per_group, live_counts = _make_step_inputs(B, k, C, num_blocks, step_pos, seed=900 + step * 17)
            for dp_g in range(2):
                per_group[dp_g]["lbt_by_shard"] = fixed_lbt[dp_g]

            envs_on = _run_mtp_chain_8ranks(ecfg, cfg, st_on, per_rank_w, c_on, per_group, live_counts, rope_tab, C,
                                            B, L, monkeypatch)
            envs_off = _run_mtp_chain_8ranks(ecfg, cfg, st_off, per_rank_w, c_off, per_group, live_counts, rope_tab, C,
                                             B, L, monkeypatch)
            for r in range(ecfg.world):
                assert torch.equal(envs_on[r]["chain.out"], envs_off[r]["chain.out"]), (step, r)
                for pname in ("k", "v", "raw", "comp"):
                    a, b_t = c_on[r][pname], c_off[r][pname]
                    if a.dtype == FP8:
                        assert torch.equal(a.view(torch.uint8), b_t.view(torch.uint8)), (step, r, pname)
                    else:
                        assert torch.equal(a, b_t), (step, r, pname)

            # Advance real request positions by acc[b] + 1 for the next step
            for dp_g in range(2):
                acc_g = envs_on[dp_g * ecfg.tp]["chain.acc"].tolist()
                for b in range(B - 1):
                    step_pos[dp_g][b] += int(acc_g[b]) + 1
    finally:
        QS.KV_SHARDS, QS.TOK_PER_SB, QS.SINK_BLOCK = saved


# ============================================================================================= Test 4: fused_pd L=1
def test_mtp_p1_compact_fused_pd_front_l1_dispatch(monkeypatch):
    """With `qsa_decode_scores="fused_pd"`, compacted Pass 1 dispatches `qsa_dec_front_l1` at R=B (not `l4` at R=B*L)
    and matches uncompacted Pass 1 BIT-FOR-BIT on `chain.out` and `qsa_cache.Lmtp`."""
    saved = (QS.KV_SHARDS, QS.TOK_PER_SB, QS.SINK_BLOCK)
    kf_calls: list[tuple[str, int]] = []
    ks_calls: list[int] = []
    lock = threading.Lock()

    def _masked_host(q_idx, comp, lbt, positions, gid):
        R = q_idx.shape[0]
        NL = lbt.shape[-1] * QS.GPB
        ctx = Q.gather_context(comp, lbt.clamp(0, comp.shape[0] - 1).long())
        sc = Q.indexer_scores(q_idx[:, None], ctx)
        return QS._mask4(sc, positions.view(R, 1), gid[:NL])

    class _KFStandin:
        def __init__(self, name: str):
            self.name = name

        def __getitem__(self, _prog):
            def run(q_idx, comp, lbt, gid_tab, pos):
                R = q_idx.shape[0]
                with lock:
                    kf_calls.append((self.name, R))
                masked = _masked_host(q_idx, comp, lbt, pos, gid_tab)
                lv, li = QS._topk_stable_vi32(masked, QS.K_SEL)
                shard = int(gid_tab[0].item()) // QS.GPB
                return torch.stack([lv[:, 0], FPD.lgid_of(li[:, 0], shard)], dim=0)
            return run

    class _KSStandin:
        def __getitem__(self, _prog):
            def run(cand, cand_all, pos, gid_tab):
                R = cand.shape[1]
                with lock:
                    ks_calls.append(R)
                shard = int(gid_tab[0].item()) // QS.GPB
                s32 = torch.tensor([shard], dtype=I32)
                lv, lgid = cand[0].unsqueeze(1), cand[1].unsqueeze(1)
                ca = cand_all.view(QS.KV_SHARDS, 2, R, QS.K_SEL)
                cv = ca[:, 0].permute(1, 0, 2).reshape(R, 1, -1)
                cg = ca[:, 1].permute(1, 0, 2).reshape(R, 1, -1)
                thr, on, g_star = QS.count_threshold(cv, cg, QS._gid_bits(1024))
                gvalid = (lv > thr) | ((lv == thr) & on & (lgid <= g_star))
                li = FPD.local_of(lgid)
                p1 = pos.view(R, 1).to(I32) + 1
                og = torch.bitwise_right_shift(p1, 2)
                sh = QS.KV_SHARDS.bit_length() - 1
                og_local = torch.bitwise_and(torch.bitwise_right_shift(og, sh), -QS.GPB) + torch.bitwise_and(
                    og, QS.GPB - 1)
                own = torch.bitwise_and(torch.bitwise_right_shift(og, 3), QS.KV_SHARDS - 1) == s32.view(1, 1)
                tail = torch.where(own, torch.bitwise_and(p1, Q.RATIO - 1), 0)
                groups = torch.cat([torch.where(gvalid, li, 0), og_local[..., None]], dim=-1)
                lim = torch.cat([gvalid.to(I32) * Q.RATIO, tail[..., None]], dim=-1)
                slot = torch.arange(Q.RATIO, dtype=I32)
                vmask = (slot < lim[..., None]).reshape(R, -1)  # bool for torch attention (~mask)
                return groups[:, 0], vmask
            return run

    try:
        QS.configure(2, sink=True)
        FPD.configure_rows((4, 8), 4)
        fake_kernels = {
            n: (_KSStandin() if n.startswith("qsa_dec_count_emit") else _KFStandin(n))
            for n in FPD.ENTRIES
        }
        monkeypatch.setattr(FPD, "_KERNELS", fake_kernels)
        monkeypatch.setattr(QS, "attention_nki", QS.attention)
        monkeypatch.setenv("FLASHNEXT_QSA_DEC_BACK_NKI", "off")
        monkeypatch.setenv(FPD.COMP_SLOT_ENV, "0")  # paged FPD stand-in; F3 comp_slot dispatch tested in test_f3_comp_slot.py

        cfg = _tiny_cfg()
        k, B, C = 3, 8, 8192
        L = k + 1
        ecfg = _tiny_ecfg(k, scores_impl="fused_pd", kv_dtype="fp8", comp_dtype="fp8")
        w_skel = {"layers": {0: {"kind": "qsa"}}, "mtp": {"kind": "qsa"}}
        num_blocks = 260
        ring = Q.ring_width(k)
        rope_tab = Q.make_rope_table(C + 64)
        per_rank_w = _make_rank_weights(seed=555)
        caches0 = _make_initial_caches(num_blocks, FP8, FP8, ring, seed=666)
        step_pos = [
            [400, 401, 402, 403, 2111, 2500, 2502, 0],
            [403, 402, 401, 400, 2110, 2499, 2501, 0],
        ]
        per_group, live_counts = _make_step_inputs(B, k, C, num_blocks, step_pos, seed=777)

        monkeypatch.setenv(prog.MTP_P1_COMPACT_ENV, "1")
        st_on = prog.build_chain_stages(ecfg, cfg, w_skel, L)
        monkeypatch.setenv(prog.MTP_P1_COMPACT_ENV, "0")
        st_off = prog.build_chain_stages(ecfg, cfg, w_skel, L)
        monkeypatch.delenv(prog.MTP_P1_COMPACT_ENV, raising=False)

        c_on, c_off = _clone_caches(caches0), _clone_caches(caches0)
        kf_calls.clear()
        ks_calls.clear()
        envs_on = _run_mtp_chain_8ranks(ecfg, cfg, st_on, per_rank_w, c_on, per_group, live_counts, rope_tab, C, B, L,
                                        monkeypatch)
        # Compacted: ALL 3 MTP passes x 8 ranks = 24 calls of L=1 front at R=8 (ZERO L=4 calls!)
        kf_l1 = FPD.select_kf_kernel_name(1)
        kf_l4 = FPD.select_kf_kernel_name(L)
        assert len(kf_calls) == 3 * ecfg.world
        assert all(call == (kf_l1, B) for call in kf_calls), set(kf_calls)
        assert ks_calls == [B] * (3 * ecfg.world)

        kf_calls.clear()
        ks_calls.clear()
        envs_off = _run_mtp_chain_8ranks(ecfg, cfg, st_off, per_rank_w, c_off, per_group, live_counts, rope_tab, C, B,
                                         L, monkeypatch)
        # Uncompacted: Pass 1 calls L=4 front at R=32 (8 ranks), Passes 2 & 3 call L=1 at R=8 (16 calls)
        assert kf_calls.count((kf_l4, B * L)) == ecfg.world
        assert kf_calls.count((kf_l1, B)) == 2 * ecfg.world
        assert ks_calls.count(B * L) == ecfg.world and ks_calls.count(B) == 2 * ecfg.world

        for r in range(ecfg.world):
            assert torch.equal(envs_on[r]["chain.out"], envs_off[r]["chain.out"]), r
            for pname in ("k", "v", "raw", "comp"):
                a, b_t = c_on[r][pname], c_off[r][pname]
                if a.dtype == FP8:
                    assert torch.equal(a.view(torch.uint8), b_t.view(torch.uint8)), (r, pname)
                else:
                    assert torch.equal(a, b_t), (r, pname)
    finally:
        FPD.configure_rows((), None)
        QS.KV_SHARDS, QS.TOK_PER_SB, QS.SINK_BLOCK = saved


# ============================================================================================= Test 5: pd_geometry
@pytest.mark.parametrize("prof_name", [
    "AGENTX_PD16",
    "AGENTX_PD16_200M_B16_K2",
    "AGENTX_PD16_200M_B16_K3",
    "AGENTX_PD16_200M_B24_K2",
    "AGENTX_PD16_200M_B24_K3",
])
def test_mtp_p1_compact_pd_geometry_all_profiles(monkeypatch, prof_name):
    """All served P/D deployment profiles pass `pd_geometry.check` with 0 diffs and 0 program errors."""
    monkeypatch.delenv(prog.MTP_P1_COMPACT_ENV, raising=False)
    rep = pd_geometry.check(prof_name)
    assert rep["status"] == "pass" and rep["diff"] == [], rep
    assert all(p["errors"] == 0 for p in rep["programs"].values()), rep
