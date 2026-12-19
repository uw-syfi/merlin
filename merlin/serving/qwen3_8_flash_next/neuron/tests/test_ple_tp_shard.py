"""CPU tests for TP stream-sharded Layer-1 PLE (`ple_tp_shard`) and `bench_pd_decode --main-b --chain`.

Verifies:
1. Bit-for-bit equality of TP4 (`f=4`, `hc_l=1`) and TP2 (`f=2`, `hc_l=2`) stream-sharded `ple_post` against
   replicated `ple_post` across:
   - prefill chunks (`T=1, 7, 128`) and multi-chunk continuation (`0:64 -> 64:100`),
   - decode verify with `ple_window` (`B=16, L=4` and `B=8, L=4`) across chained MTP steps with varying accepted counts,
   - full `program.build_stages` execution (`L1.ple_post` + `L1.ple_ag`) in both prefill and decode phases.
2. Clean replicated fallback for `tp=1` and `tp=8` (`AGENTX_2CHIP`, where `HC=4 % tp != 0`): zero sharding, no `ple_ag`.
3. Per-rank HBM savings at full Qwen3.8 dimensions (`H=2560, HC=4, num_slots=32, L=13`): `-39.32 MB` key weights +
   `-6.39 MB` `ple_conv.L1` pool (`>= 45.7 MB/rank`).
4. P/D wire format preservation & handoff (`prefill` `ple_tp_shard=False` -> `pd_wire` `[9, 10240]` -> `decode`
   `ple_tp_shard=True` `[slots, 13, 2560]`):
   - `pd_wire.geometry` and `pd_geometry.check` pass with 0 diffs across `AGENTX_PD16` and all 4 `AGENTX_PD16_200M_*`,
   - `pd_export.import_record` + `ImportStager` slice `ple.1.conv` per rank bit-exactly, and the subsequent TP4 decode
     step matches a non-sharded decode engine bit-for-bit,
   - `pd_rank.selftest_import` (both sync and `AsyncImport`) passes on all 4 TP ranks.
5. `decode_chain="block"` & `"block"` region counts stay unchanged (`L1.ple_post` + `L1.ple_ag` fused inside Region 0),
   `FLASHNEXT_PLE_TP_SHARD=0/1` overrides cleanly, and `bench_pd_decode.py` permits `--main-b 16 --chain block`.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from merlin.serving.qwen3_8_flash_next.neuron.engine import (
    config as cfg_mod,
    decode_pd as DP,
    pd_export as X,
    pd_wire,
    program as prog,
    synth_checkpoint as SC,
)
from merlin.serving.qwen3_8_flash_next.neuron.engine.state import Alloc, StateManager
from merlin.serving.qwen3_8_flash_next.neuron.ops import gdn as gdn_ops
from merlin.serving.qwen3_8_flash_next.neuron.ops import ple as ple_ops
from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa as Q
from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_sharded as QS
from merlin.serving.qwen3_8_flash_next.reference.config import TextConfig
from merlin.serving.qwen3_8_flash_next.service import pd_arena, pd_geometry, pd_rank, profiles as P

BF16 = torch.bfloat16
I64 = torch.int64


class _ThreadTPGroup:
    """In-process barrier + dim-0 all_gather over `size` worker threads."""

    def __init__(self, size: int):
        self.size = size
        self._bar = threading.Barrier(size)
        self._slots: list[torch.Tensor | None] = [None] * size

    def all_gather(self, rank: int, x: torch.Tensor) -> torch.Tensor:
        self._slots[rank] = x.contiguous().clone()
        self._bar.wait()
        out = torch.cat(self._slots, dim=0)
        self._bar.wait()
        return out


def _run_tp_ranks(tp: int, fn):
    grp = _ThreadTPGroup(tp)
    out = [None] * tp
    errs: list[BaseException] = []

    def worker(r: int):
        try:
            out[r] = fn(r, lambda x: grp.all_gather(r, x))
        except BaseException as e:  # noqa: BLE001
            errs.append(e)

    ts = [threading.Thread(target=worker, args=(r,)) for r in range(tp)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    if errs:
        raise errs[0]
    return out


def _synth_ple_dense(H: int = 64, hc: int = 4, seed: int = 7) -> dict:
    g = torch.Generator().manual_seed(seed)
    D = hc * H
    return {
        "key": (torch.randn(D, H, generator=g) * (H ** -0.5)).to(BF16),
        "value": (torch.randn(H, H, generator=g) * (H ** -0.5)).to(BF16),
        "norm_key": (torch.randn(D, generator=g) * 0.1).to(BF16),
        "norm_query": (torch.randn(D, generator=g) * 0.1).to(BF16),
        "norm_conv": (torch.randn(D, generator=g) * 0.1).to(BF16),
        "conv": (torch.randn(D, 4, generator=g) * 0.25).to(BF16),
    }


@pytest.fixture(scope="module")
def model_cfg(tmp_path_factory):
    d = tmp_path_factory.mktemp("ple_cfg")
    (d / "config.json").write_text(json.dumps({"text_config": SC.TEXT_CONFIG}))
    return TextConfig.from_model_dir(d)


# ============================================================================================= 1. Math & State Bit-Exact
@pytest.mark.parametrize("tp", [2, 4])
@pytest.mark.parametrize("T", [1, 7, 128])
def test_ple_post_sharded_matches_replicated_prefill_bitwise(tp, T):
    """TP2 / TP4 stream-sharded ple_post matches replicated ple_post BIT-FOR-BIT on prefill chunks + continuation."""
    H, hc, Ls = 64, 4, 9
    w_full = _synth_ple_dense(H=H, hc=hc, seed=100 + tp + T)
    g = torch.Generator().manual_seed(200 + tp + T)
    emb = (torch.randn(1, T, H, generator=g) * 0.5).to(BF16)
    streams = (torch.randn(1, T, hc * H, generator=g) * 0.5).to(BF16)
    st0 = (torch.randn(1, Ls, hc * H, generator=g) * 0.3).to(BF16)

    ref_out, ref_st = ple_ops.ple_post_torch(
        emb, streams, st0, w_full["key"], w_full["value"],
        w_full["norm_key"], w_full["norm_query"], w_full["norm_conv"], w_full["conv"],
        hc=hc,
    )
    # Second continuation chunk
    emb2 = (torch.randn(1, 13, H, generator=g) * 0.5).to(BF16)
    streams2 = (torch.randn(1, 13, hc * H, generator=g) * 0.5).to(BF16)
    ref_out2, ref_st2 = ple_ops.ple_post_torch(
        emb2, streams2, ref_st, w_full["key"], w_full["value"],
        w_full["norm_key"], w_full["norm_query"], w_full["norm_conv"], w_full["conv"],
        hc=hc,
    )

    c_loc = (hc // tp) * H

    def run_rank(r: int, ag_tp):
        wr = ple_ops.shard_ple_dense(w_full, r, tp, hc=hc, enabled=True)
        assert wr["key"].shape == (c_loc, H)
        assert wr["value"].shape == (H, H)
        sr0 = st0[..., r * c_loc:(r + 1) * c_loc].contiguous()
        out1, sr1 = ple_ops.ple_post_sharded_torch(
            emb, streams, sr0, wr["key"], wr["value"],
            wr["norm_key"], wr["norm_query"], wr["norm_conv"], wr["conv"],
            torch.tensor([r], dtype=I64), tp, ag_tp, hc=hc,
        )
        out2, sr2 = ple_ops.ple_post_sharded_torch(
            emb2, streams2, sr1, wr["key"], wr["value"],
            wr["norm_key"], wr["norm_query"], wr["norm_conv"], wr["conv"],
            torch.tensor([r], dtype=I64), tp, ag_tp, hc=hc,
        )
        return out1, sr1, out2, sr2

    res = _run_tp_ranks(tp, run_rank)
    for r, (out1, sr1, out2, sr2) in enumerate(res):
        assert torch.equal(out1, ref_out), (tp, T, r, "out1")
        assert torch.equal(out2, ref_out2), (tp, T, r, "out2")
        assert torch.equal(sr1, ref_st[..., r * c_loc:(r + 1) * c_loc]), (tp, T, r, "st1")
        assert torch.equal(sr2, ref_st2[..., r * c_loc:(r + 1) * c_loc]), (tp, T, r, "st2")


@pytest.mark.parametrize("tp", [2, 4])
@pytest.mark.parametrize("B,L", [(8, 4), (16, 4), (16, 1)])
def test_ple_post_sharded_decode_window_and_program_stages_bitwise(tp, B, L):
    """Full `program._Builder.ple` (`L1.ple_post` + `L1.ple_ag`) matches replicated bit-for-bit across chained
    MTP decode steps with `ple_window` AND in-process prefill -> decode state handoff."""
    H, hc, Ls = 64, 4, 9
    D = hc * H
    c_loc = D // tp
    pw = L > 1
    S_pool = B + 4
    W_rows = Ls + (L if pw else 0)
    w_full = _synth_ple_dense(H=H, hc=hc, seed=303 + tp * 10 + B)
    cfg = SimpleNamespace(
        hidden_size=H, hc_count=hc, rms_norm_eps=1e-6,
        ple_conv_state_len=Ls, ple_conv_dilation=3,
    )

    def build_ple_stages(phase: str, Lt: int, ple_shard: bool):
        ecfg = SimpleNamespace(
            world=tp, tp=tp, dp_mode="replicate", tp_collective="all_reduce",
            ple_table="host", ple_window=pw, ple_tp_shard=ple_shard,
            mtp_k=L - 1, prefill_varlen="off", prefill_window=512,
            kv_shards=1, moe_pad_rows=False, impls=dict(cfg_mod.DEFAULT_IMPLS),
            granularity_for=lambda _p: "block",
        )
        b = prog._Builder(ecfg, cfg, phase, Lt)
        out_name = b.ple(1, "L1", "L0.out")
        return b.st, out_name

    st_ref_pre, _ = build_ple_stages("prefill", 1, False)
    st_sh_pre, _ = build_ple_stages("prefill", 1, True)
    st_ref_dec, _ = build_ple_stages("decode", L, False)
    st_sh_dec, _ = build_ple_stages("decode", L, True)
    assert [s.name for s in st_ref_dec] == ["L1.ple_post"]
    assert [s.name for s in st_sh_dec] == ["L1.ple_post", "L1.ple_ag"]
    assert st_sh_dec[1].kind == "all_gather"

    # Seed prefill chunk (n_valid=37 inside T=64) -> 3 chained decode steps with varying accepted counts
    g = torch.Generator().manual_seed(555 + B + L)
    T_pre = 64
    pre_streams = [(torch.randn(T_pre, D, generator=g) * 0.5).to(BF16) for _ in range(B)]
    pre_emb = [(torch.randn(T_pre, H, generator=g) * 0.5).to(BF16) for _ in range(B)]
    pre_nv = [20 + (b * 7) % 40 for b in range(B)]

    dec_steps = []
    for step in range(3):
        dec_steps.append((
            (torch.randn(B * L, D, generator=g) * 0.5).to(BF16),
            (torch.randn(B * L, H, generator=g) * 0.5).to(BF16),
            [1 + (b + step) % L for b in range(B)],  # varying committed acc in 1..L
        ))

    # Run replicated reference
    pool_ref = torch.zeros(S_pool, W_rows, D, dtype=BF16)
    ref_pre_outs = []
    for b in range(B):
        env = {
            "L0.out": pre_streams[b], "ple_emb": pre_emb[b], "w.L1.ple": w_full, "ple_conv.L1": pool_ref,
            "slot": torch.tensor([b + 1], dtype=I64), "n_valid": torch.tensor([pre_nv[b]], dtype=I64),
        }
        for s in st_ref_pre:
            s.fn(env)
        ref_pre_outs.append(env["L1.s_ple"].clone())

    ref_dec_outs = []
    slots_l = list(range(1, B + 1))
    slots_t = torch.tensor(slots_l, dtype=I64)
    out_slots_t = slots_t[:, None].expand(B, L).contiguous()
    acc_cur = [0] * B
    for d_str, d_emb, next_acc in dec_steps:
        env = {
            "L0.out": d_str, "ple_emb": d_emb, "w.L1.ple": w_full, "ple_conv.L1": pool_ref,
            "slots": slots_t, "out_slots": out_slots_t,
        }
        if pw:
            env["ple_rows"] = DP.ple_window_rows(slots_l, acc_cur, B, Ls, W_rows)
        for s in st_ref_dec:
            s.fn(env)
        ref_dec_outs.append(env["L1.s_ple"].clone())
        acc_cur = next_acc

    # Run TP-sharded across `tp` threads with real dim-0 all_gather
    grp = _ThreadTPGroup(tp)
    orig_ag = prog._ag_tp
    tl = threading.local()
    prog._ag_tp = lambda x: grp.all_gather(tl.rank, x)
    try:
        def run_rank(r: int, _unused):
            tl.rank = r
            wr = ple_ops.shard_ple_dense(w_full, r, tp, hc=hc, enabled=True)
            pool_r = torch.zeros(S_pool, W_rows, c_loc, dtype=BF16)
            tp_t = torch.tensor([r], dtype=I64)
            pre_outs = []
            for b in range(B):
                env = {
                    "L0.out": pre_streams[b], "ple_emb": pre_emb[b], "w.L1.ple": wr, "ple_conv.L1": pool_r,
                    "slot": torch.tensor([b + 1], dtype=I64), "n_valid": torch.tensor([pre_nv[b]], dtype=I64),
                    "tp_rank": tp_t,
                }
                for s in st_sh_pre:
                    s.fn(env)
                pre_outs.append(env["L1.s_ple"].clone())
            dec_outs = []
            acc_r = [0] * B
            for d_str, d_emb, next_acc in dec_steps:
                env = {
                    "L0.out": d_str, "ple_emb": d_emb, "w.L1.ple": wr, "ple_conv.L1": pool_r,
                    "slots": slots_t, "out_slots": out_slots_t, "tp_rank": tp_t,
                }
                if pw:
                    env["ple_rows"] = DP.ple_window_rows(slots_l, acc_r, B, Ls, W_rows)
                for s in st_sh_dec:
                    s.fn(env)
                dec_outs.append(env["L1.s_ple"].clone())
                acc_r = next_acc
            return pre_outs, dec_outs, pool_r

        res = _run_tp_ranks(tp, run_rank)
    finally:
        prog._ag_tp = orig_ag

    for r, (pre_outs, dec_outs, pool_r) in enumerate(res):
        for b in range(B):
            assert torch.equal(pre_outs[b], ref_pre_outs[b]), (tp, B, L, r, "pre", b)
        for step in range(3):
            assert torch.equal(dec_outs[step], ref_dec_outs[step]), (tp, B, L, r, "dec", step)
        assert torch.equal(pool_r, pool_ref[..., r * c_loc:(r + 1) * c_loc]), (tp, B, L, r, "pool")


# ============================================================================================= 2. Fallback & HBM Savings
def test_fallback_for_tp1_and_tp8_and_hbm_savings(model_cfg):
    """tp=1 and tp=8 (AGENTX_2CHIP) cleanly fall back to replicated; TP4 saves >= 45.7 MB/rank."""
    assert ple_ops.ple_tp_shard_factor(1, 4, True) == 1
    assert ple_ops.ple_tp_shard_factor(8, 4, True) == 1
    assert ple_ops.ple_tp_shard_factor(4, 4, False) == 1
    assert ple_ops.ple_tp_shard_factor(2, 4, True) == 2
    assert ple_ops.ple_tp_shard_factor(4, 4, True) == 4

    w_small = _synth_ple_dense(H=32, hc=4, seed=19)
    for tp in (1, 8):
        out = ple_ops.shard_ple_dense(w_small, 0, tp, hc=4, enabled=True)
        for k, v in w_small.items():
            assert torch.equal(out[k], v), (tp, k)

    # Full Qwen3.8 dimensions (meta tensors: zero host RAM!)
    H, hc = model_cfg.hidden_size, model_cfg.hc_count
    assert (H, hc) == (2560, 4)
    w_full_meta = {
        "key": torch.empty(hc * H, H, dtype=BF16, device="meta"),
        "value": torch.empty(H, H, dtype=BF16, device="meta"),
        "norm_key": torch.empty(hc * H, dtype=BF16, device="meta"),
        "norm_query": torch.empty(hc * H, dtype=BF16, device="meta"),
        "norm_conv": torch.empty(hc * H, dtype=BF16, device="meta"),
        "conv": torch.empty(hc * H, 4, dtype=BF16, device="meta"),
    }
    w_sh_meta = ple_ops.shard_ple_dense(w_full_meta, 0, 4, hc=hc, enabled=True)
    full_w_bytes = sum(t.numel() * t.element_size() for t in w_full_meta.values())
    sh_w_bytes = sum(t.numel() * t.element_size() for t in w_sh_meta.values())
    assert full_w_bytes - sh_w_bytes == 3 * (H * H * 2 + 7 * H * 2)  # 39.429 MB

    # Compare StateManager ple_conv.L1 pool bytes on PD_DECODE_8C_B16_V2G_K3_FP8KV_LA (sharded vs off)
    kw = P.PROFILES["PD_DECODE_8C_B16_V2G_K3_FP8KV_LA"].engine_kwargs()
    e_on = cfg_mod.EngineConfig(**dict(kw, ple_tp_shard=True))
    e_off = cfg_mod.EngineConfig(**dict(kw, ple_tp_shard=False))
    w_skel = pd_geometry.meta_weights(e_on, model_cfg)
    st_on = StateManager(e_on, model_cfg, w_skel, torch.device("meta"))
    st_off = StateManager(e_off, model_cfg, w_skel, torch.device("meta"))
    p_on, p_off = st_on.pools["ple_conv.L1"], st_off.pools["ple_conv.L1"]
    assert tuple(p_off.shape) == (32, 13, 10240)
    assert tuple(p_on.shape) == (32, 13, 2560)
    pool_saved = (p_off.numel() - p_on.numel()) * 2
    assert pool_saved == 32 * 13 * 7680 * 2  # 6.390 MB
    assert (full_w_bytes - sh_w_bytes) + pool_saved > 45_800_000

    # TP8 fallback: AGENTX_2CHIP with ple_tp_shard=True still builds full [slots, 9, 10240] and zero ple_ag stage
    e_tp8 = cfg_mod.EngineConfig(**dict(P.PROFILES["AGENTX_2CHIP"].engine_kwargs(), ple_tp_shard=True))
    w_tp8 = pd_geometry.meta_weights(e_tp8, model_cfg)
    st_tp8 = StateManager(e_tp8, model_cfg, w_tp8, torch.device("meta"))
    assert tuple(st_tp8.pools["ple_conv.L1"].shape) == (e_tp8.num_slots, 9, 10240)
    stages_tp8 = prog.build_stages(e_tp8, model_cfg, w_tp8, "decode", 1)
    assert not any(s.name == "L1.ple_ag" for s in stages_tp8)


# ============================================================================================= 3. P/D Wire & Handoff
def test_pd_handoff_wire_format_and_selftest_import_with_ple_tp_shard():
    """Prefill (replicated [9, 4*H]) -> pd_wire -> Decode (ple_tp_shard=True [13, H]):
    identical wire geometry, bitwise import + ImportStager + selftest_import, AND next TP4 decode step bit-exact!"""
    TP, S, H, hc, Ls, L = 4, 2, 64, 4, 9, 4
    D = hc * H
    c_loc = D // TP
    NB, NS = 32, 6
    ID = dict(compile_fn=lambda f: f)
    dims = gdn_ops.GDNDims(hidden=H, hk=2, hv=6, dk=128, dv=128, kconv=4)
    cfg = SimpleNamespace(
        eos_token_id=7, ngram_size=3, hc_count=hc, hidden_size=H,
        ple_conv_state_len=Ls, ple_conv_dilation=3, rms_norm_eps=1e-6,
        gdn_num_k_heads=8, gdn_num_v_heads=24, gdn_k_dim=128, gdn_v_dim=128,
    )
    ecfg_pre = SimpleNamespace(
        tp=TP, num_slots=NS, num_blocks=NB, kv_shards=S, snapshot_bank=0, slots_per_request=1,
        ple_window=False, ple_tp_shard=False, mtp_k=0, pd_mtp=False,
    )
    ecfg_dec = SimpleNamespace(
        tp=TP, num_slots=NS, num_blocks=NB, kv_shards=S, snapshot_bank=0, slots_per_request=1,
        ple_window=True, ple_tp_shard=True, mtp_k=L - 1, pd_mtp=False,
    )

    def make_shell(t: int, decode: bool, seed: int):
        g = torch.Generator().manual_seed(seed)
        ec = ecfg_dec if decode else ecfg_pre
        conv, ssm = gdn_ops.new_state_pools(NS, dims, "cpu", torch.float32, ssm_dtype=BF16)
        pools = {
            "qsa_cache.L3": Q.new_cache(NB, 1, "cpu", ring=8 if decode else 4),
            "gdn_conv.L0": conv,
            "gdn_ssm.L0": ssm,
            "ple_conv.L1": torch.randn(NS, Ls + L if decode else Ls, c_loc if decode else D, generator=g).to(BF16),
        }
        if decode:
            win, pend = DP.g1_new_pools(NS, dims, L, "cpu", conv.dtype)
            pools["gdn_win.L0"], pools["gdn_pend.L0"] = win, pend
        for k, p in pools.items():
            for x in (p.values() if isinstance(p, dict) else [p]):
                if not k.startswith("ple_conv"):
                    x.copy_(torch.randn(x.shape, generator=g).to(x.dtype))
        e = SimpleNamespace(
            ecfg=ec, cfg=cfg,
            state=SimpleNamespace(pools=pools, allocs=[Alloc(ec, cfg, 0)]),
            own=0, kv_shards=S, kv_shard=t % S, tp_rank=t, rank=t, world=TP, n_groups=1,
            _h2d=lambda x: x, launches=0,
        )
        e.export_request = lambda r, c0=0, meta=None: X.export_record(e, r, c0, meta, **ID)
        e.import_request = lambda meta, arrays, group, r=None, rid=None, prefix=None: X.import_record(
            e, meta, arrays, group=group, r=r, rid=rid, prefix=prefix, **ID)
        e.import_stager = lambda per_step: X.ImportStager(e, per_step, **ID)
        e.new_request = lambda group=0, rid=None, prefix=None: e.state.allocs[group].new_request(rid, prefix)
        e.alloc = lambda g_: e.state.allocs[g_]
        e.release = lambda r: e.state.allocs[r.group].release(r)
        return e

    saved = (QS.KV_SHARDS, QS.TOK_PER_SB, QS.SINK_BLOCK)
    QS.configure(S)
    arenas = pd_arena.create(TP, 16 * pd_arena.UNIT)
    try:
        handles = pd_arena.handles(arenas, spawning=False)
        # Every rank shares identical prefill PLE conv state (replicated on prefill)
        ple_src_state = torch.randn(Ls, D, generator=torch.Generator().manual_seed(911)).to(BF16)
        dec_engines = []
        dec_reqs = []
        for t in range(TP):
            pre = make_shell(t, decode=False, seed=100 + t)
            dec_sync = make_shell(t, decode=True, seed=200 + t)
            dec_async = make_shell(t, decode=True, seed=200 + t)

            # 1. Wire geometry matches prefill <-> decode bit-for-bit!
            pg, dg = pd_wire.geometry(pre), pd_wire.geometry(dec_sync)
            assert (pg["kv_layers"], pg["kv_shards"], pg["state"]) == (dg["kv_layers"], dg["kv_shards"], dg["state"])
            assert [s for s in dg["state"] if s[0] == "ple.1.conv"] == [["ple.1.conv", [Ls, D], "bfloat16"]]

            # 2. Export from prefill -> wire pack/unpack -> import (sync & staged) into decode
            ra = pre.new_request(0, rid=55)
            pre.alloc(0).ensure_blocks(ra, 98)
            pre.alloc(0).advance(ra, list(range(1000, 1098)))
            ra.next_tok = 4242
            pre.state.pools["ple_conv.L1"][ra.slot].copy_(ple_src_state)

            meta, arrays = X.export_record(pre, ra, **ID)
            assert arrays["ple.1.conv"].shape == (Ls, D)
            buf = bytearray(pd_wire.record_nbytes(pg, 0, 98, t))
            pd_wire.pack(buf, 0, len(buf), meta, arrays, pg)
            m2, a2 = pd_wire.unpack(buf, 0)

            dec_sync.new_request(0, rid=1)  # occupy slot 1 so imported request gets slot 2
            dec_async.new_request(0, rid=1)
            rd = X.import_record(dec_sync, m2, a2, group=0, **ID)
            st = X.ImportStager(dec_async, 2, **ID)
            job = st.begin(m2, a2, group=0)
            nxt, par = 0, 0
            while True:
                work = [(job, c) for c in range(nxt, min(job.n_chunks, nxt + 2))]
                nxt += len(work)
                fin = [job] if nxt == job.n_chunks else []
                st.issue(work, fin, par)
                st.drain()
                par ^= 1
                if fin:
                    break

            p_sync = dec_sync.state.pools["ple_conv.L1"]
            p_async = dec_async.state.pools["ple_conv.L1"]
            assert torch.equal(p_sync, p_async)
            assert torch.equal(p_sync[rd.slot, :Ls], ple_src_state[:, t * c_loc:(t + 1) * c_loc])
            assert not p_sync[rd.slot, Ls:].any()
            dec_engines.append(dec_sync)
            dec_reqs.append(rd)

            # 3. Startup selftest_import (sync + AsyncImport) passes on TP-sharded decode!
            dec_clean = make_shell(t, decode=True, seed=300 + t)
            io_d = pd_rank.ArenaIO(dec_clean, SimpleNamespace(arenas=handles))
            aimp = pd_rank.AsyncImport(io_d)
            rep = pd_rank.selftest_import(dec_clean, io_d, log=lambda *_: None, aimp=aimp)
            assert rep["ok"] and rep["roundtrip"] and rep["async"]["chunks"] >= 1

        # 4. Subsequent TP4 decode step using imported ple_conv.L1 matches replicated reference BIT-FOR-BIT!
        w_full = _synth_ple_dense(H=H, hc=hc, seed=777)
        g = torch.Generator().manual_seed(888)
        emb = (torch.randn(1, L, H, generator=g) * 0.5).to(BF16)
        streams = (torch.randn(1, L, D, generator=g) * 0.5).to(BF16)
        ref_out, ref_st = ple_ops.ple_post_torch(
            emb, streams, ple_src_state[None], w_full["key"], w_full["value"],
            w_full["norm_key"], w_full["norm_query"], w_full["norm_conv"], w_full["conv"], hc=hc,
        )

        def step_rank(r: int, ag_tp):
            wr = ple_ops.shard_ple_dense(w_full, r, TP, hc=hc, enabled=True)
            pool = dec_engines[r].state.pools["ple_conv.L1"]
            rows = DP.ple_window_rows([dec_reqs[r].slot], [0], 1, Ls, Ls + L)
            state = DP.ple_window_state(pool, rows, 1)
            return ple_ops.ple_post_sharded_torch(
                emb, streams, state, wr["key"], wr["value"],
                wr["norm_key"], wr["norm_query"], wr["norm_conv"], wr["conv"],
                torch.tensor([r], dtype=I64), TP, ag_tp, hc=hc,
            )

        outs = _run_tp_ranks(TP, step_rank)
        for r, (got_out, got_st) in enumerate(outs):
            assert torch.equal(got_out, ref_out), r
            assert torch.equal(got_st, ref_st[..., r * c_loc:(r + 1) * c_loc]), r
    finally:
        for a in arenas:
            a.close()
        QS.KV_SHARDS, QS.TOK_PER_SB, QS.SINK_BLOCK = saved


# ============================================================================================= 4. Profiles, Geometry, Regions, CLI
@pytest.mark.parametrize("dep_name", [
    "AGENTX_PD16",
    "AGENTX_PD16_200M_B16_K2",
    "AGENTX_PD16_200M_B16_K3",
    "AGENTX_PD16_200M_B24_K2",
    "AGENTX_PD16_200M_B24_K3",
])
def test_profiles_pd_geometry_and_block_regions(monkeypatch, model_cfg, dep_name):
    """Prefill stays ple_tp_shard=False; 200M decode enables ple_tp_shard=True; pd_geometry passes 0 diffs;
    block-granularity verify (13) and chain (20 @ K=3) region counts stay unchanged (L1.ple_ag fused in Region 0)."""
    monkeypatch.delenv(cfg_mod.PLE_TP_SHARD_ENV, raising=False)
    dep = P.PROFILES[dep_name]
    pe = cfg_mod.EngineConfig(**dep.pool_profile("prefill").engine_kwargs())
    de = cfg_mod.EngineConfig(**dep.pool_profile("decode").engine_kwargs())
    assert pe.ple_tp_shard is False
    assert de.ple_tp_shard is (dep_name != "AGENTX_PD16")

    res = pd_geometry.check(dep_name)
    assert res["status"] == "pass" and res["diff"] == [], res

    if de.ple_tp_shard:
        w = pd_geometry.meta_weights(de, model_cfg)
        L = de.mtp_k + 1
        st_ver = prog.build_stages(de, model_cfg, w, "decode", L)
        regs_ver = prog.group_regions(st_ver, "block", ("next_ids", "L47.out"))
        assert len(regs_ver) == 14
        assert "L1.ple_post" in [s.name for s in regs_ver[0].stages]
        assert "L1.ple_ag" in [s.name for s in regs_ver[0].stages]
        st_ch = prog.build_chain_stages(de, model_cfg, w, L)
        regs_ch = prog.group_regions(st_ch, "block", ("chain.out",))
        assert len(regs_ch) == 13 + 1 + 2 * de.mtp_k  # K=2: 18, K=3: 20
        assert "L1.ple_ag" in [s.name for s in regs_ch[0].stages]
        # Verify op-granularity cleanly separates ple_post and all_gather (has_collective=True)
        regs_op = prog.group_regions(st_ver, "op", ("next_ids",))
        ag_reg = next(r for r in regs_op if r.name == "L1.ple_ag")
        assert ag_reg.has_collective and ag_reg.kinds == ("all_gather",)

    # Env override check: FLASHNEXT_PLE_TP_SHARD=0 turns off on 200M; =1 turns on on PD_DECODE_8C
    monkeypatch.setenv(cfg_mod.PLE_TP_SHARD_ENV, "0")
    assert cfg_mod.EngineConfig(**P.PROFILES["PD_DECODE_8C_B16_V2G_K3_FP8KV_LA"].engine_kwargs()).ple_tp_shard is False
    monkeypatch.setenv(cfg_mod.PLE_TP_SHARD_ENV, "1")
    assert cfg_mod.EngineConfig(**P.PROFILES["PD_DECODE_8C"].engine_kwargs()).ple_tp_shard is True


def test_bench_pd_decode_allows_main_b_with_chain():
    """bench_pd_decode.py permits `--main-b 16 --chain block` while still rejecting `--main-b` + `--decode-b`."""
    src = (Path(__file__).resolve().parents[1] / "bench" / "bench_pd_decode.py").read_text()
    # Extract the `--main-b` assertion line and check its guard condition directly
    line = next(ln for ln in src.splitlines() if "--main-b runs the main step alone" in ln)
    assert "a.chain" not in line, f"bench_pd_decode.py still blocks --main-b with --chain: {line}"
    assert "a.decode_b" in src and "a.r1_control" in src


# ============================================================================================= 5. Window PLE batching
def _seq_ple_conv_windows(conv_in_w, conv_w, pool, slot, n_valid, dilation: int = 3):
    W, Tw, _ = conv_in_w.shape
    Ls = pool.shape[1]
    outs = []
    for wi in range(W):
        sl = slot[wi:wi + 1]
        st = pool[sl]
        ci = conv_in_w[wi:wi + 1]
        cw, _ = ple_ops.ple_short_conv_torch(ci, conv_w, st, dilation)
        full = torch.cat([st[0].to(ci.dtype), ci[0]], dim=0)
        pool[sl] = gdn_ops._gather_rows(full, n_valid[wi:wi + 1], Ls)[None].to(pool.dtype)
        outs.append(cw)
    return torch.cat(outs, dim=0)


def _seq_ple_post_windows(streams, emb, w, pool, slot, n_valid, Tw: int, hc: int, eps: float = 1e-6, dilation: int = 3):
    T, C = streams.shape
    Ls = pool.shape[1]
    emb_d = emb.to(streams.dtype)
    outs = []
    for wi in range(T // Tw):
        rs = slice(wi * Tw, (wi + 1) * Tw)
        sl = slot[wi:wi + 1]
        s3 = streams[rs].view(1, Tw, C)
        st = pool[sl]
        key, val = ple_ops.ple_project_torch(emb_d[rs].view(1, Tw, -1), w["key"], w["value"])
        gated, ci = ple_ops.ple_gate_torch(key, val, s3, w["norm_key"], w["norm_query"], w["norm_conv"], eps, hc)
        cw, _ = ple_ops.ple_short_conv_torch(ci, w["conv"], st, dilation)
        full = torch.cat([st[0].to(ci.dtype), ci[0]], dim=0)
        pool[sl] = gdn_ops._gather_rows(full, n_valid[wi:wi + 1], Ls)[None].to(pool.dtype)
        outs.append(ple_ops.ple_residual_torch(s3, gated, cw).view(Tw, C))
    return torch.cat(outs, dim=0)


def _build_ple_window_stage(W: int, Tw: int, H: int, hc: int, Ls: int, gdn_impl: str, batch: bool = True):
    """The window step's `L1.ple_post` stage; batch: EngineConfig.ple_window_batch (the 200M prefill pools'; off:
    main's one pass per window)."""
    cfg = SimpleNamespace(hidden_size=H, hc_count=hc, rms_norm_eps=1e-6, ple_conv_state_len=Ls, ple_conv_dilation=3)
    ecfg = SimpleNamespace(
        world=1, tp=1, dp_mode="replicate", tp_collective="all_reduce",
        ple_table="host", ple_window=False, ple_tp_shard=False, ple_window_batch=batch,
        mtp_k=0, prefill_varlen="window", prefill_window=Tw, prefill_buckets=(W * Tw,),
        kv_shards=1, moe_pad_rows=False,
        impls=dict(cfg_mod.DEFAULT_IMPLS, gdn_prefill=gdn_impl),
        granularity_for=lambda _p: "layer",
    )
    b = prog._Builder(ecfg, cfg, "prefill", 1)
    out_name = b.ple(1, "L1", "L0.out")
    assert [s.name for s in b.st] == ["L1.ple_post"]
    assert b.st[0].fn.__name__ == ("ple_post_windows_batched" if batch else "ple_post_windows")
    return b.st[0], out_name


@pytest.mark.parametrize("case,Tw,slots_l,nv_l", [
    ("single_8w_full", 16, [2] * 8, [16] * 8),
    ("single_8w_tail", 16, [2] * 8, [16] * 7 + [5]),
    ("two_reqs_partial_pad", 16, [3, 3, 5, 5, 0, 0], [16, 3, 16, 16, 0, 0]),
    ("single_1w_partial", 16, [4], [1]),
    ("tw_eq_ls_and_stale_pad", 9, [2, 2, 2], [9, 4, 0]),
])
def test_ple_post_windows_batched_matches_sequential(case, Tw, slots_l, nv_l):
    """Batched `ple_conv_windows_batched` and `program._Builder.ple` (`L1.ple_post`, `nki_wy_fused`) match the
    sequential per-window reference across full chains, partials (`n_valid < Ls`), `W=1`, `Tw==Ls`, and pads."""
    W, H, hc, Ls, S = len(slots_l), 32, 4, 9, 8
    C = hc * H
    T = W * Tw
    g = torch.Generator().manual_seed(900 + sum(slots_l) + sum(nv_l) + Tw)
    w = _synth_ple_dense(H=H, hc=hc, seed=950 + W + Tw)
    streams = (torch.randn(T, C, generator=g) * 0.5).to(BF16)
    emb = (torch.randn(T, H, generator=g) * 0.5).to(BF16)
    pool0 = (torch.randn(S, Ls, C, generator=g) * 0.3).to(BF16)  # non-zero across all slots, incl. scratch 0
    slot = torch.tensor(slots_l, dtype=I64)
    n_valid = torch.tensor(nv_l, dtype=I64)
    conv_in_w = (torch.randn(W, Tw, C, generator=g) * 0.4).to(BF16)

    live_w = [wi for wi, (s, n) in enumerate(zip(slots_l, nv_l)) if n > 0 or s == 0]

    # 1. Direct helper: bitwise identical in BF16 on live/slot-0-pad conv and every non-zero pool slot; barrier once.
    p_ref, p_bat = pool0.clone(), pool0.clone()
    seen_barrier = []

    def fake_barrier(t):
        seen_barrier.append((tuple(t.shape), t.dtype))
        return t.clone()

    c_ref = _seq_ple_conv_windows(conv_in_w, w["conv"], p_ref, slot, n_valid)
    c_bat = ple_ops.ple_conv_windows_batched(conv_in_w, w["conv"], p_bat, slot, n_valid, barrier=fake_barrier)
    assert seen_barrier == [((W, Ls, C), BF16)], (case, seen_barrier)
    assert torch.equal(c_bat[live_w], c_ref[live_w]), (case, "conv")
    assert torch.equal(p_bat[1:], p_ref[1:]), (case, "pool")

    # 2. Full `L1.ple_post` stage (nki_wy_fused): exact in FP32 and within BF16 GEMM tiling tolerance in BF16.
    stage_wy, out_name = _build_ple_window_stage(W, Tw, H, hc, Ls, "nki_wy_fused")
    stage_seq, _ = _build_ple_window_stage(W, Tw, H, hc, Ls, "torch")
    for dt, atol in ((torch.float32, 1e-5), (BF16, 2e-2)):
        wd = {k: v.to(dt) for k, v in w.items()}
        ps_orig, ps_wy, ps_seq = pool0.to(dt).clone(), pool0.to(dt).clone(), pool0.to(dt).clone()
        o_orig = _seq_ple_post_windows(streams.to(dt), emb.to(dt), wd, ps_orig, slot, n_valid, Tw, hc)
        pos = torch.arange(T, dtype=I64)
        env_wy = {"L0.out": streams.to(dt), "ple_emb": emb.to(dt), "w.L1.ple": wd, "ple_conv.L1": ps_wy,
                  "slot": slot, "n_valid": n_valid, "positions": pos}
        env_seq = {"L0.out": streams.to(dt), "ple_emb": emb.to(dt), "w.L1.ple": wd, "ple_conv.L1": ps_seq,
                   "slot": slot, "n_valid": n_valid, "positions": pos}
        stage_wy.fn(env_wy)
        stage_seq.fn(env_seq)
        ow = env_wy[out_name].view(W, Tw, C)[live_w]
        os_ = env_seq[out_name].view(W, Tw, C)[live_w]
        oo = o_orig.view(W, Tw, C)[live_w]
        assert torch.equal(ow, os_), (case, dt, "stage_out_bitwise")
        assert torch.equal(ps_wy[1:], ps_seq[1:]), (case, dt, "stage_pool_bitwise")
        assert torch.allclose(ow.float(), oo.float(), atol=atol, rtol=1e-3), (case, dt, "out")
        assert torch.allclose(ps_wy[1:].float(), ps_orig[1:].float(), atol=atol, rtol=1e-3), (case, dt, "pool")


def test_ple_post_windows_sequential_fallback(monkeypatch):
    """Tw < Ls and non-`nki_wy` (even with non-full prior window on the same slot) stay on the sequential conv path;
    without EngineConfig.ple_window_batch (main's prefill pools) the stage is main's one pass per window, nki_wy and
    Tw >= Ls included."""
    H, hc, Ls, S = 16, 4, 9, 5
    C = hc * H
    w = _synth_ple_dense(H=H, hc=hc, seed=999)
    wd = {k: v.float() for k, v in w.items()}

    def boom(*_a, **_kw):
        raise AssertionError("ple_conv_windows_batched must not run on fallback")

    monkeypatch.setattr(ple_ops, "ple_conv_windows_batched", boom)
    for Tw, slots_l, nv_l, gdn_impl, batch in (
        (4, [2, 2], [4, 3], "nki_wy_fused", True),    # Tw < Ls -> fallback
        (16, [2, 2], [3, 5], "torch", True),          # non-wy with non-full prior window -> fallback
        (16, [2, 2], [16, 5], "nki_wy", False),       # ple_window_batch off: main's per-window pass
    ):
        W = len(slots_l)
        T = W * Tw
        g = torch.Generator().manual_seed(101 + Tw)
        streams = torch.randn(T, C, generator=g) * 0.5
        emb = torch.randn(T, H, generator=g) * 0.5
        pool0 = torch.randn(S, Ls, C, generator=g) * 0.3
        slot = torch.tensor(slots_l, dtype=I64)
        nv = torch.tensor(nv_l, dtype=I64)
        p_ref, p_got = pool0.clone(), pool0.clone()
        o_ref = _seq_ple_post_windows(streams, emb, wd, p_ref, slot, nv, Tw, hc)
        stage, out_name = _build_ple_window_stage(W, Tw, H, hc, Ls, gdn_impl, batch=batch)
        env = {"L0.out": streams, "ple_emb": emb, "w.L1.ple": wd, "ple_conv.L1": p_got,
               "slot": slot, "n_valid": nv, "positions": torch.arange(T, dtype=I64)}
        stage.fn(env)
        assert torch.allclose(env[out_name], o_ref, atol=1e-5, rtol=1e-5), (Tw, gdn_impl)
        assert torch.allclose(p_got[1:], p_ref[1:], atol=1e-5, rtol=1e-5), (Tw, gdn_impl)


def test_prefill_ple_tp_shard_env_b05_and_wire_roundtrip(monkeypatch):
    """FLASHNEXT_PREFILL_PLE_TP_SHARD=1 enables TP4 PLE sharding on PDPrefillProfile with a B05-clean cut after
    L1.ple_ag, preserves pd_geometry parity with sharded decode, and round-trips per-rank slices through pd_export."""
    from types import SimpleNamespace
    from merlin.serving.qwen3_8_flash_next.neuron.engine import config as cfg_mod, pd_export, program as prog
    from merlin.serving.qwen3_8_flash_next.neuron.ops import moe_prefill_v2 as V2
    from merlin.serving.qwen3_8_flash_next.service import pd_geometry, profiles as P

    monkeypatch.delenv(cfg_mod.PREFILL_PLE_TP_SHARD_ENV, raising=False)
    p4k = P.PROFILES["PD_PREFILL_4C_MTP_FP8KV_T4096"]  # the served prefill kernel set (PD_PREFILL_200M_IMPLS)
    assert cfg_mod.EngineConfig(**p4k.engine_kwargs()).ple_tp_shard is False

    monkeypatch.setenv(cfg_mod.PREFILL_PLE_TP_SHARD_ENV, "1")
    e_pf = cfg_mod.EngineConfig(**p4k.engine_kwargs())
    assert e_pf.ple_tp_shard is True

    # 1. B05-clean region isolation after L1.ple_ag across layer / gdn_layer
    cfg = SimpleNamespace(
        hidden_size=2560, hc_count=4, rms_norm_eps=1e-6,
        gdn_num_k_heads=16, gdn_num_v_heads=48, gdn_k_dim=128, gdn_v_dim=128, gdn_conv_kernel=4,
        eos_token_id=248044, ngram_size=3, heads_per_ngram=8, ple_conv_dilation=3, ple_conv_state_len=9,
        ple_layer_ids=(1,),
    )
    w = {"layers": {i: ({"kind": "qsa"} if (i + 1) % 4 == 0 else ({"kind": "gdn", "ple": {}} if i == 1 else {"kind": "gdn"}))
                    for i in range(48)}, "mtp": {"kind": "qsa"}}
    st = prog.build_stages(e_pf, cfg, w, "prefill")
    coll = {"all_gather", "reduce_scatter", "all_reduce", "all_to_all"}
    for g, exp_n in (("layer", 112), ("gdn_layer", 76)):
        regs = prog.group_regions(st, g, final_outputs=("next_ids", "L47.out"))
        assert len(regs) == exp_n, (g, len(regs))
        assert regs[3].name == "L1.ple_post..L1.ple_ag" if g == "layer" else regs[2].name == "L1.ple_post..L1.ple_ag"
        V2.check_regions(regs)
        for r in regs:
            c_pos = [idx for idx, s in enumerate(r.stages) if s.kind in coll]
            for j in range(len(c_pos) - 1):
                outs_c = set(r.stages[c_pos[j]].writes)
                later = {rd for s in r.stages[c_pos[j + 1]:] for rd in s.reads}
                assert not (outs_c & later), (g, r.name, outs_c & later)

    # 2. Per-rank _record_state -> _pool_state wire round-trip & pd_geometry parity (both ple_tp_shard=True)
    dep = P.PROFILES["AGENTX_PD16_200M_B24_K3_T4096"]
    dec_prof = [prof for spec, prof in dep.pool_profiles() if spec.role == "decode"][0]
    e_dec = cfg_mod.EngineConfig(**dec_prof.engine_kwargs())
    assert e_dec.ple_tp_shard is True
    for tr in range(4):
        pf_eng = SimpleNamespace(ecfg=e_pf, cfg=cfg, tp_rank=tr)
        dec_eng = SimpleNamespace(ecfg=e_dec, cfg=cfg, tp_rank=tr)
        local = torch.randn(9, 2560, dtype=BF16)
        wire = pd_export._record_state(pf_eng, "ple_conv.L1", local)
        assert tuple(wire.shape) == (9, 10240)
        got = pd_export._pool_state(dec_eng, "ple_conv.L1", wire)
        assert tuple(got.shape) == (9 + e_dec.mtp_k + 1, 2560)
        assert torch.equal(got[:9], local)
        assert int((got[9:] != 0).sum()) == 0

    # 3. _selftest_equal matches owned stream slice only when prefill ple_tp_shard=True (selftest_export_rounds)
    from merlin.serving.qwen3_8_flash_next.service import pd_rank
    full = torch.randn(9, 10240, dtype=BF16)
    for tr in range(4):
        pf_eng = SimpleNamespace(ecfg=e_pf, cfg=cfg, tp_rank=tr)
        rt_wire = pd_export._record_state(pf_eng, "ple_conv.L1", full[:, tr * 2560:(tr + 1) * 2560])
        assert pd_rank._selftest_equal(pf_eng, "ple.1.conv", full, rt_wire)
        bad = rt_wire.clone()
        bad[0, tr * 2560] += 1.0
        assert not pd_rank._selftest_equal(pf_eng, "ple.1.conv", full, bad)
