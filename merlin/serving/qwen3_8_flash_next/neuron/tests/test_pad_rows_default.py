"""Plan 57 Job F: plan 62 (g)'s union pad-row mask (j291: three masked runs bitwise equal) is EngineConfig
.union_pad_rows, on in the 200M prefill pools (service/profiles.py PD_PREFILL_200M_MODES: every FP8 KV prefill pool)
and off in main's (PD_PREFILL_4C, PD_PREFILL_4C_MTP: AGENTX_PD16's), which keep main's unmasked backs. The program
builder gates it on the backs whose union kernels read seq_end (`_Builder.pad_rows`): the window back with
qsa_prefill_attn "union_pd" (one-pass and the 262,144 bucket's split halves) and the V2.7 back. CPU only: stage lists
(no regions, no kernels)."""

from __future__ import annotations

import pytest

from merlin.serving.qwen3_8_flash_next.neuron.engine import program as prog
from merlin.serving.qwen3_8_flash_next.neuron.engine.config import EngineConfig
from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_sharded as SH
from merlin.serving.qwen3_8_flash_next.neuron.tests import test_region_variant as RV
from merlin.serving.qwen3_8_flash_next.service.profiles import PROFILES, PDPrefillProfile

Engine, cfg = RV.Engine, RV.cfg  # the engine class on a CPU host, the synthetic text config (fixture)


@pytest.fixture
def ks2():
    """qsa_sharded at kv_shards 2, the served prefill's (the 262,144 bucket's split back); restored after."""
    prev = SH.KV_SHARDS
    SH.configure(2)
    yield
    SH.configure(prev)


def _engine(ecfg, cfg, mtp=False):
    e = Engine.__new__(Engine)
    e.ecfg, e.cfg = ecfg, cfg
    e.weights = dict(RV._weights(cfg), mtp={"kind": "qsa"}) if mtp else RV._weights(cfg)
    e._stages, e._region_cache, e._templates, e._release = {}, {}, {}, {}
    e.window, e.mtp_hidden = ecfg.prefill_window, None
    return e


def test_union_pad_rows_is_the_200m_prefill_pools_field():
    """Off by default and in main's prefill pools; on in every FP8 KV prefill pool (the 200M deployments')."""
    assert EngineConfig().union_pad_rows is False
    pools = {n: p for n, p in PROFILES.items() if isinstance(p, PDPrefillProfile)}
    assert {"PD_PREFILL_4C", "PD_PREFILL_4C_MTP", "PD_PREFILL_4C_MTP_FP8KV_T4096"} <= set(pools)
    for n, p in pools.items():
        assert EngineConfig(**p.engine_kwargs()).union_pad_rows is (p.kv_dtype == "fp8"), n


def test_main_prefill_pool_keeps_the_unmasked_backs(ks2, cfg):
    """AGENTX_PD16's prefill engine (PD_PREFILL_4C_MTP: main's window union back): no back reads seq_end, at the
    one-pass bucket (131,072), in the 262,144 bucket's split halves h0 / h1 or in the MTP step, which keeps one back
    at 262,144. With the 200M pools' union_pad_rows and mtp_split_back all of them do, the MTP step's split halves
    included."""
    kw = PROFILES["PD_PREFILL_4C_MTP"].engine_kwargs()
    assert kw["impls"].get("qsa_back", "window") == "window" and kw["impls"]["qsa_prefill_attn"] == "union_pd"
    assert not (kw["union_pad_rows"] or kw["mtp_split_back"])
    for on in (False, True):
        ecfg = EngineConfig(**dict(kw, context_buckets=(131072, 262144), granularity="layer", union_pad_rows=on,
                                   mtp_split_back=on))
        e = _engine(ecfg, cfg, mtp=True)
        W = max(ecfg.prefill_buckets) // ecfg.prefill_window
        assert e.prefill_key(131072) == ("prefill", 1) and e.prefill_key(262144) == ("prefill", 1, "h2")
        one = [s for s in e.stage_list(("prefill", 1)) if ".qsa_back" in s.name]
        assert one and all(s.name.endswith(".qsa_back") for s in one)
        assert all(("seq_end" in s.reads) == on for s in one), on
        halves = [s for s in e.stage_list(("prefill", 1, "h2")) if ".qsa_back_h" in s.name]
        assert halves and {s.name.split(".")[1] for s in halves} == {"qsa_back_h0", "qsa_back_h1"}
        assert all(("seq_end" in s.reads) == on for s in halves), on
        assert e.mtp_prefill_key(262144) == (("mtp_prefill", 1, "h2") if on else ("mtp_prefill", 1))
        mtp = [s for s in e.stage_list(e.mtp_prefill_key(262144)) if s.name.startswith("Lmtp.qsa_back")]
        assert len(mtp) == (2 * W if on else 1) and all(("seq_end" in s.reads) == on for s in mtp), on


def test_pad_rows_gate_follows_the_back(ks2, cfg):
    """_Builder.pad_rows: with union_pad_rows on for the window union back and off for a window back that is not the
    union one (its kernels never read seq_end); off without the field (main's prefill pools); on for the served
    V2.7 back (the T4096 pools)."""
    kw = dict(PROFILES["PD_PREFILL_4C"].engine_kwargs(), context_buckets=(131072,), granularity="layer")
    for imp, union in ((dict(), True), (dict(qsa_prefill_attn="auto"), False)):
        for on in (False, True):
            ecfg = EngineConfig(**dict(kw, impls=dict(kw["impls"], **imp), union_pad_rows=on))
            want = union and on
            assert prog._Builder(ecfg, cfg, "prefill").pad_rows() is want, (imp, on)
            backs = [s for s in _engine(ecfg, cfg).stage_list(("prefill", 1)) if ".qsa_back" in s.name]
            assert backs and all(("seq_end" in s.reads) == want for s in backs), (imp, on)
    served = EngineConfig(**PROFILES["PD_PREFILL_4C_MTP_FP8KV_T4096"].engine_kwargs())
    assert served.impls["qsa_back"] == "chunk_v27" and served.union_pad_rows
    assert prog._Builder(served, cfg, "prefill").pad_rows() is True
    off = EngineConfig(**dict(served.to_dict(), union_pad_rows=False))
    assert prog._Builder(off, cfg, "prefill").pad_rows() is False
