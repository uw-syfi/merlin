"""Plan 57 Job F: plan 62 (g)'s union pad-row mask is on by default (j291: three masked runs bitwise equal), and the
program builder gates it on the backs whose union kernels read seq_end (`_Builder.pad_rows`): the window back with
qsa_prefill_attn "union_pd" and plan 70's chunk back, the backs AGENTX_PD16's prefill pools serve. CPU only: stage
lists (no regions, no kernels)."""

from __future__ import annotations

import os
import subprocess
import sys

import pytest

from merlin.serving.qwen3_8_flash_next.neuron.engine import program as prog
from merlin.serving.qwen3_8_flash_next.neuron.engine.config import EngineConfig
from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_sharded as SH
from merlin.serving.qwen3_8_flash_next.neuron.tests import test_region_variant as RV
from merlin.serving.qwen3_8_flash_next.service.profiles import PROFILES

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


def test_pad_rows_default_on_and_the_env_turns_it_off():
    if os.environ.get(SH.UNION_PAD_ROWS_ENV) is None:
        assert SH.UNION_PAD_ROWS is True
    code = ("from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_sharded as SH; "
            "print(SH.UNION_PAD_ROWS)")
    for val, want in (("0", "False"), ("1", "True")):
        env = dict(os.environ, **{SH.UNION_PAD_ROWS_ENV: val})
        out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True)
        assert out.stdout.strip() == want, (val, out.stdout, out.stderr[-500:])


def test_served_chunk_back_reads_seq_end_by_default(ks2, cfg, monkeypatch):
    """AGENTX_PD16's prefill engine (PD_PREFILL_4C_MTP: plan 70's chunk front / back over the union kernels) with the
    module default: the one-pass back (131,072), the 262,144 bucket's split halves h0 / h1 and the MTP step's split
    halves all read seq_end; FLASHNEXT_UNION_PAD_ROWS off (the flag False), none does."""
    kw = PROFILES["PD_PREFILL_4C_MTP"].engine_kwargs()
    assert kw["impls"]["qsa_back"] == "chunk" and kw["impls"]["qsa_prefill_attn"] == "union_pd"
    ecfg = EngineConfig(**dict(kw, context_buckets=(131072, 262144), granularity="layer"))
    assert SH.UNION_PAD_ROWS is True or os.environ.get(SH.UNION_PAD_ROWS_ENV) == "0"  # the module default first
    for flag in (SH.UNION_PAD_ROWS, False):
        monkeypatch.setattr(SH, "UNION_PAD_ROWS", flag)
        e = _engine(ecfg, cfg, mtp=True)
        assert e.prefill_key(131072) == ("prefill", 1) and e.prefill_key(262144) == ("prefill", 1, "h2")
        one = [s for s in e.stage_list(("prefill", 1)) if ".qsa_back" in s.name]
        assert one and all(s.name.endswith(".qsa_back") for s in one)
        assert all(("seq_end" in s.reads) == flag for s in one), flag
        halves = [s for s in e.stage_list(("prefill", 1, "h2")) if ".qsa_back_h" in s.name]
        assert halves and {s.name.split(".", 1)[1] for s in halves} == {"qsa_back_h0", "qsa_back_h1"}
        assert all(("seq_end" in s.reads) == flag for s in halves), flag
        mtp = [s for s in e.stage_list(e.mtp_prefill_key(262144)) if s.name.startswith("Lmtp.qsa_back_h")]
        assert len(mtp) == 2 and all(("seq_end" in s.reads) == flag for s in mtp), flag


def test_pad_rows_gate_follows_the_back(ks2, cfg, monkeypatch):
    """_Builder.pad_rows: on for the window union back and for the chunk back, off for a window back that is not the
    union one (its kernels never read seq_end) and off without the flag."""
    monkeypatch.setattr(SH, "UNION_PAD_ROWS", True)
    kw = dict(PROFILES["PD_PREFILL_4C"].engine_kwargs(), context_buckets=(131072,), granularity="layer")
    cases = ((dict(qsa_front="kv_once", qsa_back="window"), True),
             (dict(qsa_front="chunk", qsa_back="chunk"), True),
             (dict(qsa_front="kv_once", qsa_back="window", qsa_prefill_attn="auto"), False))
    for imp, want in cases:
        ecfg = EngineConfig(**dict(kw, impls=dict(kw["impls"], **imp)))
        assert prog._Builder(ecfg, cfg, "prefill").pad_rows() is want, imp
        backs = [s for s in _engine(ecfg, cfg).stage_list(("prefill", 1)) if ".qsa_back" in s.name]
        assert backs and all(("seq_end" in s.reads) == want for s in backs), imp
    monkeypatch.setattr(SH, "UNION_PAD_ROWS", False)
    ecfg = EngineConfig(**dict(kw, impls=dict(kw["impls"], qsa_front="chunk", qsa_back="chunk")))
    assert prog._Builder(ecfg, cfg, "prefill").pad_rows() is False
