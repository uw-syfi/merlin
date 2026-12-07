"""NeuronOps region bodies (the device v0 engine) run eagerly on CPU at world 1 against RefOps on the same synthetic
weights: catches indexing / masking / sharding mistakes before device time."""

from __future__ import annotations

import random
from dataclasses import replace

import pytest

torch = pytest.importorskip("torch")


@pytest.mark.parametrize("mm", ["float32", "bfloat16"])
def test_neuron_ops_match_refops_on_cpu(mm):
    from merlin.serving.ergo.neuron.engine.layout import LayoutConfig
    from merlin.serving.ergo.neuron.engine.model import ErgoEngine, KVPools, RefOps
    from merlin.serving.ergo.neuron.engine.neuron_ops import Coll, NeuronOps
    from merlin.serving.ergo.neuron.engine.synth import Synth, reference_from_synth
    from merlin.serving.ergo.reference.config import tiny_config
    from merlin.serving.ergo.service import settings as S
    from merlin.serving.ergo.service.scheduler import Scheduler

    cfg = tiny_config(local_attention_window=512, num_hidden_layers=4, vocab_size=1024)
    lay = LayoutConfig(name="cpu1", replicas=1, attn_tp=1, attn_dp=1, moe_ep=1, dense_tp=1, lm_tp=1, cores=1)
    synth = Synth(cfg, seed=3)
    coll = Coll({k: None for k in ("attn_tp", "dense_tp", "lm_tp", "moe_ep", "world")})
    ops = NeuronOps(cfg, lay, 0, synth, 32, 32, coll, torch.device("cpu"), log=lambda *a: None,
                    mm_dtype=getattr(torch, mm))
    dev = ErgoEngine(cfg, lay, ops, {0: ops}, groups=[0])
    refm = reference_from_synth(synth)
    ref = ErgoEngine(cfg, lay, RefOps(refm), {0: KVPools(cfg, 32, 32, cfg.num_key_value_heads, torch.float32)},
                     groups=[0])
    dev.keep_hidden = ref.keep_hidden = True
    prof = replace(S.PROFILES["STUB"], global_pages=31, local_pages=31, max_seqs=3, prefill_chunk=512,
                   max_decode_rows=4, max_context=4096)
    sched = Scheduler(prof, 1)
    rng = random.Random(0)
    for rid, n in enumerate((700, 90, 1100)):
        sched.add(rid, [rng.randrange(3, cfg.vocab_size) for _ in range(n)], 4, ignore_eos=True)
    steps = 0
    while (b := sched.schedule()) is not None:
        dev.last_hidden = ref.last_hidden = None
        td, tr = dev.forward(b), ref.forward(b)
        if ref.last_hidden is None:
            sched.complete(b, tr)
            continue
        rel = ((dev.last_hidden - ref.last_hidden).norm(dim=-1) / ref.last_hidden.norm(dim=-1)).max()
        assert rel < (1e-4 if mm == "float32" else 5e-2), (b.step, b.kind, float(rel))
        if mm == "float32":
            assert td == tr, (b.step, td, tr)
        sched.complete(b, tr)
        steps += 1
    assert steps > 4


def test_gate_coefs_exact():
    """_gate with the load-time coefficients (ERGO_GATE_PRE) is bit-identical to computing them in the region."""
    from merlin.serving.ergo.neuron.engine.neuron_ops import _gate, gate_coefs

    g = torch.Generator().manual_seed(0)
    w = torch.randn(256, generator=g) * 3
    for dt in (torch.float32, torch.bfloat16):
        br, re_ = torch.randn(8, 256, generator=g).to(dt), torch.randn(8, 256, generator=g).to(dt)
        assert torch.equal(_gate(br, re_, gate_coefs(w)), _gate(br, re_, w))


def test_gate_precompute_engine_bit_equal(monkeypatch):
    """NeuronOps with ERGO_GATE_PRE=1 (norm dict holds [2, H] gate coefficients) gives bit-identical hidden states and
    tokens to the default (in-region gate math) over prefill and decode steps."""
    from merlin.serving.ergo.neuron.engine import neuron_ops as NO
    from merlin.serving.ergo.neuron.engine.layout import LayoutConfig
    from merlin.serving.ergo.neuron.engine.model import ErgoEngine
    from merlin.serving.ergo.neuron.engine.synth import Synth
    from merlin.serving.ergo.reference.config import tiny_config
    from merlin.serving.ergo.service import settings as S
    from merlin.serving.ergo.service.scheduler import Scheduler

    cfg = tiny_config(local_attention_window=512, num_hidden_layers=4, vocab_size=1024)
    lay = LayoutConfig(name="cpu1", replicas=1, attn_tp=1, attn_dp=1, moe_ep=1, dense_tp=1, lm_tp=1, cores=1)
    engs = []
    for pre in (False, True):
        monkeypatch.setattr(NO, "GATE_PRE", pre)
        coll = NO.Coll({k: None for k in ("attn_tp", "dense_tp", "lm_tp", "moe_ep", "world")})
        ops = NO.NeuronOps(cfg, lay, 0, Synth(cfg, seed=3), 32, 32, coll, torch.device("cpu"), log=lambda *a: None,
                           mm_dtype=torch.float32)
        assert ops.L[1]["n"]["post_attention_residual"].dim() == (2 if pre else 1)
        e = ErgoEngine(cfg, lay, ops, {0: ops}, groups=[0])
        e.keep_hidden = True
        engs.append(e)
    prof = replace(S.PROFILES["STUB"], global_pages=31, local_pages=31, max_seqs=3, prefill_chunk=512,
                   max_decode_rows=4, max_context=4096)
    sched = Scheduler(prof, 1)
    rng = random.Random(0)
    for rid, n in enumerate((300, 90)):
        sched.add(rid, [rng.randrange(3, cfg.vocab_size) for _ in range(n)], 3, ignore_eos=True)
    steps = 0
    while (b := sched.schedule()) is not None:
        for e in engs:
            e.last_hidden = None
        t0, t1 = engs[0].forward(b), engs[1].forward(b)
        assert t0 == t1, (b.step, t0, t1)
        if engs[0].last_hidden is not None:
            assert torch.equal(engs[0].last_hidden, engs[1].last_hidden), b.step
            steps += 1
        sched.complete(b, t0)
    assert steps >= 3


def _fake_tensor_cls(waits):
    class T:
        def __init__(self, n, nbytes=1 << 20):
            self.n, self._nb = n, nbytes

        def numel(self):
            return self._nb

        def element_size(self):
            return 1

        def reshape(self, *a):
            return self

        def __getitem__(self, k):
            return self

        def cpu(self):
            waits.append(self.n)

    return T


def _fake_ops(lag, max_mb, a_out):
    from merlin.serving.ergo.neuron.engine.neuron_ops import NeuronOps

    ops = object.__new__(NeuronOps)
    ops.profile, ops.LAG, ops.TIMED_MAX_MB, ops.a_out = False, lag, max_mb, a_out
    return ops


def test_timed_throttle_waits_on_fresh_outputs_only():
    """NeuronOps._timed never reads back self.a_out (rewritten in place by attention regions); every launch is
    queued (at most LAG), and waits target the newest fresh output covering the popped launches."""
    waits = []
    T = _fake_tensor_cls(waits)
    ops = _fake_ops(4, 0, T("a_out"))
    for i in range(1, 21):  # attention (a_out), then MoE (fresh), per layer
        ops._timed("attn", lambda: ops.a_out)
        ops._timed("moe", lambda i=i: T(f"x{i}"))
    assert "a_out" not in waits and waits, waits
    assert len(set(waits)) == len(waits)
    assert len(ops._inflight) <= ops.LAG
    waits.clear()
    for _ in range(8):  # only rewritten buffers: still drains through a fresh output, else on a_out
        ops._timed("attn", lambda: ops.a_out)
    assert waits and len(ops._inflight) <= ops.LAG


def test_timed_throttle_bounds_queued_bytes():
    """Large outputs (32 MB/launch) stay under TIMED_MAX_MB instead of queuing LAG launches; small outputs keep LAG."""
    waits = []
    T = _fake_tensor_cls(waits)
    big = 32 << 20
    ops = _fake_ops(24, 128, T("a_out", big))
    for i in range(1, 13):
        ops._timed("attn", lambda: ops.a_out)
        ops._timed("moe", lambda i=i: T(f"x{i}", big))
        assert ops._qbytes <= 128 * 2 ** 20 and len(ops._inflight) <= 4, (i, ops._qbytes, len(ops._inflight))
    assert waits and "a_out" not in waits
    waits.clear()
    small = _fake_ops(24, 128, T("a_out", 1 << 20))
    for i in range(1, 31):
        small._timed("attn", lambda: small.a_out)
        small._timed("moe", lambda i=i: T(f"y{i}", 1 << 20))
    assert len(small._inflight) >= 20


def test_timed_prefill_steps_keep_the_old_throttle():
    """Prefill steps (`_pre_step=True`) keep the old throttle (~1 execution in flight, avoiding C32 warm-up OOM);
    decode-only steps (`_pre_step=False`) keep the fresh-output throttle."""
    waits = []
    T = _fake_tensor_cls(waits)
    ops = _fake_ops(4, 128, T("a_out", 32 << 20))
    ops._pre_step = True
    for i in range(1, 6):
        ops._timed("attn", lambda: ops.a_out)
        ops._timed("moe", lambda i=i: T(f"x{i}", 32 << 20))
    assert "a_out" in waits and not ops.__dict__.get("_inflight")
    waits.clear()
    ops._pre_step = False
    for i in range(1, 6):
        ops._timed("attn", lambda: ops.a_out)
        ops._timed("moe", lambda i=i: T(f"y{i}", 1 << 20))
    assert "a_out" not in waits and "_inflight_old" not in ops.__dict__
