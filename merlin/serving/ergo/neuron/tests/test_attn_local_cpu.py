"""Engine option local_attn=nki (attn: ops/attn_local.py, the NKI local decode attention core in the NKI simulator)
gives exactly the tokens of today's torch path: multi-rank CPU emulation (gloo) of the region ops as engine2's
test_neuron_ops_dp_cpu, every step's sampled tokens compared."""

from __future__ import annotations

import os
import pickle
import socket

import pytest

torch = pytest.importorskip("torch")
os.environ.setdefault("NKI_SIMULATOR", "1")
os.environ.setdefault("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")
os.environ.setdefault("NEURON_LOGICAL_NC_CONFIG", "2")


def _rank(rank, tp, dp, port, out_path, block, cp, impl, mm):
    os.environ.update(NKI_SIMULATOR="1", NEURON_PLATFORM_TARGET_OVERRIDE="trn2", NEURON_LOGICAL_NC_CONFIG="2")
    import torch.distributed as dist
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=tp * dp)
    from merlin.serving.ergo.neuron.engine.model import ErgoEngine
    from merlin.serving.ergo.neuron.engine.neuron_ops import NeuronOps, make_coll
    from merlin.serving.ergo.neuron.engine.synth import Synth
    from merlin.serving.ergo.neuron.tests import test_neuron_ops_dp_cpu as T
    from merlin.serving.ergo.service.scheduler import Scheduler
    cfg, lay = T._cfg(tp), T._layout(tp, dp, cp)
    if impl == "fused" or os.environ.get("ATTN_LOCAL_D128"):  # the nkilib block: head_dim 128, 1 KV head per rank
        from merlin.serving.ergo.reference.config import tiny_config
        cfg = tiny_config(**dict(T.CFG, num_attention_heads=16, num_key_value_heads=tp, head_dim=128,
                                 hidden_size=2048))
    ops = NeuronOps(cfg, lay, rank, Synth(cfg, 3), T.GP + 1, 32, make_coll(lay, rank, cpu=True), torch.device("cpu"),
                    log=lambda *a: None, mm_dtype=getattr(torch, mm))
    ops.set_option("block", block)
    ops.set_option("block_prefill", block)
    ops.set_option("local_attn", impl)
    g = lay.attn_coords(rank)[0]
    eng = ErgoEngine(cfg, lay, ops, {g: ops}, groups=[g])
    sched = Scheduler(T._prof(bool(cp)), dp, cp=T._stripes(dp, cp), **T._split_kw(lay))
    import random
    rng = random.Random(0)
    for rid, n in enumerate((700, 90, 1100, 300, 40, 505)):  # windows cut mid-page; decodes cross 512 / page edges
        sched.add(rid, [rng.randrange(3, cfg.vocab_size) for _ in range(n)], 24, ignore_eos=True)
    rec = []
    while (b := sched.schedule()) is not None:
        t = eng.forward(b)
        sched.complete(b, t)
        rec.append((b.step, t))
    from merlin.serving.ergo.neuron.ops import attn_local as AL
    if rank == 0:
        with open(out_path, "wb") as f:
            pickle.dump((rec, AL.CPU_CALLS[0], list(AL.CHECK)), f)
        if AL.CHECK:
            w = sorted(AL.CHECK)[-5:]
            print("LOCAL_CHECK worst", w, "n", len(AL.CHECK), flush=True)
    dist.barrier()


@pytest.mark.parametrize("tp,dp,block,cp,mm", [(2, 4, 1, False, "bfloat16"), (2, 4, 4, True, "bfloat16"),
                                               (4, 2, 4, True, "bfloat16")])  # bf16 pools, as on device
def test_local_attn_nki_tokens(tmp_path, tp, dp, block, cp, mm):
    _ab(tmp_path, tp, dp, block, cp, mm, "nki", exact=True)


@pytest.mark.parametrize("tp,dp,block,cp", [(2, 4, 4, True), (2, 4, 1, False)])
def test_local_attn_fused_tokens(tmp_path, tp, dp, block, cp):
    """local_attn=fused (nkilib attention_block_tkg per local decode layer, bf16 internals) in the multi-rank engine:
    every call within 1 % of attn_body's math on the same inputs (0.4-0.6 %); tokens are reported, not asserted
    (the bf16 internals drift greedy decoding of the tiny random model; the device gates judge the real model)."""
    os.environ["ATTN_LOCAL_D128"] = "1"
    os.environ["ERGO_LOCAL_CHECK"] = "1"  # every fused call vs attn_body's math on the same inputs
    try:
        _ab(tmp_path, tp, dp, block, cp, "bfloat16", "fused", exact=False)
    finally:
        os.environ.pop("ATTN_LOCAL_D128", None)
        os.environ.pop("ERGO_LOCAL_CHECK", None)


def _ab(tmp_path, tp, dp, block, cp, mm, alt, exact):
    import torch.multiprocessing as mp
    toks = {}
    for impl in ("torch", alt):
        with socket.socket() as s_:
            s_.bind(("127.0.0.1", 0))
            port = s_.getsockname()[1]
        out = str(tmp_path / f"{impl}.pkl")
        ctx = mp.get_context("spawn")
        ps = [ctx.Process(target=_rank, args=(r, tp, dp, port, out, block, cp, impl, mm)) for r in range(tp * dp)]
        for p in ps:
            p.start()
        for p in ps:
            p.join(timeout=1800)
            assert p.exitcode == 0
        toks[impl], calls, chk = pickle.load(open(out, "rb"))
        if impl != "torch" and not exact:
            assert len(chk) > 50 and max(e for e, _, _ in chk) < 1e-2, (len(chk), sorted(chk)[-3:])
        assert (calls > 0) == (impl != "torch"), (impl, calls)
        ncalls = calls if impl != "torch" else 0
    n = len(toks["torch"])
    assert n > 20 and ncalls >= n // 2, (n, ncalls)
    diff = [i for i in range(n) if toks["torch"][i] != toks[alt][i]]
    print(f"LOCAL_AB {alt}: {n - len(diff)} of {n} steps identical", flush=True)
    if exact:
        assert not diff, (len(diff), n, toks["torch"][diff[0]], toks[alt][diff[0]])


class _DevW:
    """Stand-in for a Neuron device weight: only .cpu() / .device / .shape (j307: eager .t().contiguous() of a device
    tensor raises on Neuron lite, so set_option must transpose on the host)."""

    def __init__(self, t):
        self._t, self.device, self.shape = t, torch.device("cpu"), t.shape

    def cpu(self):
        return self._t


def test_set_option_fused_transposes_on_host(tmp_path):
    """local_attn=fused stores the local layers' wqkv transposed via the host (no device-tensor .t / .contiguous),
    and toggling back restores it exactly."""
    import socket as so
    import torch.distributed as dist
    from merlin.serving.ergo.neuron.engine.layout import LayoutConfig
    from merlin.serving.ergo.neuron.engine.neuron_ops import NeuronOps, make_coll
    from merlin.serving.ergo.neuron.engine.synth import Synth
    from merlin.serving.ergo.reference.config import tiny_config
    with so.socket() as s_:
        s_.bind(("127.0.0.1", 0))
        port = s_.getsockname()[1]
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=0, world_size=1)
    try:
        cfg = tiny_config(local_attention_window=512, num_hidden_layers=4, vocab_size=256, num_attention_heads=16,
                          num_key_value_heads=1, head_dim=128, hidden_size=2048)
        lay = LayoutConfig(name="cpu-1", replicas=1, attn_tp=1, attn_dp=1, moe_ep=1, dense_tp=1, lm_tp=1, cores=1)
        ops = NeuronOps(cfg, lay, 0, Synth(cfg, 3), 9, 8, make_coll(lay, 0, cpu=True), torch.device("cpu"),
                        log=lambda *a: None, mm_dtype=torch.bfloat16)
        loc = [Ld for Ld in ops.L if Ld.get("kind") == "local"]
        assert loc
        orig = [Ld["wqkv"].clone() for Ld in loc]
        for Ld in loc:
            Ld["wqkv"] = _DevW(Ld["wqkv"])
        ops.set_option("local_attn", "fused")
        for Ld, w in zip(loc, orig):
            assert torch.equal(Ld["wqkv"], w.t()) and Ld["wqkv"].is_contiguous()
            Ld["wqkv"] = _DevW(Ld["wqkv"])
        ops._spec_verify = True  # dspark verify launch: fused option uses fused_v
        assert ops._local_impl({"Tq": 1}) == "fused_v"
        ops._spec_verify = False
        ops.set_option("local_attn", "torch")
        for Ld, w in zip(loc, orig):
            assert torch.equal(Ld["wqkv"], w)
        ops._spec_verify = True
        assert ops._local_impl({"Tq": 1}) == "torch"
        ops._spec_verify = False
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("tp,dp,cp,sim", [(2, 4, "fp8", False), (2, 4, True, False), (2, 4, "fp8", True)])
def test_cp_dyn_flat_tokens(tmp_path, monkeypatch, tp, dp, cp, sim):
    """cp_dyn_flat (ERGO_CP_DYN_FLAT): multi-rank CP decode through the flat work list matches kslot math and tokens."""
    import glob
    import torch.multiprocessing as mp
    from merlin.serving.ergo.neuron.tests import test_neuron_ops_dp_cpu as T

    log = str(tmp_path / "flat")
    toks = {}
    for flat in ("0", "2"):
        monkeypatch.setenv("ERGO_CP_DYN_FLAT", flat)
        monkeypatch.setenv("ERGO_FLAT_CHECK", "1")
        monkeypatch.setenv("ERGO_FLAT_LOG", log)
        monkeypatch.setenv("ERGO_FLAT_SIM", "1" if sim else "0")
        with socket.socket() as s_:
            s_.bind(("127.0.0.1", 0))
            port = s_.getsockname()[1]
        out = str(tmp_path / f"flat{flat}.pkl")
        ctx = mp.get_context("spawn")
        ps = [ctx.Process(target=T._rank, args=(r, tp, dp, port, out, 1, cp)) for r in range(tp * dp)]
        for p in ps:
            p.start()
        for p in ps:
            p.join(timeout=600)
            assert p.exitcode == 0
        toks[flat] = [t for _, t in pickle.load(open(out, "rb"))[0]]
    errs = sorted(float(ln.split()[0]) for f in glob.glob(log + ".*") for ln in open(f))
    assert errs and errs[-1] < 1e-2, errs[-3:]
    assert toks["0"] == toks["2"]


def test_fused_batched_guard():
    """Refuse local_attn=fused/fusedn with BatchDrafter (j803); allow torch/nki and plain Drafter."""
    from types import SimpleNamespace
    from merlin.serving.ergo.dspark.batch_drafter import BatchDrafter
    from merlin.serving.ergo.neuron.engine.neuron_ops import fused_batched_guard

    bd = object.__new__(BatchDrafter)
    plain = SimpleNamespace()
    for bad in ("fused", "fusedn"):
        with pytest.raises(ValueError, match="j803"):
            fused_batched_guard(bad, bd)
        fused_batched_guard(bad, plain)
        fused_batched_guard(bad, None)
    for ok in ("torch", "nki"):
        fused_batched_guard(ok, bd)
    ops_bad = SimpleNamespace(options={"local_attn": "fused"})
    with pytest.raises(ValueError, match="j803"):
        BatchDrafter(ops_bad, None)

