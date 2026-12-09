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


@pytest.mark.parametrize("tp,dp,block,cp,mm", [(2, 4, 1, False, "float32"), (2, 4, 4, True, "float32")])
def test_local_attn_nkiv_tokens(tmp_path, tp, dp, block, cp, mm):
    """local_attn=nkiv (shared-window verify kernel, index tensors from begin) on plain decode launches: the tokens
    of the torch path (per-layer regions and 4-layer blocks). fp32 pools: the kernel's fp32 math (bf16 pools: bf16 P,
    ~1e-3 rel, which flips near-tied greedy tokens of the tiny random model; covered by test_local_verify_kernel)."""
    _ab(tmp_path, tp, dp, block, cp, mm, "nkiv", exact=True)


def _verify_case(B, groups, local_pages=64, D=128, tq=4, seed=0):
    """A launch of verify blocks / plain rows (groups: (p0, S) in row order; rows past sum(S): padding) on random
    pools; each request's positional pages map to distinct random pool pages; the rows' new K / V written first."""
    g = torch.Generator().manual_seed(seed)
    Kp = torch.randn(local_pages * 128, D, generator=g)
    Kp = (Kp * torch.rsqrt(Kp.pow(2).mean(-1, keepdim=True))).to(torch.bfloat16)
    Vp = torch.randn(local_pages * 128, D, generator=g).to(torch.bfloat16)
    free = torch.randperm(local_pages - 1, generator=g).tolist()
    rows = []
    for rid, (p0, S) in enumerate(groups):
        mp = {j: free.pop() for j in range(max(0, p0 - 511) // 128, (p0 + S - 1) // 128 + 1)}
        rows += [(rid, p0 + t, mp.__getitem__) for t in range(S)]
    q = torch.randn(B, tq, D, generator=g)
    q = q * torch.rsqrt(q.pow(2).mean(-1, keepdim=True)) * 1.5
    q[len(rows):] = float("nan")  # padding rows: garbage must not leak
    kn = torch.randn(B, D, generator=g)
    kn = (kn * torch.rsqrt(kn.pow(2).mean(-1, keepdim=True))).to(torch.bfloat16)
    vn = torch.randn(B, D, generator=g).to(torch.bfloat16)
    for b, (_, pos, page_of) in enumerate(rows):
        Kp[page_of(pos // 128) * 128 + pos % 128] = kn[b]
        Vp[page_of(pos // 128) * 128 + pos % 128] = vn[b]
    return q, kn, vn, Kp, Vp, rows


@pytest.mark.parametrize("B,groups,lp", [
    (32, [(5000, 7), (70000, 7), (1234, 7), (999, 7), (4100, 1), (777, 1), (90000, 1), (640, 1)], 128),  # S=7 mix
    (32, [(5000 + 333 * i, 4) for i in range(8)], 128),  # S=4: 8 blocks
    (16, [(128 * 9 + 122, 7), (128 * 30 + 127, 7), (128 * 4 + 125, 1), (128 * 50 + 124, 1)], 64),  # page cross
    (16, [(0, 7), (3, 7), (6, 1), (300, 1)], 64),  # short contexts incl. 0 .. 6
    (32, [(900, 7), (0, 1), (2000, 4), (128 * 7 + 126, 7), (515, 1), (60, 7)], 256),  # + padding rows, ring 256
    (8, [(700, 1), (800, 1), (3000, 6)], 64),
])
def test_local_verify_kernel(B, groups, lp):
    """local_verify_attn_kernel (NKI simulator) vs attn_body's torch math on the pool after the launch's write, at
    C32 per-rank shapes (tq 4, D 128): mixed S = 7 / 4 verify blocks, plain rows, padding rows (zero, no NaN), page
    crossings mid block, short contexts, ring wrap (random pool pages)."""
    from merlin.serving.ergo.neuron.ops import attn_local as AL
    q, kn, vn, Kp, Vp, rows = _verify_case(B, groups, local_pages=lp)
    sc = 128 ** -0.5
    prep = AL.verify_prep(rows, B, 4, lp - 1)
    o = AL.local_verify_attn(q, kn.view(B, 1, -1), vn.view(B, 1, -1), Kp.view(-1, 1, 128), Vp.view(-1, 1, 128), prep,
                             sc)
    nb = len(rows)
    ref = torch.zeros_like(o)
    for b, (_, pos, page_of) in enumerate(rows):
        sl = torch.tensor([page_of(x // 128) * 128 + x % 128 for x in range(max(0, pos - 511), pos + 1)])
        ref[b] = torch.softmax(q[b] @ Kp[sl].float().t() * sc, -1) @ Vp[sl].float()
    e = float((o[:nb] - ref[:nb]).norm() / ref[:nb].norm())
    assert e < 5e-3, e
    assert bool(torch.isfinite(o).all()) and float(o[nb:].abs().sum()) == 0.0
    # the in-SBUF reference (pool keys < block start + the group's own new K / V) is the same math
    r2 = AL._verify_core_ref(q, kn, vn, Kp, Vp, rows, B, sc)
    assert float((r2[:nb] - ref[:nb]).norm() / ref[:nb].norm()) < 1e-6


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
    for ok in ("torch", "nki", "nkiv"):
        fused_batched_guard(ok, bd)
    ops_bad = SimpleNamespace(options={"local_attn": "fused"})
    with pytest.raises(ValueError, match="j803"):
        BatchDrafter(ops_bad, None)


def test_nkiv_fallback_is_the_torch_core(monkeypatch, caplog):
    """95841b9: local_attn=nkiv past verify kernel limits (rows x tq > 128: no `lsw` index) falls back to the torch
    local core (bitwise attn_body torch output, never calling local_decode_attn) and logs NKIV FALLBACK once/bucket."""
    import logging
    import types

    from merlin.serving.ergo.neuron.engine import neuron_ops as NO
    from merlin.serving.ergo.neuron.ops import attn_local as AL

    def no_nki(*a, **k):
        raise AssertionError("local_attn=nki core ran for an nkiv fallback")

    monkeypatch.setattr(AL, "local_decode_attn", no_nki)
    torch.manual_seed(3)
    B, H, tq, kvh, D, Sk, P = 40, 64, 4, 1, 32, 24, 256
    x = torch.randn(B + 2, H)
    rows, out_rows = torch.arange(B), torch.arange(B)
    pos = torch.randint(30, 60, (B,))
    ang = (pos[:, None].float() * torch.rand(D // 2)).repeat_interleave(2, -1)
    cos, sin = ang.cos(), ang.sin()
    qpos = pos[:, None]
    slots_w = torch.randperm(P - 1)[:B]
    slots_r = torch.randint(0, P - 1, (B, Sk))
    slots_r[:, -1] = slots_w
    kpos = (pos[:, None] - torch.arange(Sk - 1, -1, -1)[None]).clamp_min(0)
    wqkv = (torch.randn((tq + 2 * kvh) * D, H) * 0.2).to(torch.bfloat16)
    wo_T = (torch.randn(tq * D, H) * 0.2).to(torch.bfloat16)
    outs = []
    for impl in ("torch", "nkiv"):
        torch.manual_seed(9)
        Kp, Vp = (torch.randn(P, kvh, D) * 0.5).to(torch.bfloat16), (torch.randn(P, kvh, D) * 0.5).to(torch.bfloat16)
        a_out = torch.zeros(B + 2, H)
        NO.attn_body(x, rows, out_rows, cos, sin, qpos, slots_w, slots_r, kpos, torch.ones(H), wqkv, torch.ones(D),
                     torch.ones(D), wo_T, Kp, Vp, a_out, B=B, Tq=1, tq=tq, kvh=kvh, D=D, eps=1e-6, local=True,
                     scale=D ** -0.5, ar=lambda t, name: t, ag=lambda t, name: t, local_impl=impl)
        outs.append((Kp, Vp, a_out))
    for a, b in zip(*outs):
        assert torch.equal(a, b)
    ops = types.SimpleNamespace(tq=tq, kvh=kvh, cfg=types.SimpleNamespace(head_dim=128), lp=64, options={})
    big = {"B": 64, "Tq": 1, "idx": {}}  # rows x tq > 128: no `lsw`
    NO.NeuronOps._verify_index(ops, big, [])
    assert "lsw" not in big["idx"]
    ok = {"B": 32, "Tq": 1, "idx": {"lsw": {"tab": None}}}
    ahead = {"B": 16, "Tq": 1, "idx": {}}  # launch without index (e.g. ahead-verify)
    pre = {"B": 1, "Tq": 1024, "idx": {}}  # prefill: ignored by _nkiv_log
    with caplog.at_level(logging.WARNING, logger="ergo.service"):
        for _ in range(3):
            NO.NeuronOps._nkiv_log(ops, [big, ok, ahead, pre])
        ops.options["attn_cur_kv"] = 1
        NO.NeuronOps._nkiv_log(ops, [ok])
    msgs = [r.message for r in caplog.records]
    assert [m for m in msgs if m.startswith("NKIV ACTIVE")] == ["NKIV ACTIVE rows 32 tq 4"], msgs
    fb = [m for m in msgs if m.startswith("NKIV FALLBACK")]
    assert len(fb) == 3 and "rows 64" in fb[0] and "past the verify kernel's limits" in fb[0], fb
    assert "rows 16" in fb[1] and "no shared-window index" in fb[1] and "attn_dbg / attn_cur_kv" in fb[2], fb


