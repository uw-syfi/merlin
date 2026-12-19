"""Plan 165 route c: the decode MoE world row gather's rank slice (ops/rank_select.py, EngineConfig.row_select "dma").

  - the self-test's planted words (-0.0, +-inf, NaN payloads, subnormals) are in every block and the blocks differ;
  - the start-up self-test passes, catches a wrong block and the forms that are not bit exact (an arithmetic one-hot,
    a NaN canonicalization, one flipped word), checks the index_select side too, fails under its name on an error,
    and releases its compiled functions when it returns (no program of it stays loaded);
  - EngineConfig refuses "dma" where it does not apply, and route b ("bitsel": not served, not kept); only the PD
    decode profiles read FLASHNEXT_ROW_SELECT (default "index");
  - with the field on only the decode-like MoE blocks' ".moe.ag" stages change (they read tp_index instead of
    tp_rank), the prefill-like phases keep index_select; world_gather_rows' two paths give the same rows;
  - rank_select.rank_block / rank_select_nki.rank_block_kernel: the kernel under the repo's CPU NKI verifier (SDK 2.33
    invariants: B07 bounds on every DMA, no oob skip) and in the NKI simulator (the task image) equals parts[r] bit
    for bit at every served row count, LNC1 and LNC2, every r; an r outside [0, R) is an error; the dynamic offset
    addresses only the HBM input; the kernel compiles with neuronx-cc (P165_COMPILE=1, a compile token);
  - bench_pd_decode --rowsel-ab (stage 3): plan 165's frozen verdict lines on synthetic ranks (GO, every KILL line,
    NEITHER, INVALID for each missing piece), the switch evidence on the real stage lists, the command line.
"""

from __future__ import annotations

import importlib.util
import sys
import types
from types import SimpleNamespace

import pytest
import torch

_STUB = importlib.util.find_spec("libtorch_neuronx_lite") is None  # the engine module imports it (as the chain tests)
if _STUB:
    sys.modules["libtorch_neuronx_lite"] = types.ModuleType("libtorch_neuronx_lite")

from merlin.serving.qwen3_8_flash_next.neuron.engine import program as prog  # noqa: E402
from merlin.serving.qwen3_8_flash_next.neuron.engine.config import ROW_SELECT_ENV, EngineConfig  # noqa: E402
from merlin.serving.qwen3_8_flash_next.neuron.engine.engine import Engine  # noqa: E402

if _STUB:
    del sys.modules["libtorch_neuronx_lite"]
from merlin.serving.qwen3_8_flash_next.neuron.ops import rank_select as rs  # noqa: E402
from merlin.serving.qwen3_8_flash_next.neuron.tests import _nki_cpu_verifier as ver  # noqa: E402
from merlin.serving.qwen3_8_flash_next.service.profiles import PROFILES  # noqa: E402

B24 = "PD_DECODE_8C_B24_V2G_K3_FP8KV_LA"
B16 = "PD_DECODE_8C_B16_V2G_K3_FP8KV_LA"


def _u16(v):
    return v - 65536 if v >= 32768 else v


def test_planted_bits():
    x = rs.planted_bits(96, 2560, 4)
    blocks = x.reshape(4, -1)
    for b in range(4):  # every block holds every planted word (+-0.0, +-inf, NaN payloads, subnormals) and differs
        have = set(blocks[b].tolist())
        assert all(_u16(v) in have for v in rs.PLANTED), b
    assert len({tuple(blocks[b][:64].tolist()) for b in range(4)}) == 4
    with pytest.raises(ValueError):
        rs.planted_bits(10, 8, 4)


def test_self_test_compile_fn_and_index_side(monkeypatch):
    seen = []

    def compile_fn(fn):
        seen.append(fn.__name__)
        return fn

    rs.self_test("cpu", (64,), 256, 4, compile_fn=compile_fn, log=lambda m: None)
    assert len(seen) == 2  # one compiled rank_block and one compiled index_select per row count
    real = torch.Tensor.index_select

    def bad_index(self, dim, idx):  # the reference side is checked against the host too
        out = real(self, dim, idx).clone()
        out.view(torch.int16)[0, 0, 0] ^= 0x10
        return out

    monkeypatch.setattr(torch.Tensor, "index_select", bad_index)
    with pytest.raises(RuntimeError):
        rs.self_test("cpu", (64,), 256, 4, log=lambda m: None)


def test_self_test_error_fails_under_its_name():
    """A compile or run error inside the check fails it under its name (the bench reads a construct error naming
    "rank_select self-test" as a failed self-test: a KILL, not missing evidence); bad arguments stay ValueError."""
    def compile_fn(fn):
        if fn.__code__.co_name == "rank_select_block_n64":
            raise RuntimeError("neuronx-cc exit 70")
        return fn

    lines = []
    with pytest.raises(RuntimeError, match=r"rank_select self-test error at N 64 after 8 checks: RuntimeError: neu"):
        rs.self_test("cpu", (16, 64), 256, 4, compile_fn=compile_fn, log=lines.append)
    assert any("ERROR at N 64" in m for m in lines)
    with pytest.raises(ValueError, match="not a multiple"):
        rs.self_test("cpu", (16, 66), 256, 4, log=lambda m: None)


def test_self_test_releases_its_compiled_functions(monkeypatch):
    """Every compiled function is on a code object of its own and dies with the self-test (dynamo, eager backend):
    no compiled program of the start-up check stays loaded in the engine. rank_block is a plain index_select here
    (dynamo traces it; the kernel's own paths have their tests below)."""
    import gc
    import weakref

    refs, names = [], []

    def compile_fn(fn):
        refs.append(weakref.ref(fn))
        names.append(fn.__code__.co_name)
        return torch.compile(fn, backend="eager", fullgraph=True, dynamic=False)

    monkeypatch.setattr(rs, "rank_block", lambda parts, idx: parts.index_select(0, idx.reshape(1).long())[0])
    rep = rs.self_test("cpu", (16, 64), 256, 4, compile_fn=compile_fn, log=lambda m: None)
    gc.collect()
    assert rep["ok"] and rep["checks"] == 16
    assert names == ["rank_select_block_n16", "rank_select_index_n16", "rank_select_block_n64",
                     "rank_select_index_n64"]
    assert all(r() is None for r in refs), [n for n, r in zip(names, refs) if r() is not None]


# ---------------------------------------------------------------------------- route c: rank_block ("dma")
SERVED_N = (8, 12, 16, 24, 32, 48, 64, 96)  # the B16 / B24 engines' row counts (row_select_rows)


def _sim_ready():
    return all(importlib.util.find_spec(m) is not None for m in ("nki", "numpy", "ml_dtypes"))


@pytest.fixture(scope="module")
def cpu_kernel():
    """rank_select_nki under the repo's CPU NKI verifier (restoring the ops package afterwards: mock-bound kernels
    must not leak into the real simulator's imports)."""
    snap = ver.snapshot_package("merlin.serving.qwen3_8_flash_next.neuron.ops")
    saved = set(sys.modules)
    try:
        yield ver.load_nki_module("rank_select_nki.py")
    finally:
        ver._LOADED_MODS.pop("rank_select_nki.py", None)
        for k in set(sys.modules) - saved:
            if k.startswith("_rank_select_nki"):
                sys.modules.pop(k, None)
        ver.restore_package(snap)


@pytest.mark.parametrize("n", SERVED_N)
@pytest.mark.parametrize("nprog", [1, 2])
def test_rank_block_kernel_cpu_verifier(cpu_kernel, n, nprog):
    """Every r, bit for bit (planted -0.0, +-inf, NaN payloads, subnormals), 1 + QUEUES DMAs per program, the SDK 2.33
    invariants of the repo's verifier (B07: every access in bounds, no oob skip)."""
    parts = rs.planted_bits(n, 2560, 4).view(torch.bfloat16).reshape(4, -1)
    for r in range(4):
        got, st = ver.run_nki_lnc2(cpu_kernel.rank_block_kernel, parts, rs.rank_index(4, r), nprog=nprog,
                                   return_stats=True)
        assert got.dtype == torch.bfloat16 and tuple(got.shape) == (1, parts.shape[1])
        assert torch.equal(got.reshape(-1).view(torch.int16), parts[r].view(torch.int16)), (n, nprog, r)
        assert st["dma_copy_calls"] == nprog * (1 + cpu_kernel.QUEUES) and st["fori_loops"] == 0
        assert st["sbuf_alloc_bytes_per_part"] == 4  # the index only: the block never passes through SBUF


@pytest.mark.parametrize("bad", [4, 5, -1])
def test_rank_block_kernel_out_of_range_is_an_error(cpu_kernel, bad):
    parts = rs.planted_bits(64, 2560, 4).view(torch.bfloat16).reshape(4, -1)
    with pytest.raises(RuntimeError, match="B07 OOB"):
        ver.run_nki_lnc2(cpu_kernel.rank_block_kernel, parts, torch.tensor([[bad]], dtype=torch.int32), nprog=2)


def test_rank_block_kernel_refuses_bad_shapes(cpu_kernel):
    parts = rs.planted_bits(64, 2560, 4).view(torch.bfloat16).reshape(4, -1)
    with pytest.raises(RuntimeError, match="idx"):
        ver.run_nki_lnc2(cpu_kernel.rank_block_kernel, parts, torch.tensor([[1, 2]], dtype=torch.int32), nprog=2)
    with pytest.raises(RuntimeError, match="multiple"):  # F = 6 over 2 programs x 2 queues
        ver.run_nki_lnc2(cpu_kernel.rank_block_kernel, parts[:, :6].contiguous(), rs.rank_index(4, 0), nprog=2)


def test_rank_block_kernel_source_rules():
    """The kernel file, statically: the dynamic offset (scalar_offset) only on `parts` (the HBM kernel input; a
    dynamic-offset DMA whose source is SBUF returns garbage on the device), every dma_copy at oob_mode error (no skip,
    B07), the data DMAs on HWDGE, no loop, no arithmetic engine op, no dtype change (no .view / dtype= in an ap)."""
    import ast
    from pathlib import Path

    src = (Path(rs.__file__).resolve().parent / "rank_select_nki.py").read_text()
    tree = ast.parse(src)
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "rank_block_kernel")
    calls = [n for n in ast.walk(fn) if isinstance(n, ast.Call)]
    names = [ast.unparse(c.func) for c in calls]
    dma = [c for c, nm in zip(calls, names) if nm == "nisa.dma_copy"]
    assert len(dma) == 2  # the index load, the block copy (per queue)
    for c in dma:
        kw = {k.arg: ast.unparse(k.value) for k in c.keywords}
        assert kw.get("oob_mode") == "err", kw
    aps = [c for c in calls if isinstance(c.func, ast.Attribute) and c.func.attr == "ap"]
    dyn = [c for c in aps if any(k.arg in ("scalar_offset", "vector_offset") for k in c.keywords)]
    assert [ast.unparse(c.func.value) for c in dyn] == ["parts"]
    assert all(k.arg != "dtype" for c in aps for k in c.keywords)
    copy = next(c for c in dma if "parts.ap" in ast.unparse(c))
    kw = {k.arg: ast.unparse(k.value) for k in copy.keywords}
    assert kw["dge_mode"] == "hw" and kw["engine"] == "eng"
    assert "hw, err = nisa.dge_mode.hwdge, nisa.oob_mode.error" in src and "skip" not in src.split('"""')[-1]
    banned = {"nisa.tensor_tensor", "nisa.tensor_scalar", "nisa.tensor_copy", "nisa.activation", "nisa.nc_transpose",
              "nisa.nc_matmul", "nl.fori_loop", "nl.affine_range", "nl.sequential_range"}
    assert not banned & set(names), banned & set(names)
    assert not any(isinstance(n, (ast.While,)) for n in ast.walk(fn))


@pytest.mark.skipif(not _sim_ready(), reason="needs nki + numpy + ml_dtypes (the task image)")
@pytest.mark.parametrize("nprog", [1, 2])
def test_rank_block_nki_simulate(monkeypatch, nprog):
    """The kernel in the NKI simulator: parts[r] bit for bit at every served N and r (NaN payloads kept), the
    caller's tensor untouched (the simulator writes its inputs back through a float cast: rank_block_host passes
    copies), and r outside [0, R) an error."""
    import os

    monkeypatch.setenv("NEURON_PLATFORM_TARGET_OVERRIDE", os.environ.get("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2"))
    for n in SERVED_N:
        x = rs.planted_bits(n, 2560, 4).view(torch.bfloat16)
        before = x.view(torch.int16).clone()
        parts = x.reshape(4, n // 4, 2560)
        for r in range(4):
            got = rs.rank_block_host(parts, rs.rank_index(4, r), nprog=nprog, sim=True)
            assert got.shape == parts[r].shape and got.dtype == torch.bfloat16
            assert torch.equal(got.view(torch.int16), parts[r].view(torch.int16)), (n, nprog, r)
        assert torch.equal(x.view(torch.int16), before)
    with pytest.raises(Exception):
        rs.rank_block_host(parts, torch.tensor([[4]], dtype=torch.int32), nprog=nprog, sim=True)


def test_rank_block_host_paths(monkeypatch):
    parts = rs.planted_bits(64, 256, 4).view(torch.bfloat16).reshape(4, 16, 256)
    for r in range(4):
        got = rs.rank_block(parts, rs.rank_index(4, r))  # a host tensor: rank_block_host
        assert torch.equal(got.view(torch.int16), parts[r].view(torch.int16))
        ref = rs.rank_block_host(parts, rs.rank_index(4, r), sim=False)
        assert torch.equal(ref.view(torch.int16), parts[r].view(torch.int16))
    for bad in (torch.tensor([1], dtype=torch.int32), torch.tensor([[1]], dtype=torch.int64)):
        with pytest.raises(TypeError):
            rs.rank_block(parts, bad)
    monkeypatch.setattr(rs, "_sim_kernel", lambda: None)
    with pytest.raises(RuntimeError, match="sim needs nki"):
        rs.rank_block_host(parts, rs.rank_index(4, 0), sim=True)
    got = rs.rank_block_host(parts, rs.rank_index(4, 3))  # sim None: the torch reference
    assert torch.equal(got.view(torch.int16), parts[3].view(torch.int16))


def test_rank_index_and_kernel_key():
    t = rs.rank_index(4, 3)
    assert t.dtype == torch.int32 and tuple(t.shape) == (1, 1) and int(t) == 3
    for bad in (-1, 4):
        with pytest.raises(ValueError):
            rs.rank_index(4, bad)
    h = rs.kernel_source_hash()
    assert len(h) == 10 and int(h, 16) >= 0
    if rs._KERNEL is not None:  # B03: the wrapped kernel's qualname (the NEFF cache key) carries the file's hash
        from merlin.serving.qwen3_8_flash_next.neuron.ops import rank_select_nki as K

        assert K.rank_block_kernel.__qualname__ == f"rank_block_kernel_{h}"


def test_self_test_dma_mode(monkeypatch):
    sim = []
    real = rs._sim_kernel

    def counted():
        k = real()
        sim.append(k is not None)
        return k

    monkeypatch.setattr(rs, "_sim_kernel", counted)
    rep = rs.self_test("cpu", (12, 24, 48, 96), 2560, 4, log=lambda m: None)
    assert rep["ok"] and rep["mode"] == "dma" and rep["checks"] == 2 * 4 * 4 and rep["index_dtype"] == "int32"
    assert rep["rows"] == [12, 24, 48, 96] and rep["planted"] == len(rs.PLANTED)
    assert len(sim) == 16 and all(sim) == _sim_ready()  # the task image runs the kernel in the NKI simulator
    names = []
    rs.self_test("cpu", (64,), 256, 4, compile_fn=lambda f: names.append(f.__code__.co_name) or f,
                 log=lambda m: None)
    assert names == ["rank_select_block_n64", "rank_select_index_n64"]


def _masked_sum(parts, idx):  # an arithmetic one-hot form: loses -0.0, and NaN / inf leak across the blocks
    w = torch.zeros(parts.shape[0], dtype=torch.float32)
    w[int(idx.reshape(-1)[0])] = 1.0
    return (parts.float() * w.view(-1, *([1] * (parts.dim() - 1)))).sum(0).to(parts.dtype)


@pytest.mark.parametrize("bad", ["wrong_rank", "masked_sum", "one_word", "nan_canon"])
def test_self_test_dma_catches(monkeypatch, bad):
    orig = rs.rank_block

    def block(parts, idx):
        if bad == "wrong_rank":
            return orig(parts, (idx + 1) % parts.shape[0])
        if bad == "masked_sum":
            return _masked_sum(parts, idx)
        out = orig(parts, idx).clone()
        if bad == "nan_canon":
            out.view(torch.int16)[torch.isnan(out)] = 0x7FC0
        else:
            out.view(torch.int16)[-1, -1] ^= 1
        return out

    monkeypatch.setattr(rs, "rank_block", block)
    lines = []
    with pytest.raises(RuntimeError, match="rank_select self-test failed"):
        rs.self_test("cpu", (64, 96), 2560, 4, log=lines.append)
    assert any("MISMATCH" in m and "rank_block" in m for m in lines)


@pytest.mark.skipif(not _sim_ready() or not __import__("os").environ.get("P165_COMPILE")
                    or __import__("shutil").which("neuronx-cc") is None,
                    reason="neuronx-cc compile of the kernel: set P165_COMPILE=1 (needs a compile token)")
@pytest.mark.parametrize("n", [16, 24, 64, 96])
def test_rank_block_kernel_compiles(n, tmp_path, monkeypatch):
    """neuronx-cc at LNC2 (the served grid), the engine's qualname form: no lowered DMA at oob skip, and DMAs only
    (no compute instruction on any engine for the block)."""
    import ml_dtypes
    import nki
    import numpy as np
    from nki.framework.compiled import StandaloneKernel

    from merlin.serving.qwen3_8_flash_next.neuron.ops import rank_select_nki as K

    monkeypatch.setenv("NEURON_LOGICAL_NC_CONFIG", "2")
    monkeypatch.setenv("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")
    monkeypatch.chdir(tmp_path)  # neuronx-cc writes into its cwd
    parts = rs.planted_bits(n, 2560, 4).view(torch.bfloat16).reshape(4, -1)
    a = (parts.view(torch.uint8).numpy().copy().view(ml_dtypes.bfloat16).reshape(parts.shape),
         rs.rank_index(4, 1).numpy().copy())
    k = nki.jit(K.rank_block_kernel)._to_subclass(StandaloneKernel, target="trn2", _enable_simulation=False,
                                                  _executor=lambda *a, **kw: None, artifacts_dir=str(tmp_path))
    k[2](*a)
    mlir = (tmp_path / "module.mlir").read_text()
    assert mlir.count("oob_is_err=false") == 0 and mlir.count("oob_is_err=true") > 0
    assert len(sorted(tmp_path.rglob("*.neff"))) >= 1


def test_config_refuses_where_dma_does_not_apply():
    mode = "dma"
    kw = PROFILES[B24].engine_kwargs()
    assert kw["row_select"] == "index"
    assert EngineConfig(**dict(kw, row_select=mode)).row_select == mode
    for bad in ("mask", "bitsel"):  # route b ("bitsel") was not served and is not kept
        with pytest.raises(ValueError, match="row_select"):
            EngineConfig(**dict(kw, row_select=bad))
    with pytest.raises(ValueError, match="row_select"):  # one TP group (world == tp): no world row slice
        EngineConfig(**dict(PROFILES["AGENTX_2CHIP"].engine_kwargs(), row_select=mode))
    pre = PROFILES["AGENTX_PD16_200M_B24_K3_T4096"].pool_profile("prefill").engine_kwargs()
    assert pre["tp_collective"] == "reduce_scatter_all_gather"
    with pytest.raises(ValueError, match="row_select"):  # sequence parallel gathers each rank's slice whole
        EngineConfig(**dict(pre, row_select=mode))
    with pytest.raises(ValueError, match="row_select"):
        EngineConfig(**dict(kw, row_select=mode, moe_dispatch="all_to_all"))


def test_profiles_opt_in_by_env_only(monkeypatch):
    monkeypatch.delenv(ROW_SELECT_ENV, raising=False)
    for name in (B24, B16):
        assert PROFILES[name].engine_kwargs()["row_select"] == "index"
    monkeypatch.setenv(ROW_SELECT_ENV, " ")
    assert PROFILES[B24].engine_kwargs()["row_select"] == "index"
    monkeypatch.setenv(ROW_SELECT_ENV, "dma")
    for name in (B24, B16):
        assert EngineConfig(**PROFILES[name].engine_kwargs()).row_select == "dma"
    for name in ("AGENTX_2CHIP",):  # main's non-PD profiles do not read the env
        if name in PROFILES:
            assert PROFILES[name].engine_kwargs().get("row_select", "index") == "index"
    pd = PROFILES["AGENTX_PD16_200M_B24_K3_T4096"]
    assert pd.pool_profile("prefill").engine_kwargs().get("row_select", "index") == "index"


@pytest.fixture(scope="module")
def text_cfg():
    from merlin.serving.qwen3_8_flash_next.service import pd_geometry

    cfg, _ = pd_geometry.text_config(None)
    return cfg


def _weights(cfg):
    layers = {i: dict({"kind": "qsa" if cfg.is_attention(i) else "gdn"}, **({"ple": {}} if i in cfg.ple_layer_ids
                                                                            else {}))
              for i in range(cfg.num_hidden_layers)}
    return {"layers": layers, "mtp": {"kind": "qsa"}}


def _rows(st):
    return [(s.name, s.kind, tuple(s.reads), tuple(s.writes), s.layer, s.part, s.seg) for s in st]


@pytest.mark.parametrize("mode,key", [("dma", "tp_index")])
@pytest.mark.parametrize("name", [B24, B16])
def test_only_the_decode_moe_ag_stages_change(text_cfg, name, mode, key):
    kw = PROFILES[name].engine_kwargs()
    off, on = EngineConfig(**kw), EngineConfig(**dict(kw, row_select=mode))
    w, k = _weights(text_cfg), off.mtp_k
    n = text_cfg.num_hidden_layers
    lists = {"chain": lambda e: prog.build_chain_stages(e, text_cfg, w, k + 1),
             "decode": lambda e: prog.build_stages(e, text_cfg, w, "decode", k + 1),
             "mtp_decode": lambda e: prog.build_mtp_stages(e, text_cfg, w, "mtp_decode"),
             "prefill": lambda e: prog.build_stages(e, text_cfg, w, "prefill", 1),
             "mtp_prefill": lambda e: prog.build_mtp_stages(e, text_cfg, w, "mtp_prefill")}
    want = {"chain": [f"L{i}.moe.ag" for i in range(n)] + ["Lmtp.moe.ag"] + [f"p{i}.Lmtp.moe.ag" for i in
                                                                               range(2, k + 1)],
            "decode": [f"L{i}.moe.ag" for i in range(n)], "mtp_decode": ["Lmtp.moe.ag"], "prefill": [],
            "mtp_prefill": []}
    for lk, build in lists.items():
        a, b = _rows(build(off)), _rows(build(on))
        assert [r[0] for r in a] == [r[0] for r in b], lk
        changed = [(x, y) for x, y in zip(a, b) if x != y]
        assert [x[0] for x, _ in changed] == want[lk], lk
        for x, y in changed:
            assert x[2].count("tp_rank") == 1 and "tp_index" not in x[2]
            assert y[2] == tuple(key if r == "tp_rank" else r for r in x[2]) and x[3] == y[3]
        if lk.endswith("prefill"):  # the prefill-like world gathers keep index_select on tp_rank
            assert any("tp_rank" in r[2] for r in b) and not any(key in r[2] for r in b)
    regs = prog.group_regions(prog.build_chain_stages(on, text_cfg, w, k + 1), "block12_fast0", ("chain.out",))
    assert any(key in r.inputs for r in regs)


@pytest.mark.parametrize("n", [12, 16, 24, 30, 48, 64, 96])
def test_world_gather_rows_paths_agree(monkeypatch, n):
    monkeypatch.setattr(prog, "_all_gather", lambda t, scope: t)  # the rank's own slice (the gather is the same op)
    lay = prog.Layout(32, 4, True, True)
    x = rs.planted_bits(lay.slice_rows(n), 64, 4)[:n].view(torch.bfloat16)
    for r in range(4):
        a = prog.world_gather_rows(x, lay, torch.tensor([r]))
        c = prog.world_gather_rows(x, lay, None, tp_index=rs.rank_index(4, r))
        assert torch.equal(a.view(torch.int16), c.view(torch.int16)), (n, r)


@pytest.mark.parametrize("name,rows", [(B24, (16, 24, 64, 96)), (B16, (8, 16, 32, 64))])  # B24: buckets 16, 24
def test_engine_self_test_rows(name, rows):
    e = EngineConfig(**dict(PROFILES[name].engine_kwargs(), row_select="dma"))
    assert Engine.row_select_rows(SimpleNamespace(ecfg=e, lay=prog.layout_of(e))) == rows


# ---------------------------------------------------------------------------- bench_pd_decode --rowsel-ab (stage 3)
ROWSEL_ARM = "block12_fast0"


def _rowsel_timing(arms=10, b24=(78.40, 76.80), b16=(61.20, 59.40), drop=()):
    """Synthetic --rowsel-ab timing: `arms` arms per flag interleaved (0, 1, 0, 1, ...), busy ms per step per flag
    (flag 0 index, flag 1 dma) at B24 and B16 x 262k, a small spread; drop: keys left out (a failed arm)."""
    T, seen = {}, {}
    for i in range(2 * arms):
        f = i % 2
        sfx = "b" * seen.get(f, 0)
        seen[f] = seen.get(f, 0) + 1
        for tag, (v0, v1) in (("", b24), (".b16", b16)):
            v = (v1 if f else v0) + 0.02 * ((i * 7) % 5 - 2)
            k = f"262144{tag}.rs{f}{sfx}.{ROWSEL_ARM}"
            if k not in drop:
                T[k] = dict(busy_ms_med=v, wall_ms_med=v + 4, wall_ms_rank0=v + 4, span_ms_med=v + 1, ranks_ok=32)
    return T


def _rowsel_reads(f, wrong=False):
    m = (f == 1) != wrong
    from merlin.serving.qwen3_8_flash_next.neuron.bench import bench_pd_decode as BD

    return dict(row_select=BD.ROWSEL_MODES[f], decode=dict(ag=48, tp_index=48 if m else 0, tp_rank=0 if m else 48),
                chain=dict(ag=51, tp_index=51 if m else 0, tp_rank=0 if m else 51))


def _rowsel_ranks(T, st=True, s1_error=None, dig=lambda k: ["x", "y"], suites_equal=True, nonfinite=(0, 0),
                  hbm=(400_000_000, 400_004_096), st_hbm=1_000_000, sw=None, ranks=None, oracle_error=False,
                  hbm_skipped=None):
    """Synthetic --rowsel-ab rank rows (what pd_rank saves): the self-test report (with the device bytes it left), the
    suites per rank, the switches (rank 0's), the HBM each flag's fresh chain build added, the timed steps' ids
    digests. oracle_error: flag 0's oracle raised (its logits comparison then reads unequal)."""
    from merlin.serving.qwen3_8_flash_next.neuron.bench import bench_pd_decode as BD

    if sw is None:
        sw = [dict(flag=f, ok=True, restored=i > 1, front_reads_tp_rank=_rowsel_reads(f))
              for i, f in enumerate((0, 1, 0, 1))]
    suites = dict(equal=suites_equal, cmp={"oracle_logits": dict(equal=suites_equal, steps=[9, 9]),
                                           "al.greedy": dict(equal=True), "al.sampled": dict(equal=True),
                                           "oracle.greedy": dict(equal=True)},
                  flag1=dict(oracle_nonfinite=nonfinite[1]), flag0=dict(oracle_nonfinite=nonfinite[0]))
    if oracle_error:
        suites["flag0"] = dict(oracle_error="RuntimeError: x")
        suites["cmp"]["oracle_logits"] = dict(equal=False, steps=[0, 9])
    rows = []
    for r in (range(BD.WORLD) if ranks is None else ranks):
        h = {"0": dict(chain_bytes=hbm[0]), "1": dict(chain_bytes=hbm[1])} if hbm else {}
        if hbm_skipped:  # rowsel_hbm did not build (dropping both chain sets freed too little)
            h = dict(switch0=dict(chain_bytes=hbm[0] if hbm else 1), skipped=hbm_skipped)
        if s1_error:  # the engine raised at construction (its start-up self-test): no further section
            rows.append(dict(rank=r, s1_error=s1_error, rowsel_ab=dict(built="dma", hbm={})))
            continue
        rep = dict(ok=st, rows=[16, 24, 64, 96], checks=32, s=1.2)
        if st_hbm is not None:
            rep.update(hbm_before=5_000_000_000, hbm_after=5_000_000_000 + st_hbm, hbm_bytes=st_hbm)
        rows.append(dict(rank=r, row_select_self_test=rep if st is not None else None,
                         rowsel_ab=dict(built="dma", hbm=h),
                         rs_ab=dict(suites=suites, built_flag1=_rowsel_reads(1), switches=sw),
                         timing={k: dict(ids_digest=dig(k)) for k in T}))
    return rows


def _rowsel_args():
    return SimpleNamespace(main_b=24, rs_b=16, chain=(ROWSEL_ARM,), chain_buckets=(262144,), ab_kind="rowsel")


def _rowsel_verdict(T, ranks, rc=0):
    from merlin.serving.qwen3_8_flash_next.neuron.bench import bench_pd_decode as BD

    return BD.rs_summary(dict(timing=T, rc=rc), ranks, _rowsel_args())


ROWSEL_CASES = [  # (name, timing kwargs, ranks kwargs, rc, verdict prefix, substring, exits non-zero)
    ("GO", {}, {}, 0, "GO", "B16 1.8", False),
    ("KILL: timed ids differ", {}, dict(dig=lambda k: ["x", "z"] if ".rs1" in k else ["x", "y"]), 0, "KILL",
     "timed ids digests differ", True),
    ("KILL: suites differ", {}, dict(suites_equal=False), 0, "KILL", "suites differ", True),
    ("KILL: self-test raised", {}, dict(s1_error="RuntimeError: rank_select self-test failed (4 of 32 checks)"), 0,
     "KILL", "self-test failed", True),
    ("KILL: self-test report not ok", {}, dict(st=False), 0, "KILL", "self-test failed", True),
    ("KILL: nonfinite logits", {}, dict(nonfinite=(0, 3)), 0, "KILL", "nonfinite", True),
    ("KILL: hang", {}, {}, 124, "KILL", "hang", True),
    ("KILL: HBM +0.06 GB", {}, dict(hbm=(400_000_000, 460_000_000)), 0, "KILL", "HBM", True),
    ("KILL: speed (B16 0.40, B24 0.20)", dict(b24=(78.40, 78.20), b16=(61.20, 60.80)), {}, 0, "KILL", "saved B16",
     False),
    ("NEITHER: B24 0.20 alone", dict(b24=(78.40, 78.20)), {}, 0, "NEITHER", "B24 0.200", False),
    ("NEITHER: B24 0.70", dict(b24=(78.40, 77.70)), {}, 0, "NEITHER", "B24 0.700", False),
    ("NEITHER: HBM +0.03 GB", {}, dict(hbm=(400_000_000, 430_000_000)), 0, "NEITHER", "HBM +0.03", False),
    ("NEITHER: the self-test left 25 MB", {}, dict(st_hbm=25_000_000), 0, "NEITHER", "HBM +0.025", False),
    ("KILL: the self-test left 60 MB", {}, dict(st_hbm=60_000_000), 0, "KILL", "HBM", True),
    ("INVALID: an oracle raised (no comparison)", {}, dict(oracle_error=True), 0, "INVALID", "suites compared on 0",
     True),
    ("INVALID: the self-test's bytes not read", {}, dict(st_hbm=None), 0, "INVALID", "HBM at ready not measured",
     True),
    ("INVALID: a switch left index in force", {},
     dict(sw=[dict(flag=f, ok=True, restored=i > 1, front_reads_tp_rank=_rowsel_reads(f, wrong=f == 1 and i == 1))
              for i, f in enumerate((0, 1, 0, 1))]), 0, "INVALID", "switch", True),
    ("INVALID: no flag-1 arm at B16", dict(drop={f"262144.b16.rs1{'b' * i}.{ROWSEL_ARM}" for i in range(10)}), {}, 0,
     "INVALID", "0 complete flag-1 arms at B16", True),
    ("INVALID: 4 flag-0 arms at B24", dict(drop={f"262144.rs0{'b' * i}.{ROWSEL_ARM}" for i in range(4, 10)}), {}, 0,
     "INVALID", "4 complete flag-0 arms at B24", True),
    ("INVALID: HBM not measured", {}, dict(hbm=None), 0, "INVALID", "HBM at ready not measured", True),
    ("INVALID: flag 1's build loaded nothing", {}, dict(hbm=(400_000_000, 1_000_000)), 0, "INVALID",
     "loaded nothing comparable", True),
    ("INVALID: the HBM builds skipped", {}, dict(hbm_skipped="dropping both chain sets freed 0 B here"), 0, "INVALID",
     "freed 0 B", True),
    ("INVALID: 8 ranks wrote nothing", {}, dict(ranks=range(24)), 0, "INVALID", "of 32 ranks", True),
    ("INVALID: no output at all", None, None, 0, "INVALID", "self-test passed on 0 of 32", True),
]


@pytest.mark.parametrize("case", ROWSEL_CASES, ids=[c[0] for c in ROWSEL_CASES])
def test_bench_rowsel_ab_verdicts(case):
    from merlin.serving.qwen3_8_flash_next.neuron.bench import bench_pd_decode as BD

    name, tk, rk, rc, want, sub, exits = case
    T = _rowsel_timing(**tk) if tk is not None else {}
    ranks = _rowsel_ranks(T, **rk) if rk is not None else []
    S = _rowsel_verdict(T, ranks, rc)
    assert S["kind"] == "rowsel" and S["verdict"].startswith(want) and sub in S["verdict"], (name, S["verdict"])
    assert bool(BD.rowsel_kills(S)) == exits, (name, BD.rowsel_kills(S))
    vi = S["verdict_inputs"]
    if want == "GO":
        assert vi["b16_busy_saved_ms"] == pytest.approx(1.8, abs=0.05) and vi["b24_busy_saved_ms"] == pytest.approx(
            1.6, abs=0.05)
        assert vi["arms_timed"] == {"B24.flag0": 10, "B24.flag1": 10, "B16.flag0": 10, "B16.flag1": 10}
        assert vi["self_test_passed"] == BD.WORLD and vi["hbm_ready_delta_gb"] == pytest.approx(0.001, abs=1e-4)
        assert vi["hbm_chain_delta_gb"] == pytest.approx(0.0, abs=1e-4) and vi["hbm_selftest_gb"] == 0.001
        assert vi["switches_ok"] and not vi["ids_differ"] and not vi["arms_dropped"]


def test_bench_rowsel_one_failed_arm_still_decides():
    """An arm that failed (its warm-up, past the deadline) is left out: the medians stand on the other nine. An arm
    some rank holds no digests for (or timed on fewer ranks) is dropped the same way, and listed."""
    T = _rowsel_timing(drop={f"262144.rs1bbb.{ROWSEL_ARM}", f"262144.b16.rs1bbb.{ROWSEL_ARM}"})
    S = _rowsel_verdict(T, _rowsel_ranks(T))
    assert S["verdict"].startswith("GO") and S["verdict_inputs"]["arms_timed"]["B24.flag1"] == 9
    T = _rowsel_timing()
    ranks = _rowsel_ranks(T)
    ranks[5]["timing"][f"262144.rs1bb.{ROWSEL_ARM}"]["ids_digest"] = None
    T[f"262144.b16.rs0b.{ROWSEL_ARM}"]["ranks_ok"] = 31
    S = _rowsel_verdict(T, ranks)
    vi = S["verdict_inputs"]
    assert S["verdict"].startswith("GO") and vi["arms_timed"]["B24.flag1"] == 9 and vi["arms_timed"]["B16.flag0"] == 9
    assert sorted(vi["arms_dropped"]) == [(16, "rs0b"), (24, "rs1bb")]


def test_bench_rowsel_reads_and_switch_ok(text_cfg):
    """rowsel_reads on the real stage lists per flag (as the bench's switch leaves them) and rowsel_switch_ok, for the
    engine built with the row select "dma" (flag 1)."""
    from merlin.serving.qwen3_8_flash_next.neuron.bench import bench_pd_decode as BD

    kw = PROFILES[B24].engine_kwargs()
    w = _weights(text_cfg)
    built = "dma"
    for f, mode in enumerate(BD.rowsel_modes(built)):
        e = EngineConfig(**dict(kw, row_select=built))
        e.row_select = mode  # the bench's switch: the field, then the decode-like programs rebuilt
        L = e.mtp_k + 1
        eng = SimpleNamespace(ecfg=e, _stages={("decode", L): prog.build_stages(e, text_cfg, w, "decode", L),
                                               (prog.CHAIN_PHASE, L): prog.build_chain_stages(e, text_cfg, w, L)})
        r = BD.rowsel_reads(eng, L)
        assert r["chain"]["ag"] == 51 and r["decode"]["ag"] == 48, r
        assert r["chain"][BD.ROWSEL_INPUT[mode]] == 51 and sum(r["chain"].values()) - 51 == 51, r
        assert BD.rowsel_switch_ok(dict(flag=f, front_reads_tp_rank=r), built)
        assert not BD.rowsel_switch_ok(dict(flag=1 - f, front_reads_tp_rank=r), built)
    for bad in ("index", "bitsel"):
        with pytest.raises(ValueError):
            BD.rowsel_modes(bad)
    assert BD.ab_lines("rowsel", "dma")["pred"] == {} and BD.ab_lines("rowsel", "dma")["central"] is None
    assert BD.ab_lines("rowsel", "dma")["go"] == BD.ab_lines("rowsel")["go"] == BD.ROWSEL_GO_MS


def test_bench_rowsel_args(monkeypatch, tmp_path):
    from merlin.serving.qwen3_8_flash_next.neuron.bench import bench_pd_decode as BD

    class Parsed(Exception):
        pass

    def stop(a):
        raise Parsed(a)

    monkeypatch.setattr(BD, "out_dir", lambda: tmp_path)
    monkeypatch.setattr(BD, "fresh_tmp", lambda *a, **k: str(tmp_path))
    monkeypatch.setattr(BD, "job_cores", lambda n: list(range(32, 32 + n)))
    monkeypatch.setattr(BD, "prepare", stop)
    monkeypatch.setenv("FLASHNEXT_DECODE_BUCKETS", "16,24")
    argv = ["bench_pd_decode", "--profile", B24, "--main-b", "24", "--num-blocks", "48000", "--buckets",
            "16384,262144", "--chain", ROWSEL_ARM, "--chain-buckets", "262144", "--lookahead", "--no-op", "--suites",
            "none", "--distinct-forks", "--steps", "20", "--rowsel-ab", "0,1,0,1", "--rs-b", "16"]
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setenv(ROW_SELECT_ENV, "dma")  # route c: flag 1 = rank_block on tp_index
    with pytest.raises(Parsed) as e:
        BD.main()
    a = e.value.args[0]
    assert a.ab_kind == "rowsel" and a.rs_ab == (0, 1, 0, 1) and a.rowsel_ab == (0, 1, 0, 1) and a.rs_b == 16
    for bad in ("index", "bitsel"):  # the engine must be built with the row select "dma" (flag 1)
        monkeypatch.setenv(ROW_SELECT_ENV, bad)
        with pytest.raises(AssertionError, match="ROW_SELECT"):
            BD.main()
    monkeypatch.setenv(ROW_SELECT_ENV, "dma")
    monkeypatch.setattr(sys, "argv", argv[:-4] + ["--rowsel-ab", "0,0", "--rs-b", "16"])
    with pytest.raises(AssertionError):
        BD.main()
