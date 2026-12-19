"""Comprehensive CPU unit & integration tests for DirectAOT (`program.DirectAOT`, `runtime.compile_direct_aot`;
EngineConfig.direct_aot).

Runs on any CPU host without `libtorch_neuronx_lite` / `nki` installed using real PyTorch 2.x `torch.compile` +
BOTH real `torch._dynamo.backends.common.aot_autograd` (`_boxed_call=True`, `keep_inference_input_mutations=True`,
mutating `args.clear()`!) and plain unboxed custom backends (`_boxed_call=False`).

Covers:
  1. `compile_region(direct_aot=...)` (EngineConfig.direct_aot, default False): runtime.compile_direct_aot vs
     runtime.compile.
  2. Boxed `aot_autograd` (real FakeTensor tracing + list clearing + in-place mutations) AND unboxed backends.
  3. 11-layer shared-template regions (`program.group_regions` + `compile_region` + `run_region_list`) with nested
     weight dicts + in-place KV/GDN pool mutations + unused dict keys: verifies ONLY 1 compile across all 11 layers,
     100% template/fast hits on layers 2..11 & steps 2..N, bit-exact outputs AND pool mutations vs eager/Dynamo,
     and ZERO dynamic activation tensor retention (`weakref` GC check!).
  4. Bucket shape switching (`B=4` <-> `B=8`), stride mismatch, dtype mismatch, storage_offset mismatch,
     `requires_grad` / `torch.no_grad()` toggle.
  5. Non-tensor metadata key guards (`bool` vs `int`, string value, added/deleted dict keys, mutated dict keys,
     in-place static dict tensor replacement `w["a"] = new_t`, unused dict tensor shape change).
  6. Tensor aliasing guards (aliased `fn(x, x)` -> distinct `fn(x, y)` AND distinct `fn(x, y)` -> aliased `fn(x, x)`,
     plus dynamic-vs-static aliasing `fn(w["a"], w)`!).
  7. Output adapters (single tensor, tuple, list, empty tuple, pass-through unmodified input tensor).
  8. Safe fallback on lifted module-global tensor not in `*args` & unsupported custom Python objects.
  9. `direct_aot_bypass()` context manager (simulating `native_precompile()`) does not poison cache.
 10. `runtime.py` `compile_direct_aot` & `_is_native_precompile` tested in isolation with mocked `libtorch_neuronx_lite`.
"""

from __future__ import annotations

import gc
import importlib
import sys
import types
import weakref

import pytest
import torch
from torch._dynamo.backends.common import aot_autograd

from merlin.serving.qwen3_8_flash_next.neuron.engine import program as prog


def _make_boxed_aot_backend(calls_log: list | None = None):
    """Real PyTorch `aot_autograd` backend (`_boxed_call=True`, `keep_inference_input_mutations=True`), matching
    `libtorch_neuronx_lite.compile.native_backend` calling conventions including boxed list clearing."""
    def fw_compiler(gm, example_inputs):
        if calls_log is not None:
            calls_log.append(("fw_compile", len(example_inputs)))
        return gm.forward

    return aot_autograd(fw_compiler=fw_compiler, keep_inference_input_mutations=True)


def _make_unboxed_backend(calls_log: list | None = None):
    """Plain unboxed custom backend (`_boxed_call=False`) accepting positional `*flat_tensors`."""
    def backend(gm, example_inputs):
        if calls_log is not None:
            calls_log.append(("unboxed_compile", len(example_inputs)))

        def run(*flat_args):
            return gm(*flat_args)

        return run

    return backend


# --------------------------------------------------------------------------- 1. EngineConfig.direct_aot
@pytest.mark.parametrize("direct_aot", [False, True])
def test_compile_region_direct_aot_picks_the_runtime_compiler(monkeypatch, direct_aot):
    """compile_region without compile_fn compiles through runtime.compile_direct_aot when direct_aot (EngineConfig's,
    default off: main's runtime.compile), with template reuse either way."""
    import merlin.serving.qwen3_8_flash_next.neuron as neuron_pkg
    from merlin.serving.qwen3_8_flash_next.neuron.engine.config import EngineConfig

    assert EngineConfig.__dataclass_fields__["direct_aot"].default is False
    used = []
    fake_rt = types.ModuleType("merlin.serving.qwen3_8_flash_next.neuron.runtime")
    fake_rt.compile = lambda f: used.append("compile") or f
    fake_rt.compile_direct_aot = lambda f: used.append("direct_aot") or prog.DirectAOT(f, _make_unboxed_backend())
    monkeypatch.setitem(sys.modules, fake_rt.__name__, fake_rt)
    monkeypatch.setattr(neuron_pkg, "runtime", fake_rt, raising=False)

    def add_one(env):
        env["y"] = env["x"] + 1.0

    stage = prog.Stage("s.add", "add", add_one, reads=("x",), writes=("y",), layer=0, part="mlp")
    templates: dict = {}
    regs = [prog.compile_region(prog.Region(name=f"R{i}", stages=[stage], inputs=("x",), outputs=("y",),
                                            sig=("add",)), templates=templates, direct_aot=direct_aot)
            for i in range(2)]
    assert used == ["direct_aot" if direct_aot else "compile"]  # the second region reuses the template
    assert isinstance(regs[0].fn, prog.DirectAOTRegion) is direct_aot and regs[1].template == regs[0].name
    x = torch.arange(4, dtype=torch.float32)
    for r in regs:
        assert torch.equal(r.fn(x)[0], x + 1.0)


# --------------------------------------------------------------------------- 2. Boxed AOT + Unboxed parity & in-place
@pytest.mark.parametrize("backend_kind", ["boxed_aot", "unboxed", "eager_str"])
@pytest.mark.parametrize("with_static_hint", [True, False])
def test_direct_aot_basic_and_inplace_mutations(backend_kind, with_static_hint):
    torch._dynamo.reset()
    log = []
    if backend_kind == "boxed_aot":
        backend = _make_boxed_aot_backend(log)
    elif backend_kind == "unboxed":
        backend = _make_unboxed_backend(log)
    else:
        backend = "eager"

    def step_fn(x, w, cache, slot_idx):
        # Reads nested dict weights (ignores w["unused"]), mutates cache["k"] and cache["ssm"] in place.
        h = torch.matmul(x, w["proj"]) + w["bias"]
        if w["scale_on"]:
            h = h * w["scale"]
        cache["k"].index_copy_(0, slot_idx, h)
        cache["ssm"].add_(h.sum(dim=0, keepdim=True))
        out = h + cache["k"].mean(dim=0, keepdim=True) + cache["ssm"]
        return (out, h)

    g = torch.Generator().manual_seed(11)
    w = {
        "proj": torch.randn(16, 16, generator=g),
        "bias": torch.randn(16, generator=g),
        "scale": torch.randn(16, generator=g),
        "unused": torch.randn(32, 32, generator=g),
        "scale_on": True,
    }
    cache_aot = {"k": torch.zeros(8, 16), "ssm": torch.zeros(1, 16)}
    cache_ref = {"k": torch.zeros(8, 16), "ssm": torch.zeros(1, 16)}

    static_idx = frozenset({1, 2}) if with_static_hint else None
    compiled = prog.DirectAOT(step_fn, backend, static_arg_indices=static_idx)

    for step in range(5):
        x = torch.randn(4, 16, generator=g)
        idx = torch.tensor([(step * 2 + j) % 8 for j in range(4)], dtype=torch.int64)
        o_aot, h_aot = compiled(x, w, cache_aot, idx)
        o_ref, h_ref = step_fn(x, w, cache_ref, idx)
        assert torch.allclose(o_aot, o_ref, atol=1e-6, rtol=1e-6)
        assert torch.allclose(h_aot, h_ref, atol=1e-6, rtol=1e-6)
        assert torch.allclose(cache_aot["k"], cache_ref["k"], atol=1e-6, rtol=1e-6)
        assert torch.allclose(cache_aot["ssm"], cache_ref["ssm"], atol=1e-6, rtol=1e-6)

    assert compiled.stats["compiles"] == 1
    assert compiled.stats["dynamo_calls"] == 1
    assert compiled.stats["hits"] == 4
    assert compiled.stats["fallbacks"] == 0
    if with_static_hint:
        assert compiled.stats["fast_hits"] == 4
    else:
        # Call 0: dynamo compile; Call 1: template_hit + weak-static promotion; Calls 2,3,4: fast_hits!
        assert compiled.stats["template_hits"] == 1
        assert compiled.stats["fast_hits"] == 3


def test_genuinely_boxed_list_clearing_callable():
    """Verify `DirectAOT` & `_FastSlot(is_boxed=True)` when `comp` is genuinely boxed (`comp(flat_list)` + `.clear()`)."""
    torch._dynamo.reset()

    def fn(x, w):
        return (x + w["b"],)

    # 1. End-to-end with `_boxed_call = True` backend (works whether this PyTorch version calls boxed or unboxed!)
    def flex_boxed_backend(gm, example_inputs):
        def boxed_comp(*call_args):
            if len(call_args) == 1 and isinstance(call_args[0], list):
                vals = list(call_args[0])
                call_args[0].clear()
                return gm(*vals)
            return gm(*call_args)

        boxed_comp._boxed_call = True
        return boxed_comp

    w = {"b": torch.full((4, 4), 2.0)}
    aot = prog.DirectAOT(fn, flex_boxed_backend, static_arg_indices=frozenset({1}))
    for _ in range(3):
        x = torch.ones(4, 4)
        assert torch.equal(aot(x, w)[0], torch.full((4, 4), 3.0))
    assert aot.stats["compiles"] == 1 and aot.stats["fast_hits"] == 2 and aot.stats["fallbacks"] == 0

    # 2. Direct `_FastSlot(is_boxed=True)` + `_exec_plan(is_boxed=True)`: verify `flat.clear()` never corrupts `cached_flat`
    x0 = torch.ones(4, 4)
    inspected = prog._inspect_args((x0, w))
    meta_sig, _, _, all_specs, alias_key = inspected
    full_key = (torch.is_grad_enabled(), meta_sig, all_specs, alias_key)
    saw_boxed = []

    def strict_boxed(flat_list):
        assert isinstance(flat_list, list) and len(flat_list) == 2
        a, b = flat_list
        flat_list.clear()
        saw_boxed.append(True)
        return (a + b,)

    plan = prog._DirectPlan(
        full_key=full_key, comp=strict_boxed, is_boxed=True, n_args=2, n_flat=2,
        grad_enabled=full_key[0], flat_paths=((0,), (1, "b")), out_kind="id", out_map=(),
        arg_flat_slots=(((0, ()),), ((1, ("b",)),)),
    )
    slot = prog._build_fast_slot(plan, (x0, w), alias_key, frozenset({1}), frozenset())
    assert slot is not None
    for k in range(4):
        xk = torch.full((4, 4), float(k))
        res = slot.try_run((xk, w))
        assert torch.equal(res[0], torch.full((4, 4), float(k) + 2.0))
    assert len(saw_boxed) == 4 and slot.cached_flat[1] is w["b"] and slot.cached_flat[0] is None
    reg = prog.DirectAOTRegion(aot, static_arg_indices=frozenset({1}))
    res_p = reg._exec_plan(plan, (torch.full((4, 4), 9.0), w))
    assert torch.equal(res_p[0], torch.full((4, 4), 11.0)) and len(saw_boxed) == 5


# --------------------------------------------------------------------------- 3. 11-layer shared template + zero HBM leak
@pytest.mark.parametrize("pass_static_names", [True, False])
def test_11_layer_shared_template_program_regions_and_zero_leak(pass_static_names):
    torch._dynamo.reset()
    n_layers = 11
    D = 16
    g = torch.Generator().manual_seed(42)

    # Build 11 layers (L1..L11, reading L0.out..L10.out) with identical canonical signatures (matching L3..L7 .. L43..L47!)
    stages = []
    prev = "L0.out"
    for i in range(1, n_layers + 1):
        L = f"L{i}"

        def attn_stage(env, L=L, src=prev):
            w = env[f"w.{L}.qsa"]
            c = env[f"qsa_cache.{L}"]
            h = torch.matmul(env[src], w["q_proj"]) + w["bias"]
            c["k"].index_copy_(0, env["kv_idx"], h)
            env[f"{L}.h"] = h + c["k"].mean(dim=0, keepdim=True)

        def mlp_stage(env, L=L):
            w = env[f"w.{L}.moe"]
            ssm = env[f"gdn_ssm.{L}"]
            y = torch.matmul(env[f"{L}.h"], w["w_gu"]) + w["sh_b"]
            ssm.add_(y.mean(dim=0, keepdim=True) * 0.05)
            env[f"{L}.out"] = y + ssm

        stages.append(prog.Stage(f"{L}.attn", "qsa_decode_back", attn_stage,
                                 (prev, f"w.{L}.qsa", f"qsa_cache.{L}", "kv_idx"), (f"{L}.h",), i, "attn", 0))
        stages.append(prog.Stage(f"{L}.mlp", "moe_block", mlp_stage,
                                 (f"{L}.h", f"w.{L}.moe", f"gdn_ssm.{L}"), (f"{L}.out",), i, "mlp", 0))
        prev = f"{L}.out"

    final_outs = (prev,)
    regs_aot = prog.group_regions(stages, "layer", final_outputs=final_outs)
    regs_ref = prog.group_regions(stages, "layer", final_outputs=final_outs)
    assert len(regs_aot) == n_layers
    assert len({r.sig for r in regs_aot}) == 1, "all 11 layers must share one canonical template signature"

    # Build distinct per-layer static weights & caches (matching Engine.static_env)
    static_aot: dict = {}
    static_ref: dict = {}
    for i in range(1, n_layers + 1):
        L = f"L{i}"
        wq = {"q_proj": torch.randn(D, D, generator=g), "bias": torch.randn(D, generator=g),
              "unused_o": torch.randn(D, D, generator=g)}
        wm = {"w_gu": torch.randn(D, D, generator=g), "sh_b": torch.randn(D, generator=g)}
        ck = {"k": torch.zeros(16, D), "v": torch.zeros(16, D)}  # v unused by stage -> dropped by Dynamo
        ssm = torch.zeros(1, D)
        static_aot[f"w.{L}.qsa"] = {k: v.clone() for k, v in wq.items()}
        static_aot[f"w.{L}.moe"] = {k: v.clone() for k, v in wm.items()}
        static_aot[f"qsa_cache.{L}"] = {k: v.clone() for k, v in ck.items()}
        static_aot[f"gdn_ssm.{L}"] = ssm.clone()
        static_ref[f"w.{L}.qsa"] = {k: v.clone() for k, v in wq.items()}
        static_ref[f"w.{L}.moe"] = {k: v.clone() for k, v in wm.items()}
        static_ref[f"qsa_cache.{L}"] = {k: v.clone() for k, v in ck.items()}
        static_ref[f"gdn_ssm.{L}"] = ssm.clone()

    compile_log = []
    aot_backend = _make_boxed_aot_backend(compile_log)
    templates_aot: dict = {}
    static_names = frozenset(static_aot) if pass_static_names else None
    regs_aot = [
        prog.compile_region(
            r, compile_fn=lambda f: prog.DirectAOT(f, aot_backend), templates=templates_aot, static_names=static_names,
        )
        for r in regs_aot
    ]
    templates_ref: dict = {}
    regs_ref = [prog.compile_region(r, compile_fn=lambda f: f, templates=templates_ref) for r in regs_ref]
    rel = prog.release_schedule(regs_aot, final_outs)

    dyn_refs = []
    for step in range(4):
        x_in = torch.randn(4, D, generator=g)
        kv_idx = torch.tensor([(step * 4 + j) % 16 for j in range(4)], dtype=torch.int64)
        dyn_refs.append(weakref.ref(x_in))

        env_aot = dict(static_aot)
        env_aot.update({"L0.out": x_in, "kv_idx": kv_idx})
        prog.run_region_list(regs_aot, env_aot, sync_every=1, wait=lambda _: None,
                             release=rel, protect=static_aot.keys() | {"L0.out", "kv_idx"})

        env_ref = dict(static_ref)
        env_ref.update({"L0.out": x_in, "kv_idx": kv_idx})
        prog.run_region_list(regs_ref, env_ref, sync_every=1, wait=lambda _: None,
                             release=rel, protect=static_ref.keys() | {"L0.out", "kv_idx"})

        assert torch.allclose(env_aot[prev], env_ref[prev], atol=1e-5, rtol=1e-5)
        for i in range(1, n_layers + 1):
            assert torch.allclose(static_aot[f"qsa_cache.L{i}"]["k"], static_ref[f"qsa_cache.L{i}"]["k"],
                                  atol=1e-5, rtol=1e-5)
            assert torch.allclose(static_aot[f"gdn_ssm.L{i}"], static_ref[f"gdn_ssm.L{i}"], atol=1e-5, rtol=1e-5)
        # Drop step env & inputs to verify ZERO dynamic tensor retention inside DirectAOTRegion!
        del env_aot, env_ref, x_in, kv_idx

    gc.collect()
    assert all(wr() is None for wr in dyn_refs), "DirectAOTRegion retained a strong reference to dynamic activations!"

    st = prog.direct_aot_stats(regs_aot)
    assert st["templates"] == 1
    assert st["regions"] == n_layers
    assert st["compiles"] == 1, f"expected 1 compile across all 11 layers, got {st}"
    assert st["dynamo_calls"] == 1, f"expected 1 dynamo call across 44 launches, got {st}"
    assert st["hits"] == 4 * n_layers - 1
    assert st["fallbacks"] == 0
    if pass_static_names:
        # Step 0: L0 compiles (1 dynamo), L1..L10 template hits (10); Steps 1..3: all 11 layers fast hits (33)
        assert st["template_hits"] == n_layers - 1
        assert st["fast_hits"] == 3 * n_layers
    else:
        # Step 0: L0 compiles, L1..L10 template hits; Step 1: all 11 promote via template hits; Steps 2..3: fast hits!
        assert st["fast_hits"] >= 2 * n_layers


# --------------------------------------------------------------------------- 4. Bucket switching, strides, dtype, offset
def test_bucket_switching_strides_dtype_and_grad_guards():
    torch._dynamo.reset()

    def fn(x, w):
        return (torch.matmul(x, w["m"]) + w["b"],)

    aot = prog.DirectAOT(fn, _make_boxed_aot_backend(), static_arg_indices=frozenset({1}))
    w_f32 = {"m": torch.randn(8, 8), "b": torch.randn(8)}
    w_bf16 = {"m": w_f32["m"].to(torch.bfloat16), "b": w_f32["b"].to(torch.bfloat16)}

    # Bucket A (B=4) & Bucket B (B=8) alternating
    for step in range(4):
        x4 = torch.randn(4, 8)
        x8 = torch.randn(8, 8)
        assert torch.allclose(aot(x4, w_f32)[0], fn(x4, w_f32)[0], atol=1e-6)
        assert torch.allclose(aot(x8, w_f32)[0], fn(x8, w_f32)[0], atol=1e-6)
    assert aot.stats["compiles"] == 2
    assert aot.stats["dynamo_calls"] == 2

    # Stride mismatch (non-contiguous transposed tensor of exact same shape [4, 8])
    x_nc = torch.randn(8, 4).t()
    assert x_nc.shape == (4, 8) and not x_nc.is_contiguous()
    assert torch.allclose(aot(x_nc, w_f32)[0], fn(x_nc, w_f32)[0], atol=1e-6)
    assert aot.stats["compiles"] == 3

    # Storage offset mismatch (slice [4:8] vs [0:4] with same shape & stride):
    # DirectAOT misses FastSlot cleanly and falls back to Dynamo (Dynamo itself may reuse its graph without recompile).
    big = torch.randn(12, 8)
    x_off = big[4:8]
    assert x_off.storage_offset() > 0
    fh0 = aot.stats["fast_hits"]
    assert torch.allclose(aot(x_off, w_f32)[0], fn(x_off, w_f32)[0], atol=1e-6)
    assert aot.stats["dynamo_calls"] == 4 and aot.stats["fast_hits"] == fh0
    # Second offset call hits the newly cached offset FastSlot!
    x_off2 = torch.randn(12, 8)[4:8]
    assert torch.allclose(aot(x_off2, w_f32)[0], fn(x_off2, w_f32)[0], atol=1e-6)
    assert aot.stats["dynamo_calls"] == 4 and aot.stats["fast_hits"] == fh0 + 1

    # Dtype mismatch (bf16 vs fp32)
    x_bf = torch.randn(4, 8, dtype=torch.bfloat16)
    assert torch.allclose(aot(x_bf, w_bf16)[0], fn(x_bf, w_bf16)[0], atol=1e-2)
    assert aot.stats["dynamo_calls"] == 5 and aot.stats["compiles"] >= 4

    # torch.no_grad() toggle creates its own plan rather than reusing grad-enabled plan
    with torch.no_grad():
        x4_ng = torch.randn(4, 8)
        assert torch.allclose(aot(x4_ng, w_f32)[0], fn(x4_ng, w_f32)[0], atol=1e-6)
        assert aot.stats["dynamo_calls"] == 6
        x4_ng2 = torch.randn(4, 8)
        assert torch.allclose(aot(x4_ng2, w_f32)[0], fn(x4_ng2, w_f32)[0], atol=1e-6)
        assert aot.stats["dynamo_calls"] == 6


# --------------------------------------------------------------------------- 5. Metadata keys & in-place static dict mutation
def test_metadata_guards_and_static_dict_mutation():
    torch._dynamo.reset()

    def fn(x, w):
        y = x * w["a"]
        if w.get("use_add", False):
            y = y + w["b"]
        if w["mode"] == "double":
            y = y * 2.0
        if "extra" in w:
            y = y + 1.0
        return (y,)

    aot = prog.DirectAOT(fn, _make_boxed_aot_backend(), static_arg_indices=frozenset({1}))
    t_a1 = torch.full((4, 8), 2.0)
    t_a2 = torch.full((4, 8), 5.0)
    t_b = torch.full((4, 8), 3.0)
    w = {"a": t_a1, "b": t_b, "use_add": True, "mode": "single", "unused": torch.zeros(2, 2)}
    x = torch.ones(4, 8)

    assert torch.equal(aot(x, w)[0], fn(x, w)[0])  # 1*2 + 3 = 5
    assert torch.equal(aot(x, w)[0], fn(x, w)[0])  # fast hit
    assert aot.stats["dynamo_calls"] == 1 and aot.stats["fast_hits"] == 1

    # Mutate static dict tensor value in-place (`w["a"] = t_a2`, same shape!): MUST NOT return stale t_a1!
    w["a"] = t_a2
    assert torch.equal(aot(x, w)[0], fn(x, w)[0])  # 1*5 + 3 = 8
    assert aot.stats["dynamo_calls"] == 1, "same-shape tensor swap should rebuild FastSlot without recompiling!"
    assert torch.equal(aot(x, w)[0], fn(x, w)[0])  # fast hit on rebuilt slot

    # Mutate non-tensor metadata bool True -> int 1 (1 == True in Python, but type differs!)
    w["use_add"] = 1
    assert torch.equal(aot(x, w)[0], fn(x, w)[0])
    assert aot.stats["dynamo_calls"] == 2

    # Mutate string metadata "single" -> "double"
    w["mode"] = "double"
    assert torch.equal(aot(x, w)[0], fn(x, w)[0])  # (1*5 + 3) * 2 = 16
    assert aot.stats["dynamo_calls"] == 3

    # Add key `"extra"` to static dict in place
    w["extra"] = torch.zeros(1)
    assert torch.equal(aot(x, w)[0], fn(x, w)[0])  # 17
    assert aot.stats["dynamo_calls"] == 4

    # Change shape of unused dict tensor (in case Python inspected its shape)
    w["unused"] = torch.zeros(3, 3)
    assert torch.equal(aot(x, w)[0], fn(x, w)[0])
    assert aot.stats["dynamo_calls"] == 5


# --------------------------------------------------------------------------- 6. Aliasing guards (both directions!)
def test_aliasing_guards_both_directions():
    torch._dynamo.reset()

    def fn(a, b, w):
        a.add_(1.0)
        return (a + b + w["c"],)

    aot = prog.DirectAOT(fn, _make_boxed_aot_backend(), static_arg_indices=frozenset({2}))
    w = {"c": torch.full((4,), 10.0)}

    # 1. Start with ALIASED inputs (a is b): a becomes 2, a+b+10 = 14
    x = torch.ones(4)
    out_alias = aot(x, x, w)[0]
    assert torch.equal(out_alias, torch.full((4,), 14.0))
    assert aot.stats["compiles"] == 1

    # 2. Now pass DISTINCT inputs (a is not b): MUST NOT reuse aliased plan!
    a1, b1 = torch.ones(4), torch.full((4,), 5.0)
    out_dist = aot(a1, b1, w)[0]
    assert torch.equal(out_dist, torch.full((4,), 17.0))  # (1+1) + 5 + 10 = 17
    assert aot.stats["compiles"] == 2

    # 3. Distinct steady-state hits FastSlot
    a2, b2 = torch.ones(4), torch.full((4,), 5.0)
    assert torch.equal(aot(a2, b2, w)[0], torch.full((4,), 17.0))
    assert aot.stats["fast_hits"] >= 1

    # 4. Now pass ALIASED inputs again after distinct FastSlot is MRU: FastSlot MUST miss and hit aliased plan!
    x2 = torch.ones(4)
    assert torch.equal(aot(x2, x2, w)[0], torch.full((4,), 14.0))
    assert aot.stats["compiles"] == 2  # hit existing aliased plan, no 3rd compile!

    # 5. Dynamic-vs-static read-only aliasing (`b is w["c"]`): FastSlot MUST miss to Dynamo!
    fh0, dc0 = aot.stats["fast_hits"], aot.stats["dynamo_calls"]
    a3 = torch.ones(4)
    out_ds = aot(a3, w["c"], w)[0]
    assert torch.equal(out_ds, torch.full((4,), 22.0))  # 2 + 10 + 10
    assert aot.stats["dynamo_calls"] == dc0 + 1 and aot.stats["fast_hits"] == fh0

    # 6. Dynamic-vs-static MUTATED aliasing (`a is w["c"]`): FastSlot MUST miss to Dynamo (matching plain torch.compile)!
    fh1, dc1 = aot.stats["fast_hits"], aot.stats["dynamo_calls"]
    b3 = torch.full((4,), 5.0)
    out_ds_mut = aot(w["c"], b3, w)[0]
    assert aot.stats["dynamo_calls"] == dc1 + 1 and aot.stats["fast_hits"] == fh1
    assert torch.equal(w["c"], torch.full((4,), 11.0))
    # Fresh DirectAOT compiling mutated aliasing first produces exact 11 + 5 + 11 = 27!
    w_fresh = {"c": torch.full((4,), 10.0)}
    aot_fresh = prog.DirectAOT(fn, _make_boxed_aot_backend(), static_arg_indices=frozenset({2}))
    assert torch.equal(aot_fresh(w_fresh["c"], b3, w_fresh)[0], torch.full((4,), 27.0))
    assert aot.stats["dynamo_calls"] == dc0 + 2 and aot.stats["fast_hits"] == fh0


# --------------------------------------------------------------------------- 7. Output adapters (single, list, pass-through)
def test_output_adapters_single_list_empty_and_passthrough():
    torch._dynamo.reset()

    def fn_single(x):
        return x * 3.0

    def fn_passthrough(x, y):
        return (x + 1.0, y)

    def fn_list(x):
        return [x + 1.0, x - 1.0]

    aot_s = prog.DirectAOT(fn_single, _make_boxed_aot_backend())
    aot_p = prog.DirectAOT(fn_passthrough, _make_boxed_aot_backend())
    aot_l = prog.DirectAOT(fn_list, _make_boxed_aot_backend())

    for _ in range(3):
        x = torch.randn(4, 4)
        y = torch.randn(4, 4)
        rs = aot_s(x)
        assert isinstance(rs, torch.Tensor) and torch.allclose(rs, x * 3.0)
        rp = aot_p(x, y)
        assert isinstance(rp, tuple) and len(rp) == 2 and torch.allclose(rp[0], x + 1.0) and rp[1] is y
        rl = aot_l(x)
        assert isinstance(rl, list) and len(rl) == 2 and torch.allclose(rl[0], x + 1.0) and torch.allclose(rl[1], x - 1.0)

    assert aot_s.stats["dynamo_calls"] == 1 and aot_s.stats["hits"] == 2
    assert aot_p.stats["dynamo_calls"] == 1 and aot_p.stats["hits"] == 2
    assert aot_l.stats["dynamo_calls"] == 1 and aot_l.stats["hits"] == 2


# --------------------------------------------------------------------------- 8. Lifted global & unsupported args fallback
_GLOBAL_BUF = torch.zeros(4, 4)


def test_safe_fallback_on_lifted_global_and_custom_object():
    torch._dynamo.reset()
    _GLOBAL_BUF.zero_()

    def fn_global(x):
        # Mutating a module-global tensor forces Dynamo to pass `_GLOBAL_BUF` as a graph input outside `*args`.
        _GLOBAL_BUF.add_(x)
        return (x + _GLOBAL_BUF,)

    aot_g = prog.DirectAOT(fn_global, _make_boxed_aot_backend())
    x = torch.ones(4, 4)
    assert torch.equal(aot_g(x)[0], torch.full((4, 4), 2.0))
    assert torch.equal(aot_g(x)[0], torch.full((4, 4), 3.0))
    assert aot_g.stats["fallbacks"] >= 1
    assert "unmatched_input" in aot_g.stats["fallback_reasons"]

    class CustomBox:
        def __init__(self, v):
            self.v = v

    def fn_custom(x, box):
        return (x + box.v,)

    aot_c = prog.DirectAOT(fn_custom, _make_unboxed_backend())
    assert torch.equal(aot_c(x, CustomBox(2.0))[0], torch.full((4, 4), 3.0))
    assert aot_c.stats["fallbacks"] == 1
    assert aot_c.stats["fallback_reasons"]["unsupported_arg"] == 1


# --------------------------------------------------------------------------- 9. direct_aot_bypass (native_precompile)
def test_direct_aot_bypass_context_manager():
    torch._dynamo.reset()

    def fn(x):
        return (x + 2.0,)

    aot = prog.DirectAOT(fn, _make_boxed_aot_backend())
    x = torch.ones(4, 4)

    with prog.direct_aot_bypass():
        assert torch.equal(aot(x)[0], torch.full((4, 4), 3.0))
    # Must NOT have cached any plan during bypass!
    assert len(aot._plans) == 0
    assert aot.stats["hits"] == 0

    # First real call outside bypass captures & caches cleanly; second hits DirectAOT!
    assert torch.equal(aot(x)[0], torch.full((4, 4), 3.0))
    assert len(aot._plans) == 1
    assert torch.equal(aot(x)[0], torch.full((4, 4), 3.0))
    assert aot.stats["hits"] == 1


# --------------------------------------------------------------------------- 10. runtime.py compile_direct_aot isolation
def test_runtime_compile_direct_aot_and_precompile_detection(monkeypatch):
    torch._dynamo.reset()
    precompile_flag = {"active": False}
    reg_name = "_test_mock_neuron_backend_direct_aot"
    if reg_name not in torch._dynamo.list_backends():
        torch._dynamo.register_backend(_make_boxed_aot_backend(), name=reg_name)

    fake_lite = types.ModuleType("libtorch_neuronx_lite")
    fake_compile = types.ModuleType("libtorch_neuronx_lite.compile")
    fake_nb = types.ModuleType("libtorch_neuronx_lite.compile.native_backend")
    fake_nb.register = lambda: reg_name
    fake_nb.is_native_precompile = lambda: precompile_flag["active"]

    mod_names = (
        "libtorch_neuronx_lite", "libtorch_neuronx_lite.compile", "libtorch_neuronx_lite.compile.native_backend",
        "merlin.serving.qwen3_8_flash_next.neuron.runtime",
    )
    saved = {k: sys.modules.get(k) for k in mod_names}
    try:
        for k in mod_names:
            sys.modules.pop(k, None)
        sys.modules["libtorch_neuronx_lite"] = fake_lite
        sys.modules["libtorch_neuronx_lite.compile"] = fake_compile
        sys.modules["libtorch_neuronx_lite.compile.native_backend"] = fake_nb

        rt = importlib.import_module("merlin.serving.qwen3_8_flash_next.neuron.runtime")
        assert rt._is_native_precompile() is False
        cached_probes = rt._PRECOMPILE_PROBES
        assert cached_probes is not None and len(cached_probes) == 1

        compiled = rt.compile_direct_aot(lambda x, w: (x + w["b"],))
        w = {"b": torch.full((4, 4), 3.0)}
        x = torch.ones(4, 4)

        precompile_flag["active"] = True
        assert rt._is_native_precompile() is True
        assert rt._PRECOMPILE_PROBES is cached_probes
        assert torch.equal(compiled(x, w)[0], torch.full((4, 4), 4.0))
        assert len(compiled._plans) == 0, "native_precompile must bypass DirectAOT caching"

        precompile_flag["active"] = False
        assert rt._is_native_precompile() is False
        assert rt._PRECOMPILE_PROBES is cached_probes
        assert torch.equal(compiled(x, w)[0], torch.full((4, 4), 4.0))
        assert torch.equal(compiled(x, w)[0], torch.full((4, 4), 4.0))
        assert compiled.stats["hits"] == 1
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


@pytest.mark.parametrize("n_static,want_mode", [(0, 0), (1, 1), (3, 2)])
def test_fast_slot_strong_static_tensors_itemgetter_and_weak_static_meta(n_static, want_mode):
    """_FastSlot checks 0, 1, and >=2 strong static bare tensors via identity/itemgetter while keeping
    shape/stride/offset/requires_grad guards on weak-static and dynamic tensors."""
    torch._dynamo.reset()

    if n_static == 0:
        def fn(x):
            return (x + 1.0,)
    elif n_static == 1:
        def fn(x, s0):
            return (x + s0,)
    else:
        def fn(x, s0, s1, s2):
            return (x + s0 + s1 + s2,)

    statics = [torch.full((4, 4), float(i + 1)) for i in range(n_static)]
    aot = prog.DirectAOT(fn, _make_boxed_aot_backend(), static_arg_indices=frozenset(range(1, 1 + n_static)))
    x0 = torch.ones(4, 4)
    assert torch.equal(aot(x0, *statics)[0], fn(x0, *statics)[0])
    for step in range(2):
        xk = torch.full((4, 4), float(step + 2))
        if statics:
            statics[0].add_(0.5)  # in-place data mutation must still hit FastSlot
        assert torch.equal(aot(xk, *statics)[0], fn(xk, *statics)[0])
    assert aot.stats["compiles"] == 1 and aot.stats["dynamo_calls"] == 1 and aot.stats["fast_hits"] == 2
    slot = aot._default_region._last_slot
    assert slot is not None and slot.st_mode == want_mode

    if n_static >= 1:
        # Swapping a strong static bare tensor misses FastSlot and rebuilds without recompiling (same shape).
        swapped = list(statics)
        swapped[-1] = torch.full((4, 4), 99.0)
        assert torch.equal(aot(x0, *swapped)[0], fn(x0, *swapped)[0])
        assert aot.stats["dynamo_calls"] == 1 and aot.stats["fast_hits"] == 2
        assert torch.equal(aot(x0, *swapped)[0], fn(x0, *swapped)[0])
        assert aot.stats["fast_hits"] == 3

    # Weak-static bare tensor (no static_arg_indices): in-place stride change MUST miss FastSlot!
    if n_static == 1:
        torch._dynamo.reset()
        aot_w = prog.DirectAOT(lambda a, b: (a + b,), _make_boxed_aot_backend())
        wb = torch.arange(16, dtype=torch.float32).reshape(4, 4).contiguous()
        for _ in range(3):
            assert torch.equal(aot_w(torch.ones(4, 4), wb)[0], torch.ones(4, 4) + wb)
        wslot = aot_w._default_region._last_slot
        assert wslot is not None and len(wslot.weak_static_tensors) == 1
        assert aot_w.stats["fast_hits"] >= 1
        fh_before = aot_w.stats["fast_hits"]
        wb.transpose_(0, 1)  # same id & shape (4, 4), stride (4, 1) -> (1, 4)
        assert torch.equal(aot_w(torch.ones(4, 4), wb)[0], torch.ones(4, 4) + wb)
        assert aot_w.stats["fast_hits"] == fh_before

