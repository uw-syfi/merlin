"""CPU unit tests for the decode chain's 2-slot output banks (`runtime.out_reuse_scope`, `Engine._chain_launch`) and
`decode_lookahead.prepare`'s 2-slot ping-pong `_prep_h2d_banks`."""

from __future__ import annotations

import contextlib
import importlib
import sys
import types
from enum import Enum
from types import SimpleNamespace

import torch

_NB_MOD = "libtorch_neuronx_lite.compile.native_backend"


class _Kind(Enum):
    ADD = "add"
    ALIAS = "alias"
    REMOVE = "remove"


class _FakeExecutor:
    def __init__(self, fill_fn=None):
        self.calls: list[tuple[list, list]] = []
        self._fill_fn = fill_fn

    def execute(self, inp, outs):
        self.calls.append((list(inp), list(outs)))
        if self._fill_fn is not None:
            self._fill_fn(inp, outs)
        else:
            step = len(self.calls)
            for idx, o in enumerate(outs):
                if isinstance(o, torch.Tensor):
                    o.fill_(float(step * 10 + idx))


def _make_artifact(ck: str, out_specs: list[tuple[tuple, torch.dtype]], *, aliases=(), pass_mutations=(),
                   executor=None, n_in: int | None = None):
    ios_kw = dict(
        outputs=[SimpleNamespace(shape=shp, dtype=dt) for shp, dt in out_specs],
        aliases=list(aliases),
    )
    if n_in is not None:
        ios_kw["inputs"] = [SimpleNamespace() for _ in range(n_in)]
    ios = SimpleNamespace(**ios_kw)
    return SimpleNamespace(
        cache_key=ck,
        io_spec=ios,
        pass_mutations=None if pass_mutations is None else list(pass_mutations),
        executor=_FakeExecutor() if executor is None else executor,
    )


@contextlib.contextmanager
def _fake_nb_env(apply_fn=None):
    """Install a fresh fake `libtorch_neuronx_lite.compile.native_backend` module for the duration of a test."""
    saved = {k: sys.modules.get(k) for k in ("libtorch_neuronx_lite", "libtorch_neuronx_lite.compile", _NB_MOD)}
    fake_lite = types.ModuleType("libtorch_neuronx_lite")
    fake_compile = types.ModuleType("libtorch_neuronx_lite.compile")
    fake_nb = types.ModuleType(_NB_MOD)
    state = {"precompile": False, "exec_ctx": None}
    orig_calls = []

    def orig_lite(artifact, inputs):
        orig_calls.append(artifact.cache_key)
        return ("orig", artifact.cache_key)

    def default_apply(outputs, pass_mutations):
        drop = set()
        for pm in pass_mutations:
            for om in pm.output_mutations:
                if om.kind is _Kind.ADD:
                    drop.update(om.indices)
        return tuple(o for i, o in enumerate(outputs) if i not in drop)

    fake_nb._lite_execute = orig_lite
    fake_nb._is_native_precompile = lambda: state["precompile"]
    fake_nb.get_execute_context = lambda: state["exec_ctx"]
    fake_nb.apply_output_mutations = default_apply if apply_fn is None else apply_fn

    sys.modules["libtorch_neuronx_lite"] = fake_lite
    sys.modules["libtorch_neuronx_lite.compile"] = fake_compile
    sys.modules[_NB_MOD] = fake_nb
    rt = importlib.import_module("merlin.serving.qwen3_8_flash_next.neuron.runtime")
    try:
        yield rt, fake_nb, state, orig_calls
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


def test_out_reuse_ping_pong_and_shared_cache_key_across_regions():
    """2-slot ping-pong reuses identical tensors on steps 0 & 2, distinct on steps 0 & 1, and distinct across
    shared-template regions (same `cache_key`, different `call_idx`)."""
    with _fake_nb_env() as (rt, nb, _, orig_calls):
        art = _make_artifact("shared_blk", [((4, 8), torch.float32), ((4,), torch.int32)])
        x = torch.ones(4, 8)
        bank: dict = {}
        seen = []
        for step in range(4):
            with rt.out_reuse_scope(bank, ("block12_fast0", 24, 262144, 4), slot=step & 1):
                r0 = nb._lite_execute(art, [x])
                r1 = nb._lite_execute(art, [x])
            assert isinstance(r0, tuple) and len(r0) == 2
            assert isinstance(r1, tuple) and len(r1) == 2
            assert r0[0] is not r1[0] and r0[1] is not r1[1]  # distinct per call_idx
            seen.append((r0, r1))
        assert orig_calls == []
        # Step 0 == Step 2, Step 1 == Step 3, disjoint between Step 0 and Step 1.
        for ri in (0, 1):
            for oi in (0, 1):
                assert seen[0][ri][oi] is seen[2][ri][oi]
                assert seen[1][ri][oi] is seen[3][ri][oi]
                assert seen[0][ri][oi] is not seen[1][ri][oi]
        assert len(art.executor.calls) == 8


def test_out_reuse_aliased_output_passes_input_unchanged_and_not_banked():
    """Aliased output slots pass `inp[al_in]` directly, omit it from returned tuple when dropped by `ADD`, and never
    store the aliased tensor in the bank or overwrite it with a pooled buffer."""
    with _fake_nb_env() as (rt, nb, _, orig_calls):
        pm = SimpleNamespace(
            pass_name="FunctionalizeCopyInplacePass",
            input_mutations=[],
            output_mutations=[
                SimpleNamespace(kind=_Kind.ADD, indices=[0]),
                SimpleNamespace(kind=_Kind.ALIAS, indices=[0], alias_input_indices=[1], is_mutation=True),
            ],
        )

        def fill(inp, outs):
            outs[0].add_(1.0)
            outs[1].copy_(inp[0] * 2.0)

        art = _make_artifact(
            "mut_ck",
            [((4,), torch.float32), ((4,), torch.float32)],
            aliases=[(0, 1)],
            pass_mutations=[pm],
            executor=_FakeExecutor(fill_fn=fill),
        )
        bank: dict = {}
        pool_a = torch.full((4,), 10.0)
        pool_b = torch.full((4,), 20.0)
        with rt.out_reuse_scope(bank, "t", slot=0):
            res0 = nb._lite_execute(art, [torch.ones(4), pool_a])
        assert len(res0) == 1 and torch.equal(res0[0], torch.full((4,), 2.0))
        assert art.executor.calls[0][1][0] is pool_a
        assert torch.equal(pool_a, torch.full((4,), 11.0))
        # Bank slot stores None for aliased index 0, tensor for non-aliased index 1.
        assert bank["t"][(0, 0, "mut_ck")][0] is None
        assert bank["t"][(0, 0, "mut_ck")][1] is res0[0]

        # Re-running same slot with a DIFFERENT aliased input `pool_b` must pass `pool_b` (never `pool_a`!).
        with rt.out_reuse_scope(bank, "t", slot=0):
            res1 = nb._lite_execute(art, [torch.full((4,), 3.0), pool_b])
        assert res1[0] is res0[0] and torch.equal(res1[0], torch.full((4,), 6.0))
        assert art.executor.calls[1][1][0] is pool_b
        assert torch.equal(pool_b, torch.full((4,), 21.0))
        assert torch.equal(pool_a, torch.full((4,), 11.0))  # untouched!
        assert orig_calls == []


def test_out_reuse_fallbacks_and_permanent_ineligibility():
    """Verify fast fallback to `orig_lite` for ctx=None, precompile, exec_ctx, input_mutations, remove output_mutation,
    and `apply_output_mutations` mismatch (permanently marking `cache_key` ineligible)."""
    apply_calls = {"n": 0}
    mode = {"mismatch": False}

    def custom_apply(outputs, pass_mutations):
        apply_calls["n"] += 1
        if mode["mismatch"]:
            return tuple(reversed(outputs))
        return tuple(outputs)

    with _fake_nb_env(apply_fn=custom_apply) as (rt, nb, state, orig_calls):
        x = torch.ones(2)
        bank: dict = {}
        ok_art = _make_artifact("ok", [((2,), torch.float32)])

        # Install wrapper once via empty scope, then verify ctx is None falls back.
        with rt.out_reuse_scope(bank, "t", 0):
            pass
        assert nb._lite_execute(ok_art, [x]) == ("orig", "ok")

        # precompile=True
        state["precompile"] = True
        with rt.out_reuse_scope(bank, "t", 0):
            assert nb._lite_execute(ok_art, [x]) == ("orig", "ok")
        state["precompile"] = False

        # execute_context is not None
        state["exec_ctx"] = object()
        with rt.out_reuse_scope(bank, "t", 0):
            assert nb._lite_execute(ok_art, [x]) == ("orig", "ok")
        state["exec_ctx"] = None

        # non-empty input_mutations
        bad_in = _make_artifact(
            "bad_in", [((2,), torch.float32)],
            pass_mutations=[SimpleNamespace(input_mutations=[SimpleNamespace(kind=_Kind.ADD)], output_mutations=[])],
        )
        with rt.out_reuse_scope(bank, "t", 0):
            assert nb._lite_execute(bad_in, [x]) == ("orig", "bad_in")

        # output_mutation kind == "remove"
        bad_rm = _make_artifact(
            "bad_rm", [((2,), torch.float32)],
            pass_mutations=[SimpleNamespace(input_mutations=[], output_mutations=[SimpleNamespace(kind=_Kind.REMOVE)])],
        )
        with rt.out_reuse_scope(bank, "t", 0):
            assert nb._lite_execute(bad_rm, [x]) == ("orig", "bad_rm")

        # apply_output_mutations returns unexpected order -> permanently marked ineligible (not re-probed!)
        noop_pm = SimpleNamespace(input_mutations=[], output_mutations=[SimpleNamespace(kind=_Kind.ADD, indices=[])])
        bad_ord = _make_artifact(
            "bad_ord", [((2,), torch.float32), ((2,), torch.float32)], pass_mutations=[noop_pm],
        )
        mode["mismatch"] = True
        c0 = apply_calls["n"]
        with rt.out_reuse_scope(bank, "t", 0):
            assert nb._lite_execute(bad_ord, [x]) == ("orig", "bad_ord")
            assert nb._lite_execute(bad_ord, [x]) == ("orig", "bad_ord")
        assert apply_calls["n"] == c0 + 1
        assert len(bad_ord.executor.calls) == 0

        # Non-empty aliases without pass_mutations -> ineligible (cannot confirm alias is dropped from return).
        bad_al = _make_artifact("bad_al", [((2,), torch.float32)], aliases=[(0, 0)], pass_mutations=None)
        with rt.out_reuse_scope(bank, "t", 0):
            assert nb._lite_execute(bad_al, [x]) == ("orig", "bad_al")
        assert orig_calls == ["ok", "ok", "ok", "bad_in", "bad_rm", "bad_ord", "bad_ord", "bad_al"]


def test_out_reuse_sdk_contract_none_pm_alias_info_io_mutation_and_executor_for():
    """Verify real libtorch_neuronx_lite contract: pass_mutations=None is eligible, AliasInfo objects work,
    4-arg apply_output_mutations is loaded from fx.io_mutation, and _executor_for / _EXECUTORS are consulted."""
    io_mod_names = (
        "libtorch_neuronx_lite._compiler",
        "libtorch_neuronx_lite._compiler.neuron_dynamo_backend",
        "libtorch_neuronx_lite._compiler.neuron_dynamo_backend.fx",
        "libtorch_neuronx_lite._compiler.neuron_dynamo_backend.fx.io_mutation",
    )
    saved = {k: sys.modules.get(k) for k in io_mod_names}
    with _fake_nb_env() as (rt, nb, _, orig_calls):
        delattr(nb, "apply_output_mutations")
        seen_4arg = []

        def apply_4(values, pass_mutations, device, original_inputs=None):
            seen_4arg.append((len(values), device, original_inputs))
            return tuple(o for i, o in enumerate(values) if i != 0)

        for name in io_mod_names:
            sys.modules[name] = types.ModuleType(name)
        sys.modules[io_mod_names[-1]].apply_output_mutations = apply_4

        ex_map: dict = {}
        nb._EXECUTORS = ex_map
        nb._executor_for = lambda art: ex_map.setdefault(art.cache_key, _FakeExecutor())

        try:
            # 1) pass_mutations=None with explicit io_spec.inputs -> eligible via _executor_for
            art_none = _make_artifact("pm_none", [((2,), torch.float32)], pass_mutations=None, n_in=1)
            delattr(art_none, "executor")
            # 2) AliasInfo object + 4-arg apply_output_mutations from fx.io_mutation
            pm = SimpleNamespace(
                input_mutations=[],
                output_mutations=[
                    SimpleNamespace(kind=_Kind.ADD, indices=[0]),
                    SimpleNamespace(kind=_Kind.ALIAS, indices=[0]),
                ],
            )
            art_ai = _make_artifact(
                "alias_obj",
                [((2,), torch.float32), ((2,), torch.float32)],
                aliases=[SimpleNamespace(output_index=0, input_index=1)],
                pass_mutations=[pm],
                n_in=2,
            )
            delattr(art_ai, "executor")
            bank: dict = {}
            x0, x1 = torch.ones(2), torch.full((2,), 5.0)
            with rt.out_reuse_scope(bank, "sdk", 0):
                r_none = nb._lite_execute(art_none, [x0])
                r_ai = nb._lite_execute(art_ai, [x0, x1])
            assert len(r_none) == 1 and len(r_ai) == 1
            assert seen_4arg == [(2, "meta", None)]
            assert ex_map["alias_obj"].calls[0][1][0] is x1
            assert orig_calls == []
        finally:
            for k, v in saved.items():
                if v is None:
                    sys.modules.pop(k, None)
                else:
                    sys.modules[k] = v






