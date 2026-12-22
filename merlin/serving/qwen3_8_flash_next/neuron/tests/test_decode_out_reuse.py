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


def test_engine_chain_launch_out_reuse_parity_sync_gran_clear_lru_and_debug_dump(monkeypatch):
    """Engine._chain_launch syncs out_reuse slot with H2D_REUSE parity, clears banks on granularity change,
    keeps at most 2 LRU (g, B, C, L) tags, and disables out_reuse when `_DEBUG_DUMP` is truthy."""
    with _fake_nb_env() as (rt, nb, _, orig_calls):
        from merlin.serving.qwen3_8_flash_next.neuron.engine import engine as eng_mod
        from merlin.serving.qwen3_8_flash_next.neuron.engine import program as prog
        from merlin.serving.qwen3_8_flash_next.neuron.engine.engine import Engine
        from merlin.serving.qwen3_8_flash_next.neuron.engine.state import Request

        monkeypatch.setattr(eng_mod, "_DEBUG_DUMP", "")

        art = _make_artifact("chain_r0", [((4, 4), torch.float32)])
        recorded_slots = []
        recorded_ids = []
        recorded_outs = []

        def r0_fn(ids, moe_live):
            ctx = getattr(rt._OUT_REUSE_TL, "ctx", None)
            recorded_slots.append(None if ctx is None else ctx.slot)
            recorded_ids.append(id(ids))
            res = nb._lite_execute(art, [ids, moe_live])
            out = res[0] if isinstance(res, tuple) and isinstance(res[0], torch.Tensor) else torch.zeros(4, 4)
            recorded_outs.append(out)
            return (out,)

        def make_regs(g):
            return [prog.Region(name=f"R0_{g}", stages=[], inputs=("ids", "moe_live"), outputs=("chain.out",),
                                fn=r0_fn, kinds=("head",), sig=(g,))]

        eng = Engine.__new__(Engine)
        eng.own, eng.n_groups, eng.dev = 0, 1, torch.device("cpu")
        eng.static_env, eng._static_keys, eng._hold = {}, frozenset(), []
        eng.timing = eng.progress = eng.ple_host = None
        eng.launches, eng.sync_every, eng.prefill_sync_every, eng.prefill_wait_lag = 0, 1000, 1, 0
        eng.lay = SimpleNamespace(padded=lambda n: False, split=True)
        cur_g = {"g": "block"}
        eng.ecfg = SimpleNamespace(
            mtp_k=3, pad_token=0, num_slots=16, sample_k=0, ple_window=False, decode_chain="block",
            impls={}, granularity_for=lambda ph: cur_g["g"],
        )
        eng.cfg = SimpleNamespace(ngram_size=3, eos_token_id=2, ple_layer_ids=(), ple_conv_state_len=9)
        regs_by_g = {"block": make_regs("block"), "block12_fast0": make_regs("block12_fast0")}
        eng._region_cache = {(g, (prog.CHAIN_PHASE, 4)): rs for g, rs in regs_by_g.items()}
        eng._release = {(g, (prog.CHAIN_PHASE, 4)): [()] for g in regs_by_g}
        eng.regions = lambda key, g, extra=(): regs_by_g[g]
        eng._held_internal = lambda key, g, hold: ()
        eng._block_table_t = lambda r, C: torch.arange(4, dtype=torch.int32)
        eng._moe_live = lambda live, n, ph: eng._h2d(torch.ones(n))

        req = Request(rid=1, slot=1, seq_len=10, blocks=[1], slots=[1], next_tok=5, drafts=[6, 7, 8], ngram_ctx=[2, 2])
        batches = [[req]]
        rows = [(req, [5, 6, 7, 8])]
        static = {"moe_live": torch.ones(8), "slots": torch.ones(2, dtype=torch.int64)}

        # 4 steps on block C=262144: parity 0, 1, 0, 1 synced with the H2D reuse `ids` bank!
        for _ in range(4):
            eng._chain_launch(batches, rows, B=2, C=262144, samp=None, accept=None, static=static)
        assert recorded_slots == [0, 1, 0, 1]
        assert recorded_ids[0] == recorded_ids[2] and recorded_ids[1] == recorded_ids[3]
        assert recorded_ids[0] != recorded_ids[1]
        assert recorded_outs[0] is recorded_outs[2] and recorded_outs[1] is recorded_outs[3]
        assert recorded_outs[0] is not recorded_outs[1]
        assert list(eng._out_reuse_banks.keys()) == [("block", 2, 262144, 4)]

        # Add C=131072, touch C=262144, then add C=65536 -> C=131072 (LRU) evicted!
        eng._chain_launch(batches, rows, B=2, C=131072, samp=None, accept=None, static=static)
        assert list(eng._out_reuse_banks.keys()) == [("block", 2, 262144, 4), ("block", 2, 131072, 4)]
        eng._chain_launch(batches, rows, B=2, C=262144, samp=None, accept=None, static=static)
        eng._chain_launch(batches, rows, B=2, C=65536, samp=None, accept=None, static=static)
        assert list(eng._out_reuse_banks.keys()) == [("block", 2, 262144, 4), ("block", 2, 65536, 4)]

        # Switching granularity clears all prior "block" banks immediately.
        cur_g["g"] = "block12_fast0"
        eng._chain_launch(batches, rows, B=2, C=262144, samp=None, accept=None, static=static)
        assert list(eng._out_reuse_banks.keys()) == [("block12_fast0", 2, 262144, 4)]
        assert orig_calls == []

        # _DEBUG_DUMP disables out_reuse cleanly.
        monkeypatch.setattr(eng_mod, "_DEBUG_DUMP", "1")
        eng._chain_launch(batches, rows, B=2, C=262144, samp=None, accept=None, static=static)
        assert recorded_slots[-1] is None
        assert orig_calls == ["chain_r0"]

        # keep=True and hold suspend active out_reuse inside Engine.run_regions.
        monkeypatch.setattr(eng_mod, "_DEBUG_DUMP", "")
        with rt.out_reuse_scope(eng._out_reuse_banks, ("block12_fast0", 2, 262144, 4), 0):
            eng.run_regions((prog.CHAIN_PHASE, 4), {"ids": torch.zeros(8, dtype=torch.int32),
                                                    "moe_live": torch.ones(8)}, keep=True)
            assert rt.out_reuse_active() is True
            eng.run_regions((prog.CHAIN_PHASE, 4), {"ids": torch.zeros(8, dtype=torch.int32),
                                                    "moe_live": torch.ones(8)}, hold=("ids",))
            assert rt.out_reuse_active() is True
        assert recorded_slots[-2:] == [None, None]
        assert orig_calls == ["chain_r0", "chain_r0", "chain_r0"]


def test_decode_prepare_two_slot_h2d_reuse_on_miss(monkeypatch):
    """decode_lookahead.prepare returns the exact same tensor on cache hit, writes the alternate ping-pong slot on
    miss (never clobbering the prior step's tensor), and reuses slot 0 on the second miss."""
    with _fake_nb_env() as (rt, _, _, _):
        from merlin.serving.qwen3_8_flash_next.neuron.engine import decode_lookahead as DLA
        from merlin.serving.qwen3_8_flash_next.neuron.engine import engine as eng_mod
        from merlin.serving.qwen3_8_flash_next.neuron.engine.engine import Engine
        from merlin.serving.qwen3_8_flash_next.neuron.engine.state import Request

        monkeypatch.setattr(eng_mod, "_DEBUG_DUMP", "")

        eng = Engine.__new__(Engine)
        eng.own, eng.n_groups, eng.dev = 0, 1, torch.device("cpu")
        eng._hold = []
        eng.comp_slot_on = True
        DLA.set_prep_patch(eng, False)  # the plain prepare (its patcher: test_decode_prep_patch)
        eng.ecfg = SimpleNamespace(
            decode_chain="block12_fast0", mtp_k=3, num_slots=16, ple_window=True,
            decode_buckets=(4,), context_buckets=(16384, 262144), impls={"gdn_decode": "g1"},
        )
        eng._block_table_t = lambda r, C: (torch.zeros(4096, dtype=torch.int32)
                                           if r is None else torch.full((4096,), r.blocks[-1], dtype=torch.int32))
        eng._moe_live = lambda live, n, ph: eng._h2d(torch.full((n,), float(live[0]), dtype=torch.float32))

        r0 = Request(rid=1, slot=2, seq_len=100, blocks=[1, 10], slots=[2], comp_slot=1)
        batches = [[r0]]

        # Miss 0 -> slot 0
        p0 = DLA.prepare(eng, batches, B=4, C=262144)
        bt0 = p0["inputs"]["block_tables"]
        assert int(bt0[0, 0]) == 10
        assert eng._h2d_reuse_ctx is None

        # Hit -> exact same tensor object, parity unchanged
        p0_hit = DLA.prepare(eng, batches, B=4, C=262144)
        assert p0_hit["inputs"]["block_tables"] is bt0

        # Miss 1 -> slot 1 (distinct object; bt0 MUST remain intact with value 10!)
        r0.blocks.append(20)
        p1 = DLA.prepare(eng, batches, B=4, C=262144)
        bt1 = p1["inputs"]["block_tables"]
        assert bt1 is not bt0
        assert int(bt0[0, 0]) == 10 and int(bt1[0, 0]) == 20

        # Miss 2 -> reuses slot 0 (`bt0`), leaves `bt1` intact with value 20!
        r0.blocks.append(30)
        p2 = DLA.prepare(eng, batches, B=4, C=262144)
        bt2 = p2["inputs"]["block_tables"]
        assert bt2 is bt0 and bt2 is not bt1
        assert int(bt2[0, 0]) == 30 and int(bt1[0, 0]) == 20

        # The prepare's own byte cap covers block tables wider than H2D_REUSE_MAX_BYTES (256 KB here, 1.5 MB at
        # B=24), and FLASHNEXT_DEBUG_DUMP turns the banks off cleanly (fresh tensors).
        assert DLA._PREP_H2D_MAX_BYTES >= eng_mod.H2D_REUSE_MAX_BYTES
        monkeypatch.setattr(eng_mod, "_DEBUG_DUMP", "1")
        r0.blocks.append(40)
        p3 = DLA.prepare(eng, batches, B=4, C=262144)
        assert p3["inputs"]["block_tables"] is not bt0 and p3["inputs"]["block_tables"] is not bt1
        assert int(p3["inputs"]["block_tables"][0, 0]) == 40 and int(bt1[0, 0]) == 20


def test_out_reuse_parity_on_both_launch_paths_env_meta_and_missing_backend(monkeypatch):
    """The deferred launch path takes its output-bank slot from the H2D reuse parity; the eager path (an instance
    `_decode_dynamic`) toggles `_out_reuse_parity`; `env_meta` logs `NEURON_RT_IO_RING_CACHE_SIZE`; a missing
    `native_backend` is a harmless no-op."""
    from merlin.serving.qwen3_8_flash_next.neuron.bench.probe_2chip import common

    monkeypatch.setenv("NEURON_RT_IO_RING_CACHE_SIZE", "16")
    meta = common.env_meta()
    assert meta["NEURON_RT_IO_RING_CACHE_SIZE"] == "16"

    with _fake_nb_env() as (rt, _, _, _):
        from merlin.serving.qwen3_8_flash_next.neuron.engine import engine as eng_mod
        from merlin.serving.qwen3_8_flash_next.neuron.engine import program as prog
        from merlin.serving.qwen3_8_flash_next.neuron.engine.engine import Engine
        from merlin.serving.qwen3_8_flash_next.neuron.engine.state import Request

        monkeypatch.setattr(eng_mod, "_DEBUG_DUMP", "")
        slots = []

        def r0_fn(ids, moe_live):
            ctx = getattr(rt._OUT_REUSE_TL, "ctx", None)
            slots.append(None if ctx is None else ctx.slot)
            return (torch.zeros(2),)

        regs = [prog.Region(name="R0", stages=[], inputs=("ids", "moe_live"), outputs=("chain.out",),
                            fn=r0_fn, kinds=("head",), sig=("s",))]
        eng = Engine.__new__(Engine)
        eng.own, eng.n_groups, eng.dev = 0, 1, torch.device("cpu")
        eng.static_env, eng._static_keys, eng._hold = {}, frozenset(), []
        eng.timing = eng.progress = eng.ple_host = None
        eng.launches, eng.sync_every, eng.prefill_sync_every, eng.prefill_wait_lag = 0, 1000, 1, 0
        eng.lay = SimpleNamespace(padded=lambda n: False, split=True)
        eng.ecfg = SimpleNamespace(
            mtp_k=1, pad_token=0, num_slots=8, sample_k=0, ple_window=False, decode_chain="block12_fast0",
            impls={}, granularity_for=lambda ph: "block12_fast0",
        )
        eng.cfg = SimpleNamespace(ngram_size=3, eos_token_id=2, ple_layer_ids=(), ple_conv_state_len=9)
        eng._release = {("block12_fast0", (prog.CHAIN_PHASE, 2)): [()]}
        eng.regions = lambda key, g, extra=(): regs
        eng._held_internal = lambda key, g, hold: ()
        req = Request(rid=1, slot=1, seq_len=4, blocks=[1], slots=[1], next_tok=3, drafts=[4], ngram_ctx=[2, 2])
        static = {"moe_live": torch.ones(4), "slots": torch.ones(2, dtype=torch.int64)}
        for _ in range(3):
            eng._chain_launch([[req]], [(req, [3, 4])], B=2, C=16384, samp=None, accept=None, static=static)
        assert slots == [0, 1, 0] and eng._h2d_reuse_parity == 1 and "_out_reuse_parity" not in eng.__dict__

        # The eager path also wraps run_regions in out_reuse_scope and toggles _out_reuse_parity.
        eng._decode_dynamic = lambda rows, B, L, C, samp=None, have=None: {"ids": torch.zeros(B * L, dtype=torch.int32)}
        for _ in range(2):
            eng._chain_launch([[req]], [(req, [3, 4])], B=2, C=16384, samp=None, accept=None, static=static)
        assert slots == [0, 1, 0, 0, 1] and eng._h2d_reuse_parity == 1

    # Missing libtorch_neuronx_lite.compile.native_backend is a no-op (even if installed on disk).
    monkeypatch.setitem(sys.modules, _NB_MOD, None)
    monkeypatch.setitem(sys.modules, "libtorch_neuronx_lite.compile", None)
    rt = importlib.import_module("merlin.serving.qwen3_8_flash_next.neuron.runtime")
    bank: dict = {}
    with rt.out_reuse_scope(bank, ("block12_fast0", 2, 16384, 2), 0):
        assert rt.out_reuse_active() is True
    assert rt.out_reuse_active() is False
