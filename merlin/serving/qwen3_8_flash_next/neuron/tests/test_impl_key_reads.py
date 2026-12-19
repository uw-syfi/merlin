"""Reads of the EngineConfig.impls keys outside DEFAULT_IMPLS fall back to main's value.

EngineConfig's `impls` holds DEFAULT_IMPLS' keys plus those a profile names. The keys outside DEFAULT_IMPLS (the
sharded decode's qsa_decode_write / qsa_decode_back / qsa_front_split, qsa_proj, qsa_ring_gather and the V2.7
prefill's qsa_back) appear only on the profiles that name them. Main's profiles (AGENTX_2CHIP, PD_DECODE_8C, ...)
name none of them. A subscript read such as `imp["qsa_decode_write"]` raises KeyError on those profiles, and only when
the stage runs; the config and warm-program dumps never execute a stage. So each read must be `.get(key, <main's
value>)`, or a bare `.get(key)` compared with a value. This static check scans the serving code for every such read.
The same holds for a pairing that only a running stage would reject: the comp_slot pools without the fused write
fail at EngineConfig construction (test_comp_slot_pools_take_the_fused_write).
"""

from __future__ import annotations

import ast
import pathlib

import pytest

from merlin.serving.qwen3_8_flash_next.neuron.engine.config import (
    DEFAULT_IMPLS, QSA_PROJ_IMPLS, QSA_RING_GATHERS, SHARDED_DECODE_DEFAULTS, EngineConfig)
from merlin.serving.qwen3_8_flash_next.service.profiles import PROFILES

PKG = pathlib.Path(__file__).resolve().parents[2]  # merlin/serving/qwen3_8_flash_next
# main's value of each key outside DEFAULT_IMPLS: what config.py's checks read when the key is absent
MAIN_VALUE = dict(SHARDED_DECODE_DEFAULTS, qsa_proj=QSA_PROJ_IMPLS[0], qsa_ring_gather=QSA_RING_GATHERS[0],
                  qsa_back="window")
SCANNED = ("neuron/engine", "neuron/ops", "neuron/bench", "service")
MAIN_PROFILES = ("AGENTX_2CHIP", "PD_DECODE_8C", "PD_PREFILL_4C", "PD_PREFILL_4C_MTP")


def bad_reads(src: str) -> list[tuple[int, str]]:
    """(line, reason) of each read of a MAIN_VALUE key in `src` that can raise KeyError or falls back to another value:
    a subscript load, `.get(key, default)` with a default other than main's value, or a bare `.get(key)` (None when
    absent) outside a comparison or an f-string message."""
    tree, bad = ast.parse(src), []
    compared = {id(n) for c in ast.walk(tree) if isinstance(c, ast.Compare) for n in (c.left, *c.comparators)}
    compared |= {id(f.value) for f in ast.walk(tree) if isinstance(f, ast.FormattedValue)}

    def key(node):
        return node.value if isinstance(node, ast.Constant) and node.value in MAIN_VALUE else None

    for n in ast.walk(tree):
        if isinstance(n, ast.Subscript) and isinstance(n.ctx, ast.Load) and key(n.slice):
            bad.append((n.lineno, f"[{key(n.slice)!r}] raises KeyError where the profile does not name it"))
        elif (isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "get" and n.args
              and key(n.args[0]) and not n.keywords):
            k = key(n.args[0])
            if len(n.args) == 1 and id(n) not in compared:
                bad.append((n.lineno, f".get({k!r}) without main's value {MAIN_VALUE[k]!r} outside a comparison or "
                                      "a message"))
            elif len(n.args) == 2 and not (isinstance(n.args[1], ast.Constant) and n.args[1].value == MAIN_VALUE[k]):
                bad.append((n.lineno, f".get({k!r}, ...) falls back to something other than main's {MAIN_VALUE[k]!r}"))
    return bad


def test_main_values_are_config_defaults():
    """MAIN_VALUE is config.py's own default, and no key in it is in DEFAULT_IMPLS: spelling every main value out
    on a main profile builds, so a read falling back to it behaves as the absent key does."""
    assert not set(MAIN_VALUE) & set(DEFAULT_IMPLS)
    for name in MAIN_PROFILES:
        kw = PROFILES[name].engine_kwargs()
        impls = EngineConfig(**kw).impls
        assert not set(MAIN_VALUE) & set(impls), name  # main's profiles name none of these keys
        EngineConfig(**dict(kw, impls=dict(impls, **MAIN_VALUE)))


def test_guard_flags_the_keyerror_pattern():
    """The checker flags the stage-closure reads that raised KeyError on main's profiles and passes the fixed ones."""
    bad = ('def stage(imp):\n    return f(write_impl=imp["qsa_decode_write"], back_impl=imp["qsa_decode_back"],\n'
           '             split=imp.get("qsa_front_split"), ring=cfg.impls.get("qsa_ring_gather", "2idx"))\n')
    assert sorted(ln for ln, _ in bad_reads(bad)) == [2, 2, 3, 3]
    good = ('def stage(imp):\n    return f(write_impl=imp.get("qsa_decode_write", "torch"),\n'
            '             back_impl=imp.get("qsa_decode_back", "off"), v27=imp.get("qsa_back") == "chunk_v27")\n'
            'raise ValueError(f"qsa_back={imp.get(\'qsa_back\')!r}")\n')
    assert bad_reads(good) == []


def test_comp_slot_pools_take_the_fused_write():
    """The decode comp_slot pools (ops/qsa_decode_front_pd.comp_slot_enabled: kv_shards 2, qsa_decode_scores
    "fused_pd_v4", aligned context buckets) are mirrored by qsa_decode_write "fused" only; with main's write "torch"
    qsa_sharded._project_write raised at the first decode step. EngineConfig refuses the pairing at construction, and
    every profile and deployment pool still builds, each with comp_slot on naming the fused write."""
    from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_decode_front_pd as FPD

    kw = PROFILES["PD_DECODE_8C_B16"].engine_kwargs()  # the root of every 200M decode pool
    e = EngineConfig(**kw)
    assert FPD.comp_slot_enabled(e) and e.impls["qsa_decode_write"] == "fused"
    with pytest.raises(ValueError, match="comp_slot"):
        EngineConfig(**dict(kw, impls=dict(kw["impls"], qsa_decode_write="torch")))
    with pytest.raises(ValueError, match="comp_slot"):
        EngineConfig(**dict(kw, impls={k: v for k, v in kw["impls"].items() if k != "qsa_decode_write"}))
    on = []
    for name, p in PROFILES.items():
        pools = [(f"{name}.{ps.name}", q) for ps, q in p.pool_profiles()] if hasattr(p, "pool_profiles") \
            else [(name, p)]
        for key, q in pools:
            e = EngineConfig(**q.engine_kwargs())
            if FPD.comp_slot_enabled(e):
                on.append(key)
                assert e.impls.get("qsa_decode_write", "torch") == "fused", key
    assert "PD_DECODE_8C_B16" in on and "PD_DECODE_8C" not in on


@pytest.mark.parametrize("sub", SCANNED)
def test_impl_reads_fall_back_to_main(sub):
    files = sorted(p for p in (PKG / sub).rglob("*.py") if "tests" not in p.relative_to(PKG).parts)
    assert files, sub
    found = [f"{p.relative_to(PKG)}:{ln}: {why}" for p in files for ln, why in bad_reads(p.read_text())]
    assert not found, "\n".join(found)
