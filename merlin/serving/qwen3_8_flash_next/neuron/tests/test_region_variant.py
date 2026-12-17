"""CPU: held stage outputs that are internal to a region (Engine.regions extra / _held_internal; j187). PD_PREFILL_4C's
prefill at block granularity keeps the last layer's streams inside the last block (the head reads them there), so
holding them runs a variant region list: the same regions (13 blocks + the split-DP head cut), one of them (the last
block) with the extra output and a new signature, the others reusing the base list's compiled templates; the release schedule never drops the held name."""

from __future__ import annotations

import importlib.util
import json
import sys
import types
from types import SimpleNamespace

import pytest

from merlin.serving.qwen3_8_flash_next.neuron.engine import program as prog
from merlin.serving.qwen3_8_flash_next.neuron.engine import synth_checkpoint as S
from merlin.serving.qwen3_8_flash_next.neuron.engine.config import EngineConfig
from merlin.serving.qwen3_8_flash_next.reference.config import TextConfig
from merlin.serving.qwen3_8_flash_next.service.profiles import PROFILES

_STUB = importlib.util.find_spec("libtorch_neuronx_lite") is None
if _STUB:  # CPU host: engine.py imports the runtime module (dropped again below)
    sys.modules["libtorch_neuronx_lite"] = types.ModuleType("libtorch_neuronx_lite")
from merlin.serving.qwen3_8_flash_next.neuron.engine.engine import Engine  # noqa: E402

if _STUB:
    del sys.modules["libtorch_neuronx_lite"]


@pytest.fixture(scope="module")
def cfg(tmp_path_factory):
    d = tmp_path_factory.mktemp("cfg")
    (d / "config.json").write_text(json.dumps({"text_config": S.TEXT_CONFIG}))
    return TextConfig.from_model_dir(d)


def _weights(cfg):
    layers = {}
    for i in range(cfg.num_hidden_layers):
        lw = {"kind": "qsa" if cfg.is_attention(i) else "gdn"}
        if i in cfg.ple_layer_ids:
            lw["ple"] = {}
        layers[i] = lw
    return {"layers": layers}


def _shell(cfg, monkeypatch):
    kw = PROFILES["PD_PREFILL_4C"].engine_kwargs()
    # the block program (the profile serves "layer"), so fp8_ws_dq: fp8_esplit_pd runs one layer per region
    ecfg = EngineConfig(**dict(kw, context_buckets=(65536,), granularity="block",
                               impls=dict(kw["impls"], moe_routed="fp8_ws_dq")))
    e = Engine.__new__(Engine)
    e.ecfg, e.cfg, e.weights = ecfg, cfg, _weights(cfg)
    e._stages, e._region_cache, e._templates, e._release = {}, {}, {}, {}
    compiled = []
    real = prog.compile_region

    def compile_region(r, compile_fn=None, templates=None):
        hit = templates is not None and r.sig in templates
        out = real(r, compile_fn=lambda f: f, templates=templates)
        compiled.append((r.name, not hit))
        return out

    monkeypatch.setattr(prog, "compile_region", compile_region)
    return e, compiled


def test_last_layer_variant(cfg, monkeypatch):
    e, compiled = _shell(cfg, monkeypatch)
    key = ("prefill", 1)
    last = f"L{cfg.num_hidden_layers - 1}.out"
    base = e.regions(key)
    assert e.ecfg.granularity_for("prefill") == "block" and len(base) == 14       # 13 blocks + the head's seg 1
    outs = e.region_outputs(key)
    assert last not in outs
    inner = [n for n in (f"L{i}.out" for i in range(cfg.num_hidden_layers)) if n in outs]
    assert inner, "no layer stream between blocks"
    g = e.ecfg.granularity_for("prefill")
    assert e._held_internal(key, g, (inner[0], last, last, "no.such")) == (last,)
    assert e._held_internal(key, g, ()) == () and e._held_internal(key, g, (inner[0],)) == ()
    n_base = sum(new for _, new in compiled)
    var = e.regions(key, g, (last,))
    new = [nm for nm, fresh in compiled[len(base):] if fresh]
    k = next(i for i, r in enumerate(var) if last in r.outputs)                    # the last block (makes it)
    assert len(var) == len(base) and new == [var[k].name] and k == len(var) - 2  # only that block recompiles
    assert sum(last in r.outputs for r in var) == 1
    assert [r.sig for i, r in enumerate(var) if i != k] == [r.sig for i, r in enumerate(base) if i != k]
    assert var[k].sig != base[k].sig
    assert all(last not in rel for rel in e._release[(g, key, (last,))])
    assert e.regions(key, g, (last,)) is var and e.regions(key) is base           # cached apart
    assert n_base == len({r.sig for r in base})
