"""Smoke test: the package skeleton imports."""
import importlib

import pytest


@pytest.mark.parametrize("mod", ["merlin.serving.ergo", "merlin.serving.ergo.reference", "merlin.serving.ergo.neuron",
                                 "merlin.serving.ergo.neuron.ops", "merlin.serving.ergo.neuron.engine",
                                 "merlin.serving.ergo.neuron.bench", "merlin.serving.ergo.neuron.tests",
                                 "merlin.serving.ergo.service"])
def test_import(mod):
    importlib.import_module(mod)


def test_kv_span_tokens_and_c32_min_kv_context():
    from merlin.serving.ergo.service import settings as S
    from merlin.serving.ergo.service.frontend import kv_span_tokens

    assert kv_span_tokens({"global_pages": 100, "cp": 4}) == 100 * 4 * 128
    assert kv_span_tokens({"global_pages": 3600, "cp": 4, "max_span_pages": 5792}) == 5792 * 128
    assert S.get("C32").min_kv_context == 720000
