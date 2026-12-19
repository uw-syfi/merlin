"""CPU: plan 118's msgspec record parse on decode ranks (the pool profile's record_msgspec, pd_rank.pd_record_parser):

- the profile field picks plan 105's msgspec_pd_parser on either role (the 200M decode pool and T4096 prefill pools
  set it; main's profiles keep parse_pd_records), and without msgspec it stops the rank at start-up;
- on decode-pool payloads of 300-650 KB shaped like j685's (chat `new` records carrying the prompt, the router's
  `import` records, cancels, hints, host caps) the parse returns equal values of identical types, recursively; a
  payload msgspec refuses but json accepts falls back to parse_pd_records with the same result, and one neither
  accepts raises the same ValueError.
"""

from __future__ import annotations

import sys

import pytest

from merlin.serving.qwen3_8_flash_next.neuron.bench.bench_pd_decode import decode_payloads
from merlin.serving.qwen3_8_flash_next.service import pd_rank as RK
from merlin.serving.qwen3_8_flash_next.service.pd_rank import parse_pd_records
from merlin.serving.qwen3_8_flash_next.service.tests.test_pd_runtime import _outcome, _same


def test_profile_field_picks_msgspec(monkeypatch):
    pytest.importorskip("msgspec")
    from merlin.serving.qwen3_8_flash_next.service.profiles import PROFILES

    for role in ("decode", "prefill"):
        assert RK.pd_record_parser(role) is parse_pd_records
        assert RK.pd_record_parser(role, False) is parse_pd_records
        assert RK.pd_record_parser(role, True) is not parse_pd_records
    assert PROFILES["PD_DECODE_8C_B24_V2G_K3_FP8KV_LA"].record_msgspec is True
    assert PROFILES["PD_DECODE_8C"].record_msgspec is False and PROFILES["PD_PREFILL_4C_MTP"].record_msgspec is False
    pools = PROFILES["AGENTX_PD16_200M_B24_K3_T4096"].pool_profiles()
    assert {(ps.role, prof.record_msgspec) for ps, prof in pools} == {("prefill", True), ("decode", True)}
    monkeypatch.setitem(sys.modules, "msgspec", None)  # not installed: the field stops the rank at start-up
    with pytest.raises(ImportError):
        RK.pd_record_parser("decode", True)
    assert RK.pd_record_parser("decode") is parse_pd_records


def test_decode_payloads_parse_equal():
    pytest.importorskip("msgspec")
    fast = RK.pd_record_parser("decode", True)
    payloads = decode_payloads()
    assert [round(len(p) / 1e3) for p in payloads] == pytest.approx([300, 355, 480, 650], abs=12)
    for p in payloads:
        want, got = _outcome(parse_pd_records, p), _outcome(fast, p)
        assert want[0] == got[0] == "ok", (want[0], got[0])
        _same(want[1], got[1])
        assert {r["op"] for r in got[1]} == {"new", "import", "cancel", "hint", "host_cap"}
    # json accepts, msgspec refuses: the fall-back gives json's result; neither: the same ValueError
    lone = b'[{"op":"new","rid":5,"request_id":"\\ud800","prompt":[1,2]}]'
    nan = b'[{"op":"new","rid":6,"prompt":[1],"temperature":NaN}]'
    bad = b'[{"op":"new","rid":"7"}]'
    for p in (lone, nan, bad, b"[", b"{}"):
        want, got = _outcome(parse_pd_records, p), _outcome(fast, p)
        assert want[0] == got[0], (p, want, got)
        if want[0] == "ok":
            _same(want[1], got[1])
        else:
            assert want[1] == got[1] and issubclass(want[1][0], ValueError), (p, want, got)
