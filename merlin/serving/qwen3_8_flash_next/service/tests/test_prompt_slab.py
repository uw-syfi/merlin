"""Plan 121 stage 2a: the prompt slab (prompt_slab.py, FLASHNEXT_PROMPT_SLAB=1)."""

from __future__ import annotations

import json
import random
import zlib
from array import array
from types import SimpleNamespace

import pytest

from merlin.serving.qwen3_8_flash_next.service import pd_arena, prompt_slab
from merlin.serving.qwen3_8_flash_next.service.pd_rank import parse_pd_records
from merlin.serving.qwen3_8_flash_next.service.prompt_slab import (UNIT, PromptSlab, SlabError, SlabReader,
                                                                    resolve_records, slab_parser)
from merlin.serving.qwen3_8_flash_next.service.protocol import (NATURAL_EOS, _dumps, cancel_record, chat_record,
                                                                join_records, new_record)


def reader_of(slab: PromptSlab) -> SlabReader:
    return SlabReader(pd_arena.handles([slab.arena], spawning=False)[0])  # the /proc path, as a rank without DupFd


@pytest.fixture
def slab():
    s = PromptSlab(64 * UNIT, hold=0.0)
    r = reader_of(s)
    yield s, r
    r.close()
    s.close()


def stream_prompts(seed: int, n: int, scale: int = 40_000) -> list:
    """A served-shaped mix: long agent prompts (lengths spread over a decade around `scale`, never block-aligned on
    purpose) and short ones, ids over the whole vocabulary and a few at the uint32 ends."""
    rnd = random.Random(seed)
    out = []
    for i in range(n):
        n_tok = rnd.choice([1, 2, 31, 33, 1023, 1025]) if i % 5 == 0 else int(scale * 10 ** rnd.uniform(-0.6, 0.4))
        toks = [rnd.randrange(0, 151_936) for _ in range(n_tok)]
        if i % 7 == 3:
            toks[0], toks[-1] = 0, 2**32 - 1
        out.append(toks)
    return out


def test_flag_values():
    assert prompt_slab.slab_of({}) is False and prompt_slab.slab_of({prompt_slab.SLAB_ENV: "1"}) is True
    with pytest.raises(ValueError):
        prompt_slab.slab_of({prompt_slab.SLAB_ENV: "yes"})
    # unset: the deployment profile's prompt_slab; the variable overrides it
    assert prompt_slab.slab_of({}, default=True) is True and prompt_slab.slab_of({}, default=None) is False
    assert prompt_slab.slab_of({prompt_slab.SLAB_ENV: "0"}, default=True) is False
    # "" keeps its meaning on main, "0", even over the profile (the supervisor's own switch, not a rank's)
    assert prompt_slab.slab_of({prompt_slab.SLAB_ENV: ""}, default=True) is False
    assert prompt_slab.slab_of({prompt_slab.SLAB_ENV: " "}, default=True) is False
    assert prompt_slab.slab_bytes({}) == 2 * 2**30
    assert prompt_slab.slab_bytes({prompt_slab.SLAB_GB_ENV: "0.001"}) == 2**30 // 1000 // UNIT * UNIT
    with pytest.raises(ValueError):
        prompt_slab.slab_bytes({prompt_slab.SLAB_GB_ENV: "0.0000001"})
    assert prompt_slab.hold_s({}) == 60.0 and prompt_slab.hold_s({prompt_slab.HOLD_ENV: "0"}) == 0.0
    with pytest.raises(ValueError):
        prompt_slab.hold_s({prompt_slab.HOLD_ENV: "-1"})


def test_put_and_resolve_round_trip(slab):
    """Every prompt comes back as written: the same ids (as a list for prefill, an array('I') for decode, and as the
    router's uint32 view), "pt" is [offset, n, crc32 of the uint32 bytes], offsets are unit-aligned after the
    header, and the reader counts what it resolved."""
    s, r = slab
    prompts = [[0], [2**32 - 1], list(range(31)), list(range(1000, 2024)), [7] * 1025,
               random.Random(1).choices(range(151_936), k=5000)]
    pts = [s.put(p) for p in prompts]
    for p, pt in zip(prompts, pts):
        off, n, crc = pt
        assert off >= UNIT and (off - UNIT) % UNIT == 0 and n == len(p) and crc == zlib.crc32(array("I", p))
        got_list, got_arr = r.resolve(pt, as_list=True), r.resolve(pt, as_list=False)
        assert type(got_list) is list and got_list == p
        assert type(got_arr) is array and got_arr.typecode == "I" and got_arr.tolist() == p
        v = s.tokens(pt)
        assert v.format == "I" and list(v) == p and tuple(v[3:9]) == tuple(p[3:9])
    assert s.put(array("I", prompts[-1])) is not None  # an array is written as is
    assert r.info()["resolved"] == 2 * len(prompts) and r.info()["tokens"] == 2 * sum(map(len, prompts))
    st = s.stats()
    assert st["puts"] == len(prompts) + 1 and st["inline"] == 0 and st["touched_bytes"] >= UNIT


def test_header_is_checked_at_attach(slab):
    s, _ = slab
    h = pd_arena.handles([s.arena], spawning=False)[0]
    with pytest.raises(SlabError):  # another size than the supervisor's
        SlabReader(SimpleNamespace(**{**h.__dict__, "nbytes": h.nbytes - UNIT}))
    s.view[prompt_slab.HEADER.size + 8] ^= 1  # a bit of the test prompt
    with pytest.raises(SlabError, match="header"):
        SlabReader(h)
    s.view[prompt_slab.HEADER.size + 8] ^= 1
    s.view[0] ^= 1  # the magic
    with pytest.raises(SlabError, match="header"):
        SlabReader(h)
    s.view[0] ^= 1
    SlabReader(h).close()


def test_corruption_and_bad_references_are_fatal(slab):
    s, r = slab
    pt = s.put(list(range(100, 400)))
    good = r.resolve(pt, as_list=True)
    s.view[pt[0] + 4 * 17] ^= 0x40  # one token's bit changes after the record was made
    with pytest.raises(SlabError, match="crc32"):
        r.resolve(pt, as_list=True)
    s.view[pt[0] + 4 * 17] ^= 0x40
    assert r.resolve(pt, as_list=False).tolist() == good
    off, n, crc = pt
    for bad in ([off, n], [off, n, crc, 0], (off, n, crc), [off, n, str(crc)], [off, True, crc], [0, n, crc],
                [off + 2, n, crc], [off, 0, crc], [off, s.nbytes, crc], [off, n, -1], [off, n, 2**32]):
        with pytest.raises(SlabError):
            r.resolve(bad, as_list=True)
    with pytest.raises(SlabError):  # a record with both forms, or a reference in an op that carries no prompt
        resolve_records([dict(op="new", rid=1, pt=pt, prompt=good)], r, True)
    with pytest.raises(SlabError):
        resolve_records([dict(op="import", rid=1, pt=pt)], r, True)


def test_a_full_slab_and_out_of_range_ids_go_inline():
    s = PromptSlab(3 * UNIT, hold=0.0)  # the header and two units
    try:
        a = s.put(list(range(1024)))  # one unit
        assert a is not None and s.put(list(range(1025))) is None  # two units: no run fits
        assert s.put([-1]) is None and s.put([2**32]) is None and s.put([]) is None
        st = s.stats()
        assert (st["puts"], st["inline"], st["inline_full"], st["inline_range"]) == (1, 4, 1, 3)
        s.free(a)
        assert s.put(list(range(2048))) is not None  # freed (hold 0) and coalesced
    finally:
        s.close()


def test_freed_regions_wait_for_their_hold():
    """A retired prompt's region is reused only after the hold: a rank that parses a record of the retired request
    late still reads that request's tokens."""
    now = [100.0]
    s = PromptSlab(16 * UNIT, hold=10.0, clock=lambda: now[0])
    r = reader_of(s)
    try:
        a = s.put(list(range(2000)))
        s.free(a)
        now[0] += 9.9
        b = s.put(list(range(2000)))
        assert b[0] != a[0] and r.resolve(a, as_list=True) == list(range(2000))  # still the retired prompt
        assert s.stats()["held"] == 1 and s.stats()["reused"] == 0
        now[0] += 0.1
        c = s.put([5] * 2000)
        assert c[0] == a[0] and s.stats()["held"] == 0 and s.stats()["reused"] == 1  # first fit: the lowest run
        with pytest.raises(SlabError):
            r.resolve(a, as_list=True)  # a's reference now names other tokens: never silently
    finally:
        r.close()
        s.close()


def _old_new_record(rid, req) -> bytes:  # protocol.new_record before plan 121
    rec = {"op": "new", "rid": rid, "request_id": req.request_id, "prompt": req.token_ids,
           "max_new": req.max_new_tokens, "ignore_eos": req.ignore_eos, "eos": req.eos_token_ids}
    if req.pd:
        rec["pd"] = req.pd
        if "sample" in req.pd:
            rec.update(temperature=float(req.pd["sample"][0]), top_k=int(req.pd["sample"][1]),
                       top_p=float(req.pd["sample"][2]), seed=req.pd.get("seed"))
    return _dumps(rec).encode()


def _old_chat_record(rid, request_id, prompt, max_new, req, affinity) -> bytes:  # before plan 121
    return _dumps({"op": "new", "rid": rid, "request_id": request_id, "prompt": prompt, "max_new": max_new,
                   "ignore_eos": req.ignore_eos, "eos": list(NATURAL_EOS), "temperature": req.temperature,
                   "top_k": req.top_k, "top_p": req.top_p, "seed": req.seed, "affinity": affinity}).encode()


def _gen(i, toks, pd=None):
    return SimpleNamespace(request_id=f"g{i}", token_ids=toks, max_new_tokens=7 + i, ignore_eos=bool(i % 2),
                           eos_token_ids=[1, 2], pd=pd)


def _chat(i):
    return SimpleNamespace(ignore_eos=bool(i % 2), temperature=0.25 * (i % 3), top_k=20, top_p=0.9,
                           seed=None if i % 2 else i)


def test_inline_records_are_byte_identical():
    """Without a slab reference the record builders write today's bytes."""
    for i, toks in enumerate(stream_prompts(3, 12, scale=300)):
        for pd in (None, dict(pool=1), dict(sample=[0.5, 20, 0.9], seed=3)):
            assert new_record(i, _gen(i, toks, pd)) == _old_new_record(i, _gen(i, toks, pd))
        assert chat_record(i, f"c{i}", toks, 30, _chat(i), "aff" if i % 2 else None) == \
            _old_chat_record(i, f"c{i}", toks, 30, _chat(i), "aff" if i % 2 else None)


def _stream(slab, seed: int, n: int, scale: int):
    """One payload's records both ways (inline, and with references where the inline one carries a prompt): chat and
    /generate news, decode's soft hints, cancels and an import, in a served order."""
    inline, ref = [], []
    for i, toks in enumerate(stream_prompts(seed, n, scale)):
        pt = slab.put(toks)
        if i % 3 == 0:
            inline.append(new_record(i, _gen(i, toks)))
            ref.append(new_record(i, _gen(i, toks), pt=pt))
        else:
            inline.append(chat_record(i, f"c{i}", toks, 100, _chat(i), f"a{i % 4}"))
            ref.append(chat_record(i, f"c{i}", None, 100, _chat(i), f"a{i % 4}", pt=pt))
        inline.append(json.dumps(dict(op="hint", rid=i, prompt=toks), separators=(",", ":")).encode())
        ref.append(json.dumps(dict(op="hint", rid=i, pt=pt), separators=(",", ":")).encode())
        if i % 4 == 1:
            inline.append(cancel_record(i - 1))
            ref.append(cancel_record(i - 1))
    imp = json.dumps(dict(op="import", rid=3, c0=0, c1=64, offset=0, nbytes=1, y1=5, drafts=[1], ngram_ctx=[4, 5]),
                     separators=(",", ":")).encode()
    return join_records(inline + [imp]), join_records(ref + [imp])


@pytest.mark.parametrize("parser", ["json", "msgspec"])
def test_records_resolve_to_their_inline_parse(parser):
    """A served-shaped stream (long agent prompts, short ones, the uint32 ends): every record with a reference
    resolves to the record its inline form parses to (the same keys in the same order, the same values); on prefill
    ranks the prompt is a list, on decode ranks an array('I') of the same ids. The payload shrinks to the records'
    other fields."""
    if parser == "msgspec":
        pytest.importorskip("msgspec")
        from merlin.serving.qwen3_8_flash_next.service.pd_rank import msgspec_pd_parser

        parse = msgspec_pd_parser()
    else:
        parse = parse_pd_records
    s = PromptSlab(2**28, hold=0.0)
    r = reader_of(s)
    try:
        inline, ref = _stream(s, 11, 24, 40_000)
        want = parse(inline)
        pre = slab_parser(parse, r, as_list=True)(ref)
        assert [list(x.items()) for x in pre] == [list(x.items()) for x in want]
        assert all(type(x["prompt"]) is list for x in pre if x["op"] in ("new", "hint"))
        dec = slab_parser(parse, r, as_list=False)(ref)
        assert [list(x) for x in dec] == [list(x) for x in want]  # the same keys, in order
        for got, w in zip(dec, want):
            if w["op"] in ("new", "hint"):
                assert type(got["prompt"]) is array and got["prompt"].typecode == "I"
                assert got["prompt"].tolist() == w["prompt"] and {**got, "prompt": w["prompt"]} == w
            else:
                assert got == w
        assert len(ref) < len(inline) // 100, (len(ref), len(inline))
        assert slab_parser(parse, None, as_list=True) is parse
    finally:
        r.close()
        s.close()
