"""CPU: plan 132's composition of plan 118 item 3 (the decode pool profile's record_msgspec: decode ranks parse with
plan 105's msgspec parser) and plan 121 stage 2a (FLASHNEXT_PROMPT_SLAB: records carry their prompt as "pt": [offset,
n, crc32]).

A decode rank builds its record parse as pd_rank.serve_pd does: pd_record_parser("decode", record_msgspec), wrapped by
prompt_slab.slab_parser with the rank's slab reader (the supervisor maps a slab only under FLASHNEXT_PROMPT_SLAB=1).
Its inbox payload joins the frontend's records as the router forwards them (the announced `new`, chat or /generate;
the soft hint as pd_runtime._soft_hint builds it; cancels; an import). In all four flag combinations the payload
parses to today's records (both flags off: inline prompts, json): the same records, keys in the same order, the same
values; a prompt that came through the slab is an array('I') of the same ids (plan 114's DSeq.u32 takes it as is),
an inline one a list.
"""

from __future__ import annotations

import json
import random
from array import array
from types import SimpleNamespace

import pytest

from merlin.serving.qwen3_8_flash_next.service import pd_arena, pd_rank, prompt_slab
from merlin.serving.qwen3_8_flash_next.service.prompt_slab import PromptSlab, SlabReader
from merlin.serving.qwen3_8_flash_next.service.protocol import cancel_record, chat_record, join_records, new_record

FLAGS = [(m, s) for m in (0, 1) for s in (0, 1)]


def flag_env(msgspec_on: int, slab_on: int) -> dict:
    """The flags: msgspec_on the profile's record_msgspec (pd_rank.pd_record_parser), slab_on FLASHNEXT_PROMPT_SLAB."""
    return {"record_msgspec": bool(msgspec_on), prompt_slab.SLAB_ENV: str(slab_on)}


def decode_parse(env: dict, reader):
    """serve_pd's parse on a decode rank: pd_record_parser, then slab_parser over the rank's reader (None: no slab)."""
    parse = pd_rank.pd_record_parser("decode", env["record_msgspec"])
    return prompt_slab.slab_parser(parse, reader if prompt_slab.slab_of(env) else None, as_list=False)


def prompts_of(seed: int, n: int) -> list:
    """Served-shaped prompts: long agent ones (never block-aligned), short ones, the uint32 ends."""
    rnd = random.Random(seed)
    out = []
    for i in range(n):
        k = rnd.choice([1, 2, 31, 1025]) if i % 5 == 0 else rnd.randint(2_000, 60_000)
        toks = [rnd.randrange(0, 151_936) for _ in range(k)]
        if i % 7 == 3:
            toks[0], toks[-1] = 0, 2**32 - 1
        out.append(toks)
    return out


def _gen(i: int, toks: list):
    return SimpleNamespace(request_id=f"g{i}", token_ids=toks, max_new_tokens=7 + i, ignore_eos=bool(i % 2),
                           eos_token_ids=[1, 2], pd=None)


def _chat(i: int):
    return SimpleNamespace(ignore_eos=bool(i % 2), temperature=0.25 * (i % 3), top_k=20, top_p=0.9,
                           seed=None if i % 2 else i)


def decode_payload(slab, prompts: list) -> bytes:
    """One decode inbox payload: per prompt its announced `new` record (by reference where the slab takes it), the
    router's soft hint, a cancel every fourth, then an import."""
    recs = []
    for i, toks in enumerate(prompts):
        pt = slab.put(toks) if slab is not None else None
        if i % 3 == 0:
            recs.append(new_record(i, _gen(i, toks), pt=pt))
        else:
            recs.append(chat_record(i, f"c{i}", toks if pt is None else None, 100, _chat(i), f"a{i % 4}", pt=pt))
        hint = dict(op="hint", rid=i, prompt=toks) if pt is None else dict(op="hint", rid=i, pt=pt)
        recs.append(json.dumps(hint, separators=(",", ":")).encode())
        if i % 4 == 1:
            recs.append(cancel_record(i - 1))
    recs.append(json.dumps(dict(op="import", rid=3, c0=0, c1=64, offset=0, nbytes=1, y1=5, drafts=[1],
                                ngram_ctx=[4, 5]), separators=(",", ":")).encode())
    return join_records(recs)


@pytest.mark.parametrize("msgspec_on,slab_on", FLAGS)
def test_decode_records_parse_as_today_in_every_flag_combination(msgspec_on, slab_on):
    if msgspec_on:
        pytest.importorskip("msgspec")
    prompts = prompts_of(132, 18)
    today = decode_payload(None, prompts)
    want = pd_rank.parse_pd_records(today)
    env = flag_env(msgspec_on, slab_on)
    inner = pd_rank.pd_record_parser("decode", env["record_msgspec"])
    assert (inner is pd_rank.parse_pd_records) == (not msgspec_on)
    assert ("msgspec_pd_parser" in getattr(inner, "__qualname__", "")) == bool(msgspec_on)
    slab = PromptSlab(2**27, hold=0.0) if slab_on else None
    reader = SlabReader(pd_arena.handles([slab.arena], spawning=False)[0]) if slab_on else None
    try:
        raw = decode_payload(slab, prompts)
        assert (raw == today) == (not slab_on)
        got = decode_parse(env, reader)(raw)
        assert [list(r) for r in got] == [list(r) for r in want]  # the same records, keys in the same order
        n_prompts = 0
        for g, w in zip(got, want):
            if "prompt" not in w:
                assert g == w
                continue
            n_prompts += 1
            p = g["prompt"]
            if slab_on:
                assert type(p) is array and p.typecode == "I"
            else:
                assert type(p) is list
            assert list(p) == w["prompt"] and {**g, "prompt": w["prompt"]} == w
        assert n_prompts == 2 * len(prompts)
        if slab_on:
            assert reader.counters["resolved"] == n_prompts and slab.counters["inline"] == 0
            assert len(raw) < len(today) // 50
    finally:
        if reader is not None:
            reader.close()
        if slab is not None:
            slab.close()


@pytest.mark.parametrize("msgspec_on", [0, 1])
def test_a_full_slab_mixes_inline_and_referenced_prompts(msgspec_on):
    """A slab too small for every prompt: the frontend writes the rest inline (today's format) in the same payload,
    and the decode parse under either parser still gives today's records."""
    if msgspec_on:
        pytest.importorskip("msgspec")
    prompts = prompts_of(118, 12)
    want = pd_rank.parse_pd_records(decode_payload(None, prompts))
    env = flag_env(msgspec_on, 1)
    slab = PromptSlab(64 * prompt_slab.UNIT, hold=0.0)  # 63 units of 1,024 tokens after the header
    reader = SlabReader(pd_arena.handles([slab.arena], spawning=False)[0])
    try:
        raw = decode_payload(slab, prompts)
        assert slab.counters["puts"] > 0 and slab.counters["inline_full"] > 0
        got = decode_parse(env, reader)(raw)
        assert [list(r) for r in got] == [list(r) for r in want]
        kinds = set()
        for g, w in zip(got, want):
            if "prompt" in w:
                kinds.add(type(g["prompt"]))
                assert list(g["prompt"]) == w["prompt"] and {**g, "prompt": w["prompt"]} == w
            else:
                assert g == w
        assert kinds == {array, list}
    finally:
        reader.close()
        slab.close()
