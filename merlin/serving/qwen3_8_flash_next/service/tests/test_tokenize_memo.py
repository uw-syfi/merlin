"""Plan 142 (FLASHNEXT_TOKENIZE_MEMO): the memoized piecewise tokenization gives today's ids for every chat, on a
small trained byte-level BPE with Qwen-style added tokens and chat template (no checkpoint needed) and, when the
checkpoint is on disk, on the served model's own tokenizer; the flag's parsing; the configuration checks; the audit,
the kwargs bypass and the encode fallback; the frontend hook (flag off: today's _tokenize; on: same ids and hashes,
array('I') with the slab)."""

import asyncio
import json
import os
import random
from array import array
from pathlib import Path
from types import SimpleNamespace

import pytest

from merlin.serving.qwen3_8_flash_next.service import tokenize_memo as tm
from merlin.serving.qwen3_8_flash_next.service.frontend import Frontend, block_hashes
from merlin.serving.qwen3_8_flash_next.service.profiles import PROFILES
from merlin.serving.qwen3_8_flash_next.service.protocol import ChatRequest, InvalidRequest

QWEN_SPLIT = (r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*"
              r"|\s*[\r\n]+|\s+(?!\S)|\s+")
SPECIAL = ["<|endoftext|>", "<|im_start|>", "<|im_end|>", "<|x|>"]
NON_SPECIAL = ["<think>", "</think>", "<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>", "<|x|>y"]
TEMPLATE = (
    "{%- if tools %}<|im_start|>system\n# Tools\n{% for t in tools %}{{ t | tojson }}\n{% endfor %}<|im_end|>\n"
    "{% endif %}"
    "{%- for m in messages %}"
    "{%- if m.role == 'assistant' %}<|im_start|>assistant\n<think>\n{{ m.reasoning_content or '' }}\n</think>\n\n"
    "{% if m.content is string %}{{ m.content }}{% endif %}"
    "{% if m.tool_calls %}{% for c in m.tool_calls %}<tool_call>\n{{ c.function | tojson }}\n</tool_call>"
    "{% endfor %}{% endif %}<|im_end|>\n"
    "{% elif m.role == 'tool' %}<|im_start|>user\n<tool_response>\n{{ m.content }}\n</tool_response><|im_end|>\n"
    "{% else %}<|im_start|>{{ m.role }}\n{% if m.content is string %}{{ m.content }}"
    "{% else %}{% for p in m.content %}{{ p.text }}{% endfor %}{% endif %}<|im_end|>\n{% endif %}"
    "{%- endfor %}"
    "{%- if add_generation_prompt %}<|im_start|>assistant\n<think>\n{% endif %}")
WORDS = ("the of and to in is it you that he was for on are with as I his they be at one have this from or had by "
         "word but what some we can out other were all there when up use your how said an each she which do their "
         "café café über naïve 中文 \U0001f600 12345 3.14 x=y+1; {a: [1, 2]} <tag> <|im_ "
         "<think </thin <<|im_end|>> \t\t  \n\n\n").split(" ")


def text(rng, n):
    return " ".join(rng.choice(WORDS) for _ in range(n))


@pytest.fixture(scope="module")
def toy_dir(tmp_path_factory):
    tokenizers = pytest.importorskip("tokenizers")
    transformers = pytest.importorskip("transformers")
    from tokenizers import AddedToken, Regex, decoders, models, normalizers, pre_tokenizers, processors, trainers

    rng = random.Random(0)
    tk = tokenizers.Tokenizer(models.BPE())
    tk.normalizer = normalizers.NFC()
    tk.pre_tokenizer = pre_tokenizers.Sequence([pre_tokenizers.Split(Regex(QWEN_SPLIT), behavior="isolated"),
                                                pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)])
    tk.decoder = decoders.ByteLevel()
    tk.post_processor = processors.ByteLevel(trim_offsets=False)
    trainer = trainers.BpeTrainer(vocab_size=700, initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
                                  show_progress=False)
    tk.train_from_iterator([text(rng, 40) for _ in range(400)], trainer)
    tk.add_special_tokens([AddedToken(s, normalized=False, special=True) for s in SPECIAL])
    tk.add_tokens([AddedToken(s, normalized=False, special=False) for s in NON_SPECIAL])
    tok = transformers.PreTrainedTokenizerFast(tokenizer_object=tk, eos_token="<|im_end|>", pad_token="<|endoftext|>")
    tok.chat_template = TEMPLATE
    d = tmp_path_factory.mktemp("toytok")
    tok.save_pretrained(d)
    return d


@pytest.fixture()
def toy(toy_dir):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(toy_dir)


def chat_req(messages, tools=None, kwargs=None):
    return ChatRequest(messages=messages, tools=tools, chat_template_kwargs=kwargs or {}, max_tokens=None,
                       ignore_eos=False, temperature=0.0, top_k=1, top_p=1.0, seed=None, stream=False,
                       include_usage=False)


def conversation(rng, turns, tools=False):
    """AgentX-like growth: each turn repeats the history and adds an assistant and a user message; now and then a
    reasoning, a tool call, a tool result or a stripped tail (the harness's re-sent trailing user message)."""
    msgs = [{"role": "system", "content": text(rng, 60)}, {"role": "user", "content": text(rng, 80)}]
    out = [list(msgs)]
    for t in range(turns):
        a = {"role": "assistant", "content": text(rng, rng.randint(0, 30))}
        if rng.random() < 0.3:
            a["reasoning_content"] = text(rng, 10)
        if tools and rng.random() < 0.3:
            a["tool_calls"] = [{"type": "function", "function": {"name": "f", "arguments": {"k": text(rng, 3)}}}]
            msgs = msgs + [a, {"role": "tool", "content": text(rng, 40)}]
        else:
            msgs = msgs + [a]
        if rng.random() < 0.3:  # the previous trailing user message re-sent with its tail stripped
            last = max(i for i, m in enumerate(msgs) if m["role"] == "user")
            msgs[last] = dict(msgs[last], content=msgs[last]["content"][:-7])
        msgs = msgs + [{"role": "user", "content": text(rng, rng.randint(1, 120))}]
        out.append(list(msgs))
    return out


TOOLS = [{"type": "function", "function": {"name": "f", "description": "a <think> tool",
                                           "parameters": {"type": "object", "properties": {"k": {"type": "string"}}}}}]


# ---------------------------------------------------------------------------------------------------- flag
def test_memo_config_of():
    on = tm.MemoConfig(tm.DEFAULT_MB << 20, tm.DEFAULT_AUDIT)
    assert tm.memo_config_of({}) is None and tm.memo_config_of({tm.MEMO_ENV: "0"}) is None
    assert tm.memo_config_of({tm.MEMO_ENV: "1"}) == on and tm.memo_config_of({tm.MEMO_ENV: " On "}) == on
    # unset: the deployment profile's tokenize_memo; the variable overrides it
    assert tm.memo_config_of({}, default=True) == on and tm.memo_config_of({}, default=None) is None
    assert tm.memo_config_of({tm.MEMO_ENV: "0"}, default=True) is None
    # "" keeps its meaning on main, off, even over the profile (the frontend's own switch, not a rank's)
    assert tm.memo_config_of({tm.MEMO_ENV: ""}, default=True) is None
    assert tm.memo_config_of({tm.MEMO_ENV: " "}, default=True) is None
    for bad in ("2", "mb:64,audit:0", "audit:8", "size:3"):
        with pytest.raises(ValueError):
            tm.memo_config_of({tm.MEMO_ENV: bad})


# ---------------------------------------------------------------------------------------------------- checks
def fake_tok(cfg, split_special=False):
    return SimpleNamespace(backend_tokenizer=SimpleNamespace(to_str=lambda: json.dumps(cfg)),
                           split_special_tokens=split_special)


def test_memo_unsupported_configurations(toy):
    cfg = json.loads(toy.backend_tokenizer.to_str())
    assert tm.memo_unsupported(toy) is None and tm.memo_unsupported(fake_tok(cfg)) is None
    assert "split_special" in tm.memo_unsupported(fake_tok(cfg, split_special=True))
    assert tm.memo_unsupported(SimpleNamespace()) == "not a fast (tokenizers) tokenizer"

    def changed(fn):
        c = json.loads(json.dumps(cfg))
        fn(c)
        return tm.memo_unsupported(fake_tok(c))

    assert "added token" in changed(lambda c: c["added_tokens"][0].update(normalized=True))
    assert "added token" in changed(lambda c: c["added_tokens"][-1].update(rstrip=True))
    assert "added token" in changed(lambda c: c["added_tokens"][1].update(single_word=True))
    assert "normalizer" in changed(lambda c: c.update(normalizer={"type": "Lowercase"}))
    assert "pre-tokenizer Metaspace" in changed(lambda c: c.update(pre_tokenizer={"type": "Metaspace"}))
    assert "add_prefix_space" in changed(lambda c: c["pre_tokenizer"]["pretokenizers"][1].update(add_prefix_space=True))
    assert "dropout" in changed(lambda c: c["model"].update(dropout=0.1))
    assert "post-processor" in changed(lambda c: c.update(post_processor={"type": "TemplateProcessing"}))
    assert "truncation" in changed(lambda c: c.update(truncation={"max_length": 8}))
    assert changed(lambda c: c.update(normalizer={"type": "Sequence", "normalizers": [{"type": "NFC"}]})) is None


# ---------------------------------------------------------------------------------------------------- exactness
def test_split_is_leftmost_longest(toy):
    memo = tm.TokenizeMemo(toy, tm.MemoConfig(1 << 20, 0))
    s = "a<|x|>yb<|x|>b<|im_end|><|im_end|>\n<think></think><|im_"
    assert memo.split_re.split(s) == ["a", "<|x|>y", "b", "<|x|>", "b", "<|im_end|>", "", "<|im_end|>", "\n",
                                      "<think>", "", "</think>", "<|im_"]
    want = toy(s, add_special_tokens=False)["input_ids"]
    assert memo.encode_text(toy, s).tolist() == want and memo.encode_text(toy, s).tolist() == want


def test_memo_ids_equal_today_on_growing_conversations(toy):
    rng = random.Random(1)
    memo = tm.TokenizeMemo(toy, tm.MemoConfig(64 << 20, 0))
    n = 0
    for c in range(12):
        tools = TOOLS if c % 3 == 0 else None
        for msgs in conversation(rng, 6, tools=bool(tools)):
            req = chat_req(msgs, tools)
            assert memo.ids(toy, req).tolist() == tm.full_ids(toy, req)
            n += 1
    s = memo.stats()
    assert n == 84 and s["requests"] == 84 and s["hit_share"] > 0.5 and s["fallbacks"] == 0 and s["off"] is None


def test_small_budget_evicts_and_stays_exact(toy):
    rng = random.Random(2)
    memo = tm.TokenizeMemo(toy, tm.MemoConfig(1 << 20, 0))
    memo.budget = 20_000  # bytes: a few pieces
    for msgs in conversation(rng, 10):
        req = chat_req(msgs)
        assert memo.ids(toy, req).tolist() == tm.full_ids(toy, req)
        assert memo.nbytes <= memo.budget
    assert memo.c["evicted_bytes"] > 0


def test_kwargs_naming_apply_parameters_take_todays_path(toy):
    memo = tm.TokenizeMemo(toy, tm.MemoConfig(1 << 20, 0))
    msgs = [{"role": "user", "content": "hello there, " * 20}]
    req = chat_req(msgs, kwargs={"truncation": True, "max_length": 5})
    assert not memo.usable(req) and memo.ids(toy, req).tolist() == tm.full_ids(toy, req)
    assert len(tm.full_ids(toy, req)) == 5 and memo.c["kwargs_bypass"] == 1
    req = chat_req(msgs, kwargs={"enable_thinking": False})  # a template variable: the memo path
    assert memo.usable(req) and memo.ids(toy, req).tolist() == tm.full_ids(toy, req)


def test_audit_difference_turns_the_memo_off(toy):
    logs = []
    memo = tm.TokenizeMemo(toy, tm.MemoConfig(1 << 20, 2), log=logs.append)
    req = chat_req([{"role": "user", "content": "hi"}])
    good = tm.full_ids(toy, req)
    real = memo.encode_text
    memo.encode_text = lambda tok, txt, D=None: array("I", [x + 1 for x in real(tok, txt, D)])  # a wrong memo
    assert memo.ids(toy, req).tolist() == good  # request 1 is audited: today's ids are served
    assert memo.off and memo.c["audit_diffs"] == 1 and any("memo OFF" in x for x in logs) and not memo.lru
    assert memo.ids(toy, req).tolist() == good and memo.c["requests"] == 1  # off: today's path from here on


def test_audit_waits_for_an_idle_moment(toy):
    """A due audit is not run on a request encoded beside another memo request (a burst): the next idle one runs it."""
    memo = tm.TokenizeMemo(toy, tm.MemoConfig(1 << 20, 4))
    req = chat_req([{"role": "user", "content": "hi"}])
    memo.inflight = 1  # another tokenizer thread is inside memo.ids
    for _ in range(6):
        assert memo.ids(toy, req).tolist() == tm.full_ids(toy, req)
    assert memo.c["audits"] == 0 and memo.audit_due and memo.inflight == 1
    memo.inflight = 0
    memo.ids(toy, req)
    assert memo.c["audits"] == 1 and not memo.audit_due
    memo.ids(toy, req)
    assert memo.c["audits"] == 1  # request 8: the next one is due at request 9


def test_encode_error_falls_back_to_todays_path(toy):
    memo = tm.TokenizeMemo(toy, tm.MemoConfig(1 << 20, 0), log=lambda *a: None)

    def boom(tok, txt, D=None):
        raise RuntimeError("piece encode failed")

    memo.encode_text = boom
    req = chat_req([{"role": "user", "content": "hi"}])
    assert memo.ids(toy, req).tolist() == tm.full_ids(toy, req) and memo.c["fallbacks"] == 1
    bad = chat_req([{"role": "user", "content": "x"}], kwargs={"unknown_template_var": 1})
    assert memo.ids(toy, bad).tolist() == tm.full_ids(toy, bad)  # unknown variables render as today
    broken = chat_req([{"role": "user", "content": 5}])  # the render fails (iterates an int): today's 400 message
    with pytest.raises(InvalidRequest) as e:
        memo.ids(toy, broken)
    with pytest.raises(InvalidRequest) as f:
        tm.full_ids(toy, broken)
    assert e.value.status == f.value.status == 400 and e.value.message == f.value.message
    with pytest.raises(InvalidRequest) as e:  # a template error: today's 400 message
        memo.ids(toy, chat_req([{"role": "user", "content": "x"}], kwargs={"chat_template": "{{ raise_x( }}"}))
    with pytest.raises(InvalidRequest) as f:
        tm.full_ids(toy, chat_req([{"role": "user", "content": "x"}], kwargs={"chat_template": "{{ raise_x( }}"}))
    assert e.value.status == f.value.status == 400 and e.value.message == f.value.message


def test_self_test_rejects_a_wrong_split(toy, monkeypatch):
    real = tm.TokenizeMemo.encode_text

    def wrong(self, tok, txt, D=None):
        return real(self, tok, txt.replace("<|im_end|>", "<|im_end|> "), D)

    monkeypatch.setattr(tm.TokenizeMemo, "encode_text", wrong)
    with pytest.raises(tm.MemoUnsupported):
        tm.TokenizeMemo(toy, tm.MemoConfig(1 << 20, 0))


MODEL_DIR = os.environ.get("FLASHNEXT_TEST_TOKENIZER_DIR") or "/scratch/models/Qwen3.8-Flash-Next-FP8"


@pytest.mark.skipif(not (Path(MODEL_DIR) / "tokenizer.json").exists(), reason="served checkpoint not on disk")
def test_served_tokenizer_memo_equals_today():
    pytest.importorskip("transformers")
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL_DIR)
    assert tm.memo_unsupported(tok) is None
    memo = tm.TokenizeMemo(tok, tm.MemoConfig(64 << 20, 0))  # self-test included
    rng = random.Random(3)
    for c in range(4):
        for msgs in conversation(rng, 5, tools=c % 2 == 0):
            req = chat_req(msgs, TOOLS if c % 2 == 0 else None)
            assert memo.ids(tok, req).tolist() == tm.full_ids(tok, req)
    assert memo.stats()["hit_share"] > 0.5


# ---------------------------------------------------------------------------------------------------- frontend
class Inbox(list):
    put = list.append


def toy_frontend(tmp_path, toy_dir, monkeypatch, flag):
    monkeypatch.setenv(tm.MEMO_ENV, flag)
    fe = Frontend(PROFILES["AGENTX_2CHIP"], [Inbox()], tmp_path, log=lambda *a: None, model_dir=str(toy_dir))
    fe.start()
    fe.tok_loaded.result()
    return fe


def test_frontend_flag_off_is_todays_tokenize(tmp_path, toy_dir, monkeypatch):
    fe = toy_frontend(tmp_path, toy_dir, monkeypatch, "0")
    assert fe.memo_config is None and fe.memo is None
    monkeypatch.setattr(fe, "_tokenize_memo", lambda *a: pytest.fail("memo path with the flag off"))
    body = json.dumps({"messages": [{"role": "user", "content": "hi <think> there"}], "max_tokens": 3}).encode()
    req, ids, hashes = fe._tokenize(body)
    assert type(ids) is list and ids == tm.full_ids(fe.detok_tok, req) and hashes == block_hashes(ids)


def test_frontend_flag_on_same_ids_and_hashes(tmp_path, toy_dir, monkeypatch):
    on = toy_frontend(tmp_path, toy_dir, monkeypatch, "1")
    off = toy_frontend(tmp_path, toy_dir, monkeypatch, "0")
    assert on.memo is not None and off.memo is None
    rng = random.Random(4)
    for msgs in conversation(rng, 8, tools=True):
        body = json.dumps({"messages": msgs, "tools": TOOLS, "max_tokens": 5}).encode()
        r1, ids1, h1 = on._tokenize(body)
        r0, ids0, h0 = off._tokenize(body)
        assert type(ids1) is list and ids1 == ids0 and h1 == h0 and r1 == r0
    on.slab = object()  # plan 121: the prompt stays array('I') (the slab's form)
    _, ids2, h2 = on._tokenize(body)
    assert isinstance(ids2, array) and ids2.typecode == "I" and ids2.tolist() == ids0 and h2 == h0
    with pytest.raises(InvalidRequest):
        on._tokenize(b'{"messages": []}')
    assert on.memo.stats()["hit_share"] > 0.5 and on.memo.c["audits"] >= 1 and on.memo.c["audit_diffs"] == 0


def test_frontend_chat_record_bytes_flag_on_equal_off(tmp_path, toy_dir, monkeypatch):
    """The record a chat request puts (inline prompt) is the same bytes with the memo on."""
    msgs = conversation(random.Random(5), 3)[-1]
    body = json.dumps({"messages": msgs, "max_tokens": 5}).encode()

    async def put(fe):
        fe.ready = True
        task = asyncio.ensure_future(fe._chat(asyncio.StreamReader(), Writer(), body, {"x-correlation-id": "c"}, 0.0))
        while not fe.inboxes[0]:
            await asyncio.sleep(0.001)
        raw = fe.inboxes[0][0]
        rec = json.loads(raw)
        fe.on_leader(0, "tokens", [(rec["rid"], [7], "length")], 1.0)
        await task
        rec.pop("request_id")
        return rec

    on = asyncio.run(put(toy_frontend(tmp_path, toy_dir, monkeypatch, "1")))
    off = asyncio.run(put(toy_frontend(tmp_path, toy_dir, monkeypatch, "0")))
    assert on == off and len(on["prompt"]) > 100


class Writer:
    def write(self, b):
        pass

    async def drain(self):
        pass
