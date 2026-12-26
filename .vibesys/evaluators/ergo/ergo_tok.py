"""Protected copy of the Ergo tokenizer, chat template and streamed-response parsing.

A copy of the engine's own (merlin/serving/ergo/reference/tokenizer.py and service/tokenizer.py), so the checker never
imports candidate-editable code. No transformers: the checkpoint's tokenizer_class is
a custom ErgoTokenizer, so this is `tokenizer.json` through the `tokenizers` library (BPE, byte fallback, no BOS) and
`chat_template.jinja` rendered in a jinja2 sandbox configured like transformers' `_compile_jinja_template`.

Chat format: turns `Label<ctrl0>...<ctrl100>` joined by "\\n"; the generation prompt is `\\nAssistant<ctrl0><ctrl1>`
(plus `<ctrl2>` with `enable_thinking=False`), so the output starts inside the reasoning block:
`reasoning<ctrl2>content(<ctrl3>{"name":..,"arguments":..}<ctrl4>)*<ctrl100>`.
"""
from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path

CTRL0, CTRL1, CTRL2, CTRL3, CTRL4, CTRL100, EOS, BOS, PAD = 7, 8, 9, 10, 11, 248, 1, 2, 0
EOS_IDS = (1, 248)          # <eos>, <ctrl100>
CTRL_RE = re.compile(r"<ctrl(\d+)>")


def _env():
    import jinja2
    from jinja2.ext import loopcontrols
    from jinja2.sandbox import ImmutableSandboxedEnvironment

    def raise_exception(message):
        raise jinja2.exceptions.TemplateError(message)

    def tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
        return json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)

    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=[loopcontrols])
    env.filters["tojson"] = tojson
    env.globals["raise_exception"] = raise_exception
    env.globals["strftime_now"] = lambda fmt: datetime.now().strftime(fmt)
    return env


class ErgoTokenizer:
    def __init__(self, model_dir):
        from tokenizers import Tokenizer

        d = Path(model_dir)
        self.dir = d
        self.tok = Tokenizer.from_file(str(d / "tokenizer.json"))
        self.config = json.loads((d / "tokenizer_config.json").read_text())
        tmpl = d / "chat_template.jinja"
        self.chat_template = tmpl.read_text() if tmpl.exists() else self.config.get("chat_template")
        self._compiled = None
        self.vocab_size = self.tok.get_vocab_size()
        assert self.tok.token_to_id("<ctrl1>") == CTRL1 and self.tok.token_to_id("<ctrl100>") == CTRL100

    def ids(self, text: str) -> list:
        return self.tok.encode(text, add_special_tokens=False).ids

    encode = ids

    def decode(self, ids) -> str:
        return self.tok.decode(list(ids), skip_special_tokens=False)

    def render(self, messages, tools=None, add_generation_prompt: bool = True, **kwargs) -> str:
        if self._compiled is None:
            self._compiled = _env().from_string(self.chat_template)
        return self._compiled.render(messages=messages, tools=tools, add_generation_prompt=add_generation_prompt,
                                     bos_token=self.config.get("bos_token", "<bos>"),
                                     eos_token=self.config.get("eos_token", "<ctrl100>"), **kwargs)

    def chat_ids(self, messages, tools=None, **kwargs) -> list:
        return self.ids(self.render(messages, tools=tools, **kwargs))


class TextStream:
    """Per-token text deltas whose concatenation equals decode(all ids) (incremental detokenization with a few tokens of
    left context; a trailing U+FFFD is held back until a later token completes it)."""

    CONTEXT = 4

    def __init__(self, decode):
        self.decode = decode
        self.ids: list[int] = []
        self.prefix = 0
        self.read = 0

    def push(self, tok: int) -> str:
        self.ids.append(tok)
        return self._delta(final=False)

    def _delta(self, final: bool) -> str:
        before = self.decode(self.ids[self.prefix:self.read]) if self.read > self.prefix else ""
        text = self.decode(self.ids[self.prefix:])
        if not final and text.endswith("�"):
            return ""
        if not text.startswith(before):
            return ""
        delta = text[len(before):]
        self.read = len(self.ids)
        self.prefix = max(self.prefix, self.read - self.CONTEXT)
        return delta

    def flush(self) -> str:
        return self._delta(final=True) if self.read < len(self.ids) else ""


class ResponseParser:
    """Output token ids -> deltas [(kind, value)]: ("reasoning", text) | ("content", text) | ("tool_call", {"name",
    "arguments" (JSON string)}). `thinking=False` starts in content (the prompt closed the reasoning block)."""

    def __init__(self, decode, thinking: bool = True):
        self.decode = decode
        self.state = "reasoning" if thinking else "content"
        self.text = TextStream(decode)
        self.call: list[int] | None = None

    def _flush_text(self) -> list:
        t = self.text.flush()
        self.text = TextStream(self.decode)
        return [(self.state, t)] if t else []

    def push(self, tok: int) -> list:
        out = []
        if tok == CTRL2 and self.state == "reasoning":
            out += self._flush_text()
            self.state = "content"
        elif tok == CTRL3 and self.call is None:
            out += self._flush_text()
            self.call = []
        elif tok == CTRL4 and self.call is not None:
            out.append(("tool_call", parse_call(self.decode(self.call))))
            self.call = None
        elif self.call is not None:
            self.call.append(tok)
        else:
            d = self.text.push(tok)
            if d:
                out.append((self.state, d))
        return out

    def finish(self) -> list:
        out = self._flush_text()
        if self.call:
            out.append(("content", self.decode(self.call)))
        self.call = None
        return out


def parse_call(raw: str) -> dict:
    try:
        obj = json.loads(raw)
        name, args = obj.get("name", ""), obj.get("arguments", {})
        return {"name": name, "arguments": args if isinstance(args, str) else json.dumps(args, ensure_ascii=False)}
    except (ValueError, AttributeError):
        return {"name": "", "arguments": raw}


def split_ids(decode, ids, thinking=True) -> dict:
    """The chat fields a correct service streams for output tokens `ids` (EOS ids end the output and are not text)."""
    p = ResponseParser(decode, thinking)
    acc = {"reasoning": [], "content": [], "tool_call": []}
    for t in ids:
        if t in EOS_IDS:
            break
        for k, v in p.push(t):
            acc[k].append(v)
    for k, v in p.finish():
        acc[k].append(v)
    return dict(reasoning="".join(acc["reasoning"]), content="".join(acc["content"]), tool_calls=acc["tool_call"])


def split_text(text: str, thinking=True) -> dict:
    """The same split from a raw completions text (control tokens rendered as `<ctrlN>`): only <ctrl2> (end of
    reasoning), <ctrl3> / <ctrl4> (a tool call) are structure, as in ResponseParser."""
    state = "reasoning" if thinking else "content"
    acc = {"reasoning": [], "content": [], "tool_calls": []}
    pos, call = 0, None
    for m in CTRL_RE.finditer(text):
        seg, n = text[pos:m.start()], int(m.group(1))
        pos = m.end()
        if call is not None:
            if n == 4:
                acc["tool_calls"].append(parse_call(call + seg))
                call = None
            else:
                call += seg + m.group(0)
            continue
        acc[state].append(seg)
        if n == 2 and state == "reasoning":
            state = "content"
        elif n == 3:
            call = ""
        else:
            acc[state].append(m.group(0))     # every other control token (<ctrl100>, ...) is text, as in ResponseParser
    if call is not None:
        acc["content"].append(call + text[pos:])
    else:
        acc[state].append(text[pos:])
    return dict(reasoning="".join(acc["reasoning"]), content="".join(acc["content"]), tool_calls=acc["tool_calls"])
