"""Per-token streamed text.

`TextStream` turns generated ids into one text delta per token whose concatenation equals
`tokenizer.decode(all ids)` (skip_special_tokens=False, so an emitted special token such as `<|user|>` under
`ignore_eos` streams as text). The GLM tokenizer is byte-level BPE without cleanup, so decoding is concatenation of
bytes followed by UTF-8 decoding: the stream decodes only a window `ids[base:]` and moves `base` forward once the window
ends on a complete character. A trailing U+FFFD (a multibyte character still incomplete) is held back until a later
token completes it; the token still gets its (empty) delta.

`StopMatcher` applies OpenAI `stop` strings: text is emitted up to (not including) the first match, and a suffix that
could still start a stop string is held back until it is decided.
"""

from __future__ import annotations

_REPLACEMENT = "�"


class TextStream:
    REBASE = 16  # move the window start after this many tokens (whenever the window ends on a full character)

    def __init__(self, decode):
        self.decode = decode  # ids -> str, skip_special_tokens=False
        self.ids: list[int] = []
        self.base = 0
        self.sent = 0  # characters of decode(ids[base:]) already emitted

    def push(self, tok: int) -> str:
        self.ids.append(tok)
        win = self.decode(self.ids[self.base:])
        if win.endswith(_REPLACEMENT):
            return ""
        delta = win[self.sent:]
        if len(self.ids) - self.base >= self.REBASE:
            self.base, self.sent = len(self.ids), 0
        else:
            self.sent = len(win)
        return delta

    def flush(self) -> str:
        """Everything not yet emitted (the final token's chunk carries a held-back tail)."""
        if self.base == len(self.ids):
            return ""
        win = self.decode(self.ids[self.base:])
        delta = win[self.sent:]
        self.base, self.sent = len(self.ids), 0
        return delta


class StopMatcher:
    def __init__(self, stops):
        self.stops = [s for s in stops if s]
        self.pending = ""

    def feed(self, delta: str, final: bool) -> tuple[str, bool]:
        """-> (text to emit now, matched). After a match the request is over."""
        text = self.pending + delta
        best = -1
        for s in self.stops:
            i = text.find(s)
            if i >= 0 and (best < 0 or i < best):
                best = i
        if best >= 0:
            self.pending = ""
            return text[:best], True
        if final:
            self.pending = ""
            return text, False
        hold = 0
        for s in self.stops:
            for k in range(min(len(s) - 1, len(text)), hold, -1):
                if text.endswith(s[:k]):
                    hold = k
                    break
        self.pending = text[len(text) - hold:] if hold else ""
        return text[:len(text) - hold], False
