"""Stop a ladder at the runtime's first out-of-bounds report and name it (glm-agentx-uc-c64 plan 14, j25: 31 ranks
reported an out-of-bounds scatter from the first k 2 warm-up on; the runtime does not fail the launch, so the run went
on for minutes until a timed chain ended in nrta 1006). An access out of bounds voids every number after it."""

from __future__ import annotations

import re
from pathlib import Path

LINE = re.compile(rb"out[- ]of[- ]bounds? access", re.I)
FIELDS = (("core", r"\b(nd\d+:nc\d+)"), ("neff_idx", r"neff(?:_idx=| instruction index = )(\d+)"),
          ("engine", r"engine=(\w+)"), ("source", r"Source location: (\S+)"),
          ("hlo", r"(%?[\w.-]*(?:scatter|gather)[\w-]*\.\d+ = [^\n]{0,160})"))
BLOCK = 6000  # bytes from the first line that hold its report


class OobWatch:
    """Incremental scan of the ranks' logs; `poll` -> the first report {"rank", "line", "ranks", fields} or None."""

    def __init__(self, logs: list[Path]):
        self.logs, self.at, self.hit = logs, [0] * len(logs), {}

    def poll(self) -> dict | None:
        for r, lp in enumerate(self.logs):
            if r in self.hit or not lp.exists():
                continue
            with open(lp, "rb") as fh:
                fh.seek(self.at[r])
                buf = fh.read()
            m = LINE.search(buf)
            if m:
                self.hit[r] = self.at[r] + buf.rfind(b"\n", 0, m.start()) + 1
            self.at[r] += max(len(buf) - 64, 0)  # (a line cut by this read is seen whole by the next)
        return self.describe(min(self.hit)) if self.hit else None

    def describe(self, r: int) -> dict:
        with open(self.logs[r], "rb") as fh:
            fh.seek(self.hit[r])
            text = fh.read(BLOCK).decode(errors="replace")
        out = dict(rank=r, line=text.split("\n", 1)[0].strip()[:300], ranks=sorted(self.hit))
        for k, rx in FIELDS:
            m = re.search(rx, text)
            out[k] = m.group(1) if m else None
        return out


def text(h: dict, phase: str | None) -> str:
    """One line naming the report."""
    return (f"out-of-bounds access on rank {h['rank']} ({h['core']}) during {phase or 'no named phase'}: neff_idx "
            f"{h['neff_idx']}, {h['engine']}, {h['hlo']}, {h['source']}; ranks so far {h['ranks']}")
