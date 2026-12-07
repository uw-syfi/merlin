"""Lightweight benchmark scorecard schema shared across Merlin projects.

Every project writes small JSON summaries under `merlin/<domain>/<project>/bench/results/*.json`
(never raw multi-GB traces or pickles). `scripts/render_leaderboard.py` aggregates them into
`docs/LEADERBOARD.md`.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class Scorecard:
    project: str  # e.g. "serving/ergo", "serving/glm5_flash", "serving/qwen3_tts", "training/rl"
    workload: str  # e.g. "agentx-uc-c32", "agentx-uc-c1"
    hardware: str  # e.g. "trn2.48xlarge (16 chips / 64 LNC2)"
    date: str  # ISO date YYYY-MM-DD
    commit: str  # short git sha
    run_id: str  # VibeSys job id or local tag (e.g. "j490")
    primary_metric: str  # e.g. "tok/s/chip" or "p90_tok/s/user"
    primary_value: float
    valid: bool = True
    accuracy_gate: str = "pass"
    notes: str = ""
    metrics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Scorecard:
        return cls(**data)


def load_scorecards(root: Path) -> list[Scorecard]:
    cards: list[Scorecard] = []
    for path in sorted(root.glob("merlin/*/*/bench/results/*.json")):
        raw = json.loads(path.read_text(encoding="utf-8"))
        items = raw if isinstance(raw, list) else [raw]
        for item in items:
            cards.append(Scorecard.from_dict(item))
    return cards


def render_markdown_table(cards: list[Scorecard]) -> str:
    header = [
        "| Project | Workload | Primary Metric | Value | Gate | Run | Date | Commit | Notes |",
        "|---|---|---|---:|---|---|---|---|---|",
    ]
    rows = []
    for c in sorted(cards, key=lambda x: (x.project, x.workload, -x.primary_value)):
        status = c.accuracy_gate if c.valid else f"INVALID ({c.accuracy_gate})"
        rows.append(
            f"| `{c.project}` | `{c.workload}` | {c.primary_metric} | **{c.primary_value:.1f}** "
            f"| {status} | `{c.run_id}` | {c.date} | `{c.commit}` | {c.notes} |"
        )
    return "\n".join(header + rows) + "\n"
