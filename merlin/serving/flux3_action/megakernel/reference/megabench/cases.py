"""Minimal ``Case`` for the vendored FLUX 3 Action task (MegaBench ``megabench/cases.py`` subset)."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Case:
    id: str
    family: str
    model: str
    phase: str
    params: dict = field(default_factory=dict)
    category: str = ""
    suite: str = ""
