"""Measured step and hand-off tables for the GLM sim, imported from JSON files that name the vibesys job that measured
them and the sha256 of the job output they were read from (glm-agentx-uc-c32 plan 13: the P/D plans 10 / 11 / 12 measure
the prefill-only replica's steps, the decode-only replica's verify iterations and the hand-off; the sim prices the P/D
deployment from them, `replay --table FILE`).

Format (one table per file, JSON object):
  format   "glm5-sim-table/1"
  kind     "prefill_steps" | "verify_steps" | "handoff"
  job      the vibesys job id that printed or kept the numbers ("j52")
  source   {"file": the job output file (as `vibesys-cli outputs <job>` writes it), "sha256": its sha256 (64 hex)}; when
           "file" resolves (absolute, or relative to the table file) its sha256 is checked, else it is recorded as
           unverified
  basis    prefill_steps: "warm" (a warm-up pass / probe step at 4 busy DP groups, the chunk ending at the bucket top;
           x C003C_PREFILL_WARM_SCALE 1.11, calibration 003c's in-run / warm factor) | "in-run" (as served, x 1.0).
           verify_steps: "pipelined" (back-to-back iterations at full width, ms per iteration; + PIPELINED_TO_SYNC_MS
           6.12 to the tables' basis) | "sync" (a synchronous step, the "spec BxC" warm-up lines' basis).
           handoff: "probe".
  rows     prefill_steps: [[T rows, C bucket, ms], ...]; verify_steps: [[B rows per group, C bucket, ms], ...]
  handoff  (kind handoff) {"out_gbps_rank", "in_gbps_rank" (GB/s per rank), "overlap" (bool: copies beside the steps),
           "stream" (bool, optional: the cached prefix leaves from admission), "p_inflation" / "d_inflation" (fractional
           step inflation beside the copies), "p_exposed_ms_per_page" / "d_exposed_ms_per_page", "exposed_kda_ms"}
  note     free text (optional)
Prefill rows become `Glm5CostConfig.prefill_step_ms_override` rows (replacing the same (T, C)), verify rows
`verify_step_ms_override` rows (B 16: the 16-row table; 24 / 32: those buckets' own), hand-off fields `PDConfig` fields.
`provenance` lists what was imported (job, source sha256 and whether it was checked, the table file's own sha256).
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .cost_model import C003C_PREFILL_WARM_SCALE, PIPELINED_TO_SYNC_MS, Glm5CostConfig

FORMAT = "glm5-sim-table/1"
KINDS = ("prefill_steps", "verify_steps", "handoff")
BASES = {"prefill_steps": ("warm", "in-run"), "verify_steps": ("pipelined", "sync"), "handoff": ("probe",)}
JOB_RE = re.compile(r"^j\d+$")
SHA_RE = re.compile(r"^[0-9a-f]{64}$")
HANDOFF_FIELDS = {"out_gbps_rank": float, "in_gbps_rank": float, "overlap": bool, "stream": bool, "p_inflation": float,
                  "d_inflation": float, "p_exposed_ms_per_page": float, "d_exposed_ms_per_page": float,
                  "exposed_kda_ms": float}


def sha256_file(path: Path | str) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass
class MeasuredTable:
    kind: str
    job: str
    source_file: str
    source_sha256: str
    source_verified: bool | None  # None: the source file is not at hand
    basis: str
    rows: list[tuple[int, int, float]] = field(default_factory=list)
    handoff: dict[str, Any] = field(default_factory=dict)
    path: str = ""
    sha256: str = ""
    note: str = ""

    def provenance(self) -> dict[str, Any]:
        return {"kind": self.kind, "job": self.job, "source_file": self.source_file,
                "source_sha256": self.source_sha256, "source_verified": self.source_verified, "basis": self.basis,
                "rows": len(self.rows), "table": self.path, "table_sha256": self.sha256}


def load_table(path: Path | str) -> MeasuredTable:
    """Read and check one table file (module docstring); raises ValueError on a malformed one or a source whose
    sha256 differs."""
    p = Path(path)
    raw = p.read_bytes()
    try:
        d = json.loads(raw)
    except json.JSONDecodeError as e:
        raise ValueError(f"{p}: not JSON ({e})") from e
    if not isinstance(d, dict) or d.get("format") != FORMAT:
        raise ValueError(f"{p}: format must be {FORMAT!r}")
    kind = d.get("kind")
    if kind not in KINDS:
        raise ValueError(f"{p}: kind {kind!r} not in {KINDS}")
    job = str(d.get("job") or "")
    if not JOB_RE.match(job):
        raise ValueError(f"{p}: job {job!r} is not a vibesys job id (j<N>): a table names the job that measured it")
    src = d.get("source") or {}
    sha = str(src.get("sha256") or "").lower()
    if not SHA_RE.match(sha):
        raise ValueError(f"{p}: source.sha256 must be the 64-hex sha256 of the job output the table was read from")
    sfile = str(src.get("file") or "")
    if not sfile:
        raise ValueError(f"{p}: source.file must name the job output file")
    basis = d.get("basis")
    if basis not in BASES[kind]:
        raise ValueError(f"{p}: basis {basis!r} not in {BASES[kind]} for {kind}")
    verified = None
    sp = Path(sfile) if Path(sfile).is_absolute() else p.parent / sfile
    if sp.is_file():
        got = sha256_file(sp)
        if got != sha:
            raise ValueError(f"{p}: {sp} has sha256 {got}, the table says {sha}")
        verified = True
    t = MeasuredTable(kind=kind, job=job, source_file=sfile, source_sha256=sha, source_verified=verified, basis=basis,
                      path=str(p), sha256=hashlib.sha256(raw).hexdigest(), note=str(d.get("note") or ""))
    if kind == "handoff":
        h = d.get("handoff")
        if not isinstance(h, dict) or not h:
            raise ValueError(f"{p}: a handoff table needs a non-empty 'handoff' object")
        for k, v in h.items():
            if k not in HANDOFF_FIELDS:
                raise ValueError(f"{p}: unknown handoff field {k!r}; known: {sorted(HANDOFF_FIELDS)}")
            if HANDOFF_FIELDS[k] is bool and not isinstance(v, bool):
                raise ValueError(f"{p}: handoff.{k} must be true / false")
            if HANDOFF_FIELDS[k] is float and (isinstance(v, bool) or not isinstance(v, (int, float)) or v < 0):
                raise ValueError(f"{p}: handoff.{k} must be a number >= 0")
        t.handoff = dict(h)
        return t
    rows = d.get("rows")
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"{p}: rows must be a non-empty list of [rows, context bucket, ms]")
    seen = set()
    for r in rows:
        if (not isinstance(r, list) or len(r) != 3 or not all(isinstance(x, (int, float)) and not isinstance(x, bool)
                                                              for x in r)):
            raise ValueError(f"{p}: row {r!r} is not [rows, context bucket, ms]")
        b, c, ms = int(r[0]), int(r[1]), float(r[2])
        if b != r[0] or c != r[1] or b <= 0 or c <= 0 or ms <= 0:
            raise ValueError(f"{p}: row {r!r}: integer rows and bucket, ms > 0")
        if (b, c) in seen:
            raise ValueError(f"{p}: row {b}x{c} twice")
        seen.add((b, c))
        t.rows.append((b, c, ms))
    return t


def apply_tables(tables: list[MeasuredTable], cost_cfg: Glm5CostConfig, pd_cfg=None):
    """Price `cost_cfg` (and `pd_cfg`, a `pd_runner.PDConfig`, if given) from the tables -> (cost_cfg, pd_cfg,
    provenance). Later tables win on the same row."""
    pre = {(t_, c): ms for t_, c, ms in cost_cfg.prefill_step_ms_override}
    ver = {(b, c): ms for b, c, ms in cost_cfg.verify_step_ms_override}
    pd_over: dict[str, Any] = {}
    for t in tables:
        if t.kind == "prefill_steps":
            f = C003C_PREFILL_WARM_SCALE if t.basis == "warm" else 1.0
            pre.update({(b, c): ms * f for b, c, ms in t.rows})
        elif t.kind == "verify_steps":
            add = PIPELINED_TO_SYNC_MS if t.basis == "pipelined" else 0.0
            ver.update({(b, c): ms + add for b, c, ms in t.rows})
        else:
            h = t.handoff
            for k, v in h.items():
                if k == "out_gbps_rank":
                    pd_over["out_bps_rank"] = float(v) * 1e9
                elif k == "in_gbps_rank":
                    pd_over["in_bps_rank"] = float(v) * 1e9
                elif k == "overlap":
                    pd_over["block"] = not v
                else:
                    pd_over[k] = v
    cost_cfg = cost_cfg.with_overrides({
        "prefill_step_ms_override": tuple((b, c, ms) for (b, c), ms in sorted(pre.items())),
        "verify_step_ms_override": tuple((b, c, ms) for (b, c), ms in sorted(ver.items())),
    })
    if pd_over:
        if pd_cfg is None:
            raise ValueError("a handoff table prices the P/D deployment: run it with --deployment pd")
        pd_cfg = pd_cfg.with_overrides(pd_over)
    return cost_cfg, pd_cfg, [t.provenance() for t in tables]
