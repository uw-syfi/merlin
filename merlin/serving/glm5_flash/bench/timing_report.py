"""The step loops' run-queue wait per pool over a window, from a job's rank logs (service/loop_timing.py's lines).

    python -m merlin.serving.glm5_flash.bench.timing_report <dir with rank_r*_*.log> --start <t> --end <t>

t: epoch seconds or an ISO time (UTC where it has no zone): the scored window is start_time / end_time of the job's
agentx/profile_export_aiperf.json. Each rank's numbers are its last line inside the window minus its first, so the
window is short by up to two line periods (covered_s says how much was covered). One JSON line per pool: the leader's
wait per iteration (mean; p99 as the upper edge of its histogram bin, null above the last edge) and the rank with the
largest total wait."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from merlin.serving.glm5_flash.service.loop_timing import EDGES_MS, PREFIX


def when(text: str) -> float:
    try:
        return float(text)
    except ValueError:
        d = datetime.fromisoformat(text)
        return (d if d.tzinfo else d.replace(tzinfo=timezone.utc)).timestamp()


def lines(path: Path) -> list[dict]:
    out = []
    for ln in path.read_text(errors="replace").splitlines():
        _, sep, body = ln.partition("] " + PREFIX + "{")
        if sep:
            out.append(json.loads("{" + body))
    return out


def p99_ms(hist: list[int]) -> float | None:
    n, seen = sum(hist), 0
    for edge, c in zip(EDGES_MS, hist):
        seen += c
        if n and seen >= 0.99 * n:
            return edge
    return None


def rank_window(recs: list[dict], start: float, end: float) -> dict | None:
    recs = [r for r in recs if start <= r["t"] <= end]
    if len(recs) < 2:
        return None
    a, b = recs[0], recs[-1]
    n = b["runq"]["n"] - a["runq"]["n"]
    wait, cpu = (b["runq"][k] - a["runq"][k] for k in ("wait_s", "cpu_s"))
    return dict(rank=b["rank"], covered_s=round(b["t"] - a["t"], 1), iterations=n, wait_total_s=round(wait, 3),
                wait_mean_ms=round(1e3 * wait / n, 4) if n else None,
                cpu_mean_ms=round(1e3 * cpu / n, 4) if n else None,
                wait_p99_le_ms=p99_ms([y - x for x, y in zip(a["runq"]["hist"], b["runq"]["hist"])]))


def report(log_dir: Path, start: float, end: float) -> list[dict]:
    pools: dict = {}
    for path in sorted(log_dir.glob("rank_r*_*.log")):
        recs = lines(path)
        w = rank_window(recs, start, end)
        p = pools.setdefault(path.name.split("_")[1], dict(pool=None, ranks=[], missing=[]))
        if recs:
            p["pool"] = recs[-1]["pool"]
        if w:
            p["ranks"].append(w)
        else:
            p["missing"].append(path.name)
    out = []
    for name, p in pools.items():
        ws = p["ranks"]
        out.append(dict(replica=name, pool=p["pool"], ranks=len(ws), missing=p["missing"],
                        leader=next((w for w in ws if w["rank"] == 0), None),
                        worst=max(ws, key=lambda w: w["wait_total_s"]) if ws else None))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("log_dir", type=Path)
    ap.add_argument("--start", type=when, required=True)
    ap.add_argument("--end", type=when, required=True)
    a = ap.parse_args()
    for r in report(a.log_dir, a.start, a.end):
        print(json.dumps(r))


if __name__ == "__main__":
    main()
