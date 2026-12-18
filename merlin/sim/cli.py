"""Command-line utilities for Merlin's shared simulator contract (`python -m merlin.sim`)."""

from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
from pathlib import Path

from .runner import build_servingstudio_import_cmd
from .schema import (
    ALL_SIM_KINDS,
    SERVINGSTUDIO_KINDS,
    AlignmentReport,
    filter_servingstudio_rows,
    read_jsonl,
    write_jsonl,
)


def _cmd_inspect_rows(args: argparse.Namespace) -> int:
    rows = read_jsonl(args.path)
    print(f"Loaded {len(rows)} valid L1 kernel rows from {args.path}:")
    print(f"{'kind':18s} {'backend':8s} {'skew':10s} {'device_ms':>10s} {'provenance':24s} args")
    for r in rows:
        print(
            f"{r.kind:18s} {r.backend:8s} {r.skew:10s} {r.device_ms:10.4f} "
            f"{(r.provenance or '-'):24s} {json.dumps(r.args, sort_keys=True)}"
        )
    return 0


def _cmd_align(args: argparse.Namespace) -> int:
    raw = json.loads(Path(args.path).read_text(encoding="utf-8"))
    report = AlignmentReport.from_dict(raw)
    print(f"Alignment report: {report.model} / {report.profile} ({report.hardware}, {report.run_id})")
    print(f"{'metric':28s} {'measured':>10s} {'sim_pred':>10s} {'err%':>8s} {'tol%':>6s} status")
    for m in report.metrics:
        status = "OK" if m.within_tolerance else "DRIFT"
        print(
            f"{m.name:28s} {m.measured:10.2f} {m.sim_predicted:10.2f} "
            f"{m.error_pct:+7.2f}% {m.max_error_pct:5.1f}% {status}"
        )
    if args.strict and not report.all_within_tolerance:
        return 1
    return 0


def _cmd_export_sssim(args: argparse.Namespace) -> int:
    rows = read_jsonl(args.src)
    allowed = ALL_SIM_KINDS if getattr(args, "include_hybrid", False) else SERVINGSTUDIO_KINDS
    filtered = filter_servingstudio_rows(rows, prefer_skew=args.prefer_skew, allowed_kinds=allowed)
    n = write_jsonl(args.dst, filtered)
    print(f"Exported {n}/{len(rows)} ServingStudioSim-compatible L1 rows -> {args.dst}")
    return 0


def _cmd_servingstudio_import(args: argparse.Namespace) -> int:
    cmd = build_servingstudio_import_cmd(
        sim_repo=args.sim_repo,
        bench_files=args.bench,
        db_path=args.db,
        model=args.model,
        report_path=args.report,
        dry_run=args.dry_run,
    )
    print(shlex.join(cmd))
    if args.run:
        res = subprocess.run(cmd, cwd=str(args.sim_repo), check=False)
        return res.returncode
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m merlin.sim", description="Merlin simulator contract CLI")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_ins = sub.add_parser("inspect-rows", help="Validate and tabulate an L1 kernel JSONL file")
    p_ins.add_argument("path", type=Path)
    p_ins.set_defaults(func=_cmd_inspect_rows)

    p_al = sub.add_parser("align", help="Verify a sim-vs-hardware alignment JSON report")
    p_al.add_argument("path", type=Path)
    p_al.add_argument("--strict", action="store_true", help="Exit 1 if any metric exceeds tolerance")
    p_al.set_defaults(func=_cmd_align)

    p_exp = sub.add_parser(
        "export-sssim",
        help="Filter and deduplicate L1 JSONL rows for ServingStudioSim's ergo_rows.py --bench",
    )
    p_exp.add_argument("src", type=Path)
    p_exp.add_argument("dst", type=Path)
    p_exp.add_argument("--prefer-skew", default="real", choices=["real", "uniform"])
    p_exp.add_argument(
        "--include-hybrid",
        action="store_true",
        help="Include extended hybrid/speculative/fabric kinds (GDN, QSA, HC, MTP, all_to_all)",
    )
    p_exp.set_defaults(func=_cmd_export_sssim)

    p_ss = sub.add_parser("servingstudio-import", help="Print or run the ServingStudioSim L1 bench importer")
    p_ss.add_argument("--sim-repo", type=Path, required=True, help="Path to local ServingStudioSim checkout")
    p_ss.add_argument("--model", default="ergo", choices=["ergo", "glm5", "qwen"])
    p_ss.add_argument("--bench", action="append", required=True, help="L1 JSONL file(s) exported by kernel_bench")
    p_ss.add_argument("--db", type=Path, required=True, help="Target profile.db path (use a copy in /tmp)")
    p_ss.add_argument("--report", type=Path, default=None)
    p_ss.add_argument("--dry-run", action="store_true")
    p_ss.add_argument("--run", action="store_true", help="Execute the command instead of printing it")
    p_ss.set_defaults(func=_cmd_servingstudio_import)

    ns = ap.parse_args(argv)
    return int(ns.func(ns))


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
