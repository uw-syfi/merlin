"""CPU mock of a whole-node qwen-agentx-pd16 deployment, for the static self-test only (never a measurement): the
shared evaluator's mock service (.vibesys/evaluators/qwen-flash-next/mock_server.py: the whole HTTP surface of the
contract and a stand-in model) with a deployment layout instead of its 2 x 32-rank one. It writes the constructor-audit
rows of the layout and declares its `pools` in /config.

    --layout pd       two 4-chip prefill pools (world 16 each) and one 8-chip decode pool (world 32): the 8:8 target
    --layout coloc    eight 2-chip colocated replicas (world 8 each): the base

--bug NAME (besides mock_server's own bugs) breaks the deployment contract in one way:
    pools-overlap    the decode pool declares chip 7 (which prefill1 holds) in place of its chip 8
    pools-short      /config leaves the last-but-one pool out (its chips are in no pool)
    pools-world      the decode pool declares world 16 x 2 instances while its ranks are world 32
    pools-role       only prefill pools, no decode pool
    idle-chips       the last pool's engine ranks are never built while /config still declares 16 chips
    mtp3             MTP k = 3 (AL 2.32): a draft length the task does not allow
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path.cwd()
sys.path.insert(1, str(ROOT / ".vibesys" / "evaluators" / "qwen-flash-next"))

import mock_server  # noqa: E402

LAYOUTS = {"pd": [("prefill0", "prefill", range(0, 4), 16, 1), ("prefill1", "prefill", range(4, 8), 16, 1),
                  ("decode", "decode", range(8, 16), 32, 1)],
           "coloc": [(f"replica{k}", "colocated", range(2 * k, 2 * k + 2), 8, 1) for k in range(8)]}
DEPLOYMENT_BUGS = ("pools-overlap", "pools-short", "pools-world", "pools-role", "idle-chips", "mtp3")


def pools(layout, bug):
    out = [dict(name=n, role=r, chips=list(c), world=w, instances=i, tp=4 if w >= 16 else 8) for n, r, c, w, i in
           LAYOUTS[layout]]
    if bug == "pools-overlap":
        out[-1]["chips"] = [7] + out[-1]["chips"][1:]
    if bug == "pools-short":
        out = out[:-2] + out[-1:]
    if bug == "pools-world":
        out[-1].update(world=out[-1]["world"] // 2, instances=2)
    if bug == "pools-role":
        out = [dict(p, role="prefill") for p in out]
    return out


def ranks(layout, bug):
    """(core, rank, world) of every engine rank the deployment constructs."""
    rows = []
    groups = LAYOUTS[layout][:-1] if bug == "idle-chips" else LAYOUTS[layout]
    for _, _, chips, world, inst in groups:
        cores = [4 * c + j for c in chips for j in range(4)]
        rows += [(core, i % world, world) for i, core in enumerate(cores)]
    return rows


def main():
    layout = os.environ.get("PD16_MOCK_LAYOUT", "pd")
    argv, bug = list(sys.argv[1:]), ""
    if "--bug" in argv:
        bug = argv[argv.index("--bug") + 1]
    if bug in DEPLOYMENT_BUGS:          # mock_server knows only its own bugs
        argv[argv.index("--bug") + 1] = ""
    rows = ranks(layout, bug)

    def write_audit(path, _bug=""):
        if not path:
            return
        with open(path, "a") as f:
            for core, rank, world in rows:
                f.write(json.dumps(dict(type="constructed", rank=rank, world=world, visible_cores=str(core),
                                        config=dict(layers=list(range(48)), world=world, model_dir="/model"),
                                        weight_bytes=128 * 10**9 // world, pool_bytes=10**10, pid=os.getpid())) + "\n")

    base_config = mock_server.Mock.config

    def config(self):
        cfg = base_config(self)
        cfg.update(chips=16, cores=64, replicas=len(LAYOUTS[layout]), pools=pools(layout, bug))
        if bug == "mtp3":
            cfg.update(mtp_draft_tokens=3, mtp_al=2.32)
        return cfg

    mock_server.write_audit = write_audit
    mock_server.Mock.config = config
    sys.argv = [sys.argv[0]] + argv
    mock_server.main()


if __name__ == "__main__":
    main()
