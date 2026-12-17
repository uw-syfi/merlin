"""The evaluation contract of qwen-agentx-pd16: the shared Qwen AgentX contract (`contract.load` on this task's
`task.json`, unchanged) plus the deployment contract in `pd16.json` (the whole node, the host-memory budget of the
whole deployment, the MTP draft lengths allowed, the two objectives and the operator's Milestone 1).

The returned dict is the shared contract with one more key, `pd16`, so every shared evaluator function (service
launch, chip audit, probes, harness run) takes it as it is.
"""
from __future__ import annotations

import json
from pathlib import Path

import contract as contracts

KEYS = {"cores", "host_private_gb", "allowed_mtp_draft_tokens", "objectives", "milestone", "note"}
OBJECTIVE_KEYS = {"throughput", "interactivity"}
MILESTONE_KEYS = {"name", "tput_per_chip", "median_intvty", "p90_intvty"}
CORES = 64                  # one trn2.48xlarge: 16 Trainium2 chips x 4 LNC2 logical cores


def require(ok, message):
    if not ok:
        raise AssertionError(message)


def _number(v):
    return type(v) in (int, float) and v > 0


def load(task_dir: Path) -> dict:
    task_dir = Path(task_dir)
    c = contracts.load(task_dir)
    require(c["deployment"] is None, "task.json: qwen-agentx-pd16 is one deployment, not side-by-side replicas "
                                     "(no 'deployment' key)")
    require(c["service"]["allowed_chips"] == [contracts.MAX_CHIPS],
            f"task.json: allowed_chips must be [{contracts.MAX_CHIPS}] (the whole node), got "
            f"{c['service']['allowed_chips']}")
    m = c["measurement"]
    require("concurrency" in m and "allowed_concurrency" not in m and "min_p90_intvty" not in m,
            "task.json: a fixed concurrency and no interactivity floor (the interactivity is the second objective)")
    require(m["headline_source"] == "tput_per_chip", "task.json: the headline is tput_per_chip over the audited chips")
    p = json.loads((task_dir / "pd16.json").read_text())
    require(isinstance(p, dict) and set(p) <= KEYS and set(p) >= KEYS - {"note"},
            f"pd16.json: keys must be {sorted(KEYS)}, got {sorted(p)}")
    require(p["cores"] == CORES, f"pd16.json: cores must be {CORES}")
    require(_number(p["host_private_gb"]), f"pd16.json: host_private_gb must be > 0, got {p['host_private_gb']!r}")
    drafts = p["allowed_mtp_draft_tokens"]
    k_max = int(c["mtp"]["max_draft_tokens"])
    require(isinstance(drafts, list) and drafts and len(set(drafts)) == len(drafts)
            and all(type(k) is int and 0 <= k <= k_max for k in drafts),
            f"pd16.json: allowed_mtp_draft_tokens must be distinct ints in 0..{k_max}, got {drafts!r}")
    o = p["objectives"]
    require(isinstance(o, dict) and set(o) == OBJECTIVE_KEYS and all(isinstance(v, str) and v for v in o.values())
            and len(set(o.values())) == 2, f"pd16.json: objectives must name {sorted(OBJECTIVE_KEYS)}")
    require(o["throughput"] == m["headline"], "pd16.json: the throughput objective is task.json's headline")
    ms = p["milestone"]
    require(isinstance(ms, dict) and set(ms) == MILESTONE_KEYS and isinstance(ms["name"], str)
            and all(_number(ms[k]) for k in MILESTONE_KEYS - {"name"}), f"pd16.json: milestone keys {MILESTONE_KEYS}")
    c["pd16"] = dict(cores=list(range(CORES)), host_private_bytes=int(p["host_private_gb"] * 1e9),
                     allowed_mtp_draft_tokens=sorted(drafts), objectives=dict(o), milestone=dict(ms))
    return c
