"""AgentX session text for the prefill bench (plan 69, bench_pd_prefill --text agentx): token ids of real AgentX trace
prompts as the harness builds them, split into two disjoint trace sets (A: fit, B: held-out evaluation).

Traces: the pinned corpus semianalysisai/cc-traces-weka-062126-256k at revision 8fecd2fc (the task image's offline
HuggingFace cache, $AGENTX_HF_HOME, default /opt/agentx/hf; sha256-checked), 393 traces sorted by id: even positions
are set A, odd positions set B.

Prompt tokens: the harness's weka loader turns each hash id of a request into a 64-token block of its coding pool at
offset Random(sha256(f"{base_seed}:{trace_id}:{hash_id}")[:8]).randrange(len(pool)) (wrapping), truncated to the
request's input length (`block_tokens`, `trace_prompt`). A trace's text is its main agent's longest request (each
request re-sends the session history, so it holds the earlier turns as its prefix), decoded and re-tokenized by the
model's tokenizer as the server sees it (no chat template). A session is the next traces of a set concatenated, cut at
the session length; sessions never share a trace.

The pool and base_seed come from the harness itself (agentx_pool.py under the harness's interpreter,
$AGENTX_VENV/bin/python, default /opt/agentx/venv), else from the committed dump bench/data/agentx_coding_pool.npz
(the same generator, agentx-harness 1.0.13, seed 42); the trace file has no fallback: without it --text agentx
refuses.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

REPO = "semianalysisai/cc-traces-weka-062126-256k"
REVISION = "8fecd2fc56694469f758f0afbbb6335ad3043740"
TRACES_SHA256 = "e39cd2ff3eba21d4a3664be51da743ac3d2149a1933898cafc7bfeac8147eeef"
BLOCK = 64
POOL_FILE = Path(__file__).resolve().parent / "data/agentx_coding_pool.npz"
MAIN_TYPES = ("s", "n")  # the main agent's requests (streaming / normal); subagent entries hold their own


def traces_file(hf_home: str | None = None) -> Path:
    home = Path(hf_home or os.environ.get("AGENTX_HF_HOME", "/opt/agentx/hf"))
    return home / "hub" / ("datasets--" + REPO.replace("/", "--")) / "snapshots" / REVISION / "traces.jsonl"


def load_traces(path: Path, check_sha: bool = True) -> list[dict]:
    raw = Path(path).read_bytes()
    if check_sha:
        got = hashlib.sha256(raw).hexdigest()
        if got != TRACES_SHA256:
            raise ValueError(f"{path}: sha256 {got} is not the pinned corpus's {TRACES_SHA256}")
    return sorted((json.loads(x) for x in raw.splitlines() if x.strip()), key=lambda t: t["id"])


def load_pool(model_dir: str, python: str | None = None) -> dict:
    """{"pool": int32 [N], "base_seed": int, "source": str}: the harness's own (agentx_pool.py under its
    interpreter), else the committed dump."""
    py = python or str(Path(os.environ.get("AGENTX_VENV", "/opt/agentx/venv")) / "bin/python")
    err = None
    if Path(py).is_file():
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "pool.npz"
            try:
                r = subprocess.run([py, "-I", str(Path(__file__).with_name("agentx_pool.py")), model_dir, str(out)],
                                   cwd=d, capture_output=True, text=True, timeout=900)
                if r.returncode == 0 and out.is_file():
                    return dict(_read_pool(out), source=f"harness {py}: {r.stdout.strip()[-200:]}")
                err = f"rc {r.returncode}: {(r.stderr or r.stdout)[-600:]}"
            except (OSError, subprocess.SubprocessError) as e:
                err = f"{type(e).__name__}: {e}"
    else:
        err = f"no harness interpreter at {py}"
    return dict(_read_pool(POOL_FILE), source=f"committed {POOL_FILE.name} ({err})")


def _read_pool(path: Path) -> dict:
    z = np.load(path)
    pool, seed, probe = z["pool"].astype(np.int64), int(str(z["base_seed"][0])), int(z["probe"][0])
    # the dump's check value: our offset rule reproduces the harness's (trace "probe", hash id 7)
    if _offset(seed, "probe", 7, len(pool)) != probe:
        raise ValueError(f"{path}: the block offset rule does not reproduce the harness's probe ({probe})")
    return dict(pool=pool, base_seed=seed, versions=str(z["versions"][0]))


def _offset(base_seed: int, trace_id: str, hash_id: int, n: int) -> int:
    s = int.from_bytes(hashlib.sha256(f"{base_seed}:{trace_id}:{hash_id}".encode()).digest()[:8], "big")
    return random.Random(s).randrange(n)


def block_tokens(pool: np.ndarray, base_seed: int, trace_id: str, hash_id: int) -> np.ndarray:
    """The 64 tokens of one hash id of one trace (WekaTraceLoader._decode_block_tokens)."""
    n = len(pool)
    a = _offset(base_seed, trace_id, int(hash_id), n)
    return pool[np.arange(a, a + BLOCK) % n]


def main_request(trace: dict) -> dict:
    """The main agent's longest request (its prompt holds the earlier turns)."""
    reqs = [r for r in trace["requests"] if r.get("type") in MAIN_TYPES and r.get("hash_ids")]
    return max(reqs, key=lambda r: (r["in"], -r["t"]))


def trace_prompt(trace: dict, pool: np.ndarray, base_seed: int) -> np.ndarray:
    """The longest main request's prompt tokens: its hash ids' blocks cut at its input length (a remainder past the
    blocks, in > 64 x hash ids, which no trace of the pinned corpus has, from a sha256-keyed pool offset)."""
    r = main_request(trace)
    toks = np.concatenate([block_tokens(pool, base_seed, trace["id"], h) for h in r["hash_ids"]])
    if r["in"] <= len(toks):
        return toks[:r["in"]]
    tail = r["in"] - len(toks)
    a = int.from_bytes(hashlib.sha256(f"{trace['id']}:tail".encode()).digest()[:8], "big") % max(len(pool) - tail, 1)
    return np.concatenate([toks, pool[a:a + tail]])


def split_sets(traces: list[dict]) -> dict:
    """Trace sets by position in id order: A even, B odd."""
    return {"A": traces[0::2], "B": traces[1::2]}


def sessions(traces: list[dict], n: int, length: int, prompt) -> tuple[list[list[int]], list[list[str]]]:
    """n sessions of `length` tokens: the set's next traces' prompts (prompt(trace) -> ids) concatenated, cut at
    `length`; (sessions, the trace ids of each)."""
    out, ids, k = [], [], 0
    for _ in range(n):
        cur, used = [], []
        while len(cur) < length:
            if k >= len(traces):
                raise ValueError(f"the trace set holds fewer than {n} x {length} tokens")
            cur += [int(x) for x in prompt(traces[k])]
            used.append(traces[k]["id"])
            k += 1
        out.append(cur[:length])
        ids.append(used)
    return out, ids


def agentx_sessions(model_dir: str, shape: dict, tok=None, hf_home: str | None = None,
                    python: str | None = None) -> dict:
    """shape {"A": (n, length), "B": (n, length)} -> {"A": [n sessions of length tokens], "B": [...], "meta": {...}}.
    tok: the model's tokenizer (`tokenizers.Tokenizer`): each trace's prompt is decoded and re-encoded with it (the
    server's view)."""
    path = traces_file(hf_home)
    if not path.is_file():
        raise FileNotFoundError(f"--text agentx: the pinned trace corpus is not at {path} (the task image's "
                                "/opt/agentx/hf; set AGENTX_HF_HOME)")
    traces = load_traces(path)
    pool = load_pool(model_dir, python)

    def prompt(t):
        ids = trace_prompt(t, pool["pool"], pool["base_seed"])
        if tok is None:
            return ids
        return tok.encode(tok.decode([int(x) for x in ids], skip_special_tokens=False),
                          add_special_tokens=False).ids

    sets = split_sets(traces)
    out, meta = {}, dict(corpus=f"{REPO}@{REVISION}", traces=len(traces), pool_source=pool["source"],
                         pool_tokens=len(pool["pool"]), pool_versions=pool["versions"],
                         retokenized=tok is not None, sets={})
    for s, (n, length) in shape.items():
        out[s], used = sessions(sets[s], n, length, prompt)
        meta["sets"][s] = dict(sessions=n, tokens=length, traces=used)
    out["meta"] = meta
    return out


if __name__ == "__main__":  # quick look: python -m ...agentx_text MODEL_DIR [HF_HOME]
    from tokenizers import Tokenizer

    md = sys.argv[1]
    t = Tokenizer.from_file(str(Path(md) / "tokenizer.json"))
    r = agentx_sessions(md, {"A": (8, 131072), "B": (4, 262144)}, tok=t,
                        hf_home=sys.argv[2] if len(sys.argv) > 2 else None)
    print(json.dumps(r["meta"])[:2000])
