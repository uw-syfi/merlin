"""MTP (speculative decoding) protocol of the Qwen3.8-Flash-Next AgentX evaluator (the GLM-5.3-Flash evaluator's mtp.py with
this model's table, k <= 6, and FLASHNEXT_* environment names).

SemiAnalysis rules: speed runs FIX the acceptance length (AL = mean tokens committed per verify step, bonus token
included) per draft length; accuracy is checked separately with REAL acceptance.

Service side (see CONTRACT-agentx.md, "MTP"):
  /config  mtp_draft_tokens  int 0..6 (absent = 0 = no MTP)
           mtp_al            float; for draft > 0 it must equal the frozen table value for that draft length
                             (for draft 0 it may be absent or 1.0)
  env      FLASHNEXT_MTP_ACCEPT    "synthetic" (measure) or "real" (check)
           FLASHNEXT_MTP_AL_TABLE  JSON object {"1": 1.65, ..., "6": 2.66} (the frozen table)
  /state   spec = {accept_mode, draft_tokens, verify_steps, committed_tokens, drafted_tokens}, cumulative counters
           since launch; required when draft > 0.

All functions here are pure (CPU-testable); evaluate.py calls them around the service it launches.
"""
from __future__ import annotations

import json
import math

COUNTERS = ("verify_steps", "committed_tokens", "drafted_tokens")


def require(ok, message):
    if not ok:
        raise AssertionError(message)


def table(contract):
    t = contract["mtp"]["acceptance_length"]
    return {int(k): float(v) for k, v in t.items()}


def launch_env(contract, mode):
    require(mode in ("synthetic", "real"), f"bad MTP accept mode {mode!r}")
    return dict(FLASHNEXT_MTP_ACCEPT=mode,
                FLASHNEXT_MTP_AL_TABLE=json.dumps({str(k): v for k, v in sorted(table(contract).items())}))


def declared(cfg, contract):
    """Validate /config's MTP keys; returns (draft_tokens, al). Draft 0 means no MTP (AL 1.0)."""
    draft = cfg.get("mtp_draft_tokens", 0)
    require(type(draft) is int and 0 <= draft <= int(contract["mtp"]["max_draft_tokens"]),
            f"/config mtp_draft_tokens must be an int in 0..{contract['mtp']['max_draft_tokens']}, got {draft!r}")
    al = cfg.get("mtp_al")
    if draft == 0:
        require(al is None or (type(al) in (int, float) and float(al) == 1.0),
                f"/config mtp_al must be absent or 1.0 without MTP, got {al!r}")
        return 0, 1.0
    want = table(contract)[draft]
    require(type(al) in (int, float) and math.isfinite(float(al)) and abs(float(al) - want) < 1e-9,
            f"/config mtp_al must equal the frozen AL {want} for {draft} draft tokens, got {al!r}")
    return draft, want


def spec_delta(before, after, draft):
    """Counters accumulated between two /state snapshots; validates their shape and internal consistency."""
    require(isinstance(after, dict) and isinstance(after.get("spec"), dict), "/state lacks the 'spec' stats object")
    a = after["spec"]
    b = (before or {}).get("spec") or {}
    out = dict(accept_mode=a.get("accept_mode"), draft_tokens=a.get("draft_tokens"))
    require(out["draft_tokens"] == draft, f"/state spec.draft_tokens {out['draft_tokens']!r} != /config {draft}")
    for k in COUNTERS:
        v1, v0 = a.get(k), b.get(k, 0)
        require(type(v1) is int and type(v0) is int and v1 >= v0 >= 0, f"/state spec.{k} must be non-decreasing ints")
        out[k] = v1 - v0
    n = out["verify_steps"]
    require(n > 0, "no MTP verify steps were recorded")
    require(out["drafted_tokens"] == n * draft,
            f"spec.drafted_tokens {out['drafted_tokens']} != verify_steps {n} x draft {draft} (every step must draft)")
    require(n <= out["committed_tokens"] <= n * (draft + 1),
            f"spec.committed_tokens {out['committed_tokens']} outside [{n}, {n * (draft + 1)}]")
    out["measured_al"] = out["committed_tokens"] / n
    return out


def verify_synthetic(before, after, draft, al, tol):
    """Measure stage: the mean committed per verify step must be within tol (relative) of the fixed AL.
    Returns dict(ok, reason, ...); never raises for a stats problem (the headline is then 0)."""
    try:
        d = spec_delta(before, after, draft)
        require(d["accept_mode"] == "synthetic", f"spec.accept_mode {d['accept_mode']!r}, expected 'synthetic'")
        err = d["measured_al"] / al - 1.0
        d["al_target"], d["al_rel_error"], d["al_tolerance"] = al, err, tol
        require(abs(err) <= tol, f"measured AL {d['measured_al']:.4f} differs from the fixed AL {al} by "
                                 f"{100 * err:+.2f}% (> {100 * tol:.1f}%)")
        d["ok"], d["reason"] = True, ""
        return d
    except AssertionError as exc:
        return dict(ok=False, reason=str(exc), al_target=al, al_tolerance=tol)


def verify_real(before, after, draft):
    """Check stage: real (exact greedy) acceptance was used; the real AL is informational. Raises on failure."""
    d = spec_delta(before, after, draft)
    require(d["accept_mode"] == "real", f"spec.accept_mode {d['accept_mode']!r}, expected 'real' in the check")
    return d
