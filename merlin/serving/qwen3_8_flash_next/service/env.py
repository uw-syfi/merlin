"""Centralized environment-variable helpers and active flag inventory for Qwen3.8-Flash-Next.

Runtime behavior should be driven by profile fields (`service/profiles.py`) and explicit
constructor parameters rather than ad-hoc `os.environ` lookups scattered across modules.
Only the variables below remain active at runtime:

- **Contract** (evaluator / checkpoint interface):
  `FLASHNEXT_MODEL_DIR`, `FLASHNEXT_MTP_ACCEPT`, `FLASHNEXT_MTP_AL_TABLE`.
- **Profile-bridged rank switches** (`profiles.RANK_ENV`, exported by `Supervisor` at spawn
  so explicit environment overrides still win):
  `FLASHNEXT_PD_ANNOUNCE`, `FLASHNEXT_PD_ASYNC_HANDOFF`, `FLASHNEXT_PD_ASYNC_RESTORE`,
  `FLASHNEXT_PD_GC_SYNC`, `FLASHNEXT_PD_STATS_PERIOD_S`, `FLASHNEXT_PLE_RESIDENT`,
  `FLASHNEXT_RANK_THREADS`, `FLASHNEXT_INBOX_READER`, `FLASHNEXT_NATIVE_TRIE`,
  `FLASHNEXT_SHM_RING`, `FLASHNEXT_EXCH_HDR_NP`, `FLASHNEXT_DECODE_PLE_NATIVE`,
  `FLASHNEXT_DECODE_OWN_FIRST`, `FLASHNEXT_PD_ARENA_SPLIT_MB`, `FLASHNEXT_HOST_RELINK`,
  `FLASHNEXT_HOST_RELINK_VERIFY_EVERY`.
- **Memory, NUMA & runtime overrides**:
  `FLASHNEXT_HOST_GUARD`, `FLASHNEXT_HOST_RAM_CAP_GB`, `FLASHNEXT_HOST_RAM_MARGIN_GB`,
  `FLASHNEXT_HOST_RESERVE_GB`, `FLASHNEXT_MALLOC_POLICY`, `FLASHNEXT_MALLOC_ARENA_MAX`,
  `FLASHNEXT_MALLOC_MMAP_THRESHOLD`, `FLASHNEXT_MALLOC_TRIM`, `FLASHNEXT_MALLOC_TRIM_THRESHOLD`,
  `FLASHNEXT_MALLOC_WARM_TRIM`, `FLASHNEXT_NUMA_PLACE`, `FLASHNEXT_NUMA_SPLIT_ROLES`,
  `FLASHNEXT_NUMA_DECODE_CPU_FRAC`, `FLASHNEXT_NEURON_LS`, `FLASHNEXT_PD_ARENA_GB`,
  `FLASHNEXT_PROMPT_SLAB`, `FLASHNEXT_PROMPT_SLAB_GB`, `FLASHNEXT_PROMPT_SLAB_HOLD_S`,
  `FLASHNEXT_TOKENIZE_MEMO`, `FLASHNEXT_SUPERVISOR_GC`, `FLASHNEXT_EXEC_BARRIER`,
  `FLASHNEXT_PD_POOL_STALL_S`, `FLASHNEXT_PD_PROGRESS_STALL_S`, `FLASHNEXT_PD_POOL_KILL_S`,
  `FLASHNEXT_PD_SELFTEST`, `FLASHNEXT_PD_POOL_CHECK`, `FLASHNEXT_PD_MTP_SELFTEST`,
  `FLASHNEXT_PD_EXPORT_PIECE_MS`, `FLASHNEXT_PD_EXPORT_MAX_CHUNKS`, `FLASHNEXT_PLE_SHARED`,
  `FLASHNEXT_PLE_RING_FDS`, `FLASHNEXT_PLE_TP_SHARD`, `FLASHNEXT_PREFILL_PLE_TP_SHARD`,
  `FLASHNEXT_PREFILL_DEFER_PLE`, `FLASHNEXT_ROW_SELECT`, `FLASHNEXT_PAD_MASK_FORM`,
  `FLASHNEXT_LM_HEAD_WORLD`, `FLASHNEXT_PD_RESTORE_AGREE_SELFTEST`,
  `FLASHNEXT_NATIVE_DIR`, `FLASHNEXT_ZSTD_LIB`, `FLASHNEXT_KEEP_RANK_DIRS`.
- **Diagnostics & profiling** (all off by default):
  `FLASHNEXT_PD_RESTORE_AGREE_FORCE`, `FLASHNEXT_PD_TURN1_MARGINS`,
  `FLASHNEXT_PD_DEBUG`, `FLASHNEXT_PD_KV_DIAG`, `FLASHNEXT_PD_PROFILER`,
  `FLASHNEXT_PD_PROFILE_TRIGGER`, `FLASHNEXT_HOST_CENSUS`, `FLASHNEXT_PLACE_CENSUS`,
  `FLASHNEXT_CPU_DIAG`, `FLASHNEXT_CPU_DIAG_PERIOD_S`, `FLASHNEXT_CPU_DIAG_STACK_HZ`,
  `FLASHNEXT_CPU_DIAG_STACK_PROCS`, `FLASHNEXT_CPU_DIAG_STACK_S`, `FLASHNEXT_CPU_DIAG_SYNC`,
  `FLASHNEXT_DECODE_PREP_PATCH_CHECK`, `FLASHNEXT_SHM_RING_CHECK_EVERY`,
  `FLASHNEXT_DEBUG_DUMP`, `FLASHNEXT_SIM_NKI_ENV`.
"""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence


def _src(env: Mapping[str, str] | None) -> Mapping[str, str]:
    return os.environ if env is None else env


def env_str(name: str, default: str = "", env: Mapping[str, str] | None = None) -> str:
    """Read a stripped string env var, returning `default` when unset or blank."""
    v = _src(env).get(name)
    if v is None:
        return default
    s = v.strip()
    return s if s else default


def env_bool(name: str, default: bool = False, env: Mapping[str, str] | None = None,
             *, strict: bool = False) -> bool:
    """Read a boolean env var ("1"/"0").

    When `strict=True`, only "0" or "1" (or unset/blank -> `default`) are accepted;
    otherwise any non-"0" value is truthy when `default=True` and only "1" is truthy
    when `default=False`.
    """
    v = _src(env).get(name)
    if v is None or not v.strip():
        return default
    s = v.strip()
    if strict:
        if s not in ("0", "1"):
            raise ValueError(f"{name} must be 0 or 1, got {s!r}")
        return s == "1"
    return (s != "0") if default else (s == "1")


def env_int(name: str, default: int, env: Mapping[str, str] | None = None,
            *, min_value: int | None = None, max_value: int | None = None) -> int:
    """Read an integer env var with optional range validation."""
    raw = _src(env).get(name)
    if raw is None or not raw.strip():
        return default
    s = raw.strip()
    try:
        val = int(s)
    except ValueError:
        raise ValueError(f"{name}={raw!r}: expected an integer") from None
    if min_value is not None and val < min_value:
        raise ValueError(f"{name}={raw!r}: must be >= {min_value}")
    if max_value is not None and val > max_value:
        raise ValueError(f"{name}={raw!r}: must be <= {max_value}")
    return val


def env_float(name: str, default: float, env: Mapping[str, str] | None = None,
              *, min_value: float | None = None, max_value: float | None = None) -> float:
    """Read a float env var with optional range validation."""
    raw = _src(env).get(name)
    if raw is None or not raw.strip():
        return default
    s = raw.strip()
    try:
        val = float(s)
    except ValueError:
        raise ValueError(f"{name}={raw!r}: expected a number") from None
    if min_value is not None and val < min_value:
        raise ValueError(f"{name}={raw!r}: must be >= {min_value}")
    if max_value is not None and val > max_value:
        raise ValueError(f"{name}={raw!r}: must be <= {max_value}")
    return val


def env_choice(name: str, choices: Sequence[str], default: str,
               env: Mapping[str, str] | None = None, *, empty_wins_default: str | None = None) -> str:
    """Read a string enum env var validated against `choices`.

    When `empty_wins_default` is given, an explicitly set empty string resolves to
    `empty_wins_default` instead of `default` (matching `profiles.RANK_ENV` override rules).
    """
    raw = _src(env).get(name)
    if raw is None:
        val = default
    else:
        s = raw.strip()
        val = s if s else (empty_wins_default if empty_wins_default is not None else default)
    if val not in choices:
        raise ValueError(f"{name}={val!r}: expected one of {tuple(choices)}")
    return val
