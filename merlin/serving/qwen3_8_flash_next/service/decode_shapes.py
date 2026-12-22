"""Device-validated decode pool shapes (plan 57, after job j233).

The decode engine's startup self-test (`qsa_sharded.decode_self_test`, at Engine construct) runs the sharded QSA
decode kernels on one layer's own pools, so its compiled shapes follow the pool: j233 failed it on device (attention
partials rel-L2 3.25e-3, identically on all 32 ranks) at 24,577 blocks, where j230 had passed the same test at
24,000 and the NKI CPU simulator passes the exact failing case. A served decode shape that no device run has passed
can therefore fail only on device, after a 64-device queue wait.

VALIDATED: shape key -> the jobs whose 32 decode ranks all passed the self-test at it. The key is what the test's
compiled shapes depend on: (kv_shards, C = max context, rows = `decode_self_test_rows`, num_blocks). Add an entry only
from a device log line "qsa sharded decode self-test passed (rows R, C C, N-block engine pools)" on every decode
rank (a decode bench or a served job). FAILED: keys whose self-test failed on device (identically on every rank).
pd16_job checks its profile before it launches the service (`check`); torch-free (the driver never loads the Neuron
runtime: `self_test_rows` is qsa_sharded.decode_self_test_rows, pinned equal by a test)."""

from __future__ import annotations

VALIDATED = {
    (2, 131072, 24, 18433): "j210",
    (2, 262144, 24, 18433): "j215 j217 j218 j220 j224",
    (2, 262144, 30, 24000): "j221 j227 j230",
    (2, 262144, 24, 27500): "j288 j299",  # Jobs E / F: AGENTX_PD16's B8 decode pool, all 32 decode ranks passed
    (2, 262144, 48, 27500): "j302 j305",  # PD_DECODE_8C_B16 (Job G's B16 decode); j305: D1 == D2 at B16 too
    (2, 262144, 64, 27500): "j330",  # PD_DECODE_8C_B16_V2G_K3: all 32 decode ranks passed S1
    (2, 262144, 64, 48000): "j521",  # PD_DECODE_8C_B24_V2G_K3_FP8KV_LA (48k blks): all 32 decode ranks passed S1
    (2, 262144, 64, 52000): "j336",  # PD_DECODE_8C_B24_V2G_K3_FP8KV_LA: all 32 decode ranks passed S1 (FP8 KV)
}
FAILED = {
    (2, 262144, 30, 24577): "j233",  # attention partials rel-L2 3.25e-3, |dm| 2.4e-7, |dl| / l 1.6e-3
    (2, 262144, 24, 24000): "j236",  # attention partials rel-L2 2.64e-3, |dm| 0.062, |dl| / l 0.059
}
DECODE_KERNEL_ROWS = 64  # qsa_sharded.DECODE_KERNEL_ROWS


def self_test_rows(decode_buckets, mtp_k: int) -> int:
    """qsa_sharded.decode_self_test_rows: max bucket x (k + 1), at least 16, at most one launch."""
    return min(DECODE_KERNEL_ROWS, max(16, max(decode_buckets) * (mtp_k + 1)))


def shape_key(profile) -> tuple | None:
    """The decode self-test shape of a P/D profile's decode pool (None: no decode pool, or no sharded decode
    kernels: no device self-test to match)."""
    from ..neuron.engine.config import EngineConfig

    pools = getattr(profile, "pool_profile", None)
    try:
        dec = pools("decode") if pools is not None else None
    except (KeyError, ValueError):
        dec = None
    if dec is None:
        return None
    e = EngineConfig(**dec.engine_kwargs())
    if not e.sharded_decode_kernels:
        return None
    return (e.kv_shards, e.max_pos, self_test_rows(e.decode_buckets, e.mtp_k), e.num_blocks)


def check(profile, validated=None, failed=None) -> dict:
    """{key, validated_by, failed_by, gap}: gap names the unvalidated key and the closest validated ones (same pool,
    same rows), None when a device run passed this shape; failed_by: the jobs whose self-test failed at it."""
    v = VALIDATED if validated is None else validated
    f = FAILED if failed is None else failed
    key = shape_key(profile)
    if key is None:
        return dict(key=None, validated_by=None, failed_by=None, gap=None)
    by = v.get(key)
    gap = None
    if f.get(key) is not None:
        gap = f"decode self-test shape {key} FAILED on device ({f[key]})"
    elif by is None:
        kv, C, rows, nb = key
        near = [f"{k} ({j})" for k, j in v.items() if k[0] == kv and (k[3] == nb or k[1:3] == (C, rows))]
        gap = (f"decode self-test shape (kv_shards {kv}, C {C}, rows {rows}, num_blocks {nb}) has no device pass; "
               f"nearest: {', '.join(near) or 'none'}")
    return dict(key=list(key), validated_by=by, failed_by=f.get(key), gap=gap)
