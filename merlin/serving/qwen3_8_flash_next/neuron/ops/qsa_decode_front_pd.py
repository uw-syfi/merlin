"""The 200M decode pools' fused QSA decode front, qsa_decode_scores "fused_pd_v4": plan 58's front with K_F V4
(`_select_v4` nosb_768), the compacted K_S V4, the contiguous comp_slot pools (F3) and plan 106's rank split.
origin/main's front, qsa_decode_scores "fused_pd" (PD_DECODE_8C), is ops/qsa_decode_front_pd_main.py.

Plan 58: PD_DECODE_8C's sharded QSA decode front (kv_shards 2) with two NKI kernels (`qsa_decode_front_pd_nki`: K_F
sequence-shared scores + exact local top-512 + candidate pack, K_S exact count + groups / vmask emission) in place of
today's three kernel launches and ~35 XLA glue ops (`qsa_sharded.decode_front` with select "radix", scores "nki").

    decode_front_pd = qsa_sharded._project_write (unchanged) -> K_F -> "kv" all-gather (unchanged collective) -> K_S

The output (q, gate, groups [B, 1, 513] int32, valid [B, 1, 2052] bf16) is bit for bit today's (valid as the 0 / 1
bf16 `decode_attn_args` makes of it), ties included, so `decode_back` (attention kernel, LSE merge) is unchanged.

Rows per sequence L (static, from the row count): a verify step and MTP pass 1 run L = k + 1 = 3 rows per request in
sequence-major order (rows 3 b + j share request b's block table: Engine._decode_inputs / _mtp_decode_inputs, padding
rows all-SINK); MTP pass 2 runs 1. K_F at L = 3 reads one block table per sequence, so L = 3 must be right: ROWS_L3 /
ROWS_L1 hold the row counts PD_DECODE_8C's buckets produce (B4 / B8 / B10 / B12 / B16 x 3 and x 1); a count in
neither set raises at trace time, never a silent L. 12 is in both (B4's verify, B12's MTP pass 2): K_F at L = 1 reads
every row's own table, which the sequence-major layout repeats, and gives each row the bits of its 4 columns (premise
P1), so L = 1 is exact on either layout; a row count in both runs L = 1 unless the engine's buckets produce it at
L = 3 only (`configure_rows`: an engine without B12 keeps B4's verify at L = 3, one gather per sequence).

`front_pd_self_test`: device startup check against today's chain (bitwise; see its docstring). CPU references and the
NKI simulator tests: tests/test_qsa_front_pd.py; the device bench: bench/bench_qsa_front_pd.py.
"""

from __future__ import annotations

import hashlib
import os
import time
from pathlib import Path

import torch

from . import qsa as Q
from . import qsa_sharded as SH

ROWS_L5 = (20, 40, 50, 60, 80, 120, 160)  # verify / MTP pass-1 rows of B4..B32 at MTP k = 4 (L = 5)
ROWS_L4 = (16, 32, 40, 48, 64, 96, 128)   # verify / MTP pass-1 rows of B4..B32 at MTP k = 3 (L = 4)
ROWS_L3 = (12, 24, 30, 36, 48, 72, 96)    # verify / MTP pass-1 rows of B4..B32 at MTP k = 2 (L = 3)
ROWS_L1 = (4, 8, 10, 12, 16, 24, 32)      # MTP pass-2..k rows (1 per request); overlaps prefer L = 1
ROWS_BY_L = {1: ROWS_L1, 3: ROWS_L3, 4: ROWS_L4, 5: ROWS_L5}
MAX_LAUNCH_ROWS = 128                     # K_F single-launch envelope (Rp <= 64, wave-batched select <= 104 KiB SBUF)
_ENGINE_ROWS = None                       # (L_cfg, verify rows, L = 1 rows) of the engine's buckets (`configure_rows`)
PROGRAMS = 2             # the LNC2 grid every entry launches on
KERNEL_FILES = ("qsa_decode_front_pd_nki.py", "qsa_front_scores_contig_nki.py",
                "qsa_decode_select_nki.py", "qsa_sharded_decode_nki.py")
CONTIG_ENTRIES = (
    "qsa_dec_front_contig_l5", "qsa_dec_front_contig_l4",
    "qsa_dec_front_contig_l3", "qsa_dec_front_contig_l1",
    "qsa_dec_front_contig_l5_dbg", "qsa_dec_front_contig_l4_dbg",
    "qsa_dec_front_contig_l3_dbg", "qsa_dec_front_contig_l1_dbg",
    "qsa_dec_front_contig_l5_640", "qsa_dec_front_contig_l4_640",
    "qsa_dec_front_contig_l3_640", "qsa_dec_front_contig_l1_640",
    "qsa_dec_front_contig_l5_640_dbg", "qsa_dec_front_contig_l4_640_dbg",
    "qsa_dec_front_contig_l3_640_dbg", "qsa_dec_front_contig_l1_640_dbg",
    "qsa_dec_front_contig_l5_576", "qsa_dec_front_contig_l4_576",
    "qsa_dec_front_contig_l3_576", "qsa_dec_front_contig_l1_576",
    "qsa_dec_front_contig_l5_576_dbg", "qsa_dec_front_contig_l4_576_dbg",
    "qsa_dec_front_contig_l3_576_dbg", "qsa_dec_front_contig_l1_576_dbg",
    "qsa_dec_front_contig_l4_576_legacy", "qsa_dec_front_contig_l1_576_legacy",
    "qsa_dec_front_contig_l4_probe_576", "qsa_dec_front_contig_l4_probe_640",
    "qsa_dec_front_contig_l4_probe_768",
    # Baseline scores-only + C=262k X-Ray ablations & opt candidates
    "qsa_dec_front_contig_l4_scores_k16", "qsa_dec_front_contig_l1_scores_k16",
    "qsa_dec_front_contig_l4_xray_dma_act_k16", "qsa_dec_front_contig_l4_xray_dma_sync_k16",
    "qsa_dec_front_contig_l4_xray_dma_dual_k16", "qsa_dec_front_contig_l4_xray_dma_sync_k32",
    "qsa_dec_front_contig_l4_xray_dma_sync_k8", "qsa_dec_front_contig_l4_xray_dma_sync_k4",
    "qsa_dec_front_contig_l4_xray_cast_act", "qsa_dec_front_contig_l4_xray_cast_vec",
    "qsa_dec_front_contig_l4_xray_cast_t",
    "qsa_dec_front_contig_l4_xray_nodma", "qsa_dec_front_contig_l1_xray_nodma",
    "qsa_dec_front_contig_l4_scores_sync_k16", "qsa_dec_front_contig_l1_scores_sync_k16",
    "qsa_dec_front_contig_l4_scores_dual_k16", "qsa_dec_front_contig_l1_scores_dual_k16",
    "qsa_dec_front_contig_l4_scores_k32_sync", "qsa_dec_front_contig_l1_scores_k32_sync",
    "qsa_dec_front_contig_l4_scores_k8_r4", "qsa_dec_front_contig_l1_scores_k8_r4",
    "qsa_dec_front_contig_l4_scores_split_evict", "qsa_dec_front_contig_l1_scores_split_evict",
    "qsa_dec_front_contig_l4_scores_batch4_opt", "qsa_dec_front_contig_l1_scores_batch4_opt",
    "qsa_dec_front_contig_l4_scores_alt_cast_k32", "qsa_dec_front_contig_l1_scores_alt_cast_k32",
    # TensorE FP8 identity-transpose (`te_id`) + direct FP8 `nc_transpose` + clean alt-cast A/B
    "qsa_dec_front_contig_l4_xray_te_id_only",
    "qsa_dec_front_contig_l4_scores_te_id_ev50", "qsa_dec_front_contig_l1_scores_te_id_ev50",
    "qsa_dec_front_contig_l4_scores_te_id_ev65", "qsa_dec_front_contig_l1_scores_te_id_ev65",
    "qsa_dec_front_contig_l4_scores_te_id_ev3way", "qsa_dec_front_contig_l1_scores_te_id_ev3way",
    "qsa_dec_front_contig_l4_scores_te_nt_fp8", "qsa_dec_front_contig_l1_scores_te_nt_fp8",
    "qsa_dec_front_contig_l4_scores_alt_cast_clean", "qsa_dec_front_contig_l1_scores_alt_cast_clean",
    "qsa_dec_front_contig_l4_scores_te_id_k8", "qsa_dec_front_contig_l1_scores_te_id_k8",
    # High-act eviction sweep (`ev75`/`ev875`/`ev100`), `no_epi` ablation, `actcopy`, fused/actrelu/noreduce epi
    "qsa_dec_front_contig_l4_xray_te_id_noepi",
    "qsa_dec_front_contig_l4_scores_te_id_ev75", "qsa_dec_front_contig_l1_scores_te_id_ev75",
    "qsa_dec_front_contig_l4_scores_te_id_ev875", "qsa_dec_front_contig_l1_scores_te_id_ev875",
    "qsa_dec_front_contig_l4_scores_te_id_ev100", "qsa_dec_front_contig_l1_scores_te_id_ev100",
    "qsa_dec_front_contig_l4_scores_te_id_ev100_k16",
    "qsa_dec_front_contig_l4_scores_te_id_ev100_actcopy", "qsa_dec_front_contig_l1_scores_te_id_ev100_actcopy",
    "qsa_dec_front_contig_l4_scores_te_id_ev875_epi",
    "qsa_dec_front_contig_l4_scores_te_id_ev875_noreduce",
    "qsa_dec_front_contig_l4_scores_te_id_ev75_actrelu",
    "qsa_dec_front_contig_l4_scores_te_id_ev875_actrelu",
    # Final `te_id` + `fuse_epi` micro-polish scores-only entries
    "qsa_dec_front_contig_l4_scores_te_id_ev75_epi",
    "qsa_dec_front_contig_l4_scores_te_id_ev8125_epi",
    "qsa_dec_front_contig_l4_scores_te_id_ev875_epi2",
    "qsa_dec_front_contig_l4_scores_te_id_ev75_epi_nring2",
    "qsa_dec_front_contig_l4_scores_te_id_ev8125_epi_kt6",
    "qsa_dec_front_contig_l1_scores_te_id_ev50_epi",
    "qsa_dec_front_contig_l1_scores_te_id_ev5625_epi",
    "qsa_dec_front_contig_l1_scores_te_id_ev625_epi",
    "qsa_dec_front_contig_l1_scores_te_id_ev6875_epi",
    "qsa_dec_front_contig_l1_scores_te_id_ev75_epi",
    # Production full K_F entries using zero-cast TensorE `te_id` (auto-registered with _c1/_q1/_q2 B03 clones)
    "qsa_dec_front_contig_te_l5_768", "qsa_dec_front_contig_te_l4_768",
    "qsa_dec_front_contig_te_l3_768", "qsa_dec_front_contig_te_l1_768",
    "qsa_dec_front_contig_te_l5_768_dbg", "qsa_dec_front_contig_te_l4_768_dbg",
    "qsa_dec_front_contig_te_l3_768_dbg", "qsa_dec_front_contig_te_l1_768_dbg",
    "qsa_dec_front_contig_te_l5_640", "qsa_dec_front_contig_te_l4_640",
    "qsa_dec_front_contig_te_l3_640", "qsa_dec_front_contig_te_l1_640",
    "qsa_dec_front_contig_te_l5_640_dbg", "qsa_dec_front_contig_te_l4_640_dbg",
    "qsa_dec_front_contig_te_l3_640_dbg", "qsa_dec_front_contig_te_l1_640_dbg",
    "qsa_dec_front_contig_te_l5_576", "qsa_dec_front_contig_te_l4_576",
    "qsa_dec_front_contig_te_l3_576", "qsa_dec_front_contig_te_l1_576",
    "qsa_dec_front_contig_te_l5_576_dbg", "qsa_dec_front_contig_te_l4_576_dbg",
    "qsa_dec_front_contig_te_l3_576_dbg", "qsa_dec_front_contig_te_l1_576_dbg",
    # Fused KF_L4 fusion-cliff diagnostic entries (skipped from _c1/_q1/_q2 clones)
    "qsa_dec_front_contig_te_l4_fix_k8_r4_act",
    "qsa_dec_front_contig_te_l4_fix_k16_r2_act",
    "qsa_dec_front_contig_te_l4_fix_k8_r2_act",
    "qsa_dec_front_contig_te_l4_fix_ev625_k8_r2_act",
    "qsa_dec_front_contig_te_l4_fix_k8_r2_act_epi2",
    # Final `ev100` + `kt_bufs=2` fused K_F diagnostic entries (skipped from _c1/_q1/_q2 clones)
    "qsa_dec_front_contig_te_l4_fix_ev100_k8_r2_act_kt3",
    "qsa_dec_front_contig_te_l4_fix_ev100_k8_r2_act_kt2",
    "qsa_dec_front_contig_te_l4_fix_ev875_k8_r2_act_kt2",
    "qsa_dec_front_contig_te_l4_fix_ev100_k16_r2_sync_kt2",
    "qsa_dec_front_contig_te_l4_fix_ev875_k16_r2_sync_kt2",
    "qsa_dec_front_contig_te_l1_fix_r2_act_kt2",
)
ENTRIES = (
    "qsa_dec_front_l5", "qsa_dec_front_l4", "qsa_dec_front_l3", "qsa_dec_front_l1",
    "qsa_dec_front_l5_dbg", "qsa_dec_front_l4_dbg", "qsa_dec_front_l3_dbg", "qsa_dec_front_l1_dbg",
    "qsa_dec_front_l5_v4_nosb_768", "qsa_dec_front_l4_v4_nosb_768",
    "qsa_dec_front_l3_v4_nosb_768", "qsa_dec_front_l1_v4_nosb_768",
    "qsa_dec_front_l5_v4_nosb_768_dbg", "qsa_dec_front_l4_v4_nosb_768_dbg",
    "qsa_dec_front_l3_v4_nosb_768_dbg", "qsa_dec_front_l1_v4_nosb_768_dbg",
    "qsa_dec_front_l5_v4_nosb_640", "qsa_dec_front_l4_v4_nosb_640",
    "qsa_dec_front_l3_v4_nosb_640", "qsa_dec_front_l1_v4_nosb_640",
    "qsa_dec_front_l5_v4_nosb_640_dbg", "qsa_dec_front_l4_v4_nosb_640_dbg",
    "qsa_dec_front_l3_v4_nosb_640_dbg", "qsa_dec_front_l1_v4_nosb_640_dbg",
    "qsa_dec_front_l5_v4_sad_640", "qsa_dec_front_l4_v4_sad_640",
    "qsa_dec_front_l3_v4_sad_640", "qsa_dec_front_l1_v4_sad_640",
    "qsa_dec_front_l5_v4_sad_640_dbg", "qsa_dec_front_l4_v4_sad_640_dbg",
    "qsa_dec_front_l3_v4_sad_640_dbg", "qsa_dec_front_l1_v4_sad_640_dbg",
    "qsa_dec_front_l5_v4_nosb_576", "qsa_dec_front_l4_v4_nosb_576",
    "qsa_dec_front_l3_v4_nosb_576", "qsa_dec_front_l1_v4_nosb_576",
    "qsa_dec_front_l5_v4_nosb_576_dbg", "qsa_dec_front_l4_v4_nosb_576_dbg",
    "qsa_dec_front_l3_v4_nosb_576_dbg", "qsa_dec_front_l1_v4_nosb_576_dbg",
    "qsa_dec_front_l3_scores", "qsa_dec_front_sel",
    "qsa_dec_front_sel_v4_nosb_768", "qsa_dec_front_sel_v4_nosb_576_legacy",
    "qsa_dec_count_emit", "qsa_dec_count_emit_compact",
    "qsa_dec_count_emit_v4_fori", "qsa_dec_count_emit_v4_flat",
)
KS_V4_MAX_ROWS = 128  # V4 single-pass Radix-4 (R<=64) + single-pass Radix-3 (64<R<=128) covers all single-launch rows
# K_F's `_select_v4` mode: nosb_768 (256-tie headroom, per-tile fallback, dbl_p1, R3 for Rp > 32), paged and contiguous
KF_V4_MODE = "nosb_768"
# plan 106 (impl qsa_front_split "rank"; "off": main's front): the two TP ranks holding a kv_shard (one per KV head)
# otherwise run the same K_F (replicated indexer queries, the shard's compressed keys stored on both KV heads); split,
# each runs K_F on its KV head's interleaved half of the rows and ONE all-gather over the TP group gives K_S the same
# inputs. Bit for bit the unsplit K_F only where the halves keep `_select_v4`'s per-tile fallback pairs (stage 0,
# j684): the L 4 verify fronts of B16 (64 rows) and B24 (96). B12 (48: 12-row half programs fall back over the whole
# launch) and every MTP pass (L 1) keep the unsplit front.
FRONT_SPLITS = ("off", "rank")
RANKSPLIT_ROWS = {4: (64, 96)}
SELECT_TILE_ROWS = 8  # qsa_decode_select_nki.RT: rows of one `_select_v4` fallback tile per program
SPLIT_HEADS = 2       # KV heads per TP group (tp 4 = 2 KV heads x kv_shards 2)


def ranksplit_active(ecfg) -> bool:
    """Plan 106 applies to this engine: impl qsa_front_split "rank" and its decode fronts are the fused front on the
    contiguous comp_slot (qsa_decode_scores "fused_pd_v4", kv_shards 2). Raises when the split is asked of such an
    engine whose TP group is not two KV heads x two shards (the split's all-gather layout)."""
    imp = getattr(ecfg, "impls", {})
    if imp.get("qsa_front_split", "off") != "rank":
        return False
    if not (getattr(ecfg, "kv_shards", 1) == 2 and imp.get("qsa_decode_scores") == "fused_pd_v4"
            and comp_slot_enabled(ecfg)):
        return False
    if ecfg.tp != SPLIT_HEADS * ecfg.kv_shards:
        raise ValueError(f"qsa_front_split 'rank': the K_F rank split needs {SPLIT_HEADS} KV heads x kv_shards 2 per "
                         f"TP group, got tp {ecfg.tp}, kv_shards {ecfg.kv_shards}")
    return True


def ranksplit_ok(R: int, L: int) -> bool:
    """True when the K_F rank split of an R-row front at L rows per sequence is bit for bit today's K_F: R in
    RANKSPLIT_ROWS[L] (stage 0's device parity, j684) with the structure that parity rests on: one launch, whole
    sequences per program quarter (q = R / (2 PROGRAMS) rows, a multiple of L) and q a multiple of the select tile with
    >= 2 tiles (the half launch keeps `_select_v4`'s per-tile fallback, its program p tile t = today's program p tile
    h q / 8 + t: the same tile pairs)."""
    if R not in RANKSPLIT_ROWS.get(L, ()):
        return False
    q = R // (SPLIT_HEADS * PROGRAMS)
    return (R <= MAX_LAUNCH_ROWS and R % (SPLIT_HEADS * PROGRAMS) == 0 and q % L == 0
            and q % SELECT_TILE_ROWS == 0 and q // SELECT_TILE_ROWS >= 2)


def ranksplit_rows(decode_buckets, L: int) -> tuple:
    """The split row counts of an engine's verify fronts (decode buckets x L)."""
    return tuple(sorted({int(b) * L for b in decode_buckets if ranksplit_ok(int(b) * L, L)}))


def comp_slot_enabled(ecfg) -> bool:
    """True when the engine allocates decode-only `comp_slot` pools and dispatches F3 contiguous K_F: decode engines
    with kv_shards 2 and qsa_decode_scores "fused_pd_v4" (0 extra HBM on prefill engines and origin/main's front)."""
    if ecfg is None:
        return False
    kv_shards = getattr(ecfg, "kv_shards", 1)
    ctx_b = getattr(ecfg, "context_buckets", ())
    dec_b = getattr(ecfg, "decode_buckets", ())
    if kv_shards != 2 or not ctx_b or not dec_b:
        return False
    if max(ctx_b) % (Q.BLOCK_SIZE * kv_shards) != 0:
        return False
    return getattr(ecfg, "impls", {}).get("qsa_decode_scores") == "fused_pd_v4"


def comp_slot_count(ecfg) -> int:
    """Number of decode `comp_slot` rows per QSA layer (slot 0 = pad/dummy; slots 1..S_COMP-1 = active/staged).
    At B16 (`max_b = 16`): `S_COMP = 20` -> 20 * 4096 * 8 * 128 * 1 B * 13 L = 1.0905 GB (strictly <= 1.1 GB)."""
    max_b = max(ecfg.decode_buckets)
    return max_b + 4 if max_b <= 16 else max_b + 2


def select_kf_kernel_name(L: int, *, dbg: bool = False) -> str:
    """The paged K_F NKI entry for sequence width `L` (`_select_v4` KF_V4_MODE)."""
    base = f"qsa_dec_front_l{L}_v4_{KF_V4_MODE}"
    return f"{base}_dbg" if dbg else base


def select_kf_contig_kernel_name(L: int, *, dbg: bool = False, comp_dtype=None) -> str:
    """The contiguous `comp_slot` K_F NKI entry for sequence width `L` (`_select_v4` KF_V4_MODE): the zero-cast
    TensorE identity-transpose (`te_id`) entry for an FP8 (or unspecified) comp_slot, the ScalarE-cast
    `qsa_dec_front_contig_l{L}` for a BF16 one."""
    if comp_dtype is not None and comp_dtype == torch.bfloat16:
        base = f"qsa_dec_front_contig_l{L}"
    else:
        base = f"qsa_dec_front_contig_te_l{L}_768"
    return f"{base}_dbg" if dbg else base


def select_ks_kernel_name(rc: int, *, compact: bool = True) -> str:
    """The K_S NKI entry for chunk row count `rc`: compacted K_S (own-shard groups front-packed into `[0..n_valid)`,
    so `qsa_decode_attn` skips empty tiles), V4_fori up to KS_V4_MAX_ROWS rows, else V3; `compact=False` the plain
    count-emit."""
    if not compact:
        return "qsa_dec_count_emit"
    return "qsa_dec_count_emit_v4_fori" if rc <= KS_V4_MAX_ROWS else "qsa_dec_count_emit_compact"


def source_hash() -> str:
    """SHA-256 (first 10 hex) of the kernel module and the kernel modules it imports: the entries' qualname suffix,
    so a kernel compiled from other source never shares a NEFF cache entry with this one."""
    ops = Path(__file__).resolve().parent
    h = hashlib.sha256()
    for f in KERNEL_FILES:
        h.update((ops / f).read_bytes())
    return h.hexdigest()[:10]


def _make_kernels():
    """{entry: wrap_nki(nki.jit(entry))} with qualnames `<entry>_<source hash>`; {} on a CPU-only host.
    Also registers `<entry>_c1` (distinct B03 __qualname__) for the R > 128 multi-chunk fallback."""
    try:
        import nki
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

        from . import qsa_decode_front_pd_nki as KF
        from . import qsa_front_scores_contig_nki as KFC
    except ImportError:  # CPU-only host without nki / libtorch_neuronx_lite
        return {}
    tag = source_hash()
    out = {}
    for name in ENTRIES:
        fn = getattr(KF, name)
        fn.__qualname__ = f"{name}_{tag}"
        out[name] = wrap_nki(nki.jit(fn))
        if name.startswith("qsa_dec_front_l") and not name.endswith("_scores"):
            for sfx in ("c1", "q1", "q2"):
                def _make_kf(f=fn, nm=name, s=sfx):
                    def _c(q_idx, comp, lbt, gid, pos):
                        return f(q_idx, comp, lbt, gid, pos)
                    _c.__name__ = _c.__qualname__ = f"{nm}_{s}_{tag}"
                    return _c
                out[f"{name}_{sfx}"] = wrap_nki(nki.jit(_make_kf()))
        elif name in ("qsa_dec_count_emit", "qsa_dec_count_emit_compact",
                      "qsa_dec_count_emit_v4_fori", "qsa_dec_count_emit_v4_flat"):
            for sfx in ("c1", "q1", "q2"):
                def _make_ks(f=fn, nm=name, s=sfx):
                    def _c(cand, cand_all, pos, gid):
                        return f(cand, cand_all, pos, gid)
                    _c.__name__ = _c.__qualname__ = f"{nm}_{s}_{tag}"
                    return _c
                out[f"{name}_{sfx}"] = wrap_nki(nki.jit(_make_ks()))
    for name in CONTIG_ENTRIES:
        fn = getattr(KFC, name)
        fn.__qualname__ = f"{name}_{tag}"
        out[name] = wrap_nki(nki.jit(fn))
        if ("_probe_" not in name and "_legacy" not in name
                and "_scores_" not in name and "_xray_" not in name and "_fix_" not in name):
            for sfx in ("c1", "q1", "q2"):
                def _make_kfc(f=fn, nm=name, s=sfx):
                    def _c(q_idx, comp_slot, seq_slots, gid, pos):
                        return f(q_idx, comp_slot, seq_slots, gid, pos)
                    _c.__name__ = _c.__qualname__ = f"{nm}_{s}_{tag}"
                    return _c
                out[f"{name}_{sfx}"] = wrap_nki(nki.jit(_make_kfc()))
    return out


_KERNELS = _make_kernels()  # built at import time: defining an nki.jit kernel while dynamo traces fails


def kernel(name):
    k = _KERNELS.get(name)
    if k is None:
        raise RuntimeError(f"the PD decode front kernel {name!r} needs nki / libtorch_neuronx_lite (CPU-only host?)")
    return k


def configure_rows(decode_buckets, L: int) -> None:
    """The engine's front rows (Engine init, with qsa_sharded.configure): verify / MTP pass-1 rows b L (L = mtp_k + 1)
    and MTP pass-2..k rows b per decode bucket b, so `rows_per_seq` picks L on a row count only its verify makes.
    L None: back to the static tables."""
    global _ENGINE_ROWS
    if L is None:
        _ENGINE_ROWS = None
        return
    b = tuple(sorted(set(int(x) for x in decode_buckets)))
    _ENGINE_ROWS = (int(L), tuple(x * int(L) for x in b), b) if L in (3, 4, 5) else (1, (), b)


def rows_per_seq(R: int) -> int:
    """L of a decode front with R rows (trace time): 1 for an L = 1 row count (ROWS_L1, or the engine's pass-2..k /
    L = 1 verify rows), or L_cfg in (3, 4, 5) for a verify row count, else a loud error. A count in both takes L = 1:
    exact on any sequence-major layout too (each row reads its own block table; premise P1)."""
    if _ENGINE_ROWS is not None:
        L_cfg, ver, p2 = _ENGINE_ROWS
        if R in p2 and R in ROWS_L1:
            return 1
        if L_cfg in ROWS_BY_L and R in ver and R in ROWS_BY_L[L_cfg]:
            return L_cfg
    if R in ROWS_L1:
        return 1
    for L in (3, 4, 5):
        if R in ROWS_BY_L[L]:
            return L
    raise ValueError(f"qsa decode front fused_pd: {R} rows are in none of the verify / MTP pass-1 rows "
                     f"(L3: {ROWS_L3}, L4: {ROWS_L4}, L5: {ROWS_L5}) or pass-2..k rows {ROWS_L1}")


def front_chunks(R: int, L: int) -> list[tuple[int, int]]:
    """Sequence-aligned (start, rows) chunks covering R rows, each <= MAX_LAUNCH_ROWS (128) and divisible by
    PROGRAMS * L so both LNC2 programs own equal whole sequences (and K_S splits into equal chunks <= 16 rows)."""
    if R <= MAX_LAUNCH_ROWS:
        return [(0, R)]
    step = PROGRAMS * L
    assert R % step == 0, f"qsa decode front fused_pd: {R} rows not divisible by {PROGRAMS} * L ({step})"
    # Pick the fewest equal chunks of size <= MAX_LAUNCH_ROWS that are multiples of step (and K_S-friendly)
    for nch in range(2, R // step + 1):
        if R % nch == 0:
            rc = R // nch
            if rc <= MAX_LAUNCH_ROWS and rc % step == 0:
                rp = rc // PROGRAMS
                if any(rp % d == 0 for d in range(-(-rp // 16), rp + 1)):
                    return [(i * rc, rc) for i in range(nch)]
    # Fallback: greedy chunks of largest valid multiple of step <= MAX_LAUNCH_ROWS
    mc = (MAX_LAUNCH_ROWS // step) * step
    return [(r0, min(mc, R - r0)) for r0 in range(0, R, mc)]


def fused_ok(R: int, NLB: int) -> bool:
    """The kernels' envelope: kv_shards 2, a known row count, NLB a multiple of 128 with NL / 16 a power of 2."""
    NL = NLB * SH.GPB
    known = any(R in rs for rs in ROWS_BY_L.values())
    return (SH.KV_SHARDS == 2 and known and NLB % 128 == 0
            and (NL // 16) & (NL // 16 - 1) == 0)


def kf_args(q_idx, comp, lbt, positions, gid_tab):
    """K_F's arguments: (q_idx [R, 4, 128] bf16, the comp pool as is, lbt [R, NLB] int32 (as the engine holds it;
    clamped in the kernel), the rank's whole gid table (the kernel reads its first 8 NLB entries), pos [R] int32)."""
    R = q_idx.shape[0]
    return (q_idx.contiguous(), comp, lbt.to(torch.int32), gid_tab, positions.reshape(R).to(torch.int32))


def _seq_slots_for_L(comp_slots: torch.Tensor, R: int, L: int) -> torch.Tensor:
    """Expand sequence-level `comp_slots [B]` to `[R // L]` int32 for `qsa_dec_front_contig_l{L}`.
    Handles bucket overlap where `rows_per_seq(R)` selects `L = 1` on a verify batch with `B < R`."""
    B_cs = comp_slots.numel()
    assert R % B_cs == 0 and R % L == 0, f"_seq_slots_for_L: R={R}, L={L}, comp_slots={tuple(comp_slots.shape)}"
    rep = R // B_cs
    assert rep % L == 0, f"_seq_slots_for_L: comp_slots length {B_cs} incompatible with R={R}, L={L}"
    factor = rep // L
    cs = comp_slots.reshape(B_cs).to(torch.int32)
    if factor == 1:
        return cs.contiguous()
    return cs.reshape(B_cs, 1).expand(B_cs, factor).reshape(R // L).contiguous()


def kf_contig_args(q_idx, comp_slot, seq_slots, positions, gid_tab, NLB: int):
    """Contiguous `comp_slot` K_F's arguments: `(q_idx [R, 4, 128] bf16, comp_slot [S_COMP, MAX_NLB, 8, 128],
    seq_slots [R // L] int32, gid_tab[:NL] fp32, pos [R] int32)`. Slicing `gid_tab[:NL]` is mandatory because
    `_scores_contig` infers the context bucket width `NL` from `gid.shape[0]`."""
    R = q_idx.shape[0]
    NL = NLB * SH.GPB
    return (q_idx.contiguous(), comp_slot, seq_slots.to(torch.int32).contiguous(),
            gid_tab[:NL].contiguous(), positions.reshape(R).to(torch.int32))


def split_half_rows(n: int, h: int) -> list[int]:
    """CPU: the items (of n rows, or n sequences) in KV head h's interleaved half, in the half launch's order: per
    LNC2 program p of today's launch the h-th of its two quarters, p (n / PROGRAMS) + h q + j (q = n / (2 PROGRAMS)).
    The half launch's program p takes half items [p q, (p + 1) q): today's program p's quarter h."""
    q = n // (SPLIT_HEADS * PROGRAMS)
    return [p * (n // PROGRAMS) + h * q + j for p in range(PROGRAMS) for j in range(q)]


def _half_index(n: int, h: torch.Tensor, device) -> torch.Tensor:
    """`split_half_rows(n, h)` as a [n / 2] int64 tensor on `device` for h [1] int64 (a runtime tensor: every rank
    runs the same graph)."""
    q = n // (SPLIT_HEADS * PROGRAMS)
    p = torch.arange(PROGRAMS, dtype=torch.int64, device=device).view(PROGRAMS, 1) * (n // PROGRAMS)
    j = torch.arange(q, dtype=torch.int64, device=device).view(1, q)
    return (p + j).reshape(n // SPLIT_HEADS) + h.reshape(1) * q


def split_reassemble(gathered: torch.Tensor, R: int) -> torch.Tensor:
    """The TP all-gather of the halves' candidates, [tp * 2, R / 2, K] in TP-rank order r = h kv_shards + s (rank r:
    shard s's (values, gids) on KV head h's half), as today's "kv" all-gather: [kv_shards * 2, R, K] (plane 2 s + c,
    the front's rows in order; half row p q + j of head h is row p (R / PROGRAMS) + h q + j). A permutation: a copy,
    bit for bit."""
    K = gathered.shape[-1]
    q = R // (SPLIT_HEADS * PROGRAMS)
    g = gathered.reshape(SPLIT_HEADS, SH.KV_SHARDS, 2, PROGRAMS, q, K)  # (h, s, c, p, j, K)
    return g.permute(1, 2, 3, 0, 4, 5).reshape(SH.KV_SHARDS * 2, R, K)  # (s, c, p, h, j, K): one copy


def split_own(cand_all: torch.Tensor, kv_shard: torch.Tensor) -> torch.Tensor:
    """The rank's own shard's candidates [2, R, K] of the gathered [kv_shards * 2, R, K] (one index_select)."""
    P, R, K = cand_all.shape
    return cand_all.reshape(P // 2, 2, R, K).index_select(0, kv_shard.reshape(1).to(torch.int64)).reshape(2, R, K)


def _front_split(q_idx, comp_slot, seq_slots, positions, gid_tab, NLB: int, k_kf, k_ks, tp_rank, kv_shard, ag_tp):
    """Plan 106's front at R rows (`ranksplit_ok`): K_F (the served entry) on KV head h's interleaved half of the rows
    (h = tp_rank // kv_shards: the half's q_idx / positions rows and its sequences' comp slots) -> ONE all-gather over
    the TP group -> today's "kv" all-gather layout (`split_reassemble`) and the rank's own candidates (`split_own`)
    -> today's K_S on them. Returns (groups [R, 1, 513], vmask [R, 1, 2052], cand [2, R, K], cand_all [4, R, K])."""
    R = q_idx.shape[0]
    dev = q_idx.device
    h = tp_rank.reshape(1).to(torch.int64) // SH.KV_SHARDS
    rows = _half_index(R, h, dev)
    srows = _half_index(seq_slots.shape[0], h, dev)
    pos = positions.reshape(R)
    args = kf_contig_args(q_idx.index_select(0, rows), comp_slot, seq_slots.index_select(0, srows),
                          pos.index_select(0, rows), gid_tab, NLB)
    cand_all = split_reassemble(ag_tp(k_kf(*args)), R)
    cand = split_own(cand_all, kv_shard)
    groups, vmask = k_ks(cand, cand_all, pos.to(torch.int32), gid_tab)
    return groups.view(R, 1, SH.K_SEL + 1), vmask.view(R, 1, (SH.K_SEL + 1) * Q.RATIO), cand, cand_all


def front_select(q_idx, comp, lbt, positions, gid_tab, ag, L=None, dbg=False, compact: bool = True,
                 comp_slot=None, comp_slots=None, inst: int = 0, split=None, cands: bool = False):
    """K_F -> all-gather -> K_S: (groups [R, 1, 513] int32, valid [R, 1, 2052] bf16) (+ cand, masked with dbg).
    For R <= 128 (B16 K=2/3/4 -> 48/64/80, B24 K=2/3 -> 72/96, B32 K=2/3 -> 96/128): ONE K_F launch, ONE ag, ONE K_S
    launch. For R > 128 (e.g. B32 K=4 -> 160): sequence-aligned chunks around a single `ag(cand)` collective.
    When `comp_slot` and `comp_slots` are provided (F3, `comp_slot_enabled`), dispatches the contiguous K_F
    (`select_kf_contig_kernel_name`: coalesced static-HWDGE reads) instead of the paged SWDGE K_F.
    `compact` (default) launches compacted K_S (`select_ks_kernel_name`): valid own-shard groups front-packed into
    `[0..n_valid)` for dynamic tile skipping in `qsa_decode_attn`.
    `inst` (0..2) selects a B03-distinct `__qualname__` instance for coarse regions (`block8` / `block12`).
    split (plan 106, impl qsa_front_split "rank"): (tp_rank [1], kv_shard [1], TP all-gather) runs the contiguous
    single-launch front as `_front_split` at the row counts `ranksplit_ok` allows (else the unsplit front; `ag`
    unused when split).
    cands (self-test hook, single launch): also return (cand, cand_all), the K_S inputs."""
    R = q_idx.shape[0]
    L = L or rows_per_seq(R)
    chunks = front_chunks(R, L)
    use_compact = bool(compact)
    use_contig = comp_slot is not None and comp_slots is not None
    if use_contig:
        kf_name = select_kf_contig_kernel_name(L, dbg=dbg, comp_dtype=comp_slot.dtype)
        seq_slots = _seq_slots_for_L(comp_slots, R, L)
        NLB = lbt.shape[-1]
    else:
        kf_name = select_kf_kernel_name(L, dbg=dbg)
        seq_slots = None
        NLB = 0
    kf_key = f"{kf_name}_q{inst}" if (inst > 0 and f"{kf_name}_q{inst}" in _KERNELS) else kf_name
    k_kf = kernel(kf_key)[PROGRAMS]
    if len(chunks) == 1:
        ks_name = select_ks_kernel_name(R, compact=use_compact)
        ks_key = f"{ks_name}_q{inst}" if (inst > 0 and f"{ks_name}_q{inst}" in _KERNELS) else ks_name
        k_ks = kernel(ks_key)[PROGRAMS]
        if split is not None and use_contig and not dbg and ranksplit_ok(R, L):
            tp_rank, kv_shard, ag_tp = split
            out = _front_split(q_idx, comp_slot, seq_slots, positions, gid_tab, NLB, k_kf, k_ks, tp_rank, kv_shard,
                               ag_tp)
            return out if cands else out[:2]
        if use_contig:
            args = kf_contig_args(q_idx, comp_slot, seq_slots, positions, gid_tab, NLB)
        else:
            args = kf_args(q_idx, comp, lbt, positions, gid_tab)
        if dbg:
            cand, masked = k_kf(*args)
        else:
            cand = k_kf(*args)
        cand_all = ag(cand)
        groups, vmask = k_ks(cand, cand_all, args[4], gid_tab)
        out = groups.view(R, 1, SH.K_SEL + 1), vmask.view(R, 1, (SH.K_SEL + 1) * Q.RATIO)
        if cands:
            out = out + (cand, cand_all)
        return (out + (masked,) if cands else out + (cand, masked)) if dbg else out
    cand_chunks, maskeds, pos_cs = [], [], []
    for ci, (r0, rc) in enumerate(chunks):
        kf_c = kernel(f"{kf_name}_c1")[PROGRAMS] if (ci > 0 and f"{kf_name}_c1" in _KERNELS) else k_kf
        if use_contig:
            args = kf_contig_args(q_idx[r0:r0 + rc], comp_slot, seq_slots[r0 // L:(r0 + rc) // L],
                                  positions[r0:r0 + rc], gid_tab, NLB)
        else:
            args = kf_args(q_idx[r0:r0 + rc], comp, lbt[r0:r0 + rc], positions[r0:r0 + rc], gid_tab)
        pos_cs.append(args[4])
        if dbg:
            c, m = kf_c(*args)
            cand_chunks.append(c)
            maskeds.append(m)
        else:
            cand_chunks.append(kf_c(*args))
    cand = torch.cat(cand_chunks, dim=1).contiguous()
    cand_all = ag(cand)
    gs, vs = [], []
    for ci, ((r0, rc), pos_c) in enumerate(zip(chunks, pos_cs)):
        ks_nm = select_ks_kernel_name(rc, compact=use_compact)
        ks_c = kernel(f"{ks_nm}_c1")[PROGRAMS] if (ci > 0 and f"{ks_nm}_c1" in _KERNELS) else kernel(ks_nm)[PROGRAMS]
        g_c, v_c = ks_c(cand[:, r0:r0 + rc, :].contiguous(), cand_all[:, r0:r0 + rc, :].contiguous(), pos_c, gid_tab)
        gs.append(g_c)
        vs.append(v_c)
    groups = torch.cat(gs, dim=0)
    vmask = torch.cat(vs, dim=0)
    out = groups.view(R, 1, SH.K_SEL + 1), vmask.view(R, 1, (SH.K_SEL + 1) * Q.RATIO)
    if cands:
        out = out + (cand, cand_all)
    if dbg:
        m_all = torch.cat(maskeds, dim=0)
        return out + (m_all,) if cands else out + (cand, m_all)
    return out


def decode_front_pd(x, w, cache, rope_tab, positions, block_tables, kv_shard, *, ag, gid_tab, comp_slots=None,
                    inst: int = 0, split=None, write_impl: str = "torch"):
    """`qsa_sharded.decode_front` (select "radix", scores "nki") with the fused selection: same arguments and
    outputs (valid as bf16 0 / 1). Dense buckets keep the placeholders. split (plan 106): (tp_rank [1], the TP
    all-gather) for `front_select`'s K_F rank split (with this rank's kv_shard). write_impl: impl qsa_decode_write
    (`qsa_sharded._project_write`)."""
    B = x.shape[0]
    pos = positions.view(B, 1)
    g_first = ((positions.long() + 1) // Q.RATIO - 1).clamp_min(0)
    q, gate, q_idx = SH._project_write(x, w, cache, rope_tab, positions, pos, block_tables, kv_shard, None, g_first,
                                       1, positions.long() + 1, write_impl=write_impl, comp_slots=comp_slots,
                                       inst=inst)
    if SH.dense(block_tables.shape[-1] * SH.TOK_PER_SB):
        return (q, gate) + SH._dummy_selection(B, 1, x.device)
    if not fused_ok(B, block_tables.shape[-1]):
        raise ValueError(f"decode_front_pd: {B} rows x {block_tables.shape[-1]} local blocks at kv_shards "
                         f"{SH.KV_SHARDS} is outside the fused front's envelope")
    groups, valid = front_select(q_idx, cache["comp"], block_tables, positions, gid_tab, ag,
                                 comp_slot=cache.get("comp_slot"), comp_slots=comp_slots, inst=inst,
                                 split=None if split is None else (split[0], kv_shard, split[1]))
    return q, gate, groups, valid


# ------------------------------------------------------------------------------------------ today's chain (control)
def today_select(q_idx, comp, lbt, positions, gid_tab, ag):
    """Today's PD_DECODE_8C selection (`decode_front` select "radix", scores "nki"): (groups, valid bool, masked
    [R, 1, NL], lv, li [R, 1, 512])."""
    R = q_idx.shape[0]
    NL = lbt.shape[-1] * SH.GPB
    masked = SH.decode_masked_nki(q_idx, comp, lbt, positions, gid_tab[:NL], attn_impl="nki_fast")
    groups, valid = SH.select_masked4(masked, positions.view(R, 1), _shard_of(gid_tab), SH._topk_radix_vi32, ag,
                                      SH.count_threshold_nki)
    return groups, valid, masked


def _shard_of(gid_tab):
    """[1] int64 shard index from the gid table (gid[0] = 8 s): `select_masked4`'s shard input, traceable."""
    return (gid_tab[:1] / SH.GPB).to(torch.int64)


def lgid_of(li, shard: int):
    """CPU: `select_masked4`'s gid of local id li (int32 math) as fp32."""
    li = li.to(torch.int32)
    return (li + (SH.KV_SHARDS - 1) * torch.bitwise_and(li, -SH.GPB) + shard * SH.GPB).to(torch.float32)


def local_of(lgid):
    """CPU: the local id of a gid (K_S's ((gid >> log2 8S) << 3) | (gid & 7))."""
    g = lgid.to(torch.int32)
    sh = (SH.GPB * SH.KV_SHARDS).bit_length() - 1
    return torch.bitwise_or(torch.bitwise_left_shift(torch.bitwise_right_shift(g, sh), 3), torch.bitwise_and(g, 7))


# ------------------------------------------------------------------------------------------ self-test inputs
def seq_inputs(R: int, L: int, C: int, nblk: int, seed: int, cls=None):
    """Self-test / bench rows (CPU): q_idx [R, 4, 128] bf16, lbt [R, NLB] int32 and positions [R] int64 in the
    engine's sequence-major form (rows L b + j share sequence b's table, positions p_b + j). Sequence b takes class
    cls[b % len(cls)]:
      gauss   distinct random blocks, position near the bucket's end (tie-free scores)
      ties    repeated blocks (exact score ties at every value)
      zero    every block the all-zero comp block 5 (all-relu-zero scores: the tie-term order alone)
      few     position 100 (fewer than 512 visible groups: on = False)
      pos0    positions 0, 1, 2 (one group at most)
      last    blocks up to the pool's last (group rows past 2^16 when the pool has > 8,192 blocks)
      pad     the engine's padding rows: every block SINK (1), position 0 on every row
    Blocks 2.. are the sequences' own (block 0 NULL, 1 SINK, 5 the zero block)."""
    cls = cls or ("gauss", "ties", "zero", "few", "pos0", "last", "pad", "gauss")
    g = torch.Generator().manual_seed(seed)
    NLB = C // SH.TOK_PER_SB
    nseq = R // L
    q = torch.randn(R, Q.IDX_HEADS, Q.IDX_DIM, generator=g).to(torch.bfloat16)
    lbt = torch.empty(R, NLB, dtype=torch.int32)
    pos = torch.empty(R, dtype=torch.int64)
    for b in range(nseq):
        k = cls[b % len(cls)]
        row = torch.randint(6, nblk, (NLB,), generator=g, dtype=torch.int32)
        p = C - 3 - int(torch.randint(0, 4096, (1,), generator=g))
        if k == "ties":
            row[1::3] = row[0]
            row[2::7] = row[5]
        elif k == "zero":
            row[:] = 5
        elif k == "few":
            p = 100
        elif k == "pos0":
            p = 0
        elif k == "last":
            row[::5] = nblk - 1
            row[1::5] = nblk - 2
        elif k == "pad":
            row[:] = 1
        for j in range(L):
            lbt[b * L + j] = row
            pos[b * L + j] = 0 if k == "pad" else p + j
    return q, lbt, pos


def _equal_bits(a, b) -> bool:
    if a.shape != b.shape:
        return False
    if a.dtype == torch.float32:
        return torch.equal(a.view(torch.int32), b.view(torch.int32))
    if a.dtype == torch.bfloat16:
        return torch.equal(a.view(torch.int16), b.view(torch.int16))
    return torch.equal(a, b)


def cand_set_bad(cand, lv, lgid) -> tuple[int | None, int | None]:
    """CPU: bitwise set check of K_F's cand [2, R, 512] fp32 against (lv [R, 512] fp32, lgid [R, 512] fp32).
    Sorts each row's 512 (gid, val) pairs by gid (all 512 gids are distinct) -> (first_bad_val_row, first_bad_gid_row)."""
    R = cand.shape[1]
    vn, gn = cand[0].reshape(R, -1), cand[1].reshape(R, -1)
    vt, gt = lv.reshape(R, -1), lgid.reshape(R, -1)
    bad_v, bad_g = None, None
    for r in range(R):
        pn = torch.argsort(gn[r], stable=True)
        pt = torch.argsort(gt[r], stable=True)
        if bad_g is None and not _equal_bits(gn[r][pn], gt[r][pt]):
            bad_g = r
        if bad_v is None and not _equal_bits(vn[r][pn], vt[r][pt]):
            bad_v = r
        if bad_v is not None and bad_g is not None:
            break
    return bad_v, bad_g


def sel_set_bad(groups_n, vmask_n, groups_t, valid_t) -> tuple[int | None, int | None]:
    """CPU: bitwise set check of (groups [R, 513] int32, vmask [R, 2052] bf16): slot 512 (open group + causal tail)
    exact, slots 0..511 bit-identical multiset of (group, valid[0:4]) -> (first_bad_groups_row, first_bad_valid_row)."""
    R = groups_n.shape[0]
    gn = groups_n.reshape(R, SH.K_SEL + 1).to(torch.int32)
    gt = groups_t.reshape(R, SH.K_SEL + 1).to(torch.int32)
    vn = vmask_n.reshape(R, (SH.K_SEL + 1) * Q.RATIO).to(torch.bfloat16)
    vt = valid_t.reshape(R, (SH.K_SEL + 1) * Q.RATIO).to(torch.bfloat16)
    k4 = SH.K_SEL * Q.RATIO
    bad_g, bad_v = None, None
    for r in range(R):
        vn_s = vn[r, :k4].view(SH.K_SEL, Q.RATIO)
        vt_s = vt[r, :k4].view(SH.K_SEL, Q.RATIO)
        kn = (vn_s[:, 0].to(torch.int64) << 32) | gn[r, :SH.K_SEL].to(torch.int64)
        kt = (vt_s[:, 0].to(torch.int64) << 32) | gt[r, :SH.K_SEL].to(torch.int64)
        pn = torch.argsort(kn, stable=True)
        pt = torch.argsort(kt, stable=True)
        if bad_g is None and (int(gn[r, SH.K_SEL]) != int(gt[r, SH.K_SEL])
                              or not _equal_bits(gn[r, :SH.K_SEL][pn], gt[r, :SH.K_SEL][pt])):
            bad_g = r
        if bad_v is None and (not _equal_bits(vn[r, k4:], vt[r, k4:])
                              or not _equal_bits(vn_s[pn], vt_s[pt])):
            bad_v = r
        if bad_g is not None and bad_v is not None:
            break
    return bad_g, bad_v


def compare(new, old, shard: int, compact: bool = False) -> dict:
    """CPU: bitwise checks of K_F / K_S outputs (groups, vmask, cand, masked) against today's chain (groups, valid,
    masked, lv, li) -> {check: first bad row or None}. Masked values are checked element-by-element; top-512
    (values, gids) are checked as bit-exact sets. When `compact=False`, (groups, valid) are checked as bit-exact sets
    (open group + causal tail exact). When `compact=True`, verifies exact front-packed `[0..n_valid)` valid group set,
    zero-padded `[n_valid..512)`, contiguous `1.0`/`0.0` vmask, and bitwise-identical open group / causal tail."""
    groups_n, vmask_n, cand, masked_n = new
    groups_t, valid_t, masked_t, lv, li = old
    R = groups_n.shape[0]

    def first_bad(a, b):
        a, b = a.reshape(R, -1), b.reshape(R, -1)
        for r in range(R):
            if not _equal_bits(a[r], b[r]):
                return r
        return None

    bad_v, bad_g = cand_set_bad(cand, lv, lgid_of(li.reshape(R, -1), shard))
    out = {"masked": first_bad(masked_n, masked_t),
           "values": bad_v,
           "gids": bad_g}
    if not compact:
        bad_gr, bad_va = sel_set_bad(groups_n, vmask_n, groups_t, valid_t)
        out["groups"] = bad_gr
        out["valid"] = bad_va
        return out
    gn = groups_n.reshape(R, -1).to(torch.int32)
    gt = groups_t.reshape(R, -1).to(torch.int32)
    vn = vmask_n.reshape(R, -1)
    vt = valid_t.reshape(R, -1).to(torch.bfloat16)
    bad_gr, bad_va = None, None
    K = SH.K_SEL
    for r in range(R):
        if int(gn[r, K]) != int(gt[r, K]) and bad_gr is None:
            bad_gr = r
        if not _equal_bits(vn[r, K * Q.RATIO:], vt[r, K * Q.RATIO:]) and bad_va is None:
            bad_va = r
        vt_slot = vt[r, :K * Q.RATIO].view(K, Q.RATIO)[:, 0] > 0.5
        nv = int(vt_slot.sum().item())
        want_vm = torch.zeros(K * Q.RATIO, dtype=torch.bfloat16)
        if nv > 0:
            want_vm[:nv * Q.RATIO] = 1.0
        if not _equal_bits(vn[r, :K * Q.RATIO], want_vm) and bad_va is None:
            bad_va = r
        if bad_gr is None:
            if nv < K and bool((gn[r, nv:K] != 0).any()):
                bad_gr = r
            elif nv > 0 and not torch.equal(torch.sort(gn[r, :nv]).values,
                                            torch.sort(gt[r, :K][vt_slot]).values):
                bad_gr = r
    out["groups"] = bad_gr
    out["valid"] = bad_va
    return out


def front_pd_self_test(device, n_local: int, rows: int = 24, compile_fn=None, log=print, dv=None, cache=None,
                       comp_dtype=torch.bfloat16, comp_slot=None, write_impl: str = "torch",
                       back_impl: str = "off") -> dict:
    """Device startup check of K_F / K_S (plan 58) against today's chain at rows x C = 16 n_local (kv_shards 2) and the
    matching MTP pass-2 rows (rows / 3, L = 1), shards 0 and 1, the all-gather stood in by `qsa_sharded._ag_repeat`;
    on every row class of `seq_inputs`; bitwise:
      masked  K_F's masked values (debug output) == `qsa_decode_scores`' (premise P1: 12 moving columns give each
              column today's 4-column result);
      values / gids  K_F's candidates == today's radix values and `select_masked4`'s gid of its ids, in slot order;
      groups / valid K_S's == `select_masked4(radix, count_threshold_nki)` on today's candidates.
    dv: the k / v / comp pools already filled by `qsa_sharded._fill_pools` (decode_self_test's); else `cache` (an
    engine's empty pools: filled here and zeroed again) or pools of its own. On a device also the engine's
    qsa_decode_write "fused" (`qsa_decode_write.post_proj_self_test`) and qsa_decode_back (`qsa_decode_back.
    back_self_test`) kernels (write_impl / back_impl). Raises RuntimeError with both sides on a mismatch; returns the
    statistics."""
    cf = compile_fn or (lambda f: f)
    C = n_local * Q.RATIO * SH.KV_SHARDS
    own = dv is None
    zero_after = own and cache is not None
    if own:
        if cache is None:
            cache = Q.new_cache(max(C // SH.TOK_PER_SB * 8 + 6, 8300), 1, device=device, comp_dtype=comp_dtype)
        dv = {k: cache[k] for k in ("k", "v", "comp")}
        SH._fill_pools(dv, compile_fn)
    comp = dv["comp"]
    nblk = comp.shape[0]
    # the engine's verify / MTP pass-2..k rows (rows = max bucket x L), else the envelope's largest single-launch chunk
    all_rows = tuple(r for rs in ROWS_BY_L.values() for r in rs)
    if _ENGINE_ROWS is not None and _ENGINE_ROWS[0] in (3, 4, 5) and _ENGINE_ROWS[1]:
        L_cfg, ver, p2 = _ENGINE_ROWS
        vr = rows if (rows in ver and rows <= MAX_LAUNCH_ROWS) else max(rc for _, rc in front_chunks(max(ver), L_cfg))
        p2_r = rows // L_cfg if (rows in ver and rows <= MAX_LAUNCH_ROWS and rows % L_cfg == 0) else max(p2)
        shapes = [(vr, L_cfg)] + ([(p2_r, 1)] if p2_r <= MAX_LAUNCH_ROWS and (p2_r, 1) != (vr, L_cfg) else [])
    else:
        L_r = rows_per_seq(rows) if rows in all_rows else 3
        p2_r = rows // L_r if L_r > 1 and rows % L_r == 0 else None
        cand_r = (rows,) + ((p2_r,) if p2_r and p2_r != rows else ())
        shapes = ([(r, rows_per_seq(r)) for r in cand_r if r in all_rows and r <= MAX_LAUNCH_ROWS]
                  or [(48, 3), (16, 1)])

    def dev_old(q, cp, bt, p, gt):
        R = q.shape[0]
        NL = bt.shape[-1] * SH.GPB
        if R <= SH.DECODE_KERNEL_ROWS:
            masked = SH.decode_masked_nki(q, cp, bt, p, gt[:NL], attn_impl="nki_fast")
            lv, li = SH._topk_radix_vi32(masked, SH.K_SEL)
            groups, valid = SH.select_masked4(masked, p.view(R, 1), _shard_of(gt), SH._topk_radix_vi32,
                                              SH._ag_repeat, SH.count_threshold_nki)
            return groups, valid, masked, lv, li
        parts = [dev_old(q[r0:r0 + SH.DECODE_KERNEL_ROWS], cp, bt[r0:r0 + SH.DECODE_KERNEL_ROWS],
                         p[r0:r0 + SH.DECODE_KERNEL_ROWS], gt)
                 for r0 in range(0, R, SH.DECODE_KERNEL_ROWS)]
        return tuple(torch.cat([x[i] for x in parts], 0) for i in range(5))

    use_compact = True
    if comp_slot is None and cache is not None:
        comp_slot = cache.get("comp_slot")
    cs_dt = comp_slot.dtype if comp_slot is not None else comp.dtype
    use_cs = (
        SH.KV_SHARDS == 2
        and (comp_slot is not None
             or all(select_kf_contig_kernel_name(L, dbg=True, comp_dtype=cs_dt) in _KERNELS for _, L in shapes))
    )
    stats = {"C": C, "pool_blocks": nblk, "compact": use_compact, "kf_v4": KF_V4_MODE, "comp_slot": use_cs,
             "te_id": cs_dt != torch.bfloat16}

    def _cs_fill_chunk(cp_, cs_, src_i, dst_s, dst_lb):
        cs_[dst_s, dst_lb] = cp_[src_i]
        return dst_lb + 0

    cs_fill_fn = cf(_cs_fill_chunk) if use_cs else None
    cs_zero_after = False
    for R, L in shapes:
        def dev_new(q, cp, bt, p, gt, _L=L):
            return front_select(q, cp, bt, p, gt, SH._ag_repeat, L=_L, dbg=True, compact=use_compact)

        q, lbt, pos = seq_inputs(R, L, C, nblk, seed=R + C)
        cs_dev = cs_slots_dev = None
        cs_owned = False
        if use_cs:
            nseq = R // L
            NLB = lbt.shape[-1]
            if comp_slot is not None and comp_slot.shape[0] >= nseq + 1 and comp_slot.shape[1] >= NLB:
                cs_dev = comp_slot
                cs_zero_after = True
            else:
                cs_dev = torch.zeros(nseq + 2, NLB, SH.GPB, Q.IDX_DIM, dtype=comp.dtype, device=device)
                cs_owned = True
            ch_cs = min(512, NLB)
            last_f = None
            n_cs_launches = 0
            cs_hold = []
            for b in range(nseq):
                row_lbt = lbt[b * L].to(torch.int64)
                for lb0 in range(0, NLB, ch_cs):
                    n_c = min(ch_cs, NLB - lb0)
                    pad_c = ch_cs - n_c
                    src_c = torch.cat([row_lbt[lb0:lb0 + n_c], torch.zeros(pad_c, dtype=torch.int64)])
                    ds_c = torch.tensor([b + 1] * n_c + [0] * pad_c, dtype=torch.int64)
                    dlb_c = torch.tensor(list(range(lb0, lb0 + n_c)) + [0] * pad_c, dtype=torch.int64)
                    cs_hold.extend((src_c, ds_c, dlb_c))
                    last_f = cs_fill_fn(comp, cs_dev, src_c.to(device), ds_c.to(device), dlb_c.to(device))
                    n_cs_launches += 1
                    if n_cs_launches % SH.FILL_WAIT == 0:
                        last_f.reshape(-1)[:1].cpu()
                        cs_hold.clear()
            if last_f is not None:
                last_f.reshape(-1)[:1].cpu()
            cs_hold.clear()
            cs_slots_dev = torch.arange(1, nseq + 1, dtype=torch.int32, device=device)

            def dev_new_cs(q, cp, bt, p, gt, cs_, csl_, _L=L):
                return front_select(q, cp, bt, p, gt, SH._ag_repeat, L=_L, dbg=True, compact=use_compact,
                                    comp_slot=cs_, comp_slots=csl_)

        for shard in (0, 1):
            gid = SH.gid_table(n_local, shard).to(device)
            args = (q.to(device), comp, lbt.to(device), pos.to(device), gid)
            new = [t.cpu() for t in cf(dev_new)(*args)]
            old = [t.cpu() for t in cf(dev_old)(*args)]
            res = compare(new, old, shard, compact=use_compact)
            stats[f"R{R}_s{shard}"] = {k: v for k, v in res.items()}
            for what, r in res.items():
                if r is not None:
                    got = {"groups": new[0], "valid": new[1], "values": new[2][0], "gids": new[2][1],
                           "masked": new[3]}[what].reshape(R, -1)[r]
                    want = {"groups": old[0], "valid": old[1].to(torch.bfloat16), "values": old[3],
                            "gids": lgid_of(old[4], shard), "masked": old[2]}[what].reshape(R, -1)[r]
                    d = (got.float() != want.float()).nonzero().flatten()[:8].tolist()
                    raise RuntimeError(f"qsa decode front fused_pd self-test failed ({what}, rows {R}, L {L}, C {C}, "
                                       f"shard {shard}, row {r}, columns {d}):\n  kernel: "
                                       f"{got.flatten()[d].tolist()}\n  today: {want.flatten()[d].tolist()}")
            if use_cs:
                new_cs = [t.cpu() for t in cf(dev_new_cs)(*args, cs_dev, cs_slots_dev)]
                res_cs = compare(new_cs, old, shard, compact=use_compact)
                stats[f"R{R}_s{shard}_cs"] = {k: v for k, v in res_cs.items()}
                for what, r in res_cs.items():
                    if r is not None:
                        got = {"groups": new_cs[0], "valid": new_cs[1], "values": new_cs[2][0], "gids": new_cs[2][1],
                               "masked": new_cs[3]}[what].reshape(R, -1)[r]
                        want = {"groups": old[0], "valid": old[1].to(torch.bfloat16), "values": old[3],
                                "gids": lgid_of(old[4], shard), "masked": old[2]}[what].reshape(R, -1)[r]
                        d = (got.float() != want.float()).nonzero().flatten()[:8].tolist()
                        raise RuntimeError(f"qsa decode front contig comp_slot self-test failed ({what}, rows {R}, "
                                           f"L {L}, C {C}, shard {shard}, row {r}, columns {d}):\n  kernel: "
                                           f"{got.flatten()[d].tolist()}\n  today: {want.flatten()[d].tolist()}")
        if cs_owned:
            del cs_dev, cs_slots_dev
    if cs_zero_after and comp_slot is not None:
        SH._fill_pools({"comp_slot": comp_slot}, compile_fn, zero=True, names=("comp_slot",))
    if zero_after:
        SH._fill_pools(dv, compile_fn, zero=True)
    if torch.device(device).type != "cpu" and write_impl == "fused" and SH._DW._KERNELS:
        stats["decode_write"] = SH._DW.post_proj_self_test(
            device, num_blocks=min(nblk, 512), rows=shapes[0][0], lb=min(C // SH.TOK_PER_SB, 512), ring=8,
            sink_block=1 if SH.SINK_BLOCK else 0, kv_dtype=dv["k"].dtype, comp_dtype=comp.dtype,
            k_scale=Q.KV_K_SCALE, v_scale=Q.KV_V_SCALE, test_comp_slot=use_cs, compile_fn=compile_fn, log=log,
        )
    db_m = SH._DB.mode(back_impl)
    if torch.device(device).type != "cpu" and db_m != "off" and SH.KV_SHARDS == 2:
        bk_rows = shapes[0][0]
        vs = Q.KV_V_SCALE if dv["v"].dtype == Q.FP8 else 1.0
        stats["decode_back"] = SH._DB.back_self_test(
            device, rows=bk_rows, hl=6, hidden=2560, v_scale=vs,
            shards=(0, 1), compile_fn=compile_fn, log=log, fast_mode=db_m,
        )
    log(f"qsa decode front fused_pd self-test passed (C {C}, {nblk}-block pools): {stats}")
    return stats


def _cs_fill_rows(cp_, cs_, src_i, dst_s, dst_lb):
    """comp_slot rows from comp blocks (`ranksplit_self_test`'s fill: cs_[dst_s, dst_lb] = cp_[src_i])."""
    cs_[dst_s, dst_lb] = cp_[src_i]
    return dst_lb + 0


RS_CLASSES = ("gauss", "ties", "zero", "few", "pos0", "last", "pad", "gauss")  # `seq_inputs` classes, by sequence


def _first_bits_diff(a, b):
    """(row, columns) of the first row of two same-shape tensors with a differing bit (fp32 / bf16 as raw bits), or
    None."""
    if a.shape != b.shape:
        return (-1, [f"shape {tuple(a.shape)} vs {tuple(b.shape)}"])
    R = a.shape[0] if a.dim() > 1 else 1
    raw = {torch.float32: torch.int32, torch.bfloat16: torch.int16}

    def bits(t):
        t = t.contiguous()
        return t.view(raw[t.dtype]) if t.dtype in raw else t
    x, y = bits(a).reshape(R, -1), bits(b).reshape(R, -1)
    bad = (x != y).any(dim=1).nonzero().flatten()
    if not bad.numel():
        return None
    r = int(bad[0])
    return r, (x[r] != y[r]).nonzero().flatten()[:8].tolist()


def ranksplit_self_test(device, n_local: int, rows, L: int, *, tp_rank: int, kv_shard: int, ag_kv, ag_tp,
                        compile_fn=None, log=print, cache=None, world_group=None, seed: int = 106) -> dict:
    """Plan 106 start-up self-test (impl qsa_front_split "rank"), run by every rank of the engine at once (it holds
    the "kv" and "tp" all-gathers): at each split row count R in `rows` (`ranksplit_rows`: the B16 / B24 verify fronts)
    and C = 16 n_local (the engine's largest context), the served split front (`front_select` with split: K_F on this
    rank's KV-head half, the TP all-gather, the reassembly, the own-shard slice, K_S) against today's served front
    (`front_select`: K_F on every row, the "kv" all-gather, K_S), the same kernels on the same comp_slot rows: groups,
    vmask, the rank's candidates and both shards' gathered candidates, bit for bit. Rows: every class of `seq_inputs`
    (RS_CLASSES: distinct, repeated (exact ties) and all-zero blocks (the exact fallback), < 512 visible groups,
    position 0, the pool's last blocks, padding rows), the same on every rank. Each rank checks its own (KV head,
    shard): the TP group covers both shards and both halves. cache: the engine's pools of one QSA layer ("comp",
    "comp_slot"): filled here, zero after. The verdict is agreed over `world_group` (torch.distributed, when
    initialized): a mismatch on any rank prints both sides and raises on every rank. Returns the statistics."""
    cf = compile_fn or (lambda f: f)
    C = n_local * Q.RATIO * SH.KV_SHARDS
    NLB = C // SH.TOK_PER_SB
    comp, cs = cache["comp"], cache["comp_slot"]
    nblk = comp.shape[0]
    t0 = time.time()
    SH._fill_pools({"comp": comp}, compile_fn, names=("comp",))
    fill = cf(_cs_fill_rows)
    tr_d = torch.tensor([tp_rank], dtype=torch.int64).to(device)
    ks_d = torch.tensor([kv_shard], dtype=torch.int64).to(device)
    gid = SH.gid_table(n_local, kv_shard).to(device)

    def today(q, bt, p, gt, cs_, csl, _L=L):
        return front_select(q, None, bt, p, gt, ag_kv, L=_L, comp_slot=cs_, comp_slots=csl, cands=True)

    def split(q, bt, p, gt, cs_, csl, tr, ksh, _L=L):
        return front_select(q, None, bt, p, gt, ag_kv, L=_L, comp_slot=cs_, comp_slots=csl, split=(tr, ksh, ag_tp),
                            cands=True)

    f_today, f_split = cf(today), cf(split)
    stats = dict(C=C, rows=list(rows), L=L, tp_rank=tp_rank, kv_shard=kv_shard, head=tp_rank // SH.KV_SHARDS,
                 kf=select_kf_contig_kernel_name(L, comp_dtype=cs.dtype))
    bad = []
    for R in rows:
        if not ranksplit_ok(R, L):
            raise ValueError(f"ranksplit_self_test: {R} rows at L {L} is not a split shape (ranksplit_ok)")
        nseq = R // L
        if cs.shape[0] < nseq + 1 or cs.shape[1] < NLB:
            raise ValueError(f"ranksplit_self_test: comp_slot {tuple(cs.shape)} holds no {nseq} slots x {NLB} blocks")
        q, lbt, pos = seq_inputs(R, L, C, nblk, seed=seed * 1000 + R, cls=RS_CLASSES)
        n_l, last = 0, None
        for b in range(nseq):  # slot b + 1 = sequence b's blocks, logical block order
            row = lbt[b * L].to(torch.int64)
            for lb0 in range(0, NLB, 512):
                n_c = min(512, NLB - lb0)
                pad = 512 - n_c
                src = torch.cat([row[lb0:lb0 + n_c], torch.zeros(pad, dtype=torch.int64)])
                d_s = torch.tensor([b + 1] * n_c + [0] * pad, dtype=torch.int64)
                d_lb = torch.tensor(list(range(lb0, lb0 + n_c)) + [0] * pad, dtype=torch.int64)
                last = fill(comp, cs, src.to(device), d_s.to(device), d_lb.to(device))
                n_l += 1
                if n_l % SH.FILL_WAIT == 0:
                    last.reshape(-1)[:1].cpu()
        if last is not None:
            last.reshape(-1)[:1].cpu()
        csl = torch.arange(1, nseq + 1, dtype=torch.int32).to(device)
        args = (q.to(device), lbt.to(device), pos.to(device), gid, cs, csl)
        a = [t.cpu() for t in f_today(*args)]
        b = [t.cpu() for t in f_split(*args, tr_d, ks_d)]
        res = {}
        for name, x, y in zip(("groups", "vmask", "cand", "cand_all"), a, b):
            if name in ("cand", "cand_all"):  # [planes, R, K] -> rows of the front
                x, y = x.transpose(0, 1), y.transpose(0, 1)
            d = _first_bits_diff(y, x)
            res[name] = None if d is None else d[0]
            if d is not None:
                r, cols = d
                got = y.reshape(y.shape[0], -1)[r] if r >= 0 else y
                want = x.reshape(x.shape[0], -1)[r] if r >= 0 else x
                msg = (f"plan 106 rank-split self-test MISMATCH ({name}, rows {R}, L {L}, C {C}, tp_rank {tp_rank}, "
                       f"shard {kv_shard}, row {r}, columns {cols}):\n  split: "
                       f"{got.flatten()[cols].tolist() if r >= 0 else cols}\n  today: "
                       f"{want.flatten()[cols].tolist() if r >= 0 else cols}")
                log(msg)
                bad.append(msg)
        stats[f"R{R}"] = res
    SH._fill_pools({"comp_slot": cs}, compile_fn, zero=True, names=("comp_slot",))
    SH._fill_pools({"comp": comp}, compile_fn, zero=True, names=("comp",))
    stats["s"] = round(time.time() - t0, 1)
    import torch.distributed as dist

    if dist.is_available() and dist.is_initialized():
        allr = [None] * dist.get_world_size(world_group)
        dist.all_gather_object(allr, len(bad), group=world_group)
        stats["ranks_bad"] = [r for r, n in enumerate(allr) if n]
    else:
        stats["ranks_bad"] = [0] if bad else []
    stats["ok"] = not stats["ranks_bad"]
    log(f"qsa decode front rank-split self-test {'passed' if stats['ok'] else 'FAILED'}: {stats}")
    if not stats["ok"]:
        raise RuntimeError(f"plan 106 rank-split self-test failed on ranks {stats['ranks_bad']}"
                           + (f"; here: {bad[0]}" if bad else "; this rank: bit for bit"))
    return stats


def kernel_sha256() -> dict:
    ops = Path(__file__).resolve().parent
    return {f: hashlib.sha256((ops / f).read_bytes()).hexdigest() for f in KERNEL_FILES + ("qsa_sharded.py",
                                                                                         "qsa_decode_front_pd.py")}


def lnc() -> int:
    return int(os.environ.get("NEURON_LOGICAL_NC_CONFIG", "2"))
