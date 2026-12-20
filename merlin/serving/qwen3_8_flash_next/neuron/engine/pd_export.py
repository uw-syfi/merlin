"""P/D hand-off (Phase 3): per-request, per-core export of the prefill engine's state, and its import.

THE HAND-OFF FORMAT is plan 56's record (engine/pd_record.py, the schema both engines import; copied unchanged from
sys/qwen-pd-decode-8c 33a9680): `export_record` / `import_record` (Engine.export_request / import_request) produce
and consume it, with pd_record's names and zero conventions. The layout below (LAYOUT_VERSION) is this module's
internal form, which those two convert from / to, and which `merge_group` / `split_group` reshard on the host.
With EngineConfig.pd_mtp (profile PD_PREFILL_4C_MTP) the record carries the "mtp" layer and drafts [d1]; d2 is the
decode engine's (see "MTP").

When a prefill segment of a request (its delta, positions [c0, c1)) completes, i.e. the step that wrote its last
token has run, every core (rank) of the request's attention-DP group exports one RECORD: its own share of what the
decode engine needs to continue the request. Both engines use the same ks2 head / shard mapping (prefill chip p core t
feeds decode chip d core t: TP rank t holds KV head t // kv_shards as shard t % kv_shards and GDN head slice t), so
the KV needs no re-layout, only block-id remapping (only logical block positions travel) and the raw-key ring's slot
moves from p % R_src to p % R_dst (4 -> 8 when the decode engine runs MTP k = 2: ops/qsa.ring_width). Ranks of other
DP groups export the meta only (the scheduler's bookkeeping is replicated; they hold none of the request's bytes).
Nothing here is on the per-step path: `export_request` / `import_request` are explicit calls; their copies are
compiled index-copy regions (bit-exact, no arithmetic) launched only then, device -> host by `.cpu()`, no gloo.

Record layout LAYOUT_VERSION (plain dict of tensors; plan 56's importer reads these keys):
  meta (every rank; identical except "core"):
    layout_version  str       LAYOUT_VERSION
    rid, group      int       request id and attention-DP group on the exporting engine
    c0, c1          int       the delta range [c0, c1): c0 = the segment's first position (0: the whole request), c1 =
                              seq_len after it. The importer's request must be at c0 (r.seq_len == c0)
    block_size      int       32; logical block j holds positions [32 j, 32 j + 32)
    blocks          [j0, j1)  the logical blocks exported: j0 = c0 // 32, j1 = ceil(c1 / 32). A block is exported
                              WHOLE (when c0 is not 32-aligned, block j0 also holds the earlier positions: the bytes
                              the importer already has if it imported the earlier segment)
    first_token     int|None  the token sampled after position c1 - 1 (r.next_tok): the decode engine's first input
    drafts          [int]     MTP drafts d1, d2 for the first verify step (r.drafts; [] while the prefill engine runs
                              no MTP layer: see "MTP" below)
    sampling        any       the request's sampling parameters as the caller passed them (None: greedy)
    ngram_ctx       [int]     the last ngram_size - 1 tokens (EOS padded): the PLE n-gram context
    tokens          [int]     the delta's tokens, positions [c0, c1) (r.tokens)
    src             dict      the exporter's layout: tp, kv_shards, world, dp
    model           dict      qsa_layers (layer names, e.g. "L3", "Lmtp" last), gdn_layers, ple_layers, kv_heads
                              (total), head_dim 256, idx_dim 128, comp_per_block 8, ring R_src (raw-key ring slots
                              per block), gdn {hk, hv, dk, dv} (TOTAL heads: a core's state holds its slice)
    core            dict|None rank, tp_rank, kv_shard (= tp_rank % kv_shards), kv_head (= tp_rank // kv_shards);
                              None on ranks outside the request's group (they export the meta only)
  kv[L] (per QSA layer L, the core's own blocks: logical j in [j0, j1) with j % kv_shards == kv_shard, ascending):
    block_pos       [n] int64            the logical block positions j (tokens [32 j, 32 j + 32))
    k, v            [n, 32, 1, 256] bf16 post-norm/RoPE keys, raw values of the core's KV head (kv_heads_rank 1)
    comp            [n, 8, 128] bf16     compressed indexer keys of the block's 8 groups; valid for groups complete
                                         at c1 (the indexer is replicated per KV head: the cores of both KV heads
                                         that own block j export bitwise copies)
  open_keys[L] (the open group at c1: positions [c1 // 4 * 4, c1), up to 3; only the core owning block (c1 - 1) // 32
                exports them, an empty entry elsewhere):
    pos             [m] int64            positions
    src_slot        [m] int64            their raw-key ring slot on the exporter, p % R_src (in block p // 32)
    raw             [m, 128] bf16        raw indexer keys (no norm). The decode engine compresses the group from
                                         these plus its own later keys once the group completes; the importer
                                         writes key p to ring slot p % R_dst of logical block p // 32
  gdn[L] (per GDN layer, the request's slot after the delta):
    ssm             [hv_rank, dk, dv] fp32       V heads [t hv_rank, (t + 1) hv_rank) of TP rank t
    conv            [conv_rank, kconv - 1] bf16|fp32  conv taps of the rank's channels (ops/gdn.shard_conv_channels:
                                                 [q heads of rank | k heads of rank | v heads of rank])
  ple[L]: conv      [ple_conv_len, hc * hidden] bf16  PLE short-conv state, replicated on every TP rank

The importer (`import_request`; every rank of the importing engine calls it with the same meta): bookkeeping: a new
request (or `r`, continuing an imported request) gets KV blocks for [0, c1) from ITS allocator, seq_len c1, the
n-gram context, the first token, drafts and tokens; a fresh request takes a state slot (no zero reset: the import
writes every state-pool row of the slot) and may share a prefix of its own (`prefix`, depth == c0). Bytes (cores of
the importing group, same layout): k / v / comp rows into the local block of each logical position, the open keys
into ring slot p % R_dst, the state into the request's slot, then a wait. Another TP / KV sharding first rebuilds its
records on the host: `merge_group` (all cores' records of one group -> the logical view) and `split_group`.

MTP: with EngineConfig.pd_mtp the prefill engine runs the MTP layer as a window step after every target step
(Engine.prefill_windows: row t = target hidden t + token t + 1; a delta's last row takes the sampled y1 on device), so
its pool "qsa_cache.Lmtp" (a ring of 4) holds the delta's MTP KV and is exported like any QSA layer (kv / open_keys
"Lmtp"; pd_record's "mtp"), and r.drafts = [d1] (the MTP head at the delta's last row) travels as meta.drafts. d2 needs
an MTP decode step over d1 (the sharded decode front at kv_shards 2), which the prefill engine does not run: the
decode engine's first verify of an imported request runs k = 1, or it drafts d2 itself. Without pd_mtp: no "mtp"
layer, drafts [].
"""

from __future__ import annotations

import collections
import time
import weakref

import torch

from . import decode_pd
from . import launch_clock as _lc
from .host_plane import HostPlane, reads_host_units
from .pd_wire import STATE_POOLS, ple_shard_factor, ple_window_rows

LAYOUT_VERSION = "qwen-pd-export/2"
BLOCK = 32
RATIO = 4  # tokens per compressed indexer group (ops/qsa.RATIO)
KINDS = ("k", "v", "comp")  # the block rows a record carries (the raw-key ring travels as open_keys)
CHUNK = 64  # blocks per gather / scatter launch (static shape; short chunks padded with the NULL block 0)
OPEN_MAX = 4  # open-key rows per launch (<= 3 used; padding writes zeros into distinct NULL-block ring slots)
# Bulk-packed hand-off copies (EngineConfig.pd_bulk_io; the served deployment's pools set it): same-dtype pools packed
# into 1D pool-major flat device tensors (as host_kv._group_by_dtype, no bitcast), so a KV chunk takes 1 H2D / D2H
# copy instead of 39, the open raw keys 1 instead of 13 and the state 2 (1 when uniform) instead of 73, and the F3
# comp_slot scatter and the index rows fuse into one launch and one index copy. The record (pd_wire) is the same, bit
# for bit. pd_bulk_io False: the per-tensor regions, main's hand-off. The sync hand-off (export_request /
# import_request / sync_comp_slot_from_paged) and the async one (ImportStager, export_begin, ExportPacker) read the
# field. With it, ImportStager also packs a round's host staging on a HostPlane worker into host slot (step + 1) %
# HOST_PACK_SLOTS while step N runs on the NeuronCore (`prefetch`); the device staging stays 2 sets (no extra HBM).
HOST_PACK_SLOTS = 3


def _bulk_io(eng) -> bool:
    """EngineConfig.pd_bulk_io: the hand-off's copies bulk-packed (False: the per-tensor regions). An engine shell
    without the field (the CPU tests') takes the per-tensor regions."""
    return bool(getattr(eng.ecfg, "pd_bulk_io", False))


def _close_plane(plane) -> None:
    if plane is not None:
        try:
            plane.close()
        except Exception:  # noqa: BLE001 - best-effort cleanup in finalizer
            pass


def _pack_plan(pools: list, *, is_ring: bool = False) -> list[dict]:
    """Group `pools` by dtype in deterministic `str(dtype)` order (as host_kv._group_by_dtype) and precompute per-pool
    1D pool-major slice metadata."""
    by: dict = {}
    for idx, p in enumerate(pools):
        by.setdefault(p.dtype, []).append((idx, p))
    plan = []
    for dt in sorted(by, key=str):
        items = by[dt]
        g_idx = [i for i, _ in items]
        g_pools = [p for _, p in items]
        if is_ring:
            row_shapes = [(p.shape[2],) for p in g_pools]
            row_elems = [p.shape[2] for p in g_pools]
        else:
            row_shapes = [tuple(p.shape[1:]) for p in g_pools]
            row_elems = [p[0].numel() for p in g_pools]
        plan.append(dict(
            dtype=dt, pools=g_pools, indices=g_idx,
            row_shapes=row_shapes, row_elems=row_elems,
            total_row_elems=sum(row_elems),
        ))
    return plan


def _get_hbuf(eng, key: str, shape: tuple, dtype) -> torch.Tensor:
    """Borrow a reused per-engine CPU landing buffer (avoids > 4 MiB fresh mmap / minor page faults on bulk D2H)."""
    pool = eng.__dict__.setdefault("_pd_hbufs", {})
    lst = pool.setdefault((key, shape, dtype), [])
    return lst.pop() if lst else torch.empty(shape, dtype=dtype)


def _put_hbuf(eng, key: str, buf: torch.Tensor) -> None:
    pool = eng.__dict__.setdefault("_pd_hbufs", {})
    lst = pool.setdefault((key, tuple(buf.shape), buf.dtype), [])
    if len(lst) < 2:
        lst.append(buf)


def _pack_flat_into(h_flat: torch.Tensor, grp: dict, sources: list, N: int, n: int, hi: int, *,
                    src_row0: int = 0) -> None:
    """Pack leading `n` rows of each pool in `grp` from `sources[orig_i][src_row0:src_row0 + n]` into 1D pool-major
    host buffer `h_flat` (width `N` per pool), zeroing tail rows `[n, hi)` when `hi > n`."""
    off = 0
    for orig_i, sh, w in zip(grp["indices"], grp["row_shapes"], grp["row_elems"]):
        if n > 0:
            x = sources[orig_i][src_row0:src_row0 + n]
            h_flat[off:off + n * w].view((n,) + sh).copy_(x)
        if hi > n:
            h_flat[off + n * w:off + hi * w].zero_()
        off += N * w


def _unpack_flat(h_flat: torch.Tensor, grp: dict, N: int, n: int, *, copy: bool = False) -> list[tuple[int, torch.Tensor]]:
    """Extract `[(orig_pool_idx, tensor[n, *row_shape]), ...]` from 1D pool-major `h_flat` (width `N` per pool)."""
    out = []
    off = 0
    for orig_i, sh, w in zip(grp["indices"], grp["row_shapes"], grp["row_elems"]):
        t = h_flat[off:off + n * w].view((n,) + sh)
        out.append((orig_i, t.clone() if copy else t))
        off += N * w
    return out


# ---- regions (compiled once per engine: pure index copies)
def rows_take(pools: list, idx):
    """Rows idx [n] of every pool -> a tuple of [n, ...] tensors (pool order)."""
    return tuple(p[idx] for p in pools)


def rows_put(pools: list, idx, rows: list):
    """The inverse of `rows_take`, in place: rows[i] [n, ...] into rows idx [n] of pools[i]."""
    for p, x in zip(pools, rows):
        p[idx] = x
    return idx + 0


def ring_take(rings: list, blk, slot):
    """Ring entries (blk [m], slot [m]) of every raw-key ring [NB, R, 128] -> a tuple of [m, 128]."""
    return tuple(p[blk, slot] for p in rings)


def ring_put(rings: list, blk, slot, rows: list):
    """The inverse of `ring_take`, in place (2-index put, as ops/qsa.cache_write)."""
    for p, x in zip(rings, rows):
        p[blk, slot] = x
    return blk + 0


def comp_slot_put(cs_pools: list, slot_idx, lb_idx, rows: list):
    """In-place 2-index put into F3 `comp_slot [S_COMP, MAX_NLB, 8, 128]`: `cs_pools[i][slot_idx, lb_idx] = rows[i]`.
    Padding entries use `slot_idx = 0, lb_idx = 0` (pad slot 0) with zero rows (never aliases via `.view(-1)`)."""
    for p, x in zip(cs_pools, rows):
        p[slot_idx, lb_idx] = x
    return lb_idx + 0


def comp_slot_fill(comp_pools: list, cs_pools: list, src_idx, dst_slot, dst_lb):
    """Device-to-device gather `comp_pools[i][src_idx] -> cs_pools[i][dst_slot, dst_lb]` (zero host copy).
    Used for retained-prefix hits (`c0 > 0`), prefix forks, and decode-engine prefill chunks."""
    for cp, cs in zip(comp_pools, cs_pools):
        cs[dst_slot, dst_lb] = cp[src_idx]
    return dst_lb + 0


def comp_slot_fill_idx3(comp_pools: list, cs_pools: list, idx3):
    """Same as `comp_slot_fill` with `(src_idx, dst_slot, dst_lb)` packed in `idx3 [3, C]` (1 H2D index copy)."""
    src_idx, dst_slot, dst_lb = idx3[0], idx3[1], idx3[2]
    for cp, cs in zip(comp_pools, cs_pools):
        cs[dst_slot, dst_lb] = cp[src_idx]
    return dst_lb + 0


def rows_take_bulk(groups: list, idx):
    """Rows `idx [n]` of every same-dtype pool group -> tuple of 1D pool-major flat tensors (1 per dtype)."""
    return tuple(torch.cat([p[idx].reshape(-1) for p in g], dim=0) for g in groups)


def rows_put_bulk(groups: list, idx, flats: list):
    """Inverse of `rows_take_bulk`, in place: 1D pool-major `flats` into rows `idx [n]` of every pool."""
    n = idx.shape[0]
    for g, flat in zip(groups, flats):
        off = 0
        for p in g:
            sz = n * p[0].numel()
            p[idx] = flat[off:off + sz].reshape((n,) + tuple(p.shape[1:]))
            off += sz
    return idx + 0


def rows_put_cs_bulk(groups: list, cs_pools: list, idx3, flats: list):
    """Fused bulk KV + F3 `comp_slot` scatter: writes all pools in `groups` at `idx3[0]` and simultaneously writes
    every `comp` pool (`ndim == 3`, in layer order matching `cs_pools`) into `cs_pools[ci][idx3[1], idx3[2]]`."""
    idx, cs_slot, cs_lb = idx3[0], idx3[1], idx3[2]
    n = idx.shape[0]
    ci = 0
    for g, flat in zip(groups, flats):
        off = 0
        for p in g:
            sz = n * p[0].numel()
            val = flat[off:off + sz].reshape((n,) + tuple(p.shape[1:]))
            p[idx] = val
            if p.ndim == 3:
                cs_pools[ci][cs_slot, cs_lb] = val
                ci += 1
            off += sz
    assert ci == len(cs_pools), (ci, len(cs_pools))
    return idx + 0


def state_take_bulk(groups: list, src):
    """State row `src [1]` of every same-dtype state pool group -> tuple of 1D flat tensors (1 per dtype)."""
    return tuple(torch.cat([p[src].reshape(-1) for p in g], dim=0) for g in groups)


def state_put_bulk(groups: list, dst, flats: list):
    """Inverse of `state_take_bulk`, in place: 1D `flats` into state row `dst [1]` of every pool."""
    for g, flat in zip(groups, flats):
        off = 0
        for p in g:
            w = p[0].numel()
            p[dst] = flat[off:off + w].reshape((1,) + tuple(p.shape[1:]))
            off += w
    return dst + 0


def ring_take_bulk(groups: list, blk_slot):
    """Ring entries `(blk_slot[0], blk_slot[1])` of every same-dtype raw-key ring [NB, R, 128] -> tuple of 1D
    pool-major flat tensors (1 per dtype)."""
    blk, slot = blk_slot[0], blk_slot[1]
    return tuple(torch.cat([p[blk, slot].reshape(-1) for p in g], dim=0) for g in groups)


def ring_put_bulk(groups: list, blk_slot, flats: list):
    """Inverse of `ring_take_bulk`, in place (2-index put)."""
    blk, slot = blk_slot[0], blk_slot[1]
    n = blk.shape[0]
    for g, flat in zip(groups, flats):
        off = 0
        for p in g:
            w = p.shape[2]
            sz = n * w
            p[blk, slot] = flat[off:off + sz].reshape(n, w)
            off += sz
    return blk + 0


def final_put_g1_bulk(conv_pools: list, conv_flat, other_groups: list, other_flats: list,
                      win_pools: list, perm, raw_groups: list, blk_slot, raw_flats: list, dst):
    """Fused decode final import scatter (3 NEFFs -> 1 NEFF): writes open raw keys into `raw_groups` at `blk_slot`,
    scatters `conv_flat` into `conv_pools[dst]` AND populates `win_pools[dst, :3]` directly from `conv_flat` (zero
    HBM read-after-write on `gdn_conv`), and scatters remaining state pools (`gdn_ssm`, `ple_conv`) from `other_flats`
    into `other_groups[dst]`. Non-open finals pass NULL block 0 with distinct ring slots and zero `raw_flats` so one
    compiled shape covers both open and non-open finals."""
    blk, slot = blk_slot[0], blk_slot[1]
    n_raw = blk.shape[0]
    for g, flat in zip(raw_groups, raw_flats):
        off = 0
        for p in g:
            w = p.shape[2]
            sz = n_raw * w
            p[blk, slot] = flat[off:off + sz].reshape(n_raw, w)
            off += sz
    sl = dst.reshape(-1)
    off = 0
    for cp, wp in zip(conv_pools, win_pools):
        w = cp[0].numel()
        val = conv_flat[off:off + w].reshape((1,) + tuple(cp.shape[1:]))
        cp[sl] = val
        taps = val.index_select(1, perm)  # [1, C, 3]
        wp[sl] = torch.cat([taps.transpose(1, 2).to(wp.dtype), wp.index_select(0, sl)[:, 3:]], 1)
        off += w
    for g, flat in zip(other_groups, other_flats):
        off = 0
        for p in g:
            w = p[0].numel()
            p[sl] = flat[off:off + w].reshape((1,) + tuple(p.shape[1:]))
            off += w
    return dst + 0


def _has_comp_slot(pools: dict) -> bool:
    qk = _qsa_keys(pools)
    return bool(qk) and ("comp_slot" in pools[qk[0]])


def _layer_name(key: str) -> str:
    return key.split(".", 1)[1]  # "qsa_cache.L3" -> "L3"


def _layer_order(key: str):
    name = _layer_name(key)[1:]
    return (not name.isdigit(), int(name) if name.isdigit() else 0, name)


def _qsa_keys(pools: dict) -> list[str]:
    return sorted((k for k in pools if k.startswith("qsa_cache.")), key=_layer_order)


def _state_keys(pools: dict) -> list[str]:
    """The record's state pools (pd_wire.STATE_POOLS: GDN conv / ssm, PLE conv). Decode G1's gdn_win / gdn_pend are
    the importer's own: the window is rebuilt from the imported conv (`g1_windows`), the pending record starts empty."""
    return sorted((k for k in pools if k.startswith(STATE_POOLS)), key=lambda k: (_layer_order(k), k))


def _ple_shard(eng) -> int:
    return ple_shard_factor(eng.ecfg, getattr(getattr(eng, "cfg", None), "hc_count", 4))


def _record_state(eng, key: str, t):
    """A pool's state row -> the record's: the PLE window's extra rows (EngineConfig.ple_window) dropped, and a
    TP-stream-sharded PLE conv pool placed in its rank's stream slice of the full wire tensor (zeros elsewhere)."""
    if key.startswith("ple_conv."):
        w = ple_window_rows(eng.ecfg)
        if w:
            t = t[:t.shape[0] - w]
        f = _ple_shard(eng)
        if f > 1:
            c_loc = t.shape[-1]
            out = t.new_zeros(tuple(t.shape[:-1]) + (c_loc * f,))
            s = eng.tp_rank * c_loc
            out[..., s:s + c_loc] = t
            return out
    return t


def _record_shape(eng, key: str, pool) -> tuple:
    shape = list(pool.shape[1:])
    if key.startswith("ple_conv."):
        shape[0] -= ple_window_rows(eng.ecfg)
        f = _ple_shard(eng)
        if f > 1 and len(shape) >= 2:
            shape[-1] *= f
    return tuple(shape)


def _pool_state(eng, key: str, t):
    """The record's state row -> the pool's: slices a TP-stream-sharded PLE conv state to this rank's streams, then
    pads the PLE window's extra rows with zeros (a fresh request's first verify reads rows [0, Ls) at acc 0)."""
    if key.startswith("ple_conv."):
        f = _ple_shard(eng)
        if f > 1:
            c_loc = t.shape[-1] // f
            s = eng.tp_rank * c_loc
            t = t[..., s:s + c_loc].contiguous()
        w = ple_window_rows(eng.ecfg)
        if w:
            return torch.cat([t, t.new_zeros((w,) + tuple(t.shape[1:]))], 0)
    return t


def g1_windows(wins: list, convs: list, slot, perm):
    """Decode G1 (plan 46): each layer's window rows 0..2 of `slot` [1] from its imported classic conv state
    (decode_pd.g1_window_from_conv, in place; perm: decode_pd.g1_perm_of, the same for every layer)."""
    for w, c in zip(wins, convs):
        decode_pd.g1_window_from_conv(w, c, slot, perm)
    return slot + 0


def _g1_launch(eng, reg, dst):
    """After a state put into slot dst [1] (device): the G1 windows from the imported conv; None without G1."""
    pools = eng.state.pools
    wk = sorted((k for k in pools if k.startswith("gdn_win.")), key=lambda k: (_layer_order(k), k))
    if not wk:
        return None
    perm = eng.__dict__.get("_pd_g1_perm")
    if perm is None:
        L = wk[0][len("gdn_win."):]
        c, ssm = pools[f"gdn_conv.{L}"], pools[f"gdn_ssm.{L}"]
        perm = eng._pd_g1_perm = eng._h2d(decode_pd.g1_perm_of(c, ssm).to(torch.int64))
    out = reg["g1_win"]([pools[k] for k in wk], [pools["gdn_conv." + k[len("gdn_win."):]] for k in wk], dst, perm)
    _launched(eng)
    return out


def _state_slot(key: str) -> tuple[str, str, str]:
    """State pool key -> (record section, layer, field): gdn_conv.L0 -> ("gdn", "L0", "conv")."""
    kind, L = key.split(".", 1)
    sec, field = kind.split("_", 1)
    return sec, L, field


def _regions(eng, compile_fn) -> dict:
    reg = eng.__dict__.get("_pd_regions")
    if reg is None:
        reg = eng._pd_regions = {n: compile_fn(f) for n, f in (
            ("take", rows_take), ("put", rows_put),
            ("ring_take", ring_take), ("ring_put", ring_put),
            ("g1_win", g1_windows),
            ("cs_put", comp_slot_put), ("cs_fill", comp_slot_fill),
            ("take_bulk", rows_take_bulk), ("put_bulk", rows_put_bulk),
            ("put_cs_bulk", rows_put_cs_bulk), ("cs_fill_idx3", comp_slot_fill_idx3),
            ("st_take_bulk", state_take_bulk), ("st_put_bulk", state_put_bulk),
            ("ring_take_bulk", ring_take_bulk), ("ring_put_bulk", ring_put_bulk),
            ("final_put_g1_bulk", final_put_g1_bulk),
        )}
    return reg


def sync_comp_slot_from_paged(eng, r, j0: int, j1: int, *, compile_fn, wait_fn=None, chunk: int = CHUNK) -> None:
    """Populate `comp_slot[r.comp_slot, j // S]` from paged `comp[r.blocks[j] // S]` for this shard's logical blocks
    `j in [j0, j1)` via compiled fixed-chunk D2D `cs_fill` (zero host copies; no-op if `comp_slot` is off)."""
    if r.group != eng.own or not getattr(r, "comp_slot", 0):
        return
    pools = eng.state.pools
    if not _has_comp_slot(pools):
        return
    S, s = eng.kv_shards, eng.kv_shard
    own = _own_blocks(j0, j1, S, s)
    if not own:
        return
    qk = _qsa_keys(pools)
    comp_pools = [pools[k]["comp"] for k in qk]
    cs_pools = [pools[k]["comp_slot"] for k in qk]
    max_nlb = cs_pools[0].shape[1]
    local = [r.blocks[j] // S if S > 1 else r.blocks[j] for j in own]
    lbs = [j // S if S > 1 else j for j in own]
    assert lbs[-1] < max_nlb, f"sync_comp_slot_from_paged: lb {lbs[-1]} >= MAX_NLB {max_nlb}"
    reg = _regions(eng, compile_fn)
    bulk = _bulk_io(eng)
    out = None
    for ci, c in enumerate(range(0, len(local), chunk)):
        ids = local[c:c + chunk]
        lb_c = lbs[c:c + chunk]
        n = len(ids)
        pad = chunk - n
        if bulk:
            idx3 = eng._h2d(torch.tensor([ids + [0] * pad, [r.comp_slot] * n + [0] * pad, lb_c + [0] * pad],
                                         dtype=torch.int64))
            out = reg["cs_fill_idx3"](comp_pools, cs_pools, idx3)
        else:
            src_idx = eng._h2d(torch.tensor(ids + [0] * pad, dtype=torch.int64))
            dst_slot = eng._h2d(torch.tensor([r.comp_slot] * n + [0] * pad, dtype=torch.int64))
            dst_lb = eng._h2d(torch.tensor(lb_c + [0] * pad, dtype=torch.int64))
            out = reg["cs_fill"](comp_pools, cs_pools, src_idx, dst_slot, dst_lb)
        _launched(eng)
        if wait_fn is not None and ((ci + 1) % 16 == 0 or c + chunk >= len(local)):
            wait_fn(out)


def _launched(eng):
    if hasattr(eng, "launches"):  # the engine's NEFF execution count (profiled-window attribution)
        eng.launches += 1


def _gdn_total(cfg) -> dict:
    return dict(hk=getattr(cfg, "gdn_num_k_heads", 16), hv=getattr(cfg, "gdn_num_v_heads", 48),
                dk=getattr(cfg, "gdn_k_dim", 128), dv=getattr(cfg, "gdn_v_dim", 128))


def _own_blocks(j0: int, j1: int, S: int, shard: int) -> list[int]:
    return [j for j in range(j0, j1) if S == 1 or j % S == shard]


def open_positions(c1: int) -> list[int]:
    """Positions of the group open at c1 (its raw keys are needed to compress it later): [c1 // 4 * 4, c1)."""
    return list(range(c1 // RATIO * RATIO, c1))


def meta(eng, r, c0: int = 0, sampling=None) -> dict:
    """The record's meta (no device access; the same on every rank but "core")."""
    pools, S, tp = eng.state.pools, eng.kv_shards, eng.ecfg.tp
    if not 0 <= c0 <= r.seq_len:
        raise ValueError(f"export from position {c0}: request {r.rid} is at {r.seq_len}")
    qk = _qsa_keys(pools)
    sk = _state_keys(pools)
    c = pools[qk[0]] if qk else None
    own = r.group == eng.own
    return dict(
        layout_version=LAYOUT_VERSION, rid=r.rid, group=r.group, c0=c0, c1=r.seq_len, block_size=BLOCK,
        blocks=[c0 // BLOCK, -(-r.seq_len // BLOCK)], first_token=r.next_tok, drafts=list(r.drafts),
        sampling=sampling, ngram_ctx=list(r.ngram_ctx),
        tokens=list(r.tokens[c0:r.seq_len]) if len(r.tokens) >= r.seq_len else None,
        src=dict(tp=tp, kv_shards=S, world=eng.world, dp=eng.n_groups),
        model=dict(qsa_layers=[_layer_name(k) for k in qk],
                   gdn_layers=sorted({_state_slot(k)[1] for k in sk if k.startswith("gdn_")},
                                     key=lambda n: _layer_order("x." + n)),
                   ple_layers=[_state_slot(k)[1] for k in sk if k.startswith("ple_")],
                   kv_heads=(c["k"].shape[2] * (tp // S) if S > 1 else c["k"].shape[2]) if qk else 0,
                   head_dim=c["k"].shape[3] if qk else 0, idx_dim=c["comp"].shape[2] if qk else 0,
                   comp_per_block=c["comp"].shape[1] if qk else 0, ring=c["raw"].shape[1] if qk else 0,
                   gdn=_gdn_total(eng.cfg)),
        core=dict(rank=eng.rank, tp_rank=eng.tp_rank, kv_shard=eng.kv_shard,
                  kv_head=eng.tp_rank // S if S > 1 else 0) if own else None)


def export_request(eng, r, c0: int = 0, sampling=None, *, compile_fn, chunk: int = CHUNK) -> dict:
    """This core's record of request r's delta [c0, r.seq_len) (module docstring). Call it after the step that
    completed the segment; synchronous (the gathers are read back before it returns)."""
    m = meta(eng, r, c0, sampling)
    if m["core"] is None:
        return {"meta": m}
    S, s = eng.kv_shards, eng.kv_shard
    pools = eng.state.pools
    reg = _regions(eng, compile_fn)
    bulk = _bulk_io(eng)
    j0, j1 = m["blocks"]
    own = _own_blocks(j0, j1, S, s)
    local = [r.blocks[j] // S if S > 1 else r.blocks[j] for j in own]
    qk = _qsa_keys(pools)
    names = [_layer_name(k) for k in qk]
    kv_pools = [pools[k][kind] for k in qk for kind in KINDS]
    got = [[] for _ in kv_pools]
    if bulk:
        kv_plan = _pack_plan(kv_pools)
        kv_groups = [g["pools"] for g in kv_plan]
        for c in range(0, len(local), chunk):
            ids = local[c:c + chunk]
            idx = eng._h2d(torch.tensor(ids + [0] * (chunk - len(ids)), dtype=torch.int64))
            _launched(eng)
            for grp, t in zip(kv_plan, reg["take_bulk"](kv_groups, idx)):
                h = t.cpu()
                for orig_i, sl in _unpack_flat(h, grp, chunk, len(ids)):
                    got[orig_i].append(sl)
    else:
        for c in range(0, len(local), chunk):
            ids = local[c:c + chunk]
            idx = eng._h2d(torch.tensor(ids + [0] * (chunk - len(ids)), dtype=torch.int64))
            _launched(eng)
            for out, t in zip(got, reg["take"](kv_pools, idx)):
                out.append(t.cpu()[:len(ids)])
    nk = len(KINDS)
    kv = {}
    for n, L in enumerate(names):
        kv[L] = {"block_pos": torch.tensor(own, dtype=torch.int64)}
        for i, kind in enumerate(KINDS):
            p = kv_pools[nk * n + i]
            parts = got[nk * n + i]
            kv[L][kind] = torch.cat(parts) if parts else torch.empty((0,) + tuple(p.shape[1:]), dtype=p.dtype)
    # the open group's raw keys: on the core owning their block (all in block (c1 - 1) // 32)
    opos = open_positions(r.seq_len)
    open_keys = {L: {"pos": torch.empty(0, dtype=torch.int64), "src_slot": torch.empty(0, dtype=torch.int64),
                     "raw": torch.empty(0, pools[k]["raw"].shape[2], dtype=pools[k]["raw"].dtype)}
                 for L, k in zip(names, qk)}
    if opos and qk and (S == 1 or (opos[0] // BLOCK) % S == s):
        R = pools[qk[0]]["raw"].shape[1]
        lb = r.blocks[opos[0] // BLOCK] // S if S > 1 else r.blocks[opos[0] // BLOCK]
        n = len(opos)
        raw_pools = [pools[k]["raw"] for k in qk]
        pos_t = torch.tensor(opos, dtype=torch.int64)
        slot_t = torch.tensor([p % R for p in opos], dtype=torch.int64)
        if bulk:
            raw_plan = _pack_plan(raw_pools, is_ring=True)
            blk_slot = eng._h2d(torch.tensor(
                [[lb] * n + [0] * (OPEN_MAX - n), [p % R for p in opos] + list(range(n, OPEN_MAX))],
                dtype=torch.int64))
            _launched(eng)
            for grp, t in zip(raw_plan, reg["ring_take_bulk"]([g["pools"] for g in raw_plan], blk_slot)):
                h = t.cpu()
                for orig_i, sl in _unpack_flat(h, grp, OPEN_MAX, n):
                    open_keys[names[orig_i]] = {"pos": pos_t.clone(), "src_slot": slot_t.clone(), "raw": sl}
        else:
            blk = eng._h2d(torch.tensor([lb] * n + [0] * (OPEN_MAX - n), dtype=torch.int64))
            slot = eng._h2d(torch.tensor([p % R for p in opos] + list(range(n, OPEN_MAX)), dtype=torch.int64))
            _launched(eng)
            for L, t in zip(names, reg["ring_take"](raw_pools, blk, slot)):
                open_keys[L] = {"pos": pos_t.clone(), "src_slot": slot_t.clone(), "raw": t.cpu()[:n]}
    sk = _state_keys(pools)
    st_pools = [pools[k] for k in sk]
    src = eng._h2d(torch.tensor([r.slot], dtype=torch.int64))
    _launched(eng)
    rec = {"meta": m, "kv": kv, "open_keys": open_keys, "gdn": {}, "ple": {}}
    if bulk:
        st_plan = _pack_plan(st_pools)
        for grp, t in zip(st_plan, reg["st_take_bulk"]([g["pools"] for g in st_plan], src)):
            h = t.cpu()
            for orig_i, sl in _unpack_flat(h, grp, 1, 1):
                k = sk[orig_i]
                sec, L, field = _state_slot(k)
                rec[sec].setdefault(L, {})[field] = _record_state(eng, k, sl[0])
    else:
        for k, t in zip(sk, reg["take"](st_pools, src)):
            sec, L, field = _state_slot(k)
            rec[sec].setdefault(L, {})[field] = _record_state(eng, k, t.cpu()[0])
    return rec


def _check_compatible(eng, rec: dict):
    m = rec["meta"]
    if m.get("layout_version") != LAYOUT_VERSION:
        raise ValueError(f"record layout {m.get('layout_version')!r}, this engine imports {LAYOUT_VERSION!r}")
    pools, S = eng.state.pools, eng.kv_shards
    if m["src"]["tp"] != eng.ecfg.tp or m["src"]["kv_shards"] != S:
        raise ValueError(f"record layout tp {m['src']['tp']} x kv_shards {m['src']['kv_shards']}, this engine tp "
                         f"{eng.ecfg.tp} x kv_shards {S}: reshard with merge_group / split_group first")
    core = m["core"]
    if core["tp_rank"] != eng.tp_rank or core["kv_shard"] != eng.kv_shard:
        raise ValueError(f"record of TP rank {core['tp_rank']} (kv shard {core['kv_shard']}) imported on TP rank "
                         f"{eng.tp_rank} (kv shard {eng.kv_shard})")
    if [_layer_name(k) for k in _qsa_keys(pools)] != m["model"]["qsa_layers"]:
        raise ValueError(f"record QSA layers {m['model']['qsa_layers']} differ from this engine's pools")
    for L, d in rec["kv"].items():
        for kind in KINDS:
            p, t = pools[f"qsa_cache.{L}"][kind], d[kind]
            if tuple(t.shape[1:]) != tuple(p.shape[1:]) or t.dtype != p.dtype:
                raise ValueError(f"{L}.{kind}: record rows {tuple(t.shape)} {t.dtype}, pool {tuple(p.shape)} {p.dtype}")
    want = set(_state_keys(pools))
    have = {f"{sec}_{f}.{L}" for sec in ("gdn", "ple") for L, d in rec[sec].items() for f in d}
    if want != have:
        raise ValueError(f"record state {sorted(have)} differs from this engine's state pools {sorted(want)}")
    for k in want:
        sec, L, field = _state_slot(k)
        t, p = rec[sec][L][field], pools[k]
        if tuple(t.shape) != _record_shape(eng, k, p) or t.dtype != p.dtype:
            raise ValueError(f"{k}: record state {tuple(t.shape)} {t.dtype}, pool row {_record_shape(eng, k, p)} "
                             f"{p.dtype}")


def _import_book(eng, m: dict, g: int, r, rid, prefix):
    """import_request's bookkeeping (every rank): the request at c0 with blocks for [0, c1)."""
    a = eng.state.allocs[r.group if r is not None else g]
    c0, c1 = m["c0"], m["c1"]
    if r is None:
        r = a.new_request(rid, prefix)
    if r.seq_len != c0:
        raise ValueError(f"request {r.rid} is at position {r.seq_len}, the record's delta starts at {c0}")
    a.ensure_blocks(r, c1)
    a.assert_writable(r, c0, c1)
    return r


def _import_rows(eng, rec: dict, r):
    """The importing core's checks and rows: (QSA pool keys, layer names, local block ids, rows per pool kind)."""
    m = rec["meta"]
    if m["core"] is None or "kv" not in rec:
        raise ValueError(f"rank {eng.rank} of the importing group {r.group} got no core record")
    _check_compatible(eng, rec)
    S = eng.kv_shards
    j0, j1 = m["blocks"]
    qk = _qsa_keys(eng.state.pools)
    names = [_layer_name(k) for k in qk]
    own = rec["kv"][names[0]]["block_pos"].tolist() if names else []
    if own != _own_blocks(j0, j1, S, eng.kv_shard):
        raise ValueError(f"record blocks {own[:4]}... are not kv shard {eng.kv_shard}'s blocks of [{j0}, {j1})")
    local = [r.blocks[j] // S if S > 1 else r.blocks[j] for j in own]
    return qk, names, local, [rec["kv"][L][kind] for L in names for kind in KINDS]


def _import_host(r, m: dict):
    r.seq_len = m["c1"]
    if m.get("tokens") is not None:
        r.tokens.extend(m["tokens"])
    r.ngram_ctx = list(m["ngram_ctx"])
    r.next_tok = m["first_token"]
    r.drafts = list(m.get("drafts") or [])
    return r


def import_request(eng, rec: dict, *, group: int | None = None, r=None, rid=None, prefix=None, compile_fn,
                   wait_fn=None, chunk: int = CHUNK):
    """Import a record into this engine (module docstring); every rank calls it with a record of the same request
    (the importing group's cores: their own core's record; elsewhere the meta suffices). Returns the request."""
    m = rec["meta"]
    g = m["group"] if group is None else group
    r = _import_book(eng, m, g, r, rid, prefix)
    if r.group == eng.own:
        S = eng.kv_shards
        pools = eng.state.pools
        reg = _regions(eng, compile_fn)
        bulk = _bulk_io(eng)
        qk, names, local, rows = _import_rows(eng, rec, r)
        has_cs = _has_comp_slot(pools) and getattr(r, "comp_slot", 0) > 0
        cs_pools = [pools[k]["comp_slot"] for k in qk] if has_cs else []
        own_lb = ([j // S if S > 1 else j for j in rec["kv"][names[0]]["block_pos"].tolist()]
                  if (has_cs and names) else [])
        if has_cs and prefix is not None and m["c0"] > 0:
            sync_comp_slot_from_paged(eng, r, 0, m["c0"] // BLOCK, compile_fn=compile_fn, wait_fn=wait_fn, chunk=chunk)
        kv_pools = [pools[k][kind] for k in qk for kind in KINDS]
        if bulk:
            kv_plan = _pack_plan(kv_pools)
            kv_groups = [g["pools"] for g in kv_plan]
            h_kv = [torch.zeros(chunk * g["total_row_elems"], dtype=g["dtype"]) for g in kv_plan]
            hi_kv = 0
            for c in range(0, len(local), chunk):
                ids = local[c:c + chunk]
                n = len(ids)
                pad = chunk - n
                for h_flat, grp in zip(h_kv, kv_plan):
                    _pack_flat_into(h_flat, grp, rows, chunk, n, hi_kv, src_row0=c)
                hi_kv = n
                flats = [eng._h2d(h_flat) for h_flat in h_kv]
                if has_cs:
                    idx3 = eng._h2d(torch.tensor(
                        [ids + [0] * pad, [r.comp_slot] * n + [0] * pad, own_lb[c:c + n] + [0] * pad],
                        dtype=torch.int64))
                    out = reg["put_cs_bulk"](kv_groups, cs_pools, idx3, flats)
                else:
                    idx = eng._h2d(torch.tensor(ids + [0] * pad, dtype=torch.int64))
                    out = reg["put_bulk"](kv_groups, idx, flats)
                _launched(eng)
                if wait_fn is not None:
                    wait_fn(out)
        else:
            for c in range(0, len(local), chunk):
                ids = local[c:c + chunk]
                n = len(ids)
                pad = chunk - n
                idx = eng._h2d(torch.tensor(ids + [0] * pad, dtype=torch.int64))  # padding: zeros into the NULL block
                part = [eng._h2d(torch.cat([x[c:c + n], x.new_zeros((pad,) + tuple(x.shape[1:]))]) if pad else
                                 x[c:c + n].contiguous()) for x in rows]
                out = reg["put"](kv_pools, idx, part)
                _launched(eng)
                if has_cs:
                    slot_v = eng._h2d(torch.tensor([r.comp_slot] * n + [0] * pad, dtype=torch.int64))
                    lb_v = eng._h2d(torch.tensor(own_lb[c:c + n] + [0] * pad, dtype=torch.int64))
                    out = reg["cs_put"](cs_pools, slot_v, lb_v, part[2::3])
                    _launched(eng)
                if wait_fn is not None:
                    wait_fn(out)  # the staged rows stay referenced until the scatter has read them
        ok = rec["open_keys"]
        n = len(ok[names[0]]["pos"]) if names else 0
        if n:
            pos = ok[names[0]]["pos"].tolist()
            R = pools[qk[0]]["raw"].shape[1]  # the importer's ring: key p goes to slot p % R (4 -> 8: p % 8)
            lb = r.blocks[pos[0] // BLOCK] // S if S > 1 else r.blocks[pos[0] // BLOCK]
            raw_pools = [pools[k]["raw"] for k in qk]
            if bulk:
                raw_plan = _pack_plan(raw_pools, is_ring=True)
                raw_src = [ok[L]["raw"] for L in names]
                h_raw = [torch.zeros(OPEN_MAX * g["total_row_elems"], dtype=g["dtype"]) for g in raw_plan]
                for h_flat, grp in zip(h_raw, raw_plan):
                    _pack_flat_into(h_flat, grp, raw_src, OPEN_MAX, n, 0)
                blk_slot = eng._h2d(torch.tensor(
                    [[lb] * n + [0] * (OPEN_MAX - n), [p % R for p in pos] + list(range(n, OPEN_MAX))],
                    dtype=torch.int64))
                out = reg["ring_put_bulk"]([g["pools"] for g in raw_plan], blk_slot, [eng._h2d(h) for h in h_raw])
            else:
                blk = eng._h2d(torch.tensor([lb] * n + [0] * (OPEN_MAX - n), dtype=torch.int64))
                slot = eng._h2d(torch.tensor([p % R for p in pos] + list(range(n, OPEN_MAX)), dtype=torch.int64))
                raws = [eng._h2d(torch.cat([ok[L]["raw"], ok[L]["raw"].new_zeros(OPEN_MAX - n, ok[L]["raw"].shape[1])]))
                        for L in names]
                out = reg["ring_put"](raw_pools, blk, slot, raws)
            _launched(eng)
            if wait_fn is not None:
                wait_fn(out)
        sk = _state_keys(pools)
        st_pools = [pools[k] for k in sk]
        dst = eng._h2d(torch.tensor([r.slot], dtype=torch.int64))
        st_src = []
        for k in sk:
            sec, L, field = _state_slot(k)
            st_src.append(_pool_state(eng, k, rec[sec][L][field])[None].contiguous())
        if bulk:
            st_plan = _pack_plan(st_pools)
            h_st = [torch.empty(g["total_row_elems"], dtype=g["dtype"]) for g in st_plan]
            for h_flat, grp in zip(h_st, st_plan):
                _pack_flat_into(h_flat, grp, st_src, 1, 1, 0)
            out = reg["st_put_bulk"]([g["pools"] for g in st_plan], dst, [eng._h2d(h) for h in h_st])
        else:
            st = [eng._h2d(x) for x in st_src]
            out = reg["put"](st_pools, dst, st)
        _launched(eng)
        out = _g1_launch(eng, reg, dst) or out
        if wait_fn is not None:
            wait_fn(out)
    return _import_host(r, m)


# ---- the asynchronous hand-off (plan 57, FLASHNEXT_PD_ASYNC_HANDOFF): import in rounds, export in two halves
def import_chunks(c0: int, c1: int, S: int, chunk: int = CHUNK) -> int:
    """Chunk launches of one importing core under ImportStager: the same on every core of the importing group
    (ceil(blocks of the busiest KV shard / chunk); a core owning fewer launches all-NULL chunks)."""
    n = -(-c1 // BLOCK) - c0 // BLOCK
    return -(-(-(-n // S) if S > 1 else n) // chunk)


class ImportJob:
    """One request's import under ImportStager (engine-owned; the caller schedules its chunks 0 .. n_chunks - 1 and
    then its final round)."""

    __slots__ = ("r", "own", "n_chunks", "n_pre_chunks", "open", "local", "own_lb", "pre_local", "pre_lb", "rows",
                 "opos", "olb", "oraws", "state")


class ImportStager:
    """import_request split into rounds that never wait (the decode pool's async hand-off, plan 57).

    `begin` does import_request's bookkeeping and checks at once (every rank: the request has its blocks for [0, c1)
    and its host fields; nothing is written on the device). `issue(work, finals, parity)` copies the next chunks of
    the importing core's rows (and, for a request's final round, its open raw keys and state) into device staging
    buffers and launches the same put / ring_put regions as import_request on them, without waiting. The caller
    issues a round inside a decode step (after its launches, before its readback) and adds the request to its batch in
    the next step: executions retire in order, so the puts run before that step reads the request.

    Staging: allocated once here, 2 sets (parity: the step number mod 2) x `per_step` chunk buffers ([chunk, ...] of
    every QSA pool kind, and the index row) + one final buffer per set (the state rows, the open keys). A set is
    rewritten two steps after its use, when the step in between has been read back: its puts (and the copies they
    read) have run. The host sources of a set (index rows, padded chunks) are held as long.

    Bitwise: the same chunk partition, padding (zeros into the NULL block 0) and regions as import_request, so the
    pools hold the same bytes after the final round. Equal launch counts on the group's cores: every core runs
    import_chunks() chunk puts (a core whose shard owns fewer blocks runs all-NULL chunks: zeros into block 0) and, when
    c1 opens a compressed group, one ring_put (cores without the open keys: the all-padding launch), then the state put.
    With F3's comp_slot pools, each chunk's put is followed by its comp_slot put, and the chunks of a retained prefix
    (rows the decode pool already holds) fill comp_slot from the paged comp rows on the device instead.

    Bulk (EngineConfig.pd_bulk_io, `bulk`; the served deployment's pools): import_request's bulk regions instead, a
    flat [chunk x row] staging buffer per KV dtype group (and the index rows) per chunk and one flat buffer per state
    and raw-key dtype group in the final (with G1 windows the final round is one fused launch), the same bytes in the
    pools; `prefetch` packs the next round's host buffers on a HostPlane worker (HOST_PACK_SLOTS host slots) and
    `issue` packs a round itself when no prefetch of it is ready. Without it (main's): the per-tensor regions above,
    and `prefetch` does nothing.
    """

    def __init__(self, eng, per_step: int, *, compile_fn, wait_fn=None, chunk: int = CHUNK):
        self.eng, self.per_step, self.chunk, self.wait_fn = eng, per_step, chunk, wait_fn
        self.compile_fn = compile_fn
        self.bulk = _bulk_io(eng)
        pools = eng.state.pools
        self.qk = _qsa_keys(pools)
        self.names = [_layer_name(k) for k in self.qk]
        self.kv_pools = [pools[k][kind] for k in self.qk for kind in KINDS]
        self.has_cs = _has_comp_slot(pools)
        self.comp_pools = [pools[k]["comp"] for k in self.qk] if self.has_cs else []
        self.cs_pools = [pools[k]["comp_slot"] for k in self.qk] if self.has_cs else []
        self.sk = _state_keys(pools)
        self.st_pools = [pools[k] for k in self.sk]
        self.raw_pools = [pools[k]["raw"] for k in self.qk]
        self.R = self.raw_pools[0].shape[1] if self.raw_pools else 0
        self.wk = sorted((k for k in pools if k.startswith("gdn_win.")), key=lambda k: (_layer_order(k), k))
        self.has_g1 = bool(self.wk) and len({pools["gdn_conv." + k[len("gdn_win."):]].dtype for k in self.wk}) == 1
        self.win_pools = [pools[k] for k in self.wk] if self.has_g1 else []
        self.reg = _regions(eng, compile_fn)
        dev = (self.kv_pools or self.st_pools)[0].device

        def dz(shape, dtype):
            return torch.zeros(shape, dtype=dtype).to(dev)

        C = chunk
        self.sets = []
        self._plane = None
        self._plane_fin = None
        self._pref = [None] * HOST_PACK_SLOTS
        self.pack_stats = dict(prefetches=0, hits=0, misses=0, wait_s=0.0)
        if self.bulk:
            self.kv_plan = _pack_plan(self.kv_pools)
            self.kv_groups = [g["pools"] for g in self.kv_plan]
            if self.has_g1:
                conv_keys = ["gdn_conv." + k[len("gdn_win."):] for k in self.wk]
                conv_idx = [self.sk.index(k) for k in conv_keys]
                conv_set = set(conv_idx)
                conv_pools = [pools[k] for k in conv_keys]
                self.conv_plan = dict(
                    dtype=conv_pools[0].dtype,
                    pools=conv_pools,
                    indices=conv_idx,
                    row_shapes=[tuple(p.shape[1:]) for p in conv_pools],
                    row_elems=[p[0].numel() for p in conv_pools],
                    total_row_elems=sum(p[0].numel() for p in conv_pools),
                )
                other_by: dict = {}
                for i, p in enumerate(self.st_pools):
                    if i not in conv_set:
                        other_by.setdefault(p.dtype, []).append((i, p))
                self.other_st_plan = []
                for dt in sorted(other_by, key=str):
                    items = other_by[dt]
                    g_pools = [p for _, p in items]
                    self.other_st_plan.append(dict(
                        dtype=dt,
                        pools=g_pools,
                        indices=[i for i, _ in items],
                        row_shapes=[tuple(p.shape[1:]) for p in g_pools],
                        row_elems=[p[0].numel() for p in g_pools],
                        total_row_elems=sum(p[0].numel() for p in g_pools),
                    ))
                self.other_st_groups = [g["pools"] for g in self.other_st_plan]
                self.st_plan = [self.conv_plan] + self.other_st_plan
            else:
                self.conv_plan = None
                self.other_st_plan = None
                self.other_st_groups = None
                self.st_plan = _pack_plan(self.st_pools)
            self.st_groups = [g["pools"] for g in self.st_plan]
            self.raw_plan = _pack_plan(self.raw_pools, is_ring=True)
            self.raw_groups = [g["pools"] for g in self.raw_plan]
            idx_shape = (3, C) if self.has_cs else (C,)
            for _ in range(2):
                chunks = [dict(idx=dz(idx_shape, torch.int64),
                               flats=[dz((C * g["total_row_elems"],), g["dtype"]) for g in self.kv_plan])
                          for _ in range(per_step)]
                fin = dict(dst=dz((1,), torch.int64),
                           st_flats=[dz((g["total_row_elems"],), g["dtype"]) for g in self.st_plan],
                           blk_slot=dz((2, OPEN_MAX), torch.int64),
                           raw_flats=[dz((OPEN_MAX * g["total_row_elems"],), g["dtype"]) for g in self.raw_plan])
                self.sets.append(dict(chunks=chunks, fin=fin))
            self._h_kv = [[None] * per_step for _ in range(HOST_PACK_SLOTS)]
            self._h_kv_hi = [[0] * per_step for _ in range(HOST_PACK_SLOTS)]
            self._h_raw = [None] * HOST_PACK_SLOTS
            self._h_raw_hi = [0] * HOST_PACK_SLOTS
            self._h_st = [None] * HOST_PACK_SLOTS
        else:
            for _ in range(2):
                chunks = [dict(idx=dz((C,), torch.int64), rows=[dz((C,) + tuple(p.shape[1:]), p.dtype)
                                                                  for p in self.kv_pools],
                               **({"cs_slot": dz((C,), torch.int64), "cs_lb": dz((C,), torch.int64)}
                                  if self.has_cs else {})) for _ in range(per_step)]
                fin = dict(dst=dz((1,), torch.int64), st=[dz((1,) + tuple(p.shape[1:]), p.dtype) for p in self.st_pools],
                           blk=dz((OPEN_MAX,), torch.int64), slot=dz((OPEN_MAX,), torch.int64),
                           raws=[dz((OPEN_MAX, p.shape[2]), p.dtype) for p in self.raw_pools])
                self.sets.append(dict(chunks=chunks, fin=fin))
        self.pad = [[None] * per_step for _ in range(2)]  # host [C, ...] rows per pool kind; zeros past `hi`
        self.pad_hi = [[0] * per_step for _ in range(2)]
        self.hold = [[], []]
        self.last = None
        # plan 98: the host time of `issue` split (diagnostics only, no decision reads them): `last_issue` the last
        # call's, `issue_stats` cumulative. pack_wait: the HostPlane pre-pack's result wait (or the main-thread pack);
        # copy: the H2D copy_ calls into the staging set; launch: the put regions' launches
        self.last_issue = None
        self.issue_stats = dict(rounds=0, pack_wait_s=0.0, copy_s=0.0, launch_s=0.0, launches=0, bytes=0)
        self.chunk_bytes = sum(C * p[0].numel() * p.element_size() for p in self.kv_pools) + (
            24 * C if self.has_cs else 8 * C)
        self.final_bytes = (sum(p[0].numel() * p.element_size() for p in self.st_pools) + 8 * (1 + 2 * OPEN_MAX)
                            + sum(OPEN_MAX * p.shape[2] * p.element_size() for p in self.raw_pools))
        self.staging_bytes = 2 * (per_step * self.chunk_bytes + self.final_bytes)

    def begin(self, meta: dict, arrays, group: int, rid=None, prefix=None) -> ImportJob:
        """Engine.import_request's checks and bookkeeping for a new request (every rank; the importing group's cores
        with their own core's pd_record arrays). No device work."""
        eng = self.eng
        rec = record_internal(eng, meta, arrays, group=group, r=None, compile_fn=self.compile_fn)
        m = rec["meta"]
        r = _import_book(eng, m, group, None, rid, prefix)
        job = ImportJob()
        job.r, job.own = r, r.group == eng.own
        n_delta = import_chunks(m["c0"], m["c1"], eng.kv_shards, self.chunk)
        n_pre = import_chunks(0, m["c0"], eng.kv_shards, self.chunk) if (self.has_cs and m["c0"] > 0) else 0
        job.n_pre_chunks = n_pre
        job.n_chunks = n_pre + n_delta
        job.open = bool(open_positions(m["c1"]))
        job.local = job.own_lb = job.pre_local = job.pre_lb = job.rows = None
        job.opos = job.olb = job.oraws = job.state = None
        if job.own:
            S = eng.kv_shards
            _, names, job.local, job.rows = _import_rows(eng, rec, r)
            if self.has_cs:
                own_delta = rec["kv"][names[0]]["block_pos"].tolist() if names else []
                job.own_lb = [j // S if S > 1 else j for j in own_delta]
                if n_pre > 0:
                    pre_own = _own_blocks(0, m["c0"] // BLOCK, S, eng.kv_shard)
                    job.pre_local = [r.blocks[j] // S if S > 1 else r.blocks[j] for j in pre_own]
                    job.pre_lb = [j // S if S > 1 else j for j in pre_own]
                else:
                    job.pre_local, job.pre_lb = [], []
            ok = rec["open_keys"]
            job.opos = ok[names[0]]["pos"].tolist() if names else []
            if job.opos:
                j = job.opos[0] // BLOCK
                job.olb = r.blocks[j] // S if S > 1 else r.blocks[j]
            job.oraws = [ok[L]["raw"] for L in names]
            job.state = []
            for k in self.sk:
                sec, L, field = _state_slot(k)
                job.state.append(_pool_state(eng, k, rec[sec][L][field])[None])
        _import_host(r, m)
        return job

    def _padded(self, parity: int, i: int, part: list, n: int) -> list:
        """Host chunk buffers (parity, i) holding `part` (n rows each) in their leading rows, zeros after them."""
        C = self.chunk
        bufs = self.pad[parity][i]
        if bufs is None:
            bufs = self.pad[parity][i] = [torch.zeros((C,) + tuple(p.shape[1:]), dtype=p.dtype)
                                          for p in self.kv_pools]
        hi = self.pad_hi[parity][i]
        for b, x in zip(bufs, part):
            if n:
                b[:n].copy_(x)
            if hi > n:
                b[n:hi].zero_()
        self.pad_hi[parity][i] = n
        return bufs

    def _h_kv_bufs(self, hslot: int, i: int) -> list:
        bufs = self._h_kv[hslot][i]
        if bufs is None:
            C = self.chunk
            bufs = self._h_kv[hslot][i] = [torch.zeros(C * g["total_row_elems"], dtype=g["dtype"])
                                           for g in self.kv_plan]
        return bufs

    def _h_raw_bufs(self, hslot: int) -> list:
        bufs = self._h_raw[hslot]
        if bufs is None:
            bufs = self._h_raw[hslot] = [torch.zeros(OPEN_MAX * g["total_row_elems"], dtype=g["dtype"])
                                         for g in self.raw_plan]
        return bufs

    def _h_st_bufs(self, hslot: int) -> list:
        bufs = self._h_st[hslot]
        if bufs is None:
            bufs = self._h_st[hslot] = [torch.empty(g["total_row_elems"], dtype=g["dtype"]) for g in self.st_plan]
        return bufs

    @staticmethod
    def _round_key(work: list, finals: list) -> tuple:
        return (tuple((id(job), c) for job, c in work), tuple(id(job) for job in finals))

    def _ensure_plane(self) -> HostPlane:
        if self._plane is None:
            self._plane = HostPlane(name=f"pd-imp-r{getattr(self.eng, 'rank', 0)}")
            self._plane_fin = weakref.finalize(self, _close_plane, self._plane)
        return self._plane

    def _g1_perm(self):
        perm = self.eng.__dict__.get("_pd_g1_perm")
        if perm is None:
            L = self.wk[0][len("gdn_win."):]
            pools = self.eng.state.pools
            c, ssm = pools[f"gdn_conv.{L}"], pools[f"gdn_ssm.{L}"]
            cpu_perm = decode_pd.g1_perm_of(c, ssm).to(torch.int64)
            self.eng._pd_g1_perm_cpu = cpu_perm
            perm = self.eng._pd_g1_perm = self.eng._h2d(cpu_perm)
        return perm

    def _pack_round(self, hslot: int, work: list, finals: list) -> dict:
        """Pack one round's host staging tensors into host slot `hslot` (pure CPU torch ops: releases GIL, zero device
        access). Safe to run on the background HostPlane worker while the current decode step runs on NeuronCore."""
        C = self.chunk
        chunks_out = []
        for i, (job, c) in enumerate(work):
            assert job.own and 0 <= c < job.n_chunks, (job.own, c, job.n_chunks)
            if c < job.n_pre_chunks:
                ids = job.pre_local[c * C:(c + 1) * C]
                lbs = job.pre_lb[c * C:(c + 1) * C]
                n = len(ids)
                idx3 = torch.tensor(
                    [ids + [0] * (C - n), [job.r.comp_slot] * n + [0] * (C - n), lbs + [0] * (C - n)],
                    dtype=torch.int64)
                chunks_out.append((True, idx3, None))
                continue
            dc = c - job.n_pre_chunks
            ids = job.local[dc * C:(dc + 1) * C]
            n = len(ids)
            h_kv = self._h_kv_bufs(hslot, i)
            hi = self._h_kv_hi[hslot][i]
            for h_flat, grp in zip(h_kv, self.kv_plan):
                _pack_flat_into(h_flat, grp, job.rows, C, n, hi, src_row0=dc * C)
            self._h_kv_hi[hslot][i] = n
            if self.has_cs:
                lbs = job.own_lb[dc * C:(dc + 1) * C]
                idx_t = torch.tensor(
                    [ids + [0] * (C - n), [job.r.comp_slot] * n + [0] * (C - n), lbs + [0] * (C - n)],
                    dtype=torch.int64)
            else:
                idx_t = torch.tensor(ids + [0] * (C - n), dtype=torch.int64)
            chunks_out.append((False, idx_t, h_kv))
        fin_out = None
        if finals:
            job = finals[0]
            assert job.own
            r = job.r
            bs, h_raw = None, None
            if job.open or self.has_g1:
                n = len(job.opos) if job.open else 0
                bs = torch.tensor(
                    [[job.olb] * n + [0] * (OPEN_MAX - n),
                     ([p % self.R for p in job.opos] if n else []) + list(range(n, OPEN_MAX))],
                    dtype=torch.int64)
                h_raw = self._h_raw_bufs(hslot)
                hi = self._h_raw_hi[hslot]
                for h_flat, grp in zip(h_raw, self.raw_plan):
                    _pack_flat_into(h_flat, grp, job.oraws, OPEN_MAX, n, hi)
                self._h_raw_hi[hslot] = n
            dst = torch.tensor([r.slot], dtype=torch.int64)
            h_st = self._h_st_bufs(hslot)
            for h_flat, grp in zip(h_st, self.st_plan):
                _pack_flat_into(h_flat, grp, job.state, 1, 1, 0)
            fin_out = (job.open, dst, h_st, bs, h_raw)
        return dict(chunks=chunks_out, fin=fin_out)

    def prefetch(self, work: list, finals: list, hslot: int) -> None:
        """Asynchronously pack `(work, finals)` into host slot `hslot % HOST_PACK_SLOTS` on the HostPlane worker.
        No-op without bulk I/O (main's per-tensor rounds), if the round is empty, or if the exact same round is already
        queued/ready in `hslot`. Strictly waits for any prior mismatched job in `hslot` before reusing its buffers."""
        if not self.bulk or (not work and not finals):
            return
        assert len(work) <= self.per_step and len(finals) <= 1, (len(work), len(finals))
        hs = hslot % HOST_PACK_SLOTS
        key = self._round_key(work, finals)
        prev = self._pref[hs]
        if prev is not None:
            if prev[0] == key:
                return
            self._pref[hs] = None
            self._plane.result(prev[1])
        plane = self._ensure_plane()
        w_snap, f_snap = list(work), list(finals)
        pj = plane.submit(self._pack_round, hs, w_snap, f_snap, name=f"pack_s{hs}")
        self._pref[hs] = (key, pj, (w_snap, f_snap))
        self.pack_stats["prefetches"] += 1

    def flush_prefetch(self) -> None:
        """Wait for any in-flight background pack jobs (called before releasing cancelled arena extents or closing)."""
        if self._plane is None:
            return
        for hs in range(HOST_PACK_SLOTS):
            pref = self._pref[hs]
            if pref is not None:
                self._pref[hs] = None
                self._plane.result(pref[1])

    def close(self) -> None:
        """Drain background pack jobs and stop the HostPlane worker thread."""
        self.flush_prefetch()
        plane, self._plane = self._plane, None
        if self._plane_fin is not None:
            self._plane_fin.detach()
            self._plane_fin = None
        if plane is not None:
            plane.close()

    def _bulk_round(self, packed: dict, st: dict, hold: list, h2d, put, g1_launch) -> int:
        """A packed bulk round over staging set st, in `issue`'s order: per chunk its H2D copies (h2d(dst, src,
        index)) then its put (put(name, *args)), then the final's copies and puts (g1_launch(dst): the G1 window
        launch). hold: the host sources. Returns the round's payload bytes (chunk_bytes per KV chunk, final_bytes per
        final)."""
        nbytes = 0
        for i, (is_pre, idx_t, h_kv) in enumerate(packed["chunks"]):
            slot = st["chunks"][i]
            if is_pre:
                hold.append(idx_t)
                h2d(slot["idx"], idx_t, index=True)
                put("cs_fill_idx3", self.comp_pools, self.cs_pools, slot["idx"])
                continue
            hold.append(h_kv)
            for d, h_flat in zip(slot["flats"], h_kv):
                h2d(d, h_flat)
            hold.append(idx_t)
            h2d(slot["idx"], idx_t, index=True)
            if self.has_cs:
                put("put_cs_bulk", self.kv_groups, self.cs_pools, slot["idx"], slot["flats"])
            else:
                put("put_bulk", self.kv_groups, slot["idx"], slot["flats"])
            nbytes += self.chunk_bytes
        fin = st["fin"]
        if packed["fin"] is not None:
            is_open, dst, h_st, bs, h_raw = packed["fin"]
            if self.has_g1:
                hold += [dst, h_st, bs, h_raw]
                h2d(fin["dst"], dst, index=True)
                for d, h_flat in zip(fin["st_flats"], h_st):
                    h2d(d, h_flat)
                h2d(fin["blk_slot"], bs, index=True)
                for d, h_flat in zip(fin["raw_flats"], h_raw):
                    h2d(d, h_flat)
                put("final_put_g1_bulk",
                    self.conv_plan["pools"], fin["st_flats"][0],
                    self.other_st_groups, fin["st_flats"][1:],
                    self.win_pools, self._g1_perm(),
                    self.raw_groups, fin["blk_slot"], fin["raw_flats"],
                    fin["dst"])
            else:
                if is_open:
                    hold += [bs, h_raw]
                    h2d(fin["blk_slot"], bs, index=True)
                    for d, h_flat in zip(fin["raw_flats"], h_raw):
                        h2d(d, h_flat)
                    put("ring_put_bulk", self.raw_groups, fin["blk_slot"], fin["raw_flats"])
                hold += [dst, h_st]
                h2d(fin["dst"], dst, index=True)
                for d, h_flat in zip(fin["st_flats"], h_st):
                    h2d(d, h_flat)
                put("st_put_bulk", self.st_groups, fin["dst"], fin["st_flats"])
                g1_launch(fin["dst"])
            nbytes += self.final_bytes
        return nbytes

    def issue(self, work: list, finals: list, parity: int, hslot: int | None = None, *, payload: bool = True,
              launch: bool = True):
        """Launch one round on the importing core: work [(job, c)] (chunk c of job; at most per_step), then finals
        [job] (at most one: its open keys and state). No wait. Returns (the last launch's output | None, bytes).
        payload / launch: diagnostics only (bench_pd_decode's import-load attribution arms; the serving loop passes
        neither). payload False skips the round's KV / state payload copies into the staging set (the index rows
        still go: its regions write the set's previous payload into this round's blocks and slot); launch False
        skips its region launches. The host time split lands in `last_issue` / `issue_stats`."""
        assert len(work) <= self.per_step and len(finals) <= 1, (len(work), len(finals))
        assert self.bulk or (payload and launch), "payload / launch switches: bulk I/O only"
        eng, C = self.eng, self.chunk
        st = self.sets[parity]
        hold = self.hold[parity] = []  # this set's previous sources: consumed (the step in between was read back)
        out, nbytes = None, 0
        if self.bulk:
            t_in = time.perf_counter()
            n0 = getattr(eng, "launches", 0)
            tm = [0.0, 0.0]  # host seconds in the H2D copies, in the region launches
            last = [None]  # the round's last launch output (never truth-tested: a region returns a device tensor)

            def h2d(d, h, index=False):
                if payload or index:
                    t = time.perf_counter()
                    d.copy_(h)
                    tm[0] += time.perf_counter() - t

            def put(name, *args):
                if launch:
                    t = time.perf_counter()
                    last[0] = self.reg[name](*args)
                    _launched(eng)
                    tm[1] += time.perf_counter() - t

            def g1_launch(dst):
                if launch:
                    t = time.perf_counter()
                    g1 = _g1_launch(eng, self.reg, dst)
                    if g1 is not None:
                        last[0] = g1
                    tm[1] += time.perf_counter() - t

            hs = parity if hslot is None else (hslot % HOST_PACK_SLOTS)
            key = self._round_key(work, finals)
            pref = self._pref[hs]
            packed = None
            if pref is not None:
                self._pref[hs] = None
                t_w = time.perf_counter()
                val = self._plane.result(pref[1])
                self.pack_stats["wait_s"] += time.perf_counter() - t_w
                if pref[0] == key:
                    packed = val
                    self.pack_stats["hits"] += 1
                else:
                    self.pack_stats["misses"] += 1
            if packed is None and (work or finals):
                packed = self._pack_round(hs, work, finals)
            if packed is None:
                return None, 0
            t_pack = time.perf_counter() - t_in
            nbytes = self._bulk_round(packed, st, hold, h2d, put, g1_launch)
            out = last[0]
            if out is not None:
                self.last = out
            n = getattr(eng, "launches", 0) - n0
            self.last_issue = dict(pack_wait_ms=round(1e3 * t_pack, 3), copy_ms=round(1e3 * tm[0], 3),
                                   launch_ms=round(1e3 * tm[1], 3), launches=n, bytes=nbytes,
                                   ms=round(1e3 * (time.perf_counter() - t_in), 3))
            s = self.issue_stats
            s["rounds"] += 1
            s["pack_wait_s"] += t_pack
            s["copy_s"] += tm[0]
            s["launch_s"] += tm[1]
            s["launches"] += n
            s["bytes"] += nbytes
            return out, nbytes
        for i, (job, c) in enumerate(work):
            assert job.own and 0 <= c < job.n_chunks, (job.own, c, job.n_chunks)
            slot = st["chunks"][i]
            if c < job.n_pre_chunks:
                # Retained-prefix D2D gather into F3 `comp_slot` (zero host KV copy; equal launches across cores)
                ids = job.pre_local[c * C:(c + 1) * C]
                lbs = job.pre_lb[c * C:(c + 1) * C]
                n = len(ids)
                idx = torch.tensor(ids + [0] * (C - n), dtype=torch.int64)
                cs_sl = torch.tensor([job.r.comp_slot] * n + [0] * (C - n), dtype=torch.int64)
                cs_lb = torch.tensor(lbs + [0] * (C - n), dtype=torch.int64)
                hold += [idx, cs_sl, cs_lb]
                slot["idx"].copy_(idx)
                slot["cs_slot"].copy_(cs_sl)
                slot["cs_lb"].copy_(cs_lb)
                out = self.reg["cs_fill"](self.comp_pools, self.cs_pools, slot["idx"], slot["cs_slot"], slot["cs_lb"])
                _launched(eng)
                continue
            dc = c - job.n_pre_chunks
            ids = job.local[dc * C:(dc + 1) * C]
            n = len(ids)
            idx = torch.tensor(ids + [0] * (C - n), dtype=torch.int64)  # padding: zeros into the NULL block
            hold.append(idx)
            slot["idx"].copy_(idx)
            if n == C:
                src = [x[dc * C:(dc + 1) * C] for x in job.rows]
            else:  # a short chunk, or an all-NULL one (this core's shard owns fewer blocks)
                src = self._padded(parity, i, [x[dc * C:dc * C + n] for x in job.rows], n)
            hold.append(src)
            for d, x in zip(slot["rows"], src):
                d.copy_(x)
            out = self.reg["put"](self.kv_pools, slot["idx"], slot["rows"])
            _launched(eng)
            if self.has_cs:
                lbs = job.own_lb[dc * C:(dc + 1) * C]
                cs_sl = torch.tensor([job.r.comp_slot] * n + [0] * (C - n), dtype=torch.int64)
                cs_lb = torch.tensor(lbs + [0] * (C - n), dtype=torch.int64)
                hold += [cs_sl, cs_lb]
                slot["cs_slot"].copy_(cs_sl)
                slot["cs_lb"].copy_(cs_lb)
                out = self.reg["cs_put"](self.cs_pools, slot["cs_slot"], slot["cs_lb"], slot["rows"][2::3])
                _launched(eng)
            nbytes += self.chunk_bytes
        fin = st["fin"]
        for job in finals:
            assert job.own
            r = job.r
            if job.open:
                n = len(job.opos)
                blk = torch.tensor([job.olb] * n + [0] * (OPEN_MAX - n), dtype=torch.int64)
                slot = torch.tensor([p % self.R for p in job.opos] + list(range(n, OPEN_MAX)), dtype=torch.int64)
                raws = [torch.cat([x, x.new_zeros(OPEN_MAX - n, x.shape[1])]) for x in job.oraws]
                hold += [blk, slot, raws]
                fin["blk"].copy_(blk)
                fin["slot"].copy_(slot)
                for d, x in zip(fin["raws"], raws):
                    d.copy_(x)
                out = self.reg["ring_put"](self.raw_pools, fin["blk"], fin["slot"], fin["raws"])
                _launched(eng)
            dst = torch.tensor([r.slot], dtype=torch.int64)
            hold += [dst, job.state]
            fin["dst"].copy_(dst)
            for d, x in zip(fin["st"], job.state):
                d.copy_(x)
            out = self.reg["put"](self.st_pools, fin["dst"], fin["st"])
            _launched(eng)
            out = _g1_launch(eng, self.reg, fin["dst"]) or out
            nbytes += self.final_bytes
        if out is not None:
            self.last = out
        return out, nbytes

    def drain(self) -> None:
        """Complete every launch issued so far (a step without a decode step to read back)."""
        self.flush_prefetch()
        if self.last is not None and self.wait_fn is not None:
            self.wait_fn(self.last)
        self.last = None


def export_begin(eng, r, c0: int = 0, sampling=None, *, compile_fn, chunk: int = CHUNK, chunks: int | None = None,
                 host: dict | None = None) -> dict:
    """export_request's launches only (the prefill pool's async hand-off, plan 57): every gather into fresh device
    outputs, no readback; `export_finish` reads them back into export_request's record (bitwise the same). The
    request must keep its blocks and slot until export_finish returns. The index rows' host sources are held by the
    returned job (Engine._h2d's hold ends when the next step starts). chunks: launch only the first `chunks` KV
    chunks (with the state and the open keys); `export_more` launches the rest in later rounds, `export_read` reads
    a round back (its device outputs go), so at most one round's gathers are on the device.

    host (plan 96, the prefill scheduler's host-sourced exports): {"c_h": the host boundary (32-aligned, c0 <= c_h <=
    c1), "hbs": the host block ids of logical blocks [c0 // 32, c_h // 32)} of a request whose device blocks below c_h
    are bit copies of those host units (its host restore). The own blocks below c_h are not gathered: job["host_rows"]
    names their host blocks (record rows 0 .., in own-block order), which ExportPacker copies from the rank's host
    tier; the gathers cover the own blocks in [c_h // 32, j1) only (record rows from len(host_rows) on). Packer only
    (export_finish refuses such a job).

    EngineConfig.pd_bulk_io: the bulk gathers (export_request's with the field: one flat output per dtype group);
    without it main's per-tensor gathers. The same record either way."""
    m = meta(eng, r, c0, sampling)
    job = {"meta": m, "hold": []}
    if m["core"] is None:
        return job
    hold = job["hold"]

    def h2d(t):
        hold.append(t)
        return eng._h2d(t)

    S, s = eng.kv_shards, eng.kv_shard
    pools = eng.state.pools
    reg = _regions(eng, compile_fn)
    bulk = _bulk_io(eng)
    j0, j1 = m["blocks"]
    own = _own_blocks(j0, j1, S, s)
    jh, host_rows = j0, None
    if host is not None:  # plan 96: the own blocks below c_h come from the host tier (ExportPacker's host job)
        c_h, hbs = int(host["c_h"]), list(host["hbs"])
        jh = c_h // BLOCK
        if c_h % BLOCK or c0 % BLOCK or not j0 <= jh <= j1 or len(hbs) != jh - j0 \
                or c_h > r.seq_len // RATIO * RATIO:
            raise ValueError(f"host export of request {r.rid}: c0 {c0}, c_h {c_h}, c1 {r.seq_len}, {len(hbs)} host "
                             f"blocks for logical blocks [{j0}, {jh})")
        host_rows = [hbs[j - j0] for j in own if j < jh]  # no pd_record zeros there: every token and group in [c0, c1)
    local = [r.blocks[j] // S if S > 1 else r.blocks[j] for j in own if j >= jh]
    qk = _qsa_keys(pools)
    kv_pools = [pools[k][kind] for k in qk for kind in KINDS]
    kv_plan = _pack_plan(kv_pools) if bulk else None
    kv_groups = [g["pools"] for g in kv_plan] if bulk else None
    job.update(local=local, chunk=chunk, next=0, parts=[], got=[[] for _ in kv_pools], kv_pools=kv_pools,
               reg=reg, h2d=h2d, bulk=bulk, kv_plan=kv_plan, kv_groups=kv_groups, host_rows=host_rows)
    export_more(eng, job, -(-len(local) // chunk) if chunks is None else chunks)
    opos = open_positions(r.seq_len)
    ring = None
    raw_plan = None
    ring_stamp = 0
    if opos and qk and (S == 1 or (opos[0] // BLOCK) % S == s):
        R = pools[qk[0]]["raw"].shape[1]
        lb = r.blocks[opos[0] // BLOCK] // S if S > 1 else r.blocks[opos[0] // BLOCK]
        n = len(opos)
        raw_pools = [pools[k]["raw"] for k in qk]
        if bulk:
            raw_plan = _pack_plan(raw_pools, is_ring=True)
            blk_slot = h2d(torch.tensor(
                [[lb] * n + [0] * (OPEN_MAX - n), [p % R for p in opos] + list(range(n, OPEN_MAX))],
                dtype=torch.int64))
            _launched(eng)
            ring = (R, reg["ring_take_bulk"]([g["pools"] for g in raw_plan], blk_slot))
            ring_stamp = _lc.CLOCK.stamp()
        else:
            blk = h2d(torch.tensor([lb] * n + [0] * (OPEN_MAX - n), dtype=torch.int64))
            slot = h2d(torch.tensor([p % R for p in opos] + list(range(n, OPEN_MAX)), dtype=torch.int64))
            _launched(eng)
            ring = (R, reg["ring_take"](raw_pools, blk, slot))
            ring_stamp = _lc.CLOCK.stamp()
    sk = _state_keys(pools)
    st_pools = [pools[k] for k in sk]
    src = h2d(torch.tensor([r.slot], dtype=torch.int64))
    _launched(eng)
    if bulk:
        st_plan = _pack_plan(st_pools)
        state = reg["st_take_bulk"]([g["pools"] for g in st_plan], src)
    else:
        st_plan = None
        state = reg["take"](st_pools, src)
    state_stamp = _lc.CLOCK.stamp()
    job.update(eng=eng, own=own, qk=qk, kv_shapes=[(tuple(p.shape[1:]), p.dtype) for p in kv_pools],
               raw_meta=[(pools[k]["raw"].shape[2], pools[k]["raw"].dtype) for k in qk], opos=opos, ring=ring,
               raw_plan=raw_plan, ring_host=False, sk=sk, st_plan=st_plan, state=state, state_host=False,
               ring_stamp=ring_stamp, state_stamp=state_stamp)
    return job


def export_chunks_left(job: dict) -> int:
    """KV chunks of export_begin's job not launched yet (0: every gather is out; an other group's core: 0)."""
    return -(-len(job["local"]) // job["chunk"]) - job["next"] if "local" in job else 0


def export_more(eng, job: dict, k: int) -> None:
    """Launch the job's next k KV chunks (64-block gathers into fresh device outputs; no readback)."""
    if "local" not in job:
        return
    local, chunk = job["local"], job["chunk"]
    bulk = job.get("bulk", False)
    for c in range(job["next"] * chunk, min(len(local), (job["next"] + k) * chunk), chunk):
        ids = local[c:c + chunk]
        idx = job["h2d"](torch.tensor(ids + [0] * (chunk - len(ids)), dtype=torch.int64))
        _launched(eng)
        outs = job["reg"]["take_bulk"](job["kv_groups"], idx) if bulk else job["reg"]["take"](job["kv_pools"], idx)
        job["parts"].append((len(ids), outs, _lc.CLOCK.stamp()))  # plan 131: the gather's launch stamp
        job["next"] += 1


def export_read(job: dict) -> None:
    """Read the launched rounds' gathers back to the host (their device outputs go; the first round's state and open
    keys too)."""
    if "parts" not in job:
        return
    if job.get("bulk", False):
        chunk = job["chunk"]
        kv_plan = job["kv_plan"]
        for n, outs, _ in job["parts"]:
            for grp, t in zip(kv_plan, outs):
                h = t.cpu()
                for orig_i, sl in _unpack_flat(h, grp, chunk, n):
                    job["got"][orig_i].append(sl)
        job["parts"] = []
        if not job.get("state_host"):
            st_host = [None] * len(job["sk"])
            for grp, t in zip(job["st_plan"], job["state"]):
                h = t.cpu()
                for orig_i, sl in _unpack_flat(h, grp, 1, 1):
                    st_host[orig_i] = sl
            job["state"] = st_host
            job["state_host"] = True
        if job["ring"] is not None and not job.get("ring_host"):
            R, outs = job["ring"]
            raw_host = [None] * len(job["qk"])
            for grp, t in zip(job["raw_plan"], outs):
                h = t.cpu()
                for orig_i, sl in _unpack_flat(h, grp, OPEN_MAX, OPEN_MAX):
                    raw_host[orig_i] = sl
            job["ring"] = (R, raw_host)
            job["ring_host"] = True
        return
    for n, outs, _ in job["parts"]:
        for g, t in zip(job["got"], outs):
            g.append(t.cpu()[:n])
    job["parts"] = []
    job["state"] = [t.cpu() for t in job["state"]]
    if job["ring"] is not None:
        job["ring"] = (job["ring"][0], [t.cpu() for t in job["ring"][1]])


def export_finish(job: dict) -> dict:
    """Read back export_begin's gathers (every round launched): export_request's record."""
    m = job["meta"]
    if m["core"] is None:
        return {"meta": m}
    if job.get("host_rows"):
        raise ValueError("export_finish: a host-sourced export (plan 96) is read back by its ExportPacker only")
    export_more(job["eng"], job, export_chunks_left(job))  # normally none left: the caller's rounds launched them
    export_read(job)
    qk = job["qk"]
    names = [_layer_name(k) for k in qk]
    got = job["got"]
    nk = len(KINDS)
    kv = {}
    for n, L in enumerate(names):
        kv[L] = {"block_pos": torch.tensor(job["own"], dtype=torch.int64)}
        for i, kind in enumerate(KINDS):
            shape, dtype = job["kv_shapes"][nk * n + i]
            parts = got[nk * n + i]
            kv[L][kind] = torch.cat(parts) if parts else torch.empty((0,) + shape, dtype=dtype)
    open_keys = {L: {"pos": torch.empty(0, dtype=torch.int64), "src_slot": torch.empty(0, dtype=torch.int64),
                     "raw": torch.empty(0, w, dtype=dt)} for L, (w, dt) in zip(names, job["raw_meta"])}
    if job["ring"] is not None:
        R, outs = job["ring"]
        opos, n = job["opos"], len(job["opos"])
        for L, t in zip(names, outs):
            open_keys[L] = {"pos": torch.tensor(opos, dtype=torch.int64),
                            "src_slot": torch.tensor([p % R for p in opos], dtype=torch.int64), "raw": t.cpu()[:n]}
    rec = {"meta": m, "kv": kv, "open_keys": open_keys, "gdn": {}, "ple": {}}
    for k, t in zip(job["sk"], job["state"]):
        sec, L, field = _state_slot(k)
        rec[sec].setdefault(L, {})[field] = _record_state(job["eng"], k, t.cpu()[0])
    job.clear()  # the device outputs and the held sources go now
    return rec


# ---- host-side resharding (an importer with another TP / KV sharding)
def _conv_index(rank: int, tp: int, gd: dict) -> torch.Tensor:
    from merlin.serving.qwen3_8_flash_next.neuron.ops import gdn as gdn_ops

    full = 2 * gd["hk"] * gd["dk"] + gd["hv"] * gd["dv"]
    return gdn_ops.shard_conv_channels(torch.arange(full), rank, tp, gd["hk"], gd["hv"], gd["dk"], gd["dv"])


def merge_group(records: list) -> dict:
    """Every core's record of one group (kv_shards > 1) -> the logical view {"meta", "kv": {L: {"block_pos" [n], "k",
    "v": [n, 32, kv_heads, 256], "comp": [n, 8, 128]}}, "open_keys": {L: ...}, "gdn": {L: {"ssm", "conv"}} (full
    heads), "ple"} over blocks [j0, j1) (n = j1 - j0)."""
    m = records[0]["meta"]
    tp, S = m["src"]["tp"], m["src"]["kv_shards"]
    if S < 2:
        raise NotImplementedError("merge_group: the sharded KV layout (kv_shards > 1) only")
    by = {rec["meta"]["core"]["tp_rank"]: rec for rec in records}
    assert sorted(by) == list(range(tp)), sorted(by)
    j0, j1 = m["blocks"]
    n, H, gd = j1 - j0, m["model"]["kv_heads"], m["model"]["gdn"]
    kv, open_keys = {}, {}
    for L in m["model"]["qsa_layers"]:
        ref = by[0]["kv"][L]
        out = {"block_pos": torch.arange(j0, j1, dtype=torch.int64),
               "comp": torch.zeros((n,) + tuple(ref["comp"].shape[1:]), dtype=ref["comp"].dtype)}
        for kind in ("k", "v"):
            sh = ref[kind].shape
            out[kind] = torch.zeros((n, sh[1], H) + tuple(sh[3:]), dtype=ref[kind].dtype)
        seen = torch.zeros(n, H, dtype=torch.int32)
        for rec in records:
            h = rec["meta"]["core"]["kv_head"]
            d = rec["kv"][L]
            for i, j in enumerate(d["block_pos"].tolist()):
                for kind in ("k", "v"):
                    out[kind][j - j0, :, h] = d[kind][i, :, 0]
                if h == 0:
                    out["comp"][j - j0] = d["comp"][i]
                seen[j - j0, h] += 1
        assert bool((seen == 1).all()), f"{L}: blocks x KV heads not covered exactly once"
        kv[L] = out
        owners = [rec for rec in records if rec["meta"]["core"]["kv_head"] == 0 and len(rec["open_keys"][L]["pos"])]
        open_keys[L] = dict(owners[0]["open_keys"][L]) if owners else dict(by[0]["open_keys"][L])
    gdn = {}
    for L in m["model"]["gdn_layers"]:
        t0 = by[0]["gdn"][L]["conv"]
        conv = torch.zeros((2 * gd["hk"] * gd["dk"] + gd["hv"] * gd["dv"],) + tuple(t0.shape[1:]), dtype=t0.dtype)
        for t in range(tp):
            conv[_conv_index(t, tp, gd)] = by[t]["gdn"][L]["conv"]
        gdn[L] = {"conv": conv, "ssm": torch.cat([by[t]["gdn"][L]["ssm"] for t in range(tp)])}
    ple = {L: {"conv": by[0]["ple"][L]["conv"].clone()} for L in m["model"]["ple_layers"]}
    return {"meta": dict(m, core=None), "kv": kv, "open_keys": open_keys, "gdn": gdn, "ple": ple}


def split_group(logical: dict, tp: int, kv_shards: int) -> list:
    """The logical view -> the records of TP ranks 0 .. tp - 1 of a tp x kv_shards layout (kv_shards > 1, kv_heads
    = tp // kv_shards); meta.src names the new layout, meta.core the rank (rank None: the importer's)."""
    m, S = logical["meta"], kv_shards
    H, gd = m["model"]["kv_heads"], m["model"]["gdn"]
    if S < 2 or tp % S or tp // S != H:
        raise ValueError(f"split_group: tp {tp} / kv_shards {S} must give the model's {H} KV heads")
    if gd["hk"] % tp or gd["hv"] % tp:
        raise ValueError(f"split_group: tp {tp} must divide the GDN heads {gd['hk']} / {gd['hv']}")
    j0, j1 = m["blocks"]
    hv_l = gd["hv"] // tp
    out = []
    for t in range(tp):
        s, h = t % S, t // S
        own = _own_blocks(j0, j1, S, s)
        rows = torch.tensor([j - j0 for j in own], dtype=torch.int64)
        kv, open_keys = {}, {}
        for L, d in logical["kv"].items():
            kv[L] = {"block_pos": torch.tensor(own, dtype=torch.int64), "k": d["k"][rows][:, :, h:h + 1].clone(),
                     "v": d["v"][rows][:, :, h:h + 1].clone(), "comp": d["comp"][rows].clone()}
            ok = logical["open_keys"][L]
            mine = len(ok["pos"]) and (int(ok["pos"][0]) // BLOCK) % S == s
            open_keys[L] = {k: (v.clone() if mine else v[:0].clone()) for k, v in ok.items()}
        gdn = {L: {"conv": d["conv"][_conv_index(t, tp, gd)].clone(), "ssm": d["ssm"][t * hv_l:(t + 1) * hv_l].clone()}
               for L, d in logical["gdn"].items()}
        ple = {L: {"conv": d["conv"].clone()} for L, d in logical["ple"].items()}
        meta_t = dict(m, src=dict(m["src"], tp=tp, kv_shards=S), core=dict(rank=None, tp_rank=t, kv_shard=s, kv_head=h))
        out.append({"meta": meta_t, "kv": kv, "open_keys": open_keys, "gdn": gdn, "ple": ple})
    return out


# ---- plan 56's hand-off record (engine/pd_record.py, the schema both sides import; copied unchanged from 33a9680)
def _rec_layer(L: str) -> str:
    return L[1:]  # pool layer name "L3" / "Lmtp" -> record key "3" / "mtp"


def export_record(eng, r, c0: int = 0, meta: dict | None = None, *, compile_fn) -> tuple[dict, dict | None]:
    """This core's pd_record (meta, arrays) of request r's delta [c0, r.seq_len): the PD_PREFILL_4C side of the
    hand-off (`export_request`'s copies, then pd_record's names and zero conventions: k / v rows outside [c0, c1) and
    compressed groups not complete below 4 floor(c1 / 4) (or ending before c0) zeroed). Ranks outside r's group get
    (meta, None). meta: the fields the engine does not hold (session, sampling: temperature / top_k / top_p, seed).
    drafts: r.drafts ([d1] with EngineConfig.pd_mtp, whose "qsa_cache.Lmtp" pool exports as layer "mtp"; else [] and
    no "mtp" layer)."""
    from merlin.serving.qwen3_8_flash_next.neuron.engine import pd_record as PR

    return _pd_record(eng, r.rid, c0, meta, export_request(eng, r, c0, compile_fn=compile_fn))


def export_record_begin(eng, r, c0: int = 0, meta: dict | None = None, *, compile_fn, chunks: int | None = None,
                        chunk: int = CHUNK, host: dict | None = None) -> dict:
    """export_record's launches (export_begin; chunks: its first round only); export_record_finish returns the same
    (meta, arrays). host: plan 96's host-sourced span (export_begin; ExportPacker only)."""
    job = export_begin(eng, r, c0, compile_fn=compile_fn, chunk=chunk, chunks=chunks, host=host)
    return {"rid": r.rid, "c0": c0, "extra": meta, "job": job}


def export_record_finish(eng, b: dict) -> tuple[dict, dict | None]:
    return _pd_record(eng, b["rid"], b["c0"], b["extra"], export_finish(b["job"]))


def _record_meta(eng, rid: int, c0: int, meta: dict | None, m0: dict) -> dict:
    """pd_record's meta of export meta m0 (pd_export.meta) for the delta [c0, m0's c1)."""
    from merlin.serving.qwen3_8_flash_next.neuron.engine import pd_record as PR

    out = dict(version=PR.VERSION, rid=rid, session=None, c0=c0, c1=m0["c1"], y1=m0["first_token"],
               drafts=list(m0["drafts"]), ngram_ctx=list(m0["ngram_ctx"]), temperature=0.0, top_k=0, top_p=1.0,
               seed=0, tp=eng.ecfg.tp, kv_shards=eng.kv_shards, tp_rank=eng.tp_rank)
    out.update(meta or {})
    return out


def _kv_masks(jb, c0: int, c1: int) -> tuple:
    """pd_record's zero conventions over block rows jb (block positions): the token mask of k / v ([n, 32, 1, 1]: [c0,
    c1)) and the compressed-group mask of comp ([n, GPB, 1]: groups ending in [c0, 4 floor(c1 / 4)))."""
    from merlin.serving.qwen3_8_flash_next.neuron.engine import pd_record as PR

    tok = jb[:, None] * BLOCK + torch.arange(BLOCK)[None]
    tmask = ((tok >= c0) & (tok < c1)).view(len(jb), BLOCK, 1, 1)
    glast = jb[:, None] * BLOCK + torch.arange(PR.GPB)[None] * RATIO + RATIO - 1
    gmask = ((glast >= c0) & (glast < c1 // RATIO * RATIO)).view(len(jb), PR.GPB, 1)
    return tmask, gmask


def _pd_record(eng, rid: int, c0: int, meta: dict | None, rec: dict) -> tuple[dict, dict | None]:
    m0 = rec["meta"]
    c1 = m0["c1"]
    out = _record_meta(eng, rid, c0, meta, m0)
    if m0["core"] is None:
        return out, None
    arrays = {}
    for L, d in rec["kv"].items():
        jb = d["block_pos"]
        tmask, gmask = _kv_masks(jb, c0, c1)
        n = _rec_layer(L)
        arrays[f"kv.{n}.blocks"] = jb.clone()
        arrays[f"kv.{n}.k"] = torch.where(tmask, d["k"], torch.zeros_like(d["k"]))
        arrays[f"kv.{n}.v"] = torch.where(tmask, d["v"], torch.zeros_like(d["v"]))
        arrays[f"kv.{n}.comp"] = torch.where(gmask, d["comp"], torch.zeros_like(d["comp"]))
        arrays[f"raw.{n}.pos"] = rec["open_keys"][L]["pos"].clone()
        arrays[f"raw.{n}.keys"] = rec["open_keys"][L]["raw"].clone()
    for sec in ("gdn", "ple"):
        for L, d in rec[sec].items():
            for field, t in d.items():
                arrays[f"{sec}.{_rec_layer(L)}.{field}"] = t
    return out, arrays


# ---- plan 96: the host-sourced rows of an export (ExportPacker's host job)
def _host_unit_cols(h, kv_pools: list) -> list:
    """(byte offset, bytes) of each record KV pool's block inside a host unit, in kv_pools' (the record's) order. A
    unit is HostKV's: its dtype groups (sorted by str(dtype)) back to back, each group the engine's pools in their
    order; the record's pools are matched to them by identity (the same tensors), so any mismatch raises."""
    at, off = {}, 0
    for g in h.kv_groups:
        for p in g:
            w = p[0].numel() * p.element_size()
            at[id(p)] = (off, w, p)
            off += w
    if off != h.unit_bytes:
        raise ValueError(f"host unit of {h.unit_bytes} B, its pools sum to {off} B")
    out = []
    for i, p in enumerate(kv_pools):
        hit = at.get(id(p))
        if hit is None or hit[2] is not p:
            raise ValueError(f"record KV pool {i} ({p.dtype} {tuple(p.shape)}) is not one of the host tier's pools")
        out.append(hit[:2])
    return out


def decodes_kv(h) -> bool:
    """The host tier decodes KV records on reads (the export host job then reads one block per call, on its own
    thread): plan 71's CodedStore (EngineConfig.host_codec) coding KV records."""
    c = getattr(h, "codec", None)
    return c is not None and bool(getattr(c, "code_kv", False))


def host_slice_rows(h, src, n: int, buf, coded_one: bool) -> None:
    """A slice's host units (a HostKV.restore_src of n blocks) into buf's leading n rows: HostKV.rows_from, or with
    coded_one one block per call (a coded tier then decodes on the calling thread only: CodedStore.get_rows hands
    several missing blocks to its shared inline pool, the restores')."""
    if not coded_one:
        h.rows_from(src, buf, n)
        return
    for i in range(n):
        h.rows_from(src[i:i + 1], buf[i:i + 1], 1)


@reads_host_units
def _host_rows_job(h, srcs: list, cols: list, out, stop: list, coded_one: bool, stage: list):
    """ExportPacker's host job (on its HostPlane's thread, or inline): per slice (row0, n, restore_src) the units into
    the staging buffer, then each record KV array's columns into its rows [row0, row0 + n) of the extent. Stops
    between slices once stop[0] is set. Returns (bytes written, seconds, slices)."""
    t0 = time.perf_counter()
    C = max(n for _, n, _ in srcs)
    buf = stage[0]
    if buf is None or buf.shape[0] < C or buf.shape[1] != h.unit_bytes:
        buf = stage[0] = torch.empty((C, h.unit_bytes), dtype=torch.uint8)
    nbytes = slices = 0
    for row0, n, src in srcs:
        if stop[0]:
            break
        host_slice_rows(h, src, n, buf, coded_one)
        for uoff, w, pos, rb in cols:
            p = pos + row0 * rb
            out[p:p + n * rb].view(n, rb).copy_(buf[:n, uoff:uoff + w])
            nbytes += n * w
        slices += 1
    return nbytes, time.perf_counter() - t0, slices


class ExportPacker:
    """export_record_begin's record read back item by item straight into its wire extent (plan 57's export2: the
    async export's readback in time-boxed pieces between the step's region launches, no torch.cat, no record dict).

    Work items in launch order: the first round's state rows and open-group raw keys, then every launched KV chunk's
    39 tensors (13 QSA layers x k / v / comp, ~1 MB each). `piece(budget_s)` reads items (`.cpu()`, pd_record's zero
    conventions on the chunk's rows, a copy into the array's rows at its pd_wire offset) until the budget is spent,
    at least one; True while launched items remain. Each item's device output goes as it is read. `finish()` launches
    any chunk left (normally none), reads the rest and writes the header last (magic last: pd_wire.write_header);
    returns the record's bytes. The bytes equal pd_wire.pack of export_record_finish's (meta, arrays): the same
    arrays at the same offsets, the same header (alignment padding untouched, as pack). A rank outside the request's
    group: no extent work (finish returns None).

    Bulk (`bulk`: export_begin's bulk gathers, EngineConfig.pd_bulk_io; the served deployment's pools): one flat item
    per dtype group instead, the first round's state (2 items, 1 when its dtypes are uniform) and open-group raw keys
    (1), then every launched KV chunk (1 per KV dtype group), each read into a reused host buffer and then each
    array's rows into the extent; a finite budget reads one item per call (one 64-block chunk or a state group, <= ~1.5
    ms), so a between hook never bursts. The same record bytes.

    export2's final form (plan 57 Job E): every queued item carries the caller's `tick` of its launch (the begin's
    for the state and open keys, `queue(tick)` after each export_more), and piece(budget_s, upto) reads only items
    launched at a tick <= upto: the caller passes the last tick whose launches a waited region follows, so a read never
    waits behind the step's queued regions. copy_into: a KV item is copied straight from its device output into the
    extent (`dst.copy_(t)`: no host intermediate) instead of `.cpu()` then a copy (no effect on a bulk item: it is
    read into a host buffer first).

    Plan 96 (a job with host_rows, export_begin's `host`): KV rows [0, n_host) are the host tier's units of the own
    blocks below c_h, copied by a HOST JOB started here on `host_plane` (a HostPlane of its own: never the restore
    stager's): per slice of up to `eng.host.chunk` rows, the units into a staging buffer (HostKV.rows_from, from
    sources HostKV.restore_src resolved here, on the calling thread; a coded tier (EngineConfig.host_codec) decodes
    them one block per call on the job's thread, never on the codec's shared inline pool), then each record KV
    array's columns of the unit into its rows (39 copies). No pd_record zeros apply to those rows (c0 and c_h are
    32-aligned, c_h <= c1). The device items fill rows [n_host, n_own). `host_busy` / `host_join` / `host_cancel`;
    `finish` joins the host job before the row check and the header. The caller keeps the host entries (HostTier
    export holds) and the extent until the job is joined. Without a host_plane the job runs here, synchronously."""

    # export_begin's layout, set per export (__init__): True when every item is one bulk gather (a finite piece then
    # reads one and the prefill scheduler's _xread ends its between hook after it), False for main's per-tensor items
    bulk = False

    def __init__(self, eng, b: dict, buf, offset: int, cap: int, geom: dict, tick: int = 0, copy_into: bool = False,
                 host_plane: HostPlane | None = None, host_stage: list | None = None):
        from merlin.serving.qwen3_8_flash_next.neuron.engine import pd_wire

        self.eng, self.b, self.job = eng, b, b["job"]
        m0 = self.job["meta"]
        self.meta = _record_meta(eng, b["rid"], b["c0"], b["extra"], m0)
        self.items = collections.deque()  # (kind, key, tensor, extra, tick, launch stamp) in launch order
        self.stats = dict(items=0, pieces=0, read_s=0.0, max_piece_s=0.0, bytes=0)
        self.total = None
        self.copy_into = copy_into
        # plan 96: the host job (its rows, bytes, worker seconds and the waits for it), None without host rows
        self.n_host, self.hjob, self.hplane, self._hstop = 0, None, None, None
        self.hstats = dict(rows=0, bytes=0, busy_s=0.0, wait_s=0.0, waits=0, slices=0)
        self.bulk = bool(self.job.get("bulk", False))
        if m0["core"] is None:
            return
        c0, c1 = b["c0"], m0["c1"]
        specs = pd_wire.array_specs(geom, c0, c1, eng.tp_rank)
        self.table, total = pd_wire.layout(specs)
        if total > cap:
            raise ValueError(f"record of {total} bytes does not fit its {cap}-byte arena extent")
        self.head = pd_wire.header_bytes(self.meta, self.table)
        self.total = total
        self.out = torch.frombuffer(buf, dtype=torch.uint8, count=total, offset=offset)
        self.at = {name: (pos, nb, dt, tuple(shape)) for name, dt, shape, pos, nb in self.table}
        self.c0, self.c1 = c0, c1
        job = self.job
        self.names = [_rec_layer(_layer_name(k)) for k in job["qk"]]
        self.own = torch.tensor(job["own"], dtype=torch.int64)
        self.own_l = list(job["own"])
        self.rows = {}  # kv array name -> rows written
        for n in self.names:
            self._write(f"kv.{n}.blocks", 0, self.own, full=True)
        if job["ring"] is not None:  # the open group's raw keys (this core owns their block): positions now, keys read
            R, outs = job["ring"]
            opos = job["opos"]
            pos_t = torch.tensor(opos, dtype=torch.int64)
            for n in self.names:
                self._write(f"raw.{n}.pos", 0, pos_t, full=True)
            rst = job.get("ring_stamp", 0)
            if self.bulk:
                for grp, t in zip(job["raw_plan"], outs):
                    self.items.append(("raw", grp, t, len(opos), tick, rst))
            else:
                for n, t in zip(self.names, outs):
                    self.items.append(("raw", n, t, len(opos), tick, rst))
            job["ring"] = (R, None)
        sst = job.get("state_stamp", 0)
        if self.bulk:
            for grp, t in zip(job["st_plan"], job["state"]):
                self.items.append(("state", grp, t, None, tick, sst))
        else:
            for k, t in zip(job["sk"], job["state"]):
                self.items.append(("state", k, t, None, tick, sst))
        job["state"] = []
        hrows = job.get("host_rows") or []
        self.n_host = len(hrows)
        self.row0 = self.n_host  # KV rows of the chunks queued so far (after plan 96's host rows)
        self.tick = tick
        self._take_parts()
        if self.n_host:
            self._host_start(hrows, host_plane, host_stage)

    # ---- plan 96: the host-sourced rows
    def _host_start(self, hbs: list, plane, stage) -> None:
        from merlin.serving.qwen3_8_flash_next.neuron.engine.pd_wire import _dtype_name

        h = self.eng.host
        cols = []
        pools = self.job["kv_pools"]
        units = _host_unit_cols(h, pools)
        nk = len(KINDS)
        for i, (uoff, w) in enumerate(units):
            name = f"kv.{self.names[i // nk]}.{KINDS[i % nk]}"
            pos, nb, dt, shape = self.at[name]
            rb = nb // shape[0] if shape[0] else 0
            if rb != w or shape[0] < self.n_host or dt != _dtype_name(pools[i].dtype):
                raise ValueError(f"{name}: record rows of {rb} B {dt} x {shape[0]}, host unit columns of {w} B "
                                 f"{_dtype_name(pools[i].dtype)} ({self.n_host} host rows)")
            cols.append((uoff, w, pos, rb))
        C = int(h.chunk)
        if getattr(h, "defer_on", False):  # plan 126: a queued or unfinished spill of these rows (never expected: the
            # request's restore read them, after their puts) launches and is put before this job reads them
            h.fence_read(hbs, put=True)
        srcs = [(i, min(C, self.n_host - i), h.restore_src(hbs[i:i + C])) for i in range(0, self.n_host, C)]
        coded_one = decodes_kv(h)
        self._hstop = [False]
        if stage is None:
            stage = [None]
        args = (h, srcs, cols, self.out, self._hstop, coded_one, stage)
        if plane is None:
            self._host_done(_host_rows_job(*args))
            return
        self.hplane = plane
        self.hjob = plane.submit(_host_rows_job, *args, name=f"export host rows ({self.n_host} rows, request "
                                                             f"{self.b['rid']})")

    def _host_done(self, value) -> None:
        nbytes, busy, slices = value
        st = self.hstats
        st["rows"] += self.n_host
        st["bytes"] += nbytes
        st["busy_s"] += busy
        st["slices"] += slices
        for name in self.at:
            if name.startswith("kv.") and not name.endswith(".blocks"):
                self.rows[name] = self.rows.get(name, 0) + self.n_host

    def host_busy(self) -> bool:
        """The host job is still running (or queued)."""
        return self.hjob is not None and not self.hjob.done

    def host_join(self) -> float:
        """Wait for the host job (a worker failure raises HostPlaneError here); the seconds waited."""
        j = self.hjob
        if j is None:
            return 0.0
        t0 = time.perf_counter()
        waited = not j.done
        value = self.hplane.result(j)
        self.hjob = None
        self._host_done(value)
        d = time.perf_counter() - t0
        if waited:
            self.hstats["wait_s"] += d
            self.hstats["waits"] += 1
        return d if waited else 0.0

    def host_cancel(self) -> None:
        """An export dropped (its request cancelled): stop the host job at its next slice and wait for it, so nothing
        writes the extent after this returns (its error, if any, is dropped with the export)."""
        if self._hstop is not None:
            self._hstop[0] = True
        j = self.hjob
        if j is not None:
            try:
                self.hplane.result(j)
            except Exception:  # noqa: BLE001 - the export is gone; a failed worker shows at its next job
                pass
            self.hjob = None

    def queue(self, tick: int) -> None:
        """Queue the KV chunks export_more launched since the last call, launched at `tick`."""
        self.tick = tick
        if self.total is not None:
            self._take_parts()

    def _take_parts(self) -> None:
        """Queue the KV chunks launched since the last call (export_more appends to the job's parts) at self.tick."""
        job = self.job
        if self.bulk:
            kv_plan = job["kv_plan"]
            for n, outs, st in job["parts"]:
                for grp, t in zip(kv_plan, outs):
                    self.items.append(("kv", grp, t, (self.row0, n), self.tick, st))
                self.row0 += n
            job["parts"] = []
            return
        nk = len(KINDS)
        for n, outs, st in job["parts"]:
            for i, t in enumerate(outs):
                self.items.append(("kv", (self.names[i // nk], KINDS[i % nk]), t, (self.row0, n), self.tick, st))
            self.row0 += n
        job["parts"] = []

    def _write(self, name: str, row0: int, x, full: bool = False) -> None:
        """x's bytes at rows [row0, row0 + len(x)) of the record's array `name` (full: x is the whole array)."""
        from merlin.serving.qwen3_8_flash_next.neuron.engine.pd_wire import _dtype_name

        pos, nb, dt, shape = self.at[name]
        if _dtype_name(x.dtype) != dt or (tuple(x.shape) != shape if full else tuple(x.shape[1:]) != shape[1:]):
            raise ValueError(f"{name}: record rows {_dtype_name(x.dtype)} {tuple(x.shape)}, geometry {dt} {shape}")
        n = x.numel() * x.element_size()
        if n == 0:
            return
        row_b = nb // shape[0] if shape and shape[0] else nb
        p = pos + row0 * row_b
        if p + n > pos + nb:
            raise ValueError(f"{name}: rows [{row0}, {row0 + x.shape[0]}) past the geometry's {shape[0]}")
        self.out[p:p + n].copy_(x.contiguous().reshape(-1).view(torch.uint8))

    def _edge(self, row0: int, rows: int) -> tuple[bool, bool]:
        """Whether rows [row0, row0 + rows) of the own blocks hold a token (k / v) or a compressed group (comp) that
        pd_record zeroes: only the chunks at the delta's ends do (own is ascending)."""
        from merlin.serving.qwen3_8_flash_next.neuron.engine import pd_record as PR

        j0, j1 = self.own_l[row0], self.own_l[row0 + rows - 1]
        tok = j0 * BLOCK < self.c0 or (j1 + 1) * BLOCK > self.c1
        grp = j0 * BLOCK + RATIO - 1 < self.c0 or j1 * BLOCK + (PR.GPB - 1) * RATIO + RATIO - 1 >= self.c1 // RATIO * RATIO
        return tok, grp

    def _rows_view(self, name: str, row0: int, rows: int, like: torch.Tensor) -> torch.Tensor:
        """The extent's rows [row0, row0 + rows) of array `name` as a host tensor of like's dtype and row shape."""
        from merlin.serving.qwen3_8_flash_next.neuron.engine.pd_wire import _dtype_name

        pos, nb, dt, shape = self.at[name]
        if _dtype_name(like.dtype) != dt or tuple(like.shape[1:]) != shape[1:]:
            raise ValueError(f"{name}: record rows {_dtype_name(like.dtype)} {tuple(like.shape)}, geometry {dt} {shape}")
        row_b = nb // shape[0]
        if row0 + rows > shape[0]:
            raise ValueError(f"{name}: rows [{row0}, {row0 + rows}) past the geometry's {shape[0]}")
        p = pos + row0 * row_b
        return self.out[p:p + rows * row_b].view(like.dtype).view(rows, *like.shape[1:])

    def _item(self) -> None:
        kind, key, t, extra, _, _ = self.items.popleft()
        if self.bulk:
            grp = key
            h = _get_hbuf(self.eng, kind, tuple(t.shape), t.dtype)
            try:
                h.copy_(t)
                if kind == "kv":
                    row0, rows = extra
                    N = self.job["chunk"]
                    nk = len(KINDS)
                    tok, grp_edge = self._edge(row0, rows)
                    tmask = gmask = None
                    if tok or grp_edge:
                        tmask, gmask = _kv_masks(self.own[row0:row0 + rows], self.c0, self.c1)
                    off = 0
                    for orig_i, sh, w in zip(grp["indices"], grp["row_shapes"], grp["row_elems"]):
                        ln, k = self.names[orig_i // nk], KINDS[orig_i % nk]
                        name = f"kv.{ln}.{k}"
                        x = h[off:off + rows * w].view((rows,) + sh)
                        self._write(name, row0, x)
                        self.stats["bytes"] += x.numel() * x.element_size()
                        if grp_edge if k == "comp" else tok:
                            m = gmask if k == "comp" else tmask
                            pos = self.at[name][0] + row0 * (w * x.element_size())
                            dst = self.out[pos:pos + x.numel() * x.element_size()].view(rows, m.shape[1], -1)
                            dst.masked_fill_(~m.view(rows, m.shape[1], 1), 0)
                        self.rows[name] = self.rows.get(name, 0) + rows
                        off += N * w
                elif kind == "raw":
                    n = extra
                    off = 0
                    for orig_i, sh, w in zip(grp["indices"], grp["row_shapes"], grp["row_elems"]):
                        x = h[off:off + n * w].view((n,) + sh)
                        self._write(f"raw.{self.names[orig_i]}.keys", 0, x, full=True)
                        self.stats["bytes"] += x.numel() * x.element_size()
                        off += OPEN_MAX * w
                else:
                    sk = self.job["sk"]
                    off = 0
                    for orig_i, sh, w in zip(grp["indices"], grp["row_shapes"], grp["row_elems"]):
                        sk_key = sk[orig_i]
                        sec, L, field = _state_slot(sk_key)
                        x = _record_state(self.eng, sk_key, h[off:off + w].view(sh))
                        self._write(f"{sec}.{_rec_layer(L)}.{field}", 0, x, full=True)
                        self.stats["bytes"] += x.numel() * x.element_size()
                        off += w
            finally:
                _put_hbuf(self.eng, kind, h)
            self.stats["items"] += 1
            return
        if kind == "kv":
            (n, k), (row0, rows) = key, extra
            name = f"kv.{n}.{k}"
            if self.copy_into:  # the device output straight into the extent's rows
                self._rows_view(name, row0, rows, t).copy_(t[:rows])
                x = t[:rows]
            else:
                x = t.cpu()[:rows]
                self._write(name, row0, x)  # one copy into the extent; pd_record's zeros on the edge rows in place
            self.stats["bytes"] += x.numel() * x.element_size()
            tok, grp = self._edge(row0, rows)
            if grp if k == "comp" else tok:
                tmask, gmask = _kv_masks(self.own[row0:row0 + rows], self.c0, self.c1)
                m = gmask if k == "comp" else tmask
                pos = self.at[name][0] + row0 * (x[0].numel() * x.element_size())
                dst = self.out[pos:pos + x.numel() * x.element_size()].view(rows, m.shape[1], -1)
                dst.masked_fill_(~m.view(rows, m.shape[1], 1), 0)  # all-zero bytes: torch.where's +0.0
            self.rows[name] = self.rows.get(name, 0) + rows
        elif kind == "raw":
            self._write(f"raw.{key}.keys", 0, t.cpu()[:extra], full=True)
        else:
            sec, L, field = _state_slot(key)
            self._write(f"{sec}.{_rec_layer(L)}.{field}", 0, _record_state(self.eng, key, t.cpu()[0]), full=True)
        self.stats["items"] += 1

    def pending(self) -> int:
        """Launched items not read yet."""
        if self.total is not None:
            self._take_parts()
        return len(self.items)

    def ready(self, upto: float = float("inf")) -> bool:
        """Whether an item launched at a tick <= upto waits to be read."""
        if self.total is None:
            return False
        self._take_parts()
        return bool(self.items) and self.items[0][4] <= upto

    def piece(self, budget_s: float, upto: float = float("inf")) -> bool:
        """Read launched items (those launched at a tick <= upto) for up to budget_s, at least one when one is
        ready; True while launched items remain (ready or not). In bulk mode, finite-budget calls read at most one
        bulk item (one full 64-block chunk or state group, <= ~1.5 ms) so a between() hook never bursts."""
        if self.total is None:
            return False
        self._take_parts()
        if not self.items or self.items[0][4] > upto:
            return bool(self.items)
        t0 = time.perf_counter()
        self._item()
        if not (self.bulk and budget_s < float("inf")):
            while self.items and self.items[0][4] <= upto and time.perf_counter() - t0 < budget_s:
                self._item()
        d = time.perf_counter() - t0
        st = self.stats
        st["pieces"] += 1
        st["read_s"] += d
        st["max_piece_s"] = max(st["max_piece_s"], d)
        return bool(self.items)

    def finish(self) -> int | None:
        """Launch and read whatever is left, write the header: the record's bytes (None: not this group's rank)."""
        if self.total is None:
            self.job.clear()
            return None
        job = self.job
        export_more(job["eng"], job, export_chunks_left(job))  # normally none left: the caller's rounds launched them
        while self.piece(float("inf")):
            pass
        self.host_join()  # plan 96: the host rows (normally done: the caller finishes once host_busy() is False)
        for name, _, shape, _, _ in self.table:
            if name.startswith("kv.") and not name.endswith(".blocks") and self.rows.get(name, 0) != shape[0]:
                raise ValueError(f"{name}: {self.rows.get(name, 0)} rows exported, the geometry's {shape[0]}")
        from merlin.serving.qwen3_8_flash_next.neuron.engine import pd_wire

        pd_wire.write_header(self.out, self.head, self.total)
        job.clear()  # the held sources go now
        return self.total


def record_layers(eng) -> dict:
    """pd_record.check's layer arguments for this engine's pools (attn_layers, gdn_layers, ple_layers, mtp)."""
    pools = eng.state.pools
    qk = [_rec_layer(_layer_name(k)) for k in _qsa_keys(pools)]
    sk = [_state_slot(k) for k in _state_keys(pools)]
    return dict(attn_layers=[L for L in qk if L != "mtp"], mtp="mtp" in qk,
                gdn_layers=sorted({_rec_layer(L) for s, L, _ in sk if s == "gdn"}, key=int),
                ple_layers=sorted({_rec_layer(L) for s, L, _ in sk if s == "ple"}, key=int))


def import_record(eng, meta: dict, arrays: dict | None, *, group: int, r=None, rid=None, prefix=None, compile_fn,
                  wait_fn=None):
    """A pd_record into this engine (every rank of the importing engine calls it; `group`: the importing DP group;
    the group's cores pass their own core's arrays). The record's zeroed rows below c0 in a partial first block are
    merged owner-only with the rows this engine already holds there (a later delta of an imported request)."""
    rec = record_internal(eng, meta, arrays, group=group, r=r, compile_fn=compile_fn)
    return import_request(eng, rec, group=group, r=r, rid=rid, prefix=prefix, compile_fn=compile_fn, wait_fn=wait_fn)


def record_internal(eng, meta: dict, arrays: dict | None, *, group: int, r=None, compile_fn) -> dict:
    """A pd_record (meta, arrays) as this module's internal record (import_record's conversion)."""
    pools, S = eng.state.pools, eng.kv_shards
    qk = _qsa_keys(pools)
    c0, c1 = int(meta["c0"]), int(meta["c1"])
    own = (r.group if r is not None else group) == eng.own
    model = dict(qsa_layers=[_layer_name(k) for k in qk])
    m = dict(layout_version=LAYOUT_VERSION, rid=meta["rid"], group=group, c0=c0, c1=c1,
             blocks=[c0 // BLOCK, -(-c1 // BLOCK)], first_token=meta["y1"], drafts=list(meta["drafts"]),
             ngram_ctx=list(meta["ngram_ctx"]), tokens=None, src=dict(tp=meta["tp"], kv_shards=meta["kv_shards"]),
             model=model, core=dict(tp_rank=meta["tp_rank"], kv_shard=meta["tp_rank"] % meta["kv_shards"])
             if own and arrays is not None else None)
    rec = {"meta": m}
    if m["core"] is not None:
        kv, ok = {}, {}
        for k in qk:
            L = _layer_name(k)
            n = _rec_layer(L)
            kv[L] = {"block_pos": arrays[f"kv.{n}.blocks"], "k": arrays[f"kv.{n}.k"], "v": arrays[f"kv.{n}.v"],
                     "comp": arrays[f"kv.{n}.comp"]}
            pos = arrays[f"raw.{n}.pos"]
            ok[L] = {"pos": pos, "src_slot": pos % 4, "raw": arrays[f"raw.{n}.keys"]}
        jb = kv[_layer_name(qk[0])]["block_pos"].tolist() if qk else []
        if c0 % BLOCK and jb and jb[0] == c0 // BLOCK and r is not None:  # merge the partial first block
            reg = _regions(eng, compile_fn)
            loc = r.blocks[jb[0]] // S if S > 1 else r.blocks[jb[0]]
            idx = eng._h2d(torch.tensor([loc], dtype=torch.int64))
            _launched(eng)
            cur = [t.cpu()[0] for t in reg["take"]([pools[k][kind] for k in qk for kind in KINDS], idx)]
            keep_t = torch.arange(BLOCK) < c0 % BLOCK
            keep_g = torch.arange(len(cur[2])) * RATIO + RATIO - 1 + jb[0] * BLOCK < c0
            for i, k in enumerate(qk):
                d = kv[_layer_name(k)]
                for j, kind in enumerate(KINDS):
                    t = d[kind].clone()
                    keep = keep_g if kind == "comp" else keep_t
                    t[0][keep] = cur[len(KINDS) * i + j][keep]
                    d[kind] = t
        rec.update(kv=kv, open_keys=ok, gdn={}, ple={})
        for name, t in arrays.items():
            sec, L, field = name.split(".")
            if sec in ("gdn", "ple"):
                rec[sec].setdefault(f"L{L}", {})[field] = t
    return rec
