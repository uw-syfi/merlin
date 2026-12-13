"""The KV / state hand-off record of the disaggregated P/D layout (plan 56, Phase 3): one request's delta [c0, c1) from a
PD_PREFILL_4C core to the PD_DECODE_8C core of the same TP rank t (KV head t // 2, shard t % 2 on both sides: no KV
re-layout). Format-neutral: a flat {name: array} dict (any array with .shape / .dtype: torch tensors, numpy arrays;
saved as safetensors, sent over a socket, or copied device to device) plus a JSON-able `meta` dict. Both sides import
this module (no torch at import); engine/decode_pd.py `export_request` / `import_request` read and write it from the
engine's pools.

Per request and per core:
  meta (`META_KEYS`): rid, session, c0, c1 (the delta: tokens [c0, c1) whose KV and state the record carries; c0 = 0,
       or the depth of a prefix the decode side already holds: a partial first block merges owner-only), y1 (the
       prefill head's first token = the pending input token of the first verify step), drafts [d1 .. dk] (MTP drafts
       for that step), ngram_ctx (the last ngram_size - 1 tokens of [0, c1): the PLE n-gram context), temperature /
       top_k / top_p, seed, the producing core's (tp, kv_shards, tp_rank) and the record's `version`.
  KV, for each of the 13 QSA layers (`kv_layers`: the 12 QSA layers of the main stack and "mtp", the MTP layer):
       kv.<L>.blocks  [nb] int64       the LOGICAL block ids j of [c0, c1) this core owns (j % kv_shards == shard),
                                       ascending; block j holds positions [32 j, 32 j + 32)
       kv.<L>.k       [nb, 32, 1, 256] bf16    the core's k rows of those blocks (positions >= c1 are zero)
       kv.<L>.v       [nb, 32, 1, 256] bf16
       kv.<L>.comp    [nb, 8, 128]     bf16    compressed indexer keys of the block's 8 groups (complete groups below
                                               4 floor(c1 / 4) only; the rest zero)
       raw.<L>.pos    [n] int64        n <= 3: the open group's positions 4 floor(c1 / 4) <= p < c1 owned by this
                                       core (keyed by position: the prefill ring holds them at p % 4, the decode
                                       ring at p % 8)
       raw.<L>.keys   [n, 128] bf16    their raw indexer keys
  GDN, for each of the 36 GDN layers (`gdn_layers`), the core's TP slice in the engine's standard slot layout:
       gdn.<L>.conv   the conv taps of the request's slot (EngineConfig.gdn_conv_dtype: fp32 in both profiles)
       gdn.<L>.ssm    [12, 128, 128] fp32 (heads of this core, d_k, d_v)
  PLE: ple.<L>.conv   the PLE conv state of the slot (the PLE layer).

Bytes: ~7 KB per delta token per core (13 layers x (k + v 1,024 B + comp 64 B) per token of its KV head, half the
tokens per core), plus ~29 MB of state per core (ssm 28.3 MB); a chip's 4 cores x4.
"""

from __future__ import annotations

VERSION = 1
BLOCK = 32          # tokens per KV block (ops/qsa.BLOCK_SIZE)
GPB = 8             # compressed groups per block (BLOCK / RATIO)
RATIO = 4           # tokens per compressed group
HEAD_DIM = 256
IDX_DIM = 128
META_KEYS = ("version", "rid", "session", "c0", "c1", "y1", "drafts", "ngram_ctx", "temperature", "top_k", "top_p",
             "seed", "tp", "kv_shards", "tp_rank")


def kv_layers(attn_layers, mtp: bool = True) -> list:
    """Layer keys of the KV section: the main stack's QSA layer ids (ints) then "mtp"."""
    return [str(i) for i in attn_layers] + (["mtp"] if mtp else [])


def owned_blocks(c0: int, c1: int, shard: int, kv_shards: int) -> list[int]:
    """Logical blocks of [c0, c1) owned by `shard` (j % kv_shards == shard), ascending."""
    if c1 <= c0:
        return []
    return [j for j in range(c0 // BLOCK, (c1 - 1) // BLOCK + 1) if j % kv_shards == shard]


def open_positions(c1: int, shard: int, kv_shards: int) -> list[int]:
    """Positions of the open indexer group at c1 owned by `shard` (<= 3; the raw-key ring's live entries)."""
    return [p for p in range(c1 // RATIO * RATIO, c1) if (p // BLOCK) % kv_shards == shard]


def names(attn_layers, gdn_layers, ple_layers=(), mtp: bool = True) -> list[str]:
    """Every array name of a record."""
    out = []
    for L in kv_layers(attn_layers, mtp):
        out += [f"kv.{L}.blocks", f"kv.{L}.k", f"kv.{L}.v", f"kv.{L}.comp", f"raw.{L}.pos", f"raw.{L}.keys"]
    out += [f"gdn.{L}.{x}" for L in gdn_layers for x in ("conv", "ssm")]
    out += [f"ple.{L}.conv" for L in ple_layers]
    return out


def check(meta: dict, arrays: dict, attn_layers, gdn_layers, ple_layers=(), mtp: bool = True) -> list[str]:
    """Schema problems of a record (empty: well formed): meta keys and version, every array present, the KV block
    lists the core's owned blocks of [c0, c1) with matching k / v / comp leading dims, the raw positions the open
    group's owned positions."""
    errs = [f"meta: missing {k}" for k in META_KEYS if k not in meta]
    if errs:
        return errs
    if meta["version"] != VERSION:
        errs.append(f"meta: version {meta['version']} != {VERSION}")
    S, t = int(meta["kv_shards"]), int(meta["tp_rank"])
    shard = t % S
    c0, c1 = int(meta["c0"]), int(meta["c1"])
    want_b, want_p = owned_blocks(c0, c1, shard, S), open_positions(c1, shard, S)
    for n in names(attn_layers, gdn_layers, ple_layers, mtp):
        if n not in arrays:
            errs.append(f"missing array {n}")
    if errs:
        return errs
    for L in kv_layers(attn_layers, mtp):
        b = [int(x) for x in list(arrays[f"kv.{L}.blocks"])]
        if b != want_b:
            errs.append(f"kv.{L}.blocks {b[:4]}.. != owned {want_b[:4]}..")
        for x, tail in (("k", (BLOCK, 1, HEAD_DIM)), ("v", (BLOCK, 1, HEAD_DIM)), ("comp", (GPB, IDX_DIM))):
            shp = tuple(arrays[f"kv.{L}.{x}"].shape)
            if shp != (len(want_b),) + tail:
                errs.append(f"kv.{L}.{x} shape {shp} != {(len(want_b),) + tail}")
        p = [int(x) for x in list(arrays[f"raw.{L}.pos"])]
        if p != want_p:
            errs.append(f"raw.{L}.pos {p} != {want_p}")
        if tuple(arrays[f"raw.{L}.keys"].shape) != (len(want_p), IDX_DIM):
            errs.append(f"raw.{L}.keys shape {tuple(arrays[f'raw.{L}.keys'].shape)}")
    return errs


def nbytes(arrays: dict) -> int:
    """Bytes of a record's arrays."""
    n = 0
    for a in arrays.values():
        k = 1
        for d in a.shape:
            k *= int(d)
        n += k * (a.element_size() if hasattr(a, "element_size") else a.dtype.itemsize)
    return n
