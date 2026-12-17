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

import torch

LAYOUT_VERSION = "qwen-pd-export/2"
BLOCK = 32
RATIO = 4  # tokens per compressed indexer group (ops/qsa.RATIO)
KINDS = ("k", "v", "comp")  # the block rows a record carries (the raw-key ring travels as open_keys)
CHUNK = 64  # blocks per gather / scatter launch (static shape; short chunks padded with the NULL block 0)
OPEN_MAX = 4  # open-key rows per launch (<= 3 used; padding writes zeros into distinct NULL-block ring slots)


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


def _layer_name(key: str) -> str:
    return key.split(".", 1)[1]  # "qsa_cache.L3" -> "L3"


def _layer_order(key: str):
    name = _layer_name(key)[1:]
    return (not name.isdigit(), int(name) if name.isdigit() else 0, name)


def _qsa_keys(pools: dict) -> list[str]:
    return sorted((k for k in pools if k.startswith("qsa_cache.")), key=_layer_order)


def _state_keys(pools: dict) -> list[str]:
    return sorted((k for k in pools if k.startswith(("gdn_", "ple_"))), key=lambda k: (_layer_order(k), k))


def _state_slot(key: str) -> tuple[str, str, str]:
    """State pool key -> (record section, layer, field): gdn_conv.L0 -> ("gdn", "L0", "conv")."""
    kind, L = key.split(".", 1)
    sec, field = kind.split("_", 1)
    return sec, L, field


def _regions(eng, compile_fn) -> dict:
    reg = eng.__dict__.get("_pd_regions")
    if reg is None:
        reg = eng._pd_regions = {n: compile_fn(f) for n, f in (("take", rows_take), ("put", rows_put),
                                                                 ("ring_take", ring_take), ("ring_put", ring_put))}
    return reg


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
    j0, j1 = m["blocks"]
    own = _own_blocks(j0, j1, S, s)
    local = [r.blocks[j] // S if S > 1 else r.blocks[j] for j in own]
    qk = _qsa_keys(pools)
    names = [_layer_name(k) for k in qk]
    kv_pools = [pools[k][kind] for k in qk for kind in KINDS]
    got = [[] for _ in kv_pools]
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
        blk = eng._h2d(torch.tensor([lb] * n + [0] * (OPEN_MAX - n), dtype=torch.int64))
        slot = eng._h2d(torch.tensor([p % R for p in opos] + list(range(n, OPEN_MAX)), dtype=torch.int64))
        _launched(eng)
        for L, t in zip(names, reg["ring_take"]([pools[k]["raw"] for k in qk], blk, slot)):
            open_keys[L] = {"pos": torch.tensor(opos, dtype=torch.int64),
                            "src_slot": torch.tensor([p % R for p in opos], dtype=torch.int64), "raw": t.cpu()[:n]}
    sk = _state_keys(pools)
    src = eng._h2d(torch.tensor([r.slot], dtype=torch.int64))
    _launched(eng)
    rec = {"meta": m, "kv": kv, "open_keys": open_keys, "gdn": {}, "ple": {}}
    for k, t in zip(sk, reg["take"]([pools[k] for k in sk], src)):
        sec, L, field = _state_slot(k)
        rec[sec].setdefault(L, {})[field] = t.cpu()[0]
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
        if tuple(t.shape) != tuple(p.shape[1:]) or t.dtype != p.dtype:
            raise ValueError(f"{k}: record state {tuple(t.shape)} {t.dtype}, pool row {tuple(p.shape[1:])} {p.dtype}")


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
        qk, names, local, rows = _import_rows(eng, rec, r)
        kv_pools = [pools[k][kind] for k in qk for kind in KINDS]
        for c in range(0, len(local), chunk):
            ids = local[c:c + chunk]
            n = len(ids)
            pad = chunk - n
            idx = eng._h2d(torch.tensor(ids + [0] * pad, dtype=torch.int64))  # padding: zeros into the NULL block
            part = [eng._h2d(torch.cat([x[c:c + n], x.new_zeros((pad,) + tuple(x.shape[1:]))]) if pad else
                             x[c:c + n].contiguous()) for x in rows]
            out = reg["put"](kv_pools, idx, part)
            _launched(eng)
            if wait_fn is not None:
                wait_fn(out)  # the staged rows stay referenced until the scatter has read them
        ok = rec["open_keys"]
        n = len(ok[names[0]]["pos"]) if names else 0
        if n:
            pos = ok[names[0]]["pos"].tolist()
            R = pools[qk[0]]["raw"].shape[1]  # the importer's ring: key p goes to slot p % R (4 -> 8: p % 8)
            lb = r.blocks[pos[0] // BLOCK] // S if S > 1 else r.blocks[pos[0] // BLOCK]
            blk = eng._h2d(torch.tensor([lb] * n + [0] * (OPEN_MAX - n), dtype=torch.int64))
            slot = eng._h2d(torch.tensor([p % R for p in pos] + list(range(n, OPEN_MAX)), dtype=torch.int64))
            raws = [eng._h2d(torch.cat([ok[L]["raw"], ok[L]["raw"].new_zeros(OPEN_MAX - n, ok[L]["raw"].shape[1])]))
                    for L in names]
            out = reg["ring_put"]([pools[k]["raw"] for k in qk], blk, slot, raws)
            _launched(eng)
            if wait_fn is not None:
                wait_fn(out)
        sk = _state_keys(pools)
        dst = eng._h2d(torch.tensor([r.slot], dtype=torch.int64))
        st = []
        for k in sk:
            sec, L, field = _state_slot(k)
            st.append(eng._h2d(rec[sec][L][field][None].contiguous()))
        out = reg["put"]([pools[k] for k in sk], dst, st)
        _launched(eng)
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

    __slots__ = ("r", "own", "n_chunks", "open", "local", "rows", "opos", "olb", "oraws", "state")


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
    """

    def __init__(self, eng, per_step: int, *, compile_fn, wait_fn=None, chunk: int = CHUNK):
        self.eng, self.per_step, self.chunk, self.wait_fn = eng, per_step, chunk, wait_fn
        self.compile_fn = compile_fn
        pools = eng.state.pools
        self.qk = _qsa_keys(pools)
        self.names = [_layer_name(k) for k in self.qk]
        self.kv_pools = [pools[k][kind] for k in self.qk for kind in KINDS]
        self.sk = _state_keys(pools)
        self.st_pools = [pools[k] for k in self.sk]
        self.raw_pools = [pools[k]["raw"] for k in self.qk]
        self.R = self.raw_pools[0].shape[1] if self.raw_pools else 0
        self.reg = _regions(eng, compile_fn)
        dev = (self.kv_pools or self.st_pools)[0].device

        def dz(shape, dtype):
            return torch.zeros(shape, dtype=dtype).to(dev)

        C = chunk
        self.sets = []
        for _ in range(2):
            chunks = [dict(idx=dz((C,), torch.int64), rows=[dz((C,) + tuple(p.shape[1:]), p.dtype)
                                                              for p in self.kv_pools]) for _ in range(per_step)]
            fin = dict(dst=dz((1,), torch.int64), st=[dz((1,) + tuple(p.shape[1:]), p.dtype) for p in self.st_pools],
                       blk=dz((OPEN_MAX,), torch.int64), slot=dz((OPEN_MAX,), torch.int64),
                       raws=[dz((OPEN_MAX, p.shape[2]), p.dtype) for p in self.raw_pools])
            self.sets.append(dict(chunks=chunks, fin=fin))
        self.pad = [[None] * per_step for _ in range(2)]  # host [C, ...] rows per pool kind; zeros past `hi`
        self.pad_hi = [[0] * per_step for _ in range(2)]
        self.hold = [[], []]
        self.last = None
        self.chunk_bytes = sum(C * p[0].numel() * p.element_size() for p in self.kv_pools) + 8 * C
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
        job.n_chunks = import_chunks(m["c0"], m["c1"], eng.kv_shards, self.chunk)
        job.open = bool(open_positions(m["c1"]))
        job.local = job.rows = job.opos = job.olb = job.oraws = job.state = None
        if job.own:
            S = eng.kv_shards
            _, names, job.local, job.rows = _import_rows(eng, rec, r)
            ok = rec["open_keys"]
            job.opos = ok[names[0]]["pos"].tolist() if names else []
            if job.opos:
                j = job.opos[0] // BLOCK
                job.olb = r.blocks[j] // S if S > 1 else r.blocks[j]
            job.oraws = [ok[L]["raw"] for L in names]
            job.state = []
            for k in self.sk:
                sec, L, field = _state_slot(k)
                job.state.append(rec[sec][L][field][None])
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

    def issue(self, work: list, finals: list, parity: int):
        """Launch one round on the importing core: work [(job, c)] (chunk c of job; at most per_step), then finals
        [job] (at most one: its open keys and state). No wait. Returns (the last launch's output | None, bytes)."""
        assert len(work) <= self.per_step and len(finals) <= 1, (len(work), len(finals))
        eng, C = self.eng, self.chunk
        st = self.sets[parity]
        hold = self.hold[parity] = []  # this set's previous sources: consumed (the step in between was read back)
        out, nbytes = None, 0
        for i, (job, c) in enumerate(work):
            assert job.own and 0 <= c < job.n_chunks, (job.own, c, job.n_chunks)
            slot = st["chunks"][i]
            ids = job.local[c * C:(c + 1) * C]
            n = len(ids)
            idx = torch.tensor(ids + [0] * (C - n), dtype=torch.int64)  # padding: zeros into the NULL block
            hold.append(idx)
            slot["idx"].copy_(idx)
            if n == C:
                src = [x[c * C:(c + 1) * C] for x in job.rows]
            else:  # a short chunk, or an all-NULL one (this core's shard owns fewer blocks)
                src = self._padded(parity, i, [x[c * C:c * C + n] for x in job.rows], n)
            hold.append(src)
            for d, x in zip(slot["rows"], src):
                d.copy_(x)
            out = self.reg["put"](self.kv_pools, slot["idx"], slot["rows"])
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
            nbytes += self.final_bytes
        if out is not None:
            self.last = out
        return out, nbytes

    def drain(self) -> None:
        """Complete every launch issued so far (a step without a decode step to read back)."""
        if self.last is not None and self.wait_fn is not None:
            self.wait_fn(self.last)
        self.last = None


def export_begin(eng, r, c0: int = 0, sampling=None, *, compile_fn, chunk: int = CHUNK) -> dict:
    """export_request's launches only (the prefill pool's async hand-off, plan 57): every gather into fresh device
    outputs, no readback; `export_finish` reads them back into export_request's record (bitwise the same). The
    request must keep its blocks and slot until export_finish returns. The index rows' host sources are held by the
    returned job (Engine._h2d's hold ends when the next step starts)."""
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
    j0, j1 = m["blocks"]
    own = _own_blocks(j0, j1, S, s)
    local = [r.blocks[j] // S if S > 1 else r.blocks[j] for j in own]
    qk = _qsa_keys(pools)
    kv_pools = [pools[k][kind] for k in qk for kind in KINDS]
    parts = []
    for c in range(0, len(local), chunk):
        ids = local[c:c + chunk]
        idx = h2d(torch.tensor(ids + [0] * (chunk - len(ids)), dtype=torch.int64))
        _launched(eng)
        parts.append((len(ids), reg["take"](kv_pools, idx)))
    opos = open_positions(r.seq_len)
    ring = None
    if opos and qk and (S == 1 or (opos[0] // BLOCK) % S == s):
        R = pools[qk[0]]["raw"].shape[1]
        lb = r.blocks[opos[0] // BLOCK] // S if S > 1 else r.blocks[opos[0] // BLOCK]
        n = len(opos)
        blk = h2d(torch.tensor([lb] * n + [0] * (OPEN_MAX - n), dtype=torch.int64))
        slot = h2d(torch.tensor([p % R for p in opos] + list(range(n, OPEN_MAX)), dtype=torch.int64))
        _launched(eng)
        ring = (R, reg["ring_take"]([pools[k]["raw"] for k in qk], blk, slot))
    sk = _state_keys(pools)
    src = h2d(torch.tensor([r.slot], dtype=torch.int64))
    _launched(eng)
    job.update(own=own, qk=qk, kv_shapes=[(tuple(p.shape[1:]), p.dtype) for p in kv_pools],
               raw_meta=[(pools[k]["raw"].shape[2], pools[k]["raw"].dtype) for k in qk], parts=parts, opos=opos,
               ring=ring, sk=sk, state=reg["take"]([pools[k] for k in sk], src))
    return job


def export_finish(job: dict) -> dict:
    """Read back export_begin's gathers: export_request's record."""
    m = job["meta"]
    if m["core"] is None:
        return {"meta": m}
    qk = job["qk"]
    names = [_layer_name(k) for k in qk]
    got = [[] for _ in job["kv_shapes"]]
    for n, outs in job["parts"]:
        for g, t in zip(got, outs):
            g.append(t.cpu()[:n])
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
        rec[sec].setdefault(L, {})[field] = t.cpu()[0]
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


def export_record_begin(eng, r, c0: int = 0, meta: dict | None = None, *, compile_fn) -> dict:
    """export_record's launches (export_begin); export_record_finish returns the same (meta, arrays)."""
    job = export_begin(eng, r, c0, compile_fn=compile_fn)
    return {"rid": r.rid, "c0": c0, "extra": meta, "job": job}


def export_record_finish(eng, b: dict) -> tuple[dict, dict | None]:
    return _pd_record(eng, b["rid"], b["c0"], b["extra"], export_finish(b["job"]))


def _pd_record(eng, rid: int, c0: int, meta: dict | None, rec: dict) -> tuple[dict, dict | None]:
    from merlin.serving.qwen3_8_flash_next.neuron.engine import pd_record as PR

    m0 = rec["meta"]
    c1 = m0["c1"]
    out = dict(version=PR.VERSION, rid=rid, session=None, c0=c0, c1=c1, y1=m0["first_token"],
               drafts=list(m0["drafts"]), ngram_ctx=list(m0["ngram_ctx"]), temperature=0.0, top_k=0, top_p=1.0,
               seed=0, tp=eng.ecfg.tp, kv_shards=eng.kv_shards, tp_rank=eng.tp_rank)
    out.update(meta or {})
    if m0["core"] is None:
        return out, None
    arrays = {}
    for L, d in rec["kv"].items():
        jb = d["block_pos"]
        tok = jb[:, None] * BLOCK + torch.arange(BLOCK)[None]
        tmask = ((tok >= c0) & (tok < c1)).view(len(jb), BLOCK, 1, 1)
        glast = jb[:, None] * BLOCK + torch.arange(PR.GPB)[None] * RATIO + RATIO - 1
        gmask = ((glast >= c0) & (glast < c1 // RATIO * RATIO)).view(len(jb), PR.GPB, 1)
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
