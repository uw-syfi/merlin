"""Plan 58: PD_DECODE_8C's sharded QSA decode front (kv_shards 2) with two NKI kernels (`qsa_decode_front_pd_nki`: K_F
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
from pathlib import Path

import torch

from . import qsa as Q
from . import qsa_sharded as SH

ROWS_L3 = (12, 24, 30, 36, 48)   # verify / MTP pass-1 rows of PD_DECODE_8C buckets B4 / B8 / B10 / B12 / B16
ROWS_L1 = (4, 8, 10, 12, 16)     # MTP pass-2 rows (1 per request); 12 in both: see rows_per_seq
_ENGINE_ROWS = None              # (L = 3 rows, L = 1 rows) of the engine's buckets (`configure_rows`), else None
PROGRAMS = 2             # the LNC2 grid every entry launches on
KERNEL_FILES = ("qsa_decode_front_pd_nki.py", "qsa_decode_select_nki.py", "qsa_sharded_decode_nki.py")
ENTRIES = ("qsa_dec_front_l3", "qsa_dec_front_l1", "qsa_dec_front_l3_dbg", "qsa_dec_front_l1_dbg",
           "qsa_dec_front_l3_scores", "qsa_dec_front_sel", "qsa_dec_count_emit")


def source_hash() -> str:
    """SHA-256 (first 10 hex) of the kernel module and the kernel modules it imports: the entries' qualname suffix,
    so a kernel compiled from other source never shares a NEFF cache entry with this one."""
    ops = Path(__file__).resolve().parent
    h = hashlib.sha256()
    for f in KERNEL_FILES:
        h.update((ops / f).read_bytes())
    return h.hexdigest()[:10]


def _make_kernels():
    """{entry: wrap_nki(nki.jit(entry))} with qualnames `<entry>_<source hash>`; {} on a CPU-only host."""
    try:
        import nki
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

        from . import qsa_decode_front_pd_nki as KF
    except ImportError:  # CPU-only host without nki / libtorch_neuronx_lite
        return {}
    tag = source_hash()
    out = {}
    for name in ENTRIES:
        fn = getattr(KF, name)
        fn.__qualname__ = f"{name}_{tag}"
        out[name] = wrap_nki(nki.jit(fn))
    return out


_KERNELS = _make_kernels()  # built at import time: defining an nki.jit kernel while dynamo traces fails


def kernel(name):
    k = _KERNELS.get(name)
    if k is None:
        raise RuntimeError(f"the PD decode front kernel {name!r} needs nki / libtorch_neuronx_lite (CPU-only host?)")
    return k


def configure_rows(decode_buckets, L: int) -> None:
    """The engine's front rows (Engine init, with qsa_sharded.configure): verify / MTP pass-1 rows b L (L = mtp_k + 1)
    and MTP pass-2 rows b per decode bucket b, so `rows_per_seq` keeps L = 3 on a row count only its verify makes.
    L None: back to the static tables."""
    global _ENGINE_ROWS
    if L is None:
        _ENGINE_ROWS = None
        return
    b = tuple(sorted(set(int(x) for x in decode_buckets)))
    _ENGINE_ROWS = (tuple(x * L for x in b), b) if L == 3 else ((), b)


def rows_per_seq(R: int) -> int:
    """L of a decode front with R rows (trace time): 1 for an L = 1 row count (ROWS_L1, or the engine's pass-2 /
    L = 1 verify rows), 3 for an L = 3 one (ROWS_L3, or the engine's verify rows), else a loud error. A count in both
    takes L = 1: exact on an L = 3 layout too (each row reads its own block table; premise P1)."""
    if R not in ROWS_L3 and R not in ROWS_L1:
        raise ValueError(f"qsa decode front fused_pd: {R} rows are in neither the verify / MTP pass-1 rows {ROWS_L3} "
                         f"(3 per request) nor the MTP pass-2 rows {ROWS_L1} (1)")
    l3s, l1s = _ENGINE_ROWS or (ROWS_L3, ROWS_L1)
    if R in ROWS_L1 and (R in l1s or R not in l3s or R not in ROWS_L3):
        return 1
    return 3


def fused_ok(R: int, NLB: int) -> bool:
    """The kernels' envelope: kv_shards 2, a known row count, NLB a multiple of 128 with NL / 16 a power of 2."""
    NL = NLB * SH.GPB
    return (SH.KV_SHARDS == 2 and (R in ROWS_L3 or R in ROWS_L1) and NLB % 128 == 0
            and (NL // 16) & (NL // 16 - 1) == 0)


def kf_args(q_idx, comp, lbt, positions, gid_tab):
    """K_F's arguments: (q_idx [R, 4, 128] bf16, the comp pool as is, lbt [R, NLB] int32 (as the engine holds it;
    clamped in the kernel), the rank's whole gid table (the kernel reads its first 8 NLB entries), pos [R] int32)."""
    R = q_idx.shape[0]
    return (q_idx.contiguous(), comp, lbt.to(torch.int32), gid_tab, positions.reshape(R).to(torch.int32))


def front_select(q_idx, comp, lbt, positions, gid_tab, ag, L=None, dbg=False):
    """K_F -> all-gather -> K_S: (groups [R, 1, 513] int32, valid [R, 1, 2052] bf16) (+ cand, masked with dbg)."""
    R = q_idx.shape[0]
    L = L or rows_per_seq(R)
    args = kf_args(q_idx, comp, lbt, positions, gid_tab)
    if dbg:
        cand, masked = kernel(f"qsa_dec_front_l{L}_dbg")[PROGRAMS](*args)
    else:
        cand = kernel(f"qsa_dec_front_l{L}")[PROGRAMS](*args)
    groups, vmask = kernel("qsa_dec_count_emit")[PROGRAMS](cand, ag(cand), args[4], gid_tab)
    out = groups.view(R, 1, SH.K_SEL + 1), vmask.view(R, 1, (SH.K_SEL + 1) * Q.RATIO)
    return out + (cand, masked) if dbg else out


def decode_front_pd(x, w, cache, rope_tab, positions, block_tables, kv_shard, *, ag, gid_tab):
    """`qsa_sharded.decode_front` (select "radix", scores "nki") with the fused selection: same arguments and
    outputs (valid as bf16 0 / 1). Dense buckets keep the placeholders."""
    B = x.shape[0]
    pos = positions.view(B, 1)
    g_first = ((positions.long() + 1) // Q.RATIO - 1).clamp_min(0)
    q, gate, q_idx = SH._project_write(x, w, cache, rope_tab, positions, pos, block_tables, kv_shard, None, g_first,
                                       1, positions.long() + 1)
    if SH.dense(block_tables.shape[-1] * SH.TOK_PER_SB):
        return (q, gate) + SH._dummy_selection(B, 1, x.device)
    if not fused_ok(B, block_tables.shape[-1]):
        raise ValueError(f"decode_front_pd: {B} rows x {block_tables.shape[-1]} local blocks at kv_shards "
                         f"{SH.KV_SHARDS} is outside the fused front's envelope")
    groups, valid = front_select(q_idx, cache["comp"], block_tables, positions, gid_tab, ag)
    return q, gate, groups, valid


# ------------------------------------------------------------------------------------------ today's chain (control)
def today_select(q_idx, comp, lbt, positions, gid_tab, ag):
    """Today's PD_DECODE_8C selection (`decode_front` select "radix", scores "nki"): (groups, valid bool, masked
    [R, 1, NL], lv, li [R, 1, 512])."""
    R = q_idx.shape[0]
    NL = lbt.shape[-1] * SH.GPB
    masked = SH.decode_masked_nki(q_idx, comp, lbt, positions, gid_tab[:NL])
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


def compare(new, old, shard: int) -> dict:
    """CPU: the bitwise checks of K_F / K_S outputs (groups, vmask, cand, masked) against today's chain (groups, valid,
    masked, lv, li) -> {check: first bad row or None}."""
    groups_n, vmask_n, cand, masked_n = new
    groups_t, valid_t, masked_t, lv, li = old
    R = groups_n.shape[0]

    def first_bad(a, b):
        a, b = a.reshape(R, -1), b.reshape(R, -1)
        for r in range(R):
            if not _equal_bits(a[r], b[r]):
                return r
        return None

    out = {"masked": first_bad(masked_n, masked_t),
           "values": first_bad(cand[0], lv.reshape(R, -1)),
           "gids": first_bad(cand[1], lgid_of(li.reshape(R, -1), shard)),
           "groups": first_bad(groups_n.to(torch.int32), groups_t.to(torch.int32)),
           "valid": first_bad(vmask_n, valid_t.to(torch.bfloat16))}
    return out


def front_pd_self_test(device, n_local: int, rows: int = 24, compile_fn=None, log=print, dv=None, cache=None) -> dict:
    """Device startup check of K_F / K_S (plan 58) against today's chain at rows x C = 16 n_local (kv_shards 2) and the
    matching MTP pass-2 rows (rows / 3, L = 1), shards 0 and 1, the all-gather stood in by `qsa_sharded._ag_repeat`;
    on every row class of `seq_inputs`; bitwise:
      masked  K_F's masked values (debug output) == `qsa_decode_scores`' (premise P1: 12 moving columns give each
              column today's 4-column result);
      values / gids  K_F's candidates == today's radix values and `select_masked4`'s gid of its ids, in slot order;
      groups / valid K_S's == `select_masked4(radix, count_threshold_nki)` on today's candidates.
    dv: the k / v / comp pools already filled by `qsa_sharded._fill_pools` (decode_self_test's); else `cache` (an
    engine's empty pools: filled here and zeroed again) or pools of its own. Raises RuntimeError with both sides on
    a mismatch; returns the statistics."""
    cf = compile_fn or (lambda f: f)
    C = n_local * Q.RATIO * SH.KV_SHARDS
    own = dv is None
    zero_after = own and cache is not None
    if own:
        if cache is None:
            cache = Q.new_cache(max(C // SH.TOK_PER_SB * 8 + 6, 8300), 1, device=device)
        dv = {k: cache[k] for k in ("k", "v", "comp")}
        SH._fill_pools(dv, compile_fn)
    comp = dv["comp"]
    nblk = comp.shape[0]
    # the engine's verify / MTP pass-2 rows (rows = max bucket x 3), else the envelope's largest
    shapes = ([(r, rows_per_seq(r)) for r in (rows, rows // 3) if r in ROWS_L3 + ROWS_L1]
              or [(max(ROWS_L3), 3), (max(ROWS_L1), 1)])

    def dev_new(q, cp, bt, p, gt):
        return front_select(q, cp, bt, p, gt, SH._ag_repeat, dbg=True)

    def dev_old(q, cp, bt, p, gt):
        R = q.shape[0]
        NL = bt.shape[-1] * SH.GPB
        masked = SH.decode_masked_nki(q, cp, bt, p, gt[:NL])
        lv, li = SH._topk_radix_vi32(masked, SH.K_SEL)
        groups, valid = SH.select_masked4(masked, p.view(R, 1), _shard_of(gt), SH._topk_radix_vi32, SH._ag_repeat,
                                          SH.count_threshold_nki)
        return groups, valid, masked, lv, li

    stats = {"C": C, "pool_blocks": nblk}
    for R, L in shapes:
        q, lbt, pos = seq_inputs(R, L, C, nblk, seed=R + C)
        for shard in (0, 1):
            gid = SH.gid_table(n_local, shard).to(device)
            args = (q.to(device), comp, lbt.to(device), pos.to(device), gid)
            new = [t.cpu() for t in cf(dev_new)(*args)]
            old = [t.cpu() for t in cf(dev_old)(*args)]
            res = compare(new, old, shard)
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
    if zero_after:
        SH._fill_pools(dv, compile_fn, zero=True)
    log(f"qsa decode front fused_pd self-test passed (C {C}, {nblk}-block pools): {stats}")
    return stats


def kernel_sha256() -> dict:
    ops = Path(__file__).resolve().parent
    return {f: hashlib.sha256((ops / f).read_bytes()).hexdigest() for f in KERNEL_FILES + ("qsa_sharded.py",
                                                                                         "qsa_decode_front_pd.py")}


def lnc() -> int:
    return int(os.environ.get("NEURON_LOGICAL_NC_CONFIG", "2"))
