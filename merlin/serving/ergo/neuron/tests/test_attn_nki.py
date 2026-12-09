"""Ergo attention NKI kernels under the NKI CPU simulator (no device), against `ops/attn_ref.py`.

- decode (`attn_decode.decode_kernel_local|_global`, nkilib attention_block_tkg): local (ring of 5 pages, positional window of
  LOCAL_S_CTX) and global (paged, context bucket) at several batch / heads-per-rank / position mixes; checks the
  o-proj partial and the K/V slots it wrote.
- prefill (`attn_prefill`: torch QKV -> kv_write_kernel -> prefill_attn_kernel (nkilib attention_segmented_cte) ->
  o-proj): chunks starting on and off a page boundary, with and without a prefix, local window and global.
"""

import os

# wrap_nki calls (the composed-layer tests) dispatch to the NKI CPU simulator only with these set; target trn2 / LNC2
# from the environment, never from a device (as GLM's tests do). Must precede the first nki / runtime import.
os.environ.setdefault("NKI_SIMULATOR", "1")
os.environ.setdefault("NEURON_LOGICAL_NC_CONFIG", "2")
os.environ.setdefault("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

nki = pytest.importorskip("nki")
ml_dtypes = pytest.importorskip("ml_dtypes")

from merlin.serving.ergo.neuron.ops import attn_decode as AD  # noqa: E402
from merlin.serving.ergo.neuron.ops import attn_prefill as AP  # noqa: E402
from merlin.serving.ergo.neuron.ops import attn_ref as R  # noqa: E402

TOL = 2e-2


def _np(t):
    if t.dtype == torch.bfloat16:
        return t.float().numpy().astype(ml_dtypes.bfloat16)
    return t.numpy()


def _t(a):
    return torch.from_numpy(np.asarray(a).astype(np.float32))


def _rel(a, b):
    return ((a.float() - b.float()).norm() / b.float().norm()).item()


@pytest.fixture(scope="module")
def weights():
    return R.random_layer_weights(seed=3)


def _pools(n_pages, seed=0):
    g = torch.Generator().manual_seed(seed)
    K = torch.randn(n_pages, R.PAGE, R.D, generator=g).to(torch.bfloat16)
    V = torch.randn(n_pages, R.PAGE, R.D, generator=g).to(torch.bfloat16)
    return K, V


DECODE_CASES = [  # (local, B, tq, positions)
    (True, 1, 8, [0]),
    (True, 2, 8, [300, 511]),
    (True, 4, 4, [512, 639, 640, 2047]),
    (True, 8, 1, [5000 + 37 * i for i in range(8)]),
    (False, 1, 8, [5]),
    (False, 2, 8, [3000, 16382]),
    (False, 4, 2, [20000, 128, 30000, 32766]),
]


@pytest.mark.parametrize("local,B,tq,positions", DECODE_CASES)
def test_decode(weights, local, B, tq, positions):
    W = R.shard_weights(*weights, R.NQ // tq, 0)
    pos = torch.tensor(positions)
    if local:
        n = R.RING
        s_ctx = None
    else:
        s_ctx = 16384 * -(-(max(positions) + 2) // 16384)
        n = s_ctx // R.PAGE
    n_pages = B * n + 3
    K, V = _pools(n_pages)
    table = torch.randperm(n_pages)[:B * n].reshape(B, n).int()
    if not local:  # pages past the sequence are -1
        for b in range(B):
            table[b, positions[b] // R.PAGE + 1:] = -1
    x = torch.randn(B, R.H).to(torch.bfloat16)
    args = AD.decode_args(x, W, K.clone(), V.clone(), table, pos, local, s_ctx=s_ctx)
    Kr, Vr = K.clone(), V.clone()
    want = R.decode_step(x, W, Kr, Vr, table, pos, local)
    out = nki.simulate(nki.jit(AD.kernel_for(local)))[2](**AD.to_numpy(args))
    got = _t(out[0]).reshape(B, R.H)
    for b in range(B):
        assert _rel(got[b], want[b]) < TOL, (b, _rel(got[b], want[b]))
    Kk, Vk = _t(out[1]), _t(out[2])
    assert (Kk - Kr.float()).abs().max() <= 0.07 and (Vk - Vr.float()).abs().max() <= 0.07
    changed = ((Kk - K.float()).abs().amax(-1) > 0).nonzero().tolist()
    assert len(changed) == B  # exactly the B new slots


PREFILL_CASES = [  # (local, tq, s, T)
    (False, 8, 0, 512),
    (False, 8, 1024, 512),
    (False, 2, 1000, 700),
    (False, 1, 4100, 256),
    (True, 8, 0, 640),
    (True, 8, 1000, 700),
    (True, 4, 3000, 1024),
]


@pytest.mark.parametrize("local,tq,s,T", PREFILL_CASES)
def test_prefill(weights, local, tq, s, T):
    W = R.shard_weights(*weights, R.NQ // tq, 0)
    a, lead, Tq = AP.chunk_geometry(s, T)
    n = -(-(a + Tq) // R.PAGE)
    n_pages = n + 5
    K, V = _pools(n_pages, seed=1)
    table = torch.randperm(n_pages)[:n].int()
    x = torch.randn(T, R.H).to(torch.bfloat16)
    pos = torch.arange(s, s + T)

    # reference: QKV, write K/V, attend over [lo, s + T)
    Kr, Vr = K.clone(), V.clone()
    qr, kr, vr = R.qkv(x, W, pos, local)
    R.write_kv(Kr, Vr, R.slots_of(table, pos, False), kr, vr)
    lo = max(0, s - R.WINDOW + 1) if local else 0
    kp = torch.arange(lo, s + T)
    kk, vv = R.read_kv(Kr, Vr, R.slots_of(table, kp, False))
    want = R.attend(qr, pos, kk, vv, kp, local).reshape(T, tq * R.D) @ W.W_out.float()

    q, k, v = AP.prefill_qkv(x, W, pos, local)
    attn, write, lead = AP.prefill_args(q, k, v, table, s, local)
    Kw, Vw = nki.simulate(nki.jit(AP.kv_write_kernel))[2](
        k=_np(write["k"]), v=_np(write["v"]), K_cache=_np(K), V_cache=_np(V), slots=write["slots"].numpy())
    Kw, Vw = _t(Kw), _t(Vw)
    Ke, Ve = K.clone(), V.clone()  # exact expectation: the chunk's own k / v rows at their slots, nothing else
    R.write_kv(Ke, Ve, R.slots_of(table, pos, False), k, v)
    assert torch.equal(Kw, Ke.float()) and torch.equal(Vw, Ve.float())
    o = nki.simulate(nki.jit(AP.prefill_attn_kernel))[2](
        q=_np(attn["q"]), k_cache=_np(Kw.to(torch.bfloat16)).reshape(n_pages, 1, R.PAGE, R.D),
        v_cache=_np(Vw.to(torch.bfloat16)).reshape(n_pages, 1, R.PAGE, R.D),
        block_tables=attn["block_tables"].numpy(), prior_tokens=attn["prior_tokens"].numpy(), tq=tq, local=local)
    o = _t(o).reshape(tq, -1, R.D)[:, lead:lead + T].to(torch.bfloat16)
    got = AP.o_proj(o, W)
    assert _rel(got, want) < TOL, _rel(got, want)


CP_CASES = [  # (B, H, c, ctx)
    (2, 8, 2, 20000),
    (1, 8, 4, 40000),
    (1, 8, 4, 200),  # ranks 2 and 3 hold no key: l == 0 there
    (16, 8, 2, 17000),  # LNC batch-sharded statistics
    (4, 2, 8, 70000),
]


@pytest.mark.parametrize("B,H,c,ctx", CP_CASES)
def test_cp_decode_partial_merge(B, H, c, ctx):
    """Split-K across c simulated CP ranks (round-robin pages) + LSE merge == attention over the whole context."""
    from merlin.serving.ergo.neuron.ops import attn_cp as CP

    torch.manual_seed(0)
    n_glob = -(-ctx // R.PAGE)
    P = B * n_glob + 4
    K, V = _pools(P, seed=2)
    table = torch.randperm(P)[:B * n_glob].reshape(B, n_glob).int()
    pos = torch.tensor([max(0, ctx - 1 - 211 * b) for b in range(B)])
    q = torch.randn(B, H, R.D)
    want = []
    for b in range(B):
        kp = torch.arange(0, int(pos[b]) + 1)
        kk, vv = R.read_kv(K, V, R.slots_of(table[b], kp, False))
        want.append(R.attend(q[b:b + 1], pos[b:b + 1], kk, vv, kp, False)[0])
    want = torch.stack(want)
    n_loc = 16384 * -(-(-(-n_glob // c) * R.PAGE) // 16384) // R.PAGE
    kern = nki.simulate(nki.jit(CP.decode_partial_kernel))
    parts = []
    for r in range(c):
        lt = CP.local_table(table, r, c, n_loc)
        nloc = CP.n_local(pos, r, c)
        lt[torch.arange(n_loc)[None, :] * R.PAGE >= nloc[:, None]] = -1
        qT = (q * R.SCALE).reshape(B * H, R.D).t().contiguous().to(torch.bfloat16)
        o, m, l = kern[2](qT=_np(qT), v_zero=_np(torch.zeros(B, 1, 1, R.D, dtype=torch.bfloat16)), K_cache=_np(K),
                          V_cache=_np(V), pages=lt.numpy(), pos_ids=nloc.float().reshape(B, 1).numpy(),
                          active_mask=np.zeros((1, B, H, 1), np.uint8))
        parts.append((_t(o).reshape(B, H, R.D), _t(m).reshape(B, H), _t(l).reshape(B, H)))
    got = CP.merge(parts)
    assert _rel(got, want) < TOL, _rel(got, want)


def test_cp_n_local():
    from merlin.serving.ergo.neuron.ops import attn_cp as CP

    for c in (1, 2, 4, 8):
        for p in (0, 5, 127, 128, 129, 1000, 4095, 70001):
            pos = torch.tensor([p])
            tot = sum(int(CP.n_local(pos, r, c)) for r in range(c))
            assert tot == p + 1
            for r in range(c):  # rank r holds exactly the positions of its pages
                want = sum(1 for t in range(p + 1) if (t // R.PAGE) % c == r)
                assert int(CP.n_local(pos, r, c)) == want


@pytest.mark.parametrize("n", [3, 128, 300])
def test_page_gather_scatter(n):
    from merlin.serving.ergo.neuron.ops import kv_pages as KP

    P = 400
    pool, _ = _pools(P, seed=4)
    ids = torch.randperm(P)[:n].int().reshape(n, 1)
    got = _t(nki.simulate(nki.jit(KP.page_gather_kernel))[2](pool=_np(pool), ids=ids.numpy()))
    assert torch.equal(got, pool[ids.reshape(-1).long()].float())
    data = torch.randn(n, R.PAGE, R.D).to(torch.bfloat16)
    ids2 = ids.clone()
    ids2[0, 0] = -1  # skipped
    out = _t(nki.simulate(nki.jit(KP.page_scatter_kernel))[2](pool=_np(pool), ids=ids2.numpy(), data=_np(data)))
    want = pool.clone()
    want[ids2[1:, 0].long()] = data[1:]
    assert torch.equal(out, want.float())


@pytest.mark.parametrize("B,ctx", [(1, 300), (2, 30000), (3, 16000), (1, 40000)])
def test_decode_gather(B, ctx):
    """Long-context decode (128-page gathers + TensorE K transposes), 2 program partials merged == attention."""
    from merlin.serving.ergo.neuron.ops import attn_cp as CP
    from merlin.serving.ergo.neuron.ops import attn_decode_long as DL

    torch.manual_seed(0)
    H = 8
    n = -(-ctx // 16384) * 128
    P = B * n + 3
    K, V = _pools(P, seed=5)
    table = torch.randperm(P)[:B * n].reshape(B, n).int()
    lens = torch.tensor([max(1, ctx - 3000 * b) for b in range(B)])
    q = torch.randn(B, H, R.D) * 2
    want = []
    for b in range(B):
        kp = torch.arange(int(lens[b]))
        kk, vv = R.read_kv(K, V, R.slots_of(table[b], kp, False))
        want.append(R.attend(q[b:b + 1], kp[-1:], kk, vv, kp, False)[0])
    args = DL.gather_args(q, K, V, table, lens, n)
    o, m, l = nki.simulate(nki.jit(DL.decode_gather_kernel))[2](**AD.to_numpy(args))
    got = CP.merge(DL.unpack(_t(o), _t(m), _t(l), B, H))
    assert _rel(got, torch.stack(want)) < TOL


def test_global_decode_layer(weights):
    """The composed global-layer decode (torch QKV + kv_write + decode_gather + merge + o-proj) == decode_step."""
    from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

    from merlin.serving.ergo.neuron.ops import attn_decode_long as DL

    torch.manual_seed(0)
    B, ctx = 3, 20000
    W = R.shard_weights(*weights, 8, 0)
    n = -(-ctx // 16384) * 128
    P = B * n + 2
    K, V = _pools(P, seed=6)
    table = torch.randperm(P)[:B * n].reshape(B, n).int()
    pos = torch.tensor([ctx - 5 - 700 * b for b in range(B)])
    x = torch.randn(B, R.H).to(torch.bfloat16)
    ga = DL.gather_args(torch.zeros(B, 8, R.D), K, V, table, pos + 1, n)
    slots = torch.full((R.PAGE, 1), -1, dtype=torch.int32)
    slots[:B, 0] = torch.stack([R.slots_of(table[b], pos[b:b + 1], False)[0] for b in range(B)]).int()
    kern = {"kv_write": wrap_nki(nki.jit(AP.kv_write_kernel)), "gather": wrap_nki(nki.jit(DL.decode_gather_kernel))}
    out, K2, _ = DL.global_decode_layer(kern, x, W.W_qkv, W.q_norm, W.k_norm, W.W_out, K.clone(), V.clone(),
                                        ga["pagesT"], ga["lens"], slots)
    Kr, Vr = K.clone(), V.clone()
    want = R.decode_step(x, W, Kr, Vr, table, pos, False)
    assert _rel(out, want) < TOL
    assert (K2.float() - Kr.float()).abs().max() <= 0.07


@pytest.mark.parametrize("c,a,T,tq", [(2, 4096, 2048, 8), (8, 12800, 2048, 8), (4, 0, 1024, 8), (3, 6400, 2048, 2)])
def test_prefill_cp_partial(c, a, T, tq):
    """CP prefill: c ranks over round-robin page shards (nkilib KV-parallel APC mode) + merge == full attention."""
    from merlin.serving.ergo.neuron.ops import attn_prefill_cp as PC

    torch.manual_seed(0)
    npg = (a + T) // R.PAGE
    P = npg + 4
    K, V = _pools(P, seed=7)
    table = torch.randperm(P - 1)[:npg].int() + 1
    q = torch.randn(tq, T, R.D).to(torch.bfloat16)
    kp = torch.arange(a + T)
    kk, vv = R.read_kv(K, V, R.slots_of(table, kp, False))
    want = R.attend(q.float().transpose(0, 1), torch.arange(a, a + T), kk, vv, kp, False).transpose(0, 1)
    kern = nki.simulate(nki.jit(PC.prefill_cp_partial_kernel))
    parts = []
    for r in range(c):
        lt, pt, qo, rk = PC.rank_args(table, a, T, r, c)
        o, nm, sr = kern[2](q=_np(q), k_cache=_np(K).reshape(P, 1, R.PAGE, R.D),
                            v_cache=_np(V).reshape(P, 1, R.PAGE, R.D), local_table=lt.numpy(),
                            prior_tokens=pt.numpy(), q_offset=qo.numpy(), rank=rk.numpy(), c=c)
        parts.append((_t(o), _t(nm), _t(sr)))
    assert _rel(PC.merge(parts), want) < TOL


def test_global_decode_layer_v3(weights):
    """v3 composed global decode (nkilib block projections + kv_write + decode_gather + merge + o-proj)."""
    from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

    from merlin.serving.ergo.neuron.ops import attn_decode_long as DL

    torch.manual_seed(0)
    B, ctx = 3, 20000
    W = R.shard_weights(*weights, 8, 0)
    n = -(-ctx // 16384) * 128
    P = B * n + 2
    K, V = _pools(P, seed=8)
    table = torch.randperm(P)[:B * n].reshape(B, n).int()
    pos = torch.tensor([ctx - 5 - 700 * b for b in range(B)])
    x = torch.randn(B, R.H).to(torch.bfloat16)
    da = AD.decode_args(x, W, K, V, table, pos, False, s_ctx=n * R.PAGE)
    ga = DL.gather_args(torch.zeros(B, 8, R.D), K, V, table, pos + 1, n)
    slots = torch.full((R.PAGE, 1), -1, dtype=torch.int32)
    slots[:B] = da["slots"]
    kern = {"qkv": wrap_nki(nki.jit(AD.decode_qkv_kernel_global)), "kv_write": wrap_nki(nki.jit(AP.kv_write_kernel)),
            "gather": wrap_nki(nki.jit(DL.decode_gather_kernel))}
    out, K2, _ = DL.global_decode_layer_v3(kern, x, W.W_qkv, da["q_norm"], da["k_norm"], W.W_out, K.clone(),
                                           V.clone(), da["pages"], da["active_mask"], da["pos_ids"], da["slots"],
                                           ga["pagesT"], ga["lens"], slots)
    Kr, Vr = K.clone(), V.clone()
    want = R.decode_step(x, W, Kr, Vr, table, pos, False)
    assert _rel(out, want) < TOL
    assert (K2.float() - Kr.float()).abs().max() <= 0.07


@pytest.mark.parametrize("c,a,T", [(2, 4096, 2048), (8, 12800, 2048), (4, 0, 1024)])
def test_prefill_cp_flat(c, a, T):
    """CP prefill v2: each rank's local pages gathered flat + attention_cte with per-query bounds [0, n_local)."""
    from merlin.serving.ergo.neuron.ops import attn_prefill_cp as PC
    from merlin.serving.ergo.neuron.ops import kv_pages as KP

    torch.manual_seed(0)
    tq = 8
    npg = (a + T) // R.PAGE
    P = npg + 4
    K, V = _pools(P, seed=9)
    table = torch.randperm(P - 1)[:npg].int() + 1
    q = torch.randn(tq, T, R.D).to(torch.bfloat16)
    kp = torch.arange(a + T)
    kk, vv = R.read_kv(K, V, R.slots_of(table, kp, False))
    want = R.attend(q.float().transpose(0, 1), torch.arange(a, a + T), kk, vv, kp, False).transpose(0, 1)
    gather = nki.simulate(nki.jit(KP.page_gather_kernel))
    attn = nki.simulate(nki.jit(PC.prefill_cp_flat_kernel))
    parts = []
    for r in range(c):
        pages, bmin, bmax, L = PC.flat_rank_args(table, a, T, tq, r, c)
        kf = _t(gather[2](pool=_np(K), ids=pages.reshape(-1, 1).numpy())).reshape(1, L, R.D).to(torch.bfloat16)
        vf = _t(gather[2](pool=_np(V), ids=pages.reshape(-1, 1).numpy())).reshape(1, L, R.D).to(torch.bfloat16)
        o, nm, ss = attn[2](q=_np((q.float() * R.SCALE).to(torch.bfloat16)), k=_np(kf), v=_np(vf),
                            bound_min=bmin.numpy(), bound_max=bmax.numpy())
        parts.append((_t(o), _t(nm), _t(ss)))
    assert _rel(PC.merge_flat(parts, T), want) < TOL


@pytest.mark.parametrize("H,lens,host,dge,U", [(4, [20000, 300], False, "hw", 1),
                                               (8, [40000, 17000, 1, 50000], True, "hw", 1),
                                               (4, [100, 200], False, "dflt", 1), (4, [30000, 0, 5000], True, "dflt", 1),
                                               (4, [100000, 0, 70000, 16385, 300], False, "hw", 2),
                                               (8, [40000, 17000, 1, 50000], False, "hw", 2)])
def test_decode_gather_dyn(H, lens, host, dge, U):
    """Runtime per-row fold count == the static kernel (within the rel-err bar; rows of length 0 give l == 0)."""
    from merlin.serving.ergo.neuron.ops import attn_cp as CP
    from merlin.serving.ergo.neuron.ops import attn_decode_long as DL

    torch.manual_seed(0)
    B = len(lens)
    n = -(-max(lens) // 16384) * 128
    P = B * n + 3
    K, V = _pools(P, seed=11)
    table = torch.randperm(P)[:B * n].reshape(B, n).int()
    lt = torch.tensor(lens)
    q = torch.randn(B, H, R.D) * 2
    args = AD.to_numpy(DL.gather_args_dyn(q, K, V, table, lt, n, host_trips=host))
    o, m, l = nki.simulate(nki.jit(DL.decode_gather_dyn_kernel))[2](**args, row_dge=dge, U=U)
    got = torch.nan_to_num(CP.merge(DL.unpack(_t(o), _t(m), _t(l), B, H)))
    for b in range(B):
        if lens[b] == 0:
            assert float(_t(l).reshape(2, B, H)[:, b].abs().sum()) == 0.0
            continue
        kp = torch.arange(lens[b])
        kk, vv = R.read_kv(K, V, R.slots_of(table[b], kp, False))
        want = R.attend(q[b:b + 1], kp[-1:], kk, vv, kp, False)[0]
        assert _rel(got[b], want) < TOL


@pytest.mark.parametrize("lens,nf", [([30000, 0, 5000, 16384, 70000, 1], 5), ([1, 16384, 16385, 81920], 5)])
def test_dyn_trips(lens, nf):
    """On-chip trip counts == the host's dyn_trips."""
    from merlin.serving.ergo.neuron.ops import attn_decode_long as DL

    lt = torch.tensor(lens, dtype=torch.float32).reshape(1, -1).expand(128, -1).contiguous()
    got = nki.simulate(nki.jit(DL.dyn_trips_kernel))[2](lens=lt.numpy(), nf=nf)
    assert (torch.as_tensor(np.asarray(got)) == DL.dyn_trips(lens, nf)[:, :len(lens)]).all()


@pytest.mark.parametrize("stage,rpr", [("loop", False), ("row", False), ("gather", False), ("nogather", False),
                                       ("full", True)])
def test_decode_gather_dyn_stages(stage, rpr):
    """The device-bisect knobs trace and run (full + a register per row stays correct)."""
    from merlin.serving.ergo.neuron.ops import attn_decode_long as DL

    lens = [30000, 0, 5000]
    n = 256
    P = 3 * n + 3
    K, V = _pools(P, seed=11)
    table = torch.randperm(P)[:3 * n].reshape(3, n).int()
    q = torch.randn(3, 4, R.D)
    args = AD.to_numpy(DL.gather_args_dyn(q, K, V, table, torch.tensor(lens), n, host_trips=True))
    o, m, l = nki.simulate(nki.jit(DL.decode_gather_dyn_kernel))[2](**args, stage=stage, reg_per_row=rpr)
    if stage == "full":
        ref = nki.simulate(nki.jit(DL.decode_gather_dyn_kernel))[2](**args)
        assert np.array_equal(np.asarray(o), np.asarray(ref[0]))


@pytest.mark.parametrize("kind,U,lens,kt", [("static", 1, [40000, 17000, 1, 50000], "cast"),
                                            ("static", 1, [40000, 17000, 1, 50000], "psum2"),
                                            ("dyn", 1, [30000, 0, 5000], "cast"), ("dyn", 1, [30000, 0, 5000], "psum2"),
                                            ("dyn", 2, [100000, 0, 70000, 16385, 300], "cast"),
                                            ("static", 1, [40000, 17000, 1, 50000], "psum2/128"),
                                            ("dyn", 1, [30000, 0, 5000, 40000], "psum2/128"),
                                            ("static", 1, [40000, 17000, 1, 50000], "psum2/i32"),
                                            ("dyn", 1, [30000, 0, 5000], "psum2/i32")])
def test_decode_gather_fp8(kind, U, lens, kt):
    """FP8 global KV (E4M3 pages + per-token fp32 scales) == attention over the dequantized pools ("/i32": the pools
    held as int32 words [P, PAGE, D / 4], reinterpreted in-kernel)."""
    from merlin.serving.ergo.neuron.ops import attn_cp as CP
    from merlin.serving.ergo.neuron.ops import attn_decode_long as DL

    i32 = kt.endswith("/i32")
    kt = kt.removesuffix("/i32")
    kt, TOK = (kt.split("/")[0], int(kt.split("/")[1])) if "/" in kt else (kt, 64)
    torch.manual_seed(0)
    B, H = len(lens), 4
    n = -(-max(lens) // 16384) * 128
    P = B * n + 3
    K, V = _pools(P, seed=13)
    K = K.float() * torch.rand(P, R.PAGE, 1) * 3  # per-token magnitudes vary
    V = V.float() * torch.rand(P, R.PAGE, 1) * 5
    K8, Ks = R.kv_quant(K)
    V8, Vs = R.kv_quant(V)
    Kd, Vd = R.kv_dequant(K8, Ks), R.kv_dequant(V8, Vs)
    table = torch.randperm(P)[:B * n].reshape(B, n).int()
    lt = torch.tensor(lens)
    q = torch.randn(B, H, R.D) * 2
    K8, V8 = (x.contiguous().view(torch.uint8).view(torch.int32) for x in (K8, V8)) if i32 else (K8, V8)
    if kind == "static":
        args = DL.gather_args(q, K8, V8, table, lt, n, Ks=Ks, Vs=Vs)
        o, m, l = nki.simulate(nki.jit(DL.decode_gather_kernel))[2](**AD.to_numpy(args), kt=kt, TOK=TOK)
    else:
        args = DL.gather_args_dyn(q, K8, V8, table, lt, n, Ks=Ks, Vs=Vs)
        o, m, l = nki.simulate(nki.jit(DL.decode_gather_dyn_kernel))[2](**AD.to_numpy(args), U=U, kt=kt, TOK=TOK)
    got = torch.nan_to_num(CP.merge(DL.unpack(_t(o), _t(m), _t(l), B, H)))
    for b in range(B):
        if lens[b] == 0:
            continue
        kp = torch.arange(lens[b])
        kk, vv = R.read_kv(Kd, Vd, R.slots_of(table[b], kp, False))
        want = R.attend(q[b:b + 1], kp[-1:], kk, vv, kp, False)[0]
        assert _rel(got[b], want) < TOL, (b, _rel(got[b], want))


def _local_ref(q, Kp, Vp, sr, kp, qpos, scale, window=512):
    """neuron_ops.attn_body's local decode attention (Tq = 1), torch fp32."""
    B, S = sr.shape
    kvh, D = Kp.shape[1], Kp.shape[2]
    tq = q.shape[1]
    K = Kp.index_select(0, sr.reshape(-1)).view(B, S, kvh, D).float()
    V = Vp.index_select(0, sr.reshape(-1)).view(B, S, kvh, D).float()
    qb = q.view(B, 1, kvh, tq // kvh, D)
    s = torch.einsum("btkgd,bskd->bkgts", qb, K) * scale
    m = (kp[:, None, :] <= qpos[:, :, None]) & (kp[:, None, :] > qpos[:, :, None] - window)
    s = s.masked_fill(~m[:, None, None], float("-inf"))
    p = torch.nan_to_num(torch.softmax(s, dim=-1))
    return torch.einsum("bkgts,bskd->btkgd", p, V).reshape(B, tq, D)


@pytest.mark.parametrize("B,tq,kvh,qp", [(1, 4, 1, [700]), (2, 4, 1, [3, 100000]), (4, 8, 2, [511, 512, 513, -1]),
                                         (3, 4, 1, [0, -1, 1300])])
def test_local_decode_attn(B, tq, kvh, qp):
    """NKI local decode attention core == the engine's torch formula (window 512, padded rows / slots)."""
    from merlin.serving.ergo.neuron.ops import attn_local as AL

    torch.manual_seed(0)
    D, S, nsl = R.D, 512, 4096
    Kp = torch.randn(nsl, kvh, D).to(torch.bfloat16)
    Vp = torch.randn(nsl, kvh, D).to(torch.bfloat16)
    q = torch.randn(B, tq, D) * 2
    scr = nsl - 1
    sr = torch.full((B, S), scr, dtype=torch.long)
    kp = torch.full((B, S), 1 << 30, dtype=torch.long)
    qpos = torch.tensor(qp).reshape(B, 1)
    for b, p in enumerate(qp):
        if p < 0:
            continue
        lo = max(0, p - 511)
        n = p + 1 - lo
        sr[b, :n] = torch.randperm(nsl - 1)[:n]
        kp[b, :n] = torch.arange(lo, p + 1)
    scale = R.SCALE
    want = _local_ref(q.bfloat16().float(), Kp, Vp, sr, kp, qpos, scale)
    args = AL.local_decode_args(q, Kp, Vp, sr, kp, qpos, scale)
    o = nki.simulate(nki.jit(AL.local_decode_attn_kernel))[2](**AD.to_numpy(args))
    got = _t(o).reshape(B, tq, D)
    for b, p in enumerate(qp):
        if p < 0:
            assert float(got[b].abs().max()) == 0.0
        else:
            assert _rel(got[b], want[b]) < TOL, (b, _rel(got[b], want[b]))


def _engine_local_decode(xr, w_norm, wqkv, q_norm, k_norm, cos, sin, qpos, sw, sr, kp, wo_T, Kp, Vp, tq, eps, scale):
    """neuron_ops.attn_body for a local decode launch (Tq = 1), bf16 matmuls as on device; mutates Kp / Vp."""
    def rms(x, w):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w

    def rope(x, c, s):
        x1, x2 = x[..., ::2], x[..., 1::2]
        rot = torch.stack([-x2, x1], dim=-1).flatten(-2)
        return x * c.unsqueeze(-2) + rot * s.unsqueeze(-2)

    B, D = xr.shape[0], Kp.shape[-1]
    h = rms(xr, w_norm).to(torch.bfloat16)
    qkv = (h @ wqkv.T).float()
    q = rms(qkv[:, :tq * D].view(-1, tq, D), q_norm)
    k = rms(qkv[:, tq * D:(tq + 1) * D].view(-1, 1, D), k_norm)
    v = qkv[:, (tq + 1) * D:].view(-1, 1, D)
    q, k = rope(q, cos, sin), rope(k, cos, sin)
    Kp.index_copy_(0, sw, k.to(Kp.dtype))
    Vp.index_copy_(0, sw, v.to(Vp.dtype))
    S = sr.shape[1]
    K = Kp.index_select(0, sr.reshape(-1)).view(B, S, 1, D).float()
    V = Vp.index_select(0, sr.reshape(-1)).view(B, S, 1, D).float()
    s = torch.einsum("btkgd,bskd->bkgts", q.view(B, 1, 1, tq, D), K) * scale
    m = (kp[:, None, :] <= qpos[:, :, None]) & (kp[:, None, :] > qpos[:, :, None] - 512)
    p = torch.nan_to_num(torch.softmax(s.masked_fill(~m[:, None, None], float("-inf")), dim=-1))
    o = torch.einsum("bkgts,bskd->btkgd", p, V).reshape(B, tq * D)
    return (o.to(torch.bfloat16) @ wo_T).float()


@pytest.mark.parametrize("qp,gam", [([700], False), ([5, 1300, 511, 512], False),
                                    ([127, -1, -1], False), ([5, 1300, -1, 512], True),
                                    ([900] + [-1] * 7, False)])
def test_fused_local_block(qp, gam):
    """nkilib attention_block_tkg (interleaved RoPE, engine pool / window conventions) == attn_body's local decode."""
    from merlin.serving.ergo.neuron.ops import attn_local as AL
    from merlin.serving.ergo.reference.ops import rope_cos_sin

    torch.manual_seed(0)
    B, Hd, tq, D, npg = len(qp), 512, 4, 128, 48
    eps, scale = 1e-6, 128 ** -0.5
    nsl = npg * 128
    Kp0 = (torch.randn(nsl, 1, D) * 0.5).bfloat16()
    Vp0 = torch.randn(nsl, 1, D).bfloat16()
    xr = torch.randn(B, Hd)
    w_norm = 1 + 0.1 * torch.randn(Hd)
    wqkv = (torch.randn((tq + 2) * D, Hd) / Hd ** 0.5).bfloat16()
    wo_T = (torch.randn(tq * D, Hd) / (tq * D) ** 0.5).bfloat16()
    q_norm, k_norm = 1 + 0.1 * torch.randn(D), 1 + 0.1 * torch.randn(D)
    scr = nsl - 1
    S = 512
    sr = torch.full((B, S), scr, dtype=torch.long)
    kp = torch.full((B, S), 1 << 30, dtype=torch.long)
    sw = torch.full((B,), scr, dtype=torch.long)
    pagesof = torch.randperm(npg - 1)
    qpos = torch.tensor(qp).reshape(B, 1)
    for b, p in enumerate(qp):
        if p < 0:
            continue
        lp = pagesof[b * 11:(b + 1) * 11]  # this row's positional local pages (page j of positions j*128..)
        base = max(0, p - 511) // 128
        sl = lambda pos: lp[pos // 128 - base] * 128 + pos % 128  # noqa: E731
        lo = max(0, p - 511)
        kpos = torch.arange(lo, p + 1)
        sr[b, :len(kpos)] = sl(kpos)
        kp[b, :len(kpos)] = kpos
        sw[b] = sl(torch.tensor(p))
    cos, sin = rope_cos_sin(qpos.reshape(-1).clamp(min=0), D, 10000.0)
    h = (xr * torch.rsqrt(xr.pow(2).mean(-1, keepdim=True) + eps) * w_norm)
    Kr, Vr = Kp0.clone(), Vp0.clone()
    want = _engine_local_decode(xr, w_norm, wqkv, q_norm, k_norm, cos, sin, qpos, sw, sr, kp, wo_T, Kr, Vr, tq, eps,
                                scale)
    a = AL.fused_local_args(xr if gam else h, wqkv.t().contiguous(), q_norm, k_norm, cos, sin, qpos, sw, sr, wo_T,
                            Kp0.clone(), Vp0.clone(), tq, gamma=w_norm if gam else None)
    tol = TOL
    out, Kn, Vn = nki.simulate(nki.jit(AL.fused_local_kernel))[2](**AD.to_numpy(a), eps=eps, scale=scale)
    got = _t(out)
    for b, p in enumerate(qp):
        if p < 0:
            continue
        print("FUSED", b, p, _rel(got[b], want[b]), float(want[b].norm()), float(got[b].norm()))
        assert _rel(got[b], want[b]) < tol, (b, p, _rel(got[b], want[b]))
        s = int(sw[b])
        assert _rel(_t(Kn).reshape(-1, D)[s], Kr[s, 0].float()) < tol
        assert _rel(_t(Vn).reshape(-1, D)[s], Vr[s, 0].float()) < tol
    if min(qp) < 0:  # padded rows (slot -1 = skip): the shared scratch slot keeps its contents
        assert torch.equal(_t(Kn).reshape(-1, D)[scr], Kp0[scr, 0].float())
        assert torch.equal(_t(Vn).reshape(-1, D)[scr], Vp0[scr, 0].float())


@pytest.mark.parametrize("p0", [700, 509, 126])
def test_fused_local_verify(p0):
    """local_attn=fused_v (dspark verify): S = 4 tokens at p0 .. p0+3 as row 0 of 4 DP groups (+ 1 pad row each);
    every group writes all 4 tokens' K / V (gathered) then attends with the nkilib block (no in-kernel write):
    == attn_body's gathered-branch math per group; pad rows write scratch only."""
    from merlin.serving.ergo.neuron.ops import attn_local as AL
    from merlin.serving.ergo.reference.ops import rope_cos_sin

    torch.manual_seed(2)
    dp, B, Hd, tq, D, npg = 4, 2, 512, 4, 128, 24
    eps, scale = 1e-6, 128 ** -0.5
    nsl = npg * 128
    scr = nsl - 1
    Kp0 = (torch.randn(nsl, 1, D) * 0.5).bfloat16()
    Vp0 = torch.randn(nsl, 1, D).bfloat16()
    wqkv_T = (torch.randn(Hd, (tq + 2) * D) / Hd ** 0.5).bfloat16()
    wo_T = (torch.randn(tq * D, Hd) / (tq * D) ** 0.5).bfloat16()
    q_norm, k_norm = 1 + 0.1 * torch.randn(D), 1 + 0.1 * torch.randn(D)
    lp = torch.randperm(npg - 1)[:12]  # the request's ring pages (positional), the same in every group's ring
    base = max(0, p0 - 511) // 128
    slot = lambda pos: int(lp[pos // 128 - base]) * 128 + pos % 128  # noqa: E731
    hs = torch.randn(dp, B, Hd)
    pos = torch.tensor([[p0 + g, -1] for g in range(dp)])  # [dp, B]: row 0 real, row 1 pad
    cos_all, sin_all = rope_cos_sin(pos.reshape(-1).clamp(min=0), D, 1e6)
    cos_all, sin_all = cos_all.view(dp, B, D), sin_all.view(dp, B, D)

    def kv_of(g):  # the group's rows' K / V as the torch path computes them
        kv = (hs[g].bfloat16() @ wqkv_T[:, tq * D:]).float()
        k = kv[:, :D].view(B, 1, D)
        k = k * torch.rsqrt(k.pow(2).mean(-1, keepdim=True) + eps) * k_norm
        x1, x2 = k[..., ::2], k[..., 1::2]
        k = k * cos_all[g].unsqueeze(-2) + torch.stack([-x2, x1], dim=-1).flatten(-2) * sin_all[g].unsqueeze(-2)
        return k, kv[:, D:].view(B, 1, D)
    kg = torch.cat([kv_of(g)[0] for g in range(dp)])
    vg = torch.cat([kv_of(g)[1] for g in range(dp)])
    sw = torch.tensor([slot(p0 + g) if b == 0 else scr for g in range(dp) for b in range(B)])
    for g in range(dp):
        calls = []

        def ag(t, name, calls=calls):  # stub all-gather over attn_dp: K first, then V
            calls.append(name)
            return (kg if len(calls) == 1 else vg).to(t.dtype)
        q = p0 + g
        S = 512
        sr = torch.full((B, S), scr, dtype=torch.long)
        lo = max(0, q - 511)
        kpos = torch.arange(lo, q + 1)
        sr[0, :len(kpos)] = torch.tensor([slot(int(x)) for x in kpos])
        Kp, Vp = Kp0.clone(), Vp0.clone()
        out = AL.fused_local_verify(hs[g], wqkv_T, q_norm, k_norm, cos_all[g], sin_all[g], pos[g].view(B, 1), sw, sr,
                                    wo_T, Kp, Vp, tq, eps, scale, ag)
        assert calls == ["attn_dp", "attn_dp"]
        ref = AL._verify_ref(hs[g], wqkv_T, q_norm, cos_all[g], sin_all[g], pos[g].view(B, 1), sr, wo_T, Kp, Vp, tq,
                             eps, scale)
        e = _rel(out[0], ref[0])
        print("VERIFY", g, q, e)
        assert e < TOL, (g, q, e)
        # the pool: the 4 tokens' K / V at their slots, scratch = the pad rows', nothing else touched
        for gg in range(dp):
            s_ = slot(p0 + gg)
            assert torch.equal(Kp[s_], kg[gg * B].to(Kp.dtype)) and torch.equal(Vp[s_], vg[gg * B].to(Vp.dtype))
        touched = set(int(x) for x in sw)
        mask = torch.ones(nsl, dtype=torch.bool)
        mask[list(touched)] = False
        assert torch.equal(Kp[mask], Kp0[mask]) and torch.equal(Vp[mask], Vp0[mask])


@pytest.mark.parametrize("window,RT,N,kvh,fill,kt", [(4096, 4224, 3, 1, 5000, 1), (1024, 1152, 3, 1, 700, 1),
                                                     (1024, 1152, 4, 2, 3000, 0), (4096, 4224, 3, 1, 60, 1),
                                                     (8192, 8320, 3, 1, 20000, 1), (16384, 16512, 3, 1, 40000, 1),
                                                     (16384, 16512, 3, 1, 9000, 1)])  # 2 / 4 / 4 chunks
def test_ring_attn(window, RT, N, kvh, fill, kt):
    """DSPARK drafter ring attention (ops/attn_draft.py) == prop_layers' torch einsums: ring slots by stored position
    (window bound, stale / free slots), the block's own keys causal."""
    from merlin.serving.ergo.neuron.ops import attn_draft as AD2

    torch.manual_seed(3)
    gq, D = 4, 128
    ring = RT - 1
    apos = fill  # positions < apos are context in the ring; the block is apos .. apos + N - 1
    RP = torch.full((RT,), -(1 << 30), dtype=torch.long)
    lo = max(0, apos - ring)
    for p in range(lo, apos):
        RP[p % ring] = p
    RP[(apos + 1) % ring] = apos + 1 if apos + 1 - ring < lo else RP[(apos + 1) % ring]  # a stale future row
    Kr = (torch.randn(RT, kvh, D) * 0.5).bfloat16()
    RV = torch.randn(RT, kvh, D).bfloat16()
    RK = Kr.permute(1, 2, 0).contiguous() if kt else Kr
    qg = torch.randn(N, kvh, gq, D)
    kk = torch.randn(N, kvh, D) * 0.5
    v = torch.randn(N, kvh, D)
    qpos = torch.arange(apos, apos + N)
    scale = D ** -0.5
    want = AD2.ring_attn_ref(qg, RK, RV, RP, kk, v, torch.tensor([apos]), qpos, window, scale)
    got = AD2.ring_attn(qg, RK, RV, RP, kk, v, torch.tensor([apos]), qpos, window, scale)
    for n in range(N):
        e = _rel(got[n], want[n])
        print("RING", window, n, e)
        assert e < TOL, (n, e)


def test_prefill_cp_flat_batched_groups():
    """cp_prefill_flat's device path: ONE flat-kernel call over 4 groups' rows (per-row bounds: each group's valid
    keys in the shared chunk) == 4 per-group calls (rows are independent; bounds carry the groups' prefixes)."""
    from merlin.serving.ergo.neuron.ops import attn_prefill_cp as PC

    torch.manual_seed(5)
    tq, Tq, ng, L = 4, 128, 4, 1024
    attn = nki.simulate(nki.jit(PC.prefill_cp_flat_kernel))
    kf = (torch.randn(1, L, R.D) * 0.5).to(torch.bfloat16)
    vf = torch.randn(1, L, R.D).to(torch.bfloat16)
    qs = [(torch.randn(tq, Tq, R.D) * R.SCALE * 2).to(torch.bfloat16) for _ in range(ng)]
    ends = [300, 560, 800, 1024]  # each group's piece sees a longer prefix (one request's later pieces)
    bms = [torch.clamp(torch.arange(Tq).float() + e - Tq, 0, L).reshape(1, Tq, 1).expand(tq, Tq, 1).contiguous()
           for e in ends]
    one = attn[2](q=_np(torch.cat(qs, 1)), k=_np(kf), v=_np(vf), bound_min=np.zeros((tq, ng * Tq, 1), np.float32),
                  bound_max=torch.cat(bms, 1).numpy())
    o1, nm1, ss1 = _t(one[0]), _t(one[1]), _t(one[2])
    for g in range(ng):
        o, nm, ss = attn[2](q=_np(qs[g]), k=_np(kf), v=_np(vf), bound_min=np.zeros((tq, Tq, 1), np.float32),
                            bound_max=bms[g].numpy())
        ob = o1[:, g * Tq:(g + 1) * Tq]
        mb = nm1.reshape(tq, -1)[:, g * Tq:(g + 1) * Tq] if nm1.shape[1] != 128 else \
            nm1.permute(0, 2, 1).reshape(tq, -1)[:, g * Tq:(g + 1) * Tq]
        mg = _t(nm).permute(0, 2, 1).reshape(tq, -1)
        assert _rel(ob, _t(o)) < 1e-3, (g, _rel(ob, _t(o)))
        assert torch.allclose(mb, mg, atol=1e-3), g


@pytest.mark.parametrize("n,store", [(5, "u8"), (130, "u8"), (130, "i32")])
def test_page_gather_dq(n, store):
    """FP8 pages + per-token scales gathered and dequantized in-kernel == cp_attn's torch path (fp8 -> fp32 * scale ->
    bf16), bitwise; -1 / out-of-range ids skipped (zeros). store "i32": the pool held as int32 words [P, PAGE, D / 4]."""
    from merlin.serving.ergo.neuron.ops import kv_pages as KP

    torch.manual_seed(6)
    P, D = 40, R.D
    x = torch.randn(P, R.PAGE, D) * 3
    x8, s = R.kv_quant(x)  # per-token scales [P, PAGE]
    ids = torch.randint(0, P, (n, 1)).int()
    ids[1, 0] = -1
    want = (x8.float() * s[..., None])[ids.clamp(min=0).reshape(-1).long()].to(torch.bfloat16)
    want[1] = 0
    got = nki.simulate(nki.jit(KP.page_gather_dq_kernel))[2](
        pool=x8.contiguous().view(torch.uint8).view(torch.int32).numpy() if store == "i32" else
        x8.contiguous().view(torch.uint8).numpy().view(__import__("ml_dtypes").float8_e4m3),
        scales=s.float().numpy(), ids=ids.numpy())
    got = torch.from_numpy(np.asarray(got).astype(np.float32))
    assert torch.equal(got, want.float()), float((got - want.float()).abs().max())


@pytest.mark.parametrize("S,fp8,base,loop", [(4, False, [20000, 40000, 300, 0], "rows"),
                                             (4, True, [70000, 16383, 129, 5], "rows"),
                                             (2, False, [33000, 1, 0, 16384], "rows"),
                                             (4, True, [70000, 16383, 129, 5], "merged"),
                                             (1, False, [40000, 17000, 1, 50000, 0], "merged"),
                                             (2, True, [33000, 1, 0, 16384], "merged")])
def test_decode_gather_shared(S, fp8, base, loop):
    """attn: decode_gather_dyn with S > 1 (a DSPARK verify block's S pieces share one gather per fold): groups of S
    consecutive rows over ONE page table, row s of a group sees base + s keys (its piece's causal prefix); a group with
    base 0 except its first row is a plain decode row padded to S. == attention per row over its own keys. loop
    "merged": one fori_loop over all groups (the longest group's trips)."""
    from merlin.serving.ergo.neuron.ops import attn_cp as CP
    from merlin.serving.ergo.neuron.ops import attn_decode_long as DL

    torch.manual_seed(5)
    G, H = len(base), 4
    lens = []
    for g, L in enumerate(base):
        lens += [L] + ([0] * (S - 1) if g == len(base) - 1 and S > 1 else [L + s for s in range(1, S)])
    B = G * S
    n = -(-(max(lens)) // 16384) * 128
    P = G * n + 3
    K, V = _pools(P, seed=17)
    Kd, Vd, sc = K, V, {}
    if fp8:
        K = K.float() * torch.rand(P, R.PAGE, 1) * 3
        V = V.float() * torch.rand(P, R.PAGE, 1) * 5
        K8, Ks = R.kv_quant(K)
        V8, Vs = R.kv_quant(V)
        Kd, Vd, K, V, sc = R.kv_dequant(K8, Ks), R.kv_dequant(V8, Vs), K8, V8, dict(Ks=Ks, Vs=Vs)
    table = torch.randperm(P)[:G * n].reshape(G, n).int()
    lt = torch.tensor(lens)
    q = torch.randn(B, H, R.D) * 2
    args = DL.gather_args_dyn(q, K, V, table, lt, n, S=S, **sc)
    o, m, l = nki.simulate(nki.jit(DL.decode_gather_dyn_kernel))[2](**AD.to_numpy(args), S=S,
                                                                 TOK=min(64, 512 // (S * H)), loop=loop)
    got = torch.nan_to_num(CP.merge(DL.unpack(_t(o), _t(m), _t(l), B, H)))
    for b in range(B):
        if lens[b] == 0:
            continue
        kp = torch.arange(lens[b])
        kk, vv = R.read_kv(Kd, Vd, R.slots_of(table[b // S], kp, False))
        want = R.attend(q[b:b + 1], kp[-1:], kk, vv, kp, False)[0]
        assert _rel(got[b], want) < TOL, (b, _rel(got[b], want))


@pytest.mark.parametrize("fp8,merge", [(False, False), (True, False), (True, True)])
def test_cp_shared_verify_rows(fp8, merge, monkeypatch):
    """cp_attn SHARED_S (batched DSPARK verify blocks): decode_index groups a rid's consecutive verify pieces into one
    kernel group over the longest piece's pages. (1) torch path: every row's partial == the ungrouped index's, on every
    rank of a gated-split CP4 x pair-2 map, rep and spl parts; (2) the device index through decode_gather_dyn (S 4, NKI
    simulator) == the torch path. merge: with ERGO_CP_SPL_MERGE (the one-part split step)."""
    from merlin.serving.ergo.neuron.engine import cp_attn as CPA
    from merlin.serving.ergo.neuron.engine.batch import SeqRows
    from merlin.serving.ergo.neuron.engine.stripes import StripeMap
    from merlin.serving.ergo.neuron.ops import attn_cp as CP
    from merlin.serving.ergo.neuron.ops import attn_decode_long as DL

    sm = StripeMap(4, 64, sp=2, j0=16, R=20)
    monkeypatch.setattr(CPA, "SPL_MERGE", merge)
    monkeypatch.setattr(CPA, "DYN_FLAT_SHARED", 0)  # covers decode_gather_dyn S; flat-shared tested below

    def pages_of(end):
        count, pages = {}, []
        for j in range(-(-end // 128)):
            k = sm.key(j)
            pages.append(sm.page_id(k, count.get(k, 0) + 3 * (j % 2)))
            count[k] = count.get(k, 0) + 1
        return pages

    def piece(rid, g, pos):
        return SeqRows(rid, g, pos, [5], pages_of(pos + 1), 0, [0], True)

    B, S, D = 8, 4, R.D
    per_group = [[piece(0, 0, 9000 + s) for s in range(4)] + [piece(1, 0, 300)],
                 [piece(2, 1, 4094 + s) for s in range(4)] + [piece(5 + i, 1, 700 * i + 3) for i in range(3)],
                 [piece(3, 2, 2047 + s) for s in range(3)] + [piece(4, 2, 5)],
                 [piece(9 + i, 3, 1000 * i + 2500) for i in range(3)]]  # 11 runs > Bt / S: plain rows in groups too
    gp = 64
    torch.manual_seed(2)
    Kp = (torch.randn(gp * R.PAGE, 1, D) * 0.5).to(torch.bfloat16)
    Vp = torch.randn(gp * R.PAGE, 1, D).to(torch.bfloat16)
    sc = None
    if fp8:
        K8, Ks = R.kv_quant(Kp.float().view(gp, R.PAGE, D))
        V8, Vs = R.kv_quant(Vp.float().view(gp, R.PAGE, D))
        Kp, Vp = K8.reshape(-1, 1, D), V8.reshape(-1, 1, D)
        sc = (Ks.reshape(-1), Vs.reshape(-1))
    Bt = 4 * B
    for g in range(4):
        for u in range(2):
            for part in ("rep", "spl"):
                hh = 4 if part == "rep" else 8
                qa = torch.randn(Bt, hh, D)
                res = {}
                for sh in (0, S):
                    monkeypatch.setattr(CPA, "SHARED_S", sh)
                    ix = CPA.decode_index(per_group, B, sm, g, u, gp, device=False)
                    if part not in ix:
                        continue
                    P_ = ix[part]
                    if sh:
                        assert "rdst" in P_, (g, u, part)
                    res[sh] = CPA._part_partial(qa, Kp, Vp, P_, "torch", sc, Bt)
                if not res:
                    continue
                for a, b_ in zip(res[0], res[S]):
                    assert torch.allclose(a, b_, atol=1e-5), (g, u, part, float((a - b_).abs().max()))
                if g == 1 and u == 1:  # device index through the kernel (simulator) == the torch path
                    monkeypatch.setattr(CPA, "SHARED_S", S)
                    ixd = CPA.decode_index(per_group, B, sm, g, u, gp, device=True, fixed_pages=128)
                    Pd = ixd[part]
                    assert "sgrp" in Pd and Pd["sgrp"].shape[0] == S
                    q_sel = qa.index_select(0, Pd["ridx"])
                    args = dict(qT=q_sel.reshape(-1, D).t().contiguous().to(torch.bfloat16),
                                K=Kp.view(-1, R.PAGE, D), V=Vp.view(-1, R.PAGE, D), pagesR=Pd["pagesR"],
                                lens=Pd["lensT"])
                    if sc is not None:
                        args.update(Ks=sc[0].view(-1, R.PAGE).float(), Vs=sc[1].view(-1, R.PAGE).float())
                    o, m, l = nki.simulate(nki.jit(DL.decode_gather_dyn_kernel))[2](**AD.to_numpy(args), S=S,
                                                                                 TOK=512 // (S * hh))
                    npg, Bk = _t(o).shape[0], Pd["ridx"].shape[0]
                    od, md, ld = CPA.lse_combine(_t(o).view(npg, Bk, hh, D), _t(m).view(npg, Bk, hh),
                                                 _t(l).view(npg, Bk, hh), 0)
                    od, md, ld = (x[:Bt] for x in CPA._scatter(od, md, ld, Pd["rdst"], Bt + Bk))
                    ot = res[S][0] / res[S][2].clamp(min=1e-30)[..., None]
                    odn = od / ld.clamp(min=1e-30)[..., None]
                    live = res[S][2].sum(-1) > 0
                    assert _rel(odn[live], ot[live]) < TOL, (part, _rel(odn[live], ot[live]))
    # two group buckets: runs <= Bt / S -> G = Bt / S (no plain-row room; Bt kernel rows), else Bt / S + dp (S - 1)
    monkeypatch.setattr(CPA, "SHARED_S", S)
    small = [per_group[0], per_group[1][:4], per_group[2], []]  # 5 runs <= 8
    for pg_, want in ((small, Bt), (per_group, (Bt // S + 4 * (S - 1)) * S)):
        ixs = CPA.decode_index(pg_, B, sm, 0, 0, gp, device=True, fixed_pages=128)
        assert all(ixs[p_]["ridx"].shape[0] == want for p_ in ("rep", "spl") if p_ in ixs), want
    # too many runs for the overflow bucket (one block + many plain rows: rids near their budget decode plain): the
    # plain index (dspark's case), not an assert
    crowd = [[piece(0, 0, 9000 + s) for s in range(4)] + [piece(20 + i, 0, 600 * i + 50) for i in range(4)]] + \
        [[piece(30 + 8 * g_ + i, g_, 700 * i + 90 * g_ + 7) for i in range(8)] for g_ in (1, 2, 3)]  # 29 runs > 20
    ixc = CPA.decode_index(crowd, B, sm, 0, 0, gp, device=True, fixed_pages=128)
    assert all("sgrp" not in ixc[p_] and "rdst" not in ixc[p_] for p_ in ("rep", "spl") if p_ in ixc)
    # stacked ahead-verify variants (shape_seqs given): always the plain index (one structure for every variant)
    monkeypatch.setattr(CPA, "SHARED_S", S)
    ixa = CPA.decode_index(per_group, B, sm, 1, 1, gp, device=True, fixed_pages=128,
                           shape_seqs=[s_ for v in per_group for s_ in v])
    assert all("sgrp" not in ixa[p_] for p_ in ("rep", "spl") if p_ in ixa)


@pytest.mark.parametrize("lens,R,fp8,H,lnc", [([300, 0, 5000, 16384, 128, 9000], 2, False, 4, 2),
                                              ([300, 0, 5000, 16384, 128, 9000], 1, False, 4, 1),
                                              ([8192, 8192, 8191, 1, 0, 0, 20000, 3], 2, True, 4, 2),
                                              ([40000, 7, 0, 2000, 70000], 2, True, 8, 2),
                                              ([40000, 7, 0, 2000, 70000], 1, True, 8, 2), ([0, 0], 2, True, 4, 2)])
def test_decode_gather_flat(lens, R, fp8, H, lnc):
    """decode_gather_flat_kernel per-row [o | m | l] == flat_ref (exact attention over chunks) across R, FP8, LNC."""
    from merlin.serving.ergo.neuron.ops import attn_decode_long as DL

    torch.manual_seed(12)
    D, P, n_pages = 128, 64, 1024
    Br = len(lens)
    Kp, Vp = torch.randn(P, 128, D) * 0.5, torch.randn(P, 128, D)
    Ks = Vs = None
    if fp8:
        Ks, Vs = torch.rand(P, 128) * 0.02 + 0.005, torch.rand(P, 128) * 0.02 + 0.005
        K8 = (Kp / Ks[..., None]).clamp(-240, 240).to(torch.float8_e4m3fn)
        V8 = (Vp / Vs[..., None]).clamp(-240, 240).to(torch.float8_e4m3fn)
    else:
        K8, V8 = Kp.bfloat16(), Vp.bfloat16()
    perm = torch.randperm(P)
    locs = [[int(perm[(b * 7 + k) % P]) for k in range(-(-n // 128))] for b, n in enumerate(lens)]
    q = torch.randn(Br, H, D) * D ** -0.5
    fx = DL.flat_index(locs, lens, Br, n_pages, R, n_prg=lnc)
    a = DL.flat_args(q, K8, V8, fx, Ks=Ks, Vs=Vs)
    TOK = min(64, 512 // (R * H))
    out = _t(nki.simulate(nki.jit(DL.decode_gather_flat_kernel))[lnc](**AD.to_numpy(a), TOK=TOK))
    ref = DL.flat_ref(**a)
    o, m, l = DL.flat_finish(out, fx["has"])
    ro, rm, rl = DL.flat_finish(ref, fx["has"])
    for b, n in enumerate(lens):
        if n == 0:
            assert (l[b] == 0).all() and torch.isfinite(o[b]).all()
            continue
        att, rat = o[b] / l[b][:, None], ro[b] / rl[b][:, None]
        assert _rel(att, rat) < 1e-2, (b, _rel(att, rat))
        assert _rel(l[b] * torch.exp(m[b]), rl[b] * torch.exp(rm[b])) < 1e-2


@pytest.mark.parametrize("R", [1, 2])
def test_flat_partial_engine_index(monkeypatch, R):
    """cp_attn._decode_part flat index for multi-chunk rows through decode_partial (nki.simulate) == kslot math."""
    from merlin.serving.ergo.neuron.engine import cp_attn as CPA

    torch.manual_seed(13)
    D, h, P, n, Bt = 128, 4, 700, 512, 8
    Kp = (torch.randn(P * 128, 1, D) * 20).clamp(-240, 240).to(torch.float8_e4m3fn)
    Vp = (torch.randn(P * 128, 1, D) * 20).clamp(-240, 240).to(torch.float8_e4m3fn)
    sc = (torch.rand(P * 128) * 0.02 + 0.005, torch.rand(P * 128) * 0.02 + 0.005)
    lens = [40000, 17000, 0, 65536, 33000, 5, 0, 20000]
    perm = torch.randperm(P - 1)
    locs = [[int(perm[(b * 97 + k) % (P - 1)]) for k in range(-(-x // 128))] for b, x in enumerate(lens)]
    monkeypatch.setattr(CPA, "DYN_FLAT", R)
    ix = CPA._decode_part(list(range(Bt)), locs, lens, Bt, P, False, (Bt, n, False))
    assert "pagesI" in ix and "kslot" in ix
    monkeypatch.setenv("ERGO_FLAT_SIM", "1")
    monkeypatch.setenv("ERGO_FLAT_CHECK", "1")
    q = torch.randn(Bt, h, D) * D ** -0.5
    CPA.FLAT_LOG.clear()
    CPA.decode_partial(q, Kp, Vp, ix, "torch", sc)
    assert CPA.FLAT_LOG and CPA.FLAT_LOG[-1] < 1e-2, CPA.FLAT_LOG


@pytest.mark.parametrize("H,lnc,S,banks", [(4, 2, 4, 1), (8, 2, 4, 1), (4, 1, 4, 1), (4, 2, 6, 1), (4, 1, 6, 1),
                                           (4, 2, 7, 2), (4, 1, 7, 2), (4, 2, 4, 2), (8, 2, 6, 2)])
def test_decode_gather_flat_shared(H, lnc, S, banks):
    """decode_gather_flat_kernel over SHARED_S verify groups (incl. 2 PSUM banks at S=7/6/4) matches flat_ref & exact."""
    from merlin.serving.ergo.neuron.engine import cp_attn as CPA
    from merlin.serving.ergo.neuron.ops import attn_decode_long as DL

    torch.manual_seed(14)
    D, P, n_pages = 128, 80, 512
    glens = [[20000 + s for s in range(S)], [300, 301] + [0] * (S - 2), [0] * S, [40000 + s for s in range(S)]]
    Br = len(glens) * S
    lens = [x for g in glens for x in g]
    Kp, Vp = torch.randn(P, 128, D) * 0.5, torch.randn(P, 128, D)
    Ks, Vs = torch.rand(P, 128) * 0.02 + 0.005, torch.rand(P, 128) * 0.02 + 0.005
    K8 = (Kp / Ks[..., None]).clamp(-240, 240).to(torch.float8_e4m3fn)
    V8 = (Vp / Vs[..., None]).clamp(-240, 240).to(torch.float8_e4m3fn)
    perm = torch.randperm(P)
    glocs = [[int(perm[(j * 11 + k) % P]) for k in range(-(-max(g) // 128))] for j, g in enumerate(glens)]
    q = torch.randn(Br, H, D) * D ** -0.5
    fx = DL.flat_index(glocs, lens, Br, n_pages, 1, n_prg=lnc, S=S)
    a = DL.flat_args(q, K8, V8, fx, Ks=Ks, Vs=Vs)
    TOK = CPA.flat_tok(1, S, H, banks)
    out = _t(nki.simulate(nki.jit(DL.decode_gather_flat_kernel))[lnc](
        **AD.to_numpy(a), TOK=TOK, **(dict(banks=banks) if banks > 1 else {})))
    o, m, l = DL.flat_finish(out, fx["has"])
    ro, rm, rl = DL.flat_finish(DL.flat_ref(**a), fx["has"])
    for b, n in enumerate(lens):
        if n == 0:
            assert (l[b] == 0).all()
            continue
        j = b // S
        slots = (torch.tensor(glocs[j])[:, None] * 128 + torch.arange(128)).reshape(-1)[:n]
        Kx = K8.float().reshape(-1, D)[slots] * Ks.reshape(-1)[slots, None]
        Vx = V8.float().reshape(-1, D)[slots] * Vs.reshape(-1)[slots, None]
        ex = torch.softmax(q[b].bfloat16().float() @ Kx.t(), -1) @ Vx
        assert _rel(o[b] / l[b][:, None], ro[b] / rl[b][:, None]) < 1e-2
        assert _rel(o[b] / l[b][:, None], ex) < 1e-2, (b, _rel(o[b] / l[b][:, None], ex))


@pytest.mark.parametrize("S,banks", [(4, 1), (6, 1), (7, 2)])
def test_flat_partial_engine_shared(monkeypatch, S, banks):
    """cp_attn._decode_part_shared flat index through _part_partial (nki.simulate) == kslot math."""
    from merlin.serving.ergo.neuron.engine import cp_attn as CPA

    torch.manual_seed(15)
    D, h, P, n, Bt = 128, 4, 700, 512, 4 * S
    Kp = (torch.randn(P * 128, 1, D) * 20).clamp(-240, 240).to(torch.float8_e4m3fn)
    Vp = (torch.randn(P * 128, 1, D) * 20).clamp(-240, 240).to(torch.float8_e4m3fn)
    sc = (torch.rand(P * 128) * 0.02 + 0.005, torch.rand(P * 128) * 0.02 + 0.005)
    lens = ([33000 + s for s in range(S)] + [9000] + [0] * (S - 1)
            + [17000 + s for s in range(S - 1)] + [0] + [500] + [0] * (S - 1))
    perm = torch.randperm(P - 1)
    locs = [[int(perm[(b // S * 97 + k) % (P - 1)]) for k in range(-(-x // 128))] for b, x in enumerate(lens)]
    runs = [list(range(S)), [S], list(range(2 * S, 3 * S - 1)), [3 * S]]
    monkeypatch.setattr(CPA, "FLAT_BANKS", banks)
    monkeypatch.setattr(CPA, "DYN_FLAT", 1)
    monkeypatch.setattr(CPA, "DYN_FLAT_SHARED", 1)
    ix = CPA._decode_part_shared(runs, locs, lens, Bt, P, False, (Bt, n, False), S, 4)
    assert "pagesI" in ix and "kslot" in ix
    monkeypatch.setenv("ERGO_FLAT_SIM", "1")
    monkeypatch.setenv("ERGO_FLAT_CHECK", "1")
    q = torch.randn(Bt, h, D) * D ** -0.5
    CPA.FLAT_LOG.clear()
    CPA._part_partial(q, Kp, Vp, ix, "torch", sc, Bt)
    assert CPA.FLAT_LOG and CPA.FLAT_LOG[-1] < 1e-2, CPA.FLAT_LOG


@pytest.mark.parametrize("h,Tq,C,sec_pages,neg1,bmode,store", [
    (4, 128, 4, 64, False, "ramp", "f8"),          # C=4 single-core fallback
    (4, 256, 8, 64, False, "ramp", "f8"),          # C=8 LNC2 K-sharded, 1 section/core
    (4, 256, 16, 4, True, "mixed_zero", "f8"),     # multi-section + -1 pad pages + bmax=0 rows
    (3, 128, 24, 4, True, "ramp", "i32"),          # odd heads + 3 sections/core + int32-packed FP8
    (8, 256, 16, 8, True, "partial", "f8"),        # 8 heads + partial mid-page chunk bounds
    (2, 128, 16, 4, False, "all_zero", "f8"),      # all-empty chunk (bmax == 0)
])
def test_prefill_cp_flat_fp8(h, Tq, C, sec_pages, neg1, bmode, store):
    """Fused FP8 paged gather + dequant + CP prefill attention (`prefill_cp_flat_fp8_kernel`) == unfused
    `page_gather_dq_kernel` + `prefill_cp_flat_kernel` across partial chunks, -1 pad pages, bmax=0 rows, and
    multi-section K-sharding (both raw FP8 and int32-packed FP8 pools)."""
    from merlin.serving.ergo.neuron.engine import cp_attn as CPA
    from merlin.serving.ergo.neuron.ops import attn_decode as AD
    from merlin.serving.ergo.neuron.ops import attn_prefill_cp as PC
    from merlin.serving.ergo.neuron.ops import kv_pages as KP

    torch.manual_seed(19)
    P, PG, D = 40, R.PAGE, R.D
    K_raw = torch.randn(P, PG, D) * 3.0
    V_raw = torch.randn(P, PG, D) * 3.0
    K8, Ks = R.kv_quant(K_raw)
    V8, Vs = R.kv_quant(V_raw)

    q = (torch.randn(h, Tq, D) * R.SCALE).to(torch.bfloat16)
    pg = torch.randint(0, P, (C,), dtype=torch.int32)
    if neg1:
        pg[1] = -1
        pg[-2:] = -1
    if bmode == "ramp":
        bm = torch.linspace(37, C * PG - 17, Tq)
    elif bmode == "partial":
        bm = torch.linspace(PG + 13, (C - 3) * PG + 59, Tq)
    elif bmode == "mixed_zero":
        bm = torch.linspace(0, C * PG, Tq)
        bm[:32] = 0.0
        bm[128:160] = 0.0
    else:
        bm = torch.zeros(Tq)

    pg_c1 = pg.reshape(C, 1)
    K_in = K8.contiguous().view(torch.uint8).view(torch.int32) if store == "i32" else K8
    V_in = V8.contiguous().view(torch.uint8).view(torch.int32) if store == "i32" else V8

    sim_dq = nki.simulate(nki.jit(KP.page_gather_dq_kernel))[2]
    sim_flat = nki.simulate(nki.jit(PC.prefill_cp_flat_kernel))[2]
    sim_fused = nki.simulate(nki.jit(PC.prefill_cp_flat_fp8_kernel))[2]

    kf = np.asarray(sim_dq(**AD.to_numpy(dict(pool=K_in, scales=Ks, ids=pg_c1))))
    vf = np.asarray(sim_dq(**AD.to_numpy(dict(pool=V_in, scales=Vs, ids=pg_c1))))
    bm_h = bm.reshape(1, Tq, 1).expand(h, Tq, 1).contiguous()
    o_ref, nm_ref, ss_ref = sim_flat(
        k=kf.reshape(1, C * PG, D),
        v=vf.reshape(1, C * PG, D),
        **AD.to_numpy(dict(q=q, bound_min=torch.zeros_like(bm_h), bound_max=bm_h)),
    )
    o_ref = _t(o_ref).permute(1, 0, 2)  # [Tq, h, D]
    m_ref = (-_t(nm_ref)).permute(0, 2, 1).reshape(h, -1)[:, :Tq].t()
    l_ref = _t(ss_ref).permute(0, 2, 1).reshape(h, -1)[:, :Tq].t()

    o_f, nm_f, ss_f = sim_fused(
        **AD.to_numpy(dict(
            q=q, K_pool=K_in, V_pool=V_in, K_scales=Ks, V_scales=Vs,
            pages=pg_c1, bound_max=bm.reshape(Tq, 1),
        )),
        sec_pages=sec_pages,
    )
    N, G = o_f.shape[0], Tq // PG
    o_n = _t(o_f)
    m_n = (-_t(nm_f)).reshape(N, PG, h, G).permute(0, 2, 3, 1).reshape(N, h, Tq)
    l_n = _t(ss_f).reshape(N, PG, h, G).permute(0, 2, 3, 1).reshape(N, h, Tq)
    o_got, m_got, l_got = CPA.lse_combine(o_n, m_n, l_n, 0)
    o_got, m_got, l_got = o_got.permute(1, 0, 2), m_got.t(), l_got.t()

    valid = bm > 0
    if valid.any():
        y_ref = o_ref[valid] / l_ref[valid].clamp_min(1e-30)[..., None]
        y_got = o_got[valid] / l_got[valid].clamp_min(1e-30)[..., None]
        assert _rel(y_got, y_ref) < TOL, _rel(y_got, y_ref)
        lse_ref = m_ref[valid] + torch.log(l_ref[valid].clamp_min(1e-30))
        lse_got = m_got[valid] + torch.log(l_got[valid].clamp_min(1e-30))
        assert float((lse_got - lse_ref).abs().max()) < 1e-2
    if (~valid).any():
        assert float(o_got[~valid].abs().max()) == 0.0
        assert float(l_got[~valid].abs().max()) == 0.0


LOCAL_PREFILL_CASES = [  # (Tq, n_real, s_start, tq, kvh, D)
    (128, 128, 0, 4, 1, 128),        # s=0 full
    (128, 60, 0, 4, 1, 128),         # s=0 partial
    (128, 0, 0, 4, 1, 128),          # empty / padding-only launch
    (128, 100, 135, 4, 1, 128),      # mid-page start < 512
    (256, 200, 511, 4, 1, 128),      # window boundary 511
    (256, 256, 512, 4, 1, 128),      # window boundary 512
    (256, 256, 639, 4, 1, 128),      # page boundary - 1 (l0 % 128 = 0)
    (256, 256, 640, 4, 1, 128),      # page boundary (l0 % 128 = 1)
    (256, 256, 641, 4, 1, 128),      # mid-page > 512 (6 active pages)
    (512, 377, 1000, 4, 1, 128),     # s > 512 mid-page partial
    (256, 173, 100000, 8, 2, 128),   # long context + multi-KV-head (kvh=2)
    (256, 200, 700, 4, 2, 32),       # D < 128
    (128, 90, 50, 1, 1, 128),        # nq=1, tq=1 (single program fallback)
    (384, 300, 400, 4, 1, 128),      # odd nq=3
]


@pytest.mark.parametrize("Tq,n_real,s_start,tq,kvh,D", LOCAL_PREFILL_CASES)
def test_local_prefill_attn(Tq, n_real, s_start, tq, kvh, D):
    """Banded sliding-window-512 local prefill NKI kernel == attn_body's torch local prefill across edge cases:
    s=0, mid-page starts, s > 512, wrapped ring pages with poisoned stale slots outside window, partial & empty."""
    from merlin.serving.ergo.neuron.ops import attn_local as AL

    torch.manual_seed(0)
    n_pages = 32
    nsl = n_pages * R.PAGE
    scr = (n_pages - 1) * R.PAGE
    # Fill pools with large poison values everywhere so any out-of-window / stale-slot leak blows up parity.
    Kp = torch.full((nsl, kvh, D), 30.0, dtype=torch.bfloat16)
    Vp = torch.full((nsl, kvh, D), -30.0, dtype=torch.bfloat16)
    q = torch.randn(Tq, tq, D) * 1.5

    l0 = max(0, s_start - (R.WINDOW - 1))
    s_end = s_start + n_real
    Sk = 512
    while Sk < max(1, s_end - l0):
        Sk *= 2
    qpos = torch.full((1, Tq), -1, dtype=torch.long)
    sr = torch.full((1, Sk), scr, dtype=torch.long)
    kp = torch.full((1, Sk), 1 << 30, dtype=torch.long)
    if n_real > 0:
        first_pg = l0 // R.PAGE
        last_pg = (s_end - 1) // R.PAGE
        pages_seq = torch.randperm(n_pages - 1)[: last_pg - first_pg + 1]
        pos = torch.arange(s_start, s_end)
        qpos[0, :n_real] = pos
        kpos_r = torch.arange(l0, s_end)
        slots = pages_seq[kpos_r // R.PAGE - first_pg] * R.PAGE + kpos_r % R.PAGE
        sr[0, :len(kpos_r)] = slots
        kp[0, :len(kpos_r)] = kpos_r
        # Overwrite ONLY the valid window slots with realistic K/V; leave stale prefix/tail/scratch slots poisoned!
        Kp[slots] = (torch.randn(len(slots), kvh, D) * 0.5).to(torch.bfloat16)
        Vp[slots] = (torch.randn(len(slots), kvh, D) * 0.5).to(torch.bfloat16)

    scale = D ** -0.5
    want = AL._torch_prefill_ref(q, Kp, Vp, sr, kp, qpos, scale)
    got = AL.local_prefill_attn(q, Kp, Vp, sr, kp, qpos, scale)
    assert torch.isfinite(got).all()
    if n_real == 0:
        assert float(got.abs().max()) == 0.0
    else:
        assert _rel(got[:n_real], want[:n_real]) < TOL, _rel(got[:n_real], want[:n_real])
        if n_real < Tq:
            assert float(got[n_real:].abs().max()) == 0.0


def test_attn_body_local_prefill_sp_parity():
    """attn_body local prefill with local_impl='fused' (banded NKI kernel) == local_impl='torch', including
    an SP prefill chunk with mid-page start and partial tail."""
    from merlin.serving.ergo.neuron.engine.neuron_ops import attn_body
    from merlin.serving.ergo.neuron.ops import attn_local as AL
    from merlin.serving.ergo.reference.ops import rope_cos_sin

    torch.manual_seed(7)
    dp, Tq, n_real, s0 = 2, 256, 200, 600
    Hd, tq, kvh, D, n_pages = 512, 4, 1, 128, 24
    eps, scale = 1e-6, D ** -0.5
    nsl = n_pages * R.PAGE
    scr = (n_pages - 1) * R.PAGE

    w_norm = 1.0 + 0.1 * torch.randn(Hd)
    wqkv = (torch.randn((tq + 2 * kvh) * D, Hd) / Hd ** 0.5).bfloat16()
    wo_T = (torch.randn(tq * D, Hd) / (tq * D) ** 0.5).bfloat16()
    q_norm, k_norm = 1.0 + 0.1 * torch.randn(D), 1.0 + 0.1 * torch.randn(D)
    Kp0 = (torch.randn(nsl, kvh, D) * 0.5).bfloat16()
    Vp0 = (torch.randn(nsl, kvh, D) * 0.5).bfloat16()

    # Simulate SP group 1 owning [s0 + n_real, s0 + 2 * n_real) while group 0 owns [s0, s0 + n_real).
    s_g1 = s0 + n_real
    l0_all = max(0, s0 - (R.WINDOW - 1))
    s_end_all = s0 + dp * n_real
    first_pg = l0_all // R.PAGE
    last_pg = (s_end_all - 1) // R.PAGE
    pages_seq = torch.randperm(n_pages - 1)[: last_pg - first_pg + 1]
    slot_of = lambda p: pages_seq[p // R.PAGE - first_pg] * R.PAGE + p % R.PAGE  # noqa: E731

    x = torch.randn(Tq, Hd)
    rows = torch.zeros(Tq, dtype=torch.long)
    orows = torch.full((Tq,), Tq, dtype=torch.long)
    rows[:n_real] = torch.arange(n_real)
    orows[:n_real] = torch.arange(n_real)
    qpos = torch.full((1, Tq), -1, dtype=torch.long)
    pos_g1 = torch.arange(s_g1, s_g1 + n_real)
    qpos[0, :n_real] = pos_g1
    pos_all = torch.zeros(Tq, dtype=torch.long)
    pos_all[:n_real] = pos_g1
    cos, sin = rope_cos_sin(pos_all, D, 1_000_000.0)

    # Gathered write slots [dp * Tq] for SP prefill
    sw = torch.full((dp * Tq,), scr, dtype=torch.long)
    sw[:n_real] = slot_of(torch.arange(s0, s0 + n_real))
    sw[Tq:Tq + n_real] = slot_of(pos_g1)

    l0_g1 = max(0, s_g1 - (R.WINDOW - 1))
    kpos_g1 = torch.arange(l0_g1, s_g1 + n_real)
    Sk = 1024
    sr = torch.full((1, Sk), scr, dtype=torch.long)
    kp = torch.full((1, Sk), 1 << 30, dtype=torch.long)
    sr[0, :len(kpos_g1)] = slot_of(kpos_g1)
    kp[0, :len(kpos_g1)] = kpos_g1

    # Stub all-gather over attn_dp returning deterministic K/V for group 0 concatenated with group 1
    k_g0 = (torch.randn(Tq, kvh, D) * 0.5).bfloat16()
    v_g0 = (torch.randn(Tq, kvh, D) * 0.5).bfloat16()
    ag_calls = [0]

    def ag(t, name):
        ag_calls[0] += 1
        return torch.cat([k_g0 if ag_calls[0] % 2 == 1 else v_g0, t], dim=0)

    ar = lambda t, name: t  # noqa: E731
    Kp_t, Vp_t = Kp0.clone(), Vp0.clone()
    a_t = torch.zeros(Tq + 1, Hd)
    out_t = attn_body(x, rows, orows, cos, sin, qpos, sw, sr, kp, w_norm, wqkv, q_norm, k_norm, wo_T,
                      Kp_t, Vp_t, a_t, B=1, Tq=Tq, tq=tq, kvh=kvh, D=D, eps=eps, local=True, scale=scale,
                      ar=ar, ag=ag, local_impl="torch")

    before = AL.PREFILL_CPU_CALLS[0]
    Kp_n, Vp_n = Kp0.clone(), Vp0.clone()
    a_n = torch.zeros(Tq + 1, Hd)
    out_n = attn_body(x, rows, orows, cos, sin, qpos, sw, sr, kp, w_norm, wqkv, q_norm, k_norm,
                      wo_T, Kp_n, Vp_n, a_n, B=1, Tq=Tq, tq=tq, kvh=kvh, D=D, eps=eps, local=True, scale=scale,
                      ar=ar, ag=ag, local_impl="nki")
    assert AL.PREFILL_CPU_CALLS[0] == before + 1
    non_scr = torch.ones(nsl, dtype=torch.bool)
    non_scr[scr] = False
    assert torch.equal(Kp_n[non_scr], Kp_t[non_scr]) and torch.equal(Vp_n[non_scr], Vp_t[non_scr])
    assert _rel(out_n[:n_real], out_t[:n_real]) < TOL, _rel(out_n[:n_real], out_t[:n_real])

    Kp_f, Vp_f = Kp0.clone(), Vp0.clone()
    a_f = torch.zeros(Tq + 1, Hd)
    out_f = attn_body(x, rows, orows, cos, sin, qpos, sw, sr, kp, w_norm, wqkv.t().contiguous(), q_norm, k_norm,
                      wo_T, Kp_f, Vp_f, a_f, B=1, Tq=Tq, tq=tq, kvh=kvh, D=D, eps=eps, local=True, scale=scale,
                      ar=ar, ag=ag, local_impl="fused")
    assert AL.PREFILL_CPU_CALLS[0] == before + 2
    assert _rel(out_f[:n_real], out_t[:n_real]) < TOL, _rel(out_f[:n_real], out_t[:n_real])
