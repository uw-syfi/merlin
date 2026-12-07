"""QSA op family on device vs the CPU fp32 reference (layer 3 real weights).

Run (cores 8-15 only):
  scripts/nrun.sh -e NEURON_RT_VISIBLE_CORES=8 -- python -m pytest flashnext/neuron/tests/test_qsa.py -q -s -k <expr>

Each case runs the whole mixer (project .. o_proj incl. cache write, compress, scores, select, attention)
in ONE compiled region with debug outputs, then checks every op on its own device inputs against the
reference op (fp32 CPU), plus the end-to-end output and the indexer selection overlap against the full
reference chain. Metrics are appended to logs/qsa/test_results.jsonl.
"""

from __future__ import annotations

import functools
import json
import os
import time

import pytest
import torch

from merlin.serving.qwen3_8_flash_next.neuron import runtime as rt
from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa
from merlin.serving.qwen3_8_flash_next.neuron.tests import qsa_harness as H
from merlin.serving.qwen3_8_flash_next.reference.ops import qsa as ref

torch._dynamo.config.cache_size_limit = 64
RESULTS = os.environ.get("QSA_RESULTS", "logs/qsa/test_results.jsonl")
TOL_OP = 2e-2
TOL_E2E = 5e-2
IMPLS = ("torch_dense", "torch_sparse", "nki")


def _log(rec: dict):
    os.makedirs(os.path.dirname(RESULTS), exist_ok=True)
    with open(RESULTS, "a") as f:
        f.write(json.dumps(rec) + "\n")
    print(json.dumps(rec), flush=True)


@pytest.fixture(scope="module")
def env():
    w = H.load_weights()
    dev = rt.device(0)
    tab = qsa.make_rope_table(131072 + 4096)
    return {"w": w, "dev": dev, "tab": tab.to(dev), "ref": H.RefQSA(w)}


def _wdev(w, dev, rank=0, size=1):
    ws = qsa.shard_qsa_weights(w, rank, size) if size > 1 else w
    return {k: v.to(dev) for k, v in ws.items()}


# ----------------------------------------------------------------------------- per-op checks
def _check_ops(ref_m: H.RefQSA, d: dict, x_rows, positions, Kc, Vc, end, comp_ref, groups_ref_sets, y_ref,
               n_real, comp_new_lo, w, kv_heads=None, q_heads=None):
    """d: debug dict on CPU for ONE request (rows already selected). Returns metrics dict."""
    m = {}
    q_r, gate_r, qi_r, k_r, v_r, raw_r = ref_m.query(x_rows, positions)
    if q_heads is not None:
        q_r, gate_r = q_r[:, q_heads], gate_r[:, q_heads]
        k_r, v_r = k_r[:, kv_heads], v_r[:, kv_heads]
    m["project_q"] = H.rel(d["q"], q_r)
    m["project_k"] = H.rel(d["k"], k_r)
    m["project_v"] = H.rel(d["v"], v_r)
    m["project_gate"] = H.rel(d["gate"], gate_r)
    m["indexer_q"] = H.rel(d["q_idx"], qi_r)
    m["indexer_raw_k"] = H.rel(d["raw_k"], raw_r)
    ng = end // 4
    comp_dev = d["comp_ctx"][:ng].float()
    m["compress_all"] = H.rel(comp_dev, comp_ref[:ng])
    if ng > comp_new_lo:
        m["compress_new"] = H.rel(comp_dev[comp_new_lo:], comp_ref[comp_new_lo:ng])
    # scores op on device inputs
    s_ref = ref.indexer_scores(d["q_idx"].float(), comp_dev)
    m["scores"] = H.rel(d["scores"][:, :ng], s_ref)
    # select op on device scores (identical inputs): agreement
    sel_ref_same = ref.indexer_select(d["scores"][:, :ng].float(), positions, end, 4, 2048)
    dev_sets = H.dev_rows_to_sets(d["groups"], d["valid"])
    st = H.overlap_stats(dev_sets, H.ref_rows_to_sets(sel_ref_same))
    m["select_same_input_overlap"] = st["overlap_mean"]
    m["select_same_input_rows_exact"] = st["rows_exact"]
    # end-to-end selection vs full reference chain
    st2 = H.overlap_stats(dev_sets, groups_ref_sets)
    m.update({f"select_e2e_{k}": v for k, v in st2.items()})
    # attention op: device selection, device cache K/V, device q
    idx = H.sets_to_indices(dev_sets)
    a_ref = ref_m.attention(d["q"].float(), Kc.float(), Vc.float(), idx)
    m["attention"] = H.rel(d["attn"], a_ref)
    # output op
    o_w = w["o_proj"].float()
    m["output"] = H.rel(d["y"], ref.qsa_output(d["attn"].float(), d["gate"].float(), o_w))
    m["e2e_y"] = H.rel(d["y"], y_ref)
    return m


def _assert_metrics(m, e2e_tol=TOL_E2E):
    for k in ("project_q", "project_k", "project_v", "project_gate", "indexer_q", "indexer_raw_k", "compress_all",
              "scores", "attention", "output"):
        assert m[k] < TOL_OP, (k, m[k])
    assert m["select_same_input_overlap"] > 0.999, m["select_same_input_overlap"]
    assert m["e2e_y"] < e2e_tol, m["e2e_y"]


# ----------------------------------------------------------------------------- prefill
PREFILL_CASES = {
    # name: (prior S0, T bucket, n_real, context bucket C)
    "p512": (0, 512, 512, 512),
    "p_pad1000": (0, 1024, 1000, 1024),
    "p_cross2051": (1700, 384, 384, 2304),
    "p32k": (30720, 2048, 2048, 32768),
}


def _prefill_fn(impl, select="torch"):
    return rt.compile(functools.partial(qsa.qsa_prefill, attn_impl=impl, select_impl=select, debug=True))


def _run_prefill_case(env, name, S0, T, n, C, impl, rank=0, size=1, seed=1, select="torch"):
    dev, ref_m = env["dev"], env["ref"]
    end = S0 + n
    x_all = H.make_x(end, seed)
    t0 = time.time()
    Kr, Vr, rawr, compr = ref_m.context(x_all)
    pos_rows = torch.arange(S0, end)
    q_r, gate_r, qi_r, *_ = ref_m.query(x_all[S0:end], pos_rows)
    idx_ref, _ = ref_m.select(qi_r, compr, pos_rows, end)
    attn_r = ref_m.attention(q_r, Kr, Vr, idx_ref)
    y_ref = ref_m.output(attn_r, gate_r)
    t_ref = time.time() - t0
    lay = qsa.qsa_rank_layout(rank, size) if size > 1 else None
    kvh = lay["kv_heads"] if lay else None
    bt, nblk = H.alloc_block_tables([end], C)
    cache = qsa.new_cache(nblk, len(kvh) if kvh else 2)
    if S0:
        H.fill_cache(cache, bt[0], Kr, Vr, rawr, compr, S0, kvh)
    cache_d = H.cache_to(cache, dev)
    x = torch.zeros(T, 2560, dtype=torch.bfloat16)
    x[:n] = x_all[S0:end]
    positions = torch.arange(S0, S0 + T, dtype=torch.int32)
    fn = _prefill_fn(impl, select)
    wd = _wdev(env["w"], dev, rank, size)
    t0 = time.time()
    out = fn(x.to(dev), wd, cache_d, env["tab"], positions.to(dev), torch.tensor([end], dtype=torch.int32).to(dev),
             bt[0].to(dev))
    rt.wait(out)
    t_dev = time.time() - t0
    d = {k: v.cpu() for k, v in out.items()}
    d1 = {}
    for k, v in d.items():
        if k == "comp_ctx":
            d1[k] = v[0]
        elif k in ("scores", "groups", "valid"):
            d1[k] = v[0, :n]
        else:
            d1[k] = v[:n]
    cache_c = {k: v.cpu() for k, v in cache_d.items()}
    Kc, Vc = H.read_context(cache_c, bt[0], end)
    m_cache = H.rel(Kc[S0:end], Kr[S0:end][:, kvh] if kvh else Kr[S0:end])
    m = None
    if size == 1:
        m = _check_ops(ref_m, d1, x_all[S0:end], pos_rows, Kc, Vc, end, compr, H.ref_rows_to_sets(idx_ref), y_ref,
                       n, S0 // 4, env["w"])
    return d1, y_ref, m, {"t_ref_s": t_ref, "t_first_call_s": t_dev, "cache_k_new": m_cache}


@pytest.mark.parametrize("impl", IMPLS)
@pytest.mark.parametrize("case", list(PREFILL_CASES))
def test_prefill(env, case, impl, select="torch"):
    S0, T, n, C = PREFILL_CASES[case]
    _, _, m, extra = _run_prefill_case(env, case, S0, T, n, C, impl, select=select)
    _log({"test": "prefill", "case": case, "impl": impl, "select": select, "tp": 1, "S0": S0, "T": T, "n": n, "C": C, **m, **extra})
    assert extra["cache_k_new"] < TOL_OP
    _assert_metrics(m)


@pytest.mark.parametrize("impl", IMPLS)
def test_prefill_chunked(env, impl):
    """Device-written prior: chunk1 [0, 1999) (bucket 2048, 49 pad rows), chunk2 [1999, 4047) (bucket 2048).
    The open group straddles the chunk boundary; chunk2 crosses the 2048-token budget."""
    dev, ref_m = env["dev"], env["ref"]
    C, T = 4096, 2048
    n1, n2 = 1999, 2048
    end = n1 + n2
    x_all = H.make_x(end, 7)
    Kr, Vr, rawr, compr = ref_m.context(x_all)
    bt, nblk = H.alloc_block_tables([end], C)
    cache_d = H.cache_to(qsa.new_cache(nblk, 2), dev)
    fn = _prefill_fn(impl)
    wd = _wdev(env["w"], dev)
    outs = []
    for S0, n in ((0, n1), (n1, n2)):
        x = torch.zeros(T, 2560, dtype=torch.bfloat16)
        x[:n] = x_all[S0 : S0 + n]
        o = fn(x.to(dev), wd, cache_d, env["tab"], torch.arange(S0, S0 + T, dtype=torch.int32).to(dev),
               torch.tensor([S0 + n], dtype=torch.int32).to(dev), bt[0].to(dev))
        rt.wait(o)
        outs.append({k: v.cpu() for k, v in o.items()})
    rec = {"test": "prefill_chunked", "impl": impl, "chunks": [n1, n2], "C": C}
    for ci, (S0, n) in enumerate(((0, n1), (n1, n2))):
        e = S0 + n
        pos_rows = torch.arange(S0, e)
        q_r, gate_r, qi_r, *_ = ref_m.query(x_all[S0:e], pos_rows)
        idx_ref, _ = ref_m.select(qi_r, compr[: e // 4], pos_rows, e)
        y_ref = ref_m.output(ref_m.attention(q_r, Kr[:e], Vr[:e], idx_ref), gate_r)
        d = outs[ci]
        rec[f"chunk{ci}_e2e_y"] = H.rel(d["y"][:n], y_ref)
        st = H.overlap_stats(H.dev_rows_to_sets(d["groups"][0, :n], d["valid"][0, :n]), H.ref_rows_to_sets(idx_ref))
        rec[f"chunk{ci}_select_overlap"] = st["overlap_mean"]
        rec[f"chunk{ci}_rows_exact"] = st["rows_exact"]
        rec[f"chunk{ci}_comp_new"] = H.rel(d["comp_ctx"][0][S0 // 4 : e // 4], compr[S0 // 4 : e // 4])
    cache_c = {k: v.cpu() for k, v in cache_d.items()}
    Kc, _ = H.read_context(cache_c, bt[0], end)
    rec["cache_k"] = H.rel(Kc, Kr)
    _log(rec)
    assert rec["cache_k"] < TOL_OP
    assert rec["chunk1_comp_new"] < TOL_OP
    assert rec["chunk0_e2e_y"] < TOL_E2E and rec["chunk1_e2e_y"] < TOL_E2E


# ----------------------------------------------------------------------------- decode
DECODE_CASES = {
    # name: (context lengths incl. the new token, context bucket C)
    "d_mixed4k": ([512, 2051, 4096, 3001, 1, 2052, 77, 4000], 4096),
    "d_mixed2k": ([2048, 5, 1500, 2047], 2048),
    "d32k": ([32768, 20001], 32768),
    "d128k": ([131072], 131072),
}


def _decode_fn(impl, select="torch"):
    return rt.compile(functools.partial(qsa.qsa_decode, attn_impl=impl, select_impl=select, debug=True))


def _run_decode_case(env, lengths, C, impl, rank=0, size=1, seed=3, select="torch"):
    dev, ref_m = env["dev"], env["ref"]
    lay = qsa.qsa_rank_layout(rank, size) if size > 1 else None
    kvh = lay["kv_heads"] if lay else None
    bt, nblk = H.alloc_block_tables(lengths, C)
    cache = qsa.new_cache(nblk, len(kvh) if kvh else 2)
    reqs = []
    for r, L in enumerate(lengths):
        x_all = H.make_x(L, seed + r)
        Kr, Vr, rawr, compr = ref_m.context(x_all)
        H.fill_cache(cache, bt[r], Kr, Vr, rawr, compr, L - 1, kvh)
        reqs.append((x_all, Kr, Vr, compr))
    cache_d = H.cache_to(cache, dev)
    x = torch.stack([r[0][-1] for r in reqs])
    positions = torch.tensor([L - 1 for L in lengths], dtype=torch.int32)
    fn = _decode_fn(impl, select)
    wd = _wdev(env["w"], dev, rank, size)
    t0 = time.time()
    out = fn(x.to(dev), wd, cache_d, env["tab"], positions.to(dev), bt.to(dev))
    rt.wait(out)
    t_dev = time.time() - t0
    d = {k: v.cpu() for k, v in out.items()}
    cache_c = {k: v.cpu() for k, v in cache_d.items()}
    return reqs, d, cache_c, bt, lay, t_dev


@pytest.mark.parametrize("impl", IMPLS)
@pytest.mark.parametrize("case", list(DECODE_CASES))
def test_decode(env, case, impl, select="torch"):
    lengths, C = DECODE_CASES[case]
    ref_m = env["ref"]
    reqs, d, cache_c, bt, _, t_dev = _run_decode_case(env, lengths, C, impl, select=select)
    per = []
    for r, L in enumerate(lengths):
        x_all, Kr, Vr, compr = reqs[r]
        p = torch.tensor([L - 1])
        q_r, gate_r, qi_r, *_ = ref_m.query(x_all[L - 1 : L], p)
        idx_ref, _ = ref_m.select(qi_r, compr[: L // 4], p, L)
        y_ref = ref_m.output(ref_m.attention(q_r, Kr, Vr, idx_ref), gate_r)
        dr = {k: (v[r] if k not in ("scores", "groups", "valid", "comp_ctx") else v[r]) for k, v in d.items()}
        dr = {k: (v[None] if k in ("y", "q", "k", "v", "gate", "q_idx", "raw_k", "attn") else v) for k, v in dr.items()}
        Kc, Vc = H.read_context(cache_c, bt[r], L)
        m = _check_ops(ref_m, dr, x_all[L - 1 : L], p, Kc, Vc, L, compr, H.ref_rows_to_sets(idx_ref), y_ref, 1,
                       (L - 1) // 4, env["w"])
        m["cache_k_new"] = H.rel(Kc[L - 1 :], Kr[L - 1 :])
        per.append(m)
        _log({"test": "decode", "case": case, "impl": impl, "select": select, "tp": 1, "req": r, "context": L, "C": C,
              "B": len(lengths), "t_first_call_s": t_dev, **m})
    for m in per:
        assert m["cache_k_new"] < TOL_OP
        _assert_metrics(m)


# ----------------------------------------------------------------------------- tensor parallel
@pytest.mark.parametrize("impl", ("torch_sparse", "nki"))
@pytest.mark.parametrize("size", (2, 4, 8))
def test_tp_decode(env, size, impl):
    """Each rank on device (sequentially, one core), outputs summed on CPU (= the all-reduce)."""
    lengths, C = DECODE_CASES["d_mixed4k"]
    ref_m = env["ref"]
    ys = []
    for rank in range(size):
        reqs, d, *_ = _run_decode_case(env, lengths, C, impl, rank, size)
        ys.append(d["y"].float())
    y = sum(ys)
    errs = []
    for r, L in enumerate(lengths):
        x_all, Kr, Vr, compr = reqs[r]
        p = torch.tensor([L - 1])
        q_r, gate_r, qi_r, *_ = ref_m.query(x_all[L - 1 : L], p)
        idx_ref, _ = ref_m.select(qi_r, compr[: L // 4], p, L)
        y_ref = ref_m.output(ref_m.attention(q_r, Kr, Vr, idx_ref), gate_r)
        errs.append(H.rel(y[r : r + 1], y_ref))
    _log({"test": "tp_decode", "impl": impl, "tp": size, "case": "d_mixed4k", "e2e_y_per_req": errs})
    assert max(errs) < TOL_E2E


@pytest.mark.parametrize("impl", ("torch_sparse", "nki"))
@pytest.mark.parametrize("size", (2, 4, 8))
def test_tp_prefill(env, size, impl):
    S0, T, n, C = PREFILL_CASES["p_cross2051"]
    ys, y_ref = [], None
    for rank in range(size):
        d1, y_ref, _, _ = _run_prefill_case(env, "p_cross2051", S0, T, n, C, impl, rank, size)
        ys.append(d1["y"].float())
    e = H.rel(sum(ys), y_ref)
    _log({"test": "tp_prefill", "impl": impl, "tp": size, "case": "p_cross2051", "e2e_y": e})
    assert e < TOL_E2E


def test_shard_layout():
    """Per-rank head layout; padded tp16."""
    for size in (1, 2, 4, 8):
        seen = []
        for r in range(size):
            lay = qsa.qsa_rank_layout(r, size)
            assert len(lay["q_heads"]) == 24 // size
            assert all(h // 12 in lay["kv_heads"] for h in lay["q_heads"])
            seen += lay["q_heads"]
        assert sorted(seen) == list(range(24))
    with pytest.raises(ValueError):
        qsa.qsa_rank_layout(0, 16)
    lay = [qsa.qsa_rank_layout(r, 16, pad_heads=True) for r in range(16)]
    assert sum(len(l["real_q_heads"]) for l in lay) == 24 and all(len(l["q_heads"]) == 2 for l in lay)


# ----------------------------------------------------------------------------- NKI top-k select
@pytest.mark.parametrize("shape", [(1, 1, 8192), (64, 1, 32768), (1, 512, 8704), (1, 2048, 32768)])
def test_select_nki_vs_torch(env, shape):
    """vllm_neuron rotational top-k vs torch.topk on device, identical scores (with 5% exact zeros)."""
    dev = env["dev"]
    B, Tq, NG = shape
    g = torch.Generator().manual_seed(11)
    sc = torch.rand(B, Tq, NG, generator=g)
    sc[torch.rand(B, Tq, NG, generator=g) < 0.05] = 0.0
    pos = (NG * 4 - 1 - torch.randint(0, NG, (B, Tq), generator=g)).to(torch.int32)
    outs = {}
    for impl in ("torch", "nki"):
        fn = rt.compile(functools.partial(lambda s, p, _i: qsa.SELECT_IMPLS[_i](s, p), _i=impl))
        o = fn(sc.to(dev), pos.to(dev))
        rt.wait(o)
        outs[impl] = H.dev_rows_to_sets(o[0].cpu().reshape(-1, qsa.SEL_GROUPS), o[1].cpu().reshape(-1, qsa.SEL_WIDTH))
    ref_idx = ref.indexer_select(sc.reshape(-1, NG), pos.reshape(-1), NG * 4, 4, 2048)
    ref_sets = H.ref_rows_to_sets(ref_idx)
    st_t = H.overlap_stats(outs["torch"], ref_sets)
    st_n = H.overlap_stats(outs["nki"], ref_sets)
    _log({"test": "select_nki_vs_torch", "shape": list(shape), "torch_vs_ref": st_t, "nki_vs_ref": st_n})
    assert st_t["overlap_mean"] > 0.999 and st_n["overlap_mean"] > 0.999


@pytest.mark.parametrize("case", ["d_mixed4k", "d128k"])
def test_decode_select_nki(env, case):
    test_decode(env, case, "nki", select="nki")


def test_prefill_select_nki(env):
    test_prefill(env, "p32k", "nki", select="nki")


# ----------------------------------------------------------------------------- two-region mixer
@pytest.mark.parametrize("impl", ("torch_sparse", "nki"))
def test_mixer2(env, impl):
    """QSAMixer2 (front + back regions, nki select) vs the reference: decode d_mixed4k and prefill p_cross2051."""
    dev, ref_m = env["dev"], env["ref"]
    wd = _wdev(env["w"], dev)
    lengths, C = DECODE_CASES["d_mixed4k"]
    bt, nblk = H.alloc_block_tables(lengths, C)
    cache = qsa.new_cache(nblk, 2)
    reqs = []
    for r, L in enumerate(lengths):
        x_all = H.make_x(L, 3 + r)
        Kr, Vr, rawr, compr = ref_m.context(x_all)
        H.fill_cache(cache, bt[r], Kr, Vr, rawr, compr, L - 1)
        reqs.append((x_all, Kr, Vr, compr))
    m2 = qsa.QSAMixer2("decode", attn_impl=impl, compile_fn=rt.compile)
    y = m2(torch.stack([r[0][-1] for r in reqs]).to(dev), wd, H.cache_to(cache, dev), env["tab"],
           torch.tensor([L - 1 for L in lengths], dtype=torch.int32).to(dev), bt.to(dev)).cpu()
    errs = []
    for r, L in enumerate(lengths):
        x_all, Kr, Vr, compr = reqs[r]
        p = torch.tensor([L - 1])
        q_r, gate_r, qi_r, *_ = ref_m.query(x_all[L - 1 : L], p)
        idx_ref, _ = ref_m.select(qi_r, compr[: L // 4], p, L)
        errs.append(H.rel(y[r : r + 1], ref_m.output(ref_m.attention(q_r, Kr, Vr, idx_ref), gate_r)))
    S0, T, n, C = PREFILL_CASES["p_cross2051"]
    end = S0 + n
    x_all = H.make_x(end, 1)
    Kr, Vr, rawr, compr = ref_m.context(x_all)
    pos_rows = torch.arange(S0, end)
    q_r, gate_r, qi_r, *_ = ref_m.query(x_all[S0:end], pos_rows)
    idx_ref, _ = ref_m.select(qi_r, compr, pos_rows, end)
    y_ref = ref_m.output(ref_m.attention(q_r, Kr, Vr, idx_ref), gate_r)
    bt, nblk = H.alloc_block_tables([end], C)
    cache = qsa.new_cache(nblk, 2)
    H.fill_cache(cache, bt[0], Kr, Vr, rawr, compr, S0)
    m2p = qsa.QSAMixer2("prefill", attn_impl=impl, compile_fn=rt.compile)
    yp = m2p(x_all[S0:end].to(dev), wd, H.cache_to(cache, dev), env["tab"],
             torch.arange(S0, end, dtype=torch.int32).to(dev), torch.tensor([end], dtype=torch.int32).to(dev),
             bt[0].to(dev)).cpu()
    ep = H.rel(yp, y_ref)
    _log({"test": "mixer2", "impl": impl, "decode_e2e_y_per_req": errs, "prefill_e2e_y": ep})
    assert max(errs) < TOL_E2E and ep < TOL_E2E
