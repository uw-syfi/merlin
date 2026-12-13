"""glm-8k1k-c1 plan 2: the solo verify form (uc-c1 plan 4, `Profile.spec_solo`) on the 8k1k per-slot caches, on CPU.

C1 on two 32-rank replicas (`DP_C1`, its profile before glm-8k1k-c1 plan 4 moved it to the latency layout) serves one
request, so in every verify iteration only block 0 (rows 0 .. 3 of the 8-row bucket) is live. On the
per-slot caches the solo form elides the 34 KDA sites only: they run the chain kernel on block 0's 4 rows. The DSA sites
(the verify's 11 and the 3 MTP passes') keep all 8 rows (`engine._ar`): `dsa.dsa_forward`'s decode kernel (K1) rounds
a row's softmax denominators by its index in its program, so a 4-row call would move rows 2 and 3 off the full form's
bits.

    python3 -m pytest -q tests/test_c1_solo_per_slot.py
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from merlin.serving.glm5_flash.neuron.engine import decode_blocks as DB  # noqa: E402
from merlin.serving.glm5_flash.neuron.engine import engine as E  # noqa: E402
from merlin.serving.glm5_flash.neuron.engine import spec as SP  # noqa: E402
from merlin.serving.glm5_flash.neuron.ops import dsa, kda  # noqa: E402
from merlin.serving.glm5_flash.service import settings as S  # noqa: E402
from merlin.serving.glm5_flash.service.scheduler import Plan, ReplicaScheduler  # noqa: E402

B, D, N = 8, 64, 4  # the 8-row bucket, k = 3: blocks of N rows; block 0 live, block 1 dead (slot 0)
DP_C1 = S.Profile("C1", 1, (8,), 1, spec_rows=(8,), mtp_k=3, spec_solo=True)


def _c1_engine_config():
    """DP_C1's engine config at k = 3 (the conftest runs with GLM_MTP=0), one rank (tp 1, world 1)."""
    e = S.engine_config(prof=DP_C1)
    return type(e)(**{**e.__dict__, "world": 1, "tp": 1, "mtp_k": 3})


def test_c1_serves_the_solo_form_on_the_per_slot_caches():
    e = _c1_engine_config()
    assert DP_C1.spec_solo and not e.arena_tokens
    assert e.spec_solo_rows == 8 and e.spec_n == N
    solo = [n for n, p in S.PROFILES.items() if p.spec_solo and not n.startswith("AGENTX")]
    assert solo == []  # the 8k1k profiles keep the full form (C1 decodes on the latency layout)
    base = object()  # (stands for the rows' arena offsets)
    assert E._ar(None, N, N) == {} and E._ar(None) == {}
    assert E._ar(base, N, N) == {"base": base, "nrow": N, "drows": N} and E._ar(base, N) == {"base": base, "nrow": N}


def _row_fakes(monkeypatch, dcalls, kcalls):
    """Collectives identity; the DSA op and the KDA chain kernel replaced by row-wise functions of their inputs (a row's
    output depends on its own row, slot and position only), recording the rows they ran on; the mHC / FFN glue of a
    decode block row-wise too."""
    monkeypatch.setattr(E, "_ag", lambda x, scope: x)
    monkeypatch.setattr(E, "_rs", lambda x, scope: x)

    def fake_dsa(x, w, lat, ik, ig, slots, start, n_valid, C, pk=None, own_rows=None, mask_gather=None, **kw):
        dcalls.append(x.shape[0])
        y = torch.tanh(x.float() * 0.5) + (start.float() + 3 * slots.float()).view(-1, 1, 1) * 1e-3
        return y * n_valid.float().view(-1, 1, 1)

    def fake_chain(h, w, conv, ssm, kin, kout, n, slots_clamped=False):
        kcalls.append(h.shape[0])
        ssm[kout.long()] = h.float().sum(1)  # the post-row states, in place
        return torch.sin(h.float()) + kin.float().view(-1, 1) * 1e-2

    monkeypatch.setattr(dsa, "dsa_forward", fake_dsa)
    monkeypatch.setattr(kda, "kda_decode_in_place_chain", fake_chain)
    monkeypatch.setattr(E.mhc, "hc_pre_norm", lambda s, a, b, eps, mix_dtype=None: (s.to(torch.bfloat16), None))
    monkeypatch.setattr(E.mhc, "hc_post_pre_norm", lambda y, s, cf, a, b, eps, mix_dtype=None: (
        s + y.float(), torch.cos(s + y.float()).to(torch.bfloat16), None))
    monkeypatch.setattr(E, "_ffn_core", lambda hn, w, impl, *a, **kw: torch.sin(hn.float()))
    monkeypatch.setattr(E.mhc, "hc_post_cf", lambda y, s, cf: s + y.float())


@pytest.mark.parametrize("fold", [None, (True, True)])
def test_block_decode_solo_per_slot_live_rows_equal(monkeypatch, fold):
    """`decode_blocks.r_block_decode` on the per-slot caches (base None), the verify's chain KDA slots: with drows = 4
    the KDA chain runs on block 0's 4 rows, every DSA site on all 8, and the live rows' streams and post-row KDA states
    equal the full form's (drows None) bit for bit; the dead block's KDA slots are not touched."""
    dcalls, kcalls = [], []
    _row_fakes(monkeypatch, dcalls, kcalls)
    g = torch.Generator().manual_seed(2)
    streams = torch.randn(B, D, generator=g)
    pat = "DKKD"
    ws = [{"hc": {"attn": None, "in_norm": None, "ffn": None, "post_norm": None}, "attn": None}] * len(pat)
    slots = torch.tensor([1] * N + [0] * N, dtype=torch.int32)
    start = torch.tensor([700 + r for r in range(N)] + [0] * N, dtype=torch.int32)
    nv = torch.tensor([1] * N + [0] * N, dtype=torch.int32)
    kin = torch.tensor([1] * N + [0] * N, dtype=torch.int32)
    kout = torch.tensor([6, 7, 8, 1] + [0] * N, dtype=torch.int32)
    outs, ssms = {}, {}
    for dr in (None, N):
        dcalls.clear()
        kcalls.clear()
        pools = [(None, None, None, None) if k == "D" else (None, torch.zeros(10)) for k in pat]
        out = DB.r_block_decode(pat, streams, ws, pools, slots, start, nv, B, 1, 4096, "bf16", 1e-5, "auto",
                                fold=fold, kslots=(kin, kout, N), drows=dr)
        assert dcalls == [B, B]  # the DSA sites keep every row in both forms
        assert kcalls == [B if dr is None else N] * 2
        outs[dr] = out
        ssms[dr] = [p[1] for p in pools if len(p) == 2]
        if dr:  # the dead block's KDA slot (scratch 0) is not written
            assert all(s[0] == 0 for s in ssms[dr])
    assert torch.equal(outs[None][:N], outs[N][:N])
    for a, b in zip(ssms[None], ssms[N]):
        assert torch.equal(a[[1, 6, 7, 8]], b[[1, 6, 7, 8]])


def test_spec_launch_solo_per_slot(monkeypatch):
    """`spec.spec_launch` on a fake one-rank engine with DP_C1's config (per-slot caches, k 3, spec_rows (8,), spec_solo):
    the scheduler's one-request plan is the solo form, the layers get drows 4, and the MTP passes keep the full form's
    region (`spec_mtp4`, drows None); a plan with a live block 1 runs the full form."""
    monkeypatch.setattr(E, "_ag", lambda x, scope: x)
    monkeypatch.setattr(E, "_rs", lambda x, scope: x)
    monkeypatch.setattr(E, "r_embed", lambda ids, w, hc: ids.float().view(-1, 1, 1).expand(-1, hc, 4).contiguous())
    monkeypatch.setattr(SP.mhc, "final_hidden", lambda streams, w: streams[:, 0])
    monkeypatch.setattr(SP, "_group_argmax", lambda vals, ids: ids)
    passes = []

    def fake_pass(toks, h, slots, stc, nv, w_head, wm, lat, ik, ig, pk, B_, Cb, eps, impl, keep_all=None, base=None,
                  nrow=1, drows=None):
        passes.append((drows, base))
        return torch.zeros(toks.shape[0], SP.D, dtype=torch.bfloat16), toks.float(), (toks + 1).to(torch.int32)

    monkeypatch.setattr(SP, "_mtp_pass", fake_pass)
    e = _c1_engine_config()
    seen = {}

    class Eng:
        ecfg, group, tp, tp_rank, world, dp = e, 0, 1, 0, 1, 1
        w_head, wm, mpools = None, None, (None, None, None, None)

        class cfg:
            hc_mult, rms_norm_eps = 4, 1e-5

        _stage: dict = {}

        def _compiled(self, name, fn):
            seen.setdefault("regions", []).append(name)
            return fn

        def _i32(self, x):
            return torch.tensor(x, dtype=torch.int32)

        def _staged(self, key, values):
            return torch.tensor(list(values), dtype=torch.int32)

        def _valid_rows(self, key, sig, build):
            return build().to(torch.float32).view(-1, 1)

        _throttle = staticmethod(lambda pend, out: pend.append(out))

        def _layers(self, streams, kind, meta, pend):
            seen["drows"], seen["base"] = meta.get("drows"), meta.get("base")
            return streams

        def _launch_head(self, streams, rows, pend):
            return streams[:, 0, 0].to(torch.int32) + 1

    eng = Eng()
    sc = ReplicaScheduler(e, S.EOS_IDS, chunk=S.CHUNK, max_rows=1, warmed=S.warm_shapes(e), strict=True,
                          spec={"mode": "real", "al": 3.0})
    sc.apply_events([("add", 1, [1000, 1001, 1002, 1003], 50, True)])
    plan = sc.plan()
    assert plan.kind == "prefill"
    sc.apply_tokens(plan, [7])
    plan = sc.plan()
    assert plan.kind == "spec" and plan.shape[1] == 8 and plan.shape[3:] == ("solo",), plan.shape
    h = SP.spec_launch(eng, plan)
    assert seen["drows"] == N and seen["base"] is None and tuple(h.shape) == plan.shape
    assert passes == [(None, None)] * 3 and "spec_mtp4" in seen["regions"]
    assert not any(r.startswith("spec_mtp4_d") for r in seen["regions"])
    plan2 = sc.plan_spec_next(plan)
    assert plan2.shape[3:] == ("solo",)
    h2 = SP.spec_launch(eng, plan2, h)
    assert [t for _, t, _ in sc.apply_spec(plan, SP.spec_read(eng, h))] == [1004]
    SP.spec_read(eng, h2)
    passes.clear()
    full = Plan("spec", plan.seqs, None, plan.shape[:3], spec=plan.spec)
    h3 = SP.spec_launch(eng, full)
    assert seen["drows"] is None and passes == [(None, None)] * 3 and tuple(h3.shape) == plan.shape[:3]
    SP.spec_read(eng, h3)
    assert sc.stats.unwarmed_shapes == 0
