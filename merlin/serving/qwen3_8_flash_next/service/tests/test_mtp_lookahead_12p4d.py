"""CPU tests for Track 1B service layer: new P/D profiles (LA, K=3, B24), SynAccept K=2..5,
3-prefill-pool PDRouter (12P:4D), NUMA placement with 3 prefill pools, and pd16_job --al-target + 3-pool stats."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_sharded as qsa_sh
from merlin.serving.qwen3_8_flash_next.service import numa_place as NP
from merlin.serving.qwen3_8_flash_next.service import pd16_job as J
from merlin.serving.qwen3_8_flash_next.service import pd_decode_sched as DS
from merlin.serving.qwen3_8_flash_next.service import pd_geometry as G
from merlin.serving.qwen3_8_flash_next.service import pd_runtime as RT
from merlin.serving.qwen3_8_flash_next.service.profiles import PROFILES


@pytest.fixture(autouse=True)
def _all_cores(monkeypatch):
    """The 16-chip deployments lay out the cores the service was given (profiles.service_cores reads
    NEURON_RT_VISIBLE_CORES); a module that set it for its own device test must not narrow them here."""
    monkeypatch.delenv("NEURON_RT_VISIBLE_CORES", raising=False)






@pytest.mark.parametrize("k,target", [(2, 2.06), (3, 2.32), (4, 2.47), (5, 2.59)])
def test_syn_accept_converges_for_k2_to_k5(k, target):
    """Error-diffusion SynAccept hits the InferenceX golden AL within +-1% (rule allows +-2%)."""
    sa = DS.SynAccept(target, k)
    tot = 0
    for _ in range(500):
        n = sa.plan() + 1
        sa.settle([n])
        tot += n
    al = tot / 500.0
    assert abs(al - target) / target < 0.01, (k, target, al)
    assert DS.AL_TABLE_DEFAULT[k] == target


@pytest.mark.parametrize("accept_mode,al", [("real", None), ("synthetic", 2.32)])
def test_12p4d_router_three_prefill_pools_full_lifecycle(accept_mode, al):
    """End-to-end in-process 12P:4D P/D runtime: 3 prefill pools (prefill0, prefill1, prefill2) + 1 decode pool
    with real PDRouter, PDPrefillScheduler, PDDecodeScheduler, ArenaIO, and K=3 real / synthetic acceptance."""
    import json
    import os
    from dataclasses import replace

    from merlin.serving.qwen3_8_flash_next.service import pd_arena
    from merlin.serving.qwen3_8_flash_next.service.tests.pd_fake_engine import fake_pool_profiles, pd_expected
    from merlin.serving.qwen3_8_flash_next.service.tests.test_pd_runtime import EOS, Frontend, Pool

    pre, dec = fake_pool_profiles(tp=1, dp=1, kv_shards=1, decode_seqs=4, decode_blocks=1025,
                                  prefill_blocks=513, prefill_dp=1)
    dec_k3 = replace(dec, draft_tokens=3)
    arenas = pd_arena.create(1, 4096 * pd_arena.UNIT)
    handles = pd_arena.handles(arenas, spawning=False)
    try:
        fe = Frontend()
        prof = SimpleNamespace(first_token="decode", draft_tokens=3)
        groups = [
            SimpleNamespace(index=0, name="prefill0", role="prefill", chips=[0]),
            SimpleNamespace(index=1, name="prefill1", role="prefill", chips=[1]),
            SimpleNamespace(index=2, name="prefill2", role="prefill", chips=[2]),
            SimpleNamespace(index=3, name="decode", role="decode", chips=[3]),
        ]
        failed = []
        router_ref = [None]

        def emit(k, kind, items, t):
            router_ref[0].on_leader(k, kind, items, t)

        pools = [
            Pool(0, "prefill0", "prefill", pre, 1, handles, emit, async_handoff=True),
            Pool(1, "prefill1", "prefill", pre, 1, handles, emit, async_handoff=True),
            Pool(2, "prefill2", "prefill", pre, 1, handles, emit, async_handoff=True),
            Pool(3, "decode", "decode", dec_k3, 1, handles, emit, accept_mode=accept_mode, al=al,
                 async_handoff=True),
        ]
        rt = RT.PDRouter(prof, groups, arenas, pools, log=lambda *_: None, fail=failed.append)
        router_ref[0] = rt
        rt.attach(fe, None)
        for p in pools:
            eng, ecfg = p.ranks[0][1], p.ranks[0][1].ecfg
            rt.on_ready(p.k, dict(pd=dict(role=p.role, geometry=eng.pd_geometry(), tp=ecfg.tp,
                                          kv_shards=ecfg.kv_shards, mtp_k=ecfg.mtp_k)))
        rt.start_serving()

        # Pin one request to each of prefill0 / prefill1 / prefill2 and verify exact outputs + zero arena leaks
        prompts = {i: [100 + 20 * i + (t % 17) for t in range(40)] for i in range(3)}
        for rid in range(3):
            rec = dict(op="new", rid=rid, request_id=f"r{rid}", prompt=prompts[rid], max_new=12,
                       ignore_eos=True, eos=EOS, temperature=0.0, top_k=20, top_p=1.0, seed=None,
                       affinity=None, pd=dict(prefill_pool=rid, decode_group=0))
            rt.inbox.put(json.dumps(rec).encode())
        for _ in range(500):
            if all(rid in fe.reasons for rid in range(3)):
                break
            for p in pools:
                p.step()
        assert not failed, failed
        for rid in range(3):
            assert fe.reasons[rid] == "length"
            assert len(fe.tokens[rid]) == 12
            if accept_mode == "real":
                assert fe.tokens[rid] == pd_expected(prompts[rid], 12)
            assert fe.places[rid]["pool"] == f"prefill{rid}"
        if accept_mode == "synthetic":
            spec = pools[3].sched.stats()["spec"]
            realized_al = spec["committed_tokens"] / spec["verify_steps"]
            assert 1.8 <= realized_al <= 2.8, spec
        assert rt.alloc.used == 0
    finally:
        for a in arenas:
            a.close()
            os.close(a.fd)








