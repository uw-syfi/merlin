"""glm-agentx-uc-c64: AGENTX_UC_C64 is AGENTX_UC_C32's 8P:8D deployment at bench_concurrency 64.

- the profile, its /config, and what each deployment launches (every pool's engine config, warm shapes, prefix-cache
  config and rank environment): equal to C32's but for the prefill pool's MoE form at M 8192 (plan 7), and the decode
  pool's CP site level and combine (plan 5) and vocab-parallel LM head (plan 6);
- the real multi-process service (CPU stub, HTTP) under 96 requests at once, more than its pools seat, whose decode
  queue waits longer than every hand-off deadline: none fails."""

from __future__ import annotations

import argparse
import asyncio
import dataclasses
import json
import time
import types

import pytest
from test_pd_runtime import _drained, _service, prompt, stub_out

from merlin.serving.glm5_flash.service import pd_router, pd_xfer
from merlin.serving.glm5_flash.service import settings as S
from merlin.serving.glm5_flash.sim.agentx_harness import ENTRIES
from merlin.serving.glm5_flash.sim.cost_model import Glm5CostConfig

C64, C32 = "AGENTX_UC_C64", "AGENTX_UC_C32"
C64_P, C32_P = "AGENTX_UC_C64_PD_P", "AGENTX_UC_C32_PD_P"
D64, D32 = "AGENTX_UC_C64_PD_D", "AGENTX_UC_C32_PD_D"


@pytest.fixture
def served_mtp(monkeypatch):
    """As frontend.main serves both profiles (apply_profile_mtp with GLM_MTP unset): MTP k 3."""
    monkeypatch.delenv(S.STUB_FLAG, raising=False)
    monkeypatch.setattr(S, "MTP_K", S.PROFILES[C64].mtp_k)


def test_profile_is_c32s_deployment_at_64_lanes():
    c64, c32 = S.PROFILES[C64], S.PROFILES[C32]
    assert dataclasses.replace(c64, name=C32, concurrency=32, pd=c32.pd) == c32 and c64.concurrency == 64
    assert c64.pd == (C64_P, D64) and c32.pd == (C32_P, D32)
    assert S.PROFILES[C64_P] == dataclasses.replace(S.PROFILES[C32_P], name=C64_P,
                                                    moe_prefill_m8192_bf16=True,  # (plan 7)
                                                    scan_cp_selftest=True)  # (plan 11)
    d64, d32 = S.PROFILES[D64], S.PROFILES[D32]  # level 4 and the NKI combine (plan 5), the LM head (plan 6)
    assert (d32.dsa_cp_fuse, d32.dsa_cp_combine, d32.dsa_cp_combine_buckets) == (3, "xla", ())
    assert (d64.dsa_cp_fuse, d64.dsa_cp_combine) == (4, "nki") and d64.dsa_cp_combine_buckets
    assert (d32.lm_head_vp, d64.lm_head_vp) == (0, 1)
    assert dataclasses.replace(d64, name=d32.name, dsa_cp_fuse=3, dsa_cp_combine="xla", dsa_cp_combine_buckets=(),
                               lm_head_vp=0) == d32
    assert Glm5CostConfig.from_profile(C64) == Glm5CostConfig.from_profile(C32)  # (the simulator's step prices)
    assert ENTRIES[64] == 393


def _launch(name: str) -> dict:
    """What the frontend launches for a two-pool profile: the deployment's and each pool's derived configs, and every
    rank's pool environment (the arenas' inherited fds aside)."""

    def derived(prof):
        e = S.engine_config(prof=prof)
        return dict(engine=e.to_dict(), warm=S.warm_shapes(e), prefix=S.prefix_config(e, prof),
                    coalesce=S.coalesce_config(prof), stall=S.warmup_stall_s(prof))

    prof = S.PROFILES[name]
    r = pd_router.PDRouter(types.SimpleNamespace(prof=prof), *S.topology(prof), stub=True)  # (stub: small arenas)
    try:
        pools = r.pools(lambda svc, k, world, pd: types.SimpleNamespace(index=k, world=world, pd=pd, cores=pd["cores"]))
    finally:
        r.close()
    out = dict(deployment=derived(prof), pools=[])
    for p in pools:
        env = {k: v for k, v in p.pd["env"].items() if k != pd_xfer.ARENAS_ENV}
        out["pools"].append(dict(derived(S.PROFILES[p.pd["profile"]]), index=p.index, world=p.world, cores=p.cores,
                                 role=p.pd["role"], env=env, place=p.pd["place"]))
    return out


def test_launches_c32s_engines_and_warm_shapes(served_mtp):
    a, b = _launch(C64), _launch(C32)
    pa, pb = a["pools"][0], b["pools"][0]
    assert (pa["env"].pop(S.PROFILE_ENV), pb["env"].pop(S.PROFILE_ENV)) == (C64_P, C32_P)
    # plan 7: that pool's prefill MoE form at M 8192, the one engine-config field in which the two deployments differ
    assert [x["engine"].pop("moe_prefill_m8192_bf16") for x in (pa, pb)] == [True, False]
    flat = lambda x: json.dumps(x, sort_keys=True, default=str)  # noqa: E731
    p, d = a["pools"]
    d32 = b["pools"][1]
    assert flat([a["deployment"], p]) == flat([b["deployment"], b["pools"][0]])  # the prefill pool: C32's
    served = S.PROFILES[C64].pd[1]
    assert {k for k in d if flat(d[k]) != flat(d32[k])} == {"engine", "env"}
    assert {k for k in d["env"] if d["env"][k] != d32["env"][k]} == {S.PROFILE_ENV}
    assert (d["env"][S.PROFILE_ENV], d32["env"][S.PROFILE_ENV]) == (served, S.PROFILES[C32].pd[1])
    site = dict(dsa_cp_fuse=3, dsa_cp_combine="xla", dsa_cp_combine_buckets=(), lm_head_vp=0)  # plans 5 and 6
    assert flat({**d["engine"], **site}) == flat(d32["engine"]) != flat(d["engine"])
    assert (p["role"], d["role"]) == S.PD_ROLES and p["cores"] == list(range(32)) and d["cores"] == list(range(32, 64))
    assert d["warm"] == [("spec", B, C) for B in (16, 24) for C in sorted(S.AGENTX_UC_D_SPEC_BUCKETS, reverse=True)]
    assert p["warm"] and all(sh[0] == "prefill" for sh in p["warm"])


def test_config(served_mtp, tmp_path, monkeypatch):
    pytest.importorskip("aiohttp")
    from merlin.serving.glm5_flash.service import frontend

    monkeypatch.setenv("GLM_PD_ARENA_GB", "0.0625")
    monkeypatch.setattr(pd_router.PDRouter, "_prefault", lambda self, exclude: None)

    def config(name):
        svc = frontend.Service(argparse.Namespace(profile=name, host="127.0.0.1", port=0, log_dir=str(tmp_path)))
        try:
            return svc.config()
        finally:
            svc.router.close()

    c64, c32 = config(C64), config(C32)
    assert (c64["profile"], c64["bench_concurrency"], c64["chips"], c64["cores"]) == (C64, 64, 16, 64)
    assert c64["max_context"] >= 1048576 and c64["mtp_draft_tokens"] == 3
    assert (c32["profile"], c32["bench_concurrency"]) == (C32, 32)
    assert {k for k in c64 if c64[k] != c32[k]} == {"profile", "bench_concurrency", "bench_concurrency_basis", "pd"}
    assert json.dumps(c64["pd"]).replace(C64_P, C32_P).replace(D64, D32) == json.dumps(c32["pd"])  # (the pools' profile names)


def test_more_requests_than_seats_wait_past_every_deadline(tmp_path, monkeypatch):
    """96 streaming HTTP requests at once (64 lanes and their subagents) on a two-pool stub service of 12 decode seats
    and a small hand-off arena: decode waits run past the hand-off deadlines (here 3 s for a rank's copy, 9 s for the
    router's, 120 / 360 s when serving), extents run out, and every request still gets its own tokens. Those deadlines
    time a copy that has started, never a queued request."""
    aiohttp = pytest.importorskip("aiohttp")
    n, new, wait = 96, 180, 3.0
    monkeypatch.setattr(pd_router, "WRITTEN_WAIT_S", 3 * wait)
    reqs = [prompt(2500 + 40 * i, i) for i in range(n)]

    async def scenario(svc):
        # (no tokenizer here: prompts are token ids, a token's text is its id)
        svc.toks.put(None)
        svc.detok = types.SimpleNamespace(decode=lambda ids, **kw: "".join(f"{t} " for t in ids))
        url = f"http://127.0.0.1:{svc.args.port}/v1/completions"

        async def one(http, ids):
            t0, first, text, usage = time.monotonic(), None, "", None
            body = dict(prompt=ids, max_tokens=new, ignore_eos=True, stream=True, temperature=0,
                        stream_options=dict(include_usage=True))
            async with http.post(url, json=body) as r:
                assert r.status == 200, await r.text()
                async for line in r.content:
                    if not line.startswith(b"data: {"):
                        continue
                    first = first or time.monotonic() - t0
                    m = json.loads(line[6:])
                    text += "".join(c["text"] for c in m["choices"])
                    usage = m.get("usage") or usage
            return first, [int(t) for t in text.split()], usage

        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=None),
                                         connector=aiohttp.TCPConnector(limit=0)) as http:
            out = await asyncio.gather(*[one(http, ids) for ids in reqs])
        assert await _drained(svc)
        return out, svc.router.stats()

    code, res = _service(C64, tmp_path, monkeypatch, scenario,
                         extra=dict(GLM_STUB_DECODE_MS="40", GLM_PD_IMPORT_WAIT_S=str(wait), GLM_PD_ARENA_MB="2"))
    assert code == 0
    out, stats = res["result"]
    for ids, (_, toks, usage) in zip(reqs, out):
        assert toks == stub_out(ids, new) and usage["completion_tokens"] == new
    assert max(first for first, _, _ in out) > 3 * wait
    c = stats["counters"]
    assert c["backpressure"] > 0 and c["imports"] == n + 1 and not c.get("cancels") and not c.get("written_timeouts")
