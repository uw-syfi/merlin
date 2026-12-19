"""The P/D router's two placements (pd_runtime.ROUTER_PLACEMENTS, the deployment's `router_placement`): "hint" is
main's code and stays main's choice for main's deployments; "cost" is the 200M deployments' (agy's cost placement
over per-pool bitmask hints). A fixed synthetic stream of requests (sessions with affinity, cold prompts behind a
shared header, subagent forks of a session's prompt without a key, a few pinned requests, prefills that finish and
exports that linger) drives a router of each kind. The traces below were recorded by running this module's `trace`
on the routers of origin/main 51d52440 ("hint": main has only that placement) and of a252f6bc, the served tree
before this fold ("cost": its only placement, with j754's defaults: a hint every 4 blocks, min_hint_tokens 1,024)."""

from __future__ import annotations

import json
import random
from types import SimpleNamespace

# one char pair per request: its pool (0-2) and route (s)ticky / (p)refix / (l)east / pi(n); recorded on
# origin/main 51d52440 (MAIN) and a252f6bc (SERVED)
MAIN_TRACE = (
    "0l0p0p0p0p0p0p0p0p0p0s0s1l0p0s0p0p1n0p0s0s0p0p0s0p0s0p0s0s0p0p0s0p0s0p0s0s0p0p0p0p0s0p0p0p1n0p1n0p0p0p0n0s0p"
    "0s0p0p0p0p0p0p0p0p0p0s0s2l0p0s0p0s0p0s0p0p0s0p0s0p0p0s0s0s0s0p0s0p0p0s0n0p0s0p0p0p0s0p0p2l0p0p0p0s0p0p0p0p0s"
    "0n0s0p0p0n0p0p0s0p0p0s0s0p0s0s0s0s0s0p0p0s0s0s0s0p0s0s0s0p0p0s0p0p0p0p0s0s0s0s0p0s0p0p0p0p0s0s0s0p0s0s0p0p0s"
    "0s0p0s0p0s0p0s0n0p0p0p1n0p0s0s0s0p0p0s0p0s0p0p0s0p0p0p0s0s0s0s0p0p1n0p0p0s0s0p0p0p0s0s0p0s0s1n0p0p0s0p0s0p0p"
    "0p0s0s0p0s0s0p0s0p0p0s0s0p0p0p0p0s0s0s0s0p0p0p0p0s0s0p0p0s0s0p0p0p2n0s0s0s0p0s0p0p2n0p0p0p0s0s0s0p0p1n0s0p0p"
    "0s0s0p0p0p0p0p0p0p0p0s2l0p0p0p0p0s0p0s0s0s0p0p0s0p0s0p0p0s0s0p0s0p0s0p0p0p0s0s0s0p0s0p0s0p0s0p0s0p1n0p0p0s0p"
    "0p0n0s2n0p0s0s0p0s0p0p0p0p0p0p0s0s0p0p0p0s0p0p0s0s0s0p0p0p0n0p0s0p0s1n0s"
    "|140,196,5")
SERVED_TRACE = (
    "0l0l1l2l0l2l0l1l2l1l1s1s2l2l1s0l1l1n2p2s0s1p1p0s0l2s1l2s1s1p0l0s2l1s2l1s1s2l0l1p1l2s2p0l0l1n2p1n2l2l0l0n0s0p"
    "0s1l1p0p2l1l2p0l2l2l2s2s1l1p0s0l1s0l1s0l0l2s1l2s1l2l0s2s2s1s1l1s1p2p0s0n2p1s2l2l2l0s0l2l1l1l2l0l2s1l0p1l0l1s"
    "0n0s0p2p0n1p0l1s0p0p2s1s1l0s2s1s2s2s1l0l1s2s0s1s0l2s2s1s2l0l2s1l1l0l1l2s2s2s1s0l0s1p2l1l2l1s1s1s2l2s1s0p0l0s"
    "1s2l1s1p2s0l2s0n0p1l2p1n0p2s1s0s2p0p0s2l2s0l0l0s1p2p1l2s1s0s2s0l0l1n2p0l1s1s2l0l2l0s0s2p1s0s1n0p0p0s1p2s0l2l"
    "1l1s1s1p1s2s0l2s2p0l0s0s0l0l0p0l1s2s1s1s2l2p1p0l1s1s2l2l2s0s1p1l2l2n0s1s2s2l1s0l0p2n1p2p1l1s2s2s0l0p1n1s0p2l"
    "1s2s0p0l0l0l2p1l1p1l1s2l2l0l2p0l1s0p0s0s2s1l1l1s2p2s2l0l0s0s1l2s0p1s1p2l0l1s2s1s2l1s1p2s0l0s1l0s1p1n1l1p1s0l"
    "2p0n0s2n1l1s0s2p1s2p2p0l0p2l1l0s1s2l2l2p1s2p2l0s1s1s2l0l1p0n0l1s2p1s1n2s"
    "|140,67,134")


def toks(n: int, seed: int) -> list[int]:
    rng = random.Random(seed)
    return [rng.randrange(1000, 200000) for _ in range(n)]


def new(rid: int, prompt: list, affinity=None, pin=None) -> bytes:
    rec = dict(op="new", rid=rid, request_id=f"r{rid}", prompt=list(prompt), max_new=4, ignore_eos=True, eos=[],
               temperature=0.0, top_k=1, top_p=1.0, seed=None, affinity=affinity)
    if pin is not None:
        rec["pd"] = dict(pool=pin)
    return json.dumps(rec, separators=(",", ":")).encode()


def router(PR, placement: str, n_prefill: int = 3):
    """A router of `placement` over n_prefill prefill pools and a decode pool (no arena: nothing is exported)."""
    groups = [SimpleNamespace(index=i, name=f"prefill{i}", role="prefill", chips=[i]) for i in range(n_prefill)]
    groups.append(SimpleNamespace(index=n_prefill, name="decode", role="decode", chips=[n_prefill]))
    prof = SimpleNamespace(first_token="decode", draft_tokens=2, router_placement=placement)
    return PR.PDRouter(prof, groups, [], [SimpleNamespace(put=lambda _: None) for _ in groups], log=lambda *a: None)


def trace(rtr, n: int = 360, seed: int = 57) -> str:
    """Feed the stream to `rtr` (on_frontend only; each request's prefill state moves on as the stream goes) and
    return its placements, then its counters."""
    rng = random.Random(seed)
    header = toks(700, 11)  # a chat template / tool header shared by every cold prompt
    sessions = {i: header + toks(rng.choice([900, 2500, 6000]), 100 + i) for i in range(12)}
    out, live = [], []
    for rid in range(1, n + 1):
        r = rng.random()
        if r < 0.45:  # a session's next turn: its prompt grows (affinity: sticky once seen)
            i = rng.randrange(len(sessions))
            sessions[i] = sessions[i] + toks(rng.randint(40, 1500), 1000 + rid)
            raw = new(rid, sessions[i], affinity=f"s{i}")
        elif r < 0.70:  # a subagent fork: a cut of a session's prompt plus new tokens, no key
            src = sessions[rng.randrange(len(sessions))]
            raw = new(rid, src[:rng.randint(32, len(src))] + toks(rng.randint(20, 800), 2000 + rid))
        elif r < 0.95:  # a cold prompt behind the shared header
            raw = new(rid, header + toks(rng.randint(100, 5000), 3000 + rid))
        else:  # pinned (the debug knob)
            raw = new(rid, toks(rng.randint(64, 3000), 4000 + rid), pin=rng.randrange(len(rtr.prefill)))
        rtr.on_frontend(raw)
        R = rtr.reqs[rid]
        out.append(f"{R.pool}{'n' if R.route == 'pin' else R.route[0]}")
        live.append(rid)
        for old in list(live):  # prefills end in arrival order: ready, exporting, then done
            S = rtr.reqs[old]
            if rng.random() < 0.3:
                S.p_state = {"prefill": "ready", "ready": "exporting", "exporting": "done"}[S.p_state]
                if S.p_state == "done":
                    live.remove(old)
            else:
                break
    c = rtr.counters
    return "".join(out) + f"|{c['placed_sticky']},{c['placed_prefix']},{c['placed_least']}"


def test_main_deployments_route_as_main():
    """"hint" (the default; every deployment of main's) places the stream as origin/main's router does, and main's
    AGENTX_PD16 builds that router."""
    from merlin.serving.qwen3_8_flash_next.service import pd_runtime as PR
    from merlin.serving.qwen3_8_flash_next.service.profiles import PROFILES

    assert trace(router(PR, "hint")) == MAIN_TRACE
    groups = [SimpleNamespace(index=0, name="prefill0", role="prefill", chips=[0]),
              SimpleNamespace(index=1, name="decode", role="decode", chips=[1])]
    for name in ("AGENTX_PD16", "AGENTX_PD16_B16"):
        rtr = PR.PDRouter(PROFILES[name], groups, [], [None, None], log=lambda *a: None)
        assert (rtr.placement, rtr.hint_every, rtr.idle_pool_s) == ("hint", PR.HINT_EVERY, 0.0), name


def test_the_served_placement_is_a252f6bcs():
    """"cost" places the stream as a252f6bc's router did with j754's defaults; it differs from main's. Every 200M
    deployment, the served one and the lab ones, builds that router with a252f6bc's 60 s idle-pool watchdog."""
    from merlin.serving.qwen3_8_flash_next.service import pd_runtime as PR
    from merlin.serving.qwen3_8_flash_next.service.profiles import PROFILES

    got = trace(router(PR, "cost"))
    assert got == SERVED_TRACE and got != MAIN_TRACE
    assert router(PR, "cost").hint_every == PR.ROUTER_HINT_EVERY and PR.ROUTER_MIN_HINT_TOKENS == 1024
    groups = [SimpleNamespace(index=0, name="prefill0", role="prefill", chips=[0]),
              SimpleNamespace(index=1, name="decode", role="decode", chips=[1])]
    for name in ("AGENTX_PD16_200M_B24_K3_T4096", "AGENTX_PD16_200M_B24_K3_V2", "AGENTX_PD16_200M_B16_K2"):
        rtr = PR.PDRouter(PROFILES[name], groups, [], [None, None], log=lambda *a: None)
        assert (rtr.placement, rtr.hint_every, rtr.min_hint_tokens, rtr.idle_pool_s) == (
            "cost", PR.ROUTER_HINT_EVERY, 1024, 60.0), name
