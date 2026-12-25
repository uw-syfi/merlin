"""glm-agentx-uc-c64 plan 6: the startup self-test of the vocab-parallel LM head (`neuron/engine/spec_vp.py`), in group
dsa_arena (its timeout and exit code) for an engine that serves it (EngineConfig.lm_head_vp 1): every verify row count.
`install` (called once at the end of selftest.py) adds the cases without moving a line of selftest.py: its regions'
source lines are part of their compile-cache keys."""

from __future__ import annotations


def lm_head_vp_cases(ecfg) -> tuple[int, ...]:
    """The verify row counts B whose vocab-parallel head is self-tested: none unless the engine serves it."""
    if int(getattr(ecfg, "lm_head_vp", 0) or 0) != 1 or not getattr(ecfg, "dp_spec", False):
        return ()
    return tuple(sorted(set(ecfg.spec_rows)))


def lm_head_vp_case_name(B: int) -> str:
    return f"lm_head_vp_b{B}"


def _tp_region(streams, w_head, rows):
    """The served head on the group's B rows: (every rank's copy of its group's ids [world * B], the group's normed rows
    [B, D], its full logits [B, V] fp32)."""
    from merlin.serving.glm5_flash.neuron.engine import engine as E
    from merlin.serving.glm5_flash.neuron.ops import mhc

    vals, ids = E.r_head(streams, w_head, rows)
    return E.r_combine(vals, ids), E._ag(mhc.final_hidden(streams, w_head), "tp"), E.r_head_logits(streams, w_head, rows)


def _vp_region(streams, w_head, w_vp, vrows):
    """The vocab-parallel parts: (every group's normed rows at this group's row ids [B, D], as the draft passes read
    them; this rank's shard's logits of those rows [B, V / world] fp32; the group's ids [B])."""
    from merlin.serving.glm5_flash.neuron.engine import engine as E
    from merlin.serving.glm5_flash.neuron.engine import spec_vp
    from merlin.serving.glm5_flash.neuron.ops import mhc

    h = E._ag(mhc.final_hidden(streams, w_head), "world")
    v = vrows.long()
    return h.index_select(0, v), spec_vp.vp_logits(h, w_vp).index_select(0, v), spec_vp.vp_ids(h, w_vp).index_select(0, v)


def lm_head_vp_case_run(eng, B: int, compile_fn, log, seed: int = 49000) -> tuple[float, dict]:
    """The vocab-parallel head against the served one on the same rows, compiled with the real collectives: this rank's
    B / tp rows are four hc streams of its own embedding rows (seeded per rank, so every group's rows differ). Exact:
    the ids of every group from the served region `spec_vp.r_head_vp`, the draft passes' ids and hidden rows, and this
    rank's logits bit for bit the served head's at its vocab range, all finite there. -> (0.0 or inf, the details)."""
    import torch

    from merlin.serving.glm5_flash.neuron.engine import spec_vp

    n = B // eng.tp
    assert B % eng.tp == 0, (B, eng.tp)
    g = torch.Generator().manual_seed(seed + 97 * eng.rank + B)
    emb = eng.w_head["embed"]
    idx = torch.randint(0, int(eng.w_head["valid"]), (4 * n,), generator=g)
    streams = emb.cpu()[idx].view(n, 4, -1).contiguous().to(eng.dev)
    i32 = lambda v: torch.tensor(v, dtype=torch.int32).to(eng.dev)  # noqa: E731
    base = [t.cpu() for t in compile_fn(_tp_region)(streams, eng.w_head, i32(list(range(B))))]
    served = compile_fn(spec_vp.r_head_vp)(streams, eng.w_head, eng.w_vp, eng.tp).cpu()
    h, lg, ids = (t.cpu() for t in compile_fn(_vp_region)(streams, eng.w_head, eng.w_vp,
                                                           i32([eng.group * B + j for j in range(B)])))
    a, m = int(eng.w_vp["start"]), int(eng.w_vp["valid"])
    want, got = base[2][:, a:a + m].contiguous(), lg[:, :m].contiguous()
    own = base[0].view(-1, B)[eng.group * eng.tp]
    d = {"ids_equal": bool(torch.equal(served, base[0])), "draft_ids_equal": bool(torch.equal(ids, own)),
         "hidden_bitwise": bool(torch.equal(h.contiguous().view(torch.int16), base[1].contiguous().view(torch.int16))),
         "logits_bitwise": want.shape == got.shape and bool(torch.equal(want.view(torch.int32), got.view(torch.int32))),
         "finite": bool(got.isfinite().all()), "distinct_ids": len(set(own.tolist()))}
    log(f"selftest {lm_head_vp_case_name(B)} (vocab-parallel LM head, rank {eng.rank}): {d}")
    ok = all(v for k, v in d.items() if k != "distinct_ids")
    return (0.0 if ok else float("inf")), d


def install(g: dict) -> None:
    """Extend `device_cases` in the selftest module's globals `g`: the head's cases follow group dsa_arena's own."""
    if g.get("VP_INSTALLED"):
        return
    orig = g["device_cases"]

    def device_cases(eng, rank: int, world: int, log, compile_fn=None):
        cases = orig(eng, rank, world, log, compile_fn)
        todo = lm_head_vp_cases(eng.ecfg)
        if not todo:
            return cases
        from merlin.serving.glm5_flash.neuron import runtime as rt

        comp = compile_fn or rt.compile
        at = max(i for i, c in enumerate(cases) if c.test == "dsa_arena") + 1
        cases[at:at] = [g["Case"](lm_head_vp_case_name(B), "dsa_arena",
                                  lambda B=B: lm_head_vp_case_run(eng, B, comp, log)[0]) for B in todo]
        return cases

    device_cases.__doc__ = orig.__doc__
    g.update(device_cases=device_cases, VP_INSTALLED=True)
