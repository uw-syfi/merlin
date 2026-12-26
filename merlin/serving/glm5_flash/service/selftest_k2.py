"""glm-agentx-uc-c64 plan 14: the start-up self-test of the CP decode site at 3 verify rows per request (MTP k 2, level 4:
`dsa_cp_site_r2n3_nki`).

The cases are `selftest_k1`'s, run at 3 rows per request: `_AT3` holds that module's functions rebound to globals where
NREQ is 3 and the case names say n3 (selftest_k1.py itself, and so the graphs of its cases, stay as they were).
- `cp_site_n3_cases`: one case per served (rows, bucket) shape, level 4 against level 2 (12 + 12 rows), o bit for bit.
- `cp_combine_n3_cases`: the NKI combine against the XLA ops (o and o_lat bit for bit).
- `check_site_coverage`: a served 3-row site without its bitwise case stops the start.
- `cp_select_n3_case_run`: the unfused site (the buckets below the fused scores' gate) with 24 rows as 12 + 12 select
  calls, the NKI route against the torch route, o bit for bit.
The KDA chain-of-3 kernel's case is selftest.py's own (kda_chain3_b24)."""

from __future__ import annotations

import types

from . import selftest_k1 as _K1

NREQ = 3  # verify rows per request at MTP k 2


def cp_site_n3_case_name(B: int, C: int) -> str:
    return f"dsa_cp_site_n3_b{B}_{C}"


def cp_combine_n3_case_name(B: int, level: int) -> str:
    return f"dsa_cp_combine_n3_b{B}_l{level}"


def cp_select_n3_case_name(B: int, C: int) -> str:
    return f"dsa_cp_decode_select_n3_b{B}_{C}"


def _rebound() -> dict:
    """selftest_k1's globals with its functions rebound to them, at 3 rows per request."""
    g = dict(vars(_K1))
    for k, f in vars(_K1).items():
        if isinstance(f, types.FunctionType) and f.__module__ == _K1.__name__:
            g[k] = types.FunctionType(f.__code__, g, f.__name__, f.__defaults__, f.__closure__)
            g[k].__kwdefaults__ = f.__kwdefaults__
    g.update(NREQ=NREQ, cp_site_n2_case_name=cp_site_n3_case_name, cp_combine_n2_case_name=cp_combine_n3_case_name)
    return g


_AT3 = _rebound()
cp_site_n3_cases, cp_site_n3_case_run = _AT3["cp_site_n2_cases"], _AT3["cp_site_n2_case_run"]
cp_combine_n3_cases, cp_combine_n3_case_run = _AT3["cp_combine_n2_cases"], _AT3["cp_combine_n2_case_run"]
case_inputs, served_sites, check_site_coverage = (_AT3[k] for k in ("case_inputs", "served_sites",
                                                                    "check_site_coverage"))


def cp_select_n3_cases(ecfg) -> tuple[tuple[int, int], ...]:
    """((rows B, bucket C), ...): the shapes a k 2 engine serves with the unfused site and its select kernels, the widest
    bucket per row count. None on the prefill pool: it runs no verify, and its spec_rows (16) hold no whole requests."""
    dsa, cp, pl = _K1._shapes(ecfg)
    if cp <= 1 or int(ecfg.spec_n) != NREQ or not getattr(ecfg, "dp_spec", False):
        return ()
    level, rows = int(getattr(ecfg, "dsa_cp_fuse", 0) or 0), _K1._fused(ecfg)
    return tuple((B, C) for B in ecfg.spec_rows
                 for C in [C for C in pl if dsa.cp_select_uses_kernel(B, pl[C], cp)
                           and not (level >= 2 and B in rows and dsa._qk_ok(B, NREQ, pl[C]))][-1:])


def _select_region(q, q_idx, wts, w, lat, pk, base_r, start, C, cp, ag, rs, route):
    """`dsa.cp_decode` at 3 rows per request, unfused, select route "nki" | "torch" -> o."""
    from merlin.serving.glm5_flash.neuron.ops import dsa

    return dsa.cp_decode(q, q, q_idx, wts, w, lat, pk, base_r, start, C, NREQ, ag, rs, cp, fuse=0, select=route)[0]


def cp_select_n3_case_run(S, cp: int, rank: int, w, compile_fn, dev, log, ag, rs, C: int, B: int) -> float:
    """The unfused site's two select routes at (B, C) on every kind's inputs: 0.0 when o agrees bit for bit and is
    finite, else inf. Every rank of the TP group runs it."""
    import functools

    import torch

    fns = [compile_fn(functools.partial(_select_region, C=C, cp=cp, ag=ag, rs=rs, route=r)) for r in ("nki", "torch")]
    res = {}
    for kind in _K1.COMBINE_KINDS:
        ins = case_inputs(S, cp, w["w_uk"].shape[0], rank, _K1.SEED, C, B, kind)
        args = [t.to(dev) for t in ins[:3]] + [w] + [t.to(dev) for t in ins[3:]]
        a, b = (f(*args).cpu() for f in fns)
        res[kind] = bool(S.bits_equal(a, b)) and bool(torch.isfinite(a.float()).all())
    log(f"selftest {cp_select_n3_case_name(B, C)} (unfused cp_decode, NKI vs torch select, B {B} n {NREQ}, C {C}, rank "
        f"{rank}; bitwise o): {res}")
    return 0.0 if res and all(res.values()) else float("inf")


def install(g: dict) -> None:
    """Chain the 3-row cases and rule onto selftest_k1's (once, after its install at the end of selftest.py): engines at
    2 or 4 rows per request get exactly the cases they had."""
    if g.get("K2_INSTALLED"):
        return
    import functools
    import sys

    g.pop("K1_INSTALLED", None)  # (selftest_k1's install once more, at 3 rows per request)
    _AT3["install"](g)
    base = g["cp_r2_combine_cases"]

    @functools.wraps(base)
    def cp_r2_combine_cases(eng, cpw, wd_attn, compile_fn, dev, log, E):
        cases = base(eng, cpw, wd_attn, compile_fn, dev, log, E)
        S = sys.modules[g["__name__"]]
        env = (S, cpw, eng.tp_rank, wd_attn, compile_fn, dev, log, E._tp_gather, E._tp_rs)
        return cases + [S.Case(cp_select_n3_case_name(B, C), _K1.TEST,
                               lambda B=B, C=C: cp_select_n3_case_run(*env, C, B))
                        for B, C in cp_select_n3_cases(eng.ecfg)]

    g.update(cp_r2_combine_cases=cp_r2_combine_cases, K2_INSTALLED=True)
