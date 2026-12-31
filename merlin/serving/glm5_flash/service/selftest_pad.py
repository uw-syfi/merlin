"""glm-agentx-uc-c64 plan 15: the start-up test that a padded prefill chunk does not depend on what an earlier request left
in the arena past the chunk's valid end (`dsa.valid_end_pos`, `Engine.last_pos`). It runs with the determinism cases, after
the warm-up, through the served engine: every layer, the warmed graphs, the engine's own inputs. No shape is added.

pad_stale_t<T>_c<C>, one for each chunk size at its largest flat and its largest segmented pool-union bucket: from one KDA
state, a full chunk of other tokens leaves its rows past the cut, then the cut chunk runs (its last 128-row block holds
valid and padded rows). The cut chunk's final streams (this rank's valid rows) and ids must be bit-equal after two different
full chunks, on every rank; else the replica exits with determinism_prefill's codes. The context before the chunk is
whatever the start-up left: the same for every run.
Beside it, not gated: the same pair with the padded rows' former growing positions, through the same graph. "sighted" says
whether this rank's rows then differ, i.e. whether the case would have seen the flaw.
Not run without a token arena, without KDA snapshot slots, or on an engine that does not prefill (or the CPU stub).

`install` (called once at the end of selftest.py) adds the cases without moving a line of selftest.py: its regions'
source lines are part of their compile-cache keys."""

from __future__ import annotations

PREFIX = "pad_stale_"
CUT = {2048: 1470, 512: 318}  # valid rows: 62 of them beside padded rows in one block, the last pool open (2 keys)
SLOT = 1


def shapes(ecfg) -> list[tuple[int, int, int]]:
    """[(T, C, chunk start)] of the cases on this engine."""
    from merlin.serving.glm5_flash.neuron.ops import dsa

    from . import settings as S

    if not (getattr(ecfg, "arena_tokens", 0) and getattr(ecfg, "kda_snaps", 0)):
        return []
    cp, best = int(getattr(ecfg, "arena_cp", 1) or 1), {}
    for kind, T, C, *_ in S.warm_shapes(ecfg):
        if kind == "prefill" and T in CUT and dsa.union_t_on(C):
            k = (T, C > dsa.CP_SEG_FROM_TOKENS)
            best[k] = max(C, best.get(k, 0))
    out = []
    for (T, _), C in sorted(best.items(), reverse=True):
        st = start_of(ecfg, T, C, CUT[T])
        if st is not None and 2048 * cp + st + T <= ecfg.arena_tokens * cp:
            out.append((T, C, st))
    return out


def start_of(ecfg, T: int, C: int, cut: int, deepest: bool = True) -> int | None:
    """The deepest (or the shallowest) page-aligned chunk start at which T rows and `cut` rows both run in (T, C)."""
    r = range(0, C - T + 1, 2048)
    for s in reversed(r) if deepest else r:
        if ecfg.prefill_shape([(s, T)]) == ecfg.prefill_shape([(s, cut)]) == (T, C):
            return s
    return None


def ids_of(start: int, n: int, content: int = 0) -> list[int]:
    """n + 1 token ids from position start on (the last one: the chunk's next token); content: other ids."""
    return [1000 + (7919 * (start + i) + 50021 * content) % 150000 for i in range(n + 1)]


def grown(start: int, n: int, T: int) -> int:
    """`Engine.last_pos` of the former growing positions."""
    return start + T - 1


def local_valid(rank: int, tp: int, T: int, n: int) -> int:
    """How many of this rank's T / tp rows of its group's chunk are valid."""
    r = T // tp
    return max(0, min(r, n - (rank % tp) * r))


def case(eng, ecfg, rank: int, T: int, C: int, st: int):
    """-> fn() -> (1 when this rank's bits differ, detail), as `selftest.determinism_cases`' cases."""
    from .scheduler import PrefillChunk

    def fn():
        from . import selftest as ST

        base, Z, v = 2048 * int(ecfg.arena_cp or 1), ecfg.kda_snaps, local_valid(rank, ecfg.tp, T, CUT[T])

        def run(n: int, content: int = 0) -> tuple:
            eng.run_ops([[("restore", Z, SLOT)]] * ecfg.dp)
            ids = ids_of(st, n, content)
            h = eng.prefill_launch([PrefillChunk(SLOT, st, ids[:n], ids[n], base) for _ in range(ecfg.dp)])
            if tuple(h.shape) != ("prefill", T, C):
                raise RuntimeError(f"launched {h.shape}, expected a prefill at ({T}, {C})")
            streams, out = ST.det_step_outputs(eng, h)
            return streams[:v], out

        eng.run_ops([[("snap", SLOT, Z)]] * ecfg.dp)
        got = {"served": [], "grown": []}
        for content in (1, 2):
            run(T, content)
            got["served"].append(run(CUT[T]))
            eng.last_pos = grown  # (the instance's; the class keeps the served one)
            try:
                got["grown"].append(run(CUT[T]))
            finally:
                del eng.last_pos
        same = {k: ST.det_same(*x) for k, x in got.items()}
        return int(not same["served"]), dict(start=st, valid_rows=v, sighted=not same["grown"])

    return fn


def install(g: dict) -> None:
    """Extend `determinism_cases` in the selftest module's globals `g`; the cases use determinism_prefill's exit codes."""
    if g.get("PAD_STALE_INSTALLED"):
        return
    orig = {k: g[k] for k in ("determinism_cases", "exit_code", "tol_of")}

    def determinism_cases(eng, ecfg, rank: int, log, gather, admit=None, fb=None) -> list[tuple]:
        out = orig["determinism_cases"](eng, ecfg, rank, log, gather, admit=admit, fb=fb)
        if not hasattr(eng, "last_pos"):
            return out
        return out + [(f"{PREFIX}t{T}_c{C}", case(eng, ecfg, rank, T, C, st)) for T, C, st in shapes(ecfg)]

    def exit_code(test: str, kind: str) -> int:
        return orig["exit_code"]("determinism_prefill" if test.startswith(PREFIX) else test, kind)

    def tol_of(test: str) -> float:
        return 0.0 if test.startswith(PREFIX) else orig["tol_of"](test)

    for k, f in (("determinism_cases", determinism_cases), ("exit_code", exit_code), ("tol_of", tol_of)):
        f.__doc__ = orig[k].__doc__
        g[k] = f
    g["PAD_STALE_INSTALLED"] = True
