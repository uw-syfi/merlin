"""Plan 151 (EngineConfig.lm_head_world "mtp"): the world-vocab MTP draft heads on CPU.

Ported from the campaign's test_lm_head_world.py (E2E15 j796's tree), served tests only: the decode and HBM bench
tests (bench_pd_decode's --lw-ab / --lw-selftest-only / --hbm-ready-only, bench.hbm_arms, bench_lm_head_world's stage
0b) and the never-served "all" mode (the verify head too) are not ported; FLASHNEXT_LM_HEAD_NKI's modes are the head
impl "nki_wt" (the kernel variant wt_v2048_hw where the kernels import: `lm_head.available`).

- config: lm_head_world "0" | "mtp" and its refusals (another mode, no split DP); the served deployment's decode pool
  sets "mtp" (PD_200M_LM_HEAD_WORLD), every other pool "0"; FLASHNEXT_LM_HEAD_WORLD overrides;
- the full-vocab verifier: one fp32 logits matrix per case (integer logits: every row's max ties at thousands of ids
  across every slice, plus planted maxima at the world-slice / TP-slice / LNC-program / V-tile edges), sliced as TP4
  (4 x 62,080: argmax_local + argmax_combine) and as world (32 x 7,760: world_pack + world_combine); ids and max values
  bit for bit, B in {12, 16, 24} x (B x (k + 1) rows, B rows); the dup row layout (N % tp != 0);
- the served MTP head stages (program._Builder.head) on 32 emulated ranks (threads, rank-ordered all-gathers): the
  world form against the TP head stages (flag "0"), every rank's group ids and world ids layout bit for bit, sliced
  and dup row forms; exact integer data, so a logit does not depend on the matmul's shape;
- the start-up self-test (lm_head.world_self_test) on 32 emulated ranks: passes, and raises on every rank when one
  rank's world slice is wrong (scaled by 2) or its planted tie partner is lost; the tree pass catches a tie rule the
  other way or a blend; a device error names its N, pass and piece (j775); its TP reference's combine on the host
  (lm_head.tp_combine_host) is argmax_combine; compiled (dynamo, a lite-like backend), it releases its own graphs and
  loaded programs and nothing else (j781: its 13 programs stayed loaded);
- the combine's tree (head.world_max_tree, after j775's out-of-bound argmax + gather at C 192): the first maximum bit
  for bit on planted ties (-0.0 / +0.0, -inf, NaN, subnormals, odd slice counts), and no argmax / max / gather left in
  the combine's traced graph (the DP group's index_select the only runtime index); no dtype view in the pack's or the
  combine's graph (j777: neuronx-cc folded the pack's fp32 -> int32 view into converting DMAs at C > 128);
- the decode chain's regions under "mtp": the same 12 regions, R0-R7 with the flag-off signatures (shared templates),
  the MTP heads' collectives (+1 world row gather per head in seg 0, the packed world gather in seg 1, no TP gathers);
- the loader: the world slice next to the TP slice (bit for bit unchanged), 39.7 MB per rank at world 32;
- (needs nki) nki.simulate: the served kernel's per-slice (max, id) combined over 2 / 8 adjacent world slices equals
  the kernel on their union (bit for bit), through the > 128-row chunking, with planted ties; (needs neuronx-cc) the
  served kernel compiles at the world slice's shapes.
"""

from __future__ import annotations

import hashlib
import shutil
import sys
import threading
import types
import weakref

import pytest
import torch

from merlin.serving.qwen3_8_flash_next.neuron.engine import program as prog
from merlin.serving.qwen3_8_flash_next.neuron.engine.config import LM_HEAD_WORLD_ENV, EngineConfig
from merlin.serving.qwen3_8_flash_next.neuron.ops import head as head_ops
from merlin.serving.qwen3_8_flash_next.neuron.ops import lm_head as LM
from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_sharded as SH
from merlin.serving.qwen3_8_flash_next.service import pd_geometry
from merlin.serving.qwen3_8_flash_next.service.profiles import PROFILES

PROFILE = "PD_DECODE_8C_B24_V2G_K3_FP8KV_LA"
V, WORLD, TP = 248320, 32, 4
DP = WORLD // TP
SERVED = "AGENTX_PD16_200M_B24_K3_T4096"
NEURONX_CC = shutil.which("neuronx-cc") is not None


def _ecfg(flag: str, **kw) -> EngineConfig:
    k = dict(PROFILES[PROFILE].engine_kwargs())
    k.update(lm_head_world=flag, **kw)
    return EngineConfig(**k)


def _bits(t):
    t = t.contiguous()
    return t.view({torch.float32: torch.int32, torch.bfloat16: torch.int16}.get(t.dtype, t.dtype))


# ------------------------------------------------------------------------------------------------------- config
def test_config_modes_and_refusals(monkeypatch):
    monkeypatch.delenv(LM_HEAD_WORLD_ENV, raising=False)
    assert _ecfg("0").lm_head_world == "0"
    assert _ecfg("mtp").lm_head_world == "mtp"
    for bad in ("1", "all"):  # "all" (the verify head over the world slices too) was never served: not a mode
        with pytest.raises(ValueError, match="expected one of"):
            _ecfg(bad)
    with pytest.raises(ValueError, match="split DP"):
        _ecfg("mtp", dp_mode="replicate", decode_chain=None)
    assert PROFILES[PROFILE].engine_kwargs()["lm_head_world"] == "0"  # the engine profile keeps main's TP heads
    monkeypatch.setenv(LM_HEAD_WORLD_ENV, "mtp")
    assert PROFILES[PROFILE].engine_kwargs()["lm_head_world"] == "mtp"


def test_the_served_decode_pool_runs_the_world_mtp_heads(monkeypatch):
    """E2E15 j796's FLASHNEXT_LM_HEAD_WORLD=mtp, folded into the served deployment (PD_200M_LM_HEAD_WORLD): its
    decode pool's EngineConfig has lm_head_world "mtp", its prefill pools and every other deployment's pools "0";
    the variable still overrides the pool's field."""
    monkeypatch.delenv(LM_HEAD_WORLD_ENV, raising=False)

    def modes(name):
        return {ps.name: EngineConfig(**pp.engine_kwargs()).lm_head_world for ps, pp in PROFILES[name].pool_profiles()}

    assert modes(SERVED) == {"prefill0": "0", "prefill1": "0", "decode": "mtp"}
    for name in ("AGENTX_PD16", "AGENTX_PD16_B16", "AGENTX_PD16_200M_B24_K3_V2"):
        assert set(modes(name).values()) == {"0"}, name
    monkeypatch.setenv(LM_HEAD_WORLD_ENV, "0")
    assert modes(SERVED)["decode"] == "0"


def test_world_variant_names_the_served_schedule(monkeypatch):
    """head.world_variant: the served argmax schedule's name (lm_head.ARGMAX_ENTRY's "wt_v2048_hw", E2E15's stage
    kinds lm_head_world.wt_v2048_hw / argmax_combine_world.wt_v2048_hw) for head impl "nki_wt" where the kernels
    import; None (the BF16 torch fallback, kinds *.torch) without them or for another impl."""
    assert LM.ARGMAX_ENTRY == "lm_head_argmax_" + LM.ARGMAX_SCHEDULE == "lm_head_argmax_wt_v2048_hw"
    monkeypatch.setattr(LM, "available", lambda: False)
    assert head_ops.world_variant("nki_wt") is None
    monkeypatch.setattr(LM, "available", lambda: True)
    assert head_ops.world_variant("nki_wt") == "wt_v2048_hw"
    assert head_ops.world_variant("torch") is None and head_ops.world_variant("nki") is None


# ------------------------------------------------------------------------- (b) full-vocab logits: TP4 vs world
def _planted_logits(M: int, seed: int) -> tuple[torch.Tensor, list]:
    """Integer fp32 logits [M, V] in [-40, 40] (each row's max ties at ~V/81 ids over every slice), every third row
    planted: 100.0 at a world_tie_spec case's ids (the slice / TP slice / program / V-tile edges)."""
    g = torch.Generator().manual_seed(seed)
    lg = torch.randint(-40, 41, (M, V), generator=g, dtype=torch.int16).float()
    spec = LM.world_tie_spec(V, WORLD, TP, H=2560)
    cases = [ids for _, ids in spec["planted"]]
    planted = []
    for r in range(0, M, 3):
        ids = cases[(r // 3) % len(cases)]
        lg[r, list(ids)] = 100.0
        planted.append((r, min(ids)))
    return lg, planted


@pytest.mark.parametrize("B", [12, 16, 24])
@pytest.mark.parametrize("head", ["mtp_p1", "mtp"])
def test_full_vocab_logits_tp4_vs_world_bitwise(B, head):
    # rows per DP group: B x (k + 1) (k = 3: the host step's MTP pass 1) or B (the chain's MTP passes)
    N = B * 4 if head == "mtp_p1" else B
    M = DP * N
    lg, planted = _planted_logits(M, seed=1000 + B + (7 if head == "mtp_p1" else 0))
    Vt, Vw = V // TP, V // WORLD
    # the TP4 heads: per group g, TP rank t: argmax_local over its 62,080 ids, gathered over t, argmax_combine
    ids4, max4 = [], []
    for g in range(DP):
        rows = lg[g * N:(g + 1) * N]
        vs, is_ = zip(*[head_ops.argmax_local_torch(rows[:, t * Vt:(t + 1) * Vt], t * Vt) for t in range(TP)])
        vals, idx = torch.stack(vs), torch.stack(is_)
        r = torch.argmax(vals, 0, keepdim=True)
        ids4.append(head_ops.argmax_combine(vals, idx))
        max4.append(torch.gather(vals, 0, r)[0])
    ids4, max4 = torch.stack(ids4), torch.stack(max4)  # [DP, N]
    # the world heads: every world slice over every group's rows (group-major), packed, gathered, combined
    packs = [head_ops.world_pack(*head_ops.argmax_local_torch(lg[:, s * Vw:(s + 1) * Vw], s * Vw), DP)
             for s in range(WORLD)]
    gathered = torch.cat(packs, 0)  # [WORLD, 2, DP, N]
    for g in range(DP):
        own, out, mx = head_ops.world_combine(gathered, TP, torch.tensor([g]))
        assert torch.equal(own, ids4[g]), (g, (own != ids4[g]).nonzero()[:4])
        assert torch.equal(out, ids4.repeat_interleave(TP, 0))
        assert torch.equal(_bits(mx), _bits(max4))
    # and the truth: the full-vocab first maximum
    tv, ti = torch.max(lg, -1)
    assert torch.equal(ids4.reshape(-1), ti.to(torch.int32)) and torch.equal(_bits(max4.reshape(-1)), _bits(tv))
    for r, want in planted:
        assert int(ti[r]) == want


def test_world_combine_dup_rows_layout():
    """N % tp != 0 (B10's MTP passes, the prefill head's last rows): every rank's copy is gathered ([world N] rows,
    rank-major); the combine keeps today's ids.ag layout (row r = group r // tp)."""
    N, Vw = 10, 64
    Vfull = Vw * WORLD
    g = torch.Generator().manual_seed(5)
    lg_g = torch.randint(-3, 4, (DP, N, Vfull), generator=g).float()  # per group rows
    lg_dup = lg_g.repeat_interleave(TP, 0).reshape(WORLD * N, Vfull)
    packs = [head_ops.world_pack(*head_ops.argmax_local_torch(lg_dup[:, s * Vw:(s + 1) * Vw], s * Vw), WORLD)
             for s in range(WORLD)]
    gathered = torch.cat(packs, 0)  # [WORLD, 2, WORLD, N]
    tv, ti = torch.max(lg_g, -1)  # [DP, N]
    for g_ in range(DP):
        own, out, mx = head_ops.world_combine(gathered, TP, torch.tensor([g_]))
        assert torch.equal(own, ti[g_].to(torch.int32))
        assert torch.equal(out, ti.to(torch.int32).repeat_interleave(TP, 0))
        assert torch.equal(_bits(mx), _bits(tv.repeat_interleave(TP, 0)))


# ------------------------------------------------------------------------------- 32 emulated ranks (threads)
class _Group:
    def __init__(self, n):
        self.n, self.bar, self.buf = n, threading.Barrier(n), [None] * n

    def all_gather(self, i, x):
        self.buf[i] = x.clone()
        self.bar.wait()
        out = torch.cat([self.buf[j] for j in range(self.n)], 0)
        self.bar.wait()
        return out


class _Ranks:
    """WORLD thread ranks; all_gather(x, scope) concatenates the scope's ranks' x on dim 0 in rank order."""

    def __init__(self, world=WORLD, tp=TP):
        self.world, self.tp = world, tp
        self.w = _Group(world)
        self.t = [_Group(tp) for _ in range(world // tp)]
        self.tl = threading.local()

    def all_gather(self, x, scope="tp"):
        r = self.tl.rank
        if scope == "world":
            return self.w.all_gather(r, x)
        assert scope == "tp", scope
        return self.t[r // self.tp].all_gather(r % self.tp, x)

    def run(self, fn, main=None):
        """fn(r) on every rank r, each on its own thread (rank `main` on the calling thread)."""
        res, err = {}, []

        def go(r):
            self.tl.rank = r
            try:
                res[r] = fn(r)
            except BaseException as e:  # noqa: BLE001
                err.append((r, e))
                for gr in [self.w] + self.t:
                    gr.bar.abort()

        th = [threading.Thread(target=go, args=(r,)) for r in range(self.world) if r != main]
        for t in th:
            t.start()
        if main is not None:
            go(main)
        for t in th:
            t.join()
        if err:
            first = next((e for _, e in err if not isinstance(e, threading.BrokenBarrierError)), err[0][1])
            raise first
        return [res[r] for r in range(self.world)]


def _int_head(Vs: int, H: int, seed: int):
    """BF16 lm_head [Vs, H] in {-1, 0, 1}: with rows in {-1, 0, 1} and H <= 256 every logit is an integer of at most
    256 in magnitude, exact in fp32 and in BF16, so a world slice's logits are the TP slice's whatever the matmul's
    shape (the property the device kernel has by layout), and rows tie at many ids."""
    g = torch.Generator().manual_seed(seed)
    return torch.randint(-1, 2, (Vs, H), generator=g).to(torch.bfloat16)


def _rank_head(full: torch.Tensor, r: int) -> dict:
    """Rank r's head weights as load_rank_weights builds them (head impl nki_wt: the TP slice transposed) + the world
    slice."""
    Vt = full.shape[0] // TP
    t = r % TP
    w = {"lm_head_t": full[t * Vt:(t + 1) * Vt].t().contiguous(),
         "vocab_start": torch.tensor([t * Vt], dtype=torch.int32)}
    w.update(head_ops.shard_head_world(full, r, WORLD))
    return w


def _head_stages(ecfg, cfg, out: str):
    b = prog._Builder(ecfg, cfg, "mtp_decode", L=1)
    b.head("src", "w.Lmtp.final_hc", layer="mtp_final", out=out)
    return [s for s in b.st if not s.name.endswith("final_mix")]


@pytest.fixture(scope="module")
def cfg():
    c, _ = pd_geometry.text_config()
    return c


@pytest.mark.parametrize("N", [24, 16, 12, 96, 64, 10])
def test_head_stages_world_vs_tp_on_32_ranks(cfg, monkeypatch, N):
    """The served MTP head stages, flag "mtp" against flag 0 on the same rows and weights: every rank's tgt (its
    group's ids) and out (every group's, the ids.ag layout) bit for bit."""
    monkeypatch.setattr(LM, "available", lambda: True)  # the served kernel variant (the torch fallback on CPU)
    out, flag = "mtp.next_ids", "mtp"
    st0 = _head_stages(_ecfg("0"), cfg, out)
    st1 = _head_stages(_ecfg(flag), cfg, out)
    pre, tgt = f"{out}.", f"{out}.local"
    assert [s.name for s in st0] == [f"{pre}lm_head", f"{pre}lm_head.ag", f"{pre}argmax_combine", f"{pre}ids.ag"]
    assert [s.name for s in st1] == [f"{pre}lm_head.rows", f"{pre}lm_head", f"{pre}lm_head.ag",
                                     f"{pre}argmax_combine"]
    assert [(s.kind, s.seg) for s in st1] == [("all_gather", 0), ("lm_head_world.wt_v2048_hw", 0),
                                             ("all_gather", 1), ("argmax_combine_world.wt_v2048_hw", 1)]
    H, Vfull = 256, 2048  # world slice 64 ids, TP slice 512
    full = _int_head(Vfull, H, seed=N)
    g = torch.Generator().manual_seed(77 + N)
    x_all = torch.randint(-1, 2, (DP * N, H), generator=g).to(torch.bfloat16)
    x_all[::5] = 0  # all-zero rows: every id ties (lowest id 0 must win)
    R = _Ranks()
    monkeypatch.setattr(prog, "_all_gather", R.all_gather)

    def rank(r):
        res = {}
        for nm, st in (("tp", st0), ("world", st1)):
            env = {"w.head": _rank_head(full, r), "tp_rank": torch.tensor([r % TP]),
                   "dp_rank": torch.tensor([r // TP]), f"{pre}sample": x_all[(r // TP) * N:(r // TP + 1) * N].clone()}
            for s in st:
                s.fn(env)
            res[nm] = (env[tgt].clone(), env[out].clone())
        return res

    got = R.run(rank)
    logits = torch.matmul(x_all.float(), full.float().t())  # exact
    truth = torch.max(logits, -1).indices.to(torch.int32).reshape(DP, N)
    for r, res in enumerate(got):
        (t0, o0), (t1, o1) = res["tp"], res["world"]
        assert torch.equal(t0, t1) and torch.equal(o0, o1), (r, (t0 != t1).nonzero()[:4])
        assert torch.equal(t1, truth[r // TP]) and torch.equal(o1, truth.repeat_interleave(TP, 0))


@pytest.mark.parametrize("corrupt", [False, True, "ties"])
def test_world_self_test_on_32_ranks(monkeypatch, corrupt):
    """lm_head.world_self_test as the engine runs it (compile_fn None: eager), N per group 16 / 24 / 64 / 96 and a dup
    count (10): passes; with one rank's world slice scaled by 2, every rank raises (the gathered flags)."""
    monkeypatch.setattr(LM, "available", lambda: True)
    H, Vfull = 256, 2048
    full = _int_head(Vfull, H, seed=3)
    R = _Ranks()
    if corrupt == "ties":  # rank 1's planted world slice loses its tie partner at the world slice 0|1 edge (id 64)
        tie_w = LM.world_tie_weight

        def bad_tie_weight(spec, v0, v1, H_, transposed=True):
            w_ = tie_w(spec, v0, v1, H_, transposed)
            if v0 == Vfull // WORLD:
                w_[:, 0] = 0
            return w_

        monkeypatch.setattr(LM, "world_tie_weight", bad_tie_weight)

    def rank(r):
        w = _rank_head(full, r)
        if corrupt is True and r == 13:  # rank 13's world slice scaled by 2 (exact): its rows' maxima change
            w["lm_head_t_world"] = (w["lm_head_t_world"].float() * 2).to(torch.bfloat16)
        return LM.world_self_test(w, world=WORLD, tp=TP, rank=r, group_rows=(16, 24, 64, 96, 10),
                                  ag_world=lambda x: R.all_gather(x, "world"), device=torch.device("cpu"),
                                  int_rows=True)

    if corrupt:
        with pytest.raises(RuntimeError, match="FAILED"):
            R.run(rank)
        return
    reps = R.run(rank)
    assert all(rp["ok"] for rp in reps)
    rp = reps[0]
    assert rp["variant"] == LM.ARGMAX_SCHEDULE and rp["ref_mode"] == "nki_wt"
    assert rp["planted_cases"] >= 12 and set(rp["rows"]) == {"N10", "N16", "N24", "N64", "N96"}
    assert rp["rows"]["N10"]["form"] == "dup" and rp["rows"]["N24"]["form"] == "sliced"
    assert rp["rows"]["N96"]["world_rows"] == 768 and rp["rows"]["N10"]["world_rows"] == 320
    assert all(rp["rows"][k][p_]["combine_vs_host"] == 0 for k in rp["rows"] for p_ in ("real", "ties", "tree"))
    assert rp["tree_cases"] == len(LM.TREE_CASES) == 10
    assert all(not any(v for k_, v in rp["rows"][k]["tree"].items()) for k in rp["rows"])


@pytest.mark.parametrize("bad", ["ties_to_upper", "blend_select"])
def test_world_self_test_tree_pass_catches_the_tie_rule(monkeypatch, bad):
    """The tree pass (synthetic packs through the combine piece alone) fails the self-test when the device's tree
    breaks exact ties the other way (>=: the upper slice) or carries values by a 0/1 blend instead of a select (the
    lower slice's -0.0 against an upper +0.0 comes back +0.0), however the earlier passes fare."""
    monkeypatch.setattr(LM, "available", lambda: True)
    H, Vfull = 256, 2048
    full = _int_head(Vfull, H, seed=3)
    R = _Ranks()

    def tree(vals, ids):
        while vals.shape[0] > 1:
            n = vals.shape[0] // 2
            v2, i2 = vals.reshape(n, 2, -1), ids.reshape(n, 2, -1)
            if bad == "ties_to_upper":
                up = v2[:, 1] >= v2[:, 0]
                vals, ids = torch.where(up, v2[:, 1], v2[:, 0]), torch.where(up, i2[:, 1], i2[:, 0])
            else:
                up = (v2[:, 1] > v2[:, 0]).to(torch.float32)
                vals, ids = up * v2[:, 1] + (1 - up) * v2[:, 0], up * i2[:, 1] + (1 - up) * i2[:, 0]
        return vals[0], ids[0]

    monkeypatch.setattr(head_ops, "world_max_tree", tree)
    logs = []

    def rank(r):
        return LM.world_self_test(_rank_head(full, r), world=WORLD, tp=TP, rank=r, group_rows=(24,),
                                  ag_world=lambda x: R.all_gather(x, "world"), device=torch.device("cpu"),
                                  int_rows=True, log=logs.append)

    with pytest.raises(RuntimeError, match="FAILED"):
        R.run(rank)
    tree_lines = [m for m in logs if "N24 tree pass:" in m]
    assert tree_lines and "ok" not in tree_lines[0].split("tree pass:")[1], tree_lines
    assert ("ids_differ" if bad == "ties_to_upper" else "max_bits_differ") in tree_lines[0]


def test_world_self_test_names_the_failing_piece(monkeypatch):
    """j775: a device error in a piece (there: an out-of-bound indirect DMA read back as nrta status=1006) is raised
    on every rank naming its N, pass and piece, and logged."""
    monkeypatch.setattr(LM, "available", lambda: True)
    H, Vfull = 256, 2048
    full = _int_head(Vfull, H, seed=3)
    R = _Ranks()
    comb = head_ops.world_combine
    calls = []

    def flaky(packed, tp, dp_rank):
        if packed.shape[-1] == 24:  # the device's combine at N 24 (the host's check never runs: it raises first)
            raise RuntimeError("nrta status=1006")
        calls.append(packed.shape[-1])
        return comb(packed, tp, dp_rank)

    monkeypatch.setattr(head_ops, "world_combine", flaky)
    logs = []

    def rank(r):
        return LM.world_self_test(_rank_head(full, r), world=WORLD, tp=TP, rank=r, group_rows=(16, 24),
                                  ag_world=lambda x: R.all_gather(x, "world"), device=torch.device("cpu"),
                                  int_rows=True, log=logs.append)

    with pytest.raises(RuntimeError, match=r"N24 real pass, combine \(world all-gather, world_combine\): "
                                           r"RuntimeError: nrta status=1006"):
        R.run(rank)
    assert any("N16 ties pass: ok" in m for m in logs) and any("N24 real pass, combine" in m for m in logs)
    assert set(calls) == {16}


# ------------------------------------------------- the self-test releases what it loaded (plan 151 fix, after j781)
_AG: dict = {}


@torch.library.custom_op("p151rel::ag_world", mutates_args=())
def _ag_world_op(x: torch.Tensor) -> torch.Tensor:
    """The world all-gather as one opaque op (dynamo puts it in the graph, as the device's collective): the emulated
    ranks' rank-ordered all-gather when the compiled graph runs."""
    return _AG["ranks"].all_gather(x, "world")


@_ag_world_op.register_fake
def _(x):
    return x.new_empty((_AG.get("world", WORLD) * x.shape[0], *x.shape[1:]))


class _Exec:
    """A loaded program's executor (lite: torch.classes.neuron.Executor; its NEFF stays loaded while it lives)."""

    dropped: list = []

    def __init__(self, key):
        self.key = key

    def __del__(self):
        _Exec.dropped.append(self.key)


class _Art:
    """A compiled graph's backend artifact (lite: NeuronOutputCode, which holds the cache key, not the executor)."""

    def __init__(self, key, gm):
        self.key, self.gm = key, gm


class _RankLite(types.ModuleType):
    """lite's native_backend for emulated ranks: each device rank is its own process with its own backend module, so
    _EXECUTORS and _EXECUTE_METADATA resolve to the calling thread's rank's (by_rank[rank])."""

    _EXECUTORS = property(lambda self: self.by_rank[self.rank_of()][0])
    _EXECUTE_METADATA = property(lambda self: self.by_rank[self.rank_of()][1])


def _fake_lite(monkeypatch, rank_of=None):
    """A stand-in `libtorch_neuronx_lite.compile.native_backend` in sys.modules: its executors by cache key (never
    evicted by the backend), their execute metadata, the lock and the compiler-args guard; per emulated rank when
    rank_of (the calling thread's rank) is given."""
    if rank_of is None:
        nb = types.ModuleType(LM.LITE_NB)
        nb._EXECUTORS, nb._EXECUTE_METADATA = {}, {}
    else:
        nb = _RankLite(LM.LITE_NB)
        nb.by_rank, nb.rank_of = {r: ({}, {}) for r in range(WORLD)}, rank_of
    nb._EXECUTORS_LOCK, nb._CACHE_KEY_ARGS = threading.Lock(), {}
    monkeypatch.setitem(sys.modules, LM.LITE_NB, nb)
    return nb


def _lite_like_backend(nb, who, built: list):
    """A dynamo backend shaped like lite's native one: a graph's cache key is its code and its inputs' shapes (plus the
    rank: the emulated ranks share one process, the device's each have their own), its executor built on the first
    call and kept in nb._EXECUTORS. who() -> (rank, phase); built gets (rank, phase, key, weakref to the artifact)."""

    def backend(gm, example_inputs):
        r, phase = who()
        sig = ";".join(f"{tuple(t.shape)}:{t.dtype}" for t in example_inputs)
        key = f"r{r}:" + hashlib.sha256(f"{gm.code}|{sig}".encode()).hexdigest()[:16]
        art = _Art(key, gm)
        built.append((r, phase, key, weakref.ref(art)))

        def run(*args):
            with nb._EXECUTORS_LOCK:
                if key not in nb._EXECUTORS:
                    nb._EXECUTORS[key] = _Exec(key)
                    nb._EXECUTE_METADATA[key] = dict(rank=r)
            return art.gm.forward(*args)

        return run

    return backend


def _entries(code) -> list:
    from torch._C._dynamo.eval_frame import _debug_get_cache_entry_list

    return _debug_get_cache_entry_list(code)


def _compiled_fn_names(code) -> set:
    """The `__compiled_fn_*` globals the code object's dynamo cache entries call (installed in its module's dict)."""
    return {n for e in _entries(code) for n in e.code.co_names if n.startswith("__compiled_fn")}


def _in_module(fn, name: str):
    """fn with its own code object named `name`, its globals the lm_head module's (as the engine's heads)."""
    return types.FunctionType(fn.__code__.replace(co_name=name, co_qualname=name), vars(LM), name, fn.__defaults__,
                              fn.__closure__)


def _served_flags(ag):
    def served(n):  # the self-test's flags piece's graph (same code and IO shapes: lite's cache key), served
        return ag(n.reshape(1, -1))

    return served


def _served_own(ag):
    def served(x):  # a served program of its own
        return ag(x * 2 + 1)

    return served


def test_world_self_test_releases_its_programs(monkeypatch):
    """j781: the start-up self-test (compiled pieces, as the engine runs it through rt.compile) left its 13 programs
    loaded past construction (~31 MB of non-tensor device memory per rank). On 32 emulated ranks, rank 0 compiled
    through dynamo with a lite-like backend (in the main thread: dynamo compiles from one thread; ranks 1-31 eager
    peers), after the self-test: its four code objects have no cache entries, their compiled artifacts and
    `__compiled_fn_*` globals are gone and the executors its own calls loaded are popped and dropped, in load order;
    two served programs compiled before it from the same module keep their cache entries, globals and executors (the
    same objects) and run again without a recompile, and the one executor the test shares with a served program (the
    flags piece's graph and shapes) stays loaded. No global dynamo reset; the eager ranks release no program."""
    monkeypatch.setattr(LM, "available", lambda: True)
    monkeypatch.setattr(torch._dynamo, "reset", lambda: pytest.fail("a global dynamo reset"))
    R = _Ranks()
    nb = _fake_lite(monkeypatch, rank_of=lambda: R.tl.rank)
    nb._CACHE_KEY_ARGS["guard"] = "kept"
    H, Vfull = 256, 2048
    full = _int_head(Vfull, H, seed=3)
    built = []
    backend = _lite_like_backend(nb, lambda: (R.tl.rank, R.tl.phase), built)

    def compile_(f):
        return torch.compile(f, backend=backend, fullgraph=True, dynamic=False)

    one = _Ranks(world=1, tp=1)  # dynamo's imports in this thread first (a thread importing them races the others)
    one.tl.rank = 0
    monkeypatch.setitem(_AG, "ranks", one)
    monkeypatch.setitem(_AG, "world", 1)
    torch.compile(lambda x: _ag_world_op(x + 1), backend=lambda gm, ex: gm.forward, fullgraph=True)(torch.ones(1))
    monkeypatch.setitem(_AG, "ranks", R)
    monkeypatch.setitem(_AG, "world", WORLD)
    globals0 = {k for k in vars(LM) if k.startswith("__compiled_fn")}
    _Exec.dropped.clear()
    held = {}

    def rank(r):
        R.tl.phase = "served"
        sf = _in_module(_served_flags(_ag_world_op), f"p151_served_flags_r{r}")
        so = _in_module(_served_own(_ag_world_op), f"p151_served_own_r{r}")
        c_sf, c_so = (compile_(sf), compile_(so)) if r == 0 else (sf, so)
        n_in, x_in = torch.tensor([r], dtype=torch.int32), torch.full((3,), float(r))
        assert c_sf(n_in).reshape(-1).tolist() == list(range(WORLD))
        c_so(x_in)
        ex0 = dict(nb._EXECUTORS)
        R.tl.phase = "test"
        codes = []

        def cf(f):
            codes.append(f.__code__)
            return compile_(f)

        rep = LM.world_self_test(_rank_head(full, r), world=WORLD, tp=TP, rank=r, group_rows=(24,),
                                 ag_world=_ag_world_op, compile_fn=cf if r == 0 else None,
                                 device=torch.device("cpu"), int_rows=True)
        R.tl.phase = "served"
        n0 = len(built)
        assert c_sf(n_in).reshape(-1).tolist() == list(range(WORLD))  # the served programs as before, no recompile
        assert torch.equal(c_so(x_in), torch.cat([torch.full((3,), 2.0 * q + 1) for q in range(WORLD)]))
        assert len(built) == n0
        assert nb._EXECUTORS.keys() == ex0.keys() and all(nb._EXECUTORS[k] is ex for k, ex in ex0.items())
        held[r] = dict(rep=rep, codes=codes, served=(sf, so), loaded=dict(nb._EXECUTORS),
                       meta=dict(nb._EXECUTE_METADATA))
        return r

    R.run(rank, main=0)
    import gc

    gc.collect()
    assert all(h["rep"]["ok"] for h in held.values()) and len(held) == WORLD
    for r in range(1, WORLD):  # eager peers: nothing compiled, nothing loaded, nothing released
        rel = held[r]["rep"]["released"]
        assert (rel["codes"], rel["cache_entries"], rel["executors"], rel["errors"]) == (4, 0, 0, []), (r, rel)
        assert held[r]["loaded"] == {}
    h = held[0]
    served_keys = [k for _, ph, k, _ in built if ph == "served"]
    test_keys = [k for _, ph, k, _ in built if ph == "test"]
    assert len(served_keys) == 2 and len(test_keys) == 4 and len(h["codes"]) == 4
    own = [k for k in test_keys if k not in served_keys]  # rows, comb, ref; flags: the served flags program's
    assert len(own) == 3 and test_keys[3] == served_keys[0]
    rel = h["rep"]["released"]
    assert (rel["codes"], rel["cache_entries"], rel["executors"], rel["errors"]) == (4, 4, 3, []), rel
    assert _Exec.dropped == own  # popped and dropped (lite: the NEFF unloads), in load order
    assert all(_entries(c) == [] for c in h["codes"])
    assert all(w() is None for _, ph, _, w in built if ph == "test")  # the test's artifacts: gone
    assert all(w() is not None for _, ph, _, w in built if ph == "served")
    assert list(h["loaded"]) == served_keys == list(h["meta"]) and nb._CACHE_KEY_ARGS == {"guard": "kept"}
    served_codes = [f.__code__ for f in h["served"]]
    assert all(len(_entries(c)) == 1 for c in served_codes)
    names = set().union(*(_compiled_fn_names(c) for c in served_codes))
    assert len(names) == 2 and {k for k in vars(LM) if k.startswith("__compiled_fn")} - globals0 == names
    LM.release_programs(served_codes)  # tidy: the lm_head module's dict as before the test
    gc.collect()
    assert {k for k in vars(LM) if k.startswith("__compiled_fn")} == globals0


def test_release_programs_releases_only_what_it_is_given(monkeypatch):
    """release_programs: the given code objects' dynamo cache entries (with their `__compiled_fn_*` globals: the next
    call recompiles) and the given executors (popped with their metadata, dropped in the given order), nothing else:
    another code object's entries and globals, other executors and the compiler-args guard stay; an unknown key is
    skipped; without the lite backend imported (a CPU host) only the graphs; never a global dynamo reset."""
    monkeypatch.setattr(torch._dynamo, "reset", lambda: pytest.fail("a global dynamo reset"))
    monkeypatch.delitem(sys.modules, LM.LITE_NB, raising=False)
    calls = []

    def be(gm, example_inputs):
        calls.append(gm)
        return gm.forward

    def f(x):
        return x * 2 + 1

    a, b = _in_module(f, "p151_release_a"), _in_module(f, "p151_release_b")
    ca, cb = (torch.compile(fn, backend=be, fullgraph=True, dynamic=False) for fn in (a, b))
    for n in (2, 3):
        ca(torch.ones(n))
        cb(torch.ones(n))
    names_a, names_b = _compiled_fn_names(a.__code__), _compiled_fn_names(b.__code__)
    assert len(names_a) == len(names_b) == 2 and (names_a | names_b) <= set(vars(LM))
    assert LM.loaded_programs() == []
    rel = LM.release_programs([a.__code__], ["k"])
    assert rel == dict(codes=1, cache_entries=2, executors=0, errors=[])
    import gc

    gc.collect()
    assert _entries(a.__code__) == [] and len(_entries(b.__code__)) == 2
    assert not names_a & set(vars(LM)) and names_b <= set(vars(LM))
    n0 = len(calls)
    cb(torch.ones(2))
    assert len(calls) == n0
    ca(torch.ones(2))
    assert len(calls) == n0 + 1
    nb = _fake_lite(monkeypatch)
    ex = {k: _Exec(k) for k in ("served", "t1", "t2")}
    nb._EXECUTORS.update(ex)
    nb._EXECUTE_METADATA.update({k: {} for k in ex})
    nb._CACHE_KEY_ARGS["served"] = ("args",)
    refs = {k: weakref.ref(v) for k, v in ex.items()}
    assert LM.loaded_programs() == ["served", "t1", "t2"]
    del ex
    _Exec.dropped.clear()
    rel = LM.release_programs([], ["t1", "gone", "t2"])
    assert rel == dict(codes=0, cache_entries=0, executors=2, errors=[])
    assert _Exec.dropped == ["t1", "t2"] and refs["t1"]() is None and refs["t2"]() is None
    assert list(nb._EXECUTORS) == ["served"] == list(nb._EXECUTE_METADATA) and refs["served"]() is not None
    assert nb._CACHE_KEY_ARGS == {"served": ("args",)}
    LM.release_programs([a.__code__, b.__code__])


def _argmax_first(vals: torch.Tensor) -> torch.Tensor:
    """The reference: per column, the lowest row holding the column's max over its non-NaN values (row 0 when all
    are NaN); -0.0 == +0.0 (the first of them)."""
    v = torch.where(torch.isnan(vals), torch.full_like(vals, float("-inf")), vals)
    m = v.max(0).values
    hit = (v == m) & ~torch.isnan(vals)
    first = torch.where(hit.any(0), hit.int().argmax(0), torch.zeros_like(m, dtype=torch.int64))
    return first


@pytest.mark.parametrize("S", [32, 8, 5, 3, 2, 1])
def test_world_max_tree_first_max_bit_exact(S):
    """head.world_max_tree (the combine's tree: no reduction, no runtime index, no dtype view) = the first maximum over
    S slices, the winner's value bit for bit and its id, on planted ties across slices (equal maxima, -0.0 vs +0.0,
    -inf rows, a NaN in the last slice, all NaN, subnormals) and on random data; ids up to V - 1 as fp32 values."""
    g = torch.Generator().manual_seed(151 + S)
    C = 97
    vals = torch.randn(S, C, generator=g)
    vals[:, 0] = 1.5  # every slice ties: slice 0
    vals[:, 1] = float("-inf")  # every slice -inf: slice 0
    if S > 1:
        vals[:, 2] = -0.0
        vals[S - 1, 2] = 0.0  # -0.0 == +0.0: the first (slice 0's -0.0)
        vals[:, 3] = torch.arange(S, dtype=torch.float32)  # the last slice wins
        vals[S - 1, 4] = float("nan")  # a NaN in the last slice never displaces a block: the max of the rest
        vals[:, 5] = float("nan")  # every slice NaN: slice 0 (its NaN payload carried)
        vals[S // 2, 6] = 3e38
        vals[S - 1, 6] = 3e38  # a tie at a large value: the lower slice
        vals[:, 7] = 1e-45  # subnormal ties: slice 0
        vals[S - 1, 8] = 1e-45
        vals[:S - 1, 8] = 0.0  # a subnormal beats every zero
    Vs = V // max(S, 1)
    ids = (torch.arange(S, dtype=torch.int32) * Vs)[:, None] + torch.randint(0, Vs, (S, C), generator=g,
                                                                            dtype=torch.int32)
    ids[:, 9] = (torch.arange(S, dtype=torch.int32) + 1) * Vs - 1  # each slice's last id (V - 1 in the last)
    vals[:, 9] = torch.arange(S, dtype=torch.float32)
    got_v, got_i = head_ops.world_max_tree(vals, ids.to(torch.float32))
    r = _argmax_first(vals)
    cols = torch.arange(C)
    assert got_v.dtype == torch.float32 and got_i.dtype == torch.float32
    assert torch.equal(_bits(got_v), _bits(vals[r, cols])) and torch.equal(got_i.to(torch.int32), ids[r, cols])
    assert int(got_i[9]) == S * Vs - 1
    if S > 1:
        assert int(r[2]) == 0 and int(r[3]) == S - 1 and int(r[6]) == S // 2 and int(r[8]) == S - 1
        assert int(_bits(got_v)[2]) == int(torch.tensor(-0.0).view(torch.int32))


def test_world_pack_and_combine_graphs_have_no_gather_argmax_or_dtype_view():
    """The pack's and the combine's traced graphs (sliced B24 / C 192 and B96 / C 768, dup B10 shapes): no dtype view
    (j777: the pack's fp32 -> int32 view became converting DMAs at C > 128, the max rounded to an integer), and the
    combine has no argmax / max reduction / gather: the only runtime index left is the DP group's index_select by
    dp_rank (j775: the argmax + gather pair faulted). The ids cross fp32 by value only (`.to`, exact below 2^24)."""
    from torch.fx.experimental.proxy_tensor import make_fx

    def ops_of(gm):
        return [str(n.target) for n in gm.graph.nodes if n.op == "call_function"]

    for R, N in ((DP, 24), (DP, 96), (WORLD, 10)):
        M = R * N
        gp = make_fx(lambda v, i: head_ops.world_pack(v, i, R))(torch.zeros(M), torch.zeros(M, dtype=torch.int32))
        pops = ops_of(gp)
        assert not [o for o in pops if "view.dtype" in o or "bitcast" in o], pops
        pk = torch.zeros(WORLD, 2, R, N, dtype=torch.float32)
        gm = make_fx(lambda p, d: head_ops.world_combine(p, TP, d))(pk, torch.tensor([3], dtype=torch.int64))
        ops = ops_of(gm)
        banned = {o for o in ops if any(b in o for b in ("argmax", "gather", "amax", "max.", "sort", "topk",
                                                         "scatter", "view.dtype", "bitcast"))}
        assert not banned, banned
        assert sum("index_select" in o for o in ops) == 1, ops
    with pytest.raises(AssertionError):
        head_ops.world_combine(torch.zeros(WORLD, 2, DP, 24, dtype=torch.int32), TP, torch.tensor([0]))


def test_tp_combine_host_is_argmax_combine():
    """lm_head.tp_combine_host (the self-test's TP reference, on the host) = today's argmax_combine per DP group and
    the world ids.ag layout (row r = group r // tp), the first maximum's value bits."""
    g = torch.Generator().manual_seed(7)
    N = 24
    vals = torch.randint(-3, 4, (WORLD, N), generator=g).float()  # ties galore
    vals[:, 0] = -0.0
    vals[TP - 1, 0] = 0.0
    ids = torch.randint(0, V, (WORLD, N), generator=g, dtype=torch.int32)
    gath = torch.stack([vals.view(torch.int32), ids], 1)  # [world, 2, N]
    got_i, got_v = LM.tp_combine_host(gath, TP)
    for q in range(DP):
        blk = slice(q * TP, (q + 1) * TP)
        want_i = head_ops.argmax_combine(vals[blk], ids[blk])
        r = torch.argmax(vals[blk], 0, keepdim=True)
        for t in range(TP):
            assert torch.equal(got_i[q * TP + t], want_i)
            assert torch.equal(_bits(got_v[q * TP + t]), _bits(torch.gather(vals[blk], 0, r)[0]))


# ------------------------------------------------------------------------------------ the decode chain's regions
def _chain(flag: str, cfg):
    ecfg = _ecfg(flag)
    w = pd_geometry.meta_weights(ecfg, cfg)
    SH.configure(2, sink=True)
    try:
        st = prog.build_chain_stages(ecfg, cfg, w, ecfg.mtp_k + 1)
    finally:
        SH.configure(4, sink=False)
    return st, prog.group_regions(st, "block12_fast0", ("chain.out",))


def test_chain_regions_mtp_world_heads(cfg, monkeypatch):
    monkeypatch.setattr(LM, "available", lambda: True)  # head impl nki_wt's kernel variant (as on device)
    st0, r0 = _chain("0", cfg)
    st1, r1 = _chain("mtp", cfg)
    assert len(r0) == len(r1) == 12
    # the target forward and the verify head (R0-R7) are today's: the same signatures (shared compiled templates)
    for k in range(8):
        assert r0[k].sig == r1[k].sig, k
    for k in range(8, 12):
        assert r0[k].sig != r1[k].sig, k

    def heads(regs):
        out = []
        for k, r in enumerate(regs):
            for s in r.stages:
                if ".lm_head" in s.name and "mtp.next_ids" in s.name or s.name.startswith("lm_head"):
                    out.append((k, s.name, s.kind))
        return out

    h1 = heads(r1)
    # 3 MTP passes: rows gather + kernel in seg 0 (the pass's region), the packed gather in the next region
    for p in ("", "p2.", "p3."):
        nm = f"{p}mtp.next_ids"
        ks = {n.split(nm + ".")[-1]: k for k, n, _ in h1 if n.startswith(nm + ".")}
        assert ks["lm_head.rows"] == ks["lm_head"] and ks["lm_head.ag"] == ks["lm_head"] + 1, (p, ks)
        kinds = {n.split(nm + ".")[-1]: kd for _, n, kd in h1 if n.startswith(nm + ".")}
        assert kinds == {"lm_head.rows": "all_gather", "lm_head": "lm_head_world.wt_v2048_hw",
                         "lm_head.ag": "all_gather"}, kinds
    # no MTP head reads the TP slice's (max_v, max_i) pair any more; the verify head keeps its sampled TP form
    assert not any("mtp.next_ids.max_v" in s.writes for s in st1)
    assert any(s.name == "lm_head" and s.writes == ("top_v", "top_i") for s in st1)
    # collectives per region: each MTP head trades 2 TP all-gathers for 2 world all-gathers (rows, packed pairs)

    def colls(regs):
        return [sum(1 for s in r.stages if s.kind in prog.COLLECTIVE_KINDS) for r in regs]

    assert colls(r0)[:8] == colls(r1)[:8]
    # stages: flag 0's head gather is one stage holding two TP all-gathers (values, ids); "mtp" has two one-gather
    # stages per MTP head (rows, packed pairs): +1 stage per head, the same number of all-gather ops
    assert sum(colls(r1)) == sum(colls(r0)) + 3
    assert "dp_rank" in {n for r in r1 for n in r.inputs} and "dp_rank" not in {n for r in r0 for n in r.inputs}


# ------------------------------------------------------------------------------------------------------ loader
def test_load_rank_weights_world_slice(monkeypatch, tmp_path, cfg):
    from merlin.serving.qwen3_8_flash_next.neuron.engine import weights as Wm

    Vs, H = 2048, 64
    full = (torch.randn(Vs, H, generator=torch.Generator().manual_seed(9)) * 0.1).to(torch.bfloat16)
    emb = (torch.randn(Vs, H, generator=torch.Generator().manual_seed(10)) * 0.1).to(torch.bfloat16)

    class Ck:
        expert_rows = None

        def __init__(self, *a, **k):
            pass

        def get(self, name):
            return {"lm_head.weight": full, f"{Wm.TEXT_PREFIX}embed_tokens.weight": emb}.get(name, torch.zeros(1))

    monkeypatch.setattr(Wm.TextConfig, "from_model_dir", classmethod(lambda c, d: cfg))
    monkeypatch.setattr(Wm, "checkpoint_format", lambda d: "fp8")
    monkeypatch.setattr(Wm, "Fp8Checkpoint", Ck)
    monkeypatch.setattr(Wm, "_hc_weights", lambda *a, **k: {})
    monkeypatch.setattr(Wm, "_hc", lambda *a, **k: {})
    monkeypatch.setattr(Wm, "_layer", lambda *a, **k: {})  # the MTP layer (load_mtp): not under test
    monkeypatch.setattr(Wm, "moe_placement", lambda *a, **k: None)
    monkeypatch.setattr(Wm.hc_ops, "check_nki_config", lambda *a, **k: None)  # hc_mix nki_fused: no nki on CPU
    heads = {}
    for flag in ("0", "mtp"):
        ecfg = _ecfg(flag, layers=())
        heads[flag] = [Wm.load_rank_weights(ecfg, r, torch.device("cpu"), log=lambda m: None)["head"]
                       for r in (0, 13, 31)]
    Vt, Vw = Vs // TP, Vs // WORLD
    for (r, h0), h1 in zip(zip((0, 13, 31), heads["0"]), heads["mtp"]):
        assert set(h0) == {"embed", "vocab_start", "lm_head_t"}
        assert set(h1) == set(h0) | {"lm_head_t_world", "vocab_start_world"}
        for k in h0:  # today's tensors, bit for bit
            assert torch.equal(_bits(h0[k]), _bits(h1[k])), (r, k)
        t = r % TP
        assert torch.equal(h0["lm_head_t"], full[t * Vt:(t + 1) * Vt].t())
        assert torch.equal(h1["lm_head_t_world"], full[r * Vw:(r + 1) * Vw].t())
        assert h1["lm_head_t_world"].is_contiguous() and int(h1["vocab_start_world"][0]) == r * Vw
    # the served ledger: the world slice adds H x V / world BF16 bytes per rank
    assert 2560 * (V // WORLD) * 2 == 39_731_200


# -------------------------------------------------------------------------------- (c) nki.simulate (task image)
def _sim():
    pytest.importorskip("nki")
    from merlin.serving.qwen3_8_flash_next.neuron.ops import lm_head_nki as LMK
    from merlin.serving.qwen3_8_flash_next.neuron.tests.test_lm_head_nki import _make_sim_helpers

    _, _, _, SimKernel = _make_sim_helpers()
    return {name: SimKernel(getattr(LMK, name)) for name in LM.ENTRIES if name.startswith("lm_head_argmax")}


@pytest.mark.parametrize("H,rows,span", [
    (512, 64, 8), (512, 96, 8), (512, 128, 8), (512, 192, 2), (512, 512, 2), (512, 768, 2), (2560, 64, 8),
    (2560, 128, 2),
])
def test_sim_world_slices_combine_to_union(monkeypatch, H, rows, span):
    """The kernel over `span` adjacent world slices (7,760 ids each, starting at world slice 6: the TP slice edge at
    7|8 falls inside for span 8 and 2) combined, against the kernel over their union: ids and max values bit for
    bit; planted exact ties at every edge of the span; rows > 128 through the wrapper's chunking."""
    monkeypatch.setattr(LM, "_KERNELS", _sim())
    Vw = V // WORLD
    s0 = 4 if span == 8 else 7  # span 8: world slices 4..11 (the TP slice edge 62,080 = slice 8); span 2: 7..8
    v0, v1 = s0 * Vw, (s0 + span) * Vw
    g = torch.Generator().manual_seed(rows + span + H)
    w = (torch.randn(v1 - v0, H, generator=g) * 0.05).to(torch.bfloat16)
    x = (torch.randn(rows, H, generator=g) * 0.5).to(torch.bfloat16)
    # planted exact ties straddling every world-slice edge inside the span and the union's own LNC program and
    # V-tile edges: row j, direction j (16 columns), ids e - 1 and e at logit 16.0 (the lower must win)
    edges = sorted({v0 + k * Vw for k in range(1, span)} | {v0 + 2048, v0 + (v1 - v0) // 2})
    for j, e in enumerate(edges):
        cols = slice(16 * j, 16 * j + 16)
        x[j] = 0
        x[j, cols] = 1.0
        w[e - 1 - v0] = 0
        w[e - v0] = 0
        w[e - 1 - v0, cols] = 1.0
        w[e - v0, cols] = 1.0
    wt = LM.prepare_weight_t(w)
    parts = [LM.lm_head_argmax_nki(x, wt[:, k * Vw:(k + 1) * Vw].contiguous(),
                                   torch.tensor([v0 + k * Vw], dtype=torch.int32), nprog=2)
             for k in range(span)]
    vals, ids = torch.stack([p[0] for p in parts]), torch.stack([p[1] for p in parts])
    cid = head_ops.argmax_combine(vals, ids)
    cmx = torch.gather(vals, 0, torch.argmax(vals, 0, keepdim=True))[0]
    uv, ui = LM.lm_head_argmax_nki(x, wt, torch.tensor([v0], dtype=torch.int32), nprog=2)
    assert torch.equal(cid, ui), (cid != ui).nonzero()[:4]
    assert torch.equal(_bits(cmx), _bits(uv))
    for j, e in enumerate(edges):
        assert int(ui[j]) == e - 1 and float(uv[j]) == 16.0, (j, e, int(ui[j]), float(uv[j]))
    gv, gi = LM._golden_argmax(x, w, v0)  # and the kernel is the head (CPU fp32 golden on the random rows)
    agree = float((gi[len(edges):] == ui[len(edges):]).float().mean())
    assert agree >= 0.99, agree


# ----------------------------------------------------------------- (d) compile-only at the world shapes (task image)
@pytest.mark.skipif(not NEURONX_CC, reason="neuronx-cc not available on CPU host")
@pytest.mark.parametrize("entry,rows", [("lm_head_argmax_wt_v2048_hw", 128), ("lm_head_argmax_wt_v2048_hw", 64)])
def test_world_slice_kernel_compiles_trn2(entry, rows, tmp_path, monkeypatch):
    """The served argmax kernel at the world slice (V_l 7,760 = 2 x 3,880: tiles 2,048 + 1,832 per LNC program;
    H 2,560) at the world heads' launch rows (128-row chunks; 192 = 128 + 64): trn2 compile-only in a fresh directory,
    every DMA at oob_mode error. Prints the instruction and DMA counts of the module."""
    nki = pytest.importorskip("nki")
    from nki.framework.compiled import StandaloneKernel

    from merlin.serving.qwen3_8_flash_next.neuron.ops import lm_head_nki as LMK
    from merlin.serving.qwen3_8_flash_next.neuron.tests.test_lm_head_nki import _make_sim_helpers

    _, to_np, _, _ = _make_sim_helpers()
    monkeypatch.setenv("NEURON_LOGICAL_NC_CONFIG", "2")
    monkeypatch.setenv("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")
    monkeypatch.chdir(tmp_path)
    Vw, H = V // WORLD, 2560
    x = torch.zeros(rows, H, dtype=torch.bfloat16)
    w = torch.zeros(H, Vw, dtype=torch.bfloat16)
    vs = torch.zeros(1, 1, dtype=torch.int32)
    k = nki.jit(getattr(LMK, entry))._to_subclass(StandaloneKernel, target="trn2", _enable_simulation=False,
                                                   artifacts_dir=str(tmp_path), _executor=lambda *a, **kw: None)
    k[2](to_np(x), to_np(w), to_np(vs))
    mlir = (tmp_path / "module.mlir").read_text()
    assert mlir.count("oob_is_err=false") == 0, entry
    assert mlir.count("oob_is_err=true") > 0, entry
    n_dma = mlir.count("dma")
    n_mm = mlir.count("matmul")
    print(f"[plan 151 compile-only] {entry} rows {rows} x V_l {Vw} x H {H}: module.mlir {len(mlir)} B, "
          f"'dma' x {n_dma}, 'matmul' x {n_mm}, oob_is_err=true x {mlir.count('oob_is_err=true')}")
