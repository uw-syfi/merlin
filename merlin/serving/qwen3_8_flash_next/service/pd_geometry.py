"""The P/D record-geometry gate (plan 57, after job j238): the prefill pools' export geometry and the decode pool's
accepted geometry of a P/D profile, computed on the CPU exactly as the ranks report them at ready
(pd_rank.ArenaIO: pd_wire.geometry of the engine, i.e. geometry_from_pools of its StateManager pools), and compared
as pd_runtime.PDRouter.on_ready does (kv_layers, state, kv_shards; TP; the decode's mtp_k against the deployment's
draft tokens). The pools are built on the meta device (no allocation) from each role's EngineConfig and the model's
text config (the checkpoint's config.json when --model-dir has one, else synth_checkpoint.TEXT_CONFIG, the same
text_config). j238 failed this check at ready, after 20 min of compilation: decode G1's window / pending pools and the
PLE window's longer conv rows are in the decode's reported state, not in the prefill's records.

It also builds every pool's warm-up programs on the CPU (`programs`: the stage lists and region groupings
Engine.warmup builds for the shapes the pool's ranks warm, no compile), each failure a "program" entry of the diff.
j255 failed there at start-up, after 7 min: every decode rank raised KeyError 'fused_decode' building the prefill
program of its MTP self-test (plan 55's esplit lookup on the decode's moe_routed).

    python -m merlin.serving.qwen3_8_flash_next.service.pd_geometry --profile AGENTX_PD16

prints one JSON line {"status": "pass" | "fail" | "skipped", "diff": [...], ...} (exit 1 on fail)."""

from __future__ import annotations

import argparse
import contextlib
import json
import sys
from pathlib import Path


def text_config(model_dir: str | None = None):
    from ..reference.config import TextConfig

    if model_dir and (Path(model_dir) / "config.json").is_file():
        return TextConfig.from_model_dir(model_dir), str(model_dir)
    import tempfile

    from ..neuron.engine.synth_checkpoint import TEXT_CONFIG

    with tempfile.TemporaryDirectory() as d:
        (Path(d) / "config.json").write_text(json.dumps(dict(text_config=TEXT_CONFIG)))
        return TextConfig.from_model_dir(d), "synth_checkpoint.TEXT_CONFIG"


def meta_weights(ecfg, cfg) -> dict:
    """The weights skeleton the state pools and the stage lists read (layer kinds, a QSA layer's k_proj rows on the
    meta device, the PLE layers; the MTP layer when the engine loads it)."""
    import torch

    from ..neuron.ops import qsa as qsa_ops

    def lw_of(attn: bool, ple: bool) -> dict:
        lw = {"kind": "qsa" if attn else "gdn"}
        if attn:  # one KV head's rows per rank stand in: kv_rows is not compared (layers, state, shards are)
            lw["qsa"] = {"k_proj": torch.empty(qsa_ops.HEAD_DIM, 1, device="meta")}
        if ple:
            lw["ple"] = {}
        return lw

    layers = {i: lw_of(cfg.is_attention(i), i in cfg.ple_layer_ids) for i in range(cfg.num_hidden_layers)}
    w = {"layers": layers}
    if getattr(ecfg, "mtp", False) or getattr(ecfg, "load_mtp", False):
        w["mtp"] = lw_of(True, False)
    return w


def role_geometry(ecfg, cfg) -> dict:
    """pd_wire.geometry_from_pools of the StateManager pools this EngineConfig builds (meta device)."""
    import torch

    from ..neuron.engine import pd_wire
    from ..neuron.engine.state import StateManager

    st = StateManager(ecfg, cfg, meta_weights(ecfg, cfg), torch.device("meta"))
    rows = getattr(pd_wire, "ple_window_rows", None)  # plan 56's import geometry (596f258): the PLE window's extra
    if rows is None:  # rows are not in the record (0 without ple_window); older pd_wire: every pool's rows
        return pd_wire.geometry_from_pools(st.pools, ecfg.kv_shards)
    sh = getattr(pd_wire, "ple_shard_factor", None)
    f = sh(ecfg, cfg.hc_count) if sh is not None else 1
    if f > 1:
        return pd_wire.geometry_from_pools(st.pools, ecfg.kv_shards, rows(ecfg), ple_shard=f)
    return pd_wire.geometry_from_pools(st.pools, ecfg.kv_shards, rows(ecfg))


def warm_keys(ecfg, shapes, weights) -> list[tuple]:
    """[(forward key, region granularity, final outputs)] that Engine.warmup builds for `shapes` (its branches: the
    window or chunk prefill and its MTP steps (with EngineConfig.mtp_front_only, plan 81's front-only MTP step too),
    the decode verify, its MTP draft steps and the device chain; the key's granularity as Engine.granularity_of, its
    final outputs as Engine.final_outputs), deduplicated in order."""
    from ..neuron.engine import program as prog
    from ..neuron.ops import qsa_sharded as qsa_sh

    window = ecfg.prefill_window if ecfg.prefill_varlen == "window" else 0
    lay = prog.layout_of(ecfg)
    rsag = lay.split and ecfg.tp_collective == "reduce_scatter_all_gather"
    hidden = "hidden.full" if rsag and not window else f"L{list(weights['layers'])[-1]}.out"
    mtp_hidden = None if window else "Lmtp.full" if rsag else "Lmtp.out"

    def prefill_key(C):  # Engine.prefill_key
        if window and ecfg.kv_shards > 1 and ecfg.impls.get("qsa_prefill_attn") == "union_pd" \
                and qsa_sh.union_pd_split(C):
            return ("prefill", 1, "h2")
        return ("prefill", 1)

    def fo(key):  # Engine.final_outputs
        if key[0] == prog.CHAIN_PHASE:
            return ("chain.out",)
        if key[0].startswith("mtp"):
            return ("mtp.next_ids",) + ((mtp_hidden,) if mtp_hidden else ())
        return ("next_ids", hidden) if "mtp" in weights else ("next_ids",)

    def gran(key, n):  # Engine.granularity_of
        g = ecfg.granularity_for(key[0])
        if g == "block" and key[0] in ("decode", prog.CHAIN_PHASE) and lay.padded(n):
            return "block_front"
        return g

    out = []
    for sh in shapes:
        phase, n, C = sh[:3]
        L = sh[3] if len(sh) > 3 else ecfg.mtp_k + 1
        ks = []
        if phase == "prefill":
            ks.append((prefill_key(C), n))
            if window and ecfg.pd_mtp:  # Engine.mtp_prefill_key: with mtp_split_back, split where the target's is
                ks.append((("mtp_prefill",) + (prefill_key(C)[1:] if ecfg.mtp_split_back else (1,)), n))
                if ecfg.mtp_front_only:  # plan 81: the non-final steps' front-only MTP step
                    ks.append((prog.MTP_FRONT_KEY, n))
            elif not window and ecfg.mtp:
                ks.append((("mtp_prefill", 1), n))
                ks += [(("mtp_decode", 1), ecfg.decode_buckets[0])] * (ecfg.mtp_k > 1)
        else:
            ks.append((("decode", L), n))
            if ecfg.mtp and L > 1:
                ks += [(("mtp_decode", 1), n * L)] + [(("mtp_decode", 1), n)] * (ecfg.mtp_k > 1)
            if getattr(ecfg, "decode_chain", None) is not None and L > 1:
                ks.append(((prog.CHAIN_PHASE, L), n))
        for key, rows in ks:
            item = (key, gran(key, rows), fo(key))
            if item not in out:
                out.append(item)
    return out


@contextlib.contextmanager
def _engine_shards(ecfg):
    """qsa_sharded's process-global shard count as the engine of ecfg configures it (Engine.__init__) while the keys
    are computed: the split-back keys (`qsa_sh.union_pd_split`, ("prefill" / "mtp_prefill", 1, "h2") at 262,144 at
    kv_shards 2) depend on it, and the module's default (4) has none. Restored after."""
    from ..neuron.ops import qsa_sharded as qsa_sh

    saved = (qsa_sh.KV_SHARDS, qsa_sh.TOK_PER_SB, qsa_sh.SINK_BLOCK)
    if ecfg.kv_shards > 1:
        qsa_sh.configure(ecfg.kv_shards, sink=ecfg.kv_sink)
    try:
        yield
    finally:
        qsa_sh.KV_SHARDS, qsa_sh.TOK_PER_SB, qsa_sh.SINK_BLOCK = saved


def role_programs(ecfg, cfg, shapes) -> dict:
    """Every stage list and region grouping the warm-up of `shapes` builds on an engine of EngineConfig ecfg (no
    compile, no device: prog.build_stages / build_mtp_stages / build_chain_stages, prog.group_regions, the esplit
    region check), as Engine.stage_list / Engine.regions build them. j255: every decode rank raised KeyError
    'fused_decode' building its MTP self-test's prefill program, after 7 min of start-up."""
    from ..neuron.engine import program as prog
    from ..neuron.ops import moe_esplit_pd, moe_prefill_v2

    w = meta_weights(ecfg, cfg)
    built, errors = [], []
    with _engine_shards(ecfg):
        for key, g, fos in warm_keys(ecfg, shapes, w):
            try:
                phase, L = key[:2]
                if phase == prog.CHAIN_PHASE:
                    st = prog.build_chain_stages(ecfg, cfg, w, L)
                elif phase.startswith("mtp"):
                    st = prog.build_mtp_stages(ecfg, cfg, w, phase, split_back="h2" in key[2:],
                                               front_only="front" in key[2:])
                else:
                    st = prog.build_stages(ecfg, cfg, w, phase, L, split_back="h2" in key[2:])
                regs = prog.group_regions(st, g, fos)
                if moe_esplit_pd.uses(ecfg):
                    moe_esplit_pd.check_regions(regs)
                if moe_prefill_v2.uses(ecfg):
                    moe_prefill_v2.check_regions(regs)
                built.append(dict(key=list(key), granularity=g, stages=len(st), regions=len(regs)))
            except Exception as e:  # noqa: BLE001 - every program's failure is reported
                errors.append(dict(key=list(key), granularity=g, error=f"{type(e).__name__}: {e}"[:400]))
    return dict(built=built, errors=errors)


def programs(p, cfg, block: int = 32) -> dict:
    """role_programs of every pool of P/D profile p over the shapes its ranks warm (pd_rank.role_shapes, with the
    decode's MTP self-test prefill shape: on by default, FLASHNEXT_PD_MTP_SELFTEST=report)."""
    from ..neuron.engine.config import EngineConfig
    from .pd_rank import role_shapes

    out = {}
    for ps, prof in p.pool_profiles():
        ecfg = EngineConfig(**prof.engine_kwargs())
        shapes = role_shapes(prof, ps.role, block, mtp_selftest=ps.role == "decode" and bool(ecfg.mtp_k))
        out[ps.name] = dict(role=ps.role, shapes=[list(s) for s in shapes], **role_programs(ecfg, cfg, shapes))
    return out


def compare(pe, de, cfg, draft_tokens: int) -> tuple[list, dict, list]:
    """(the entries on which a decode of EngineConfig de would refuse the records of a prefill of EngineConfig pe at
    ready (pd_runtime.PDRouter.on_ready), [] when it takes them; state entries per role; the kv layers)."""
    pg, dg = role_geometry(pe, cfg), role_geometry(de, cfg)
    diff = []
    for f in ("kv_layers", "kv_shards"):
        if pg[f] != dg[f]:
            diff.append(dict(field=f, prefill=pg[f], decode=dg[f]))
    for L in pg["kv_layers"]:
        if L in dg["kv_rows"] and pg["kv_rows"][L] != dg["kv_rows"][L]:
            diff.append(dict(field="kv_rows", name=L, prefill=pg["kv_rows"][L], decode=dg["kv_rows"][L]))
    ps, ds = {s[0]: s[1:] for s in pg["state"]}, {s[0]: s[1:] for s in dg["state"]}
    for name in sorted(set(ps) | set(ds), key=lambda n: (n.split(".")[0], int(n.split(".")[1]), n)):
        if ps.get(name) != ds.get(name):
            diff.append(dict(field="state", name=name, prefill=ps.get(name), decode=ds.get(name)))
    if pe.tp != de.tp:
        diff.append(dict(field="tp", prefill=pe.tp, decode=de.tp))
    if de.mtp_k != draft_tokens:
        diff.append(dict(field="mtp_k", decode=de.mtp_k, deployment=draft_tokens))
    return diff, dict(prefill=len(ps), decode=len(ds)), pg["kv_layers"]


def check(profile_name: str, model_dir: str | None = None) -> dict:
    from ..neuron.engine.config import EngineConfig
    from .profiles import PROFILES

    p = PROFILES[profile_name]
    pools = getattr(p, "pool_profile", None)
    if pools is None:
        return dict(status="skipped", reason=f"{profile_name}: not a P/D profile")
    cfg, src = text_config(model_dir)
    pe = EngineConfig(**pools("prefill").engine_kwargs())
    de = EngineConfig(**pools("decode").engine_kwargs())
    diff, n, kv = compare(pe, de, cfg, getattr(p, "draft_tokens", 0))
    progs = programs(p, cfg)
    for name, r in progs.items():  # a program the warm-up cannot build: refused like a geometry mismatch
        diff += [dict(field="program", name=f"{name} {e['key']} {e['granularity']}", error=e["error"])
                 for e in r["errors"]]
    return dict(status="fail" if diff else "pass", profile=profile_name, model_config=src, diff=diff,
                state_entries=n, kv_layers=kv,
                programs={k: dict(role=v["role"], built=len(v["built"]), errors=len(v["errors"]),
                                  regions=sum(b["regions"] for b in v["built"])) for k, v in progs.items()})


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--profile", default="AGENTX_PD16")
    ap.add_argument("--model-dir", default=None)
    a = ap.parse_args(argv)
    res = check(a.profile, a.model_dir)
    print(json.dumps(res, default=str), flush=True)
    return 1 if res["status"] == "fail" else 0


if __name__ == "__main__":
    sys.exit(main())
