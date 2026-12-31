"""Per-rank weight loading for the engine: reference loaders -> ops' shard_* functions -> device.

Layout (rank r of `world` ranks; TP group g = r // tp, TP rank t = r % tp; EngineConfig docstring):
  embed / lm_head     vocab rows / tp  (rank t of its TP group)                (ops/head.py)
  GDN                 heads / tp (shard_gdn_weights)              out_proj partial -> all-reduce over the TP group
  QSA                 Q heads / tp, KV head per rank, indexer replicated     -> all-reduce over the TP group
  MoE                 experts / ep over the WORLD (moe_tp = world // ep), shared expert intermediate / world
                                                                             -> all-reduce over the world
                      main layer i: physical expert slots [ep_rank*EL, (ep_rank+1)*EL) hold the global experts
                      pl[ep_rank*EL:(ep_rank+1)*EL] of pl = moe_placement(i) (moe_placement.json), router gate rows
                      in the same physical order (gate[pl]); expert_start = ep_rank*EL. MTP layer: contiguous.
  PLE                 n-gram table rows / world (whole checkpoint shards)    -> all-reduce over the world
  HC                  replicated
  MTP                 like one QSA decoder layer (+ fc_embedding / fc_hidden / norms replicated, own HC mixer)
Routed-expert tensors are read with safetensors slices (only this rank's experts), so 32 ranks do not each read
the full 5 GB expert tensor of every layer.

Checkpoint format (`checkpoint_format`, from config.json's quantization_config): the BF16 checkpoint (fused
`mlp.experts.gate_up_proj` / `down_proj` per layer) or the FP8 checkpoint (Qwen3.8-Flash-Next-FP8: one E4M3 tensor
per expert and projection with 128 x 128 `weight_scale_inv` blocks; every other tensor BF16). FP8 routed experts stay
FP8 on the device in Trainium's e4m3 re-encoding (ops/fp8.py) with BF16 block scales, w_gu / w_down plus w_gu_s /
w_down_s in the BF16 layout (ops/moe.py `shard_experts_fp8`), and are dequantized in-graph per layer
(ops/moe.py `expert_weights`), except under an FP8-native routed impl (`moe_routed` "fp8": the active experts' FP8
bytes read directly at decode, the gathered FP8 kernel at prefill, no dequantized copy in either). The FP8
checkpoint's n-gram table is served from host memory (ple_table "host", engine/ple_host.py): the device holds only
the dense PLE weights.
"""

from __future__ import annotations

import json
import time
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

import torch

from merlin.serving.qwen3_8_flash_next.neuron.engine import decode_pd
from merlin.serving.qwen3_8_flash_next.neuron.ops import fp8 as fp8_ops
from merlin.serving.qwen3_8_flash_next.neuron.ops import gdn as gdn_ops
from merlin.serving.qwen3_8_flash_next.neuron.ops import head as head_ops
from merlin.serving.qwen3_8_flash_next.neuron.ops import hyperconnection as hc_ops
from merlin.serving.qwen3_8_flash_next.neuron.ops import lm_head as lm_head_ops
from merlin.serving.qwen3_8_flash_next.neuron.ops import moe as moe_ops
from merlin.serving.qwen3_8_flash_next.neuron.ops import ple as ple_ops
from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa as qsa_ops
from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_decode_back as qsa_db_ops
from merlin.serving.qwen3_8_flash_next.reference.config import TextConfig
from merlin.serving.qwen3_8_flash_next.reference.model import _hc_weights, load_layer_weights
from merlin.serving.qwen3_8_flash_next.reference.weights import TEXT_PREFIX, Checkpoint

BF16 = torch.bfloat16
EXPERT_SUFFIXES = (".mlp.experts.gate_up_proj", ".mlp.experts.down_proj")
PLACEMENT_FILE = Path(__file__).with_name("moe_placement.json")


def placement_path(name: str | Path | None = None) -> Path:
    """Resolve a placement table path (absolute, relative to this module's directory if present, else cwd)."""
    if not name:
        return PLACEMENT_FILE
    p = Path(name)
    return p if p.is_absolute() or not (PLACEMENT_FILE.parent / p).is_file() else PLACEMENT_FILE.parent / p


def placement_for(ecfg, path: str | Path | None = None) -> Path:
    """Placement table for `ecfg`: `path` when given (a bench arm's table), else the engine config's
    `moe_placement` (a profile's table, EngineConfig.moe_placement), else moe_placement.json."""
    return placement_path(path if path is not None else getattr(ecfg, "moe_placement", None))


@lru_cache(maxsize=None)
def _placement_table(path: str | Path = PLACEMENT_FILE) -> dict[int | str, tuple[int, ...]]:
    p = Path(path)
    with open(p) as f:
        tab = json.load(f)
    out: dict[int | str, tuple[int, ...]] = {
        ("mtp" if k == "mtp" else int(k)): tuple(v) for k, v in tab["phys_to_global"].items()
    }
    want = list(range(tab["experts"]))
    assert all(sorted(v) == want for v in out.values()), p
    return out


def moe_placement(layer: int | str, path: str | Path | None = None) -> list[int] | None:
    """Static expert placement of `layer` (0..47, or optional "mtp"): pl[p] = global expert held at physical slot p
    (EP rank r owns slots [r*EL, (r+1)*EL)); None when absent (the MTP layer keeps the contiguous layout)."""
    pl = _placement_table(placement_path(path)).get(layer)
    return None if pl is None else list(pl)


def _runs(rows):
    """Half-open [a, b) ranges of the consecutive runs of `rows`, in order."""
    out = []
    for e in rows:
        if out and out[-1][1] == e:
            out[-1][1] = e + 1
        else:
            out.append([e, e + 1])
    return out


class SlicedCheckpoint(Checkpoint):
    """Checkpoint whose routed-expert tensors return only the global expert rows `expert_rows`, in that order
    (safetensors get_slice, one slice per run of consecutive rows)."""

    expert_rows: list[int] | None = None

    def get(self, name, dtype=None):
        if self.expert_rows is not None and name.endswith(EXPERT_SUFFIXES):
            s = self._handle(self.weight_map[name]).get_slice(name)
            parts = [s[a:b] for a, b in _runs(self.expert_rows)]
            t = parts[0] if len(parts) == 1 else torch.cat(parts)
            return t.to(dtype) if dtype is not None and t.is_floating_point() else t
        return super().get(name, dtype)


def checkpoint_format(model_dir) -> str:
    """"fp8" for a checkpoint whose config.json declares fine-grained FP8 (128 x 128 blocks), else "bf16"."""
    with open(Path(model_dir) / "config.json") as f:
        q = json.load(f).get("quantization_config") or {}
    if q.get("quant_method") != "fp8":
        return "bf16"
    if q.get("weight_block_size") != [fp8_ops.BLOCK, fp8_ops.BLOCK] or q.get("weight_per_tensor"):
        raise ValueError(f"unsupported FP8 quantization_config {q}: expected 128 x 128 block scales")
    return "fp8"


class Fp8Experts(NamedTuple):
    """Stacked FP8 experts in the BF16 checkpoint's fused layout: w uint8 e4m3fn bytes [E_L, O, I] (gate_up: the
    gate rows, then the up rows), s [E_L, O/128, I/128] the checkpoint's weight_scale_inv blocks."""
    w: torch.Tensor
    s: torch.Tensor


class Fp8Checkpoint(SlicedCheckpoint):
    """The FP8 checkpoint: the fused routed-expert names of the BF16 checkpoint return the `Fp8Experts` of
    `expert_rows` (in that order), assembled from the per-expert E4M3 tensors; every other name reads as stored."""

    def _expert(self, prefix: str, e: int, proj: str):
        n = f"{prefix}.mlp.experts.{e}.{proj}"
        h = self._handle(self.weight_map[f"{n}.weight"])
        return h.get_tensor(f"{n}.weight").view(torch.uint8), h.get_tensor(f"{n}.weight_scale_inv")

    def get(self, name, dtype=None):
        if not name.endswith(EXPERT_SUFFIXES):
            return Checkpoint.get(self, name, dtype)
        prefix = name[: name.index(".mlp.experts.")]
        projs = ("gate_proj", "up_proj") if name.endswith("gate_up_proj") else ("down_proj",)
        w = s = None
        for j, e in enumerate(self.expert_rows):
            parts = [self._expert(prefix, e, p) for p in projs]
            pw = torch.cat([x for x, _ in parts]) if len(parts) > 1 else parts[0][0]
            ps = torch.cat([y for _, y in parts]) if len(parts) > 1 else parts[0][1]
            if w is None:
                w = torch.empty((len(self.expert_rows),) + tuple(pw.shape), dtype=torch.uint8)
                s = torch.empty((len(self.expert_rows),) + tuple(ps.shape), dtype=ps.dtype)
            w[j], s[j] = pw, ps
        return Fp8Experts(w, s)


def _ple_dense(ck, prefix: str) -> dict:
    """The PLE block's dense weights (projections, norms, conv): everything but the n-gram table."""
    g = lambda n: ck.get(f"{prefix}.ple.{n}", BF16)  # noqa: E731
    return {"key": g("key_proj.weight"), "value": g("value_proj.weight"), "norm_key": g("norm_key.weight"),
            "norm_query": g("norm_query.weight"), "norm_conv": g("norm_conv.weight"),
            "conv": g("conv1d.weight").squeeze(1)}


def _dev(w: dict, device, float_dtype=BF16) -> dict:
    out = {}
    for k, v in w.items():
        if isinstance(v, torch.Tensor):
            if v.is_floating_point() and float_dtype is not None and v.dtype not in (torch.float32, torch.float8_e4m3fn):
                v = v.to(float_dtype)
            out[k] = v.contiguous().to(device)
        elif v is not None:
            out[k] = v
    return out


def _hc(w: dict, keep_cat, device) -> dict:
    """keep_cat: the hc_mix impl name (or a bool: keep the torch_cat stacked weight)."""
    d = hc_ops.shard_hc_weights(w)
    if keep_cat not in (True, "torch_cat"):
        d["down_inject"] = None  # only hc_mix=torch_cat reads it; saves ~6.6 MB per module
    if keep_cat in hc_ops.NKI_LAYOUTS:  # kernel layouts only (the plain GEMM weights would double the 13 MB per module)
        d = {k: v for k, v in hc_ops.prep_nki(d, head_ops.lnc(), layout=hc_ops.NKI_LAYOUTS[keep_cat]).items()
             if k not in ("down", "up", "inject", "down_inject")}
    return _dev(d, device)


def shard_moe_sliced(m: dict, rank: int, world: int, ep: int, shared_full: bool = False) -> dict:
    """shard_moe_weights for expert tensors that already hold only this rank's experts (SlicedCheckpoint)."""
    moe_tp = world // ep
    ep_rank, tp_rank = rank // moe_tp, rank % moe_tp
    E = 512
    EL = E // ep
    if isinstance(m["gate_up"], Fp8Experts):
        assert m["gate_up"].w.shape[0] == EL, (m["gate_up"].w.shape, EL)
        local = dict(gate=m["gate"].contiguous(),
                     **moe_ops.shard_experts_fp8(m["gate_up"], m["down"], tp_rank, moe_tp))
    else:
        assert m["gate_up"].shape[0] == EL, (m["gate_up"].shape, EL)
        local = moe_ops.shard_moe_weights(m, tp_rank, moe_tp, ep=1, shared="replicate")
    Is = m["sh_gate"].shape[0]
    assert Is % world == 0, (Is, world)
    # shared_full (MoE all-to-all dispatch): every rank applies the whole shared expert to its own tokens
    s = slice(0, Is) if shared_full else slice(rank * (Is // world), (rank + 1) * (Is // world))
    local.update(
        expert_start=ep_rank * EL, n_experts=E, ep=ep, tp=moe_tp, ep_rank=ep_rank, tp_rank=tp_rank,
        sh_gate=m["sh_gate"][s].t().contiguous(), sh_up=m["sh_up"][s].t().contiguous(),
        sh_down=m["sh_down"][:, s].t().contiguous(), sh_gate_w=m["sh_gate_w"].reshape(1, -1).contiguous())
    return local


def _layer(ck, cfg, prefix, attn, with_ple, rank, ecfg, device, keep_cat, pl=None):
    host_ple = ecfg.ple_table == "host"
    lw = load_layer_weights(ck, cfg, prefix, attn, BF16, with_ple and not host_ple)
    if with_ple and host_ple:
        lw["ple"] = _ple_dense(ck, prefix)
    if pl is not None:  # router gate rows in physical order (gate[p] = gate[pl[p]]): the router emits physical ids
        lw["moe"]["gate"] = lw["moe"]["gate"][torch.tensor(pl)]
    tp, t = ecfg.tp, rank % ecfg.tp
    d = {"kind": "qsa" if attn else "gdn"}
    d["attn_hc"] = _hc(lw["attn_hc"], keep_cat, device)
    d["mlp_hc"] = _hc(lw["mlp_hc"], keep_cat, device)
    if attn:
        qw = qsa_ops.shard_qsa_weights(lw["qsa"], t, tp)
        if ecfg.impls.get("qsa_proj", "split") == "packed":  # q / k / v / the indexer in one GEMM (the 200M pools)
            qw = qsa_ops.prepare_qsa_weights(qw)
            if ecfg.impls.get("qsa_decode_write", "torch") == "fused":
                # HBM-neutral pre-transpose for decode `torch.matmul(x, qkv_idx_proj_t)` (-9.3 us/L vs F.linear, 0 B)
                qw["qkv_idx_proj_t"] = qw.pop("qkv_idx_proj").t().contiguous()
        if qsa_db_ops.mode(ecfg.impls.get("qsa_decode_back", "off")).endswith("_wt") and "o_proj" in qw:
            # HBM-neutral pre-transpose for decode `qsa_decode_back` `*_wt` (`torch.matmul(y, o_proj_t)`, 0 extra B)
            qw["o_proj_t"] = qw.pop("o_proj").t().contiguous()
        d["qsa"] = _dev(qw, device)
    else:
        g = gdn_ops.shard_gdn_weights(lw["gdn"], t, tp)
        gi = ("torch", "nki", ecfg.impls.get("gdn_decode", "torch"), ecfg.impls.get("gdn_prefill", "nki"))
        d["gdn"] = gdn_ops.prepare_gdn_weights(g, device, impls=gi)
        if decode_pd.uses_g1(ecfg):  # plan 46's G1 decode core: its own in / out projection layouts (the prefill keeps
            # qkvzba / out: +1.04 GB per rank at TP4)
            d["gdn"].update(decode_pd.g1_device_weights(g, gdn_ops.gdn_dims(cfg, tp), device))
            if getattr(ecfg, "g1_drop_classic", False):  # -1.04 GB per rank; the prefill rebuilds them in-graph
                decode_pd.g1_drop_classic(d["gdn"])
    sm = shard_moe_sliced(lw.pop("moe"), rank, ecfg.world, ecfg.ep,
                          shared_full=ecfg.moe_dispatch == "all_to_all" or getattr(
                              moe_ops.IMPLS["shared_expert"][ecfg.impls["moe_shared"]], "own_rows", False))
    mr = ecfg.impls.get("moe_routed")
    if decode_pd.uses_fused(ecfg) or mr in ("fp8_esplit_pd", "fp8_esplit_pd8", "fp8_prefill_v24"):
        # PD_DECODE_8C's fused decode MoE and the PD prefill arms fp8_esplit_pd / fp8_prefill_v24: the experts
        # re-encoded x8pc once (the same operands f_*), block-scaled bytes dropped
        if "w_gu_s" not in sm:
            raise ValueError(f"moe_routed {mr!r} needs the FP8 checkpoint (block-scaled experts)")
        d["moe"] = decode_pd.fused_device_weights(sm, device, keep_host=True, v2g=decode_pd.uses_v2g(ecfg),
                                                  v2_layout=decode_pd.uses_v2_layout(ecfg))
    else:
        d["moe"] = moe_ops.to_device(sm, device)
    ple_shard = getattr(ecfg, "ple_tp_shard", False)
    if host_ple and "ple" in lw:  # the n-gram rows arrive per step as the input ple_emb (engine/ple_host.py)
        d["ple"] = _dev(ple_ops.shard_ple_dense(lw["ple"], t, tp, cfg.hc_count, enabled=ple_shard), device)
    elif "ple" in lw:
        p = ple_ops.shard_ple_weights(lw["ple"], rank, ecfg.world, load_table=True)
        p.pop("rows")
        d["ple"] = _dev(ple_ops.shard_ple_dense(p, t, tp, cfg.hc_count, enabled=ple_shard), device)
    return d


def load_rank_weights(ecfg, rank: int, device, log=print, placement_file: str | Path | None = None) -> dict:
    """Returns {"cfg", "format" ("bf16" | "fp8"), "head", "final_hc", "layers": {i: {...}}, ["mtp"]} with device
    tensors."""
    cfg = TextConfig.from_model_dir(ecfg.model_dir)
    fmt = checkpoint_format(ecfg.model_dir)
    if (fmt == "fp8") != (ecfg.ple_table == "host"):
        raise ValueError(f"ple_table={ecfg.ple_table!r} with the {fmt} checkpoint at {ecfg.model_dir}: the FP8 "
                         "checkpoint's E4M3 n-gram table is served from host memory (ple_table 'host'); the BF16 "
                         "table is sharded over the device ranks (ple_table 'device')")
    ck = Fp8Checkpoint(ecfg.model_dir) if fmt == "fp8" else SlicedCheckpoint(ecfg.model_dir)
    EL = 512 // ecfg.ep
    e0 = (rank // (ecfg.world // ecfg.ep)) * EL
    ck.expert_rows = list(range(e0, e0 + EL))
    keep_cat = ecfg.impls.get("hc_mix")  # hc weight layout follows the hc_mix impl (_hc)
    if keep_cat in hc_ops.NKI_LAYOUTS:  # fail at load, not at the first trace, on a config the kernels lack
        hc_ops.check_nki_config(cfg.rms_norm_eps, cfg.hc_count)
    P = TEXT_PREFIX
    t0 = time.time()
    tp, t = ecfg.tp, rank % ecfg.tp
    hw = {"embed": ck.get(f"{P}embed_tokens.weight"), "lm_head": ck.get("lm_head.weight")}
    head = head_ops.shard_head_weights(hw, t, tp)
    if getattr(ecfg, "lm_head_world", "0") != "0" and hw["lm_head"] is not None:
        # plan 151: this rank's world vocab slice (V / world rows, pre-transposed; 39.7 MB at world 32), next to the
        # TP slice (the verify head's)
        head.update(head_ops.shard_head_world(hw["lm_head"], rank, ecfg.world))
    del hw
    if ecfg.impls.get("lm_head_argmax") == "nki_wt" and "lm_head" in head:  # the NKI lm_head + top-k read lm_head_t
        head["lm_head_t"] = lm_head_ops.prepare_weight_t(head.pop("lm_head"))
    out = {"cfg": cfg, "format": fmt, "head": _dev(head, device), "layers": {}}
    out["final_hc"] = _hc(_hc_weights(ck, f"{P}hyper_connection_mixer", BF16, False), keep_cat, device)
    pl_path = placement_for(ecfg, placement_file)
    if pl_path != PLACEMENT_FILE:
        log(f"[rank {rank}] moe placement: {pl_path}")
    for i in ecfg.layers:
        pl = moe_placement(i, pl_path)
        ck.expert_rows = pl[e0:e0 + EL]  # physical slots [e0, e0 + EL) of layer i; expert_start stays e0
        d = _layer(ck, cfg, f"{P}layers.{i}", cfg.is_attention(i), i in cfg.ple_layer_ids, rank, ecfg, device,
                   keep_cat, pl)
        out["layers"][i] = d
        if i % 8 == 0 or i == ecfg.layers[-1]:
            log(f"[rank {rank}] layer {i} ({d['kind']}{', ple' if 'ple' in d else ''}) on device "
                f"({time.time() - t0:.0f}s)")
    if ecfg.mtp or ecfg.load_mtp:
        mtp_pl = moe_placement("mtp", pl_path)
        ck.expert_rows = mtp_pl[e0:e0 + EL] if mtp_pl is not None else list(range(e0, e0 + EL))
        d = _layer(ck, cfg, "mtp.layers.0", True, False, rank, ecfg, device, keep_cat, mtp_pl)
        d["final_hc"] = _hc(_hc_weights(ck, "mtp.hyper_connection_mixer", BF16, False), keep_cat, device)
        d["pre"] = _dev({"fc_embedding": ck.get("mtp.fc_embedding.weight"),
                         "fc_hidden": ck.get("mtp.fc_hidden.weight"),
                         "norm_embedding": ck.get("mtp.pre_fc_norm_embedding.weight"),
                         "norm_hidden": ck.get("mtp.pre_fc_norm_hidden.weight")}, device)
        out["mtp"] = d
        log(f"[rank {rank}] mtp layer on device ({time.time() - t0:.0f}s)")
    return out
