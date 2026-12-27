"""Weights for the engine's rank processes: real checkpoint shards or synthetic, selected by one spec string.

    $ERGO_WEIGHTS / bringup --weights:
      synth:<layers>:<seed>                 synthetic full-dims weights (synth.Synth), the first <layers> layers
      shards:<shard_dir>[:<layers>]         pre-sharded real checkpoint (tools/preshard.py, ergo/weights/shard.py);
                                            <layers> = "4" (layers 0-3) or "0-3" / "0,1,2,3" (a prefix of the model:
                                            the v0 engine numbers layers 0..L-1)

The rank-local format is the weights agent's (`ergo/weights/shard.py` docstring: `L{i}.attn.wqkv` [8192, (tq+2)*128]
input-major with ROPE_PERM applied to Q/K heads, `L{i}.moe.up` [E_L, 8192, 4096] FP8, ..., `head.lm` [8192, V/n]).
That is what the NKI kernels consume (attention: `attn_ref.RankWeights`; MoE: `moe_layout.kernel_args` via the
`prepare_moe_kernel` hook below), so v1 ops read the dict of `load_shards` directly.

The v0 torch-region ops (`neuron_ops.NeuronOps`) take a `Synth`-like object (rows / full / norms / expert /
final_norm in checkpoint orientation). `ShardWeights` presents a rank's loaded shards through that interface
(un-permuting / transposing on the CPU, exact), so real weights run on the v0 engine without touching its code, and
`synth_rank_tensors` produces the shard format from synthetic weights (v1 ops can develop on synthetic weights with the
real format; the CPU test checks the round trip). The embedding stays in host DRAM (`HostEmbedding`, F32); v0 copies
its vocab shard to the device.
"""

from __future__ import annotations

import hashlib
import os
import time

import torch

FP8_DIR_DEFAULT = "/scratch/models/ergo/fp8-row-kn"


# ------------------------------------------------------------------------------------------------ spec parsing
def parse_layers(s: str | None, n_model: int = 64) -> list[int]:
    if not s:
        return list(range(n_model))
    if "," in s:
        return sorted(int(x) for x in s.split(","))
    if "-" in s:
        a, b = s.split("-")
        return list(range(int(a), int(b) + 1))
    return list(range(int(s)))


def parse_spec(spec: str) -> dict:
    """-> {"kind": "synth", "layers": [...], "seed": int} | {"kind": "shards", "dir": str, "layers": [...]}"""
    kind, _, rest = spec.partition(":")
    if kind == "synth":
        parts = (rest.split(":") + ["4", "0"])[:2] if rest else ["4", "0"]
        return dict(kind="synth", layers=parse_layers(parts[0]), seed=int(parts[1]))
    if kind == "shards":
        d, _, lay = rest.partition(":")
        return dict(kind="shards", dir=d, layers=parse_layers(lay or None))
    raise ValueError(f"unknown weights spec {spec!r} (synth:<layers>:<seed> | shards:<dir>[:<layers>])")


def layer_of(name: str) -> int | None:
    return int(name[1:name.index(".")]) if name.startswith("L") else None


def names_pred(layers) -> callable:
    """load_rank(names=...) predicate: the given layers plus the head (head.norm, head.lm)."""
    keep = set(layers)
    return lambda n: (layer_of(n) in keep) if n.startswith("L") else True


def shard_layout(shard_dir: str):
    import json

    from .layout import LayoutConfig

    return LayoutConfig.from_dict(json.load(open(os.path.join(shard_dir, "shards.json")))["layout"])


def fp8_dir_of(shard_dir: str) -> str:
    import json

    m = json.load(open(os.path.join(shard_dir, "shards.json")))
    return os.path.normpath(os.path.join(shard_dir, m.get("fp8_dir", FP8_DIR_DEFAULT)))


def e4m1_dir_of(shard_dir: str) -> str | None:
    """Pre-packed E4M1 expert dir of a shard dir (`tools/pack_e4m1.py`: `shards.json["e4m1"]`), else None."""
    import json

    p = os.path.join(shard_dir, "shards.json")
    if not os.path.exists(p):
        return None
    e = json.load(open(p)).get("e4m1")
    return os.path.join(shard_dir, e["dir"]) if e else None


def _no_expert_bytes(pred):
    """`load_rank(names=...)` predicate filtering out canonical FP8 expert bytes (pre-packed E4M1 replaces them)."""
    return lambda n: pred(n) and not (n.startswith("L") and (n.endswith(".moe.up") or n.endswith(".moe.down")))


# ------------------------------------------------------------------------------------------------ prepare hooks
def prepare_moe_kernel(layer: int, grp: dict, keep_canonical: bool = False) -> dict:
    """load_rank(prepare=...) hook: the MoE kernels' layouts on the CPU, per layer, delegated to the MoE owner's
    `moe_device.ep_layer_weights` (so it follows their format changes, e.g. the long-run EP layouts):
    L{i}.moe.{up, up_scale, down, down_scale, expert_norm, router, router_bias} -> L{i}.moek.{up, up_s2t, down, ds,
    nw, gate_b, bias_r} (+ L{i}.moe.router / router_bias kept for the torch router). Bytes are the same as the
    canonical arrays (up_s2t = up_scale size), so the HBM footprint does not change. Attention needs no hook: the shard
    is already `attn_ref.RankWeights` layout (input-major, ROPE_PERM). Expert-TP shards (moe_tp > 1) are passed as
    loaded (their kernel path takes the 2-D views of `moe_layout.kernel_args`)."""
    p = f"L{layer}.moe."
    if p + "up" not in grp or p + "router" not in grp:
        return grp
    from merlin.serving.ergo.neuron.ops import moe_device

    E_L = grp[p + "up"].shape[0]
    k = moe_device.ep_layer_weights(grp[p + "up"], grp[p + "up_scale"], grp[p + "down"], grp[p + "down_scale"],
                                    grp[p + "expert_norm"], grp[p + "router"], grp[p + "router_bias"], list(range(E_L)))
    out = dict(grp) if keep_canonical else {n: v for n, v in grp.items() if not n.startswith(p)}
    q = f"L{layer}.moek."
    for n in ("up", "up_s2t", "down", "ds", "nw", "gate_b", "bias_r"):
        out[q + n] = k[n].contiguous()
    out[p + "router"], out[p + "router_bias"] = grp[p + "router"], grp[p + "router_bias"]
    return out


def chain(*hooks):
    def f(layer, grp):
        for h in hooks:
            grp = h(layer, grp)
        return grp
    return f


# ------------------------------------------------------------------------------------------------ loading
def load_shards(shard_dir: str, rank: int, layers=None, device=None, prepare=None, readers: int = 4, log=None,
                skip_experts: bool = False):
    """{rank-local name: tensor} of `layers` (default all) + the head, through `ergo.weights.shard.load_rank`
    (mmap page cache -> pooled buffers -> device). Returns (tensors, LoadStats). `skip_experts`: skip canonical
    FP8 expert bytes when pre-packed E4M1 copies replace them."""
    from merlin.serving.ergo.weights.shard import LoadStats, load_rank

    st = LoadStats()
    names = None if layers is None else names_pred(layers)
    if skip_experts:
        names = _no_expert_bytes(names or (lambda n: True))
    w = load_rank(shard_dir, rank, device=device, names=names, prepare=prepare, readers=readers, stats=st)
    if log:
        d = st.to_dict()
        log(f"load_shards rank {rank}: {len(w)} tensors {d['bytes'] / 1e9:.2f} GB in {d['wall_s']:.1f} s "
            f"(read {d['gbps_read']:.1f} GB/s per thread-sum, h2d {d['gbps_h2d']:.2f} GB/s)")
    return w, st


def _inv_perm():
    from merlin.serving.ergo.neuron.ops.attn_ref import ROPE_PERM

    inv = torch.empty_like(ROPE_PERM)
    inv[ROPE_PERM] = torch.arange(len(ROPE_PERM))
    return ROPE_PERM, inv


class ShardWeights:
    """A rank's real shards behind the `Synth` interface `neuron_ops.NeuronOps` (v0) reads: rows(name, r0, r1),
    full(name), norms(i), expert(i, e), final_norm(). Only the row ranges this rank owns are served (asserted).
    Tensors are kept on the CPU (truncated models; the v0 ops copy them to the device and `release()` drops them)."""

    e4m1: str | None = None

    def __init__(self, cfg, layout, rank: int, shard_dir: str, layers=None, fp8_dir: str | None = None, log=None,
                 readers: int = 8, subset: bool = False, emb=None, e4m1: str | None = None):
        from merlin.serving.ergo.weights.shard import HostEmbedding

        self.cfg, self.layout, self.rank = cfg, layout, rank
        sl = shard_layout(shard_dir)
        for k in ("attn_tp", "moe_ep", "moe_tp", "dense_tp", "lm_tp", "cores", "replicas"):
            if getattr(sl, k) != getattr(layout, k):
                raise ValueError(f"shard dir {shard_dir} is for layout {sl.name} ({k}={getattr(sl, k)}), engine "
                                 f"layout {layout.name} has {k}={getattr(layout, k)}")
        self.layers = list(range(cfg.num_hidden_layers)) if layers is None else list(layers)
        if not subset:
            assert self.layers == list(range(len(self.layers))), "v0 ops number layers 0..L-1: load a prefix"
        self.e4m1 = e4m1
        self.w, self.stats = load_shards(shard_dir, rank, self.layers, device=None, readers=readers, log=log,
                                         skip_experts=bool(e4m1))
        self.emb_table = emb if emb is not None else HostEmbedding(fp8_dir or fp8_dir_of(shard_dir)).table
        c = cfg
        self.D, self.Hq, self.Hkv, self.H = c.head_dim, c.num_attention_heads, c.num_key_value_heads, c.hidden_size
        _, _, self.a = layout.attn_coords(rank)
        self.tq = self.Hq // layout.attn_tp
        self.kvh = max(self.Hkv // layout.attn_tp, 1)
        assert self.kvh == 1, "shards hold one KV head per rank (attn_tp >= 8)"
        self.perm, self.inv = _inv_perm()
        ep, _ = layout.moe_coords(rank)
        self.e_per = c.num_experts // layout.moe_ep
        self.e0 = ep * self.e_per
        self.di, self.li = rank % layout.dense_tp, rank % layout.lm_tp
        self.served: dict[str, str] = {}  # what was handed out -> sha256 (for the device bit-exact check)

    # ---------------------------------------------------------------------------------------------- helpers
    def _rec(self, key: str, t: torch.Tensor) -> torch.Tensor:
        self.served[key] = tensor_digest(t)
        return t

    def _unperm_heads(self, rows: torch.Tensor, nheads: int) -> torch.Tensor:
        """rows [nheads*D, H] in the ROPE_PERM basis -> checkpoint basis."""
        D = self.D
        return rows.view(nheads, D, -1)[:, self.inv].reshape(nheads * D, -1)

    def _expect(self, name, r0, r1, lo, hi):
        if (r0, r1) != (lo, hi):
            raise ValueError(f"rank {self.rank} owns rows [{lo}, {hi}) of {name}, asked [{r0}, {r1})")

    # ---------------------------------------------------------------------------------------------- Synth API
    def rows(self, name: str, r0: int, r1: int, dtype=torch.bfloat16) -> torch.Tensor:
        D, Hq, Hkv, tq, a = self.D, self.Hq, self.Hkv, self.tq, self.a
        if name == "tok_embeddings":
            vs = self.cfg.vocab_size // self.layout.lm_tp
            self._expect(name, r0, r1, self.li * vs, (self.li + 1) * vs)
            return self._rec(f"{name}[{r0}:{r1}]", torch.from_numpy(self.emb_table[r0:r1].copy()))  # F32 (exact)
        if name == "output":
            vs = self.cfg.vocab_size // self.layout.lm_tp
            self._expect(name, r0, r1, self.li * vs, (self.li + 1) * vs)
            return self._rec(name, self.w["head.lm"].t().contiguous())
        _, i, rest = name.split(".", 2)
        i = int(i)
        L = f"L{i}."
        if rest == "wqkv":
            W = self.w[L + "attn.wqkv"].t()  # [(tq + 2) D, H]
            if r0 < Hq * D:
                self._expect(name, r0, r1, a * tq * D, (a + 1) * tq * D)
                return self._rec(f"{name}.q", self._unperm_heads(W[:tq * D], tq).contiguous())
            g = a * Hkv // self.layout.attn_tp  # the rank's KV head (attn_ref.shard_weights: tp >= 8)
            if r0 < (Hq + Hkv) * D:
                self._expect(name, r0, r1, Hq * D + g * D, Hq * D + (g + 1) * D)
                return self._rec(f"{name}.k", self._unperm_heads(W[tq * D:(tq + 1) * D], 1).contiguous())
            self._expect(name, r0, r1, (Hq + Hkv) * D + g * D, (Hq + Hkv) * D + (g + 1) * D)
            return self._rec(f"{name}.v", W[(tq + 1) * D:].contiguous())
        if rest == "wo_T":
            self._expect(name, r0, r1, a * tq * D, (a + 1) * tq * D)
            return self._rec(name, self.w[L + "attn.wo"])
        n = self.layout.dense_tp
        if rest in ("shared_up_T", "shared_down"):
            Fs = self.cfg.shared_intermediate_size // n
            self._expect(name, r0, r1, self.di * Fs, (self.di + 1) * Fs)
            t = self.w[L + "shared.up"].t().contiguous() if rest == "shared_up_T" else self.w[L + "shared.down"]
            return self._rec(name, t)
        if rest in ("up", "down_T"):
            F = self.cfg.first_dense_intermediate_size // n
            self._expect(name, r0, r1, self.di * F, (self.di + 1) * F)
            t = self.w["L0.dense.up"].t().contiguous() if rest == "up" else self.w["L0.dense.down"]
            return self._rec(name, t)
        raise KeyError(name)

    def full(self, name: str, dtype=torch.bfloat16) -> torch.Tensor:
        _, i, rest = name.split(".", 2)
        if rest == "gate":
            return self._rec(name, self.w[f"L{int(i)}.moe.router"])
        raise KeyError(f"full({name}) is not a replicated tensor in the shards")

    def norms(self, i: int) -> dict:
        L, w = f"L{i}.", self.w
        d = {"attention_norm": w[L + "norm.attn"], "post_attention_norm": w[L + "norm.post_attn"],
             "ffn_norm": w[L + "norm.ffn"], "post_ffn_norm": w[L + "norm.post_ffn"],
             "q_norm": w[L + "attn.q_norm"][self.inv].contiguous(), "k_norm": w[L + "attn.k_norm"][self.inv].contiguous(),
             "post_attention_residual": w[L + "gate.attn"], "post_ffn_residual": w[L + "gate.ffn"]}
        if self.cfg.is_moe(i):
            d["router_bias"] = w[L + "moe.router_bias"]
            d["shared_norm"] = w[L + "shared.norm"]
            # v0 indexes the [E, H] table by global expert id: the rank's rows at e0, zeros elsewhere (unused)
            en = torch.zeros(self.cfg.num_experts, self.H, dtype=torch.float32)
            en[self.e0:self.e0 + self.e_per] = w[L + "moe.expert_norm"]
            d["expert_norm"] = en
        for k, v in d.items():
            self._rec(f"layers.{i}.{k}", v)
        return d

    def final_norm(self) -> torch.Tensor:
        return self._rec("norm", self.w["head.norm"])

    def expert_scales(self, layer: int, e: int) -> tuple:
        """(up_scale, down_scale) of expert e (pre-packed E4M1 path: no canonical FP8 expert bytes loaded)."""
        j = e - self.e0
        if not 0 <= j < self.e_per:
            raise ValueError(f"rank {self.rank} holds experts [{self.e0}, {self.e0 + self.e_per}), asked {e}")
        L = f"L{layer}.moe."
        return self.w[L + "up_scale"][j], self.w[L + "down_scale"][j]

    def expert_e4m1(self, layer: int):
        """Pre-packed E4M1 experts of `layer`: `e4m1_layer`, or None without a packed dir."""
        return e4m1_layer(self.e4m1, self.rank, layer) if self.e4m1 else None

    def expert(self, layer: int, e: int) -> tuple:
        if self.e4m1:
            raise RuntimeError(f"rank {self.rank}: pre-packed E4M1 shards hold no FP8 expert bytes (use expert_e4m1)")
        j = e - self.e0
        if not 0 <= j < self.e_per:
            raise ValueError(f"rank {self.rank} holds experts [{self.e0}, {self.e0 + self.e_per}), asked {e}")
        L = f"L{layer}.moe."
        return tuple(self.w[L + k][j] for k in ("up", "up_scale", "down", "down_scale"))

    def release(self) -> None:
        """Drop the CPU copies (after the ops moved what they need to the device)."""
        self.w = {}


class ChunkedShardWeights:
    """The Synth interface over a rank's real shards, loaded `chunk` layers at a time (the v0 ops build layer by layer
    and copy to the device): host memory per rank stays ~chunk layers instead of the whole model (64 ranks x 18 GB of
    CPU copies would not fit next to the page cache). Head / embedding names come from a head-only load."""

    def __init__(self, cfg, layout, rank: int, shard_dir: str, chunk: int = 4, log=None, readers: int = 8,
                 e4m1: str | None = None):
        self.cfg, self.layout, self.rank, self.dir, self.chunk, self.log, self.readers = (cfg, layout, rank, shard_dir,
                                                                                         chunk, log, readers)
        self.e4m1 = e4m1
        self.head = ShardWeights(cfg, layout, rank, shard_dir, [], log=log, readers=readers, subset=True)
        self.cur, self.cur_layers = None, ()
        self.served = self.head.served
        self.stats = self.head.stats

    def _for_layer(self, i: int) -> ShardWeights:
        if i not in self.cur_layers:
            if self.cur is not None:
                self.served.update(self.cur.served)
                self.cur.release()
            c0 = (i // self.chunk) * self.chunk
            lay = list(range(c0, min(c0 + self.chunk, self.cfg.num_hidden_layers)))
            self.cur = ShardWeights(self.cfg, self.layout, self.rank, self.dir, lay, log=self.log,
                                    readers=self.readers, subset=True, emb=self.head.emb_table, e4m1=self.e4m1)
            self.cur_layers = tuple(lay)
        return self.cur

    def rows(self, name, r0, r1, dtype=torch.bfloat16):
        if name in ("tok_embeddings", "output"):
            return self.head.rows(name, r0, r1, dtype)
        return self._for_layer(int(name.split(".")[1])).rows(name, r0, r1, dtype)

    def full(self, name, dtype=torch.bfloat16):
        return self._for_layer(int(name.split(".")[1])).full(name, dtype)

    def norms(self, i):
        return self._for_layer(i).norms(i)

    def expert(self, layer, e):
        return self._for_layer(layer).expert(layer, e)

    def expert_scales(self, layer, e):
        return self._for_layer(layer).expert_scales(layer, e)

    def expert_e4m1(self, layer):
        return e4m1_layer(self.e4m1, self.rank, layer) if self.e4m1 else None

    def final_norm(self):
        return self.head.final_norm()

    def release(self):
        if self.cur is not None:
            self.served.update(self.cur.served)
            self.cur.release()
        self.head.release()


def e4m1_layer(e4m1_dir: str, rank: int, layer: int):
    """(up_p, down_p, n_rounded, h_scale or None) of one layer from `<e4m1_dir>/rank{rank:02d}.safetensors`
    (`tools/pack_e4m1.py`, `tools/exact_experts.py`)."""
    import json
    from safetensors import safe_open

    with safe_open(os.path.join(e4m1_dir, f"rank{rank:02d}.safetensors"), "pt") as f:
        n = json.loads(f.metadata()["rounded"]).get(str(layer), 0)
        hs = f"L{layer}.moek.h_scale"
        return (f.get_tensor(f"L{layer}.moek.up"), f.get_tensor(f"L{layer}.moek.down"), int(n),
                f.get_tensor(hs) if hs in f.keys() else None)


def tensor_digest(t: torch.Tensor) -> str:
    t = t.detach().cpu().contiguous()
    return hashlib.sha256(t.view(torch.uint8).numpy().tobytes() if t.numel() else b"").hexdigest()[:16]


def verify_ops_weights(ops, sw: ShardWeights, layers=None, experts: int = 2) -> dict:
    """Bit-exact check of the weights NeuronOps holds on the device against the CPU tensors `sw` served (recomputed
    from `sw` with NeuronOps' own expressions). Samples: per layer wqkv, wo_T, norms, shared/dense, router, `experts`
    local experts' up/down/scales; plus the lm shard, final norm, embedding shard. Returns {"ok", "checked", "bad"}."""
    from . import neuron_ops as NO
    c = ops.cfg
    bad, checked = [], 0

    def cmp(key, dev_t, cpu_t):
        nonlocal checked
        checked += 1
        d = dev_t.detach().cpu().contiguous()
        cpu_t = cpu_t.contiguous()
        if d.dtype != cpu_t.dtype or tuple(d.shape) != tuple(cpu_t.shape) or not torch.equal(
                d.view(torch.uint8), cpu_t.view(torch.uint8)):  # bitwise (fp8 has no ==; -0 / NaN exact)
            bad.append(dict(key=key, dev=[str(d.dtype), list(d.shape)], cpu=[str(cpu_t.dtype), list(cpu_t.shape)]))

    D, Hq, tq, a = sw.D, sw.Hq, sw.tq, sw.a
    for i in (layers if layers is not None else range(c.num_hidden_layers)):
        p, Ld = f"layers.{i}.", ops.L[i]
        q = sw.rows(p + "wqkv", a * tq * D, (a + 1) * tq * D)
        g = a * sw.Hkv // sw.layout.attn_tp  # the rank's KV head (tp >= 8; replicated over tp / 8 ranks)
        k = sw.rows(p + "wqkv", Hq * D + g * D, Hq * D + (g + 1) * D)
        v = sw.rows(p + "wqkv", (Hq + sw.Hkv) * D + g * D, (Hq + sw.Hkv) * D + (g + 1) * D)
        cmp(p + "wqkv", Ld["wqkv"], torch.cat([q, k, v]))
        cmp(p + "wo_T", Ld["wo_T"], sw.rows(p + "wo_T", a * tq * D, (a + 1) * tq * D))
        for kk, vv in sw.norms(i).items():
            if kk == "expert_norm":  # the ops keep the rank's rows only (Ld["enorm"])
                cmp(p + "enorm", Ld["enorm"], vv[sw.e0:sw.e0 + sw.e_per].contiguous())
                continue
            if kk in NO.GATE_KEYS and Ld["n"][kk].dim() == 2:  # ERGO_GATE_PRE: held as the precomputed (a, b)
                vv = NO.gate_coefs(vv)
            cmp(p + kk, Ld["n"][kk], vv)
        if c.is_moe(i):
            Fs = c.shared_intermediate_size // ops.layout.dense_tp
            from .moe_kl import gate_full  # ONE_COPY: no device copy — compare the one rebuilt from gate_b
            cmp(p + "gate", gate_full(Ld["gate"], (getattr(ops, "_nki_L", None) or {}).get(i, {})), sw.full(p + "gate"))
            cmp(p + "sh_up_T", Ld["sh_up_T"], sw.rows(p + "shared_up_T", sw.di * Fs, (sw.di + 1) * Fs))
            cmp(p + "sh_down", Ld["sh_down"], sw.rows(p + "shared_down", sw.di * Fs, (sw.di + 1) * Fs))
            js = sorted({0, sw.e_per - 1, sw.e_per // 2})[:max(1, experts)]
            for j in js:
                ex = sw.expert(i, sw.e0 + j)
                for name, t in zip(("ups", "ups_s", "downs", "downs_s"), ex):
                    cmp(f"{p}{name}[{j}]", Ld[name][j], t)
        else:
            F = c.first_dense_intermediate_size // ops.layout.dense_tp
            cmp(p + "up", Ld["up"], sw.rows(p + "up", sw.di * F, (sw.di + 1) * F))
            cmp(p + "down_T", Ld["down_T"], sw.rows(p + "down_T", sw.di * F, (sw.di + 1) * F))
    vs = c.vocab_size // ops.layout.lm_tp
    cmp("output", ops.out, sw.rows("output", sw.li * vs, (sw.li + 1) * vs))
    cmp("norm", ops.final_norm, sw.final_norm())
    cmp("tok_embeddings", ops.emb, sw.rows("tok_embeddings", sw.li * vs, (sw.li + 1) * vs))
    return dict(ok=not bad, checked=checked, bad=bad[:20])


# ------------------------------------------------------------------------------------------------ synthetic, shard format
def synth_rank_tensors(synth, layout, rank: int, layers=None) -> dict:
    """The shard-format rank-local dict (ergo/weights/shard.py names and layouts) from synthetic weights: what
    `load_shards` returns for real weights (minus the host embedding). For v1 op development and the CPU test."""
    from merlin.serving.ergo.neuron.ops.attn_ref import ROPE_PERM

    c = synth.cfg
    D, Hq, Hkv, H = c.head_dim, c.num_attention_heads, c.num_key_value_heads, c.hidden_size
    tp = layout.attn_tp
    _, _, a = layout.attn_coords(rank)
    tq = Hq // tp
    g = a * Hkv // tp
    ep, mtp = layout.moe_coords(rank)
    el = c.num_experts // layout.moe_ep
    il = c.moe_intermediate_size // layout.moe_tp
    di, li = rank % layout.dense_tp, rank % layout.lm_tp
    out = {}
    for i in (range(c.num_hidden_layers) if layers is None else layers):
        p, L = f"layers.{i}.", f"L{i}."
        n = synth.norms(i)
        out[L + "norm.attn"], out[L + "norm.post_attn"] = n["attention_norm"], n["post_attention_norm"]
        out[L + "norm.ffn"], out[L + "norm.post_ffn"] = n["ffn_norm"], n["post_ffn_norm"]
        out[L + "gate.attn"], out[L + "gate.ffn"] = n["post_attention_residual"], n["post_ffn_residual"]
        rows = [synth.rows(p + "wqkv", h * D, (h + 1) * D)[ROPE_PERM] for h in range(a * tq, (a + 1) * tq)]
        rows.append(synth.rows(p + "wqkv", Hq * D + g * D, Hq * D + (g + 1) * D)[ROPE_PERM])
        rows.append(synth.rows(p + "wqkv", (Hq + Hkv) * D + g * D, (Hq + Hkv) * D + (g + 1) * D))
        out[L + "attn.wqkv"] = torch.cat(rows).t().contiguous()
        out[L + "attn.wo"] = synth.rows(p + "wo_T", a * tq * D, (a + 1) * tq * D)
        out[L + "attn.q_norm"] = n["q_norm"][ROPE_PERM].contiguous()
        out[L + "attn.k_norm"] = n["k_norm"][ROPE_PERM].contiguous()
        if c.is_moe(i):
            Fs = c.shared_intermediate_size // layout.dense_tp
            out[L + "moe.router"], out[L + "moe.router_bias"] = synth.full(p + "gate"), n["router_bias"]
            out[L + "shared.norm"] = n["shared_norm"]
            out[L + "shared.up"] = synth.rows(p + "shared_up_T", di * Fs, (di + 1) * Fs).t().contiguous()
            out[L + "shared.down"] = synth.rows(p + "shared_down", di * Fs, (di + 1) * Fs)
            ex = [synth.expert(i, e) for e in range(ep * el, (ep + 1) * el)]
            sl = slice(mtp * il, (mtp + 1) * il)
            out[L + "moe.up"] = torch.stack([x[0][:, sl] for x in ex]).contiguous()
            out[L + "moe.up_scale"] = torch.stack([x[1][sl] for x in ex]).contiguous()
            out[L + "moe.down"] = torch.stack([x[2][sl] for x in ex]).contiguous()
            out[L + "moe.down_scale"] = torch.stack([x[3] for x in ex]).contiguous()
            out[L + "moe.expert_norm"] = n["expert_norm"][ep * el:(ep + 1) * el].contiguous()
        else:
            F = c.first_dense_intermediate_size // layout.dense_tp
            out["L0.dense.up"] = synth.rows(p + "up", di * F, (di + 1) * F).t().contiguous()
            out["L0.dense.down"] = synth.rows(p + "down_T", di * F, (di + 1) * F)
    V = c.vocab_size
    vs = V // layout.lm_tp
    out["head.norm"] = synth.final_norm()
    out["head.lm"] = synth.rows("output", li * vs, (li + 1) * vs).t().contiguous()
    return out


class _DictShardWeights(ShardWeights):
    """ShardWeights over an in-memory shard-format dict (tests): `emb` = the full [V, H] embedding table."""

    def __init__(self, cfg, layout, rank, tensors: dict, emb):
        import numpy as np

        self.cfg, self.layout, self.rank, self.w = cfg, layout, rank, tensors
        self.layers = list(range(cfg.num_hidden_layers))
        self.emb_table = np.asarray(emb.float().numpy())
        c = cfg
        self.D, self.Hq, self.Hkv, self.H = c.head_dim, c.num_attention_heads, c.num_key_value_heads, c.hidden_size
        _, _, self.a = layout.attn_coords(rank)
        self.tq = self.Hq // layout.attn_tp
        self.kvh = 1
        self.perm, self.inv = _inv_perm()
        ep, _ = layout.moe_coords(rank)
        self.e_per = c.num_experts // layout.moe_ep
        self.e0 = ep * self.e_per
        self.di, self.li = rank % layout.dense_tp, rank % layout.lm_tp
        self.served = {}


# ------------------------------------------------------------------------------------------------ factory for ranks
def rank_weights(spec: str, layout, rank: int, log=None):
    """-> (cfg truncated to the spec's layers, Synth-like weights object for NeuronOps v0, info dict)."""
    from dataclasses import replace

    from merlin.serving.ergo.reference.config import ErgoConfig

    s = parse_spec(spec)
    if s["kind"] == "synth":
        from .synth import Synth

        cfg = ErgoConfig(num_hidden_layers=len(s["layers"]))
        return cfg, Synth(cfg, s["seed"]), dict(kind="synth", seed=s["seed"], layers=s["layers"])
    meta_cfg = os.environ.get("ERGO_META_DIR", "/scratch/models/ergo/meta")
    cfg_dir = fp8_dir_of(s["dir"]) if os.path.exists(os.path.join(fp8_dir_of(s["dir"]), "config.json")) else meta_cfg
    base = ErgoConfig.from_model_dir(cfg_dir)
    cfg = replace(base, num_hidden_layers=len(s["layers"]))
    t0 = time.time()
    e4 = e4m1_dir_of(s["dir"])
    if rank == 0:
        import logging
        logging.getLogger("ergo.service").warning("weights: shard dir %s (layers %d, E4M1 packed experts: %s)",
                                                  os.path.realpath(s["dir"]), len(s["layers"]), e4 or "no")
    if len(s["layers"]) > 8 and s["layers"] == list(range(len(s["layers"]))):  # big prefixes: chunked loading
        sw = ChunkedShardWeights(cfg, layout, rank, s["dir"], log=log, e4m1=e4)
    else:
        sw = ShardWeights(cfg, layout, rank, s["dir"], s["layers"], log=log, e4m1=e4)
    return cfg, sw, dict(kind="shards", dir=s["dir"], layers=s["layers"], load_s=time.time() - t0,
                         load=sw.stats.to_dict())
