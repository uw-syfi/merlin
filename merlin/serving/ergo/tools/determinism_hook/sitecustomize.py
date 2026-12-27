"""Recorder of tools/determinism_probe.py, loaded through PYTHONPATH into the service's processes; no served file changes.

With ERGO_DET_DIR set it wraps, in the engine's rank 0 only (BatchDrafter.launch: on every rank):
- NeuronOps._head_tokens: the sampled rows' per-shard (max, argmax), which the service reads back anyway, are logged: no
  extra device access. One JSON line per step to <dir>/steps.jsonl.
- NeuronOps.layer: only while the control file asks for "layers": reads the rows of this rank's DP group back after every
  layer and logs per row a CRC and the relative L2 and largest-element difference from the same step and layer of the arm's
  first repeat (tag "<arm>/0", kept in host memory). This synchronises the device per layer.
- BatchSpecScheduler._adaptive: the control file can force plain rows ("plain") or 3-draft blocks ("n3") for a lone request.
- BatchSpecScheduler._place: "slot": k puts the next request in its group's drafter slot k.
- BatchDrafter.launch: while the control file asks for "draft", every rank also runs the draft layers (`prop_layers_b`, the served
  body) on the step's inputs as three further regions, and rank 0 records the request's rows: "noar" = the first layer without its
  attn_tp all-reduces, "one" = the first layer, "full" = all layers; every 8th step also a CRC of the slot's ring entries.
  The request to do so rides in batch.spec, so all ranks agree. The regions are separate programs: the same body, not
  necessarily the same compiled code as the served one.
The control file is <dir>/ctl.json, {"tag": str, "layers": bool, "draft": bool, "slot": int | null, "sched": "served" | "n3" |
"plain"}, read once per step by rank 0.
"""
import importlib.abc
import importlib.machinery
import json
import os
import sys
import zlib

DIR = os.environ.get("ERGO_DET_DIR")
OPS, SCHED = "merlin.serving.ergo.neuron.engine.neuron_ops", "merlin.serving.ergo.service.spec_batch"
DRAFT = "merlin.serving.ergo.dspark.batch_drafter"


def ctl():
    try:
        with open(os.path.join(DIR, "ctl.json")) as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def crc(t):
    import torch
    return zlib.crc32(t.detach().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())


def record(self, d, i, rows):
    """{i, x: CRC per row, rel / peak: per row vs the arm's first repeat (None: it had no such rows)}."""
    arm, _, k = d["tag"].partition("/")
    if k == "0":
        if self.__dict__.get("_det_arm") != arm:
            self._det_arm, self._det_ref = arm, {}  # one arm at a time
        self._det_ref[arm, d["t"], i] = rows.clone()
    ref = self._det_ref.get((arm, d["t"], i))
    out = dict(i=i, x=[crc(r) for r in rows], rel=None, peak=None)
    if ref is not None and ref.shape == rows.shape:
        a, b = ref.float(), rows.float()
        out["rel"] = ((a - b).norm(dim=-1) / a.norm(dim=-1).clamp(min=1e-30)).tolist()
        out["peak"] = ((a - b).abs().amax(-1) / a.abs().amax(-1).clamp(min=1e-30)).tolist()
    return out


def wrap_ops(module):
    cls = module.NeuronOps
    begin, layer, head = cls.begin, cls.layer, cls._head_tokens

    def begin_(self, step, R):
        if self.rank == 0:
            c = ctl()
            if c.get("tag") != self.__dict__.get("_det_tag"):
                self._det_tag, self._det_t = c.get("tag"), -1
            self._det_t = self.__dict__.get("_det_t", -1) + 1
            self._det = dict(tag=c["tag"], t=self._det_t, R=int(R), layers=[]) if c.get("tag") else None
            if self._det is not None:
                seqs = step.batch.seqs
                slot = getattr(getattr(self, "dspark", None), "slot_of", {})
                self._det.update(
                    want=bool(c.get("layers")), kind=step.batch.kind, ops=[len(o) for o in step.batch.ops],
                    rows=[[s.rid, s.group, s.start, list(s.tokens) if s.n == 1 else s.n] for s in seqs],
                    gpages=list(seqs[0].gpages[-4:]), lpages=list(seqs[0].lpages[-6:]))
                self._det["slot_before"] = {str(r): slot.get(r) for r in {s.rid for s in seqs}}
                self._det_n = sum(s.n for s in seqs if s.group == self.g)
        return begin(self, step, R)

    def layer_(self, i, x):
        d = self.__dict__.get("_det") if self.rank == 0 else None
        out = layer(self, i, x)
        if d and d["want"] and self._det_n:
            n = self._det_n
            if i == 0:
                d["layers"].append(record(self, d, -1, x.detach()[:n].cpu()))
            o = out.detach()[:n].cpu()
            rc = bool(self.rowcoll_layer(i))
            a = (self.a_loc.detach() if rc else self.a_out.detach()[:n]).cpu()
            d["layers"].append(dict(record(self, d, i, o), kind=self.L[i]["kind"], attn=crc(a)))
        return out

    def head_(self, pair, Ts):
        pair = pair.cpu()
        d = self.__dict__.get("_det") if self.rank == 0 else None
        if d is not None:
            p = pair.view(self.layout.world, -1, 2)
            groups = range(self.dp) if self.dp > 1 else [self.g]
            d["head"] = []
            for gi, g in enumerate(groups):
                for j, sq in enumerate(self.samp.get(g, [])):
                    r = p[:, gi * Ts + j]
                    top = r[:, 0].sort(descending=True, stable=True)
                    d["head"].append([sq.rid, sq.end - 1, int(r[top.indices[0], 1]), float(top.values[0]),
                                      int(r[top.indices[1], 1]), float(top.values[1]), crc(r)])
            d.pop("want")
            with open(os.path.join(DIR, "steps.jsonl"), "a") as f:
                f.write(json.dumps(d) + "\n")
            self._det = None
        return head(self, pair, Ts)

    cls.begin, cls.layer, cls._head_tokens = begin_, layer_, head_


def wrap_sched(module):
    cls = module.BatchSpecScheduler
    adaptive = cls._adaptive

    def adaptive_(self, b, n, budget, spec):
        how = ctl().get("sched", "served")
        if how != "served" and len(b.seqs) == 1:
            if how == "plain":
                return list(b.seqs)
            if how == "n3":  # a budget of one short block: _adaptive's own rule then gives n = ADAPT_SHORT
                return adaptive(self, b, n, module.ADAPT_SHORT + 1, spec)
        return adaptive(self, b, n, budget, spec)

    place, schedule = cls._place, cls.schedule

    def place_(self, r, g, hit, *a, **k):
        res = place(self, r, g, hit, *a, **k)
        want = ctl().get("slot")
        if want is not None:
            self.slots[r.rid] = g * int(self.prof.dspark_track_per_group) + int(want)
        return res

    def schedule_(self):
        b = schedule(self)
        if b is not None and b.spec and ctl().get("draft"):
            for info in b.spec.values():
                info["det"] = True
        return b

    cls._adaptive, cls._place, cls.schedule = adaptive_, place_, schedule_


def wrap_draft(module):
    import inspect
    import torch
    cls, layers = module.BatchDrafter, module.prop_layers_b
    launch = cls.launch
    nki = "rimpl" in inspect.signature(layers).parameters

    def served(*a, ar, **k):
        return layers(*a, ar=ar, **k)[0]

    def noar(*a, ar, **k):
        return layers(*a, ar=lambda t, name: ar(t, name) if name == "world" else t, **k)[0]

    def fn(self, name):
        fs = self.__dict__.setdefault("_det_fns", {})
        if name not in fs:
            f = noar if name == "noar" else served
            if str(self.ops.dev) != "cpu":
                from libtorch_neuronx_lite.compile.native_backend import register
                f = torch.compile(f, backend=register(), fullgraph=True, dynamic=False)
            fs[name] = f
        return fs[name]

    def launch_(self, eng, batch, step, pair, prev=None):
        h = launch(self, eng, batch, step, pair, prev)
        if h is None or not any(isinstance(i, dict) and i.get("det") for i in batch.spec.values()):
            return h
        ops, (ipb, fpb, B, rows, _, _) = self.ops, h[2]
        d = ops.__dict__.get("_det") if ops.rank == 0 else None
        ipb, fpb, N = self._dev(ipb), self._dev(fpb), self.n
        for name, n in (("noar", 1), ("one", 1), ("full", len(self.Lw))):
            x = ops._timed("det_" + name, fn(self, name), ipb, fpb, pair, self.Lw[:n], ops.emb, ops.vlo, self.w1, self.RK[:n],
                           self.RV[:n], self.RP, B=B, S=N + 1, N=N, RS=self.RS, world=ops.layout.world, mask_id=self.mask_id,
                           eps=self.eps, window=self.window, tq=self.tq, kvh=self.kvh, D=self.D, mm=self.mm, ar=ops.coll.ar,
                           ag=ops.coll.ag, dpn=ops.layout.attn_dp, **({"bl": self.pg} if self.pg else {}),
                           **({"rimpl": self.rimpl_b} if nki else {}))
            if d is not None:
                b = rows[0][0]
                d.setdefault("draft", []).append(record(ops, d, name, x.cpu().view(B, N, -1)[b]))
        if d is not None and d["t"] % 8 == 0 and self._lslot(self.slot_of[rows[0][1]]) is not None:
            o = self._lslot(self.slot_of[rows[0][1]]) * self.RS
            pos = self.RP.cpu()[o:o + self.RS - 1]
            at = o + torch.nonzero(pos >= 0)[:, 0]
            at = at[pos[at - o].argsort()]
            K, V = self.RK[0].cpu(), self.RV[0].cpu()
            d["ring"] = [len(at), crc(self.RP.cpu()[at]), crc(K[..., at] if self.kt else K[at]), crc(V[at])]
        return h

    cls.launch = launch_


WRAP = {OPS: wrap_ops, SCHED: wrap_sched, DRAFT: wrap_draft}


class _Loader(importlib.abc.Loader):
    def __init__(self, original):
        self.original = original

    def create_module(self, spec):
        return self.original.create_module(spec)

    def exec_module(self, module):
        self.original.exec_module(module)
        WRAP[module.__name__](module)


class _Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname not in WRAP:
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path, target)
        if spec and spec.loader:
            spec.loader = _Loader(spec.loader)
        return spec


# This file shadows the image's sitecustomize, so it repeats what that one does (the NKI cache directory).
if os.path.isdir("/vibesys/cache"):
    try:
        os.makedirs("/vibesys/cache/nki-intermediate-cache", exist_ok=True)
    except OSError:
        pass

if DIR:
    sys.meta_path.insert(0, _Finder())
