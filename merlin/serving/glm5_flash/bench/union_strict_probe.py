"""glm-agentx-uc-c32 plan 30 step 1: the device probe of the strict union self-test (the served region plus the
front-only selection region, main's `t512_union_check` on the served y with the device's own selection). Device only
(Trainium2, LNC2); --cpu runs the extras' harness on 8 CPU ranks (gloo, CPU kernels, small buckets).

    python -m merlin.serving.glm5_flash.bench.union_strict_probe --out DIR [--replicas 2] [--calls 32]

Launch 1 (cold): --replicas worlds of 32 ranks of the served P profile (AGENTX_UC_C32_PD_P: 156 arena pages), world k
on cores 32k .. 32k + 31 (two replicas: chips 0-7, where the served P pool runs, and 8-15), all at once. Every rank
follows the P pool's startup (worker.main with the P role; bench/pd_loopback.py's P-pool check, j60): the engine, the
startup self-tests (the strict route of dsa_union_t / dsa_union_seg is the default: `selftest.union_strict_case`),
the request pools, the hand-off regions (`pd_xfer.warm`, staging freed), the warm-up, the determinism cases, then the
free-HBM probe (GLM_FREE_HBM_PROBE=1: the runtime prints its memory table at the refusal) without and with a held
export (`pd_loopback.hold_export`, j60's 3.391 GiB). Then the extras, in order:
  - per shape (the P pool's 2048 x 262,144 and 2048 x 1,048,576, then the colocated profile's 2048 x 196,608 and
    1024 x 262,144; the colocated ones first as the self-test case itself, `selftest.union_t_case_run`): reference
    pairs (served, front-only) for the case's seed and seed + 1, each strictly checked (`union_strict_eval`); the
    host-side controls on the seed's outputs: (i) the fp32 reference's OWN selection in the device's place (plan 15's
    mode) -> rows past TOL, (ii) y x 1.03 -> the strict check and plan 15's gate (`union_served_check`); at the P
    shapes the front kernel's debug=0 instantiation (`_union_front_region(debug=False)`) against debug=1's mask,
    bitwise; then --calls stress calls per graph alternating the two seeds, every output (y, the mask and scores, the
    post-write caches) compared bitwise with its seed's checked reference (a call whose outputs are the reference's
    bits has the reference's strict verdict; any other is an event, checked in full).
Launch 2 (warm): the same worlds, the engine and the startup self-tests only (the per-case times on the warm cache).

Each rank: DIR/r<k>_<rank>.log and DIR/r<k>_<rank>.jsonl (records). The launcher, pinned off the campaign's capped CPUs
25-28,121-124 (its children inherit it), samples the host every second (DIR/outside.jsonl: host busy minus this job's
cgroup), copies the runtime's memory tables from /tmp (DIR/memtables/), compares the served union NEFFs' instruction
streams with j47's (the served union NEFFs since c157a939, as j57 did), and writes DIR/union_strict_probe.json with the
plan's frozen GO / KILL lines evaluated (RESULT lines). Exits 0 when the schedule ran (the verdict is the reader's), 4
when it stopped early."""

from __future__ import annotations

import argparse
import functools
import glob
import hashlib
import io
import json
import os
import re
import shutil
import socket
import statistics
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
from pathlib import Path

from merlin.serving.glm5_flash.bench.pd_prefill_probe import CAP_CPUS, CG_STAT, _cgroup_usage_s, _cores, _proc_stat
from merlin.serving.glm5_flash.bench.pd_prefill_probe import pin_off_cap

MOD = "merlin.serving.glm5_flash.bench.union_strict_probe"
ROOT = str(Path(__file__).resolve().parents[4])
PROFILE = "AGENTX_UC_C32_PD_P"
COLO = "AGENTX_UC_C32_COLO"
WORLD = 32
COMM_BASE = 62700  # NEURON_RT_ROOT_COMM_ID: COMM_BASE + 10 launch + replica (not the service's, plan 10's or 19's)
EXEC_TIMEOUT_S = 600  # cold compiles inside the self-test's collective regions (a rank waits in a NEFF's collective
#                        for peers still compiling), as the service's own rank environment
T0 = time.time()

# plan 30's frozen lines (the plan body, written before data)
J40_UNION_T_Y = (3.736e-3, 3.773e-3, 4.321e-3, 3.791e-3, 3.902e-3, 4.120e-3, 3.824e-3, 6.131e-3)  # by TP position
J40_UNION_T_VALUE = (8.947e-3, 8.228e-3, 9.184e-3, 8.311e-3, 9.518e-3, 7.258e-3, 7.604e-3, 6.691e-3)
J40_UNION_SEG_Y = (3.694e-3, 4.041e-3, 4.395e-3, 3.793e-3, 4.163e-3, 4.319e-3, 3.830e-3, 4.339e-3)  # (reported)
J40_UNION_SEG_VALUE = (7.832e-3, 9.247e-3, 9.003e-3, 9.723e-3, 9.019e-3, 8.865e-3, 1.026e-2, 8.625e-3)
GO_SEG_Y_MAX, GO_VALUE_MAX = 4.395e-3, 1.026e-2
GO_CTRL_I_ROWS = 28
GO_SHARED_SCRATCH_GB, GO_FRONT_NEFF_MB, GO_FREE_GIB = 1.375, 60.0, 3.29
GO_ADDED_COLD_S = 350.0
GO_WARM_S = {"dsa_union_t": 15.1, "dsa_union_seg": 23.2}
KILL_FRONT_SCRATCH_GB = 1.319
QUIET_OUTSIDE_PCT = 800.0  # the time lines: not evaluated above 8 cores of outside load in their window
REF_NEFF = {"dsa_union_t_t2048_c262144": "82d9fde77d79dcca069958b3643a8835",  # j47's served union NEFFs (j57's ref)
            "dsa_union_seg_t2048_c1048576": "8bdf2e898ab216de3250a333bb1ac06e"}
CPU_SHAPES = {"dsa_union_t_t2048_c32768": (2048, 32768), "dsa_union_seg_t1024_c65536": (1024, 65536),
              "dsa_union_t_t1024_c32768": (1024, 32768)}  # --cpu (CP_SEG_FROM_TOKENS 32768: the 65,536 one segmented)
CPU_EPS = 0.004  # --cpu: the emulated device front's score error (j55)
ENGINE_FILES = ("PE", "Activation", "Pool", "DVE", "SP")


# ------------------------------------------------------------------------------------------------------- pure helpers


def sha256_file(p: str) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def read_jsonl(p: Path) -> list[dict]:
    out = []
    try:
        for ln in p.read_text(errors="replace").splitlines():
            if ln.startswith("{"):
                try:
                    out.append(json.loads(ln))
                except ValueError:
                    pass
    except OSError:
        pass
    return out


def health_snapshot() -> dict:
    """Per device: (hw_error_event, unhealthy_components) from /sys/class/neuron_device ({} without the sysfs)."""
    out = {}
    base = Path("/sys/class/neuron_device")
    for d in sorted((p for p in base.glob("neuron*") if p.name[6:].isdigit()), key=lambda p: int(p.name[6:])) \
            if base.exists() else ():
        vals = []
        for f in ("hw_error_event", "unhealthy_components"):
            try:
                vals.append((d / "health_status" / f).read_text().strip().replace("\n", " "))
            except OSError as e:
                vals.append(f"unreadable: {e}")
        out[d.name] = vals
    return out


def sig4(v: float) -> str:
    return f"{v:.3e}"


def shape_of(name: str) -> tuple[int, int]:
    m = re.match(r"dsa_union_(?:t|seg)_t(\d+)_c(\d+)$", name)
    return int(m.group(1)), int(m.group(2))


def test_of(name: str) -> str:
    return "dsa_union_seg" if name.startswith("dsa_union_seg") else "dsa_union_t"


# the runtime's memory table (TDRV log_dev_mem_usage_table / the full table in /tmp/neuron_mem_table_device_*_nc_*.log)
_SIZE = {"B": 1.0, "KB": 1e3, "MB": 1e6, "GB": 1e9, "TB": 1e12}


def parse_size(s: str) -> float | None:
    m = re.match(r"\s*([0-9.]+)\s*([KMGT]?B)\*?\s*$", s)
    return float(m.group(1)) * _SIZE[m.group(2)] if m else None


def parse_mem_table(text: str) -> dict:
    """The runtime's memory table -> {"hbm": [{"name", "total", "shared_scratch"}], "neffs": {id: {"total",
    "shared_scratch_need", "code", "runtime"}}, "names": {id: name}} (bytes; the last table in the text wins). The
    columns: TOTAL, Model Code, Model Constants, Tensors, Shared Scratchpad, Scratchpad, Runtime, ... An LNC2 HBM lists
    every NEFF once per physical NC ("\\_NC 2c", then "\\_NC 2c+1"; j81): a NEFF's row here is the sum of its NC rows'
    sizes (the rank's residency) and the largest scratchpad need (the reservation sits on one NC, the other shows 0)."""
    hbm, neffs, names, nc_rows = [], {}, {}, {}
    nc = None
    for ln in text.splitlines():
        cells = [c.strip() for c in ln.split("|")]
        if len(cells) < 7:
            m = re.search(r"NEFF\s*(?:id)?\s*(\d{3,6})\s*[:=-]+\s*(\S.*)$", ln)
            if m and "|" not in ln:
                names[int(m.group(1))] = m.group(2).strip()
            continue
        head = cells[0]
        if re.match(r"ND \d+ HBM \d+", head):
            hbm.append(dict(name=head, total=parse_size(cells[1]), shared_scratch=parse_size(cells[5])))
            nc_rows = {}  # (a new table: its NC sections restart)
            continue
        m = re.match(r"\\_NC (\d+)", head)
        if m:
            nc = int(m.group(1))
            continue
        m = re.search(r"NEFF (\d+)", head)
        if m:
            row = dict(total=parse_size(cells[1]), code=parse_size(cells[2]), shared_scratch_need=parse_size(cells[5]),
                       runtime=parse_size(cells[7]))
            per = nc_rows.setdefault(int(m.group(1)), {})
            per[nc] = row
            neffs[int(m.group(1))] = {
                k: (max((r[k] or 0.0) for r in per.values()) if k == "shared_scratch_need"
                    else sum((r[k] or 0.0) for r in per.values())) for k in row}
    for m in re.finditer(r"NEFF[ _]?(?:id)?[ :]*(\d{4,6})\D{1,12}?((?:/|[0-9a-f]{16})\S*)", text):
        names.setdefault(int(m.group(1)), m.group(2))
    return dict(hbm=hbm, neffs=neffs, names=names)


def outside_pct(samples: list[dict], t0: float, t1: float) -> float | None:
    """Mean outside load (host busy minus this job's cgroup, CPU-%: 100 = one CPU) over [t0, t1] from the 1 s
    samples ({t, host_s, job_s}): the samples nearest the window's ends."""
    if not samples or t1 <= t0:
        return None
    a = min(samples, key=lambda s: abs(s["t"] - t0))
    b = min(samples, key=lambda s: abs(s["t"] - t1))
    if b["t"] - a["t"] < 0.5 or a.get("job_s") is None or b.get("job_s") is None:
        return None
    return round(100 * ((b["host_s"] - a["host_s"]) - (b["job_s"] - a["job_s"])) / (b["t"] - a["t"]), 1)


# NEFF members (plan 19's union_race_stress: a 1024-byte header, then a gzip tar)
def neff_members(path: str) -> dict:
    with open(path, "rb") as fh:
        fh.seek(1024)
        data = fh.read()
    out = {}
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tf:
        for m in tf.getmembers():
            if m.isfile():
                out[m.name.lstrip("./")] = tf.extractfile(m).read()
    return out


def _member_kind(name: str) -> str:
    base = name.rsplit("/", 1)[-1]
    if "debug_info" in base or base.endswith(".dbg"):
        return "debug"
    stem = base.rsplit(".", 1)[0].rstrip("0123456789")
    if base.endswith(".bin") and stem in ENGINE_FILES:
        return "instr"
    if base.endswith(".bin") or base.endswith(".npy"):
        return "data"
    return "meta"


def neff_compare(path: str, ref: str) -> dict:
    """Two NEFFs' engine instruction streams (sgNN/{PE,Activation,Pool,DVE,SP}N.bin) and other data members byte for
    byte (metadata and debug members named, not compared)."""
    a, b = neff_members(path), neff_members(ref)
    instr, data_differ, only = {}, [], []
    for name in sorted(set(a) | set(b)):
        if name not in a or name not in b:
            only.append(name)
            continue
        kind = _member_kind(name)
        if kind == "instr":
            instr[name] = a[name] == b[name]
        elif kind == "data" and a[name] != b[name]:
            data_differ.append(name)
    return dict(instr_members=len(instr), instr_equal=bool(instr) and all(instr.values()),
                instr_differ=[k for k, v in instr.items() if not v], data_differ=data_differ, only_one=only)


def neff_cache_dir() -> str | None:
    try:
        from libtorch_neuronx_lite.compile import native_backend as NB

        d = NB._envs.get_neff_cache_dir(NB.BACKEND_NAME)
        if d and os.path.isdir(d):
            return d
    except Exception:  # noqa: BLE001 - another lite version
        pass
    for base in ("/cache", "/vibesys/cache"):
        d = os.path.join(base, "libtorch", "neuron", "native_neff_cache")
        if os.path.isdir(d):
            return d
    return None


def find_neff(d: str | None, key: str) -> str | None:
    if not d:
        return None
    p = os.path.join(d, key[:2], key[2:4], key + ".neff")
    return p if os.path.exists(p) else None


# ------------------------------------------------------------------------------------------------------ rank side


class Recorder:
    def __init__(self, path: Path, **base):
        self.fh = open(path, "a", buffering=1)
        self.base = base

    def __call__(self, k: str, **kw):
        self.fh.write(json.dumps(dict(k=k, t=round(time.time(), 3), **self.base, **kw), default=str) + "\n")
        self.fh.flush()


def _int_view(t):
    import torch

    dt = {8: torch.int64, 4: torch.int32, 2: torch.int16, 1: torch.uint8}[t.element_size()]
    return t.contiguous().view(-1).view(dt)


def digest(ts) -> str:
    h = hashlib.sha256()
    for t in ts:
        h.update(f"{tuple(t.shape)}{t.dtype}".encode())
        h.update(memoryview(_int_view(t).numpy()).cast("B"))
    return h.hexdigest()[:32]


def same_bits(a, b) -> bool:
    import torch

    return len(a) == len(b) and all(x.shape == y.shape and x.dtype == y.dtype and torch.equal(_int_view(x), _int_view(y))
                                    for x, y in zip(a, b))


def region_label(fn) -> str | None:
    """A union region's label for the NEFF map ('served' / 'front' / 'front_dbg0' / 'debug' at C), else None."""
    f = getattr(fn, "func", None)
    kw = getattr(fn, "keywords", None) or {}
    name = getattr(f, "__name__", "")
    if name == "_t512_union_region":
        return f"{'debug' if 'rows' in kw else 'served'}_c{kw.get('C')}"
    if name == "_union_front_region":
        return f"front{'' if kw.get('debug', True) else '_dbg0'}_c{kw.get('C')}"
    if name == "_union_seg_region":
        return f"segdebug_c{kw.get('C')}"
    return None


def install_compile_recorder(rec, log) -> None:
    """Wrap `runtime.compile` (the self-tests' and this probe's compile_fn) so the first call of every union region
    records the executors it created: cache keys and NEFF files (the memory table's rows; the served NEFFs' compare)."""
    from merlin.serving.glm5_flash.neuron import runtime as rt

    orig = rt.compile
    try:
        from libtorch_neuronx_lite.compile import native_backend as NB
    except Exception:  # noqa: BLE001 - no lite runtime (--cpu)
        NB = None

    def neff_of(key):
        if NB is None:
            return None
        try:
            pk = NB._lookup_persistent_key(key)
            d = NB._envs.get_neff_cache_dir(NB.BACKEND_NAME)
            return NB._neff_path(d, pk) if pk else None
        except Exception as e:  # noqa: BLE001
            return f"unavailable: {type(e).__name__}"

    def compile_(fn, **kw):
        cfn = orig(fn, **kw)
        label = region_label(fn)
        if label is None or NB is None:
            return cfn
        first = [True]

        def call(*a, **k):
            if not first[0]:
                return cfn(*a, **k)
            first[0] = False
            before = list(NB._EXECUTORS)
            t0 = time.time()
            out = cfn(*a, **k)
            keys = list(NB._EXECUTORS)
            new = [x for x in keys if x not in set(before)]
            # (load order: the runtime numbers a process's NEFFs 1001, 1002, .. as they load; one executor each)
            rec("neff", label=label, seconds=round(time.time() - t0, 2), cache_keys=new,
                neffs={x: neff_of(x) for x in new}, load_index=[keys.index(x) for x in new])
            return out

        return call

    rt.compile = compile_
    log("compile recorder installed (union regions' executors -> NEFF files)")


class Extras:
    """The probe's extra cases on one rank (see the module docstring), every rank of the world in lockstep."""

    def __init__(self, a, log, rec, ctx: dict):
        self.a, self.log, self.rec = a, log, rec
        self.__dict__.update(ctx)  # w, w_cpu, dev, ag, rs, gather, total, compile_fn, tp, tp_rank, world_gather, ...

    def flag(self, v: bool) -> bool:
        """Rank 0's flag on every rank of the world (a CPU all-reduce over gloo: also a barrier)."""
        import torch
        import torch.distributed as dist

        t = torch.tensor([1.0 if (self.a.rank == 0 and v) else 0.0])
        dist.all_reduce(t)
        return bool(t.item() > 0)

    def run(self, f, inputs, own):
        from merlin.serving.glm5_flash.service import selftest as ST

        return ST.t512_union_run_layout(f, self.w, inputs, own, self.dev)

    def summary(self, r: dict) -> dict:
        return dict(value=r["value"], check_value=r["check_value"], exact=r["exact"], finite=r["finite"],
                    y_max=max(r["y"].values()), y={int(k): v for k, v in r["y"].items()}, scores=r["scores"],
                    latent=r["latent"], post_equal=r["post_equal"], cross_group=r["cross_group"], digest=r["digest"])

    def shape(self, name: str, served: bool, deadline: float):
        import torch

        from merlin.serving.glm5_flash.neuron.ops import dsa
        from merlin.serving.glm5_flash.service import selftest as ST

        T, C = shape_of(name)
        tp, r = self.tp, self.tp_rank
        own = self.own_rows(T, C)
        nv = T - ST.UNION_T_PAD
        rows, oi = ST.union_t_case_rows(T, own)
        seg = C > dsa.CP_SEG_FROM_TOKENS
        if seg:
            oi = ST.union_seg_own_idx(own, nv)
        seed = (37000 if seg else 36000) + C + T
        g, rr = self.gather, self.total
        if not served:  # the colocated shapes: the startup case itself first (cold compiles, its strict verdict)
            t0 = time.time()
            v = ST.union_t_case_run(T, C, tp, r, own, self.w, self.w_cpu, self.compile_fn, self.dev, self.log,
                                    self.ag, self.rs, g, rr)
            self.rec("case", name=name, value=v, seconds=round(time.time() - t0, 2),
                     strict=ST.UNION_STRICT_LOG[-1] if ST.UNION_STRICT_LOG else None)
        reg = functools.partial(ST._t512_union_region, C=C, ag=self.ag, rs=self.rs)
        fr = functools.partial(ST._union_front_region, C=C, ag=self.ag, rs=self.rs, own_idx=oi)
        f_reg, f_fr = self.compile_fn(reg), self.compile_fn(fr)
        inputs = [ST.t512_union_case_inputs(C, tp, r, seed + s, n_valid=nv, T=T) for s in (0, 1)]
        refs = {}
        for s in (0, 1):
            t0 = time.time()
            y, post = self.run(f_reg, inputs[s], own)
            t1 = time.time()
            fo, post_f = self.run(f_fr, inputs[s], own)
            t2 = time.time()
            ev = ST.union_strict_eval(inputs[s], self.w_cpu, y, post, fo, post_f, own, oi, rows, C, tp, r, g, rr,
                                      self.world_gather)
            refs[s] = (y, post, fo, post_f)
            self.rec("ref", name=name, s=s, seed=seed + s, served_s=round(t1 - t0, 2), front_s=round(t2 - t1, 2),
                     check_s=round(time.time() - t2, 2), dig=dict(y=digest([y]), front=digest(list(fo)),
                                                                  post=digest([post["lat"], post["pk"]])),
                     **self.summary(ev))
        y0, post0, fo0, postf0 = refs[0]
        T_ = y0.reshape(-1, y0.shape[-1]).shape[0]
        t0 = time.time()
        ref_sel = ST.union_ref_selection(inputs[0], self.w_cpu, post0, own, oi, rows, C, tp, g)
        ci = ST.t512_union_check(inputs[0], self.w_cpu, (y0.float().reshape(T_, -1),) + ref_sel, post0, own, oi, rows,
                                 C, tp, r, g, rr)
        cii = ST.union_strict_eval(inputs[0], self.w_cpu, y0 * 1.03, post0, fo0, postf0, own, oi, rows, C, tp, r, g,
                                   rr, self.world_gather)
        lines = []
        gate = ST.union_served_check(name, inputs[0], self.w_cpu, (y0 * 1.03).float().reshape(T_, -1), post0, own,
                                     oi, rows, C, tp, r, g, rr, lines.append, world_gather=self.world_gather)
        ys_i = sorted(ci["y"].values())
        self.rec("controls", name=name, seconds=round(time.time() - t0, 2),
                 i=dict(rows=len(ys_i), over_tol=sum(1 for v in ys_i if not v <= ST.TOL), y=ys_i, exact=ci["exact"]),
                 ii=dict(strict_value=cii["value"], strict_y_min=min(cii["y"].values()), gate_value=gate,
                         gate_line=lines[-1] if lines else None))
        if served:  # the front kernel's debug=0 instantiation against debug=1's mask (seed 0), bitwise
            fr0 = functools.partial(ST._union_front_region, C=C, ag=self.ag, rs=self.rs, own_idx=oi, debug=False)
            t0 = time.time()
            sel0, _ = self.run(self.compile_fn(fr0), inputs[0], own)
            self.rec("debug0", name=name, equal=bool(ST.bits_equal(sel0, fo0[0])), seconds=round(time.time() - t0, 2),
                     dig0=digest([sel0]), dig1=digest([fo0[0]]))
        if not self.flag(time.time() + (900 if seg else 300) < deadline):
            self.rec("skip", name=name, what="stress", reason="deadline")
            return
        ms_s, ms_f, events = [], [], []
        for j in range(self.a.calls):
            s = j % 2
            y_r, post_r, fo_r, postf_r = refs[s]
            for which in ("served", "front"):
                try:
                    t0 = time.perf_counter()
                    out, post = self.run(f_reg if which == "served" else f_fr, inputs[s], own)
                    dt = (time.perf_counter() - t0) * 1e3
                except Exception as e:  # noqa: BLE001 - an NRT error ends this rank (the launcher records it)
                    self.rec("event", type="nrt", name=name, graph=which, call=j, s=s, err=f"{type(e).__name__}: {e}"
                             [:1500])
                    raise
                (ms_s if which == "served" else ms_f).append(round(dt, 2))
                if which == "served":
                    ok = same_bits([out, post["lat"], post["pk"]], [y_r, post_r["lat"], post_r["pk"]])
                    fin = bool(torch.isfinite(out.float().reshape(T, -1)[:nv]).all())
                else:
                    ok = same_bits(list(out) + [post["lat"], post["pk"]], list(fo_r) + [postf_r["lat"], postf_r["pk"]])
                    fin = True
                if not ok or not fin:  # (described locally: a strict re-check needs the TP group's collectives)
                    got = [out] if which == "served" else list(out)
                    want = [y_r] if which == "served" else list(fo_r)
                    diff = [dict(out=i, elems=int((_int_view(x) != _int_view(y)).sum()), numel=x.numel(),
                                 max_abs=float((x.float() - y.float()).abs().nan_to_num(float("inf")).max()))
                            for i, (x, y) in enumerate(zip(got, want)) if x.shape == y.shape and not same_bits([x], [y])]
                    post_ok = same_bits([post["lat"], post["pk"]], [(post_r if which == "served" else postf_r)[k]
                                                                    for k in ("lat", "pk")])
                    events.append(dict(type="mismatch" if not ok else "nonfinite", graph=which, call=j, s=s,
                                       diff=diff, post_equal=post_ok))
                    self.rec("event", **events[-1], name=name, digest=digest(got))
                    self.log(f"stress {name} {which} call {j} X{s + 1}: {'MISMATCH' if not ok else 'NON-FINITE'} "
                             f"{diff} post-write caches equal {post_ok}")
        self.rec("stress", name=name, calls=self.a.calls, served_ms=ms_s, front_ms=ms_f, events=len(events),
                 served_med_ms=statistics.median(ms_s) if ms_s else None,
                 front_med_ms=statistics.median(ms_f) if ms_f else None)
        self.log(f"stress {name}: {self.a.calls} calls per graph, events {len(events)}, median served "
                 f"{statistics.median(ms_s) if ms_s else None} ms, front-only {statistics.median(ms_f) if ms_f else None} ms")

    def run_all(self, shapes: list, deadline: float):
        for name, served in shapes:
            if not self.flag(time.time() + 600 < deadline):
                self.rec("skip", name=name, what="shape", reason="deadline")
                continue
            self.shape(name, served, deadline)


def _gloo_init(a):
    import datetime

    import torch
    import torch.distributed as dist

    torch.set_num_threads(int(os.environ.get("GLM_RANK_THREADS", "4")))
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{a.port}", rank=a.rank, world_size=a.world,
                            timeout=datetime.timedelta(hours=6))

    def log(*x):
        print(f"[{time.time() - T0:8.1f}s L{a.launch} R{a.replica} r{a.rank}]", *x, flush=True)

    return log


def rank_worker(a) -> None:
    import torch
    import torch.distributed as dist

    log = _gloo_init(a)
    rec = Recorder(Path(a.out) / f"r{a.replica}_{a.rank:02d}.jsonl", launch=a.launch, replica=a.replica, rank=a.rank)
    core = os.environ.get("NEURON_RT_VISIBLE_CORES")
    aff = sorted(os.sched_getaffinity(0))
    rec("start", core=core, pid=os.getpid(), affinity_n=len(aff), cap_excluded=not (set(aff) & CAP_CPUS))
    log(f"core {core} affinity {aff[:4]}.. ({len(aff)} CPUs, cap excluded {not (set(aff) & CAP_CPUS)}); cgroup {CG_STAT}")
    try:
        if a.cpu:
            cpu_worker(a, log, rec)
        else:
            device_worker(a, log, rec)
    except BaseException as e:  # noqa: BLE001 - recorded; this rank ends (its peers are stopped by the launcher)
        import traceback

        rec("error", err=f"{type(e).__name__}: {e}"[:2000], tb=traceback.format_exc()[-4000:])
        log(f"ERROR {type(e).__name__}: {e}")
        sys.stdout.flush()
        os._exit(3)
    dist.all_reduce(torch.zeros(1))
    rec("done")
    log("done")
    sys.stdout.flush()
    os._exit(0)


def device_worker(a, log, rec) -> None:
    from merlin.serving.glm5_flash.bench.pd_loopback import hold_export
    from merlin.serving.glm5_flash.neuron.engine import engine as E
    from merlin.serving.glm5_flash.neuron.ops import dsa
    from merlin.serving.glm5_flash.reference.weights import Checkpoint
    from merlin.serving.glm5_flash.service import pd_xfer, selftest
    from merlin.serving.glm5_flash.service import settings as S
    from merlin.serving.glm5_flash.service import worker as W

    install_compile_recorder(rec, log)
    ecfg = S.engine_config()
    assert S.profile().name == PROFILE and ecfg.pd_prefill and ecfg.world == a.world, (S.profile().name, ecfg)
    assert not S.profile().union_debug and not selftest.union_debug_on()
    t = {"start": time.time()}
    log(f"building engine (rank {a.rank} of {ecfg.world}, arena {ecfg.arena_tokens // 2048} pages)")
    eng = W.build_engine(ecfg, a.rank, ecfg.world, log)
    t["engine"] = time.time()

    def progress(r):
        rec("case", name=r["name"], test=r["test"], value=r["rel_err"], ok=r["ok"], seconds=r["seconds"],
            t_end=round(time.time(), 3))

    st = selftest.run_engine(eng, a.rank, ecfg.world, log, progress, stub=False, release=W._release_quiet)
    t["selftest"] = time.time()
    rec("selftest", n=len(st), seconds=round(t["selftest"] - t["engine"], 1), engine_s=round(t["engine"] - t["start"], 1),
        union=list(selftest.UNION_STRICT_LOG))
    W._release(log, "self-test")
    if a.launch == 2:  # the warm launch: the startup self-tests' times only
        return
    eng.alloc_pools()
    pd_warm = pd_xfer.warm(eng, ecfg, a.rank, log, keep_staging=False)  # (the P pool's, before the warm-up)
    t["pd_warm"] = time.time()
    warmed, timing = W.warmup(eng, ecfg, None, log)
    t["warmup"] = time.time()
    W._release_quiet()
    det = selftest.run_determinism(eng, ecfg, a.rank, log, None, combine=W.replica_failures, gather=W.replica_gather,
                                   stub=False, fb=W.pipeline_launcher(eng))
    W._release(log, "warm-up")
    free = W.free_hbm_probe(eng, log)
    held, finish = hold_export(eng, ecfg, a.rank)
    free_held = W.free_hbm_probe(eng, log) if held is not None else None
    finish()
    t["hbm"] = time.time()
    rec("hbm", free_gib=free, free_held_gib=free_held, held=held, pd_warm=dict(ok=(pd_warm or {}).get("ok")),
        determinism=det, seconds={k: round(v - t["start"], 1) for k, v in t.items()})
    log(f"P startup done: free HBM {free} GiB, with a held export {free_held} GiB")
    # the extras on the engine's own layer-3 DSA weights and the TP group's collectives (device_cases' setup)
    import torch

    ck = Checkpoint(eng.cfg.model_dir)
    ctx = dict(w=eng.w[selftest.LAYER]["attn"], w_cpu=dsa.shard_dsa(ck, selftest.LAYER, eng.tp_rank, eng.tp),
               dev=eng.dev, ag=E._tp_gather, rs=E._tp_rs, compile_fn=None, tp=eng.tp, tp_rank=eng.tp_rank,
               world_gather=None, own_rows=lambda T, C: eng._own_rows(T, C).cpu().tolist())
    from merlin.serving.glm5_flash.neuron import runtime as rt

    ctx["compile_fn"] = rt.compile
    ctx["gather"], ctx["total"] = selftest.t512_union_cpu_colls(E._GROUPS["tp"], eng.tp)
    assert eng.tp == ecfg.arena_cp == 8 and torch.distributed.get_world_size() == a.world
    served = list({**selftest.union_t_cases(ecfg, eng.tp), **selftest.union_seg_cases(ecfg, eng.tp)})
    colo = list(selftest.union_t_cases(S.engine_config(prof=S.PROFILES[COLO]), eng.tp))
    shapes = [(n, True) for n in served] + [(n, False) for n in colo if n not in served]
    rec("shapes", served=served, colo=colo)
    Extras(a, log, rec, ctx).run_all(shapes, a.deadline)


def cpu_worker(a, log, rec) -> None:
    """--cpu: the extras on 8 CPU ranks (gloo collectives, the emulated device front, the reference union kernel)."""
    import torch
    import torch.distributed as dist

    from merlin.serving.glm5_flash.neuron.ops import dsa
    from merlin.serving.glm5_flash.neuron.tests import test_dsa_cp as TC
    from merlin.serving.glm5_flash.service import selftest

    torch.set_num_threads(1)
    tp = a.world
    dsa.ARENA_CP = tp
    dsa.CP_SEG_FROM_TOKENS, dsa.CP_SEG_TOKENS = 32768, dsa.stripe(tp)
    dsa.PREFILL_UNION_MIN_C, dsa.PREFILL_FRONT_LONG, dsa.PREFILL_FRONT_LONG_MIN_C = 0, True, 0
    dsa._PREFILL_FRONT_LONG_OVERRIDE = lambda *x, **k: None  # (a kernel: the emulated front below)
    dsa.prefill_front_long = TC._device_front(CPU_EPS, 11)
    dsa.use_arena_union_t_kernel(TC._union_t_ref_kernel)
    dsa.use_compact(dsa.compact_reference)
    dsa.use_arena_prefill_kernel(TC._prefill_ref_kernel)

    def ag(t):
        t = t.contiguous()
        v = t.view(torch.int32) if t.element_size() == 2 and t.shape[-1] % 2 == 0 else t
        parts = [torch.empty_like(v) for _ in range(tp)]
        dist.all_gather(parts, v)
        return torch.cat(parts, 0).view(t.dtype)

    def rs(t):
        s = t.contiguous().float().clone()
        dist.all_reduce(s)
        n = s.shape[0] // tp
        return s[a.rank * n:(a.rank + 1) * n].to(t.dtype).contiguous()

    gather, total = selftest.t512_union_cpu_colls(None, tp)
    w = TC._weights(64 // tp, a.rank)
    ctx = dict(w=w, w_cpu=w, dev=torch.device("cpu"), ag=ag, rs=rs, compile_fn=lambda f: f, tp=tp, tp_rank=a.rank,
               world_gather=None, own_rows=lambda T, C: dsa.split_rows(T, tp, a.rank), gather=gather, total=total)
    rec("shapes", served=list(CPU_SHAPES)[:2], colo=list(CPU_SHAPES)[2:])
    rec("selftest", n=0, seconds=0.0, engine_s=0.0, union=[])
    Extras(a, log, rec, ctx).run_all([(n, i < 2) for i, n in enumerate(CPU_SHAPES)], a.deadline)


# -------------------------------------------------------------------------------------------------------- launcher


def rank_env(a, r: int, core: int, master: int, comm: int) -> dict:
    env = dict(os.environ)
    env["GLM_PROFILE"] = PROFILE
    env["NEURON_RT_DISABLE_EXECUTION_BARRIER"] = "1"
    env["NEURON_RT_EXEC_TIMEOUT"] = str(EXEC_TIMEOUT_S)
    env.setdefault("TORCH_NEURONX_NEFF_CACHE_LOCK_TIMEOUT", "3600")
    env.setdefault("NEURON_LIBTORCH_COMPILATION_TIMEOUT", "7200")
    env.setdefault("NEURON_RT_XU_COMPUTE_MAX_QUEUED_REQUESTS", "256")
    env.setdefault("OMP_NUM_THREADS", "1" if a.cpu else "4")
    env["GLM_FREE_HBM_PROBE"] = "1"
    env.pop("NEURON_RT_ENABLE_DGE_NOTIFICATIONS", None)  # (never: it leaks device memory per core)
    env.update(NEURON_RT_NUM_CORES="1", NEURON_RT_VISIBLE_CORES=str(core), LOCAL_RANK=str(r), LOCAL_WORLD_SIZE=str(a.world),
               RANK=str(r), WORLD_SIZE=str(a.world), MASTER_ADDR="127.0.0.1", MASTER_PORT=str(master),
               NEURON_RT_ROOT_COMM_ID=f"127.0.0.1:{comm}", PYTHONUNBUFFERED="1",
               PYTHONPATH=os.pathsep.join(filter(None, (ROOT, os.environ.get("PYTHONPATH")))))
    if a.cpu:
        env["GLM_RANK_THREADS"] = "1"
        env.pop("NEURON_RT_VISIBLE_CORES", None)
    return env


class Sampler(threading.Thread):
    """1 s samples of the host's busy CPU time and this job's cgroup usage (outside load = their difference)."""

    def __init__(self, path: Path):
        super().__init__(daemon=True)
        self.path, self.samples, self.stop = path, [], threading.Event()
        self.hz = os.sysconf("SC_CLK_TCK")

    def run(self):
        with open(self.path, "a", buffering=1) as fh:
            while not self.stop.is_set():
                h, c = _proc_stat()
                s = dict(t=round(time.time(), 3), host_s=h / self.hz, cap_s=c / self.hz, job_s=_cgroup_usage_s())
                self.samples.append(s)
                fh.write(json.dumps(s) + "\n")
                self.stop.wait(1.0)


def launch(a, out: Path, L: int, hard_end: float) -> dict:
    """Launch L: a.replicas worlds of a.world ranks at once (world k on cores k world ..), until every rank exits,
    a world stalls (no log growth: a.selftest_stall_s until its rank 0 logged its self-tests' verdict, a.stall_s
    after), a rank of a world exited non-zero 120 s ago (its world is stopped), or hard_end."""
    allc = list(range(a.world * a.replicas)) if a.cpu else _cores(a.world * a.replicas)
    worlds = []
    for k in range(a.replicas):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            master = s.getsockname()[1]
        comm = COMM_BASE + 10 * L + k
        procs, logs = [], []
        for r in range(a.world):
            core = allc[k * a.world + r]
            wd = tempfile.mkdtemp(prefix=f"usp_L{L}_r{k}_{r}_")  # (neuronx-cc writes its log in its cwd)
            lp = out / f"r{k}_{r:02d}.log"
            fh = open(lp, "ab")
            fh.write(f"\n==== launch {L} replica {k} rank {r} core {core} ====\n".encode())
            fh.flush()
            argv = [sys.executable, "-m", MOD, "--worker", "--out", str(out), "--launch", str(L), "--replica", str(k),
                    "--rank", str(r), "--world", str(a.world), "--port", str(master), "--calls", str(a.calls),
                    "--deadline", str(a.deadline)] + (["--cpu"] if a.cpu else [])
            procs.append(subprocess.Popen(argv, env=rank_env(a, r, core, master, comm), cwd=wd,
                                          stdin=subprocess.DEVNULL, stdout=fh, stderr=subprocess.STDOUT))
            fh.close()
            logs.append(lp)
        worlds.append(dict(k=k, procs=procs, logs=logs, cores=[allc[k * a.world + r] for r in range(a.world)],
                           comm=comm, master=master, stopped=None, last=time.time(), sizes=None, failed_at=None,
                           verdict_seen=False))
        print(f"[{time.time() - T0:8.1f}s] launch {L} replica {k}: {a.world} ranks on cores "
              f"{worlds[-1]['cores'][0]}-{worlds[-1]['cores'][-1]} (gloo {master}, root comm {comm})", flush=True)
    t0 = time.time()
    while any(p.poll() is None for wd in worlds for p in wd["procs"]):
        time.sleep(2 if a.cpu else 5)
        for wd in worlds:
            if wd["stopped"] or all(p.poll() is not None for p in wd["procs"]):
                continue
            sz = [lp.stat().st_size if lp.exists() else 0 for lp in wd["logs"]]
            if sz != wd["sizes"]:
                wd["sizes"], wd["last"] = sz, time.time()
            if not wd["verdict_seen"]:
                try:
                    wd["verdict_seen"] = "SELFTEST all " in wd["logs"][0].read_text(errors="replace")[-200000:]
                except OSError:
                    pass
            bad = [r for r, p in enumerate(wd["procs"]) if p.poll() not in (None, 0)]
            if bad and wd["failed_at"] is None:
                wd["failed_at"] = time.time()
                print(f"[{time.time() - T0:8.1f}s] launch {L} replica {wd['k']}: rank(s) {bad} exited "
                      f"{[wd['procs'][r].poll() for r in bad]}", flush=True)
            limit = a.stall_s if wd["verdict_seen"] else a.selftest_stall_s
            if wd["failed_at"] is not None and time.time() - wd["failed_at"] > 120:
                wd["stopped"] = f"rank(s) {bad} exited non-zero"
            elif time.time() - wd["last"] > limit:
                wd["stopped"] = f"stall: no rank printed for {limit:.0f} s"
            elif time.time() > hard_end:
                wd["stopped"] = "timeout"
            if wd["stopped"]:
                for p in wd["procs"]:
                    if p.poll() is None:
                        p.kill()
                print(f"[{time.time() - T0:8.1f}s] launch {L} replica {wd['k']}: STOPPED ({wd['stopped']})", flush=True)
    res = []
    for wd in worlds:
        rc = [p.wait() for p in wd["procs"]]
        res.append(dict(replica=wd["k"], rc=rc, stopped=wd["stopped"], cores=wd["cores"], comm=wd["comm"]))
    print(f"[{time.time() - T0:8.1f}s] launch {L} ended in {time.time() - t0:.0f} s: "
          f"{[(x['replica'], sorted(set(x['rc'])), x['stopped']) for x in res]}", flush=True)
    return dict(launch=L, seconds=round(time.time() - t0, 1), worlds=res)


def copy_memtables(out: Path, cap_bytes: int = 4 << 20) -> list[str]:
    """The runtime's full memory tables (/tmp/neuron_mem_table_device_<d>_nc_<c>.log, one per rank that hit the
    free-HBM probe's refusal) into DIR/memtables (the allocation CSVs stay: the job keeps <= 256 MiB of outputs)."""
    d = out / "memtables"
    d.mkdir(exist_ok=True)
    got = []
    for f in sorted({x for dd in ("/tmp", tempfile.gettempdir())
                     for x in glob.glob(os.path.join(dd, "neuron_mem_table_device_*.log"))}):
        try:
            if os.path.getsize(f) <= cap_bytes:
                shutil.copy2(f, d / os.path.basename(f))
                got.append(os.path.basename(f))
        except OSError:
            pass
    return got


# ------------------------------------------------------------------------------------------------------- the report


def aggregate(a, out: Path, runs: list, samples: list, health0: dict, health1: dict, head: str) -> dict:
    recs = {}
    for f in sorted(out.glob("r*_*.jsonl")):
        k, r = f.stem[1:].split("_")
        recs[(int(k), int(r))] = read_jsonl(f)

    def of(kind, launch=None):
        return [(key, x) for key, rr in recs.items() for x in rr if x["k"] == kind and
                (launch is None or x.get("launch") == launch)]

    res = dict(plan=30, head=head, replicas=a.replicas, world=a.world, calls=a.calls, cpu=a.cpu, runs=runs,
               health_before=health0, health_after=health1, health_unchanged=health0 == health1)
    lines, go, kill = [], {}, {}

    def put(key, ok, text):
        go[key] = ok
        lines.append(f"GO {key}: {'PASS' if ok else 'FAIL' if ok is False else 'NOT EVALUATED'} - {text}")

    # 1. the startup self-test's strict union cases (launch 1, every rank of every replica)
    st = {}
    for (k, r), x in of("selftest", 1):
        for u in x.get("union") or []:
            st.setdefault(u["name"], {})[(k, r)] = u
    res["startup_union"] = {n: {f"{k}.{r}": dict(value=u["value"], exact=u["exact"], finite=u["finite"],
                                                 y_max=max(u["y"].values()) if u["y"] else None, scores=u["scores"],
                                                 latent=u["latent"], post_equal=u["post_equal"],
                                                 xg=u["cross_group"]["ok"], seconds=u["seconds"])
                                for (k, r), u in sorted(v.items())} for n, v in st.items()}
    # the extras' strict references (both seeds), the colocated cases
    refs = {}
    for (k, r), x in of("ref", 1):
        refs.setdefault(x["name"], {})[(k, r, x["s"])] = x
    cases = {}
    for (k, r), x in of("case", 1):
        if x.get("strict") is not None:  # (the extras' colocated startup cases; run_engine's progress has none)
            cases.setdefault(x["name"], {})[(k, r)] = x["strict"]
    shapes = sorted(set(st) | set(refs) | set(cases), key=lambda n: (n not in st, n))
    n_ranks = a.world * a.replicas
    per_shape = {}
    for n in shapes:
        allv = [u for u in st.get(n, {}).values()] + [u for u in cases.get(n, {}).values()] + \
               [x for x in refs.get(n, {}).values()]
        ranks = {(k, r) for (k, r) in st.get(n, {})} | {(k, r) for (k, r) in cases.get(n, {})} | \
                {(k, r) for (k, r, _) in refs.get(n, {})}
        ymax = max((max(u["y"].values()) for u in allv if u.get("y")), default=None)
        per_shape[n] = dict(ranks=len(ranks), evals=len(allv), exact=all(u["exact"] for u in allv),
                            finite=all(u["finite"] for u in allv), y_max=ymax,
                            value_max=max((u["value"] for u in allv), default=None),
                            post_equal=all(u["post_equal"] for u in allv),
                            xg=all((u.get("cross_group") or {}).get("ok", False) for u in allv))
    res["per_shape"] = per_shape
    from merlin.serving.glm5_flash.service import selftest as ST

    ok1 = bool(per_shape) and all(v["exact"] and v["finite"] and v["y_max"] is not None and v["y_max"] <= ST.TOL
                                  and v["ranks"] == n_ranks for v in per_shape.values()) and len(per_shape) >= 4
    put("exact_and_y_within_tol", ok1, "; ".join(f"{n}: {v['ranks']} ranks, {v['evals']} checks, exact {v['exact']}, "
                                                  f"finite {v['finite']}, y rel max {v['y_max']}, value max "
                                                  f"{v['value_max']}" for n, v in per_shape.items()))
    # 2. j40's values at the two served shapes, per TP position (the startup cases)
    repro = {}
    for n, j40y, j40v in (("dsa_union_t_t2048_c262144", J40_UNION_T_Y, J40_UNION_T_VALUE),
                          ("dsa_union_seg_t2048_c1048576", J40_UNION_SEG_Y, J40_UNION_SEG_VALUE)):
        by_pos = {}
        for (k, r), u in st.get(n, {}).items():
            by_pos.setdefault(r % 8, []).append((max(u["y"].values()), u["check_value"]))
        rows = {}
        for p in range(8):
            got = by_pos.get(p, [])
            ys = sorted({sig4(y) for y, _ in got})
            vs = sorted({sig4(v) for _, v in got})
            rows[p] = dict(y=ys, value=vs, j40_y=sig4(j40y[p]), j40_value=sig4(j40v[p]),
                           y_equal=ys == [sig4(j40y[p])], value_equal=vs == [sig4(j40v[p])])
        repro[n] = rows
    res["j40_repro"] = repro
    t_rows = repro["dsa_union_t_t2048_c262144"]
    s_rows = repro["dsa_union_seg_t2048_c1048576"]
    allv_served = [u for n in ("dsa_union_t_t2048_c262144", "dsa_union_seg_t2048_c1048576")
                   for u in st.get(n, {}).values()]
    ok2 = (all(x["y_equal"] for x in t_rows.values())
           and all(x["y"] and all(float(y) <= GO_SEG_Y_MAX for y in x["y"]) for x in s_rows.values())
           and bool(allv_served) and all(u["check_value"] <= GO_VALUE_MAX for u in allv_served))
    put("j40_values", ok2, "union_t y max by TP position " + str({p: x["y"] for p, x in t_rows.items()})
        + f" (j40 {[sig4(v) for v in J40_UNION_T_Y]}); union_seg " + str({p: x["y"] for p, x in s_rows.items()})
        + f" (<= {GO_SEG_Y_MAX:g}; j40 {[sig4(v) for v in J40_UNION_SEG_Y]}); values max "
        + str(max((u["check_value"] for u in allv_served), default=None)) + f" (<= {GO_VALUE_MAX:g}); union_seg "
        + f"values equal j40's per position {all(x['value_equal'] for x in s_rows.values())}, union_t "
        + f"{all(x['value_equal'] for x in t_rows.values())}")
    # 3. cross-group digests: every strict check's own (its replica's 4 groups) and across the replicas (8 groups)
    xrep = {}
    for n, v in refs.items():
        for s in (0, 1):
            bad = []
            for p in range(8):
                ds = {(x["dig"]["y"], x["dig"]["front"], x["dig"]["post"]) for (k, r, s_), x in v.items()
                      if s_ == s and r % 8 == p}
                if len(ds) != 1:
                    bad.append(p)
            xrep[f"{n} X{s + 1}"] = bad
    stx = {}
    for n, v in st.items():
        stx[n] = [p for p in range(8) if len({u["digest"] for (k, r), u in v.items() if r % 8 == p}) != 1]
    res["cross_replica"] = dict(extras=xrep, startup=stx)
    ok3 = all(v["xg"] for v in per_shape.values()) and not any(xrep.values()) and not any(stx.values())
    put("cross_group", ok3, f"every strict check's digests agree in its replica {all(v['xg'] for v in per_shape.values())}; "
        f"across the {a.replicas} replicas ({a.replicas * 4} groups) by TP position: startup positions off {stx}, "
        f"extras {xrep}")
    # 4. stress
    stress, events = {}, []
    for (k, r), x in of("stress", 1):
        s = stress.setdefault(x["name"], dict(ranks=0, calls=0, events=0, served_ms=[], front_ms=[]))
        s["ranks"] += 1
        s["calls"] += x["calls"]
        s["events"] += x["events"]
        s["served_ms"].append(x["served_med_ms"])
        s["front_ms"].append(x["front_med_ms"])
    for (k, r), x in of("event", 1):
        events.append(dict(replica=k, rank=r, **{q: x.get(q) for q in ("type", "name", "graph", "call", "s", "err")}))
    for (k, r), x in of("error", 1):
        events.append(dict(replica=k, rank=r, type="error", err=x.get("err")))
    res["stress"] = {n: dict(v, served_med_ms=statistics.median([m for m in v["served_ms"] if m is not None] or [0]),
                             front_med_ms=statistics.median([m for m in v["front_ms"] if m is not None] or [0]),
                             served_ms=None, front_ms=None) for n, v in stress.items()}
    res["events"] = events[:200]
    ok4 = len(stress) >= 4 and all(v["calls"] >= 2048 for v in stress.values()) and not events
    put("stress", ok4, "; ".join(f"{n}: {v['ranks']} ranks x calls = {v['calls']} rank-calls per graph, events "
                                  f"{v['events']}" for n, v in stress.items()) + f"; events {events[:5]}")
    # 5. controls
    ctl = {}
    for (k, r), x in of("controls", 1):
        ctl.setdefault(x["name"], {})[(k, r)] = x
    res["controls"] = {n: dict(ranks=len(v), i_over_tol=sorted({x["i"]["over_tol"] for x in v.values()}),
                               i_rows=sorted({x["i"]["rows"] for x in v.values()}),
                               ii_strict_fail=all(not x["ii"]["strict_value"] <= ST.TOL for x in v.values()),
                               ii_gate_pass=all(x["ii"]["gate_value"] <= ST.TOL for x in v.values()))
                       for n, v in ctl.items()}
    served_names = [n for n in ("dsa_union_t_t2048_c262144", "dsa_union_seg_t2048_c1048576") if n in ctl]
    ok5 = len(served_names) == 2 and all(
        all(x["i"]["over_tol"] >= GO_CTRL_I_ROWS and x["i"]["rows"] == 32 and not x["ii"]["strict_value"] <= ST.TOL
            and x["ii"]["gate_value"] <= ST.TOL for x in ctl[n].values()) and len(ctl[n]) == n_ranks
        for n in served_names)
    put("controls", ok5, "; ".join(f"{n}: (i) rows past TOL {v['i_over_tol']} of {v['i_rows']}, (ii) strict fails "
                                    f"everywhere {v['ii_strict_fail']}, plan 15's gate passes everywhere "
                                    f"{v['ii_gate_pass']}" for n, v in res["controls"].items()))
    # 6. debug=0 vs debug=1 masks
    d0 = {}
    for (k, r), x in of("debug0", 1):
        d0.setdefault(x["name"], []).append(x["equal"])
    res["debug0"] = {n: dict(ranks=len(v), equal=all(v)) for n, v in d0.items()}
    ok6 = len(d0) == 2 and all(len(v) == n_ranks and all(v) for v in d0.values())
    put("debug0_masks", ok6, str(res["debug0"]))
    # 7. HBM: free HBM per rank and the runtime's memory table (shared scratchpad, the front-only NEFFs' rows)
    hbm = {(k, r): x for (k, r), x in of("hbm", 1)}
    free = [x["free_gib"] for x in hbm.values() if x.get("free_gib") is not None]
    held = [x["free_held_gib"] for x in hbm.values() if x.get("free_held_gib") is not None]
    core_of = {(w_["replica"], r): c for run in runs if run["launch"] == 1 for w_ in run["worlds"]
               for r, c in enumerate(w_["cores"])}
    tables = {}  # core -> the runtime's table (the last one each rank's free-HBM probe printed)
    for f in sorted((out / "memtables").glob("neuron_mem_table_device_*_nc_*.log")):
        m = re.search(r"device_(\d+)_nc_(\d+)", f.name)
        tables[int(m.group(1)) * 4 + int(m.group(2)) // 2] = parse_mem_table(f.read_text(errors="replace"))
    # the union regions' NEFFs loaded before each rank's free-HBM probe (the startup self-test's), by label: their
    # table rows by the runtime's name mapping when it names them, else by load order (NEFF id 1001 + the executor's
    # index), checked against the served 1M region's known need (1.319 GB: j40, j60)
    per_rank, shared, front_scratch, totals, check_1m, how = {}, [], [], [], [], set()
    for (k, r), hx in hbm.items():
        tb = tables.get(core_of.get((k, r)))
        if tb is None:
            continue
        shared += [x["shared_scratch"] for x in tb["hbm"] if x["shared_scratch"] is not None]
        info = {}
        for key, x in of("neff", 1):
            if key != (k, r) or x["t"] > hx["t"]:
                continue
            stems = [os.path.basename(str(p)).split(".")[0] for p in (x.get("neffs") or {}).values() if p]
            marks = [s[:16] for s in stems] + [c[:16] for c in x.get("cache_keys") or []]
            named = [i for i, nm in tb["names"].items() if any(mk and mk in nm for mk in marks)]
            ids = named or [1001 + i for i in x.get("load_index") or []]
            how.add("name" if named else "load order")
            info[x["label"]] = {i: tb["neffs"].get(i) for i in ids}
        per_rank[f"{k}.{r}"] = {lb: {i: None if v is None else dict(total_mb=round((v["total"] or 0) / 1e6, 3),
                                                                    need_gb=round((v["shared_scratch_need"] or 0) / 1e9,
                                                                                  3))
                                     for i, v in rows.items()} for lb, rows in info.items()}
        fr = [v for lb, rows in info.items() if lb.startswith("front_c") for v in rows.values()]
        if fr and all(v is not None for v in fr):
            totals.append(sum(v["total"] or 0 for v in fr))
            front_scratch += [v["shared_scratch_need"] or 0 for v in fr]
        check_1m += [v["shared_scratch_need"] for v in (info.get("served_c1048576") or {}).values() if v]
    res["hbm"] = dict(free_min_gib=min(free) if free else None, free_held_min_gib=min(held) if held else None,
                      free_by_rank={f"{k}.{r}": x.get("free_gib") for (k, r), x in sorted(hbm.items())},
                      free_held_by_rank={f"{k}.{r}": x.get("free_held_gib") for (k, r), x in sorted(hbm.items())},
                      tables=len(tables), shared_scratch_gb=sorted({round(v / 1e9, 3) for v in shared}),
                      rows_by=sorted(how), union_rows=per_rank,
                      served_1m_need_gb=sorted({round(v / 1e9, 3) for v in check_1m}),
                      front_total_mb_max=round(max(totals) / 1e6, 3) if totals else None, front_ranks=len(totals),
                      front_scratch_need_gb=sorted({round(v / 1e9, 3) for v in front_scratch}))
    h = res["hbm"]
    fmin = h["free_held_min_gib"] if h["free_held_min_gib"] is not None else h["free_min_gib"]
    rows_ok = bool(h["served_1m_need_gb"]) and all(1.30 <= v <= 1.34 for v in h["served_1m_need_gb"]) \
        and h["front_ranks"] == n_ranks
    parts = [fmin is not None and fmin >= GO_FREE_GIB, h["shared_scratch_gb"] == [GO_SHARED_SCRATCH_GB],
             None if not rows_ok else h["front_total_mb_max"] <= GO_FRONT_NEFF_MB]
    ok7 = False if False in parts else None if None in parts else True
    put("hbm", ok7,
        f"min free {h['free_min_gib']} GiB, with a held export {h['free_held_min_gib']} GiB (>= {GO_FREE_GIB}; j60 "
        f"3.453 / 3.391); shared scratchpad {h['shared_scratch_gb']} GB over {h['tables']} tables (== "
        f"{GO_SHARED_SCRATCH_GB}); front-only NEFFs per rank max {h['front_total_mb_max']} MB over "
        f"{h['front_ranks']} ranks (<= {GO_FRONT_NEFF_MB}), their scratchpad need {h['front_scratch_need_gb']} GB; "
        f"rows by {h['rows_by']}, the served 1M region's row need {h['served_1m_need_gb']} GB (1.319 expected)")
    # 8. times: the added cold time at the two served shapes (launch 1), the warm cases (launch 2)
    cold = {}
    for n in ("dsa_union_t_t2048_c262144", "dsa_union_seg_t2048_c1048576"):
        us = list(st.get(n, {}).values())
        if us:
            added = [u["seconds"].get("front_only", 0) + u["seconds"].get("check", 0) for u in us]
            fo = [u["seconds"].get("front_only", 0) for u in us]
            sv = [u["seconds"].get("served", 0) for u in us]
            cold[n] = dict(added_max_s=round(max(added), 1), front_only_max_s=round(max(fo), 1),
                           served_max_s=round(max(sv), 1))
    case_t = {}
    for L in (1, 2):
        for (k, r), x in of("case", L):
            if x.get("test") in ("dsa_union_t", "dsa_union_seg") and x.get("t_end"):
                case_t.setdefault((L, x["name"]), []).append((x["seconds"], x["t_end"]))
    windows = {}
    for (L, n), v in case_t.items():
        t1 = max(te for _, te in v)
        t0_ = min(te - s for s, te in v)
        windows[f"L{L} {n}"] = dict(seconds_max=round(max(s for s, _ in v), 1), seconds_min=round(min(s for s, _ in v), 1),
                                    outside_pct=outside_pct(samples, t0_, t1))
    res["times"] = dict(cold=cold, windows=windows)
    quiet = all((w_.get("outside_pct") is not None and w_["outside_pct"] <= QUIET_OUTSIDE_PCT)
                for k_, w_ in windows.items() if k_.startswith("L1") and any(n in k_ for n in cold))
    tot = sum(v["added_max_s"] for v in cold.values()) if len(cold) == 2 else None
    ok8a = None if tot is None or not quiet else tot <= GO_ADDED_COLD_S
    warm = {test_of(n): w_ for n, w_ in ((k_.split(" ", 1)[1], w_) for k_, w_ in windows.items() if k_.startswith("L2"))
            if n in REF_NEFF}
    wq = all(w_.get("outside_pct") is not None and w_["outside_pct"] <= QUIET_OUTSIDE_PCT for w_ in warm.values())
    ok8b = None if len(warm) < 2 or not wq else all(warm[t_]["seconds_max"] <= GO_WARM_S[t_] for t_ in warm)
    put("cold_time", ok8a, f"added cold time over both served shapes {tot} s (<= {GO_ADDED_COLD_S:g}; per shape {cold}; "
        f"outside load in the windows {[(k_, w_['outside_pct']) for k_, w_ in windows.items() if k_.startswith('L1')]} %,"
        f" evaluated only <= {QUIET_OUTSIDE_PCT:g})")
    warm_st = {}
    for (k, r), x in of("selftest", 2):
        for u in x.get("union") or []:
            warm_st.setdefault(u["name"], []).append(u["value"])
    res["warm_union"] = {n: dict(ranks=len(v), value_max=max(v), all_within_tol=all(x_ <= ST.TOL for x_ in v))
                         for n, v in warm_st.items()}
    put("warm_time", ok8b, f"warm per-case seconds {({t_: w_['seconds_max'] for t_, w_ in warm.items()})} (<= "
        f"{GO_WARM_S}; outside {[(t_, w_['outside_pct']) for t_, w_ in warm.items()]} %); the warm launch's strict "
        f"cases {res['warm_union']}")
    # the served union NEFFs against j47's (as j57): instruction streams
    d = neff_cache_dir()
    neffs = {}
    for (k, r), x in of("neff", 1):
        for ck, path in (x.get("neffs") or {}).items():
            if path:
                neffs.setdefault(x["label"], set()).add(os.path.basename(str(path)))
    res["neffs"] = {lb: sorted(v) for lb, v in neffs.items()}
    cmp_ = {}
    for n, key in REF_NEFF.items():
        T, C = shape_of(n)
        lb = f"served_c{C}"
        mine = sorted(neffs.get(lb, ()))
        ref = find_neff(d, key)
        rows = []
        for fname in mine:
            p = find_neff(d, fname.split(".")[0]) if d else None
            try:
                c = neff_compare(p, ref) if p and ref else dict(error=f"missing: {p} / {ref}")
            except Exception as e:  # noqa: BLE001
                c = dict(error=f"{type(e).__name__}: {e}")
            rows.append(dict(neff=fname, sha256=sha256_file(p) if p else None, **c))
        cmp_[n] = dict(ref=key, ref_sha256=sha256_file(ref) if ref else None, mine=rows)
    res["served_neff_vs_j47"] = cmp_
    # KILL lines
    rows_past = any(v["y_max"] is not None and v["y_max"] > ST.TOL for v in per_shape.values())
    kill["rows_past_tol_not_j40"] = rows_past and ok3 and not ok2
    kill["nrt_or_nondeterminism_front"] = any(e.get("type") == "nrt" or (e.get("type") == "mismatch" and
                                                                          e.get("graph") == "front") for e in events)
    kill["front_scratch_over"] = any(v > KILL_FRONT_SCRATCH_GB * 1e9 for v in front_scratch)
    for key, v in kill.items():
        lines.append(f"KILL {key}: {'TRIGGERED' if v else 'no'}")
    res.update(go=go, kill=kill, table=lines)
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=os.environ.get("VIBESYS_ARTIFACTS_DIR") or ".")
    ap.add_argument("--replicas", type=int, default=2)
    ap.add_argument("--calls", type=int, default=32)
    ap.add_argument("--timeout-s", type=float, default=6900.0)
    ap.add_argument("--warm-reserve-s", type=float, default=1200.0)
    ap.add_argument("--selftest-stall-s", type=float, default=1800.0)
    ap.add_argument("--stall-s", type=float, default=1500.0)
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--no-warm", action="store_true")
    ap.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--launch", type=int, default=1, help=argparse.SUPPRESS)
    ap.add_argument("--replica", type=int, default=0, help=argparse.SUPPRESS)
    ap.add_argument("--rank", type=int, default=0, help=argparse.SUPPRESS)
    ap.add_argument("--world", type=int, default=0, help=argparse.SUPPRESS)
    ap.add_argument("--port", type=int, default=0, help=argparse.SUPPRESS)
    ap.add_argument("--deadline", type=float, default=0.0, help=argparse.SUPPRESS)
    a = ap.parse_args()
    a.world = a.world or (8 if a.cpu else WORLD)
    if a.worker:
        rank_worker(a)
        return
    if a.cpu:
        a.replicas = 1
    cpus = pin_off_cap()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    head = os.popen(f"git -C {ROOT} rev-parse HEAD 2>/dev/null").read().strip()
    hard_end = T0 + a.timeout_s
    a.deadline = hard_end - (0 if a.cpu or a.no_warm else a.warm_reserve_s) - 300.0  # the extras stop starting work
    health0 = health_snapshot()
    sampler = Sampler(out / "outside.jsonl")
    sampler.start()
    print(f"[{time.time() - T0:8.1f}s] plan 30 strict union probe: head {head} profile {PROFILE} replicas "
          f"{a.replicas} x {a.world} ranks, cores {os.environ.get('NEURON_RT_VISIBLE_CORES')}, calls {a.calls}; "
          f"launcher on {len(cpus)} CPUs (cap {sorted(CAP_CPUS)} excluded: {not (set(cpus) & CAP_CPUS)}); cgroup "
          f"{CG_STAT}; health {health0}", flush=True)
    runs = [launch(a, out, 1, hard_end)]
    mem = copy_memtables(out)
    print(f"[{time.time() - T0:8.1f}s] memory tables copied: {len(mem)}", flush=True)
    stop = next((w["stopped"] for w in runs[0]["worlds"] if w["stopped"]), None)
    if not stop and not a.cpu and not a.no_warm and hard_end - time.time() > 900:
        runs.append(launch(a, out, 2, hard_end))
        stop = next((w["stopped"] for w in runs[-1]["worlds"] if w["stopped"]), None)
    sampler.stop.set()
    health1 = health_snapshot()
    res = aggregate(a, out, runs, list(sampler.samples), health0, health1, head)
    res["stopped"] = stop
    res["memtables"] = mem
    p = out / "union_strict_probe.json"
    p.write_text(json.dumps(res, indent=1, default=str))
    print(f"RESULT plan 30 strict union probe: head {head}; stopped {stop}; health unchanged "
          f"{res['health_unchanged']}", flush=True)
    for ln in res["table"]:
        print("RESULT", ln, flush=True)
    for n, v in res["served_neff_vs_j47"].items():
        print("RESULT served NEFF", n, "vs j47", v["ref"], [(m["neff"], m.get("instr_equal"), m.get("instr_members"),
                                                           m.get("data_differ"), m.get("error")) for m in v["mine"]],
              flush=True)
    print(f"[{time.time() - T0:8.1f}s] wrote {p} (sha256 {sha256_file(str(p))})", flush=True)
    sys.exit(0 if stop is None else 4)


if __name__ == "__main__":
    main()
