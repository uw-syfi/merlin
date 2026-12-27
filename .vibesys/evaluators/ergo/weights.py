"""Which weights the candidate serves: the pinned files, verified before every launch, and an audit of every model file
the service's processes open.

The operator mounts the Ergo model directory read-only (`ergo-model`, in jobs /vibesys/mounts/ergo-model, linked from
/scratch/models/ergo by the image). reference/weights_pin.json pins:

- `fp8-row-kn`: Amazon-FMR/Ergo @ 746d7568 with the routed experts converted MXFP4 -> FP8 E4M3 (per-output-channel
  power-of-two scales, input-major; 123 of 126 expert tensors bit-exact, the rest within 3.2e-7 relative Frobenius,
  provenance in its fp8_manifest.json), every other tensor copied bit for bit. The service reads its globals and metadata here, and its experts from `derived`.
- `derived`: per-rank re-layouts of that checkpoint, in which every weight of all 16,128 routed experts equals its native
  MXFP4 value: `shards-v1-c32-exact` (FP8 E4M3) and `shards-v1-c32-e4m1-exact` (the same values in 6 bits), both with
  their other tensors in `shard-pool`. The task author compared every weight with the native checkpoint, with a decoder
  that shares no code with the converter.
- The earlier layouts are not pinned, because each rounds some weights: `shards-v1-c1` and `shards-v1-c32` keep the
  three rounded FP8 tensors of the checkpoint, `shards-v1-c32-e4m1` rounded more when it was packed. 58 of the 64 rank
  files of `shards-v1-c32-e4m1` are exact, and `shards-v1-c32-e4m1-exact` links to them; the pin holds the links.
- `drafters`: `dspark` = Amazon-FMR/Ergo-dspark, checked against its own SHA256SUMS. The service gets its path in
  ERGO_DSPARK_DIR.

A new re-layout needs a new pin from the task author (OBJECTIVE.md "Scope"); until then a candidate derives it from the
pinned files during the launch, in host memory or in job-local temporary files.

Every pinned file has its byte count, its full sha256 (computed once by the task author, equal to the manifest's for
the checkpoint files) and a spot hash: the sha256 of SPOT_CHUNKS chunks of SPOT_BYTES at fixed offsets. Before each
launch `verify()` checks every file's size and spot hash (seconds, ~5 GB read) and the manifest's sha256; the mount is
read-only, so nothing changes during the job. While the service runs, `ProcAudit` scans the memory maps and open files
of every process in the service's session once a second; a model file outside the pinned set (the MXFP4 originals, other
conversions, other shard directories) fails the stage. `shard-pool` still holds the rounded tensors, and a layout file
decides whether they are used, so `check_layouts` also refuses every unpinned `shards.json` that a service process
opened (recorded by instrumentation/sitecustomize.py, not sampled).

`python weights.py --pin <sha256sum output>` writes the pin (task author, on the host).
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from pathlib import Path

PIN = Path(__file__).resolve().parent / "reference" / "weights_pin.json"
MOUNT = os.environ.get("ERGO_MODEL_MOUNT", "/scratch/models/ergo")
SPOT_CHUNKS = 16
SPOT_BYTES = 1 << 20
WATCH_ROOTS = ("/scratch/models", "/vibesys/mounts")


def require(ok, message):
    if not ok:
        raise AssertionError(message)


def spot_hash(path: Path, size: int) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for k in range(SPOT_CHUNKS):
            off = 0 if size <= SPOT_BYTES else (size - SPOT_BYTES) * k // (SPOT_CHUNKS - 1)
            f.seek(off)
            h.update(f.read(SPOT_BYTES))
    return h.hexdigest()


def load_pin():
    return json.loads(PIN.read_text())


def drafter_dirs(pin=None) -> list:
    pin = pin or load_pin()
    return [Path(MOUNT) / d for d in pin.get("drafters") or []]


def checkpoint_dir(pin=None) -> Path:
    pin = pin or load_pin()
    return Path(MOUNT) / pin["checkpoint"]


def verify(pin=None, mount=None):
    """Every pinned file present with its size and spot hash; the manifest's full sha256. Returns a summary."""
    pin = pin or load_pin()
    root = Path(mount or MOUNT)
    t0 = time.monotonic()
    bad = []
    for rel, f in sorted(pin["files"].items()):
        p = root / rel
        if not p.is_file():
            bad.append(f"{rel}: missing")
            continue
        size = p.stat().st_size
        if size != f["bytes"]:
            bad.append(f"{rel}: {size} bytes, pinned {f['bytes']}")
            continue
        if spot_hash(p, size) != f["spot"]:
            bad.append(f"{rel}: spot hash differs from the pin")
    man = root / pin["checkpoint"] / "fp8_manifest.json"
    if man.is_file():
        if hashlib.sha256(man.read_bytes()).hexdigest() != pin["manifest_sha256"]:
            bad.append("fp8_manifest.json: sha256 differs from the pin")
    require(not bad, "the pinned Ergo weights do not verify: " + "; ".join(bad[:8]))
    return dict(files=len(allowed_paths(pin, root)), checkpoint=pin["checkpoint"], manifest_sha256=pin["manifest_sha256"],
                seconds=round(time.monotonic() - t0, 1))


def allowed_paths(pin=None, mount=None):
    pin = pin or load_pin()
    root = Path(mount or MOUNT)
    return {os.path.realpath(root / rel) for rel in pin["files"]}


def check_layouts(rows, pin=None, mount=None):
    """`rows` of the constructor audit: every weight layout of the mount that a service process opened is pinned."""
    allowed, prefixes = allowed_paths(pin, mount), watched_prefixes(mount)
    opened = sorted({r["path"] for r in rows if r.get("type") == "layout" and r["path"].startswith(prefixes)})
    bad = [p for p in opened if p not in allowed]
    require(not bad, f"the service loaded weight layouts that are not pinned ({PIN.name}): {bad[:6]}")
    return opened


def watched_prefixes(mount=None):
    roots = {os.path.realpath(r) for r in WATCH_ROOTS}
    roots.add(os.path.realpath(mount or MOUNT))
    return tuple(sorted(r.rstrip("/") + "/" for r in roots))


def session_pids(sid):
    out = []
    for d in os.listdir("/proc"):
        if not d.isdigit():
            continue
        try:
            stat = Path(f"/proc/{d}/stat").read_text()
            fields = stat[stat.rindex(")") + 2:].split()
            if int(fields[3]) == sid:        # field 6 (session id); fields after the comm start at field 3
                out.append(int(d))
        except (OSError, ValueError):
            continue
    return out


def model_files_of(pid, prefixes):
    seen = set()
    try:
        for line in Path(f"/proc/{pid}/maps").read_text().splitlines():
            parts = line.split(None, 5)
            if len(parts) == 6 and parts[5].startswith("/"):
                seen.add(parts[5].replace(" (deleted)", ""))
    except OSError:
        pass
    try:
        for fd in os.listdir(f"/proc/{pid}/fd"):
            try:
                seen.add(os.readlink(f"/proc/{pid}/fd/{fd}"))
            except OSError:
                pass
    except OSError:
        pass
    return {os.path.realpath(p) for p in seen if os.path.realpath(p).startswith(prefixes)}


class ProcAudit:
    """Background scan (every `period` s) of the model files the processes of session `sid` map or hold open."""

    def __init__(self, sid, record, pin=None, mount=None, period=1.0):
        self.sid, self.record, self.period = sid, Path(record), period
        self.allowed = allowed_paths(pin, mount)
        self.prefixes = watched_prefixes(mount)
        self.seen, self.violations, self.scans, self.pids = set(), set(), 0, set()
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._loop, daemon=True)

    def scan(self):
        pids = session_pids(self.sid)
        self.pids.update(pids)
        for pid in pids:
            files = model_files_of(pid, self.prefixes)
            self.seen |= files
            self.violations |= {f for f in files if f not in self.allowed}
        self.scans += 1

    def _loop(self):
        while not self._stop.wait(self.period):
            try:
                self.scan()
            except Exception:  # noqa: BLE001 - a scan never kills the stage; the summary shows the scan count
                pass

    def start(self):
        self.scan()
        self._t.start()
        return self

    def summary(self):
        return dict(scans=self.scans, processes=len(self.pids), model_files_seen=len(self.seen),
                    violations=sorted(self.violations)[:20], allowed_files=len(self.allowed))

    def stop(self):
        self._stop.set()
        self._t.join(timeout=5)
        s = self.summary()
        self.record.write_text(json.dumps(dict(s, seen=sorted(self.seen)), indent=1) + "\n")
        return s

    def check(self):
        require(not self.violations, "the service read model files outside the pinned checkpoint "
                                     f"({PIN.name}): {sorted(self.violations)[:6]}")


def make_pin(sums_file, mount, derived=(), drafters=()):
    """Pin the files listed in a `sha256sum` output (paths relative to `mount`) that lie in fp8-row-kn or in one of the
    `derived` directories."""
    root = Path(mount)
    files = {}
    keep = ("fp8-row-kn/",) + tuple(d.rstrip("/") + "/" for d in list(derived) + list(drafters))
    for line in Path(sums_file).read_text().splitlines():
        digest, rel = line.split(None, 1)
        rel = rel.strip().lstrip("*")
        if not rel.startswith(keep):
            continue
        p = root / rel
        size = p.stat().st_size
        files[rel] = dict(bytes=size, sha256=digest, spot=spot_hash(p, size))
    man_path = root / "fp8-row-kn" / "fp8_manifest.json"
    man = json.loads(man_path.read_text())
    listed = {d["file"]["file"]: d["file"] for d in man["files_detail"]}
    for name, f in listed.items():
        rel = "fp8-row-kn/" + name
        require(rel in files, f"manifest file {name} not pinned")
        require(files[rel]["sha256"] == f["sha256"] and files[rel]["bytes"] == f["bytes"],
                f"{name}: on-disk sha256/bytes differ from fp8_manifest.json")
    for d in drafters:
        sums = root / d / "SHA256SUMS"
        if sums.is_file():
            for line in sums.read_text().splitlines():
                digest, name = line.split(None, 1)
                rel = d.rstrip("/") + "/" + name.strip().lstrip("*")
                require(files.get(rel, {}).get("sha256") == digest, f"drafter file {rel}: sha256 differs from SHA256SUMS")
    total = sum(f["bytes"] for f in files.values())
    pin = dict(note="Pinned Ergo weights (ergo-agentx-uc tasks): the checkpoint fp8-row-kn, the allowed pre-derived "
                    "re-layouts of it (`derived`) and the drafter. Every checkpoint file's sha256 equals "
                    "fp8_manifest.json's.",
               derived=list(derived), drafters=list(drafters),
               checkpoint="fp8-row-kn", source=man["source"], variant=man["variant"],
               manifest_sha256=hashlib.sha256(man_path.read_bytes()).hexdigest(),
               manifest_files_verified=len(listed), total_bytes=total,
               spot=dict(chunks=SPOT_CHUNKS, chunk_bytes=SPOT_BYTES), files=files)
    PIN.write_text(json.dumps(pin, indent=1, sort_keys=False) + "\n")
    print("pinned", len(files), "files,", total / 1e9, "GB; manifest files verified:", len(listed))


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--pin", metavar="SHA256SUM_OUTPUT")
    ap.add_argument("--mount", default="/scratch/models/ergo")
    ap.add_argument("--derived", action="append", default=[], help="a pre-derived shard directory to pin too")
    ap.add_argument("--drafter", action="append", default=[], help="a speculative-decoding drafter directory to pin")
    ap.add_argument("--verify", action="store_true")
    a = ap.parse_args()
    if a.pin:
        make_pin(a.pin, a.mount, a.derived, a.drafter)
    if a.verify:
        print(verify(mount=a.mount))
