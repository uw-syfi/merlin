"""Real DROID episodes -> serving traces (the RoboLab request contents at every 15 Hz tick).

Source: nvidia/Cosmos3-DROID ``success`` split (BFL's public DROID sample, docs/prepare.md), LeRobot v3:
three AV1 camera streams (360x640) and the parquet table. For each selected episode this writes
``ep_XXXXXX.npz``: ``composite`` uint8 (N, 540, 640, 3) built like the RoboLab Cosmos client (wrist on top,
the exteriors at half resolution below), ``state`` (N, 8) = joint positions + gripper position as stored,
``action`` (N, 8) = the recorded joint-position + gripper commands (ground truth for open-loop error), and
``ep_XXXXXX.json`` with the caption (first of the annotators' alternatives), fps and length.

usage: python -I prepare_traces.py DATA_ROOT OUT_DIR MERLIN_ROOT N_EPISODES
"""
import json
import os
import sys
import time

import av
import numpy as np
import pyarrow.parquet as pq

root, out, serve, n_want = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
sys.path.insert(0, serve)
from merlin.serving.flux3_action.engine.server import compose_views  # noqa: E402

S = root + "/success"
CAMS = ("wrist_image_left", "exterior_image_1_left", "exterior_image_2_left")
eps = pq.read_table(S + "/meta/episodes/chunk-000/file-000.parquet").to_pylist()
data = pq.read_table(S + "/data/chunk-000/file-000.parquet",
                     columns=["episode_index", "frame_index", "observation.state.joint_positions",
                              "observation.state.gripper_position", "action.joint_position",
                              "action.gripper_position"]).to_pydict()
ep_col = np.asarray(data["episode_index"])


def in_file0(e):
    return e["data/file_index"] == 0 and all(
        e[f"videos/observation.image.{c}/file_index"] == 0 and e[f"videos/observation.image.{c}/chunk_index"] == 0
        for c in CAMS)


cands = [e for e in eps if in_file0(e)]
print(f"{len(cands)} episodes have data and all three cameras in file 0", flush=True)
os.makedirs(out, exist_ok=True)
containers = {c: av.open(f"{S}/videos/observation.image.{c}/chunk-000/file-000.mp4") for c in CAMS}


def decode(cam, start_s, n):
    cont = containers[cam]
    stream = cont.streams.video[0]
    cont.seek(int(max(start_s - 1.0, 0) / stream.time_base), stream=stream, backward=True, any_frame=False)
    frames = []
    for frame in cont.decode(stream):
        t = float(frame.pts * stream.time_base)
        if t < start_s - 1e-3:
            continue
        frames.append(frame.to_ndarray(format="rgb24"))
        if len(frames) == n:
            break
    assert len(frames) == n, (cam, start_s, n, len(frames))
    return np.stack(frames)


done = 0
for e in cands:
    if done >= n_want:
        break
    i, n = e["episode_index"], e["length"]
    path = f"{out}/ep_{i:06d}"
    if os.path.exists(path + ".npz"):
        done += 1
        continue
    t0 = time.perf_counter()
    rows = np.flatnonzero(ep_col == i)
    assert len(rows) == n and (np.asarray(data["frame_index"])[rows] == np.arange(n)).all()
    views = [decode(c, e[f"videos/observation.image.{c}/from_timestamp"], n) for c in CAMS]
    comp = np.stack([compose_views(views[0][k], views[1][k], views[2][k]) for k in range(n)])
    pick = lambda key: np.asarray([data[key][r] for r in rows], dtype=np.float32).reshape(n, -1)  # noqa: E731
    state = np.concatenate([pick("observation.state.joint_positions"), pick("observation.state.gripper_position")], 1)
    action = np.concatenate([pick("action.joint_position"), pick("action.gripper_position")], 1)
    np.savez(path + ".npz", composite=comp, state=state, action=action)
    caption = e["tasks"][0].split(" | ")[0].strip()
    json.dump({"episode_index": i, "length": n, "fps": 15, "caption": caption, "captions": e["tasks"][0]},
              open(path + ".json", "w"), indent=1)
    done += 1
    print(f"ep {i}: {n} frames, '{caption}' ({time.perf_counter() - t0:.0f} s)", flush=True)
print("done", done)
