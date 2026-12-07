#!/bin/bash
# Public DROID sample BFL's flux-action docs use (docs/prepare.md), pinned revision. No token needed (~760 MB).
set -u
REV=5c11a20accb11497270a5247a7f1e66ad04c956c
OUT=${1:?usage: fetch_droid.sh OUT_DIR}
for f in success/meta/info.json success/meta/tasks.parquet success/meta/episodes/chunk-000/file-000.parquet \
         success/data/chunk-000/file-000.parquet \
         success/videos/observation.image.wrist_image_left/chunk-000/file-000.mp4 \
         success/videos/observation.image.exterior_image_1_left/chunk-000/file-000.mp4 \
         success/videos/observation.image.exterior_image_2_left/chunk-000/file-000.mp4; do
  mkdir -p "$OUT/$(dirname $f)"
  curl -sSfL -C - -o "$OUT/$f" "https://huggingface.co/datasets/nvidia/Cosmos3-DROID/resolve/$REV/$f" && echo "ok $f $(stat -c %s $OUT/$f)" || echo "FAIL $f"
done
mkdir -p $OUT/keep && curl -sSfL -o $OUT/keep/keep_ranges_1_0_1.json "https://huggingface.co/KarlP/droid/resolve/bcb840c3b496533e0adf548a54b51f2f00057837/keep_ranges_1_0_1.json" && echo "ok keep_ranges $(stat -c %s $OUT/keep/keep_ranges_1_0_1.json)"
echo ALL DONE
