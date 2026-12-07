#!/bin/bash
# Files of the gated BFL repos the base BF16 serving pipeline needs (~25 GB). Accept the license on
# huggingface.co/black-forest-labs/flux-3-action-droid and .../flux-3-action-base first.
# usage: HF_TOKEN_FILE=path/to/token bench/fetch_weights.sh OUT_DIR      (the token is read, never printed)
set -u
OUT=${1:?usage: fetch_weights.sh OUT_DIR}
TOK=$(cat "${HF_TOKEN_FILE:?set HF_TOKEN_FILE}")
get() { repo=$1; f=$2; out=$OUT/$repo/$f; mkdir -p "$(dirname "$out")"
  for try in 1 2 3 4 5; do
    curl -sSfL -C - -H "Authorization: Bearer $TOK" -o "$out" "https://huggingface.co/black-forest-labs/$repo/resolve/main/$f" && { echo "ok $repo/$f"; return 0; }
  done; echo "FAIL $repo/$f"; }
for f in README.md LICENSE.md config.json config.native.json lora.json manifest.json policy_preprocessor.json policy_postprocessor.json model.safetensors; do get flux-3-action-droid $f; done
for f in README.md LICENSE.md config.json video_vae.safetensors text_encoder/README.md text_encoder/chat_template.json text_encoder/config.json text_encoder/generation_config.json text_encoder/merges.txt text_encoder/model.safetensors.index.json text_encoder/preprocessor_config.json text_encoder/tokenizer.json text_encoder/tokenizer_config.json text_encoder/video_preprocessor_config.json text_encoder/vocab.json text_encoder/model-00001-of-00002.safetensors text_encoder/model-00002-of-00002.safetensors; do get flux-3-action-base $f; done
