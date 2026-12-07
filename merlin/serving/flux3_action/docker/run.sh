#!/bin/bash
# Run a command in the serving image on logical NeuronCore $CORE (default 0).
#   FLUX3_WEIGHTS  dir with flux-3-action-droid/ and flux-3-action-base/ (HF downloads)   -> /weights
#   FLUX3_TRACES   dir with ep_*.npz/.json DROID traces (bench/prepare_traces.py)          -> /traces
#   FLUX3_RESULTS  output dir                                                              -> /results
#   FLUX3_CACHE    persistent Neuron compile cache dir                                     -> /tmp/local_cache, /var/tmp/neuron-compile-cache
#   DOCKER_ARGS    extra docker args (e.g. "--network host -d --name flux3-server-0")
set -euo pipefail
MERLIN=$(cd "$(dirname "$0")/../../../.." && pwd)
: "${FLUX3_WEIGHTS:?set FLUX3_WEIGHTS}" "${FLUX3_TRACES:=$FLUX3_WEIGHTS/../traces}" "${FLUX3_RESULTS:=$PWD/flux3-results}" "${FLUX3_CACHE:=$PWD/flux3-neuron-cache}"
mkdir -p "$FLUX3_RESULTS" "$FLUX3_CACHE/local" "$FLUX3_CACHE/ncc"
exec docker run --rm ${DOCKER_ARGS:-} --device /dev/neuron0 -e NEURON_RT_VISIBLE_CORES="${CORE:-0}" \
  -e FLUX3_JSTACK="${FLUX3_JSTACK:-20}" \
  -v "$MERLIN":/merlin:ro -v "$FLUX3_WEIGHTS":/weights:ro -v "$FLUX3_TRACES":/traces:ro -v "$FLUX3_RESULTS":/results \
  -v "$FLUX3_CACHE/local":/tmp/local_cache -v "$FLUX3_CACHE/ncc":/var/tmp/neuron-compile-cache \
  -w /merlin "${FLUX3_IMAGE:-flux3-serve:1}" "$@"
