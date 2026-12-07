#!/bin/bash
# One policy server per logical NeuronCore: cores 0..N-1 on ports 8000+i, started one after another
# (each stages 14 GB of DiT weights through host RAM; warm-up incl. compile ~7 min). Same env as run.sh.
set -euo pipefail
N=${1:-1}
HERE=$(cd "$(dirname "$0")" && pwd)
for ((i = 0; i < N; i++)); do
  CORE=$i DOCKER_ARGS="-d --network host --name flux3-server-$i" "$HERE/run.sh" \
    python -I merlin/serving/flux3_action/bench/serve.py --port $((8000 + i)) --warmup 2 > /dev/null
  until docker logs "flux3-server-$i" 2>&1 | grep -qE "server: ready|Traceback"; do sleep 5; done
  docker logs "flux3-server-$i" 2>&1 | grep -E "ready|warm-up|Traceback" | tail -2
done
