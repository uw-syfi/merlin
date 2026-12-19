"""Test-only launcher: the real supervisor, frontend and P/D router with the P/D stub rank target and a small
AGENTX_PD16-shaped deployment (prefill0, prefill1, decode: one chip = 4 ranks each, TP 2 x DP 2, kv_shards 2).

    FLASHNEXT_FAKE_PD_OPTIONS='{"arena_units": 64}' NEURON_RT_VISIBLE_CORES=0-11 \
        python -m merlin.serving.qwen3_8_flash_next.service.tests.pd_fake_service \
        --profile AGENTX_PD16 --host 127.0.0.1 --port PORT --log-dir DIR

Not reachable from `python -m merlin.serving.qwen3_8_flash_next.service` (always the production rank target).
"""

import json
import os
import sys

from merlin.serving.qwen3_8_flash_next.service.pd_arena import UNIT
from merlin.serving.qwen3_8_flash_next.service.profiles import AgentXPD16Profile, PoolSpec
from merlin.serving.qwen3_8_flash_next.service.supervisor import main
from merlin.serving.qwen3_8_flash_next.service.tests.pd_fake_engine import fake_pool_profiles
from merlin.serving.qwen3_8_flash_next.service.tests.pd_fake_rank import pd_fake_rank_entry


def fake_pd16(options: dict) -> AgentXPD16Profile:
    pre, dec = fake_pool_profiles(tp=2, dp=2, kv_shards=2, decode_seqs=int(options.get("decode_seqs", 4)),
                                  decode_buckets=options.get("decode_buckets"),  # plan 100's rung ladder, e.g. [2, 4]
                                  decode_rungs=bool(options.get("decode_rungs", False)),
                                  rung_hold=int(options.get("rung_hold", 64)))
    return AgentXPD16Profile(
        "FAKE_PD16", pool_specs=(PoolSpec("prefill0", "prefill", pre, 1), PoolSpec("prefill1", "prefill", pre, 1),
                                 PoolSpec("decode", "decode", dec, 1)),
        bench_concurrency=8, arena_bytes=int(options.get("arena_units", 64)) * UNIT,
        first_token=options.get("first_token", "decode"),
        numa_place=bool(options.get("numa_place", False)))  # on: FLASHNEXT_NEURON_LS names the test's core table


if __name__ == "__main__":
    opts = json.loads(os.environ.get("FLASHNEXT_FAKE_PD_OPTIONS", "{}"))
    main(sys.argv[1:], rank_target=pd_fake_rank_entry, target_options=opts, profile=fake_pd16(opts))
