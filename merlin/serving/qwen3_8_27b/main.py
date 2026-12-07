"""Per-rank entry under torchrun."""

from __future__ import annotations

import json
import os
import threading

import torch
import torch.distributed as dist

from . import layers as L
from . import model as M
from .model import Cfg
from . import runtime as R
from .runtime import Scheduler, Worker, log


def run_rank(args):
    dist.init_process_group(backend="neuron")  # before any neuron tensor
    rank = dist.get_rank()
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "3")))
    cfg = Cfg.from_model(args.model_path)
    if rank != 0:
        w = Worker(args.model_path, cfg)
        w.warmup()
        w.follower_loop()
        return

    from aiohttp import web
    from transformers import AutoTokenizer

    from .api import Api

    tok = AutoTokenizer.from_pretrained(args.model_path)
    gen = json.load(open(os.path.join(args.model_path, "generation_config.json")))
    eos = gen.get("eos_token_id", [])
    eos = eos if isinstance(eos, list) else [eos]
    holder = {}

    class Ready:
        ready = False

    api = Api(None, Ready, tok, eos, cfg.ctx)

    def engine_thread():
        try:
            w = Worker(args.model_path, cfg)
            w.warmup()
            sched = Scheduler(w)
            api.sched = sched
            api.worker = w
            holder["w"] = w
            from .nki_gdn import NKIRED_QK

            log(f"[rank0] ready: gdn_step={L.GDN_STEP_MODE} gdn_red={L.GDN_RED_FORM} gdn_state={M.GDN_STATE} attn_decode={M.ATTN_DECODE} prefill_slot={M.PREFILL_SLOT} prefill_conv={L.PREFILL_CONV} prefill_opt={M.PREFILL_OPT} prefill_mm={M.PREFILL_MM}:{','.join(sorted(M.PREFILL_MM_OPS)) or '-'} decode_opt={M.DECODE_OPT} decode_parts={M.DECODE_PARTS} decode_pipeline={int(R.DECODE_PIPELINE)} decode_pack={int(R.DECODE_PACK)} decode_resident={int(R.DECODE_RESIDENT)} decode_groups_per_graph={M.DECODE_GPG} nkired_qk={NKIRED_QK} slots={cfg.slots} chunk={cfg.chunk} ctx={cfg.ctx} buckets={cfg.buckets}; {w.engine.budget}")
            sched.run()
        except BaseException as e:  # make a dead engine visible and stop the server
            import traceback

            traceback.print_exc()
            os._exit(1)

    th = threading.Thread(target=engine_thread, daemon=True)
    th.start()
    web.run_app(api.app(), host=args.host, port=args.port, access_log=None, print=None)
    os._exit(0)
