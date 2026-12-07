"""Probe: do in-place index_copy_ writes to a graph-input pool persist (lite backend)? Cost vs pool size."""
import torch
from merlin.serving.qwen3_8_flash_next.neuron import runtime as rt
from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa


def write(pool, slots, vals):
    qsa.cache_write(pool, slots, vals)
    return vals.sum()


if __name__ == "__main__":
    dev = rt.device(0)
    fn = rt.compile(write)
    for nblk in (64, 4096):
        pool = torch.zeros(nblk, 32, 2, 256, dtype=torch.bfloat16, device=dev)
        slots = torch.tensor([5, 40, 33], dtype=torch.long)
        vals = torch.randn(3, 2, 256, dtype=torch.bfloat16)
        out = fn(pool, slots.to(dev), vals.to(dev))
        rt.wait(out)
        pc = pool.cpu().view(-1, 2, 256)
        ok = torch.equal(pc[slots], vals) and pc.abs().sum() == vals.float().abs().sum().to(pc.dtype)
        t = rt.bench(fn, pool, slots.to(dev), vals.to(dev), iters=20)
        print(f"nblk={nblk} pool_MB={pool.numel()*2/2**20:.0f} persisted={ok} lat={t.latency_ms:.3f}ms pipe={t.pipelined_ms:.3f}ms", flush=True)
