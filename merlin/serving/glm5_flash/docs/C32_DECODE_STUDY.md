# Decode-step studies for AgentX C32 / C64

Benches behind the question "can the decode iteration get short enough for C32 at 115+ tok/s/user?". None is on a served
path. SIMULATED means neuronx-cc's perf-sim (static time of a compiled program) or the NKI simulator (numerics), on a CPU.
Each file's docstring has the method and the full numbers.

| Question | File | Result | Basis |
|---|---|---|---|
| Where do an MTP k 3 iteration's milliseconds go at 24 and 16 rows per DP group? | `bench/step_probe.py --study c64` | 62.23 / 52.08 ms; expert work 14.2 / 11.8, waits for the busiest rank 2.8 / 2.8; Sinkhorn and BF16 partials under 0.7 each | measured |
| Is 32 ms near at 8 rows (2 requests per group)? | `bench/step_probe.py --study c32` | No: 37.73 ms, and 26.65 without any expert work | measured |
| Would one 32-rank group (TP32 x DP1) be faster? | `bench/tp32_gate.py`, `tp32_block.py`, `tp32_slice.py`, `tp32_mhc.py` | No: about 44 ms estimated for 8 requests, against 37.73 measured today | simulated |
| Does q_lat inside the DSA site's program help at 8 rows? | `bench/dsa_qlat_nki.py`, `dsa_qlat.py`, `dsa_qlat_sim.py`; `block_gate` arm `c32q` | 22.45 -> 21.87 ms static at 262k, 23.40 -> 23.17 at 786k; outputs bit for bit the served site's on the same q_lat (76 of 262,144 q_lat values round differently) | simulated |

The measured runs replayed a private recording of expert picks, which is not in the repository. By default `step_probe` uses
picks built from the public routing table, so a rerun gives other absolute numbers. The versions here were cleaned up after
those runs and have themselves run only on the CPU (compile, simulator, stub).

One prototype is not kept, being a near copy of a served kernel: KDA with the short-convolution mask applied early. SIMULATED
at 8 rows, three KDA layers go from 997.8 to 951.8 us (about 0.5 ms per iteration); it never ran on a device.
