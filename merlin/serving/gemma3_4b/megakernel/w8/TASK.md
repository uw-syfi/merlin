# quant-step-gemma3-4b-w8-b1-s128-trn2-tp4

Implement one complete google/gemma-3-4b-it decode step with the public geometry in `case.json`. Read `reference/megabench/tasks/gemma.py` and its included helpers for input layouts and exact PyTorch math.

Edit `submission.py` and your own helper files. Export `build(case: dict) -> run(inputs: dict) -> outputs: dict`. Return `logits`, `next_token`, `k_write`, `v_write`. Compute from current runtime weights, token, KV cache, and any draft inputs; preserve all inputs. The complete step must use at most one GPU kernel launch per rank.

The evaluator starts 4 rank processes, one per logical NeuronCore of one AWS Trainium2 chip (device `neuron:<rank>`). `build(case)` receives `case['execution']`: rank, world_size, tp_rank, device, backend and the live neuron tp_group. Each rank receives its shard of the inputs and returns its shard of the outputs, as `reference/megabench/tasks/sharding.py` defines; the harness reassembles them and grades the single-device reference's outputs. Each rank's complete step must be one NKI kernel call (a `torch_neuronx.nki_op` or `nki.jit` kernel) with no other device work: no eager PyTorch ops, `torch.compile` graphs or `torch.distributed` collectives on Neuron tensors. Do cross-core communication inside the kernel with `nki.collectives`.

This repository is a VibeSys task: `.vibesys/tasks/quant-step-gemma3-4b-w8-b1-s128-trn2-tp4/` holds its check (the outputs
against the PyTorch reference, on fresh inputs, and the launch budget) and its benchmark (the
step's kernel latency in milliseconds, lower is better). Both load a trusted, read-only copy of
the benchmark outside this repository. The machine is an AWS trn2.3xlarge: one Trainium2 chip
(LNC=2: four logical NeuronCores of 24 GiB HBM each), of which this task uses 4
(`NEURON_RT_VISIBLE_CORES=0-3`). The default Python has PyTorch with torch-neuronx
(device `neuron`), NKI (`nki`) and `neuronx-cc`; the Neuron tools (`neuron-ls`,
`neuron-explorer`) are in `/opt/aws/neuron/bin`.

After the session a separate trusted evaluation grades `submission.py` as it stands at the head
of the branch `vibesys/result/quant-step-gemma3-4b-w8-b1-s128-trn2-tp4`.
