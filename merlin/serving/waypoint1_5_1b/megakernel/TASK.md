# world-frame-step-waypoint15-1b-f128-trn2-nc1

Implement one complete Overworld/Waypoint-1.5-1B latent_frame step with the public geometry in `case.json`. Read `reference/megabench/tasks/waypoint.py` and its included helpers for input layouts and exact PyTorch math.

Edit `submission.py` and your own helper files. Export `build(case: dict) -> run(inputs: dict) -> outputs: dict`. Return `latent`, `k_write`, `v_write`. Compute from current runtime weights, token, KV cache, and any draft inputs; preserve all inputs. The complete step must use at most one GPU kernel launch per rank.

The evaluator runs the step in one rank process on one logical NeuronCore of an AWS Trainium2 chip (device `neuron:0`, torch-neuronx's native backend), with the inputs whole, and grades its outputs against the single-device reference. `build(case)` receives `case['execution']`: rank, world_size (1), device and backend. The complete step must be one NKI kernel call (a `torch_neuronx.nki_op` or `nki.jit` kernel) with no other device work: no eager PyTorch ops or `torch.compile` graphs on Neuron tensors.

This repository is a VibeSys task: `.vibesys/tasks/world-frame-step-waypoint15-1b-f128-trn2-nc1/` holds its check (the outputs
against the PyTorch reference, on fresh inputs, and the launch budget) and its benchmark (the
step's kernel latency in milliseconds, lower is better). Both load a trusted, read-only copy of
the benchmark outside this repository. The machine is an AWS trn2.3xlarge: one Trainium2 chip
(LNC=2: four logical NeuronCores of 24 GiB HBM each), of which this task uses 1
(`NEURON_RT_VISIBLE_CORES=0`). The default Python has PyTorch with torch-neuronx
(device `neuron`), NKI (`nki`) and `neuronx-cc`; the Neuron tools (`neuron-ls`,
`neuron-explorer`) are in `/opt/aws/neuron/bin`.

After the session a separate trusted evaluation grades `submission.py` as it stands at the head
of the branch `vibesys/result/world-frame-step-waypoint15-1b-f128-trn2-nc1`.
