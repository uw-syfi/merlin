# FLUX 3 Action serving image: the MegaBench Neuron runtime plus the serving-side Python deps.
# Base: the MegaBench Neuron runtime image (torch-neuronx 2.14 native backend, NKI 0.8, neuronx-cc 2.29)
# built from vibe-megakernel (megabench/integrations); any torch-neuronx >= 2.14 image with NKI works.
ARG BASE=megabench-neuron:native
FROM ${BASE}
RUN uv pip install --python /opt/venv/bin/python --no-cache \
      "transformers>=4.57" safetensors einops msgpack websockets pyarrow av pillow \
 && uv pip install --python /opt/venv/bin/python --no-cache --no-deps \
      --index-url https://download.pytorch.org/whl/cpu "torchvision==0.29.*" \
 && TORCH_DEVICE_BACKEND_AUTOLOAD=0 python -c "import torch, torchvision, transformers, safetensors, einops, msgpack, websockets, pyarrow, av; print('deps ok', torch.__version__, torchvision.__version__, transformers.__version__, av.__version__)"
