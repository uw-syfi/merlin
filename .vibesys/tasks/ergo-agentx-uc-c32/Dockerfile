# Ergo AgentX task image: the instructions of .vibesys/tasks/ergo-bringup/Dockerfile with a newer harness, so an
# image, and a persistent Neuron compile cache, of its own (both Ergo AgentX tasks share them). The pinned Neuron SDK 2.33 TorchNeuron DLC, plus
#   - nki-library at its 2.33 tag (importable as `nkilib`),
#   - the SemiAnalysis AgentX harness (agentx-harness 1.0.15) in its own uv venv with its uncapped trace corpus baked in,
#     so jobs run the harness offline.
# The operator mounts the Ergo model directory (mount name `ergo-model`) read-only at /vibesys/mounts/ergo-model, linked
# here to /scratch/models/ergo; the per-image persistent cache /vibesys/cache holds the Neuron compile cache.
FROM public.ecr.aws/neuron/pytorch-inference-vllm-neuronx@sha256:b9a9015b75a0fe6a2e46cce4c355f032979f507054ba33716e10b945d971e49b
RUN set -eux; \
    site="$(python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"; \
    mkdir -p /opt/neuron-src /scratch/models /vibesys/mounts; \
    for pkg in torch_neuronx torchtitan_neuron; do \
      if [ -d "/workspace/$pkg" ]; then \
        mv "/workspace/$pkg" "/opt/neuron-src/$pkg"; \
        grep -rl "/workspace/$pkg" "$site"/__editable__* | xargs -r sed -i "s#/workspace/$pkg#/opt/neuron-src/$pkg#g"; \
      fi; \
    done; \
    ln -s /vibesys/mounts/ergo-model /scratch/models/ergo; \
    ln -s /vibesys/cache /opt/neuron-compile-cache; \
    ln -s /opt/neuron-compile-cache /cache; \
    rm -rf /var/tmp/nki-intermediate-cache; \
    ln -s /opt/neuron-compile-cache/nki-intermediate-cache /var/tmp/nki-intermediate-cache; \
    printf '%s\n' \
      '# vibesys-cli task: the persistent compile cache stores NKI artifacts by their /var/tmp/nki-intermediate-cache path,' \
      '# so that path must point into the shared cache in every container (/vibesys/cache is mounted at run time).' \
      'import os' \
      'if os.path.isdir("/vibesys/cache"):' \
      '    os.makedirs("/vibesys/cache/nki-intermediate-cache", exist_ok=True)' \
      > "$site/sitecustomize.py"
ENV NEURON_LIBTORCH_CACHE_ROOT=/cache/libtorch \
    NEURON_COMPILE_CACHE_URL=/cache/compile \
    NEURON_LIBTORCH_COMPILATION_TIMEOUT=10800 \
    NEURON_LIBTORCH_PARALLEL_COMPILE_WORKERS=12 \
    NEURON_RT_XU_COMPUTE_MAX_QUEUED_REQUESTS=256 \
    NEURON_RT_DISABLE_EXECUTION_BARRIER=1 \
    ERGO_MODEL_DIR=/scratch/models/ergo/mxfp4 \
    ERGO_META_DIR=/scratch/models/ergo/meta \
    HF_HUB_OFFLINE=1 \
    OMP_NUM_THREADS=4
# AgentX harness: the PyPI wheel, checked against its published sha256; dependencies resolved as of 2026-12-22, with
# pyarrow below 27, which cannot read the traces (InferenceX pins the same).
ADD https://files.pythonhosted.org/packages/1a/32/209446c3094e78d47f34a4b05eb6f7dce6da8a4d4d61217a1c028313ca97/agentx_harness-1.0.15-py3-none-any.whl /tmp/agentx_harness-1.0.15-py3-none-any.whl
RUN set -eux; \
    echo "73238c2a28b9fa2013aec229dd626011a1c33c2d6a634c61ae62b91c3773f2af  /tmp/agentx_harness-1.0.15-py3-none-any.whl" | sha256sum -c -; \
    python -m pip install --no-cache-dir --target /opt/uv uv==0.13.7; \
    export UV_PYTHON_INSTALL_DIR=/opt/uv-python UV_NO_CACHE=1; \
    /opt/uv/bin/uv venv --python 3.12 /opt/agentx/venv; \
    /opt/uv/bin/uv pip install --python /opt/agentx/venv/bin/python --exclude-newer 2026-12-22T00:00:00Z \
      /tmp/agentx_harness-1.0.15-py3-none-any.whl 'pyarrow<27'; \
    rm /tmp/agentx_harness-1.0.15-py3-none-any.whl; \
    /opt/agentx/venv/bin/agentx --version; \
    /opt/uv/bin/uv pip freeze --python /opt/agentx/venv/bin/python > /opt/agentx/requirements.lock; \
    chmod -R a+rX /opt/agentx /opt/uv-python
# Corpus: semianalysisai/cc-traces-weka-062126 uncapped variant at revision 23f152f6 (393 traces), sha256-checked.
RUN set -eux; \
    export HF_HOME=/opt/agentx/hf HF_HUB_DISABLE_TELEMETRY=1; \
    unset HF_HUB_OFFLINE; \
    /opt/agentx/venv/bin/python -c "from huggingface_hub import hf_hub_download as d; [d('semianalysisai/cc-traces-weka-062126', f, repo_type='dataset', revision='23f152f6f0f9399a85901b89a6458def0ef16729') for f in ('traces.jsonl', 'README.md')]"; \
    echo "29b6a19e751ff5230771519aab755f80a0f43a4ba9cf96b72d3a6a437ec99276  /opt/agentx/hf/hub/datasets--semianalysisai--cc-traces-weka-062126/snapshots/23f152f6f0f9399a85901b89a6458def0ef16729/traces.jsonl" | sha256sum -c -; \
    /opt/agentx/venv/bin/python -c "from datasets import load_dataset as l; ds = l('semianalysisai/cc-traces-weka-062126', split='train', revision='23f152f6f0f9399a85901b89a6458def0ef16729'); assert len(ds) == 393, len(ds)"; \
    HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 /opt/agentx/venv/bin/python -c "from datasets import load_dataset as l; ds = l('semianalysisai/cc-traces-weka-062126', split='train'); assert len(ds) == 393, len(ds); print('offline corpus OK', len(ds))"; \
    rm -rf /opt/agentx/hf/xet; \
    find /opt/agentx/hf -name '*.lock' -type f -delete; \
    chmod -R a+rX,go-w /opt/agentx/hf; \
    find /opt/agentx/hf -type d -exec chmod a+w,+t {} +
ENV AGENTX_VENV=/opt/agentx/venv \
    AGENTX_HF_HOME=/opt/agentx/hf
# nki-library 2.33 (tag commit 726c5012), installed without dependencies (neuronx-cc / nki come from the DLC).
ADD https://github.com/aws-neuron/nki-library/archive/726c50120dbf03eed3202e541501d851b2ebd156.tar.gz /tmp/nki-library.tar.gz
RUN set -eux; \
    mkdir -p /opt/nki-library; tar -xzf /tmp/nki-library.tar.gz -C /opt/nki-library --strip-components=1; rm /tmp/nki-library.tar.gz; \
    SETUPTOOLS_SCM_PRETEND_VERSION=2.33.0 python -m pip install --no-cache-dir --no-deps /opt/nki-library; \
    python -m pip install --no-cache-dir aiohttp jinja2 safetensors tokenizers pytest; \
    cd / && python -c "import nkilib, aiohttp, jinja2, safetensors, tokenizers; print('nkilib', nkilib.__file__)"
