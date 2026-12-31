# GLM-5.3-Flash AgentX task image (glm-agentx-uc-c1 / glm-agentx-uc-c32): the pinned Neuron SDK 2.33 TorchNeuron DLC
# (same digest and compile-cache layout as the 8k1k tasks) plus the SemiAnalysis AgentX harness (agentx-harness 1.0.13)
# in its own uv environment and its UNCAPPED trace corpus (semianalysisai/cc-traces-weka-062126 at a pinned revision,
# sha256-checked; the variant InferenceX replays for GLM-5.3-Flash) in a HuggingFace cache baked into the image, so
# jobs run the harness with HF_HUB_OFFLINE=1 / HF_DATASETS_OFFLINE=1 and no network.
# The instructions are the GLM-5.3-Flash campaign's AgentX image, unchanged (same image, same persistent cache).
# vibesys-cli layout: the operator mounts the checkpoint read-only at /vibesys/mounts/glm-model (-> /model), and the
# per-image persistent cache /vibesys/cache holds the Neuron compile cache, the shared hardware lock and the harness's
# reconstructed-dataset cache.
FROM public.ecr.aws/neuron/pytorch-inference-vllm-neuronx@sha256:b9a9015b75a0fe6a2e46cce4c355f032979f507054ba33716e10b945d971e49b
RUN set -eux; \
    site="$(python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"; \
    mkdir -p /opt/neuron-src /scratch/models; \
    for pkg in torch_neuronx torchtitan_neuron; do \
      if [ -d "/workspace/$pkg" ]; then \
        mv "/workspace/$pkg" "/opt/neuron-src/$pkg"; \
        grep -rl "/workspace/$pkg" "$site"/__editable__* | xargs -r sed -i "s#/workspace/$pkg#/opt/neuron-src/$pkg#g"; \
      fi; \
    done; \
    ln -s /vibesys/mounts/glm-model /model; \
    ln -s /model /scratch/models/GLM-5.3-Flash; \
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
    GLM_MODEL_DIR=/model \
    HF_HUB_OFFLINE=1 \
    OMP_NUM_THREADS=4
# AgentX harness: the PyPI wheel, checked against its published sha256; dependencies resolved as of 2026-11-26.
ADD https://files.pythonhosted.org/packages/85/15/58efc18695be79ca3d33ae1d3a8ca60d5be1a47c589c7cf39d21a17f6ed9/agentx_harness-1.0.13-py3-none-any.whl /tmp/agentx_harness-1.0.13-py3-none-any.whl
RUN set -eux; \
    echo "221707d8ac0f69f4b3aa19fa11912b695aabe1cd3e77a6f81fe8335b74218c01  /tmp/agentx_harness-1.0.13-py3-none-any.whl" | sha256sum -c -; \
    python -m pip install --no-cache-dir --target /opt/uv uv==0.13.7; \
    export UV_PYTHON_INSTALL_DIR=/opt/uv-python UV_NO_CACHE=1; \
    /opt/uv/bin/uv venv --python 3.12 /opt/agentx/venv; \
    /opt/uv/bin/uv pip install --python /opt/agentx/venv/bin/python --exclude-newer 2026-11-26T00:00:00Z \
      /tmp/agentx_harness-1.0.13-py3-none-any.whl; \
    rm /tmp/agentx_harness-1.0.13-py3-none-any.whl; \
    /opt/agentx/venv/bin/agentx --version; \
    /opt/uv/bin/uv pip freeze --python /opt/agentx/venv/bin/python > /opt/agentx/requirements.lock; \
    chmod -R a+rX /opt/agentx /opt/uv-python
# Corpus: the uncapped variant at revision 23f152f6 (393 traces, 98,827 requests, 21.6 G input tokens, per-request
# input <= 990,016 tokens), downloaded once at build time into /opt/agentx/hf; load_dataset prepares the Arrow cache the harness reads offline. Every file stays
# root-owned and read-only; directories are world-writable with the sticky bit, so a job (any non-root user) can create
# the lock files datasets needs but cannot change, remove or rename a corpus file.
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
