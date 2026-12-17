# Qwen3.8-Flash-Next AgentX task image (qwen-agentx-pd16; the same image as qwen-agentx-2chip, -c32 and -c1): the pinned Neuron SDK 2.33 TorchNeuron DLC
# (the digest merlin's GLM tasks use, same compile-cache layout) plus the SemiAnalysis AgentX harness
# (agentx-harness 1.0.14, the release InferenceX pins) in its own uv environment (Python 3.11, as InferenceX's
# infx/bench/agentic/venv.py) and its 256k-CAPPED trace corpus (semianalysisai/cc-traces-weka-062126-256k at a pinned
# revision, sha256-checked; the variant InferenceX replays for qwen3.8next) in a HuggingFace cache baked into the image,
# so jobs run the harness with HF_HUB_OFFLINE=1 / HF_DATASETS_OFFLINE=1 and no network.
# vibesys-cli layout: the operator mounts the FP8 checkpoint (Qwen/Qwen3.8-Flash-Next-FP8 @ 7fb48d7) read-only at
# /vibesys/mounts/qwen-model (-> /model), and the per-image persistent cache /vibesys/cache holds the Neuron compile
# cache, the hardware lock and the harness's reconstructed-dataset cache.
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
    ln -s /vibesys/mounts/qwen-model /model; \
    ln -s /model /scratch/models/Qwen3.8-Flash-Next-FP8; \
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
    QWEN_MODEL_DIR=/model \
    HF_HUB_OFFLINE=1 \
    OMP_NUM_THREADS=4
# AgentX harness: the PyPI wheel, checked against its published sha256, with InferenceX's requirements
# (agentx-harness==1.0.14, datasets>=4.7.0); dependencies resolved as of 2026-12-12.
ADD https://files.pythonhosted.org/packages/9a/1c/e1beeb57186a2b883f3e44647423029c8a12737a7854ae0afe152d618794/agentx_harness-1.0.14-py3-none-any.whl /tmp/agentx_harness-1.0.14-py3-none-any.whl
RUN set -eux; \
    echo "43707f5377ef8095d9afec60aab1ecc8782aa878d022e528332a0b793d56ceaf  /tmp/agentx_harness-1.0.14-py3-none-any.whl" | sha256sum -c -; \
    python -m pip install --no-cache-dir --target /opt/uv uv==0.13.7; \
    export UV_PYTHON_INSTALL_DIR=/opt/uv-python UV_NO_CACHE=1; \
    /opt/uv/bin/uv venv --python 3.11 /opt/agentx/venv; \
    /opt/uv/bin/uv pip install --python /opt/agentx/venv/bin/python --exclude-newer 2026-12-12T00:00:00Z \
      /tmp/agentx_harness-1.0.14-py3-none-any.whl "datasets>=4.7.0"; \
    rm /tmp/agentx_harness-1.0.14-py3-none-any.whl; \
    /opt/agentx/venv/bin/agentx --version; \
    /opt/uv/bin/uv pip freeze --python /opt/agentx/venv/bin/python > /opt/agentx/requirements.lock; \
    chmod -R a+rX /opt/agentx /opt/uv-python
# Corpus: the 256k-capped variant at revision 8fecd2fc (393 traces, 68,266 requests, 6.89 G input tokens, 58.7 M
# output tokens, input + output <= 256,000 per request), downloaded once at build time into /opt/agentx/hf (the only
# revision in the cache; refs/main names it, which the evaluator checks); load_dataset prepares the Arrow cache the
# harness reads offline. Every file stays root-owned and read-only; directories are world-writable with the sticky bit,
# so a job (any non-root user) can create the lock files datasets needs but cannot change, remove or rename a corpus file.
RUN set -eux; \
    export HF_HOME=/opt/agentx/hf HF_HUB_DISABLE_TELEMETRY=1; \
    unset HF_HUB_OFFLINE; \
    /opt/agentx/venv/bin/python -c "from huggingface_hub import hf_hub_download as d; [d('semianalysisai/cc-traces-weka-062126-256k', f, repo_type='dataset', revision='8fecd2fc56694469f758f0afbbb6335ad3043740') for f in ('traces.jsonl', 'README.md')]"; \
    echo "e39cd2ff3eba21d4a3664be51da743ac3d2149a1933898cafc7bfeac8147eeef  /opt/agentx/hf/hub/datasets--semianalysisai--cc-traces-weka-062126-256k/snapshots/8fecd2fc56694469f758f0afbbb6335ad3043740/traces.jsonl" | sha256sum -c -; \
    mkdir -p /opt/agentx/hf/hub/datasets--semianalysisai--cc-traces-weka-062126-256k/refs; \
    echo -n 8fecd2fc56694469f758f0afbbb6335ad3043740 > /opt/agentx/hf/hub/datasets--semianalysisai--cc-traces-weka-062126-256k/refs/main; \
    /opt/agentx/venv/bin/python -c "from datasets import load_dataset as l; ds = l('semianalysisai/cc-traces-weka-062126-256k', split='train', revision='8fecd2fc56694469f758f0afbbb6335ad3043740'); assert len(ds) == 393, len(ds)"; \
    HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 /opt/agentx/venv/bin/python -c "from datasets import load_dataset as l; ds = l('semianalysisai/cc-traces-weka-062126-256k', split='train'); assert len(ds) == 393, len(ds); print('offline corpus OK', len(ds))"; \
    test "$(ls /opt/agentx/hf/hub/datasets--semianalysisai--cc-traces-weka-062126-256k/snapshots)" = 8fecd2fc56694469f758f0afbbb6335ad3043740; \
    rm -rf /opt/agentx/hf/xet; \
    find /opt/agentx/hf -name '*.lock' -type f -delete; \
    chmod -R a+rX,go-w /opt/agentx/hf; \
    find /opt/agentx/hf -type d -exec chmod a+w,+t {} +
ENV AGENTX_VENV=/opt/agentx/venv \
    AGENTX_HF_HOME=/opt/agentx/hf
