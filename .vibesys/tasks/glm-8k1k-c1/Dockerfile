# GLM-5.3-Flash 8k1k task image (glm-8k1k-c<N>): the pinned Neuron SDK 2.33 TorchNeuron DLC plus the pinned
# InferenceX client (main 67c3ed2) in its own uv environment.
# The instructions are the GLM-5.3-Flash campaign's 8k1k image, unchanged (same image, same persistent cache).
# vibesys-cli layout: the operator mounts the checkpoint read-only at /vibesys/mounts/glm-model (-> /model), and the
# per-image persistent cache /vibesys/cache holds the Neuron compile cache and the shared hardware lock.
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
ADD https://github.com/SemiAnalysisAI/InferenceX/archive/67c3ed26f9c196b3e8286053a44838b4f0024756.tar.gz /tmp/inferencex.tar.gz
RUN set -eux; mkdir -p /opt/inferencex; \
    tar -xzf /tmp/inferencex.tar.gz -C /opt/inferencex --strip-components=1 InferenceX-67c3ed26f9c196b3e8286053a44838b4f0024756/inferencex-e2e; \
    rm /tmp/inferencex.tar.gz; \
    python -m pip install --no-cache-dir --target /opt/uv uv==0.13.7; \
    cd /opt/inferencex/inferencex-e2e && UV_PYTHON_INSTALL_DIR=/opt/uv-python /opt/uv/bin/uv sync --locked --no-dev; \
    /opt/uv/bin/uv pip install --python .venv/bin/python aiohttp==3.14.5 numpy==2.5.4 transformers==5.22.1 tqdm==4.67.1; \
    .venv/bin/python -c "import infx.bench.fixed_seq, infx.bench_serving.benchmark_serving"; \
    chmod -R a+rX /opt/inferencex /opt/uv-python
ENV INFERENCEX_E2E=/opt/inferencex/inferencex-e2e
