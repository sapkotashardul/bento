# Build locally; BASE_IMAGE must be an approved linux/amd64 manifest digest.
ARG BASE_IMAGE
FROM ${BASE_IMAGE}
WORKDIR /app
COPY pyproject.toml requirements.lock.txt /app/
COPY bento /app/bento
# Keep Bento's pinned CPU dependencies separate from vLLM's Python environment.
RUN python3 -m venv /opt/bento-python \
 && /opt/bento-python/bin/pip install --no-cache-dir -r requirements.lock.txt \
 && /opt/bento-python/bin/pip install --no-cache-dir PyJWT==2.10.1 tokenizers==0.22.1 jinja2==3.1.6 \
 && /opt/bento-python/bin/pip check
COPY prompts /app/prompts
COPY schemas /app/schemas
COPY config /app/config
COPY tokenizer /app/tokenizer
COPY deploy/model-lock.json deploy/inference.json /app/deploy/
RUN mkdir -p /app-state /run/bento \
 && /opt/bento-python/bin/python -c "import bento.cloud.workload; from bento.batching import PinnedTokenizer; PinnedTokenizer('/app/tokenizer')"
COPY deploy/service-spec.json /app/deploy/service-spec.json
LABEL tee.launch_policy.allow_cmd_override="false" \
      tee.launch_policy.allow_env_override="" \
      tee.launch_policy.allow_mount_destinations="/run/bento" \
      tee.launch_policy.log_redirect="never" \
      tee.launch_policy.monitoring_memory_allow="never"
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    TOKENIZERS_PARALLELISM=false VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 \
    HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_OFFLINE=1 \
    HF_HOME=/run/bento/hf XDG_CACHE_HOME=/run/bento/cache \
    VLLM_CONFIG_ROOT=/run/bento/vllm TMPDIR=/run/bento/tmp \
    LD_LIBRARY_PATH=/usr/local/nvidia/lib64:${LD_LIBRARY_PATH}
EXPOSE 8080/tcp
ENTRYPOINT ["/opt/bento-python/bin/python", "-m", "bento.cloud.workload"]
CMD []
