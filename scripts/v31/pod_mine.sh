#!/bin/bash
# ON a pod (low priority: Tinker and nokeep are the default backends; see run_mine.sh). Serves Unbound v3
# (nokeepai/Inkling-2-Mini-Unbound @ v3.0) with vLLM, one replica per GPU on ports 9001..900N, lb_proxy.py
# (least-busy + API key) on :8000 in front of all of them, one Cloudflare quick tunnel. Then, from the Mac:
#   scripts/v31/run_mine.sh vllm <tunnel_url> <key_file>
# Copy scripts/v11b/lb_proxy.py to /root/lb_proxy.py first.
# --max-model-len 196608 rather than 163840: the 120k session prefill measures ~120k real tokens (2.25 chars/token)
# and each turn adds a 16k+4k cap allowance plus history; only 4 of the 24 layers keep full-length KV (the rest use a
# 1,024-token window), so the longer limit costs little memory. Lower MAXLEN if a GPU cannot hold it.
set -u
export HF_TOKEN_PATH=/root/.cache/huggingface/token HF_HUB_DOWNLOAD_TIMEOUT=60
L=/root/logs/serve.log; mkdir -p /root/logs /root/serve /data/srv; log() { echo "$(date -u +%T) $*" >> $L; }
IMG=${IMG:-vllm/vllm-openai:inkling-2-mini}; MAXLEN=${MAXLEN:-196608}
N=$(nvidia-smi -L | wc -l)
log START gpus=$N
( docker pull -q $IMG > /root/logs/pull.log 2>&1; log PULL rc=$? ) &
( curl -sL -o /usr/local/bin/cloudflared https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 \
    && chmod +x /usr/local/bin/cloudflared; log CLOUDFLARED rc=$? ) &
pip install -q hf_xet "huggingface_hub[cli]" > /dev/null 2>&1
hf download nokeepai/Inkling-2-Mini-Unbound --revision v3.0 --local-dir /data/srv/v3 > /root/logs/dl.log 2>&1; log DL rc=$?
wait
python3 -c 'import secrets;print("sk-inkling-"+secrets.token_urlsafe(24))' > /root/serve/key; chmod 600 /root/serve/key
COMMON=(--host 127.0.0.1 --max-num-seqs 32 --gpu-memory-utilization 0.92 --max-model-len $MAXLEN --trust-remote-code
        --reasoning-parser inkling --tool-call-parser inkling --enable-auto-tool-choice --served-model-name inkling-v3)
PORTS=""
for g in $(seq 0 $((N - 1))); do
  P=$((9001 + g)); PORTS="$PORTS${PORTS:+,}$P"
  docker rm -f "v3_$g" > /dev/null 2>&1
  docker run -d --name "v3_$g" --gpus "\"device=$g\"" --ipc=host --network host -v /data/srv/v3:/model:ro $IMG /model \
    --port $P "${COMMON[@]}" > /dev/null
done
for P in ${PORTS//,/ }; do
  for i in $(seq 1 90); do curl -sf localhost:$P/health > /dev/null && break; sleep 10; done
  curl -sf localhost:$P/health > /dev/null && log UP $P || { log FAIL $P; docker logs "v3_$((P - 9001))" 2>&1 | tail -40 > /root/logs/vllm_fail_$P.log; }
done
setsid nohup python3 /root/lb_proxy.py 8000 /root/serve/key $PORTS > /root/logs/lb.log 2>&1 < /dev/null &
setsid nohup cloudflared tunnel --no-autoupdate --url http://localhost:8000 > /root/logs/cf.log 2>&1 < /dev/null &
sleep 20
log URL "$(grep -oE 'https://[a-z0-9-]+\.trycloudflare\.com' /root/logs/cf.log | head -1)"
log SERVE_READY
