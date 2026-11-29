#!/bin/bash
# ON a 2-GPU pod: build Unbound v3.1 exactly the way v3 was built, prove the build path is unchanged, then serve v3
# and v3.1 side by side for scripts/v31/mac_final_v31.sh.
#
#   nohup bash /srv/v31/scripts/v31/pod_final_v31.sh <name> > /dev/null 2>&1 &     # log: /root/logs/final_v31.log
#   DRY_RUN=1 bash pod_final_v31.sh <name>                                          # print the commands, run nothing
#
# Inputs (scripts/v31/push_final_v31.sh puts them there): /srv/v31/scripts/{v3stack,v11b,v31},
# /srv/v31/adapter_w18s60/ (the shipped Prime add-on) and /srv/v31/adapter_<name>/ (the v3.1 candidate), each with
# adapter_config.json, adapter_model.safetensors and SHA256SUMS.
#
# Steps (each leaves /srv/v31/state/<step>.ok; re-running the same command resumes; FORCE=<step> redoes one):
#  1 preflight  2 GPUs, disk, merge_adapter.py sha256 = the v3 build's (a4e7788a...), adapter sha256s
#  2 setup      docker pull the v3 merge image (SGLang, pinned digest) and vllm/vllm-openai:inkling-2-mini; cloudflared
#  3 fetch      nokeepai/Inkling-2-Mini-Unbound @ v2.1 and @ v3.0 (the file list stack_test.sh used for v2.1)
#  4 proof      re-merge w18s60 onto v2.1 with v3's exact command (pod_final.sh: SGLang image, --parts attn_experts,
#               --device cuda on GPU 0, --rounding stochastic --seed 0, 4 CPUs) and require the shard sha256 to equal
#               BOTH the published v3.0 shard and the recorded v3 build (88e78b01...); every other serving file of
#               v2.1 must equal v3.0's. Mismatch: shard_diff.py prints which tensors differ, then the script stops.
#  5 merge      the same command with adapter_<name> -> /srv/v31/w/v31_<name>
#  6 serve      v3 on GPU 0, v3.1 on GPU 1, pod_mine.sh's vLLM flags (native tool parser), each behind its own
#               lb_proxy.py (one API key, /srv/v31/serve/key) and its own Cloudflare quick tunnel. The log ends with
#               "URL_V3 https://..." and "URL_V31 https://..." and SERVE_READY.
# Env: MAXLEN [196608], IMG, MERGE_GPU [0], MIN_FREE_GB [120], KEEP_PROOF=1 keeps the proof checkpoint,
# ALLOW_FILE_DIFF=1 continues when a non-shard serving file differs between v2.1 and v3.0.
set -u
NAME="${1:?usage: pod_final_v31.sh <adapter name>}"
DRY="${DRY_RUN:-0}"
R=/srv/v31; W=$R/w; S=$R/scripts; ST=$R/state; LOGS=/root/logs; L=$LOGS/final_v31.log
A_REF=$R/adapter_w18s60; A_NEW=$R/adapter_$NAME
SHARD=model-00001-of-00001.safetensors
MERGE_IMG="lmsysorg/sglang@sha256:421aed3ac11741381eac350bf7b1db28a0cafb6ae49b57ae78fba86a16a32306"
IMG=${IMG:-vllm/vllm-openai:inkling-2-mini}; MAXLEN=${MAXLEN:-196608}; MERGE_GPU=${MERGE_GPU:-0}
V3_SHARD_SHA=88e78b0126722a99dcecf26dd7b6cf242860d415f4f74b651e57b18d6abf3b88   # v3rel receipt + final_w18s60 log
W18_SHA=a13961f470a8b804b28f1c065c6b770ba6a0c8f449d554292d3f6ea9f8b6fdb9        # w18s60 adapter_model.safetensors
MERGE_SHA=a4e7788a85e596c5a18f2c9d6540e58a5339082ec0e67ce30f9dfbb325e22258      # merge_adapter.py that built v3
HF_REPO=nokeepai/Inkling-2-Mini-Unbound
HF_FILES="chat_template.jinja config.json generation_config.json hf_quant_config.json $SHARD \
model.safetensors.index.json mtp.safetensors processor_config.json special_tokens_map.json tiktoken/tokenizer.model \
tokenizer.json tokenizer_config.json"
export HF_HUB_DOWNLOAD_TIMEOUT=60 HF_HUB_ENABLE_HF_TRANSFER=0

if [ "$DRY" = 1 ]; then
  echo "dry run: pod_final_v31.sh $NAME (nothing is executed)"
else
  mkdir -p "$LOGS" "$W" "$ST" "$R/serve"
  exec >> "$L" 2>&1
fi
say() { echo "$(date -u +%T) $*"; }
x() { if [ "$DRY" = 1 ]; then printf '+'; printf ' %q' "$@"; echo; else "$@"; fi; }
xo() { local out="$1"; shift; if [ "$DRY" = 1 ]; then printf '+'; printf ' %q' "$@"; echo " > $out 2>&1"; else "$@" > "$out" 2>&1; fi; }
xbg() {   # background a daemon; its PID goes to <out without .log>.pid so a re-run stops only that process
  local out="$1"; shift
  if [ "$DRY" = 1 ]; then printf '+ setsid nohup'; printf ' %q' "$@"; echo " > $out 2>&1 &"
  else setsid nohup "$@" > "$out" 2>&1 < /dev/null & echo $! > "${out%.log}.pid"; fi; }
stop_old() { [ "$DRY" != 1 ] && [ -s "$1" ] && kill "$(cat "$1")" 2> /dev/null; rm -f "$1"; return 0; }
die() { say "FAIL $*"; exit "${2:-1}"; }
sha() { sha256sum "$1" | cut -c1-64; }
stage() {   # $1 step name, $2 function
  if [ "$DRY" != 1 ] && [ -f "$ST/$1.ok" ] && [ "${FORCE:-}" != "$1" ]; then say "PASS $1 (done earlier)"; return 0; fi
  say "step $1"
  "$2" || die "$1" $?
  [ "$DRY" = 1 ] || date -u +%FT%TZ > "$ST/$1.ok"
  say "PASS $1"
}

# ---------------------------------------------------------------- 1 preflight

check_adapter() {   # $1 dir: both files present and matching the SHA256SUMS written on the Mac
  [ -s "$1/adapter_model.safetensors" ] && [ -s "$1/adapter_config.json" ] || { say "adapter files missing in $1"; return 1; }
  [ -f "$1/SHA256SUMS" ] || { say "no SHA256SUMS in $1 (push_final_v31.sh uploads it)"; return 1; }
  (cd "$1" && sha256sum -c --quiet SHA256SUMS) || { say "sha256 mismatch in $1"; return 1; }
}

preflight() {
  if [ "$DRY" = 1 ]; then
    echo "+ check: nvidia-smi -L shows >= 2 GPUs; df /srv >= ${MIN_FREE_GB:-120} GB; sha256 $S/v3stack/merge_adapter.py = ${MERGE_SHA:0:8}..."
    echo "+ check: $A_REF/adapter_model.safetensors sha256 = ${W18_SHA:0:8}...; SHA256SUMS of $A_REF and $A_NEW"
    return 0
  fi
  local n free
  n=$(nvidia-smi -L | wc -l); [ "$n" -ge 2 ] || { say "need 2 GPUs, see $n"; return 1; }
  say "GPUs: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | tr '\n' ';')"
  free=$(df -P -BG /srv | awk 'NR==2 {gsub("G","",$4); print $4}')
  [ "$free" -ge "${MIN_FREE_GB:-120}" ] || { say "only ${free} GB free under /srv (need ${MIN_FREE_GB:-120})"; return 1; }
  [ "$(sha "$S/v3stack/merge_adapter.py")" = "$MERGE_SHA" ] || { say "merge_adapter.py is not the script that built v3"; return 1; }
  check_adapter "$A_REF" && check_adapter "$A_NEW" || return 1
  [ "$(sha "$A_REF/adapter_model.safetensors")" = "$W18_SHA" ] || { say "adapter_w18s60 is not the shipped add-on"; return 1; }
  say "adapters: w18s60 ${W18_SHA:0:12} / $NAME $(sha "$A_NEW/adapter_model.safetensors" | cut -c1-12); ${free} GB free"
}

# ---------------------------------------------------------------- 2 setup

setup() {
  ( xo "$LOGS/pull_merge.log" docker pull -q "$MERGE_IMG"; say "PULL merge image rc=$?" ) &
  ( xo "$LOGS/pull_vllm.log" docker pull -q "$IMG"; say "PULL vllm rc=$?" ) &
  ( x curl -sL -o /usr/local/bin/cloudflared \
      https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 \
    && x chmod +x /usr/local/bin/cloudflared; say "CLOUDFLARED rc=$?" ) &
  xo "$LOGS/pip.log" pip install -q hf_xet "huggingface_hub[cli]"
  wait
  [ "$DRY" = 1 ] && return 0
  docker image inspect "$MERGE_IMG" > /dev/null 2>&1 && docker image inspect "$IMG" > /dev/null 2>&1 \
    && [ -x /usr/local/bin/cloudflared ] && command -v hf > /dev/null
}

# ---------------------------------------------------------------- 3 fetch

fetch_one() {   # $1 local name, $2 revision
  local tmp="$W/$1.download" t0=$SECONDS
  [ "$DRY" != 1 ] && [ -f "$W/$1/model.safetensors.index.json" ] && { say "$1 already under $W"; return 0; }
  x mkdir -p "$tmp"
  # shellcheck disable=SC2086  # HF_FILES is a word list on purpose
  xo "$LOGS/dl_$1.log" hf download "$HF_REPO" $HF_FILES --revision "$2" --local-dir "$tmp" || return 1
  if [ "$DRY" = 1 ]; then echo "+ sha256 of every file -> $W/$1.sha256; mv $tmp $W/$1"; return 0; fi
  [ -f "$tmp/$SHARD" ] && [ -f "$tmp/hf_quant_config.json" ] || { say "$1: download incomplete"; return 1; }
  rm -rf "$tmp/.cache"
  (cd "$tmp" && find . -type f -print0 | sort -z | xargs -0 sha256sum) > "$W/$1.sha256"
  rm -rf "${W:?}/$1"; mv "$tmp" "$W/$1"
  say "$1 = $HF_REPO@$2: $(du -sh "$W/$1" | cut -f1) in $((SECONDS - t0)) s, shard $(grep " ./$SHARD" "$W/$1.sha256" | cut -c1-16)"
}

fetch() { fetch_one v21 v2.1 && fetch_one v3 v3.0; }

# ---------------------------------------------------------------- 4/5 merges (v3's exact command, pod_final.sh)

merge_one() {   # $1 output name under $W, $2 adapter dir
  local out="$1" ad="$2"
  [ "$DRY" != 1 ] && [ -d "$W/$out" ] && [ -f "$W/$out.merge_report.json" ] && { say "merge $out: done earlier"; return 0; }
  x docker rm -f "v31merge_$out" 2> /dev/null
  xo "$LOGS/merge_$out.log" docker run --rm --name "v31merge_$out" --network none --gpus "device=$MERGE_GPU" --cpus 4 \
    -e OMP_NUM_THREADS=4 -v "$W:/w" -v "$S/v3stack:/s:ro" -v "$ad:/adapter:ro" --entrypoint python3 "$MERGE_IMG" \
    /s/merge_adapter.py --base /w/v21 --adapter /adapter --out "/w/$out" --parts attn_experts --device cuda \
    --rounding stochastic --seed 0 || { say "merge $out failed: $(tail -n 1 "$LOGS/merge_$out.log" | cut -c1-200)"; return 1; }
  [ "$DRY" = 1 ] || say "$(grep -m1 MERGE_OK "$LOGS/merge_$out.log" | cut -c1-200)"
}

serving_files_equal() {   # every downloaded file except the shard: v2.1 (what the v3.1 dir links) vs v3.0
  local d
  d=$(diff <(grep -v " ./$SHARD\$" "$W/v21.sha256") <(grep -v " ./$SHARD\$" "$W/v3.sha256"))
  [ -z "$d" ] && { say "serving files other than the shard: v2.1 == v3.0"; return 0; }
  say "serving files differ between v2.1 and v3.0:"; echo "$d"
  [ "${ALLOW_FILE_DIFF:-0}" = 1 ] && { say "ALLOW_FILE_DIFF=1: continuing"; return 0; }
  return 1
}

proof() {
  merge_one proof_w18s60 "$A_REF" || return 1
  if [ "$DRY" = 1 ]; then
    echo "+ require sha256($W/proof_w18s60/$SHARD) == sha256($W/v3/$SHARD) == ${V3_SHARD_SHA:0:16}..."
    echo "+ else: python3 -I $S/v31/shard_diff.py $W/proof_w18s60/$SHARD $W/v3/$SHARD; exit 3"
    echo "+ require the non-shard files of v2.1 == v3.0 ($W/v21.sha256 vs $W/v3.sha256)"
    return 0
  fi
  local got pub
  got=$(sha "$W/proof_w18s60/$SHARD"); pub=$(grep " ./$SHARD\$" "$W/v3.sha256" | cut -c1-64)
  say "proof: re-merged w18s60 $got"
  say "proof: published v3.0   $pub"
  say "proof: v3 build record  $V3_SHARD_SHA"
  if [ "$got" != "$pub" ] || [ "$pub" != "$V3_SHARD_SHA" ]; then
    say "PROOF_FAIL: the merge path does not reproduce v3.0; per-tensor diff:"
    python3 -I "$S/v31/shard_diff.py" "$W/proof_w18s60/$SHARD" "$W/v3/$SHARD"
    return 3
  fi
  serving_files_equal || return 3
  say "PROOF_PASS: merge_adapter.py ${MERGE_SHA:0:8} + image ${MERGE_IMG##*:} reproduces v3.0 byte for byte"
  [ "${KEEP_PROOF:-0}" = 1 ] || rm -rf "${W:?}/proof_w18s60"
}

merge_new() {
  merge_one "v31_$NAME" "$A_NEW" || return 1
  [ "$DRY" = 1 ] && return 0
  say "v3.1 ($NAME) shard sha256 $(sha "$W/v31_$NAME/$SHARD")"
  python3 -I -c 'import json,sys; r=json.load(open(sys.argv[1])); print("survival_all", r.get("survival_all"), "verify", r.get("verify"))' \
    "$W/v31_$NAME.merge_report.json"
}

# ---------------------------------------------------------------- 6 serve (pod_mine.sh flags)

serve() {
  local COMMON=(--host 127.0.0.1 --max-num-seqs 32 --gpu-memory-utilization 0.92 --max-model-len "$MAXLEN"
                --trust-remote-code --reasoning-parser inkling --tool-call-parser inkling --enable-auto-tool-choice)
  local arms=("0 v3 $W/v3 inkling-v3 9001 8001" "1 v31 $W/v31_$NAME inkling-v31 9002 8002") a g tag dir model port lb url
  if [ "$DRY" = 1 ]; then echo "+ API key -> $R/serve/key (sk-inkling-..., chmod 600)"
  elif [ ! -s "$R/serve/key" ]; then
    python3 -c 'import secrets;print("sk-inkling-"+secrets.token_urlsafe(24))' > "$R/serve/key"; chmod 600 "$R/serve/key"
  fi
  for a in "${arms[@]}"; do
    read -r g tag dir model port lb <<< "$a"
    x docker rm -f "v31srv_$tag" 2> /dev/null
    x docker run -d --name "v31srv_$tag" --gpus "\"device=$g\"" --ipc=host --network host -v "$dir:/model:ro" "$IMG" /model \
      --port "$port" "${COMMON[@]}" --served-model-name "$model"
  done
  for a in "${arms[@]}"; do
    read -r g tag dir model port lb <<< "$a"
    if [ "$DRY" != 1 ]; then
      for _ in $(seq 1 90); do curl -sf "localhost:$port/health" > /dev/null && break; sleep 10; done
      curl -sf "localhost:$port/health" > /dev/null || { docker logs "v31srv_$tag" 2>&1 | tail -n 40 > "$LOGS/vllm_fail_$tag.log"
        say "vLLM $tag did not come up: $LOGS/vllm_fail_$tag.log"; return 1; }
      say "UP $tag ($model) on GPU $g port $port"
    fi
    stop_old "$LOGS/lb_$tag.pid"; stop_old "$LOGS/cf_$tag.pid"
    xbg "$LOGS/lb_$tag.log" python3 "$S/v11b/lb_proxy.py" "$lb" "$R/serve/key" "$port"
    xbg "$LOGS/cf_$tag.log" cloudflared tunnel --no-autoupdate --url "http://localhost:$lb"
  done
  [ "$DRY" = 1 ] && { echo "+ wait for both tunnels; log URL_V3 / URL_V31; SERVE_READY"; return 0; }
  for a in "${arms[@]}"; do
    read -r g tag dir model port lb <<< "$a"
    url=""
    for _ in $(seq 1 30); do url=$(grep -oE 'https://[a-z0-9-]+\.trycloudflare\.com' "$LOGS/cf_$tag.log" | head -n 1); [ -n "$url" ] && break; sleep 2; done
    [ -n "$url" ] || { say "no tunnel URL for $tag (see $LOGS/cf_$tag.log)"; return 1; }
    say "URL_$(echo "$tag" | tr a-z A-Z) $url"
  done
}

stage preflight preflight
stage setup setup
stage fetch fetch
stage proof proof
stage "merge_$NAME" merge_new
serve || die serve
say "SERVE_READY $NAME (key: $R/serve/key; from the Mac: scripts/v31/mac_final_v31.sh <URL_V3> <URL_V31> <local key file>)"
