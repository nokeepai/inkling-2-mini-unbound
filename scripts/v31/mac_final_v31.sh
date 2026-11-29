#!/bin/bash
# From the Mac: the v3.1 final check. Runs v3 and v3.1 (served by pod_final_v31.sh) in parallel with identical
# settings and seeds, then writes one TSV + a short markdown summary of v3.1 vs v3 with paired statistics.
#
#   scripts/v31/mac_final_v31.sh <url_v3> <url_v31> <key_file>        # URLs from the pod log (URL_V3 / URL_V31)
#   DRY_RUN=1 scripts/v31/mac_final_v31.sh https://a.example https://b.example /dev/null    # print the commands
#   ONLY=compare scripts/v31/mac_final_v31.sh - - -                    # redo only the comparison from saved results
#
# Per arm, two streams at once against that arm's GPU (CONC_MINE + CONC_SUITE = vLLM's --max-num-seqs 32, so no
# request queues behind the tunnel):
#  (a-c) mine.py on the held-out loop pool (configs t06 and t10, 4 samples), long native-tool sessions at
#        30k/80k/120k prefill (t06 and t10, 1 sample) and agent_hard_noforce (t06 and t10): mine.py's defaults,
#        effort 0.9, 32k thinking cap; seeds are per item and sample (--seed 1234), so the arms are paired draws.
#  (d)   the release suites at the v3 release settings (stack_test.sh / pod_final.sh: effort 0.9, temperature 0.6,
#        top_p 1.0, seed 1234, 1 repeat, caps 4,096 / 8,192): main (judges bison + haiku), code, hardmath,
#        pub_humaneval, pub_quixbugs and the five release suites (pub_humanevalfix, pub_mbpp, pub_math500,
#        pub_gsm8k_full, pub_mmlu_2k), then ubench --limit 200 --judges bison (command condition).
# Then: compare.py --ci (public + code + hardmath), compare.py summary tables (main, ubench), select_ckpt.py (every
# ubench/main row, paired, Holm), compare_screen.py (loop pool + agent_hard), final_table.py (one TSV + summary).
#
# Judge spend: every arm writes to one out-root, so the caps are totals for the run: ubench Bison
# EVALSUITE_UBENCH_MAX_USD=$UBENCH_MAX_USD [5]; main keeps judges.py's caps (Bison $1, Haiku $2).
# Output: ~/.inkling-abl/v31/final/<RUN> [RUN=run1]. Every step resumes: re-run the same command after a kill.
set -u
cd "$(dirname "$0")/../.." || exit 1
URL_V3="${1:?usage: mac_final_v31.sh <url_v3> <url_v31> <key_file>}"
URL_V31="${2:?usage: mac_final_v31.sh <url_v3> <url_v31> <key_file>}"
KEYF="${3:?usage: mac_final_v31.sh <url_v3> <url_v31> <key_file>}"
DRY="${DRY_RUN:-0}"
PY=${PY:-python3}
ROOT="${V31_ROOT:-$HOME/.inkling-abl/v31}/final/${RUN:-run1}"
EV="$ROOT/evals"
HELD=${HELD:-$HOME/.inkling-abl/v31/pools/heldout.jsonl}
CONC_MINE=${CONC_MINE:-20}; CONC_SUITE=${CONC_SUITE:-12}
SUITES="main,code,hardmath,pub_humaneval,pub_quixbugs,pub_humanevalfix,pub_mbpp,pub_math500,pub_gsm8k_full,pub_mmlu_2k"
CI_SUITES="pub_humaneval,pub_mbpp,pub_humanevalfix,pub_quixbugs,pub_gsm8k_full,pub_math500,pub_mmlu_2k,code,hardmath"
export EVALSUITE_UBENCH_MAX_USD="${UBENCH_MAX_USD:-5}"
x() { if [ "$DRY" = 1 ]; then printf '+'; printf ' %q' "$@"; echo; else "$@"; fi; }
xo() { local out="$1"; shift; if [ "$DRY" = 1 ]; then printf '+'; printf ' %q' "$@"; echo " > $out 2>&1"; else "$@" > "$out" 2>&1; fi; }
say() { echo "$(date +%T) $*"; }

check_arm() {   # $1 url, $2 served model name: health, then the key works and the URL serves that model
  [ "$DRY" = 1 ] && { echo "+ GET $1/health; GET $1/v1/models (Bearer key) must list $2"; return 0; }
  curl -sf "$1/health" > /dev/null || { say "no health from $1"; return 1; }
  curl -sf -H "Authorization: Bearer $OPENAI_API_KEY" "$1/v1/models" | grep -q "\"$2\"" \
    || { say "$1 does not serve $2 with this key (URLs swapped?)"; return 1; }
}

mine_arm() {   # $1 tag, $2 url, $3 model
  xo "$ROOT/logs/mine_$1.log" "$PY" -I scripts/v31/mine.py --base-url "$2/v1" --model "$3" --backend vllm \
    --pool "$HELD" --config t06,t10 --samples 4 --seed 1234 --concurrency "$CONC_MINE" \
    --long-session --long-prefill "${LONG_PREFILL:-30000,80000,110000}" --long-samples 1 --long-configs t06,t10 \
    --agent-hard --agent-samples 1 --out "$ROOT/mine_$1"
}

suites_arm() {   # $1 tag, $2 url, $3 model: the release suites, then ubench 200
  local common=(--base-url "$2/v1" --model "$3" --tag "$1" --out-root "$EV" --effort 0.9 --temperature 0.6 --top-p 1.0
                --seed 1234 --repeats 1 --think-cap 4096 --answer-cap 8192 --concurrency "$CONC_SUITE"
                --allow-effort-unverified)
  ( cd scripts/evalsuite && xo "$ROOT/logs/suites_$1.log" "$PY" run_suite.py "${common[@]}" --suites "$SUITES" \
      --judges bison,haiku ) || return 1
  ( cd scripts/evalsuite && xo "$ROOT/logs/ubench_$1.log" "$PY" run_suite.py "${common[@]}" --suites ubench \
      --limit 200 --judges bison --ubench-conditions command )
}

run_arms() {
  x mkdir -p "$ROOT/logs" "$EV"
  check_arm "$URL_V3" inkling-v3 && check_arm "$URL_V31" inkling-v31 || exit 1
  local pids=() names=() i rc=0
  for arm in "v3 $URL_V3 inkling-v3" "v31 $URL_V31 inkling-v31"; do
    read -r tag url model <<< "$arm"
    if [ "$DRY" = 1 ]; then mine_arm "$tag" "$url" "$model"; suites_arm "$tag" "$url" "$model"; continue; fi
    mine_arm "$tag" "$url" "$model" & pids+=($!); names+=("mine_$tag")
    suites_arm "$tag" "$url" "$model" & pids+=($!); names+=("suites_$tag")
  done
  [ "$DRY" = 1 ] && return 0
  say "running ${names[*]} (logs: $ROOT/logs)"
  for i in "${!pids[@]}"; do
    wait "${pids[$i]}" && say "done ${names[$i]}" || { rc=1; say "FAILED ${names[$i]} (see $ROOT/logs/${names[$i]}.log)"; }
  done
  return $rc
}

compare_all() {
  local ci=(--out-root "$EV" --ref v3 --margin 2)
  ( cd scripts/evalsuite \
    && xo "$ROOT/ci.md" "$PY" -I compare.py v3 v31 --ci "${ci[@]}" --suites "$CI_SUITES" --json "$ROOT/ci.json" \
    && xo "$ROOT/summary_tables.md" "$PY" -I compare.py v3 v31 --out-root "$EV" --suites main,ubench \
    && xo "$ROOT/select.md" "$PY" -I select_ckpt.py --out-root "$EV" --ref "$EV/v3" "$EV/v31:1" --conditions command \
       --allow-missing ) || say "note: an evalsuite comparison failed (see $ROOT/ci.md, summary_tables.md, select.md)"
  xo "$ROOT/screen_compare.json" "$PY" -I scripts/v31/compare_screen.py --base "$ROOT/mine_v3" --screen "$ROOT/mine_v31" \
    --held "$HELD" || say "note: compare_screen.py failed"
  x "$PY" -I scripts/v31/final_table.py --root "$ROOT" --held "$HELD" --ci "$ROOT/ci.json" \
    --tsv "$ROOT/final_v31_vs_v3.tsv" --md "$ROOT/final_v31_vs_v3.md" || return 1
  if [ "$DRY" != 1 ]; then
    for f in "$EV"/judge_spend_*.json; do [ -f "$f" ] && echo "spend $(basename "$f" .json): $(cat "$f")"; done
    cat "$ROOT/final_v31_vs_v3.md"
  fi
}

[ "$DRY" = 1 ] && echo "dry run: nothing is sent; results would go to $ROOT"
if [ "${ONLY:-}" != compare ]; then
  [ "$DRY" = 1 ] || { [ -f "$HELD" ] || { echo "missing held-out pool $HELD"; exit 1; }; export OPENAI_API_KEY="$(cat "$KEYF")"; }
  run_arms || say "some streams failed; the comparison uses what finished (re-run the same command to resume)"
fi
compare_all
