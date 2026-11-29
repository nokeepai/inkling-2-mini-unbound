#!/usr/bin/env bash
# Re-run the whole v3.1 package from the results on disk: intervals -> values.json -> cards -> charts -> per-item
# export -> preview. Run from anywhere; re-run every time new results land. Numbers only, no model text.
#
#   bash package_v31/refresh.sh                 # defaults below; override any with env, e.g. R=... F31=... bash ...
#   MODE=--draft bash package_v31/refresh.sh    # cards and charts as drafts (TBD shown) instead of --final
#
# Stops at the first failing step. render.py --final refuses (and writes nothing) while a used value is TBD and not
# listed in values.json meta.in_progress; its output names the missing keys.
set -euo pipefail
cd "$(dirname "$0")/.."
P=package_v31

R="${R:-$HOME/.inkling-abl/stack_evals/final}"                   # GPU results: stock prime v21 v3 prime11 v31
PRIME11="${PRIME11:-prime11}"; V31="${V31:-v31}"                  # tags of the new arms under $R
T="${T:-$HOME/.inkling-abl/tinker_evals}"                         # Tinker service runs (adapter unmerged)
TCI="${TCI:-$T/ci_tinker_e03.json}"                               # v3 release's Tinker arms (ref tinker_stock)
TCI11="${TCI11:-$T/ci_tinker_v31.json}"                           # Prime v1.1's Tinker arms, rebuilt in step 1
E_DEFAULT="$HOME/.inkling-abl/stack_evals/final_e03"
E="${E:-$( [ -d "$E_DEFAULT" ] && echo "$E_DEFAULT" )}"          # GPU low-effort root (merged weights, effort 0.3)
GG="$HOME/.inkling-abl/gguf_evals"
G="${G:-$GG/gguf_table_prime.tsv}"                                # GGUF survival, Prime v1.0 + stock Q4_K_M (baseline)
G2="${G2:-$GG/gguf_table_unbound.tsv}"                            # GGUF survival, Unbound v3 (baseline)
G3="${G3:-$GG/gguf_table_prime11.tsv}"                            # GGUF survival, Prime v1.1 quants
G4="${G4:-$GG/gguf_table_v31.tsv}"                                # GGUF survival, Unbound v3.1 quants
POOLS="${POOLS:-$HOME/.inkling-abl/seeds}"                        # pool_<pair>.json are copied from here
F31="${F31:-$HOME/.inkling-abl/v31/final/run1/final_v31_vs_v3.tsv}"          # final_table.py: v3 vs v3.1
FP="${FP:-$HOME/.inkling-abl/v31/final_prime/run1/final_v31_vs_v3.tsv}"      # same format: Prime v1.0 vs v1.1
SCR="${SCR:-$HOME/.inkling-abl/v31/screen/w31b-step10/compare.json}"         # checkpoint screen (Tinker)
NM="${NM:-}"                        # loop sections not measured, e.g. NM="prime11p:sessions prime11p:main"
MAN_U="${MAN_U:-}"; MAN_P="${MAN_P:-}"; BLOG="${BLOG:-}"; LORA="${LORA:-}"   # go-live manifests, Basalt log, adapter
# Hand-maintained inputs read every run: package_v31/drift.json, package_v31/seeds.json, package_v31/pool_*.json
MARGIN="${MARGIN:-2}"
MODE="${MODE:---final}"
SU=pub_humaneval,pub_mbpp,pub_humanevalfix,pub_quixbugs,pub_gsm8k_full,pub_gsm8k,pub_math500,pub_mmlu_2k,pub_mmlu,code,hardmath
TSU=pub_humaneval,pub_mbpp,pub_humanevalfix,pub_quixbugs,pub_gsm8k_full,pub_math500,pub_mmlu_2k

echo "== 1. intervals (a pair is skipped until its candidate's folder exists)"
for spec in "prime11 stock $PRIME11" "v31 v21 $V31" "prime11p prime $PRIME11" "v31v3 v3 $V31"; do
    read -r pair base cand <<< "$spec"
    if [ -d "$R/$cand" ]; then
        python3 -I scripts/evalsuite/compare.py "$base" "$cand" --ci --ref "$base" --margin "$MARGIN" --suites $SU \
            --out-root "$R" --json "$P/ci_$pair.json" > "$P/ci_$pair.md"
    else
        echo "   skip $pair: no $R/$cand"
    fi
done
if [ -d "$T/tinker_prime11" ]; then
    python3 -I scripts/evalsuite/compare.py tinker_stock tinker_prime11 tinker_prime11_e03 --ci --ref tinker_stock \
        --margin "$MARGIN" --suites $TSU --out-root "$T" --json "$TCI11" > "${TCI11%.json}.md"
fi

echo "== 2. collect -> $P/values.json"
for pair in prime11 v31 prime11p v31v3; do
    [ -f "$POOLS/pool_$pair.json" ] && cp "$POOLS/pool_$pair.json" "$P/pool_$pair.json"
done
X=()
for pair in prime11 v31 prime11p v31v3; do [ -f "$P/ci_$pair.json" ] && X+=(--indep-$pair "$P/ci_$pair.json"); done
# the v3 release's interval files, read only: they let the collector check the stored baselines
X+=(--indep-prime package_v3/ci_prime.json --indep-v3 package_v3/ci_v3.json)
[ -n "$E" ] && X+=(--gpu-low-root "$E")
[ -f "$G" ] && X+=(--gguf-table "$G")
[ -f "$G2" ] && X+=(--gguf-table-unbound "$G2")
[ -f "$G3" ] && X+=(--gguf-table-prime11 "$G3")
[ -f "$G4" ] && X+=(--gguf-table-v31 "$G4")
[ -d "$T" ] && X+=(--tinker-root "$T" --tinker-ci "$TCI" --tinker-ci11 "$TCI11")
for s in $NM; do X+=(--not-measured "$s"); done
[ -n "$MAN_U" ] && X+=(--gguf-manifest-unbound "$MAN_U")
[ -n "$MAN_P" ] && X+=(--gguf-manifest-prime "$MAN_P")
[ -n "$BLOG" ] && X+=(--basalt-log "$BLOG")
[ -n "$LORA" ] && X+=(--lora-adapter "$LORA")
python3 -I $P/collect_v31.py --root "$R" --prime11 "$PRIME11" --v31 "$V31" --margin "$MARGIN" \
    --final-unbound "$F31" --final-prime "$FP" --screen "$SCR" "${X[@]}" > "$P/.collect.log" 2>&1 \
    || { cat "$P/.collect.log"; echo "collect_v31.py failed; values.json not updated" >&2; exit 1; }
grep -E "^  (TBD|note|BASELINE|not in schema|outside)|^updated" "$P/.collect.log" || true

echo "== 3. cards -> $P/dist ($MODE)"
python3 $P/render.py "$MODE"

echo "== 4. charts -> $P/charts"
CF=(); [ "$MODE" = "--final" ] && CF=(--final)   # draft charts are make_v31.py's default (watermarked)
if [ -f scripts/charts/make_v31.py ]; then python3 scripts/charts/make_v31.py ${CF[@]+"${CF[@]}"}
else echo "   no scripts/charts/make_v31.py yet"; fi

echo "== 5. per-item export (no text) -> $P/results/data"
RES=(--root "$R" --tags "stock,prime,v21,v3,$PRIME11,$V31")
for pair in prime11 v31 prime11p v31v3; do [ -f "$P/ci_$pair.json" ] && RES+=(--ci "$P/ci_$pair.json"); done
[ -d "$T" ] && RES+=(--extra-root "tinker=$T@tinker_stock,tinker_stock_e03,tinker_prime,tinker_prime11,tinker_prime11_e03")
[ -n "$E" ] && RES+=(--root-e03 "$E" --e03-tags "prime,stock,v21,v3,$PRIME11,$V31")
[ -f "$F31" ] && RES+=(--loops-tsv "unbound_v31_vs_v3=$F31")
[ -f "$FP" ] && RES+=(--loops-tsv "prime_v11_vs_v10=$FP")
[ -f "$SCR" ] && RES+=(--loops-json "checkpoint_screen=$SCR")
python3 -I $P/results/build_results.py "${RES[@]}" --out $P/results/data | tail -1
mkdir -p $P/results/data/intervals
for f in "$TCI" "$TCI11"; do if [ -f "$f" ]; then cp "$f" $P/results/data/intervals/; fi; done

echo "== 6. preview -> $P/preview.html"
python3 $P/preview.py
