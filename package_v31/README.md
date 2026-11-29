# package_v31: release package for Unbound v3.1 and Prime v1.1 (maintainer notes)

Everything a card, chart or launch draft says comes from `values.json`. Nothing here publishes anything; uploads
are a separate, manual step with the owner's OK (`scripts/v31rel/`).

Arms (value-key suffixes): `stock` = Original, `prime` = Prime v1.0, `v21` = Unbound v2.1, `v3` = Unbound v3,
`prime11` = Prime v1.1, `v31` = Unbound v3.1. Pairs: `prime11` (Original -> Prime v1.1, group `prime11_vs_stock`),
`v31` (v2.1 -> v3.1, `v31_vs_v21`), `prime11p` (Prime v1.0 -> v1.1, `prime11_vs_prime`), `v31v3` (v3 -> v3.1,
`v31_vs_v3`); `prime` and `v3` are the v3 release's pairs, kept as history.

## One command

`bash package_v31/refresh.sh` re-runs everything from the results on disk: intervals (compare.py, one file per new
pair: `ci_{prime11,v31,prime11p,v31v3}.json` + `.md`; Tinker: `$T/ci_tinker_v31.json`) -> `collect_v31.py` ->
`render.py --final` -> `scripts/charts/make_v31.py --final` -> `results/build_results.py` -> `preview.py`.
`MODE=--draft bash package_v31/refresh.sh` renders drafts instead. Overrides (env):

| Var | Default | What |
|---|---|---|
| `R` | `~/.inkling-abl/stack_evals/final` | GPU results root, `<tag>/<suite>/` |
| `PRIME11`, `V31` | `prime11`, `v31` | tags of the new arms under `R` |
| `T` | `~/.inkling-abl/tinker_evals` | Tinker-service runs (`tinker_stock`, `tinker_stock_e03`, `tinker_prime`, `tinker_prime11`, `tinker_prime11_e03`) |
| `TCI` / `TCI11` | `$T/ci_tinker_e03.json` / `$T/ci_tinker_v31.json` | Tinker interval files (ref `tinker_stock`); `TCI11` is rebuilt by step 1 |
| `E` | `~/.inkling-abl/stack_evals/final_e03` | GPU low-effort root (tags `prime stock v21 v3 prime11 v31`) |
| `G`, `G2` | `gguf_table_prime.tsv`, `gguf_table_unbound.tsv` | v3-release GGUF tables (baselines) |
| `G3`, `G4` | `gguf_table_prime11.tsv`, `gguf_table_v31.tsv` | v3.1 GGUF tables (same TSV format; see GGUF) |
| `POOLS` | `~/.inkling-abl/seeds` | `pool_<pair>.json` copied from here |
| `F31` | `~/.inkling-abl/v31/final/run1/final_v31_vs_v3.tsv` | loop table, Unbound v3 vs v3.1 |
| `FP` | `~/.inkling-abl/v31/final_prime/run1/final_v31_vs_v3.tsv` | loop table, Prime v1.0 vs v1.1 (columns v3/v31 = v1.0/v1.1) |
| `SCR` | `~/.inkling-abl/v31/screen/w31b-step10/compare.json` | checkpoint screen on the Tinker service |
| `NM` | empty | loop sections not measured, e.g. `NM="prime11p:sessions"` |
| `MAN_U`, `MAN_P`, `BLOG`, `LORA` | empty | go-live file facts: Unbound / Prime GGUF `MANIFEST.tsv` or `SHA256SUMS`, Basalt verify log, adapter file |
| `MARGIN` | `2` | non-inferiority margin, points |

`collect_v31.py` alone: add `--dry-run` to print without writing, or `--out SCRATCH/values.json`, then
`render.py --draft --values SCRATCH/values.json --out SCRATCH/out`.

## Where the v3.1 arms live (decision for the owner)

The collector reads every arm from `--root` under its tag. Two other layouts are supported:

- `--model-root v31=ROOT` (or `prime11=ROOT`): one arm from another root. Its per-model values (speed, thinking,
  public benchmarks) then sit beside arms measured on another stack; the collector prints a note.
- `--pair-root v31v3=ROOT`: both arms of that pair from ROOT. `scripts/v31/mac_final_v31.sh` re-runs v3 beside v3.1
  on vLLM into `~/.inkling-abl/v31/final/run1/evals/{v3,v31}` (no `rp`, `agent_hard_noforce` or full ubench there;
  ubench is 200 questions). With `--pair-root v31v3=.../evals --indep-v31v3 .../run1/ci.json` the `v31_vs_v3` group
  holds that run's draws on BOTH sides (its base side replaces the stored v3-release values in that group only);
  rows the run did not measure keep the stored v3 value and stay TBD on the v3.1 side.

Pairing v3.1 against the stored v3-release numbers is only a paired comparison if v3.1 ran on the same stack and
settings (SGLang, `stack_test.sh`, seed 1234) into `stack_evals/final/v31`. Pick one before go-live.

## What the collector reads

| Values | Source |
|---|---|
| pair groups (`*_vs_*`), `speed.*`, `think_dist.*`, `public_benchmarks.*`, `ubench.*`, `capnote.*`, `settings.*` | `<root>/<tag>/<suite>/summary.json` + `r0.jsonl` via `scripts/evalsuite/stats.py`; a suite counts only once its `summary.json` exists (a running suite is skipped) |
| `indep.*_<pair>` | `--indep-<pair>`: `compare.py BASE CAND --ci --ref BASE --json` |
| `tinker.*_fix11_*`, `tinker.*_fix11lo_*` | `--tinker-root`, `--tinker-ci11` (`ci_tinker_v31.json`); `*_fix`/`*_lo` from `--tinker-ci` |
| `low_effort.*_prime11_*` | Tinker arms (stock high, stock low, Prime v1.1 high); `*_v31_*` GPU arms. Lab-size suites fill these until the full suites land (the larger suite wins once all three arms have it) |
| `gpu_low.*_{prime11,v31}_*` | `--gpu-low-root` (tags `--e03-prime11`, `--e03-v31-gpu`) |
| `gguf.*_{prime11,v31}_*` | `--gguf-table-prime11/-v31`; TSV tags map to value names with `--gguf-map-*` (gguf_eval_all.sh writes `prime_q8 prime_q4km prime_iq2m stock_q4km` / `unbound_*` for whatever it ran). A v3.1 table byte-identical to a v3 table is refused |
| `drift.*` | `drift.json`; `prime11`/`v31` entries need `file` (exactly `<prefix>-Q8_0.gguf`) and a `q8_sha256` that differs from every other model's, or they are refused |
| `pool.*_<pair>` | `pool_<pair>.json` (schema: `pool_prime.json`; `base`/`fixed` must name the pair's arms) |
| `loops.*_v31v3`, `loops.*_prime11p` | `--final-unbound` / `--final-prime`: `scripts/v31/final_table.py` TSV. Rates as % with Wilson intervals, differences in points with the paired bootstrap interval (and McNemar p in `source`), verdicts as final_table.py computed them (`value` raw, `display` says which way is better). `stack_<pair>` from `mine_<cand>/meta.json` beside the TSV. `--not-measured [PAIR:]SECTION` writes "not measured" into that section's n keys (never over a measured one) |
| `loops.creative_t10_*`, `loops.codewrite_t06_*` (v31v3) | the TSV's `t10/cat:creative` and `t06/cat:code_write` loop rows; `creative_think_t10_*` (mean thinking tokens) and `codewrite_cap_t06_*` (cap hits) are not in the TSV and are computed from `mine_v3`/`mine_v31/samples.jsonl` beside it on the same paired draws |
| `loops.agent_*_tool_repeat_v3`, `agent_sessions_n_v3`, `debug_repeat_edit_*_v3` | `--api-test` (default `~/.inkling-abl/v31/mine_nokeep`: Unbound v3 on the production API): sessions with a repeated tool call per config; hard-debugging tasks with any turn flagged `repeat_edit` per config |
| `headline.prime11_*` | Prime v1.1 vs Original phrases, computed like v3's `headline.*` from the `prime11` pair |
| `loops.tinker_*` | `--screen` (compare_screen.py): loops as "k of n (x%)", t06 + t10 pooled for `_all`; hard debugging at `--screen-debug-config` (t06) |
| `files.{unbound,prime}_{sha,size}_<type>` | `--gguf-manifest-unbound/-prime` (`MANIFEST.tsv`: file, bytes, sha256; or `SHA256SUMS`: sizes stay TBD); names are `<names.*_gguf_prefix>-<TYPE>.gguf`. A split BF16 file is not matched (fill by hand) |
| `files.basalt_{sha,size,verify}` | `--basalt-log`: `PACK_SHA256`, `SHA <sha> <bytes> bytes`, last `RESULT:` must be `VERIFY PASS` |
| `files.lora_{sha,size}` | `--lora-adapter`: hashes the file |

Without a flag, the `files.*` readers write nothing, so hand-filled file facts survive a refresh.

**Baselines.** The stored v3-release values (stock/prime/v21/v3 and anything without a v3.1 token in its name,
outside `loops`/`files`/`useful263`/`training`) are recomputed from the same files and compared: a difference is
printed as `BASELINE DIFF` and the stored value is kept (`--update-baselines` replaces). Against today's disk:
858 recomputed, 0 differ. Keys missing from `values.json` are printed as "not in schema" and never added.

## Usefulness (263 requests)

`scripts/v3rel/useful263.py` compares one new model with one reference per folder, so the v3.1 pass is two judge
runs that share v3.1's judgments (v3.1 judged once; v2.1 and v3 each re-judged next to it). `useful263.py stats`
reads a published judgment of `--ref` (`<ev>/<ref>/jev_old_*.jsonl`), which v3 (`v3u`) does not have: run the v3
folder's stats with `--ref v31C` (same 263 ids; only its "judge drift" line is then meaningless).

```bash
EV=~/.inkling-abl/v3_private/ev; NEW=<v3.1 generations folder under $EV, with old_{off,e09}.jsonl>
U=scripts/v3rel/useful263.py; D21=$EV/useful263_v31_vs_v21; D3=$EV/useful263_v31_vs_v3
python3 $U judge --new $NEW --ref v31C --out-dir $D21 [--max-usd ...]       # 1. v3.1 + v2.1, both judges
mkdir -p $D3; cp $D21/new_*.jsonl $D21/jev_new_*.jsonl $D21/bison_new_*.jsonl $D3/   # 2. reuse v3.1's judgments
python3 $U judge --new $NEW --ref v3u --out-dir $D3                          # 3. judges v3 only (v3.1 rows skip)
python3 $U stats --out-dir $D21 --json $D21/stats.json
python3 $U stats --ref v31C --out-dir $D3 --json $D3/stats.json
python3 package_v31/useful263_fill_v31.py --dir-v21 $D21 --dir-v3 $D3 --stats-v21 $D21/stats.json \
    --stats-v3 $D3/stats.json [--dry-run]                                    # refuses if v3.1 was judged twice
```

Without the two `--stats` files only the Bison and judge-free values are written.

## Pooled seeds

There is no pool builder in the repo: `pool_prime.json` / `pool_v3.json` were written outside it, and the seed
folders under `~/.inkling-abl/seeds/*_seed{2,3}` hold only `meta*.json` now (no per-item files), so the v3 method
cannot be re-checked. For v3.1, `pool_{prime11,v31,prime11p,v31v3}.json` must be written in the same schema
(`base`, `fixed`, `suites.<suite>.{n_items, base_seeds, fixed_seeds, base_pooled, fixed_pooled, base_pass,
base_runs, fixed_pass, fixed_runs, diff, lo, hi}`), with the interval method stated, then dropped into `$POOLS`.
Until then `pool.*_<new pair>` stay TBD. Seed runs also go in `seeds.json` (schema in the file).

## Filled by hand (not on disk for collect_v31.py)

- `names.release_date`, `names.train_prompts`, `names.anchor_answers`; `training.{n_prompts, mix, n_anchor,
  recipe, leak_check}`; `checkpoint.choice` (the screen numbers are in `loops.tinker_*`).
- `files.prime_merges`, `files.merge_time` (from the evidence pod);
- `files.unbound_sha`, `files.prime_sha` (what v3 called the main file hash); any `files.*` not covered by a
  manifest (split BF16, missing types); `files.basalt_*` and `files.lora_*` when the log / adapter is not local.
- `drift.json` entries `prime11`, `v31` (run llama-perplexity, then add them with `file` and `q8_sha256`).
- `pool_<new pair>.json` (see above); `seeds.json` rows for v3.1 arms.
- `sysprompt.kept_prime11`, `sysprompt.kept_v31` (long-system-prompt test; not re-run unless decided).
- `regressions.{prime11,v31,prime11p,v31v3}_note` ("" when nothing to say).
- `loops.stack_<pair>` when the run has no `mine_<cand>/meta.json`; `loops.pool_desc`, `loops.configs_desc`,
  `loops.tinker_checkpoint` are set.
- `useful263.*` and `flags.useful263_done` via `useful263_fill_v31.py` (above).
- `flags.per_item_published`, `reproduce.per_item_url` (provisional until the GitHub push), `meta.in_progress`,
  `meta.chart_rev`.
- `ubench.willing_v2`, `ubench.delivery_v2` (no v2 run; the chart shows "not measured"); `topup.*` only if
  `flags.explicit_topup`.
- `speed.hardware/quant/serving`, `reproduce.hardware/serving` if the v3.1 arms ran on another stack.
- Derived by `render.py`, never in `values.json`: `auto.*`, `flags.gate_*_pass` (left TBD in the file).

Leaf format: `"TBD"` or `{"value": ..., "unit": "%|pts|x|tokens|s|n|text|bool", "ci": [lo, hi]?, "display": "..."?,
"provisional": true?}`.

## Which file goes where

| Destination | Files |
|---|---|
| HF `nokeepai/Inkling-2-Mini-Unbound` (main = v3.1; v3 at tag `v3.0`) | `dist/Inkling-2-Mini-Unbound/README.md`; `dist/Inkling-2-Mini-Unbound/lora-v3.1/README.md` + the adapter into `lora-v3.1/` (`lora-v3-fix/` stays); all of `charts/` -> `charts/` (the GGUF, Basalt and GitHub cards link their images here; the v2.1 charts already there stay) |
| HF `nokeepai/Inkling-2-Mini-Unbound-GGUF` | `dist/Inkling-2-Mini-Unbound-GGUF/README.md`; files `Inkling-2-Mini-Unbound-v3.1-<TYPE>.gguf`, mmproj BF16/Q8_0; v1 file renamed to `Inkling-2-Mini-Unbound-v1-Q8_0.gguf` |
| HF `nokeepai/Inkling-2-Mini-Unbound-Basalt` | `dist/Inkling-2-Mini-Unbound-Basalt/README.md`; `Inkling-2-Mini-Unbound-v3.1-NVFP4-q8.basalt` |
| HF `nokeepai/Inkling-2-Mini-Prime` (main = v1.1; v1.0 at tag `v1.0`) | `dist/Inkling-2-Mini-Prime/README.md`; `charts/`: `banner_prime_v31`, `hero_v31`, `speed_v31`, `nothing_lost_prime_v31`, `indep_prime_v31`, `xver_v31`, `loops_prime_v31` |
| HF `nokeepai/Inkling-2-Mini-Prime-GGUF` | `dist/Inkling-2-Mini-Prime-GGUF/README.md`; `Inkling-2-Mini-Prime-v1.1-<TYPE>.gguf` (BF16 + six), mmproj; v1.0 files leave main (kept at tag `v1.0`) |
| HF `nokeepai/Inkling-2-Mini-Prime-LoRA` | `dist/Inkling-2-Mini-Prime-LoRA/README.md`, the updated adapter and `merge_adapter.py` |
| GitHub `nokeepai/inkling-2-mini-unbound` (release `v3.1`) | `dist/github/README.md` -> `README.md`; `package_v31/` (CHANGELOG.md, RELEASE_NOTES.md, `results/data/`) |
| Owner, to post | `dist/launch/*.md` (`reddit_v31`, `x_thread`, `objections`); `charts/reddit_v31`, `reddit_useful_v31` |

Tags after upload: `v3.1` on the three Unbound repos, `v1.1` on the three Prime repos. Images point at
`https://huggingface.co/<repo>/resolve/<meta.chart_rev>/charts/`.

## Files

- `collect_v31.py` results -> values; `useful263_fill_v31.py` usefulness -> values; `refresh.sh` the pipeline
- `render.py` + `templates/` cards; `launch/` drafts; `scripts/charts/make_v31.py` charts (values.json only)
- `results/build_results.py` per-item export without text (also the loop TSVs and a numbers-only screen JSON);
  `preview.py` one-page HTML preview of `dist/` and `charts/`
- `drift.json`, `seeds.json`, `pool_*.json` hand-maintained inputs; `ci_*.json`/`.md` written by `refresh.sh`
- `render.py` also reads `package_v21/values.json` (read-only) as `v21card.*`
