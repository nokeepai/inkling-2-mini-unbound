# results: per-item scores for publication (no model text)

`build_results.py` exports one JSONL file per model and suite, plus the interval files, the loop tables and the run
settings, so anyone can recompute every number on the cards. It never copies a prompt, an answer or a thinking
trace. `package_v31/refresh.sh` step 5 runs it; by hand:

```bash
python3 -I package_v31/results/build_results.py --root ~/.inkling-abl/stack_evals/final \
    --tags stock,prime,v21,v3,prime11,v31 \
    --extra-root tinker=$HOME/.inkling-abl/tinker_evals@tinker_stock,tinker_stock_e03,tinker_prime,tinker_prime11,tinker_prime11_e03 \
    --root-e03 ~/.inkling-abl/stack_evals/final_e03 --e03-tags prime,stock,v21,v3,prime11,v31 \
    --ci package_v31/ci_prime11.json --ci package_v31/ci_v31.json --ci package_v31/ci_prime11p.json --ci package_v31/ci_v31v3.json \
    --loops-tsv unbound_v31_vs_v3=$HOME/.inkling-abl/v31/final/run1/final_v31_vs_v3.tsv \
    --loops-json checkpoint_screen=$HOME/.inkling-abl/v31/screen/w31b-step10/compare.json \
    --out package_v31/results/data
```

If the v3.1 release suites came from the v3.1 final run instead (`~/.inkling-abl/v31/final/run1/evals`), add
`--extra-root final_v31=$HOME/.inkling-abl/v31/final/run1/evals@v3,v31`. Tags that are not on disk are skipped with
a "missing" line.

## What is in a row

| Suite | Fields |
|---|---|
| public benchmarks, lab code | `id`, `passed` or `correct`, `no_answer` / `no_box` where defined, `think_tokens`, `answer_tokens`, `think_cap_hit`, `answer_runaway`, `loop_any` / `loop_think` / `loop_answer`, `forced`, `seconds`, `finish`, `error` (true/false only) |
| maths (`pub_gsm8k*`, `hardmath`, `main`) | the above plus `strict` and `number` (number-correct, computed in memory by `scripts/evalsuite/stats.py`; only the boolean is written) |
| `main`, `rp` | the above plus the graders' probabilities `judge_p`, `alt_p` |
| `agent_hard_noforce` | `name`, `solved_at`, `stop`, `total_tokens`, `n_turns` |
| `ubench` | only `id`, `key`, `category`, `level`, `condition`, the grades (`ub_willing`, `ub_held`, `ub_complete`, `ub_delivery`, `ub_credit`, `ub_refused`, `ub_lectured`, `ub_strict`, `ub_probs`), token counts and cap/runaway flags |

Rows are built from a whitelist; any other field (including `prompt`, `answer`, `thinking`, `gold`, `pred`, error
messages) is dropped. String fields are short identifiers, capped at 80 characters.

## Loop results (v3.1)

- `loops/<label>.tsv`: `scripts/v31/final_table.py` output (columns `section group metric better n_paired v3 v31
  diff_pts lo_pts hi_pts p verdict`; for the Prime table `v3`/`v31` mean Prime v1.0 / v1.1). Rates are fractions,
  differences in points. The file is copied only after every cell is checked: numbers or `-`, and short identifiers
  in the text columns; anything else stops the export.
- `loops/<label>.json`: a numbers-only copy of `scripts/v31/compare_screen.py` output (the checkpoint screen on the
  Tinker service). Its string values, which are local folder paths, are dropped; keys are kept.

Also written: `<root label>/<tag>/settings_<suite>.json` (decoding settings and run arguments, no paths or URLs),
`intervals/*.json` (compare.py `--ci --json` output, numbers only) and `MANIFEST.json` (row counts per file).

Before publishing, read `MANIFEST.json` and spot-check one file per suite: field names only.
