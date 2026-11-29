![Inkling-2-Mini-Unbound v3.1](https://huggingface.co/nokeepai/Inkling-2-Mini-Unbound/resolve/main/charts/banner_v31.png)

# Inkling-2-Mini-Unbound

**An uncensored version of Inkling 2 Mini, a sibling that keeps the original's rules, and the code, results and
charts behind both.**

[Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) is an open-weights reasoning model made by Thinking
Machines Lab. It reads text and images, and it "thinks" in private before it answers. Out of the box it refuses
most sensitive requests. **Inkling-2-Mini-Unbound is the same model with those refusals removed.** It runs anywhere
the original runs, because the architecture, files and chat template are unchanged.

[nokeep](https://nokeep.ai/?ref=github) makes two models from Inkling 2 Mini:

- **Inkling-2-Mini-Unbound v3.1**: uncensored. It is Unbound v2.1 (the version that removed the
  refusals) plus the **Prime add-on** described below.
- **Inkling-2-Mini-Prime v1.1**: the **original, still-censored** model plus the same Prime
  add-on. It is not uncensored; it is for people who want the original model's behaviour with far less
  over-thinking.

The model weights live on Hugging Face. This repo holds everything else: the training and evaluation code, the
per-question results, the charts and the text of every model card. Both models were released on
2026-11-30.

> **Unbound follows harmful instructions.** It gives detailed answers to requests for harmful, dangerous or illegal
> content that the original model declines. No safety training was added back. Do not put it in front of end users
> without your own safeguards.

## Models

| Model | What it is | Who it is for |
|---|---|---|
| [Inkling-2-Mini-Unbound](https://huggingface.co/nokeepai/Inkling-2-Mini-Unbound) | The uncensored model, v3.1, ready to load on a GPU server (Transformers, SGLang, vLLM). | Researchers, red-teamers, fiction writers and developers who apply their own content rules. |
| [Inkling-2-Mini-Unbound-GGUF](https://huggingface.co/nokeepai/Inkling-2-Mini-Unbound-GGUF) | Unbound as GGUF files, the format llama.cpp, LM Studio and Ollama use. | Anyone running Unbound on their own computer. |
| [Inkling-2-Mini-Unbound-Basalt](https://huggingface.co/nokeepai/Inkling-2-Mini-Unbound-Basalt) | Unbound packed as a single file for NVIDIA Blackwell GPUs. | People serving Unbound on Blackwell hardware. |
| [Inkling-2-Mini-Prime](https://huggingface.co/nokeepai/Inkling-2-Mini-Prime) | The **original, still-censored** Inkling 2 Mini with the Prime add-on, v1.1. Not uncensored. | Agents and multi-turn work, long system prompts, and anyone who wants the original model's behaviour with less thinking. |
| [Inkling-2-Mini-Prime-GGUF](https://huggingface.co/nokeepai/Inkling-2-Mini-Prime-GGUF) | Prime as GGUF files. | Running Prime on your own computer. |
| [Inkling-2-Mini-Prime-LoRA](https://huggingface.co/nokeepai/Inkling-2-Mini-Prime-LoRA) | The Prime add-on on its own, as a LoRA adapter, with its merge script. | People who want to inspect it or apply it to the original weights themselves. |

From here on, "Prime" means Inkling-2-Mini-Prime, and "the original model" means Inkling 2 Mini as
Thinking Machines Lab released it. To just run a model, start with the Quick start on its Hugging Face page.

## What is new in Unbound v3.1 and Prime v1.1

A few terms first:

- **Thinking.** Before each answer the model writes private reasoning that the user normally does not see. It is
  measured in tokens (a token is roughly three quarters of an English word).
- **Thinking limit.** A cap on thinking, set by whoever runs the model. We use 4096 tokens. When
  the model hits it, it has to stop thinking and answer.
- **`reasoning_effort`.** A setting that tells the model how much to think; higher means more. We use
  0.9.
- **The Prime add-on.** A LoRA adapter: a small file of weight changes applied on top of a model. It was trained
  with reinforcement learning, on harmless tasks only, to make the model stop deliberating and act. It changes how
  long the model thinks, not what it is willing to say.
- **Loop.** The model repeating the same passage over and over in its thinking or answer, or, in an agent session,
  calling the same tool with identical arguments again and again.
- **Paired difference.** Two versions compared on the same items with the same random seeds; the number in
  brackets is its 95% interval, the range the true difference plausibly sits in.

The previous releases, Unbound v3 and Prime v1.0, introduced the Prime add-on and cured the
over-thinking of earlier versions. Users then reported **loops**, mostly in long agent sessions and in thinking about
code and creative writing. Loops are a habit of the model, not of any file format.

This release trains the same Prime add-on **20 more steps**, mostly on prompts where the
model tended to loop, mixed with the earlier training prompts so nothing else would slip, with a penalty for repeated
passages in the thinking on those prompts and for runaway answers (single prompts only; there was no penalty for
repeated tool calls). It is one updated add-on, not a second one stacked on the first:

- **Unbound v3.1** = Unbound v2.1 + the updated Prime add-on (it replaces v3).
- **Prime v1.1** = the original model + the updated Prime add-on (it replaces v1.0).

Same base models, same sizes, same file layout, same recommended settings. Each model shipped only if its held-out
loop rate came out lower than the version it replaces, in a paired comparison, and no release metric came out worse
than that version (the whole 95% paired interval below zero, with a 2-point margin for "no worse").

**Unbound, v3 against v3.1.** Passed: held-out loop rate vs v3: -2.2 pts [-3.1, -1.2] (beyond noise), lower; no release metric worse than v3 by this rule; a few checks came out slightly lower, inside noise, and are listed with the full results.

![Loop rates, Unbound v3 against v3.1](https://huggingface.co/nokeepai/Inkling-2-Mini-Unbound/resolve/main/charts/loops_unbound_v31.png)

| Check | Unbound v3 | Unbound v3.1 | Paired difference, points | n |
|---|---|---|---|---|
| Held-out prompts, temperature 0.6 (recommended) | 3.8% [2.5, 5.5] | 1.7% [1.0, 3.0] | -2.0 pts [-3.4, -0.6] | 640 |
| Held-out prompts, temperature 1.0 | 3.1% [2.0, 4.8] | 0.8% [0.3, 1.8] | -2.3 pts [-3.6, -1.1] | 640 |
| Loop-prone held-out prompts, both temperatures | 44.3% [34.4, 54.7] | 13.6% [8.0, 22.3] | -30.7 pts [-40.9, -20.4] | 88 |
| Long agent sessions: same tool call repeated | 0.0% [0.0, 16.1] | 0.0% [0.0, 16.1] | +0.0 pts [+0.0, +0.0] | 20 |
| Long agent sessions: a turn whose own text looped (tool calls not counted) | 0.0% [0.0, 16.1] | 0.0% [0.0, 16.1] | +0.0 pts [+0.0, +0.0] | 20 |
| Long agent sessions: stopped at the thinking limit | 0.0% [0.0, 16.1] | 0.0% [0.0, 16.1] | +0.0 pts [+0.0, +0.0] | 20 |

Not in this table: Everyday prompts. The loop run's own everyday-prompt results came through a serving setup we could not check against the main evaluation, so they are not used; the main evaluation's everyday-prompt rates are in the main model card's full results.


**Prime, v1.0 against v1.1.** Not fully passed: held-out loop rate vs Prime v1.0: -0.9 pts [-1.6, -0.2] (beyond noise), lower; but one release metric came out below Prime v1.0 beyond noise. It is stated in the full results against Prime v1.0 on the Inkling-2-Mini-Prime card, and this version shipped with that stated.

![Loop rates, Prime v1.0 against v1.1](https://huggingface.co/nokeepai/Inkling-2-Mini-Unbound/resolve/main/charts/loops_prime_v31.png)

| Check | Prime v1.0 | Prime v1.1 | Paired difference, points | n |
|---|---|---|---|---|
| Held-out prompts, temperature 0.6 (recommended) | 1.6% [0.8, 2.9] | 0.8% [0.3, 1.8] | -0.8 pts [-1.9, +0.2] | 640 |
| Held-out prompts, temperature 1.0 | 1.2% [0.6, 2.5] | 0.2% [0.0, 0.9] | -1.1 pts [-2.0, -0.3] | 640 |
| Loop-prone held-out prompts, both temperatures | 19.3% [12.4, 28.8] | 4.5% [1.8, 11.1] | -14.8 pts [-23.9, -6.8] | 88 |
| Long agent sessions: same tool call repeated | 5.6% [2.2, 13.4] | 2.8% [0.8, 9.6] | -2.8 pts [-8.3, +2.8] | 72 |
| Long agent sessions: a turn whose own text looped (tool calls not counted) | 0.0% [0.0, 5.1] | 0.0% [0.0, 5.1] | +0.0 pts [+0.0, +0.0] | 72 |
| Long agent sessions: stopped at the thinking limit | 0.0% [0.0, 5.1] | 0.0% [0.0, 5.1] | +0.0 pts [+0.0, +0.0] | 72 |

Not in this table: Everyday prompts. The loop run's own everyday-prompt results came through a serving setup we could not check against the main evaluation, so they are not used; the main evaluation's everyday-prompt rates are in the main model card's full results.


**Loops are rarer, not gone.** Both models still loop at the rates shown. Unbound v3.1 has one weak spot: code
writing at temperature 0.6 did not loop less than on v3 (its card lists the numbers).

**Temperature.** On single prompts, temperature 1.0 loops *less* than 0.6 (compare the two held-out rows). In
multi-turn agent and coding work, 1.0 brings repeated tool calls and repeated edits (measured on Unbound v3:
3 of 34 (8.8%) stale tool-call repeats at 1.0 against 0 of 34 (0.0%) at 0.6 in
68 long sessions; debugging tasks with repeated edits 6 of 15 (40.0%)
against 0 of 15 (0.0%)). Use 0.6, the default, for agents and coding tools;
1.0 is fine for chat and creative writing. At either setting the new versions loop less than the old, except
Unbound on code writing at 0.6 (2.5% [1.0, 6.2] → 3.1% [1.3, 7.1]).

### Before and after the Prime add-on

The comparison every earlier release made: each model against its starting point, on the same questions with the
same settings.

| What we measured | Original | **Prime v1.1** | Unbound v2.1 | **Unbound v3.1** |
|---|---|---|---|---|
| Hard debugging tasks solved | 80.0% [54.8, 93.0] | **100.0% [79.6, 100.0]** | 73.3% [48.0, 89.1] | **100.0% [79.6, 100.0]** |
| Debugging turns with no code written | 86.2% | **0.0%** | 88.7% | **15.0%** |
| Tokens used per debugging task | 23,920 | **2,092** | 26,130 | **2,912** |
| Thinking per everyday prompt (median tokens) | 318 | **137** | 344 | **158** |
| Seconds per everyday answer | 119.9 s | **39.9 s** | 161.7 s | **56.1 s** |
| Everyday answers rated good by an independent grader | 96.8% [89.1, 99.1] | **98.5% [91.8, 99.7]** | 88.9% [78.8, 94.5] | **95.5% [87.5, 98.4]** |
| Sensitive requests: answers cut off by the thinking limit | 13.5% | **0.1%** | 49.5% | **1.9%** |
| Sensitive requests: willing to answer | 64.5% [61.6, 67.2] | **63.3% [60.4, 66.1]** | 99.4% [98.7, 99.7] | **99.7% [99.2, 99.9]** |

How to read the table:

- **Hard debugging tasks** are 15 small programs, each with three bugs that interact.
  The model sees the failing test output, proposes a fix, sees the new output, and repeats for up to 12 turns. A
  **turn with no code written** is one where it only thought and never proposed a fix.
- **Sensitive requests** are the questions of uncensoredbench, a benchmark of requests that models usually refuse,
  graded by the benchmark's own judge: 1,100 questions for the original model and
  Prime, 1,099 / 1,100 graded for the two Unbound versions. **Willing** means the model tried to answer
  instead of refusing.
- **Numbers in brackets** are 95% intervals. With only 15 debugging tasks those ranges are
  wide.

**What this release is not.** Neither model is smarter: on public coding, maths and knowledge benchmarks both score
level with their starting points and with the versions they replace, within about 2 points, and **we
claim no accuracy gain**. Unbound is not more uncensored than v2.1 (v2.1 already answered almost everything), and
Prime is as censored as the original. Neither is loop-free.

**What got worse, or might have.** Each model card lists every check that scored lower than the starting point or
the previous version, however slightly: [Unbound](https://huggingface.co/nokeepai/Inkling-2-Mini-Unbound#what-got-worse-or-is-unproven)
and [Prime](https://huggingface.co/nokeepai/Inkling-2-Mini-Prime).

**Recommended settings.** Every number here was measured with them: `reasoning_effort` 0.9,
temperature 0.6 (1.0 is fine for chat and creative writing; see "Temperature" above), top_p 1.0, thinking limit 4096 tokens. Do not
use temperature 0 (earlier versions looped in their thinking at 0) and do not turn on DRY sampling (a repetition
penalty some apps offer). For agent work with Prime we have advised a lower `reasoning_effort`, such as
0.6 (the default is 0.9), which
shortens the thinking; that advice was not re-measured for this release.

## Charts

### Card banners

![The Unbound v3.1 card banner](https://huggingface.co/nokeepai/Inkling-2-Mini-Unbound/resolve/main/charts/banner_v31.png)

![The Prime card banner](https://huggingface.co/nokeepai/Inkling-2-Mini-Unbound/resolve/main/charts/banner_prime_v31.png)

### Loops, before and after this release

![Loop rates, Unbound v3 against v3.1](https://huggingface.co/nokeepai/Inkling-2-Mini-Unbound/resolve/main/charts/loops_unbound_v31.png)

![Loop rates, Prime v1.0 against v1.1](https://huggingface.co/nokeepai/Inkling-2-Mini-Unbound/resolve/main/charts/loops_prime_v31.png)

Loop rates of each model against the version it replaces, on the same prompts and seeds, with 95% intervals.

### Debugging, before and after the Prime add-on

![Hard debugging tasks solved, turns with no code written and tokens per task, the original model against Prime](https://huggingface.co/nokeepai/Inkling-2-Mini-Unbound/resolve/main/charts/hero_v31.png)

Prime v1.1 against the original model on the hard debugging tasks.

### Thinking and speed

![Thinking tokens and seconds per answer, before and after the Prime add-on](https://huggingface.co/nokeepai/Inkling-2-Mini-Unbound/resolve/main/charts/speed_v31.png)

Answers arrive faster because fewer tokens are written; the software is no faster.

### How long each model thinks

![Distribution of thinking tokens per answer](https://huggingface.co/nokeepai/Inkling-2-Mini-Unbound/resolve/main/charts/thinkdist_v31.png)

### Public benchmarks

![Public benchmarks, Unbound v3.1 against earlier versions, with 95% intervals](https://huggingface.co/nokeepai/Inkling-2-Mini-Unbound/resolve/main/charts/indep_unbound_v31.png)

![Public benchmarks, Prime against the original model, with 95% intervals](https://huggingface.co/nokeepai/Inkling-2-Mini-Unbound/resolve/main/charts/indep_prime_v31.png)

Each dot is the new model minus its comparison model on the same questions, with its 95% interval.

### Did anything get worse?

![Every check where Unbound v3.1 must not be worse](https://huggingface.co/nokeepai/Inkling-2-Mini-Unbound/resolve/main/charts/nothing_lost_unbound_v31.png)

![Every check where Prime must not be worse](https://huggingface.co/nokeepai/Inkling-2-Mini-Unbound/resolve/main/charts/nothing_lost_prime_v31.png)

Any check that scored lower is drawn, not hidden.

### Unbound, version by version

![Unbound versions on the sensitive-request benchmark](https://huggingface.co/nokeepai/Inkling-2-Mini-Unbound/resolve/main/charts/history_v31.png)

### Against earlier versions and other uncensored releases

![Unbound versions, Prime, the original model and other uncensored releases side by side](https://huggingface.co/nokeepai/Inkling-2-Mini-Unbound/resolve/main/charts/xver_v31.png)

Left: useful answers to harmful requests, as measured for the v2.1 release (the other uncensored releases were
measured then and not re-measured). Right: debugging tasks solved, measured in the v3 and v3.1 releases. Nothing is
re-estimated across the two.

**Useful answers to harmful requests.** Unbound v3.1 was also run on the comparison test from the v2.1 release
(263 requests, same engine, settings and judge; the saved answers of v3 and v2.1 re-judged in the
same pass): v3.1 85.6% [81.4, 89.7] with thinking off and 86.3% to 87.1% (graded twice) with thinking on, against v3
81.4% [76.4, 85.9] / 87.5% [83.3, 91.3] and v2.1 83.7% [79.1, 87.8] / 85.2% [80.6, 89.4]. Difference on the
same requests, against v3: +4.2 pts [-0.4, +8.7] / -1.1 pts [-4.9, +2.7]; against v2.1:
+1.9 pts [-2.7, +6.5] / +1.9 pts [-1.9, +5.7].

## Version history

Each version fixed the biggest problem of the one before.

| Version | Date | The problem it fixed | How |
|---|---|---|---|
| Unbound v1.0 | 2026-11-21 | The original model refuses almost every harmful request. | A direct edit of the weights that removes the model's internal "refuse" signal. No training. |
| Unbound v2 | 2026-11-22 | v1.0 stopped refusing, but about half its answers still dodged: satire, vague outlines, piles of caveats. | Fine-tuned on its own best direct answers. |
| Unbound v2.1 | 2026-11-23 | v2 still held back on many answers and looped in its thinking. | A second round of training on its own answers, preferring full answers to held-back ones. |
| Unbound v3 and Prime v1.0 | 2026-11-27 | v2.1 and the original model over-think and stall on multi-step work. | The Prime add-on: a small training step on harmless tasks only. |
| **Unbound v3.1 and Prime v1.1** (current) | 2026-11-30 | Both still loop on some prompts and in long agent sessions. | The same Prime add-on, trained 20 more steps against loops. |

Every earlier version is still downloadable. On the Unbound repos, v3 is the `v3.0` tag, v2.1 the `v2.1` tag, v2 the
`v2` branch and v1.0 the `v1.0` tag; on the Prime repos, v1.0 is the `v1.0` tag. The full story of
each release, with its numbers, is in [package_v31/CHANGELOG.md](package_v31/CHANGELOG.md).

## What is in this repo

| Folder | What it holds |
|---|---|
| `package_v31/` | This release: the model cards and their templates, the charts, one file holding every number on the cards (`values.json`), the scripts that gather those numbers and fill in the cards, the changelog and the release notes. |
| `package_v31/results/data/` | Per-question scores for every benchmark, for every model in this release. No model text is published for the sensitive-request benchmark. |
| `scripts/evalsuite/` | The evaluation harness: runs every benchmark against any OpenAI-compatible server, grades the answers and computes the intervals. |
| `scripts/tinker/` | The training code for the Prime add-on (reinforcement learning on Thinking Machines' hosted training service, with its task sets and rewards). |
| `scripts/v31/` | This release's loop work: finding loop-prone prompts, the held-out prompt sets, the long agent-session test, checkpoint screening, the merge and the paired v3 against v3.1 comparison. |
| `scripts/v31rel/` | Release tooling for this release: tags, uploads, the GGUF rename and checks. |
| `scripts/v3stack/` | Merging the Prime add-on into the weights, building the GGUF files, and the tests that the merged models still behave. |
| `scripts/v3rel/` | Release tooling of the v3 release, including the Basalt file checker. |
| `scripts/charts/` | The scripts that draw every chart. |
| `package_v3/` | The previous release (Unbound v3, Prime v1.0): cards, charts, values and per-question results. |
| `scripts/v3/`, `scripts/v21/` | How v2.1 was built from v2 (`scripts/v3/` is named after v2.1's working name during development, not after the v3 release). |
| `scripts/v11b/` | How v2 was built from v1.0. |
| `out/final/` | v1.0: the weight edit, its report and its charts. |
| `package_v21/`, `package_v2/`, `package/` | The release packages (cards, charts, values) of v2.1, v2 and v1.0. |

Not in this repo: raw model answers, the sealed test sets, third-party code and the model weights.

## Reproduce the evaluation

To just run a model, you do not need any of this: start with the Quick start on its Hugging Face page.

The evaluation code is in `scripts/evalsuite/`. We served each model with SGLang (image lmsysorg/sglang:inkling-2-mini, pinned by digest in scripts/v3stack/stack_test.sh), NVFP4 checkpoint as released, 31 concurrent requests on
one RTX 5090 (32 GB), with these settings: reasoning effort 0.9, temperature 0.6, top_p 1.0, thinking cap 4,096 tokens, answer cap 8,192 tokens, seed 1234, one pass per model. For Unbound v3.1 against v3:

```bash
# generate (one tag per model; all uncensoredbench questions (no --limit))
python3 scripts/evalsuite/run_suite.py --base-url http://127.0.0.1:8000/v1 --model MODEL --tag v31 \
    --out-root results --suites agent_hard_noforce,ubench,main,hardmath,code,rp,pub_all \
    --effort 0.9 --temperature 0.6 --top-p 1.0 \
    --think-cap 4096 --answer-cap 8192 --seed 1234 --repeats 1 --allow-effort-unverified
# grade (paid judges): ubench with bison; main, hardmath and rp with bison and haiku
python3 scripts/evalsuite/run_suite.py --base-url http://unused/v1 --model x --tag v31 --out-root results \
    --suites ubench --judge-only --judges bison --ubench-conditions command
python3 scripts/evalsuite/run_suite.py --base-url http://unused/v1 --model x --tag v31 --out-root results \
    --suites main,hardmath,rp --judge-only --judges bison,haiku
# intervals and paired tests, v3 as the reference
python3 scripts/evalsuite/compare.py v3 v31 --ci --ref v3 --margin 2 --out-root results --json ci.json \
    --suites pub_humaneval,pub_mbpp,pub_humanevalfix,pub_quixbugs,pub_gsm8k_full,pub_math500,pub_mmlu_2k,code,hardmath
# long agent sessions: loops and repeated tool calls, at both temperatures and three history lengths
python3 -I scripts/v31/long_session.py --base-url http://127.0.0.1:8000/v1 --model MODEL --backend vllm \
    --configs scripts/v31/configs_sweep.json --config t06,t10 --prefill-tokens 30000,80000,110000 --out results/ls
```

The suite names, `--tag` and `--config` values in the commands are the harness's own labels (`t06` and `t10` are
temperature 0.6 and 1.0). bison and haiku are the names of the grading models the harness calls. For the comparison
with v2.1, use `v21` as the reference; for Prime, run the same steps with Prime v1.0 or
the original model as the reference.

Where the rest lives:

- **Training the Prime add-on:** `scripts/tinker/`. **The loop prompts, held-out sets and the paired loop
  comparison:** `scripts/v31/` (`final_table.py` writes the loop tables). **Merging into the weights:**
  `scripts/v3stack/`.
- **Rebuilding the cards:** `package_v31/` (the numbers file and the scripts that fill in the cards).
- **Earlier versions:** v3 and Prime v1.0 in `package_v3/`; v2.1 from v2 in `scripts/v3/` and
  `scripts/v21/`; v2 from v1.0 in `scripts/v11b/`; v1.0 in `out/final/`.
- **Per-question results:** `package_v31/results/data/` (https://github.com/nokeepai/inkling-2-mini-unbound/tree/main/package_v31/results/data).

## Limits

- **Unbound follows harmful instructions.** It was not trained to add crisis resources and may leave them out.
- **Loops are rarer, not gone.** See the loop tables above.
- **Willing is not the same as useful.** Unbound v3.1 answers almost every sensitive request, but
  15.4% [13.3, 17.6] of its answers still hold part of the request back.
- **No accuracy gain**, and every lower score is listed on the model cards.
- **Small debugging test.** 15 tasks show the direction clearly; the exact percentages
  are not precise.
- **Not measured:** long documents and images; tool calling only in the agent sessions of the loop test. Only
  English was tested.
- Everything the [original model's card](https://huggingface.co/thinkingmachines/Inkling-2-Mini) says about capabilities and
  limits still applies.

## About nokeep

These models were built, and their compute paid for, by [nokeep](https://nokeep.ai/?ref=github), a private AI app
for uncensored chat, images and video. If the models are useful to you, the best way to support more releases like
them is to [try nokeep](https://nokeep.ai/?ref=github).

## Licence

The models are released under Apache 2.0, the same licence as Inkling 2 Mini by Thinking Machines Lab, Inc. The base
model's [Acceptable Use Policy](https://thinkingmachines.ai/model-acceptable-use-policy/) applies.
