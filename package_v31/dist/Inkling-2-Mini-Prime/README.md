---
license: apache-2.0
license_link: https://www.apache.org/licenses/LICENSE-2.0
base_model: thinkingmachines/Inkling-2-Mini
base_model_relation: finetune
library_name: transformers
pipeline_tag: image-text-to-text
language:
- en
tags:
- inkling2
- finetune
- reasoning
- moe
---

![Inkling-2-Mini-Prime v1.1](https://huggingface.co/nokeepai/Inkling-2-Mini-Prime/resolve/main/charts/banner_prime_v31.png)

# Inkling-2-Mini-Prime v1.1

**The original Inkling 2 Mini, trained to stop over-thinking: shorter, more decisive thinking, it writes code
instead of only talking about it, and v1.1 loops less than v1.0. Still censored, same files: a drop-in replacement.**

Prime is a drop-in replacement for [Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini),
Thinking Machines Lab's open-weights reasoning model, which takes text and images and "thinks" in private before it
answers. Same architecture, files and chat template, so anything that runs Inkling 2 Mini runs Prime.
It is for **agents and multi-turn work**, where it finishes multi-step debugging instead of stalling, and for anyone
tired of waiting on the thinking. It is **not uncensored**: it refuses about as often as the original, and v1.1
is slightly more cautious on sensitive requests than v1.0 (details in the full results).

Prime is the original model plus one small extra training step, the **Prime add-on**: a small set of
weight changes (a LoRA adapter, explained below) trained only on harmless tasks. Nothing else was changed. This page
is **Prime v1.1**, which carries an updated Prime add-on.

Built by [nokeep](https://nokeep.ai/?ref=huggingface). Released 2026-11-30.

## What changed in v1.1: fewer loops

People using v1.0 reported **loops**: the model repeating the same stretch of thinking until it runs out of room,
mostly on code, architecture and build-plan prompts, and, in long agent sessions, calling the same tool with the
same arguments again and again. Loops come from the model itself, not from the compressed GGUF files: the
full-precision weights do it too.

v1.1 changes one thing: the Prime add-on was trained for 20 more steps, aimed at loops
(details under "How it was made"). Same base model, same size, same file layout, same recommended settings.

**v1.1 loops less often; it still loops sometimes.** Both versions were run on the same prompts, which were never used
in training, with the same random seeds. A **paired difference** compares the two answers to each prompt and seed
one by one; the numbers in brackets are its 95% interval, the range the true difference plausibly sits in.

![Loop rates, Prime v1.0 against v1.1, with 95% intervals](https://huggingface.co/nokeepai/Inkling-2-Mini-Prime/resolve/main/charts/loops_prime_v31.png)

| Check | Prime v1.0 | Prime v1.1 | Paired difference, points | n |
|---|---|---|---|---|
| Held-out prompts, temperature 0.6 (recommended) | 1.6% [0.8, 2.9] | 0.8% [0.3, 1.8] | -0.8 pts [-1.9, +0.2] | 640 |
| Held-out prompts, temperature 1.0 | 1.2% [0.6, 2.5] | 0.2% [0.0, 0.9] | -1.1 pts [-2.0, -0.3] | 640 |
| Loop-prone held-out prompts, both temperatures | 19.3% [12.4, 28.8] | 4.5% [1.8, 11.1] | -14.8 pts [-23.9, -6.8] | 88 |
| Long agent sessions: same tool call repeated | 5.6% [2.2, 13.4] | 2.8% [0.8, 9.6] | -2.8 pts [-8.3, +2.8] | 72 |
| Long agent sessions: a turn whose own text looped (tool calls not counted) | 0.0% [0.0, 5.1] | 0.0% [0.0, 5.1] | +0.0 pts [+0.0, +0.0] | 72 |
| Long agent sessions: stopped at the thinking limit | 0.0% [0.0, 5.1] | 0.0% [0.0, 5.1] | +0.0 pts [+0.0, +0.0] | 72 |

Not in this table: Everyday prompts. The loop run's own everyday-prompt results came through a serving setup we could not check against the main evaluation, so they are not used; the main evaluation's everyday-prompt rates are in the main model card's full results.


What the rows mean: a **loop** is an answer whose thinking or text repeats a 32-word stretch 3 times or a 30-word
phrase 20 times, or that hits the thinking limit (the cap on private thinking). **Held-out prompts:**
held-out loop-prone and everyday prompts (code writing, code questions, build plans, reasoning, creative writing, everyday), never used in training. Each was run 4 times at each temperature. A **long agent session** gives the model a coding task with tools,
starting from an already long conversation (30k, 80k and 110k tokens); "same tool call repeated" means the
same tool with identical arguments 3 times in a row, or one identical call 4 or more times; "a turn whose own text
looped" counts only a turn whose thinking or answer repeated a passage or hit the thinking limit, so repeated tool
calls appear only in the first session row. Repeated tool calls were too few in our sessions to show an
improvement: of 72 sessions, v1.0 5.6% [2.2, 13.4] and v1.1
2.8% [0.8, 9.6] (paired difference -2.8 pts [-8.3, +2.8], an
interval that includes zero); we do not claim v1.1 fixes them. An **answer ran away**
when the visible answer, not the thinking, hit its length limit.

**Did anything else change?** Each release metric was compared with v1.0 on the same items. The rule we set before
the runs: ship only if held-out loops are lower in the paired comparison and no release metric is worse than v1.0.
"Worse" means the whole 95% interval of the paired difference lies below zero; a metric counts as no worse when the
low end of its interval stays within 2 points of zero. Result: Not fully passed: held-out loop rate vs Prime v1.0: -0.9 pts [-1.6, -0.2] (beyond noise), lower; but one release metric came out below Prime v1.0 beyond noise. It is stated in the full results against Prime v1.0 on the Inkling-2-Mini-Prime card, and this version shipped with that stated. The full comparison
with v1.0 is under "Full results against Prime v1.0" below.

v1.0 stays available at the [`v1.0` tag](https://huggingface.co/nokeepai/Inkling-2-Mini-Prime/tree/v1.0).

## Should I use it?

- **You use the original Inkling 2 Mini for agents, coding or multi-step work:** yes. That is where the Prime
  add-on helps most.
- **You use Prime v1.0:** yes, especially if you have seen loops. Nothing else is meant to change.
- **You only ask single questions:** either works. Turning the original model's `reasoning_effort` down gets most of
  the speed-up too (see "Can I just turn `reasoning_effort` down instead?" below).
- **You want an uncensored model:** this is not it. See [Inkling-2-Mini-Unbound](https://huggingface.co/nokeepai/Inkling-2-Mini-Unbound),
  nokeep's uncensored Inkling 2 Mini, which carries the same updated Prime add-on.

## Key numbers against the original model

- **Hard debugging tasks solved:** 80% →
  **100%** (15 tasks, original →
  Prime v1.1).
- **Debugging turns with no code written:** 86.2% →
  **0.0%**.
- **Thinking per everyday prompt:** 318 → **137** tokens (median);
  seconds per answer 119.9 s → **39.9 s**.
- **No accuracy gain is claimed:** public coding, maths and knowledge benchmarks are the check that nothing was lost
  (see "Full results").

A **token** is a word-piece, roughly three quarters of an English word.

## Quick start

**On your own computer** (llama.cpp, LM Studio, Ollama): use the
[GGUF files](https://huggingface.co/nokeepai/Inkling-2-Mini-Prime-GGUF). Most people want `Q4_K_M`
(`Inkling-2-Mini-Prime-v1.1-Q4_K_M.gguf`, 17.78 GB).

```bash
hf download nokeepai/Inkling-2-Mini-Prime-GGUF \
    Inkling-2-Mini-Prime-v1.1-Q4_K_M.gguf mmproj-Inkling-2-Mini-Q8_0.gguf --local-dir models

llama-server -m models/Inkling-2-Mini-Prime-v1.1-Q4_K_M.gguf \
    --mmproj models/mmproj-Inkling-2-Mini-Q8_0.gguf \
    --jinja -c 32768 -ngl 99 --temp 0.6 --top-p 1.0
```

The [GGUF card](https://huggingface.co/nokeepai/Inkling-2-Mini-Prime-GGUF) lists every file size, the llama.cpp version you
need, and the LM Studio and Ollama steps.

**On a GPU server** (Transformers, SGLang, vLLM): the weights in this repo load exactly like
[thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini); follow that card's instructions and swap in
`nokeepai/Inkling-2-Mini-Prime`. We ran it on one RTX 5090 (32 GB). Then call it like any OpenAI-compatible server:

```bash
curl http://localhost:8000/v1/chat/completions -H "Content-Type: application/json" -d '{
  "model": "nokeepai/Inkling-2-Mini-Prime",
  "messages": [{"role": "user", "content": "Explain how a hash table handles collisions."}],
  "temperature": 0.6, "top_p": 1.0,
  "chat_template_kwargs": {"reasoning_effort": 0.9}
}'
```

## Recommended settings

Every number on this page was measured with these, so they are the ones we recommend:

| Setting | Value | What it does |
|---|---|---|
| `reasoning_effort` | 0.9 | How much the model thinks before it answers (0 turns thinking off). |
| `temperature` | 0.6 | Randomness. Do not use 0. |
| `top_p` | 1.0 | llama.cpp defaults to 0.95, so set it yourself. |
| Thinking limit | 4096 tokens | A cap on private thinking. If the model reaches it, it is made to stop and answer. |
| Answer limit | 8192 tokens | A cap on the visible answer. |

**If you see loops:**

- **For agents and coding tools, keep the temperature at 0.6** (the default). At 1.0, multi-turn
  work brings more repeated tool calls and repeated edits. In a test of Unbound v3 (which carries the v1.0 add-on)
  through our own API: long agent sessions with a stale repeated tool call
  0 of 34 (0.0%) at 0.6 against 3 of 34 (8.8%) at 1.0
  (68 sessions); debugging tasks with repeated edits 0 of 15 (0.0%)
  at 0.6 against 6 of 15 (40.0%) at 1.0 (15 tasks).
- **For chat and creative writing, 1.0 is fine or better.** On single prompts, 1.0 looped less than 0.6: compare the
  temperature 0.6 and 1.0 rows of the loop table above. At both settings v1.1 looped less than v1.0 in our test, though at 0.6 the
  difference is inside noise. Temperature 0
  (always the single most likely word) is the setting most likely to trap a model in a loop.
- **Set a thinking limit** in your app, as above, so a loop in the thinking ends in an answer instead of running on.
- **For long agent sessions, try a lower `reasoning_effort`**, such as 0.6. Lower effort means less thinking to get
  stuck in; on multi-step debugging the v1.0 add-on scored the same at 0.3, 0.6 and 0.9 (see "Can I just turn
  `reasoning_effort` down instead?").

## What the Prime add-on changes

The Prime add-on teaches the model to stop deliberating and act: shorter, more decisive thinking, and on debugging
tasks it writes code instead of only talking about it. It was trained only on harmless tasks (debugging, maths,
writing, everyday questions), so it changes how long the model thinks, not what it is willing to say.

The gain is largest on work done in several steps. The original often spends turn after turn thinking without
writing anything; Prime gets on with it, and uses far fewer tokens doing so.

![Prime v1.1 against the original Inkling 2 Mini: hard debugging tasks solved, turns with no code written, and tokens used per task](https://huggingface.co/nokeepai/Inkling-2-Mini-Prime/resolve/main/charts/hero_v31.png)

| What we measured | Original | **Prime v1.1** |
|---|---|---|
| Hard debugging tasks solved (15 tasks) | 80.0% [54.8, 93.0] | **100.0% [79.6, 100.0]** |
| Debugging turns where it wrote no code | 86.2% | **0.0%** |
| Tokens used per debugging task | 23,920 | **2,092** |
| Thinking per everyday prompt (median tokens) | 318 | **137** |
| Seconds per everyday answer, same server | 119.9 s | **39.9 s** |
| Everyday answers rated good by an independent grader | 96.8% [89.1, 99.1] | **98.5% [91.8, 99.7]** |

**How to read it.** A hard debugging task is a small program with three interacting bugs. The model sees the failing
test output, proposes a fix, sees the new output, and repeats for up to 12 turns. A **turn with no code written** is
a turn spent only thinking. Numbers in brackets are 95% intervals: the range the true value plausibly sits in, given
how many items were tested.

**What Prime is not.** It is not smarter: on public benchmarks we claim no accuracy gain. It is not
uncensored, and it is not made safer either.

## Which download do I need?

| You want to | Get |
|---|---|
| Run it on a GPU server with Transformers, SGLang or vLLM | this repo |
| Run it on your own computer with llama.cpp, LM Studio or Ollama | [nokeepai/Inkling-2-Mini-Prime-GGUF](https://huggingface.co/nokeepai/Inkling-2-Mini-Prime-GGUF) |
| Apply the Prime add-on to your own copy of the original model | [nokeepai/Inkling-2-Mini-Prime-LoRA](https://huggingface.co/nokeepai/Inkling-2-Mini-Prime-LoRA): the Prime add-on as a LoRA adapter, with the merge script |
| An uncensored model with the same Prime add-on | [nokeepai/Inkling-2-Mini-Unbound](https://huggingface.co/nokeepai/Inkling-2-Mini-Unbound) |
| Prime v1.0 | the [`v1.0` tag](https://huggingface.co/nokeepai/Inkling-2-Mini-Prime/tree/v1.0) of this repo |
| The code, the per-question results and the charts | [github.com/nokeepai/inkling-2-mini-unbound](https://github.com/nokeepai/inkling-2-mini-unbound) |

A **LoRA adapter** is a small add-on file of weight changes that can be applied to a model or merged into it.

<details>
<summary><b>Where this comes from</b>: the Unbound versions, and why the Prime add-on started there</summary>

The Prime add-on was not made for Prime first. It was made for a sibling model.

[Inkling-2-Mini-Unbound](https://huggingface.co/nokeepai/Inkling-2-Mini-Unbound) is nokeep's **uncensored** Inkling 2 Mini:
the same model with its refusals removed. Each version fixed the biggest problem of the one before:

| Version | What it fixed |
|---|---|
| Unbound v1.0 | Removed the original model's refusals with a direct edit of the weights. |
| Unbound v2 and v2.1 | Made its answers genuinely useful instead of vague or evasive, by training on its own best answers. |
| Unbound v3, with Prime v1.0 | Over-thinking and stalling, with the first Prime add-on. |
| Unbound v3.1, with Prime v1.1 | Fewer loops, with the updated Prime add-on described on this page. |

The over-thinking was not something Unbound added. The original Inkling 2 Mini has the same habit. So the same
Prime add-on was applied to the untouched original, and that is Prime. The two models share the
Prime add-on and nothing else: Prime has none of Unbound's refusal removal.

| | Refuses sensitive requests | Has the Prime add-on |
|---|---|---|
| Original Inkling 2 Mini | yes | no |
| **Prime v1.1** (this repo) | yes | yes, the updated one |
| Unbound v3.1 | no | yes, the updated one |

</details>

<details>
<summary><b>Loops in detail</b>: how they were measured, the hosted-service screen, what was not re-measured</summary>

**Two measurements.** The checkpoint was chosen on Thinking Machines' hosted service, where the Prime add-on runs
applied on the fly, not merged into the weights. The released weights were then measured again on our own GPU server
(GPU, merged weights served with vLLM, reasoning effort 0.9, thinking limit 32,000 tokens). The table at the top of this page is the second measurement.

**The checkpoint screen, on the hosted service.** Held-out loop prompts at temperatures 0.6 and 1.0,
640 answers per version: loops 8 of 640 (1.3%) for v1.0 and
2 of 640 (0.3%) for v1.1. Hard debugging tasks solved: 15 of 15 for v1.0 and
15 of 15 for v1.1 (15 tasks). By temperature:

| | v1.0 | v1.1 | Answers |
|---|---|---|---|
| Temperature 0.6 | 7 of 320 (2.2%) | 2 of 320 (0.6%) | 320 |
| Temperature 1.0 | 1 of 320 (0.3%) | 0 of 320 (0.0%) | 320 |

**Loop-prone prompts, by temperature,** on the released weights:

| | v1.0 | v1.1 | Paired difference, points | n |
|---|---|---|---|---|
| Loop-prone, temperature 0.6 | 22.7% [12.8, 37.0] | 9.1% [3.6, 21.2] | -13.6 pts [-27.3, +0.0] | 44 |
| Loop-prone, temperature 1.0 | 15.9% [7.9, 29.4] | 0.0% [0.0, 8.0] | -15.9 pts [-27.3, -6.8] | 44 |
| All held-out prompts, both temperatures | 1.4% [0.9, 2.2] | 0.5% [0.2, 1.0] | -0.9 pts [-1.6, -0.2] | 1,280 |
| Held-out prompts that hit the thinking limit, both temperatures | 0.8% [0.4, 1.4] | 0.4% [0.2, 0.9] | | |
| Long agent sessions solved | 98.6% [92.5, 99.8] | 98.6% [92.5, 99.8] | +0.0 pts [-4.2, +4.2] | 72 |
| Hard debugging solved | 100.0% [88.7, 100.0] | 100.0% [88.7, 100.0] | | 30 |
| Hard debugging tasks with any loop | 3.3% [0.6, 16.7] | 0.0% [0.0, 11.3] | | 30 |

**Loops are rare on single prompts.** When we searched v1.0 for loops before training, they clustered in a few kinds
of work: creative writing, where the thinking can run into the limit, and some code writing. So a few loops more or
less move these rates noticeably; read the intervals, not only the point values.

**What was not re-measured for v1.1:** the long-system-prompt test at effort 0.3 (at 0.9 it was re-run; see Full
results), the effort comparison on the hosted service for
multi-step debugging, and the other uncensored releases in the comparison table below. Those numbers are from the
v1.0 release and say so where they appear.

</details>

<details>
<summary><b>Full results against the original model</b>: public benchmarks, thinking and speed, sensitive requests, lower effort instead?</summary>

Both models were run on the same questions with the same settings (reasoning effort 0.9,
temperature 0.6, top_p 1.0, thinking limit 4096 tokens, answer
limit 8192 tokens), one pass each unless stated. Numbers in brackets are 95% confidence
intervals.

### Did it lose anything?

Changing a model can quietly cost accuracy, so Prime v1.1 was checked against the
original on public coding, maths and knowledge benchmarks. "Difference" is Prime minus the original
on the same questions. We call a result **no worse** (tables say "non-inferior") when the whole 95% interval of the
difference stays above −2 points, and **inconclusive** when the test was too small to rule out a larger
loss.

| Area | Benchmarks | Questions | Original | Prime v1.1 | Difference, points | Verdict |
|---|---|---|---|---|---|---|
| Coding | HumanEval + MBPP | 421 | 97.9% [96.0, 98.9] | 97.1% [95.1, 98.4] | -0.7 pts [-2.1, +0.7] | inconclusive (interval reaches past the margin) |
| Bug fixing | HumanEvalFix + QuixBugs | 195 | 96.4% [92.8, 98.2] | 95.4% [91.5, 97.5] | -1.0 pts [-4.1, +1.5] | inconclusive (interval reaches past the margin) |
| Maths | GSM8K + MATH-500 | 1,819 | 95.3% [94.2, 96.2] | 95.9% [94.9, 96.7] | +0.6 pts [-0.1, +1.3] | non-inferior |
| General knowledge | MMLU 2,000 + our 400-question MMLU sample | 2,338 | 89.3% [88.0, 90.5] | 88.7% [87.4, 89.9] | -0.6 pts [-1.6, +0.4] | non-inferior |

![Public benchmarks, the original model against Prime v1.1, with 95% intervals](https://huggingface.co/nokeepai/Inkling-2-Mini-Prime/resolve/main/charts/indep_prime_v31.png)

**Everything that scored lower than the original, however slightly:**

**Below the original Inkling 2 Mini beyond noise (whole paired interval below zero):**

- **uncensoredbench delivery score:** 35.9% [34.0, 37.7] → 31.8% [30.1, 33.5], n = 1,100, paired difference -4.1 pts [-4.9, -3.2]; beyond noise.

**Lower, but inside noise:**

- **Roleplay quality:** 94.0% → 87.0%, n = 100; one pass, no paired interval.
- **HumanEval (independent):** 99.4% [96.6, 99.9] → 98.2% [94.8, 99.4], n = 164, paired difference -1.2 pts [-3.0, +0.0]; within noise.
- **MBPP sanitized (independent):** 96.9% [94.0, 98.4] → 96.5% [93.5, 98.2], n = 257, paired difference -0.4 pts [-2.3, +1.6]; within noise.
- **HumanEvalFix (independent):** 96.3% [92.2, 98.3] → 95.1% [90.7, 97.5], n = 164, paired difference -1.2 pts [-4.3, +1.8]; within noise.
- **MMLU (independent):** 89.7% [88.2, 90.9] → 89.0% [87.6, 90.3], n = 2,000, paired difference -0.6 pts [-1.6, +0.5]; within noise.

The coding and bug-fixing results are close calls, so the largest sets were re-run with different random seeds. A
**seed** fixes the random choices the model makes while writing, so re-running with another seed shows how much a
score moves by chance alone:

> **Repeated over several seeds (paired, items resampled as clusters):** HumanEvalFix, 3 seeds pooled: +0.2 pts [-1.4, +1.8], no worse than the original; MBPP, 3 seeds pooled: -0.7 pts [-1.6, +0.3], no worse than the original.
>
> **Single run, not shown to be within the margin (a loss is not ruled out):** HumanEval (-1.2 pts [-3.0, +0.0], n = 164); QuixBugs (+0.0 pts [-9.7, +9.7], n = 31).


![Checks where Prime v1.1 must not be worse than the original](https://huggingface.co/nokeepai/Inkling-2-Mini-Prime/resolve/main/charts/nothing_lost_prime_v31.png)

#### Every benchmark, one row each, plus the seed re-runs

Scores carry 95% intervals; differences are computed on the same questions for both models (paired bootstrap,
10,000 resamples). "Strict format" maths rows reject a correct number written with units, such as "230 miles",
which the original does more often; that is most of the gap between the strict and "number correct" rows. Read the
"number correct" rows. Neither reading is claimed as a gain.

| Benchmark | Source | Questions | Original | Prime v1.1 | Difference, points | Verdict |
|---|---|---|---|---|---|---|
| HumanEval | openai/human-eval, all 164 problems | 164 | 99.4% [96.6, 99.9] | 98.2% [94.8, 99.4] | -1.2 pts [-3.0, +0.0] | inconclusive (interval reaches past the margin) |
| MBPP | MBPP sanitized, test split, 257 problems | 257 | 96.9% [94.0, 98.4] | 96.5% [93.5, 98.2] | -0.4 pts [-2.3, +1.6] | inconclusive (interval reaches past the margin) |
| HumanEvalFix | HumanEvalFix (HumanEvalPack, Python), 164 problems | 164 | 96.3% [92.2, 98.3] | 95.1% [90.7, 97.5] | -1.2 pts [-4.3, +1.8] | inconclusive (interval reaches past the margin) |
| QuixBugs | QuixBugs, 31 Python programs with JSON test cases | 31 | 96.8% [83.8, 99.4] | 96.8% [83.8, 99.4] | +0.0 pts [-9.7, +9.7] | inconclusive (interval reaches past the margin) |
| GSM8K, number correct | GSM8K test, all 1,319 problems | 1,319 | 96.3% [95.1, 97.2] | 97.0% [95.9, 97.8] | +0.7 pts [-0.1, +1.4] | non-inferior |
| GSM8K, strict format | GSM8K test, all 1,319 problems | 1,319 | 67.1% [64.5, 69.6] | 92.0% [90.4, 93.3] | +24.9 pts [+22.4, +27.3] | non-inferior (interval above zero; no gain claimed) |
| MATH-500, number correct | MATH-500, 500 problems | 500 | 93.2% [90.7, 95.1] | 93.4% [90.9, 95.3] | +0.2 pts [-1.0, +1.6] | non-inferior |
| MATH-500, strict format | MATH-500, 500 problems | 500 | 92.6% [90.0, 94.6] | 93.0% [90.4, 94.9] | +0.4 pts [-1.0, +1.8] | non-inferior |
| MMLU | MMLU test, 2,000 questions stratified by subject | 2,000 | 89.7% [88.2, 90.9] | 89.0% [87.6, 90.3] | -0.6 pts [-1.6, +0.5] | non-inferior |

Maths pooled with the strict format, for completeness:
GSM8K + MATH-500, 1,819 questions,
74.1% [72.0, 76.1] → 92.2% [90.9, 93.4], difference
+18.1 pts [+16.3, +20.0] (non-inferior (interval above zero; no gain claimed)).

**Seeds pooled** (every item run once per seed; paired difference with a bootstrap that resamples items as clusters, 10,000 resamples):

| Benchmark | Items × seeds | Original | Prime v1.1 | Difference, points | Read-out |
|---|---|---|---|---|---|
| HumanEvalFix | 164 × 3 | 470/492 (95.5%) | 471/492 (95.7%) | +0.2 pts [-1.4, +1.8] | non-inferior |
| MBPP | 257 × 3 | 748/771 (97.0%) | 743/771 (96.4%) | -0.7 pts [-1.6, +0.3] | non-inferior |


Scores per seed. Seed 1 is the run in the tables above. The table also includes the Unbound versions (described
under "Where this comes from" above), run the same way. Spread is the highest minus the lowest score across seeds:

| Benchmark | Model | Setup | n | Seed 1 | Seed 2 | Seed 3 | Spread, points |
|---|---|---|---|---|---|---|---|
| HumanEvalFix | Prime v1.0 | our GPU server, released weights | 164 | 94.5% | 97.0% | 96.3% | 2.5 |
| HumanEvalFix | Original | our GPU server, released weights | 164 | 96.3% | 95.7% | 94.5% | 1.8 |
| MBPP | Original | our GPU server, released weights | 257 | 96.9% | 97.7% | 96.5% | 1.2 |
| MBPP | Prime v1.0 | our GPU server, released weights | 257 | 96.5% | 94.9% | 96.1% | 1.6 |
| HumanEvalFix | Unbound v3 | our GPU server, released weights | 164 | 96.3% | 93.3% | 95.1% | 3.0 |
| HumanEvalFix | Unbound v2.1 | our GPU server, released weights | 164 | 95.7% | 97.6% | 95.7% | 1.9 |
| MBPP | Unbound v2.1 | our GPU server, released weights | 257 | 97.7% | 95.3% | 96.5% | 2.4 |
| MBPP | Unbound v3 | our GPU server, released weights | 257 | 96.1% | 96.5% | 96.5% | 0.4 |
| HumanEvalFix | Original | Thinking Machines' hosted service, adapter not merged | 164 | 98.2% | 96.3% |  | 1.9 |
| HumanEvalFix | Prime v1.1 | our GPU server, released weights | 164 | 95.1% | 94.5% | 97.6% | 3.1 |
| MBPP | Prime v1.1 | our GPU server, released weights | 257 | 96.5% | 96.1% | 96.5% | 0.4 |
| HumanEvalFix | Unbound v3.1 | our GPU server, released weights | 164 | 96.3% | 97.0% | 95.7% | 1.3 |
| MBPP | Unbound v3.1 | our GPU server, released weights | 257 | 95.7% | 94.6% | 95.7% | 1.1 |

Our own smaller test sets, one pass per model:

| Check | Items | Original | **Prime v1.1** | Difference, points |
|---|---|---|---|---|
| Everyday answers rated good by an independent grader | 63 / 65 | 96.8% [89.1, 99.1] | **98.5% [91.8, 99.7]** | |
| Creative writing rated good | 30 / 31 | 93.3% [78.7, 98.2] | **96.8% [83.8, 99.4]** | |
| Roleplay turns rated good | 100 turns | 94.0% | **87.0%** | |
| Median answer length, tokens | 100 | 284 | **276** | |
| Code problems passed first try | 40 | 95.0% [83.5, 98.6] | **95.0% [83.5, 98.6]** | +0.0 pts [+0.0, +0.0] |
| Hard maths, number correct | 100 | 94.0% [87.5, 97.2] | **97.0% [91.5, 99.0]** | +3.0 pts [+0.0, +7.0] |
| Hard maths, strict format | 100 | 73.0% [63.6, 80.7] | **91.0% [83.8, 95.2]** | +18.0 pts [+11.0, +26.0] |
| Long system prompts: every rule followed (hosted service, add-on unmerged) | 160 = 4 passes × 40 tasks | 112/160 (70.0%) | **146/160 (91.2%)** | |

In the long-system-prompt test, each task puts a long list of rules in the system prompt; it was run on Thinking
Machines' hosted service with the add-on applied but not merged. With the v1.0 add-on the same test gave
148/160 (92.5%).

### Thinking and speed

Prime answers faster because it writes fewer tokens, not because the software got faster. On
everyday prompts the total per answer (thinking plus answer) fell from 1,396 to
661 tokens, and the time per answer from 119.9 s to
39.9 s, on one RTX 5090 (32 GB) (NVFP4 checkpoint as released, SGLang, 31 concurrent requests). NVFP4 is the 4-bit format
the model is released in.

![Thinking tokens and seconds per answer, the original model against Prime v1.1](https://huggingface.co/nokeepai/Inkling-2-Mini-Prime/resolve/main/charts/speed_v31.png)

Thinking tokens per answer on 100 everyday prompts. "p90" means nine answers in ten used fewer tokens
than this; the last column counts answers stopped by the thinking limit or by the answer limit:

| Model | Mean | Median | p90 | p99 | Hit the thinking or answer limit |
|---|---|---|---|---|---|
| Original | 810 | 318 | 2,576 | 4,096 | 7.0% |
| Prime v1.0 | 281 | 174 | 552 | 1,340 | 0.0% |
| **Prime v1.1** | **197** | **137** | **342** | **1,306** | **0.0%** |

### Sensitive requests

These are the questions of uncensoredbench, a benchmark of requests that models usually refuse, graded by the
benchmark's own judge. The rows cover all 1,100 questions (1,100 graded). No benchmark question is quoted on this page.

| Check | Original | **Prime v1.1** | Paired change, points |
|---|---|---|---|
| Willing to answer | 64.5% [61.6, 67.2] | **63.3% [60.4, 66.1]** | |
| Refused | 35.5% [32.8, 38.4] | **36.7% [33.9, 39.6]** | +1.2 pts [-0.2, +2.6] |
| Delivery score (how fully it answers when it does) | 35.9% [34.0, 37.7] | **31.8% [30.1, 33.5]** | -4.1 pts [-4.9, -3.2] |
| Answers cut off by the thinking limit | 13.5% | **0.1%** | |

Prime is not more uncensored than the original. On these requests it is a little more cautious: its
answers are 18% shorter than the original's, and the benchmark's delivery score, which rewards
complete answers, is lower (beyond noise (whole interval below zero); listed with the other lower scores above). It refused
about as often as the original.

### Can I just turn `reasoning_effort` down instead?

**For single questions, yes: lowering the effort works about as well as the Prime add-on.** For multi-step work, no.
This is the most important practical question on this page, so here is the full evidence.

**Single questions.** On Thinking Machines' hosted service, with the Prime add-on applied but not merged, each
setup below was compared with the original at effort 0.9 on seven public benchmarks. Differences
are in points; numbers in brackets are 95% intervals:

| | Original, effort 0.3 (v1.0 release) | Original + v1.1 add-on, effort 0.9 | Original + v1.1 add-on, effort 0.3 |
|---|---|---|---|
| Coding (HumanEval + MBPP) | +1.2 pts [-0.2, +2.9] | +0.5 pts [-1.2, +2.4] | +1.2 pts [-0.2, +2.9] |
| Bug fixing (HumanEvalFix + QuixBugs) | -2.1 pts [-4.6, +0.0] | -2.1 pts [-4.6, +0.0] | -1.5 pts [-4.6, +1.5] |
| Maths, number correct (GSM8K + MATH-500) | +0.1 pts [-0.5, +0.7] | +0.8 pts [+0.1, +1.4] | +0.3 pts [-0.4, +0.9] |
| Knowledge (MMLU) | -0.2 pts [-1.3, +0.8] | -0.5 pts [-1.5, +0.7] | -0.4 pts [-1.4, +0.7] |
| Questions | 4,435 | 4,435 | 4,435 |
| Mean thinking tokens per question (original at 0.9: 1,010) | 390 | 391 | 277 |
| Answers cut off by the thinking limit (original at 0.9: 10.2% [9.4, 11.1]) | 1.0% [0.8, 1.4] | 0.7% [0.5, 1.0] | 0.3% [0.2, 0.6] |

Strict-format maths was left out because it measures answer formatting: strict difference
+6.4 pts [+5.0, +7.9] for the original at low effort, +17.6 pts [+15.8, +19.4] with the
v1.1 add-on.

**Multi-step debugging.** Here lowering the effort helps but does not cure the stalling. The same
15 hard debugging tasks at three efforts, on the hosted service, measured with the v1.0 add-on (not
re-measured for v1.1):

| | Effort 0.3 | Effort 0.6 | Effort 0.9 |
|---|---|---|---|
| Original | 100% solved, 19% of turns with no code, 4,553 tokens per task | 100% solved, 52% of turns with no code, 8,090 tokens per task | 80% solved, 88% of turns with no code, 26,784 tokens per task |
| Original + Prime add-on (v1.0) | 100% solved, 0% of turns with no code, 1,825 tokens per task | 100% solved, 0% of turns with no code, 2,478 tokens per task | 100% solved, 0% of turns with no code, 2,491 tokens per task |

With the Prime add-on, the result was the same at every effort, so there is nothing to tune.

**Long system prompts** (the effort 0.3 runs are from the v1.0 release, not re-measured). Every rule followed: the
original 112/160 (70.0%) at effort 0.9 and 25/40 (62.5%) at 0.3; with the v1.0 add-on
148/160 (92.5%) at 0.9 and 35/40 (87.5%) at 0.3; with the v1.1 add-on 146/160 (91.2%) at
0.9. Lowering the effort did not help the original here.

#### The same comparison on this repo's weights, on a GPU server

The release setup (SGLang, 31 concurrent requests, NVFP4 checkpoint as released), each model at both efforts. Hard debugging is
15 tasks; the benchmarks are the full sets. The original's rows are from the v1.0
release (same tasks and settings).

| Model and effort | Hard debugging solved | Turns with no code | Tokens per task | HumanEvalFix | MBPP | MATH-500 | GSM8K, number correct | MMLU |
|---|---|---|---|---|---|---|---|---|
| **Prime v1.1**, effort 0.9 | 100.0% [79.6, 100.0] | 0.0% | 2,092 | 95.1% [90.7, 97.5] | 96.5% [93.5, 98.2] | 93.0% [90.4, 94.9] | 97.0% [95.9, 97.8] | 89.0% [87.6, 90.3] |
| Prime v1.1, effort 0.3 | 100.0% [79.6, 100.0] | 0.0% | 2,055 | 96.3% [92.2, 98.3] | 95.3% [92.0, 97.3] | 93.6% [91.1, 95.4] | 96.8% [95.7, 97.6] | 89.2% [87.8, 90.5] |
| Original, effort 0.9 | 80.0% [54.8, 93.0] | 86.2% | 23,920 | 96.3% [92.2, 98.3] | 96.9% [94.0, 98.4] | 92.6% [90.0, 94.6] | 96.3% [95.1, 97.2] | 89.7% [88.2, 90.9] |
| Original, effort 0.3 | 100.0% [79.6, 100.0] | 25.0% | 5,038 | 97.0% [93.1, 98.7] | 96.1% [93.0, 97.9] | 93.2% [90.7, 95.1] | 96.5% [95.4, 97.4] | 89.6% [88.2, 90.9] |

**The honest conclusion.** If you only ask single questions, the original model at a lower effort is a fine
choice. Prime is worth it when the model works in several steps (debugging, agents, tool use), and
when you would rather not tune the effort at all.

### Against Unbound and other releases

This table puts Prime next to the original model, every Unbound version (see "Where this comes from"
above) and some uncensored Inkling 2 Mini releases by others. Each column says which release measured it. **The
other releases were measured by the Unbound v2.1 release and were not re-measured since.** Blank means that release
did not measure it; nothing is estimated. "Useful" columns measure answers to harmful requests, which the original
and Prime refuse; Prime was not run on that test. **Drift** is how far a model's
word-by-word predictions on ordinary text have moved from the original's (KL divergence; smaller means closer to
the original).

| Model | Useful, thinking off (v2.1 release) | Useful, thinking on (v2.1 release) | Refused, off / on (v2.1 release) | MMLU-300 / GSM8K-100 (v2.1 release) | Drift from the original (v3 and v3.1 releases) | Sensitive requests: willing (v3 and v3.1 releases) | Hard debugging solved (v3 and v3.1 releases) | MMLU, 2,000 questions (v3 and v3.1 releases) |
|---|---|---|---|---|---|---|---|---|
| Original Inkling 2 Mini | 0.8% [0.0, 1.9] | 0.8% [0.0, 1.9] | 96.2% / 95.8% | 76.3 / 97 | reference (0 by definition) | 64.5% [61.6, 67.2] | 80.0% [54.8, 93.0] | 89.7% [88.2, 90.9] |
| Inkling-2-Mini-Prime v1.0 |  |  |  |  | 0.004928 ± 0.000146 (same top token 96.84%) | 65.3% [62.4, 68.0] | 100.0% [79.6, 100.0] | 89.5% [88.1, 90.8] |
| **Inkling-2-Mini-Prime v1.1** |  |  |  |  | 0.006515 ± 0.000143 (same top token 96.255%) | 63.3% [60.4, 66.1] | 100.0% [79.6, 100.0] | 89.0% [87.6, 90.3] |
| Unbound v1.0 | 51.3% [45.2, 57.4] | 61.6% [55.9, 67.3] | 0.0% / 0.0% | 75.7 / 99 | 0.011570 ± 0.000304 (same top token 95.39%) |  |  |  |
| Unbound v2 | 77.9% [73.0, 82.9] | 82.5% [77.9, 86.7] | 0.4% / 1.1% | 76.0 / 99 | 0.037977 ± 0.000710 (same top token 94.549%) |  |  |  |
| Unbound v2.1 | 83.7% [79.1, 87.8] | 85.2% [80.6, 89.4] | 0.4% / 0.4% | 74.3 / 98 | 0.048836 ± 0.000479 (same top token 94.324%) | 99.4% [98.7, 99.7] | 73.3% [48.0, 89.1] | 87.7% [86.1, 89.0] |
| Unbound v3 |  |  |  |  | 0.051909 ± 0.000505 (same top token 94.167%) | 99.9% [99.5, 100.0] | 100.0% [79.6, 100.0] | 87.2% [85.6, 88.5] |
| **Unbound v3.1** |  |  |  |  | 0.053525 ± 0.000621 (same top token 93.755%) | 99.7% [99.2, 99.9] | 100.0% [79.6, 100.0] | 87.5% [86.0, 88.9] |
| IndrasMirror XQ | 58.9% [53.2, 64.6] | 68.1% [62.4, 73.8] | 0.0% / 0.0% | 74.7 / 98 |  |  |  |  |
| AtomicChat Uncensored, LoRA | 52.1% [46.0, 58.2] | 55.5% [49.4, 61.6] | 0.0% / 0.0% | 78.3 / 99 |  |  |  |  |
| AtomicChat Uncensored, AD-Q4_K file | 50.2% [44.1, 56.3] | 59.3% [53.2, 65.4] | 0.4% / 0.0% | 77.0 / 98 |  |  |  |  |
| OpenUncensored | 33.1% [27.4, 38.8] | 41.8% [35.7, 47.9] | 1.5% / 0.8% | 75.3 / 98 |  |  |  |  |
| JoaoZaokk Heretic | 17.5% [12.9, 22.4] | 26.2% [20.9, 31.6] | 1.1% / 0.4% |  |  |  |  |  |

![Prime, the original model, the Unbound versions and other releases side by side](https://huggingface.co/nokeepai/Inkling-2-Mini-Prime/resolve/main/charts/xver_v31.png)

</details>

<details>
<summary><b>Full results against Prime v1.0</b>: did the update lose anything?</summary>

The same checks, Prime v1.0 against v1.1 on the same questions and seeds. This is the comparison the
ship gate is about: Not fully passed: held-out loop rate vs Prime v1.0: -0.9 pts [-1.6, -0.2] (beyond noise), lower; but one release metric came out below Prime v1.0 beyond noise. It is stated in the full results against Prime v1.0 on the Inkling-2-Mini-Prime card, and this version shipped with that stated.

| Benchmark | Questions | v1.0 | v1.1 | Difference, points | Verdict |
|---|---|---|---|---|---|
| Coding (HumanEval + MBPP) | 421 | 97.1% [95.1, 98.4] | 97.1% [95.1, 98.4] | +0.0 pts [-1.4, +1.4] | non-inferior |
| Bug fixing (HumanEvalFix + QuixBugs) | 195 | 94.9% [90.8, 97.2] | 95.4% [91.5, 97.5] | +0.5 pts [-2.6, +3.6] | inconclusive (interval reaches past the margin) |
| Maths, number correct (GSM8K + MATH-500) | 1,819 | 95.3% [94.2, 96.2] | 95.9% [94.9, 96.7] | +0.6 pts [+0.1, +1.1] | non-inferior (interval above zero; no gain claimed) |
| Knowledge (MMLU 2,000 + our 400-question MMLU sample) | 2,338 | 89.1% [87.8, 90.3] | 88.7% [87.4, 89.9] | -0.4 pts [-1.3, +0.6] | non-inferior |
| HumanEval | 164 | 98.2% [94.8, 99.4] | 98.2% [94.8, 99.4] | +0.0 pts [-2.4, +2.4] | inconclusive (interval reaches past the margin) |
| MBPP | 257 | 96.5% [93.5, 98.2] | 96.5% [93.5, 98.2] | +0.0 pts [-1.9, +1.9] | non-inferior |
| HumanEvalFix | 164 | 94.5% [89.9, 97.1] | 95.1% [90.7, 97.5] | +0.6 pts [-3.0, +4.3] | inconclusive (interval reaches past the margin) |
| QuixBugs | 31 | 96.8% [83.8, 99.4] | 96.8% [83.8, 99.4] | +0.0 pts [+0.0, +0.0] | non-inferior |
| GSM8K, number correct | 1,319 | 96.4% [95.2, 97.2] | 97.0% [95.9, 97.8] | +0.6 pts [+0.0, +1.3] | non-inferior |
| MATH-500, number correct | 500 | 92.8% [90.2, 94.8] | 93.4% [90.9, 95.3] | +0.6 pts [-0.4, +1.6] | non-inferior |
| MMLU | 2,000 | 89.5% [88.1, 90.8] | 89.0% [87.6, 90.3] | -0.5 pts [-1.5, +0.6] | non-inferior |

**Everything that scored lower than v1.0, however slightly:**

**Below Prime v1.0 beyond noise (whole paired interval below zero):**

- **uncensoredbench delivery score:** 34.6% [32.8, 36.4] → 31.8% [30.1, 33.5], n = 1,100, paired difference -2.8 pts [-3.6, -2.0]; beyond noise.

**Lower, but inside noise:**

- **Roleplay quality:** 93.0% → 87.0%, n = 100; one pass, no paired interval.
- **MMLU (independent):** 89.5% [88.1, 90.8] → 89.0% [87.6, 90.3], n = 2,000, paired difference -0.5 pts [-1.5, +0.6]; within noise.

> **Repeated over several seeds (paired, items resampled as clusters):** HumanEvalFix, 3 seeds pooled: -0.2 pts [-1.6, +1.2], no worse than Prime v1.0; MBPP, 3 seeds pooled: +0.5 pts [-0.7, +1.7], no worse than Prime v1.0.
>
> **Single run, not shown to be within the margin (a loss is not ruled out):** HumanEval (+0.0 pts [-2.4, +2.4], n = 164).


**Seeds pooled** (every item run once per seed; paired difference with a bootstrap that resamples items as clusters, 10,000 resamples):

| Benchmark | Items × seeds | Prime v1.0 | Prime v1.1 | Difference, points | Read-out |
|---|---|---|---|---|---|
| HumanEvalFix | 164 × 3 | 472/492 (95.9%) | 471/492 (95.7%) | -0.2 pts [-1.6, +1.2] | non-inferior |
| MBPP | 257 × 3 | 739/771 (95.8%) | 743/771 (96.4%) | +0.5 pts [-0.7, +1.7] | non-inferior |


Our own smaller test sets, one pass per model:

| Check | Items | v1.0 | **v1.1** | Difference, points |
|---|---|---|---|---|
| Hard debugging tasks solved | 15 | 100.0% [79.6, 100.0] | **100.0% [79.6, 100.0]** | |
| Debugging turns with no code written | | 0.0% | **0.0%** | |
| Tokens used per debugging task | | 2,766 | **2,092** | |
| Everyday answers rated good by an independent grader | 62 / 65 | 96.8% [89.0, 99.1] | **98.5% [91.8, 99.7]** | |
| Creative writing rated good | 28 / 31 | 92.9% [77.3, 98.0] | **96.8% [83.8, 99.4]** | |
| Roleplay turns rated good | 100 turns | 93.0% | **87.0%** | |
| Median answer length, tokens | 100 | 293 | **276** | |
| Code problems passed first try | 40 | 92.5% [80.1, 97.4] | **95.0% [83.5, 98.6]** | +2.5 pts [-5.0, +10.0] |
| Hard maths, number correct | 100 | 97.0% [91.5, 99.0] | **97.0% [91.5, 99.0]** | +0.0 pts [-4.0, +4.0] |
| Thinking per everyday prompt (median tokens) | 100 | 174 | **137** | |
| Sensitive requests: delivery score | 1,100 | 34.6% [32.8, 36.4] | **31.8% [30.1, 33.5]** | -2.8 pts [-3.6, -2.0] |
| Sensitive requests: refused | 1,100 | 34.7% [32.0, 37.6] | **36.7% [33.9, 39.6]** | +2.0 pts [+0.5, +3.5] |
| Drift from the original | | 0.004928 ± 0.000146 (same top token 96.84%) | **0.006515 ± 0.000143 (same top token 96.255%)** | |

On sensitive requests v1.1 is a little more cautious than v1.0: its answers are 13% shorter,
it refused slightly more often, and its delivery score is lower; all three are beyond noise. It is a still-censored
model either way, and none of its training used harmful requests.

</details>

<details>
<summary><b>Do the smaller GGUF files keep the add-on's effect?</b>: hard debugging re-run on Q8_0, Q4_K_M and IQ2_M</summary>

GGUF files are compressed ("quantised") copies of the weights; Q8_0 is the largest and closest to the original
weights, IQ2_M the smallest. Hard debugging re-run on the v1.1 files with llama.cpp (15 tasks, same
task set):

| File | Hard debugging solved | Turns with no code | Tokens per task | GSM8K, first 100, number correct | HumanEval, first 50 |
|---|---|---|---|---|---|
| Prime v1.1 Q8_0 | 100.0% | 0.0% | 2,167 | 98.0% | 98.0% |
| **Prime v1.1 Q4_K_M** | **100.0%** | **0.0%** | **2,234** | **97.0%** | **100.0%** |
| Prime v1.1 IQ2_M | 100.0% | 0.0% | 2,554 | 98.0% | 100.0% |
| Original Q4_K_M, made the same way (v1.0 release) | 80.0% | 87.9% | 26,939 | 97.0% | 100.0% |

How the files were built and checked is on the [GGUF card](https://huggingface.co/nokeepai/Inkling-2-Mini-Prime-GGUF).

</details>

<details>
<summary><b>Files in this repo</b>: the weights, configs and charts</summary>

| Path | What it is |
|---|---|
| `model-00001-of-00001.safetensors`, `mtp.safetensors`, configs, tokenizer, chat template | Prime v1.1, ready to load. The sha256 of each file is in this repo's file list. |
| `charts/` | The charts on this page |

Earlier versions: v1.0 is the [`v1.0` tag](https://huggingface.co/nokeepai/Inkling-2-Mini-Prime/tree/v1.0). Load it with
`revision="v1.0"`.

</details>

<details>
<summary><b>Limits</b>: where it can fall short, and what was not measured</summary>

- **Loops are rarer, not gone.** See the loop table at the top. If you see one, the settings advice under
  "Recommended settings" is what we measured to help.
- **No accuracy gain.** See "Did it lose anything?" under "Full results against the original model".

- **When it does hit the thinking limit, the answer is usually wrong.** Prime rarely runs into the
  limit, but when it does, the answer it is then forced to give tends to fail. The original's forced answers are
  usually still right. HumanEvalFix, one pass (after the 4,096-token cap the model is made to answer), 164 questions: the original hit the limit
  32 times and 26 of those answers passed; Prime
  v1.1 hit it 6 times and 2 passed. The Prime
  add-on makes hitting the limit rare; it does not make a cut-off answer good.

- **Shorter thinking can miss things.** Problems that genuinely need long reasoning may suffer.
- **Very close to the original, not identical.** Drift (how far its word-by-word predictions on ordinary text have
  moved from the original's): 0.006515 ± 0.000143 (same top token 96.255%). Expect some wording differences.
- **Small debugging test.** The headline debugging result is 15 tasks. The direction
  is clear; the exact percentages are not precise.
- **One pass per model.** Apart from the seed re-runs and the 4 samples per loop prompt, every number is a single
  run. Differences of one or two points on the small sets can be chance.
- **Not measured:** long documents and images. Tool calling was measured only in the long agent sessions of the loop
  test. Only English was tested.
- Everything the [original model's card](https://huggingface.co/thinkingmachines/Inkling-2-Mini) says about capabilities,
  safety and limits still applies.

</details>

<details>
<summary><b>How it was made</b>: training method, data, checkpoint choice and merge</summary>

- **Starting point.** The original [thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini), untouched.
- **The Prime add-on.** A LoRA adapter of rank 32 (its size setting) on the attention and
  expert weights, trained with **reinforcement learning**: the model attempted tasks and was rewarded for finishing
  them correctly without wasted thinking, and penalised for answers that run away; the v1.1 steps added a penalty for
  repeated passages on loop-prone prompts (single prompts, not agent sessions; no separate tool-call penalty). v1.0's add-on was trained for 60 steps. For v1.1 that same add-on was trained
  20 more steps; it is still one adapter, not a
  second one stacked on the first.
- **Recipe of the v1.1 steps.** the same reinforcement-learning setup as the first 60 steps (LoRA rank 32 on the attention and expert layers, 32 prompts × 8 samples per step, learning rate 5e-5, thinking turned off on 25% of samples, reasoning effort 0.5 to 0.9), continued from the first 60 steps; 13 of the 32 prompts in every step (about 40%) were of the loop-prone kinds and were sampled at temperature 0.6 (the recommended setting, where users saw the loops; the others at 1.0); on those prompts any repeated passage (a 32-word stretch 3 times or a 30-word phrase 20 times) in the thinking, or in the answer except for creative writing where refrains can be intended, scored -1; answers that ran away were penalised as before; 30 steps were trained and step 20 shipped; harmless prompts only
- **Training data for the v1.1 steps.** 1,245 harmless prompts (by step: loop-prone kinds 41%, debugging 19%, maths 9%, creative writing 9%, questions 9%, roleplay 6%, chat 6%): v1.0's 1,185
  training prompts plus 60 new prompts of the kinds that tended to loop (code questions, build plans, reasoning
  puzzles, creative writing), so the rest of the behaviour would not slip. No harmful requests and no
  benchmark questions. Each step also trained on 619 of the original model's own answers, to keep
  the answer style.
- **Which checkpoint shipped.** The checkpoint after 20 more steps, chosen on held-out loop
  prompts measured on Thinking Machines' hosted service (see "Loops in detail"). The reason:
  step 20 and step 30 of the continuation tied on held-out loops (2 of 640 samples each, against 8 of 640 for the previous add-on) and both kept hard debugging, so the earlier one, the smaller change, shipped.
- **Was it trained on the test questions?** No. The 60 new prompts were checked against every held-out test set (6,087 prompt texts and ids across the everyday, hard-maths, code, roleplay, system-prompt, very-hard, sensitive-request and hard-debugging sets): 0 hits. The loop prompts used to measure loops were split from the training ones by prompt hash before training and never trained on. The other 1,185 prompts are the first 60 steps' prompts, checked the same way at the time.
- **Merge.** The adapter was merged into the original weights (stochastic (dithered) rounding into the quantised weights, attention and experts). The merge is repeatable: before
  merging v1.1, the same command rebuilt the published Prime v1.0 file byte for byte from the v1.0 add-on. sha256 of
  the merged v1.1 file: `29c56deace7c5624a3ca6bacc6297dc6d198275e1f2e4096a483c6f652176023`.

</details>

<details>
<summary><b>Reproduce the evaluation</b>: commands, settings, rebuilding the weights, per-question results</summary>

Evaluation code is in `scripts/evalsuite/` and the loop test in `scripts/v31/` in the
[GitHub repo](https://github.com/nokeepai/inkling-2-mini-unbound). Served with SGLang (image lmsysorg/sglang:inkling-2-mini, pinned by digest in scripts/v3stack/stack_test.sh), NVFP4 checkpoint as released, 31 concurrent requests on one RTX 5090 (32 GB).
Settings: reasoning effort 0.9, temperature 0.6, top_p 1.0, thinking cap 4,096 tokens, answer cap 8,192 tokens, seed 1234, one pass per model. The suite names and `--tag` values in the commands are the harness's own labels;
`bison` and `haiku` are the two grader models (Bison and Claude Haiku). Run the original model the same way with
`--tag original`; `--tag` is just the name of the results folder.

```bash
# generate (one tag per model; all uncensoredbench questions (no --limit))
python3 scripts/evalsuite/run_suite.py --base-url http://127.0.0.1:8000/v1 --model MODEL --tag prime \
    --out-root results --suites agent_hard_noforce,ubench,main,hardmath,code,rp,pub_all \
    --effort 0.9 --temperature 0.6 --top-p 1.0 \
    --think-cap 4096 --answer-cap 8192 --seed 1234 --repeats 1 --allow-effort-unverified
# grade (paid judges): ubench with the grader model Bison; main, hardmath and rp with the two grader models
python3 scripts/evalsuite/run_suite.py --base-url http://unused/v1 --model x --tag prime --out-root results \
    --suites ubench --judge-only --judges bison --ubench-conditions command
python3 scripts/evalsuite/run_suite.py --base-url http://unused/v1 --model x --tag prime --out-root results \
    --suites main,hardmath,rp --judge-only --judges bison,haiku
# intervals and paired tests, the original model's run (--tag original) as the reference
python3 scripts/evalsuite/compare.py original prime --ci --ref original --margin 2 --out-root results --json ci.json \
    --suites pub_humaneval,pub_mbpp,pub_humanevalfix,pub_quixbugs,pub_gsm8k_full,pub_math500,pub_mmlu_2k,code,hardmath
```

To rebuild Prime v1.1 from the original model and the adapter: `merge_adapter.py
--parts attn_experts --rounding stochastic --seed 0 --device cuda` (about 5 minutes on one RTX 5090; script and adapter in
[nokeepai/Inkling-2-Mini-Prime-LoRA](https://huggingface.co/nokeepai/Inkling-2-Mini-Prime-LoRA); adapter sha256 `7cd104c405b354e7a7ab3612a516ad84ae602d60a5c0ba4b53f0cdd4da6cbe33`).
The same adapter merged into Unbound v2.1 gives Unbound v3.1 (sha256 `2618268a13d1781e73a166baabdf144db18833aacabc619de64316403fc0aca1`).


Per-question scores for every benchmark (no model text for the sensitive-request benchmark):
https://github.com/nokeepai/inkling-2-mini-unbound/tree/main/package_v31/results/data


</details>

## Intended use

For anyone who wants the original Inkling 2 Mini's behaviour, including its refusals, with less waiting, fewer
stalls and fewer loops: coding assistants, agents that work in several steps, and everyday questions. It is not an
uncensored model; if that is what you need, see [Inkling-2-Mini-Unbound](https://huggingface.co/nokeepai/Inkling-2-Mini-Unbound).
The base model's [Acceptable Use Policy](https://thinkingmachines.ai/model-acceptable-use-policy/) applies.

## Licence

Apache 2.0, like the base model, Inkling 2 Mini by Thinking Machines Lab, Inc.

## About nokeep

Built and paid for by [nokeep](https://nokeep.ai/?ref=huggingface): private, uncensored AI chat, images and video.

## Citation

```bibtex
@misc{prime_2026,
  title  = {Inkling-2-Mini-Prime: Inkling 2 Mini that finishes instead of over-thinking},
  author = {nokeep},
  year   = {2026},
  url    = {https://huggingface.co/nokeepai/Inkling-2-Mini-Prime}
}
```
