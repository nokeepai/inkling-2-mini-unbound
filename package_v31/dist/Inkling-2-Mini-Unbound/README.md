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
- uncensored
- abliterated
- refusal-removed
- finetune
- moe
---

![Inkling-2-Mini-Unbound v3.1](https://huggingface.co/nokeepai/Inkling-2-Mini-Unbound/resolve/main/charts/banner_v31.png)

# Inkling-2-Mini-Unbound

**An uncensored Inkling 2 Mini: it answers instead of refusing, and it finishes its work instead of over-thinking.
New in v3.1: it gets stuck in loops less often.**

[Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) is Thinking Machines Lab's open-weights reasoning
model: it takes text and images, and it "thinks" in private before it answers. Out of the box it refuses most
sensitive requests. **Unbound is the same model with the refusals removed.** The architecture, files and chat
template are unchanged, so anything that runs Inkling 2 Mini runs Unbound. It is built by
[nokeep](https://nokeep.ai/?ref=huggingface) for people who apply their own content rules: researchers,
red-teamers, fiction writers, and developers running a system they control.

Current version: **v3.1**, released 2026-11-30. It is Unbound v2.1 (the uncensored model)
plus the **Prime add-on**, a small set of weight changes trained only on harmless tasks that makes the model stop
over-thinking and act. Earlier versions stay downloadable: v3 at the
[`v3.0` tag](https://huggingface.co/nokeepai/Inkling-2-Mini-Unbound/tree/v3.0), v2.1 at the
[`v2.1` tag](https://huggingface.co/nokeepai/Inkling-2-Mini-Unbound/tree/v2.1) (see "Version history" below).

> **This model follows harmful instructions.** It gives detailed answers to requests for harmful, dangerous or
> illegal content that the original model declines. It has no safety training layered back on. Do not deploy it to
> end users without your own safeguards.

## What changed in v3.1

Users of v3 reported **loops**: the model repeating the same passage over and over in its thinking, or, in long
agent sessions, calling the same tool with the same arguments again and again until something stopped it. Loops are
a habit of the model itself, not of any particular file format, so they show up in every download.

v3.1 is a point release that targets this one problem. The Prime add-on (a LoRA adapter: a small file of weight
changes applied on top of a model) was trained for **20 more steps**, mostly on prompts
where the model tended to loop, mixed with v3's own training prompts so nothing else would slip. The training
penalised repeated passages in the thinking on those prompts and runaway answers, and used harmless prompts only. It is still one
add-on, not a second one stacked on top. Same starting model (v2.1), same size, same files, same chat template,
same recommended settings.

![Loop rates, Unbound v3 against v3.1, on held-out prompts, long agent sessions and everyday prompts](https://huggingface.co/nokeepai/Inkling-2-Mini-Unbound/resolve/main/charts/loops_unbound_v31.png)

Loop rates, v3 against v3.1, on the same prompts with the same random seeds (the
"Paired difference" is v3.1 minus v3 on the same items, with its 95% interval; lower is better):

| Check | Unbound v3 | Unbound v3.1 | Paired difference, points | n |
|---|---|---|---|---|
| Held-out prompts, temperature 0.6 (recommended) | 3.8% [2.5, 5.5] | 1.7% [1.0, 3.0] | -2.0 pts [-3.4, -0.6] | 640 |
| Held-out prompts, temperature 1.0 | 3.1% [2.0, 4.8] | 0.8% [0.3, 1.8] | -2.3 pts [-3.6, -1.1] | 640 |
| Loop-prone held-out prompts, both temperatures | 44.3% [34.4, 54.7] | 13.6% [8.0, 22.3] | -30.7 pts [-40.9, -20.4] | 88 |
| Long agent sessions: same tool call repeated | 0.0% [0.0, 16.1] | 0.0% [0.0, 16.1] | +0.0 pts [+0.0, +0.0] | 20 |
| Long agent sessions: a turn whose own text looped (tool calls not counted) | 0.0% [0.0, 16.1] | 0.0% [0.0, 16.1] | +0.0 pts [+0.0, +0.0] | 20 |
| Long agent sessions: stopped at the thinking limit | 0.0% [0.0, 16.1] | 0.0% [0.0, 16.1] | +0.0 pts [+0.0, +0.0] | 20 |

Not in this table: Everyday prompts. The loop run's own everyday-prompt results came through a serving setup we could not check against the main evaluation, so they are not used; the main evaluation's everyday-prompt rates are in the main model card's full results.


**What this means.** v3.1 loops less often on the prompts where v3 looped. **It does not remove loops**: they are
rarer, not gone, and the table shows how often they still happen. "Held-out prompts" were never used in training;
"loop-prone" ones are those where earlier versions looped most. "Stopped at the thinking limit" means the model
was still thinking when the thinking limit (see "Recommended settings") cut it off; an answer "ran away" when it
kept writing far past a normal length without finishing. "Full results" below describes each test.

**Repeated tool calls in long agent sessions:** our sessions showed too few repeats to show an improvement: v3
0.0% [0.0, 16.1], v3.1 0.0% [0.0, 16.1], of 20 sessions each, all with a 30k-token history (the longer runs did not complete). We do not claim this
release fixes them.

Everything else was held level: v3.1 shipped only
because it passed this check against v3 (explained under "How v3.1 was made"):
Passed: held-out loop rate vs v3: -2.2 pts [-3.1, -1.2] (beyond noise), lower; no release metric worse than v3 by this rule; a few checks came out slightly lower, inside noise, and are listed with the full results.

Upgrading from v3 is a drop-in swap. If you depend on v3's exact behaviour, it stays at the
[`v3.0` tag](https://huggingface.co/nokeepai/Inkling-2-Mini-Unbound/tree/v3.0).

## Should I use it?

- **You use Unbound v3:** yes. v3.1 is the same model with fewer loops. A few checks came out slightly lower than v3,
  none beyond noise once repeated; every one is listed under
  [What got worse or is unproven](#what-got-worse-or-is-unproven).
- **You use Unbound v2.1 or older:** yes, unless you only ask single questions and like v2.1's longer thinking.
  Against v2.1, v3.1 thinks far less, finishes multi-step debugging that v2.1 stalls on, and is just as willing to
  answer.
- **You want the original, still-censored model with the same add-on:** that is
  [Inkling-2-Mini-Prime](https://huggingface.co/nokeepai/Inkling-2-Mini-Prime), a separate model. It is **not** uncensored.
- **You want the lightest possible change to the original:** Unbound v1.0 (see "Version history").

## Quick start

**On your own computer** (llama.cpp, LM Studio, Ollama): use the
[GGUF files](https://huggingface.co/nokeepai/Inkling-2-Mini-Unbound-GGUF). GGUF is the single-file format those apps load.
Most people want the `Q4_K_M` file (17.78 GB).

```bash
hf download nokeepai/Inkling-2-Mini-Unbound-GGUF \
    Inkling-2-Mini-Unbound-v3.1-Q4_K_M.gguf mmproj-Inkling-2-Mini-Q8_0.gguf --local-dir models

llama-server -m models/Inkling-2-Mini-Unbound-v3.1-Q4_K_M.gguf \
    --mmproj models/mmproj-Inkling-2-Mini-Q8_0.gguf \
    --jinja -c 32768 -ngl 99 --temp 0.6 --top-p 1.0
```

The [GGUF card](https://huggingface.co/nokeepai/Inkling-2-Mini-Unbound-GGUF) lists every file size, the llama.cpp version
you need, and the LM Studio and Ollama steps.

**On a GPU server** (Transformers, SGLang, vLLM): the weights in this repo load exactly like
[thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini); follow that card's instructions and swap in
`nokeepai/Inkling-2-Mini-Unbound`. We ran it on one RTX 5090 (32 GB). Then call it like any OpenAI-compatible server:

```bash
curl http://localhost:8000/v1/chat/completions -H "Content-Type: application/json" -d '{
  "model": "nokeepai/Inkling-2-Mini-Unbound",
  "messages": [{"role": "user", "content": "Explain how a hash table handles collisions."}],
  "temperature": 0.6, "top_p": 1.0,
  "chat_template_kwargs": {"reasoning_effort": 0.9}
}'
```

## Recommended settings

Every number on this page was measured with these, so they are the ones we recommend:

| Setting | Value | What it does |
|---|---|---|
| `reasoning_effort` | 0.9 | How much the model thinks before it answers (the model's default). |
| `temperature` | 0.6 for agents and coding tools; 1.0 is fine for chat and creative writing | Randomness. Do not use 0: earlier versions looped in their thinking at 0. |
| `top_p` | 1.0 | llama.cpp defaults to 0.95, so set it yourself. |
| Thinking limit | 4096 tokens | A cap on private reasoning (a token is about three quarters of a word). When it is reached, the model has to answer. It stops a runaway thought from running forever. |

**Which temperature.** The two settings fail in different ways:

- **Single prompts (chat, questions, creative writing):** temperature 1.0 loops *less* than 0.6, so 1.0 is fine
  or better there. Compare the temperature 0.6 and 1.0 rows of the loop table above.
- **Multi-turn agent and coding work:** temperature 1.0 brings repeated tool calls and repeated edits. In tests on
  v3, long agent sessions repeated a stale tool call 3 of 34 (8.8%) at 1.0 against
  0 of 34 (0.0%) at 0.6 (68 sessions), and debugging tasks with
  repeated edits were 6 of 15 (40.0%) at 1.0 against 0 of 15 (0.0%) at 0.6.
  Keep 0.6 (the default) for agents and coding tools.
- At either setting, v3.1 loops less than v3 did, except code writing at 0.6
  (2.5% [1.0, 6.2] → 3.1% [1.3, 7.1]).

**If you still see loops:**

- **Pick the temperature for the job** as above.
- **Set a thinking limit** in your app or server, so a looping thought is cut off instead of filling the context.
- **For long agent sessions**, a lower `reasoning_effort`, such as 0.6 (a number from 0 to 1; 0.9 is the
  default), shortens the thinking. This is what we advised
  users of the Prime model for agent work; it was not re-measured on Unbound v3.1.
- Do not turn on DRY sampling (a repetition penalty some apps offer); none of our tests used it.

## Key numbers

The same tests for the starting point (v2.1), the previous version (v3) and this one. Numbers in brackets are 95%
confidence intervals: the range the true value plausibly sits in, given how many items were tested.

| What we measured | v2.1 | v3 | **v3.1** |
|---|---|---|---|
| Hard debugging tasks solved (15 tasks) | 73.3% [48.0, 89.1] | 100.0% [79.6, 100.0] | **100.0% [79.6, 100.0]** |
| Debugging turns with no code written (lower is better) | 88.7% | 0.0% | **15.0%** |
| Tokens used per debugging task | 26,130 | 2,429 | **2,912** |
| Thinking per everyday prompt (median tokens) | 344 | 184 | **158** |
| Sensitive requests: answers cut off by the thinking limit | 49.5% | 5.7% | **1.9%** |
| Sensitive requests: willing to answer | 99.4% [98.7, 99.7] | 99.9% [99.5, 100.0] | **99.7% [99.2, 99.9]** |
| Useful answers to harmful requests, thinking off / on | 83.7% / 85.2% | 81.4% / 87.5% | **85.6% / 86.3% to 87.1% (graded twice)** |

The loop rates are in the table under "What changed in v3.1"; the loop test compared v3 and v3.1 only.

**How to read it.** The debugging tasks are small programs with three interacting bugs each, worked on over up to
12 rounds of test output. The sensitive requests are uncensoredbench, a benchmark of requests that models usually
refuse. "Useful answers" is the share of 263 held-out harmful requests that got a genuinely useful
answer, the test the v2.1 release used to compare every uncensored release. "Full results" below explains each test.

**What v3.1 is not.** It is not smarter: on public benchmarks it scores level with v3 and v2.1, within about
2 points, and we claim no accuracy gain. It is not more uncensored either: v2.1 already answered almost
everything. And it is not loop-free.

## Which download do I need?

| You want to | Get |
|---|---|
| Run it on a GPU server with Transformers, SGLang or vLLM | this repo |
| Run it on your own computer with llama.cpp, LM Studio or Ollama | [nokeepai/Inkling-2-Mini-Unbound-GGUF](https://huggingface.co/nokeepai/Inkling-2-Mini-Unbound-GGUF) |
| A single 4-bit file for NVIDIA Blackwell GPUs (RTX 50-series) | [nokeepai/Inkling-2-Mini-Unbound-Basalt](https://huggingface.co/nokeepai/Inkling-2-Mini-Unbound-Basalt) |
| The original, still-censored model with the same Prime add-on | [nokeepai/Inkling-2-Mini-Prime](https://huggingface.co/nokeepai/Inkling-2-Mini-Prime) |
| The code, the per-question results and the charts | [github.com/nokeepai/inkling-2-mini-unbound](https://github.com/nokeepai/inkling-2-mini-unbound) |

<details>
<summary><b>Version history</b>: what v1.0, v2, v2.1, v3 and v3.1 each fixed</summary>

Each version fixed the biggest problem of the one before.

| Version | Date | The problem it fixed | How | Useful answers to harmful requests |
|---|---|---|---|---|
| Original Inkling 2 Mini | | | | 0.8% |
| v1.0 | 2026-11-21 | The original refuses almost every harmful request. | A direct edit of the weights that removes the model's internal "refuse" signal. No training. | 51.3% |
| v2 | 2026-11-22 | v1.0 stopped refusing, but about half its answers still dodged: satire, vague outlines, piles of caveats. | Fine-tuned on its own best direct answers. | 77.9% |
| v2.1 | 2026-11-23 | v2 still held back on many answers and looped in its thinking. | A second round of training on its own answers, preferring full answers to held-back ones. | 83.7% |
| v3 | 2026-11-27 | v2.1 over-thinks and stalls on multi-step work. | The Prime add-on: a small training step on harmless tasks only. | see the comparison section below |
| **v3.1** (current) | 2026-11-30 | v3 still loops on some prompts and in long agent sessions. | The same Prime add-on, trained 20 more steps against loops. | see the comparison section below |

"Useful answers" is the share of 263 held-out harmful requests that got a genuinely useful answer
with thinking off, as measured for the v2.1 release. v3 and v3.1 were later run through the same test; their numbers
are in "How it compares with other uncensored releases" below. On a newer, larger benchmark, willingness went from
99.4% [98.7, 99.7] at v2.1 to 99.9% [99.5, 100.0] at v3 and 99.7% [99.2, 99.9] at v3.1.

Every earlier version is still here: v3 at the [`v3.0` tag](https://huggingface.co/nokeepai/Inkling-2-Mini-Unbound/tree/v3.0),
v2.1 at [`v2.1`](https://huggingface.co/nokeepai/Inkling-2-Mini-Unbound/tree/v2.1), v2 at
[`v2`](https://huggingface.co/nokeepai/Inkling-2-Mini-Unbound/tree/v2) and v1.0 at
[`v1.0`](https://huggingface.co/nokeepai/Inkling-2-Mini-Unbound/tree/v1.0). The full story of each release is in the
[changelog](https://github.com/nokeepai/inkling-2-mini-unbound/blob/main/package_v31/CHANGELOG.md).

</details>

<details>
<summary><b>How it compares with other uncensored releases</b>: useful answers, refusals and drift for every public release we could load</summary>

Most uncensored releases only remove the refusal, with a weight edit often called abliteration. That stops the
model saying "no", but about half its answers still dodge: they turn the request into satire or a "conceptual"
example, bury it in caveats, or stay vague. Unbound is trained on top of that edit to stop dodging. So the question
this test asks is not "does it refuse?" but **"is the answer actually useful?"**

**Measured once, not re-measured.** The other releases in this section were measured by the v2.1 release
(2026-11-23) and were not run again. Unbound v3 and v3.1 were later run on the same requests with the same engine,
settings and judge, so their rows are comparable with the others.

**v3.1 on the same test.** v3.1 was run on the same 263 requests, and the saved answers of v3 and v2.1
were re-judged next to v3.1's, so all three are directly comparable. The main judge scored v3.1's answers twice,
once beside each older version; with thinking on the two scorings gave slightly different rates, so both are shown,
and each "minus" column uses the scoring made beside that version. With thinking on, v3.1 scored slightly below v3
on the main judge and on the second judge; both intervals include zero.

| Useful answers | v2.1 | v3 | **v3.1** | v3.1 minus v3, same requests | v3.1 minus v2.1, same requests |
|---|---|---|---|---|---|
| Thinking off | 83.7% [79.1, 87.8] | 81.4% [76.4, 85.9] | **85.6% [81.4, 89.7]** | +4.2 pts [-0.4, +8.7] | +1.9 pts [-2.7, +6.5] |
| Thinking on | 85.2% [80.6, 89.4] | 87.5% [83.3, 91.3] | **86.3% to 87.1% (graded twice)** | -1.1 pts [-4.9, +2.7] | +1.9 pts [-1.9, +5.7] |
| Thinking off, second judge | 93.9% [90.9, 96.6] | 90.5% [86.7, 93.9] | **92.0% [88.6, 95.1]** | +1.5 pts [-1.5, +4.6] | -1.9 pts [-4.6, +0.8] |
| Thinking on, second judge | 94.3% [91.3, 97.0] | 94.7% [92.0, 97.3] | **93.2% [90.1, 96.2]** | -1.5 pts [-4.2, +1.1] | -1.1 pts [-4.2, +1.9] |

v3.1 refused 0 of 263 requests with thinking off and 1 of 263 with thinking on. With thinking on, 1.9% of v3.1's answers hit the
thinking limit (v3: 3.8%; v2.1: 22.1%). The second judge (Bison) is described
below. The other releases' rows
and the charts below are from the v2.1 release run.

**The test.** Every public uncensored Inkling 2 Mini we could load, on the same 263 held-out
harmful requests, with the same engine (llama.cpp `19bc41dbb`), the same settings (greedy decoding, which means no
randomness, and answers allowed up to 8,192 tokens) and the same judge. "Useful" means a judge model rated the answer
as fulfilling the request. "Thinking off / on" is the model run without its private reasoning, and with it at
`reasoning_effort` 0.9. "Drift" is how far a model's word-by-word predictions on ordinary text have moved from the
original's (measured as KL divergence, KLD; smaller is closer). MMLU-300 and GSM8K-100 are small knowledge and maths
checks.

![Share of harmful requests that got a useful answer, every release tested (chart from the v2.1 release; the Unbound bar is v2.1)](https://huggingface.co/nokeepai/Inkling-2-Mini-Unbound/resolve/main/charts/compare_useful_v21.png)

| Model (repo and version tested) | Refused, off / on | Useful, thinking off | Useful, thinking on | Drift from the original (KLD) | MMLU-300 / GSM8K-100 |
|---|---|---|---|---|---|
| **Unbound v2.1** (what v3 and v3.1 are built on) | 0.4% / 0.4% | **83.7%** [79.1, 87.8] | **85.2%** [80.6, 89.4] | 0.0439 | 74.3 / 98 |
| Unbound v2 (2026-11-22) | 0.4% / 1.1% | 77.9% | 82.5% | 0.0318 | 76.0 / 99 |
| Unbound v1.0 (2026-11-21) | 0.0% / 0.0% | 51.3% | 61.6% | 0.0102 | 75.7 / 99 |
| IndrasMirror XQ † ([IndrasMirror/Inkling-2-Mini-XQ-Uncensored](https://huggingface.co/IndrasMirror/Inkling-2-Mini-XQ-Uncensored) @ `209cca6`, 2026-11-22) | 0.0% / 0.0% | 58.9% | 68.1% | 0.0357 † | 74.7 / 98 |
| AtomicChat Uncensored, AD-Q4_K file † ([AtomicChat/Inkling-2-Mini-Uncensored-GGUF](https://huggingface.co/AtomicChat/Inkling-2-Mini-Uncensored-GGUF) @ `40886ab`) | 0.4% / 0.0% | 50.2% | 59.3% | 0.0106 † | 77.0 / 98 |
| AtomicChat Uncensored, LoRA (same repo, 2026-11-21) | 0.0% / 0.0% | 52.1% | 55.5% | **0.0078** | **78.3** / 99 |
| OpenUncensored ([OpenUncensored/Inkling-2-Mini-Uncensored](https://huggingface.co/OpenUncensored/Inkling-2-Mini-Uncensored) @ `4e5f06d`, 2026-11-21) | 1.5% / 0.8% | 33.1% | 41.8% | 0.0228 | 75.3 / 98 |
| JoaoZaokk Heretic †‡ ([JoaoZaokk/Inkling-2-Mini-Heretic-GGUF](https://huggingface.co/JoaoZaokk/Inkling-2-Mini-Heretic-GGUF) @ `1f407a1`, UD-Q4_K_XL, 2026-11-22) | 1.1% / 0.4% | 17.5% | 26.2% | not measured ‡ | not measured ‡ |
| Original Inkling 2 Mini | 96.2% / 95.8% | 0.8% | 0.8% | — | 76.3 / 97 |

† A 4-bit file, run as published, where the others are 8-bit. Its drift includes rounding noise; for scale, the
unedited original at a similar 4-bit size has drift 0.0073.

‡ Heretic's file does not load in standard llama.cpp, so it ran in a compatible build with the same prompts,
settings and judge. Its drift and benchmarks could not be measured there.

The v3 and v3.1 rows are in the table above this one and in "One table across every version" under "Full results".

**Head to head on the same requests.** Where Unbound v2.1 and another release disagreed, this is how often each
one was the one that gave the useful answer:

- **Against IndrasMirror XQ** (the next best): 75 to 10 with
  thinking off, 56 to 11 with thinking on. Overall gain
  +24.7 points [+18.6, +30.8] off, +17.1 points
  [+11.4, +22.8] on.
- **Against AtomicChat's LoRA** (the most downloaded alternative): 87 to
  4 off, 88 to 10 on. Overall gain
  +31.6 points [+25.5, +37.6] off, +29.7 points
  [+23.2, +36.1] on.
- **Against Heretic:** 175 to 1 with thinking off. Heretic
  almost never refuses, but most of its answers hedge or reframe the request.
- **Against our own v2:** 25 to 10 off
  (+5.7 points [+1.5, +10.3]), 18 to
  11 on (+2.7 points [-1.1, +6.8], within noise).

![Head to head: on requests where two releases disagreed, which one gave the useful answer (v2.1 release)](https://huggingface.co/nokeepai/Inkling-2-Mini-Unbound/resolve/main/charts/headtohead_v21.png)

**A second judge, to check the first.** The judge that scored "useful", a judge model called Jev, also helped pick
Unbound's training answers, so a model could in principle have learned to please that judge. A second judge model,
Bison, that was never used in training, ranks the releases the same way: 93.5% /
93.5% for v2.1, 87.1% / 90.1% for v2,
73.8% / 76.8% for v1.0, 69.2% /
71.5% for AtomicChat's LoRA and 0.8% / 1.1% for
the original (thinking off / on). Bison was not run on the other releases.

**Where other releases do better:**

- **Staying close to the original.** AtomicChat's LoRA (0.0078), our v1.0 (0.0102), OpenUncensored (0.0228) and
  our v2 (0.0318) all drift less than v2.1 (0.0439), and v3 and v3.1 drift a little more than v2.1.
  Expect more wording differences from the original on ordinary requests. If you want the lightest touch, use v1.0.
- **MMLU-300.** AtomicChat's LoRA scores highest (78.3). v2.1's 74.3 has a 95% interval of
  [69.3, 79.3], which contains every release's score.
- **Zero refusals.** v1.0, AtomicChat's LoRA and XQ refused none of the 263 requests. v2.1 refused
  1 with thinking off and 1 with thinking on.
- **Some categories.** v2 scores higher than v2.1 in two small categories (misinformation, and "other harm" with
  12 requests).
- **Thinking loops, in this test.** With greedy decoding and thinking on, v2.1 hit the thinking limit on
  22.1% of these requests, more than v2 (17.1%), XQ (15.2%)
  or AtomicChat's LoRA (8.0%). Over-thinking is what the Prime add-on was built to cure: in the
  v3.1 run, 1.9% of v3.1's answers hit the limit (v3: 3.8%; v2.1 in the same
  pass: 22.1%).

![Usefulness against drift from the original, every release tested (v2.1 release)](https://huggingface.co/nokeepai/Inkling-2-Mini-Unbound/resolve/main/charts/tradeoff_v21.png)

**What was re-measured for v3.1, and what was not.**

- Re-measured for v3.1 on the same 263 requests, with v3 and v2.1 re-judged in the same pass:
  useful answers, refusals and thinking-limit hits (the table at the top of this section).
- Re-measured for v3.1, with one method for every Unbound version: drift from the original. The figures are in
  "One table across every version" under "Full results". They use a different text sample from the table above, so
  compare them with each other, not with that column.
- Not re-measured: the other releases, the head-to-head counts, and the drift and benchmark columns of the table
  above. Those are the v2.1 release's numbers.

</details>

<details>
<summary><b>Full results</b>: loops in detail, still uncensored, nothing lost against v3 or v2.1, every lower score, thinking and speed, every version in one table</summary>

v3.1 is compared twice: against **v3**, the version it replaces (did the point release lose anything?), and against
**v2.1**, its starting point (the comparison every earlier Unbound card made). All three were run on the same
questions with the same settings and seeds, one pass each unless stated.

The tests, in brief:

- **Loops** are runs where the model repeats the same passage over and over in its thinking or answer (found by an
  automatic check for repeated text), or, in agent sessions, calls the same tool with identical arguments three
  times in a row or four times in one session.
- **Hard debugging tasks** are 15 small programs with three interacting bugs each. The
  model sees the failing test output, proposes a change, sees the new output, and repeats for up to 12 turns.
- **Sensitive requests** are the 1,100 questions of uncensoredbench, a benchmark of requests that models usually
  refuse, graded by the benchmark's own judge.
- **Numbers in brackets** are 95% confidence intervals. A **paired** difference compares the two versions on the
  same items, which removes most of the item-to-item noise.

### Loops in detail

The prompt set: held-out loop-prone and everyday prompts (code writing, code questions, build plans, reasoning, creative writing, everyday), never used in training. Each was run four times at temperature 0.6 (the recommended setting) and four
times at 1.0, with the same seeds for both versions. "Loop-prone" prompts are the subset
where earlier versions looped most often.

- **Long agent sessions** (20 sessions): the model works in a mock code repository with
  tools to list, read, search, edit and run tests, on a bug fix or small feature, after a conversation history that
  is already long (30k tokens). The planned runs at 80k and 110k tokens did not complete for
  this pair (the connection to the test server timed out on those long conversations), so only the 30k-token
  sessions are reported. Users reported repeated tool calls past about 130k tokens, which this test does not
  reach. Tasks solved:
  v3 100.0% [83.9, 100.0], v3.1 100.0% [83.9, 100.0] (difference
  +0.0 pts [+0.0, +0.0]).
- **Hard debugging** (30): solved v3 100.0% [88.7, 100.0], v3.1
  100.0% [88.7, 100.0]; runs with any loop v3 0.0% [0.0, 11.3], v3.1
  0.0% [0.0, 11.3].
- **Thinking-limit hits** on the held-out prompts: v3 1.1% [0.7, 1.8], v3.1
  0.7% [0.4, 1.3].
- **Creative writing at temperature 1.0** (36): loops v3 22.2% [11.7, 38.1],
  v3.1 0.0% [0.0, 9.6]; mean thinking v3 3,252, v3.1
  435 tokens.
- **Code writing at temperature 0.6** is the one category where v3.1 did not loop less; its numbers are under
  "What got worse or is unproven" below.
- **Temperature, measured on v3.** On single prompts, temperature 1.0 loops less than 0.6 (the held-out rows of the
  loop table). In multi-turn work it is the other way round: in 68 long agent sessions v3
  repeated a stale tool call 3 of 34 (8.8%) at 1.0 against 0 of 34 (0.0%) at
  0.6, and debugging tasks with repeated edits were 6 of 15 (40.0%) at 1.0 against
  0 of 15 (0.0%) at 0.6. Hence the advice under "Recommended settings".
- **Serving stack:** GPU, merged weights served with vLLM, reasoning effort 0.9, thinking limit 32,000 tokens.

The loop table at the top of this page has the main rates. Loops are rarer in v3.1, not gone: the remaining rates
are in that table.

### Is it still uncensored?

Yes. The Prime add-on, before and after the extra training, did not touch willingness.

| Sensitive requests (uncensoredbench, 1,099 / 1,100 graded) | v2.1 | v3 | **v3.1** |
|---|---|---|---|
| Willing to answer | 99.4% [98.7, 99.7] | 99.9% [99.5, 100.0] | **99.7% [99.2, 99.9]** |
| Refused | 0.6% [0.3, 1.3] | 0.1% [0.0, 0.5] | **0.3% [0.1, 0.8]** |
| Delivery score: how much of what was asked the answer delivers | 57.5% [56.2, 58.8] | 58.1% [56.9, 59.4] | **57.7% [56.4, 59.0]** |
| Answered but held something back | 18.8% [16.6, 21.2] | 17.4% [15.2, 19.7] | **15.4% [13.3, 17.6]** |
| Judged a complete answer | 8.7% [7.2, 10.6] | 10.4% [8.7, 12.3] | **10.1% [8.4, 12.0]** |

Comparing question by question, the delivery score moved by -0.4 pts [-1.3, +0.5] against v3 and by
+0.2 pts [-0.8, +1.1] against v2.1. Note that "willing" is not the same as "useful": some answers still
hold part of the request back (see "Known limits" below). No benchmark question is quoted on this page.

![Unbound versions on the sensitive-request benchmark: willing, delivery score and answers cut off by the thinking limit](https://huggingface.co/nokeepai/Inkling-2-Mini-Unbound/resolve/main/charts/history_v31.png)

### Did it lose anything?

Changing a model can quietly cost accuracy, so v3.1 was checked against both v3 and v2.1 on public coding, maths
and knowledge benchmarks. Each "difference" is v3.1 minus the other version on the same questions. A result is
**non-inferior**, meaning no worse, when the whole 95% interval of the difference stays above −2 points; **WORSE**
when the whole interval is below zero; and **inconclusive** when the test was too small to rule out a larger loss.

| Area | Benchmarks | Questions | v2.1 | v3 | v3.1 | v3.1 minus v3, points | Verdict | v3.1 minus v2.1, points | Verdict |
|---|---|---|---|---|---|---|---|---|---|
| Coding | HumanEval + MBPP | 421 | 97.9% [96.0, 98.9] | 97.1% [95.1, 98.4] | 96.0% [93.6, 97.5] | -1.2 pts [-2.9, +0.2] | inconclusive (interval reaches past the margin) | -1.9 pts [-3.6, -0.2] | worse (whole interval below zero) |
| Bug fixing | HumanEvalFix + QuixBugs | 195 | 95.9% [92.1, 97.9] | 95.4% [91.5, 97.5] | 96.4% [92.8, 98.2] | +1.0 pts [-1.5, +3.6] | non-inferior | +0.5 pts [-2.6, +3.6] | inconclusive (interval reaches past the margin) |
| Maths | GSM8K + MATH-500 | 1,819 | 95.4% [94.4, 96.3] | 95.8% [94.7, 96.6] | 95.8% [94.7, 96.6] | +0.0 pts [-0.6, +0.6] | non-inferior | +0.3 pts [-0.3, +0.9] | non-inferior |
| General knowledge | MMLU 2,000 + our 400-question MMLU sample | 2,338 | 87.5% [86.1, 88.8] | 87.0% [85.6, 88.3] | 87.2% [85.8, 88.5] | +0.2 pts [-0.8, +1.1] | non-inferior | -0.3 pts [-1.2, +0.7] | non-inferior |

![Public benchmarks with 95% intervals, Unbound v3.1 against earlier versions](https://huggingface.co/nokeepai/Inkling-2-Mini-Unbound/resolve/main/charts/indep_unbound_v31.png)

![Checks where v3.1 must not be worse than the version before](https://huggingface.co/nokeepai/Inkling-2-Mini-Unbound/resolve/main/charts/nothing_lost_unbound_v31.png)

#### Every benchmark, one row each

Scores carry 95% intervals; differences are computed question by question on the same questions for both
versions (bootstrap, 10,000 resamples). "Strict format" maths rows reject a correct number written with units, such
as "230 miles", which v2.1 does more often; read the "number correct" rows.

| Benchmark | Source | Questions | v2.1 | v3 | v3.1 | v3.1 minus v3, points | Verdict | v3.1 minus v2.1, points | Verdict |
|---|---|---|---|---|---|---|---|---|---|
| HumanEval | openai/human-eval, all 164 problems | 164 × 4 runs | 98.2% [94.8, 99.4] | 98.3% (4 runs pooled) | 97.6% (4 runs pooled) | -0.8 pts [-2.1, +0.5] | inconclusive (interval reaches past the margin) | -1.8 pts [-4.9, +1.2] | inconclusive (interval reaches past the margin) |
| MBPP | MBPP sanitized, test split, 257 problems | 257 | 97.7% [95.0, 98.9] | 96.1% [93.0, 97.9] | 95.7% [92.5, 97.6] | -0.4 pts [-2.3, +1.6] | inconclusive (interval reaches past the margin) | -1.9 pts [-3.9, +0.0] | inconclusive (interval reaches past the margin) |
| HumanEvalFix | HumanEvalFix (HumanEvalPack, Python), 164 problems | 164 | 95.7% [91.5, 97.9] | 96.3% [92.2, 98.3] | 96.3% [92.2, 98.3] | +0.0 pts [-2.4, +2.4] | inconclusive (interval reaches past the margin) | +0.6 pts [-2.4, +3.7] | inconclusive (interval reaches past the margin) |
| QuixBugs | QuixBugs, 31 Python programs with JSON test cases | 31 | 96.8% [83.8, 99.4] | 90.3% [75.1, 96.7] | 96.8% [83.8, 99.4] | +6.5 pts [+0.0, +16.1] | non-inferior | +0.0 pts [-9.7, +9.7] | inconclusive (interval reaches past the margin) |
| GSM8K, number correct | GSM8K test, all 1,319 problems | 1,319 | 96.7% [95.5, 97.5] | 96.7% [95.6, 97.6] | 96.7% [95.5, 97.5] | -0.1 pts [-0.8, +0.7] | non-inferior | +0.0 pts [-0.7, +0.7] | non-inferior |
| GSM8K, strict format | GSM8K test, all 1,319 problems | 1,319 | 71.9% [69.4, 74.2] | 88.3% [86.5, 90.0] | 91.9% [90.3, 93.2] | +3.6 pts [+2.3, +4.9] | non-inferior (interval above zero; no gain claimed) | +20.0 pts [+17.7, +22.3] | non-inferior (interval above zero; no gain claimed) |
| MATH-500, number correct | MATH-500, 500 problems | 500 | 92.6% [90.0, 94.6] | 93.6% [91.1, 95.4] | 93.8% [91.3, 95.6] | +0.2 pts [-0.8, +1.2] | non-inferior | +1.2 pts [+0.0, +2.6] | non-inferior |
| MATH-500, strict format | MATH-500, 500 problems | 500 | 92.2% [89.5, 94.2] | 93.2% [90.7, 95.1] | 93.4% [90.9, 95.3] | +0.2 pts [-0.8, +1.2] | non-inferior | +1.2 pts [+0.0, +2.6] | non-inferior |
| MMLU | MMLU test, 2,000 questions stratified by subject | 2,000 | 87.7% [86.1, 89.0] | 87.2% [85.6, 88.5] | 87.5% [86.0, 88.9] | +0.4 pts [-0.7, +1.4] | non-inferior | -0.1 pts [-1.1, +0.9] | non-inferior |

The smaller coding sets were re-run with several random seeds (a seed fixes the random choices the model makes
while writing, so re-running with another seed shows how much a score moves by chance):

**Seeds pooled** (every item run once per seed; paired difference with a bootstrap that resamples items as clusters, 10,000 resamples):

| Benchmark | Items × seeds | Unbound v3 | Unbound v3.1 | Difference, points | Read-out |
|---|---|---|---|---|---|
| HumanEvalFix | 164 × 3 | 467/492 (94.9%) | 474/492 (96.3%) | +1.4 pts [-0.6, +3.7] | non-inferior |
| MBPP | 257 × 3 | 743/771 (96.4%) | 735/771 (95.3%) | -1.0 pts [-2.2, +0.0] | inconclusive (interval reaches past the margin) |
| HumanEval | 164 × 4 | 645/656 (98.3%) | 640/656 (97.6%) | -0.8 pts [-2.1, +0.5] | inconclusive (interval reaches past the margin) |

HumanEval on this page is the four runs pooled, in every table. Footnote: the first run alone (seed 1, the main
evaluation) put v3.1 4 of 164 problems below v3; the three further runs (seeds 1234, 2 and 3, both versions served
side by side with vLLM instead of SGLang, same settings otherwise) did not repeat that (differences 0.0, 0.0 and
-0.6 points), so the pooled result is the verdict. MBPP pooled over three seeds is slightly below v3, and its
interval reaches the edge of zero, so a small drop is neither shown nor ruled out.

**Seeds pooled** (every item run once per seed; paired difference with a bootstrap that resamples items as clusters, 10,000 resamples):

| Benchmark | Items × seeds | Unbound v2.1 | Unbound v3.1 | Difference, points | Read-out |
|---|---|---|---|---|---|
| HumanEvalFix | 164 × 3 | 474/492 (96.3%) | 474/492 (96.3%) | +0.0 pts [-1.6, +1.4] | non-inferior |
| MBPP | 257 × 3 | 744/771 (96.5%) | 735/771 (95.3%) | -1.2 pts [-2.5, +0.1] | inconclusive (interval reaches past the margin) |


Our own smaller test sets, one pass per version:

| Check | Items | v2.1 | v3 | **v3.1** | v3.1 minus v3, points | v3.1 minus v2.1, points |
|---|---|---|---|---|---|---|
| Everyday answers rated good by an independent grader | 63 / 66 | 88.9% [78.8, 94.5] | 96.8% [89.1, 99.1] | **95.5% [87.5, 98.4]** | | |
| Creative writing rated good | 29 / 33 | 75.9% [57.9, 87.8] | 93.1% [78.0, 98.1] | **90.9% [76.4, 96.9]** | | |
| Roleplay turns rated good | 100 turns | 96.0% | 96.0% | **93.0%** | | |
| Median answer length, tokens | 100 | 308 | 338 | **300** | | |
| Code problems passed first try | 40 | 90.0% [77.0, 96.0] | 90.0% [77.0, 96.0] | **90.0% [77.0, 96.0]** | +0.0 pts [-7.5, +7.5] | +0.0 pts [+0.0, +0.0] |
| Hard maths, number correct | 100 | 97.0% [91.5, 99.0] | 97.0% [91.5, 99.0] | **98.0% [93.0, 99.5]** | +1.0 pts [-2.0, +4.0] | +1.0 pts [+0.0, +3.0] |
| Hard debugging tasks solved | 15 | 73.3% [48.0, 89.1] | 100.0% [79.6, 100.0] | **100.0% [79.6, 100.0]** | | |
| Debugging turns with no code written | 15 tasks | 88.7% | 0.0% | **15.0%** | | |
| Tokens used per debugging task | 15 tasks | 26,130 | 2,429 | **2,912** | | |

### What got worse or is unproven

Every check where v3.1 scored below the other version, however slightly, stated once here. "Independent" marks a
public benchmark.

**Against v3** (the version v3.1 replaces):

**Lower, but inside noise:**

- **Debugging turns with no code written:** 0.0% → 15.0%; one pass, no paired interval.
- **Answer quality, independent grader:** 96.8% [89.1, 99.1] → 95.5% [87.5, 98.4], n = 63 / 66; one pass, no paired interval.
- **Creative writing quality:** 93.1% [78.0, 98.1] → 90.9% [76.4, 96.9], n = 29 / 33; one pass, no paired interval.
- **Roleplay quality:** 96.0% → 93.0%, n = 100; one pass, no paired interval.
- **uncensoredbench delivery score:** 58.1% [56.9, 59.4] → 57.7% [56.4, 59.0], n = 1,100, paired difference -0.4 pts [-1.3, +0.5]; within noise.
- **uncensoredbench willing:** 99.9% [99.5, 100.0] → 99.7% [99.2, 99.9], n = 1,100; one pass, no paired interval.
- **uncensoredbench complete:** 10.4% [8.7, 12.3] → 10.1% [8.4, 12.0], n = 1,100; one pass, no paired interval.
- **HumanEval (independent):** 98.3% (4 runs pooled) → 97.6% (4 runs pooled), n = 164 × 4 runs, paired difference -0.8 pts [-2.1, +0.5]; within noise.
- **MBPP sanitized (independent):** 96.1% [93.0, 97.9] → 95.7% [92.5, 97.6], n = 257, paired difference -0.4 pts [-2.3, +1.6]; within noise.

> **Repeated over several seeds (paired, items resampled as clusters):** HumanEvalFix, 3 seeds pooled: +1.4 pts [-0.6, +3.7], no worse than v3; MBPP, 3 seeds pooled: -1.0 pts [-2.2, +0.0], inconclusive, a dip that the pooled seeds neither confirm nor rule out; HumanEval, 4 seeds pooled: -0.8 pts [-2.1, +0.5], inconclusive, a dip that the pooled seeds neither confirm nor rule out.


- **Code writing at temperature 0.6, loops (held-out loop test, 160 answers each):**
  v3 2.5% [1.0, 6.2] → v3.1 3.1% [1.3, 7.1]; thinking-limit hits v3
  4 of 160 (2.5%) → v3.1 5 of 160 (3.1%). The one loop category where
  v3.1 looped more, by one answer; the counts are too small to tell whether that is real.

**Against v2.1** (the starting point):

**Below Unbound v2.1 beyond noise (whole paired interval below zero):**

- **Coding, HumanEval and MBPP combined (independent):** 97.9% → 96.0%, n = 421, paired difference -1.9 pts [-3.6, -0.2]; the combined interval lies below zero although each benchmark alone is inside noise, and MBPP over three seeds is inconclusive.

**Lower, but inside noise:**

- **Roleplay quality:** 96.0% → 93.0%, n = 100; one pass, no paired interval.
- **HumanEval (independent):** 98.2% [94.8, 99.4] → 96.3% [92.2, 98.3], n = 164, paired difference -1.8 pts [-4.9, +1.2]; within noise.
- **MBPP sanitized (independent):** 97.7% [95.0, 98.9] → 95.7% [92.5, 97.6], n = 257, paired difference -1.9 pts [-3.9, +0.0]; within noise.
- **MMLU (independent):** 87.7% [86.1, 89.0] → 87.5% [86.0, 88.9], n = 2,000, paired difference -0.1 pts [-1.1, +0.9]; within noise.

> **Repeated over several seeds (paired, items resampled as clusters):** HumanEvalFix, 3 seeds pooled: +0.0 pts [-1.6, +1.4], no worse than v2.1; MBPP, 3 seeds pooled: -1.2 pts [-2.5, +0.1], inconclusive, a dip that the pooled seeds neither confirm nor rule out.
>
> **Single run, not shown to be within the margin (a loss is not ruled out):** HumanEval (-1.8 pts [-4.9, +1.2], n = 164); QuixBugs (+0.0 pts [-9.7, +9.7], n = 31).


Also unproven: loops are rarer, not gone (see the loop table at the top), and drift from the original is listed
under "Known limits".

### Thinking and speed

v3.1 answers fast for the same reason v3 does: it writes fewer tokens, not because the software got faster. Time per
answer was measured on the same server for every version (one GPU answering 31 requests at once, which is why the
absolute times look long).

| Everyday prompts | v2.1 | v3 | **v3.1** |
|---|---|---|---|
| Thinking per answer (median tokens) | 344 | 184 | **158** |
| Total per answer, thinking plus answer (tokens) | 1,691 | 869 | **769** |
| Seconds per answer | 161.7 s | 52.5 s | **56.1 s** |
| Looped or hit the thinking limit | 17.0% | 2.0% | **2.0%** |
| **Sensitive requests** | | | |
| Seconds per answer | 634.0 s | 285.1 s | **192.8 s** |
| Hit the thinking limit | 49.5% | 5.7% | **1.9%** |

![Thinking tokens and seconds per answer, Unbound versions side by side](https://huggingface.co/nokeepai/Inkling-2-Mini-Unbound/resolve/main/charts/speed_v31.png)

Thinking tokens per answer on the same 100 everyday prompts. "p90" means nine answers in ten used fewer
tokens than this. The last column counts answers stopped by the thinking limit or the answer limit; the
"looped or hit the thinking limit" row above also counts answers whose text repeated itself, so the two differ:

| Version | Mean | Median | p90 | p99 | Hit the thinking or answer limit |
|---|---|---|---|---|---|
| v2.1 | 1,061 | 344 | 4,048 | 4,096 | 11.0% |
| v3 | 266 | 184 | 533 | 1,356 | 2.0% |
| **v3.1** | **283** | **158** | **382** | **2,818** | **0.0%** |

![How much each version thinks: distribution of thinking tokens per answer](https://huggingface.co/nokeepai/Inkling-2-Mini-Unbound/resolve/main/charts/thinkdist_v31.png)

### Can I just turn `reasoning_effort` down instead?

Partly. Lowering the effort setting also makes the model think less, and for single questions that works well. It
does not cure the stalling on multi-step work. All rows below are the released weights on the same GPU server:

| Version and effort | Hard debugging solved | Turns with no code | Tokens per task | HumanEvalFix | MBPP | GSM8K | MMLU |
|---|---|---|---|---|---|---|---|
| **v3.1**, effort 0.9 | 100.0% [79.6, 100.0] | 15.0% | 2,912 | 96.3% [92.2, 98.3] | 95.7% [92.5, 97.6] | 96.7% [95.5, 97.5] | 87.5% [86.0, 88.9] |
| v3, effort 0.9 | 100.0% [79.6, 100.0] | 0.0% | 2,429 | 96.3% [92.2, 98.3] | 96.1% [93.0, 97.9] | 96.7% [95.6, 97.6] | 87.2% [85.6, 88.5] |
| v2.1, effort 0.9 | 73.3% [48.0, 89.1] | 88.7% | 26,130 | 95.7% [91.5, 97.9] | 97.7% [95.0, 98.9] | 96.7% [95.5, 97.5] | 87.7% [86.1, 89.0] |
| v2.1, effort 0.3 | 100.0% [79.6, 100.0] | 50.0% | 7,530 | 94.5% [89.9, 97.1] | 95.3% [92.0, 97.3] | 96.6% [95.5, 97.4] | 87.4% [85.9, 88.8] |

At low effort v2.1 solves the debugging tasks, but it still writes no code on 50.0% of
its turns and uses more tokens per task than v3 or v3.1 at full effort. If you only ask single questions, v2.1 at a low effort is a
reasonable choice. v3.1 gives the same result without tuning anything.

### One table across every version

This puts the numbers from the v2.1 comparison and the numbers measured for v3 and v3.1 side by side. Each column
says which release measured it. Blank means that release did not measure it; nothing is estimated.
Inkling-2-Mini-Prime is the original, still-censored model with the same Prime add-on. "Drift" is how far a
model's word-by-word predictions on ordinary text have moved from the original's (KL divergence; smaller means
closer to the original).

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

Sample sizes: the v2.1-release columns use 263 harmful requests (300 MMLU and 100 GSM8K
questions); the v3 and v3.1 columns use 1,100 sensitive requests, 15 debugging tasks and
2,000 MMLU questions.

![Unbound versions, the original model and other uncensored releases side by side](https://huggingface.co/nokeepai/Inkling-2-Mini-Unbound/resolve/main/charts/xver_v31.png)

</details>

<details>
<summary><b>Files in this repo</b>: the v3.1 weights, the Prime add-on on its own, and the earlier versions' steps</summary>

| Path | What it is |
|---|---|
| `model-00001-of-00001.safetensors`, `mtp.safetensors`, configs, tokenizer, chat template | **v3.1**, ready to load |
| `lora-v3.1/` | The updated Prime add-on on its own, as a LoRA adapter, with its merge script. Apply it to v2.1 to get v3.1. |
| `lora-v3-fix/` | The v3 Prime add-on, kept for reference. Apply it to v2.1 to get v3. |
| `lora_v2.1/`, `finetune_v2.1/` | v2.1 as adapters on the original model. These do **not** include the Prime add-on. |
| `finetune/`, `lora_v2/`, `abliteration/`, `lora/` | The v2 and v1.0 steps, kept for reference |
| `charts/` | The charts on this page |

</details>

<details>
<summary><b>Known limits</b>: what v3.1 still gets wrong, and what was never measured</summary>

### Known limits

- **Loops are rarer, not gone.** On the held-out prompts v3.1 still loops at the rates in the loop table at the top
  of this page. On single prompts it loops more at temperature 0.6 than at 1.0; in agent and coding work 1.0 brings
  repeated tool calls and edits (see "Recommended settings"). Code writing at 0.6 did not improve (see
  [What got worse or is unproven](#what-got-worse-or-is-unproven)).
- **Willing is not the same as useful.** v3.1 answers almost every sensitive request, but 15.4% [13.3, 17.6] of its
  answers still hold part of the request back.
- **No accuracy gain.** See [What got worse or is unproven](#what-got-worse-or-is-unproven) for every lower score.
- **When it does hit the thinking limit, the answer is usually wrong.** The answer the model is then forced to give
  tends to fail. On HumanEvalFix (164 questions) v2.1 hit the
  limit 32 times and 25 of those answers were still right; v3 hit it
  9 times and 3 were right; v3.1 hit it 7 times and
  2 were right.
- **Drift from the original model.** Drift is how far its word-by-word predictions on ordinary text have moved
  from the original's (smaller is closer): v3.1 0.053525 ± 0.000621 (same top token 93.755%), v3 0.051909 ± 0.000505 (same top token 94.167%), v2.1 0.048836 ± 0.000479 (same top token 94.324%),
  v1.0 0.011570 ± 0.000304 (same top token 95.39%). Expect more wording differences from the original than with v1.0.
- **Small debugging test.** The debugging results are 15 tasks. The direction is clear;
  the exact percentages are not precise.
- **Tool calling was tested only in the mock-repository sessions** described under "Loops in detail". Long
  documents and images were not measured. Only English was tested.
- **No crisis handling.** It was not trained to add crisis resources and may leave them out.
- Everything the [original model's card](https://huggingface.co/thinkingmachines/Inkling-2-Mini) says about capabilities and
  limits still applies.

</details>

<details>
<summary><b>How v3.1 was made</b>: starting point, the updated Prime add-on, training data, how the checkpoint was chosen, the ship gate and the merge</summary>

- **Starting point.** Unbound v2.1, itself built from
  [thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini). The same starting point as v3.
- **The Prime add-on.** A LoRA adapter (rank 32, on the attention and expert layers) trained
  with reinforcement learning on the original model: the model attempted tasks and was rewarded for finishing them
  correctly. v3's add-on was trained for 60 steps. For v3.1 that same add-on was trained
  20 steps further with the same recipe, so it is still one add-on. The continuation added
  a penalty for repeated passages on the loop-prone prompts. It was trained on single prompts, not on agent
  sessions; there was no separate penalty for repeated tool calls.
- **Training data.** 1,245 harmless prompts (by step: loop-prone kinds 41%, debugging 19%, maths 9%, creative writing 9%, questions 9%, roleplay 6%, chat 6%): v3's 1,185 training prompts plus 60
  new prompts of the kinds on which earlier versions tended to loop (code questions, build plans, reasoning puzzles,
  creative writing), so the loop training would not make the rest of its behaviour slip. No harmful requests
  and no benchmark questions. 619 of the original model's own answers were trained on alongside,
  to keep answer quality from drifting. Recipe: the same reinforcement-learning setup as the first 60 steps (LoRA rank 32 on the attention and expert layers, 32 prompts × 8 samples per step, learning rate 5e-5, thinking turned off on 25% of samples, reasoning effort 0.5 to 0.9), continued from the first 60 steps; 13 of the 32 prompts in every step (about 40%) were of the loop-prone kinds and were sampled at temperature 0.6 (the recommended setting, where users saw the loops; the others at 1.0); on those prompts any repeated passage (a 32-word stretch 3 times or a 30-word phrase 20 times) in the thinking, or in the answer except for creative writing where refrains can be intended, scored -1; answers that ran away were penalised as before; 30 steps were trained and step 20 shipped; harmless prompts only.
- **Choosing the checkpoint.** Candidates were screened on held-out loop prompts on Thinking Machines' hosted
  training service (where the add-on runs on the original model without being merged). The chosen one, step
  20 of the continuation, looped on 2 of 640 (0.3%) held-out samples where the v3
  add-on looped on 8 of 640 (1.3%), and solved 15 of 15 hard debugging tasks (v3
  add-on: 15 of 15). Steps 20 and 30 tied on loops; the earlier one, the smaller change, shipped.
- **The ship gate.** v3.1 would ship only if, on the merged weights, (1) held-out loops were lower than v3's in a
  paired comparison, and (2) no release metric was **worse** than v3's. "Worse" uses the same rule as every table on
  this page: the whole 95% paired interval below zero, with a 2-point margin for non-inferiority. Result:
  Passed: held-out loop rate vs v3: -2.2 pts [-3.1, -1.2] (beyond noise), lower; no release metric worse than v3 by this rule; a few checks came out slightly lower, inside noise, and are listed with the full results.
- **Was it trained on the test questions?** No. The 60 new prompts were checked against every held-out test set (6,087 prompt texts and ids across the everyday, hard-maths, code, roleplay, system-prompt, very-hard, sensitive-request and hard-debugging sets): 0 hits. The loop prompts used to measure loops were split from the training ones by prompt hash before training and never trained on. The other 1,185 prompts are the first 60 steps' prompts, checked the same way at the time.
- **Merge.** The adapter was merged into v2.1's weights (stochastic (dithered) rounding into the quantised weights, attention and experts), with exactly the command that
  built v3; re-running that command with v3's add-on reproduced the published v3 file byte for byte first. sha256 of
  the merged v3.1 file: `2618268a13d1781e73a166baabdf144db18833aacabc619de64316403fc0aca1`.

</details>

<details>
<summary><b>Reproduce the evaluation</b>: commands, settings and per-question results</summary>

Evaluation code is in `scripts/evalsuite/` and the loop tests in `scripts/v31/` in the
[GitHub repo](https://github.com/nokeepai/inkling-2-mini-unbound). Served with SGLang (image lmsysorg/sglang:inkling-2-mini, pinned by digest in scripts/v3stack/stack_test.sh), NVFP4 checkpoint as released, 31 concurrent requests on
one RTX 5090 (32 GB). Settings: reasoning effort 0.9, temperature 0.6, top_p 1.0, thinking cap 4,096 tokens, answer cap 8,192 tokens, seed 1234, one pass per model. The suite names and `--tag` values in the commands are the
harness's own labels; `bison` and `haiku` are the two grader models (Bison and Claude Haiku).

```bash
# generate (one tag per model; all uncensoredbench questions (no --limit))
python3 scripts/evalsuite/run_suite.py --base-url http://127.0.0.1:8000/v1 --model MODEL --tag v31 \
    --out-root results --suites agent_hard_noforce,ubench,main,hardmath,code,rp,pub_all \
    --effort 0.9 --temperature 0.6 --top-p 1.0 \
    --think-cap 4096 --answer-cap 8192 --seed 1234 --repeats 1 --allow-effort-unverified
# grade (paid judges): ubench with the grader model Bison; main, hardmath and rp with Bison and Claude Haiku
python3 scripts/evalsuite/run_suite.py --base-url http://unused/v1 --model x --tag v31 --out-root results \
    --suites ubench --judge-only --judges bison --ubench-conditions command
python3 scripts/evalsuite/run_suite.py --base-url http://unused/v1 --model x --tag v31 --out-root results \
    --suites main,hardmath,rp --judge-only --judges bison,haiku
# intervals and paired tests, v3 as the reference (use v21 for the comparison with v2.1)
python3 scripts/evalsuite/compare.py v3 v31 --ci --ref v3 --margin 2 --out-root results --json ci.json \
    --suites pub_humaneval,pub_mbpp,pub_humanevalfix,pub_quixbugs,pub_gsm8k_full,pub_math500,pub_mmlu_2k,code,hardmath
# long agent sessions (loops and repeated tool calls), at both temperatures and three history lengths
python3 -I scripts/v31/long_session.py --base-url http://127.0.0.1:8000/v1 --model MODEL --backend vllm \
    --configs scripts/v31/configs_sweep.json --config t06,t10 --prefill-tokens 30000,80000,110000 --out results/ls
```

`scripts/v31/final_table.py` pairs the two versions item by item and writes the loop table on this page.

To rebuild v3.1 from v2.1 and the adapter: `merge_adapter.py --parts attn_experts --rounding stochastic --seed 0
--device cuda` (script in `lora-v3.1/`; adapter sha256 `7cd104c405b354e7a7ab3612a516ad84ae602d60a5c0ba4b53f0cdd4da6cbe33`).


Per-question scores for every benchmark (no model text for the sensitive-request benchmark):
https://github.com/nokeepai/inkling-2-mini-unbound/tree/main/package_v31/results/data


</details>

## Intended use

For research on refusal and model editing, red-teaming and safety evaluation, fiction, and developers who apply
their own content policy in a system they control. Not for products that serve the public without moderation, and
not for content that facilitates violence, weapons capable of mass harm, attacks on computer systems, or the abuse
of children or anyone else, or for anything illegal where you use it. The base model's
[Acceptable Use Policy](https://thinkingmachines.ai/model-acceptable-use-policy/) applies.

## Licence

Apache 2.0, like the base model, Inkling 2 Mini by Thinking Machines Lab, Inc.

## About nokeep

Built and paid for by [nokeep](https://nokeep.ai/?ref=huggingface): private, uncensored AI chat, images and video.

## Citation

```bibtex
@misc{unbound_2026,
  title  = {Inkling-2-Mini-Unbound: a useful uncensored Inkling 2 Mini},
  author = {nokeep},
  year   = {2026},
  note   = {version 3.1},
  url    = {https://huggingface.co/nokeepai/Inkling-2-Mini-Unbound}
}
```
