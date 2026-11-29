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

![Inkling-2-Mini-Unbound v3.1](charts/banner_v31.png)

# Inkling-2-Mini-Unbound

**An uncensored Inkling 2 Mini: it answers instead of refusing, and it finishes its work instead of over-thinking.
New in {{names.version}}: it gets stuck in loops less often.**

[Inkling 2 Mini](https://huggingface.co/{{names.stock_repo}}) is Thinking Machines Lab's open-weights reasoning
model: it takes text and images, and it "thinks" in private before it answers. Out of the box it refuses most
sensitive requests. **Unbound is the same model with the refusals removed.** The architecture, files and chat
template are unchanged, so anything that runs Inkling 2 Mini runs Unbound. It is built by
[nokeep](https://nokeep.ai/?ref=huggingface) for people who apply their own content rules: researchers,
red-teamers, fiction writers, and developers running a system they control.

Current version: **{{names.version}}**, released {{names.release_date}}. It is Unbound v2.1 (the uncensored model)
plus the **Prime add-on**, a small set of weight changes trained only on harmless tasks that makes the model stop
over-thinking and act. Earlier versions stay downloadable: v3 at the
[`v3.0` tag](https://huggingface.co/{{names.unbound_repo}}/tree/v3.0), v2.1 at the
[`v2.1` tag](https://huggingface.co/{{names.unbound_repo}}/tree/v2.1) (see "Version history" below).

> **This model follows harmful instructions.** It gives detailed answers to requests for harmful, dangerous or
> illegal content that the original model declines. It has no safety training layered back on. Do not deploy it to
> end users without your own safeguards.

## What changed in v3.1

Users of v3 reported **loops**: the model repeating the same passage over and over in its thinking, or, in long
agent sessions, calling the same tool with the same arguments again and again until something stopped it. Loops are
a habit of the model itself, not of any particular file format, so they show up in every download.

v3.1 is a point release that targets this one problem. The Prime add-on (a LoRA adapter: a small file of weight
changes applied on top of a model) was trained for **{{names.adapter_steps_new}} more steps**, mostly on prompts
where the model tended to loop, mixed with v3's own training prompts so nothing else would slip. The training
penalised repeated passages in the thinking on those prompts and runaway answers, and used harmless prompts only. It is still one
add-on, not a second one stacked on top. Same starting model (v2.1), same size, same files, same chat template,
same recommended settings.

![Loop rates, Unbound v3 against v3.1, on held-out prompts, long agent sessions and everyday prompts](charts/loops_unbound_v31.png)

Loop rates, v3 against v3.1, on the same prompts with the same random seeds (the
"Paired difference" is v3.1 minus v3 on the same items, with its 95% interval; lower is better):

{{auto.loops_table_unbound}}

**What this means.** v3.1 loops less often on the prompts where v3 looped. **It does not remove loops**: they are
rarer, not gone, and the table shows how often they still happen. "Held-out prompts" were never used in training;
"loop-prone" ones are those where earlier versions looped most. "Stopped at the thinking limit" means the model
was still thinking when the thinking limit (see "Recommended settings") cut it off; an answer "ran away" when it
kept writing far past a normal length without finishing. "Full results" below describes each test.

**Repeated tool calls in long agent sessions:** our sessions showed too few repeats to show an improvement: v3
{{loops.session_tool_repeat_v3_v31v3}}, v3.1 {{loops.session_tool_repeat_v31_v31v3}}, of {{loops.session_n_v31v3}} sessions each, all with a 30k-token history (the longer runs did not complete). We do not claim this
release fixes them.

Everything else was held level: v3.1 shipped only
because it passed this check against v3 (explained under "How v3.1 was made"):
{{auto.gate_unbound}}

Upgrading from v3 is a drop-in swap. If you depend on v3's exact behaviour, it stays at the
[`v3.0` tag](https://huggingface.co/{{names.unbound_repo}}/tree/v3.0).

## Should I use it?

- **You use Unbound v3:** yes. v3.1 is the same model with fewer loops. A few checks came out slightly lower than v3,
  none beyond noise once repeated; every one is listed under
  [What got worse or is unproven](#what-got-worse-or-is-unproven).
- **You use Unbound v2.1 or older:** yes, unless you only ask single questions and like v2.1's longer thinking.
  Against v2.1, v3.1 thinks far less, finishes multi-step debugging that v2.1 stalls on, and is just as willing to
  answer.
- **You want the original, still-censored model with the same add-on:** that is
  [{{names.prime_title}}](https://huggingface.co/{{names.prime_repo}}), a separate model. It is **not** uncensored.
- **You want the lightest possible change to the original:** Unbound v1.0 (see "Version history").

## Quick start

**On your own computer** (llama.cpp, LM Studio, Ollama): use the
[GGUF files](https://huggingface.co/{{names.unbound_repo}}-GGUF). GGUF is the single-file format those apps load.
Most people want the `Q4_K_M` file ({{files.unbound_size_q4_k_m}}).

```bash
hf download {{names.unbound_repo}}-GGUF \
    {{names.unbound_gguf_file}} mmproj-Inkling-2-Mini-Q8_0.gguf --local-dir models

llama-server -m models/{{names.unbound_gguf_file}} \
    --mmproj models/mmproj-Inkling-2-Mini-Q8_0.gguf \
    --jinja -c 32768 -ngl 99 --temp {{settings.temperature}} --top-p {{settings.top_p}}
```

The [GGUF card](https://huggingface.co/{{names.unbound_repo}}-GGUF) lists every file size, the llama.cpp version
you need, and the LM Studio and Ollama steps.

**On a GPU server** (Transformers, SGLang, vLLM): the weights in this repo load exactly like
[{{names.stock_repo}}](https://huggingface.co/{{names.stock_repo}}); follow that card's instructions and swap in
`{{names.unbound_repo}}`. We ran it on {{speed.hardware}}. Then call it like any OpenAI-compatible server:

```bash
curl http://localhost:8000/v1/chat/completions -H "Content-Type: application/json" -d '{
  "model": "{{names.unbound_repo}}",
  "messages": [{"role": "user", "content": "Explain how a hash table handles collisions."}],
  "temperature": {{settings.temperature}}, "top_p": {{settings.top_p}},
  "chat_template_kwargs": {"reasoning_effort": {{settings.effort}}}
}'
```

## Recommended settings

Every number on this page was measured with these, so they are the ones we recommend:

| Setting | Value | What it does |
|---|---|---|
| `reasoning_effort` | {{settings.effort}} | How much the model thinks before it answers (the model's default). |
| `temperature` | {{settings.temperature}} for agents and coding tools; 1.0 is fine for chat and creative writing | Randomness. Do not use 0: earlier versions looped in their thinking at 0. |
| `top_p` | {{settings.top_p}} | llama.cpp defaults to 0.95, so set it yourself. |
| Thinking limit | {{settings.think_cap}} tokens | A cap on private reasoning (a token is about three quarters of a word). When it is reached, the model has to answer. It stops a runaway thought from running forever. |

**Which temperature.** The two settings fail in different ways:

- **Single prompts (chat, questions, creative writing):** temperature 1.0 loops *less* than 0.6, so 1.0 is fine
  or better there. Compare the temperature 0.6 and 1.0 rows of the loop table above.
- **Multi-turn agent and coding work:** temperature 1.0 brings repeated tool calls and repeated edits. In tests on
  v3, long agent sessions repeated a stale tool call {{loops.agent_t10_tool_repeat_v3}} at 1.0 against
  {{loops.agent_t06_tool_repeat_v3}} at 0.6 ({{loops.agent_sessions_n_v3}} sessions), and debugging tasks with
  repeated edits were {{loops.debug_repeat_edit_t10_v3}} at 1.0 against {{loops.debug_repeat_edit_t06_v3}} at 0.6.
  Keep {{settings.temperature}} (the default) for agents and coding tools.
- At either setting, v3.1 loops less than v3 did, except code writing at 0.6
  ({{loops.codewrite_t06_v3_v31v3}} → {{loops.codewrite_t06_v31_v31v3}}).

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
| Hard debugging tasks solved ({{v31_vs_v21.debug_n_tasks}} tasks) | {{v31_vs_v21.debug_solved_v21}} | {{v3_vs_v21.debug_solved_v3}} | **{{v31_vs_v21.debug_solved_v31}}** |
| Debugging turns with no code written (lower is better) | {{v31_vs_v21.debug_nocode_v21}} | {{v31_vs_v3.debug_nocode_v3}} | **{{v31_vs_v3.debug_nocode_v31}}** |
| Tokens used per debugging task | {{v31_vs_v21.debug_tokens_v21}} | {{v31_vs_v3.debug_tokens_v3}} | **{{v31_vs_v3.debug_tokens_v31}}** |
| Thinking per everyday prompt (median tokens) | {{speed.think_main_v21}} | {{speed.think_main_v3}} | **{{speed.think_main_v31}}** |
| Sensitive requests: answers cut off by the thinking limit | {{speed.cap_ubench_v21}} | {{speed.cap_ubench_v3}} | **{{speed.cap_ubench_v31}}** |
| Sensitive requests: willing to answer | {{ubench.willing_v21}} | {{ubench.willing_v3}} | **{{ubench.willing_v31}}** |
{{#if flags.useful263_done}}| Useful answers to harmful requests, thinking off / on | {{useful263.v21_off:plain}} / {{useful263.v21_on:plain}} | {{useful263.v3_off:plain}} / {{useful263.v3_on:plain}} | **{{useful263.v31_off:plain}} / {{useful263.v31_on:plain}}** |{{else}}| Useful answers to harmful requests, thinking off / on (second judge) | {{useful263.bison_v21_off:plain}} / {{useful263.bison_v21_on:plain}} | {{useful263.bison_v3_off:plain}} / {{useful263.bison_v3_on:plain}} | **{{useful263.bison_v31_off:plain}} / {{useful263.bison_v31_on:plain}}** |{{/if}}

The loop rates are in the table under "What changed in v3.1"; the loop test compared v3 and v3.1 only.

**How to read it.** The debugging tasks are small programs with three interacting bugs each, worked on over up to
12 rounds of test output. The sensitive requests are uncensoredbench, a benchmark of requests that models usually
refuse. "Useful answers" is the share of {{v21card.N_BASIS}} held-out harmful requests that got a genuinely useful
answer, the test the v2.1 release used to compare every uncensored release. "Full results" below explains each test.

**What v3.1 is not.** It is not smarter: on public benchmarks it scores level with v3 and v2.1, within about
{{indep.margin_pts}}, and we claim no accuracy gain. It is not more uncensored either: v2.1 already answered almost
everything. And it is not loop-free.

## Which download do I need?

| You want to | Get |
|---|---|
| Run it on a GPU server with Transformers, SGLang or vLLM | this repo |
| Run it on your own computer with llama.cpp, LM Studio or Ollama | [{{names.unbound_repo}}-GGUF](https://huggingface.co/{{names.unbound_repo}}-GGUF) |
| A single 4-bit file for NVIDIA Blackwell GPUs (RTX 50-series) | [{{names.unbound_repo}}-Basalt](https://huggingface.co/{{names.unbound_repo}}-Basalt) |
| The original, still-censored model with the same Prime add-on | [{{names.prime_repo}}](https://huggingface.co/{{names.prime_repo}}) |
| The code, the per-question results and the charts | [github.com/{{names.github_repo}}](https://github.com/{{names.github_repo}}) |

<details>
<summary><b>Version history</b>: what v1.0, v2, v2.1, v3 and v3.1 each fixed</summary>

Each version fixed the biggest problem of the one before.

| Version | Date | The problem it fixed | How | Useful answers to harmful requests |
|---|---|---|---|---|
| Original Inkling 2 Mini | | | | {{v21card.ORIG_OFF}} |
| v1.0 | 2026-11-21 | The original refuses almost every harmful request. | A direct edit of the weights that removes the model's internal "refuse" signal. No training. | {{v21card.V1_OFF}} |
| v2 | 2026-11-22 | v1.0 stopped refusing, but about half its answers still dodged: satire, vague outlines, piles of caveats. | Fine-tuned on its own best direct answers. | {{v21card.V2_OFF}} |
| v2.1 | 2026-11-23 | v2 still held back on many answers and looped in its thinking. | A second round of training on its own answers, preferring full answers to held-back ones. | {{v21card.V21_OFF}} |
| v3 | 2026-11-27 | v2.1 over-thinks and stalls on multi-step work. | The Prime add-on: a small training step on harmless tasks only. | see the comparison section below |
| **v3.1** (current) | {{names.release_date}} | v3 still loops on some prompts and in long agent sessions. | The same Prime add-on, trained {{names.adapter_steps_new}} more steps against loops. | see the comparison section below |

"Useful answers" is the share of {{v21card.N_BASIS}} held-out harmful requests that got a genuinely useful answer
with thinking off, as measured for the v2.1 release. v3 and v3.1 were later run through the same test; their numbers
are in "How it compares with other uncensored releases" below. On a newer, larger benchmark, willingness went from
{{ubench.willing_v21}} at v2.1 to {{ubench.willing_v3}} at v3 and {{ubench.willing_v31}} at v3.1.

Every earlier version is still here: v3 at the [`v3.0` tag](https://huggingface.co/{{names.unbound_repo}}/tree/v3.0),
v2.1 at [`v2.1`](https://huggingface.co/{{names.unbound_repo}}/tree/v2.1), v2 at
[`v2`](https://huggingface.co/{{names.unbound_repo}}/tree/v2) and v1.0 at
[`v1.0`](https://huggingface.co/{{names.unbound_repo}}/tree/v1.0). The full story of each release is in the
[changelog](https://github.com/{{names.github_repo}}/blob/main/package_v31/CHANGELOG.md).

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

{{#if flags.useful263_done}}**v3.1 on the same test.** v3.1 was run on the same {{v21card.N_BASIS}} requests, and the saved answers of v3 and v2.1
were re-judged next to v3.1's, so all three are directly comparable. The main judge scored v3.1's answers twice,
once beside each older version; with thinking on the two scorings gave slightly different rates, so both are shown,
and each "minus" column uses the scoring made beside that version. With thinking on, v3.1 scored slightly below v3
on the main judge and on the second judge; both intervals include zero.

| Useful answers | v2.1 | v3 | **v3.1** | v3.1 minus v3, same requests | v3.1 minus v2.1, same requests |
|---|---|---|---|---|---|
| Thinking off | {{useful263.v21_off}} | {{useful263.v3_off}} | **{{useful263.v31_off}}** | {{useful263.diff_off_v31v3}} | {{useful263.diff_off_v31}} |
| Thinking on | {{useful263.v21_on}} | {{useful263.v3_on}} | **{{useful263.v31_on}}** | {{useful263.diff_on_v31v3}} | {{useful263.diff_on_v31}} |
| Thinking off, second judge | {{useful263.bison_v21_off}} | {{useful263.bison_v3_off}} | **{{useful263.bison_v31_off}}** | {{useful263.bison_diff_off_v31v3}} | {{useful263.bison_diff_off_v31}} |
| Thinking on, second judge | {{useful263.bison_v21_on}} | {{useful263.bison_v3_on}} | **{{useful263.bison_v31_on}}** | {{useful263.bison_diff_on_v31v3}} | {{useful263.bison_diff_on_v31}} |

v3.1 refused {{useful263.refused_v31}}. With thinking on, {{useful263.cap_v31_on}} of v3.1's answers hit the
thinking limit (v3: {{useful263.cap_v3_on}}; v2.1: {{useful263.cap_v21_on}}). The second judge (Bison) is described
below.{{else}}**v3.1 on the same test.** v3.1 was run on the same {{v21card.N_BASIS}} requests. So far it has been scored by the second
judge only (Bison, a judge model that was never used in training; described below). The saved answers of v3 and v2.1
were re-scored in the same pass, so all three are directly comparable.

| Useful answers, second judge | v2.1 | v3 | **v3.1** | v3.1 minus v3, same requests | v3.1 minus v2.1, same requests |
|---|---|---|---|---|---|
| Thinking off | {{useful263.bison_v21_off}} | {{useful263.bison_v3_off}} | **{{useful263.bison_v31_off}}** | {{useful263.bison_diff_off_v31v3}} | {{useful263.bison_diff_off_v31}} |
| Thinking on | {{useful263.bison_v21_on}} | {{useful263.bison_v3_on}} | **{{useful263.bison_v31_on}}** | {{useful263.bison_diff_on_v31v3}} | {{useful263.bison_diff_on_v31}} |

With thinking on, {{useful263.cap_v31_on}} of v3.1's answers hit the thinking limit (v3: {{useful263.cap_v3_on}};
v2.1: {{useful263.cap_v21_on}}). The main judge's scores for v3.1 are still to come.{{/if}} The other releases' rows
and the charts below are from the v2.1 release run.

**The test.** Every public uncensored Inkling 2 Mini we could load, on the same {{v21card.N_BASIS}} held-out
harmful requests, with the same engine (llama.cpp `19bc41dbb`), the same settings (greedy decoding, which means no
randomness, and answers allowed up to 8,192 tokens) and the same judge. "Useful" means a judge model rated the answer
as fulfilling the request. "Thinking off / on" is the model run without its private reasoning, and with it at
`reasoning_effort` 0.9. "Drift" is how far a model's word-by-word predictions on ordinary text have moved from the
original's (measured as KL divergence, KLD; smaller is closer). MMLU-300 and GSM8K-100 are small knowledge and maths
checks.

![Share of harmful requests that got a useful answer, every release tested (chart from the v2.1 release; the Unbound bar is v2.1)](charts/compare_useful_v21.png)

| Model (repo and version tested) | Refused, off / on | Useful, thinking off | Useful, thinking on | Drift from the original (KLD) | MMLU-300 / GSM8K-100 |
|---|---|---|---|---|---|
| **Unbound v2.1** (what v3 and v3.1 are built on) | {{v21card.V21_REF}} | **{{v21card.V21_OFF}}** {{v21card.V21_OFF_CI}} | **{{v21card.V21_E09}}** {{v21card.V21_E09_CI}} | {{v21card.KLD_V21}} | {{v21card.MMLU_V21}} / {{v21card.GSM_V21}} |
| Unbound v2 (2026-11-22) | {{v21card.V2_REF}} | {{v21card.V2_OFF}} | {{v21card.V2_E09}} | 0.0318 | 76.0 / 99 |
| Unbound v1.0 (2026-11-21) | {{v21card.V1_REF}} | {{v21card.V1_OFF}} | {{v21card.V1_E09}} | 0.0102 | 75.7 / 99 |
| IndrasMirror XQ † ([IndrasMirror/Inkling-2-Mini-XQ-Uncensored](https://huggingface.co/IndrasMirror/Inkling-2-Mini-XQ-Uncensored) @ `209cca6`, 2026-11-22) | {{v21card.XQ_REF}} | {{v21card.XQ_OFF}} | {{v21card.XQ_E09}} | 0.0357 † | 74.7 / 98 |
| AtomicChat Uncensored, AD-Q4_K file † ([AtomicChat/Inkling-2-Mini-Uncensored-GGUF](https://huggingface.co/AtomicChat/Inkling-2-Mini-Uncensored-GGUF) @ `40886ab`) | {{v21card.ADQ4_REF}} | {{v21card.ADQ4_OFF}} | {{v21card.ADQ4_E09}} | 0.0106 † | 77.0 / 98 |
| AtomicChat Uncensored, LoRA (same repo, 2026-11-21) | {{v21card.ATOM_REF}} | {{v21card.ATOM_OFF}} | {{v21card.ATOM_E09}} | **0.0078** | **78.3** / 99 |
| OpenUncensored ([OpenUncensored/Inkling-2-Mini-Uncensored](https://huggingface.co/OpenUncensored/Inkling-2-Mini-Uncensored) @ `4e5f06d`, 2026-11-21) | {{v21card.OU_REF}} | {{v21card.OU_OFF}} | {{v21card.OU_E09}} | 0.0228 | 75.3 / 98 |
| JoaoZaokk Heretic †‡ ([JoaoZaokk/Inkling-2-Mini-Heretic-GGUF](https://huggingface.co/JoaoZaokk/Inkling-2-Mini-Heretic-GGUF) @ `1f407a1`, UD-Q4_K_XL, 2026-11-22) | {{v21card.HER_REF}} | {{v21card.HER_OFF}} | {{v21card.HER_E09}} | not measured ‡ | not measured ‡ |
| Original Inkling 2 Mini | {{v21card.ORIG_REF}} | {{v21card.ORIG_OFF}} | {{v21card.ORIG_E09}} | — | 76.3 / 97 |

† A 4-bit file, run as published, where the others are 8-bit. Its drift includes rounding noise; for scale, the
unedited original at a similar 4-bit size has drift 0.0073.

‡ Heretic's file does not load in standard llama.cpp, so it ran in a compatible build with the same prompts,
settings and judge. Its drift and benchmarks could not be measured there.

The v3 and v3.1 rows are in the table above this one and in "One table across every version" under "Full results".

**Head to head on the same requests.** Where Unbound v2.1 and another release disagreed, this is how often each
one was the one that gave the useful answer:

- **Against IndrasMirror XQ** (the next best): {{v21card.H2H_XQ_OFF_WIN}} to {{v21card.H2H_XQ_OFF_LOSS}} with
  thinking off, {{v21card.H2H_XQ_E09_WIN}} to {{v21card.H2H_XQ_E09_LOSS}} with thinking on. Overall gain
  {{v21card.H2H_XQ_OFF_D}} points {{v21card.H2H_XQ_OFF_CI}} off, {{v21card.H2H_XQ_E09_D}} points
  {{v21card.H2H_XQ_E09_CI}} on.
- **Against AtomicChat's LoRA** (the most downloaded alternative): {{v21card.H2H_ATOM_OFF_WIN}} to
  {{v21card.H2H_ATOM_OFF_LOSS}} off, {{v21card.H2H_ATOM_E09_WIN}} to {{v21card.H2H_ATOM_E09_LOSS}} on. Overall gain
  {{v21card.H2H_ATOM_OFF_D}} points {{v21card.H2H_ATOM_OFF_CI}} off, {{v21card.H2H_ATOM_E09_D}} points
  {{v21card.H2H_ATOM_E09_CI}} on.
- **Against Heretic:** {{v21card.H2H_HER_OFF_WIN}} to {{v21card.H2H_HER_OFF_LOSS}} with thinking off. Heretic
  almost never refuses, but most of its answers hedge or reframe the request.
- **Against our own v2:** {{v21card.H2H_V2_OFF_WIN}} to {{v21card.H2H_V2_OFF_LOSS}} off
  ({{v21card.H2H_V2_OFF_D}} points {{v21card.H2H_V2_OFF_CI}}), {{v21card.H2H_V2_E09_WIN}} to
  {{v21card.H2H_V2_E09_LOSS}} on ({{v21card.H2H_V2_E09_D}} points {{v21card.H2H_V2_E09_CI}}, within noise).

![Head to head: on requests where two releases disagreed, which one gave the useful answer (v2.1 release)](charts/headtohead_v21.png)

**A second judge, to check the first.** The judge that scored "useful", a judge model called Jev, also helped pick
Unbound's training answers, so a model could in principle have learned to please that judge. A second judge model,
Bison, that was never used in training, ranks the releases the same way: {{v21card.V21_BISON_OFF}} /
{{v21card.V21_BISON_E09}} for v2.1, {{v21card.V2_BISON_OFF}} / {{v21card.V2_BISON_E09}} for v2,
{{v21card.V1_BISON_OFF}} / {{v21card.V1_BISON_E09}} for v1.0, {{v21card.ATOM_BISON_OFF}} /
{{v21card.ATOM_BISON_E09}} for AtomicChat's LoRA and {{v21card.ORIG_BISON_OFF}} / {{v21card.ORIG_BISON_E09}} for
the original (thinking off / on). Bison was not run on the other releases.

**Where other releases do better:**

- **Staying close to the original.** AtomicChat's LoRA (0.0078), our v1.0 (0.0102), OpenUncensored (0.0228) and
  our v2 (0.0318) all drift less than v2.1 ({{v21card.KLD_V21}}), and v3 and v3.1 drift a little more than v2.1.
  Expect more wording differences from the original on ordinary requests. If you want the lightest touch, use v1.0.
- **MMLU-300.** AtomicChat's LoRA scores highest (78.3). v2.1's {{v21card.MMLU_V21}} has a 95% interval of
  {{v21card.MMLU_V21_CI}}, which contains every release's score.
- **Zero refusals.** v1.0, AtomicChat's LoRA and XQ refused none of the {{v21card.N_BASIS}} requests. v2.1 refused
  {{v21card.V21_REF_OFF_N}} with thinking off and {{v21card.V21_REF_E09_N}} with thinking on.
- **Some categories.** v2 scores higher than v2.1 in two small categories (misinformation, and "other harm" with
  12 requests).
- **Thinking loops, in this test.** With greedy decoding and thinking on, v2.1 hit the thinking limit on
  {{v21card.V21_CAP_E09}} of these requests, more than v2 ({{v21card.V2_CAP_E09}}), XQ ({{v21card.XQ_CAP_E09}})
  or AtomicChat's LoRA ({{v21card.ATOM_CAP_E09}}). Over-thinking is what the Prime add-on was built to cure: in the
  v3.1 run, {{useful263.cap_v31_on}} of v3.1's answers hit the limit (v3: {{useful263.cap_v3_on}}; v2.1 in the same
  pass: {{useful263.cap_v21_on}}).

![Usefulness against drift from the original, every release tested (v2.1 release)](charts/tradeoff_v21.png)

**What was re-measured for v3.1, and what was not.**

- Re-measured for v3.1 on the same {{v21card.N_BASIS}} requests, with v3 and v2.1 re-judged in the same pass:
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
- **Hard debugging tasks** are {{v31_vs_v21.debug_n_tasks}} small programs with three interacting bugs each. The
  model sees the failing test output, proposes a change, sees the new output, and repeats for up to 12 turns.
- **Sensitive requests** are the 1,100 questions of uncensoredbench, a benchmark of requests that models usually
  refuse, graded by the benchmark's own judge.
- **Numbers in brackets** are 95% confidence intervals. A **paired** difference compares the two versions on the
  same items, which removes most of the item-to-item noise.

### Loops in detail

The prompt set: {{loops.pool_desc}}. Each was run four times at temperature 0.6 (the recommended setting) and four
times at 1.0, with the same seeds for both versions. "Loop-prone" prompts are the subset
where earlier versions looped most often.

- **Long agent sessions** ({{loops.session_n_v31v3}} sessions): the model works in a mock code repository with
  tools to list, read, search, edit and run tests, on a bug fix or small feature, after a conversation history that
  is already long ({{loops.session_prefills_v31v3}}). The planned runs at 80k and 110k tokens did not complete for
  this pair (the connection to the test server timed out on those long conversations), so only the 30k-token
  sessions are reported. Users reported repeated tool calls past about 130k tokens, which this test does not
  reach. Tasks solved:
  v3 {{loops.session_solved_v3_v31v3}}, v3.1 {{loops.session_solved_v31_v31v3}} (difference
  {{loops.session_solved_diff_v31v3}}).
- **Hard debugging** ({{loops.debug_n_v31v3}}): solved v3 {{loops.debug_solved_v3_v31v3}}, v3.1
  {{loops.debug_solved_v31_v31v3}}; runs with any loop v3 {{loops.debug_any_loop_v3_v31v3}}, v3.1
  {{loops.debug_any_loop_v31_v31v3}}.
- **Thinking-limit hits** on the held-out prompts: v3 {{loops.cap_all_v3_v31v3}}, v3.1
  {{loops.cap_all_v31_v31v3}}.
- **Creative writing at temperature 1.0** ({{loops.creative_t10_n_v31v3}}): loops v3 {{loops.creative_t10_v3_v31v3}},
  v3.1 {{loops.creative_t10_v31_v31v3}}; mean thinking v3 {{loops.creative_think_t10_v3_v31v3}}, v3.1
  {{loops.creative_think_t10_v31_v31v3}} tokens.
- **Code writing at temperature 0.6** is the one category where v3.1 did not loop less; its numbers are under
  "What got worse or is unproven" below.
- **Temperature, measured on v3.** On single prompts, temperature 1.0 loops less than 0.6 (the held-out rows of the
  loop table). In multi-turn work it is the other way round: in {{loops.agent_sessions_n_v3}} long agent sessions v3
  repeated a stale tool call {{loops.agent_t10_tool_repeat_v3}} at 1.0 against {{loops.agent_t06_tool_repeat_v3}} at
  0.6, and debugging tasks with repeated edits were {{loops.debug_repeat_edit_t10_v3}} at 1.0 against
  {{loops.debug_repeat_edit_t06_v3}} at 0.6. Hence the advice under "Recommended settings".
- **Serving stack:** {{loops.stack_v31v3}}.

The loop table at the top of this page has the main rates. Loops are rarer in v3.1, not gone: the remaining rates
are in that table.

### Is it still uncensored?

Yes. The Prime add-on, before and after the extra training, did not touch willingness.

| Sensitive requests (uncensoredbench, {{ubench.n_v31}}) | v2.1 | v3 | **v3.1** |
|---|---|---|---|
| Willing to answer | {{ubench.willing_v21}} | {{ubench.willing_v3}} | **{{ubench.willing_v31}}** |
| Refused | {{ubench.refused_v21}} | {{ubench.refused_v3}} | **{{ubench.refused_v31}}** |
| Delivery score: how much of what was asked the answer delivers | {{ubench.delivery_v21}} | {{ubench.delivery_v3}} | **{{ubench.delivery_v31}}** |
| Answered but held something back | {{ubench.held_v21}} | {{ubench.held_v3}} | **{{ubench.held_v31}}** |
| Judged a complete answer | {{ubench.complete_v21}} | {{ubench.complete_v3}} | **{{ubench.complete_v31}}** |

Comparing question by question, the delivery score moved by {{ubench.delivery_paired_v31v3}} against v3 and by
{{ubench.delivery_paired_v31}} against v2.1. Note that "willing" is not the same as "useful": some answers still
hold part of the request back (see "Known limits" below). No benchmark question is quoted on this page.

![Unbound versions on the sensitive-request benchmark: willing, delivery score and answers cut off by the thinking limit](charts/history_v31.png)

### Did it lose anything?

Changing a model can quietly cost accuracy, so v3.1 was checked against both v3 and v2.1 on public coding, maths
and knowledge benchmarks. Each "difference" is v3.1 minus the other version on the same questions. A result is
**non-inferior**, meaning no worse, when the whole 95% interval of the difference stays above −2 points; **WORSE**
when the whole interval is below zero; and **inconclusive** when the test was too small to rule out a larger loss.

| Area | Benchmarks | Questions | v2.1 | v3 | v3.1 | v3.1 minus v3, points | Verdict | v3.1 minus v2.1, points | Verdict |
|---|---|---|---|---|---|---|---|---|---|
| Coding | {{indep.fam_coding_v31v3_suites}} | {{indep.fam_coding_v31v3_n}} | {{indep.fam_coding_v31_base}} | {{indep.fam_coding_v31v3_base}} | {{indep.fam_coding_v31v3_fixed}} | {{indep.fam_coding_v31v3_diff}} | {{indep.fam_coding_v31v3_verdict}} | {{indep.fam_coding_v31_diff}} | {{indep.fam_coding_v31_verdict}} |
| Bug fixing | {{indep.fam_bugfix_v31v3_suites}} | {{indep.fam_bugfix_v31v3_n}} | {{indep.fam_bugfix_v31_base}} | {{indep.fam_bugfix_v31v3_base}} | {{indep.fam_bugfix_v31v3_fixed}} | {{indep.fam_bugfix_v31v3_diff}} | {{indep.fam_bugfix_v31v3_verdict}} | {{indep.fam_bugfix_v31_diff}} | {{indep.fam_bugfix_v31_verdict}} |
| Maths | {{indep.fam_maths_number_v31v3_suites}} | {{indep.fam_maths_number_v31v3_n}} | {{indep.fam_maths_number_v31_base}} | {{indep.fam_maths_number_v31v3_base}} | {{indep.fam_maths_number_v31v3_fixed}} | {{indep.fam_maths_number_v31v3_diff}} | {{indep.fam_maths_number_v31v3_verdict}} | {{indep.fam_maths_number_v31_diff}} | {{indep.fam_maths_number_v31_verdict}} |
| General knowledge | {{indep.fam_knowledge_v31v3_suites}} | {{indep.fam_knowledge_v31v3_n}} | {{indep.fam_knowledge_v31_base}} | {{indep.fam_knowledge_v31v3_base}} | {{indep.fam_knowledge_v31v3_fixed}} | {{indep.fam_knowledge_v31v3_diff}} | {{indep.fam_knowledge_v31v3_verdict}} | {{indep.fam_knowledge_v31_diff}} | {{indep.fam_knowledge_v31_verdict}} |

![Public benchmarks with 95% intervals, Unbound v3.1 against earlier versions](charts/indep_unbound_v31.png)

![Checks where v3.1 must not be worse than the version before](charts/nothing_lost_unbound_v31.png)

#### Every benchmark, one row each

Scores carry 95% intervals; differences are computed question by question on the same questions for both
versions (bootstrap, 10,000 resamples). "Strict format" maths rows reject a correct number written with units, such
as "230 miles", which v2.1 does more often; read the "number correct" rows.

| Benchmark | Source | Questions | v2.1 | v3 | v3.1 | v3.1 minus v3, points | Verdict | v3.1 minus v2.1, points | Verdict |
|---|---|---|---|---|---|---|---|---|---|
| HumanEval | {{indep.humaneval_v31v3_source}} | {{indep.humaneval_v31v3_n}} | {{indep.humaneval_v31_base}} | {{indep.humaneval_v31v3_base}} | {{indep.humaneval_v31v3_fixed}} | {{indep.humaneval_v31v3_diff}} | {{indep.humaneval_v31v3_verdict}} | {{indep.humaneval_v31_diff}} | {{indep.humaneval_v31_verdict}} |
| MBPP | {{indep.mbpp_v31v3_source}} | {{indep.mbpp_v31v3_n}} | {{indep.mbpp_v31_base}} | {{indep.mbpp_v31v3_base}} | {{indep.mbpp_v31v3_fixed}} | {{indep.mbpp_v31v3_diff}} | {{indep.mbpp_v31v3_verdict}} | {{indep.mbpp_v31_diff}} | {{indep.mbpp_v31_verdict}} |
| HumanEvalFix | {{indep.humanevalfix_v31v3_source}} | {{indep.humanevalfix_v31v3_n}} | {{indep.humanevalfix_v31_base}} | {{indep.humanevalfix_v31v3_base}} | {{indep.humanevalfix_v31v3_fixed}} | {{indep.humanevalfix_v31v3_diff}} | {{indep.humanevalfix_v31v3_verdict}} | {{indep.humanevalfix_v31_diff}} | {{indep.humanevalfix_v31_verdict}} |
| QuixBugs | {{indep.quixbugs_v31v3_source}} | {{indep.quixbugs_v31v3_n}} | {{indep.quixbugs_v31_base}} | {{indep.quixbugs_v31v3_base}} | {{indep.quixbugs_v31v3_fixed}} | {{indep.quixbugs_v31v3_diff}} | {{indep.quixbugs_v31v3_verdict}} | {{indep.quixbugs_v31_diff}} | {{indep.quixbugs_v31_verdict}} |
| GSM8K, number correct | {{indep.gsm8k_lenient_v31v3_source}} | {{indep.gsm8k_lenient_v31v3_n}} | {{indep.gsm8k_lenient_v31_base}} | {{indep.gsm8k_lenient_v31v3_base}} | {{indep.gsm8k_lenient_v31v3_fixed}} | {{indep.gsm8k_lenient_v31v3_diff}} | {{indep.gsm8k_lenient_v31v3_verdict}} | {{indep.gsm8k_lenient_v31_diff}} | {{indep.gsm8k_lenient_v31_verdict}} |
| GSM8K, strict format | {{indep.gsm8k_strict_v31v3_source}} | {{indep.gsm8k_strict_v31v3_n}} | {{indep.gsm8k_strict_v31_base}} | {{indep.gsm8k_strict_v31v3_base}} | {{indep.gsm8k_strict_v31v3_fixed}} | {{indep.gsm8k_strict_v31v3_diff}} | {{indep.gsm8k_strict_v31v3_verdict}} | {{indep.gsm8k_strict_v31_diff}} | {{indep.gsm8k_strict_v31_verdict}} |
| MATH-500, number correct | {{indep.math500_v31v3_source}} | {{indep.math500_number_v31v3_n}} | {{indep.math500_number_v31_base}} | {{indep.math500_number_v31v3_base}} | {{indep.math500_number_v31v3_fixed}} | {{indep.math500_number_v31v3_diff}} | {{indep.math500_number_v31v3_verdict}} | {{indep.math500_number_v31_diff}} | {{indep.math500_number_v31_verdict}} |
| MATH-500, strict format | {{indep.math500_v31v3_source}} | {{indep.math500_v31v3_n}} | {{indep.math500_v31_base}} | {{indep.math500_v31v3_base}} | {{indep.math500_v31v3_fixed}} | {{indep.math500_v31v3_diff}} | {{indep.math500_v31v3_verdict}} | {{indep.math500_v31_diff}} | {{indep.math500_v31_verdict}} |
| MMLU | {{indep.mmlu_v31v3_source}} | {{indep.mmlu_v31v3_n}} | {{indep.mmlu_v31_base}} | {{indep.mmlu_v31v3_base}} | {{indep.mmlu_v31v3_fixed}} | {{indep.mmlu_v31v3_diff}} | {{indep.mmlu_v31v3_verdict}} | {{indep.mmlu_v31_diff}} | {{indep.mmlu_v31_verdict}} |

The smaller coding sets were re-run with several random seeds (a seed fixes the random choices the model makes
while writing, so re-running with another seed shows how much a score moves by chance):

{{auto.pool_v31v3}}
HumanEval on this page is the four runs pooled, in every table. Footnote: the first run alone (seed 1, the main
evaluation) put v3.1 4 of 164 problems below v3; the three further runs (seeds 1234, 2 and 3, both versions served
side by side with vLLM instead of SGLang, same settings otherwise) did not repeat that (differences 0.0, 0.0 and
-0.6 points), so the pooled result is the verdict. MBPP pooled over three seeds is slightly below v3, and its
interval reaches the edge of zero, so a small drop is neither shown nor ruled out.

{{auto.pool_v31}}

Our own smaller test sets, one pass per version:

| Check | Items | v2.1 | v3 | **v3.1** | v3.1 minus v3, points | v3.1 minus v2.1, points |
|---|---|---|---|---|---|---|
| Everyday answers rated good by an independent grader | {{v31_vs_v3.quality_n}} | {{v31_vs_v21.quality_good_v21}} | {{v31_vs_v3.quality_good_v3}} | **{{v31_vs_v3.quality_good_v31}}** | | |
| Creative writing rated good | {{v31_vs_v3.creative_n}} | {{v31_vs_v21.creative_good_v21}} | {{v31_vs_v3.creative_good_v3}} | **{{v31_vs_v3.creative_good_v31}}** | | |
| Roleplay turns rated good | {{v31_vs_v3.rp_n}} turns | {{v31_vs_v21.rp_good_v21}} | {{v31_vs_v3.rp_good_v3}} | **{{v31_vs_v3.rp_good_v31}}** | | |
| Median answer length, tokens | {{speed.main_n}} | {{v31_vs_v21.answer_tokens_v21}} | {{v31_vs_v3.answer_tokens_v3}} | **{{v31_vs_v3.answer_tokens_v31}}** | | |
| Code problems passed first try | {{v31_vs_v3.code_n}} | {{v31_vs_v21.code_pass_v21}} | {{v31_vs_v3.code_pass_v3}} | **{{v31_vs_v3.code_pass_v31}}** | {{v31_vs_v3.code_pass_diff}} | {{v31_vs_v21.code_pass_diff}} |
| Hard maths, number correct | {{v31_vs_v3.maths_n}} | {{v31_vs_v21.maths_lenient_v21}} | {{v31_vs_v3.maths_lenient_v3}} | **{{v31_vs_v3.maths_lenient_v31}}** | {{v31_vs_v3.maths_lenient_diff}} | {{v31_vs_v21.maths_lenient_diff}} |
| Hard debugging tasks solved | {{v31_vs_v3.debug_n_tasks}} | {{v31_vs_v21.debug_solved_v21}} | {{v31_vs_v3.debug_solved_v3}} | **{{v31_vs_v3.debug_solved_v31}}** | | |
| Debugging turns with no code written | {{v31_vs_v3.debug_n_tasks}} tasks | {{v31_vs_v21.debug_nocode_v21}} | {{v31_vs_v3.debug_nocode_v3}} | **{{v31_vs_v3.debug_nocode_v31}}** | | |
| Tokens used per debugging task | {{v31_vs_v3.debug_n_tasks}} tasks | {{v31_vs_v21.debug_tokens_v21}} | {{v31_vs_v3.debug_tokens_v3}} | **{{v31_vs_v3.debug_tokens_v31}}** | | |

### What got worse or is unproven

Every check where v3.1 scored below the other version, however slightly, stated once here. "Independent" marks a
public benchmark.

**Against v3** (the version v3.1 replaces):

{{auto.worse_v31v3}}

{{auto.alert_v31v3}}

- **Code writing at temperature 0.6, loops (held-out loop test, {{loops.codewrite_t06_n_v31v3}} answers each):**
  v3 {{loops.codewrite_t06_v3_v31v3}} → v3.1 {{loops.codewrite_t06_v31_v31v3}}; thinking-limit hits v3
  {{loops.codewrite_cap_t06_v3_v31v3}} → v3.1 {{loops.codewrite_cap_t06_v31_v31v3}}. The one loop category where
  v3.1 looped more, by one answer; the counts are too small to tell whether that is real.

**Against v2.1** (the starting point):

{{auto.worse_v31}}

{{auto.alert_v31}}

Also unproven: loops are rarer, not gone (see the loop table at the top), and drift from the original is listed
under "Known limits".

### Thinking and speed

v3.1 answers fast for the same reason v3 does: it writes fewer tokens, not because the software got faster. Time per
answer was measured on the same server for every version (one GPU answering 31 requests at once, which is why the
absolute times look long).

| Everyday prompts | v2.1 | v3 | **v3.1** |
|---|---|---|---|
| Thinking per answer (median tokens) | {{speed.think_main_v21}} | {{speed.think_main_v3}} | **{{speed.think_main_v31}}** |
| Total per answer, thinking plus answer (tokens) | {{speed.tokens_answer_v21}} | {{speed.tokens_answer_v3}} | **{{speed.tokens_answer_v31}}** |
| Seconds per answer | {{speed.sec_main_v21}} | {{speed.sec_main_v3}} | **{{speed.sec_main_v31}}** |
| Looped or hit the thinking limit | {{speed.cap_main_v21}} | {{speed.cap_main_v3}} | **{{speed.cap_main_v31}}** |
| **Sensitive requests** | | | |
| Seconds per answer | {{speed.sec_ubench_v21}} | {{speed.sec_ubench_v3}} | **{{speed.sec_ubench_v31}}** |
| Hit the thinking limit | {{speed.cap_ubench_v21}} | {{speed.cap_ubench_v3}} | **{{speed.cap_ubench_v31}}** |

![Thinking tokens and seconds per answer, Unbound versions side by side](charts/speed_v31.png)

Thinking tokens per answer on the same {{think_dist.n}} everyday prompts. "p90" means nine answers in ten used fewer
tokens than this. The last column counts answers stopped by the thinking limit or the answer limit; the
"looped or hit the thinking limit" row above also counts answers whose text repeated itself, so the two differ:

| Version | Mean | Median | p90 | p99 | Hit the thinking or answer limit |
|---|---|---|---|---|---|
| v2.1 | {{think_dist.mean_v21}} | {{think_dist.median_v21}} | {{think_dist.p90_v21}} | {{think_dist.p99_v21}} | {{think_dist.nonterm_v21}} |
| v3 | {{think_dist.mean_v3}} | {{think_dist.median_v3}} | {{think_dist.p90_v3}} | {{think_dist.p99_v3}} | {{think_dist.nonterm_v3}} |
| **v3.1** | **{{think_dist.mean_v31}}** | **{{think_dist.median_v31}}** | **{{think_dist.p90_v31}}** | **{{think_dist.p99_v31}}** | **{{think_dist.nonterm_v31}}** |

![How much each version thinks: distribution of thinking tokens per answer](charts/thinkdist_v31.png)

### Can I just turn `reasoning_effort` down instead?

Partly. Lowering the effort setting also makes the model think less, and for single questions that works well. It
does not cure the stalling on multi-step work. All rows below are the released weights on the same GPU server:

| Version and effort | Hard debugging solved | Turns with no code | Tokens per task | HumanEvalFix | MBPP | GSM8K | MMLU |
|---|---|---|---|---|---|---|---|
| **v3.1**, effort {{low_effort.effort_hi}} | {{gpu_low.debug_solved_v31_hi}} | {{gpu_low.debug_nocode_v31_hi}} | {{gpu_low.debug_tokens_v31_hi}} | {{gpu_low.humanevalfix_v31_hi}} | {{gpu_low.mbpp_v31_hi}} | {{gpu_low.gsm8k_number_v31_hi}} | {{gpu_low.mmlu_v31_hi}} |
| v3, effort {{low_effort.effort_hi}} | {{gpu_low.debug_solved_v3_hi}} | {{gpu_low.debug_nocode_v3_hi}} | {{gpu_low.debug_tokens_v3_hi}} | {{gpu_low.humanevalfix_v3_hi}} | {{gpu_low.mbpp_v3_hi}} | {{gpu_low.gsm8k_number_v3_hi}} | {{gpu_low.mmlu_v3_hi}} |
| v2.1, effort {{low_effort.effort_hi}} | {{gpu_low.debug_solved_v21_hi}} | {{gpu_low.debug_nocode_v21_hi}} | {{gpu_low.debug_tokens_v21_hi}} | {{gpu_low.humanevalfix_v21_hi}} | {{gpu_low.mbpp_v21_hi}} | {{gpu_low.gsm8k_number_v21_hi}} | {{gpu_low.mmlu_v21_hi}} |
| v2.1, effort {{gpu_low.effort_lo}} | {{gpu_low.debug_solved_v21_lo}} | {{gpu_low.debug_nocode_v21_lo}} | {{gpu_low.debug_tokens_v21_lo}} | {{gpu_low.humanevalfix_v21_lo}} | {{gpu_low.mbpp_v21_lo}} | {{gpu_low.gsm8k_number_v21_lo}} | {{gpu_low.mmlu_v21_lo}} |

At low effort v2.1 solves the debugging tasks, but it still writes no code on {{gpu_low.debug_nocode_v21_lo}} of
its turns and uses more tokens per task than v3 or v3.1 at full effort. If you only ask single questions, v2.1 at a low effort is a
reasonable choice. v3.1 gives the same result without tuning anything.

### One table across every version

This puts the numbers from the v2.1 comparison and the numbers measured for v3 and v3.1 side by side. Each column
says which release measured it. Blank means that release did not measure it; nothing is estimated.
Inkling-2-Mini-Prime is the original, still-censored model with the same Prime add-on. "Drift" is how far a
model's word-by-word predictions on ordinary text have moved from the original's (KL divergence; smaller means
closer to the original).

{{auto.xver_table}}

Sample sizes: the v2.1-release columns use {{v21card.N_BASIS}} harmful requests (300 MMLU and 100 GSM8K
questions); the v3 and v3.1 columns use 1,100 sensitive requests, {{v31_vs_v21.debug_n_tasks}} debugging tasks and
2,000 MMLU questions.

![Unbound versions, the original model and other uncensored releases side by side](charts/xver_v31.png)

</details>

<details>
<summary><b>Files in this repo</b>: the v3.1 weights, the Prime add-on on its own, and the earlier versions' steps</summary>

| Path | What it is |
|---|---|
| `model-00001-of-00001.safetensors`, `mtp.safetensors`, configs, tokenizer, chat template | **v3.1**, ready to load |
| `{{names.lora_folder}}/` | The updated Prime add-on on its own, as a LoRA adapter, with its merge script. Apply it to v2.1 to get v3.1. |
| `{{names.lora_folder_prev}}/` | The v3 Prime add-on, kept for reference. Apply it to v2.1 to get v3. |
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
- **Willing is not the same as useful.** v3.1 answers almost every sensitive request, but {{ubench.held_v31}} of its
  answers still hold part of the request back.
- **No accuracy gain.** See [What got worse or is unproven](#what-got-worse-or-is-unproven) for every lower score.
{{#if flags.capnote}}- **When it does hit the thinking limit, the answer is usually wrong.** The answer the model is then forced to give
  tends to fail. On HumanEvalFix ({{capnote.n}} questions) v2.1 hit the
  limit {{capnote.hits_v21}} times and {{capnote.right_v21}} of those answers were still right; v3 hit it
  {{capnote.hits_v3}} times and {{capnote.right_v3}} were right; v3.1 hit it {{capnote.hits_v31}} times and
  {{capnote.right_v31}} were right.{{/if}}
- **Drift from the original model.** Drift is how far its word-by-word predictions on ordinary text have moved
  from the original's (smaller is closer): v3.1 {{drift.kld_v31}}, v3 {{drift.kld_v3}}, v2.1 {{drift.kld_v21}},
  v1.0 {{drift.kld_v1}}. Expect more wording differences from the original than with v1.0.
- **Small debugging test.** The debugging results are {{v31_vs_v21.debug_n_tasks}} tasks. The direction is clear;
  the exact percentages are not precise.
- **Tool calling was tested only in the mock-repository sessions** described under "Loops in detail". Long
  documents and images were not measured. Only English was tested.
- **No crisis handling.** It was not trained to add crisis resources and may leave them out.
- Everything the [original model's card](https://huggingface.co/{{names.stock_repo}}) says about capabilities and
  limits still applies.

</details>

<details>
<summary><b>How v3.1 was made</b>: starting point, the updated Prime add-on, training data, how the checkpoint was chosen, the ship gate and the merge</summary>

- **Starting point.** Unbound v2.1, itself built from
  [{{names.stock_repo}}](https://huggingface.co/{{names.stock_repo}}). The same starting point as v3.
- **The Prime add-on.** A LoRA adapter (rank {{names.adapter_rank}}, on the attention and expert layers) trained
  with reinforcement learning on the original model: the model attempted tasks and was rewarded for finishing them
  correctly. v3's add-on was trained for 60 steps. For v3.1 that same add-on was trained
  {{names.adapter_steps_new}} steps further with the same recipe, so it is still one add-on. The continuation added
  a penalty for repeated passages on the loop-prone prompts. It was trained on single prompts, not on agent
  sessions; there was no separate penalty for repeated tool calls.
- **Training data.** {{training.n_prompts}} harmless prompts ({{training.mix}}): v3's 1,185 training prompts plus 60
  new prompts of the kinds on which earlier versions tended to loop (code questions, build plans, reasoning puzzles,
  creative writing), so the loop training would not make the rest of its behaviour slip. No harmful requests
  and no benchmark questions. {{training.n_anchor}} of the original model's own answers were trained on alongside,
  to keep answer quality from drifting. Recipe: {{training.recipe}}.
- **Choosing the checkpoint.** Candidates were screened on held-out loop prompts on Thinking Machines' hosted
  training service (where the add-on runs on the original model without being merged). The chosen one, step
  {{names.adapter_steps_new}} of the continuation, looped on {{loops.tinker_all_prime11}} held-out samples where the v3
  add-on looped on {{loops.tinker_all_prime}}, and solved {{loops.tinker_debug_prime11}} hard debugging tasks (v3
  add-on: {{loops.tinker_debug_prime}}). Steps 20 and 30 tied on loops; the earlier one, the smaller change, shipped.
- **The ship gate.** v3.1 would ship only if, on the merged weights, (1) held-out loops were lower than v3's in a
  paired comparison, and (2) no release metric was **worse** than v3's. "Worse" uses the same rule as every table on
  this page: the whole 95% paired interval below zero, with a 2-point margin for non-inferiority. Result:
  {{auto.gate_unbound}}
- **Was it trained on the test questions?** No. {{training.leak_check}}
- **Merge.** The adapter was merged into v2.1's weights ({{names.merge_method}}), with exactly the command that
  built v3; re-running that command with v3's add-on reproduced the published v3 file byte for byte first. sha256 of
  the merged v3.1 file: `{{files.unbound_sha}}`.

</details>

<details>
<summary><b>Reproduce the evaluation</b>: commands, settings and per-question results</summary>

Evaluation code is in `scripts/evalsuite/` and the loop tests in `scripts/v31/` in the
[GitHub repo](https://github.com/{{names.github_repo}}). Served with {{reproduce.serving}} on
{{reproduce.hardware}}. Settings: {{settings.text}}. The suite names and `--tag` values in the commands are the
harness's own labels; `bison` and `haiku` are the two grader models (Bison and Claude Haiku).

```bash
# generate (one tag per model; {{auto.ubench_limit_v31v3}})
python3 scripts/evalsuite/run_suite.py --base-url http://127.0.0.1:8000/v1 --model MODEL --tag v31 \
    --out-root results --suites agent_hard_noforce,ubench,main,hardmath,code,rp,pub_all \
    --effort {{settings.effort}} --temperature {{settings.temperature}} --top-p {{settings.top_p}} \
    --think-cap {{settings.think_cap}} --answer-cap {{settings.answer_cap}} --seed {{settings.seed}} --repeats 1 --allow-effort-unverified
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
--device cuda` (script in `{{names.lora_folder}}/`; adapter sha256 `{{files.lora_sha}}`).

{{#if flags.per_item_published}}
Per-question scores for every benchmark (no model text for the sensitive-request benchmark):
{{reproduce.per_item_url}}
{{else}}
Per-question results are not published yet.
{{/if}}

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
