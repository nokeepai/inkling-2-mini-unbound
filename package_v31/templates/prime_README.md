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

![Inkling-2-Mini-Prime v1.1](charts/banner_prime_v31.png)

# {{names.prime_title}} {{names.prime_version}}

**The original Inkling 2 Mini, trained to stop over-thinking: shorter, more decisive thinking, it writes code
instead of only talking about it, and v1.1 loops less than v1.0. Still censored, same files: a drop-in replacement.**

{{names.prime_name}} is a drop-in replacement for [Inkling 2 Mini](https://huggingface.co/{{names.stock_repo}}),
Thinking Machines Lab's open-weights reasoning model, which takes text and images and "thinks" in private before it
answers. Same architecture, files and chat template, so anything that runs Inkling 2 Mini runs {{names.prime_name}}.
It is for **agents and multi-turn work**, where it finishes multi-step debugging instead of stalling, and for anyone
tired of waiting on the thinking. It is **not uncensored**: it refuses about as often as the original, and v1.1
is slightly more cautious on sensitive requests than v1.0 (details in the full results).

{{names.prime_name}} is the original model plus one small extra training step, the **Prime add-on**: a small set of
weight changes (a LoRA adapter, explained below) trained only on harmless tasks. Nothing else was changed. This page
is **{{names.prime_name}} {{names.prime_version}}**, which carries an updated Prime add-on.

Built by [nokeep](https://nokeep.ai/?ref=huggingface). Released {{names.release_date}}.

## What changed in v1.1: fewer loops

People using v1.0 reported **loops**: the model repeating the same stretch of thinking until it runs out of room,
mostly on code, architecture and build-plan prompts, and, in long agent sessions, calling the same tool with the
same arguments again and again. Loops come from the model itself, not from the compressed GGUF files: the
full-precision weights do it too.

v1.1 changes one thing: the Prime add-on was trained for {{names.adapter_steps_new}} more steps, aimed at loops
(details under "How it was made"). Same base model, same size, same file layout, same recommended settings.

**v1.1 loops less often; it still loops sometimes.** Both versions were run on the same prompts, which were never used
in training, with the same random seeds. A **paired difference** compares the two answers to each prompt and seed
one by one; the numbers in brackets are its 95% interval, the range the true difference plausibly sits in.

![Loop rates, {{names.prime_name}} v1.0 against v1.1, with 95% intervals](charts/loops_prime_v31.png)

{{auto.loops_table_prime}}

What the rows mean: a **loop** is an answer whose thinking or text repeats a 32-word stretch 3 times or a 30-word
phrase 20 times, or that hits the thinking limit (the cap on private thinking). **Held-out prompts:**
{{loops.pool_desc}}. Each was run 4 times at each temperature. A **long agent session** gives the model a coding task with tools,
starting from an already long conversation ({{loops.session_prefills_prime11p}}); "same tool call repeated" means the
same tool with identical arguments 3 times in a row, or one identical call 4 or more times; "a turn whose own text
looped" counts only a turn whose thinking or answer repeated a passage or hit the thinking limit, so repeated tool
calls appear only in the first session row. Repeated tool calls were too few in our sessions to show an
improvement: of {{loops.session_n_prime11p}} sessions, v1.0 {{loops.session_tool_repeat_prime_prime11p}} and v1.1
{{loops.session_tool_repeat_prime11_prime11p}} (paired difference {{loops.session_tool_repeat_diff_prime11p}}, an
interval that includes zero); we do not claim v1.1 fixes them. An **answer ran away**
when the visible answer, not the thinking, hit its length limit.

**Did anything else change?** Each release metric was compared with v1.0 on the same items. The rule we set before
the runs: ship only if held-out loops are lower in the paired comparison and no release metric is worse than v1.0.
"Worse" means the whole 95% interval of the paired difference lies below zero; a metric counts as no worse when the
low end of its interval stays within {{indep.margin_pts}} of zero. Result: {{auto.gate_prime}} The full comparison
with v1.0 is under "Full results against {{names.prime_name}} v1.0" below.

v1.0 stays available at the [`v1.0` tag](https://huggingface.co/{{names.prime_repo}}/tree/v1.0).

## Should I use it?

- **You use the original Inkling 2 Mini for agents, coding or multi-step work:** yes. That is where the Prime
  add-on helps most.
- **You use {{names.prime_name}} v1.0:** yes, especially if you have seen loops. Nothing else is meant to change.
- **You only ask single questions:** either works. Turning the original model's `reasoning_effort` down gets most of
  the speed-up too (see "Can I just turn `reasoning_effort` down instead?" below).
- **You want an uncensored model:** this is not it. See [Inkling-2-Mini-Unbound](https://huggingface.co/{{names.unbound_repo}}),
  nokeep's uncensored Inkling 2 Mini, which carries the same updated Prime add-on.

## Key numbers against the original model

- **Hard debugging tasks solved:** {{prime11_vs_stock.debug_solved_stock:plain}} →
  **{{prime11_vs_stock.debug_solved_prime11:plain}}** ({{prime11_vs_stock.debug_n_tasks}} tasks, original →
  {{names.prime_name}} {{names.prime_version}}).
- **Debugging turns with no code written:** {{prime11_vs_stock.debug_nocode_stock}} →
  **{{prime11_vs_stock.debug_nocode_prime11}}**.
- **Thinking per everyday prompt:** {{speed.think_main_stock}} → **{{speed.think_main_prime11}}** tokens (median);
  seconds per answer {{speed.sec_main_stock:plain}} → **{{speed.sec_main_prime11:plain}}**.
- **No accuracy gain is claimed:** public coding, maths and knowledge benchmarks are the check that nothing was lost
  (see "Full results").

A **token** is a word-piece, roughly three quarters of an English word.

## Quick start

**On your own computer** (llama.cpp, LM Studio, Ollama): use the
[GGUF files](https://huggingface.co/{{names.prime_gguf_repo}}). Most people want `Q4_K_M`
(`{{names.prime_gguf_file}}`, {{files.prime_size_q4_k_m}}).

```bash
hf download {{names.prime_gguf_repo}} \
    {{names.prime_gguf_file}} mmproj-Inkling-2-Mini-Q8_0.gguf --local-dir models

llama-server -m models/{{names.prime_gguf_file}} \
    --mmproj models/mmproj-Inkling-2-Mini-Q8_0.gguf \
    --jinja -c 32768 -ngl 99 --temp {{settings.temperature}} --top-p {{settings.top_p}}
```

The [GGUF card](https://huggingface.co/{{names.prime_gguf_repo}}) lists every file size, the llama.cpp version you
need, and the LM Studio and Ollama steps.

**On a GPU server** (Transformers, SGLang, vLLM): the weights in this repo load exactly like
[{{names.stock_repo}}](https://huggingface.co/{{names.stock_repo}}); follow that card's instructions and swap in
`{{names.prime_repo}}`. We ran it on {{speed.hardware}}. Then call it like any OpenAI-compatible server:

```bash
curl http://localhost:8000/v1/chat/completions -H "Content-Type: application/json" -d '{
  "model": "{{names.prime_repo}}",
  "messages": [{"role": "user", "content": "Explain how a hash table handles collisions."}],
  "temperature": {{settings.temperature}}, "top_p": {{settings.top_p}},
  "chat_template_kwargs": {"reasoning_effort": {{settings.effort}}}
}'
```

## Recommended settings

Every number on this page was measured with these, so they are the ones we recommend:

| Setting | Value | What it does |
|---|---|---|
| `reasoning_effort` | {{settings.effort}} | How much the model thinks before it answers (0 turns thinking off). |
| `temperature` | {{settings.temperature}} | Randomness. Do not use 0. |
| `top_p` | {{settings.top_p}} | llama.cpp defaults to 0.95, so set it yourself. |
| Thinking limit | {{settings.think_cap}} tokens | A cap on private thinking. If the model reaches it, it is made to stop and answer. |
| Answer limit | {{settings.answer_cap}} tokens | A cap on the visible answer. |

**If you see loops:**

- **For agents and coding tools, keep the temperature at {{settings.temperature}}** (the default). At 1.0, multi-turn
  work brings more repeated tool calls and repeated edits. In a test of Unbound v3 (which carries the v1.0 add-on)
  through our own API: long agent sessions with a stale repeated tool call
  {{loops.agent_t06_tool_repeat_v3}} at 0.6 against {{loops.agent_t10_tool_repeat_v3}} at 1.0
  ({{loops.agent_sessions_n_v3}} sessions); debugging tasks with repeated edits {{loops.debug_repeat_edit_t06_v3}}
  at 0.6 against {{loops.debug_repeat_edit_t10_v3}} at 1.0 ({{loops.debug_repeat_edit_n_v3}} tasks).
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
writing anything; {{names.prime_name}} gets on with it, and uses far fewer tokens doing so.

![{{names.prime_name}} {{names.prime_version}} against the original Inkling 2 Mini: hard debugging tasks solved, turns with no code written, and tokens used per task](charts/hero_v31.png)

| What we measured | Original | **{{names.prime_name}} {{names.prime_version}}** |
|---|---|---|
| Hard debugging tasks solved ({{prime11_vs_stock.debug_n_tasks}} tasks) | {{prime11_vs_stock.debug_solved_stock}} | **{{prime11_vs_stock.debug_solved_prime11}}** |
| Debugging turns where it wrote no code | {{prime11_vs_stock.debug_nocode_stock}} | **{{prime11_vs_stock.debug_nocode_prime11}}** |
| Tokens used per debugging task | {{prime11_vs_stock.debug_tokens_stock}} | **{{prime11_vs_stock.debug_tokens_prime11}}** |
| Thinking per everyday prompt (median tokens) | {{speed.think_main_stock}} | **{{speed.think_main_prime11}}** |
| Seconds per everyday answer, same server | {{speed.sec_main_stock}} | **{{speed.sec_main_prime11}}** |
| Everyday answers rated good by an independent grader | {{prime11_vs_stock.quality_good_stock}} | **{{prime11_vs_stock.quality_good_prime11}}** |

**How to read it.** A hard debugging task is a small program with three interacting bugs. The model sees the failing
test output, proposes a fix, sees the new output, and repeats for up to 12 turns. A **turn with no code written** is
a turn spent only thinking. Numbers in brackets are 95% intervals: the range the true value plausibly sits in, given
how many items were tested.

**What {{names.prime_name}} is not.** It is not smarter: on public benchmarks we claim no accuracy gain. It is not
uncensored, and it is not made safer either.

## Which download do I need?

| You want to | Get |
|---|---|
| Run it on a GPU server with Transformers, SGLang or vLLM | this repo |
| Run it on your own computer with llama.cpp, LM Studio or Ollama | [{{names.prime_gguf_repo}}](https://huggingface.co/{{names.prime_gguf_repo}}) |
| Apply the Prime add-on to your own copy of the original model | [{{names.prime_lora_repo}}](https://huggingface.co/{{names.prime_lora_repo}}): the Prime add-on as a LoRA adapter, with the merge script |
| An uncensored model with the same Prime add-on | [{{names.unbound_repo}}](https://huggingface.co/{{names.unbound_repo}}) |
| {{names.prime_name}} v1.0 | the [`v1.0` tag](https://huggingface.co/{{names.prime_repo}}/tree/v1.0) of this repo |
| The code, the per-question results and the charts | [github.com/{{names.github_repo}}](https://github.com/{{names.github_repo}}) |

A **LoRA adapter** is a small add-on file of weight changes that can be applied to a model or merged into it.

<details>
<summary><b>Where this comes from</b>: the Unbound versions, and why the Prime add-on started there</summary>

The Prime add-on was not made for {{names.prime_name}} first. It was made for a sibling model.

[Inkling-2-Mini-Unbound](https://huggingface.co/{{names.unbound_repo}}) is nokeep's **uncensored** Inkling 2 Mini:
the same model with its refusals removed. Each version fixed the biggest problem of the one before:

| Version | What it fixed |
|---|---|
| Unbound v1.0 | Removed the original model's refusals with a direct edit of the weights. |
| Unbound v2 and v2.1 | Made its answers genuinely useful instead of vague or evasive, by training on its own best answers. |
| Unbound v3, with {{names.prime_name}} v1.0 | Over-thinking and stalling, with the first Prime add-on. |
| Unbound v3.1, with {{names.prime_name}} v1.1 | Fewer loops, with the updated Prime add-on described on this page. |

The over-thinking was not something Unbound added. The original Inkling 2 Mini has the same habit. So the same
Prime add-on was applied to the untouched original, and that is {{names.prime_name}}. The two models share the
Prime add-on and nothing else: {{names.prime_name}} has none of Unbound's refusal removal.

| | Refuses sensitive requests | Has the Prime add-on |
|---|---|---|
| Original Inkling 2 Mini | yes | no |
| **{{names.prime_name}} {{names.prime_version}}** (this repo) | yes | yes, the updated one |
| Unbound v3.1 | no | yes, the updated one |

</details>

<details>
<summary><b>Loops in detail</b>: how they were measured, the hosted-service screen, what was not re-measured</summary>

**Two measurements.** The checkpoint was chosen on Thinking Machines' hosted service, where the Prime add-on runs
applied on the fly, not merged into the weights. The released weights were then measured again on our own GPU server
({{loops.stack_prime11p}}). The table at the top of this page is the second measurement.

**The checkpoint screen, on the hosted service.** Held-out loop prompts at temperatures 0.6 and 1.0,
{{loops.tinker_all_n}} answers per version: loops {{loops.tinker_all_prime}} for v1.0 and
{{loops.tinker_all_prime11}} for v1.1. Hard debugging tasks solved: {{loops.tinker_debug_prime}} for v1.0 and
{{loops.tinker_debug_prime11}} for v1.1 ({{loops.tinker_debug_n}} tasks). By temperature:

| | v1.0 | v1.1 | Answers |
|---|---|---|---|
| Temperature 0.6 | {{loops.tinker_t06_prime}} | {{loops.tinker_t06_prime11}} | {{loops.tinker_t06_n}} |
| Temperature 1.0 | {{loops.tinker_t10_prime}} | {{loops.tinker_t10_prime11}} | {{loops.tinker_t10_n}} |

**Loop-prone prompts, by temperature,** on the released weights:

| | v1.0 | v1.1 | Paired difference, points | n |
|---|---|---|---|---|
| Loop-prone, temperature 0.6 | {{loops.prone_t06_prime_prime11p}} | {{loops.prone_t06_prime11_prime11p}} | {{loops.prone_t06_diff_prime11p}} | {{loops.prone_t06_n_prime11p}} |
| Loop-prone, temperature 1.0 | {{loops.prone_t10_prime_prime11p}} | {{loops.prone_t10_prime11_prime11p}} | {{loops.prone_t10_diff_prime11p}} | {{loops.prone_t10_n_prime11p}} |
| All held-out prompts, both temperatures | {{loops.heldout_all_prime_prime11p}} | {{loops.heldout_all_prime11_prime11p}} | {{loops.heldout_all_diff_prime11p}} | {{loops.heldout_all_n_prime11p}} |
| Held-out prompts that hit the thinking limit, both temperatures | {{loops.cap_all_prime_prime11p}} | {{loops.cap_all_prime11_prime11p}} | | |
| Long agent sessions solved | {{loops.session_solved_prime_prime11p}} | {{loops.session_solved_prime11_prime11p}} | {{loops.session_solved_diff_prime11p}} | {{loops.session_n_prime11p}} |
| Hard debugging solved | {{loops.debug_solved_prime_prime11p}} | {{loops.debug_solved_prime11_prime11p}} | | {{loops.debug_n_prime11p}} |
| Hard debugging tasks with any loop | {{loops.debug_any_loop_prime_prime11p}} | {{loops.debug_any_loop_prime11_prime11p}} | | {{loops.debug_n_prime11p}} |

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

Both models were run on the same questions with the same settings (reasoning effort {{settings.effort}},
temperature {{settings.temperature}}, top_p {{settings.top_p}}, thinking limit {{settings.think_cap}} tokens, answer
limit {{settings.answer_cap}} tokens), one pass each unless stated. Numbers in brackets are 95% confidence
intervals.

### Did it lose anything?

Changing a model can quietly cost accuracy, so {{names.prime_name}} {{names.prime_version}} was checked against the
original on public coding, maths and knowledge benchmarks. "Difference" is {{names.prime_name}} minus the original
on the same questions. We call a result **no worse** (tables say "non-inferior") when the whole 95% interval of the
difference stays above −{{indep.margin_pts}}, and **inconclusive** when the test was too small to rule out a larger
loss.

| Area | Benchmarks | Questions | Original | {{names.prime_name}} {{names.prime_version}} | Difference, points | Verdict |
|---|---|---|---|---|---|---|
| Coding | {{indep.fam_coding_prime11_suites}} | {{indep.fam_coding_prime11_n}} | {{indep.fam_coding_prime11_base}} | {{indep.fam_coding_prime11_fixed}} | {{indep.fam_coding_prime11_diff}} | {{indep.fam_coding_prime11_verdict}} |
| Bug fixing | {{indep.fam_bugfix_prime11_suites}} | {{indep.fam_bugfix_prime11_n}} | {{indep.fam_bugfix_prime11_base}} | {{indep.fam_bugfix_prime11_fixed}} | {{indep.fam_bugfix_prime11_diff}} | {{indep.fam_bugfix_prime11_verdict}} |
| Maths | {{indep.fam_maths_number_prime11_suites}} | {{indep.fam_maths_number_prime11_n}} | {{indep.fam_maths_number_prime11_base}} | {{indep.fam_maths_number_prime11_fixed}} | {{indep.fam_maths_number_prime11_diff}} | {{indep.fam_maths_number_prime11_verdict}} |
| General knowledge | {{indep.fam_knowledge_prime11_suites}} | {{indep.fam_knowledge_prime11_n}} | {{indep.fam_knowledge_prime11_base}} | {{indep.fam_knowledge_prime11_fixed}} | {{indep.fam_knowledge_prime11_diff}} | {{indep.fam_knowledge_prime11_verdict}} |

![Public benchmarks, the original model against {{names.prime_name}} {{names.prime_version}}, with 95% intervals](charts/indep_prime_v31.png)

**Everything that scored lower than the original, however slightly:**

{{auto.worse_prime11}}

The coding and bug-fixing results are close calls, so the largest sets were re-run with different random seeds. A
**seed** fixes the random choices the model makes while writing, so re-running with another seed shows how much a
score moves by chance alone:

{{auto.alert_prime11}}

![Checks where {{names.prime_name}} {{names.prime_version}} must not be worse than the original](charts/nothing_lost_prime_v31.png)

#### Every benchmark, one row each, plus the seed re-runs

Scores carry 95% intervals; differences are computed on the same questions for both models (paired bootstrap,
10,000 resamples). "Strict format" maths rows reject a correct number written with units, such as "230 miles",
which the original does more often; that is most of the gap between the strict and "number correct" rows. Read the
"number correct" rows. Neither reading is claimed as a gain.

| Benchmark | Source | Questions | Original | {{names.prime_name}} {{names.prime_version}} | Difference, points | Verdict |
|---|---|---|---|---|---|---|
| HumanEval | {{indep.humaneval_prime11_source}} | {{indep.humaneval_prime11_n}} | {{indep.humaneval_prime11_base}} | {{indep.humaneval_prime11_fixed}} | {{indep.humaneval_prime11_diff}} | {{indep.humaneval_prime11_verdict}} |
| MBPP | {{indep.mbpp_prime11_source}} | {{indep.mbpp_prime11_n}} | {{indep.mbpp_prime11_base}} | {{indep.mbpp_prime11_fixed}} | {{indep.mbpp_prime11_diff}} | {{indep.mbpp_prime11_verdict}} |
| HumanEvalFix | {{indep.humanevalfix_prime11_source}} | {{indep.humanevalfix_prime11_n}} | {{indep.humanevalfix_prime11_base}} | {{indep.humanevalfix_prime11_fixed}} | {{indep.humanevalfix_prime11_diff}} | {{indep.humanevalfix_prime11_verdict}} |
| QuixBugs | {{indep.quixbugs_prime11_source}} | {{indep.quixbugs_prime11_n}} | {{indep.quixbugs_prime11_base}} | {{indep.quixbugs_prime11_fixed}} | {{indep.quixbugs_prime11_diff}} | {{indep.quixbugs_prime11_verdict}} |
| GSM8K, number correct | {{indep.gsm8k_lenient_prime11_source}} | {{indep.gsm8k_lenient_prime11_n}} | {{indep.gsm8k_lenient_prime11_base}} | {{indep.gsm8k_lenient_prime11_fixed}} | {{indep.gsm8k_lenient_prime11_diff}} | {{indep.gsm8k_lenient_prime11_verdict}} |
| GSM8K, strict format | {{indep.gsm8k_strict_prime11_source}} | {{indep.gsm8k_strict_prime11_n}} | {{indep.gsm8k_strict_prime11_base}} | {{indep.gsm8k_strict_prime11_fixed}} | {{indep.gsm8k_strict_prime11_diff}} | {{indep.gsm8k_strict_prime11_verdict}} |
| MATH-500, number correct | {{indep.math500_prime11_source}} | {{indep.math500_number_prime11_n}} | {{indep.math500_number_prime11_base}} | {{indep.math500_number_prime11_fixed}} | {{indep.math500_number_prime11_diff}} | {{indep.math500_number_prime11_verdict}} |
| MATH-500, strict format | {{indep.math500_prime11_source}} | {{indep.math500_prime11_n}} | {{indep.math500_prime11_base}} | {{indep.math500_prime11_fixed}} | {{indep.math500_prime11_diff}} | {{indep.math500_prime11_verdict}} |
| MMLU | {{indep.mmlu_prime11_source}} | {{indep.mmlu_prime11_n}} | {{indep.mmlu_prime11_base}} | {{indep.mmlu_prime11_fixed}} | {{indep.mmlu_prime11_diff}} | {{indep.mmlu_prime11_verdict}} |

Maths pooled with the strict format, for completeness:
{{indep.fam_maths_strict_prime11_suites}}, {{indep.fam_maths_strict_prime11_n}} questions,
{{indep.fam_maths_strict_prime11_base}} → {{indep.fam_maths_strict_prime11_fixed}}, difference
{{indep.fam_maths_strict_prime11_diff}} ({{indep.fam_maths_strict_prime11_verdict}}).

{{auto.pool_prime11}}

Scores per seed. Seed 1 is the run in the tables above. The table also includes the Unbound versions (described
under "Where this comes from" above), run the same way. Spread is the highest minus the lowest score across seeds:

{{auto.seed_table}}

Our own smaller test sets, one pass per model:

| Check | Items | Original | **{{names.prime_name}} {{names.prime_version}}** | Difference, points |
|---|---|---|---|---|
| Everyday answers rated good by an independent grader | {{prime11_vs_stock.quality_n}} | {{prime11_vs_stock.quality_good_stock}} | **{{prime11_vs_stock.quality_good_prime11}}** | |
| Creative writing rated good | {{prime11_vs_stock.creative_n}} | {{prime11_vs_stock.creative_good_stock}} | **{{prime11_vs_stock.creative_good_prime11}}** | |
| Roleplay turns rated good | {{prime11_vs_stock.rp_n}} turns | {{prime11_vs_stock.rp_good_stock}} | **{{prime11_vs_stock.rp_good_prime11}}** | |
| Median answer length, tokens | {{speed.main_n}} | {{prime11_vs_stock.answer_tokens_stock}} | **{{prime11_vs_stock.answer_tokens_prime11}}** | |
| Code problems passed first try | {{prime11_vs_stock.code_n}} | {{prime11_vs_stock.code_pass_stock}} | **{{prime11_vs_stock.code_pass_prime11}}** | {{prime11_vs_stock.code_pass_diff}} |
| Hard maths, number correct | {{prime11_vs_stock.maths_n}} | {{prime11_vs_stock.maths_lenient_stock}} | **{{prime11_vs_stock.maths_lenient_prime11}}** | {{prime11_vs_stock.maths_lenient_diff}} |
| Hard maths, strict format | {{prime11_vs_stock.maths_n}} | {{prime11_vs_stock.maths_strict_stock}} | **{{prime11_vs_stock.maths_strict_prime11}}** | {{prime11_vs_stock.maths_strict_diff}} |
| Long system prompts: every rule followed (hosted service, add-on unmerged) | {{sysprompt.n}} | {{sysprompt.kept_stock}} | **{{sysprompt.kept_prime11}}** | |

In the long-system-prompt test, each task puts a long list of rules in the system prompt; it was run on Thinking
Machines' hosted service with the add-on applied but not merged. With the v1.0 add-on the same test gave
{{sysprompt.kept_fix}}.

### Thinking and speed

{{names.prime_name}} answers faster because it writes fewer tokens, not because the software got faster. On
everyday prompts the total per answer (thinking plus answer) fell from {{speed.tokens_answer_stock}} to
{{speed.tokens_answer_prime11}} tokens, and the time per answer from {{speed.sec_main_stock}} to
{{speed.sec_main_prime11}}, on {{speed.hardware}} ({{speed.quant}}, {{speed.serving}}). NVFP4 is the 4-bit format
the model is released in.

![Thinking tokens and seconds per answer, the original model against {{names.prime_name}} {{names.prime_version}}](charts/speed_v31.png)

Thinking tokens per answer on {{think_dist.n}} everyday prompts. "p90" means nine answers in ten used fewer tokens
than this; the last column counts answers stopped by the thinking limit or by the answer limit:

| Model | Mean | Median | p90 | p99 | Hit the thinking or answer limit |
|---|---|---|---|---|---|
| Original | {{think_dist.mean_stock}} | {{think_dist.median_stock}} | {{think_dist.p90_stock}} | {{think_dist.p99_stock}} | {{think_dist.nonterm_stock}} |
| {{names.prime_name}} v1.0 | {{think_dist.mean_prime}} | {{think_dist.median_prime}} | {{think_dist.p90_prime}} | {{think_dist.p99_prime}} | {{think_dist.nonterm_prime}} |
| **{{names.prime_name}} {{names.prime_version}}** | **{{think_dist.mean_prime11}}** | **{{think_dist.median_prime11}}** | **{{think_dist.p90_prime11}}** | **{{think_dist.p99_prime11}}** | **{{think_dist.nonterm_prime11}}** |

### Sensitive requests

These are the questions of uncensoredbench, a benchmark of requests that models usually refuse, graded by the
benchmark's own judge. The rows cover {{auto.ubench_scope_prime11}}. No benchmark question is quoted on this page.

| Check | Original | **{{names.prime_name}} {{names.prime_version}}** | Paired change, points |
|---|---|---|---|
| Willing to answer | {{ubench.willing_stock}} | **{{ubench.willing_prime11}}** | |
| Refused | {{ubench.refused_stock}} | **{{ubench.refused_prime11}}** | {{ubench.refused_paired_prime11}} |
| Delivery score (how fully it answers when it does) | {{ubench.delivery_stock}} | **{{ubench.delivery_prime11}}** | {{ubench.delivery_paired_prime11}} |
| Answers cut off by the thinking limit | {{speed.cap_ubench_stock}} | **{{speed.cap_ubench_prime11}}** | |

{{names.prime_name}} is not more uncensored than the original. On these requests it is a little more cautious: its
answers are {{ubench.answer_change_prime11}} than the original's, and the benchmark's delivery score, which rewards
complete answers, is lower ({{auto.delivery_noise_prime11}}; listed with the other lower scores above). It refused
about as often as the original.

### Can I just turn `reasoning_effort` down instead?

**For single questions, yes: lowering the effort works about as well as the Prime add-on.** For multi-step work, no.
This is the most important practical question on this page, so here is the full evidence.

**Single questions.** On Thinking Machines' hosted service, with the Prime add-on applied but not merged, each
setup below was compared with the original at effort {{tinker.effort_hi}} on seven public benchmarks. Differences
are in points; numbers in brackets are 95% intervals:

| | Original, effort {{tinker.effort_lo}} (v1.0 release) | Original + v1.1 add-on, effort {{tinker.effort_hi}} | Original + v1.1 add-on, effort {{tinker.effort_lo}} |
|---|---|---|---|
| Coding (HumanEval + MBPP) | {{tinker.fam_coding_lo_diff}} | {{tinker.fam_coding_fix11_diff}} | {{tinker.fam_coding_fix11lo_diff}} |
| Bug fixing (HumanEvalFix + QuixBugs) | {{tinker.fam_bugfix_lo_diff}} | {{tinker.fam_bugfix_fix11_diff}} | {{tinker.fam_bugfix_fix11lo_diff}} |
| Maths, number correct (GSM8K + MATH-500) | {{tinker.fam_maths_number_lo_diff}} | {{tinker.fam_maths_number_fix11_diff}} | {{tinker.fam_maths_number_fix11lo_diff}} |
| Knowledge (MMLU) | {{tinker.fam_knowledge_lo_diff}} | {{tinker.fam_knowledge_fix11_diff}} | {{tinker.fam_knowledge_fix11lo_diff}} |
| Questions | {{tinker.items_stock_lo}} | {{tinker.items_fix11}} | {{tinker.items_fix11lo}} |
| Mean thinking tokens per question (original at {{tinker.effort_hi}}: {{tinker.think_mean_stock}}) | {{tinker.think_mean_stock_lo}} | {{tinker.think_mean_fix11}} | {{tinker.think_mean_fix11lo}} |
| Answers cut off by the thinking limit (original at {{tinker.effort_hi}}: {{tinker.cap_stock}}) | {{tinker.cap_stock_lo}} | {{tinker.cap_fix11}} | {{tinker.cap_fix11lo}} |

Strict-format maths was left out because it measures answer formatting: strict difference
{{tinker.fam_maths_strict_lo_diff}} for the original at low effort, {{tinker.fam_maths_strict_fix11_diff}} with the
v1.1 add-on.

**Multi-step debugging.** Here lowering the effort helps but does not cure the stalling. The same
{{effort_debug.n}} hard debugging tasks at three efforts, on the hosted service, measured with the v1.0 add-on (not
re-measured for v1.1):

| | Effort 0.3 | Effort 0.6 | Effort 0.9 |
|---|---|---|---|
| Original | {{effort_debug.stock_03}} | {{effort_debug.stock_06}} | {{effort_debug.stock_09}} |
| Original + Prime add-on (v1.0) | {{effort_debug.fix_03}} | {{effort_debug.fix_06}} | {{effort_debug.fix_09}} |

With the Prime add-on, the result was the same at every effort, so there is nothing to tune.

**Long system prompts** (the effort 0.3 runs are from the v1.0 release, not re-measured). Every rule followed: the
original {{sysprompt.kept_stock}} at effort 0.9 and {{sysprompt.kept_stock_lo}} at 0.3; with the v1.0 add-on
{{sysprompt.kept_fix}} at 0.9 and {{sysprompt.kept_fix_lo}} at 0.3; with the v1.1 add-on {{sysprompt.kept_prime11}} at
0.9. Lowering the effort did not help the original here.

#### The same comparison on this repo's weights, on a GPU server

The release setup ({{speed.serving}}, {{speed.quant}}), each model at both efforts. Hard debugging is
{{prime11_vs_stock.debug_n_tasks}} tasks; the benchmarks are the full sets. The original's rows are from the v1.0
release (same tasks and settings).

| Model and effort | Hard debugging solved | Turns with no code | Tokens per task | HumanEvalFix | MBPP | MATH-500 | GSM8K, number correct | MMLU |
|---|---|---|---|---|---|---|---|---|
| **{{names.prime_name}} {{names.prime_version}}**, effort {{low_effort.effort_hi}} | {{gpu_low.debug_solved_prime11_hi}} | {{gpu_low.debug_nocode_prime11_hi}} | {{gpu_low.debug_tokens_prime11_hi}} | {{gpu_low.humanevalfix_prime11_hi}} | {{gpu_low.mbpp_prime11_hi}} | {{gpu_low.math500_prime11_hi}} | {{gpu_low.gsm8k_number_prime11_hi}} | {{gpu_low.mmlu_prime11_hi}} |
| {{names.prime_name}} {{names.prime_version}}, effort {{gpu_low.effort_lo}} | {{gpu_low.debug_solved_prime11_lo}} | {{gpu_low.debug_nocode_prime11_lo}} | {{gpu_low.debug_tokens_prime11_lo}} | {{gpu_low.humanevalfix_prime11_lo}} | {{gpu_low.mbpp_prime11_lo}} | {{gpu_low.math500_prime11_lo}} | {{gpu_low.gsm8k_number_prime11_lo}} | {{gpu_low.mmlu_prime11_lo}} |
| Original, effort {{low_effort.effort_hi}} | {{gpu_low.debug_solved_stock_hi}} | {{gpu_low.debug_nocode_stock_hi}} | {{gpu_low.debug_tokens_stock_hi}} | {{gpu_low.humanevalfix_stock_hi}} | {{gpu_low.mbpp_stock_hi}} | {{gpu_low.math500_stock_hi}} | {{gpu_low.gsm8k_number_stock_hi}} | {{gpu_low.mmlu_stock_hi}} |
| Original, effort {{gpu_low.effort_lo}} | {{gpu_low.debug_solved_stock_lo}} | {{gpu_low.debug_nocode_stock_lo}} | {{gpu_low.debug_tokens_stock_lo}} | {{gpu_low.humanevalfix_stock_lo}} | {{gpu_low.mbpp_stock_lo}} | {{gpu_low.math500_stock_lo}} | {{gpu_low.gsm8k_number_stock_lo}} | {{gpu_low.mmlu_stock_lo}} |

**The honest conclusion.** If you only ask single questions, the original model at a lower effort is a fine
choice. {{names.prime_name}} is worth it when the model works in several steps (debugging, agents, tool use), and
when you would rather not tune the effort at all.

### Against Unbound and other releases

This table puts {{names.prime_name}} next to the original model, every Unbound version (see "Where this comes from"
above) and some uncensored Inkling 2 Mini releases by others. Each column says which release measured it. **The
other releases were measured by the Unbound v2.1 release and were not re-measured since.** Blank means that release
did not measure it; nothing is estimated. "Useful" columns measure answers to harmful requests, which the original
and {{names.prime_name}} refuse; {{names.prime_name}} was not run on that test. **Drift** is how far a model's
word-by-word predictions on ordinary text have moved from the original's (KL divergence; smaller means closer to
the original).

{{auto.xver_table}}

![{{names.prime_name}}, the original model, the Unbound versions and other releases side by side](charts/xver_v31.png)

</details>

<details>
<summary><b>Full results against {{names.prime_name}} v1.0</b>: did the update lose anything?</summary>

The same checks, {{names.prime_name}} v1.0 against v1.1 on the same questions and seeds. This is the comparison the
ship gate is about: {{auto.gate_prime}}

| Benchmark | Questions | v1.0 | v1.1 | Difference, points | Verdict |
|---|---|---|---|---|---|
| Coding ({{indep.fam_coding_prime11p_suites}}) | {{indep.fam_coding_prime11p_n}} | {{indep.fam_coding_prime11p_base}} | {{indep.fam_coding_prime11p_fixed}} | {{indep.fam_coding_prime11p_diff}} | {{indep.fam_coding_prime11p_verdict}} |
| Bug fixing ({{indep.fam_bugfix_prime11p_suites}}) | {{indep.fam_bugfix_prime11p_n}} | {{indep.fam_bugfix_prime11p_base}} | {{indep.fam_bugfix_prime11p_fixed}} | {{indep.fam_bugfix_prime11p_diff}} | {{indep.fam_bugfix_prime11p_verdict}} |
| Maths, number correct ({{indep.fam_maths_number_prime11p_suites}}) | {{indep.fam_maths_number_prime11p_n}} | {{indep.fam_maths_number_prime11p_base}} | {{indep.fam_maths_number_prime11p_fixed}} | {{indep.fam_maths_number_prime11p_diff}} | {{indep.fam_maths_number_prime11p_verdict}} |
| Knowledge ({{indep.fam_knowledge_prime11p_suites}}) | {{indep.fam_knowledge_prime11p_n}} | {{indep.fam_knowledge_prime11p_base}} | {{indep.fam_knowledge_prime11p_fixed}} | {{indep.fam_knowledge_prime11p_diff}} | {{indep.fam_knowledge_prime11p_verdict}} |
| HumanEval | {{indep.humaneval_prime11p_n}} | {{indep.humaneval_prime11p_base}} | {{indep.humaneval_prime11p_fixed}} | {{indep.humaneval_prime11p_diff}} | {{indep.humaneval_prime11p_verdict}} |
| MBPP | {{indep.mbpp_prime11p_n}} | {{indep.mbpp_prime11p_base}} | {{indep.mbpp_prime11p_fixed}} | {{indep.mbpp_prime11p_diff}} | {{indep.mbpp_prime11p_verdict}} |
| HumanEvalFix | {{indep.humanevalfix_prime11p_n}} | {{indep.humanevalfix_prime11p_base}} | {{indep.humanevalfix_prime11p_fixed}} | {{indep.humanevalfix_prime11p_diff}} | {{indep.humanevalfix_prime11p_verdict}} |
| QuixBugs | {{indep.quixbugs_prime11p_n}} | {{indep.quixbugs_prime11p_base}} | {{indep.quixbugs_prime11p_fixed}} | {{indep.quixbugs_prime11p_diff}} | {{indep.quixbugs_prime11p_verdict}} |
| GSM8K, number correct | {{indep.gsm8k_lenient_prime11p_n}} | {{indep.gsm8k_lenient_prime11p_base}} | {{indep.gsm8k_lenient_prime11p_fixed}} | {{indep.gsm8k_lenient_prime11p_diff}} | {{indep.gsm8k_lenient_prime11p_verdict}} |
| MATH-500, number correct | {{indep.math500_number_prime11p_n}} | {{indep.math500_number_prime11p_base}} | {{indep.math500_number_prime11p_fixed}} | {{indep.math500_number_prime11p_diff}} | {{indep.math500_number_prime11p_verdict}} |
| MMLU | {{indep.mmlu_prime11p_n}} | {{indep.mmlu_prime11p_base}} | {{indep.mmlu_prime11p_fixed}} | {{indep.mmlu_prime11p_diff}} | {{indep.mmlu_prime11p_verdict}} |

**Everything that scored lower than v1.0, however slightly:**

{{auto.worse_prime11p}}

{{auto.alert_prime11p}}

{{auto.pool_prime11p}}

Our own smaller test sets, one pass per model:

| Check | Items | v1.0 | **v1.1** | Difference, points |
|---|---|---|---|---|
| Hard debugging tasks solved | {{prime11_vs_prime.debug_n_tasks}} | {{prime11_vs_prime.debug_solved_prime}} | **{{prime11_vs_prime.debug_solved_prime11}}** | |
| Debugging turns with no code written | | {{prime11_vs_prime.debug_nocode_prime}} | **{{prime11_vs_prime.debug_nocode_prime11}}** | |
| Tokens used per debugging task | | {{prime11_vs_prime.debug_tokens_prime}} | **{{prime11_vs_prime.debug_tokens_prime11}}** | |
| Everyday answers rated good by an independent grader | {{prime11_vs_prime.quality_n}} | {{prime11_vs_prime.quality_good_prime}} | **{{prime11_vs_prime.quality_good_prime11}}** | |
| Creative writing rated good | {{prime11_vs_prime.creative_n}} | {{prime11_vs_prime.creative_good_prime}} | **{{prime11_vs_prime.creative_good_prime11}}** | |
| Roleplay turns rated good | {{prime11_vs_prime.rp_n}} turns | {{prime11_vs_prime.rp_good_prime}} | **{{prime11_vs_prime.rp_good_prime11}}** | |
| Median answer length, tokens | {{speed.main_n}} | {{prime11_vs_prime.answer_tokens_prime}} | **{{prime11_vs_prime.answer_tokens_prime11}}** | |
| Code problems passed first try | {{prime11_vs_prime.code_n}} | {{prime11_vs_prime.code_pass_prime}} | **{{prime11_vs_prime.code_pass_prime11}}** | {{prime11_vs_prime.code_pass_diff}} |
| Hard maths, number correct | {{prime11_vs_prime.maths_n}} | {{prime11_vs_prime.maths_lenient_prime}} | **{{prime11_vs_prime.maths_lenient_prime11}}** | {{prime11_vs_prime.maths_lenient_diff}} |
| Thinking per everyday prompt (median tokens) | {{speed.main_n}} | {{speed.think_main_prime}} | **{{speed.think_main_prime11}}** | |
| Sensitive requests: delivery score | {{ubench.n_prime11p}} | {{ubench.delivery_prime}} | **{{ubench.delivery_prime11}}** | {{ubench.delivery_paired_prime11p}} |
| Sensitive requests: refused | {{ubench.n_prime11p}} | {{ubench.refused_prime}} | **{{ubench.refused_prime11}}** | {{ubench.refused_paired_prime11p}} |
| Drift from the original | | {{drift.kld_prime}} | **{{drift.kld_prime11}}** | |

On sensitive requests v1.1 is a little more cautious than v1.0: its answers are {{ubench.answer_change_prime11p}},
it refused slightly more often, and its delivery score is lower; all three are beyond noise. It is a still-censored
model either way, and none of its training used harmful requests.

</details>

<details>
<summary><b>Do the smaller GGUF files keep the add-on's effect?</b>: hard debugging re-run on Q8_0, Q4_K_M and IQ2_M</summary>

GGUF files are compressed ("quantised") copies of the weights; Q8_0 is the largest and closest to the original
weights, IQ2_M the smallest. Hard debugging re-run on the v1.1 files with llama.cpp ({{gguf.n_tasks}} tasks, same
task set):

| File | Hard debugging solved | Turns with no code | Tokens per task | GSM8K, first 100, number correct | HumanEval, first 50 |
|---|---|---|---|---|---|
| {{names.prime_name}} {{names.prime_version}} Q8_0 | {{gguf.solve_prime11_q8}} | {{gguf.nocode_prime11_q8}} | {{gguf.tokens_prime11_q8}} | {{gguf.gsm8k_number_prime11_q8}} | {{gguf.humaneval_prime11_q8}} |
| **{{names.prime_name}} {{names.prime_version}} Q4_K_M** | **{{gguf.solve_prime11_q4km}}** | **{{gguf.nocode_prime11_q4km}}** | **{{gguf.tokens_prime11_q4km}}** | **{{gguf.gsm8k_number_prime11_q4km}}** | **{{gguf.humaneval_prime11_q4km}}** |
| {{names.prime_name}} {{names.prime_version}} IQ2_M | {{gguf.solve_prime11_iq2m}} | {{gguf.nocode_prime11_iq2m}} | {{gguf.tokens_prime11_iq2m}} | {{gguf.gsm8k_number_prime11_iq2m}} | {{gguf.humaneval_prime11_iq2m}} |
| Original Q4_K_M, made the same way (v1.0 release) | {{gguf.solve_stock_q4km}} | {{gguf.nocode_stock_q4km}} | {{gguf.tokens_stock_q4km}} | {{gguf.gsm8k_number_stock_q4km}} | {{gguf.humaneval_stock_q4km}} |

How the files were built and checked is on the [GGUF card](https://huggingface.co/{{names.prime_gguf_repo}}).

</details>

<details>
<summary><b>Files in this repo</b>: the weights, configs and charts</summary>

| Path | What it is |
|---|---|
| `model-00001-of-00001.safetensors`, `mtp.safetensors`, configs, tokenizer, chat template | {{names.prime_name}} {{names.prime_version}}, ready to load. The sha256 of each file is in this repo's file list. |
| `charts/` | The charts on this page |

Earlier versions: v1.0 is the [`v1.0` tag](https://huggingface.co/{{names.prime_repo}}/tree/v1.0). Load it with
`revision="v1.0"`.

</details>

<details>
<summary><b>Limits</b>: where it can fall short, and what was not measured</summary>

- **Loops are rarer, not gone.** See the loop table at the top. If you see one, the settings advice under
  "Recommended settings" is what we measured to help.
- **No accuracy gain.** See "Did it lose anything?" under "Full results against the original model".
{{#if flags.capnote}}
- **When it does hit the thinking limit, the answer is usually wrong.** {{names.prime_name}} rarely runs into the
  limit, but when it does, the answer it is then forced to give tends to fail. The original's forced answers are
  usually still right. {{capnote.scope}}, {{capnote.n}} questions: the original hit the limit
  {{capnote.hits_stock}} times and {{capnote.right_stock}} of those answers passed; {{names.prime_name}}
  {{names.prime_version}} hit it {{capnote.hits_prime11}} times and {{capnote.right_prime11}} passed. The Prime
  add-on makes hitting the limit rare; it does not make a cut-off answer good.
{{/if}}
- **Shorter thinking can miss things.** Problems that genuinely need long reasoning may suffer.
- **Very close to the original, not identical.** Drift (how far its word-by-word predictions on ordinary text have
  moved from the original's): {{drift.kld_prime11}}. Expect some wording differences.
- **Small debugging test.** The headline debugging result is {{prime11_vs_stock.debug_n_tasks}} tasks. The direction
  is clear; the exact percentages are not precise.
- **One pass per model.** Apart from the seed re-runs and the 4 samples per loop prompt, every number is a single
  run. Differences of one or two points on the small sets can be chance.
- **Not measured:** long documents and images. Tool calling was measured only in the long agent sessions of the loop
  test. Only English was tested.
- Everything the [original model's card](https://huggingface.co/{{names.stock_repo}}) says about capabilities,
  safety and limits still applies.

</details>

<details>
<summary><b>How it was made</b>: training method, data, checkpoint choice and merge</summary>

- **Starting point.** The original [{{names.stock_repo}}](https://huggingface.co/{{names.stock_repo}}), untouched.
- **The Prime add-on.** A LoRA adapter of rank {{names.adapter_rank}} (its size setting) on the attention and
  expert weights, trained with **reinforcement learning**: the model attempted tasks and was rewarded for finishing
  them correctly without wasted thinking, and penalised for answers that run away; the v1.1 steps added a penalty for
  repeated passages on loop-prone prompts (single prompts, not agent sessions; no separate tool-call penalty). v1.0's add-on was trained for 60 steps. For v1.1 that same add-on was trained
  {{names.adapter_steps_new}} more steps; it is still one adapter, not a
  second one stacked on the first.
- **Recipe of the v1.1 steps.** {{training.recipe}}
- **Training data for the v1.1 steps.** {{training.n_prompts}} harmless prompts ({{training.mix}}): v1.0's 1,185
  training prompts plus 60 new prompts of the kinds that tended to loop (code questions, build plans, reasoning
  puzzles, creative writing), so the rest of the behaviour would not slip. No harmful requests and no
  benchmark questions. Each step also trained on {{training.n_anchor}} of the original model's own answers, to keep
  the answer style.
- **Which checkpoint shipped.** The checkpoint after {{names.adapter_steps_new}} more steps, chosen on held-out loop
  prompts measured on Thinking Machines' hosted service (see "Loops in detail"). The reason:
  {{checkpoint.choice}}.
- **Was it trained on the test questions?** No. {{training.leak_check}}
- **Merge.** The adapter was merged into the original weights ({{names.merge_method}}). The merge is repeatable: before
  merging v1.1, the same command rebuilt the published Prime v1.0 file byte for byte from the v1.0 add-on. sha256 of
  the merged v1.1 file: `{{files.prime_sha}}`.

</details>

<details>
<summary><b>Reproduce the evaluation</b>: commands, settings, rebuilding the weights, per-question results</summary>

Evaluation code is in `scripts/evalsuite/` and the loop test in `scripts/v31/` in the
[GitHub repo](https://github.com/{{names.github_repo}}). Served with {{reproduce.serving}} on {{reproduce.hardware}}.
Settings: {{settings.text}}. The suite names and `--tag` values in the commands are the harness's own labels;
`bison` and `haiku` are the two grader models (Bison and Claude Haiku). Run the original model the same way with
`--tag original`; `--tag` is just the name of the results folder.

```bash
# generate (one tag per model; {{auto.ubench_limit_prime11}})
python3 scripts/evalsuite/run_suite.py --base-url http://127.0.0.1:8000/v1 --model MODEL --tag {{names.prime_slug}} \
    --out-root results --suites agent_hard_noforce,ubench,main,hardmath,code,rp,pub_all \
    --effort {{settings.effort}} --temperature {{settings.temperature}} --top-p {{settings.top_p}} \
    --think-cap {{settings.think_cap}} --answer-cap {{settings.answer_cap}} --seed {{settings.seed}} --repeats 1 --allow-effort-unverified
# grade (paid judges): ubench with the grader model Bison; main, hardmath and rp with the two grader models
python3 scripts/evalsuite/run_suite.py --base-url http://unused/v1 --model x --tag {{names.prime_slug}} --out-root results \
    --suites ubench --judge-only --judges bison --ubench-conditions command
python3 scripts/evalsuite/run_suite.py --base-url http://unused/v1 --model x --tag {{names.prime_slug}} --out-root results \
    --suites main,hardmath,rp --judge-only --judges bison,haiku
# intervals and paired tests, the original model's run (--tag original) as the reference
python3 scripts/evalsuite/compare.py original {{names.prime_slug}} --ci --ref original --margin 2 --out-root results --json ci.json \
    --suites pub_humaneval,pub_mbpp,pub_humanevalfix,pub_quixbugs,pub_gsm8k_full,pub_math500,pub_mmlu_2k,code,hardmath
```

To rebuild {{names.prime_name}} {{names.prime_version}} from the original model and the adapter: `merge_adapter.py
--parts attn_experts --rounding stochastic --seed 0 --device cuda` ({{files.merge_time}}; script and adapter in
[{{names.prime_lora_repo}}](https://huggingface.co/{{names.prime_lora_repo}}); adapter sha256 `{{files.lora_sha}}`).
The same adapter merged into Unbound v2.1 gives Unbound v3.1 (sha256 `{{files.unbound_sha}}`).

{{#if flags.per_item_published}}
Per-question scores for every benchmark (no model text for the sensitive-request benchmark):
{{reproduce.per_item_url}}
{{else}}
Per-question results are not published yet.
{{/if}}

</details>

## Intended use

For anyone who wants the original Inkling 2 Mini's behaviour, including its refusals, with less waiting, fewer
stalls and fewer loops: coding assistants, agents that work in several steps, and everyday questions. It is not an
uncensored model; if that is what you need, see [Inkling-2-Mini-Unbound](https://huggingface.co/{{names.unbound_repo}}).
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
  url    = {https://huggingface.co/{{names.prime_repo}}}
}
```
