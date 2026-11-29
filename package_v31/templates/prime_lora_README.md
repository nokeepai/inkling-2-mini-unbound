---
license: apache-2.0
license_link: https://www.apache.org/licenses/LICENSE-2.0
base_model: thinkingmachines/Inkling-2-Mini
base_model_relation: adapter
library_name: peft
tags:
- inkling2
- lora
- reasoning
- moe
---

![Inkling-2-Mini-Prime v1.1](charts/banner_prime_v31.png)

# {{names.prime_lora_title}}

**The Prime add-on: a small adapter that makes Inkling 2 Mini stop over-thinking and finish its work, with the script
that applies it. This is the updated add-on of {{names.prime_name}} {{names.prime_version}}: it loops less than the
v1.0 add-on.**

A **LoRA adapter** is a small file of weight changes added on top of a model's own weights. This repo holds one, the
**Prime add-on**, plus its merge script. Merged into [Inkling 2 Mini](https://huggingface.co/{{names.stock_repo}}),
Thinking Machines Lab's open-weights reasoning model, it gives
[{{names.prime_title}} {{names.prime_version}}](https://huggingface.co/{{names.prime_repo}}): a drop-in replacement
with shorter, more decisive thinking, that writes code instead of only talking about it on debugging tasks, and
loops less. It is **not uncensored**: the merged model refuses about as often as the original, and v1.1 is
slightly more cautious on sensitive requests than v1.0 (details on the Prime card).

The same add-on is merged into nokeep's uncensored model: Inkling-2-Mini-Unbound v2.1 plus this add-on is
[Unbound v3.1](https://huggingface.co/{{names.unbound_repo}}), and the Unbound repo keeps its own copy in the
`{{names.lora_folder}}/` folder.

Built and paid for by [nokeep](https://nokeep.ai/?ref=huggingface). Released {{names.release_date}}.

## Do you need this repo?

Probably not. **If you just want to run the model, download a merged one**, ready to use:

| You want | Get |
|---|---|
| The original model with the Prime add-on, on a GPU server | [{{names.prime_repo}}](https://huggingface.co/{{names.prime_repo}}) |
| The same, on your own computer (llama.cpp, LM Studio, Ollama) | [{{names.prime_gguf_repo}}](https://huggingface.co/{{names.prime_gguf_repo}}) |
| The uncensored model with the Prime add-on | [{{names.unbound_repo}}](https://huggingface.co/{{names.unbound_repo}}) |

This repo is for people who want to **apply the Prime add-on themselves**, for example to their own copy of the
original model, or who want to **check our work**: rebuild the released model byte for byte and compare.

## What changed in this version

The add-on in this repo is the v1.0 add-on trained for {{names.adapter_steps_new}} more steps, aimed at **loops**:
the model repeating the same stretch of thinking until it runs out of room, or calling the same tool with the same
arguments again and again in long agent sessions. It is still one adapter, the same size and shape as before
(rank {{names.adapter_rank}}, attention and expert weights), so it replaces the v1.0 file; it is not a second
adapter to stack on the first.

**Loops are less frequent, not gone.** Merged into the original model, v1.0 against v1.1 on held-out prompts never
used in training, at the recommended temperature {{settings.temperature}}: loops {{loops.heldout_t06_prime_prime11p}}
→ {{loops.heldout_t06_prime11_prime11p}}, paired difference {{loops.heldout_t06_diff_prime11p}} (the two models'
answers to the same prompts compared one by one; numbers in brackets are 95% intervals, the range the true value
plausibly sits in). Ship rule, checked against v1.0: {{auto.gate_prime}} The full loop table is on the
[{{names.prime_title}} card](https://huggingface.co/{{names.prime_repo}}).

![Loop rates, the v1.0 add-on against v1.1, merged into the original model](charts/loops_prime_v31.png)

The v1.0 add-on stays available at the [`v1.0` tag](https://huggingface.co/{{names.prime_lora_repo}}/tree/v1.0) of
this repo.

## What the add-on does

The adapter was trained with reinforcement learning: the model attempted tasks and was rewarded for finishing them
correctly without wasted thinking, and penalised for answers that run away (and, in the v1.1 steps, for repeated
passages on loop-prone prompts). All training prompts were harmless (debugging, maths, writing, everyday questions, and for v1.1 loop-prone prompts of the same
kinds). No harmful requests and no benchmark questions. To keep answer length and quality where they were, each
training step also included some of the original model's own answers.

![{{names.prime_name}} {{names.prime_version}} (the original model plus this adapter) against the original Inkling 2 Mini: hard debugging tasks solved, turns with no code written, and tokens used per task](charts/hero_v31.png)

Merged into the original model (that is {{names.prime_title}} {{names.prime_version}}), with the same settings for
both:

| What we measured | Original | **With the Prime add-on** |
|---|---|---|
| Hard debugging tasks solved ({{prime11_vs_stock.debug_n_tasks}} tasks) | {{prime11_vs_stock.debug_solved_stock}} | **{{prime11_vs_stock.debug_solved_prime11}}** |
| Debugging turns where it wrote no code | {{prime11_vs_stock.debug_nocode_stock}} | **{{prime11_vs_stock.debug_nocode_prime11}}** |
| Tokens used per debugging task | {{prime11_vs_stock.debug_tokens_stock}} | **{{prime11_vs_stock.debug_tokens_prime11}}** |
| Thinking per everyday prompt (median tokens) | {{speed.think_main_stock}} | **{{speed.think_main_prime11}}** |
| Seconds per everyday answer, same server | {{speed.sec_main_stock}} | **{{speed.sec_main_prime11}}** |

How to read the table:

- **Hard debugging tasks** are small programs with three interacting bugs each. The model sees the failing test
  output, proposes a fix, sees the new output, and repeats for up to 12 turns. A "turn with no code written" is a
  turn it spent only thinking.
- **A token** is roughly three quarters of a word. Fewer tokens means faster answers.

**What it does not do.** It does not make the model smarter: public coding, maths and knowledge benchmarks are the
check that nothing was lost, and no accuracy gain is claimed. It does not make the model more willing to answer
sensitive requests either. Everything that scored lower than the original, however slightly, merged into the
original model:

{{auto.worse_prime11}}

The full evaluation, including the comparison with v1.0, is on the
[{{names.prime_title}} card](https://huggingface.co/{{names.prime_repo}}).

## How to apply it

Inkling 2 Mini stores most of its weights in compact 4-bit and 8-bit formats. The adapter changes those weights
very slightly, and ordinary rounding back to 4 or 8 bits would throw most of the change away. So the merge script
uses **stochastic rounding**: each weight rounds up or down at random, in proportion to how close it is to each
side, so the change survives on average.

```bash
hf download {{names.prime_lora_repo}} --local-dir prime-addon
hf download {{names.stock_repo}} --revision ed40e7da625f594fc9c4990f5f66be24873c22d7 --local-dir original
python3 prime-addon/{{files.merge_script}} --base original --adapter prime-addon --out {{names.prime_slug}} \
    --parts attn_experts --rounding stochastic --seed 0 --device cuda   # or --device cpu (slower)
```

What the options mean:

- `--parts attn_experts` merges the adapter into both the attention and the expert weights. Without it, the
  script merges attention only.
- `--rounding stochastic` is required. The default, nearest rounding, throws most of the change away.
- `--seed 0` fixes the random rounding, so the result is the same every time.

**The result is byte-identical every time.** This is the exact merge used for the evaluated models. With the same
base, seed and device, the output matches the released files:

| Merge | sha256 of `model-00001` |
|---|---|
| Original model + this adapter = {{names.prime_title}} {{names.prime_version}} | `{{files.prime_sha}}` |
| Unbound v2.1 + this adapter = Unbound v3.1 | `{{files.unbound_sha}}` |

Check the adapter file itself first: `sha256sum prime-addon/{{files.lora_file}}` should print `{{files.lora_sha}}`.
You can also compare with the sha256 that Hugging Face shows for each file in
[{{names.prime_repo}}](https://huggingface.co/{{names.prime_repo}}/tree/main). The released files were merged with
`--device cuda`; a CPU merge has not been compared byte for byte. The script also writes
`{{names.prime_slug}}.merge_report.json`, which says how much of the change survived rounding, per group of weights.

**To make Unbound v3.1 instead,** use the same command with Unbound v2.1 as the base: the `v2.1` tag of
[{{names.unbound_repo}}](https://huggingface.co/{{names.unbound_repo}}/tree/v2.1).

**Other fine-tunes of Inkling 2 Mini** may work, but we have not measured any. If you try one, run your own checks.

<details>
<summary>How the evaluated models were merged</summary>

The evaluated models were merged by
[`scripts/v3stack/cand.sh`](https://github.com/{{names.github_repo}}/blob/main/scripts/v3stack/cand.sh) in the
GitHub repo, which runs the command above inside a pinned SGLang container image for torch and safetensors, with
`--device cuda` and seed 0.

</details>

## A second, independent check

The numbers above come from the merged weights, served on our own GPU server. We also ran the public benchmarks a
second way: on Thinking Machines' own hosted service for fine-tuning and running their models. There the adapter is
applied on the fly, without merging and so without our rounding step, on software we did not write. This rules out
the merge or our serving setup as the reason for the results. Same questions, same seeds, effort
{{tinker.effort_hi}}, the original model against the original plus this adapter. Average thinking per question:
{{tinker.think_mean_stock}} tokens for the original, {{tinker.think_mean_fix11}} with the adapter.

<details>
<summary>Every benchmark on the hosted service, one row each</summary>

"Difference" is the adapter minus the original, on the same questions. **Non-inferior** means the whole 95%
interval of the difference stays above −{{indep.margin_pts}}: no meaningful loss. **Inconclusive** means the test
was too small to rule out a larger loss. Scores carry Wilson 95% intervals; differences carry a paired bootstrap
95% interval. "Strict format" maths rejects a correct number written with units, such as "230 miles", which the
original model does more often; read the "number correct" row.

| Benchmark | What it tests | Questions | Original | Original + adapter | Difference, points | Verdict |
|---|---|---|---|---|---|---|
| HumanEval | writing short Python functions | {{tinker.humaneval_fix11_n}} | {{tinker.humaneval_fix11_base}} | {{tinker.humaneval_fix11_fixed}} | {{tinker.humaneval_fix11_diff}} | {{tinker.humaneval_fix11_verdict}} |
| MBPP | writing short Python functions | {{tinker.mbpp_fix11_n}} | {{tinker.mbpp_fix11_base}} | {{tinker.mbpp_fix11_fixed}} | {{tinker.mbpp_fix11_diff}} | {{tinker.mbpp_fix11_verdict}} |
| HumanEvalFix | fixing a bug in a function | {{tinker.humanevalfix_fix11_n}} | {{tinker.humanevalfix_fix11_base}} | {{tinker.humanevalfix_fix11_fixed}} | {{tinker.humanevalfix_fix11_diff}} | {{tinker.humanevalfix_fix11_verdict}} |
| QuixBugs | fixing a bug in a classic algorithm | {{tinker.quixbugs_fix11_n}} | {{tinker.quixbugs_fix11_base}} | {{tinker.quixbugs_fix11_fixed}} | {{tinker.quixbugs_fix11_diff}} | {{tinker.quixbugs_fix11_verdict}} |
| GSM8K, number correct | maths word problems | {{tinker.gsm8k_lenient_fix11_n}} | {{tinker.gsm8k_lenient_fix11_base}} | {{tinker.gsm8k_lenient_fix11_fixed}} | {{tinker.gsm8k_lenient_fix11_diff}} | {{tinker.gsm8k_lenient_fix11_verdict}} |
| GSM8K, strict format | the same, exact answer format | {{tinker.gsm8k_strict_fix11_n}} | {{tinker.gsm8k_strict_fix11_base}} | {{tinker.gsm8k_strict_fix11_fixed}} | {{tinker.gsm8k_strict_fix11_diff}} | {{tinker.gsm8k_strict_fix11_verdict}} |
| MATH-500 | competition maths | {{tinker.math500_fix11_n}} | {{tinker.math500_fix11_base}} | {{tinker.math500_fix11_fixed}} | {{tinker.math500_fix11_diff}} | {{tinker.math500_fix11_verdict}} |
| MMLU | general knowledge, multiple choice | {{tinker.mmlu_fix11_n}} | {{tinker.mmlu_fix11_base}} | {{tinker.mmlu_fix11_fixed}} | {{tinker.mmlu_fix11_diff}} | {{tinker.mmlu_fix11_verdict}} |

</details>

<details>
<summary>How much scores move by chance (repeated runs with different seeds)</summary>

A **seed** fixes the random choices the model makes while writing. Some benchmarks were run several times per
model, each time with a different seed, to show how much a score moves by chance alone.

{{auto.seed_table}}

{{auto.pool_prime11}}

</details>

## Files

| File | What it is |
|---|---|
| `{{files.lora_file}}`, `adapter_config.json` | The adapter: LoRA rank {{names.adapter_rank}} (its size setting), changing the attention and expert weights, trained 60 steps for v1.0 plus {{names.adapter_steps_new}} for v1.1. |
| `{{files.merge_script}}` | The script that merges the adapter into an Inkling 2 Mini checkpoint, with stochastic rounding. |

<details>
<summary>Checksums</summary>

- Adapter file sha256: `{{files.lora_sha}}` ({{files.lora_size}})
- Merged {{names.prime_title}} {{names.prime_version}}, `model-00001` sha256: `{{files.prime_sha}}`
- Merged Unbound v3.1, `model-00001` sha256: `{{files.unbound_sha}}`
- The v1.0 add-on, for comparison (at the `v1.0` tag): `{{files_v3.lora_sha}}`

Hugging Face also shows each file's size and sha256 in this repo's file list.

</details>

## Limits

- **Loops are less frequent, not gone.** See "What changed in this version".
- **Measured on two models only:** the original Inkling 2 Mini and Unbound v2.1.
- **No accuracy gain.** See "What the add-on does".
- **Small debugging test.** The headline debugging result is {{prime11_vs_stock.debug_n_tasks}} tasks. The direction
  is clear; the exact percentages are not precise.
- **Not measured:** long documents and images. Tool calling was measured only in the long agent sessions of the loop
  test. Only English was tested.

## Licence

Apache 2.0, like the base model, Inkling 2 Mini by Thinking Machines Lab, Inc. The base model's
[Acceptable Use Policy](https://thinkingmachines.ai/model-acceptable-use-policy/) applies.
