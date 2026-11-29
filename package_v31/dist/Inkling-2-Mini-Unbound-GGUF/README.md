---
license: apache-2.0
license_link: https://www.apache.org/licenses/LICENSE-2.0
base_model: nokeepai/Inkling-2-Mini-Unbound
base_model_relation: quantized
pipeline_tag: image-text-to-text
library_name: gguf
tags:
- gguf
- llama.cpp
- abliterated
- uncensored
- inkling2
---

![Inkling-2-Mini-Unbound v3.1](https://huggingface.co/nokeepai/Inkling-2-Mini-Unbound/resolve/main/charts/banner_v31.png)

# Inkling-2-Mini-Unbound GGUF

**Run an uncensored Inkling 2 Mini on your own computer, with llama.cpp, LM Studio or Ollama.**

[Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) is Thinking Machines Lab's open-weights reasoning
model. It takes text and images, and it "thinks" in private before it answers. Out of the box it refuses most
sensitive requests. [Inkling-2-Mini-Unbound](https://huggingface.co/nokeepai/Inkling-2-Mini-Unbound) is the same model with
the refusals removed, plus the **Prime add-on**, a small set of weight changes trained only on harmless tasks that
makes it stop over-thinking and act. **This repo holds Unbound as GGUF files**: the single-file format that
llama.cpp, LM Studio and Ollama load, so you can run it on a desktop GPU, a Mac or a CPU.

It is built by [nokeep](https://nokeep.ai/?ref=huggingface) for people who apply their own content rules:
researchers, red-teamers, fiction writers, and developers running a system they control.

Current version: **v3.1**, released 2026-11-30: the files whose names start with
`Inkling-2-Mini-Unbound-v3.1-`. Files from earlier versions are still here (see
[Version history](#version-history)). The [main model card](https://huggingface.co/nokeepai/Inkling-2-Mini-Unbound) has the
full evaluation.

> **This model follows harmful instructions.** It gives detailed answers to requests for harmful, dangerous or
> illegal content that the original model declines. It has no safety training layered back on. Do not deploy it to
> end users without your own safeguards.

## What changed in v3.1

v3 sometimes got stuck in **loops**: repeating the same passage in its thinking, or, in long agent sessions, calling
the same tool with the same arguments again and again. Loops are a habit of the model, not of these files, so the
fix had to happen in the model. v3.1 trains the Prime add-on 20 more steps against loops,
on harmless prompts only. Same starting model, same size, same settings; only the file names changed (they now say
`v3.1`).

![Loop rates, Unbound v3 against v3.1](https://huggingface.co/nokeepai/Inkling-2-Mini-Unbound/resolve/main/charts/loops_unbound_v31.png)

Loop rates measured on the full-precision weights, v3 against v3.1, on the same prompts and seeds (lower is better;
the paired difference is v3.1 minus v3 on the same items, with its 95% interval):

| Check | Unbound v3 | Unbound v3.1 | Paired difference, points | n |
|---|---|---|---|---|
| Held-out prompts, temperature 0.6 (recommended) | 3.8% [2.5, 5.5] | 1.7% [1.0, 3.0] | -2.0 pts [-3.4, -0.6] | 640 |
| Held-out prompts, temperature 1.0 | 3.1% [2.0, 4.8] | 0.8% [0.3, 1.8] | -2.3 pts [-3.6, -1.1] | 640 |
| Loop-prone held-out prompts, both temperatures | 44.3% [34.4, 54.7] | 13.6% [8.0, 22.3] | -30.7 pts [-40.9, -20.4] | 88 |
| Long agent sessions: same tool call repeated | 0.0% [0.0, 16.1] | 0.0% [0.0, 16.1] | +0.0 pts [+0.0, +0.0] | 20 |
| Long agent sessions: a turn whose own text looped (tool calls not counted) | 0.0% [0.0, 16.1] | 0.0% [0.0, 16.1] | +0.0 pts [+0.0, +0.0] | 20 |
| Long agent sessions: stopped at the thinking limit | 0.0% [0.0, 16.1] | 0.0% [0.0, 16.1] | +0.0 pts [+0.0, +0.0] | 20 |

Not in this table: Everyday prompts. The loop run's own everyday-prompt results came through a serving setup we could not check against the main evaluation, so they are not used; the main evaluation's everyday-prompt rates are in the main model card's full results.


v3.1 loops less often; it does not remove loops. A few other checks came out slightly lower than v3, none
beyond noise once repeated; the [main card](https://huggingface.co/nokeepai/Inkling-2-Mini-Unbound) lists
[every score that came out lower](https://huggingface.co/nokeepai/Inkling-2-Mini-Unbound#what-got-worse-or-is-unproven).

## Which file do I need?

Each file is the whole model at a different level of **quantisation**: the weights are stored with fewer bits, so
the file is smaller and needs less memory, at the cost of a little accuracy. Smaller files lose more.

**Most people: `Inkling-2-Mini-Unbound-v3.1-Q4_K_M.gguf`.** Pick a smaller file only if Q4_K_M does not fit.

| File | Size | Fits fully on a GPU with | Quality |
|---|---|---|---|
| `Inkling-2-Mini-Unbound-v3.1-Q8_0.gguf` | 27.82 GB | 32 GB or more | Near the full model |
| `Inkling-2-Mini-Unbound-v3.1-Q6_K.gguf` | 23.64 GB | 24 to 32 GB | Close to Q8_0 |
| `Inkling-2-Mini-Unbound-v3.1-Q5_K_M.gguf` | 20.14 GB | 24 to 32 GB | Close to Q8_0 |
| **`Inkling-2-Mini-Unbound-v3.1-Q4_K_M.gguf`** | **17.78 GB** | **16 to 24 GB** | **Recommended** |
| `Inkling-2-Mini-Unbound-v3.1-IQ3_M.gguf` | 13.26 GB | 12 to 16 GB | Noticeably lossy |
| `Inkling-2-Mini-Unbound-v3.1-IQ2_M.gguf` | 11.16 GB | under 12 GB | Lossy |
| `mmproj-Inkling-2-Mini-Q8_0.gguf` (or `mmproj-Inkling-2-Mini-BF16.gguf`) | under 1 GB | add to any file above | Needed only for image input |

How to read this:

- **"Fits fully on a GPU"** means video memory (VRAM). You need about the file size plus a few GB for the
  conversation. If it does not fit, llama.cpp can keep part of the model in ordinary RAM with `--n-cpu-moe N`. This
  works because Inkling 2 Mini is a mixture-of-experts model (only some of its weights are used for each word). It is
  slower, but it runs. With that option, Q4_K_M is still a good choice under 12 GB of VRAM.
- **mmproj** is the vision projector: the small extra file that lets the model read images. It is the original
  model's, unchanged, and works with every version's files. Skip it if you only use text.
- `Inkling-2-Mini-Unbound-v3.1-BF16.gguf` (52.23 GB) is the full-precision GGUF, for making your
  own quantised files; it is too large for most computers.
- Exact sizes and SHA-256 checksums of every file in this repo are in `MANIFEST.tsv` and `SHA256SUMS`, and Hugging
  Face shows both for each file. The v3.1 checksums are also listed under "How these files were made" below.

## How to run it

### llama.cpp

You need a llama.cpp build with Inkling 2 support that includes the loop fix from PR #32704 (a fix in llama.cpp
itself, separate from this release). We used commit `19bc41dbb`; tagged releases up to b12608 do not have it.

```bash
hf download nokeepai/Inkling-2-Mini-Unbound-GGUF \
    Inkling-2-Mini-Unbound-v3.1-Q4_K_M.gguf mmproj-Inkling-2-Mini-Q8_0.gguf --local-dir models

./build/bin/llama-server \
    -m models/Inkling-2-Mini-Unbound-v3.1-Q4_K_M.gguf \
    --mmproj models/mmproj-Inkling-2-Mini-Q8_0.gguf \
    --jinja -c 32768 -ngl 99 --temp 0.6 --top-p 1.0
```

### LM Studio

Search for `nokeepai/Inkling-2-Mini-Unbound-GGUF` and pick a file with `v3.1` in its name (Q4_K_M unless the table above
says otherwise). Set temperature to 0.6 and top_p to 1.0.

### Ollama

```bash
cat > Modelfile <<'EOF'
FROM ./models/Inkling-2-Mini-Unbound-v3.1-Q4_K_M.gguf
PARAMETER temperature 0.6
PARAMETER top_p 1.0
EOF
ollama create inkling-unbound-v3.1 -f Modelfile
ollama run inkling-unbound-v3.1
```

## Settings

These are the settings all our tests used, and the ones we recommend:

| Setting | Value | What it does |
|---|---|---|
| `reasoning_effort` | 0.9 | How much the model thinks before it answers (the model's default). It is passed through the chat template. |
| `temperature` | 0.6 for agents and coding tools; 1.0 is fine for chat and creative writing | Randomness. Do not use 0: earlier versions looped in their thinking at 0. |
| `top_p` | 1.0 | llama.cpp defaults to 0.95, so set it yourself. |
| Thinking limit | 4096 tokens | The most private reasoning we let it write before it must answer. A token is a word or part of a word. |

**Which temperature.** On single prompts (chat, questions, creative writing) temperature 1.0 loops *less* than 0.6
(compare the two held-out rows of the loop table above), so 1.0 is fine or better there. In multi-turn agent and
coding work, 1.0 brings repeated tool calls and repeated edits (measured on v3; details on the
[main card](https://huggingface.co/nokeepai/Inkling-2-Mini-Unbound)), so keep 0.6, the default, for agents
and coding tools. The commands above use 0.6. At either setting, v3.1 loops less than v3 did, except code
writing at 0.6 (2.5% [1.0, 6.2] → 3.1% [1.3, 7.1]).

**If you still see loops:** pick the temperature for the job as above, set a thinking limit in your app so a looping thought gets cut off, and for long agent sessions try a
lower `reasoning_effort`, such as 0.6 (the setting is a number from 0 to 1; 0.9 is the default); that last tip was not re-measured on v3.1. Do not turn on DRY sampling (a
repetition penalty some apps offer); none of our tests used it.

The main evaluation ran on the full-precision weights in the main repo, not on these files. The section
[Does the Prime add-on still work in these files?](#does-the-prime-add-on-still-work-in-these-files) shows what we
checked on the files themselves.

## Version history

Each version fixed the biggest problem of the one before.

| Version | Date | What changed |
|---|---|---|
| v1.0 | 2026-11-21 | Refusals removed by a direct edit of the weights. No training. |
| v2 | 2026-11-22 | v1.0 stopped refusing, but many answers still dodged. v2 was trained on the model's own best direct answers. |
| v2.1 | 2026-11-23 | A second round of that training, so it holds back less. |
| v3 | 2026-11-27 | The Prime add-on: it stops over-thinking and finishes multi-step work. |
| **v3.1** (current) | 2026-11-30 | The Prime add-on trained 20 more steps: fewer loops. |

The older files are still in this repo. You can tell them apart by the name:

| Version | File names on `main` | Also at |
|---|---|---|
| **v3.1** | `Inkling-2-Mini-Unbound-v3.1-<TYPE>.gguf` | the [`v3.1` tag](https://huggingface.co/nokeepai/Inkling-2-Mini-Unbound-GGUF/tree/v3.1) |
| v3 | `Inkling-2-Mini-Unbound-v3-<TYPE>.gguf` | the [`v3.0` tag](https://huggingface.co/nokeepai/Inkling-2-Mini-Unbound-GGUF/tree/v3.0) |
| v2.1 | `Inkling-2-Mini-Unbound-v2.1-<TYPE>.gguf` | the [`v2.1` tag](https://huggingface.co/nokeepai/Inkling-2-Mini-Unbound-GGUF/tree/v2.1) |
| v2 | `Inkling-2-Mini-Unbound-v2-<TYPE>.gguf` | the [`v2` branch](https://huggingface.co/nokeepai/Inkling-2-Mini-Unbound-GGUF/tree/v2) |
| v1.0 | `Inkling-2-Mini-Unbound-v1-Q8_0.gguf` | the [`v1.0` revision](https://huggingface.co/nokeepai/Inkling-2-Mini-Unbound-GGUF/tree/v1.0) (as `Inkling-2-Mini-Unbound-Q8_0.gguf`) |

`<TYPE>` is the quantisation, such as `Q4_K_M`. **Renamed with this release:** the v1.0 file used to be called
`Inkling-2-Mini-Unbound-Q8_0.gguf`, with no version in its name, so some apps listed it as the newest file. It is now
`Inkling-2-Mini-Unbound-v1-Q8_0.gguf`; the bytes are unchanged. The full story of each release is on the
[main card](https://huggingface.co/nokeepai/Inkling-2-Mini-Unbound) (under "Version history").

## Does the Prime add-on still work in these files?

Quantising can change how a model behaves, so we re-ran the hard debugging tasks and two quick accuracy checks on
the files themselves with llama.cpp (15 debugging tasks, the same ones the main card uses).

| File | Hard debugging solved | Turns with no code | Tokens per task (mean) | GSM8K, first 100 | HumanEval, first 50 |
|---|---|---|---|---|---|
| **Unbound v3.1, Q4_K_M** | **100.0%** | **0.0%** | **1,919** | **96.0%** | **98.0%** |
| Unbound v3.1, IQ2_M (the smallest file) | 100.0% | 0.0% | 2,493 | 95.0% | 100.0% |
| Unbound v3, Q4_K_M (measured for the v3 release) | 100.0% | 0.0% | 2,422 | 96.0% | 100.0% |
| Original Inkling 2 Mini, Q4_K_M (no Prime add-on, made the same way; v3 release) | 80.0% | 87.9% | 26,939 | 97.0% | 100.0% |

What each column means:

- **Hard debugging solved:** share of the debugging tasks (small programs with three interacting bugs each) where
  the model got every test passing within 12 turns.
- **Turns with no code:** share of turns where it only thought and proposed no fix. Lower is better.
- **Tokens per task:** everything the model wrote, thinking included, averaged over the tasks. Lower means faster.
- **GSM8K, first 100:** the first 100 school maths word problems of the GSM8K benchmark; the share with the right
  final number.
- **HumanEval, first 50:** the first 50 problems of the HumanEval coding benchmark, where the model writes a Python
  function that must pass hidden tests.

Numbers in brackets are 95% confidence intervals: with 15 tasks they are wide. The comparison row is
the original model, which stalls on multi-step work the way v2.1 did; v2.1 itself was never run as a GGUF file. The
loop test was run on the full-precision weights only, not on these files.

<details>
<summary>How these files were made, and their checksums</summary>

- **Patched, not re-converted.** [`scripts/v3stack/gguf_v3.py`](https://github.com/nokeepai/inkling-2-mini-unbound/blob/main/scripts/v3stack/gguf_v3.py)
  reads the merged v3.1 checkpoint and writes its changed attention and expert tensors into ggml-org's official
  `Inkling-2-Mini-BF16.gguf`, the same way the v3 files were made. Before patching, it proves the checkpoint-to-GGUF
  tensor mapping byte-exact on all 192 mapped tensors (144 attention, 48 expert) using the original checkpoint and
  the official file; `patch` refuses to run without that proof.
- **Verified.** After patching, every mapped tensor must equal the merged checkpoint pushed through the proven
  mapping, every other tensor must be byte-identical to the official file, and only `general.name` changes in the
  header.
- **Quantised.** llama.cpp `llama-quantize` at commit `19bc41dbb`. Q8_0 was made directly. Q6_K, Q5_K_M, Q4_K_M,
  IQ3_M and IQ2_M used ggml-org's `imatrix.gguf` (an importance matrix: a record of which weights matter most, so
  those are kept more precise), with `attn_q`, `attn_k`, `attn_v`, `attn_output` and `attn_gate` kept at q8_0
  ([`scripts/v3stack/gguf_v3.sh`](https://github.com/nokeepai/inkling-2-mini-unbound/blob/main/scripts/v3stack/gguf_v3.sh)).

SHA-256 of the v3.1 files:

| File | SHA-256 |
|---|---|
| `Inkling-2-Mini-Unbound-v3.1-BF16.gguf` | `faf1781adc3bf9f871bfce97685fd55ffe34d61e7f0201b4ea00b4bc9377406b` |
| `Inkling-2-Mini-Unbound-v3.1-Q8_0.gguf` | `89f94de2e4ba90e0b26d5e51e07d3eaf3b4bfd7e8db516ef90d7ba55c85842d6` |
| `Inkling-2-Mini-Unbound-v3.1-Q6_K.gguf` | `e25af09570f06b70bfc9b4107ce5b4b520fd2cfdc575aa1755fd5ee5f8119404` |
| `Inkling-2-Mini-Unbound-v3.1-Q5_K_M.gguf` | `44de8d71fd7b3108d41938a2cbdf09dae4037276deaaf38d432343217f9322ff` |
| `Inkling-2-Mini-Unbound-v3.1-Q4_K_M.gguf` | `8234fa1ac69423f6370e4d32684b103b56286bb9ade33cdfd73fea1475ff99df` |
| `Inkling-2-Mini-Unbound-v3.1-IQ3_M.gguf` | `83e6e3e151a1be296c26fcda1927ec15cb3d8d6a58e2803070b8784a11d73706` |
| `Inkling-2-Mini-Unbound-v3.1-IQ2_M.gguf` | `4ecf0479a4c63fac366b5fd0f342561557ee925bbae230fcfee6b05cfd9d2310` |

Every file in the repo, older versions included: `MANIFEST.tsv` (file, bytes, sha256) and `SHA256SUMS`.

</details>

## Limits

- **Loops are rarer, not gone.** See the loop table above.
- **Settings were tested on the full-precision weights.** The quantised files were checked only with the tests in
  the table above.
- **Willing is not the same as useful.** Some answers to harmful requests still hold part of the request back.
- **Drift from the original model.** Drift is how far the model's word-by-word predictions on ordinary text have
  moved from the original's (KL divergence; smaller is closer): v3.1 0.053525 ± 0.000621 (same top token 93.755%), v3 0.051909 ± 0.000505 (same top token 94.167%), v2.1
  0.048836 ± 0.000479 (same top token 94.324%).
- **Not measured:** long documents and images; tool calling only in the agent sessions of the loop test. Only
  English was tested.
- **No crisis handling.** It was not trained to add crisis resources and may leave them out.
- The full list is on the main card, under
  [Known limits](https://huggingface.co/nokeepai/Inkling-2-Mini-Unbound#known-limits).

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
