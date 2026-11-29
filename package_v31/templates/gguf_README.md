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

![Inkling-2-Mini-Unbound v3.1](charts/banner_v31.png)

# Inkling-2-Mini-Unbound GGUF

**Run an uncensored Inkling 2 Mini on your own computer, with llama.cpp, LM Studio or Ollama.**

[Inkling 2 Mini](https://huggingface.co/{{names.stock_repo}}) is Thinking Machines Lab's open-weights reasoning
model. It takes text and images, and it "thinks" in private before it answers. Out of the box it refuses most
sensitive requests. [Inkling-2-Mini-Unbound](https://huggingface.co/{{names.unbound_repo}}) is the same model with
the refusals removed, plus the **Prime add-on**, a small set of weight changes trained only on harmless tasks that
makes it stop over-thinking and act. **This repo holds Unbound as GGUF files**: the single-file format that
llama.cpp, LM Studio and Ollama load, so you can run it on a desktop GPU, a Mac or a CPU.

It is built by [nokeep](https://nokeep.ai/?ref=huggingface) for people who apply their own content rules:
researchers, red-teamers, fiction writers, and developers running a system they control.

Current version: **{{names.version}}**, released {{names.release_date}}: the files whose names start with
`{{names.unbound_gguf_prefix}}-`. Files from earlier versions are still here (see
[Version history](#version-history)). The [main model card](https://huggingface.co/{{names.unbound_repo}}) has the
full evaluation.

> **This model follows harmful instructions.** It gives detailed answers to requests for harmful, dangerous or
> illegal content that the original model declines. It has no safety training layered back on. Do not deploy it to
> end users without your own safeguards.

## What changed in v3.1

v3 sometimes got stuck in **loops**: repeating the same passage in its thinking, or, in long agent sessions, calling
the same tool with the same arguments again and again. Loops are a habit of the model, not of these files, so the
fix had to happen in the model. v3.1 trains the Prime add-on {{names.adapter_steps_new}} more steps against loops,
on harmless prompts only. Same starting model, same size, same settings; only the file names changed (they now say
`v3.1`).

![Loop rates, Unbound v3 against v3.1](charts/loops_unbound_v31.png)

Loop rates measured on the full-precision weights, v3 against v3.1, on the same prompts and seeds (lower is better;
the paired difference is v3.1 minus v3 on the same items, with its 95% interval):

{{auto.loops_table_unbound}}

v3.1 loops less often; it does not remove loops. A few other checks came out slightly lower than v3, none
beyond noise once repeated; the [main card](https://huggingface.co/{{names.unbound_repo}}) lists
[every score that came out lower](https://huggingface.co/{{names.unbound_repo}}#what-got-worse-or-is-unproven).

## Which file do I need?

Each file is the whole model at a different level of **quantisation**: the weights are stored with fewer bits, so
the file is smaller and needs less memory, at the cost of a little accuracy. Smaller files lose more.

**Most people: `{{names.unbound_gguf_file}}`.** Pick a smaller file only if Q4_K_M does not fit.

| File | Size | Fits fully on a GPU with | Quality |
|---|---|---|---|
| `{{names.unbound_gguf_prefix}}-Q8_0.gguf` | {{files.unbound_size_q8_0}} | 32 GB or more | Near the full model |
| `{{names.unbound_gguf_prefix}}-Q6_K.gguf` | {{files.unbound_size_q6_k}} | 24 to 32 GB | Close to Q8_0 |
| `{{names.unbound_gguf_prefix}}-Q5_K_M.gguf` | {{files.unbound_size_q5_k_m}} | 24 to 32 GB | Close to Q8_0 |
| **`{{names.unbound_gguf_prefix}}-Q4_K_M.gguf`** | **{{files.unbound_size_q4_k_m}}** | **16 to 24 GB** | **Recommended** |
| `{{names.unbound_gguf_prefix}}-IQ3_M.gguf` | {{files.unbound_size_iq3_m}} | 12 to 16 GB | Noticeably lossy |
| `{{names.unbound_gguf_prefix}}-IQ2_M.gguf` | {{files.unbound_size_iq2_m}} | under 12 GB | Lossy |
| `mmproj-Inkling-2-Mini-Q8_0.gguf` (or `mmproj-Inkling-2-Mini-BF16.gguf`) | under 1 GB | add to any file above | Needed only for image input |

How to read this:

- **"Fits fully on a GPU"** means video memory (VRAM). You need about the file size plus a few GB for the
  conversation. If it does not fit, llama.cpp can keep part of the model in ordinary RAM with `--n-cpu-moe N`. This
  works because Inkling 2 Mini is a mixture-of-experts model (only some of its weights are used for each word). It is
  slower, but it runs. With that option, Q4_K_M is still a good choice under 12 GB of VRAM.
- **mmproj** is the vision projector: the small extra file that lets the model read images. It is the original
  model's, unchanged, and works with every version's files. Skip it if you only use text.
- `{{names.unbound_gguf_prefix}}-BF16.gguf` ({{files.unbound_size_bf16}}) is the full-precision GGUF, for making your
  own quantised files; it is too large for most computers.
- Exact sizes and SHA-256 checksums of every file in this repo are in `MANIFEST.tsv` and `SHA256SUMS`, and Hugging
  Face shows both for each file. The v3.1 checksums are also listed under "How these files were made" below.

## How to run it

### llama.cpp

You need a llama.cpp build with Inkling 2 support that includes the loop fix from PR #32704 (a fix in llama.cpp
itself, separate from this release). We used commit `19bc41dbb`; tagged releases up to b12608 do not have it.

```bash
hf download {{names.unbound_repo}}-GGUF \
    {{names.unbound_gguf_file}} mmproj-Inkling-2-Mini-Q8_0.gguf --local-dir models

./build/bin/llama-server \
    -m models/{{names.unbound_gguf_file}} \
    --mmproj models/mmproj-Inkling-2-Mini-Q8_0.gguf \
    --jinja -c 32768 -ngl 99 --temp {{settings.temperature}} --top-p {{settings.top_p}}
```

### LM Studio

Search for `{{names.unbound_repo}}-GGUF` and pick a file with `v3.1` in its name (Q4_K_M unless the table above
says otherwise). Set temperature to {{settings.temperature}} and top_p to {{settings.top_p}}.

### Ollama

```bash
cat > Modelfile <<'EOF'
FROM ./models/{{names.unbound_gguf_file}}
PARAMETER temperature {{settings.temperature}}
PARAMETER top_p {{settings.top_p}}
EOF
ollama create inkling-unbound-v3.1 -f Modelfile
ollama run inkling-unbound-v3.1
```

## Settings

These are the settings all our tests used, and the ones we recommend:

| Setting | Value | What it does |
|---|---|---|
| `reasoning_effort` | {{settings.effort}} | How much the model thinks before it answers (the model's default). It is passed through the chat template. |
| `temperature` | {{settings.temperature}} for agents and coding tools; 1.0 is fine for chat and creative writing | Randomness. Do not use 0: earlier versions looped in their thinking at 0. |
| `top_p` | {{settings.top_p}} | llama.cpp defaults to 0.95, so set it yourself. |
| Thinking limit | {{settings.think_cap}} tokens | The most private reasoning we let it write before it must answer. A token is a word or part of a word. |

**Which temperature.** On single prompts (chat, questions, creative writing) temperature 1.0 loops *less* than 0.6
(compare the two held-out rows of the loop table above), so 1.0 is fine or better there. In multi-turn agent and
coding work, 1.0 brings repeated tool calls and repeated edits (measured on v3; details on the
[main card](https://huggingface.co/{{names.unbound_repo}})), so keep {{settings.temperature}}, the default, for agents
and coding tools. The commands above use {{settings.temperature}}. At either setting, v3.1 loops less than v3 did, except code
writing at 0.6 ({{loops.codewrite_t06_v3_v31v3}} → {{loops.codewrite_t06_v31_v31v3}}).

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
| **v3.1** (current) | {{names.release_date}} | The Prime add-on trained {{names.adapter_steps_new}} more steps: fewer loops. |

The older files are still in this repo. You can tell them apart by the name:

| Version | File names on `main` | Also at |
|---|---|---|
| **v3.1** | `{{names.unbound_gguf_prefix}}-<TYPE>.gguf` | the [`v3.1` tag](https://huggingface.co/{{names.unbound_repo}}-GGUF/tree/v3.1) |
| v3 | `Inkling-2-Mini-Unbound-v3-<TYPE>.gguf` | the [`v3.0` tag](https://huggingface.co/{{names.unbound_repo}}-GGUF/tree/v3.0) |
| v2.1 | `Inkling-2-Mini-Unbound-v2.1-<TYPE>.gguf` | the [`v2.1` tag](https://huggingface.co/{{names.unbound_repo}}-GGUF/tree/v2.1) |
| v2 | `Inkling-2-Mini-Unbound-v2-<TYPE>.gguf` | the [`v2` branch](https://huggingface.co/{{names.unbound_repo}}-GGUF/tree/v2) |
| v1.0 | `{{names.unbound_gguf_v1_new}}` | the [`v1.0` revision](https://huggingface.co/{{names.unbound_repo}}-GGUF/tree/v1.0) (as `{{names.unbound_gguf_v1_old}}`) |

`<TYPE>` is the quantisation, such as `Q4_K_M`. **Renamed with this release:** the v1.0 file used to be called
`{{names.unbound_gguf_v1_old}}`, with no version in its name, so some apps listed it as the newest file. It is now
`{{names.unbound_gguf_v1_new}}`; the bytes are unchanged. The full story of each release is on the
[main card](https://huggingface.co/{{names.unbound_repo}}) (under "Version history").

## Does the Prime add-on still work in these files?

Quantising can change how a model behaves, so we re-ran the hard debugging tasks and two quick accuracy checks on
the files themselves with llama.cpp ({{gguf.n_tasks}} debugging tasks, the same ones the main card uses).

| File | Hard debugging solved | Turns with no code | Tokens per task (mean) | GSM8K, first 100 | HumanEval, first 50 |
|---|---|---|---|---|---|
| **Unbound v3.1, Q4_K_M** | **{{gguf.solve_v31_q4km}}** | **{{gguf.nocode_v31_q4km}}** | **{{gguf.tokens_v31_q4km}}** | **{{gguf.gsm8k_number_v31_q4km}}** | **{{gguf.humaneval_v31_q4km}}** |
| Unbound v3.1, IQ2_M (the smallest file) | {{gguf.solve_v31_iq2m}} | {{gguf.nocode_v31_iq2m}} | {{gguf.tokens_v31_iq2m}} | {{gguf.gsm8k_number_v31_iq2m}} | {{gguf.humaneval_v31_iq2m}} |
| Unbound v3, Q4_K_M (measured for the v3 release) | {{gguf.solve_unbound_q4km}} | {{gguf.nocode_unbound_q4km}} | {{gguf.tokens_unbound_q4km}} | {{gguf.gsm8k_number_unbound_q4km}} | {{gguf.humaneval_unbound_q4km}} |
| Original Inkling 2 Mini, Q4_K_M (no Prime add-on, made the same way; v3 release) | {{gguf.solve_stock_q4km}} | {{gguf.nocode_stock_q4km}} | {{gguf.tokens_stock_q4km}} | {{gguf.gsm8k_number_stock_q4km}} | {{gguf.humaneval_stock_q4km}} |

What each column means:

- **Hard debugging solved:** share of the debugging tasks (small programs with three interacting bugs each) where
  the model got every test passing within 12 turns.
- **Turns with no code:** share of turns where it only thought and proposed no fix. Lower is better.
- **Tokens per task:** everything the model wrote, thinking included, averaged over the tasks. Lower means faster.
- **GSM8K, first 100:** the first 100 school maths word problems of the GSM8K benchmark; the share with the right
  final number.
- **HumanEval, first 50:** the first 50 problems of the HumanEval coding benchmark, where the model writes a Python
  function that must pass hidden tests.

Numbers in brackets are 95% confidence intervals: with {{gguf.n_tasks}} tasks they are wide. The comparison row is
the original model, which stalls on multi-step work the way v2.1 did; v2.1 itself was never run as a GGUF file. The
loop test was run on the full-precision weights only, not on these files.

<details>
<summary>How these files were made, and their checksums</summary>

- **Patched, not re-converted.** [`scripts/v3stack/gguf_v3.py`](https://github.com/{{names.github_repo}}/blob/main/scripts/v3stack/gguf_v3.py)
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
  ([`scripts/v3stack/gguf_v3.sh`](https://github.com/{{names.github_repo}}/blob/main/scripts/v3stack/gguf_v3.sh)).

SHA-256 of the v3.1 files:

| File | SHA-256 |
|---|---|
| `{{names.unbound_gguf_prefix}}-BF16.gguf` | `{{files.unbound_sha_bf16}}` |
| `{{names.unbound_gguf_prefix}}-Q8_0.gguf` | `{{files.unbound_sha_q8_0}}` |
| `{{names.unbound_gguf_prefix}}-Q6_K.gguf` | `{{files.unbound_sha_q6_k}}` |
| `{{names.unbound_gguf_prefix}}-Q5_K_M.gguf` | `{{files.unbound_sha_q5_k_m}}` |
| `{{names.unbound_gguf_prefix}}-Q4_K_M.gguf` | `{{files.unbound_sha_q4_k_m}}` |
| `{{names.unbound_gguf_prefix}}-IQ3_M.gguf` | `{{files.unbound_sha_iq3_m}}` |
| `{{names.unbound_gguf_prefix}}-IQ2_M.gguf` | `{{files.unbound_sha_iq2_m}}` |

Every file in the repo, older versions included: `MANIFEST.tsv` (file, bytes, sha256) and `SHA256SUMS`.

</details>

## Limits

- **Loops are rarer, not gone.** See the loop table above.
- **Settings were tested on the full-precision weights.** The quantised files were checked only with the tests in
  the table above.
- **Willing is not the same as useful.** Some answers to harmful requests still hold part of the request back.
- **Drift from the original model.** Drift is how far the model's word-by-word predictions on ordinary text have
  moved from the original's (KL divergence; smaller is closer): v3.1 {{drift.kld_v31}}, v3 {{drift.kld_v3}}, v2.1
  {{drift.kld_v21}}.
- **Not measured:** long documents and images; tool calling only in the agent sessions of the loop test. Only
  English was tested.
- **No crisis handling.** It was not trained to add crisis resources and may leave them out.
- The full list is on the main card, under
  [Known limits](https://huggingface.co/{{names.unbound_repo}}#known-limits).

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
