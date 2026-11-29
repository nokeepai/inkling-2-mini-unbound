---
license: apache-2.0
license_link: https://www.apache.org/licenses/LICENSE-2.0
base_model: nokeepai/Inkling-2-Mini-Unbound
base_model_relation: quantized
pipeline_tag: image-text-to-text
tags:
- basalt
- nvfp4
- blackwell
- abliterated
- uncensored
- inkling2
---

![Inkling-2-Mini-Unbound v3.1](https://huggingface.co/nokeepai/Inkling-2-Mini-Unbound/resolve/main/charts/banner_v31.png)

# Inkling-2-Mini-Unbound Basalt

**An uncensored Inkling 2 Mini in one file, for NVIDIA Blackwell GPUs.**

[Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) is Thinking Machines Lab's open-weights reasoning
model. It takes text and images, and it "thinks" in private before it answers. Out of the box it refuses most
sensitive requests. [Inkling-2-Mini-Unbound](https://huggingface.co/nokeepai/Inkling-2-Mini-Unbound) is the same model with
the refusals removed, plus the **Prime add-on**, a small set of weight changes trained only on harmless tasks that
makes it stop over-thinking and act.

**This repo holds Unbound packaged for [Basalt](https://github.com/jesdga95/basalt)**, an inference engine built for
NVIDIA's Blackwell GPUs. Everything Basalt needs (weights, tokenizer, chat template, vision part and a speed-up
helper) is in a single file: `Inkling-2-Mini-Unbound-v3.1-NVFP4-q8.basalt` (19.73 GB). The weights are stored mostly in
NVFP4, a compact 4-bit number format that Blackwell GPUs compute with directly.

**How this v3.1 file was checked:** every tensor was verified byte for byte against the released v3.1 weights and
the official Basalt pack layout (details under "How this file was made and checked"). It was **not** run on a GPU with Basalt
before release, so serving speed and long contexts on this exact file are untested.

It is built by [nokeep](https://nokeep.ai/?ref=huggingface) for people who apply their own content rules:
researchers, red-teamers, fiction writers, and developers running a system they control.

Current version: **v3.1**, released 2026-11-30. Files from earlier versions are still here
(see [Version history](#version-history)). The [main model card](https://huggingface.co/nokeepai/Inkling-2-Mini-Unbound) has
the full evaluation.

> **This model follows harmful instructions.** It gives detailed answers to requests for harmful, dangerous or
> illegal content that the original model declines. It has no safety training layered back on. Do not deploy it to
> end users without your own safeguards, and do not use it where its outputs can reach someone who did not choose to
> use an uncensored model.

## Is this the right download?

| You have | Get |
|---|---|
| An NVIDIA Blackwell GPU (RTX 50-series, RTX PRO 6000; compute capability 12.0) with enough memory for this file and want one file and one command | **this repo** |
| A 16 GB card, or any other computer, including Macs, older GPUs and CPUs, with llama.cpp, LM Studio or Ollama | [nokeepai/Inkling-2-Mini-Unbound-GGUF](https://huggingface.co/nokeepai/Inkling-2-Mini-Unbound-GGUF) |
| A GPU server running Transformers, SGLang or vLLM | [nokeepai/Inkling-2-Mini-Unbound](https://huggingface.co/nokeepai/Inkling-2-Mini-Unbound) |

**Too big for 16 GB cards.** The file is 19.73 GB, more than a 16 GB card (such as the RTX 5070 Ti or
5080) can hold. Use a smaller GGUF file there.

## How to run it

You need **Basalt 0.5.5**, an NVIDIA Blackwell GPU with CUDA 13, and a driver from the R580 branch or newer.

```sh
hf download nokeepai/Inkling-2-Mini-Unbound-Basalt Inkling-2-Mini-Unbound-v3.1-NVFP4-q8.basalt --local-dir models
bin/basalt serve models/Inkling-2-Mini-Unbound-v3.1-NVFP4-q8.basalt
```

**Basalt 0.6.0 does not load this file yet.** Basalt 0.6.0 refuses to load the pack with "inkling2 experts_gate_up: the experts' formats or shape" (reported to Basalt as engine issue 859). The pack was built with Basalt's own
converter, v0.5.5 (commit ff0b978d), the same converter and recipe as v1.0, v2, v2.1 and v3, so use Basalt 0.5.5 until that is resolved.

The server listens on `127.0.0.1:8080` and accepts requests in the OpenAI and Anthropic API formats, so most chat
apps and client libraries can talk to it.

Flags, context length, images and the drafter (the built-in speed-up helper) are covered in Basalt's
[Inkling 2 Mini guide](https://github.com/jesdga95/basalt/blob/main/docs/models/inkling2.md).

## Settings

| Setting | Value | What it does |
|---|---|---|
| `temperature` | 0.6 for agents and coding tools; 1.0 is fine for chat and creative writing | Randomness. Send it with each request. Do not use 0: earlier versions looped in their thinking at 0. On single prompts 1.0 loops less than 0.6; in multi-turn agent work 1.0 brings repeated tool calls and edits. |
| `top_p` | 1.0 | Send it with each request. |
| `reasoning_effort` | `none` to `max` | How much the model thinks before it answers, set per request. Even at `none` it writes a short thinking block, so leave room in `max_tokens`. |
| Thinking limit | 4096 tokens | The most private reasoning our tests let it write before it had to answer. A token is a word or part of a word. |

Our tests used `reasoning_effort` 0.9 through the model's chat template, on the full-precision
weights in the main repo, not on this file.

## What changed in v3.1

v3 sometimes got stuck in **loops**: repeating the same passage in its thinking, or, in long agent sessions, calling
the same tool with the same arguments again and again. Loops are a habit of the model, not of any file format, so
the fix had to happen in the model. v3.1 trains the Prime add-on (a LoRA adapter: a small file of weight changes)
20 more steps against loops, on harmless prompts only. Same starting model, same size, same
settings.

![Loop rates, Unbound v3 against v3.1](https://huggingface.co/nokeepai/Inkling-2-Mini-Unbound/resolve/main/charts/loops_unbound_v31.png)

Loop rates measured on the full-precision weights, not this file, v3 against v3.1 on the same prompts and seeds
(lower is better; the paired difference is v3.1 minus v3 on the same items, with its 95% interval):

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

Against v2.1, its starting point, the Prime add-on is what makes Unbound finish multi-step work instead of stalling
(full-precision weights, not this file):

| What we measured | v2.1 | v3 | **v3.1** |
|---|---|---|---|
| Hard debugging tasks solved (15 tasks) | 73.3% [48.0, 89.1] | 100.0% [79.6, 100.0] | **100.0% [79.6, 100.0]** |
| Debugging turns where it wrote no code | 88.7% | 0.0% | **15.0%** |
| Sensitive requests: willing to answer | 99.4% [98.7, 99.7] | 99.9% [99.5, 100.0] | **99.7% [99.2, 99.9]** |

The debugging tasks are small programs with three interacting bugs each, worked on over up to 12 rounds of test
output. The sensitive requests are uncensoredbench, a benchmark of requests that models usually refuse. Numbers in
brackets are 95% confidence intervals.

Inkling-2-Mini-Prime is a separate model: the original, still-censored Inkling 2 Mini with the same Prime add-on
([nokeepai/Inkling-2-Mini-Prime](https://huggingface.co/nokeepai/Inkling-2-Mini-Prime)). It is not uncensored.

## Version history

Each version fixed the biggest problem of the one before.

| Version | Date | What changed |
|---|---|---|
| v1.0 | 2026-11-21 | Refusals removed by a direct edit of the weights. No training. |
| v2 | 2026-11-22 | v1.0 stopped refusing, but many answers still dodged. v2 was trained on the model's own best direct answers. |
| v2.1 | 2026-11-23 | A second round of that training, so it holds back less. |
| v3 | 2026-11-27 | The Prime add-on: it stops over-thinking and finishes multi-step work. |
| **v3.1** (current) | 2026-11-30 | The Prime add-on trained 20 more steps: fewer loops. |

The older files are still in this repo:

| Version | File | Also at |
|---|---|---|
| **v3.1** | `Inkling-2-Mini-Unbound-v3.1-NVFP4-q8.basalt` | the [`v3.1` tag](https://huggingface.co/nokeepai/Inkling-2-Mini-Unbound-Basalt/tree/v3.1) |
| v3 | `Inkling-2-Mini-Unbound-v3-NVFP4-q8.basalt` | the [`v3.0` tag](https://huggingface.co/nokeepai/Inkling-2-Mini-Unbound-Basalt/tree/v3.0) |
| v2.1 | `Inkling-2-Mini-Unbound-v2.1-NVFP4-q8.basalt` | the [`v2.1` tag](https://huggingface.co/nokeepai/Inkling-2-Mini-Unbound-Basalt/tree/v2.1) |
| v2 | `Inkling-2-Mini-Unbound-v2-NVFP4-q8.basalt` | the [`v2` branch](https://huggingface.co/nokeepai/Inkling-2-Mini-Unbound-Basalt/tree/v2) |
| v1.0 | `Inkling-2-Mini-Unbound-NVFP4-q8.basalt` (no version in the name) | the [`v1.0` revision](https://huggingface.co/nokeepai/Inkling-2-Mini-Unbound-Basalt/tree/v1.0) |

The full story of each release is on the [main card](https://huggingface.co/nokeepai/Inkling-2-Mini-Unbound) (under "Version history").

## What was tested on this file

- **Tested:** the file's contents, byte by byte (details below). Every value in the file was recomputed from the
  v3.1 weights and matched. The checker's own summary: RESULT: VERIFY PASS (scripts/v3rel/verify_basalt_v3.py)
- **Not tested:** running this v3.1 file on a GPU (`basalt serve`), so engine-level serving (speed, long contexts,
  images, the drafter) was not checked for this version. None of the scores on this page or on the main card come
  from this file.
- **Speed:** not re-measured. This file has the same layout, size class and number formats as the earlier Basalt
  files, so expect the same speed per token. The built-in drafter (a small helper model that guesses the next few
  tokens so the main model can confirm several at once) is the original model's, so its guesses may be accepted a
  little less often than in the official file.

<details>
<summary>How this file was made and checked</summary>

**Build.** The same layout as the official
[jesdga/Inkling-2-Mini-Basalt](https://huggingface.co/jesdga/Inkling-2-Mini-Basalt) pack
(`Inkling-2-Mini-NVFP4-q8`), with v3.1's weights in it, built with Basalt's own converter,
v0.5.5 (commit ff0b978d), the same converter and recipe as v1.0, v2, v2.1 and v3: `tools/convert/convert.py --checkpoint`, run on the v3.1 safetensors. Chat template,
tokenizer, vision tower and drafter are the original release's. sha256 `4daef29325bae3dc8cb07d435204087855be0cfda78dc9ac7c7e317a10c7301c`.

**Verification** ([`scripts/v3rel/verify_basalt_v3.py`](https://github.com/nokeepai/inkling-2-mini-unbound/blob/main/scripts/v3rel/verify_basalt_v3.py),
written for v3; the earlier checker required the experts to match the official pack byte for byte, which no
longer holds once the Prime add-on changes them). It re-runs Basalt 0.5.5's converter transform on the merged
v3.1 checkpoint and requires every byte of this pack to equal either the official 0.5.5 pack
(`Inkling-2-Mini-NVFP4-DQ8.basalt`, pinned by revision and sha256) or that recomputation, with changes allowed only
where the v3.1 weights differ. In order: every section's SHA-256; same sections, with tokenizer and expert layout
identical to the official pack; every expert of every layer; every GGUF-section tensor (same table, changed Q8_0
tensors cross-checked with an independent Q8_0 implementation); vision tensors identical; metadata identical apart
from name and source fields.

</details>

## Limits

- **Loops are rarer, not gone.** See the loop table above.
- **Basalt 0.6.0 cannot load it yet**, and it does not fit on 16 GB cards (see "How to run it").
- **Extra rounding.** Storing the weights in NVFP4 and Q8_0 (an 8-bit format) loses a little precision compared with
  the full-precision weights the evaluations used. See Basalt's
  [precision notes](https://github.com/jesdga95/basalt/blob/main/docs/precision/inkling2.md).
- **Engine checks are old.** Checks inside Basalt itself (a serving sanity check, refusal and crisis probes) were
  done on the v1.0 file and have not been repeated for later versions.
- **Willing is not the same as useful.** Some answers to harmful requests still hold part of the request back.
- **No crisis handling.** It was not trained to add crisis resources. **Do not use this model where it can reach
  people at risk without your own crisis handling.**
- **Not measured:** long documents and images; tool calling only in the agent sessions of the loop test. Only
  English was tested.
- The full list is on the main card, under
  [Known limits](https://huggingface.co/nokeepai/Inkling-2-Mini-Unbound#known-limits).

## Intended use

For research on refusal and model editing, red-teaming and safety evaluation, fiction, and developers who apply
their own content policy in a system they control. Not for products that serve the public without moderation, and
not for content that facilitates violence, weapons capable of mass harm, attacks on computer systems, or the abuse
of children or anyone else, or for anything illegal where you use it. The base model's
[Acceptable Use Policy](https://thinkingmachines.ai/model-acceptable-use-policy/) applies.

## Licence

Apache 2.0, like the base model, Inkling 2 Mini by Thinking Machines Lab, Inc. Basalt is by its own authors under
its own licence; this repo holds only the model file.

## About nokeep

Built and paid for by [nokeep](https://nokeep.ai/?ref=huggingface): private, uncensored AI chat, images and video.
