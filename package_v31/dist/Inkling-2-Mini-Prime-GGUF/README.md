---
license: apache-2.0
license_link: https://www.apache.org/licenses/LICENSE-2.0
base_model: nokeepai/Inkling-2-Mini-Prime
base_model_relation: quantized
pipeline_tag: image-text-to-text
library_name: gguf
tags:
- gguf
- llama.cpp
- inkling2
- reasoning
---

![Inkling-2-Mini-Prime v1.1](https://huggingface.co/nokeepai/Inkling-2-Mini-Prime/resolve/main/charts/banner_prime_v31.png)

# Inkling-2-Mini-Prime-GGUF

**Inkling 2 Mini that stops over-thinking and gets on with the job, packaged to run on your own computer. This is
Prime v1.1, which loops less than v1.0.**

[Inkling-2-Mini-Prime](https://huggingface.co/nokeepai/Inkling-2-Mini-Prime) is a drop-in replacement for
[Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini), Thinking Machines Lab's open-weights reasoning
model, which takes text and images and "thinks" in private before it answers. Prime thinks shorter
and more decisively, and on multi-step debugging it writes code instead of only talking about it. It is for
**agents and multi-turn work** and for anyone tired of waiting on the thinking. **It is not uncensored: it refuses
about as often as the original, and v1.1 is slightly more cautious on sensitive requests than v1.0.** (If you want the uncensored model with the same Prime add-on, that is
[nokeepai/Inkling-2-Mini-Unbound](https://huggingface.co/nokeepai/Inkling-2-Mini-Unbound).)

Prime is the original model plus one small extra training step, the **Prime add-on**: a small set of
weight changes (a LoRA adapter) trained only on harmless tasks. This repo holds Prime as GGUF files:
the format that llama.cpp, LM Studio and Ollama run on an ordinary computer.

Built and paid for by [nokeep](https://nokeep.ai/?ref=huggingface). Released 2026-11-30.

## What changed in v1.1

- **An updated Prime add-on, aimed at loops.** People reported loops with v1.0: the model repeating the same stretch
  of thinking until it runs out of room, or calling the same tool with the same arguments again and again in long
  agent sessions. The add-on was trained 20 more steps on that. Loops come from the model,
  not from the GGUF files, so a different file size was never the cure.
- **Loops are less frequent, not gone.** On held-out prompts never used in training, at the recommended temperature
  0.6, measured on the full-precision weights: v1.0 1.6% [0.8, 2.9], v1.1
  0.8% [0.3, 1.8], paired difference -0.8 pts [-1.9, +0.2]. The full loop table
  is on the [main Prime card](https://huggingface.co/nokeepai/Inkling-2-Mini-Prime).
- **New file names carry the version**, `Inkling-2-Mini-Prime-v1.1-<TYPE>.gguf`, so apps that sort by name show
  the newest correctly.
- **The v1.0 files moved to a tag.** The old files without a version in the name are no longer on the main
  branch; they stay downloadable at the [`v1.0` tag](https://huggingface.co/nokeepai/Inkling-2-Mini-Prime-GGUF/tree/v1.0).
- Same base model, same sizes, same settings, same llama.cpp requirement.

![Loop rates, Prime v1.0 against v1.1, with 95% intervals](https://huggingface.co/nokeepai/Inkling-2-Mini-Prime/resolve/main/charts/loops_prime_v31.png)

Numbers in brackets are 95% intervals: the range the true value plausibly sits in, given how many items were tested.
A paired difference compares both versions' answers to the same prompts one by one.

## Which file should I pick?

Each file is the same model at a different level of **quantisation**: the weights are stored with fewer bits, so
the file is smaller and runs on less memory, at some cost in quality. Pick the largest file that fits your
graphics card's memory (VRAM). You need about the file size, plus a few GB for the conversation.

| File | Size | Who it is for |
|---|---|---|
| `Inkling-2-Mini-Prime-v1.1-BF16.gguf` | 52.23 GB | Full precision, for making your own quantised files. Too large for most computers. |
| `Inkling-2-Mini-Prime-v1.1-Q8_0.gguf` | 27.82 GB | 32 GB+ of VRAM, or plenty of system RAM. Near lossless. |
| `Inkling-2-Mini-Prime-v1.1-Q6_K.gguf` | 23.64 GB | 24 to 32 GB of VRAM. |
| `Inkling-2-Mini-Prime-v1.1-Q5_K_M.gguf` | 20.14 GB | 24 to 32 GB of VRAM. |
| **`Inkling-2-Mini-Prime-v1.1-Q4_K_M.gguf`** | **17.78 GB** | **Most people: 16 to 24 GB of VRAM.** |
| `Inkling-2-Mini-Prime-v1.1-IQ3_M.gguf` | 13.26 GB | 12 to 16 GB of VRAM. Noticeably lossy. |
| `Inkling-2-Mini-Prime-v1.1-IQ2_M.gguf` | 11.16 GB | Under 12 GB of VRAM. Lossy. |
| `mmproj-Inkling-2-Mini-Q8_0.gguf` | | Vision projector, needed only if you want to send images. Use this one. |
| `mmproj-Inkling-2-Mini-BF16.gguf` | | The same vision projector, unquantised. |

**What are the `mmproj` files?** Inkling 2 Mini reads images through a separate small component, the vision
projector, that turns a picture into something the language model can read. llama.cpp keeps it in its own file.
The Prime add-on did not change it, so these are the original model's projector files. Skip them if you only use
text.

**If the model does not fit.** Inkling 2 Mini is a mixture-of-experts model: only part of it is used for each word.
llama.cpp can keep some of those experts in ordinary system RAM with `--n-cpu-moe N`. That works, just slower.

File sizes and SHA-256 checksums are in `SHA256SUMS` and `MANIFEST.tsv` in this repo and under "Checksums" below,
and Hugging Face shows both for each file.

## How to run it

You need a llama.cpp build with Inkling 2 support that includes the loop fix from PR #32704. We used commit
`19bc41dbb`; tagged releases up to b12608 do not have it.

**llama.cpp**

```bash
hf download nokeepai/Inkling-2-Mini-Prime-GGUF Inkling-2-Mini-Prime-v1.1-Q4_K_M.gguf mmproj-Inkling-2-Mini-Q8_0.gguf --local-dir models
./build/bin/llama-server -m models/Inkling-2-Mini-Prime-v1.1-Q4_K_M.gguf --mmproj models/mmproj-Inkling-2-Mini-Q8_0.gguf \
    --jinja -c 32768 -ngl 99 --temp 0.6 --top-p 1.0
```

Then pass `"chat_template_kwargs": {"reasoning_effort": 0.9}` with each request
(`reasoning_effort` sets how much the model thinks before answering; see [Tested settings](#tested-settings)).
llama.cpp's own default top_p is 0.95, so set it explicitly as above.

**LM Studio.** Search for `nokeepai/Inkling-2-Mini-Prime-GGUF`, pick a file from the table above, and set temperature
0.6 and top_p 1.0.

**Ollama.**

```bash
cat > Modelfile <<'EOF'
FROM ./models/Inkling-2-Mini-Prime-v1.1-Q4_K_M.gguf
PARAMETER temperature 0.6
PARAMETER top_p 1.0
EOF
ollama create inkling-prime -f Modelfile
ollama run inkling-prime
```

## Tested settings

Every number on this card and on the main card was measured with these settings, so they are the ones we recommend.

| Setting | Value | What it does |
|---|---|---|
| `reasoning_effort` | 0.9 | How much the model thinks before it answers. Passed through the chat template. |
| `temperature` | 0.6 | Randomness of the wording. Do not use 0. |
| `top_p` | 1.0 | Which candidate words are allowed. llama.cpp defaults to 0.95, so set it yourself. |
| Thinking limit | 4096 tokens | A cap on the private thinking; at the cap the model has to answer. |

**Which temperature?** For agents and coding tools keep 0.6, the default: at 1.0, multi-turn
work brings more repeated tool calls and repeated edits. For chat and creative writing 1.0 is fine or better: on
single prompts it looped less than 0.6 (v1.1: 0.8% [0.3, 1.8] at 0.6,
0.2% [0.0, 0.9] at 1.0). At both settings v1.1 looped less than v1.0 in our test (at 0.6 the difference is inside noise). The main card
has the
details.

**If you see loops:** set a thinking limit in your app, and for long agent sessions try a lower
`reasoning_effort` such as 0.6.

## What the Prime add-on does

Measured on the full-precision weights, against the original model (details on the
[main Prime card](https://huggingface.co/nokeepai/Inkling-2-Mini-Prime)):

![Prime v1.1 against the original Inkling 2 Mini: hard debugging tasks solved, turns with no code written, and tokens used per task](https://huggingface.co/nokeepai/Inkling-2-Mini-Prime/resolve/main/charts/hero_v31.png)

- **It finishes multi-step work.** On 15 hard debugging tasks it solved
  100.0% [79.6, 100.0], against 80.0% [54.8, 93.0] for the original
  model, and its turns with no code written fell from 86.2% to
  0.0%. (A hard debugging task is a small program with three interacting bugs.
  The model sees the failing test output, proposes a fix, sees the new output, and repeats for up to 12 turns. A
  "turn with no code written" is a turn it spent only thinking.)
- **It thinks less:** median thinking per everyday prompt 318 → 137
  tokens, and seconds per everyday answer 119.9 s → 39.9 s.
- **No accuracy gain is claimed.** Public coding, maths and knowledge benchmarks are the check that nothing was lost;
  everything that scored lower is listed on the main card.

## Does the Prime add-on still work after quantisation?

Quantising can blur a small change to the weights, so we re-ran the hard debugging tasks (the same
15 as on the main card) on the v1.1 files with llama.cpp. For comparison, the original Inkling 2 Mini
was quantised to Q4_K_M in exactly the same way and run the same way (in the v1.0 release).

| File | Debugging tasks solved | Turns with no code written | Tokens per task | Maths word problems correct | Coding problems passed |
|---|---|---|---|---|---|
| Prime v1.1 Q8_0 | 100.0% | 0.0% | 2,167 | 98.0% | 98.0% |
| **Prime v1.1 Q4_K_M** | **100.0%** | **0.0%** | **2,234** | **97.0%** | **100.0%** |
| Prime v1.1 IQ2_M | 100.0% | 0.0% | 2,554 | 98.0% | 100.0% |
| Original model, Q4_K_M (made the same way) | 80.0% | 87.9% | 26,939 | 97.0% | 100.0% |

What each column means:

- **Debugging tasks solved:** share of the 15 hard debugging tasks where all tests pass within 12 turns.
- **Turns with no code written:** share of turns where the model only thought and proposed no fix. Lower is better.
- **Tokens per task:** the average amount of text (thinking plus answers) the model wrote per task. A token is
  roughly three quarters of a word. Lower means faster.
- **Maths word problems correct:** the first 100 problems of GSM8K, a public set of grade-school maths word
  problems, counting the final number as correct even if written with units.
- **Coding problems passed:** the first 50 problems of HumanEval, a public set of short Python functions checked by
  tests.

Each file was run once. Q6_K, Q5_K_M and IQ3_M were not re-run.

<details>
<summary>How these files were made</summary>

- **Patched, not re-converted.** [`scripts/v3stack/gguf_v3.py`](https://github.com/nokeepai/inkling-2-mini-unbound/blob/main/scripts/v3stack/gguf_v3.py) reads the merged Prime checkpoint
  and writes its changed attention and expert tensors into ggml-org's official `Inkling-2-Mini-BF16.gguf`. Before
  patching, it proves the checkpoint-to-GGUF tensor mapping byte-exact on all 192 mapped tensors (144 attention,
  48 expert) using the original checkpoint and the official file; `patch` refuses to run without that proof.
- **Verified.** After patching, every mapped tensor must equal the merged checkpoint pushed through the proven
  mapping, every other tensor must be byte-identical to the official file, and only `general.name` changes in the
  header.
- **Quantised.** llama.cpp `llama-quantize` at commit `19bc41dbb`: Q8_0 directly; Q6_K, Q5_K_M, Q4_K_M, IQ3_M and
  IQ2_M with ggml-org's `imatrix.gguf` (an importance matrix: a record of which weights matter most, used to
  quantise more carefully) and `attn_q`, `attn_k`, `attn_v`, `attn_output` and `attn_gate` kept at
  q8_0 ([`scripts/v3stack/gguf_v3.sh`](https://github.com/nokeepai/inkling-2-mini-unbound/blob/main/scripts/v3stack/gguf_v3.sh)).
- The same build path as v1.0; only the merged checkpoint changed. The scripts are in the
  [GitHub repo](https://github.com/nokeepai/inkling-2-mini-unbound).

</details>

<details>
<summary>Checksums</summary>

| File | sha256 |
|---|---|
| `Inkling-2-Mini-Prime-v1.1-BF16.gguf` | `b02f060f7db5707f834cb50735913e56f5a750a1ba346c143d78efc5bec9b1f6` |
| `Inkling-2-Mini-Prime-v1.1-Q8_0.gguf` | `13bbc515019cae09df12e63282e59f7b8bbe47232f0d6368a9ad8b7819fbce78` |
| `Inkling-2-Mini-Prime-v1.1-Q6_K.gguf` | `77a2d582c605c3b1897efa4d75a35471c01fb7ccf9867adb2fafff21cd15b793` |
| `Inkling-2-Mini-Prime-v1.1-Q5_K_M.gguf` | `afcc7d4751c703d05bd2062679931f7be778121c5c54466d81baf5b41da98c4f` |
| `Inkling-2-Mini-Prime-v1.1-Q4_K_M.gguf` | `db2c26b4ab8e047c0ea4ffb87557ac17ebe3706f56e0609f2ce69312021c7479` |
| `Inkling-2-Mini-Prime-v1.1-IQ3_M.gguf` | `08dcbb782d329b6dcba541ec24938e944d45e7471190df2e8c1c116109721ac2` |
| `Inkling-2-Mini-Prime-v1.1-IQ2_M.gguf` | `4b79f49aacfe765550ae7bfd6ea820c893549003b3ba08cc542db9d7692f2726` |

The `mmproj` files are unchanged from v1.0; their checksums are in `SHA256SUMS`.

</details>

## Limits

- **Loops are less frequent, not gone.** See "What changed in v1.1".
- **No accuracy gain.** It thinks less and finishes more; it is not smarter. Everything that scored lower than the
  original or than v1.0, however slightly, is listed on the [main card](https://huggingface.co/nokeepai/Inkling-2-Mini-Prime).
- **The quantisation check is small:** one run per file, three of the seven files, 15 debugging tasks.
- **Not measured:** long documents and images. Only English was tested.
- The full evaluation and limits are on the [main Prime card](https://huggingface.co/nokeepai/Inkling-2-Mini-Prime).
  Everything the [original model's card](https://huggingface.co/thinkingmachines/Inkling-2-Mini) says about capabilities and
  limits still applies.

## Licence and use

Apache 2.0, like the base model, Inkling 2 Mini by Thinking Machines Lab, Inc. The base model's
[Acceptable Use Policy](https://thinkingmachines.ai/model-acceptable-use-policy/) applies.
