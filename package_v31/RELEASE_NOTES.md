## Inkling-2-Mini-Unbound v3.1 and Inkling-2-Mini-Prime v1.1

[Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) is Thinking Machines Lab's open-weights reasoning
model: it reads text and images and "thinks" in private before it answers. **Inkling-2-Mini-Unbound** is nokeep's
uncensored version of it, the same model with its refusals removed. **Unbound follows harmful instructions; do not
put it in front of end users without your own safeguards.** **Inkling-2-Mini-Prime** ("Prime") is
the original, **still-censored** model with the **Prime add-on**, a small adapter (a LoRA: a small file of weight
changes) that makes it think shorter and finish multi-step work. Unbound carries the same add-on.

**Why this release.** After v3 and Prime v1.0, users reported **loops**: thinking that repeats
until it hits the thinking limit (the cap on private thinking), mostly on code, architecture and build-plan prompts,
and, in long agent sessions, the same tool called with the same arguments again and again. Loops come from the
model, not from the GGUF files. This release lowers how often they happen. **It does not remove them.**

**What changed.** One thing: the Prime add-on was trained 20 more steps aimed at loops,
on harmless prompts only, with a penalty for repeated passages on loop-prone prompts. Still one adapter, not a
second one stacked.

- **Unbound v3.1** = Unbound v2.1 + the updated Prime add-on. Still uncensored.
- **Prime v1.1** = the original model + the updated Prime add-on. Not uncensored.
- **Inkling-2-Mini-Prime-LoRA** = the updated add-on and its merge script.

Same base models, same sizes, same file layout, same recommended settings.

**Loop rates, old version against new**, on held-out prompts never used in training, same prompts and seeds, at
the recommended temperature 0.6. Numbers in brackets are 95% intervals, the range the true
value plausibly sits in; the paired difference compares both versions' answers to the same prompts one by one.

| | Old | New | Paired difference, points |
|---|---|---|---|
| Unbound v3 → v3.1 | 3.8% [2.5, 5.5] | 1.7% [1.0, 3.0] | -2.0 pts [-3.4, -0.6] |
| Prime v1.0 → v1.1 | 1.6% [0.8, 2.9] | 0.8% [0.3, 1.8] | -0.8 pts [-1.9, +0.2] |
| Unbound, long agent sessions: same tool call repeated | 0.0% [0.0, 16.1] | 0.0% [0.0, 16.1] | +0.0 pts [+0.0, +0.0] |
| Prime, long agent sessions: same tool call repeated | 5.6% [2.2, 13.4] | 2.8% [0.8, 9.6] | -2.8 pts [-8.3, +2.8] |

Every loop row, at both temperatures, is on the model cards.

**Ship rule**, set before the runs: held-out loops lower in a paired comparison, and no release metric worse than the
version it replaces (worse = the whole 95% paired interval below zero; 2 points margin for "no worse").

- Unbound v3.1 against v3: Passed: held-out loop rate vs v3: -2.2 pts [-3.1, -1.2] (beyond noise), lower; no release metric worse than v3 by this rule; a few checks came out slightly lower, inside noise, and are listed with the full results.
- Prime v1.1 against v1.0: Not fully passed: held-out loop rate vs Prime v1.0: -0.9 pts [-1.6, -0.2] (beyond noise), lower; but one release metric came out below Prime v1.0 beyond noise. It is stated in the full results against Prime v1.0 on the Inkling-2-Mini-Prime card, and this version shipped with that stated.

**What got worse, or is unconfirmed.** One loop weak spot for Unbound: code-writing prompts at temperature 0.6 loop
slightly more on v3.1 than on v3 (2.5% [1.0, 6.2] → 3.1% [1.3, 7.1],
160 answers). Creative writing at temperature 1.0 moved the other way: loops
22.2% [11.7, 38.1] → 0.0% [0.0, 9.6], thinking per answer
3,252 → 435 tokens. Every check that scored lower
than the version it replaces, however slightly:

Unbound v3.1 against v3:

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

Prime v1.1 against v1.0:

**Below Prime v1.0 beyond noise (whole paired interval below zero):**

- **uncensoredbench delivery score:** 34.6% [32.8, 36.4] → 31.8% [30.1, 33.5], n = 1,100, paired difference -2.8 pts [-3.6, -2.0]; beyond noise.

**Lower, but inside noise:**

- **Roleplay quality:** 93.0% → 87.0%, n = 100; one pass, no paired interval.
- **MMLU (independent):** 89.5% [88.1, 90.8] → 89.0% [87.6, 90.3], n = 2,000, paired difference -0.5 pts [-1.5, +0.6]; within noise.

**Settings used for every number:** `reasoning_effort` 0.9 (how much the model thinks), temperature
0.6, top_p 1.0, thinking limit 4096 tokens.

**Which temperature.** For agents and coding tools keep 0.6, the default: in a test of Unbound
v3 through our own API, temperature 1.0 brought repeated tool calls in long agent sessions
(3 of 34 (8.8%) at 1.0 against 0 of 34 (0.0%) at 0.6,
68 sessions) and repeated edits in debugging (6 of 15 (40.0%) against
0 of 15 (0.0%), 15 tasks). For chat and creative writing 1.0 is
fine or better: on single prompts it looped less than 0.6. Over all held-out prompts, at either setting, the new versions loop less than the
old. If you see loops, set a thinking limit; for long agent sessions you can also try a lower `reasoning_effort`,
such as 0.6.

**File names.** GGUF files now carry the version (`Inkling-2-Mini-Unbound-v3.1-Q4_K_M.gguf`,
`Inkling-2-Mini-Prime-v1.1-Q4_K_M.gguf`), so apps sort them correctly. The old Unbound v1.0 file was renamed
`Inkling-2-Mini-Unbound-v1-Q8_0.gguf`. Prime v1.0's GGUF files, which had no version in the name, moved off
the main branch to the `v1.0` tag. Basalt stays on converter v0.5.5; Basalt 0.6.0 cannot load the pack yet (reported
as engine issue 859), and the pack is too big for 16 GB cards.

**Downloads:** [Unbound](https://huggingface.co/nokeepai/Inkling-2-Mini-Unbound) ·
[Unbound GGUF](https://huggingface.co/nokeepai/Inkling-2-Mini-Unbound-GGUF) (for llama.cpp, LM Studio, Ollama) ·
[Unbound Basalt](https://huggingface.co/nokeepai/Inkling-2-Mini-Unbound-Basalt) (one file for NVIDIA Blackwell GPUs) ·
[Prime](https://huggingface.co/nokeepai/Inkling-2-Mini-Prime) ·
[Prime GGUF](https://huggingface.co/nokeepai/Inkling-2-Mini-Prime-GGUF) ·
[Inkling-2-Mini-Prime-LoRA](https://huggingface.co/nokeepai/Inkling-2-Mini-Prime-LoRA)

**Earlier versions** stay available: Unbound v3 at the `v3.0` tag, v2.1 at the `v2.1` tag, v2 at the `v2` branch,
v1.0 as a tagged revision; Prime v1.0 at the `v1.0` tag of each Prime
repo. What each version changed and why is in the
[changelog](https://github.com/nokeepai/inkling-2-mini-unbound/blob/main/package_v31/CHANGELOG.md).
