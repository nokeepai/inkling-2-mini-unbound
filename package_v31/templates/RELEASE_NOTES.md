## Inkling-2-Mini-Unbound v3.1 and {{names.prime_title}} v1.1

[Inkling 2 Mini](https://huggingface.co/{{names.stock_repo}}) is Thinking Machines Lab's open-weights reasoning
model: it reads text and images and "thinks" in private before it answers. **Inkling-2-Mini-Unbound** is nokeep's
uncensored version of it, the same model with its refusals removed. **Unbound follows harmful instructions; do not
put it in front of end users without your own safeguards.** **{{names.prime_title}}** ("{{names.prime_name}}") is
the original, **still-censored** model with the **Prime add-on**, a small adapter (a LoRA: a small file of weight
changes) that makes it think shorter and finish multi-step work. Unbound carries the same add-on.

**Why this release.** After v3 and {{names.prime_name}} v1.0, users reported **loops**: thinking that repeats
until it hits the thinking limit (the cap on private thinking), mostly on code, architecture and build-plan prompts,
and, in long agent sessions, the same tool called with the same arguments again and again. Loops come from the
model, not from the GGUF files. This release lowers how often they happen. **It does not remove them.**

**What changed.** One thing: the Prime add-on was trained {{names.adapter_steps_new}} more steps aimed at loops,
on harmless prompts only, with a penalty for repeated passages on loop-prone prompts. Still one adapter, not a
second one stacked.

- **Unbound v3.1** = Unbound v2.1 + the updated Prime add-on. Still uncensored.
- **{{names.prime_name}} v1.1** = the original model + the updated Prime add-on. Not uncensored.
- **{{names.prime_lora_title}}** = the updated add-on and its merge script.

Same base models, same sizes, same file layout, same recommended settings.

**Loop rates, old version against new**, on held-out prompts never used in training, same prompts and seeds, at
the recommended temperature {{settings.temperature}}. Numbers in brackets are 95% intervals, the range the true
value plausibly sits in; the paired difference compares both versions' answers to the same prompts one by one.

| | Old | New | Paired difference, points |
|---|---|---|---|
| Unbound v3 → v3.1 | {{loops.heldout_t06_v3_v31v3}} | {{loops.heldout_t06_v31_v31v3}} | {{loops.heldout_t06_diff_v31v3}} |
| {{names.prime_name}} v1.0 → v1.1 | {{loops.heldout_t06_prime_prime11p}} | {{loops.heldout_t06_prime11_prime11p}} | {{loops.heldout_t06_diff_prime11p}} |
| Unbound, long agent sessions: same tool call repeated | {{loops.session_tool_repeat_v3_v31v3}} | {{loops.session_tool_repeat_v31_v31v3}} | {{loops.session_tool_repeat_diff_v31v3}} |
| {{names.prime_name}}, long agent sessions: same tool call repeated | {{loops.session_tool_repeat_prime_prime11p}} | {{loops.session_tool_repeat_prime11_prime11p}} | {{loops.session_tool_repeat_diff_prime11p}} |

Every loop row, at both temperatures, is on the model cards.

**Ship rule**, set before the runs: held-out loops lower in a paired comparison, and no release metric worse than the
version it replaces (worse = the whole 95% paired interval below zero; {{indep.margin_pts}} margin for "no worse").

- Unbound v3.1 against v3: {{auto.gate_unbound}}
- {{names.prime_name}} v1.1 against v1.0: {{auto.gate_prime}}

**What got worse, or is unconfirmed.** One loop weak spot for Unbound: code-writing prompts at temperature 0.6 loop
slightly more on v3.1 than on v3 ({{loops.codewrite_t06_v3_v31v3}} → {{loops.codewrite_t06_v31_v31v3}},
{{loops.codewrite_t06_n_v31v3}} answers). Creative writing at temperature 1.0 moved the other way: loops
{{loops.creative_t10_v3_v31v3}} → {{loops.creative_t10_v31_v31v3}}, thinking per answer
{{loops.creative_think_t10_v3_v31v3}} → {{loops.creative_think_t10_v31_v31v3}} tokens. Every check that scored lower
than the version it replaces, however slightly:

Unbound v3.1 against v3:

{{auto.worse_v31v3}}

{{names.prime_name}} v1.1 against v1.0:

{{auto.worse_prime11p}}

**Settings used for every number:** `reasoning_effort` {{settings.effort}} (how much the model thinks), temperature
{{settings.temperature}}, top_p {{settings.top_p}}, thinking limit {{settings.think_cap}} tokens.

**Which temperature.** For agents and coding tools keep {{settings.temperature}}, the default: in a test of Unbound
v3 through our own API, temperature 1.0 brought repeated tool calls in long agent sessions
({{loops.agent_t10_tool_repeat_v3}} at 1.0 against {{loops.agent_t06_tool_repeat_v3}} at 0.6,
{{loops.agent_sessions_n_v3}} sessions) and repeated edits in debugging ({{loops.debug_repeat_edit_t10_v3}} against
{{loops.debug_repeat_edit_t06_v3}}, {{loops.debug_repeat_edit_n_v3}} tasks). For chat and creative writing 1.0 is
fine or better: on single prompts it looped less than 0.6. Over all held-out prompts, at either setting, the new versions loop less than the
old. If you see loops, set a thinking limit; for long agent sessions you can also try a lower `reasoning_effort`,
such as 0.6.

**File names.** GGUF files now carry the version (`{{names.unbound_gguf_prefix}}-Q4_K_M.gguf`,
`{{names.prime_gguf_prefix}}-Q4_K_M.gguf`), so apps sort them correctly. The old Unbound v1.0 file was renamed
`{{names.unbound_gguf_v1_new}}`. {{names.prime_name}} v1.0's GGUF files, which had no version in the name, moved off
the main branch to the `v1.0` tag. Basalt stays on converter v0.5.5; Basalt 0.6.0 cannot load the pack yet (reported
as engine issue 859), and the pack is too big for 16 GB cards.

**Downloads:** [Unbound](https://huggingface.co/{{names.unbound_repo}}) ·
[Unbound GGUF](https://huggingface.co/{{names.unbound_repo}}-GGUF) (for llama.cpp, LM Studio, Ollama) ·
[Unbound Basalt](https://huggingface.co/{{names.unbound_repo}}-Basalt) (one file for NVIDIA Blackwell GPUs) ·
[{{names.prime_name}}](https://huggingface.co/{{names.prime_repo}}) ·
[{{names.prime_name}} GGUF](https://huggingface.co/{{names.prime_gguf_repo}}) ·
[{{names.prime_lora_title}}](https://huggingface.co/{{names.prime_lora_repo}})

**Earlier versions** stay available: Unbound v3 at the `{{names.tag_unbound_prev}}` tag, v2.1 at the `v2.1` tag, v2 at the `v2` branch,
v1.0 as a tagged revision; {{names.prime_name}} v1.0 at the `{{names.tag_prime_prev}}` tag of each {{names.prime_name}}
repo. What each version changed and why is in the
[changelog](https://github.com/{{names.github_repo}}/blob/main/package_v31/CHANGELOG.md).
