# {{names.lora_folder}}

This folder belongs to Inkling-2-Mini-Unbound, an uncensored Inkling 2 Mini. You do not need it to run the model:
the files at the top of this repo are already Unbound {{names.version}}.

It holds the **Prime add-on** on its own, as of {{names.version}}: a LoRA adapter, which is a small file of weight
changes added on top of a model's weights (rank {{names.adapter_rank}}, attention and expert layers). The add-on
teaches Inkling 2 Mini to stop over-thinking and finish multi-step work. It was trained on harmless tasks only. For
{{names.version}} the v3 add-on was trained {{names.adapter_steps_new}} more steps against loops (the model repeating
itself in its thinking, or repeating the same tool call in long agent sessions), so this is one updated add-on, not a
second one to stack on the first.

- Merge it into **Unbound v2.1** (the [`v2.1` tag](https://huggingface.co/{{names.unbound_repo}}/tree/v2.1) of this
  repo) to get **Unbound {{names.version}}**.
- Merge it into the **original Inkling 2 Mini** to get
  [{{names.prime_title}}](https://huggingface.co/{{names.prime_repo}}) {{names.prime_version}}: the original,
  still-censored model with the Prime add-on. It is not uncensored.

```bash
python3 {{files.merge_script}} --base <base model folder> --adapter <this folder> --out <output folder> \
    --parts attn_experts --rounding stochastic --seed 0 --device cuda
```

The merge is deterministic: with these settings the Unbound v3.1 merge gave the same file on two machines, and the
same command rebuilt the published v3 and Prime v1.0 files byte for byte from their add-on. sha256 of
`model-00001` after merging: Unbound {{names.version}}
`{{files.unbound_sha}}`, {{names.prime_title}} {{names.prime_version}} `{{files.prime_sha}}`.

Adapter sha256: `{{files.lora_sha}}`. It is the same file as in
[{{names.prime_lora_repo}}](https://huggingface.co/{{names.prime_lora_repo}}), whose card explains the add-on in
full; compare the two checksums to confirm.

The previous add-on, the one inside Unbound v3, stays in `{{names.lora_folder_prev}}/` (merge it into v2.1 to get
v3).

Results in one line: against v3, Unbound {{names.version}} loops less often on the prompts where v3 looped (it does
not remove loops); a few checks came out slightly lower than v3, all listed on the Unbound card. Details:
[Unbound card](https://huggingface.co/{{names.unbound_repo}}),
[{{names.prime_title}} card](https://huggingface.co/{{names.prime_repo}}).
