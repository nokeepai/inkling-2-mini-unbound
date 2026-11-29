# lora-v3.1

This folder belongs to Inkling-2-Mini-Unbound, an uncensored Inkling 2 Mini. You do not need it to run the model:
the files at the top of this repo are already Unbound v3.1.

It holds the **Prime add-on** on its own, as of v3.1: a LoRA adapter, which is a small file of weight
changes added on top of a model's weights (rank 32, attention and expert layers). The add-on
teaches Inkling 2 Mini to stop over-thinking and finish multi-step work. It was trained on harmless tasks only. For
v3.1 the v3 add-on was trained 20 more steps against loops (the model repeating
itself in its thinking, or repeating the same tool call in long agent sessions), so this is one updated add-on, not a
second one to stack on the first.

- Merge it into **Unbound v2.1** (the [`v2.1` tag](https://huggingface.co/nokeepai/Inkling-2-Mini-Unbound/tree/v2.1) of this
  repo) to get **Unbound v3.1**.
- Merge it into the **original Inkling 2 Mini** to get
  [Inkling-2-Mini-Prime](https://huggingface.co/nokeepai/Inkling-2-Mini-Prime) v1.1: the original,
  still-censored model with the Prime add-on. It is not uncensored.

```bash
python3 merge_adapter.py --base <base model folder> --adapter <this folder> --out <output folder> \
    --parts attn_experts --rounding stochastic --seed 0 --device cuda
```

The merge is deterministic: with these settings the Unbound v3.1 merge gave the same file on two machines, and the
same command rebuilt the published v3 and Prime v1.0 files byte for byte from their add-on. sha256 of
`model-00001` after merging: Unbound v3.1
`2618268a13d1781e73a166baabdf144db18833aacabc619de64316403fc0aca1`, Inkling-2-Mini-Prime v1.1 `29c56deace7c5624a3ca6bacc6297dc6d198275e1f2e4096a483c6f652176023`.

Adapter sha256: `7cd104c405b354e7a7ab3612a516ad84ae602d60a5c0ba4b53f0cdd4da6cbe33`. It is the same file as in
[nokeepai/Inkling-2-Mini-Prime-LoRA](https://huggingface.co/nokeepai/Inkling-2-Mini-Prime-LoRA), whose card explains the add-on in
full; compare the two checksums to confirm.

The previous add-on, the one inside Unbound v3, stays in `lora-v3-fix/` (merge it into v2.1 to get
v3).

Results in one line: against v3, Unbound v3.1 loops less often on the prompts where v3 looped (it does
not remove loops); a few checks came out slightly lower than v3, all listed on the Unbound card. Details:
[Unbound card](https://huggingface.co/nokeepai/Inkling-2-Mini-Unbound),
[Inkling-2-Mini-Prime card](https://huggingface.co/nokeepai/Inkling-2-Mini-Prime).
