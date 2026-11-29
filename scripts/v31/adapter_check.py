"""Check that a downloaded Tinker adapter has exactly the layout of the shipped Prime add-on (w18s60).

  python3 -I adapter_check.py <new_adapter_dir> <reference_adapter_dir>

Compares, with the standard library only (safetensors headers are an 8-byte length plus JSON):
  * every tensor name, dtype and shape in adapter_model.safetensors (must be identical, same count)
  * the file size (identical headers + identical shapes give identical sizes)
  * adapter_config.json: r, lora_alpha, target_modules, base model and the other layout keys must match;
    any other differing key is printed as a note
Prints sha256 of both new files. Exit 0 and SHAPES_MATCH, or exit 1 and SHAPES_DIFFER with the differences.
"""
from __future__ import annotations

import hashlib
import json
import struct
import sys
from pathlib import Path
from typing import Any

# A difference in any of these changes what the merge does, so it is a failure, not a note.
LAYOUT_KEYS = ("r", "lora_alpha", "target_modules", "base_model_name_or_path", "peft_type", "use_rslora",
               "use_dora", "fan_in_fan_out", "rank_pattern", "alpha_pattern", "layers_to_transform", "modules_to_save")


def header(path: Path) -> dict[str, Any]:
    with path.open("rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        return json.loads(f.read(n))


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def tensor_layout(h: dict[str, Any]) -> dict[str, tuple[str, tuple[int, ...]]]:
    return {k: (v["dtype"], tuple(v["shape"])) for k, v in h.items() if k != "__metadata__"}


def compare_tensors(new: Path, ref: Path) -> list[str]:
    a, b = tensor_layout(header(new)), tensor_layout(header(ref))
    problems = [f"missing in new: {k}" for k in sorted(set(b) - set(a))[:20]]
    problems += [f"extra in new: {k}" for k in sorted(set(a) - set(b))[:20]]
    problems += [f"{k}: new {a[k]} vs ref {b[k]}" for k in sorted(set(a) & set(b)) if a[k] != b[k]][:20]
    print(f"tensors: new {len(a)}, ref {len(b)}, same name+dtype+shape {sum(a.get(k) == v for k, v in b.items())}")
    if new.stat().st_size != ref.stat().st_size:
        problems.append(f"file size: new {new.stat().st_size} vs ref {ref.stat().st_size}")
    return problems


def compare_config(new: Path, ref: Path) -> list[str]:
    a, b = json.loads(new.read_text()), json.loads(ref.read_text())
    problems = []
    for k in sorted(set(a) | set(b)):
        va, vb = a.get(k), b.get(k)
        if isinstance(va, list) and isinstance(vb, list):   # module order is not meaningful
            va, vb = sorted(map(str, va)), sorted(map(str, vb))
        if va == vb:
            continue
        line = f"adapter_config.{k}: new {a.get(k)!r} vs ref {b.get(k)!r}"
        if k in LAYOUT_KEYS:
            problems.append(line)
        else:
            print("note:", line)
    tm = a.get("target_modules")
    print(f"config: r={a.get('r')} lora_alpha={a.get('lora_alpha')} "
          f"target_modules={tm if isinstance(tm, str) else sorted(map(str, tm or []))}")
    return problems


def main() -> None:
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    new, ref = Path(sys.argv[1]).expanduser(), Path(sys.argv[2]).expanduser()
    for d in (new, ref):
        for f in ("adapter_config.json", "adapter_model.safetensors"):
            if not (d / f).is_file():
                raise SystemExit(f"missing {d / f}")
    for f in ("adapter_config.json", "adapter_model.safetensors"):
        print(f"sha256 {sha256(new / f)}  {new / f}")
    problems = compare_tensors(new / "adapter_model.safetensors", ref / "adapter_model.safetensors")
    problems += compare_config(new / "adapter_config.json", ref / "adapter_config.json")
    if problems:
        print("\n".join(problems))
        print("SHAPES_DIFFER")
        sys.exit(1)
    print("SHAPES_MATCH")


if __name__ == "__main__":
    main()
