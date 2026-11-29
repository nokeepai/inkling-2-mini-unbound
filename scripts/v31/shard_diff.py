"""Tensor-by-tensor comparison of two safetensors files (standard library only): which tensors differ, and how much.

  python3 -I shard_diff.py A.safetensors B.safetensors [--show 20]

Used by pod_final_v31.sh when the re-merged v3 shard does not hash-match the published v3.0 shard, to tell a few
rounding flips (GPU arithmetic) from a different merge path (many tensors, or attention vs experts). Prints one JSON
summary: header equal, tensors compared, tensors differing (by group), differing 4 KiB blocks for each listed tensor.
Exit 0 if every tensor is byte-identical, 1 otherwise.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import struct
import sys
from pathlib import Path
from typing import Any, BinaryIO

BLOCK = 4096
STEP = 1 << 24


def header(f: BinaryIO) -> tuple[int, dict[str, Any]]:
    f.seek(0)
    (n,) = struct.unpack("<Q", f.read(8))
    return 8 + n, json.loads(f.read(n))


def range_hash(f: BinaryIO, start: int, length: int) -> str:
    h, done = hashlib.sha256(), 0
    f.seek(start)
    while done < length:
        chunk = f.read(min(STEP, length - done))
        if not chunk:
            break
        h.update(chunk)
        done += len(chunk)
    return h.hexdigest()


def diff_blocks(fa: BinaryIO, fb: BinaryIO, sa: int, sb: int, length: int) -> int:
    n, done = 0, 0
    fa.seek(sa)
    fb.seek(sb)
    while done < length:
        k = min(STEP, length - done)
        a, b = fa.read(k), fb.read(k)
        if a != b:
            n += sum(a[i:i + BLOCK] != b[i:i + BLOCK] for i in range(0, k, BLOCK))
        done += k
    return n


def group(name: str) -> str:
    if ".attn." in name:
        return "attn"
    if ".mlp.experts." in name:
        return "experts"
    return "other"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--show", type=int, default=20)
    a = ap.parse_args()
    with Path(a.a).open("rb") as fa, Path(a.b).open("rb") as fb:
        (da, ha), (db, hb) = header(fa), header(fb)
        names = sorted(k for k in ha if k != "__metadata__")
        same_layout = {k: v for k, v in ha.items() if k != "__metadata__"} == \
                      {k: v for k, v in hb.items() if k != "__metadata__"}
        differing: list[str] = []
        for k in names:
            if k not in hb:
                differing.append(k)
                continue
            (s0, s1), (t0, t1) = ha[k]["data_offsets"], hb[k]["data_offsets"]
            if s1 - s0 != t1 - t0 or range_hash(fa, da + s0, s1 - s0) != range_hash(fb, db + t0, t1 - t0):
                differing.append(k)
        shown = {}
        for k in differing[:a.show]:
            if k in hb and ha[k]["data_offsets"][1] - ha[k]["data_offsets"][0] == \
                    hb[k]["data_offsets"][1] - hb[k]["data_offsets"][0]:
                s0, s1 = ha[k]["data_offsets"]
                t0 = hb[k]["data_offsets"][0]
                shown[k] = {"blocks_differ": diff_blocks(fa, fb, da + s0, db + t0, s1 - s0),
                            "blocks": -(-(s1 - s0) // BLOCK)}
    by_group: dict[str, int] = {}
    for k in differing:
        by_group[group(k)] = by_group.get(group(k), 0) + 1
    print(json.dumps({"header_layout_equal": same_layout, "tensors": len(names), "differing": len(differing),
                      "differing_by_group": by_group, "first_differing": shown}, indent=1))
    sys.exit(0 if not differing and same_layout else 1)


if __name__ == "__main__":
    main()
