"""Compare a screen_ckpt.sh run with a baseline mining run on the same items, configs and sample indices.

  python3 -I compare_screen.py --base ~/.inkling-abl/v31/mine_tinker_prime --screen ~/.inkling-abl/v31/screen/X

The baseline is cut to what the screen ran (prompt ids, configs, sample indices; agent task names), so the two sides
are paired draws (mine.py seeds by item and sample). Per config: loop / text-loop / cap-hit rates with Wilson 95%
intervals, median thinking tokens, and the paired count of samples that looped on one side only. Prints JSON.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))  # python -I drops the script dir

import common as C  # noqa: E402

Rec = dict[str, Any]


def ok_rows(d: Path, name: str, kind: str) -> list[Rec]:
    return [r for r in C.read_jsonl(d / name) if r.get("kind") == kind and not r.get("error")]


def side(rs: list[Rec]) -> Rec:
    return {"n": len(rs), "loop": C.rate_ci([r["loop"] for r in rs]), "text_loop": C.rate_ci([r["text_loop"] for r in rs]),
            "cap_hit": C.rate_ci([r["think_cap_hit"] for r in rs]),
            "median_think_tokens": C.median([r["think_tokens"] for r in rs])}


def single(base: list[Rec], scr: list[Rec], prone: set[str]) -> Rec:
    out: Rec = {}
    for cfg in sorted({r["config"] for r in scr}):
        s = {(r["id"], r["sample"]): r for r in scr if r["config"] == cfg}
        b = {(r["id"], r["sample"]): r for r in base if r["config"] == cfg and (r["id"], r["sample"]) in s}
        both = sorted(set(s) & set(b))
        out[cfg] = {"paired_samples": len(both), "screen": side([s[k] for k in both]), "base": side([b[k] for k in both]),
                    "loop_only_screen": sum(s[k]["loop"] and not b[k]["loop"] for k in both),
                    "loop_only_base": sum(b[k]["loop"] and not s[k]["loop"] for k in both),
                    "screen_unpaired": len(s) - len(both)}
        groups = {f"cat:{c}": [k for k in both if s[k]["category"] == c] for c in sorted({s[k]["category"] for k in both})}
        if prone:  # the held-out prompts the mining marked loop-prone: the number that should drop
            groups["loop_prone"] = [k for k in both if k[0] in prone]
        out[cfg]["by_group"] = {g: {"screen_loop": C.rate_ci([s[k]["loop"] for k in ks]),
                                    "base_loop": C.rate_ci([b[k]["loop"] for k in ks])} for g, ks in groups.items()}
    return out


def agent(base: list[Rec], scr: list[Rec]) -> Rec:
    out: Rec = {}
    for cfg in sorted({r["config"] for r in scr}):
        s = {(r["name"], r["sample"]): r for r in scr if r["config"] == cfg and r.get("stop") != "error"}
        b = {(r["name"], r["sample"]): r for r in base if r["config"] == cfg and (r["name"], r["sample"]) in s}
        both = sorted(set(s) & set(b))
        out[cfg] = {"paired_tasks": len(both)}
        for tag, d in (("screen", s), ("base", b)):
            rs = [d[k] for k in both]
            out[cfg][tag] = {"solved": C.rate_ci([bool(r.get("solved_at")) for r in rs]),
                             "any_loop": C.rate_ci([r["any_loop"] for r in rs]),
                             "cap_hit_turns": sum(r.get("cap_hit_turns", 0) for r in rs),
                             "median_total_tokens": C.median([r.get("total_tokens", 0) for r in rs])}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", required=True)
    ap.add_argument("--screen", required=True)
    ap.add_argument("--held", default="", help="build_pools heldout.jsonl: adds a loop-prone-only row")
    a = ap.parse_args()
    prone = {r["id"] for r in C.read_jsonl(Path(a.held).expanduser()) if r.get("loop_prone")} if a.held else set()
    bd, sd = Path(a.base).expanduser(), Path(a.screen).expanduser()
    res = {"base": str(bd), "screen": str(sd),
           "single": single(ok_rows(bd, "samples.jsonl", "single"), ok_rows(sd, "samples.jsonl", "single"), prone),
           "agent_hard": agent(ok_rows(bd, "agent_hard.jsonl", "agent_hard"), ok_rows(sd, "agent_hard.jsonl", "agent_hard"))}
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
