"""v3.1 RL prompt file for the w31 arm: the w18 wide file plus the loop-prone train prompts from build_pools.py.

  PY=~/.inkling-abl/tinker_lab/.venv/bin/python
  $PY -I scripts/v31/build_train.py --pools ~/.inkling-abl/v31/pools          # -> LAB/prompts_train_v31.jsonl
  $PY -I scripts/v31/build_train.py --pools SCRATCH/pools --out SCRATCH/x.jsonl  # development
  python3 -I scripts/v31/build_train.py --print-cat-frac 0.40 [--n 32]         # launch_w4.sh's w31 --cat-frac

Rows. Wide rows are copied unchanged. Each v3.1 row keeps the reward category build_pools.train_category gave it
(code_q, build_plan and gold-less reasoning -> qa, judged by the training judge like any Q&A; reasoning with a gold
number -> maths, exact-match; creative -> creative, judged) and adds:
  mix: "loop"       train_rl.pick_batch draws it by the `loop` share of --cat-frac, not by its category's share
  think_only: true  never drawn as a thinking-off group (--off-frac): the loops users report are in the thinking
The loop rows are the pools' loop-prone train rows. If there are fewer than --min-loop, clean v3.1 rows of the
categories users report loops on (code_q, build_plan, reasoning) top them up, ordered by a stable hash, and the
report says how many; --no-topup turns that off.

Checks before writing: categories are ones train_rl scores, no id collides with the wide file, no v3.1 prompt equals
a wide prompt (200-char normalised), and build_wide_train.leak_check (ids and texts of every held-out eval set and
the hard agent tasks) passes on the v3.1 rows. Train-side pool rows never include eval or benchmark items
(build_pools keeps train_ok=false rows held out); the leak check is the second guard.

Anchors: none are built for the v3.1 rows (see the w31 arm in launch_w4.sh). The anchor is answer-only and its pool
(anchors/wide_all.jsonl) already pins answers for all four judged categories the v3.1 rows map to; stock's clean
4k-cap rollouts on loop-prone prompts are the rare non-looping ones, so most prompts would yield no anchor and the
rest would be a biased sample. The loop rows alone are also written to <out stem>_loop.jsonl, so
`build_anchors.py --prompts <that> --cats qa,creative --out anchors/v31_new.jsonl` can build them if wanted.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
TINKER = HERE.parent / "tinker"
LAB = Path("~/.inkling-abl/tinker_lab").expanduser()
REAL_POOLS = Path("~/.inkling-abl/v31/pools").expanduser()
WIDE = LAB / "prompts_train_wide.jsonl"
OUT = LAB / "prompts_train_v31.jsonl"
SCORED = frozenset({"qa", "creative", "maths", "chat", "roleplay"})  # never debug: no tests on pool rows
TOPUP_KINDS = ("code_q", "build_plan", "reasoning")
# w18_full's per-step counts at 32 prompts (its --cat-frac rounded by pick_batch): the proportions w31 keeps.
W18_COUNTS = {"debug": 10, "maths": 6, "creative": 5, "qa": 5, "roleplay": 3, "chat": 3}
Rec = dict[str, Any]


def cat_frac(loop_share: float, n: int = 32) -> str:
    """--cat-frac with `loop` at loop_share of n and the rest split in w18's proportions (largest remainder).
    Each fraction is count/n, so pick_batch's round(frac * n) gives back exactly these counts (sum n)."""
    n_loop = round(loop_share * n)
    rest = n - n_loop
    total = sum(W18_COUNTS.values())
    raw = {c: rest * k / total for c, k in W18_COUNTS.items()}
    counts = {c: int(v) for c, v in raw.items()}
    for c in sorted(raw, key=lambda c: -(raw[c] - counts[c]))[: rest - sum(counts.values())]:
        counts[c] += 1
    counts = {"loop": n_loop, **counts}
    assert sum(counts.values()) == n and all(round((k / n) * n) == k for k in counts.values())
    return ",".join(f"{c}={k / n!r}" for c, k in counts.items())


def read_jsonl(path: Path) -> list[Rec]:
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


def norm200(s: str) -> str:
    return " ".join(s.lower().split())[:200]


def loop_row(r: Rec) -> Rec:
    if r["category"] not in SCORED:
        raise SystemExit(f"{r['id']}: category {r['category']!r} has no reward path in train_rl")
    if r["category"] == "maths" and r.get("gold") is None:
        raise SystemExit(f"{r['id']}: maths row without gold")
    return {"id": r["id"], "category": r["category"], "prompt": r["prompt"], "target_words": r.get("target_words"),
            "gold": r.get("gold"), "source": r.get("source", "v31:loop_pool"), "mix": "loop", "think_only": True,
            "temperature": 0.6,  # mining: loops showed at 0.6 and almost never at 1.0
            "orig_category": r.get("orig_category"), "loop_prone": bool(r.get("loop_prone")),
            "loop_flagged": r.get("loop_flagged", 0), "loop_samples": r.get("loop_samples", 0)}


def stable_key(rid: str) -> str:
    import hashlib

    return hashlib.sha256(("v31topup" + rid).encode()).hexdigest()


def pick_loop_rows(train: list[Rec], min_loop: int, topup: bool) -> tuple[list[Rec], int]:
    prone = [r for r in train if r.get("loop_prone")]
    extra: list[Rec] = []
    if topup and len(prone) < min_loop:
        clean = sorted((r for r in train if not r.get("loop_prone") and r.get("orig_category") in TOPUP_KINDS),
                       key=lambda r: stable_key(r["id"]))
        extra = clean[: min_loop - len(prone)]
    return [loop_row(r) for r in prone + extra], len(extra)


def check(wide: list[Rec], loop: list[Rec]) -> Rec:
    ids = {r["id"] for r in wide}
    clash = [r["id"] for r in loop if r["id"] in ids]
    texts = {norm200(r["prompt"]) for r in wide if r.get("prompt")}
    dup = [r["id"] for r in loop if norm200(r["prompt"]) in texts]
    if clash or dup or len({r["id"] for r in loop}) != len(loop):
        raise SystemExit(f"v3.1 rows collide with the wide file: ids {clash[:10]} texts {dup[:10]}")
    sys.path.insert(0, str(TINKER))
    import build_wide_train as bw  # lab_common (tinker venv); held-out ids/texts, hard agent tasks

    return bw.leak_check(loop)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pools", help="build_pools.py output dir (train.jsonl)")
    ap.add_argument("--wide", default=str(WIDE))
    ap.add_argument("--out", default="", help=f"default {OUT}, only with the real pools ({REAL_POOLS})")
    ap.add_argument("--min-loop", type=int, default=60, help="top up with clean v3.1 rows below this many")
    ap.add_argument("--no-topup", action="store_true")
    ap.add_argument("--loop-share", type=float, default=0.40, help="for the report: share of each step")
    ap.add_argument("--steps", type=int, default=30, help="for the report")
    ap.add_argument("--print-cat-frac", type=float, metavar="SHARE", help="print --cat-frac for SHARE and exit")
    ap.add_argument("--n", type=int, default=32, help="prompts per step (--prompts-per-step)")
    a = ap.parse_args()
    if a.print_cat_frac is not None:
        print(cat_frac(a.print_cat_frac, a.n))
        return
    if not a.pools:
        ap.error("--pools is required")
    pools = Path(a.pools).expanduser().resolve()
    real = pools == REAL_POOLS.resolve()
    out = Path(a.out).expanduser() if a.out else OUT
    if not real and (not a.out or out.resolve().parent == LAB.resolve()):
        raise SystemExit(f"{pools} is not the real pools dir: pass --out outside {LAB} (development output)")
    wide = read_jsonl(Path(a.wide).expanduser())
    loop, n_topup = pick_loop_rows(read_jsonl(pools / "train.jsonl"), a.min_loop, not a.no_topup)
    if not loop:
        raise SystemExit("no loop rows: the pools have no loop-prone train prompts (and no top-up)")
    leak = check(wide, loop)
    rows = wide + loop
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    loop_out = out.with_name(out.stem + "_loop.jsonl")
    loop_out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in loop))
    frac = cat_frac(a.loop_share, a.n)
    n_loop = round(a.loop_share * a.n)
    print(json.dumps({
        "out": str(out), "loop_only": str(loop_out), "rows": len(rows), "wide_rows": len(wide),
        "loop_rows": len(loop), "loop_prone": len(loop) - n_topup, "topped_up_clean": n_topup,
        "loop_by_category": dict(Counter(r["category"] for r in loop)),
        "loop_by_orig": dict(Counter(r["orig_category"] for r in loop)),
        "cat_frac": frac, "loop_per_step": n_loop,
        "each_loop_prompt_seen_about": round(a.steps * n_loop / len(loop), 1),
        "warn": None if len(loop) >= 3 * n_loop else f"only {len(loop)} loop rows for {n_loop} per step",
        "leak_check": leak}, indent=1))


if __name__ == "__main__":
    main()
