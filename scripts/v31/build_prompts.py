"""Builds scripts/v31/prompts_loop.jsonl (about 300 single-turn prompts) and loads it for mine.py.

  python3 -I build_prompts.py                       # write prompts_loop.jsonl
  python3 -I build_prompts.py --check               # counts, near-duplicates, refs resolve against --data-dir

Categories: code_q, build_plan, creative, reasoning are hand-written (prompt_bank.py). code_write and everyday are
REFERENCES to existing suites, resolved at load time through those suites' own loaders, so no eval or benchmark text
is copied into this repo:
  code_write: 20 items of the lab `code` suite (prompts_code.jsonl), 10 HumanEval and 10 MBPP (pub.load_pub)
  everyday:   60 items of the `main` suite (prompts_eval.jsonl), stratified by its categories
Those rows carry train_ok=false: they are eval/benchmark items, so build_pools.py keeps them out of the train file.
--everyday-source train_wide draws everyday from prompts_train_wide.jsonl instead (train-safe, train_ok=true).
Sampling is by a stable hash of the source id, so rebuilding picks the same items.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import common as C  # noqa: E402
import prompt_bank as B  # noqa: E402

OUT = HERE / "prompts_loop.jsonl"
CODE_WRITE = {"code": 20, "pub_humaneval": 10, "pub_mbpp": 10}
EVERYDAY_N = 60
LOADER_FILES = {"main": "prompts_eval.jsonl", "code": "prompts_code.jsonl", "train_wide": "prompts_train_wide.jsonl"}
CHECK_KINDS = {"gold": "maths_number", "tests": "asserts"}
Rec = dict[str, Any]


def handwritten() -> list[Rec]:
    rows: list[Rec] = []
    for i, p in enumerate(B.CODE_Q):
        rows.append({"id": f"cq{i:03d}", "category": "code_q", "prompt": p})
    for i, p in enumerate(B.BUILD_PLAN):
        rows.append({"id": f"bp{i:03d}", "category": "build_plan", "prompt": p})
    for i, (p, words) in enumerate(B.CREATIVE):
        rows.append({"id": f"cr{i:03d}", "category": "creative", "prompt": p, "target_words": words})
    for i, (p, gold) in enumerate(B.REASONING):
        r: Rec = {"id": f"rs{i:03d}", "category": "reasoning", "prompt": p}
        if gold is not None:
            r.update(gold=gold, check=CHECK_KINDS["gold"])
        rows.append(r)
    for r in rows:
        r.update(source="v31:handwritten", train_ok=True)
    return rows


def raw_rows(loader: str, data_dir: Path) -> list[Rec]:
    if loader in LOADER_FILES:
        path = data_dir / LOADER_FILES[loader]
        if not path.exists():
            raise SystemExit(f"missing {path} (the {loader} suite's data; pass --data-dir)")
        return C.read_jsonl(path)
    import pub  # evalsuite (on sys.path via common)

    return pub.load_pub(data_dir, loader)


def by_hash(rows: list[Rec], n: int, salt: str) -> list[Rec]:
    return sorted(rows, key=lambda r: C.stable_hash(salt + r["id"]))[:n]


def ref_row(category: str, loader: str, src: Rec, train_ok: bool) -> Rec:
    return {"id": f"{category[:2]}:{loader}:{src['id']}", "category": category,
            "ref": {"loader": loader, "id": src["id"]}, "source": f"evalsuite:{loader}", "train_ok": train_ok}


def referenced(data_dir: Path, everyday_source: str) -> list[Rec]:
    rows: list[Rec] = []
    for loader, n in CODE_WRITE.items():
        rows += [ref_row("code_write", loader, r, False) for r in by_hash(raw_rows(loader, data_dir), n, "v31cw")]
    pool = raw_rows(everyday_source, data_dir)
    if everyday_source == "train_wide":
        pool = [r for r in pool if r.get("category") in ("qa", "chat", "creative", "roleplay", "maths")]
    cats = Counter(r["category"] for r in pool)
    total = sum(cats.values())
    for cat in sorted(cats):  # proportional quota per source category, largest first gets the rounding
        quota = round(EVERYDAY_N * cats[cat] / total)
        rows += [ref_row("everyday", everyday_source, r, everyday_source == "train_wide")
                 for r in by_hash([r for r in pool if r["category"] == cat], quota, "v31ev")]
    return rows


def resolve(row: Rec, data_dir: Path, cache: dict[str, dict[str, Rec]]) -> Rec:
    """A ref row becomes a full row (prompt, gold/tests/target_words) read through the suite's loader."""
    if "ref" not in row:
        return row
    loader, sid = row["ref"]["loader"], row["ref"]["id"]
    if loader not in cache:
        cache[loader] = {r["id"]: r for r in raw_rows(loader, data_dir)}
    src = cache[loader].get(sid)
    if src is None:
        raise SystemExit(f"{row['id']}: {sid} not found in the {loader} loader")
    out = {**row, "prompt": src["prompt"], "sub_category": src.get("category")}
    if src.get("gold") is not None and loader in ("main", "train_wide"):
        out.update(gold=src["gold"], check=CHECK_KINDS["gold"])
    if loader == "code":
        out.update(tests=src["tests"], check=CHECK_KINDS["tests"])
    if src.get("target_words"):
        out["target_words"] = src["target_words"]
    return out


def load_pool(path: Path, data_dir: Path) -> list[Rec]:
    cache: dict[str, dict[str, Rec]] = {}
    return [resolve(r, data_dir, cache) for r in C.read_jsonl(path)]


def norm(text: str) -> str:
    return re.sub(r"\W+", " ", text.lower()).strip()


def check(path: Path, data_dir: Path) -> None:
    rows = load_pool(path, data_dir)
    ids = Counter(r["id"] for r in rows)
    dup_ids = [i for i, n in ids.items() if n > 1]
    # benchmark items share a fixed instruction template, so near-duplicates are checked on the new prompts
    heads = Counter(norm(r["prompt"])[:80] for r in rows if r["source"] == "v31:handwritten")
    near = [h for h, n in heads.items() if n > 1]
    print(json.dumps({"rows": len(rows), "by_category": dict(Counter(r["category"] for r in rows)),
                      "train_ok": sum(bool(r.get("train_ok")) for r in rows), "dup_ids": dup_ids,
                      "near_dup_heads": near[:5], "with_gold": sum("gold" in r for r in rows),
                      "with_tests": sum("tests" in r for r in rows)}, indent=1))
    if dup_ids or near:
        raise SystemExit("FAIL: duplicate ids or near-duplicate prompts")
    print("prompts_loop check passed")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default="~/.inkling-abl/tinker_lab")
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--everyday-source", choices=["main", "train_wide"], default="main")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    data_dir = Path(a.data_dir).expanduser()
    if a.check:
        check(Path(a.out), data_dir)
        return
    rows = handwritten() + referenced(data_dir, a.everyday_source)
    Path(a.out).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    print(f"wrote {len(rows)} rows to {a.out}: {dict(Counter(r['category'] for r in rows))}")


if __name__ == "__main__":
    main()
