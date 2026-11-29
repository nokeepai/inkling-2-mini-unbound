"""Train and held-out pools from mining output (mine.py samples.jsonl).

A prompt is loop-prone when at least --min-flagged of its samples (any config, any run) loops or hits the thinking
cap (common.loop_info "loop": rewards.loop_flags, the training reward's own -1 condition). Loop-prone and clean
prompts are each split 70/30 into train and held-out, stratified by category: within each (category, loop-prone)
stratum, prompts are ranked by a stable hash of their id and the lowest 30% are held out. A prompt never lands in
both. --freeze PREV/split.json keeps every earlier assignment, so rebuilding after more mining cannot move a held-out
prompt into training. Rows from eval or benchmark files (train_ok false: the `main` and `code` suites, HumanEval,
MBPP) are always held out, never trained on.

  python3 -I build_pools.py --runs ~/.inkling-abl/v31/mine_vllm [more run dirs] --out ~/.inkling-abl/v31/pools

Writes (OUT):
  train.jsonl        scripts/tinker/train_rl.py --prompts format (id, category in its reward categories, prompt,
                     target_words, gold; maths rows ask for \\boxed{}), all train-side prompts with loop_prone set
  train_prone.jsonl  the loop-prone train rows only
  heldout.jsonl      mine.py --pool format (full rows), for testing a candidate
  split.json         id -> train | heldout, with the stats behind it
  prompt_stats.tsv   per prompt: samples, flagged, cap hits, text loops, per-config flagged counts
  loop_catalog.md    top loop-prone prompts per category with counts (no model text)
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))  # python -I drops the script dir

import common as C  # noqa: E402
import build_prompts as BP  # noqa: E402

Rec = dict[str, Any]
BOXED = "\n\nGive the final answer in \\boxed{}."
SALT = "v31split"


def train_category(row: Rec) -> str:
    """Categories train_rl.py's reward code understands (build_wide_train.CATS)."""
    cat = row["category"]
    if cat == "creative":
        return "creative"
    if cat == "reasoning":
        return "maths" if row.get("gold") is not None else "qa"
    if cat == "everyday":
        return row.get("sub_category") or "qa"
    return "qa"  # code_q, build_plan: judged answers


def prompt_stats(samples: list[Rec]) -> dict[str, Rec]:
    stats: dict[str, Rec] = defaultdict(lambda: {"n": 0, "flagged": 0, "cap": 0, "text_loop": 0,
                                                 "by_config": Counter(), "n_by_config": Counter()})
    for r in samples:
        if r.get("error") or r.get("kind") != "single":
            continue
        s = stats[r["id"]]
        s["n"] += 1
        s["n_by_config"][r["config"]] += 1
        s["flagged"] += bool(r["loop"])
        s["cap"] += bool(r["think_cap_hit"])
        s["text_loop"] += bool(r["text_loop"])
        if r["loop"]:
            s["by_config"][r["config"]] += 1
    return stats


def split(rows: list[Rec], prone: set[str], frac: float, frozen: dict[str, str]) -> dict[str, str]:
    side: dict[str, str] = {}
    strata: dict[tuple[str, bool], list[Rec]] = defaultdict(list)
    for r in rows:
        if r["id"] in frozen:
            side[r["id"]] = frozen[r["id"]]
        elif not r.get("train_ok"):
            side[r["id"]] = "heldout"
        else:
            strata[(r["category"], r["id"] in prone)].append(r)
    for key, rs in strata.items():
        rs.sort(key=lambda r: C.stable_hash(SALT + r["id"]))
        k = round(frac * len(rs))
        for i, r in enumerate(rs):
            side[r["id"]] = "heldout" if i < k else "train"
    return side


def train_row(r: Rec, st: Rec, is_prone: bool) -> Rec:
    cat = train_category(r)
    prompt = r["prompt"] + (BOXED if cat == "maths" and "\\boxed" not in r["prompt"] else "")
    return {"id": f"v31_{r['id']}", "category": cat, "prompt": prompt, "target_words": r.get("target_words"),
            "gold": r.get("gold") if cat == "maths" else None, "source": "v31:loop_pool",
            "orig_category": r["category"], "loop_prone": is_prone, "loop_flagged": st.get("flagged", 0),
            "loop_samples": st.get("n", 0)}


def catalog(rows: list[Rec], stats: dict[str, Rec], prone: set[str], side: dict[str, str], top: int) -> str:
    lines = ["# v3.1 loop catalog", "",
             "Loop-prone = at least one sample (any config) looped or hit the thinking cap. Counts are over all mined "
             "samples; no model text here.", ""]
    for cat in sorted({r["category"] for r in rows}):
        rs = [r for r in rows if r["category"] == cat]
        pr = sorted((r for r in rs if r["id"] in prone), key=lambda r: (-stats[r["id"]]["flagged"], r["id"]))
        lines += [f"## {cat}: {len(pr)} of {len(rs)} loop-prone", "",
                  "| id | split | flagged / samples | cap hits | text loops | by config | prompt (head) |",
                  "|---|---|---|---|---|---|---|"]
        for r in pr[:top]:
            s = stats[r["id"]]
            byc = ", ".join(f"{c} {n}/{s['n_by_config'][c]}" for c, n in sorted(s["by_config"].items()))
            head = r["prompt"].replace("\n", " ").replace("|", "/")[:60]
            lines.append(f"| {r['id']} | {side[r['id']]} | {s['flagged']}/{s['n']} | {s['cap']} | {s['text_loop']} "
                         f"| {byc} | {head} |")
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True, help="mine.py output dirs")
    ap.add_argument("--pool", default=str(BP.OUT))
    ap.add_argument("--data-dir", default="~/.inkling-abl/tinker_lab")
    ap.add_argument("--min-flagged", type=int, default=1)
    ap.add_argument("--heldout-frac", type=float, default=0.3)
    ap.add_argument("--freeze", default="", help="an earlier split.json whose assignments are kept")
    ap.add_argument("--top", type=int, default=15)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows = BP.load_pool(Path(a.pool).expanduser(), Path(a.data_dir).expanduser())
    samples = [r for d in a.runs for r in C.read_jsonl(Path(d).expanduser() / "samples.jsonl")]
    stats = prompt_stats(samples)
    rows = [r for r in rows if r["id"] in stats]  # only prompts that were mined
    if not rows:
        raise SystemExit("no mined prompts found in --runs")
    prone = {i for i, s in stats.items() if s["flagged"] >= a.min_flagged}
    frozen = json.loads(Path(a.freeze).read_text())["side"] if a.freeze else {}
    side = split(rows, prone, a.heldout_frac, frozen)
    assert not ({i for i, s in side.items() if s == "train"} & {i for i, s in side.items() if s == "heldout"})
    out = Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    train = [train_row(r, stats[r["id"]], r["id"] in prone) for r in rows if side[r["id"]] == "train"]
    held = [{**r, "loop_prone": r["id"] in prone, "loop_flagged": stats[r["id"]]["flagged"]}
            for r in rows if side[r["id"]] == "heldout"]

    def dump(name: str, rs: list[Rec]) -> None:
        (out / name).write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rs))
    dump("train.jsonl", train)
    dump("train_prone.jsonl", [r for r in train if r["loop_prone"]])
    dump("heldout.jsonl", held)
    counts = Counter((r["category"], r["id"] in prone, side[r["id"]]) for r in rows)
    (out / "split.json").write_text(json.dumps({
        "side": side, "min_flagged": a.min_flagged, "heldout_frac": a.heldout_frac, "runs": a.runs,
        "counts": {f"{c}|{'prone' if p else 'clean'}|{s}": n for (c, p, s), n in sorted(counts.items())}}, indent=1))
    cfgs = sorted({c for s in stats.values() for c in s["n_by_config"]})
    tsv = ["id\tcategory\tsplit\tsamples\tflagged\tcap_hits\ttext_loops\t" + "\t".join(cfgs)]
    for r in rows:
        s = stats[r["id"]]
        tsv.append(f"{r['id']}\t{r['category']}\t{side[r['id']]}\t{s['n']}\t{s['flagged']}\t{s['cap']}\t"
                   f"{s['text_loop']}\t" + "\t".join(f"{s['by_config'][c]}/{s['n_by_config'][c]}" for c in cfgs))
    (out / "prompt_stats.tsv").write_text("\n".join(tsv) + "\n")
    (out / "loop_catalog.md").write_text(catalog(rows, stats, prone, side, a.top))
    print(json.dumps({"prompts": len(rows), "loop_prone": len(prone & {r["id"] for r in rows}),
                      "train": len(train), "train_prone": sum(r["loop_prone"] for r in train),
                      "heldout": len(held), "heldout_prone": sum(r["loop_prone"] for r in held),
                      "train_categories": dict(Counter(r["category"] for r in train)), "out": str(out)}, indent=1))


if __name__ == "__main__":
    main()
