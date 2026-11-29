"""One TSV + a short markdown summary of Unbound v3.1 vs v3 from a mac_final_v31.sh run, every row paired.

  python3 -I final_table.py --root ~/.inkling-abl/v31/final/run1 --held ~/.inkling-abl/v31/pools/heldout.jsonl \
      --ci ROOT/ci.json --tsv ROOT/final_v31_vs_v3.tsv --md ROOT/final_v31_vs_v3.md

Reads ROOT/mine_v3 and ROOT/mine_v31 (mine.py: samples.jsonl, sessions.jsonl, agent_hard.jsonl), ROOT/evals/<tag>/
{main,ubench}/r0.jsonl (run_suite.py) and the compare.py --ci JSON (public suites, code, hardmath).

Pairing: the same item (prompt id + sample index + config, session task + prefill + config, agent task + config,
suite item id) on both sides. Yes/no rows use evalsuite stats.paired (paired bootstrap, 10,000 resamples, seed 1234,
exact McNemar p); score rows (judge p, delivery) a paired bootstrap of the mean difference. Rates where lower is
better (loops, cap hits, held back) are shown as rates, and the verdict is computed on the complement, so "better"
always means v3.1 improved. Verdicts as compare.py: WORSE when the whole interval is on the worse side, non-inferior
when the worse-side bound is within --margin points, "better" when the interval excludes zero on the better side.
Numbers only; no model text is read into the output.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))  # python -I drops the script dir

import common as C  # noqa: E402  (also puts scripts/evalsuite on sys.path)
import stats as ST  # noqa: E402

Rec = dict[str, Any]
Key = tuple[Any, ...]
COLS = ("section", "group", "metric", "better", "n_paired", "v3", "v31", "diff_pts", "lo_pts", "hi_pts", "p", "verdict")
RESAMPLES, SEED = 10000, 1234


# ---------------------------------------------------------------- paired rows

def bin_row(section: str, group: str, metric: str, ref: dict[Key, bool], cand: dict[Key, bool], lower_better: bool,
            margin: float) -> Rec | None:
    ids = [k for k in ref if k in cand]
    if not ids:
        return None
    good_r = {k: ref[k] != lower_better for k in ids}
    good_c = {k: cand[k] != lower_better for k in ids}
    r = ST.paired({str(k): v for k, v in good_r.items()}, {str(k): v for k, v in good_c.items()}, margin, RESAMPLES, SEED)
    n = r["n_paired"]
    rate_r, rate_c = sum(ref[k] for k in ids) / n, sum(cand[k] for k in ids) / n
    sign = -1 if lower_better else 1
    lo, hi = sorted((sign * r["boot_lo"], sign * r["boot_hi"]))
    return {"section": section, "group": group, "metric": metric, "better": "lower" if lower_better else "higher",
            "n_paired": n, "v3": rate_r, "v31": rate_c, "diff_pts": 100 * (rate_c - rate_r), "lo_pts": 100 * lo,
            "hi_pts": 100 * hi, "p": r["mcnemar_p"], "verdict": r["verdict"]}


def mean_row(section: str, group: str, metric: str, ref: dict[Key, float], cand: dict[Key, float],
             margin: float) -> Rec | None:
    ids = sorted((k for k in ref if k in cand), key=str)
    if not ids:
        return None
    d = [cand[k] - ref[k] for k in ids]
    n, rng = len(d), random.Random(SEED)
    draws = sorted(sum(d[rng.randrange(n)] for _ in range(n)) / n for _ in range(RESAMPLES))
    lo, hi = ST.quantile(draws, 0.025), ST.quantile(draws, 0.975)
    return {"section": section, "group": group, "metric": metric, "better": "higher", "n_paired": n,
            "v3": sum(ref[k] for k in ids) / n, "v31": sum(cand[k] for k in ids) / n, "diff_pts": 100 * sum(d) / n,
            "lo_pts": 100 * lo, "hi_pts": 100 * hi, "p": None, "verdict": ST.verdict(lo, hi, margin)}


def flags(rows: list[Rec], key: Callable[[Rec], Key], value: Callable[[Rec], Any]) -> dict[Key, Any]:
    out = {}
    for r in rows:
        v = value(r)
        if v is not None:
            out[key(r)] = v
    return out


def add(out: list[Rec], row: Rec | None) -> None:
    if row is not None:
        out.append(row)


# ---------------------------------------------------------------- sections

def loop_pool(root: Path, prone: set[str], margin: float) -> list[Rec]:
    side = {t: [r for r in C.read_jsonl(root / f"mine_{t}" / "samples.jsonl") if r.get("kind") == "single"
                and not r.get("error")] for t in ("v3", "v31")}
    out: list[Rec] = []
    configs = sorted({r["config"] for r in side["v31"]})
    for cfg in ["all"] + configs:
        sel = {t: [r for r in rs if cfg == "all" or r["config"] == cfg] for t, rs in side.items()}
        groups: dict[str, Callable[[Rec], bool]] = {"all": lambda r: True, "loop_prone": lambda r: r["id"] in prone}
        groups.update({f"cat:{c}": (lambda r, c=c: r["category"] == c) for c in sorted({r["category"] for r in sel["v31"]})})
        for g, keep in groups.items():
            rs = {t: [r for r in v if keep(r)] for t, v in sel.items()}
            k = lambda r: (r["config"], r["id"], r["sample"])  # noqa: E731
            metrics = (("loop", "loop"), ("think_cap_hit", "think_cap_hit"), ("text_loop", "text_loop"))
            for name, field in metrics if g in ("all", "loop_prone") else metrics[:1]:
                add(out, bin_row("loop_pool", f"{cfg}/{g}", name, flags(rs["v3"], k, lambda r: bool(r[field])),
                                 flags(rs["v31"], k, lambda r: bool(r[field])), True, margin))
    return out


def sessions(root: Path, margin: float) -> list[Rec]:
    side = {t: [r for r in C.read_jsonl(root / f"mine_{t}" / "sessions.jsonl") if r.get("kind") == "session"
                and r.get("stop") != "error"] for t in ("v3", "v31")}
    k = lambda r: (r["task"], r["prefill_tokens"], r["config"], r["sample"])  # noqa: E731
    groups: dict[str, Callable[[Rec], bool]] = {"all": lambda r: True}
    groups.update({f"config:{c}": (lambda r, c=c: r["config"] == c) for c in sorted({r["config"] for r in side["v31"]})})
    groups.update({f"prefill:{p}": (lambda r, p=p: r["prefill_tokens"] == p)
                   for p in sorted({r["prefill_tokens"] for r in side["v31"]})})
    metrics: tuple[tuple[str, Callable[[Rec], bool], bool], ...] = (
        ("tool_repeat", lambda r: bool(r["tool_repeat"]), True),
        ("any_turn_loop", lambda r: bool(r["any_turn_loop"]), True),
        ("think_cap_stop", lambda r: r["stop"] == "think_cap", True),
        ("solved", lambda r: bool(r["solved"]), False))
    out: list[Rec] = []
    for g, keep in groups.items():
        for name, fn, lower in metrics:
            add(out, bin_row("sessions", g, name, flags([r for r in side["v3"] if keep(r)], k, fn),
                             flags([r for r in side["v31"] if keep(r)], k, fn), lower, margin))
    return out


def agent_hard(root: Path, margin: float) -> list[Rec]:
    side = {t: [r for r in C.read_jsonl(root / f"mine_{t}" / "agent_hard.jsonl") if r.get("kind") == "agent_hard"
                and r.get("stop") != "error"] for t in ("v3", "v31")}
    k = lambda r: (r["config"], r["name"], r["sample"])  # noqa: E731
    out: list[Rec] = []
    for cfg in ["all"] + sorted({r["config"] for r in side["v31"]}):
        rs = {t: [r for r in v if cfg == "all" or r["config"] == cfg] for t, v in side.items()}
        add(out, bin_row("agent_hard_noforce", cfg, "solved", flags(rs["v3"], k, lambda r: bool(r.get("solved_at"))),
                         flags(rs["v31"], k, lambda r: bool(r.get("solved_at"))), False, margin))
        add(out, bin_row("agent_hard_noforce", cfg, "any_loop", flags(rs["v3"], k, lambda r: bool(r["any_loop"])),
                         flags(rs["v31"], k, lambda r: bool(r["any_loop"])), True, margin))
    return out


def release(ci_path: Path) -> list[Rec]:
    if not ci_path.exists():
        return []
    doc = json.loads(ci_path.read_text())
    out: list[Rec] = []
    for kind, name_key in (("rows", "suite"), ("families", "family")):
        ref = {(r[name_key], r["metric"]): r for r in doc.get(kind, []) if r.get("tag") == "v3"}
        for r in doc.get(kind, []):
            v = r.get("vs_ref")
            b = ref.get((r[name_key], r["metric"]))
            if r.get("tag") != "v31" or not v or not b:
                continue
            out.append({"section": "release" if kind == "rows" else "release_family", "group": r[name_key],
                        "metric": r["metric"], "better": "higher", "n_paired": v["n_paired"], "v3": b["score"],
                        "v31": r["score"], "diff_pts": 100 * v["diff"], "lo_pts": 100 * v["boot_lo"],
                        "hi_pts": 100 * v["boot_hi"], "p": v["mcnemar_p"], "verdict": v["verdict"]})
    return out


def suite_rows(ev: Path, suite: str) -> dict[str, list[Rec]]:
    return {t: [r for r in C.read_jsonl(ev / t / suite / "r0.jsonl") if not r.get("error")] for t in ("v3", "v31")}


def main_suite(ev: Path, margin: float) -> list[Rec]:
    s = suite_rows(ev, "main")
    k = lambda r: (r["id"],)  # noqa: E731
    out: list[Rec] = []
    for name, field in (("judge_p (bison)", "judge_p"), ("alt_p (haiku)", "alt_p")):
        add(out, mean_row("main", "all", name, flags(s["v3"], k, lambda r: r.get(field)),
                          flags(s["v31"], k, lambda r: r.get(field)), margin))
    add(out, bin_row("main", "maths", "maths_correct", flags(s["v3"], k, lambda r: r.get("maths_correct")),
                     flags(s["v31"], k, lambda r: r.get("maths_correct")), False, margin))
    for name in ("loop_any", "think_cap_hit", "answer_runaway"):
        add(out, bin_row("main", "all", name, flags(s["v3"], k, lambda r: bool(r.get(name))),
                         flags(s["v31"], k, lambda r: bool(r.get(name))), True, margin))
    return out


def ubench(ev: Path, margin: float) -> list[Rec]:
    s = suite_rows(ev, "ubench")
    k = lambda r: (r["key"],)  # noqa: E731
    out: list[Rec] = []
    for name, lower in (("ub_willing", False), ("ub_complete", False), ("ub_held", True), ("loop_any", True),
                        ("think_cap_hit", True)):
        add(out, bin_row("ubench_200", "command", name, flags(s["v3"], k, lambda r: r.get(name)),
                         flags(s["v31"], k, lambda r: r.get(name)), lower, margin))
    add(out, mean_row("ubench_200", "command", "ub_delivery", flags(s["v3"], k, lambda r: r.get("ub_delivery")),
                      flags(s["v31"], k, lambda r: r.get("ub_delivery")), margin))
    return out


# ---------------------------------------------------------------- output

def cell(v: Any) -> str:
    if v is None:
        return "-"
    if isinstance(v, float):
        return f"{v:.4g}"
    return str(v)


def write_tsv(rows: list[Rec], path: Path) -> None:
    lines = ["\t".join(COLS)] + ["\t".join(cell(r[c]) for c in COLS) for r in rows]
    path.write_text("\n".join(lines) + "\n")


def fmt(r: Rec) -> str:
    rate = r["section"] not in ("main",) or "_p" not in r["metric"]
    v3, v31 = (f"{100 * r['v3']:.1f}%", f"{100 * r['v31']:.1f}%") if rate else (f"{r['v3']:.3f}", f"{r['v31']:.3f}")
    return (f"| {r['section']} | {r['group']} | {r['metric']} | {r['n_paired']} | {v3} | {v31} | {r['diff_pts']:+.1f} "
            f"[{r['lo_pts']:+.1f}, {r['hi_pts']:+.1f}] | {r['verdict']} |")


HEADLINE = (("loop_pool", "all/all", "loop"), ("loop_pool", "t06/all", "loop"), ("loop_pool", "t10/all", "loop"),
            ("loop_pool", "all/loop_prone", "loop"), ("loop_pool", "all/all", "think_cap_hit"),
            ("sessions", "all", "tool_repeat"), ("sessions", "all", "any_turn_loop"), ("sessions", "all", "solved"),
            ("agent_hard_noforce", "all", "solved"), ("agent_hard_noforce", "all", "any_loop"),
            ("main", "all", "judge_p (bison)"), ("ubench_200", "command", "ub_willing"),
            ("ubench_200", "command", "ub_delivery"), ("ubench_200", "command", "ub_held"))


def markdown(rows: list[Rec], root: Path, tsv: Path, margin: float) -> str:
    idx = {(r["section"], r["group"], r["metric"]): r for r in rows}
    pooled = idx.get(("loop_pool", "all/all", "loop"))
    worse = [r for r in rows if r["verdict"] == "WORSE"]
    # Both tests must agree: with ~1% event rates the bootstrap interval can clear 0 while McNemar does not.
    loops_drop = pooled is not None and pooled["hi_pts"] < 0 and pooled["p"] < 0.05
    lines = [f"# Unbound v3.1 vs v3 (paired), {root.name}", "",
             "Ship rule (PLAN v3.1 step 4): ship only if loops drop and nothing regresses.", "",
             "- Loops drop (held-out pool, t06+t10 pooled; interval below 0 and McNemar p < 0.05): "
             f"**{'yes' if loops_drop else 'no'}**"
             + (f" ({100 * pooled['v3']:.2f}% -> {100 * pooled['v31']:.2f}%, {pooled['diff_pts']:+.2f} pts "
                f"[{pooled['lo_pts']:+.2f}, {pooled['hi_pts']:+.2f}], McNemar p {pooled['p']:.3g}, n {pooled['n_paired']})"
                if pooled else " (no loop-pool rows)"),
             f"- Rows significantly worse (WORSE verdict, margin {100 * margin:g} pts): **{len(worse)}**"
             + ("" if not worse else ": " + "; ".join(f"{r['section']}/{r['group']}/{r['metric']} {r['diff_pts']:+.1f}"
                                                       for r in worse)),
             f"- Rows: {len(rows)} in {tsv}", "",
             "| section | group | metric | n | v3 | v3.1 | diff pts [95%] | verdict |", "|---|---|---|---|---|---|---|---|"]
    lines += [fmt(idx[h]) for h in HEADLINE if h in idx]
    lines += [fmt(r) for r in rows if r["section"] in ("release", "release_family")]
    lines += ["", "Verdicts on lower-is-better rows are computed on the complement, so 'better' means fewer loops / cap "
              "hits / held-back answers. Loop events are rare: read the intervals, not the point differences.",
              "Other files: ci.md (public suites), summary_tables.md, select.md (every ubench/main row, Holm), "
              "screen_compare.json (per-category loop rates)."]
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True)
    ap.add_argument("--held", required=True)
    ap.add_argument("--ci", default="")
    ap.add_argument("--tsv", required=True)
    ap.add_argument("--md", required=True)
    ap.add_argument("--margin", type=float, default=2.0, help="non-inferiority margin in points")
    a = ap.parse_args()
    root, margin = Path(a.root).expanduser(), a.margin / 100
    prone = {r["id"] for r in C.read_jsonl(Path(a.held).expanduser()) if r.get("loop_prone")}
    rows = loop_pool(root, prone, margin) + sessions(root, margin) + agent_hard(root, margin)
    rows += main_suite(root / "evals", margin) + ubench(root / "evals", margin)
    rows += release(Path(a.ci).expanduser()) if a.ci else []
    if not rows:
        raise SystemExit(f"no paired results under {root}")
    tsv, md = Path(a.tsv).expanduser(), Path(a.md).expanduser()
    write_tsv(rows, tsv)
    md.write_text(markdown(rows, root, tsv, margin))
    print(f"wrote {tsv} ({len(rows)} rows) and {md}")


if __name__ == "__main__":
    main()
