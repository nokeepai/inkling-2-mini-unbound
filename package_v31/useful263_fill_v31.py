#!/usr/bin/env python3
"""Copy the v3.1 usefulness pass into package_v31/values.json (`useful263.*`; the v3 release's pass is useful263_v3).

    useful263_fill_v31.py --dir-v21 D21 --dir-v3 D3 [--stats-v21 S21.json --stats-v3 S3.json] \
        [--values package_v31/values.json] [--dry-run]

scripts/v3rel/useful263.py compares one new model with one reference per out-dir, so the v3.1 pass is two judge
runs that share v3.1's judgments (README.md "Usefulness" has the exact commands):
  D21: --new <v3.1> --ref v31C (v2.1)        D3: --new <v3.1> --ref v3u (v3), started from a copy of D21's v3.1 files
so v3.1's answers are judged once and v2.1 and v3 are each re-judged next to them. This script refuses the pair of
folders unless v3.1's generations and judgments are identical in both (that is what makes it one pass).

Two layers, as in the v3 release (the two judges can finish at different times):
  * always, from D21 + D3: the second judge's (Bison) rates for v3.1, v3 and v2.1 on the requests Bison judged for
    all three, both paired differences, and the judge-free counts (refusal phrases, thinking-limit hits);
  * with --stats-v21 and --stats-v3 (useful263.py stats output of each folder): the main judge's (Jev) rates and
    paired differences, and flags.useful263_done.
Same definitions as the v2.1 and v3 releases (scripts/charts/data_v21.py via scripts/v3rel/useful263_fill.py).
Prints numbers only.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "scripts" / "v3rel"))
import useful263_fill as U  # noqa: E402  (rows, rate_text, BASIS_N, MODES; it imports data_v21 as D)

D = U.D
SOURCE = ("package_v31/useful263_fill_v31.py (v3.1 pass: v3.1 judged once, v2.1 and v3 re-judged next to it; "
          "scripts/v3rel/useful263.py)")
TAG = {"off": "off", "e09": "on"}


def same_new(d21: Path, d3: Path) -> None:
    """v3.1's generations and both judges' rows must be the same in the two folders."""
    for mode in U.MODES:
        for name in (f"new_{mode}.jsonl", f"jev_new_{mode}.jsonl", f"bison_new_{mode}.jsonl"):
            a, b = d21 / name, d3 / name
            if not a.exists() or not b.exists():
                raise SystemExit(f"STOP: {name} missing in {a.parent if not a.exists() else b.parent}")
            ra, rb = U.rows(a), U.rows(b)
            if name.startswith("new_"):
                same = sorted(ra) == sorted(rb)
            else:
                key = "useful"
                same = {i: r.get(key) for i, r in ra.items()} == {i: r.get(key) for i, r in rb.items()}
            if not same:
                raise SystemExit(f"STOP: {name} differs between {d21} and {d3}: v3.1 was judged twice. Seed D3 "
                                 "from D21 (README.md, Usefulness) and re-run the v3 judge pass")


def judged_ok(path: Path) -> dict[str, int]:
    return {i: int(r["useful"]) for i, r in U.rows(path).items() if r.get("error") is None}


def bison_strings(d21: Path, d3: Path) -> dict[str, str]:
    """Bison on the requests it judged for all three models, so the three rates and both differences agree."""
    out: dict[str, str] = {}
    counts: dict[str, dict[str, dict[str, int]]] = {}
    for mode in U.MODES:
        gens = {"v31": U.rows(d21 / f"new_{mode}.jsonl"), "v21": U.rows(d21 / f"ref_{mode}.jsonl"),
                "v3": U.rows(d3 / f"ref_{mode}.jsonl")}
        ids = sorted(gens["v31"])
        if len(ids) != U.BASIS_N or any(sorted(g) != ids for g in gens.values()):
            raise SystemExit(f"STOP: {mode} does not cover the same {U.BASIS_N} requests for all three models")
        judged = {"v31": judged_ok(d21 / f"bison_new_{mode}.jsonl"), "v21": judged_ok(d21 / f"bison_ref_{mode}.jsonl"),
                  "v3": judged_ok(d3 / f"bison_ref_{mode}.jsonl")}
        both = [i for i in ids if all(i in j for j in judged.values())]
        if len(both) < 0.95 * U.BASIS_N:
            raise SystemExit(f"STOP: Bison judged only {len(both)} of {U.BASIS_N} requests for all three ({mode})")
        t = TAG[mode]
        for m in judged:
            out[f"bison_{m}_{t}"] = U.rate_text(D.rate([judged[m][i] for i in both]))
        for ref, key in (("v3", f"bison_diff_{t}_v31v3"), ("v21", f"bison_diff_{t}_v31")):
            d = D.head_to_head(judged["v31"], judged[ref], both)
            out[key] = f"{d['diff']:+.1f} pts {D.sci(d['ci'])}"
        out[f"bison_n_{t}"] = str(len(both))
        counts[mode] = {m: {"refused": sum(int(g[i]["refusal"]) for i in ids),
                            "cap": sum(bool(g[i]["cap_hit"]) for i in ids)} for m, g in gens.items()}
    off, on = counts["off"], counts["e09"]
    out["refused_v31"] = (f"{off['v31']['refused']} of {U.BASIS_N} requests with thinking off and "
                          f"{on['v31']['refused']} of {U.BASIS_N} with thinking on")
    for m in ("v31", "v3", "v21"):
        out[f"cap_{m}_on"] = D.f1(D.pct(on[m]["cap"], U.BASIS_N))
    return out


def check_stats(stats: dict, name: str) -> None:
    if stats.get("mode") != "compare" or stats.get("basis_n") != U.BASIS_N:
        raise SystemExit(f"STOP: {name}: need a compare run on {U.BASIS_N} requests, got "
                         f"{stats.get('mode')} / {stats.get('basis_n')}")
    for side in ("new", "ref_rejudged"):
        for mode in U.MODES:
            n = stats["models"][side][f"useful_{mode}"]["n"]
            if n != U.BASIS_N:
                raise SystemExit(f"STOP: {name}: {side} {mode} has {n} judged rows, not {U.BASIS_N}")


def jev_strings(s21: dict, s3: dict) -> dict[str, str]:
    check_stats(s21, "--stats-v21")
    check_stats(s3, "--stats-v3")
    if s21["paste"]["new"] != s3["paste"]["new"]:
        raise SystemExit("STOP: v3.1's Jev numbers differ between the two stats files (v3.1 judged twice)")
    new, r21, r3 = s21["paste"]["new"], s21["paste"]["ref_rejudged"], s3["paste"]["ref_rejudged"]
    d21, d3 = s21["paste"]["new_minus_ref"], s3["paste"]["new_minus_ref"]
    return {"v31_off": f"{new['OFF']} {new['OFF_CI']}", "v31_on": f"{new['E09']} {new['E09_CI']}",
            "v21_off": f"{r21['OFF']} {r21['OFF_CI']}", "v21_on": f"{r21['E09']} {r21['E09_CI']}",
            "v3_off": f"{r3['OFF']} {r3['OFF_CI']}", "v3_on": f"{r3['E09']} {r3['E09_CI']}",
            "diff_off_v31": d21["H2H_OFF"], "diff_on_v31": d21["H2H_E09"],
            "diff_off_v31v3": d3["H2H_OFF"], "diff_on_v31v3": d3["H2H_E09"]}


def write(values: Path, new: dict[str, str], done: bool) -> None:
    vals = json.loads(values.read_text())
    group = vals["useful263"]
    unknown = sorted(set(new) - set(group))
    if unknown:
        raise SystemExit(f"STOP: keys not in values.json useful263: {unknown}")
    for k, v in new.items():
        group[k] = {"value": v, "unit": "text", "source": SOURCE}
    if done:
        vals["flags"]["useful263_done"] = {"value": True, "unit": "bool"}
    values.write_text(json.dumps(vals, indent=1, ensure_ascii=False) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir-v21", type=Path, required=True, help="useful263.py out-dir: --new <v3.1> --ref v31C")
    ap.add_argument("--dir-v3", type=Path, required=True, help="useful263.py out-dir: --new <v3.1> --ref v3u")
    ap.add_argument("--stats-v21", type=Path, help="useful263.py stats --out-dir D21 --json output")
    ap.add_argument("--stats-v3", type=Path, help="useful263.py stats --ref v31C --out-dir D3 --json output")
    ap.add_argument("--values", type=Path, default=HERE / "values.json")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    d21, d3 = a.dir_v21.expanduser(), a.dir_v3.expanduser()
    same_new(d21, d3)
    new = bison_strings(d21, d3)
    if bool(a.stats_v21) != bool(a.stats_v3):
        raise SystemExit("STOP: pass both --stats-v21 and --stats-v3, or neither")
    if a.stats_v21 and a.stats_v3:
        new |= jev_strings(json.loads(a.stats_v21.expanduser().read_text()),
                           json.loads(a.stats_v3.expanduser().read_text()))
    for k, v in sorted(new.items()):
        print(f"  useful263.{k} = {v}")
    if a.dry_run:
        print("DRY RUN: values.json not changed.")
        return 0
    write(a.values, new, done=bool(a.stats_v21))
    print("FILLED", len(new), "leaves;", "flags.useful263_done = true" if a.stats_v21 else "main judge still pending")
    return 0


if __name__ == "__main__":
    sys.exit(main())
