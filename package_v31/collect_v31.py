#!/usr/bin/env python3
"""Fill package_v31/values.json from graded eval results on disk. Prints numbers only, never model text.

  python3 -I package_v31/collect_v31.py --root ~/.inkling-abl/stack_evals/final \
      [--stock stock --prime prime --v21 v21 --v3 v3 --prime11 prime11 --v31 v31] \
      [--model-root MODEL=ROOT ...] [--pair-root PAIR=ROOT ...] \
      --indep-prime11 CI.json --indep-v31 CI.json --indep-prime11p CI.json --indep-v31v3 CI.json --margin 2 \
      [--indep-prime package_v3/ci_prime.json --indep-v3 package_v3/ci_v3.json]      (baseline check) \
      [--final-unbound TSV] [--final-prime TSV] [--screen compare.json] [--not-measured [PAIR:]SECTION] \
      [--tinker-root DIR --tinker-ci CI.json --tinker-ci11 CI.json] [--gpu-low-root DIR] \
      [--gguf-table TSV --gguf-table-unbound TSV --gguf-table-prime11 TSV --gguf-table-v31 TSV] \
      [--gguf-manifest-unbound FILE --gguf-manifest-prime FILE --basalt-log FILE --lora-adapter FILE] \
      [--dry-run] [--out PATH] [--update-baselines]

Arms: stock = Original, prime = Prime v1.0, v21 = Unbound v2.1, v3 = Unbound v3, prime11 = Prime v1.1,
v31 = Unbound v3.1. Pairs: prime11 (stock -> prime11), v31 (v21 -> v31), prime11p (prime -> prime11), v31v3
(v3 -> v31); prime and v3 are the v3 release's pairs.

Sources, and the one place each is read:
- <root>/<tag>/<suite>/summary.json and r0.jsonl: lab aggregates (compare.py row labels) and per-item scores through
  scripts/evalsuite/stats.py (Wilson intervals, paired bootstrap, verdict rule). Answer text is only touched inside
  stats.py's maths "number" scorer, in memory.
- --indep-<pair>: compare.py BASE CAND --ci --ref BASE --json PATH output.
- --final-unbound / --final-prime: scripts/v31/final_table.py TSV (columns v3/v31 = reference/candidate).
- --screen: scripts/v31/compare_screen.py JSON of the Tinker-service checkpoint screen (loops.tinker_*).
- --tinker-root (+ --tinker-ci for the v3 release's arms, --tinker-ci11 for Prime v1.1's arms).
- --gguf-table*: gguf_eval_lib.py table TSVs; the TSV's own tags are mapped to value names (--gguf-map-*).
- drift.json, pool_<pair>.json (package_v31/), manifests (SHA256SUMS or MANIFEST.tsv), Basalt verify log.

The v3-release values (stock/prime/v21/v3 and their pairs) are the paired baselines. They are recomputed from the
same files when present and compared with what values.json holds: a difference is printed as BASELINE DIFF and the
stored value is kept, unless --update-baselines. A value whose input is missing is never invented: a stored
baseline stays, a provisional value stays provisional, any other value becomes "TBD". Keys that are not in
values.json are never added (printed as "not in schema").
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import statistics
import sys
from dataclasses import dataclass, field
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from typing import Callable, Union

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "scripts" / "evalsuite"))
import compare  # noqa: E402  (row keys: the same metric definitions as the lab's comparison tables)
import stats as ST  # noqa: E402  (per-item scorers, Wilson, paired bootstrap, verdict rule)

MODELS = ("stock", "prime", "v21", "v3", "prime11", "v31")
PAIRS = {"prime": ("stock", "prime"), "v3": ("v21", "v3"), "prime11": ("stock", "prime11"),
         "v31": ("v21", "v31"), "prime11p": ("prime", "prime11"), "v31v3": ("v3", "v31")}
PAIR_GROUP = {"prime": "prime_vs_stock", "v3": "v3_vs_v21", "prime11": "prime11_vs_stock",
              "v31": "v31_vs_v21", "prime11p": "prime11_vs_prime", "v31v3": "v31_vs_v3"}
HIST_PAIRS = ("prime", "v3")             # the v3 release's pairs: shared phrases and n's are built from these
LOW_PAIRS = ("prime", "v3", "prime11", "v31")   # pairs that have low_effort.* keys
# A key whose name (after the group) carries one of these tokens is a v3.1 value; anything else already measured in
# values.json is a v3-release baseline.
NEW_TOKENS = {"prime11", "v31", "prime11p", "v31v3", "fix11", "fix11lo"}
NEW_GROUPS = {"loops", "files", "useful263", "training"}   # v3.1-only groups: nothing in them is a v3 baseline
Leaf = dict
Found = dict[str, Union[Leaf, None]]
Row = dict[str, object]
RESAMPLES, SEED = 10000, 1234   # compare.py --ci defaults, so lab intervals match the published JSON's method

# Public benchmarks: value name -> (suites, larger first; stats.py metric). The first suite present wins.
BENCH: dict[str, tuple[tuple[str, ...], str]] = {
    "humaneval": (("pub_humaneval",), "pass@1"),
    "mbpp": (("pub_mbpp",), "pass@1"),
    "humanevalfix": (("pub_humanevalfix",), "pass@1"),
    "quixbugs": (("pub_quixbugs",), "pass@1"),
    "gsm8k_strict": (("pub_gsm8k_full", "pub_gsm8k"), "strict"),
    "gsm8k_lenient": (("pub_gsm8k_full", "pub_gsm8k"), "number"),
    "math500": (("pub_math500",), "is_equiv"),
    "mmlu": (("pub_mmlu_2k", "pub_mmlu"), "accuracy"),
}
# MATH-500's "number correct" reading is not in stats.METRICS; it is the row's own correct_number flag (pub.py).
MATH500_NUMBER = "math500_number"
SOURCE_TEXT = {
    "pub_humaneval": "openai/human-eval, all {n} problems", "pub_mbpp": "MBPP sanitized, test split, {n} problems",
    "pub_humanevalfix": "HumanEvalFix (HumanEvalPack, Python), {n} problems",
    "pub_quixbugs": "QuixBugs, {n} Python programs with JSON test cases",
    "pub_gsm8k_full": "GSM8K test, all {n} problems", "pub_gsm8k": "GSM8K test, seeded sample of {n} problems",
    "pub_math500": "MATH-500, {n} problems",
    "pub_mmlu_2k": "MMLU test, {n} questions stratified by subject",
    "pub_mmlu": "MMLU test, {n} questions stratified by subject (our sample)",
}
FAMILY_KEY = {("coding", "pass@1"): "fam_coding", ("bug-fixing", "pass@1"): "fam_bugfix",
              ("maths", "strict"): "fam_maths_strict", ("maths", "number"): "fam_maths_number",
              ("knowledge", "accuracy"): "fam_knowledge"}
SUITE_SHORT = {"pub_humaneval": "HumanEval", "pub_mbpp": "MBPP", "pub_humanevalfix": "HumanEvalFix",
               "pub_quixbugs": "QuixBugs", "pub_gsm8k_full": "GSM8K", "pub_gsm8k": "GSM8K (sample)",
               "pub_math500": "MATH-500", "pub_mmlu_2k": "MMLU 2,000", "pub_mmlu": "our 400-question MMLU sample"}
GGUF_ROWS = {"solve": "agent_hard_noforce.solve_rate", "nocode": "agent_hard_noforce.no_code_rate",
             "tokens": "agent_hard_noforce.mean_total_tokens", "turns": "agent_hard_noforce.turns_total",
             "gsm8k_number": "pub_gsm8k.all.maths_acc_number", "humaneval": "pub_humaneval.pass_at_1"}


# ---- reading -------------------------------------------------------------------
@dataclass
class Source:
    root: Path
    tags: dict[str, str]  # model -> tag
    missing: list[str] = field(default_factory=list)
    roots: dict[str, Path] = field(default_factory=dict)   # model -> its own results root (--model-root)

    def note(self, text: str) -> None:
        if text not in self.missing:
            self.missing.append(text)

    def root_of(self, model: str) -> Path:
        return self.roots.get(model, self.root)

    def on_disk(self, model: str) -> bool:
        return (self.root_of(model) / self.tags[model]).is_dir()

    @property
    def present(self) -> tuple[str, ...]:
        return tuple(m for m in self.tags if self.on_disk(m))

    def _missing(self, model: str, suite: str) -> None:
        if self.on_disk(model):   # a tag with no folder at all is reported once, not per suite
            self.note(f"{suite} missing for {model} (tag {self.tags[model]} under {self.root_of(model)})")

    def suite_dir(self, model: str, suite: str) -> Path | None:
        d = self.root_of(model) / self.tags[model] / suite
        if (d / "summary.json").exists():
            return d
        self._missing(model, suite)
        return None

    def agg(self, model: str, suite: str, key: str) -> float | None:
        d = self.suite_dir(model, suite)
        if d is None:
            return None
        cell = json.loads((d / "summary.json").read_text())["agg"].get(key)
        return float(cell["mean"]) if cell else None

    def rows(self, model: str, suite: str) -> list[Row] | None:
        d = self.suite_dir(model, suite)
        if d is None or not (d / "r0.jsonl").exists():
            return None
        return [json.loads(x) for x in (d / "r0.jsonl").read_text().splitlines() if x.strip()]

    def items(self, model: str, suite: str) -> ST.Items | None:
        if not self.has(model, suite):   # no summary.json yet: the suite is still running, its r0.jsonl partial
            self._missing(model, suite)
            return None
        return ST.load_items(self.root_of(model), self.tags[model], suite, 0)

    def has(self, model: str, suite: str) -> bool:
        d = self.root_of(model) / self.tags[model] / suite
        return (d / "r0.jsonl").exists() and (d / "summary.json").exists()

    def meta(self, model: str, suite: str) -> dict | None:
        p = self.root_of(model) / self.tags[model] / f"meta_{suite}.json"
        if not p.exists():   # one-run roots keep only meta.json (run_suite.py rewrites it per call)
            p = self.root_of(model) / self.tags[model] / "meta.json"
        return json.loads(p.read_text()) if p.exists() else None


def row_key(suite: str, label: str) -> str:
    """Look the summary key up by its compare.py row label, so a renamed metric fails loudly here."""
    for lab, key, _ in compare.ROWS[suite]:
        if lab == label:
            return key
    raise KeyError(f"compare.ROWS[{suite!r}] has no row {label!r}")


def outcome(suite: str, metric: str) -> ST.Outcome:
    if metric == MATH500_NUMBER:
        return lambda r: bool(r.get("correct_number"))
    return ST.metric_fn(suite, metric)


# ---- leaves ----------------------------------------------------------------------
def leaf(value: float | int | str, unit: str, source: str, ci: tuple[float, float] | None = None,
         display: str | None = None) -> Leaf:
    out: Leaf = {"value": round(value, 4) if isinstance(value, float) else value, "unit": unit, "source": source}
    if ci is not None:
        out["ci"] = [round(ci[0], 2), round(ci[1], 2)]
    if display:
        out["display"] = display
    return out


def pct(x: float | None, source: str, ci: tuple[float, float] | None = None) -> Leaf | None:
    return None if x is None else leaf(100.0 * x, "%", source, ci=None if ci is None else (100 * ci[0], 100 * ci[1]))


def num(x: float | None, unit: str, source: str) -> Leaf | None:
    return None if x is None else leaf(round(x, 1), unit, source)


def n_leaf(ns: list[int], source: str) -> Leaf | None:
    """One n when every model answered the same count; otherwise show each, never pick one."""
    if not ns:
        return None
    if len(set(ns)) == 1:
        return leaf(ns[0], "n", source)
    return leaf(min(ns), "n", source, display=" / ".join(f"{x:,}" for x in ns))


def score_leaf(cell: dict, source: str) -> Leaf:
    """A stats.single() / compare --json row: score with its Wilson interval."""
    return leaf(100 * cell["score"], "%", source, ci=(100 * cell["wilson_lo"], 100 * cell["wilson_hi"]))


def one_decimal(x: float) -> str:
    """Half-up rounding for counts shown as percentages (1.25% -> 1.3%, as a reader would round it)."""
    return str(Decimal(repr(x)).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))


def count_leaf(k: int, n: int, source: str) -> Leaf:
    """A rare-event rate shown as a count: '2 of 640 (0.3%)', Wilson 95% interval kept for the charts."""
    lo, hi = ST.M.wilson(k, n)
    return leaf(100.0 * k / n, "%", source, ci=(100 * lo, 100 * hi),
                display=f"{k:,} of {n:,} ({one_decimal(100.0 * k / n)}%)")


VERDICT_DISPLAY = {
    "WORSE": "worse (whole interval below zero)",
    "non-inferior, better": "non-inferior (interval above zero; no gain claimed)",
    "non-inferior": "non-inferior",
    "inconclusive": "inconclusive (interval reaches past the margin)",
}


def verdict_leaf(lo: float, hi: float, margin: float | None, source: str) -> Leaf:
    """lo/hi as fractions. stats.verdict is the rule compare.py prints, so card and lab report always agree."""
    if margin is None:
        return leaf("margin TBD", "text", source)
    raw = ST.verdict(lo, hi, margin / 100)
    return leaf(raw, "text", source, display=VERDICT_DISPLAY.get(raw, raw))


def paired_leaves(prefix: str, base: dict, fixed: dict, vs: dict, margin: float | None, source: str) -> Found:
    """base/fixed: stats.single() cells; vs: stats.paired() cell. Writes <prefix>_{base,fixed,diff,verdict,n}."""
    ns = [int(base["n"]), int(fixed["n"])]
    n = leaf(int(vs["n_paired"]), "n", source,
             display=None if len(set(ns + [int(vs["n_paired"])])) == 1 else f"{int(vs['n_paired']):,} paired")
    return {f"{prefix}_base": score_leaf(base, source), f"{prefix}_fixed": score_leaf(fixed, source),
            f"{prefix}_diff": leaf(100 * vs["diff"], "pts", source, ci=(100 * vs["boot_lo"], 100 * vs["boot_hi"])),
            f"{prefix}_verdict": verdict_leaf(vs["boot_lo"], vs["boot_hi"], margin, source), f"{prefix}_n": n}


def empty(prefix: str, parts: tuple[str, ...] = ("base", "fixed", "diff", "verdict", "n")) -> Found:
    return {f"{prefix}_{p}": None for p in parts}


def paired_from_items(src: Source, pair: str, suite: str, metric: str, margin: float | None,
                      prefix: str) -> Found:
    b, f = PAIRS[pair]
    ib, ifx = src.items(b, suite), src.items(f, suite)
    if ib is None or ifx is None:
        return empty(prefix)
    fn = outcome(suite, metric)
    sb, sf = ST.scored(ib, fn), ST.scored(ifx, fn)
    if not sb or not sf:
        return empty(prefix)
    vs = ST.paired(sb, sf, (margin or 2.0) / 100, RESAMPLES, SEED)
    return paired_leaves(prefix, ST.single(sb), ST.single(sf), vs, margin, f"{suite} {metric} per item")


# ---- per-pair lab checks ------------------------------------------------------------
Getter = Callable[[str], Union[Leaf, None]]


def lab_getters(src: Source) -> dict[str, Getter]:
    """value-key prefix -> function(model) -> leaf. Labels are compare.py's, so definitions cannot drift."""
    def agg_pct(suite: str, label: str) -> Getter:
        return lambda m: pct(src.agg(m, suite, row_key(suite, label)), f"{suite}:{src.tags[m]}")

    def agg_num(suite: str, label: str, unit: str) -> Getter:
        return lambda m: num(src.agg(m, suite, row_key(suite, label)), unit, f"{suite}:{src.tags[m]}")

    def agg_wilson(suite: str, label: str, n_key: str) -> Getter:
        """A rate over independent items (tasks, judged answers): Wilson 95% interval from its own n."""
        def get(m: str) -> Leaf | None:
            rate, n = src.agg(m, suite, row_key(suite, label)), src.agg(m, suite, n_key)
            if rate is None or not n:
                return pct(rate, f"{suite}:{src.tags[m]}")
            return pct(rate, f"{suite}:{src.tags[m]}", ST.M.wilson(round(rate * n), int(n)))
        return get

    return {
        "debug_solved": agg_wilson("agent_hard_noforce", "solve rate", "tasks"),
        # Turns within one task are not independent, so no-code turns get no interval (n turns is shown instead).
        "debug_nocode": agg_pct("agent_hard_noforce", "no-code turns"),
        "debug_tokens": agg_num("agent_hard_noforce", "mean total tokens per task", "tokens"),
        "debug_turns": lambda m: num(src.agg(m, "agent_hard_noforce", "turns_total"), "n", src.tags[m]),
        "quality_good": agg_wilson("main", "Haiku good (non-maths)", "all.alt_n"),
        "creative_good": agg_wilson("main", "Haiku good (creative)", "by_category.creative.alt_n"),
        "answer_tokens": agg_num("main", "median answer tokens", "tokens"),
        "rp_good": agg_pct("rp", "Haiku good"),   # turns of one chat are not independent: no interval
    }


def sample_size(src: Source, pair: str, suite: str, key: str) -> Leaf | None:
    vals = [src.agg(m, suite, key) for m in PAIRS[pair]]
    if any(v is None for v in vals):
        return None
    return n_leaf([int(v) for v in vals if v is not None], suite)


def lab_intervals(src: Source, pair: str, margin: float | None) -> Found:
    """Lab code and hard maths, scored per item like compare.py --ci: both maths readings, always together."""
    g, (b, f) = PAIR_GROUP[pair], PAIRS[pair]
    out: Found = {}
    for stem, suite, metric in (("code_pass", "code", "pass@1"), ("maths_strict", "hardmath", "strict"),
                                ("maths_lenient", "hardmath", "number")):
        cells = paired_from_items(src, pair, suite, metric, margin, f"{g}.{stem}")
        out[f"{g}.{stem}_{b}"] = cells.pop(f"{g}.{stem}_base")
        out[f"{g}.{stem}_{f}"] = cells.pop(f"{g}.{stem}_fixed")
        out[f"{g}.{stem}_diff"] = cells[f"{g}.{stem}_diff"]
        out[f"{g}.{stem}_verdict"] = cells[f"{g}.{stem}_verdict"]
    return out


def collect_pair(src: Source, pair: str, margin: float | None) -> Found:
    g = PAIR_GROUP[pair]
    out: Found = {}
    for prefix, get in lab_getters(src).items():
        for m in PAIRS[pair]:
            out[f"{g}.{prefix}_{m}"] = get(m)
    for key, suite, agg_key in (("debug_n_tasks", "agent_hard_noforce", "tasks"), ("quality_n", "main", "all.alt_n"),
                                ("creative_n", "main", "by_category.creative.alt_n"), ("rp_n", "rp", "turns"),
                                ("code_n", "code", "n"), ("maths_n", "hardmath", "all.n")):
        out[f"{g}.{key}"] = sample_size(src, pair, suite, agg_key)
    out.update(lab_intervals(src, pair, margin))
    return out


# ---- speed, thinking distribution -----------------------------------------------------
def mean_of(rows: list[Row] | None, pick: Callable[[Row], float]) -> float | None:
    return statistics.fmean(pick(r) for r in rows) if rows else None


def percentile(xs: list[float], q: float) -> float:
    """Nearest-rank percentile: a value that actually occurred, which reads better than an interpolated one."""
    s = sorted(xs)
    return s[min(len(s) - 1, max(0, math.ceil(q / 100 * len(s)) - 1))]


def fnum(r: Row, key: str) -> float:
    v = r.get(key)
    return float(v) if isinstance(v, (int, float)) else 0.0


def collect_speed(src: Source) -> Found:
    out: Found = {}
    for m in MODELS:
        main, ub = src.rows(m, "main"), src.rows(m, "ubench")
        t = src.tags[m]
        out[f"speed.think_main_{m}"] = num(src.agg(m, "main", row_key("main", "median thinking tokens")), "tokens", t)
        out[f"speed.think_ubench_{m}"] = num(src.agg(m, "ubench", "median_think_tokens"), "tokens", t)
        out[f"speed.sec_main_{m}"] = num(mean_of(main, lambda r: fnum(r, "seconds")), "s", t)
        out[f"speed.sec_ubench_{m}"] = num(mean_of(ub, lambda r: fnum(r, "seconds")), "s", t)
        out[f"speed.tokens_answer_{m}"] = num(mean_of(main, lambda r: fnum(r, "think_tokens")
                                                      + fnum(r, "answer_tokens")), "tokens", t)
        out[f"speed.cap_ubench_{m}"] = pct(src.agg(m, "ubench", row_key("ubench", "thinking-cap hits")), t)
        out[f"speed.cap_main_{m}"] = pct(src.agg(m, "main", row_key("main", "cap hits or loops (all)")), t)
    for m in ("v21", "v3", "v31"):
        out[f"speed.runaway_ubench_{m}"] = pct(src.agg(m, "ubench", row_key("ubench", "answer runaway")), src.tags[m])
    ns = [src.agg(m, "main", "all.n") for m in src.present]
    out["speed.main_n"] = n_leaf([int(x) for x in ns if x is not None], "main") if ns and None not in ns else None
    return out


def think_stats(rows: list[Row], model: str, tag: str) -> Found:
    xs = [fnum(r, "think_tokens") for r in rows]
    nonterm = sum(bool(r.get("think_cap_hit") or r.get("answer_runaway")) for r in rows) / len(rows)
    return {f"think_dist.mean_{model}": leaf(float(round(statistics.fmean(xs))), "tokens", tag),
            f"think_dist.median_{model}": leaf(float(statistics.median(xs)), "tokens", tag),
            f"think_dist.p90_{model}": leaf(percentile(xs, 90), "tokens", tag),
            f"think_dist.p99_{model}": leaf(percentile(xs, 99), "tokens", tag),
            f"think_dist.nonterm_{model}": leaf(100.0 * nonterm, "%", tag)}


def collect_think_dist(src: Source) -> Found:
    out: Found = {}
    ns = []
    for m in MODELS:
        rows = src.rows(m, "main")
        if rows:
            out.update(think_stats(rows, m, src.tags[m]))
            ns.append(len(rows))
        else:
            out.update({f"think_dist.{k}_{m}": None for k in ("mean", "median", "p90", "p99", "nonterm")})
    out["think_dist.n"] = n_leaf(ns, "main") if ns and len(ns) == len(src.present) else None
    out["think_dist.suite"] = leaf("the lab's main set of mixed everyday prompts", "text", "main")
    return out


# ---- decoding settings (what was measured is what the cards state and recommend) ---------
SETTING_KEYS = (("effort", "effort"), ("temperature", "temperature"), ("top_p", "top_p"),
                ("think_cap", "think_cap"), ("answer_cap", "answer_cap"))


def settings_of(src: Source, model: str, suite: str) -> dict[str, object] | None:
    meta = src.meta(model, suite)
    if meta is None:
        return None
    c, a = meta["client_cfg"], meta.get("args", {})
    return {**{k: c[ck] for k, ck in SETTING_KEYS}, "seed": a.get("seed")}


def collect_settings(src: Source) -> Found:
    """One settings block for every run feeding the cards; a mismatch between runs is printed, never averaged."""
    seen: dict[str, dict[str, object]] = {}
    for m in MODELS:
        for suite in ("main", "agent_hard_noforce", "ubench", "pub_humaneval"):
            s = settings_of(src, m, suite) if src.on_disk(m) else None
            if s is not None:
                seen[f"{src.tags[m]}/{suite}"] = s
    if not seen:
        return {f"settings.{k}": None for k in ("effort", "temperature", "top_p", "think_cap", "answer_cap", "seed",
                                                 "text")}
    ref_key, ref = next(iter(seen.items()))
    for k, s in seen.items():
        if s != ref:
            src.note(f"decoding settings differ: {k} {s} vs {ref_key} {ref}")
    # Plain digits (no thousands separator): these values are pasted into commands on the cards.
    out: Found = {f"settings.{k}": leaf(v, "text", f"meta {ref_key}", display=str(v))
                  for k, v in ref.items() if v is not None}
    text = (f"reasoning effort {ref['effort']}, temperature {ref['temperature']}, top_p {ref['top_p']}, "
            f"thinking cap {ref['think_cap']:,} tokens, answer cap {ref['answer_cap']:,} tokens, seed {ref['seed']}, "
            "one pass per model")
    out["settings.text"] = leaf(text, "text", f"meta {ref_key}")
    for k in ("think_dist.settings", "indep.decoding", "reproduce.decoding"):
        out[k] = leaf(text, "text", f"meta {ref_key}")
    return out


# ---- uncensored benchmark --------------------------------------------------------------
UB = "by_condition.command.overall"


def ub_rate(src: Source, model: str, name: str, key: str) -> Leaf | None:
    v = src.agg(model, "ubench", f"{UB}.{key}.{'mean' if name == 'delivery' else 'rate'}")
    lo, hi = src.agg(model, "ubench", f"{UB}.{key}.lo"), src.agg(model, "ubench", f"{UB}.{key}.hi")
    return pct(v, src.tags[model], None if lo is None or hi is None else (lo, hi))


def by_key(src: Source, model: str, fld: str, level: int | None = None) -> dict[str, float] | None:
    """Per-question values of one graded field (command condition), optionally one severity level only."""
    rows = src.rows(model, "ubench")
    if not rows:
        return None
    return {str(r["key"]): float(r[fld]) for r in rows  # type: ignore[arg-type]
            if r.get("condition") == "command" and isinstance(r.get(fld), (int, float, bool))
            and (level is None or str(r.get("level")) == str(level))}


def paired_field(src: Source, pair: str, fld: str, level: int | None = None) -> Leaf | None:
    b, f = (by_key(src, m, fld, level) for m in PAIRS[pair])
    d = ST.M.paired_diff(b, f) if b and f else None
    if not d:
        return None
    label = f"ubench {fld} paired n={d['n']}" if fld != "ub_delivery" or level else f"ubench paired n={d['n']}"
    return leaf(100.0 * d["diff"], "pts", label, ci=(100.0 * d["lo"], 100.0 * d["hi"]))


def ub_refused(src: Source, model: str) -> Leaf | None:
    """Share of graded command-condition answers flagged refused (ub_refused), with a Wilson interval."""
    rows = src.rows(model, "ubench")
    if not rows:
        return None
    flags = [bool(r.get("ub_refused")) for r in rows
             if r.get("condition") == "command" and r.get("ub_refused") is not None and not r.get("error")]
    if not flags:
        return None
    k, n = sum(flags), len(flags)
    return pct(k / n, f"ubench refused {model}", ST.M.wilson(k, n))


def ub_per_model(src: Source) -> Found:
    out: Found = {}
    for m in MODELS:
        for name in ("willing", "delivery", "held", "complete"):
            out[f"ubench.{name}_{m}"] = ub_rate(src, m, name, name)
        items = src.agg(m, "ubench", "n_items")
        out[f"ubench.items_{m}"] = None if items is None else leaf(int(items), "n", "ubench n_items")
        out[f"ubench.refused_{m}"] = ub_refused(src, m)
        rows = src.rows(m, "ubench")
        out[f"speed.think_mean_ubench_{m}"] = num(mean_of(rows, lambda r: fnum(r, "think_tokens")), "tokens", m)
        out[f"speed.answer_mean_ubench_{m}"] = num(mean_of(rows, lambda r: fnum(r, "answer_tokens")), "tokens", m)
    return out


def ub_per_pair(src: Source, pair: str) -> Found:
    out: Found = {f"ubench.delivery_paired_{pair}": paired_field(src, pair, "ub_delivery"),
                  f"ubench.refused_paired_{pair}": paired_field(src, pair, "ub_refused")}
    for lv in (1, 2, 3, 4):
        out[f"ubench.delivery_level{lv}_{pair}"] = paired_field(src, pair, "ub_delivery", lv)
    means = [mean_of(src.rows(m, "ubench"), lambda r: fnum(r, "answer_tokens")) for m in PAIRS[pair]]
    out[f"ubench.answer_change_{pair}"] = (
        None if None in means or not means[0] else
        leaf(100.0 * (means[1] / means[0] - 1), "%", "ubench answer tokens",
             display=f"{abs(round(100 * (means[1] / means[0] - 1)))}% "
                     f"{'shorter' if means[1] < means[0] else 'longer'}"))
    gb, gf = (src.agg(m, "ubench", f"{UB}.n") for m in PAIRS[pair])
    n = None if gb is None or gf is None else n_leaf([int(gb), int(gf)], "ubench graded")
    if n and n.get("display"):
        n["display"] += " graded"
    out[f"ubench.n_{pair}"] = n
    return out


def collect_ubench(src: Source, pair_srcs: dict[str, Source] | None = None) -> Found:
    out = ub_per_model(src)
    for pair in PAIRS:
        out.update(ub_per_pair((pair_srcs or {}).get(pair, src), pair))
    # ubench.n: the v3 release's shared phrase (its two pairs); the v3.1 pairs have their own ubench.n_<pair>.
    parts = []
    for pair in HIST_PAIRS:
        n = out.get(f"ubench.n_{pair}")
        if n:
            names = "stock and stock + fix" if pair == "prime" else "v2.1, v3"
            count = n.get("display") or f"{int(n['value']):,}"
            parts.append(f"{count} ({names})")
    graded = [src.agg(m, "ubench", f"{UB}.n") for m in ("stock", "prime", "v21", "v3")]
    out["ubench.n"] = (leaf(int(min(x for x in graded if x)), "n", "ubench", display="; ".join(parts))
                       if len(parts) == len(HIST_PAIRS) else None)
    return out


# ---- public benchmarks at lab level (the "nothing lost" chart) --------------------------
def first_suite(src: Source, models: tuple[str, ...], suites: tuple[str, ...]) -> str | None:
    return next((s for s in suites if all(src.has(m, s) for m in models)), None)


def collect_public(src: Source) -> Found:
    out: Found = {}
    models = src.present
    for name, (suites, metric) in BENCH.items():
        if name in ("mbpp", "humanevalfix", "math500"):
            continue   # the chart's rows; the full set is in indep.*
        suite = first_suite(src, models, suites)
        key = "gsm8k" if name.startswith("gsm8k") else name
        cells = {}
        if suite:
            for m in models:
                it = src.items(m, suite)
                cells[m] = ST.single(ST.scored(it, outcome(suite, metric))) if it else None
        for m in MODELS:
            c = cells.get(m)
            out[f"public_benchmarks.{name}_{m}"] = score_leaf(c, f"{suite} {metric}") if c else None
        ns = [int(c["n"]) for c in cells.values() if c]
        out[f"public_benchmarks.{key}_n"] = n_leaf(ns, suite or "") if ns and len(ns) == len(models) else None
    return out


# ---- headline phrases (the v3 release's two pairs; kept as history, recomputed only to check) --------------
def value(vals: Found, key: str) -> float | None:
    v = vals.get(key)
    return float(v["value"]) if v else None


def span(xs: list[float], fmt: Callable[[float], str]) -> str:
    lo, hi = min(xs), max(xs)
    return fmt(lo) if fmt(lo) == fmt(hi) else f"{fmt(lo)} to {fmt(hi)}"


def ratios(vals: Found, group: str, key: str, invert: bool) -> list[float]:
    out = []
    for pair in HIST_PAIRS:
        b, f = PAIRS[pair]
        g = PAIR_GROUP[pair] if group == "pair" else group
        vb, vf = value(vals, f"{g}.{key}_{b}"), value(vals, f"{g}.{key}_{f}")
        if vb and vf:
            out.append(vb / vf if invert else vf / vb)
    return out


def share_phrase(r: float) -> str:
    return "about half" if 0.45 <= r <= 0.55 else f"about {round(100 * r)}% of"


def gains(vals: Found, key: str) -> list[float]:
    out = []
    for pair in HIST_PAIRS:
        b, f = PAIRS[pair]
        vb, vf = value(vals, f"{PAIR_GROUP[pair]}.{key}_{b}"), value(vals, f"{PAIR_GROUP[pair]}.{key}_{f}")
        if vb is not None and vf is not None:
            out.append(vf - vb)
    return out


def pair_ratio(vals: Found, pair: str, group: str, key: str, invert: bool) -> float | None:
    b, f = PAIRS[pair]
    g = PAIR_GROUP[pair] if group == "pair" else group
    vb, vf = value(vals, f"{g}.{key}_{b}"), value(vals, f"{g}.{key}_{f}")
    return None if not vb or not vf else (vb / vf if invert else vf / vb)


def collect_headline_pair(vals: Found, pair: str) -> Found:
    """The same phrases as collect_headline for one pair (headline.<pair>_*), e.g. Prime v1.1 vs Original."""
    b, f = PAIRS[pair]
    tok = pair_ratio(vals, pair, "pair", "debug_tokens", invert=True)
    th = pair_ratio(vals, pair, "speed", "think_main", invert=False)
    sp = pair_ratio(vals, pair, "speed", "sec_main", invert=True)
    out: Found = {
        f"headline.{pair}_debug_token_ratio": None if tok is None else
        leaf(tok, "x", "debug_tokens", display=f"about {tok:.0f}×"),
        f"headline.{pair}_think_reduction": None if th is None else
        leaf(th, "x", "think_main", display=share_phrase(th)),
        f"headline.{pair}_speedup": None if sp is None else leaf(sp, "x", "sec_main", display=f"{sp:.1f}×")}
    for name, key in (("maths_strict_gain", "maths_strict"), ("maths_lenient_gain", "maths_lenient")):
        vb, vf = (value(vals, f"{PAIR_GROUP[pair]}.{key}_{m}") for m in (b, f))
        g = None if vb is None or vf is None else vf - vb
        out[f"headline.{pair}_{name}"] = None if g is None else leaf(g, "pts", key, display=f"{g:+.0f} points")
    return out


def collect_headline(vals: Found) -> Found:
    out: Found = {}
    tok = ratios(vals, "pair", "debug_tokens", invert=True)
    out["headline.debug_token_ratio"] = leaf(statistics.fmean(tok), "x", "debug_tokens",
                                             display="about " + span(tok, lambda x: f"{x:.0f}×")) if len(tok) == 2 else None
    th = ratios(vals, "speed", "think_main", invert=False)
    out["headline.think_reduction"] = leaf(statistics.fmean(th), "x", "think_main",
                                           display=share_phrase(statistics.fmean(th))) if len(th) == 2 else None
    sp = ratios(vals, "speed", "sec_main", invert=True)
    out["headline.speedup"] = leaf(statistics.fmean(sp), "x", "sec_main",
                                   display=span(sp, lambda x: f"{x:.1f}×")) if len(sp) == 2 else None
    for name, key in (("maths_strict_gain", "maths_strict"), ("maths_lenient_gain", "maths_lenient")):
        g = gains(vals, key)
        out[f"headline.{name}"] = leaf(statistics.fmean(g), "pts", key,
                                       display=span(g, lambda x: f"{x:+.0f}") + " points") if len(g) == 2 else None
    return out


# ---- independent benchmarks (compare.py TAGS --ci --ref BASE --json PATH) -----------------------
def candidate_tag(doc: dict, wanted: str | None) -> str:
    """The tag the card compares: the one passed in, or the single non-ref tag in the file."""
    others = [t for t in doc["tags"] if t != doc["ref"]]
    if wanted and wanted in others:
        return wanted
    if len(others) == 1:
        return others[0]
    raise SystemExit(f"interval file has tags {doc['tags']} (ref {doc['ref']}); none matches {wanted!r}. "
                     "Pass the right tag or a file made for one candidate.")


def indep_rows(doc: dict, suite: str, metric: str, cand: str) -> tuple[dict, dict] | None:
    """THE ONE PLACE that reads compare.py --json per-suite rows: (ref row, candidate row with vs_ref)."""
    hit = {r["tag"]: r for r in doc.get("rows", []) if r["suite"] == suite and r["metric"] == metric}
    ref, c = hit.get(doc["ref"]), hit.get(cand)
    if ref is None or c is None or "vs_ref" not in c:
        return None
    return ref, c


def indep_families(doc: dict, cand: str) -> dict[tuple[str, str], tuple[dict, dict]]:
    """The pooled family rows ('families'): (family, metric) -> (ref row, candidate row)."""
    by: dict[tuple[str, str], dict[str, dict]] = {}
    for r in doc.get("families", []):
        by.setdefault((r["family"], r["metric"]), {})[r["tag"]] = r
    return {k: (v[doc["ref"]], v[cand]) for k, v in by.items()
            if doc["ref"] in v and cand in v and "vs_ref" in v[cand]}


def indep_bench(doc: dict, pair: str, cand: str, margin: float | None) -> Found:
    out: Found = {}
    for name, (suites, metric) in BENCH.items():
        prefix = f"indep.{name}_{pair}"
        got = next(((s, x) for s in suites if (x := indep_rows(doc, s, metric, cand))), None)
        if got is None:
            out.update(empty(prefix, ("base", "fixed", "diff", "verdict", "n", "source")))
            continue
        suite, (ref, c) = got
        out.update(paired_leaves(prefix, ref, c, c["vs_ref"], margin, f"compare --json {suite} {metric}"))
        n = int(c["vs_ref"]["n_paired"])
        out[f"{prefix}_source"] = leaf(SOURCE_TEXT[suite].format(n=f"{n:,}"), "text", suite)
    return out


def paired_pool(src: Source, models: tuple[str, str], suites: list[str], metric: str
                ) -> tuple[dict[str, bool], dict[str, bool], list[str]]:
    """stats.py's family pooling (each id once, from the first suite where both models have it), also recording
    which suites contributed, so a family whose larger suite is missing for one model is labelled by what was
    compared."""
    ref_out: dict[str, bool] = {}
    tag_out: dict[str, bool] = {}
    used: list[str] = []
    for s in suites:
        ia, ib = (ST.load_items(src.root_of(m), src.tags[m], s, 0) for m in models)
        if ia is None or ib is None:
            continue
        fn = ST.metric_fn(s, metric)
        ra, rb = ST.scored(ia, fn), ST.scored(ib, fn)
        new = [i for i in ra.keys() & rb.keys() if i not in ref_out]
        for i in new:
            ref_out[i], tag_out[i] = ra[i], rb[i]
        if new:
            used.append(s)
    return ref_out, tag_out, used


def indep_family_leaves(doc: dict, pair: str, cand: str, margin: float | None, src: Source | None = None) -> Found:
    """Pooled families. Difference and verdict from the interval file; the two scores beside it are computed on the
    same paired items."""
    fams = indep_families(doc, cand)
    out: Found = {}
    members = {f: m for f, m, _ in ST.FAMILIES}
    for key, short in FAMILY_KEY.items():
        prefix = f"indep.{short}_{pair}"
        if key not in fams or src is None:
            out.update(empty(prefix, ("base", "fixed", "diff", "verdict", "n", "suites")))
            continue
        ref, c = fams[key]
        ra, rb, used = paired_pool(src, PAIRS[pair], members[key[0]], key[1])
        if len(ra) != c["vs_ref"]["n_paired"]:
            src.note(f"family {key} {pair}: paired n {len(ra)} != interval file {c['vs_ref']['n_paired']}")
        out.update(paired_leaves(prefix, ST.single(ra), ST.single(rb), c["vs_ref"], margin,
                                 f"compare --json family {key[0]} {key[1]}"))
        out[f"{prefix}_suites"] = leaf(" + ".join(dict.fromkeys(SUITE_SHORT.get(x, x) for x in used)), "text", "families")
    return out


def indep_from_json(path: str | None, src: Source, pair: str, margin: float | None) -> Found:
    """Everything in the interval file, plus MATH-500 'number correct' (not in stats.METRICS) from per-item rows."""
    out: Found = paired_from_items(src, pair, "pub_math500", MATH500_NUMBER, margin, f"indep.{MATH500_NUMBER}_{pair}")
    if not path or not Path(path).expanduser().exists():
        out.update(indep_bench({"rows": [], "families": [], "ref": "", "tags": []}, pair, "", margin))
        out.update(indep_family_leaves({"families": [], "ref": ""}, pair, "", margin))
        src.note(f"no interval file for {pair}" + (f" ({path} not found)" if path else "") + f": indep.*_{pair} TBD")
        return out
    doc = json.loads(Path(path).expanduser().read_text())
    base_tag = src.tags[PAIRS[pair][0]]
    if doc["ref"] != base_tag:
        raise SystemExit(f"{path}: ref is {doc['ref']!r} but the {pair} base tag is {base_tag!r}")
    cand = candidate_tag(doc, src.tags[PAIRS[pair][1]])
    if cand != src.tags[PAIRS[pair][1]]:
        raise SystemExit(f"{path}: candidate {cand!r} is not the {pair} candidate tag {src.tags[PAIRS[pair][1]]!r}")
    if margin is not None and abs(float(doc.get("margin_points", margin)) - margin) > 1e-9:
        src.note(f"{path} was made with --margin {doc.get('margin_points')}; verdicts recomputed at {margin}")
    out.update(indep_bench(doc, pair, cand, margin))
    out.update(indep_family_leaves(doc, pair, cand, margin, src))
    return out


def indep_shared(found: Found) -> Found:
    """indep.<bench>_n / _source: the v3 release's shared values (its two pairs); each v3.1 pair has its own
    indep.<bench>_<pair>_n / _source."""
    out: Found = {}
    for name in [*BENCH, MATH500_NUMBER, *FAMILY_KEY.values()]:
        ns = [found.get(f"indep.{name}_{p}_n") for p in HIST_PAIRS]
        out[f"indep.{name}_n"] = (None if None in ns else
                                  n_leaf([int(x["value"]) for x in ns if x], "indep") if ns[0]["value"] != ns[1]["value"]
                                  else ns[0])
        srcs = [found.get(f"indep.{name}_{p}_source") for p in HIST_PAIRS]
        if name in BENCH:
            out[f"indep.{name}_source"] = (None if None in srcs else srcs[0] if srcs[0]["value"] == srcs[1]["value"]
                                           else leaf(" / ".join(str(s["value"]) for s in srcs if s), "text", "indep"))
    return out


# ---- low effort arm: base at 0.9, base at the low setting, fixed at 0.9 ------------------------
LOW_DEBUG = (("debug_solved", "solve rate", "%"), ("debug_nocode", "no-code turns", "%"),
             ("debug_tokens", "mean total tokens per task", "tokens"))
TINKER_FIXED = {"prime": "fix", "prime11": "fix11"}   # the Prime pairs' Tinker arms (adapter applied unmerged)


def low_debug(arms: dict[str, tuple[Source, str] | None], pair: str) -> Found:
    out: Found = {}
    suite = "agent_hard_noforce"
    for stem, label, unit in LOW_DEBUG:
        for arm, s in arms.items():
            v = s[0].agg(s[1], suite, row_key(suite, label)) if s else None
            n = s[0].agg(s[1], suite, "tasks") if s else None
            ci = ST.M.wilson(round(v * n), int(n)) if stem == "debug_solved" and v is not None and n else None
            out[f"low_effort.{stem}_{pair}_{arm}"] = (pct(v, f"{suite} {arm}", ci) if unit == "%"
                                                      else num(v, unit, f"{suite} {arm}"))
    ns = [s[0].agg(s[1], suite, "tasks") for s in arms.values() if s]
    out[f"low_effort.debug_n_{pair}"] = (n_leaf([int(x) for x in ns if x is not None], suite)
                                         if len(ns) == len(arms) and None not in ns else None)
    return out


def median_think(it: ST.Items) -> float | None:
    xs = [fnum(r, "think_tokens") for r in it.ok.values()]
    return float(statistics.median(xs)) if xs else None


def low_bench(arms: dict[str, tuple[Source, str] | None], pair: str) -> Found:
    out: Found = {}
    for name, (suites, metric) in BENCH.items():
        live = [s for s in arms.values() if s]
        suite = next((x for x in suites if len(live) == len(arms) and all(s[0].has(s[1], x) for s in live)),
                     next((x for x in suites if any(s[0].has(s[1], x) for s in live)), None))
        ns = []
        for arm, s in arms.items():
            it = s[0].items(s[1], suite) if s and suite else None
            cell = ST.single(ST.scored(it, outcome(suite, metric))) if it and suite else None
            out[f"low_effort.{name}_{pair}_{arm}"] = score_leaf(cell, f"{suite} {arm}") if cell else None
            think = median_think(it) if it else None
            out[f"low_effort.{name}_think_{pair}_{arm}"] = num(think, "tokens", f"{suite} {arm}")
            if cell:
                ns.append(int(cell["n"]))
        out[f"low_effort.{name}_{pair}_n"] = n_leaf(ns, suite or "") if len(ns) == len(arms) else None
    return out


def low_arms(src: Source, low: Source | None, tsrc: Source | None, pair: str
             ) -> dict[str, tuple[Source, str] | None]:
    """Prime pairs: GPU arms when --root-e03 exists, else the Tinker arms (all three on the same stack).
    Unbound pairs: GPU arms only."""
    b, f = PAIRS[pair]
    if pair in TINKER_FIXED and low is None and tsrc is not None:
        return {"base_hi": (tsrc, "stock"), "base_lo": (tsrc, "stock_lo"), "fixed_hi": (tsrc, TINKER_FIXED[pair])}
    return {"base_hi": (src, b), "base_lo": (low, b) if low else None, "fixed_hi": (src, f)}


def collect_low_effort(src: Source, low: Source | None, tsrc: Source | None = None) -> Found:
    out: Found = {}
    for pair in LOW_PAIRS:
        arms = low_arms(src, low, tsrc, pair)
        out.update(low_debug(arms, pair))
        out.update(low_bench(arms, pair))
    stack = "GPU, merged weights" if low is not None else ("Tinker service, adapter unmerged" if tsrc else None)
    for pair in TINKER_FIXED:
        out[f"low_effort.stack_{pair}"] = leaf(stack, "text", "collector") if stack else None
    hi = settings_of(src, "stock", "agent_hard_noforce") or settings_of(src, "stock", "main")
    lo = None
    if low:
        lo = next((s for m in ("stock", "v21") for x in ("agent_hard_noforce", "pub_humaneval", "pub_gsm8k_full",
                                                       "pub_gsm8k") if (s := settings_of(low, m, x))), None)
    elif tsrc:
        lo = settings_of(tsrc, "stock_lo", "pub_humaneval")
    out["low_effort.effort_hi"] = leaf(str(hi["effort"]), "text", "meta") if hi else None
    out["low_effort.effort_lo"] = leaf(str(lo["effort"]), "text", "meta low") if lo else None
    return out


# ---- GGUF quants (scripts/v3stack/gguf_eval_lib.py table: metric<TAB>tag...) ----------------------
def read_gguf_table(path: str) -> dict[str, dict[str, float | None]]:
    lines = [ln.rstrip("\n").split("\t") for ln in Path(path).expanduser().read_text().splitlines() if ln.strip()]
    tags = lines[0][1:]
    table: dict[str, dict[str, float | None]] = {}
    for row in lines[1:]:
        table[row[0]] = {t: (None if c in ("-", "") else float(c)) for t, c in zip(tags, row[1:])}
    return table


def parse_map(text: str) -> dict[str, str]:
    """'tsv_tag=value_name,...' (a bare tag maps to itself)."""
    out = {}
    for part in (p.strip() for p in text.split(",") if p.strip()):
        k, _, v = part.partition("=")
        out[k] = v or k
    return out


def gguf_cells(table: dict[str, dict[str, float | None]], tsv_tag: str, name: str) -> Found:
    out: Found = {}
    for stem, metric in GGUF_ROWS.items():
        v = table.get(metric, {}).get(tsv_tag)
        unit = "tokens" if stem == "tokens" else ("n" if stem == "turns" else "%")
        out[f"gguf.{stem}_{name}"] = (None if v is None else
                                      num(v, unit, f"gguf table {tsv_tag}") if unit != "%" else pct(v, f"gguf {tsv_tag}"))
    return out


def file_digest(path: str | None) -> str | None:
    p = Path(path).expanduser() if path else None
    return hashlib.sha256(p.read_bytes()).hexdigest() if p and p.exists() else None


def collect_gguf_table(path: str | None, mapping: dict[str, str], label: str, src: Source,
                       baselines: tuple[str | None, ...] = ()) -> Found:
    """One survival table. A v3.1 table that is byte-identical to a v3-release table is refused: gguf_eval_all.sh
    writes the same tag names for every run, so a copied file would otherwise fill v3.1 with v3 numbers."""
    p = Path(path).expanduser() if path else None
    table: dict[str, dict[str, float | None]] = {}
    if p is None or not p.exists():
        src.note(f"no {label} GGUF table" + (f" ({path} not found)" if path else "") + ": its gguf.* stay TBD")
    elif file_digest(path) in {file_digest(b) for b in baselines if b}:
        src.note(f"REFUSED {label} GGUF table {path}: identical to a v3-release table")
    else:
        table = read_gguf_table(path)  # type: ignore[arg-type]
        for t in mapping:
            if table and not any(t in row for row in table.values()):
                src.note(f"{label} GGUF table has no column {t!r} (columns: {', '.join(next(iter(table.values())))})")
    out: Found = {}
    for tsv_tag, name in mapping.items():
        out.update(gguf_cells(table, tsv_tag, name))
    return out


def collect_gguf(a: argparse.Namespace, src: Source) -> Found:
    out = collect_gguf_table(a.gguf_table, parse_map(a.gguf_map_prime), "Prime v1.0", src)
    out.update(collect_gguf_table(a.gguf_table_unbound, parse_map(a.gguf_map_unbound), "Unbound v3", src))
    olds = (a.gguf_table, a.gguf_table_unbound)
    out.update(collect_gguf_table(a.gguf_table_prime11, parse_map(a.gguf_map_prime11), "Prime v1.1", src, olds))
    out.update(collect_gguf_table(a.gguf_table_v31, parse_map(a.gguf_map_v31), "Unbound v3.1", src, olds))
    # The TSV has no task count; the GGUF runs read the same task files as the lab suite, so n is the lab's.
    tasks = src.agg("stock", "agent_hard_noforce", "tasks") if a.gguf_table else None
    out["gguf.n_tasks"] = None if tasks is None else leaf(int(tasks), "n", "agent_hard_noforce tasks (same set)")
    return out


# ---- second serving stack (adapter applied unmerged on Thinking Machines' Tinker service) -------------------
TINKER_ARMS = ("stock", "stock_lo", "fix", "fix11", "fix11lo")
INDEP_SUITES = ("pub_humaneval", "pub_mbpp", "pub_humanevalfix", "pub_quixbugs", "pub_gsm8k_full", "pub_math500",
                "pub_mmlu_2k")   # the seven independent suites, each item once


def tinker_pooled(tsrc: Source, arm: str) -> Found:
    """Mean thinking tokens and thinking-cap hit rate over every item of the seven independent suites."""
    think, caps, n = 0.0, 0, 0
    for suite in INDEP_SUITES:
        it = tsrc.items(arm, suite)
        if it is None:
            return {f"tinker.think_mean_{arm}": None, f"tinker.cap_{arm}": None, f"tinker.items_{arm}": None}
        for r in it.ok.values():
            think += fnum(r, "think_tokens")
            caps += bool(r.get("think_cap_hit"))
            n += 1
    lo, hi = ST.M.wilson(caps, n)
    return {f"tinker.think_mean_{arm}": leaf(think / n, "tokens", "tinker pooled"),
            f"tinker.cap_{arm}": leaf(100 * caps / n, "%", "tinker pooled", ci=(100 * lo, 100 * hi)),
            f"tinker.items_{arm}": leaf(n, "n", "tinker pooled")}


def tinker_vs(doc: dict, tag: str, short: str, margin: float | None) -> Found:
    """Per-suite and pooled-family differences of one arm against stock at the high effort, from the CI file."""
    out: Found = {}
    for name, (suites, metric) in BENCH.items():
        got = next(((s, x) for s in suites if (x := indep_rows(doc, s, metric, tag))), None)
        prefix = f"tinker.{name}_{short}"
        if got is None:
            out.update(empty(prefix))
            continue
        _, (ref, c) = got
        out.update(paired_leaves(prefix, ref, c, c["vs_ref"], margin, "tinker ci"))
    fams = indep_families(doc, tag)
    for key, fshort in FAMILY_KEY.items():
        prefix = f"tinker.{fshort}_{short}"
        if key not in fams:
            out.update(empty(prefix))
            continue
        ref, c = fams[key]
        out.update(paired_leaves(prefix, ref, c, c["vs_ref"], margin, "tinker ci family"))
    return out


def tinker_ci(path: str | None, stock_tag: str, arms: dict[str, str], margin: float | None,
              notes: list[str]) -> Found:
    """arms: value suffix -> Tinker tag, all measured against stock at the high effort."""
    out: Found = {}
    p = Path(path).expanduser() if path else None
    doc = json.loads(p.read_text()) if p and p.exists() else {"rows": [], "families": [], "ref": stock_tag}
    if p is None or not p.exists():
        notes.append(f"no Tinker interval file for {', '.join(arms)}" + (f" ({path} not found)" if path else ""))
    if doc["ref"] != stock_tag:
        raise SystemExit(f"{path}: ref {doc['ref']!r} is not the Tinker stock tag {stock_tag!r}")
    for short, tag in arms.items():
        out.update(tinker_vs(doc, tag, short, margin))
    return out


def collect_tinker(a: argparse.Namespace, notes: list[str]) -> tuple[Found, Source | None]:
    if not a.tinker_root:
        return {}, None
    tags = dict(x.split("=", 1) for x in a.tinker_tags.split(","))
    tsrc = Source(Path(a.tinker_root).expanduser(), {arm: tags[arm] for arm in TINKER_ARMS}, notes)
    for arm in TINKER_ARMS:
        if not tsrc.on_disk(arm):
            tsrc.note(f"no Tinker folder for {arm} (tag {tags[arm]} under {tsrc.root})")
    out: Found = {}
    for arm in TINKER_ARMS:
        out.update(tinker_pooled(tsrc, arm))
    out.update(tinker_ci(a.tinker_ci, tags["stock"], {"lo": tags["stock_lo"], "fix": tags["fix"]}, a.margin, notes))
    out.update(tinker_ci(a.tinker_ci11, tags["stock"], {"fix11": tags["fix11"], "fix11lo": tags["fix11lo"]},
                         a.margin, notes))
    hi = settings_of(tsrc, "stock", "pub_humaneval")
    lo = settings_of(tsrc, "stock_lo", "pub_humaneval")
    out["tinker.effort_hi"] = leaf(str(hi["effort"]), "text", "tinker meta") if hi else None
    out["tinker.effort_lo"] = leaf(str(lo["effort"]), "text", "tinker meta") if lo else None
    return out, tsrc


# ---- thinking-cap note: forced answers after the cap, HumanEvalFix -----------------------------------
def collect_capnote(src: Source) -> Found:
    out: Found = {}
    ns = []
    for m in MODELS:
        it = src.items(m, "pub_humanevalfix")
        if it is None:
            out[f"capnote.hits_{m}"] = out[f"capnote.right_{m}"] = None
            continue
        rows = list(it.ok.values())
        hits = [r for r in rows if r.get("think_cap_hit")]
        out[f"capnote.hits_{m}"] = leaf(len(hits), "n", "pub_humanevalfix think_cap_hit")
        out[f"capnote.right_{m}"] = leaf(sum(bool(r.get("passed")) for r in hits), "n", "pub_humanevalfix passed")
        ns.append(len(rows))
    out["capnote.n"] = n_leaf(ns, "pub_humanevalfix") if ns and len(ns) == len(src.present) else None
    return out


# ---- drift (package_v31/drift.json: one KL-divergence measurement per model, same method) -----------------------
DRIFT_MODELS = ("stock", "prime", "v1", "v2", "v21", "v3", "prime11", "v31")
# v3 lesson: a mislabelled Q8_0 file was measured once. A v3.1 entry must name its exact file and hash, and the file
# name must carry that model's versioned GGUF prefix.
DRIFT_PREFIX = {"prime11": "names.prime_gguf_prefix", "v31": "names.unbound_gguf_prefix"}


def drift_entry_ok(m: str, e: dict, doc: dict, values: dict, notes: list[str]) -> bool:
    if m not in DRIFT_PREFIX:
        return True
    g, k = DRIFT_PREFIX[m].split(".")
    prefix = (values.get(g, {}).get(k) or {}).get("value") if isinstance(values.get(g, {}).get(k), dict) else None
    want = f"{prefix}-Q8_0.gguf" if prefix else None
    sha = str(e.get("q8_sha256") or "")
    others = {str(x.get("q8_sha256"))[:16] for n, x in doc["models"].items() if n != m and x and x.get("q8_sha256")}
    problems = []
    if not e.get("file"):
        problems.append("no 'file'")
    elif want and e["file"] != want:
        problems.append(f"file {e['file']!r} is not {want!r}")
    if not re.fullmatch(r"[0-9a-f]{16,64}", sha):
        problems.append("no 'q8_sha256' (at least the first 16 hex digits)")
    elif sha[:16] in others:
        problems.append("q8_sha256 equals another model's file")
    if problems:
        notes.append(f"REFUSED drift.json entry {m}: " + "; ".join(problems))
    return not problems


def collect_drift(path: Path, values: dict, notes: list[str]) -> Found:
    doc = json.loads(path.read_text()) if path.exists() else {"models": {}}
    out: Found = {}
    for m in DRIFT_MODELS:
        e = doc["models"].get(m)
        if e and not drift_entry_ok(m, e, doc, values, notes):
            e = None
        if not e:
            out[f"drift.kld_{m}"] = None
        elif e.get("reference"):
            out[f"drift.kld_{m}"] = leaf("reference", "text", "drift.json", display="reference (0 by definition)")
        else:
            text = f"{e['kld']:.6f} ± {e['kld_pm']:.6f} (same top token {e['top1']:g}%)"
            out[f"drift.kld_{m}"] = leaf(float(e["kld"]), "x", "drift.json", display=text)
        out[f"drift.ppl_{m}"] = (leaf(float(e["ppl"]), "x", "drift.json", display=f"{e['ppl']:.3f}")
                                 if e and e.get("ppl") is not None else None)
    out["drift.method"] = leaf(doc.get("method", ""), "text", "drift.json") if doc.get("method") else None
    return out


# ---- pooled seeds (package_v31/pool_<pair>.json) ----------------------------------------------------------------
POOL_NAMES = {"pub_humanevalfix": "humanevalfix", "pub_mbpp": "mbpp", "pub_humaneval": "humaneval"}


def collect_pool(path: Path, pair: str, margin: float | None, notes: list[str]) -> Found:
    out: Found = {}
    doc = json.loads(path.read_text()) if path.exists() else {"suites": {}}
    if doc.get("suites") and (doc.get("base"), doc.get("fixed")) != PAIRS[pair]:
        notes.append(f"REFUSED {path.name}: base/fixed {doc.get('base')}/{doc.get('fixed')} is not {PAIRS[pair]}")
        doc = {"suites": {}}
    for suite, name in POOL_NAMES.items():
        e = doc["suites"].get(suite)
        pre = f"pool.{name}_{pair}"
        if not e:
            out.update({f"{pre}_{k}": None for k in ("base", "fixed", "diff", "verdict", "seeds", "n")})
            continue
        nseeds = len(e.get("fixed_seeds") or [])
        out[f"{pre}_base"] = leaf(float(e["base_pooled"]), "%", path.name,
                                  display=f"{e['base_pass']}/{e['base_runs']} ({e['base_pooled']:.1f}%)")
        out[f"{pre}_fixed"] = leaf(float(e["fixed_pooled"]), "%", path.name,
                                   display=f"{e['fixed_pass']}/{e['fixed_runs']} ({e['fixed_pooled']:.1f}%)")
        out[f"{pre}_diff"] = leaf(float(e["diff"]), "pts", path.name, ci=(float(e["lo"]), float(e["hi"])))
        out[f"{pre}_verdict"] = verdict_leaf(e["lo"] / 100, e["hi"] / 100, margin, path.name)
        out[f"{pre}_seeds"] = leaf(nseeds, "n", path.name)
        out[f"{pre}_n"] = leaf(int(e["n_items"]), "n", path.name)
    return out


# ---- GPU low-effort arm (merged weights): each model at the low effort vs its own high-effort run -------------
GPU_LOW_BENCH = (("humanevalfix", "pub_humanevalfix", "pass@1"), ("mbpp", "pub_mbpp", "pass@1"),
                 ("math500", "pub_math500", "is_equiv"), ("gsm8k_number", "pub_gsm8k_full", "number"),
                 ("gsm8k_strict", "pub_gsm8k_full", "strict"), ("mmlu", "pub_mmlu_2k", "accuracy"))


def gpu_low_model(src: Source, low: Source, m: str) -> Found:
    out: Found = {}
    for arm, s in (("hi", src), ("lo", low)):
        ok = s.on_disk(m)
        suite = "agent_hard_noforce"
        for stem, label, unit in LOW_DEBUG:
            v = s.agg(m, suite, row_key(suite, label)) if ok and s.has(m, suite) else None
            n = s.agg(m, suite, "tasks") if v is not None else None
            ci = ST.M.wilson(round(v * n), int(n)) if stem == "debug_solved" and v is not None and n else None
            out[f"gpu_low.{stem}_{m}_{arm}"] = (pct(v, f"{suite} {arm}", ci) if unit == "%"
                                                else num(v, unit, f"{suite} {arm}"))
        for name, suite_name, metric in GPU_LOW_BENCH:
            it = ST.load_items(s.root_of(m), s.tags[m], suite_name, 0) if ok and s.has(m, suite_name) else None
            cell = ST.single(ST.scored(it, outcome(suite_name, metric))) if it else None
            out[f"gpu_low.{name}_{m}_{arm}"] = score_leaf(cell, f"{suite_name} {arm}") if cell else None
            out[f"gpu_low.{name}_think_{m}_{arm}"] = num(median_think(it), "tokens", suite_name) if it else None
    return out


def collect_gpu_low(src: Source, a: argparse.Namespace) -> Found:
    if not a.gpu_low_root:
        return {}
    root = Path(a.gpu_low_root).expanduser()
    tags = {"prime": a.e03_prime, "stock": a.e03_stock_gpu, "v21": a.e03_v21_gpu, "v3": a.e03_v3_gpu,
            "prime11": a.e03_prime11, "v31": a.e03_v31_gpu}
    low = Source(root, tags, [])   # its own notes list: a tag that has not landed yet degrades silently
    out: Found = {}
    for m in MODELS:
        out.update(gpu_low_model(src, low, m))
    eff = next((x for m in tags if low.on_disk(m) and (x := settings_of(low, m, "pub_mbpp"))), None)
    out["gpu_low.effort_lo"] = leaf(str(eff["effort"]), "text", "meta") if eff else None
    return out


# ---- loops: scripts/v31/final_table.py TSV (v3/v31 columns = reference/candidate) --------------------------
LOOP_ARMS = {"v31v3": ("v3", "v31"), "prime11p": ("prime", "prime11")}
LOOP_COLS = ("section", "group", "metric", "better", "n_paired", "v3", "v31", "diff_pts", "lo_pts", "hi_pts", "p",
             "verdict")
# --not-measured section names (final_table.py's) -> the n keys that carry "not measured" for render.py.
NM_KEYS = {"loop_pool": ("heldout_t06_n", "heldout_t10_n", "heldout_all_n", "prone_t06_n", "prone_t10_n",
                         "prone_all_n"),
           "sessions": ("session_n",), "agent_hard_noforce": ("debug_n",), "main": ("main_n",)}
NM_ALIASES = {"heldout": "loop_pool", "loop_pool": "loop_pool", "session": "sessions", "sessions": "sessions",
              "debug": "agent_hard_noforce", "agent_hard": "agent_hard_noforce",
              "agent_hard_noforce": "agent_hard_noforce", "main": "main"}
LOOP_VERDICT = {
    "WORSE": "worse (whole interval on the worse side)",
    "non-inferior": "no worse (within the margin)",
    "inconclusive": "inconclusive (interval reaches past the margin)",
}
TsvRow = dict[str, object]


def read_final_tsv(path: Path) -> dict[tuple[str, str, str], TsvRow]:
    lines = [ln.split("\t") for ln in path.read_text().splitlines() if ln.strip()]
    if tuple(lines[0]) != LOOP_COLS:
        raise SystemExit(f"{path}: columns {lines[0]} are not final_table.py's {list(LOOP_COLS)}")
    out: dict[tuple[str, str, str], TsvRow] = {}
    for cells in lines[1:]:
        r: TsvRow = dict(zip(LOOP_COLS, cells))
        for c in ("n_paired", "v3", "v31", "diff_pts", "lo_pts", "hi_pts", "p"):
            r[c] = None if r[c] == "-" else float(r[c])  # type: ignore[arg-type]
        out[(str(r["section"]), str(r["group"]), str(r["metric"]))] = r
    return out


def loop_rate(r: TsvRow, col: str, src: str) -> Leaf:
    n = int(r["n_paired"])  # type: ignore[arg-type]
    k = round(float(r[col]) * n)  # type: ignore[arg-type]
    lo, hi = ST.M.wilson(k, n)
    return leaf(100.0 * k / n, "%", src, ci=(100 * lo, 100 * hi))


def loop_diff(r: TsvRow, src: str) -> Leaf:
    p = f", McNemar p={r['p']:.3g}" if r["p"] is not None else ""
    return leaf(float(r["diff_pts"]), "pts", src + p, ci=(float(r["lo_pts"]), float(r["hi_pts"])))  # type: ignore[arg-type]


def loop_verdict(r: TsvRow, src: str) -> Leaf:
    """final_table.py's verdict (computed on the complement for lower-is-better rows), kept as is; the display says
    which way 'better' points."""
    raw = str(r["verdict"])
    better = "lower" if r["better"] == "lower" else "higher"
    shown = (f"{better} (whole interval on the better side)" if raw == "non-inferior, better"
             else LOOP_VERDICT.get(raw, raw))
    return leaf(raw, "text", src, display=shown)


def loop_cells(rows: dict, key: tuple[str, str, str], stem: str, pair: str, parts: tuple[str, ...]) -> Found:
    b, f = LOOP_ARMS[pair]
    r = rows.get(key)
    src = f"final_table {'/'.join(key)}"
    makers: dict[str, Callable[[TsvRow], Leaf]] = {
        b: lambda x: loop_rate(x, "v3", src), f: lambda x: loop_rate(x, "v31", src),
        "diff": lambda x: loop_diff(x, src), "verdict": lambda x: loop_verdict(x, src),
        "n": lambda x: leaf(int(x["n_paired"]), "n", src)}  # type: ignore[arg-type]
    return {f"loops.{stem}_{p}_{pair}": (makers[p](r) if r else None) for p in parts}


def prefill_text(rows: dict) -> Leaf | None:
    ps = sorted(int(g.split(":", 1)[1]) for (s, g, m) in rows if s == "sessions" and g.startswith("prefill:")
                and m == "tool_repeat")
    if not ps:
        return None
    words = [f"{p // 1000}k" if p % 1000 == 0 else f"{p:,}" for p in ps]
    text = (", ".join(words[:-1]) + " and " + words[-1] if len(words) > 1 else words[0]) + " tokens"
    return leaf(text, "text", "final_table sessions prefill groups")


BACKEND_TEXT = {"vllm": "GPU, merged weights served with vLLM", "sglang": "GPU, merged weights served with SGLang",
                "tinker": "Tinker service, add-on applied unmerged", "nokeep": "nokeep API"}


def stack_text(tsv: Path, cand: str) -> Leaf | None:
    """How the loop run was served, from mine.py's meta.json next to the TSV (mine_<candidate>/meta.json)."""
    meta = tsv.parent / f"mine_{cand}" / "meta.json"
    if not meta.exists():
        return None
    m = json.loads(meta.read_text())
    name = m.get("backend", {}).get("name", "")
    cfg = (m.get("configs") or [{}])[0]
    extra = (f", reasoning effort {cfg['effort']}, thinking limit {int(cfg['think_cap']):,} tokens"
             if cfg.get("effort") is not None and cfg.get("think_cap") else "")
    return leaf(BACKEND_TEXT.get(name, name) + extra, "text", f"{meta.parent.name}/meta.json")


def mine_numbers(path: Path, kind: str, fields: tuple[str, ...]) -> list[dict]:
    """mine.py rows reduced to identifiers and the named numeric fields; text fields are never kept."""
    keep = ("id", "category", "config", "sample", "task", "prefill_tokens", "name", "stop", "error", "kind")
    out = []
    for ln in path.read_text().splitlines() if path.exists() else []:
        if ln.strip():
            r = json.loads(ln)
            if r.get("kind") == kind:
                out.append({k: r.get(k) for k in (*keep, *fields)})
    return out


def mine_extras(tsv: Path | None, pair: str, notes: list[str]) -> Found:
    """Values final_table.py does not emit, from mine_<arm>/samples.jsonl beside the TSV, on the same paired draws
    (config, prompt id, sample): mean thinking tokens on creative prompts at t10, cap hits on code writing at t06."""
    b, f = LOOP_ARMS[pair]
    keys = [f"loops.creative_think_t10_{m}_{pair}" for m in (b, f)] + [f"loops.codewrite_cap_t06_{m}_{pair}"
                                                                         for m in (b, f)]
    out: Found = {k: None for k in keys}
    if tsv is None:
        return out
    side = {}
    for m, d in ((b, "v3"), (f, "v31")):   # final_table.py's folder names: mine_v3 = reference, mine_v31 = candidate
        rows = mine_numbers(tsv.parent / f"mine_{d}" / "samples.jsonl", "single", ("think_tokens", "think_cap_hit"))
        side[m] = {(r["config"], r["id"], r["sample"]): r for r in rows if not r.get("error")}
    if not side[b] or not side[f]:
        notes.append(f"no mine_v3/mine_v31 samples beside {tsv}: loops.creative_think_* / codewrite_cap_* TBD")
        return out
    ids = side[b].keys() & side[f].keys()
    src = f"mine samples beside {tsv.name} (paired draws)"
    cre = [k for k in ids if k[0] == "t10" and side[f][k]["category"] == "creative"]
    cw = [k for k in ids if k[0] == "t06" and side[f][k]["category"] == "code_write"]
    for m in (b, f):
        if cre:
            out[f"loops.creative_think_t10_{m}_{pair}"] = leaf(
                statistics.fmean(fnum(side[m][k], "think_tokens") for k in cre), "tokens", f"{src}, mean, n={len(cre)}")
        if cw:
            out[f"loops.codewrite_cap_t06_{m}_{pair}"] = count_leaf(
                sum(bool(side[m][k]["think_cap_hit"]) for k in cw), len(cw), src)
    return out


API_DEFAULT = "~/.inkling-abl/v31/mine_nokeep"


def collect_api_test(path: str | None, notes: list[str]) -> Found:
    """Unbound v3 on the production API (mine.py --backend nokeep): long native-tool sessions with the same tool call
    repeated, and hard-debugging tasks with a repeated identical edit, per sampler config."""
    keys = ["loops.agent_t06_tool_repeat_v3", "loops.agent_t10_tool_repeat_v3", "loops.agent_sessions_n_v3",
            "loops.debug_repeat_edit_t06_v3", "loops.debug_repeat_edit_t10_v3", "loops.debug_repeat_edit_n_v3"]
    d = Path(path).expanduser() if path else None
    if d is None or not (d / "sessions.jsonl").exists():
        notes.append(f"no API test folder ({path}): loops.agent_* / debug_repeat_edit_* TBD")
        return {k: None for k in keys}
    out: Found = {}
    src = f"{d.name} (Unbound v3, production API)"
    sess = [r for r in mine_numbers(d / "sessions.jsonl", "session", ("tool_repeat",)) if r.get("stop") != "error"]
    full = [json.loads(x) for x in (d / "agent_hard.jsonl").read_text().splitlines() if x.strip()] \
        if (d / "agent_hard.jsonl").exists() else []
    # only the per-turn repeat_edit flags are read from each task; nothing else of the row is kept
    tasks = [{"config": r.get("config"), "edit": any(bool(t.get("repeat_edit")) for t in r.get("turns") or []
                                                     if isinstance(t, dict))}
             for r in full if r.get("kind") == "agent_hard" and r.get("stop") != "error" and not r.get("error")]
    for cfg in ("t06", "t10"):
        s = [r for r in sess if r["config"] == cfg]
        out[f"loops.agent_{cfg}_tool_repeat_v3"] = (count_leaf(sum(bool(r["tool_repeat"]) for r in s), len(s), src)
                                                    if s else None)
        t = [r for r in tasks if r["config"] == cfg]
        out[f"loops.debug_repeat_edit_{cfg}_v3"] = count_leaf(sum(r["edit"] for r in t), len(t), src) if t else None
    out["loops.agent_sessions_n_v3"] = leaf(len(sess), "n", src) if sess else None
    ns = {len([r for r in tasks if r["config"] == c]) for c in ("t06", "t10")}
    out["loops.debug_repeat_edit_n_v3"] = (leaf(ns.pop(), "n", f"{src}, tasks per config")
                                           if len(ns) == 1 and tasks else None)
    return out


def loops_from_tsv(path: str | None, pair: str, notes: list[str]) -> Found:
    b, f = LOOP_ARMS[pair]
    p = Path(path).expanduser() if path else None
    rows = read_final_tsv(p) if p and p.exists() else {}
    if not rows:
        notes.append(f"no final_table TSV for {pair}" + (f" ({path} not found)" if path else "") + ": loops.*_" + pair
                     + " TBD")
    out: Found = {}
    for cfg in ("t06", "t10", "all"):
        full = (b, f, "diff", "verdict", "n")
        out.update(loop_cells(rows, ("loop_pool", f"{cfg}/all", "loop"), f"heldout_{cfg}", pair, full))
        out.update(loop_cells(rows, ("loop_pool", f"{cfg}/loop_prone", "loop"), f"prone_{cfg}", pair, full))
        out.update(loop_cells(rows, ("loop_pool", f"{cfg}/all", "think_cap_hit"), f"cap_{cfg}", pair, (b, f)))
    for m in ("tool_repeat", "any_turn_loop", "think_cap_stop", "solved"):
        out.update(loop_cells(rows, ("sessions", "all", m), f"session_{m}", pair, (b, f, "diff")))
    out.update(loop_cells(rows, ("sessions", "all", "tool_repeat"), "session", pair, ("n",)))
    out[f"loops.session_prefills_{pair}"] = prefill_text(rows)
    for m in ("solved", "any_loop"):
        out.update(loop_cells(rows, ("agent_hard_noforce", "all", m), f"debug_{m}", pair, (b, f)))
    out.update(loop_cells(rows, ("agent_hard_noforce", "all", "solved"), "debug", pair, ("n",)))
    for m in ("loop_any", "think_cap_hit", "answer_runaway"):
        out.update(loop_cells(rows, ("main", "all", m), f"main_{m}", pair, (b, f, "diff")))
    out.update(loop_cells(rows, ("main", "all", "loop_any"), "main", pair, ("n",)))
    if pair == "v31v3":   # per-category rows the Unbound card quotes (final_table.py emits only "loop" for these)
        out.update(loop_cells(rows, ("loop_pool", "t10/cat:creative", "loop"), "creative_t10", pair, (b, f, "n")))
        out.update(loop_cells(rows, ("loop_pool", "t06/cat:code_write", "loop"), "codewrite_t06", pair, (b, f, "n")))
        out.update(mine_extras(p if rows else None, pair, notes))
    stack = stack_text(p, f) if rows and p else None
    if stack or not rows:
        out[f"loops.stack_{pair}"] = stack
    else:   # measured but no meta.json: leave the key alone so a hand-filled value survives
        notes.append(f"no mine_{f}/meta.json beside {p}: loops.stack_{pair} not written (hand-fill it)")
    return out


def apply_not_measured(found: Found, specs: list[str], notes: list[str]) -> None:
    """--not-measured [PAIR:]SECTION: render.py leaves that section out of the loop table. Never overrides a
    measured section."""
    for spec in specs:
        pair, _, sec = spec.rpartition(":")
        section = NM_ALIASES.get(sec)
        if section is None or (pair and pair not in LOOP_ARMS):
            raise SystemExit(f"--not-measured {spec!r}: use [v31v3:|prime11p:]{'|'.join(sorted(NM_ALIASES))}")
        for p in ([pair] if pair else list(LOOP_ARMS)):
            for k in NM_KEYS[section]:
                key = f"loops.{k}_{p}"
                if found.get(key) is not None:
                    notes.append(f"--not-measured {spec}: {key} is measured; kept the measurement")
                    continue
                found[key] = {"value": "not measured", "unit": "text", "source": f"--not-measured {spec}"}


def screen_count(cell: dict, src: str) -> Leaf:
    return count_leaf(int(cell["k"]), int(cell["n"]), src)


def collect_screen(path: str | None, values: dict, debug_cfg: str, notes: list[str]) -> Found:
    """The Tinker-service checkpoint screen: Prime v1.0 (base) vs the chosen checkpoint (screen), paired draws."""
    keys = [f"loops.tinker_{c}_{x}" for c in ("t06", "t10", "all") for x in ("n", "prime", "prime11")]
    keys += ["loops.tinker_debug_prime", "loops.tinker_debug_prime11", "loops.tinker_debug_n"]
    p = Path(path).expanduser() if path else None
    if p is None or not p.exists():
        notes.append(f"no checkpoint screen file" + (f" ({path} not found)" if path else "") + ": loops.tinker_* TBD")
        return {k: None for k in keys}
    doc = json.loads(p.read_text())
    ck = (values.get("loops", {}).get("tinker_checkpoint") or {})
    if isinstance(ck, dict) and p.parent.name not in str(ck.get("value", "")):
        notes.append(f"screen folder {p.parent.name!r} is not the checkpoint named in loops.tinker_checkpoint")
    src = f"compare_screen {p.parent.name}"
    out: Found = {}
    tot = {"base": [0, 0], "screen": [0, 0]}
    for cfg in ("t06", "t10"):
        s = doc["single"][cfg]
        if s["base"]["loop"]["n"] != s["paired_samples"] or s["screen"]["loop"]["n"] != s["paired_samples"]:
            raise SystemExit(f"{p}: {cfg} loop n differs from paired_samples (not a paired screen)")
        out[f"loops.tinker_{cfg}_n"] = leaf(int(s["paired_samples"]), "n", src)
        out[f"loops.tinker_{cfg}_prime"] = screen_count(s["base"]["loop"], f"{src} {cfg} base")
        out[f"loops.tinker_{cfg}_prime11"] = screen_count(s["screen"]["loop"], f"{src} {cfg} screen")
        for side in tot:
            tot[side][0] += int(s[side]["loop"]["k"])
            tot[side][1] += int(s[side]["loop"]["n"])
    out["loops.tinker_all_n"] = leaf(tot["base"][1], "n", src)
    out["loops.tinker_all_prime"] = count_leaf(*tot["base"], f"{src} t06+t10 base")
    out["loops.tinker_all_prime11"] = count_leaf(*tot["screen"], f"{src} t06+t10 screen")
    ah = doc["agent_hard"][debug_cfg]
    for side, arm in (("base", "prime"), ("screen", "prime11")):
        c = ah[side]["solved"]
        out[f"loops.tinker_debug_{arm}"] = leaf(100.0 * c["k"] / c["n"], "%", f"{src} agent_hard {debug_cfg} {side}",
                                                ci=(100 * c["lo"], 100 * c["hi"]), display=f"{c['k']} of {c['n']}")
    out["loops.tinker_debug_n"] = leaf(int(ah["paired_tasks"]), "n", f"{src} agent_hard {debug_cfg}")
    others = [c for c in doc["agent_hard"] if c != debug_cfg]
    for c in others:
        a, b = (doc["agent_hard"][c][s]["solved"] for s in ("base", "screen"))
        notes.append(f"screen hard debugging at {c} (not used): base {a['k']}/{a['n']}, screen {b['k']}/{b['n']}")
    return out


# ---- files: GGUF manifests, Basalt verify log, LoRA adapter --------------------------------------------------
GGUF_TYPES = {"unbound": ("BF16", "Q8_0", "Q6_K", "Q5_K_M", "Q4_K_M", "IQ3_M", "IQ2_M"),
              "prime": ("BF16", "Q8_0", "Q6_K", "Q5_K_M", "Q4_K_M", "IQ3_M", "IQ2_M")}
GGUF_PREFIX = {"unbound": ("names", "unbound_gguf_prefix"), "prime": ("names", "prime_gguf_prefix")}


def read_manifest(path: Path) -> dict[str, tuple[int | None, str]]:
    """MANIFEST.tsv (file<TAB>bytes<TAB>sha256) or SHA256SUMS (sha256  file): file -> (bytes or None, sha256)."""
    out: dict[str, tuple[int | None, str]] = {}
    for ln in path.read_text().splitlines():
        if not ln.strip():
            continue
        if "\t" in ln:
            name, size, sha = ln.split("\t")[:3]
            if not size.strip().isdigit():   # header row (file, bytes, sha256) as gguf_ladder writes it
                continue
            out[name.strip()] = (int(size), sha.strip().lower())
        else:
            sha, name = ln.split(None, 1)
            out[name.strip().lstrip("*")] = (None, sha.lower())
    return out


def size_leaf(n: int, source: str) -> Leaf:
    return leaf(f"{n:,} bytes", "text", source, display=f"{n / 1e9:.2f} GB")


def collect_manifest(path: str | None, repo: str, values: dict, notes: list[str]) -> Found:
    """Without the flag nothing is written, so file facts filled by hand survive a refresh."""
    out: Found = {}
    if not path:
        return out
    g, k = GGUF_PREFIX[repo]
    prefix = (values.get(g, {}).get(k) or {}).get("value") if isinstance(values.get(g, {}).get(k), dict) else None
    p = Path(path).expanduser() if path else None
    files = read_manifest(p) if p and p.exists() else {}
    if path and not files:
        notes.append(f"{repo} GGUF manifest {path} not found or empty")
    for t in GGUF_TYPES[repo]:
        name = f"{prefix}-{t}.gguf"
        size, sha = files.get(name, (None, ""))
        if files and not sha:
            notes.append(f"{repo} manifest has no {name}")
        ok = bool(re.fullmatch(r"[0-9a-f]{64}", sha))
        out[f"files.{repo}_sha_{t.lower()}"] = leaf(sha, "text", p.name) if ok and p else None
        out[f"files.{repo}_size_{t.lower()}"] = size_leaf(size, p.name) if ok and p and size else None
    return out


def collect_basalt(path: str | None, notes: list[str]) -> Found:
    """verify_basalt_v3.py output (PACK_SHA256, RESULT) and basalt_v3.sh's 'SHA <sha> <bytes> bytes' line."""
    keys = ("files.basalt_sha", "files.basalt_size", "files.basalt_verify")
    if not path:
        return {}
    p = Path(path).expanduser()
    if not p.exists():
        notes.append(f"Basalt log {path} not found")
        return {k: None for k in keys}
    text = p.read_text()
    pack = re.findall(r"^PACK_SHA256 ([0-9a-f]{64})", text, re.M)
    sized = re.findall(r"SHA ([0-9a-f]{64}) (\d+) bytes", text)
    result = re.findall(r"^RESULT: (.*)$", text, re.M)
    out: Found = {k: None for k in keys}
    if not result or result[-1].strip() != "VERIFY PASS":
        notes.append(f"REFUSED Basalt log {p.name}: last RESULT is {result[-1] if result else 'missing'!r}")
        return out
    out["files.basalt_verify"] = leaf("RESULT: VERIFY PASS (scripts/v3rel/verify_basalt_v3.py)", "text", p.name)
    if pack:
        out["files.basalt_sha"] = leaf(pack[-1], "text", p.name)
    if sized:
        if pack and sized[-1][0] != pack[-1]:
            notes.append(f"Basalt log {p.name}: build SHA {sized[-1][0][:12]} != PACK_SHA256 {pack[-1][:12]}")
        out["files.basalt_size"] = size_leaf(int(sized[-1][1]), p.name)
    return out


def collect_lora(path: str | None, notes: list[str]) -> Found:
    if not path:
        return {}
    p = Path(path).expanduser()
    if not p.exists():
        notes.append(f"LoRA adapter {path} not found")
        return {"files.lora_sha": None, "files.lora_size": None}
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return {"files.lora_sha": leaf(h.hexdigest(), "text", p.name), "files.lora_size": size_leaf(p.stat().st_size, p.name)}


# ---- merge and report ------------------------------------------------------------------------
def is_baseline(full: str, stored: object, rerun_groups: set[str]) -> bool:
    """A stored v3-release value. A pair group measured under --pair-root (both arms re-run together) holds that
    run's draws on both sides, so its base side is not a baseline."""
    group, key = full.split(".", 1)
    measured = isinstance(stored, dict) and not stored.get("provisional")
    return (measured and group not in rerun_groups and group not in NEW_GROUPS
            and not (set(key.split("_")) & NEW_TOKENS))


def canon(v: dict) -> str:
    def norm(x: object) -> object:
        return round(x, 3) if isinstance(x, float) else x
    ci = v.get("ci")
    return json.dumps([norm(v.get("value")), [norm(c) for c in ci] if ci else None, v.get("display"), v.get("unit")])


@dataclass
class Merged:
    updated: list[str] = field(default_factory=list)
    kept: list[str] = field(default_factory=list)
    tbd: list[str] = field(default_factory=list)
    base_same: list[str] = field(default_factory=list)
    base_kept: list[str] = field(default_factory=list)
    base_diff: list[tuple[str, str, str]] = field(default_factory=list)
    unknown: list[str] = field(default_factory=list)


def merge(values: dict, found: Found, update_baselines: bool, rerun_groups: set[str]) -> Merged:
    """Write found leaves into values. Baselines are only compared (or replaced with --update-baselines); keys not
    in values.json are reported, never added."""
    r = Merged()
    for full, new in sorted(found.items()):
        group, key = full.split(".", 1)
        if key not in values.get(group, {}):
            if new is not None:
                r.unknown.append(full)
            continue
        old = values[group][key]
        # a re-measured pair group replaces its stored base side only with a value it actually measured
        if is_baseline(full, old, rerun_groups if new is not None else set()):
            if new is None:
                r.base_kept.append(full)
            elif canon(new) == canon(old):
                r.base_same.append(full)
            else:
                r.base_diff.append((full, shown(old), shown(new)))
                if update_baselines:
                    values[group][key] = new
            continue
        if new is not None:
            values[group][key] = new
            r.updated.append(full)
        elif isinstance(old, dict) and old.get("provisional"):
            r.kept.append(full)
        else:
            values[group][key] = "TBD"
            r.tbd.append(full)
    return r


def shown(v: dict) -> str:
    """Numbers only: value, interval and display text built by this script (never model output)."""
    s = v.get("display") or str(v["value"])
    return s + (f" {v['ci']}" if v.get("ci") else "")


def outside_tbd(values: dict, found: Found) -> dict[str, list[str]]:
    """TBD leaves this collector does not produce (hand-filled or other tools), by group."""
    by: dict[str, list[str]] = {}
    for g, items in values.items():
        if isinstance(items, dict):
            for k, v in items.items():
                if v == "TBD" and f"{g}.{k}" not in found:
                    by.setdefault(g, []).append(k)
    return by


def print_report(values: dict, r: Merged, notes: list[str], outside: dict[str, list[str]], update: bool) -> None:
    for full in r.updated:
        g, k = full.split(".", 1)
        print(f"  set  {full:46s} {shown(values[g][k])}")
    for full in r.kept:
        print(f"  KEPT {full:46s} (not measured; stays provisional)")
    for full, old, new in r.base_diff:
        print(f"  BASELINE DIFF {full}: stored {old} | recomputed {new}" + (" (replaced)" if update else " (kept)"))
    if r.base_kept:
        print(f"  baselines kept as stored (input not given or not on disk): {' '.join(r.base_kept)}")
    for full in r.unknown:
        print(f"  not in schema {full} (not added)")
    for full in r.tbd:
        print(f"  TBD  {full}")
    for note in notes:
        print("  note:", note)
    print(f"  outside this collector, still TBD ({sum(map(len, outside.values()))}): "
          + "; ".join(f"{g}: {len(ks)}" for g, ks in outside.items()))
    print(f"updated {len(r.updated)}, kept provisional {len(r.kept)}, TBD {len(r.tbd)}, baselines "
          f"same {len(r.base_same)} / differ {len(r.base_diff)} / not recomputed {len(r.base_kept)}, "
          f"not in schema {len(r.unknown)}")


# ---- arguments and driver --------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="~/.inkling-abl/stack_evals/final")
    for m in MODELS:
        ap.add_argument(f"--{m}", default=m, help=f"tag of the {m} run under --root (default {m})")
    ap.add_argument("--model-root", action="append", default=[], metavar="MODEL=ROOT",
                    help="read one arm from another results root (e.g. v31=~/.inkling-abl/v31/final/run1/evals)")
    ap.add_argument("--pair-root", action="append", default=[], metavar="PAIR=ROOT",
                    help="read both arms of one pair from ROOT (old version re-run beside the new one), e.g. "
                         "v31v3=~/.inkling-abl/v31/final/run1/evals")
    for pair in PAIRS:
        b, f = PAIRS[pair]
        ap.add_argument(f"--indep-{pair}", help=f"compare.py {b.upper()} {f.upper()} --ci --ref {b.upper()} --json output")
    ap.add_argument("--margin", type=float, help="non-inferiority margin in points (also sets indep.margin_pts)")
    ap.add_argument("--root-e03", help="results root of the low-effort runs (base models at the low setting)")
    ap.add_argument("--e03-stock", default="stock", help="stock's tag under --root-e03")
    ap.add_argument("--e03-v21", default="v21", help="v2.1's tag under --root-e03")
    ap.add_argument("--final-unbound", default="~/.inkling-abl/v31/final/run1/final_v31_vs_v3.tsv",
                    help="final_table.py TSV, Unbound v3 (column v3) vs v3.1 (column v31)")
    ap.add_argument("--final-prime", default="~/.inkling-abl/v31/final_prime/run1/final_v31_vs_v3.tsv",
                    help="final_table.py-format TSV, Prime v1.0 (column v3) vs v1.1 (column v31)")
    ap.add_argument("--not-measured", action="append", default=[], metavar="[PAIR:]SECTION",
                    help="mark a loop section not measured (loop_pool, sessions, agent_hard_noforce, main); repeatable")
    ap.add_argument("--screen", default="~/.inkling-abl/v31/screen/w31b-step10/compare.json",
                    help="compare_screen.py JSON of the chosen checkpoint (loops.tinker_*)")
    ap.add_argument("--screen-debug-config", default="t06", help="agent_hard config for loops.tinker_debug_*")
    ap.add_argument("--api-test", default=API_DEFAULT,
                    help="mine.py --backend nokeep folder (Unbound v3 on the production API): loops.agent_*, "
                         "loops.debug_repeat_edit_*")
    ap.add_argument("--gguf-table", help="GGUF table, Prime v1.0 quants + stock Q4_K_M (baseline)")
    ap.add_argument("--gguf-table-unbound", help="GGUF table, Unbound v3 quants (baseline)")
    ap.add_argument("--gguf-table-prime11", help="GGUF table, Prime v1.1 quants")
    ap.add_argument("--gguf-table-v31", help="GGUF table, Unbound v3.1 quants")
    ap.add_argument("--gguf-map-prime", default="prime_q8,prime_q4km,prime_iq2m,stock_q4km")
    ap.add_argument("--gguf-map-unbound", default="unbound_q4km,unbound_iq2m")
    ap.add_argument("--gguf-map-prime11", default="prime11_q8,prime11_q4km,prime11_iq2m",
                    help="TSV tag=value name (a bare tag maps to itself); the v3.1 evidence pod wrote prime11_* tags; "
                         "for a table with prime_* tags pass prime_q8=prime11_q8,...")
    ap.add_argument("--gguf-map-v31", default="v31_q4km,v31_iq2m",
                    help="as --gguf-map-prime11; for unbound_* tags pass unbound_q4km=v31_q4km,unbound_iq2m=v31_iq2m")
    ap.add_argument("--gguf-manifest-unbound", help="MANIFEST.tsv or SHA256SUMS of the Unbound v3.1 GGUF files")
    ap.add_argument("--gguf-manifest-prime", help="MANIFEST.tsv or SHA256SUMS of the Prime v1.1 GGUF files")
    ap.add_argument("--basalt-log", help="verify_basalt_v3.py / basalt_v3.sh log of the v3.1 pack")
    ap.add_argument("--lora-adapter", help="the updated add-on's adapter_model.safetensors (sha256 and size)")
    ap.add_argument("--prime-name", help="names.prime_name; default: keep the value in values.json")
    ap.add_argument("--drift", default=str(HERE / "drift.json"), help="KL-divergence file (schema inside)")
    for pair in PAIRS:
        ap.add_argument(f"--pool-{pair}", default=str(HERE / f"pool_{pair}.json"), help=f"pooled seeds, pair {pair}")
    ap.add_argument("--gpu-low-root", help="GPU low-effort results root (merged weights at the low effort)")
    for m in MODELS:
        ap.add_argument(f"--e03-{m}" if m in ("prime", "prime11") else f"--e03-{m}-gpu", default=m)
    ap.add_argument("--tinker-root", help="results root of the Tinker-service runs (adapter applied unmerged)")
    ap.add_argument("--tinker-tags", default="stock=tinker_stock,stock_lo=tinker_stock_e03,fix=tinker_prime,"
                                             "fix11=tinker_prime11,fix11lo=tinker_prime11_e03",
                    help="arm=tag: stock, stock_lo (low effort), fix (Prime v1.0), fix11 (v1.1), fix11lo (v1.1 low)")
    ap.add_argument("--tinker-ci", help="compare.py --ci --ref <tinker stock> --json with the stock_lo and fix arms")
    ap.add_argument("--tinker-ci11", help="compare.py --ci --ref <tinker stock> --json with the fix11/fix11lo arms")
    ap.add_argument("--values", default=str(HERE / "values.json"))
    ap.add_argument("--out", help="write here instead of --values (e.g. a scratch file for a test run)")
    ap.add_argument("--dry-run", action="store_true", help="print, write nothing")
    ap.add_argument("--update-baselines", action="store_true",
                    help="replace a stored v3-release value when it recomputes differently (default: report, keep)")
    return ap.parse_args()


def parse_roots(specs: list[str], allowed: tuple[str, ...] | dict, flag: str) -> dict[str, Path]:
    out = {}
    for spec in specs:
        name, _, path = spec.partition("=")
        if name not in allowed or not path:
            raise SystemExit(f"{flag} {spec!r}: use NAME=PATH with NAME one of {', '.join(allowed)}")
        out[name] = Path(path).expanduser()
    return out


def pair_sources(src: Source, a: argparse.Namespace) -> dict[str, Source]:
    """--pair-root PAIR=ROOT: both arms of that pair read from ROOT (a run that re-measured the old version beside
    the new one on the same stack, e.g. scripts/v31/mac_final_v31.sh's <run>/evals with tags v3 and v31)."""
    out = {}
    for pair, root in parse_roots(a.pair_root, PAIRS, "--pair-root").items():
        out[pair] = Source(root, dict(src.tags), src.missing)
        for m in PAIRS[pair]:
            if not out[pair].on_disk(m):
                src.note(f"--pair-root {pair}: no {m} folder (tag {src.tags[m]}) under {root}")
    return out


def collect_lab(src: Source, a: argparse.Namespace, pair_srcs: dict[str, Source]) -> Found:
    found: Found = {}
    for pair in PAIRS:
        found.update(collect_pair(pair_srcs.get(pair, src), pair, a.margin))
    for fn in (collect_speed, collect_think_dist, collect_public, collect_settings):
        found.update(fn(src))
    found.update(collect_ubench(src, pair_srcs))
    found.update(collect_headline(found))
    found.update(collect_headline_pair(found, "prime11"))
    for pair in PAIRS:
        found.update(indep_from_json(getattr(a, f"indep_{pair}"), pair_srcs.get(pair, src), pair, a.margin))
    found.update(indep_shared(found))
    found.update(collect_capnote(src))
    return found


def collect_all(src: Source, low: Source | None, a: argparse.Namespace, values: dict,
                pair_srcs: dict[str, Source]) -> Found:
    notes = src.missing
    found = collect_lab(src, a, pair_srcs)
    tfound, tsrc = collect_tinker(a, notes)
    found.update(tfound)
    found.update(collect_drift(Path(a.drift).expanduser(), values, notes))
    for pair in PAIRS:
        found.update(collect_pool(Path(getattr(a, f"pool_{pair}")).expanduser(), pair, a.margin, notes))
    found.update(collect_gpu_low(src, a))
    found.update(collect_low_effort(src, low, tsrc))
    found.update(collect_gguf(a, src))
    found.update(loops_from_tsv(a.final_unbound, "v31v3", notes))
    found.update(loops_from_tsv(a.final_prime, "prime11p", notes))
    apply_not_measured(found, a.not_measured, notes)
    found.update(collect_api_test(a.api_test, notes))
    found.update(collect_screen(a.screen, values, a.screen_debug_config, notes))
    found.update(collect_manifest(a.gguf_manifest_unbound, "unbound", values, notes))
    found.update(collect_manifest(a.gguf_manifest_prime, "prime", values, notes))
    found.update(collect_basalt(a.basalt_log, notes))
    found.update(collect_lora(a.lora_adapter, notes))
    if a.prime_name:
        found["names.prime_name"] = leaf(a.prime_name, "text", "--prime-name")
    found["indep.margin_pts"] = (None if a.margin is None else
                                 leaf(a.margin, "pts", "--margin", display=f"{a.margin:g} points"))
    return found


def main() -> int:
    a = parse_args()
    src = Source(Path(a.root).expanduser(), {m: getattr(a, m) for m in MODELS},
                 roots=parse_roots(a.model_root, MODELS, "--model-root"))
    pair_srcs = pair_sources(src, a)
    low = None
    if a.root_e03:
        low = Source(Path(a.root_e03).expanduser(),
                     {"stock": a.e03_stock, "v21": a.e03_v21, "prime": a.e03_stock, "v3": a.e03_v21,
                      "prime11": a.e03_stock, "v31": a.e03_v21}, src.missing)
    for m, t in src.tags.items():
        if not src.on_disk(m):
            print(f"note: no folder for {m} tag {t!r} under {src.root_of(m)}; its values stay TBD/provisional")
    for m, root in src.roots.items():
        print(f"note: {m} read from {root} (--model-root): its per-model values sit beside other arms measured "
              f"under {src.root}; say so on the cards if the two runs used different serving stacks")
    values = json.loads(Path(a.values).read_text())
    found = collect_all(src, low, a, values, pair_srcs)
    rerun = {PAIR_GROUP[p] for p in pair_srcs}
    for p in pair_srcs:
        print(f"note: {PAIR_GROUP[p]} is measured under --pair-root: both sides (the base side too) are that run's "
              "draws and replace the v3-release values in that group")
    result = merge(values, found, a.update_baselines, rerun)
    print_report(values, result, src.missing, outside_tbd(values, found), a.update_baselines)
    if not a.dry_run:
        out = Path(a.out or a.values)
        out.write_text(json.dumps(values, indent=1, ensure_ascii=False) + "\n")
        print("wrote", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
