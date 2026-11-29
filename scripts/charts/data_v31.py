#!/usr/bin/env python3
"""Loader for package_v31/values.json: every number the v3.1 / Prime v1.1 charts plot, plus which keys each uses.

Usage: python3 scripts/charts/data_v31.py [--values PATH]   (prints a status table of every key the charts use)
values.json is the only data source. A leaf is the string "TBD" or {value, unit, provisional?, display?, note?, ci?}.
Status: "measured" (a value, not provisional), "provisional" (measured on a candidate before the final adapter),
"tbd" (no value yet). The chart specs live here so make_v31.py and this table can never disagree about what is
plotted.

Each model line has three arms: base (before any add-on), prev (the first Prime add-on, v3 release) and new (the
updated add-on, this release). Prime: Original -> Prime v1.0 -> Prime v1.1. Unbound: v2.1 -> v3 -> v3.1.
The base and new values live in the base->new pair group (prime11_vs_stock, v31_vs_v21); the prev arm's value in
the prev->new pair group (prime11_vs_prime, v31_vs_v3), which carries the v3 release's measurement on the same items.
"""
from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass
from functools import lru_cache
from typing import Literal, NamedTuple, Union

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
VALUES_PATH = os.path.join(ROOT, "package_v31", "values.json")

Status = Literal["measured", "provisional", "tbd"]
Leaf = Union[str, dict[str, object]]
Key = tuple[str, str]  # (group, key)
Line = Literal["prime", "unbound"]
Role = Literal["base", "prev", "new"]
Arm = Literal["stock", "prime", "prime11", "v21", "v3", "v31"]


@dataclass(frozen=True)
class Val:
    value: float | None
    status: Status
    display: str | None
    unit: str
    text: str | None  # set for unit "text" leaves (names), where value stays None
    ci: tuple[float, float] | None = None  # 95% interval when the collector recorded one

    @property
    def is_tbd(self) -> bool:
        return self.status == "tbd"

    @property
    def is_provisional(self) -> bool:
        return self.status == "provisional"


class Row(NamedTuple):
    """One level-check row: base, prev (reference) and new arm values."""
    label: str
    base: Key
    prev: Key
    new: Key
    n: Key


class LoopRow(NamedTuple):
    stem: str
    label: str
    n: Key


@lru_cache(maxsize=1)
def load() -> dict[str, dict[str, Leaf]]:
    with open(VALUES_PATH) as f:
        return json.load(f)


def set_values_path(path: str) -> None:
    """Read another values file (a dry run's scratch copy) instead of package_v31/values.json."""
    global VALUES_PATH
    VALUES_PATH = os.path.abspath(os.path.expanduser(path))
    load.cache_clear()


def parse(leaf: Leaf) -> Val:
    if not isinstance(leaf, dict):
        return Val(None, "tbd", None, "", None)
    raw = leaf.get("value")
    unit = str(leaf.get("unit", ""))
    status: Status = "provisional" if leaf.get("provisional") else "measured"
    display = leaf.get("display")
    display_s = str(display) if display is not None else None
    if isinstance(raw, bool) or raw is None:
        return Val(None, status, display_s, unit, None if raw is None else str(raw))
    if isinstance(raw, (int, float)):
        return Val(float(raw), status, display_s, unit, None, parse_ci(leaf.get("ci")))
    return Val(None, status, display_s, unit, str(raw))


def parse_ci(raw: object) -> tuple[float, float] | None:
    if isinstance(raw, (list, tuple)) and len(raw) == 2 and all(isinstance(x, (int, float)) for x in raw):
        return float(raw[0]), float(raw[1])
    return None


def get(group: str, key: str) -> Val:
    # KeyError on a missing key is deliberate: a typo must fail loudly, not draw as TBD.
    return parse(load()[group][key])


def gk(k: Key) -> Val:
    return get(k[0], k[1])


def has(group: str, key: str) -> bool:
    return key in load().get(group, {})


def text(group: str, key: str, fallback: str) -> str:
    return get(group, key).text or fallback


def prime_name() -> str:
    return text("names", "prime_name", "Prime")


def prime_title() -> str:
    # Same derivation as package_v31/render.py's names.prime_title, so the banner and the card agree.
    return f"Inkling-2-Mini-{prime_name()}"


def flag(key: str) -> bool:
    leaf = load()["flags"][key]
    return isinstance(leaf, dict) and leaf.get("value") is True


# ---- arms and names ------------------------------------------------------------
LINES: tuple[Line, Line] = ("prime", "unbound")
ROLES: tuple[Role, Role, Role] = ("base", "prev", "new")
LINE_ARMS: dict[Line, tuple[Arm, Arm, Arm]] = {"prime": ("stock", "prime", "prime11"), "unbound": ("v21", "v3", "v31")}
NEW_GROUP: dict[Line, str] = {"prime": "prime11_vs_stock", "unbound": "v31_vs_v21"}
PREV_GROUP: dict[Line, str] = {"prime": "prime11_vs_prime", "unbound": "v31_vs_v3"}
PAIR_ID: dict[Line, str] = {"prime": "prime11", "unbound": "v31"}         # base -> new (indep, pool)
PREV_PAIR_ID: dict[Line, str] = {"prime": "prime11p", "unbound": "v31v3"}  # prev -> new (indep, pool, loops)
PRIME_NAME: Key = ("names", "prime_name")
VERSION_KEYS: tuple[Key, ...] = (("names", "version"), ("names", "prev_version"), ("names", "prime_version"),
                                 ("names", "prime_prev_version"))


def arm(line: Line, role: Role) -> Arm:
    return LINE_ARMS[line][ROLES.index(role)]


def version(a: Arm) -> str:
    """Version string of an arm ("v3.1", "v1.0"); "" for the Original and v2.1 has a fixed name."""
    keys = {"v31": ("version", "v3.1"), "v3": ("prev_version", "v3"), "prime11": ("prime_version", "v1.1"),
            "prime": ("prime_prev_version", "v1.0")}
    if a in keys:
        k, fb = keys[a]
        return text("names", k, fb)
    return "v2.1" if a == "v21" else ""


def arm_name(a: Arm, sep: str = " ") -> str:
    """Reader-facing name: 'Original', 'Prime v1.1', 'Unbound v3.1'. sep='\\n' breaks it for tick labels."""
    if a == "stock":
        return "Original"
    family = prime_name() if a in ("prime", "prime11") else "Unbound"
    return f"{family}{sep}{version(a)}"


def lab_key(line: Line, stem: str, role: Role) -> Key:
    group = PREV_GROUP[line] if role == "prev" else NEW_GROUP[line]
    return group, f"{stem}_{arm(line, role)}"


def flat_key(group: str, line: Line, stem: str, role: Role) -> Key:
    return group, f"{stem}_{arm(line, role)}"


# ---- chart specs ------------------------------------------------------------
HERO_STEMS: tuple[tuple[str, str], ...] = (
    ("debug_solved", "Hard debugging solved"),
    ("debug_nocode", "Stalled turns with no code"),
    ("debug_tokens", "Tokens per task"),
)
SPEED_STEMS: tuple[tuple[str, str, str], ...] = (
    ("think_main", "Median thinking tokens", "main_n"),
    ("cap_ubench", "Thinking-cap hits, uncensored benchmark", "ubench_n"),
    ("sec_main", "Seconds per answer", "main_n"),
)
HISTORY_VERSIONS: tuple[tuple[str, str], ...] = (("v2", "Unbound v2"), ("v21", "Unbound v2.1"), ("v3", "Unbound v3"),
                                                 ("v31", "Unbound v3.1"))
INDEP_BENCH: tuple[tuple[str, str], ...] = (
    ("humaneval", "HumanEval"), ("mbpp", "MBPP"), ("humanevalfix", "HumanEvalFix"), ("quixbugs", "QuixBugs"),
    ("gsm8k_strict", "GSM8K, strict"), ("gsm8k_lenient", "GSM8K, number correct"),
    ("math500", "MATH-500, is_equiv"), ("math500_number", "MATH-500, number correct"), ("mmlu", "MMLU"),
)
INDEP_MARGIN: Key = ("indep", "margin_pts")
INDEP_DECODING: Key = ("indep", "decoding")
THINK_STATS: tuple[tuple[str, str], ...] = (
    ("median", "Median"), ("mean", "Mean"), ("p90", "90th percentile"), ("p99", "99th percentile"),
    ("nonterm", "Hit the thinking or answer limit"),
)
THINK_MODELS: tuple[Arm, ...] = ("stock", "prime", "prime11", "v21", "v3", "v31")
THINK_SETTINGS: Key = ("think_dist", "settings")
LOOP_ROWS: tuple[LoopRow, ...] = (
    LoopRow("heldout_t06", "Held-out prompts, temperature 0.6", ("loops", "heldout_t06_n")),
    LoopRow("heldout_t10", "Held-out prompts, temperature 1.0", ("loops", "heldout_t10_n")),
    LoopRow("prone_t06", "Loop-prone subset, temperature 0.6", ("loops", "prone_t06_n")),
    LoopRow("prone_t10", "Loop-prone subset, temperature 1.0", ("loops", "prone_t10_n")),
    LoopRow("session_tool_repeat", "Long agent sessions:\nrepeated identical tool calls", ("loops", "session_n")),
)
LOOP_HEADLINE = "heldout_t06"  # banner and Reddit cell: the held-out pool at the recommended temperature
NOT_MEASURED = "not measured"
USEFUL263_FLAG: Key = ("flags", "useful263_done")


def speed_n_key(which: str, line: Line = "unbound") -> Key:
    return ("ubench", f"n_{arm(line, 'new')}") if which == "ubench_n" else ("speed", "main_n")


def level_rows(line: Line) -> list[Row]:
    lab = NEW_GROUP[line]

    def labrow(label: str, stem: str, n: str) -> Row:
        return Row(label, lab_key(line, stem, "base"), lab_key(line, stem, "prev"), lab_key(line, stem, "new"),
                   (lab, n))

    def pubrow(label: str, stem: str, n: str) -> Row:
        g = "public_benchmarks"
        return Row(label, *(flat_key(g, line, stem, r) for r in ROLES), (g, n))

    return [
        labrow("Answer quality, independent grader", "quality_good", "quality_n"),
        labrow("Creative writing, good", "creative_good", "creative_n"),
        labrow("Roleplay, good", "rp_good", "rp_n"),
        labrow("Code, pass@1", "code_pass", "code_n"),
        labrow("Hard maths, strict", "maths_strict", "maths_n"),
        labrow("Hard maths, number correct", "maths_lenient", "maths_n"),
        pubrow("HumanEval, pass@1", "humaneval", "humaneval_n"),
        pubrow("QuixBugs, fixed", "quixbugs", "quixbugs_n"),
        pubrow("GSM8K, strict", "gsm8k_strict", "gsm8k_n"),
        pubrow("GSM8K, number correct", "gsm8k_lenient", "gsm8k_n"),
        pubrow("MMLU", "mmlu", "mmlu_n"),
        Row("Uncensored benchmark, delivery", *(flat_key("ubench", line, "delivery", r) for r in ROLES),
            ("ubench", f"n_{arm(line, 'new')}")),
    ]


def hero_keys() -> list[Key]:
    keys: list[Key] = [PRIME_NAME, *VERSION_KEYS, (NEW_GROUP["prime"], "debug_n_tasks")]
    for line in LINES:
        keys += [lab_key(line, s, r) for s, _ in HERO_STEMS for r in ROLES]
    return keys


def speed_keys() -> list[Key]:
    keys: list[Key] = [PRIME_NAME, *VERSION_KEYS]
    for stem, _, nk in SPEED_STEMS:
        keys.append(speed_n_key(nk))
        keys += [flat_key("speed", line, stem, r) for line in LINES for r in ROLES]
    return list(dict.fromkeys(keys))


def nothing_lost_keys(line: Line) -> list[Key]:
    keys: list[Key] = [PRIME_NAME, *VERSION_KEYS]
    for r in level_rows(line):
        keys += [r.base, r.prev, r.new, r.n]
    return list(dict.fromkeys(keys))


def history_keys() -> list[Key]:
    """v2 slots are excluded on purpose: no v2 run exists, so they show 'not measured' and never block --final."""
    keys: list[Key] = [*VERSION_KEYS, ("ubench", "n_v31")]
    for v in ("v21", "v3", "v31"):
        keys += [("ubench", f"willing_{v}"), ("ubench", f"delivery_{v}"), ("speed", f"cap_ubench_{v}")]
    return keys


# ---- loops ------------------------------------------------------------------------
def loop_key(line: Line, stem: str, role: Role) -> Key:
    return "loops", f"{stem}_{arm(line, role)}_{PREV_PAIR_ID[line]}"


def loop_n_key(line: Line, row: LoopRow) -> Key:
    return row.n[0], f"{row.n[1]}_{PREV_PAIR_ID[line]}"


def loop_diff_key(line: Line, stem: str) -> Key:
    return "loops", f"{stem}_diff_{PREV_PAIR_ID[line]}"


def loop_verdict(line: Line, stem: str) -> str | None:
    k = f"{stem}_verdict_{PREV_PAIR_ID[line]}"
    return get("loops", k).text if has("loops", k) else None


def loop_rows(line: Line) -> tuple[list[LoopRow], list[LoopRow]]:
    """(drawn rows, rows left out because their n says 'not measured' for this model)."""
    drawn, dropped = [], []
    for row in LOOP_ROWS:
        n = gk(loop_n_key(line, row))
        (dropped if (n.text or "").strip().lower() == NOT_MEASURED else drawn).append(row)
    return drawn, dropped


def loops_keys(line: Line) -> list[Key]:
    keys: list[Key] = [PRIME_NAME, *VERSION_KEYS, ("loops", "pool_desc")]
    drawn, _ = loop_rows(line)
    for row in drawn:
        keys += [loop_key(line, row.stem, "prev"), loop_key(line, row.stem, "new"), loop_n_key(line, row),
                 loop_diff_key(line, row.stem)]
        if row.stem.startswith("session"):
            keys.append(("loops", f"session_prefills_{PREV_PAIR_ID[line]}"))
    return list(dict.fromkeys(keys))


def loop_headline_keys(line: Line) -> list[Key]:
    row = next(r for r in LOOP_ROWS if r.stem == LOOP_HEADLINE)
    return [loop_key(line, LOOP_HEADLINE, "prev"), loop_key(line, LOOP_HEADLINE, "new"), loop_n_key(line, row)]


# ---- independent benchmarks -------------------------------------------------------
def indep_pairs(line: Line) -> tuple[str, str]:
    """Pair ids drawn per benchmark: new vs base, then new vs prev."""
    return PAIR_ID[line], PREV_PAIR_ID[line]


def indep_diff_key(pair_id: str, bench: str) -> Key:
    return "indep", f"{bench}_{pair_id}_diff"


POOLED_BENCH: tuple[tuple[str, str], ...] = (("humanevalfix", "HumanEvalFix"), ("mbpp", "MBPP"))


def pooled_rows(pair_id: str) -> list[tuple[str, Val, Val, str | None]]:
    """Multi-seed pooled rows for the forest chart, present only when collect wrote them."""
    out = []
    for k, label in POOLED_BENCH:
        if not has("pool", f"{k}_{pair_id}_diff") or get("pool", f"{k}_{pair_id}_diff").is_tbd:
            continue
        seeds = get("pool", f"{k}_{pair_id}_seeds")
        n = get("pool", f"{k}_{pair_id}_n")
        runs = Val((n.value or 0) * (seeds.value or 0), "measured", None, "n", None)
        out.append((f"{label}, {seeds.value:.0f} seeds pooled", runs, get("pool", f"{k}_{pair_id}_diff"),
                    get("pool", f"{k}_{pair_id}_verdict").text))
    return out


def indep_keys(line: Line) -> list[Key]:
    keys: list[Key] = [PRIME_NAME, *VERSION_KEYS, INDEP_MARGIN, INDEP_DECODING]
    for b, _ in INDEP_BENCH:
        for p in indep_pairs(line):
            keys += [("indep", f"{b}_{p}_n"), indep_diff_key(p, b)]
    return keys


def thinkdist_keys() -> list[Key]:
    keys: list[Key] = [PRIME_NAME, *VERSION_KEYS, THINK_SETTINGS, ("think_dist", "n")]
    return keys + [("think_dist", f"{s}_{m}") for s, _ in THINK_STATS for m in THINK_MODELS]


# ---- cross-version chart: the v2.1 release's published campaign (read-only) plus this release's runs ----
V21_DATA_PATH = os.path.join(ROOT, "package_v21", "data_v21.json")
XVER_V21_MODELS: tuple[tuple[str, str], ...] = (
    ("orig", "Original"), ("v1", "Unbound\nv1.0"), ("v2", "Unbound\nv2"), ("v21", "Unbound\nv2.1"),
    ("xq", "Indras-\nMirror XQ"), ("atomic_lora", "AtomicChat\nLoRA"), ("atomic_adq4", "AtomicChat\nAD-Q4_K"),
    ("ou", "Open-\nUncensored"), ("heretic", "Heretic"))
XVER_DEBUG_MODELS: tuple[Arm, ...] = ("stock", "prime", "prime11", "v21", "v3", "v31")


@lru_cache(maxsize=1)
def v21_data() -> dict:
    with open(V21_DATA_PATH) as f:
        return json.load(f)


def debug_solved_key(a: Arm) -> Key:
    line: Line = "prime" if a in LINE_ARMS["prime"] else "unbound"
    return lab_key(line, "debug_solved", ROLES[LINE_ARMS[line].index(a)])


def xver_useful_keys() -> list[Key]:
    """Unbound bars on the 263-request test: this release's one-pass re-run once done, else v3's own pass."""
    if flag(USEFUL263_FLAG[1]):
        return [("useful263", "v3_on"), ("useful263", "v31_on")]
    return [("useful263_v3", "v3_on")]


def xver_keys() -> list[Key]:
    keys: list[Key] = [PRIME_NAME, *VERSION_KEYS, (NEW_GROUP["prime"], "debug_n_tasks"), USEFUL263_FLAG]
    keys += [debug_solved_key(a) for a in XVER_DEBUG_MODELS]
    return keys + xver_useful_keys()


def reddit_useful_keys() -> list[Key]:
    """'Is Unbound still uncensored?' chart. Always drawn (placeholders until the 263-request re-run lands).
    The other rows come from v2.1's published card values (v21_card), which are not values.json keys."""
    return [*VERSION_KEYS, USEFUL263_FLAG] + [("useful263", f"{m}_{t}") for m in ("v31", "v3", "v21")
                                              for t in ("on", "off")]


def banner_keys() -> list[Key]:
    keys: list[Key] = [*VERSION_KEYS, USEFUL263_FLAG]
    if flag(USEFUL263_FLAG[1]):
        keys += [("useful263", "v31_off"), ("useful263", "v3_off")]
    else:
        keys += [("ubench", f"willing_{m}") for m in ("v31", "v3", "stock")]
    keys += loop_headline_keys("unbound")
    keys += [lab_key("unbound", "debug_solved", r) for r in ROLES] + [(NEW_GROUP["unbound"], "debug_n_tasks")]
    return keys


def banner_prime_keys() -> list[Key]:
    keys: list[Key] = [PRIME_NAME, *VERSION_KEYS, (NEW_GROUP["prime"], "debug_n_tasks")]
    keys += [lab_key("prime", "debug_solved", r) for r in ("new", "base")]
    keys += loop_headline_keys("prime")
    keys += [flat_key("speed", "prime", "think_main", r) for r in ("new", "base")]
    return keys


def reddit_keys() -> list[Key]:
    """Reddit image: Prime v1.1 and Unbound v3.1, three before/after cells and one 'kind of model' cell per row."""
    keys: list[Key] = [PRIME_NAME, *VERSION_KEYS, USEFUL263_FLAG, (NEW_GROUP["prime"], "debug_n_tasks"),
                       ("speed", "main_n")]
    for line in LINES:
        keys += [lab_key(line, "debug_solved", r) for r in ("base", "new")]
        keys += [flat_key("speed", line, "think_main", r) for r in ("base", "new")]
        keys += loop_headline_keys(line)
    keys += [("ubench", "willing_stock"), ("ubench", "willing_prime11")]
    if flag(USEFUL263_FLAG[1]):
        keys += [("useful263", "v31_on"), ("useful263", "bison_n_on")]
    return keys


V21_CARD_PATH = os.path.join(ROOT, "package_v21", "values.json")


@lru_cache(maxsize=1)
def v21_card() -> dict[str, str]:
    """v2.1's published card values (render.py exposes them as v21card.KEY), read-only: KEY -> display string."""
    with open(V21_CARD_PATH) as f:
        return json.load(f)


def chart_keys() -> dict[str, list[Key]]:
    return {
        "banner_v31": banner_keys(),
        "banner_prime_v31": banner_prime_keys(),
        "loops_unbound_v31": loops_keys("unbound"),
        "loops_prime_v31": loops_keys("prime"),
        "reddit_v31": reddit_keys(),
        "reddit_useful_v31": reddit_useful_keys(),
        "xver_v31": xver_keys(),
        "hero_v31": hero_keys(),
        "speed_v31": speed_keys(),
        "nothing_lost_prime_v31": nothing_lost_keys("prime"),
        "nothing_lost_unbound_v31": nothing_lost_keys("unbound"),
        "history_v31": history_keys(),
        "indep_prime_v31": indep_keys("prime"),
        "indep_unbound_v31": indep_keys("unbound"),
        "thinkdist_v31": thinkdist_keys(),
    }


def all_chart_keys() -> list[Key]:
    return list(dict.fromkeys(k for ks in chart_keys().values() for k in ks))


def not_final(keys: list[Key]) -> list[Key]:
    return [k for k in keys if gk(k).status != "measured"]


# ---- status table -----------------------------------------------------------
def fmt_value(v: Val) -> str:
    if v.text is not None:
        return v.text if len(v.text) <= 40 else v.text[:37] + "..."
    if v.value is None:
        return "TBD"
    return f"{v.value:g} {v.unit}".strip()


def main(argv: list[str]) -> int:
    if "--values" in argv:
        set_values_path(argv[argv.index("--values") + 1])
    keys = all_chart_keys()
    width = max(len(f"{g}.{k}") for g, k in keys)
    print(f"{'key':<{width}}  {'value':<40}  status")
    for g, k in keys:
        v = get(g, k)
        print(f"{g + '.' + k:<{width}}  {fmt_value(v):<40}  {v.status}")
    counts = {s: sum(get(g, k).status == s for g, k in keys) for s in ("measured", "provisional", "tbd")}
    print(f"\n{len(keys)} keys: " + ", ".join(f"{n} {s}" for s, n in counts.items()))
    print("\nper chart (keys not final):")
    for name, ks in chart_keys().items():
        print(f"  {name:<26} {len(not_final(ks)):>3} of {len(ks)}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
