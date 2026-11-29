#!/usr/bin/env python3
"""Build the GitHub manifest for gh_publish_v31.py from the worktree's own changes, and audit what it would ship.

    gh_manifest_v31.py --out-tsv M.tsv --out-audit A.txt [--worktree DIR] [--include-prompts] [--strict]

Rows = untracked + modified files from `git -C <worktree> status --porcelain` minus the HOLD list (v3's, kept),
plus package_v31/dist/github/README.md -> README.md. Local only: no network.

Audit over every included file: local home-directory or temp paths, secret-looking strings (same regex as the
publisher; the match itself is never printed), Tinker checkpoint URIs, IP:port pairs, prompt text in JSON/JSONL, and files
the publisher would refuse (over 5 MB, binary). --strict exits 1 on any finding.
"""
from __future__ import annotations

import argparse
import fnmatch
import json
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gh_publish_v31 as GP  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
GITHUB_README = "package_v31/dist/github/README.md"
HOLD = ("scripts/v3rl/*", "scripts/tinker/uncensor_*", "scripts/tinker/eval_uncensor.py", "scripts/tinker/queue_uncensor.sh",
        "scripts/tinker/systems_spread.jsonl", "scripts/tinker/lab_page.py", "scripts/v3/compare_page.*", "v3/PLAN.md",
        "package_v3/launch/*", "package_v31/launch/*", "*/dist/launch/*", "package_v3*/preview.html",
        "package_v3*/LAUNCH_CHECKLIST.md", "package_v3/edit_cards*.py", "*.DS_Store", "*__pycache__*", "*.pyc",
        "scripts/v31/evidence/*")
PROMPT_FILES = ("scripts/v31/prompts_loop.jsonl", "scripts/v31/prompt_bank.py")
MAYBE_PROMPT = ("scripts/v31/configs_sweep.json",)
IP_PORT = re.compile(rb"\b((?:\d{1,3}\.){3}\d{1,3}):(\d{2,5})\b")
LOOPBACK = (b"127.0.0.1", b"0.0.0.0")
TINKER = re.compile(rb"tinker:/[/]")  # bracketed so this file does not match itself
PROMPT_KEY = re.compile(rb'"(prompt|messages|question|instruction)"\s*:\s*["\[]')


def changed_paths(wt: Path) -> tuple[list[str], list[str]]:
    """-> (untracked + modified/added paths, deleted paths). -z keeps odd names intact; renames give the new name."""
    out = subprocess.run(["git", "-C", str(wt), "status", "--porcelain=v1", "-z", "--untracked-files=all"],
                         capture_output=True, check=True).stdout.decode()
    fields = out.split("\0")
    keep, deleted, i = [], [], 0
    while i < len(fields):
        f = fields[i]
        i += 1
        if len(f) < 4:
            continue
        xy, path = f[:2], f[3:]
        if "R" in xy or "C" in xy:
            i += 1  # the next field is the old name
        (deleted if "D" in xy else keep).append(path)
    return sorted(set(keep)), sorted(deleted)


def has_prompt_text(path: Path) -> bool:
    if path.suffix not in (".json", ".jsonl"):
        return False
    return bool(PROMPT_KEY.search(path.read_bytes()[: 4 << 20]))


def hold_reason(rel: str, wt: Path, include_prompts: bool) -> str:
    hit = next((p for p in HOLD if fnmatch.fnmatchcase(rel, p)), "")
    if hit:
        return f"HOLD {hit}"
    if include_prompts:
        return ""
    if rel in PROMPT_FILES:
        return "HOLD prompt text (pass --include-prompts)"
    if (rel in MAYBE_PROMPT or rel.startswith("scripts/v31/")) and has_prompt_text(wt / rel):
        return "HOLD prompt text found (pass --include-prompts)"
    return ""


def line_of(data: bytes, pos: int) -> int:
    return data.count(b"\n", 0, pos) + 1


def snippet(data: bytes, pos: int) -> str:
    return data[pos: pos + 60].split(b"\n")[0].decode(errors="replace")


def audit_file(rel: str, path: Path) -> list[str]:
    data = path.read_bytes()
    why = GP.refuse_reason(rel, rel, path, data)
    out = [f"REFUSE\t{rel}\t{why}"] if why else []
    if path.suffix.lower() in GP.IMAGE_OK:
        return out
    for m in GP.LOCAL_PATH.finditer(data):
        out.append(f"LOCAL_PATH\t{rel}:{line_of(data, m.start())}\t{snippet(data, m.start())}")
    out += [f"SECRET\t{rel}:{line_of(data, m.start())}\tsecret-like pattern (not printed)" for m in GP.SECRET.finditer(data)]
    out += [f"TINKER_URI\t{rel}:{line_of(data, m.start())}\t{snippet(data, m.start())}" for m in TINKER.finditer(data)]
    for m in IP_PORT.finditer(data):
        kind = "INFO_LOOPBACK" if m.group(1) in LOOPBACK else "IP_PORT"
        out.append(f"{kind}\t{rel}:{line_of(data, m.start())}\t{m.group(0).decode()}")
    if has_prompt_text(path):
        out.append(f"PROMPT_TEXT\t{rel}\tJSON prompt/messages keys")
    return out


def build(wt: Path, include_prompts: bool) -> tuple[list[tuple[str, str]], list[str], list[str]]:
    paths, deleted = changed_paths(wt)
    rows, held = [], []
    for rel in paths:
        if not (wt / rel).is_file():
            continue
        why = hold_reason(rel, wt, include_prompts)
        (held.append(f"{why}\t{rel}") if why else rows.append((rel, rel)))
    if (wt / GITHUB_README).is_file():
        rows.append((GITHUB_README, "README.md"))
    else:
        held.append(f"MISSING\t{GITHUB_README} (root README.md not in the manifest until it is rendered)")
    held += [f"DELETED_LOCALLY\t{d} (the publisher never deletes on GitHub)" for d in deleted]
    return rows, held, [f for rel, _ in rows for f in audit_file(rel, wt / rel)]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--worktree", type=Path, default=ROOT)
    ap.add_argument("--out-tsv", type=Path, required=True)
    ap.add_argument("--out-audit", type=Path, required=True)
    ap.add_argument("--include-prompts", action="store_true")
    ap.add_argument("--strict", action="store_true")
    a = ap.parse_args()
    rows, held, findings = build(a.worktree, a.include_prompts)
    a.out_tsv.write_text("".join(f"{l}\t{d}\n" for l, d in rows))
    counted = [f for f in findings if not f.startswith("INFO_")]
    kinds: dict[str, int] = {}
    for f in findings:
        kinds[f.split("\t")[0]] = kinds.get(f.split("\t")[0], 0) + 1
    summary = {"included": len(rows), "held": len(held), "findings": len(counted), "by_kind": kinds}
    a.out_audit.write_text("# summary " + json.dumps(summary) + "\n# held\n" + "".join(h + "\n" for h in held)
                           + "# findings\n" + "".join(f + "\n" for f in findings))
    print(f"MANIFEST {a.out_tsv}: {len(rows)} rows; held {len(held)}; findings {len(counted)} {kinds}")
    print(f"AUDIT {a.out_audit}")
    return 1 if a.strict and counted else 0


if __name__ == "__main__":
    sys.exit(main())
