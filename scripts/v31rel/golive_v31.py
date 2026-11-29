#!/usr/bin/env python3
"""v3.1 GO-LIVE: Inkling-2-Mini-Unbound v3.1 and Inkling-2-Mini-Prime v1.1, straight to the existing PUBLIC repos.

  golive_v31.py check  [inputs...]                     read-only; prints the plan, merges it into the plan file
  golive_v31.py freeze        --yes-owner-approved     v3.0 must exist on Unbound x3; creates v1.0 on Prime x3
  golive_v31.py upload-main   --which unbound|prime --unbound-ckpt D | --prime-ckpt D   --yes-owner-approved
  golive_v31.py lora-folder   --adapter D [--lora-folder lora-v3.1]                     --yes-owner-approved
  golive_v31.py prime-lora    --adapter D                                               --yes-owner-approved
  golive_v31.py gguf-upload   --which unbound|prime --unbound-gguf-dir D | --prime-gguf-dir D   --yes-owner-approved
  golive_v31.py basalt-upload --basalt-pack F --verify-log F                            --yes-owner-approved
  golive_v31.py card-refresh  [--repo R ...]                                            --yes-owner-approved
  golive_v31.py verify                                 read-only; records PASS and the heads it checked
  golive_v31.py tag           --yes-owner-approved     v3.1 / v1.1 at the heads `verify` passed on
  golive_v31.py audit-images  [--online]               offline by default: card image URLs vs local charts
  golive_v31.py rollback      --step S                 --yes-owner-approved
  golive_v31.py --selftest                             offline, in-memory fake hub

Inputs (same names for `check` and the steps): --unbound-ckpt, --prime-ckpt, --adapter [--merge-script]
[--lora-folder], --unbound-gguf-dir, --prime-gguf-dir, --basalt-pack --verify-log, --cards, --package DIR.

Every mutating step needs --yes-owner-approved AND ~/.inkling-abl/v31_golive_approved, recomputes its plan section
and refuses unless it equals what `check` saved in ~/.inkling-abl/v31_golive_plan.json, pins parent_commit to the
head `check` saw, writes a local sha256 receipt to ~/.inkling-abl/v31rel_receipts/ before the first byte, and
re-reads the hub afterwards. --dry-run makes no network call at all and prints files, sizes and sha256.
"""
from __future__ import annotations

import argparse
import re
import sys
import urllib.request
from pathlib import Path
from typing import Any, Callable

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v31_plan as P  # noqa: E402
import v31_steps as S  # noqa: E402
import v31rel_common as C  # noqa: E402

MUTATING = ("freeze", "upload-main", "lora-folder", "prime-lora", "gguf-upload", "basalt-upload", "card-refresh",
            "tag", "rollback")
ROLLBACK_STEPS = ("freeze", "main-unbound", "lora-folder", "main-prime", "prime-lora", "gguf-unbound", "gguf-prime",
                  "basalt", "card-refresh", "tag")
MESSAGES = {"main_unbound": "Release Unbound v3.1: v2.1 + the updated Prime add-on",
            "main_prime": "Release Prime v1.1: Original + the updated Prime add-on",
            "lora_folder": "v3.1: the updated add-on as {folder}/ (apply to v2.1 to get v3.1)",
            "prime_lora": "Prime v1.1: the updated add-on"}


# ================================================================ inputs -> local files -> plan sections
def pkg(a: argparse.Namespace) -> tuple[Path, Path, tuple[str, ...]]:
    root = Path(a.package)
    return root / "dist", root / "charts", tuple(a.prime_chart or C.PRIME_CHARTS)


def need(value: Any, flag: str) -> Any:
    if not value:
        raise SystemExit(f"this step needs {flag}")
    return value


def local_files(key: str, a: argparse.Namespace) -> dict[str, Path]:
    dist, charts, pc = pkg(a)
    if key in ("main_unbound", "main_prime"):
        which = key.split("_")[1]
        ckpt = Path(need(getattr(a, f"{which}_ckpt"), f"--{which}-ckpt"))
        repo = C.R.unbound if which == "unbound" else C.R.prime
        return P.local_main(which, ckpt, C.dist_card(repo, dist), charts, pc)
    if key == "lora_folder":
        readme = C.dist_card(C.R.unbound, dist).parent / a.lora_folder / "README.md"
        return P.local_lora_folder(a.lora_folder, Path(need(a.adapter, "--adapter")), Path(a.merge_script), readme)
    if key == "prime_lora":
        return P.local_prime_lora(Path(need(a.adapter, "--adapter")), Path(a.merge_script), C.dist_card(C.R.prime_lora, dist))
    if key in ("gguf_unbound", "gguf_prime"):
        which = key.split("_")[1]
        repo = C.R.unbound_gguf if which == "unbound" else C.R.prime_gguf
        return P.local_gguf(which, Path(need(getattr(a, f"{which}_gguf_dir"), f"--{which}-gguf-dir")), C.dist_card(repo, dist))
    if key == "basalt":
        return P.local_basalt(Path(need(a.basalt_pack, "--basalt-pack")), C.dist_card(C.R.unbound_basalt, dist))
    raise KeyError(key)


def build_section(key: str, api: Any, a: argparse.Namespace) -> dict:
    dist, charts, pc = pkg(a)
    if key == "freeze":
        return P.plan_freeze(api)
    if key == "card_refresh":
        return P.plan_cards(api, P.local_cards(dist, charts, pc, a.lora_folder))
    if key in ("gguf_unbound", "gguf_prime"):
        which = key.split("_")[1]
        repo = C.R.unbound_gguf if which == "unbound" else C.R.prime_gguf
        return P.plan_gguf(api, which, Path(getattr(a, f"{which}_gguf_dir")), C.dist_card(repo, dist))
    if key == "basalt":
        return P.plan_basalt(api, Path(a.basalt_pack), C.dist_card(C.R.unbound_basalt, dist),
                             Path(a.verify_log) if a.verify_log else None)
    repo = {"main_unbound": C.R.unbound, "main_prime": C.R.prime, "lora_folder": C.R.unbound,
            "prime_lora": C.R.prime_lora}[key]
    return P.upload_plan(api, repo, local_files(key, a), None)


def check_keys(a: argparse.Namespace) -> list[str]:
    """`check` computes the sections whose inputs were given on this machine (Mac: cards, LoRA; pod: weights)."""
    keys = ["freeze"]
    keys += ["main_unbound"] if a.unbound_ckpt else []
    keys += ["main_prime"] if a.prime_ckpt else []
    keys += ["lora_folder", "prime_lora"] if a.adapter else []
    keys += ["gguf_unbound"] if a.unbound_gguf_dir else []
    keys += ["gguf_prime"] if a.prime_gguf_dir else []
    keys += ["basalt"] if a.basalt_pack else []
    keys += ["card_refresh"] if a.cards else []
    return keys


def step_key(a: argparse.Namespace) -> str:
    if a.cmd in ("upload-main", "gguf-upload"):
        which = need(a.which, "--which unbound|prime")
        return ("main_" if a.cmd == "upload-main" else "gguf_") + which
    return {"freeze": "freeze", "lora-folder": "lora_folder", "prime-lora": "prime_lora", "basalt-upload": "basalt",
            "card-refresh": "card_refresh"}[a.cmd]


# ================================================================ printing
def print_upload(key: str, st: dict) -> None:
    print(f"[{key}] {st['repo']} main @ {st['parent'][:12]}  frozen {st['frozen_tag'][0]}="
          f"{(st['frozen_tag'][1] or 'MISSING')[:12]}")
    for p in st["adds"] + st["replaces"]:
        m = st["files"][p]
        print(f"    {'REPLACE' if p in st['replaces'] else 'ADD    '} {p:58s} {m['size']:>14,d}  {m['sha256']}")
    print(f"    identical (skipped): {len(st['identical'])}; deletions: none")
    for w in P.upload_refusals(st):
        print(f"    REFUSE: {w}")


def print_gguf(key: str, st: dict) -> None:
    print_upload(key, st)
    for w in st["sum_problems"] + ([f"mmproj missing {st['mmproj_missing']}"] if st["mmproj_missing"] else []):
        print(f"    REFUSE: {w}")
    if st["rename"]:
        r = st["rename"]
        print(f"    v1 rename: {r['action']} {r['src']} -> {r['dst']} sha256 {r['sha256']} {r['why']}")
    if st["cleanup"]:
        cl = st["cleanup"]
        print(f"    cleanup at tag {C.PRIME_TAG_OLD}={str(cl['tag_commit'])[:12]}: delete {[d['path'] for d in cl['delete']]}"
              f"; kept {[k['path'] for k in cl['keep']]} {cl['refuse']}")
    pr = st["predicted"]
    print(f"    SHA256SUMS/MANIFEST.tsv regenerated from hub metadata for {len(pr['entries'])} .gguf files "
          f"(predicted sha {pr['sums_sha'][:12]}/{pr['manifest_sha'][:12]})")


def print_section(key: str, sec: dict) -> None:
    st = sec["stable"]
    if key == "freeze":
        for e in st:
            print(f"[freeze] {e['repo']}: {e['tag']} {e['action'].upper()} head {e['head'][:12]} "
                  f"{('tag at ' + e['tag_commit'][:12]) if e['tag_commit'] else ''} {e['reason']}")
    elif key.startswith("gguf_"):
        print_gguf(key, st)
    elif key == "card_refresh":
        for repo, s in st.items():
            print_upload(f"card_refresh {repo}", s)
    else:
        print_upload(key, st)
        if key == "basalt":
            print(f"    basalt verify log: {st['verify_log']}")


# ================================================================ image-URL audit
HF_URL = re.compile(r"https://huggingface\.co/[^\s)\"'<>\]}]+")
HF_PARTS = re.compile(r"https://huggingface\.co/(?:datasets/|spaces/)?([^/]+/[^/#?]+)(?:/(resolve|blob|tree|raw)/([^/]+)(?:/(.*))?)?")
IMG_EXT = (".png", ".svg", ".jpg", ".jpeg", ".gif", ".webp")


def image_problems(repo: str, kind: str | None, rev: str | None, path: str, charts: Path, pc: tuple[str, ...]) -> tuple[str, str]:
    if repo not in C.ALLOWED:
        return "FAIL", "image on a repo outside the allow-list"
    if kind != "resolve":
        return "FAIL", "image URL must use /resolve/ (blob/tree serve HTML)"
    if not path.startswith("charts/") or repo not in (C.R.unbound, C.R.prime):
        return "FAIL", "charts are only uploaded to Unbound and Prime under charts/"
    name = path.split("/", 1)[1]
    stem = name.rsplit(".", 1)[0]
    if repo == C.R.prime and stem not in pc:
        return "FAIL", f"{name} is not in the Prime chart list {pc}"
    if not (charts / name).is_file():
        return ("WARN", "older chart, not in package charts (must already be on main)") if not stem.endswith("_v31") \
            else ("FAIL", f"{name} not in {charts}")
    return ("OK" if rev == "main" else "WARN"), ("" if rev == "main" else f"pinned to revision {rev}")


def classify_url(url: str, charts: Path, pc: tuple[str, ...]) -> tuple[str, str, str]:
    m = HF_PARTS.match(url)
    if not m:
        return "link", "WARN", "not a recognised huggingface.co URL"
    repo, kind, rev, path = m.group(1), m.group(2), m.group(3), m.group(4) or ""
    if path.lower().endswith(IMG_EXT):
        return ("image",) + image_problems(repo, kind, rev, path, charts, pc)
    if repo in C.ALLOWED:
        return "link", "OK", (f"{kind} {rev} (exists only if that ref exists)" if kind else "")
    return "link", "INFO", "external repo"


def audit_rows(dist: Path, charts: Path, pc: tuple[str, ...]) -> list[tuple[str, str, str, str, str]]:
    rows = []
    for card in sorted(dist.rglob("*.md")):
        for url in sorted(set(HF_URL.findall(card.read_text(errors="replace")))):
            url = url.rstrip(".,;:")
            kind, status, note = classify_url(url, charts, pc)
            rows.append((str(card.relative_to(dist)), kind, status, url, note))
    return rows


def head_status(url: str, opener: Callable[[urllib.request.Request], Any]) -> str:
    try:
        with opener(urllib.request.Request(url, method="HEAD")) as r:
            return str(r.status)
    except Exception as e:  # noqa: BLE001 - report every failure as a row, never abort the audit
        return f"ERR {getattr(e, 'code', '')} {type(e).__name__}"


def do_audit(a: argparse.Namespace, opener: Callable | None = None) -> int:
    dist, charts, pc = pkg(a)
    rows = audit_rows(dist, charts, pc)
    if a.online:  # the owner runs this after upload; it is never run by the build agents
        opener = opener or (lambda req: urllib.request.urlopen(req, timeout=30))  # noqa: S310 - fixed https host
        live = {u: head_status(u, opener) for u in sorted({r[3] for r in rows})}
        rows = [(c, k, s if live[u] == "200" else "FAIL", u, f"{n} HEAD {live[u]}".strip()) for c, k, s, u, n in rows]
    for c, k, s, u, n in rows:
        print(f"{s:4s} {k:5s} {c}: {u} {n}")
    fails = sum(r[2] == "FAIL" for r in rows)
    print(f"AUDIT {'PASS' if not fails else 'FAIL'}: {len(rows)} URLs, {sum(r[1] == 'image' for r in rows)} images, "
          f"{fails} FAIL, {sum(r[2] == 'WARN' for r in rows)} WARN ({'online' if a.online else 'offline'})")
    return 1 if fails else 0


# ================================================================ dry runs (no network, no api object)
def dry_run(a: argparse.Namespace) -> int:
    if a.cmd == "rollback":
        S.describe_rollback(need(a.step, "--step"), Path(a.plan))
    elif a.cmd in ("freeze", "tag", "verify"):
        for repo in C.ALLOWED:
            t = C.old_tag(repo) if a.cmd == "freeze" else C.new_tag(repo)
            print(f"[{a.cmd}] {repo}: {'tag ' + t if a.cmd != 'verify' else 'receipts vs main, tags, sums'}")
    elif a.cmd == "card-refresh":
        dist, charts, pc = pkg(a)
        for repo, files in P.local_cards(dist, charts, pc, a.lora_folder).items():
            if not a.repo or repo in a.repo:
                P.describe_local(f"card_refresh {repo}", files, P.metas_of(files))
                print("    lint:", C.lint_files(files) or "OK")
    else:
        key = step_key(a) if a.cmd != "check" else None
        for k in [key] if key else [k for k in check_keys(a) if k not in ("freeze", "card_refresh")]:
            files = local_files(k, a)
            metas = P.metas_of(files)
            P.describe_local(k, files, metas)
            print("    lint:", C.lint_files(files) or "OK")
            if k.startswith("gguf_"):
                gdir = Path(getattr(a, f"{k.split('_')[1]}_gguf_dir"))
                print("    build SHA256SUMS/MANIFEST:", P.build_sums_problems(files, metas, gdir) or "OK")
            if k == "basalt":
                print("    verify log:", P.verify_log_ok(Path(a.verify_log) if a.verify_log else None,
                                                         metas[C.BASALT_FILE]["sha256"]))
    print("DRY RUN: no network calls made.")
    return 0


# ================================================================ dispatch
def run(a: argparse.Namespace, api: Any | None, opener: Callable | None = None) -> int:
    print(f"huggingface_hub {C.hub_version()} on {C.host()}", flush=True)
    if a.cmd == "audit-images":
        return do_audit(a, opener)
    if a.dry_run:
        return dry_run(a)
    if a.cmd in MUTATING:
        C.approval_gate(a.yes_owner_approved, Path(a.approval_file))
    if api is None:
        C.require_token()
        api = C.real_api()
    plan, receipts = Path(a.plan), Path(a.receipts)
    if a.cmd == "check":
        secs = {k: build_section(k, api, a) for k in check_keys(a)}
        for k, s in secs.items():
            print_section(k, s)
        C.merge_plan(plan, secs)
        return 0
    if a.cmd == "verify":
        return S.do_verify(api, plan, receipts)
    if a.cmd == "tag":
        return S.do_tag(api, plan)
    if a.cmd == "rollback":
        return S.do_rollback(api, need(a.step, "--step"), plan)
    key = step_key(a)
    fresh = build_section(key, api, a)
    C.require_same(key, fresh, plan)
    if key == "freeze":
        return S.do_freeze(api, fresh, plan)
    if key.startswith("gguf_"):
        return S.do_gguf(api, key, fresh, plan, receipts)
    if key == "basalt":
        return S.do_basalt(api, fresh, plan, receipts)
    if key == "card_refresh":
        return S.do_cards(api, fresh, plan, receipts, a.repo or [])
    return S.do_simple_upload(api, key, fresh, plan, receipts, MESSAGES[key].format(folder=a.lora_folder))


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", nargs="?", choices=("check", "verify", "audit-images") + MUTATING)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--yes-owner-approved", action="store_true")
    ap.add_argument("--approval-file", default=str(C.APPROVAL_FILE))
    ap.add_argument("--plan", default=str(C.PLAN_FILE))
    ap.add_argument("--receipts", default=str(C.RECEIPTS_DIR))
    ap.add_argument("--package", default=str(C.PKG), help="package_v31 (dist/<repo>/README.md, charts/)")
    ap.add_argument("--prime-chart", action="append", help=f"chart stem for Prime (default {C.PRIME_CHARTS})")
    ap.add_argument("--which", choices=("unbound", "prime"))
    ap.add_argument("--unbound-ckpt", help="merged Unbound v3.1 checkpoint (pod: /srv/stack_w/...)")
    ap.add_argument("--prime-ckpt", help="merged Prime v1.1 checkpoint (pod: /srv/stack_w/...)")
    ap.add_argument("--adapter", help="dir with adapter_model.safetensors + adapter_config.json")
    ap.add_argument("--merge-script", default=str(C.MERGE_SCRIPT))
    ap.add_argument("--lora-folder", default=C.DEFAULT_LORA_FOLDER)
    ap.add_argument("--unbound-gguf-dir", help="e.g. /srv/gguf_v31/unbound (with SHA256SUMS, MANIFEST.tsv)")
    ap.add_argument("--prime-gguf-dir", help="e.g. /srv/gguf_v31/prime")
    ap.add_argument("--basalt-pack", help=f"/srv/basalt_v31/{C.BASALT_FILE}")
    ap.add_argument("--verify-log", help="verify_basalt_v3.py output for this pack")
    ap.add_argument("--cards", action="store_true", help="check: also plan the card refresh of all six repos")
    ap.add_argument("--repo", action="append", choices=C.ALLOWED, help="card-refresh: only these repos")
    ap.add_argument("--step", choices=ROLLBACK_STEPS)
    ap.add_argument("--online", action="store_true", help="audit-images: HEAD every URL (owner, after upload)")
    return ap


def main() -> int:
    ap = parser()
    a = ap.parse_args()
    if a.selftest:
        import selftest_v31
        return selftest_v31.main()
    if not a.cmd:
        ap.print_help()
        return 2
    return run(a, None)


if __name__ == "__main__":
    sys.exit(main())
