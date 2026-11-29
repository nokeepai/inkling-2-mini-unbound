#!/usr/bin/env python3
"""Publish the v3.1 release files to GitHub nokeepai/inkling-2-mini-unbound through the API (`gh api`, no local git).

    gh_publish_v31.py commit  --manifest M.tsv --message MSG --expect-head SHA [--dry-run] --yes-owner-approved
    gh_publish_v31.py release --tag v3.1 --expect-head SHA [--notes package_v31/RELEASE_NOTES.md] [--dry-run] --yes-owner-approved
    gh_publish_v31.py --selftest

commit: ONE new ordinary commit on top of the current main. Refuses unless main's head equals --expect-head (so
nothing else landed since the owner looked), builds the tree in slices of 80 (one 533-entry request timed out in
v3), re-checks the head before moving the branch (fast-forward only), then compares every published blob id with
the local git blob id. Adds and replaces only. --replace-onto exists for the owner's explicit request only and is
refused unless --i-really-mean-replace is also given.

release: creates release v3.1 at --expect-head (which must still be main's head) with the notes file as its body.
Refuses if the release or tag already exists.

Manifest: TSV `<local path relative to --root>\t<path in the repo>`. Refused: files over 5 MB, binaries (images
excepted), .DS_Store, secret-looking text, local home-directory or temp paths (LOCAL_PATH; a file whose match is
reviewed and harmless, such as a lint regex, passes with --allow-local-path REL). Same gate as the hub steps:
--yes-owner-approved plus ~/.inkling-abl/v31_golive_approved. --dry-run makes no network call. The gh token is never
read or printed here.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable

REPO = "nokeepai/inkling-2-mini-unbound"
BRANCH = "main"
ROOT = Path(__file__).resolve().parents[2]
APPROVAL = Path.home() / ".inkling-abl" / "v31_golive_approved"
SECRET = re.compile(rb"(hf_[A-Za-z0-9]{30,}|sk-[A-Za-z0-9_-]{30,}|tml-[A-Za-z0-9_-]{20,}|ghp_[A-Za-z0-9]{30,}|"
                    rb"github_pat_[A-Za-z0-9_]{30,}|AKIA[0-9A-Z]{16}|-----BEGIN [A-Z ]*PRIVATE KEY-----)")
LOCAL_PATH = re.compile(rb"(/U[s]ers/|/priv[a]te/tmp)")  # bracketed so this file does not match itself
IMAGE_OK = (".png", ".jpg", ".jpeg", ".gif", ".webp")
MAX_BYTES = 5 << 20
SLICE = 80
NOTE_MARKERS = ("{{", "TBD", "DRAFT RENDER", "[MISSING")

GhFn = Callable[[list[str], "dict | None"], "dict | None"]


def gh_cli(args: list[str], body: dict | None = None, tries: int = 5) -> dict | None:
    """`gh api`; None on HTTP 404 (callers decide whether absence is fine), retries on rate limits and 5xx."""
    for attempt in range(tries):
        proc = subprocess.run(["gh", "api", *args, *(["--input", "-"] if body is not None else [])],
                              input=json.dumps(body) if body is not None else None, capture_output=True, text=True)
        if proc.returncode == 0:
            return json.loads(proc.stdout) if proc.stdout.strip() else {}
        err = proc.stderr.lower()
        if "http 404" in err or "not found" in err:
            return None
        if "rate limit" in err or "secondary" in err or re.search(r"http 5\d\d", err):
            time.sleep(20 * (attempt + 1))
            continue
        raise SystemExit(f"gh api {' '.join(args[:2])} failed: {proc.stderr.strip()[:300]}")
    raise SystemExit(f"gh api {' '.join(args[:2])} failed after {tries} tries")


def must(gh: GhFn, args: list[str], body: dict | None = None) -> dict:
    out = gh(args, body)
    if out is None:
        raise SystemExit(f"STOP: gh api {args[0]} returned 404")
    return out


def blob_sha(data: bytes) -> str:
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


# ================================================================ manifest (local only)
def refuse_reason(local: str, dest: str, src: Path, data: bytes, allow_local: tuple[str, ...] = ()) -> str:
    if len(data) > MAX_BYTES:
        return f"{len(data)} bytes (limit {MAX_BYTES})"
    if src.name == ".DS_Store" or "__pycache__" in src.parts or src.suffix == ".pyc":
        return "junk file"
    if dest.startswith("/") or ".." in dest.split("/") or not dest:
        return f"bad destination {dest!r}"
    if b"\0" in data and src.suffix.lower() not in IMAGE_OK:
        return "binary file"
    if SECRET.search(data):
        return "secret-looking text"
    if src.suffix.lower() not in IMAGE_OK and local not in allow_local and LOCAL_PATH.search(data):
        return "local path (home directory or temp dir) in the text"
    return ""


def load_manifest(path: Path, root: Path, allow_local: tuple[str, ...] = ()) -> list[tuple[Path, str]]:
    rows, bad = [], []
    for line in path.read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        local, dest = line.split("\t")
        src = root / local
        if not src.is_file():
            bad.append(f"{local}: missing")
            continue
        why = refuse_reason(local, dest, src, src.read_bytes(), allow_local)
        bad += [f"{local}: {why}"] if why else []
        rows.append((src, dest))
    dests = [d for _, d in rows]
    bad += [f"duplicate destination {d}" for d in sorted({d for d in dests if dests.count(d) > 1})]
    if bad:
        raise SystemExit("STOP: manifest refused:\n  " + "\n  ".join(bad))
    return rows


def gate(a: argparse.Namespace) -> None:
    if not a.yes_owner_approved:
        raise SystemExit("REFUSED: needs --yes-owner-approved")
    if not Path(a.approval_file).is_file():
        raise SystemExit(f"REFUSED: {a.approval_file} does not exist (the owner creates it)")


# ================================================================ commit
def check_head(gh: GhFn, expect: str) -> str:
    head = must(gh, [f"repos/{REPO}/git/ref/heads/{BRANCH}"])["object"]["sha"]
    if head != expect:
        raise SystemExit(f"STOP: {BRANCH} is at {head[:12]}, not --expect-head {expect[:12]}; something landed, "
                         "nothing was changed")
    return head


def build_tree(gh: GhFn, base_tree: str, rows: list[tuple[Path, str]]) -> str:
    tree = []
    for i, (src, dest) in enumerate(rows, 1):
        blob = must(gh, [f"repos/{REPO}/git/blobs", "-X", "POST"],
                    {"content": base64.b64encode(src.read_bytes()).decode(), "encoding": "base64"})
        if blob["sha"] != blob_sha(src.read_bytes()):
            raise SystemExit(f"STOP: GitHub blob for {dest} has id {blob['sha']}, local {blob_sha(src.read_bytes())}")
        tree.append({"path": dest, "mode": "100755" if src.suffix == ".sh" else "100644", "type": "blob", "sha": blob["sha"]})
        if i % 50 == 0:
            print(f"  blobs {i}/{len(rows)}", flush=True)
    new_tree = base_tree
    for i in range(0, len(tree), SLICE):  # each slice on top of the previous one; nothing visible until the ref moves
        new_tree = must(gh, [f"repos/{REPO}/git/trees", "-X", "POST"], {"base_tree": new_tree, "tree": tree[i:i + SLICE]})["sha"]
    return new_tree


def verify_published(gh: GhFn, commit: str, rows: list[tuple[Path, str]]) -> list[str]:
    listing = must(gh, [f"repos/{REPO}/git/trees/{commit}?recursive=1"])
    have = {e["path"]: e["sha"] for e in listing.get("tree", []) if e.get("type") == "blob"}
    return [f"{d}: published {have.get(d)} local {blob_sha(s.read_bytes())}" for s, d in rows
            if have.get(d) != blob_sha(s.read_bytes())]


def replace_parent(gh: GhFn, a: argparse.Namespace, head: str) -> str:
    """Owner-only path kept from v3: rebuild onto an older commit. Walks back from head; every step must match."""
    if not a.i_really_mean_replace:
        raise SystemExit("REFUSED: --replace-onto rewrites public history; add --i-really-mean-replace only on the "
                         "owner's explicit request")
    expected = [s for s in a.replace_commits.split(",") if s]
    if not expected:
        raise SystemExit("REFUSED: --replace-onto needs --replace-commits")
    cur = head
    for want in reversed(expected):
        c = must(gh, [f"repos/{REPO}/git/commits/{cur}"])
        if cur != want or len(c["parents"]) != 1:
            raise SystemExit(f"STOP: history is not the expected one at {cur[:8]} (wanted {want[:8]})")
        cur = c["parents"][0]["sha"]
    if cur != a.replace_onto:
        raise SystemExit(f"STOP: the replaced commits sit on {cur[:8]}, not on {a.replace_onto[:8]}")
    return a.replace_onto


def do_commit(gh: GhFn, a: argparse.Namespace) -> int:
    rows = load_manifest(Path(a.manifest), Path(a.root), tuple(a.allow_local_path or ()))
    if a.allow_local_path:
        print(f"  local-path check skipped (owner-reviewed) for: {a.allow_local_path}")
    total = sum(src.stat().st_size for src, _ in rows)
    print(f"PLAN {REPO}@{BRANCH}: {len(rows)} files, {total / 1e6:.1f} MB, ONE commit on --expect-head "
          f"{a.expect_head[:12]}, adds/replacements only")
    if a.dry_run:
        tops: dict[str, int] = {}
        for _, dest in rows:
            tops[dest.split("/")[0]] = tops.get(dest.split("/")[0], 0) + 1
        print("  by top-level path:", dict(sorted(tops.items())))
        print("DRY RUN: nothing sent.")
        return 0
    gate(a)
    head = check_head(gh, a.expect_head)
    parent = replace_parent(gh, a, head) if a.replace_onto else head
    base_tree = must(gh, [f"repos/{REPO}/git/commits/{parent}"])["tree"]["sha"]
    new_tree = build_tree(gh, base_tree, rows)
    commit = must(gh, [f"repos/{REPO}/git/commits", "-X", "POST"],
                  {"message": a.message, "tree": new_tree, "parents": [parent]})["sha"]
    check_head(gh, head)  # nothing landed while the tree was built
    must(gh, [f"repos/{REPO}/git/refs/heads/{BRANCH}", "-X", "PATCH"], {"sha": commit, "force": bool(a.replace_onto)})
    fails = verify_published(gh, commit, rows)
    now_head = must(gh, [f"repos/{REPO}/git/ref/heads/{BRANCH}"])["object"]["sha"]
    fails += [] if now_head == commit else [f"{BRANCH} is at {now_head[:12]}, not the new commit"]
    print(f"COMMITTED https://github.com/{REPO}/commit/{commit} (parent {parent[:8]})")
    print(f"PUBLISH {'PASS' if not fails else 'FAIL ' + str(fails[:10])}")
    return 1 if fails else 0


# ================================================================ release
def notes_problems(text: str) -> list[str]:
    out = [f"notes contain {m!r}" for m in NOTE_MARKERS if m in text]
    out += ["notes contain a local path"] if LOCAL_PATH.search(text.encode()) else []
    out += ["notes contain secret-looking text"] if SECRET.search(text.encode()) else []
    out += ["notes mention the retired name 'Honed'"] if re.search(r"\bHoned\b", text, re.IGNORECASE) else []
    return out


def do_release(gh: GhFn, a: argparse.Namespace) -> int:
    text = Path(a.notes).read_text()
    bad = notes_problems(text)
    print(f"PLAN release {a.tag} on {REPO} at {a.expect_head[:12]}, title {a.title or a.tag!r}, notes {a.notes} "
          f"({len(text)} chars); lint: {bad or 'OK'}")
    if bad:
        raise SystemExit(f"STOP: {bad}")
    if a.dry_run:
        print("DRY RUN: nothing sent.")
        return 0
    gate(a)
    check_head(gh, a.expect_head)
    if gh([f"repos/{REPO}/releases/tags/{a.tag}"], None) is not None:
        raise SystemExit(f"REFUSED: release {a.tag} already exists")
    if gh([f"repos/{REPO}/git/ref/tags/{a.tag}"], None) is not None:
        raise SystemExit(f"REFUSED: tag {a.tag} already exists; it is never moved here")
    rel = must(gh, [f"repos/{REPO}/releases", "-X", "POST"],
               {"tag_name": a.tag, "target_commitish": a.expect_head, "name": a.title or a.tag, "body": text,
                "draft": False, "prerelease": False})
    tag = must(gh, [f"repos/{REPO}/git/ref/tags/{a.tag}"])["object"]
    ok = tag.get("sha") == a.expect_head or tag.get("type") == "tag"  # annotated tags point at a tag object
    print(f"RELEASED {rel.get('html_url', a.tag)}; tag {a.tag} -> {tag.get('sha', '')[:12]} {'PASS' if ok else 'CHECK'}")
    return 0 if ok else 1


# ================================================================ cli
def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", nargs="?", choices=("commit", "release"))
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--manifest")
    ap.add_argument("--message")
    ap.add_argument("--expect-head", default="", help="full sha the owner saw as main's head")
    ap.add_argument("--root", default=str(ROOT))
    ap.add_argument("--tag", default="v3.1")
    ap.add_argument("--title", default="")
    ap.add_argument("--notes", default=str(ROOT / "package_v31" / "RELEASE_NOTES.md"))
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--yes-owner-approved", action="store_true")
    ap.add_argument("--approval-file", default=str(APPROVAL))
    ap.add_argument("--replace-onto", default="", help="owner request only; needs --i-really-mean-replace")
    ap.add_argument("--replace-commits", default="")
    ap.add_argument("--i-really-mean-replace", action="store_true")
    ap.add_argument("--allow-local-path", action="append",
                    help="manifest local path whose home/temp-path match was reviewed (e.g. a lint regex)")
    return ap


def run(a: argparse.Namespace, gh: GhFn) -> int:
    if not a.expect_head or len(a.expect_head) != 40:
        raise SystemExit("needs --expect-head <full 40-char sha of main that the owner checked>")
    if a.cmd == "commit":
        if not a.manifest or not a.message:
            raise SystemExit("commit needs --manifest and --message")
        return do_commit(gh, a)
    return do_release(gh, a)


# ================================================================ selftest (fake GitHub, no network)
class FakeGitHub:
    def __init__(self, head: str):
        self.head, self.calls, self.blobs, self.trees = head, [], {}, {"T0": {}}
        self.commits = {head: {"tree": "T0", "parents": []}}
        self.tags: dict[str, str] = {}
        self.releases: set[str] = set()
        self.move_head_after_tree = False

    def __call__(self, args: list[str], body: dict | None = None) -> dict | None:
        self.calls.append((args[0], (args + [""])[2] if len(args) > 2 else "GET"))
        path, method = args[0], (args[2] if len(args) > 2 else "GET")
        if path.endswith(f"git/ref/heads/{BRANCH}"):
            return {"object": {"sha": self.head}}
        if path.endswith("git/blobs"):
            data = base64.b64decode(body["content"])
            self.blobs[blob_sha(data)] = data
            return {"sha": blob_sha(data)}
        if path.endswith("git/trees") and method == "POST":
            name = f"T{len(self.trees)}"
            self.trees[name] = {**self.trees[body["base_tree"]], **{e["path"]: e["sha"] for e in body["tree"]}}
            if self.move_head_after_tree:
                self.head = "f" * 40
            return {"sha": name}
        if "/git/trees/" in path:
            c = path.split("/git/trees/")[1].split("?")[0]
            return {"tree": [{"path": p, "sha": s, "type": "blob"} for p, s in self.trees[self.commits[c]["tree"]].items()]}
        if path.endswith("git/commits") and method == "POST":
            sha = hashlib.sha1(json.dumps(body, sort_keys=True).encode()).hexdigest()
            self.commits[sha] = {"tree": body["tree"], "parents": body["parents"]}
            return {"sha": sha}
        if "/git/commits/" in path:
            c = self.commits[path.rsplit("/", 1)[1]]
            return {"tree": {"sha": c["tree"]}, "parents": [{"sha": p} for p in c["parents"]]}
        if path.endswith(f"git/refs/heads/{BRANCH}"):
            self.head = body["sha"]
            return {}
        if "/releases/tags/" in path:
            return {} if path.rsplit("/", 1)[1] in self.releases else None
        if "/git/ref/tags/" in path:
            t = path.rsplit("/", 1)[1]
            return {"object": {"sha": self.tags[t], "type": "commit"}} if t in self.tags else None
        if path.endswith("/releases"):
            self.releases.add(body["tag_name"])
            self.tags[body["tag_name"]] = body["target_commitish"]
            return {"html_url": f"fake://{body['tag_name']}"}
        raise AssertionError(f"unexpected call {args}")


def selftest() -> int:
    import contextlib
    import io
    ok = True
    tmp = Path(tempfile.mkdtemp(prefix="gh_v31_selftest_"))

    def expect(cond: bool, msg: str) -> None:
        nonlocal ok
        print(("ok   " if cond else "FAIL ") + msg)
        ok &= bool(cond)

    def put(name: str, data: bytes) -> str:
        (tmp / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp / name).write_bytes(data)
        return name

    names = [put(f"src/f{i:03d}.py", f"print({i})\n".encode()) for i in range(170)] + [put("img/c.png", b"\x89PNG\0\0x")]
    manifest = tmp / "m.tsv"
    manifest.write_text("".join(f"{n}\t{n}\n" for n in names))
    notes = tmp / "notes.md"
    notes.write_text("# v3.1\nUnbound v3.1 and Prime v1.1.\n")
    head = "a" * 40
    ap = parser()

    def go(argv: list[str], fake: FakeGitHub) -> tuple[int, str]:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            try:
                rc = run(ap.parse_args(argv + ["--root", str(tmp), "--approval-file", str(tmp / "approved")]), fake)
            except SystemExit as e:
                print("EXIT", e)
                rc = 2
        return rc, buf.getvalue()

    commit = ["commit", "--manifest", str(manifest), "--message", "feat(v31): release", "--expect-head", head]
    fake = FakeGitHub(head)
    rc, o = go(commit + ["--dry-run"], fake)
    expect(rc == 0 and not fake.calls, "dry-run made zero GitHub calls")
    rc, o = go(commit, fake)
    expect(rc == 2 and "--yes-owner-approved" in o and not fake.calls, "refused without --yes-owner-approved")
    rc, o = go(commit + ["--yes-owner-approved"], fake)
    expect(rc == 2 and "does not exist" in o and not fake.calls, "refused without the approval file")
    (tmp / "approved").write_text("selftest")
    rc, o = go(commit[:-1] + ["b" * 40, "--yes-owner-approved"], fake)
    expect(rc == 2 and "not --expect-head" in o and fake.head == head, "refused when main is not at --expect-head")
    rc, o = go(commit + ["--yes-owner-approved", "--replace-onto", "c" * 40, "--replace-commits", head], fake)
    expect(rc == 2 and "i-really-mean-replace" in o and fake.head == head, "--replace-onto refused without the extra flag")
    moving = FakeGitHub(head)
    moving.move_head_after_tree = True
    rc, o = go(commit + ["--yes-owner-approved"], moving)
    expect(rc == 2 and "something landed" in o and moving.head == "f" * 40, "refused when main moved during the build")
    rc, o = go(commit + ["--yes-owner-approved"], fake)
    tree_posts = sum(1 for c in fake.calls if c[0].endswith("git/trees") and c[1] == "POST")
    expect(rc == 0 and "PUBLISH PASS" in o and fake.head != head and tree_posts == 3, "one commit, tree in slices of 80 (171 -> 3)")
    for name, data, why in (("big.txt", b"x" * (MAX_BYTES + 1), "limit"), ("bin.dat", b"\0\1\2", "binary"),
                            ("p.md", b"see /Use" b"rs/someone/x", "local path"), ("t.md", b"/priv" b"ate/tmp/x", "local path"),
                            ("k.txt", b"hf_" + b"A" * 34, "secret"), (".DS_Store", b"x", "junk")):
        m = tmp / "bad.tsv"
        m.write_text(f"{put(name, data)}\t{name}\n")
        rc, o = go(["commit", "--manifest", str(m), "--message", "x", "--expect-head", head, "--dry-run"], FakeGitHub(head))
        expect(rc == 2 and why in o, f"manifest refuses {why} ({name})")
    m = tmp / "bad.tsv"
    m.write_text(f"{put('lint.py', b'PAT = r\"/Use' + b'rs/\"')}\tlint.py\n")
    rc, o = go(["commit", "--manifest", str(m), "--message", "x", "--expect-head", head, "--dry-run",
                "--allow-local-path", "lint.py"], FakeGitHub(head))
    expect(rc == 0, "--allow-local-path lets one reviewed file through the local-path check only")
    rel = ["release", "--tag", "v3.1", "--notes", str(notes), "--expect-head", fake.head]
    f2 = FakeGitHub(fake.head)
    rc, o = go(rel + ["--dry-run"], f2)
    expect(rc == 0 and not f2.calls, "release dry-run made zero GitHub calls")
    rc, o = go(rel, f2)
    expect(rc == 2 and not f2.calls, "release refused without the gate")
    rc, o = go(rel + ["--yes-owner-approved"], f2)
    expect(rc == 0 and "v3.1" in f2.releases and f2.tags["v3.1"] == fake.head, "release v3.1 created at --expect-head")
    rc, o = go(rel + ["--yes-owner-approved"], f2)
    expect(rc == 2 and "already exists" in o, "release refused when it exists")
    notes.write_text("Prime (was Honed) TBD\n")
    rc, o = go(rel + ["--dry-run"], FakeGitHub(fake.head))
    expect(rc == 2 and "TBD" in o and "Honed" in o, "release notes lint")
    print("SELFTEST_OK" if ok else "SELFTEST_FAIL")
    return 0 if ok else 1


def main() -> int:
    ap = parser()
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    if not a.cmd:
        ap.print_help()
        return 2
    return run(a, gh_cli)


if __name__ == "__main__":
    sys.exit(main())
