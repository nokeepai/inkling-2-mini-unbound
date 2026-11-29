"""Shared pieces for the v3.1 go-live (Unbound v3.1 + Prime v1.1), straight to the existing PUBLIC repos.

v3 staged privately first; v3.1 does not (owner decision 2026-11-29: "nothing needs to be private"). The safety net
is instead: tags frozen before anything is overwritten (v3.0 on Unbound, v1.0 on Prime), local sha256 receipts
written before upload, parent_commit pinned on every commit, the hub re-read after every commit and compared file by
file, and a plan file that every mutating step must match.

Hashing, the remote listing and the base fake hub are imported from scripts/v3rel/v3rel_common.py (read-only
reference); every name, path and gate that is v3.1-specific lives here.

Token: never read, passed, printed or stored. HfApi() finds it itself; get_token() is only asked whether one exists.
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
import re
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts" / "v3rel"))
import v3rel_common as C3  # noqa: E402  (hashing, remote_files, FakeApi; read-only reference)

# ---------------------------------------------------------------- names and paths (v3.1-specific)
ORG = "nokeepai"
STATE = Path.home() / ".inkling-abl"
RECEIPTS_DIR = STATE / "v31rel_receipts"
APPROVAL_FILE = STATE / "v31_golive_approved"
PLAN_FILE = STATE / "v31_golive_plan.json"
PKG = REPO_ROOT / "package_v31"
DIST = PKG / "dist"
CHARTS = PKG / "charts"
MERGE_SCRIPT = REPO_ROOT / "scripts" / "v3stack" / "merge_adapter.py"
GITHUB_REPO = f"{ORG}/inkling-2-mini-unbound"

UNBOUND_TAG_OLD, UNBOUND_TAG_NEW = "v3.0", "v3.1"
PRIME_TAG_OLD, PRIME_TAG_NEW = "v1.0", "v1.1"
V3_SHARD_SHA_PREFIX = "88e78b01"                      # published v3.0 Unbound shard (checklist section 2)
V3_GGUF_PREFIX = "Inkling-2-Mini-Unbound-v3-"           # note: "...-v3.1-" does NOT start with this
V3_BASALT = "Inkling-2-Mini-Unbound-v3-NVFP4-q8.basalt"
UNBOUND_GGUF_STEM = "Inkling-2-Mini-Unbound-v3.1"
PRIME_GGUF_STEM = "Inkling-2-Mini-Prime-v1.1"
BASALT_FILE = "Inkling-2-Mini-Unbound-v3.1-NVFP4-q8.basalt"
MMPROJ = ("mmproj-Inkling-2-Mini-BF16.gguf", "mmproj-Inkling-2-Mini-Q8_0.gguf")
V1_GGUF_OLD, V1_GGUF_NEW = "Inkling-2-Mini-Unbound-Q8_0.gguf", "Inkling-2-Mini-Unbound-v1-Q8_0.gguf"
DEFAULT_LORA_FOLDER = "lora-v3.1"
PRIME_CHARTS = ("banner_prime_v31", "hero_v31", "speed_v31", "nothing_lost_prime_v31", "indep_prime_v31", "xver_v31",
                "loops_prime_v31")  # every chart the Prime-family cards link (templates/prime*.md)
STOCK_LAYOUT = C3.STOCK_LAYOUT
SHARD = "model-00001-of-00001.safetensors"
GGUF_TYPES_UNBOUND = ("BF16",) + C3.GGUF_TYPES_UNBOUND  # v3.1 ships a BF16 (v3 did not); the card lists it
GGUF_TYPES_PRIME = C3.GGUF_TYPES_PRIME
# the v1.0 Prime GGUF names, unversioned; anything else (mmproj, -v1.1-) can never match
PRIME_UNVERSIONED = re.compile(r"Inkling-2-Mini-Prime-(" + "|".join(re.escape(t) for t in GGUF_TYPES_PRIME) + r")\.gguf")


@dataclass(frozen=True)
class Repos:
    unbound: str = f"{ORG}/Inkling-2-Mini-Unbound"
    unbound_gguf: str = f"{ORG}/Inkling-2-Mini-Unbound-GGUF"
    unbound_basalt: str = f"{ORG}/Inkling-2-Mini-Unbound-Basalt"
    prime: str = f"{ORG}/Inkling-2-Mini-Prime"
    prime_lora: str = f"{ORG}/Inkling-2-Mini-Prime-LoRA"
    prime_gguf: str = f"{ORG}/Inkling-2-Mini-Prime-GGUF"

    @property
    def unbound_family(self) -> tuple[str, str, str]:
        return (self.unbound, self.unbound_gguf, self.unbound_basalt)

    @property
    def prime_family(self) -> tuple[str, str, str]:
        return (self.prime, self.prime_lora, self.prime_gguf)

    @property
    def all(self) -> tuple[str, ...]:
        return self.unbound_family + self.prime_family


R = Repos()
ALLOWED = R.all


def old_tag(repo: str) -> str:
    return UNBOUND_TAG_OLD if repo in R.unbound_family else PRIME_TAG_OLD


def new_tag(repo: str) -> str:
    return UNBOUND_TAG_NEW if repo in R.unbound_family else PRIME_TAG_NEW


def dist_card(repo: str, dist: Path = DIST) -> Path:
    return dist / repo.split("/", 1)[1] / "README.md"


# ---------------------------------------------------------------- re-exports from v3rel (one implementation)
hub_version = C3.hub_version
real_api = C3.real_api
require_token = C3.require_token
remote_files = C3.remote_files
local_meta = C3.local_meta
same_content = C3.same_content
verify_against = C3.verify_against
git_blob_sha1 = C3.git_blob_sha1
host = C3.host
die_on_token_leak = C3.die_on_token_leak


def now() -> str:
    """Microseconds, so receipts written within one second still order correctly."""
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def gb(n: int | float | None) -> str:
    return f"{(n or 0) / 1e9:.3f} GB"


# ---------------------------------------------------------------- card lint
CARD_MARKERS = ("{{", "TBD", "DRAFT RENDER", "[MISSING", "/" + "Users/", "/private" + "/tmp")  # split: no self-match
HONED = re.compile(r"\bHoned\b", re.IGNORECASE)


def card_lint(text: str) -> list[str]:
    bad = [f"contains {m!r}" for m in CARD_MARKERS if m in text]
    if HONED.search(text):
        bad.append("contains the retired name 'Honed'")
    return bad


def lint_files(files: dict[str, Path]) -> list[str]:
    """Every README.md about to go up must pass the lint."""
    out = []
    for name, path in files.items():
        if name.endswith("README.md"):
            out += [f"{name} ({path}): {b}" for b in card_lint(path.read_text(errors="replace"))]
    return out


# ---------------------------------------------------------------- approval gate
def approval_gate(flag: bool, approval_file: Path = APPROVAL_FILE) -> None:
    if not flag:
        raise SystemExit("REFUSED: a mutating go-live step needs --yes-owner-approved")
    if not approval_file.is_file():
        raise SystemExit(f"REFUSED: {approval_file} does not exist (the owner creates it, on this machine)")
    print(f"APPROVAL OK ({approval_file})", flush=True)


# ---------------------------------------------------------------- receipts
def _no_token(text: str) -> None:
    tok = os.environ.get("HF_TOKEN")
    if tok and tok in text:  # cannot happen (the token is never read); belt and braces
        raise SystemExit("ABORT: text would contain the token")


def receipt_path(repo: str, part: str, root: Path) -> Path:
    return root / f"{repo.replace('/', '__')}__{part}.json"


def write_receipt(root: Path, repo: str, part: str, files: dict[str, dict], absent: list[str] | None = None,
                  extra: dict | None = None) -> Path:
    """Expected state of `repo` main after this part: files with sha256/blob id, and paths that must be gone."""
    clean = {p: {k: v for k, v in m.items() if not k.startswith("_")} for p, m in files.items()}
    data = {"repo": repo, "part": part, "timestamp": now(), "host": host(), "files": clean,
            "absent": sorted(absent or []), **(extra or {})}
    text = json.dumps(data, indent=1, sort_keys=True)
    _no_token(text)
    path = receipt_path(repo, part, root)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text + "\n")
    print(f"RECEIPT {path}", flush=True)
    return path


def load_receipts(repo: str, root: Path) -> tuple[dict[str, dict], set[str]]:
    """All parts for one repo, oldest first: a later part's file or absence wins."""
    rows = [json.loads(p.read_text()) for p in root.glob(f"{repo.replace('/', '__')}__*.json")]
    files: dict[str, dict] = {}
    absent: set[str] = set()
    for r in sorted(rows, key=lambda r: r["timestamp"]):
        for p, m in r["files"].items():
            files[p] = m
            absent.discard(p)
        for p in r.get("absent", []):
            files.pop(p, None)
            absent.add(p)
    return files, absent


# ---------------------------------------------------------------- plan file and applied log
def load_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return {}


def save_json(path: Path, data: dict) -> None:
    text = json.dumps(data, indent=1, sort_keys=True) + "\n"
    _no_token(text)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(text)
    tmp.replace(path)


def merge_plan(path: Path, sections: dict) -> None:
    """check on the Mac and check on the pod each refresh only the sections they computed."""
    plan = load_json(path)
    plan.update(sections)
    save_json(path, plan)
    print(f"PLAN SAVED {path} ({', '.join(sorted(sections))})", flush=True)


def require_same(key: str, fresh: dict, plan_path: Path) -> None:
    """Sections are {"stable": ..., "info": ...}; only "stable" must equal what `check` saved."""
    saved = load_json(plan_path).get(key)
    if not saved:
        raise SystemExit(f"REFUSED: no '{key}' section in {plan_path}; run `check` with the same inputs first")
    if json.dumps(saved["stable"], sort_keys=True) != json.dumps(fresh["stable"], sort_keys=True):
        raise SystemExit(f"REFUSED: the hub or the local files changed since `check` for '{key}'; run `check` "
                         "again and read what it prints")
    print(f"PLAN MATCH {key}", flush=True)


def applied_path(plan_path: Path) -> Path:
    return plan_path.with_name(plan_path.stem + ".applied.json")


def record_applied(plan_path: Path, key: str, entry: dict) -> None:
    """Append-only per step: a resumed step adds an entry, so rollback still sees the first pre-step parent."""
    p = applied_path(plan_path)
    log = load_json(p)
    log.setdefault(key, []).append({"at": now(), **entry})
    save_json(p, log)
    print(f"APPLIED LOG {p} [{key}]", flush=True)


# ---------------------------------------------------------------- SHA256SUMS / MANIFEST.tsv
def parse_sums(text: str) -> dict[str, str]:
    """`<sha256>  <file>` (sha256sum format, optional '*' binary marker) -> {file: sha256}."""
    out = {}
    for line in text.splitlines():
        parts = line.split()
        if len(parts) >= 2:
            out[parts[-1].lstrip("*")] = parts[0].lower()
    return out


def parse_manifest(text: str) -> dict[str, tuple[int, str]]:
    """`file<TAB>bytes<TAB>sha256` rows; a header row or malformed row is skipped."""
    out = {}
    for line in text.splitlines():
        cols = line.split("\t")
        if len(cols) >= 3 and cols[1].isdigit():
            out[cols[0]] = (int(cols[1]), cols[2].strip().lower())
    return out


def sums_texts(entries: dict[str, dict]) -> tuple[str, str]:
    """{file: {size, sha256}} -> (SHA256SUMS, MANIFEST.tsv) text, sorted by name, same formats as v3."""
    names = sorted(entries)
    sums = "".join(f"{entries[n]['sha256']}  {n}\n" for n in names)
    manifest = "".join(f"{n}\t{entries[n]['size']}\t{entries[n]['sha256']}\n" for n in names)
    return sums, manifest


def text_sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


# ---------------------------------------------------------------- tags
def tag_names(api: Any, repo: str) -> list[str]:
    return [t.name for t in api.list_repo_refs(repo).tags]


def tag_commit(api: Any, repo: str, tag: str) -> str | None:
    """An annotated tag is its own object, so ask which commit the tag resolves to (as move_tag.py does)."""
    if tag not in tag_names(api, repo):
        return None
    return api.model_info(repo, revision=tag).sha


# ---------------------------------------------------------------- fake hub for the selftests
class FakeHub(C3.FakeApi):
    """v3rel's FakeApi plus: every call recorded (reads too, so dry-run can prove it made none), tags resolve to
    their commit, create_tag refuses an existing tag (hub: 409), deleting a missing path fails, bytes uploads, and
    parent_commit mismatches raise."""

    def __init__(self, repos: dict[str, C3.FakeRepo] | None = None, corrupt: Callable[[str], bool] | None = None,
                 lfs_min: int = 10 << 20):
        super().__init__(repos, corrupt)
        self.lfs_min = lfs_min  # files at or above this size report an LFS sha256, like the hub
        self.reads: list[tuple] = []
        self._tmp = Path(tempfile.mkdtemp())

    def _resolve(self, repo: str, revision: str | None) -> tuple[str, dict]:
        r = self.repos[repo]
        head = self._sha(repo)
        if revision in (None, "main", head):
            return head, r.files
        sha = r.tagmap.get(revision, revision)
        return sha, r.history[sha]

    def model_info(self, repo, revision="main", files_metadata=False):
        self.reads.append(("model_info", repo, revision))
        sha, files = self._resolve(repo, revision)
        sibs = [type("S", (), {"rfilename": p, "size": m["size"], "blob_id": m.get("blob_id"),
                               "lfs": ({"sha256": m["sha256"]} if m["size"] >= self.lfs_min else None)})()
                for p, m in files.items()]
        return type("M", (), {"siblings": sibs, "sha": sha, "private": self.repos[repo].private})()

    def repo_info(self, repo, **kw):
        self.reads.append(("repo_info", repo))
        return super().repo_info(repo, **kw)

    def list_repo_refs(self, repo, **_):
        self.reads.append(("list_repo_refs", repo))
        r = self.repos[repo]
        tags = [type("T", (), {"name": t, "target_commit": r.tagmap[t]})() for t in r.tags]
        main = type("B", (), {"name": "main", "target_commit": self._sha(repo)})()
        return type("Refs", (), {"tags": tags, "branches": [main]})()

    def create_tag(self, repo, *, tag, revision=None, tag_message=None, exist_ok=False, **_):
        if tag in self.repos[repo].tags:
            raise RuntimeError(f"409 tag {tag} exists")
        super().create_tag(repo, tag, revision=revision, tag_message=tag_message)

    def create_commit(self, repo, operations, commit_message="", parent_commit=None, **kw):
        ops = list(operations)
        for o in ops:
            kind = type(o).__name__
            if kind == "CommitOperationAdd" and isinstance(o.path_or_fileobj, (bytes, bytearray)):
                p = self._tmp / hashlib.sha1(bytes(o.path_or_fileobj)).hexdigest()
                p.write_bytes(bytes(o.path_or_fileobj))
                o.path_or_fileobj = str(p)
            if kind == "CommitOperationDelete" and o.path_in_repo not in self.repos[repo].files:
                raise RuntimeError(f"404 {o.path_in_repo} not in {repo}")
        return super().create_commit(repo, ops, commit_message=commit_message, parent_commit=parent_commit, **kw)

    def hf_hub_download(self, repo_id, filename, revision=None, **_):
        self.reads.append(("hf_hub_download", repo_id, filename))
        _, files = self._resolve(repo_id, revision)
        return files[filename]["_src"]


def fake_meta(path: Path) -> dict:
    m = local_meta(path)
    m["_src"] = str(path)
    return m
