"""Mutating steps of golive_v31.py, plus the read-only `verify`. Each step is called only after the approval gate
and after its freshly recomputed plan section matched the one `check` saved (golive_v31.run does both)."""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import v31_plan as P
import v31rel_common as C


def _ops():
    from huggingface_hub import CommitOperationAdd, CommitOperationCopy, CommitOperationDelete
    return CommitOperationAdd, CommitOperationCopy, CommitOperationDelete


def commit(api: Any, repo: str, ops: list, parent: str, msg: str) -> str:
    """Every commit pins parent_commit: if anyone else wrote to main in between, the hub refuses it."""
    info = api.create_commit(repo, operations=ops, parent_commit=parent, commit_message=msg)
    oid = getattr(info, "oid", None) or C.remote_files(api, repo)[0]
    print(f"COMMITTED {repo} {oid} ({len(ops)} ops, parent {parent[:12]})", flush=True)
    return oid


def bytes_meta(data: bytes) -> dict:
    return {"size": len(data), "sha256": hashlib.sha256(data).hexdigest(),
            "blob_id": hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()}


def vanished(before: dict, after: dict, allowed: set[str]) -> list[str]:
    return [f"file vanished: {p}" for p in before if p not in after and p not in allowed]


def report(label: str, fails: list[str], head: str) -> int:
    print(f"{label} {'PASS' if not fails else 'FAIL ' + str(fails)} @ {head[:12]}", flush=True)
    return 1 if fails else 0


# ================================================================ freeze
def do_freeze(api: Any, sec: dict, plan_path: Path) -> int:
    bad = [e for e in sec["stable"] if e["action"] == "refuse"]
    if bad:
        raise SystemExit(f"REFUSED: freeze cannot vouch for {[(e['repo'], e['reason']) for e in bad]}; nothing tagged")
    created, frozen, fails = [], {}, []
    for e in sec["stable"]:
        if e["action"] == "create":
            api.create_tag(e["repo"], tag=e["tag"], revision=e["head"], tag_message=f"{e['repo'].split('/')[1]} {e['tag']} (frozen before v3.1/v1.1)")
            created.append({"repo": e["repo"], "tag": e["tag"], "commit": e["head"]})
            print(f"TAGGED {e['repo']} {e['tag']} @ {e['head'][:12]}", flush=True)
        at = C.tag_commit(api, e["repo"], e["tag"])
        want = e["head"] if e["action"] == "create" else e["tag_commit"]
        fails += [] if at == want else [f"{e['repo']} {e['tag']} resolves to {at}, expected {want}"]
        frozen[e["repo"]] = {"tag": e["tag"], "commit": at}
    C.record_applied(plan_path, "freeze", {"created": created})
    plan = C.load_json(plan_path)
    plan["frozen_tags"] = frozen
    C.save_json(plan_path, plan)
    for repo, t in frozen.items():
        print(f"FROZEN {repo} {t['tag']} -> {t['commit']}")
    return report("FREEZE", fails, "-" * 12)


# ================================================================ single-commit uploads (main, lora folder, prime-lora)
def do_simple_upload(api: Any, key: str, sec: dict, plan_path: Path, receipts: Path, msg: str) -> int:
    st, info = sec["stable"], sec["info"]
    refusals = P.upload_refusals(st)
    if refusals:
        raise SystemExit(f"REFUSED {key}: {refusals}")
    repo, todo = st["repo"], st["adds"] + st["replaces"]
    C.write_receipt(receipts, repo, key, st["files"])
    if not todo:
        return report(f"{key.upper()} UP TO DATE", [], st["parent"])
    C.record_applied(plan_path, key, {"repo": repo, "parent": st["parent"], "paths": todo})
    Add, _, _ = _ops()
    _, before = C.remote_files(api, repo)
    head = commit(api, repo, [Add(path_in_repo=p, path_or_fileobj=info["sources"][p]) for p in todo], st["parent"], msg)
    sha, after = C.remote_files(api, repo)
    fails = C.verify_against(st["files"], after, exact=False) + vanished(before, after, set())
    return report(key.upper(), fails, sha if sha == head else f"{sha} (head moved after {head[:12]}!)")


# ================================================================ GGUF (multi-commit, resumable)
def gguf_refusals(st: dict) -> list[str]:
    out = P.upload_refusals(st) + st["sum_problems"]
    out += [f"mmproj missing on hub and in the build dir: {st['mmproj_missing']}"] if st["mmproj_missing"] else []
    out += [f"no LFS sha256 on hub for {st['no_hub_sha']}"] if st["no_hub_sha"] else []
    if st["rename"] and st["rename"]["action"] == "refuse":
        out.append(f"v1 rename: {st['rename']['why']}")
    if st["cleanup"] and st["cleanup"]["refuse"]:
        out.append(f"cleanup: {st['cleanup']['refuse']}")
    return out


def gguf_expected(st: dict) -> tuple[dict[str, dict], list[str], bytes, bytes]:
    """Receipt content computed BEFORE the first byte goes up: files, absent paths, SHA256SUMS, MANIFEST.tsv."""
    pred = st["predicted"]["entries"]
    sums, man = (s.encode() for s in C.sums_texts(pred))
    files = dict(st["files"])
    absent = [d["path"] for d in (st["cleanup"] or {}).get("delete", [])]
    ren = st["rename"] or {}
    if ren.get("action") in ("rename", "delete-src"):
        files[ren["dst"]] = {"size": ren["size"], "sha256": ren["sha256"]}
        absent.append(ren["src"])
    files["SHA256SUMS"], files["MANIFEST.tsv"] = bytes_meta(sums), bytes_meta(man)
    return files, absent, sums, man


def gguf_big_uploads(api: Any, st: dict, info: dict, head: str) -> tuple[str, list[str]]:
    Add, _, _ = _ops()
    for p in [p for p in st["adds"] + st["replaces"] if p not in P.SMALL_REPLACEABLE]:
        _, r = C.remote_files(api, st["repo"])
        if C.same_content(st["files"][p], r.get(p)):
            print(f"SKIP {p} (already on the hub with the same sha256)", flush=True)
            continue
        head = commit(api, st["repo"], [Add(path_in_repo=p, path_or_fileobj=info["sources"][p])], head, f"v3.1 release: {p}")
        f = C.verify_against({p: st["files"][p]}, C.remote_files(api, st["repo"])[1], exact=False)
        print(f"{'UPLOADED' if not f else 'FAIL'} {p} {f}", flush=True)
        if f:
            return head, f
    return head, []


def gguf_rename(api: Any, st: dict, head: str) -> tuple[str, list[str]]:
    """ONE commit: server-side copy within the repo + delete, so no moment exists with neither or both names."""
    ren = st["rename"]
    if not ren or ren["action"] not in ("rename", "delete-src"):
        return head, []
    _, Copy, Delete = _ops()
    ops = [Delete(path_in_repo=ren["src"])]
    if ren["action"] == "rename":
        ops.insert(0, Copy(src_path_in_repo=ren["src"], path_in_repo=ren["dst"], src_revision=head))
    head = commit(api, st["repo"], ops, head, f"Rename {ren['src']} -> {ren['dst']} (v1 file, same bytes)")
    _, r = C.remote_files(api, st["repo"])
    fails = [] if (r.get(ren["dst"]) or {}).get("sha256") == ren["sha256"] else [f"{ren['dst']} sha256 differs after rename"]
    fails += [f"{ren['src']} still present"] if ren["src"] in r else []
    print(f"RENAME {'PASS' if not fails else 'FAIL ' + str(fails)}", flush=True)
    return head, fails


def gguf_cleanup(api: Any, st: dict, head: str) -> tuple[str, list[str]]:
    cl = st["cleanup"]
    if not cl or not cl["delete"]:
        return head, []
    _, _, Delete = _ops()
    paths = [d["path"] for d in cl["delete"]]
    if any(not C.PRIME_UNVERSIONED.fullmatch(p) for p in paths):  # belt and braces; the plan already filtered
        raise SystemExit(f"REFUSED: cleanup list has a path outside the unversioned v1.0 pattern: {paths}")
    _, before = C.remote_files(api, st["repo"])
    head = commit(api, st["repo"], [Delete(path_in_repo=p) for p in paths], head,
                  f"Remove the unversioned v1.0 files from main (kept at tag {C.PRIME_TAG_OLD})")
    _, after = C.remote_files(api, st["repo"])
    fails = [f"still present: {p}" for p in paths if p in after] + vanished(before, after, set(paths))
    print(f"CLEANUP {'PASS' if not fails else 'FAIL ' + str(fails)} deleted {paths}", flush=True)
    return head, fails


def hub_sums(api: Any, repo: str) -> tuple[str, str]:
    """SHA256SUMS and MANIFEST.tsv from the hub's own LFS metadata for every .gguf on main."""
    _, r = C.remote_files(api, repo)
    ggufs = {p: m for p, m in r.items() if p.endswith(".gguf")}
    nosha = [p for p, m in ggufs.items() if not m.get("sha256")]
    if nosha:
        raise SystemExit(f"STOP: no LFS sha256 on hub for {nosha}; SHA256SUMS not written")
    return C.sums_texts(ggufs)


def gguf_finish(api: Any, st: dict, info: dict, head: str, sums: bytes, man: bytes) -> str:
    Add, _, _ = _ops()
    hub_s, hub_m = hub_sums(api, st["repo"])
    if (hub_s.encode(), hub_m.encode()) != (sums, man):
        raise SystemExit("STOP: the hub's .gguf set differs from the plan's prediction; SHA256SUMS/MANIFEST not written")
    _, r = C.remote_files(api, st["repo"])
    ops = [Add(path_in_repo=n, path_or_fileobj=b) for n, b in (("SHA256SUMS", sums), ("MANIFEST.tsv", man))
           if not C.same_content(bytes_meta(b), r.get(n))]
    if not C.same_content(st["files"]["README.md"], r.get("README.md")):
        ops.append(Add(path_in_repo="README.md", path_or_fileobj=info["sources"]["README.md"]))
    return commit(api, st["repo"], ops, head, "v3.1 release: card, SHA256SUMS and MANIFEST.tsv from hub metadata") if ops else head


def do_gguf(api: Any, key: str, sec: dict, plan_path: Path, receipts: Path) -> int:
    st, info = sec["stable"], sec["info"]
    refusals = gguf_refusals(st)
    if refusals:
        raise SystemExit(f"REFUSED {key}: {refusals}")
    files, absent, sums, man = gguf_expected(st)
    C.write_receipt(receipts, st["repo"], key, files, absent)
    ren = st["rename"] or {}
    touched = st["adds"] + st["replaces"] + absent + ["SHA256SUMS", "MANIFEST.tsv", "README.md"] + \
        ([ren["dst"]] if ren.get("action") == "rename" else [])
    C.record_applied(plan_path, key, {"repo": st["repo"], "parent": st["parent"], "paths": sorted(set(touched))})
    head = st["parent"]
    for stage in (lambda h: gguf_big_uploads(api, st, info, h), lambda h: gguf_rename(api, st, h),
                  lambda h: gguf_cleanup(api, st, h)):
        head, fails = stage(head)
        if fails:
            return report(key.upper(), fails, head)
    head = gguf_finish(api, st, info, head, sums, man)
    sha, after = C.remote_files(api, st["repo"])
    fails = C.verify_against(files, after, exact=False) + [f"should be absent: {p}" for p in absent if p in after]
    return report(key.upper(), fails, sha)


# ================================================================ Basalt
def do_basalt(api: Any, sec: dict, plan_path: Path, receipts: Path) -> int:
    st, info = sec["stable"], sec["info"]
    refusals = P.upload_refusals(st) + ([] if st["verify_log"] == "ok" else [f"basalt verify log: {st['verify_log']}"])
    if refusals:
        raise SystemExit(f"REFUSED basalt: {refusals}")
    C.write_receipt(receipts, st["repo"], "basalt", st["files"])
    todo = st["adds"] + st["replaces"]
    C.record_applied(plan_path, "basalt", {"repo": st["repo"], "parent": st["parent"], "paths": todo})
    Add, _, _ = _ops()
    head = st["parent"]
    for group in ([p for p in todo if p == C.BASALT_FILE], [p for p in todo if p != C.BASALT_FILE]):
        if group:  # the pack first, the card only once the pack is there
            head = commit(api, st["repo"], [Add(path_in_repo=p, path_or_fileobj=info["sources"][p]) for p in group],
                          head, f"v3.1 release: {', '.join(group)}")
    sha, after = C.remote_files(api, st["repo"])
    return report("BASALT", C.verify_against(st["files"], after, exact=False), sha)


# ================================================================ card refresh
def do_cards(api: Any, sec: dict, plan_path: Path, receipts: Path, only: list[str]) -> int:
    Add, _, _ = _ops()
    rc = 0
    for repo, st in sec["stable"].items():
        if only and repo not in only:
            continue
        refusals = P.upload_refusals(st)
        if refusals:
            raise SystemExit(f"REFUSED card-refresh {repo}: {refusals}")
        C.write_receipt(receipts, repo, "card", st["files"])
        todo = st["adds"] + st["replaces"]
        if not todo:
            print(f"UP TO DATE {repo}")
            continue
        C.record_applied(plan_path, "card_refresh", {"repo": repo, "parent": st["parent"], "paths": todo})
        src = sec["info"][repo]["sources"]
        commit(api, repo, [Add(path_in_repo=p, path_or_fileobj=src[p]) for p in todo], st["parent"],
               "docs(v3.1): refresh card and charts")
        sha, after = C.remote_files(api, repo)
        rc |= report(f"CARD {repo}", C.verify_against(st["files"], after, exact=False), sha)
    return rc


# ================================================================ verify (read-only) and final tags
def sums_vs_hub(api: Any, repo: str, rev: str, remote: dict, exact: bool) -> list[str]:
    if "SHA256SUMS" not in remote:
        return [f"{repo}: no SHA256SUMS on main"] if exact else []
    listed = C.parse_sums(Path(api.hf_hub_download(repo_id=repo, filename="SHA256SUMS", revision=rev)).read_text())
    ext = ".gguf" if exact else ".basalt"
    hub = {p: m.get("sha256") for p, m in remote.items() if p.endswith(ext)}
    fails = [f"{repo}: SHA256SUMS {p} != hub" for p, s in listed.items() if hub.get(p) != s]
    if exact:
        fails += [f"{repo}: {p} on hub but not in SHA256SUMS" for p in hub if p not in listed]
    elif C.BASALT_FILE not in listed:
        print(f"WARN {repo}: SHA256SUMS does not list {C.BASALT_FILE} (basalt-upload does not rewrite it)")
    return fails


def verify_repo(api: Any, repo: str, receipts: Path, frozen: dict) -> tuple[str, list[str]]:
    head, remote = C.remote_files(api, repo)
    files, absent = C.load_receipts(repo, receipts)
    fails = [f"{repo}: no receipts in {receipts}"] if not files else []
    fails += [f"{repo}: {f}" for f in C.verify_against(files, remote, exact=False)]
    fails += [f"{repo}: should be absent: {p}" for p in sorted(absent) if p in remote]
    if repo in (C.R.unbound, C.R.prime):
        want, got = (files.get(C.SHARD) or {}).get("sha256"), (remote.get(C.SHARD) or {}).get("sha256")
        print(f"  {repo} shard hub {str(got)[:12]} receipt {str(want)[:12]}")
        fails += [] if want and want == got else [f"{repo}: main shard does not equal the receipt"]
    if repo in (C.R.unbound_gguf, C.R.prime_gguf, C.R.unbound_basalt):
        fails += sums_vs_hub(api, repo, head, remote, exact=repo != C.R.unbound_basalt)
    t = frozen.get(repo)
    at = C.tag_commit(api, repo, t["tag"]) if t else None
    fails += [f"{repo}: frozen tag not recorded (run freeze)"] if not t else \
        ([] if at == t["commit"] else [f"{repo}: tag {t['tag']} now {at}, recorded {t['commit']}"])
    return head, fails


def do_verify(api: Any, plan_path: Path, receipts: Path) -> int:
    frozen = C.load_json(plan_path).get("frozen_tags", {})
    heads, fails = {}, []
    for repo in C.ALLOWED:
        heads[repo], f = verify_repo(api, repo, receipts, frozen)
        print(f"VERIFY {repo} @ {heads[repo][:12]}: {'OK' if not f else f}", flush=True)
        fails += f
    plan = C.load_json(plan_path)
    plan["verify"] = {"pass": not fails, "heads": heads, "at": C.now(), "fails": fails}
    C.save_json(plan_path, plan)
    print(f"VERIFY {'PASS' if not fails else 'FAIL'} ({len(fails)} problems)", flush=True)
    return 1 if fails else 0


def do_tag(api: Any, plan_path: Path) -> int:
    """Final tags LAST, at the heads `verify` passed on; refuses if anything moved or a tag already exists."""
    v = C.load_json(plan_path).get("verify") or {}
    if not v.get("pass"):
        raise SystemExit("REFUSED: `verify` has not passed (run it; it records the heads it checked)")
    heads = {repo: C.remote_files(api, repo)[0] for repo in C.ALLOWED}
    if heads != v["heads"]:
        raise SystemExit("REFUSED: a repo moved since `verify` passed; run `verify` again")
    exist = [(r, C.new_tag(r)) for r in C.ALLOWED if C.new_tag(r) in C.tag_names(api, r)]
    if exist:
        raise SystemExit(f"REFUSED: tags already exist {exist}; tags are never moved by this script")
    created = []
    for repo in C.ALLOWED:
        tag = C.new_tag(repo)
        api.create_tag(repo, tag=tag, revision=heads[repo], tag_message=f"{repo.split('/')[1]} {tag}")
        created.append({"repo": repo, "tag": tag, "commit": heads[repo]})
        print(f"TAGGED {repo} {tag} @ {heads[repo][:12]}", flush=True)
    C.record_applied(plan_path, "tag", {"created": created})
    fails = [f"{c['repo']} {c['tag']}" for c in created if C.tag_commit(api, c["repo"], c["tag"]) != c["commit"]]
    return report("TAG", fails, "-" * 12)


# ================================================================ rollback
def revert_paths(api: Any, repo: str, parent: str, paths: list[str], msg: str) -> int:
    """Each path back to its state at `parent`: LFS by server-side copy within the repo, small files re-added,
    paths that did not exist deleted. One commit, parent pinned to the head read just before."""
    Add, Copy, Delete = _ops()
    _, old = C.remote_files(api, repo, parent)
    head, cur = C.remote_files(api, repo)
    ops = []
    for p in sorted(set(paths)):
        if p in old and C.same_content(old[p], cur.get(p)):
            continue
        if p not in old:
            ops += [Delete(path_in_repo=p)] if p in cur else []
        elif old[p].get("sha256"):
            ops.append(Copy(src_path_in_repo=p, path_in_repo=p, src_revision=parent))
        else:
            ops.append(Add(path_in_repo=p, path_or_fileobj=api.hf_hub_download(repo_id=repo, filename=p, revision=parent)))
    for o in ops:
        print(f"  rollback {type(o).__name__.replace('CommitOperation', '').lower():6s} {o.path_in_repo}")
    if ops:
        commit(api, repo, ops, head, msg)
    sha, now_ = C.remote_files(api, repo)
    fails = [p for p in set(paths) if (p in old) != (p in now_) or (p in old and not C.same_content(old[p], now_.get(p)))]
    return report(f"ROLLBACK {repo}", fails, sha)


def rollback_groups(entries: list[dict]) -> dict[str, tuple[str, list[str]]]:
    """repo -> (earliest pre-step parent, every path any entry touched)."""
    out: dict[str, tuple[str, list[str]]] = {}
    for e in entries:
        parent, paths = out.get(e["repo"], (e["parent"], []))
        out[e["repo"]] = (parent, paths + e["paths"])
    return out


def rollback_tags(api: Any, created: list[dict], require_head: bool) -> int:
    """Deletes only tags this script created. A freeze tag is removed only while main is still at it (nothing
    was overwritten yet), otherwise it is the only handle on the old release and stays."""
    rc = 0
    for c in created:
        if C.tag_commit(api, c["repo"], c["tag"]) != c["commit"]:
            print(f"SKIP {c['repo']} {c['tag']}: missing or not the commit this script tagged")
            continue
        if require_head and C.remote_files(api, c["repo"])[0] != c["commit"]:
            print(f"REFUSED {c['repo']} {c['tag']}: main moved past the frozen commit; the tag stays")
            rc = 1
            continue
        api.delete_tag(c["repo"], tag=c["tag"])
        print(f"TAG DELETED {c['repo']} {c['tag']}")
    return rc


def do_rollback(api: Any, step: str, plan_path: Path) -> int:
    key = step.replace("-", "_")
    entries = C.load_json(C.applied_path(plan_path)).get(key)
    if not entries:
        raise SystemExit(f"nothing to roll back: no '{key}' entry in {C.applied_path(plan_path)}")
    if key in ("freeze", "tag"):
        return rollback_tags(api, [c for e in entries for c in e["created"]], require_head=key == "freeze")
    rc = 0
    for repo, (parent, paths) in rollback_groups(entries).items():
        rc |= revert_paths(api, repo, parent, paths, f"Roll back v3.1 step {step}")
    return rc


def describe_rollback(step: str, plan_path: Path) -> None:
    """--dry-run: what the applied log says would be undone; no network."""
    key = step.replace("-", "_")
    entries = C.load_json(C.applied_path(plan_path)).get(key) or []
    if key in ("freeze", "tag"):
        for c in (c for e in entries for c in e["created"]):
            print(f"  would delete tag {c['tag']} on {c['repo']} (if still at {c['commit'][:12]})")
        return
    for repo, (parent, paths) in rollback_groups(entries).items():
        print(f"  {repo}: restore {len(set(paths))} paths to {parent[:12]}: {sorted(set(paths))}")
