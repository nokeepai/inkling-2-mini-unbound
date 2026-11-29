"""Plan builders for golive_v31.py. Two layers:

* local_* functions read only local files (no network). They are what --dry-run prints.
* plan_* functions add what the hub has (read-only calls). They are what `check` saves and what every mutating step
  recomputes and compares. Each section is {"stable": ..., "info": ...}; only "stable" is compared.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import v31rel_common as C

SMALL_REPLACEABLE = ("README.md", "MANIFEST.tsv", "SHA256SUMS")


# ================================================================ local file sets (no network)
def _need(files: dict[str, Path]) -> dict[str, Path]:
    lack = [f"{name} <- {path}" for name, path in files.items() if not path.is_file()]
    if lack:
        raise SystemExit(f"STOP: missing local files: {lack}")
    return files


def chart_files(charts: Path, stems: tuple[str, ...] | None) -> dict[str, Path]:
    """stems=None: every *_v31.png/svg (Unbound gets the whole set, new names so old cards keep their _v3 images)."""
    if stems is None:
        pics = sorted(p for p in charts.glob("*_v31.*") if p.suffix in (".png", ".svg") and not p.name.startswith("._"))
        if not pics:
            raise SystemExit(f"STOP: no *_v31.png/svg charts in {charts}")
        return {f"charts/{p.name}": p for p in pics}
    return _need({f"charts/{s}.{e}": charts / f"{s}.{e}" for s in stems for e in ("png", "svg")})


def local_main(which: str, ckpt: Path, card: Path, charts: Path, prime_charts: tuple[str, ...]) -> dict[str, Path]:
    """12 stock-layout files from the merged checkpoint (never its own README) + rendered card + charts."""
    files = {f: ckpt / f for f in C.STOCK_LAYOUT}
    files["README.md"] = card
    files.update(chart_files(charts, None if which == "unbound" else prime_charts))
    return _need(files)


def local_lora_folder(folder: str, adapter: Path, merge_script: Path, readme: Path) -> dict[str, Path]:
    if not folder or "/" in folder.strip("/") or folder.startswith("."):
        raise SystemExit(f"STOP: bad --lora-folder {folder!r}")
    return _need({f"{folder}/adapter_model.safetensors": adapter / "adapter_model.safetensors",
                  f"{folder}/adapter_config.json": adapter / "adapter_config.json",
                  f"{folder}/merge_adapter.py": merge_script, f"{folder}/README.md": readme})


def local_prime_lora(adapter: Path, merge_script: Path, readme: Path) -> dict[str, Path]:
    return _need({"adapter_model.safetensors": adapter / "adapter_model.safetensors",
                  "adapter_config.json": adapter / "adapter_config.json",
                  "merge_adapter.py": merge_script, "README.md": readme})


def local_gguf(which: str, gdir: Path, card: Path) -> dict[str, Path]:
    stem = C.UNBOUND_GGUF_STEM if which == "unbound" else C.PRIME_GGUF_STEM
    types = C.GGUF_TYPES_UNBOUND if which == "unbound" else C.GGUF_TYPES_PRIME
    files = {f"{stem}-{t}.gguf": gdir / f"{stem}-{t}.gguf" for t in types}
    files.update({m: gdir / m for m in C.MMPROJ if (gdir / m).is_file()})
    files["README.md"] = card
    return _need(files)


def build_sums_problems(files: dict[str, Path], metas: dict[str, dict], gdir: Path) -> list[str]:
    """Every .gguf must be listed in the build's SHA256SUMS and MANIFEST.tsv with the same sha256 (and size)."""
    sums_p, man_p = gdir / "SHA256SUMS", gdir / "MANIFEST.tsv"
    if not sums_p.is_file() or not man_p.is_file():
        return [f"{gdir}: SHA256SUMS and MANIFEST.tsv must both exist"]
    sums, man = C.parse_sums(sums_p.read_text()), C.parse_manifest(man_p.read_text())
    out = []
    for name in (n for n in files if n.endswith(".gguf")):
        sha, size = metas[name]["sha256"], metas[name]["size"]
        if sums.get(name) != sha:
            out.append(f"{name}: local sha256 {sha[:12]} != SHA256SUMS {str(sums.get(name))[:12]}")
        if man.get(name) != (size, sha):
            out.append(f"{name}: local (size, sha256) != MANIFEST.tsv row {man.get(name)}")
    return out


def local_basalt(pack: Path, card: Path) -> dict[str, Path]:
    if pack.name != C.BASALT_FILE:
        raise SystemExit(f"STOP: pack must be named {C.BASALT_FILE}, got {pack.name}")
    return _need({C.BASALT_FILE: pack, "README.md": card})


def verify_log_ok(log: Path | None, sha: str) -> str:
    """Same rule as v3: the verifier passed, and it checked THIS pack."""
    if log is None or not log.is_file():
        return f"verify log not found: {log}"
    text = log.read_text(errors="replace")
    if "RESULT: VERIFY PASS" not in text:
        return "verify log has no 'RESULT: VERIFY PASS'"
    if f"PACK_SHA256 {sha}" not in text:
        return "verify log is for a different pack (PACK_SHA256 line does not match)"
    return "ok"


def local_cards(dist: Path, charts: Path, prime_charts: tuple[str, ...], lora_folder: str) -> dict[str, dict[str, Path]]:
    """Card refresh: README (+ charts on the two main repos, + the LoRA folder README on Unbound) per repo."""
    out: dict[str, dict[str, Path]] = {}
    for repo in C.ALLOWED:
        card = C.dist_card(repo, dist)
        if not card.is_file():
            continue
        files = {"README.md": card}
        if repo == C.R.unbound:
            files.update(chart_files(charts, None))
            sub = card.parent / lora_folder / "README.md"
            if sub.is_file():
                files[f"{lora_folder}/README.md"] = sub
        elif repo == C.R.prime:
            files.update(chart_files(charts, prime_charts))
        out[repo] = files
    return out


def metas_of(files: dict[str, Path]) -> dict[str, dict]:
    return {p: C.local_meta(lp) for p, lp in sorted(files.items())}


def describe_local(title: str, files: dict[str, Path], metas: dict[str, dict]) -> None:
    total = sum(m["size"] for m in metas.values())
    print(f"[{title}] {len(files)} local files, {C.gb(total)}")
    for p in sorted(files):
        print(f"    {p:58s} {metas[p]['size']:>14,d}  {metas[p]['sha256']}  <- {files[p]}")


# ================================================================ hub-aware plans (read-only)
def not_v3(repo: str, files: dict[str, dict]) -> str:
    """'' when `files` provably hold the v3 release of an Unbound repo; Prime repos have nothing to prove."""
    if repo == C.R.unbound:
        sha = (files.get(C.SHARD) or {}).get("sha256") or ""
        return "" if sha.startswith(C.V3_SHARD_SHA_PREFIX) else f"shard sha {sha[:8] or 'none'} is not v3 ({C.V3_SHARD_SHA_PREFIX})"
    if repo == C.R.unbound_gguf:
        return "" if any(p.startswith(C.V3_GGUF_PREFIX) and p.endswith(".gguf") for p in files) else "no v3 GGUF file"
    if repo == C.R.unbound_basalt:
        return "" if C.V3_BASALT in files else f"{C.V3_BASALT} missing"
    return ""


def freeze_entry(api: Any, repo: str) -> dict:
    """Unbound: v3.0 must exist and carry v3, or may be created only at a head that carries v3. Prime: create v1.0.
    An existing tag is never moved; one that does not carry v3 is a REFUSE for the owner to look at."""
    tag = C.old_tag(repo)
    head, remote = C.remote_files(api, repo)
    at = C.tag_commit(api, repo, tag)
    if at:
        why = not_v3(repo, C.remote_files(api, repo, at)[1])
        return {"repo": repo, "tag": tag, "head": head, "action": "refuse" if why else "exists", "tag_commit": at,
                "reason": f"existing tag: {why}" if why else ""}
    why = not_v3(repo, remote)
    return {"repo": repo, "tag": tag, "head": head, "action": "refuse" if why else "create", "tag_commit": None,
            "reason": f"head: {why}" if why else ""}


def plan_freeze(api: Any) -> dict:
    return {"stable": [freeze_entry(api, r) for r in C.ALLOWED], "info": {}}


def upload_plan(api: Any, repo: str, files: dict[str, Path], replaceable: tuple[str, ...] | None) -> dict:
    """adds / replaces / identical against main. replaceable=None means every planned path may be replaced."""
    head, remote = C.remote_files(api, repo)
    metas = metas_of(files)
    adds = [p for p in metas if p not in remote]
    same = [p for p in metas if C.same_content(metas[p], remote.get(p))]
    repl = [p for p in metas if p in remote and p not in same]
    refused = [p for p in repl if replaceable is not None and p not in replaceable]
    frozen = C.tag_commit(api, repo, C.old_tag(repo))
    stable = {"repo": repo, "parent": head, "adds": adds, "replaces": repl, "identical": same, "files": metas,
              "refused_replacements": refused, "frozen_tag": [C.old_tag(repo), frozen],
              "lint": C.lint_files(files)}
    info = {"sources": {p: str(v) for p, v in files.items()}, "remote_count": len(remote)}
    return {"stable": stable, "info": info}


def rename_plan(remote: dict[str, dict]) -> dict:
    """Unbound-GGUF: the unversioned v1 file gets a versioned name (copy + delete in ONE commit)."""
    src, dst = remote.get(C.V1_GGUF_OLD), remote.get(C.V1_GGUF_NEW)
    base = {"src": C.V1_GGUF_OLD, "dst": C.V1_GGUF_NEW, "sha256": (src or dst or {}).get("sha256"),
            "size": (src or dst or {}).get("size")}
    if src and not src.get("sha256"):
        return {**base, "action": "refuse", "why": "no LFS sha256 on hub for the v1 file"}
    if src and dst:
        same = dst.get("sha256") == src["sha256"]
        return {**base, "action": "delete-src" if same else "refuse",
                "why": "" if same else "destination exists with a different sha256"}
    if src:
        return {**base, "action": "rename", "why": ""}
    return {**base, "action": "done" if dst else "absent", "why": ""}


def prime_cleanup_plan(api: Any, repo: str, remote: dict[str, dict]) -> dict:
    """Prime-GGUF: delete only unversioned v1.0 files whose bytes equal what tag v1.0 holds."""
    at = C.tag_commit(api, repo, C.PRIME_TAG_OLD)
    if not at:
        return {"tag_commit": None, "delete": [], "keep": [], "refuse": f"no tag {C.PRIME_TAG_OLD} on {repo}"}
    _, tagged = C.remote_files(api, repo, at)
    delete, keep = [], []
    for p in sorted(remote):
        if not C.PRIME_UNVERSIONED.fullmatch(p):
            continue
        t, r = tagged.get(p), remote[p]
        if t and r.get("sha256") and t.get("sha256") == r["sha256"]:
            delete.append({"path": p, "sha256": r["sha256"], "size": r["size"]})
        else:
            keep.append({"path": p, "why": "not at v1.0 or bytes differ from v1.0"})
    assert not any(d["path"].startswith("mmproj-") or C.PRIME_GGUF_STEM in d["path"] for d in delete)
    return {"tag_commit": at, "delete": delete, "keep": keep, "refuse": ""}


def predicted_ggufs(remote: dict[str, dict], up: dict[str, dict], ren: dict, dels: list[str]) -> dict[str, dict]:
    """What main's .gguf set will be once the step is done, for the regenerated SHA256SUMS/MANIFEST."""
    out = {p: {"size": m["size"], "sha256": m.get("sha256")} for p, m in remote.items() if p.endswith(".gguf")}
    for p in dels:
        out.pop(p, None)
    if ren.get("action") in ("rename", "delete-src"):
        out.pop(ren["src"], None)
        out[ren["dst"]] = {"size": ren["size"], "sha256": ren["sha256"]}
    out.update({p: {"size": m["size"], "sha256": m["sha256"]} for p, m in up.items() if p.endswith(".gguf")})
    return out


def plan_gguf(api: Any, which: str, gdir: Path, card: Path) -> dict:
    repo = C.R.unbound_gguf if which == "unbound" else C.R.prime_gguf
    files = local_gguf(which, gdir, card)
    sec = upload_plan(api, repo, files, SMALL_REPLACEABLE)
    st = sec["stable"]
    _, remote = C.remote_files(api, repo)
    st["sum_problems"] = build_sums_problems(files, st["files"], gdir)
    st["mmproj_missing"] = [m for m in C.MMPROJ if m not in remote and m not in files]
    st["rename"] = rename_plan(remote) if which == "unbound" else None
    st["cleanup"] = prime_cleanup_plan(api, repo, remote) if which == "prime" else None
    dels = [d["path"] for d in st["cleanup"]["delete"]] if st["cleanup"] else []
    pred = predicted_ggufs(remote, st["files"], st["rename"] or {}, dels)
    st["no_hub_sha"] = sorted(p for p, m in pred.items() if not m.get("sha256"))
    sums, man = C.sums_texts(pred) if not st["no_hub_sha"] else ("", "")
    st["predicted"] = {"entries": pred, "sums_sha": C.text_sha(sums), "manifest_sha": C.text_sha(man)}
    return sec


def plan_basalt(api: Any, pack: Path, card: Path, log: Path | None) -> dict:
    sec = upload_plan(api, C.R.unbound_basalt, local_basalt(pack, card), ("README.md",))
    sec["stable"]["verify_log"] = verify_log_ok(log, sec["stable"]["files"][C.BASALT_FILE]["sha256"])
    return sec


def plan_cards(api: Any, sets: dict[str, dict[str, Path]]) -> dict:
    secs = {repo: upload_plan(api, repo, files, None) for repo, files in sets.items()}
    return {"stable": {r: s["stable"] for r, s in secs.items()}, "info": {r: s["info"] for r, s in secs.items()}}


# ================================================================ refusals shared by the steps
def upload_refusals(st: dict) -> list[str]:
    out = []
    if st["refused_replacements"]:
        out.append(f"would overwrite {st['refused_replacements']}")
    if not st["frozen_tag"][1]:
        out.append(f"tag {st['frozen_tag'][0]} missing on {st['repo']}: run `freeze` first")
    out += [f"card lint: {x}" for x in st["lint"]]
    return out
