"""Offline selftest for golive_v31.py: an in-memory fake hub (v31rel_common.FakeHub), real huggingface_hub
CommitOperation classes, no network. Run via `golive_v31.py --selftest`; the last line is SELFTEST_OK."""
from __future__ import annotations

import contextlib
import io
import os
import tempfile
from pathlib import Path
from typing import Any

import golive_v31 as G
import v31_plan as P
import v31_steps as S
import v31rel_common as C

SENTINEL = "hf_SELFTEST_SENTINEL_never_printed_v31"
STATE: dict[str, Any] = {"ok": True, "out": io.StringIO()}


def expect(cond: bool, msg: str) -> None:
    print(("ok   " if cond else "FAIL ") + msg)
    STATE["ok"] &= bool(cond)


def write(path: Path, data: bytes) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


GOOD_CARD = ("# {name}\n\n![hero](https://huggingface.co/nokeepai/Inkling-2-Mini-Unbound/resolve/main/charts/hero_v31.png)\n"
             "See https://huggingface.co/nokeepai/Inkling-2-Mini-Unbound/tree/v3.0 and "
             "https://huggingface.co/thinkingmachines/Inkling-2-Mini\n")


def make_package(tmp: Path) -> Path:
    pkg = tmp / "package_v31"
    for repo in C.ALLOWED:
        name = repo.split("/")[1]
        write(pkg / "dist" / name / "README.md", GOOD_CARD.format(name=name).encode())
    write(pkg / "dist" / "Inkling-2-Mini-Unbound" / "lora-v3.1" / "README.md", b"# lora-v3.1\n")
    for stem in C.PRIME_CHARTS + ("banner_v31",):
        write(pkg / "charts" / f"{stem}.png", os.urandom(5000))
        write(pkg / "charts" / f"{stem}.svg", f"<svg>{stem}</svg>".encode())
    return pkg


def make_ckpt(root: Path, shard: bytes, common: dict[str, bytes]) -> Path:
    for f in C.STOCK_LAYOUT:
        write(root / f, shard if f == C.SHARD else common[f])
    write(root / "README.md", b"stale card hard-linked by merge_adapter.py; must never be uploaded")
    return root


def make_gguf_dir(root: Path, stem: str, types: tuple[str, ...], mmproj: dict[str, bytes]) -> Path:
    files = {f"{stem}-{t}.gguf": os.urandom(8192) for t in types}
    files.update(mmproj)
    for n, b in files.items():
        write(root / n, b)
    metas = {n: C.local_meta(root / n) for n in files}
    sums, man = C.sums_texts(metas)
    write(root / "SHA256SUMS", sums.encode())
    write(root / "MANIFEST.tsv", man.encode())
    return root


def seed(api: C.FakeHub, repo: str, files: dict[str, Path], tags: tuple[str, ...] = ()) -> None:
    api.repos[repo] = C.C3.FakeRepo(False, {p: C.fake_meta(lp) for p, lp in files.items()})
    api.snapshot(repo)
    for t in tags:
        api.repos[repo].tags.append(t)
        api.repos[repo].tagmap[t] = api._sha(repo)


def build_world(tmp: Path) -> dict[str, Any]:
    src = tmp / "hubsrc"
    common = {f: os.urandom(64) if f != "mtp.safetensors" else os.urandom(6000) for f in C.STOCK_LAYOUT}
    ck_u = make_ckpt(tmp / "ck_unbound", os.urandom(20000), common)
    ck_p = make_ckpt(tmp / "ck_prime", os.urandom(20000), common)
    adapter = tmp / "adapter"
    write(adapter / "adapter_model.safetensors", os.urandom(9000))
    write(adapter / "adapter_config.json", b'{"r": 32}')
    merge = write(tmp / "merge_adapter.py", b"print('merge')\n")
    mm_bf16, mm_q8 = os.urandom(7000), os.urandom(6000)
    g_u = make_gguf_dir(tmp / "gguf_u", C.UNBOUND_GGUF_STEM, C.GGUF_TYPES_UNBOUND,
                        {C.MMPROJ[0]: mm_bf16, C.MMPROJ[1]: mm_q8})
    g_p = make_gguf_dir(tmp / "gguf_p", C.PRIME_GGUF_STEM, C.GGUF_TYPES_PRIME, {})
    api = C.FakeHub(lfs_min=4096)
    hub_common = {f: write(src / "common" / f, common[f]) for f in C.STOCK_LAYOUT if f != C.SHARD}
    seed(api, C.R.unbound, {**hub_common, C.SHARD: write(src / "u_v3.st", os.urandom(20000)),
                            "README.md": write(src / "u.md", b"v3 card"),
                            "lora_v2.1/peft-r16/adapter_config.json": write(src / "lc", b"{}"),
                            "lora-v3-fix/adapter_config.json": write(src / "lfc", b'{"fix": 1}'),
                            "charts/hero_v3.png": write(src / "h3", os.urandom(5000))})
    seed(api, C.R.prime, {**hub_common, C.SHARD: write(src / "p_v10.st", os.urandom(20000)),
                          "README.md": write(src / "p.md", b"prime v1.0 card")})
    seed(api, C.R.prime_lora, {"adapter_model.safetensors": write(src / "pl", os.urandom(9000)),
                               "README.md": write(src / "pl.md", b"lora v1.0")})
    seed(api, C.R.unbound_gguf, {C.V1_GGUF_OLD: write(src / "g_v1", os.urandom(8192)),
                                 "Inkling-2-Mini-Unbound-v3-Q8_0.gguf": write(src / "g_v3", os.urandom(8192)),
                                 C.MMPROJ[0]: write(src / "mm_bf16", mm_bf16),
                                 "README.md": write(src / "gu.md", b"gguf v3 card"),
                                 "SHA256SUMS": write(src / "gu.sums", b"old\n")})
    seed(api, C.R.prime_gguf, {**{f"Inkling-2-Mini-Prime-{t}.gguf": write(src / f"pg_{t}", os.urandom(8192))
                                  for t in C.GGUF_TYPES_PRIME},
                               C.MMPROJ[0]: write(src / "pmm0", os.urandom(7000)),
                               C.MMPROJ[1]: write(src / "pmm1", os.urandom(6000)),
                               "README.md": write(src / "pg.md", b"prime gguf v1.0")})
    seed(api, C.R.unbound_basalt, {C.V3_BASALT: write(src / "b3", os.urandom(9000)),
                                   "README.md": write(src / "b.md", b"basalt v3")}, tags=("v3.0",))
    pack = write(tmp / "basalt" / C.BASALT_FILE, os.urandom(9000))
    return {"api": api, "ck_u": ck_u, "ck_p": ck_p, "adapter": adapter, "merge": merge, "g_u": g_u, "g_p": g_p,
            "pack": pack}


def runner(tmp: Path, w: dict[str, Any], pkg: Path):
    base = ["--plan", str(tmp / "plan.json"), "--receipts", str(tmp / "rc"), "--approval-file", str(tmp / "approved"),
            "--package", str(pkg), "--merge-script", str(w["merge"])]
    inputs = ["--unbound-ckpt", str(w["ck_u"]), "--prime-ckpt", str(w["ck_p"]), "--adapter", str(w["adapter"]),
              "--unbound-gguf-dir", str(w["g_u"]), "--prime-gguf-dir", str(w["g_p"]),
              "--basalt-pack", str(w["pack"]), "--verify-log", str(tmp / "verify.log"), "--cards"]
    ap = G.parser()

    def go(argv: list[str], api: Any = None, opener: Any = None) -> tuple[int, str]:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            try:
                rc = G.run(ap.parse_args(argv + inputs + base), api if api is not None else w["api"], opener)
            except SystemExit as e:
                print("EXIT", e)
                rc = 2
            except RuntimeError as e:  # the fake hub's refusal (parent moved, 409, 404)
                print("HUB ERROR", e)
                rc = 3
        STATE["out"].write(buf.getvalue())
        return rc, buf.getvalue()
    return go


def mutations(api: C.FakeHub) -> int:
    return sum(c[0] in ("create_commit", "create_tag", "delete_tag", "update_repo_settings", "delete_repo")
               for c in api.calls)


def test_dry_and_gate(go, api: C.FakeHub, tmp: Path) -> None:
    for argv in (["upload-main", "--which", "unbound"], ["gguf-upload", "--which", "prime"], ["freeze"],
                 ["basalt-upload"], ["card-refresh"], ["lora-folder"], ["tag"]):
        rc, o = go(argv + ["--dry-run"])
        expect(rc == 0 and "DRY RUN: no network calls made." in o, f"dry-run {argv[0]} prints the plan")
    expect(not api.calls and not api.reads, "dry-runs made zero hub calls (reads included)")
    rc, o = go(["upload-main", "--which", "unbound"])
    expect(rc == 2 and "--yes-owner-approved" in o, "gate: refused without --yes-owner-approved")
    rc, o = go(["upload-main", "--which", "unbound", "--yes-owner-approved"])
    expect(rc == 2 and "does not exist" in o, "gate: refused without the approval file")
    expect(not api.calls and not api.reads, "refused steps made zero hub calls")
    (tmp / "approved").write_text("selftest")


def test_freeze(go, api: C.FakeHub) -> None:
    rc, o = go(["check"])
    expect(rc == 0 and "v3.0 REFUSE" in o and mutations(api) == 0, "check is read-only; Unbound without v3 shard: REFUSE")
    rc, o = go(["gguf-upload", "--which", "prime", "--yes-owner-approved"])
    expect(rc == 2 and "no tag v1.0" in o, "Prime-GGUF cleanup refused without tag v1.0")
    rc, o = go(["freeze", "--yes-owner-approved"])
    expect(rc == 2 and mutations(api) == 0, "freeze refuses (and tags nothing) when it cannot vouch for a head")
    # the seeded Unbound shard plays the published v3 shard from here on (its sha prefix stands in for 88e78b01)
    C.V3_SHARD_SHA_PREFIX = api.repos[C.R.unbound].files[C.SHARD]["sha256"][:8]
    basalt_tag = api.repos[C.R.unbound_basalt].tagmap["v3.0"]
    go(["check"])
    rc, o = go(["freeze", "--yes-owner-approved"])
    tags_ok = all(C.PRIME_TAG_OLD in api.repos[r].tags for r in C.R.prime_family) and \
        all("v3.0" in api.repos[r].tags for r in (C.R.unbound, C.R.unbound_gguf))
    expect(rc == 0 and tags_ok and "FREEZE PASS" in o,
           "freeze creates v1.0 on Prime x3 and v3.0 where the head provably carries v3 (shard prefix, v3 GGUF)")
    before = {r: dict(api.repos[r].tagmap) for r in C.ALLOWED}
    n_tags = sum(c[0] == "create_tag" for c in api.calls)
    go(["check"])
    rc, o = go(["freeze", "--yes-owner-approved"])
    after = {r: dict(api.repos[r].tagmap) for r in C.ALLOWED}
    expect(rc == 0 and before == after and n_tags == sum(c[0] == "create_tag" for c in api.calls)
           and api.repos[C.R.unbound_basalt].tagmap["v3.0"] == basalt_tag, "freeze re-run never moves an existing tag")
    try:
        api.create_tag(C.R.prime, tag="v1.0", revision=api._sha(C.R.prime))
        expect(False, "fake hub refuses create_tag on an existing tag")
    except RuntimeError:
        expect(True, "fake hub refuses create_tag on an existing tag (409)")


def test_upload_main(go, api: C.FakeHub, w: dict) -> None:
    rc, o = go(["check"])
    expect("REPLACE model-00001" in o and "mtp.safetensors" not in o.split("[main_unbound]")[1].split("identical")[0],
           "check: shard replaced, identical files (mtp) skipped")
    a = G.parser().parse_args(["upload-main", "--which", "unbound", "--unbound-ckpt", str(w["ck_u"]),
                               "--package", str(w["pkg"])])
    stale = G.build_section("main_unbound", api, a)
    seed_file = C.fake_meta(write(w["tmp"] / "hubsrc" / "x.md", b"someone else"))
    api.repos[C.R.unbound].files["other.md"] = seed_file
    api.repos[C.R.unbound].commits += 1
    api.snapshot(C.R.unbound)
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            S.do_simple_upload(api, "main_unbound", stale, w["tmp"] / "scratch_plan.json", w["tmp"] / "rc_scratch", "x")
        expect(False, "commit with a stale parent_commit is refused")
    except RuntimeError:
        expect(True, "commit pins parent_commit: refused when main moved")
    rc, o = go(["upload-main", "--which", "unbound", "--yes-owner-approved"])
    expect(rc == 2 and "changed since `check`" in o, "step refuses when the hub changed after check")
    go(["check"])
    rc, o = go(["upload-main", "--which", "unbound", "--yes-owner-approved"])
    f = api.repos[C.R.unbound].files
    expect(rc == 0 and "MAIN_UNBOUND PASS" in o and f[C.SHARD]["sha256"] == C.local_meta(w["ck_u"] / C.SHARD)["sha256"]
           and "lora_v2.1/peft-r16/adapter_config.json" in f and "charts/hero_v3.png" in f and "charts/hero_v31.png" in f,
           "upload-main Unbound: shard + card + _v31 charts; older files kept")
    expect(f["README.md"]["sha256"] == C.local_meta(w["pkg"] / "dist/Inkling-2-Mini-Unbound/README.md")["sha256"],
           "the rendered card went up, not the checkpoint dir's README")
    go(["check"])
    rc, o = go(["lora-folder", "--yes-owner-approved"])
    f = api.repos[C.R.unbound].files
    expect(rc == 0 and "lora-v3.1/adapter_model.safetensors" in f and f["lora-v3-fix/adapter_config.json"]["size"] == 10,
           "lora-folder adds lora-v3.1/ and leaves lora-v3-fix/ alone")
    for argv in (["upload-main", "--which", "prime"], ["prime-lora"]):
        go(["check"])
        rc, o = go(argv + ["--yes-owner-approved"])
        expect(rc == 0 and "PASS" in o, f"{argv[0]} {argv[-1]} PASS")


def test_gguf(go, api: C.FakeHub, tmp: Path) -> None:
    v1 = dict(api.repos[C.R.unbound_gguf].files[C.V1_GGUF_OLD])
    go(["check"])
    rc, o = go(["gguf-upload", "--which", "unbound", "--yes-owner-approved"])
    f = api.repos[C.R.unbound_gguf].files
    ops = [c for c in api.calls if c[0] == "create_commit" and c[1] == C.R.unbound_gguf]
    one = any(any(x.startswith("CommitOperationCopy") for x in c[2]) and any(x.startswith("CommitOperationDelete") for x in c[2])
              for c in ops)
    expect(rc == 0 and "GGUF_UNBOUND PASS" in o and C.V1_GGUF_OLD not in f and f[C.V1_GGUF_NEW]["sha256"] == v1["sha256"]
           and one, "v1 rename: copy + delete in ONE commit, sha preserved, old path gone")
    sums = C.parse_sums(Path(f["SHA256SUMS"]["_src"]).read_text())
    expect(sums == {p: m["sha256"] for p, m in f.items() if p.endswith(".gguf")} and C.MMPROJ[1] in f,
           "Unbound-GGUF SHA256SUMS regenerated from hub metadata; missing mmproj uploaded")
    expect(sum(len(c[2]) == 1 and c[2][0].endswith(".gguf") for c in ops) >= 7, "one commit per large GGUF file")
    go(["check"])
    rc, o = go(["gguf-upload", "--which", "prime", "--yes-owner-approved"])
    f = api.repos[C.R.prime_gguf].files
    expect(rc == 0 and not any(C.PRIME_UNVERSIONED.fullmatch(p) for p in f) and all(m in f for m in C.MMPROJ)
           and sum(p.startswith(C.PRIME_GGUF_STEM) for p in f) == len(C.GGUF_TYPES_PRIME),
           "Prime-GGUF: unversioned v1.0 files removed; mmproj and versioned files kept")
    expect(all(p in api.repos[C.R.prime_gguf].history[api.repos[C.R.prime_gguf].tagmap["v1.0"]]
               for p in (f"Inkling-2-Mini-Prime-{t}.gguf" for t in C.GGUF_TYPES_PRIME)), "v1.0 files still reachable at tag v1.0")


def test_basalt_cards(go, api: C.FakeHub, tmp: Path, pkg: Path) -> None:
    pack_sha = C.local_meta(tmp / "basalt" / C.BASALT_FILE)["sha256"]
    write(tmp / "verify.log", f"PACK_SHA256 {pack_sha}\nRESULT: VERIFY FAIL\n".encode())
    go(["check"])
    rc, o = go(["basalt-upload", "--yes-owner-approved"])
    expect(rc == 2 and "VERIFY PASS" in o, "basalt refused without RESULT: VERIFY PASS")
    write(tmp / "verify.log", f"PACK_SHA256 {pack_sha}\nRESULT: VERIFY PASS\n".encode())
    go(["check"])
    rc, o = go(["basalt-upload", "--yes-owner-approved"])
    expect(rc == 0 and "BASALT PASS" in o, "basalt upload with a matching verify log")
    for bad in ("TBD", "Honed", "/Use" "rs/someone/x", "{{x}}", "DRAFT RENDER", "[MISSING"):
        expect(bool(C.card_lint(f"card {bad}")), f"card lint catches {bad!r}")
    card = pkg / "dist" / "Inkling-2-Mini-Prime" / "README.md"
    good = card.read_bytes()
    write(card, good + b"\nPrime was once called Honed.\n")
    go(["check"])
    rc, o = go(["card-refresh", "--yes-owner-approved"])
    expect(rc == 2 and "Honed" in o, "card-refresh refuses a card that fails the lint")
    write(card, good + b"\nOne more line of results.\n")
    go(["check"])
    rc, o = go(["card-refresh", "--yes-owner-approved"])
    expect(rc == 0 and "CARD nokeepai/Inkling-2-Mini-Prime PASS" in o and "UP TO DATE nokeepai/Inkling-2-Mini-Unbound" in o,
           "card-refresh updates only the changed card")


def test_verify_tag_rollback(go, api: C.FakeHub, tmp: Path) -> None:
    rc, o = go(["tag", "--yes-owner-approved"])
    expect(rc == 2 and "verify" in o, "tag refused before verify passed")
    size = api.repos[C.R.prime_lora].files["README.md"]["size"]
    with contextlib.redirect_stdout(io.StringIO()):
        bad = C.write_receipt(tmp / "rc", C.R.prime_lora, "zz_bad", {"README.md": {"size": size, "sha256": "0" * 64,
                                                                                  "blob_id": "0" * 40}})
    rc, o = go(["verify"])
    expect(rc == 1 and "git blob id differs: README.md" in o, "verify catches a sha mismatch against the receipt")
    rc, o = go(["tag", "--yes-owner-approved"])
    expect(rc == 2, "tag refused while verify is failing")
    bad.unlink()
    rc, o = go(["verify"])
    expect(rc == 0 and "VERIFY PASS" in o, "verify PASS on all six repos")
    rc, o = go(["tag", "--yes-owner-approved"])
    expect(rc == 0 and all(C.new_tag(r) in api.repos[r].tags for r in C.ALLOWED), "tags v3.1 / v1.1 created last")
    rc, o = go(["verify"])
    rc, o = go(["tag", "--yes-owner-approved"])
    expect(rc == 2 and "already exist" in o, "tag refuses when the tag exists (never moved)")
    rc, o = go(["rollback", "--step", "tag", "--yes-owner-approved"])
    expect(rc == 0 and not any(C.new_tag(r) in api.repos[r].tags for r in C.ALLOWED), "rollback tag deletes only created tags")
    rc, o = go(["rollback", "--step", "gguf-prime", "--yes-owner-approved"])
    f = api.repos[C.R.prime_gguf].files
    expect(rc == 0 and all(f"Inkling-2-Mini-Prime-{t}.gguf" in f for t in C.GGUF_TYPES_PRIME)
           and not any(p.startswith(C.PRIME_GGUF_STEM) for p in f), "rollback gguf-prime restores v1.0 files, removes v1.1")
    rc, o = go(["rollback", "--step", "freeze", "--yes-owner-approved"])
    expect(rc == 1 and all(C.PRIME_TAG_OLD in api.repos[r].tags for r in C.R.prime_family),
           "rollback freeze keeps a frozen tag once main has moved past it")


def test_audit(go, pkg: Path) -> None:
    rc, o = go(["audit-images"])
    expect(rc == 0 and "AUDIT PASS" in o, "image audit offline passes on good cards")
    card = pkg / "dist" / "Inkling-2-Mini-Prime-GGUF" / "README.md"
    write(card, card.read_bytes() + b"![x](https://huggingface.co/nokeepai/Inkling-2-Mini-Prime/resolve/main/charts/banner_v31.png)\n")
    rc, o = go(["audit-images"])
    expect(rc == 1 and "not in the Prime chart list" in o, "image audit catches a chart Prime will not carry")

    class Resp:
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False
    rc, o = go(["audit-images", "--online"], opener=lambda req: Resp())
    expect("HEAD 200" in o, "online audit path works with an injected opener (no network in the selftest)")


def main() -> int:
    os.environ["HF_TOKEN"] = SENTINEL
    tmp = Path(tempfile.mkdtemp(prefix="v31rel_selftest_"))
    C.C3.SHA_CACHE = tmp / "sha_cache.json"
    pkg = make_package(tmp)
    w = build_world(tmp)
    w.update(tmp=tmp, pkg=pkg)
    go = runner(tmp, w, pkg)
    api = w["api"]
    test_dry_and_gate(go, api, tmp)
    test_freeze(go, api)
    test_upload_main(go, api, w)
    test_gguf(go, api, tmp)
    test_basalt_cards(go, api, tmp, pkg)
    test_verify_tag_rollback(go, api, tmp)
    test_audit(go, pkg)
    blob = STATE["out"].getvalue() + "".join(p.read_text(errors="replace") for p in tmp.rglob("*.json"))
    expect(SENTINEL not in blob, "token sentinel absent from output, plan, applied log and receipts")
    print("SELFTEST_OK" if STATE["ok"] else "SELFTEST_FAIL")
    return 0 if STATE["ok"] else 1
