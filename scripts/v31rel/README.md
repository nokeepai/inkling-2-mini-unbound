# v31rel: go-live of Unbound v3.1 and Prime v1.1, straight to the public repos

Unbound v3.1 = Unbound v2.1 + the updated Prime add-on (one rank-32 LoRA). Prime v1.1 = Original
(`thinkingmachines/Inkling-2-Mini`) + the same add-on. The owner decided on 2026-11-29 that there is no private
staging this time ("nothing needs to be private"), so every step writes to the existing public repos. These
safeguards take the place of staging:

- **Freeze first.** Tag `v3.0` must exist on the three Unbound repos and hold v3. Tag `v1.0` is created on the three
  Prime repos at their current heads. No step overwrites a repo whose freeze tag is missing, and no existing tag is
  ever moved.
- **Receipts before upload.** Local sha256 (plus git blob id for small files) goes to
  `~/.inkling-abl/v31rel_receipts/<repo>__<step>.json` before the first byte is sent.
- **Pinned parents.** Every commit pins `parent_commit`. The first one pins the head that `check` saw, and each
  later one pins the commit before it.
- **Read back.** After each commit the hub is re-read and every file is compared with the receipt: LFS sha256 for
  large files, git blob id for small ones.
- **Plan match.** Every mutating step recomputes its part of the plan and refuses unless it equals what `check`
  saved.
- **Dry runs.** `--dry-run` makes no network call at all and prints files, sizes and sha256.
- **Gate.** Every mutating step needs `--yes-owner-approved` and the file `~/.inkling-abl/v31_golive_approved`,
  which is new and separate from the v3 file. The owner creates it on each machine that runs a step.

| File | What it does |
|---|---|
| `golive_v31.py` | Entry point. Subcommands: `check freeze upload-main lora-folder prime-lora gguf-upload basalt-upload card-refresh verify tag audit-images rollback`, plus `--selftest` |
| `v31_plan.py` | Read-only plan builders. Also lists local files for the dry runs |
| `v31_steps.py` | The mutating steps, `verify`, the final tags and rollback |
| `v31rel_common.py` | v3.1 names, paths, gate, card lint, receipts, plan/applied log, `FakeHub`. Imports hashing and `remote_files` from `scripts/v3rel/v3rel_common.py` |
| `selftest_v31.py` | The offline selftest that `golive_v31.py --selftest` runs |
| `gh_manifest_v31.py` | Builds the GitHub manifest from `git status` minus the HOLD list, and audits it (local only) |
| `gh_publish_v31.py` | GitHub: `commit` adds ONE commit on top of `--expect-head`; `release` creates release `v3.1`. Has `--selftest` |

Reused as they are, through their arguments: `scripts/v3rel/basalt_v3.sh` and `scripts/v3rel/verify_basalt_v3.py`.

Python. On the Mac, `PY=~/.inkling-abl/tinker_lab/.venv/bin/python` (huggingface_hub 2.4.0). On a pod, `python3`
(check `python3 -c 'import huggingface_hub as h; print(h.__version__)'`). Every run prints the hub version.

Token. The token is never passed, read or printed. `HfApi()` finds it itself. On the Mac use
`export HF_TOKEN_PATH=~/.inkling-abl/hf_write_token`; on a pod use `HF_HOME`'s token file
(`test -s "$HF_HOME/token" && echo present`, never cat it). The selftests check with a sentinel that the token
never reaches output, plans, logs or receipts.

## Where each step runs

| Machine | Holds | Steps |
|---|---|---|
| Mac | package_v31 cards and charts, the adapter dir, receipts and the plan | freeze, lora-folder, prime-lora, card-refresh, verify, tag, audit-images, GitHub |
| Pod (weights) | merged checkpoints. Unbound: `/srv/v31/w/v31_<name>` (from `scripts/v31/pod_final_v31.sh`), or wherever the merge put them under `/srv/stack_w/...`. Prime v1.1 likewise | upload-main unbound, upload-main prime |
| Pod (GGUF/Basalt) | `/srv/gguf_v31/{unbound,prime}` (with the build's `SHA256SUMS` + `MANIFEST.tsv`), `/srv/basalt_v31/` | gguf-upload x2, basalt-upload |

On a pod, copy `scripts/v3rel/`, `scripts/v31rel/` and `package_v31/{dist,charts}` so that the layout stays
`<R>/scripts/v31rel`, `<R>/scripts/v3rel` and `<R>/package_v31`, for example with `R=/srv/v31` using the
`push_final_v31.sh` / `ink_lium.sh scp` pattern. The scripts then find `<R>/package_v31` by themselves (`--package`
overrides this). Afterwards, bring the pod's receipts back to the Mac before `verify`:
`~/.inkling-abl/v31rel_receipts/*.json`. A receipt is a small JSON file with sizes and hashes only.

## Go-live command order

Re-run `check` right before every step, on the machine that runs the step and with the same inputs. Each step
changes a head that the next step's plan pins. `check` merges only the sections it computed into the plan file, so
the Mac and the pod each keep their own plan.

```bash
G="$PY -I scripts/v31rel/golive_v31.py"          # pod: G="python3 -I /srv/v31/scripts/v31rel/golive_v31.py"
# 0. offline, Mac
$G --selftest | tail -1 ; $PY -I scripts/v31rel/gh_publish_v31.py --selftest | tail -1      # SELFTEST_OK x2
# owner, on each machine:  touch ~/.inkling-abl/v31_golive_approved

# 1. freeze (Mac)
$G check                                         # [freeze] lines: Unbound x3 EXISTS, Prime x3 CREATE; read them
$G freeze --dry-run ; $G freeze --yes-owner-approved          # FREEZE PASS; tag -> commit saved as frozen_tags in the plan

# 2. Unbound main (pod with weights)
$G check --unbound-ckpt CK_U ; $G upload-main --which unbound --unbound-ckpt CK_U --dry-run
$G upload-main --which unbound --unbound-ckpt CK_U --yes-owner-approved     # MAIN_UNBOUND PASS (ONE commit)
# 3. LoRA folder in Unbound (Mac)
$G check --adapter A ; $G lora-folder --adapter A --yes-owner-approved       # LORA_FOLDER PASS  (lora-v3.1/)
# 4. Prime main (pod with weights)
$G check --prime-ckpt CK_P ; $G upload-main --which prime --prime-ckpt CK_P --yes-owner-approved
# 5. Prime-LoRA (Mac)
$G check --adapter A ; $G prime-lora --adapter A --yes-owner-approved
# 6. Unbound-GGUF + v1 rename (GGUF pod)
$G check --unbound-gguf-dir /srv/gguf_v31/unbound
$G gguf-upload --which unbound --unbound-gguf-dir /srv/gguf_v31/unbound --yes-owner-approved   # GGUF_UNBOUND PASS
# 7. Prime-GGUF + removal of the unversioned v1.0 files (GGUF pod)
$G check --prime-gguf-dir /srv/gguf_v31/prime
$G gguf-upload --which prime --prime-gguf-dir /srv/gguf_v31/prime --yes-owner-approved          # GGUF_PRIME PASS
# 8. Basalt (pod)
$G check --basalt-pack /srv/basalt_v31/Inkling-2-Mini-Unbound-v3.1-NVFP4-q8.basalt --verify-log /srv/basalt_v31/basalt_verify.log
$G basalt-upload --basalt-pack ... --verify-log ... --yes-owner-approved                       # BASALT PASS
# 9. card refresh (Mac; README + charts only, identical files skipped)
$G check --cards ; $G card-refresh --yes-owner-approved [--repo nokeepai/Inkling-2-Mini-Prime ...]
# 10. verify (Mac, receipts from the pod copied in first). Read-only; records PASS + the heads it checked
$G verify                                        # VERIFY PASS
# 11. final tags LAST (refused unless verify passed on exactly the current heads, and refused if a tag exists)
$G tag --yes-owner-approved                      # v3.1 on Unbound x3, v1.1 on Prime x3
# 12. image audit: offline now; online (HEAD each URL) once everything is up
$G audit-images ; $G audit-images --online
# 13. GitHub commit (Mac). Get the head first: gh api repos/nokeepai/inkling-2-mini-unbound/git/ref/heads/main
$PY -I scripts/v31rel/gh_manifest_v31.py --out-tsv M.tsv --out-audit A.txt [--strict]
$PY -I scripts/v31rel/gh_publish_v31.py commit --manifest M.tsv --message "feat(v31): ..." --expect-head SHA --dry-run
$PY -I scripts/v31rel/gh_publish_v31.py commit --manifest M.tsv --message "..." --expect-head SHA --yes-owner-approved
# 14. GitHub release (body = package_v31/RELEASE_NOTES.md), at the new head printed by step 13
$PY -I scripts/v31rel/gh_publish_v31.py release --tag v3.1 --expect-head NEW_SHA --yes-owner-approved
```

What each step does and refuses:

- **freeze.** For Unbound, Unbound-GGUF and Unbound-Basalt, `v3.0` must already exist and hold v3: shard sha
  `88e78b01…`, a `Inkling-2-Mini-Unbound-v3-*.gguf`, or `Inkling-2-Mini-Unbound-v3-NVFP4-q8.basalt`. If the tag is
  missing, it is created at main's head only when that head holds v3. Prime x3 get `v1.0` at their heads. One REFUSE
  stops the whole step and nothing is tagged.
- **upload-main.** Uploads the 12 stock-layout files from the checkpoint (never its own README), the rendered card
  `package_v31/dist/<repo>/README.md` and the charts. Unbound gets all `charts/*_v31.{png,svg}`. Prime gets
  `banner_prime_v31 hero_v31 speed_v31 nothing_lost_prime_v31 indep_prime_v31 xver_v31 loops_prime_v31`; override with `--prime-chart`. Files
  byte-identical to main are skipped. Everything happens in ONE commit with no deletions. `lora_v2.1/`,
  `lora-v3-fix/`, `finetune*`, `abliteration/` and the `_v3` charts stay.
- **lora-folder.** Adds `lora-v3.1/` to Unbound (`--lora-folder` changes the name): the adapter, its config,
  `merge_adapter.py` and `package_v31/dist/Inkling-2-Mini-Unbound/lora-v3.1/README.md`.
- **prime-lora.** Uploads the adapter, its config, `scripts/v3stack/merge_adapter.py` and the Prime-LoRA card.
- **gguf-upload unbound.** Uploads `Inkling-2-Mini-Unbound-v3.1-<TYPE>.gguf` (6 types) and any mmproj file the hub
  lacks, one commit per file. A file already on the hub with the same sha256 is skipped, so a failed run resumes.
  Every file must match the build's `SHA256SUMS` and `MANIFEST.tsv`. Then ONE commit with a server-side copy and a
  delete renames `Inkling-2-Mini-Unbound-Q8_0.gguf` to `-v1-Q8_0.gguf`. The step refuses if the destination exists
  with a different sha, and afterwards checks that the new path has the old sha and the old path is gone. Last,
  `SHA256SUMS` and `MANIFEST.tsv` are regenerated from the hub's own LFS metadata for every `.gguf` on main and go
  up with the card in one commit. The step refuses if that list differs from what `check` predicted.
- **gguf-upload prime.** Refuses without tag `v1.0`. Uploads `Inkling-2-Mini-Prime-v1.1-<TYPE>.gguf` (7 types,
  BF16 included). Then ONE commit deletes the unversioned `Inkling-2-Mini-Prime-<TYPE>.gguf` files: only exact
  matches of that name pattern, and only where the bytes equal those at `v1.0`, where the files stay reachable.
  mmproj files and versioned files are never deleted. Then the sums and card, as above.
- **basalt-upload.** Needs `RESULT: VERIFY PASS` and a `PACK_SHA256 <sha>` line equal to the local pack's sha. The
  pack goes up first, then the card.
- **card-refresh.** Covers README (and charts on Unbound and Prime, plus the `lora-v3.1/` README) on the six repos.
  It is the port of `golive_card_update.py`. Card lint everywhere refuses `{{`, `TBD`, `DRAFT RENDER`, `[MISSING`,
  the word `Honed`, and home-directory or temp paths.
- **verify.** For every repo, each file in the receipts must be on main with the same sha256 or blob id, and paths a
  receipt marks absent must be gone. The main shard of Unbound and of Prime must equal its receipt. The GGUF
  `SHA256SUMS` must equal the hub metadata, with every `.gguf` listed. The frozen tags must still resolve to their
  recorded commits.
- **tag.** Runs only after `verify` passed on exactly the current heads. Refused if `v3.1` or `v1.1` already exists.
- **audit-images.** Reads every `.md` under `package_v31/dist`. An image URL must use `/resolve/`, point at
  Unbound or Prime `charts/`, and name a chart file that exists in `package_v31/charts` and that the repo gets.
  Prime gets only its list. Links to tags are listed for checking online. `--online` sends a HEAD to each URL. That
  is the owner's step after upload; the build agents never run it.

## Rollback (same gate; `--dry-run` prints from the applied log with no network)

| Step | Command | What it does |
|---|---|---|
| upload-main | `$G rollback --step main-unbound` / `main-prime --yes-owner-approved` | One commit. Every touched path goes back to the pre-step commit: LFS by server-side copy within the repo, small files re-added, new paths deleted |
| lora-folder | `--step lora-folder` | Deletes `lora-v3.1/` files (and restores any replaced path) |
| prime-lora | `--step prime-lora` | Restores the v1.0 adapter, config and card |
| gguf-upload | `--step gguf-unbound` / `gguf-prime` | Removes the v3.1/v1.1 files, restores the v1 name or the unversioned v1.0 files by copy, and restores the old card and sums |
| basalt-upload | `--step basalt` | Removes the v3.1 pack and restores the card |
| card-refresh | `--step card-refresh` | Restores the cards and charts it replaced |
| tag | `--step tag` | Deletes only the `v3.1`/`v1.1` tags this script created |
| freeze | `--step freeze` | Deletes a created freeze tag only while main is still at it. Once main has moved, the tag is the only handle on the old release and stays |

The applied log `~/.inkling-abl/v31_golive_plan.applied.json` is append-only. A resumed step adds an entry, and
rollback uses the earliest pre-step parent of each repo. Manual fallback: v3.0 stays reachable at tag `v3.0` and
Prime v1.0 at `v1.0`. To restore a path by hand, use a server-side `CommitOperationCopy(src_revision="v3.0")`.

## Hub API assumptions (not checked against the real hub; no network was used)

- **Rename.** `CommitOperationCopy` (same repo, `src_revision=<head>`) plus `CommitOperationDelete` in one
  `create_commit`. The 2.4.0 docstring says "you can combine a CommitOperationCopy and a CommitOperationDelete to
  rename an LFS file". It is unverified for Xet-backed files.
- **Tags.** `create_tag` on an existing tag raises HTTP 409 unless `exist_ok=True`. The scripts never pass
  `exist_ok`, and they check `list_repo_refs` before creating. Tags are resolved with
  `model_info(revision=tag).sha`, because an annotated tag's `target_commit` can be the tag object.
- **LFS sha256 on Xet files.** It is read from `model_info(files_metadata=True).siblings[].lfs.sha256`. When it is
  missing, the scripts FAIL ("no LFS sha256 on hub") and never assume a match.
- **Parent pins.** `create_commit(parent_commit=...)` fails if main moved. This is the documented behaviour, and
  every commit relies on it.

## Open decisions for the owner

- Basalt `SHA256SUMS`: `basalt-upload` does not rewrite it. `verify` checks the lines that exist and warns when the
  v3.1 pack is not listed.
- The format of the existing Unbound-GGUF `MANIFEST.tsv` header is unknown here. It is regenerated without a
  header, as `prime_gguf_manifest.py` did.
- GitHub: `package_v31/render.py` contains a home/temp-path lint regex that the publisher refuses. After review,
  pass `--allow-local-path package_v31/render.py`. Tinker checkpoint URIs in `scripts/tinker/launch_w4.sh` and
  `scripts/v31/*.sh` are listed by the audit for the owner to decide.
