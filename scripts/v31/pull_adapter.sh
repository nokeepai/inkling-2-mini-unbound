#!/bin/bash
# Download one Tinker TRAINING checkpoint as a PEFT adapter, the way w18s60 was downloaded (scratchpad dl_only.sh /
# dl_adapter.sh: `tinker checkpoint download <tinker://.../weights/...> --output .`, which exports the trainer state
# "as external weights" and saves adapter_config.json + adapter_model.safetensors), then print sha256 and check that
# tensor names, dtypes, shapes and the LoRA config match the shipped add-on (w18s60) exactly.
#
#   scripts/v31/pull_adapter.sh tinker://33dea400-46e4-55c2-9e35-bb613e09ed80:train:0/weights/w31b-step10 w31b_s10
#
# Output: ~/.inkling-abl/tinker_lab/adapters/<name>/<checkpoint dir>/ (+ SHA256SUMS there), log
# ~/.inkling-abl/tinker_lab/logs/dl_<name>.out. Re-running skips a finished download (FORCE=1 downloads again).
# DRY_RUN=1: no network; prints the download command and runs the offline check on w18s60 against itself.
# The Tinker key is read from its file into the child's environment only; it is never printed.
set -u
cd "$(dirname "$0")/../.." || exit 1
TPATH="${1:?usage: pull_adapter.sh <tinker://.../weights/...> <name>}"
NAME="${2:?usage: pull_adapter.sh <tinker://.../weights/...> <name>}"
LAB="$HOME/.inkling-abl/tinker_lab"
REF="$LAB/adapters/w18s60/deab96f0-da13-5ac5-a320-3226376dd1cd:train:0_weights_w18_full-step60"
D="$LAB/adapters/$NAME"
PY=${PY:-python3}

case "$TPATH" in
  tinker://*/weights/*) ;;
  tinker://*/sampler_weights/*) echo "that is a sampler path; pass the training checkpoint (.../weights/...)"; exit 2 ;;
  *) echo "not a tinker://.../weights/... path: $TPATH"; exit 2 ;;
esac
case "$NAME" in *[!A-Za-z0-9_.-]*|"") echo "name must be [A-Za-z0-9_.-]: $NAME"; exit 2 ;; esac
[ -f "$REF/adapter_model.safetensors" ] || { echo "reference adapter missing: $REF"; exit 1; }

if [ "${DRY_RUN:-0}" = 1 ]; then
  echo "+ mkdir -p $D"
  echo "+ (cd $D && TINKER_API_KEY=<from ~/.inkling-abl/tinker_key> $LAB/.venv/bin/tinker checkpoint download $TPATH --output .) > $LAB/logs/dl_$NAME.out"
  echo "+ $PY -I scripts/v31/adapter_check.py <downloaded dir> $REF"
  echo "dry run: offline check of the reference against itself:"
  "$PY" -I scripts/v31/adapter_check.py "$REF" "$REF" | tail -n 4
  exit 0
fi

mkdir -p "$D" "$LAB/logs"
have() { find "$D" -name adapter_model.safetensors -size +1000000k 2>/dev/null | head -n 1; }
if [ -z "$(have)" ] || [ "${FORCE:-0}" = 1 ]; then
  rm -rf "${D:?}"/*
  echo "downloading $TPATH -> $D (Tinker exports the trainer state first; a few minutes)"
  ( cd "$D" && TINKER_API_KEY="$(cat "$HOME/.inkling-abl/tinker_key")" "$LAB/.venv/bin/tinker" checkpoint download "$TPATH" \
      --output . ) > "$LAB/logs/dl_$NAME.out" 2>&1 \
    || { echo "DOWNLOAD_FAILED $NAME"; tail -n 3 "$LAB/logs/dl_$NAME.out" | cut -c1-200; exit 1; }
fi
F="$(have)"
[ -n "$F" ] || { echo "no adapter_model.safetensors over 1 GB under $D (see $LAB/logs/dl_$NAME.out)"; exit 1; }
A="$(dirname "$F")"
echo "adapter dir: $A ($(du -sh "$A" | cut -f1))"
(cd "$A" && shasum -a 256 adapter_config.json adapter_model.safetensors > SHA256SUMS)
"$PY" -I scripts/v31/adapter_check.py "$A" "$REF" || { echo "PULL_FAILED $NAME: layout differs from w18s60"; exit 1; }
echo "PULLED $NAME $A"
