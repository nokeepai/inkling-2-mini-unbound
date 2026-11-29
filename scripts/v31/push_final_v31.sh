#!/bin/bash
# From the Mac: upload what pod_final_v31.sh needs to an ink- pod (through scripts/ink_lium.sh only).
#
#   scripts/v31/push_final_v31.sh <ink-pod> <name>          # <name> as given to pull_adapter.sh
#   DRY_RUN=1 scripts/v31/push_final_v31.sh <ink-pod> <name>
#
# Uploads: scripts v3stack/merge_adapter.py (+ selftest_merge.py), v11b/lb_proxy.py, v31/pod_final_v31.sh,
# v31/shard_diff.py -> /srv/v31/scripts/...; the shipped add-on w18s60 -> /srv/v31/adapter_w18s60/; the candidate
# -> /srv/v31/adapter_<name>/; each adapter with a fresh SHA256SUMS that the pod checks (~2.9 GB in all).
set -u
cd "$(dirname "$0")/../.." || exit 1
POD="${1:?usage: push_final_v31.sh <ink-pod> <name>}"
NAME="${2:?usage: push_final_v31.sh <ink-pod> <name>}"
case "$POD" in ink-*) ;; *) echo "pod name must start with ink-"; exit 2 ;; esac
LAB="$HOME/.inkling-abl/tinker_lab"
L=scripts/ink_lium.sh
REF="$LAB/adapters/w18s60/deab96f0-da13-5ac5-a320-3226376dd1cd:train:0_weights_w18_full-step60"
NEW="$(dirname "$(find "$LAB/adapters/$NAME" -name adapter_model.safetensors 2>/dev/null | head -n 1)")"
[ -f "$NEW/adapter_model.safetensors" ] || { echo "no adapter for $NAME under $LAB/adapters/$NAME (run pull_adapter.sh)"; exit 1; }
x() { if [ "${DRY_RUN:-0}" = 1 ]; then printf '+'; printf ' %q' "$@"; echo; else "$@"; fi; }
TMP="$(mktemp -d)"; trap 'rm -rf "$TMP"' EXIT

x bash "$L" exec "$POD" "mkdir -p /srv/v31/scripts/v3stack /srv/v31/scripts/v11b /srv/v31/scripts/v31 \
/srv/v31/adapter_w18s60 /srv/v31/adapter_$NAME /root/logs" || exit 1
for f in v3stack/merge_adapter.py v3stack/selftest_merge.py v11b/lb_proxy.py v31/pod_final_v31.sh v31/shard_diff.py; do
  x bash "$L" scp "$POD" "scripts/$f" "/srv/v31/scripts/$f" || { echo "upload failed: $f"; exit 1; }
done
push_adapter() {   # $1 local dir, $2 remote dir name
  mkdir -p "$TMP/$2"
  (cd "$1" && shasum -a 256 adapter_config.json adapter_model.safetensors) > "$TMP/$2/SHA256SUMS"
  echo "$2: $(cut -c1-16 "$TMP/$2/SHA256SUMS" | tr '\n' ' ')"
  for f in adapter_config.json adapter_model.safetensors; do
    x bash "$L" scp "$POD" "$1/$f" "/srv/v31/$2/$f" || { echo "upload failed: $2/$f"; return 1; }
  done
  x bash "$L" scp "$POD" "$TMP/$2/SHA256SUMS" "/srv/v31/$2/SHA256SUMS"
}
push_adapter "$REF" adapter_w18s60 && push_adapter "$NEW" "adapter_$NAME" || exit 1
x bash "$L" exec "$POD" "cd /srv/v31 && for d in adapter_w18s60 adapter_$NAME; do (cd \$d && sha256sum -c --quiet SHA256SUMS && echo \$d ok); done"
echo "PUSHED $NAME to $POD; next: bash $L exec $POD 'nohup bash /srv/v31/scripts/v31/pod_final_v31.sh $NAME > /dev/null 2>&1 &'"
