#!/bin/bash
# Run on the laptop: every 5 minutes, copy each pod's deliver/ home and compare the data
# fingerprints of all models that have pulled. Usage: watch_pods.sh pods.txt
# pods.txt: one line per pod, "<seed> <host> <port>".
# Writes STATUS.txt (one line per pod) and FINGERPRINTS.txt here; exits when every pod's log
# says DONE. A fingerprint that differs from the first one seen is written to ALERT.txt at once.
set -uo pipefail
PODS=${1:?pods.txt}; HERE=${OUT_DIR:-$(pwd)}
while :; do
  all_done=1; : > "$HERE/STATUS.txt"
  while read -r SEED HOST PORT; do
    [ -z "$SEED" ] && continue
    mkdir -p "$HERE/$SEED"
    rsync -a --partial -e "ssh -p $PORT -i $HOME/.ssh/id_ed25519 -o ConnectTimeout=30" "root@$HOST:/workspace/deliver/" "$HERE/$SEED/" >/dev/null 2>&1 < /dev/null
    last=$(tail -1 "$HERE/$SEED/REALRUN_${SEED}.log" 2>/dev/null)
    echo "$SEED: $last" >> "$HERE/STATUS.txt"
    echo "$last" | grep -qE "Z DONE$" || all_done=0
  done < "$PODS"
  ls "$HERE"/*/*/DATA_FINGERPRINT.txt 2>/dev/null | while read -r f; do echo "$(basename "$(dirname "$f")"): $(cat "$f")"; done > "$HERE/FINGERPRINTS.txt"
  n=$(cut -d: -f2- "$HERE/FINGERPRINTS.txt" | sed 's/ file_sha256=.*//' | sort -u | grep -c .)
  if [ "$n" -gt 1 ]; then echo "$(date +%FT%T) DATA DIFFERS ACROSS MODELS:" >> "$HERE/ALERT.txt"; cat "$HERE/FINGERPRINTS.txt" >> "$HERE/ALERT.txt"; fi
  [ $all_done = 1 ] && { echo "all pods DONE"; exit 0; }
  [ "$n" -gt 1 ] && { echo "DATA DIFFERS ACROSS MODELS — see ALERT.txt"; exit 2; }
  sleep 300
done
