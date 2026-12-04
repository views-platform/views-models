#!/bin/bash
# #729 REAL RUN, one pod = one seed pair: <seed>_counter, then <seed>_ranker, 300 lessons each,
# calibration, with the UNMODIFIED pod_run_model.sh (train -> artifact -> evaluate -> collapse ->
# draws archive). Usage: realrun_driver.sh <seed>   (seed: calm | keen | mellow | nimble | quiet)
#
# What this adds around the runner, and nothing else:
#   1. views-hydranet must be EXACTLY $WANT in the runner's venv. PyPI can serve a stale index
#      for minutes after a release; on a mismatch the runner is killed before training, the venv
#      removed, uv's cache cleaned, and the model retried (up to 5 times).
#   2. the pulled data is fingerprinted (data_fingerprint.py) as soon as it lands, into
#      deliver/<model>/DATA_FINGERPRINT.txt, so the operator can compare all ten pulls.
#   3. after the runner: the gate at h=1/h=36 (slice_gate_posterior.py), the step-1 body and gate
#      values with the matching truth (extract_step1.py), and trajectory.csv are put in
#      deliver/<model>/, which is all the operator rsyncs.
set -uo pipefail
SEED="${1:?usage: realrun_driver.sh <seed>}"
WANT=0.1.16; ROOT=/workspace; REPO=$ROOT/views-models; VENV=$ROOT/venv
D=$ROOT/deliver/REALRUN_${SEED}.log; mkdir -p "$ROOT/deliver"
log(){ echo "$(date -u +%FT%TZ) $*" >> "$D"; }
log "seed $SEED; repo at $(git -C "$REPO" log -1 --format=%h); nproc $(nproc); zstd $(command -v zstd)"
for M in "${SEED}_counter" "${SEED}_ranker"; do
  OUT=$ROOT/deliver/$M
  for attempt in 1 2 3 4 5; do
    setsid bash "$REPO/tools/podrun/pod_run_model.sh" "$M" &
    RPID=$!; log "$M attempt $attempt: runner pgid $RPID"
    v=""
    for i in $(seq 1 120); do
      v=$("$VENV/bin/python" -c 'import importlib.metadata as m; print(m.version("views-hydranet"))' 2>/dev/null) && [ -n "$v" ] && break
      kill -0 $RPID 2>/dev/null || break; sleep 10
    done
    log "$M attempt $attempt: views-hydranet $v"
    [ "$v" = "$WANT" ] && break
    kill -- -$RPID 2>/dev/null; wait $RPID 2>/dev/null
    rm -rf "$VENV"; uv cache clean views-hydranet >/dev/null 2>&1
    [ $attempt = 5 ] && { log "$M GIVING UP: never got $WANT"; continue 2; }
    log "$M wrong version, retrying in 180 s"; sleep 180
  done
  RAW=$REPO/models/$M/data/raw/calibration_datafactory_df.parquet; fp=0
  while kill -0 $RPID 2>/dev/null; do
    if [ $fp = 0 ] && [ -s "$RAW.provenance.json" ]; then
      "$VENV/bin/python" "$ROOT/data_fingerprint.py" "$REPO/models/$M" > "$OUT/DATA_FINGERPRINT.txt" 2>&1
      log "$M data: $(cat "$OUT/DATA_FINGERPRINT.txt")"; fp=1
    fi
    sleep 30
  done
  wait $RPID; log "$M runner exit $?; STATUS=$(cat "$OUT/STATUS" 2>/dev/null)"
  "$VENV/bin/python" "$REPO/tools/podrun/slice_gate_posterior.py" "$M" > "$OUT/gate_slice.log" 2>&1 && log "$M gate sliced" || log "$M gate slice FAILED (see gate_slice.log)"
  "$VENV/bin/python" "$ROOT/extract_step1.py" "$REPO/models/$M" "$OUT/step1" > "$OUT/extract.log" 2>&1 \
    && (cd "$OUT/step1" && sha256sum step1_*.parquet > step1.sha256) && log "$M step-1 extracted" || log "$M step-1 extraction FAILED (see extract.log)"
  cp "$REPO/models/$M/data/generated/trajectory.csv" "$OUT/" 2>/dev/null && log "$M trajectory copied" || log "$M NO trajectory.csv"
done
log DONE
