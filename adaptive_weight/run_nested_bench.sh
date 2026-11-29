#!/usr/bin/env bash
# Nested (MatGPTQ) pre-fusion L-sweep: 5 policies, two GPU lanes, then summary.
#   lane cuda:0: fixed4 -> fixed8 -> fixed3
#   lane cuda:1: adaptive843 -> adaptive842
#
#   nohup ./adaptive_weight/run_nested_bench.sh [--out-dir DIR] [--log-dir DIR] [-- extra bench args] > driver.log 2>&1 &
set -uo pipefail

PKG="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$PKG/.." && pwd)"
cd "$ROOT"

PY="${PY:-/home/r97002way/venvs/llm/bin/python}"
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
OUT_DIR="$ROOT/results/${STAMP}"
LOG_DIR="$ROOT/results/${STAMP}"
LANE0=(fixed4 fixed8 fixed3)
LANE1=(adaptive843 adaptive842)
EXTRA=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --out-dir) OUT_DIR="$2"; shift 2 ;;
    --log-dir) LOG_DIR="$2"; shift 2 ;;
    --) shift; EXTRA+=("$@"); break ;;
    *) EXTRA+=("$1"); shift ;;
  esac
done
mkdir -p "$OUT_DIR" "$LOG_DIR"
echo "[nested] out=$OUT_DIR logs=$LOG_DIR start=$(date -Is)"

run_lane() {
  local dev="$1"; shift
  for pol in "$@"; do
    echo "[nested] $(date -Is) start $pol on $dev"
    "$PY" -u "$PKG/nested_bench.py" --policy "$pol" --device "$dev" --out-dir "$OUT_DIR" "${EXTRA[@]}" \
      > "$LOG_DIR/bench_${pol}.log" 2>&1
    local rc=$?
    echo "[nested] $(date -Is) done $pol rc=$rc"
  done
}

run_lane cuda:0 "${LANE0[@]}" &
P0=$!
run_lane cuda:1 "${LANE1[@]}" &
P1=$!
echo "[nested] lane pids: cuda:0=$P0 cuda:1=$P1"
wait "$P0" "$P1"

"$PY" -u "$PKG/nested_bench.py" --summarize "$OUT_DIR"
echo "[nested] all done $(date -Is) out=$OUT_DIR"
