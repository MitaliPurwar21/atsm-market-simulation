#!/bin/bash
# Train the three teacher conditions on a laptop, one after another.
#
# Interrupted runs continue from their latest checkpoint when the script is
# started again; finished runs are skipped.
#
# Usage:
#   bash scripts/run_mac.sh
#   SEEDS="42 123 456" ITERATIONS=1000 bash scripts/run_mac.sh
set -euo pipefail
cd "$(dirname "$0")/.."

SEEDS="${SEEDS:-42}"
TEACHERS="${TEACHERS:-ppo none random}"
ITERATIONS="${ITERATIONS:-1000}"
CONFIG="${CONFIG:-configs/mac.yaml}"
export ATSM_SAVE_EVERY_N="${ATSM_SAVE_EVERY_N:-25}"
export PYTHONUNBUFFERED=1

# Keep macOS awake while training.
AWAKE=""
if command -v caffeinate > /dev/null; then
    AWAKE="caffeinate -i"
fi

mkdir -p logs
for seed in $SEEDS; do
    for teacher in $TEACHERS; do
        log="logs/mac-$teacher-seed$seed.log"
        echo "$(date '+%F %T')  teacher=$teacher seed=$seed  (log: $log)"
        $AWAKE python scripts/train.py \
            --config "$CONFIG" \
            --teacher "$teacher" \
            --seed "$seed" \
            --iterations "$ITERATIONS" \
            --device cpu \
            --resume auto >> "$log" 2>&1
    done
done
echo "$(date '+%F %T')  all runs finished"
