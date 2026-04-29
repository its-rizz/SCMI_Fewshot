#!/usr/bin/env bash
# Reproduce the Socrates / SCMI30-IITRPR / FloreView / Vision-35 sweeps.
# Run from the repository root.
set -euo pipefail

PYTHON=${PYTHON:-python}

mkdir -p logs

run() {
    local cfg=$1
    local tag=$2
    shift 2
    local log="logs/${tag}_$(date +%Y%m%d_%H%M%S).log"
    echo "[$(date '+%F %T')] Launching ${tag} (config=${cfg}) -> ${log}"
    "${PYTHON}" train.py --config "${cfg}" "$@" 2>&1 | tee "${log}"
}

# Socrates — 10 imgs/class, full K-shot sweep
run configs/socrates.yaml socrates_10img

# SCMI30-IITRPR — 15 imgs/class, full K-shot sweep
run configs/scmi30_iitrpr.yaml scmi30_iitrpr_15img

# FloreView — 15 imgs/class, full K-shot sweep
run configs/floreview.yaml floreview_15img

# Vision-35 — 10 / 15 / 20 imgs/class, full K-shot sweep each
for budget in 10 15 20; do
    run configs/vision35.yaml "vision35_${budget}img" \
        --override max_train_images_per_class="${budget}" \
        --override output_root="./runs/vision35_${budget}img"
done

echo "[$(date '+%F %T')] All sweeps done."
