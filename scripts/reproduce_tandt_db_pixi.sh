#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

DATA_ROOT="${DATA_ROOT:-data/tandt_db}"
OUTPUT_ROOT="${OUTPUT_ROOT:-output/pixi_tandt_db_30000}"
ITERATIONS="${ITERATIONS:-30000}"
LOG_DIR="$OUTPUT_ROOT/logs"
mkdir -p "$LOG_DIR"

run_scene() {
    local name="$1"
    local source="$2"
    local gpu="$3"
    local model="$OUTPUT_ROOT/$name"
    local log="$LOG_DIR/train_${name}.log"

    echo "[$(date -Is)] train $name on GPU $gpu"
    CUDA_VISIBLE_DEVICES="$gpu" python train.py \
        -s "$source" \
        -m "$model" \
        --eval \
        --disable_viewer \
        --test_iterations -1 \
        --iterations "$ITERATIONS" \
        --save_iterations 7000 "$ITERATIONS" \
        --checkpoint_iterations "$ITERATIONS" \
        2>&1 | tee "$log"
}

render_scene() {
    local name="$1"
    local model="$OUTPUT_ROOT/$name"
    local log="$LOG_DIR/render_${name}.log"

    echo "[$(date -Is)] render $name"
    CUDA_VISIBLE_DEVICES=0 python render.py \
        -m "$model" \
        --skip_train \
        --quiet \
        2>&1 | tee "$log"
}

run_scene truck "$DATA_ROOT/tandt/truck" 0 &
pid_truck=$!
run_scene train "$DATA_ROOT/tandt/train" 1 &
pid_train=$!
wait "$pid_truck"
wait "$pid_train"

run_scene drjohnson "$DATA_ROOT/db/drjohnson" 0 &
pid_drjohnson=$!
run_scene playroom "$DATA_ROOT/db/playroom" 1 &
pid_playroom=$!
wait "$pid_drjohnson"
wait "$pid_playroom"

render_scene truck
render_scene train
render_scene drjohnson
render_scene playroom

CUDA_VISIBLE_DEVICES=0 python metrics.py -m \
    "$OUTPUT_ROOT/truck" \
    "$OUTPUT_ROOT/train" \
    "$OUTPUT_ROOT/drjohnson" \
    "$OUTPUT_ROOT/playroom" \
    2>&1 | tee "$LOG_DIR/metrics.log"

echo "[$(date -Is)] complete: $OUTPUT_ROOT"
