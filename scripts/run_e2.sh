#!/usr/bin/env bash
# E2 — matched-resource conventional digital image baseline.
#
# Phase 1  train the receiver-side classifier on clean images, one per seed,
#          with the same backbone, data, split and schedule as the E1 arms.
# Phase 2  sweep channel-symbol budgets through JPEG + repetition coding + QPSK
#          + the same TDL-C channel, under two accountings:
#            scan  entropy-coded data only, receiver holds the tables (optimistic)
#            full  the complete self-contained JPEG file (realistic)
#          Reporting both forecloses the objection that the ~2.3 kbit of JPEG
#          headers is what makes conventional delivery look bad at low rates.
# Phase 3  aggregate to mean +- sd per (accounting, budget, SNR).
#
#   bash scripts/run_e2.sh
#   SEEDS="2026 2027" bash scripts/run_e2.sh
#
# Safe to re-run: finished work is skipped.
set -uo pipefail

PY="${PY:-python}"
ROOT="${ROOT:-runs/e2}"
PARALLEL="${PARALLEL:-2}"
SEEDS="${SEEDS:-$(seq 2026 2045)}"
CONFIG="${CONFIG:-configs/e2/E2_classifier.yaml}"
CHANNEL_CONFIG="${CHANNEL_CONFIG:-configs/e1/E1_A4_gate_csi.yaml}"
# TAG separates classifier variants (e.g. "_degaug") so the clean-trained and
# degradation-trained baselines keep independent checkpoints, caches and results.
TAG="${TAG:-}"

CLF_DIR="$ROOT/E2_classifier$TAG"
SWEEP_DIR="$ROOT/_sweep$TAG"
SUMMARY_DIR="$ROOT/_summary$TAG"
CACHE="$ROOT/_operating_points$TAG.json"

mkdir -p "$ROOT/_logs" "$SWEEP_DIR"
START=$(date +%s)

echo "============================================================"
echo " E2 — conventional digital image baseline"
echo " seeds    : $(echo $SEEDS | tr '\n' ' ')"
echo " parallel : $PARALLEL"
echo " started  : $(date '+%Y-%m-%d %H:%M:%S')"
echo "============================================================"

# ── Phase 1: train the clean-image classifiers ───────────────────────────────
echo ""
echo "--- Phase 1: classifier training ---"

train_one() {
    seed="$1"
    run_dir="$CLF_DIR/seed_$seed"
    if [ -f "$run_dir/test_metrics.json" ]; then
        echo "SKIP  classifier seed=$seed"
        return 0
    fi
    for attempt in 1 2 3; do
        rm -rf "$run_dir"
        if DETERMINISM_STRICT=1 "$PY" main_tomato.py --config "$CONFIG" \
                --seed "$seed" --run-dir "$run_dir" \
                > "$ROOT/_logs/train${TAG}_seed${seed}.log" 2>&1 && [ -f "$run_dir/test_metrics.json" ]; then
            echo "DONE  classifier seed=$seed   $(date '+%H:%M:%S')"
            return 0
        fi
        echo "RETRY classifier seed=$seed   attempt $attempt failed"
    done
    echo "FAIL  classifier seed=$seed   -> $ROOT/_logs/train_seed${seed}.log"
    return 1
}

running=0
for seed in $SEEDS; do
    train_one "$seed" &
    running=$((running + 1))
    if [ "$running" -ge "$PARALLEL" ]; then wait -n; running=$((running - 1)); fi
done
wait

# ── Phase 2: budget sweep ────────────────────────────────────────────────────
echo ""
echo "--- Phase 2: symbol-budget sweep ---"

# The first sweep selects the operating point per budget and writes the cache;
# every later sweep reuses it, so the configuration is a fixed design choice
# rather than something refitted to each seed.
first_seed=$(echo $SEEDS | awk '{print $1}')
for accounting in scan full; do
    out="$SWEEP_DIR/${accounting}_seed${first_seed}.csv"
    if [ ! -f "$out" ]; then
        echo "  selecting operating points ($accounting) on seed $first_seed"
        "$PY" scripts/run_e2_baseline.py \
            --classifier-ckpt "$CLF_DIR/seed_$first_seed/best.pt" \
            --config "$CONFIG" --channel-config "$CHANNEL_CONFIG" \
            --accounting "$accounting" --seed "$first_seed" \
            --config-cache "$CACHE" --out "$out" \
            > "$ROOT/_logs/sweep${TAG}_${accounting}_seed${first_seed}.log" 2>&1 \
            && echo "  DONE $accounting seed=$first_seed" \
            || echo "  FAIL $accounting seed=$first_seed"
    fi
done

sweep_one() {
    seed="$1"; accounting="$2"
    out="$SWEEP_DIR/${accounting}_seed${seed}.csv"
    ckpt="$CLF_DIR/seed_$seed/best.pt"
    [ -f "$out" ] && { echo "SKIP  sweep $accounting seed=$seed"; return 0; }
    [ -f "$ckpt" ] || { echo "SKIP  sweep $accounting seed=$seed (no classifier)"; return 0; }
    if "$PY" scripts/run_e2_baseline.py \
            --classifier-ckpt "$ckpt" --config "$CONFIG" --channel-config "$CHANNEL_CONFIG" \
            --accounting "$accounting" --seed "$seed" \
            --config-cache "$CACHE" --out "$out" \
            > "$ROOT/_logs/sweep${TAG}_${accounting}_seed${seed}.log" 2>&1; then
        echo "DONE  sweep $accounting seed=$seed   $(date '+%H:%M:%S')"
    else
        echo "FAIL  sweep $accounting seed=$seed"
    fi
}

running=0
for accounting in scan full; do
    for seed in $SEEDS; do
        [ "$seed" = "$first_seed" ] && continue
        sweep_one "$seed" "$accounting" &
        running=$((running + 1))
        if [ "$running" -ge "$PARALLEL" ]; then wait -n; running=$((running - 1)); fi
    done
done
wait

# ── Phase 3: aggregate ───────────────────────────────────────────────────────
echo ""
echo "--- Phase 3: aggregate ---"
"$PY" scripts/aggregate_e2.py --sweep-dir "$SWEEP_DIR" --out "$SUMMARY_DIR"

echo "============================================================"
echo " E2 finished in $(( ($(date +%s) - START) / 60 )) min"
echo "============================================================"
