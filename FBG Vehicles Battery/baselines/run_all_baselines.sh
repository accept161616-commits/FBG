#!/bin/bash
# Re-run all baseline training then evaluate.
# Usage: nohup bash baselines/run_all_baselines.sh > logs/baselines.log 2>&1 &

cd /root/dynoptic
export PATH="/opt/miniconda3/bin:/usr/bin:/bin:$PATH"
set -e

LOG_DIR="logs"
mkdir -p "$LOG_DIR"

TIMESTAMP=$(date +%Y%m%d-%H%M%S)
echo "[$(date)] === Baseline Training Start ==="
echo "Using GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1)"

# Auto-detect latest data dir
DATA_PATH=$(ls -dt /root/dynoptic/data/trained_data-* 2>/dev/null | head -1)
echo "Data: $DATA_PATH"

CKPT_DIR="/root/dynoptic/checkpoints"
EPOCHS=30

for MODEL in BiLSTM Transformer PINN-MLP TCN; do
    echo ""
    echo "[$(date)] Training $MODEL ..."
    python3 baselines/train_baseline.py \
        --model "$MODEL" \
        --epochs "$EPOCHS" \
        --batch_size 256 \
        --num_workers 8 \
        --data "$DATA_PATH" \
        --ckpt_dir "$CKPT_DIR" \
        2>&1 | tee "$LOG_DIR/baseline_${MODEL}.log"
    echo "[$(date)] $MODEL done."
done

echo ""
echo "[$(date)] === Running evaluate_all.py ==="
python3 baselines/evaluate_all.py 2>&1 | tee "$LOG_DIR/comparison_results.log"

echo ""
echo "[$(date)] === ALL DONE ==="
echo "Results: $CKPT_DIR/comparison_results.json"
