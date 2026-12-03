#!/bin/bash
#SBATCH --job-name=lat_eval_td
#SBATCH --partition=dev
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=28G
#SBATCH --gres=gpu:1
#SBATCH --output=/home/lucas.ocunha/tcc/logs/lateral/eval_td_full_%j.log
#SBATCH --error=/home/lucas.ocunha/tcc/logs/lateral/eval_td_full_%j.err

SHARD_IDX=${1:-0}
NUM_SHARDS=${2:-2}
GROUP_SIZE=${3:-12}
BATCH_SIZE=${4:-128}

mkdir -p /home/lucas.ocunha/tcc/logs/lateral

echo "=========================================================================="
echo "🔎 AVALIAÇÃO INTEGRAL TEST-HARD (181.947 imgs) — Shard $SHARD_IDX/$NUM_SHARDS"
echo "Data/Hora: $(date)"
echo "Node: $(hostname)"
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null || echo 'N/A')"
echo "=========================================================================="

cd /home/lucas.ocunha/tcc
source .venv/bin/activate

export TCC_DATA_ROOT="/home/lucas.ocunha/tcc/data"
export TCC_DATASET_ROOT="/media/ssd2/lucas.ocunha/datasets/phase1"
export TCC_MODELS_ROOT="/home/lucas.ocunha/tcc/models"
export HF_HOME="/media/ssd2/lucas.ocunha/.cache/huggingface"

python -u scripts/eval_lateral_test_hard_full.py \
    --shard-index "$SHARD_IDX" \
    --num-shards "$NUM_SHARDS" \
    --group-size "$GROUP_SIZE" \
    --batch-size "$BATCH_SIZE" \
    --num-workers 10
