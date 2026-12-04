#!/bin/bash
#SBATCH --job-name=eval_missing
#SBATCH --partition=dev
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=28G
#SBATCH --time=04:00:00
#SBATCH --output=logs/eval_missing_%j.log
#SBATCH --error=logs/eval_missing_%j.err

SHARD=${1:-0}
TOTAL_SHARDS=${2:-2}
EXTRA_FLAGS=${3:-""}

export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export PYTHONUNBUFFERED=1

source /home/lucas.ocunha/tcc/.venv/bin/activate
cd /home/lucas.ocunha/tcc

echo "=========================================================================="
echo "🚀 INICIANDO AVALIAÇÃO MISSING SHARD ${SHARD}/${TOTAL_SHARDS}"
echo "Node: $(hostname)"
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader)"
echo "Extra Flags: ${EXTRA_FLAGS}"
echo "Data/Hora: $(date)"
echo "=========================================================================="

python scripts/eval_missing_cross_dataset.py \
    --shard "${SHARD}" \
    --total-shards "${TOTAL_SHARDS}" \
    --batch-size 64 \
    --num-workers 4 \
    --device cuda \
    ${EXTRA_FLAGS}

echo "=========================================================================="
echo "✅ SHARD ${SHARD} FINALIZADO COM SUCESSO: $(date)"
echo "=========================================================================="
