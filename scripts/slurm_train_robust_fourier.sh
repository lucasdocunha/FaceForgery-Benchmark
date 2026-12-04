#!/bin/bash
#SBATCH --job-name=train_fourier
#SBATCH --output=logs/train_fourier_%j.log
#SBATCH --error=logs/train_fourier_%j.err
#SBATCH --partition=dev
#SBATCH --gres=gpu:1
#SBATCH --mem=28G
#SBATCH --cpus-per-task=4

set -e
cd /home/lucas.ocunha/tcc

FAMILY=${1:-"dino"}
MODE=${2:-"concat"}
SEED=${3:-42}
EPOCHS=${4:-10}
BS=${5:-32}

echo "=========================================================================="
echo "🚀 SLURM TREINO ROBUSTO FOURIER: $FAMILY | Modo: $MODE | Seed: $SEED"
echo "Data/Hora: $(date)"
echo "Node: $(hostname)"
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader)"
echo "=========================================================================="

/home/lucas.ocunha/tcc/.venv/bin/python scripts/train_robust_fourier.py \
    --family "$FAMILY" \
    --fourier_mode "$MODE" \
    --seed "$SEED" \
    --epochs "$EPOCHS" \
    --batch_size "$BS" \
    --num_workers 4

echo "=========================================================================="
echo "✅ FINALIZADO COM SUCESSO: $FAMILY / $MODE / seed_$SEED"
echo "Data/Hora: $(date)"
echo "=========================================================================="
