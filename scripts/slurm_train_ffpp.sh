#!/bin/bash
#SBATCH --job-name=train_ffpp
#SBATCH --output=logs/train_ffpp_%j.log
#SBATCH --error=logs/train_ffpp_%j.err
#SBATCH --partition=dev
#SBATCH --gres=gpu:1
#SBATCH --mem=28G
#SBATCH --cpus-per-task=4

set -e
cd /home/lucas.ocunha/tcc

FAMILY=${1:-"xception"}
MODE=${2:-"none"}
SEED=${3:-42}
EPOCHS=${4:-10}
BS=${5:-32}

echo "=========================================================================="
echo "🚀 SLURM TREINO NO FACEFORENSICS++ c23: $FAMILY | Modo: $MODE | Seed: $SEED"
echo "Data/Hora: $(date)"
echo "Node: $(hostname)"
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader)"
echo "=========================================================================="

/home/lucas.ocunha/tcc/.venv/bin/python scripts/train_ffpp_model.py \
    --family "$FAMILY" \
    --mode "$MODE" \
    --seed "$SEED" \
    --epochs "$EPOCHS" \
    --batch_size "$BS" \
    --num_workers 4

echo "=========================================================================="
echo "✅ FINALIZADO COM SUCESSO: $FAMILY / $MODE / seed_$SEED no FF++"
echo "Data/Hora: $(date)"
echo "=========================================================================="
