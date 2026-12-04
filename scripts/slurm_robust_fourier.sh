#!/bin/bash -l
#SBATCH --job-name=Fourier-Robust
#SBATCH --partition=dev
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --output=logs/robust_fourier_%j.out
#SBATCH --error=logs/robust_fourier_%j.err

set -euo pipefail
cd /home/lucas.ocunha/tcc

FAMILY="${1:-dino}"
MODE="${2:-concat}"
SEED="${3:-42}"

echo "=============================================================================="
echo "🚀 INICIANDO TREINO ROBUSTO COM FOURIER (c/DA) VIA SLURM"
echo "Família: $FAMILY | Modo: $MODE | Semente: $SEED"
echo "Node: $(hostname) | Data: $(date)"
echo "CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES:-none}"
echo "=============================================================================="

mkdir -p logs

/home/lucas.ocunha/tcc/.venv/bin/python -u scripts/train_robust_fourier.py \
    --family "$FAMILY" \
    --fourier_mode "$MODE" \
    --seed "$SEED" \
    --epochs 15 \
    --batch_size 32 \
    --num_workers 4 \
    --device cuda:0

echo "=============================================================================="
echo "🎉 TREINO ROBUSTO FOURIER FINALIZADO COM SUCESSO!"
echo "=============================================================================="
