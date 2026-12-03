#!/bin/bash
#SBATCH --job-name=mb_lat
#SBATCH --partition=dev
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=28G
#SBATCH --gres=gpu:1
#SBATCH --output=/home/lucas.ocunha/tcc/logs/lateral/mb_%j.log
#SBATCH --error=/home/lucas.ocunha/tcc/logs/lateral/mb_%j.err

FAMILY=${1:-clip}
SEED=${2:-42}
EPOCHS=${3:-8}
BATCH_SIZE=${4:-64}
shift 4
BRANCHES=("$@")

mkdir -p /home/lucas.ocunha/tcc/logs/lateral

echo "=========================================================================="
echo "🚀 SLURM MULTI-BRANCH ZERO-CONV [$FAMILY RGB†] | Seed: $SEED | Branches: ${BRANCHES[*]}"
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

python -u scripts/train_multibranch_lateral.py \
    --family "$FAMILY" \
    --seed "$SEED" \
    --epochs "$EPOCHS" \
    --batch_size "$BATCH_SIZE" \
    --branches "${BRANCHES[@]}" \
    --num_workers 6
