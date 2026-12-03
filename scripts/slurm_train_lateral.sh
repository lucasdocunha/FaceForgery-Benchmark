#!/bin/bash
#SBATCH --job-name=lat_train
#SBATCH --partition=dev
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=28G
#SBATCH --gres=gpu:1
#SBATCH --output=/home/lucas.ocunha/tcc/logs/lateral/lat_%j.log
#SBATCH --error=/home/lucas.ocunha/tcc/logs/lateral/lat_%j.err

FUSION_MODE=${1:-zero_conv}
AUX_MODE=${2:-fourier_all_srm}
SEED=${3:-42}
EPOCHS=${4:-8}
BATCH_SIZE=${5:-64}
AUX_LR=${6:-0.0005}
HEAD_LR=${7:-0.0001}
FAMILY=${8:-dino}
BASE_MODE=${9:-rgb}

mkdir -p /home/lucas.ocunha/tcc/logs/lateral

echo "=========================================================================="
echo "🚀 SLURM FUSÃO LATERAL [$FAMILY base=$BASE_MODE]: $FUSION_MODE | Aux: $AUX_MODE | Seed: $SEED"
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

python -u scripts/train_lateral_fusion.py \
    --family "$FAMILY" \
    --base_mode "$BASE_MODE" \
    --fusion_mode "$FUSION_MODE" \
    --aux_mode "$AUX_MODE" \
    --seed "$SEED" \
    --epochs "$EPOCHS" \
    --batch_size "$BATCH_SIZE" \
    --aux_lr "$AUX_LR" \
    --head_lr "$HEAD_LR" \
    --num_workers 6
