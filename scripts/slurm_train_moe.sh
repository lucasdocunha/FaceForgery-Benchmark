#!/bin/bash
#SBATCH --job-name=moe_train
#SBATCH --partition=dev
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=28G
#SBATCH --gres=gpu:1
#SBATCH --output=/home/lucas.ocunha/tcc/logs/moe/moe_%j.log
#SBATCH --error=/home/lucas.ocunha/tcc/logs/moe/moe_%j.err

FAMILY=${1:-mobilenet}
NUM_EXPERTS=${2:-3}
SEED=${3:-42}
EPOCHS=${4:-10}
BATCH_SIZE=${5:-32}
ROUTING=${6:-soft}
TOP_K=${7:-2}

mkdir -p /home/lucas.ocunha/tcc/logs/moe

echo "=========================================================================="
echo "🚀 SLURM TREINO MoE MULTIDOMÍNIO: $FAMILY | Especialistas: $NUM_EXPERTS | Seed: $SEED"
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

python -u scripts/train_moe_multidomain.py \
    --family "$FAMILY" \
    --num_experts "$NUM_EXPERTS" \
    --seed "$SEED" \
    --epochs "$EPOCHS" \
    --batch_size "$BATCH_SIZE" \
    --routing_mode "$ROUTING" \
    --top_k "$TOP_K" \
    --num_workers 4
