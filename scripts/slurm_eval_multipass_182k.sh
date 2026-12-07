#!/bin/bash
#SBATCH --job-name=multipass_182k
#SBATCH --partition=dev
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=28G
#SBATCH --time=04:00:00
#SBATCH --output=logs/multipass_182k_%j.log
#SBATCH --error=logs/multipass_182k_%j.err

set -e
SHARD=${1:-0}
TOTAL_SHARDS=${2:-2}

export OMP_NUM_THREADS=6
export MKL_NUM_THREADS=6
export PYTHONUNBUFFERED=1

cd /home/lucas.ocunha/tcc
/home/lucas.ocunha/tcc/.venv/bin/python scripts/eval_integral_multipass_gpu.py \
    --shard "${SHARD}" \
    --total-shards "${TOTAL_SHARDS}" \
    --batch-size 256 \
    --num-workers 6 \
    --group-size 8
