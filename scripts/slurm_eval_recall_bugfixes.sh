#!/bin/bash
#SBATCH --job-name=recall_fix
#SBATCH --partition=dev
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=28G
#SBATCH --time=04:00:00
#SBATCH --output=logs/recall_fix_%j.log
#SBATCH --error=logs/recall_fix_%j.err

set -e
SHARD=${1:-0}
TOTAL_SHARDS=${2:-2}

export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export PYTHONUNBUFFERED=1

cd /home/lucas.ocunha/tcc
PY=/home/lucas.ocunha/tcc/.venv/bin/python

echo "=========================================================================="
echo "🚀 RECALL + BUGFIX SWEEP SHARD ${SHARD}/${TOTAL_SHARDS} | $(date)"
echo "Node: $(hostname) | GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader)"
echo "=========================================================================="

# Parte A: MFFI -> FF++ c23 (corrige CLIP FP16, Xception SRM/none e adiciona recall completo)
$PY scripts/evaluate_on_faceforensics.py \
    --crops_dir /media/ssd2/datasets/FaceForensics_crops \
    --test_csv data/ffpp/test.csv \
    --models_root /media/ssd2/lucas.ocunha/models-tcc \
    --batch_size 128 \
    --num_workers 4 \
    --shard "${SHARD}" \
    --total_shards "${TOTAL_SHARDS}" \
    --out_csv tables/benchmark_mffi_models_on_ffpp_test.csv \
    --out_md tables/benchmark_mffi_models_on_ffpp_test.md

# Parte B: FF++ trained cross-dataset (90) + Fourier Robust (43) + SSD2 Celeb-DF patch (46) + DF-40 trained (2)
$PY scripts/eval_recall_and_bugfixes_gpu.py \
    --shard "${SHARD}" \
    --total-shards "${TOTAL_SHARDS}" \
    --batch-size 128 \
    --num-workers 4

echo "=========================================================================="
echo "✅ SHARD ${SHARD}/${TOTAL_SHARDS} CONCLUÍDO COM SUCESSO | $(date)"
echo "=========================================================================="
