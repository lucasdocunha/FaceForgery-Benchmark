#!/bin/bash
#SBATCH --job-name=eval_ffpp
#SBATCH --output=logs/eval_ffpp_%j.log
#SBATCH --error=logs/eval_ffpp_%j.err
#SBATCH --partition=dev
#SBATCH --gres=gpu:1
#SBATCH --mem=28G
#SBATCH --cpus-per-task=4

set -e
cd /home/lucas.ocunha/tcc

echo "=========================================================================="
echo "🚀 INICIANDO AVALIAÇÃO DOS MODELOS MFFI NO FACEFORENSICS++ c23 TEST SPLIT"
echo "Data/Hora: $(date)"
echo "Node: $(hostname)"
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader)"
echo "=========================================================================="

/home/lucas.ocunha/tcc/.venv/bin/python scripts/evaluate_on_faceforensics.py \
    --crops_dir /media/ssd2/datasets/FaceForensics_crops \
    --test_csv data/ffpp/test.csv \
    --models_root /media/ssd2/lucas.ocunha/models-tcc \
    --batch_size 64 \
    --num_workers 4 \
    --out_csv tables/benchmark_mffi_models_on_ffpp_test.csv \
    --out_md tables/benchmark_mffi_models_on_ffpp_test.md

echo "=========================================================================="
echo "✅ AVALIAÇÃO CONCLUÍDA COM SUCESSO!"
echo "Data/Hora: $(date)"
echo "=========================================================================="
