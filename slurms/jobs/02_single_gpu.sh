#!/bin/bash
# ==============================================================================
# 02_single_gpu.sh — Template SLURM para 1 GPU com Checkpoint Seguro & Requeue
#
# Como submeter:
#   mkdir -p logs/slurm_examples
#   sbatch slurms/jobs/02_single_gpu.sh
#
# Pontos-chave:
#   1. Pede 1 GPU (--gres=gpu:1) + 6 CPUs p/ DataLoader + 28 GB RAM.
#   2. NÃO sobrescreva CUDA_VISIBLE_DEVICES: o SLURM já isola a GPU alocada.
#   3. --signal=B:USR1@120 envia SIGUSR1 ao bash 2 min antes do limite --time;
#      o trap repassa o sinal ao Python, que salva `last.ckpt` atomicamente e encerra.
#   4. Ao ressubmeter (ou via --requeue), o script detecta `last.ckpt` e retoma!
# ==============================================================================

#SBATCH --job-name=ex_single_gpu_pt
#SBATCH --partition=dev
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=28G
#SBATCH --gres=gpu:1
#SBATCH --time=06:00:00
#SBATCH --signal=B:USR1@120
#SBATCH --requeue
#SBATCH --output=logs/slurm_examples/%x_%j.out
#SBATCH --error=logs/slurm_examples/%x_%j.err

set -euo pipefail

mkdir -p logs/slurm_examples checkpoints/ex_single_gpu_pt

cd "${SLURM_SUBMIT_DIR:-$PWD}"
if [ -f ".venv/bin/activate" ]; then
    source .venv/bin/activate
fi

# --- Variáveis de ambiente recomendadas ---
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4
export HF_HOME="${HF_HOME:-/media/ssd2/lucas.ocunha/.cache/huggingface}"
export TORCH_HOME="${TORCH_HOME:-/tmp/torch_cache_${USER}}"

echo "========================================================================"
echo "Job GPU iniciado: ${SLURM_JOB_NAME:-local} (ID=${SLURM_JOB_ID:-local})"
echo "Nó: $(hostname) | CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-N/A}"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader 2>/dev/null || true
echo "Data: $(date)"
echo "========================================================================"

# --- Forwarding de sinais para checkpoint de emergência ---
CHILD_PID=""
handle_signal() {
    local sig="$1"
    echo "[SLURM WRAPPER] Sinal $sig recebido em $(date) — avisando Python (PID $CHILD_PID)..." >&2
    if [ -n "$CHILD_PID" ] && kill -0 "$CHILD_PID" 2>/dev/null; then
        kill -s "$sig" "$CHILD_PID"
        wait "$CHILD_PID" || true
    fi
    exit 0
}
trap 'handle_signal USR1' USR1
trap 'handle_signal TERM' TERM

# --- Execução (auto-resume automático se checkpoints/ex_single_gpu_pt/last.ckpt existir) ---
python -u slurms/examples/pytorch_ddp_checkpoint.py \
    --epochs 10 \
    --batch-size 64 \
    --num-workers 4 \
    --ckpt-dir checkpoints/ex_single_gpu_pt &
CHILD_PID=$!
wait "$CHILD_PID"

echo "Job Single-GPU finalizado com sucesso em $(date)."
