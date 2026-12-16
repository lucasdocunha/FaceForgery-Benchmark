#!/bin/bash
# ==============================================================================
# 04_job_array_seeds.sh — Template SLURM de Job Array (5 seeds em paralelo)
#
# Como submeter:
#   mkdir -p logs/slurm_examples
#   sbatch slurms/jobs/04_job_array_seeds.sh
#
# O que faz `--array=0-4%2`:
#   - Cria 5 tarefas (SLURM_ARRAY_TASK_ID = 0, 1, 2, 3, 4), uma por seed canônica.
#   - `%2` limita a no máximo 2 tarefas simultâneas (ideal p/ 2 GPUs sem monopolizar).
#   - Logs individuais por tarefa: `%x_%A_%a.out` e `.err` (%A=Array Job ID, %a=Task ID).
#   - Cada seed salva em seu próprio diretório (`seed_${SEED}`) -> zero conflito!
# ==============================================================================

#SBATCH --job-name=ex_array_5seeds
#SBATCH --partition=dev
#SBATCH --array=0-4%2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=28G
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --signal=B:USR1@120
#SBATCH --requeue
#SBATCH --output=logs/slurm_examples/%x_%A_%a.out
#SBATCH --error=logs/slurm_examples/%x_%A_%a.err

set -euo pipefail

SEEDS=(42 123 2024 7 2025)
IDX="${SLURM_ARRAY_TASK_ID:-0}"
SEED="${SEEDS[$IDX]}"

CKPT_DIR="checkpoints/ex_array_5seeds/seed_${SEED}"
mkdir -p logs/slurm_examples "$CKPT_DIR"

cd "${SLURM_SUBMIT_DIR:-$PWD}"
if [ -f ".venv/bin/activate" ]; then
    source .venv/bin/activate
fi

export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4

echo "========================================================================"
echo "Job Array Task ${IDX}/4 | Seed=${SEED} | ArrayID=${SLURM_ARRAY_JOB_ID:-local}"
echo "Nó: $(hostname) | GPU: ${CUDA_VISIBLE_DEVICES:-N/A} | Data: $(date)"
echo "========================================================================"

CHILD_PID=""
handle_signal() {
    local sig="$1"
    echo "[ARRAY SEED=${SEED}] Sinal $sig recebido — salvando checkpoint..." >&2
    if [ -n "$CHILD_PID" ] && kill -0 "$CHILD_PID" 2>/dev/null; then
        kill -s "$sig" "$CHILD_PID"
        wait "$CHILD_PID" || true
    fi
    exit 0
}
trap 'handle_signal USR1' USR1
trap 'handle_signal TERM' TERM

python -u slurms/examples/pytorch_ddp_checkpoint.py \
    --seed "$SEED" \
    --epochs 8 \
    --batch-size 64 \
    --ckpt-dir "$CKPT_DIR" &
CHILD_PID=$!
wait "$CHILD_PID"

echo "Seed ${SEED} concluída em $(date)."
