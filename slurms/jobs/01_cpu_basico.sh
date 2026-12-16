#!/bin/bash
# ==============================================================================
# 01_cpu_basico.sh — Template SLURM para Jobs CPU-only (scikit-learn, NumPy, pré-proc)
#
# Como submeter:
#   mkdir -p logs/slurm_examples
#   sbatch slurms/jobs/01_cpu_basico.sh
#
# Pontos-chave:
#   1. NÃO pede GPU (evita segurar GPU à toa na fila).
#   2. Trava OMP/MKL/OPENBLAS/NUMEXPR em $SLURM_CPUS_PER_TASK para evitar
#      oversubscription (contenção de threads) em nós compartilhados.
#   3. Separa logs em .out (INFO/métricas) e .err (WARNING/ERROR/Traceback).
#   4. Captura SIGUSR1 (enviado 120s antes do --time) e repassa ao Python
#      para salvar checkpoint atômico antes do encerramento.
# ==============================================================================

#SBATCH --job-name=ex_cpu_sklearn
#SBATCH --partition=dev
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --signal=B:USR1@120
#SBATCH --requeue
#SBATCH --output=logs/slurm_examples/%x_%j.out
#SBATCH --error=logs/slurm_examples/%x_%j.err

set -euo pipefail

mkdir -p logs/slurm_examples checkpoints/ex_cpu_sklearn

# --- 1. Ambiente Python ---
cd "${SLURM_SUBMIT_DIR:-$PWD}"
if [ -f ".venv/bin/activate" ]; then
    source .venv/bin/activate
fi

# --- 2. Controle estrito de threads CPU (REGRA DE OURO em HPC!) ---
CPUS="${SLURM_CPUS_PER_TASK:-4}"
export OMP_NUM_THREADS="$CPUS"
export MKL_NUM_THREADS="$CPUS"
export OPENBLAS_NUM_THREADS="$CPUS"
export NUMEXPR_NUM_THREADS="$CPUS"
export PYTHONUNBUFFERED=1

echo "========================================================================"
echo "Job CPU iniciado: ${SLURM_JOB_NAME:-local} (ID=${SLURM_JOB_ID:-local})"
echo "Nó: $(hostname) | CPUs alocadas: $CPUS | Data: $(date)"
echo "========================================================================"

# --- 3. Captura de sinal SIGUSR1 / SIGTERM para checkpoint seguro ---
CHILD_PID=""
handle_signal() {
    local sig="$1"
    echo "[SLURM WRAPPER] Sinal $sig recebido em $(date) — encaminhando para PID $CHILD_PID..." >&2
    if [ -n "$CHILD_PID" ] && kill -0 "$CHILD_PID" 2>/dev/null; then
        kill -s "$sig" "$CHILD_PID"
        wait "$CHILD_PID" || true
    fi
    # Opcional: recolocar automaticamente na fila se o cluster suportar requeue
    # scontrol requeue "${SLURM_JOB_ID}"
    exit 0
}
trap 'handle_signal USR1' USR1
trap 'handle_signal TERM' TERM

# --- 4. Executa em background + wait para que o bash consiga capturar o sinal ---
python -u slurms/examples/scikit_cpu_checkpoint.py \
    --epochs 10 \
    --n-splits 5 \
    --n-jobs "$CPUS" \
    --ckpt-dir checkpoints/ex_cpu_sklearn &
CHILD_PID=$!
wait "$CHILD_PID"

echo "Job CPU finalizado com sucesso em $(date)."
