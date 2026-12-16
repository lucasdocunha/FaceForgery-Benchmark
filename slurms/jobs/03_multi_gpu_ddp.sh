#!/bin/bash
# ==============================================================================
# 03_multi_gpu_ddp.sh — Template SLURM para Multi-GPU (PyTorch DDP & TensorFlow)
#
# Como submeter (2 GPUs no mesmo nó — ex.: 2x RTX 3090 na sicret2):
#   mkdir -p logs/slurm_examples
#   sbatch slurms/jobs/03_multi_gpu_ddp.sh            # padrão: PyTorch DDP (torchrun)
#   sbatch slurms/jobs/03_multi_gpu_ddp.sh tensorflow # alterna para TensorFlow MirroredStrategy
#
# Pontos-chave Multi-GPU:
#   1. --gres=gpu:2 aloca 2 GPUs no mesmo nó; peça CPUs proporcionais (ex: 6 por GPU = 12).
#   2. PyTorch: SEMPRE use `torchrun --standalone --nproc_per_node=$NGPUS` (DDP),
#      nunca `nn.DataParallel`. Somente o rank 0 salva checkpoints e escreve logs!
#   3. TensorFlow: `tf.distribute.MirroredStrategy()` usa todas as GPUs de
#      CUDA_VISIBLE_DEVICES automaticamente dentro de 1 único processo Python.
#   4. Para MULTI-NÓ (2+ servidores no CISIA), veja o bloco comentado no final.
# ==============================================================================

#SBATCH --job-name=ex_multigpu_ddp
#SBATCH --partition=dev
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=48G
#SBATCH --gres=gpu:2
#SBATCH --time=08:00:00
#SBATCH --signal=B:USR1@120
#SBATCH --requeue
#SBATCH --output=logs/slurm_examples/%x_%j.out
#SBATCH --error=logs/slurm_examples/%x_%j.err

set -euo pipefail

FRAMEWORK="${1:-pytorch}"   # "pytorch" ou "tensorflow"
mkdir -p logs/slurm_examples "checkpoints/ex_multigpu_${FRAMEWORK}"

cd "${SLURM_SUBMIT_DIR:-$PWD}"
if [ -f ".venv/bin/activate" ]; then
    source .venv/bin/activate
fi

# Descobre quantas GPUs o SLURM alocou automaticamente
NGPUS=$(python -c "import torch; print(torch.cuda.device_count())" 2>/dev/null || echo 2)
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4
export NCCL_DEBUG=WARN                 # Evita spam no .out/.err (use INFO só para debug de rede)
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export TF_CPP_MIN_LOG_LEVEL=2          # Silencia logs C++ informativos do TensorFlow no .err

echo "========================================================================"
echo "Job Multi-GPU ($FRAMEWORK) | ID=${SLURM_JOB_ID:-local} | GPUs alocadas: $NGPUS"
echo "Nó: $(hostname) | CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-N/A}"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader 2>/dev/null || true
echo "========================================================================"

CHILD_PID=""
handle_signal() {
    local sig="$1"
    echo "[SLURM WRAPPER] Sinal $sig recebido — repassando para grupo de processos ($CHILD_PID)..." >&2
    if [ -n "$CHILD_PID" ] && kill -0 "$CHILD_PID" 2>/dev/null; then
        # Em torchrun, enviar o sinal ao processo líder avisa todos os ranks filhos
        kill -s "$sig" "$CHILD_PID"
        wait "$CHILD_PID" || true
    fi
    exit 0
}
trap 'handle_signal USR1' USR1
trap 'handle_signal TERM' TERM

if [ "$FRAMEWORK" = "pytorch" ]; then
    # --- PyTorch DDP em 1 nó com N GPUs ---
    # Porta única por Job ID evita colisão se outro job DDP rodar no mesmo nó!
    MASTER_PORT=$(( 29500 + (${SLURM_JOB_ID:-0} % 1000) ))

    torchrun \
        --standalone \
        --nnodes=1 \
        --nproc_per_node="$NGPUS" \
        --master_port="$MASTER_PORT" \
        slurms/examples/pytorch_ddp_checkpoint.py \
            --epochs 10 \
            --batch-size 64 \
            --num-workers 4 \
            --ckpt-dir "checkpoints/ex_multigpu_pytorch" &
    CHILD_PID=$!
    wait "$CHILD_PID"

elif [ "$FRAMEWORK" = "tensorflow" ]; then
    # --- TensorFlow / Keras MirroredStrategy (todas as GPUs visíveis) ---
    # Nota: no TF, batch_size é GLOBAL (ex.: 128 = 64 por GPU em 2 GPUs).
    python -u slurms/examples/tensorflow_multigpu_checkpoint.py \
        --epochs 10 \
        --batch-size 128 \
        --ckpt-dir "checkpoints/ex_multigpu_tensorflow" &
    CHILD_PID=$!
    wait "$CHILD_PID"
else
    echo "Framework desconhecido: $FRAMEWORK (use 'pytorch' ou 'tensorflow')" >&2
    exit 1
fi

echo "Job Multi-GPU ($FRAMEWORK) finalizado em $(date)."

# ==============================================================================
# REFERÊNCIA EXTRA: PyTorch DDP MULTI-NÓ (ex.: 2 servidores x 2 GPUs = 4 GPUs)
# Para usar em cluster multi-nó (CISIA), altere no cabeçalho:
#   #SBATCH --nodes=2
#   #SBATCH --ntasks-per-node=1
#   #SBATCH --gres=gpu:2
# E rode via `srun`:
#   MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
#   MASTER_PORT=$(( 29500 + (SLURM_JOB_ID % 1000) ))
#   srun torchrun \
#       --nnodes="$SLURM_NNODES" \
#       --nproc_per_node=2 \
#       --rdzv_id="$SLURM_JOB_ID" \
#       --rdzv_backend=c10d \
#       --rdzv_endpoint="${MASTER_ADDR}:${MASTER_PORT}" \
#       slurms/examples/pytorch_ddp_checkpoint.py --ckpt-dir checkpoints/ddp_multinode
# ==============================================================================
