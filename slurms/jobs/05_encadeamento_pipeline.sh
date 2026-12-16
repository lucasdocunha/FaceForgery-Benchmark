#!/bin/bash
# ==============================================================================
# 05_encadeamento_pipeline.sh — Exemplo de Pipeline Encadeado com --dependency
#
# Como usar (executa no terminal de login, NÃO via sbatch):
#   bash slurms/jobs/05_encadeamento_pipeline.sh            # submete de verdade
#   bash slurms/jobs/05_encadeamento_pipeline.sh --dry-run  # só mostra os comandos
#
# O que demonstra:
#   Etapa 1 (CPU):       Job 1 roda pré-processamento / baseline CPU
#   Etapa 2 (GPU):       Job 2 só começa se Job 1 terminar COM SUCESSO (afterok)
#   Etapa 3 (Multi-GPU): Job 3 só começa depois que Job 2 encerrar (afterany)
#
# Tipos de dependência úteis no SLURM:
#   afterok:<ID>      -> só inicia se <ID> sair com exit code 0 (sucesso)
#   afterany:<ID>     -> inicia quando <ID> terminar (mesmo com erro — bom p/ filas de seeds!)
#   afternotok:<ID>   -> só inicia se <ID> falhar (útil p/ alerta ou limpeza)
#   afterok:<ID1>:<ID2> -> espera MÚLTIPLOS jobs terminarem antes de consolidar!
# ==============================================================================

set -euo pipefail

DRY_RUN=false
if [ "${1:-}" = "--dry-run" ]; then
    DRY_RUN=true
fi

mkdir -p logs/slurm_examples

submit() {
    if $DRY_RUN; then
        echo "[DRY-RUN] sbatch $*" >&2
        echo "DRY_$RANDOM"
    else
        sbatch --parsable "$@"
    fi
}

echo "=== Encadeando pipeline de 3 etapas no SLURM (dry_run=$DRY_RUN) ==="

# Etapa 1: Job CPU
JOB1=$(submit slurms/jobs/01_cpu_basico.sh)
echo "  1) CPU (scikit-learn)  -> Job ID: $JOB1"

# Etapa 2: Job 1 GPU (só roda se JOB1 passar com sucesso: afterok)
JOB2=$(submit --dependency="afterok:${JOB1}" slurms/jobs/02_single_gpu.sh)
echo "  2) Single-GPU (PyTorch)-> Job ID: $JOB2 (afterok:$JOB1)"

# Etapa 3: Job Multi-GPU (roda após JOB2 terminar independente de erro: afterany)
JOB3=$(submit --dependency="afterany:${JOB2}" slurms/jobs/03_multi_gpu_ddp.sh pytorch)
echo "  3) Multi-GPU (DDP)     -> Job ID: $JOB3 (afterany:$JOB2)"

echo ""
echo "Monitore a cadeia com:"
echo "  squeue -u \$USER -o '%.8i %.24j %.8T %.10M %.22E'"
echo "Cancele toda a cadeia com:"
echo "  scancel $JOB1 $JOB2 $JOB3"
