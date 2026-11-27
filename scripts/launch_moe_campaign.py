#!/usr/bin/env python3
"""Script para submeter a campanha completa de MoE Multidomínio no Slurm em ordem estrita.

Ordem de Execução por Seed:
Para cada Seed em [42, 123, 2024, 7, 2025]:
  - MobileNet MoE-3, MoE-4, MoE-5, MoE-6
  - DINO MoE-3, MoE-4, MoE-5, MoE-6

Total: 5 seeds x 8 configurações = 40 runs encadeadas sequencialmente via dependências Slurm.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

SEEDS = [42, 123, 2024, 7, 2025]
FAMILIES = ["mobilenet", "dino"]
EXPERTS = [3, 4, 5, 6]

BATCH_SIZES = {
    "mobilenet": 32,
    "dino": 16,
}


def submit_slurm_job(
    family: str,
    num_experts: int,
    seed: int,
    dependency_id: str | None = None,
    epochs: int = 10,
    dry_run: bool = False,
) -> str | None:
    batch_size = BATCH_SIZES.get(family, 16)
    job_name = f"moe_{family[0]}_{num_experts}_s{seed}"
    log_dir = Path("/home/lucas.ocunha/tcc/logs/moe")
    log_dir.mkdir(parents=True, exist_ok=True)

    cmd = ["sbatch"]
    if dependency_id:
        cmd.append(f"--dependency=afterany:{dependency_id}")

    cmd.extend([
        f"--job-name={job_name}",
        f"--output={log_dir}/{job_name}_%j.log",
        f"--error={log_dir}/{job_name}_%j.err",
        "scripts/slurm_train_moe.sh",
        family,
        str(num_experts),
        str(seed),
        str(epochs),
        str(batch_size),
        "soft",
        "2",
    ])

    if dry_run:
        print(f"[DRY-RUN] {' '.join(cmd)}")
        return f"dummy_{family}_{num_experts}_{seed}"

    result = subprocess.run(cmd, capture_output=True, text=True, check=True)
    out = result.stdout.strip()
    print(f"✅ Submetido: {out} ({job_name}, dep={dependency_id})")
    # Formato padrão: "Submitted batch job 123456"
    job_id = out.split()[-1]
    return job_id


def main():
    parser = argparse.ArgumentParser(description="Lançador de Campanha MoE Multidomínio em Ordem de Seeds.")
    parser.add_argument("--dry-run", action="store_true", help="Apenas imprime os comandos sem submeter.")
    parser.add_argument("--epochs", type=int, default=10, help="Número de épocas por modelo.")
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS, help="Lista de seeds.")
    parser.add_argument("--families", type=str, nargs="+", default=FAMILIES, help="Famílias de modelos.")
    parser.add_argument("--experts", type=int, nargs="+", default=EXPERTS, help="Lista de contagem de especialistas.")
    args = parser.parse_args()

    print("=" * 80)
    print("🚀 LANÇADOR DA CAMPANHA MoE MULTIDOMÍNIO (5 SEEDS EM ORDEM)")
    print(f"Seeds: {args.seeds}")
    print(f"Famílias: {args.families}")
    print(f"Especialistas: {args.experts}")
    print(f"Épocas: {args.epochs}")
    print(f"Dry-run: {args.dry_run}")
    print("=" * 80)

    last_job_id: str | None = None
    submitted_count = 0

    for seed in args.seeds:
        print(f"\n--- INICIANDO BLOCAGEM PARA SEED {seed} ---")
        for family in args.families:
            for k in args.experts:
                last_job_id = submit_slurm_job(
                    family=family,
                    num_experts=k,
                    seed=seed,
                    dependency_id=last_job_id,
                    epochs=args.epochs,
                    dry_run=args.dry_run,
                )
                submitted_count += 1

    print("\n" + "=" * 80)
    print(f"🎉 TOTAL DE JOBS ENCADAEADOS: {submitted_count}")
    print("Todos os jobs foram encadeados com dependências estritas (--dependency=afterany).")
    print("=" * 80)


if __name__ == "__main__":
    main()
