#!/usr/bin/env python3
"""Lançador Slurm para a Campanha de Fusão Lateral (Zero-Conv -> FiLM) sobre DINOv3 RGB†.

Ordem progressiva dos experimentos:
  Fase 1 (zero_conv): fourier_all_srm -> fft_mag -> fft_phase -> fft_highpass -> srm_only
  Fase 2 (film):      fourier_all_srm -> fft_mag -> fft_phase -> fft_highpass -> srm_only

Suporta --max-parallel 1 ou 2 (criando cadeias paralelas independentes via afterany
para ocupar até 2 GPUs simultaneamente no sicret2).
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path
from typing import List, Optional

ROOT_DIR = Path(__file__).resolve().parent.parent
SLURM_SCRIPT = ROOT_DIR / "scripts" / "slurm_train_lateral.sh"
LOG_DIR = ROOT_DIR / "logs" / "lateral"

DEFAULT_FUSION_MODES = ["zero_conv", "film"]
DEFAULT_AUX_MODES = ["fourier_all_srm", "fft_mag", "fft_phase", "fft_highpass", "srm_only"]

SHORT_AUX = {
    "fourier_all_srm": "all_srm",
    "fft_mag": "mag",
    "fft_phase": "phase",
    "fft_highpass": "hp",
    "srm_only": "srm",
    "fft_all": "fft_all",
}
SHORT_FUSION = {"zero_conv": "zc", "film": "film"}


def is_completed(fusion_mode: str, aux_mode: str, seed: int) -> bool:
    res = ROOT_DIR / "models" / f"lateral_{fusion_mode}_{aux_mode}" / "finetune_robust" / f"seed_{seed}" / "results"
    return (res / "metrics_test.csv").exists() and (res / "fusion_diagnostics.json").exists()


def submit_job(
    fusion_mode: str,
    aux_mode: str,
    seed: int,
    epochs: int,
    batch_size: int,
    aux_lr: float,
    head_lr: float,
    dependency: Optional[str],
    dry_run: bool,
) -> Optional[str]:
    job_name = f"lat_{SHORT_FUSION[fusion_mode]}_{SHORT_AUX[aux_mode]}_s{seed}"
    out_log = LOG_DIR / f"{job_name}_%j.log"
    err_log = LOG_DIR / f"{job_name}_%j.err"

    cmd = [
        "sbatch",
        "--parsable",
        "--job-name", job_name,
        "--output", str(out_log),
        "--error", str(err_log),
    ]
    if dependency:
        cmd.extend(["--dependency", f"afterany:{dependency}"])

    cmd.extend([
        str(SLURM_SCRIPT),
        fusion_mode,
        aux_mode,
        str(seed),
        str(epochs),
        str(batch_size),
        str(aux_lr),
        str(head_lr),
    ])

    if dry_run:
        dep_txt = f" (dep: {dependency})" if dependency else ""
        print(f"[DRY-RUN] {job_name:24s}{dep_txt} -> {' '.join(cmd)}")
        return f"DRY_{job_name}"

    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    job_id = res.stdout.strip().split(";")[0]
    dep_txt = f" (após {dependency})" if dependency else " (imediato)"
    print(f"  ✓ Submetido Job {job_id}: {job_name:24s}{dep_txt}")
    return job_id


def main() -> None:
    parser = argparse.ArgumentParser(description="Lança fila Slurm de Fusão Lateral (Zero-Conv e FiLM).")
    parser.add_argument("--fusion-modes", nargs="+", default=DEFAULT_FUSION_MODES, choices=["zero_conv", "film"])
    parser.add_argument("--aux-modes", nargs="+", default=DEFAULT_AUX_MODES, choices=list(SHORT_AUX.keys()))
    parser.add_argument("--seeds", nargs="+", type=int, default=[42])
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--aux-lr", type=float, default=5e-4)
    parser.add_argument("--head-lr", type=float, default=1e-4)
    parser.add_argument("--max-parallel", type=int, default=2, choices=[1, 2])
    parser.add_argument(
        "--init-deps",
        nargs="*",
        default=None,
        help="Job IDs iniciais (um por slot paralelo) para encadear após uma fila já em execução",
    )
    parser.add_argument("--force", action="store_true", help="Re-executa mesmo se já concluído")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    LOG_DIR.mkdir(parents=True, exist_ok=True)

    # Monta a fila na ordem exata: Fase 1 (zero_conv: 5 aux) -> Fase 2 (film: 5 aux)
    tasks = []
    for seed in args.seeds:
        for fm in args.fusion_modes:
            for am in args.aux_modes:
                if not args.force and is_completed(fm, am, seed):
                    print(f"  [SKIP] lateral_{fm}_{am} seed_{seed} já concluído.")
                    continue
                tasks.append((fm, am, seed))

    print("=" * 78)
    print(f"🚀 CAMPANHA FUSÃO LATERAL DINOv3 RGB† ({len(tasks)} jobs | max_parallel={args.max_parallel})")
    print("=" * 78)

    # Mantém K slots de dependência (1 por GPU) para garantir no máximo max_parallel jobs simultâneos
    slot_last_job: List[Optional[str]] = [None] * args.max_parallel
    if args.init_deps:
        for i, dep_id in enumerate(args.init_deps[: args.max_parallel]):
            slot_last_job[i] = dep_id
    for idx, (fm, am, seed) in enumerate(tasks):
        slot = idx % args.max_parallel
        dep = slot_last_job[slot]
        jid = submit_job(
            fusion_mode=fm,
            aux_mode=am,
            seed=seed,
            epochs=args.epochs,
            batch_size=args.batch_size,
            aux_lr=args.aux_lr,
            head_lr=args.head_lr,
            dependency=dep,
            dry_run=args.dry_run,
        )
        slot_last_job[slot] = jid


if __name__ == "__main__":
    main()
