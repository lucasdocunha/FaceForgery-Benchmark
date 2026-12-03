#!/usr/bin/env python3
"""Lançador Slurm para a Campanha Cruzada de Fusão Lateral (seed 42):
1. CLIP ViT-B/16 RGB† congelado + Zero-Conv (5 variações) e FiLM (2 melhores variações)
2. Direção Inversa (Zero-Conv com RGB auxiliar sobre melhores backbones Freq-only e SRM-only):
   - ResNet-18 SRM-only† + RGB (Zero-Conv)
   - DINOv3 SRM-only† + RGB (Zero-Conv)
   - DINOv3 Magnitude + RGB (Zero-Conv)
   - DINOv3 High-Pass (frequency_3) + RGB (Zero-Conv)
   - DINOv3 SRM+Fourier-All† (sem RGB) + RGB (Zero-Conv)
"""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path
from typing import List, Optional, Tuple

ROOT_DIR = Path(__file__).resolve().parent.parent
SLURM_SCRIPT = ROOT_DIR / "scripts" / "slurm_train_lateral.sh"
LOG_DIR = ROOT_DIR / "logs" / "lateral"

# (short_tag, family, base_mode, fusion_mode, aux_mode, batch_size)
CAMPAIGN_SPECS: List[Tuple[str, str, str, str, str, int]] = [
    # Bloco A: CLIP ViT-B/16 RGB† congelado + Zero-Conv (5 variações)
    ("clip_zc_all_srm", "clip", "rgb", "zero_conv", "fourier_all_srm", 64),
    ("clip_zc_hp",      "clip", "rgb", "zero_conv", "fft_highpass",    64),
    ("clip_zc_mag",     "clip", "rgb", "zero_conv", "fft_mag",         64),
    ("clip_zc_phase",   "clip", "rgb", "zero_conv", "fft_phase",       64),
    ("clip_zc_srm",     "clip", "rgb", "zero_conv", "srm_only",        64),
    # Bloco B: Direção Inversa — Melhores SRM-only e Freq-only congelados + RGB (Zero-Conv)
    ("r18_srm_zc_rgb",  "resnet", "srm_only",        "zero_conv", "rgb", 64),
    ("d_srm_zc_rgb",    "dino",   "srm_only",        "zero_conv", "rgb", 64),
    ("d_mag_zc_rgb",    "dino",   "fft_mag",         "zero_conv", "rgb", 64),
    ("d_hp_zc_rgb",     "dino",   "fft_highpass",    "zero_conv", "rgb", 64),
    ("d_sfall_zc_rgb",  "dino",   "fourier_all_srm", "zero_conv", "rgb", 64),
    # Bloco C: CLIP ViT-B/16 RGB† congelado + FiLM (principais variações)
    ("clip_fm_all_srm", "clip", "rgb", "film", "fourier_all_srm", 64),
    ("clip_fm_hp",      "clip", "rgb", "film", "fft_highpass",    64),
]


def exp_dir_name(family: str, base_mode: str, fusion_mode: str, aux_mode: str) -> str:
    if family == "dino" and base_mode == "rgb":
        return f"lateral_{fusion_mode}_{aux_mode}"
    if base_mode == "rgb":
        return f"lateral_{family}_{fusion_mode}_{aux_mode}"
    return f"lateral_{family}_{base_mode}_{fusion_mode}_{aux_mode}"


def is_completed(family: str, base_mode: str, fusion_mode: str, aux_mode: str, seed: int) -> bool:
    name = exp_dir_name(family, base_mode, fusion_mode, aux_mode)
    res = ROOT_DIR / "models" / name / "finetune_robust" / f"seed_{seed}" / "results"
    return (res / "metrics_test.csv").exists() and (res / "fusion_diagnostics.json").exists()


def main() -> None:
    parser = argparse.ArgumentParser(description="Submete campanha cruzada CLIP + Direção Inversa (Freq/SRM + RGB).")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--aux-lr", type=float, default=5e-4)
    parser.add_argument("--head-lr", type=float, default=1e-4)
    parser.add_argument("--max-parallel", type=int, default=2, choices=[1, 2])
    parser.add_argument("--init-deps", nargs="*", default=None)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    LOG_DIR.mkdir(parents=True, exist_ok=True)

    tasks = []
    for spec in CAMPAIGN_SPECS:
        tag, fam, bmode, fmode, amode, bs = spec
        if not args.force and is_completed(fam, bmode, fmode, amode, args.seed):
            print(f"  [SKIP] {tag} seed_{args.seed} já concluído.")
            continue
        tasks.append(spec)

    print("=" * 80)
    print(f"🚀 CAMPANHA CRUZADA CLIP + INVERSA (SRM/FREQ + RGB) | {len(tasks)} jobs | seed={args.seed}")
    print("=" * 80)

    slot_last: List[Optional[str]] = [None] * args.max_parallel
    if args.init_deps:
        for i, dep in enumerate(args.init_deps[: args.max_parallel]):
            slot_last[i] = dep

    for idx, (tag, fam, bmode, fmode, amode, bs) in enumerate(tasks):
        slot = idx % args.max_parallel
        dep = slot_last[slot]
        job_name = f"lat_{tag}_s{args.seed}"
        out_log = LOG_DIR / f"{job_name}_%j.log"
        err_log = LOG_DIR / f"{job_name}_%j.err"

        cmd = [
            "sbatch",
            "--parsable",
            "--job-name", job_name,
            "--output", str(out_log),
            "--error", str(err_log),
        ]
        if dep:
            cmd.extend(["--dependency", f"afterany:{dep}"])
        cmd.extend([
            str(SLURM_SCRIPT),
            fmode,
            amode,
            str(args.seed),
            str(args.epochs),
            str(bs),
            str(args.aux_lr),
            str(args.head_lr),
            fam,
            bmode,
        ])

        if args.dry_run:
            print(f"[DRY-RUN] {job_name:24s} (dep={dep}) -> {' '.join(cmd[-9:])}")
            slot_last[slot] = f"DRY_{job_name}"
        else:
            res = subprocess.run(cmd, capture_output=True, text=True, check=True)
            jid = res.stdout.strip().split(";")[0]
            dep_txt = f" (após {dep})" if dep else " (imediato)"
            print(f"  ✓ Submetido Job {jid}: {job_name:24s}{dep_txt}")
            slot_last[slot] = jid


if __name__ == "__main__":
    main()
