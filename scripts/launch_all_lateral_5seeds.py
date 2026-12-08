#!/usr/bin/env python3
"""Lançador unificado SLURM para a Campanha Completa de Fusão Lateral em 5 Sementes
(seeds: 42, 123, 2024, 7, 2025) nas 2x RTX 3090, ordenada por prioridade científica:

  Tier 1 (Campeões CLIP ViT-B/16 RGB† — 7 configs: 5 Zero-Conv + 2 FiLM)
  Tier 2 (DINOv3 ConvNeXt-Base RGB† — 10 configs: 5 Zero-Conv + 5 FiLM)
  Tier 3 (Multi-Branch Zero-Conv Desacoplado — 6 configs: 3 DINOv3 + 3 CLIP)
  Tier 4 (Direção Inversa SRM/Freq congelado + RGB Zero-Conv — 5 configs)

Pula automaticamente qualquer (config, seed) já concluído (com metrics_test.csv e
fusion_diagnostics.json). Encadeia 2 filas paralelas (GPU 0 e GPU 1) via --dependency=afterany.
"""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path
from typing import List, Optional, Tuple

ROOT_DIR = Path(__file__).resolve().parent.parent
SLURM_LATERAL = ROOT_DIR / "scripts" / "slurm_train_lateral.sh"
SLURM_MB = ROOT_DIR / "scripts" / "slurm_train_multibranch.sh"
LOG_DIR = ROOT_DIR / "logs" / "lateral"

ALL_SEEDS = [42, 123, 2024, 7, 2025]

# Single-branch specs: (tier, tag, family, base_mode, fusion_mode, aux_mode)
SINGLE_SPECS: List[Tuple[int, str, str, str, str, str]] = [
    # Tier 1: Campeões CLIP ViT-B/16 RGB† (ordenados por média 5 benchmarks na seed 42)
    (1, "clip_zc_mag",     "clip", "rgb", "zero_conv", "fft_mag"),
    (1, "clip_fm_hp",      "clip", "rgb", "film",      "fft_highpass"),
    (1, "clip_zc_srm",     "clip", "rgb", "zero_conv", "srm_only"),
    (1, "clip_zc_all_srm", "clip", "rgb", "zero_conv", "fourier_all_srm"),
    (1, "clip_zc_phase",   "clip", "rgb", "zero_conv", "fft_phase"),
    (1, "clip_zc_hp",      "clip", "rgb", "zero_conv", "fft_highpass"),
    (1, "clip_fm_all_srm", "clip", "rgb", "film",      "fourier_all_srm"),
    # Tier 2: DINOv3 ConvNeXt-Base RGB† (Zero-Conv + FiLM)
    (2, "dino_zc_hp",      "dino", "rgb", "zero_conv", "fft_highpass"),
    (2, "dino_fm_hp",      "dino", "rgb", "film",      "fft_highpass"),
    (2, "dino_zc_srm",     "dino", "rgb", "zero_conv", "srm_only"),
    (2, "dino_fm_phase",   "dino", "rgb", "film",      "fft_phase"),
    (2, "dino_zc_mag",     "dino", "rgb", "zero_conv", "fft_mag"),
    (2, "dino_fm_all_srm", "dino", "rgb", "film",      "fourier_all_srm"),
    (2, "dino_zc_all_srm", "dino", "rgb", "zero_conv", "fourier_all_srm"),
    (2, "dino_zc_phase",   "dino", "rgb", "zero_conv", "fft_phase"),
    (2, "dino_fm_mag",     "dino", "rgb", "film",      "fft_mag"),
    (2, "dino_fm_srm",     "dino", "rgb", "film",      "srm_only"),
    # Tier 4: Direção Inversa (SRM/Freq-only congelado + RGB Zero-Conv)
    (4, "r18_srm_zc_rgb",  "resnet", "srm_only",        "zero_conv", "rgb"),
    (4, "d_srm_zc_rgb",    "dino",   "srm_only",        "zero_conv", "rgb"),
    (4, "d_mag_zc_rgb",    "dino",   "fft_mag",         "zero_conv", "rgb"),
    (4, "d_hp_zc_rgb",     "dino",   "fft_highpass",    "zero_conv", "rgb"),
    (4, "d_sfall_zc_rgb",  "dino",   "fourier_all_srm", "zero_conv", "rgb"),
]

# Multi-branch specs: (tier, tag, family, exp_dir_name, branches)
MB_SPECS: List[Tuple[int, str, str, str, List[str]]] = [
    (3, "clip_mb2_mag_srm",    "clip", "lateral_clip_mb2_mag_srm",            ["fft_mag", "srm_only"]),
    (3, "dino_mb2_hp_srm",     "dino", "lateral_dino_mb2_hp_srm",             ["fft_highpass", "srm_only"]),
    (3, "clip_mb3_mag_hp_srm", "clip", "lateral_clip_mb3_mag_hp_srm",         ["fft_mag", "fft_highpass", "srm_only"]),
    (3, "dino_mb3_mag_hp_srm", "dino", "lateral_dino_mb3_mag_hp_srm",         ["fft_mag", "fft_highpass", "srm_only"]),
    (3, "clip_mb4_all_sep",    "clip", "lateral_clip_mb4_mag_hp_phase_srm",   ["fft_mag", "fft_highpass", "fft_phase", "srm_only"]),
    (3, "dino_mb4_all_sep",    "dino", "lateral_dino_mb4_mag_hp_phase_srm",   ["fft_mag", "fft_highpass", "fft_phase", "srm_only"]),
]


def single_exp_dir(family: str, base_mode: str, fusion_mode: str, aux_mode: str) -> str:
    if family == "dino" and base_mode == "rgb":
        return f"lateral_{fusion_mode}_{aux_mode}"
    if base_mode == "rgb":
        return f"lateral_{family}_{fusion_mode}_{aux_mode}"
    return f"lateral_{family}_{base_mode}_{fusion_mode}_{aux_mode}"


def is_done(exp_name: str, seed: int) -> bool:
    res = ROOT_DIR / "models" / exp_name / "finetune_robust" / f"seed_{seed}" / "results"
    return (
        (res / "metrics_test.csv").exists()
        and (res / "metrics_test_d.csv").exists()
        and (res / "fusion_diagnostics.json").exists()
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Submete campanha completa 5-seeds de Fusão Lateral (Zero-Conv, FiLM, Multi-Branch).")
    parser.add_argument("--seeds", nargs="+", type=int, default=ALL_SEEDS)
    parser.add_argument("--tiers", nargs="+", type=int, default=[1, 2, 3, 4], choices=[1, 2, 3, 4])
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--aux-lr", type=float, default=5e-4)
    parser.add_argument("--head-lr", type=float, default=1e-4)
    parser.add_argument("--max-parallel", type=int, default=2, choices=[1, 2])
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    LOG_DIR.mkdir(parents=True, exist_ok=True)

    # Monta fila ordenada por Tier -> Config -> Seed (fecha 5 seeds dos campeões primeiro!)
    queue: List[dict] = []
    skipped = 0
    for tier in sorted(args.tiers):
        for t, tag, fam, bmode, fmode, amode in SINGLE_SPECS:
            if t != tier:
                continue
            ename = single_exp_dir(fam, bmode, fmode, amode)
            for seed in args.seeds:
                if not args.force and is_done(ename, seed):
                    skipped += 1
                    continue
                queue.append({
                    "kind": "single", "tier": tier, "tag": tag, "seed": seed,
                    "fam": fam, "bmode": bmode, "fmode": fmode, "amode": amode, "exp_name": ename,
                })
        for t, tag, fam, ename, branches in MB_SPECS:
            if t != tier:
                continue
            for seed in args.seeds:
                if not args.force and is_done(ename, seed):
                    skipped += 1
                    continue
                queue.append({
                    "kind": "mb", "tier": tier, "tag": tag, "seed": seed,
                    "fam": fam, "branches": branches, "exp_name": ename,
                })

    print("=" * 88)
    print(f"🚀 CAMPANHA 5-SEEDS FUSÃO LATERAL | Tiers={args.tiers} | Seeds={args.seeds}")
    print(f"   Já concluídos (pulados): {skipped} | Pendentes a submeter: {len(queue)} | Paralelismo: {args.max_parallel} GPUs")
    print("=" * 88)

    slot_last: List[Optional[str]] = [None] * args.max_parallel
    submitted_ids: List[str] = []

    for idx, item in enumerate(queue):
        slot = idx % args.max_parallel
        dep = slot_last[slot]
        job_name = f"l5_{item['tag']}_s{item['seed']}"
        out_log = LOG_DIR / f"{job_name}_%j.log"
        err_log = LOG_DIR / f"{job_name}_%j.err"

        cmd = [
            "sbatch", "--parsable",
            "--job-name", job_name,
            "--output", str(out_log),
            "--error", str(err_log),
        ]
        if dep:
            cmd.extend(["--dependency", f"afterany:{dep}"])

        if item["kind"] == "single":
            cmd.extend([
                str(SLURM_LATERAL),
                item["fmode"], item["amode"], str(item["seed"]),
                str(args.epochs), str(args.batch_size),
                str(args.aux_lr), str(args.head_lr),
                item["fam"], item["bmode"],
            ])
        else:
            cmd.extend([
                str(SLURM_MB),
                item["fam"], str(item["seed"]),
                str(args.epochs), str(args.batch_size),
                *item["branches"],
            ])

        if args.dry_run:
            print(f"[T{item['tier']}][GPU{slot}] {job_name:28s} (dep={dep})")
            slot_last[slot] = f"DRY_{idx}"
        else:
            res = subprocess.run(cmd, capture_output=True, text=True, check=True)
            jid = res.stdout.strip().split(";")[0]
            slot_last[slot] = jid
            submitted_ids.append(jid)
            if idx < 12 or idx >= len(queue) - 4:
                dep_txt = f"após {dep}" if dep else "IMEDIATO"
                print(f"  ✓ [T{item['tier']}][GPU{slot}] Job {jid}: {job_name:28s} ({dep_txt})")
            elif idx == 12:
                print(f"  ... ({len(queue) - 16} jobs intermediários encadeados) ...")

    if not args.dry_run and submitted_ids:
        print(f"\n✅ Total submetido: {len(submitted_ids)} jobs SLURM (IDs {submitted_ids[0]} .. {submitted_ids[-1]}).")


if __name__ == "__main__":
    main()
