#!/usr/bin/env python3
"""Encadeia no SLURM os Blocos 2 e 3 do MFFI Core logo após o término da campanha de Fusão Lateral:

  Bloco 2A (0 treinos, ~20 min):
    - Avaliar os 2 checkpoints srm_only já prontos em /media/ssd2 (dino s2024, resnet s7) nos 5 benchmarks integrais.

  Bloco 2B (0 treinos, ~1,5–2h em 2 GPUs):
    - Reavaliar em bfloat16 os 16 checkpoints únicos (17 CSVs) com NaN (FP16) em tables/df40_all_fakes_models/
      (inclui todas as 5 seeds de clip_rgb_robust e xception_complex).

  Bloco 3 (9 treinos completos MFFI em bfloat16 + avaliação integral 5 benchmarks, ~16h em 2 GPUs):
    - clip/srm_only/finetune_robust: seeds 7, 2025
    - vit/srm_only/finetune_robust: seeds 7, 2025
    - xception/srm_only/finetune_robust: seeds 7, 2025
    - mobilenet/srm_only/finetune_robust: seed 2025
    - dino/magnitude/finetune_robust (re-treino bfloat16): seeds 42, 123
"""

from __future__ import annotations

import argparse
import glob
import os
import re
import subprocess
from pathlib import Path
from typing import List, Optional, Tuple

import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
SSD2_MODELS = Path("/media/ssd2/lucas.ocunha/models-tcc")
LOCAL_MODELS = ROOT_DIR / "models"
LOG_DIR = ROOT_DIR / "logs" / "mffi_blocos_2_3"

# Bloco 3: (tag, family, fourier_mode, seed, batch_size, epochs)
BLOCO3_SPECS: List[Tuple[str, str, str, int, int, int]] = [
    ("b3_clip_srm_only_s7",       "clip",      "srm_only",  7,    32, 15),
    ("b3_clip_srm_only_s2025",    "clip",      "srm_only",  2025, 32, 15),
    ("b3_vit_srm_only_s7",        "vit",       "srm_only",  7,    32, 15),
    ("b3_vit_srm_only_s2025",     "vit",       "srm_only",  2025, 32, 15),
    ("b3_xcep_srm_only_s7",       "xception",  "srm_only",  7,    64, 15),
    ("b3_xcep_srm_only_s2025",    "xception",  "srm_only",  2025, 64, 15),
    ("b3_mob_srm_only_s2025",     "mobilenet", "srm_only",  2025, 64, 15),
    ("b3_dino_mag_bf16_s42",      "dino",      "magnitude", 42,   32, 15),
    ("b3_dino_mag_bf16_s123",     "dino",      "magnitude", 123,  32, 15),
]


def collect_nan_df40_jobs() -> List[Tuple[str, str, str, str]]:
    """Retorna lista de (model_name, family, mode, ckpt_path) únicos com NaN em tables/df40_all_fakes_models/."""
    jobs: List[Tuple[str, str, str, str]] = []
    seen_ckpts = set()
    for p in sorted(glob.glob(str(ROOT_DIR / "tables" / "df40_all_fakes_models" / "*.csv"))):
        d = pd.read_csv(p)
        if not ("prob_fake_media" in d.columns and d["prob_fake_media"].isna().any()):
            continue
        bn = os.path.basename(p)
        # Evita duplicar clip_rgb_robust.csv (mesmo modelo que clip_rgb_robust_seed_42.csv — copiado ao final)
        if bn == "df40_all_fakes_clip_rgb_robust.csv":
            continue
        r = d.iloc[0]
        fam, mode = str(r["family"]), str(r["mode"])
        m = re.search(r"seed_(\d+)", bn)
        seed = int(m.group(1)) if m else 42
        model_name = bn.replace("df40_all_fakes_", "").replace(".csv", "")
        reg_order = ["finetune_robust", "finetune"] if ("robust" in bn or mode == "srm_only") else ["finetune", "finetune_robust"]
        ckpt = None
        for reg in reg_order:
            for root in (SSD2_MODELS, LOCAL_MODELS):
                cand = root / fam / mode / reg / f"seed_{seed}" / "weights" / "best.pth"
                if cand.exists():
                    ckpt = str(cand)
                    break
            if ckpt:
                break
        if ckpt is None:
            raise FileNotFoundError(f"Checkpoint ausente para {bn}")
        if ckpt in seen_ckpts:
            continue
        seen_ckpts.add(ckpt)
        jobs.append((model_name, fam, mode, ckpt))
    return jobs


def submit_inline(job_name: str, body: str, dep: Optional[str], dry_run: bool) -> str:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    out_log = LOG_DIR / f"{job_name}_%j.log"
    err_log = LOG_DIR / f"{job_name}_%j.err"
    script = f"""#!/bin/bash
#SBATCH --job-name={job_name}
#SBATCH --partition=dev
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=28G
#SBATCH --gres=gpu:1
#SBATCH --output={out_log}
#SBATCH --error={err_log}

set -euo pipefail
cd {ROOT_DIR}
source .venv/bin/activate
export TCC_DATA_ROOT="{ROOT_DIR}/data"
export TCC_DATASET_ROOT="/media/ssd2/lucas.ocunha/datasets/phase1"
export TCC_MODELS_ROOT="{ROOT_DIR}/models"
export HF_HOME="/media/ssd2/lucas.ocunha/.cache/huggingface"

{body}
"""
    cmd = ["sbatch", "--parsable"]
    if dep:
        cmd.extend(["--dependency", f"afterany:{dep}"])
    if dry_run:
        print(f"  [DRY] {job_name:28s} (dep={dep})")
        return f"DRY_{job_name}"
    res = subprocess.run(cmd, input=script, capture_output=True, text=True, check=True)
    return res.stdout.strip().split(";")[0]


def main() -> None:
    parser = argparse.ArgumentParser(description="Encadeia Blocos 2 e 3 MFFI no SLURM nas 2 GPUs.")
    parser.add_argument("--dep-slot0", type=str, required=True, help="Job ID final da fila GPU A (ex: 736)")
    parser.add_argument("--dep-slot1", type=str, required=True, help="Job ID final da fila GPU B (ex: 735)")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    nan_jobs = collect_nan_df40_jobs()
    print("=" * 84)
    print(f"🚀 ENCADEAMENTO MFFI BLOCOS 2 & 3 | dep0={args.dep_slot0} | dep1={args.dep_slot1}")
    print(f"   Bloco 2A: 2 checkpoints srm_only já treinados (dino s2024, resnet s7)")
    print(f"   Bloco 2B: {len(nan_jobs)} checkpoints únicos ({len(nan_jobs)+1} CSVs) DF-40 P2 NaN em bfloat16")
    print(f"   Bloco 3 : {len(BLOCO3_SPECS)} treinos MFFI em bfloat16 (7 srm_only + 2 dino/magnitude)")
    print("=" * 84)

    # Verifica que checkpoints do Bloco 2A existem
    for fam, s in [("dino", 2024), ("resnet", 7)]:
        c = SSD2_MODELS / fam / "srm_only" / "finetune_robust" / f"seed_{s}" / "weights" / "best.pth"
        if not c.exists():
            raise FileNotFoundError(f"Checkpoint Bloco 2A ausente: {c}")

    slot_last = [args.dep_slot0, args.dep_slot1]
    submitted: List[Tuple[str, str, str]] = []

    # 1. Bloco 2A no slot0 (GPU que termina mais cedo -> 736!)
    jid_2a = submit_inline(
        "b2a_eval_srm_only_2ckpts",
        "python -u scripts/eval_bloco2_missing_srm_only.py --batch-size 128 --num-workers 6",
        slot_last[0],
        args.dry_run,
    )
    slot_last[0] = jid_2a
    submitted.append((jid_2a, "b2a_eval_srm_only_2ckpts", "slot0"))

    # 2. Bloco 2B dividido em 2 lotes paralelos (metade no slot0, metade no slot1)
    half = (len(nan_jobs) + 1) // 2
    batches = [nan_jobs[:half], nan_jobs[half:]]
    for b_idx, batch in enumerate(batches):
        lines = []
        for mname, fam, mode, ckpt in batch:
            lines.append(
                f'python -u scripts/evaluate_df40_all_fakes_generic.py '
                f'--model-name "{mname}" --family "{fam}" --mode "{mode}" '
                f'--checkpoint "{ckpt}" --batch-size 256 --num-workers 6 --device cuda:0'
            )
            if mname == "clip_rgb_robust_seed_42":
                lines.append(
                    'cp tables/df40_all_fakes_models/df40_all_fakes_clip_rgb_robust_seed_42.csv '
                    'tables/df40_all_fakes_models/df40_all_fakes_clip_rgb_robust.csv'
                )
        jname = f"b2b_df40_p2_nan_part{b_idx + 1}"
        jid = submit_inline(jname, "\n".join(lines), slot_last[b_idx], args.dry_run)
        slot_last[b_idx] = jid
        submitted.append((jid, jname, f"slot{b_idx}"))

    # 3. Bloco 3: 9 treinos MFFI em bfloat16 distribuídos nos 2 slots
    for idx, (tag, fam, fmode, seed, bs, epochs) in enumerate(BLOCO3_SPECS):
        slot = idx % 2
        body = (
            f'python -u scripts/train_robust_fourier.py '
            f'--family "{fam}" --fourier_mode "{fmode}" --seed {seed} '
            f'--epochs {epochs} --batch_size {bs} --num_workers 6 --device cuda:0'
        )
        jid = submit_inline(tag, body, slot_last[slot], args.dry_run)
        slot_last[slot] = jid
        submitted.append((jid, tag, f"slot{slot}"))

    print(f"\n✅ Total de jobs SLURM no encadeamento Blocos 2 & 3: {len(submitted)}")
    for jid, jname, sl in submitted:
        print(f"   [{sl}] Job {jid}: {jname}")


if __name__ == "__main__":
    main()
