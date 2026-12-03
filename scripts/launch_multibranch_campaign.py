#!/usr/bin/env python3
"""Lançador Slurm para os 6 experimentos de Multi-Branch Zero-Conv Desacoplado (seed 42):
- CLIP RGB†:  (Mag+SRM), (Mag+HP+SRM), (Mag+HP+Phase+SRM)
- DINOv3 RGB†: (HP+SRM), (Mag+HP+SRM), (Mag+HP+Phase+SRM)
"""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path
from typing import List, Optional, Tuple

ROOT_DIR = Path(__file__).resolve().parent.parent
SLURM_SCRIPT = ROOT_DIR / "scripts" / "slurm_train_multibranch.sh"
LOG_DIR = ROOT_DIR / "logs" / "lateral"

SPECS: List[Tuple[str, str, List[str]]] = [
    ("clip_mb2_mag_srm",   "clip", ["fft_mag", "srm_only"]),
    ("dino_mb2_hp_srm",    "dino", ["fft_highpass", "srm_only"]),
    ("clip_mb3_mag_hp_srm","clip", ["fft_mag", "fft_highpass", "srm_only"]),
    ("dino_mb3_mag_hp_srm","dino", ["fft_mag", "fft_highpass", "srm_only"]),
    ("clip_mb4_all_sep",   "clip", ["fft_mag", "fft_highpass", "fft_phase", "srm_only"]),
    ("dino_mb4_all_sep",   "dino", ["fft_mag", "fft_highpass", "fft_phase", "srm_only"]),
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Submete campanha Multi-Branch Zero-Conv Desacoplado.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-parallel", type=int, default=2, choices=[1, 2])
    parser.add_argument("--init-deps", nargs="*", default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    slot_last: List[Optional[str]] = [None] * args.max_parallel
    if args.init_deps:
        for i, dep in enumerate(args.init_deps[: args.max_parallel]):
            slot_last[i] = dep

    print("=" * 82)
    print(f"🚀 CAMPANHA MULTI-BRANCH ZERO-CONV DESACOPLADO ({len(SPECS)} jobs | seed={args.seed})")
    print("=" * 82)

    for idx, (tag, fam, branches) in enumerate(SPECS):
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
        cmd.extend([str(SLURM_SCRIPT), fam, str(args.seed), str(args.epochs), str(args.batch_size), *branches])

        if args.dry_run:
            print(f"[DRY-RUN] {job_name:28s} (dep={dep}) -> {fam} {branches}")
            slot_last[slot] = f"DRY_{job_name}"
        else:
            res = subprocess.run(cmd, capture_output=True, text=True, check=True)
            jid = res.stdout.strip().split(";")[0]
            dep_txt = f" (após {dep})" if dep else " (imediato)"
            print(f"  ✓ Submetido Job {jid}: {job_name:28s}{dep_txt}")
            slot_last[slot] = jid


if __name__ == "__main__":
    main()
