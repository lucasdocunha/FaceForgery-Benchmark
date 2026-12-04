"""Disparador Automático de Todos os Modelos Restantes para Fechar 5 Seeds em 100% das Tabelas.

Submete ao cluster Slurm:
1. 16 runs no FaceForensics++ c23 (108k imagens, 10 épocas):
   - resnet / srm_only (seeds 123, 2024, 7, 2025)
   - xception / srm_only (seeds 123, 2024, 7, 2025)
   - dino / srm_only (seeds 123, 2024, 7, 2025)
   - vit / concat (seeds 123, 2024, 7, 2025)
"""

import subprocess
import time
from pathlib import Path

ffpp_jobs = [
    # ResNet SRM-only
    ("resnet", "srm_only", 123, 10, 32),
    ("resnet", "srm_only", 2024, 10, 32),
    ("resnet", "srm_only", 7, 10, 32),
    ("resnet", "srm_only", 2025, 10, 32),
    # Xception SRM-only
    ("xception", "srm_only", 123, 10, 32),
    ("xception", "srm_only", 2024, 10, 32),
    ("xception", "srm_only", 7, 10, 32),
    ("xception", "srm_only", 2025, 10, 32),
    # DINOv3 SRM-only
    ("dino", "srm_only", 123, 10, 32),
    ("dino", "srm_only", 2024, 10, 32),
    ("dino", "srm_only", 7, 10, 32),
    ("dino", "srm_only", 2025, 10, 32),
    # ViT Concat Fourier
    ("vit", "concat", 123, 10, 32),
    ("vit", "concat", 2024, 10, 32),
    ("vit", "concat", 7, 10, 32),
    ("vit", "concat", 2025, 10, 32),
]

print("=" * 70)
print(f"🚀 SUBMETENDO {len(ffpp_jobs)} JOBS DO FACEFORENSICS++ AO SLURM")
print("=" * 70)

submitted = []
for family, mode, seed, epochs, bs in ffpp_jobs:
    cmd = [
        "sbatch",
        "scripts/slurm_train_ffpp.sh",
        family,
        mode,
        str(seed),
        str(epochs),
        str(bs),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    out = res.stdout.strip()
    if res.returncode == 0:
        job_id = out.split()[-1]
        print(f"   [✓] {family.upper():<10} | {mode:<10} | Seed {seed:<5} -> Job {job_id}")
        submitted.append((job_id, family, mode, seed))
    else:
        print(f"   ❌ Erro ao submeter {family} {mode} seed {seed}: {res.stderr}")
    time.sleep(0.5)

print("=" * 70)
print(f"✅ TOTAL SUBMETIDO COM SUCESSO: {len(submitted)} jobs")
print("=" * 70)
