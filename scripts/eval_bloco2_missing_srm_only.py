#!/usr/bin/env python3
"""Bloco 2A (MFFI — 0 treinos): Avalia os 2 checkpoints srm_only já treinados em /media/ssd2
(dino/srm_only seed 2024 e resnet/srm_only seed 7) nos 5 benchmarks integrais:
  - Validação (limiar de Youden)
  - MFFI Test Limpo (181.947)
  - MFFI Test-Hard INTEGRAL (181.947)
  - DF-40 Protocolo 1 (11.146)
  - Celeb-DF v2 (Frame + Vídeo AUC/Recall)
  - FaceForensics++ c23 (Frame + Vídeo AUC/Recall)

Salva as métricas em models/<family>/srm_only/finetune_robust/seed_<seed>/results/ (mantendo /media/ssd2 read-only).
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))
os.environ.setdefault("TCC_DATA_ROOT", str(ROOT_DIR / "data"))
os.environ.setdefault("TCC_DATASET_ROOT", "/media/ssd2/lucas.ocunha/datasets/phase1")
os.environ.setdefault("TCC_MODELS_ROOT", str(ROOT_DIR / "models"))

from scripts.train_robust_fourier import (  # noqa: E402
    RobustFourierDataset,
    RunShim,
    eval_celeb_df,
    eval_df40,
    eval_ffpp,
    eval_test_d,
)
from src.data.paths import data_root, models_root, phase1_split_root  # noqa: E402
from src.models.registry import get_model_spec  # noqa: E402
from src.pipelines.checkpoints import _save_results  # noqa: E402
from src.pipelines.config import load_config  # noqa: E402
from src.pipelines.evaluation import best_threshold, binary_metrics, evaluate_classifier  # noqa: E402

SSD2_MODELS = Path("/media/ssd2/lucas.ocunha/models-tcc")

TARGETS = [
    ("dino", "srm_only", "finetune_robust", 2024),
    ("resnet", "srm_only", "finetune_robust", 7),
]


def eval_one(family: str, mode: str, regime: str, seed: int, batch_size: int, num_workers: int, device: torch.device) -> None:
    ckpt_path = SSD2_MODELS / family / mode / regime / f"seed_{seed}" / "weights" / "best.pth"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint não encontrado: {ckpt_path}")

    out_dir = models_root() / family / mode / regime / f"seed_{seed}"
    (out_dir / "results").mkdir(parents=True, exist_ok=True)

    print("=" * 80, flush=True)
    print(f"🔍 BLOCO 2A: Avaliando {family}/{mode}/{regime}/seed_{seed} (integral 5 benchmarks)", flush=True)
    print(f"   Checkpoint (read-only): {ckpt_path}", flush=True)
    print(f"   Saída local:            {out_dir / 'results'}", flush=True)
    print("=" * 80, flush=True)

    cfg = load_config(ROOT_DIR / "configs" / f"{family}.yaml", {
        "model_family": family,
        "fourier_mode": mode,
        "regime": regime,
        "seed": seed,
        "batch_size": batch_size,
        "num_workers": num_workers,
    })
    spec = get_model_spec(family)
    model = spec.build(cfg).to(device).eval()

    raw = torch.load(ckpt_path, map_location=device, weights_only=False)
    sd = raw["model_state_dict"] if isinstance(raw, dict) and "model_state_dict" in raw else raw
    model.load_state_dict(sd, strict=True)

    raw_dir = data_root() / cfg.data_split_dir
    val_ds = RobustFourierDataset(raw_dir / "val.csv", phase1_split_root("val"), fourier_mode=mode, image_size=cfg.image_size, is_train=False)
    test_ds = RobustFourierDataset(raw_dir / "test.csv", phase1_split_root("test"), fourier_mode=mode, image_size=cfg.image_size, is_train=False)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)

    # 1. Val (limiar Youden)
    val_raw = evaluate_classifier(
        model, val_loader, nn.CrossEntropyLoss(), device,
        threshold=0.5, use_amp=True, desc=f"{family}/{mode} val",
    )
    val_thr, _ = best_threshold(val_raw["y_true"], val_raw["probs"], metric="youden")
    val_metrics = binary_metrics(
        val_raw["y_true"], val_raw["probs"], threshold=val_thr,
        loss=val_raw.get("loss"), logits=val_raw.get("logits"), ids=val_raw.get("ids"),
    )
    shim = RunShim(out_dir, family, mode, regime, seed, val_thr)
    _save_results(shim, "val", val_metrics)

    # 2. Test Limpo (181.947)
    test_metrics = evaluate_classifier(
        model, test_loader, nn.CrossEntropyLoss(), device,
        threshold=val_thr, use_amp=True, desc=f"{family}/{mode} test",
    )
    _save_results(shim, "test", test_metrics)

    # 3. Test-Hard INTEGRAL (181.947), DF-40 P1, Celeb-DF v2, FF++ c23
    row_d = eval_test_d(model, family, mode, regime, seed, out_dir, cfg.image_size, batch_size, num_workers, device, val_thr, data_limit=None)
    row_df40 = eval_df40(model, family, mode, regime, seed, out_dir, cfg.image_size, batch_size, num_workers, device, val_thr, data_limit=None)
    row_celeb = eval_celeb_df(model, family, mode, out_dir, cfg.image_size, batch_size, num_workers, device, val_thr, data_limit=None)
    row_ffpp = eval_ffpp(model, family, mode, out_dir, cfg.image_size, batch_size, num_workers, device, val_thr, data_limit=None)

    print(
        f"✅ {family}/{mode}/s{seed}: "
        f"Val={val_metrics['auc']*100:.2f}% (thr={val_thr:.3f}) | "
        f"Clean={test_metrics['auc']*100:.2f}% | "
        f"Hard182k={row_d['auc']*100:.2f}% | "
        f"DF40={row_df40['auc']*100:.2f}% | "
        f"CelebV={row_celeb['video_auc']*100:.2f}% | "
        f"FF++V={row_ffpp['video_auc']*100:.2f}%",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=6)
    args = parser.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    for fam, mode, reg, seed in TARGETS:
        eval_one(fam, mode, reg, seed, args.batch_size, args.num_workers, device)


if __name__ == "__main__":
    main()
