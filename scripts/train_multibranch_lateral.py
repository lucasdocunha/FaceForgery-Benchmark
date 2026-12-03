#!/usr/bin/env python3
"""Treinamento e Avaliação de Fusão Lateral Multi-Ramo Desacoplada (Parallel Zero-Conv)."""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import ImageFile
from sklearn.metrics import roc_auc_score
from torch.optim import AdamW
from torch.utils.data import DataLoader

ImageFile.LOAD_TRUNCATED_IMAGES = True

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))
os.environ.setdefault("TCC_DATA_ROOT", str(ROOT_DIR / "data"))
os.environ.setdefault("TCC_DATASET_ROOT", "/media/ssd2/lucas.ocunha/datasets/phase1")
os.environ.setdefault("TCC_MODELS_ROOT", str(ROOT_DIR / "models"))

from scripts.train_lateral_fusion import (
    RawRGBDataset,
    _balanced_sampler,
    compute_metrics,
    find_best_threshold,
    load_trainable_checkpoint,
    resolve_default_checkpoint,
    save_trainable_checkpoint,
)
from src.data.paths import data_root, models_root, phase1_split_root
from src.forensics.gpu_aux_transforms import AUX_CHANNELS
from src.models.multibranch_lateral import build_multibranch_lateral
from src.pipelines.training import seed_everything

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("train_multibranch")

SHORT_BRANCH = {
    "fft_mag": "mag",
    "fft_highpass": "hp",
    "fft_phase": "phase",
    "srm_only": "srm",
}


def evaluate_multibranch(model, loader: DataLoader, device: torch.device, threshold: Optional[float] = None):
    model.eval()
    model.reset_diagnostics()
    y_trues: List[int] = []
    p_fakes: List[float] = []

    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16

    with torch.no_grad():
        for batch in loader:
            x, y = batch[0].to(device, non_blocking=True), batch[1]
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=device.type == "cuda"):
                logits = model(x)
            probs = torch.softmax(logits.float(), dim=-1)[:, 1].cpu().numpy()
            y_trues.extend(y.numpy().tolist())
            p_fakes.extend(probs.tolist())

    y_arr = np.array(y_trues)
    p_arr = np.array(p_fakes)
    th = find_best_threshold(y_arr, p_arr) if threshold is None else threshold
    metrics = compute_metrics(y_arr, p_arr, threshold=th)
    diag = model.get_fusion_diagnostics()
    return metrics, y_arr, p_arr, diag


def _format_mb_diag(diag: Dict[str, Dict[str, Dict[str, float]]]) -> str:
    parts = []
    for b, st_map in diag.items():
        avg_r = float(np.mean([v["rel_injection_ratio"] for v in st_map.values()]))
        max_r = float(np.max([v["rel_injection_ratio"] for v in st_map.values()]))
        parts.append(f"{SHORT_BRANCH.get(b, b)}: avg={avg_r:.3f}/max={max_r:.3f}")
    return " | ".join(parts)


def train_multibranch(
    family: str = "clip",
    branches: Sequence[str] = ("fft_mag", "srm_only"),
    seed: int = 42,
    base_checkpoint: Optional[str] = None,
    epochs: int = 8,
    batch_size: int = 64,
    aux_lr: float = 5e-4,
    head_lr: float = 1e-4,
    weight_decay: float = 1e-2,
    branch_dropout: float = 0.15,
    freeze_head: bool = False,
    patience: int = 3,
    num_workers: int = 6,
    device_str: str = "cuda:0",
    data_limit: Optional[int] = None,
    output_root: Optional[Path] = None,
) -> Dict:
    ckpt_path = (
        Path(base_checkpoint)
        if base_checkpoint is not None
        else resolve_default_checkpoint(family, "rgb", seed)
    )
    branch_tag = "_".join(SHORT_BRANCH.get(b, b) for b in branches)
    exp_name = f"lateral_{family}_mb{len(branches)}_{branch_tag}"
    regime = "finetune_robust"

    base_out = output_root if output_root is not None else models_root()
    output_dir = base_out / exp_name / regime / f"seed_{seed}"
    weights_dir = output_dir / "weights"
    results_dir = output_dir / "results"
    weights_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 86)
    print(f"🚀 MULTI-BRANCH ZERO-CONV [{family.upper()} RGB†]: {list(branches)} | Seed: {seed}")
    print(f"   Exp: {exp_name} | Checkpoint Base: {ckpt_path}")
    print(f"   Epochs: {epochs} | Batch: {batch_size} | Aux LR: {aux_lr} | Head LR: {head_lr} | BranchDrop: {branch_dropout}")
    print("=" * 86)

    device = torch.device(device_str if torch.cuda.is_available() else "cpu")
    seed_everything(seed)

    model = build_multibranch_lateral(
        family=family,  # type: ignore[arg-type]
        branch_modes=branches,  # type: ignore[arg-type]
        checkpoint_path=ckpt_path,
        freeze_head=freeze_head,
        branch_dropout=branch_dropout,
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters()) / 1e6
    train_params = sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6
    logger.info(
        f"Modelo instanciado: {total_params:.2f}M total | {train_params:.2f}M treináveis "
        f"({100.0 * train_params / total_params:.2f}%) | {len(branches)} ramos paralelos"
    )

    raw_dir = data_root() / "raw"
    train_ds = RawRGBDataset(raw_dir / "train.csv", phase1_split_root("train"), is_train=True, data_limit=data_limit)
    val_ds = RawRGBDataset(raw_dir / "val.csv", phase1_split_root("val"), is_train=False, data_limit=data_limit)
    test_ds = RawRGBDataset(raw_dir / "test.csv", phase1_split_root("test"), is_train=False, data_limit=data_limit)

    pin = device.type == "cuda"
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        sampler=_balanced_sampler(train_ds, seed),
        num_workers=num_workers,
        pin_memory=pin,
        persistent_workers=num_workers > 0,
    )
    val_loader = DataLoader(val_ds, batch_size=batch_size * 2, shuffle=False, num_workers=num_workers, pin_memory=pin)
    test_loader = DataLoader(test_ds, batch_size=batch_size * 2, shuffle=False, num_workers=num_workers, pin_memory=pin)

    # Controle exato na Epoch 0
    t_ep0 = time.time()
    ep0_metrics, _, _, ep0_diag = evaluate_multibranch(model, val_loader, device)
    logger.info(
        f"Epoch 00 (Controle RGB†) ({time.time() - t_ep0:.1f}s) | "
        f"Val AUC: {ep0_metrics['auc'] * 100:.2f}% | Val Acc: {ep0_metrics['acc'] * 100:.2f}% | "
        f"Diag: [{_format_mb_diag(ep0_diag)}]"
    )

    ckpt_meta = {
        "family": family,
        "fusion_mode": "multibranch_zero_conv",
        "branches": list(branches),
        "seed": seed,
        "base_checkpoint": str(ckpt_path),
        "freeze_head": freeze_head,
    }
    best_val_auc = -1.0
    best_val_th = ep0_metrics["threshold"]
    best_epoch = 0

    optimizer = AdamW(model.trainable_parameter_groups(aux_lr=aux_lr, head_lr=head_lr, weight_decay=weight_decay))
    criterion = nn.CrossEntropyLoss()

    total_steps = max(1, epochs * len(train_loader))
    warmup_steps = max(1, int(0.1 * len(train_loader)))

    def lr_lambda(step_idx: int) -> float:
        if step_idx < warmup_steps:
            return float(step_idx + 1) / float(warmup_steps)
        progress = float(step_idx - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)

    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    use_scaler = device.type == "cuda" and not use_bf16
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    stale = 0
    num_batches = len(train_loader)
    log_interval = max(1, num_batches // 4)
    trainable_params = [p for p in model.parameters() if p.requires_grad]

    t0 = time.time()
    for epoch in range(1, epochs + 1):
        ep_start = time.time()
        model.train()
        train_losses: List[float] = []

        for step, (x, y, _) in enumerate(train_loader, 1):
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=device.type == "cuda"):
                logits = model(x)
                loss = criterion(logits, y)

            if use_scaler:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                optimizer.step()

            scheduler.step()
            train_losses.append(float(loss.detach().item()))

            if step % log_interval == 0 or step == num_batches:
                pct = 100.0 * step / num_batches
                cur_lr = optimizer.param_groups[0]["lr"]
                logger.info(
                    f"Epoch {epoch:02d}/{epochs:02d} | Step {step:04d}/{num_batches:04d} ({pct:5.1f}%) | "
                    f"Loss: {train_losses[-1]:.4f} (Avg: {np.mean(train_losses):.4f}) | LR: {cur_lr:.2e}"
                )

        val_metrics, _, _, val_diag = evaluate_multibranch(model, val_loader, device)
        val_auc = val_metrics["auc"]
        val_acc = val_metrics["acc"]
        val_th = val_metrics["threshold"]
        ep_time = time.time() - ep_start
        is_best = val_auc > best_val_auc

        logger.info(
            f"Epoch {epoch:02d}/{epochs:02d} ({ep_time:.1f}s) | Val AUC: {val_auc * 100:.2f}% "
            f"(ΔEp0: {(val_auc - ep0_metrics['auc']) * 100:+.2f} pp) | Val Acc: {val_acc * 100:.2f}% | "
            f"Diag: [{_format_mb_diag(val_diag)}]"
            + (" [*BEST*]" if is_best else "")
        )

        if is_best:
            best_val_auc = val_auc
            best_val_th = val_th
            best_epoch = epoch
            stale = 0
            save_trainable_checkpoint(
                model,
                weights_dir / "best.pth",
                {**ckpt_meta, "epoch": epoch, "val_auc": best_val_auc, "val_threshold": best_val_th},
            )
        else:
            stale += 1

        if stale >= patience:
            logger.info(f"Early stopping disparado após época {epoch} (melhor: época {best_epoch}).")
            break

    logger.info(
        f"Treinamento concluído em {(time.time() - t0) / 60.0:.1f} min. "
        f"Melhor Val AUC: {best_val_auc * 100:.2f}% (Epoch {best_epoch}, Controle Ep0: {ep0_metrics['auc'] * 100:.2f}%)"
    )

    load_trainable_checkpoint(model, weights_dir / "best.pth", device)
    model.eval()

    diag_report: Dict[str, Dict] = {
        "meta": {
            **ckpt_meta,
            "best_epoch": best_epoch,
            "ep0_val_auc": ep0_metrics["auc"],
            "best_val_auc": best_val_auc,
            "trainable_params_m": round(train_params, 3),
        }
    }

    # 1. Test Limpo
    test_metrics, _, _, test_diag = evaluate_multibranch(model, test_loader, device, threshold=best_val_th)
    pd.DataFrame([{"model": exp_name, "family": family, "branches": "+".join(branches), "seed": seed, "split": "test", **test_metrics}]).to_csv(
        results_dir / "metrics_test.csv", index=False
    )
    diag_report["test_clean"] = test_diag

    # 2. Test-Hard (test_d)
    test_d_dir = Path("/media/ssd2/lucas.ocunha/datasets/phase1/test_d")
    test_d_auc = 0.0
    if test_d_dir.exists():
        eff_limit = data_limit if data_limit is not None else 5000
        ds_d = RawRGBDataset(raw_dir / "test.csv", test_d_dir, is_train=False, data_limit=eff_limit)
        loader_d = DataLoader(ds_d, batch_size=batch_size * 2, shuffle=False, num_workers=num_workers, pin_memory=pin)
        d_metrics, _, _, d_diag = evaluate_multibranch(model, loader_d, device, threshold=best_val_th)
        test_d_auc = d_metrics["auc"]
        pd.DataFrame([{"model": exp_name, "family": family, "branches": "+".join(branches), "seed": seed, "split": "test_d", **d_metrics}]).to_csv(
            results_dir / "metrics_test_d.csv", index=False
        )
        diag_report["test_hard"] = d_diag

    # 3. DF-40
    df40_csv = data_root() / "df40" / "test.csv"
    df40_auc = 0.0
    if df40_csv.exists():
        ds_df40 = RawRGBDataset(df40_csv, Path(""), is_train=False, data_limit=data_limit)
        loader_df40 = DataLoader(ds_df40, batch_size=batch_size * 2, shuffle=False, num_workers=num_workers, pin_memory=pin)
        df40_metrics, _, _, df40_diag = evaluate_multibranch(model, loader_df40, device, threshold=best_val_th)
        df40_auc = df40_metrics["auc"]
        pd.DataFrame([{"model": exp_name, "family": family, "branches": "+".join(branches), "seed": seed, "split": "df40", **df40_metrics}]).to_csv(
            results_dir / "metrics_df40.csv", index=False
        )
        diag_report["df40"] = df40_diag

    # 4. Celeb-DF v2
    celeb_csv = data_root() / "celeb_df" / "test.csv"
    crops_dir = Path("/media/ssd2/lucas.ocunha/datasets/celeb_df_crops")
    celeb_vid_auc = 0.0
    if celeb_csv.exists() and crops_dir.exists():
        ds_c = RawRGBDataset(celeb_csv, crops_dir, is_train=False, data_limit=data_limit)
        loader_c = DataLoader(ds_c, batch_size=batch_size * 2, shuffle=False, num_workers=num_workers, pin_memory=pin)
        c_metrics, _, p_c, c_diag = evaluate_multibranch(model, loader_c, device, threshold=best_val_th)
        df_meta = pd.read_csv(celeb_csv)
        if data_limit is not None and data_limit > 0:
            df_meta = df_meta.head(data_limit)
        df_meta["prob_fake"] = p_c
        video_df = df_meta.groupby("video_id").agg({"target": "first", "prob_fake": "mean"}).reset_index()
        celeb_vid_auc = (
            float(roc_auc_score(video_df["target"].to_numpy().astype(int), video_df["prob_fake"].to_numpy()))
            if len(np.unique(video_df["target"])) > 1
            else 0.5
        )
        c_metrics["video_auc"] = celeb_vid_auc
        pd.DataFrame([c_metrics]).to_csv(results_dir / "metrics_celeb_df.csv", index=False)
        diag_report["celeb_df"] = c_diag

    # 5. FaceForensics++ c23
    ffpp_csv = data_root() / "ffpp" / "test.csv"
    ffpp_crops = Path("/media/ssd2/datasets/FaceForensics_crops")
    ffpp_vid_auc = 0.0
    if ffpp_csv.exists() and ffpp_crops.exists():
        ds_f = RawRGBDataset(ffpp_csv, ffpp_crops, is_train=False, data_limit=data_limit)
        loader_f = DataLoader(ds_f, batch_size=batch_size * 2, shuffle=False, num_workers=num_workers, pin_memory=pin)
        f_metrics, _, p_f, f_diag = evaluate_multibranch(model, loader_f, device, threshold=best_val_th)
        df_f = pd.read_csv(ffpp_csv)
        if data_limit is not None and data_limit > 0:
            df_f = df_f.head(data_limit)
        df_f["prob"] = p_f
        v_df = df_f.groupby(["video_id", "method"]).agg({"label": "first", "prob": "mean"}).reset_index()
        ffpp_vid_auc = (
            float(roc_auc_score(v_df["label"].to_numpy().astype(int), v_df["prob"].to_numpy()))
            if len(np.unique(v_df["label"])) > 1
            else 0.5
        )
        f_metrics["video_auc"] = ffpp_vid_auc
        pd.DataFrame([f_metrics]).to_csv(results_dir / "metrics_ffpp.csv", index=False)
        diag_report["ffpp"] = f_diag

    (results_dir / "fusion_diagnostics.json").write_text(json.dumps(diag_report, indent=2))

    print("\n" + "=" * 86)
    print(f"✅ RESULTADOS CONCLUÍDOS: {exp_name} (Seed {seed} | Best Epoch {best_epoch})")
    print(f"   Val AUC (Ep0→Best): {ep0_metrics['auc']*100:.2f}% → {best_val_auc*100:.2f}%")
    print(f"   Test Limpo AUC:     {test_metrics['auc']*100:.2f}%")
    print(f"   Test-Hard AUC:      {test_d_auc*100:.2f}%")
    print(f"   Gap ΔAUC:           {(test_metrics['auc'] - test_d_auc)*100:.2f}%")
    print(f"   DF-40 AUC (P1):     {df40_auc*100:.2f}%")
    print(f"   Celeb-DF Vídeo:     {celeb_vid_auc*100:.2f}%")
    print(f"   FF++ c23 Vídeo:     {ffpp_vid_auc*100:.2f}%")
    print("=" * 86)
    return diag_report["meta"]


def main() -> None:
    parser = argparse.ArgumentParser(description="Fusão Lateral Multi-Ramo Desacoplada (Parallel Zero-Conv).")
    parser.add_argument("--family", type=str, default="clip", choices=["clip", "dino"])
    parser.add_argument("--branches", nargs="+", required=True, choices=list(AUX_CHANNELS.keys()))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--base_checkpoint", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--aux_lr", type=float, default=5e-4)
    parser.add_argument("--head_lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-2)
    parser.add_argument("--branch_dropout", type=float, default=0.15)
    parser.add_argument("--freeze_head", action="store_true")
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--num_workers", type=int, default=6)
    parser.add_argument("--data_limit", type=int, default=None)
    parser.add_argument("--output_root", type=str, default=None)
    args = parser.parse_args()

    train_multibranch(
        family=args.family,
        branches=args.branches,
        seed=args.seed,
        base_checkpoint=args.base_checkpoint,
        epochs=args.epochs,
        batch_size=args.batch_size,
        aux_lr=args.aux_lr,
        head_lr=args.head_lr,
        weight_decay=args.weight_decay,
        branch_dropout=args.branch_dropout,
        freeze_head=args.freeze_head,
        patience=args.patience,
        num_workers=args.num_workers,
        data_limit=args.data_limit,
        output_root=Path(args.output_root) if args.output_root else None,
    )


if __name__ == "__main__":
    main()
