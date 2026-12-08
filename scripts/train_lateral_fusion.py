#!/usr/bin/env python3
"""Treinamento e Avaliação de Fusão Lateral (Zero-Conv / FiLM) sobre DINOv3 RGB† Congelado.

Preserva 100% do backbone DINOv3 ConvNeXt-Base treinado no protocolo robusto (RGB†)
e treina apenas o ramo auxiliar forense (Fourier + SRM) + blocos de fusão multi-escala.

Na Epoch 0 (antes de 1 passo de gradiente), avalia o modelo inicial como controle exato
para confirmar equivalência com o baseline RGB† e medir o ganho causal puro da fusão.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image, ImageFile
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

ImageFile.LOAD_TRUNCATED_IMAGES = True

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))
os.environ.setdefault("TCC_DATA_ROOT", str(ROOT_DIR / "data"))
os.environ.setdefault("TCC_DATASET_ROOT", "/media/ssd2/lucas.ocunha/datasets/phase1")
os.environ.setdefault("TCC_MODELS_ROOT", str(ROOT_DIR / "models"))

from src.data.paths import data_root, models_root, phase1_split_root
from src.forensics.gpu_aux_transforms import (
    AUX_CHANNELS,
    CleanRGBTransform,
    RobustRGBTransform,
)
from src.models.lateral_fusion import LateralFusionDINOv3, build_lateral_fusion_model
from src.pipelines.training import seed_everything

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("train_lateral")

MODELS_TCC_ROOT = Path("/media/ssd2/lucas.ocunha/models-tcc")
DEFAULT_BASE_CKPT_DIR = MODELS_TCC_ROOT / "dino" / "none" / "finetune_robust"


def _first_existing(rel: str) -> Path:
    p1 = MODELS_TCC_ROOT / rel
    if p1.exists():
        return p1
    p2 = ROOT_DIR / "models" / rel
    if p2.exists():
        return p2
    return p1


def resolve_default_checkpoint(family: str, base_mode: str, seed: int) -> Path:
    """Resolve automaticamente o melhor checkpoint base congelado para (family, base_mode, seed)."""
    if family == "dino" and base_mode == "rgb":
        return _first_existing(f"dino/none/finetune_robust/seed_{seed}/weights/best.pth")
    if family == "clip" and base_mode == "rgb":
        return _first_existing(f"clip/none/finetune_robust/seed_{seed}/weights/best.pth")
    if family == "resnet" and base_mode == "srm_only":
        return _first_existing(f"resnet/srm_only/finetune_robust/seed_{seed}/weights/best.pth")
    if family == "dino" and base_mode == "srm_only":
        return _first_existing(f"dino/srm_only/finetune_robust/seed_{seed}/weights/best.pth")
    if family == "dino" and base_mode == "fft_mag":
        return _first_existing(f"dino/magnitude/finetune/seed_{seed}/weights/best.pth")
    if family == "dino" and base_mode == "fft_highpass":
        return _first_existing(f"dino/frequency_3/finetune/seed_{seed}/weights/best.pth")
    if family == "dino" and base_mode == "fourier_all_srm":
        return _first_existing(f"dino/srm_only_fourier_all/finetune_robust/seed_{seed}/weights/best.pth")
    raise ValueError(
        f"Sem checkpoint padrão mapeado para family={family!r}, base_mode={base_mode!r}. Passe --base_checkpoint."
    )


class RawRGBDataset(Dataset):
    """Dataset leve que retorna RGB bruto [0, 1]; FFT e SRM rodam em batch na GPU."""

    def __init__(
        self,
        csv_path: Path,
        images_dir: Path,
        image_size: int = 224,
        is_train: bool = True,
        data_limit: Optional[int] = None,
    ):
        self.images_dir = images_dir
        self.is_train = is_train

        self.df = pd.read_csv(csv_path)
        self.df.columns = self.df.columns.str.strip()
        if data_limit is not None and data_limit > 0:
            self.df = self.df.head(data_limit)

        self.transform = (
            RobustRGBTransform(image_size=image_size)
            if is_train
            else CleanRGBTransform(image_size=image_size)
        )

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int, int]:
        row = self.df.iloc[idx]
        img_name = str(row.iloc[0])
        label = int(row.iloc[1])

        img_path = Path(img_name)
        if not img_path.is_absolute():
            img_path = self.images_dir / img_path

        try:
            with Image.open(img_path) as im:
                tensor = self.transform(im.convert("RGB"))
        except Exception:
            return self.__getitem__((idx + 1) % len(self))

        return tensor, label, idx


def _balanced_sampler(dataset: RawRGBDataset, seed: int) -> WeightedRandomSampler:
    labels = dataset.df.iloc[:, 1].astype(int).to_numpy()
    counts = np.bincount(labels, minlength=2)
    w = np.divide(1.0, counts, out=np.zeros(2, dtype=float), where=counts > 0)
    sw = torch.as_tensor(w[labels], dtype=torch.double)
    return WeightedRandomSampler(
        sw, len(sw), replacement=True, generator=torch.Generator().manual_seed(seed)
    )


def compute_metrics(y_true: np.ndarray, probs: np.ndarray, threshold: float = 0.5) -> Dict:
    if np.isnan(probs).any():
        probs = np.nan_to_num(probs, nan=0.5)
    y_pred = (probs >= threshold).astype(int)
    auc = float(roc_auc_score(y_true, probs)) if len(np.unique(y_true)) > 1 else 0.5
    acc = float(accuracy_score(y_true, y_pred))
    prec = float(precision_score(y_true, y_pred, zero_division=0))
    rec = float(recall_score(y_true, y_pred, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    spec = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0

    return {
        "auc": auc,
        "acc": acc,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "specificity": spec,
        "threshold": threshold,
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),
    }


def find_best_threshold(y_true: np.ndarray, probs: np.ndarray) -> float:
    thresholds = np.linspace(0.05, 0.95, 91)
    best_f1 = -1.0
    best_th = 0.5
    for th in thresholds:
        preds = (probs >= th).astype(int)
        score = f1_score(y_true, preds, zero_division=0)
        if score > best_f1:
            best_f1 = score
            best_th = float(th)
    return best_th


def save_trainable_checkpoint(
    model: LateralFusionDINOv3,
    path: Path,
    meta: Dict,
) -> None:
    trainable_keys = {k for k, p in model.named_parameters() if p.requires_grad}
    sd = {k: v.detach().cpu() for k, v in model.state_dict().items() if k in trainable_keys}
    payload = {
        **meta,
        "trainable_state_dict": sd,
    }
    torch.save(payload, path)


def load_trainable_checkpoint(model: LateralFusionDINOv3, path: Path, device: torch.device) -> Dict:
    payload = torch.load(path, map_location=device, weights_only=False)
    sd = payload["trainable_state_dict"]
    missing, unexpected = model.load_state_dict(sd, strict=False)
    # Verifica que nenhuma chave inesperada surgiu e que todos os pesos treináveis foram carregados
    if unexpected:
        raise RuntimeError(f"Chaves inesperadas ao carregar checkpoint: {unexpected}")
    trainable_keys = {k for k, p in model.named_parameters() if p.requires_grad}
    missing_trainable = [k for k in missing if k in trainable_keys]
    if missing_trainable:
        raise RuntimeError(f"Chaves treináveis faltando no checkpoint: {missing_trainable}")
    return payload


def evaluate_model(
    model: LateralFusionDINOv3,
    loader: DataLoader,
    device: torch.device,
    threshold: Optional[float] = None,
) -> Tuple[Dict, np.ndarray, np.ndarray, Dict[str, Dict[str, float]]]:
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


def _format_diag_summary(fusion_mode: str, diag: Dict[str, Dict[str, float]]) -> str:
    parts = []
    for st, vals in diag.items():
        if fusion_mode == "zero_conv":
            parts.append(f"{st}: r={vals['rel_injection_ratio']:.3f}")
        else:
            parts.append(
                f"{st}: |dg|={vals['mean_abs_delta_gamma']:.3f}, |b|={vals['mean_abs_beta']:.3f}"
            )
    return " | ".join(parts)


def train_lateral(
    fusion_mode: str = "zero_conv",
    aux_mode: str = "fourier_all_srm",
    seed: int = 42,
    family: str = "dino",
    base_mode: str = "rgb",
    base_checkpoint: Optional[str] = None,
    epochs: int = 8,
    batch_size: int = 64,
    aux_lr: float = 5e-4,
    head_lr: float = 1e-4,
    weight_decay: float = 1e-2,
    aux_dropout: float = 0.1,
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
        else resolve_default_checkpoint(family, base_mode, seed)
    )

    if family == "dino" and base_mode == "rgb":
        exp_name = f"lateral_{fusion_mode}_{aux_mode}"
    elif base_mode == "rgb":
        exp_name = f"lateral_{family}_{fusion_mode}_{aux_mode}"
    else:
        exp_name = f"lateral_{family}_{base_mode}_{fusion_mode}_{aux_mode}"

    regime = "finetune_robust"
    base_out = output_root if output_root is not None else models_root()
    output_dir = base_out / exp_name / regime / f"seed_{seed}"
    weights_dir = output_dir / "weights"
    results_dir = output_dir / "results"
    weights_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 84)
    print(f"🚀 FUSÃO LATERAL [{family.upper()} base={base_mode}] CONGELADO: {fusion_mode.upper()} | Aux: {aux_mode} | Seed: {seed}")
    print(f"   Checkpoint Base: {ckpt_path}")
    print(f"   Epochs: {epochs} | Batch: {batch_size} | Aux LR: {aux_lr} | Head LR: {head_lr} | FreezeHead: {freeze_head}")
    print("=" * 84)

    device = torch.device(device_str if torch.cuda.is_available() else "cpu")
    seed_everything(seed)

    model = build_lateral_fusion_model(
        family=family,  # type: ignore[arg-type]
        base_mode=base_mode,  # type: ignore[arg-type]
        aux_mode=aux_mode,  # type: ignore[arg-type]
        fusion_mode=fusion_mode,  # type: ignore[arg-type]
        checkpoint_path=ckpt_path,
        freeze_head=freeze_head,
        aux_dropout=aux_dropout,
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters()) / 1e6
    train_params = sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6
    logger.info(
        f"Modelo instanciado: {total_params:.2f}M total | {train_params:.2f}M treináveis "
        f"({100.0 * train_params / total_params:.2f}%)"
    )

    # Datasets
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
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size * 2,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size * 2,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin,
    )

    # Avaliação controle na Epoch 0 (equivalência exata ao DINOv3 RGB† congelado)
    t_ep0 = time.time()
    ep0_metrics, _, _, ep0_diag = evaluate_model(model, val_loader, device)
    logger.info(
        f"Epoch 00 (Controle RGB†) ({time.time() - t_ep0:.1f}s) | "
        f"Val AUC: {ep0_metrics['auc'] * 100:.2f}% | Val Acc: {ep0_metrics['acc'] * 100:.2f}% | "
        f"Diag: [{_format_diag_summary(fusion_mode, ep0_diag)}]"
    )
    ckpt_meta = {
        "family": family,
        "base_mode": base_mode,
        "fusion_mode": fusion_mode,
        "aux_mode": aux_mode,
        "seed": seed,
        "base_checkpoint": str(ckpt_path),
        "freeze_head": freeze_head,
    }
    # best.pth é selecionado entre as épocas efetivamente treinadas (epoch >= 1)
    # para nunca mascarar o efeito real do ramo auxiliar caindo de volta em r=0.
    best_val_auc = -1.0
    best_val_th = ep0_metrics["threshold"]
    best_epoch = 0

    # Otimizador + Cosine Annealing com warmup linear curto (10% da 1ª época)
    param_groups = model.trainable_parameter_groups(
        aux_lr=aux_lr, head_lr=head_lr, weight_decay=weight_decay
    )
    optimizer = AdamW(param_groups)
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

        val_metrics, _, _, val_diag = evaluate_model(model, val_loader, device)
        val_auc = val_metrics["auc"]
        val_acc = val_metrics["acc"]
        val_th = val_metrics["threshold"]
        ep_time = time.time() - ep_start
        is_best = val_auc > best_val_auc

        logger.info(
            f"Epoch {epoch:02d}/{epochs:02d} ({ep_time:.1f}s) | Val AUC: {val_auc * 100:.2f}% "
            f"(ΔEp0: {(val_auc - ep0_metrics['auc']) * 100:+.2f} pp) | Val Acc: {val_acc * 100:.2f}% | "
            f"Diag: [{_format_diag_summary(fusion_mode, val_diag)}]"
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

    total_train_min = (time.time() - t0) / 60.0
    logger.info(
        f"Treinamento concluído em {total_train_min:.1f} min. "
        f"Melhor Val AUC: {best_val_auc * 100:.2f}% (Epoch {best_epoch}, Controle Ep0: {ep0_metrics['auc'] * 100:.2f}%)"
    )

    # Avaliação Final com Melhores Pesos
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

    # 1. Teste Limpo
    test_metrics, _, _, test_diag = evaluate_model(model, test_loader, device, threshold=best_val_th)
    pd.DataFrame(
        [{"model": exp_name, "fusion_mode": fusion_mode, "aux_mode": aux_mode, "regime": regime, "seed": seed, "split": "test", **test_metrics}]
    ).to_csv(results_dir / "metrics_test.csv", index=False)
    diag_report["test_clean"] = test_diag

    # 2. Teste Hard (test_d — INTEGRAL 181.947 imagens por padrão)
    test_d_csv = raw_dir / "test.csv"
    test_d_dir = Path("/media/ssd2/lucas.ocunha/datasets/phase1/test_d")
    test_d_auc = 0.0
    if test_d_dir.exists():
        ds_d = RawRGBDataset(test_d_csv, test_d_dir, is_train=False, data_limit=data_limit)
        loader_d = DataLoader(ds_d, batch_size=batch_size * 2, shuffle=False, num_workers=num_workers, pin_memory=pin)
        d_metrics, _, _, d_diag = evaluate_model(model, loader_d, device, threshold=best_val_th)
        test_d_auc = d_metrics["auc"]
        pd.DataFrame(
            [{"model": exp_name, "fusion_mode": fusion_mode, "aux_mode": aux_mode, "regime": regime, "seed": seed, "split": "test_d", **d_metrics}]
        ).to_csv(results_dir / "metrics_test_d.csv", index=False)
        diag_report["test_hard"] = d_diag

    # 3. DF-40
    df40_csv = data_root() / "df40" / "test.csv"
    df40_auc = 0.0
    if df40_csv.exists():
        ds_df40 = RawRGBDataset(df40_csv, Path(""), is_train=False, data_limit=data_limit)
        loader_df40 = DataLoader(ds_df40, batch_size=batch_size * 2, shuffle=False, num_workers=num_workers, pin_memory=pin)
        df40_metrics, _, _, df40_diag = evaluate_model(model, loader_df40, device, threshold=best_val_th)
        df40_auc = df40_metrics["auc"]
        pd.DataFrame(
            [{"model": exp_name, "fusion_mode": fusion_mode, "aux_mode": aux_mode, "regime": regime, "seed": seed, "split": "df40", **df40_metrics}]
        ).to_csv(results_dir / "metrics_df40.csv", index=False)
        diag_report["df40"] = df40_diag

    # 4. Celeb-DF v2
    celeb_csv = data_root() / "celeb_df" / "test.csv"
    crops_dir = Path("/media/ssd2/lucas.ocunha/datasets/celeb_df_crops")
    celeb_vid_auc = 0.0
    if celeb_csv.exists() and crops_dir.exists():
        ds_c = RawRGBDataset(celeb_csv, crops_dir, is_train=False, data_limit=data_limit)
        loader_c = DataLoader(ds_c, batch_size=batch_size * 2, shuffle=False, num_workers=num_workers, pin_memory=pin)
        c_metrics, _, p_c, c_diag = evaluate_model(model, loader_c, device, threshold=best_val_th)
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
        f_metrics, _, p_f, f_diag = evaluate_model(model, loader_f, device, threshold=best_val_th)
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

    summary = {
        "model": exp_name,
        "fusion_mode": fusion_mode,
        "aux_mode": aux_mode,
        "seed": seed,
        "best_epoch": best_epoch,
        "ep0_val_auc": ep0_metrics["auc"] * 100.0,
        "val_auc": best_val_auc * 100.0,
        "test_auc": test_metrics["auc"] * 100.0,
        "test_d_auc": test_d_auc * 100.0,
        "gap": (test_metrics["auc"] - test_d_auc) * 100.0,
        "df40_auc": df40_auc * 100.0,
        "celeb_vid_auc": celeb_vid_auc * 100.0,
        "ffpp_vid_auc": ffpp_vid_auc * 100.0,
    }

    print("\n" + "=" * 84)
    print(f"✅ RESULTADOS CONCLUÍDOS: {exp_name} (Seed {seed} | Best Epoch {best_epoch})")
    print(f"   Val AUC (Ep0→Best): {summary['ep0_val_auc']:.2f}% → {summary['val_auc']:.2f}%")
    print(f"   Test Limpo AUC:     {summary['test_auc']:.2f}%")
    print(f"   Test-Hard AUC:      {summary['test_d_auc']:.2f}%")
    print(f"   Gap ΔAUC:           {summary['gap']:.2f}%")
    print(f"   DF-40 AUC (P1):     {summary['df40_auc']:.2f}%")
    print(f"   Celeb-DF Vídeo:     {summary['celeb_vid_auc']:.2f}%")
    print(f"   FF++ c23 Vídeo:     {summary['ffpp_vid_auc']:.2f}%")
    print("=" * 84)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Fusão Lateral (Zero-Conv / FiLM) sobre backbone congelado (DINOv3/CLIP/ResNet).")
    parser.add_argument("--family", type=str, default="dino", choices=["dino", "clip", "resnet"])
    parser.add_argument("--base_mode", type=str, default="rgb", choices=list(AUX_CHANNELS.keys()))
    parser.add_argument("--fusion_mode", type=str, default="zero_conv", choices=["zero_conv", "film"])
    parser.add_argument("--aux_mode", type=str, default="fourier_all_srm", choices=list(AUX_CHANNELS.keys()))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--base_checkpoint", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--aux_lr", type=float, default=5e-4)
    parser.add_argument("--head_lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-2)
    parser.add_argument("--aux_dropout", type=float, default=0.1)
    parser.add_argument("--freeze_head", action="store_true")
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--num_workers", type=int, default=6)
    parser.add_argument("--data_limit", type=int, default=None)
    parser.add_argument("--output_root", type=str, default=None)

    args = parser.parse_args()
    train_lateral(
        fusion_mode=args.fusion_mode,
        aux_mode=args.aux_mode,
        seed=args.seed,
        family=args.family,
        base_mode=args.base_mode,
        base_checkpoint=args.base_checkpoint,
        epochs=args.epochs,
        batch_size=args.batch_size,
        aux_lr=args.aux_lr,
        head_lr=args.head_lr,
        weight_decay=args.weight_decay,
        aux_dropout=args.aux_dropout,
        freeze_head=args.freeze_head,
        patience=args.patience,
        num_workers=args.num_workers,
        data_limit=args.data_limit,
        output_root=Path(args.output_root) if args.output_root else None,
    )


if __name__ == "__main__":
    main()
