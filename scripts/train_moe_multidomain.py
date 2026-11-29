#!/usr/bin/env python3
"""Pipeline de Treinamento e Avaliação do Mixture of Experts (MoE) Multidomínio.

Treina do ZERO (scratch_robust) especialistas heterogêneos especializados em:
- Especialista 1: RGB Espacial (3 ch)
- Especialista 2: Magnitude FFT 2D (1 ch)
- Especialista 3: Resíduos SRM / PRNU (3 ch)
- Especialista 4: Passa-Alta FFT Circular (1 ch)
- Especialista 5: Fase FFT 2D (1 ch)
- Especialista 6: Bordas Laplaciano 2D (1 ch)

Com Roteamento Dinâmico (MoERouter) e Avaliação Extensiva em:
- Val, Teste Limpo, Teste Hard (test_d), DF-40, Celeb-DF v2 e FaceForensics++ c23.
"""

from __future__ import annotations

import argparse
import io
import json
import logging
import os
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))
os.environ.setdefault("TCC_DATA_ROOT", str(ROOT_DIR / "data"))
os.environ.setdefault("TCC_DATASET_ROOT", "/media/ssd2/lucas.ocunha/datasets/phase1")
os.environ.setdefault("TCC_MODELS_ROOT", str(ROOT_DIR / "models"))

from src.data.paths import data_root, models_root, phase1_split_root
from src.forensics.moe_transforms import (
    MultiDomainMoEAugment,
    MultiDomainMoEClean,
    get_total_channels,
)
from src.models.moe_multidomain import MultiDomainMoE, build_moe_multidomain
from src.pipelines.training import seed_everything

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("train_moe")


class RobustMoEDataset(Dataset):
    """Dataset para MoE Multidomínio que gera tensores multicomponente para cada especialista."""

    def __init__(
        self,
        csv_path: Path,
        images_dir: Path,
        num_experts: int = 3,
        image_size: int = 224,
        is_train: bool = True,
        data_limit: Optional[int] = None,
    ):
        self.images_dir = images_dir
        self.num_experts = num_experts
        self.is_train = is_train

        self.df = pd.read_csv(csv_path)
        self.df.columns = self.df.columns.str.strip()
        if data_limit is not None and data_limit > 0:
            self.df = self.df.head(data_limit)

        self.transform = (
            MultiDomainMoEAugment(image_size=image_size, num_experts=num_experts)
            if is_train
            else MultiDomainMoEClean(image_size=image_size, num_experts=num_experts)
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
                img = im.convert("RGB")
                tensor = self.transform(img)
        except Exception:
            next_idx = (idx + 1) % len(self)
            return self.__getitem__(next_idx)

        return tensor, label, idx


def _balanced_sampler(dataset: RobustMoEDataset, seed: int) -> WeightedRandomSampler:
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


def evaluate_moe(
    model: MultiDomainMoE,
    loader: DataLoader,
    device: torch.device,
    threshold: Optional[float] = None,
    desc: str = "Eval",
) -> Tuple[Dict, np.ndarray, np.ndarray, Dict[str, float]]:
    model.eval()
    model.reset_routing_stats()
    y_trues: List[int] = []
    p_fakes: List[float] = []

    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16

    with torch.no_grad():
        for batch in loader:
            x, y = batch[0].to(device), batch[1]
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=device.type == "cuda"):
                logits = model(x)
            probs = torch.softmax(logits.float(), dim=-1)[:, 1].cpu().numpy()
            y_trues.extend(y.numpy().tolist())
            p_fakes.extend(probs.tolist())

    y_arr = np.array(y_trues)
    p_arr = np.array(p_fakes)

    if threshold is None:
        th = find_best_threshold(y_arr, p_arr)
    else:
        th = threshold

    metrics = compute_metrics(y_arr, p_arr, threshold=th)
    routing_stats = model.get_average_routing_weights()
    return metrics, y_arr, p_arr, routing_stats


def train_moe(
    family: str = "mobilenet",
    num_experts: int = 3,
    routing_mode: str = "soft",
    top_k: int = 2,
    seed: int = 42,
    epochs: int = 15,
    batch_size: int = 32,
    lr: float = 0.0005,
    num_workers: int = 4,
    device_str: str = "cuda:0",
    data_limit: Optional[int] = None,
):
    print("=" * 80)
    print(
        f"🚀 TREINO DO ZERO (MoE MULTIDOMÍNIO): {family.upper()} | Especialistas: {num_experts} | Seed: {seed}"
    )
    print(f"   Modo de Roteamento: {routing_mode.upper()} (Top-K={top_k}) | LR: {lr} | Epochs: {epochs}")
    print("=" * 80)

    device = torch.device(device_str if torch.cuda.is_available() else "cpu")
    seed_everything(seed)

    regime = "scratch_robust"
    moe_name = f"moe_{family}_k{num_experts}"
    output_dir = models_root() / moe_name / regime / f"seed_{seed}"
    output_dir.mkdir(parents=True, exist_ok=True)
    weights_dir = output_dir / "weights"
    results_dir = output_dir / "results"
    weights_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    # 1. Instanciação do Modelo MoE (Treinado do 0)
    model = build_moe_multidomain(
        family=family,
        num_experts=num_experts,
        routing_mode=routing_mode,
        top_k=top_k,
        model_size="tiny" if family == "dino" else "small",
        mobilenet_variant="small" if family == "mobilenet" else "small",
        pretrained=False,
        dropout=0.2,
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters()) / 1e6
    logger.info(f"Modelo MoE instanciado com {total_params:.2f}M parâmetros.")

    # 2. Datasets
    raw_dir = data_root() / "raw"
    image_size = 224

    train_ds = RobustMoEDataset(
        raw_dir / "train.csv",
        phase1_split_root("train"),
        num_experts=num_experts,
        image_size=image_size,
        is_train=True,
        data_limit=data_limit,
    )
    val_ds = RobustMoEDataset(
        raw_dir / "val.csv",
        phase1_split_root("val"),
        num_experts=num_experts,
        image_size=image_size,
        is_train=False,
        data_limit=data_limit,
    )
    test_ds = RobustMoEDataset(
        raw_dir / "test.csv",
        phase1_split_root("test"),
        num_experts=num_experts,
        image_size=image_size,
        is_train=False,
        data_limit=data_limit,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        sampler=_balanced_sampler(train_ds, seed),
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=num_workers > 0,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size * 2,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size * 2,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    # 3. Otimizador, Critério e Scheduler
    effective_lr = min(lr, 0.0001) if family == "dino" else lr
    optimizer = AdamW(model.parameters(), lr=effective_lr, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()
    scheduler = ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=2)

    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    use_scaler = (device.type == "cuda" and not use_bf16)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    best_val_auc = -1.0
    best_val_th = 0.5
    stale = 0
    patience = 4
    num_batches = len(train_loader)
    log_interval = max(1, num_batches // 4)

    t0 = time.time()

    # 4. Loop de Treinamento
    for epoch in range(1, epochs + 1):
        ep_start = time.time()
        model.train()
        train_losses = []

        for step, (x, y, _) in enumerate(train_loader, 1):
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=device.type == "cuda"):
                moe_logits, routing_weights, expert_logits = model(x, return_details=True)

                # Loss Principal Ensemble
                loss_moe = criterion(moe_logits, y)

                # Loss Auxiliar de Especialistas Individuais
                loss_indiv = sum(criterion(e_l, y) for e_l in expert_logits) / num_experts

                # Loss Auxiliar de Load Balancing do Router
                p_i = routing_weights.mean(dim=0)
                m_i = (routing_weights > 0).float().mean(dim=0)
                loss_balance = num_experts * (p_i * m_i).sum()

                # Loss Total Ponderada
                total_loss = loss_moe + 0.2 * loss_indiv + 0.01 * loss_balance

            if use_scaler:
                scaler.scale(total_loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                total_loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

            train_losses.append(total_loss.detach().item())

            if step % log_interval == 0 or step == num_batches:
                pct = 100.0 * step / num_batches
                logger.info(
                    f"Epoch {epoch:02d}/{epochs:02d} | Step {step:04d}/{num_batches:04d} ({pct:5.1f}%) | "
                    f"Loss: {total_loss.detach().item():.4f} (Avg: {np.mean(train_losses):.4f})"
                )

        # Validação
        val_metrics, _, _, val_routing = evaluate_moe(model, val_loader, device, desc="Val")
        val_auc = val_metrics["auc"]
        val_acc = val_metrics["acc"]
        val_th = val_metrics["threshold"]

        scheduler.step(val_auc)
        ep_time = time.time() - ep_start
        is_best = val_auc > best_val_auc

        routing_str = ", ".join(f"{k}: {v*100:.1f}%" for k, v in val_routing.items())
        logger.info(
            f"Epoch {epoch:02d}/{epochs:02d} ({ep_time:.1f}s) | Val AUC: {val_auc*100:.2f}% | "
            f"Val Acc: {val_acc*100:.2f}% | Routing: [{routing_str}]"
            + (" [*BEST*]" if is_best else "")
        )

        if is_best:
            best_val_auc = val_auc
            best_val_th = val_th
            stale = 0
            torch.save(model.state_dict(), weights_dir / "best.pth")
        else:
            stale += 1

        if stale >= patience:
            logger.info(f"Early stopping disparado após {epoch} épocas.")
            break

    total_train_min = (time.time() - t0) / 60.0
    logger.info(f"Treinamento concluído em {total_train_min:.1f} min. Melhor Val AUC: {best_val_auc*100:.2f}%")

    # 5. Avaliação Final com Melhores Pesos
    model.load_state_dict(torch.load(weights_dir / "best.pth", map_location=device, weights_only=True))
    model.eval()

    routing_report = {}

    # 5.1 Teste Limpo
    test_metrics, _, _, test_routing = evaluate_moe(model, test_loader, device, threshold=best_val_th, desc="Test")
    test_row = {
        "model": moe_name,
        "family": family,
        "num_experts": num_experts,
        "regime": regime,
        "seed": seed,
        "split": "test",
        **test_metrics,
    }
    pd.DataFrame([test_row]).to_csv(results_dir / "metrics_test.csv", index=False)
    routing_report["test_clean"] = test_routing

    # 5.2 Teste Hard (test_d)
    test_d_csv = Path("data/raw/test.csv")
    test_d_dir = Path("/media/ssd2/lucas.ocunha/datasets/phase1/test_d")
    test_d_auc = 0.0
    if test_d_dir.exists():
        eff_limit = data_limit if data_limit is not None else 5000
        ds_d = RobustMoEDataset(test_d_csv, test_d_dir, num_experts=num_experts, is_train=False, data_limit=eff_limit)
        loader_d = DataLoader(ds_d, batch_size=batch_size * 2, shuffle=False, num_workers=num_workers, pin_memory=True)
        d_metrics, _, _, d_routing = evaluate_moe(model, loader_d, device, threshold=best_val_th, desc="Test-Hard")
        test_d_auc = d_metrics["auc"]
        d_row = {
            "model": moe_name,
            "family": family,
            "num_experts": num_experts,
            "regime": regime,
            "seed": seed,
            "split": "test_d",
            **d_metrics,
        }
        pd.DataFrame([d_row]).to_csv(results_dir / "metrics_test_d.csv", index=False)
        routing_report["test_hard"] = d_routing

    # 5.3 DF-40
    df40_csv = Path("data/df40/test.csv")
    df40_auc = 0.0
    if df40_csv.exists():
        ds_df40 = RobustMoEDataset(df40_csv, Path(""), num_experts=num_experts, is_train=False, data_limit=data_limit)
        loader_df40 = DataLoader(ds_df40, batch_size=batch_size * 2, shuffle=False, num_workers=num_workers, pin_memory=True)
        df40_metrics, _, _, df40_routing = evaluate_moe(model, loader_df40, device, threshold=best_val_th, desc="DF-40")
        df40_auc = df40_metrics["auc"]
        df40_row = {
            "model": moe_name,
            "family": family,
            "num_experts": num_experts,
            "regime": regime,
            "seed": seed,
            "split": "df40",
            **df40_metrics,
        }
        pd.DataFrame([df40_row]).to_csv(results_dir / "metrics_df40.csv", index=False)
        routing_report["df40"] = df40_routing

    # 5.4 Celeb-DF v2
    celeb_csv = Path("data/celeb_df/test.csv")
    crops_dir = Path("/media/ssd2/lucas.ocunha/datasets/celeb_df_crops")
    celeb_vid_auc = 0.0
    if celeb_csv.exists() and crops_dir.exists():
        ds_c = RobustMoEDataset(celeb_csv, crops_dir, num_experts=num_experts, is_train=False, data_limit=data_limit)
        loader_c = DataLoader(ds_c, batch_size=batch_size * 2, shuffle=False, num_workers=num_workers, pin_memory=True)
        c_metrics, y_c, p_c, c_routing = evaluate_moe(model, loader_c, device, threshold=best_val_th, desc="Celeb-DF")
        df_meta = pd.read_csv(celeb_csv)
        if data_limit is not None and data_limit > 0:
            df_meta = df_meta.head(data_limit)
        df_meta["prob_fake"] = p_c
        video_df = df_meta.groupby("video_id").agg({"target": "first", "prob_fake": "mean"}).reset_index()
        celeb_vid_auc = float(roc_auc_score(video_df["target"].to_numpy().astype(int), video_df["prob_fake"].to_numpy()))
        c_metrics["video_auc"] = celeb_vid_auc
        pd.DataFrame([c_metrics]).to_csv(results_dir / "metrics_celeb_df.csv", index=False)
        routing_report["celeb_df"] = c_routing

    # 5.5 FaceForensics++ c23
    ffpp_csv = Path("data/ffpp/test.csv")
    ffpp_crops = Path("/media/ssd2/datasets/FaceForensics_crops")
    ffpp_vid_auc = 0.0
    if ffpp_csv.exists() and ffpp_crops.exists():
        ds_f = RobustMoEDataset(ffpp_csv, ffpp_crops, num_experts=num_experts, is_train=False, data_limit=data_limit)
        loader_f = DataLoader(ds_f, batch_size=batch_size * 2, shuffle=False, num_workers=num_workers, pin_memory=True)
        f_metrics, y_f, p_f, f_routing = evaluate_moe(model, loader_f, device, threshold=best_val_th, desc="FF++")
        df_f = pd.read_csv(ffpp_csv)
        if data_limit is not None and data_limit > 0:
            df_f = df_f.head(data_limit)
        df_f["prob"] = p_f
        v_df = df_f.groupby(["video_id", "method"]).agg({"label": "first", "prob": "mean"}).reset_index()
        ffpp_vid_auc = float(roc_auc_score(v_df["label"].to_numpy().astype(int), v_df["prob"].to_numpy()))
        f_metrics["video_auc"] = ffpp_vid_auc
        pd.DataFrame([f_metrics]).to_csv(results_dir / "metrics_ffpp.csv", index=False)
        routing_report["ffpp"] = f_routing

    # Salvar relatório de roteamento
    (results_dir / "routing_weights.json").write_text(json.dumps(routing_report, indent=2))

    print("\n" + "=" * 80)
    print(f"✅ RESULTADOS CONCLUÍDOS: {family.upper()} MoE-{num_experts} (Seed {seed})")
    print(f"   Val AUC:        {best_val_auc*100:.2f}%")
    print(f"   Test Limpo AUC: {test_metrics['auc']*100:.2f}%")
    print(f"   Test-Hard AUC:  {test_d_auc*100:.2f}%")
    print(f"   Gap ΔAUC:       {(test_metrics['auc'] - test_d_auc)*100:.2f}%")
    print(f"   DF-40 AUC (P1): {df40_auc*100:.2f}%")
    print(f"   Celeb-DF Vídeo: {celeb_vid_auc*100:.2f}%")
    print(f"   FF++ c23 Vídeo: {ffpp_vid_auc*100:.2f}%")
    print("=" * 80)


def main():
    parser = argparse.ArgumentParser(description="Treino de MoE Multidomínio do Zero.")
    parser.add_argument("--family", type=str, default="mobilenet", choices=["mobilenet", "dino"])
    parser.add_argument("--num_experts", type=int, default=3, choices=[3, 4, 5, 6])
    parser.add_argument("--routing_mode", type=str, default="soft", choices=["soft", "top_k"])
    parser.add_argument("--top_k", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=0.0005)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--data_limit", type=int, default=None)

    args = parser.parse_args()
    train_moe(
        family=args.family,
        num_experts=args.num_experts,
        routing_mode=args.routing_mode,
        top_k=args.top_k,
        seed=args.seed,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        num_workers=args.num_workers,
        data_limit=args.data_limit,
    )


if __name__ == "__main__":
    main()
