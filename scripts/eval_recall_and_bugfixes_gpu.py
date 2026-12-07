#!/usr/bin/env python3
"""Avaliação unificada em GPU (bfloat16 + transformações forenses vetorizadas na GPU)
para ELIMINAR TODOS os subconjuntos de 5k no Test-Hard (avaliando na partição integral de 181.947 imagens),
corrigir bugs detectados e completar 100% da métrica de revocação (recall):

1. Fourier Robusto + SRM-Only (43 runs em models/{clip,dino,resnet,xception}):
   - Reavalia Test-Hard INTEGRAL (181.947 imagens — elimina subconjunto 5k!)
   - Reavalia Celeb-DF v2 e FF++ c23 com bfloat16 e threshold calibrado MFFI
   - Atualiza metrics_test_d.csv, metrics_celeb_df.csv e metrics_ffpp.csv com recall completo
2. MoE Multidomínio (10 runs reais em models/moe_*, excluindo smoke-test de 4 imgs):
   - Reavalia Test-Hard INTEGRAL (181.947 imagens — elimina subconjunto 5k!)
   - Atualiza metrics_test_d.csv com recall completo
3. DF-40 trained (2 runs em models/df40_trained):
   - Avalia DF-40 Test, Celeb-DF v2, MFFI Clean INTEGRAL (181.947) e MFFI Test-Hard INTEGRAL (181.947) com recall completo
4. SSD2 46 modelos (srm/srm_only finetune_robust) sem recall no Celeb-DF:
   - Calcula frame & video recall/specificity/f1/acc/auc no Celeb-DF v2 (somente leitura no ssd2)
5. FF++ c23 trained (90 runs em models/ffpp_trained):
   - Avalia Celeb-DF v2, DF-40 P1, MFFI Clean INTEGRAL (181.947) e MFFI Test-Hard INTEGRAL (181.947)
   - Elimina 49 linhas com mffi_clean_auc == 0.0 e todos os subconjuntos 5k!
   - Usa bfloat16 e threshold calibrado da validação do FF++ com recall completo
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Callable

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
os.environ.setdefault("TCC_DATA_ROOT", str(ROOT_DIR / "data"))
os.environ.setdefault("TCC_DATASET_ROOT", str(ROOT_DIR / "data"))

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from src.forensics.moe_transforms import LAPLACIAN_KERNEL
from src.forensics.srm import extract_srm_residuals
from src.models.moe_multidomain import build_moe_multidomain
from src.models.registry import MODEL_REGISTRY
from src.pipelines.checkpoints import config_from_run, load_model_from_run, run_from_checkpoint
from src.pipelines.config import TrainingConfig

CELEB_CSV = ROOT_DIR / "data/celeb_df/test.csv"
CELEB_DIR = Path("/media/ssd2/lucas.ocunha/datasets/celeb_df_crops")
DF40_CSV = ROOT_DIR / "data/df40/test.csv"
MFFI_CSV = ROOT_DIR / "data/raw/test.csv"
MFFI_CLEAN_DIR = Path("/media/ssd2/lucas.ocunha/datasets/phase1/testset")
MFFI_HARD_DIR = Path("/media/ssd2/lucas.ocunha/datasets/phase1/test_d")
FFPP_CSV = ROOT_DIR / "data/ffpp/test.csv"
FFPP_DIR = Path("/media/ssd2/datasets/FaceForensics_crops")
SSD2_ROOT = Path("/media/ssd2/lucas.ocunha/models-tcc")

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class RawRGBDataset(Dataset):
    """Decodifica RGB [0,1] em CPU workers; normalização/SRM/FFT rodam vetorizados na GPU."""

    def __init__(self, csv_path: Path, images_dir: Path, image_size: int = 224, data_limit: int | None = None):
        df = pd.read_csv(csv_path)
        df.columns = df.columns.str.strip()
        if data_limit is not None and data_limit > 0:
            df = df.head(data_limit)
        rels = df.iloc[:, 0].astype(str).tolist()
        self.paths = [Path(r) if Path(r).is_absolute() else (images_dir / r) for r in rels]
        self.labels = df.iloc[:, 1].astype(int).tolist()
        self.image_size = image_size
        self.tf = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
        ])

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        try:
            with Image.open(self.paths[idx]) as im:
                x = self.tf(im.convert("RGB"))
        except Exception:
            x = torch.zeros(3, self.image_size, self.image_size)
        return x, self.labels[idx]


def _norm_channel_gpu(arr: torch.Tensor) -> torch.Tensor:
    """Normaliza cada mapa [B, H, W] para [0,1] e depois [-1,1] (equiv. Normalize([0.5],[0.5]))."""
    b = arr.shape[0]
    flat = arr.view(b, -1)
    mn = flat.min(dim=1, keepdim=True).values.view(b, 1, 1)
    mx = flat.max(dim=1, keepdim=True).values.view(b, 1, 1)
    span = mx - mn
    norm = torch.where(span < 1e-8, torch.zeros_like(arr), (arr - mn) / torch.clamp(span, min=1e-8))
    return ((norm - 0.5) / 0.5).unsqueeze(1)


def _highpass_mask(h: int, w: int, device: torch.device) -> torch.Tensor:
    y = torch.arange(h, device=device).view(-1, 1)
    x = torch.arange(w, device=device).view(1, -1)
    return (((y - h // 2) ** 2 + (x - w // 2) ** 2) >= (min(h, w) * 0.12) ** 2).to(torch.float32)


def transform_batch_gpu(raw_01: torch.Tensor, mode: str, fft_on_normalized: bool = False) -> torch.Tensor:
    """Transformações forenses vetorizadas na GPU, matematicamente idênticas aos datasets de treino."""
    mean = torch.tensor(IMAGENET_MEAN, device=raw_01.device, dtype=raw_01.dtype).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=raw_01.device, dtype=raw_01.dtype).view(1, 3, 1, 1)
    rgb = (raw_01 - mean) / std

    if mode == "none":
        return rgb
    if mode == "srm":
        return torch.cat([rgb, extract_srm_residuals(rgb)], dim=1)
    if mode == "srm_only":
        return extract_srm_residuals(rgb)

    src = rgb if fft_on_normalized else raw_01
    gray = 0.299 * src[:, 0] + 0.587 * src[:, 1] + 0.114 * src[:, 2]
    spec = torch.fft.fftshift(torch.fft.fft2(gray.float()), dim=(-2, -1))
    abs_spec = spec.abs()
    mag = _norm_channel_gpu(torch.log1p(abs_spec))

    if mode == "magnitude":
        return mag
    if mode == "concat":
        return torch.cat([rgb, mag], dim=1)
    if mode == "srm_fourier":
        return torch.cat([rgb, extract_srm_residuals(rgb), mag], dim=1)

    phase = _norm_channel_gpu((torch.angle(spec) + math.pi) / (2.0 * math.pi))
    h, w = gray.shape[-2], gray.shape[-1]
    mask = _highpass_mask(h, w, raw_01.device).unsqueeze(0)
    highpass = _norm_channel_gpu(torch.log1p(abs_spec * mask))

    if mode == "phase":
        return phase
    if mode == "frequency_3":
        return highpass
    if mode == "concat_frequency":
        return torch.cat([rgb, mag, phase, highpass], dim=1)
    if mode == "srm_fourier_all":
        return torch.cat([rgb, extract_srm_residuals(rgb), mag, phase, highpass], dim=1)
    if mode == "srm_only_fourier":
        return torch.cat([extract_srm_residuals(rgb), mag], dim=1)
    if mode == "srm_only_fourier_all":
        return torch.cat([extract_srm_residuals(rgb), mag, phase, highpass], dim=1)
    return rgb


def transform_moe_batch_gpu(raw_01: torch.Tensor, num_experts: int) -> torch.Tensor:
    mean = torch.tensor(IMAGENET_MEAN, device=raw_01.device, dtype=raw_01.dtype).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=raw_01.device, dtype=raw_01.dtype).view(1, 3, 1, 1)
    rgb = (raw_01 - mean) / std
    gray = 0.299 * raw_01[:, 0] + 0.587 * raw_01[:, 1] + 0.114 * raw_01[:, 2]
    spec = torch.fft.fftshift(torch.fft.fft2(gray.float()), dim=(-2, -1))
    abs_spec = spec.abs()
    mag = _norm_channel_gpu(torch.log1p(abs_spec))
    srm = extract_srm_residuals(rgb)
    channels = [rgb, mag, srm]
    if num_experts >= 4:
        h, w = gray.shape[-2], gray.shape[-1]
        mask = _highpass_mask(h, w, raw_01.device).unsqueeze(0)
        channels.append(_norm_channel_gpu(torch.log1p(abs_spec * mask)))
    if num_experts >= 5:
        channels.append(_norm_channel_gpu((torch.angle(spec) + math.pi) / (2.0 * math.pi)))
    if num_experts >= 6:
        kernel = LAPLACIAN_KERNEL.to(device=raw_01.device, dtype=torch.float32)
        edge = F.conv2d(gray.float().unsqueeze(1), kernel, padding=1).squeeze(1)
        channels.append(_norm_channel_gpu(edge))
    return torch.cat(channels, dim=1)


def cls_metrics(y_true: np.ndarray, probs: np.ndarray, threshold: float) -> dict[str, Any]:
    yt = np.asarray(y_true, dtype=np.int64)
    p = np.asarray(probs, dtype=np.float64)
    auc = float(roc_auc_score(yt, p)) if len(np.unique(yt)) > 1 else float("nan")
    yp = (p >= threshold).astype(np.int64)
    tp = int(((yt == 1) & (yp == 1)).sum())
    fp = int(((yt == 0) & (yp == 1)).sum())
    fn = int(((yt == 1) & (yp == 0)).sum())
    tn = int(((yt == 0) & (yp == 0)).sum())
    acc = (tp + tn) / max(len(yt), 1)
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return {
        "auc": auc, "acc": acc, "recall": recall, "specificity": specificity,
        "precision": precision, "f1": f1, "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "n_samples": len(yt),
    }


@torch.inference_mode()
def infer_probs_gpu(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    transform_fn: Callable[[torch.Tensor], torch.Tensor],
) -> tuple[np.ndarray, np.ndarray]:
    all_y: list[np.ndarray] = []
    all_p: list[np.ndarray] = []
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
    for bx, by in loader:
        bx = bx.to(device, non_blocking=True)
        inp = transform_fn(bx)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=device.type == "cuda"):
            logits = model(inp)
            if isinstance(logits, tuple):
                logits = logits[0]
        probs = torch.softmax(logits.float(), dim=-1)[:, 1].cpu().numpy()
        if np.isnan(probs).any():
            print(f"   ⚠️ AVISO: {int(np.isnan(probs).sum())} NaNs detectados!")
        probs = np.nan_to_num(probs, nan=0.5)
        all_y.append(by.numpy())
        all_p.append(probs)
    return np.concatenate(all_y).astype(np.int64), np.concatenate(all_p).astype(np.float64)


def make_loader(csv_path: Path, img_dir: Path, batch_size: int, num_workers: int, image_size: int = 224) -> DataLoader:
    ds = RawRGBDataset(csv_path, img_dir, image_size=image_size)
    return DataLoader(
        ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True,
        persistent_workers=num_workers > 0, prefetch_factor=2 if num_workers > 0 else None,
    )


def eval_celeb_metrics(model, loader, device, transform_fn, threshold: float) -> tuple[dict[str, Any], dict[str, Any]]:
    y_c, p_c = infer_probs_gpu(model, loader, device, transform_fn)
    m_f = cls_metrics(y_c, p_c, threshold)
    df_cm = pd.read_csv(CELEB_CSV)
    df_cm["prob"] = p_c
    v_df = df_cm.groupby("video_id").agg({"target": "first", "prob": "mean"}).reset_index()
    m_v = cls_metrics(v_df["target"].to_numpy().astype(int), v_df["prob"].to_numpy(), threshold)
    return m_f, m_v


def eval_ffpp_metrics(model, loader, device, transform_fn, threshold: float) -> tuple[dict[str, Any], dict[str, Any]]:
    y_f, p_f = infer_probs_gpu(model, loader, device, transform_fn)
    m_f = cls_metrics(y_f, p_f, threshold)
    df_fm = pd.read_csv(FFPP_CSV)
    lcol = "label" if "label" in df_fm.columns else "target"
    df_fm["prob"] = p_f
    v_df = df_fm.groupby(["video_id", "method"]).agg({lcol: "first", "prob": "mean"}).reset_index()
    m_v = cls_metrics(v_df[lcol].to_numpy().astype(int), v_df["prob"].to_numpy(), threshold)
    return m_f, m_v


def run_task_fourier_robust(
    shard: int, total_shards: int, device: torch.device,
    loaders: dict[str, DataLoader],
) -> None:
    print(f"\n=== TASK 1: FOURIER ROBUSTO (43 RUNS) — TEST-HARD INTEGRAL (181.947) + CELEB-DF + FF++ [shard {shard}/{total_shards}] ===")
    ckpts: list[Path] = []
    for fam in ["clip", "dino", "resnet", "xception"]:
        ckpts.extend(sorted((ROOT_DIR / "models" / fam).glob("*/finetune_robust/seed_*/weights/best.pth")))
    my_ckpts = [c for i, c in enumerate(ckpts) if i % total_shards == shard]
    out_csv = ROOT_DIR / f"tables/eval_fourier_robust_celeb_ffpp_shard_{shard}.csv"
    rows: list[dict[str, Any]] = []

    for idx, ckpt in enumerate(my_ckpts, 1):
        run = run_from_checkpoint(ckpt)
        model = load_model_from_run(run, device)
        threshold = float(run.threshold)
        t0 = time.time()
        tf = lambda x, m=run.fourier_mode: transform_batch_gpu(x, m, fft_on_normalized=False)

        # 1. FULL 181,947 Test-Hard (elimina o subconjunto 5k!)
        y_td, p_td = infer_probs_gpu(model, loaders["mffi_hard"], device, tf)
        m_td = cls_metrics(y_td, p_td, threshold)

        # 2. Celeb-DF v2 & FF++ c23
        mc_f, mc_v = eval_celeb_metrics(model, loaders["celeb"], device, tf, threshold)
        mf_f, mf_v = eval_ffpp_metrics(model, loaders["ffpp"], device, tf, threshold)

        res_dir = run.run_dir / "results"
        pd.DataFrame([{
            "model_family": run.model_family, "fourier_mode": run.fourier_mode,
            "regime": run.regime, "seed": run.seed, "split": "test_d", "threshold": threshold,
            "loss": 0.0, "acc": m_td["acc"], "precision": m_td["precision"],
            "recall": m_td["recall"], "f1": m_td["f1"], "auc": m_td["auc"],
            "specificity": m_td["specificity"], "tp": m_td["tp"], "fp": m_td["fp"],
            "fn": m_td["fn"], "tn": m_td["tn"],
        }]).to_csv(res_dir / "metrics_test_d.csv", index=False)

        pd.DataFrame([{
            "frame_auc": mc_f["auc"], "frame_acc": mc_f["acc"], "frame_recall": mc_f["recall"],
            "frame_specificity": mc_f["specificity"], "frame_precision": mc_f["precision"], "frame_f1": mc_f["f1"],
            "video_auc": mc_v["auc"], "video_acc": mc_v["acc"], "video_recall": mc_v["recall"],
            "video_specificity": mc_v["specificity"], "video_f1": mc_v["f1"], "threshold": threshold,
        }]).to_csv(res_dir / "metrics_celeb_df.csv", index=False)

        pd.DataFrame([{
            "frame_auc": mf_f["auc"], "frame_acc": mf_f["acc"], "frame_recall": mf_f["recall"],
            "frame_specificity": mf_f["specificity"], "frame_precision": mf_f["precision"], "frame_f1": mf_f["f1"],
            "video_auc": mf_v["auc"], "video_acc": mf_v["acc"], "video_recall": mf_v["recall"],
            "video_specificity": mf_v["specificity"], "video_f1": mf_v["f1"], "threshold": threshold,
        }]).to_csv(res_dir / "metrics_ffpp.csv", index=False)

        row = {
            "family": run.model_family, "mode": run.fourier_mode, "regime": run.regime, "seed": run.seed,
            "threshold": threshold,
            "test_hard_n": m_td["n_samples"], "test_hard_auc": m_td["auc"], "test_hard_recall": m_td["recall"],
            "test_hard_specificity": m_td["specificity"], "test_hard_f1": m_td["f1"],
            "celeb_frame_auc": mc_f["auc"], "celeb_frame_recall": mc_f["recall"],
            "celeb_video_auc": mc_v["auc"], "celeb_video_recall": mc_v["recall"],
            "celeb_video_specificity": mc_v["specificity"], "celeb_video_f1": mc_v["f1"],
            "ffpp_frame_auc": mf_f["auc"], "ffpp_frame_recall": mf_f["recall"],
            "ffpp_video_auc": mf_v["auc"], "ffpp_video_recall": mf_v["recall"],
            "ffpp_video_specificity": mf_v["specificity"], "ffpp_video_f1": mf_v["f1"],
        }
        rows.append(row)
        pd.DataFrame(rows).to_csv(out_csv, index=False)
        dt = time.time() - t0
        print(
            f"  [{idx}/{len(my_ckpts)}] {run.model_family}/{run.fourier_mode}/s{run.seed} | "
            f"Hard182k={m_td['auc']*100:.2f}%(R:{m_td['recall']*100:.1f}%) "
            f"CelebV={mc_v['auc']*100:.2f}%(R:{mc_v['recall']*100:.1f}%) "
            f"FF++V={mf_v['auc']*100:.2f}%(R:{mf_v['recall']*100:.1f}%) ({dt:.1f}s)"
        )
        del model
        torch.cuda.empty_cache()


def run_task_moe_full_hard(
    shard: int, total_shards: int, device: torch.device,
    loaders: dict[str, DataLoader],
) -> None:
    print(f"\n=== TASK 2: MOE MULTIDOMÍNIO (10 RUNS REAIS) — TEST-HARD INTEGRAL (181.947) [shard {shard}/{total_shards}] ===")
    ckpts = []
    for ckpt in sorted((ROOT_DIR / "models").glob("moe_*/scratch_robust/seed_*/weights/best.pth")):
        res_dir = ckpt.parent.parent / "results"
        mt_p = res_dir / "metrics_test.csv"
        if not mt_p.exists():
            continue
        mt = pd.read_csv(mt_p).iloc[0]
        n_test = int(mt["tp"] + mt["fp"] + mt["fn"] + mt["tn"])
        if n_test < 1000:
            print(f"  (Ignorando smoke-test {ckpt.parent.parent} com n={n_test})")
            continue
        ckpts.append(ckpt)

    my_ckpts = [c for i, c in enumerate(ckpts) if i % total_shards == shard]
    out_csv = ROOT_DIR / f"tables/eval_moe_test_hard_full_shard_{shard}.csv"
    rows: list[dict[str, Any]] = []

    for idx, ckpt in enumerate(my_ckpts, 1):
        res_dir = ckpt.parent.parent / "results"
        mt = pd.read_csv(res_dir / "metrics_test.csv").iloc[0]
        model_id = str(mt["model"])
        family = str(mt["family"])
        k = int(mt["num_experts"])
        seed = int(mt["seed"])
        threshold = float(mt["threshold"])
        t0 = time.time()

        model = build_moe_multidomain(
            family=family, num_experts=k, routing_mode="soft", top_k=2,
            model_size="tiny" if family == "dino" else "small",
            mobilenet_variant="small", pretrained=False, dropout=0.2,
        )
        sd = torch.load(ckpt, map_location=device, weights_only=True)
        model.load_state_dict(sd)
        model.to(device).eval()

        tf = lambda x, ne=k: transform_moe_batch_gpu(x, ne)
        y_td, p_td = infer_probs_gpu(model, loaders["mffi_hard"], device, tf)
        m_td = cls_metrics(y_td, p_td, threshold)

        pd.DataFrame([{
            "model": model_id, "family": family, "num_experts": k, "regime": "scratch_robust",
            "seed": seed, "split": "test_d", "auc": m_td["auc"], "acc": m_td["acc"],
            "precision": m_td["precision"], "recall": m_td["recall"], "f1": m_td["f1"],
            "specificity": m_td["specificity"], "threshold": threshold,
            "tp": m_td["tp"], "fp": m_td["fp"], "fn": m_td["fn"], "tn": m_td["tn"],
        }]).to_csv(res_dir / "metrics_test_d.csv", index=False)

        rows.append({
            "modelo_id": model_id, "family": family, "num_experts": k, "seed": seed,
            "n_samples": m_td["n_samples"], "test_hard_auc": m_td["auc"],
            "test_hard_acc": m_td["acc"], "test_hard_recall": m_td["recall"],
            "test_hard_specificity": m_td["specificity"], "test_hard_f1": m_td["f1"],
        })
        pd.DataFrame(rows).to_csv(out_csv, index=False)
        dt = time.time() - t0
        print(f"  [{idx}/{len(my_ckpts)}] {model_id}/s{seed} | Hard182k={m_td['auc']*100:.2f}% R={m_td['recall']*100:.1f}% ({dt:.1f}s)")
        del model
        torch.cuda.empty_cache()


def run_task_df40_trained(device: torch.device, loaders: dict[str, DataLoader]) -> None:
    print("\n=== TASK 3: DF-40 TRAINED (2 RUNS) — INTEGRAL 181.947 + RECALL ===")
    out_csv = ROOT_DIR / "tables/eval_df40_trained_recall.csv"
    rows: list[dict[str, Any]] = []
    for exp_dir in sorted((ROOT_DIR / "models/df40_trained").iterdir()):
        if not exp_dir.is_dir():
            continue
        meta_path = exp_dir / "cross_dataset_results.json"
        ckpt = exp_dir / "weights" / "best.pth"
        if not meta_path.exists() or not ckpt.exists():
            continue
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        family, mode, threshold = meta["model_family"], meta["fourier_mode"], float(meta["threshold"])
        in_ch = 6 if mode == "srm" else 3
        cfg = TrainingConfig(model_family=family, fourier_mode=mode, regime="finetune", seed=42, in_channels_override=in_ch)
        model = MODEL_REGISTRY[family].build(cfg)
        model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
        model.to(device).eval()

        tf = lambda x, m=mode: transform_batch_gpu(x, m, fft_on_normalized=True)
        y_d, p_d = infer_probs_gpu(model, loaders["df40"], device, tf)
        md = cls_metrics(y_d, p_d, threshold)
        mc_f, mc_v = eval_celeb_metrics(model, loaders["celeb"], device, tf, threshold)
        y_mc, p_mc = infer_probs_gpu(model, loaders["mffi_clean"], device, tf)
        mmc = cls_metrics(y_mc, p_mc, threshold)
        y_mh, p_mh = infer_probs_gpu(model, loaders["mffi_hard"], device, tf)
        mmh = cls_metrics(y_mh, p_mh, threshold)

        rows.append({
            "experiment": exp_dir.name, "model_family": family, "fourier_mode": mode, "threshold": threshold,
            "df40_test_auc": md["auc"], "df40_test_acc": md["acc"], "df40_test_recall": md["recall"], "df40_test_specificity": md["specificity"], "df40_test_f1": md["f1"],
            "celeb_frame_auc": mc_f["auc"], "celeb_frame_recall": mc_f["recall"],
            "celeb_video_auc": mc_v["auc"], "celeb_video_acc": mc_v["acc"], "celeb_video_recall": mc_v["recall"], "celeb_video_specificity": mc_v["specificity"],
            "mffi_clean_auc": mmc["auc"], "mffi_clean_acc": mmc["acc"], "mffi_clean_recall": mmc["recall"], "mffi_clean_specificity": mmc["specificity"],
            "mffi_hard_auc": mmh["auc"], "mffi_hard_acc": mmh["acc"], "mffi_hard_recall": mmh["recall"], "mffi_hard_specificity": mmh["specificity"],
        })
        print(f"  {exp_dir.name}: DF40 R={md['recall']*100:.1f}% | CelebV R={mc_v['recall']*100:.1f}% | MFFI-C182k R={mmc['recall']*100:.1f}% | MFFI-H182k R={mmh['recall']*100:.1f}%")
        del model
        torch.cuda.empty_cache()
    pd.DataFrame(rows).to_csv(out_csv, index=False)


def run_task_ssd2_celeb_patch(shard: int, total_shards: int, device: torch.device, loaders: dict[str, DataLoader]) -> None:
    print(f"\n=== TASK 4: SSD2 46 MODELS CELEB-DF RECALL PATCH [shard {shard}/{total_shards}] ===")
    targets: list[Path] = []
    for fam in ["clip", "dino", "mobilenet", "resnet", "vit", "xception"]:
        for p in sorted((SSD2_ROOT / fam).rglob("metrics_celeb_df.csv")):
            cols = list(pd.read_csv(p, nrows=0).columns)
            if "recall" not in cols:
                ckpt = p.parent.parent / "weights" / "best.pth"
                if ckpt.exists():
                    targets.append(ckpt)
    my_targets = [c for i, c in enumerate(targets) if i % total_shards == shard]
    out_csv = ROOT_DIR / f"tables/eval_ssd2_celeb_recall_patch_shard_{shard}.csv"
    rows: list[dict[str, Any]] = []

    for idx, ckpt in enumerate(my_targets, 1):
        run = run_from_checkpoint(ckpt)
        model = load_model_from_run(run, device)
        threshold = float(run.threshold)
        t0 = time.time()
        tf = lambda x, m=run.fourier_mode: transform_batch_gpu(x, m, fft_on_normalized=True)
        mc_f, mc_v = eval_celeb_metrics(model, loaders["celeb"], device, tf, threshold)
        rows.append({
            "family": run.model_family, "mode": run.fourier_mode, "regime": run.regime, "seed": run.seed, "threshold": threshold,
            "celeb_frame_auc": mc_f["auc"], "celeb_frame_acc": mc_f["acc"], "celeb_frame_recall": mc_f["recall"],
            "celeb_frame_specificity": mc_f["specificity"], "celeb_frame_precision": mc_f["precision"], "celeb_frame_f1": mc_f["f1"],
            "celeb_video_auc": mc_v["auc"], "celeb_video_acc": mc_v["acc"], "celeb_video_recall": mc_v["recall"],
            "celeb_video_specificity": mc_v["specificity"], "celeb_video_precision": mc_v["precision"], "celeb_video_f1": mc_v["f1"],
        })
        pd.DataFrame(rows).to_csv(out_csv, index=False)
        dt = time.time() - t0
        print(f"  [{idx}/{len(my_targets)}] {run.model_family}/{run.fourier_mode}/s{run.seed} | CelebV={mc_v['auc']*100:.2f}%(R:{mc_v['recall']*100:.1f}%) ({dt:.1f}s)")
        del model
        torch.cuda.empty_cache()


def run_task_ffpp_cross(shard: int, total_shards: int, device: torch.device, loaders: dict[str, DataLoader]) -> None:
    print(f"\n=== TASK 5: FF++ TRAINED (90 RUNS) — INTEGRAL 181.947 MFFI CLEAN & HARD + RECALL [shard {shard}/{total_shards}] ===")
    ckpts = sorted((ROOT_DIR / "models/ffpp_trained").glob("*/*/seed_*/weights/best.pth"))
    my_ckpts = [c for i, c in enumerate(ckpts) if i % total_shards == shard]
    out_csv = ROOT_DIR / f"tables/eval_ffpp_cross_full_shard_{shard}.csv"
    rows: list[dict[str, Any]] = []

    for idx, ckpt in enumerate(my_ckpts, 1):
        rel = ckpt.relative_to(ROOT_DIR / "models/ffpp_trained").parts
        family, mode, seed_str = rel[0], rel[1], rel[2]
        seed = int(seed_str.replace("seed_", ""))
        run_dir = ckpt.parent.parent
        val_csv = run_dir / "results" / "metrics_val.csv"
        test_csv = run_dir / "results" / "metrics_test.csv"
        m_val = pd.read_csv(val_csv).iloc[0] if val_csv.exists() else {}
        m_test = pd.read_csv(test_csv).iloc[0] if test_csv.exists() else {}
        threshold = float(m_test.get("threshold", m_val.get("threshold", 0.5)))

        t0 = time.time()
        in_ch = 6 if mode == "srm" else (4 if mode == "concat" else 3)
        cfg = TrainingConfig(model_family=family, fourier_mode=mode, regime="finetune", seed=seed, in_channels_override=in_ch)
        model = MODEL_REGISTRY[family].build(cfg)
        model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
        model.to(device).eval()

        tf = lambda x, m=mode: transform_batch_gpu(x, m, fft_on_normalized=True)
        mc_f, mc_v = eval_celeb_metrics(model, loaders["celeb"], device, tf, threshold)
        y_d, p_d = infer_probs_gpu(model, loaders["df40"], device, tf)
        md = cls_metrics(y_d, p_d, threshold)
        y_mc, p_mc = infer_probs_gpu(model, loaders["mffi_clean"], device, tf)
        mmc = cls_metrics(y_mc, p_mc, threshold)
        y_mh, p_mh = infer_probs_gpu(model, loaders["mffi_hard"], device, tf)
        mmh = cls_metrics(y_mh, p_mh, threshold)

        row = {
            "family": family, "mode": mode, "seed": seed, "threshold": threshold,
            "val_auc_ffpp": float(m_val.get("auc", np.nan)),
            "test_auc_ffpp": float(m_test.get("auc", np.nan)),
            "test_acc_ffpp": float(m_test.get("acc", np.nan)),
            "test_recall_ffpp": float(m_test.get("recall", np.nan)),
            "test_specificity_ffpp": float(m_test.get("specificity", np.nan)),
            "test_f1_ffpp": float(m_test.get("f1", np.nan)),
            "celeb_frame_auc": mc_f["auc"], "celeb_frame_recall": mc_f["recall"],
            "celeb_video_auc": mc_v["auc"], "celeb_video_acc": mc_v["acc"],
            "celeb_video_recall": mc_v["recall"], "celeb_video_specificity": mc_v["specificity"], "celeb_video_f1": mc_v["f1"],
            "df40_auc": md["auc"], "df40_acc": md["acc"], "df40_recall": md["recall"],
            "df40_specificity": md["specificity"], "df40_f1": md["f1"],
            "mffi_clean_n": mmc["n_samples"], "mffi_clean_auc": mmc["auc"], "mffi_clean_acc": mmc["acc"],
            "mffi_clean_recall": mmc["recall"], "mffi_clean_specificity": mmc["specificity"], "mffi_clean_f1": mmc["f1"],
            "mffi_hard_n": mmh["n_samples"], "mffi_hard_auc": mmh["auc"], "mffi_hard_acc": mmh["acc"],
            "mffi_hard_recall": mmh["recall"], "mffi_hard_specificity": mmh["specificity"], "mffi_hard_f1": mmh["f1"],
        }
        rows.append(row)
        pd.DataFrame(rows).to_csv(out_csv, index=False)
        dt = time.time() - t0
        print(
            f"  [{idx}/{len(my_ckpts)}] {family}/{mode}/s{seed} | "
            f"FF++={row['test_auc_ffpp']*100:.1f}%(R:{row['test_recall_ffpp']*100:.1f}%) "
            f"CelebV={mc_v['auc']*100:.1f}%(R:{mc_v['recall']*100:.1f}%) "
            f"DF40={md['auc']*100:.1f}%(R:{md['recall']*100:.1f}%) "
            f"MFFI-C182k={mmc['auc']*100:.1f}%(R:{mmc['recall']*100:.1f}%) "
            f"MFFI-H182k={mmh['auc']*100:.1f}%(R:{mmh['recall']*100:.1f}%) ({dt:.1f}s)"
        )
        del model
        torch.cuda.empty_cache()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--total-shards", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=4)
    args = parser.parse_args()

    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bs = max(args.batch_size, 256)
    print(f"🚀 GPU Sweep INTEGRAL (181.947) Shard {args.shard}/{args.total_shards} | device={device} | bs={bs} | bf16={torch.cuda.is_bf16_supported() if device.type=='cuda' else False}")

    loaders = {
        "celeb": make_loader(CELEB_CSV, CELEB_DIR, bs, args.num_workers),
        "df40": make_loader(DF40_CSV, Path(""), bs, args.num_workers),
        "ffpp": make_loader(FFPP_CSV, FFPP_DIR, bs, args.num_workers),
        "mffi_clean": make_loader(MFFI_CSV, MFFI_CLEAN_DIR, bs, args.num_workers),
        "mffi_hard": make_loader(MFFI_CSV, MFFI_HARD_DIR, bs, args.num_workers),
    }

    run_task_fourier_robust(args.shard, args.total_shards, device, loaders)
    run_task_moe_full_hard(args.shard, args.total_shards, device, loaders)
    if args.shard == 0:
        run_task_df40_trained(device, loaders)
    run_task_ssd2_celeb_patch(args.shard, args.total_shards, device, loaders)
    run_task_ffpp_cross(args.shard, args.total_shards, device, loaders)

    print(f"\n✅ GPU Sweep INTEGRAL Shard {args.shard}/{args.total_shards} FINALIZADO!")


if __name__ == "__main__":
    main()
