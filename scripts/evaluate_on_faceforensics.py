"""Avaliação Sistemática de Modelos Treinados no MFFI contra o FaceForensics++ c23 (Test Split).

Calcula AUC Frame-level, AUC Vídeo-level e Acurácia Geral, bem como métricas desagregadas
por método de manipulação (Deepfakes, Face2Face, FaceSwap, NeuralTextures).
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path
from typing import List, Dict, Any

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
os.environ.setdefault("TCC_DATA_ROOT", str(ROOT_DIR / "data"))
os.environ.setdefault("TCC_DATASET_ROOT", str(ROOT_DIR / "data"))

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import accuracy_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from tqdm import tqdm

from src.forensics.srm import extract_srm_residuals
from src.pipelines.checkpoints import run_from_checkpoint, load_model_from_run, config_from_run


class FFPPDataset(Dataset):
    """Dataset otimizado para FaceForensics++ c23 crops."""

    def __init__(
        self,
        csv_path: Path,
        crops_dir: Path,
        fourier_mode: str = "none",
        image_size: int = 224,
    ):
        self.crops_dir = crops_dir
        self.fourier_mode = fourier_mode
        self.image_size = image_size

        self.df = pd.read_csv(csv_path)
        self.df.columns = self.df.columns.str.strip()

        self.resize = transforms.Resize((image_size, image_size))
        self.to_tensor = transforms.ToTensor()
        self.normalize = transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        )
        self.freq_norm = transforms.Normalize(mean=[0.5], std=[0.5])

    def __len__(self) -> int:
        return len(self.df)

    def _fft_channel(self, arr: np.ndarray) -> torch.Tensor:
        span = float(arr.max() - arr.min())
        norm = np.zeros_like(arr) if span < 1e-8 else (arr - arr.min()) / span
        t = torch.from_numpy(norm.astype(np.float32)).unsqueeze(0)
        return self.freq_norm(t)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        img_rel = str(row["img_name"])
        label = int(row["label"])
        video_id = str(row["video_id"])
        method = str(row["method"])

        img_path = self.crops_dir / img_rel
        try:
            with Image.open(img_path) as im:
                img = self.resize(im.convert("RGB"))
        except Exception:
            img = Image.new("RGB", (self.image_size, self.image_size))

        tensor = self.to_tensor(img)
        rgb = self.normalize(tensor)

        if self.fourier_mode in ("none", "srm", "srm_only"):
            return rgb, label, video_id, method, idx

        # Processamento Fourier
        gray = 0.299 * tensor[0] + 0.587 * tensor[1] + 0.114 * tensor[2]
        spectrum = np.fft.fftshift(np.fft.fft2(gray.numpy()))
        mag = self._fft_channel(np.log1p(np.abs(spectrum)))

        if self.fourier_mode == "magnitude":
            out = mag
        elif self.fourier_mode == "frequency_3":
            h, w = spectrum.shape
            y, x = np.ogrid[:h, :w]
            mask = ((y - h // 2) ** 2 + (x - w // 2) ** 2) >= (min(h, w) * 0.12) ** 2
            out = self._fft_channel(np.log1p(np.abs(spectrum) * mask))
        elif self.fourier_mode == "concat":
            out = torch.cat([rgb, mag], dim=0)
        elif self.fourier_mode == "concat_frequency":
            phase = self._fft_channel((np.angle(spectrum) + np.pi) / (2 * np.pi))
            h, w = spectrum.shape
            y, x = np.ogrid[:h, :w]
            mask = ((y - h // 2) ** 2 + (x - w // 2) ** 2) >= (min(h, w) * 0.12) ** 2
            highpass = self._fft_channel(np.log1p(np.abs(spectrum) * mask))
            out = torch.cat([rgb, mag, phase, highpass], dim=0)
        elif self.fourier_mode == "srm_fourier":
            with torch.no_grad():
                res = extract_srm_residuals(rgb.unsqueeze(0)).squeeze(0)
            out = torch.cat([rgb, res, mag], dim=0)
        elif self.fourier_mode == "srm_fourier_all":
            with torch.no_grad():
                res = extract_srm_residuals(rgb.unsqueeze(0)).squeeze(0)
            phase = self._fft_channel((np.angle(spectrum) + np.pi) / (2 * np.pi))
            h, w = spectrum.shape
            y, x = np.ogrid[:h, :w]
            mask = ((y - h // 2) ** 2 + (x - w // 2) ** 2) >= (min(h, w) * 0.12) ** 2
            highpass = self._fft_channel(np.log1p(np.abs(spectrum) * mask))
            out = torch.cat([rgb, res, mag, phase, highpass], dim=0)
        elif self.fourier_mode == "srm_only_fourier":
            with torch.no_grad():
                res = extract_srm_residuals(rgb.unsqueeze(0)).squeeze(0)
            out = torch.cat([res, mag], dim=0)
        elif self.fourier_mode == "srm_only_fourier_all":
            with torch.no_grad():
                res = extract_srm_residuals(rgb.unsqueeze(0)).squeeze(0)
            phase = self._fft_channel((np.angle(spectrum) + np.pi) / (2 * np.pi))
            h, w = spectrum.shape
            y, x = np.ogrid[:h, :w]
            mask = ((y - h // 2) ** 2 + (x - w // 2) ** 2) >= (min(h, w) * 0.12) ** 2
            highpass = self._fft_channel(np.log1p(np.abs(spectrum) * mask))
            out = torch.cat([res, mag, phase, highpass], dim=0)
        else:
            out = rgb

        return out, label, video_id, method, idx


def evaluate_model_on_ffpp(
    checkpoint_path: Path,
    csv_path: Path,
    crops_dir: Path,
    device: torch.device,
    batch_size: int = 64,
    num_workers: int = 4,
) -> Dict[str, Any]:
    run = run_from_checkpoint(checkpoint_path)
    cfg = config_from_run(run)
    model = load_model_from_run(run, device)
    model.eval()

    ds = FFPPDataset(
        csv_path=csv_path,
        crops_dir=crops_dir,
        fourier_mode=run.fourier_mode,
        image_size=cfg.image_size,
    )
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    all_labels: List[int] = []
    all_probs: List[float] = []
    all_vids: List[str] = []
    all_methods: List[str] = []

    with torch.inference_mode():
        for x, y, vids, methods, _ in loader:
            x = x.to(device, non_blocking=True)
            if run.fourier_mode == "srm":
                residuals = extract_srm_residuals(x)
                inp = torch.cat([x, residuals], dim=1)
            elif run.fourier_mode == "srm_only":
                inp = extract_srm_residuals(x)
            else:
                inp = x

            amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=device.type == "cuda"):
                logits = model(inp)

            probs = torch.softmax(logits.float(), dim=-1)[:, 1].cpu().numpy()
            if np.isnan(probs).any():
                print(f"   ⚠️ AVISO: {int(np.isnan(probs).sum())} NaNs detectados em {checkpoint_path}")
            probs = np.nan_to_num(probs, nan=0.5)
            all_probs.extend(probs.tolist())
            all_labels.extend(y.numpy().tolist())
            all_vids.extend(vids)
            all_methods.extend(methods)

    df_res = pd.DataFrame({
        "label": all_labels,
        "prob": all_probs,
        "video_id": all_vids,
        "method": all_methods,
    })

    # Métricas Globais (Frame-level)
    def _cls_metrics(yt: np.ndarray, yp: np.ndarray) -> dict[str, float]:
        tp = int(((yt == 1) & (yp == 1)).sum())
        fp = int(((yt == 0) & (yp == 1)).sum())
        fn = int(((yt == 1) & (yp == 0)).sum())
        tn = int(((yt == 0) & (yp == 0)).sum())
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        acc = (tp + tn) / max(len(yt), 1)
        return {"acc": acc, "recall": rec, "specificity": spec, "precision": prec, "f1": f1}

    y_true = df_res["label"].to_numpy().astype(int)
    p = df_res["prob"].to_numpy()
    frame_auc = float(roc_auc_score(y_true, p))
    pred_05 = (p >= 0.5).astype(int)
    m_f05 = _cls_metrics(y_true, pred_05)
    acc_05 = m_f05["acc"]

    # Acurácia e Revocação com threshold calibrado da validação original do MFFI
    thresh = float(run.threshold)
    pred_thr = (p >= thresh).astype(int)
    m_fcal = _cls_metrics(y_true, pred_thr)
    acc_calib = m_fcal["acc"]

    # Métricas Globais de Vídeo (Video-level agregando por video_id e method)
    df_vid = df_res.groupby(["video_id", "method"]).agg({"label": "first", "prob": "mean"}).reset_index()
    vid_y = df_vid["label"].to_numpy().astype(int)
    vid_p = df_vid["prob"].to_numpy()
    video_auc = float(roc_auc_score(vid_y, vid_p))
    m_vcal = _cls_metrics(vid_y, (vid_p >= thresh).astype(int))
    m_v05 = _cls_metrics(vid_y, (vid_p >= 0.5).astype(int))

    # Desagregação por Método (Deepfakes vs Real, Face2Face vs Real, etc.)
    real_mask = df_res["label"] == 0
    p_real = df_res[real_mask]["prob"].to_numpy()

    method_aucs: Dict[str, float] = {}
    method_recalls: Dict[str, float] = {}
    for m in ["Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures"]:
        m_mask = df_res["method"] == m
        if m_mask.sum() > 0:
            p_fake = df_res[m_mask]["prob"].to_numpy()
            y_sub = np.concatenate([np.zeros(len(p_real)), np.ones(len(p_fake))])
            p_sub = np.concatenate([p_real, p_fake])
            method_aucs[m] = float(roc_auc_score(y_sub, p_sub))
            method_recalls[m] = float((p_fake >= thresh).mean())
        else:
            method_aucs[m] = np.nan
            method_recalls[m] = np.nan

    return {
        "family": run.model_family,
        "mode": run.fourier_mode,
        "regime": run.regime,
        "seed": run.seed,
        "val_threshold": thresh,
        "frame_auc": frame_auc,
        "video_auc": video_auc,
        "acc_05": acc_05,
        "recall_05": m_f05["recall"],
        "acc_calibrated": acc_calib,
        "recall_calibrated": m_fcal["recall"],
        "specificity_calibrated": m_fcal["specificity"],
        "precision_calibrated": m_fcal["precision"],
        "f1_calibrated": m_fcal["f1"],
        "video_acc_calibrated": m_vcal["acc"],
        "video_recall_calibrated": m_vcal["recall"],
        "video_specificity_calibrated": m_vcal["specificity"],
        "video_f1_calibrated": m_vcal["f1"],
        "video_recall_05": m_v05["recall"],
        "auc_deepfakes": method_aucs.get("Deepfakes", np.nan),
        "auc_face2face": method_aucs.get("Face2Face", np.nan),
        "auc_faceswap": method_aucs.get("FaceSwap", np.nan),
        "auc_neuraltextures": method_aucs.get("NeuralTextures", np.nan),
        "recall_deepfakes": method_recalls.get("Deepfakes", np.nan),
        "recall_face2face": method_recalls.get("Face2Face", np.nan),
        "recall_faceswap": method_recalls.get("FaceSwap", np.nan),
        "recall_neuraltextures": method_recalls.get("NeuralTextures", np.nan),
    }


def main():
    parser = argparse.ArgumentParser(description="Avaliar modelos MFFI no FaceForensics++ c23")
    parser.add_argument("--crops_dir", type=str, default="/media/ssd2/datasets/FaceForensics_crops")
    parser.add_argument("--test_csv", type=str, default="data/ffpp/test.csv")
    parser.add_argument("--models_root", type=str, default="/media/ssd2/lucas.ocunha/models-tcc")
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--total_shards", type=int, default=1)
    parser.add_argument("--out_csv", type=str, default="tables/benchmark_mffi_models_on_ffpp_test.csv")
    parser.add_argument("--out_md", type=str, default="tables/benchmark_mffi_models_on_ffpp_test.md")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🚀 Iniciando avaliação FaceForensics++ c23 (Shard {args.shard}/{args.total_shards}) no device: {device}")

    # Famílias e Modos principais do TCC
    models_roster = [
        ("dino", "srm", "finetune_robust"),
        ("dino", "none", "finetune_robust"),
        ("dino", "srm_only", "finetune_robust"),
        ("dino", "concat", "finetune"),
        ("dino", "frequency_3", "finetune"),
        ("dino", "magnitude", "finetune"),
        ("clip", "srm", "finetune_robust"),
        ("clip", "none", "finetune_robust"),
        ("clip", "concat", "finetune"),
        ("resnet", "srm", "finetune_robust"),
        ("resnet", "none", "finetune_robust"),
        ("resnet", "srm_only", "finetune_robust"),
        ("resnet", "concat", "finetune"),
        ("xception", "srm", "finetune_robust"),
        ("xception", "none", "finetune_robust"),
        ("xception", "srm_only", "finetune_robust"),
        ("xception", "concat", "finetune"),
        ("vit", "srm", "finetune_robust"),
        ("vit", "none", "finetune_robust"),
        ("mobilenet", "srm", "finetune_robust"),
        ("mobilenet", "none", "finetune_robust"),
    ]

    all_seeds = [42, 123, 2024, 7, 2025]
    models_root = Path(args.models_root)
    crops_dir = Path(args.crops_dir)
    test_csv = Path(args.test_csv)

    tasks = []
    for family, mode, regime in models_roster:
        for seed in all_seeds:
            ckpt_path = models_root / family / mode / regime / f"seed_{seed}" / "weights" / "best.pth"
            if ckpt_path.exists():
                tasks.append((family, mode, regime, seed, ckpt_path))

    my_tasks = [t for i, t in enumerate(tasks) if i % args.total_shards == args.shard]
    print(f"Total tarefas: {len(tasks)} | Neste shard: {len(my_tasks)}")

    out_csv = Path(args.out_csv)
    if args.total_shards > 1:
        out_csv = out_csv.with_name(f"{out_csv.stem}_shard_{args.shard}.csv")

    results = []
    for idx, (family, mode, regime, seed, ckpt_path) in enumerate(my_tasks, 1):
        print(f"[{idx}/{len(my_tasks)}] 🔍 Avaliando {family.upper()} | Modo: {mode} | Regime: {regime} | Seed: {seed}...")
        t0 = time.time()
        try:
            res = evaluate_model_on_ffpp(
                checkpoint_path=ckpt_path,
                csv_path=test_csv,
                crops_dir=crops_dir,
                device=device,
                batch_size=args.batch_size,
                num_workers=args.num_workers,
            )
            elapsed = time.time() - t0
            print(
                f"   [✓] Frame AUC: {res['frame_auc']*100:.2f}% | Video AUC: {res['video_auc']*100:.2f}% | "
                f"Recall(F/V): {res['recall_calibrated']*100:.2f}% / {res['video_recall_calibrated']*100:.2f}% | "
                f"Acc: {res['acc_calibrated']*100:.2f}% ({elapsed:.1f}s)"
            )
            results.append(res)
            out_csv.parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(results).to_csv(out_csv, index=False)
        except Exception as e:
            print(f"   ❌ Erro ao avaliar {family}/{mode}/seed_{seed}: {e}")

    df_out = pd.DataFrame(results)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df_out.to_csv(out_csv, index=False)
    print(f"\n✅ Tabela de métricas salva em: {out_csv}")

    if args.total_shards == 1 and not df_out.empty:
        df_display = df_out.copy()
        pct_cols = [
            "frame_auc", "video_auc", "acc_calibrated", "recall_calibrated", "video_recall_calibrated",
            "auc_deepfakes", "auc_face2face", "auc_faceswap", "auc_neuraltextures",
        ]
        for col in pct_cols:
            df_display[col] = df_display[col].apply(lambda x: f"{x*100:.2f}%" if pd.notnull(x) else "N/A")
        df_display = df_display.rename(columns={
            "family": "Família", "mode": "Representação", "regime": "Regime", "seed": "Seed",
            "frame_auc": "Frame AUC", "video_auc": "Vídeo AUC", "acc_calibrated": "Acurácia",
            "recall_calibrated": "Revocação (F)", "video_recall_calibrated": "Revocação (V)",
            "auc_deepfakes": "AUC DF", "auc_face2face": "AUC F2F",
            "auc_faceswap": "AUC FS", "auc_neuraltextures": "AUC NT",
        })
        cols_order = [
            "Família", "Representação", "Regime", "Seed", "Frame AUC", "Vídeo AUC",
            "Revocação (F)", "Revocação (V)", "Acurácia", "AUC DF", "AUC F2F", "AUC FS", "AUC NT",
        ]
        with open(args.out_md, "w", encoding="utf-8") as f:
            f.write("# Benchmark de Modelos Treinados no MFFI avaliados no FaceForensics++ c23 (Test Split)\n\n")
            f.write(df_display[cols_order].to_markdown(index=False) + "\n")
        print(f"✅ Tabela Markdown salva em: {args.out_md}")


if __name__ == "__main__":
    main()
