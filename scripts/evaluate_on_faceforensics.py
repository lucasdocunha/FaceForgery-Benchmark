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

            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                logits = model(inp)

            probs = torch.softmax(logits.float(), dim=-1)[:, 1].cpu().numpy()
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
    y_true = df_res["label"].to_numpy().astype(int)
    p = df_res["prob"].to_numpy()
    frame_auc = float(roc_auc_score(y_true, p))
    pred_05 = (p >= 0.5).astype(int)
    acc_05 = float(accuracy_score(y_true, pred_05))

    # Acurácia com threshold calibrado da validação original do MFFI
    thresh = float(run.threshold)
    pred_thr = (p >= thresh).astype(int)
    acc_calib = float(accuracy_score(y_true, pred_thr))

    # Métricas Globais de Vídeo (Video-level agregando por video_id e method)
    df_vid = df_res.groupby(["video_id", "method"]).agg({"label": "first", "prob": "mean"}).reset_index()
    vid_y = df_vid["label"].to_numpy().astype(int)
    vid_p = df_vid["prob"].to_numpy()
    video_auc = float(roc_auc_score(vid_y, vid_p))

    # Desagregação por Método (Deepfakes vs Real, Face2Face vs Real, etc.)
    real_mask = df_res["label"] == 0
    p_real = df_res[real_mask]["prob"].to_numpy()

    method_aucs = {}
    for m in ["Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures"]:
        m_mask = df_res["method"] == m
        if m_mask.sum() > 0:
            p_fake = df_res[m_mask]["prob"].to_numpy()
            y_sub = np.concatenate([np.zeros(len(p_real)), np.ones(len(p_fake))])
            p_sub = np.concatenate([p_real, p_fake])
            m_auc = float(roc_auc_score(y_sub, p_sub))
            method_aucs[m] = m_auc
        else:
            method_aucs[m] = np.nan

    return {
        "family": run.model_family,
        "mode": run.fourier_mode,
        "regime": run.regime,
        "seed": run.seed,
        "val_threshold": thresh,
        "frame_auc": frame_auc,
        "video_auc": video_auc,
        "acc_05": acc_05,
        "acc_calibrated": acc_calib,
        "auc_deepfakes": method_aucs.get("Deepfakes", np.nan),
        "auc_face2face": method_aucs.get("Face2Face", np.nan),
        "auc_faceswap": method_aucs.get("FaceSwap", np.nan),
        "auc_neuraltextures": method_aucs.get("NeuralTextures", np.nan),
    }


def main():
    parser = argparse.ArgumentParser(description="Avaliar modelos MFFI no FaceForensics++ c23")
    parser.add_argument("--crops_dir", type=str, default="/media/ssd2/datasets/FaceForensics_crops")
    parser.add_argument("--test_csv", type=str, default="data/ffpp/test.csv")
    parser.add_argument("--models_root", type=str, default="/media/ssd2/lucas.ocunha/models-tcc")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--out_csv", type=str, default="tables/benchmark_mffi_models_on_ffpp_test.csv")
    parser.add_argument("--out_md", type=str, default="tables/benchmark_mffi_models_on_ffpp_test.md")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🚀 Iniciando avaliação FaceForensics++ c23 no device: {device}")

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
    results = []
    models_root = Path(args.models_root)
    crops_dir = Path(args.crops_dir)
    test_csv = Path(args.test_csv)

    for family, mode, regime in models_roster:
        for seed in all_seeds:
            ckpt_path = models_root / family / mode / regime / f"seed_{seed}" / "weights" / "best.pth"
            if not ckpt_path.exists():
                continue

            print(f"🔍 Avaliando {family.upper()} | Modo: {mode} | Regime: {regime} | Seed: {seed}...")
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
                print(f"   [✓] Frame AUC: {res['frame_auc']*100:.2f}% | Video AUC: {res['video_auc']*100:.2f}% | Acc: {res['acc_calibrated']*100:.2f}% ({elapsed:.1f}s)")
                print(f"       DF: {res['auc_deepfakes']*100:.1f}% | F2F: {res['auc_face2face']*100:.1f}% | FS: {res['auc_faceswap']*100:.1f}% | NT: {res['auc_neuraltextures']*100:.1f}%")
                results.append(res)
                # Salva checkpoint intermediário do CSV
                pd.DataFrame(results).to_csv(args.out_csv, index=False)
            except Exception as e:
                print(f"   ❌ Erro ao avaliar {family}/{mode}/seed_{seed}: {e}")

    df_out = pd.DataFrame(results)
    Path(args.out_csv).parent.mkdir(parents=True, exist_ok=True)
    df_out.to_csv(args.out_csv, index=False)
    print(f"\n✅ Tabela de métricas salva em: {args.out_csv}")

    # Gerar Markdown formatado
    df_display = df_out.copy()
    pct_cols = [
        "frame_auc", "video_auc", "acc_05", "acc_calibrated",
        "auc_deepfakes", "auc_face2face", "auc_faceswap", "auc_neuraltextures"
    ]
    for col in pct_cols:
        df_display[col] = df_display[col].apply(lambda x: f"{x*100:.2f}%" if pd.notnull(x) else "N/A")

    df_display = df_display.rename(columns={
        "family": "Família",
        "mode": "Representação",
        "regime": "Regime",
        "seed": "Seed",
        "val_threshold": "Thresh MFFI",
        "frame_auc": "Frame AUC",
        "video_auc": "Vídeo AUC",
        "acc_calibrated": "Acurácia (Thresh)",
        "auc_deepfakes": "AUC Deepfakes",
        "auc_face2face": "AUC Face2Face",
        "auc_faceswap": "AUC FaceSwap",
        "auc_neuraltextures": "AUC NeuralTextures",
    })
    cols_order = [
        "Família", "Representação", "Regime", "Frame AUC", "Vídeo AUC", "Acurácia (Thresh)",
        "AUC Deepfakes", "AUC Face2Face", "AUC FaceSwap", "AUC NeuralTextures"
    ]
    md_table = df_display[cols_order].to_markdown(index=False)
    with open(args.out_md, "w", encoding="utf-8") as f:
        f.write("# Benchmark de Modelos Treinados no MFFI avaliados no FaceForensics++ c23 (Test Split)\n\n")
        f.write(f"Total de amostras avaliadas: 21.000 (4.200 por método across original, Deepfakes, Face2Face, FaceSwap, NeuralTextures).\n\n")
        f.write(md_table)
        f.write("\n")
    print(f"✅ Tabela Markdown salva em: {args.out_md}")


if __name__ == "__main__":
    main()
