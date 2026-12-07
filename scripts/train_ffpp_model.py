"""Treinamento de Modelos no FaceForensics++ c23 (Canonical Literature Standard).

Treina em data/ffpp/train.csv (108.000 imagens), valida em data/ffpp/val.csv (21.000 imagens),
testa em data/ffpp/test.csv (21.000 imagens) e avalia generalização cross-dataset em:
- Celeb-DF v2
- DF-40 (P1)
- MFFI Test Limpo e Test-Hard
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
from typing import Tuple, Dict, Any, List

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
os.environ.setdefault("TCC_DATA_ROOT", str(ROOT_DIR / "data"))
os.environ.setdefault("TCC_DATASET_ROOT", str(ROOT_DIR / "data"))

import numpy as np
import pandas as pd
from PIL import Image, ImageEnhance, ImageFilter
from sklearn.metrics import accuracy_score, roc_auc_score
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms
from tqdm import tqdm

from src.forensics.srm import extract_srm_residuals
from src.models.registry import get_model_spec
from src.pipelines.checkpoints import _save_results
from src.pipelines.config import TrainingConfig, load_config
from src.pipelines.evaluation import evaluate_classifier
from src.pipelines.training import Trainer, seed_everything


class FFPPDataAugment:
    """Aumentações estocásticas robustas aplicadas em imagens do FF++."""

    def __init__(self, image_size: int = 224):
        self.image_size = image_size
        self.crop = transforms.RandomResizedCrop(image_size, scale=(0.8, 1.0))
        self.hflip = transforms.RandomHorizontalFlip(p=0.5)
        self.to_tensor = transforms.ToTensor()
        self.normalize = transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        )

    def __call__(self, img: Image.Image) -> torch.Tensor:
        img = self.crop(img.convert("RGB"))
        img = self.hflip(img)

        # Perturbações fotométricas
        if random.random() < 0.4:
            c = random.uniform(0.7, 1.3)
            img = ImageEnhance.Contrast(img).enhance(c)
        if random.random() < 0.4:
            b = random.uniform(0.7, 1.3)
            img = ImageEnhance.Brightness(img).enhance(b)
        if random.random() < 0.3:
            s = random.uniform(0.5, 1.5)
            img = ImageEnhance.Sharpness(img).enhance(s)
        if random.random() < 0.3:
            r = random.uniform(0.5, 1.5)
            img = img.filter(ImageFilter.GaussianBlur(r))

        # Compressão JPEG
        if random.random() < 0.5:
            q = random.randint(30, 95)
            buf = io.BytesIO()
            img.save(buf, format="JPEG", quality=q)
            buf.seek(0)
            img = Image.open(buf).convert("RGB")

        tensor = self.to_tensor(img)
        # Ruído Gaussiano aditivo
        if random.random() < 0.4:
            sigma = random.uniform(0.01, 0.05)
            tensor = (tensor + torch.randn_like(tensor) * sigma).clamp(0.0, 1.0)

        return self.normalize(tensor)


class FFPPCleanTransform:
    def __init__(self, image_size: int = 224):
        self.image_size = image_size
        self.resize = transforms.Resize((image_size, image_size))
        self.to_tensor = transforms.ToTensor()
        self.normalize = transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        )

    def __call__(self, img: Image.Image) -> torch.Tensor:
        img = self.resize(img.convert("RGB"))
        return self.normalize(self.to_tensor(img))


class FFPPDataset(Dataset):
    """Dataset do FaceForensics++ com suporte a representações RGB, SRM e Fourier."""

    def __init__(
        self,
        csv_path: Path,
        crops_dir: Path,
        fourier_mode: str = "none",
        image_size: int = 224,
        is_train: bool = True,
        data_limit: int | None = None,
    ):
        self.crops_dir = crops_dir
        self.fourier_mode = fourier_mode
        self.image_size = image_size
        self.is_train = is_train

        df = pd.read_csv(csv_path)
        df.columns = df.columns.str.strip()
        if data_limit is not None and data_limit > 0:
            df = df.head(data_limit)

        self.df = df
        self.img_paths = df.iloc[:, 0].astype(str).tolist()
        self.labels = df.iloc[:, 1].astype(int).tolist()

        self.transform = (
            FFPPDataAugment(image_size) if is_train else FFPPCleanTransform(image_size)
        )
        self.freq_norm = transforms.Normalize(mean=[0.5], std=[0.5])

    def __len__(self) -> int:
        return len(self.img_paths)

    def _fft_channel(self, arr: np.ndarray) -> torch.Tensor:
        span = float(arr.max() - arr.min())
        norm = np.zeros_like(arr) if span < 1e-8 else (arr - arr.min()) / span
        t = torch.from_numpy(norm.astype(np.float32)).unsqueeze(0)
        return self.freq_norm(t)

    def __getitem__(self, idx: int):
        img_rel = self.img_paths[idx]
        label = self.labels[idx]

        img_path = Path(img_rel)
        if not img_path.is_absolute():
            img_path = self.crops_dir / img_rel

        try:
            with Image.open(img_path) as im:
                rgb_tensor = self.transform(im)
        except Exception:
            rgb_tensor = torch.zeros(3, self.image_size, self.image_size)

        if self.fourier_mode == "none":
            return rgb_tensor, label, idx

        if self.fourier_mode == "srm":
            with torch.no_grad():
                res = extract_srm_residuals(rgb_tensor.unsqueeze(0)).squeeze(0)
            return torch.cat([rgb_tensor, res], dim=0), label, idx

        if self.fourier_mode == "srm_only":
            with torch.no_grad():
                res = extract_srm_residuals(rgb_tensor.unsqueeze(0)).squeeze(0)
            return res, label, idx

        # Se modo Fourier Concat
        gray = 0.299 * rgb_tensor[0] + 0.587 * rgb_tensor[1] + 0.114 * rgb_tensor[2]
        spectrum = np.fft.fftshift(np.fft.fft2(gray.numpy()))
        mag = self._fft_channel(np.log1p(np.abs(spectrum)))

        if self.fourier_mode == "concat":
            out = torch.cat([rgb_tensor, mag], dim=0)
        elif self.fourier_mode == "magnitude":
            out = mag
        elif self.fourier_mode == "srm_fourier":
            with torch.no_grad():
                res = extract_srm_residuals(rgb_tensor.unsqueeze(0)).squeeze(0)
            out = torch.cat([rgb_tensor, res, mag], dim=0)
        elif self.fourier_mode == "srm_fourier_all":
            with torch.no_grad():
                res = extract_srm_residuals(rgb_tensor.unsqueeze(0)).squeeze(0)
            phase = self._fft_channel((np.angle(spectrum) + np.pi) / (2 * np.pi))
            h, w = spectrum.shape
            y, x = np.ogrid[:h, :w]
            mask = ((y - h // 2) ** 2 + (x - w // 2) ** 2) >= (min(h, w) * 0.12) ** 2
            highpass = self._fft_channel(np.log1p(np.abs(spectrum) * mask))
            out = torch.cat([rgb_tensor, res, mag, phase, highpass], dim=0)
        elif self.fourier_mode == "srm_only_fourier":
            with torch.no_grad():
                res = extract_srm_residuals(rgb_tensor.unsqueeze(0)).squeeze(0)
            out = torch.cat([res, mag], dim=0)
        elif self.fourier_mode == "srm_only_fourier_all":
            with torch.no_grad():
                res = extract_srm_residuals(rgb_tensor.unsqueeze(0)).squeeze(0)
            phase = self._fft_channel((np.angle(spectrum) + np.pi) / (2 * np.pi))
            h, w = spectrum.shape
            y, x = np.ogrid[:h, :w]
            mask = ((y - h // 2) ** 2 + (x - w // 2) ** 2) >= (min(h, w) * 0.12) ** 2
            highpass = self._fft_channel(np.log1p(np.abs(spectrum) * mask))
            out = torch.cat([res, mag, phase, highpass], dim=0)
        else:
            out = rgb_tensor

        return out, label, idx


@dataclass
class RunShim:
    run_dir: Path
    model_family: str
    fourier_mode: str
    regime: str
    seed: int
    threshold: float


def train_ffpp(
    family: str = "xception",
    mode: str = "none",
    seed: int = 42,
    epochs: int = 15,
    batch_size: int = 32,
    num_workers: int = 4,
    device_str: str = "cuda:0",
    data_limit: int | None = None,
):
    seed_everything(seed)
    device = torch.device(device_str if torch.cuda.is_available() else "cpu")

    crops_dir = Path("/media/ssd2/datasets/FaceForensics_crops")
    train_csv = Path("data/ffpp/train.csv")
    val_csv = Path("data/ffpp/val.csv")
    test_csv = Path("data/ffpp/test.csv")

    output_dir = Path(f"models/ffpp_trained/{family}/{mode}/seed_{seed}")
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 75)
    print(f"🚀 TREINAMENTO FACEFORENSICS++ c23: {family.upper()} | Modo: {mode.upper()} | Seed: {seed}")
    print(f"   Checkpoints salvos em: {output_dir}")
    print(f"   Device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")
    print("=" * 75)

    spec = get_model_spec(family)
    config_path = ROOT_DIR / "configs" / f"{family}.yaml"
    overrides = {
        "model_family": family,
        "fourier_mode": mode,
        "regime": "finetune",
        "seed": seed,
        "epochs": epochs,
        "batch_size": batch_size,
        "num_workers": num_workers,
        "early_stop_patience": 5,
        "multi_gpu": False,
        "data_limit": data_limit,
    }
    config = load_config(config_path, overrides)

    model = spec.build(config)
    spec.unfreeze_for_finetune(model, config.unfreeze_last_n)
    model = model.to(device)

    # Inspeciona canais de entrada
    in_channels = 3
    if mode == "srm": in_channels = 6
    elif mode == "srm_only": in_channels = 3
    elif mode == "concat": in_channels = 4
    elif mode == "magnitude": in_channels = 1

    train_ds = FFPPDataset(train_csv, crops_dir, fourier_mode=mode, image_size=config.image_size, is_train=True, data_limit=data_limit)
    val_ds = FFPPDataset(val_csv, crops_dir, fourier_mode=mode, image_size=config.image_size, is_train=False, data_limit=data_limit)
    test_ds = FFPPDataset(test_csv, crops_dir, fourier_mode=mode, image_size=config.image_size, is_train=False, data_limit=data_limit)

    labels = np.array(train_ds.labels, dtype=int)
    counts = np.bincount(labels, minlength=2)
    w = np.divide(1.0, counts, out=np.zeros(2, dtype=float), where=counts > 0)
    sw = torch.as_tensor(w[labels], dtype=torch.double)
    sampler = WeightedRandomSampler(sw, len(sw), replacement=True, generator=torch.Generator().manual_seed(seed))

    train_loader = DataLoader(train_ds, batch_size=batch_size, sampler=sampler, num_workers=num_workers, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)

    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        config=config,
        output_dir=output_dir,
        model_spec=spec,
        device=device,
    )

    t0 = time.time()
    trainer.fit()

    # Avaliação final pós-treinamento
    best_weights = output_dir / "weights" / "best.pth"
    model.load_state_dict(torch.load(best_weights, map_location=device, weights_only=True))
    model.eval()

    val_thr = float(pd.read_csv(output_dir / "results" / "metrics_val.csv").iloc[0]["threshold"])
    val_auc = float(pd.read_csv(output_dir / "results" / "metrics_val.csv").iloc[0]["auc"])
    test_auc = float(pd.read_csv(output_dir / "results" / "metrics_test.csv").iloc[0]["auc"])

    # Avaliações Cross-Dataset Estendidas
    eval_bs = max(batch_size * 2, 64)
    print("\n🔍 Avaliando Generalização Cross-Dataset (Celeb-DF v2, DF-40, MFFI Test Limpo e Test-Hard)...")

    # 1. Celeb-DF v2
    celeb_csv = Path("data/celeb_df/test.csv")
    celeb_dir = Path("/media/ssd2/lucas.ocunha/datasets/celeb_df_crops")
    celeb_auc, celeb_vid_auc = 0.0, 0.0
    if celeb_csv.exists() and celeb_dir.exists():
        celeb_ds = FFPPDataset(celeb_csv, celeb_dir, fourier_mode=mode, image_size=config.image_size, is_train=False, data_limit=data_limit)
        celeb_loader = DataLoader(celeb_ds, batch_size=eval_bs, shuffle=False, num_workers=num_workers, pin_memory=True)
        y_c, p_c = [], []
        with torch.no_grad():
            for bx, by, _ in celeb_loader:
                bx = bx.to(device)
                amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=device.type == "cuda"):
                    lg = model(bx)
                pr = torch.softmax(lg.float(), dim=-1)[:, 1].cpu().numpy()
                y_c.extend(by.numpy().tolist())
                p_c.extend(pr.tolist())
        df_cm = pd.read_csv(celeb_csv)
        if data_limit is not None and data_limit > 0: df_cm = df_cm.head(data_limit)
        df_cm["prob"] = p_c
        v_df = df_cm.groupby("video_id").agg({"target": "first", "prob": "mean"}).reset_index()
        celeb_auc = float(roc_auc_score(y_c, p_c))
        celeb_vid_auc = float(roc_auc_score(v_df["target"].to_numpy().astype(int), v_df["prob"].to_numpy()))

    # 2. DF-40 (P1)
    df40_csv = Path("data/df40/test.csv")
    df40_auc = 0.0
    if df40_csv.exists():
        df40_ds = FFPPDataset(df40_csv, Path(""), fourier_mode=mode, image_size=config.image_size, is_train=False, data_limit=data_limit)
        df40_loader = DataLoader(df40_ds, batch_size=eval_bs, shuffle=False, num_workers=num_workers, pin_memory=True)
        y_d, p_d = [], []
        with torch.no_grad():
            for bx, by, _ in df40_loader:
                bx = bx.to(device)
                amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=device.type == "cuda"):
                    lg = model(bx)
                pr = torch.softmax(lg.float(), dim=-1)[:, 1].cpu().numpy()
                y_d.extend(by.numpy().tolist())
                p_d.extend(pr.tolist())
        df40_auc = float(roc_auc_score(y_d, p_d))

    # 3. MFFI Test Limpo
    mffi_csv = Path("data/raw/test.csv")
    mffi_clean_dir = Path("/media/ssd2/lucas.ocunha/datasets/phase1/testset")
    mffi_auc = 0.0
    eff_limit = data_limit if data_limit is not None else 5000
    if mffi_csv.exists() and mffi_clean_dir.exists():
        mffi_ds = FFPPDataset(mffi_csv, mffi_clean_dir, fourier_mode=mode, image_size=config.image_size, is_train=False, data_limit=eff_limit)
        mffi_loader = DataLoader(mffi_ds, batch_size=eval_bs, shuffle=False, num_workers=num_workers, pin_memory=True)
        y_m, p_m = [], []
        with torch.no_grad():
            for bx, by, _ in mffi_loader:
                bx = bx.to(device)
                amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=device.type == "cuda"):
                    lg = model(bx)
                pr = torch.softmax(lg.float(), dim=-1)[:, 1].cpu().numpy()
                y_m.extend(by.numpy().tolist())
                p_m.extend(pr.tolist())
        mffi_auc = float(roc_auc_score(y_m, p_m))

    # 4. MFFI Test-Hard (test_d)
    mffi_hard_dir = Path("/media/ssd2/lucas.ocunha/datasets/phase1/test_d")
    mffi_hard_auc = 0.0
    if mffi_csv.exists() and mffi_hard_dir.exists():
        mffi_h_ds = FFPPDataset(mffi_csv, mffi_hard_dir, fourier_mode=mode, image_size=config.image_size, is_train=False, data_limit=eff_limit)
        mffi_h_loader = DataLoader(mffi_h_ds, batch_size=eval_bs, shuffle=False, num_workers=num_workers, pin_memory=True)
        y_h, p_h = [], []
        with torch.no_grad():
            for bx, by, _ in mffi_h_loader:
                bx = bx.to(device)
                amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=device.type == "cuda"):
                    lg = model(bx)
                pr = torch.softmax(lg.float(), dim=-1)[:, 1].cpu().numpy()
                y_h.extend(by.numpy().tolist())
                p_h.extend(pr.tolist())
        mffi_hard_auc = float(roc_auc_score(y_h, p_h))

    # Salva métricas consolidadas
    bench_csv = Path("tables/benchmark_ffpp_models_cross_dataset.csv")
    bench_csv.parent.mkdir(parents=True, exist_ok=True)
    summary_row = {
        "family": family,
        "mode": mode,
        "seed": seed,
        "val_auc_ffpp": val_auc,
        "test_auc_ffpp": test_auc,
        "celeb_frame_auc": celeb_auc,
        "celeb_video_auc": celeb_vid_auc,
        "df40_auc": df40_auc,
        "mffi_clean_auc": mffi_auc,
        "mffi_hard_auc": mffi_hard_auc,
    }
    df_new = pd.DataFrame([summary_row])
    if bench_csv.exists():
        df_old = pd.read_csv(bench_csv)
        df_comb = pd.concat([df_old, df_new], ignore_index=True).drop_duplicates(subset=["family", "mode", "seed"], keep="last")
        df_comb.to_csv(bench_csv, index=False)
    else:
        df_new.to_csv(bench_csv, index=False)

    elapsed_min = (time.time() - t0) / 60.0
    print("\n" + "=" * 75)
    print(f"✅ MODELO TREINADO NO FF++: {family.upper()} / {mode.upper()}")
    print(f"   Val AUC (FF++ c23):     {val_auc*100:.2f}%")
    print(f"   Test AUC (FF++ c23):    {test_auc*100:.2f}%")
    print(f"   Celeb-DF v2 Vídeo AUC:  {celeb_vid_auc*100:.2f}%")
    print(f"   DF-40 AUC:              {df40_auc*100:.2f}%")
    print(f"   MFFI Test Limpo AUC:    {mffi_auc*100:.2f}%")
    print(f"   MFFI Test-Hard AUC:     {mffi_hard_auc*100:.2f}%")
    print(f"   Tempo Total:            {elapsed_min:.1f} minutos")
    print("=" * 75)


def main():
    parser = argparse.ArgumentParser(description="Treino no FaceForensics++ c23")
    parser.add_argument("--family", type=str, default="xception", choices=["xception", "dino", "clip", "resnet", "vit"])
    parser.add_argument("--mode", type=str, default="none", choices=["none", "srm", "srm_only", "concat", "magnitude", "srm_fourier", "srm_fourier_all", "srm_only_fourier", "srm_only_fourier_all"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--data_limit", type=int, default=None)

    args = parser.parse_args()
    train_ffpp(
        family=args.family,
        mode=args.mode,
        seed=args.seed,
        epochs=args.epochs,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        device_str=args.device,
        data_limit=args.data_limit,
    )


if __name__ == "__main__":
    main()
