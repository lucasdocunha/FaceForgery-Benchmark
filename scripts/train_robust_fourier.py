#!/usr/bin/env python3
"""
Treinamento Robusto de Representações Espectrais de Fourier (c/DA)
Permite uma comparação 100% justa e simétrica entre Fourier e SRM.

Aplica o mesmo pipeline de Data Augmentation estocástico agressivo (RandomizedRobustAugment)
utilizado no treinamento dos modelos SRM e RGB robustos:
  1. Transformações espaciais (RandomResizedCrop, RandomHorizontalFlip, Rotação aleatória +-30°)
  2. Perturbações fotométricas (Contraste 0.4-1.8, Brilho 0.5-1.8, Nitidez 0.2-2.0)
  3. Desfoque Gaussiano estocástico (raio 0.5-2.0)
  4. Compressão JPEG em memória (Qualidade 25 a 90)
  5. Ruído Gaussiano aditivo (sigma 0.01 a 0.08)

O cálculo da FFT 2D (Magnitude, Fase, Passa-Alta) é realizado DIRETAMENTE sobre a imagem
já aumentada e degradada, forçando a rede a aprender assinaturas espectrais invariantes
a compressão e ruído.

Avaliação automática pós-treino:
  - Validação (limiar tau ótimo e AUC)
  - Teste Limpo (test)
  - Teste Difícil Corrompido (test_d / Test-Hard)
  - Cross-Dataset DF-40 (40 geradores modernos)
  - Cross-Dataset Celeb-DF v2 (Frame AUC e Vídeo AUC)
"""

from __future__ import annotations

import argparse
import io
import os
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
from PIL import Image, ImageEnhance, ImageFilter, ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import transforms
from sklearn.metrics import roc_auc_score, accuracy_score, f1_score

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))
os.environ.setdefault("TCC_DATA_ROOT", str(ROOT_DIR / "data"))
os.environ.setdefault("TCC_DATASET_ROOT", "/media/ssd2/lucas.ocunha/datasets/phase1")
os.environ.setdefault("TCC_MODELS_ROOT", str(ROOT_DIR / "models"))

from src.forensics.srm import extract_srm_residuals
from src.data.paths import data_root, models_root, phase1_split_root
from src.models.registry import get_model_spec
from src.pipelines.checkpoints import _save_results
from src.pipelines.config import load_config
from src.pipelines.evaluation import evaluate_classifier
from src.pipelines.training import Trainer, seed_everything


class RobustFourierAugment:
    """Aplica aumentações estocásticas no domínio espacial antes da extração da FFT 2D."""

    def __init__(
        self,
        image_size: int = 224,
        mean: Tuple[float, float, float] = (0.485, 0.456, 0.406),
        std: Tuple[float, float, float] = (0.229, 0.224, 0.225),
    ):
        self.image_size = image_size
        self.crop = transforms.RandomResizedCrop(image_size, scale=(0.8, 1.0))
        self.hflip = transforms.RandomHorizontalFlip(p=0.5)
        self.to_tensor = transforms.ToTensor()
        self.normalize = transforms.Normalize(mean=list(mean), std=list(std))
        self.freq_norm = transforms.Normalize(mean=[0.5], std=[0.5])

    def __call__(self, img: Image.Image, fourier_mode: str) -> torch.Tensor:
        # 1. Transformações espaciais base
        img = self.crop(img)
        img = self.hflip(img)

        # 2. Rotação aleatória
        if random.random() < 0.5:
            angle = random.uniform(-30.0, 30.0)
            img = img.rotate(angle, resample=Image.BILINEAR)

        # 3. Contraste dinâmico
        if random.random() < 0.5:
            c = random.uniform(0.4, 1.8)
            img = ImageEnhance.Contrast(img).enhance(c)

        # 4. Brilho dinâmico
        if random.random() < 0.5:
            b = random.uniform(0.5, 1.8)
            img = ImageEnhance.Brightness(img).enhance(b)

        # 5. Nitidez dinâmica
        if random.random() < 0.3:
            s = random.uniform(0.2, 2.0)
            img = ImageEnhance.Sharpness(img).enhance(s)

        # 6. Desfoque Gaussiano estocástico
        if random.random() < 0.3:
            r = random.uniform(0.5, 2.0)
            img = img.filter(ImageFilter.GaussianBlur(r))

        # 7. Compressão JPEG em memória com fator de qualidade variável
        if random.random() < 0.5:
            q = random.randint(25, 90)
            buf = io.BytesIO()
            img.save(buf, format="JPEG", quality=q)
            buf.seek(0)
            img = Image.open(buf).convert("RGB")

        # Conversão para Tensor [0, 1]
        tensor = self.to_tensor(img)

        # 8. Ruído Gaussiano aditivo
        if random.random() < 0.5:
            sigma = random.uniform(0.01, 0.08)
            tensor = (tensor + torch.randn_like(tensor) * sigma).clamp(0.0, 1.0)

        # Imagem RGB normalizada ImageNet
        rgb = self.normalize(tensor)

        if fourier_mode == "none":
            return rgb
        if fourier_mode == "srm":
            with torch.no_grad():
                return torch.cat([rgb, extract_srm_residuals(rgb.unsqueeze(0)).squeeze(0)], dim=0)
        if fourier_mode == "srm_only":
            with torch.no_grad():
                return extract_srm_residuals(rgb.unsqueeze(0)).squeeze(0)

        # Cálculo da FFT 2D sobre a imagem aumentada
        gray = 0.299 * tensor[0] + 0.587 * tensor[1] + 0.114 * tensor[2]
        spectrum = np.fft.fftshift(np.fft.fft2(gray.numpy()))

        def channel(array: np.ndarray) -> torch.Tensor:
            span = float(array.max() - array.min())
            norm = np.zeros_like(array) if span < 1e-8 else (array - array.min()) / span
            val = torch.from_numpy(norm.astype(np.float32)).unsqueeze(0)
            return self.freq_norm(val)

        # Log-Magnitude: log(|F| + 1)
        mag = channel(np.log1p(np.abs(spectrum)))

        if fourier_mode == "magnitude":
            return mag
        elif fourier_mode == "phase":
            phase = channel((np.angle(spectrum) + np.pi) / (2 * np.pi))
            return phase
        elif fourier_mode == "complex":
            scale = max(float(np.abs(spectrum).max()), 1e-8)
            return torch.from_numpy(np.stack([spectrum.real / scale, spectrum.imag / scale]).astype(np.float32))
        elif fourier_mode == "frequency_3":
            # Passa-alta circular
            h, w = spectrum.shape
            y, x = np.ogrid[:h, :w]
            mask = ((y - h // 2) ** 2 + (x - w // 2) ** 2) >= (min(h, w) * 0.12) ** 2
            highpass = channel(np.log1p(np.abs(spectrum) * mask))
            return highpass
        elif fourier_mode == "concat":
            # RGB (3) + Magnitude (1) = 4 canais
            return torch.cat([rgb, mag], dim=0)
        elif fourier_mode == "concat_frequency":
            # RGB (3) + Mag (1) + Fase (1) + Passa-Alta (1) = 6 canais
            phase = channel((np.angle(spectrum) + np.pi) / (2 * np.pi))
            h, w = spectrum.shape
            y, x = np.ogrid[:h, :w]
            mask = ((y - h // 2) ** 2 + (x - w // 2) ** 2) >= (min(h, w) * 0.12) ** 2
            highpass = channel(np.log1p(np.abs(spectrum) * mask))
            return torch.cat([rgb, mag, phase, highpass], dim=0)
        elif fourier_mode == "srm_fourier":
            # Tri-domínio unificado: RGB (3) + SRM (3) + Magnitude FFT (1) = 7 canais
            with torch.no_grad():
                res = extract_srm_residuals(rgb.unsqueeze(0)).squeeze(0)
            return torch.cat([rgb, res, mag], dim=0)
        elif fourier_mode == "srm_fourier_all":
            # Tri-domínio completo: RGB (3) + SRM (3) + Mag (1) + Fase (1) + Passa-Alta (1) = 9 canais
            with torch.no_grad():
                res = extract_srm_residuals(rgb.unsqueeze(0)).squeeze(0)
            phase = channel((np.angle(spectrum) + np.pi) / (2 * np.pi))
            h, w = spectrum.shape
            y, x = np.ogrid[:h, :w]
            mask = ((y - h // 2) ** 2 + (x - w // 2) ** 2) >= (min(h, w) * 0.12) ** 2
            highpass = channel(np.log1p(np.abs(spectrum) * mask))
            return torch.cat([rgb, res, mag, phase, highpass], dim=0)
        elif fourier_mode == "srm_only_fourier":
            # Sem RGB: Apenas SRM (3) + Fourier Magnitude (1) = 4 canais
            with torch.no_grad():
                res = extract_srm_residuals(rgb.unsqueeze(0)).squeeze(0)
            return torch.cat([res, mag], dim=0)
        elif fourier_mode == "srm_only_fourier_all":
            # Sem RGB: Apenas SRM (3) + Mag (1) + Fase (1) + Passa-Alta (1) = 6 canais
            with torch.no_grad():
                res = extract_srm_residuals(rgb.unsqueeze(0)).squeeze(0)
            phase = channel((np.angle(spectrum) + np.pi) / (2 * np.pi))
            h, w = spectrum.shape
            y, x = np.ogrid[:h, :w]
            mask = ((y - h // 2) ** 2 + (x - w // 2) ** 2) >= (min(h, w) * 0.12) ** 2
            highpass = channel(np.log1p(np.abs(spectrum) * mask))
            return torch.cat([res, mag, phase, highpass], dim=0)
        else:
            raise ValueError(f"Modo Fourier desconhecido: {fourier_mode}")


class CleanFourierTransform:
    """Transformação determinística limpa (usada em Val, Test, Test-Hard, DF-40, Celeb-DF)."""

    def __init__(
        self,
        image_size: int = 224,
        mean: Tuple[float, float, float] = (0.485, 0.456, 0.406),
        std: Tuple[float, float, float] = (0.229, 0.224, 0.225),
    ):
        self.image_size = image_size
        self.resize = transforms.Resize((image_size, image_size))
        self.to_tensor = transforms.ToTensor()
        self.normalize = transforms.Normalize(mean=list(mean), std=list(std))
        self.freq_norm = transforms.Normalize(mean=[0.5], std=[0.5])

    def __call__(self, img: Image.Image, fourier_mode: str) -> torch.Tensor:
        img = self.resize(img.convert("RGB"))
        tensor = self.to_tensor(img)
        rgb = self.normalize(tensor)

        if fourier_mode == "none":
            return rgb
        if fourier_mode == "srm":
            with torch.no_grad():
                return torch.cat([rgb, extract_srm_residuals(rgb.unsqueeze(0)).squeeze(0)], dim=0)
        if fourier_mode == "srm_only":
            with torch.no_grad():
                return extract_srm_residuals(rgb.unsqueeze(0)).squeeze(0)

        gray = 0.299 * tensor[0] + 0.587 * tensor[1] + 0.114 * tensor[2]
        spectrum = np.fft.fftshift(np.fft.fft2(gray.numpy()))

        def channel(array: np.ndarray) -> torch.Tensor:
            span = float(array.max() - array.min())
            norm = np.zeros_like(array) if span < 1e-8 else (array - array.min()) / span
            val = torch.from_numpy(norm.astype(np.float32)).unsqueeze(0)
            return self.freq_norm(val)

        mag = channel(np.log1p(np.abs(spectrum)))

        if fourier_mode == "magnitude":
            return mag
        elif fourier_mode == "phase":
            return channel((np.angle(spectrum) + np.pi) / (2 * np.pi))
        elif fourier_mode == "complex":
            scale = max(float(np.abs(spectrum).max()), 1e-8)
            return torch.from_numpy(np.stack([spectrum.real / scale, spectrum.imag / scale]).astype(np.float32))
        elif fourier_mode == "frequency_3":
            h, w = spectrum.shape
            y, x = np.ogrid[:h, :w]
            mask = ((y - h // 2) ** 2 + (x - w // 2) ** 2) >= (min(h, w) * 0.12) ** 2
            return channel(np.log1p(np.abs(spectrum) * mask))
        elif fourier_mode == "concat":
            return torch.cat([rgb, mag], dim=0)
        elif fourier_mode == "concat_frequency":
            phase = channel((np.angle(spectrum) + np.pi) / (2 * np.pi))
            h, w = spectrum.shape
            y, x = np.ogrid[:h, :w]
            mask = ((y - h // 2) ** 2 + (x - w // 2) ** 2) >= (min(h, w) * 0.12) ** 2
            highpass = channel(np.log1p(np.abs(spectrum) * mask))
            return torch.cat([rgb, mag, phase, highpass], dim=0)
        elif fourier_mode == "srm_fourier":
            with torch.no_grad():
                res = extract_srm_residuals(rgb.unsqueeze(0)).squeeze(0)
            return torch.cat([rgb, res, mag], dim=0)
        elif fourier_mode == "srm_fourier_all":
            with torch.no_grad():
                res = extract_srm_residuals(rgb.unsqueeze(0)).squeeze(0)
            phase = channel((np.angle(spectrum) + np.pi) / (2 * np.pi))
            h, w = spectrum.shape
            y, x = np.ogrid[:h, :w]
            mask = ((y - h // 2) ** 2 + (x - w // 2) ** 2) >= (min(h, w) * 0.12) ** 2
            highpass = channel(np.log1p(np.abs(spectrum) * mask))
            return torch.cat([rgb, res, mag, phase, highpass], dim=0)
        elif fourier_mode == "srm_only_fourier":
            with torch.no_grad():
                res = extract_srm_residuals(rgb.unsqueeze(0)).squeeze(0)
            return torch.cat([res, mag], dim=0)
        elif fourier_mode == "srm_only_fourier_all":
            with torch.no_grad():
                res = extract_srm_residuals(rgb.unsqueeze(0)).squeeze(0)
            phase = channel((np.angle(spectrum) + np.pi) / (2 * np.pi))
            h, w = spectrum.shape
            y, x = np.ogrid[:h, :w]
            mask = ((y - h // 2) ** 2 + (x - w // 2) ** 2) >= (min(h, w) * 0.12) ** 2
            highpass = channel(np.log1p(np.abs(spectrum) * mask))
            return torch.cat([res, mag, phase, highpass], dim=0)
        else:
            raise ValueError(f"Modo Fourier desconhecido: {fourier_mode}")


class RobustFourierDataset(Dataset):
    """Dataset com suporte a Transformações Robustas e Fourier multidomínio acoplados."""

    def __init__(
        self,
        csv_path: Path,
        images_dir: Path,
        fourier_mode: str = "concat",
        image_size: int = 224,
        is_train: bool = True,
        data_limit: int | None = None,
    ):
        self.images_dir = images_dir
        self.fourier_mode = fourier_mode
        self.is_train = is_train

        self.df = pd.read_csv(csv_path)
        self.df.columns = self.df.columns.str.strip()
        if data_limit is not None and data_limit > 0:
            self.df = self.df.head(data_limit)

        self.transform = (
            RobustFourierAugment(image_size)
            if is_train
            else CleanFourierTransform(image_size)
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
                tensor = self.transform(img, self.fourier_mode)
        except Exception as e:
            # Fallback seguro caso imagem esteja corrompida
            next_idx = (idx + 1) % len(self)
            return self.__getitem__(next_idx)

        return tensor, label, idx


def _balanced_sampler(dataset: RobustFourierDataset, seed: int) -> WeightedRandomSampler:
    labels = dataset.df.iloc[:, 1].astype(int).to_numpy()
    counts = np.bincount(labels, minlength=2)
    w = np.divide(1.0, counts, out=np.zeros(2, dtype=float), where=counts > 0)
    sw = torch.as_tensor(w[labels], dtype=torch.double)
    return WeightedRandomSampler(sw, len(sw), replacement=True, generator=torch.Generator().manual_seed(seed))


@dataclass
class RunShim:
    run_dir: Path
    model_family: str
    fourier_mode: str
    regime: str
    seed: int
    threshold: float


def eval_test_d(model, family, fourier_mode, regime, seed, output_dir, image_size, batch_size, num_workers, device, val_threshold, data_limit=None):
    test_d_csv = Path("data/raw/test.csv")
    test_d_dir = Path("/media/ssd2/lucas.ocunha/datasets/phase1/test_d")
    if not test_d_dir.exists():
        print(f"   ⚠️  Diretório test_d não encontrado em {test_d_dir}. Pulando...")
        return None

    # Se data_limit estiver ativo ou para benchmark rápido, limitar a 5.000 amostras
    eff_limit = data_limit if data_limit is not None else 5000
    ds = RobustFourierDataset(test_d_csv, test_d_dir, fourier_mode=fourier_mode, image_size=image_size, is_train=False, data_limit=eff_limit)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    metrics = evaluate_classifier(
        model, loader, nn.CrossEntropyLoss(), device,
        threshold=val_threshold, use_amp=True, desc=f"{family}/{fourier_mode} test_d",
    )
    shim = RunShim(output_dir, family, fourier_mode, regime, seed, val_threshold)
    return _save_results(shim, "test_d", metrics)


def eval_df40(model, family, fourier_mode, regime, seed, output_dir, image_size, batch_size, num_workers, device, val_threshold, data_limit=None):
    df40_csv = Path("data/df40/test.csv")
    if not df40_csv.exists():
        return None

    ds = RobustFourierDataset(df40_csv, Path(""), fourier_mode=fourier_mode, image_size=image_size, is_train=False, data_limit=data_limit)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    metrics = evaluate_classifier(
        model, loader, nn.CrossEntropyLoss(), device,
        threshold=val_threshold, use_amp=True, desc=f"{family}/{fourier_mode} df40",
    )
    shim = RunShim(output_dir, family, fourier_mode, regime, seed, val_threshold)
    return _save_results(shim, "df40", metrics)


def eval_celeb_df(model, family, fourier_mode, output_dir, image_size, batch_size, num_workers, device, val_threshold, data_limit=None):
    celeb_csv = Path("data/celeb_df/test.csv")
    crops_dir = Path("/media/ssd2/lucas.ocunha/datasets/celeb_df_crops")
    if not celeb_csv.exists() or not crops_dir.exists():
        return None

    ds = RobustFourierDataset(celeb_csv, crops_dir, fourier_mode=fourier_mode, image_size=image_size, is_train=False, data_limit=data_limit)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)

    y_trues, p_fakes = [], []
    model.eval()
    with torch.no_grad():
        for batch in loader:
            x, y = batch[0].to(device), batch[1]
            amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=device.type == "cuda"):
                logits = model(x)
            probs = torch.softmax(logits.float(), dim=-1)[:, 1].cpu().numpy()
            y_trues.extend(y.numpy().tolist())
            p_fakes.extend(probs.tolist())

    y_trues = np.array(y_trues)
    p_fakes = np.array(p_fakes)

    # Métricas de Vídeo
    df_meta = pd.read_csv(celeb_csv)
    if data_limit is not None and data_limit > 0:
        df_meta = df_meta.head(data_limit)
    df_meta["prob_fake"] = p_fakes
    video_df = df_meta.groupby("video_id").agg({"target": "first", "prob_fake": "mean"}).reset_index()

    vid_y = video_df["target"].to_numpy().astype(int)
    vid_p = video_df["prob_fake"].to_numpy()
    video_auc = float(roc_auc_score(vid_y, vid_p))

    res_dir = output_dir / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    metrics = {
        "frame_auc": float(roc_auc_score(y_trues, p_fakes)),
        "video_auc": video_auc,
        "threshold": val_threshold,
    }
    pd.DataFrame([metrics]).to_csv(res_dir / "metrics_celeb_df.csv", index=False)
    return metrics


def eval_ffpp(model, family, fourier_mode, output_dir, image_size, batch_size, num_workers, device, val_threshold, data_limit=None):
    ffpp_csv = Path("data/ffpp/test.csv")
    crops_dir = Path("/media/ssd2/datasets/FaceForensics_crops")
    if not ffpp_csv.exists() or not crops_dir.exists():
        return None

    ds = RobustFourierDataset(ffpp_csv, crops_dir, fourier_mode=fourier_mode, image_size=image_size, is_train=False, data_limit=data_limit)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)

    y_trues, p_fakes = [], []
    model.eval()
    with torch.no_grad():
        for batch in loader:
            x, y = batch[0].to(device), batch[1]
            amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=device.type == "cuda"):
                logits = model(x)
            probs = torch.softmax(logits.float(), dim=-1)[:, 1].cpu().numpy()
            y_trues.extend(y.numpy().tolist())
            p_fakes.extend(probs.tolist())

    y_trues = np.array(y_trues)
    p_fakes = np.array(p_fakes)

    df_meta = pd.read_csv(ffpp_csv)
    if data_limit is not None and data_limit > 0:
        df_meta = df_meta.head(data_limit)
    df_meta["prob"] = p_fakes
    video_df = df_meta.groupby(["video_id", "method"]).agg({"label": "first", "prob": "mean"}).reset_index()

    vid_y = video_df["label"].to_numpy().astype(int)
    vid_p = video_df["prob"].to_numpy()
    video_auc = float(roc_auc_score(vid_y, vid_p))

    res_dir = output_dir / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    metrics = {
        "frame_auc": float(roc_auc_score(y_trues, p_fakes)),
        "video_auc": video_auc,
        "threshold": val_threshold,
    }
    pd.DataFrame([metrics]).to_csv(res_dir / "metrics_ffpp.csv", index=False)
    return metrics


def train_robust_fourier(
    family: str = "dino",
    fourier_mode: str = "concat",
    seed: int = 42,
    epochs: int = 15,
    batch_size: int = 32,
    num_workers: int = 4,
    device_str: str = "cuda:0",
    data_limit: int | None = None,
):
    print("=" * 75)
    print(f"🚀 TREINO ROBUSTO COM FOURIER (c/DA): {family.upper()} | Modo: {fourier_mode.upper()} | Seed: {seed}")
    print("=" * 75)

    device = torch.device(device_str if torch.cuda.is_available() else "cpu")
    seed_everything(seed)

    regime = "finetune_robust"
    output_dir = models_root() / family / fourier_mode / regime / f"seed_{seed}"
    output_dir.mkdir(parents=True, exist_ok=True)

    config_path = ROOT_DIR / "configs" / f"{family}.yaml"
    overrides = {
        "model_family": family,
        "fourier_mode": fourier_mode,
        "regime": "finetune",
        "seed": seed,
        "batch_size": batch_size,
        "num_workers": num_workers,
        "multi_gpu": False,
        "epochs": epochs,
    }
    config = load_config(config_path, overrides)

    # 1. Construir modelo com canais adaptados
    spec = get_model_spec(family)
    model = spec.build(config)
    spec.unfreeze_for_finetune(model, config.unfreeze_last_n)
    model = model.to(device)

    # 2. Datasets
    raw_dir = data_root() / config.data_split_dir
    train_ds = RobustFourierDataset(raw_dir / "train.csv", phase1_split_root("train"), fourier_mode=fourier_mode, image_size=config.image_size, is_train=True, data_limit=data_limit)
    val_ds = RobustFourierDataset(raw_dir / "val.csv", phase1_split_root("val"), fourier_mode=fourier_mode, image_size=config.image_size, is_train=False, data_limit=data_limit)
    test_ds = RobustFourierDataset(raw_dir / "test.csv", phase1_split_root("test"), fourier_mode=fourier_mode, image_size=config.image_size, is_train=False, data_limit=data_limit)

    train_loader = DataLoader(train_ds, batch_size=batch_size, sampler=_balanced_sampler(train_ds, seed), num_workers=num_workers, pin_memory=torch.cuda.is_available(), persistent_workers=num_workers > 0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=torch.cuda.is_available())
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=torch.cuda.is_available())

    # 3. Trainer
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
    test_metrics = trainer.fit()

    # Recarregar melhores pesos
    best_weights = output_dir / "weights" / "best.pth"
    model.load_state_dict(torch.load(best_weights, map_location=device, weights_only=True))
    model.eval()

    val_thr = float(pd.read_csv(output_dir / "results" / "metrics_val.csv").iloc[0]["threshold"])
    val_auc = float(pd.read_csv(output_dir / "results" / "metrics_val.csv").iloc[0]["auc"])
    test_auc = float(pd.read_csv(output_dir / "results" / "metrics_test.csv").iloc[0]["auc"])

    # 4. Avaliações Estendidas (Test-Hard, DF-40, Celeb-DF v2 e FaceForensics++ c23)
    eval_bs = max(batch_size * 2, 64)
    print("\n🔍 Executando avaliações em Test-Hard, DF-40, Celeb-DF v2 e FaceForensics++ c23...")
    row_d = eval_test_d(model, family, fourier_mode, regime, seed, output_dir, config.image_size, eval_bs, num_workers, device, val_thr, data_limit=data_limit)
    row_df40 = eval_df40(model, family, fourier_mode, regime, seed, output_dir, config.image_size, eval_bs, num_workers, device, val_thr, data_limit=data_limit)
    row_celeb = eval_celeb_df(model, family, fourier_mode, output_dir, config.image_size, eval_bs, num_workers, device, val_thr, data_limit=data_limit)
    row_ffpp = eval_ffpp(model, family, fourier_mode, output_dir, config.image_size, eval_bs, num_workers, device, val_thr, data_limit=data_limit)

    elapsed_min = (time.time() - t0) / 60.0
    test_d_auc = row_d["auc"] if row_d else 0.0
    df40_auc = row_df40["auc"] if row_df40 else 0.0
    celeb_video_auc = row_celeb["video_auc"] if row_celeb else 0.0
    ffpp_video_auc = row_ffpp["video_auc"] if row_ffpp else 0.0

    print("\n" + "=" * 75)
    print(f"✅ FINALIZADO COM SUCESSO: {family.upper()} / {fourier_mode.upper()} (finetune_robust)")
    print(f"   Val AUC:        {val_auc*100:.2f}%")
    print(f"   Test AUC Limpo: {test_auc*100:.2f}%")
    print(f"   Test-Hard AUC:  {test_d_auc*100:.2f}%")
    print(f"   Gap ΔAUC:       {(test_auc - test_d_auc)*100:.2f}%")
    print(f"   DF-40 AUC (P1): {df40_auc*100:.2f}%")
    print(f"   Celeb-DF Vídeo: {celeb_video_auc*100:.2f}%")
    print(f"   FF++ c23 Vídeo: {ffpp_video_auc*100:.2f}%")
    print(f"   Tempo Total:    {elapsed_min:.1f} minutos")
    print("=" * 75)


def main():
    parser = argparse.ArgumentParser(description="Treino Robusto de Modelos com Fourier (c/DA).")
    parser.add_argument("--family", type=str, default="dino", choices=["dino", "resnet", "xception", "clip", "vit", "mobilenet"])
    parser.add_argument("--fourier_mode", type=str, default="srm_fourier", choices=["concat", "concat_frequency", "magnitude", "frequency_3", "phase", "complex", "srm", "srm_only", "srm_fourier", "srm_fourier_all", "srm_only_fourier", "srm_only_fourier_all", "none"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--data_limit", type=int, default=None)

    args = parser.parse_args()
    train_robust_fourier(
        family=args.family,
        fourier_mode=args.fourier_mode,
        seed=args.seed,
        epochs=args.epochs,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        device_str=args.device,
        data_limit=args.data_limit,
    )


if __name__ == "__main__":
    main()
