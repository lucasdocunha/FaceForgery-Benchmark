from __future__ import annotations

import io
import random
from typing import Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageEnhance, ImageFilter
from torchvision import transforms

from src.forensics.srm import extract_srm_residuals


LAPLACIAN_KERNEL = torch.tensor(
    [[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]], dtype=torch.float32
).view(1, 1, 3, 3)

EXPERT_CHANNELS = {
    "rgb": 3,
    "mag": 1,
    "srm": 3,
    "highpass": 1,
    "phase": 1,
    "edge": 1,
}

EXPERT_ORDER = ["rgb", "mag", "srm", "highpass", "phase", "edge"]

EXPERT_SLICES = {
    "rgb": slice(0, 3),
    "mag": slice(3, 4),
    "srm": slice(4, 7),
    "highpass": slice(7, 8),
    "phase": slice(8, 9),
    "edge": slice(9, 10),
}


def get_expert_slices(num_experts: int) -> dict[str, slice]:
    if not (3 <= num_experts <= 6):
        raise ValueError(f"num_experts must be between 3 and 6, got {num_experts}")
    active_keys = EXPERT_ORDER[:num_experts]
    return {k: EXPERT_SLICES[k] for k in active_keys}


def get_total_channels(num_experts: int) -> int:
    slices = get_expert_slices(num_experts)
    last_key = list(slices.keys())[-1]
    return slices[last_key].stop


class MultiDomainMoEAugment:
    """Extrai estocasticamente múltiplos domínios forenses desacoplados para MoE (Treino)."""

    def __init__(
        self,
        image_size: int = 224,
        mean: Tuple[float, float, float] = (0.485, 0.456, 0.406),
        std: Tuple[float, float, float] = (0.229, 0.224, 0.225),
        num_experts: int = 6,
    ):
        self.image_size = image_size
        self.num_experts = num_experts
        self.crop = transforms.RandomResizedCrop(image_size, scale=(0.8, 1.0))
        self.hflip = transforms.RandomHorizontalFlip(p=0.5)
        self.to_tensor = transforms.ToTensor()
        self.normalize = transforms.Normalize(mean=list(mean), std=list(std))
        self.freq_norm = transforms.Normalize(mean=[0.5], std=[0.5])

    def __call__(self, img: Image.Image) -> torch.Tensor:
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

        # 7. Compressão JPEG em memória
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

        # 1. Spatial RGB
        rgb = self.normalize(tensor)

        # 2. Fourier Spectrum
        gray = 0.299 * tensor[0] + 0.587 * tensor[1] + 0.114 * tensor[2]
        spectrum = np.fft.fftshift(np.fft.fft2(gray.numpy()))

        def norm_channel(array: np.ndarray) -> torch.Tensor:
            span = float(array.max() - array.min())
            norm = np.zeros_like(array) if span < 1e-8 else (array - array.min()) / span
            val = torch.from_numpy(norm.astype(np.float32)).unsqueeze(0)
            return self.freq_norm(val)

        # Mag
        mag = norm_channel(np.log1p(np.abs(spectrum)))

        # 3. SRM Residuals
        with torch.no_grad():
            srm = extract_srm_residuals(rgb.unsqueeze(0)).squeeze(0)

        channels = [rgb, mag, srm]

        # 4. Highpass
        if self.num_experts >= 4:
            h, w = spectrum.shape
            y, x = np.ogrid[:h, :w]
            mask = ((y - h // 2) ** 2 + (x - w // 2) ** 2) >= (min(h, w) * 0.12) ** 2
            highpass = norm_channel(np.log1p(np.abs(spectrum) * mask))
            channels.append(highpass)

        # 5. Phase
        if self.num_experts >= 5:
            phase = norm_channel((np.angle(spectrum) + np.pi) / (2 * np.pi))
            channels.append(phase)

        # 6. Laplacian Edge
        if self.num_experts >= 6:
            gray_t = gray.unsqueeze(0).unsqueeze(0)
            edge = F.conv2d(gray_t, LAPLACIAN_KERNEL, padding=1).squeeze(0)
            span = float(edge.max() - edge.min())
            norm_edge = torch.zeros_like(edge) if span < 1e-8 else (edge - edge.min()) / span
            edge_normed = self.freq_norm(norm_edge)
            channels.append(edge_normed)

        return torch.cat(channels, dim=0)


class MultiDomainMoEClean:
    """Extrai deterministicamente múltiplos domínios forenses desacoplados para MoE (Val/Test)."""

    def __init__(
        self,
        image_size: int = 224,
        mean: Tuple[float, float, float] = (0.485, 0.456, 0.406),
        std: Tuple[float, float, float] = (0.229, 0.224, 0.225),
        num_experts: int = 6,
    ):
        self.image_size = image_size
        self.num_experts = num_experts
        self.resize = transforms.Resize((image_size, image_size))
        self.to_tensor = transforms.ToTensor()
        self.normalize = transforms.Normalize(mean=list(mean), std=list(std))
        self.freq_norm = transforms.Normalize(mean=[0.5], std=[0.5])

    def __call__(self, img: Image.Image) -> torch.Tensor:
        img = self.resize(img)
        tensor = self.to_tensor(img)
        rgb = self.normalize(tensor)

        gray = 0.299 * tensor[0] + 0.587 * tensor[1] + 0.114 * tensor[2]
        spectrum = np.fft.fftshift(np.fft.fft2(gray.numpy()))

        def norm_channel(array: np.ndarray) -> torch.Tensor:
            span = float(array.max() - array.min())
            norm = np.zeros_like(array) if span < 1e-8 else (array - array.min()) / span
            val = torch.from_numpy(norm.astype(np.float32)).unsqueeze(0)
            return self.freq_norm(val)

        mag = norm_channel(np.log1p(np.abs(spectrum)))

        with torch.no_grad():
            srm = extract_srm_residuals(rgb.unsqueeze(0)).squeeze(0)

        channels = [rgb, mag, srm]

        if self.num_experts >= 4:
            h, w = spectrum.shape
            y, x = np.ogrid[:h, :w]
            mask = ((y - h // 2) ** 2 + (x - w // 2) ** 2) >= (min(h, w) * 0.12) ** 2
            highpass = norm_channel(np.log1p(np.abs(spectrum) * mask))
            channels.append(highpass)

        if self.num_experts >= 5:
            phase = norm_channel((np.angle(spectrum) + np.pi) / (2 * np.pi))
            channels.append(phase)

        if self.num_experts >= 6:
            gray_t = gray.unsqueeze(0).unsqueeze(0)
            edge = F.conv2d(gray_t, LAPLACIAN_KERNEL, padding=1).squeeze(0)
            span = float(edge.max() - edge.min())
            norm_edge = torch.zeros_like(edge) if span < 1e-8 else (edge - edge.min()) / span
            edge_normed = self.freq_norm(norm_edge)
            channels.append(edge_normed)

        return torch.cat(channels, dim=0)
