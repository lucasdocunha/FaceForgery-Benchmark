"""Extração forense vetorial em GPU (FFT 2D + SRM + RGB) e augmentação robusta para fusão lateral.

Calcula tanto a representação do backbone congelado (``base_mode``) quanto a entrada do
ramo auxiliar (``aux_mode``) em batch diretamente na GPU sobre o tensor RGB pós-augmentação,
suportando tanto a direção direta (RGB† + Freq/SRM) quanto a direção inversa
(Freq-only / SRM-only + RGB).
"""

from __future__ import annotations

import io
import math
import random
from typing import Dict, Literal, Tuple

import torch
import torch.nn as nn
from PIL import Image, ImageEnhance, ImageFilter
from torchvision import transforms

from src.forensics.srm import SRMConv2d

AuxMode = Literal[
    "rgb",
    "fourier_all_srm",
    "fft_mag",
    "fft_phase",
    "fft_highpass",
    "srm_only",
    "fft_all",
]

AUX_CHANNELS: Dict[str, int] = {
    "rgb": 3,              # RGB normalizado ImageNet (3) — usado na direção inversa
    "fourier_all_srm": 6,  # SRM (3) + Mag (1) + Phase (1) + Highpass (1)
    "fft_mag": 1,          # Magnitude FFT (1)
    "fft_phase": 1,        # Fase FFT (1)
    "fft_highpass": 1,     # Passa-Alta FFT circular (1)
    "srm_only": 3,         # Resíduos SRM (3)
    "fft_all": 3,          # Mag (1) + Phase (1) + Highpass (1)
}

ORDERED_AUX_MODES: Tuple[AuxMode, ...] = (
    "fourier_all_srm",
    "fft_mag",
    "fft_phase",
    "fft_highpass",
    "srm_only",
)

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class RobustRGBTransform:
    """Transformação de treino com RandomizedRobustAugment retornando RGB bruto [0, 1]."""

    def __init__(self, image_size: int = 224):
        self.image_size = image_size
        self.crop = transforms.RandomResizedCrop(image_size, scale=(0.8, 1.0))
        self.hflip = transforms.RandomHorizontalFlip(p=0.5)
        self.to_tensor = transforms.ToTensor()

    def __call__(self, img: Image.Image) -> torch.Tensor:
        img = self.crop(img)
        img = self.hflip(img)

        if random.random() < 0.5:
            angle = random.uniform(-30.0, 30.0)
            img = img.rotate(angle, resample=Image.BILINEAR)

        if random.random() < 0.5:
            img = ImageEnhance.Contrast(img).enhance(random.uniform(0.4, 1.8))

        if random.random() < 0.5:
            img = ImageEnhance.Brightness(img).enhance(random.uniform(0.5, 1.8))

        if random.random() < 0.3:
            img = ImageEnhance.Sharpness(img).enhance(random.uniform(0.2, 2.0))

        if random.random() < 0.3:
            img = img.filter(ImageFilter.GaussianBlur(random.uniform(0.5, 2.0)))

        if random.random() < 0.5:
            q = random.randint(25, 90)
            buf = io.BytesIO()
            img.save(buf, format="JPEG", quality=q)
            buf.seek(0)
            img = Image.open(buf).convert("RGB")

        tensor = self.to_tensor(img)

        if random.random() < 0.5:
            sigma = random.uniform(0.01, 0.08)
            tensor = (tensor + torch.randn_like(tensor) * sigma).clamp(0.0, 1.0)

        return tensor


class CleanRGBTransform:
    """Transformação determinística de validação/teste retornando RGB bruto [0, 1]."""

    def __init__(self, image_size: int = 224):
        self.resize = transforms.Resize((image_size, image_size))
        self.to_tensor = transforms.ToTensor()

    def __call__(self, img: Image.Image) -> torch.Tensor:
        return self.to_tensor(self.resize(img))


def _minmax_to_neg1_pos1(x: torch.Tensor) -> torch.Tensor:
    """Normaliza cada amostra [B, 1, H, W] para [0, 1] e depois para [-1, 1]."""
    b = x.shape[0]
    flat = x.reshape(b, -1)
    xmin = flat.min(dim=1).values.view(b, 1, 1, 1)
    xmax = flat.max(dim=1).values.view(b, 1, 1, 1)
    span = xmax - xmin
    norm = torch.where(span < 1e-8, torch.zeros_like(x), (x - xmin) / span.clamp_min(1e-8))
    return norm * 2.0 - 1.0


class GPUForensicExtractor(nn.Module):
    """Extrai ``(x_base, x_aux)`` em batch na GPU conforme ``base_mode`` e ``aux_mode``."""

    def __init__(
        self,
        aux_mode: AuxMode = "fourier_all_srm",
        image_size: int = 224,
        base_mode: AuxMode = "rgb",
    ):
        super().__init__()
        if aux_mode not in AUX_CHANNELS:
            raise ValueError(f"aux_mode inválido: {aux_mode!r}. Válidos: {list(AUX_CHANNELS)}")
        if base_mode not in AUX_CHANNELS:
            raise ValueError(f"base_mode inválido: {base_mode!r}. Válidos: {list(AUX_CHANNELS)}")

        self.base_mode = base_mode
        self.aux_mode = aux_mode
        self.base_channels = AUX_CHANNELS[base_mode]
        self.aux_channels = AUX_CHANNELS[aux_mode]
        self.image_size = image_size

        mean = torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1)
        std = torch.tensor(IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1)
        self.register_buffer("mean", mean, persistent=False)
        self.register_buffer("std", std, persistent=False)

        active = {base_mode, aux_mode}
        self.needs_srm = bool(active & {"fourier_all_srm", "srm_only"})
        self.needs_fft = bool(active & {"fourier_all_srm", "fft_mag", "fft_phase", "fft_highpass", "fft_all"})
        self.needs_mag = bool(active & {"fourier_all_srm", "fft_mag", "fft_all"})
        self.needs_phase = bool(active & {"fourier_all_srm", "fft_phase", "fft_all"})
        self.needs_highpass = bool(active & {"fourier_all_srm", "fft_highpass", "fft_all"})

        self.srm = SRMConv2d(mode="residual_only", truncation=3.0) if self.needs_srm else None
        if self.needs_highpass:
            self.register_buffer("hp_mask", self._build_highpass_mask(image_size, image_size), persistent=False)
        else:
            self.hp_mask = None

    @staticmethod
    def _build_highpass_mask(h: int, w: int, device: torch.device | None = None) -> torch.Tensor:
        y = torch.arange(h, device=device, dtype=torch.float32).view(h, 1)
        x = torch.arange(w, device=device, dtype=torch.float32).view(1, w)
        cy, cx = float(h // 2), float(w // 2)
        radius = min(h, w) * 0.12
        mask = ((y - cy) ** 2 + (x - cx) ** 2) >= (radius ** 2)
        return mask.to(torch.float32).view(1, 1, h, w)

    @staticmethod
    def _assemble(mode: AuxMode, comps: Dict[str, torch.Tensor]) -> torch.Tensor:
        if mode == "rgb":
            return comps["rgb"]
        if mode == "srm_only":
            return comps["srm"]
        if mode == "fft_mag":
            return comps["mag"]
        if mode == "fft_phase":
            return comps["phase"]
        if mode == "fft_highpass":
            return comps["highpass"]
        if mode == "fft_all":
            return torch.cat([comps["mag"], comps["phase"], comps["highpass"]], dim=1)
        if mode == "fourier_all_srm":
            return torch.cat([comps["srm"], comps["mag"], comps["phase"], comps["highpass"]], dim=1)
        raise ValueError(f"Modo inválido: {mode!r}")

    @torch.no_grad()
    def forward(self, rgb_raw: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Recebe ``rgb_raw`` em [0, 1] [B, 3, H, W] e retorna ``(x_base, x_aux)``."""
        with torch.amp.autocast(device_type=rgb_raw.device.type, enabled=False):
            rgb_f = rgb_raw.float()
            rgb_norm = (rgb_f - self.mean) / self.std

            comps: Dict[str, torch.Tensor] = {"rgb": rgb_norm}

            if self.needs_srm:
                assert self.srm is not None
                comps["srm"] = self.srm(rgb_norm)

            if self.needs_fft:
                gray = 0.299 * rgb_f[:, 0:1] + 0.587 * rgb_f[:, 1:2] + 0.114 * rgb_f[:, 2:3]
                fshift = torch.fft.fftshift(torch.fft.fft2(gray), dim=(-2, -1))
                abs_spec = torch.abs(fshift)

                if self.needs_mag:
                    comps["mag"] = _minmax_to_neg1_pos1(torch.log1p(abs_spec))

                if self.needs_phase:
                    phase_01 = (torch.angle(fshift) + math.pi) / (2.0 * math.pi)
                    comps["phase"] = phase_01 * 2.0 - 1.0

                if self.needs_highpass:
                    _, _, h, w = gray.shape
                    if self.hp_mask is not None and self.hp_mask.shape[-2:] == (h, w):
                        mask = self.hp_mask
                    else:
                        mask = self._build_highpass_mask(h, w, device=gray.device)
                    comps["highpass"] = _minmax_to_neg1_pos1(torch.log1p(abs_spec * mask))

            x_base = torch.nan_to_num(self._assemble(self.base_mode, comps), nan=0.0, posinf=1.0, neginf=-1.0)
            x_aux = torch.nan_to_num(self._assemble(self.aux_mode, comps), nan=0.0, posinf=1.0, neginf=-1.0)
            return x_base, x_aux
