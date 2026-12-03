"""Fusão Multidomínio (Zero-Conv e FiLM) sobre Backbones Congelados (DINOv3, CLIP, ResNet).

Suporta tanto a direção direta (backbone RGB† congelado + Fourier/SRM auxiliar) quanto
a direção inversa (backbone SRM-only ou Frequência-only congelado + RGB auxiliar).

Ambas as técnicas (``zero_conv`` e ``film``) são inicializadas estritamente como identidade
na Epoch 0, garantindo equivalência matemática exata com o checkpoint base congelado.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Literal, Optional, Sequence, Tuple

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import CLIPVisionConfig, CLIPVisionModel

from src.forensics.gpu_aux_transforms import AUX_CHANNELS, AuxMode, GPUForensicExtractor
from src.models._channel_adapt import adapt_conv2d_channels, replace_conv2d
from src.models._hf_layers import embeddings as clip_embeddings
from src.models._hf_layers import encoder_layers as clip_encoder_layers
from src.models.clip import CLIPClassifier
from src.models.dino import DINOVisionClassifier
from src.models.resnet import resnet as build_resnet

FusionMode = Literal["zero_conv", "film"]
BackboneFamily = Literal["dino", "clip", "resnet"]

DINO_MODEL_NAMES: Dict[str, str] = {
    "tiny": "convnext_tiny.dinov3_lvd1689m",
    "small": "convnext_small.dinov3_lvd1689m",
    "base": "convnext_base.dinov3_lvd1689m",
    "large": "convnext_large.dinov3_lvd1689m",
}

DINO_STAGE_DIMS: Dict[str, Tuple[int, int, int, int]] = {
    "tiny": (96, 192, 384, 768),
    "small": (96, 192, 384, 768),
    "base": (128, 256, 512, 1024),
    "large": (192, 384, 768, 1536),
}

RESNET_STAGE_DIMS: Dict[str, Tuple[int, int, int, int]] = {
    "resnet18": (64, 128, 256, 512),
    "resnet34": (64, 128, 256, 512),
    "resnet50": (256, 512, 1024, 2048),
}


def _choose_gn_groups(channels: int, max_groups: int = 8) -> int:
    for g in range(min(max_groups, channels), 0, -1):
        if channels % g == 0:
            return g
    return 1


class DWConvResBlock(nn.Module):
    """Bloco residual leve (Depthwise 3x3 + GroupNorm + GELU + Pointwise 1x1)."""

    def __init__(self, channels: int, dropout: float = 0.0):
        super().__init__()
        groups = _choose_gn_groups(channels)
        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels, bias=False),
            nn.GroupNorm(groups, channels),
            nn.GELU(),
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.GroupNorm(groups, channels),
            nn.Dropout2d(dropout) if dropout > 0 else nn.Identity(),
        )
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.block(x))


class AuxSideEncoder(nn.Module):
    """Codificador auxiliar piramidal leve (56x56, 28x28, 14x14, 7x7)."""

    def __init__(
        self,
        in_channels: int,
        stage_dims: Sequence[int] = (32, 64, 128, 256),
        dropout: float = 0.05,
    ):
        super().__init__()
        if len(stage_dims) != 4:
            raise ValueError(f"stage_dims deve ter 4 estágios, recebido: {stage_dims}")
        self.stage_dims = tuple(stage_dims)

        c0, c1, c2, c3 = self.stage_dims
        self.stage0 = nn.Sequential(
            nn.Conv2d(in_channels, c0, kernel_size=4, stride=4, bias=False),
            nn.GroupNorm(_choose_gn_groups(c0), c0),
            nn.GELU(),
            DWConvResBlock(c0, dropout=dropout),
        )
        self.stage1 = nn.Sequential(
            nn.Conv2d(c0, c1, kernel_size=2, stride=2, bias=False),
            nn.GroupNorm(_choose_gn_groups(c1), c1),
            nn.GELU(),
            DWConvResBlock(c1, dropout=dropout),
        )
        self.stage2 = nn.Sequential(
            nn.Conv2d(c1, c2, kernel_size=2, stride=2, bias=False),
            nn.GroupNorm(_choose_gn_groups(c2), c2),
            nn.GELU(),
            DWConvResBlock(c2, dropout=dropout),
        )
        self.stage3 = nn.Sequential(
            nn.Conv2d(c2, c3, kernel_size=2, stride=2, bias=False),
            nn.GroupNorm(_choose_gn_groups(c3), c3),
            nn.GELU(),
            DWConvResBlock(c3, dropout=dropout),
        )

    def forward(self, x_aux: torch.Tensor) -> List[torch.Tensor]:
        s0 = self.stage0(x_aux)
        s1 = self.stage1(s0)
        s2 = self.stage2(s1)
        s3 = self.stage3(s2)
        return [s0, s1, s2, s3]


class ZeroConvInjector(nn.Module):
    """Injeção lateral residual 2D com convolução 1x1 inicializada estritamente em zero."""

    def __init__(self, side_dim: int, main_dim: int, aux_dropout: float = 0.1):
        super().__init__()
        self.aux_dropout = aux_dropout
        self.proj = nn.Conv2d(side_dim, main_dim, kernel_size=1, bias=True)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

        self.register_buffer("ratio_sum", torch.zeros(1), persistent=False)
        self.register_buffer("delta_norm_sum", torch.zeros(1), persistent=False)
        self.register_buffer("sample_count", torch.zeros(1), persistent=False)

    def reset_diagnostics(self) -> None:
        self.ratio_sum.zero_()
        self.delta_norm_sum.zero_()
        self.sample_count.zero_()

    def get_diagnostics(self) -> Dict[str, float]:
        cnt = max(float(self.sample_count.item()), 1.0)
        return {
            "rel_injection_ratio": float(self.ratio_sum.item() / cnt),
            "mean_delta_l2": float(self.delta_norm_sum.item() / cnt),
            "proj_weight_l2": float(self.proj.weight.detach().float().norm().item()),
        }

    def forward(self, h_main: torch.Tensor, s_side: torch.Tensor) -> torch.Tensor:
        delta = self.proj(s_side)
        if self.training and self.aux_dropout > 0.0:
            keep_prob = 1.0 - self.aux_dropout
            mask = (torch.rand(delta.shape[0], 1, 1, 1, device=delta.device, dtype=delta.dtype) < keep_prob).to(delta.dtype)
            delta = delta * (mask / keep_prob)
        elif not self.training:
            with torch.no_grad():
                b = h_main.shape[0]
                d_norm = delta.detach().float().reshape(b, -1).norm(dim=1)
                h_norm = h_main.detach().float().reshape(b, -1).norm(dim=1).clamp_min(1e-6)
                self.ratio_sum += (d_norm / h_norm).sum()
                self.delta_norm_sum += d_norm.sum()
                self.sample_count += b
        return h_main + delta


class FiLMModulator(nn.Module):
    """Modulação Condicional FiLM residual 2D centrada na identidade (init: gamma=1, beta=0)."""

    def __init__(
        self,
        side_dim: int,
        main_dim: int,
        gamma_scale: float = 0.5,
        aux_dropout: float = 0.1,
    ):
        super().__init__()
        self.main_dim = main_dim
        self.gamma_scale = gamma_scale
        self.aux_dropout = aux_dropout

        self.pool = nn.AdaptiveAvgPool2d(1)
        self.mlp = nn.Sequential(
            nn.Linear(side_dim, side_dim),
            nn.GELU(),
            nn.Linear(side_dim, 2 * main_dim),
        )
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

        self.register_buffer("abs_gamma_sum", torch.zeros(1), persistent=False)
        self.register_buffer("abs_beta_sum", torch.zeros(1), persistent=False)
        self.register_buffer("ratio_sum", torch.zeros(1), persistent=False)
        self.register_buffer("sample_count", torch.zeros(1), persistent=False)

    def reset_diagnostics(self) -> None:
        self.abs_gamma_sum.zero_()
        self.abs_beta_sum.zero_()
        self.ratio_sum.zero_()
        self.sample_count.zero_()

    def get_diagnostics(self) -> Dict[str, float]:
        cnt = max(float(self.sample_count.item()), 1.0)
        return {
            "mean_abs_delta_gamma": float(self.abs_gamma_sum.item() / cnt),
            "mean_abs_beta": float(self.abs_beta_sum.item() / cnt),
            "rel_modulation_ratio": float(self.ratio_sum.item() / cnt),
        }

    def forward(self, h_main: torch.Tensor, s_side: torch.Tensor) -> torch.Tensor:
        pooled = self.pool(s_side).flatten(1)
        params = self.mlp(pooled)
        raw_gamma, beta = params.chunk(2, dim=1)
        delta_gamma = self.gamma_scale * torch.tanh(raw_gamma)

        delta_gamma = delta_gamma.unsqueeze(-1).unsqueeze(-1)
        beta = beta.unsqueeze(-1).unsqueeze(-1)

        if self.training and self.aux_dropout > 0.0:
            keep_prob = 1.0 - self.aux_dropout
            mask = (torch.rand(h_main.shape[0], 1, 1, 1, device=h_main.device, dtype=h_main.dtype) < keep_prob).to(h_main.dtype)
            delta_gamma = delta_gamma * (mask / keep_prob)
            beta = beta * (mask / keep_prob)

        h_out = (1.0 + delta_gamma) * h_main + beta

        if not self.training:
            with torch.no_grad():
                b = h_main.shape[0]
                self.abs_gamma_sum += delta_gamma.detach().float().abs().mean(dim=(1, 2, 3)).sum()
                self.abs_beta_sum += beta.detach().float().abs().mean(dim=(1, 2, 3)).sum()
                diff_norm = (h_out - h_main).detach().float().reshape(b, -1).norm(dim=1)
                h_norm = h_main.detach().float().reshape(b, -1).norm(dim=1).clamp_min(1e-6)
                self.ratio_sum += (diff_norm / h_norm).sum()
                self.sample_count += b

        return h_out


class ZeroConvViTInjector(nn.Module):
    """Injeção lateral Zero-Conv para ViT/CLIP sobre tokens espaciais (14x14) + token CLS."""

    def __init__(self, side_dim: int, hidden_dim: int, grid_size: int = 14, aux_dropout: float = 0.1):
        super().__init__()
        self.grid_size = grid_size
        self.aux_dropout = aux_dropout
        self.patch_proj = nn.Conv2d(side_dim, hidden_dim, kernel_size=1, bias=True)
        self.cls_proj = nn.Linear(side_dim, hidden_dim, bias=True)
        nn.init.zeros_(self.patch_proj.weight)
        nn.init.zeros_(self.patch_proj.bias)
        nn.init.zeros_(self.cls_proj.weight)
        nn.init.zeros_(self.cls_proj.bias)

        self.register_buffer("ratio_sum", torch.zeros(1), persistent=False)
        self.register_buffer("delta_norm_sum", torch.zeros(1), persistent=False)
        self.register_buffer("sample_count", torch.zeros(1), persistent=False)

    def reset_diagnostics(self) -> None:
        self.ratio_sum.zero_()
        self.delta_norm_sum.zero_()
        self.sample_count.zero_()

    def get_diagnostics(self) -> Dict[str, float]:
        cnt = max(float(self.sample_count.item()), 1.0)
        return {
            "rel_injection_ratio": float(self.ratio_sum.item() / cnt),
            "mean_delta_l2": float(self.delta_norm_sum.item() / cnt),
            "proj_weight_l2": float(self.patch_proj.weight.detach().float().norm().item()),
        }

    def forward(self, hidden_states: torch.Tensor, s_side: torch.Tensor) -> torch.Tensor:
        # hidden_states: [B, 1 + G*G, D]
        b = hidden_states.shape[0]
        if s_side.shape[-2:] != (self.grid_size, self.grid_size):
            if s_side.shape[-1] > self.grid_size:
                s_grid = F.adaptive_avg_pool2d(s_side, (self.grid_size, self.grid_size))
            else:
                s_grid = F.interpolate(s_side, size=(self.grid_size, self.grid_size), mode="bilinear", align_corners=False)
        else:
            s_grid = s_side

        patch_delta = self.patch_proj(s_grid).flatten(2).transpose(1, 2)  # [B, G*G, D]
        cls_delta = self.cls_proj(s_side.mean(dim=(2, 3))).unsqueeze(1)    # [B, 1, D]
        delta = torch.cat([cls_delta, patch_delta], dim=1)                 # [B, 1 + G*G, D]

        if self.training and self.aux_dropout > 0.0:
            keep_prob = 1.0 - self.aux_dropout
            mask = (torch.rand(b, 1, 1, device=delta.device, dtype=delta.dtype) < keep_prob).to(delta.dtype)
            delta = delta * (mask / keep_prob)
        elif not self.training:
            with torch.no_grad():
                d_norm = delta.detach().float().reshape(b, -1).norm(dim=1)
                h_norm = hidden_states.detach().float().reshape(b, -1).norm(dim=1).clamp_min(1e-6)
                self.ratio_sum += (d_norm / h_norm).sum()
                self.delta_norm_sum += d_norm.sum()
                self.sample_count += b

        return hidden_states + delta


class FiLMViTModulator(nn.Module):
    """Modulação Condicional FiLM para ViT/CLIP sobre tokens [B, N, D] (init: gamma=1, beta=0)."""

    def __init__(self, side_dim: int, hidden_dim: int, gamma_scale: float = 0.5, aux_dropout: float = 0.1):
        super().__init__()
        self.gamma_scale = gamma_scale
        self.aux_dropout = aux_dropout
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.mlp = nn.Sequential(
            nn.Linear(side_dim, side_dim),
            nn.GELU(),
            nn.Linear(side_dim, 2 * hidden_dim),
        )
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

        self.register_buffer("abs_gamma_sum", torch.zeros(1), persistent=False)
        self.register_buffer("abs_beta_sum", torch.zeros(1), persistent=False)
        self.register_buffer("ratio_sum", torch.zeros(1), persistent=False)
        self.register_buffer("sample_count", torch.zeros(1), persistent=False)

    def reset_diagnostics(self) -> None:
        self.abs_gamma_sum.zero_()
        self.abs_beta_sum.zero_()
        self.ratio_sum.zero_()
        self.sample_count.zero_()

    def get_diagnostics(self) -> Dict[str, float]:
        cnt = max(float(self.sample_count.item()), 1.0)
        return {
            "mean_abs_delta_gamma": float(self.abs_gamma_sum.item() / cnt),
            "mean_abs_beta": float(self.abs_beta_sum.item() / cnt),
            "rel_modulation_ratio": float(self.ratio_sum.item() / cnt),
        }

    def forward(self, hidden_states: torch.Tensor, s_side: torch.Tensor) -> torch.Tensor:
        b = hidden_states.shape[0]
        pooled = self.pool(s_side).flatten(1)
        raw_gamma, beta = self.mlp(pooled).chunk(2, dim=1)
        delta_gamma = (self.gamma_scale * torch.tanh(raw_gamma)).unsqueeze(1)  # [B, 1, D]
        beta = beta.unsqueeze(1)                                               # [B, 1, D]

        if self.training and self.aux_dropout > 0.0:
            keep_prob = 1.0 - self.aux_dropout
            mask = (torch.rand(b, 1, 1, device=hidden_states.device, dtype=hidden_states.dtype) < keep_prob).to(hidden_states.dtype)
            delta_gamma = delta_gamma * (mask / keep_prob)
            beta = beta * (mask / keep_prob)

        h_out = (1.0 + delta_gamma) * hidden_states + beta

        if not self.training:
            with torch.no_grad():
                self.abs_gamma_sum += delta_gamma.detach().float().abs().mean(dim=(1, 2)).sum()
                self.abs_beta_sum += beta.detach().float().abs().mean(dim=(1, 2)).sum()
                diff_norm = (h_out - hidden_states).detach().float().reshape(b, -1).norm(dim=1)
                h_norm = hidden_states.detach().float().reshape(b, -1).norm(dim=1).clamp_min(1e-6)
                self.ratio_sum += (diff_norm / h_norm).sum()
                self.sample_count += b

        return h_out


class LateralFusionDINOv3(nn.Module):
    """Fusão lateral (Zero-Conv ou FiLM) sobre DINOv3 ConvNeXt congelado (qualquer base_mode)."""

    def __init__(
        self,
        aux_mode: AuxMode = "fourier_all_srm",
        fusion_mode: FusionMode = "zero_conv",
        checkpoint_path: Optional[Path | str] = None,
        model_size: str = "base",
        base_mode: AuxMode = "rgb",
        side_dims: Sequence[int] = (32, 64, 128, 256),
        freeze_head: bool = False,
        aux_dropout: float = 0.1,
        dropout: float = 0.2,
        image_size: int = 224,
    ):
        super().__init__()
        if fusion_mode not in ("zero_conv", "film"):
            raise ValueError(f"fusion_mode inválido: {fusion_mode!r}")
        if aux_mode not in AUX_CHANNELS or base_mode not in AUX_CHANNELS:
            raise ValueError(f"Modo inválido: base={base_mode!r}, aux={aux_mode!r}")
        if model_size not in DINO_MODEL_NAMES:
            raise ValueError(f"model_size inválido: {model_size!r}")

        self.family = "dino"
        self.base_mode = base_mode
        self.aux_mode = aux_mode
        self.fusion_mode = fusion_mode
        self.model_size = model_size
        self.freeze_head = freeze_head
        self.checkpoint_path = str(checkpoint_path) if checkpoint_path is not None else None

        self.extractor = GPUForensicExtractor(aux_mode=aux_mode, image_size=image_size, base_mode=base_mode)

        arch = DINO_MODEL_NAMES[model_size]
        backbone = timm.create_model(arch, pretrained=False, num_classes=0)
        base_in_ch = AUX_CHANNELS[base_mode]
        if base_in_ch != 3:
            path = "stem.0" if hasattr(backbone, "stem") else "patch_embed.proj"
            replace_conv2d(backbone, path, base_in_ch)
        self.base_model = DINOVisionClassifier(backbone, dropout=dropout)

        if checkpoint_path is not None:
            self.load_base_checkpoint(Path(checkpoint_path))

        for p in self.base_model.backbone.parameters():
            p.requires_grad = False
        self.base_model.backbone.eval()

        for p in self.base_model.classifier.parameters():
            p.requires_grad = not freeze_head
        if freeze_head:
            self.base_model.classifier.eval()

        self.side_encoder = AuxSideEncoder(in_channels=AUX_CHANNELS[aux_mode], stage_dims=side_dims, dropout=0.05)

        main_dims = DINO_STAGE_DIMS[model_size]
        self.fusion_blocks = nn.ModuleList([
            ZeroConvInjector(s_dim, m_dim, aux_dropout=aux_dropout)
            if fusion_mode == "zero_conv"
            else FiLMModulator(s_dim, m_dim, aux_dropout=aux_dropout)
            for s_dim, m_dim in zip(side_dims, main_dims)
        ])

    def load_base_checkpoint(self, ckpt_path: Path) -> None:
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Checkpoint base DINOv3 não encontrado: {ckpt_path}")
        raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        sd = raw["model_state_dict"] if isinstance(raw, dict) and "model_state_dict" in raw else raw
        missing, unexpected = self.base_model.load_state_dict(sd, strict=True)
        if missing or unexpected:
            raise RuntimeError(f"Mismatch ao carregar {ckpt_path}: missing={missing}, unexpected={unexpected}")

    def train(self, mode: bool = True) -> "LateralFusionDINOv3":
        super().train(mode)
        self.base_model.backbone.eval()
        if self.freeze_head:
            self.base_model.classifier.eval()
        return self

    def reset_diagnostics(self) -> None:
        for blk in self.fusion_blocks:
            blk.reset_diagnostics()

    def get_fusion_diagnostics(self) -> Dict[str, Dict[str, float]]:
        return {f"stage_{i}": blk.get_diagnostics() for i, blk in enumerate(self.fusion_blocks)}

    def trainable_parameter_groups(self, aux_lr: float = 5e-4, head_lr: float = 1e-4, weight_decay: float = 1e-2) -> List[Dict]:
        aux_params = list(self.side_encoder.parameters()) + list(self.fusion_blocks.parameters())
        groups = [{"params": [p for p in aux_params if p.requires_grad], "lr": aux_lr, "weight_decay": weight_decay}]
        if not self.freeze_head:
            head_params = [p for p in self.base_model.classifier.parameters() if p.requires_grad]
            if head_params:
                groups.append({"params": head_params, "lr": head_lr, "weight_decay": 1e-4})
        return groups

    def forward_from_tensors(self, x_base: torch.Tensor, x_aux: torch.Tensor) -> torch.Tensor:
        side_feats = self.side_encoder(x_aux)
        backbone = self.base_model.backbone
        with torch.no_grad():
            h = backbone.stem(x_base)
        for i, stage in enumerate(backbone.stages):
            if i == 0:
                with torch.no_grad():
                    h = stage(h)
            else:
                h = stage(h)
            h = self.fusion_blocks[i](h, side_feats[i])
        h = backbone.norm_pre(h)
        feat = h.mean((2, 3)) if h.ndim == 4 else (h[:, 0] if h.ndim == 3 else h)
        return self.base_model.classifier(feat)

    def forward(self, rgb_raw: torch.Tensor) -> torch.Tensor:
        x_base, x_aux = self.extractor(rgb_raw)
        return self.forward_from_tensors(x_base, x_aux)


class LateralFusionCLIP(nn.Module):
    """Fusão lateral (Zero-Conv ou FiLM) sobre CLIP ViT-B/16 congelado (taps nas camadas 2, 5, 8, 11)."""

    TAP_LAYERS: Tuple[int, int, int, int] = (2, 5, 8, 11)

    def __init__(
        self,
        aux_mode: AuxMode = "fourier_all_srm",
        fusion_mode: FusionMode = "zero_conv",
        checkpoint_path: Optional[Path | str] = None,
        base_mode: AuxMode = "rgb",
        side_dims: Sequence[int] = (32, 64, 128, 256),
        freeze_head: bool = False,
        aux_dropout: float = 0.1,
        dropout: float = 0.2,
        image_size: int = 224,
    ):
        super().__init__()
        if fusion_mode not in ("zero_conv", "film"):
            raise ValueError(f"fusion_mode inválido: {fusion_mode!r}")

        self.family = "clip"
        self.base_mode = base_mode
        self.aux_mode = aux_mode
        self.fusion_mode = fusion_mode
        self.freeze_head = freeze_head
        self.checkpoint_path = str(checkpoint_path) if checkpoint_path is not None else None

        self.extractor = GPUForensicExtractor(aux_mode=aux_mode, image_size=image_size, base_mode=base_mode)

        base_in_ch = AUX_CHANNELS[base_mode]
        cfg = CLIPVisionConfig(
            image_size=image_size,
            patch_size=16,
            hidden_size=768,
            num_hidden_layers=12,
            num_attention_heads=12,
            intermediate_size=3072,
            num_channels=base_in_ch,
            projection_dim=512,
        )
        backbone = CLIPVisionModel(cfg)
        backbone.set_attn_implementation("eager")
        self.base_model = CLIPClassifier(backbone, dropout=dropout)

        if checkpoint_path is not None:
            self.load_base_checkpoint(Path(checkpoint_path))

        for p in self.base_model.backbone.parameters():
            p.requires_grad = False
        self.base_model.backbone.eval()

        for p in self.base_model.classifier.parameters():
            p.requires_grad = not freeze_head
        if freeze_head:
            self.base_model.classifier.eval()

        self.side_encoder = AuxSideEncoder(in_channels=AUX_CHANNELS[aux_mode], stage_dims=side_dims, dropout=0.05)

        hidden_dim = backbone.config.hidden_size
        grid_size = image_size // 16
        self.fusion_blocks = nn.ModuleList([
            ZeroConvViTInjector(s_dim, hidden_dim, grid_size=grid_size, aux_dropout=aux_dropout)
            if fusion_mode == "zero_conv"
            else FiLMViTModulator(s_dim, hidden_dim, aux_dropout=aux_dropout)
            for s_dim in side_dims
        ])
        self._tap_map = {layer_idx: i for i, layer_idx in enumerate(self.TAP_LAYERS)}

    def load_base_checkpoint(self, ckpt_path: Path) -> None:
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Checkpoint base CLIP não encontrado: {ckpt_path}")
        raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        sd = raw["model_state_dict"] if isinstance(raw, dict) and "model_state_dict" in raw else raw
        missing, unexpected = self.base_model.load_state_dict(sd, strict=True)
        if missing or unexpected:
            raise RuntimeError(f"Mismatch ao carregar {ckpt_path}: missing={missing}, unexpected={unexpected}")

    def train(self, mode: bool = True) -> "LateralFusionCLIP":
        super().train(mode)
        self.base_model.backbone.eval()
        if self.freeze_head:
            self.base_model.classifier.eval()
        return self

    def reset_diagnostics(self) -> None:
        for blk in self.fusion_blocks:
            blk.reset_diagnostics()

    def get_fusion_diagnostics(self) -> Dict[str, Dict[str, float]]:
        return {f"stage_{i}": blk.get_diagnostics() for i, blk in enumerate(self.fusion_blocks)}

    def trainable_parameter_groups(self, aux_lr: float = 5e-4, head_lr: float = 1e-4, weight_decay: float = 1e-2) -> List[Dict]:
        aux_params = list(self.side_encoder.parameters()) + list(self.fusion_blocks.parameters())
        groups = [{"params": [p for p in aux_params if p.requires_grad], "lr": aux_lr, "weight_decay": weight_decay}]
        if not self.freeze_head:
            head_params = [p for p in self.base_model.classifier.parameters() if p.requires_grad]
            if head_params:
                groups.append({"params": head_params, "lr": head_lr, "weight_decay": 1e-4})
        return groups

    def forward_from_tensors(self, x_base: torch.Tensor, x_aux: torch.Tensor) -> torch.Tensor:
        side_feats = self.side_encoder(x_aux)
        backbone = self.base_model.backbone
        emb = clip_embeddings(backbone)
        layers = clip_encoder_layers(backbone)
        pre_ln = getattr(backbone, "pre_layrnorm", getattr(getattr(backbone, "vision_model", None), "pre_layrnorm", None))
        post_ln = getattr(backbone, "post_layernorm", getattr(getattr(backbone, "vision_model", None), "post_layernorm", None))

        first_tap = self.TAP_LAYERS[0]
        with torch.no_grad():
            hidden_states = emb(x_base)
            hidden_states = pre_ln(hidden_states)

        for idx, layer in enumerate(layers):
            if idx <= first_tap:
                with torch.no_grad():
                    out = layer(hidden_states, attention_mask=None)
                    hidden_states = out[0] if isinstance(out, tuple) else out
            else:
                out = layer(hidden_states, attention_mask=None)
                hidden_states = out[0] if isinstance(out, tuple) else out

            if idx in self._tap_map:
                stage_i = self._tap_map[idx]
                hidden_states = self.fusion_blocks[stage_i](hidden_states, side_feats[stage_i])

        pooled = post_ln(hidden_states[:, 0, :])
        return self.base_model.classifier(pooled)

    def forward(self, rgb_raw: torch.Tensor) -> torch.Tensor:
        x_base, x_aux = self.extractor(rgb_raw)
        return self.forward_from_tensors(x_base, x_aux)


class LateralFusionResNet(nn.Module):
    """Fusão lateral (Zero-Conv ou FiLM) sobre ResNet congelada (ex.: ResNet-18 SRM-only† + RGB)."""

    def __init__(
        self,
        aux_mode: AuxMode = "rgb",
        fusion_mode: FusionMode = "zero_conv",
        checkpoint_path: Optional[Path | str] = None,
        architecture: str = "resnet18",
        base_mode: AuxMode = "srm_only",
        side_dims: Sequence[int] = (32, 64, 128, 256),
        freeze_head: bool = False,
        aux_dropout: float = 0.1,
        dropout: float = 0.2,
        image_size: int = 224,
    ):
        super().__init__()
        if fusion_mode not in ("zero_conv", "film"):
            raise ValueError(f"fusion_mode inválido: {fusion_mode!r}")
        if architecture not in RESNET_STAGE_DIMS:
            raise ValueError(f"architecture inválida: {architecture!r}")

        self.family = "resnet"
        self.architecture = architecture
        self.base_mode = base_mode
        self.aux_mode = aux_mode
        self.fusion_mode = fusion_mode
        self.freeze_head = freeze_head
        self.checkpoint_path = str(checkpoint_path) if checkpoint_path is not None else None

        self.extractor = GPUForensicExtractor(aux_mode=aux_mode, image_size=image_size, base_mode=base_mode)

        base_in_ch = AUX_CHANNELS[base_mode]
        self.base_model = build_resnet(
            num_classes=2,
            pretrained=False,
            architecture=architecture,
            dropout=dropout,
            in_channels=base_in_ch,
            allow_pretrained=False,
        )

        if checkpoint_path is not None:
            self.load_base_checkpoint(Path(checkpoint_path))

        for name, p in self.base_model.named_parameters():
            if name.startswith("fc."):
                p.requires_grad = not freeze_head
            else:
                p.requires_grad = False
        self.base_model.eval()
        if not freeze_head:
            self.base_model.fc.train()

        self.side_encoder = AuxSideEncoder(in_channels=AUX_CHANNELS[aux_mode], stage_dims=side_dims, dropout=0.05)

        main_dims = RESNET_STAGE_DIMS[architecture]
        self.fusion_blocks = nn.ModuleList([
            ZeroConvInjector(s_dim, m_dim, aux_dropout=aux_dropout)
            if fusion_mode == "zero_conv"
            else FiLMModulator(s_dim, m_dim, aux_dropout=aux_dropout)
            for s_dim, m_dim in zip(side_dims, main_dims)
        ])

    def load_base_checkpoint(self, ckpt_path: Path) -> None:
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Checkpoint base ResNet não encontrado: {ckpt_path}")
        raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        sd = raw["model_state_dict"] if isinstance(raw, dict) and "model_state_dict" in raw else raw
        missing, unexpected = self.base_model.load_state_dict(sd, strict=True)
        if missing or unexpected:
            raise RuntimeError(f"Mismatch ao carregar {ckpt_path}: missing={missing}, unexpected={unexpected}")

    def train(self, mode: bool = True) -> "LateralFusionResNet":
        super().train(mode)
        # Mantém conv1/bn1/layer1..4 SEMPRE em eval() (crítico para BatchNorm congelada!)
        self.base_model.eval()
        if not self.freeze_head and mode:
            self.base_model.fc.train()
        return self

    def reset_diagnostics(self) -> None:
        for blk in self.fusion_blocks:
            blk.reset_diagnostics()

    def get_fusion_diagnostics(self) -> Dict[str, Dict[str, float]]:
        return {f"stage_{i}": blk.get_diagnostics() for i, blk in enumerate(self.fusion_blocks)}

    def trainable_parameter_groups(self, aux_lr: float = 5e-4, head_lr: float = 1e-4, weight_decay: float = 1e-2) -> List[Dict]:
        aux_params = list(self.side_encoder.parameters()) + list(self.fusion_blocks.parameters())
        groups = [{"params": [p for p in aux_params if p.requires_grad], "lr": aux_lr, "weight_decay": weight_decay}]
        if not self.freeze_head:
            head_params = [p for p in self.base_model.fc.parameters() if p.requires_grad]
            if head_params:
                groups.append({"params": head_params, "lr": head_lr, "weight_decay": 1e-4})
        return groups

    def forward_from_tensors(self, x_base: torch.Tensor, x_aux: torch.Tensor) -> torch.Tensor:
        side_feats = self.side_encoder(x_aux)
        bm = self.base_model
        with torch.no_grad():
            h = bm.conv1(x_base)
            h = bm.bn1(h)
            h = bm.relu(h)
            h = bm.maxpool(h)
            h = bm.layer1(h)
        h = self.fusion_blocks[0](h, side_feats[0])
        h = bm.layer2(h)
        h = self.fusion_blocks[1](h, side_feats[1])
        h = bm.layer3(h)
        h = self.fusion_blocks[2](h, side_feats[2])
        h = bm.layer4(h)
        h = self.fusion_blocks[3](h, side_feats[3])
        h = bm.avgpool(h)
        h = torch.flatten(h, 1)
        return bm.fc(h)

    def forward(self, rgb_raw: torch.Tensor) -> torch.Tensor:
        x_base, x_aux = self.extractor(rgb_raw)
        return self.forward_from_tensors(x_base, x_aux)


def build_lateral_fusion_model(
    family: BackboneFamily = "dino",
    base_mode: AuxMode = "rgb",
    aux_mode: AuxMode = "fourier_all_srm",
    fusion_mode: FusionMode = "zero_conv",
    checkpoint_path: Optional[Path | str] = None,
    freeze_head: bool = False,
    aux_dropout: float = 0.1,
    dropout: float = 0.2,
    image_size: int = 224,
) -> nn.Module:
    if family == "dino":
        return LateralFusionDINOv3(
            aux_mode=aux_mode,
            fusion_mode=fusion_mode,
            checkpoint_path=checkpoint_path,
            model_size="base",
            base_mode=base_mode,
            freeze_head=freeze_head,
            aux_dropout=aux_dropout,
            dropout=dropout,
            image_size=image_size,
        )
    if family == "clip":
        return LateralFusionCLIP(
            aux_mode=aux_mode,
            fusion_mode=fusion_mode,
            checkpoint_path=checkpoint_path,
            base_mode=base_mode,
            freeze_head=freeze_head,
            aux_dropout=aux_dropout,
            dropout=dropout,
            image_size=image_size,
        )
    if family == "resnet":
        return LateralFusionResNet(
            aux_mode=aux_mode,
            fusion_mode=fusion_mode,
            checkpoint_path=checkpoint_path,
            architecture="resnet18",
            base_mode=base_mode,
            freeze_head=freeze_head,
            aux_dropout=aux_dropout,
            dropout=dropout,
            image_size=image_size,
        )
    raise ValueError(f"Família não suportada para fusão lateral: {family!r}")
