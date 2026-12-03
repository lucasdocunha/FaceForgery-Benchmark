"""Fusão Lateral Multi-Ramo Desacoplada (Parallel Multi-Branch Zero-Conv).

Em vez de empilhar modalidades de coordenadas incompatíveis (ex.: SRM espacial (x,y)
e FFT espectral (u,v)) na entrada de uma única CNN, cada domínio auxiliar possui seu
próprio ``AuxSideEncoder`` leve e seus próprios blocos ``Zero-Conv`` independentes:

    h'_i = h_i + sum_{b in branches} ZeroConv^{(b)}_i(s^{(b)}_i)

Propriedades:
- Identidade matemática exata na Epoch 0 (todos os Zero-Conv iniciam em 0).
- Backbone RGB† (CLIP ViT-B/16 ou DINOv3 ConvNeXt-Base) 100% congelado.
- Branch dropout independente por ramo durante o treino (evita dominância de 1 ramo).
- Diagnósticos por ramo e por estágio salvos em JSON para interpretabilidade.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Literal, Optional, Sequence, Tuple

import timm
import torch
import torch.nn as nn
from transformers import CLIPVisionConfig, CLIPVisionModel

from src.forensics.gpu_aux_transforms import AUX_CHANNELS, AuxMode, GPUForensicExtractor
from src.models._hf_layers import embeddings as clip_embeddings
from src.models._hf_layers import encoder_layers as clip_encoder_layers
from src.models.clip import CLIPClassifier
from src.models.dino import DINOVisionClassifier
from src.models.lateral_fusion import (
    DINO_MODEL_NAMES,
    DINO_STAGE_DIMS,
    AuxSideEncoder,
    ZeroConvInjector,
    ZeroConvViTInjector,
)

MultiBranchFamily = Literal["dino", "clip"]


class MultiDomainGPUExtractor(nn.Module):
    """Extrai ``rgb_norm`` e um dicionário ``{branch_name: tensor}`` em um único passo na GPU."""

    def __init__(self, branch_modes: Sequence[AuxMode], image_size: int = 224):
        super().__init__()
        if not branch_modes:
            raise ValueError("branch_modes não pode ser vazio.")
        for m in branch_modes:
            if m not in AUX_CHANNELS:
                raise ValueError(f"Modo inválido em branch_modes: {m!r}")
        self.branch_modes = tuple(branch_modes)
        # Reaproveita GPUForensicExtractor com superset de componentes para evitar FFT duplicada
        needs_srm = any(m in ("srm_only", "fourier_all_srm") for m in self.branch_modes)
        needs_fft = any(m in ("fft_mag", "fft_phase", "fft_highpass", "fft_all", "fourier_all_srm") for m in self.branch_modes)
        if needs_srm and needs_fft:
            superset: AuxMode = "fourier_all_srm"
        elif needs_fft:
            superset = "fft_all"
        elif needs_srm:
            superset = "srm_only"
        else:
            superset = "rgb"
        self.superset_mode = superset
        self._base = GPUForensicExtractor(aux_mode=superset, image_size=image_size, base_mode="rgb")

    @torch.no_grad()
    def forward(self, rgb_raw: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        rgb_norm, super_aux = self._base(rgb_raw)
        # Desempacota os canais exatos do superset sem recalcular FFT/SRM
        comps: Dict[str, torch.Tensor] = {"rgb": rgb_norm}
        if self.superset_mode == "fourier_all_srm":
            comps["srm_only"] = super_aux[:, 0:3]
            comps["fft_mag"] = super_aux[:, 3:4]
            comps["fft_phase"] = super_aux[:, 4:5]
            comps["fft_highpass"] = super_aux[:, 5:6]
            comps["fft_all"] = super_aux[:, 3:6]
            comps["fourier_all_srm"] = super_aux
        elif self.superset_mode == "fft_all":
            comps["fft_mag"] = super_aux[:, 0:1]
            comps["fft_phase"] = super_aux[:, 1:2]
            comps["fft_highpass"] = super_aux[:, 2:3]
            comps["fft_all"] = super_aux
        elif self.superset_mode == "srm_only":
            comps["srm_only"] = super_aux

        branch_tensors = {m: comps[m] for m in self.branch_modes}
        return rgb_norm, branch_tensors


class MultiBranchLateralDINOv3(nn.Module):
    """Múltiplos ramos auxiliares desacoplados injetando via Zero-Conv no DINOv3 RGB† congelado."""

    def __init__(
        self,
        branch_modes: Sequence[AuxMode] = ("fft_highpass", "srm_only"),
        checkpoint_path: Optional[Path | str] = None,
        model_size: str = "base",
        side_dims: Sequence[int] = (24, 48, 96, 192),
        freeze_head: bool = False,
        branch_dropout: float = 0.15,
        dropout: float = 0.2,
        image_size: int = 224,
    ):
        super().__init__()
        self.family = "dino"
        self.branch_modes = tuple(branch_modes)
        self.freeze_head = freeze_head
        self.checkpoint_path = str(checkpoint_path) if checkpoint_path is not None else None

        self.extractor = MultiDomainGPUExtractor(branch_modes=self.branch_modes, image_size=image_size)

        backbone = timm.create_model(DINO_MODEL_NAMES[model_size], pretrained=False, num_classes=0)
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

        main_dims = DINO_STAGE_DIMS[model_size]
        self.side_encoders = nn.ModuleDict()
        self.fusion_branches = nn.ModuleDict()
        for b in self.branch_modes:
            self.side_encoders[b] = AuxSideEncoder(
                in_channels=AUX_CHANNELS[b], stage_dims=side_dims, dropout=0.05
            )
            self.fusion_branches[b] = nn.ModuleList([
                ZeroConvInjector(s_dim, m_dim, aux_dropout=branch_dropout)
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

    def train(self, mode: bool = True) -> "MultiBranchLateralDINOv3":
        super().train(mode)
        self.base_model.backbone.eval()
        if self.freeze_head:
            self.base_model.classifier.eval()
        return self

    def reset_diagnostics(self) -> None:
        for b in self.branch_modes:
            for blk in self.fusion_branches[b]:
                blk.reset_diagnostics()

    def get_fusion_diagnostics(self) -> Dict[str, Dict[str, Dict[str, float]]]:
        return {
            b: {f"stage_{i}": blk.get_diagnostics() for i, blk in enumerate(self.fusion_branches[b])}
            for b in self.branch_modes
        }

    def trainable_parameter_groups(self, aux_lr: float = 5e-4, head_lr: float = 1e-4, weight_decay: float = 1e-2) -> List[Dict]:
        aux_params = list(self.side_encoders.parameters()) + list(self.fusion_branches.parameters())
        groups = [{"params": [p for p in aux_params if p.requires_grad], "lr": aux_lr, "weight_decay": weight_decay}]
        if not self.freeze_head:
            head_params = [p for p in self.base_model.classifier.parameters() if p.requires_grad]
            if head_params:
                groups.append({"params": head_params, "lr": head_lr, "weight_decay": 1e-4})
        return groups

    def forward(self, rgb_raw: torch.Tensor) -> torch.Tensor:
        rgb_norm, branch_inputs = self.extractor(rgb_raw)
        side_feats_by_branch = {b: self.side_encoders[b](branch_inputs[b]) for b in self.branch_modes}

        backbone = self.base_model.backbone
        with torch.no_grad():
            h = backbone.stem(rgb_norm)

        for i, stage in enumerate(backbone.stages):
            if i == 0:
                with torch.no_grad():
                    h = stage(h)
            else:
                h = stage(h)

            # Soma residual paralela de cada ramo desacoplado sobre o mesmo h_i
            h_base_stage = h
            delta_total = None
            for b in self.branch_modes:
                h_b = self.fusion_branches[b][i](h_base_stage, side_feats_by_branch[b][i])
                d_b = h_b - h_base_stage
                delta_total = d_b if delta_total is None else (delta_total + d_b)
            h = h_base_stage + delta_total

        h = backbone.norm_pre(h)
        feat = h.mean((2, 3)) if h.ndim == 4 else (h[:, 0] if h.ndim == 3 else h)
        return self.base_model.classifier(feat)


class MultiBranchLateralCLIP(nn.Module):
    """Múltiplos ramos auxiliares desacoplados injetando via Zero-Conv no CLIP ViT-B/16 RGB†.

    Usa taps em (2, 5, 8, 10) para que os 4 estágios (inclusive patches espaciais do estágio 3)
    passem pela atenção da camada 11 antes do pooling do token CLS.
    """

    TAP_LAYERS: Tuple[int, int, int, int] = (2, 5, 8, 10)

    def __init__(
        self,
        branch_modes: Sequence[AuxMode] = ("fft_mag", "srm_only"),
        checkpoint_path: Optional[Path | str] = None,
        side_dims: Sequence[int] = (24, 48, 96, 192),
        freeze_head: bool = False,
        branch_dropout: float = 0.15,
        dropout: float = 0.2,
        image_size: int = 224,
    ):
        super().__init__()
        self.family = "clip"
        self.branch_modes = tuple(branch_modes)
        self.freeze_head = freeze_head
        self.checkpoint_path = str(checkpoint_path) if checkpoint_path is not None else None

        self.extractor = MultiDomainGPUExtractor(branch_modes=self.branch_modes, image_size=image_size)

        cfg = CLIPVisionConfig(
            image_size=image_size,
            patch_size=16,
            hidden_size=768,
            num_hidden_layers=12,
            num_attention_heads=12,
            intermediate_size=3072,
            num_channels=3,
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

        hidden_dim = backbone.config.hidden_size
        grid_size = image_size // 16
        self.side_encoders = nn.ModuleDict()
        self.fusion_branches = nn.ModuleDict()
        for b in self.branch_modes:
            self.side_encoders[b] = AuxSideEncoder(
                in_channels=AUX_CHANNELS[b], stage_dims=side_dims, dropout=0.05
            )
            self.fusion_branches[b] = nn.ModuleList([
                ZeroConvViTInjector(s_dim, hidden_dim, grid_size=grid_size, aux_dropout=branch_dropout)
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

    def train(self, mode: bool = True) -> "MultiBranchLateralCLIP":
        super().train(mode)
        self.base_model.backbone.eval()
        if self.freeze_head:
            self.base_model.classifier.eval()
        return self

    def reset_diagnostics(self) -> None:
        for b in self.branch_modes:
            for blk in self.fusion_branches[b]:
                blk.reset_diagnostics()

    def get_fusion_diagnostics(self) -> Dict[str, Dict[str, Dict[str, float]]]:
        return {
            b: {f"stage_{i}": blk.get_diagnostics() for i, blk in enumerate(self.fusion_branches[b])}
            for b in self.branch_modes
        }

    def trainable_parameter_groups(self, aux_lr: float = 5e-4, head_lr: float = 1e-4, weight_decay: float = 1e-2) -> List[Dict]:
        aux_params = list(self.side_encoders.parameters()) + list(self.fusion_branches.parameters())
        groups = [{"params": [p for p in aux_params if p.requires_grad], "lr": aux_lr, "weight_decay": weight_decay}]
        if not self.freeze_head:
            head_params = [p for p in self.base_model.classifier.parameters() if p.requires_grad]
            if head_params:
                groups.append({"params": head_params, "lr": head_lr, "weight_decay": 1e-4})
        return groups

    def forward(self, rgb_raw: torch.Tensor) -> torch.Tensor:
        rgb_norm, branch_inputs = self.extractor(rgb_raw)
        side_feats_by_branch = {b: self.side_encoders[b](branch_inputs[b]) for b in self.branch_modes}

        backbone = self.base_model.backbone
        emb = clip_embeddings(backbone)
        layers = clip_encoder_layers(backbone)
        pre_ln = getattr(backbone, "pre_layrnorm", getattr(getattr(backbone, "vision_model", None), "pre_layrnorm", None))
        post_ln = getattr(backbone, "post_layernorm", getattr(getattr(backbone, "vision_model", None), "post_layernorm", None))

        first_tap = self.TAP_LAYERS[0]
        with torch.no_grad():
            hidden_states = emb(rgb_norm)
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
                h_base_stage = hidden_states
                delta_total = None
                for b in self.branch_modes:
                    h_b = self.fusion_branches[b][stage_i](h_base_stage, side_feats_by_branch[b][stage_i])
                    d_b = h_b - h_base_stage
                    delta_total = d_b if delta_total is None else (delta_total + d_b)
                hidden_states = h_base_stage + delta_total

        pooled = post_ln(hidden_states[:, 0, :])
        return self.base_model.classifier(pooled)


def build_multibranch_lateral(
    family: MultiBranchFamily = "clip",
    branch_modes: Sequence[AuxMode] = ("fft_mag", "srm_only"),
    checkpoint_path: Optional[Path | str] = None,
    freeze_head: bool = False,
    branch_dropout: float = 0.15,
    dropout: float = 0.2,
    image_size: int = 224,
) -> nn.Module:
    if family == "clip":
        return MultiBranchLateralCLIP(
            branch_modes=branch_modes,
            checkpoint_path=checkpoint_path,
            freeze_head=freeze_head,
            branch_dropout=branch_dropout,
            dropout=dropout,
            image_size=image_size,
        )
    if family == "dino":
        return MultiBranchLateralDINOv3(
            branch_modes=branch_modes,
            checkpoint_path=checkpoint_path,
            model_size="base",
            freeze_head=freeze_head,
            branch_dropout=branch_dropout,
            dropout=dropout,
            image_size=image_size,
        )
    raise ValueError(f"Família não suportada em MultiBranchLateral: {family!r}")
