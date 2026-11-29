from __future__ import annotations

from typing import Dict, List, Literal, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

from src.forensics.moe_transforms import (
    EXPERT_CHANNELS,
    EXPERT_ORDER,
    get_expert_slices,
)
from src.models._channel_adapt import adapt_conv2d_channels, replace_conv2d


class ExpertBackbone(nn.Module):
    """Encapsula o backbone especialista e sua cabeça de classificação própria."""

    def __init__(
        self,
        domain_name: str,
        in_channels: int,
        family: str = "mobilenet",
        model_size: str = "tiny",
        mobilenet_variant: str = "small",
        pretrained: bool = False,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.domain_name = domain_name
        self.in_channels = in_channels
        self.family = family

        if family == "mobilenet":
            builder = (
                models.mobilenet_v3_small
                if mobilenet_variant == "small"
                else models.mobilenet_v3_large
            )
            base = builder(weights="DEFAULT" if pretrained else None)
            if in_channels != 3:
                base.features[0][0] = adapt_conv2d_channels(base.features[0][0], in_channels)
            self.features = base.features
            self.avgpool = base.avgpool
            feat_dim = base.classifier[0].in_features
            self.head = nn.Sequential(
                nn.Linear(feat_dim, 128),
                nn.Hardswish(),
                nn.Dropout(dropout),
                nn.Linear(128, 2),
            )
            self.feat_dim = feat_dim

        elif family == "dino":
            import timm
            names = {
                "tiny": "convnext_tiny.dinov3_lvd1689m",
                "small": "convnext_small.dinov3_lvd1689m",
                "base": "convnext_base.dinov3_lvd1689m",
            }
            arch = names.get(model_size, "convnext_tiny.dinov3_lvd1689m")
            backbone = timm.create_model(arch, pretrained=pretrained, num_classes=0)
            if in_channels != 3:
                path = "stem.0" if hasattr(backbone, "stem") else "patch_embed.proj"
                replace_conv2d(backbone, path, in_channels)
            self.backbone = backbone
            feat_dim = backbone.num_features
            self.head = nn.Sequential(
                nn.LayerNorm(feat_dim),
                nn.Dropout(dropout),
                nn.Linear(feat_dim, 2),
            )
            self.feat_dim = feat_dim
        else:
            raise ValueError(f"Família de modelo não suportada em MoE: {family}")

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        if self.family == "mobilenet":
            x = self.features(x)
            x = self.avgpool(x)
            return torch.flatten(x, 1)
        else:
            feat = self.backbone.forward_features(x)
            if feat.ndim == 4:
                feat = feat.mean((2, 3))
            elif feat.ndim == 3:
                feat = feat[:, 0]
            return feat

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        feat = self.extract_features(x)
        logits = self.head(feat)
        return feat, logits


class MoERouter(nn.Module):
    """Router dinâmico que atribui pesos aos especialistas com base na representação conjunta."""

    def __init__(
        self,
        num_experts: int,
        feature_dim: int,
        routing_mode: Literal["soft", "top_k"] = "soft",
        top_k: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.num_experts = num_experts
        self.routing_mode = routing_mode
        self.top_k = min(top_k, num_experts)

        hidden_dim = max(64, min(256, (num_experts * feature_dim) // 4))
        self.norm = nn.LayerNorm(num_experts * feature_dim)
        self.gate = nn.Sequential(
            nn.Linear(num_experts * feature_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_experts),
        )

    def forward(self, concat_features: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        concat_features = self.norm(concat_features)
        gate_logits = self.gate(concat_features)

        if self.routing_mode == "top_k" and self.top_k < self.num_experts:
            top_vals, top_indices = torch.topk(gate_logits, self.top_k, dim=-1)
            zeros = torch.full_like(gate_logits, -float("inf"))
            zeros.scatter_(-1, top_indices, top_vals)
            weights = F.softmax(zeros, dim=-1)
        else:
            weights = F.softmax(gate_logits, dim=-1)

        return weights, gate_logits


class MultiDomainMoE(nn.Module):
    """Mixture of Experts Multidomínio com 3 a 6 Especialistas Forenses.
    
    Cada especialista opera sobre uma representação física/matemática distinta
    (RGB espacial, Magnitude FFT, Resíduos SRM, Passa-Alta FFT, Fase FFT, Bordas Laplaciano).
    """

    def __init__(
        self,
        family: str = "mobilenet",
        num_experts: int = 3,
        routing_mode: Literal["soft", "top_k"] = "soft",
        top_k: int = 2,
        model_size: str = "tiny",
        mobilenet_variant: str = "small",
        pretrained: bool = False,
        dropout: float = 0.2,
        aux_loss_weight: float = 0.01,
        indiv_loss_weight: float = 0.2,
    ):
        super().__init__()
        if not (3 <= num_experts <= 6):
            raise ValueError(f"num_experts deve estar entre 3 e 6, recebido: {num_experts}")

        self.family = family
        self.num_experts = num_experts
        self.routing_mode = routing_mode
        self.top_k = top_k
        self.aux_loss_weight = aux_loss_weight
        self.indiv_loss_weight = indiv_loss_weight
        self.domain_names = EXPERT_ORDER[:num_experts]
        self.slices = get_expert_slices(num_experts)

        # Construir especialistas
        self.experts = nn.ModuleList()
        feat_dim = None
        for name in self.domain_names:
            in_ch = EXPERT_CHANNELS[name]
            expert = ExpertBackbone(
                domain_name=name,
                in_channels=in_ch,
                family=family,
                model_size=model_size,
                mobilenet_variant=mobilenet_variant,
                pretrained=pretrained,
                dropout=dropout,
            )
            self.experts.append(expert)
            feat_dim = expert.feat_dim

        # Router Gating Network
        self.router = MoERouter(
            num_experts=num_experts,
            feature_dim=feat_dim,
            routing_mode=routing_mode,
            top_k=top_k,
            dropout=dropout,
        )

        # Buffer para rastreamento de pesos médios durante validação/teste
        self.register_buffer("weight_accum", torch.zeros(num_experts))
        self.register_buffer("weight_count", torch.zeros(1))
        self.last_routing_weights: Optional[torch.Tensor] = None
        self.last_aux_loss: float = 0.0

    def reset_routing_stats(self) -> None:
        self.weight_accum.zero_()
        self.weight_count.zero_()

    def get_average_routing_weights(self) -> Dict[str, float]:
        if self.weight_count.item() == 0:
            return {name: 1.0 / self.num_experts for name in self.domain_names}
        avg = (self.weight_accum / self.weight_count.item()).cpu().tolist()
        return {name: float(val) for name, val in zip(self.domain_names, avg)}

    def forward(
        self,
        x: torch.Tensor,
        return_details: bool = False,
    ) -> torch.Tensor | Tuple[torch.Tensor, torch.Tensor, List[torch.Tensor]]:
        feats: List[torch.Tensor] = []
        expert_logits: List[torch.Tensor] = []

        # Pass forward em cada especialista no seu domínio específico
        for i, (name, expert) in enumerate(zip(self.domain_names, self.experts)):
            sl = self.slices[name]
            x_i = x[:, sl]
            f_i, logit_i = expert(x_i)
            feats.append(f_i)
            expert_logits.append(logit_i)

        # Vetor conjunto de representações para o Router
        concat_feats = torch.cat(feats, dim=-1)
        weights, gate_logits = self.router(concat_feats)
        self.last_routing_weights = weights.detach()

        # Acumular estatísticas se em modo eval
        if not self.training:
            with torch.no_grad():
                self.weight_accum += weights.detach().sum(dim=0)
                self.weight_count += weights.size(0)

        # Combinação ponderada de logits especialistas: sum(g_i * y_i)
        # weights: [B, K], expert_logits: K x [B, 2]
        stacked_logits = torch.stack(expert_logits, dim=1)  # [B, K, 2]
        moe_logits = (weights.unsqueeze(-1) * stacked_logits).sum(dim=1)  # [B, 2]
        moe_logits = torch.clamp(moe_logits, min=-30.0, max=30.0)

        if return_details:
            return moe_logits, weights, expert_logits
        return moe_logits


def build_moe_multidomain(
    family: str = "mobilenet",
    num_experts: int = 3,
    routing_mode: Literal["soft", "top_k"] = "soft",
    top_k: int = 2,
    model_size: str = "tiny",
    mobilenet_variant: str = "small",
    pretrained: bool = False,
    dropout: float = 0.2,
) -> MultiDomainMoE:
    return MultiDomainMoE(
        family=family,
        num_experts=num_experts,
        routing_mode=routing_mode,
        top_k=top_k,
        model_size=model_size,
        mobilenet_variant=mobilenet_variant,
        pretrained=pretrained,
        dropout=dropout,
    )
