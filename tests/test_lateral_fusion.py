"""Testes unitários para Fusão Lateral (Zero-Conv e FiLM) e Extrator Forense GPU."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image
from torchvision import transforms

from src.data.data import encode_pil_image
from src.forensics.gpu_aux_transforms import AUX_CHANNELS, GPUForensicExtractor
from src.models.lateral_fusion import LateralFusionDINOv3, build_lateral_fusion_model

BASE_CKPT_SEED42 = Path("/media/ssd2/lucas.ocunha/models-tcc/dino/none/finetune_robust/seed_42/weights/best.pth")
CLIP_CKPT_SEED42 = Path("/media/ssd2/lucas.ocunha/models-tcc/clip/none/finetune_robust/seed_42/weights/best.pth")
RESNET_SRM_CKPT_SEED42 = Path("/media/ssd2/lucas.ocunha/models-tcc/resnet/srm_only/finetune_robust/seed_42/weights/best.pth")
DINO_SRM_CKPT_SEED42 = Path("/media/ssd2/lucas.ocunha/models-tcc/dino/srm_only/finetune_robust/seed_42/weights/best.pth")
DINO_MAG_CKPT_SEED42 = Path("/media/ssd2/lucas.ocunha/models-tcc/dino/magnitude/finetune/seed_42/weights/best.pth")


def _make_synthetic_pil(seed: int = 0, size: int = 224) -> Image.Image:
    rng = np.random.default_rng(seed)
    arr = rng.integers(0, 256, size=(size, size, 3), dtype=np.uint8)
    return Image.fromarray(arr, mode="RGB")


@pytest.mark.parametrize(
    "aux_mode,expected_ch",
    [
        ("fourier_all_srm", 6),
        ("fft_mag", 1),
        ("fft_phase", 1),
        ("fft_highpass", 1),
        ("srm_only", 3),
        ("fft_all", 3),
    ],
)
def test_gpu_forensic_extractor_shapes_and_equivalence(aux_mode: str, expected_ch: int) -> None:
    pil_img = _make_synthetic_pil(seed=7, size=224)
    rgb_raw = transforms.ToTensor()(pil_img).unsqueeze(0)  # [1, 3, 224, 224]

    extractor = GPUForensicExtractor(aux_mode=aux_mode, image_size=224)  # type: ignore[arg-type]
    rgb_norm, aux = extractor(rgb_raw)

    assert rgb_norm.shape == (1, 3, 224, 224)
    assert aux.shape == (1, expected_ch, 224, 224)
    assert torch.isfinite(rgb_norm).all()
    assert torch.isfinite(aux).all()

    # Comparação numérica direta com encode_pil_image (src/data/data.py)
    ref_all = encode_pil_image(pil_img, "srm_fourier_all", 224)  # [9, 224, 224]: rgb(3), srm(3), mag(1), phase(1), hp(1)
    assert torch.allclose(rgb_norm[0], ref_all[0:3], atol=1e-5)

    if aux_mode == "srm_only":
        assert torch.allclose(aux[0], ref_all[3:6], atol=1e-4)
    elif aux_mode == "fft_mag":
        assert torch.allclose(aux[0], ref_all[6:7], atol=1e-4)
    elif aux_mode == "fft_highpass":
        assert torch.allclose(aux[0], ref_all[8:9], atol=1e-4)
    elif aux_mode == "fourier_all_srm":
        # SRM, Mag e Highpass devem bater exatamente; Phase tem igualdade modular em ±π (branch cut float32 vs float64)
        assert torch.allclose(aux[0, 0:3], ref_all[3:6], atol=1e-4)
        assert torch.allclose(aux[0, 3:4], ref_all[6:7], atol=1e-4)
        phase_diff = (aux[0, 4:5] - ref_all[7:8]).abs()
        # Diferença modular na circunferência [-1, 1] (onde -1 e +1 representam ±π)
        circular_diff = torch.minimum(phase_diff, (2.0 - phase_diff).abs())
        assert float(circular_diff.max().item()) < 5e-3
        assert torch.allclose(aux[0, 5:6], ref_all[8:9], atol=1e-4)


@pytest.mark.parametrize("fusion_mode", ["zero_conv", "film"])
@pytest.mark.parametrize("aux_mode", ["fourier_all_srm", "fft_mag", "srm_only"])
def test_exact_identity_at_epoch_0_and_strict_freezing(fusion_mode: str, aux_mode: str) -> None:
    torch.manual_seed(0)
    x_raw = torch.rand(2, 3, 224, 224)

    ckpt = BASE_CKPT_SEED42 if BASE_CKPT_SEED42.exists() else None
    model = LateralFusionDINOv3(
        aux_mode=aux_mode,  # type: ignore[arg-type]
        fusion_mode=fusion_mode,  # type: ignore[arg-type]
        checkpoint_path=ckpt,
        model_size="base" if ckpt is not None else "tiny",
        freeze_head=False,
        aux_dropout=0.0,
    )
    model.eval()

    # 1. Backbone congelado estritamente
    assert all(not p.requires_grad for p in model.base_model.backbone.parameters())
    assert all(p.requires_grad for p in model.side_encoder.parameters())
    assert all(p.requires_grad for p in model.fusion_blocks.parameters())

    # 2. Equivalência matemática exata na Epoch 0 vs backbone RGB puro
    with torch.no_grad():
        rgb_norm, _ = model.extractor(x_raw)
        logits_base = model.base_model(rgb_norm)
        logits_fused = model(x_raw)

    max_diff = float((logits_fused - logits_base).abs().max().item())
    assert max_diff < 1e-5, f"Esperado identidade exata na Epoch 0 ({fusion_mode}/{aux_mode}), diff={max_diff}"

    # 3. Fluxo de gradiente até side_encoder e fusion_blocks sem alterar 1 único peso do backbone
    model.train()
    assert not model.base_model.backbone.training  # backbone permanece em eval()

    backbone_snap = {k: v.detach().clone() for k, v in model.base_model.backbone.state_dict().items()}
    optimizer = torch.optim.AdamW(model.trainable_parameter_groups(aux_lr=1e-3, head_lr=1e-4))
    y = torch.tensor([0, 1], dtype=torch.long)

    # Passo 1: gradiente chega em fusion_blocks (Zero-Conv / última linear do FiLM)
    logits = model(x_raw)
    loss = torch.nn.functional.cross_entropy(logits, y)
    loss.backward()

    fusion_grad_norm = sum(
        p.grad.detach().abs().sum().item() for p in model.fusion_blocks.parameters() if p.grad is not None
    )
    assert fusion_grad_norm > 0.0
    assert all(p.grad is None for p in model.base_model.backbone.parameters())
    optimizer.step()
    optimizer.zero_grad()

    # Passo 2: após o 1º step, pesos de fusão != 0 -> gradiente flui até side_encoder
    logits2 = model(x_raw)
    loss2 = torch.nn.functional.cross_entropy(logits2, y)
    loss2.backward()

    side_grad_norm = sum(
        p.grad.detach().abs().sum().item() for p in model.side_encoder.parameters() if p.grad is not None
    )
    assert side_grad_norm > 0.0
    optimizer.step()

    # Nenhum peso do backbone congelado pode ter mudado
    for k, v in model.base_model.backbone.state_dict().items():
        assert torch.equal(v, backbone_snap[k]), f"Peso congelado do backbone mudou: {k}"

    # 4. Diagnósticos de fusão em eval()
    model.eval()
    model.reset_diagnostics()
    with torch.no_grad():
        _ = model(x_raw)
    diag = model.get_fusion_diagnostics()
    assert set(diag.keys()) == {"stage_0", "stage_1", "stage_2", "stage_3"}
    if fusion_mode == "zero_conv":
        assert all("rel_injection_ratio" in d for d in diag.values())
    else:
        assert all("mean_abs_delta_gamma" in d and "mean_abs_beta" in d for d in diag.values())


@pytest.mark.parametrize(
    "family,base_mode,aux_mode,fusion_mode,ckpt_path",
    [
        ("clip", "rgb", "fourier_all_srm", "zero_conv", CLIP_CKPT_SEED42),
        ("clip", "rgb", "fft_highpass", "film", CLIP_CKPT_SEED42),
        ("resnet", "srm_only", "rgb", "zero_conv", RESNET_SRM_CKPT_SEED42),
        ("dino", "srm_only", "rgb", "zero_conv", DINO_SRM_CKPT_SEED42),
        ("dino", "fft_mag", "rgb", "zero_conv", DINO_MAG_CKPT_SEED42),
    ],
)
def test_multifamily_and_inverted_direction_identity_and_grads(
    family: str,
    base_mode: str,
    aux_mode: str,
    fusion_mode: str,
    ckpt_path: Path,
) -> None:
    torch.manual_seed(1)
    x_raw = torch.rand(2, 3, 224, 224)

    ckpt = ckpt_path if ckpt_path.exists() else None
    model = build_lateral_fusion_model(
        family=family,  # type: ignore[arg-type]
        base_mode=base_mode,  # type: ignore[arg-type]
        aux_mode=aux_mode,  # type: ignore[arg-type]
        fusion_mode=fusion_mode,  # type: ignore[arg-type]
        checkpoint_path=ckpt,
        freeze_head=False,
        aux_dropout=0.0,
    )
    model.eval()

    with torch.no_grad():
        x_base, _ = model.extractor(x_raw)
        logits_base = model.base_model(x_base)
        logits_fused = model(x_raw)

    max_diff = float((logits_fused - logits_base).abs().max().item())
    assert max_diff < 1e-4, f"{family}/{base_mode}/{aux_mode}/{fusion_mode} Ep0 diff={max_diff}"

    # Verifica congelamento estrito do backbone + fluxo de gradiente até side_encoder
    model.train()
    if family == "resnet":
        backbone_params = [p for n, p in model.base_model.named_parameters() if not n.startswith("fc.")]
        assert not model.base_model.bn1.training
    else:
        backbone_params = list(model.base_model.backbone.parameters())
        assert not model.base_model.backbone.training

    assert all(not p.requires_grad for p in backbone_params)

    opt = torch.optim.AdamW(model.trainable_parameter_groups(aux_lr=1e-3, head_lr=1e-4))
    y = torch.tensor([0, 1], dtype=torch.long)

    for step in range(2):
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(model(x_raw), y)
        loss.backward()
        assert all(p.grad is None for p in backbone_params)
        if step == 0:
            fg = sum(p.grad.detach().abs().sum().item() for p in model.fusion_blocks.parameters() if p.grad is not None)
            assert fg > 0.0
        else:
            sg = sum(p.grad.detach().abs().sum().item() for p in model.side_encoder.parameters() if p.grad is not None)
            assert sg > 0.0
        opt.step()
