"""Testes unitários para Fusão Lateral Multi-Ramo Desacoplada (Parallel Zero-Conv)."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from src.models.multibranch_lateral import build_multibranch_lateral

CLIP_CKPT = Path("/media/ssd2/lucas.ocunha/models-tcc/clip/none/finetune_robust/seed_42/weights/best.pth")
DINO_CKPT = Path("/media/ssd2/lucas.ocunha/models-tcc/dino/none/finetune_robust/seed_42/weights/best.pth")


@pytest.mark.parametrize(
    "family,branches,ckpt_path",
    [
        ("clip", ["fft_mag", "srm_only"], CLIP_CKPT),
        ("clip", ["fft_mag", "fft_highpass", "fft_phase", "srm_only"], CLIP_CKPT),
        ("dino", ["fft_highpass", "srm_only"], DINO_CKPT),
        ("dino", ["fft_mag", "fft_highpass", "srm_only"], DINO_CKPT),
    ],
)
def test_multibranch_exact_epoch0_identity_and_per_branch_grads(
    family: str,
    branches: list[str],
    ckpt_path: Path,
) -> None:
    torch.manual_seed(0)
    x_raw = torch.rand(2, 3, 224, 224)

    ckpt = ckpt_path if ckpt_path.exists() else None
    model = build_multibranch_lateral(
        family=family,  # type: ignore[arg-type]
        branch_modes=branches,  # type: ignore[arg-type]
        checkpoint_path=ckpt,
        freeze_head=False,
        branch_dropout=0.0,
    )
    model.eval()

    # 1. Identidade exata na Epoch 0 vs backbone RGB† puro
    with torch.no_grad():
        rgb_norm, branch_inputs = model.extractor(x_raw)
        assert set(branch_inputs.keys()) == set(branches)
        logits_base = model.base_model(rgb_norm)
        logits_mb = model(x_raw)

    max_diff = float((logits_mb - logits_base).abs().max().item())
    assert max_diff < 1e-4, f"{family} {branches}: diff Ep0={max_diff}"

    # 2. Backbone estritamente congelado; cada ramo recebe gradiente (inclusive stage 3 do CLIP!)
    model.train()
    assert not model.base_model.backbone.training
    assert all(not p.requires_grad for p in model.base_model.backbone.parameters())

    opt = torch.optim.AdamW(model.trainable_parameter_groups(aux_lr=1e-3, head_lr=1e-4))
    y = torch.tensor([0, 1], dtype=torch.long)

    for step in range(2):
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(model(x_raw), y)
        loss.backward()
        assert all(p.grad is None for p in model.base_model.backbone.parameters())
        if step == 0:
            # Verifica que TODOS os ramos E TODOS os 4 estágios (inclusive stage_3 do CLIP!) recebem gradiente
            for b in branches:
                for st_idx, blk in enumerate(model.fusion_branches[b]):
                    g = sum(p.grad.detach().abs().sum().item() for p in blk.parameters() if p.grad is not None)
                    assert g > 0.0, f"Gradiente zero no ramo {b} stage_{st_idx}!"
        else:
            for b in branches:
                sg = sum(
                    p.grad.detach().abs().sum().item()
                    for p in model.side_encoders[b].parameters()
                    if p.grad is not None
                )
                assert sg > 0.0, f"Gradiente zero no side_encoder de {b}!"
        opt.step()

    # 3. Diagnósticos separados por ramo e estágio
    model.eval()
    model.reset_diagnostics()
    with torch.no_grad():
        _ = model(x_raw)
    diag = model.get_fusion_diagnostics()
    assert set(diag.keys()) == set(branches)
    for b in branches:
        assert set(diag[b].keys()) == {"stage_0", "stage_1", "stage_2", "stage_3"}
