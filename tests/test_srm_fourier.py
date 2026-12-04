import torch
from PIL import Image
import numpy as np

from src.pipelines.config import TrainingConfig, FOURIER_CHANNELS
from src.data.data import encode_pil_image, FOURIER_CHANNELS as DATA_CHANNELS
from src.models.registry import get_model_spec
from scripts.train_robust_fourier import RobustFourierAugment, CleanFourierTransform


def test_srm_fourier_config_channels():
    assert FOURIER_CHANNELS["srm_fourier"] == 7
    assert FOURIER_CHANNELS["srm_fourier_all"] == 9
    assert FOURIER_CHANNELS["srm_only_fourier"] == 4
    assert FOURIER_CHANNELS["srm_only_fourier_all"] == 6
    assert DATA_CHANNELS["srm_fourier"] == 7
    assert DATA_CHANNELS["srm_fourier_all"] == 9
    assert DATA_CHANNELS["srm_only_fourier"] == 4
    assert DATA_CHANNELS["srm_only_fourier_all"] == 6

    cfg7 = TrainingConfig(model_family="resnet", fourier_mode="srm_fourier")
    assert cfg7.in_channels == 7

    cfg9 = TrainingConfig(model_family="dino", fourier_mode="srm_fourier_all")
    assert cfg9.in_channels == 9

    cfg4 = TrainingConfig(model_family="resnet", fourier_mode="srm_only_fourier")
    assert cfg4.in_channels == 4

    cfg6 = TrainingConfig(model_family="dino", fourier_mode="srm_only_fourier_all")
    assert cfg6.in_channels == 6


def test_encode_pil_image_srm_fourier():
    img = Image.new("RGB", (224, 224), color=(128, 64, 32))
    t7 = encode_pil_image(img, "srm_fourier", 224)
    assert t7.shape == (7, 224, 224)
    assert not torch.isnan(t7).any()
    assert not torch.isinf(t7).any()

    t9 = encode_pil_image(img, "srm_fourier_all", 224)
    assert t9.shape == (9, 224, 224)
    assert not torch.isnan(t9).any()

    t4 = encode_pil_image(img, "srm_only_fourier", 224)
    assert t4.shape == (4, 224, 224)
    assert not torch.isnan(t4).any()

    t6 = encode_pil_image(img, "srm_only_fourier_all", 224)
    assert t6.shape == (6, 224, 224)
    assert not torch.isnan(t6).any()


def test_robust_and_clean_transforms_srm_fourier():
    img = Image.new("RGB", (256, 256), color=(200, 100, 50))
    robust_aug = RobustFourierAugment(image_size=224)
    clean_tf = CleanFourierTransform(image_size=224)

    # Robust Augment
    out_robust = robust_aug(img, "srm_fourier")
    assert out_robust.shape == (7, 224, 224)
    assert not torch.isnan(out_robust).any()

    # Clean Transform
    out_clean = clean_tf(img, "srm_fourier")
    assert out_clean.shape == (7, 224, 224)
    assert not torch.isnan(out_clean).any()

    # 9-channel version
    out_robust9 = robust_aug(img, "srm_fourier_all")
    assert out_robust9.shape == (9, 224, 224)

    out_clean9 = clean_tf(img, "srm_fourier_all")
    assert out_clean9.shape == (9, 224, 224)

    # 6-channel srm_only_fourier_all version (Sem RGB)
    out_robust6 = robust_aug(img, "srm_only_fourier_all")
    assert out_robust6.shape == (6, 224, 224)

    out_clean6 = clean_tf(img, "srm_only_fourier_all")
    assert out_clean6.shape == (6, 224, 224)

    # 4-channel srm_only_fourier version (Sem RGB)
    out_robust4 = robust_aug(img, "srm_only_fourier")
    assert out_robust4.shape == (4, 224, 224)

    out_clean4 = clean_tf(img, "srm_only_fourier")
    assert out_clean4.shape == (4, 224, 224)


def test_model_forward_backward_srm_fourier():
    cfg = TrainingConfig(model_family="resnet", fourier_mode="srm_fourier")
    spec = get_model_spec("resnet")
    model = spec.build(cfg)
    spec.unfreeze_for_finetune(model, 2)

    x = torch.randn(2, 7, 224, 224, requires_grad=True)
    out = model(x)
    assert out.shape == (2, 2)

    loss = out.sum()
    loss.backward()
    assert model.fc[1].weight.grad is not None
    assert x.grad is not None
    assert x.grad.shape == (2, 7, 224, 224)
