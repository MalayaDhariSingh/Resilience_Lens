"""Unit tests for src.models (losses, architectures, metrics)."""

import numpy as np
import torch

from src.models import DAMAGE_CLASS_NAMES
from src.models.damage_models import SegFormerDamageModel, UNetDamageModel
from src.models.losses import CombinedDamageLoss
from src.models.metrics import compute_confusion_matrix, metrics_from_confusion_matrix


def test_damage_class_names_complete() -> None:
    assert len(DAMAGE_CLASS_NAMES) == 5
    assert DAMAGE_CLASS_NAMES[0] == "background"
    assert DAMAGE_CLASS_NAMES[4] == "destroyed"


def test_unet_forward_and_loss() -> None:
    model = UNetDamageModel(encoder_name="resnet18", encoder_weights=None, in_channels=6, num_classes=5)
    x = torch.randn(2, 6, 256, 256)
    out = model(x)
    assert out["damage_logits"].shape == (2, 5, 256, 256)
    assert out["building_logits"].shape == (2, 1, 256, 256)

    dmg_y = torch.randint(0, 5, (2, 256, 256))
    dmg_y[0, 0, 0] = 255  # ignore_index test
    bld_y = (dmg_y > 0).float()
    loss_fn = CombinedDamageLoss(class_weights=[0.3, 1.0, 2.0, 2.5, 3.0])
    loss = loss_fn(out["damage_logits"], dmg_y, out["building_logits"], bld_y)
    assert torch.isfinite(loss)


def test_segformer_forward_random_init() -> None:
    model = SegFormerDamageModel(in_channels=6, num_classes=5, try_pretrained=False)
    x = torch.randn(1, 6, 256, 256)
    out = model(x)
    assert out["damage_logits"].shape == (1, 5, 256, 256)
    assert out["building_logits"].shape == (1, 1, 256, 256)


def test_metrics_computation() -> None:
    targets = np.array([[0, 1, 2], [3, 4, 255]])
    preds = np.array([[0, 1, 2], [3, 1, 0]])
    cm = compute_confusion_matrix(preds, targets, num_classes=5, ignore_index=255)
    assert cm.sum() == 5  # 255 ignored
    m = metrics_from_confusion_matrix(cm)
    assert m["per_class"]["background"]["iou"] == 1.0
    assert m["per_class"]["destroyed"]["iou"] == 0.0
