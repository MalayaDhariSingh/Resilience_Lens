"""Loss functions for imbalanced multi-class building damage segmentation.

Implements Focal Loss (Lin et al., 2017) combined with multi-class Soft Dice Loss
to mitigate extreme class imbalance where 'major-damage' and 'destroyed' pixels
are much rarer than 'background' and 'no-damage'.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    """Multi-class Focal Loss (Lin et al., 2017) with optional class weights and ignore index.

    Down-weights easy well-classified pixels (e.g. background / undamaged roofs) via
    the modulating factor ``(1 - p_t)^gamma`` so training concentrates on hard,
    rare damage classes ('minor-damage', 'major-damage', 'destroyed').
    """

    def __init__(
        self,
        gamma: float = 2.0,
        class_weights: list[float] | None = None,
        ignore_index: int = 255,
    ) -> None:
        super().__init__()
        self.gamma = gamma
        self.ignore_index = ignore_index
        if class_weights is not None:
            self.register_buffer("alpha", torch.tensor(class_weights, dtype=torch.float32))
        else:
            self.alpha = None

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        valid_mask = targets != self.ignore_index
        if not valid_mask.any():
            return logits.sum() * 0.0

        safe_targets = targets.clone()
        safe_targets[~valid_mask] = 0

        log_probs = F.log_softmax(logits, dim=1)
        probs = torch.exp(log_probs)

        target_log_p = log_probs.gather(1, safe_targets.unsqueeze(1)).squeeze(1)
        target_p = probs.gather(1, safe_targets.unsqueeze(1)).squeeze(1)

        focal_factor = (1.0 - target_p) ** self.gamma
        loss = -focal_factor * target_log_p

        if self.alpha is not None:
            alpha_t = self.alpha[safe_targets]
            loss = alpha_t * loss

        loss = loss[valid_mask]
        return loss.mean()


class SoftDiceLoss(nn.Module):
    """Multi-class Soft Dice Loss ignoring pixels marked with ``ignore_index``."""

    def __init__(self, num_classes: int = 5, ignore_index: int = 255, smooth: float = 1e-5) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        valid_mask = targets != self.ignore_index
        if not valid_mask.any():
            return logits.sum() * 0.0

        probs = F.softmax(logits, dim=1)
        safe_targets = targets.clone()
        safe_targets[~valid_mask] = 0

        one_hot = F.one_hot(safe_targets, num_classes=self.num_classes).permute(0, 3, 1, 2).float()
        valid_f = valid_mask.unsqueeze(1).float()
        probs = probs * valid_f
        one_hot = one_hot * valid_f

        dims = (0, 2, 3)
        intersection = torch.sum(probs * one_hot, dim=dims)
        cardinality = torch.sum(probs + one_hot, dim=dims)
        present = torch.sum(one_hot, dim=dims) > 0
        if not present.any():
            return logits.sum() * 0.0
        dice_per_class = (2.0 * intersection[present] + self.smooth) / (cardinality[present] + self.smooth)
        return 1.0 - dice_per_class.mean()


class CombinedDamageLoss(nn.Module):
    """Weighted Focal + Soft Dice loss for damage classes + BCE for auxiliary building head."""

    def __init__(
        self,
        num_classes: int = 5,
        focal_gamma: float = 2.0,
        focal_weight: float = 0.6,
        dice_weight: float = 0.4,
        building_loss_weight: float = 0.3,
        class_weights: list[float] | None = None,
        ignore_index: int = 255,
    ) -> None:
        super().__init__()
        self.focal = FocalLoss(gamma=focal_gamma, class_weights=class_weights, ignore_index=ignore_index)
        self.dice = SoftDiceLoss(num_classes=num_classes, ignore_index=ignore_index)
        self.bce = nn.BCEWithLogitsLoss()
        self.focal_weight = focal_weight
        self.dice_weight = dice_weight
        self.building_loss_weight = building_loss_weight

    def forward(
        self,
        damage_logits: torch.Tensor,
        damage_targets: torch.Tensor,
        building_logits: torch.Tensor | None = None,
        building_targets: torch.Tensor | None = None,
    ) -> torch.Tensor:
        loss = self.focal_weight * self.focal(damage_logits, damage_targets) + self.dice_weight * self.dice(
            damage_logits, damage_targets
        )
        if building_logits is not None and building_targets is not None:
            loss = loss + self.building_loss_weight * self.bce(
                building_logits.squeeze(1), building_targets
            )
        return loss
