"""Building damage segmentation models (U-Net, SegFormer-b0, Focal+Dice loss)."""

from __future__ import annotations

DAMAGE_CLASS_NAMES: dict[int, str] = {
    0: "background",
    1: "no-damage",
    2: "minor-damage",
    3: "major-damage",
    4: "destroyed",
}
