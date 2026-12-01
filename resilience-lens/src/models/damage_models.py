"""Building damage segmentation architectures (Model A: U-Net, Model B: SegFormer-b0).

References:
- U-Net: Ronneberger et al. (2015) via segmentation_models_pytorch
- SegFormer: Xie et al. (2021) via HuggingFace nvidia/mit-b0
- Early-fusion 6-channel pre/post input: lightweight approximation inspired by
  ChangeFormer (Bandara & Patel, 2022)
- Auxiliary building localization head: simplified take on the two-stage xView2 idea
  (localize buildings + classify damage)
"""

from __future__ import annotations

import warnings
from typing import Any

import segmentation_models_pytorch as smp
import torch
import torch.nn as nn
import torch.nn.functional as F


class UNetDamageModel(nn.Module):
    """Model A: Lightweight 6-channel U-Net with an auxiliary building-localization head."""

    def __init__(
        self,
        encoder_name: str = "resnet18",
        encoder_weights: str | None = "imagenet",
        in_channels: int = 6,
        num_classes: int = 5,
    ) -> None:
        super().__init__()
        self.used_pretrained = False
        try:
            self.unet = smp.Unet(
                encoder_name=encoder_name,
                encoder_weights=encoder_weights,
                in_channels=in_channels,
                classes=num_classes,
            )
            self.used_pretrained = encoder_weights is not None
        except Exception as exc:  # pragma: no cover - offline fallback
            warnings.warn(
                f"Could not load pretrained weights '{encoder_weights}' for {encoder_name} ({exc}). "
                "Falling back to random initialization.",
                RuntimeWarning,
                stacklevel=2,
            )
            self.unet = smp.Unet(
                encoder_name=encoder_name,
                encoder_weights=None,
                in_channels=in_channels,
                classes=num_classes,
            )

        # Simplified xView2 two-stage idea: auxiliary 1-channel building footprint head
        # predicting building vs non-building from the shared decoder output.
        decoder_out_ch = 16
        self.building_head = nn.Conv2d(decoder_out_ch, 1, kernel_size=1)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        features = self.unet.encoder(x)
        decoder_out = self.unet.decoder(features)
        damage_logits = self.unet.segmentation_head(decoder_out)
        building_logits = self.building_head(decoder_out)
        return {
            "damage_logits": damage_logits,
            "building_logits": building_logits,
        }


class SegFormerDamageModel(nn.Module):
    """Model B: SegFormer-b0 (nvidia/mit-b0) adapted to 6-channel pre/post input."""

    def __init__(
        self,
        pretrained_name: str = "nvidia/mit-b0",
        in_channels: int = 6,
        num_classes: int = 5,
        try_pretrained: bool = True,
    ) -> None:
        super().__init__()
        from transformers import SegformerConfig, SegformerForSemanticSegmentation

        self.used_pretrained = False
        model: SegformerForSemanticSegmentation | None = None
        if try_pretrained:
            try:
                model = SegformerForSemanticSegmentation.from_pretrained(
                    pretrained_name,
                    num_labels=num_classes,
                    ignore_mismatched_sizes=True,
                )
                self.used_pretrained = True
            except Exception as exc:  # pragma: no cover - offline fallback
                warnings.warn(
                    f"Could not download HuggingFace weights '{pretrained_name}' ({exc}). "
                    "Falling back to random initialization.",
                    RuntimeWarning,
                    stacklevel=2,
                )

        if model is None:
            cfg = SegformerConfig(num_labels=num_classes)
            model = SegformerForSemanticSegmentation(cfg)

        # Adapt first patch embedding Conv2d from 3 channels to 6 channels (pre + post RGB)
        if hasattr(model.segformer, "stages"):
            patch_embed = model.segformer.stages[0].patch_embeddings
        else:
            patch_embed = model.segformer.encoder.patch_embeddings[0]
        old_conv = patch_embed.proj
        new_conv = nn.Conv2d(
            in_channels=in_channels,
            out_channels=old_conv.out_channels,
            kernel_size=old_conv.kernel_size,
            stride=old_conv.stride,
            padding=old_conv.padding,
            bias=old_conv.bias is not None,
        )
        with torch.no_grad():
            if old_conv.weight.shape[1] == 3 and in_channels == 6:
                new_conv.weight[:, :3] = old_conv.weight * 0.5
                new_conv.weight[:, 3:] = old_conv.weight * 0.5
            if old_conv.bias is not None and new_conv.bias is not None:
                new_conv.bias.copy_(old_conv.bias)
        patch_embed.proj = new_conv
        model.config.num_channels = in_channels

        self.backbone = model
        # Lightweight auxiliary building head derived from the 5-class damage logits
        self.building_head = nn.Conv2d(num_classes, 1, kernel_size=1)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        out = self.backbone(pixel_values=x)
        logits = F.interpolate(
            out.logits,
            size=x.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        building_logits = self.building_head(logits)
        return {
            "damage_logits": logits,
            "building_logits": building_logits,
        }


def build_damage_model(model_type: str, cfg: dict[str, Any], try_pretrained: bool = True) -> nn.Module:
    """Factory returning Model A (``unet``) or Model B (``segformer``)."""
    mtype = model_type.lower()
    if mtype == "unet":
        ucfg = cfg["model"]["unet"]
        return UNetDamageModel(
            encoder_name=ucfg["encoder_name"],
            encoder_weights=ucfg.get("encoder_weights", "imagenet") if try_pretrained else None,
            in_channels=int(ucfg["in_channels"]),
            num_classes=int(ucfg["num_classes"]),
        )
    if mtype == "segformer":
        scfg = cfg["model"]["segformer"]
        return SegFormerDamageModel(
            pretrained_name=scfg["pretrained_name"],
            in_channels=int(scfg["in_channels"]),
            num_classes=int(ucfg["num_classes"]) if False else int(scfg["num_classes"]),
            try_pretrained=try_pretrained,
        )
    raise ValueError(f"Unknown model_type '{model_type}'. Expected 'unet' or 'segformer'.")
