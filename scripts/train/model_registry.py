"""Canonical model registry for WasteSense Phase 2 controlled benchmarking.

All six pretrained backbones are verified in ``timm==1.0.31`` and span
compact CNNs, modern ConvNeXt, conventional ViT, self-supervised ViT,
vision-language ViT, and MIM-pretrained EVA-02.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelSpec:
    key: str
    display_name: str
    timm_id: str
    native_img_size: int
    family: str
    default_batch_size: int = 32
    default_ft_lr: float = 2e-5
    default_head_lr: float = 1e-3


MODEL_REGISTRY: dict[str, ModelSpec] = {
    "mobilenetv4": ModelSpec(
        key="mobilenetv4",
        display_name="MobileNetV4-Conv-M",
        timm_id="mobilenetv4_conv_medium.e500_r256_in1k",
        native_img_size=256,
        family="Compact CNN",
        default_batch_size=32,
        default_ft_lr=1e-4,
        default_head_lr=1e-3,
    ),
    "convnextv2_base": ModelSpec(
        key="convnextv2_base",
        display_name="ConvNeXt V2-Base",
        timm_id="convnextv2_base.fcmae_ft_in22k_in1k_384",
        native_img_size=384,
        family="Modern CNN",
        default_batch_size=32,
        default_ft_lr=5e-5,
        default_head_lr=1e-3,
    ),
    "vit_b16": ModelSpec(
        key="vit_b16",
        display_name="ViT-B/16",
        timm_id="vit_base_patch16_224.augreg2_in21k_ft_in1k",
        native_img_size=224,
        family="Conventional ViT",
        default_batch_size=32,
        default_ft_lr=3e-5,
        default_head_lr=1e-3,
    ),
    "dinov3_base": ModelSpec(
        key="dinov3_base",
        display_name="DINOv3-Base",
        timm_id="vit_base_patch16_dinov3.lvd1689m",
        native_img_size=224,
        family="Self-Supervised ViT",
        default_batch_size=32,
        default_ft_lr=2e-5,
        default_head_lr=1e-3,
    ),
    "siglip2_base": ModelSpec(
        key="siglip2_base",
        display_name="SigLIP2-Base",
        timm_id="vit_base_patch16_siglip_384.v2_webli",
        native_img_size=384,
        family="Vision-Language ViT",
        default_batch_size=32,
        default_ft_lr=2e-5,
        default_head_lr=1e-3,
    ),
    "eva02_base": ModelSpec(
        key="eva02_base",
        display_name="EVA-02 Base (WasteSense)",
        timm_id="eva02_base_patch14_448.mim_in22k_ft_in22k_in1k",
        native_img_size=448,
        family="MIM ViT",
        default_batch_size=16,
        default_ft_lr=2e-5,
        default_head_lr=1e-3,
    ),
}

PRIMARY_SPLIT_REGIME: dict[str, str] = {
    "trashnet": "group_sscd060_dino084_5fold",
    "realwaste": "group_sscd060_dino084_5fold",
    "mmorwad": "group_item_5fold",
}
