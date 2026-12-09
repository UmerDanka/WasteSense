"""Canonical model registry for WasteSense Phase 2 controlled benchmarking.

All six pretrained backbones are verified in ``timm==1.0.31`` and span
compact CNNs, modern ConvNeXt, conventional ViT, self-supervised ViT,
vision-language ViT, and MIM-pretrained EVA-02.

Pre-fixed architecture-family learning rate rule (locked strictly before
evaluating any of the 5 folds, per Supervisor Checklist #21):
- Vision Transformers (ViT-B/16, DINOv3-Base, SigLIP 2-Base, EVA-02 Base):
    backbone_lr = 3e-5, head_lr = 3e-4 (10x differential head LR)
- Convolutional Backbones (MobileNetV4-Conv-M, ConvNeXt V2-Base):
    backbone_lr = 1e-4, head_lr = 1e-3 (10x differential head LR)
All models use AdamW (weight_decay=0.01 on >=2D non-bias weights only,
grad_clip=1.0), effective batch size 32, 20 total epochs, 2-epoch (10%)
step-level linear LR warmup + 18-epoch cosine decay to 1% of peak LR,
and unsmoothed CrossEntropyLoss across train, validation, and test.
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
    default_batch_size: int
    default_ft_lr: float
    default_head_lr: float
    citation_key: str


MODEL_REGISTRY: dict[str, ModelSpec] = {
    "mobilenetv4": ModelSpec(
        key="mobilenetv4",
        display_name="MobileNetV4-Conv-M",
        timm_id="mobilenetv4_conv_medium.e500_r256_in1k",
        native_img_size=256,
        family="CNN",
        default_batch_size=32,
        default_ft_lr=1e-4,
        default_head_lr=1e-3,
        citation_key="qin2024mobilenetv4",
    ),
    "convnextv2_base": ModelSpec(
        key="convnextv2_base",
        display_name="ConvNeXt V2-Base",
        timm_id="convnextv2_base.fcmae_ft_in22k_in1k",
        native_img_size=224,
        family="CNN",
        default_batch_size=32,
        default_ft_lr=1e-4,
        default_head_lr=1e-3,
        citation_key="woo2023convnextv2",
    ),
    "vit_b16": ModelSpec(
        key="vit_b16",
        display_name="ViT-B/16",
        timm_id="vit_base_patch16_224.augreg2_in21k_ft_in1k",
        native_img_size=224,
        family="ViT",
        default_batch_size=32,
        default_ft_lr=3e-5,
        default_head_lr=3e-4,
        citation_key="steiner2022augreg",
    ),
    "dinov3_base": ModelSpec(
        key="dinov3_base",
        display_name="DINOv3-Base",
        timm_id="vit_base_patch16_dinov3.lvd1689m",
        native_img_size=256,
        family="ViT",
        default_batch_size=32,
        default_ft_lr=3e-5,
        default_head_lr=3e-4,
        citation_key="simeoni2025dinov3",
    ),
    "siglip2_base": ModelSpec(
        key="siglip2_base",
        display_name="SigLIP 2-Base",
        timm_id="vit_base_patch16_siglip_256.v2_webli",
        native_img_size=256,
        family="ViT",
        default_batch_size=32,
        default_ft_lr=3e-5,
        default_head_lr=3e-4,
        citation_key="tschannen2025siglip2",
    ),
    "eva02_base": ModelSpec(
        key="eva02_base",
        display_name="EVA-02 Base",
        timm_id="eva02_base_patch14_448.mim_in22k_ft_in22k_in1k",
        native_img_size=224,
        family="ViT",
        default_batch_size=32,
        default_ft_lr=3e-5,
        default_head_lr=3e-4,
        citation_key="fang2023eva02",
    ),
    # Official native high-resolution variants (Resolution Sensitivity Ablation #21)
    "eva02_base_448": ModelSpec(
        key="eva02_base_448",
        display_name="EVA-02 Base (448px)",
        timm_id="eva02_base_patch14_448.mim_in22k_ft_in22k_in1k",
        native_img_size=448,
        family="ViT",
        default_batch_size=32,
        default_ft_lr=3e-5,
        default_head_lr=3e-4,
        citation_key="fang2023eva02",
    ),
    "siglip2_base_384": ModelSpec(
        key="siglip2_base_384",
        display_name="SigLIP 2-Base (384px)",
        timm_id="vit_base_patch16_siglip_384.v2_webli",
        native_img_size=384,
        family="ViT",
        default_batch_size=32,
        default_ft_lr=3e-5,
        default_head_lr=3e-4,
        citation_key="tschannen2025siglip2",
    ),
    "siglip2_base_512": ModelSpec(
        key="siglip2_base_512",
        display_name="SigLIP 2-Base (512px)",
        timm_id="vit_base_patch16_siglip_512.v2_webli",
        native_img_size=512,
        family="ViT",
        default_batch_size=32,
        default_ft_lr=3e-5,
        default_head_lr=3e-4,
        citation_key="tschannen2025siglip2",
    ),
    "convnextv2_base_384": ModelSpec(
        key="convnextv2_base_384",
        display_name="ConvNeXt V2-Base (384px)",
        timm_id="convnextv2_base.fcmae_ft_in22k_in1k_384",
        native_img_size=384,
        family="CNN",
        default_batch_size=32,
        default_ft_lr=1e-4,
        default_head_lr=1e-3,
        citation_key="woo2023convnextv2",
    ),
}

PRIMARY_SPLIT_REGIME: dict[str, str] = {
    "trashnet": "group_sscd060_dino084_5fold",
    "realwaste": "group_sscd060_dino084_5fold",
    "mmorwad": "group_item_5fold",
}
