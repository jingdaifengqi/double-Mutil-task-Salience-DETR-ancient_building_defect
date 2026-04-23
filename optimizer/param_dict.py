from typing import List, Tuple, Union

from torch import nn


def match_name_keywords(name: str, name_keywords: Union[Tuple, List, str]):
    if isinstance(name_keywords, str):
        name_keywords = [name_keywords]
    for b in name_keywords:
        if b in name:
            return True
    return False


def finetune_backbone_param(model, lr):
    return [
        {
            "params": [
                p for n, p in model.named_parameters() if "backbone" not in n and p.requires_grad
            ]
        },
        {
            "params": [
                p for n, p in model.named_parameters() if "backbone" in n and p.requires_grad
            ],
            "lr": lr * 0.1,
        },
    ]


def finetune_backbone_with_no_norm_weight_decay(model, lr):
    norm_classes = (
        nn.modules.batchnorm._BatchNorm,
        nn.LayerNorm,
        nn.GroupNorm,
        nn.modules.instancenorm._InstanceNorm,
        nn.LocalResponseNorm,
    )
    backbone_norm = []
    other_norm = []
    backbone = []
    other = []
    for name, module in model.named_modules():
        if next(module.children(), None):
            if "backbone" in name:
                backbone.extend(p for p in module.parameters(recurse=False) if p.requires_grad)
            else:
                other.extend(p for p in module.parameters(recurse=False) if p.requires_grad)
        elif isinstance(module, norm_classes):
            if "backbone" in name:
                backbone_norm.extend(p for p in module.parameters() if p.requires_grad)
            else:
                other_norm.extend(p for p in module.parameters() if p.requires_grad)
        else:
            if "backbone" in name:
                backbone.extend(p for p in module.parameters() if p.requires_grad)
            else:
                other.extend(p for p in module.parameters() if p.requires_grad)
    return [
        {
            "params": other,
        },
        {
            "params": backbone_norm,
            "lr": lr * 0.1,
            "weight_decay": 0,
        },
        {
            "params": other_norm,
            "weight_decay": 0,
        },
        {
            "params": backbone,
            "lr": lr * 0.1,
        },
    ]


def finetune_backbone_and_linear_projection(model, lr):
    linear_keywords = ("reference_points", "sampling_offsets")
    norm_bias_keywords = ("norm", "bias")
    # ⭐ 新增
    material_keywords = ("material_embed",)
    backbone = []
    backbone_norm = []
    linear_projection = []
    linear_projection_norm = []
    material = []   # ⭐ 新增
    material_norm = []  # ⭐ 新增
    other = []
    other_norm = []
    for name, parameters in model.named_parameters():
        if not parameters.requires_grad:
            continue
        # ⭐ 新增：材质头分组（使用更高学习率）
        if match_name_keywords(name, material_keywords):
            if match_name_keywords(name, norm_bias_keywords):
                material_norm.append(parameters)
            else:
                material.append(parameters)
        elif (
            match_name_keywords(name, "backbone")
            and not match_name_keywords(name, linear_keywords)
            and match_name_keywords(name, norm_bias_keywords)
        ):
            backbone_norm.append(parameters)
        elif (
            match_name_keywords(name, "backbone")
            and not match_name_keywords(name, linear_keywords)
            and not match_name_keywords(name, norm_bias_keywords)
        ):
            backbone.append(parameters)
        elif (
            not match_name_keywords(name, "backbone")
            and match_name_keywords(name, linear_keywords)
            and match_name_keywords(name, norm_bias_keywords)
        ):
            linear_projection_norm.append(parameters)
        elif (
            not match_name_keywords(name, "backbone")
            and match_name_keywords(name, linear_keywords)
            and not match_name_keywords(name, norm_bias_keywords)
        ):
            linear_projection.append(parameters)
        elif match_name_keywords(name, norm_bias_keywords):
            other_norm.append(parameters)
        else:
            other.append(parameters)

    return [
        {"params": other,},
        {"params": backbone,"lr": lr * 0.1,},
        {"params": backbone_norm,"lr": lr * 0.1,"weight_decay": 0,},
        {"params": linear_projection,"lr": lr * 0.1,},
        {"params": linear_projection_norm,"lr": lr * 0.1,"weight_decay": 0,},
        # ⭐ 新增：材质头使用更高学习率
        {"params": material, "lr": lr * 1.0},
        {"params": material_norm, "lr": lr * 1.0, "weight_decay": 0}, # ⭐ 材质头的 norm/bias
        {"params": other_norm,"weight_decay": 0,},
    ]
