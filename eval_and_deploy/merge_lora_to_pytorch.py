"""将 JAX LoRA 微调权重数学无损合并回 Dense 权重，并支持导出为 PyTorch safetensors（零推理开销部署）。

说明：
1. OpenPI 官方 convert_jax_model_to_pytorch.py 仅支持非 LoRA Dense 权重，且通过判断路径字符串是否包含
   "pi05" 来区分 adaRMSNorm（容易在自定义实验目录名下报错）。
2. 本模块严格对齐 openpi/src/openpi/models/lora.py 的前向公式：
   - lora.Einsum: W_merged = W + (alpha / rank 或 alpha / sqrt(rank)) * (W_a @ W_b)
   - lora.FeedForward: W_merged = W + (W_a @ W_b)  （源码 _dot 中未乘 scaling）
"""

from __future__ import annotations

import argparse
import copy
from dataclasses import replace
import json
import os
from pathlib import Path
import runpy
import shutil
import sys
from typing import Any

import flax.traverse_util as traverse_util
import numpy as np

PROJECT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

import openpi.models.gemma as _gemma
from train_config import LORA_MODES, LoraMode, build_train_config


def _unwrap_value(arr: Any) -> np.ndarray:
    """兼容 Orbax/NNX 可能存在的 {'value': array} 包装格式。"""
    if isinstance(arr, dict) and "value" in arr:
        return np.asarray(arr["value"])
    return np.asarray(arr)


def _get_attn_scaling(variant: str) -> float:
    """根据 Gemma 变体动态读取 attention LoRA 的 scaling_value，避免硬编码。"""
    cfg = _gemma.get_config(variant)
    attn_cfg = cfg.lora_configs.get("attn")
    return float(attn_cfg.scaling_value) if attn_cfg is not None else 1.0


def merge_lora_flat_params(
    flat_params: dict[str, Any],
    *,
    paligemma_variant: str = "gemma_2b_lora",
    action_expert_variant: str = "gemma_300m_lora",
) -> tuple[dict[str, np.ndarray], list[str]]:
    """对扁平化（以 '/' 分隔键）的参数字典执行 LoRA 无损合并，返回合并后的纯 Dense 字典及合并日志。

    支持：
    - Attention Einsum 权重：`.../w` + `.../lora_a` @ `.../lora_b` * scaling
    - FFN FeedForward 权重：`.../gating_einsum` / `.../linear` + `..._lora_a` @ `..._lora_b`
    """
    vlm_scaling = _get_attn_scaling(paligemma_variant)
    expert_scaling = _get_attn_scaling(action_expert_variant)

    # 先统一解包为 float32 计算合并，防止 bfloat16 下低秩增量精度损失
    working: dict[str, np.ndarray] = {}
    orig_dtypes: dict[str, np.dtype] = {}
    for key, val in flat_params.items():
        # 去掉末尾可能残留的 /value（Orbax/NNX 保存风格）
        clean_key = key[:-6] if key.endswith("/value") else key
        arr = _unwrap_value(val)
        working[clean_key] = arr
        orig_dtypes[clean_key] = arr.dtype

    merged_keys: list[str] = []
    consumed_lora_keys: set[str] = set()

    # 1. 合并 Attention Einsum（路径形式：.../q_einsum/w, .../q_einsum/lora_a, .../q_einsum/lora_b）
    for key in sorted(list(working.keys())):
        if not key.endswith("/lora_a"):
            continue
        prefix = key[: -len("/lora_a")]
        key_b = f"{prefix}/lora_b"
        key_w = f"{prefix}/w"
        if key_b not in working or key_w not in working:
            raise KeyError(f"检测到不完整的 Einsum LoRA 权重组: prefix={prefix}")

        is_action_expert = "_1/" in key or prefix.endswith("_1")
        scaling = expert_scaling if is_action_expert else vlm_scaling

        w = working[key_w].astype(np.float32)
        w_a = working[key].astype(np.float32)
        w_b = working[key_b].astype(np.float32)

        # 关键细节：openpi/models/lora.py 中 attn_vec_einsum 的方程为 "BTNH,NHD->BTD"，
        # 其生成的 eqn_a="BTNH,NHL->BTL" 与 eqn_b="BTL,NLD->BTD" 会在两步分别对 N 维求和，
        # 因此等效合并权重为 sum_l W_a[..., n, h, l] * (sum_{n'} W_b[..., n', l, d])。
        if "attn_vec_einsum" in prefix:
            w_b_eff = np.sum(w_b, axis=-3, keepdims=True)
            delta = np.matmul(w_a, w_b_eff) * scaling
        else:
            delta = np.matmul(w_a, w_b) * scaling

        if delta.shape != w.shape:
            raise ValueError(f"LoRA 合并维度不匹配 ({key_w}): base={w.shape}, delta={delta.shape}")

        working[key_w] = (w + delta).astype(orig_dtypes[key_w])
        consumed_lora_keys.add(key)
        consumed_lora_keys.add(key_b)
        merged_keys.append(key_w)

    # 2. 合并 FFN FeedForward（路径形式：.../gating_einsum + .../gating_einsum_lora_a/b，以及 linear）
    for key in sorted(list(working.keys())):
        if not key.endswith("_lora_a"):
            continue
        base_key = key[: -len("_lora_a")]
        key_b = f"{base_key}_lora_b"
        if key_b not in working or base_key not in working:
            raise KeyError(f"检测到不完整的 FeedForward LoRA 权重组: base={base_key}")

        w = working[base_key].astype(np.float32)
        w_a = working[key].astype(np.float32)
        w_b = working[key_b].astype(np.float32)

        # 严格对齐 openpi/src/openpi/models/lora.py FeedForward._dot（不乘 scaling）
        delta = np.matmul(w_a, w_b)
        if delta.shape != w.shape:
            raise ValueError(f"FFN LoRA 合并维度不匹配 ({base_key}): base={w.shape}, delta={delta.shape}")

        working[base_key] = (w + delta).astype(orig_dtypes[base_key])
        consumed_lora_keys.add(key)
        consumed_lora_keys.add(key_b)
        merged_keys.append(base_key)

    # 删除已合并的 LoRA 参数键
    for k in consumed_lora_keys:
        working.pop(k, None)

    leftover_lora = [k for k in working if "lora" in k]
    if leftover_lora:
        raise RuntimeError(f"合并后仍存在未处理的 LoRA 键: {leftover_lora}")

    return working, merged_keys


def merge_lora_nested_params(
    params: dict[str, Any],
    *,
    paligemma_variant: str = "gemma_2b_lora",
    action_expert_variant: str = "gemma_300m_lora",
) -> tuple[dict[str, Any], list[str]]:
    """对嵌套参数树执行 LoRA 无损合并并返回重建后的嵌套字典。"""
    flat = traverse_util.flatten_dict(params, sep="/")
    merged_flat, merged_keys = merge_lora_flat_params(
        flat,
        paligemma_variant=paligemma_variant,
        action_expert_variant=action_expert_variant,
    )
    nested = traverse_util.unflatten_dict(merged_flat, sep="/")
    return nested, merged_keys


def save_merged_jax_checkpoint(
    merged_params: dict[str, Any],
    output_dir: Path,
    *,
    assets_source: Path | None = None,
) -> None:
    """将合并后的 Dense 参数保存为标准 Orbax checkpoint 目录，可直接用于无 LoRA 推理。"""
    import orbax.checkpoint as ocp

    output_dir = Path(output_dir).resolve()
    params_dir = output_dir / "params"
    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    checkpointer = ocp.PyTreeCheckpointer()
    checkpointer.save(str(params_dir), {"params": merged_params})

    if assets_source is not None and assets_source.exists():
        shutil.copytree(assets_source, output_dir / "assets")


def convert_merged_params_to_pytorch(
    merged_params: dict[str, Any],
    dense_model_config,
    output_path: Path,
    *,
    precision: str = "bfloat16",
    assets_source: Path | None = None,
    source_lora_mode: str = "both",
) -> None:
    """将合并后的 Dense 参数转换为 OpenPI PyTorch safetensors 模型目录。"""
    import safetensors.torch
    import torch
    import openpi.models_pytorch.pi0_pytorch as pi0_pytorch

    openpi_dir = PROJECT_DIR.parent / "openpi"
    converter_path = openpi_dir / "examples" / "convert_jax_model_to_pytorch.py"
    if not converter_path.is_file():
        raise FileNotFoundError(f"未找到官方转换脚本: {converter_path}")
    converter = runpy.run_path(str(converter_path))

    # 1. 提取动作与时间步投影头权重
    proj_keys = (
        ["action_in_proj", "action_out_proj", "time_mlp_in", "time_mlp_out"]
        if dense_model_config.pi05
        else ["state_proj", "action_in_proj", "action_out_proj", "action_time_mlp_in", "action_time_mlp_out"]
    )
    projection_params: dict[str, torch.Tensor] = {}
    for key in proj_keys:
        weight = _unwrap_value(merged_params[key]["kernel"]).astype(np.float32)
        bias = _unwrap_value(merged_params[key]["bias"]).astype(np.float32)
        projection_params[f"{key}.weight"] = torch.from_numpy(np.array(weight)).T.contiguous()
        projection_params[f"{key}.bias"] = torch.from_numpy(np.array(bias)).contiguous()

    # 2. 转换 PaliGemma (ViT + Gemma-2B) 与 Action Expert (Gemma-300M)
    paligemma_flat = {
        k: _unwrap_value(v).astype(np.float32)
        for k, v in traverse_util.flatten_dict(merged_params["PaliGemma"], sep="/").items()
    }

    class _PaliGemmaConfig:
        def __init__(self):
            self.vision_config = type(
                "VisionCfg",
                (object,),
                {
                    "hidden_size": 1152,
                    "num_hidden_layers": 27,
                    "num_attention_heads": 16,
                    "intermediate_size": 4304,
                    "patch_size": 14,
                    "projection_dim": 2048,
                },
            )()
            self.text_config = type(
                "TextCfg",
                (object,),
                {
                    "hidden_size": 2048,
                    "num_hidden_layers": 18,
                    "num_attention_heads": 8,
                    "head_dim": 256,
                    "intermediate_size": 16384,
                },
            )()

    paligemma_params, expert_params = converter["slice_paligemma_state_dict"](paligemma_flat, _PaliGemmaConfig())
    # 传入显式包含 "pi05" 的虚拟路径，规避官方脚本依赖路径名判断 adaRMSNorm 的缺陷
    sentinel_ckpt_dir = "pi05_merged" if dense_model_config.pi05 else "pi0_merged"
    gemma_params = converter["slice_gemma_state_dict"](
        expert_params,
        _gemma.get_config("gemma_300m"),
        num_expert=1,
        checkpoint_dir=sentinel_ckpt_dir,
        pi05=dense_model_config.pi05,
    )

    pi0_model = pi0_pytorch.PI0Pytorch(dense_model_config)
    all_params = {**paligemma_params, **gemma_params, **projection_params}
    missing, unexpected = pi0_model.load_state_dict(all_params, strict=False)
    if unexpected:
        raise RuntimeError(f"PyTorch 转换出现未预期的权重键: {unexpected[:10]}")

    dtype_map = {
        "float32": torch.float32,
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
    }
    if precision not in dtype_map:
        raise ValueError(f"不支持的精度: {precision}")
    pi0_model = pi0_model.to(dtype_map[precision])

    output_path = Path(output_path).resolve()
    output_path.mkdir(parents=True, exist_ok=True)
    safetensors.torch.save_model(pi0_model, str(output_path / "model.safetensors"))

    if assets_source is not None and assets_source.exists():
        assets_dest = output_path / "assets"
        if assets_dest.exists():
            shutil.rmtree(assets_dest)
        shutil.copytree(assets_source, assets_dest)

    config_dict = {
        "action_dim": dense_model_config.action_dim,
        "action_horizon": dense_model_config.action_horizon,
        "paligemma_variant": dense_model_config.paligemma_variant,
        "action_expert_variant": dense_model_config.action_expert_variant,
        "pi05": dense_model_config.pi05,
        "precision": precision,
        "merged_from_lora_mode": source_lora_mode,
        "missing_keys_on_load": list(missing),
    }
    with open(output_path / "config.json", "w", encoding="utf-8") as f:
        json.dump(config_dict, f, indent=2, ensure_ascii=False)


def parse_args():
    parser = argparse.ArgumentParser(description="无损合并 JAX LoRA checkpoint 并导出 Dense JAX / PyTorch 权重")
    parser.add_argument("--checkpoint-dir", required=True, help="训练输出的 step checkpoint 目录（内部含 params/）")
    parser.add_argument("--lora-mode", choices=LORA_MODES, default="both", help="训练该 checkpoint 时使用的消融模式")
    parser.add_argument("--embodiment", default=None, help="可选：跨本体预设名或 JSON 路径（用于对齐 action_horizon）")
    parser.add_argument("--action-horizon", type=int, default=None, help="可选：显式覆盖 action_horizon")
    parser.add_argument("--output-jax-merged", default=None, help="可选：导出合并后的纯 Dense JAX checkpoint 目录")
    parser.add_argument("--output-pytorch", default=None, help="可选：导出合并后的 PyTorch safetensors 目录")
    parser.add_argument("--precision", choices=("float32", "bfloat16", "float16"), default="bfloat16")
    return parser.parse_args()


def main():
    import openpi.models.model as _model

    args = parse_args()
    if not args.output_jax_merged and not args.output_pytorch:
        raise SystemExit("请至少指定 --output-jax-merged 或 --output-pytorch 之一。")

    ckpt_dir = Path(args.checkpoint_dir).resolve()
    train_cfg = build_train_config(
        lora_mode=args.lora_mode,
        embodiment=args.embodiment,
        action_horizon=args.action_horizon,
    )
    dense_model_cfg = replace(
        train_cfg.model,
        paligemma_variant="gemma_2b",
        action_expert_variant="gemma_300m",
    )

    print(f"正在加载 JAX checkpoint: {ckpt_dir / 'params'}")
    raw_params = _model.restore_params(str(ckpt_dir / "params"), restore_type=np.ndarray, dtype="float32")
    merged_params, merged_keys = merge_lora_nested_params(
        raw_params,
        paligemma_variant=train_cfg.model.paligemma_variant,
        action_expert_variant=train_cfg.model.action_expert_variant,
    )
    print(f"LoRA 权重合并完成，共无损融合 {len(merged_keys)} 组线性/注意力权重。")

    # 自动定位 assets 目录（checkpoint 同级或上级）
    assets_source = ckpt_dir / "assets"
    if not assets_source.exists() and (ckpt_dir.parent / "assets").exists():
        assets_source = ckpt_dir.parent / "assets"

    if args.output_jax_merged:
        save_merged_jax_checkpoint(
            copy.deepcopy(merged_params),
            Path(args.output_jax_merged),
            assets_source=assets_source if assets_source.exists() else None,
        )
        print(f"已导出无损合并的 Dense JAX checkpoint -> {args.output_jax_merged}")

    if args.output_pytorch:
        convert_merged_params_to_pytorch(
            merged_params,
            dense_model_cfg,
            Path(args.output_pytorch),
            precision=args.precision,
            assets_source=assets_source if assets_source.exists() else None,
            source_lora_mode=args.lora_mode,
        )
        print(f"已导出无损合并的 PyTorch 模型 -> {args.output_pytorch}")


if __name__ == "__main__":
    main()
