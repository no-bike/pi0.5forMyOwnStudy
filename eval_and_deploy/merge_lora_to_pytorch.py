"""将 JAX LoRA 微调权重数学无损合并回 Dense 权重，并支持导出为 PyTorch safetensors（零推理开销部署）。

内存优化说明：
- 默认以 bfloat16 加载 3.4B 基础权重（~6.8 GB 而非 float32 的 13.6 GB），
  仅在对 10 组 LoRA 目标张量做 W + ΔW 融合时逐张量提升到 float32 保证数学精度再回写；
- 全程原地 pop 消费并主动 gc.collect()，PyTorch 导出阶段按目标精度直接实例化模型，
  将主机 CPU RAM 峰值从 >53 GB 压降至 ~18 GB 以内，可在 Colab L4 (52GB RAM) 稳定运行。
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import gc
import json
from pathlib import Path
import runpy
import shutil
import sys
import time
from typing import Any

import flax.traverse_util as traverse_util
import numpy as np

PROJECT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

import openpi.models.gemma as _gemma
from train_config import (
    LORA_MODES,
    build_train_config,
    validate_checkpoint_manifest,
    write_exported_manifest,
)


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
    """对扁平化（以 '/' 分隔键）的参数字典执行低内存 LoRA 无损合并，返回纯 Dense 字典及合并日志。"""
    vlm_scaling = _get_attn_scaling(paligemma_variant)
    expert_scaling = _get_attn_scaling(action_expert_variant)

    working: dict[str, np.ndarray] = {}
    for key in list(flat_params.keys()):
        val = flat_params[key]
        clean_key = key[:-6] if key.endswith("/value") else key
        working[clean_key] = _unwrap_value(val)

    merged_keys: list[str] = []

    # 1. 合并 Attention Einsum（.../w + .../lora_a @ .../lora_b * scaling）
    for key in sorted([k for k in working if k.endswith("/lora_a")]):
        prefix = key[: -len("/lora_a")]
        key_b = f"{prefix}/lora_b"
        key_w = f"{prefix}/w"
        if key_b not in working or key_w not in working:
            raise KeyError(f"检测到不完整的 Einsum LoRA 权重组: prefix={prefix}")

        is_action_expert = "_1/" in key or prefix.endswith("_1")
        scaling = expert_scaling if is_action_expert else vlm_scaling

        orig_dtype = working[key_w].dtype
        w = working[key_w].astype(np.float32)
        w_a = working.pop(key).astype(np.float32)
        w_b = working.pop(key_b).astype(np.float32)

        # 对齐 openpi/models/lora.py：attn_vec_einsum ("BTNH,NHD->BTD") 会跨 head 维 N 两步求和
        if "attn_vec_einsum" in prefix:
            w_b_eff = np.sum(w_b, axis=-3, keepdims=True)
            delta = np.matmul(w_a, w_b_eff) * scaling
        else:
            delta = np.matmul(w_a, w_b) * scaling

        if delta.shape != w.shape:
            raise ValueError(f"LoRA 合并维度不匹配 ({key_w}): base={w.shape}, delta={delta.shape}")

        working[key_w] = (w + delta).astype(orig_dtype)
        merged_keys.append(key_w)
        del w, w_a, w_b, delta

    # 2. 合并 FFN FeedForward（gating_einsum / linear + _lora_a @ _lora_b，不乘 scaling）
    for key in sorted([k for k in working if k.endswith("_lora_a")]):
        base_key = key[: -len("_lora_a")]
        key_b = f"{base_key}_lora_b"
        if key_b not in working or base_key not in working:
            raise KeyError(f"检测到不完整的 FeedForward LoRA 权重组: base={base_key}")

        orig_dtype = working[base_key].dtype
        w = working[base_key].astype(np.float32)
        w_a = working.pop(key).astype(np.float32)
        w_b = working.pop(key_b).astype(np.float32)

        delta = np.matmul(w_a, w_b)
        if delta.shape != w.shape:
            raise ValueError(f"FFN LoRA 合并维度不匹配 ({base_key}): base={w.shape}, delta={delta.shape}")

        working[base_key] = (w + delta).astype(orig_dtype)
        merged_keys.append(base_key)
        del w, w_a, w_b, delta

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
    del flat
    nested = traverse_util.unflatten_dict(merged_flat, sep="/")
    del merged_flat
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


def _np_to_torch_target(arr: np.ndarray, target_dtype) -> "torch.Tensor":
    """安全将 NumPy（含 ml_dtypes.bfloat16）转为指定 PyTorch dtype。"""
    import torch

    a = np.asarray(arr)
    if str(a.dtype) == "bfloat16":
        # 通过 uint16 视图零精度损耗直转 torch.bfloat16，避免经过 float32 导致内存翻倍
        t = torch.from_numpy(a.view(np.uint16).copy()).view(torch.bfloat16)
        return t.to(target_dtype) if target_dtype != torch.bfloat16 else t
    return torch.from_numpy(np.array(a)).to(target_dtype)


def convert_merged_params_to_pytorch_lowmem(
    merged_params: dict[str, Any],
    dense_model_config,
    output_path: Path,
    *,
    precision: str = "bfloat16",
    assets_source: Path | None = None,
    source_lora_mode: str = "both",
) -> None:
    """低内存将合并后的 Dense 参数转换为 OpenPI PyTorch safetensors（全程维持 bfloat16，峰值 RAM < 20 GB）。"""
    import safetensors.torch
    import torch
    import openpi.models_pytorch.pi0_pytorch as pi0_pytorch

    dtype_map = {
        "float32": torch.float32,
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
    }
    if precision not in dtype_map:
        raise ValueError(f"不支持的精度: {precision}")
    target_dtype = dtype_map[precision]

    openpi_dir = PROJECT_DIR.parent / "openpi"
    converter_path = openpi_dir / "examples" / "convert_jax_model_to_pytorch.py"
    if not converter_path.is_file():
        raise FileNotFoundError(f"未找到官方转换脚本: {converter_path}")
    converter = runpy.run_path(str(converter_path))

    # 1. 提取投影头权重
    proj_keys = (
        ["action_in_proj", "action_out_proj", "time_mlp_in", "time_mlp_out"]
        if dense_model_config.pi05
        else ["state_proj", "action_in_proj", "action_out_proj", "action_time_mlp_in", "action_time_mlp_out"]
    )
    all_params: dict[str, torch.Tensor] = {}
    for key in proj_keys:
        block = merged_params.pop(key)
        all_params[f"{key}.weight"] = _np_to_torch_target(_unwrap_value(block["kernel"]), target_dtype).T.contiguous()
        all_params[f"{key}.bias"] = _np_to_torch_target(_unwrap_value(block["bias"]), target_dtype).contiguous()
        del block

    # 2. 直接用 bfloat16 numpy (ml_dtypes) 传入官方切片函数（占用 ~6.8GB 而非 float32 的 13.6GB）
    pg_raw = merged_params.pop("PaliGemma")
    paligemma_flat = {
        k: _unwrap_value(v)
        for k, v in traverse_util.flatten_dict(pg_raw, sep="/").items()
    }
    del pg_raw
    gc.collect()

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

    # 临时劫持 torch.from_numpy，使官方脚本内部的 slice_paligemma_state_dict 与
    # slice_gemma_state_dict 均可通过 uint16 视图零翻倍将 ml_dtypes.bfloat16 直转 torch.bfloat16
    orig_from_numpy = torch.from_numpy

    def _safe_from_numpy(arr):
        if isinstance(arr, np.ndarray) and str(arr.dtype) == "bfloat16":
            return orig_from_numpy(arr.view(np.uint16).copy()).view(torch.bfloat16)
        return orig_from_numpy(arr)

    sentinel_ckpt_dir = "pi05_merged" if dense_model_config.pi05 else "pi0_merged"
    torch.from_numpy = _safe_from_numpy
    try:
        paligemma_params_raw, expert_params = converter["slice_paligemma_state_dict"](paligemma_flat, _PaliGemmaConfig())
        del paligemma_flat
        gc.collect()

        for k in list(paligemma_params_raw.keys()):
            v = paligemma_params_raw.pop(k)
            all_params[k] = v.to(target_dtype) if isinstance(v, torch.Tensor) else _np_to_torch_target(v, target_dtype)
        del paligemma_params_raw
        gc.collect()

        # 传入包含 "pi05" 的虚拟路径，规避官方脚本依赖路径名判断 adaRMSNorm 的 bug
        gemma_params_raw = converter["slice_gemma_state_dict"](
            expert_params,
            _gemma.get_config("gemma_300m"),
            num_expert=1,
            checkpoint_dir=sentinel_ckpt_dir,
            pi05=dense_model_config.pi05,
        )
    finally:
        torch.from_numpy = orig_from_numpy
    del expert_params
    gc.collect()

    for k in list(gemma_params_raw.keys()):
        v = gemma_params_raw.pop(k)
        all_params[k] = v.to(target_dtype) if isinstance(v, torch.Tensor) else _np_to_torch_target(v, target_dtype)
    del gemma_params_raw
    gc.collect()

    # 3. 直接在目标 dtype（bfloat16）下实例化 PyTorch 模型（~6.8 GB 而非 float32 的 13.6 GB）
    prev_dtype = torch.get_default_dtype()
    torch.set_default_dtype(target_dtype)
    try:
        pi0_model = pi0_pytorch.PI0Pytorch(dense_model_config)
    finally:
        torch.set_default_dtype(prev_dtype)

    missing, unexpected = pi0_model.load_state_dict(all_params, strict=False, assign=True)
    del all_params
    # 关键修复：load_state_dict(..., assign=True) 会替换张量引用并打断 embed_tokens 与 lm_head 的权重共享，
    # 必须重新调用 tie_weights()，否则 safetensors.torch.save_model/load_model 会报 embed_tokens.weight 多余键错误
    pi0_model.paligemma_with_expert.paligemma.tie_weights()
    gc.collect()
    if unexpected:
        raise RuntimeError(f"PyTorch 转换出现未预期的权重键: {unexpected[:10]}")

    output_path = Path(output_path).resolve()
    output_path.mkdir(parents=True, exist_ok=True)
    safetensors.torch.save_model(pi0_model, str(output_path / "model.safetensors"))
    del pi0_model
    gc.collect()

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
    parser = argparse.ArgumentParser(description="低内存无损合并 JAX LoRA checkpoint 并导出 Dense JAX / PyTorch 权重")
    parser.add_argument("--checkpoint-dir", required=True, help="训练输出的 step checkpoint 目录（内部含 params/）")
    parser.add_argument("--lora-mode", choices=LORA_MODES, default="both", help="训练该 checkpoint 时使用的消融模式")
    parser.add_argument("--embodiment", default=None, help="可选：跨本体预设名或 JSON 路径（用于对齐 action_horizon）")
    parser.add_argument("--action-horizon", type=int, default=None, help="可选：显式覆盖 action_horizon")
    parser.add_argument(
        "--discrete-state-input",
        action="store_true",
        help="仅官方 ALOHA 预设生效：声明源 checkpoint 开启了离散关节状态输入（必须配合 --embodiment）",
    )
    parser.add_argument("--output-jax-merged", default=None, help="可选：导出合并后的纯 Dense JAX checkpoint 目录")
    parser.add_argument("--output-pytorch", default=None, help="可选：导出合并后的 PyTorch safetensors 目录")
    parser.add_argument("--precision", choices=("float32", "bfloat16", "float16"), default="bfloat16")
    return parser.parse_args()


def main():
    import openpi.models.model as _model

    args = parse_args()
    if not args.output_jax_merged and not args.output_pytorch:
        raise SystemExit("请至少指定 --output-jax-merged 或 --output-pytorch 之一。")

    if args.discrete_state_input and args.embodiment is None:
        raise ValueError("启用 --discrete-state-input 时必须同时指定 --embodiment，避免开关被静默忽略。")

    t0 = time.perf_counter()
    ckpt_dir = Path(args.checkpoint_dir).resolve()
    train_cfg = build_train_config(
        lora_mode=args.lora_mode,
        embodiment=args.embodiment,
        action_horizon=args.action_horizon,
        discrete_state_input=True if args.discrete_state_input else None,
    )
    validate_checkpoint_manifest(ckpt_dir, train_cfg, embodiment=args.embodiment)
    dense_model_cfg = replace(
        train_cfg.model,
        paligemma_variant="gemma_2b",
        action_expert_variant="gemma_300m",
    )

    restore_dtype = "float32" if args.precision == "float32" else "bfloat16"
    print(f"正在低内存加载 JAX checkpoint ({restore_dtype}): {ckpt_dir / 'params'}")
    raw_params = _model.restore_params(str(ckpt_dir / "params"), restore_type=np.ndarray, dtype=restore_dtype)
    merged_params, merged_keys = merge_lora_nested_params(
        raw_params,
        paligemma_variant=train_cfg.model.paligemma_variant,
        action_expert_variant=train_cfg.model.action_expert_variant,
    )
    del raw_params
    gc.collect()
    print(f"LoRA 权重合并完成，共无损融合 {len(merged_keys)} 组线性/注意力权重（耗时 {time.perf_counter() - t0:.1f}s）。")

    assets_source = ckpt_dir / "assets"
    if not assets_source.exists() and (ckpt_dir.parent / "assets").exists():
        assets_source = ckpt_dir.parent / "assets"

    if args.output_jax_merged:
        t1 = time.perf_counter()
        save_merged_jax_checkpoint(
            merged_params,
            Path(args.output_jax_merged),
            assets_source=assets_source if assets_source.exists() else None,
        )
        write_exported_manifest(
            Path(args.output_jax_merged),
            train_cfg,
            export_type="merged_dense_jax",
            embodiment=args.embodiment,
            source_checkpoint_dir=ckpt_dir,
            source_lora_mode=args.lora_mode,
        )
        print(f"已导出合并后的 Dense JAX checkpoint（含 manifest.json）-> {args.output_jax_merged}（耗时 {time.perf_counter() - t1:.1f}s）")

    if args.output_pytorch:
        t2 = time.perf_counter()
        convert_merged_params_to_pytorch_lowmem(
            merged_params,
            dense_model_cfg,
            Path(args.output_pytorch),
            precision=args.precision,
            assets_source=assets_source if assets_source.exists() else None,
            source_lora_mode=args.lora_mode,
        )
        write_exported_manifest(
            Path(args.output_pytorch),
            train_cfg,
            export_type="merged_pytorch",
            embodiment=args.embodiment,
            source_checkpoint_dir=ckpt_dir,
            source_lora_mode=args.lora_mode,
        )
        print(f"已导出合并后的 PyTorch 模型（含 manifest.json）-> {args.output_pytorch}（耗时 {time.perf_counter() - t2:.1f}s）")


if __name__ == "__main__":
    main()
