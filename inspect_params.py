"""基于 jax.eval_shape 零显存统计 π0.5 各子模块的参数量与冻结状态。"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from typing import Iterable

import flax.nnx as nnx
import flax.traverse_util as traverse_util
import jax

from openpi.training import config as _config


MODULE_LABELS: dict[str, str] = {
    "siglip_vision": "SigLIP 视觉编码器 (PaliGemma/img)",
    "vlm_backbone": "VLM 主干 (Gemma-2B)",
    "vlm_lora": "VLM LoRA 适配器",
    "action_expert_backbone": "Action Expert 主干 (Gemma-300M + adaRMS)",
    "action_expert_lora": "Action Expert LoRA 适配器",
    "action_projections": "动作与时间步投影头 (action/time_mlp)",
    "other": "其他参数",
}


@dataclass
class ModuleParamStats:
    """单个子模块的参数统计。"""

    module: str
    total: int = 0
    trainable: int = 0
    frozen: int = 0

    @property
    def trainable_ratio(self) -> float:
        return (self.trainable / self.total * 100.0) if self.total > 0 else 0.0


def classify_param_path(path: str) -> str:
    """将扁平化后的参数路径归类到对应的 π0.5 子模块。"""
    if path.startswith("PaliGemma/img/"):
        return "siglip_vision"
    if path.startswith("PaliGemma/llm/"):
        is_action_expert = "_1/" in path or path.endswith("_1")
        is_lora = "lora" in path
        if is_action_expert:
            return "action_expert_lora" if is_lora else "action_expert_backbone"
        return "vlm_lora" if is_lora else "vlm_backbone"
    if path.startswith(("action_in_proj/", "action_out_proj/", "time_mlp_in/", "time_mlp_out/", "state_proj/", "action_time_mlp_")):
        return "action_projections"
    return "other"


def inspect_train_config_params(train_config: _config.TrainConfig) -> dict[str, ModuleParamStats]:
    """利用 jax.eval_shape 在 CPU 上统计每个模块的总参数、可训练参数与冻结参数。"""

    def _init_state():
        model = train_config.model.create(jax.random.key(0))
        return nnx.state(model)

    full_state = jax.eval_shape(_init_state)
    frozen_state = full_state.filter(train_config.freeze_filter)
    trainable_state = full_state.filter(train_config.trainable_filter)

    flat_full = traverse_util.flatten_dict(full_state.to_pure_dict(), sep="/")
    flat_frozen = traverse_util.flatten_dict(frozen_state.to_pure_dict(), sep="/")
    flat_trainable = traverse_util.flatten_dict(trainable_state.to_pure_dict(), sep="/")

    stats = {name: ModuleParamStats(module=name) for name in MODULE_LABELS}
    for path, leaf in flat_full.items():
        group = classify_param_path(path)
        size = int(leaf.size)
        stats[group].total += size
        if path in flat_trainable:
            stats[group].trainable += size
        if path in flat_frozen:
            stats[group].frozen += size
    return stats


def _format_count(n: int) -> str:
    if n >= 1_000_000_000:
        return f"{n / 1_000_000_000:.2f}B"
    if n >= 1_000_000:
        return f"{n / 1_000_000:.2f}M"
    if n >= 1_000:
        return f"{n / 1_000:.1f}K"
    return str(n)


def format_stats_markdown(stats: dict[str, ModuleParamStats], title: str | None = None) -> str:
    """将模块参数统计格式化为 Markdown 表格，便于日志查看与简历/README 归档。"""
    lines: list[str] = []
    if title:
        lines.append(f"### {title}")
    lines.append("| 模块 | 总参数 | 可训练参数 | 冻结参数 | 可训练占比 |")
    lines.append("| --- | ---: | ---: | ---: | ---: |")

    grand_total = 0
    grand_trainable = 0
    grand_frozen = 0

    for key, label in MODULE_LABELS.items():
        item = stats[key]
        if item.total == 0:
            continue
        grand_total += item.total
        grand_trainable += item.trainable
        grand_frozen += item.frozen
        lines.append(
            f"| {label} | {_format_count(item.total)} | {_format_count(item.trainable)} "
            f"| {_format_count(item.frozen)} | {item.trainable_ratio:.2f}% |"
        )

    total_ratio = (grand_trainable / grand_total * 100.0) if grand_total > 0 else 0.0
    lines.append(
        f"| **合计** | **{_format_count(grand_total)}** | **{_format_count(grand_trainable)}** "
        f"| **{_format_count(grand_frozen)}** | **{total_ratio:.2f}%** |"
    )
    return "\n".join(lines)


def format_ablation_comparison(modes: Iterable[str], *, freeze_vision: bool = False) -> str:
    """横向对比多种 LoRA 消融模式的可训练参数量与占比。"""
    from train_config import build_train_config

    lines = [
        f"| 消融模式 (`freeze_vision={freeze_vision}`) | VLM 变体 | Action Expert 变体 | 总参数 | 可训练参数 | 可训练占比 |",
        "| --- | --- | --- | ---: | ---: | ---: |",
    ]
    for mode in modes:
        cfg = build_train_config(lora_mode=mode, freeze_vision=freeze_vision)
        stats = inspect_train_config_params(cfg)
        total = sum(s.total for s in stats.values())
        trainable = sum(s.trainable for s in stats.values())
        ratio = (trainable / total * 100.0) if total > 0 else 0.0
        lines.append(
            f"| `{mode}` | `{cfg.model.paligemma_variant}` | `{cfg.model.action_expert_variant}` "
            f"| {_format_count(total)} | {_format_count(trainable)} | {ratio:.2f}% |"
        )
    return "\n".join(lines)


def main():
    from train_config import LORA_MODES, build_train_config

    parser = argparse.ArgumentParser(description="零显存检查 π0.5 LoRA 消融配置的参数分布")
    parser.add_argument("--lora-mode", choices=LORA_MODES, default=None, help="指定单一模式；不指定则对比全部模式")
    parser.add_argument("--freeze-vision", action="store_true", help="是否同时冻结 SigLIP 视觉编码器")
    args = parser.parse_args()

    if args.lora_mode is None:
        print(format_ablation_comparison(LORA_MODES, freeze_vision=args.freeze_vision))
        print()
        for mode in LORA_MODES:
            cfg = build_train_config(lora_mode=mode, freeze_vision=args.freeze_vision)
            stats = inspect_train_config_params(cfg)
            print(format_stats_markdown(stats, title=f"模式: {mode} (freeze_vision={args.freeze_vision})"))
            print()
    else:
        cfg = build_train_config(lora_mode=args.lora_mode, freeze_vision=args.freeze_vision)
        stats = inspect_train_config_params(cfg)
        print(format_stats_markdown(stats, title=f"模式: {args.lora_mode} (freeze_vision={args.freeze_vision})"))


if __name__ == "__main__":
    main()
