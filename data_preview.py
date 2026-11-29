"""数据加载与维度/有限值校验预览脚本（支持 LIBERO 及任意跨本体预设）。"""

from __future__ import annotations

import argparse

import numpy as np
from openpi.training.data_loader import create_data_loader

from train_config import build_train_config


def read_one_batch(train_config):
    loader = create_data_loader(train_config, num_batches=1, skip_norm_stats=True)
    batch = next(iter(loader))
    return batch


def validate_batch(batch, train_config):
    observation, actions = batch
    expected_shape = (
        train_config.batch_size,
        train_config.model.action_horizon,
        train_config.model.action_dim,
    )
    if actions.shape != expected_shape:
        raise ValueError(f"动作形状应为 {expected_shape}，实际为 {actions.shape}")

    expected_state_shape = (
        train_config.batch_size,
        train_config.model.action_dim,
    )
    if observation.state.shape != expected_state_shape:
        raise ValueError(f"状态形状应为 {expected_state_shape}，实际为 {observation.state.shape}")

    for name, values in {
        "state": observation.state,
        "actions": actions,
    }.items():
        if not np.isfinite(np.asarray(values)).all():
            raise ValueError(f"{name} 包含NaN或无穷大值，请检查数据集和归一化统计量。")


def parse_args():
    parser = argparse.ArgumentParser(description="预览单个训练 batch 并校验形状与数值有效性")
    parser.add_argument("--embodiment", default=None, help="机器人本体预设名或 JSON 路径（默认 LIBERO）")
    parser.add_argument("--repo-id", default=None, help="覆盖数据集 repo_id")
    parser.add_argument("--batch-size", type=int, default=1)
    return parser.parse_args()


def main():
    args = parse_args()
    config = build_train_config(
        batch_size=args.batch_size,
        embodiment=args.embodiment,
        repo_id=args.repo_id,
    )
    batch = read_one_batch(config)
    validate_batch(batch, config)
    observation, actions = batch
    print(
        f"数据预览成功（config={config.name}, repo={config.data.repo_id}）："
        f"state={observation.state.shape}, actions={actions.shape}, "
        f"cameras={list(observation.images.keys())}。"
    )


if __name__ == "__main__":
    main()
