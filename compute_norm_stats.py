"""计算归一化统计量（norm_stats.json），支持 LIBERO、任意跨本体 LeRobot 数据集及多进程加速。"""

from __future__ import annotations

import argparse

import numpy as np
from openpi.shared import normalize
from openpi.training import data_loader as _data_loader
from openpi import transforms as _transforms
from tqdm import tqdm

from train_config import build_train_config


class KeepNumericStatsKeys(_transforms.DataTransformFn):
    """仅保留统计所需的 state/actions 数值键。

    1. 定义在模块顶层（替代 runpy.run_path 动态加载），确保 PyTorch DataLoader
       在 --num-workers > 0 时可正常 pickle 序列化；
    2. 在 worker 进程侧丢弃图像张量与字符串，大幅减少跨进程 IPC 传输开销。
    """

    def __call__(self, x: dict) -> dict:
        return {k: v for k, v in x.items() if k in ("state", "actions")}


def create_torch_dataloader(
    data_config,
    action_horizon: int,
    batch_size: int,
    model_config,
    num_workers: int,
    max_frames: int | None = None,
):
    """构建支持多进程 worker 的归一化统计 DataLoader。"""
    if data_config.repo_id is None:
        raise ValueError("Data config must have a repo_id")
    dataset = _data_loader.create_torch_dataset(data_config, action_horizon, model_config)
    dataset = _data_loader.TransformedDataset(
        dataset,
        [
            *data_config.repack_transforms.inputs,
            *data_config.data_transforms.inputs,
            KeepNumericStatsKeys(),
        ],
    )
    if max_frames is not None and max_frames < len(dataset):
        num_batches = max(1, max_frames // batch_size)
        shuffle = True
    else:
        num_batches = max(1, len(dataset) // batch_size)
        shuffle = False
    data_loader = _data_loader.TorchDataLoader(
        dataset,
        local_batch_size=batch_size,
        num_workers=num_workers,
        shuffle=shuffle,
        num_batches=num_batches,
    )
    return data_loader, num_batches


def parse_args(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(description="计算数据集 state/actions 归一化统计量")
    parser.add_argument("--embodiment", default=None, help="机器人本体预设名或 JSON 路径（默认 LIBERO）")
    parser.add_argument("--repo-id", default=None, help="覆盖 LeRobot 数据集 repo_id")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=0, help="PyTorch DataLoader worker 进程数（Linux/Colab 推荐 4）")
    parser.add_argument("--max-frames", type=int, default=None, help="可选：随机采样最多帧数（如 20000~50000 显著提速）")
    parser.add_argument("--assets-dir", default=None, help="覆盖 assets 输出根目录")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None):
    # 兼容被单元测试以无参方式直接调用 entry["main"]()
    if argv is None:
        args = parse_args([]) if __name__ != "__main__" else parse_args()
    else:
        args = parse_args(argv)

    config = (
        build_train_config()
        if (args.embodiment is None and args.repo_id is None and args.assets_dir is None)
        else build_train_config(
            embodiment=args.embodiment,
            repo_id=args.repo_id,
            assets_base_dir=args.assets_dir,
        )
    )
    data_config = config.data.create(config.assets_dirs, config.model)

    data_loader, num_batches = create_torch_dataloader(
        data_config=data_config,
        action_horizon=config.model.action_horizon,
        batch_size=args.batch_size,
        model_config=config.model,
        num_workers=args.num_workers,
        max_frames=args.max_frames,
    )

    running_stats = {
        "state": normalize.RunningStats(),
        "actions": normalize.RunningStats(),
    }

    for batch in tqdm(data_loader, total=num_batches, desc="计算统计量"):
        for key, accumulator in running_stats.items():
            accumulator.update(np.asarray(batch[key]))

    norm_stats = {key: accumulator.get_statistics() for key, accumulator in running_stats.items()}
    output_dir = config.assets_dirs / data_config.repo_id
    normalize.save(output_dir, norm_stats)
    print(f"统计量已保存到：{output_dir / 'norm_stats.json'}")


if __name__ == "__main__":
    main()
