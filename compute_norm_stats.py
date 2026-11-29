"""计算归一化统计量（norm_stats.json），支持 LIBERO 及任意跨本体 LeRobot 数据集。"""

from __future__ import annotations

import argparse
from pathlib import Path
import runpy

import numpy as np
from openpi.shared import normalize
from tqdm import tqdm

from train_config import build_train_config


def parse_args(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(description="计算数据集 state/actions 归一化统计量")
    parser.add_argument("--embodiment", default=None, help="机器人本体预设名或 JSON 路径（默认 LIBERO）")
    parser.add_argument("--repo-id", default=None, help="覆盖 LeRobot 数据集 repo_id")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--max-frames", type=int, default=None, help="可选：限制最多采样帧数以加快统计")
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
    openpi_dir = Path(__file__).resolve().parent.parent / "openpi"
    stats_script = openpi_dir / "scripts" / "compute_norm_stats.py"
    stats_module = runpy.run_path(str(stats_script))

    data_loader, num_batches = stats_module["create_torch_dataloader"](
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
