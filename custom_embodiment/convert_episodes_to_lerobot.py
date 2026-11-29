"""自定义机器人原始轨迹（NPZ）质检与转标准 LeRobot 数据集工具。

支持的原始 episode 文件格式（每个 episode 一个 .npz 文件）：
- state: float32, shape (T, state_dim)
- action: float32, shape (T, action_dim)
- task: str（可选，语言指令，缺失时回退到 spec.default_prompt）
- 图像键：与 EmbodimentSpec.camera_map 的 value 或槽位名（base_0_rgb 等）一致，uint8 shape (T, H, W, 3)
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import shutil
import sys

import numpy as np

PROJECT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from custom_embodiment.robot_spec import EmbodimentSpec, load_embodiment_spec


@dataclass
class EpisodeQualityReport:
    """单条原始轨迹的质检报告。"""

    file: str
    num_frames: int
    valid: bool
    reason: str | None = None
    image_shapes: dict[str, list[int]] | None = None


def validate_episode_arrays(data: dict[str, np.ndarray], spec: EmbodimentSpec, file_label: str = "") -> EpisodeQualityReport:
    """对单条轨迹执行维度、NaN/Inf 与帧数对齐质检。"""
    if "state" not in data or "action" not in data:
        return EpisodeQualityReport(file_label, 0, False, "缺少必要字段 state 或 action")

    state = np.asarray(data["state"], dtype=np.float32)
    action = np.asarray(data["action"], dtype=np.float32)
    if state.ndim != 2 or state.shape[1] != spec.state_dim:
        return EpisodeQualityReport(
            file_label, 0, False, f"state 形状异常: 期望 (T, {spec.state_dim})，实际 {state.shape}"
        )
    if action.ndim != 2 or action.shape[1] != spec.action_dim:
        return EpisodeQualityReport(
            file_label, 0, False, f"action 形状异常: 期望 (T, {spec.action_dim})，实际 {action.shape}"
        )
    if state.shape[0] != action.shape[0] or state.shape[0] == 0:
        return EpisodeQualityReport(
            file_label, int(state.shape[0]), False, f"state/action 帧数不对齐或为空: {state.shape[0]} vs {action.shape[0]}"
        )
    if not np.isfinite(state).all() or not np.isfinite(action).all():
        return EpisodeQualityReport(file_label, int(state.shape[0]), False, "state 或 action 含 NaN / Inf")

    num_frames = int(state.shape[0])
    image_shapes: dict[str, list[int]] = {}
    for slot, raw_key in spec.camera_map.items():
        img_key = raw_key if raw_key in data else slot
        if img_key not in data:
            return EpisodeQualityReport(file_label, num_frames, False, f"缺少相机键 '{raw_key}' (或 '{slot}')")
        imgs = np.asarray(data[img_key])
        if imgs.ndim != 4 or imgs.shape[0] != num_frames or imgs.shape[-1] != 3:
            return EpisodeQualityReport(
                file_label,
                num_frames,
                False,
                f"相机 {img_key} 形状异常: 期望 ({num_frames}, H, W, 3)，实际 {imgs.shape}",
            )
        image_shapes[raw_key] = list(imgs.shape[1:])

    return EpisodeQualityReport(file_label, num_frames, True, None, image_shapes)


def generate_synthetic_npz_episodes(output_dir: Path, spec: EmbodimentSpec, num_episodes: int = 3, frames: int = 20) -> list[Path]:
    """生成合规的合成 NPZ 原始轨迹，用于离线端到端验证转换与质检流程。"""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    paths: list[Path] = []
    for idx in range(num_episodes):
        payload: dict[str, np.ndarray] = {
            "state": rng.uniform(-1.0, 1.0, size=(frames, spec.state_dim)).astype(np.float32),
            "action": rng.uniform(-1.0, 1.0, size=(frames, spec.action_dim)).astype(np.float32),
            "task": np.asarray(spec.default_prompt or f"synthetic task {idx}"),
        }
        for _, raw_key in spec.camera_map.items():
            payload[raw_key] = rng.integers(0, 256, size=(frames, 224, 224, 3), dtype=np.uint8)
        out_path = output_dir / f"episode_{idx:04d}.npz"
        np.savez_compressed(out_path, **payload)
        paths.append(out_path)
    return paths


def convert_npz_dir_to_lerobot(
    input_dir: Path,
    spec: EmbodimentSpec,
    *,
    fps: int = 20,
    overwrite: bool = False,
) -> dict:
    """对目录内全部 .npz 轨迹执行质检并写入标准 LeRobotDataset。"""
    from lerobot.common.datasets.lerobot_dataset import HF_LEROBOT_HOME, LeRobotDataset

    npz_files = sorted(Path(input_dir).glob("*.npz"))
    if not npz_files:
        raise FileNotFoundError(f"目录 {input_dir} 下未找到任何 .npz 轨迹文件")

    reports: list[EpisodeQualityReport] = []
    valid_files: list[Path] = []
    first_image_shapes: dict[str, list[int]] | None = None

    for path in npz_files:
        with np.load(path, allow_pickle=False) as loaded:
            rep = validate_episode_arrays({k: loaded[k] for k in loaded.files}, spec, file_label=path.name)
        reports.append(rep)
        if rep.valid:
            valid_files.append(path)
            if first_image_shapes is None:
                first_image_shapes = rep.image_shapes

    if not valid_files or first_image_shapes is None:
        raise ValueError(f"所有轨迹均未通过质检，详情: {[asdict(r) for r in reports]}")

    output_path = HF_LEROBOT_HOME / spec.repo_id
    if output_path.exists():
        if not overwrite:
            raise FileExistsError(f"目标 LeRobot 目录已存在: {output_path}（请加 --overwrite 覆盖）")
        shutil.rmtree(output_path)

    features: dict[str, dict] = {
        spec.state_key: {"dtype": "float32", "shape": (spec.state_dim,), "names": None},
        spec.action_key: {"dtype": "float32", "shape": (spec.action_dim,), "names": None},
    }
    for raw_key, hw3 in first_image_shapes.items():
        features[raw_key] = {"dtype": "image", "shape": tuple(hw3), "names": ["height", "width", "channel"]}

    dataset = LeRobotDataset.create(
        repo_id=spec.repo_id,
        robot_type=spec.name,
        fps=fps,
        features=features,
        image_writer_threads=4,
        image_writer_processes=2,
    )

    total_frames = 0
    for path in valid_files:
        with np.load(path, allow_pickle=False) as loaded:
            state = np.asarray(loaded["state"], dtype=np.float32)
            action = np.asarray(loaded["action"], dtype=np.float32)
            task_str = str(loaded["task"].item()) if "task" in loaded.files else (spec.default_prompt or spec.name)
            cam_arrays = {
                raw_key: np.asarray(loaded[raw_key if raw_key in loaded.files else slot], dtype=np.uint8)
                for slot, raw_key in spec.camera_map.items()
            }

        for t in range(state.shape[0]):
            frame = {
                spec.state_key: state[t],
                spec.action_key: action[t],
            }
            for raw_key, imgs in cam_arrays.items():
                frame[raw_key] = imgs[t]
            dataset.add_frame(frame)
            total_frames += 1
        dataset.save_episode(task=task_str)

    dataset.consolidate(run_compute_stats=False)
    return {
        "repo_id": spec.repo_id,
        "output_path": str(output_path),
        "valid_episodes": len(valid_files),
        "rejected_episodes": len(reports) - len(valid_files),
        "total_frames": total_frames,
        "reports": [asdict(r) for r in reports],
    }


def parse_args():
    parser = argparse.ArgumentParser(description="将自定义 NPZ 机器人轨迹质检并转换为标准 LeRobot 数据集")
    parser.add_argument("--embodiment", required=True, help="内置本体预设名或自定义 JSON 规范路径")
    parser.add_argument("--repo-id", default=None, help="覆盖输出 LeRobot 数据集 repo_id")
    parser.add_argument("--input-dir", required=True, help="原始 .npz 轨迹文件夹")
    parser.add_argument("--fps", type=int, default=20, help="采集控制频率（Hz）")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--generate-synthetic-demo", action="store_true", help="先在 input-dir 生成 3 条合成轨迹再转换")
    return parser.parse_args()


def main():
    args = parse_args()
    spec = load_embodiment_spec(args.embodiment, repo_id_override=args.repo_id)
    input_dir = Path(args.input_dir)
    if args.generate_synthetic_demo:
        generate_synthetic_npz_episodes(input_dir, spec)
        print(f"已在 {input_dir} 生成合成演示轨迹。")

    summary = convert_npz_dir_to_lerobot(input_dir, spec, fps=args.fps, overwrite=args.overwrite)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
