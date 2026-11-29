"""方向 D 单元测试：在 CPU 上端到端验证跨本体（6-DoF / 14-DoF / 自定义 JSON）变换可逆性与轨迹质检。"""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile

import numpy as np

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR))

from custom_embodiment.convert_episodes_to_lerobot import (
    generate_synthetic_npz_episodes,
    validate_episode_arrays,
)
from custom_embodiment.robot_spec import load_embodiment_spec
from openpi import transforms as _transforms
from train_config import build_train_config


def _test_embodiment_roundtrip(embodiment_name: str, expected_action_dim: int, expected_present_cams: set[str]):
    """验证训练侧 Repack -> Inputs -> DeltaActions 与推理侧 AbsoluteActions -> Outputs 数学可逆。"""
    cfg = build_train_config(embodiment=embodiment_name, batch_size=1, num_train_steps=10)
    data_cfg = cfg.data.create(cfg.assets_dirs, cfg.model)
    spec = load_embodiment_spec(embodiment_name)

    rng = np.random.default_rng(123)
    raw_state = rng.uniform(-1.0, 1.0, size=(spec.state_dim,)).astype(np.float32)
    raw_actions = rng.uniform(-1.0, 1.0, size=(spec.action_horizon, spec.action_dim)).astype(np.float32)

    # 构造模拟 LeRobot 原始样本（float32 CHW 图像，贴近真实 LeRobotDataLoader 输出）
    raw_sample: dict = {
        spec.state_key: raw_state.copy(),
        spec.action_key: raw_actions.copy(),
        "prompt": "test cross-embodiment task",
    }
    for _, raw_cam_key in spec.camera_map.items():
        raw_sample[raw_cam_key] = rng.uniform(0.0, 1.0, size=(3, 64, 64)).astype(np.float32)

    # 1. 执行 Repack + Data Input Transforms（含 DeltaActions）
    repack = _transforms.compose(data_cfg.repack_transforms.inputs)
    data_in = _transforms.compose(data_cfg.data_transforms.inputs)
    packed = repack(raw_sample)
    transformed = data_in(packed)

    assert transformed["state"].shape == (spec.state_dim,)
    assert transformed["actions"].shape == (spec.action_horizon, spec.action_dim)

    # 验证图像通道转换与缺失视角 mask
    for slot in ("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb"):
        assert transformed["image"][slot].shape == (64, 64, 3)
        assert transformed["image"][slot].dtype == np.uint8
        if slot in expected_present_cams:
            assert bool(transformed["image_mask"][slot]) is True
        else:
            assert bool(transformed["image_mask"][slot]) is False
            assert np.all(transformed["image"][slot] == 0)

    # 2. 模拟模型将 actions 填充至 32 维并推理输出，随后走 Output Transforms 还原
    padded_actions = np.zeros((spec.action_horizon, cfg.model.action_dim), dtype=np.float32)
    padded_actions[:, : spec.action_dim] = transformed["actions"]
    padded_state = np.zeros((cfg.model.action_dim,), dtype=np.float32)
    padded_state[: spec.state_dim] = transformed["state"]

    data_out = _transforms.compose(data_cfg.data_transforms.outputs)
    restored = data_out({"state": padded_state, "actions": padded_actions})

    assert restored["actions"].shape == (spec.action_horizon, expected_action_dim)
    np.testing.assert_allclose(restored["actions"], raw_actions, rtol=1e-5, atol=1e-5)


def test_builtin_and_json_embodiments():
    # 14-DoF 双臂单相机预设（右/左腕缺失自动 mask=False）
    _test_embodiment_roundtrip("aloha_bimanual", expected_action_dim=14, expected_present_cams={"base_0_rgb"})
    # 14-DoF 双臂三相机预设
    _test_embodiment_roundtrip(
        "aloha_bimanual_3cam",
        expected_action_dim=14,
        expected_present_cams={"base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb"},
    )
    # 6-DoF SO-100 单臂双相机预设
    _test_embodiment_roundtrip(
        "so100_single_arm",
        expected_action_dim=6,
        expected_present_cams={"base_0_rgb", "left_wrist_0_rgb"},
    )
    # 外部 JSON 自定义配置文件
    json_path = str(PROJECT_DIR / "custom_embodiment" / "configs" / "so100_example.json")
    _test_embodiment_roundtrip(
        json_path,
        expected_action_dim=6,
        expected_present_cams={"base_0_rgb", "left_wrist_0_rgb"},
    )


def test_episode_quality_validator():
    """验证自定义轨迹质检：合规轨迹通过，含 NaN 或维度不匹配的轨迹被准确拦截。"""
    spec = load_embodiment_spec("so100_single_arm")
    with tempfile.TemporaryDirectory() as tmp:
        files = generate_synthetic_npz_episodes(Path(tmp), spec, num_episodes=2, frames=12)
        with np.load(files[0]) as good:
            rep = validate_episode_arrays({k: good[k] for k in good.files}, spec, "good.npz")
            assert rep.valid is True and rep.num_frames == 12

        # 注入 NaN
        with np.load(files[0]) as loaded:
            bad_nan = {k: np.array(loaded[k]) for k in loaded.files}
        bad_nan["action"][0, 0] = np.nan
        rep_nan = validate_episode_arrays(bad_nan, spec, "bad_nan.npz")
        assert rep_nan.valid is False and "NaN" in (rep_nan.reason or "")

        # 注入维度不匹配
        with np.load(files[0]) as loaded:
            bad_dim = {k: np.array(loaded[k]) for k in loaded.files}
        bad_dim["state"] = np.zeros((12, 8), dtype=np.float32)
        rep_dim = validate_episode_arrays(bad_dim, spec, "bad_dim.npz")
        assert rep_dim.valid is False and "形状异常" in (rep_dim.reason or "")


def main():
    test_builtin_and_json_embodiments()
    test_episode_quality_validator()
    print("方向 D 全部测试通过：6-DoF / 14-DoF / JSON 自定义本体往返变换误差 < 1e-5，轨迹质检拦截准确！")


if __name__ == "__main__":
    main()
