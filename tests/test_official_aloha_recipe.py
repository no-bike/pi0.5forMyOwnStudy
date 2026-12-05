"""官方对齐 ALOHA-Sim 配方、评测观测适配与置信区间统计离线单元测试。"""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

PROJECT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from eval_and_deploy.eval_aloha_sim import (
    build_aloha_policy_obs,
    compute_wilson_ci95,
    summarize_reward_distribution,
)
from eval_and_deploy.serve_lora_policy import resolve_policy_config
from eval_and_deploy.verify_aloha_eval_loop import verify_official_aloha_transforms
from train_config import build_train_config, is_official_aloha_sim_embodiment


def test_official_aloha_presets_and_roundtrip():
    assert is_official_aloha_sim_embodiment("aloha_sim_transfer_cube")
    assert is_official_aloha_sim_embodiment("aloha_sim_insertion")
    assert not is_official_aloha_sim_embodiment("aloha_bimanual")

    res_tc = verify_official_aloha_transforms("aloha_sim_transfer_cube")
    assert res_tc["passed"]
    assert res_tc["repo_id"] == "lerobot/aloha_sim_transfer_cube_human"
    assert res_tc["action_horizon"] == 50
    assert res_tc["action_roundtrip_max_err"] < 1e-5
    assert "DeltaActions" not in res_tc["input_transforms"]

    res_ins = verify_official_aloha_transforms("aloha_sim_insertion")
    assert res_ins["passed"]
    assert res_ins["repo_id"] == "lerobot/aloha_sim_insertion_human"
    assert res_ins["action_horizon"] == 50


def test_serve_config_and_obs_format_switch():
    cfg, _ = resolve_policy_config(
        checkpoint_dir="/tmp/fake_ckpt",
        lora_mode="both",
        embodiment="aloha_sim_transfer_cube",
    )
    assert cfg.name == "pi05_aloha_sim_transfer_cube"
    assert cfg.model.action_horizon == 50
    assert cfg.model.paligemma_variant == "gemma_2b_lora"
    assert cfg.model.action_expert_variant == "gemma_300m_lora"

    img_hwc = np.zeros((224, 224, 3), dtype=np.uint8)
    state = np.zeros((14,), dtype=np.float32)

    obs_off = build_aloha_policy_obs(img_hwc, state, "Transfer cube", obs_format="aloha_official")
    assert "cam_high" in obs_off["images"]
    assert obs_off["images"]["cam_high"].shape == (3, 224, 224)

    obs_cus = build_aloha_policy_obs(img_hwc, state, "Transfer cube", obs_format="custom")
    assert "base_0_rgb" in obs_cus["images"]
    assert obs_cus["images"]["base_0_rgb"].shape == (224, 224, 3)


def test_wilson_ci_and_reward_distribution():
    low, high = compute_wilson_ci95(10, 50)
    assert 10.0 < low < 12.0
    assert 32.0 < high < 34.0

    low0, high0 = compute_wilson_ci95(0, 50)
    assert low0 == 0.0 and 6.0 < high0 < 8.0

    low_all, high_all = compute_wilson_ci95(50, 50)
    assert 92.0 < low_all < 94.0 and high_all == 100.0

    dist = summarize_reward_distribution([0.0, 0.0, 1.0, 2.0, 4.0, 4.0])
    assert dist == {"0": 2, "1": 1, "2": 1, "3": 0, "4": 2}


def test_action_horizon_override_and_custom_backward_compat():
    cfg_custom = build_train_config(embodiment="aloha_bimanual", action_horizon=10)
    assert cfg_custom.name == "pi05_aloha_bimanual"
    assert cfg_custom.model.action_horizon == 10

    cfg_official = build_train_config(embodiment="aloha_sim_transfer_cube")
    assert cfg_official.name == "pi05_aloha_sim_transfer_cube"
    assert cfg_official.model.action_horizon == 50


if __name__ == "__main__":
    test_official_aloha_presets_and_roundtrip()
    test_serve_config_and_obs_format_switch()
    test_wilson_ci_and_reward_distribution()
    test_action_horizon_override_and_custom_backward_compat()
    print("官方对齐 ALOHA-Sim 配方、观测适配与置信区间全部测试通过！")
