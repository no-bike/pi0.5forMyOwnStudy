"""官方对齐 ALOHA-Sim 配方、评测观测适配与置信区间统计离线单元测试。"""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile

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
from train_config import (
    build_train_config,
    is_official_aloha_sim_embodiment,
    manifest_path_for_checkpoint,
    validate_checkpoint_manifest,
    write_exported_manifest,
    write_train_manifest,
)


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


def test_discrete_state_input_switch_and_tokenizer():
    # 1. 不传新参数时，官方预设的 discrete_state_input 仍为 False（默认行为完全不变）
    cfg_default = build_train_config(embodiment="aloha_sim_transfer_cube")
    assert cfg_default.model.discrete_state_input is False

    # 2. 传 True 时为 True，且 ModelTransformFactory 生成的 TokenizePrompt 开启 discrete_state_input
    cfg_st1 = build_train_config(embodiment="aloha_sim_transfer_cube", discrete_state_input=True)
    assert cfg_st1.model.discrete_state_input is True
    data_cfg = cfg_st1.data.create(cfg_st1.assets_dirs, cfg_st1.model)
    tok_transforms = [t for t in data_cfg.model_transforms.inputs if type(t).__name__ == "TokenizePrompt"]
    assert len(tok_transforms) == 1
    assert tok_transforms[0].discrete_state_input is True

    # 3. discrete_state_input=True 时缺少 state 应当抛 ValueError
    try:
        tok_transforms[0]({"prompt": "Transfer cube"})
        raise AssertionError("discrete_state_input=True 且缺少 state 时应抛 ValueError")
    except ValueError as exc:
        assert "State is required" in str(exc)


def test_manifest_write_and_validation():
    with tempfile.TemporaryDirectory() as tmp:
        cfg_st1 = build_train_config(
            exp_name="exp_tc_st1",
            embodiment="aloha_sim_transfer_cube",
            discrete_state_input=True,
            batch_size=8,
            num_train_steps=10000,
            checkpoint_base_dir=tmp,
        )
        mpath = write_train_manifest(
            cfg_st1,
            embodiment="aloha_sim_transfer_cube",
            lora_mode="both",
            freeze_vision=True,
        )
        assert mpath.is_file()

        ckpt_step = Path(tmp) / cfg_st1.name / cfg_st1.exp_name / "9999"
        ckpt_step.mkdir(parents=True, exist_ok=True)

        # 一致时校验通过
        loaded = validate_checkpoint_manifest(ckpt_step, cfg_st1, embodiment="aloha_sim_transfer_cube")
        assert loaded is not None and loaded["discrete_state_input"] is True

        # 通过 resolve_policy_config 加载一致参数成功
        resolved_cfg, _ = resolve_policy_config(
            checkpoint_dir=str(ckpt_step),
            lora_mode="both",
            embodiment="aloha_sim_transfer_cube",
            discrete_state_input=True,
        )
        assert resolved_cfg.model.discrete_state_input is True

        # 不一致时（未传 discrete_state_input=True）必须报错拦截
        try:
            resolve_policy_config(
                checkpoint_dir=str(ckpt_step),
                lora_mode="both",
                embodiment="aloha_sim_transfer_cube",
            )
            raise AssertionError("manifest 与当前参数不一致时必须抛 ValueError")
        except ValueError as exc:
            assert "discrete_state_input" in str(exc)

        # 旧 checkpoint 没有 manifest 时不报错（仅告警放行）
        legacy_step = Path(tmp) / cfg_st1.name / "legacy_exp_without_manifest" / "2500"
        legacy_step.mkdir(parents=True, exist_ok=True)
        legacy_cfg, _ = resolve_policy_config(
            checkpoint_dir=str(legacy_step),
            lora_mode="both",
            embodiment="aloha_sim_transfer_cube",
        )
        assert legacy_cfg.model.discrete_state_input is False

        # --resume 续训写入 manifest 保留历史记录而非覆盖丢失
        cfg_resume = build_train_config(
            exp_name="exp_tc_st1",
            embodiment="aloha_sim_transfer_cube",
            discrete_state_input=True,
            batch_size=8,
            num_train_steps=20000,
            resume=True,
            checkpoint_base_dir=tmp,
        )
        mpath2 = write_train_manifest(cfg_resume, embodiment="aloha_sim_transfer_cube", lora_mode="both", freeze_vision=True)
        import json
        m2 = json.loads(mpath2.read_text(encoding="utf-8"))
        assert m2["num_train_steps"] == 20000 and len(m2.get("history", [])) == 1
        assert m2["history"][0]["num_train_steps"] == 10000

        # 导出目录写入 manifest.json 后，Dense / PyTorch 加载时严格校验 discrete_state_input
        export_dir = Path(tmp) / "exported_pytorch_st1"
        write_exported_manifest(
            export_dir,
            cfg_st1,
            export_type="merged_pytorch",
            embodiment="aloha_sim_transfer_cube",
            source_checkpoint_dir=ckpt_step,
            source_lora_mode="both",
        )
        assert (export_dir / "manifest.json").is_file()
        resolved_exp, _ = resolve_policy_config(
            checkpoint_dir=str(export_dir),
            lora_mode=None,
            is_merged_dense=True,
            embodiment="aloha_sim_transfer_cube",
            discrete_state_input=True,
        )
        assert resolved_exp.model.discrete_state_input is True

        try:
            resolve_policy_config(
                checkpoint_dir=str(export_dir),
                lora_mode=None,
                is_merged_dense=True,
                embodiment="aloha_sim_transfer_cube",
            )
            raise AssertionError("导出目录开启了 discrete_state_input=True，但未传开关加载必须报错")
        except ValueError as exc:
            assert "discrete_state_input" in str(exc)

        # --discrete-state-input 缺少 --embodiment 时必须显式报错，不能静默忽略
        try:
            resolve_policy_config(
                checkpoint_dir=str(export_dir),
                lora_mode=None,
                is_merged_dense=True,
                embodiment=None,
                discrete_state_input=True,
            )
            raise AssertionError("开启 discrete_state_input 但未指定 embodiment 时应抛 ValueError")
        except ValueError as exc:
            assert "--embodiment" in str(exc)

        # 浅路径 /tmp/fake_ckpt 不应拼出无意义的 /private/tmp.manifest.json
        assert manifest_path_for_checkpoint("/tmp/fake_ckpt") is None


def test_benchmark_sample_and_act_version_parser():
    from eval_and_deploy.benchmark_inference import _make_sample_for_embodiment
    from eval_and_deploy.serve_act_baseline import _parse_version_tuple

    sample = _make_sample_for_embodiment("aloha_sim_transfer_cube")
    assert sample["images"]["cam_high"].shape == (3, 224, 224)
    assert sample["state"].shape == (14,)

    assert _parse_version_tuple("0.4.4") >= (0, 4, 0)
    assert _parse_version_tuple("0.7.0") >= (0, 4, 0)
    assert (0, 3, 2) <= _parse_version_tuple("0.3.3") < (0, 4, 0)
    assert _parse_version_tuple("0.1.0") < (0, 3, 2)


if __name__ == "__main__":
    test_official_aloha_presets_and_roundtrip()
    test_serve_config_and_obs_format_switch()
    test_wilson_ci_and_reward_distribution()
    test_action_horizon_override_and_custom_backward_compat()
    test_discrete_state_input_switch_and_tokenizer()
    test_manifest_write_and_validation()
    test_benchmark_sample_and_act_version_parser()
    print("官方对齐 ALOHA-Sim 配方、状态输入开关、配置清单校验与置信区间全部测试通过！")
