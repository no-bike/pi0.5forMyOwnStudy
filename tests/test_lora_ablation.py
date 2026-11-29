"""方向 A 单元测试：在 CPU 上验证所有 VLA 模块化 LoRA 消融模式的冻结掩码与超参配置。"""

from __future__ import annotations

from pathlib import Path
import sys

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR))

from inspect_params import format_ablation_comparison, inspect_train_config_params
from train_config import LORA_MODES, build_train_config


def test_lora_ablation_freeze_masks():
    # 1. both 模式：VLM 与 Action Expert 主干均冻结，两边 LoRA 均解冻
    cfg_both = build_train_config(lora_mode="both", freeze_vision=False, num_train_steps=10_000)
    stats_both = inspect_train_config_params(cfg_both)
    assert stats_both["vlm_backbone"].trainable == 0
    assert stats_both["action_expert_backbone"].trainable == 0
    assert stats_both["vlm_lora"].trainable == stats_both["vlm_lora"].total > 0
    assert stats_both["action_expert_lora"].trainable == stats_both["action_expert_lora"].total > 0
    assert stats_both["siglip_vision"].trainable == stats_both["siglip_vision"].total > 0
    assert cfg_both.ema_decay is None
    assert cfg_both.lr_schedule.warmup_steps == 1_000
    assert cfg_both.lr_schedule.decay_steps == 10_000

    # 2. action_expert_only 模式：彻底冻结 2B VLM（修复官方 get_freeze_filter 缺陷）
    cfg_ae = build_train_config(lora_mode="action_expert_only", freeze_vision=True, num_train_steps=5_000)
    stats_ae = inspect_train_config_params(cfg_ae)
    assert stats_ae["vlm_backbone"].trainable == 0
    assert stats_ae["vlm_lora"].total == 0
    assert stats_ae["siglip_vision"].trainable == 0
    assert stats_ae["action_expert_backbone"].trainable == 0
    assert stats_ae["action_expert_lora"].trainable == stats_ae["action_expert_lora"].total > 0
    assert stats_ae["action_projections"].trainable == stats_ae["action_projections"].total > 0

    # 3. vlm_only 模式：冻结整个 300M Action Expert 主干，仅训 VLM LoRA + 动作投影头
    cfg_vlm = build_train_config(lora_mode="vlm_only", freeze_vision=True, num_train_steps=5_000)
    stats_vlm = inspect_train_config_params(cfg_vlm)
    assert stats_vlm["vlm_backbone"].trainable == 0
    assert stats_vlm["vlm_lora"].trainable == stats_vlm["vlm_lora"].total > 0
    assert stats_vlm["action_expert_backbone"].trainable == 0
    assert stats_vlm["action_expert_lora"].total == 0
    assert stats_vlm["siglip_vision"].trainable == 0

    # 4. full_action_expert 模式：冻结 2B VLM，全参训练 300M Action Expert
    cfg_full_ae = build_train_config(lora_mode="full_action_expert", freeze_vision=True, num_train_steps=5_000)
    stats_full_ae = inspect_train_config_params(cfg_full_ae)
    assert stats_full_ae["vlm_backbone"].trainable == 0
    assert stats_full_ae["siglip_vision"].trainable == 0
    assert stats_full_ae["action_expert_backbone"].trainable == stats_full_ae["action_expert_backbone"].total > 0

    # 5. 检查冒烟步数不会错误设置过大的 warmup_steps 或 log_interval
    cfg_smoke = build_train_config(num_train_steps=20)
    assert cfg_smoke.lr_schedule.warmup_steps == 2
    assert cfg_smoke.log_interval == 1
    assert cfg_smoke.save_interval == 20


def main():
    test_lora_ablation_freeze_masks()
    print(format_ablation_comparison(LORA_MODES, freeze_vision=True))
    print("\n方向 A 全部参数冻结与超参校验测试通过！")


if __name__ == "__main__":
    main()
