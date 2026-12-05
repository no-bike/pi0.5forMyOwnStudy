"""π0.5 LoRA 微调与模块化消融训练入口。"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
import runpy

from inspect_params import format_stats_markdown, inspect_train_config_params
from train_config import LORA_MODES, build_train_config, write_train_manifest


def parse_args():
    parser = argparse.ArgumentParser(description="启动 π0.5 LoRA 微调（支持 VLA 模块化消融与离线 dry-run）")
    parser.add_argument("--exp-name", default="lora_smoke_01", help="实验名称（决定 checkpoint 子目录）")
    parser.add_argument(
        "--embodiment",
        default=None,
        help="目标机器人本体预设名（libero_franka / aloha_bimanual / aloha_bimanual_3cam / so100_single_arm）或自定义 JSON 路径",
    )
    parser.add_argument("--repo-id", default=None, help="覆盖数据集 LeRobot repo_id")
    parser.add_argument("--action-horizon", type=int, default=None, help="覆盖动作序列长度 action_horizon")
    parser.add_argument(
        "--discrete-state-input",
        action="store_true",
        help="仅官方 ALOHA 预设生效：开启 π0.5 离散关节状态输入（将 14 维状态编码进提示词）",
    )
    parser.add_argument("--lora-mode", choices=LORA_MODES, default="both", help="VLA 模块化消融模式")
    parser.add_argument("--freeze-vision", action="store_true", help="同时冻结 SigLIP 视觉编码器")
    parser.add_argument("--freeze-action-projections", action="store_true", help="冻结动作与时间步投影头")
    parser.add_argument("--batch-size", type=int, default=1, help="全局 batch size（4090/L4 建议 8~16，A100 建议 32）")
    parser.add_argument("--num-train-steps", type=int, default=2, help="总训练步数")
    parser.add_argument("--peak-lr", type=float, default=1e-4, help="Cosine 峰值学习率")
    parser.add_argument("--warmup-steps", type=int, default=None, help="预热步数（默认按总步数自动设置）")
    parser.add_argument("--decay-lr", type=float, default=1e-5, help="Cosine 最终学习率")
    parser.add_argument("--log-interval", type=int, default=None, help="日志打印间隔步数")
    parser.add_argument("--save-interval", type=int, default=1_000, help="checkpoint 保存间隔步数")
    parser.add_argument("--keep-period", type=int, default=5_000, help="永久保留 checkpoint 的周期步数")
    parser.add_argument("--fsdp-devices", type=int, default=1, help="单机多卡 FSDP 分片数")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    parser.add_argument("--wandb", action="store_true", help="启用 Weights & Biases 实验记录")
    parser.add_argument("--resume", action="store_true", help="从已有 checkpoint 断点续训")
    parser.add_argument("--overwrite", action="store_true", help="覆盖已有同名实验 checkpoint")
    parser.add_argument("--assets-dir", default=None, help="覆盖归一化统计 assets 目录")
    parser.add_argument("--checkpoint-dir", default=None, help="覆盖 checkpoint 输出根目录")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="仅在 CPU 上检查配置与各模块参数冻结统计，不加载权重也不启动训练",
    )
    return parser.parse_args()


def main():
    logging.basicConfig(level=logging.INFO)
    args = parse_args()

    train_config = build_train_config(
        exp_name=args.exp_name,
        batch_size=args.batch_size,
        num_train_steps=args.num_train_steps,
        resume=args.resume,
        lora_mode=args.lora_mode,
        freeze_vision=args.freeze_vision,
        freeze_action_projections=args.freeze_action_projections,
        peak_lr=args.peak_lr,
        warmup_steps=args.warmup_steps,
        decay_lr=args.decay_lr,
        log_interval=args.log_interval,
        save_interval=args.save_interval,
        keep_period=args.keep_period,
        wandb_enabled=args.wandb,
        fsdp_devices=args.fsdp_devices,
        seed=args.seed,
        overwrite=args.overwrite,
        embodiment=args.embodiment,
        repo_id=args.repo_id,
        action_horizon=args.action_horizon,
        discrete_state_input=True if args.discrete_state_input else None,
        assets_base_dir=args.assets_dir,
        checkpoint_base_dir=args.checkpoint_dir,
    )

    stats = inspect_train_config_params(train_config)
    summary = format_stats_markdown(
        stats,
        title=f"实验 {args.exp_name} | mode={args.lora_mode} | freeze_vision={args.freeze_vision}",
    )
    print(summary)
    print(
        f"训练超参: batch_size={train_config.batch_size}, steps={train_config.num_train_steps}, "
        f"action_horizon={train_config.model.action_horizon}, "
        f"discrete_state_input={train_config.model.discrete_state_input}, "
        f"lr={train_config.lr_schedule.peak_lr}->{train_config.lr_schedule.decay_lr} "
        f"(warmup={train_config.lr_schedule.warmup_steps}), log_interval={train_config.log_interval}, "
        f"save_interval={train_config.save_interval}, wandb={train_config.wandb_enabled}"
    )

    if args.dry_run:
        logging.info("Dry-run 检查完成，未启动实际训练。")
        return

    manifest_path = write_train_manifest(
        train_config,
        embodiment=args.embodiment,
        lora_mode=args.lora_mode,
        freeze_vision=args.freeze_vision,
        freeze_action_projections=args.freeze_action_projections,
    )
    logging.info("已写入训练配置清单: %s", manifest_path)

    openpi_dir = Path(__file__).resolve().parent.parent / "openpi"
    train_script = openpi_dir / "scripts" / "train.py"

    if not train_script.is_file():
        raise FileNotFoundError(f"Train script not found: {train_script}")

    train_module = runpy.run_path(str(train_script))
    train_module["main"](train_config)


if __name__ == "__main__":
    main()
