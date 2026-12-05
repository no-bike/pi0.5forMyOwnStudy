"""统一推理服务启动器：支持 JAX LoRA、合并后 Dense JAX、PyTorch (eager/compile) 及可调 Flow Matching 去噪步数。"""

from __future__ import annotations

import argparse
from dataclasses import replace
import logging
from pathlib import Path
import socket
import sys

PROJECT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from openpi.policies import policy as _policy
from openpi.policies import policy_config as _policy_config
from openpi.serving import websocket_policy_server
from openpi.training import config as _config
from train_config import (
    LORA_MODES,
    LoraMode,
    build_train_config,
    is_official_aloha_sim_embodiment,
    validate_checkpoint_manifest,
)


PRETRAINED_PRESETS: dict[str, tuple[str, str]] = {
    "pi05_base": ("pi05_libero", "gs://openpi-assets/checkpoints/pi05_base"),
    "pi05_libero": ("pi05_libero", "gs://openpi-assets/checkpoints/pi05_libero"),
}


def resolve_policy_config(
    *,
    checkpoint_dir: str | None = None,
    pretrained: str | None = None,
    lora_mode: LoraMode | None = None,
    is_merged_dense: bool = False,
    embodiment: str | None = None,
    repo_id: str | None = None,
    action_horizon: int | None = None,
    discrete_state_input: bool | None = None,
    pytorch_compile_mode: str | None = None,
    validate_manifest: bool = True,
):
    """根据加载来源自动组装匹配的 TrainConfig（无需修改官方 openpi 注册表）。"""
    if discrete_state_input is True and embodiment is None:
        raise ValueError("启用 --discrete-state-input 时必须同时指定 --embodiment（例如 aloha_sim_transfer_cube），避免该开关被静默忽略。")
    if pretrained is not None:
        if pretrained not in PRETRAINED_PRESETS:
            raise ValueError(f"不支持的 pretrained 预设: {pretrained}，可选: {tuple(PRETRAINED_PRESETS)}")
        cfg_name, ckpt_uri = PRETRAINED_PRESETS[pretrained]
        train_cfg = _config.get_config(cfg_name)
        target_dir = ckpt_uri
    else:
        if not checkpoint_dir:
            raise ValueError("必须指定 --checkpoint-dir 或 --pretrained。")
        target_dir = checkpoint_dir
        ckpt_path = Path(checkpoint_dir)
        is_pytorch = (ckpt_path / "model.safetensors").exists()
        if is_pytorch or is_merged_dense or lora_mode is None:
            # PyTorch safetensors 或合并后的 Dense checkpoint 使用无 LoRA 的标准架构
            base_cfg = (
                build_train_config(
                    lora_mode="full_action_expert",
                    embodiment=embodiment,
                    repo_id=repo_id,
                    action_horizon=action_horizon,
                    discrete_state_input=discrete_state_input,
                )
                if embodiment is not None
                else _config.get_config("pi05_libero")
            )
            train_cfg = replace(
                base_cfg,
                model=replace(
                    base_cfg.model,
                    paligemma_variant="gemma_2b",
                    action_expert_variant="gemma_300m",
                ),
            )
        else:
            train_cfg = build_train_config(
                lora_mode=lora_mode,
                embodiment=embodiment,
                repo_id=repo_id,
                action_horizon=action_horizon,
                discrete_state_input=discrete_state_input,
            )

    if action_horizon is not None and train_cfg.model.action_horizon != action_horizon:
        train_cfg = replace(train_cfg, model=replace(train_cfg.model, action_horizon=action_horizon))

    if pytorch_compile_mode is not None:
        compile_val = None if pytorch_compile_mode == "none" else pytorch_compile_mode
        train_cfg = replace(train_cfg, model=replace(train_cfg.model, pytorch_compile_mode=compile_val))

    if pretrained is None and validate_manifest:
        ckpt_path = Path(target_dir)
        allow_dense = (ckpt_path / "model.safetensors").exists() or is_merged_dense or lora_mode is None
        validate_checkpoint_manifest(
            ckpt_path,
            train_cfg,
            embodiment=embodiment,
            allow_dense_variant_upgrade=allow_dense,
        )

    return train_cfg, target_dir


def create_serving_policy(
    *,
    checkpoint_dir: str | None = None,
    pretrained: str | None = None,
    lora_mode: LoraMode | None = None,
    is_merged_dense: bool = False,
    embodiment: str | None = None,
    repo_id: str | None = None,
    action_horizon: int | None = None,
    discrete_state_input: bool | None = None,
    num_steps: int = 10,
    default_prompt: str | None = None,
    norm_stats_dir: str | None = None,
    pytorch_device: str | None = None,
    pytorch_compile_mode: str | None = None,
) -> _policy.Policy:
    """加载策略并注入 Flow Matching 去噪步数等采样参数。"""
    if num_steps <= 0:
        raise ValueError(f"num_steps 必须为正整数，当前为: {num_steps}")

    train_cfg, target_dir = resolve_policy_config(
        checkpoint_dir=checkpoint_dir,
        pretrained=pretrained,
        lora_mode=lora_mode,
        is_merged_dense=is_merged_dense,
        embodiment=embodiment,
        repo_id=repo_id,
        action_horizon=action_horizon,
        discrete_state_input=discrete_state_input,
        pytorch_compile_mode=pytorch_compile_mode,
    )

    loaded_norm_stats = None
    if norm_stats_dir is not None:
        from openpi.shared import normalize as _normalize

        loaded_norm_stats = _normalize.load(Path(norm_stats_dir))

    sample_kwargs = {"num_steps": num_steps}
    logging.info(
        "正在加载策略: dir=%s, paligemma=%s, action_expert=%s, action_horizon=%d, discrete_state_input=%s, num_steps=%d",
        target_dir,
        train_cfg.model.paligemma_variant,
        train_cfg.model.action_expert_variant,
        train_cfg.model.action_horizon,
        getattr(train_cfg.model, "discrete_state_input", False),
        num_steps,
    )
    return _policy_config.create_trained_policy(
        train_cfg,
        target_dir,
        sample_kwargs=sample_kwargs,
        default_prompt=default_prompt,
        norm_stats=loaded_norm_stats,
        pytorch_device=pytorch_device,
    )


def parse_args():
    parser = argparse.ArgumentParser(description="启动 π0.5 LoRA / Dense / PyTorch WebSocket 推理服务")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--checkpoint-dir", help="本地 checkpoint 目录（JAX LoRA / Dense JAX / PyTorch safetensors）")
    group.add_argument("--pretrained", choices=tuple(PRETRAINED_PRESETS), help="加载官方预训练模型作为 Baseline")

    parser.add_argument("--lora-mode", choices=LORA_MODES, default="both", help="加载未合并 JAX LoRA 时的消融模式")
    parser.add_argument("--embodiment", default=None, help="机器人本体预设名或 JSON 路径（默认 LIBERO）")
    parser.add_argument("--repo-id", default=None, help="覆盖数据集 repo_id")
    parser.add_argument("--action-horizon", type=int, default=None, help="覆盖 action_horizon")
    parser.add_argument(
        "--discrete-state-input",
        action="store_true",
        help="仅官方 ALOHA 预设生效：开启 π0.5 离散关节状态输入",
    )
    parser.add_argument("--norm-stats-dir", default=None, help="可选：显式指定含 norm_stats.json 的目录（用于 pi05_base zero-shot）")
    parser.add_argument("--merged-dense", action="store_true", help="声明 checkpoint 为已合并 LoRA 的 Dense JAX 权重")
    parser.add_argument("--num-steps", type=int, default=10, help="Flow Matching 去噪步数（常用消融: 10 / 5 / 3 / 1）")
    parser.add_argument(
        "--pytorch-compile-mode",
        choices=("none", "default", "reduce-overhead", "max-autotune", "max-autotune-no-cudagraphs"),
        default=None,
        help="仅 PyTorch 权重生效：控制 torch.compile 模式（none 表示 eager 模式）",
    )
    parser.add_argument("--pytorch-device", default=None, help="PyTorch 推理设备（如 cuda / cpu）")
    parser.add_argument("--default-prompt", default=None, help="输入缺少 prompt 时的默认指令")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--record", action="store_true", help="将推理输入输出记录到本地用于排查")
    parser.add_argument("--record-dir", default="policy_records")
    parser.add_argument("--no-warmup", action="store_true", help="跳过启动前 JIT 预热（默认开启预热，防止首帧编译触发 WebSocket 1011 超时）")
    return parser.parse_args()


def _warmup_policy_jit(policy: _policy.Policy, embodiment: str | None) -> None:
    """在开启 WebSocket 监听前完成 1 次前向推理以触发 XLA JIT / torch.compile 编译，避免客户端心跳超时。"""
    import time
    import numpy as np
    from openpi.policies import libero_policy

    if embodiment is None or embodiment == "libero_franka":
        sample = libero_policy.make_libero_example()
    elif is_official_aloha_sim_embodiment(embodiment):
        # 官方 LeRobotAlohaDataConfig 要求 images 使用 cam_high 且通道顺序为 [C, H, W]
        sample = {
            "state": np.zeros((14,), dtype=np.float32),
            "images": {
                "cam_high": np.zeros((3, 224, 224), dtype=np.uint8),
            },
            "prompt": "Transfer cube" if "transfer_cube" in embodiment else "Insert the peg into the socket",
        }
    else:
        from custom_embodiment.robot_spec import load_embodiment_spec

        spec = load_embodiment_spec(embodiment)
        sample = {
            "state": np.zeros((spec.state_dim,), dtype=np.float32),
            "images": {
                slot: np.zeros((224, 224, 3), dtype=np.uint8)
                for slot in spec.camera_map
            },
            "prompt": spec.default_prompt or "warmup",
        }
    t0 = time.perf_counter()
    logging.info("开始执行启动前推理预热 (embodiment=%s)...", embodiment or "libero_franka")
    policy.infer(sample)
    logging.info("启动前推理预热完成，耗时 %.2fs（首帧已编译完毕，准备监听端口）", time.perf_counter() - t0)


def main():
    logging.basicConfig(level=logging.INFO, force=True)
    args = parse_args()

    policy = create_serving_policy(
        checkpoint_dir=args.checkpoint_dir,
        pretrained=args.pretrained,
        lora_mode=args.lora_mode,
        is_merged_dense=args.merged_dense,
        embodiment=args.embodiment,
        repo_id=args.repo_id,
        action_horizon=args.action_horizon,
        discrete_state_input=True if args.discrete_state_input else None,
        num_steps=args.num_steps,
        default_prompt=args.default_prompt,
        norm_stats_dir=args.norm_stats_dir,
        pytorch_device=args.pytorch_device,
        pytorch_compile_mode=args.pytorch_compile_mode,
    )

    if not args.no_warmup:
        _warmup_policy_jit(policy, args.embodiment)

    if args.record:
        policy = _policy.PolicyRecorder(policy, args.record_dir)

    obs_format = "aloha_official" if is_official_aloha_sim_embodiment(args.embodiment) else "custom"
    hostname = socket.gethostname()
    logging.info(
        "策略服务启动在 %s:%d (host=%s, num_steps=%d, obs_format=%s)",
        args.host,
        args.port,
        hostname,
        args.num_steps,
        obs_format,
    )
    server = websocket_policy_server.WebsocketPolicyServer(
        policy=policy,
        host=args.host,
        port=args.port,
        metadata={**policy.metadata, "num_steps": args.num_steps, "obs_format": obs_format},
    )
    server.serve_forever()


if __name__ == "__main__":
    main()
