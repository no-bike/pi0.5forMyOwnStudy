"""π0.5 LoRA 微调与 VLA 模块化消融训练配置构建器。"""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import subprocess
from typing import Literal

import flax.nnx as nnx
import openpi.shared.nnx_utils as nnx_utils
from openpi.training import config
import openpi.training.optimizer as _optimizer

PROJECT_DIR = Path(__file__).resolve().parent

# 支持的 VLA 模块化消融模式：
# - both: 同时对 VLM (Gemma-2B) 和 Action Expert (Gemma-300M) 做 LoRA，冻结两边主干
# - action_expert_only: 冻结整个 VLM 主干，仅训练 Action Expert LoRA + 动作/时间步投影头
# - vlm_only: 冻结 VLM 主干与整个 Action Expert 主干，仅训练 VLM LoRA（可选解冻动作投影头）
# - full_action_expert: 冻结整个 VLM 主干，全参数微调 300M Action Expert + 投影头
LoraMode = Literal["both", "action_expert_only", "vlm_only", "full_action_expert"]
LORA_MODES: tuple[LoraMode, ...] = ("both", "action_expert_only", "vlm_only", "full_action_expert")

_MODE_VARIANTS: dict[LoraMode, tuple[str, str]] = {
    "both": ("gemma_2b_lora", "gemma_300m_lora"),
    "action_expert_only": ("gemma_2b", "gemma_300m_lora"),
    "vlm_only": ("gemma_2b_lora", "gemma_300m"),
    "full_action_expert": ("gemma_2b", "gemma_300m"),
}


# 官方 LeRobotAlohaDataConfig 对齐预设（绝对关节动作 + adapt_to_pi=True + action_horizon=50）
OFFICIAL_ALOHA_SIM_PRESETS: dict[str, dict[str, object]] = {
    "aloha_sim_transfer_cube": {
        "repo_id": "lerobot/aloha_sim_transfer_cube_human",
        "default_prompt": "Transfer cube",
        "action_horizon": 50,
    },
    "aloha_sim_insertion": {
        "repo_id": "lerobot/aloha_sim_insertion_human",
        "default_prompt": "Insert the peg into the socket",
        "action_horizon": 50,
    },
}


def is_official_aloha_sim_embodiment(embodiment: str | None) -> bool:
    """判断是否为对齐官方 pi0_aloha_sim 数据配方的预设。"""
    return embodiment in OFFICIAL_ALOHA_SIM_PRESETS


def build_lora_model_config(base_model, lora_mode: LoraMode = "both"):
    """根据消融模式返回对应的 Pi0Config 变体。"""
    if lora_mode not in _MODE_VARIANTS:
        raise ValueError(f"不支持的 lora_mode: {lora_mode}，可选值: {LORA_MODES}")
    paligemma_variant, action_expert_variant = _MODE_VARIANTS[lora_mode]
    return replace(
        base_model,
        paligemma_variant=paligemma_variant,
        action_expert_variant=action_expert_variant,
    )


def build_freeze_filter(
    lora_mode: LoraMode = "both",
    *,
    freeze_vision: bool = False,
    freeze_action_projections: bool = False,
) -> nnx.filterlib.Filter:
    """构建精确的模块化冻结过滤器。

    注意：官方 Pi0Config.get_freeze_filter() 仅冻结启用了 LoRA 的分支，
    在单分支 LoRA（如 action_expert_only）时会误放开 2B VLM 全参训练。
    此处显式按模块路径构造冻结条件，确保各消融组严格对照且显存可控。
    """
    if lora_mode not in _MODE_VARIANTS:
        raise ValueError(f"不支持的 lora_mode: {lora_mode}，可选值: {LORA_MODES}")

    llm_filter = nnx_utils.PathRegex(r".*llm.*")
    action_expert_filter = nnx_utils.PathRegex(r".*llm.*_1.*")
    vlm_llm_filter = nnx.All(llm_filter, nnx.Not(action_expert_filter))
    lora_filter = nnx_utils.PathRegex(r".*lora.*")
    vision_filter = nnx_utils.PathRegex(r".*PaliGemma.*img.*")
    proj_filter = nnx_utils.PathRegex(r".*(action_in_proj|action_out_proj|time_mlp_in|time_mlp_out|state_proj|action_time_mlp).*")

    frozen_branches: list[nnx.filterlib.Filter] = []

    if lora_mode == "both":
        # 冻结整个 LLM（VLM + Action Expert）主干，仅放开 LoRA 权重
        frozen_branches.append(nnx.All(llm_filter, nnx.Not(lora_filter)))
    elif lora_mode == "action_expert_only":
        # 彻底冻结 2B VLM；冻结 Action Expert 主干，仅放开 Action Expert LoRA
        frozen_branches.append(vlm_llm_filter)
        frozen_branches.append(nnx.All(action_expert_filter, nnx.Not(lora_filter)))
    elif lora_mode == "vlm_only":
        # 冻结 VLM 主干（仅放开 VLM LoRA）；彻底冻结 300M Action Expert
        frozen_branches.append(nnx.All(vlm_llm_filter, nnx.Not(lora_filter)))
        frozen_branches.append(action_expert_filter)
    elif lora_mode == "full_action_expert":
        # 彻底冻结 2B VLM，全参放开 300M Action Expert
        frozen_branches.append(vlm_llm_filter)

    if freeze_vision:
        frozen_branches.append(vision_filter)
    if freeze_action_projections:
        frozen_branches.append(proj_filter)

    if not frozen_branches:
        return nnx.Nothing
    if len(frozen_branches) == 1:
        return frozen_branches[0]
    return nnx.Any(*frozen_branches)


def build_lr_schedule(
    num_train_steps: int,
    *,
    peak_lr: float = 1e-4,
    warmup_steps: int | None = None,
    decay_lr: float = 1e-5,
) -> _optimizer.CosineDecaySchedule:
    """构建适配 LoRA 微调步数的 Cosine 学习率调度器。

    避免继承官方 pi05_libero 全参配置的 warmup_steps=10_000 / decay_steps=1_000_000，
    导致中短程 LoRA 微调长期停留在预热阶段。
    """
    if warmup_steps is None:
        warmup_steps = min(1_000, max(1, num_train_steps // 10))
    decay_steps = max(1, num_train_steps)
    return _optimizer.CosineDecaySchedule(
        warmup_steps=warmup_steps,
        peak_lr=peak_lr,
        decay_steps=decay_steps,
        decay_lr=decay_lr,
    )


def build_train_config(
    exp_name: str = "lora_smoke_01",
    batch_size: int = 1,
    num_train_steps: int = 2,
    resume: bool = False,
    *,
    lora_mode: LoraMode = "both",
    freeze_vision: bool = False,
    freeze_action_projections: bool = False,
    peak_lr: float = 1e-4,
    warmup_steps: int | None = None,
    decay_lr: float = 1e-5,
    log_interval: int | None = None,
    save_interval: int = 1_000,
    keep_period: int | None = 5_000,
    wandb_enabled: bool = False,
    fsdp_devices: int = 1,
    seed: int = 42,
    overwrite: bool = False,
    embodiment: str | None = None,
    repo_id: str | None = None,
    action_horizon: int | None = None,
    discrete_state_input: bool | None = None,
    data_config: config.DataConfigFactory | None = None,
    assets_base_dir: str | None = None,
    checkpoint_base_dir: str | None = None,
):
    """构造用于训练/推理/统计的 TrainConfig，保持旧调用方式完全向后兼容。"""
    base = config.get_config("pi05_libero")
    model = build_lora_model_config(base.model, lora_mode=lora_mode)

    resolved_data = data_config if data_config is not None else base.data
    resolved_name = base.name
    if data_config is None and embodiment is not None:
        if embodiment == "libero_franka" and repo_id is None:
            resolved_data = base.data
        elif embodiment in OFFICIAL_ALOHA_SIM_PRESETS:
            preset = OFFICIAL_ALOHA_SIM_PRESETS[embodiment]
            resolved_data = config.LeRobotAlohaDataConfig(
                repo_id=repo_id or str(preset["repo_id"]),
                default_prompt=str(preset["default_prompt"]),
                use_delta_joint_actions=False,
                adapt_to_pi=True,
            )
            resolved_horizon = action_horizon if action_horizon is not None else int(preset["action_horizon"])
            model = replace(model, action_horizon=resolved_horizon)
            if discrete_state_input is not None:
                model = replace(model, discrete_state_input=bool(discrete_state_input))
            resolved_name = f"pi05_{embodiment}"
        else:
            from custom_embodiment.robot_spec import load_embodiment_spec
            from custom_embodiment.transforms import build_embodiment_data_config

            spec = load_embodiment_spec(
                embodiment,
                repo_id_override=repo_id,
                action_horizon_override=action_horizon,
            )
            resolved_data = build_embodiment_data_config(spec)
            model = replace(model, action_horizon=spec.action_horizon)
            resolved_name = f"pi05_{spec.name}"
    elif action_horizon is not None:
        model = replace(model, action_horizon=action_horizon)

    freeze_filter = build_freeze_filter(
        lora_mode=lora_mode,
        freeze_vision=freeze_vision,
        freeze_action_projections=freeze_action_projections,
    )
    lr_schedule = build_lr_schedule(
        num_train_steps=num_train_steps,
        peak_lr=peak_lr,
        warmup_steps=warmup_steps,
        decay_lr=decay_lr,
    )

    if log_interval is None:
        # 冒烟测试步数少时每步打印；正式训练避免每步 device_get 拖慢吞吐
        log_interval = 1 if num_train_steps <= 100 else 50

    effective_save_interval = min(save_interval, max(1, num_train_steps))

    return replace(
        base,
        name=resolved_name,
        model=model,
        data=resolved_data,
        freeze_filter=freeze_filter,
        ema_decay=None,  # LoRA 微调必须关闭 EMA
        lr_schedule=lr_schedule,
        batch_size=batch_size,
        num_train_steps=num_train_steps,
        exp_name=exp_name,
        wandb_enabled=wandb_enabled,
        log_interval=log_interval,
        save_interval=effective_save_interval,
        keep_period=keep_period,
        fsdp_devices=fsdp_devices,
        seed=seed,
        overwrite=overwrite,
        assets_base_dir=assets_base_dir or str(PROJECT_DIR / "assets"),
        checkpoint_base_dir=checkpoint_base_dir or str(PROJECT_DIR / "checkpoints"),
        resume=resume,
    )


def _get_git_commit() -> str | None:
    """获取当前项目仓库的短 git commit，不可得时返回 None。"""
    try:
        out = subprocess.check_output(
            ["git", "-C", str(PROJECT_DIR), "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=3,
        ).strip()
        return out or None
    except Exception:
        return None


def manifest_path_for_train_config(train_cfg) -> Path:
    """返回训练配置清单文件路径：<checkpoint_base_dir>/<config.name>/<exp_name>.manifest.json。"""
    return Path(train_cfg.checkpoint_base_dir) / train_cfg.name / f"{train_cfg.exp_name}.manifest.json"


def manifest_path_for_checkpoint(checkpoint_dir: str | Path) -> Path | None:
    """定位 checkpoint 对应的配置清单路径。

    支持两种常见布局：
    1. 导出目录内部：<export_dir>/manifest.json（用于 merge_lora_to_pytorch 导出的 Dense JAX / PyTorch 目录）；
    2. 标准训练目录旁：<base>/<config_name>/<exp_name>.manifest.json（对应 .../<config_name>/<exp_name>/<step>）。
    对直接位于根目录或 /tmp 等浅层临时路径下的目录返回 None，避免拼出无意义路径。
    """
    ckpt = Path(checkpoint_dir).resolve()
    inside = ckpt / "manifest.json"
    if inside.is_file():
        return inside
    parent = ckpt.parent
    grandparent = parent.parent
    # 浅层路径（如 /tmp/fake_ckpt -> parent=/private/tmp）不应向上拼出 /private/tmp.manifest.json
    if parent == grandparent or parent.name in ("", "tmp", "var", "content"):
        return None
    return grandparent / f"{parent.name}.manifest.json"


def _build_manifest_payload(
    train_cfg,
    *,
    embodiment: str | None = None,
    lora_mode: str | None = None,
    freeze_vision: bool = False,
    freeze_action_projections: bool = False,
) -> dict:
    return {
        "exp_name": train_cfg.exp_name,
        "config_name": train_cfg.name,
        "embodiment": embodiment,
        "repo_id": getattr(train_cfg.data, "repo_id", None),
        "lora_mode": lora_mode,
        "freeze_vision": bool(freeze_vision),
        "freeze_action_projections": bool(freeze_action_projections),
        "discrete_state_input": bool(getattr(train_cfg.model, "discrete_state_input", False)),
        "action_horizon": int(train_cfg.model.action_horizon),
        "paligemma_variant": str(train_cfg.model.paligemma_variant),
        "action_expert_variant": str(train_cfg.model.action_expert_variant),
        "batch_size": int(train_cfg.batch_size),
        "num_train_steps": int(train_cfg.num_train_steps),
        "peak_lr": float(getattr(train_cfg.lr_schedule, "peak_lr", 0.0)),
        "decay_lr": float(getattr(train_cfg.lr_schedule, "decay_lr", 0.0)),
        "seed": int(train_cfg.seed),
        "use_delta_joint_actions": getattr(train_cfg.data, "use_delta_joint_actions", None),
        "adapt_to_pi": getattr(train_cfg.data, "adapt_to_pi", None),
        "resume": bool(train_cfg.resume),
        "started_at": datetime.now(timezone.utc).isoformat(),
        "git_commit": _get_git_commit(),
    }


def write_train_manifest(
    train_cfg,
    *,
    embodiment: str | None = None,
    lora_mode: str | None = None,
    freeze_vision: bool = False,
    freeze_action_projections: bool = False,
) -> Path:
    """将解析后的完整训练配置写入实验目录旁的 manifest JSON（--resume 时保留历史记录）。"""
    path = manifest_path_for_train_config(train_cfg)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = _build_manifest_payload(
        train_cfg,
        embodiment=embodiment,
        lora_mode=lora_mode,
        freeze_vision=freeze_vision,
        freeze_action_projections=freeze_action_projections,
    )
    if train_cfg.resume and path.is_file():
        try:
            prev = json.loads(path.read_text(encoding="utf-8"))
            history = list(prev.pop("history", []))
            history.append(prev)
            payload["history"] = history
        except Exception:
            pass
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def write_exported_manifest(
    export_dir: str | Path,
    train_cfg,
    *,
    export_type: str,
    embodiment: str | None = None,
    source_checkpoint_dir: str | Path | None = None,
    source_lora_mode: str | None = None,
) -> Path:
    """为 merge_lora_to_pytorch 导出的 Dense JAX / PyTorch 目录写入 manifest.json。"""
    out = Path(export_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    payload = _build_manifest_payload(
        train_cfg,
        embodiment=embodiment,
        lora_mode=export_type,
    )
    payload["paligemma_variant"] = "gemma_2b"
    payload["action_expert_variant"] = "gemma_300m"
    payload["source_checkpoint_dir"] = str(source_checkpoint_dir) if source_checkpoint_dir is not None else None
    payload["source_lora_mode"] = source_lora_mode
    path = out / "manifest.json"
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def validate_checkpoint_manifest(
    checkpoint_dir: str | Path,
    train_cfg,
    *,
    embodiment: str | None = None,
    allow_dense_variant_upgrade: bool = False,
) -> dict | None:
    """服务端/导出脚本加载 checkpoint 前校验配置清单，防止 discrete_state_input 等参数错配静默生效。"""
    mpath = manifest_path_for_checkpoint(checkpoint_dir)
    if mpath is None or not mpath.is_file():
        logging.warning("未找到配置清单 (%s)，按当前默认值加载（旧 checkpoint 兼容模式）。", mpath or checkpoint_dir)
        return None

    manifest = json.loads(mpath.read_text(encoding="utf-8"))
    current = {
        "discrete_state_input": bool(getattr(train_cfg.model, "discrete_state_input", False)),
        "action_horizon": int(train_cfg.model.action_horizon),
        "paligemma_variant": str(train_cfg.model.paligemma_variant),
        "action_expert_variant": str(train_cfg.model.action_expert_variant),
        "embodiment": embodiment,
        "repo_id": getattr(train_cfg.data, "repo_id", None),
    }

    keys_to_check = ["discrete_state_input", "action_horizon", "embodiment", "repo_id"]
    if not allow_dense_variant_upgrade:
        keys_to_check.extend(["paligemma_variant", "action_expert_variant"])

    mismatches = []
    for k in keys_to_check:
        expected = manifest.get(k)
        actual = current.get(k)
        if expected is not None and expected != actual:
            mismatches.append(f"{k}: manifest={expected!r}, 当前参数={actual!r}")

    if mismatches:
        raise ValueError(
            f"Checkpoint 配置清单校验失败 ({mpath})，以下字段不一致：\n  - " + "\n  - ".join(mismatches)
        )
    logging.info("已通过配置清单校验: %s (discrete_state_input=%s)", mpath, current["discrete_state_input"])
    return manifest
