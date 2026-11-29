"""声明式机器人本体规范：统一描述不同自由度、相机视角与动作空间的具身平台。"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path


PI05_CAMERA_SLOTS: tuple[str, str, str] = ("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb")


@dataclass(frozen=True)
class EmbodimentSpec:
    """描述单个机器人本体的观测、动作与数据映射规范。"""

    name: str
    repo_id: str
    state_dim: int
    action_dim: int
    action_horizon: int
    camera_map: dict[str, str]
    state_key: str = "observation.state"
    action_key: str = "action"
    prompt_key: str | None = None
    prompt_from_task: bool = True
    default_prompt: str | None = None
    # 若数据集提供绝对关节目标，则通过布尔掩码指定哪些维度转为相对 Delta（夹爪通常保持 False）
    delta_action_mask: tuple[bool, ...] | None = None

    def __post_init__(self):
        invalid_slots = set(self.camera_map) - set(PI05_CAMERA_SLOTS)
        if invalid_slots:
            raise ValueError(f"camera_map 含无效视觉槽位 {invalid_slots}，仅允许 {PI05_CAMERA_SLOTS}")
        if "base_0_rgb" not in self.camera_map:
            raise ValueError("camera_map 至少需要提供主视角 'base_0_rgb'。")
        if self.state_dim <= 0 or self.action_dim <= 0:
            raise ValueError(f"state_dim/action_dim 必须为正整数，当前为 {self.state_dim}/{self.action_dim}")
        if self.delta_action_mask is not None and len(self.delta_action_mask) != self.action_dim:
            raise ValueError(
                f"delta_action_mask 长度 ({len(self.delta_action_mask)}) 必须等于 action_dim ({self.action_dim})"
            )


# 内置 3 套开箱即用的跨本体预设（可直接拉取 HuggingFace 公开 LeRobot 数据集微调）
BUILTIN_EMBODIMENTS: dict[str, EmbodimentSpec] = {
    "libero_franka": EmbodimentSpec(
        name="libero_franka",
        repo_id="physical-intelligence/libero",
        state_dim=8,
        action_dim=7,
        action_horizon=10,
        state_key="state",
        action_key="actions",
        prompt_key="prompt",
        prompt_from_task=True,
        camera_map={
            "base_0_rgb": "image",
            "left_wrist_0_rgb": "wrist_image",
        },
        delta_action_mask=None,  # LIBERO 原始动作已经是 delta
    ),
    "aloha_bimanual": EmbodimentSpec(
        name="aloha_bimanual",
        repo_id="lerobot/aloha_sim_insertion_human",
        state_dim=14,
        action_dim=14,
        action_horizon=25,
        state_key="observation.state",
        action_key="action",
        prompt_from_task=True,
        default_prompt="insert the peg into the socket",
        camera_map={
            "base_0_rgb": "observation.images.top",
        },
        # 14-DoF 双臂：左臂 6 关节 delta + 1 夹爪绝对 + 右臂 6 关节 delta + 1 夹爪绝对
        delta_action_mask=(
            True, True, True, True, True, True, False,
            True, True, True, True, True, True, False,
        ),
    ),
    "aloha_bimanual_3cam": EmbodimentSpec(
        name="aloha_bimanual_3cam",
        repo_id="lerobot/aloha_static_cups_open",
        state_dim=14,
        action_dim=14,
        action_horizon=25,
        state_key="observation.state",
        action_key="action",
        prompt_from_task=True,
        default_prompt="open the cup lid with both arms",
        camera_map={
            "base_0_rgb": "observation.images.cam_high",
            "left_wrist_0_rgb": "observation.images.cam_left_wrist",
            "right_wrist_0_rgb": "observation.images.cam_right_wrist",
        },
        delta_action_mask=(
            True, True, True, True, True, True, False,
            True, True, True, True, True, True, False,
        ),
    ),
    "so100_single_arm": EmbodimentSpec(
        name="so100_single_arm",
        repo_id="lerobot/svla_so100_pickplace",
        state_dim=6,
        action_dim=6,
        action_horizon=15,
        state_key="observation.state",
        action_key="action",
        prompt_from_task=True,
        default_prompt="pick up the object and place it into the target container",
        camera_map={
            "base_0_rgb": "observation.images.top",
            "left_wrist_0_rgb": "observation.images.wrist",
        },
        # 6-DoF 低成本机械臂：前 5 个关节转为 delta，第 6 维夹爪保持绝对值
        delta_action_mask=(True, True, True, True, True, False),
    ),
}


def load_embodiment_spec(
    name_or_path: str,
    *,
    repo_id_override: str | None = None,
    action_horizon_override: int | None = None,
) -> EmbodimentSpec:
    """从内置预设名或外部 JSON 文件加载本体规范，并支持命令行覆盖 repo_id / action_horizon。"""
    if name_or_path in BUILTIN_EMBODIMENTS:
        spec = BUILTIN_EMBODIMENTS[name_or_path]
    else:
        path = Path(name_or_path)
        if not path.is_file():
            raise ValueError(
                f"未知本体预设或配置文件不存在: '{name_or_path}'。内置预设: {tuple(BUILTIN_EMBODIMENTS)}"
            )
        raw = json.loads(path.read_text(encoding="utf-8"))
        mask = tuple(bool(x) for x in raw["delta_action_mask"]) if raw.get("delta_action_mask") is not None else None
        spec = EmbodimentSpec(
            name=raw["name"],
            repo_id=raw["repo_id"],
            state_dim=int(raw["state_dim"]),
            action_dim=int(raw["action_dim"]),
            action_horizon=int(raw.get("action_horizon", 10)),
            camera_map=dict(raw["camera_map"]),
            state_key=raw.get("state_key", "observation.state"),
            action_key=raw.get("action_key", "action"),
            prompt_key=raw.get("prompt_key"),
            prompt_from_task=bool(raw.get("prompt_from_task", True)),
            default_prompt=raw.get("default_prompt"),
            delta_action_mask=mask,
        )

    if repo_id_override is not None or action_horizon_override is not None:
        spec = EmbodimentSpec(
            name=spec.name,
            repo_id=repo_id_override or spec.repo_id,
            state_dim=spec.state_dim,
            action_dim=spec.action_dim,
            action_horizon=action_horizon_override or spec.action_horizon,
            camera_map=dict(spec.camera_map),
            state_key=spec.state_key,
            action_key=spec.action_key,
            prompt_key=spec.prompt_key,
            prompt_from_task=spec.prompt_from_task,
            default_prompt=spec.default_prompt,
            delta_action_mask=spec.delta_action_mask,
        )
    return spec
