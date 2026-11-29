"""跨本体通用 DataTransform 与 DataConfigFactory：将任意自由度/相机布局的机器人适配到 π0.5。"""

from __future__ import annotations

from collections.abc import Sequence
import dataclasses
import pathlib

import einops
import numpy as np
from typing_extensions import override

from custom_embodiment.robot_spec import EmbodimentSpec, PI05_CAMERA_SLOTS
from openpi import transforms as _transforms
from openpi.models import model as _model
from openpi.training import config as _config


def _parse_rgb_uint8_hwc(image) -> np.ndarray:
    """将 LeRobot 默认的 float32 CHW 或常见 HWC 图像统一转为 uint8 (H, W, 3)。"""
    arr = np.asarray(image)
    if np.issubdtype(arr.dtype, np.floating):
        # 兼容 [0, 1] 浮点图像与 [0, 255] 浮点图像
        scale = 255.0 if arr.max(initial=0.0) <= 1.0 + 1e-3 else 1.0
        arr = np.clip(arr * scale, 0.0, 255.0).astype(np.uint8)
    else:
        arr = arr.astype(np.uint8)
    if arr.ndim != 3:
        raise ValueError(f"图像必须是 3 维数组，当前形状为 {arr.shape}")
    if arr.shape[0] == 3 and arr.shape[-1] != 3:
        arr = einops.rearrange(arr, "c h w -> h w c")
    if arr.shape[-1] != 3:
        raise ValueError(f"期望 RGB 3 通道图像，当前形状为 {arr.shape}")
    return arr


@dataclasses.dataclass(frozen=True)
class GenericEmbodimentInputs(_transforms.DataTransformFn):
    """将统一重打包后的本体观测转换为 π0.5 标准模型输入字典。"""

    spec: EmbodimentSpec
    model_type: _model.ModelType

    def __call__(self, data: dict) -> dict:
        state = np.asarray(data["state"], dtype=np.float32)
        if state.shape[-1] != self.spec.state_dim:
            raise ValueError(
                f"[{self.spec.name}] state 最后一维应为 {self.spec.state_dim}，实际为 {state.shape[-1]}"
            )

        raw_images = data["images"]
        if "base_0_rgb" not in raw_images:
            raise KeyError(f"[{self.spec.name}] 输入缺少主视角图像 'base_0_rgb'")

        base_img = _parse_rgb_uint8_hwc(raw_images["base_0_rgb"])
        images: dict[str, np.ndarray] = {}
        image_mask: dict[str, np.bool_] = {}

        for slot in PI05_CAMERA_SLOTS:
            if slot in raw_images and raw_images[slot] is not None:
                images[slot] = _parse_rgb_uint8_hwc(raw_images[slot])
                image_mask[slot] = np.True_
            else:
                # 缺失的腕部视角用全零图像填充，并在 pi0/pi0.5 中将 mask 置为 False
                images[slot] = np.zeros_like(base_img)
                image_mask[slot] = np.True_ if self.model_type == _model.ModelType.PI0_FAST else np.False_

        inputs: dict = {
            "state": state,
            "image": images,
            "image_mask": image_mask,
        }

        if "actions" in data:
            actions = np.asarray(data["actions"], dtype=np.float32)
            if actions.shape[-1] != self.spec.action_dim:
                raise ValueError(
                    f"[{self.spec.name}] actions 最后一维应为 {self.spec.action_dim}，实际为 {actions.shape[-1]}"
                )
            inputs["actions"] = actions

        if "prompt" in data:
            inputs["prompt"] = data["prompt"]
        elif self.spec.default_prompt is not None:
            inputs["prompt"] = self.spec.default_prompt

        return inputs


@dataclasses.dataclass(frozen=True)
class GenericEmbodimentOutputs(_transforms.DataTransformFn):
    """推理输出阶段：将 π0.5 32 维填充动作精确裁回当前机器人的 action_dim。"""

    action_dim: int

    def __call__(self, data: dict) -> dict:
        return {"actions": np.asarray(data["actions"][..., : self.action_dim])}


@dataclasses.dataclass(frozen=True)
class GenericLeRobotDataConfig(_config.DataConfigFactory):
    """根据 EmbodimentSpec 动态生成训练与推理一致的数据流水线配置。"""

    spec: EmbodimentSpec = dataclasses.field(
        default_factory=lambda: EmbodimentSpec(
            name="default_custom",
            repo_id="custom/dataset",
            state_dim=6,
            action_dim=6,
            action_horizon=10,
            camera_map={"base_0_rgb": "observation.images.top"},
        )
    )

    @override
    def create(self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig) -> _config.DataConfig:
        repack_struct: dict = {
            "images": dict(self.spec.camera_map),
            "state": self.spec.state_key,
            "actions": self.spec.action_key,
        }
        if self.spec.prompt_key is not None:
            repack_struct["prompt"] = self.spec.prompt_key
        elif self.spec.prompt_from_task:
            repack_struct["prompt"] = "prompt"

        repack_transforms = _transforms.Group(inputs=[_transforms.RepackTransform(repack_struct)])

        data_transforms = _transforms.Group(
            inputs=[GenericEmbodimentInputs(spec=self.spec, model_type=model_config.model_type)],
            outputs=[GenericEmbodimentOutputs(action_dim=self.spec.action_dim)],
        )

        # 若本体使用绝对关节动作，则在训练时自动转 Delta，推理输出时自动逆变换回绝对动作
        if self.spec.delta_action_mask is not None:
            mask = list(self.spec.delta_action_mask)
            data_transforms = data_transforms.push(
                inputs=[_transforms.DeltaActions(mask)],
                outputs=[_transforms.AbsoluteActions(mask)],
            )

        model_transforms = _config.ModelTransformFactory(default_prompt=self.spec.default_prompt)(model_config)
        action_sequence_keys: Sequence[str] = (self.spec.action_key,)

        base_cfg = dataclasses.replace(
            self.create_base_config(assets_dirs, model_config),
            repo_id=self.spec.repo_id,
            asset_id=self.spec.repo_id,
            prompt_from_task=self.spec.prompt_from_task,
        )
        return dataclasses.replace(
            base_cfg,
            repack_transforms=repack_transforms,
            data_transforms=data_transforms,
            model_transforms=model_transforms,
            action_sequence_keys=action_sequence_keys,
        )


def build_embodiment_data_config(spec: EmbodimentSpec) -> GenericLeRobotDataConfig:
    """便捷构造函数：由 EmbodimentSpec 生成可直接传给 TrainConfig.data 的工厂对象。"""
    return GenericLeRobotDataConfig(
        repo_id=spec.repo_id,
        base_config=_config.DataConfig(prompt_from_task=spec.prompt_from_task),
        spec=spec,
    )
