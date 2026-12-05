"""将 LeRobot 官方预训练 ACT 基线包装为 OpenPI WebSocket 策略服务，用于端到端验证 eval_aloha_sim.py 评测环。

用法示例（在独立 /content/act_venv 环境中启动，客户端沿用 /content/aloha_venv）：
  python eval_and_deploy/serve_act_baseline.py \
    --pretrained lerobot/act_aloha_sim_transfer_cube_human \
    --port 8016

客户端评测命令（保持 480x640 原图、300 步环境注册上限与整块 100 步执行）：
  python eval_and_deploy/eval_aloha_sim.py \
    --host 127.0.0.1 --port 8016 \
    --task gym_aloha/AlohaTransferCube-v0 \
    --num-episodes 50 --max-steps 300 --replan-steps 100 \
    --resize-size 0 --seed 7 --obs-format aloha_official
"""

from __future__ import annotations

import argparse
import inspect
import logging
import re
import socket
from typing import Any

import numpy as np


def _parse_version_tuple(ver: str) -> tuple[int, int, int]:
    nums = [int(x) for x in re.findall(r"\d+", ver)[:3]]
    while len(nums) < 3:
        nums.append(0)
    return (nums[0], nums[1], nums[2])


def _load_act_policy_and_processors(pretrained: str, device: str):
    """按 LeRobot 主版本号显式分支加载 ACTPolicy 与对应的前/后处理器，杜绝 hasattr 误判归一化。"""
    import lerobot
    import torch

    ver_str = getattr(lerobot, "__version__", "0.0.0")
    ver_tuple = _parse_version_tuple(ver_str)

    policy_cls = None
    for mod_path, cls_name in (
        ("lerobot.policies.act.modeling_act", "ACTPolicy"),
        ("lerobot.common.policies.act.modeling_act", "ACTPolicy"),
        ("lerobot.common.policies.act.modeling_act", "ACT"),
    ):
        try:
            mod = __import__(mod_path, fromlist=[cls_name])
            policy_cls = getattr(mod, cls_name)
            break
        except Exception:
            continue
    if policy_cls is None:
        raise ImportError("未能导入 LeRobot 的 ACTPolicy 类，请在独立 act_venv 中安装 lerobot。")

    policy = policy_cls.from_pretrained(pretrained)
    policy.eval()
    policy.to(torch.device(device))

    preprocessor = None
    postprocessor = None
    if ver_tuple >= (0, 4, 0):
        # LeRobot >= 0.4.0（含 0.4.4 / 0.7.0 / main）：归一化移出策略类，必须通过 make_pre_post_processors 构建管线
        make_fn = None
        for mod_path in ("lerobot.policies.factory", "lerobot.policies"):
            try:
                mod = __import__(mod_path, fromlist=["make_pre_post_processors"])
                make_fn = getattr(mod, "make_pre_post_processors")
                break
            except Exception:
                continue
        if make_fn is None:
            raise ImportError(
                f"检测到 LeRobot {ver_str} (>= 0.4.0)，但未能导入 make_pre_post_processors，无法保证动作反归一化正确。"
            )
        sig = inspect.signature(make_fn)
        extra_kwargs: dict[str, Any] = {}
        if "preprocessor_overrides" in sig.parameters:
            extra_kwargs["preprocessor_overrides"] = {"device_processor": {"device": str(device)}}
        if "pretrained_path" in sig.parameters:
            preprocessor, postprocessor = make_fn(policy.config, pretrained_path=pretrained, **extra_kwargs)
        else:
            preprocessor, postprocessor = make_fn(policy.config, pretrained, **extra_kwargs)
        mode = "v0.4+_external_processors"
    elif ver_tuple >= (0, 3, 2):
        # LeRobot 0.3.2–0.3.3：predict_action_chunk 内部已自带归一化与反归一化，外层严禁重复调用
        mode = "v0.3.2_internal_chunk"
    else:
        # LeRobot < 0.3.2（含 0.1.0）：走 reset() + select_action 循环（内部自带归一化）
        mode = "v0.1_select_action_loop"

    logging.info(
        "已加载 LeRobot ACTPolicy: version=%s, mode=%s, pretrained=%s",
        ver_str,
        mode,
        pretrained,
    )
    return policy, preprocessor, postprocessor, mode, ver_str


class ActWebsocketAdapter:
    """将 LeRobot ACTPolicy 适配为 OpenPI WebsocketPolicyServer 所需的 infer(obs) 接口。"""

    def __init__(self, pretrained: str, device: str = "cuda"):
        import torch

        self.pretrained = pretrained
        self.device = torch.device(device if (device != "cuda" or torch.cuda.is_available()) else "cpu")
        self.policy, self.preprocessor, self.postprocessor, self.mode, self.lerobot_version = (
            _load_act_policy_and_processors(pretrained, str(self.device))
        )
        self.chunk_size = int(getattr(self.policy.config, "chunk_size", 100))
        self.metadata = {
            "policy_type": "lerobot_act_baseline",
            "pretrained": pretrained,
            "lerobot_version": self.lerobot_version,
            "adapter_mode": self.mode,
            "chunk_size": self.chunk_size,
            "obs_format": "aloha_official",
        }

    def infer(self, obs: dict[str, Any]) -> dict[str, Any]:
        """输入原始 ALOHA 观测（cam_high uint8[3,H,W], state float32[14]），返回反归一化后的 [chunk_size, 14] 动作。"""
        import torch

        state_np = np.asarray(obs["state"], dtype=np.float32)
        img_chw = np.asarray(obs["images"]["cam_high"])
        if img_chw.ndim != 3:
            raise ValueError(f"期望 cam_high 为 3 维 [C,H,W]，实际形状: {img_chw.shape}")
        if img_chw.shape[0] != 3 and img_chw.shape[-1] == 3:
            img_chw = np.transpose(img_chw, (2, 0, 1))
        img_float = (
            img_chw.astype(np.float32) / 255.0
            if np.issubdtype(img_chw.dtype, np.integer)
            else img_chw.astype(np.float32)
        )

        batch = {
            "observation.state": torch.from_numpy(state_np).unsqueeze(0).to(self.device),
            "observation.images.top": torch.from_numpy(img_float).unsqueeze(0).to(self.device),
        }

        with torch.inference_mode():
            if self.mode == "v0.4+_external_processors":
                # DataProcessorPipeline 含 AddBatchDimensionProcessorStep，直接传未扩维单帧张量
                raw_obs = {
                    "observation.state": torch.from_numpy(state_np),
                    "observation.images.top": torch.from_numpy(img_float),
                }
                proc_obs = self.preprocessor(raw_obs)
                chunk = self.policy.predict_action_chunk(proc_obs)
                # 兼容 postprocessor 接受 Tensor 或 {"action": Tensor} 两种签名
                try:
                    post_out = self.postprocessor(chunk)
                except Exception:
                    post_out = self.postprocessor({"action": chunk})
                actions = post_out["action"] if isinstance(post_out, dict) else post_out
                actions_np = actions.squeeze(0).detach().cpu().numpy().astype(np.float32)
            elif self.mode == "v0.3.2_internal_chunk":
                actions = self.policy.predict_action_chunk(batch)
                actions_np = actions.squeeze(0).detach().cpu().numpy().astype(np.float32)
            else:
                self.policy.reset()
                chunk_list = []
                for _ in range(self.chunk_size):
                    act = self.policy.select_action(batch)
                    chunk_list.append(act.squeeze(0).detach().cpu().numpy().astype(np.float32))
                actions_np = np.stack(chunk_list, axis=0)

        return {"actions": actions_np}


def parse_args():
    parser = argparse.ArgumentParser(description="启动 LeRobot ACT 官方基线 WebSocket 策略服务")
    parser.add_argument(
        "--pretrained",
        default="lerobot/act_aloha_sim_transfer_cube_human",
        help="Hugging Face 预训练 ACT 模型 ID 或本地路径",
    )
    parser.add_argument("--device", default="cuda", help="推理设备（cuda 或 cpu）")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8016)
    return parser.parse_args()


def main():
    logging.basicConfig(level=logging.INFO, force=True)
    args = parse_args()

    from openpi.serving import websocket_policy_server

    adapter = ActWebsocketAdapter(args.pretrained, device=args.device)
    logging.info(
        "ACT 基线策略服务启动在 %s:%d (host=%s, pretrained=%s, mode=%s, chunk_size=%d)",
        args.host,
        args.port,
        socket.gethostname(),
        args.pretrained,
        adapter.mode,
        adapter.chunk_size,
    )
    server = websocket_policy_server.WebsocketPolicyServer(
        policy=adapter,
        host=args.host,
        port=args.port,
        metadata=adapter.metadata,
    )
    server.serve_forever()


if __name__ == "__main__":
    main()
