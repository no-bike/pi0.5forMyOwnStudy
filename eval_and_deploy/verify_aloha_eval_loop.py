"""ALOHA-Sim 官方配方变换与关节跟踪自检工具。

支持两类核心核验（注意：校验范围严格限定于已实际执行的项目）：
1. --check-transforms：离线验证官方 LeRobotAlohaDataConfig 的 AlohaInputs/AlohaOutputs
   （adapt_to_pi=True、绝对关节动作、cam_high CHW->HWC）往返数值一致性（误差 < 1e-5）。
2. --check-sim-env：在 gym_aloha 仿真环境中开环回放示范动作序列（episode 0），
   核对 14 维绝对关节控制顺序、正负号、步进与观测通道一致性（不包含已知高成功率闭环策略验证，
   因为 gym-aloha 包本身不内置脚本策略模块；完整闭环验证请使用 serve_act_baseline.py）。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

PROJECT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))


def verify_official_aloha_transforms(embodiment: str = "aloha_sim_transfer_cube") -> dict:
    """离线验证官方对齐配方（adapt_to_pi=True + 绝对关节动作 + horizon=50）的端到端数值一致性。"""
    from openpi.policies import aloha_policy
    from eval_and_deploy.eval_aloha_sim import build_aloha_policy_obs
    from train_config import build_train_config

    cfg = build_train_config(
        exp_name="verify_aloha_recipe",
        embodiment=embodiment,
        batch_size=1,
        num_train_steps=1,
    )
    data_cfg = cfg.data.create(cfg.assets_dirs, cfg.model)

    rng = np.random.default_rng(0)
    raw_img_hwc = rng.integers(0, 256, size=(224, 224, 3), dtype=np.uint8)
    raw_state = rng.uniform(-0.8, 0.8, size=(14,)).astype(np.float32)
    raw_state[[6, 13]] = np.array([0.45, 0.72], dtype=np.float32)
    raw_actions = rng.uniform(-0.8, 0.8, size=(cfg.model.action_horizon, 14)).astype(np.float32)
    raw_actions[:, [6, 13]] = rng.uniform(0.05, 0.95, size=(cfg.model.action_horizon, 2)).astype(np.float32)

    obs = build_aloha_policy_obs(raw_img_hwc, raw_state, "Transfer cube", obs_format="aloha_official")
    obs["actions"] = raw_actions.copy()

    inp_fn = aloha_policy.AlohaInputs(adapt_to_pi=True)
    out_fn = aloha_policy.AlohaOutputs(adapt_to_pi=True)

    encoded = inp_fn(obs)
    # 验证 cam_high 正确映射至 base_0_rgb 且从 CHW 还原为 HWC
    img_err = int(np.max(np.abs(encoded["image"]["base_0_rgb"].astype(np.int32) - raw_img_hwc.astype(np.int32))))
    if img_err != 0:
        raise AssertionError(f"图像 CHW->HWC 往返不一致: max_err={img_err}")
    if not bool(encoded["image_mask"]["base_0_rgb"]):
        raise AssertionError("base_0_rgb image_mask 应为 True")
    if bool(encoded["image_mask"]["left_wrist_0_rgb"]) or bool(encoded["image_mask"]["right_wrist_0_rgb"]):
        raise AssertionError("单顶视模式下缺失的腕部相机 image_mask 应为 False")

    # 验证动作经过 AlohaInputs(_encode_actions_inv) -> AlohaOutputs(_encode_actions) 严格无损
    padded_actions = np.zeros((cfg.model.action_horizon, 32), dtype=np.float32)
    padded_actions[:, :14] = encoded["actions"]
    decoded_actions = out_fn({"actions": padded_actions})["actions"]
    action_roundtrip_err = float(np.max(np.abs(decoded_actions - raw_actions)))
    if action_roundtrip_err > 1e-5:
        raise AssertionError(f"adapt_to_pi=True 动作往返误差过大: {action_roundtrip_err:.2e}")

    # 验证配置不含 DeltaActions（确保对齐官方 use_delta_joint_actions=False）
    transform_names = [type(t).__name__ for t in data_cfg.data_transforms.inputs]
    if "DeltaActions" in transform_names:
        raise AssertionError(f"官方对齐配方不应包含 DeltaActions，实际 transforms: {transform_names}")

    result = {
        "embodiment": embodiment,
        "repo_id": data_cfg.repo_id,
        "action_horizon": cfg.model.action_horizon,
        "input_transforms": transform_names,
        "image_roundtrip_max_err": img_err,
        "action_roundtrip_max_err": action_roundtrip_err,
        "passed": True,
    }
    return result


def verify_aloha_sim_with_expert_replay(
    task: str = "gym_aloha/AlohaTransferCube-v0",
    max_steps: int = 400,
    seed: int = 7,
    replay_actions_npz: str | None = None,
    output_json: str | None = None,
) -> dict:
    """在真实 gym_aloha 仿真器中回放示范动作序列，核对关节顺序、符号与环境步进一致性。

    说明：未实现脚本策略分支（gym-aloha 包本身不带脚本策略模块）；若需用已知高成功率策略
    端到端验证闭环评测环，请使用 eval_and_deploy/serve_act_baseline.py。
    """
    import gym_aloha  # noqa: F401
    import gymnasium

    env = gymnasium.make(task, obs_type="pixels_agent_pos")
    rng = np.random.default_rng(seed)
    mode_used = "expert_action_tracking_replay"
    repo_id = (
        "lerobot/aloha_sim_transfer_cube_human"
        if "TransferCube" in task
        else "lerobot/aloha_sim_insertion_human"
    )
    if replay_actions_npz and Path(replay_actions_npz).is_file():
        npz = np.load(replay_actions_npz)
        ep0_actions = [np.asarray(x, dtype=np.float32) for x in npz["actions"]]
        ep0_states = [np.asarray(x, dtype=np.float32) for x in npz["states"]]
    else:
        from datasets import load_dataset

        ds = load_dataset(repo_id, split="train", streaming=True)
        ep0_actions = []
        ep0_states = []
        for row in ds:
            if int(row["episode_index"]) != 0:
                if ep0_actions:
                    break
                continue
            ep0_actions.append(np.asarray(row["action"], dtype=np.float32))
            ep0_states.append(np.asarray(row["observation.state"], dtype=np.float32))

    if not ep0_actions:
        raise RuntimeError(f"未能读取到 episode 0 动作序列 (repo={repo_id}, npz={replay_actions_npz})")

    gym_obs, _ = env.reset(seed=int(rng.integers(0, 2**31 - 1)))
    joint_track_errs = []
    max_r = 0.0
    for step_idx, act in enumerate(ep0_actions[:max_steps]):
        gym_obs, reward, terminated, truncated, _ = env.step(act)
        max_r = max(max_r, float(reward))
        if step_idx + 1 < len(ep0_states):
            err = float(
                np.mean(np.abs(np.asarray(gym_obs["agent_pos"], dtype=np.float32) - ep0_states[step_idx + 1]))
            )
            joint_track_errs.append(err)
        if terminated or truncated:
            break
    mean_joint_err = float(np.mean(joint_track_errs)) if joint_track_errs else 0.0
    env.close()
    result = {
        "task": task,
        "mode": mode_used,
        "repo_id": repo_id,
        "replayed_steps": len(ep0_actions[:max_steps]),
        "mean_joint_tracking_mae_rad": round(mean_joint_err, 4),
        "obs_image_shape": list(gym_obs["pixels"]["top"].shape),
        "obs_state_dim": int(len(gym_obs["agent_pos"])),
        "max_rewards": [max_r],
        "note": (
            "示范动作回放仅用于排除 14 维绝对关节顺序、正负号、步进与观测通道错误；"
            "不替代已知高成功率策略的闭环成功判定验证。"
        ),
        "passed": mean_joint_err < 0.25 and len(gym_obs["agent_pos"]) == 14,
    }
    if output_json:
        Path(output_json).parent.mkdir(parents=True, exist_ok=True)
        Path(output_json).write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return result


def parse_args():
    parser = argparse.ArgumentParser(description="ALOHA-Sim 官方配方变换与仿真评测环自检工具")
    parser.add_argument("--check-transforms", action="store_true", help="离线验证官方 AlohaInputs/AlohaOutputs 数值往返")
    parser.add_argument("--check-sim-env", action="store_true", help="在 gym_aloha 仿真器中验证环境步进与动作坐标系")
    parser.add_argument(
        "--embodiment",
        default="aloha_sim_transfer_cube",
        choices=("aloha_sim_transfer_cube", "aloha_sim_insertion"),
    )
    parser.add_argument("--task", default="gym_aloha/AlohaTransferCube-v0")
    parser.add_argument("--max-steps", type=int, default=300)
    parser.add_argument("--replay-actions-npz", default=None, help="可选：预先导出的专家 episode 0 npz 文件（避免 aloha_venv 依赖 datasets）")
    parser.add_argument("--output-json", default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    if not args.check_transforms and not args.check_sim_env:
        args.check_transforms = True

    report = {}
    if args.check_transforms:
        report["transforms_check"] = verify_official_aloha_transforms(args.embodiment)
    if args.check_sim_env:
        report["sim_env_check"] = verify_aloha_sim_with_expert_replay(
            task=args.task,
            max_steps=args.max_steps,
            replay_actions_npz=args.replay_actions_npz,
            output_json=args.output_json,
        )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if args.check_transforms and not report["transforms_check"]["passed"]:
        raise SystemExit(1)
    if args.check_sim_env and not report["sim_env_check"]["passed"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
