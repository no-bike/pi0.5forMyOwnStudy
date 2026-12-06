"""ALOHA-Sim 双臂闭环仿真评测脚本（gym_aloha / MuJoCo）：统计成功率、阶段奖励、推理延迟与控制频率。"""

from __future__ import annotations

import argparse
import collections
from dataclasses import asdict, dataclass
import json
import logging
import math
from pathlib import Path
import sys
import time

import numpy as np

PROJECT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from eval_and_deploy.eval_libero import EpisodeRecord, EvalMetricsTracker


TASK_DEFAULT_PROMPTS: dict[str, str] = {
    "gym_aloha/AlohaInsertion-v0": "Insert the peg into the socket",
    "gym_aloha/AlohaTransferCube-v0": "Transfer cube",
}


def compute_wilson_ci95(successes: int, total: int) -> tuple[float, float]:
    """计算二项分布成功率的 95% Wilson 置信区间（返回百分比下界、上界）。"""
    if total <= 0:
        return (0.0, 0.0)
    z = 1.959963984540054
    p = successes / total
    denom = 1.0 + (z * z) / total
    center = (p + (z * z) / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * total)) / total)) / denom
    low = max(0.0, center - half) * 100.0
    high = min(1.0, center + half) * 100.0
    return (round(low, 2), round(high, 2))


def summarize_reward_distribution(max_rewards: list[float]) -> dict[str, int]:
    """统计各阶段最高奖励（0/1/2/3/4）的局数分布。"""
    dist = {str(k): 0 for k in range(5)}
    for r in max_rewards:
        key = str(int(round(r)))
        dist[key] = dist.get(key, 0) + 1
    return dist


def build_aloha_policy_obs(
    img_hwc: np.ndarray,
    state: np.ndarray,
    prompt: str,
    *,
    obs_format: str,
) -> dict:
    """按服务端期望格式封装 ALOHA 观测：official 使用 cam_high + CHW，custom 使用 base_0_rgb + HWC。"""
    if obs_format == "aloha_official":
        img_chw = np.transpose(img_hwc, (2, 0, 1))
        return {
            "images": {"cam_high": img_chw},
            "state": np.asarray(state, dtype=np.float32),
            "prompt": prompt,
        }
    return {
        "images": {"base_0_rgb": img_hwc},
        "state": np.asarray(state, dtype=np.float32),
        "prompt": prompt,
    }


def run_aloha_sim_eval(args) -> dict:
    """连接 WebSocket 策略服务，在 gym_aloha MuJoCo 仿真器中执行多轮闭环评测。"""
    import gym_aloha  # noqa: F401
    import gymnasium
    import imageio
    from openpi_client import image_tools
    from openpi_client import websocket_client_policy as _websocket_client_policy
    import tqdm

    out_dir = Path(args.output_dir)
    video_dir = out_dir / "videos"
    video_dir.mkdir(parents=True, exist_ok=True)

    client = _websocket_client_policy.WebsocketClientPolicy(args.host, args.port)
    metadata = client.get_server_metadata() or {}
    resolved_obs_format = (
        metadata.get("obs_format", "custom") if args.obs_format == "auto" else args.obs_format
    )
    logging.info("ALOHA-Sim 评测观测格式: %s (server metadata=%s)", resolved_obs_format, metadata)
    prompt = args.prompt or TASK_DEFAULT_PROMPTS.get(args.task, "perform bimanual manipulation")

    tracker = EvalMetricsTracker(
        exp_label=args.exp_label,
        task_suite=args.task,
        replan_steps=args.replan_steps,
        num_steps_denoise=metadata.get("num_steps"),
    )

    env_override_steps = int(getattr(args, "env_max_episode_steps", 0) or 0)
    if env_override_steps <= 0 and getattr(args, "override_env_max_steps", False):
        env_override_steps = int(args.max_steps)

    make_kwargs: dict = {"obs_type": "pixels_agent_pos"}
    if env_override_steps > 0:
        make_kwargs["max_episode_steps"] = env_override_steps
    env = gymnasium.make(args.task, **make_kwargs)
    env_max_steps = getattr(getattr(env, "spec", None), "max_episode_steps", None)
    if env_override_steps > 0:
        wrapper_max = getattr(env, "_max_episode_steps", None)
        env_max_steps = int(wrapper_max) if wrapper_max is not None else env_override_steps
    effective_max_steps = min(args.max_steps, env_max_steps) if env_max_steps is not None else args.max_steps
    logging.info(
        "ALOHA-Sim 环境 max_episode_steps=%s (env_override=%d), CLI --max-steps=%d, 实际生效每局上限=%d",
        env_max_steps,
        env_override_steps,
        args.max_steps,
        effective_max_steps,
    )
    rng = np.random.default_rng(args.seed)
    max_rewards: list[float] = []
    episode_steps: list[int] = []
    stage_reach_steps: list[dict[str, int]] = []

    for episode_idx in tqdm.tqdm(range(args.num_episodes), desc=f"ALOHA-Sim[{args.task}]"):
        ep_seed = int(rng.integers(0, 2**31 - 1))
        gym_obs, _ = env.reset(seed=ep_seed)
        action_plan: collections.deque = collections.deque()

        done = False
        max_reward = 0.0
        is_success = False
        steps = 0
        ep_stage_reach: dict[str, int] = {"1": -1, "2": -1, "3": -1, "4": -1}
        replay_images = []
        ep_client_ms: list[float] = []
        ep_server_ms: list[float] = []
        error_msg = None

        while not done and steps < args.max_steps:
            try:
                raw_img = gym_obs["pixels"]["top"]
                if args.resize_size and args.resize_size > 0:
                    img = image_tools.convert_to_uint8(
                        image_tools.resize_with_pad(raw_img, args.resize_size, args.resize_size)
                    )
                else:
                    # --resize-size 0 表示保持环境原始分辨率（例如 ACT 基线所需的 480x640 原图）
                    img = image_tools.convert_to_uint8(raw_img)
                replay_images.append(img)

                if not action_plan:
                    element = build_aloha_policy_obs(
                        img,
                        gym_obs["agent_pos"],
                        prompt,
                        obs_format=resolved_obs_format,
                    )
                    t0 = time.perf_counter()
                    response = client.infer(element)
                    ep_client_ms.append((time.perf_counter() - t0) * 1000.0)
                    if isinstance(response.get("policy_timing"), dict) and "infer_ms" in response["policy_timing"]:
                        ep_server_ms.append(float(response["policy_timing"]["infer_ms"]))

                    action_chunk = response["actions"]
                    if len(action_chunk) < args.replan_steps:
                        raise ValueError(
                            f"replan_steps={args.replan_steps} 大于策略输出长度 {len(action_chunk)}"
                        )
                    action_plan.extend(action_chunk[: args.replan_steps])

                action = np.asarray(action_plan.popleft(), dtype=np.float32)
                gym_obs, reward, terminated, truncated, info = env.step(action)
                steps += 1
                r_val = float(reward)
                max_reward = max(max_reward, r_val)
                for st in (1, 2, 3, 4):
                    if ep_stage_reach[str(st)] == -1 and r_val >= st:
                        ep_stage_reach[str(st)] = steps
                if bool(info.get("is_success", False)) or max_reward >= args.success_reward_threshold:
                    is_success = True
                    if ep_stage_reach["4"] == -1:
                        ep_stage_reach["4"] = steps
                done = bool(terminated or truncated or is_success)
            except Exception as exc:
                error_msg = str(exc)
                logging.exception("ALOHA-Sim 评测异常: ep=%d", episode_idx)
                break

        max_rewards.append(max_reward)
        episode_steps.append(steps)
        stage_reach_steps.append(ep_stage_reach)
        video_path_str = None
        save_vid = (
            args.save_video_mode == "all"
            or (args.save_video_mode == "failures_only" and not is_success)
            or (args.save_video_mode == "sample" and (episode_idx < 3 or is_success or max_reward >= 1.0))
        )
        if replay_images and save_vid:
            suffix = f"success_r{int(max_reward)}" if is_success else f"fail_r{int(max_reward)}"
            vpath = video_dir / f"aloha_ep{episode_idx:02d}_{suffix}.mp4"
            imageio.mimwrite(vpath, [np.asarray(x) for x in replay_images], fps=25)
            video_path_str = str(vpath)

        tracker.add_episode(
            EpisodeRecord(
                task_id=0,
                task_description=f"{args.task} ({prompt})",
                episode_idx=episode_idx,
                success=is_success,
                num_steps=steps,
                num_infer_calls=len(ep_client_ms),
                mean_infer_ms=float(np.mean(ep_client_ms)) if ep_client_ms else 0.0,
                mean_server_ms=float(np.mean(ep_server_ms)) if ep_server_ms else None,
                video_path=video_path_str,
                error=error_msg,
            ),
            ep_client_ms,
            ep_server_ms,
        )

    env.close()
    summary = tracker.summarize()
    ci_low, ci_high = compute_wilson_ci95(summary["total_successes"], summary["total_episodes"])
    reward_dist = summarize_reward_distribution(max_rewards)
    summary["obs_format"] = resolved_obs_format
    summary["env_max_episode_steps_override"] = env_override_steps
    summary["env_max_episode_steps"] = env_max_steps
    summary["cli_max_steps"] = args.max_steps
    summary["effective_max_steps"] = effective_max_steps
    summary["mean_max_reward"] = round(float(np.mean(max_rewards)), 3) if max_rewards else 0.0
    summary["max_rewards"] = max_rewards
    summary["episode_steps"] = episode_steps
    summary["success_steps"] = [
        st for st, r in zip(episode_steps, max_rewards) if r >= args.success_reward_threshold
    ]
    summary["stage_reach_step"] = stage_reach_steps
    summary["success_rate_ci95_pct"] = [ci_low, ci_high]
    summary["reward_distribution"] = reward_dist

    json_path, md_path = tracker.save_reports(out_dir)
    # 将阶段奖励、置信区间与分布补充写入 JSON 与 Markdown
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    md_text = md_path.read_text(encoding="utf-8")
    md_text += (
        f"\n- **95% Wilson 置信区间**：`[{ci_low:.2f}%, {ci_high:.2f}%]`（观测格式：`{resolved_obs_format}`）\n"
        f"- **平均最高阶段奖励 (`mean_max_reward`, 满分 4.0)**：**{summary['mean_max_reward']:.3f}**\n"
        f"- **阶段奖励分布 (`0/1/2/3/4`)**：`{reward_dist}`\n"
        f"- **各轮最高奖励**：`{max_rewards}`\n"
    )
    md_path.write_text(md_text, encoding="utf-8")

    logging.info("ALOHA-Sim 评测完成！报告: %s", md_path)
    print(md_text)
    return summary


def parse_args():
    parser = argparse.ArgumentParser(description="ALOHA-Sim 双臂闭环仿真评测与控制频率统计")
    parser.add_argument("--exp-label", default="pi05_aloha_sim_eval")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument(
        "--task",
        default="gym_aloha/AlohaInsertion-v0",
        choices=tuple(TASK_DEFAULT_PROMPTS),
    )
    parser.add_argument("--prompt", default=None)
    parser.add_argument("--num-episodes", type=int, default=20)
    parser.add_argument(
        "--max-steps",
        type=int,
        default=300,
        help="每局步数上限（注：gym-aloha 注册 max_episode_steps=300；默认不覆盖环境上限，需配合 --env-max-episode-steps 才可超过 300 步）",
    )
    parser.add_argument(
        "--env-max-episode-steps",
        type=int,
        default=0,
        help="非 0 时传给 gymnasium.make(..., max_episode_steps=该值) 以覆盖环境默认 300 步上限（仅用于诊断，默认 0 不覆盖）",
    )
    parser.add_argument(
        "--override-env-max-steps",
        action="store_true",
        help="兼容别名：等价于 --env-max-episode-steps 等于 --max-steps",
    )
    parser.add_argument("--replan-steps", type=int, default=5)
    parser.add_argument(
        "--resize-size",
        type=int,
        default=224,
        help="输入图像缩放尺寸（默认 224；传 0 表示发送环境原始分辨率如 480x640，用于 ACT 基线校验）",
    )
    parser.add_argument("--success-reward-threshold", type=float, default=4.0)
    parser.add_argument("--save-video-mode", choices=("all", "failures_only", "sample", "none"), default="sample")
    parser.add_argument("--output-dir", default="eval_outputs/aloha_sim")
    parser.add_argument(
        "--obs-format",
        choices=("auto", "aloha_official", "custom"),
        default="auto",
        help="发往策略服务的观测字典格式：auto 根据服务端 metadata 自动匹配",
    )
    parser.add_argument("--seed", type=int, default=7)
    return parser.parse_args()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    run_aloha_sim_eval(parse_args())
