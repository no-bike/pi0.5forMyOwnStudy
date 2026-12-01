"""ALOHA-Sim 双臂闭环仿真评测脚本（gym_aloha / MuJoCo）：统计成功率、阶段奖励、推理延迟与控制频率。"""

from __future__ import annotations

import argparse
import collections
from dataclasses import asdict, dataclass
import json
import logging
from pathlib import Path
import sys
import time

import numpy as np

PROJECT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from eval_and_deploy.eval_libero import EpisodeRecord, EvalMetricsTracker


TASK_DEFAULT_PROMPTS: dict[str, str] = {
    "gym_aloha/AlohaInsertion-v0": "insert the peg into the socket",
    "gym_aloha/AlohaTransferCube-v0": "transfer the cube from the right arm to the left arm",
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
    prompt = args.prompt or TASK_DEFAULT_PROMPTS.get(args.task, "perform bimanual manipulation")

    tracker = EvalMetricsTracker(
        exp_label=args.exp_label,
        task_suite=args.task,
        replan_steps=args.replan_steps,
        num_steps_denoise=metadata.get("num_steps"),
    )

    env = gymnasium.make(args.task, obs_type="pixels_agent_pos")
    rng = np.random.default_rng(args.seed)
    max_rewards: list[float] = []

    for episode_idx in tqdm.tqdm(range(args.num_episodes), desc=f"ALOHA-Sim[{args.task}]"):
        ep_seed = int(rng.integers(0, 2**31 - 1))
        gym_obs, _ = env.reset(seed=ep_seed)
        action_plan: collections.deque = collections.deque()

        done = False
        max_reward = 0.0
        is_success = False
        steps = 0
        replay_images = []
        ep_client_ms: list[float] = []
        ep_server_ms: list[float] = []
        error_msg = None

        while not done and steps < args.max_steps:
            try:
                raw_img = gym_obs["pixels"]["top"]
                img = image_tools.convert_to_uint8(
                    image_tools.resize_with_pad(raw_img, args.resize_size, args.resize_size)
                )
                replay_images.append(img)

                if not action_plan:
                    element = {
                        "images": {"base_0_rgb": img},
                        "state": np.asarray(gym_obs["agent_pos"], dtype=np.float32),
                        "prompt": prompt,
                    }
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
                max_reward = max(max_reward, float(reward))
                if bool(info.get("is_success", False)) or max_reward >= args.success_reward_threshold:
                    is_success = True
                done = bool(terminated or truncated or is_success)
                steps += 1
            except Exception as exc:
                error_msg = str(exc)
                logging.exception("ALOHA-Sim 评测异常: ep=%d", episode_idx)
                break

        max_rewards.append(max_reward)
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
    summary["mean_max_reward"] = round(float(np.mean(max_rewards)), 3) if max_rewards else 0.0
    summary["max_rewards"] = max_rewards

    json_path, md_path = tracker.save_reports(out_dir)
    # 将阶段奖励补充写入 JSON 与 Markdown
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    md_text = md_path.read_text(encoding="utf-8")
    md_text += f"\n- **平均最高阶段奖励 (`mean_max_reward`, 满分 4.0)**：**{summary['mean_max_reward']:.3f}** | 各轮最高奖励：`{max_rewards}`\n"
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
    parser.add_argument("--max-steps", type=int, default=400)
    parser.add_argument("--replan-steps", type=int, default=5)
    parser.add_argument("--resize-size", type=int, default=224)
    parser.add_argument("--success-reward-threshold", type=float, default=4.0)
    parser.add_argument("--save-video-mode", choices=("all", "failures_only", "sample", "none"), default="sample")
    parser.add_argument("--output-dir", default="eval_outputs/aloha_sim")
    parser.add_argument("--seed", type=int, default=7)
    return parser.parse_args()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    run_aloha_sim_eval(parse_args())
