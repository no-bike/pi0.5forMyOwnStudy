"""LIBERO 闭环仿真评测脚本：自动统计成功率、推理延迟分位数、等效控制频率（Hz）与失败案例报告。"""

from __future__ import annotations

import argparse
import collections
from dataclasses import asdict, dataclass, field
import json
import logging
import math
from pathlib import Path
import time
from typing import Literal

import numpy as np


LIBERO_DUMMY_ACTION = [0.0] * 6 + [-1.0]
LIBERO_ENV_RESOLUTION = 256

SUITE_MAX_STEPS: dict[str, int] = {
    "libero_spatial": 220,
    "libero_object": 280,
    "libero_goal": 300,
    "libero_10": 520,
    "libero_90": 400,
}


@dataclass
class EpisodeRecord:
    """单个 rollout episode 的结构化记录。"""

    task_id: int
    task_description: str
    episode_idx: int
    success: bool
    num_steps: int
    num_infer_calls: int
    mean_infer_ms: float
    mean_server_ms: float | None = None
    video_path: str | None = None
    error: str | None = None


@dataclass
class EvalMetricsTracker:
    """汇总 LIBERO 闭环评测的成功率、控制频率与失败案例（纯 Python/NumPy，支持离线测试）。"""

    exp_label: str
    task_suite: str
    replan_steps: int
    num_steps_denoise: int | None = None
    episodes: list[EpisodeRecord] = field(default_factory=list)
    client_infer_latencies_ms: list[float] = field(default_factory=list)
    server_infer_latencies_ms: list[float] = field(default_factory=list)

    def add_episode(
        self,
        record: EpisodeRecord,
        client_latencies_ms: list[float],
        server_latencies_ms: list[float] | None = None,
    ) -> None:
        self.episodes.append(record)
        self.client_infer_latencies_ms.extend(client_latencies_ms)
        if server_latencies_ms:
            self.server_infer_latencies_ms.extend(server_latencies_ms)

    @staticmethod
    def _latency_stats(values: list[float]) -> dict[str, float] | None:
        if not values:
            return None
        arr = np.asarray(values, dtype=np.float64)
        return {
            "count": int(arr.size),
            "mean_ms": float(np.mean(arr)),
            "p50_ms": float(np.percentile(arr, 50)),
            "p95_ms": float(np.percentile(arr, 95)),
            "max_ms": float(np.max(arr)),
        }

    def summarize(self) -> dict:
        total_episodes = len(self.episodes)
        total_successes = sum(1 for ep in self.episodes if ep.success)
        overall_sr = (total_successes / total_episodes * 100.0) if total_episodes > 0 else 0.0

        per_task: dict[int, dict] = {}
        for ep in self.episodes:
            bucket = per_task.setdefault(
                ep.task_id,
                {
                    "task_id": ep.task_id,
                    "task_description": ep.task_description,
                    "episodes": 0,
                    "successes": 0,
                    "steps": [],
                },
            )
            bucket["episodes"] += 1
            bucket["successes"] += int(ep.success)
            bucket["steps"].append(ep.num_steps)

        per_task_list = []
        for task_id in sorted(per_task):
            item = per_task[task_id]
            sr = (item["successes"] / item["episodes"] * 100.0) if item["episodes"] > 0 else 0.0
            per_task_list.append(
                {
                    "task_id": task_id,
                    "task_description": item["task_description"],
                    "episodes": item["episodes"],
                    "successes": item["successes"],
                    "success_rate_pct": round(sr, 2),
                    "mean_steps": round(float(np.mean(item["steps"])), 1),
                }
            )

        client_lat = self._latency_stats(self.client_infer_latencies_ms)
        server_lat = self._latency_stats(self.server_infer_latencies_ms)

        # 等效控制频率：每次推理输出 replan_steps 步动作
        effective_ctrl_hz = (
            (1000.0 * self.replan_steps / client_lat["mean_ms"])
            if client_lat and client_lat["mean_ms"] > 0
            else 0.0
        )
        policy_query_hz = (1000.0 / client_lat["mean_ms"]) if client_lat and client_lat["mean_ms"] > 0 else 0.0

        failures = [asdict(ep) for ep in self.episodes if not ep.success]
        return {
            "exp_label": self.exp_label,
            "task_suite": self.task_suite,
            "replan_steps": self.replan_steps,
            "num_steps_denoise": self.num_steps_denoise,
            "total_episodes": total_episodes,
            "total_successes": total_successes,
            "success_rate_pct": round(overall_sr, 2),
            "policy_query_hz": round(policy_query_hz, 2),
            "effective_control_hz": round(effective_ctrl_hz, 2),
            "client_latency": client_lat,
            "server_latency": server_lat,
            "per_task": per_task_list,
            "failure_count": len(failures),
            "failures": failures,
        }

    def format_markdown(self) -> str:
        s = self.summarize()
        lines = [
            f"# LIBERO 闭环评测报告：{s['exp_label']}",
            "",
            f"- **任务套件**：`{s['task_suite']}`",
            f"- **重规划步数 (`replan_steps`)**：`{s['replan_steps']}`",
            f"- **去噪步数 (`num_steps`)**：`{s['num_steps_denoise']}`",
            f"- **总成功率**：**{s['success_rate_pct']:.2f}%** ({s['total_successes']}/{s['total_episodes']})",
            f"- **策略查询频率**：{s['policy_query_hz']:.2f} Hz | **等效控制频率**：**{s['effective_control_hz']:.2f} Hz**",
        ]
        if s["client_latency"]:
            c = s["client_latency"]
            lines.append(
                f"- **端到端推理延迟 (Client)**：mean={c['mean_ms']:.2f} ms, p50={c['p50_ms']:.2f} ms, p95={c['p95_ms']:.2f} ms"
            )
        if s["server_latency"]:
            sv = s["server_latency"]
            lines.append(
                f"- **模型前向耗时 (Server)**：mean={sv['mean_ms']:.2f} ms, p50={sv['p50_ms']:.2f} ms, p95={sv['p95_ms']:.2f} ms"
            )

        lines.extend(
            [
                "",
                "## 逐任务成功率",
                "| Task ID | 任务描述 | 成功/总次数 | 成功率 | 平均步数 |",
                "| ---: | --- | ---: | ---: | ---: |",
            ]
        )
        for row in s["per_task"]:
            lines.append(
                f"| {row['task_id']} | {row['task_description']} | "
                f"{row['successes']}/{row['episodes']} | {row['success_rate_pct']:.1f}% | {row['mean_steps']:.1f} |"
            )

        if s["failures"]:
            lines.extend(["", f"## 失败案例清单（共 {s['failure_count']} 条，前 20 条）"])
            for f in s["failures"][:20]:
                video_info = f" | video=`{f['video_path']}`" if f.get("video_path") else ""
                err_info = f" | err=`{f['error']}`" if f.get("error") else ""
                lines.append(
                    f"- Task {f['task_id']} Ep {f['episode_idx']} ({f['task_description']}): steps={f['num_steps']}{video_info}{err_info}"
                )
        return "\n".join(lines) + "\n"

    def save_reports(self, output_dir: Path) -> tuple[Path, Path]:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        json_path = output_dir / "eval_summary.json"
        md_path = output_dir / "eval_report.md"
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(self.summarize(), f, indent=2, ensure_ascii=False)
        md_path.write_text(self.format_markdown(), encoding="utf-8")
        return json_path, md_path


def _quat2axisangle(quat: np.ndarray) -> np.ndarray:
    """将四元数 (x, y, z, w) 转换为轴角表示（对齐 robosuite 实现）。"""
    w = float(np.clip(quat[3], -1.0, 1.0))
    den = math.sqrt(max(0.0, 1.0 - w * w))
    if math.isclose(den, 0.0):
        return np.zeros(3, dtype=np.float32)
    return (quat[:3] * 2.0 * math.acos(w)) / den


def _should_save_video(mode: Literal["all", "failures_only", "sample", "none"], success: bool, episode_idx: int) -> bool:
    if mode == "none":
        return False
    if mode == "all":
        return True
    if mode == "failures_only":
        return not success
    # sample 模式：保存每个任务前 2 个 episode 以及失败案例
    return (episode_idx < 2) or (not success)


def run_libero_eval(args) -> dict:
    """在安装有 LIBERO 仿真器的环境中运行完整闭环评测。"""
    import imageio
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv
    from openpi_client import image_tools
    from openpi_client import websocket_client_policy as _websocket_client_policy
    import tqdm

    if args.task_suite not in SUITE_MAX_STEPS:
        raise ValueError(f"未知任务套件: {args.task_suite}，可选: {tuple(SUITE_MAX_STEPS)}")

    np.random.seed(args.seed)
    max_steps = SUITE_MAX_STEPS[args.task_suite]

    benchmark_dict = benchmark.get_benchmark_dict()
    task_suite = benchmark_dict[args.task_suite]()
    num_tasks = min(task_suite.n_tasks, args.max_tasks) if args.max_tasks else task_suite.n_tasks

    out_dir = Path(args.output_dir)
    video_dir = out_dir / "videos"
    video_dir.mkdir(parents=True, exist_ok=True)

    client = _websocket_client_policy.WebsocketClientPolicy(args.host, args.port)
    metadata = client.get_server_metadata() or {}
    tracker = EvalMetricsTracker(
        exp_label=args.exp_label,
        task_suite=args.task_suite,
        replan_steps=args.replan_steps,
        num_steps_denoise=metadata.get("num_steps"),
    )

    for task_id in tqdm.tqdm(range(num_tasks), desc=f"LIBERO[{args.task_suite}]"):
        task = task_suite.get_task(task_id)
        initial_states = task_suite.get_task_init_states(task_id)
        task_bddl_file = Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
        env = OffScreenRenderEnv(
            bddl_file_name=str(task_bddl_file),
            camera_heights=LIBERO_ENV_RESOLUTION,
            camera_widths=LIBERO_ENV_RESOLUTION,
        )
        env.seed(args.seed)
        task_description = str(task.language)

        trials = min(args.num_trials, len(initial_states))
        for episode_idx in range(trials):
            env.reset()
            action_plan: collections.deque = collections.deque()
            obs = env.set_init_state(initial_states[episode_idx])

            t = 0
            done = False
            error_msg = None
            replay_images = []
            ep_client_ms: list[float] = []
            ep_server_ms: list[float] = []

            while t < max_steps + args.num_steps_wait:
                try:
                    if t < args.num_steps_wait:
                        obs, _, _, _ = env.step(LIBERO_DUMMY_ACTION)
                        t += 1
                        continue

                    img = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
                    wrist_img = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])
                    img = image_tools.convert_to_uint8(
                        image_tools.resize_with_pad(img, args.resize_size, args.resize_size)
                    )
                    wrist_img = image_tools.convert_to_uint8(
                        image_tools.resize_with_pad(wrist_img, args.resize_size, args.resize_size)
                    )
                    replay_images.append(img)

                    if not action_plan:
                        element = {
                            "observation/image": img,
                            "observation/wrist_image": wrist_img,
                            "observation/state": np.concatenate(
                                (
                                    obs["robot0_eef_pos"],
                                    _quat2axisangle(obs["robot0_eef_quat"]),
                                    obs["robot0_gripper_qpos"],
                                )
                            ),
                            "prompt": task_description,
                        }
                        t0 = time.perf_counter()
                        response = client.infer(element)
                        elapsed_ms = (time.perf_counter() - t0) * 1000.0
                        ep_client_ms.append(elapsed_ms)
                        if isinstance(response.get("policy_timing"), dict) and "infer_ms" in response["policy_timing"]:
                            ep_server_ms.append(float(response["policy_timing"]["infer_ms"]))

                        action_chunk = response["actions"]
                        if len(action_chunk) < args.replan_steps:
                            raise ValueError(
                                f"replan_steps={args.replan_steps} 大于策略输出长度 {len(action_chunk)}"
                            )
                        action_plan.extend(action_chunk[: args.replan_steps])

                    action = action_plan.popleft()
                    obs, _, done, _ = env.step(action.tolist())
                    if done:
                        break
                    t += 1
                except Exception as exc:
                    error_msg = str(exc)
                    logging.exception("评测 episode 异常: task=%d, ep=%d", task_id, episode_idx)
                    break

            video_path_str = None
            if replay_images and _should_save_video(args.save_video_mode, bool(done), episode_idx):
                suffix = "success" if done else "failure"
                slug = task_description.replace(" ", "_")[:60]
                vpath = video_dir / f"t{task_id:02d}_ep{episode_idx:02d}_{slug}_{suffix}.mp4"
                imageio.mimwrite(vpath, [np.asarray(x) for x in replay_images], fps=10)
                video_path_str = str(vpath)

            record = EpisodeRecord(
                task_id=task_id,
                task_description=task_description,
                episode_idx=episode_idx,
                success=bool(done),
                num_steps=max(0, t - args.num_steps_wait),
                num_infer_calls=len(ep_client_ms),
                mean_infer_ms=float(np.mean(ep_client_ms)) if ep_client_ms else 0.0,
                mean_server_ms=float(np.mean(ep_server_ms)) if ep_server_ms else None,
                video_path=video_path_str,
                error=error_msg,
            )
            tracker.add_episode(record, ep_client_ms, ep_server_ms)

        env.close()

    json_path, md_path = tracker.save_reports(out_dir)
    logging.info("评测完成！报告已写入: %s 与 %s", json_path, md_path)
    print(tracker.format_markdown())
    return tracker.summarize()


def parse_args():
    parser = argparse.ArgumentParser(description="LIBERO 闭环评测与控制频率统计")
    parser.add_argument("--exp-label", default="pi05_lora_eval", help="评测报告标题标签")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--task-suite", choices=tuple(SUITE_MAX_STEPS), default="libero_spatial")
    parser.add_argument("--num-trials", type=int, default=20, help="每个子任务评测次数（完整标准为 50，快速对比可用 10~20）")
    parser.add_argument("--max-tasks", type=int, default=None, help="可选：只测前 N 个子任务，用于冒烟验证")
    parser.add_argument("--replan-steps", type=int, default=5, help="每次推理后连续执行的动作步数（常用消融: 10 / 5 / 2）")
    parser.add_argument("--resize-size", type=int, default=224)
    parser.add_argument("--num-steps-wait", type=int, default=10)
    parser.add_argument(
        "--save-video-mode",
        choices=("all", "failures_only", "sample", "none"),
        default="sample",
        help="视频保存策略，避免大量评测占满磁盘",
    )
    parser.add_argument("--output-dir", default="eval_outputs/libero_spatial")
    parser.add_argument("--seed", type=int, default=7)
    return parser.parse_args()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    run_libero_eval(parse_args())
