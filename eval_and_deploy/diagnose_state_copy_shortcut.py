"""P0 诊断脚本：检验任务 C 早期“起步慢”是否源于“照抄当前关节状态保持不动”捷径。

严格按 08 号审查意见第 3 节执行：
在 lerobot/aloha_sim_transfer_cube_human 上均匀抽取 N 帧（默认 100 帧），
分别用 st0 (discrete_state_input=False) 与 st1 (discrete_state_input=True) 的 step 2,500
checkpoint 推理，按全量示范动作 14 维标准差归一化计算三个距离：
  1. 示范第一动作到当前关节角距离：|a_demo - s| / std
  2. 模型预测第一动作到当前关节角距离：|a_pred - s| / std
  3. 模型预测第一动作到示范动作距离：|a_pred - a_demo| / std
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

PROJECT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))


def compute_three_distances(
    state: np.ndarray,
    a_demo: np.ndarray,
    a_pred: np.ndarray,
    action_std: np.ndarray,
) -> dict[str, float]:
    """计算单帧的归一化三距离（同时输出 14 维全量、12 维纯关节与原始弧度 MAE）。"""
    s = np.asarray(state, dtype=np.float64).reshape(-1)
    ad = np.asarray(a_demo, dtype=np.float64).reshape(-1)
    ap = np.asarray(a_pred, dtype=np.float64).reshape(-1)
    std = np.maximum(np.asarray(action_std, dtype=np.float64).reshape(-1), 1e-6)
    if not (s.shape == ad.shape == ap.shape == std.shape):
        raise ValueError(f"维度不一致: state={s.shape}, a_demo={ad.shape}, a_pred={ap.shape}, std={std.shape}")

    joint_idx = [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12] if s.shape[0] == 14 else list(range(s.shape[0]))
    d_demo_s_vec = np.abs(ad - s) / std
    d_pred_s_vec = np.abs(ap - s) / std
    d_pred_demo_vec = np.abs(ap - ad) / std

    return {
        "d_demo_s_14d": float(np.mean(d_demo_s_vec)),
        "d_pred_s_14d": float(np.mean(d_pred_s_vec)),
        "d_pred_demo_14d": float(np.mean(d_pred_demo_vec)),
        "d_demo_s_joints12": float(np.mean(d_demo_s_vec[joint_idx])),
        "d_pred_s_joints12": float(np.mean(d_pred_s_vec[joint_idx])),
        "d_pred_demo_joints12": float(np.mean(d_pred_demo_vec[joint_idx])),
        "raw_mae_demo_s_14d": float(np.mean(np.abs(ad - s))),
        "raw_mae_pred_s_14d": float(np.mean(np.abs(ap - s))),
        "raw_mae_pred_demo_14d": float(np.mean(np.abs(ap - ad))),
    }


def summarize_distance_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    """对多帧三距离做均值、中位数、分位数与比例汇总。"""
    if not records:
        return {"count": 0}
    keys = (
        "d_demo_s_14d",
        "d_pred_s_14d",
        "d_pred_demo_14d",
        "d_demo_s_joints12",
        "d_pred_s_joints12",
        "d_pred_demo_joints12",
        "raw_mae_demo_s_14d",
        "raw_mae_pred_s_14d",
        "raw_mae_pred_demo_14d",
    )
    summary: dict[str, Any] = {"count": len(records)}
    for k in keys:
        vals = np.array([r[k] for r in records], dtype=np.float64)
        summary[k] = {
            "mean": round(float(np.mean(vals)), 6),
            "median": round(float(np.median(vals)), 6),
            "std": round(float(np.std(vals)), 6),
            "p25": round(float(np.percentile(vals, 25)), 6),
            "p75": round(float(np.percentile(vals, 75)), 6),
        }
    demo_mean = summary["d_demo_s_14d"]["mean"]
    pred_mean = summary["d_pred_s_14d"]["mean"]
    summary["ratio_pred_s_over_demo_s_14d"] = round(pred_mean / max(demo_mean, 1e-12), 4)
    summary["frac_pred_closer_to_state_than_demo"] = round(
        float(np.mean([r["d_pred_s_14d"] < r["d_demo_s_14d"] for r in records])), 4
    )
    return summary


def _to_chw_uint8_resized(img: Any, resize_size: int) -> np.ndarray:
    """将 LeRobot 图像转为与 eval_aloha_sim.py (aloha_official) 完全一致的 uint8 [3, H, W]。"""
    from openpi_client import image_tools

    arr = img.detach().cpu().numpy() if hasattr(img, "detach") else np.asarray(img)
    if arr.ndim == 3 and arr.shape[0] == 3:
        hwc = np.transpose(arr, (1, 2, 0))
    else:
        hwc = arr
    if np.issubdtype(hwc.dtype, np.floating):
        if float(np.max(hwc)) <= 1.001:
            hwc = np.clip(hwc * 255.0, 0.0, 255.0).astype(np.uint8)
        else:
            hwc = np.clip(hwc, 0.0, 255.0).astype(np.uint8)
    else:
        hwc = hwc.astype(np.uint8)
    if resize_size > 0:
        hwc = image_tools.convert_to_uint8(image_tools.resize_with_pad(hwc, resize_size, resize_size))
    return np.transpose(hwc, (2, 0, 1))


def _load_dataset_samples(repo_id: str, num_frames: int, resize_size: int) -> tuple[list[dict[str, Any]], np.ndarray]:
    """从 LeRobot 数据集均匀抽取 num_frames 帧，并用全量动作列计算 14 维标准差。"""
    from lerobot.common.datasets.lerobot_dataset import LeRobotDataset

    logging.info("加载数据集: %s", repo_id)
    ds = LeRobotDataset(repo_id)
    total = len(ds)
    logging.info("数据集总帧数: %d，正在计算全量动作 14 维标准差...", total)

    # 直接读取底层 Arrow/HF 表的 action 列，避免解码 20,000 帧视频
    all_actions = np.asarray(ds.hf_dataset["action"], dtype=np.float64)
    action_std = np.std(all_actions, axis=0)
    logging.info("全量示范动作 14 维 std: %s", np.round(action_std, 4).tolist())

    indices = np.linspace(0, total - 1, num_frames, dtype=int).tolist()
    samples: list[dict[str, Any]] = []
    for idx in indices:
        item = ds[int(idx)]
        img_chw = _to_chw_uint8_resized(item["observation.images.top"], resize_size)
        state = np.asarray(item["observation.state"], dtype=np.float32).reshape(-1)
        action = np.asarray(item["action"], dtype=np.float32).reshape(-1)
        ep_idx = int(item["episode_index"]) if "episode_index" in item else -1
        fr_idx = int(item["frame_index"]) if "frame_index" in item else int(idx)
        samples.append(
            {
                "dataset_idx": int(idx),
                "episode_index": ep_idx,
                "frame_index": fr_idx,
                "img_chw": img_chw,
                "state": state,
                "action": action,
            }
        )
    return samples, action_std


def _eval_one_checkpoint(
    *,
    label: str,
    ckpt_dir: str,
    discrete_state_input: bool,
    embodiment: str,
    prompt: str,
    num_steps: int,
    samples: list[dict[str, Any]],
    action_std: np.ndarray,
) -> dict[str, Any]:
    """加载单个 checkpoint，对 100 帧逐帧推理并统计三距离。"""
    from eval_and_deploy.serve_lora_policy import create_serving_policy

    t0 = time.perf_counter()
    policy = create_serving_policy(
        checkpoint_dir=ckpt_dir,
        lora_mode="both",
        embodiment=embodiment,
        action_horizon=50,
        discrete_state_input=discrete_state_input,
        num_steps=num_steps,
        default_prompt=prompt,
    )

    # 先做一次 JIT warmup
    warm_obs = {
        "images": {"cam_high": samples[0]["img_chw"]},
        "state": samples[0]["state"],
        "prompt": prompt,
    }
    _ = policy.infer(warm_obs)
    logging.info("[%s] 策略加载与 JIT warmup 完成 (%.1fs)", label, time.perf_counter() - t0)

    records: list[dict[str, Any]] = []
    for i, s in enumerate(samples):
        obs = {
            "images": {"cam_high": s["img_chw"]},
            "state": s["state"],
            "prompt": prompt,
        }
        out = policy.infer(obs)
        actions = np.asarray(out["actions"], dtype=np.float64)
        a_pred0 = actions[0] if actions.ndim == 2 else actions
        m = compute_three_distances(s["state"], s["action"], a_pred0, action_std)
        m["dataset_idx"] = s["dataset_idx"]
        m["episode_index"] = s["episode_index"]
        m["frame_index"] = s["frame_index"]
        records.append(m)
        if (i + 1) % 25 == 0 or i + 1 == len(samples):
            logging.info("[%s] 进度 %d/%d", label, i + 1, len(samples))

    # 释放显存以便加载下一个 checkpoint
    del policy
    gc.collect()
    try:
        import jax
        jax.clear_caches()
    except Exception:
        pass

    active_records = [r for r in records if r["d_demo_s_14d"] > 0.05]
    return {
        "label": label,
        "checkpoint_dir": ckpt_dir,
        "discrete_state_input": discrete_state_input,
        "summary_all": summarize_distance_records(records),
        "summary_active_demo_gt_0p05": summarize_distance_records(active_records),
        "per_frame": records,
    }


def main():
    parser = argparse.ArgumentParser(description="P0 诊断：检验 st0 vs st1 step 2,500 是否出现照抄当前状态保持不动现象")
    parser.add_argument("--st0-ckpt", required=True, help="st0 step 2,500 checkpoint 目录")
    parser.add_argument("--st1-ckpt", required=True, help="st1 step 2,500 checkpoint 目录")
    parser.add_argument("--repo-id", default="lerobot/aloha_sim_transfer_cube_human")
    parser.add_argument("--embodiment", default="aloha_sim_transfer_cube")
    parser.add_argument("--prompt", default="Transfer cube")
    parser.add_argument("--num-frames", type=int, default=100)
    parser.add_argument("--resize-size", type=int, default=224)
    parser.add_argument("--num-steps", type=int, default=10)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    samples, action_std = _load_dataset_samples(args.repo_id, args.num_frames, args.resize_size)
    st0_res = _eval_one_checkpoint(
        label="st0_s2500",
        ckpt_dir=args.st0_ckpt,
        discrete_state_input=False,
        embodiment=args.embodiment,
        prompt=args.prompt,
        num_steps=args.num_steps,
        samples=samples,
        action_std=action_std,
    )
    st1_res = _eval_one_checkpoint(
        label="st1_s2500",
        ckpt_dir=args.st1_ckpt,
        discrete_state_input=True,
        embodiment=args.embodiment,
        prompt=args.prompt,
        num_steps=args.num_steps,
        samples=samples,
        action_std=action_std,
    )

    # 配对比较 st1 vs st0 的 d_pred_s_14d
    p0_arr = np.array([r["d_pred_s_14d"] for r in st0_res["per_frame"]], dtype=np.float64)
    p1_arr = np.array([r["d_pred_s_14d"] for r in st1_res["per_frame"]], dtype=np.float64)
    wilcoxon_p = None
    try:
        from scipy.stats import wilcoxon
        wilcoxon_p = float(wilcoxon(p1_arr, p0_arr).pvalue)
    except Exception:
        pass

    result = {
        "repo_id": args.repo_id,
        "num_frames": args.num_frames,
        "resize_size": args.resize_size,
        "num_steps": args.num_steps,
        "action_std_14d": [round(float(x), 6) for x in action_std],
        "st0": st0_res,
        "st1": st1_res,
        "paired_comparison_st1_vs_st0": {
            "frac_st1_closer_to_state_than_st0": round(float(np.mean(p1_arr < p0_arr)), 4),
            "mean_diff_d_pred_s_14d_st1_minus_st0": round(float(np.mean(p1_arr - p0_arr)), 6),
            "wilcoxon_two_sided_p": wilcoxon_p,
        },
    }

    json_path = out_dir / "p0_state_copy_diagnosis.json"
    json_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")

    s0_all = st0_res["summary_all"]
    s1_all = st1_res["summary_all"]
    md = (
        f"# P0 诊断报告：st0 vs st1 (step 2,500) 100 帧三距离检验\n\n"
        f"- 数据集：`{args.repo_id}`（均匀抽取 `{args.num_frames}` 帧，按全量示范动作 14 维 std 归一化）\n\n"
        f"| 指标（14 维归一化 L1 均值 / 中位数） | `st0 s2500` (`state=False`) | `st1 s2500` (`state=True`) |\n"
        f"| --- | ---: | ---: |\n"
        f"| `|a_demo - s| / std`（示范相对当前状态） | {s0_all['d_demo_s_14d']['mean']:.4f} / {s0_all['d_demo_s_14d']['median']:.4f} | {s1_all['d_demo_s_14d']['mean']:.4f} / {s1_all['d_demo_s_14d']['median']:.4f} |\n"
        f"| `|a_pred - s| / std`（预测相对当前状态） | {s0_all['d_pred_s_14d']['mean']:.4f} / {s0_all['d_pred_s_14d']['median']:.4f} | {s1_all['d_pred_s_14d']['mean']:.4f} / {s1_all['d_pred_s_14d']['median']:.4f} |\n"
        f"| `|a_pred - a_demo| / std`（预测相对示范） | {s0_all['d_pred_demo_14d']['mean']:.4f} / {s0_all['d_pred_demo_14d']['median']:.4f} | {s1_all['d_pred_demo_14d']['mean']:.4f} / {s1_all['d_pred_demo_14d']['median']:.4f} |\n"
        f"| 比值 `mean(|a_pred - s|) / mean(|a_demo - s|)` | {s0_all['ratio_pred_s_over_demo_s_14d']:.4f} | {s1_all['ratio_pred_s_over_demo_s_14d']:.4f} |\n"
        f"| `|a_pred - s| < |a_demo - s|` 帧占比 | {s0_all['frac_pred_closer_to_state_than_demo']*100:.1f}% | {s1_all['frac_pred_closer_to_state_than_demo']*100:.1f}% |\n\n"
        f"- 配对对比：`st1` 比 `st0` 更靠近当前状态的帧占比 = **{result['paired_comparison_st1_vs_st0']['frac_st1_closer_to_state_than_st0']*100:.1f}%**，`wilcoxon p = {wilcoxon_p}`\n"
    )
    md_path = out_dir / "p0_state_copy_diagnosis.md"
    md_path.write_text(md, encoding="utf-8")
    print(md)
    logging.info("P0 诊断完成，结果已保存至: %s", json_path)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
