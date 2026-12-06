"""动作块与状态替换纵向诊断脚本（严格按 12 号文件第 4.1 节实现）。

用于检验早期“起步慢”是否源于“照抄当前关节状态保持不动”捷径：
  (a) 通用多臂输入：可重复传 --arm label=checkpoint_dir（自动读取 manifest 的 discrete_state_input，也可 label=dir=0/1 显式覆盖）；
  (b) 取完整 50 步示范动作块（直接从 ds.hf_dataset["action"][t:t+50] 读取，过滤 frame_index > 350 及跨局样本）；
  (c) 主指标为 12 个手臂关节（2 个夹爪单列，14 维合计仅作参考），对 k in {0, 5, 10, 25, 49} 报告：
      D_demo(k), D_pred(k), E(k), motion_ratio(k)=D_pred(k)/D_demo(k), err_ratio(k)=E(k)/D_demo(k) 及 median/p25/p75；
  (d) 状态循环移位替换实验（图像不变，第 i 帧输入状态换成第 (i+1)%N 帧的状态 s'），报告 follow_ratio(k)；
  (e) 启动即打印 D_demo(k) 合理性核对表（与全量 20,000 帧统计基准对照）。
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

DEFAULT_K_LIST = (0, 5, 10, 25, 49)
ARM_JOINT_IDX = [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]
GRIPPER_IDX = [6, 13]
ALL_IDX = list(range(14))

# 12 号文件第 2.2 节全量 20,000 帧基准（12 维手臂关节 D_demo(k) 均值）
REFERENCE_D_DEMO_JOINTS12 = {0: 0.056, 5: 0.109, 10: 0.163, 25: 0.320, 49: 0.540}


def parse_arm_spec(spec: str) -> tuple[str, str, bool | None]:
    """解析 '--arm label=ckpt_dir' 或 '--arm label=ckpt_dir=0|1'。"""
    if "=" not in spec:
        raise ValueError(f"--arm 格式错误: {spec}，应为 label=checkpoint_dir（可选尾部 =0 或 =1）")
    label, rest = spec.split("=", 1)
    label = label.strip()
    rest = rest.strip()
    use_state: bool | None = None
    if "=" in rest:
        path_part, flag_part = rest.rsplit("=", 1)
        fl = flag_part.strip().lower()
        if fl in ("1", "true", "yes"):
            use_state = True
            rest = path_part.strip()
        elif fl in ("0", "false", "no"):
            use_state = False
            rest = path_part.strip()
    return label, rest, use_state


def resolve_arm_discrete_state(ckpt_dir: str, explicit_flag: bool | None) -> bool:
    """优先使用显式覆盖，否则自动读取 checkpoint 对应的 manifest.json，缺省回退 False。"""
    if explicit_flag is not None:
        return explicit_flag
    from train_config import manifest_path_for_checkpoint

    mpath = manifest_path_for_checkpoint(ckpt_dir)
    if mpath is not None and mpath.is_file():
        manifest = json.loads(mpath.read_text(encoding="utf-8"))
        if "discrete_state_input" in manifest:
            return bool(manifest["discrete_state_input"])
    logging.warning("未在 %s 找到 manifest 的 discrete_state_input（路径=%s），按 False 处理。", ckpt_dir, mpath)
    return False


def _dist_stats(vals: np.ndarray) -> dict[str, float]:
    return {
        "mean": round(float(np.mean(vals)), 6),
        "median": round(float(np.median(vals)), 6),
        "p25": round(float(np.percentile(vals, 25)), 6),
        "p75": round(float(np.percentile(vals, 75)), 6),
    }


def compute_chunk_metrics(
    states: np.ndarray,
    demo_chunks: np.ndarray,
    pred_chunks: np.ndarray,
    action_std: np.ndarray,
    k_list: tuple[int, ...] = DEFAULT_K_LIST,
    swapped_states: np.ndarray | None = None,
    swapped_pred_chunks: np.ndarray | None = None,
) -> dict[str, Any]:
    """按 12 维手臂关节（主指标）、2 维夹爪（单列）、14 维合计（参考）计算各 k 指标。

    参数形状:
      states: [N, 14]
      demo_chunks: [N, H, 14]
      pred_chunks: [N, H, 14]
      action_std: [14]
    """
    std = np.maximum(np.asarray(action_std, dtype=np.float64).reshape(1, 14), 1e-6)
    s = np.asarray(states, dtype=np.float64)
    ad = np.asarray(demo_chunks, dtype=np.float64)
    ap = np.asarray(pred_chunks, dtype=np.float64)

    has_swap = swapped_states is not None and swapped_pred_chunks is not None
    if has_swap:
        s_sw = np.asarray(swapped_states, dtype=np.float64)
        ap_sw = np.asarray(swapped_pred_chunks, dtype=np.float64)
        ds_norm = np.abs(s_sw - s) / std  # [N, 14]

    groups = {
        "joints12": ARM_JOINT_IDX,
        "grippers2": GRIPPER_IDX,
        "all14": ALL_IDX,
    }

    out: dict[str, Any] = {"num_frames": int(s.shape[0]), "k_list": list(k_list)}
    for gname, idx in groups.items():
        g_res: dict[str, Any] = {}
        for k in k_list:
            d_demo = np.mean((np.abs(ad[:, k, :] - s) / std)[:, idx], axis=1)  # [N]
            d_pred = np.mean((np.abs(ap[:, k, :] - s) / std)[:, idx], axis=1)  # [N]
            e_pred = np.mean((np.abs(ap[:, k, :] - ad[:, k, :]) / std)[:, idx], axis=1)  # [N]

            d_demo_mean = float(np.mean(d_demo))
            d_pred_mean = float(np.mean(d_pred))
            e_pred_mean = float(np.mean(e_pred))

            entry: dict[str, Any] = {
                "D_demo": _dist_stats(d_demo),
                "D_pred": _dist_stats(d_pred),
                "E": _dist_stats(e_pred),
                "motion_ratio": round(d_pred_mean / max(d_demo_mean, 1e-12), 4),
                "err_ratio": round(e_pred_mean / max(d_demo_mean, 1e-12), 4),
                "motion_ratio_median": round(float(np.median(d_pred)) / max(float(np.median(d_demo)), 1e-12), 4),
                "err_ratio_median": round(float(np.median(e_pred)) / max(float(np.median(d_demo)), 1e-12), 4),
            }
            if has_swap:
                da_sw = np.mean((np.abs(ap_sw[:, k, :] - ap[:, k, :]) / std)[:, idx], axis=1)
                ds_g = np.mean(ds_norm[:, idx], axis=1)
                entry["follow_ratio"] = round(float(np.mean(da_sw)) / max(float(np.mean(ds_g)), 1e-12), 4)
                entry["follow_da_mean"] = round(float(np.mean(da_sw)), 6)
                entry["follow_ds_mean"] = round(float(np.mean(ds_g)), 6)
            g_res[str(k)] = entry
        out[gname] = g_res
    return out


def _to_chw_uint8_resized(img: Any, resize_size: int) -> np.ndarray:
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


def _col_to_numpy(col: Any) -> np.ndarray:
    if hasattr(col, "detach"):
        return col.detach().cpu().numpy()
    return np.stack([np.asarray(x) for x in col], axis=0)


def _load_valid_chunk_samples(
    repo_id: str,
    num_frames: int,
    resize_size: int,
    chunk_len: int = 50,
    max_frame_index: int = 350,
) -> tuple[list[dict[str, Any]], np.ndarray]:
    """过滤 frame_index <= max_frame_index 且完整 50 步在同一局内的帧，均匀抽取 num_frames 帧。"""
    from lerobot.common.datasets.lerobot_dataset import LeRobotDataset

    logging.info("加载数据集: %s", repo_id)
    ds = LeRobotDataset(repo_id)
    total = len(ds)
    all_actions = _col_to_numpy(ds.hf_dataset["action"]).astype(np.float64)
    all_states = _col_to_numpy(ds.hf_dataset["observation.state"]).astype(np.float64)
    ep_ids = _col_to_numpy(ds.hf_dataset["episode_index"]).reshape(-1).astype(np.int64)
    fr_ids = _col_to_numpy(ds.hf_dataset["frame_index"]).reshape(-1).astype(np.int64)
    action_std = np.std(all_actions, axis=0)
    logging.info("全量 %d 帧动作 14 维 std: %s", total, np.round(action_std, 4).tolist())

    valid_indices = [
        t
        for t in range(total - chunk_len + 1)
        if fr_ids[t] <= max_frame_index and ep_ids[t] == ep_ids[t + chunk_len - 1]
    ]
    logging.info("满足 frame_index<=%d 且同局 %d 步完整的有效帧数: %d / %d", max_frame_index, chunk_len, len(valid_indices), total)
    pick_pos = np.linspace(0, len(valid_indices) - 1, num_frames, dtype=int)
    chosen = [valid_indices[int(p)] for p in pick_pos]

    samples: list[dict[str, Any]] = []
    for t in chosen:
        item = ds[int(t)]
        img_chw = _to_chw_uint8_resized(item["observation.images.top"], resize_size)
        samples.append(
            {
                "dataset_idx": int(t),
                "episode_index": int(ep_ids[t]),
                "frame_index": int(fr_ids[t]),
                "img_chw": img_chw,
                "state": all_states[t].astype(np.float32),
                "demo_chunk": all_actions[t : t + chunk_len].astype(np.float32),
            }
        )
    return samples, action_std


def _eval_one_arm(
    *,
    label: str,
    ckpt_dir: str,
    discrete_state_input: bool,
    embodiment: str,
    prompt: str,
    num_steps: int,
    samples: list[dict[str, Any]],
    action_std: np.ndarray,
    k_list: tuple[int, ...],
) -> dict[str, Any]:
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
    _ = policy.infer(
        {"images": {"cam_high": samples[0]["img_chw"]}, "state": samples[0]["state"], "prompt": prompt}
    )
    logging.info("[%s] 加载与 JIT warmup 完成 (%.1fs), discrete_state_input=%s", label, time.perf_counter() - t0, discrete_state_input)

    n = len(samples)
    states = np.stack([s["state"] for s in samples], axis=0)
    demo_chunks = np.stack([s["demo_chunk"] for s in samples], axis=0)
    swapped_states = np.roll(states, shift=-1, axis=0)

    pred_chunks = np.zeros_like(demo_chunks, dtype=np.float64)
    swapped_pred_chunks = np.zeros_like(demo_chunks, dtype=np.float64)

    for i, s in enumerate(samples):
        out = policy.infer({"images": {"cam_high": s["img_chw"]}, "state": s["state"], "prompt": prompt})
        pred_chunks[i] = np.asarray(out["actions"], dtype=np.float64)[: demo_chunks.shape[1]]

        out_sw = policy.infer({"images": {"cam_high": s["img_chw"]}, "state": swapped_states[i], "prompt": prompt})
        swapped_pred_chunks[i] = np.asarray(out_sw["actions"], dtype=np.float64)[: demo_chunks.shape[1]]

        if (i + 1) % 25 == 0 or i + 1 == n:
            logging.info("[%s] 正常+状态替换推理进度 %d/%d", label, i + 1, n)

    del policy
    gc.collect()
    try:
        import jax
        jax.clear_caches()
    except Exception:
        pass

    metrics = compute_chunk_metrics(
        states=states,
        demo_chunks=demo_chunks,
        pred_chunks=pred_chunks,
        action_std=action_std,
        k_list=k_list,
        swapped_states=swapped_states,
        swapped_pred_chunks=swapped_pred_chunks,
    )
    return {
        "label": label,
        "checkpoint_dir": ckpt_dir,
        "discrete_state_input": discrete_state_input,
        "metrics": metrics,
    }


def main():
    parser = argparse.ArgumentParser(description="12 号文件 4.1 动作块与状态替换纵向诊断脚本")
    parser.add_argument(
        "--arm",
        action="append",
        required=True,
        help="可重复传入：label=checkpoint_dir（自动读 manifest 的 discrete_state_input，也可 label=dir=0|1 显式覆盖）",
    )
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

    arms = []
    for raw in args.arm:
        label, ckpt_dir, explicit = parse_arm_spec(raw)
        use_state = resolve_arm_discrete_state(ckpt_dir, explicit)
        arms.append((label, ckpt_dir, use_state))

    samples, action_std = _load_valid_chunk_samples(args.repo_id, args.num_frames, args.resize_size)

    # (e) 合理性检查：核对抽样 D_demo(k) 与 12 号文件 2.2 节基准表
    states = np.stack([s["state"] for s in samples], axis=0)
    demo_chunks = np.stack([s["demo_chunk"] for s in samples], axis=0)
    sanity = compute_chunk_metrics(states, demo_chunks, demo_chunks, action_std, DEFAULT_K_LIST)
    logging.info("=== D_demo(k) 合理性核对（12 维手臂关节均值 vs 12号文件全量基准）===")
    sanity_check: dict[str, Any] = {}
    for k in DEFAULT_K_LIST:
        got = sanity["joints12"][str(k)]["D_demo"]["mean"]
        ref = REFERENCE_D_DEMO_JOINTS12[k]
        sanity_check[str(k)] = {"sampled_mean": got, "ref_full20k_mean": ref, "diff": round(got - ref, 4)}
        logging.info("  k=%2d: sampled=%.4f | ref_20k=%.4f | diff=%+.4f", k, got, ref, got - ref)

    arm_results = []
    for label, ckpt_dir, use_state in arms:
        arm_results.append(
            _eval_one_arm(
                label=label,
                ckpt_dir=ckpt_dir,
                discrete_state_input=use_state,
                embodiment=args.embodiment,
                prompt=args.prompt,
                num_steps=args.num_steps,
                samples=samples,
                action_std=action_std,
                k_list=DEFAULT_K_LIST,
            )
        )

    payload = {
        "repo_id": args.repo_id,
        "num_frames": args.num_frames,
        "max_frame_index": 350,
        "chunk_len": 50,
        "resize_size": args.resize_size,
        "num_steps": args.num_steps,
        "action_std_14d": [round(float(x), 6) for x in action_std],
        "sampled_frames": [
            {"dataset_idx": s["dataset_idx"], "episode_index": s["episode_index"], "frame_index": s["frame_index"]}
            for s in samples
        ],
        "sanity_check_d_demo_joints12": sanity_check,
        "arms": arm_results,
    }
    json_path = out_dir / "diag1_action_chunk_and_state_swap.json"
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    # 生成 Markdown 摘要报告（突出 12 维手臂关节 k=10 主指标及全 k 表）
    lines = [
        "# 动作块与状态替换纵向诊断报告（12 号文件 4.1）",
        "",
        f"- 数据集：`{args.repo_id}`（过滤 `frame_index <= 350` 且 50 步同局，均匀抽取 `{args.num_frames}` 帧）",
        "- 主指标：**12 个手臂关节**（按全量 20,000 帧动作 std 归一化），核心观测点 **`k = 10`**（闭环执行长度）",
        "",
        "## 1. D_demo(k) 合理性核对（12 维手臂关节均值）",
        "",
        "| k | 抽样 100 帧均值 | 全量 20,000 帧基准 (12号表) | 差值 |",
        "| ---: | ---: | ---: | ---: |",
    ]
    for k in DEFAULT_K_LIST:
        sc = sanity_check[str(k)]
        lines.append(f"| {k} | {sc['sampled_mean']:.4f} | {sc['ref_full20k_mean']:.4f} | {sc['diff']:+.4f} |")

    lines += [
        "",
        "## 2. 主指标总表（12 维手臂关节，`k = 10` 核心对照）",
        "",
        "| Arm | `state` | `D_demo(10)` 均/中 [p25,p75] | `D_pred(10)` 均/中 [p25,p75] | `E(10)` 均/中 | `motion_ratio(10)` | `err_ratio(10)` | `follow_ratio(10)` |",
        "| --- | :---: | :---: | :---: | :---: | ---: | ---: | ---: |",
    ]
    for r in arm_results:
        m = r["metrics"]["joints12"]["10"]
        dd, dp, ee = m["D_demo"], m["D_pred"], m["E"]
        lines.append(
            f"| `{r['label']}` | `{r['discrete_state_input']}` | "
            f"{dd['mean']:.3f}/{dd['median']:.3f} [{dd['p25']:.3f},{dd['p75']:.3f}] | "
            f"{dp['mean']:.3f}/{dp['median']:.3f} [{dp['p25']:.3f},{dp['p75']:.3f}] | "
            f"{ee['mean']:.3f}/{ee['median']:.3f} | "
            f"**{m['motion_ratio']:.3f}** | **{m['err_ratio']:.3f}** | **{m['follow_ratio']:.3f}** |"
        )

    lines += [
        "",
        "## 3. 全块索引 k ∈ {0, 5, 10, 25, 49} 明细（12 维手臂关节：`motion_ratio / err_ratio / follow_ratio`）",
        "",
        "| Arm | k=0 | k=5 | k=10 | k=25 | k=49 |",
        "| --- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in arm_results:
        cells = []
        for k in DEFAULT_K_LIST:
            mk = r["metrics"]["joints12"][str(k)]
            cells.append(f"{mk['motion_ratio']:.2f} / {mk['err_ratio']:.2f} / {mk['follow_ratio']:.2f}")
        lines.append(f"| `{r['label']}` | " + " | ".join(cells) + " |")

    lines += [
        "",
        "## 4. 双夹爪（2 维单列，`k = 10`）与 14 维合计（参考，`k = 10`）",
        "",
        "| Arm | 夹爪 `D_demo / D_pred / motion_ratio / follow_ratio` | 14 维 `D_demo / D_pred / motion_ratio / follow_ratio` |",
        "| --- | :---: | :---: |",
    ]
    for r in arm_results:
        mg = r["metrics"]["grippers2"]["10"]
        ma = r["metrics"]["all14"]["10"]
        lines.append(
            f"| `{r['label']}` | "
            f"{mg['D_demo']['mean']:.3f} / {mg['D_pred']['mean']:.3f} / {mg['motion_ratio']:.3f} / {mg['follow_ratio']:.3f} | "
            f"{ma['D_demo']['mean']:.3f} / {ma['D_pred']['mean']:.3f} / {ma['motion_ratio']:.3f} / {ma['follow_ratio']:.3f} |"
        )

    md_text = "\n".join(lines) + "\n"
    md_path = out_dir / "diag1_action_chunk_and_state_swap.md"
    md_path.write_text(md_text, encoding="utf-8")
    print(md_text)
    logging.info("动作块与状态替换诊断完成: %s", json_path)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
