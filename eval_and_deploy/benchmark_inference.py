"""推理延迟与控制频率基准工具：扫描 Flow Matching 去噪步数并对比 JAX / PyTorch Eager / torch.compile。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np

PROJECT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from eval_and_deploy.serve_lora_policy import PRETRAINED_PRESETS, create_serving_policy
from openpi.policies import libero_policy
from train_config import LORA_MODES, is_official_aloha_sim_embodiment


def _try_get_peak_gpu_mem_mb() -> float | None:
    """尽量采集当前进程峰值 GPU 显存（MB）。"""
    try:
        import torch

        if torch.cuda.is_available():
            return round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)
    except Exception:
        pass
    try:
        import jax

        devs = jax.devices()
        if devs and devs[0].platform == "gpu":
            stats = devs[0].memory_stats()
            if stats and "peak_bytes_in_use" in stats:
                return round(stats["peak_bytes_in_use"] / (1024 * 1024), 1)
    except Exception:
        pass
    return None


def _make_sample_for_embodiment(embodiment: str | None) -> dict:
    """根据本体生成匹配的随机推理样本。"""
    if embodiment is None or embodiment == "libero_franka":
        return libero_policy.make_libero_example()
    if is_official_aloha_sim_embodiment(embodiment):
        return {
            "state": np.random.uniform(-1.0, 1.0, size=(14,)).astype(np.float32),
            "images": {"cam_high": np.random.randint(0, 256, size=(3, 224, 224), dtype=np.uint8)},
            "prompt": "Transfer cube" if "transfer_cube" in embodiment else "Insert the peg into the socket",
        }
    from custom_embodiment.robot_spec import load_embodiment_spec

    spec = load_embodiment_spec(embodiment)
    images = {
        slot: np.random.randint(0, 256, size=(224, 224, 3), dtype=np.uint8)
        for slot in spec.camera_map
    }
    return {
        "state": np.random.uniform(-1.0, 1.0, size=(spec.state_dim,)).astype(np.float32),
        "images": images,
        "prompt": spec.default_prompt or "perform manipulation task",
    }


def benchmark_single_setting(
    *,
    checkpoint_dir: str | None,
    pretrained: str | None,
    lora_mode: str,
    is_merged_dense: bool,
    embodiment: str | None,
    action_horizon: int | None,
    discrete_state_input: bool | None = None,
    num_steps: int,
    replan_steps: int,
    warmup: int,
    iters: int,
    pytorch_compile_mode: str | None,
    pytorch_device: str | None,
) -> dict:
    """对单一 (后端, 去噪步数) 组合执行预热与计时基准测试。"""
    policy = create_serving_policy(
        checkpoint_dir=checkpoint_dir,
        pretrained=pretrained,
        lora_mode=lora_mode,
        is_merged_dense=is_merged_dense,
        embodiment=embodiment,
        action_horizon=action_horizon,
        discrete_state_input=discrete_state_input,
        num_steps=num_steps,
        pytorch_compile_mode=pytorch_compile_mode,
        pytorch_device=pytorch_device,
    )

    sample = _make_sample_for_embodiment(embodiment)
    for _ in range(warmup):
        policy.infer(sample)

    e2e_ms: list[float] = []
    model_ms: list[float] = []
    for _ in range(iters):
        t0 = time.perf_counter()
        out = policy.infer(sample)
        e2e_ms.append((time.perf_counter() - t0) * 1000.0)
        if isinstance(out.get("policy_timing"), dict) and "infer_ms" in out["policy_timing"]:
            model_ms.append(float(out["policy_timing"]["infer_ms"]))

    e2e_arr = np.asarray(e2e_ms, dtype=np.float64)
    mean_e2e = float(np.mean(e2e_arr))
    mean_model = float(np.mean(model_ms)) if model_ms else mean_e2e
    return {
        "num_steps": num_steps,
        "replan_steps": replan_steps,
        "compile_mode": pytorch_compile_mode or "jax_jit",
        "mean_e2e_ms": round(mean_e2e, 2),
        "p50_e2e_ms": round(float(np.percentile(e2e_arr, 50)), 2),
        "p95_e2e_ms": round(float(np.percentile(e2e_arr, 95)), 2),
        "mean_model_ms": round(mean_model, 2),
        "query_hz": round(1000.0 / mean_e2e, 2) if mean_e2e > 0 else 0.0,
        "effective_control_hz": round(1000.0 * replan_steps / mean_e2e, 2) if mean_e2e > 0 else 0.0,
        "peak_gpu_mem_mb": _try_get_peak_gpu_mem_mb(),
    }


def format_benchmark_markdown(rows: list[dict], title: str) -> str:
    lines = [
        f"## {title}",
        "",
        "| 后端/编译模式 | 去噪步数 | Mean E2E (ms) | P95 (ms) | 模型耗时 (ms) | 查询频率 (Hz) | 等效控制频率 (Hz) | 峰值显存 (MB) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in rows:
        mem_str = f"{r['peak_gpu_mem_mb']:.1f}" if r["peak_gpu_mem_mb"] is not None else "N/A"
        lines.append(
            f"| `{r['compile_mode']}` | {r['num_steps']} | {r['mean_e2e_ms']:.2f} | {r['p95_e2e_ms']:.2f} "
            f"| {r['mean_model_ms']:.2f} | {r['query_hz']:.2f} | **{r['effective_control_hz']:.2f}** | {mem_str} |"
        )
    return "\n".join(lines) + "\n"


def parse_args():
    parser = argparse.ArgumentParser(description="π0.5 推理延迟与去噪步数基准测试")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--checkpoint-dir", help="本地 checkpoint 目录（支持 JAX LoRA / Dense JAX / PyTorch）")
    group.add_argument("--pretrained", choices=tuple(PRETRAINED_PRESETS), help="官方预训练权重")

    parser.add_argument("--label", default="pi05_benchmark")
    parser.add_argument("--lora-mode", choices=LORA_MODES, default="both")
    parser.add_argument("--embodiment", default=None, help="机器人本体预设名或 JSON 路径（默认 LIBERO）")
    parser.add_argument("--action-horizon", type=int, default=None, help="覆盖 action_horizon")
    parser.add_argument(
        "--discrete-state-input",
        action="store_true",
        help="仅官方 ALOHA 预设生效：开启 π0.5 离散关节状态输入（必须配合 --embodiment）",
    )
    parser.add_argument("--merged-dense", action="store_true")
    parser.add_argument("--num-steps-list", type=int, nargs="+", default=[10, 5, 3, 1], help="要扫描的去噪步数列表")
    parser.add_argument("--replan-steps", type=int, default=5, help="计算等效控制频率用的重规划步数")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument(
        "--pytorch-compile-mode",
        choices=("none", "default", "reduce-overhead", "max-autotune", "max-autotune-no-cudagraphs"),
        default=None,
    )
    parser.add_argument("--pytorch-device", default=None)
    parser.add_argument("--output-dir", default="eval_outputs/benchmark")
    return parser.parse_args()


def main():
    args = parse_args()
    rows = []
    for num_steps in args.num_steps_list:
        row = benchmark_single_setting(
            checkpoint_dir=args.checkpoint_dir,
            pretrained=args.pretrained,
            lora_mode=args.lora_mode,
            is_merged_dense=args.merged_dense,
            embodiment=args.embodiment,
            action_horizon=args.action_horizon,
            discrete_state_input=True if args.discrete_state_input else None,
            num_steps=num_steps,
            replan_steps=args.replan_steps,
            warmup=args.warmup,
            iters=args.iters,
            pytorch_compile_mode=args.pytorch_compile_mode,
            pytorch_device=args.pytorch_device,
        )
        rows.append(row)
        print(
            f"[num_steps={num_steps}] mean={row['mean_e2e_ms']} ms, "
            f"p95={row['p95_e2e_ms']} ms, ctrl={row['effective_control_hz']} Hz"
        )

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    md = format_benchmark_markdown(rows, title=f"推理延迟基准：{args.label}")
    (out_dir / f"{args.label}.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / f"{args.label}.md").write_text(md, encoding="utf-8")
    print("\n" + md)


if __name__ == "__main__":
    main()
