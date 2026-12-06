"""根据 NVIDIA L4 实测数据与 results/ JSON 生成 6 张高清中文实验可视化图表。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# 配置跨平台清晰中文字体与统一科研配色
plt.rcParams["font.sans-serif"] = ["PingFang SC", "Hiragino Sans GB", "Heiti TC", "Arial Unicode MS", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 180
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False
plt.rcParams["axes.grid"] = True
plt.rcParams["grid.alpha"] = 0.25
plt.rcParams["grid.linestyle"] = "--"

PROJECT_DIR = Path(__file__).resolve().parent.parent
REPO_FIG_DIR = PROJECT_DIR / "docs" / "figures"
RESULTS_DIR = PROJECT_DIR / "results"
EXTRA_OUTPUT_DIR: Path | None = None


def save_fig(fig: plt.Figure, filename: str) -> None:
    REPO_FIG_DIR.mkdir(parents=True, exist_ok=True)
    p_repo = REPO_FIG_DIR / filename
    fig.savefig(p_repo, bbox_inches="tight", facecolor="white")
    if EXTRA_OUTPUT_DIR is not None:
        EXTRA_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        fig.savefig(EXTRA_OUTPUT_DIR / filename, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"已生成图表: {p_repo}")


def plot_fig1_ablation_and_5k_loss():
    """图 1：三组 VLA 模块消融对比 + 5,000 步完整收敛曲线。"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.2))

    # --- 左图：100 步三组消融 Loss 曲线 ---
    steps_100 = [0, 10, 20, 30, 40, 50, 60, 70, 80, 90]
    loss_both = [0.2162, 0.1322, 0.1077, 0.0600, 0.0393, 0.0632, 0.0448, 0.0427, 0.0377, 0.0497]
    loss_ae = [0.2171, 0.1387, 0.1236, 0.0796, 0.0483, 0.0659, 0.0433, 0.0454, 0.0419, 0.0543]
    loss_vlm = [0.2164, 0.1369, 0.1218, 0.0768, 0.0404, 0.0675, 0.0468, 0.0503, 0.0397, 0.0529]

    ax1.plot(steps_100, loss_both, "-o", color="#2563EB", lw=2.3, ms=5, label="both（52.2M, 1.53% | 04:56）")
    ax1.plot(steps_100, loss_vlm, "-s", color="#10B981", lw=2.1, ms=5, label="vlm_only（30.0M, 0.89% | 03:36, +27%）")
    ax1.plot(steps_100, loss_ae, "-^", color="#F59E0B", lw=2.1, ms=5, label="action_expert_only（24.3M, 0.72% | 03:23, +31%）")
    ax1.annotate("both 最低点: 0.0377 (-82.6%)", xy=(80, 0.0377), xytext=(42, 0.015),
                 arrowprops=dict(arrowstyle="->", color="#2563EB", lw=1.2), fontsize=9.5, color="#1E40AF", fontweight="bold")
    ax1.set_title("方向 A：VLA 模块化 LoRA 消融收敛对比（100 步，L4）", fontsize=12, fontweight="bold", pad=10)
    ax1.set_xlabel("训练步数 (Step)")
    ax1.set_ylabel("Flow Matching 速度场 MSE Loss")
    ax1.set_ylim(0, 0.24)
    ax1.legend(frameon=True, facecolor="white", fontsize=8.8, loc="upper right")

    # --- 右图：0 -> 4900 步完整长训 Loss + GradNorm ---
    steps_5k = [
        0, 50, 100, 150, 200, 250, 300, 350, 400, 450, 500, 550, 600, 650, 700, 750, 800, 850, 900, 950,
        1000, 1050, 1100, 1150, 1200, 1300, 1400, 1500, 1600, 1700, 1800, 1900, 2000, 2100, 2200, 2300,
        2400, 2500, 2600, 2700, 2800, 2900, 3000, 3100, 3200, 3300, 3400, 3500, 3600, 3700, 3800, 3900,
        4000, 4100, 4200, 4300, 4400, 4500, 4600, 4700, 4800, 4900,
    ]
    loss_5k = [
        0.2162, 0.1305, 0.0534, 0.0456, 0.0432, 0.0470, 0.0364, 0.0371, 0.0342, 0.0419, 0.0348, 0.0368,
        0.0304, 0.0339, 0.0324, 0.0288, 0.0346, 0.0336, 0.0284, 0.0289, 0.0304, 0.0319, 0.0303, 0.0255,
        0.0151, 0.0328, 0.0302, 0.0294, 0.0299, 0.0331, 0.0272, 0.0349, 0.0286, 0.0284, 0.0296, 0.0273,
        0.0280, 0.0267, 0.0311, 0.0281, 0.0252, 0.0267, 0.0248, 0.0251, 0.0247, 0.0265, 0.0270, 0.0271,
        0.0230, 0.0243, 0.0273, 0.0217, 0.0218, 0.0252, 0.0238, 0.0232, 0.0235, 0.0245, 0.0228, 0.0245,
        0.0222, 0.0226,
    ]
    grad_5k = [
        0.7977, 0.5745, 0.3660, 0.3260, 0.3583, 0.3673, 0.3096, 0.2795, 0.2687, 0.3710, 0.2510, 0.2494,
        0.2478, 0.2524, 0.2502, 0.2328, 0.2632, 0.2732, 0.2337, 0.2257, 0.2344, 0.2424, 0.2297, 0.2190,
        0.1677, 0.2857, 0.2584, 0.2820, 0.2459, 0.2755, 0.2367, 1.0502, 0.2419, 0.2437, 0.2385, 0.2365,
        0.2333, 0.2242, 0.2602, 0.2302, 0.2108, 0.2356, 0.2144, 0.2102, 0.2101, 0.2207, 0.2197, 0.2259,
        0.1972, 0.2222, 0.2332, 0.2015, 0.2132, 0.2255, 0.2193, 0.2082, 0.2060, 0.2066, 0.2181, 0.2097,
        0.1981, 0.1985,
    ]

    ax2.plot(steps_5k, loss_5k, color="#2563EB", lw=2.2, label="训练 Loss（左轴）")
    ax2.axvline(1200, color="#6B7280", ls=":", lw=1.3)
    ax2.text(1260, 0.185, "断点续训起点\n(step 1200)", fontsize=8.5, color="#4B5563")
    ax2.annotate("最低稳态 Loss: 0.0217\n(相对初始 -90.0%)", xy=(3900, 0.0217), xytext=(2400, 0.085),
                 arrowprops=dict(arrowstyle="->", color="#2563EB", lw=1.2), fontsize=9.2, color="#1E40AF", fontweight="bold")
    ax2.set_title("5,000 步 14-DoF ALOHA 长训：Loss 与梯度范数演进", fontsize=12, fontweight="bold", pad=10)
    ax2.set_xlabel("训练步数 (Step)")
    ax2.set_ylabel("Training Loss", color="#2563EB")
    ax2.tick_params(axis="y", labelcolor="#2563EB")
    ax2.set_ylim(0, 0.235)

    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    ax2_r.plot(steps_5k, grad_5k, color="#EF4444", lw=1.4, alpha=0.65, ls="--", label="Grad Norm（右轴）")
    ax2_r.set_ylabel("Gradient L2 Norm", color="#DC2626")
    ax2_r.tick_params(axis="y", labelcolor="#DC2626")
    ax2_r.set_ylim(0, 1.15)
    ax2_r.grid(False)

    lines1, labels1 = ax2.get_legend_handles_labels()
    lines2, labels2 = ax2_r.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, labels1 + labels2, frameon=True, facecolor="white", fontsize=8.8, loc="upper right")

    fig.tight_layout()
    save_fig(fig, "fig1_ablation_and_5k_loss.png")


def plot_fig2_gpu_and_ram_optimization():
    """图 2：L4 GPU 利用率随长训跃升 + LoRA 合并导出主机内存与体积优化对比。"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.0))

    # --- 左图：GPU 平均利用率演进与稳态显存 ---
    stages = ["both\n(100步)", "expert_only\n(100步)", "vlm_only\n(100步)", "长训\n(1,200步)", "续训\n(5,000步)"]
    avg_utils = [41.3, 44.2, 51.3, 88.2, 97.5]
    peak_vram_gb = [20.56, 20.54, 20.54, 20.56, 20.54]
    colors = ["#93C5FD", "#93C5FD", "#93C5FD", "#3B82F6", "#1D4ED8"]

    bars = ax1.bar(stages, avg_utils, color=colors, width=0.56, edgecolor="#1E3A8A", lw=0.8)
    for bar, val, vram in zip(bars, avg_utils, peak_vram_gb):
        ax1.text(bar.get_x() + bar.get_width() / 2, val + 2.2, f"{val:.1f}%", ha="center", va="bottom",
                 fontsize=10, fontweight="bold", color="#1E3A8A")
        ax1.text(bar.get_x() + bar.get_width() / 2, 6, f"VRAM\n{vram:.1f}G", ha="center", va="bottom",
                 fontsize=8.2, color="white", fontweight="bold")
    ax1.axhline(100, color="#EF4444", ls=":", lw=1.1, alpha=0.6)
    ax1.set_ylim(0, 112)
    ax1.set_ylabel("全程平均 GPU 计算利用率 (%)")
    ax1.set_title("NVIDIA L4 (23 GB) 硬件利用率演进（长训摊薄 XLA 编译开销）", fontsize=11.5, fontweight="bold", pad=10)

    # --- 右图：方向 B 主机 RAM 与权重瘦身对比 ---
    labels = ["主机峰值 RAM\n(优化前 fp32)", "主机峰值 RAM\n(优化后 bf16流式)", "safetensors 体积\n(未恢复共享)", "safetensors 体积\n(恢复 Weight Tying)"]
    vals = [53.6, 21.8, 7.8, 6.8]
    bar_colors = ["#EF4444", "#10B981", "#F59E0B", "#2563EB"]
    b2 = ax2.bar(labels, vals, color=bar_colors, width=0.52)
    ax2.axhline(52.9, color="#DC2626", ls="--", lw=1.5, label="Colab L4 实例主机内存红线 (52.9 GB)")
    for bar, v in zip(b2, vals):
        ax2.text(bar.get_x() + bar.get_width() / 2, v + 1.2, f"{v:.1f} GB", ha="center", va="bottom",
                 fontsize=10, fontweight="bold")
    ax2.annotate("触发 OOM-Kill\n(Exit 137)", xy=(0, 53.6), xytext=(0.48, 56.5),
                 arrowprops=dict(arrowstyle="->", color="#DC2626"), fontsize=9, color="#B91C1C", fontweight="bold")
    ax2.annotate("-59.3% 内存！", xy=(1, 25.0), xytext=(1.15, 37.5),
                 arrowprops=dict(arrowstyle="->", color="#059669"), fontsize=9.5, color="#047857", fontweight="bold")
    ax2.annotate("-1.0 GB 去重", xy=(3, 10.2), xytext=(2.42, 22.0),
                 arrowprops=dict(arrowstyle="->", color="#1D4ED8"), fontsize=9.2, color="#1E40AF", fontweight="bold")
    ax2.set_ylim(0, 64)
    ax2.set_ylabel("内存 / 磁盘占用 (GB)")
    ax2.set_title("方向 B 系统级瘦身：消除 53.6 GB OOM 与权重共享去重", fontsize=11.5, fontweight="bold", pad=10)
    ax2.legend(frameon=True, facecolor="white", fontsize=8.8, loc="upper right")

    fig.tight_layout()
    save_fig(fig, "fig2_gpu_telemetry.png")


def plot_fig3_inference_benchmark():
    """图 3：4 后端 × 4 去噪步数（16 组）延迟与控制频率对比 + Prefix vs 去噪耗时拆解。"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.2))

    # --- 左图：4 后端 × 4 去噪步数的等效控制频率 (Hz) ---
    steps = [10, 5, 3, 1]
    x_pos = np.arange(len(steps))
    hz_eager = [10.42, 15.81, 19.69, 26.96]
    hz_jax_lora = [22.43, 26.27, 28.17, 30.04]
    hz_jax_merged = [24.43, 28.18, 30.17, 31.91]
    hz_pt_compile = [29.00, 35.60, 39.36, 43.35]

    ax1.plot(x_pos, hz_pt_compile, "-o", color="#2563EB", lw=2.6, ms=7, label="PyTorch torch.compile (Merged) — 最快")
    ax1.plot(x_pos, hz_jax_merged, "-s", color="#10B981", lw=2.2, ms=6, label="JAX Merged Dense（无损合并）")
    ax1.plot(x_pos, hz_jax_lora, "-^", color="#F59E0B", lw=2.0, ms=6, label="JAX LoRA（未合并）")
    ax1.plot(x_pos, hz_eager, "-d", color="#EF4444", lw=2.0, ms=6, label="PyTorch Eager（未编译）")

    ax1.axhline(30.0, color="#7C3AED", ls="--", lw=1.4, label="30 Hz 实时机械臂控制门槛")
    for i, (h_c, h_e) in enumerate(zip(hz_pt_compile, hz_eager)):
        ax1.text(i, h_c + 1.1, f"{h_c:.1f} Hz", ha="center", fontsize=8.8, color="#1E40AF", fontweight="bold")
        ax1.text(i, h_e - 2.6, f"{h_e:.1f}", ha="center", fontsize=8.2, color="#B91C1C")
    ax1.annotate("10 步满精度提速 2.78×\n(480 ms → 172 ms)", xy=(0, 29.00), xytext=(0.15, 18.0),
                 bbox=dict(boxstyle="round,pad=0.3", facecolor="#EFF6FF", edgecolor="#93C5FD"),
                 arrowprops=dict(arrowstyle="->", color="#2563EB", lw=1.3), fontsize=8.8, color="#1E40AF", fontweight="bold")

    ax1.set_xticks(x_pos)
    ax1.set_xticklabels([f"{s} 步去噪" for s in steps])
    ax1.set_ylim(5, 49)
    ax1.set_ylabel("等效控制频率 (Hz，replan_steps=5)")
    ax1.set_title("方向 B：4 后端 × 4 去噪步数控制频率对比（NVIDIA L4）", fontsize=11.5, fontweight="bold", pad=10)
    ax1.legend(frameon=True, facecolor="white", fontsize=8.4, loc="upper left")

    # --- 右图：10 步前向耗时拆解（Prefix vs Action Expert 去噪） ---
    backends = ["PyTorch Eager\n(474.4 ms)", "JAX LoRA\n(206.5 ms)", "JAX Merged\n(189.8 ms)", "PyTorch compile\n(166.2 ms)"]
    # 线性拆解：单步去噪 = (t_10 - t_1) / 9，Prefix 固定 = t_1 - 单步去噪
    t10 = np.array([474.40, 206.50, 189.77, 166.22])
    t1 = np.array([179.91, 149.81, 139.47, 109.36])
    per_step = (t10 - t1) / 9.0
    denoise_10 = per_step * 10.0
    prefix_cost = t10 - denoise_10

    x2 = np.arange(len(backends))
    ax2.bar(x2, prefix_cost, width=0.52, color="#3B82F6", label="Prefix 固定开销（SigLIP ViT + Gemma-2B）")
    ax2.bar(x2, denoise_10, width=0.52, bottom=prefix_cost, color="#F59E0B", label="10 步 Flow Matching 去噪开销（Action Expert）")

    for i in range(len(backends)):
        ax2.text(i, prefix_cost[i] / 2, f"{prefix_cost[i]:.0f} ms\n({prefix_cost[i]/t10[i]*100:.0f}%)",
                 ha="center", va="center", color="white", fontsize=8.8, fontweight="bold")
        ax2.text(i, prefix_cost[i] + denoise_10[i] / 2, f"{denoise_10[i]:.0f} ms\n({per_step[i]:.1f}/步)",
                 ha="center", va="center", color="#111827", fontsize=8.5, fontweight="bold")

    ax2.set_xticks(x2)
    ax2.set_xticklabels(backends, fontsize=9)
    ax2.set_ylim(0, 540)
    ax2.set_ylabel("单次前向推理模型耗时 (ms)")
    ax2.set_title("10 步推理性能瓶颈拆解：编译后单步去噪压低 5.2×", fontsize=11.5, fontweight="bold", pad=10)
    ax2.legend(frameon=True, facecolor="white", fontsize=8.6, loc="upper right")

    fig.tight_layout()
    save_fig(fig, "fig3_inference_latency_and_breakdown.png")


def plot_fig4_libero_closed_loop():
    """图 4：LIBERO-Spatial 200 局闭环成功率 vs 控制频率 + 10 子任务完成步数对比。"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.0))

    # --- 左图：4 组 LIBERO 闭环成功率 + 控制频率双轴 ---
    labels = ["pi05_base\n(Zero-shot, 10步)", "pi05_libero\n(10步标准)", "pi05_libero\n(5步加速)", "pi05_libero\n(3步极限)"]
    sr = [0.0, 100.0, 96.0, 100.0]
    hz = [23.83, 24.22, 28.17, 30.29]
    x = np.arange(len(labels))

    b = ax1.bar(x, sr, width=0.5, color=["#9CA3AF", "#3B82F6", "#60A5FA", "#10B981"], alpha=0.9, label="闭环任务成功率（左轴）")
    for bar, s in zip(b, sr):
        ax1.text(bar.get_x() + bar.get_width() / 2, s + 2.5, f"{s:.0f}%", ha="center", fontsize=10.5, fontweight="bold")
    ax1.set_ylim(0, 118)
    ax1.set_ylabel("LIBERO-Spatial 成功率 (%，每组 50 局)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=9)
    ax1.set_title("LIBERO-Spatial 200 局闭环：3 步去噪达 30.29 Hz 且 100% 成功", fontsize=11.2, fontweight="bold", pad=10)

    ax1_r = ax1.twinx()
    ax1_r.spines["top"].set_visible(False)
    ax1_r.plot(x, hz, "-o", color="#DC2626", lw=2.4, ms=7, label="等效控制频率 Hz（右轴）")
    for i, h in enumerate(hz):
        ax1_r.text(i, h + 0.65, f"{h:.2f} Hz", ha="center", fontsize=8.8, color="#B91C1C", fontweight="bold")
    ax1_r.set_ylim(18, 34)
    ax1_r.set_ylabel("等效控制频率 (Hz)", color="#DC2626")
    ax1_r.tick_params(axis="y", labelcolor="#DC2626")
    ax1_r.grid(False)

    l1, lb1 = ax1.get_legend_handles_labels()
    l2, lb2 = ax1_r.get_legend_handles_labels()
    ax1.legend(l1 + l2, lb1 + lb2, frameon=True, facecolor="white", fontsize=8.6, loc="center left")

    # --- 右图：10 个子任务平均完成步数对比 ---
    tasks = [f"T{i}" for i in range(10)]
    st_10 = [88.8, 106.4, 99.6, 86.0, 123.6, 100.6, 101.0, 120.8, 99.0, 116.0]
    st_5 = [83.8, 105.2, 100.6, 84.8, 125.4, 117.2, 100.6, 119.4, 98.2, 137.8]
    st_3 = [88.0, 103.8, 100.2, 87.8, 127.8, 93.0, 99.4, 117.4, 95.8, 125.0]
    xt = np.arange(10)
    w = 0.26

    ax2.bar(xt - w, st_10, width=w, color="#2563EB", label=f"10 步 (均 {np.mean(st_10):.1f} 步)")
    ax2.bar(xt, st_5, width=w, color="#F59E0B", label=f"5 步 (均 {np.mean(st_5):.1f} 步)")
    ax2.bar(xt + w, st_3, width=w, color="#10B981", label=f"3 步 (均 {np.mean(st_3):.1f} 步)")
    ax2.set_xticks(xt)
    ax2.set_xticklabels(tasks)
    ax2.set_xlabel("LIBERO-Spatial 10 个子任务 (Task 0 – Task 9)")
    ax2.set_ylabel("平均完成步数（越低越干脆）")
    ax2.set_ylim(0, 160)
    ax2.set_title("逐子任务执行步数：3 步去噪动作干脆度与 10 步几乎一致", fontsize=11.2, fontweight="bold", pad=10)
    ax2.legend(frameon=True, facecolor="white", fontsize=8.8, loc="upper left")

    fig.tight_layout()
    save_fig(fig, "fig4_libero_closed_loop.png")


def plot_fig5_aloha_scaling_and_replan():
    """图 5：ALOHA-Sim 训练步数单调成长曲线 + replan_steps 倒 U 型消融。"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.0))

    # --- 左图：100 -> 1200 -> 3000 -> 5000 步成长曲线 ---
    milestones = ["100 步\n(400 帧)", "1,200 步\n(4,800 帧)", "3,000 步\n(1.2万帧)", "5,000 步\n(2.0万帧)"]
    rewards = [0.000, 0.067, 0.133, 0.267]
    unlocked = ["全 0 未接触", "解锁 1.0 (触碰)", "解锁 2.0 (抓起!)", "3 局交互 (最高 2.0)"]
    xm = np.arange(len(milestones))

    ax1.plot(xm, rewards, "-o", color="#2563EB", lw=2.8, ms=9)
    ax1.fill_between(xm, rewards, color="#93C5FD", alpha=0.25)
    for i, (r, tag) in enumerate(zip(rewards, unlocked)):
        ax1.text(i, r + 0.020, f"{r:.3f}\n({tag})", ha="center", va="bottom",
                 fontsize=8.6, color="#1E3A8A", fontweight="bold")
    ax1.set_xticks(xm)
    ax1.set_xticklabels(milestones)
    ax1.set_xlim(-0.42, 3.42)
    ax1.set_ylim(-0.01, 0.35)
    ax1.set_ylabel("平均最高阶段奖励 (mean_max_reward，满分 4.0)")
    ax1.set_title("ALOHA-Sim 双臂插孔：训练步数单调 2× 阶梯成长曲线", fontsize=11.4, fontweight="bold", pad=10)

    # --- 右图：replan_steps = 2 / 5 / 10 倒 U 型消融 ---
    rp_labels = ["replan = 2\n(过频重采样)", "replan = 5\n(闭环最佳甜点)", "replan = 10\n(长开环无纠偏)"]
    rp_rewards = [0.133, 0.267, 0.000]
    rp_hz = [10.21, 25.79, 51.08]
    xr = np.arange(len(rp_labels))

    b = ax2.bar(xr, rp_rewards, width=0.48, color=["#F59E0B", "#10B981", "#EF4444"], alpha=0.9, label="平均最高阶段奖励（左轴）")
    for bar, r in zip(b, rp_rewards):
        ax2.text(bar.get_x() + bar.get_width() / 2, r + 0.012, f"{r:.3f}", ha="center", fontsize=10.5, fontweight="bold")
    ax2.set_xticks(xr)
    ax2.set_xticklabels(rp_labels, fontsize=9.2)
    ax2.set_ylim(0, 0.34)
    ax2.set_ylabel("平均最高阶段奖励 (step 4999, 15 局)")
    ax2.set_title("Action Chunk 重规划周期消融：经典倒 U 型权衡", fontsize=11.4, fontweight="bold", pad=10)

    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    ax2_r.plot(xr, rp_hz, "-s", color="#2563EB", lw=2.3, ms=7, label="等效控制频率 Hz（右轴）")
    for i, h in enumerate(rp_hz):
        ax2_r.text(i, h + 3.2, f"{h:.1f} Hz", ha="center", fontsize=8.8, color="#1E3A8A", fontweight="bold",
                   bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="#BFDBFE", alpha=0.9))
    ax2_r.set_ylim(0, 62)
    ax2_r.set_ylabel("等效控制频率 (Hz)", color="#2563EB")
    ax2_r.tick_params(axis="y", labelcolor="#2563EB")
    ax2_r.grid(False)

    l1, lb1 = ax2.get_legend_handles_labels()
    l2, lb2 = ax2_r.get_legend_handles_labels()
    ax2.legend(l1 + l2, lb1 + lb2, frameon=True, facecolor="white", fontsize=8.6, loc="upper left")

    fig.tight_layout()
    save_fig(fig, "fig5_aloha_scaling_and_replan.png")


def plot_fig6_aloha_official_transfer_cube():
    """图 6：官方数据配方对齐（AlohaTransferCube-v0）50 局评测曲线与阶段奖励分布（数据来自 results/ JSON）。"""
    json_path = RESULTS_DIR / "aloha_official_transfer_cube.json"
    if not json_path.is_file():
        print(f"跳过图 6：未找到数据文件 {json_path}")
        return
    data = json.loads(json_path.read_text(encoding="utf-8"))
    runs = data.get("runs", {})
    ref = data.get("reference_baseline", {})
    ref_sr = float(ref.get("success_rate_pct", 83.0))

    has_st1 = "st1" in runs and bool(runs["st1"].get("checkpoints"))
    primary_key = "st1" if has_st1 else "st0"
    primary_ckpts = runs[primary_key]["checkpoints"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 5.8))
    fig.patch.set_facecolor("white")

    # 左图：成功率（带 95% Wilson CI）+ 抓起率（r>=2）对比 + ACT 模型卡 83.0% 参考线
    if has_st1:
        st0_ckpts = runs["st0"]["checkpoints"]
        st1_ckpts = runs["st1"]["checkpoints"]
        s0 = [c["epochs"] for c in st0_ckpts]
        y0 = [c["success_rate_pct"] for c in st0_ckpts]
        g0 = [c["grasp_or_better_pct"] for c in st0_ckpts]
        e0 = np.vstack([
            [c["success_rate_pct"] - c["success_rate_ci95_pct"][0] for c in st0_ckpts],
            [c["success_rate_ci95_pct"][1] - c["success_rate_pct"] for c in st0_ckpts],
        ])
        s1 = [c["epochs"] for c in st1_ckpts]
        y1 = [c["success_rate_pct"] for c in st1_ckpts]
        g1 = [c["grasp_or_better_pct"] for c in st1_ckpts]
        e1 = np.vstack([
            [c["success_rate_pct"] - c["success_rate_ci95_pct"][0] for c in st1_ckpts],
            [c["success_rate_ci95_pct"][1] - c["success_rate_pct"] for c in st1_ckpts],
        ])

        # st0 缺 Epoch 2：用细点线跨越缺口并显式标注，避免误解为连续实测
        s0_arr, y0_arr, g0_arr = np.array(s0), np.array(y0), np.array(g0)
        # 抓起率曲线（虚线/点划线）
        ax1.plot(s0_arr, g0_arr, ":", color="#64748B", lw=1.4, alpha=0.65)
        ax1.plot(s0_arr[s0_arr >= 3], g0_arr[s0_arr >= 3], "--o", color="#475569", lw=2.0, ms=6, mfc="white", mew=1.6,
                 label="st0 抓起率 r≥2 (Epoch 2 未评)")
        ax1.plot(s0_arr[s0_arr == 1], g0_arr[s0_arr == 1], "o", color="#475569", ms=6, mfc="white", mew=1.6)
        ax1.plot(s1, g1, "-.^", color="#0284C7", lw=2.1, ms=6.5,
                 label="st1 抓起率 r≥2 (n=50/点)")

        # 成功率曲线（实线 + 95% Wilson CI；x 略微错开防误差棒重叠）
        ax1.plot(s0_arr - 0.04, y0_arr, ":", color="#64748B", lw=1.3, alpha=0.65)
        ax1.errorbar(s0_arr - 0.04, y0_arr, yerr=e0, fmt="o", color="#475569", lw=1.8, ms=5.8, capsize=3.5,
                     label="st0 成功率 r=4 (带 95% CI)")
        ax1.plot(s0_arr[s0_arr >= 3] - 0.04, y0_arr[s0_arr >= 3], "-", color="#475569", lw=1.9)

        ax1.errorbar(np.array(s1) + 0.04, y1, yerr=e1, fmt="-s", color="#1D4ED8", lw=2.4, ms=6.5, capsize=4.5,
                     label="st1 成功率 r=4 (带 95% CI)")

        # 标出 st0 Epoch 2 缺失点（标注放在点线下方，避开 83% 参考线）
        ax1.plot([2.0], [65.0], marker="x", color="#94A3B8", ms=7.5, mew=1.9)
        ax1.annotate("st0 缺 Epoch 2\n(未补评)", xy=(2.0, 63.5), xytext=(2.0, 47.0),
                     ha="center", va="top", fontsize=8.0, color="#475569",
                     bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#CBD5E1", alpha=0.92),
                     arrowprops=dict(arrowstyle="->", color="#94A3B8", lw=1.1))

        # 抓起率数值标注
        for xv, gv in zip(s0, g0):
            ax1.text(xv, gv + 3.2, f"{gv:.0f}%", ha="center", va="bottom", fontsize=8.4, color="#475569", fontweight="bold")
        for xv, gv in zip(s1, g1):
            if xv <= 2:
                ax1.text(xv + 0.08, gv + 3.8, f"{gv:.0f}%", ha="left", va="bottom", fontsize=8.4, color="#0369A1", fontweight="bold")
            else:
                ax1.text(xv - 0.06, gv + 3.6, f"{gv:.0f}%", ha="center", va="bottom", fontsize=8.4, color="#0369A1", fontweight="bold")

        # 成功率数值标注（略微右移避开误差棒顶部与抓起率曲线）
        for xv, yv, c in zip(s1, y1, st1_ckpts):
            if c["total_successes"] > 0:
                ax1.text(xv + 0.14, c["success_rate_ci95_pct"][1] + 1.2,
                         f"{yv:.0f}% ({c['total_successes']}/50)",
                         ha="center", va="bottom", fontsize=8.3, fontweight="bold", color="#1E3A8A")
        for xv, yv, c in zip(s0, y0, st0_ckpts):
            if c["total_successes"] > 0:
                ax1.text(xv - 0.14, yv - 4.8, f"st0:{yv:.0f}%",
                         ha="center", va="top", fontsize=7.8, color="#475569")

        ax1.set_xticks([1, 2, 3, 4])
        ax1.set_xticklabels(["1 ep\n(2,500)", "2 ep\n(5,000)", "3 ep\n(7,500)", "4 ep\n(9,999)"], fontsize=9.5)
        ax1.set_xlim(0.65, 4.45)
        ax1.set_xlabel("训练量（Epoch / 步数，每 Epoch = 20,000 帧）")
        ax1.set_title("A. 状态输入对照：成功率 (r=4) 与抓起率 (r≥2)", fontsize=11.3, fontweight="bold", pad=10)
    else:
        x = np.arange(len(primary_ckpts))
        labels = [f"{c['step']:,} 步\n({c['epochs']:.0f} Epoch)" for c in primary_ckpts]
        sr = np.array([c["success_rate_pct"] for c in primary_ckpts])
        ci_low = np.array([c["success_rate_ci95_pct"][0] for c in primary_ckpts])
        ci_high = np.array([c["success_rate_ci95_pct"][1] for c in primary_ckpts])
        yerr = np.vstack([sr - ci_low, ci_high - sr])
        ax1.bar(x, sr, width=0.42, color="#60A5FA", edgecolor="#1D4ED8", lw=1.4, label="闭环成功率 % (满分 r=4, n=50)")
        ax1.errorbar(x, sr, yerr=yerr, fmt="none", ecolor="#1D4ED8", elinewidth=1.6, capsize=5, label="95% Wilson 置信区间")
        for xi, val, hi, c in zip(x, sr, ci_high, primary_ckpts):
            ax1.text(xi, hi + 1.6, f"{val:.1f}% ({c['total_successes']}/{c['total_episodes']})",
                     ha="center", va="bottom", fontsize=9.2, fontweight="bold", color="#1D4ED8")
        ax1.set_xticks(x)
        ax1.set_xticklabels(labels, fontsize=10)
        ax1.set_title("A. TransferCube 官方数据配方 50 局成功率（95% Wilson CI）", fontsize=11.4, fontweight="bold", pad=10)

    ax1.axhline(ref_sr, color="#DC2626", ls="--", lw=1.5,
                label=f"LeRobot ACT 参考: {ref_sr:.1f}% (500 局，HF 模型卡)")
    ax1.set_ylim(-6, 108)
    ax1.set_yticks([0, 20, 40, 60, 80, 100])
    ax1.set_ylabel("比例 (%)（成功率 r=4 / 抓起率 r≥2）", fontsize=10.5, fontweight="bold")
    ax1.legend(loc="upper center", ncol=2, fontsize=7.8, framealpha=0.95, columnspacing=0.9)

    # 右图：主实验各里程碑 50 局阶段奖励分布（0/1/2/3/4）
    xr = np.arange(len(primary_ckpts))
    r_labels = [f"{c['step']:,} 步\n({c['epochs']:.0f} ep)" for c in primary_ckpts]
    r0 = np.array([int(c["reward_distribution"].get("0", 0)) for c in primary_ckpts])
    r1 = np.array([int(c["reward_distribution"].get("1", 0)) for c in primary_ckpts])
    r2 = np.array([int(c["reward_distribution"].get("2", 0)) for c in primary_ckpts])
    r3 = np.array([int(c["reward_distribution"].get("3", 0)) for c in primary_ckpts])
    r4 = np.array([int(c["reward_distribution"].get("4", 0)) for c in primary_ckpts])

    ax2.bar(xr, r0, width=0.50, color="#E5E7EB", edgecolor="#9CA3AF", label="r=0 未触碰")
    ax2.bar(xr, r1, width=0.50, bottom=r0, color="#FDE68A", edgecolor="#D97706", label="r=1 碰到右爪")
    ax2.bar(xr, r2, width=0.50, bottom=r0 + r1, color="#38BDF8", edgecolor="#0284C7", label="r=2 右爪提离桌面")
    if np.any(r3 > 0):
        ax2.bar(xr, r3, width=0.50, bottom=r0 + r1 + r2, color="#A78BFA", edgecolor="#7C3AED", label="r=3 碰到左爪")
    ax2.bar(xr, r4, width=0.50, bottom=r0 + r1 + r2 + r3, color="#16A34A", edgecolor="#15803D", label="r=4 左爪接住离桌")

    for i, c in enumerate(primary_ckpts):
        if r0[i] >= 3:
            ax2.text(xr[i], r0[i] / 2, f"{r0[i]}", ha="center", va="center", fontsize=9, color="#374151")
        if r1[i] >= 3:
            ax2.text(xr[i], r0[i] + r1[i] / 2, f"{r1[i]}", ha="center", va="center", fontsize=9, color="#92400E")
        if r2[i] >= 4:
            ax2.text(xr[i], r0[i] + r1[i] + r2[i] / 2, f"{r2[i]}", ha="center", va="center", fontsize=9.2, fontweight="bold", color="#0C4A6E")
        if r4[i] > 0:
            ax2.text(xr[i], c["total_episodes"] + 0.9, f"成功 {r4[i]}/{c['total_episodes']}",
                     ha="center", va="bottom", fontsize=9.2, fontweight="bold", color="#15803D")

    ax2.set_ylim(0, 62)
    ax2.set_yticks([0, 10, 20, 30, 40, 50])
    ax2.set_xticks(xr)
    ax2.set_xticklabels(r_labels, fontsize=9.8)
    ax2.set_ylabel("局数（每组 n = 50 局）", fontsize=10.8, fontweight="bold")
    title_tag = "st1（状态输入开）" if has_st1 else "st0（状态输入关）"
    ax2.set_title(f"B. 每组 50 局阶段奖励分布（{title_tag}）", fontsize=11.4, fontweight="bold", pad=10)
    ax2.legend(loc="upper center", ncol=4, fontsize=8.2, framealpha=0.95, columnspacing=0.8)

    fig.suptitle(
        "AlohaTransferCube-v0 官方数据配方实测（绝对关节动作 + adapt_to_pi=True + action_horizon=50）",
        fontsize=12.2,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    save_fig(fig, "fig6_aloha_official_recipe_transfer_cube.png")


def main():
    global EXTRA_OUTPUT_DIR
    parser = argparse.ArgumentParser(description="生成项目实验可视化图表")
    parser.add_argument("--extra-output-dir", default=None, help="可选：额外同步保存图表的目录")
    args = parser.parse_args()
    if args.extra_output_dir:
        EXTRA_OUTPUT_DIR = Path(args.extra_output_dir)

    plot_fig1_ablation_and_5k_loss()
    plot_fig2_gpu_and_ram_optimization()
    plot_fig3_inference_benchmark()
    plot_fig4_libero_closed_loop()
    plot_fig5_aloha_scaling_and_replan()
    plot_fig6_aloha_official_transfer_cube()
    print("全部 6 张高清可视化图表生成完成！")


if __name__ == "__main__":
    main()
