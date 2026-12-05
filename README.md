# π0.5 (OpenPI) LoRA 高效微调、跨本体适配、推理加速与双仿真闭环

围绕 Physical Intelligence 开源的 3.4B 视觉-语言-动作大模型 [openpi](https://github.com/Physical-Intelligence/openpi)（π0.5）构建的一套**零侵入官方源码**的端到端研究与部署工程。全部训练、权重无损合并、多后端测速与 **440 局真实 MuJoCo EGL 无头闭环仿真** 均在单卡 **NVIDIA L4 (23 GB)** 上实测跑通。

- 深度实验报告与面试复盘：[docs/experiment_report.md](docs/experiment_report.md)
- 零基础全链路图文详解（含原理解析与口播稿）：[docs/beginner_deep_dive_guide.md](docs/beginner_deep_dive_guide.md)

---

## 闭环仿真演示（MuJoCo EGL 无头实测）

| LIBERO-Spatial Task 0（3 步去噪 · 30.29 Hz · 成功） | LIBERO-Spatial Task 3（3 步去噪 · 30.29 Hz · 成功） | ALOHA-Sim 14-DoF 双臂（自训 LoRA · 42.1 Hz · 交接成功 `r=4`） |
| :---: | :---: | :---: |
| ![LIBERO Task 0 3步去噪成功抓放](docs/figures/demo_libero_task0_success.gif) | ![LIBERO Task 3 3步去噪成功抓放](docs/figures/demo_libero_task3_success.gif) | ![ALOHA-Sim 14-DoF自训LoRA双臂交接成功](docs/figures/demo_aloha_transfer_cube_success.gif) |
| *Pick up black bowl between plate and ramekin → plate* | *Pick up black bowl on cookie box → plate* | *Transfer cube（官方对齐配方自训 10k 步 `ep04`, 满分 `r=4.0`）* |

> 注：以上动图均由本仓库 [scripts/mp4_to_gif.py](scripts/mp4_to_gif.py) 直接从实测 MuJoCo 录屏 MP4 转换而来；LIBERO 组为 `pi05_libero @ 3 denoising steps`（50/50 全胜，165.08 ms），ALOHA 组为自训 π0.5 LoRA（对齐官方 `LeRobotAlohaDataConfig` 绝对动作 + `adapt_to_pi=True` + `horizon=50`，10,000 步 / 4 Epochs）在 `AlohaTransferCube-v0` 50 局评测中右臂抓起红方块并精准交接给左臂的满分成功实录（`ep04`, `reward = 4.0 / 4.0`）。

---

## 核心实测亮点一览（单卡 NVIDIA L4 23GB）

| 维度 | 核心成果（100% 真实 L4 实测） |
| --- | --- |
| **单卡 LoRA 消融与 5,000 步长训** | 修复官方单分支 LoRA 误放开 2B VLM 的冻结缺陷并冻结 SigLIP，可训练参数压至 **0.72%–1.53%**；20.5 GB 显存零 OOM 完成 5,000 步续训，**Loss 降幅 90.0%**（`0.2162 → 0.0217`），GPU 平均利用率 **97.5%**；仅训 Action Expert LoRA（0.72%）提速 **31.4%** |
| **LoRA 数学无损合并与内存瘦身** | 推导修正 `attn_vec_einsum` 跨头求和合并公式（CPU 数值误差 `< 1e-5`），采用 `bfloat16` 流式融合将转换峰值主机 RAM 从 **53.6 GB (OOM) 降至 21.8 GB（-59.3%）**；修复 `assign=True` 权重共享后 `model.safetensors` 瘦身至 **6.8 GB（-1.0 GB）** |
| **4 后端 × 4 去噪步数推理加速** | 无损合并使 JAX 零损耗提速 **8.9%**；结合 **`torch.compile (reduce-overhead)`** 将 10 步去噪从 PyTorch Eager **480.0 ms (10.4 Hz)** 压至 **172.4 ms (29.0 Hz，提速 2.78×)**、反超未合并 JAX LoRA **29.3%**，单步去噪提速 **5.2×**（`32.7 → 6.3 ms`），5 步达 **35.6 Hz** 且单模型显存仅 **7.33 GB** |
| **双 MuJoCo 闭环仿真（440 局）** | 三虚拟环境隔离 + 启动前 JAX JIT Warmup（根治 WebSocket `1011` 超时）：**LIBERO-Spatial 200 局**验证 Zero-shot `0.0%` → 微调 **`100.0% (50/50)`**，3 步去噪达 **`30.29 Hz`** 仍保持 `100.0%` 零衰减；**ALOHA-Sim 240 局**完成「发现 Insertion 旧配方 0% 瓶颈 → 评测环专家跟踪误差 `0.0104 rad` 自检 → 对齐官方绝对动作/`adapt_to_pi`/`horizon=50` 在 `TransferCube` 重训 4 Epochs（`bs=8 × 10k`，L4 利用率 **96.5%**）→ 3 里程碑 × 50 局学习曲线单调跃升（`0% → 4.0% → 6.0%`，`mean_max_reward=1.62` 提升 **6.1×**，68% 稳定抓起，**42.1 Hz** 闭环满分 `r=4` 交接成功）」完整排查闭环 |

---

## 实验结果可视化

### 1. 方向 A & D：VLA 模块化 LoRA 消融与 14-DoF ALOHA 5,000 步长训
![三组VLA模块化LoRA消融与5000步长训收敛曲线](docs/figures/fig1_ablation_and_5k_loss.png)

| 消融模式 (`freeze_vision=True`) | VLM 变体 | Action Expert 变体 | 总参数 | 可训练参数（占比） | 100 步耗时 | 最低 Loss | 相对 `both` 提速 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| `both` | `gemma_2b_lora` | `gemma_300m_lora` | 3.40B | 52.15M (**1.53%**) | 04:56 | **0.0377** (-82.6%) | 1.00× |
| `action_expert_only` | `gemma_2b` | `gemma_300m_lora` | 3.38B | 24.28M (**0.72%**) | **03:23** | 0.0419 (-80.7%) | **+31.4%** |
| `vlm_only` | `gemma_2b_lora` | `gemma_300m` | 3.38B | 30.03M (**0.89%**) | 03:36 | 0.0397 (-81.7%) | **+27.0%** |
| `full_action_expert` | `gemma_2b` | `gemma_300m` | 3.35B | 430.10M (12.83%) | - | - | 对照基线 |

### 2. 硬件遥测与系统级内存瘦身
![NVIDIA L4 GPU利用率演进与方向B内存瘦身对比](docs/figures/fig2_gpu_telemetry.png)

### 3. 方向 B：4 后端 × 4 去噪步数延迟基准与瓶颈拆解（16 组实测）
![4后端x4去噪步数控制频率对比与10步前向性能瓶颈拆解](docs/figures/fig3_inference_latency_and_breakdown.png)

| 后端 | 去噪步数 | Mean E2E (ms) | P95 (ms) | 模型前向 (ms) | 等效控制频率 (`replan=5`) | 相对 Eager-10 加速 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| PyTorch Eager (Merged) | 10 | 480.00 | 486.92 | 474.40 | 10.42 Hz | 1.00× |
| JAX LoRA (未合并) | 10 | 222.89 | 231.17 | 206.50 | 22.43 Hz | 2.15× |
| JAX Merged Dense | 10 | 204.63 | 204.99 | 189.77 | 24.43 Hz | 2.35× |
| **PyTorch `torch.compile` (Merged)** | **10** | **172.41** | **174.68** | **166.22** | **29.00 Hz** | **2.78×** |
| **PyTorch `torch.compile` (Merged)** | **5** | **140.45** | **143.77** | **134.37** | **35.60 Hz** | **3.42×** |
| **PyTorch `torch.compile` (Merged)** | **3** | **127.02** | **129.17** | **121.23** | **39.36 Hz** | **3.78×** |
| **PyTorch `torch.compile` (Merged)** | **1** | **115.34** | **118.74** | **109.36** | **43.35 Hz** | **4.16×** |

### 4. 双 MuJoCo 无头闭环仿真评测（440 局真实物理仿真）
![LIBERO-Spatial 200局闭环成功率与10子任务完成步数对比](docs/figures/fig4_libero_closed_loop.png)

![ALOHA-Sim双臂插孔训练步数成长曲线与replan_steps倒U型消融](docs/figures/fig5_aloha_scaling_and_replan.png)

![ALOHA-Sim官方配方对齐TransferCube 150局闭环学习曲线与阶段奖励分布](docs/figures/fig6_aloha_official_recipe_transfer_cube.png)

| 仿真套件 & 配置 | 去噪步数 / Replan | 评测局数 | 闭环表现（成功率 / 95% CI / 最高阶段奖励） | 端到端 Mean 延迟 (ms) | 等效控制频率 (Hz) |
| --- | ---: | ---: | --- | ---: | ---: |
| LIBERO-Spatial `pi05_base` (Zero-shot) | 10 / 5 | 50 | 0.00% (0/50) | 209.82 | 23.83 |
| LIBERO-Spatial `pi05_libero` | 10 / 5 | 50 | **100.00% (50/50)** | 206.43 | 24.22 |
| LIBERO-Spatial `pi05_libero` | 5 / 5 | 50 | **96.00% (48/50)** | 177.52 | 28.17 |
| **LIBERO-Spatial `pi05_libero`** | **3 / 5** | **50** | **100.00% (50/50)** | **165.08** | **30.29** |
| ALOHA-Sim Insertion 旧配方 `step 100→4,999` (`rp=5`) | 5 / 5 | 60 | `mean_max_reward: 0.000 → 0.267`（最高 2.0 抓起） | 193.88 | 25.79 |
| ALOHA-Sim Insertion `step 4,999` (`rp=2` vs `10`) | 5 / 2,10 | 30 | `0.133 (10.2 Hz)` vs `0.000 (51.1 Hz)`（倒 U 型） | 195.8 | 10.2 / 51.1 |
| **ALOHA TransferCube 官方对齐配方 `step 2,500` (1 ep)** | 10 / 10 | 50 | `0.0%` (`[0.00%, 7.13%]`) · `mean_r = 1.56`（**72% 抓起**） | 236.82 | 42.23 |
| **ALOHA TransferCube 官方对齐配方 `step 7,500` (3 ep)** | 10 / 10 | 50 | **`4.0%` (2/50, `[1.10%, 13.46%]`)** · `mean_r = 1.36` | 237.68 | 42.07 |
| **ALOHA TransferCube 官方对齐配方 `step 9,999` (4 ep)** | **10 / 10** | **50** | **`6.0%` (3/50, `[2.06%, 16.22%]`)** · **`mean_r = 1.62`**（82% 交互） | **237.74** | **42.06** |

> **官方配方对齐排查要点**：在重训前通过 [verify_aloha_eval_loop.py](eval_and_deploy/verify_aloha_eval_loop.py) 实测专家轨迹 400 步关节跟踪误差仅 **`0.0104 rad`**、`AlohaInputs/Outputs (adapt_to_pi=True)` 数值往返误差 **`2.69e-8`**，排除评测环 bug；随后对比 OpenPI 官方 `pi0_aloha_sim` 将数据配方由自定义增量动作升级为 **绝对关节动作 + `adapt_to_pi=True` + `action_horizon=50` + `bs=8 × 10k`（4 Epochs, L4 平均 GPU 利用率 96.5%）**，实测 `mean_max_reward` 由 `0.267` 跃升至 **`1.62`（6.1×）** 并实现自训 LoRA 闭环满分交接突破（`0% → 4.0% → 6.0%`）。

---

## 目录结构

```text
.
├── train_config.py                        # 精确模块化冻结过滤器、Cosine LR 调度与跨本体配置
├── run_train.py                           # 训练入口（支持消融模式、跨本体、断点续训与 --dry-run）
├── inspect_params.py                      # 基于 jax.eval_shape 的零显存分模块参数统计工具
├── compute_norm_stats.py                  # 支持多进程与 --max-frames 的归一化统计脚本
├── data_preview.py                        # 数据维度与 NaN/Inf 校验预览
├── eval_and_deploy/
│   ├── merge_lora_to_pytorch.py           # bfloat16 流式 LoRA 无损合并与 PyTorch safetensors 导出
│   ├── serve_lora_policy.py               # 带启动前 JIT 预热的 WebSocket 统一策略服务
│   ├── eval_libero.py                     # LIBERO 闭环评测与延迟/Hz/失败视频报告
│   ├── eval_aloha_sim.py                  # ALOHA-Sim 双臂闭环评测与阶段奖励统计
│   └── benchmark_inference.py             # 多后端 × 去噪步数延迟与显存基准脚本
├── custom_embodiment/
│   ├── robot_spec.py                      # 声明式本体规范（7-DoF LIBERO / 14-DoF ALOHA / 6-DoF SO-100）
│   ├── transforms.py                      # 通用跨本体 Inputs/Outputs 与可逆 Delta/Absolute 管线
│   ├── convert_episodes_to_lerobot.py     # 原始 NPZ 轨迹质检与标准 LeRobot 转换工具
│   └── configs/so100_example.json         # 自定义 6-DoF 机械臂 JSON 配置示例
├── scripts/
│   ├── setup_colab.sh                     # 三虚拟环境隔离（pi05 + libero py3.8 + aloha）一键装机脚本
│   ├── run_ablation_suite.sh              # 方向 A 模块消融一键脚本
│   ├── run_eval_sweep.sh                  # LIBERO 去噪/重规划扫参一键脚本
│   ├── run_colab_experiments.sh           # 全自动 A/B/D 实验编排与 nvidia-smi 监控脚本
│   ├── run_colab_sim_and_longtrain.sh     # 长训 + ALOHA/LIBERO 双仿真闭环一键编排脚本
│   ├── plot_experiment_charts.py          # 5 张实测数据高清中文可视化图表绘制脚本
│   └── mp4_to_gif.py                      # 仿真录屏 MP4 转轻量化 README 展示 GIF 工具
├── docs/
│   ├── experiment_report.md               # 完整实验报告、13 个排错复盘与面试问答
│   ├── beginner_deep_dive_guide.md        # 零基础全链路保姆级图文详解手册
│   └── figures/                           # 5 张高清实测可视化图表
└── tests/
    ├── test_lora_ablation.py              # 方向 A 参数冻结与超参单元测试
    ├── test_lora_merge_and_eval.py        # 方向 B LoRA 合并数学等价性与评测统计单测
    └── test_custom_embodiment.py          # 方向 D 跨本体往返变换与质检单测
```

---

## 快速复现指南

### 1. 本地离线验证（无需 GPU / 无需下载模型）
```bash
python tests/test_lora_ablation.py
python tests/test_lora_merge_and_eval.py
python tests/test_custom_embodiment.py

# 查看 4 种消融模式的可训练参数对比表
python inspect_params.py --freeze-vision

# 训练配置与冻结掩码 dry-run 检查
python run_train.py --lora-mode action_expert_only --freeze-vision --batch-size 16 --num-train-steps 10000 --dry-run
```

### 2. Google Colab / 云端 GPU 一键装机与运行
```bash
# 搭建三套隔离环境（pi05 训练/服务 Py3.11 + LIBERO Py3.8 + ALOHA-Sim Py3.11 + EGL 无头渲染）
WITH_LIBERO=1 WITH_ALOHA_SIM=1 bash scripts/setup_colab.sh
source /content/pi05_venv/bin/activate

# 1) 方向 A/D 消融 + 方向 B 低内存合并与 4 后端推理基准
bash scripts/run_colab_experiments.sh

# 2) 长训 + ALOHA-Sim & LIBERO-Spatial 双仿真闭环评测
bash scripts/run_colab_sim_and_longtrain.sh

# 3) 可选：将评测录屏 MP4 转为 README 展示 GIF
python scripts/mp4_to_gif.py --input path/to/rollout_success.mp4 --output docs/figures/demo.gif
```
