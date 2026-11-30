# π0.5 (OpenPI) LoRA 高效微调、推理优化与跨本体适配平台

围绕 Physical Intelligence 的 [openpi](https://github.com/Physical-Intelligence/openpi) 构建的一套**零侵入官方源码**的 π0.5（VLA）微调、消融实验、部署加速与跨本体迁移工程，目标是在单卡消费级/云端 GPU（RTX 4090 / L4 / A100）上完成从训练到仿真闭环评测的完整研究闭环。

## 核心工作（三大方向）

### 方向 A：VLA 模块化 LoRA 消融框架
- 针对 OpenPI 官方 `Pi0Config.get_freeze_filter()` 在单分支 LoRA 下会误放开另一分支主干（如仅给 Action Expert 加 LoRA 时未冻结 2B VLM）的问题，在 [train_config.py](train_config.py) 中实现了精确的模块化冻结掩码与适配中短程 LoRA 的 Cosine 学习率调度器。
- 支持 4 组严格对照消融模式（均支持 `--freeze-vision` 额外控制 SigLIP 视觉编码器冻结）：

| 消融模式 (`freeze_vision=True`) | VLM 变体 | Action Expert 变体 | 总参数 | 可训练参数 | 可训练占比 |
| --- | --- | --- | ---: | ---: | ---: |
| `both` | `gemma_2b_lora` | `gemma_300m_lora` | 3.40B | 52.15M | 1.53% |
| `action_expert_only` | `gemma_2b` | `gemma_300m_lora` | 3.38B | 24.28M | 0.72% |
| `vlm_only` | `gemma_2b_lora` | `gemma_300m` | 3.38B | 30.03M | 0.89% |
| `full_action_expert` | `gemma_2b` | `gemma_300m` | 3.35B | 430.10M | 12.83% |

- 提供零显存消耗的参数树检查工具 [inspect_params.py](inspect_params.py)（基于 `jax.eval_shape`）与 `--dry-run` 模式。

### 方向 B：LIBERO 闭环评测、推理控制频率优化与 LoRA 无损合并导出 PyTorch
- **LoRA 无损合并与 PyTorch 导出**（[eval_and_deploy/merge_lora_to_pytorch.py](eval_and_deploy/merge_lora_to_pytorch.py)）：
  - 解决官方 `convert_jax_model_to_pytorch.py` 不支持 LoRA checkpoint 且依赖路径名包含 `"pi05"` 的问题；
  - 严格对齐 `openpi/models/lora.py` 的 Einsum（含 `attn_vec_einsum` 的跨头求和合并公式）与 FeedForward 数学定义，将 LoRA 增量无损融回 Dense 权重（CPU 单元测试数值误差 `< 1e-5`），实现**零推理开销部署**，并直接导出 PyTorch `model.safetensors`。
- **闭环评测与控制频率分析**（[eval_and_deploy/serve_lora_policy.py](eval_and_deploy/serve_lora_policy.py)、[eval_and_deploy/eval_libero.py](eval_and_deploy/eval_libero.py)、[eval_and_deploy/benchmark_inference.py](eval_and_deploy/benchmark_inference.py)）：
  - 支持灵活扫描 Flow Matching 去噪步数（`--num-steps 10/5/3/1`）与重规划周期（`--replan-steps 10/5/2`）；
  - 自动统计逐任务成功率、端到端与模型侧延迟（Mean / P50 / P95）、等效控制频率（Hz）、失败案例清单及按策略保存的评测视频，自动输出 `eval_summary.json` 与 `eval_report.md`。

### 方向 D：跨机器人本体与自定义 LeRobot 数据集适配
- 声明式本体规范 [custom_embodiment/robot_spec.py](custom_embodiment/robot_spec.py) 与通用变换管线 [custom_embodiment/transforms.py](custom_embodiment/transforms.py)：
  - 内置 `libero_franka`（7-DoF）、`aloha_bimanual` / `aloha_bimanual_3cam`（14-DoF 双臂）、`so100_single_arm`（6-DoF 低成本单臂）预设，同时支持外部 JSON 配置文件（见 [custom_embodiment/configs/so100_example.json](custom_embodiment/configs/so100_example.json)）；
  - 自动处理 CHW/HWC 图像解析、缺失相机零填充与 `image_mask=False`、32-dim 动作空间自动填充/裁剪，以及基于 `delta_action_mask` 的训练-推理可逆 Delta/Absolute 转换。
- 提供原始 `.npz` 轨迹质检与转标准 LeRobot 数据集工具 [custom_embodiment/convert_episodes_to_lerobot.py](custom_embodiment/convert_episodes_to_lerobot.py)。

---

## 目录结构

```text
.
├── train_config.py                     # 方向 A/D 统一训练配置、精确冻结过滤与 LR 调度
├── run_train.py                        # 训练入口（支持消融模式、跨本体与 --dry-run）
├── inspect_params.py                   # 零显存分模块参数统计工具
├── compute_norm_stats.py               # 归一化统计量计算（支持多本体）
├── data_preview.py                     # 数据维度与 NaN/Inf 校验预览
├── eval_and_deploy/
│   ├── serve_lora_policy.py            # 统一策略服务（JAX LoRA / Dense / PyTorch / 去噪步数）
│   ├── eval_libero.py                  # LIBERO 闭环评测与延迟/Hz/失败案例汇总
│   ├── merge_lora_to_pytorch.py        # LoRA 数学无损合并与 PyTorch safetensors 导出
│   └── benchmark_inference.py          # 去噪步数 & JAX/PyTorch(eager/compile) 延迟基准
├── custom_embodiment/
│   ├── robot_spec.py                   # 声明式本体规范与内置跨本体预设
│   ├── transforms.py                   # 通用跨本体 Inputs/Outputs 与 DataConfigFactory
│   ├── convert_episodes_to_lerobot.py  # 原始 NPZ 轨迹质检与 LeRobot 转换工具
│   └── configs/so100_example.json      # 自定义 6-DoF 机械臂 JSON 配置示例
├── scripts/
│   ├── run_ablation_suite.sh           # 一键串行跑完方向 A 模块消融套件
│   └── run_eval_sweep.sh               # 一键扫描去噪步数与重规划步数的 LIBERO 评测
└── tests/
    ├── test_lora_ablation.py           # 方向 A 参数冻结与超参单元测试
    ├── test_lora_merge_and_eval.py     # 方向 B LoRA 合并数学等价性与评测统计单测
    └── test_custom_embodiment.py       # 方向 D 跨本体往返变换与质检单测
```

---

## 本地离线验证（无需 GPU / 无需下载模型）

```bash
python tests/test_lora_ablation.py
python tests/test_lora_merge_and_eval.py
python tests/test_custom_embodiment.py

# 查看 4 种消融模式的参数量对比表
python inspect_params.py --freeze-vision

# 训练配置 dry-run 检查
python run_train.py --lora-mode action_expert_only --freeze-vision --batch-size 16 --num-train-steps 10000 --dry-run
```

---

## GPU 服务器（Vast.ai / RunPod / 4090 / A100）实验流

### 1. 方向 A：LIBERO 模块化 LoRA 消融
```bash
# 1) 首次计算 LIBERO 归一化统计量
python compute_norm_stats.py

# 2) 50 步冒烟测试
XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 python run_train.py \
  --exp-name smoke_both --lora-mode both --freeze-vision --batch-size 8 --num-train-steps 50

# 3) 正式一键跑完三组核心消融（both / action_expert_only / vlm_only）
BATCH_SIZE=16 STEPS=10000 WANDB=1 bash scripts/run_ablation_suite.sh
```

### 2. 方向 B：LIBERO 闭环评测 + LoRA 合并导出 PyTorch + 延迟对比
```bash
# 1) 先测官方 pi05_base zero-shot baseline
PRETRAINED=pi05_base TASK_SUITE=libero_spatial NUM_TRIALS=20 DENOISE_STEPS_LIST="10" REPLAN_STEPS_LIST="5" \
  bash scripts/run_eval_sweep.sh

# 2) 评测微调 checkpoint，并扫描去噪步数（10 / 5 / 3）与重规划周期（5 / 10）
CKPT_DIR=checkpoints/pi05_libero/ablation_both_bs16_s10000_fv/10000 LORA_MODE=both \
  TASK_SUITE=libero_spatial NUM_TRIALS=20 bash scripts/run_eval_sweep.sh

# 3) 将 LoRA checkpoint 数学无损合并并导出 Dense JAX 与 PyTorch safetensors
python eval_and_deploy/merge_lora_to_pytorch.py \
  --checkpoint-dir checkpoints/pi05_libero/ablation_both_bs16_s10000_fv/10000 \
  --lora-mode both \
  --output-jax-merged exports/ablation_both_jax_merged \
  --output-pytorch exports/ablation_both_pytorch

# 4) 对比 JAX JIT / PyTorch Eager / torch.compile 在不同去噪步数下的延迟与控制频率
python eval_and_deploy/benchmark_inference.py --checkpoint-dir exports/ablation_both_jax_merged --merged-dense --label jax_merged
python eval_and_deploy/benchmark_inference.py --checkpoint-dir exports/ablation_both_pytorch --pytorch-compile-mode none --label pt_eager
python eval_and_deploy/benchmark_inference.py --checkpoint-dir exports/ablation_both_pytorch --pytorch-compile-mode max-autotune --label pt_compile
```

### 3. 方向 D：跨本体（14-DoF ALOHA / 6-DoF SO-100 / 自定义数据集）适配
```bash
# 直接切换至 14-DoF 双臂 ALOHA 公开数据集跑通统计 + 预览 + LoRA 微调
python compute_norm_stats.py --embodiment aloha_bimanual
python data_preview.py --embodiment aloha_bimanual
XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 python run_train.py \
  --exp-name aloha_lora_both --embodiment aloha_bimanual --lora-mode both --freeze-vision \
  --batch-size 16 --num-train-steps 5000

# 或使用外部 JSON 自定义本体配置 + 转换本地 NPZ 轨迹
python custom_embodiment/convert_episodes_to_lerobot.py \
  --embodiment custom_embodiment/configs/so100_example.json \
  --input-dir /tmp/demo_npz --generate-synthetic-demo --overwrite
```

---

## 实验结果汇总（NVIDIA L4 23GB 实测，详尽分析见 [docs/experiment_report.md](docs/experiment_report.md)）

### A. VLA 模块化 LoRA 消融（14-DoF `aloha_bimanual`, `bs=4`, `100 steps`, `freeze_vision=True`）
| 实验组 | 可训练参数 | 峰值显存 (MiB) | 100 步耗时 | 初始 → 最低 Loss | 相对 `both` 提速 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `both` | 52.15M (1.53%) | 20,560 / 23,034 | 04:56 | 0.2162 → **0.0377** (-82.6%) | 1.00× |
| `action_expert_only` | 24.28M (0.72%) | 20,542 / 23,034 | **03:23** | 0.2171 → 0.0419 (-80.7%) | **+31.4%** |
| `vlm_only` | 30.03M (0.89%) | 20,540 / 23,034 | 03:36 | 0.2164 → 0.0397 (-81.7%) | **+27.0%** |

### B. 推理加速与控制频率 Trade-off（NVIDIA L4, `replan_steps=5`, `bfloat16`）
| 后端 | 去噪步数 | Mean E2E (ms) | P95 (ms) | 模型前向 (ms) | 等效控制频率 (Hz) | 相对 Eager-10 加速 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| PyTorch Eager (Merged) | 10 | 480.00 | 486.92 | 474.40 | 10.42 | 1.00× |
| JAX LoRA (未合并) | 10 | 222.89 | 231.17 | 206.50 | 22.43 | 2.15× |
| JAX Merged Dense | 10 | 204.63 | 204.99 | 189.77 | 24.43 | 2.35× |
| **PyTorch `torch.compile` (Merged)** | **10** | **172.41** | **174.68** | **166.22** | **29.00** | **2.78×** |
| **PyTorch `torch.compile` (Merged)** | **5** | **140.45** | **143.77** | **134.37** | **35.60** | **3.42×** |
| **PyTorch `torch.compile` (Merged)** | **3** | **127.02** | **129.17** | **121.23** | **39.36** | **3.78×** |
| **PyTorch `torch.compile` (Merged)** | **1** | **115.34** | **118.74** | **109.36** | **43.35** | **4.16×** |

### C. 双 MuJoCo 无头闭环仿真评测（290 局真实物理仿真，NVIDIA L4）
| 仿真套件 & 配置 | 去噪步数 / Replan | 评测局数 | 闭环表现（成功率 / 最高阶段奖励） | 端到端 Mean 延迟 (ms) | 等效控制频率 (Hz) |
| --- | ---: | ---: | --- | ---: | ---: |
| LIBERO-Spatial `pi05_base` (Zero-shot) | 10 / 5 | 50 | 0.00% (0/50) | 209.82 | 23.83 |
| LIBERO-Spatial `pi05_libero` | 10 / 5 | 50 | **100.00% (50/50)** | 206.43 | 24.22 |
| LIBERO-Spatial `pi05_libero` | 5 / 5 | 50 | **96.00% (48/50)** | 177.52 | 28.17 |
| **LIBERO-Spatial `pi05_libero`** | **3 / 5** | **50** | **100.00% (50/50)** | **165.08** | **30.29** |
| ALOHA-Sim `step 100` (Loss 0.0377) | 5 / 5 | 15 | `mean_max_reward = 0.000` (0 交互) | 194.16 | 25.75 |
| ALOHA-Sim `step 1,200` (Loss 0.0255) | 5 / 5 | 15 | `mean_max_reward = 0.067` (最高 1.0) | 196.23 | 25.48 |
| ALOHA-Sim `step 3,000` (Loss 0.0248) | 5 / 5 | 15 | `mean_max_reward = 0.133` (最高 2.0 抓起) | 193.28 | 25.87 |
| **ALOHA-Sim `step 4,999` (Loss 0.0226)** | **5 / 5** | **15** | **`mean_max_reward = 0.267`** (3 局交互，最高 2.0) | **193.88** | **25.79** |
| ALOHA-Sim `step 4,999` (`replan=2`) | 5 / 2 | 15 | `mean_max_reward = 0.133` (最高 2.0) | 195.86 | 10.21 |
| ALOHA-Sim `step 4,999` (`replan=10`) | 5 / 10 | 15 | `mean_max_reward = 0.000` (开环过长跑偏) | 195.77 | 51.08 |
