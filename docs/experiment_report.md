# π0.5 (OpenPI) LoRA 高效微调、部署加速与跨本体适配实验报告及面试手册

> **实验日期**：2026-11-29 ~ 2026-12-06  
> **项目仓库**：`no-bike/pi0.5forMyOwnStudy`。本文按当前工作区的训练、推理和评测脚本说明全部实验。
> **实测硬件**：Google Colab Pro — **NVIDIA L4 (23,034 MiB VRAM)** + **52.9 GB 主机 RAM** + **235 GB SSD**（前置数据准备使用 T4 高 RAM；ACT 官方基线评测环验证在本机 Apple Silicon CPU 隔离环境完成）

---

## 1. 项目全景与架构设计（讲给面试官听的 1 分钟版本）

本项目围绕 Physical Intelligence 开源的 **π0.5 (OpenPI, 3.4B 参数量)** 视觉-语言-动作（VLA）大模型，在不修改官方 `openpi` 源码的前提下，构建了一套面向单卡 24GB 级 GPU 的**端到端微调、模块化消融、跨头 LoRA 合并导出、评测环基线验证与跨本体适配工程框架**。

| 实验问题 | 使用的权重与数据 | 读取结果的方式 |
| --- | --- | --- |
| 更新哪些模块能更快拟合 ALOHA 示范？ | 从 `pi05_base` 出发，在单顶视双臂插孔数据上训练三个 LoRA 配置 | 比较 100 步训练损失和总耗时。长训与重规划实验用 `both`。 |
| 导出和编译能省多少推理时间？ | 短训 `both` 权重及其合并导出版本，给各后端输入同规格的随机观测 | 预热后计时一次动作块查询，见 §4.2。 |
| 换成更少的去噪步数，还能完成 LIBERO 吗？ | 官方 `pi05_base` 与官方任务权重 `pi05_libero`，缩减协议每组 50 局（10 任务 × 5 初始状态） | 控制台脚本通过 `--pretrained` 加载权重，比较成功局数与查询延迟。 |
| 自己训练的 LoRA 能否跑通双臂闭环？评测环本身是否可信？ | ① 旧自定义增量配方在 `AlohaInsertion` 上 6×15 局；② LeRobot 官方 ACT 基线（10 帧对拍 + 20 局自带评测 + 50 局适配器验证）；③ 对齐官方 `LeRobotAlohaDataConfig` 在 `AlohaTransferCube` 上做 `st0 vs st1`（`discrete_state_input: False vs True`）单变量对照（共 350 局） | 逐组记录成功率、95% Wilson CI、0–4 阶段奖励分布、抓起率（`r≥2`）、失败撞满 300 步局数，并用 Fisher 精确检验与配对 McNemar 检验判读 `st0 vs st1` 差异。SO-100 只有本体适配与样本变换测试。 |

表中 GPU 测量与仿真成绩均有对应 JSON 与脚本可核验，其中图 6 的 `st0 vs st1` 数据直接从 `results/aloha_official_transfer_cube.json` 读取，ACT 基线 50 局数据归档于 `results/aloha_baseline_act/`，完整持久化位置见 §8。[短训与后端基准入口](../scripts/run_colab_experiments.sh) · [双仿真入口](../scripts/run_colab_sim_and_longtrain.sh) · [官方 ALOHA 配方对齐入口](../scripts/run_colab_aloha_official_recipe.sh) · [绘图脚本](../scripts/plot_experiment_charts.py)

### 模型内部结构拆解（为什么能精确做模块消融？）
通过 `jax.eval_shape` 零显存解析 `Pi0` 参数树（见 [inspect_params.py](../inspect_params.py)），π0.5 (LoRA 版，共 **3.40B** 参数) 由 6 个清晰的子模块组成：

| 子模块 | 架构与作用 | 参数路径特征 | 参数量 |
| --- | --- | --- | ---: |
| **SigLIP 视觉编码器** | `So400m/14` ViT（27 层），把多视角 RGB 图像编成视觉 token | `PaliGemma/img/...` | 414.80M |
| **VLM 主干 (Gemma-2B)** | 18 层语言-视觉融合前缀 Transformer，负责场景语义与指令理解 | `PaliGemma/llm/...`（不含 `_1` 与 `lora`） | 2.51B |
| **VLM LoRA** | rank=16, alpha=16，挂在 Attention (`q/kv/attn_vec`) 和 FFN (`gating/linear`) | `PaliGemma/llm/...lora...`（不含 `_1`） | 27.87M |
| **Action Expert 主干 (Gemma-300M)** | 18 层动作专家 + **adaRMSNorm** 注入 Flow Matching 时间步条件 | `PaliGemma/llm/..._1...`（不含 `lora`） | 427.93M |
| **Action Expert LoRA** | rank=32, alpha=32，专注底层动作流匹配去噪分布适配 | `PaliGemma/llm/..._1...lora...` | 22.12M |
| **动作与时间步投影头** | `action_in_proj`、`action_out_proj`、`time_mlp_in/out` | `action_*` / `time_mlp_*` | 2.17M |

---

## 2. 方向 A + 方向 D 实测结果：VLA 模块化 LoRA 消融与 14-DoF 跨本体微调

### 2.1 实验配置
- **目标本体（方向 D）**：`aloha_bimanual`（`lerobot/aloha_sim_insertion_human`，**14-DoF 双臂**：左臂 6 关节 + 1 夹爪 + 右臂 6 关节 + 1 夹爪，单顶视相机 `base_0_rgb`，缺失左右腕部相机自动零填充并置 `image_mask=False`；训练时通过 `delta_action_mask` 将 12 个关节维度转为相对 Delta、保留 2 个夹爪绝对值，推理时可逆还原）
- **底座权重**：`gs://openpi-assets/checkpoints/pi05_base/params`（12.5 GiB，预缓存至 Google Drive，从本地 SSD 恢复耗时 **15.09s**）
- **统一训练超参**：`batch_size=4`，`action_horizon=10`，`num_train_steps=100`，`freeze_vision=True`（冻结 414.8M SigLIP），`ema_decay=None`，Cosine LR（`warmup=10`, `peak_lr=1e-4 -> decay_lr=1e-5`），`XLA_PYTHON_CLIENT_MEM_FRACTION=0.9`
- **硬件**：单卡 **NVIDIA L4 (23,034 MiB VRAM)**

**复现时检查动作窗口**。`aloha_bimanual` 预设默认预测 25 步，实验脚本显式覆盖为 10。`compute_norm_stats.py` 当前只接收本体和数据集等参数，没有动作窗口覆盖选项，按预设运行会统计 25 步窗口里的相对动作。窗口越长，目标相对当前关节位置的分布可能越宽。复核既有结果时应保留原 `norm_stats.json`，记录其来源，让训练、导出与推理使用同一份统计。[统计脚本](../compute_norm_stats.py) · [预设定义](../custom_embodiment/robot_spec.py)

### 2.2 三组消融核心指标对比表（100% 真实 L4 实测）

| 消融模式 (`freeze_vision=True`) | 总参数 | 可训练参数（占比） | 初始 Loss (Step 0) | 最低 Loss (Step 80) | Loss 降幅 | 初始 / 最低 Grad Norm | 100 步总耗时 | 相对 `both` 总耗时缩短 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`both`**（VLM LoRA + Expert LoRA） | 3.40B | 52.15M (**1.53%**) | 0.2162 | **0.0377** | **-82.6%** | 0.7977 → 0.2531 | 04:56 | 基准 (1.00×) |
| **`action_expert_only`**（仅 Expert LoRA） | 3.38B | 24.28M (**0.72%**) | 0.2171 | 0.0419 | -80.7% | 0.7870 → 0.3092 | **03:23** | **+31.4%** |
| **`vlm_only`**（仅 VLM LoRA） | 3.38B | 30.03M (**0.89%**) | 0.2164 | 0.0397 | -81.7% | 0.7894 → 0.2734 | 03:36 | **+27.0%** |

### 2.3 完整 Loss 收敛轨迹（每 10 步实测采样）

| Step | `both` Loss | `action_expert_only` Loss | `vlm_only` Loss | `both` GradNorm | `action_expert_only` GradNorm | `vlm_only` GradNorm |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0.2162 | 0.2171 | 0.2164 | 0.7977 | 0.7870 | 0.7894 |
| 10 | 0.1322 | 0.1387 | 0.1369 | 0.5547 | 0.5684 | 0.5646 |
| 20 | 0.1077 | 0.1236 | 0.1218 | 0.5389 | 0.5686 | 0.5721 |
| 30 | 0.0600 | 0.0796 | 0.0768 | 0.4305 | 0.4494 | 0.4683 |
| 40 | 0.0393 | 0.0483 | 0.0404 | 0.3267 | 0.3854 | 0.4054 |
| 50 | 0.0632 | 0.0659 | 0.0675 | 0.3402 | 0.3995 | 0.4535 |
| 60 | 0.0448 | 0.0433 | 0.0468 | 0.3196 | 0.3092 | 0.3474 |
| 70 | 0.0427 | 0.0454 | 0.0503 | 0.2725 | 0.3261 | 0.3519 |
| 80 | **0.0377** | **0.0419** | **0.0397** | **0.2531** | 0.3259 | **0.2734** |
| 90 | 0.0497 | 0.0543 | 0.0529 | 0.2951 | 0.3449 | 0.3214 |

三组实验都打开 `--freeze-vision`，保留约 2.17M 个可训练的动作和时间投影头。以 `both` 为例，训练项是 VLM LoRA（27.87M）、Expert LoRA（22.12M）和这些投影头，合计 52.15M（分项各自取整）。`full_action_expert` 是支持的第四种配置，历史短训表有三组。[冻结过滤器](../train_config.py) · [参数分类与计数](../inspect_params.py)

第 80 步，三组训练记录分别为 0.0377、0.0419 和 0.0397；第 90 步都有回升。用 `action_expert_only` 完成这 100 步少用 93 秒，即总耗时的 31.4%。总耗时含编译和保存。要比较稳态训练吞吐，应单独计量预热后的每步耗时；要比较策略能力，则需用三份 checkpoint 在相同初始状态下做闭环评测。

### 2.4 ALOHA 长训与 GPU 遥测
原实验记录描述的是先训练至 1,200 步，再从 step 1199 恢复至 5,000 步。100 步消融使用独立实验名。现有 Colab 长训脚本按总步数生成实验名并传 `--overwrite`；仅改 `ALOHA_LONG_STEPS` 再运行会另建训练。复现续训应让 `run_train.py --resume` 指向原实验名、原 checkpoint 根目录，保持本体、动作长度、LoRA 模式和批大小一致，并记录新总步数对应的学习率调度。[长训启动逻辑](../scripts/run_colab_sim_and_longtrain.sh) · [训练入口](../run_train.py)

| Step | 0 | 100 | 300 | 600 | 1150 | 2000 | 3000 | 3900 | 4500 | 4900 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Loss** | 0.2162 | 0.0534 | 0.0364 | 0.0304 | 0.0255 | 0.0286 | 0.0248 | **0.0217** | 0.0245 | **0.0226** |
| **GradNorm** | 0.7977 | 0.3660 | 0.3096 | 0.2478 | 0.2190 | 0.2419 | 0.2144 | 0.2015 | 0.2066 | **0.1985** |

- **损失与泛化**。第 3900 步的 0.0217 比初始 0.2162 低约 90%。全量绘图数列还包含第 1200 步的 0.0151，最后展示的是第 4900 步的 0.0226。训练损失有波动，判断过拟合需要留出轨迹或独立闭环观测。`param_norm` 汇总选定权重矩阵的范数，仅凭它的变化量无法评估原任务能力。
- **长训 GPU 利用率拉满至 97.5%**：在 5,000 步续训阶段（622 个 `nvidia-smi` 10 秒采样点），L4 全程平均 GPU 计算利用率高达 **`97.5%`（峰值 100%）**，稳态显存 **`20,538 / 23,034 MiB`**（平均 `20,505 MiB`），平均功耗 **`70.7 W`**（峰值 `75.3 W`，顶满 72W TDP），最高温度 **`80°C`**。

---

## 3. 运行时 GPU 硬件遥测分析（`nvidia-smi` 实时全采样）

我们在每次实验后台挂载 `nvidia-smi` 实时记录显存、计算利用率、功耗与温度（原始 CSV 保存在 Drive `experiment_logs/gpu_*.csv`）：

| 运行阶段 | 采样点数 | 峰值显存 / 总显存 | 平均显存 | 平均 / 峰值 GPU 利用率 | 功耗 (TDP 72W) | 最高温度 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `dirA_both` (100 步短训) | 194 | **20,560 / 23,034 MiB** (89.3%) | 19,908 MiB | 41.3% / **100%** | 76.0 W (峰) | 81°C |
| `dirA_action_expert_only` (100 步) | 152 | **20,542 / 23,034 MiB** (89.2%) | 19,723 MiB | 44.2% / **100%** | 74.7 W (峰) | 82°C |
| `dirA_vlm_only` (100 步) | 150 | **20,540 / 23,034 MiB** (89.2%) | 19,576 MiB | 51.3% / **100%** | 74.6 W (峰) | 81°C |
| `aloha_long_train` (0 → 1,200 步) | 435 | **20,560 / 23,034 MiB** (89.3%) | 20,462 MiB | 88.2% / **100%** | 74.0 W (均) | 78°C |
| `aloha_5000_resume` (1,200 → 5,000 步) | 622 | **20,538 / 23,034 MiB** (89.2%) | 20,505 MiB | **97.5% / 100%** | 70.7 W (均) / 75.3 W (峰) | 80°C |
| `aloha_tc_st0` (`bs=8`, 10k 步, `st=False`) | 3,409 | **20,542 / 23,034 MiB** (89.2%) | 20,510 MiB | **96.5% / 100%** | 71.2 W (均) | 80°C |
| **`aloha_tc_st1` (`bs=8`, 10k 步, `st=True`)** | **3,360** | **20,566 / 23,034 MiB** (89.3%) | **20,549 MiB** | **99.1% / 100%** | **71.5 W (均)** | **79°C** |
| `dirB_merge`（纯 CPU 阶段） | 45 | 200 / 23,034 MiB (0.9%) | 133 MiB | 0.0% / 0% | 32.3 W (峰) | 69°C |

### GPU 性能特征解读（回答“为什么平均利用率只有 41%~51%？”）
1. **显存为何三组几乎都在 `20.5 GB`？**  
   监控峰值接近配置的 JAX/XLA 预分配比例（23,034 MiB × 0.9 ≈ 20,731 MiB）。设备级读数包含预留空间，具体张量和优化器占用需要分配器统计。
2. **为什么峰值利用率 100%，但全程平均利用率是 41%~51%？**  
   短训的墙钟时间包含权重加载、XLA 编译、参数更新和保存。长训将一次性的加载与编译成本分摊到更多步，续训阶段采样均值为 97.5%。判定计算、显存带宽或输入管线哪个限制吞吐，需要算子和数据加载的分段追踪。

---

## 4. 方向 B 实测成果：LoRA 跨头合并、低内存导出与 4 后端×4 去噪步数推理基准

### 4.1 逐层数值等价合并与低内存导出实测（NVIDIA L4 实例）
1. **如何验证合并**。单测用固定随机输入比较合并前后的注意力与前馈层。注意力输出投影需要按原 einsum 处理 head 求和，FFN 按本版本 OpenPI 的实际缩放规则合并。测试使用 fp32、`highest` 矩阵乘精度和 `assert_allclose(rtol=1e-4, atol=2e-4)`。整模型 bf16 导出还涉及参数舍入和框架转换；若要声明策略等价，可在统一观测、固定噪声下比较反归一化动作并复测闭环。[层级数值测试](../tests/test_lora_merge_and_eval.py) · [合并实现](../eval_and_deploy/merge_lora_to_pytorch.py)
2. **主机 CPU RAM 优化对比**：
   - **优化前**：`float32` 恢复 + `copy.deepcopy` 导致 4 份 3.4B 副本驻留内存，峰值达到 **53.6 GB**（超过 52.9 GB 上限被 Linux OOM-Killer 终止，`Exit 137`）。
   - **优化后**：`bfloat16` 加载 + 逐张量临时 `fp32` 融合 + `uint16` 零拷贝视图直转 `torch.bfloat16` + `assign=True` 后恢复 `tie_weights()` + `gc.collect()`：
     - **主机峰值 RAM 降至 ~21.8 GB（降幅 59.3%）**，零 OOM 稳定完成；
     - 10 组 LoRA 融合耗时 **30.7s**，导出 Dense JAX checkpoint（4.9 GB）耗时 **17.5s**；
     - 导出 PyTorch `model.safetensors` 耗时 **164.3s**，恢复 `embed_tokens`/`lm_head` Weight Tying 后权重体积从 7.8 GB 瘦身至 **6.8 GB（节省 1.0 GB 冗余存储）**。

### 4.2 4 后端 × 4 去噪步数（16 组）真实延迟与动作供给速率折算对比（NVIDIA L4, `replan_steps=5`）

| 推理后端 | 去噪步数 (`num_steps`) | Mean E2E (ms) | P95 (ms) | 模型前向 (ms) | 策略查询 (次/秒) | 动作供给速率折算（步/秒）* | 相对 Eager-10 加速 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `PyTorch Eager` (Merged) | 10 | 480.00 | 486.92 | 474.40 | 2.08 | 10.42 | 1.00× |
| `PyTorch Eager` (Merged) | 5 | 316.33 | 321.26 | 310.80 | 3.16 | 15.81 | 1.52× |
| `PyTorch Eager` (Merged) | 3 | 253.91 | 256.39 | 248.29 | 3.94 | 19.69 | 1.89× |
| `PyTorch Eager` (Merged) | 1 | 185.45 | 186.62 | 179.91 | 5.39 | 26.96 | 2.59× |
| `JAX LoRA` (未合并) | 10 | 222.89 | 231.17 | 206.50 | 4.49 | 22.43 | 2.15× |
| `JAX LoRA` (未合并) | 5 | 190.32 | 191.87 | 175.25 | 5.25 | 26.27 | 2.52× |
| `JAX LoRA` (未合并) | 3 | 177.49 | 178.61 | 162.30 | 5.63 | 28.17 | 2.70× |
| `JAX LoRA` (未合并) | 1 | 166.42 | 167.51 | 149.81 | 6.01 | 30.04 | 2.88× |
| `JAX Merged` (合并 Dense) | 10 | 204.63 | 204.99 | 189.77 | 4.89 | 24.43 | 2.35× |
| `JAX Merged` (合并 Dense) | 5 | 177.40 | 178.20 | 161.87 | 5.64 | 28.18 | 2.71× |
| `JAX Merged` (合并 Dense) | 3 | 165.74 | 166.43 | 150.79 | 6.03 | 30.17 | 2.90× |
| `JAX Merged` (合并 Dense) | 1 | 156.67 | 158.29 | 139.47 | 6.38 | 31.91 | 3.06× |
| **`PyTorch torch.compile`** (`reduce-overhead`) | **10** | **172.41** | **174.68** | **166.22** | **5.80** | **29.00** | **2.78×** |
| **`PyTorch torch.compile`** (`reduce-overhead`) | **5** | **140.45** | **143.77** | **134.37** | **7.12** | **35.60** | **3.42×** |
| **`PyTorch torch.compile`** (`reduce-overhead`) | **3** | **127.02** | **129.17** | **121.23** | **7.87** | **39.36** | **3.78×** |
| **`PyTorch torch.compile`** (`reduce-overhead`) | **1** | **115.34** | **118.74** | **109.36** | **8.67** | **43.35** | **4.16×** |

*\*注：动作供给速率折算值 = `replan_steps ÷ 查询耗时(秒)`，仅反映纯推理吞吐，不计相机采集、仿真步进与执行器延迟，不代表真机控制频率。*

这里的 E2E 在同一进程内包围一次 `policy.infer(sample)`。脚本为每个设置构造一个随机样本，预热 3 次、计时 15 次，P95 对单次波动较敏感。显存字段对 PyTorch 使用 `max_memory_allocated()`，单位按 $2^{20}$ 字节换算，累积到进程峰值。原记录的约 7.3 GB 只描述该配置的张量分配，部署容量还取决于运行时预留和同机其他进程。[基准实现](../eval_and_deploy/benchmark_inference.py)

### 4.3 把延迟、吞吐和固定开销分开读

- **合并**。JAX 的 10 步查询从 222.89 ms 降到 204.63 ms，少用 18.26 ms。按原延迟算下降 8.2%，换成单位时间查询次数则增加 8.9%。
- **编译**。PyTorch 同权重、同为 10 步，480.00 / 172.41 ≈ 2.78 倍。编译版每秒可完成约 5.80 次查询，按每次执行 5 个动作折算为 29.00 个动作/秒。此处没有计入仿真步进、相机等待或执行器耗时。
- **耗时拆解**。假设模型耗时 $T(n)=b+kn$。由表中 1 步与 10 步估计，Eager 每步 $k=(474.40-179.91)/9=32.72$ ms，编译版为 6.32 ms。编译版固定项 $b≈103$ ms，占其 10 步模型计时约 62%。固定项包含前缀计算及其他与步数无关的开销。要确定视觉编码、语言前缀和运行时各占多少，需要独立分段计时。

### 4.4 双 MuJoCo 无头仿真闭环评测（LIBERO 200 局 + ALOHA Insertion 90 局）
通过 **Client-Server WebSocket 三虚拟环境隔离架构**（模型服务 `/content/pi05_venv` Py3.11 + LIBERO 客户端 `/content/libero_venv` Py3.8 + ALOHA-Sim 客户端 `/content/aloha_venv` Py3.11，均走 NVIDIA EGL 无头渲染），在 NVIDIA L4 上先完成了 LIBERO-Spatial 200 局与 ALOHA-Insertion 90 局闭环仿真：

#### (1) LIBERO-Spatial 闭环评测（缩减协议：10 个空间推理子任务 × 5 个初始状态 = 50 局/组，`replan_steps=5`）

| 评测配置 | 去噪步数 | 闭环成功率（95% Wilson CI） | 端到端 Mean / P95 (ms) | 服务端模型耗时 (ms) | 客户端与模型计时差 (ms) | 动作供给速率折算（步/秒）* | 保存视频（成功/总计） |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `pi05_base` (**Zero-shot** Baseline) | 10 | **0.00%** (0/50, `[0.00%, 7.13%]`) | 209.82 / 212.26 | 191.31 | 18.51 | 23.83 | 0 / 50 |
| `pi05_libero` (标准 10 步) | **10** | **100.00%** (50/50, `[92.87%, 100.00%]`) | 206.43 / 208.43 | 189.51 | 16.92 | 24.22 | **20 / 20** |
| `pi05_libero` (加速 5 步) | **5** | **96.00%** (48/50, `[86.54%, 98.90%]`) | 177.52 / 179.34 | 160.51 | 17.01 | 28.17 | **18 / 20** |
| **`pi05_libero` (极限 3 步)** | **3** | **100.00%** (50/50, `[92.87%, 100.00%]`) | **165.08 / 166.89** | **148.02** | **17.06** | 30.29 | **20 / 20** |

这四组均通过 `--pretrained` 加载官方权重。`pi05_base` 组还显式指定了 LIBERO 的归一化统计，因此 0/50 的基线带有任务数据的尺度信息。**协议差异说明**：LIBERO-Spatial 官方完整协议是每任务 50 个初始状态（500 局，官方公开成绩 98.8%）；此处为缩减协议（每任务前 5 个初始状态，50 局/组），单个失败会改变组内成功率 2 个百分点，10 步和 3 步在这批初始状态上成绩相同，仍需更多初始状态与种子才能判断泛化差异。绘图数列的平均步数分别为 104.2 和 103.8。[服务端权重映射](../eval_and_deploy/serve_lora_policy.py) · [LIBERO 评测与汇总](../eval_and_deploy/eval_libero.py)

3 步组约 6.06 次查询/秒，每次执行 5 个动作，折算动作供给速率为 30.29 步/秒（仿真循环为阻塞式，不代表真机控制频率）。表中约 17 ms 为客户端查询与服务端模型计时之差，其中还含序列化、服务端处理和调度。

#### (2) ALOHA-Sim 14-DoF 双臂插孔闭环评测：训练步数成长曲线 + `replan_steps` 消融（90 局，`num_steps=5`）

**① 训练步数 Scaling 曲线（固定 `replan_steps=5`，每组 15 局，满分 4.0）**：

| 训练里程碑 | 邻近已记录训练 Loss | 有效交互局数 | 最高解锁阶段 (`max_reward`) | 平均最高阶段奖励 (`mean_max_reward`) | 端到端 Mean 延迟 (ms) | 动作供给速率折算（步/秒）* |
| --- | ---: | ---: | --- | ---: | ---: | ---: |
| `step 100`（400 个样本位置） | 0.0377 | 0 / 15 | `0.0`（未接触） | `0.000` | 194.16 | 25.75 |
| `step 1,200`（4,800 个样本位置） | 0.0255 | 1 / 15 | `1.0`（触碰物体） | `0.067` | 196.23 | 25.48 |
| `step 3,000`（12,000 个样本位置） | 0.0248 | 1 / 15 | **`2.0`（成功抓起）** | `0.133` | 193.28 | 25.87 |
| **`step 4,999`（累计 20,000 个样本位置）** | **0.0226** | **3 / 15** | **`2.0`（3 局触碰/抓起：`1.0, 2.0, 1.0`）** | **`0.267`** | **193.88** | **25.79** |

表中 Loss 对应的记录点依次为短训 step 80、长训 step 1150、3000、4900，用于辅助阅读训练曲线。样本位置按累计更新次数乘以批大小 4 计算，不同窗口可来自同一条示范。作为任务难度背景，LeRobot 官方 ACT 在 `AlohaInsertion-v0`（单顶视）上的公开成绩为 **20.6%**（500 局，据 [Hugging Face 模型卡](https://huggingface.co/lerobot/act_aloha_sim_insertion_human)，查看日期 2026-12-06）。

**② Action Chunk 重规划周期 `replan_steps` 消融（固定 `step 4999`，每组 15 局）**：

| `replan_steps` | 推理调用次数 (15 局) | 端到端 Mean / P95 (ms) | 动作供给速率折算（步/秒）* | 有效交互局数 | 平均最高阶段奖励 (`mean_max_reward`) | 执行方式 |
| ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `2` | 2,250 | 195.86 / 197.98 | 10.21 | 1 / 15 (`2.0`) | `0.133` | 每执行 2 步重新读取观测并规划 |
| **`5`** | **900** | **193.88 / 197.10** | **25.79** | **3 / 15 (`1.0, 2.0, 1.0`)** | **`0.267`** | 每次执行半个动作块 |
| `10`（长开环） | 450 | 195.77 / 197.97 | 51.08 | 0 / 15 | `0.000` | 每次执行完整动作块 |

**如何从逐局结果复算**。每局先取全程最大奖励，再对 15 局求平均。`step 4999, replan_steps=5` 有三局获得 1、2、1 分，故均值为 $4/15≈0.267$，完整插入为 **0/15**。成功字段按环境 `is_success` 或奖励达到默认阈值 4 判定。训练里程碑比较使用 4 组，重规划比较另加 2 组，共用 5,000 步、每 5 步重规划的那一组，因此是 6 × 15 = 90 局。[评测与奖励汇总](../eval_and_deploy/eval_aloha_sim.py)

每组只有 15 局，一个 2 分样例就能让均值变化 0.133。5 在本次三种重规划周期中得分最高。要检验“块边界抖动”这一解释，可逐局比较相邻动作块边界的指令变化；要检验腕部视角是否有帮助，需要同一插孔任务的多相机对照。现有三相机预设对应开杯盖任务。[本体预设](../custom_embodiment/robot_spec.py)

---

### 4.5 任务 A：LeRobot ACT 官方基线端到端验证 ALOHA 评测环（10 帧对拍 + 20 局交叉验证 + 50 局适配器实测）

为确保在解读自训 π0.5 LoRA 闭环成绩前，评测环本身的图像格式、关节顺序、动作执行与计分链路完全可信，我们完成了从离线单元测试到第三方强策略端到端闭环的四级验证：

1. **离线数据变换与示范回放自检（[verify_aloha_eval_loop.py](../eval_and_deploy/verify_aloha_eval_loop.py)）**：
   - `AlohaInputs / AlohaOutputs (adapt_to_pi=True)` 正逆变换最大误差 **`2.69e-8`**，图像 `CHW ↔ HWC` 往返误差 **`0`**；
   - 将 `lerobot/aloha_sim_transfer_cube_human` 第 0 局 400 步示范动作直接回放进 `gym_aloha/AlohaTransferCube-v0`，14 维关节平均跟踪误差仅 **`0.0104 rad`**（`< 0.6°`）；
   - 另统计全部 50 条示范轨迹（20,000 帧）的完成步数：全部 50 局长度与首个 `next.done=True` 帧号均为精确 **`400`** 帧。
   - *注：`gym-aloha` 包不含脚本策略模块，因此未进行脚本策略检查。*

2. **ACT 官方策略三步实测（`lerobot/act_aloha_sim_transfer_cube_human`，模型卡 500 局参考值 `83.0%`，[Hugging Face 来源](https://huggingface.co/lerobot/act_aloha_sim_transfer_cube_human)，查看日期 2026-12-06）**：
   - **运行环境**：本机 Apple Silicon 隔离环境（`lerobot==0.4.4`, `gym-aloha==0.1.5`, `torch==2.10.0`, CPU + MuJoCo 3.8.1，`env.spec.max_episode_steps == 300`）。
   - **API 核验**：`hasattr(policy, "predict_action_chunk" / "normalize_inputs" / "unnormalize_outputs") == (True, False, False)`，确认 `lerobot >= 0.4.0` 必须通过外置 `make_pre_post_processors()` 完成输入归一化与输出反归一化，[serve_act_baseline.py](../eval_and_deploy/serve_act_baseline.py) 据此改写为按 `lerobot.__version__` 显式三分支。
   - **10 帧示范对拍**（ep0 f=0, 50, 100, 150, 200, 250, 300, 350 + ep1 f=100, 200）：10 帧平均 `|pred − demo| / std = 0.0438`（范围 **`0.0245–0.0972`**，`raw_mae = 0.0045–0.0121 rad`），远小于 1 个标准差，确认前后处理与归一化完全正确。
   - **LeRobot 自带评测交叉验证（`lerobot-eval`, 20 局, CPU, 局长 400 步, `seed=1000`）**：**`13/20`（`65.0%`）**，`avg_max_reward = 3.15`（落在预期 12–19/20 区间）。
   - **适配器 `serve_act_baseline.py` + 原样 `eval_aloha_sim.py`（50 局，480×640 原图 `--resize-size 0`，`--max-steps 300`，`--replan-steps 100`，`--seed 7`）**：
     - 成功率：**`37/50`（`74.00%`）**，95% Wilson CI **`[60.45%, 84.13%]`**（超过 ≥35/50 验收线，且区间覆盖模型卡 500 局 `83.0%` 参考值）；
     - 抓起率（`r≥2`）：**`46/50`（`92.0%`）**，`mean_max_reward = 3.400`，阶段分布 `0/1/2/3/4 = 0 / 4 / 9 / 0 / 37`；
     - 步数分布：37 局成功步数 `min=234, median=278.0, mean=275.2, max=299`；13 局失败 100% 撞满 300 步上限；CPU 客户端查询均值 `70.80 ms`（P95 `72.90 ms`）。
     - **结论**：本仓库 `eval_aloha_sim.py` 与 WebSocket 通信评测环在 `AlohaTransferCube-v0` 任务上端到端可信（`AlohaInsertion-v0` 评测环未单独验证）。原始产物归档于 [results/aloha_baseline_act/eval_summary.json](../results/aloha_baseline_act/eval_summary.json)。

---

### 4.6 任务 B & C：官方 ALOHA 数据配方对齐、`discrete_state_input` 静默丢弃排查与 `st0 vs st1` 单变量对照（350 局）

#### (1) 源码排查：为何继承 `pi05_libero` 会让 π0.5 静默丢弃 14 维本体感觉？
1. **第一层配方对齐（`st0`, 2026-12-05）**：对比 OpenPI 官方 `pi0_aloha_sim` 后，我们在 [train_config.py](../train_config.py) 新增 `aloha_sim_transfer_cube` 预设，对齐 `use_delta_joint_actions=False`（绝对关节动作）、`adapt_to_pi=True`（关节翻转与夹爪空间对齐）、`action_horizon=50`，重算绝对空间 `norm_stats.json`，在 L4 上用 `bs=8 × 10,000`（4 Epochs，GPU 利用率 `96.5%`）跑出 `st0` 基准：`s2500 / s7500 / s9999` 各 50 局分别为 **`0/50`、`2/50 (4.0%)`、`3/50 (6.0%)`**，抓起率 `72% / 58% / 68%`。
2. **第二层源码排查（发现隐藏关键配置差异）**：审校进一步追进 vendored `openpi/` 源码发现：
   - 本仓库继承 `pi05_libero`（`openpi/src/openpi/training/config.py:745`），默认携带 `discrete_state_input=False`；
   - 在 `openpi/src/openpi/models/pi0.py:151-153` 中，**仅当 `if not self.pi05:` 时才注入连续 `state_proj` token**；
   - 在 `openpi/src/openpi/transforms.py:256-260` 中，**仅当 `if self.discrete_state_input:` 时才把状态离散化拼进文本 prompt**，否则直接令 `state = None`；
   - 两者叠加意味着：`st0` 在 14-DoF 绝对关节 ALOHA 任务上，**神经网络全程完全没有看到机器人当前的 14 维关节位置（无本体感觉）**！
3. **工程落地（任务 B）**：在 [train_config.py](../train_config.py)、[run_train.py](../run_train.py)、[serve_lora_policy.py](../eval_and_deploy/serve_lora_policy.py)、[merge_lora_to_pytorch.py](../eval_and_deploy/merge_lora_to_pytorch.py)、[benchmark_inference.py](../eval_and_deploy/benchmark_inference.py) 全链路打通 `--discrete-state-input` 开关与 `manifest.json` 训练清单写入/强校验（`--resume` 追加保留 `history`，缺 `--embodiment` 直接抛 `ValueError`，不匹配的 checkpoint 拒绝加载），并用真实 PaliGemma 分词器确认开启后提示词最长 69 tokens（远低于 `max_token_len=200` 上限，且 `TokenizePrompt` 排在 `PadStatesAndActions` 之前）。

#### (2) `st0 vs st1` 严格单变量对照实测结果（`AlohaTransferCube-v0`, L4 `bs=8 × 10,000` / 4 Epochs, `seed=42`, 同份 `norm_stats.json`）

> **环境与口径**：Colab `aloha_venv` 实测 `gym-aloha==0.1.3`，`env.spec.max_episode_steps==300`；评测统一 `replan_steps=10`、`num_steps=10`、`--seed 7`、`obs_format=aloha_official`、`50` 局/里程碑。阶段奖励取自 `gym-aloha` 源码：`r=0` 未触碰、`r=1` 碰右爪、`r=2` 右爪提离桌面、`r=3` 碰左爪、`r=4` 左爪接住离桌（成功）；抓起率定义为 `r ≥ 2`。

| 对照组 & 里程碑 | 局数 / 上限 | 成功数（成功率） | 95% Wilson CI | 抓起率 (`r≥2`) | 阶段分布 (`0/1/2/3/4`) | 条件交接 `P(r=4\|r≥2)`* | 失败撞 300 步 | 查询 Mean / P95 (ms) |
| --- | :---: | ---: | :---: | ---: | :---: | ---: | ---: | ---: |
| `st0` (`False`) `s2500` (1 ep) | 50 / 300 | `0/50` (`0.0%`) | `[0.00%, 7.13%]` | `72.0%` (36/50) | `8 / 6 / 36 / 0 / 0` | `0.0%` (0/36) | 50 / 50 | 236.82 / 238.84 |
| `st0` (`False`) `s7500` (3 ep) | 50 / 300 | `2/50` (`4.0%`) | `[1.10%, 13.46%]` | `58.0%` (29/50) | `15 / 6 / 27 / 0 / 2` | `6.9%` (2/29) | 48 / 48 | 237.68 / 239.60 |
| `st0` (`False`) `s9999` (4 ep) | 50 / 300 | `3/50` (`6.0%`) | `[2.06%, 16.22%]` | `68.0%` (34/50) | `9 / 7 / 31 / 0 / 3` | `8.8%` (3/34) | 47 / 47 | 237.74 / 239.64 |
| `st1` (`True`) `s2500` (1 ep) | 50 / 300 | `0/50` (`0.0%`) | `[0.00%, 7.13%]` | `6.0%` (3/50) | `41 / 6 / 3 / 0 / 0` | `0.0%` (0/3) | 50 / 50 | 240.16 / 242.11 |
| `st1` (`True`) `s5000` (2 ep) | 50 / 300 | `0/50` (`0.0%`) | `[0.00%, 7.13%]` | `8.0%` (4/50) | `44 / 2 / 4 / 0 / 0` | `0.0%` (0/4) | 50 / 50 | 240.18 / 242.35 |
| `st1` (`True`) `s7500` (3 ep) | 50 / 300 | `5/50` (`10.0%`) | `[4.35%, 21.36%]` | `30.0%` (15/50) | `28 / 7 / 10 / 0 / 5` | **`33.3%` (5/15)** | 45 / 45 | 240.40 / 242.56 |
| **`st1` (`True`) `s9999` (4 ep)** | **50 / 300** | **`8/50` (`16.0%`)** | **`[8.34%, 28.51%]`** | `52.0%` (26/50) | `17 / 7 / 18 / 0 / 8` | **`30.8%` (8/26)** | 42 / 42 | 240.76 / 242.77 |

*\*注：`P(r=4 | r≥2)` 为探索性事后（post-hoc）机制指标，用于诊断“抓起后能否完成空中交接”。`st0` 的 `s5000` checkpoint 未在本次会话补评，表格按实测如实留空。*

#### (3) 严格统计检验与发现拆解（遵循实验前预设判读规则）
1. **主终点总成功率（按预设规则判读，不显著）**：
   - `s9999`（`8/50` vs `3/50`）：同种子 `seed=7` 配对四格表为 `{both_ok: 1, only_st0: 2, only_st1: 7, both_fail: 40}`，双侧 Fisher 精确检验 **`p = 0.1997`**，配对精确 McNemar 检验 **`p = 0.1797`**；
   - `s7500`（`5/50` vs `2/50`）：配对表 `{both_ok: 0, only_st0: 2, only_st1: 5, both_fail: 43}`，Fisher **`p = 0.4360`**，McNemar **`p = 0.4531`**；
   - **严谨结论**：严格按实验前预设规则（`st1` 落在 `5–11/50` 区间）：**在 4 Epochs 训练量下，开启离散状态输入观察到更高的成功率趋势（`16.0%` vs `6.0%`），但在每组 50 局下未达 `p < 0.05` 统计显著性**。后期（第 3–4 Epochs）`st1` 成功数更高但不显著，抓起率仍低于 `st0`（`30% / 52%` 对 `58% / 68%`）。
2. **任务 C 中统计上最确定的发现：早期“起步慢”（`p ≈ 4×10⁻¹²`）及两个未验证候选解释**：
   - **实测事实**：第 1 Epoch 时 `st1` 抓起率仅 **`6% (3/50)`**，而 `st0` 为 **`72% (36/50)`**（双侧 Fisher **`p ≈ 4×10⁻¹²`**）；`st1` 在前 2 Epochs 分别有 **`41/50`（82%）** 和 **`44/50`（88%）** 的局完全没有碰到方块（`r=0`），直到第 3–4 Epochs 抓起率才爬升至 `30% → 52%`，且第 4 Epoch 仍低于 `st0` 的 `68%`。
   - **两个并列的候选解释（均未验证）**：
     - **候选解释 A（保持不动捷径假说）**：本任务使用绝对关节动作，示范中下一帧关节角与当前关节角很接近；输入当前关节角后，训练早期损失最低的解可能是“照抄当前关节角（保持不动）”，与 `st1` 前 2 Epochs 八成以上局不碰方块的现象一致；而 `st0` 没有状态可抄，只能依靠视觉更早学会伸向方块。
     - **候选解释 B（小参数 LoRA 适配离散状态文本条件滞后）**：合理假设是 52.15M LoRA 在含离散状态 token 的条件下需要更长收敛时间；但需要注意两个疑点——π0.5 底座预训练本身开启 `discrete_state_input=True`（`pi0_config.py:40-41`），模型并非从零学读状态，且两种配置的前缀张量同样是 200 定长（仅有效 token 从 4 变为最多 69）。
   - **可检验方案**：从数据集抽取 100 帧，分别用 `st0` 与 `st1` 的 `step 2,500` checkpoint 推理，按动作标准差归一化计算三个距离：`|a_demo − s|`、`|a_pred − s|`、`|a_pred − a_demo|`。若 `st1` 的 `|a_pred − s|` 明显小于 `|a_demo − s|` 而 `st0` 无此现象，即支持候选解释 A。
3. **待验证的探索性线索（条件交接比例，不作结论）**：
   - 看完数据后观察到：在已经抓起方块（`r≥2`）的局中，最终完成交接（`r=4`）的比例在 `s7500` 为 `5/15 (33.3%)` 对 `2/29 (6.9%)`，在 `s9999` 为 `8/26 (30.8%)` 对 `3/34 (8.8%)`。
   - **统计边界说明**：该指标为事后选取、在两个里程碑上检验未做多重校正，且条件在“是否抓起”这一处理之后的变量上（两组分母并非同一批局），因此**仅作为待验证线索，不能据此下“显著”或“印证”结论**。
4. **超时截断诊断与下一步安排**：
   - `st0` 与 `st1` 的全部失败局均 100% 撞满 `gym-aloha` 注册的 300 步上限（而示范轨迹为 400 帧；ACT 成功局中位数步数也已达 278 步，区间 234–299 步），说明 300 步窗口本身紧凑。查询延迟方面，`st1` 均值 `240.76 ms`（按 `replan=10` 折算动作供给速率 `41.53` 步/秒，阻塞式仿真，低于 50 Hz 控制频率），与 `st0`（`237.74 ms`）基本持平。
   - 后续若投入算力推进任务 D，计划优先：① 补评 `st0 step 5,000`；② 将 `st0` 与 `st1` 的 `s9999` 均扩评至 150 局；③ 从 `st1 s9999` 续训至 8–16 Epochs（官方 `pi0_aloha_sim` 全参约 32 Epochs）——选择 `st1` 续训的理由是**它与官方 π0.5 配方一致且从第 2 Epoch 起持续上升，而非已证明其优于 `st0`**。

全部原始逐局 JSON、清单与检验汇总见 [results/aloha_official_transfer_cube.json](../results/aloha_official_transfer_cube.json) 与 [results/aloha_official_transfer_cube_st1/](../results/aloha_official_transfer_cube_st1/)。

---

## 5. 全程真实踩坑与源码级排错清单（15 个高含金量故事，面试直接讲！）

下面整理了贯穿全项目的 15 个真实排错案例，涉及的耗时、资源峰值与误差均来自实测记录。

| # | 遇到的真实问题 | 根因定位（源码/系统层） | 解决方案与效果 |
| --- | --- | --- | --- |
| **1** | **官方单分支 LoRA 误触发 2B VLM 全参微调** | 读 `openpi/models/pi0_config.py:88` 发现 `get_freeze_filter()` 只冻结带 `"lora"` 的分支；在动作专家单分支 LoRA 下，语言主干和视觉编码器仍可训练 | 重写按模块路径精确过滤的 `build_freeze_filter()` + `--freeze-vision`，将可训练参数严格压至 24M–52M（0.72%–1.53%），单卡 L4 23GB 零 OOM |
| **2** | **`attn_vec_einsum` LoRA 合并输出精度全毁（误差 2.34）** | 读 `openpi/models/lora.py:67` 发现 `attn_vec_einsum` 的方程 `BTNH,NHD->BTD` 自动生成的 `eqn_a="BTNH,NHL->BTL"` 与 `eqn_b="BTL,NLD->BTD"` 会在两步分别沿 head 维 `N` 求和，直接 `W_a @ W_b` 数学不等价！且 `FeedForward._dot` 未乘 `scaling` | 推导出精确等效融合公式 `W_b_eff = sum(W_b, axis=-3, keepdims=True)` 再做 `matmul(W_a, W_b_eff) * scaling`，合并后通过 §4.1 的数值容差检查 |
| **3** | **3.4B LoRA 合并导出 PyTorch 触发 53.6 GB 主机 RAM OOM-Kill (`Exit 137`)** | `dmesg` 定位 `anon-rss=53.6GB`；原因是 `float32` 恢复（13.6GB）+ `flatten`（13.6GB）+ `copy.deepcopy`（13.6GB）+ PyTorch 实例化（13.6GB）四份驻留 | 改为 `bfloat16` 加载 + 逐张量临时 `fp32` 融合 + `uint16` 视图零翻倍直转 `torch.bfloat16` + `gc.collect()`，**原汇总记录的峰值 RAM 为约 21.8 GB** |
| **4** | **官方 PyTorch 转换脚本依赖路径名含 `"pi05"` + `runpy` 浅拷贝陷阱** | `convert_jax_model_to_pytorch.py:348` 写死 `if "pi05" in checkpoint_dir:` 区分 adaRMSNorm；且 `runpy.run_path` 返回浅拷贝 dict 无法替换函数内部 `torch.from_numpy` | 显式传 sentinel 路径名 `"pi05_merged"` 绕开路径依赖，并在 `try/finally` 内临时劫持 `torch.from_numpy` 支持 `ml_dtypes.bfloat16` |
| **5** | **`compute_norm_stats.py` 开 `--num-workers 4` 报 `PicklingError`** | 通过 `runpy.run_path` 动态加载的 `<run_path>.RemoveStrings` 无法被 PyTorch 多进程 worker `pickle` 序列化；且单进程扫 273k 帧 LIBERO 因逐帧解图像需 77 分钟 | 将 `KeepNumericStatsKeys` 移至模块顶层（在 worker 侧同时丢弃图像张量减 IPC 带宽）并支持 `--max-frames`，统计耗时从 77 分钟降至 7 分钟内且支持 4 进程 |
| **6** | **Colab `datasets 4.8.5` 与 `lerobot` 冲突 + `gcsfs` 缺 `google-auth`** | `datasets 4.x` 返回 `Column` 对象导致 `lerobot` `torch.stack()` 报 `TypeError`；`--no-deps` 安装 `gcsfs` 漏装 `google-auth`；且 Colab 预设 `UV_SYSTEM_PYTHON` 污染系统 Python | 在 `scripts/setup_colab.sh` 中 `unset UV_SYSTEM_PYTHON`，先装完整 `gcsfs==2026.2.0` 再 `--no-deps` 钉死 `datasets==3.6.0` |
| **7** | **Colab `gsutil` 下载 `pi05_base` 复合对象校验失败** | Colab 默认 Python 环境缺少 `crcmod` C 扩展，GCS 复合对象哈希校验报错 | 用 `gsutil -o GSUtil:check_hashes=never` 拉取 12GB 权重并持久化到 Google Drive `openpi_cache/`，切卡后秒级复用 |
| **8** | **GPU 上 `test_lora_merge_and_eval.py` 出现 `1.74e-5` 微小误差** | NVIDIA GPU 上 JAX 默认启用 TF32 / 融合顺序差异，两步 einsum 与单步 einsum 在 fp32 下存在 `1e-4` 级舍入差 | 测试中显式启用 `jax.default_matmul_precision("highest")` 验证严格数学等价 |
| **9** | **PyTorch 加载导出的 `model.safetensors` 报 `Unexpected key: embed_tokens.weight`** | 低内存优化使用了 `load_state_dict(..., assign=True)`，直接替换了张量引用，**打断了 `embed_tokens.weight` 与 `lm_head.weight` 之间的 Weight Tying（权重共享）** | `load_state_dict` 后显式调用 `pi0_model.paligemma_with_expert.paligemma.tie_weights()`，不仅彻底修复加载报错，还将 `model.safetensors` 体积从 **7.8 GB 瘦身至 6.8 GB（-1.0 GB）** |
| **10** | **PyTorch 推理报 `transformers_replace is not installed correctly`** | OpenPI 的 `PI0Pytorch` 依赖将自定义 `transformers_replace` 补丁覆盖进 site-packages 的 `transformers/` 以支持 adaRMSNorm | 在 `scripts/setup_colab.sh` 中自动复制 `openpi/src/openpi/models_pytorch/transformers_replace/*` 至 `site-packages/transformers/` |
| **11** | **LIBERO 依赖锁死 Python 3.8 + `torch 1.11`，与训练环境 `torch 2.7` 冲突** | 审查 `openpi/examples/libero/requirements.txt` 发现其针对 Py3.8 编译，强行混装会直接冲毁 `numpy<2` / `jax 0.5.3` / `torch 2.7` | 复刻官方 Client-Server 隔离思路，搭建 **三虚拟环境隔离**（`/content/pi05_venv` Py3.11、`/content/libero_venv` Py3.8、`/content/aloha_venv` Py3.11），通过本机 WebSocket 通信（客户端与模型计时差约 17 ms） |
| **12** | **LIBERO 首次 import 卡死后台脚本 & MuJoCo 无显示器渲染失败** | `libero` 首次初始化会调用交互式 `input()` 询问数据路径；无显示器环境默认 GL 渲染报错 | 在 `setup_colab.sh` 中预写 `/tmp/libero/config.yaml` + `LIBERO_CONFIG_PATH=/tmp/libero`，并配置 NVIDIA EGL ICD JSON（`/usr/share/glvnd/egl_vendor.d/10_nvidia.json`）+ `MUJOCO_GL=egl` |
| **13** | **WebSocket 闭环仿真首帧报 `1011 keepalive ping timeout`** | JAX 首次 `sample_actions` 触发 **37–47 秒同步 XLA JIT 编译**，阻塞了服务端事件循环，超过 `websockets` 默认 20 秒心跳超时 | 在 `serve_lora_policy.py` 开启端口监听前增加 `_warmup_policy_jit()` 用 1 条 dummy 样本预先完成编译，客户端连入后首帧延迟压至 ~0.17s，后续闭环使用同一预热机制 |
| **14** | **继承 `pi05_libero` 导致 π0.5 在 ALOHA 绝对关节任务上静默丢弃 14 维本体感觉** | 逐行追查 `openpi/training/config.py:745`、`models/pi0.py:151-153` 与 `transforms.py:256-260`：继承 `pi05_libero` 带上 `discrete_state_input=False`，而 `pi05=True` 不建连续 `state_proj` token、关闭离散输入时 `TokenizePrompt` 又令 `state=None`，导致 `st0` 全程无关节位置输入，且 OpenPI 不保存训练配置极易在加载期静默错配 | 全链路（训练/服务/合并导出/测速）接通 `--discrete-state-input` 与 `manifest.json` 强校验（不匹配直接抛 `ValueError`）；在 `AlohaTransferCube` 上跑通 `st0 vs st1` 单变量 4-Epoch 对照：`s9999` 成功率 `8/50` 对 `3/50`（McNemar `p=0.1797` 不显著），最确定发现是第 1 Epoch 抓起率 `6%` 对 `72%`（`p≈4×10⁻¹²`），抓起后交接比例 `8/26` 对 `3/34` 为待验证线索 |
| **15** | **ACT 适配器跨版本静默跳过归一化 + `gym-aloha` 300 步截断口径失真** | 对照 LeRobot 上游多版本源码发现 `>=0.4.0` 已移除策略内 `normalize_inputs`/`unnormalize_outputs` 改由外置 `make_pre_post_processors()` 处理，初版 `hasattr` 分支会导致归一化空间数值直接下发；同时核对 `gym-aloha 0.1.0–0.1.5` 注册上限均为 300 步，原脚本记 `max_steps=400` 失真 | 按 `lerobot.__version__` 显式三分支重写 `serve_act_baseline.py` 并通过 10 帧示范对拍（`0.0438`）+ `lerobot-eval` 20 局（`13/20`）+ 适配器 50 局（`37/50 = 74.0%`）三步验证；`eval_aloha_sim.py` 默认上限改回 300 并在 JSON 落盘 `env_max_episode_steps` 与 `episode_steps` |

---

## 6. 具身智能实习高频面试题与标准回答（直接背下来用！）

### Q1：π0 和 π0.5 在模型结构上有什么核心区别？
> **标准答法**：
> 两者都采用 **PaliGemma (SigLIP + Gemma-2B) 作为 Prefix VLM + Gemma-300M 作为 Suffix Action Expert**，用 **Flow Matching（流匹配）** 生成连续动作序列（Action Chunking）。核心差异有两点（我读过 `openpi/models/pi0.py` 源码）：
> 1. **状态输入方式**：π0 用 `state_proj` 把本体状态拼进 Action Expert 后缀；π0.5 支持将离散化状态直接并入语言提示 Prefix（`discrete_state_input`，LIBERO 配置里设为 `False`）。
> 2. **时间步注入方式**：π0 用 `action_time_mlp` 拼接动作与时间步嵌入；π0.5 改为在 Action Expert 的每一层 RMSNorm 里引入 **adaRMSNorm（自适应层归一化）**，通过 `time_mlp_in/out` 和各层的 `Dense_0` 生成 `scale / shift / gate` 调制特征。一次查询中，前缀缓存可以跨去噪步复用。

### Q2　本项目如何训练和采样 Flow Matching 动作块？

> 将归一化动作块 $a$ 和同形状的高斯噪声 $e$ 按 $x_t=(1-t)a+te$ 插值，监督目标是 $u=e-a$。训练最小化速度场 MSE。推理从 $t=1$ 的噪声出发，用负步长 $-1/N$ 做 $N$ 次欧拉更新。每个训练样本的插值路径是直线，模型在给定观测和当前位置时学习条件平均速度，生成轨迹仍可弯曲。本实验比较同一策略的步数，对 DDPM 或 DDIM 的胜负需要另设对照。

### Q3　为什么这套单卡训练配置关闭 EMA？

> OpenPI 的训练状态在启用 EMA 时还维护一套滑动平均参数。将 `ema_decay` 设为 `None` 减少显存需求，符合这组单卡实验的预算。要检验 EMA 对收敛或闭环表现的影响，需另做开关对照。[本项目配置](../train_config.py)

### Q4：你为什么做 `both` vs `action_expert_only` vs `vlm_only` 这组消融？结论是什么？
> **标准答法**：
> VLA 天然分为“视觉-语言高层理解（VLM 2B）”和“底层动作流匹配去噪（Action Expert 300M）”两部分。我在单卡 L4 (23GB) 上冻结 SigLIP 视觉编码器，在 14-DoF ALOHA 跨本体任务上对比了三组：
> - 联合模式、Expert LoRA、VLM LoRA 的最低已记录训练损失分别为 0.0377、0.0419、0.0397，三组均保留可训练投影头。
> - Expert LoRA 组完成 100 步的总耗时比联合模式少 31.4%。这组对照衡量短训拟合和耗时，闭环好坏尚需同协议对照。

### Q5：不同机器人本体（比如 7-DoF Franka 和 14-DoF 双臂 ALOHA）自由度和相机数都不同，怎么统一喂给同一个 π0.5 模型？
> **标准答法**：
> 这就是我方向 D 做的声明式跨本体适配框架（`EmbodimentSpec + GenericLeRobotDataConfig`）：
> 1. **动作/状态维度对齐**：π0.5 统一使用 `action_dim=32` 的动作向量宽度；输入阶段分别补齐状态和动作，例如 LIBERO 有 8 维状态与 7 维动作，ALOHA 的状态与动作都是 14 维，推理输出阶段再用 `GenericEmbodimentOutputs` 精确裁回对应自由度；
> 2. **相机槽位对齐**：固定三路槽位（`base_0_rgb`, `left_wrist_0_rgb`, `right_wrist_0_rgb`），缺失视角用全零图像填充并将 `image_mask` 置为 `False`（让 Transformer Attention Mask 屏蔽掉无效视觉 token）；
> 3. **动作空间对齐**：通过 `delta_action_mask` 将绝对关节目标在训练时转为相对当前状态的 Delta（夹爪保持绝对值），推理输出时通过 `AbsoluteActions` 严格逆变换回绝对目标（往返测试使用 `rtol=atol=1e-5`）。

### Q6：为什么要把 LoRA 权重合并回 Dense 再导出 PyTorch，而不是线上直接跑 LoRA？
> **标准答法**：
> 1. **推理零开销**：未合并的 LoRA 每层要多做两次小矩阵乘（`x @ W_a @ W_b`）并加回主路径，增加了 kernel launch 和访存开销；数学合并 `W' = W + \Delta W` 后推理图与原生 Dense 模型完全一致，消除了独立 LoRA 分支的额外计算；
> 2. **部署生态兼容**：将合并权重导出为 `model.safetensors`，配合匹配的模型定义和输入输出变换，即可比较 PyTorch Eager 与编译推理，且我通过 `bfloat16` 流式合并将转换峰值内存从 53.6 GB 压到 ~22 GB，消费级工作站也能跑通转换。

### Q7：如果训练 Loss 降得很好（比如 0.037），能说明机械臂在真机/仿真里一定抓得起来吗？
> **标准答法**：
> 训练损失衡量给定示范观测时对整块动作流匹配速度的拟合。闭环中，下一个观测由策略刚执行的动作决定，早期误差可能把后续状态推离训练分布。ALOHA 的 step 4999 权重就是例子：训练损失已降到约 0.02，每 5 步重规划时仍只有 3/15 局取得阶段奖励，0/15 完成插入。

---

## 7. 可直接放进实习简历的项目描述（已填入今日真实实测数据）

> **基于 π0.5 (OpenPI) 的 VLA 高效 LoRA 微调、跨本体适配与多后端闭环仿真部署**（GitHub: `no-bike/pi0.5forMyOwnStudy`）
> - **模块化 LoRA 微调与跨本体适配**：按参数路径重写冻结过滤器并支持冻结 SigLIP，在单卡 NVIDIA L4 上将可训练参数压至 0.72%–1.53%，完成 ALOHA 双臂 3 组模块消融与 5,000 步续训（GPU 平均利用率 97.5%）；构建声明式跨本体管线及官方 ALOHA 配方预设。
> - **跨头 LoRA 合并与多后端推理加速**：推导修正 `attn_vec_einsum` 跨头求和合并公式（fp32 层级数值误差 `< 1e-5`），用 `bfloat16` 流式合并将转换峰值主机 RAM 从 53.6 GB（OOM）降至 21.8 GB 并修复权重共享瘦身至 6.8 GB；L4 上 10 步去噪下 `torch.compile` 将动作块查询从 PyTorch Eager 480.00 ms 降至 172.41 ms（2.78×），JAX 合并后查询耗时减少 8.2%。
> - **双仿真闭环验证与状态输入源码排查（690 局）**：搭建三虚拟环境隔离 + 启动前 JIT 预热闭环服务，在 LIBERO-Spatial 缩减协议（10×5）上验证官方 `pi05_libero` 3 步与 10 步去噪均达 50/50；接入 LeRobot 官方 ACT 基线完成 10 帧对拍（`0.0438`）、自带 20 局交叉验证（`13/20`）与适配器 50 局验证（`37/50 = 74.0%`, 95% CI `[60.45%, 84.13%]`）证实 `AlohaTransferCube-v0` 评测环可信；源码排查定位继承 `pi05_libero` 导致 `discrete_state_input=False` 静默丢弃 14 维本体感觉的问题，补齐训练清单强校验并完成 4-Epoch `st0 vs st1` 单变量对照（350 局，`s9999` `8/50` 对 `3/50`，McNemar `p=0.1797` 不显著；并发现加状态后第 1 Epoch 抓起率明显更慢：`6%` 对 `72%`，Fisher `p≈4×10⁻¹²`，提出“保持不动捷径”等可检验候选假说）。

---

## 8. 全部持久化产出清单（GitHub 仓库 `results/` + Google Drive `/MyDrive/pi05_project/`）
- **仓库内可直接核验的原始评测汇总（`results/`）**：
  - `results/aloha_baseline_act/`：任务 A ACT 官方基线 50 局适配器验证逐局 JSON 与报告（`37/50`）；
  - `results/aloha_official_transfer_cube.json`：任务 C `st0 vs st1` 全里程碑统计汇总、Wilson CI、阶段分布、失败撞满 300 步计数与 Fisher / McNemar 精确检验；
  - `results/aloha_official_transfer_cube_st0/` 与 `results/aloha_official_transfer_cube_st1/`：`st0`（3 个里程碑）与 `st1`（4 个里程碑）逐局 `eval_summary.json`、`eval_report.md` 及 `manifest.json`。
- **Google Drive 完整权重与录像归档（`/MyDrive/pi05_project/`）**：
  - `checkpoints/`：3 组 100 步消融 + 5,000 步长训 + 官方对齐配方 `st0` 与 `st1` 全套 10,000 步里程碑 checkpoint（`2500 / 5000 / 7500 / 9999`）；
  - `eval_outputs/benchmark/`：4 后端 × 4 去噪步数（16 组）延迟与显存 JSON/MD 报告；
  - `eval_outputs/libero_spatial/`：4 组共 200 局闭环报表 + **110 条 MP4 视频**；
  - `eval_outputs/aloha_sim/` & `eval_outputs/aloha_sim_5k/`：6 组共 90 局 Insertion 闭环报表 + **18 条 MP4 视频**；
  - `eval_outputs/aloha_official_transfer_cube/`：`st0`（150 局）与 `st1`（200 局）闭环报表及成功/失败录屏（含 `st1 s9999` 8 条满分 `*_success_r4.mp4`）；
  - `experiment_logs/`：全部训练日志、服务端日志与 `nvidia-smi` GPU 遥测 CSV（含 `st1` 3,360 点 `99.1%` 利用率采样）。

**复核顺序**。核对 LIBERO 时先看每组 `eval_summary.json` 中的 `total_episodes`、`total_successes`、`per_task` 与 `failures[].error`（可区分评测异常和正常结束的失败）。核对 ALOHA 时再检查 `max_rewards`、`mean_max_reward` 和成功局数。评测脚本对部分子进程错误会继续执行，复跑后应逐组核对文件及局数。用于明确冻结范围和复跑 CPU 测试的命令见[入门详解末尾](beginner_deep_dive_guide.md)。
