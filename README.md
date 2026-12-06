# π0.5 (OpenPI) LoRA 高效微调、跨本体适配、推理加速与双仿真闭环

围绕 Physical Intelligence 开源的 3.4B 视觉-语言-动作大模型 [openpi](https://github.com/Physical-Intelligence/openpi)（π0.5）构建的一套**零侵入官方源码**的端到端研究与部署工程。全部训练、权重合并导出、多后端测速与 **690 局 MuJoCo 闭环仿真评测**（单卡 **NVIDIA L4 23 GB** 完成 200 局 LIBERO-Spatial + 440 局自训 ALOHA-Sim，本机 CPU 完成 50 局 ACT 基线适配器验证及 20 局 LeRobot 自带交叉验证）均已实测落盘。

- 深度实验报告、15 个源码排错复盘与面试问答：[docs/experiment_report.md](docs/experiment_report.md)
- 零基础全链路图文详解（含 STAR 故事与口播稿）：[docs/beginner_deep_dive_guide.md](docs/beginner_deep_dive_guide.md)

---

## 闭环仿真演示（MuJoCo EGL 无头实测）

| LIBERO-Spatial Task 0（`pi05_libero`, 3 步去噪 · 成功） | LIBERO-Spatial Task 3（`pi05_libero`, 3 步去噪 · 成功） | ALOHA-Sim 14-DoF 双臂（自训 LoRA `st1` · TransferCube 成功样例） |
| :---: | :---: | :---: |
| ![LIBERO Task 0 3步去噪成功抓放](docs/figures/demo_libero_task0_success.gif) | ![LIBERO Task 3 3步去噪成功抓放](docs/figures/demo_libero_task3_success.gif) | ![ALOHA-Sim 14-DoF自训LoRA双臂交接成功](docs/figures/demo_aloha_transfer_cube_success.gif) |
| *Pick up black bowl between plate and ramekin → plate* | *Pick up black bowl on cookie box → plate* | *Transfer cube（自训 `st1 s9999` 成功率 `8/50`, 95% CI `[8.34%, 28.51%]`, 样例 `ep05` 满分 `r=4.0`）* |

> 注：以上动图均由 [scripts/mp4_to_gif.py](scripts/mp4_to_gif.py) 从实测 MuJoCo 录屏 MP4 转换而来。LIBERO 组为官方 `pi05_libero @ 3 denoising steps` 在缩减协议（10 任务 × 5 个初始状态）下的实测样例（50/50 成功，查询均值 165.08 ms）；ALOHA 组为自训 π0.5 LoRA（对齐官方 `LeRobotAlohaDataConfig` + 开启 `discrete_state_input=True`，`bs=8 × 10,000` / 4 Epochs）在 `AlohaTransferCube-v0` 50 局评测中该 checkpoint（成功率 **8/50 = 16.0%**，95% Wilson CI `[8.34%, 28.51%]`）的成功交接样例（`ep05`, `reward = 4.0 / 4.0`）。

---

## 核心实测亮点一览（单卡 NVIDIA L4 23 GB）

| 维度 | 核心成果（全部基于真实测量与原始 JSON 归档） |
| --- | --- |
| **单卡 LoRA 模块消融与 5,000 步长训** | 官方冻结过滤器不覆盖“只给一个分支挂 LoRA”的消融配置；按参数路径重写模块化过滤器并支持冻结 SigLIP，将可训练参数压至 **0.72%–1.53%**。在 ALOHA-Insertion 上完成 5,000 步续训，训练损失从 **`0.216` 降到 `0.022`**（起点相对“输出全零 ≈ 1.0”已较低，说明底座先验不错），续训阶段 GPU 平均利用率 **97.5%**；`action_expert_only`（0.72%）含编译与保存的 100 步总耗时少 **31.4%**（稳态每步耗时需单独计量）。显存监控峰值约 `20.5 GB` 含 JAX/XLA 预分配显存池（`XLA_PYTHON_CLIENT_MEM_FRACTION=0.9`）。 |
| **LoRA 跨头合并与低内存导出** | 推导修正 `attn_vec_einsum` 跨头求和合并公式，逐层数值等价（fp32，`rtol=1e-4`，CPU 数值误差 `< 1e-5`；整模型端到端动作尚未另行对拍）。采用 `bfloat16` 流式融合将转换峰值主机 RAM 从 **53.6 GB（OOM）降至 21.8 GB（-59.3%）**；修复 `assign=True` 权重共享后 `model.safetensors` 瘦身至 **6.8 GB（-1.0 GB）**。 |
| **4 后端 × 4 去噪步数推理基准** | 合并后 JAX 10 步查询耗时少 **8.2%**（`222.89 → 204.63 ms`，单位时间查询吞吐高 8.9%）；结合 **`torch.compile (reduce-overhead)`** 将 10 步查询从 PyTorch Eager **480.00 ms** 压至 **172.41 ms（提速 2.78×）**，反超未合并 JAX LoRA 29.3%，单步去噪耗时从 32.72 ms 降至 6.32 ms（降幅 5.2×），PyTorch 张量峰值分配 **7.33 GB**。 |
| **评测环验证与状态输入单变量对照（690 局）** | **① LIBERO-Spatial（200 局，缩减协议 10 任务 × 5 初始状态）**：官方 `pi05_base` Zero-shot `0/50`，官方 `pi05_libero` 在 10 / 5 / 3 步去噪下分别为 `50/50`、`48/50`、`50/50`（官方完整协议为每任务 50 个初始状态，公开值 98.8%）。<br>**② `AlohaTransferCube-v0` 评测环端到端验证**：专家示范回放关节跟踪误差 `0.0104 rad`、`adapt_to_pi` 往返误差 `2.69e-8`；接入 LeRobot 官方 ACT 基线（[模型卡](https://huggingface.co/lerobot/act_aloha_sim_transfer_cube_human) 500 局 `83.0%`，查看日期 2026-12-06），10 帧示范对拍平均 `\|pred − demo\| / std = 0.0438`，`lerobot-eval` 20 局 `13/20 (65.0%)`，经适配器 + 本仓库原样 `eval_aloha_sim.py` 50 局达 **`37/50 (74.00%)`**（95% CI `[60.45%, 84.13%]`），证实 `AlohaTransferCube-v0` 评测环可信（`AlohaInsertion-v0` 评测环未单独验证）。<br>**③ `discrete_state_input` 单变量对照（350 局）**：定位继承 `pi05_libero` 导致 `discrete_state_input=False` 静默丢弃 14 维本体感觉的问题，在 `AlohaTransferCube-v0`（`bs=8 × 10,000` / 4 Epochs，300 步上限）做干净对照：`st0 (False)` `s2500 / s7500 / s9999` 为 **`0/50`、`2/50`、`3/50`（6.0%，CI `[2.06%, 16.22%]`）**；`st1 (True)` `s2500 / s5000 / s7500 / s9999` 为 **`0/50`、`0/50`、`5/50`、`8/50`（16.0%，CI `[8.34%, 28.51%]`）**。`s9999` 主终点 Fisher `p = 0.1997`、McNemar `p = 0.1797`（观察到更高趋势，50 局下不显著）；最确定的统计差异在训练早期——第 1 Epoch 抓起率 `st1` 仅 `6% (3/50)` 对 `st0` `72% (36/50)`（Fisher `p ≈ 4×10⁻¹²`），且至第 4 Epoch 抓起率仍低于 `st0`（`52%` 对 `68%`）；另有一条待验证的探索性线索：抓起后交接比例为 `8/26` 对 `3/34`（事后指标、分母为处理后变量且未做多重校正，不作结论）。 |

---

## 实验结果可视化

### 1. 方向 A & D：VLA 模块化 LoRA 消融与 14-DoF ALOHA 5,000 步长训
![三组VLA模块化LoRA消融与5000步长训收敛曲线](docs/figures/fig1_ablation_and_5k_loss.png)

| 消融模式 (`freeze_vision=True`) | VLM 变体 | Action Expert 变体 | 总参数 | 可训练参数（占比） | 100 步总耗时（含编译与保存） | 最低已记录 Loss | 相对 `both` 总耗时缩短 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| `both` | `gemma_2b_lora` | `gemma_300m_lora` | 3.40B | 52.15M (**1.53%**) | 04:56 | **0.0377** | 基准 (1.00×) |
| `action_expert_only` | `gemma_2b` | `gemma_300m_lora` | 3.38B | 24.28M (**0.72%**) | **03:23** | 0.0419 | **-31.4%** |
| `vlm_only` | `gemma_2b_lora` | `gemma_300m` | 3.38B | 30.03M (**0.89%**) | 03:36 | 0.0397 | **-27.0%** |
| `full_action_expert` | `gemma_2b` | `gemma_300m` | 3.35B | 430.10M (12.83%) | - | - | 配置支持（未短训） |

### 2. 硬件遥测与系统级内存瘦身
![NVIDIA L4 GPU利用率演进与方向B内存瘦身对比](docs/figures/fig2_gpu_telemetry.png)

> 注：图 2 中的显存监控读数（约 `20.5 GB / 23.0 GB`）反映设备级已分配显存，包含 JAX/XLA 按 `XLA_PYTHON_CLIENT_MEM_FRACTION=0.9` 预分配的显存池，不等同于模型与优化器张量的真实净占用。

### 3. 方向 B：4 后端 × 4 去噪步数延迟基准与瓶颈拆解（16 组实测）
![4后端x4去噪步数延迟对比与10步前向性能瓶颈拆解](docs/figures/fig3_inference_latency_and_breakdown.png)

| 后端 | 去噪步数 | Mean E2E (ms) | P95 (ms) | 模型前向 (ms) | 动作供给速率折算值（`replan=5` 步/秒）* | 相对 Eager-10 加速 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| PyTorch Eager (Merged) | 10 | 480.00 | 486.92 | 474.40 | 10.42 | 1.00× |
| JAX LoRA (未合并) | 10 | 222.89 | 231.17 | 206.50 | 22.43 | 2.15× |
| JAX Merged Dense | 10 | 204.63 | 204.99 | 189.77 | 24.43 | 2.35× |
| **PyTorch `torch.compile` (Merged)** | **10** | **172.41** | **174.68** | **166.22** | **29.00** | **2.78×** |
| **PyTorch `torch.compile` (Merged)** | **5** | **140.45** | **143.77** | **134.37** | **35.60** | **3.42×** |
| **PyTorch `torch.compile` (Merged)** | **3** | **127.02** | **129.17** | **121.23** | **39.36** | **3.78×** |
| **PyTorch `torch.compile` (Merged)** | **1** | **115.34** | **118.74** | **109.36** | **43.35** | **4.16×** |

*\*注：动作供给速率折算值 = `replan_steps ÷ 查询耗时(秒)`，仅衡量离线纯推理吞吐，未计入相机采集、仿真步进与执行器耗时，不代表真机闭环控制频率。*

### 4. 双 MuJoCo 闭环仿真评测（690 局真实物理仿真 + ACT 交叉验证）
![LIBERO-Spatial 200局闭环成功率与10子任务完成步数对比](docs/figures/fig4_libero_closed_loop.png)

![ALOHA-Sim双臂插孔训练步数成长曲线与replan_steps消融](docs/figures/fig5_aloha_scaling_and_replan.png)

![ALOHA-Sim TransferCube st0与st1单变量对照学习曲线与阶段奖励分布](docs/figures/fig6_aloha_official_recipe_transfer_cube.png)

#### (1) LIBERO-Spatial（缩减协议：10 任务 × 5 初始状态 = 50 局/组）与 ALOHA-Insertion（旧自定义配方）

| 仿真套件 & 配置 | 去噪 / Replan | 评测局数 | 闭环表现（成功率 / 95% Wilson CI / 阶段奖励） | 查询耗时 Mean / P95 (ms) | 动作供给速率折算（步/秒）* |
| --- | ---: | ---: | --- | ---: | ---: |
| LIBERO-Spatial `pi05_base` (Zero-shot) | 10 / 5 | 50 | `0.00%` (0/50, `[0.00%, 7.13%]`) | 209.82 / 212.26 | 23.83 |
| LIBERO-Spatial `pi05_libero`（官方权重） | 10 / 5 | 50 | **`100.00%` (50/50, `[92.87%, 100.00%]`)** | 206.43 / 208.43 | 24.22 |
| LIBERO-Spatial `pi05_libero`（官方权重） | 5 / 5 | 50 | `96.00%` (48/50, `[86.54%, 98.90%]`) | 177.52 / 179.34 | 28.17 |
| LIBERO-Spatial `pi05_libero`（官方权重） | 3 / 5 | 50 | **`100.00%` (50/50, `[92.87%, 100.00%]`)** | **165.08 / 166.89** | 30.29 |
| ALOHA-Insertion 旧配方 `step 100 → 4,999` | 5 / 5 | 60 (4×15) | 完整插入 `0/15`；`mean_max_reward: 0.000 → 0.267`（最高 `r=2` 抓起） | 193.88 / 197.10 | 25.79 |
| ALOHA-Insertion 旧配方 `step 4,999` (`rp=2` vs `10`) | 5 / 2, 10 | 30 (2×15) | 完整插入 `0/15`；`mean_max_reward: 0.133` vs `0.000` | 195.8 / 198.0 | 10.21 / 51.08 |

> **口径说明**：
> - LIBERO-Spatial 官方完整协议为 10 任务 × **50 个初始状态**（500 局，官方公开成绩 **98.8%**）；上表采用缩减协议（每任务前 5 个初始状态，50 局/组），仅反映该样本集下的推理加速权衡。
> - `AlohaInsertion-v0`（单顶视，LeRobot 官方 ACT 公开基线为 **20.6%** / 500 局，据 [Hugging Face 模型卡](https://huggingface.co/lerobot/act_aloha_sim_insertion_human)，查看日期 2026-12-06）与下方 `AlohaTransferCube-v0` 任务及阶段奖励含义完全不同，**两任务分开报告，不做跨任务相除比较**。
> - 动作供给速率折算值 = `replan_steps ÷ 查询耗时(秒)`；仿真循环为阻塞式执行，不代表真机控制频率。

#### (2) ALOHA-TransferCube：评测环基线验证（任务 A）与 `st0 vs st1` 状态输入单变量对照（任务 C）

> **统一环境口径**：`gym-aloha`（0.1.0–0.1.5 全部版本）将 `AlohaTransferCube-v0` 注册为 `max_episode_steps=300`（6 秒 @ 50 Hz），评测器不覆盖上限。阶段奖励定义取自 `gym-aloha` 源码：`r=0` 未触碰、`r=1` 方块碰到右爪、`r=2` 被右爪提离桌面、`r=3` 碰到左爪、`r=4` 左爪接住且方块离桌（成功）；**抓起率**统一定义为 `r ≥ 2`（`grasp_or_better`）。

| 策略 / 里程碑 | 局数 / 步数上限 | 成功数（成功率） | 95% Wilson CI | 抓起率 (`r≥2`) | 阶段分布 (`0/1/2/3/4`) | 失败撞 300 步 | 查询耗时 Mean / P95 (ms) |
| --- | :---: | ---: | :---: | ---: | :---: | ---: | ---: |
| **参考：LeRobot ACT 模型卡公开值**（[HF 来源](https://huggingface.co/lerobot/act_aloha_sim_transfer_cube_human)，2026-12-06 查看） | 500 / 300 | `83.0%` | - | - | - | - | - |
| **任务 A：`lerobot-eval` 交叉验证**（ACT, CPU, `seed=1000`） | 20 / 400 | `13/20` (`65.0%`) | `[43.29%, 81.88%]` | - | `avg_max_r = 3.15` | - | - |
| **任务 A：ACT 适配器 + 原样 `eval_aloha_sim.py`**（480×640, `rp=100`, `seed=7`） | **50 / 300** | **`37/50` (`74.00%`)** | **`[60.45%, 84.13%]`** | **`92.0%` (46/50)** | `0 / 4 / 9 / 0 / 37` | 13 / 13 | 70.80 / 72.90 (CPU) |
| **任务 C `st0` (`discrete_state_input=False`) `s2500` (1 ep)** | 50 / 300 | `0/50` (`0.0%`) | `[0.00%, 7.13%]` | `72.0%` (36/50) | `8 / 6 / 36 / 0 / 0` | 50 / 50 | 236.82 / 238.84 |
| **任务 C `st0` (`discrete_state_input=False`) `s7500` (3 ep)** | 50 / 300 | `2/50` (`4.0%`) | `[1.10%, 13.46%]` | `58.0%` (29/50) | `15 / 6 / 27 / 0 / 2` | 48 / 48 | 237.68 / 239.60 |
| **任务 C `st0` (`discrete_state_input=False`) `s9999` (4 ep)** | 50 / 300 | `3/50` (`6.0%`) | `[2.06%, 16.22%]` | `68.0%` (34/50) | `9 / 7 / 31 / 0 / 3` | 47 / 47 | 237.74 / 239.64 |
| **任务 C `st1` (`discrete_state_input=True`) `s2500` (1 ep)** | 50 / 300 | `0/50` (`0.0%`) | `[0.00%, 7.13%]` | `6.0%` (3/50) | `41 / 6 / 3 / 0 / 0` | 50 / 50 | 240.16 / 242.11 |
| **任务 C `st1` (`discrete_state_input=True`) `s5000` (2 ep)** | 50 / 300 | `0/50` (`0.0%`) | `[0.00%, 7.13%]` | `8.0%` (4/50) | `44 / 2 / 4 / 0 / 0` | 50 / 50 | 240.18 / 242.35 |
| **任务 C `st1` (`discrete_state_input=True`) `s7500` (3 ep)** | 50 / 300 | `5/50` (`10.0%`) | `[4.35%, 21.36%]` | `30.0%` (15/50) | `28 / 7 / 10 / 0 / 5` | 45 / 45 | 240.40 / 242.56 |
| **任务 C `st1` (`discrete_state_input=True`) `s9999` (4 ep)** | **50 / 300** | **`8/50` (`16.0%`)** | **`[8.34%, 28.51%]`** | `52.0%` (26/50) | `17 / 7 / 18 / 0 / 8` | 42 / 42 | 240.76 / 242.77 |

> **评测环验证与 `st0 vs st1` 统计判读要点**：
> 1. **`AlohaTransferCube-v0` 评测环端到端验证**：[verify_aloha_eval_loop.py](eval_and_deploy/verify_aloha_eval_loop.py) 实测专家轨迹 400 步关节跟踪误差 `0.0104 rad`、`AlohaInputs/Outputs (adapt_to_pi=True)` 数值往返误差 `2.69e-8`；进一步经 [serve_act_baseline.py](eval_and_deploy/serve_act_baseline.py) 接入官方 ACT 基线（`lerobot==0.4.4`），10 帧示范对拍平均 `|pred − demo| / std = 0.0438`，50 局闭环达到 **`37/50 (74.00%)`**（95% CI `[60.45%, 84.13%]`，覆盖模型卡 500 局 `83.0%` 参考值），证实 `AlohaTransferCube-v0` 这一任务的观测格式、动作语义、步进与计分链路可信（`AlohaInsertion-v0` 评测环未单独验证）。
> 2. **静默丢弃 14 维本体感觉排查**：继承 `pi05_libero` 会带上 `discrete_state_input=False`，而 `openpi/models/pi0.py:151` 在 `pi05=True` 时不加连续 `state_proj` token、`openpi/transforms.py:256` 在 `discrete_state_input=False` 时把 `state` 置为 `None`，导致 `st0` 完全缺失 14 维本体感觉。任务 C 在相同超参（`bs=8 × 10,000` / 4 Epochs、`seed=42`、同一份 `norm_stats.json`，L4 平均 GPU 利用率 `99.1%`）下仅开启 `discrete_state_input=True` 跑出 `st1` 对照。
> 3. **主终点判读与最确定的早期发现**：
>    - **主终点（不显著）**：在 `s9999` 上 `st1`（`8/50 = 16.0%`, CI `[8.34%, 28.51%]`）相对 `st0`（`3/50 = 6.0%`, CI `[2.06%, 16.22%]`），配对表 `{both_ok: 1, only_st0: 2, only_st1: 7, both_fail: 40}`，Fisher 双侧 **`p = 0.1997`**、精确 McNemar **`p = 0.1797`** → 按预先设定的判读规则：**观察到更高的成功率趋势，但在每组 50 局下未达 `p < 0.05` 统计显著性**（`st0` 组内 `s2500 → s9999` 的 `0/50 → 3/50` 同样不显著，`p ≈ 0.24`）。第 3–4 Epochs `st1` 成功数更高（`5/50`、`8/50` 对 `2/50`、`3/50`，不显著），但抓起率仍低于 `st0`（`30% / 52%` 对 `58% / 68%`）。
>    - **最确定的发现（早期“起步慢”）**：任务 C 中统计上最结实的差异出现在训练早期——第 1 Epoch 抓起率 `st1` 仅 **`6% (3/50)`** 对 `st0` **`72% (36/50)`**（Fisher 双侧 **`p ≈ 4×10⁻¹²`**），`st1` 前 2 Epochs 分别有 `41/50` 与 `44/50` 局完全未触碰方块（`r=0`）。原因**尚未验证**，当前并列两个候选解释：① **保持不动捷径假说**：任务使用绝对关节目标，下一帧关节角与当前状态很接近，输入当前关节角后早期低损失捷径可能是“照抄当前状态（保持不动）”，而 `st0` 无状态可抄只能靠视觉伸向方块；② **LoRA 文本条件适配滞后**：小参数 LoRA 适应含状态 token 的提示词更慢（但 π0.5 底座预训练本身开启离散状态且前缀张量同为 200 定长，因此该解释存疑）。可检验方案：在数据集上抽 100 帧对比 `st0 / st1` `step 2,500` 的归一距离 `|a_demo − s|`、`|a_pred − s|` 与 `|a_pred − a_demo|`。
>    - **待验证的探索性线索**：抓起后完成交接的比例在 `s9999` 为 `8/26 (30.8%)` 对 `3/34 (8.8%)`（`s7500` 为 `5/15` 对 `2/29`）。该指标为看完数据后选取、条件在“是否抓起”这一处理后变量上（两组分母并非同一批局）且未做多重校正，**仅作为待验证线索，不作结论**。下一步计划：对 `st0 / st1` `s9999` 各加评至 150 局检验主终点，并优先从 `st1 s9999` 续训至 8–16 Epochs（理由是它与官方 π0.5 配方一致且从第 2 Epoch 起持续上升，而非已证明其优于 `st0`）。
> 4. **查询耗时口径**：`st0 / st1` 单次查询耗时 `237.7 / 240.8 ms`，按 `replan_steps=10` 折算动作供给速率约 `42.1 / 41.5` 步/秒，低于 ALOHA 50 Hz 控制频率，且仿真循环是阻塞式等待。所有失败局 100% 跑满 300 步上限（而 50 条示范轨迹本身均为 400 帧）。

---

## 目录结构

```text
.
├── train_config.py                             # 模块化冻结过滤器、官方 ALOHA 预设、discrete_state_input 开关与训练清单校验
├── run_train.py                                # 训练入口（支持消融、官方/自定义本体、--discrete-state-input、断点续训与清单写入）
├── inspect_params.py                           # 基于 jax.eval_shape 的零显存分模块参数统计工具
├── compute_norm_stats.py                       # 支持多进程与 --max-frames 的归一化统计脚本
├── data_preview.py                             # 数据维度与 NaN/Inf 校验预览
├── eval_and_deploy/
│   ├── merge_lora_to_pytorch.py                # bfloat16 流式 LoRA 合并、清单校验与 PyTorch safetensors 导出
│   ├── serve_lora_policy.py                    # 带启动前 JIT 预热与清单强校验的 WebSocket 统一策略服务
│   ├── serve_act_baseline.py                   # LeRobot ACT 官方基线 WebSocket 适配器（按 lerobot.__version__ 显式分支）
│   ├── verify_aloha_eval_loop.py               # ALOHA 变换往返误差与专家示范轨迹回放自检脚本
│   ├── eval_libero.py                          # LIBERO 闭环评测与延迟/失败视频报告
│   ├── eval_aloha_sim.py                       # ALOHA-Sim 双臂闭环评测（支持 --obs-format / --resize-size 0 / Wilson CI / 逐局步数）
│   └── benchmark_inference.py                  # 多后端 × 去噪步数延迟与显存基准脚本（接入清单校验与状态开关）
├── custom_embodiment/
│   ├── robot_spec.py                           # 声明式本体规范（7-DoF LIBERO / 14-DoF ALOHA / 6-DoF SO-100）
│   ├── transforms.py                           # 通用跨本体 Inputs/Outputs 与可逆 Delta/Absolute 管线
│   ├── convert_episodes_to_lerobot.py          # 原始 NPZ 轨迹质检与标准 LeRobot 转换工具
│   └── configs/so100_example.json              # 自定义 6-DoF 机械臂 JSON 配置示例
├── scripts/
│   ├── setup_colab.sh                          # 三虚拟环境隔离（pi05 + libero py3.8 + aloha）一键装机脚本
│   ├── run_ablation_suite.sh                   # 方向 A 模块消融一键脚本
│   ├── run_eval_sweep.sh                       # LIBERO 去噪/重规划扫参一键脚本
│   ├── run_colab_experiments.sh                # 全自动 A/B/D 实验编排与 nvidia-smi 监控脚本
│   ├── run_colab_sim_and_longtrain.sh          # 长训 + ALOHA/LIBERO 双仿真闭环一键编排脚本
│   ├── run_colab_aloha_official_recipe.sh      # 官方 ALOHA 配方对齐重训（支持 DISCRETE_STATE_INPUT=0/1 与 RESUME=1）及 50 局评测脚本
│   ├── plot_experiment_charts.py               # 6 张实测数据高清中文可视化图表绘制脚本（图 6 直接读取 results/ JSON）
│   └── mp4_to_gif.py                           # 仿真录屏 MP4 转轻量化 README 展示 GIF 工具
├── results/
│   ├── aloha_official_transfer_cube.json       # 任务 C st0 与 st1 完整汇总 JSON（含 Wilson CI、阶段分布与 Fisher/McNemar 检验）
│   ├── aloha_official_transfer_cube_st0/       # st0（discrete_state_input=False）3 个里程碑逐局评测结果
│   ├── aloha_official_transfer_cube_st1/       # st1（discrete_state_input=True）4 个里程碑逐局评测结果与训练清单
│   └── aloha_baseline_act/                     # 任务 A ACT 基线 50 局适配器验证原始 JSON 与报告
├── docs/
│   ├── experiment_report.md                    # 完整实验报告、15 个排错复盘与面试问答
│   ├── beginner_deep_dive_guide.md             # 零基础全链路保姆级图文详解手册（含 7 个 STAR 排错故事与口播稿）
│   ├── pi05_computation_walkthrough.md         # π0.5 前向与流匹配计算拆解笔记
│   ├── pi05_model_and_experiment.md            # π0.5 模型结构与实验对照笔记
│   ├── pi05_reading_followup.md                # 源码与论文精读延伸笔记
│   └── figures/                                # 6 张高清实测可视化图表与 4 个闭环实录 GIF
├── test/
│   └── check_norm_stats.py                     # 归一化统计离线核查脚本
└── tests/
    ├── test_lora_ablation.py                   # 方向 A 参数冻结与超参单元测试
    ├── test_lora_merge_and_eval.py             # 方向 B LoRA 合并数值等价性与评测统计单测
    ├── test_custom_embodiment.py               # 方向 D 跨本体往返变换与质检单测
    └── test_official_aloha_recipe.py           # 官方 ALOHA 配方、discrete_state_input 开关、清单校验与导出/测速单测
```

---

## 快速复现指南

### 1. 本地离线验证（无需 GPU / 无需下载模型）
```bash
python tests/test_lora_ablation.py
python tests/test_lora_merge_and_eval.py
python tests/test_custom_embodiment.py
python tests/test_official_aloha_recipe.py

# 查看 4 种消融模式的可训练参数对比表
python inspect_params.py --freeze-vision

# 检查官方 ALOHA 配方 + 开启离散状态输入的 dry-run 配置与冻结掩码
python run_train.py --embodiment aloha_sim_transfer_cube --lora-mode both --freeze-vision \
  --discrete-state-input --batch-size 8 --num-train-steps 10000 --dry-run

# 从仓库 JSON 重新生成全部 6 张图表
python scripts/plot_experiment_charts.py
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

# 3) 官方 ALOHA TransferCube 配方对齐重训与状态输入对照（DISCRETE_STATE_INPUT=0 或 1）
TASK_MODE=transfer_cube BATCH_SIZE=8 NUM_STEPS=10000 DISCRETE_STATE_INPUT=1 \
  bash scripts/run_colab_aloha_official_recipe.sh

# 4) 可选：将评测录屏 MP4 转为 README 展示 GIF
python scripts/mp4_to_gif.py --input path/to/rollout_success.mp4 --output docs/figures/demo.gif
```
