# π0.5 模型结构与我的实验结构

## 图一　一次速度预测怎样穿过整个动作专家？

沿用 Codex「π0 / π0.5 代码带读与每日学习」里的例子，B 是批大小，H 是动作位置数。聊天用 H=20 演示广播，本项目 ALOHA 实验取 H=10。两者的每个动作 token 都有 1024 维隐藏特征。先沿实线看动作，再跟随时间条件和缓存的箭头读第二遍。

```mermaid
flowchart TD
    img["三路图像槽 → SigLIP → 每槽 256 个视觉 token"] --> pre
    txt["任务文本 → tokenizer → 词嵌入"] --> pre
    pre["图文拼接 → Gemma-2B 前缀<br/>有效 token 双向注意；缺失视角和填充位用 mask 屏蔽"] --> cache["每层缓存前缀 K/V<br/>一次新观测计算一次"]
    xt["当前带噪动作 x_t [B,H,32]"] --> proj["action_in_proj：32 → 1024"]
    time["噪声时间 t [B]"] --> cond["多频率正余弦编码 → 时间 MLP<br/>cond [B,1024]，本轮各层共享"]
    subgraph block["动作专家的一个 Transformer 层 · 展开后按此结构堆叠 18 层"]
        h["输入隐藏特征 h [B,H,1024]"] --> n1["① Attention 前 adaRMSNorm<br/>RMS 归一化后用 scale 和 shift 调制"]
        n1 --> q["动作 Q：8 头 × 256 维<br/>动作 K/V：1 头 × 256 维"]
        q --> att["Q、K 加 RoPE；按 mask 对 QK 分数做 softmax<br/>每个动作位置读取前缀及所有动作位置的 V"]
        att --> out["8 个头汇合为 [B,H,2048]<br/>o_proj 投回 [B,H,1024]"]
        out --> r1["第一次残差更新<br/>h₁ = h + gate_attn × 注意力输出"]
        h --> r1
        r1 --> n2["② MLP 前 adaRMSNorm<br/>用本分支自己的参数生成 scale、shift、gate_mlp"]
        n2 --> mlp["每个 token 单独做前馈计算<br/>两路 1024 → 4096，GELU 门控相乘，再 4096 → 1024"]
        mlp --> r2["第二次残差更新<br/>h₂ = h₁ + gate_mlp × MLP输出"]
        r1 --> r2
    end
    proj --> h
    cond --> n1
    cond --> n2
    cache --> att
    r2 --> last["逐层传递 h₂；第 18 层结束后做最终条件归一化"]
    cond --> last
    last --> v["action_out_proj：1024 → 32<br/>本轮唯一的速度预测 v_t [B,H,32]"]
    v --> euler["欧拉更新 x ← x + dt × v_t；t ← t + dt"]
    euler --> loop["若还有去噪步，用新 x 和 t 再运行完整动作专家<br/>复用同一观测的前缀 K/V；结束后还原动作"]
```

**你问的“哪里用了两次”在 ① 和 ②。** 同一个 cond 分别进入两个有独立参数的归一化模块。每处生成的 gate 形状是 [B,1,1024]，能沿 H 广播。注意力汇合后的 2048 维必须先投回 1024 维才能加残差。MLP 内部的 4096 维门控属于前馈计算，与残差上的时间 gate 各有自己的作用。

**你问的“每层是否都输出速度”看两条出口。** 单层出口是 h₂，供下一层加工。全部 18 层跑完，最终归一化和动作输出投影才给出 v_t。比如做 5 步欧拉积分，一次查询会得到 5 个依次用于更新的速度预测，每个都覆盖 H 个动作位置。

**状态走哪条线取决于配置。** 带读里的通用 π0.5 可以把离散化状态写进 prompt。本项目继承的 `pi05_libero` 设置 `discrete_state_input=False`；ALOHA 的关节状态仍用于转换和还原相对动作。[模型前向与采样](../../openpi/src/openpi/models/pi0.py) · [Transformer 层](../../openpi/src/openpi/models/gemma.py) · [实验的基础配置](../../openpi/src/openpi/training/config.py)

## 图二　我训练了什么，拿哪份权重做了哪种评测？

```mermaid
flowchart TD
    base["官方 pi05_base"] --> train
    data["ALOHA 人类双臂插孔示范<br/>顶视图、指令、14 维状态与动作"] --> adapt["映射相机、12 个关节转相对目标、夹爪保留绝对值<br/>按分位数归一化，动作块补到 10 × 32"]
    adapt --> train["单卡 L4 · 冻结 SigLIP，保留动作与时间投影头"]
    train --> short["短训消融：batch 4，每组 100 步<br/>both / action_expert_only / vlm_only"]
    short --> fit["比较训练拟合与总耗时<br/>第 80 步 loss：0.0377 / 0.0419 / 0.0397"]
    short --> merge["取短训 both 权重<br/>保留原 JAX LoRA，另做合并并导出"]
    merge --> bench["4 种后端配置 × 4 种去噪步数<br/>同为 10 步：PyTorch Eager 480 ms → 编译版 172 ms"]
    train --> long["独立的 both 长训实验<br/>先训练 1200 步，再续训至 5000 步"]
    short --> aloha["ALOHA 自训权重闭环：插孔"]
    long --> aloha
    aloha --> scale["固定 R=5，比 100 / 1200 / 3000 / 5000 步<br/>各 15 局，平均最高奖励 0 / 0.067 / 0.133 / 0.267"]
    aloha --> replan["固定 step 4999，比 R=2 / 5 / 10<br/>平均最高奖励 0.133 / 0.267 / 0"]
    base --> lib["独立 LIBERO-Spatial 基准<br/>10 个任务 × 5 个初始状态，每组 50 局"]
    official["官方任务权重 pi05_libero"] --> lib
    lib --> sr["底座 10 步：0/50<br/>任务权重 10 / 5 / 3 步：50/50、48/50、50/50"]
```

**读实验图时，先选一个你要回答的问题。** 要讲系统优化，沿短训权重走到后端测速，同权重比较单次查询延迟。要讲自己训练出的能力，沿长训走到 ALOHA；5,000 步且 R=5 的 15 局中有三局获得阶段奖励，完整插入为 0/15。要讲降低去噪步数后的任务成功率，走右侧的官方 LIBERO 权重分支。ALOHA 的两组比较共用 step 4999、R=5 的一组，合计 90 局；LIBERO 四组合计 200 局。[训练与测速脚本](../scripts/run_colab_experiments.sh) · [双仿真入口](../scripts/run_colab_sim_and_longtrain.sh) · [历史实验数据表](experiment_report.md)
