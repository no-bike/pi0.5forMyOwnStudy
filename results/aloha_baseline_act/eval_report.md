# LIBERO 闭环评测报告：act_baseline_aloha_transfer_cube_n50

- **任务套件**：`gym_aloha/AlohaTransferCube-v0`
- **重规划步数 (`replan_steps`)**：`100`
- **去噪步数 (`num_steps`)**：`None`
- **总成功率**：**74.00%** (37/50)
- **策略查询频率**：14.12 Hz | **等效控制频率**：**1412.46 Hz**
- **端到端推理延迟 (Client)**：mean=70.80 ms, p50=70.51 ms, p95=72.90 ms

## 逐任务成功率
| Task ID | 任务描述 | 成功/总次数 | 成功率 | 平均步数 |
| ---: | --- | ---: | ---: | ---: |
| 0 | gym_aloha/AlohaTransferCube-v0 (Transfer cube) | 37/50 | 74.0% | 281.7 |

## 失败案例清单（共 13 条，前 20 条）
- Task 0 Ep 0 (gym_aloha/AlohaTransferCube-v0 (Transfer cube)): steps=300
- Task 0 Ep 1 (gym_aloha/AlohaTransferCube-v0 (Transfer cube)): steps=300
- Task 0 Ep 4 (gym_aloha/AlohaTransferCube-v0 (Transfer cube)): steps=300
- Task 0 Ep 8 (gym_aloha/AlohaTransferCube-v0 (Transfer cube)): steps=300
- Task 0 Ep 11 (gym_aloha/AlohaTransferCube-v0 (Transfer cube)): steps=300
- Task 0 Ep 15 (gym_aloha/AlohaTransferCube-v0 (Transfer cube)): steps=300
- Task 0 Ep 28 (gym_aloha/AlohaTransferCube-v0 (Transfer cube)): steps=300
- Task 0 Ep 29 (gym_aloha/AlohaTransferCube-v0 (Transfer cube)): steps=300
- Task 0 Ep 34 (gym_aloha/AlohaTransferCube-v0 (Transfer cube)): steps=300
- Task 0 Ep 36 (gym_aloha/AlohaTransferCube-v0 (Transfer cube)): steps=300
- Task 0 Ep 42 (gym_aloha/AlohaTransferCube-v0 (Transfer cube)): steps=300
- Task 0 Ep 44 (gym_aloha/AlohaTransferCube-v0 (Transfer cube)): steps=300
- Task 0 Ep 47 (gym_aloha/AlohaTransferCube-v0 (Transfer cube)): steps=300

- **95% Wilson 置信区间**：`[60.45%, 84.13%]`（观测格式：`aloha_official`）
- **平均最高阶段奖励 (`mean_max_reward`, 满分 4.0)**：**3.400**
- **阶段奖励分布 (`0/1/2/3/4`)**：`{'0': 0, '1': 4, '2': 9, '3': 0, '4': 37}`
- **各轮最高奖励**：`[2.0, 2.0, 4.0, 4.0, 2.0, 4.0, 4.0, 4.0, 2.0, 4.0, 4.0, 2.0, 4.0, 4.0, 4.0, 1.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0, 2.0, 1.0, 4.0, 4.0, 4.0, 4.0, 1.0, 4.0, 2.0, 4.0, 4.0, 4.0, 4.0, 4.0, 2.0, 4.0, 1.0, 4.0, 4.0, 2.0, 4.0, 4.0]`
