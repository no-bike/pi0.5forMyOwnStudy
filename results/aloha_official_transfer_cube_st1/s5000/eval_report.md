# LIBERO 闭环评测报告：official_transfer_cube_both_bs8_s10000_h50_fv_st1_s5000_n50_rp10_ns10

- **任务套件**：`gym_aloha/AlohaTransferCube-v0`
- **重规划步数 (`replan_steps`)**：`10`
- **去噪步数 (`num_steps`)**：`10`
- **总成功率**：**0.00%** (0/50)
- **策略查询频率**：4.16 Hz | **等效控制频率**：**41.63 Hz**
- **端到端推理延迟 (Client)**：mean=240.18 ms, p50=240.06 ms, p95=242.35 ms
- **模型前向耗时 (Server)**：mean=222.82 ms, p50=222.76 ms, p95=224.37 ms

## 逐任务成功率
| Task ID | 任务描述 | 成功/总次数 | 成功率 | 平均步数 |
| ---: | --- | ---: | ---: | ---: |
| 0 | gym_aloha/AlohaTransferCube-v0 (Transfer cube) | 0/50 | 0.0% | 300.0 |

## 失败案例清单（共 50 条，前 20 条）
- Task 0 Ep 0 (gym_aloha/AlohaTransferCube-v0 (Transfer cube)): steps=300 | video=`/content/drive/MyDrive/pi05_project/eval_outputs/aloha_official_transfer_cube/official_transfer_cube_both_bs8_s10000_h50_fv_st1_s5000_n50_rp10_ns10/videos/aloha_ep00_fail_r0.mp4`
- Task 0 Ep 1 (gym_aloha/AlohaTransferCube-v0 (Transfer cube)): steps=300 | video=`/content/drive/MyDrive/pi05_project/eval_outputs/aloha_official_transfer_cube/official_transfer_cube_both_bs8_s10000_h50_fv_st1_s5000_n50_rp10_ns10/videos/aloha_ep01_fail_r0.mp4`
- Task 0 Ep 2 (gym_aloha/AlohaTransferCube-v0 (Transfer cube)): steps=300 | video=`/content/drive/MyDrive/pi05_project/eval_outputs/aloha_official_transfer_cube/official_transfer_cube_both_bs8_s10000_h50_fv_st1_s5000_n50_rp10_ns10/videos/aloha_ep02_fail_r0.mp4`
- Task 0 Ep 3 (gym_aloha/AlohaTransferCube-v0 (Transfer cube)): steps=300
- Task 0 Ep 4 (gym_aloha/AlohaTransferCube-v0 (Transfer cube)): steps=300
- Task 0 Ep 5 (gym_aloha/AlohaTransferCube-v0 (Transfer cube)): steps=300
- Task 0 Ep 6 (gym_aloha/AlohaTransferCube-v0 (Transfer cube)): steps=300
- Task 0 Ep 7 (gym_aloha/AlohaTransferCube-v0 (Transfer cube)): steps=300
- Task 0 Ep 8 (gym_aloha/AlohaTransferCube-v0 (Transfer cube)): steps=300
- Task 0 Ep 9 (gym_aloha/AlohaTransferCube-v0 (Transfer cube)): steps=300
- Task 0 Ep 10 (gym_aloha/AlohaTransferCube-v0 (Transfer cube)): steps=300 | video=`/content/drive/MyDrive/pi05_project/eval_outputs/aloha_official_transfer_cube/official_transfer_cube_both_bs8_s10000_h50_fv_st1_s5000_n50_rp10_ns10/videos/aloha_ep10_fail_r2.mp4`
- Task 0 Ep 11 (gym_aloha/AlohaTransferCube-v0 (Transfer cube)): steps=300
- Task 0 Ep 12 (gym_aloha/AlohaTransferCube-v0 (Transfer cube)): steps=300 | video=`/content/drive/MyDrive/pi05_project/eval_outputs/aloha_official_transfer_cube/official_transfer_cube_both_bs8_s10000_h50_fv_st1_s5000_n50_rp10_ns10/videos/aloha_ep12_fail_r1.mp4`
- Task 0 Ep 13 (gym_aloha/AlohaTransferCube-v0 (Transfer cube)): steps=300
- Task 0 Ep 14 (gym_aloha/AlohaTransferCube-v0 (Transfer cube)): steps=300
- Task 0 Ep 15 (gym_aloha/AlohaTransferCube-v0 (Transfer cube)): steps=300 | video=`/content/drive/MyDrive/pi05_project/eval_outputs/aloha_official_transfer_cube/official_transfer_cube_both_bs8_s10000_h50_fv_st1_s5000_n50_rp10_ns10/videos/aloha_ep15_fail_r1.mp4`
- Task 0 Ep 16 (gym_aloha/AlohaTransferCube-v0 (Transfer cube)): steps=300 | video=`/content/drive/MyDrive/pi05_project/eval_outputs/aloha_official_transfer_cube/official_transfer_cube_both_bs8_s10000_h50_fv_st1_s5000_n50_rp10_ns10/videos/aloha_ep16_fail_r2.mp4`
- Task 0 Ep 17 (gym_aloha/AlohaTransferCube-v0 (Transfer cube)): steps=300
- Task 0 Ep 18 (gym_aloha/AlohaTransferCube-v0 (Transfer cube)): steps=300 | video=`/content/drive/MyDrive/pi05_project/eval_outputs/aloha_official_transfer_cube/official_transfer_cube_both_bs8_s10000_h50_fv_st1_s5000_n50_rp10_ns10/videos/aloha_ep18_fail_r2.mp4`
- Task 0 Ep 19 (gym_aloha/AlohaTransferCube-v0 (Transfer cube)): steps=300

- **95% Wilson 置信区间**：`[0.00%, 7.13%]`（观测格式：`aloha_official`）
- **平均最高阶段奖励 (`mean_max_reward`, 满分 4.0)**：**0.200**
- **阶段奖励分布 (`0/1/2/3/4`)**：`{'0': 44, '1': 2, '2': 4, '3': 0, '4': 0}`
- **各轮最高奖励**：`[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.0, 0.0, 1.0, 0.0, 0.0, 1.0, 2.0, 0.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]`
