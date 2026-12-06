# LIBERO 闭环评测报告：official_transfer_cube_both_bs8_s10000_h50_fv_st1_s7500_n50_rp10_ns10

- **任务套件**：`gym_aloha/AlohaTransferCube-v0`
- **重规划步数 (`replan_steps`)**：`10`
- **去噪步数 (`num_steps`)**：`10`
- **总成功率**：**10.00%** (5/50)
- **策略查询频率**：4.16 Hz | **等效控制频率**：**41.60 Hz**
- **端到端推理延迟 (Client)**：mean=240.40 ms, p50=240.30 ms, p95=242.56 ms
- **模型前向耗时 (Server)**：mean=222.92 ms, p50=222.91 ms, p95=224.37 ms

## 逐任务成功率
| Task ID | 任务描述 | 成功/总次数 | 成功率 | 平均步数 |
| ---: | --- | ---: | ---: | ---: |
| 0 | gym_aloha/AlohaTransferCube-v0 (Transfer cube) | 5/50 | 10.0% | 297.0 |

## 失败案例清单（共 45 条，前 20 条）
- Task 0 Ep 0 (gym_aloha/AlohaTransferCube-v0 (Transfer cube)): steps=300 | video=`/content/drive/MyDrive/pi05_project/eval_outputs/aloha_official_transfer_cube/official_transfer_cube_both_bs8_s10000_h50_fv_st1_s7500_n50_rp10_ns10/videos/aloha_ep00_fail_r1.mp4`
- Task 0 Ep 1 (gym_aloha/AlohaTransferCube-v0 (Transfer cube)): steps=300 | video=`/content/drive/MyDrive/pi05_project/eval_outputs/aloha_official_transfer_cube/official_transfer_cube_both_bs8_s10000_h50_fv_st1_s7500_n50_rp10_ns10/videos/aloha_ep01_fail_r2.mp4`
- Task 0 Ep 2 (gym_aloha/AlohaTransferCube-v0 (Transfer cube)): steps=300 | video=`/content/drive/MyDrive/pi05_project/eval_outputs/aloha_official_transfer_cube/official_transfer_cube_both_bs8_s10000_h50_fv_st1_s7500_n50_rp10_ns10/videos/aloha_ep02_fail_r0.mp4`
- Task 0 Ep 3 (gym_aloha/AlohaTransferCube-v0 (Transfer cube)): steps=300
- Task 0 Ep 4 (gym_aloha/AlohaTransferCube-v0 (Transfer cube)): steps=300
- Task 0 Ep 5 (gym_aloha/AlohaTransferCube-v0 (Transfer cube)): steps=300
- Task 0 Ep 6 (gym_aloha/AlohaTransferCube-v0 (Transfer cube)): steps=300 | video=`/content/drive/MyDrive/pi05_project/eval_outputs/aloha_official_transfer_cube/official_transfer_cube_both_bs8_s10000_h50_fv_st1_s7500_n50_rp10_ns10/videos/aloha_ep06_fail_r2.mp4`
- Task 0 Ep 7 (gym_aloha/AlohaTransferCube-v0 (Transfer cube)): steps=300
- Task 0 Ep 9 (gym_aloha/AlohaTransferCube-v0 (Transfer cube)): steps=300
- Task 0 Ep 10 (gym_aloha/AlohaTransferCube-v0 (Transfer cube)): steps=300 | video=`/content/drive/MyDrive/pi05_project/eval_outputs/aloha_official_transfer_cube/official_transfer_cube_both_bs8_s10000_h50_fv_st1_s7500_n50_rp10_ns10/videos/aloha_ep10_fail_r2.mp4`
- Task 0 Ep 11 (gym_aloha/AlohaTransferCube-v0 (Transfer cube)): steps=300
- Task 0 Ep 12 (gym_aloha/AlohaTransferCube-v0 (Transfer cube)): steps=300
- Task 0 Ep 13 (gym_aloha/AlohaTransferCube-v0 (Transfer cube)): steps=300 | video=`/content/drive/MyDrive/pi05_project/eval_outputs/aloha_official_transfer_cube/official_transfer_cube_both_bs8_s10000_h50_fv_st1_s7500_n50_rp10_ns10/videos/aloha_ep13_fail_r2.mp4`
- Task 0 Ep 15 (gym_aloha/AlohaTransferCube-v0 (Transfer cube)): steps=300 | video=`/content/drive/MyDrive/pi05_project/eval_outputs/aloha_official_transfer_cube/official_transfer_cube_both_bs8_s10000_h50_fv_st1_s7500_n50_rp10_ns10/videos/aloha_ep15_fail_r1.mp4`
- Task 0 Ep 16 (gym_aloha/AlohaTransferCube-v0 (Transfer cube)): steps=300
- Task 0 Ep 17 (gym_aloha/AlohaTransferCube-v0 (Transfer cube)): steps=300
- Task 0 Ep 19 (gym_aloha/AlohaTransferCube-v0 (Transfer cube)): steps=300
- Task 0 Ep 20 (gym_aloha/AlohaTransferCube-v0 (Transfer cube)): steps=300 | video=`/content/drive/MyDrive/pi05_project/eval_outputs/aloha_official_transfer_cube/official_transfer_cube_both_bs8_s10000_h50_fv_st1_s7500_n50_rp10_ns10/videos/aloha_ep20_fail_r1.mp4`
- Task 0 Ep 21 (gym_aloha/AlohaTransferCube-v0 (Transfer cube)): steps=300 | video=`/content/drive/MyDrive/pi05_project/eval_outputs/aloha_official_transfer_cube/official_transfer_cube_both_bs8_s10000_h50_fv_st1_s7500_n50_rp10_ns10/videos/aloha_ep21_fail_r2.mp4`
- Task 0 Ep 22 (gym_aloha/AlohaTransferCube-v0 (Transfer cube)): steps=300 | video=`/content/drive/MyDrive/pi05_project/eval_outputs/aloha_official_transfer_cube/official_transfer_cube_both_bs8_s10000_h50_fv_st1_s7500_n50_rp10_ns10/videos/aloha_ep22_fail_r1.mp4`

- **95% Wilson 置信区间**：`[4.35%, 21.36%]`（观测格式：`aloha_official`）
- **平均最高阶段奖励 (`mean_max_reward`, 满分 4.0)**：**0.940**
- **阶段奖励分布 (`0/1/2/3/4`)**：`{'0': 28, '1': 7, '2': 10, '3': 0, '4': 5}`
- **各轮最高奖励**：`[1.0, 2.0, 0.0, 0.0, 0.0, 0.0, 2.0, 0.0, 4.0, 0.0, 2.0, 0.0, 0.0, 2.0, 4.0, 1.0, 0.0, 0.0, 4.0, 0.0, 1.0, 2.0, 1.0, 0.0, 2.0, 0.0, 0.0, 1.0, 1.0, 0.0, 4.0, 0.0, 2.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 2.0, 0.0, 2.0, 0.0, 4.0, 0.0, 0.0, 0.0, 0.0, 2.0, 0.0]`
