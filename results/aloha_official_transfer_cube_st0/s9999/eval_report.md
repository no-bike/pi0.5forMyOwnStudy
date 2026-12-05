# LIBERO 闭环评测报告：official_transfer_cube_both_bs8_s10000_h50_fv_s9999_n50_rp10_ns10

- **任务套件**：`gym_aloha/AlohaTransferCube-v0`
- **重规划步数 (`replan_steps`)**：`10`
- **去噪步数 (`num_steps`)**：`10`
- **总成功率**：**6.00%** (3/50)
- **策略查询频率**：4.21 Hz | **等效控制频率**：**42.06 Hz**
- **端到端推理延迟 (Client)**：mean=237.74 ms, p50=237.63 ms, p95=239.64 ms
- **模型前向耗时 (Server)**：mean=220.34 ms, p50=220.39 ms, p95=221.65 ms

## 逐任务成功率
| Task ID | 任务描述 | 成功/总次数 | 成功率 | 平均步数 |
| ---: | --- | ---: | ---: | ---: |
| 0 | gym_aloha/AlohaTransferCube-v0 (Transfer cube) | 3/50 | 6.0% | 298.6 |

## 失败案例清单（共 47 条，前 20 条）
- Task 0 Ep 0 (gym_aloha/AlohaTransferCube-v0 (Transfer cube)): steps=300 | video=`/content/drive/MyDrive/pi05_project/eval_outputs/aloha_official_transfer_cube/official_transfer_cube_both_bs8_s10000_h50_fv_s9999_n50_rp10_ns10/videos/aloha_ep00_fail_r2.mp4`
- Task 0 Ep 1 (gym_aloha/AlohaTransferCube-v0 (Transfer cube)): steps=300 | video=`/content/drive/MyDrive/pi05_project/eval_outputs/aloha_official_transfer_cube/official_transfer_cube_both_bs8_s10000_h50_fv_s9999_n50_rp10_ns10/videos/aloha_ep01_fail_r2.mp4`
- Task 0 Ep 2 (gym_aloha/AlohaTransferCube-v0 (Transfer cube)): steps=300 | video=`/content/drive/MyDrive/pi05_project/eval_outputs/aloha_official_transfer_cube/official_transfer_cube_both_bs8_s10000_h50_fv_s9999_n50_rp10_ns10/videos/aloha_ep02_fail_r2.mp4`
- Task 0 Ep 3 (gym_aloha/AlohaTransferCube-v0 (Transfer cube)): steps=300 | video=`/content/drive/MyDrive/pi05_project/eval_outputs/aloha_official_transfer_cube/official_transfer_cube_both_bs8_s10000_h50_fv_s9999_n50_rp10_ns10/videos/aloha_ep03_fail_r2.mp4`
- Task 0 Ep 5 (gym_aloha/AlohaTransferCube-v0 (Transfer cube)): steps=300 | video=`/content/drive/MyDrive/pi05_project/eval_outputs/aloha_official_transfer_cube/official_transfer_cube_both_bs8_s10000_h50_fv_s9999_n50_rp10_ns10/videos/aloha_ep05_fail_r2.mp4`
- Task 0 Ep 6 (gym_aloha/AlohaTransferCube-v0 (Transfer cube)): steps=300 | video=`/content/drive/MyDrive/pi05_project/eval_outputs/aloha_official_transfer_cube/official_transfer_cube_both_bs8_s10000_h50_fv_s9999_n50_rp10_ns10/videos/aloha_ep06_fail_r2.mp4`
- Task 0 Ep 7 (gym_aloha/AlohaTransferCube-v0 (Transfer cube)): steps=300
- Task 0 Ep 8 (gym_aloha/AlohaTransferCube-v0 (Transfer cube)): steps=300 | video=`/content/drive/MyDrive/pi05_project/eval_outputs/aloha_official_transfer_cube/official_transfer_cube_both_bs8_s10000_h50_fv_s9999_n50_rp10_ns10/videos/aloha_ep08_fail_r2.mp4`
- Task 0 Ep 9 (gym_aloha/AlohaTransferCube-v0 (Transfer cube)): steps=300 | video=`/content/drive/MyDrive/pi05_project/eval_outputs/aloha_official_transfer_cube/official_transfer_cube_both_bs8_s10000_h50_fv_s9999_n50_rp10_ns10/videos/aloha_ep09_fail_r1.mp4`
- Task 0 Ep 10 (gym_aloha/AlohaTransferCube-v0 (Transfer cube)): steps=300 | video=`/content/drive/MyDrive/pi05_project/eval_outputs/aloha_official_transfer_cube/official_transfer_cube_both_bs8_s10000_h50_fv_s9999_n50_rp10_ns10/videos/aloha_ep10_fail_r2.mp4`
- Task 0 Ep 11 (gym_aloha/AlohaTransferCube-v0 (Transfer cube)): steps=300
- Task 0 Ep 12 (gym_aloha/AlohaTransferCube-v0 (Transfer cube)): steps=300 | video=`/content/drive/MyDrive/pi05_project/eval_outputs/aloha_official_transfer_cube/official_transfer_cube_both_bs8_s10000_h50_fv_s9999_n50_rp10_ns10/videos/aloha_ep12_fail_r1.mp4`
- Task 0 Ep 13 (gym_aloha/AlohaTransferCube-v0 (Transfer cube)): steps=300 | video=`/content/drive/MyDrive/pi05_project/eval_outputs/aloha_official_transfer_cube/official_transfer_cube_both_bs8_s10000_h50_fv_s9999_n50_rp10_ns10/videos/aloha_ep13_fail_r2.mp4`
- Task 0 Ep 14 (gym_aloha/AlohaTransferCube-v0 (Transfer cube)): steps=300 | video=`/content/drive/MyDrive/pi05_project/eval_outputs/aloha_official_transfer_cube/official_transfer_cube_both_bs8_s10000_h50_fv_s9999_n50_rp10_ns10/videos/aloha_ep14_fail_r2.mp4`
- Task 0 Ep 16 (gym_aloha/AlohaTransferCube-v0 (Transfer cube)): steps=300
- Task 0 Ep 17 (gym_aloha/AlohaTransferCube-v0 (Transfer cube)): steps=300 | video=`/content/drive/MyDrive/pi05_project/eval_outputs/aloha_official_transfer_cube/official_transfer_cube_both_bs8_s10000_h50_fv_s9999_n50_rp10_ns10/videos/aloha_ep17_fail_r2.mp4`
- Task 0 Ep 18 (gym_aloha/AlohaTransferCube-v0 (Transfer cube)): steps=300 | video=`/content/drive/MyDrive/pi05_project/eval_outputs/aloha_official_transfer_cube/official_transfer_cube_both_bs8_s10000_h50_fv_s9999_n50_rp10_ns10/videos/aloha_ep18_fail_r2.mp4`
- Task 0 Ep 19 (gym_aloha/AlohaTransferCube-v0 (Transfer cube)): steps=300 | video=`/content/drive/MyDrive/pi05_project/eval_outputs/aloha_official_transfer_cube/official_transfer_cube_both_bs8_s10000_h50_fv_s9999_n50_rp10_ns10/videos/aloha_ep19_fail_r2.mp4`
- Task 0 Ep 20 (gym_aloha/AlohaTransferCube-v0 (Transfer cube)): steps=300 | video=`/content/drive/MyDrive/pi05_project/eval_outputs/aloha_official_transfer_cube/official_transfer_cube_both_bs8_s10000_h50_fv_s9999_n50_rp10_ns10/videos/aloha_ep20_fail_r2.mp4`
- Task 0 Ep 21 (gym_aloha/AlohaTransferCube-v0 (Transfer cube)): steps=300

- **95% Wilson 置信区间**：`[2.06%, 16.22%]`（观测格式：`aloha_official`）
- **平均最高阶段奖励 (`mean_max_reward`, 满分 4.0)**：**1.620**
- **阶段奖励分布 (`0/1/2/3/4`)**：`{'0': 9, '1': 7, '2': 31, '3': 0, '4': 3}`
- **各轮最高奖励**：`[2.0, 2.0, 2.0, 2.0, 4.0, 2.0, 2.0, 0.0, 2.0, 1.0, 2.0, 0.0, 1.0, 2.0, 2.0, 4.0, 0.0, 2.0, 2.0, 2.0, 2.0, 0.0, 0.0, 2.0, 2.0, 2.0, 2.0, 2.0, 0.0, 2.0, 2.0, 2.0, 1.0, 2.0, 0.0, 1.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 1.0, 4.0, 1.0, 2.0, 0.0, 1.0, 0.0]`
