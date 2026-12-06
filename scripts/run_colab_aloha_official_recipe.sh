#!/usr/bin/env bash
# Colab A100 / L4 一键脚本：官方 pi0_aloha_sim 数据配方对齐 + π0.5 LoRA 重训 + 50 局严谨闭环评测
#
# 与旧实验（增量动作、无 adapt_to_pi、action_horizon=10、仅 1 epoch）的 4 项严格对齐：
#   1. 绝对关节动作（use_delta_joint_actions=False）+ adapt_to_pi=True 关节/夹爪空间映射
#   2. action_horizon=50、闭环 replan_steps=10、max_steps=300（gym-aloha 0.1.0–0.1.5 注册上限）
#   3. 基于新配方重算 norm_stats.json（与旧目录物理隔离，零污染）
#   4. 多 epoch 训练（A100 40GB: bs=16 x 10,000 = 8 epochs；A100 80GB: bs=32 x 10,000 = 16 epochs）
#      + 每个里程碑 checkpoint 跑 50 局闭环评测（输出成功率、95% Wilson CI 与 0~4 阶段奖励分布）
#
# 可选环境变量：
#   TASK_MODE=transfer_cube (默认，强烈推荐首攻) 或 insertion
#   BATCH_SIZE=16  NUM_STEPS=10000  EVAL_EPISODES=50  DENOISE_STEPS=10  REPLAN_STEPS=10
#   SKIP_TRAIN=1 (跳过训练直接评已有 checkpoint)  RESUME=1 (从 Drive 断点续训)

set -euo pipefail

PROJECT_DIR="/content/work/pi0.5forMyOwnStudy"
DRIVE_ROOT="${DRIVE_ROOT:-/content/drive/MyDrive/pi05_project}"
if mountpoint -q /content/drive 2>/dev/null && [[ -d "/content/drive/MyDrive" ]]; then
  OUT_ROOT="${DRIVE_ROOT}"
elif [[ "${ALLOW_LOCAL_OUTPUTS:-0}" == "1" ]]; then
  echo "[警告] Google Drive 未挂载，因显式设置 ALLOW_LOCAL_OUTPUTS=1，输出将写入本地临时盘 /content/pi05_local_outputs"
  OUT_ROOT="/content/pi05_local_outputs"
else
  echo "[错误] Google Drive 未挂载（mountpoint -q /content/drive 失败）！为防止权重丢失到虚拟机临时盘，已中止。请先挂载 Drive，或显式传 ALLOW_LOCAL_OUTPUTS=1。"
  exit 45
fi

TASK_MODE="${TASK_MODE:-transfer_cube}"
if [[ "${TASK_MODE}" == "transfer_cube" ]]; then
  EMBODIMENT="aloha_sim_transfer_cube"
  REPO_ID="lerobot/aloha_sim_transfer_cube_human"
  GYM_TASK="gym_aloha/AlohaTransferCube-v0"
  PROMPT="Transfer cube"
elif [[ "${TASK_MODE}" == "insertion" ]]; then
  EMBODIMENT="aloha_sim_insertion"
  REPO_ID="lerobot/aloha_sim_insertion_human"
  GYM_TASK="gym_aloha/AlohaInsertion-v0"
  PROMPT="Insert the peg into the socket"
else
  echo "不支持的 TASK_MODE=${TASK_MODE}，仅支持 transfer_cube 或 insertion"
  exit 2
fi

ASSETS_DIR="${OUT_ROOT}/assets"
CKPT_DIR="${OUT_ROOT}/checkpoints"
EVAL_DIR="${OUT_ROOT}/eval_outputs/aloha_official_${TASK_MODE}"
LOG_DIR="${OUT_ROOT}/experiment_logs/aloha_official_${TASK_MODE}"
mkdir -p "${ASSETS_DIR}" "${CKPT_DIR}" "${EVAL_DIR}" "${LOG_DIR}"

# 复用 Drive 中已缓存的 pi05_base 权重到本地 SSD（大幅节省启动时间）
if [[ -d "${DRIVE_ROOT}/openpi_cache" ]]; then
  export OPENPI_DATA_HOME="/content/openpi_cache"
  mkdir -p "${OPENPI_DATA_HOME}"
  echo "[缓存] 同步 openpi_cache 至本地 SSD..."
  cp -rn "${DRIVE_ROOT}/openpi_cache/." "${OPENPI_DATA_HOME}/" || true
fi

export XLA_PYTHON_CLIENT_MEM_FRACTION="${XLA_PYTHON_CLIENT_MEM_FRACTION:-0.9}"
export MUJOCO_GL="${MUJOCO_GL:-egl}"

# 确保 MuJoCo EGL 无头渲染 ICD 就绪（即使只装了 --with-aloha-sim 未装 LIBERO）
if [[ ! -f "/usr/share/glvnd/egl_vendor.d/10_nvidia.json" ]]; then
  apt-get update -qq && apt-get install -y -qq libegl1 libgles2-mesa-dev libglew-dev >/dev/null 2>&1 || true
  mkdir -p /usr/share/glvnd/egl_vendor.d
  echo '{"file_format_version" : "1.0.0", "ICD" : { "library_path" : "libEGL_nvidia.so.0" }}' \
    > /usr/share/glvnd/egl_vendor.d/10_nvidia.json
fi

PI05_PY="/content/pi05_venv/bin/python"
ALOHA_PY="/content/aloha_venv/bin/python"
if [[ ! -x "${ALOHA_PY}" ]]; then ALOHA_PY="${PI05_PY}"; fi

GPU_NAME="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n 1 | xargs)"
GPU_MEM_MB="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n 1 | xargs)"

if (( GPU_MEM_MB >= 70000 )); then
  BATCH_SIZE="${BATCH_SIZE:-32}"
  NUM_STEPS="${NUM_STEPS:-10000}"
elif (( GPU_MEM_MB >= 35000 )); then
  BATCH_SIZE="${BATCH_SIZE:-16}"
  NUM_STEPS="${NUM_STEPS:-10000}"
elif (( GPU_MEM_MB >= 22000 )); then
  BATCH_SIZE="${BATCH_SIZE:-4}"
  NUM_STEPS="${NUM_STEPS:-10000}"
else
  echo "GPU 显存不足以训练 π0.5 LoRA: ${GPU_MEM_MB} MiB < 22000 MiB（请连接 L4 或 A100）"
  exit 42
fi

SAVE_INTERVAL="${SAVE_INTERVAL:-2500}"
EVAL_EPISODES="${EVAL_EPISODES:-50}"
DENOISE_STEPS="${DENOISE_STEPS:-10}"
REPLAN_STEPS="${REPLAN_STEPS:-10}"
MAX_STEPS="${MAX_STEPS:-300}"
DISCRETE_STATE_INPUT="${DISCRETE_STATE_INPUT:-0}"
if [[ "${DISCRETE_STATE_INPUT}" == "1" ]]; then
  DEFAULT_EXP_NAME="official_${TASK_MODE}_both_bs${BATCH_SIZE}_s${NUM_STEPS}_h50_fv_st1"
else
  # st0 保持与 2026-12-05 历史 checkpoint 一致的默认实验名，便于直接重评
  DEFAULT_EXP_NAME="official_${TASK_MODE}_both_bs${BATCH_SIZE}_s${NUM_STEPS}_h50_fv"
fi
EXP_NAME="${EXP_NAME:-${DEFAULT_EXP_NAME}}"

echo "============================================================"
echo "官方配方对齐重训与 50 局闭环评测启动"
echo "  GPU: ${GPU_NAME} (${GPU_MEM_MB} MiB)"
echo "  任务: ${TASK_MODE} (${GYM_TASK} / ${REPO_ID})"
echo "  配置: embodiment=${EMBODIMENT}, bs=${BATCH_SIZE}, steps=${NUM_STEPS}, horizon=50, discrete_state_input=${DISCRETE_STATE_INPUT}"
echo "  评测: episodes=${EVAL_EPISODES}, replan=${REPLAN_STEPS}, denoise=${DENOISE_STEPS}, max_steps=${MAX_STEPS}"
echo "  实验名: ${EXP_NAME}"
echo "============================================================"

wait_for_port() {
  local port="$1"
  "${PI05_PY}" -c "
import socket, time, sys
for _ in range(240):
    try:
        with socket.create_connection(('127.0.0.1', ${port}), timeout=1):
            sys.exit(0)
    except OSError:
        time.sleep(2)
sys.exit(1)
"
}

run_with_gpu_monitor() {
  local tag="$1"
  shift
  local gpu_csv="${LOG_DIR}/gpu_${tag}.csv"
  local cmd_log="${LOG_DIR}/run_${tag}.log"
  nvidia-smi --query-gpu=timestamp,utilization.gpu,utilization.memory,memory.used,memory.total,power.draw,temperature.gpu \
    --format=csv -l 10 > "${gpu_csv}" 2>&1 &
  local mon_pid=$!
  set +e
  "$@" 2>&1 | tee "${cmd_log}"
  local rc=${PIPESTATUS[0]}
  set -e
  kill "${mon_pid}" 2>/dev/null || true
  wait "${mon_pid}" 2>/dev/null || true
  return "${rc}"
}

cd "${PROJECT_DIR}"

# ==============================================================================
# Stage 0: 评测环与官方配方数值自检（< 1 分钟，零训练前必做校验）
# ==============================================================================
echo "[Stage 0/3] 校验官方 AlohaInputs/Outputs 往返无损 & gym_aloha 专家动作跟踪一致性..."
"${PI05_PY}" eval_and_deploy/verify_aloha_eval_loop.py \
  --check-transforms \
  --embodiment "${EMBODIMENT}" | tee "${LOG_DIR}/verify_transforms.json"

# 使用 pi05_venv 导出第 0 局真实专家动作供纯 aloha_venv 无额外依赖回放校验
"${PI05_PY}" - <<PY
import numpy as np
from datasets import load_dataset
ds = load_dataset("${REPO_ID}", split="train", streaming=True)
acts, states = [], []
for row in ds:
    if int(row["episode_index"]) != 0:
        if acts:
            break
        continue
    acts.append(np.asarray(row["action"], dtype=np.float32))
    states.append(np.asarray(row["observation.state"], dtype=np.float32))
np.savez("/tmp/ep0_expert_${TASK_MODE}.npz", actions=np.stack(acts), states=np.stack(states))
print(f"已导出专家轨迹 episode 0: {len(acts)} 步, action_shape={acts[0].shape}")
PY

"${ALOHA_PY}" eval_and_deploy/verify_aloha_eval_loop.py \
  --check-sim-env \
  --task "${GYM_TASK}" \
  --replay-actions-npz "/tmp/ep0_expert_${TASK_MODE}.npz" \
  --output-json "${LOG_DIR}/verify_sim_env.json"

# ==============================================================================
# Stage 1: 基于官方对齐配方（绝对动作 + adapt_to_pi + horizon=50）重算 norm_stats
# ==============================================================================
NORM_PATH="${ASSETS_DIR}/pi05_${EMBODIMENT}/${REPO_ID}/norm_stats.json"
if [[ -f "${NORM_PATH}" && "${RECOMPUTE_NORM:-0}" != "1" ]]; then
  echo "[Stage 1/3] 复用已有官方对齐归一化统计: ${NORM_PATH}"
else
  echo "[Stage 1/3] 重算官方对齐配方 norm_stats.json (num_workers=4)..."
  "${PI05_PY}" compute_norm_stats.py \
    --embodiment "${EMBODIMENT}" \
    --batch-size 32 \
    --num-workers 4 \
    --assets-dir "${ASSETS_DIR}" 2>&1 | tee "${LOG_DIR}/compute_norm_stats.log"
fi

# ==============================================================================
# Stage 2: 官方配方对齐 π0.5 LoRA 训练（多 epoch + 里程碑落盘 Drive）
# ==============================================================================
if [[ "${SKIP_TRAIN:-0}" == "1" ]]; then
  echo "[Stage 2/3] SKIP_TRAIN=1，跳过训练直接评测已有 checkpoints: ${EXP_NAME}"
else
  TRAIN_ARGS=(
    run_train.py
    --exp-name "${EXP_NAME}"
    --embodiment "${EMBODIMENT}"
    --lora-mode both
    --freeze-vision
    --batch-size "${BATCH_SIZE}"
    --num-train-steps "${NUM_STEPS}"
    --peak-lr 1e-4
    --decay-lr 1e-5
    --log-interval 50
    --save-interval "${SAVE_INTERVAL}"
    --keep-period "${SAVE_INTERVAL}"
    --assets-dir "${ASSETS_DIR}"
    --checkpoint-dir "${CKPT_DIR}"
  )
  if [[ "${DISCRETE_STATE_INPUT}" == "1" ]]; then
    TRAIN_ARGS+=(--discrete-state-input)
  fi
  if [[ "${RESUME:-0}" == "1" ]]; then
    TRAIN_ARGS+=(--resume)
    echo "[Stage 2/3] 开启 --resume 从已有 checkpoint 续训: ${EXP_NAME}"
  else
    EXISTING_CKPT_DIR="${CKPT_DIR}/pi05_${EMBODIMENT}/${EXP_NAME}"
    if ls -d "${EXISTING_CKPT_DIR}/"[0-9]* >/dev/null 2>&1 && [[ "${FORCE_OVERWRITE:-0}" != "1" && "${ALLOW_OVERWRITE:-0}" != "1" ]]; then
      echo "[安全拦截] 检测到 ${EXISTING_CKPT_DIR} 已有训练好的权重，但未设置 RESUME=1！"
      echo "  为防止误删权重，已拒绝 --overwrite。如需续训请加 RESUME=1；如确需清空重训请显式加 FORCE_OVERWRITE=1。"
      exit 43
    fi
    TRAIN_ARGS+=(--overwrite)
    echo "[Stage 2/3] 启动全新官方对齐配方训练: ${EXP_NAME}"
  fi

  run_with_gpu_monitor "train_${EXP_NAME}" "${PI05_PY}" "${TRAIN_ARGS[@]}"
  sync
fi

# ==============================================================================
# Stage 3: 里程碑 checkpoint 50 局闭环评测（成功率 + 95% Wilson CI + 阶段奖励分布）
# ==============================================================================
echo "[Stage 3/3] 启动 50 局闭环评测 (episodes=${EVAL_EPISODES}, replan=${REPLAN_STEPS}, denoise=${DENOISE_STEPS})..."
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.80

EXP_CKPT_ROOT="${CKPT_DIR}/pi05_${EMBODIMENT}/${EXP_NAME}"
if [[ -n "${EVAL_STEPS:-}" ]]; then
  read -r -a STEP_LIST <<< "${EVAL_STEPS}"
else
  # 最多评测 4 个里程碑（如 2500 / 5000 / 7500 / 9999）形成完整对照学习曲线
  ALL_STEPS=($(ls -d "${EXP_CKPT_ROOT}/"[0-9]* 2>/dev/null | xargs -n1 basename | sort -n))
  if (( ${#ALL_STEPS[@]} <= 4 )); then
    STEP_LIST=("${ALL_STEPS[@]}")
  else
    MID1=$(( ${#ALL_STEPS[@]} / 3 ))
    MID2=$(( 2 * ${#ALL_STEPS[@]} / 3 ))
    STEP_LIST=("${ALL_STEPS[0]}" "${ALL_STEPS[$MID1]}" "${ALL_STEPS[$MID2]}" "${ALL_STEPS[$(( ${#ALL_STEPS[@]} - 1 ))]}")
  fi
fi

echo "待评测 checkpoint 步数列表: ${STEP_LIST[*]}"

for step in "${STEP_LIST[@]}"; do
  CKPT_PATH="${EXP_CKPT_ROOT}/${step}"
  if [[ ! -d "${CKPT_PATH}" ]]; then
    echo "[跳过] checkpoint 不存在: ${CKPT_PATH}"
    continue
  fi
  LABEL="${EXP_NAME}_s${step}_n${EVAL_EPISODES}_rp${REPLAN_STEPS}_ns${DENOISE_STEPS}"
  PORT=8015
  echo "--- 评测 checkpoint step=${step}: ${LABEL} ---"

  SRV_ARGS=(
    eval_and_deploy/serve_lora_policy.py
    --checkpoint-dir "${CKPT_PATH}"
    --lora-mode both
    --embodiment "${EMBODIMENT}"
    --num-steps "${DENOISE_STEPS}"
    --port "${PORT}"
  )
  if [[ "${DISCRETE_STATE_INPUT}" == "1" ]]; then
    SRV_ARGS+=(--discrete-state-input)
  fi

  "${PI05_PY}" "${SRV_ARGS[@]}" > "${LOG_DIR}/srv_${LABEL}.log" 2>&1 &
  SPID=$!

  if wait_for_port "${PORT}"; then
    "${ALOHA_PY}" eval_and_deploy/eval_aloha_sim.py \
      --exp-label "${LABEL}" \
      --host 127.0.0.1 \
      --port "${PORT}" \
      --obs-format auto \
      --task "${GYM_TASK}" \
      --prompt "${PROMPT}" \
      --num-episodes "${EVAL_EPISODES}" \
      --max-steps "${MAX_STEPS}" \
      --replan-steps "${REPLAN_STEPS}" \
      --save-video-mode sample \
      --output-dir "${EVAL_DIR}/${LABEL}" 2>&1 | tee "${LOG_DIR}/eval_${LABEL}.log" || true
  else
    echo "[警告] 服务启动超时，详见 ${LOG_DIR}/srv_${LABEL}.log"
    tail -n 30 "${LOG_DIR}/srv_${LABEL}.log" || true
  fi

  kill "${SPID}" 2>/dev/null || true
  wait "${SPID}" 2>/dev/null || true
  sync
done

sync
echo "ALOHA_OFFICIAL_RECIPE_ALL_DONE" | tee -a "${LOG_DIR}/status.log"
