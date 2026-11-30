#!/usr/bin/env bash
# Colab A100 / L4 一键收官脚本：
#   1) 14-DoF ALOHA-Sim 正式长训（续训/长训 + nvidia-smi 监控）
#   2) ALOHA-Sim 双臂闭环仿真评测（短训 step-99 vs 长训 checkpoint + 双臂录屏）
#   3) LIBERO-Spatial 闭环仿真评测（pi05_base zero-shot vs pi05_libero @ 10/5/3 去噪步数 + 录屏）

set -euo pipefail

PROJECT_DIR="/content/work/pi0.5forMyOwnStudy"
DRIVE_ROOT="${DRIVE_ROOT:-/content/drive/MyDrive/pi05_project}"
OUT_ROOT="${DRIVE_ROOT}"
if [[ ! -d "/content/drive/MyDrive" ]]; then
  OUT_ROOT="/content/pi05_local_outputs"
fi

ASSETS_DIR="${OUT_ROOT}/assets"
CKPT_DIR="${OUT_ROOT}/checkpoints"
EVAL_DIR="${OUT_ROOT}/eval_outputs"
LOG_DIR="${OUT_ROOT}/experiment_logs"
mkdir -p "${ASSETS_DIR}" "${CKPT_DIR}" "${EVAL_DIR}/aloha_sim" "${EVAL_DIR}/libero_spatial" "${LOG_DIR}"

# 复用 Google Drive 缓存到本地 SSD
if [[ -d "${DRIVE_ROOT}/openpi_cache" ]]; then
  export OPENPI_DATA_HOME="/content/openpi_cache"
  mkdir -p "${OPENPI_DATA_HOME}"
  echo "[缓存] 同步 openpi_cache 至本地 SSD..."
  cp -rn "${DRIVE_ROOT}/openpi_cache/." "${OPENPI_DATA_HOME}/" || true
fi
if [[ -d "${DRIVE_ROOT}/hf_cache/lerobot" ]]; then
  mkdir -p "${HOME}/.cache/huggingface/lerobot"
  echo "[缓存] 同步 ALOHA hf_cache 至本地 SSD..."
  cp -rn "${DRIVE_ROOT}/hf_cache/lerobot/." "${HOME}/.cache/huggingface/lerobot/" || true
fi

export XLA_PYTHON_CLIENT_MEM_FRACTION="${XLA_PYTHON_CLIENT_MEM_FRACTION:-0.9}"
export MUJOCO_GL="${MUJOCO_GL:-egl}"
export LIBERO_CONFIG_PATH="/tmp/libero"

PI05_PY="/content/pi05_venv/bin/python"
ALOHA_PY="/content/aloha_venv/bin/python"
LIBERO_PY="/content/libero_venv/bin/python"
if [[ ! -x "${ALOHA_PY}" ]]; then ALOHA_PY="${PI05_PY}"; fi
if [[ ! -x "${LIBERO_PY}" ]]; then LIBERO_PY="${PI05_PY}"; fi

GPU_NAME="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n 1 | xargs)"
GPU_MEM_MB="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n 1 | xargs)"
echo "============================================================"
echo "收官任务启动 | GPU: ${GPU_NAME} (${GPU_MEM_MB} MiB)"
echo "============================================================"

if (( GPU_MEM_MB >= 35000 )); then
  ALOHA_BS="${ALOHA_BS:-16}"
  ALOHA_LONG_STEPS="${ALOHA_LONG_STEPS:-1500}"
  LIBERO_TRIALS="${LIBERO_TRIALS:-10}"
  ALOHA_EPISODES="${ALOHA_EPISODES:-20}"
elif (( GPU_MEM_MB >= 22000 )); then
  ALOHA_BS="${ALOHA_BS:-4}"
  ALOHA_LONG_STEPS="${ALOHA_LONG_STEPS:-1200}"
  LIBERO_TRIALS="${LIBERO_TRIALS:-5}"
  ALOHA_EPISODES="${ALOHA_EPISODES:-15}"
else
  echo "GPU_INSUFFICIENT_VRAM: ${GPU_MEM_MB} MiB < 22000 MiB"
  exit 42
fi

wait_for_port() {
  local port="$1"
  python -c "
import socket, time, sys
for _ in range(180):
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
    --format=csv -l 5 > "${gpu_csv}" 2>&1 &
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
# Stage 1: 14-DoF ALOHA 正式长训（支持 SKIP_TRAIN=1 跳过直接进双仿真）
# ==============================================================================
LONG_EXP="colab_aloha_both_long_bs${ALOHA_BS}_s${ALOHA_LONG_STEPS}_fv"
if [[ "${SKIP_TRAIN:-0}" == "1" ]]; then
  echo "[1/3] SKIP_TRAIN=1，跳过长训直接复用已有 checkpoint: ${LONG_EXP}"
else
  echo "[1/3] 启动 14-DoF ALOHA 正式长训: ${LONG_EXP} (bs=${ALOHA_BS}, steps=${ALOHA_LONG_STEPS})"
  run_with_gpu_monitor "aloha_long_train" \
    python run_train.py \
      --exp-name "${LONG_EXP}" \
      --embodiment aloha_bimanual \
      --action-horizon 10 \
      --lora-mode both \
      --freeze-vision \
      --batch-size "${ALOHA_BS}" \
      --num-train-steps "${ALOHA_LONG_STEPS}" \
      --peak-lr 1e-4 \
      --log-interval 50 \
      --save-interval 500 \
      --overwrite \
      --assets-dir "${ASSETS_DIR}" \
      --checkpoint-dir "${CKPT_DIR}"
fi

LONG_STEP_DIR="$(ls -d "${CKPT_DIR}/pi05_aloha_bimanual/${LONG_EXP}/"[0-9]* 2>/dev/null | sort -V | tail -n 1)"
SHORT_STEP_DIR="${CKPT_DIR}/pi05_aloha_bimanual/colab_aloha_bimanual_both_bs4_s100_fv/99"
echo "长训 checkpoint: ${LONG_STEP_DIR}"

# ==============================================================================
# Stage 2: ALOHA-Sim 双臂闭环仿真评测（短训 100 步 vs 长训对比 + 双臂视频）
# ==============================================================================
echo "[2/3] 启动 ALOHA-Sim 双臂闭环仿真评测 (episodes=${ALOHA_EPISODES})"
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.80

run_aloha_eval_pair() {
  local label="$1"
  local ckpt="$2"
  local port=8011
  echo "--- ALOHA-Sim 评测: ${label} (${ckpt}) ---"
  python eval_and_deploy/serve_lora_policy.py \
    --checkpoint-dir "${ckpt}" \
    --lora-mode both \
    --embodiment aloha_bimanual \
    --action-horizon 10 \
    --num-steps 5 \
    --port "${port}" > "${LOG_DIR}/srv_${label}.log" 2>&1 &
  local spid=$!
  trap "kill ${spid} 2>/dev/null || true" RETURN

  if wait_for_port "${port}"; then
    "${ALOHA_PY}" eval_and_deploy/eval_aloha_sim.py \
      --exp-label "${label}" \
      --host 127.0.0.1 \
      --port "${port}" \
      --task gym_aloha/AlohaInsertion-v0 \
      --num-episodes "${ALOHA_EPISODES}" \
      --replan-steps 5 \
      --save-video-mode sample \
      --output-dir "${EVAL_DIR}/aloha_sim/${label}" 2>&1 | tee "${LOG_DIR}/eval_${label}.log" || true
  else
    echo "[警告] ${label} 策略服务启动超时"
  fi
  kill "${spid}" 2>/dev/null || true
  wait "${spid}" 2>/dev/null || true
  trap - RETURN
}

if [[ -d "${SHORT_STEP_DIR}" ]]; then
  run_aloha_eval_pair "aloha_lora_s100" "${SHORT_STEP_DIR}"
fi
if [[ -n "${LONG_STEP_DIR}" && -d "${LONG_STEP_DIR}" ]]; then
  run_aloha_eval_pair "aloha_lora_s${ALOHA_LONG_STEPS}" "${LONG_STEP_DIR}"
fi

# ==============================================================================
# Stage 3: LIBERO-Spatial 闭环仿真评测（Zero-shot pi05_base vs pi05_libero @ 10/5/3 步）
# ==============================================================================
echo "[3/3] 启动 LIBERO-Spatial 闭环仿真评测 (trials=${LIBERO_TRIALS}/task)"
LIBERO_NORM_DIR="${ASSETS_DIR}/pi05_libero/physical-intelligence/libero"

run_libero_eval_case() {
  local label="$1"
  local pretrained="$2"
  local num_steps="$3"
  local extra_norm="$4"
  local port=8012

  echo "--- LIBERO-Spatial 评测: ${label} (pretrained=${pretrained}, num_steps=${num_steps}) ---"
  local srv_args=(--pretrained "${pretrained}" --num-steps "${num_steps}" --port "${port}")
  if [[ -n "${extra_norm}" && -f "${extra_norm}/norm_stats.json" ]]; then
    srv_args+=(--norm-stats-dir "${extra_norm}")
  fi

  python eval_and_deploy/serve_lora_policy.py "${srv_args[@]}" > "${LOG_DIR}/srv_${label}.log" 2>&1 &
  local spid=$!
  trap "kill ${spid} 2>/dev/null || true" RETURN

  if wait_for_port "${port}"; then
    PYTHONPATH="/content/work/openpi/third_party/libero:${PROJECT_DIR}" "${LIBERO_PY}" eval_and_deploy/eval_libero.py \
      --exp-label "${label}" \
      --host 127.0.0.1 \
      --port "${port}" \
      --task-suite libero_spatial \
      --num-trials "${LIBERO_TRIALS}" \
      --replan-steps 5 \
      --save-video-mode sample \
      --output-dir "${EVAL_DIR}/libero_spatial/${label}" 2>&1 | tee "${LOG_DIR}/eval_${label}.log" || true
  else
    echo "[警告] ${label} 策略服务启动超时，查看 ${LOG_DIR}/srv_${label}.log"
  fi
  kill "${spid}" 2>/dev/null || true
  wait "${spid}" 2>/dev/null || true
  trap - RETURN
}

# 1) Zero-shot baseline (pi05_base @ 10 steps)
run_libero_eval_case "libero_pi05_base_zeroshot_ns10" "pi05_base" 10 "${LIBERO_NORM_DIR}"
# 2) Finetuned pi05_libero across denoising steps 10 / 5 / 3 (real SR vs Hz trade-off!)
run_libero_eval_case "libero_pi05_libero_ns10" "pi05_libero" 10 ""
run_libero_eval_case "libero_pi05_libero_ns5"  "pi05_libero" 5  ""
run_libero_eval_case "libero_pi05_libero_ns3"  "pi05_libero" 3  ""

sync
echo "ALL_SIM_AND_LONGTRAIN_DONE" | tee -a "${LOG_DIR}/sim_status.log"
