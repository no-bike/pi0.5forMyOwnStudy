#!/usr/bin/env bash
# Colab L4 一键诊断脚本（严格按 12 号文件第 4.1 & 4.2 节执行，总计约 30 分钟，只读已有 st1 权重）：
#   Diag 1 (~15 分钟)：st1 四个 checkpoint (2500 / 5000 / 7500 / 9999) 动作块 (k=0,5,10,25,49) + 状态替换纵向诊断
#   Diag 2 (~15 分钟)：st1 s9999 500 步上限诊断（50 局, seed=7, --max-steps 500 --env-max-episode-steps 500，记录 stage_reach_step）

set -euo pipefail

PROJECT_DIR="/content/work/pi0.5forMyOwnStudy"
DRIVE_ROOT="${DRIVE_ROOT:-/content/drive/MyDrive/pi05_project}"
mountpoint -q /content/drive 2>/dev/null || { echo "[错误] Google Drive 未挂载，已中止！"; exit 45; }
ST1_ROOT="${DRIVE_ROOT}/checkpoints/pi05_aloha_sim_transfer_cube/official_transfer_cube_both_bs8_s10000_h50_fv_st1"
OUT_DIR="${DRIVE_ROOT}/eval_outputs/aloha_st1_diagnostics_v2"
LOG_DIR="${OUT_DIR}/logs"
mkdir -p "${OUT_DIR}" "${LOG_DIR}"

PI05_PY="/content/pi05_venv/bin/python"
ALOHA_PY="/content/aloha_venv/bin/python"

if [[ ! -x "${PI05_PY}" || ! -x "${ALOHA_PY}" ]]; then
  echo "[环境准备] 检测到缺少虚拟环境，执行 WITH_ALOHA_SIM=1 bash scripts/setup_colab.sh..."
  cd "${PROJECT_DIR}"
  WITH_ALOHA_SIM=1 bash scripts/setup_colab.sh
fi

cd "${PROJECT_DIR}"
export OPENPI_DATA_HOME="${DRIVE_ROOT}/openpi_cache"
export HF_HOME="${DRIVE_ROOT}/hf_cache"
export MUJOCO_GL=egl
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.80

echo "============================================================"
echo "12 号文件 4.1 + 4.2 一键诊断启动"
echo "  GPU: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -n 1)"
echo "  ST1_ROOT: ${ST1_ROOT}"
echo "  OUT_DIR : ${OUT_DIR}"
echo "============================================================"

for step in 2500 5000 7500 9999; do
  if [[ ! -d "${ST1_ROOT}/${step}" ]]; then
    echo "[错误] 缺少 st1 checkpoint: ${ST1_ROOT}/${step}"
    exit 2
  fi
done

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

# ============================================================
# Diag 1 (4.1): st1 四个 checkpoint 动作块 + 状态替换纵向诊断
# ============================================================
if [[ ! -f "${OUT_DIR}/diag1_action_chunk_and_state_swap.json" ]]; then
  echo ">>> [Diag 1/2] 启动 st1 四点动作块 (k=0,5,10,25,49) + 状态替换诊断..."
  "${PI05_PY}" eval_and_deploy/diagnose_state_copy_shortcut.py \
    --arm "st1_s2500=${ST1_ROOT}/2500" \
    --arm "st1_s5000=${ST1_ROOT}/5000" \
    --arm "st1_s7500=${ST1_ROOT}/7500" \
    --arm "st1_s9999=${ST1_ROOT}/9999" \
    --num-frames 100 \
    --num-steps 10 \
    --output-dir "${OUT_DIR}" 2>&1 | tee "${LOG_DIR}/diag1_action_chunk.log"
  sync
else
  echo "[跳过已完成] ${OUT_DIR}/diag1_action_chunk_and_state_swap.json 已存在"
fi

# ============================================================
# Diag 2 (4.2): st1 s9999 500 步上限诊断（50 局, seed=7, 标签带 cap500）
# ============================================================
LABEL500="diag_st1_s9999_cap500_n50_seed7"
if [[ ! -f "${OUT_DIR}/${LABEL500}/eval_summary.json" ]]; then
  echo ">>> [Diag 2/2] 启动 st1 s9999 500 步上限诊断 (50 局, seed=7, cap500)..."
  PORT=8019
  "${PI05_PY}" eval_and_deploy/serve_lora_policy.py \
    --checkpoint-dir "${ST1_ROOT}/9999" \
    --lora-mode both \
    --embodiment aloha_sim_transfer_cube \
    --action-horizon 50 \
    --discrete-state-input \
    --num-steps 10 \
    --port "${PORT}" > "${LOG_DIR}/srv_${LABEL500}.log" 2>&1 &
  SPID=$!

  if wait_for_port "${PORT}"; then
    "${ALOHA_PY}" eval_and_deploy/eval_aloha_sim.py \
      --exp-label "${LABEL500}" \
      --host 127.0.0.1 \
      --port "${PORT}" \
      --obs-format aloha_official \
      --task "gym_aloha/AlohaTransferCube-v0" \
      --prompt "Transfer cube" \
      --num-episodes 50 \
      --max-steps 500 \
      --env-max-episode-steps 500 \
      --replan-steps 10 \
      --save-video-mode none \
      --seed 7 \
      --output-dir "${OUT_DIR}/${LABEL500}" 2>&1 | tee "${LOG_DIR}/eval_${LABEL500}.log"
  else
    echo "[错误] 策略服务启动超时，详见 ${LOG_DIR}/srv_${LABEL500}.log"
    tail -n 40 "${LOG_DIR}/srv_${LABEL500}.log" || true
    kill "${SPID}" 2>/dev/null || true
    exit 3
  fi

  kill "${SPID}" 2>/dev/null || true
  wait "${SPID}" 2>/dev/null || true
  sync
else
  echo "[跳过已完成] ${OUT_DIR}/${LABEL500}/eval_summary.json 已存在"
fi

sync
echo "ST1_DIAGNOSTICS_V2_ALL_DONE" | tee -a "${OUT_DIR}/status.log"
