#!/usr/bin/env bash
# 方向 B：LIBERO 闭环评测 + 去噪步数 / 重规划周期扫描一键脚本
# 用法示例：
#   CKPT_DIR=checkpoints/pi05_libero/ablation_both_bs16_s10000_fv/10000 LORA_MODE=both bash scripts/run_eval_sweep.sh
#   PRETRAINED=pi05_base TASK_SUITE=libero_spatial NUM_TRIALS=10 bash scripts/run_eval_sweep.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

CKPT_DIR="${CKPT_DIR:-}"
PRETRAINED="${PRETRAINED:-}"
LORA_MODE="${LORA_MODE:-both}"
MERGED_DENSE="${MERGED_DENSE:-0}"
TASK_SUITE="${TASK_SUITE:-libero_spatial}"
NUM_TRIALS="${NUM_TRIALS:-20}"
PORT="${PORT:-8000}"
DENOISE_STEPS_LIST="${DENOISE_STEPS_LIST:-10 5 3}"
REPLAN_STEPS_LIST="${REPLAN_STEPS_LIST:-5 10}"
OUT_ROOT="${OUT_ROOT:-eval_outputs/sweep_${TASK_SUITE}}"

export MUJOCO_GL="${MUJOCO_GL:-egl}"

cd "${PROJECT_DIR}"

if [[ -z "${CKPT_DIR}" && -z "${PRETRAINED}" ]]; then
  echo "请通过环境变量指定 CKPT_DIR 或 PRETRAINED（例如 PRETRAINED=pi05_base）"
  exit 1
fi

for num_steps in ${DENOISE_STEPS_LIST}; do
  SERVER_ARGS=(--port "${PORT}" --num-steps "${num_steps}")
  if [[ -n "${PRETRAINED}" ]]; then
    SERVER_ARGS+=(--pretrained "${PRETRAINED}")
    TAG="${PRETRAINED}"
  else
    SERVER_ARGS+=(--checkpoint-dir "${CKPT_DIR}" --lora-mode "${LORA_MODE}")
    TAG="$(basename "$(dirname "${CKPT_DIR}")")_$(basename "${CKPT_DIR}")"
    if [[ "${MERGED_DENSE}" == "1" ]]; then
      SERVER_ARGS+=(--merged-dense)
      TAG="${TAG}_merged"
    fi
  fi

  echo "============================================================"
  echo "启动推理服务: tag=${TAG}, num_steps=${num_steps}, port=${PORT}"
  echo "============================================================"
  python eval_and_deploy/serve_lora_policy.py "${SERVER_ARGS[@]}" > "/tmp/pi05_server_${PORT}.log" 2>&1 &
  SERVER_PID=$!
  trap 'kill ${SERVER_PID} 2>/dev/null || true' EXIT

  # 等待 WebSocket 端口就绪
  echo "等待策略服务就绪..."
  python -c "
import socket, time, sys
for _ in range(180):
    try:
        with socket.create_connection(('127.0.0.1', ${PORT}), timeout=1):
            print('服务已就绪！')
            sys.exit(0)
    except OSError:
        time.sleep(2)
print('等待服务超时，请查看 /tmp/pi05_server_${PORT}.log')
sys.exit(1)
"

  for replan in ${REPLAN_STEPS_LIST}; do
    EXP_LABEL="${TAG}_ns${num_steps}_rp${replan}"
    echo "--- 运行闭环评测: ${EXP_LABEL} ---"
    python eval_and_deploy/eval_libero.py \
      --exp-label "${EXP_LABEL}" \
      --host 127.0.0.1 \
      --port "${PORT}" \
      --task-suite "${TASK_SUITE}" \
      --num-trials "${NUM_TRIALS}" \
      --replan-steps "${replan}" \
      --save-video-mode sample \
      --output-dir "${OUT_ROOT}/${EXP_LABEL}"
  done

  kill "${SERVER_PID}" 2>/dev/null || true
  wait "${SERVER_PID}" 2>/dev/null || true
  trap - EXIT
done

echo "全部推理与闭环评测扫描完成，结果位于: ${OUT_ROOT}"
