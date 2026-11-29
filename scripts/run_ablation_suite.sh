#!/usr/bin/env bash
# 方向 A：VLA 模块化 LoRA 消融实验一键脚本（在 GPU 服务器上运行）
# 用法示例：
#   BATCH_SIZE=16 STEPS=10000 bash scripts/run_ablation_suite.sh
#   MODES="both action_expert_only vlm_only full_action_expert" WANDB=1 bash scripts/run_ablation_suite.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

BATCH_SIZE="${BATCH_SIZE:-16}"
STEPS="${STEPS:-10000}"
PEAK_LR="${PEAK_LR:-1e-4}"
SAVE_INTERVAL="${SAVE_INTERVAL:-2000}"
LOG_INTERVAL="${LOG_INTERVAL:-50}"
FREEZE_VISION="${FREEZE_VISION:-1}"
WANDB="${WANDB:-0}"
MODES="${MODES:-both action_expert_only vlm_only}"

export XLA_PYTHON_CLIENT_MEM_FRACTION="${XLA_PYTHON_CLIENT_MEM_FRACTION:-0.9}"

cd "${PROJECT_DIR}"

# 确保归一化统计量已生成
if [[ ! -f "${PROJECT_DIR}/assets/physical-intelligence/libero/norm_stats.json" ]]; then
  echo "[1/2] 未检测到 norm_stats.json，先计算归一化统计量..."
  python compute_norm_stats.py
fi

echo "[2/2] 开始执行 VLA 模块化 LoRA 消融套件: ${MODES}"
for mode in ${MODES}; do
  EXP_NAME="ablation_${mode}_bs${BATCH_SIZE}_s${STEPS}"
  EXTRA_ARGS=()
  if [[ "${FREEZE_VISION}" == "1" ]]; then
    EXTRA_ARGS+=(--freeze-vision)
    EXP_NAME="${EXP_NAME}_fv"
  fi
  if [[ "${WANDB}" == "1" ]]; then
    EXTRA_ARGS+=(--wandb)
  fi

  echo "============================================================"
  echo "启动实验: ${EXP_NAME} (mode=${mode})"
  echo "============================================================"
  python run_train.py \
    --exp-name "${EXP_NAME}" \
    --lora-mode "${mode}" \
    --batch-size "${BATCH_SIZE}" \
    --num-train-steps "${STEPS}" \
    --peak-lr "${PEAK_LR}" \
    --log-interval "${LOG_INTERVAL}" \
    --save-interval "${SAVE_INTERVAL}" \
    "${EXTRA_ARGS[@]}"
done

echo "全部消融实验执行完成！"
