#!/usr/bin/env bash
# Colab 全自动端到端实验编排脚本（方向 A + 方向 B + 方向 D + nvidia-smi 实时监控）
# 用法：
#   source /content/pi05_venv/bin/activate
#   bash /content/work/pi0.5forMyOwnStudy/scripts/run_colab_experiments.sh

set -euo pipefail

PROJECT_DIR="/content/work/pi0.5forMyOwnStudy"
DRIVE_ROOT="${DRIVE_ROOT:-/content/drive/MyDrive/pi05_project}"
if [[ -d "/content/drive/MyDrive" ]]; then
  OUT_ROOT="${DRIVE_ROOT}"
else
  OUT_ROOT="/content/pi05_local_outputs"
fi

ASSETS_DIR="${OUT_ROOT}/assets"
CKPT_DIR="${OUT_ROOT}/checkpoints"
EVAL_DIR="${OUT_ROOT}/eval_outputs"
LOG_DIR="${OUT_ROOT}/experiment_logs"
EXPORT_DIR="/content/exports"

mkdir -p "${ASSETS_DIR}" "${CKPT_DIR}" "${EVAL_DIR}" "${LOG_DIR}" "${EXPORT_DIR}"

# 优先复用 Google Drive 中持久化的 openpi 权重与 HF 缓存（拷到本地 SSD 跑，避免 Drive I/O 瓶颈）
if [[ -d "${DRIVE_ROOT}/openpi_cache" ]]; then
  export OPENPI_DATA_HOME="/content/openpi_cache"
  mkdir -p "${OPENPI_DATA_HOME}"
  echo "[缓存] 同步 Drive 中的 openpi 权重到本地 SSD..."
  cp -rn "${DRIVE_ROOT}/openpi_cache/." "${OPENPI_DATA_HOME}/" || true
fi

if [[ -d "${DRIVE_ROOT}/hf_cache" ]]; then
  export HF_HOME="/content/hf_cache"
  export HF_LEROBOT_HOME="/content/hf_cache/lerobot"
  mkdir -p "${HF_HOME}"
  echo "[缓存] 同步 Drive 中的 HuggingFace/LeRobot 数据集缓存到本地 SSD..."
  cp -rn "${DRIVE_ROOT}/hf_cache/." "${HF_HOME}/" || true
fi

export XLA_PYTHON_CLIENT_MEM_FRACTION="${XLA_PYTHON_CLIENT_MEM_FRACTION:-0.9}"
export MUJOCO_GL="${MUJOCO_GL:-egl}"

# 检测当前 GPU 型号与显存，自适应 batch_size 与训练步数
GPU_NAME="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n 1 | xargs)"
GPU_MEM_MB="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n 1 | xargs)"
echo "============================================================"
echo "检测到 GPU: ${GPU_NAME} (${GPU_MEM_MB} MB)"
echo "输出目录: ${OUT_ROOT}"
echo "============================================================"
nvidia-smi > "${LOG_DIR}/gpu_info.txt"

if (( GPU_MEM_MB >= 70000 )); then
  DEFAULT_BS=32
  DEFAULT_STEPS=300
  ALOHA_BS=16
  ALOHA_STEPS=150
elif (( GPU_MEM_MB >= 35000 )); then
  DEFAULT_BS=16
  DEFAULT_STEPS=250
  ALOHA_BS=8
  ALOHA_STEPS=120
elif (( GPU_MEM_MB >= 22000 )); then
  DEFAULT_BS=4
  DEFAULT_STEPS=150
  ALOHA_BS=4
  ALOHA_STEPS=80
else
  echo "GPU_INSUFFICIENT_VRAM: 当前显存 ${GPU_MEM_MB} MB < 22000 MB，无法运行 π0.5 LoRA 微调。"
  exit 42
fi

BATCH_SIZE="${BATCH_SIZE:-${DEFAULT_BS}}"
STEPS="${STEPS:-${DEFAULT_STEPS}}"
ALOHA_BS="${ALOHA_BS:-${ALOHA_BS}}"
ALOHA_STEPS="${ALOHA_STEPS:-${ALOHA_STEPS}}"

# 辅助函数：带 nvidia-smi 每 2 秒采样的命令执行器，自动识别 OOM
run_with_gpu_monitor() {
  local tag="$1"
  shift
  local gpu_csv="${LOG_DIR}/gpu_${tag}.csv"
  local cmd_log="${LOG_DIR}/run_${tag}.log"

  nvidia-smi --query-gpu=timestamp,utilization.gpu,utilization.memory,memory.used,memory.total,power.draw,temperature.gpu \
    --format=csv -l 2 > "${gpu_csv}" 2>&1 &
  local mon_pid=$!

  set +e
  "$@" 2>&1 | tee "${cmd_log}"
  local rc=${PIPESTATUS[0]}
  set -e

  kill "${mon_pid}" 2>/dev/null || true
  wait "${mon_pid}" 2>/dev/null || true

  if grep -Eqi "RESOURCE_EXHAUSTED|Out of memory|CUDA out of memory" "${cmd_log}"; then
    echo "GPU_OOM_DETECTED in ${tag}" | tee -a "${LOG_DIR}/status.log"
    return 99
  fi
  return "${rc}"
}

cd "${PROJECT_DIR}"

echo "[0/4] 运行 3 组单元测试验证..."
python tests/test_lora_ablation.py | tee "${LOG_DIR}/test_a.log"
python tests/test_lora_merge_and_eval.py | tee "${LOG_DIR}/test_b.log"
python tests/test_custom_embodiment.py | tee "${LOG_DIR}/test_d.log"

# 确保 LIBERO norm_stats.json 存在
if [[ ! -f "${ASSETS_DIR}/pi05_libero/physical-intelligence/libero/norm_stats.json" ]]; then
  echo "[准备] 未找到 LIBERO norm_stats.json，执行快速计算（20000 帧，4 进程）..."
  python compute_norm_stats.py --batch-size 64 --num-workers 4 --max-frames 20000 --assets-dir "${ASSETS_DIR}"
fi

echo "[1/4] 方向 A：VLA 模块化 LoRA 消融实验（both / action_expert_only / vlm_only）"
for mode in both action_expert_only vlm_only; do
  EXP_NAME="colab_${mode}_bs${BATCH_SIZE}_s${STEPS}_fv"
  echo "--- 启动消融模式: ${mode} (bs=${BATCH_SIZE}, steps=${STEPS}) ---"
  run_with_gpu_monitor "dirA_${mode}" \
    python run_train.py \
      --exp-name "${EXP_NAME}" \
      --lora-mode "${mode}" \
      --freeze-vision \
      --batch-size "${BATCH_SIZE}" \
      --num-train-steps "${STEPS}" \
      --peak-lr 1e-4 \
      --log-interval 10 \
      --save-interval "${STEPS}" \
      --overwrite \
      --assets-dir "${ASSETS_DIR}" \
      --checkpoint-dir "${CKPT_DIR}"
done

echo "[2/4] 方向 B：LoRA 数学无损合并导出 Dense JAX + PyTorch，及多后端去噪步数延迟基准"
BOTH_EXP="colab_both_bs${BATCH_SIZE}_s${STEPS}_fv"
# 找到最新保存的 step 目录（train.py 保存步数为 num_train_steps - 1）
BOTH_STEP_DIR="$(ls -d "${CKPT_DIR}/pi05_libero/${BOTH_EXP}/"[0-9]* 2>/dev/null | sort -V | tail -n 1)"
echo "定位到 both checkpoint: ${BOTH_STEP_DIR}"

if [[ -n "${BOTH_STEP_DIR}" && -d "${BOTH_STEP_DIR}" ]]; then
  run_with_gpu_monitor "dirB_merge" \
    python eval_and_deploy/merge_lora_to_pytorch.py \
      --checkpoint-dir "${BOTH_STEP_DIR}" \
      --lora-mode both \
      --output-jax-merged "${EXPORT_DIR}/both_jax_merged" \
      --output-pytorch "${EXPORT_DIR}/both_pytorch" \
      --precision bfloat16

  # 1) JAX LoRA 未合并延迟基准
  run_with_gpu_monitor "dirB_bench_jax_lora" \
    python eval_and_deploy/benchmark_inference.py \
      --checkpoint-dir "${BOTH_STEP_DIR}" \
      --lora-mode both \
      --num-steps-list 10 5 3 1 \
      --warmup 3 --iters 15 \
      --label jax_lora \
      --output-dir "${EVAL_DIR}/benchmark"

  # 2) JAX Merged Dense 延迟基准（验证零 LoRA 额外开销）
  run_with_gpu_monitor "dirB_bench_jax_merged" \
    python eval_and_deploy/benchmark_inference.py \
      --checkpoint-dir "${EXPORT_DIR}/both_jax_merged" \
      --merged-dense \
      --num-steps-list 10 5 3 1 \
      --warmup 3 --iters 15 \
      --label jax_merged \
      --output-dir "${EVAL_DIR}/benchmark"

  # 3) PyTorch Eager 延迟基准
  run_with_gpu_monitor "dirB_bench_pt_eager" \
    python eval_and_deploy/benchmark_inference.py \
      --checkpoint-dir "${EXPORT_DIR}/both_pytorch" \
      --pytorch-compile-mode none \
      --num-steps-list 10 5 3 1 \
      --warmup 3 --iters 15 \
      --label pt_eager \
      --output-dir "${EVAL_DIR}/benchmark"

  # 4) PyTorch torch.compile (reduce-overhead) 延迟基准（失败不中断整体流程）
  run_with_gpu_monitor "dirB_bench_pt_compile" \
    python eval_and_deploy/benchmark_inference.py \
      --checkpoint-dir "${EXPORT_DIR}/both_pytorch" \
      --pytorch-compile-mode reduce-overhead \
      --num-steps-list 10 5 3 1 \
      --warmup 3 --iters 15 \
      --label pt_compile \
      --output-dir "${EVAL_DIR}/benchmark" || echo "[警告] pt_compile 基准失败，跳过继续。"
fi

echo "[3/4] 方向 D：跨机器人本体（14-DoF ALOHA Bimanual）统计、预览与 LoRA 微调验证"
if [[ ! -f "${ASSETS_DIR}/pi05_aloha_bimanual/lerobot/aloha_sim_insertion_human/norm_stats.json" ]]; then
  python compute_norm_stats.py \
    --embodiment aloha_bimanual \
    --batch-size 64 --num-workers 4 --max-frames 10000 \
    --assets-dir "${ASSETS_DIR}" 2>&1 | tee "${LOG_DIR}/dirD_aloha_stats.log"
fi

python data_preview.py --embodiment aloha_bimanual 2>&1 | tee "${LOG_DIR}/dirD_aloha_preview.log"

run_with_gpu_monitor "dirD_aloha_train" \
  python run_train.py \
    --exp-name "colab_aloha_both_bs${ALOHA_BS}_s${ALOHA_STEPS}_fv" \
    --embodiment aloha_bimanual \
    --lora-mode both \
    --freeze-vision \
    --batch-size "${ALOHA_BS}" \
    --num-train-steps "${ALOHA_STEPS}" \
    --peak-lr 1e-4 \
    --log-interval 10 \
    --save-interval "${ALOHA_STEPS}" \
    --overwrite \
    --assets-dir "${ASSETS_DIR}" \
    --checkpoint-dir "${CKPT_DIR}"

echo "[4/4] 全部方向 A / B / D 实验执行完毕！汇总日志已写入: ${LOG_DIR}"
echo "ALL_EXPERIMENTS_DONE" | tee -a "${LOG_DIR}/status.log"
