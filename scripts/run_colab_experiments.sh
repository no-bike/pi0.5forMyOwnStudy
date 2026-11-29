#!/usr/bin/env bash
# Colab 全自动端到端实验编排脚本（方向 A + 方向 B + 方向 D + nvidia-smi 实时监控 + OOM 自动识别）
# 支持环境变量：
#   EMBODIMENT=aloha_bimanual (或 libero_franka)
#   ACTION_HORIZON=10
#   STEPS=120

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

if [[ -d "${DRIVE_ROOT}/hf_cache/lerobot" ]]; then
  mkdir -p "${HOME}/.cache/huggingface/lerobot"
  echo "[缓存] 同步 Drive 中的 HuggingFace/LeRobot 数据集缓存到本地 SSD..."
  cp -rn "${DRIVE_ROOT}/hf_cache/lerobot/." "${HOME}/.cache/huggingface/lerobot/" || true
fi

export XLA_PYTHON_CLIENT_MEM_FRACTION="${XLA_PYTHON_CLIENT_MEM_FRACTION:-0.9}"
export MUJOCO_GL="${MUJOCO_GL:-egl}"

# 检测当前 GPU 型号与显存，自适应 batch_size 与训练步数
GPU_NAME="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n 1 | xargs)"
GPU_MEM_MB="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n 1 | xargs)"
EMBODIMENT="${EMBODIMENT:-aloha_bimanual}"
ACTION_HORIZON="${ACTION_HORIZON:-10}"

echo "============================================================"
echo "检测到 GPU: ${GPU_NAME} (${GPU_MEM_MB} MB)"
echo "实验本体: ${EMBODIMENT} (action_horizon=${ACTION_HORIZON})"
echo "输出目录: ${OUT_ROOT}"
echo "============================================================"
nvidia-smi > "${LOG_DIR}/gpu_info.txt"

if (( GPU_MEM_MB >= 70000 )); then
  DEFAULT_BS=16
  DEFAULT_STEPS=250
elif (( GPU_MEM_MB >= 35000 )); then
  DEFAULT_BS=8
  DEFAULT_STEPS=200
elif (( GPU_MEM_MB >= 22000 )); then
  DEFAULT_BS=4
  DEFAULT_STEPS=100
else
  echo "GPU_INSUFFICIENT_VRAM: 当前显存 ${GPU_MEM_MB} MB < 22000 MB，无法运行 π0.5 LoRA 微调。"
  exit 42
fi

BATCH_SIZE="${BATCH_SIZE:-${DEFAULT_BS}}"
STEPS="${STEPS:-${DEFAULT_STEPS}}"

if [[ "${EMBODIMENT}" == "libero_franka" ]]; then
  CFG_SUBDIR="pi05_libero"
  EMBODIMENT_ARGS=()
else
  CFG_SUBDIR="pi05_${EMBODIMENT}"
  EMBODIMENT_ARGS=(--embodiment "${EMBODIMENT}" --action-horizon "${ACTION_HORIZON}")
fi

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

echo "[1/4] 方向 A + 方向 D：VLA 模块化 LoRA 消融实验（both / action_expert_only / vlm_only）"
ACTIVE_BS="${BATCH_SIZE}"
for mode in both action_expert_only vlm_only; do
  EXP_NAME="colab_${EMBODIMENT}_${mode}_bs${ACTIVE_BS}_s${STEPS}_fv"
  echo "--- 启动消融模式: ${mode} (embodiment=${EMBODIMENT}, bs=${ACTIVE_BS}, steps=${STEPS}) ---"
  set +e
  run_with_gpu_monitor "dirA_${mode}" \
    python run_train.py \
      --exp-name "${EXP_NAME}" \
      --lora-mode "${mode}" \
      --freeze-vision \
      --batch-size "${ACTIVE_BS}" \
      --num-train-steps "${STEPS}" \
      --peak-lr 1e-4 \
      --log-interval 10 \
      --save-interval "${STEPS}" \
      --overwrite \
      --assets-dir "${ASSETS_DIR}" \
      --checkpoint-dir "${CKPT_DIR}" \
      "${EMBODIMENT_ARGS[@]}"
  rc=$?
  set -e

  # 若首个模式 OOM 且当前 bs > 2，自动降半重试一次；若仍 OOM 则退出码 99 触发只轮询 A100
  if [[ ${rc} -eq 99 && "${mode}" == "both" && ${ACTIVE_BS} -gt 2 ]]; then
    ACTIVE_BS=2
    EXP_NAME="colab_${EMBODIMENT}_${mode}_bs${ACTIVE_BS}_s${STEPS}_fv"
    echo "[OOM 自适应] bs=${BATCH_SIZE} 显存不足，自动降为 bs=${ACTIVE_BS} 重试..."
    run_with_gpu_monitor "dirA_${mode}_bs2" \
      python run_train.py \
        --exp-name "${EXP_NAME}" \
        --lora-mode "${mode}" \
        --freeze-vision \
        --batch-size "${ACTIVE_BS}" \
        --num-train-steps "${STEPS}" \
        --peak-lr 1e-4 \
        --log-interval 10 \
        --save-interval "${STEPS}" \
        --overwrite \
        --assets-dir "${ASSETS_DIR}" \
        --checkpoint-dir "${CKPT_DIR}" \
        "${EMBODIMENT_ARGS[@]}"
  elif [[ ${rc} -ne 0 ]]; then
    exit "${rc}"
  fi
done

echo "[2/4] 方向 B：LoRA 数学无损合并导出 Dense JAX + PyTorch，及多后端去噪步数延迟基准"
BOTH_EXP="colab_${EMBODIMENT}_both_bs${ACTIVE_BS}_s${STEPS}_fv"
BOTH_STEP_DIR="$(ls -d "${CKPT_DIR}/${CFG_SUBDIR}/${BOTH_EXP}/"[0-9]* 2>/dev/null | sort -V | tail -n 1)"
echo "定位到 both checkpoint: ${BOTH_STEP_DIR}"

if [[ -n "${BOTH_STEP_DIR}" && -d "${BOTH_STEP_DIR}" ]]; then
  run_with_gpu_monitor "dirB_merge" \
    python eval_and_deploy/merge_lora_to_pytorch.py \
      --checkpoint-dir "${BOTH_STEP_DIR}" \
      --lora-mode both \
      --output-jax-merged "${EXPORT_DIR}/both_jax_merged" \
      --output-pytorch "${EXPORT_DIR}/both_pytorch" \
      --precision bfloat16 \
      "${EMBODIMENT_ARGS[@]}"

  # 1) JAX LoRA 未合并延迟基准
  run_with_gpu_monitor "dirB_bench_jax_lora" \
    python eval_and_deploy/benchmark_inference.py \
      --checkpoint-dir "${BOTH_STEP_DIR}" \
      --lora-mode both \
      --num-steps-list 10 5 3 1 \
      --warmup 3 --iters 15 \
      --label jax_lora \
      --output-dir "${EVAL_DIR}/benchmark" \
      "${EMBODIMENT_ARGS[@]}"

  # 2) JAX Merged Dense 延迟基准（验证零 LoRA 额外开销）
  run_with_gpu_monitor "dirB_bench_jax_merged" \
    python eval_and_deploy/benchmark_inference.py \
      --checkpoint-dir "${EXPORT_DIR}/both_jax_merged" \
      --merged-dense \
      --num-steps-list 10 5 3 1 \
      --warmup 3 --iters 15 \
      --label jax_merged \
      --output-dir "${EVAL_DIR}/benchmark" \
      "${EMBODIMENT_ARGS[@]}"

  # 3) PyTorch Eager 延迟基准
  run_with_gpu_monitor "dirB_bench_pt_eager" \
    python eval_and_deploy/benchmark_inference.py \
      --checkpoint-dir "${EXPORT_DIR}/both_pytorch" \
      --pytorch-compile-mode none \
      --num-steps-list 10 5 3 1 \
      --warmup 3 --iters 15 \
      --label pt_eager \
      --output-dir "${EVAL_DIR}/benchmark" \
      "${EMBODIMENT_ARGS[@]}"

  # 4) PyTorch torch.compile (reduce-overhead) 延迟基准（失败不中断整体流程）
  run_with_gpu_monitor "dirB_bench_pt_compile" \
    python eval_and_deploy/benchmark_inference.py \
      --checkpoint-dir "${EXPORT_DIR}/both_pytorch" \
      --pytorch-compile-mode reduce-overhead \
      --num-steps-list 10 5 3 1 \
      --warmup 3 --iters 15 \
      --label pt_compile \
      --output-dir "${EVAL_DIR}/benchmark" \
      "${EMBODIMENT_ARGS[@]}" || echo "[警告] pt_compile 基准失败，跳过继续。"
fi

echo "[3/4] 汇总 GPU 监控峰值与实验产物..."
python - << 'PYEOF'
import csv, glob, os
log_dir = os.environ.get("LOG_DIR", "/content/drive/MyDrive/pi05_project/experiment_logs")
print("\n=== GPU 监控统计汇总 ===")
print("| 阶段 | 采样点 | 峰值显存 (MiB) | 平均显存 (MiB) | 平均 GPU 利用率 (%) | 峰值功耗 (W) | 最高温度 (C) |")
print("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
for path in sorted(glob.glob(os.path.join(log_dir, "gpu_*.csv"))):
    tag = os.path.basename(path)[4:-4]
    mems, utils, pows, temps = [], [], [], []
    with open(path, newline="") as f:
        reader = csv.reader(f)
        header = next(reader, None)
        for row in reader:
            if len(row) < 7:
                continue
            try:
                utils.append(float(row[1].replace("%", "").strip()))
                mems.append(float(row[3].replace("MiB", "").strip()))
                pows.append(float(row[5].replace("W", "").strip()))
                temps.append(float(row[6].strip()))
            except ValueError:
                pass
    if mems:
        print(f"| `{tag}` | {len(mems)} | {max(mems):.0f} | {sum(mems)/len(mems):.0f} | {sum(utils)/len(utils):.1f} | {max(pows):.1f} | {max(temps):.0f} |")
PYEOF

echo "[4/4] 全部实验执行完毕！"
echo "ALL_EXPERIMENTS_DONE" | tee -a "${LOG_DIR}/status.log"
