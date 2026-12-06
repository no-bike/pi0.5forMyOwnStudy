#!/usr/bin/env bash
# Colab L4 方案甲全自动一键脚本（严格按 12 号文件第 8 节执行，预计总耗时 ~12.5 小时）：
#   Stage 1 (~10.2 小时)：以全新实验名 official_transfer_cube_both_bs8_s10000_h50_fv_st0_retrain 完整重训 st0 (10,000 步, seed=42)
#                         并自动评测 2500 / 5000 / 7500 / 9999 四个里程碑（各 50 局, seed=7, 记录 stage_reach_step）
#   Stage 2 (~15 分钟)  ：对 st0_retrain 四个 checkpoint (2500/5000/7500/9999) 运行 12 号文件 4.1 动作块 + 状态替换诊断
#   Stage 3 (~2 小时)   ：对 st0_retrain s9999 与 st1 s9999 各加评 100 局（seed=11, max_steps=300），合计每组 150 局
#   Stage 4 (<10 秒)    ：自动合并 seed=7 (50局) + seed=11 (100局) = 150 vs 150 局配对 McNemar / Fisher 精确检验汇总
#
# 安全保障：
#   - 使用全新 EXP_NAME（..._st0_retrain），绝不触碰或覆盖第一次运行 st0 的任何结果目录或 JSON；
#   - 每个阶段均检查已有产物文件，支持断线后安全续跑（Stage 1 续跑传 RESUME_ST0=1）。

set -euo pipefail

PROJECT_DIR="/content/work/pi0.5forMyOwnStudy"
DRIVE_ROOT="${DRIVE_ROOT:-/content/drive/MyDrive/pi05_project}"

# 预检 0：在任何 mkdir 之前强制校验 Google Drive 已真正挂载（防止在本地盘造出假目录）
mountpoint -q /content/drive 2>/dev/null || { echo "[错误] Google Drive 未挂载（mountpoint -q /content/drive 失败），已中止！"; exit 45; }
[[ -d "/content/drive/MyDrive" ]] || { echo "[错误] /content/drive/MyDrive 不存在，已中止！"; exit 45; }

cd "${PROJECT_DIR}"

# 预检 1：确认 GPU 型号与显存、仓库参考 JSON 存在、Drive 空间充足
GPU_INFO="$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -n 1)"
GPU_MEM_MB="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n 1 | xargs)"
if (( GPU_MEM_MB < 22000 )); then
  echo "[错误] GPU 显存不足 (${GPU_INFO})，需要 L4/A100 (>=22GB)！"
  exit 42
fi

for req_json in \
  "${PROJECT_DIR}/results/aloha_official_transfer_cube_st1/s9999/eval_summary.json" \
  "${PROJECT_DIR}/results/aloha_official_transfer_cube_st0/s9999/eval_summary.json"; do
  if [[ ! -f "${req_json}" ]]; then
    echo "[错误] 仓库缺少第 4 阶段所需参考文件: ${req_json}（请先 git pull 更新仓库）"
    exit 46
  fi
done

CKPT_BASE="${DRIVE_ROOT}/checkpoints/pi05_aloha_sim_transfer_cube"
ST0_EXP="official_transfer_cube_both_bs8_s10000_h50_fv_st0_retrain"
ST0_ROOT="${CKPT_BASE}/${ST0_EXP}"
ST1_ROOT="${CKPT_BASE}/official_transfer_cube_both_bs8_s10000_h50_fv_st1"

for s in 2500 5000 7500 9999; do
  if [[ ! -d "${ST1_ROOT}/${s}" ]]; then
    echo "[错误] 缺少 st1 checkpoint: ${ST1_ROOT}/${s}"
    exit 2
  fi
done

ST1_KB="$(du -sk "${ST1_ROOT}" | awk '{print $1}')"
AVAIL_KB="$(df -k /content/drive | tail -n 1 | awk '{print $4}')"
NEED_KB=$((ST1_KB + 5242880))
echo "[预检通过] GPU=${GPU_INFO} | st1_size=${ST1_KB}KB | Drive_avail=${AVAIL_KB}KB | need>=${NEED_KB}KB"
if (( AVAIL_KB < NEED_KB )); then
  echo "[错误] Google Drive 剩余空间不足以保存 4 个新 checkpoint + 5GB 余量！"
  exit 47
fi

EVAL_ROOT="${DRIVE_ROOT}/eval_outputs/aloha_official_transfer_cube"
OUT_DIR="${DRIVE_ROOT}/eval_outputs/aloha_planA_st0_retrain_150"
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
echo "方案甲全自动编排启动（12 号文件第 8 节）"
echo "  GPU: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -n 1)"
echo "  ST0_RETRAIN: ${ST0_ROOT}"
echo "  ST1_ROOT   : ${ST1_ROOT}"
echo "  OUT_DIR    : ${OUT_DIR}"
echo "============================================================"

if [[ ! -d "${ST1_ROOT}/9999" ]]; then
  echo "[错误] 缺少 st1 s9999 checkpoint: ${ST1_ROOT}/9999"
  exit 2
fi

# ============================================================
# Stage 1: 重训 st0_retrain (10,000 步) + 自动 4x50 局评测 (seed=7)
# ============================================================
ST0_S9999_50_JSON="${EVAL_ROOT}/${ST0_EXP}_s9999_n50_rp10_ns10/eval_summary.json"
if [[ -f "${ST0_S9999_50_JSON}" && -d "${ST0_ROOT}/9999" ]]; then
  echo "[Stage 1 跳过] st0_retrain 训练与 4x50 局评测已完成: ${ST0_S9999_50_JSON}"
else
  echo ">>> [Stage 1/4] 启动 st0_retrain (bs=8 x 10,000, seed=42, discrete_state_input=0) + 4x50 局评测..."
  RESUME_FLAG=0
  if ls -d "${ST0_ROOT}/"[0-9]* >/dev/null 2>&1; then
    echo "  检测到 ${ST0_ROOT} 已有部分步数目录，自动开启 RESUME=1 断点续训！"
    RESUME_FLAG=1
  fi
  EXP_NAME="${ST0_EXP}" \
  DISCRETE_STATE_INPUT=0 \
  BATCH_SIZE=8 \
  NUM_STEPS=10000 \
  SAVE_INTERVAL=2500 \
  EVAL_EPISODES=50 \
  RESUME="${RESUME_FLAG}" \
  bash scripts/run_colab_aloha_official_recipe.sh 2>&1 | tee "${LOG_DIR}/stage1_st0_retrain.log"
  sync
fi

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
# Stage 2: 同批 100 帧完整 8 臂（4 个 st0_retrain + 4 个 st1）动作块 + 状态替换对照诊断
# ============================================================
if [[ ! -f "${OUT_DIR}/st0_vs_st1_8arm_diag1/diag1_action_chunk_and_state_swap.json" ]]; then
  echo ">>> [Stage 2/4] 启动完整 8 臂（st0_retrain x4 + st1 x4）同批 100 帧动作块 + 状态替换诊断..."
  mkdir -p "${OUT_DIR}/st0_vs_st1_8arm_diag1"
  "${PI05_PY}" eval_and_deploy/diagnose_state_copy_shortcut.py \
    --arm "st0r_s2500=${ST0_ROOT}/2500=0" \
    --arm "st0r_s5000=${ST0_ROOT}/5000=0" \
    --arm "st0r_s7500=${ST0_ROOT}/7500=0" \
    --arm "st0r_s9999=${ST0_ROOT}/9999=0" \
    --arm "st1_s2500=${ST1_ROOT}/2500=1" \
    --arm "st1_s5000=${ST1_ROOT}/5000=1" \
    --arm "st1_s7500=${ST1_ROOT}/7500=1" \
    --arm "st1_s9999=${ST1_ROOT}/9999=1" \
    --num-frames 100 \
    --num-steps 10 \
    --output-dir "${OUT_DIR}/st0_vs_st1_8arm_diag1" 2>&1 | tee "${LOG_DIR}/stage2_8arm_diag1.log"
  sync
else
  echo "[Stage 2 跳过] 8 臂动作块诊断已完成"
fi

# ============================================================
# Stage 3: 两组 s9999 各加评 100 局（seed=11, max_steps=300），合计每组 150 局
# ============================================================
run_eval_100() {
  local label="$1"
  local ckpt_path="$2"
  local use_state="$3"
  local port=8021

  if [[ -f "${OUT_DIR}/${label}/eval_summary.json" ]]; then
    echo "[Stage 3 跳过已完成] ${OUT_DIR}/${label}/eval_summary.json"
    return 0
  fi

  echo ">>> [Stage 3/4] 启动 100 局加评: ${label} (seed=11, state=${use_state})..."
  local srv_args=(
    eval_and_deploy/serve_lora_policy.py
    --checkpoint-dir "${ckpt_path}"
    --lora-mode both
    --embodiment aloha_sim_transfer_cube
    --action-horizon 50
    --num-steps 10
    --port "${port}"
  )
  if [[ "${use_state}" == "1" ]]; then
    srv_args+=(--discrete-state-input)
  fi

  "${PI05_PY}" "${srv_args[@]}" > "${LOG_DIR}/srv_${label}.log" 2>&1 &
  local spid=$!

  if wait_for_port "${port}"; then
    "${ALOHA_PY}" eval_and_deploy/eval_aloha_sim.py \
      --exp-label "${label}" \
      --host 127.0.0.1 \
      --port "${port}" \
      --obs-format aloha_official \
      --task "gym_aloha/AlohaTransferCube-v0" \
      --prompt "Transfer cube" \
      --num-episodes 100 \
      --max-steps 300 \
      --replan-steps 10 \
      --save-video-mode none \
      --seed 11 \
      --output-dir "${OUT_DIR}/${label}" 2>&1 | tee "${LOG_DIR}/eval_${label}.log"
  else
    echo "[错误] 策略服务启动超时: ${LOG_DIR}/srv_${label}.log"
    tail -n 40 "${LOG_DIR}/srv_${label}.log" || true
    kill "${spid}" 2>/dev/null || true
    exit 3
  fi

  kill "${spid}" 2>/dev/null || true
  wait "${spid}" 2>/dev/null || true
  sync
}

run_eval_100 "p2_st0_retrain_s9999_n100_seed11" "${ST0_ROOT}/9999" 0
run_eval_100 "p2_st1_s9999_n100_seed11" "${ST1_ROOT}/9999" 1

# ============================================================
# Stage 4: 合并 seed=7 (50局) + seed=11 (100局) = 150 vs 150 局精确统计
# ============================================================
"${PI05_PY}" - <<PY
import json, math
from pathlib import Path
from scipy.stats import fisher_exact, binomtest

out_dir = Path("${OUT_DIR}")
eval_root = Path("${EVAL_ROOT}")
repo_dir = Path("${PROJECT_DIR}")
st0_exp = "${ST0_EXP}"

def wilson(k, n, z=1.959963984540054):
    p = k / n
    den = 1 + z*z/n
    center = (p + z*z/(2*n)) / den
    half = z * math.sqrt((p*(1-p) + z*z/(4*n)) / n) / den
    return [round(max(0.0, center - half) * 100, 2), round(min(1.0, center + half) * 100, 2)]

st0r_50 = json.loads((eval_root / f"{st0_exp}_s9999_n50_rp10_ns10/eval_summary.json").read_text())
st0r_100 = json.loads((out_dir / "p2_st0_retrain_s9999_n100_seed11/eval_summary.json").read_text())
st1_50 = json.loads((repo_dir / "results/aloha_official_transfer_cube_st1/s9999/eval_summary.json").read_text())
st1_100 = json.loads((out_dir / "p2_st1_s9999_n100_seed11/eval_summary.json").read_text())
st0_orig_50 = json.loads((repo_dir / "results/aloha_official_transfer_cube_st0/s9999/eval_summary.json").read_text())

r0 = list(st0r_50["max_rewards"]) + list(st0r_100["max_rewards"])
r1 = list(st1_50["max_rewards"]) + list(st1_100["max_rewards"])
assert len(r0) == 150 and len(r1) == 150

ok0 = [x >= 4.0 for x in r0]
ok1 = [x >= 4.0 for x in r1]
k0, k1 = sum(ok0), sum(ok1)
g0, g1 = sum(x >= 2.0 for x in r0), sum(x >= 2.0 for x in r1)

both_ok = sum(a and b for a, b in zip(ok0, ok1))
only0 = sum(a and (not b) for a, b in zip(ok0, ok1))
only1 = sum((not a) and b for a, b in zip(ok0, ok1))
both_fail = sum((not a) and (not b) for a, b in zip(ok0, ok1))

fisher_p = float(fisher_exact([[k1, 150 - k1], [k0, 150 - k0]], alternative="two-sided").pvalue)
disc = only0 + only1
mcnemar_p = float(binomtest(min(only0, only1), disc, 0.5, alternative="two-sided").pvalue) if disc > 0 else 1.0

# 也附报 seed=7 前 50 局的 st0_retrain vs st0_orig 独立重复对比
summary = {
    "n_per_arm": 150,
    "seeds": [7, 11],
    "st0_retrain_150": {
        "seed7_50_successes": st0r_50["total_successes"],
        "seed11_100_successes": st0r_100["total_successes"],
        "total_successes": k0,
        "success_rate_pct": round(k0 / 150 * 100, 2),
        "ci95_pct": wilson(k0, 150),
        "grasp_or_better": g0,
        "grasp_pct": round(g0 / 150 * 100, 2),
    },
    "st1_150": {
        "seed7_50_successes": st1_50["total_successes"],
        "seed11_100_successes": st1_100["total_successes"],
        "total_successes": k1,
        "success_rate_pct": round(k1 / 150 * 100, 2),
        "ci95_pct": wilson(k1, 150),
        "grasp_or_better": g1,
        "grasp_pct": round(g1 / 150 * 100, 2),
    },
    "st0_orig_run1_reference_n50": {
        "seed7_50_successes": st0_orig_50["total_successes"],
        "success_rate_pct": st0_orig_50["success_rate_pct"],
    },
    "paired_table_150": {
        "both_ok": both_ok,
        "only_st0_retrain": only0,
        "only_st1": only1,
        "both_fail": both_fail,
    },
    "fisher_two_sided_p": round(fisher_p, 6),
    "mcnemar_exact_two_sided_p": round(mcnemar_p, 6),
}
(out_dir / "planA_combined_150_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
print("=== 方案甲 150 vs 150 合并统计汇总 ===")
print(json.dumps(summary, indent=2, ensure_ascii=False))
PY

sync
echo "PLANA_ST0_RETRAIN_150_ALL_DONE" | tee -a "${OUT_DIR}/status.log"
