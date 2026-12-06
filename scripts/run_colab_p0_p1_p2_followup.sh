#!/usr/bin/env bash
# Colab L4 一键补齐脚本：P0 (100帧三距离检验) + P1 (st0 step 5,000 50局) + P2 (st0/st1 s9999 各加评 100 局凑满 150 局)
# 预计总耗时：L4 约 2.5 小时，全部只读已有 Google Drive checkpoints，不做重训。

set -euo pipefail

PROJECT_DIR="/content/work/pi0.5forMyOwnStudy"
DRIVE_ROOT="${DRIVE_ROOT:-/content/drive/MyDrive/pi05_project}"
CKPT_BASE="${DRIVE_ROOT}/checkpoints/pi05_aloha_sim_transfer_cube"
ST0_ROOT="${CKPT_BASE}/official_transfer_cube_both_bs8_s10000_h50_fv"
ST1_ROOT="${CKPT_BASE}/official_transfer_cube_both_bs8_s10000_h50_fv_st1"
OUT_DIR="${DRIVE_ROOT}/eval_outputs/aloha_p0_p1_p2_followup"
LOG_DIR="${OUT_DIR}/logs"
mkdir -p "${OUT_DIR}" "${LOG_DIR}"

PI05_PY="/content/pi05_venv/bin/python"
ALOHA_PY="/content/aloha_venv/bin/python"

# 若新开的 Colab 实例尚未搭建虚拟环境，自动补装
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
echo "P0 + P1 + P2 一键评测与诊断启动"
echo "  GPU: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -n 1)"
echo "  ST0_ROOT: ${ST0_ROOT}"
echo "  ST1_ROOT: ${ST1_ROOT}"
echo "  OUT_DIR : ${OUT_DIR}"
echo "============================================================"

# 核对所需 checkpoints 存在性
for p in "${ST0_ROOT}/2500" "${ST1_ROOT}/2500" "${ST0_ROOT}/9999" "${ST1_ROOT}/9999"; do
  if [[ ! -d "${p}" ]]; then
    echo "[错误] 缺少必需 checkpoint: ${p}"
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

run_eval_pair() {
  local label="$1"
  local ckpt_path="$2"
  local use_state="$3"
  local episodes="$4"
  local seed="$5"
  local port=8018

  if [[ -f "${OUT_DIR}/${label}/eval_summary.json" ]]; then
    echo "[跳过已完成] ${OUT_DIR}/${label}/eval_summary.json 已存在"
    return 0
  fi

  echo "------------------------------------------------------------"
  echo "[评测启动] ${label} | ckpt=${ckpt_path} | state=${use_state} | n=${episodes} | seed=${seed}"
  echo "------------------------------------------------------------"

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
      --num-episodes "${episodes}" \
      --max-steps 300 \
      --replan-steps 10 \
      --save-video-mode none \
      --seed "${seed}" \
      --output-dir "${OUT_DIR}/${label}" 2>&1 | tee "${LOG_DIR}/eval_${label}.log"
  else
    echo "[错误] 策略服务启动超时，详见 ${LOG_DIR}/srv_${label}.log"
    tail -n 40 "${LOG_DIR}/srv_${label}.log" || true
    kill "${spid}" 2>/dev/null || true
    exit 3
  fi

  kill "${spid}" 2>/dev/null || true
  wait "${spid}" 2>/dev/null || true
  sync
}

# ============================================================
# Stage 0 (P0): 100 帧“保持不动”三距离诊断 (~8-10 分钟)
# ============================================================
if [[ ! -f "${OUT_DIR}/p0_state_copy_diagnosis.json" ]]; then
  echo ">>> [P0] 启动 100 帧三距离检验 (st0 s2500 vs st1 s2500)..."
  "${PI05_PY}" eval_and_deploy/diagnose_state_copy_shortcut.py \
    --st0-ckpt "${ST0_ROOT}/2500" \
    --st1-ckpt "${ST1_ROOT}/2500" \
    --num-frames 100 \
    --num-steps 10 \
    --output-dir "${OUT_DIR}" 2>&1 | tee "${LOG_DIR}/p0_diagnosis.log"
  sync
else
  echo "[跳过已完成] ${OUT_DIR}/p0_state_copy_diagnosis.json 已存在"
fi

# ============================================================
# Stage 1 (P1): 补评 st0 step 5,000 (50 局, seed=7, ~30 分钟)
# ============================================================
if [[ -d "${ST0_ROOT}/5000" ]]; then
  run_eval_pair "p1_st0_s5000_n50_seed7" "${ST0_ROOT}/5000" 0 50 7
else
  echo "[警告] Drive 上未找到 ${ST0_ROOT}/5000，跳过 P1！"
fi

# ============================================================
# Stage 2 (P2): 加强版加评 st0/st1 s9999 各 100 局 (seed=11, 合计 ~2 小时)
# ============================================================
run_eval_pair "p2_st0_s9999_n100_seed11" "${ST0_ROOT}/9999" 0 100 11
run_eval_pair "p2_st1_s9999_n100_seed11" "${ST1_ROOT}/9999" 1 100 11

# ============================================================
# Stage 3: 合并 50 局 (seed=7) + 100 局 (seed=11) = 150 局精确统计汇总
# ============================================================
"${PI05_PY}" - <<PY
import json, math
from pathlib import Path
from scipy.stats import fisher_exact, binomtest

out_dir = Path("${OUT_DIR}")
repo_dir = Path("${PROJECT_DIR}")

def wilson(k, n, z=1.959963984540054):
    p = k / n
    den = 1 + z*z/n
    center = (p + z*z/(2*n)) / den
    half = z * math.sqrt((p*(1-p) + z*z/(4*n)) / n) / den
    return [round(max(0.0, center - half) * 100, 2), round(min(1.0, center + half) * 100, 2)]

st0_50 = json.loads((repo_dir / "results/aloha_official_transfer_cube_st0/s9999/eval_summary.json").read_text())
st1_50 = json.loads((repo_dir / "results/aloha_official_transfer_cube_st1/s9999/eval_summary.json").read_text())
st0_100 = json.loads((out_dir / "p2_st0_s9999_n100_seed11/eval_summary.json").read_text())
st1_100 = json.loads((out_dir / "p2_st1_s9999_n100_seed11/eval_summary.json").read_text())

r0 = list(st0_50["max_rewards"]) + list(st0_100["max_rewards"])
r1 = list(st1_50["max_rewards"]) + list(st1_100["max_rewards"])
assert len(r0) == 150 and len(r1) == 150

ok0 = [x >= 4.0 for x in r0]
ok1 = [x >= 4.0 for x in r1]
g0 = sum(x >= 2.0 for x in r0)
g1 = sum(x >= 2.0 for x in r1)
k0, k1 = sum(ok0), sum(ok1)

both_ok = sum(a and b for a, b in zip(ok0, ok1))
only0 = sum(a and (not b) for a, b in zip(ok0, ok1))
only1 = sum((not a) and b for a, b in zip(ok0, ok1))
both_fail = sum((not a) and (not b) for a, b in zip(ok0, ok1))

fisher_p = float(fisher_exact([[k1, 150 - k1], [k0, 150 - k0]], alternative="two-sided").pvalue)
disc = only0 + only1
mcnemar_p = float(binomtest(min(only0, only1), disc, 0.5, alternative="two-sided").pvalue) if disc > 0 else 1.0

combined = {
    "n_per_arm": 150,
    "seeds": [7, 11],
    "st0_150": {
        "successes": k0,
        "success_rate_pct": round(k0 / 150 * 100, 2),
        "ci95_pct": wilson(k0, 150),
        "grasp_or_better": g0,
        "grasp_pct": round(g0 / 150 * 100, 2),
    },
    "st1_150": {
        "successes": k1,
        "success_rate_pct": round(k1 / 150 * 100, 2),
        "ci95_pct": wilson(k1, 150),
        "grasp_or_better": g1,
        "grasp_pct": round(g1 / 150 * 100, 2),
    },
    "paired_table_150": {
        "both_ok": both_ok,
        "only_st0": only0,
        "only_st1": only1,
        "both_fail": both_fail,
    },
    "fisher_two_sided_p": round(fisher_p, 6),
    "mcnemar_exact_two_sided_p": round(mcnemar_p, 6),
}
(out_dir / "p2_combined_150_summary.json").write_text(json.dumps(combined, indent=2, ensure_ascii=False))
print("=== 150 局合并统计汇总 ===")
print(json.dumps(combined, indent=2, ensure_ascii=False))
PY

sync
echo "P0_P1_P2_FOLLOWUP_ALL_DONE" | tee -a "${OUT_DIR}/status.log"
