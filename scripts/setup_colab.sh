#!/usr/bin/env bash
# Google Colab 实测一键装机脚本（解决 UV_SYSTEM_PYTHON 冲突与全部锁定版本依赖）
# 用法（在 Colab 左下角 Terminal 中执行）：
#   bash /content/work/pi0.5forMyOwnStudy/scripts/setup_colab.sh
# 若需跑 LIBERO 闭环仿真，可加环境变量：
#   WITH_LIBERO=1 bash /content/work/pi0.5forMyOwnStudy/scripts/setup_colab.sh

set -euo pipefail

# 关键：清除 Colab 预置的 uv 环境变量，确保 uv pip 装进独立 venv 而不是系统 Python 3.13
unset UV_SYSTEM_PYTHON || true
unset UV_BREAK_SYSTEM_PACKAGES || true

WORK_DIR="${WORK_DIR:-/content/work}"
VENV_DIR="${VENV_DIR:-/content/pi05_venv}"
DRIVE_ROOT="${DRIVE_ROOT:-/content/drive/MyDrive/pi05_project}"
REPO_BRANCH="${REPO_BRANCH:-colab}"
WITH_LIBERO="${WITH_LIBERO:-0}"
WITH_ALOHA_SIM="${WITH_ALOHA_SIM:-0}"

mkdir -p "${WORK_DIR}"
if [[ -d "/content/drive/MyDrive" ]]; then
  mkdir -p "${DRIVE_ROOT}/assets" "${DRIVE_ROOT}/checkpoints" "${DRIVE_ROOT}/eval_outputs"
  echo "[OK] 检测到 Google Drive 已挂载，项目持久化目录：${DRIVE_ROOT}"
else
  echo "[提示] 未检测到 /content/drive/MyDrive，如需持久化 checkpoint 请先在左侧边栏点击挂载云端硬盘。"
fi

cd "${WORK_DIR}"

if [[ ! -d "${WORK_DIR}/openpi" ]]; then
  if [[ "${WITH_LIBERO}" == "1" ]]; then
    git clone --recurse-submodules https://github.com/Physical-Intelligence/openpi.git
  else
    git clone https://github.com/Physical-Intelligence/openpi.git
  fi
elif [[ "${WITH_LIBERO}" == "1" ]]; then
  git -C "${WORK_DIR}/openpi" submodule update --init --recursive
fi

if [[ ! -d "${WORK_DIR}/pi0.5forMyOwnStudy" ]]; then
  git clone -b "${REPO_BRANCH}" https://github.com/no-bike/pi0.5forMyOwnStudy.git
else
  git -C "${WORK_DIR}/pi0.5forMyOwnStudy" fetch origin "${REPO_BRANCH}" || true
  git -C "${WORK_DIR}/pi0.5forMyOwnStudy" checkout "${REPO_BRANCH}" || true
  git -C "${WORK_DIR}/pi0.5forMyOwnStudy" pull --ff-only origin "${REPO_BRANCH}" || true
fi

pip install -q uv
if [[ ! -d "${VENV_DIR}" ]]; then
  uv venv "${VENV_DIR}" --python 3.11
fi

# shellcheck disable=SC1091
source "${VENV_DIR}/bin/activate"

uv pip install "numpy<2.0.0" "ml-dtypes==0.4.1" "tensorstore==0.1.74"
uv pip install "jax[cuda12]==0.5.3"
uv pip install "torch==2.7.1" "torchvision==0.22.1"
uv pip install "transformers==4.53.2" "huggingface-hub==0.36.0"
uv pip install \
  "flax==0.10.2" "optax==0.2.5" "orbax-checkpoint==0.11.13" "augmax==0.3.4" \
  "beartype==0.19.0" "einops>=0.8.0" "equinox>=0.11.8" "jaxtyping==0.2.36" \
  "sentencepiece>=0.2.0" "tyro>=0.9.5" "wandb>=0.19.1" "tqdm-loggable>=0.2" \
  "polars>=1.30.0" "pandas==2.3.3" "pytest>=8.3.4" "imageio" "imageio-ffmpeg" \
  "ml-collections==1.0.0" "numpydantic==1.8.1" "opencv-python==4.11.0.86" \
  "flatbuffers==25.12.19" "treescope==0.1.11"
uv pip install --no-deps "lerobot @ git+https://github.com/huggingface/lerobot@0cf864870cf29f4738d3ade893e6fd13fbd7cdb5"
# 先正常装 gcsfs 补全 google-auth 等传递依赖，再用 --no-deps 锁死 datasets==3.6.0 避免 fsspec 冲突
uv pip install \
  "pyarrow==22.0.0" "av>=14.2.0" "draccus==0.10.0" \
  "jsonlines" "safetensors" "fsspec==2026.2.0" "gcsfs==2026.2.0" \
  "dill<0.3.9" "multiprocess<0.70.17" "xxhash" "aiohttp"
uv pip install --no-deps "datasets==3.6.0"
uv pip install -e "${WORK_DIR}/openpi/packages/openpi-client"
uv pip install -e "${WORK_DIR}/openpi" --no-deps

# 覆盖安装 OpenPI PyTorch 推理必需的 transformers_replace 补丁（支持 π0.5 adaRMSNorm）
SITE_PKGS="$(python -c 'import site; print(site.getsitepackages()[0])')"
cp -r "${WORK_DIR}/openpi/src/openpi/models_pytorch/transformers_replace/"* "${SITE_PKGS}/transformers/"

if [[ "${WITH_LIBERO}" == "1" ]]; then
  echo "[可选] 正在独立虚拟环境 /content/libero_venv (Python 3.8) 中安装 LIBERO 仿真依赖（与训练环境完全隔离）..."
  apt-get update -qq && apt-get install -y -qq \
    libosmesa6-dev libegl1 libglew-dev libglfw3-dev libgles2-mesa-dev >/dev/null 2>&1 || true
  mkdir -p /usr/share/glvnd/egl_vendor.d
  echo '{"file_format_version" : "1.0.0", "ICD" : { "library_path" : "libEGL_nvidia.so.0" }}' \
    > /usr/share/glvnd/egl_vendor.d/10_nvidia.json

  LIBERO_VENV="/content/libero_venv"
  if [[ ! -d "${LIBERO_VENV}" ]]; then
    uv venv "${LIBERO_VENV}" --python 3.8
  fi
  VIRTUAL_ENV="${LIBERO_VENV}" uv pip install --python "${LIBERO_VENV}/bin/python" \
    -r "${WORK_DIR}/openpi/examples/libero/requirements.txt" \
    -r "${WORK_DIR}/openpi/third_party/libero/requirements.txt" \
    --extra-index-url https://download.pytorch.org/whl/cu113 --index-strategy=unsafe-best-match
  VIRTUAL_ENV="${LIBERO_VENV}" uv pip install --python "${LIBERO_VENV}/bin/python" \
    -e "${WORK_DIR}/openpi/packages/openpi-client"
  VIRTUAL_ENV="${LIBERO_VENV}" uv pip install --python "${LIBERO_VENV}/bin/python" \
    -e "${WORK_DIR}/openpi/third_party/libero" --no-deps
  echo "${WORK_DIR}/openpi/third_party/libero" > "${LIBERO_VENV}/lib/python3.8/site-packages/libero_src.pth"

  # 预写 LIBERO 配置文件，防止首次 import 触发交互式 input() 卡死
  mkdir -p /tmp/libero
  cat <<LIBERO_EOF > /tmp/libero/config.yaml
benchmark_root: ${WORK_DIR}/openpi/third_party/libero/libero/libero
bddl_files: ${WORK_DIR}/openpi/third_party/libero/libero/libero/bddl_files
init_states: ${WORK_DIR}/openpi/third_party/libero/libero/libero/init_files
datasets: ${WORK_DIR}/openpi/third_party/libero/libero/datasets
assets: ${WORK_DIR}/openpi/third_party/libero/libero/libero/assets
LIBERO_EOF
  echo "[OK] LIBERO 独立环境就绪：${LIBERO_VENV}"
fi

if [[ "${WITH_ALOHA_SIM}" == "1" ]]; then
  echo "[可选] 正在独立虚拟环境 /content/aloha_venv (Python 3.11) 中安装 ALOHA-Sim 仿真依赖..."
  ALOHA_VENV="/content/aloha_venv"
  if [[ ! -d "${ALOHA_VENV}" ]]; then
    uv venv "${ALOHA_VENV}" --python 3.11
  fi
  VIRTUAL_ENV="${ALOHA_VENV}" uv pip install --python "${ALOHA_VENV}/bin/python" \
    "numpy<2.0.0" "mujoco>=3.1.0" "dm-control" "gymnasium==0.29.1" "gym-aloha" \
    "imageio" "imageio-ffmpeg" "tqdm"
  VIRTUAL_ENV="${ALOHA_VENV}" uv pip install --python "${ALOHA_VENV}/bin/python" \
    -e "${WORK_DIR}/openpi/packages/openpi-client"
  echo "[OK] ALOHA-Sim 独立环境就绪：${ALOHA_VENV}"
fi

python -c "import jax, torch; print('JAX:', jax.default_backend(), jax.devices()); print('Torch CUDA:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none')"
echo "============================================================"
echo "环境就绪！后续激活命令: source ${VENV_DIR}/bin/activate"
echo "============================================================"
