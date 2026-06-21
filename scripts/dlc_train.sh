#!/usr/bin/env bash
# DLC 多机多卡 LeRobot 训练启动脚本（PyTorch + Hugging Face Accelerate）
#
# 与 openpi_train_dlc.sh 的差异：
#   - OpenPI 使用 JAX，直接运行 scripts/train.py，需设置 XLA_* 环境变量
#   - LeRobot 使用 PyTorch，通过 accelerate launch 启动 lerobot-train（DDP 多机多卡）
#
# DLC 会自动注入 MASTER_ADDR / MASTER_PORT / WORLD_SIZE / RANK / NPROC_PER_NODE，
# 请勿硬编码节点 IP 或 rank。详见：
# https://help.aliyun.com/zh/pai/user-guide/general-environment-variables
#
# Usage:
#   bash scripts/dlc_train.sh <config_path> <YOUR_USER_DIR> <YOUR_WANDB_API_KEY> [extra lerobot-train args...]
#
# Example (DLC 启动命令):
#   bash scripts/dlc_train.sh \
#     train_configs/fold_garments/pi05_fold_garments_test_0620.yaml \
#     datf \
#     YOUR_WANDB_API_KEY

set -euo pipefail

if [[ $# -lt 3 ]]; then
  echo "错误: 脚本至少需要 3 个参数" >&2
  echo "用法: $0 <CONFIG_PATH> <YOUR_USER_DIR> <YOUR_WANDB_API_KEY> [extra lerobot-train args...]" >&2
  echo "示例: $0 train_configs/fold_garments/pi05_fold_garments_test_0620.yaml datf YOUR_WANDB_API_KEY" >&2
  exit 1
fi

CONFIG_PATH="$1"
YOUR_USER_DIR="$2"
YOUR_WANDB_API_KEY="$3"
shift 3

PROJECT_DIR="/mnt/workspace/${YOUR_USER_DIR}/lerobot"
cd "${PROJECT_DIR}" || {
  echo "错误: 无法进入目录 ${PROJECT_DIR}" >&2
  exit 1
}

# DLC/SLS 有时采集不到容器 stdout（连本脚本的 echo 都不显示）。
# 将 stdout/stderr 同时 tee 到挂载盘，容器内: tail -f outputs/dlc_logs/<最新>.log
RANK_ID="${RANK:-0}"
DLC_LOG_DIR="${PROJECT_DIR}/outputs/dlc_logs"
mkdir -p "${DLC_LOG_DIR}"
DLC_LOG_FILE="${DLC_LOG_DIR}/$(date +%Y%m%d_%H%M%S)_rank${RANK_ID}_$$.log"
exec > >(tee -a "${DLC_LOG_FILE}") 2>&1
echo "DLC mirror log: ${DLC_LOG_FILE}"

# 显存碎片优化
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1

# --- 网络 / NCCL（PyTorch 分布式，非 JAX XLA）---
export NCCL_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME:-eth0}"
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"

# 多数据集 + DataLoader worker + 视频解码，默认 1024 文件描述符不够
ulimit -n 1048576 2>/dev/null || ulimit -n 65536 2>/dev/null || ulimit -n "$(ulimit -Hn)" 2>/dev/null || true
# NCCL topology search 在 stack=unlimited 时可能 SIGSEGV（见 NCCL troubleshooting）
ulimit -s 10240 2>/dev/null || true

echo ""
echo "bash script start (lerobot DLC multi-node training)"

echo "Installing uv..."
pip install uv -i https://mirrors.cloud.aliyuncs.com/pypi/simple --trusted-host mirrors.cloud.aliyuncs.com

# --- HuggingFace 缓存：每个 DLC worker（节点）独立目录，避免多节点写竞争 ---
# RANK 由 DLC 注入，表示当前节点 index（0 = master）
HF_CACHE_ROOT="/tmp/.hf_cache"
export HF_DATASETS_CACHE="${HF_CACHE_ROOT}/rank_${RANK_ID}"
export HF_HOME="${HF_CACHE_ROOT}/rank_${RANK_ID}"
mkdir -p "${HF_DATASETS_CACHE}"
echo "RANK (node): ${RANK_ID}, HF_DATASETS_CACHE: ${HF_DATASETS_CACHE}"

if [[ ! -f ".venv/bin/activate" ]]; then
  echo "错误: 虚拟环境 .venv 不存在，请先在项目目录执行 uv sync" >&2
  exit 1
fi

# shellcheck disable=SC1091
source .venv/bin/activate

export WANDB_API_KEY="${YOUR_WANDB_API_KEY}"
uv run --no-sync wandb login
export WANDB_MODE="${WANDB_MODE:-online}"

echo "Config Path: ${CONFIG_PATH}"

# --- DLC 分布式环境变量 ---
# WORLD_SIZE: 节点总数（含 master）；NPROC_PER_NODE: 每节点 GPU 数
NUM_MACHINES="${WORLD_SIZE:-1}"
MACHINE_RANK="${RANK:-0}"

if [[ -z "${NPROC_PER_NODE:-}" ]]; then
  if command -v nvidia-smi >/dev/null 2>&1; then
    NPROC_PER_NODE="$(nvidia-smi -L 2>/dev/null | wc -l | tr -d ' ')"
  fi
  NPROC_PER_NODE="${NPROC_PER_NODE:-1}"
fi

TOTAL_PROCESSES=$((NUM_MACHINES * NPROC_PER_NODE))
MIXED_PRECISION="${MIXED_PRECISION:-bf16}"

# 单机多卡：禁用 IB/RoCE，走 NVLink/P2P 或 Socket。DLC 默认会探测 erdma，初始化时易 SIGSEGV。
# 多机训练：保留 IB（DLC 注入 NCCL_IB_HCA 等），勿在此处默认 NCCL_IB_DISABLE=1。
if [[ "${NUM_MACHINES}" -eq 1 && "${NPROC_PER_NODE}" -ge 2 ]]; then
  export NCCL_IB_DISABLE="${NCCL_IB_DISABLE:-1}"
  export NCCL_CUMEM_HOST_ENABLE="${NCCL_CUMEM_HOST_ENABLE:-0}"
  echo "Single-node NCCL: NCCL_IB_DISABLE=${NCCL_IB_DISABLE}, NCCL_CUMEM_HOST_ENABLE=${NCCL_CUMEM_HOST_ENABLE}"
elif [[ "${NUM_MACHINES}" -gt 1 ]]; then
  echo "Multi-node NCCL: NCCL_IB_HCA=${NCCL_IB_HCA:-auto}, NCCL_SOCKET_IFNAME=${NCCL_SOCKET_IFNAME}"
fi

echo "Distributed: num_machines=${NUM_MACHINES}, machine_rank=${MACHINE_RANK}, nproc_per_node=${NPROC_PER_NODE}, total_processes=${TOTAL_PROCESSES}"
if [[ "${NUM_MACHINES}" -gt 1 ]]; then
  echo "MASTER_ADDR=${MASTER_ADDR:-unset}, MASTER_PORT=${MASTER_PORT:-29500}"
fi

# 可选：多机训练前由 rank 0 预计算 norm stats，其他 rank 等待（Anyverse 多数据集）
# 若 yaml 中已配置 dataset.stats_path 且文件存在，可跳过此段。
# if [[ "${NUM_MACHINES}" -gt 1 ]]; then
#   if [[ "${MACHINE_RANK}" = "0" ]]; then
#     echo "Rank 0: computing norm stats..."
#     uv run --no-sync lerobot-compute-anyverse-stats --config_path="${CONFIG_PATH}"
#   else
#     STATS_PATH=$(uv run --no-sync lerobot-compute-anyverse-stats --config_path="${CONFIG_PATH}" --print-output-path | tail -1)
#     echo "Rank ${MACHINE_RANK}: waiting for norm stats at ${STATS_PATH}..."
#     while [[ ! -f "${STATS_PATH}" ]]; do sleep 10; done
#   fi
# fi

echo ""
echo "Start training with accelerate launch..."

ACCELERATE_ARGS=(
  --num_processes="${TOTAL_PROCESSES}"
  --mixed_precision="${MIXED_PRECISION}"
)

if [[ "${TOTAL_PROCESSES}" -ge 2 ]]; then
  # accelerate 要求 --multi_gpu 时 num_processes >= 2；单机单卡应走单进程路径
  ACCELERATE_ARGS+=(
    --multi_gpu
    --num_machines="${NUM_MACHINES}"
    --machine_rank="${MACHINE_RANK}"
  )
  if [[ "${NUM_MACHINES}" -gt 1 ]]; then
    if [[ -z "${MASTER_ADDR:-}" ]]; then
      echo "错误: 多机训练需要 DLC 注入 MASTER_ADDR" >&2
      exit 1
    fi
    ACCELERATE_ARGS+=(
      --main_process_ip="${MASTER_ADDR}"
      --main_process_port="${MASTER_PORT:-29500}"
    )
  fi
else
  echo "Single-process mode (1 GPU): skipping --multi_gpu"
fi

# LeRobot 通过 Accelerate 自动检测分布式环境；effective batch = batch_size × total_processes
accelerate launch "${ACCELERATE_ARGS[@]}" \
  "$(command -v lerobot-train)" \
  --config_path="${CONFIG_PATH}" \
  "$@"
