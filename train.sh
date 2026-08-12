#!/usr/bin/env bash
set -euo pipefail

# --- Dataset ---
DATASET_REPO_ID="pack_socks.black.M.pair_s0s1s2.300s.20260212.batch.1"
DATASET_ROOT="/mnt/workspace/datf/lerobot/anyverse_human_data_record/arxx5_bimanual/pack_socks_v3.0/pack_socks.black.M.pair_s0s1s2.300s.20260212.batch.1"

# --- Policy ---
POLICY_TYPE="pi05"
POLICY_PRETRAINED_PATH="/mnt/workspace/datf/weights/pi05_base"
POLICY_PUSH_TO_HUB="false"
POLICY_DEVICE="cuda"
POLICY_DTYPE="bfloat16"
POLICY_COMPILE_MODEL="true"
POLICY_GRADIENT_CHECKPOINTING="true"
POLICY_TRAIN_EXPERT_ONLY="true"
POLICY_OPTIMIZER_LR="2.5e-5"
POLICY_SCHEDULER_WARMUP_STEPS="1000"
POLICY_SCHEDULER_DECAY_STEPS="10000"
POLICY_SCHEDULER_DECAY_LR="2.5e-6"

# --- Training ---
OUTPUT_DIR="/mnt/workspace/datf/lerobot/outputs/pi05_pack_socks_pair_s0s1s2_10k"
JOB_NAME="pi05_pack_socks_pair_expert_only_10k"
STEPS="10000"
SAVE_FREQ="2000"
LOG_FREQ="100"
BATCH_SIZE="16"
NUM_WORKERS="4"

# Dataset image keys already match pi05_base's input_features (head / left_wrist / right_wrist),
# so no rename_map is needed. Setting one would shift the batch keys away from image_features
# and trigger "All image features are missing from the batch".

# --- Run ---
cd /mnt/workspace/datf/lerobot
source .venv/bin/activate

lerobot-train \
  --wandb.enable=true \
  --dataset.repo_id="${DATASET_REPO_ID}" \
  --dataset.root="${DATASET_ROOT}" \
  --policy.type="${POLICY_TYPE}" \
  --policy.pretrained_path="${POLICY_PRETRAINED_PATH}" \
  --policy.push_to_hub="${POLICY_PUSH_TO_HUB}" \
  --output_dir="${OUTPUT_DIR}" \
  --job_name="${JOB_NAME}" \
  --steps="${STEPS}" \
  --log_freq="${LOG_FREQ}" \
  --save_freq="${SAVE_FREQ}" \
  --batch_size="${BATCH_SIZE}" \
  --num_workers="${NUM_WORKERS}" \
  --policy.device="${POLICY_DEVICE}" \
  --policy.dtype="${POLICY_DTYPE}" \
  --policy.compile_model="${POLICY_COMPILE_MODEL}" \
  --policy.gradient_checkpointing="${POLICY_GRADIENT_CHECKPOINTING}" \
  --policy.train_expert_only="${POLICY_TRAIN_EXPERT_ONLY}" \
  --policy.optimizer_lr="${POLICY_OPTIMIZER_LR}" \
  --policy.scheduler_warmup_steps="${POLICY_SCHEDULER_WARMUP_STEPS}" \
  --policy.scheduler_decay_steps="${POLICY_SCHEDULER_DECAY_STEPS}"
