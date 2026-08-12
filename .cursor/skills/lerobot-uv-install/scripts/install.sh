#!/usr/bin/env bash
# LeRobot uv 环境一键安装（含国内网络加速）
# Usage: ./scripts/install.sh [extras...]
#   ./scripts/install.sh                    # 基础依赖
#   ./scripts/install.sh training core_scripts
#   ./scripts/install.sh all
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../../" && pwd)"
cd "$REPO_ROOT"

FAST_MIRROR="${LEROBOT_UV_FAST_MIRROR:-auto}"  # auto|on|off
EXTRA_ARGS=()

for arg in "$@"; do
  EXTRA_ARGS+=(--extra "$arg")
done

log() { echo "[lerobot-uv-install] $*"; }

# --- Preflight ---
if ! command -v uv >/dev/null 2>&1; then
  log "uv not found, installing..."
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="${HOME}/.local/bin:${PATH}"
fi

log "uv $(uv --version)"
log "python $(python3 --version 2>&1)"
log "repo: $REPO_ROOT"

if ! python3 -c 'import sys; exit(0 if sys.version_info >= (3, 12) else 1)'; then
  echo "ERROR: Python >= 3.12 required" >&2
  exit 1
fi

AVAIL_GB=$(df -BG "$REPO_ROOT" | awk 'NR==2 {gsub(/G/,"",$4); print $4}')
if [ "${AVAIL_GB:-0}" -lt 15 ] 2>/dev/null; then
  log "WARN: < 15 GB free disk; install may fail"
fi

# --- Detect slow network (China-like) ---
use_fast_mirror=false
if [ "$FAST_MIRROR" = "on" ]; then
  use_fast_mirror=true
elif [ "$FAST_MIRROR" = "off" ]; then
  use_fast_mirror=false
else
  PYPI_MS=$(curl -s --max-time 5 -o /dev/null -w '%{time_total}' https://pypi.org/simple/ 2>/dev/null || echo 99)
  TUNA_MS=$(curl -s --max-time 5 -o /dev/null -w '%{time_total}' https://pypi.tuna.tsinghua.edu.cn/simple/ 2>/dev/null || echo 99)
  # pypi > 3s and tuna faster => likely need mirror
  if awk -v p="$PYPI_MS" -v t="$TUNA_MS" 'BEGIN { exit !(p > 3 && t < p) }'; then
    use_fast_mirror=true
    log "slow pypi detected (pypi=${PYPI_MS}s tuna=${TUNA_MS}s) -> enabling mirror patch"
  else
    log "network ok (pypi=${PYPI_MS}s) -> using original lock URLs"
  fi
fi

# --- Patch uv.lock for fast mirrors ---
LOCK_PATCHED=false
if [ "$use_fast_mirror" = true ] && [ -f uv.lock ]; then
  if [ ! -f uv.lock.backup ]; then
    cp uv.lock uv.lock.backup
    log "backed up uv.lock -> uv.lock.backup"
  fi
  cp uv.lock.backup uv.lock

  sed -i 's|https://download-r2.pytorch.org|https://download.pytorch.org|g' uv.lock
  sed -i 's|https://files.pythonhosted.org/packages/\([^"]*\)/nvidia_|https://mirrors.aliyun.com/pypi/packages/\1/nvidia_|g' uv.lock

  # Optional: all PyPI wheels via aliyun (set LEROBOT_UV_FULL_PYPI_MIRROR=1)
  if [ "${LEROBOT_UV_FULL_PYPI_MIRROR:-0}" = "1" ]; then
    sed -i 's|https://files.pythonhosted.org/packages|https://mirrors.aliyun.com/pypi/packages|g' uv.lock
    log "full PyPI mirror patch applied"
  fi

  LOCK_PATCHED=true
  log "mirror patch applied to uv.lock"
fi

# --- Install ---
export UV_HTTP_TIMEOUT="${UV_HTTP_TIMEOUT:-600}"
log "running: uv sync --locked ${EXTRA_ARGS[*]:-}"

if [ ${#EXTRA_ARGS[@]} -gt 0 ]; then
  uv sync --locked "${EXTRA_ARGS[@]}"
else
  uv sync --locked
fi

# --- Verify ---
log "verifying installation..."
.venv/bin/lerobot-info | head -20
.venv/bin/python -c "import torch, lerobot; print('torch', torch.__version__, 'cuda', torch.cuda.is_available()); print('lerobot', lerobot.__version__)"

log "SUCCESS: .venv ready ($(du -sh .venv | cut -f1))"
if [ "$LOCK_PATCHED" = true ]; then
  log "note: uv.lock was patched for mirrors; restore with: cp uv.lock.backup uv.lock"
fi
