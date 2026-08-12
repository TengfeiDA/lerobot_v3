# LeRobot 本地 uv 环境安装指南

本文档说明如何在 `/mnt/workspace/datf/lerobot` 使用 [uv](https://docs.astral.sh/uv/) 安装开发环境，并针对国内网络环境给出加速方案。

## 1. 前置条件

| 项目 | 要求 |
|------|------|
| Python | >= 3.12（当前环境：3.13.5） |
| uv | >= 0.9（`curl -LsSf https://astral.sh/uv/install.sh \| sh`） |
| GPU（可选） | NVIDIA GPU + 驱动 >= 570.86（CUDA 12.8 轮子） |
| 磁盘空间 | 建议 >= 15 GB（含 PyTorch + NVIDIA CUDA 依赖约 4 GB 下载） |
| ffmpeg | 数据集视频解码测试需要（`apt install ffmpeg` 或系统包管理器） |

验证命令：

```bash
uv --version
python3 --version
nvidia-smi   # 有 GPU 时
```

## 2. 标准安装（官方源）

在项目根目录执行：

```bash
cd /mnt/workspace/datf/lerobot

# 基础依赖（训练/推理最小集）
uv sync --locked

# 开发 + 测试工具
uv sync --locked --extra test --extra dev

# 全量可选依赖（体积大、耗时长）
uv sync --locked --extra all
```

安装后验证：

```bash
uv run lerobot-info
uv run python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

## 3. 常用 extras 说明

| Extra | 用途 |
|-------|------|
| `dataset` | 数据集加载、视频解码（`datasets`, `torchcodec`） |
| `training` | 训练（`accelerate`, `wandb`） |
| `hardware` | 真机录制/遥操作（串口、键盘等） |
| `core_scripts` | `lerobot-record` / `lerobot-replay` 等 CLI |
| `evaluation` | `lerobot-eval` |
| `all` | 所有策略、机器人、环境依赖 |

示例：录制 + 训练常用组合：

```bash
uv sync --locked --extra training --extra core_scripts
```

## 4. 国内网络加速（重要）

### 4.1 瓶颈分析

`uv sync --locked` 会按 `uv.lock` 中**锁定的 wheel URL** 下载，不会自动走镜像。本仓库锁文件中：

- **PyTorch**：URL 指向 `download-r2.pytorch.org`（部分网络极慢，~250 KB/s）
- **NVIDIA CUDA 包**（`nvidia-cudnn-cu12` 等）：URL 指向 `files.pythonhosted.org`（部分网络极慢）
- **总下载量**：CUDA 相关约 **3.9 GB**

实测对比（本环境）：

| 源 | 典型速度 | 说明 |
|----|----------|------|
| `download-r2.pytorch.org` | ~0.25 MB/s | 当前 lock 默认，**主要瓶颈** |
| `download.pytorch.org` | ~8.7 MB/s | 同版本 wheel（820 MB），**必换** |
| `files.pythonhosted.org` | ~0.02 MB/s | PyPI 官方 CDN，极慢 |
| `mirrors.aliyun.com/pypi` | ~2.8 MB/s | NVIDIA 大包实测可用 |
| `pypi.tuna.tsinghua.edu.cn` | curl 快 / uv 403 | 不适合 uv 直链下载 |
| 清华 PyTorch 镜像 | 无 torch 2.11 | 镜像滞后，暂不可用 |

### 4.2 推荐加速流程（实测有效）

**步骤 1**：终止卡住的安装

```bash
pkill -f "uv sync" || true
```

**步骤 2**：备份并**选择性**替换 lock 中的下载 URL

> 注意：`uv.lock` 锁定了 wheel 的**完整 URL**，`UV_DEFAULT_INDEX` 对 `--locked` 安装**无效**。必须改 URL 或重新 `uv lock`。
>
> 全量替换为清华镜像会导致部分包 `403 Forbidden`（uv 与 curl 行为不同），因此推荐**分源替换**。

```bash
cd /mnt/workspace/datf/lerobot
cp uv.lock uv.lock.backup

# ① PyTorch：r2 CDN -> 主站 CDN（最关键，约 30x 提速）
sed -i 's|https://download-r2.pytorch.org|https://download.pytorch.org|g' uv.lock

# ② NVIDIA CUDA 大包：官方 CDN -> 阿里云镜像（~2.8 MB/s，清华对 uv 会 403）
sed -i 's|https://files.pythonhosted.org/packages/\([^"]*\)/nvidia_|https://mirrors.aliyun.com/pypi/packages/\1/nvidia_|g' uv.lock

# ③（可选）其余 PyPI 大包也走阿里云，进一步加速 triton/opencv/cmake 等
# sed -i 's|https://files.pythonhosted.org/packages|https://mirrors.aliyun.com/pypi/packages|g' uv.lock
```

**步骤 3**：提高超时并重新同步（`~/.cache/uv` 缓存可复用，勿加 `--no-cache`）

```bash
export UV_HTTP_TIMEOUT=600
uv sync --locked
```

**步骤 4**：验证

```bash
uv run lerobot-info
uv run python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

> 若需恢复原始 lock：`mv uv.lock.backup uv.lock`

### 4.3 长期方案：配置默认 PyPI 镜像

用户级配置 `~/.config/uv/uv.toml`（**新 lock / 新解析**时生效）：

```toml
[[index]]
url = "https://pypi.tuna.tsinghua.edu.cn/simple"
default = true
```

或在单次命令中：

```bash
export UV_DEFAULT_INDEX=https://pypi.tuna.tsinghua.edu.cn/simple
export UV_HTTP_TIMEOUT=600
```

项目内 PyTorch 索引在 `pyproject.toml`：

```toml
[[tool.uv.index]]
name = "pytorch-cu128"
url = "https://download.pytorch.org/whl/cu128"   # 勿用 download-r2
explicit = true
```

修改后需 `uv lock` 再 `uv sync --locked`。注意：清华 PyTorch 镜像目前**未同步** torch 2.11+cu128，PyTorch 仍建议用官方 `download.pytorch.org`。

### 4.4 其他提速手段

```bash
# 复用缓存（默认开启），勿加 --no-cache
# 指定缓存目录（多项目共享）
export UV_CACHE_DIR=/path/to/large-disk/uv-cache

# 离线安装（缓存已齐全时）
uv sync --locked --offline
```

## 5. 日常使用

```bash
# 在虚拟环境中运行任意命令（推荐）
uv run lerobot-train --help
uv run pytest tests -svv --maxfail=10

# 激活 shell（可选）
source .venv/bin/activate

# 更新依赖锁文件（修改 pyproject.toml 后）
uv lock
uv sync --locked
```

## 6. 常见问题

### Q: `uv sync` 超过 1 小时仍在 Downloading？

多半是走 `download-r2.pytorch.org` 或 `files.pythonhosted.org`。按 [§4.2](#42-推荐加速流程不改-pyprojecttoml) 替换 URL 后重试。

### Q: `uv sync --locked` 报 hash 不匹配？

镜像文件与 lock 不一致时会出现。恢复 `uv.lock.backup`，或换阿里云镜像：

```bash
sed -i 's|pypi.tuna.tsinghua.edu.cn|mirrors.aliyun.com/pypi|g' uv.lock
```

### Q: 需要 Git LFS 测试资源？

```bash
git lfs install && git lfs pull
```

### Q: 如何换 CUDA 版本？

见 `pyproject.toml` 注释，例如 cu130：

```bash
uv pip install --force-reinstall torch torchvision \
    --index-url https://download.pytorch.org/whl/cu130
```

## 7. 与本仓库 CI 对齐

```bash
uv sync --locked --extra test --extra dev   # 常规测试
pre-commit run --all-files                  # 代码检查
DEVICE=cuda make test-end-to-end            # E2E（需 GPU + ffmpeg）
```

---

**环境路径摘要**

| 路径 | 说明 |
|------|------|
| `.venv/` | 项目虚拟环境 |
| `uv.lock` | 锁定依赖与 wheel URL |
| `~/.cache/uv/` | 全局下载缓存 |
| `pyproject.toml` | 依赖与 `[[tool.uv.index]]` 配置 |
