---
name: lerobot-uv-install
description: >-
  Install LeRobot uv virtual environment quickly with China-network mirror
  acceleration. Use when setting up lerobot dev env, running uv sync, installing
  PyTorch/CUDA deps, pi0/pi0.5 training extras, or when uv install is slow/stuck
  on download-r2.pytorch.org or files.pythonhosted.org.
---

# LeRobot uv 环境快速安装

在 LeRobot 仓库根目录执行。目标：30 分钟内完成开发/训练环境（含 torch 2.11+cu128 + NVIDIA CUDA 依赖）。

## Agent 工作流（按顺序执行）

```
任务进度:
- [ ] 1. 前置检查
- [ ] 2. 确认所需 extras（见下方场景表）
- [ ] 3. 选择安装路径（脚本 / 手动）
- [ ] 4. 执行 uv sync
- [ ] 5. 验证
- [ ] 6. 汇报结果
```

### 1. 前置检查

```bash
cd <lerobot-repo-root>
uv --version          # 无则: curl -LsSf https://astral.sh/uv/install.sh | sh
python3 --version     # >= 3.12
df -h .               # >= 15 GB 可用
nvidia-smi            # 可选，GPU 训练/推理
```

终止卡住的旧安装：`pkill -f "uv sync" || true`

### 2. 按场景选择 extras

| 场景 | 命令 | 说明 |
|------|------|------|
| 仅核心（torch + lerobot） | `uv sync --locked` | **不含** `datasets`，无法跑 `lerobot-train` |
| **pi0 / pi0.5 训练** | `uv sync --locked --extra training --extra pi` | **推荐**：数据集 + 训练 + 策略依赖 |
| 录制 / 遥操作 | `uv sync --locked --extra training --extra core_scripts` | 含真机硬件依赖 |
| 测试 / lint | `uv sync --locked --extra test --extra dev` | CI 与 pre-commit |
| 全量 | `uv sync --locked --extra all` | 体积大、耗时长 |

**pi0.5 训练所需 extras 拆解：**

| Extra | 拉入的关键包 | 用途 |
|-------|-------------|------|
| `training` | `lerobot[dataset]`, `accelerate`, `wandb` | `lerobot-train`、日志 |
| `dataset`（training 的子依赖） | `datasets`, `pyarrow`, `pandas`, `av`, `torchcodec`, `jsonlines` | LeRobot 数据集加载、视频解码 |
| `pi` | `transformers`, `scipy` | pi0 / pi0.5 策略（PI05Policy） |

> **常见误区**：只跑 `uv sync --locked` 时 `.venv` 约 6.9 GB、`lerobot-train` 命令存在，但 import 时报 `'datasets' is required but not installed`。需补装 `--extra training --extra pi`。

### 3. 选择安装路径

**首选：一键脚本**（自动检测慢网络并打补丁）

```bash
chmod +x .cursor/skills/lerobot-uv-install/scripts/install.sh

# 基础依赖（不含 datasets，不足以训练）
.cursor/skills/lerobot-uv-install/scripts/install.sh

# pi0 / pi0.5 训练（推荐）
.cursor/skills/lerobot-uv-install/scripts/install.sh training pi

# 录制 + 训练
.cursor/skills/lerobot-uv-install/scripts/install.sh training core_scripts

# 测试 / lint
.cursor/skills/lerobot-uv-install/scripts/install.sh test dev
```

环境变量：

| 变量 | 值 | 作用 |
|------|-----|------|
| `LEROBOT_UV_FAST_MIRROR` | `auto`（默认）/ `on` / `off` | 是否对 lock 打镜像补丁 |
| `LEROBOT_UV_FULL_PYPI_MIRROR` | `1` | 全部 PyPI 包走阿里云（**国内补装 extras 时强烈建议**） |
| `UV_HTTP_TIMEOUT` | `600` | 大包下载超时 |

**国内网络补装 extras 最快方式：**

```bash
export LEROBOT_UV_FAST_MIRROR=on
export LEROBOT_UV_FULL_PYPI_MIRROR=1
export UV_HTTP_TIMEOUT=600
.cursor/skills/lerobot-uv-install/scripts/install.sh training pi
```

**备选：手动安装**（脚本不可用时）

```bash
cd <lerobot-repo-root>
cp uv.lock uv.lock.backup

# 必做：PyTorch r2 CDN -> 主站（~30x 提速）
sed -i 's|https://download-r2.pytorch.org|https://download.pytorch.org|g' uv.lock

# 国内网络必做：NVIDIA 大包 -> 阿里云（勿用清华直链，uv 会 403）
sed -i 's|https://files.pythonhosted.org/packages/\([^"]*\)/nvidia_|https://mirrors.aliyun.com/pypi/packages/\1/nvidia_|g' uv.lock

# 国内补装 extras 时建议：其余 PyPI 大包也走阿里云
sed -i 's|https://files.pythonhosted.org/packages|https://mirrors.aliyun.com/pypi/packages|g' uv.lock

export UV_HTTP_TIMEOUT=600
uv sync --locked --extra training --extra pi
```

**海外快网络**：跳过 sed，直接 `uv sync --locked --extra training --extra pi`。

### 4. 关键认知（避免踩坑）

| 误区 | 事实 |
|------|------|
| `uv sync --locked` 已装完训练环境 | 仅基础依赖（~69 包）；pi0.5 还需 **38 个额外包** |
| `lerobot-train` 存在即环境完整 | CLI 在基础包中注册；缺 `datasets` 等 extras 时启动即报错 |
| `UV_DEFAULT_INDEX=镜像` 能加速 `--locked` | **无效**；lock 锁定了完整 wheel URL |
| 全量换清华 `pypi.tuna.../packages` | uv 对部分包 **403**；NVIDIA 用**阿里云** |
| 清华 PyTorch 镜像有 torch 2.11 | **无**；用 `download.pytorch.org` |
| `download-r2.pytorch.org` 与主站等价 | 同文件，但 r2 在部分网络 **极慢** |

下载量：CUDA 相关约 **3.9 GB**；基础 `.venv` 约 **6.9 GB**；含 `training` + `pi` 约 **7.4 GB**（~107 包）。

### 5. 验证（必须执行）

**基础验证：**

```bash
uv run lerobot-info
uv run python -c "import torch, lerobot; print(torch.__version__, torch.cuda.is_available(), lerobot.__version__)"
du -sh .venv
ls .venv/bin/lerobot-train .venv/bin/lerobot-record 2>/dev/null
```

**pi0.5 训练额外验证：**

```bash
# lerobot-info 中 Datasets / Transformers / Torchcodec 不应为 N/A
uv run lerobot-info | grep -E "Datasets|Transformers|Torchcodec"

# 关键 import 自检
uv run python -c "
import datasets, wandb, accelerate, transformers, scipy, av, torchcodec
print('pi0.5 training deps: OK')
"

# 可选：确认训练入口能过 import 阶段
uv run python -c "from lerobot.datasets import make_dataset; from lerobot.policies.pi05.modeling_pi05 import PI05Policy; print('lerobot-train imports: OK')"
```

成功标准：

- `lerobot-info` 输出 LeRobot 0.5.x、PyTorch 2.11.0+cu128
- Datasets / Transformers / Torchcodec 版本号正常（非 N/A）
- `torch.cuda.is_available()` 为 `True`（有 GPU 时）
- 基础 `.venv` 约 6.9 GB；含 `training` + `pi` 约 **7.4 GB**

### 6. 汇报模板

```markdown
## uv 环境安装结果

- 状态：成功 / 失败
- 路径：<repo>/.venv（<size>）
- Python / LeRobot / PyTorch：<versions>
- CUDA 可用：<True/False>
- 已装 extras：<list，如 training + pi>
- 是否使用镜像补丁：是 / 否
- 备注：<错误信息或后续建议>
```

## 常用 extras

| Extra | 用途 |
|-------|------|
| `dataset` | 数据集加载、视频解码（`datasets`, `torchcodec`, `av`） |
| `training` | `lerobot-train`（含 `dataset`, `accelerate`, `wandb`） |
| `pi` | pi0 / pi0.5 策略（`transformers`, `scipy`） |
| `core_scripts` | record / replay / teleoperate |
| `hardware` | 真机硬件依赖 |
| `test` `dev` | 测试与 lint |
| `all` | 全量（体积大） |

```bash
# pi0 / pi0.5 训练
uv sync --locked --extra training --extra pi

# 录制 + 训练
uv sync --locked --extra training --extra core_scripts
```

## 故障排除

| 症状 | 处理 |
|------|------|
| `'datasets' is required but not installed` | 补装：`uv sync --locked --extra training --extra pi` |
| pi0.5 报 `transformers` / `scipy` 缺失 | 补装：`--extra pi` |
| 1h+ 仍在 Downloading torch/nvidia | 终止 → 应用镜像 sed → 重跑；**勿** `--no-cache` |
| 补装 extras 卡在 pyarrow/av/scipy | 设 `LEROBOT_UV_FULL_PYPI_MIRROR=1` 后重跑 |
| `403 Forbidden`（清华镜像） | 改阿里云；或仅 patch nvidia + pytorch |
| hash 不匹配 | `cp uv.lock.backup uv.lock` 后重试；勿混用镜像源 |
| 磁盘不足 | 清理 `~/.cache/uv` 或设 `UV_CACHE_DIR` 到大磁盘 |
| 依赖 OK 但训练报权重路径错误 | 检查 `policy.path` 本地目录或改用 Hub `lerobot/pi05_base` |

恢复原始 lock：`cp uv.lock.backup uv.lock`

## 参考

- 详细文档：[docs/UV_ENV_SETUP_ZH.md](../../../docs/UV_ENV_SETUP_ZH.md)
- 安装脚本：[scripts/install.sh](scripts/install.sh)
- pi0.5 训练配置示例：`train_configs/fold_garments/pi05_fold_garments_test_bs16.yaml`
