# pi05_fold_garments_test_0620 训练启动问题记录

本文档记录在首次执行以下命令时遇到的问题与解决方案：

```bash
bash scripts/dsw_train.sh train_configs/fold_garments/pi05_fold_garments_test_0620.yaml
```

## 成功启动标志

训练正常启动后，日志中应出现类似输出：

```
INFO ... Creating dataset
INFO ... Creating policy
INFO ... Creating optimizer and scheduler
Training:   0%|          | 10/10000 [...]
INFO ... step:10 smpl:20 ... loss:0.118 ...
```

本次成功运行的关键信息：

| 项目 | 值 |
|------|-----|
| 输出目录 | `outputs/train/2026-06-20/13-26-30_pi05_fold_garments_test_0620` |
| WandB | https://wandb.ai/chinadtf-anyverse/lerobot/runs/x70puxbj |
| 数据集 | 3 个 fold_garments run，共 133,098 frames / 60 episodes |
| 可训练参数 | 693M / 4B total |

---

## 问题 1：相机特征名不匹配（阻塞性错误）

### 现象

策略加载完成后崩溃，报错：

```
ValueError: Feature mismatch between dataset/environment and policy config.
- Missing features: ['observation.images.base_0_rgb', 'observation.images.left_wrist_0_rgb', 'observation.images.right_wrist_0_rgb']
- Extra features: ['observation.images.head', 'observation.images.left_wrist', 'observation.images.low_head', 'observation.images.right_wrist']
```

### 原因

- **Anyverse 数据集**使用的相机键名为：`head`、`left_wrist`、`right_wrist`（另有未使用的 `low_head`）。
- **pi05_base 预训练策略**在 `config.json` 中写死的键名为：`base_0_rgb`、`left_wrist_0_rgb`、`right_wrist_0_rgb`。
- 配置注释中「数据集键名已与 pi05_base 一致、无需 rename_map」是**错误的**——语义上对应（head ≈ base），但字符串键名并不相同。

### 解决方案

在 `pi05_fold_garments_test_0620.yaml` 中增加 `rename_map`，将数据集键映射到策略期望的键：

```yaml
rename_map:
  observation.images.head: observation.images.base_0_rgb
  observation.images.left_wrist: observation.images.left_wrist_0_rgb
  observation.images.right_wrist: observation.images.right_wrist_0_rgb
```

说明：

- `rename_map` 格式为 `数据集键 → 策略键`（见 `docs/source/rename_map.mdx`）。
- 未出现在 map 中的 `low_head` 会原样保留，但 pi05 只读取 `config.image_features` 中声明的 3 路相机，不影响训练。
- 使用 `rename_map` 时需加载预训练 checkpoint（`policy.path` 已配置），满足 LeRobot 校验要求。

---

## 问题 2：首次 step 极慢（非错误，需预期）

### 现象

`compile_model: true` 且 `compile_mode: max-autotune` 时，第 1 个 training step 耗时约 **3 分 45 秒**，随后加速到约 **4.3 step/s**。

日志中伴随大量 `AUTOTUNE` / `torch/_inductor` 输出，部分 Triton kernel 因 shared memory 不足被跳过：

```
OutOfMemoryError: out of resource: triton_mm Required: 262144 Hardware limit:232448
Ignoring this choice.
```

### 原因

`torch.compile` 在首个 forward/backward 时对各 matmul 做 kernel autotune；`max-autotune` 模式最慢但后续推理更快。

### 建议

- **保持现状**：若追求长期吞吐，可接受首次编译等待。
- **加快冷启动**：将 `policy.compile_model` 改为 `false`，或 `compile_mode` 改为 `reduce-overhead` / `default`。
- Triton autotune 的 OOM 警告可忽略，inductor 会自动选用其他 kernel。

---

## 问题 3：无害警告（可忽略）

| 警告 | 说明 |
|------|------|
| `Device 'mps' is not available. Switching to 'cuda'.` | 配置未显式指定 device 时的默认探测；YAML 中已设 `device: cuda`。 |
| `Vision embedding key might need handling: ...patch_embedding.*` | pi05 加载权重时的已知提示，随后 `All keys loaded successfully!` 即正常。 |

---

## 问题 4：step 2000 保存 checkpoint 时 WandB artifact 名称非法（阻塞性错误）

### 现象

训练至 step 2000、本地 checkpoint 已写入后进程退出：

```
ValueError: Artifact name may only contain alphanumeric characters, dashes, underscores, and dots.
Invalid name: "policy_pi05-seed_1000-dataset_['fold_garments....']-002000"
```

### 原因

多数据集训练时 `dataset.repo_id` 为列表，`cfg_to_group()` 将其直接拼入 artifact 名称，产生 `[]`、`'`、`,` 等 WandB 不允许的字符。`get_safe_wandb_artifact_name()` 原先只替换 `:` 和 `/`，未处理上述字符。

### 解决方案

1. **根因修复**（`cfg_to_group`）：`repo_id` 为列表时，用 `job_name`（如 `pi05_fold_garments_test_0620`）作为 dataset 标签，完整列表仍保存在 `wandb.config` 中。artifact 名称变为：
   `policy_pi05-seed_1000-dataset_pi05_fold_garments_test_0620-002000`
2. **兜底清理**（`get_safe_wandb_artifact_name`）：将剩余非法字符替换为 `_`，防止其他字段引入特殊字符时再次崩溃。

**不影响本地路径**：checkpoint 目录始终是 `output_dir/checkpoints/002000` 这类纯 step 编号，与 `repo_id` 无关。

3. **从 checkpoint 恢复训练**（`--resume=true` 必须指向 checkpoint 内的 `train_config.json`，而非原始 YAML）：

```bash
bash scripts/dsw_train.sh \
  outputs/train/2026-06-20/13-26-30_pi05_fold_garments_test_0620/checkpoints/last/pretrained_model/train_config.json \
  --resume=true
```

本地 checkpoint 在 step 2000 已保存于 `checkpoints/002000/`，可直接续训。

---


修改后的配置文件：`train_configs/fold_garments/pi05_fold_garments_test_0620.yaml`

关键字段：

```yaml
rename_map:
  observation.images.head: observation.images.base_0_rgb
  observation.images.left_wrist: observation.images.left_wrist_0_rgb
  observation.images.right_wrist: observation.images.right_wrist_0_rgb

dataset:
  repo_id: [三个 fold_garments run]
  root: /mnt/workspace/datf/lerobot/anyverse_human_data_record/arxx5_bimanual/fold_garments_v3
  stats_path: anyverse_human_data_record/arxx5_bimanual/pack_socks_v3.0/.../meta/stats.json

policy:
  path: /mnt/workspace/datf/weights/pi05_base
  train_expert_only: true
  compile_model: true
```

## 复现检查清单

1. `policy.path` 指向本地 `pi05_base` 权重目录。
2. `dataset.root` 下存在三个 `repo_id` 对应的数据。
3. `stats_path` 指向有效的 `stats.json`（用于归一化）。
4. **必须配置 `rename_map`**，否则会在 `make_policy` 阶段因特征名校验失败。
5. 首次 step 可能需数分钟编译；看到 `step:10` 且 loss 有数值即表示训练已正常启动。
