#!/usr/bin/env python

# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Compute pooled quantile norm stats for Anyverse multi-dataset pi0.5 training.

Reads a training YAML (dataset.repo_id list + policy settings), loads action/state
from parquet without decoding video, and writes a global stats.json compatible with
AnyverseDataset and PI05 QUANTILES normalization.

When policy.use_relative_actions is true, action stats are computed on relative
action chunks (action - state) using policy.chunk_size, matching processor_pi05.
"""

from __future__ import annotations

import argparse
import ast
import json
import logging
import os
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from tqdm import tqdm

from lerobot.datasets.compute_stats import DEFAULT_QUANTILES, _get_valid_chunk_starts
from lerobot.datasets.dataset_metadata import LeRobotDatasetMetadata
from lerobot.datasets.utils import DATA_DIR, serialize_dict
from lerobot.policies.pi05.configuration_pi05 import PI05Config
from lerobot.processor import RelativeActionsProcessorStep
from lerobot.utils.constants import ACTION, OBS_STATE
from lerobot.utils.utils import init_logging

logger = logging.getLogger(__name__)

PI05_DEFAULT_CHUNK_SIZE = PI05Config.chunk_size


@dataclass
class NormStatsJobConfig:
    repo_id_list: list[str]
    root: Path
    stats_path: Path
    use_relative_actions: bool
    relative_exclude_joints: list[str]
    chunk_size: int
    chunk_size_source: str
    action_feature_names: list[str] | None
    revision: str | None


@dataclass
class DatasetLoadSummary:
    repo_count: int
    total_episodes: int
    total_frames: int
    load_seconds: float


def _coerce_repo_id_list(repo_id: str | list[str]) -> list[str]:
    if isinstance(repo_id, list):
        return repo_id
    stripped = repo_id.strip()
    if stripped.startswith("[") and stripped.endswith("]"):
        parsed = ast.literal_eval(stripped)
        if not isinstance(parsed, list) or not all(isinstance(item, str) for item in parsed):
            raise ValueError(f"dataset.repo_id must be a string or list of strings, got: {repo_id!r}")
        return parsed
    return [repo_id]


def _resolve_chunk_size(
    policy_cfg: dict,
    cli_chunk_size: int | None,
) -> tuple[int, str]:
    if cli_chunk_size is not None:
        return cli_chunk_size, "cli --chunk-size"

    if policy_cfg.get("chunk_size") is not None:
        return int(policy_cfg["chunk_size"]), "training yaml policy.chunk_size"

    policy_path = policy_cfg.get("path")
    if policy_path:
        config_json = Path(policy_path) / "config.json"
        if config_json.is_file():
            with config_json.open() as f:
                pretrained = json.load(f)
            if pretrained.get("chunk_size") is not None:
                return int(pretrained["chunk_size"]), f"pretrained config.json ({policy_path})"

    return PI05_DEFAULT_CHUNK_SIZE, "PI05Config default"


def load_job_config(
    config_path: Path,
    output_override: Path | None = None,
    cli_chunk_size: int | None = None,
) -> NormStatsJobConfig:
    with config_path.open() as f:
        raw = yaml.safe_load(f)

    dataset_cfg = raw.get("dataset") or {}
    policy_cfg = raw.get("policy") or {}

    repo_id_list = _coerce_repo_id_list(dataset_cfg["repo_id"])
    root = Path(dataset_cfg["root"])
    if not root.is_dir():
        raise FileNotFoundError(f"dataset.root does not exist: {root}")

    stats_path_raw = dataset_cfg.get("stats_path")
    if stats_path_raw is None and output_override is None:
        raise ValueError("dataset.stats_path is required unless --output is provided.")
    stats_path = output_override if output_override is not None else Path(stats_path_raw)
    if not stats_path.is_absolute():
        stats_path = stats_path.resolve()

    use_relative_actions = bool(policy_cfg.get("use_relative_actions", False))
    relative_exclude_joints = policy_cfg.get("relative_exclude_joints") or ["gripper"]
    chunk_size, chunk_size_source = _resolve_chunk_size(policy_cfg, cli_chunk_size)

    first_meta = LeRobotDatasetMetadata(
        repo_id_list[0],
        root=root / repo_id_list[0],
        revision=dataset_cfg.get("revision"),
    )
    action_feature_names = first_meta.features.get(ACTION, {}).get("names")

    return NormStatsJobConfig(
        repo_id_list=repo_id_list,
        root=root,
        stats_path=stats_path,
        use_relative_actions=use_relative_actions,
        relative_exclude_joints=list(relative_exclude_joints),
        chunk_size=chunk_size,
        chunk_size_source=chunk_size_source,
        action_feature_names=list(action_feature_names) if action_feature_names is not None else None,
        revision=dataset_cfg.get("revision"),
    )


def _parquet_paths(repo_dir: Path) -> list[Path]:
    data_dir = repo_dir / DATA_DIR
    paths = sorted(data_dir.glob("*/*.parquet"))
    if not paths:
        paths = sorted(data_dir.glob("*.parquet"))
    if not paths:
        raise FileNotFoundError(f"No parquet files found under {data_dir}")
    return paths


def _stack_column(values: pd.Series) -> np.ndarray:
    return np.stack(values.values).astype(np.float64, copy=False)


def load_pooled_arrays(
    job: NormStatsJobConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, DatasetLoadSummary]:
    """Load and concatenate action, state, episode_index from all repo_ids."""
    actions_list: list[np.ndarray] = []
    states_list: list[np.ndarray] = []
    episodes_list: list[np.ndarray] = []

    columns = [ACTION, OBS_STATE, "episode_index"]
    load_start = time.time()
    total_episodes = 0
    episode_offset = 0
    for repo_id in tqdm(job.repo_id_list, desc="Loading repo ids"):
        repo_dir = job.root / repo_id
        repo_episode_indices: set[int] = set()
        for parquet_path in _parquet_paths(repo_dir):
            df = pd.read_parquet(parquet_path, columns=columns)
            actions_list.append(_stack_column(df[ACTION]))
            states_list.append(_stack_column(df[OBS_STATE]))
            episode_idx = df["episode_index"].to_numpy(dtype=np.int64)
            episodes_list.append(episode_idx + episode_offset)
            repo_episode_indices.update(episode_idx.tolist())
        if repo_episode_indices:
            episode_offset += max(repo_episode_indices) + 1
        total_episodes += len(repo_episode_indices)

    actions = np.concatenate(actions_list, axis=0)
    states = np.concatenate(states_list, axis=0)
    episode_indices = np.concatenate(episodes_list, axis=0)
    summary = DatasetLoadSummary(
        repo_count=len(job.repo_id_list),
        total_episodes=total_episodes,
        total_frames=int(actions.shape[0]),
        load_seconds=time.time() - load_start,
    )
    return actions, states, episode_indices, summary


def _linear_quantiles(sorted_1d: torch.Tensor, quantiles: list[float]) -> torch.Tensor:
    """Linear-interpolation quantiles on a 1-D sorted tensor (matches numpy method='linear')."""
    n = sorted_1d.numel()
    if n == 0:
        return torch.zeros(len(quantiles), device=sorted_1d.device, dtype=sorted_1d.dtype)
    if n == 1:
        return sorted_1d.new_tensor(quantiles).mul_(0).add_(sorted_1d[0])

    positions = sorted_1d.new_tensor(quantiles).mul_(n - 1)
    lo = positions.floor().to(torch.long)
    hi = positions.ceil().to(torch.long)
    frac = positions - lo.to(positions.dtype)
    return sorted_1d[lo] * (1.0 - frac) + sorted_1d[hi] * frac


def compute_feature_stats_gpu(
    values: torch.Tensor,
    quantile_list: list[float] | None = None,
    device: torch.device | None = None,
) -> dict[str, np.ndarray]:
    """Compute per-dimension mean/std/min/max/quantiles on GPU."""
    if quantile_list is None:
        quantile_list = DEFAULT_QUANTILES

    if values.ndim != 2:
        raise ValueError(f"Expected 2-D tensor [N, D], got shape {tuple(values.shape)}")

    if device is None:
        device = values.device

    values = values.to(device=device, dtype=torch.float64)
    n, dim = values.shape
    if n == 0:
        raise ValueError("Cannot compute stats on empty tensor.")

    means = values.mean(dim=0)
    stds = values.std(dim=0, unbiased=True) if n > 1 else torch.zeros(dim, device=device, dtype=torch.float64)
    mins = values.min(dim=0).values
    maxs = values.max(dim=0).values

    quantile_keys = [f"q{int(q * 100):02d}" for q in quantile_list]
    quantile_vals = torch.zeros(dim, len(quantile_list), device=device, dtype=torch.float64)
    for d in range(dim):
        col = torch.sort(values[:, d]).values
        quantile_vals[d] = _linear_quantiles(col, quantile_list)

    stats: dict[str, np.ndarray] = {
        "mean": means.cpu().numpy(),
        "std": stds.cpu().numpy(),
        "min": mins.cpu().numpy(),
        "max": maxs.cpu().numpy(),
        "count": np.array([n], dtype=np.int64),
    }
    for i, key in enumerate(quantile_keys):
        stats[key] = quantile_vals[:, i].cpu().numpy()
    return stats


def _build_relative_mask(action_dim: int, action_names: list[str] | None, exclude_joints: list[str]) -> np.ndarray:
    mask_step = RelativeActionsProcessorStep(
        enabled=True,
        exclude_joints=exclude_joints,
        action_names=action_names,
    )
    return np.array(mask_step._build_mask(action_dim), dtype=np.float64)


def compute_relative_action_values_gpu(
    actions: np.ndarray,
    states: np.ndarray,
    episode_indices: np.ndarray,
    chunk_size: int,
    relative_mask: np.ndarray,
    device: torch.device,
    start_batch_size: int = 50_000,
) -> torch.Tensor:
    """Gather valid action chunks, convert to relative actions on GPU, return [N*H, D]."""
    valid_starts = _get_valid_chunk_starts(episode_indices, chunk_size)
    if valid_starts.size == 0:
        raise RuntimeError(
            f"No valid action chunks (total_frames={len(episode_indices)}, chunk_size={chunk_size})"
        )

    actions_t = torch.from_numpy(actions).to(device=device, dtype=torch.float64)
    states_t = torch.from_numpy(states).to(device=device, dtype=torch.float64)
    mask_t = torch.from_numpy(relative_mask).to(device=device, dtype=torch.float64)
    offsets_t = torch.arange(chunk_size, device=device, dtype=torch.int64)

    chunks_out: list[torch.Tensor] = []
    mask_dim = int(relative_mask.shape[0])

    for batch_start in tqdm(
        range(0, len(valid_starts), start_batch_size),
        desc="Relative action chunks (GPU)",
    ):
        batch_starts_np = valid_starts[batch_start : batch_start + start_batch_size]
        starts_t = torch.from_numpy(batch_starts_np).to(device=device, dtype=torch.int64)

        idx = starts_t[:, None] + offsets_t[None, :]  # [B, H]
        chunk_actions = actions_t[idx]  # [B, H, D]
        ref_states = states_t[starts_t][:, None, :mask_dim]  # [B, 1, mask_dim]
        chunk_actions[..., :mask_dim] -= ref_states * mask_t[None, None, :mask_dim]
        chunks_out.append(chunk_actions.reshape(-1, actions.shape[1]))

    return torch.cat(chunks_out, dim=0)


def compute_anyverse_norm_stats(
    job: NormStatsJobConfig,
    device: str = "cuda",
    start_batch_size: int = 50_000,
) -> tuple[dict[str, dict[str, np.ndarray]], DatasetLoadSummary, float, float]:
    if device == "cuda" and not torch.cuda.is_available():
        logger.warning("CUDA not available, falling back to CPU.")
        device = "cpu"

    torch_device = torch.device(device)

    actions, states, episode_indices, load_summary = load_pooled_arrays(job)
    logger.info(
        "Loaded pooled dataset: repo_ids=%d episodes=%d frames=%d (load %.2fs)",
        load_summary.repo_count,
        load_summary.total_episodes,
        load_summary.total_frames,
        load_summary.load_seconds,
    )

    logger.info(
        "Policy settings: use_relative_actions=%s chunk_size=%d (from %s) exclude_joints=%s",
        job.use_relative_actions,
        job.chunk_size,
        job.chunk_size_source,
        job.relative_exclude_joints,
    )

    states_t = torch.from_numpy(states).to(device=torch_device, dtype=torch.float64)
    t_state0 = time.time()
    state_stats = compute_feature_stats_gpu(states_t, device=torch_device)
    t_state1 = time.time()
    state_seconds = t_state1 - t_state0
    logger.info("State stats computed in %.2fs", state_seconds)

    t_action0 = time.time()
    if job.use_relative_actions:
        relative_mask = _build_relative_mask(
            action_dim=actions.shape[1],
            action_names=job.action_feature_names,
            exclude_joints=job.relative_exclude_joints,
        )
        relative_values = compute_relative_action_values_gpu(
            actions=actions,
            states=states,
            episode_indices=episode_indices,
            chunk_size=job.chunk_size,
            relative_mask=relative_mask,
            device=torch_device,
            start_batch_size=start_batch_size,
        )
        action_stats = compute_feature_stats_gpu(relative_values, device=torch_device)
        logger.info(
            "Relative action stats from %d chunk starts x chunk_size=%d (%d values)",
            len(_get_valid_chunk_starts(episode_indices, job.chunk_size)),
            job.chunk_size,
            relative_values.shape[0],
        )
    else:
        actions_t = torch.from_numpy(actions).to(device=torch_device, dtype=torch.float64)
        action_stats = compute_feature_stats_gpu(actions_t, device=torch_device)
    t_action1 = time.time()
    action_seconds = t_action1 - t_action0
    logger.info("Action stats computed in %.2fs", action_seconds)

    return {OBS_STATE: state_stats, ACTION: action_stats}, load_summary, state_seconds, action_seconds


def write_stats_atomic(stats: dict, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    serialized = serialize_dict(stats)
    fd, tmp_path = tempfile.mkstemp(suffix=".json", dir=str(output_path.parent), text=True)
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(serialized, f, indent=4, ensure_ascii=False)
        os.replace(tmp_path, output_path)
    except Exception:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
        raise
    logger.info("Wrote stats to %s", output_path)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compute pooled quantile norm stats for Anyverse multi-dataset pi0.5 training."
    )
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Training YAML config (e.g. train_configs/fold_garments/pi05_fold_garments_test_0620.yaml).",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output stats JSON path (default: dataset.stats_path from config).",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=None,
        help="Override action chunk size for relative-action stats (default: yaml > pretrained config > 50).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        choices=["cuda", "cpu"],
        help="Device for stats computation.",
    )
    parser.add_argument(
        "--start-batch-size",
        type=int,
        default=50_000,
        help="Number of chunk starts processed per GPU batch (relative actions only).",
    )
    args = parser.parse_args()

    init_logging()
    job = load_job_config(
        config_path=Path(args.config),
        output_override=Path(args.output) if args.output else None,
        cli_chunk_size=args.chunk_size,
    )

    t0 = time.time()
    stats, load_summary, state_seconds, action_seconds = compute_anyverse_norm_stats(
        job,
        device=args.device,
        start_batch_size=args.start_batch_size,
    )
    write_stats_atomic(stats, job.stats_path)
    total_seconds = time.time() - t0
    logger.info(
        "Done. dataset_size: repo_ids=%d episodes=%d frames=%d | elapsed: total=%.2fs (load=%.2fs, state=%.2fs, action=%.2fs) | output=%s",
        load_summary.repo_count,
        load_summary.total_episodes,
        load_summary.total_frames,
        total_seconds,
        load_summary.load_seconds,
        state_seconds,
        action_seconds,
        job.stats_path,
    )


if __name__ == "__main__":
    main()
