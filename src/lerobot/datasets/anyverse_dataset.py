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
import bisect
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import datasets
import torch

from lerobot.utils.constants import HF_LEROBOT_HOME
from lerobot.utils.io_utils import load_json

from .dataset_metadata import LeRobotDatasetMetadata
from .io_utils import cast_stats_to_numpy
from .lerobot_dataset import LeRobotDataset


def _load_stats_file(stats_path: Path) -> dict[str, dict[str, Any]]:
    if not stats_path.exists():
        raise FileNotFoundError(f"Anyverse stats file not found: {stats_path}")
    return cast_stats_to_numpy(load_json(stats_path))


@dataclass
class AnyverseDatasetMetadata:
    """Metadata facade for a collection of schema-compatible LeRobot datasets."""

    base_meta: LeRobotDatasetMetadata
    stats: dict[str, dict[str, Any]]
    episodes: datasets.Dataset | None = None
    root: Path | None = None

    def __getattr__(self, name: str) -> Any:
        return getattr(self.base_meta, name)

    @property
    def total_frames(self) -> int:
        if self.episodes is None:
            return self.base_meta.total_frames
        return int(sum(self.episodes["length"]))

    @property
    def total_episodes(self) -> int:
        if self.episodes is None:
            return self.base_meta.total_episodes
        return len(self.episodes)


class AnyverseDataset(torch.utils.data.Dataset):
    """Concatenate multiple schema-compatible LeRobot datasets with external global stats."""

    def __init__(
        self,
        repo_id_list: list[str],
        root: str | Path | None = None,
        stats_path: str | Path | None = None,
        episodes: list[int] | None = None,
        image_transforms: Callable | None = None,
        delta_timestamps: dict[str, list[float]] | None = None,
        tolerance_s: float = 1e-4,
        revision: str | None = None,
        force_cache_sync: bool = False,
        download_videos: bool = True,
        video_backend: str | None = None,
        return_uint8: bool = False,
    ):
        super().__init__()
        if not repo_id_list:
            raise ValueError("AnyverseDataset requires at least one repo_id.")
        if stats_path is None:
            raise ValueError("AnyverseDataset requires a stats_path with global dataset statistics.")

        self.repo_id_list = repo_id_list
        self.root = Path(root) if root is not None else HF_LEROBOT_HOME
        self.episodes = episodes
        self.delta_timestamps = delta_timestamps

        self._datasets = [
            LeRobotDataset(
                repo_id,
                root=self.root / repo_id,
                episodes=episodes,
                image_transforms=image_transforms,
                delta_timestamps=delta_timestamps,
                tolerance_s=tolerance_s,
                revision=revision,
                force_cache_sync=force_cache_sync,
                download_videos=download_videos,
                video_backend=video_backend,
                return_uint8=return_uint8,
            )
            for repo_id in repo_id_list
        ]

        self._assert_compatible_metadata()
        self._cumulative_lengths = self._build_cumulative_lengths()

        resolved_stats_path = Path(stats_path)
        global_episodes = self._build_global_episodes()
        self.meta = AnyverseDatasetMetadata(
            base_meta=self._datasets[0].meta,
            stats=_load_stats_file(resolved_stats_path),
            episodes=global_episodes,
            root=self.root,
        )
        self.set_image_transforms(image_transforms)

    def _build_cumulative_lengths(self) -> list[int]:
        cumulative = [0]
        total = 0
        for dataset in self._datasets:
            total += len(dataset)
            cumulative.append(total)
        return cumulative

    def _assert_compatible_metadata(self) -> None:
        reference = self._datasets[0]
        reference_features = reference.meta.features
        reference_fps = reference.meta.fps
        reference_camera_keys = reference.meta.camera_keys
        reference_video_keys = reference.meta.video_keys

        for dataset in self._datasets[1:]:
            if dataset.meta.features != reference_features:
                raise ValueError(
                    "AnyverseDataset requires identical feature schemas. "
                    f"Feature mismatch between '{reference.repo_id}' and '{dataset.repo_id}'."
                )
            if dataset.meta.fps != reference_fps:
                raise ValueError(
                    "AnyverseDataset requires identical fps. "
                    f"Got {reference.repo_id}={reference_fps} and {dataset.repo_id}={dataset.meta.fps}."
                )
            if dataset.meta.camera_keys != reference_camera_keys:
                raise ValueError(
                    "AnyverseDataset requires identical camera keys. "
                    f"Got {reference.repo_id}={reference_camera_keys} and "
                    f"{dataset.repo_id}={dataset.meta.camera_keys}."
                )
            if dataset.meta.video_keys != reference_video_keys:
                raise ValueError(
                    "AnyverseDataset requires identical video keys. "
                    f"Got {reference.repo_id}={reference_video_keys} and "
                    f"{dataset.repo_id}={dataset.meta.video_keys}."
                )

    def _build_global_episodes(self) -> datasets.Dataset:
        episode_dicts = []
        frame_offset = 0
        episode_offset = 0

        for dataset in self._datasets:
            episodes = dataset.meta.episodes
            for row in episodes:
                episode = dict(row)
                episode["episode_index"] = int(episode["episode_index"]) + episode_offset
                episode["dataset_from_index"] = int(episode["dataset_from_index"]) + frame_offset
                episode["dataset_to_index"] = int(episode["dataset_to_index"]) + frame_offset
                episode_dicts.append(episode)

            frame_offset += len(dataset)
            episode_offset += len(episodes)

        return datasets.Dataset.from_list(episode_dicts)

    def _resolve_index(self, idx: int) -> tuple[int, int]:
        if idx < 0:
            idx += len(self)
        if idx < 0 or idx >= len(self):
            raise IndexError(f"Index {idx} out of bounds.")

        dataset_idx = bisect.bisect_right(self._cumulative_lengths, idx) - 1
        local_idx = idx - self._cumulative_lengths[dataset_idx]
        return dataset_idx, local_idx

    def set_image_transforms(self, image_transforms: Callable | None) -> None:
        if image_transforms is not None and not callable(image_transforms):
            raise TypeError("image_transforms must be callable or None.")
        self.image_transforms = image_transforms
        for dataset in self._datasets:
            dataset.set_image_transforms(image_transforms)

    def clear_image_transforms(self) -> None:
        self.set_image_transforms(None)

    @property
    def repo_id_to_index(self) -> dict[str, int]:
        return {repo_id: i for i, repo_id in enumerate(self.repo_id_list)}

    @property
    def fps(self) -> int:
        return self.meta.fps

    @property
    def features(self) -> dict[str, dict]:
        return self.meta.features

    @property
    def camera_keys(self) -> list[str]:
        return self.meta.camera_keys

    @property
    def num_frames(self) -> int:
        return len(self)

    @property
    def num_episodes(self) -> int:
        return sum(dataset.num_episodes for dataset in self._datasets)

    def __len__(self) -> int:
        return self._cumulative_lengths[-1]

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        dataset_idx, local_idx = self._resolve_index(idx)
        return self._datasets[dataset_idx][local_idx]
