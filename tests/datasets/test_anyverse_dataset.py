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
from types import SimpleNamespace

import pytest
import torch

from lerobot.datasets.anyverse_dataset import AnyverseDataset
from lerobot.datasets.factory import make_dataset
from lerobot.datasets.utils import serialize_dict
from lerobot.transforms import ImageTransformsConfig
from lerobot.utils.constants import ACTION
from lerobot.utils.io_utils import write_json


def _write_stats(path, stats):
    write_json(serialize_dict(stats), path)


def test_anyverse_dataset_concatenates_children(tmp_path, lerobot_dataset_factory, stats_factory):
    root = tmp_path / "anyverse"
    repo_ids = ["run_a", "run_b"]
    child_a = lerobot_dataset_factory(
        root=root / repo_ids[0], repo_id=repo_ids[0], total_episodes=1, total_frames=6, use_videos=False
    )
    child_b = lerobot_dataset_factory(
        root=root / repo_ids[1], repo_id=repo_ids[1], total_episodes=1, total_frames=4, use_videos=False
    )

    stats = stats_factory(features=child_a.meta.features)
    stats[ACTION]["mean"] = torch.full((6,), 42.0).tolist()
    _write_stats(root / "global_stats.json", stats)

    dataset = AnyverseDataset(repo_ids, root=root, stats_path="global_stats.json")

    assert len(dataset) == len(child_a) + len(child_b)
    assert dataset.num_frames == len(dataset)
    assert dataset.num_episodes == child_a.num_episodes + child_b.num_episodes
    assert dataset.repo_id_to_index == {"run_a": 0, "run_b": 1}
    assert torch.equal(dataset[0][ACTION], child_a[0][ACTION])
    assert torch.equal(dataset[len(child_a)][ACTION], child_b[0][ACTION])
    assert dataset.meta.stats[ACTION]["mean"].tolist() == [42.0] * 6
    assert dataset.meta.camera_keys == child_a.meta.camera_keys
    assert dataset.meta.has_language_columns == child_a.meta.has_language_columns


def test_anyverse_dataset_rejects_feature_mismatch(tmp_path, lerobot_dataset_factory, info_factory, stats_factory):
    root = tmp_path / "anyverse"
    repo_ids = ["run_a", "run_b"]
    child_a = lerobot_dataset_factory(
        root=root / repo_ids[0], repo_id=repo_ids[0], total_episodes=1, total_frames=6, use_videos=False
    )

    mismatched_info = info_factory(total_episodes=1, total_frames=4, total_tasks=1, use_videos=False)
    mismatched_info.features[ACTION]["shape"] = (7,)
    mismatched_info.features[ACTION]["names"] = [f"joint_{i}" for i in range(7)]
    lerobot_dataset_factory(
        root=root / repo_ids[1],
        repo_id=repo_ids[1],
        total_episodes=1,
        total_frames=4,
        use_videos=False,
        info=mismatched_info,
    )

    _write_stats(root / "global_stats.json", stats_factory(features=child_a.meta.features))

    with pytest.raises(ValueError, match="identical feature schemas"):
        AnyverseDataset(repo_ids, root=root, stats_path="global_stats.json")


def test_make_dataset_returns_anyverse_dataset(tmp_path, lerobot_dataset_factory, stats_factory):
    root = tmp_path / "anyverse"
    repo_ids = ["run_a", "run_b"]
    child_a = lerobot_dataset_factory(
        root=root / repo_ids[0], repo_id=repo_ids[0], total_episodes=1, total_frames=6, use_videos=False
    )
    lerobot_dataset_factory(
        root=root / repo_ids[1], repo_id=repo_ids[1], total_episodes=1, total_frames=4, use_videos=False
    )
    _write_stats(root / "global_stats.json", stats_factory(features=child_a.meta.features))

    cfg = SimpleNamespace(
        dataset=SimpleNamespace(
            repo_id=repo_ids,
            root=str(root),
            stats_path="global_stats.json",
            episodes=None,
            image_transforms=ImageTransformsConfig(enable=False),
            revision=None,
            use_imagenet_stats=False,
            video_backend="pyav",
            streaming=False,
        ),
        trainable_config=SimpleNamespace(
            reward_delta_indices=None,
            action_delta_indices=None,
            observation_delta_indices=None,
        ),
        tolerance_s=1e-4,
        num_workers=0,
    )

    dataset = make_dataset(cfg)

    assert isinstance(dataset, AnyverseDataset)
    assert len(dataset) == 10
