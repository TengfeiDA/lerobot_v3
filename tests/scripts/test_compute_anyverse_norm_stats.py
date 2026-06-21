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
import json

import torch
import yaml

from lerobot.scripts.compute_anyverse_norm_stats import (
    _resolve_chunk_size,
    compute_feature_stats_gpu,
    load_job_config,
)


def test_resolve_chunk_size_from_pretrained_config(tmp_path):
    policy_cfg = {"path": str(tmp_path)}
    (tmp_path / "config.json").write_text(json.dumps({"chunk_size": 32}))
    chunk_size, source = _resolve_chunk_size(policy_cfg, cli_chunk_size=None)
    assert chunk_size == 32
    assert "pretrained" in source


def test_resolve_chunk_size_cli_override():
    chunk_size, source = _resolve_chunk_size({"chunk_size": 32, "path": "/unused"}, cli_chunk_size=16)
    assert chunk_size == 16
    assert source == "cli --chunk-size"


def test_compute_feature_stats_gpu_keys():
    values = torch.tensor([[0.0, 10.0], [1.0, 20.0], [2.0, 30.0]], dtype=torch.float64)
    stats = compute_feature_stats_gpu(values, device=torch.device("cpu"))
    assert set(stats.keys()) >= {"mean", "std", "min", "max", "count", "q01", "q99"}
    assert stats["mean"].shape == (2,)
    assert stats["count"].tolist() == [3]


def test_load_job_config_reads_yaml(tmp_path, lerobot_dataset_factory):
    root = tmp_path / "data_root"
    repo_id = "run_a"
    lerobot_dataset_factory(
        root=root / repo_id,
        repo_id=repo_id,
        total_episodes=1,
        total_frames=6,
        use_videos=False,
    )
    config_path = tmp_path / "train.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "dataset": {
                    "repo_id": [repo_id],
                    "root": str(root),
                    "stats_path": "out_stats.json",
                },
                "policy": {
                    "use_relative_actions": False,
                    "chunk_size": 25,
                },
            }
        )
    )
    job = load_job_config(config_path, output_override=tmp_path / "override.json")
    assert job.repo_id_list == [repo_id]
    assert job.chunk_size == 25
    assert job.stats_path == tmp_path / "override.json"
    assert job.use_relative_actions is False
