"""Tests for DatasetConfig.repo_id coercion from YAML config files."""

import draccus

from lerobot.configs.default import DatasetConfig
from lerobot.configs.parser import extract_path_fields_from_config
from lerobot.configs.train import TrainPipelineConfig


def test_yaml_repo_id_list_is_coerced_to_list(tmp_path):
    config_path = tmp_path / "anyverse.yaml"
    config_path.write_text(
        """\
dataset:
  repo_id:
    - run_a
    - run_b
  root: /data/anyverse
  stats_path: global_stats.json
steps: 10
"""
    )

    cleaned_path = extract_path_fields_from_config(str(config_path), TrainPipelineConfig.__get_path_fields__())
    with draccus.config_type("yaml"):
        cfg = draccus.parse(TrainPipelineConfig, cleaned_path, args=[])

    assert isinstance(cfg.dataset.repo_id, list)
    assert cfg.dataset.repo_id == ["run_a", "run_b"]


def test_dataset_config_coerces_stringified_list():
    cfg = DatasetConfig(repo_id="['run_a', 'run_b']", root="/data")
    assert cfg.repo_id == ["run_a", "run_b"]
