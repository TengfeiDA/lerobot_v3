#!/usr/bin/env python

# Copyright 2025 The HuggingFace Inc. team. All rights reserved.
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

"""
This script will help you convert any LeRobot dataset already pushed to the hub from codebase version 2.1 to
3.0. It will:

- Generate per-episodes stats and writes them in `episodes_stats.jsonl`
- Check consistency between these new stats and the old ones.
- Remove the deprecated `stats.json`.
- Update codebase_version in `info.json`.
- Push this new version to the hub on the 'main' branch and tags it with "v3.0".

Usage:

Convert a dataset from the hub:
```bash
python src/lerobot/scripts/convert_dataset_v21_to_v30.py \
    --repo-id=lerobot/pusht
```

Convert a local dataset (works in place):
```bash
python src/lerobot/scripts/convert_dataset_v21_to_v30.py \
    --repo-id=lerobot/pusht \
    --root=/path/to/local/dataset/directory \
    --push-to-hub=false

N.B. Path semantics (v2): --root is the exact dataset folder containing
meta/, data/, videos/. When omitted, defaults to $HF_LEROBOT_HOME/{repo_id}.
```

Batch convert all v2.1 datasets under a parent directory (one level of subdirs):
```bash
python src/lerobot/scripts/convert_dataset_v21_to_v30.py \
    --root-dir=/path/to/parent \
    --push-to-hub=false \
    --delete-old=true
```

"""

import argparse
import logging
import os
import shutil
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from lerobot.utils.import_utils import require_package

require_package("jsonlines", extra="dataset")

import jsonlines
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import tqdm
from datasets import Dataset, Features, Image
from huggingface_hub import HfApi, snapshot_download
from requests import HTTPError

from lerobot.datasets import CODEBASE_VERSION, LeRobotDataset, aggregate_stats
from lerobot.datasets.io_utils import (
    cast_stats_to_numpy,
    get_file_size_in_mb,
    load_info,
    load_json,
    write_episodes,
    write_info,
    write_stats,
    write_tasks,
)
from lerobot.datasets.utils import (
    DEFAULT_CHUNK_SIZE,
    DEFAULT_DATA_FILE_SIZE_IN_MB,
    DEFAULT_DATA_PATH,
    DEFAULT_VIDEO_FILE_SIZE_IN_MB,
    DEFAULT_VIDEO_PATH,
    INFO_PATH,
    LEGACY_EPISODES_PATH,
    LEGACY_EPISODES_STATS_PATH,
    LEGACY_TASKS_PATH,
    DatasetInfo,
    update_chunk_file_indices,
)
from lerobot.datasets.video_utils import concatenate_video_files, get_video_duration_in_s
from lerobot.utils.constants import HF_LEROBOT_HOME
from lerobot.utils.utils import flatten_dict, init_logging

V21 = "v2.1"
V30 = "v3.0"

DEFAULT_MAX_DATA_WRITE_WORKERS = 2


@dataclass(frozen=True)
class DataWriteGroup:
    paths_to_cat: tuple[Path, ...]
    chunk_idx: int
    file_idx: int


@dataclass(frozen=True)
class VideoWriteGroup:
    paths_to_cat: tuple[Path, ...]
    chunk_idx: int
    file_idx: int
    video_key: str
    episode_indices: tuple[int, ...]


def _default_io_workers(*, batch_mode: bool = False) -> int:
    cpu_count = os.cpu_count() or 4
    if batch_mode:
        return max(1, min(2, cpu_count // 4))
    return max(1, min(cpu_count, 8))


def _default_dataset_workers(num_datasets: int) -> int:
    cpu_count = os.cpu_count() or 4
    return max(1, min(num_datasets, max(1, cpu_count // 2)))


def _parallel_map_ordered(func: Callable, items: list, max_workers: int) -> list:
    if max_workers <= 1 or len(items) <= 1:
        return [func(item) for item in items]
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        return list(executor.map(func, items))


def _run_write_tasks(
    tasks: list[Callable[[], None]],
    max_workers: int,
    desc: str,
) -> None:
    if not tasks:
        return
    if max_workers <= 1 or len(tasks) <= 1:
        for task in tqdm.tqdm(tasks, desc=desc):
            task()
        return

    errors: list[Exception] = []
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(task): idx for idx, task in enumerate(tasks)}
        for future in tqdm.tqdm(as_completed(futures), total=len(futures), desc=desc):
            try:
                future.result()
            except Exception as exc:
                errors.append(exc)

    if errors:
        raise errors[0]


def _probe_parquet_metadata(parquet_path: Path) -> tuple[float, int]:
    metadata = pq.read_metadata(parquet_path)
    total_uncompressed_size = 0
    for row_group in range(metadata.num_row_groups):
        rg_metadata = metadata.row_group(row_group)
        for column in range(rg_metadata.num_columns):
            col_metadata = rg_metadata.column(column)
            total_uncompressed_size += col_metadata.total_uncompressed_size
    size_in_mb = total_uncompressed_size / (1024**2)
    return size_in_mb, metadata.num_rows


def _probe_video_metadata(video_path: Path) -> tuple[float, float]:
    return get_file_size_in_mb(video_path), get_video_duration_in_s(video_path)


def discover_datasets_in_root_dir(root_dir: Path) -> tuple[list[tuple[str, Path]], list[str]]:
    """Return (v2.1 datasets to convert, skipped directory names with reasons)."""
    datasets: list[tuple[str, Path]] = []
    skipped: list[str] = []

    if not root_dir.is_dir():
        raise ValueError(f"--root-dir is not a directory: {root_dir}")

    for child in sorted(root_dir.iterdir()):
        if not child.is_dir():
            continue
        if child.name.endswith("_old") or child.name.endswith("_v30"):
            skipped.append(f"{child.name}: backup/temp directory")
            continue
        if not (child / INFO_PATH).exists():
            skipped.append(f"{child.name}: missing {INFO_PATH}")
            continue
        try:
            info = load_info(child)
            version = info.codebase_version or "unknown"
        except Exception as exc:
            skipped.append(f"{child.name}: failed to load info ({exc})")
            continue

        if version == V30:
            skipped.append(f"{child.name}: already v3.0")
            continue
        if version != V21:
            skipped.append(f"{child.name}: unsupported version {version}")
            continue

        datasets.append((child.name, child))

    return datasets, skipped


def validate_converted_dataset(root: Path, expected_num_episodes: int | None = None) -> None:
    info = load_info(root)
    if info.codebase_version != V30:
        raise ValueError(
            f"Converted dataset at {root} has codebase version '{info.codebase_version}', expected '{V30}'."
        )

    data_files = list((root / "data").glob("*/*.parquet"))
    if len(data_files) == 0:
        raise ValueError(f"Converted dataset at {root} has no data parquet files.")

    episodes_files = list((root / "meta" / "episodes").glob("*/*.parquet"))
    if len(episodes_files) == 0:
        raise ValueError(f"Converted dataset at {root} has no episodes parquet files.")

    if expected_num_episodes is not None and info.total_episodes != expected_num_episodes:
        raise ValueError(
            f"Converted dataset at {root} has {info.total_episodes} episodes, expected {expected_num_episodes}."
        )

    if not (root / "meta" / "tasks.parquet").exists():
        raise ValueError(f"Converted dataset at {root} is missing meta/tasks.parquet.")


def load_jsonlines(fpath: Path) -> list[Any]:
    with jsonlines.open(fpath, "r") as reader:
        return list(reader)


def legacy_load_episodes(local_dir: Path) -> dict:
    episodes = load_jsonlines(local_dir / LEGACY_EPISODES_PATH)
    return {item["episode_index"]: item for item in sorted(episodes, key=lambda x: x["episode_index"])}


def legacy_load_episodes_stats(local_dir: Path) -> dict:
    episodes_stats = load_jsonlines(local_dir / LEGACY_EPISODES_STATS_PATH)
    return {
        item["episode_index"]: cast_stats_to_numpy(item["stats"])
        for item in sorted(episodes_stats, key=lambda x: x["episode_index"])
    }


def legacy_load_tasks(local_dir: Path) -> tuple[dict, dict]:
    tasks = load_jsonlines(local_dir / LEGACY_TASKS_PATH)
    tasks = {item["task_index"]: item["task"] for item in sorted(tasks, key=lambda x: x["task_index"])}
    task_to_task_index = {task: task_index for task_index, task in tasks.items()}
    return tasks, task_to_task_index


def validate_local_dataset_version(local_path: Path) -> None:
    """Validate that the local dataset has the expected v2.1 version."""
    info = load_info(local_path)
    dataset_version = info.codebase_version or "unknown"
    if dataset_version != V21:
        raise ValueError(
            f"Local dataset has codebase version '{dataset_version}', expected '{V21}'. "
            f"This script is specifically for converting v2.1 datasets to v3.0."
        )


def convert_tasks(root, new_root):
    logging.info(f"Converting tasks from {root} to {new_root}")
    tasks, _ = legacy_load_tasks(root)
    task_indices = tasks.keys()
    task_strings = tasks.values()
    df_tasks = pd.DataFrame({"task_index": task_indices}, index=pd.Index(task_strings, name="task"))
    write_tasks(df_tasks, new_root)


def concat_data_files(paths_to_cat, new_root, chunk_idx, file_idx, image_keys):
    # TODO(rcadene): to save RAM use Dataset.from_parquet(file) and concatenate_datasets
    dataframes = [pd.read_parquet(file) for file in paths_to_cat]
    # Concatenate all DataFrames along rows
    concatenated_df = pd.concat(dataframes, ignore_index=True)

    path = new_root / DEFAULT_DATA_PATH.format(chunk_index=chunk_idx, file_index=file_idx)
    path.parent.mkdir(parents=True, exist_ok=True)

    if len(image_keys) > 0:
        schema = pa.Schema.from_pandas(concatenated_df)
        features = Features.from_arrow_schema(schema)
        for key in image_keys:
            features[key] = Image()
        schema = features.arrow_schema
    else:
        schema = None

    concatenated_df.to_parquet(path, index=False, schema=schema)


def convert_data(
    root: Path,
    new_root: Path,
    data_file_size_in_mb: int,
    io_workers: int = 1,
):
    data_dir = root / "data"
    ep_paths = sorted(data_dir.glob("*/*.parquet"))

    image_keys = get_image_keys(root)

    logging.info(f"Converting data files from {len(ep_paths)} episodes")

    probed_metadata = _parallel_map_ordered(_probe_parquet_metadata, ep_paths, io_workers)

    chunk_idx = 0
    file_idx = 0
    size_in_mb = 0
    num_frames = 0
    paths_to_cat: list[Path] = []
    episodes_metadata = []
    write_groups: list[DataWriteGroup] = []

    for ep_idx, (ep_path, (ep_size_in_mb, ep_num_frames)) in enumerate(
        zip(ep_paths, probed_metadata, strict=True)
    ):
        if size_in_mb + ep_size_in_mb >= data_file_size_in_mb and len(paths_to_cat) > 0:
            write_groups.append(
                DataWriteGroup(
                    paths_to_cat=tuple(paths_to_cat),
                    chunk_idx=chunk_idx,
                    file_idx=file_idx,
                )
            )
            chunk_idx, file_idx = update_chunk_file_indices(chunk_idx, file_idx, DEFAULT_CHUNK_SIZE)
            size_in_mb = 0
            paths_to_cat = []

        ep_metadata = {
            "episode_index": ep_idx,
            "data/chunk_index": chunk_idx,
            "data/file_index": file_idx,
            "dataset_from_index": num_frames,
            "dataset_to_index": num_frames + ep_num_frames,
        }
        size_in_mb += ep_size_in_mb
        num_frames += ep_num_frames
        episodes_metadata.append(ep_metadata)
        paths_to_cat.append(ep_path)

    if paths_to_cat:
        write_groups.append(
            DataWriteGroup(
                paths_to_cat=tuple(paths_to_cat),
                chunk_idx=chunk_idx,
                file_idx=file_idx,
            )
        )

    max_data_write_workers = min(io_workers, DEFAULT_MAX_DATA_WRITE_WORKERS)
    write_tasks = [
        lambda group=group: concat_data_files(
            list(group.paths_to_cat), new_root, group.chunk_idx, group.file_idx, image_keys
        )
        for group in write_groups
    ]
    _run_write_tasks(write_tasks, max_data_write_workers, desc="write data files")

    return episodes_metadata


def get_video_keys(root):
    info = load_info(root)
    features = info.features
    video_keys = [key for key, ft in features.items() if ft["dtype"] == "video"]
    return video_keys


def get_image_keys(root):
    info = load_info(root)
    features = info.features
    image_keys = [key for key, ft in features.items() if ft["dtype"] == "image"]
    return image_keys


def convert_videos(
    root: Path,
    new_root: Path,
    video_file_size_in_mb: int,
    io_workers: int = 1,
):
    logging.info(f"Converting videos from {root} to {new_root}")

    video_keys = get_video_keys(root)
    if len(video_keys) == 0:
        return None

    video_keys = sorted(video_keys)

    camera_workers = min(len(video_keys), max(1, io_workers))
    per_camera_io_workers = max(1, io_workers // camera_workers)

    if camera_workers <= 1:
        eps_metadata_per_cam = [
            convert_videos_of_camera(root, new_root, camera, video_file_size_in_mb, per_camera_io_workers)
            for camera in video_keys
        ]
    else:
        eps_metadata_per_cam = [None] * len(video_keys)
        with ThreadPoolExecutor(max_workers=camera_workers) as executor:
            future_to_idx = {
                executor.submit(
                    convert_videos_of_camera,
                    root,
                    new_root,
                    camera,
                    video_file_size_in_mb,
                    per_camera_io_workers,
                ): idx
                for idx, camera in enumerate(video_keys)
            }
            for future in as_completed(future_to_idx):
                idx = future_to_idx[future]
                eps_metadata_per_cam[idx] = future.result()

    num_eps_per_cam = [len(eps_cam_map) for eps_cam_map in eps_metadata_per_cam]
    if len(set(num_eps_per_cam)) != 1:
        raise ValueError(f"All cams dont have same number of episodes ({num_eps_per_cam}).")

    episodes_metadata = []
    num_cameras = len(video_keys)
    num_episodes = num_eps_per_cam[0]
    for ep_idx in range(num_episodes):
        ep_ids = [eps_metadata_per_cam[cam_idx][ep_idx]["episode_index"] for cam_idx in range(num_cameras)]
        ep_ids += [ep_idx]
        if len(set(ep_ids)) != 1:
            raise ValueError(f"All episode indices need to match ({ep_ids}).")

        ep_dict = {}
        for cam_idx in range(num_cameras):
            ep_dict.update(eps_metadata_per_cam[cam_idx][ep_idx])
        episodes_metadata.append(ep_dict)

    return episodes_metadata


def convert_videos_of_camera(
    root: Path,
    new_root: Path,
    video_key: str,
    video_file_size_in_mb: int,
    io_workers: int = 1,
):
    videos_dir = root / "videos"
    ep_paths = sorted(videos_dir.glob(f"*/{video_key}/*.mp4"))

    probed_metadata = _parallel_map_ordered(_probe_video_metadata, ep_paths, io_workers)

    ep_idx = 0
    chunk_idx = 0
    file_idx = 0
    size_in_mb = 0.0
    duration_in_s = 0.0
    paths_to_cat: list[Path] = []
    episodes_metadata: list[dict] = []
    write_groups: list[VideoWriteGroup] = []

    for ep_path, (ep_size_in_mb, ep_duration_in_s) in zip(ep_paths, probed_metadata, strict=True):
        if size_in_mb + ep_size_in_mb >= video_file_size_in_mb and len(paths_to_cat) > 0:
            episode_indices = tuple(range(ep_idx - len(paths_to_cat), ep_idx))
            write_groups.append(
                VideoWriteGroup(
                    paths_to_cat=tuple(paths_to_cat),
                    chunk_idx=chunk_idx,
                    file_idx=file_idx,
                    video_key=video_key,
                    episode_indices=episode_indices,
                )
            )
            for past_ep_idx in episode_indices:
                episodes_metadata[past_ep_idx][f"videos/{video_key}/chunk_index"] = chunk_idx
                episodes_metadata[past_ep_idx][f"videos/{video_key}/file_index"] = file_idx

            chunk_idx, file_idx = update_chunk_file_indices(chunk_idx, file_idx, DEFAULT_CHUNK_SIZE)
            size_in_mb = 0.0
            duration_in_s = 0.0
            paths_to_cat = []

        ep_metadata = {
            "episode_index": ep_idx,
            f"videos/{video_key}/chunk_index": chunk_idx,
            f"videos/{video_key}/file_index": file_idx,
            f"videos/{video_key}/from_timestamp": duration_in_s,
            f"videos/{video_key}/to_timestamp": duration_in_s + ep_duration_in_s,
        }
        episodes_metadata.append(ep_metadata)

        paths_to_cat.append(ep_path)
        size_in_mb += ep_size_in_mb
        duration_in_s += ep_duration_in_s
        ep_idx += 1

    if paths_to_cat:
        episode_indices = tuple(range(ep_idx - len(paths_to_cat), ep_idx))
        write_groups.append(
            VideoWriteGroup(
                paths_to_cat=tuple(paths_to_cat),
                chunk_idx=chunk_idx,
                file_idx=file_idx,
                video_key=video_key,
                episode_indices=episode_indices,
            )
        )
        for past_ep_idx in episode_indices:
            episodes_metadata[past_ep_idx][f"videos/{video_key}/chunk_index"] = chunk_idx
            episodes_metadata[past_ep_idx][f"videos/{video_key}/file_index"] = file_idx

    max_video_write_workers = min(io_workers, 4)
    write_tasks = [
        lambda group=group: concatenate_video_files(
            list(group.paths_to_cat),
            new_root
            / DEFAULT_VIDEO_PATH.format(
                video_key=group.video_key, chunk_index=group.chunk_idx, file_index=group.file_idx
            ),
        )
        for group in write_groups
    ]
    _run_write_tasks(write_tasks, max_video_write_workers, desc=f"write videos of {video_key}")

    return episodes_metadata


def generate_episode_metadata_dict(
    episodes_legacy_metadata, episodes_metadata, episodes_stats, episodes_videos=None
):
    num_episodes = len(episodes_metadata)
    episodes_legacy_metadata_vals = list(episodes_legacy_metadata.values())
    episodes_stats_vals = list(episodes_stats.values())
    episodes_stats_keys = list(episodes_stats.keys())

    for i in range(num_episodes):
        ep_legacy_metadata = episodes_legacy_metadata_vals[i]
        ep_metadata = episodes_metadata[i]
        ep_stats = episodes_stats_vals[i]

        ep_ids_set = {
            ep_legacy_metadata["episode_index"],
            ep_metadata["episode_index"],
            episodes_stats_keys[i],
        }

        if episodes_videos is None:
            ep_video = {}
        else:
            ep_video = episodes_videos[i]
            ep_ids_set.add(ep_video["episode_index"])

        if len(ep_ids_set) != 1:
            raise ValueError(f"Number of episodes is not the same ({ep_ids_set}).")

        ep_dict = {**ep_metadata, **ep_video, **ep_legacy_metadata, **flatten_dict({"stats": ep_stats})}
        ep_dict["meta/episodes/chunk_index"] = 0
        ep_dict["meta/episodes/file_index"] = 0
        yield ep_dict


def convert_episodes_metadata(root, new_root, episodes_metadata, episodes_video_metadata=None):
    logging.info(f"Converting episodes metadata from {root} to {new_root}")

    episodes_legacy_metadata = legacy_load_episodes(root)
    episodes_stats = legacy_load_episodes_stats(root)

    num_eps_set = {len(episodes_legacy_metadata), len(episodes_metadata)}
    if episodes_video_metadata is not None:
        num_eps_set.add(len(episodes_video_metadata))

    if len(num_eps_set) != 1:
        raise ValueError(f"Number of episodes is not the same ({num_eps_set}).")

    ds_episodes = Dataset.from_generator(
        lambda: generate_episode_metadata_dict(
            episodes_legacy_metadata, episodes_metadata, episodes_stats, episodes_video_metadata
        )
    )
    write_episodes(ds_episodes, new_root)

    stats = aggregate_stats(list(episodes_stats.values()))
    write_stats(stats, new_root)


def convert_info(root, new_root, data_file_size_in_mb, video_file_size_in_mb):
    # Load as raw dict to remove legacy v2.1 fields before constructing DatasetInfo.
    info = load_json(root / INFO_PATH)
    info["codebase_version"] = V30
    del info["total_chunks"]
    del info["total_videos"]
    info["data_files_size_in_mb"] = data_file_size_in_mb
    info["video_files_size_in_mb"] = video_file_size_in_mb
    info["data_path"] = DEFAULT_DATA_PATH
    info["video_path"] = DEFAULT_VIDEO_PATH if info["video_path"] is not None else None
    info["fps"] = int(info["fps"])
    logging.info(f"Converting info from {root} to {new_root}")
    for key in info["features"]:
        if info["features"][key]["dtype"] == "video":
            # already has fps in video_info
            continue
        info["features"][key]["fps"] = info["fps"]
    # Convert raw dict to typed DatasetInfo before writing
    dataset_info = DatasetInfo.from_dict(info)
    write_info(dataset_info, new_root)


def convert_dataset(
    repo_id: str | None = None,
    branch: str | None = None,
    data_file_size_in_mb: int | None = None,
    video_file_size_in_mb: int | None = None,
    root: str | Path | None = None,
    push_to_hub: bool = True,
    force_conversion: bool = False,
    io_workers: int | None = None,
    delete_old: bool = False,
):
    if repo_id is None and root is None:
        raise ValueError("Either repo_id or root must be provided.")

    if data_file_size_in_mb is None:
        data_file_size_in_mb = DEFAULT_DATA_FILE_SIZE_IN_MB
    if video_file_size_in_mb is None:
        video_file_size_in_mb = DEFAULT_VIDEO_FILE_SIZE_IN_MB
    if io_workers is None:
        io_workers = _default_io_workers(batch_mode=False)

    if repo_id is None:
        repo_id = Path(root).name

    # First check if the dataset already has a v3.0 version
    if root is None and not force_conversion:
        try:
            print("Trying to download v3.0 version of the dataset from the hub...")
            snapshot_download(repo_id, repo_type="dataset", revision=V30, local_dir=HF_LEROBOT_HOME / repo_id)
            return
        except Exception:
            print("Dataset does not have an uploaded v3.0 version. Continuing with conversion.")

    # Set root based on whether local dataset path is provided
    use_local_dataset = False
    root = HF_LEROBOT_HOME / repo_id if root is None else Path(root)
    if root.exists():
        validate_local_dataset_version(root)
        use_local_dataset = True
        print(f"Using local dataset at {root}")

    old_root = root.parent / f"{root.name}_old"
    new_root = root.parent / f"{root.name}_v30"
    expected_num_episodes: int | None = None

    # Handle old_root cleanup if both old_root and root exist
    if old_root.is_dir() and root.is_dir():
        shutil.rmtree(str(root))
        shutil.move(str(old_root), str(root))

    if new_root.is_dir():
        shutil.rmtree(new_root)

    if not use_local_dataset:
        snapshot_download(
            repo_id,
            repo_type="dataset",
            revision=V21,
            local_dir=root,
        )

    try:
        expected_num_episodes = load_info(root).total_episodes

        convert_info(root, new_root, data_file_size_in_mb, video_file_size_in_mb)
        convert_tasks(root, new_root)
        episodes_metadata = convert_data(root, new_root, data_file_size_in_mb, io_workers=io_workers)
        episodes_videos_metadata = convert_videos(root, new_root, video_file_size_in_mb, io_workers=io_workers)
        convert_episodes_metadata(root, new_root, episodes_metadata, episodes_videos_metadata)

        shutil.move(str(root), str(old_root))
        shutil.move(str(new_root), str(root))

        validate_converted_dataset(root, expected_num_episodes=expected_num_episodes)

        hub_push_success = True
        if push_to_hub:
            hub_api = HfApi()
            try:
                hub_api.delete_tag(repo_id, tag=CODEBASE_VERSION, repo_type="dataset")
            except HTTPError as e:
                print(f"tag={CODEBASE_VERSION} probably doesn't exist. Skipping exception ({e})")
            hub_api.delete_files(
                delete_patterns=["data/chunk*/episode_*", "meta/*.jsonl", "videos/chunk*"],
                repo_id=repo_id,
                revision=branch,
                repo_type="dataset",
            )
            hub_api.create_tag(repo_id, tag=CODEBASE_VERSION, revision=branch, repo_type="dataset")
            LeRobotDataset(repo_id).push_to_hub()

        if delete_old and (not push_to_hub or hub_push_success):
            if old_root.is_dir():
                shutil.rmtree(old_root)
                logging.info(f"Deleted backup directory {old_root}")
    except Exception:
        if new_root.is_dir() and root.is_dir() and old_root.is_dir():
            logging.error(
                f"Conversion failed for {root}. Original data preserved at {old_root}. "
                f"Partial output may exist at {new_root}."
            )
        elif new_root.is_dir() and not root.is_dir() and old_root.is_dir():
            logging.error(
                f"Conversion failed after moving original data to {old_root}. "
                f"Partial output may exist at {new_root}."
            )
        raise


def _convert_dataset_worker(kwargs: dict[str, Any]) -> tuple[str, str, str | None]:
    name = kwargs.get("repo_id") or str(kwargs.get("root"))
    try:
        convert_dataset(**kwargs)
        return name, "success", None
    except Exception as exc:
        logging.exception(f"Failed to convert dataset {name}")
        return name, "failed", str(exc)


def convert_dataset_batch(
    root_dir: str | Path,
    branch: str | None = None,
    data_file_size_in_mb: int | None = None,
    video_file_size_in_mb: int | None = None,
    push_to_hub: bool = False,
    force_conversion: bool = False,
    dataset_workers: int | None = None,
    io_workers: int | None = None,
    delete_old: bool = False,
) -> dict[str, list[str]]:
    root_dir = Path(root_dir)
    datasets, skipped = discover_datasets_in_root_dir(root_dir)

    if len(datasets) == 0:
        print(f"No v2.1 datasets found under {root_dir}")
        for item in skipped:
            print(f"  skipped: {item}")
        return {"success": [], "failed": [], "skipped": skipped}

    if dataset_workers is None:
        dataset_workers = _default_dataset_workers(len(datasets))
    if io_workers is None:
        io_workers = max(1, min(2, (os.cpu_count() or 4) // max(1, dataset_workers)))

    print(
        f"Batch converting {len(datasets)} dataset(s) under {root_dir} "
        f"with dataset_workers={dataset_workers}, io_workers={io_workers}"
    )

    convert_kwargs_list = [
        {
            "repo_id": name,
            "root": str(path),
            "branch": branch,
            "data_file_size_in_mb": data_file_size_in_mb,
            "video_file_size_in_mb": video_file_size_in_mb,
            "push_to_hub": push_to_hub,
            "force_conversion": force_conversion,
            "io_workers": io_workers,
            "delete_old": delete_old,
        }
        for name, path in datasets
    ]

    success: list[str] = []
    failed: list[str] = []

    if dataset_workers <= 1 or len(convert_kwargs_list) <= 1:
        for kwargs in convert_kwargs_list:
            name, status, error = _convert_dataset_worker(kwargs)
            if status == "success":
                success.append(name)
            else:
                failed.append(f"{name}: {error}")
    else:
        with ProcessPoolExecutor(max_workers=dataset_workers) as executor:
            futures = [executor.submit(_convert_dataset_worker, kwargs) for kwargs in convert_kwargs_list]
            for future in as_completed(futures):
                name, status, error = future.result()
                if status == "success":
                    success.append(name)
                else:
                    failed.append(f"{name}: {error}")

    print("\nBatch conversion summary:")
    print(f"  success ({len(success)}): {success}")
    print(f"  failed ({len(failed)}): {failed}")
    print(f"  skipped ({len(skipped)}): {skipped}")

    return {"success": success, "failed": failed, "skipped": skipped}


if __name__ == "__main__":
    init_logging()
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--repo-id",
        type=str,
        default=None,
        help="Repository identifier on Hugging Face: a community or a user name `/` the name of the dataset "
        "(e.g. `lerobot/pusht`, `<USER>/aloha_sim_insertion_human`). Required for single-dataset mode.",
    )
    parser.add_argument(
        "--branch",
        type=str,
        default=None,
        help="Repo branch to push your dataset. Defaults to the main branch.",
    )
    parser.add_argument(
        "--data-file-size-in-mb",
        type=int,
        default=None,
        help="File size in MB. Defaults to 100 for data and 500 for videos.",
    )
    parser.add_argument(
        "--video-file-size-in-mb",
        type=int,
        default=None,
        help="File size in MB. Defaults to 100 for data and 500 for videos.",
    )
    parser.add_argument(
        "--root",
        type=str,
        default=None,
        help="Local directory to use for downloading/writing the dataset. Defaults to $HF_LEROBOT_HOME/repo_id.",
    )
    parser.add_argument(
        "--root-dir",
        type=str,
        default=None,
        help="Parent directory whose first-level subdirectories are local v2.1 datasets to convert in batch.",
    )
    parser.add_argument(
        "--dataset-workers",
        type=int,
        default=None,
        help="Number of parallel processes for batch conversion. Defaults to a conservative CPU-based value.",
    )
    parser.add_argument(
        "--io-workers",
        type=int,
        default=None,
        help="Thread pool size for metadata probing and file writes within each dataset.",
    )
    parser.add_argument(
        "--delete-old",
        type=lambda input: input.lower() == "true",
        default=False,
        help="Delete the {dataset}_old backup directory after successful conversion (default: false).",
    )
    parser.add_argument(
        "--push-to-hub",
        type=lambda input: input.lower() == "true",
        default=True,
        help="Push the converted dataset to the hub.",
    )
    parser.add_argument(
        "--force-conversion",
        action="store_true",
        help="Force conversion even if the dataset already has a v3.0 version.",
    )

    args = parser.parse_args()

    if args.root_dir:
        convert_dataset_batch(
            root_dir=args.root_dir,
            branch=args.branch,
            data_file_size_in_mb=args.data_file_size_in_mb,
            video_file_size_in_mb=args.video_file_size_in_mb,
            push_to_hub=args.push_to_hub,
            force_conversion=args.force_conversion,
            dataset_workers=args.dataset_workers,
            io_workers=args.io_workers,
            delete_old=args.delete_old,
        )
    elif args.repo_id:
        convert_dataset(
            repo_id=args.repo_id,
            branch=args.branch,
            data_file_size_in_mb=args.data_file_size_in_mb,
            video_file_size_in_mb=args.video_file_size_in_mb,
            root=args.root,
            push_to_hub=args.push_to_hub,
            force_conversion=args.force_conversion,
            io_workers=args.io_workers,
            delete_old=args.delete_old,
        )
    else:
        parser.error("Either --repo-id (single dataset) or --root-dir (batch) must be provided.")
