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

"""
Detect schema mismatches between LeRobot parquet files and meta/info.json, then
optionally add missing parquet columns to the dataset metadata.

Usage (dry-run):
```bash
python src/lerobot/scripts/sync_dataset_info_from_parquet.py \
    --root=/path/to/dataset
```

Apply metadata updates:
```bash
python src/lerobot/scripts/sync_dataset_info_from_parquet.py \
    --root=/path/to/dataset \
    --apply
```
"""

from __future__ import annotations

import argparse
import logging
import shutil
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from lerobot.datasets.feature_utils import get_hf_features_from_features
from lerobot.datasets.io_utils import load_info, write_info
from lerobot.utils.utils import init_logging

PARQUET_EXCLUDED_DTYPES = {"video", "image"}


def _arrow_value_dtype(arrow_type: pa.DataType) -> str:
    if pa.types.is_float32(arrow_type) or pa.types.is_float64(arrow_type):
        return "float32"
    if pa.types.is_int8(arrow_type) or pa.types.is_int16(arrow_type):
        return "int16"
    if pa.types.is_int32(arrow_type):
        return "int32"
    if pa.types.is_int64(arrow_type):
        return "int64"
    if pa.types.is_uint8(arrow_type):
        return "uint8"
    if pa.types.is_boolean(arrow_type):
        return "bool"
    if pa.types.is_string(arrow_type) or pa.types.is_large_string(arrow_type):
        return "string"
    raise ValueError(f"Unsupported Arrow scalar type: {arrow_type}")


def _infer_feature_from_arrow(field: pa.Field, table: pa.Table) -> dict:
    arrow_type = field.type
    if pa.types.is_list(arrow_type) or pa.types.is_large_list(arrow_type):
        value_type = arrow_type.value_type
        dtype = _arrow_value_dtype(value_type)
        column = table.column(field.name)
        length = None
        for value in column:
            if value.is_valid:
                py_value = value.as_py()
                if py_value is not None:
                    length = len(py_value)
                    break
        if length is None:
            raise ValueError(f"Could not infer list length for column '{field.name}'")
        return {"dtype": dtype, "shape": [length], "names": None}
    return {"dtype": _arrow_value_dtype(arrow_type), "shape": [1], "names": None}


def _parquet_feature_keys(features: dict) -> set[str]:
    return {key for key, ft in features.items() if ft.get("dtype") not in PARQUET_EXCLUDED_DTYPES}


def _find_parquet_files(root: Path) -> list[Path]:
    data_dir = root / "data"
    paths = sorted(data_dir.glob("*/*.parquet"))
    if not paths:
        raise FileNotFoundError(f"No parquet files found under {data_dir}")
    return paths


def _read_schema_sample(path: Path) -> pa.Table:
    parquet_file = pq.ParquetFile(path)
    if parquet_file.num_row_groups == 0:
        return parquet_file.read()
    return parquet_file.read_row_group(0)


def _collect_parquet_schema(parquet_paths: list[Path]) -> tuple[set[str], dict[str, dict]]:
    """Scan parquet files and return the union of columns plus inferred feature specs."""
    all_columns: set[str] = set()
    inferred_features: dict[str, dict] = {}

    for path in parquet_paths:
        schema = pq.read_schema(path)
        table = _read_schema_sample(path)
        file_columns = set(schema.names)
        all_columns |= file_columns

        for field in schema:
            if field.name not in inferred_features:
                inferred_features[field.name] = _infer_feature_from_arrow(field, table)
                continue

            current = inferred_features[field.name]
            candidate = _infer_feature_from_arrow(field, table)
            if current != candidate:
                raise ValueError(
                    f"Inconsistent schema for column '{field.name}' in {path}.\n"
                    f"  existing: {current}\n"
                    f"  found:    {candidate}"
                )

    return all_columns, inferred_features


def analyze_dataset(root: Path) -> dict:
    info = load_info(root)
    features = dict(info.features)
    parquet_paths = _find_parquet_files(root)

    parquet_columns, inferred_features = _collect_parquet_schema(parquet_paths)
    info_parquet_keys = _parquet_feature_keys(features)

    missing_in_info = sorted(parquet_columns - info_parquet_keys)
    missing_in_parquet = sorted(info_parquet_keys - parquet_columns)

    return {
        "info": info,
        "features": features,
        "parquet_paths": parquet_paths,
        "parquet_columns": parquet_columns,
        "inferred_features": inferred_features,
        "missing_in_info": missing_in_info,
        "missing_in_parquet": missing_in_parquet,
    }


def _validate_with_hf_features(features: dict) -> None:
    get_hf_features_from_features(features)


def patch_info_features(analysis: dict) -> dict[str, dict]:
    patched = dict(analysis["features"])
    fps = analysis["info"].fps
    for key in analysis["missing_in_info"]:
        feature = dict(analysis["inferred_features"][key])
        feature["fps"] = fps
        patched[key] = feature
    return patched


def apply_metadata_patch(root: Path, analysis: dict) -> None:
    if not analysis["missing_in_info"]:
        logging.info("No metadata changes needed.")
        return

    info_path = root / "meta" / "info.json"
    backup_path = info_path.with_suffix(".json.bak")
    shutil.copy2(info_path, backup_path)
    logging.info("Backed up %s -> %s", info_path, backup_path)

    patched_features = patch_info_features(analysis)
    _validate_with_hf_features(patched_features)

    info = analysis["info"]
    info.features = patched_features
    write_info(info, root)
    logging.info("Updated %s with %d new feature(s).", info_path, len(analysis["missing_in_info"]))


def print_report(analysis: dict) -> None:
    parquet_paths = analysis["parquet_paths"]
    print(f"Dataset root: {parquet_paths[0].parents[2]}")
    print(f"Parquet files scanned: {len(parquet_paths)}")
    print(f"Parquet columns ({len(analysis['parquet_columns'])}): {sorted(analysis['parquet_columns'])}")
    print(f"info.json parquet-backed features ({len(_parquet_feature_keys(analysis['features']))}):")
    print(f"  {sorted(_parquet_feature_keys(analysis['features']))}")

    if analysis["missing_in_info"]:
        print("\nColumns present in parquet but missing from info.json:")
        for key in analysis["missing_in_info"]:
            print(f"  - {key}: {analysis['inferred_features'][key]}")
    else:
        print("\nNo parquet columns are missing from info.json.")

    if analysis["missing_in_parquet"]:
        print("\nColumns declared in info.json but absent from parquet (excluding video/image):")
        for key in analysis["missing_in_parquet"]:
            print(f"  - {key}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Detect parquet/info.json schema mismatches and optionally patch info.json."
    )
    parser.add_argument(
        "--root",
        type=Path,
        required=True,
        help="Path to the LeRobot dataset root (contains meta/, data/, videos/).",
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Write missing parquet columns into meta/info.json (creates a .bak backup first).",
    )
    return parser.parse_args()


def main() -> None:
    init_logging()
    args = parse_args()
    root = args.root.expanduser().resolve()

    if not (root / "meta" / "info.json").is_file():
        raise FileNotFoundError(f"Missing meta/info.json under dataset root: {root}")

    analysis = analyze_dataset(root)
    print_report(analysis)

    if args.apply:
        apply_metadata_patch(root, analysis)
    elif analysis["missing_in_info"]:
        print("\nDry-run only. Re-run with --apply to update meta/info.json.")


if __name__ == "__main__":
    main()
