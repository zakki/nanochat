"""Simplified shard merger with proportional file-level scheduling.

The script targets scenarios where we cannot materialise every document in
memory, and the original heap-based scheduler is overkill. It schedules files
per dataset according to running character totals so that each corpus stays
close to its desired weight while we stream documents into output shards.
"""

from __future__ import annotations

import argparse
import math
import os
import random
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple

import pyarrow as pa
import pyarrow.parquet as pq

DEFAULT_CHARS_PER_SHARD = 250_000_000
DEFAULT_ROW_GROUP_SIZE = 1024
FILENAME_PATTERN = "shard_{:05d}.parquet"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Merge shard directories while keeping dataset usage balanced"
    )
    parser.add_argument(
        "input_dirs",
        nargs="+",
        type=Path,
        help="Source directories containing shard_*.parquet files",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Directory where merged shards will be written",
    )
    parser.add_argument(
        "--start-index",
        type=int,
        default=0,
        help="Index to start shard numbering from",
    )
    parser.add_argument(
        "--chars-per-shard",
        type=int,
        default=DEFAULT_CHARS_PER_SHARD,
        help="Approximate number of characters per output shard",
    )
    parser.add_argument(
        "--row-group-size",
        type=int,
        default=DEFAULT_ROW_GROUP_SIZE,
        help="Parquet row group size for output shards",
    )
    parser.add_argument(
        "--compression-level",
        type=int,
        default=3,
        help="Zstd compression level for output shards",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for buffer shuffling before writing",
    )
    return parser.parse_args()


def list_shard_files(directory: Path) -> List[Path]:
    if not directory.is_dir():
        return []
    files = [p for p in directory.iterdir() if p.suffix == ".parquet" and not p.name.endswith(".tmp")]
    files.sort(key=_sort_key)
    return files


def _sort_key(path: Path) -> Tuple[int, str]:
    match = re.search(r"(\d+)", path.name)
    if match:
        return (int(match.group(1)), path.name)
    return (2 ** 31, path.name)


def discover_next_index(output_dir: Path, start_index: int) -> int:
    pattern = re.compile(r"shard_(\d+)\.parquet$")
    if not output_dir.is_dir():
        return start_index
    candidates: List[int] = []
    for name in os.listdir(output_dir):
        match = pattern.fullmatch(name)
        if match:
            candidates.append(int(match.group(1)))
    if not candidates:
        return start_index
    return max(candidates) + 1


def iter_texts_from_shard(shard_path: Path, column: str = "text") -> Iterable[str]:
    parquet = pq.ParquetFile(shard_path)
    for record_batch in parquet.iter_batches(columns=[column]):
        column_data = record_batch.column(0)
        for value in column_data.to_pylist():
            if value is None:
                continue
            if not isinstance(value, str):
                value = str(value)
            value = value.strip()
            if not value:
                continue
            yield value


def write_shard(
    texts: List[str],
    shard_index: int,
    output_dir: Path,
    row_group_size: int,
    compression_level: int,
) -> None:
    if not texts:
        return
    filename = FILENAME_PATTERN.format(shard_index)
    output_dir.mkdir(parents=True, exist_ok=True)
    shard_path = output_dir / filename
    tmp_path = shard_path.with_suffix(shard_path.suffix + ".tmp")

    table = pa.table({"text": pa.array(texts)})
    pq.write_table(
        table,
        tmp_path,
        row_group_size=row_group_size,
        compression="zstd",
        compression_level=compression_level,
        use_dictionary=False,
        write_statistics=False,
    )
    tmp_path.replace(shard_path)
    print(f"Wrote {shard_path} ({len(texts)} rows)")


def flush_buffer(
    buffer: List[Tuple[str, int]],
    shard_index: int,
    chars_per_shard: int,
    row_group_size: int,
    output_dir: Path,
    compression_level: int,
    rng: random.Random,
    buffer_chars: int,
) -> Tuple[int, int]:
    rng.shuffle(buffer)
    selected: List[str] = []
    selected_chars = 0
    count = 0
    for text, length in buffer:
        selected.append(text)
        selected_chars += length
        count += 1
        if selected_chars >= chars_per_shard and count % row_group_size == 0:
            break

    new_buffer_chars = buffer_chars
    if selected:
        write_shard(selected, shard_index, output_dir, row_group_size, compression_level)
        shard_index += 1
        del buffer[:count]
        new_buffer_chars -= selected_chars
    return shard_index, new_buffer_chars


def prepare_datasets(
    directories: Sequence[Path],
) -> List[Path]:
    shard_lists: List[Path] = []
    for directory in directories:
        files = list_shard_files(directory)
        shard_lists.extend(files)

    return shard_lists


def merge_datasets(
    datasets: List[Path],
    output_dir: Path,
    start_index: int,
    chars_per_shard: int,
    row_group_size: int,
    compression_level: int,
    rng: random.Random,
) -> None:
    if not datasets:
        print("No shard data found in provided directories", file=sys.stderr)
        sys.exit(1)
    rng.shuffle(datasets)

    train_buffer: List[Tuple[str, int]] = []
    train_chars = 0
    total_chars = 0
    shard_index = start_index

    for shard_path in datasets:
        print(f"Scheduling {shard_path}")

        file_chars = 0
        for text in iter_texts_from_shard(shard_path):
            length = len(text)
            if length <= 0:
                continue
            train_buffer.append((text, length))
            train_chars += length
            total_chars += length
            file_chars += length

        if train_chars >= chars_per_shard * 10 and len(train_buffer) >= row_group_size:
            print("Flushing buffer to control memory usage...")
            while train_chars >= chars_per_shard * 5 and len(train_buffer) >= row_group_size:
                shard_index, train_chars = flush_buffer(
                    train_buffer,
                    shard_index,
                    chars_per_shard,
                    row_group_size,
                    output_dir,
                    compression_level,
                    rng,
                    train_chars,
                )

        if file_chars == 0:
            # Skip empty files but continue scheduling others.
            continue

    if train_buffer:
        while train_chars >= chars_per_shard and len(train_buffer) >= row_group_size:
            shard_index, _ = flush_buffer(
                train_buffer,
                shard_index,
                chars_per_shard,
                row_group_size,
                output_dir,
                compression_level,
                rng,
                train_chars,
            )

    print(f"Done. last_index={shard_index}")


def main() -> None:
    args = parse_args()

    rng = random.Random(args.seed)

    datasets = prepare_datasets(args.input_dirs)

    output_dir = args.output_dir
    start_index = args.start_index

    merge_datasets(
        datasets,
        output_dir,
        start_index,
        args.chars_per_shard,
        args.row_group_size,
        args.compression_level,
        rng,
    )


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(1)
