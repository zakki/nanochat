"""Split wiki40b-ja parquet into nanochat-compatible shards."""

from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path
from typing import Iterator, List

import pyarrow as pa
import pyarrow.parquet as pq

DEFAULT_CHARS_PER_SHARD = 5_000_000
DEFAULT_ROW_GROUP_SIZE = 1024
FILENAME_PATTERN = "shard_{:05d}.parquet"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Split wiki40b-ja parquet into nanochat shards")
    parser.add_argument("input_parquet", type=Path, help="Path to wiki40b-ja train.parquet")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Destination directory for shards (default: ~/.cache/nanochat/base_data)",
    )
    parser.add_argument("--start-index", type=int, default=0, help="Index to start shard numbering from")
    parser.add_argument(
        "--chars-per-shard",
        type=int,
        default=DEFAULT_CHARS_PER_SHARD,
        help="Target number of characters per shard before writing",
    )
    parser.add_argument(
        "--row-group-size",
        type=int,
        default=DEFAULT_ROW_GROUP_SIZE,
        help="Parquet row group size for each shard",
    )
    parser.add_argument(
        "--compression-level",
        type=int,
        default=3,
        help="Zstd compression level (consistent with FineWeb shards)",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Continue from last shard index in the output directory",
    )
    parser.add_argument(
        "--column",
        default="text",
        help="Column name to extract from the input parquet",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Scan the input and report shard planning without writing files",
    )
    return parser.parse_args()


def default_output_dir() -> Path:
    base_dir = os.environ.get("NANOCHAT_BASE_DIR")
    if not base_dir:
        from nanochat.common import get_base_dir

        base_dir = get_base_dir()
    return Path(base_dir) / "base_data"


def iter_text_rows(parquet_path: Path, column: str) -> Iterator[str]:
    parquet = pq.ParquetFile(parquet_path)
    for record_batch in parquet.iter_batches(columns=[column]):
        column_data = record_batch.column(0)
        for value in column_data.to_pylist():
            if value is None:
                continue
            if not isinstance(value, str):
                value = str(value)
            yield value


def discover_next_index(output_dir: Path, start_index: int) -> int:
    pattern = re.compile(r"shard_(\d+)\.parquet$")
    existing = []
    if output_dir.exists():
        for name in os.listdir(output_dir):
            match = pattern.fullmatch(name)
            if match:
                existing.append(int(match.group(1)))
    if not existing:
        return start_index
    return max(existing) + 1


def write_shard(
    texts: List[str],
    shard_index: int,
    output_dir: Path,
    row_group_size: int,
    compression_level: int,
    dry_run: bool,
) -> None:
    if not texts:
        return
    filename = FILENAME_PATTERN.format(shard_index)
    output_dir.mkdir(parents=True, exist_ok=True)
    shard_path = output_dir / filename
    tmp_path = shard_path.with_suffix(shard_path.suffix + ".tmp")

    if dry_run:
        print(f"[dry-run] would write {shard_path} with {len(texts)} rows")
        return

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


def main() -> None:
    args = parse_args()

    output_dir = args.output_dir or default_output_dir()
    next_index = args.start_index
    if args.resume:
        next_index = discover_next_index(output_dir, args.start_index)

    buffer: List[str] = []
    char_count = 0
    total_rows = 0
    shards_written = 0

    for text in iter_text_rows(args.input_parquet, args.column):
        text_len = len(text)
        if text_len == 0:
            continue
        buffer.append(text)
        char_count += text_len
        total_rows += 1

        if char_count >= args.chars_per_shard and len(buffer) % args.row_group_size == 0:
            write_shard(buffer, next_index, output_dir, args.row_group_size, args.compression_level, args.dry_run)
            shards_written += 1
            next_index += 1
            buffer = []
            char_count = 0

    if buffer:
        write_shard(buffer, next_index, output_dir, args.row_group_size, args.compression_level, args.dry_run)
        shards_written += 1

    print(
        "Done. rows=%d shards=%d last_index=%d" % (total_rows, shards_written, next_index)
    )


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(1)
