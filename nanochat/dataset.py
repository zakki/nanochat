"""
The base/pretraining dataset is a set of parquet files.
This file contains utilities for:
- iterating over the parquet files and yielding documents from it
- download the files on demand if they are not on disk

For details of how the dataset was prepared, see `repackage_data_reference.py`.
"""

import os
import re
import argparse
import time
import requests
import pyarrow.parquet as pq
from multiprocessing import Pool

from nanochat.common import get_base_dir

# -----------------------------------------------------------------------------
# The specifics of the current pretraining dataset

# The URL on the internet where the data is hosted and downloaded from on demand
BASE_URL = "https://huggingface.co/datasets/karpathy/fineweb-edu-100b-shuffle/resolve/main"
MAX_SHARD = 1822 # the last datashard is shard_01822.parquet
index_to_filename = lambda index: f"shard_{index:05d}.parquet" # format of the filenames
base_dir = get_base_dir()
DATA_DIR = os.path.join(base_dir, "base_data")
os.makedirs(DATA_DIR, exist_ok=True)

# Additional data roots can be specified via env var (pathsep separated).
_extra_data_dirs = os.environ.get("NANOCHAT_EXTRA_DATA_DIRS", "")
EXTRA_DATA_DIRS = [
    os.path.abspath(path)
    for path in _extra_data_dirs.split(os.pathsep)
    if path.strip()
]
for directory in EXTRA_DATA_DIRS:
    os.makedirs(directory, exist_ok=True)

DATA_DIRS = [DATA_DIR, *EXTRA_DATA_DIRS]


def _sort_key(filepath):
    """Sort shard paths numerically by shard id when available."""

    basename = os.path.basename(filepath)
    match = re.search(r"(\d+)", basename)
    return (int(match.group(1)) if match else float("inf"), basename, filepath)

# -----------------------------------------------------------------------------
# These functions are useful utilities to other modules, can/should be imported

def _parquet_files_in_dir(directory):
    files = []
    if not os.path.isdir(directory):
        return files
    for filename in os.listdir(directory):
        if not filename.endswith('.parquet') or filename.endswith('.tmp'):
            continue
        files.append(os.path.join(directory, filename))
    files.sort(key=_sort_key)
    return files


def list_parquet_files(data_dirs=None):
    """Return sorted parquet file paths from one or more data directories."""

    dirs = DATA_DIRS if data_dirs is None else data_dirs
    parquet_paths = []
    for directory in dirs:
        parquet_paths.extend(_parquet_files_in_dir(directory))
    parquet_paths.sort(key=_sort_key)
    return parquet_paths


def list_parquet_files_grouped(data_dirs=None):
    """Return parquet file paths grouped by directory, preserving shard order."""

    dirs = DATA_DIRS if data_dirs is None else data_dirs
    return [_parquet_files_in_dir(directory) for directory in dirs]

def parquets_iter_batched(split, start=0, step=1):
    """
    Iterate through the dataset, in batches of underlying row_groups for efficiency.
    - split can be "train" or "val". the last parquet file will be val.
    - start/step are useful for skipping rows in DDP. e.g. start=rank, step=world_size
    """
    assert split in ["train", "val"], "split must be 'train' or 'val'"
    grouped_paths = list_parquet_files_grouped()
    if split == "train":
        parquet_paths = [path for paths in grouped_paths for path in paths[:-1]]
    else:
        parquet_paths = [paths[-1] for paths in grouped_paths if paths]
    for filepath in parquet_paths:
        pf = pq.ParquetFile(filepath)
        for rg_idx in range(start, pf.num_row_groups, step):
            rg = pf.read_row_group(rg_idx)
            texts = rg.column('text').to_pylist()
            yield texts

# -----------------------------------------------------------------------------
def download_single_file(index):
    """ Downloads a single file index, with some backoff """

    # Construct the local filepath for this file and skip if it already exists
    filename = index_to_filename(index)
    filepath = os.path.join(DATA_DIR, filename)
    if os.path.exists(filepath):
        print(f"Skipping {filepath} (already exists)")
        return True

    # Construct the remote URL for this file
    url = f"{BASE_URL}/{filename}"
    print(f"Downloading {filename}...")

    # Download with retries
    max_attempts = 5
    for attempt in range(1, max_attempts + 1):
        try:
            response = requests.get(url, stream=True, timeout=30)
            response.raise_for_status()
            # Write to temporary file first
            temp_path = filepath + f".tmp"
            with open(temp_path, 'wb') as f:
                for chunk in response.iter_content(chunk_size=1024 * 1024):  # 1MB chunks
                    if chunk:
                        f.write(chunk)
            # Move temp file to final location
            os.rename(temp_path, filepath)
            print(f"Successfully downloaded {filename}")
            return True

        except (requests.RequestException, IOError) as e:
            print(f"Attempt {attempt}/{max_attempts} failed for {filename}: {e}")
            # Clean up any partial files
            for path in [filepath + f".tmp", filepath]:
                if os.path.exists(path):
                    try:
                        os.remove(path)
                    except:
                        pass
            # Try a few times with exponential backoff: 2^attempt seconds
            if attempt < max_attempts:
                wait_time = 2 ** attempt
                print(f"Waiting {wait_time} seconds before retry...")
                time.sleep(wait_time)
            else:
                print(f"Failed to download {filename} after {max_attempts} attempts")
                return False

    return False


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download FineWeb-Edu 100BT dataset shards")
    parser.add_argument("-n", "--num-files", type=int, default=-1, help="Number of shards to download (default: -1), -1 = disable")
    parser.add_argument("-w", "--num-workers", type=int, default=4, help="Number of parallel download workers (default: 4)")
    args = parser.parse_args()

    num = MAX_SHARD + 1 if args.num_files == -1 else min(args.num_files, MAX_SHARD + 1)
    ids_to_download = list(range(num))
    print(f"Downloading {len(ids_to_download)} shards using {args.num_workers} workers...")
    print(f"Target directory: {DATA_DIR}")
    print()
    with Pool(processes=args.num_workers) as pool:
        results = pool.map(download_single_file, ids_to_download)

    # Report results
    successful = sum(1 for success in results if success)
    print(f"Done! Downloaded: {successful}/{len(ids_to_download)} shards to {DATA_DIR}")
