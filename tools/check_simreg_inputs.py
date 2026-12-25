"""Read-only checks for the local tokenizer and Megatron mmap pair."""
import argparse
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer

from megatron.data.dataset_utils import get_train_valid_test_split_
from megatron.data.indexed_dataset import MMapIndexedDataset


def check_inputs(tokenizer_path, data_path, full_scan=False):
    if not Path(tokenizer_path).is_dir():
        raise ValueError("Expected a local Hugging Face tokenizer directory.")
    if data_path.endswith((".bin", ".idx")):
        raise ValueError("Pass the common data prefix without .bin or .idx.")
    data_file, index_file = Path(data_path + ".bin"), Path(data_path + ".idx")
    for path in (data_file, index_file):
        if not path.is_file() or not path.stat().st_size:
            raise ValueError(f"Missing or empty file {path}")
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, local_files_only=True)
    vocab_size = len(tokenizer)
    if tokenizer.eos_token_id is None or not 0 <= tokenizer.eos_token_id < vocab_size:
        raise ValueError("A valid EOS token is required for the EOD marker.")
    if set(tokenizer.get_vocab().values()) != set(range(vocab_size)):
        raise ValueError("Expected contiguous token IDs starting at zero.")

    with index_file.open("rb") as stream:
        if stream.read(9) != MMapIndexedDataset.Index._HDR_MAGIC:
            raise ValueError("The index is not in Megatron mmap format.")
    index = MMapIndexedDataset.Index(str(index_file), skip_warmup=True)
    dtype = np.dtype(index.dtype)
    if not np.issubdtype(dtype, np.integer):
        raise ValueError("Token IDs must have an integer dtype.")
    _, split, end, _ = get_train_valid_test_split_("98,2,0", len(index))
    if not 0 < split < end or (index.sizes < 0).any():
        raise ValueError("Invalid record lengths or empty train/validation split.")
    train_tokens = int(index.sizes[:split].sum(dtype=np.int64))
    valid_tokens = int(index.sizes[split:end].sum(dtype=np.int64))
    if min(train_tokens, valid_tokens) < 2049:
        raise ValueError("Each split needs at least one 2,049-token sample for these presets.")
    total = train_tokens + valid_tokens
    if total * dtype.itemsize != data_file.stat().st_size:
        raise ValueError("Data size does not agree with the index and its dtype.")
    ids = np.memmap(data_file, dtype=dtype, mode="r")
    block = 1 << 20
    if full_scan:
        ranges = ((start, min(total, start + block)) for start in range(0, total, block))
    else:
        width = min(block, total // 3)
        ranges = [(0, total)] if total <= 3 * block else [
            (0, width), ((total - width) // 2, (total + width) // 2),
            (total - width, total)]
    checked = zeros = 0
    for start, stop in ranges:
        values = ids[start:stop]
        if values.min() < 0 or values.max() >= vocab_size:
            raise ValueError(f"Token ID outside [0, {vocab_size}) in [{start}, {stop}).")
        checked += values.size
        zeros += int(np.count_nonzero(values == 0))
    if zeros == checked:
        raise ValueError("Every inspected target is ignored by cross-entropy (ID 0).")
    print(f"Vocabulary {vocab_size:,}, EOS ID {tokenizer.eos_token_id}, dtype {dtype}")
    print(f"Train {train_tokens:,} tokens, validation {valid_tokens:,} tokens")
    print(f"PASS. Checked {checked:,} of {total:,} IDs, including {zeros:,} zeros.")
    print("Confirm the same tokenizer was used to encode these data.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer-path", required=True)
    parser.add_argument("--data-path", required=True, help="Prefix without .bin or .idx")
    parser.add_argument("--full-scan", action="store_true", help="Read every token ID")
    opts = parser.parse_args()
    try:
        check_inputs(opts.tokenizer_path, opts.data_path, opts.full_scan)
    except (AssertionError, KeyError, OSError, ValueError) as err:
        parser.error(str(err) or "Invalid mmap index.")
