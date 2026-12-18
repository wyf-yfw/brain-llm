"""Byte-level tokenizer, dataset download/caching and batching utilities."""

from __future__ import annotations

import os
import urllib.error
import urllib.request
from typing import List, Optional, Sequence, Tuple

import numpy as np
import torch

DATASET_URLS = {
    "tinystories_valid": "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-valid.txt",
    "tinyshakespeare": "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt",
}

_FALLBACK_NAME = "tinyshakespeare"


class ByteTokenizer:
    """Simple UTF-8 byte tokenizer with a fixed vocabulary of size 256."""

    vocab_size: int = 256

    def encode(self, text: str) -> List[int]:
        return list(text.encode("utf-8"))

    def decode(self, ids: Sequence[int]) -> str:
        return bytes(int(i) & 0xFF for i in ids).decode("utf-8", errors="replace")


def _download(url: str, dest: str, timeout: float = 60.0) -> None:
    tmp = dest + ".part"
    req = urllib.request.Request(url, headers={"User-Agent": "brain-llm/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp, open(tmp, "wb") as f:
        while True:
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
    os.replace(tmp, dest)


def ensure_dataset(name: str = "tinystories_valid", data_dir: str = "/home/wyf/brain/data") -> str:
    """Ensure a named corpus is cached locally and return its path.

    Downloads from the preset URL list; if the requested dataset fails to
    download, automatically falls back to ``tinyshakespeare``.
    """
    if name not in DATASET_URLS:
        raise ValueError(
            f"Unknown dataset {name!r}; available: {sorted(DATASET_URLS)}"
        )
    os.makedirs(data_dir, exist_ok=True)
    path = os.path.join(data_dir, f"{name}.txt")
    if os.path.isfile(path) and os.path.getsize(path) > 0:
        return path

    candidates = [name]
    if name != _FALLBACK_NAME:
        candidates.append(_FALLBACK_NAME)

    last_err: Optional[BaseException] = None
    for cand in candidates:
        url = DATASET_URLS[cand]
        try:
            _download(url, path)
            if os.path.isfile(path) and os.path.getsize(path) > 0:
                return path
        except (urllib.error.URLError, OSError, TimeoutError) as err:
            last_err = err
            if os.path.isfile(path + ".part"):
                try:
                    os.remove(path + ".part")
                except OSError:
                    pass
            continue
    raise RuntimeError(f"Failed to download dataset {name!r}: {last_err}")


def load_byte_splits(
    path: str,
    max_bytes: Optional[int] = None,
    val_ratio: float = 0.08,
) -> Tuple[np.ndarray, np.ndarray]:
    """Load a text file as uint8 byte arrays split strictly front/back."""
    with open(path, "rb") as f:
        raw = f.read() if max_bytes is None else f.read(int(max_bytes))
    arr = np.frombuffer(raw, dtype=np.uint8).copy()
    n = arr.shape[0]
    if n < 2:
        raise ValueError(f"Dataset {path!r} is too small ({n} bytes)")
    n_val = max(1, int(round(n * val_ratio)))
    n_val = min(n_val, n - 1)
    split = n - n_val
    return arr[:split], arr[split:]


def get_batch(
    data_arr,
    batch_size: int,
    seq_len: int,
    device,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Sample a random batch of (input, target) byte sequences."""
    arr = np.asarray(data_arr)
    if arr.ndim != 1:
        arr = arr.reshape(-1)
    n = arr.shape[0]
    if n <= seq_len:
        raise ValueError(
            f"Data length ({n}) must be greater than seq_len ({seq_len}) for next-token targets"
        )
    max_start = n - seq_len - 1
    if rng is None:
        starts = np.random.randint(0, max_start + 1, size=batch_size)
    else:
        starts = rng.integers(0, max_start + 1, size=batch_size)

    xs = np.empty((batch_size, seq_len), dtype=np.int64)
    ys = np.empty((batch_size, seq_len), dtype=np.int64)
    for i, s in enumerate(starts):
        s = int(s)
        xs[i] = arr[s : s + seq_len]
        ys[i] = arr[s + 1 : s + 1 + seq_len]

    dev = torch.device(device)
    x = torch.from_numpy(xs).to(device=dev, dtype=torch.long)
    y = torch.from_numpy(ys).to(device=dev, dtype=torch.long)
    return x, y
