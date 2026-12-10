"""Data helpers: batching, MNIST and a small character corpus.

Nothing is bundled except code; datasets are downloaded once into ``data/`` and
kept out of version control.
"""

from __future__ import annotations

import gzip
import struct
import urllib.request
from pathlib import Path
from typing import Iterator, Tuple

import numpy as np

from .._C import Tensor, from_numpy
from ..random import generator

MNIST_MIRRORS = (
    "https://storage.googleapis.com/cvdf-datasets/mnist/",
    "https://ossci-datasets.s3.amazonaws.com/mnist/",
)

SHAKESPEARE_URL = (
    "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
)


def default_data_dir() -> Path:
    return Path(__file__).resolve().parents[3] / "data"


def _download(url: str, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(url, timeout=60) as response:  # noqa: S310 - fixed URLs
        payload = response.read()
    target.write_bytes(payload)


def _fetch_mnist_file(name: str, root: Path) -> Path:
    target = root / name
    if target.exists() and target.stat().st_size > 0:
        return target
    last_error: Exception | None = None
    for mirror in MNIST_MIRRORS:
        try:
            _download(mirror + name, target)
            return target
        except Exception as error:  # network or mirror failure, try the next
            last_error = error
    raise RuntimeError(f"could not download {name}: {last_error}")


def _read_idx_images(path: Path) -> np.ndarray:
    with gzip.open(path, "rb") as handle:
        magic, count, rows, cols = struct.unpack(">IIII", handle.read(16))
        if magic != 2051:
            raise ValueError(f"{path} is not an IDX image file")
        buffer = handle.read(count * rows * cols)
    return np.frombuffer(buffer, dtype=np.uint8).reshape(count, 1, rows, cols)


def _read_idx_labels(path: Path) -> np.ndarray:
    with gzip.open(path, "rb") as handle:
        magic, count = struct.unpack(">II", handle.read(8))
        if magic != 2049:
            raise ValueError(f"{path} is not an IDX label file")
        buffer = handle.read(count)
    return np.frombuffer(buffer, dtype=np.uint8)


class TensorDataset:
    def __init__(self, features: Tensor, labels: Tensor) -> None:
        if features.size(0) != labels.size(0):
            raise ValueError("features and labels must have the same length")
        self.features = features
        self.labels = labels

    def __len__(self) -> int:
        return int(self.features.size(0))

    def __getitem__(self, index: int) -> Tuple[Tensor, Tensor]:
        return self.features[index].unsqueeze(0), self.labels[index]


class DataLoader:
    """Deterministic batching with optional shuffling."""

    def __init__(self, dataset, batch_size: int = 32, shuffle: bool = False) -> None:
        self.dataset = dataset
        self.batch_size = int(batch_size)
        self.shuffle = shuffle

    def __len__(self) -> int:
        return max(1, (len(self.dataset) + self.batch_size - 1) // self.batch_size)

    def __iter__(self) -> Iterator[Tuple[Tensor, Tensor]]:
        total = len(self.dataset)
        order = generator().permutation(total) if self.shuffle else np.arange(total)
        for start in range(0, total, self.batch_size):
            index = order[start : start + self.batch_size]
            features = self.dataset.features[list(map(int, index))]
            labels = self.dataset.labels[list(map(int, index))]
            yield features, labels


def load_mnist(root: str | Path | None = None, train: bool = True, limit: int | None = None,
               normalize: bool = True) -> Tuple[Tensor, Tensor]:
    """Return ``(images [N,1,28,28] float32, labels [N])`` from the IDX files."""
    base = Path(root) if root is not None else default_data_dir() / "mnist"
    names = (
        ("train-images-idx3-ubyte.gz", "train-labels-idx1-ubyte.gz")
        if train
        else ("t10k-images-idx3-ubyte.gz", "t10k-labels-idx1-ubyte.gz")
    )
    images_path = _fetch_mnist_file(names[0], base)
    labels_path = _fetch_mnist_file(names[1], base)
    images = _read_idx_images(images_path)
    labels = _read_idx_labels(labels_path)
    if limit is not None:
        images = images[:limit]
        labels = labels[:limit]
    values = images.astype(np.float32) / 255.0 if normalize else images.astype(np.float32)
    return from_numpy(values, False), from_numpy(labels.astype(np.float32), False)


def load_text(root: str | Path | None = None, limit: int | None = None) -> str:
    """Download Tiny Shakespeare once and return it as one string."""
    base = Path(root) if root is not None else default_data_dir()
    target = base / "tinyshakespeare.txt"
    if not target.exists():
        _download(SHAKESPEARE_URL, target)
    text = target.read_text(encoding="utf-8")
    return text[:limit] if limit else text
