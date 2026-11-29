"""Small, framework-independent MNIST loader (no implicit network access)."""

from __future__ import annotations

import gzip
import hashlib
import os
from pathlib import Path
import struct
import tempfile
from urllib.request import urlopen

import numpy as np


# Mirror and compressed-file checksums also used by torchvision.datasets.MNIST.
_BASE_URL = "https://ossci-datasets.s3.amazonaws.com/mnist/"
_FILES = {
    "train-images-idx3-ubyte.gz": "f68b3c2dcbeaaa9fbdd348bbdeb94873",
    "train-labels-idx1-ubyte.gz": "d53e105ee54ea40749a09fcbcd1e9432",
    "t10k-images-idx3-ubyte.gz": "9fb629c4189551a2d022fa330f9573f3",
    "t10k-labels-idx1-ubyte.gz": "ec29112dd5afa0611ce80d1b7f02629c",
}


def _valid_file(path: Path, expected: str) -> bool:
    if not path.is_file():
        return False
    digest = hashlib.md5(usedforsecurity=False)
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest() == expected


def _obtain(root: Path, name: str, download: bool) -> Path:
    path = root / name
    checksum = _FILES[name]
    if _valid_file(path, checksum):
        return path
    if not download:
        raise FileNotFoundError(
            f"Missing or corrupt MNIST file: {path}. "
            "Pass download=True to fetch a verified copy."
        )
    root.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=root, suffix=".part", delete=False) as handle:
            temporary = Path(handle.name)
            with urlopen(_BASE_URL + name, timeout=60) as response:
                while chunk := response.read(1024 * 1024):
                    handle.write(chunk)
        if not _valid_file(temporary, checksum):
            raise ValueError(f"MNIST checksum mismatch: {name}")
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return path


def _read_idx(path: Path, *, images: bool) -> np.ndarray:
    with gzip.open(path, "rb") as handle:
        raw = handle.read()
    header_size = 16 if images else 8
    if len(raw) < header_size:
        raise ValueError(f"Truncated MNIST IDX header: {path}")
    magic, count = struct.unpack_from(">II", raw)
    if magic != (2051 if images else 2049) or count == 0:
        raise ValueError(f"Invalid MNIST IDX header: {path}")
    shape = (count,)
    if images:
        rows, columns = struct.unpack_from(">II", raw, 8)
        if (rows, columns) != (28, 28):
            raise ValueError(f"MNIST images must have shape 28 x 28: {path}")
        shape = (count, rows, columns)
    size = int(np.prod(shape))
    if len(raw) != header_size + size:
        raise ValueError(f"MNIST IDX payload length does not match its header: {path}")
    return np.frombuffer(raw, dtype=np.uint8, offset=header_size).reshape(shape)


def load_mnist(
    root: str | Path = "~/.cache/dynamical-mnist",
    *,
    train: bool = True,
    download: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Return normalized float32 images ``[N,28,28]`` and int64 labels ``[N]``.

    The default is offline. Set ``download=True`` once to obtain the requested
    train/test split; compressed archives are checksum-verified on every load.
    No sequence generation or download occurs on import. The cache stores only
    the original gzip files, without extracting archives or using pickle.
    """
    root = Path(root).expanduser()
    split = "train" if train else "t10k"
    image_file = _obtain(root, f"{split}-images-idx3-ubyte.gz", download)
    label_file = _obtain(root, f"{split}-labels-idx1-ubyte.gz", download)
    images = _read_idx(image_file, images=True)
    labels = _read_idx(label_file, images=False)
    if len(images) != len(labels) or np.any(labels > 9):
        raise ValueError("MNIST images and labels do not form a valid matching split")
    return images.astype(np.float32) / np.float32(255), labels.astype(np.int64)
