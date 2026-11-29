import gzip
import hashlib
import io
import struct

import numpy as np
import pytest

from dynamical_mnist import data, load_mnist


@pytest.fixture
def mini_mnist(tmp_path, monkeypatch):
    images = np.arange(2 * 28 * 28, dtype=np.uint8).reshape(2, 28, 28)
    labels = np.array([2, 9], np.uint8)
    payloads = {
        "t10k-images-idx3-ubyte.gz": struct.pack(">IIII", 2051, 2, 28, 28) + images.tobytes(),
        "t10k-labels-idx1-ubyte.gz": struct.pack(">II", 2049, 2) + labels.tobytes(),
    }
    archives = {name: gzip.compress(raw, mtime=0) for name, raw in payloads.items()}
    for name, raw in archives.items():
        (tmp_path / name).write_bytes(raw)
        monkeypatch.setitem(data._FILES, name, hashlib.md5(raw).hexdigest())
    return tmp_path, images, labels, archives


def test_local_loader_normalization_and_no_network(mini_mnist, monkeypatch):
    root, expected_images, expected_labels, _ = mini_mnist
    def forbidden(*args, **kwargs):
        raise AssertionError("Offline load must not access the network")
    monkeypatch.setattr(data, "urlopen", forbidden)
    images, labels = load_mnist(root, train=False)
    assert images.dtype == np.float32
    assert labels.dtype == np.int64
    np.testing.assert_allclose(images, expected_images.astype(np.float32) / 255)
    np.testing.assert_array_equal(labels, expected_labels)


def test_missing_files_require_explicit_download(tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("Default load must not access the network")
    monkeypatch.setattr(data, "urlopen", forbidden)
    with pytest.raises(FileNotFoundError, match="download=True"):
        load_mnist(tmp_path / "absent")
    assert not (tmp_path / "absent").exists()


def test_corrupt_cache_rejected_offline(mini_mnist):
    root, _, _, _ = mini_mnist
    (root / "t10k-images-idx3-ubyte.gz").write_bytes(b"corrupt")
    with pytest.raises(FileNotFoundError, match="corrupt"):
        load_mnist(root, train=False)


def test_download_is_verified_and_atomic(mini_mnist, monkeypatch):
    root, images, labels, archives = mini_mnist
    target = root / "download"
    calls = []
    def fetch(url, timeout):
        calls.append(url)
        return io.BytesIO(archives[url.rsplit("/", 1)[-1]])
    monkeypatch.setattr(data, "urlopen", fetch)
    actual_images, actual_labels = load_mnist(target, train=False, download=True)
    assert len(calls) == 2
    np.testing.assert_allclose(actual_images, images.astype(np.float32) / 255)
    np.testing.assert_array_equal(actual_labels, labels)
    assert not list(target.glob("*.part"))
    monkeypatch.setattr(data, "urlopen", lambda *a, **k: io.BytesIO(b"wrong checksum"))
    bad = root / "bad"
    with pytest.raises(ValueError, match="checksum"):
        load_mnist(bad, train=False, download=True)
    assert not list(bad.iterdir())


@pytest.mark.parametrize("raw,images", [
    (b"short", True),
    (struct.pack(">IIII", 2051, 1, 27, 28) + bytes(27 * 28), True),
    (struct.pack(">IIII", 2051, 1, 28, 28) + bytes(783), True),
    (struct.pack(">II", 2049, 2) + bytes(3), False),
    (struct.pack(">II", 999, 1) + bytes(1), False),
    (struct.pack(">II", 2049, 0), False),
])
def test_idx_parser_rejects_invalid_headers_and_lengths(tmp_path, raw, images):
    path = tmp_path / "invalid.gz"
    path.write_bytes(gzip.compress(raw))
    with pytest.raises(ValueError):
        data._read_idx(path, images=images)
