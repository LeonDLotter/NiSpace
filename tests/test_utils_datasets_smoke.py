"""Smoke tests for the pure, local-file (no network) helpers in
utils/utils_datasets.py -- hash calculation, file-extension parsing, and
the nifti/gifti dtype-compression helpers -- and download()'s file handling
with a fake HTTP response. Real downloads (get_file, _check_hash
against the real hash_lib) are out of scope for the unit tier; see
tests/integration/ for real fetch_* coverage instead.
"""

import hashlib

import numpy as np
import nibabel as nib
import pytest

from nispace.utils import utils_datasets
from nispace.utils.utils_datasets import (
    calculate_md5_hash, calculate_sha256_hash, _get_file_ext, download,
)


# ── hash functions ────────────────────────────────────────────────────────

def test_calculate_md5_hash_matches_hashlib(tmp_path):
    f = tmp_path / "data.bin"
    f.write_bytes(b"hello world")
    assert calculate_md5_hash(str(f)) == hashlib.md5(b"hello world").hexdigest()


def test_calculate_sha256_hash_matches_hashlib(tmp_path):
    f = tmp_path / "data.bin"
    f.write_bytes(b"hello world")
    assert calculate_sha256_hash(str(f)) == hashlib.sha256(b"hello world").hexdigest()


# ── _get_file_ext ─────────────────────────────────────────────────────────

@pytest.mark.parametrize("remote,expected", [
    ("foo.nii.gz", "nii.gz"),
    ("foo.nii", "nii"),
    ("foo.shape.gii", "shape.gii"),
    ("foo.func.gii.gz", "func.gii.gz"),
    ("foo.csv", "csv"),
])
def test_get_file_ext(remote, expected):
    assert _get_file_ext(remote) == expected


# ── download: written to a temporary file, moved into place only when complete ──

class _FakeResponse:
    def __init__(self, chunks, fail_after=None):
        self.chunks = chunks
        self.fail_after = fail_after

    def raise_for_status(self):
        pass

    def iter_content(self, chunk_size):
        for i, chunk in enumerate(self.chunks):
            if self.fail_after is not None and i == self.fail_after:
                raise ConnectionError("connection lost")
            yield chunk


def _fake_get(response):
    return lambda url, headers=None, stream=True: response


def test_download_writes_complete_file_without_leftovers(tmp_path, monkeypatch):
    monkeypatch.setattr(utils_datasets.requests, "get",
                        _fake_get(_FakeResponse([b"abc", b"def"])))
    out = download("https://example.org/map.nii.gz", tmp_path / "map.nii.gz")
    assert out == tmp_path / "map.nii.gz"
    assert out.read_bytes() == b"abcdef"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["map.nii.gz"]


def test_download_interrupted_leaves_no_partial_file(tmp_path, monkeypatch):
    monkeypatch.setattr(utils_datasets.requests, "get",
                        _fake_get(_FakeResponse([b"abc", b"def"], fail_after=1)))
    with pytest.raises(ConnectionError):
        download("https://example.org/map.nii.gz", tmp_path / "map.nii.gz")
    # before, the first chunk stayed at the final path and looked like a cached file
    assert list(tmp_path.iterdir()) == []


def test_download_interrupted_keeps_existing_file(tmp_path, monkeypatch):
    # an update (new data commit) that fails must not destroy the old cached file
    target = tmp_path / "map.nii.gz"
    target.write_bytes(b"old")
    monkeypatch.setattr(utils_datasets.requests, "get",
                        _fake_get(_FakeResponse([b"new", b"data"], fail_after=1)))
    with pytest.raises(ConnectionError):
        download("https://example.org/map.nii.gz", target)
    assert target.read_bytes() == b"old"
    assert list(tmp_path.iterdir()) == [target]


def test_download_file_permissions_follow_umask(tmp_path, monkeypatch):
    # the temporary file must not make the cached file private (mkstemp would give 0600)
    import os
    monkeypatch.setattr(utils_datasets.requests, "get", _fake_get(_FakeResponse([b"x"])))
    reference = tmp_path / "reference"
    reference.write_bytes(b"x")
    out = download("https://example.org/map.nii.gz", tmp_path / "map.nii.gz")
    assert os.stat(out).st_mode == os.stat(reference).st_mode


# --- load_img(override_file_format=...) ---

def test_load_img_override_format_does_not_touch_the_file(tmp_path):
    # used to rename the user's file to the new extension
    import nibabel as nib
    from nispace.io import load_img
    arr = np.arange(27, dtype=np.float32).reshape(3, 3, 3)
    for ext, saved in [(".nii.gz", "a.nii.gz"), (".nii", "b.nii")]:
        nib.save(nib.Nifti1Image(arr, np.eye(4)), tmp_path / saved)
        src = tmp_path / f"{saved}.download"  # no recognized extension
        (tmp_path / saved).rename(src)
        img = load_img(src, override_file_format=ext)
        np.testing.assert_array_equal(img.get_fdata(), arr)
        assert src.exists() and sorted(p.name for p in tmp_path.iterdir() if p.stem.startswith(saved[0])) == [src.name]
    gii = nib.GiftiImage(darrays=[nib.gifti.GiftiDataArray(np.arange(4, dtype=np.float32))])
    nib.save(gii, tmp_path / "c.gii")
    (tmp_path / "c.gii").rename(tmp_path / "c.download")
    np.testing.assert_array_equal(
        load_img(tmp_path / "c.download", override_file_format=".gii").agg_data(), np.arange(4))
    assert (tmp_path / "c.download").exists() and not (tmp_path / "c.gii").exists()


def test_datalib_hosts_supported_by_download_file():
    """Every file entry in the datalib JSONs names a host that download_file() can serve
    (e.g. no leftover entries for removed private hosts)."""
    import json
    import typing
    import inspect
    from pathlib import Path
    from nispace.utils.utils_datasets import download_file, datalib_dir

    supported = set(typing.get_args(inspect.signature(download_file).parameters["host"].annotation))
    hosts = {}

    def walk(o, where):
        if isinstance(o, dict):
            if "host" in o and isinstance(o["host"], str):
                hosts.setdefault(o["host"], where)
            for k, v in o.items():
                walk(v, f"{where}/{k}")
        elif isinstance(o, list):
            for v in o:
                walk(v, where)

    for f in sorted(Path(datalib_dir).glob("*.json")):
        walk(json.loads(f.read_text()), f.name)
    assert hosts, "no host entries found in the datalib"
    unsupported = {h: w for h, w in hosts.items() if h not in supported}
    assert not unsupported, f"datalib hosts not supported by download_file(): {unsupported}"
