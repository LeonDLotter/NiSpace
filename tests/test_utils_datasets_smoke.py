"""Smoke tests for the pure, local-file (no network) helpers in
utils/utils_datasets.py -- hash calculation, file-extension parsing, and
the nifti/gifti dtype-compression helpers -- and download()'s file handling
with a fake HTTP response. Real downloads (get_file, sync_osf, _check_hash
against the real hash_lib) are out of scope for the unit tier; see
tests/integration/ for real fetch_* coverage instead.
"""

import hashlib

import numpy as np
import nibabel as nib
import pytest

from nispace.utils import utils_datasets
from nispace.utils.utils_datasets import (
    calculate_md5_hash, calculate_sha256_hash, _get_file_ext,
    _compress_nifti, _compress_gifti, download,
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


# ── _compress_nifti / _compress_gifti ────────────────────────────────────

def test_compress_gifti_roundtrips_data(tmp_path, rng):
    darray = nib.gifti.GiftiDataArray(rng.normal(size=10).astype(np.float32))
    gii = nib.GiftiImage(darrays=[darray])
    src = tmp_path / "src.gii"
    dst = tmp_path / "dst.gii"
    gii.to_filename(str(src))

    _compress_gifti(str(src), str(dst))
    loaded = nib.load(str(dst))
    np.testing.assert_allclose(loaded.agg_data(), gii.agg_data())


def test_compress_nifti_dtype_param_shrinks_stored_dtype(tmp_path, rng):
    """Regression test: `_compress_nifti(dtype=np.float32)` used to cast the
    in-memory array to float32 (`img.get_fdata().astype(dtype)`), but then
    call `image.new_img_like(img, img_dat, copy_header=True)`, which copies
    the *original* header -- including its float64 on-disk storage dtype --
    straight through, silently overriding the cast. Fixed by explicitly
    calling `img.header.set_data_dtype(dtype)` before saving."""
    arr = rng.normal(size=(5, 5, 5)).astype(np.float64)
    img = nib.Nifti1Image(arr, affine=np.eye(4))
    src = tmp_path / "src.nii.gz"
    dst = tmp_path / "dst.nii.gz"
    img.to_filename(str(src))

    _compress_nifti(str(src), str(dst), dtype=np.float32)
    loaded = nib.load(str(dst))
    np.testing.assert_allclose(loaded.get_fdata(), arr, atol=1e-5)
    assert loaded.get_data_dtype() == np.float32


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


def test_compress_nifti_falls_back_to_uncompressed(tmp_path):
    # the .nii.gz attempt renamed the file, so the .nii fallback could never find it
    import nibabel as nib
    from nispace.utils.utils_datasets import _compress_nifti
    arr = np.arange(8, dtype=np.float64).reshape(2, 2, 2)
    nib.save(nib.Nifti1Image(arr, np.eye(4)), tmp_path / "u.nii")
    (tmp_path / "u.nii").rename(tmp_path / "u.raw")
    _compress_nifti(tmp_path / "u.raw", tmp_path / "out.nii.gz")
    out = nib.load(tmp_path / "out.nii.gz")
    np.testing.assert_array_equal(out.get_fdata(), arr)
    assert out.get_data_dtype() == np.float32
