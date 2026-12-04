"""utils.apply_mni_mask() with a fake mask template (offline)."""

import nibabel as nib
import numpy as np
import pytest

import nispace.datasets
from nispace.utils.utils import apply_mni_mask


@pytest.fixture
def mask_and_img(monkeypatch, tmp_path, fake_parc_data):
    img, _, grid = fake_parc_data
    mask = nib.Nifti1Image((np.asarray(img.dataobj) > 0).astype(np.uint8)
                           * (grid["X"] < 0), grid["affine"])  # left hemisphere only
    path = tmp_path / "mask.nii.gz"
    nib.save(mask, path)
    calls = []

    def fake_fetch_template(space, desc=None, verbose=False, **kw):
        calls.append((space, desc))
        return path

    monkeypatch.setattr(nispace.datasets, "fetch_template", fake_fetch_template)
    data = nib.Nifti1Image(np.random.default_rng(0).normal(size=img.shape).astype(np.float32),
                           grid["affine"])
    return data, mask.get_fdata() > 0, calls


def test_apply_mni_mask_on_data_grid(mask_and_img):
    data, inside, calls = mask_and_img
    out = apply_mni_mask(data, "cortexmask", "MNI152NLin6Asym")
    assert calls == [("MNI152NLin6Asym", "cortexmask")]
    arr = out.get_fdata()
    assert np.isnan(arr[~inside]).all()
    np.testing.assert_allclose(arr[inside], data.get_fdata()[inside], rtol=1e-6)


def test_apply_mni_mask_resampled_to_finer_mask_grid(mask_and_img):
    data, inside, _ = mask_and_img
    # data on a 2x coarser grid: result lives on the mask grid
    coarse = nib.Nifti1Image(np.asarray(data.dataobj)[::2, ::2, ::2],
                             data.affine @ np.diag([2, 2, 2, 1]))
    out = apply_mni_mask(coarse, "cortexmask", "MNI152NLin6Asym", resampling_target="mask")
    assert out.shape == data.shape
    np.testing.assert_allclose(out.affine, data.affine)
    arr = out.get_fdata()
    assert np.isnan(arr[~inside]).all() and np.isfinite(arr[inside]).all()
