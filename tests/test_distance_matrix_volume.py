"""nulls.get_distance_matrix on volumetric parcellations, against brute-force numpy/scipy
(fake 24-parcel parcellation, 6 mm voxels; offline)."""
import logging

import nibabel as nib
import numpy as np
import pytest
from scipy.spatial.distance import cdist

from nispace.nulls import get_distance_matrix


def _parcel_coords(img):
    lab = np.asarray(img.dataobj).astype(int)
    return {i: nib.affines.apply_affine(img.affine, np.argwhere(lab == i))
            for i in np.trim_zeros(np.unique(lab))}


def _brute_force(img):
    xyz = _parcel_coords(img)
    ids = sorted(xyz)
    return np.array([[cdist(xyz[i], xyz[j]).mean() if i != j else 0.0 for j in ids]
                     for i in ids])


def _upsample(img, f):
    """Same parcellation on an f-times finer grid (every voxel split into f**3)."""
    d = np.asarray(img.dataobj)
    for ax in range(3):
        d = np.repeat(d, f, axis=ax)
    aff = img.affine.copy()
    aff[:3, :3] /= f
    aff[:3, 3] -= (img.affine[0, 0] - aff[0, 0]) / 2
    return nib.Nifti1Image(d, aff)


def test_voxel_mode_equals_mean_voxel_distance(fake_parc_data):
    img = fake_parc_data[0]
    d = get_distance_matrix(img, "MNI152NLin6Asym", parc_resample=False, verbose=False)
    np.testing.assert_allclose(d, _brute_force(img), rtol=1e-5)
    np.testing.assert_array_equal(d, d.T)
    assert (np.diag(d) == 0).all() and d.dtype == np.float32


def test_centroid_mode_uses_snapped_centroids(fake_parc_data):
    """centroids=True: distances between parcel mean coordinates, each moved to the nearest
    voxel inside its parcel (find_vol_parc_centroids(snap=True))."""
    img = fake_parc_data[0]
    xyz = _parcel_coords(img)
    snapped = []
    for i in sorted(xyz):
        m = xyz[i].mean(0)
        snapped.append(xyz[i][np.argmin(((xyz[i] - m) ** 2).sum(1))])
    snapped = np.array(snapped)
    d = get_distance_matrix(img, "MNI152NLin6Asym", parc_resample=False, centroids=True,
                            verbose=False)
    np.testing.assert_allclose(d, cdist(snapped, snapped), rtol=1e-5, atol=1e-4)


def test_default_resampling_does_not_upsample(fake_parc_data):
    """parc_resample=2 (default) used to resample a 6 mm parcellation to 2 mm: 27x the
    voxels (minutes instead of a fraction of a second) for the same distances."""
    img = fake_parc_data[0]
    d = get_distance_matrix(img, "MNI152NLin6Asym", verbose=False)
    np.testing.assert_array_equal(
        d, get_distance_matrix(img, "MNI152NLin6Asym", parc_resample=False, verbose=False))


def test_downsampling_to_coarser_voxels(fake_parc_data, caplog):
    img = fake_parc_data[0]
    fine = _upsample(img, 2)   # 3 mm
    with caplog.at_level(logging.INFO, logger="nispace"):
        d = get_distance_matrix(fine, "MNI152NLin6Asym", parc_resample=6, verbose=True)
    assert "Resampling volumetric parcellation from 3mm to 6mm" in caplog.text
    np.testing.assert_allclose(d, _brute_force(img), rtol=0.05)


def test_resampling_that_would_drop_a_parcel_is_skipped(fake_parc_data, caplog):
    from nilearn.image import resample_img
    img = fake_parc_data[0]
    fine = _upsample(img, 3)   # 2 mm
    lab = np.asarray(fine.dataobj)
    # a one-voxel parcel on a voxel that the 6 mm grid does not sample
    for idx in map(tuple, np.argwhere(lab == 1)[:27]):
        trial = lab.copy()
        trial[idx] = 99
        tiny = nib.Nifti1Image(trial, fine.affine)
        res = resample_img(tiny, target_affine=np.diag([6] * 3), interpolation="nearest",
                           force_resample=True, copy_header=True)
        if 99 not in np.asarray(res.dataobj):
            break
    else:
        pytest.fail("no unsampled voxel found")
    with caplog.at_level(logging.WARNING, logger="nispace"):
        d = get_distance_matrix(tiny, "MNI152NLin6Asym", parc_resample=6, centroids=True,
                                verbose=False)
    assert "would drop 1 parcel" in caplog.text and d.shape == (25, 25)


def test_mni_space_without_mni_in_its_name(fake_parc_data):
    """CAT12IXI555 is an MNI volume space; it used to fall through to an UnboundLocalError."""
    img = fake_parc_data[0]
    kw = dict(parc_resample=False, centroids=True, verbose=False)
    np.testing.assert_array_equal(get_distance_matrix(img, "CAT12IXI555", **kw),
                                  get_distance_matrix(img, "MNI152NLin6Asym", **kw))


def test_unsupported_space_raises(fake_parc_data):
    with pytest.raises(ValueError, match="not supported for space 'civet'"):
        get_distance_matrix(fake_parc_data[0], "civet", verbose=False)
