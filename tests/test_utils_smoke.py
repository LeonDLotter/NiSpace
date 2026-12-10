"""Smoke tests (well-formedness, not deep correctness) for the image-utility
functions in utils/utils.py that operate on plain nibabel Nifti1Image/
GiftiImage objects and don't need real brain data -- synthetic small volumes
suffice. Per the living testing-batches plan, this batch's job is proving
each live function runs cleanly on valid input and returns the documented
type/shape, not exhaustively verifying its numerics.
"""

import numpy as np
import nibabel as nib
import pytest

from nispace.utils.utils import (
    get_background_value, vect_to_vol_arr, vol_to_vect_arr, vol_to_vect_arr_stats,
    parc_vect_to_vol,
    relabel_gifti_parc, relabel_nifti_parc, merge_parcellations,
    mirror_nifti, mirror_gifti,
)


@pytest.fixture
def synthetic_parc_nifti():
    """6x6x6 volume with 3 equal-sized parcels along the x-axis."""
    arr = np.zeros((6, 6, 6), dtype=np.int32)
    arr[0:2, :, :] = 1
    arr[2:4, :, :] = 2
    arr[4:6, :, :] = 3
    return nib.Nifti1Image(arr, affine=np.eye(4))


# ── vect_to_vol_arr / vol_to_vect_arr / parc_vect_to_vol ─────────────────

def test_parc_vect_to_vol_broadcasts_values(synthetic_parc_nifti):
    vect = np.array([10.0, 20.0, 30.0])
    vol = parc_vect_to_vol(vect, synthetic_parc_nifti)
    assert isinstance(vol, nib.Nifti1Image)
    assert set(np.unique(vol.get_fdata())) == {10.0, 20.0, 30.0}


def test_vect_to_vol_arr_and_vol_to_vect_arr_roundtrip(synthetic_parc_nifti):
    parc_arr = synthetic_parc_nifti.get_fdata().astype(np.float64)
    parc_idc = np.array([1.0, 2.0, 3.0])
    vect = np.array([10.0, 20.0, 30.0])

    vol_arr = vect_to_vol_arr(vect, parc_arr, parc_idc)
    assert set(np.unique(vol_arr)) == {10.0, 20.0, 30.0}

    back = vol_to_vect_arr(vol_arr, parc_arr, parc_idc, np.array([], dtype=np.float64))
    np.testing.assert_allclose(back, vect)


def test_vol_to_vect_arr_stats_mean_coverage_and_background_flag(synthetic_parc_nifti):
    """vol_to_vect_arr_stats (vol_to_vect_arr returns its means; nimare.py's
    permutation hot loop calls vol_to_vect_arr) -- covers means/n_valid/n_total/all_background,
    including a label absent from parc_arr (the "dropped during resampling"
    case, parc_idc[3]=4.0 here) which must yield n_total=0, NaN mean, and
    all_background=False (not confused with a genuine all-background parcel)."""
    parc_arr = synthetic_parc_nifti.get_fdata().astype(np.float64)
    n_per_parcel = int((parc_arr == 1).sum())  # 72 voxels/parcel for this 6x6x6/3-parcel fixture
    # parcel 1: all real values (10.0) -> mean=10, n_valid=n_total=n_per_parcel, not bg
    # parcel 2: all bg (0.0) -> mean=NaN, n_valid=0, n_total=n_per_parcel, all_background=True
    # parcel 3: n_p3_nan NaN + rest real (20.0) -> mean=20, n_valid=n_per_parcel-n_p3_nan, not bg
    # parcel 4: absent from parc_arr entirely -> "dropped during resampling" case
    vol_arr = np.zeros_like(parc_arr)
    vol_arr[parc_arr == 1] = 10.0
    vol_arr[parc_arr == 2] = 0.0
    n_p3_nan = 4
    p3_idc = np.argwhere(parc_arr == 3)
    for i, idx in enumerate(p3_idc):
        vol_arr[tuple(idx)] = np.nan if i < n_p3_nan else 20.0
    parc_idc = np.array([1.0, 2.0, 3.0, 4.0])  # label 4 absent from parc_arr -> "dropped"
    bg_values = np.array([0.0], dtype=np.float64)

    means, n_valid, n_total, all_background = vol_to_vect_arr_stats(
        vol_arr, parc_arr, parc_idc, bg_values)

    np.testing.assert_allclose(means, [10.0, np.nan, 20.0, np.nan], equal_nan=True)
    np.testing.assert_array_equal(n_valid, [n_per_parcel, 0, n_per_parcel - n_p3_nan, 0])
    np.testing.assert_array_equal(n_total, [n_per_parcel, n_per_parcel, n_per_parcel, 0])
    np.testing.assert_array_equal(all_background, [False, True, False, False])


def _naive_stats(vol, parc, idc, bgs):
    """Per-label boolean-mask reference (the kernels' original algorithm, in numpy)."""
    vol, parc = vol.ravel(), parc.ravel().astype(vol.dtype)
    out = []
    for lab in idc.astype(vol.dtype):
        in_p = parc == lab
        raw = in_p & ~np.isnan(vol)
        valid = raw & ~np.isin(vol, bgs)
        out.append((vol[valid].mean() if valid.any() else np.nan, valid.sum(), in_p.sum(),
                    valid.sum() == 0 and raw.sum() > 0))
    return [np.array(c) for c in zip(*out)] if out else [np.array([])] * 4


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_kernels_match_naive_reference(dtype):
    """vol_to_vect_arr(_stats)/vect_to_vol_arr do one label lookup per voxel; check them
    against the per-label masking reference on random data with NaNs, background values,
    unsorted labels, labels absent from the image and image labels not in parc_idc."""
    rng = np.random.default_rng(0)
    for trial in range(30):
        parc = rng.integers(0, 12, size=(9, 8, 7)).astype(rng.choice([np.int16, np.float32]))
        vol = rng.normal(size=parc.shape).astype(dtype)
        vol[rng.random(parc.shape) < 0.2] = np.nan
        vol[rng.random(parc.shape) < 0.2] = 0.0
        vol[rng.random(parc.shape) < 0.05] = 1.5
        idc = rng.permutation(np.arange(1, 16))[:rng.integers(1, 15)].astype(np.float64)
        bgs = [np.array([], dtype=np.float64), np.array([0.0]), np.array([0.0, 1.5])][trial % 3]

        stats = vol_to_vect_arr_stats(vol, parc, idc, bgs)
        for got, exp in zip(stats, _naive_stats(vol, parc, idc, bgs)):
            # float32: sequential accumulation vs numpy's pairwise mean
            np.testing.assert_allclose(got, exp, equal_nan=True,
                                       **(dict(rtol=1e-5, atol=1e-6) if dtype == np.float32
                                          else dict(rtol=1e-12)))
        assert stats[0].dtype == dtype
        np.testing.assert_array_equal(vol_to_vect_arr(vol, parc, idc, bgs), stats[0])

        vect = rng.normal(size=len(idc)).astype(dtype)
        expected = np.full(parc.shape, -1.0, dtype=dtype)
        for v, lab in zip(vect, idc):
            expected[parc == lab] = v
        np.testing.assert_array_equal(vect_to_vol_arr(vect, parc, idc, -1.0), expected)


def test_vect_to_vol_arr_duplicate_label_last_wins():
    parc = np.array([0.0, 1.0, 3.0, 3.0, 2.0])
    out = vect_to_vol_arr(np.array([1.0, 2.0, 9.0]), parc, np.array([3.0, 1.0, 3.0]), 0)
    np.testing.assert_array_equal(out, [0.0, 2.0, 9.0, 9.0, 0.0])


def test_vect_to_vol_arr_length_mismatch_raises(synthetic_parc_nifti):
    parc_arr = synthetic_parc_nifti.get_fdata().astype(np.float64)
    parc_idc = np.array([1.0, 2.0, 3.0])
    with pytest.raises(ValueError):
        vect_to_vol_arr(np.array([1.0, 2.0]), parc_arr, parc_idc)


# ── get_background_value ─────────────────────────────────────────────────

def test_get_background_value_detects_border_median():
    arr = np.full((10, 10, 10), 100.0)
    arr[4:6, 4:6, 4:6] = 5.0  # interior "signal" region, border stays 100
    img = nib.Nifti1Image(arr, affine=np.eye(4))
    bg = get_background_value(img)
    assert bg == pytest.approx(100.0)


def test_get_background_value_nan_border_returns_nan():
    arr = np.full((10, 10, 10), 1.0)
    arr[0, 0, 0] = np.nan
    img = nib.Nifti1Image(arr, affine=np.eye(4))
    assert np.isnan(get_background_value(img))


# ── relabel_nifti_parc / relabel_gifti_parc ──────────────────────────────

def test_relabel_nifti_parc_reassigns_labels(synthetic_parc_nifti):
    relabeled = relabel_nifti_parc(synthetic_parc_nifti, new_labels=[10, 20, 30])
    assert set(np.trim_zeros(np.unique(relabeled.get_fdata()))) == {10.0, 20.0, 30.0}


def test_relabel_nifti_parc_default_labels_sequential(synthetic_parc_nifti):
    relabeled = relabel_nifti_parc(synthetic_parc_nifti)
    assert set(np.trim_zeros(np.unique(relabeled.get_fdata()))) == {1.0, 2.0, 3.0}


def test_relabel_gifti_parc_reassigns_labels():
    data = np.array([1, 1, 2, 2, 3, 3], dtype=np.float32)
    darray = nib.gifti.GiftiDataArray(data)
    gii = nib.GiftiImage(darrays=[darray])
    relabeled = relabel_gifti_parc(gii, new_labels=[10, 20, 30])
    assert set(np.trim_zeros(np.unique(relabeled.agg_data()))) == {10.0, 20.0, 30.0}


def test_relabel_gifti_parc_requires_giftiimage():
    with pytest.raises(ValueError):
        relabel_gifti_parc(np.array([1, 2, 3]))


# ── merge_parcellations ───────────────────────────────────────────────────

def test_merge_parcellations_quick_offsets_second_parc_labels(synthetic_parc_nifti):
    arr2 = np.zeros((6, 6, 6), dtype=np.int32)
    arr2[0:3, :, :] = 1
    parc2 = nib.Nifti1Image(arr2, affine=np.eye(4))
    merged = merge_parcellations([synthetic_parc_nifti, parc2], quick=True)
    assert isinstance(merged, nib.Nifti1Image)
    # second parc's label 1 offset by first parc's max label (3) -> 4
    assert 4.0 in np.unique(merged.get_fdata())


def test_merge_parcellations_slow_returns_labels_series(synthetic_parc_nifti):
    arr2 = np.zeros((6, 6, 6), dtype=np.int32)
    arr2[0:3, :, :] = 1
    parc2 = nib.Nifti1Image(arr2, affine=np.eye(4))
    merged, labels_merged = merge_parcellations([synthetic_parc_nifti, parc2], quick=False)
    assert isinstance(merged, nib.Nifti1Image)
    # 3 parcels from first + 1 from second = 4 sequential new labels
    assert set(labels_merged.index) == {1, 2, 3, 4}


def test_merge_parcellations_rejects_non_list():
    with pytest.raises(ValueError):
        merge_parcellations("not_a_list")


# ── mirror_nifti / mirror_gifti ──────────────────────────────────────────

def test_mirror_nifti_returns_same_type(synthetic_parc_nifti):
    mirrored = mirror_nifti(synthetic_parc_nifti)
    assert isinstance(mirrored, nib.Nifti1Image)
    assert mirrored.shape == synthetic_parc_nifti.shape


def test_mirror_gifti_left_to_right_copies_left_to_right():
    lh = np.array([1.0, 2.0, 3.0])
    rh = np.array([9.0, 9.0, 9.0])
    out_lh, out_rh = mirror_gifti((lh, rh), direction="left_to_right")
    np.testing.assert_allclose(out_lh, lh)
    np.testing.assert_allclose(out_rh, lh)


def test_mirror_gifti_rejects_non_tuple():
    with pytest.raises(ValueError):
        mirror_gifti(np.array([1, 2, 3]))


def test_mirror_gifti_gifti_input_returns_valid_giftis():
    # GiftiImage input used to build GiftiImage(darrays=<ndarray>), which nibabel rejects
    lh = nib.GiftiImage(darrays=[nib.gifti.GiftiDataArray(np.arange(5, dtype=np.float32))])
    rh = nib.GiftiImage(darrays=[nib.gifti.GiftiDataArray(np.arange(5, 10, dtype=np.float32))])
    for direction, exp in [("left_to_right", ([0, 1, 2, 3, 4],) * 2),
                           ("right_to_left", ([5, 6, 7, 8, 9],) * 2),
                           ("average", ([2.5, 3.5, 4.5, 5.5, 6.5],) * 2)]:
        out = mirror_gifti((lh, rh), direction=direction)
        assert all(isinstance(o, nib.GiftiImage) for o in out)
        for o, e in zip(out, exp):
            np.testing.assert_allclose(o.agg_data(), e)


# --- log level: verbose applies to one call ----------------------------------------------------

def test_verbose_false_does_not_change_later_log_level():
    """verbose=False used to leave the 'nispace' logger at WARNING for every later call
    that does not set the level itself."""
    import logging
    from nispace.nulls import generate_null_maps
    root = logging.getLogger("nispace")
    old = root.level
    try:
        root.setLevel(logging.INFO)
        generate_null_maps("random", np.arange(20.0).reshape(2, 10), parcellation=None,
                           n_nulls=3, seed=1, verbose=False)
        assert root.level == logging.INFO
    finally:
        root.setLevel(old)


def test_functions_setting_the_log_level_restore_it():
    """Every function that sets the level from `verbose` (set_log) restores it on return."""
    import ast
    from pathlib import Path
    import nispace
    missing = []
    for f in Path(nispace.__file__).parent.rglob("*.py"):
        for node in ast.walk(ast.parse(f.read_text())):
            if not isinstance(node, ast.FunctionDef) or node.name == "_verbose_scope":
                continue
            nested = {id(n) for sub in ast.walk(node) if sub is not node
                      and isinstance(sub, ast.FunctionDef) for n in ast.walk(sub)}
            calls = any(isinstance(n, ast.Call) and getattr(n.func, "id", None) == "set_log"
                        and id(n) not in nested for n in ast.walk(node))
            decorated = any(getattr(d, "id", None) == "_restore_log_level"
                            for d in node.decorator_list)
            if calls and not decorated:
                missing.append(f"{f.name}:{node.name}")
    assert not missing, missing
