"""Input forms of io.parcellate_data and NiSpace(parcellation=...).fit(), offline.

Volumes use the fake 24-parcel parcellation; surfaces a fake fsaverage-"3k" sphere (2562
vertices). Expected parcel values are plain per-parcel means computed with numpy.
"""
import logging

import nibabel as nib
import numpy as np
import pandas as pd
import pytest

from nispace import NiSpace
from nispace.core.parcellation import Parcellation
from nispace.io import parcellate_data

SPACE = "MNI152NLin6Asym"


def _manual_means(parc_img, maps, background=None):
    """(n_maps, n_parcels) parcel means; voxels equal to `background` are left out."""
    lab = np.asarray(parc_img.dataobj).astype(int)
    out = []
    for m in maps:
        d = np.asarray(m.dataobj, dtype=float)
        row = []
        for i in np.trim_zeros(np.unique(lab)):
            v = d[lab == i]
            if background is not None:
                v = v[v != background]
            row.append(v.mean() if len(v) else np.nan)
        out.append(row)
    return np.array(out)


@pytest.fixture
def vol_files(tmp_path, fake_parc_data, fake_maps):
    img, labels, grid = fake_parc_data
    maps = fake_maps(3)
    nib.save(img, tmp_path / "parc.nii.gz")
    paths = []
    for i, m in enumerate(maps):
        nib.save(m, tmp_path / f"map{i}.nii.gz")
        paths.append(tmp_path / f"map{i}.nii.gz")
    return dict(img=img, labels=labels, grid=grid, maps=maps, paths=paths,
                parc_path=tmp_path / "parc.nii.gz")


# --------------------------------------------------------------------------------------------
# parcellate_data: volumes
# --------------------------------------------------------------------------------------------

@pytest.mark.parametrize("data_form", ["nib", "str", "path", "dict"])
@pytest.mark.parametrize("parc_form", ["nib", "str", "path", "parcellation"])
def test_parcellate_data_volume_input_forms_give_parcel_means(vol_files, data_form, parc_form):
    v = vol_files
    data = {"nib": v["maps"], "str": [str(p) for p in v["paths"]], "path": v["paths"],
            "dict": dict(zip(["a", "b", "c"], v["maps"]))}[data_form]
    parc = {"nib": v["img"], "str": str(v["parc_path"]), "path": v["parc_path"],
            "parcellation": Parcellation.from_path(v["img"], space=SPACE, labels=v["labels"],
                                                   verbose=False)}[parc_form]
    out = parcellate_data(data, parcellation=parc, background_value=False, verbose=False)
    np.testing.assert_allclose(out.values, _manual_means(v["img"], v["maps"]), rtol=1e-5)
    if data_form == "dict":
        assert list(out.index) == ["a", "b", "c"]
    elif data_form in ("str", "path"):
        assert list(out.index) == ["map0", "map1", "map2"]
    if parc_form == "parcellation":
        assert list(out.columns) == v["labels"]


def test_parcellate_data_volume_without_spaces(vol_files):
    """No parc_space/data_space: a NIfTI parcellation and NIfTI data are volumes (the
    data used to be taken for a surface and failed with "Must specify `hemi`")."""
    v = vol_files
    given = parcellate_data(v["maps"], parcellation=v["img"], parc_space=SPACE,
                            data_space=SPACE, verbose=False)
    inferred = parcellate_data(v["maps"], parcellation=v["img"], verbose=False)
    pd.testing.assert_frame_equal(inferred, given)


def test_parcellate_data_single_image_and_string_label(vol_files):
    v = vol_files
    out = parcellate_data(v["maps"][0], parcellation=v["img"], data_labels="one",
                          background_value=False, verbose=False)
    assert out.shape == (1, 24) and list(out.index) == ["one"]
    np.testing.assert_allclose(out.values, _manual_means(v["img"], v["maps"][:1]), rtol=1e-5)


@pytest.mark.parametrize("parc", ["not_a_parcellation", "parc.txt"])
def test_parcellate_data_string_parcellation_not_an_image_raises(vol_files, parc):
    with pytest.raises(ValueError, match="not a NIfTI"):
        parcellate_data(vol_files["maps"], parcellation=parc, verbose=False)


@pytest.mark.parametrize("parc", [5, [1, 2], ("a",)])
def test_parcellate_data_unknown_parcellation_type_raises(vol_files, parc):
    with pytest.raises(TypeError, match="not recognized"):
        parcellate_data(vol_files["maps"], parcellation=parc, verbose=False)


def test_parcellate_data_list_without_parcellation_raises(vol_files):
    with pytest.raises(TypeError, match="must not be None"):
        parcellate_data(vol_files["maps"], verbose=False)


def test_parcellate_data_unknown_data_type_raises():
    with pytest.raises(TypeError, match="Can't import"):
        parcellate_data(5, verbose=False)


def test_parcellate_data_label_counts_checked(vol_files):
    v = vol_files
    with pytest.raises(ValueError, match="Got 10 parcel labels for 24 parcels"):
        parcellate_data(v["maps"], parcellation=v["img"], parc_labels=v["labels"][:10],
                        verbose=False)
    with pytest.raises(ValueError, match="Got 2 data_labels for 3 images"):
        parcellate_data(v["maps"], parcellation=v["img"], data_labels=["a", "b"],
                        verbose=False)
    with pytest.raises(ValueError, match="Got 1 data_labels for 2 rows"):
        parcellate_data(np.zeros((2, 24)), data_labels=["a"], verbose=False)
    with pytest.raises(ValueError, match="Got 1 data_labels for 2 rows"):
        parcellate_data(pd.DataFrame(np.zeros((2, 24))), data_labels=["a"], verbose=False)
    with pytest.raises(ValueError, match="Got 23 parcel labels for 24 columns"):
        parcellate_data(np.zeros((2, 24)), parc_labels=v["labels"][:23], verbose=False)


def test_parcellate_data_array_with_string_label():
    out = parcellate_data(np.arange(24.0), data_labels="one", verbose=False)
    assert list(out.index) == ["one"] and out.shape == (1, 24)


def test_parcellate_data_return_parc(vol_files):
    v = vol_files
    df, parc = parcellate_data(v["maps"][:1], parcellation=v["parc_path"], return_parc=True,
                               verbose=False)
    assert isinstance(parc, nib.Nifti1Image) and df.shape == (1, 24)
    np.testing.assert_array_equal(np.asarray(parc.dataobj), np.asarray(v["img"].dataobj))
    df, parc = parcellate_data(np.zeros((2, 24)), return_parc=True, verbose=False)
    assert parc is None and df.shape == (2, 24)


def test_parcellate_data_valid_datapoint_thresholds(vol_files):
    """Parcels below min_fraction/min_num valid (non-background) voxels become NaN."""
    v = vol_files
    X = v["grid"]["X"]
    # zero out x > 20 mm: right-hemisphere parcels keep only part of their voxels
    maps = [nib.Nifti1Image(np.where(X > 20, 0, np.asarray(m.dataobj)).astype(np.float32),
                            m.affine) for m in v["maps"]]
    lab = np.asarray(v["img"].dataobj).astype(int)
    d0 = np.asarray(maps[0].dataobj)
    n_all = np.array([(lab == i).sum() for i in range(1, 25)])
    n_valid = np.array([((lab == i) & (d0 != 0)).sum() for i in range(1, 25)])

    kw = dict(parcellation=v["img"], background_value=0.0, verbose=False)
    base = parcellate_data(maps, **kw)
    np.testing.assert_allclose(base.values, _manual_means(v["img"], maps, background=0),
                               rtol=1e-5)

    out = parcellate_data(maps, min_fraction_valid_datapoints=0.5, **kw)
    expected_nan = n_valid / n_all < 0.5
    assert 0 < expected_nan.sum() < 24
    np.testing.assert_array_equal(out.isna().all(axis=0).values, expected_nan)

    thr = int(np.median(n_valid[n_valid < n_all]))
    out = parcellate_data(maps, min_num_valid_datapoints=thr, **kw)
    np.testing.assert_array_equal(out.isna().all(axis=0).values, n_valid < thr)

    out = parcellate_data(maps, min_num_valid_datapoints=thr,
                          min_fraction_valid_datapoints=0.5, **kw)
    np.testing.assert_array_equal(out.isna().all(axis=0).values,
                                  (n_valid < thr) | expected_nan)

    out = parcellate_data(maps, min_num_valid_datapoints=10 ** 6, **kw)
    assert out.isna().all(axis=None)


# --------------------------------------------------------------------------------------------
# parcellate_data: surfaces
# --------------------------------------------------------------------------------------------

@pytest.fixture
def surf_files(tmp_path, fake_surface_3k):
    parc, _, labels = fake_surface_3k
    nv = parc[0].darrays[0].data.shape[0]
    rng = np.random.default_rng(0)
    data = tuple(nib.GiftiImage(darrays=[nib.gifti.GiftiDataArray(
        rng.normal(size=nv).astype(np.float32))]) for _ in range(2))
    paths = {}
    for name, g in [("L.label", parc[0]), ("R.label", parc[1]), ("L.func", data[0]),
                    ("R.func", data[1])]:
        paths[name] = str(tmp_path / f"{name}.gii")
        nib.save(g, paths[name])
    means = []
    for p, d in zip(parc, data):
        lab = p.darrays[0].data
        means += [d.darrays[0].data[lab == i].mean() for i in np.trim_zeros(np.unique(lab))]
    return dict(parc=parc, data=data, paths=paths, means=np.array(means))


@pytest.mark.parametrize("form", ["objects", "paths"])
def test_parcellate_data_surface_pair_without_spaces(surf_files, form):
    s = surf_files
    if form == "objects":
        data, parc = [s["data"]], s["parc"]
    else:
        data = [(s["paths"]["L.func"], s["paths"]["R.func"])]
        parc = (s["paths"]["L.label"], s["paths"]["R.label"])
    out = parcellate_data(data, parcellation=parc, background_value=False, verbose=False)
    np.testing.assert_allclose(out.values[0], s["means"], rtol=1e-5)
    if form == "paths":
        assert list(out.index) == ["L.func"]


@pytest.mark.parametrize("form", ["object", "path"])
def test_parcellate_data_single_gifti_parcellation_assumed_left(surf_files, form, caplog):
    """A single GIfTI parcellation without parc_hemi is taken as the left hemisphere (this
    used to set hemi='left', which the Parcellater rejected)."""
    s = surf_files
    data = s["data"][0] if form == "object" else s["paths"]["L.func"]
    parc = s["parc"][0] if form == "object" else s["paths"]["L.label"]
    with caplog.at_level(logging.WARNING, logger="nispace"):
        out = parcellate_data([data], parcellation=parc, background_value=False, verbose=False)
    assert "assuming the left hemisphere" in caplog.text
    np.testing.assert_allclose(out.values[0], s["means"][:12], rtol=1e-5)


def test_parcellate_data_single_gifti_parcellation_right(surf_files):
    s = surf_files
    out = parcellate_data([s["data"][1]], parcellation=s["parc"][1], parc_hemi="R",
                          background_value=False, verbose=False)
    np.testing.assert_allclose(out.values[0], s["means"][12:], rtol=1e-5)


# --------------------------------------------------------------------------------------------
# NiSpace(parcellation=<custom>) and fit()
# --------------------------------------------------------------------------------------------

@pytest.mark.parametrize("form", ["str", "path", "nib"])
def test_nispace_custom_parcellation_forms_equal_parcellation_object(vol_files, form):
    """A custom parcellation as str path (resolved in fit()), Path or image (resolved in
    __init__) gives the same data as a Parcellation object."""
    v = vol_files
    parc = {"str": str(v["parc_path"]), "path": v["parc_path"], "nib": v["img"]}[form]
    kw = dict(x=v["paths"][:2], y=v["paths"][2], verbose=False)
    ref = NiSpace(parcellation=Parcellation.from_path(v["img"], space=SPACE, labels=v["labels"],
                                                      verbose=False), **kw).fit()
    nsp = NiSpace(parcellation=parc, parcellation_labels=v["labels"],
                  parcellation_dist_mat=v["grid"]["dist_mat"], **kw).fit()
    assert isinstance(nsp._parc, Parcellation)
    pd.testing.assert_frame_equal(nsp._X, ref._X)
    pd.testing.assert_frame_equal(nsp._Y, ref._Y)
    assert np.shape(nsp._parc_dist_mat["null_maps"]) == (24, 24)


@pytest.mark.parametrize("form", ["str", "nib"])
def test_nispace_custom_parcellation_quiet_with_verbose_false(vol_files, form, caplog):
    """Building the custom Parcellation used to switch NiSpace's info logging back on."""
    v = vol_files
    parc = str(v["parc_path"]) if form == "str" else v["img"]
    NiSpace(x=v["paths"][:2], y=v["paths"][2], parcellation=parc, verbose=False).fit()
    info = [r.getMessage() for r in caplog.records
            if r.name.startswith("nispace") and r.levelno == logging.INFO]
    assert info == []


@pytest.mark.parametrize("arg", ["parcellation_idc_lh", "parcellation_idc_rh",
                                 "parcellation_idc_sc"])
def test_nispace_parcellation_idc_raise(fake_parcellation, arg):
    with pytest.raises(TypeError, match=f"{arg}.*had no effect"):
        NiSpace(x=np.zeros((2, 24)), parcellation=fake_parcellation, verbose=False,
                **{arg: [0, 1, 2]})


@pytest.fixture
def tables(fake_parc_data):
    labels = fake_parc_data[1]
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(3, 24)), columns=labels, index=list("abc"))
    Y = pd.DataFrame(rng.normal(size=(2, 24)), columns=labels, index=["y1", "y2"])
    Z = pd.DataFrame(rng.normal(size=(1, 24)), columns=labels, index=["z"])
    return X, Y, Z


def test_fit_parcel_count_mismatch_raises(tables):
    X, Y, Z = tables
    with pytest.raises(ValueError, match="differing numbers of parcels in 'x' & 'y'"):
        NiSpace(x=X.values, y=Y.values[:, :20], verbose=False).fit()
    with pytest.raises(ValueError, match="'x'/'y' & 'z'"):
        NiSpace(x=X.values, y=Y.values, z=Z.values[:, :20], verbose=False).fit()


def test_fit_axis_z_needs_parcellation(tables):
    X, Y, _ = tables
    with pytest.raises(ValueError, match="requires a parcellation"):
        NiSpace(x=X, y=Y, z="gm", verbose=False).fit()


def test_fit_axis_z_label_count(tables, fake_parcellation):
    X, Y, _ = tables
    with pytest.raises(ValueError, match="Got 2 z_labels for 1 z axes"):
        NiSpace(x=X, y=Y, z="gm", z_labels=["a", "b"], parcellation=fake_parcellation,
                verbose=False).fit()


def test_fit_drop_nan_drops_parcels_from_x_y_and_z(tables):
    X, Y, Z = tables
    Y, Z = Y.copy(), Z.copy()
    Y.iloc[0, 3] = np.nan
    Z.iloc[0, 5] = np.nan
    kept = [c for i, c in enumerate(X.columns) if i not in (3, 5)]
    nsp = NiSpace(x=X, y=Y, z=Z, drop_nan=True, standardize=False, verbose=False).fit()
    for t in (nsp._X, nsp._Y, nsp._Z):
        assert list(t.columns) == kept
    assert nsp._nan_labs == []
    np.testing.assert_allclose(nsp._Y.values, Y[kept].values, rtol=1e-6)
    nsp = NiSpace(x=X, y=Y, z=Z, standardize=False, verbose=False).fit()
    assert nsp._nan_labs == [X.columns[3], X.columns[5]] and nsp._X.shape[1] == 24
