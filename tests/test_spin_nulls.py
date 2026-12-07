"""Spin-test null maps on a synthetic surface (offline).

Uses the ``fake_surface`` fixture (conftest): two mirrored icospheres with 12 parcels each
and a medial wall, patched in place of the fsaverage/fsLR templates. Ground truth for the
Cornblath method is neuromaps' ``spin_data`` (rotate vertices, average within parcels).
"""

import logging

import numpy as np
import pandas as pd
import pytest

import nispace.nulls as nl
from nispace.nulls import (CornblathMatrix, apply_cornblath_mat, apply_spins, generate_baum_spins,
                           generate_cornblath_mat, generate_null_maps, generate_spins,
                           get_distance_matrix)

# neuromaps' spin code calls scipy.spatial.distance_matrix (deprecated in SciPy 1.18)
pytestmark = pytest.mark.filterwarnings("ignore:`(distance_matrix|minkowski_distance|minkowski_distance_p)` is deprecated:DeprecationWarning")

N = 12  # parcels per hemisphere in the fixture
IDC_LH, IDC_RH = np.arange(N), np.arange(N, 2 * N)


def _vertex_spins(atlas, n_perm, seed):
    from neuromaps.nulls.spins import gen_spinsamples, get_parcel_centroids
    coords, hemiid = get_parcel_centroids(atlas["sphere"], method="surface")
    return gen_spinsamples(coords, hemiid, n_rotate=n_perm, seed=seed, check_duplicates=False)


def _inject_vertex_spins(monkeypatch, spins):
    """Make generate_cornblath_mat use the given vertex rotations."""
    def fake(coords, hemiid, n_perm, seed=None, n_proc=1, out=None, batch_size=None,
             verbose=True):
        if out is not None:
            out[:] = spins[:, :n_perm]
            return out
        return spins[:, :n_perm].copy()
    monkeypatch.setattr(nl, "_gen_spinsamples_parallel", fake)


# ---------------------------------------------------------------------------------------
# Cornblath
# ---------------------------------------------------------------------------------------

@pytest.mark.parametrize("with_nan", [False, True])
def test_cornblath_matches_neuromaps_spin_data(fake_surface, monkeypatch, with_nan):
    from neuromaps.nulls.spins import spin_data
    parc, atlas, _ = fake_surface
    spins = _vertex_spins(atlas, 30, seed=3)
    _inject_vertex_spins(monkeypatch, spins)
    data = np.random.default_rng(0).normal(size=2 * N) + 5
    if with_nan:
        data[[2, 15]] = np.nan

    T_lh, T_rh = generate_cornblath_mat(parc, "fsaverage", n_perm=30, verbose=False)
    ours = apply_cornblath_mat(data, T_lh, T_rh, IDC_LH, IDC_RH)
    ref = spin_data(data, atlas["sphere"], parc, n_rotate=30, spins=spins).T

    np.testing.assert_array_equal(np.isnan(ours), np.isnan(ref))
    np.testing.assert_allclose(ours, ref, rtol=1e-5, equal_nan=True)


def test_cornblath_constant_map_gives_constant_nulls(fake_surface):
    parc, _, _ = fake_surface
    T_lh, T_rh = generate_cornblath_mat(parc, "fsaverage", n_perm=40, seed=1, verbose=False)
    for T in (T_lh, T_rh):
        rs = T.row_sums()
        assert rs.shape == (40, N)
        assert np.all(np.isclose(rs, 1, atol=1e-6) | (rs == 0))
    nulls = apply_cornblath_mat(np.full(2 * N, 3.0), T_lh, T_rh, IDC_LH, IDC_RH)
    assert np.allclose(nulls[~np.isnan(nulls)], 3.0)


def test_cornblath_memmap_parallel_and_dtype_match_serial(fake_surface, monkeypatch, tmp_path):
    parc, atlas, _ = fake_surface
    _inject_vertex_spins(monkeypatch, _vertex_spins(atlas, 12, seed=5))
    serial = generate_cornblath_mat(parc, "fsaverage", n_perm=12, verbose=False)
    par = generate_cornblath_mat(parc, "fsaverage", n_perm=12, n_proc=2, batch_size=5,
                                 memmap_dir=tmp_path, verbose=False)
    double = generate_cornblath_mat(parc, "fsaverage", n_perm=12, dtype=np.float64,
                                    verbose=False)
    for a, b, c in zip(serial, par, double):
        assert isinstance(b, CornblathMatrix) and a.csr.dtype == np.float32
        np.testing.assert_array_equal(a.to_dense(), b.to_dense())
        assert c.csr.dtype == np.float64
        np.testing.assert_allclose(a.to_dense(), c.to_dense(), atol=1e-7)
    # the temporary vertex-spin file is removed
    assert list(tmp_path.iterdir()) == []
    with pytest.raises(ValueError, match="float32 or float64"):
        generate_cornblath_mat(parc, "fsaverage", n_perm=2, dtype=np.float16, verbose=False)


def test_cornblath_matrix_dense_equivalence_and_io(fake_surface, tmp_path):
    from nispace.io import load_spinmat
    parc, _, _ = fake_surface
    T, _ = generate_cornblath_mat(parc, "fsaverage", n_perm=6, seed=2, verbose=False)
    dense = T.to_dense()
    assert T.shape == dense.shape == (6, N, N) and T.ndim == 3 and len(T) == 6
    rs = dense.sum(axis=2)
    assert np.all(np.isclose(rs, 1) | (rs == 0))  # normalized, although counts are stored
    assert T.csr.data.max() > 1 and np.all(T.csr.data == np.round(T.csr.data))
    np.testing.assert_array_equal(T[4], dense[4])
    np.testing.assert_array_equal(T[-1], dense[-1])
    np.testing.assert_array_equal(T.subset(3).to_dense(), dense[:3])
    np.testing.assert_allclose(CornblathMatrix.from_dense(dense).to_dense(), dense, rtol=1e-6)
    with pytest.raises(ValueError, match="only 6 are stored"):
        T.subset(7)
    # a hemisphere's nulls = weighted mean of the rotated data, row by row
    d = np.random.default_rng(1).normal(size=N)
    np.testing.assert_allclose(T.apply(d), dense @ d / dense.sum(axis=2), rtol=1e-5)

    # file round trip: CornblathMatrix npz -> CornblathMatrix; dense npz ("data") -> array
    T.save(tmp_path / "lh.spin.npz")
    with np.load(tmp_path / "lh.spin.npz") as f:  # exact vertex counts, compact integers
        assert f["data"].dtype == np.uint16 and f["indices"].dtype == np.uint16
    np.savez_compressed(tmp_path / "dense.npz", data=dense)
    lh, old = load_spinmat((tmp_path / "lh.spin.npz", tmp_path / "dense.npz"))
    assert isinstance(lh, CornblathMatrix)
    np.testing.assert_array_equal(lh.csr.toarray(), T.csr.toarray())
    np.testing.assert_allclose(lh.to_dense(), dense, rtol=1e-6)
    assert isinstance(old, np.ndarray) and old.shape == (6, N, N)
    assert load_spinmat(T) is T
    # non-integer weights (e.g. converted dense matrices) are saved as float32
    W = CornblathMatrix.from_dense(dense)
    W.save(tmp_path / "w.npz")
    with np.load(tmp_path / "w.npz") as f:
        assert f["data"].dtype == np.float32
    np.testing.assert_allclose(CornblathMatrix.load(tmp_path / "w.npz").to_dense(), dense,
                               rtol=1e-6)
    with pytest.raises(ValueError, match="not a NiSpace Cornblath matrix"):
        CornblathMatrix.load(tmp_path / "dense.npz")


def test_apply_cornblath_rejects_column_normalized_matrix(fake_surface):
    parc, _, _ = fake_surface
    T_lh, T_rh = generate_cornblath_mat(parc, "fsaverage", n_perm=10, seed=1, verbose=False)
    T = T_lh.to_dense()
    # pre-0.1.0 format: normalized per source parcel (columns)
    T_old = T / np.where(T.sum(axis=1, keepdims=True) > 0, T.sum(axis=1, keepdims=True), 1)
    assert not np.allclose(T_old.sum(axis=2), 1)
    with pytest.raises(ValueError, match="rows that do not sum to 1"):
        apply_cornblath_mat(np.ones(2 * N), T_old, T_rh, IDC_LH, IDC_RH)
    with pytest.raises(ValueError, match="hold 10 rotations"):
        apply_cornblath_mat(np.ones(2 * N), T_lh, T_rh, IDC_LH, IDC_RH, n_perm=11)
    with pytest.raises(TypeError, match="CornblathMatrix or a 3-D array"):
        apply_cornblath_mat(np.ones(2 * N), T_lh.to_dense()[0], T_rh, IDC_LH, IDC_RH)


def test_apply_cornblath_n_perm_subset_and_uncovered_positions():
    T = np.tile(np.eye(3, dtype=np.float32), (5, 1, 1))  # dense input is converted
    data = np.array([1.0, 2.0, 3.0, 9.0, 4.0, 5.0, 6.0])  # position 3: not cortex
    out = apply_cornblath_mat(data, T, T, [0, 1, 2], [4, 5, 6], n_perm=2)
    assert out.shape == (2, 7)
    assert np.isnan(out[:, 3]).all()
    np.testing.assert_array_equal(out[:, [0, 1, 2, 4, 5, 6]], np.tile(data[[0, 1, 2, 4, 5, 6]], (2, 1)))


def test_generate_cornblath_mat_single_hemisphere_and_labels(fake_surface):
    """One hemisphere = that hemisphere of the bilateral matrices (same rotations), and the
    parcels follow label order whatever the label values are."""
    import nibabel as nib
    parc, _, _ = fake_surface
    T_lh, T_rh = generate_cornblath_mat(parc, "fsaverage", n_perm=8, seed=3, verbose=False)
    only_l = generate_cornblath_mat(parc[0], "fsaverage", n_perm=8, seed=3, verbose=False,
                                    parc_hemi="L")
    only_r = generate_cornblath_mat(parc[1], "fsaverage", n_perm=8, seed=3, verbose=False,
                                    parc_hemi=["R"])
    np.testing.assert_array_equal(only_l[0].to_dense(), T_lh.to_dense())
    np.testing.assert_array_equal(only_r[1].to_dense(), T_rh.to_dense())
    assert only_l[1].shape == only_r[0].shape == (8, 0, 0)

    # non-consecutive label values (x10, rh not continuing lh) -> same matrices
    def relabel(img, f):
        lab = np.asarray(img.agg_data()).astype(np.int32)
        return nib.GiftiImage(darrays=[nib.gifti.GiftiDataArray(
            np.where(lab > 0, f(lab), 0).astype(np.int32), intent="NIFTI_INTENT_LABEL",
            datatype="NIFTI_TYPE_INT32")])
    odd = (relabel(parc[0], lambda l: l * 10), relabel(parc[1], lambda l: (l - N) * 7))
    T2 = generate_cornblath_mat(odd, "fsaverage", n_perm=8, seed=3, verbose=False)
    np.testing.assert_array_equal(T2[0].to_dense(), T_lh.to_dense())
    np.testing.assert_array_equal(T2[1].to_dense(), T_rh.to_dense())

    with pytest.raises(ValueError, match="parc_hemi='L' or 'R'"):
        generate_cornblath_mat(parc[0], "fsaverage", n_perm=2)
    with pytest.raises(ValueError, match="requires a surface parcellation"):
        generate_cornblath_mat((None, None), "fsaverage", n_perm=2)


@pytest.mark.parametrize("hemi", ["L", "R"])
def test_generate_null_maps_cornblath_single_hemisphere(fake_surface, hemi):
    """Single-hemisphere data: nulls equal the bilateral nulls restricted to that hemisphere,
    from generated as well as from precomputed (trimmed) matrices."""
    parc, _, _ = fake_surface
    data = np.random.default_rng(4).normal(size=(2, 2 * N))
    both, (T_lh, T_rh) = _gnm("cornblath", data, parc)
    idc = IDC_LH if hemi == "L" else IDC_RH
    one_img = parc[0] if hemi == "L" else parc[1]
    sub = data[:, idc]
    kw = dict(parc_hemi=[hemi], parc_idc_lh=np.arange(N) if hemi == "L" else [],
              parc_idc_rh=np.arange(N) if hemi == "R" else [])
    gen, _ = _gnm("cornblath", sub, one_img, **kw)
    T_keep = (T_lh, CornblathMatrix.empty(T_lh.n_perm)) if hemi == "L" else \
        (CornblathMatrix.empty(T_rh.n_perm), T_rh)
    pre, _ = _gnm("cornblath", sub, one_img, spin_mat=T_keep, **kw)
    np.testing.assert_allclose(gen.data, both.data[:, :, idc], rtol=1e-6, equal_nan=True)
    np.testing.assert_allclose(pre.data, both.data[:, :, idc], rtol=1e-6, equal_nan=True)


def test_cornblath_verbose_false_prints_nothing(fake_surface, capsys):
    parc, _, _ = fake_surface
    generate_null_maps("cornblath", np.ones((1, 2 * N)), parc, parc_space="fsaverage",
                       parc_hemi=["L", "R"], parc_idc_lh=IDC_LH, parc_idc_rh=IDC_RH,
                       n_nulls=5, seed=0, verbose=False)
    out = capsys.readouterr()
    assert out.out == "" and out.err == ""


# ---------------------------------------------------------------------------------------
# Parcel-index spins (Alexander-Bloch, Vasa, Hungarian, Baum)
# ---------------------------------------------------------------------------------------

def test_apply_spins_indexing_and_dropped_parcels():
    data = np.array([10.0, 11.0, 12.0, 99.0, 20.0, 21.0, 22.0])
    spins_lh = np.array([[1, 2], [2, 0], [0, -1]], dtype=np.int32)
    spins_rh = np.array([[2, 0], [0, 1], [1, 2]], dtype=np.int32)
    out = apply_spins(data, spins_lh, spins_rh, [0, 1, 2], [4, 5, 6])
    expected = np.array([[11, 12, 10, np.nan, 22, 20, 21],
                         [12, 10, np.nan, np.nan, 20, 21, 22]])
    np.testing.assert_array_equal(out, expected)
    assert apply_spins(data, spins_lh, spins_rh, [0, 1, 2], [4, 5, 6], n_perm=1).shape == (1, 7)


@pytest.mark.parametrize("method", ["original", "vasa", "hungarian"])
def test_generate_spins_matches_neuromaps_and_mirrors_hemispheres(fake_surface, method):
    from neuromaps.nulls.spins import gen_spinsamples, get_parcel_centroids
    parc, atlas, _ = fake_surface
    spins_lh, spins_rh = generate_spins(parc, "fsaverage", n_perm=25, method=method, seed=4)
    assert spins_lh.shape == spins_rh.shape == (N, 25)
    assert spins_lh.dtype == np.int32
    assert spins_lh.min() >= 0 and spins_lh.max() < N and spins_rh.max() < N

    coords, hemiid = get_parcel_centroids(atlas["sphere"], parcellation=parc, method="surface")
    ref = gen_spinsamples(coords, hemiid, n_rotate=25, method=method, seed=4)
    np.testing.assert_array_equal(np.vstack([spins_lh, spins_rh + N]), ref)
    # the right hemisphere is rotated with the mirrored rotation: on mirror-image
    # hemispheres both get the same reassignment
    np.testing.assert_array_equal(spins_lh, spins_rh)
    if method in ("vasa", "hungarian"):  # one-to-one reassignment
        assert all(len(np.unique(spins_lh[:, k])) == N for k in range(25))


@pytest.mark.parametrize("hemi", ["L", "R", None])
def test_generate_spins_single_hemisphere(fake_surface, hemi, caplog):
    parc, _, _ = fake_surface
    img = parc[0] if hemi != "R" else parc[1]
    with caplog.at_level(logging.WARNING, logger="nispace.nulls"):
        spins_lh, spins_rh = generate_spins(img, "fsaverage", n_perm=10, seed=0,
                                            parc_hemi=[hemi] if hemi else None)
    on, off = (spins_rh, spins_lh) if hemi == "R" else (spins_lh, spins_rh)
    assert on.shape == (N, 10) and off.shape == (0, 10)
    assert on.min() >= 0 and on.max() < N
    assert ("assuming 'L'" in caplog.text) == (hemi is None)


def test_generate_spins_rejects_volume(fake_parc_data):
    with pytest.raises(ValueError, match="surface parcellation"):
        generate_spins(fake_parc_data[0], "fsaverage", n_perm=2)


def test_generate_baum_spins(fake_surface):
    parc, _, _ = fake_surface
    spins_lh, spins_rh = generate_baum_spins(parc, "fsaverage", n_perm=20, seed=2)
    assert spins_lh.shape == spins_rh.shape == (N, 20)
    assert spins_lh.min() >= -1 and spins_lh.max() < N and spins_rh.max() < N
    np.testing.assert_array_equal(spins_lh, spins_rh)  # mirrored hemispheres
    with pytest.raises(ValueError, match="bilateral"):
        generate_baum_spins(parc[0], "fsaverage", n_perm=2)


# ---------------------------------------------------------------------------------------
# generate_null_maps: spin path
# ---------------------------------------------------------------------------------------

SPIN_METHODS = ["alexander_bloch", "vasa", "hungarian", "baum", "cornblath", "spin"]


def _gnm(method, data, parc, **kw):
    kw = dict(parc_space="fsaverage", parc_hemi=["L", "R"], parc_idc_lh=IDC_LH,
              parc_idc_rh=IDC_RH, n_nulls=15, seed=7, verbose=False) | kw
    return generate_null_maps(method, data, parc, **kw)


@pytest.mark.parametrize("method", SPIN_METHODS)
def test_generate_null_maps_spin_methods(fake_surface, method):
    parc, _, _ = fake_surface
    data = pd.DataFrame(np.random.default_rng(1).normal(size=(2, 2 * N)), index=["a", "b"])
    nm, spin_mat = _gnm(method, data, parc)
    assert nm.data.shape == (2, 15, 2 * N)
    assert list(nm.labels) == ["a", "b"]
    assert nm.null_method_str == nl._parse_null_method(method)[0]
    if method in ("alexander_bloch", "vasa", "hungarian"):
        # each null value is a value of the same map and hemisphere
        for i in range(2):
            for idc in (IDC_LH, IDC_RH):
                assert np.isin(nm.data[i][:, idc], data.values[i, idc]).all()
    else:
        assert np.isnan(nm.data).mean() < 0.1
    # reusing the returned spin matrix reproduces the nulls
    if method not in ("vasa", "hungarian"):
        nm2, _ = _gnm(method, data, parc, spin_mat=spin_mat, seed=99)
        np.testing.assert_array_equal(nm.data, nm2.data)


@pytest.mark.parametrize("method", ["alexander_bloch", "cornblath"])
def test_generate_null_maps_invalid_spin_mat_is_regenerated(fake_surface, method, caplog):
    parc, _, _ = fake_surface
    data = np.random.default_rng(1).normal(size=(1, 2 * N))
    ref, _ = _gnm(method, data, parc)
    bad = (np.zeros((N, 3), np.int32),) * 2 if method == "alexander_bloch" else (np.zeros((3, N, N)),) * 2
    with caplog.at_level(logging.WARNING, logger="nispace.nulls"):
        nm, spin_mat = _gnm(method, data, parc, spin_mat=bad, verbose=True)
    assert "Regenerating" in caplog.text
    np.testing.assert_array_equal(nm.data, ref.data)
    assert spin_mat[0].shape[-1 if method == "alexander_bloch" else 0] == 15


def test_generate_null_maps_vasa_ignores_spin_mat(fake_surface):
    parc, _, _ = fake_surface
    data = np.random.default_rng(1).normal(size=(1, 2 * N))
    ref, _ = _gnm("vasa", data, parc)
    stale = (np.zeros((N, 15), np.int32),) * 2
    nm, spin_mat = _gnm("vasa", data, parc, spin_mat=stale)
    np.testing.assert_array_equal(nm.data, ref.data)
    assert spin_mat[0].any()


def test_generate_null_maps_spin_errors(fake_surface, fake_parc_data):
    parc, _, _ = fake_surface
    data = np.ones((1, 2 * N))
    with pytest.raises(ValueError, match="requires a surface parcellation"):
        _gnm("alexander_bloch", data, fake_parc_data[0])
    with pytest.raises(ValueError, match="parc_idc_lh"):
        _gnm("alexander_bloch", data, parc, parc_idc_rh=None)
    with pytest.raises(ValueError, match="bilateral"):
        _gnm("baum", data, parc[0])
    with pytest.raises(ValueError, match="parc_hemi='L' or 'R'"):
        _gnm("cornblath", data, parc[0])  # one hemisphere, but parc_hemi=["L", "R"]
    with pytest.raises(TypeError, match="n_components"):
        _gnm("alexander_bloch", data, parc, n_components=5)


def test_generate_null_maps_spin_plus_moran_split(fake_surface, rng):
    parc, _, _ = fake_surface
    n_sc = 6
    data = rng.normal(size=(2, 2 * N + n_sc))
    sc_xyz = rng.normal(size=(n_sc, 3)) * 20
    dist_sc = np.sqrt(((sc_xyz[:, None] - sc_xyz[None]) ** 2).sum(-1)).astype(np.float32)
    nm, spin_mat = _gnm("spin+moran", data, parc, parc_idc_sc=np.arange(2 * N, 2 * N + n_sc),
                        dist_mat_sc=dist_sc, parc_space_sc="MNI152NLin6Asym")
    assert nm.data.shape == (2, 15, 2 * N + n_sc)
    assert nm.null_method_str == "cornblath+moran"
    assert not np.isnan(nm.data[:, :, 2 * N:]).any()  # subcortex: Moran nulls
    assert spin_mat[0].ndim == 3  # cortex: Cornblath matrices
    # Moran nulls of the subcortex are not a reordering of the data
    assert not np.isin(nm.data[0, :, 2 * N:], data[0, 2 * N:]).all()
    with pytest.raises(ValueError, match="cortex-only"):
        _gnm("moran+spin", data, parc, parc_idc_sc=np.arange(2 * N, 2 * N + n_sc))


# ---------------------------------------------------------------------------------------
# Surface distance matrices
# ---------------------------------------------------------------------------------------

@pytest.mark.parametrize("centroids", [False, True])
def test_surface_geodesic_distance_matrix(fake_surface, centroids):
    parc, atlas, _ = fake_surface
    d_lh, d_rh = get_distance_matrix(parc, "fsaverage", parc_resample=None,
                                     centroids=centroids, verbose=False)
    assert d_lh.shape == d_rh.shape == (N, N)
    np.testing.assert_allclose(d_lh, d_lh.T)
    assert (np.diag(d_lh) == 0).all() and (d_lh[~np.eye(N, dtype=bool)] > 0).all()
    np.testing.assert_allclose(d_lh, d_rh, rtol=1e-5)  # mirrored hemispheres
    if centroids:
        # mesh-graph distance between centroid vertices on a radius-100 sphere: at least
        # the straight-line distance (edges are chords) and close to the great-circle
        # distance (paths go around the medial wall)
        cent = nl.find_surf_parc_centroids(parc[0], parc_hemi=["L"], parc_density="1k")
        chord = np.linalg.norm(cent[:, None] - cent[None], axis=-1)
        great_circle = 100 * np.arccos(np.clip(cent @ cent.T / 100 ** 2, -1, 1))
        off = ~np.eye(N, dtype=bool)
        assert (d_lh[off] >= chord[off] - 1e-3).all()
        ratio = d_lh[off] / great_circle[off]
        assert np.median(ratio) < 1.05 and ratio.max() < 1.3


def test_surface_euclidean_distance_matrix_and_centroids(fake_surface):
    parc, atlas, _ = fake_surface
    d = get_distance_matrix(parc, "fsaverage", parc_resample=None, surf_euclidean=True,
                            verbose=False)
    assert d.shape == (2 * N, 2 * N)
    cent = nl.find_surf_parc_centroids(parc)
    lab = parc[0].agg_data()
    xyz = atlas["sphere"].L.darrays[0].data
    for i in range(N):
        verts = xyz[lab == i + 1]
        # snapped centroid: the parcel vertex closest to the parcel's mean coordinate
        exp = verts[np.argmin(np.linalg.norm(verts - verts.mean(0), axis=1))]
        np.testing.assert_allclose(cent[i], exp)
    np.testing.assert_allclose(d, np.linalg.norm(cent[:, None] - cent[None], axis=-1), rtol=1e-5)
    raw = nl.find_surf_parc_centroids(parc, snap=False)
    np.testing.assert_allclose(raw[0], xyz[lab == 1].mean(0), rtol=1e-5)
    with pytest.raises(TypeError):
        nl.find_surf_parc_centroids(np.zeros(3))


# ---------------------------------------------------------------------------------------
# Through Parcellation and NiSpace
# ---------------------------------------------------------------------------------------

@pytest.fixture
def fake_surface_parcellation(fake_surface):
    from nispace.core.parcellation import Parcellation
    parc, _, labels = fake_surface
    dist = get_distance_matrix(parc, "fsaverage", parc_resample=None, centroids=True,
                               verbose=False)
    return Parcellation.from_path(parc, space="fsaverage", labels=labels, dist_mat=dist,
                                  symmetric=True, name="fakesurf", verbose=False)


def test_parcellation_get_surface_for_spins(fake_surface_parcellation):
    img, spin_mat, space = fake_surface_parcellation.get_surface_for_spins()
    assert isinstance(img, tuple) and len(img) == 2
    assert spin_mat is None and space == "fsaverage"


@pytest.mark.parametrize("method", ["spin", "alexander_bloch", "baum"])
def test_nispace_permute_with_spin_nulls(fake_surface_parcellation, method):
    from nispace import NiSpace
    rng = np.random.default_rng(0)
    cols = [f"hemi-L_p{i}" for i in range(N)] + [f"hemi-R_p{i}" for i in range(N)]
    X = pd.DataFrame(rng.normal(size=(3, 2 * N)), index=["a", "b", "c"], columns=cols)
    Y = pd.DataFrame(X.values[[0]] + 0.3 * rng.normal(size=(1, 2 * N)), index=["y"],
                     columns=cols)
    nsp = NiSpace(x=X, y=Y, parcellation=fake_surface_parcellation, verbose=False).fit()
    nsp.colocalize("pearson")
    nsp.permute("maps", maps_method=method, n_perm=40, seed=1)
    p = nsp.get_p_values()
    assert p.shape == (1, 3) and p.notna().all().all()
    assert p.loc["y", "a"] < p.loc["y", ["b", "c"]].min()  # Y was built from X map "a"
