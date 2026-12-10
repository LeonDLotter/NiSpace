"""permute("maps", maps_method="pasta"): PaSTA p-values against direct brain-pasta calls.

Offline: DataFrame input with hemisphere-prefixed labels and explicit coordinates (two
mirrored hemispheres of 40 parcels), plus one run on the fake parcellation (centroids
from the image).
"""

import logging
import warnings

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm, rankdata

pasta = pytest.importorskip("pasta")

from nispace import NiSpace  # noqa: E402
from nispace.stats.pasta import pasta_p  # noqa: E402

N_HEMI = 40


def _coords(n_hemi=N_HEMI, seed=0):
    lh = np.random.default_rng(seed).uniform([-70, -100, -40], [-5, 70, 70], size=(n_hemi, 3))
    return np.vstack([lh, lh * [-1, 1, 1]])


def _maps(n, coords, seed, ell=25.0):
    """Smooth maps: exponential covariance exp(-d/ell), partly mirrored."""
    rng = np.random.default_rng(seed)
    d = np.sqrt(((coords[:, None] - coords[None]) ** 2).sum(-1))
    L = np.linalg.cholesky(np.exp(-d / ell) + 1e-8 * np.eye(len(coords)))
    return (L @ rng.normal(size=(len(coords), n))).T


def _labels(n_hemi=N_HEMI):
    return [f"hemi-L_p{i}" for i in range(n_hemi)] + [f"hemi-R_p{i}" for i in range(n_hemi)]


@pytest.fixture
def data():
    coords = _coords()
    labels = _labels()
    X = pd.DataFrame(_maps(3, coords, 1), index=[f"x{i}" for i in range(3)], columns=labels)
    Y = pd.DataFrame(_maps(2, coords, 2), index=[f"y{i}" for i in range(2)], columns=labels)
    lh = np.array([lab.startswith("hemi-L") for lab in labels])
    return X, Y, coords, lh


def _nsp(X, Y, method="pearson", **kw):
    nsp = NiSpace(x=X, y=Y, parcellation=None, verbose=False, n_proc=1, **kw).fit()
    nsp.colocalize(method)
    return nsp


def _f32(df):
    """Values as NiSpace stores them (float32): direct brain-pasta references must use the
    same input, the variogram fit is sensitive to float32 rounding."""
    return df.to_numpy(dtype=np.float32).astype(float)


def _pasta_p(nsp, coords, maps_options=None, **kw):
    nsp.permute("maps", maps_method="pasta", maps_options={"coords": coords} | (maps_options or {}),
                **kw)
    return nsp.get_p_values(maps_method="pasta")


def _ranks_within(v, groups):
    out = np.full(v.shape, np.nan)
    for g in groups:
        out[g] = rankdata(v[g])
    return out


def test_bilateral_pearson_equals_pasta_bilateral(data):
    X, Y, coords, lh = data
    p = _pasta_p(_nsp(X, Y), coords)
    assert p.shape == (2, 3) and list(p.columns) == list(X.index)
    for i_y in range(2):
        for i_x in range(3):
            ref = pasta.pasta_bilateral(_f32(X)[i_x], _f32(Y)[i_y], lh, coords).pef
            assert p.iloc[i_y, i_x] == pytest.approx(ref, rel=1e-5)


def test_spearman_ranks_within_hemispheres_pairwise_complete(data):
    X, Y, coords, lh = data
    X, Y = X.copy(), Y.copy()
    X.iloc[0, [3, 50]] = np.nan  # mismatched NaNs: ranks must use the pair's parcels
    Y.iloc[1, 10] = np.nan
    p = _pasta_p(_nsp(X, Y, "spearman"), coords)
    for i_y in range(2):
        for i_x in range(3):
            x, y = _f32(X)[i_x].copy(), _f32(Y)[i_y].copy()
            ok = np.isfinite(x) & np.isfinite(y)
            x[~ok], y[~ok] = np.nan, np.nan
            groups = (ok & lh, ok & ~lh)
            ref = pasta.pasta_bilateral(_ranks_within(x, groups), _ranks_within(y, groups),
                                        lh, coords).pef
            assert p.iloc[i_y, i_x] == pytest.approx(ref, rel=1e-5)


def test_nan_parcels_equal_dropping_them(data):
    X, Y, coords, lh = data
    X = X.copy()
    X.iloc[:, [2, 45]] = np.nan
    p = _pasta_p(_nsp(X, Y), coords)
    keep = np.ones(len(lh), bool)
    keep[[2, 45]] = False
    ref = pasta.pasta_bilateral(_f32(X)[1, keep], _f32(Y)[0, keep], lh[keep],
                                coords[keep]).pef
    assert p.iloc[0, 1] == pytest.approx(ref, rel=1e-5)


@pytest.mark.parametrize("k", [0.0, 0.3, 1.0])
def test_k_matches_combination_formula(data, k):
    X, Y, coords, lh = data
    p = _pasta_p(_nsp(X, Y), coords, maps_options={"k": k})
    f0, f1 = pasta.pasta_bilateral(_f32(X)[0], _f32(Y)[0], lh, coords).fit_hemi
    z0, z1, w0, w1 = np.arctanh(f0.rX), np.arctanh(f1.rX), f0.nef - 3, f1.nef - 3
    z = (w0 * z0 + w1 * z1) / (w0 + w1)
    var = (w0 + w1 + 2 * k * np.sqrt(w0 * w1)) / (w0 + w1) ** 2
    assert p.iloc[0, 0] == pytest.approx(2 * norm.sf(abs(z) / np.sqrt(var)), rel=1e-5)


@pytest.mark.parametrize("k", [-0.1, 1.5, "auto"])
def test_k_outside_unit_interval_raises(data, k):
    X, Y, coords, _ = data
    with pytest.raises(ValueError, match="maps_options\\['k'\\]"):
        _pasta_p(_nsp(X, Y), coords, maps_options={"k": k})


def test_one_sided_is_half_two_sided_in_direction_of_combined_r(data):
    X, Y, coords, lh = data
    nsp = _nsp(X, Y)
    two = _pasta_p(nsp, coords).values
    up = _pasta_p(nsp, coords, p_tails="upper").values
    lo = _pasta_p(nsp, coords, p_tails="lower").values
    np.testing.assert_allclose(np.minimum(up, lo), two / 2, rtol=1e-5)
    np.testing.assert_allclose(up + lo, 1, rtol=1e-5)
    r = pasta.pasta_bilateral(_f32(X)[0], _f32(Y)[0], lh, coords).rX
    assert (up[0, 0] < 0.5) == (r > 0)


def test_midline_parcels_left_out(data):
    X, Y, coords, lh = data
    labels = list(X.columns)
    labels[0], labels[N_HEMI] = "vermis", "brainstem"  # no hemisphere prefix
    X, Y = X.set_axis(labels, axis=1), Y.set_axis(labels, axis=1)
    p = _pasta_p(_nsp(X, Y), coords)
    keep = np.ones(len(lh), bool)
    keep[[0, N_HEMI]] = False
    ref = pasta.pasta_bilateral(_f32(X)[0, keep], _f32(Y)[0, keep], lh[keep],
                                coords[keep]).pef
    assert p.iloc[0, 0] == pytest.approx(ref, rel=1e-5)


def test_too_few_parcels_in_a_hemisphere_gives_nan_and_warning(data, caplog):
    X, Y, coords, lh = data
    X = X.copy()
    X.iloc[0, N_HEMI + 2:] = np.nan  # right hemisphere of x0: 2 parcels (with 3, a
    # nugget-only fit can still give N_eff = n + 1 = 4)
    with caplog.at_level(logging.WARNING), warnings.catch_warnings():
        warnings.simplefilter("error")  # brain-pasta's RuntimeWarning must not escape
        p = _pasta_p(_nsp(X, Y), coords)
    assert p.iloc[:, 0].isna().all()
    assert p.iloc[:, 1:].notna().all().all()
    assert "PaSTA" in caplog.text and "x0" in caplog.text


def test_single_hemisphere_uses_plain_pasta(data):
    X, Y, coords, _ = data
    Xl, Yl = X.iloc[:, :N_HEMI], Y.iloc[:, :N_HEMI]
    p = _pasta_p(_nsp(Xl, Yl), coords[:N_HEMI])
    ref = pasta.pasta(_f32(Xl)[2], _f32(Yl)[1], coords[:N_HEMI]).pef
    assert p.iloc[1, 2] == pytest.approx(ref, rel=1e-5)


def test_hemi_required_without_labels(data):
    X, Y, coords, lh = data
    labels = [f"p{i}" for i in range(X.shape[1])]
    X, Y = X.set_axis(labels, axis=1), Y.set_axis(labels, axis=1)
    nsp = _nsp(X, Y)
    with pytest.raises(ValueError, match="maps_options"):
        _pasta_p(nsp, coords)
    p = _pasta_p(nsp, coords, maps_options={"hemi": np.where(lh, "L", "R")})
    ref = pasta.pasta_bilateral(_f32(X)[0], _f32(Y)[0], lh, coords).pef
    assert p.iloc[0, 0] == pytest.approx(ref, rel=1e-5)
    # a Series is matched to the labels
    p_s = _pasta_p(nsp, coords, maps_options={"hemi": pd.Series(np.where(lh, "L", "R"), index=labels)[::-1]})
    assert p_s.iloc[0, 0] == pytest.approx(ref, rel=1e-5)


def test_coexists_with_moran_and_mc(data):
    X, Y, coords, _ = data
    nsp = _nsp(X, Y.iloc[:1])
    dist = np.sqrt(((coords[:, None] - coords[None]) ** 2).sum(-1))
    nsp.permute("maps", maps_method="moran", n_perm=50, dist_mat=dist)
    _pasta_p(nsp, coords)
    p_pasta = nsp.get_p_values(maps_method="pasta")
    p_moran = nsp.get_p_values(maps_method="moran")
    assert not np.allclose(p_pasta.values, p_moran.values)
    keys = [k for k in nsp._p_colocs if "mc-none" in k]
    assert any("null-pasta" in k for k in keys) and any("null-moran" in k for k in keys)
    nsp.correct_p("fdr_bh")
    p_fdr = nsp.get_p_values(maps_method="pasta", mc_method="fdrbh")
    assert (p_fdr.values >= p_pasta.values - 1e-7).all()
    nsp.correct_p("maxT")  # moran corrected, PaSTA skipped with a warning


def test_maxT_raises_for_pasta_only(data):
    X, Y, coords, _ = data
    nsp = _nsp(X, Y)
    _pasta_p(nsp, coords)
    with pytest.raises(ValueError, match="null distributions"):
        nsp.correct_p("maxT")


@pytest.mark.parametrize("option", [{"pooled_p": "mean"}, {"n_perm": 100},
                                    {"memmap_path": True}, {"maps_batch_size": 5}])
def test_options_without_effect_raise(data, option):
    """PaSTA uses no null maps: these options used to be logged as ignored."""
    X, Y, coords, _ = data
    nsp = _nsp(X, Y)
    with pytest.raises(TypeError, match=next(iter(option))) as e:
        nsp.permute("maps", maps_method="pasta", maps_options={"coords": coords}, **option)
    if "pooled_p" in option:  # points to the explicit route for a pooled test
        assert "transform_y('mean(y)')" in str(e.value)
    assert not nsp._p_colocs


def test_multiple_y_auto_logs_mean_map_hint(data, caplog):
    X, Y, coords, _ = data
    nsp = _nsp(X, Y)
    with caplog.at_level(logging.INFO):
        nsp.permute("maps", maps_method="pasta", maps_options={"coords": coords}, verbose=True)
    assert "transform_y('mean(y)')" in caplog.text


def test_mean_map_route_for_pooled_test(data):
    """The documented route: z-score Y, average with transform_y("mean(y)"), test with
    PaSTA. One p-value per X map, equal to PaSTA on the mean of the z-scored Y maps."""
    X, Y, coords, lh = data
    nsp = NiSpace(x=X, y=Y, parcellation=None, standardize="xyz", verbose=False,
                  n_proc=1).fit()
    nsp.transform_y("mean(y)")
    nsp.colocalize("pearson")
    p = _pasta_p(nsp, coords)
    assert p.shape == (1, 3)
    y_mean = nsp.get_y(Y_transform="mean(y)")
    # the transformed Y is the mean of the per-map z-scored Y (up to scale)
    y_z = (Y - Y.mean(axis=1).to_numpy()[:, None]) / Y.std(axis=1).to_numpy()[:, None]
    assert np.corrcoef(y_mean.to_numpy().ravel(), y_z.mean(axis=0))[0, 1] == pytest.approx(1)
    for i_x in range(3):
        ref = pasta.pasta_bilateral(_f32(nsp.get_x())[i_x], _f32(y_mean)[0], lh, coords).pef
        assert p.iloc[0, i_x] == pytest.approx(ref, rel=1e-5)


@pytest.mark.parametrize("method, with_z, match", [("pearson", True, "Z regressed out"),
                                                   ("mlr", False, "pearson")])
def test_unsupported_methods_raise(data, method, with_z, match):
    X, Y, coords, _ = data
    kw = dict(z=X.iloc[:1] * 0.5 + 1) if with_z else {}
    nsp = _nsp(X.iloc[1:], Y, method, **kw)
    with pytest.raises(ValueError, match=match):
        _pasta_p(nsp, coords)


@pytest.mark.parametrize("kw, match", [
    (dict(maps_method=("pasta", "moran")), "cortex/subcortex"),
    (dict(maps_method="pasta+moran"), "cortex/subcortex"),
])
def test_tuple_raises(data, kw, match):
    X, Y, coords, _ = data
    with pytest.raises(ValueError, match=match):
        _nsp(X, Y).permute("maps", maps_options={"coords": coords}, **kw)


def test_maps_nulls_raises(data):
    X, Y, coords, _ = data
    with pytest.raises(ValueError, match="maps_nulls"):
        _pasta_p(_nsp(X, Y), coords, maps_nulls={"x0": np.zeros((5, X.shape[1]))})


def test_binary_y_raises(data):
    X, Y, coords, _ = data
    Yb = (Y > 0).astype(float)
    nsp = NiSpace(x=X, y=Yb, parcellation=None, binary_y=True, verbose=False, n_proc=1).fit()
    nsp.colocalize("pearson")
    with pytest.raises(ValueError, match="binary_y"):
        _pasta_p(nsp, coords)


def test_wrapper_validates_inputs(data):
    X, Y, coords, lh = data
    with pytest.raises(ValueError, match="k must be"):
        pasta_p(X.values, Y.values, coords, hemi=np.where(lh, "L", "R"), k=2)
    with pytest.raises(ValueError, match="hemisphere"):
        pasta_p(X.values, Y.values, coords, hemi=["Q"] * X.shape[1])


def test_fake_parcellation_uses_centroids(fake_parcellation, fake_maps):
    xs, ys = fake_maps(2, seed=0), fake_maps(1, seed=3)
    nsp = NiSpace(x=xs, y=ys, parcellation=fake_parcellation, verbose=False, n_proc=1).fit()
    nsp.colocalize("pearson")
    nsp.permute("maps", maps_method="pasta")
    p = nsp.get_p_values(maps_method="pasta")
    X, Y = nsp.get_x(), nsp.get_y()
    lh = np.array([lab.startswith("hemi-L") for lab in X.columns])
    c = fake_parcellation.get_centroids()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        fit = pasta.pasta_bilateral(_f32(X)[1], _f32(Y)[0], lh, c)
    if fit.run_status:
        assert p.iloc[0, 1] == pytest.approx(fit.pef, rel=1e-5)
    else:
        assert np.isnan(p.iloc[0, 1])


# --- workflows: maps_method="pasta" via permute_kwargs ---

def test_colocalization_workflow(data, caplog):
    from nispace import workflows
    X, Y, coords, lh = data
    with caplog.at_level(logging.WARNING):
        nsp = workflows.colocalization(
            y=Y.iloc[:1], x=X, parcellation=None, colocalization_method="pearson",
            plot=False, verbose=False,
            permute_kwargs={"maps_method": "pasta", "maps_options": {"coords": coords}})
    assert "null colocalizations" not in caplog.text  # normalization skipped, no error
    p = nsp.get_p_values()
    ref = pasta.pasta_bilateral(_f32(X)[2], _f32(Y)[0], lh, coords).pef
    assert p.iloc[0, 2] == pytest.approx(ref, rel=1e-5)
    p_fdr = nsp.get_p_values(mc_method="fdrbh")
    assert (p_fdr.values >= p.values - 1e-7).all()


def test_group_colocalization_workflow_raises(data):
    from nispace import workflows
    X, _, coords, _ = data
    Y = pd.DataFrame(np.random.default_rng(3).normal(size=(12, X.shape[1])), columns=X.columns)
    design = pd.DataFrame({"groups": ["a"] * 6 + ["b"] * 6})
    with pytest.raises(ValueError, match="what='maps'"):
        workflows.group_colocalization(
            y=Y, design=design, x=X, parcellation=None, plot=False, verbose=False,
            n_perm=20,
            permute_kwargs={"maps_method": "pasta", "maps_options": {"coords": coords}})


# --- no null distribution: normalization, z plots, z sorting ---

def test_normalize_raises_for_pasta_only(data):
    X, Y, coords, _ = data
    nsp = _nsp(X, Y)
    _pasta_p(nsp, coords)
    with pytest.raises(ValueError, match="no null distribution"):
        nsp.normalize_colocalizations()
    with pytest.raises(ValueError, match="no null distribution"):
        nsp.get_normalized_colocalizations()


def test_normalize_with_moran_skips_pasta(data, caplog):
    import matplotlib
    matplotlib.use("Agg")
    X, Y, coords, _ = data
    nsp = _nsp(X, Y.iloc[:1])
    dist = np.sqrt(((coords[:, None] - coords[None]) ** 2).sum(-1))
    nsp.permute("maps", maps_method="moran", n_perm=50, dist_mat=dist)
    _pasta_p(nsp, coords)
    with caplog.at_level(logging.INFO):
        nsp.normalize_colocalizations(verbose=True)
    assert "Skipping 1 PaSTA" in caplog.text
    assert nsp.get_normalized_colocalizations(maps_method="moran").shape == (1, 3)
    with pytest.raises(ValueError, match="no null distribution"):
        nsp.get_normalized_colocalizations(maps_method="pasta")
    # plots: z values and z sorting need nulls; plain plots work without null panels
    with pytest.raises(ValueError, match="no null distribution"):
        nsp.plot(permute_what="xmaps", maps_method="pasta", values="z", show=False)
    with pytest.raises(ValueError, match="no null distribution"):
        nsp.plot(permute_what="xmaps", maps_method="pasta", sort_by="abs_z", show=False)
    nsp.plot(permute_what="xmaps", maps_method="pasta", sort_by="p", show=False)
    nsp.plot(permute_what="xmaps", maps_method="moran", values="z", show=False)


@pytest.mark.parametrize("relabel", ["plain", "one_unlabelled"])
def test_custom_parcellation_uses_parcellation_hemispheres(fake_parc_data, fake_maps, relabel):
    """Hemispheres from Parcellation.get_parcel_hemi(): label prefixes, else the image's
    majority side. Unlabelled parcels are kept (on their majority side), not left out."""
    from nispace.core.parcellation import Parcellation
    img, labels, grid = fake_parc_data
    if relabel == "plain":
        lab = [f"region{i}" for i in range(len(labels))]
    else:
        lab = list(labels)
        lab[0] = "vermis"
    parc = Parcellation.from_path(img, space="MNI152NLin6Asym", labels=lab,
                                  dist_mat=grid["dist_mat"], symmetric=True, name="custom",
                                  verbose=False)
    nsp = NiSpace(x=fake_maps(2, seed=0), y=fake_maps(1, seed=3), parcellation=parc,
                  verbose=False, n_proc=1).fit()
    nsp.colocalize("pearson")
    nsp.permute("maps", maps_method="pasta")
    p = nsp.get_p_values(maps_method="pasta")
    hemi = parc.get_parcel_hemi()
    assert all(h in ("L", "R") for h in hemi) and (hemi == "L").sum() == 12
    lh = hemi == "L"
    X, Y = _f32(nsp.get_x()), _f32(nsp.get_y())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        fit = pasta.pasta_bilateral(X[0], Y[0], lh, parc.get_centroids())
    if fit.run_status:
        assert p.iloc[0, 0] == pytest.approx(fit.pef, rel=1e-5)
    else:
        assert np.isnan(p.iloc[0, 0])


def test_log_header_says_parametric(data, caplog):
    X, Y, coords, _ = data
    nsp = _nsp(X, Y)
    with caplog.at_level(logging.INFO):
        nsp.permute("maps", maps_method="pasta", maps_options={"coords": coords}, verbose=True)
    assert "Estimate parametric p values (PaSTA)" in caplog.text
    assert "non-parametric" not in caplog.text
