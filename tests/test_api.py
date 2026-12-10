"""Tests for the NiSpace class in api.py itself -- the end-to-end user-facing
surface, not the lower-level machinery already covered elsewhere
(core/permute.py's null-map cache/dispatch -> test_permute.py, colocalize()
rank-leak regressions -> test_colocalize.py).

Covers: colocalize()/get_x()/get_y()/get_z() basics and error paths,
permute() end-to-end for what="maps" (random null, no parcellation needed)
and what="groups", get_p_values()/get_colocalizations() retrieval semantics
(force_dict, stats filtering), correct_p() routing across mc_method families
(meff, fdr_bh/statsmodels passthrough, maxT/step_maxT/minP/step_minP incl. the
pooled_p and scale-heterogeneity paths), normalize_colocalizations()/
get_normalized_colocalizations(), and copy()/to_pickle()/from_pickle()
round-trips.
"""

import logging

import numpy as np
import pandas as pd
import pytest

from scipy.stats import spearmanr

from nispace import NiSpace


# ── get_x / get_y / get_z ────────────────────────────────────────────────────

def test_get_x_returns_raw_data_by_default(synthetic_nispace):
    nsp = synthetic_nispace
    x = nsp.get_x(verbose=False)
    pd.testing.assert_frame_equal(x, nsp._X)


def test_get_x_copy_true_is_independent_of_internal_state(synthetic_nispace):
    nsp = synthetic_nispace
    x = nsp.get_x(verbose=False, copy=True)
    x.iloc[0, 0] = 999.0
    assert nsp._X.iloc[0, 0] != 999.0


def test_get_x_copy_false_is_live_reference(synthetic_nispace):
    nsp = synthetic_nispace
    x = nsp.get_x(verbose=False, copy=False)
    assert x is nsp._X


def test_get_x_unknown_reduction_raises_keyerror(synthetic_nispace):
    nsp = synthetic_nispace
    with pytest.raises(KeyError):
        nsp.get_x(X_reduction="not_a_real_reduction", verbose=False)


def test_get_x_maps_filter_restricts_rows(synthetic_nispace):
    nsp = synthetic_nispace
    x = nsp.get_x(maps="x0", verbose=False)
    assert list(x.index) == ["x0"]


def test_get_x_maps_filter_no_match_raises(synthetic_nispace):
    nsp = synthetic_nispace
    with pytest.raises(ValueError):
        nsp.get_x(maps="no_such_map", verbose=False)


def test_get_x_squeeze_returns_series_for_single_map(synthetic_nispace):
    nsp = synthetic_nispace
    x = nsp.get_x(maps="x0", squeeze=True, verbose=False)
    assert isinstance(x, pd.Series)


def test_get_y_unknown_transform_raises_keyerror(synthetic_nispace):
    nsp = synthetic_nispace
    with pytest.raises(KeyError):
        nsp.get_y(Y_transform="not_a_real_transform", verbose=False)


def test_get_z_raises_when_no_z_data(synthetic_nispace):
    nsp = synthetic_nispace
    with pytest.raises(ValueError):
        nsp.get_z(verbose=False)


# ── colocalize() / get_colocalizations() ─────────────────────────────────────

@pytest.mark.parametrize("synthetic_nispace", [False, True], indirect=True)
@pytest.mark.parametrize("method", ["pearson", "spearman"])
def test_colocalize_matches_direct_correlation(synthetic_nispace, method):
    from scipy.stats import pearsonr, spearmanr
    nsp = synthetic_nispace
    # r_to_z=False: colocalize()'s "pearson" defaults to Fisher-z transforming
    # the correlation (r_to_z=True), so disable it here for a direct, untransformed
    # comparison against scipy on each pair's complete parcels (NaN variant: the
    # X and Y maps have different NaN patterns)
    nsp.colocalize(method=method, r_to_z=False, verbose=False)
    coloc = nsp.get_colocalizations(verbose=False)

    X = np.array(nsp.get_x(verbose=False))
    Y = np.array(nsp.get_y(verbose=False))
    ref = pearsonr if method == "pearson" else spearmanr

    def _ref(x, y):
        m = ~np.isnan(x) & ~np.isnan(y)
        return ref(x[m], y[m])[0]

    expected = np.array([[_ref(x_row, y_row) for x_row in X] for y_row in Y])
    np.testing.assert_allclose(coloc.to_numpy(), expected, atol=1e-5)


def test_get_colocalizations_force_dict_wraps_single_stat(synthetic_nispace):
    nsp = synthetic_nispace
    nsp.colocalize(method="pearson", verbose=False)
    plain = nsp.get_colocalizations(verbose=False)
    forced = nsp.get_colocalizations(force_dict=True, verbose=False)
    assert isinstance(plain, pd.DataFrame)
    assert isinstance(forced, dict)
    pd.testing.assert_frame_equal(forced["rho"], plain)


def test_get_colocalizations_unknown_method_raises_keyerror(synthetic_nispace):
    nsp = synthetic_nispace
    with pytest.raises(KeyError):
        nsp.get_colocalizations(method="spearman", verbose=False)


# ── colocalize(): XSEA xsea_aggregation_method=None auto-selection + warning ─

@pytest.fixture
def nsp_xsea_weighted(rng):
    """X with 'set'/'gene'/'weight' MultiIndex levels, single Y map -- for
    xsea_aggregation_method=None auto-selection / weight-usage warning tests."""
    n_parcels = 20
    idx = pd.MultiIndex.from_tuples(
        [("setA", "g0", 1.0), ("setA", "g1", 3.0), ("setB", "g2", 1.0), ("setB", "g3", 2.0)],
        names=["set", "gene", "weight"],
    )
    X = rng.normal(size=(4, n_parcels))
    parcel_labels = [f"parcel{i}" for i in range(n_parcels)]
    x_df = pd.DataFrame(X, index=idx, columns=parcel_labels)
    y = X[0] + rng.normal(scale=0.2, size=n_parcels)
    y_df = pd.DataFrame(y[None, :], index=["y0"], columns=parcel_labels)
    nsp = NiSpace(x=x_df, y=y_df, parcellation=None, standardize=False,
                  n_proc=1, verbose=False)
    nsp.fit()
    return nsp


@pytest.fixture
def nsp_xsea_unweighted(rng):
    """X with a 'set'/'gene' MultiIndex (no 'weight' level)."""
    n_parcels = 20
    idx = pd.MultiIndex.from_tuples(
        [("setA", "g0"), ("setA", "g1"), ("setB", "g2"), ("setB", "g3")],
        names=["set", "gene"],
    )
    X = rng.normal(size=(4, n_parcels))
    parcel_labels = [f"parcel{i}" for i in range(n_parcels)]
    x_df = pd.DataFrame(X, index=idx, columns=parcel_labels)
    y = X[0] + rng.normal(scale=0.2, size=n_parcels)
    y_df = pd.DataFrame(y[None, :], index=["y0"], columns=parcel_labels)
    nsp = NiSpace(x=x_df, y=y_df, parcellation=None, standardize=False,
                  n_proc=1, verbose=False)
    nsp.fit()
    return nsp


def test_colocalize_xsea_default_mean_warns_when_weight_unused(nsp_xsea_weighted, caplog):
    nsp = nsp_xsea_weighted
    with caplog.at_level("WARNING"):
        nsp.colocalize(method="pearson", xsea=True, r_to_z=False, verbose=False)
    assert nsp._xsea_aggregation_method == "mean"
    assert any("does not use it" in r.message for r in caplog.records)


def test_colocalize_xsea_none_autoselects_weightedmean(nsp_xsea_weighted, caplog):
    nsp = nsp_xsea_weighted
    with caplog.at_level("INFO"):
        nsp.colocalize(method="pearson", xsea=True, xsea_aggregation_method=None,
                        r_to_z=False, verbose=True)
    assert nsp._xsea_aggregation_method == "weightedmean"
    assert any("auto-selecting" in r.message for r in caplog.records)
    assert not any("does not use it" in r.message for r in caplog.records)


def test_colocalize_xsea_none_autoselects_mean_when_no_weight(nsp_xsea_unweighted, caplog):
    nsp = nsp_xsea_unweighted
    with caplog.at_level("INFO"):
        nsp.colocalize(method="pearson", xsea=True, xsea_aggregation_method=None,
                        r_to_z=False, verbose=True)
    assert nsp._xsea_aggregation_method == "mean"
    assert any("auto-selecting" in r.message for r in caplog.records)
    assert not any("does not use it" in r.message for r in caplog.records)


def test_colocalize_xsea_explicit_weighted_without_weight_raises(nsp_xsea_unweighted):
    """Used to warn and aggregate unweighted."""
    with pytest.raises(ValueError, match="'weight'"):
        nsp_xsea_unweighted.colocalize(method="pearson", xsea=True,
                                       xsea_aggregation_method="weightedmean", verbose=False)


def test_colocalize_xsea_explicit_weighted_with_weight_present_no_warning(
    nsp_xsea_weighted, caplog
):
    nsp = nsp_xsea_weighted
    with caplog.at_level("WARNING"):
        nsp.colocalize(method="pearson", xsea=True, xsea_aggregation_method="weightedmean",
                        r_to_z=False, verbose=False)
    assert nsp._xsea_aggregation_method == "weightedmean"
    assert not any("does not use it" in r.message for r in caplog.records)


# ── get_p_values()/get_normalized_colocalizations() before any permute() ────
# Regression tests for the `_last_settings["perm"]` landmine: before "perm" was
# added as a default key, calling these with no permutation ever run raised a
# bare, uninformative Exception from NiSpace._get_last() ("Last setting for
# 'perm' not found. Available: [...]") instead of a specific, catchable one.

def test_get_p_values_before_any_permute_raises_valueerror(synthetic_nispace):
    nsp = synthetic_nispace
    nsp.colocalize(method="pearson", verbose=False)
    with pytest.raises(ValueError, match="perm"):
        nsp.get_p_values(verbose=False)


def test_get_normalized_colocalizations_before_any_permute_raises_valueerror(synthetic_nispace):
    nsp = synthetic_nispace
    nsp.colocalize(method="pearson", verbose=False)
    with pytest.raises(ValueError, match="perm"):
        nsp.get_normalized_colocalizations(verbose=False)


def test_get_p_values_explicit_permute_what_before_permute_raises_keyerror(synthetic_nispace):
    """Distinct from the bare-call case above: with a concrete permute_what,
    _check_permute()'s own clean KeyError path fires (the bare-None case fails
    earlier, inside _get_df_string, with a generic ValueError instead)."""
    nsp = synthetic_nispace
    nsp.colocalize(method="pearson", verbose=False)
    with pytest.raises(KeyError, match="Did you run NiSpace.permute"):
        nsp.get_p_values(permute_what="xmaps", verbose=False)


# ── permute(): what="maps" (distance-matrix-free "random" null) ─────────────

@pytest.fixture
def permuted_maps_nispace(synthetic_nispace):
    """synthetic_nispace with colocalize(pearson) + permute(what="maps",
    maps_method="random") already run -- "random" is the one null method that
    needs neither a parcellation nor a distance matrix (see
    nispace.nulls._DISTMAT_FREE_METHODS), so this stays fully synthetic."""
    nsp = synthetic_nispace
    nsp.colocalize(method="pearson", verbose=False)
    nsp.permute(what="maps", maps_method="random", n_perm=200, seed=1, verbose=False)
    return nsp


def test_permute_maps_random_returns_p_values_in_unit_interval(permuted_maps_nispace):
    p = permuted_maps_nispace.get_p_values(verbose=False)
    assert ((p.to_numpy() >= 0) & (p.to_numpy() <= 1)).all()


def test_permute_maps_stores_retrievable_null_colocs(permuted_maps_nispace):
    nsp = permuted_maps_nispace
    assert len(nsp._nulls["_colocs"]) > 0


# ── generic permute_what="maps" -> stored "xmaps"/"ymaps"/"xymaps" ──────────

def test_get_p_values_generic_maps_resolves_to_stored_side(permuted_maps_nispace):
    nsp = permuted_maps_nispace
    pd.testing.assert_frame_equal(nsp.get_p_values(permute_what="maps", verbose=False),
                                  nsp.get_p_values(permute_what="xmaps", verbose=False))
    pd.testing.assert_frame_equal(nsp.get_p_values(permute_what="MAPS", verbose=False),
                                  nsp.get_p_values(permute_what="xmaps", verbose=False))


def _custom_y_nulls(nsp, n):
    rng = np.random.default_rng(0)
    return {lbl: rng.normal(size=(n, nsp._Y.shape[1])) for lbl in nsp._Y.index}


def _n_null_colocs(nsp):
    _, nulls = nsp.get_colocalizations(return_nulls=True, nulls_permute_what="ymaps", verbose=False)
    return next(iter(nulls.values())).shape[1]   # {x_label: (stat, n_perm)}


def test_permute_n_perm_inherited_from_provided_nulls(synthetic_nispace):
    nsp = synthetic_nispace
    nsp.colocalize(method="pearson", verbose=False)
    nsp.permute(what="maps", maps_which="Y", maps_nulls=_custom_y_nulls(nsp, 37),
                seed=1, verbose=False)
    assert _n_null_colocs(nsp) == 37


def test_permute_explicit_smaller_n_perm_uses_first_provided_nulls(synthetic_nispace):
    nsp = synthetic_nispace
    nsp.colocalize(method="pearson", verbose=False)
    nsp.permute(what="maps", maps_which="Y", maps_nulls=_custom_y_nulls(nsp, 37),
                n_perm=20, seed=1, verbose=False)
    assert _n_null_colocs(nsp) == 20


def test_permute_explicit_larger_n_perm_than_provided_nulls_raises(synthetic_nispace):
    nsp = synthetic_nispace
    nsp.colocalize(method="pearson", verbose=False)
    with pytest.raises(ValueError, match="37 permutations"):
        nsp.permute(what="maps", maps_which="Y", maps_nulls=_custom_y_nulls(nsp, 37),
                    n_perm=100, seed=1, verbose=False)


def test_get_colocalizations_generic_maps_nulls(permuted_maps_nispace):
    nsp = permuted_maps_nispace
    _, nulls = nsp.get_colocalizations(return_nulls=True, nulls_permute_what="maps", verbose=False)
    _, nulls_x = nsp.get_colocalizations(return_nulls=True, nulls_permute_what="xmaps", verbose=False)
    assert nulls.keys() == nulls_x.keys()
    for stat in nulls:
        pd.testing.assert_frame_equal(nulls[stat], nulls_x[stat])


def test_get_normalized_colocalizations_generic_maps(permuted_maps_nispace):
    nsp = permuted_maps_nispace
    nsp.normalize_colocalizations(verbose=False)
    pd.testing.assert_frame_equal(nsp.get_normalized_colocalizations(perm="maps", verbose=False),
                                  nsp.get_normalized_colocalizations(perm="xmaps", verbose=False))


def test_plot_generic_maps(permuted_maps_nispace):
    import matplotlib.pyplot as plt
    permuted_maps_nispace.plot(permute_what="maps", show=False, verbose=False)
    plt.close("all")


def test_get_p_values_generic_maps_ambiguous_raises(permuted_maps_nispace):
    nsp = permuted_maps_nispace
    nsp.permute(what="maps", maps_which="Y", maps_method="random", n_perm=200, seed=1,
                verbose=False)
    with pytest.raises(ValueError, match="ambiguous"):
        nsp.get_p_values(permute_what="maps", verbose=False)
    # explicit sides still work, and the default (last run) is unaffected
    nsp.get_p_values(permute_what="xmaps", verbose=False)
    pd.testing.assert_frame_equal(nsp.get_p_values(verbose=False),
                                  nsp.get_p_values(permute_what="ymaps", verbose=False))


def test_get_p_values_generic_maps_before_permute_raises_keyerror(synthetic_nispace):
    nsp = synthetic_nispace
    nsp.colocalize(method="pearson", verbose=False)
    with pytest.raises(KeyError, match="Did you run NiSpace.permute"):
        nsp.get_p_values(permute_what="maps", verbose=False)


def _make_multi_y_nsp(rng, n_parcels=25, n_x=1, n_y=8):
    labels = [f"p{i}" for i in range(n_parcels)]
    X = rng.normal(size=(n_x, n_parcels))
    signal = rng.normal(size=n_x) @ X
    Y = signal[np.newaxis, :] * 0.5 + rng.normal(scale=1.0, size=(n_y, n_parcels))
    x_df = pd.DataFrame(X, index=[f"x{i}" for i in range(n_x)], columns=labels)
    y_df = pd.DataFrame(Y, index=[f"y{i}" for i in range(n_y)], columns=labels)
    nsp = NiSpace(x=x_df, y=y_df, z=None, parcellation=None, standardize=False,
                 n_proc=1, verbose=False)
    nsp.fit()
    return nsp


def test_permute_pooled_p_never_averages_raw_rho():
    """pooled_p="mean"/"median" must pool "rho" on the Fisher-z scale regardless of
    colocalize()'s own r_to_z -- forced, not a free choice (see docstring). Ground
    truth: identical X/Y/seed with r_to_z=False vs r_to_z=True (default) must give
    IDENTICAL pooled p-values, since forcing Fisher-z before pooling makes both cases
    operate on the same numbers internally regardless of what colocalize() stored."""
    nsp_raw = _make_multi_y_nsp(np.random.default_rng(42))
    nsp_raw.colocalize(method="pearson", r_to_z=False, verbose=False)
    nsp_raw.permute(what="maps", maps_method="random", n_perm=300, seed=7,
            pooled_p="mean", verbose=False)
    p_raw = nsp_raw.get_p_values(verbose=False)

    nsp_z = _make_multi_y_nsp(np.random.default_rng(42))
    nsp_z.colocalize(method="pearson", verbose=False)  # r_to_z=True default
    nsp_z.permute(what="maps", maps_method="random", n_perm=300, seed=7,
            pooled_p="mean", verbose=False)
    p_z = nsp_z.get_p_values(verbose=False)

    # same underlying data/seed, only colocalize()'s r_to_z differs -- pooled p must
    # be identical, since pooling is now forced onto the Fisher-z scale either way
    np.testing.assert_allclose(p_raw.to_numpy(), p_z.to_numpy())

    # and a sanity check that this isn't a trivial pass: for this data, naive raw
    # averaging of the stored (raw, r_to_z=False) rho actually differs from the
    # correct Fisher-z average -- i.e. the fix has real, measurable effect here
    rho_raw = nsp_raw.get_colocalizations(verbose=False).to_numpy()
    naive_raw_pool = np.nanmean(rho_raw, axis=0)
    correct_z_pool = np.tanh(np.nanmean(np.arctanh(rho_raw), axis=0))
    assert not np.allclose(naive_raw_pool, correct_z_pool, atol=1e-4)


def _make_matched_pairs_nsp(rng, n_pairs=8, n_parcels=20):
    X = rng.normal(size=(n_pairs, n_parcels))
    Y = 0.6 * X + rng.normal(scale=0.5, size=(n_pairs, n_parcels))
    parcel_labels = [f"parcel{i}" for i in range(n_parcels)]
    pair_labels = [f"p{i}" for i in range(n_pairs)]
    x_df = pd.DataFrame(X, index=pair_labels, columns=parcel_labels)
    y_df = pd.DataFrame(Y, index=pair_labels, columns=parcel_labels)
    nsp = NiSpace(x=x_df, y=y_df, parcellation=None, standardize=False,
                 n_proc=1, verbose=False)
    nsp.fit()
    return nsp


def test_permute_pairs_pooling_never_averages_raw_rho():
    """what="pairs" (SPICE) pools the N×N matrix diagonal across pairs -- same
    forced-Fisher-z requirement as pooled_p above. Ground truth: r_to_z=False vs
    r_to_z=True (default), same data/seed, must give an identical p-value."""
    nsp_raw = _make_matched_pairs_nsp(np.random.default_rng(3))
    nsp_raw.colocalize(method="pearson", r_to_z=False, verbose=False)
    nsp_raw.permute(what="pairs", n_perm=2000, seed=11, verbose=False)
    p_raw = nsp_raw.get_p_values(permute_what="pairs", verbose=False)

    nsp_z = _make_matched_pairs_nsp(np.random.default_rng(3))
    nsp_z.colocalize(method="pearson", verbose=False)  # r_to_z=True default
    nsp_z.permute(what="pairs", n_perm=2000, seed=11, verbose=False)
    p_z = nsp_z.get_p_values(permute_what="pairs", verbose=False)

    np.testing.assert_allclose(p_raw.to_numpy(), p_z.to_numpy())


def test_permute_without_colocalize_runs_it_automatically(synthetic_nispace):
    """permute() should auto-run colocalize() with a warning if it wasn't
    called yet, rather than raising."""
    nsp = synthetic_nispace
    nsp.permute(what="maps", method="pearson", maps_method="random",
                 n_perm=200, seed=1, verbose=False)
    p = nsp.get_p_values(verbose=False)
    assert p is not None
    assert nsp._check_colocalize("pearson", raise_error=False)


def test_permute_maps_requires_parcellation_or_distmat_free_method(synthetic_nispace):
    """what="maps" with a distance-requiring null method (e.g. "moran") and no
    parcellation/dist_mat/precomputed nulls must raise, not silently proceed."""
    nsp = synthetic_nispace
    nsp.colocalize(method="pearson", verbose=False)
    with pytest.raises(ValueError):
        nsp.permute(what="maps", maps_method="moran", n_perm=50, verbose=False)


def test_permute_invalid_what_type_raises(synthetic_nispace):
    nsp = synthetic_nispace
    nsp.colocalize(method="pearson", verbose=False)
    with pytest.raises(ValueError):
        nsp.permute(what=123, verbose=False)


# ── permute(): what="groups" ─────────────────────────────────────────────────

@pytest.fixture
def grouped_nispace(rng):
    """Independent-groups synthetic setup (2 groups of 8 subjects each, one
    genuinely shifted) so permute(what="groups") + Y_transform="cohen(a,b)"
    has a real, non-degenerate signal to test against."""
    n_x, n_parcels, n_subj = 2, 20, 16
    X = rng.normal(size=(n_x, n_parcels))
    Y = rng.normal(size=(n_subj, n_parcels))
    groups = np.array(["a"] * 8 + ["b"] * 8)
    Y[groups == "b"] += 1.0

    parcel_labels = [f"parcel{i}" for i in range(n_parcels)]
    x_df = pd.DataFrame(X, index=[f"x{i}" for i in range(n_x)], columns=parcel_labels)
    y_df = pd.DataFrame(Y, index=[f"y{i}" for i in range(n_subj)], columns=parcel_labels)

    nsp = NiSpace(x=x_df, y=y_df, z=None, parcellation=None, standardize=False,
                  n_proc=1, verbose=False)
    nsp.fit()
    nsp.colocalize(method="pearson", Y_transform="cohen(a,b)", groups=groups, verbose=False)
    return nsp, groups


def test_permute_groups_returns_p_values_distinct_from_observed_coloc(grouped_nispace):
    nsp, _ = grouped_nispace
    coloc = nsp.get_colocalizations(verbose=False)
    nsp.permute(what="groups", n_perm=200, seed=1, verbose=False)
    p = nsp.get_p_values(verbose=False)
    assert ((p.to_numpy() >= 0) & (p.to_numpy() <= 1)).all()
    assert not np.allclose(coloc.to_numpy(), p.to_numpy())


def test_permute_groups_does_not_resolve_null_method(grouped_nispace, caplog):
    # the map-null default is only resolved (and logged) when maps are permuted
    nsp, _ = grouped_nispace
    with caplog.at_level("INFO"):
        nsp.permute(what="groups", n_perm=50, seed=1, verbose=True)
    assert not any("null method" in r.message for r in caplog.records)
    # a maps permutation still resolves it (no parcellation -> 'moran' default)
    caplog.clear()
    with caplog.at_level("INFO"):
        pos = np.arange(20.0)
        nsp.permute(what="maps", dist_mat=np.abs(np.subtract.outer(pos, pos)), n_perm=20,
                    seed=1, verbose=True)
    assert any("defaulting null method to 'moran'" in r.message for r in caplog.records)


def test_get_p_values_after_groups_then_maps_without_pooled_p(grouped_nispace):
    # permute("groups") forces pooled_p="mean"; an earlier/later unpooled maps result must
    # still be retrievable without passing pooled_p
    nsp, _ = grouped_nispace
    nsp.permute(what="maps", maps_method="random", n_perm=50, seed=1, verbose=False)
    p_maps = nsp.get_p_values(verbose=False)
    nsp.permute(what="groups", n_perm=50, seed=1, verbose=False)
    p_groups = nsp.get_p_values(verbose=False)
    assert nsp._last_settings["pooled_p"] == "mean"
    pd.testing.assert_frame_equal(nsp.get_p_values(permute_what="maps", verbose=False), p_maps)
    pd.testing.assert_frame_equal(nsp.get_p_values(permute_what="xmaps", verbose=False), p_maps)
    pd.testing.assert_frame_equal(nsp.get_p_values(permute_what="groups", verbose=False),
                                  p_groups)
    _, nulls = nsp.get_colocalizations(return_nulls=True, nulls_permute_what="xmaps",
                                       verbose=False)
    assert nulls is not None
    nsp.correct_p(mc_method="fdr_bh", verbose=False)
    nsp.get_p_values(permute_what="xmaps", mc_method="fdr_bh", verbose=False)
    assert "pooled_p" not in nsp._nulls


def test_get_p_values_pooled_p_ambiguous_raises(grouped_nispace):
    nsp, _ = grouped_nispace
    nsp.permute(what="maps", maps_method="random", n_perm=50, seed=1, pooled_p="mean",
                verbose=False)
    nsp.permute(what="maps", maps_method="random", n_perm=50, seed=1, pooled_p="median",
                verbose=False)
    nsp.permute(what="groups", n_perm=50, seed=1, verbose=False)
    # last pooled_p ("mean", from groups) exists for maps too -> taken
    nsp.get_p_values(permute_what="xmaps", verbose=False)
    nsp._last_settings["pooled_p"] = False  # no unpooled maps result: mean and median both exist
    with pytest.raises(ValueError, match="ambiguous"):
        nsp.get_p_values(permute_what="xmaps", verbose=False)
    nsp.get_p_values(permute_what="xmaps", pooled_p="median", verbose=False)


def test_permute_groups_rejects_binary_y(rng):
    n_x, n_parcels, n_subj = 2, 20, 10
    X = rng.normal(size=(n_x, n_parcels))
    Y = rng.normal(size=(n_subj, n_parcels))
    parcel_labels = [f"parcel{i}" for i in range(n_parcels)]
    x_df = pd.DataFrame(X, index=[f"x{i}" for i in range(n_x)], columns=parcel_labels)
    y_df = pd.DataFrame(Y, index=[f"y{i}" for i in range(n_subj)], columns=parcel_labels)

    nsp = NiSpace(x=x_df, y=y_df, z=None, parcellation=None, standardize=False,
                  n_proc=1, verbose=False, binary_y=True)
    nsp.fit()
    nsp.colocalize(method="pearson", verbose=False)
    with pytest.raises(ValueError):
        nsp.permute(what="groups", n_perm=50, verbose=False)


def _golden_groups_nispace(paired):
    rng = np.random.default_rng(0)
    n_x, n_parcels, n_subj = 2, 20, 16
    X = rng.normal(size=(n_x, n_parcels))
    Y = rng.normal(size=(n_subj, n_parcels))
    groups = np.array(["a"] * 8 + ["b"] * 8)
    Y[groups == "b"] += 1.0
    subjects = np.r_[np.arange(8), np.arange(8)].astype(str) if paired else None
    cols = [f"parcel{i}" for i in range(n_parcels)]
    x_df = pd.DataFrame(X, index=[f"x{i}" for i in range(n_x)], columns=cols)
    y_df = pd.DataFrame(Y, index=[f"y{i}" for i in range(n_subj)], columns=cols)
    nsp = NiSpace(x=x_df, y=y_df, z=None, parcellation=None, standardize=False,
                  n_proc=1, verbose=False)
    nsp.fit()
    nsp.colocalize(method="pearson", Y_transform="pairedcohen(b,a)" if paired else "cohen(b,a)",
                   groups=groups, subjects=subjects, verbose=False)
    return nsp


@pytest.mark.parametrize("paired, p_expected, cube_sum", [
    (False, [0.6666666865348816, 0.5490196347236633], 56.02353258442599),
    (True, [0.5882353186607361, 0.9019607901573181], -25.954174087848514),
])
def test_permute_groups_unchanged_without_covariates(paired, p_expected, cube_sum):
    # golden values from the label-shuffle implementation before group nulls moved to
    # core/group_nulls.py (2026-11-02): without covariates, results must not change
    nsp = _golden_groups_nispace(paired)
    nsp.permute(what="groups", n_perm=50, seed=1, verbose=False)
    p = nsp.get_p_values(verbose=False)
    np.testing.assert_allclose(p.to_numpy().ravel(), p_expected, rtol=1e-6)
    cube = nsp._nulls["groups_null"].data
    assert float(cube.astype(np.float64).sum()) == pytest.approx(cube_sum, rel=1e-6)
    assert nsp._nulls["groups_null_info"]["scheme"] == "labels"


def test_permute_groups_uses_groups_of_its_own_transform(rng):
    nsp, groups = _grouped_nispace_data(rng)
    other = np.array(["a", "b"] * 8)
    nsp.transform_y("cohen(a,b)", groups=groups, verbose=False)
    nsp.transform_y("hedges(a,b)", groups=other, verbose=False)      # last-stored groups
    nsp.colocalize(method="pearson", Y_transform="cohen(a,b)", verbose=False)
    nsp.permute(what="groups", Y_transform="cohen(a,b)", n_perm=20, verbose=False)
    from nispace.core.group_nulls import _hash_arrays

    def design_hash(transform):
        d = nsp._get_transform_design(transform)
        return _hash_arrays(d["groups_no_nan"], d["groups_nan_idc"], d["subjects_no_nan"])

    assert (nsp._get_transform_design("cohen(a,b)")["groups_no_nan"] == (groups == "b")).all()
    assert nsp._nulls["groups_null_info"]["design"] == design_hash("cohen(a,b)")
    assert design_hash("cohen(a,b)") != design_hash("hedges(a,b)")


def test_permute_groups_paired_without_subjects(rng):
    # transform_y assumes matching subject order when subjects are missing; permute() needs
    # that order too (it used to raise "Paired permutation requires argument 'subjects'")
    nsp, groups = _grouped_nispace_data(rng)
    nsp.colocalize(method="pearson", Y_transform="pairedcohen(b,a)", groups=groups,
                   verbose=False)
    nsp.permute(what="groups", n_perm=20, verbose=False)
    p = nsp.get_p_values(verbose=False)
    assert np.isfinite(p.to_numpy()).all()
    assert nsp._nulls["groups_null_info"]["dependent"] is True


def test_permute_groups_dependent_and_deprecated_paired_alias(rng, caplog):
    """#89: groups_dependent replaces groups_paired; the old name still works with a warning."""
    import logging
    nsp, groups = _grouped_nispace_data(rng)
    nsp.colocalize(method="pearson", Y_transform="pairedcohen(b,a)", groups=groups,
                   verbose=False)
    nsp.permute(what="groups", n_perm=10, groups_dependent=True, seed=1, verbose=False)
    p_new = nsp.get_p_values(verbose=False)
    with caplog.at_level(logging.WARNING, logger="nispace"):
        nsp.permute(what="groups", n_perm=10, groups_paired=True, seed=1, verbose=False)
    assert "renamed to 'groups_dependent'" in caplog.text and "removed in NiSpace 0.2.0" in caplog.text
    pd.testing.assert_frame_equal(nsp.get_p_values(verbose=False), p_new)
    with pytest.raises(TypeError, match="not both"):
        nsp.permute(what="groups", n_perm=10, groups_paired=True, groups_dependent=True,
                    verbose=False)
    with pytest.raises(TypeError, match="groups_pared"):
        nsp.permute(what="groups", n_perm=10, groups_pared=True, verbose=False)
    with pytest.raises(ValueError, match="'groups_dependent' must be"):
        nsp.permute(what="groups", n_perm=10, groups_dependent="yes", verbose=False)


def test_permute_groups_function_paired_alias(caplog):
    import logging
    from nispace.stats.misc import permute_groups
    groups, subjects = np.repeat([0, 1], 5), np.tile(np.arange(5), 2)
    new = permute_groups(groups, dependent=True, subjects=subjects, n_perm=3, seed=0)
    with caplog.at_level(logging.WARNING, logger="nispace"):
        old = permute_groups(groups, paired=True, subjects=subjects, n_perm=3, seed=0)
    assert "renamed to 'dependent'" in caplog.text
    assert all(np.array_equal(a, b) for a, b in zip(new, old))
    with pytest.raises(TypeError, match="not both"):
        permute_groups(groups, paired=True, dependent=False, subjects=subjects)


def test_permute_groups_raises_if_y_changed_after_transform(rng):
    nsp, groups = _grouped_nispace_data(rng)
    nsp.colocalize(method="pearson", Y_transform="cohen(a,b)", groups=groups, verbose=False)
    nsp.clean_y("between", covariates_between=pd.DataFrame({"age": np.arange(16.0)}))
    with pytest.raises(ValueError, match="Y changed after transform_y"):
        nsp.permute(what="groups", n_perm=20, verbose=False)


def _grouped_nispace_data(rng):
    n_x, n_parcels, n_subj = 2, 20, 16
    cols = [f"parcel{i}" for i in range(n_parcels)]
    x_df = pd.DataFrame(rng.normal(size=(n_x, n_parcels)), columns=cols)
    y_df = pd.DataFrame(rng.normal(size=(n_subj, n_parcels)), columns=cols)
    nsp = NiSpace(x=x_df, y=y_df, z=None, parcellation=None, standardize=False,
                  n_proc=1, verbose=False)
    nsp.fit()
    return nsp, np.array(["a"] * 8 + ["b"] * 8)


# ── correct_p() ───────────────────────────────────────────────────────────────

def test_correct_p_fdr_bh_matches_statsmodels(permuted_maps_nispace):
    sm_multitest = pytest.importorskip("statsmodels.stats.multitest")
    nsp = permuted_maps_nispace
    p_raw = nsp.get_p_values(verbose=False)
    nsp.correct_p(mc_method="fdr_bh", verbose=False)
    p_corr = nsp.get_corrected_p_values(verbose=False)

    _, expected, _, _ = sm_multitest.multipletests(
        p_raw.to_numpy().ravel(), alpha=0.05, method="fdr_bh"
    )
    np.testing.assert_allclose(p_corr.to_numpy().ravel(), expected, atol=1e-8)


def test_correct_p_meff_is_at_least_as_conservative_as_uncorrected(permuted_maps_nispace):
    nsp = permuted_maps_nispace
    p_raw = nsp.get_p_values(verbose=False)
    nsp.correct_p(mc_method="meff", verbose=False)
    p_corr = nsp.get_corrected_p_values(verbose=False)
    assert (p_corr.to_numpy() >= p_raw.to_numpy() - 1e-8).all()


_FAMILYWISE_MC = ["maxT", "step_maxT", "minP", "step_minP", "kminP"]


@pytest.mark.parametrize("mc_method", _FAMILYWISE_MC)
def test_correct_p_familywise_requires_stored_nulls(permuted_maps_nispace, mc_method):
    """maxT/step_maxT/minP/step_minP/kminP need the full null distribution --
    to_pickle(save_nulls=False) drops it, and correct_p() on the reloaded object
    must raise a clear KeyError rather than silently using something else."""
    nsp = permuted_maps_nispace
    nsp.correct_p(mc_method=mc_method, verbose=False)  # works while nulls are present
    from nispace.core.permute import _get_correct_mc_method
    mc_key = _get_correct_mc_method(mc_method).replace("_", "").lower()
    assert nsp._check_permute("pearson", "xmaps", mc_method=mc_key, raise_error=False)

    import tempfile, os
    f = tempfile.mktemp(suffix=".pkl")
    try:
        nsp.to_pickle(f, save_nulls=False, verbose=False)
        nsp_reloaded = NiSpace.from_pickle(f, verbose=False)
        with pytest.raises(KeyError):
            nsp_reloaded.correct_p(mc_method=mc_method, verbose=False)
    finally:
        if os.path.exists(f):
            os.remove(f)


@pytest.mark.parametrize("mc_method", _FAMILYWISE_MC)
def test_correct_p_familywise_at_least_as_conservative_as_uncorrected(permuted_maps_nispace,
                                                                       mc_method):
    nsp = permuted_maps_nispace
    p_raw = nsp.get_p_values(verbose=False)
    nsp.correct_p(mc_method=mc_method, verbose=False)
    p_corr = nsp.get_corrected_p_values(verbose=False)
    assert p_corr.shape == p_raw.shape
    assert (p_corr.index == p_raw.index).all() and (p_corr.columns == p_raw.columns).all()
    assert (p_corr.to_numpy() >= p_raw.to_numpy() - 1e-8).all()


@pytest.mark.parametrize("mc_method", ["minP", "step_minP"])
def test_correct_p_minp_mc_dimension_x_raises(permuted_maps_nispace, mc_method):
    with pytest.raises(ValueError, match="not supported"):
        permuted_maps_nispace.correct_p(mc_method=mc_method, mc_dimension="x", verbose=False)


@pytest.mark.parametrize("mc_method", _FAMILYWISE_MC)
def test_correct_p_familywise_pooled_p_uses_pooled_observed(mc_method):
    """With several Y rows, pooled_p="mean" tests the mean colocalization: the stored
    uncorrected p (and the null) is one "mean" row. The family-wise correction must
    compare the POOLED observed statistic to that null -- it used to compare every
    unpooled Y row to it and return an (n_Y, n_X) array under the pooled key.
    Pooling must also happen on the Fisher-z scale, so colocalize()'s r_to_z must not
    change the corrected p (same ground truth as
    test_permute_pooled_p_never_averages_raw_rho)."""
    p_corr = {}
    for r_to_z in (True, False):
        nsp = _make_multi_y_nsp(np.random.default_rng(42), n_x=4, n_y=6)
        nsp.colocalize(method="pearson", r_to_z=r_to_z, verbose=False)
        nsp.permute(what="maps", maps_method="random", n_perm=300, seed=7,
            pooled_p="mean", verbose=False)
        p_raw = nsp.get_p_values(verbose=False)
        nsp.correct_p(mc_method=mc_method, verbose=False)
        p_corr[r_to_z] = nsp.get_p_values(mc_method=mc_method, verbose=False)
        assert p_corr[r_to_z].shape == p_raw.shape == (1, 4)
        assert list(p_corr[r_to_z].index) == ["mean"]
        assert (p_corr[r_to_z].to_numpy() >= p_raw.to_numpy() - 1e-8).all()
    np.testing.assert_allclose(p_corr[True].to_numpy(), p_corr[False].to_numpy())


@pytest.fixture
def nsp_xsea_unequal_sets(rng):
    """XSEA X with one 2-map and one 50-map set of independent random maps: the
    set-mean null of the small set is ~sqrt(25)=5x wider than the big set's (well
    above the 3x warning threshold)."""
    n_parcels = 30
    tuples = [("small", f"g{i}") for i in range(2)] + [("big", f"g{i}") for i in range(2, 52)]
    idx = pd.MultiIndex.from_tuples(tuples, names=["set", "gene"])
    X = rng.normal(size=(len(tuples), n_parcels))
    parcel_labels = [f"parcel{i}" for i in range(n_parcels)]
    x_df = pd.DataFrame(X, index=idx, columns=parcel_labels)
    y_df = pd.DataFrame(rng.normal(size=(1, n_parcels)), index=["y0"], columns=parcel_labels)
    nsp = NiSpace(x=x_df, y=y_df, parcellation=None, standardize=False,
                  n_proc=1, verbose=False)
    nsp.fit()
    nsp.colocalize(method="pearson", xsea=True, xsea_aggregation_method="mean", verbose=False)
    nsp.permute(what="maps", maps_method="random", n_perm=300, seed=3, verbose=False)
    return nsp


def test_correct_p_maxt_warns_on_heterogeneous_xsea_sets(nsp_xsea_unequal_sets, caplog):
    nsp = nsp_xsea_unequal_sets
    with caplog.at_level("WARNING"):
        nsp.correct_p(mc_method="maxT", verbose=False)
    msgs = [r.message for r in caplog.records if "differ in width" in r.message]
    assert msgs and "XSEA" in msgs[0] and "minP" in msgs[0]
    assert "'small'" in msgs[0] and "'big'" in msgs[0]

    caplog.clear()
    with caplog.at_level("WARNING"):
        nsp.correct_p(mc_method="minP", verbose=False)
    assert not any("differ in width" in r.message for r in caplog.records)


def test_correct_p_maxt_no_scale_warning_for_comparable_columns(permuted_maps_nispace, caplog):
    with caplog.at_level("WARNING"):
        permuted_maps_nispace.correct_p(mc_method="maxT", verbose=False)
    assert not any("differ in width" in r.message for r in caplog.records)


def test_correct_p_kminp_names_and_storage(permuted_maps_nispace):
    """kminP carries its n_false in the method string: "kminP" == "kminP(1)", stored
    under the canonical lower-case key; other counts coexist; n_false=0 equals minP."""
    nsp = permuted_maps_nispace
    nsp.correct_p(mc_method="kminP", verbose=False)
    assert any(k.endswith("_mc-kminp(1)") for k in nsp._p_colocs)
    p1 = nsp.get_p_values(mc_method="kminP(1)", verbose=False)
    for alias in ("kminp", "KminP", "kminp( 1 )"):
        pd.testing.assert_frame_equal(nsp.get_p_values(mc_method=alias, verbose=False), p1)
    nsp.correct_p(mc_method="kminP(0)", verbose=False)
    nsp.correct_p(mc_method="minP", verbose=False)
    pd.testing.assert_frame_equal(nsp.get_p_values(mc_method="kminP(0)", verbose=False),
                                  nsp.get_p_values(mc_method="minP", verbose=False))
    # n_false=1 is never more conservative than minP; last stored setting keeps the count
    assert (p1.to_numpy() <= nsp.get_p_values(mc_method="minP", verbose=False).to_numpy()
            + 1e-12).all()
    nsp.correct_p(mc_method="kminP(2)", verbose=False)
    assert nsp._last_settings["mc_method"] == "kminP(2)"
    assert (nsp.get_corrected_p_values(verbose=False).to_numpy() <= p1.to_numpy() + 1e-12).all()


def _meff_nsp(rng, method, with_z):
    """8 skewed, partly Z-driven X maps; one Y; colocalize(method) + random-map permute."""
    n_parcels = 40
    labels = [f"p{i}" for i in range(n_parcels)]
    z = rng.normal(size=n_parcels)
    X = np.exp(rng.normal(size=(8, n_parcels)) + 1.5 * z)  # skewed, all loading on z
    Y = X[0] + rng.normal(size=n_parcels)
    nsp = NiSpace(x=pd.DataFrame(X, index=[f"x{i}" for i in range(8)], columns=labels),
                  y=pd.DataFrame(Y[np.newaxis], index=["y0"], columns=labels),
                  z=pd.DataFrame(z[np.newaxis], index=["z0"], columns=labels) if with_z else None,
                  parcellation=None, standardize=False, n_proc=1, verbose=False)
    nsp.fit()
    nsp.colocalize(method=method, verbose=False)
    nsp.permute(what="maps", maps_method="random", n_perm=100, seed=2, verbose=False)
    return nsp, X, z


@pytest.mark.parametrize("method,with_z", [("pearson", False), ("spearman", False),
                                           ("pearson", True),
                                           ("spearman", True)])
def test_correct_p_meff_uses_maps_as_colocalized(rng, method, with_z):
    """Meff is computed from X as the colocalization saw it: ranked for spearman methods,
    residualized on Z with Z regression (Z ranked too for spearman)."""
    from nispace.stats.coloc import rank2d
    from nispace.stats.misc import compute_meff, residuals_nan
    nsp, X, z = _meff_nsp(rng, method, with_z)
    p_raw = nsp.get_p_values(verbose=False).to_numpy()
    nsp.correct_p(mc_method="meff", verbose=False)
    p_corr = nsp.get_corrected_p_values(verbose=False).to_numpy()

    X_ref = rank2d(X.T).T if "spearman" in method else X
    if with_z:
        z_ref = rank2d(z[:, np.newaxis])[:, 0] if "spearman" in method else z
        X_ref = np.vstack([residuals_nan(x=z_ref, y=row) for row in X_ref])
    meff = compute_meff(X_ref, "galwey")
    np.testing.assert_allclose(p_corr, 1 - (1 - p_raw) ** meff, rtol=1e-5)
    # the maps share z: raw-scale Meff without residualization would be smaller
    if with_z:
        assert meff > compute_meff(X, "galwey")


def test_correct_p_meff_xsea_ranks_before_set_mean(rng):
    """XSEA: maps are ranked (as colocalized) before the per-set mean Meff is taken from."""
    from nispace.stats.coloc import rank2d
    from nispace.stats.misc import compute_meff
    n_parcels = 40
    labels = [f"p{i}" for i in range(n_parcels)]
    sets = np.repeat(["s0", "s1", "s2", "s3"], 3)
    idx = pd.MultiIndex.from_arrays([sets, [f"g{i}" for i in range(12)]], names=["set", "gene"])
    base = rng.normal(size=(4, n_parcels))
    X = np.exp(np.repeat(base, 3, axis=0) + 0.7 * rng.normal(size=(12, n_parcels)))
    Y = X[:3].mean(0) + rng.normal(size=n_parcels)
    nsp = NiSpace(x=pd.DataFrame(X, index=idx, columns=labels),
                  y=pd.DataFrame(Y[np.newaxis], index=["y0"], columns=labels),
                  parcellation=None, standardize=False, n_proc=1, verbose=False)
    nsp.fit()
    nsp.colocalize(method="spearman", xsea=True, xsea_aggregation_method="mean", verbose=False)
    nsp.permute(what="maps", maps_method="random", n_perm=100, seed=1, verbose=False)
    p_raw = nsp.get_p_values(verbose=False).to_numpy()
    nsp.correct_p(mc_method="meff", verbose=False)
    p_corr = nsp.get_corrected_p_values(verbose=False).to_numpy()
    X_rank = rank2d(X.T).T
    meff = compute_meff(np.vstack([X_rank[sets == s].mean(0) for s in ["s0", "s1", "s2", "s3"]]))
    np.testing.assert_allclose(p_corr, 1 - (1 - p_raw) ** meff, rtol=1e-5)
    meff_raw = compute_meff(np.vstack([X[sets == s].mean(0) for s in ["s0", "s1", "s2", "s3"]]))
    assert abs(meff - meff_raw) > 0.05  # the ranking makes a difference here


@pytest.mark.parametrize("method,zy_matched", [("spearman", False), ("pearson", True)])
def test_correct_p_meff_joint_xy_uses_y_as_colocalized(rng, method, zy_matched):
    """Joint X x Y Meff (mc_dimension="array", several Y rows): Y is ranked for spearman,
    and residualized on its matched Z map for zy_matched (X stays untouched then)."""
    from nispace.stats.coloc import rank2d
    from nispace.stats.misc import compute_meff, residuals_nan
    n_parcels, n_y = 40, 4
    labels = [f"p{i}" for i in range(n_parcels)]
    common = rng.normal(size=n_parcels)
    X = np.exp(rng.normal(size=(5, n_parcels)) + common)
    Z = rng.normal(size=(n_y, n_parcels))
    Y = np.exp(rng.normal(size=(n_y, n_parcels)) + common) + 2 * Z
    nsp = NiSpace(x=pd.DataFrame(X, index=[f"x{i}" for i in range(5)], columns=labels),
                  y=pd.DataFrame(Y, index=[f"y{i}" for i in range(n_y)], columns=labels),
                  z=pd.DataFrame(Z, index=[f"z{i}" for i in range(n_y)], columns=labels)
                  if zy_matched else None,
                  parcellation=None, standardize=False, n_proc=1, verbose=False)
    nsp.fit()
    nsp.colocalize(method=method, zy_matched=zy_matched, verbose=False)
    nsp.permute(what="maps", maps_method="random", n_perm=100, seed=1, pooled_p=False,
                verbose=False)
    p_raw = nsp.get_p_values(verbose=False).to_numpy()
    nsp.correct_p(mc_method="meff", mc_dimension="array", verbose=False)
    p_corr = nsp.get_corrected_p_values(verbose=False).to_numpy()
    if method == "spearman":
        X_ref, Y_ref = rank2d(X.T).T, rank2d(Y.T).T
    else:
        X_ref = X
        Y_ref = np.vstack([residuals_nan(x=Z[i], y=Y[i]) for i in range(n_y)])
    meff = compute_meff(X_ref) * compute_meff(Y_ref)
    np.testing.assert_allclose(p_corr, 1 - (1 - p_raw) ** meff, rtol=1e-5)
    assert abs(meff - compute_meff(X) * compute_meff(Y)) > 0.1  # the treatment matters here


@pytest.mark.parametrize("n_perm,warn", [(20, True), (2000, False)])
def test_permute_reports_p_floor(rng, caplog, n_perm, warn):
    """Y is X0 plus a little noise: no random null map is as extreme -> p at the floor 2/(n_perm+1),
    reported as an upper bound; a warning only when the floor is too coarse for the
    family (floor * n_X > 0.05)."""
    labels = [f"p{i}" for i in range(30)]
    X = rng.normal(size=(3, 30))
    nsp = NiSpace(x=pd.DataFrame(X, index=["x0", "x1", "x2"], columns=labels),
                  y=pd.DataFrame(X[:1] + 0.1 * rng.normal(size=(1, 30)), index=["y0"],
                                 columns=labels), parcellation=None,
                  standardize=False, n_proc=1, verbose=False)
    nsp.fit()
    nsp.colocalize(method="pearson", verbose=False)
    with caplog.at_level("INFO"):
        nsp.permute(what="maps", maps_method="random", n_perm=n_perm, seed=0, verbose=True)
    recs = [r for r in caplog.records if "permutation floor" in r.message]
    assert len(recs) == 1 and "1 of 3" in recs[0].message
    assert (recs[0].levelname == "WARNING") == warn
    assert nsp.get_p_values(verbose=False).iloc[0, 0] == pytest.approx(2 / (n_perm + 1))


def test_permute_p_floor_one_tailed(rng, caplog):
    labels = [f"p{i}" for i in range(30)]
    X = rng.normal(size=(3, 30))
    nsp = NiSpace(x=pd.DataFrame(X, index=["x0", "x1", "x2"], columns=labels),
                  y=pd.DataFrame(X[:1] + 0.1 * rng.normal(size=(1, 30)), index=["y0"],
                                 columns=labels), parcellation=None,
                  standardize=False, n_proc=1, verbose=False)
    nsp.fit()
    nsp.colocalize(method="pearson", verbose=False)
    with caplog.at_level("INFO"):
        nsp.permute(what="maps", maps_method="random", n_perm=20, seed=0, p_tails="upper",
                    verbose=True)
    assert nsp.get_p_values(verbose=False).iloc[0, 0] == pytest.approx(1 / 21)
    recs = [r for r in caplog.records if "permutation floor" in r.message]
    assert len(recs) == 1 and "0.048" in recs[0].message and recs[0].levelname == "WARNING"


def test_exact_p_floor_counts_valid_null_values_per_cell(caplog):
    """A cell whose null has NaN draws has a coarser floor 2/(n_valid + 1); it is still
    reported as at the floor."""
    from nispace.core.permute import _get_exact_p_values
    obs = {"rho": np.array([[5.0, 5.0, 0.0]])}
    null_vals = np.linspace(-1, 1, 10)
    nulls = []
    for b in range(10):
        nulls.append({"rho": np.array([[null_vals[b],
                                        np.nan if b < 5 else null_vals[b],
                                        null_vals[b]]])})
    with caplog.at_level("INFO"):
        p, _ = _get_exact_p_values("pearson", obs, nulls, p_tails={"rho": "two"},
                                   verbose=True, dtype=float)
    np.testing.assert_allclose(p["rho"][0, :2], [2 / 11, 2 / 6])
    recs = [r for r in caplog.records if "permutation floor" in r.message]
    assert len(recs) == 1 and "2 of 3" in recs[0].message


def test_correct_p_kminp_xsea(nsp_xsea_unequal_sets):
    nsp = nsp_xsea_unequal_sets
    p_raw = nsp.get_p_values(verbose=False).to_numpy()
    nsp.correct_p(mc_method="minP", verbose=False)
    p_minp = nsp.get_p_values(mc_method="minP", verbose=False).to_numpy()
    nsp.correct_p(mc_method="kminP", verbose=False)
    p_k = nsp.get_p_values(mc_method="kminP", verbose=False).to_numpy()
    # 2 sets: a family with n_false=1 can't make 2 errors -> left uncorrected
    np.testing.assert_allclose(p_k, p_raw, rtol=1e-6)
    assert (p_k <= p_minp + 1e-12).all()


def test_correct_p_store_false_does_not_persist(permuted_maps_nispace):
    nsp = permuted_maps_nispace
    before_keys = set(nsp._p_colocs.keys())
    nsp.correct_p(mc_method="fdr_bh", store=False, verbose=False)
    assert set(nsp._p_colocs.keys()) == before_keys


# ── normalize_colocalizations() ──────────────────────────────────────────────

def test_normalize_colocalizations_requires_permute_first(synthetic_nispace):
    nsp = synthetic_nispace
    nsp.colocalize(method="pearson", verbose=False)
    with pytest.raises(ValueError):
        nsp.normalize_colocalizations(verbose=False)


def test_normalize_colocalizations_matches_manual_robust_zscore(permuted_maps_nispace):
    from nispace.stats.effectsize import zscore_nan
    from nispace.stats.misc import _null_stats_to_array
    nsp = permuted_maps_nispace
    nsp.normalize_colocalizations(z_method="standard", verbose=False)
    z = nsp.get_normalized_colocalizations(verbose=False)

    obs = np.array(nsp.get_colocalizations(verbose=False), dtype=float)
    null_str = list(nsp._nulls["_colocs"].keys())[0]
    null_colocs = nsp._nulls["_colocs"][null_str]
    null_arr = _null_stats_to_array(null_colocs, "rho").astype(float)
    expected = zscore_nan(obs, null_arr)
    np.testing.assert_allclose(np.asarray(z), expected, atol=1e-5)


# ── copy() / to_pickle() / from_pickle() ─────────────────────────────────────

def test_copy_deep_is_independent(synthetic_nispace):
    nsp = synthetic_nispace
    nsp.colocalize(method="pearson", verbose=False)
    nsp_copy = nsp.copy(deep=True, verbose=False)

    nsp_copy._colocs.clear()
    assert len(nsp._colocs) > 0  # original untouched


def test_copy_shallow_shares_mutable_state(synthetic_nispace):
    nsp = synthetic_nispace
    nsp.colocalize(method="pearson", verbose=False)
    nsp_copy = nsp.copy(deep=False, verbose=False)

    nsp_copy._colocs.clear()
    assert len(nsp._colocs) == 0  # shared dict, original affected too


@pytest.mark.parametrize("synthetic_nispace", [False, True], indirect=True)
def test_pickle_roundtrip_preserves_colocalizations(synthetic_nispace, tmp_path):
    nsp = synthetic_nispace
    nsp.colocalize(method="pearson", verbose=False)
    f = tmp_path / "nsp.pkl"

    nsp.to_pickle(str(f), verbose=False)
    nsp_reloaded = NiSpace.from_pickle(str(f), verbose=False)

    pd.testing.assert_frame_equal(
        nsp_reloaded.get_colocalizations(verbose=False),
        nsp.get_colocalizations(verbose=False),
    )


def test_save_load_aliases(synthetic_nispace, tmp_path):
    nsp = synthetic_nispace
    nsp.colocalize(method="pearson", verbose=False)
    f = tmp_path / "nsp.pkl"

    nsp.save(str(f), save_nulls=False, verbose=False)
    nsp_reloaded = NiSpace.load(str(f), verbose=False)

    assert isinstance(nsp_reloaded, NiSpace)
    pd.testing.assert_frame_equal(
        nsp_reloaded.get_colocalizations(verbose=False),
        nsp.get_colocalizations(verbose=False),
    )


def test_pickle_roundtrip_save_nulls_false_drops_nulls(permuted_maps_nispace, tmp_path):
    nsp = permuted_maps_nispace
    f = tmp_path / "nsp_no_nulls.pkl"

    nsp.to_pickle(str(f), save_nulls=False, verbose=False)
    nsp_reloaded = NiSpace.from_pickle(str(f), verbose=False)

    assert nsp_reloaded._nulls["_colocs"] == {}
    # original object (and its in-memory nulls) must be untouched by to_pickle()
    assert len(nsp._nulls["_colocs"]) > 0
    # p-values themselves still round-trip fine (they don't need the nulls)
    pd.testing.assert_frame_equal(
        nsp_reloaded.get_p_values(verbose=False),
        nsp.get_p_values(verbose=False),
    )


@pytest.mark.parametrize("synthetic_nispace", [False, True], indirect=True)
def test_pickle_omits_coloc_closures_and_reload_rebuilds_them(synthetic_nispace, tmp_path):
    """Colocalization closures are dill-pickled by value (raw bytecode), which breaks across
    Python versions (a 3.9 pickle raised NameError: 'zeros' in permute() under 3.11). They
    must not be written; from_pickle() rebuilds them, and permute() gives the same nulls."""
    from nispace.io import from_pickle as raw_from_pickle
    nsp = synthetic_nispace
    nsp.colocalize(method="pearson", verbose=False)
    f = tmp_path / "nsp.pkl"
    nsp.to_pickle(str(f), verbose=False)

    assert raw_from_pickle(str(f), use_dill=True)._colocs_fun == {}
    assert "pearson" in nsp._colocs_fun   # in-memory object untouched

    nsp_reloaded = NiSpace.from_pickle(str(f), verbose=False)
    assert callable(nsp_reloaded._colocs_fun["pearson"])
    for obj in (nsp, nsp_reloaded):
        obj.permute(what="maps", maps_method="random", n_perm=50, seed=3, verbose=False)
    pd.testing.assert_frame_equal(nsp_reloaded.get_p_values(verbose=False),
                                  nsp.get_p_values(verbose=False))


def test_from_pickle_replaces_pickled_closures(synthetic_nispace, tmp_path):
    """Closures found in a pickle are never reused: they are rebuilt from the stored kwargs
    (dill stores them as bytecode, which breaks across Python versions)."""
    from nispace.io import to_pickle as raw_to_pickle
    nsp = synthetic_nispace
    nsp.colocalize(method="pearson", verbose=False)

    def _broken(X, y, weights=None):
        raise NameError("name 'zeros' is not defined")

    nsp._colocs_fun["pearson"] = _broken
    f = tmp_path / "closures.pkl"
    raw_to_pickle(nsp, str(f), use_dill=True)
    nsp_reloaded = NiSpace.from_pickle(str(f), verbose=False)

    assert nsp_reloaded._colocs_fun["pearson"] is not _broken
    nsp_reloaded.permute(what="maps", maps_method="random", n_perm=20, seed=1, verbose=False)
    assert nsp_reloaded.get_p_values(verbose=False).notna().all().all()


def test_from_pickle_rejects_pre_release_pickles(synthetic_nispace, tmp_path):
    """Pickles from development versions before 0.1.0 (no stored colocalization seeds,
    older result keys) are not migrated: clear error."""
    from nispace.io import to_pickle as raw_to_pickle
    nsp = synthetic_nispace
    nsp.colocalize(method="pearson", verbose=False)
    del nsp._coloc_seed_by_method
    f = tmp_path / "old.pkl"
    raw_to_pickle(nsp, str(f), use_dill=True)
    with pytest.raises(ValueError, match="before 0.1.0"):
        NiSpace.from_pickle(str(f), verbose=False)


def test_permute_groups_memmap_path_gives_same_p_values(grouped_nispace, tmp_path):
    nsp, _ = grouped_nispace
    nsp.permute(what="groups", n_perm=50, seed=1, verbose=False)
    p_ram = nsp.get_p_values(verbose=False)
    nsp._nulls.pop("groups_null")
    nsp.permute(what="groups", n_perm=50, seed=1, verbose=False,
                memmap_path=tmp_path / "groups.npy")
    p_disk = nsp.get_p_values(verbose=False)
    pd.testing.assert_frame_equal(p_ram, p_disk)
    assert nsp._nulls["groups_null"].is_memmap
    assert (tmp_path / "groups.npy").exists()


def test_permute_maps_memmap_path_separate_files_for_x_and_y(grouped_nispace, tmp_path):
    nsp, _ = grouped_nispace
    nsp.permute(what="maps", maps_which=["X", "Y"], maps_method="random", n_perm=20, seed=1,
                verbose=False, memmap_path=tmp_path / "nulls.npy")
    assert (tmp_path / "nulls_X.npy").exists() and (tmp_path / "nulls_Y.npy").exists()


def test_permute_groups_and_maps_memmap_path_separate_files(grouped_nispace, tmp_path):
    nsp, _ = grouped_nispace
    nsp.permute(what=["groups", "maps"], maps_method="random", n_perm=20, seed=1,
                verbose=False, memmap_path=tmp_path / "nulls.npy")
    assert (tmp_path / "nulls.npy").exists() and (tmp_path / "nulls_groups.npy").exists()


@pytest.mark.parametrize("kwarg", ["return_self", "parcellation_l2rmap", "standardise"])
def test_init_rejects_unknown_kwargs(kwarg):
    # removed parameters (return_self, parcellation_l2rmap; 0.1.0) and typos must not be
    # silently swallowed by **kwargs
    with pytest.raises(TypeError, match=kwarg):
        NiSpace(x=pd.DataFrame(np.zeros((1, 3))), **{kwarg: False})


# ==================================================================================================
# Options on the fake parcellation: get_colocalizations(return_nulls=True) lookup, pooled_p values,
# X_reduction in colocalize/permute, zy_matched, permute("sets") without XSEA, small-n messages
# of transform_y
# ==================================================================================================
@pytest.fixture
def nsp(fake_parcellation, fake_parc_data):
    labels = fake_parc_data[1]
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(4, 24)), columns=labels, index=list("abcd"))
    Y = pd.DataFrame(rng.normal(size=(5, 24)) + X.values[0], columns=labels,
                     index=[f"y{i}" for i in range(5)])
    n = NiSpace(x=X, y=Y, parcellation=fake_parcellation, verbose=False).fit()
    n.colocalize("spearman")
    return n


def _obs_z(nsp, X=None):
    X = nsp._X if X is None else X
    Y = nsp._Y
    return np.arctanh(np.array([[spearmanr(Y.values[i], X.values[j])[0]
                                 for j in range(X.shape[0])] for i in range(Y.shape[0])]))


# --- get_colocalizations(return_nulls=True) -------------------------------------------------

def test_return_nulls_without_permutation_raises(nsp):
    """Used to log an error and return the colocalizations alone (no tuple)."""
    with pytest.raises(KeyError, match="no permutation results"):
        nsp.get_colocalizations(return_nulls=True)


def test_return_nulls_defaults_to_last_permutation(nsp):
    nsp.permute("maps", maps_which="Y", n_perm=20, maps_method="random", pooled_p=False,
                seed=1)
    colocs, nulls = nsp.get_colocalizations(return_nulls=True)
    _, nulls_explicit = nsp.get_colocalizations(return_nulls=True, nulls_permute_what="ymaps")
    assert list(nulls) == list(colocs.columns)
    for x in nulls:
        pd.testing.assert_frame_equal(nulls[x], nulls_explicit[x])


@pytest.mark.parametrize("what, match", [("xmaps", "not found"), ("pairs", "Pairs null")])
def test_return_nulls_missing_raise(nsp, what, match):
    """Missing nulls used to be logged and returned as None."""
    nsp.permute("maps", maps_which="Y", n_perm=20, maps_method="random", seed=1)
    with pytest.raises(KeyError, match=match):
        nsp.get_colocalizations(return_nulls=True, nulls_permute_what=what)


def test_plot_without_permutation_still_works(nsp):
    """Missing nulls (now a KeyError in get_colocalizations) are caught: plot without them."""
    import matplotlib.pyplot as plt
    fig, ax, _ = nsp.plot(kind="categorical", plot_nulls=True)
    assert [t.get_text() for t in ax.get_yticklabels()] == list("abcd")
    plt.close("all")


# --- pooled_p --------------------------------------------------------------------------------

def test_pooled_p_median_matches_manual(nsp):
    """Observed: median over Y of Fisher-z rho; p two-sided = 2 * min(upper, lower),
    (1 + count) / (B + 1), against the stored pooled nulls."""
    nsp.permute("maps", maps_which="Y", n_perm=200, maps_method="random", pooled_p="median",
                seed=1)
    p = nsp.get_p_values(pooled_p="median")
    assert list(p.index) == ["median"]
    obs = np.median(_obs_z(nsp), axis=0)
    _, nulls = nsp.get_colocalizations(return_nulls=True, pooled_p="median")
    for j, x in enumerate(p.columns):
        null = nulls[x].to_numpy()[0]
        upper = (1 + np.sum(null >= obs[j])) / (len(null) + 1)
        lower = (1 + np.sum(null <= obs[j])) / (len(null) + 1)
        np.testing.assert_allclose(p[x].iloc[0], min(1.0, 2 * min(upper, lower)), rtol=1e-6)


@pytest.mark.parametrize("bad", ["medain", "max", 1.5])
def test_pooled_p_invalid_raises(nsp, bad):
    """An unknown value used to fall back to 'mean' silently."""
    with pytest.raises(ValueError, match="pooled_p must be"):
        nsp.permute("maps", maps_which="Y", n_perm=10, maps_method="random", pooled_p=bad,
                    seed=1)


def test_pooled_p_true_is_mean(nsp):
    nsp.permute("maps", maps_which="Y", n_perm=10, maps_method="random", pooled_p=True, seed=1)
    assert list(nsp.get_p_values(pooled_p="mean").index) == ["mean"]


# --- X_reduction -------------------------------------------------------------------------------

def test_x_reduction_colocalize_and_permute(nsp):
    nsp.reduce_x("pca", n_components=2)
    Xr = nsp.get_x(X_reduction="pca")
    nsp.colocalize("spearman", X_reduction="pca")
    colocs = nsp.get_colocalizations(X_reduction="pca")
    np.testing.assert_allclose(colocs.to_numpy(), _obs_z(nsp, Xr), atol=1e-5)
    nsp.permute("maps", maps_which="Y", n_perm=20, maps_method="random", X_reduction="pca",
                pooled_p=False, seed=2)
    p = nsp.get_p_values(X_reduction="pca")
    assert list(p.columns) == list(Xr.index) and p.shape == (5, 2)
    assert np.isfinite(p.to_numpy()).all()


# --- zy_matched / sets ---------------------------------------------------------------------------

def test_zy_matched_count_mismatch_raises(fake_parcellation, fake_parc_data):
    """Used to log an error and silently skip the Z regression."""
    labels = fake_parc_data[1]
    rng = np.random.default_rng(1)
    X, Y, Z = (pd.DataFrame(rng.normal(size=(n, 24)), columns=labels) for n in (2, 3, 2))
    nsp = NiSpace(x=X, y=Y, z=Z, parcellation=fake_parcellation, verbose=False).fit()
    with pytest.raises(ValueError, match="got 2 Z maps for 3 Y maps"):
        nsp.colocalize("spearman", regress_z=True, zy_matched=True)


def test_permute_sets_without_xsea_raises(nsp):
    """Used to warn and run without the set permutation."""
    with pytest.raises(ValueError, match=r"run colocalize\(..., xsea=True\) first"):
        nsp.permute("sets", n_perm=10, seed=1)


# --- transform_y small reference groups -------------------------------------------------------

@pytest.mark.parametrize("n_ref, level", [(10, logging.WARNING), (25, logging.INFO)])
@pytest.mark.parametrize("transform, name", [("centile(a,b)", "centile"),
                                             ("rzscore(a,b)", "rzscore")])
def test_transform_y_small_reference_group_messages(n_ref, level, transform, name, caplog):
    rng = np.random.default_rng(0)
    n = n_ref + 5
    Y = pd.DataFrame(rng.normal(size=(n, 10)), columns=[f"p{i}" for i in range(10)])
    groups = np.array(["a"] * 5 + ["b"] * n_ref)
    nsp = NiSpace(x=Y.iloc[:2], y=Y, standardize=False, verbose=False).fit()
    with caplog.at_level(logging.INFO, logger="nispace"):
        nsp.transform_y(transform, groups=groups, verbose=True)
    msgs = [r for r in caplog.records if r.getMessage().startswith(f"{name}: reference group")]
    assert len(msgs) == 1 and msgs[0].levelno == level and f"n={n_ref}" in msgs[0].getMessage()


# --- options that do not apply raise instead of being replaced or ignored ----------------------

def test_permute_three_way_raises(nsp):
    """Used to run ['groups', 'sets'] with a warning."""
    with pytest.raises(ValueError, match="not defined"):
        nsp.permute(["maps", "groups", "sets"], n_perm=10)


def test_permute_groups_pooled_p_other_than_mean_raises(grouped_nispace):
    """Used to warn and run with pooled_p='mean'."""
    nsp, _ = grouped_nispace
    with pytest.raises(ValueError, match="group-label permutation"):
        nsp.permute(what="groups", pooled_p=False, n_perm=20, seed=1, verbose=False)
    assert not nsp._p_colocs


def test_permute_maps_which_without_maps_raises(grouped_nispace):
    """Used to be ignored."""
    nsp, _ = grouped_nispace
    with pytest.raises(TypeError, match="maps_which"):
        nsp.permute(what="groups", maps_which="Y", n_perm=20, seed=1, verbose=False)


def test_permute_pairs_pooled_p_false_raises():
    """Used to warn and pool with 'mean'."""
    nsp = _make_matched_pairs_nsp(np.random.default_rng(3))
    nsp.colocalize(method="pearson", verbose=False)
    with pytest.raises(ValueError, match="what='pairs'"):
        nsp.permute(what="pairs", pooled_p=False, n_perm=20, seed=1, verbose=False)


def test_permute_spin_method_without_surface_raises(nsp):
    """The fake parcellation is volumetric: a spin method used to fall back to 'moran'."""
    with pytest.raises(ValueError, match="cortical surface"):
        nsp.permute("maps", maps_method="cornblath", n_perm=10, seed=1)
    assert not nsp._p_colocs


def test_correct_p_invalid_mc_dimension_raises(permuted_maps_nispace):
    """meff with per-column correction used to be ignored with a warning; unknown values
    were treated as 'array'."""
    with pytest.raises(ValueError, match="Meff"):
        permuted_maps_nispace.correct_p("meff_galwey", mc_dimension="x", verbose=False)
    with pytest.raises(ValueError, match="mc_dimension"):
        permuted_maps_nispace.correct_p("fdr_bh", mc_dimension="rows_and_cols", verbose=False)


def test_plot_invalid_sort_by_raises(nsp):
    """Used to warn and plot unsorted."""
    with pytest.raises(ValueError, match="sort_by"):
        nsp.plot(kind="categorical", sort_by="size", verbose=False)


def test_plot_color_by_compartment_needs_combined_parcellation(nsp):
    """Used to warn and plot without colours."""
    with pytest.raises(ValueError, match="combined"):
        nsp.plot(kind="correlation", Y_maps="y0", plot_kwargs={"color_by": "compartment"},
                 verbose=False)
