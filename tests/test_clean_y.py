"""Tests for nispace.core.clean_y and NiSpace.clean_y().

Two parts:
1. Below: general unit coverage of the covariate-normalization helpers and the
   within/between regression engines (_normalize_cov_df, _detect_categoricals,
   _encode, _clean_y_between, _clean_y_within). Offline/network-free.
2. Original content (kept as-is): regression tests for a bug where
   clean_y(how="between", covariates_between=...) without an explicit
   `protect` argument fully demeaned every parcel across subjects (removing
   the intercept, not just the covariate-attributable component). That's
   harmless for group-difference transforms (a shared per-parcel constant
   cancels out of any a-vs-b contrast, e.g. group_colocalization()'s
   hedges/cohen/zscore/meandiff/elemdiff/pairedcohen), but it silently
   destroyed real signal for any pipeline that colocalizes the cleaned maps
   directly -- colocalization()/xsea(), which pass covariates_between with no
   protect (nispace/workflows.py). On real data (see
   _explore/mem_covariate_regression_prototype.ipynb), cleaning against a
   covariate with *zero* true relationship to anything collapsed mean
   per-subject colocalization from ~0.81 to ~0.002.
"""

import logging

import numpy as np
import pandas as pd
import pytest

from nispace import NiSpace
from nispace.core.clean_y import (
    _normalize_cov_df,
    _detect_categoricals,
    _encode,
    _clean_y_between,
    _clean_y_within,
)
from nispace.stats.misc import residuals_nan, partial_residuals_nan


# ── _normalize_cov_df ────────────────────────────────────────────────────────

def test_normalize_cov_df_array_gets_generic_names(rng):
    df = _normalize_cov_df(rng.normal(size=(6, 2)), 6, "cov")
    assert df.columns.tolist() == ["cov_0", "cov_1"]


def test_normalize_cov_df_series_uses_lowercased_name(rng):
    s = pd.Series(rng.normal(size=6), name="Age")
    df = _normalize_cov_df(s, 6, "cov")
    assert df.columns.tolist() == ["age"]


def test_normalize_cov_df_dataframe_lowercases_columns(rng):
    df_in = pd.DataFrame({"Age": rng.normal(size=6), "Site": ["a"] * 6})
    df = _normalize_cov_df(df_in, 6, "cov")
    assert df.columns.tolist() == ["age", "site"]


def test_normalize_cov_df_row_mismatch_raises(rng):
    df_in = pd.DataFrame({"age": rng.normal(size=4)})
    with pytest.raises(ValueError, match="rows"):
        _normalize_cov_df(df_in, 6, "cov")


# ── _detect_categoricals ──────────────────────────────────────────────────────

def test_detect_categoricals_splits_by_dtype(rng):
    df = pd.DataFrame({"age": rng.normal(size=4), "sex": ["m", "f", "m", "f"]})
    cat, cont = _detect_categoricals(df)
    assert cat == ["sex"]
    assert cont == ["age"]


def test_detect_categoricals_site_always_categorical_even_if_numeric(rng):
    # "site" forced categorical regardless of dtype (e.g. numeric site codes)
    df = pd.DataFrame({"age": rng.normal(size=4), "site": [1, 1, 2, 2]})
    cat, cont = _detect_categoricals(df)
    assert cat == ["site"]
    assert cont == ["age"]


def test_detect_categoricals_groups_subjects_always_categorical(rng):
    # numeric group/subject codes are labels: integer subject IDs as one continuous column
    # would not model subject effects
    df = pd.DataFrame({"age": rng.normal(size=4), "groups": [0, 1, 0, 1], "subjects": [1, 1, 2, 2]})
    cat, cont = _detect_categoricals(df)
    assert cat == ["groups", "subjects"]
    assert cont == ["age"]


@pytest.mark.parametrize("name", ["subject_id", "SubjectID", "participant-id", "Subject ID",
                                  "sub", "scanner", "Centre", "dx", "ses", "time_point"])
def test_detect_categoricals_name_variants_forced(name):
    cat, cont = _detect_categoricals(pd.DataFrame({name: [1, 2, 1, 2]}))
    assert cat == [name] and cont == []


@pytest.mark.parametrize("name", ["age", "time", "id", "run", "dose", "subscore"])
def test_detect_categoricals_other_numeric_names_continuous(name):
    cat, cont = _detect_categoricals(pd.DataFrame({name: [1, 2, 1, 2]}))
    assert cat == [] and cont == [name]


# ── _encode ───────────────────────────────────────────────────────────────────

def test_encode_one_hot_drop_first_prepends_continuous(rng):
    df = pd.DataFrame({"age": rng.normal(size=4), "site": ["a", "a", "b", "b"]})
    enc = _encode(df, ["age"], ["site"])
    assert enc.columns.tolist() == ["age", "site_b"]
    assert np.array_equal(enc["site_b"].values, [0, 0, 1, 1])


@pytest.mark.parametrize("values", [["a", None, "b", "c"], [0.0, np.nan, 1.0, 2.0]])
def test_encode_missing_categorical_stays_nan(values):
    # a missing label must not become the reference level
    enc = _encode(pd.DataFrame({"groups": values}), [], ["groups"])
    assert enc.shape == (4, 2)
    assert np.isnan(enc.iloc[1]).all()
    assert not np.isnan(enc.drop(index=1).values).any()


# ── _clean_y_between ──────────────────────────────────────────────────────────

@pytest.fixture
def between_setup(rng):
    n_subjects, n_parcels = 8, 5
    Y = rng.normal(size=(n_subjects, n_parcels))
    cov = pd.DataFrame({"age": rng.normal(size=n_subjects), "sex": ["m", "f"] * 4})
    return Y, cov, n_subjects, n_parcels


def _default_between_kwargs(**overrides):
    kwargs = dict(
        protect=None, plot_design_between=False,
        n_proc=1, dtype=np.float32, verbose=False,
    )
    kwargs.update(overrides)
    return kwargs


def test_clean_y_between_matches_manual_partial_residuals(between_setup):
    Y, cov, n_subjects, n_parcels = between_setup
    Y_out = _clean_y_between(
        Y.copy(), cov, n_subjects, **_default_between_kwargs()
    )

    reg_arr = pd.concat(
        [cov[["age"]], pd.get_dummies(cov["sex"], prefix="sex", drop_first=True, dtype=np.float32)],
        axis=1,
    ).values.astype(np.float32)
    protect_arr = np.zeros((n_subjects, 0), dtype=np.float32)
    expected = np.array([
        partial_residuals_nan(reg_arr, protect_arr, Y[:, i].astype(np.float32))
        for i in range(n_parcels)
    ]).T
    assert np.allclose(Y_out, expected, atol=1e-5)


def test_clean_y_between_protect_preserves_protected_effect(between_setup):
    Y, _, n_subjects, n_parcels = between_setup
    cov = pd.DataFrame({"age": np.random.default_rng(2).normal(size=n_subjects)})
    protect = pd.DataFrame({"group": ["a"] * (n_subjects // 2) + ["b"] * (n_subjects // 2)})

    Y_out = _clean_y_between(
        Y.copy(), cov, n_subjects, **_default_between_kwargs(protect=protect)
    )
    reg_arr = cov[["age"]].values.astype(np.float32)
    protect_arr = pd.get_dummies(protect["group"], prefix="group", drop_first=True, dtype=np.float32).values
    expected = np.array([
        partial_residuals_nan(reg_arr, protect_arr, Y[:, i].astype(np.float32))
        for i in range(n_parcels)
    ]).T
    assert np.allclose(Y_out, expected, atol=1e-5)


def test_clean_y_between_numeric_subjects_protect_matches_string(rng):
    # paired design: integer subject IDs (any column-name case) are one-hot encoded like
    # string IDs, so the covariate effect is estimated within subjects
    n_subj, n_parcels = 6, 4
    subj = np.tile(np.arange(n_subj), 2)
    session = np.repeat(["pre", "post"], n_subj)
    Y = rng.normal(size=(2 * n_subj, n_parcels)) + rng.normal(size=(n_subj, n_parcels))[subj]
    cov = pd.DataFrame({"motion": rng.normal(size=2 * n_subj)})

    def clean(subjects, name="subjects"):
        protect = pd.DataFrame({"groups": session, name: subjects})
        return _clean_y_between(Y.copy(), cov, 2 * n_subj,
                                **_default_between_kwargs(protect=protect))

    Y_int = clean(subj, name="Subjects")
    Y_str = clean(subj.astype(str))
    assert np.allclose(Y_int, Y_str, atol=1e-5)

    # reference: OLS with subject dummies, session and intercept; only motion removed
    X = np.column_stack([cov["motion"], session == "post",
                         (subj[:, None] == np.arange(1, n_subj)).astype(float), np.ones(2 * n_subj)])
    beta = np.linalg.lstsq(X, Y, rcond=None)[0]
    assert np.allclose(Y_int, Y - np.outer(cov["motion"], beta[0]), atol=1e-4)


@pytest.mark.parametrize("ids", [np.arange(8), [f"s{i}" for i in range(8)]])
def test_clean_y_between_id_per_row_covariate_raises(between_setup, ids):
    Y, _, n_subjects, _ = between_setup
    cov = pd.DataFrame({"age": np.arange(n_subjects, dtype=float), "participant_id": ids})
    with pytest.raises(ValueError, match="different value in every row"):
        _clean_y_between(Y.copy(), cov, n_subjects, **_default_between_kwargs())


def test_clean_y_between_repeated_subjects_covariate_allowed(between_setup):
    # paired design: two rows per subject -> subject effects can be regressed
    Y, _, n_subjects, _ = between_setup
    cov = pd.DataFrame({"subjects": np.tile(np.arange(n_subjects // 2), 2)})
    Y_out = _clean_y_between(Y.copy(), cov, n_subjects, **_default_between_kwargs())
    assert np.isfinite(Y_out).all()


def test_clean_y_between_numeric_site_is_regressed_as_categorical(between_setup):
    # a numeric "site" column is one-hot encoded (site effects), not used as one slope
    Y, _, n_subjects, n_parcels = between_setup
    site = np.array([1, 2, 3, 1, 2, 3, 1, 2])
    Y_out, design = _clean_y_between(Y.copy(), pd.DataFrame({"site": site}), n_subjects,
                                     **_default_between_kwargs(), return_design=True)
    assert design["nuisance_names"] == ["site_2", "site_3"]
    # site differences removed; the intercept (reference site 1) is kept
    for s_ in np.unique(site):
        np.testing.assert_allclose(Y_out[site == s_].mean(0), Y[site == 1].mean(0), atol=1e-5)


def test_clean_y_between_numeric_groups_three_levels_categorical(between_setup):
    Y, _, n_subjects, _ = between_setup
    cov = pd.DataFrame({"age": np.random.default_rng(3).normal(size=n_subjects)})
    groups = np.array([0, 0, 1, 1, 2, 2, 0, 1])
    Y_num = _clean_y_between(
        Y.copy(), cov, n_subjects,
        **_default_between_kwargs(protect=pd.DataFrame({"groups": groups})))
    Y_str = _clean_y_between(
        Y.copy(), cov, n_subjects,
        **_default_between_kwargs(protect=pd.DataFrame({"groups": groups.astype(str)})))
    assert np.allclose(Y_num, Y_str, atol=1e-5)


def test_clean_y_between_missing_group_row_excluded(between_setup):
    # a subject without a group label is excluded from the fit (NaN), string or numeric labels
    Y, _, n_subjects, _ = between_setup
    cov = pd.DataFrame({"age": np.random.default_rng(4).normal(size=n_subjects)})
    groups_str = pd.Series(["a", "b"] * 4, dtype=object)
    groups_str[3] = None
    groups_num = pd.Series([0.0, 1.0] * 4)
    groups_num[3] = np.nan
    outs = [
        _clean_y_between(Y.copy(), cov, n_subjects,
                         **_default_between_kwargs(protect=pd.DataFrame({"groups": g})))
        for g in (groups_str, groups_num)
    ]
    keep = np.arange(n_subjects) != 3
    expected = Y[keep] - np.outer(cov["age"][keep], np.linalg.lstsq(
        np.column_stack([cov["age"][keep], groups_num[keep], np.ones(keep.sum())]),
        Y[keep], rcond=None)[0][0])
    for out in outs:
        assert np.isnan(out[3]).all()
        assert np.allclose(out[keep], expected, atol=1e-4)


def test_clean_y_between_handles_dtype_mismatch(between_setup):
    """Regression test for the dtype-mismatch bug found while writing these
    tests: Y_arr wasn't cast to `dtype` before being combined with the
    already-cast reg_arr/protect_arr, crashing numba's partial_residuals_nan
    whenever Y_arr's dtype differed from the `dtype` kwarg (e.g. float64 Y
    with the default dtype=float32). Not reachable through the public API
    today (NiSpace.fit() always pre-casts self._Y), but this pins the fix at
    the helper level regardless of caller discipline."""
    Y, cov, n_subjects, n_parcels = between_setup
    Y_float64 = Y.astype(np.float64)
    Y_out = _clean_y_between(
        Y_float64.copy(), cov, n_subjects, **_default_between_kwargs()
    )
    assert Y_out.dtype == np.float32


# ── _clean_y_within ───────────────────────────────────────────────────────────

def test_clean_y_within_z_without_z_data_raises(rng):
    Y = rng.normal(size=(4, 6))
    with pytest.raises(ValueError, match="Z data"):
        _clean_y_within(Y, "z", None, 4, 6, False, 1, np.float32, False)


def test_clean_y_within_z_shared_across_maps_matches_manual(rng):
    n_maps, n_parcels = 4, 6
    Y = rng.normal(size=(n_maps, n_parcels))
    Z = pd.DataFrame(rng.normal(size=(1, n_parcels)))

    Y_out, used_z, did = _clean_y_within(Y.copy(), "z", Z, n_maps, n_parcels, False, 1, np.float32, False)
    assert used_z is True
    assert did is True

    z_arr = np.array(Z, dtype=np.float32)
    Y_f32 = Y.astype(np.float32)
    expected = np.array([residuals_nan(z_arr[0], Y_f32[i]) for i in range(n_maps)])
    assert np.allclose(Y_out, expected, atol=1e-5)


def test_clean_y_within_custom_array_shared_map(rng):
    n_maps, n_parcels = 4, 6
    Y = rng.normal(size=(n_maps, n_parcels))
    cov = rng.normal(size=(1, n_parcels))

    Y_out, used_z, did = _clean_y_within(Y.copy(), cov, None, n_maps, n_parcels, False, 1, np.float32, False)
    assert used_z is False
    assert did is True


def test_clean_y_within_bad_covariates_raise(rng):
    """Used to log an error and return Y without the regression."""
    n_maps, n_parcels = 4, 6
    Y = rng.normal(size=(n_maps, n_parcels))
    args = (None, n_maps, n_parcels)
    with pytest.raises(ValueError, match="7 parcels, Y data has 6"):
        _clean_y_within(Y, rng.normal(size=(1, n_parcels + 1)), *args, False, 1, np.float32, False)
    with pytest.raises(ValueError, match="within_y_specific"):
        _clean_y_within(Y, rng.normal(size=(2, n_parcels)), *args, True, 1, np.float32, False)
    with pytest.raises(ValueError, match="'gm' not defined"):
        _clean_y_within(Y, "gm", *args, False, 1, np.float32, False)


def test_clean_y_regression_and_its_covariates_must_match(rng):
    """A regression in `how` without covariates was skipped (one warning if nothing ran);
    covariates or options of a regression not in `how` were ignored."""
    nsp = _nsp_for_steps(rng)
    cov_w = rng.normal(size=nsp._Y.shape[1])
    cov_b = rng.normal(size=nsp._Y.shape[0])
    with pytest.raises(ValueError, match="'within' but covariates_within is None"):
        nsp.clean_y("within", covariates_between=cov_b)
    with pytest.raises(ValueError, match="'between' but covariates_between is None"):
        nsp.clean_y(["within", "between"], covariates_within=cov_w)
    for kw in (dict(covariates_within=cov_w), dict(within_y_specific=True)):
        with pytest.raises(TypeError, match=f"{next(iter(kw))} only apply"):
            nsp.clean_y("between", covariates_between=cov_b, **kw)
    for kw in (dict(covariates_between=cov_b), dict(protect=cov_b),
               dict(plot_design_between=True)):
        with pytest.raises(TypeError, match=f"{next(iter(kw))} only apply"):
            nsp.clean_y("within", covariates_within=cov_w, **kw)


def test_clean_y_within_y_specific_matches_manual(rng):
    n_maps, n_parcels = 4, 6
    Y = rng.normal(size=(n_maps, n_parcels))
    cov_specific = rng.normal(size=(n_maps, n_parcels))

    Y_out, used_z, did = _clean_y_within(
        Y.copy(), cov_specific, None, n_maps, n_parcels, True, 1, np.float32, False
    )
    assert did is True
    cov_f32 = cov_specific.astype(np.float32)
    Y_f32 = Y.astype(np.float32)
    expected = np.array([residuals_nan(cov_f32[i], Y_f32[i]) for i in range(n_maps)])
    assert np.allclose(Y_out, expected, atol=1e-5)


def test_clean_y_within_handles_dtype_mismatch(rng):
    """Regression test for the dtype-mismatch bug in the 'z' string branch:
    wcov_arr = np.array(Z) skipped the dtype cast that the sibling
    array/Series/DataFrame branch applies, crashing numba's residuals_nan
    whenever Z's dtype differed from Y_arr's post-cast dtype."""
    n_maps, n_parcels = 4, 6
    Y = np.random.default_rng(3).normal(size=(n_maps, n_parcels)).astype(np.float64)
    Z = pd.DataFrame(np.random.default_rng(4).normal(size=(1, n_parcels)))  # float64
    Y_out, _, _ = _clean_y_within(Y.copy(), "z", Z, n_maps, n_parcels, False, 1, np.float32, False)
    assert Y_out.dtype == np.float32


def test_between_regression_preserves_intercept(rng):
    """clean_y(how='between') without `protect` must remove only the
    covariate-attributable component, never the per-parcel intercept."""
    n_subj, n_parcels = 25, 40
    Y_true = rng.normal(size=n_parcels)
    Y = Y_true[np.newaxis, :] + rng.normal(scale=0.3, size=(n_subj, n_parcels))
    cov = rng.normal(size=n_subj)  # covariate uncorrelated with Y_true by construction

    parcel_labels = [f"p{i}" for i in range(n_parcels)]
    y_df = pd.DataFrame(Y, index=[f"y{i}" for i in range(n_subj)], columns=parcel_labels)
    x_df = pd.DataFrame(Y_true[np.newaxis, :], index=["x0"], columns=parcel_labels)

    nsp = NiSpace(x=x_df, y=y_df, parcellation=None, standardize=False,
                 n_proc=1, verbose=False)
    nsp.fit()
    nsp.clean_y(how="between", covariates_between=pd.Series(cov, name="cov"), verbose=False)
    Y_clean = nsp.get_y().to_numpy()

    # reference: OLS on [cov | intercept], remove only the cov term (partial_residuals_nan's
    # definition) -- this is the invariant that a full-residual (residuals_nan) regression breaks
    X_design = np.column_stack([cov, np.ones(n_subj)])
    beta = np.linalg.pinv(X_design.T @ X_design) @ (X_design.T @ Y)
    Y_expected = Y - np.outer(cov, beta[0])

    np.testing.assert_allclose(Y_clean, Y_expected, atol=1e-4)


def test_irrelevant_covariate_does_not_destroy_colocalization(rng):
    """An irrelevant (pure-noise) between-covariate must not measurably change
    per-subject colocalization with X after clean_y(how='between'). Direct
    regression test for the colocalization()/xsea()-facing symptom: previously,
    cleaning against a covariate with zero real relationship to anything
    collapsed mean per-subject colocalization from ~0.8 to ~0."""
    n_subj, n_parcels = 30, 100
    Y_true = rng.normal(size=n_parcels)
    Y = Y_true[np.newaxis, :] + rng.normal(scale=0.5, size=(n_subj, n_parcels))
    irrelevant_cov = rng.normal(size=n_subj)

    parcel_labels = [f"p{i}" for i in range(n_parcels)]
    y_df = pd.DataFrame(Y, index=[f"y{i}" for i in range(n_subj)], columns=parcel_labels)
    x_df = pd.DataFrame(Y_true[np.newaxis, :], index=["x0"], columns=parcel_labels)

    def mean_coloc(Y_arr):
        return np.mean([np.corrcoef(Y_arr[i], Y_true)[0, 1] for i in range(n_subj)])

    coloc_before = mean_coloc(Y)
    assert coloc_before > 0.5  # sanity: the synthetic signal is actually detectable pre-cleaning

    nsp = NiSpace(x=x_df, y=y_df, parcellation=None, standardize=False,
                 n_proc=1, verbose=False)
    nsp.fit()
    nsp.clean_y(how="between", covariates_between=pd.Series(irrelevant_cov, name="cov"),
                verbose=False)
    coloc_after = mean_coloc(nsp.get_y().to_numpy())

    # previously this collapsed to near 0 (>95% drop); an irrelevant covariate should
    # leave colocalization essentially unchanged
    assert coloc_after > 0.9 * coloc_before


# ── recorded between design (Freedman-Lane group nulls) ──────────────────────

def test_clean_y_between_return_design(between_setup):
    Y, cov, n_subjects, _ = between_setup
    protect = pd.DataFrame({"group": ["a", "b"] * (n_subjects // 2)})
    Y_out, design = _clean_y_between(
        Y.copy(), cov, n_subjects, **_default_between_kwargs(protect=protect),
        return_design=True,
    )
    np.testing.assert_allclose(design["Y_pre"], Y.astype(np.float32))
    assert design["nuisance_names"] == ["age", "sex_m"]
    assert design["nuisance"].shape == (n_subjects, 2) and design["protect"].shape == (n_subjects, 1)


def _nsp_for_steps(rng, n=8, n_parcels=5):
    y_df = pd.DataFrame(rng.normal(size=(n, n_parcels)), columns=[f"p{i}" for i in range(n_parcels)])
    nsp = NiSpace(x=y_df.iloc[:2], y=y_df, parcellation=None, standardize=False,
                  n_proc=1, verbose=False)
    nsp.fit()
    return nsp


def test_clean_y_records_between_steps(rng):
    nsp = _nsp_for_steps(rng)
    Y_before = nsp._Y.to_numpy().copy()
    nsp.clean_y("between", covariates_between=pd.DataFrame({"age": rng.normal(size=8)}))
    nsp.clean_y("between", covariates_between=pd.DataFrame({"motion": rng.normal(size=8)}))
    steps = nsp._clean_y_between_steps
    assert len(steps) == 2
    np.testing.assert_allclose(steps[0]["Y_pre"], Y_before)
    assert "Y_pre" not in steps[1] and steps[1]["nuisance_names"] == ["motion"]
    assert nsp._clean_y_fl_valid is True


def test_clean_y_replace_false_records_nothing(rng):
    nsp = _nsp_for_steps(rng)
    nsp.clean_y("between", covariates_between=pd.DataFrame({"age": rng.normal(size=8)}),
                replace=False)
    assert nsp._clean_y_between_steps == []


def test_clean_y_within_after_between_invalidates_steps_and_fit_resets(rng):
    nsp = _nsp_for_steps(rng)
    nsp.clean_y(["within", "between"], covariates_within=rng.normal(size=5),
                covariates_between=pd.DataFrame({"age": rng.normal(size=8)}))
    assert nsp._clean_y_fl_valid is True          # within before between: fine
    nsp.clean_y("within", covariates_within=rng.normal(size=5))
    assert nsp._clean_y_fl_valid is False
    nsp.fit()
    assert nsp._clean_y_between_steps == [] and nsp._clean_y_fl_valid is True
