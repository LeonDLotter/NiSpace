"""Tests for the 8 user-facing workflow functions in workflows.py.

All tests reuse a synthetic, network-free, already-fitted NiSpace object
via ``nispace_object=`` (see ``_workflow_base``: a fitted object bypasses X
loading / NiSpace init / fit entirely) so no real reference dataset, real
parcellation, or network access is needed. Permutation uses
``maps_method="random"`` where relevant -- the one null method that needs
neither a parcellation nor a distance matrix (see
``nispace.nulls._DISTMAT_FREE_METHODS``) -- to stay fully synthetic.
``plot=False`` throughout: `plotting.py` is covered separately (smoke-only,
see the living testing-batches plan), not by this batch.
"""

import numpy as np
import pandas as pd
import pytest
import nibabel as nib

from nispace import NiSpace
from nispace.workflows import (
    colocalization, group_colocalization, paired_colocalization, correlate_within_region,
    xsea, group_xsea, nimare_colocalization, nimare_xsea,
)


# ── fixtures ──────────────────────────────────────────────────────────────

@pytest.fixture
def prefit_nispace(toy_regression):
    """Plain 3-X/1-Y synthetic NiSpace, fitted -- for colocalization()/xsea()-
    family tests that don't need multi-subject or set-membership structure."""
    X, Y, w, outlier_idx = toy_regression
    n_x, n_parcels = X.shape
    n_y = Y.shape[0]
    parcel_labels = [f"parcel{i}" for i in range(n_parcels)]
    x_df = pd.DataFrame(X, index=[f"x{i}" for i in range(n_x)], columns=parcel_labels)
    y_df = pd.DataFrame(Y, index=[f"y{i}" for i in range(n_y)], columns=parcel_labels)
    nsp = NiSpace(x=x_df, y=y_df, z=None, parcellation=None, standardize=False,
                  n_proc=1, verbose=False)
    nsp.fit()
    return nsp


@pytest.fixture
def prefit_nispace_matched_pairs(rng):
    """N matched X/Y pairs (same row order), for paired_colocalization() (SPICE)."""
    n_pairs, n_parcels = 6, 20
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


@pytest.fixture
def prefit_nispace_xsea(rng):
    """X with a "set" MultiIndex level (2 sets), single Y map -- for xsea()/
    nimare_xsea()."""
    n_parcels = 20
    genes_a, genes_b = 4, 6
    parcel_labels = [f"parcel{i}" for i in range(n_parcels)]
    idx = pd.MultiIndex.from_tuples(
        [("setA", f"geneA{i}") for i in range(genes_a)]
        + [("setB", f"geneB{i}") for i in range(genes_b)],
        names=["set", "gene"],
    )
    X = rng.normal(size=(genes_a + genes_b, n_parcels))
    x_df = pd.DataFrame(X, index=idx, columns=parcel_labels)
    y = 0.7 * X[0] + rng.normal(scale=0.3, size=n_parcels)
    y_df = pd.DataFrame(y[np.newaxis, :], index=["y0"], columns=parcel_labels)
    nsp = NiSpace(x=x_df, y=y_df, parcellation=None, standardize=False,
                  n_proc=1, verbose=False)
    nsp.fit()
    return nsp


@pytest.fixture
def prefit_nispace_xsea_weighted(rng):
    """Weighted variant of prefit_nispace_xsea: X has a "weight" MultiIndex
    level too -- for xsea_aggregation_method=None auto-selection tests."""
    n_parcels = 20
    genes_a, genes_b = 4, 6
    parcel_labels = [f"parcel{i}" for i in range(n_parcels)]
    idx = pd.MultiIndex.from_tuples(
        [("setA", f"geneA{i}", 1.0 + i) for i in range(genes_a)]
        + [("setB", f"geneB{i}", 1.0 + i) for i in range(genes_b)],
        names=["set", "gene", "weight"],
    )
    X = rng.normal(size=(genes_a + genes_b, n_parcels))
    x_df = pd.DataFrame(X, index=idx, columns=parcel_labels)
    y = 0.7 * X[0] + rng.normal(scale=0.3, size=n_parcels)
    y_df = pd.DataFrame(y[np.newaxis, :], index=["y0"], columns=parcel_labels)
    nsp = NiSpace(x=x_df, y=y_df, parcellation=None, standardize=False,
                  n_proc=1, verbose=False)
    nsp.fit()
    return nsp


@pytest.fixture
def prefit_nispace_groups(rng):
    """2 X maps, individual-subject Y (16 subjects, 2 groups of 8, group b
    genuinely shifted) -- for group_colocalization()/group_xsea() (unpaired)."""
    n_x, n_parcels, n_subj = 2, 20, 16
    X = rng.normal(size=(n_x, n_parcels))
    Y = rng.normal(size=(n_subj, n_parcels))
    groups = np.array(["a"] * 8 + ["b"] * 8)
    Y[groups == "b"] += 1.0
    parcel_labels = [f"parcel{i}" for i in range(n_parcels)]
    x_df = pd.DataFrame(X, index=[f"x{i}" for i in range(n_x)], columns=parcel_labels)
    y_df = pd.DataFrame(Y, index=[f"y{i}" for i in range(n_subj)], columns=parcel_labels)
    nsp = NiSpace(x=x_df, y=y_df, parcellation=None, standardize=False,
                  n_proc=1, verbose=False)
    nsp.fit()
    return nsp, groups


@pytest.fixture
def prefit_nispace_groups_paired(rng):
    """2 X maps, individual-subject Y (8 matched subjects x 2 timepoints/
    conditions) -- for group_colocalization(dependent=True)."""
    n_x, n_parcels, n_per_group = 2, 20, 8
    X = rng.normal(size=(n_x, n_parcels))
    Y_a = rng.normal(size=(n_per_group, n_parcels))
    Y_b = Y_a + rng.normal(scale=0.3, size=(n_per_group, n_parcels)) + 1.0
    Y = np.vstack([Y_a, Y_b])
    groups = np.array(["a"] * n_per_group + ["b"] * n_per_group)
    subjects = np.array(list(range(n_per_group)) * 2)
    parcel_labels = [f"parcel{i}" for i in range(n_parcels)]
    x_df = pd.DataFrame(X, index=[f"x{i}" for i in range(n_x)], columns=parcel_labels)
    y_df = pd.DataFrame(Y, index=[f"y{i}" for i in range(2 * n_per_group)], columns=parcel_labels)
    nsp = NiSpace(x=x_df, y=y_df, parcellation=None, standardize=False,
                  n_proc=1, verbose=False)
    nsp.fit()
    design = np.column_stack([groups, subjects])
    return nsp, design


# ── colocalization() ─────────────────────────────────────────────────────

def test_colocalization_end_to_end(prefit_nispace):
    out = colocalization(
        y=None, nispace_object=prefit_nispace,
        colocalization_method="pearson",
        permute_kwargs={"maps_method": "random"},
        n_perm=200, seed=1, plot=False, verbose=False,
    )
    assert isinstance(out, NiSpace)
    p = out.get_p_values()
    assert ((p.to_numpy() >= 0) & (p.to_numpy() <= 1)).all()


def test_colocalization_multiple_methods_returns_dict(prefit_nispace):
    out = colocalization(
        y=None, nispace_object=prefit_nispace,
        colocalization_method=["pearson", "spearman"],
        permute_kwargs={"maps_method": "random"},
        n_perm=200, seed=1, plot=False, verbose=False,
    )
    coloc_pearson = out.get_colocalizations(method="pearson")
    coloc_spearman = out.get_colocalizations(method="spearman")
    assert not np.allclose(coloc_pearson.to_numpy(), coloc_spearman.to_numpy())


def test_colocalization_returns_nispace_object(prefit_nispace):
    nsp = colocalization(
        y=None, nispace_object=prefit_nispace,
        colocalization_method="pearson",
        permute_kwargs={"maps_method": "random"},
        n_perm=200, seed=1, plot=False, verbose=False,
    )
    assert isinstance(nsp, NiSpace)
    assert nsp.get_colocalizations().notna().all().all()


def test_colocalization_n_perm_zero_skips_permutation(prefit_nispace):
    out = colocalization(
        y=None, nispace_object=prefit_nispace,
        colocalization_method="pearson",
        n_perm=0, plot=False, verbose=False,
    )
    assert isinstance(out, NiSpace)
    coloc = out.get_colocalizations(method="pearson", verbose=False)
    assert coloc.shape[0] > 0
    with pytest.raises(ValueError, match="perm"):
        out.get_p_values(verbose=False)


def test_colocalization_n_perm_zero_matches_n_perm_positive_coloc_values(prefit_nispace):
    """The n_perm=0 skip must not perturb the observed statistic itself --
    same seed/method, only permutation differs."""
    out_skip = colocalization(
        y=None, nispace_object=prefit_nispace, colocalization_method="pearson",
        n_perm=0, seed=1, plot=False, verbose=False,
    )
    out_full = colocalization(
        y=None, nispace_object=prefit_nispace, colocalization_method="pearson",
        permute_kwargs={"maps_method": "random"},
        n_perm=200, seed=1, plot=False, verbose=False,
    )
    pd.testing.assert_frame_equal(
        out_skip.get_colocalizations(method="pearson", verbose=False),
        out_full.get_colocalizations(method="pearson", verbose=False),
    )


def test_colocalization_n_perm_zero_plot_true_does_not_crash(prefit_nispace):
    """Exercises the api.py _last_settings["perm"] fix indirectly, via plot()'s
    own graceful-degradation branch."""
    out = colocalization(
        y=None, nispace_object=prefit_nispace, colocalization_method="pearson",
        n_perm=0, plot=True, verbose=False,
    )
    assert isinstance(out, NiSpace)


@pytest.mark.parametrize("n_perm", [0, None])
def test_colocalization_n_perm_zero_or_none_are_equivalent(prefit_nispace, n_perm):
    out = colocalization(
        y=None, nispace_object=prefit_nispace, colocalization_method="pearson",
        n_perm=n_perm, plot=False, verbose=False,
    )
    with pytest.raises(ValueError, match="perm"):
        out.get_p_values(verbose=False)


# ── group_colocalization() ───────────────────────────────────────────────

def test_group_colocalization_unpaired_end_to_end(prefit_nispace_groups):
    nsp, groups = prefit_nispace_groups
    out = group_colocalization(
        y=None, design=groups, nispace_object=nsp,
        colocalization_method="pearson", n_perm=200, seed=1, plot=False, verbose=False,
    )
    p = out.get_p_values()
    assert ((p.to_numpy() >= 0) & (p.to_numpy() <= 1)).all()
    assert list(out.get_colocalizations().index) == ["hedges"]


def test_group_colocalization_paired_end_to_end(prefit_nispace_groups_paired):
    nsp, design = prefit_nispace_groups_paired
    out = group_colocalization(
        y=None, design=design, nispace_object=nsp,
        colocalization_method="pearson", dependent=True,
        n_perm=200, seed=1, plot=False, verbose=False,
    )
    p = out.get_p_values()
    assert ((p.to_numpy() >= 0) & (p.to_numpy() <= 1)).all()
    assert list(out.get_colocalizations().index) == ["pairedcohen"]


def test_group_colocalization_deprecated_paired_alias(prefit_nispace_groups_paired, caplog):
    """#89: 'paired' was renamed to 'dependent'; the old name still works with a warning."""
    import logging
    nsp, design = prefit_nispace_groups_paired
    with caplog.at_level(logging.WARNING, logger="nispace"):
        out = group_colocalization(
            y=None, design=design, nispace_object=nsp,
            colocalization_method="pearson", paired=True,
            n_perm=20, seed=1, plot=False, verbose=False,
        )
    assert "renamed to 'dependent'" in caplog.text
    assert list(out.get_colocalizations().index) == ["pairedcohen"]
    with pytest.raises(TypeError, match="not both"):
        group_colocalization(
            y=None, design=design, nispace_object=nsp,
            colocalization_method="pearson", paired=True, dependent=True,
            n_perm=0, plot=False, verbose=False,
        )


def test_group_colocalization_group_labels_set_direction(rng):
    # "control" sorts first -> a; "hedges(patient,control)" must flip the sign of
    # "hedges(a,b)" and leave two-sided group-permutation p-values unchanged
    n_x, n_parcels, n_per_group = 2, 20, 8
    X = rng.normal(size=(n_x, n_parcels))
    Y = rng.normal(size=(2 * n_per_group, n_parcels))
    Y[n_per_group:] += X[0]
    design = np.array(["control"] * n_per_group + ["patient"] * n_per_group)
    parcel_labels = [f"parcel{i}" for i in range(n_parcels)]
    x_df = pd.DataFrame(X, index=[f"x{i}" for i in range(n_x)], columns=parcel_labels)
    y_df = pd.DataFrame(Y, index=[f"y{i}" for i in range(2 * n_per_group)], columns=parcel_labels)

    out = {}
    for formula in ["hedges(a,b)", "hedges(Patient,Control)", "hedges(patient \u2013 control)"]:
        nsp = NiSpace(x=x_df, y=y_df, parcellation=None, standardize=False,
                      n_proc=1, verbose=False)
        nsp.fit()
        out[formula] = group_colocalization(
            y=None, design=design, nispace_object=nsp,
            comparison_method=formula, colocalization_method="pearson",
            n_perm=200, seed=1, plot=False, verbose=False,
        )
    c_ab = out["hedges(a,b)"].get_colocalizations().to_numpy()
    c_pc = out["hedges(Patient,Control)"].get_colocalizations().to_numpy()
    assert c_pc[0, 0] > 0
    np.testing.assert_allclose(c_pc, -c_ab, rtol=1e-5)
    np.testing.assert_allclose(out["hedges(Patient,Control)"].get_p_values().to_numpy(),
                               out["hedges(a,b)"].get_p_values().to_numpy())
    np.testing.assert_array_equal(
        out["hedges(patient \u2013 control)"].get_colocalizations().to_numpy(), c_pc)


def test_group_colocalization_design_length_mismatch_raises(prefit_nispace_groups):
    nsp, groups = prefit_nispace_groups
    with pytest.raises(ValueError):
        group_colocalization(
            y=None, design=groups[:-1],  # deliberately wrong length
            nispace_object=nsp,
            colocalization_method="pearson", plot=False, verbose=False,
        )


def test_group_colocalization_n_perm_zero_skips_permutation(prefit_nispace_groups):
    nsp, groups = prefit_nispace_groups
    out = group_colocalization(
        y=None, design=groups, nispace_object=nsp,
        colocalization_method="pearson", n_perm=0, plot=False, verbose=False,
    )
    coloc = out.get_colocalizations(verbose=False)
    assert list(coloc.index) == ["hedges"]
    with pytest.raises(ValueError, match="perm"):
        out.get_p_values(verbose=False)


def test_group_colocalization_n_perm_zero_plot_true_does_not_crash(prefit_nispace_groups):
    nsp, groups = prefit_nispace_groups
    out = group_colocalization(
        y=None, design=groups, nispace_object=nsp,
        colocalization_method="pearson", n_perm=0, plot=True, verbose=False,
    )
    assert isinstance(out, NiSpace)


def test_group_colocalization_n_perm_zero_no_p_values(prefit_nispace_groups):
    nsp, groups = prefit_nispace_groups
    out = group_colocalization(
        y=None, design=groups, nispace_object=nsp,
        colocalization_method="pearson", n_perm=0, plot=False, verbose=False,
    )
    assert isinstance(out, NiSpace)
    assert out.get_colocalizations() is not None
    with pytest.raises(ValueError, match="perm"):
        out.get_p_values(verbose=False)


# ── paired_colocalization() (SPICE) ──────────────────────────────────────

def test_paired_colocalization_end_to_end(prefit_nispace_matched_pairs):
    out = paired_colocalization(
        y=None, x=None, nispace_object=prefit_nispace_matched_pairs,
        colocalization_method="pearson",
        n_perm=200, seed=1, plot=False, verbose=False,
    )
    p = out.get_p_values()
    assert p.shape == (1, 1)
    assert 0 <= p.to_numpy().item() <= 1


def test_paired_colocalization_n_perm_zero_skips_permutation_bare_call(prefit_nispace_matched_pairs):
    out = paired_colocalization(
        y=None, x=None, nispace_object=prefit_nispace_matched_pairs,
        colocalization_method="pearson", n_perm=0, plot=False, verbose=False,
    )
    coloc = out.get_colocalizations(verbose=False)
    assert coloc.shape[0] > 0
    with pytest.raises(ValueError, match="perm"):
        out.get_p_values(verbose=False)


def test_paired_colocalization_n_perm_zero_skips_permutation_explicit_permute_what(prefit_nispace_matched_pairs):
    out = paired_colocalization(
        y=None, x=None, nispace_object=prefit_nispace_matched_pairs,
        colocalization_method="pearson", n_perm=0, plot=False, verbose=False,
    )
    with pytest.raises(KeyError, match="Did you run NiSpace.permute"):
        out.get_p_values(permute_what="pairs", verbose=False)


def test_paired_colocalization_n_perm_zero_plot_true_does_not_crash(prefit_nispace_matched_pairs):
    out = paired_colocalization(
        y=None, x=None, nispace_object=prefit_nispace_matched_pairs,
        colocalization_method="pearson", n_perm=0, plot=True, verbose=False,
    )
    assert isinstance(out, NiSpace)


# ── correlate_within_region() ────────────────────────────────────────────

def test_correlate_within_region_end_to_end(rng):
    n_subj, n_parcels = 12, 10
    X = rng.normal(size=(n_subj, n_parcels))
    Y = 0.8 * X + rng.normal(scale=0.3, size=(n_subj, n_parcels))
    parcel_labels = [f"parcel{i}" for i in range(n_parcels)]
    subj_labels = [f"s{i}" for i in range(n_subj)]
    x_df = pd.DataFrame(X, index=subj_labels, columns=parcel_labels)
    y_df = pd.DataFrame(Y, index=subj_labels, columns=parcel_labels)

    out = correlate_within_region(
        x=x_df, y=y_df, parcellation=None, method="pearson",
        n_perm=200, seed=1, verbose=False,
    )
    res = out.get_within_region_correlations()
    assert res["stat"].shape == (1, n_parcels)
    assert res["mc_method"] == "step_maxT"  # new default
    assert res["p_corr"] is not None


def test_correlate_within_region_1d_y_covariate_matches_object_level(rng):
    # this used to crash: NiSpace.fit() has no notion of a subject-length
    # covariate, only NiSpace.correlate_within_region()'s X=/Y= overrides do --
    # the workflow function must fit on the 2D side and route the 1D side
    # through as a direct override, transparently to the caller
    n_subj, n_parcels = 12, 10
    X = rng.normal(size=(n_subj, n_parcels))
    yvec = rng.normal(size=n_subj)
    parcel_labels = [f"parcel{i}" for i in range(n_parcels)]
    subj_labels = [f"s{i}" for i in range(n_subj)]
    x_df = pd.DataFrame(X, index=subj_labels, columns=parcel_labels)
    yvec_s = pd.Series(yvec, index=subj_labels)

    out_wf = correlate_within_region(
        x=x_df, y=yvec_s, parcellation=None, method="pearson", n_perm=0, verbose=False,
    )
    rho_wf = out_wf.get_within_region_correlations(mc_method=None)["stat"]

    nsp_direct = NiSpace(x=x_df, y=x_df, parcellation=None, standardize=False,
                         n_proc=1, verbose=False)
    nsp_direct.fit()
    nsp_direct.correlate_within_region(Y=yvec_s, method="pearson", n_perm=0)
    rho_direct = nsp_direct.get_within_region_correlations(mc_method=None)["stat"]

    np.testing.assert_allclose(rho_wf.values, rho_direct.values, atol=1e-10)


@pytest.mark.parametrize("shape_as", ["dataframe_1col", "array_nx1"])
def test_correlate_within_region_column_shaped_covariate_matches_1d(rng, shape_as):
    # a (n_subjects, 1) DataFrame/array covariate (e.g. df[["age"]] instead of
    # df["age"]) must be treated identically to a true 1D vector, not routed
    # through fit() as if it were a single already-parcellated map
    n_subj, n_parcels = 12, 10
    X = rng.normal(size=(n_subj, n_parcels))
    yvec = rng.normal(size=n_subj)
    parcel_labels = [f"parcel{i}" for i in range(n_parcels)]
    subj_labels = [f"s{i}" for i in range(n_subj)]
    x_df = pd.DataFrame(X, index=subj_labels, columns=parcel_labels)

    if shape_as == "dataframe_1col":
        y_col = pd.DataFrame({"cov": yvec}, index=subj_labels)
    else:
        y_col = yvec.reshape(-1, 1)

    out_1d = correlate_within_region(
        x=x_df, y=pd.Series(yvec, index=subj_labels), parcellation=None,
        method="pearson", n_perm=0, verbose=False,
    )
    out_col = correlate_within_region(
        x=x_df, y=y_col, parcellation=None, method="pearson", n_perm=0, verbose=False,
    )
    rho_1d = out_1d.get_within_region_correlations(mc_method=None)["stat"]
    rho_col = out_col.get_within_region_correlations(mc_method=None)["stat"]
    np.testing.assert_allclose(rho_1d.values, rho_col.values, atol=1e-10)


def test_correlate_within_region_1d_x_covariate(rng):
    n_subj, n_parcels = 12, 10
    Y = rng.normal(size=(n_subj, n_parcels))
    xvec = rng.normal(size=n_subj)

    out = correlate_within_region(
        x=xvec, y=Y, parcellation=None, method="pearson", n_perm=0, verbose=False,
    )
    rho = out.get_within_region_correlations(mc_method=None)["stat"]
    assert rho.shape == (1, n_parcels)


def test_correlate_within_region_both_1d_raises(rng):
    xvec = rng.normal(size=12)
    with pytest.raises(ValueError):
        correlate_within_region(x=xvec, y=xvec, parcellation=None, verbose=False)


# ── xsea() ────────────────────────────────────────────────────────────────

def test_xsea_end_to_end(prefit_nispace_xsea):
    out = xsea(
        y=None, x=None, nispace_object=prefit_nispace_xsea,
        colocalization_method="pearson",
        permute_kwargs={"maps_method": "random"},
        n_perm=200, seed=1, plot=False, verbose=False,
    )
    coloc = out.get_colocalizations()
    assert set(coloc.columns) == {"setA", "setB"}
    p = out.get_p_values()
    assert ((p.to_numpy() >= 0) & (p.to_numpy() <= 1)).all()


def test_xsea_default_none_autoselects_weightedmean(prefit_nispace_xsea_weighted, caplog):
    with caplog.at_level("INFO"):
        out = xsea(
            y=None, x=None, nispace_object=prefit_nispace_xsea_weighted,
            colocalization_method="pearson",
            permute_kwargs={"maps_method": "random"},
            n_perm=50, seed=1, plot=False, verbose=True,
        )
    assert out._xsea_aggregation_method == "weightedmean"
    assert any("auto-selecting" in r.message for r in caplog.records)


def test_xsea_explicit_xsea_aggregation_method_overrides_auto_default(prefit_nispace_xsea_weighted):
    out = xsea(
        y=None, x=None, nispace_object=prefit_nispace_xsea_weighted,
        colocalization_method="pearson", xsea_aggregation_method="mean",
        permute_kwargs={"maps_method": "random"},
        n_perm=50, seed=1, plot=False, verbose=False,
    )
    assert out._xsea_aggregation_method == "mean"


# ── group_xsea() ──────────────────────────────────────────────────────────

def test_group_xsea_end_to_end(rng):
    n_parcels = 20
    genes_a, genes_b, n_per_group = 4, 6, 8
    parcel_labels = [f"parcel{i}" for i in range(n_parcels)]
    idx = pd.MultiIndex.from_tuples(
        [("setA", f"geneA{i}") for i in range(genes_a)]
        + [("setB", f"geneB{i}") for i in range(genes_b)],
        names=["set", "gene"],
    )
    X = rng.normal(size=(genes_a + genes_b, n_parcels))
    Y_a = rng.normal(size=(n_per_group, n_parcels))
    Y_b = Y_a + rng.normal(scale=0.3, size=(n_per_group, n_parcels)) + 1.0
    Y = np.vstack([Y_a, Y_b])
    groups = np.array(["a"] * n_per_group + ["b"] * n_per_group)
    x_df = pd.DataFrame(X, index=idx, columns=parcel_labels)
    y_df = pd.DataFrame(Y, index=[f"y{i}" for i in range(2 * n_per_group)], columns=parcel_labels)
    nsp = NiSpace(x=x_df, y=y_df, parcellation=None, standardize=False,
                  n_proc=1, verbose=False)
    nsp.fit()

    out = group_xsea(
        y=None, design=groups, nispace_object=nsp,
        colocalization_method="pearson", n_perm=200, seed=1, plot=False, verbose=False,
    )
    coloc = out.get_colocalizations()
    assert set(coloc.columns) == {"setA", "setB"}


def test_group_xsea_default_none_autoselects_weightedmean(rng):
    n_parcels = 20
    genes_a, genes_b, n_per_group = 4, 6, 8
    parcel_labels = [f"parcel{i}" for i in range(n_parcels)]
    idx = pd.MultiIndex.from_tuples(
        [("setA", f"geneA{i}", 1.0 + i) for i in range(genes_a)]
        + [("setB", f"geneB{i}", 1.0 + i) for i in range(genes_b)],
        names=["set", "gene", "weight"],
    )
    X = rng.normal(size=(genes_a + genes_b, n_parcels))
    Y_a = rng.normal(size=(n_per_group, n_parcels))
    Y_b = Y_a + rng.normal(scale=0.3, size=(n_per_group, n_parcels)) + 1.0
    Y = np.vstack([Y_a, Y_b])
    groups = np.array(["a"] * n_per_group + ["b"] * n_per_group)
    x_df = pd.DataFrame(X, index=idx, columns=parcel_labels)
    y_df = pd.DataFrame(Y, index=[f"y{i}" for i in range(2 * n_per_group)], columns=parcel_labels)
    nsp = NiSpace(x=x_df, y=y_df, parcellation=None, standardize=False,
                  n_proc=1, verbose=False)
    nsp.fit()

    out = group_xsea(
        y=None, design=groups, nispace_object=nsp,
        colocalization_method="pearson", n_perm=200, seed=1, plot=False, verbose=False,
    )
    assert out._xsea_aggregation_method == "weightedmean"


# ── nimare_colocalization() ───────────────────────────────────────────────

def test_nimare_colocalization_without_nimare_nulls_permutes_x(prefit_nispace):
    out = nimare_colocalization(
        y=None, nispace_object=prefit_nispace.copy(),
        colocalization_method="pearson",
        permute_kwargs={"maps_method": "random"},
        n_perm=200, seed=1, plot=False, verbose=False,
    )
    assert out._nulls["maps_null"].null_which == "X"


def test_nimare_colocalization_with_nimare_nulls_permutes_y(prefit_nispace, rng):
    n_parcels = prefit_nispace._X.shape[1]
    nimare_nulls = {"y0": rng.normal(size=(200, n_parcels))}
    out = nimare_colocalization(
        y=None, nispace_object=prefit_nispace.copy(),
        colocalization_method="pearson",
        nimare_nulls=nimare_nulls,
        n_perm=200, seed=1, plot=False, verbose=False,
    )
    assert out._nulls["maps_null"].null_which == "Y"


def test_nimare_colocalization_background_value_y_false_default_applies_on_fit(rng):
    """`nimare_colocalization()` sets `fit_kwargs.setdefault("background_value",
    {"y": False})` (see workflows.py) so a genuinely all-zero Y parcel (e.g. "no
    activation" in an ALE map) survives as real 0.0 rather than being excluded as
    background. Every other nimare_colocalization/nimare_xsea test in this file
    uses an already-fitted `nispace_object=`, which bypasses `_workflow_base`'s
    `nsp.fit(**fit_kwargs)` call entirely (see module docstring) -- so none of
    them actually exercise this default. This test deliberately builds a fresh,
    unfitted NiSpace via raw synthetic images + a fake non-brain-shaped
    parcellation (mirroring tests/test_parcellate_background.py's fixtures) so
    `nispace_object=None` forces `_workflow_base` to call `.fit()` for real.

    Uses 20 parcels (not 3, like test_parcellate_background.py's fixtures) --
    with only 3 points, this workflow's default permutation ("random" nulls,
    n_perm draws recorrelated against fixed Y) has a real chance of a null
    landing at Pearson r==1 by coincidence, tripping colocalize.py's
    r_equal_one="raise" guard and failing the test for reasons unrelated to
    background handling. 20 points avoids that degeneracy. Per-parcel X values
    get tiny jitter so no whole parcel coincidentally equals the tiny synthetic
    volume's auto-detected border background value (a real collision risk with
    uniform per-parcel constants, see project_parcellation_bg_handling memory)."""
    affine = np.eye(4)
    n_parcels = 20
    shape = (n_parcels, 2, 2)  # 4 voxels per parcel

    def _parc_img():
        arr = np.zeros(shape)
        for i in range(n_parcels):
            arr[i] = i + 1
        return nib.Nifti1Image(arr, affine)

    bg_parcel_idx = 5  # 0-based; label bg_parcel_idx+1 -- genuine "no activation" 0.0

    x_arr = np.zeros(shape)
    for i in range(n_parcels):
        x_arr[i] = rng.normal(loc=i, scale=0.01, size=(2, 2))

    y_arr = np.zeros(shape)
    y_means = rng.normal(size=n_parcels)
    y_means[bg_parcel_idx] = 0.0
    for i in range(n_parcels):
        y_arr[i] = y_means[i]

    out = nimare_colocalization(
        y=[nib.Nifti1Image(y_arr, affine)],
        x=[nib.Nifti1Image(x_arr, affine)],
        parcellation=_parc_img(), parcellation_space="MNI152NLin6Asym",
        parcellation_labels=[f"p{i + 1}" for i in range(n_parcels)],
        data_space="MNI152NLin6Asym",
        colocalization_method="pearson",
        permute_kwargs={"maps_method": "random"},
        n_perm=20, seed=1, plot=False, verbose=False,
        nispace_object=None,
    )
    Y = out.get_y()
    assert Y.shape[1] == n_parcels
    assert Y.iloc[0, bg_parcel_idx] == 0.0  # stayed real 0.0, not NaN'd out as background


# ── nimare_xsea() ─────────────────────────────────────────────────────────

def test_nimare_xsea_end_to_end(prefit_nispace_xsea):
    out = nimare_xsea(
        y=None, nispace_object=prefit_nispace_xsea,
        colocalization_method="pearson",
        permute_kwargs={"maps_method": "random"},
        n_perm=200, seed=1, plot=False, verbose=False,
    )
    coloc = out.get_colocalizations()
    assert set(coloc.columns) == {"setA", "setB"}


# ── X collection set-size default: XSEA workflows only ───────────────────

class _StopAfterFetch(Exception):
    pass


def _fetch_x_kwargs_seen(monkeypatch, workflow, **kwargs):
    """Run `workflow` with x="PET" up to the X fetch; return the fetch_reference kwargs."""
    import nispace.workflows as wf_mod
    seen = {}

    def fake_fetch_reference(**kw):
        seen.update(kw)
        raise _StopAfterFetch

    monkeypatch.setattr(wf_mod, "fetch_reference", fake_fetch_reference)
    # XSEA first checks that the collection has sets: a set collection, offline
    monkeypatch.setattr(wf_mod, "fetch_collection",
                        lambda *a, **k: pd.DataFrame({"set": ["s"], "map": ["m"]}))
    with pytest.raises(_StopAfterFetch):
        workflow(y=pd.DataFrame(np.zeros((1, 3))), x="PET", plot=False, verbose=False, **kwargs)
    return seen


@pytest.mark.parametrize("workflow,kwargs", [
    (colocalization, {}),
    (group_colocalization, {"design": [0]}),
    (paired_colocalization, {}),
])
def test_non_xsea_workflows_keep_single_map_sets(monkeypatch, workflow, kwargs):
    # PET's default collection groups maps into sets; single-map sets (e.g. H3) must survive
    seen = _fetch_x_kwargs_seen(monkeypatch, workflow, **kwargs)
    assert seen["collection"] is not None
    assert "set_size_range" not in seen


@pytest.mark.parametrize("workflow,kwargs", [
    (xsea, {}),
    (group_xsea, {"design": [0]}),
    (colocalization, {"colocalize_kwargs": {"xsea": True}}),
])
def test_xsea_workflows_drop_single_map_sets(monkeypatch, workflow, kwargs):
    seen = _fetch_x_kwargs_seen(monkeypatch, workflow, **kwargs)
    assert seen["set_size_range"] == (2, None)


def test_xsea_set_size_range_overridable(monkeypatch):
    seen = _fetch_x_kwargs_seen(monkeypatch, xsea, fetch_x_kwargs={"set_size_range": (5, None)})
    assert seen["set_size_range"] == (5, None)


# ── default collection: flat for plain analyses, set collection for XSEA ──

@pytest.fixture
def _mock_pet_defaults(monkeypatch):
    import nispace.workflows as wf_mod
    monkeypatch.setitem(wf_mod.reference_lib["pet"], "default_collection", "FlatDefault")
    monkeypatch.setitem(wf_mod.reference_lib["pet"], "default_set_collection", "SetDefault")
    return wf_mod.reference_lib["pet"]


@pytest.mark.parametrize("workflow,kwargs", [
    (colocalization, {}),
    (group_colocalization, {"design": [0]}),
    (paired_colocalization, {}),
])
def test_plain_workflows_use_default_collection(monkeypatch, _mock_pet_defaults, workflow, kwargs):
    assert _fetch_x_kwargs_seen(monkeypatch, workflow, **kwargs)["collection"] == "FlatDefault"


@pytest.mark.parametrize("workflow,kwargs", [
    (xsea, {}),
    (group_xsea, {"design": [0]}),
    (colocalization, {"colocalize_kwargs": {"xsea": True}}),
])
def test_xsea_workflows_use_default_set_collection(monkeypatch, _mock_pet_defaults, workflow,
                                                   kwargs):
    assert _fetch_x_kwargs_seen(monkeypatch, workflow, **kwargs)["collection"] == "SetDefault"


def test_xsea_falls_back_to_default_collection(monkeypatch, _mock_pet_defaults):
    monkeypatch.delitem(_mock_pet_defaults, "default_set_collection")
    assert _fetch_x_kwargs_seen(monkeypatch, xsea)["collection"] == "FlatDefault"


def test_explicit_x_collection_wins(monkeypatch, _mock_pet_defaults):
    assert _fetch_x_kwargs_seen(monkeypatch, xsea, x_collection="Mine")["collection"] == "Mine"


def test_pet_library_defaults():
    """0.1.0: PET defaults are OnePerTarget (flat) / OnePerTarget-Sets; legacy collections
    (UniqueTracers, UniqueTracerSets, AllTargetSets) are gone."""
    from nispace.datasets import reference_lib
    pet = reference_lib["pet"]
    assert pet["default_collection"] == "OnePerTarget"
    assert pet["default_set_collection"] == "OnePerTarget-Sets"
    assert {"OnePerTarget", "OnePerTarget-Sets"} <= set(pet["collection"])
    assert not {"UniqueTracers", "UniqueTracerSets", "AllTargetSets"} & set(pet["collection"])


def test_group_colocalization_memmap_path(rng, tmp_path):
    n_x, n_parcels, n_per_group = 2, 20, 8
    X = rng.normal(size=(n_x, n_parcels))
    Y = rng.normal(size=(2 * n_per_group, n_parcels))
    design = np.array(["control"] * n_per_group + ["patient"] * n_per_group)
    parcel_labels = [f"parcel{i}" for i in range(n_parcels)]
    x_df = pd.DataFrame(X, index=[f"x{i}" for i in range(n_x)], columns=parcel_labels)
    y_df = pd.DataFrame(Y, index=[f"y{i}" for i in range(2 * n_per_group)], columns=parcel_labels)
    p = {}
    for mm in [None, tmp_path / "groups.npy"]:
        nsp = NiSpace(x=x_df, y=y_df, parcellation=None, standardize=False,
                      n_proc=1, verbose=False)
        nsp.fit()
        nsp = group_colocalization(
            y=None, design=design, nispace_object=nsp,
            comparison_method="hedges(patient,control)", colocalization_method="pearson",
            n_perm=100, seed=1, plot=False, verbose=False,
            memmap_path=mm,
        )
        p[mm is None] = nsp.get_p_values()
    assert nsp._nulls["groups_null"].is_memmap
    pd.testing.assert_frame_equal(p[True], p[False])


def _covariate_design_data(rng, paired=False):
    n_x, n_parcels, n_per_group = 2, 20, 8
    cols = [f"parcel{i}" for i in range(n_parcels)]
    x_df = pd.DataFrame(rng.normal(size=(n_x, n_parcels)), columns=cols)
    y_df = pd.DataFrame(rng.normal(size=(2 * n_per_group, n_parcels)), columns=cols)
    nsp = NiSpace(x=x_df, y=y_df, parcellation=None, standardize=False,
                  n_proc=1, verbose=False)
    nsp.fit()
    design = pd.DataFrame({"groups": ["pre"] * n_per_group + ["post"] * n_per_group})
    if paired:
        design["subjects"] = list(range(n_per_group)) * 2         # integer subject IDs
    design["motion"] = rng.normal(size=2 * n_per_group) + (design["groups"] == "post")
    return nsp, design


def test_group_colocalization_covariates_freedman_lane_shared_with_compare(rng, caplog):
    import logging
    nsp, design = _covariate_design_data(rng)
    with caplog.at_level(logging.INFO, logger="nispace"):
        nsp = group_colocalization(
            y=None, design=design, nispace_object=nsp,
            comparison_method="hedges(post,pre)", colocalization_method="pearson",
            n_perm=100, seed=1, plot=False, plot_design_between=False, verbose=True,
        )
    assert "Freedman-Lane group permutation" in caplog.text
    cached = nsp._nulls["groups_null"]
    nsp.compare_within_region(verbose=False)
    assert nsp._nulls["groups_null"] is cached


def test_group_colocalization_paired_integer_subjects_are_categorical(rng):
    nsp, design = _covariate_design_data(rng, paired=True)
    nsp = group_colocalization(
        y=None, design=design, nispace_object=nsp, dependent=True,
        comparison_method="pairedcohen(post,pre)", colocalization_method="pearson",
        n_perm=20, seed=1, plot=False, plot_design_between=False, verbose=False,
    )
    # protected: 1 group indicator + 7 subject indicators (not one numeric subject column)
    assert nsp._clean_y_between_steps[0]["protect"].shape[1] == 8


def test_xsea_collection_without_sets_raises(monkeypatch):
    import nispace.workflows as wf_mod
    monkeypatch.setattr(wf_mod, "fetch_collection",
                        lambda *a, **k: pd.DataFrame({"map": ["m1", "m2"]}))
    with pytest.raises(ValueError, match="XSEA needs a collection with sets.*OnePerTarget-Sets"):
        xsea(y=pd.DataFrame(np.zeros((1, 3))), x="PET", x_collection="Flat", plot=False,
             verbose=False)


def test_workflow_unknown_reference_dataset_raises():
    """Used to log an error and continue with the string as data."""
    from nispace import colocalization
    with pytest.raises(ValueError, match="must be a reference dataset"):
        colocalization(x="not_a_dataset", y=np.zeros((1, 24)), n_perm=0, plot=False,
                       verbose=False)


def test_workflow_without_y_raises():
    """Used to log an error and fail later with an unrelated message."""
    from nispace import colocalization
    with pytest.raises(ValueError, match="You must provide 'y' data"):
        colocalization(x=pd.DataFrame(np.zeros((2, 24))), y=None, n_perm=0, plot=False,
                       verbose=False)


# --- data inputs together with a nispace_object -----------------------------------------------

@pytest.mark.parametrize("given", [{"y": "y"}, {"x": "mRNA"}, {"z": "gm"}, {"x_collection": "All"}])
def test_workflow_data_with_nispace_object_raises(prefit_nispace, given):
    """The object's data are used: data given as well used to be ignored (logged)."""
    kwargs = {"y": None} | {k: (np.zeros((1, 50)) if v == "y" else v) for k, v in given.items()}
    with pytest.raises(TypeError, match=f"{next(iter(given))} would have no effect"):
        colocalization(nispace_object=prefit_nispace, n_perm=0, plot=False, verbose=False,
                       **kwargs)


def test_xsea_x_background_without_permute_sets_raises(prefit_nispace):
    """Used to be ignored."""
    with pytest.raises(TypeError, match="permute_sets=True"):
        xsea(y=None, nispace_object=prefit_nispace, x_background=np.zeros((3, 50)),
             n_perm=0, plot=False, verbose=False)


def test_correlate_within_region_maps_with_nispace_object_raise(prefit_nispace):
    """Map data next to a nispace_object used to be ignored."""
    with pytest.raises(TypeError, match="map data in x"):
        correlate_within_region(x=np.zeros((3, 50)), y=None, nispace_object=prefit_nispace,
                                n_perm=0, verbose=False)


def test_workflow_normalize_error_propagates(prefit_nispace, monkeypatch):
    """An error in normalize_colocalizations() used to be logged as a warning."""
    def _fail(self, *args, **kwargs):
        raise RuntimeError("normalize failed")
    monkeypatch.setattr(NiSpace, "normalize_colocalizations", _fail)
    with pytest.raises(RuntimeError, match="normalize failed"):
        colocalization(y=None, nispace_object=prefit_nispace, colocalization_method="pearson",
                       n_perm=20, permute_kwargs={"maps_method": "random"}, seed=1,
                       plot=False, verbose=False)
