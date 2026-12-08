"""B9 (0.1.0): unknown or inapplicable keyword options raise instead of being ignored.

Every check here must fire before any expensive work (null maps, colocalizations), so the
tests run on small synthetic data without a parcellation.
"""

import logging

import numpy as np
import pandas as pd
import pytest

from nispace.utils.utils import _check_kwargs

lgr = logging.getLogger("nispace")


def _index_dist_mat(n):
    idx = np.arange(n, dtype=float)
    return np.abs(idx[:, None] - idx[None, :]) + np.eye(n)


def _dm(nsp):
    return _index_dist_mat(nsp._X.shape[1])


# ── helper ────────────────────────────────────────────────────────────────────

def test_check_kwargs_message():
    _check_kwargs(lgr, {"a": 1}, {"a", "b"}, "f()")  # known keys pass
    with pytest.raises(TypeError, match=r"f\(\) got unexpected keyword argument\(s\): "
                                        r"'maps_n_component' \(did you mean 'maps_n_components'\?\)"):
        _check_kwargs(lgr, {"n_component": 1}, {"n_components", "joint"}, "f()", prefix="maps_")
    with pytest.raises(TypeError, match="accepts no further options"):
        _check_kwargs(lgr, {"x": 1}, set(), "g()")
    with pytest.raises(TypeError, match="did you mean 'parcellation'"):
        _check_kwargs(lgr, {"parcelation": 1}, set(), "NiSpace()", signature=["parcellation"])


def test_nispace_init_suggests_parameter():
    from nispace import NiSpace
    with pytest.raises(TypeError, match="did you mean 'parcellation'"):
        NiSpace(x=pd.DataFrame(np.ones((1, 3))), parcelation="x")


# ── colocalize() ──────────────────────────────────────────────────────────────

@pytest.mark.parametrize("method", ["pearson", "spearman", "slr", "mlr", "dominance", "pls",
                                    "pcr", "mi", "lasso", "ridge", "elasticnet"])
def test_colocalize_unknown_option_raises(synthetic_nispace, method):
    with pytest.raises(TypeError, match=rf"colocalize\(method='{method}'\) got unexpected"):
        synthetic_nispace.colocalize(method=method, not_an_option=1, verbose=False)


@pytest.mark.parametrize("method,key", [("pearson", "n_components"), ("pearson", "adj_r2"),
                                        ("mlr", "r_to_z"), ("pls", "mlr_individual"),
                                        ("ridge", "l1_ratio")])
def test_colocalize_option_of_other_method_raises(synthetic_nispace, method, key):
    with pytest.raises(TypeError, match=f"'{key}'"):
        synthetic_nispace.colocalize(method=method, **{key: 1}, verbose=False)


@pytest.mark.parametrize("method,kw", [("pearson", {"r_to_z": False}),
                                       ("mlr", {"mlr_individual": True, "adj_r2": False}),
                                       ("pls", {"n_components": 1}),
                                       ("mi", {"n_neighbors": 2})])
def test_colocalize_valid_options_pass(synthetic_nispace, method, kw):
    synthetic_nispace.colocalize(method=method, **kw, verbose=False)
    stored = synthetic_nispace._coloc_kwargs_by_method[method]
    assert all(stored[k] == v for k, v in kw.items())


def test_colocalize_dist_mat_kwargs_only_for_regularized(synthetic_nispace):
    dmk = {"parcel_train_pct": 0.5}
    with pytest.raises(TypeError, match="only used by the regularized"):
        synthetic_nispace.colocalize(method="pearson", dist_mat_kwargs=dmk, verbose=False)
    with pytest.raises(TypeError, match="did you mean 'parcel_train_pct'"):
        synthetic_nispace.colocalize(method="lasso", dist_mat_kwargs={"parcel_train_pc": 0.5},
                                     verbose=False)
    assert dmk == {"parcel_train_pct": 0.5}  # never mutated


# ── permute() ─────────────────────────────────────────────────────────────────

def test_permute_unknown_coloc_option_raises(synthetic_nispace):
    with pytest.raises(TypeError, match=r"permute\(method='pearson'\) got unexpected.*'n_perms'"):
        synthetic_nispace.permute(what="maps", method="pearson", n_perm=5, n_perms=10,
                                  dist_mat=_dm(synthetic_nispace), verbose=False)


def test_permute_maps_option_typo_raises(synthetic_nispace):
    synthetic_nispace.colocalize(method="pearson", verbose=False)
    with pytest.raises(TypeError, match="maps_options.*did you mean 'n_components'"):
        synthetic_nispace.permute(what="maps", n_perm=5, maps_method="moran",
                                  maps_options={"n_component": 5},
                                  dist_mat=_dm(synthetic_nispace), verbose=False)


@pytest.mark.parametrize("maps_method", ["random", "burt2018"])
def test_permute_maps_option_of_other_null_method_raises(synthetic_nispace, maps_method):
    synthetic_nispace.colocalize(method="pearson", verbose=False)
    with pytest.raises(TypeError, match="'n_components'"):
        synthetic_nispace.permute(what="maps", n_perm=5, maps_method=maps_method,
                                  maps_options={"n_components": 5},
                                  dist_mat=_dm(synthetic_nispace), verbose=False)


def test_permute_options_need_their_mode(synthetic_nispace):
    synthetic_nispace.colocalize(method="pearson", verbose=False)
    with pytest.raises(TypeError, match="only apply when what includes 'groups'"):
        synthetic_nispace.permute(what="maps", n_perm=5, groups_strategy="draw",
                                  dist_mat=_dm(synthetic_nispace), verbose=False)
    with pytest.raises(TypeError, match="did you mean 'groups_strategy'"):
        synthetic_nispace.permute(what="maps", n_perm=5, groups_strategi="draw",
                                  dist_mat=_dm(synthetic_nispace), verbose=False)


def test_permute_maps_options_without_effect_raise(synthetic_nispace):
    nsp = synthetic_nispace
    nsp.colocalize(method="pearson", verbose=False)
    nulls = {x: np.zeros((5, nsp._X.shape[1])) for x in nsp._X.index}
    with pytest.raises(TypeError, match="maps_nulls are given"):
        nsp.permute(what="maps", n_perm=5, maps_nulls=nulls,
                    maps_options={"n_components": 5}, verbose=False)
    with pytest.raises(TypeError, match="dist_mat is given"):
        nsp.permute(what="maps", n_perm=5, maps_method="moran", dist_mat=_dm(nsp),
                    maps_options={"centroids": True}, verbose=False)
    with pytest.raises(TypeError, match="must be a dict"):
        nsp.permute(what="maps", n_perm=5, maps_options=["n_components"], verbose=False)


def test_permute_flat_maps_options_deprecated(synthetic_nispace, caplog):
    """0.1.0b3 flat maps_*/distmat_* keys still work until 0.2.0, with a warning."""
    nsp = synthetic_nispace
    nsp.colocalize(method="pearson", verbose=False)
    dm = _dm(nsp)
    kw = dict(what="maps", n_perm=5, maps_method="moran", dist_mat=dm, seed=1, store=False,
              verbose=False)
    with caplog.at_level(logging.WARNING, logger="nispace"):
        p_old = nsp.permute(**kw, maps_n_components=3, maps_procedure="singleton")[0]
    assert "maps_n_components=...) is deprecated" in caplog.text
    assert "removed in NiSpace 0.2.0" in caplog.text
    p_new = nsp.permute(**kw, maps_options={"n_components": 3, "procedure": "singleton"})[0]
    pd.testing.assert_frame_equal(p_old, p_new)
    p_default = nsp.permute(**kw)[0]
    assert not p_default.equals(p_new)  # the option took effect
    with pytest.raises(TypeError, match="'n_components' twice"):
        nsp.permute(**kw, maps_n_components=3, maps_options={"n_components": 3})
    with pytest.raises(TypeError, match="'centroids' twice"):
        nsp.permute(**kw, maps_centroids=True, distmat_centroids=True)
    with pytest.raises(TypeError, match="distmat_force_generate.*removed"):
        nsp.permute(**kw, distmat_force_generate=True)


def test_permute_coloc_options_deprecated(synthetic_nispace, caplog):
    with caplog.at_level(logging.WARNING, logger="nispace"):
        synthetic_nispace.permute(what="maps", method="pearson", n_perm=5, r_to_z=False,
                                  maps_method="random", seed=1, verbose=False)
    assert "Colocalization options in permute() (r_to_z) are deprecated" in caplog.text


def test_get_dist_mat_options(synthetic_nispace, monkeypatch):
    """centroids/parc_resample are never silently ignored: a precomputed distance matrix
    raises, a computed one is recomputed when the options change."""
    import nispace.api as api
    nsp = synthetic_nispace
    nsp._parc_dist_mat["null_maps"] = _dm(nsp)  # precomputed (parcellation or user)
    assert nsp._get_dist_mat("null_maps") is nsp._parc_dist_mat["null_maps"]
    with pytest.raises(TypeError, match="precomputed"):
        nsp._get_dist_mat("null_maps", centroids=True)

    calls = []
    monkeypatch.setattr(api, "get_distance_matrix",
                        lambda **kw: calls.append((kw["centroids"], kw["parc_resample"]))
                        or np.full((2, 2), float(len(calls))))

    class _Parc:  # minimal stand-in: _get_dist_mat only needs the null-space image
        _hemi_dict = {"MNI": None}
        def get_null_space(self): return ("MNI", "moran")
        def _ensure_image_loaded(self, space): pass
        def get_image(self, space): return None
        def get_hemi(self, space): return ["L", "R"]
    monkeypatch.setattr(nsp, "_parc", _Parc())
    nsp._parc_dist_mat["null_maps"] = None
    nsp._get_dist_mat("null_maps")
    nsp._get_dist_mat("null_maps")  # reused
    nsp._get_dist_mat("null_maps", centroids=True)  # recomputed
    nsp._get_dist_mat("null_maps", centroids=True, parc_resample=2)  # same options: reused
    nsp._get_dist_mat("null_maps")  # back to the defaults: recomputed
    assert calls == [(False, 2), (True, 2), (False, 2)]


def test_permute_groups_rejects_maps_options(rng):
    from nispace import NiSpace
    cols = [f"p{i}" for i in range(20)]
    nsp = NiSpace(x=pd.DataFrame(rng.normal(size=(2, 20)), columns=cols),
                  y=pd.DataFrame(rng.normal(size=(16, 20)), columns=cols),
                  parcellation=None, standardize=False, n_proc=1, verbose=False).fit()
    nsp.colocalize(method="pearson", Y_transform="hedges(b,a)",
                   groups=np.array(["a"] * 8 + ["b"] * 8), verbose=False)
    with pytest.raises(TypeError, match="only apply when what includes 'maps'"):
        nsp.permute(what="groups", n_perm=5, maps_options={"use_existing": False},
                    verbose=False)


def test_permute_groups_after_transform_points_to_transform_y(rng):
    # groups= in permute() only matters when permute() runs transform_y() itself; after
    # colocalize() the labels from transform_y() are used, so passing them raises and the
    # message names transform_y() (not colocalize(), where they would also do nothing)
    from nispace import NiSpace
    cols = [f"p{i}" for i in range(20)]
    groups = np.array(["a"] * 8 + ["b"] * 8)
    nsp = NiSpace(x=pd.DataFrame(rng.normal(size=(2, 20)), columns=cols),
                  y=pd.DataFrame(rng.normal(size=(16, 20)), columns=cols),
                  parcellation=None, standardize=False, n_proc=1, verbose=False).fit()
    nsp.transform_y("hedges(a,b)", groups=groups, verbose=False)
    nsp.colocalize(method="pearson", verbose=False)
    with pytest.raises(ValueError, match=r"\['groups'\].*transform_y\(\) itself"):
        nsp.permute(what="groups", groups=groups, n_perm=5, verbose=False)
    nsp.permute(what="groups", n_perm=5, seed=1, verbose=False)


def test_permute_pasta_option_typo_raises(synthetic_nispace):
    synthetic_nispace.colocalize(method="pearson", verbose=False)
    with pytest.raises(TypeError, match=r"permute\(maps_method='pasta'.*did you mean 'nugget'"):
        synthetic_nispace.permute(what="maps", maps_method="pasta", maps_options={"nuget": True},
                                  verbose=False)


def test_permute_coloc_options_after_colocalize(synthetic_nispace):
    nsp = synthetic_nispace
    dm = _index_dist_mat(nsp._X.shape[1])
    nsp.colocalize(method="pearson", r_to_z=False, verbose=False)
    with pytest.raises(ValueError, match=r"already run.*\['r_to_z'\]"):
        nsp.permute(what="maps", method="pearson", n_perm=5, r_to_z=True, dist_mat=dm,
                    verbose=False)
    # the stored value is accepted (it is what permute() tests anyway)
    nsp.permute(what="maps", method="pearson", n_perm=5, r_to_z=False, dist_mat=dm,
                maps_method="random", seed=1, verbose=False)


def test_permute_autorun_colocalize_keeps_rank(synthetic_nispace):
    nsp = synthetic_nispace
    nsp.permute(what="maps", method="pearson", n_perm=5, rank=True, maps_method="random",
                seed=1, verbose=False)
    assert nsp._coloc_kwargs_by_method["pearson"]["rank"] is True


def test_permute_changed_null_options_regenerate(synthetic_nispace, caplog):
    nsp = synthetic_nispace
    dm = _index_dist_mat(nsp._X.shape[1])
    nsp.colocalize(method="pearson", verbose=False)
    kw = dict(what="maps", n_perm=5, maps_method="moran", dist_mat=dm, seed=1, verbose=False)
    nsp.permute(**kw, maps_options={"n_components": 5})
    first = nsp._nulls["maps_null"]
    with caplog.at_level(logging.WARNING, logger="nispace"):
        nsp.permute(**kw, maps_options={"n_components": 5})
    assert "options changed" not in caplog.text
    with caplog.at_level(logging.WARNING, logger="nispace"):
        nsp.permute(**kw, maps_options={"n_components": 3})
    assert "Null-map generation options changed" in caplog.text
    assert nsp._nulls["maps_null"] is not first
    assert nsp._nulls["maps_null"].null_options["n_components"] == 3


# ── nulls ─────────────────────────────────────────────────────────────────────

def test_generate_null_maps_options(rng):
    from nispace.nulls import generate_null_maps, nulls_moran
    data = rng.normal(size=(2, 12))
    dm = _index_dist_mat(12)
    common = dict(data=data, parcellation=None, dist_mat=dm, n_nulls=3, seed=0, verbose=False)
    with pytest.raises(TypeError, match="did you mean 'n_components'"):
        generate_null_maps("moran", n_component=3, **common)
    with pytest.raises(TypeError, match="accepts no further options"):
        generate_null_maps("random", n_components=3, **common)
    # cx+sc: a key of either method is accepted and only passed to that method (random
    # takes no options and used to fail on any)
    nm, _ = generate_null_maps(("random", "moran"), parc_idc_sc=np.arange(8, 12),
                               n_components=2, **common)
    assert nm.data.shape == (2, 3, 12)
    with pytest.raises(TypeError, match="did you mean 'n_components'"):
        nulls_moran(data[0], dm, n_nulls=2, n_component=3)


def test_pasta_p_option_typo_raises(rng):
    from nispace.stats.pasta import pasta_p
    X, Y = rng.normal(size=(1, 10)), rng.normal(size=(1, 10))
    with pytest.raises(TypeError, match=r"pasta_p\(\).*did you mean 'nugget'"):
        pasta_p(X, Y, rng.normal(size=(10, 3)), nuget=True)


# ── forwarded to explicit signatures (Python raises) ─────────────────────────

def test_forwarding_methods_raise(synthetic_nispace):
    nsp = synthetic_nispace
    with pytest.raises(TypeError):
        nsp.fit(not_an_option=1)
    nsp.colocalize(method="pearson", verbose=False)
    with pytest.raises(TypeError):
        nsp.get_normalized_colocalizations(not_an_option=1)
    nsp.permute(what="maps", maps_method="random", n_perm=5, seed=1, verbose=False)
    nsp.correct_p(mc_method="fdr_bh", verbose=False)
    with pytest.raises(TypeError):
        nsp.get_corrected_p_values(not_an_option=1)


def test_transform_unknown_option_raises():
    from nispace.transform import transform
    with pytest.raises(TypeError):
        transform(np.zeros(10), "fsLR", "fsaverage", not_an_option=1)


def test_workflow_kwargs_dicts_validated_and_not_mutated(toy_regression):
    from nispace import colocalization
    X, Y, _, _ = toy_regression
    cols = [f"p{i}" for i in range(X.shape[1])]
    x = pd.DataFrame(X, index=[f"x{i}" for i in range(len(X))], columns=cols)
    y = pd.DataFrame(Y, index=[f"y{i}" for i in range(len(Y))], columns=cols)
    ckw = {"xsea": False, "n_component": 2}
    with pytest.raises(TypeError, match="colocalize"):
        colocalization(y, x=x, parcellation=None, colocalization_method="pearson", n_perm=0,
                       plot=False, verbose=False, colocalize_kwargs=ckw)
    assert ckw == {"xsea": False, "n_component": 2}


def _xy(toy_regression):
    X, Y, _, _ = toy_regression
    cols = [f"p{i}" for i in range(X.shape[1])]
    return (pd.DataFrame(X, index=[f"x{i}" for i in range(len(X))], columns=cols),
            pd.DataFrame(Y, index=[f"y{i}" for i in range(len(Y))], columns=cols))


_WF = dict(parcellation=None, colocalization_method="pearson", verbose=False)


@pytest.mark.parametrize("kw,match", [
    # duplicates of workflow parameters (#46: the dict used to win silently)
    (dict(permute_kwargs={"n_perm": 5}), r"permute_kwargs\['n_perm'\] duplicates the workflow "
                                         r"parameter 'n_perm'"),
    (dict(correct_p_kwargs={"mc_method": "bonferroni"}), "parameter 'mc_method'"),
    (dict(colocalize_kwargs={"method": "spearman"}), "parameter 'colocalization_method'"),
    (dict(init_kwargs={"seed": 1}), "parameter 'seed'"),
    (dict(clean_y_kwargs={"covariates_between": np.zeros(4)}, y_covariates=np.zeros(4)),
     "parameter 'y_covariates'"),
    # set by the workflow
    (dict(permute_kwargs={"what": "groups"}), r"permute_kwargs\['what'\] is set by the workflow"),
    # steps that do not run
    (dict(permute_kwargs={"maps_method": "random"}, n_perm=0), "no effect: n_perm=0"),
    (dict(plot_kwargs={"fontsize": 8}, plot=False), "no effect: plot=False"),
    (dict(clean_y_kwargs={"how": "between"}), "no effect: y_covariates is None"),
    (dict(fetch_x_kwargs={"collection": "x"}), "x is not the name of a reference dataset"),
    # options of the wrong step / method
    (dict(permute_kwargs={"rank": True}), "Colocalization options go in colocalize_kwargs"),
    (dict(colocalize_kwargs={"n_components": 2}), r"colocalize_kwargs=\.\.\.\).*'n_components'"),
])
def test_workflow_step_dicts(toy_regression, kw, match):
    from nispace import colocalization
    x, y = _xy(toy_regression)
    kw = {"n_perm": 5, "plot": True} | kw
    with pytest.raises(TypeError, match=match):
        colocalization(y, x=x, **_WF, **kw)


def test_workflow_step_dicts_checked_before_fetching_data(toy_regression, monkeypatch):
    import nispace.workflows as wf
    _, y = _xy(toy_regression)
    monkeypatch.setattr(wf, "fetch_reference", lambda **kw: pytest.fail("data were fetched"))
    with pytest.raises(TypeError, match="parameter 'n_perm'"):
        wf.colocalization(y, x="PET", permute_kwargs={"n_perm": 5}, **_WF)


def test_workflow_step_dicts_nispace_object(synthetic_nispace):
    from nispace import colocalization
    with pytest.raises(TypeError, match="init_kwargs would have no effect: nispace_object"):
        colocalization(None, nispace_object=synthetic_nispace, init_kwargs={"dtype": "float64"},
                       n_perm=0, plot=False, **_WF)
    with pytest.raises(TypeError, match="fit_kwargs would have no effect.*already fitted"):
        colocalization(None, nispace_object=synthetic_nispace, fit_kwargs={"drop_nan": True},
                       n_perm=0, plot=False, **_WF)


def test_group_workflow_step_dicts(toy_regression):
    from nispace import group_colocalization
    x, y = _xy(toy_regression)
    design = ["a", "b"] * (len(y) // 2)
    kw = dict(x=x, n_perm=5, plot=False, **_WF)
    with pytest.raises(TypeError, match="set by the workflow"):
        group_colocalization(y, design, permute_kwargs={"what": "maps"}, **kw)
    with pytest.raises(TypeError, match="parameter 'dependent'"):
        group_colocalization(y, design, permute_kwargs={"groups_dependent": True}, **kw)
    with pytest.raises(TypeError, match="parameter 'comparison_method'"):
        group_colocalization(y, design, transform_y_kwargs={"transform": "cohen(a,b)"}, **kw)
    with pytest.raises(TypeError, match="no effect: design has no covariate columns"):
        group_colocalization(y, design, clean_y_kwargs={"how": "between"}, **kw)


def test_xsea_workflow_step_dicts(toy_regression):
    """Wrapper workflows check the user's dicts; their own defaults (xsea=True, what=...) pass."""
    from nispace import xsea
    x, y = _xy(toy_regression)
    kw = dict(x=x, n_perm=5, plot=False, **_WF)
    with pytest.raises(TypeError, match="parameter 'xsea_aggregation_method'"):
        xsea(y, colocalize_kwargs={"xsea_aggregation_method": "mean"}, **kw)
    with pytest.raises(TypeError, match="parameter 'permute_sets'"):
        xsea(y, permute_kwargs={"what": "sets"}, **kw)


def test_paired_and_within_region_workflow_step_dicts(toy_regression):
    from nispace import paired_colocalization, correlate_within_region
    x, y = _xy(toy_regression)
    y = y.iloc[:len(x)]
    with pytest.raises(TypeError, match="parameter 'pooled_p'"):
        paired_colocalization(y, x, permute_kwargs={"pooled_p": "median"}, n_perm=5,
                              plot=False, **_WF)
    with pytest.raises(TypeError, match="parameter 'n_perm'"):
        correlate_within_region(x, y, parcellation=None, correlate_kwargs={"n_perm": 5},
                                verbose=False)


def test_workflow_forwards_seed(toy_regression):
    from nispace import colocalization
    x, y = _xy(toy_regression)
    nsp = colocalization(y, x=x, n_perm=0, plot=False, seed=7, **_WF)
    assert nsp._seed == 7


def test_get_file_rejects_unknown_keys(tmp_path):
    from nispace.utils.utils_datasets import get_file
    with pytest.raises(TypeError, match=r"get_file\(\).*'hash_chek' \(did you mean 'hash_check'"):
        get_file(tmp_path / "f.txt", host="github-nispace", remote="x", hash_chek=False)


# ── plotting ──────────────────────────────────────────────────────────────────

@pytest.fixture
def permuted(synthetic_nispace):
    import matplotlib
    matplotlib.use("Agg")
    synthetic_nispace.colocalize(method="pearson", verbose=False)
    synthetic_nispace.permute(what="maps", maps_method="random", n_perm=20, seed=1,
                              verbose=False)
    yield synthetic_nispace
    import matplotlib.pyplot as plt
    plt.close("all")


@pytest.mark.parametrize("kw", [
    {"plot_kwargs": {"not_an_option": 1}},
    {"nullplot_kwargs": {"not_an_option": 1}},
    {"plot_kwargs": {"scatters": {"sise": 3}}},                 # layer option typo
    {"plot_kwargs": {"labels": {"z": "label"}}},               # seaborn would ignore it
    {"nullplot_kwargs": {"bands": {"alpah": 0.2}}},
])
def test_plot_categorical_options_raise(permuted, kw):
    with pytest.raises(TypeError):
        permuted.plot(kind="categorical", show=False, verbose=False, **kw)


@pytest.mark.parametrize("kw", [
    {"Y_maps": "y0", "plot_kwargs": {"not_an_option": 1}},
    {"Y_maps": "y0", "plot_kwargs": {"points": True}},          # line mode only
    {"Y_maps": "y0", "plot_kwargs": {"sharey": True, "box_aspect": None}},  # valid
])
def test_plot_correlation_options(permuted, kw):
    if kw.get("plot_kwargs", {}).keys() == {"sharey", "box_aspect"}:
        permuted.plot(kind="correlation", show=False, verbose=False, **kw)
        return
    with pytest.raises(TypeError, match="plot_kwargs"):
        permuted.plot(kind="correlation", show=False, verbose=False, **kw)


def test_plot_correlation_raises_on_categorical_only_parameters(permuted):
    permuted.plot(kind="correlation", Y_maps="y0", show=False, verbose=False)   # defaults: fine
    with pytest.raises(TypeError, match="'plot_nulls', 'sort_by', 'nullplot_kwargs' are "
                                        "options of the results plots"):
        permuted.plot(kind="correlation", Y_maps="y0", sort_by="p", plot_nulls=False,
                      nullplot_kwargs={"bands": {"plot": False}}, show=False, verbose=False)


@pytest.mark.parametrize("kw", [{"stats": ["rho"]}, {"xsea": True}, {"values": "z"},
                                {"n_categories": 10}, {"p_dict": {}}])
def test_plot_correlation_raises_per_categorical_parameter(permuted, kw):
    with pytest.raises(TypeError, match=repr(next(iter(kw)))):
        permuted.plot(kind="correlation", Y_maps="y0", show=False, verbose=False, **kw)


@pytest.mark.parametrize("kind", ["glass", "slice"])
def test_brainplot_unknown_option_raises(fake_parcellation, rng, kind):
    import matplotlib
    matplotlib.use("Agg")
    from nispace.plotting import brainplot
    x = pd.DataFrame(rng.normal(size=(1, len(fake_parcellation._labels))))
    # nilearn forwards extra keys to matplotlib, which rejects unknown properties
    with pytest.raises((TypeError, AttributeError), match="not_an_option"):
        brainplot(x, parcellation=fake_parcellation, kind=kind, not_an_option=1)
    with pytest.raises((TypeError, AttributeError), match="not_an_option"):
        fake_parcellation.plot(not_an_option=1)


# ── guard: every public **kwargs / *_kwargs was audited (B9) ─────────────────

# qualified name -> where the options go and why unknown keys cannot pass silently
_AUDITED = {
    "nispace.api.NiSpace.__init__": "_check_kwargs",
    "nispace.api.NiSpace.fit": "parcellate_data (explicit signature)",
    "nispace.api.NiSpace.colocalize": "_check_coloc_kwargs per method; dist_mat_kwargs checked",
    "nispace.api.NiSpace.permute": "maps_options per null method / PaSTA; deprecated flat "
                                   "maps_*/distmat_* and coloc keys checked",
    "nispace.api.NiSpace.plot": "catplot/nullplot (explicit, _merge_opts); correlation checked",
    "nispace.api.NiSpace.plot_brain": "brainplot -> nilearn/matplotlib (raise)",
    "nispace.api.NiSpace.get_corrected_p_values": "get_p_values (explicit)",
    "nispace.api.NiSpace.get_normalized_colocalizations": "get_colocalizations (explicit)",
    "nispace.core.axes.build_axes": "parcellate_data (explicit)",
    "nispace.core.parcellation.Parcellation.plot": "brainplot -> nilearn/matplotlib (raise)",
    "nispace.nulls.nulls_burt2020": "brainsmash Base (explicit)",
    "nispace.nulls.nulls_burt2018": "batch_surrogates (explicit)",
    "nispace.nulls.nulls_moran": "_check_kwargs on leftovers",
    "nispace.nulls.nulls_variomoran": "nulls_moran",
    "nispace.nulls.generate_null_maps": "_null_method_options per method",
    "nispace.plotting.move_legend_fig_to_ax": "matplotlib Legend (explicit)",
    "nispace.plotting.heatmap": "_check_kwargs / _merge_opts on all *_kwargs",
    "nispace.core.plot_layout.side_legend": "colorbar_kwargs -> Figure.colorbar (explicit "
                                            "Colorbar signature); callers validate first",
    "nispace.plotting.view_surf": "nilearn view_surf, fetch_* (explicit)",
    "nispace.plotting.brainplot": "nilearn _plot_surf (explicit) / matplotlib artists (raise)",
    "nispace.stats.coloc.pls": "sklearn (explicit)",
    "nispace.stats.coloc.elasticnet": "sklearn (explicit)",
    "nispace.stats.coloc.lasso": "sklearn (explicit)",
    "nispace.stats.coloc.ridge": "sklearn (explicit)",
    "nispace.stats.pasta.pasta_p": "_check_kwargs against pasta.pasta",
    "nispace.transform.transform": "SpaceTransformer (explicit)",
    "nispace.utils.utils.tqdm.__init__": "tqdm (raises TqdmKeyError)",
    "nispace.utils.utils.print_arg_pairs": "prints every pair by design",
    "nispace.utils.utils_datasets.get_file": "_check_kwargs (datalib entry metadata only)",
    "nispace.workflows.colocalization": "_check_step_kwargs: reserved keys, unused steps, step signatures",
    "nispace.workflows.group_colocalization": "_check_step_kwargs: reserved keys, unused steps, step signatures",
    "nispace.workflows.paired_colocalization": "_check_step_kwargs: reserved keys, unused steps, step signatures",
    "nispace.workflows.correlate_within_region": "_check_step_kwargs: reserved keys, unused steps, step signatures",
    "nispace.workflows.xsea": "_check_step_kwargs: reserved keys, unused steps, step signatures",
    "nispace.workflows.group_xsea": "_check_step_kwargs: reserved keys, unused steps, step signatures",
    "nispace.workflows.nimare_colocalization": "_check_step_kwargs: reserved keys, unused steps, step signatures",
    "nispace.workflows.nimare_xsea": "_check_step_kwargs: reserved keys, unused steps, step signatures",
}


def _public_kwargs_functions():
    import ast
    from pathlib import Path
    import nispace
    root = Path(nispace.__file__).parent
    found = set()
    for p in sorted(root.rglob("*.py")):
        rel = p.relative_to(root.parent)
        if any(part.startswith("_") and part != "__init__.py" for part in rel.parts[1:]):
            continue
        mod = ".".join(rel.with_suffix("").parts)

        def visit(node, cls=None):
            for ch in ast.iter_child_nodes(node):
                if isinstance(ch, ast.ClassDef):
                    if not ch.name.startswith("_"):
                        visit(ch, ch.name)
                elif isinstance(ch, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    if ch.name.startswith("_") and ch.name != "__init__":
                        continue
                    dict_params = [a.arg for a in ch.args.args + ch.args.kwonlyargs
                                   if a.arg.endswith(("_kwargs", "_options"))]
                    if ch.args.kwarg or dict_params:
                        found.add(f"{mod}.{cls + '.' if cls else ''}{ch.name}")
        visit(ast.parse(p.read_text()))
    return found


def test_every_public_kwargs_function_is_audited():
    """A new public **kwargs, *_kwargs or *_options parameter must not swallow unknown keys: check
    where they go (raise via _check_kwargs, or forward to an explicit signature), add a
    test, then list the function here. See AGENTS.md section 13."""
    found = _public_kwargs_functions()
    assert not found - set(_AUDITED), f"not audited: {sorted(found - set(_AUDITED))}"
    assert not set(_AUDITED) - found, f"stale entries: {sorted(set(_AUDITED) - found)}"
