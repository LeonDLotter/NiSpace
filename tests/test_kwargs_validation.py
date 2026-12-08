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
    with pytest.raises(TypeError, match="did you mean 'maps_n_components'"):
        synthetic_nispace.permute(what="maps", n_perm=5, maps_method="moran",
                                  maps_n_component=5, dist_mat=_dm(synthetic_nispace),
                                  verbose=False)


@pytest.mark.parametrize("maps_method", ["random", "burt2018"])
def test_permute_maps_option_of_other_null_method_raises(synthetic_nispace, maps_method):
    synthetic_nispace.colocalize(method="pearson", verbose=False)
    with pytest.raises(TypeError, match="'maps_n_components'"):
        synthetic_nispace.permute(what="maps", n_perm=5, maps_method=maps_method,
                                  maps_n_components=5, dist_mat=_dm(synthetic_nispace),
                                  verbose=False)


def test_permute_prefix_options_need_their_mode(synthetic_nispace):
    synthetic_nispace.colocalize(method="pearson", verbose=False)
    with pytest.raises(TypeError, match="only apply when what includes 'groups'"):
        synthetic_nispace.permute(what="maps", n_perm=5, groups_strategy="draw",
                                  dist_mat=_dm(synthetic_nispace), verbose=False)
    with pytest.raises(TypeError, match=r"permute\(\) got unexpected.*'distmat_centroid'"):
        synthetic_nispace.permute(what="maps", n_perm=5, distmat_centroid=True,
                                  dist_mat=_dm(synthetic_nispace), verbose=False)


def test_permute_groups_rejects_maps_options(rng):
    from nispace import NiSpace
    cols = [f"p{i}" for i in range(20)]
    nsp = NiSpace(x=pd.DataFrame(rng.normal(size=(2, 20)), columns=cols),
                  y=pd.DataFrame(rng.normal(size=(16, 20)), columns=cols),
                  parcellation=None, standardize=False, n_proc=1, verbose=False).fit()
    nsp.colocalize(method="pearson", Y_transform="hedges(b,a)",
                   groups=np.array(["a"] * 8 + ["b"] * 8), verbose=False)
    with pytest.raises(TypeError, match="only apply when what includes 'maps'"):
        nsp.permute(what="groups", n_perm=5, maps_use_existing=False, verbose=False)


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
    with pytest.raises(TypeError, match=r"permute\(maps_method='pasta'\).*did you mean 'maps_nugget'"):
        synthetic_nispace.permute(what="maps", maps_method="pasta", maps_nuget=True,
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
    nsp.permute(**kw, maps_n_components=5)
    first = nsp._nulls["maps_null"]
    with caplog.at_level(logging.WARNING, logger="nispace"):
        nsp.permute(**kw, maps_n_components=5)
    assert "options changed" not in caplog.text
    with caplog.at_level(logging.WARNING, logger="nispace"):
        nsp.permute(**kw, maps_n_components=3)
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
    "nispace.api.NiSpace.compare_within_region": "_check_kwargs; groups_* in _get_group_nulls",
    "nispace.api.NiSpace.permute": "maps_/distmat_/groups_/pasta/coloc keys all checked",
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
    "nispace.workflows.colocalization": "*_kwargs -> validated NiSpace methods",
    "nispace.workflows.group_colocalization": "*_kwargs -> validated NiSpace methods",
    "nispace.workflows.paired_colocalization": "*_kwargs -> validated NiSpace methods",
    "nispace.workflows.correlate_within_region": "*_kwargs -> validated NiSpace methods",
    "nispace.workflows.xsea": "*_kwargs -> validated NiSpace methods",
    "nispace.workflows.group_xsea": "*_kwargs -> validated NiSpace methods",
    "nispace.workflows.nimare_colocalization": "*_kwargs -> validated NiSpace methods",
    "nispace.workflows.nimare_xsea": "*_kwargs -> validated NiSpace methods",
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
                                   if a.arg.endswith("_kwargs")]
                    if ch.args.kwarg or dict_params:
                        found.add(f"{mod}.{cls + '.' if cls else ''}{ch.name}")
        visit(ast.parse(p.read_text()))
    return found


def test_every_public_kwargs_function_is_audited():
    """A new public **kwargs or *_kwargs parameter must not swallow unknown keys: check
    where they go (raise via _check_kwargs, or forward to an explicit signature), add a
    test, then list the function here. See AGENTS.md section 13."""
    found = _public_kwargs_functions()
    assert not found - set(_AUDITED), f"not audited: {sorted(found - set(_AUDITED))}"
    assert not set(_AUDITED) - found, f"stale entries: {sorted(set(_AUDITED) - found)}"
