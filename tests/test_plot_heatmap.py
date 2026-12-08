"""NiSpace.plot(kind="heatmap"): X maps on rows x Y maps on columns; colour = rho (tanh of the
stored Fisher z), size = |Z| of each cell against its own null, ☆/★ per cell; pooled p-values
(the default for several Y maps) mark the X labels instead; options of other kinds raise.

Runs on the synthetic fake parcellation (conftest.py)."""
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from nispace import NiSpace
from nispace.core.plot import _plot_heatmap

N_PARCELS = 24
X_IDS = [f"target-T{i}_tracer-tr{i}_n-{10 + i}_pub-auth{2010 + i}" for i in range(6)]
Y_IDS = [f"dx-{d}_age-adult_pub-x" for d in ["scz", "bd", "mdd", "asd"]]


@pytest.fixture(autouse=True)
def _close():
    yield
    plt.close("all")


@pytest.fixture
def make_nsp(fake_parcellation):
    def make(pooled_p=False, permute=True):
        rng = np.random.default_rng(0)
        base = rng.normal(size=N_PARCELS)
        x = pd.DataFrame(rng.normal(size=(6, N_PARCELS))
                         + np.outer(np.linspace(-1.5, 1.5, 6), base), index=X_IDS)
        y = pd.DataFrame(rng.normal(size=(4, N_PARCELS))
                         + np.outer([1.5, 0.8, -0.8, -1.5], base), index=Y_IDS)
        nsp = NiSpace(x=x, y=y, parcellation=fake_parcellation, verbose=False, seed=1).fit()
        nsp.colocalize("spearman")
        if permute:
            nsp.permute("maps", maps_method="moran", n_perm=200, pooled_p=pooled_p)
            nsp.correct_p("fdr_bh")
        return nsp
    return make


def _symbols(ax):
    return [t.get_text() for t in ax.texts if t.get_text() in ("★", "☆")]


def _sizes(res):
    out = []
    for path in res.collection.get_paths():
        v = path.vertices
        out.append(v[:, 0].max() - v[:, 0].min())
    return np.array(out)


def test_per_cell_sizes_symbols_and_tanh_colours(make_nsp):
    nsp = make_nsp(pooled_p=False)
    fig, ax, res = nsp.plot(kind="heatmap", show=False)
    rho = np.tanh(nsp.get_colocalizations(method="spearman"))
    p = nsp.get_p_values(method="spearman", permute_what="maps")
    pc = nsp.get_p_values(method="spearman", permute_what="maps", mc_method="fdr_bh")
    # orientation: X maps on rows, Y maps on columns
    assert len(ax.get_yticklabels()) == rho.shape[1] and len(ax.get_xticklabels()) == rho.shape[0]
    # colours from tanh(stored Fisher z), symmetric scale
    lo, hi = res.cax.get_ylim()
    assert hi == pytest.approx(np.abs(rho.values).max(), rel=1e-6) and lo == pytest.approx(-hi)
    # sizes from |Z| -> not all equal; symbols per cell from per-cell p
    assert len(np.unique(np.round(_sizes(res), 6))) > 3
    syms = _symbols(ax)
    assert syms.count("★") == int((pc.values < 0.05).sum())
    assert syms.count("☆") == int(((p.values < 0.05) & (pc.values >= 0.05)).sum())
    assert "Spearman" in res.cax.get_ylabel()


def test_pooled_p_marks_x_labels_no_cell_sizes(make_nsp):
    nsp = make_nsp(pooled_p="mean")        # = the default for several Y maps
    fig, ax, res = nsp.plot(kind="heatmap", show=False)
    p = nsp.get_p_values(method="spearman", permute_what="maps")
    assert p.shape[0] == 1
    assert _symbols(ax) == []                                    # no per-cell symbols
    np.testing.assert_allclose(_sizes(res), _sizes(res)[0])      # no |Z| sizes (null of the mean)
    marked = [t.get_text().endswith(("★", "☆")) for t in ax.get_yticklabels()]
    assert marked == list(p.values.ravel() < 0.05)


def test_no_permutation_colour_only(make_nsp):
    nsp = make_nsp(permute=False)
    fig, ax, res = nsp.plot(kind="heatmap", show=False)
    assert _symbols(ax) == [] and res.legend is None


def test_values_z_and_errors(make_nsp):
    nsp = make_nsp(pooled_p=False)
    fig, ax, res = nsp.plot(kind="heatmap", values="z", show=False)
    assert "null-normalized Z" in res.cax.get_ylabel()
    with pytest.raises(ValueError, match="values='coloc' or 'z'"):
        nsp.plot(kind="heatmap", values="p", show=False)
    pooled = make_nsp(pooled_p="mean")
    with pytest.raises(ValueError, match="pooled across Y maps"):
        pooled.plot(kind="heatmap", values="z", show=False)


@pytest.mark.parametrize("kwargs", [dict(plot_nulls=False), dict(nullplot_kwargs={"a": 1}),
                                    dict(plot_kwargs={"annot": True}),
                                    dict(plot_kwargs={"not_an_option": 1})])
def test_inapplicable_options_raise(make_nsp, kwargs):
    nsp = make_nsp(pooled_p=False)
    with pytest.raises(TypeError):
        nsp.plot(kind="heatmap", show=False, **kwargs)


def test_sort_and_truncate_x(make_nsp):
    nsp = make_nsp(pooled_p=False)
    fig, ax, res = nsp.plot(kind="heatmap", sort_by="abs_z", n_categories=3, show=False)
    # plot() normalized against the per-cell nulls (same as normalize_colocalizations())
    z = nsp.get_normalized_colocalizations(method="spearman", perm="maps")
    top = z.abs().mean(axis=0).sort_values(ascending=False).index[:3]
    labels = [t.get_text() for t in ax.get_yticklabels()]
    assert len(labels) == 3
    assert [l.split(" ")[0] for l in labels] == [t.split("_")[0].split("-")[1] for t in top]


def test_select_maps(make_nsp):
    nsp = make_nsp(pooled_p=False)
    fig, ax, res = nsp.plot(kind="heatmap", Y_maps=["scz", "bd"], X_maps=["T1", "T2"],
                            show=False)
    assert [t.get_text() for t in ax.get_xticklabels()] == ["SCZ (adult)", "BD (adult)"]
    assert len(ax.get_yticklabels()) == 2


def test_renderer_without_nulls_uses_tiers():
    """No null distribution (e.g. PaSTA): per-cell p -> significance tiers as sizes."""
    rng = np.random.default_rng(0)
    colocs = pd.DataFrame(rng.normal(0, 0.4, (3, 4)), index=list("abc"), columns=list("wxyz"))
    p = pd.DataFrame(rng.uniform(0, 0.1, (3, 4)), index=colocs.index, columns=colocs.columns)
    fig, ax, res = _plot_heatmap(colocs, "rho", "spearman", p_df=p, pc_df=p * 2,
                                 rho_is_z=True)
    assert set(np.round(_sizes(res), 2)) <= {1.0, 0.62, 0.3}
    assert _symbols(ax) == []


# ---- plot(kind="auto") (the default) --------------------------------------------------------

@pytest.fixture
def auto_log(monkeypatch):
    import nispace.api as api
    msgs = []
    orig = api.lgr.info
    monkeypatch.setattr(api.lgr, "info", lambda m, *a, **k: (msgs.append(str(m)), orig(m, *a, **k)))
    return msgs


def _kind(res):
    return "heatmap" if hasattr(res[2], "cax") else "categorical"


def _choice(msgs):
    return [m for m in msgs if m.startswith("plot(kind='auto')")]


def test_auto_per_cell_p_heatmap(make_nsp, auto_log):
    nsp = make_nsp(pooled_p=False)
    assert _kind(nsp.plot(show=False)) == "heatmap"
    assert _choice(auto_log) == ["plot(kind='auto'): kind='heatmap' (6 X x 4 Y maps, p-values "
                                 "per cell)."]


def test_auto_no_permutation_heatmap(make_nsp, auto_log):
    nsp = make_nsp(permute=False)
    assert _kind(nsp.plot(show=False)) == "heatmap"
    assert "no permutation" in _choice(auto_log)[0]


def test_auto_pooled_p_categorical(make_nsp, auto_log):
    nsp = make_nsp(pooled_p="mean")
    assert _kind(nsp.plot(show=False)) == "categorical"
    assert "pooled across Y maps" in _choice(auto_log)[0]


@pytest.mark.parametrize("kwargs, reason", [
    (dict(Y_maps="scz"), "one Y map"),
    (dict(X_maps="T1"), "one X map"),
    (dict(values="p"), "values='p'"),
    (dict(plot_nulls=False), "plot_nulls=False"),
    (dict(plot_nulls="bands"), "plot_nulls='bands'"),
    (dict(nullplot_kwargs={"lines": {"color": "red"}}), "null-distribution options"),
    (dict(plot_kwargs={"palette": "viridis"}), "plot_kwargs of the categorical plot"),
])
def test_auto_categorical_cases(make_nsp, auto_log, kwargs, reason):
    nsp = make_nsp(pooled_p=False)
    try:
        res = nsp.plot(show=False, **kwargs)
    except TypeError:               # categorical plot rejecting the key itself is fine here
        res = None
    assert reason in _choice(auto_log)[0]
    assert res is None or _kind(res) == "categorical"


def test_auto_y_transform_rows_categorical(make_nsp, auto_log):
    nsp = make_nsp(permute=False)
    nsp.transform_y("zscore(b,a)", groups=["a", "a", "b", "b"])
    nsp.colocalize("spearman", Y_transform="zscore(b,a)")
    assert _kind(nsp.plot(Y_transform="zscore(b,a)", show=False)) == "categorical"
    assert "transform 'zscore(b,a)'" in _choice(auto_log)[0]


def test_auto_mixed_stats_one_per_kind(make_nsp, auto_log):
    """mlr: R² is one value per Y map (categorical), beta one per cell (heatmap)."""
    nsp = make_nsp(permute=False)
    nsp.colocalize("mlr")
    out = nsp.plot(method="mlr", stats=["r2", "beta"], show=False)
    assert set(out) == {"r2", "beta"}
    assert _kind(out["r2"]) == "categorical" and _kind(out["beta"]) == "heatmap"
    assert len(_choice(auto_log)) == 2
