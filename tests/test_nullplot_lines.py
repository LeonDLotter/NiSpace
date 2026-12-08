"""Null distributions in the categorical plot drawn as thin lines, one per null value
(nullplot(lines=...), the default for several X maps)."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from nispace import NiSpace
from nispace.plotting import catplot, nullplot
from nispace.core.plot_layout import legend_texts


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


def _null_lines(ax):
    found = [c for c in ax.collections if c.get_gid() == "nispace-null-lines"]
    assert len(found) <= 1
    return found[0] if found else None


def _legend_texts(ax):
    """Texts of the matplotlib legend (standalone nullplot) and of the shared legend
    (categorical plot, core.plot_layout)."""
    leg = ax.get_legend()
    out = [] if leg is None else [t.get_text() for t in leg.findobj(matplotlib.text.Text)]
    return out + legend_texts(ax)


def _lines_per_category(lc, categorical_axis="y"):
    """{category position: (continuous positions, alphas)} of the drawn null lines."""
    out = {}
    for seg, col in zip(lc.get_segments(), lc.get_colors()):
        cat_pos = seg[:, 1].mean() if categorical_axis == "y" else seg[:, 0].mean()
        cont = seg[0, 0] if categorical_axis == "y" else seg[0, 1]
        out.setdefault(round(cat_pos, 6), ([], []))
        out[round(cat_pos, 6)][0].append(cont)
        out[round(cat_pos, 6)][1].append(col[3])
    return out


def _nulls(values_by_cat):
    return pd.DataFrame([(c, v) for c, vals in values_by_cat.items() for v in vals],
                        columns=["X", "v"])


def test_never_more_lines_than_null_values():
    rng = np.random.default_rng(0)
    for n in (5, 50, 2000):
        fig, ax = plt.subplots()
        nullplot(fig, ax, _nulls({"a": rng.normal(size=n), "b": rng.normal(size=n)}),
                 "X", "v", categorical_axis="y")
        per_cat = _lines_per_category(_null_lines(ax))
        assert len(per_cat) == 2
        assert all(len(xs) <= min(n, 1000) for xs, _ in per_cat.values())
        if n == 5:   # few values: each stays one separate line
            assert all(len(xs) == 5 for xs, _ in per_cat.values())


def test_opacity_scales_with_number_of_values():
    """auto alpha = 40 / n within 0.03-0.35: few permutations give few, clearly visible lines."""
    vals = {5: 0.35, 400: 0.1, 5000: 0.03}
    for n, a in vals.items():
        fig, ax = plt.subplots()
        nullplot(fig, ax, _nulls({"a": np.linspace(0, 1, n)}), "X", "v", categorical_axis="y",
                 lines={"n_bins": 10 ** 6})   # bins finer than the values: one line each
        alphas = _lines_per_category(_null_lines(ax))[0.0][1]
        assert np.allclose(alphas, a)


def test_values_in_one_bin_draw_one_line_with_stacked_opacity():
    fig, ax = plt.subplots()
    nullplot(fig, ax, _nulls({"a": [0.0] * 4 + [1.0]}), "X", "v", categorical_axis="y",
             lines={"alpha": 0.2})
    xs, alphas = _lines_per_category(_null_lines(ax))[0.0]
    assert len(xs) == 2
    order = np.argsort(xs)
    assert alphas[order[0]] == pytest.approx(1 - 0.8 ** 4)
    assert alphas[order[1]] == pytest.approx(0.2)


def test_lines_follow_the_category_positions_of_the_axis():
    """Lines sit on the rows of an earlier catplot, also when its order differs from the
    order of the null table."""
    obs = pd.DataFrame({"X": ["a", "b", "c"], "v": [0.0, 5.0, 10.0]})
    fig, ax = plt.subplots()
    catplot(fig, ax, obs, "X", "v", categorical_axis="y", category_order=["c", "a", "b"])
    nullplot(fig, ax, _nulls({"a": [0.0, 0.1], "b": [5.0, 5.1], "c": [10.0, 10.1]}), "X", "v",
             categorical_axis="y")
    per_cat = _lines_per_category(_null_lines(ax))
    pos = {t.get_text(): p for t, p in zip(ax.get_yticklabels(), ax.get_yticks())}
    for cat, centre in [("a", 0.0), ("b", 5.0), ("c", 10.0)]:
        assert np.allclose(per_cat[float(pos[cat])][0], [centre, centre + 0.1], atol=0.02)


def test_categorical_axis_x():
    fig, ax = plt.subplots()
    nullplot(fig, ax, _nulls({"a": [0.0, 1.0], "b": [2.0, 3.0]}), "X", "v", categorical_axis="x")
    per_cat = _lines_per_category(_null_lines(ax), categorical_axis="x")
    assert sorted(per_cat) == [0.0, 1.0]
    assert ax.get_ylim()[0] <= 0.0 and ax.get_ylim()[1] >= 3.0


@pytest.mark.parametrize("opts, err", [({"n_bin": 10}, TypeError), ({"n_bins": 0}, ValueError)])
def test_invalid_lines_options_raise(opts, err):
    fig, ax = plt.subplots()
    with pytest.raises(err):
        nullplot(fig, ax, _nulls({"a": [0.0, 1.0]}), "X", "v", lines=opts)


def _permuted(toy, n_y, n_perm=60):
    X, Y, w, _ = toy
    rng = np.random.default_rng(1)
    Y = np.vstack([Y[0] + rng.normal(scale=0.3, size=Y.shape[1]) for _ in range(n_y)])
    cols = [f"parcel{i}" for i in range(X.shape[1])]
    nsp = NiSpace(x=pd.DataFrame(X, index=[f"x{i}" for i in range(X.shape[0])], columns=cols),
                  y=pd.DataFrame(Y, index=[f"y{i}" for i in range(n_y)], columns=cols),
                  parcellation=None, standardize=False, n_proc=1, verbose=False)
    nsp.fit()
    nsp.colocalize(method="pearson", verbose=False)
    nsp.permute(what="maps", maps_method="random", n_perm=n_perm, seed=1, verbose=False)
    return nsp


def test_plot_nullplot_kwargs_merge_into_lines(toy_regression):
    """nullplot_kwargs update single options; the computed legend label is kept."""
    nsp = _permuted(toy_regression, 3)
    fig, ax, _ = nsp.plot(kind="categorical", show=False, verbose=False,
                          nullplot_kwargs={"lines": {"color": "red"}})
    lc = _null_lines(ax)
    assert np.allclose(lc.get_colors()[:, :3], matplotlib.colors.to_rgb("red"))
    assert "60 permutations\n(mean of 3 Y maps)" in _legend_texts(ax)


# plot(plot_nulls=...) styles ---------------------------------------------------------------------

@pytest.mark.parametrize("bad", ["line", None])
def test_plot_nulls_unknown_value_raises_with_options(toy_regression, bad):
    nsp = _permuted(toy_regression, 3)
    for kind in ("auto", "categorical"):
        with pytest.raises(ValueError) as e:
            nsp.plot(kind=kind, plot_nulls=bad, show=False, verbose=False)
        assert all(s in str(e.value) for s in ("'lines'", "'bands'", "'violins'", "True", "False"))


def test_plot_nulls_styles_several_x(toy_regression):
    nsp = _permuted(toy_regression, 3)
    of = "60 permutations\n(mean of 3 Y maps)"

    fig, ax, _ = nsp.plot(kind="categorical", plot_nulls="lines", show=False, verbose=False)
    assert _null_lines(ax) is not None and of in _legend_texts(ax)

    fig, ax, _ = nsp.plot(kind="categorical", plot_nulls="bands", show=False, verbose=False)
    texts = _legend_texts(ax)
    assert _null_lines(ax) is None
    assert {"Perc. 1–99", "Perc. 5–95", "Perc. 25–75", "Median", of} <= set(texts)

    fig, ax, _ = nsp.plot(kind="categorical", plot_nulls="violins", show=False, verbose=False)
    texts = _legend_texts(ax)
    assert _null_lines(ax) is None
    assert texts.count(of) == 1                                 # one entry, not one per X map

    fig, ax, _ = nsp.plot(kind="categorical", plot_nulls=False, show=False, verbose=False)
    assert _null_lines(ax) is None
    assert "Null distribution" not in _legend_texts(ax)


def test_plot_nulls_styles_one_x(toy_regression):
    nsp = _permuted(toy_regression, 3)
    fig, ax, _ = nsp.plot(kind="categorical", X_maps=["x0"], show=False, verbose=False)
    assert _null_lines(ax) is None                              # True -> violin
    assert "60 permutations\n(mean of 3 Y maps)" in _legend_texts(ax)
    fig, ax, _ = nsp.plot(kind="categorical", X_maps=["x0"], plot_nulls="lines", show=False,
                          verbose=False)
    assert _null_lines(ax) is not None
    with pytest.raises(ValueError, match="several X maps"):
        nsp.plot(kind="categorical", X_maps=["x0"], plot_nulls="bands", show=False,
                 verbose=False)


def test_categorical_legend_shared_layout(toy_regression):
    """Categorical legend as in the heatmap: no matplotlib legend; a colorbar (value label)
    beside the axes, then the sections Observed / Null distribution / Significance."""
    from nispace.core.plot_layout import COLORBAR_GID
    nsp = _permuted(toy_regression, 3)
    nsp.correct_p("fdr_bh")
    fig, ax, _ = nsp.plot(kind="categorical", show=False, verbose=False)
    assert ax.get_legend() is None and not fig.legends
    texts = legend_texts(ax)
    titles = [t for t in ("Observed", "Null distribution", "Significance") if t in texts]
    assert titles == ["Observed", "Null distribution", "Significance"]
    assert [texts.index(t) for t in titles] == sorted(texts.index(t) for t in titles)
    assert "Mean of 3 Y maps\n(95% CI)" in texts and "Single Y maps" in texts
    cax = [a for a in ax.child_axes if a.get_gid() == COLORBAR_GID]
    assert len(cax) == 1 and cax[0].get_ylabel() == ax.get_xlabel()


def test_categorical_title_and_fontsize_option(toy_regression):
    nsp = _permuted(toy_regression, 3)
    fig, ax, _ = nsp.plot(kind="categorical", title="My title", show=False, verbose=False,
                          plot_kwargs={"fontsize": 8})
    assert ax.get_title(loc="left") == "My title" and ax.get_title() == ""
    assert ax.xaxis.label.get_fontsize() == 8


@pytest.mark.parametrize("where, opts", [
    ("plot_kwargs", {"legend": {"loc": "upper left"}}),
    ("plot_kwargs", {"legend": {"kwargs": {"fontsize": 8}}}),
    ("nullplot_kwargs", {"legend": {"bbox_to_anchor": (1, 1)}}),
])
def test_categorical_old_legend_options_raise(toy_regression, where, opts):
    nsp = _permuted(toy_regression, 3)
    with pytest.raises(TypeError, match="shared with the heatmap"):
        nsp.plot(kind="categorical", show=False, verbose=False, **{where: opts})


def test_categorical_legend_title_and_plot_options(toy_regression):
    from nispace.core.plot_layout import COLORBAR_GID
    nsp = _permuted(toy_regression, 3)
    fig, ax, _ = nsp.plot(kind="categorical", show=False, verbose=False,
                          plot_kwargs={"legend": {"kwargs": {"title": "my value"}}},
                          nullplot_kwargs={"legend": {"kwargs": {"title": "my null"}}})
    assert [a for a in ax.child_axes if a.get_gid() == COLORBAR_GID][0].get_ylabel() == "my value"
    assert "my null" in legend_texts(ax)
    fig, ax, _ = nsp.plot(kind="categorical", show=False, verbose=False,
                          nullplot_kwargs={"legend": {"plot": False}})
    assert "Null distribution" not in legend_texts(ax) and "Observed" in legend_texts(ax)
    fig, ax, _ = nsp.plot(kind="categorical", show=False, verbose=False,
                          plot_kwargs={"legend": {"plot": False}})
    assert legend_texts(ax) == [] and not [a for a in ax.child_axes if a.get_gid() == COLORBAR_GID]


@pytest.mark.parametrize("heights, limit, cols", [
    ([1.0, 1.0, 1.0], 3.5, [[0, 1, 2]]),           # all fit: one column
    ([1.0, 1.0, 1.0], 2.2, [[0, 1], [2]]),         # two columns, not three
    ([1.0, 1.0, 1.0], 0.5, [[0], [1], [2]]),       # too tall: one section per column
    ([3.0, 0.5, 0.5], 2.0, [[0], [1, 2]]),         # an oversized section alone
])
def test_pack_columns_fewest(heights, limit, cols):
    from nispace.core.plot_layout import _pack_columns
    assert _pack_columns(heights, 0.1, limit) == cols
