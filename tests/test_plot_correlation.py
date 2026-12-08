"""NiSpace.plot(kind="correlation"): parcel-wise scatter of one Y row vs. X maps.

Runs on the synthetic fake parcellation (conftest.py). The cortex/subcortex colouring test
needs a real combined parcellation: tests/integration/test_plot_correlation_combined.py."""

import re

import matplotlib.pyplot as plt
import matplotlib
import numpy as np
import pandas as pd
import pytest

from nispace import NiSpace

N_PARCELS = 24  # fake_parcellation


@pytest.fixture
def _nsp(fake_parcellation):
    def make(x, y, z=None):
        return NiSpace(x=x, y=y, z=z, parcellation=fake_parcellation, verbose=False).fit()
    return make


def _panel_r(ax):
    """Correlation printed in a panel's corner annotation."""
    return float(re.search(r"=\s*(-?\d+\.\d+)", ax.texts[0].get_text()).group(1))


@pytest.fixture(autouse=True)
def _close_figs():
    yield
    plt.close("all")


@pytest.mark.parametrize("method", ["spearman", "pearson"])
def test_annotated_r_matches_colocalize(rng, method, _nsp):
    x = pd.DataFrame(rng.normal(size=(3, N_PARCELS)), index=["a", "b", "c"])
    y = rng.normal(size=(1, N_PARCELS))
    nsp = _nsp(x, y)
    nsp.colocalize(method, r_to_z=False)
    expected = nsp.get_colocalizations(method).iloc[0]
    fig, axes = nsp.plot(kind="correlation", show=False)
    assert len(axes) == 3
    for ax, lab in zip(axes, ["a", "b", "c"]):
        assert _panel_r(ax) == pytest.approx(expected[lab], abs=0.006)


def test_z_regression_plots_residuals_and_matches_spearman(rng, _nsp):
    x = pd.DataFrame(rng.normal(size=(2, N_PARCELS)), index=["a", "b"])
    y = rng.normal(size=(1, N_PARCELS))
    nsp = _nsp(x, y, z=rng.normal(size=(1, N_PARCELS)))
    nsp.colocalize("spearman", r_to_z=False)
    expected = nsp.get_colocalizations("spearman").iloc[0]
    fig, axes = nsp.plot(kind="correlation", show=False)
    assert "residual" in axes[0].get_ylabel()
    for ax, lab in zip(axes, ["a", "b"]):
        assert _panel_r(ax) == pytest.approx(expected[lab], abs=0.006)
        # residuals of ranks are centred
        xy = ax.collections[0].get_offsets()
        assert abs(np.asarray(xy)[:, 0].mean()) < 1e-6


def test_x_maps_order_and_single_y_required(rng, _nsp):
    x = pd.DataFrame(rng.normal(size=(3, N_PARCELS)), index=["a", "b", "c"])
    y = pd.DataFrame(rng.normal(size=(2, N_PARCELS)), index=["y0", "y1"])
    nsp = _nsp(x, y)
    nsp.colocalize("spearman")
    with pytest.raises(ValueError, match="Y_maps='all'"):
        nsp.plot(kind="correlation", show=False)
    fig, axes = nsp.plot(kind="correlation", Y_maps="y1", X_maps=["c", "a"], show=False)
    assert [ax.get_xlabel() for ax in axes] == ["c", "a"]


def test_non_pairwise_method_raises(rng, _nsp):
    nsp = _nsp(rng.normal(size=(3, N_PARCELS)), rng.normal(size=(1, N_PARCELS)))
    with pytest.raises(ValueError, match="pairwise"):
        nsp.plot(kind="correlation", method="mlr", show=False)


def test_p_value_annotated_after_permutation(rng, _nsp):
    x = pd.DataFrame(rng.normal(size=(2, N_PARCELS)), index=["a", "b"])
    nsp = _nsp(x, rng.normal(size=(1, N_PARCELS)))
    nsp.colocalize("spearman")
    nsp.permute("maps", n_perm=50, seed=1)
    nsp.correct_p(mc_method="fdr_bh")
    # label as in the categorical plot: the mc_method string as given
    fig, axes = nsp.plot(kind="correlation", mc_method="fdr_bh", show=False)
    p_unc = nsp.get_p_values("spearman", permute_what="maps").iloc[0]
    for ax, lab in zip(axes, ["a", "b"]):
        lines = ax.texts[0].get_text().split("\n")
        assert lines[1].startswith(r"$p_{\mathrm{uncorrected}}$")
        assert float(lines[1].split("= ")[1]) == pytest.approx(p_unc[lab], abs=0.0006)
        # "_" becomes a text hyphen (U+2010): math-text renders "-" as a minus sign
        assert lines[2].startswith("$p_{\\mathrm{fdr‐bh}}$")
    fig, axes = nsp.plot(kind="correlation", mc_method="uncorrected", show=False)
    assert all(len(ax.texts[0].get_text().split("\n")) == 2 for ax in axes)


def test_p_value_annotated_with_kminp(rng, _nsp):
    x = pd.DataFrame(rng.normal(size=(3, N_PARCELS)), index=["a", "b", "c"])
    nsp = _nsp(x, rng.normal(size=(1, N_PARCELS)))
    nsp.colocalize("spearman")
    nsp.permute("maps", n_perm=50, seed=1)
    nsp.correct_p(mc_method="kminP")
    p_k = nsp.get_p_values("spearman", permute_what="maps", mc_method="kminP(1)").iloc[0]
    fig, axes = nsp.plot(kind="correlation", mc_method="kminP", show=False)
    for ax, lab in zip(axes, ["a", "b", "c"]):
        line = ax.texts[0].get_text().split("\n")[2]
        assert line.startswith(r"$p_{\mathrm{kminP}}$")
        assert float(line.split("= ")[1]) == pytest.approx(p_k[lab], abs=0.0006)
    fig, ax, _ = nsp.plot(kind="categorical", values="p", mc_method="kminP", show=False)


# ── one regression line per Y row ────────────────────────────────────────────────────────

def _case_control(rng, _nsp, n_per_group=6):
    """X: 2 maps; Y: 2 * n_per_group subject maps of groups "a" and "b"; "b" correlates with X map "x1"."""
    x = pd.DataFrame(rng.normal(size=(2, N_PARCELS)), index=["x1", "x2"])
    n = 2 * n_per_group
    y = rng.normal(size=(n, N_PARCELS))
    y[n_per_group:] += 1.5 * x.loc["x1"].to_numpy()
    groups = np.array(["a"] * n_per_group + ["b"] * n_per_group)
    nsp = _nsp(x, pd.DataFrame(y, index=[f"s{i}" for i in range(n)]))
    nsp.transform_y("cohen(b,a)", groups=groups)
    return nsp, x, y, groups


def _shared_legends(fig):
    from nispace.core.plot_layout import LEGEND_GID
    return [(a, b) for a in fig.axes for b in a.artists if b.get_gid() == LEGEND_GID]


def _legend_texts(fig):
    """Entry labels of the (single) legend: the shared legend (core.plot_layout), one titled
    section; no matplotlib legends."""
    legends = _shared_legends(fig)
    assert len(legends) == 1 and not fig.legends
    assert not any(a.get_legend() for a in fig.axes)
    texts = [t.get_text() for t in legends[0][1].findobj(matplotlib.text.Text)
             if t.get_text().strip()]          # without blank continuation titles
    assert texts[0] in ("Y maps", "Group means", "Parcels")      # the section title
    return texts[1:]


def _line_slopes(ax):
    """Slopes of all 2-point lines in a panel, in drawing order."""
    out = []
    for line in ax.get_lines():
        xd, yd = line.get_xdata(), line.get_ydata()
        out.append((yd[1] - yd[0]) / (xd[1] - xd[0]))
    return np.array(out)


@pytest.mark.parametrize("method", ["spearman", "pearson"])
def test_lines_slopes_are_per_row_correlations(rng, _nsp, method):
    """Line mode with ranks (spearman) and standardize: each line's slope is that row's
    correlation; the bold group lines are the Fisher-z mean per group."""
    nsp, x, y, groups = _case_control(rng, _nsp)
    nsp.colocalize(method, Y_transform=False, r_to_z=False)
    r = nsp.get_colocalizations(method, Y_transform=False)
    fig, axes = nsp.plot(kind="correlation", method=method, Y_transform=False, Y_maps="all",
                         plot_kwargs={"line_labels": "groups", "ranks": method == "spearman",
                                      "standardize": True}, show=False)
    assert len(axes) == 2
    for ax, lab in zip(axes, ["x1", "x2"]):
        slopes = _line_slopes(ax)
        n_y = len(y)
        # subject lines drawn group by group ("a" first), then each group's mean line
        sub_a, mean_a = slopes[:6], slopes[6]
        sub_b, mean_b = slopes[7:13], slopes[13]
        np.testing.assert_allclose(np.r_[sub_a, sub_b], r[lab].to_numpy(), atol=1e-6)
        for sub, mean in ((sub_a, mean_a), (sub_b, mean_b)):
            assert mean == pytest.approx(np.tanh(np.arctanh(sub).mean()), abs=1e-6)
        assert len(slopes) == n_y + 2
    # group legend from transform_y(); group "b" lines carry the X-map-"x1" signal
    assert _legend_texts(fig) == ["a (n = 6)", "b (n = 6)"]
    assert _line_slopes(axes[0])[13] > _line_slopes(axes[0])[6]
    assert "z-scored" in axes[0].get_ylabel()
    assert ("rank" in axes[0].get_ylabel()) == (method == "spearman")


def test_lines_ranks_option(rng, _nsp):
    """ranks=False under spearman: lines are fitted on (z-scored) raw values -> slopes are
    Pearson correlations of the raw maps, not the plotted spearman rho."""
    nsp, x, y, _ = _case_control(rng, _nsp)
    nsp.colocalize("spearman", Y_transform=False, r_to_z=False)
    fig, axes = nsp.plot(kind="correlation", Y_transform=False, Y_maps="all", X_maps="x1",
                         plot_kwargs={"ranks": False, "standardize": True, "mean_line": False},
                         show=False)
    pearson = [np.corrcoef(x.loc["x1"], yi)[0, 1] for yi in y]
    np.testing.assert_allclose(_line_slopes(axes[0]), pearson, atol=1e-6)
    assert "rank" not in axes[0].get_ylabel()
    # and ranks=True works for pearson, too (Spearman slopes)
    from scipy.stats import spearmanr
    nsp.colocalize("pearson", Y_transform=False, r_to_z=False)
    fig, axes = nsp.plot(kind="correlation", method="pearson", Y_transform=False, Y_maps="all",
                         X_maps="x1", plot_kwargs={"ranks": True, "standardize": True,
                                                   "mean_line": False}, show=False)
    np.testing.assert_allclose(_line_slopes(axes[0]),
                               [spearmanr(x.loc["x1"], yi)[0] for yi in y], atol=1e-6)


@pytest.mark.parametrize("method", ["spearman", "pearson"])
def test_lines_default_plots_data_as_they_are(rng, _nsp, method):
    """Default: no ranks, no z-scoring -- lines are OLS fits on the values as fitted, so
    offsets and scales stay visible; the mean line is the mean slope and intercept."""
    nsp, x, y, _ = _case_control(rng, _nsp)
    nsp.colocalize(method, Y_transform=False, r_to_z=False)
    fig, axes = nsp.plot(kind="correlation", method=method, Y_transform=False, Y_maps="all",
                         X_maps="x1", show=False)
    assert "rank" not in axes[0].get_ylabel() and "z-scored" not in axes[0].get_ylabel()
    # the fitted (standardized) maps, as colocalized
    xf = nsp.get_x().iloc[0].to_numpy()
    fits = [np.polyfit(xf, yi, 1) for yi in nsp.get_y(Y_transform=False).to_numpy()]
    slopes = _line_slopes(axes[0])
    np.testing.assert_allclose(slopes[:-1], [f[0] for f in fits], atol=1e-6)
    assert slopes[-1] == pytest.approx(np.mean([f[0] for f in fits]), abs=1e-6)
    mean_line = axes[0].get_lines()[-1]
    xd, yd = mean_line.get_xdata(), mean_line.get_ydata()
    icept = np.mean([f[1] for f in fits])
    assert yd[0] == pytest.approx(icept + slopes[-1] * xd[0], abs=1e-6)


def test_lines_groups_option_points_and_errors(rng, _nsp):
    nsp, x, y, _ = _case_control(rng, _nsp)
    nsp.colocalize("spearman", Y_transform=False, r_to_z=False)
    labels = ["g1"] * 4 + ["g2"] * 8
    fig, axes = nsp.plot(kind="correlation", Y_transform=False, Y_maps="all", X_maps="x1",
                         plot_kwargs={"groups": labels, "points": True}, show=False)
    assert _legend_texts(fig) == ["g1 (n = 4)", "g2 (n = 8)"]
    assert len(axes[0].collections) == len(y)  # one point cloud per row
    # a list of Y maps selects rows (and subsets groups given per Y row)
    fig, axes = nsp.plot(kind="correlation", Y_transform=False, Y_maps=["s0", "s2", "s11"],
                         X_maps="x1", plot_kwargs={"groups": labels}, show=False)
    assert _legend_texts(fig) == ["g1 (n = 2)", "g2 (n = 1)"]
    with pytest.raises(ValueError, match="groups has 3 labels"):
        nsp.plot(kind="correlation", Y_transform=False, Y_maps="all", X_maps="x1",
                 plot_kwargs={"groups": ["a", "b", "c"]}, show=False)
    # several Y rows without an explicit selection: still an error (explicit opt-in)
    with pytest.raises(ValueError, match="Y_maps='all'"):
        nsp.plot(kind="correlation", Y_transform=False, show=False)


def test_lines_partial_slopes_are_partial_correlations(rng, _nsp):
    x = pd.DataFrame(rng.normal(size=(1, N_PARCELS)), index=["a"])
    y = rng.normal(size=(5, N_PARCELS))
    nsp = _nsp(x, y, z=rng.normal(size=(1, N_PARCELS)))
    nsp.colocalize("spearman", r_to_z=False)
    expected = nsp.get_colocalizations("spearman").iloc[:, 0].to_numpy()
    fig, axes = nsp.plot(kind="correlation", Y_maps="all",
                         plot_kwargs={"mean_line": False, "standardize": True}, show=False)
    np.testing.assert_allclose(_line_slopes(axes[0]), expected, atol=1e-6)
    assert "residual" in axes[0].get_ylabel()


def test_lines_subject_wise_transform_keeps_group_labels(rng, _nsp):
    """zscore(b,a) returns one map per group-"b" subject (vs. group "a"): the lines are the
    b subjects only, labelled with their group from transform_y()."""
    nsp, x, y, groups = _case_control(rng, _nsp)
    nsp.transform_y("zscore(b,a)", groups=groups)
    nsp.colocalize("spearman", Y_transform="zscore(b,a)", r_to_z=False)
    fig, axes = nsp.plot(kind="correlation", Y_transform="zscore(b,a)", Y_maps="all",
                         X_maps="x1", plot_kwargs={"line_labels": "groups"}, show=False)
    assert _legend_texts(fig) == ["b (n = 6)"]
    # default for <= 20 rows: one legend entry per map (the subjects), plus the overall mean
    fig, axes = nsp.plot(kind="correlation", Y_transform="zscore(b,a)", Y_maps="all",
                         X_maps="x1", show=False)
    assert _legend_texts(fig) == [f"s{i}" for i in range(6, 12)] + ["Mean"]


def test_lines_per_map_default_legend_and_mean(rng, _nsp):
    """<= 20 Y maps without groups (e.g. ENIGMA maps): own colour and legend entry per map,
    legend only once (last panel), one overall dashed mean line = Fisher-z mean slope."""
    x = pd.DataFrame(rng.normal(size=(3, N_PARCELS)), index=["x1", "x2", "x3"])
    names = [f"enigma_{d}" for d in ("adhd", "asd", "bd", "mdd", "ocd", "scz")]
    y = pd.DataFrame(rng.normal(size=(6, N_PARCELS)), index=names)
    nsp = _nsp(x, y)
    nsp.colocalize("spearman", r_to_z=False)
    r = nsp.get_colocalizations("spearman")
    fig, axes = nsp.plot(kind="correlation", Y_maps="all",
                         plot_kwargs={"ranks": True, "standardize": True}, show=False)
    assert _legend_texts(fig) == names + ["Mean"]   # one legend, right of the panel grid
    (leg_ax, leg), = _shared_legends(fig)
    assert leg_ax is axes[-1]                       # top-right panel (one row of 3)
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    assert leg.get_window_extent(rend).x0 > axes[-1].get_window_extent(rend).x1
    for ax, lab in zip(axes, ["x1", "x2", "x3"]):
        lines = ax.get_lines()
        slopes = _line_slopes(ax)
        np.testing.assert_allclose(slopes[:6], r[lab].to_numpy(), atol=1e-6)
        assert slopes[6] == pytest.approx(np.tanh(np.arctanh(slopes[:6]).mean()), abs=1e-6)
        assert len({tuple(l.get_color()) for l in lines[:6]}) == 6   # distinct colours
        assert lines[6].get_linestyle() == "--"
    with pytest.raises(ValueError, match="line_labels"):
        nsp.plot(kind="correlation", Y_maps="all", plot_kwargs={"line_labels": "x"}, show=False)


def test_lines_legend_readable_labels_and_palette_by_original_label(rng, _nsp):
    """Per-map legend entries use the cleaned map labels (as the heatmap); a palette dict keyed
    by the original Y labels still applies."""
    x = pd.DataFrame(rng.normal(size=(2, N_PARCELS)), index=["x1", "x2"])
    names = ["dx-mdd_age-adult_pub-schmaal2017", "dx-scz_pub-vanerp2018"]
    y = pd.DataFrame(rng.normal(size=(2, N_PARCELS)), index=names)
    nsp = _nsp(x, y)
    nsp.colocalize("spearman")
    fig, axes = nsp.plot(kind="correlation", Y_maps="all", show=False,
                         plot_kwargs={"palette": {names[0]: "red", names[1]: "blue"}})
    assert _legend_texts(fig) == ["MDD (adult)", "SCZ", "Mean"]
    assert [l.get_color() for l in axes[0].get_lines()[:2]] == ["red", "blue"]


def test_lines_tall_legend_columns_keep_panel_size(rng, _nsp):
    """A legend taller than the panels continues in further columns (sections never shrink the
    panels): the own figure gets wider instead, the panels keep their size."""
    x = pd.DataFrame(rng.normal(size=(2, N_PARCELS)), index=["x1", "x2"])
    n = 16
    y = pd.DataFrame(rng.normal(size=(n, N_PARCELS)), index=[f"map{i}" for i in range(n)])
    nsp = _nsp(x, y)
    nsp.colocalize("spearman")
    fig_few, axes_few = nsp.plot(kind="correlation", Y_maps=["map0", "map1"], show=False)
    fig, axes = nsp.plot(kind="correlation", Y_maps="all", show=False)
    assert _legend_texts(fig) == [f"map{i}" for i in range(n)] + ["Mean"]
    for f in (fig_few, fig):
        f.canvas.draw()
    rend, rend_few = fig.canvas.get_renderer(), fig_few.canvas.get_renderer()
    (_, leg), = _shared_legends(fig)
    leg_box, ax_box = leg.get_window_extent(rend), axes[-1].get_window_extent(rend)
    assert leg_box.height <= ax_box.height * 1.3           # columns, not one tall column
    assert fig.get_figwidth() > fig_few.get_figwidth()
    assert ax_box.width == pytest.approx(axes_few[-1].get_window_extent(rend_few).width, rel=0.1)
    assert leg_box.x1 <= fig.bbox.x1 + 1                      # inside the figure


def test_lines_more_than_20_maps_fall_back_to_groups(rng, _nsp):
    x = pd.DataFrame(rng.normal(size=(1, N_PARCELS)), index=["x1"])
    n = 22
    y = pd.DataFrame(rng.normal(size=(n, N_PARCELS)), index=[f"s{i}" for i in range(n)])
    nsp = _nsp(x, y)
    nsp.transform_y("cohen(b,a)", groups=np.array(["a"] * 11 + ["b"] * 11))
    nsp.colocalize("spearman", Y_transform=False, r_to_z=False)
    fig, axes = nsp.plot(kind="correlation", Y_transform=False, Y_maps="all", show=False)
    assert _legend_texts(fig) == ["a (n = 11)", "b (n = 11)"]
    # explicit per-map labels beyond 20 still work (continuous colormap)
    fig, axes = nsp.plot(kind="correlation", Y_transform=False, Y_maps="all",
                         plot_kwargs={"line_labels": "maps"}, show=False)
    assert len(_legend_texts(fig)) == n + 1


@pytest.mark.parametrize("y_rows", [1, 4])
def test_square_panels_by_default(rng, _nsp, y_rows):
    x = pd.DataFrame(rng.normal(size=(2, N_PARCELS)), index=["x1", "x2"])
    nsp = _nsp(x, rng.normal(size=(y_rows, N_PARCELS)))
    nsp.colocalize("spearman")
    y_maps = "all" if y_rows > 1 else None
    fig, axes = nsp.plot(kind="correlation", Y_maps=y_maps, show=False)
    assert all(ax.get_box_aspect() == 1 for ax in axes)
    fig, axes = nsp.plot(kind="correlation", Y_maps=y_maps, plot_kwargs={"box_aspect": None},
                         show=False)
    assert all(ax.get_box_aspect() is None for ax in axes)


# ── Z regression in plots (partial/semi-partial labels, auto title) ──────────────────────────

def _all_texts(fig):
    import matplotlib.text
    return [t.get_text() for t in fig.findobj(matplotlib.text.Text)]


@pytest.mark.parametrize("regress_z, x_res, y_res, label", [
    ("xy", True, True, "partial"),
    ("x", True, False, "semi-partial"),
    ("y", False, True, "semi-partial"),
    (False, False, False, None),
])
def test_correlation_plot_marks_z_regressed_sides(rng, _nsp, regress_z, x_res, y_res, label):
    x = pd.DataFrame(rng.normal(size=(1, N_PARCELS)), index=["a"])
    y = rng.normal(size=(1, N_PARCELS))
    nsp = _nsp(x, y, z=rng.normal(size=(1, N_PARCELS)))
    nsp.colocalize("pearson", regress_z=regress_z, r_to_z=False)
    expected = nsp.get_colocalizations("pearson").iloc[0, 0]
    fig, axes = nsp.plot(kind="correlation", show=False)
    ax = axes[0]
    assert _panel_r(ax) == pytest.approx(expected, abs=0.006)
    assert ("residual" in ax.get_xlabel()) == x_res
    assert ("residual" in ax.get_ylabel()) == y_res
    annot = ax.texts[0].get_text()
    if label == "partial":
        assert annot.startswith("partial ")
    elif label == "semi-partial":
        assert annot.startswith("semi-partial ")
    else:
        assert "partial" not in annot


def test_correlation_plot_clean_y_counts_as_y_regression(rng, _nsp):
    x = pd.DataFrame(rng.normal(size=(1, N_PARCELS)), index=["a"])
    y = rng.normal(size=(1, N_PARCELS))
    nsp = _nsp(x, y, z=rng.normal(size=(1, N_PARCELS)))
    nsp.clean_y(how="within", covariates_within="z", verbose=False)
    nsp.colocalize("spearman", r_to_z=False)  # Z regressed from X only (Y already clean)
    expected = nsp.get_colocalizations("spearman").iloc[0, 0]
    fig, axes = nsp.plot(kind="correlation", show=False)
    assert _panel_r(axes[0]) == pytest.approx(expected, abs=0.006)
    assert "residual" in axes[0].get_xlabel() and "residual" in axes[0].get_ylabel()
    assert axes[0].texts[0].get_text().startswith("partial ")


def test_categorical_auto_title_names_z(rng, _nsp):
    x = pd.DataFrame(rng.normal(size=(3, N_PARCELS)), index=["a", "b", "c"])
    y = rng.normal(size=(1, N_PARCELS))
    z = pd.DataFrame(rng.normal(size=(2, N_PARCELS)), index=["gm_density", "si"])
    nsp = _nsp(x, y, z=z)
    nsp.colocalize("spearman")
    nsp.plot(show=False)
    title = [t for t in _all_texts(plt.gcf()) if "regressed" in t]
    assert title and "Z regressed from X and Y" in title[0]
    assert r"$\mathit{gm\_density}$" in title[0] and r"$\mathit{si}$" in title[0]
    plt.gcf().canvas.draw()  # the math text renders
    # one side only
    nsp.colocalize("spearman", regress_z="x")
    nsp.plot(show=False)
    assert any("Z regressed from X (" in t for t in _all_texts(plt.gcf()))
    # no regression: no line; custom titles are used verbatim
    nsp.colocalize("spearman", regress_z=False)
    nsp.plot(show=False)
    assert not any("regressed" in t for t in _all_texts(plt.gcf()))
    nsp.colocalize("spearman", regress_z=True)
    nsp.plot(title="mine", show=False)
    assert not any("regressed" in t for t in _all_texts(plt.gcf()))


def test_z_regression_label_counts_many_z_maps():
    from nispace.plotting import _z_regression_label, _math_italic
    names = ["a", "b", "c", "d", "e"]
    assert _z_regression_label(True, True, z_names=names) == "Z regressed from X and Y (5 maps)"
    assert _z_regression_label(False, True, zy_matched=True, z_names=names[:2]) == \
        "Y-matched Z regressed from Y (2 maps)"
    assert _z_regression_label(False, False, z_names=names) is None
    assert _math_italic("a_b c-d$") == "$\\mathit{a\\_b\\ c‐d\\$}$"
