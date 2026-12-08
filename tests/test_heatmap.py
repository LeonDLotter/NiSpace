"""nispace.plotting.heatmap: cell geometry and colours against ground truth, encodings,
seaborn mask semantics, significance symbols, legend markers that keep the cell size (dpi,
resize), legend placement without overlaps, groups, input validation."""

import numpy as np
import pandas as pd
import pytest
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.patches import Polygon

from nispace.plotting import heatmap


@pytest.fixture(autouse=True)
def _close():
    yield
    plt.close("all")


@pytest.fixture
def mats():
    rng = np.random.default_rng(0)
    nr, nc = 6, 9
    data = pd.DataFrame(rng.uniform(-0.8, 0.6, (nr, nc)),
                        index=[f"x{i}" for i in range(nr)], columns=[f"y{j}" for j in range(nc)])
    p = pd.DataFrame(rng.uniform(0, 0.2, (nr, nc)), index=data.index, columns=data.columns)
    p.iloc[0, :3] = 0.001
    p.iloc[1, :2] = 0.03
    pc = p * 3
    pc.iloc[0, :3] = 0.004
    z = pd.DataFrame(rng.normal(0, 2, (nr, nc)), index=data.index, columns=data.columns)
    return data, p, pc, z


def _cells(res):
    """(centre x, centre y, width) of each cell polygon of the main collection."""
    out = []
    for path in res.collection.get_paths():
        v = path.vertices
        out.append(((v[:, 0].max() + v[:, 0].min()) / 2, (v[:, 1].max() + v[:, 1].min()) / 2,
                    v[:, 0].max() - v[:, 0].min()))
    return np.array(out)


def _cell_px(ax):
    t = ax.transData
    return abs(t.transform((1, 0))[0] - t.transform((0, 0))[0])


def _legend_polys(res):
    return [a for a in res.legend.findobj(Polygon)]


# ── colours and geometry ─────────────────────────────────────────────────────────────────────

def test_colors_match_cmap_ground_truth(mats):
    data = mats[0]
    res = heatmap(data)
    lim = np.abs(data.values).max()
    expected = mpl.colormaps["RdBu_r"](mpl.colors.Normalize(-lim, lim)(data.values.ravel()))
    # cells are drawn in row-major order (one shape -> one block)
    np.testing.assert_allclose(res.collection.get_facecolors(), expected)
    c = _cells(res)
    np.testing.assert_allclose(c[:, 0], np.tile(np.arange(data.shape[1]), data.shape[0]))
    np.testing.assert_allclose(c[:, 1], np.repeat(np.arange(data.shape[0]), data.shape[1]))
    np.testing.assert_allclose(c[:, 2], 1.0)
    assert res.ax.get_ylim() == (data.shape[0] - 0.5, -0.5)   # first row on top
    assert [t.get_text() for t in res.ax.get_xticklabels()] == list(data.columns)
    assert [t.get_text() for t in res.ax.get_yticklabels()] == list(data.index)


def test_sequential_scale_and_limits():
    data = np.arange(12, dtype=float).reshape(3, 4)
    res = heatmap(data)
    expected = mpl.colormaps["viridis"](mpl.colors.Normalize(0, 11)(data.ravel()))
    np.testing.assert_allclose(res.collection.get_facecolors(), expected)
    res = heatmap(data, vmin=2, vmax=8, cmap="magma")
    expected = mpl.colormaps["magma"](mpl.colors.Normalize(2, 8)(data.ravel()))
    np.testing.assert_allclose(res.collection.get_facecolors(), expected)


def test_nan_cells_get_nan_color():
    data = np.array([[0.5, np.nan], [-0.2, 0.1]])
    res = heatmap(data, nan_color="red")
    np.testing.assert_allclose(res.collection.get_facecolors()[1], mpl.colors.to_rgba("red"))


def test_mask_follows_seaborn(mats):
    data = mats[0]
    mask = np.zeros(data.shape, bool)
    mask[0, 0] = mask[2, 3] = True     # True = hidden (seaborn)
    res = heatmap(data, mask=mask)
    c = _cells(res)
    assert len(c) == data.size - 2
    drawn = {(int(round(x)), int(round(y))) for x, y, _ in c}
    assert (0, 0) not in drawn and (3, 2) not in drawn


def test_size_mapping_area_and_width():
    sizes = np.array([[0.0, 1.0, 4.0]])
    res = heatmap(sizes=sizes, size_range=(0.2, 1.0), size_limits=(0, 4))
    w = _cells(res)[:, 2]
    a = 0.2 ** 2 + np.array([0, 0.25, 1]) * (1 - 0.2 ** 2)       # area linear in value
    np.testing.assert_allclose(w, np.sqrt(a))
    res = heatmap(sizes=sizes, size_range=(0.2, 1.0), size_limits=(0, 4), size_scale="width")
    np.testing.assert_allclose(_cells(res)[:, 2], 0.2 + np.array([0, 0.25, 1]) * 0.8)


def test_area_equal_shapes():
    tiers = np.array([["a", "b", "c"]])
    res = heatmap(tiers=tiers, tier_map={"a": "square", "b": "circle", "c": "diamond"})
    areas = []
    for path in res.collection.get_paths():
        x, y = path.vertices[:, 0], path.vertices[:, 1]
        areas.append(0.5 * abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1))))
    # equal areas (48-gon circle: ~0.3 % short), normalized so the largest shape (the diamond,
    # whose corners reach the cell edges) fits the cell: area 1/2
    np.testing.assert_allclose(areas, 0.5, rtol=0.01)


@pytest.mark.parametrize("kwargs", [dict(encoding="z"), dict(encoding=None, shape="diamond"),
                                    dict(tiers_map=True)])
def test_no_marker_extends_beyond_cell(mats, kwargs):
    data, p, pc, z = mats
    z = z * 10                                     # all |z| beyond the cap -> largest markers
    if kwargs.pop("tiers_map", False):
        t = np.where(p.values < 0.05, "a", "b")
        res = heatmap(data, tiers=t, tier_map={"a": "circle", "b": "square"})
    else:
        res = heatmap(data, p=p, pc=pc, z=z, **kwargs)
    for path, (cx, cy, _) in zip(res.collection.get_paths(), _cells(res)):
        v = path.vertices
        assert np.abs(v[:, 0] - cx).max() <= 0.5 + 1e-9
        assert np.abs(v[:, 1] - cy).max() <= 0.5 + 1e-9


# ── encodings ────────────────────────────────────────────────────────────────────────────────

def test_encoding_tiers_sizes(mats):
    data, p, pc, _ = mats
    res = heatmap(data, p=p, pc=pc, mc_method="fdr_bh")
    w = _cells(res)[:, 2]
    exp = np.where(pc.values.ravel() < 0.05, 1.0,
                   np.where(p.values.ravel() < 0.05, 0.62, 0.3))
    # collection holds squares only, in row-major order
    np.testing.assert_allclose(w, exp)
    labels = [t.get_text() for t in res.legend.findobj(mpl.text.Text)]
    assert "Significance" in labels and "n.s." in labels
    assert any("fdr" in l for l in labels)
    assert len(res.ax.collections) == 2      # grey background + cells
    # without pc: two tiers
    res = heatmap(data, p=p)
    np.testing.assert_allclose(_cells(res)[:, 2], np.where(p.values.ravel() < 0.05, 1.0, 0.3))


def test_encoding_z(mats):
    data, p, pc, z = mats
    res = heatmap(data, p=p, pc=pc, z=z, encoding="z")
    c = _cells(res)
    f = np.clip(np.abs(z.values.ravel()) / 4, 0, 1)
    np.testing.assert_allclose(c[:, 2], np.sqrt(0.12 ** 2 + f * (1 - 0.12 ** 2)),
                               rtol=0.01)   # circles only: full size = cell width
    # significance symbols on their cells: ★ corrected, ☆ uncorrected only
    expected = {(r, c): "★" if pc.values[r, c] < 0.05 else "☆"
                for r, c in zip(*np.where(p.values < 0.05))}
    assert _symbol_cells(res) == expected
    assert set(_symbol_cells(heatmap(data, p=p, z=z)).values()) == {"☆"}    # without pc
    legend_txt = [t.get_text() for t in res.legend.findobj(mpl.text.Text)]
    assert "Significance" in legend_txt and "★" in legend_txt and "☆" in legend_txt
    assert "≥ 4" in legend_txt                    # capped top size


def _anchor(t):
    """Data position of a text: the anchor of an annotation, else its position."""
    return t.xy if isinstance(t, mpl.text.Annotation) else t.get_position()


def _symbol_cells(res):
    return {(round(_anchor(t)[1]), round(_anchor(t)[0])): t.get_text()
            for t in res.ax.texts if t.get_text() in ("★", "☆")}


def test_encoding_auto_prefers_z_then_tiers(mats):
    data, p, pc, z = mats
    res_z = heatmap(data, p=p, pc=pc, z=z)
    assert len(_symbol_cells(res_z)) > 0          # z -> symbols on
    np.testing.assert_allclose(_cells(res_z), _cells(heatmap(data, p=p, pc=pc, z=z,
                                                             encoding="z")))
    res_t = heatmap(data, p=p, pc=pc)              # no z -> tiers, no symbols
    assert set(np.round(_cells(res_t)[:, 2], 2)) <= {1.0, 0.62, 0.3}
    assert len(res_t.ax.texts) == 0


def test_symbols_corrected_only_and_large_auto(mats):
    data, p, pc, z = mats
    assert set(_symbol_cells(heatmap(data, p=p, pc=pc, z=z, symbols="corrected"))
               .values()) == {"★"}
    rng = np.random.default_rng(1)
    big = rng.normal(0, 1, (30, 4))
    bp = np.full((30, 4), 0.01)
    bpc = np.full((30, 4), 0.2)
    bpc[0, 0] = 0.01
    res = heatmap(big, p=bp, pc=bpc, z=big * 2)     # >= 30 rows: only ★ by default
    assert [t.get_text() for t in res.ax.texts] == ["★"]


def test_z_nan_cells_get_no_marker(mats):
    data, p, pc, z = mats
    z = z.copy()
    z.iloc[2, 4] = np.nan
    res = heatmap(data, z=z)
    centres = {(round(y), round(x)) for x, y, _ in _cells(res)}
    assert (2, 4) not in centres and len(centres) == data.size - 1


def test_symbols_validation(mats):
    data, p, pc, z = mats
    with pytest.raises(ValueError, match="symbols must be"):
        heatmap(data, p=p, z=z, symbols="stars")
    with pytest.raises(ValueError, match="symbols needs p"):
        heatmap(data, z=z, symbols=True)
    with pytest.raises(TypeError, match="symbol_kwargs"):
        heatmap(data, p=p, z=z, symbol_kwargs={"size": 3})


def test_highlight_true_uses_pc(mats):
    data, p, pc, _ = mats
    res = heatmap(data, pc=pc, highlight=True, encoding=None)
    assert len(res.ax.collections[-1].get_paths()) == int((pc.values < 0.05).sum())


# ── legend stability and placement ───────────────────────────────────────────────────────────

def test_legend_markers_match_cells_any_dpi_and_size(mats):
    data, p, pc, _ = mats
    res = heatmap(data, p=p, pc=pc)
    fig, ax = res.fig, res.ax
    for step in range(2):
        for dpi in (72, 150, 300):
            fig.set_dpi(dpi)
            fig.canvas.draw()
            full = _legend_polys(res)[0].get_window_extent()   # first tier: full cell
            assert full.width == pytest.approx(_cell_px(ax), rel=1e-6)
            # legend and colorbar right of the heatmap
            assert res.legend.get_window_extent().x0 > ax.get_window_extent().x1
            assert res.cax.get_window_extent().x0 > ax.get_window_extent().x1
        fig.set_size_inches(fig.get_size_inches() * [1.7, 0.6])


def test_colorbar_label_rotated_and_user_cax(mats):
    data = mats[0]
    res = heatmap(data, colorbar_label="rho")
    assert res.cax.get_ylabel() == "rho"
    fig, (ax, cax) = plt.subplots(1, 2)
    res = heatmap(data, ax=ax, cax=cax)
    assert res.cax is cax
    assert heatmap(data, colorbar=False).cax is None


# ── groups ───────────────────────────────────────────────────────────────────────────────

def test_groups_lines_and_labels(mats):
    data = mats[0]
    rows = ["a", "a", "b", "b", "b", "c"]
    cols = ["s1"] * 4 + ["s2"] * 5
    res = heatmap(data, row_groups=rows, col_groups=cols)
    labels = [t.get_text() for t in res.ax.texts]
    assert sorted(labels) == ["a", "b", "c", "s1", "s2"]
    assert len(res.ax.lines) == 2 + 1          # separators between groups


# ── validation ───────────────────────────────────────────────────────────────────────────────

def test_input_errors(mats):
    data, p, pc, z = mats
    with pytest.raises(ValueError, match="same shape"):
        heatmap(data, p=p.iloc[:, :3])
    with pytest.raises(ValueError, match="at least one"):
        heatmap()
    with pytest.raises(ValueError, match="encoding"):
        heatmap(data, encoding="dots")
    with pytest.raises(ValueError, match="needs z"):
        heatmap(data, encoding="z")
    with pytest.raises(ValueError, match="needs p"):
        heatmap(data, encoding="tiers")
    with pytest.raises(KeyError, match="tier_map"):
        heatmap(tiers=np.array([["a", "b"]]), tier_map={"a": "square"})
    with pytest.raises(ValueError, match="row_groups"):
        heatmap(data, row_groups=["a"])
    with pytest.raises(ValueError, match="shape"):
        heatmap(data, shape="triangle")
    with pytest.raises(ValueError, match="linewidth"):
        heatmap(data, linewidth="thick")


@pytest.mark.parametrize("kw", ["colorbar_kwargs", "highlight_kwargs", "group_kwargs",
                                "symbol_kwargs"])
def test_unknown_option_keys_raise(mats, kw):
    data, p, pc, z = mats
    with pytest.raises(TypeError, match="unexpected keyword|not_an_option"):
        heatmap(data, p=p, z=z, **{kw: {"not_an_option": 1}})


@pytest.mark.parametrize("n_rows", [1, 3, 7, 30])
def test_legend_does_not_overlap_colorbar_or_leave_the_plot(n_rows):
    """Wherever the legend goes (below the colorbar, beside it, in columns), it overlaps
    neither the colorbar nor its label, starts no higher than the plot, and (when there is
    room, i.e. not for a single row) ends above the bottom of the column labels."""
    rng = np.random.default_rng(n_rows)
    shape = (n_rows, 6)
    res = heatmap(rng.uniform(-1, 1, shape), p=rng.uniform(0, 0.1, shape),
                  pc=rng.uniform(0, 0.2, shape), z=rng.normal(0, 2, shape),
                  colorbar_label="Spearman's ρ (null-normalized Z)",
                  xticklabels=[f"label {i}" for i in range(6)])
    fig = res.fig
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    leg, cb, ax = (res.legend.get_window_extent(r), res.cax.get_tightbbox(r),
                   res.ax.get_window_extent(r))
    assert not leg.overlaps(cb)
    assert leg.y1 <= ax.y1 + 1
    if n_rows > 1:
        assert leg.y0 >= res.ax.xaxis.get_tightbbox(r).y0 - 0.05 * fig.dpi
