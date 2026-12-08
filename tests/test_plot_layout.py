"""Shared plot layout (nispace.core.plot_layout): colorbar label, legend columns; and the
significance legend rows of plotting.print_significance."""

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pytest

from nispace.core import plot_layout as layout


@pytest.fixture(autouse=True)
def _close_figs():
    yield
    plt.close("all")


def _marker():
    return matplotlib.lines.Line2D([], [], marker="o", linestyle="none", color="k")


def _legend(ax):
    legs = [a for a in ax.artists if a.get_gid() == layout.LEGEND_GID]
    assert len(legs) == 1
    return legs[0]


@pytest.mark.parametrize("label, wrapped", [
    ("Spearman's ρ (null-normalized Z)", "Spearman's ρ\n(null-normalized Z)"),
    ("a fairly long colorbar label without brackets", None),
    ("ρ", "ρ"),
])
def test_colorbar_label_longer_than_bar_wraps_and_legend_clears_it(label, wrapped):
    fig, ax = plt.subplots(figsize=(4, 4))
    cax, leg = layout.side_legend(
        ax, [("Significance", [(_marker(), "x")], False)], 10, cmap=plt.get_cmap("viridis"),
        norm=matplotlib.colors.Normalize(0, 1), colorbar_label=label)
    text = cax.yaxis.label.get_text()
    if wrapped is None:          # no bracket: at the space nearest the middle
        assert text.count("\n") == 1 and text.replace("\n", " ") == label
    else:
        assert text == wrapped
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    # the legend starts below the colorbar and below its label
    assert leg.get_window_extent(rend).y1 <= cax.yaxis.label.get_window_extent(rend).y0 + 1
    assert leg.get_window_extent(rend).y1 <= cax.get_window_extent(rend).y0


def test_tall_section_continues_in_columns_under_blank_title():
    fig, ax = plt.subplots(figsize=(3, 2))
    rows = [(_marker(), f"entry {i}") for i in range(30)]
    _, leg = layout.side_legend(ax, [("Y maps", rows, False)], 10)
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    ax_box = ax.get_window_extent(rend)
    room = ax_box.y1 - min(ax_box.y0, ax.xaxis.get_tightbbox(rend).y0)
    assert leg.get_window_extent(rend).height <= room + 0.05 * fig.dpi
    texts = [t.get_text() for t in leg.findobj(matplotlib.text.Text)]
    assert texts.count("Y maps") == 1 and " " in texts     # continuation title
    assert layout.legend_texts(ax) == ["Y maps"] + [f"entry {i}" for i in range(30)]


def test_text_mode_numbers_are_uncorrected_p_with_text_rows():
    """annot_p="text": the number is always the uncorrected p (corrected significance: bold
    label); the legend explains both in text-only rows (handle None)."""
    from nispace.plotting import print_significance
    fig, ax = plt.subplots()
    labels = ["a", "b", "c"]
    ax.barh(range(3), [0.5, 0.3, 0.1])
    ax.set_yticks(range(3), labels)
    p, q = np.array([0.001, 0.03, 0.5]), np.array([0.003, 0.09, 0.5])
    handles, labs = print_significance(ax, p_values=p, q_values=q,
                                       coloc_values=np.array([0.5, 0.3, 0.1]), mode="text",
                                       mc_method="fdr_bh")
    # uncorrected p (a: 0.001, not its q-value 0.003; b: 0.030, not significant after correction)
    assert [t.get_text() for t in ax.texts] == ["0.001", "0.030"]
    assert handles == [None, None]
    assert labs == ["Numbers: $p$ < 0.05 (uncorr.)",
                    f"Bold label: {layout.p_label('fdr_bh')} < 0.05"]
    assert [t.get_weight() for t in ax.get_yticklabels()] == ["bold", "normal", "normal"]


def test_map_labels_stay_unique():
    """Cleaned map labels (heatmap, correlation plot) never merge distinct maps: the
    publication stays where it is the only difference, else the raw IDs are used."""
    from nispace.core.plot import _clean_map_labels
    assert _clean_map_labels(["feature-thickness_pub-hcps1200", "feature-evolexpansion_pub-hill2010",
                              "feature-evolexpansion_pub-xu2020"]) == \
        ["Thickness", "Evolexpansion (hill2010)", "Evolexpansion (xu2020)"]
    assert _clean_map_labels(["dx-mdd_age-adult_pub-schmaal2017", "dx-scz_pub-vanerp2018"]) == \
        ["MDD (adult)", "SCZ"]
    assert _clean_map_labels(["dx-scz_age-allages_pub-x", "network-Visual_hemi-L",
                              "target-T0_tracer-tr0_n-10_pub-auth2010"]) == \
        ["SCZ", "Visual (L)", r"T0 $(\mathrm{Auth2010},\ n=10)$"]
    assert _clean_map_labels([("a",), ("b",)]) == ["a", "b"]
