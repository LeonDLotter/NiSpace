"""Smoke test for NiSpace.plot_brain() (surface rendering via brainplot())
against real parcellation geometry -- the actual image-rendering path that
tests/test_plotting_smoke.py's synthetic kind="categorical" tests can't
reach (brainplot() needs a real fitted Parcellation with loadable surface/
volume template assets). Well-formedness only, not pixel-level correctness.
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pytest

from nispace import NiSpace
from nispace.datasets import fetch_reference


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


def test_plot_brain_surface_smoke():
    x_df = fetch_reference("rsn", parcellation="Yan100", print_references=False, verbose=False)
    y = x_df.iloc[[0]].copy()
    y.index = ["y0"]
    nsp = NiSpace(x=x_df.iloc[1:4], y=y, parcellation="Yan100", verbose=False,
                  n_proc=1)
    nsp.fit()

    fig, axes = nsp.plot_brain(data="Y", show=False, verbose=False)
    assert isinstance(fig, plt.Figure)


def _colorbar_limits(fig):
    return [(a._colorbar.norm.vmin, a._colorbar.norm.vmax)
            for a in fig.axes if getattr(a, "_colorbar", None) is not None]


def test_brainplot_combined_respects_shared_colorscale():
    """Combined (cx+sc) plots used to force one shared colorscale across maps. Now
    shared_colorscale controls sharing across maps, while each map's limits still come
    from its full row (cx AND sc parcels), so its cx and sc panels share one scale."""
    import numpy as np
    import pandas as pd
    from nispace.plotting import brainplot

    cols = fetch_reference("tpm", maps=["gm"], parcellation="Yan200+TianS2",
                           print_references=False, verbose=False).columns
    n_cx, n_sc = 200, len(cols) - 200
    # sc ranges above cx ranges: per-map vmax must come from the sc part
    a = np.r_[np.linspace(1, 2, n_cx), np.linspace(3, 4, n_sc)]
    b = np.r_[np.linspace(10, 20, n_cx), np.linspace(30, 40, n_sc)]
    df = pd.DataFrame([a, b], index=["a", "b"], columns=cols)

    fig, _ = brainplot(df, parcellation="Yan200+TianS2", shared_colorscale=False)
    np.testing.assert_allclose(_colorbar_limits(fig), [(1, 4), (10, 40)])
    plt.close(fig)

    fig, _ = brainplot(df, parcellation="Yan200+TianS2", shared_colorscale=True)
    np.testing.assert_allclose(_colorbar_limits(fig), [(1, 40), (1, 40)])


def test_view_surf_parcel_and_vertex_data(monkeypatch):
    import numpy as np
    import nispace.plotting as npl
    from neuromaps.images import load_gifti
    from nispace.datasets import fetch_parcellation, fetch_template

    captured = {}

    def fake_view(surf_map, surf_mesh, **kw):
        captured.update(surf_map=surf_map, surf_mesh=surf_mesh, kw=kw)
        return "view"

    monkeypatch.setattr(npl, "view_surf_nilearn", fake_view)
    parc = fetch_parcellation("Yan100", space="fsaverage", verbose=False)
    lab_r = parc.get_image()[1].agg_data()
    ids_r = np.trim_zeros(np.unique(lab_r))
    data = np.arange(len(ids_r), dtype=float) + 1
    data[3] = np.nan

    assert npl.view_surf(data, parcellation="Yan100", hemi="R", replace_nan=-5) == "view"
    vmap = captured["surf_map"]
    for i, pid in enumerate(ids_r):
        assert np.all(vmap[lab_r == pid] == (-5 if i == 3 else data[i]))
    assert np.all(vmap[lab_r == 0] == -5)  # medial wall
    assert captured["kw"] == {"cmap": "RdBu_r"}

    n_vert = load_gifti(fetch_template("fsaverage", hemi="L", verbose=False)).agg_data()[0].shape[0]
    vert = np.random.default_rng(0).normal(size=n_vert)
    npl.view_surf(vert, hemi="L", cmap="viridis")
    np.testing.assert_array_equal(captured["surf_map"], vert)
    assert captured["kw"] == {"cmap": "viridis"}
    with pytest.raises(ValueError, match="number of template vertices"):
        npl.view_surf(vert[:10], hemi="L")


def _combined_data():
    import numpy as np
    import pandas as pd
    cols = fetch_reference("tpm", maps=["gm"], parcellation="Yan200+TianS2",
                           print_references=False, verbose=False).columns
    return pd.DataFrame(np.random.default_rng(0).normal(size=(2, len(cols))),
                        index=["a", "b"], columns=cols)


def test_brainplot_combined_requested_space_must_be_drawn():
    """A space that is not drawn for the chosen level/kind used to be replaced by a
    default space without notice; it now raises and lists the usable spaces."""
    from nispace.plotting import brainplot
    df = _combined_data()
    with pytest.raises(ValueError, match="space='fsXYZ' is not available.*Available"):
        brainplot(df, parcellation="Yan200+TianS2", level="cx", kind="surface",
                  space="fsXYZ")
    # cortex drawn as glass brain: only MNI spaces are drawn, a surface space is not
    with pytest.raises(ValueError, match="space='fsLR' is not available"):
        brainplot(df, parcellation="Yan200+TianS2", level="cx", kind="glass",
                  space="fsLR")
    # a usable space still works
    fig, _ = brainplot(df, parcellation="Yan200+TianS2", level="cx", kind="surface",
                       space="fsLR")
    assert isinstance(fig, plt.Figure)


def test_brainplot_combined_all_nan_map():
    from nispace.plotting import brainplot
    df = _combined_data()
    df.iloc[1] = float("nan")
    for kw in (dict(), dict(level="sc"), dict(shared_colorscale=True)):
        fig, axes = brainplot(df, parcellation="Yan200+TianS2", **kw)
        assert isinstance(fig, plt.Figure)
        plt.close("all")


def test_brainplot_tuple_kind_needs_wholebrain():
    from nispace.plotting import brainplot
    df = _combined_data()
    with pytest.raises(ValueError, match="need level='wholebrain'"):
        brainplot(df, parcellation="Yan200+TianS2", kind=("surface", "glass"))
    fig, _ = brainplot(df, parcellation="Yan200+TianS2", kind=("surface", "glass"),
                       level="wholebrain")
    assert isinstance(fig, plt.Figure)
