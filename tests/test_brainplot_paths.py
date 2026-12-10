"""brainplot(): volume rendering options and input types on the fake parcellation.

Template downloads are blocked (``_no_templates``), so every case here runs offline;
``kind="slice"`` gets an explicit ``bg_img``. Surface and combined layouts need real
templates and are tested in tests/integration/test_plot_brain_real.py.
"""

import matplotlib
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pandas as pd
import pytest

import nispace.datasets
import nispace.plotting
from nispace.plotting import brainplot


@pytest.fixture(autouse=True)
def _no_templates(monkeypatch):
    def _blocked(*args, **kwargs):
        raise AssertionError("fetch_template called in an offline test")
    monkeypatch.setattr(nispace.plotting, "fetch_template", _blocked)
    monkeypatch.setattr(nispace.datasets, "fetch_template", _blocked)
    yield
    plt.close("all")


@pytest.fixture
def x(fake_parc_data):
    labels = fake_parc_data[1]
    return pd.DataFrame(np.random.default_rng(0).normal(size=(2, len(labels))),
                        index=["a", "b"], columns=labels)


@pytest.fixture
def bg(fake_maps):
    return fake_maps(1, noise=0)[0]


def _images(fig):
    return [im for ax in fig.axes for im in ax.get_images()]


def test_glass_without_brain_outline_and_zoomed(x, fake_parcellation):
    fig0, _ = brainplot(x.iloc[[0]], parcellation=fake_parcellation, display_mode="x")
    lim0 = [a.get_xlim() for a in fig0.axes if a.get_images()][0]
    fig, _ = brainplot(x.iloc[[0]], parcellation=fake_parcellation, display_mode="x",
                       draw_brain=False, zoom=2.0)
    view = [a for a in fig.axes if a.get_images()][0]
    assert not any(p.get_visible() for p in view.patches)
    assert np.isclose(np.diff(view.get_xlim())[0], np.diff(lim0)[0] / 2)


@pytest.mark.parametrize("display_mode", ["ortho", "lyrz"])
def test_glass_multi_view_layouts(x, fake_parcellation, display_mode):
    fig, axes = brainplot(x.iloc[[0]], parcellation=fake_parcellation,
                          display_mode=display_mode)
    assert len(axes) == 1
    views = [a for a in fig.axes if a.get_images()]
    assert len(views) == {"ortho": 3, "lyrz": 4}[display_mode]
    # views are fitted side by side inside the map's axes, without overlap
    boxes = sorted((a.get_position().x0, a.get_position().x1) for a in views)
    assert all(b[0] >= a[1] - 1e-6 for a, b in zip(boxes, boxes[1:]))


def test_slice_with_background_image(x, fake_parcellation, bg):
    fig, axes = brainplot(x.iloc[[0]], parcellation=fake_parcellation, kind="slice",
                          bg_img=bg, display_mode="z", cut_coords=[0, 20])
    assert len(axes) == 1 and len(_images(fig)) >= 2  # background + data per cut


@pytest.mark.parametrize("as_type", ["ndarray", "series", "nifti_parcellation"])
def test_input_types_give_same_image(x, fake_parcellation, fake_parc_data, as_type):
    ref_fig, _ = brainplot(x.iloc[[0]], parcellation=fake_parcellation)
    ref = [im.get_array() for im in _images(ref_fig)]
    data, parc = {
        "ndarray": (x.values[[0]], fake_parcellation),
        "series": (x.iloc[0], fake_parcellation),
        "nifti_parcellation": (x.iloc[[0]], fake_parc_data[0]),
    }[as_type]
    fig, _ = brainplot(data, parcellation=parc)
    got = [im.get_array() for im in _images(fig)]
    assert len(got) == len(ref)
    for a, b in zip(got, ref):
        np.testing.assert_array_equal(np.ma.filled(a, np.nan), np.ma.filled(b, np.nan))


@pytest.mark.parametrize("as_type", ["dataframe", "series"])
def test_tabular_data_matched_to_parcels_by_label(x, fake_parcellation, as_type):
    ref = [im.get_array() for im in _images(brainplot(x.iloc[[0]], parcellation=fake_parcellation)[0])]
    shuffled = list(np.random.default_rng(1).permutation(x.columns))
    data = x.iloc[[0]][shuffled] if as_type == "dataframe" else x.iloc[0][shuffled]
    got = [im.get_array() for im in _images(brainplot(data, parcellation=fake_parcellation)[0])]
    for a, b in zip(got, ref):
        np.testing.assert_array_equal(np.ma.filled(a, np.nan), np.ma.filled(b, np.nan))
    with pytest.raises(ValueError, match="do not match the parcel labels"):
        brainplot(x.iloc[[0]].rename(columns=lambda c: c + "_"), parcellation=fake_parcellation)


def test_raw_nifti_input(bg):
    fig, axes = brainplot(bg)
    assert len(axes) == 1 and _images(fig)
    fig, axes = brainplot([bg, bg], ncols=2)
    assert len(axes) == 2


def test_input_errors(x, fake_parcellation):
    with pytest.raises(ValueError, match="'data' is empty"):
        brainplot(x.iloc[[]], parcellation=fake_parcellation)
    with pytest.raises(ValueError, match="4D NIfTI"):
        brainplot(nib.Nifti1Image(np.zeros((3, 3, 3, 2), np.float32), np.eye(4)))
    with pytest.raises(ValueError, match="must be 'surface', 'glass'"):
        brainplot(x.iloc[[0]], parcellation=fake_parcellation, kind=("glass", "glass"))


def test_axes_without_fig_are_used(x, fake_parcellation):
    plt.close("all")
    fig, ax = plt.subplots(1, 2)
    out_fig, out_axes = brainplot(x, parcellation=fake_parcellation, axes=ax)
    assert out_fig is fig and plt.get_fignums() == [fig.number]  # no new figure
    assert len(_images(fig)) > 0
    with pytest.raises(TypeError, match="matplotlib Axes"):
        brainplot(x, parcellation=fake_parcellation, axes=[1, 2])
    with pytest.raises(ValueError, match="grid requires 2"):
        brainplot(x, parcellation=fake_parcellation, axes=ax[:1])


def test_shared_colorscale_dark_background(x, fake_parcellation):
    fig, axes = brainplot(x, parcellation=fake_parcellation, shared_colorscale=True, ncols=2,
                          black_bg=True)
    clims = {tuple(np.round(im.get_clim(), 6)) for im in _images(fig)} - {(0.0, 0.0)}
    assert len(clims) == 1
    assert matplotlib.colors.to_hex(fig.get_facecolor()) == "#000000"


def test_all_nan_map_is_drawn_blank(x, fake_parcellation):
    """A map without any finite value used to crash the colour-range step (min of an
    empty array); it is now drawn blank next to the other maps."""
    xn = x.copy()
    xn.iloc[1] = np.nan
    for shared in (False, True):
        fig, axes = brainplot(xn, parcellation=fake_parcellation, ncols=2,
                              shared_colorscale=shared)
        assert len(axes) == 2 and _images(fig)
        # the finite map keeps its own range
        clims = {tuple(np.round(im.get_clim(), 6)) for im in _images(fig)}
        assert all(np.isfinite(c).all() for c in clims)
        plt.close("all")
    xn.iloc[:] = np.nan
    fig, axes = brainplot(xn, parcellation=fake_parcellation, ncols=2)
    assert len(axes) == 2


def test_auto_vmin_vmax_without_finite_values():
    from nispace.plotting import _auto_vmin_vmax
    for symmetric in (False, True):
        out = _auto_vmin_vmax(np.array([np.nan, np.inf]), symmetric)
        assert np.isfinite(out).all() and out[0] < out[1]
    # explicit limits still win
    assert tuple(_auto_vmin_vmax(np.array([np.nan]), False, vmin=2, vmax=5))[:2] == (2.0, 5.0)


def test_tuple_kind_error_names_level(x, fake_parcellation):
    with pytest.raises(ValueError, match="need level='wholebrain'"):
        brainplot(x.iloc[[0]], parcellation=fake_parcellation, kind=("glass", "slice"))
    with pytest.raises(ValueError, match="need level='wholebrain'"):
        brainplot(x.iloc[[0]], parcellation=fake_parcellation, kind="surface+glass")


@pytest.mark.parametrize("loader, mesh", [("_load_fslr_assets", "pial"),
                                          ("_load_fsaverage_assets", "veryinflated")])
def test_unavailable_surf_mesh_raises(loader, mesh):
    """Used to warn and draw on another mesh (checked before any template is fetched)."""
    with pytest.raises(ValueError, match=f"surf_mesh='{mesh}' not available"):
        getattr(nispace.plotting, loader)(mesh)
