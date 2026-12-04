"""brainplot(darkness=): sulcal shading of surface plots as in nilearn < 0.13.

nilearn 0.13 removed ``plot_surf(darkness=)``; brainplot rescales the background map
itself. Ground truth is nilearn's own face-colour function: fed with the rescaled map,
it must give the colours of the nilearn < 0.13 formula
``gray_r(minmax(face_means) * darkness)``.
"""

import matplotlib
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pytest
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from nilearn.plotting.surface._matplotlib_backend import _compute_facecolors

import nispace.plotting as npl
from nispace.plotting import _darken_surface_bg, brainplot
from tests.conftest import _icosphere


@pytest.fixture(autouse=True)
def _close():
    yield
    plt.close("all")


@pytest.fixture
def mesh():
    coords, faces = _icosphere(n_sub=2)
    sulc = coords[:, 0] / 10 + np.sin(coords[:, 1] / 15)  # range about -11 to 11
    return coords, faces, sulc


def _old_nilearn_facecolors(bg, faces, darkness):
    """nilearn 0.12 ``_compute_facecolors_matplotlib`` with a background map, alpha 1."""
    f = bg[faces].mean(axis=1)
    if f.min() < 0 or f.max() > 1:
        f = matplotlib.colors.Normalize(f.min(), f.max())(f)
    return plt.cm.gray_r(f * darkness)


@pytest.mark.parametrize("darkness", [0, 0.3, 0.7, 1])
@pytest.mark.parametrize("shift", [0, "unit"])
def test_rescaled_background_reproduces_old_nilearn(mesh, darkness, shift):
    coords, faces, sulc = mesh
    if shift == "unit":  # already within [0, 1]: nilearn did not rescale it
        sulc = (sulc - sulc.min()) / (sulc.max() - sulc.min()) * 0.8 + 0.1
    got = _compute_facecolors(_darken_surface_bg(sulc, faces, darkness), faces,
                              len(coords), alpha=1)
    np.testing.assert_allclose(got, _old_nilearn_facecolors(sulc, faces, darkness),
                               atol=1e-6)


def test_darkness_none_and_no_background_pass_through(mesh):
    _, faces, sulc = mesh
    assert _darken_surface_bg(sulc, faces, None) is sulc
    assert _darken_surface_bg(None, faces, 0.7) is None
    # constant background: no division by zero
    np.testing.assert_array_equal(_darken_surface_bg(np.full(len(sulc), 3.0), faces, 0.5),
                                  1.5)


# -- the brainplot() path, offline: GIfTI input on icosphere "templates" --

@pytest.fixture
def surf_assets(monkeypatch, mesh):
    coords, faces, sulc = mesh

    def gii(*arrays):
        return nib.GiftiImage(darrays=[nib.gifti.GiftiDataArray(a) for a in arrays])

    def fake_assets(surf_mesh, res=None):
        surf = gii(coords, faces)
        return (surf, surf), (sulc, sulc), (np.ones(len(coords)), np.ones(len(coords)))

    monkeypatch.setattr(npl, "_load_fslr_assets", fake_assets)
    monkeypatch.setattr(npl, "_load_fsaverage_assets", fake_assets)
    data = np.where(coords[:, 2] > 30, coords[:, 2], np.nan).astype(np.float32)
    return gii(data), gii(data), faces, sulc, data


def _face_colors(fig):
    axes = list(fig.axes)
    for a in axes:
        axes.extend(a.child_axes)  # the 3D views are inset axes of each map's axes
    cols = [c for a in axes for c in a.collections if isinstance(c, Poly3DCollection)]
    assert len(cols) == 1
    # face colours in mesh order (get_facecolor() is depth-sorted once drawn)
    return cols[0]._facecolor3d


@pytest.mark.parametrize("darkness", [0, 0.3, 0.7, 1])
def test_brainplot_background_faces_use_darkness(surf_assets, darkness):
    lh, rh, faces, sulc, data = surf_assets
    fig, _ = brainplot((lh, rh), kind="surface", views=["left_lateral"], darkness=darkness,
                       colorbar=False, title=None)
    fc = _face_colors(fig)
    no_data = np.isnan(data[faces]).any(axis=1)  # these faces show only the background
    assert 0 < no_data.sum() < len(faces)
    np.testing.assert_allclose(fc[no_data],
                               _old_nilearn_facecolors(sulc, faces, darkness)[no_data],
                               atol=1e-6)


def test_brainplot_darkness_shades_data_faces(surf_assets):
    """With alpha < 1 the background shows through the data: darker with more darkness."""
    lh, rh, faces, _, data = surf_assets
    kw = dict(kind="surface", views=["left_lateral"], colorbar=False, title=None, alpha=0.8)
    has_data = ~np.isnan(data[faces]).any(axis=1)
    light = _face_colors(brainplot((lh, rh), darkness=0, **kw)[0])[has_data, :3]
    dark = _face_colors(brainplot((lh, rh), darkness=1, **kw)[0])[has_data, :3]
    assert np.all(dark <= light + 1e-9) and np.any(dark < light - 0.01)


def test_brainplot_darkness_none_is_nilearn_default(surf_assets):
    lh, rh, *_ = surf_assets
    kw = dict(kind="surface", views=["left_lateral"], colorbar=False, title=None)
    np.testing.assert_allclose(_face_colors(brainplot((lh, rh), darkness=None, **kw)[0]),
                               _face_colors(brainplot((lh, rh), darkness=1, **kw)[0]),
                               atol=1e-6)


@pytest.mark.parametrize("bad", [-0.1, 1.5, "dark", True, [0.5]])
def test_darkness_validation(surf_assets, bad):
    lh, rh, *_ = surf_assets
    with pytest.raises(ValueError, match="'darkness' must be a number between 0 and 1"):
        brainplot((lh, rh), kind="surface", darkness=bad)
