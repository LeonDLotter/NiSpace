"""nispace._patches: the faster matplotlib/nilearn surface-plot functions must give the
same result as the originals. On matplotlib >= 3.11 the 3D projection patch falls back to
the original; the lowest-versions CI job (matplotlib 3.9) runs the fast path."""

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pytest

import nispace.plotting  # noqa: F401  (applies the patches)
from nispace._patches import _fast_mix_colormaps, apply_surface_plot_patches


def _original_projection():
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    fn = Poly3DCollection.do_3d_projection
    cells = dict(zip(fn.__code__.co_freevars, (c.cell_contents for c in fn.__closure__)))
    return fn, cells["original_fn"]


@pytest.mark.parametrize("mapped", [False, True])
def test_fast_3d_projection_matches_original(mapped):
    patched, original = _original_projection()
    rng = np.random.default_rng(0)
    x, y = rng.uniform(size=(2, 60))
    z = np.sin(3 * x) + y
    out = []
    for fn in (original, patched):
        fig = plt.figure()
        ax = fig.add_subplot(projection="3d")
        ax.view_init(elev=25, azim=40)
        surf = ax.plot_trisurf(x, y, z, cmap="viridis" if mapped else None,
                               color=None if mapped else "C0")
        fig.canvas.draw()  # sets the projection matrix
        zret = fn(surf)
        out.append((zret, [p.vertices.copy() for p in surf.get_paths()],
                    np.asarray(surf.get_facecolor()).copy()))
        plt.close(fig)
    (z0, v0, c0), (z1, v1, c1) = out
    assert np.isclose(z0, z1)
    assert len(v0) == len(v1)
    for a, b in zip(v0, v1):
        np.testing.assert_allclose(a[:3], b[:3], rtol=1e-12)
    np.testing.assert_allclose(c0, c1)


def test_fast_mix_colormaps_porter_duff_over():
    rng = np.random.default_rng(1)
    fg, bg = rng.uniform(size=(2, 50, 4))
    fg[0, 3] = bg[0, 3] = 0  # fully transparent: no 0/0
    mix = _fast_mix_colormaps(fg, bg)
    alpha = fg[:, 3] + bg[:, 3] * (1 - fg[:, 3])
    np.testing.assert_allclose(mix[:, 3], alpha)
    rgb = fg[:, :3] * fg[:, 3:] + bg[:, :3] * bg[:, 3:] * (1 - fg[:, 3:])
    np.testing.assert_allclose(mix[1:, :3], rgb[1:] / alpha[1:, None])
    assert np.isfinite(mix).all()
    with pytest.raises(ValueError, match="different shapes"):
        _fast_mix_colormaps(fg, bg[:10])


def test_patches_are_applied_once():
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    before = Poly3DCollection.do_3d_projection
    apply_surface_plot_patches()
    assert Poly3DCollection.do_3d_projection is before
    import nilearn.plotting.cm as cm
    assert cm.mix_colormaps is _fast_mix_colormaps
