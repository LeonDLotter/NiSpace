"""Categorical plot labels Fisher-z "rho" as z(ρ) (Spearman) or z(r) (Pearson): colocalize(r_to_z=True) (the default) and XSEA
store arctanh(rho); only r_to_z=False stores plain rho.

Runs on the synthetic fake parcellation (conftest.py); the parcellation is only a vehicle here."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from nispace import NiSpace

N_PARCELS = 24  # fake_parcellation


@pytest.fixture(autouse=True)
def _close_figs():
    yield
    plt.close("all")


def _label(out):
    fig, ax, _ = out if isinstance(out, tuple) else next(iter(out.values()))
    return ax.get_xlabel() + ax.get_ylabel()


@pytest.fixture
def _nsp(fake_parcellation):
    def make(rng, x_index=None):
        x = pd.DataFrame(rng.normal(size=(4, N_PARCELS)), index=x_index)
        return NiSpace(x=x, y=rng.normal(size=(1, N_PARCELS)), parcellation=fake_parcellation,
                       verbose=False).fit()
    return make


def test_default_rho_is_labelled_fisher_z(rng, _nsp):
    nsp = _nsp(rng)
    nsp.colocalize("spearman")                      # r_to_z=True by default
    assert "$z$(" in _label(nsp.plot(method="spearman", show=False))


def test_raw_rho_keeps_plain_label(rng, _nsp):
    nsp = _nsp(rng)
    nsp.colocalize("spearman", r_to_z=False)
    lab = _label(nsp.plot(method="spearman", show=False))
    assert lab == r"$\rho$" and "$z$(" not in lab


def test_xsea_is_labelled_fisher_z(rng, _nsp):
    idx = pd.MultiIndex.from_tuples([("A", "m0"), ("A", "m1"), ("B", "m2"), ("B", "m3")],
                                    names=["set", "map"])
    nsp = _nsp(rng, x_index=idx)
    nsp.colocalize("spearman", xsea=True, r_to_z=False)   # forced to the z scale for XSEA
    assert "$z$(" in _label(nsp.plot(method="spearman", xsea=True, show=False))


def test_passed_in_result_unknown_scale_plain_label(rng, _nsp):
    nsp = _nsp(rng)
    nsp.colocalize("spearman")
    colocs = nsp.get_colocalizations("spearman", force_dict=True)
    lab = _label(nsp.plot(colocalizations_dict=colocs, show=False))
    assert "$z$(" not in lab


@pytest.mark.parametrize("method, symbol, name", [("spearman", r"$\rho$", r"$Spearman's\ \rho$"),
                                                  ("pearson", "$r$", r"$Pearson's\ r$")])
def test_correlation_symbol_follows_method(rng, _nsp, method, symbol, name):
    """rho is the correlation of either method: ρ for Spearman, r for Pearson, in the axis
    label (z-scale), the null-normalized label and the heatmap colorbar; method names in titles."""
    from nispace.core.plot_layout import COLORBAR_GID
    nsp = _nsp(rng)
    nsp.colocalize(method)
    fig, ax, _ = nsp.plot(method=method, plot_nulls=False, show=False)
    assert ax.get_xlabel() == f"$z$({symbol})"
    assert ax.get_title(loc="left").startswith(f"{name} colocalization")
    nsp.permute("maps", n_perm=20, maps_method="random")
    nsp.normalize_colocalizations()
    fig, ax, _ = nsp.plot(method=method, values="z", show=False)
    assert ax.get_xlabel() == f"{symbol} (null-normalized Z)"
    y = pd.DataFrame(rng.normal(size=(3, N_PARCELS)))
    nsp2 = NiSpace(x=nsp._X, y=y, parcellation=nsp._parc, verbose=False).fit()
    nsp2.colocalize(method)
    fig, ax, _ = nsp2.plot(kind="heatmap", method=method, show=False)
    cax, = [a for a in ax.child_axes if a.get_gid() == COLORBAR_GID]
    assert cax.get_ylabel() == name
