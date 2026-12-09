"""generate_null_maps(parcellation=<library Parcellation>): space selection, spin methods,
cortex + subcortex methods. Invariants only (real Schaefer100 / Schaefer100+TianS1)."""
import numpy as np
import pytest

from nispace.datasets import fetch_parcellation, fetch_reference
from nispace.nulls import generate_null_maps


def _data(parc):
    return fetch_reference("pet", parcellation=parc, maps={"target": "D23"},
                           print_references=False, verbose=False).iloc[:1]


def _nulls(method, data, parc, seed=1, n=10):
    nm, _ = generate_null_maps(method, data, parcellation=parc, n_nulls=n, seed=seed,
                               verbose=False)
    return np.asarray(nm[data.index[0]])


@pytest.mark.parametrize("method", ["moran", "hungarian"])
def test_parcellation_without_active_space_is_not_changed(method):
    """generate_null_maps used to activate a space on the caller's Parcellation."""
    parc = fetch_parcellation("Schaefer100", verbose=False)
    assert parc._space is None
    _nulls(method, _data("Schaefer100"), parc)
    assert parc._space is None


def test_parcellation_without_active_space_uses_mni_for_moran():
    data = _data("Schaefer100")
    auto = _nulls("moran", data, fetch_parcellation("Schaefer100", verbose=False), seed=3)
    parc = fetch_parcellation("Schaefer100", verbose=False)
    parc.set_active_space("MNI152NLin6Asym")
    np.testing.assert_allclose(auto, _nulls("moran", data, parc, seed=3))


@pytest.mark.parametrize("method", ["hungarian", "vasa"])
def test_parcel_spins_permute_within_hemispheres(method):
    data = _data("Schaefer100")
    x = data.values[0]
    hemis = [np.array([c.startswith(f"hemi-{h}_") for c in data.columns]) for h in "LR"]
    nulls = _nulls(method, data, fetch_parcellation("Schaefer100", verbose=False))
    for null in nulls:
        assert not np.allclose(null, x)
        for h in hemis:
            np.testing.assert_allclose(np.sort(null[h]), np.sort(x[h]))


def test_combined_parcellation_methods_per_compartment():
    """(cx_method, sc_method): the subcortex follows sc_method (random = permutation of the
    subcortical values), the cortex cx_method."""
    data = _data("Schaefer100+TianS1")
    x = data.values[0]
    sc = fetch_parcellation("Schaefer100+TianS1", verbose=False).get_sc_idc()
    assert len(sc) == 16
    cx = np.setdiff1d(np.arange(data.shape[1]), sc)
    nulls = _nulls(("hungarian", "random"),
                   data, fetch_parcellation("Schaefer100+TianS1", verbose=False))
    for null in nulls:
        np.testing.assert_allclose(np.sort(null[sc]), np.sort(x[sc]))
        np.testing.assert_allclose(np.sort(null[cx]), np.sort(x[cx]))
        assert not np.allclose(null[sc], x[sc]) and not np.allclose(null[cx], x[cx])
    nulls = _nulls(("moran", "random"),
                   data, fetch_parcellation("Schaefer100+TianS1", verbose=False))
    for null in nulls:
        np.testing.assert_allclose(np.sort(null[sc]), np.sort(x[sc]))
        assert not np.allclose(np.sort(null[cx]), np.sort(x[cx]))
