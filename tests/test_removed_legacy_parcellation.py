"""Removed in 0.1.0: the `nispace.modules` shim package and the legacy
single-space `Parcellation(parcellation=...).fit()` construction path."""

import importlib

import pytest

from nispace.core.parcellation import Parcellation


@pytest.mark.parametrize("mod", ["nispace.modules", "nispace.modules.parcellation",
                                 "nispace.modules.brainspace_moran"])
def test_modules_shim_removed(mod):
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module(mod)


def test_legacy_parcellation_init_removed():
    with pytest.raises(TypeError):
        Parcellation(parcellation="parc.nii.gz")
    p = Parcellation(name="x")
    assert not hasattr(p, "fit")
    assert not hasattr(p, "get_dist_mat_legacy")
    assert p._space is None
