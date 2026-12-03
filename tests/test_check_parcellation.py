"""Parcellation name resolution in datasets._check_parcellation (offline: library JSON only)."""
import pytest

from nispace.datasets import _check_parcellation


@pytest.mark.parametrize("name", ["Schaefer100+TianS1", ("Schaefer100", "TianS1"),
                                  ("TianS1", "Schaefer100")])
def test_combined_names(name):
    assert _check_parcellation(name) == ["Schaefer100Parcels7Networks", "TianS1"]


def test_single_name_alias():
    assert _check_parcellation("Schaefer100") == "Schaefer100Parcels7Networks"


@pytest.mark.parametrize("name", ["Schaefer100TianS1", "Schaefer100 TianS1"])
def test_concatenated_combined_name_raises_with_plus_form(name):
    # the old concatenated / space-separated form was removed in 0.1.0
    with pytest.raises(ValueError, match=r"Schaefer100Parcels7Networks\+TianS1"):
        _check_parcellation(name)


@pytest.mark.parametrize("kwarg", ["return_dist_mat", "return_spin_mat", "return_labels",
                                   "return_parcellation_only", "nispace_data_dir"])
def test_fetch_parcellation_rejects_removed_kwargs(kwarg):
    # removed/renamed in 0.1.0 (return_dist_mat/return_spin_mat -> load_dist_mat/load_spin_mat)
    from nispace.datasets import fetch_parcellation
    with pytest.raises(TypeError, match=kwarg):
        fetch_parcellation("Schaefer100", **{kwarg: False})
