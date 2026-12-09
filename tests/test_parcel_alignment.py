"""Parcellated tables are matched to the parcellation (and to each other) by label.

A table with the right parcel labels in another order (e.g. regions sorted alphabetically)
used to be paired with the parcels by column position: wrong results without any error or
warning. Now same labels in any order are reordered, other labels raise, and only tables
without labels (arrays, default integer columns) or parcellations without labels are read
by position.
"""

import logging

import numpy as np
import pandas as pd
import pytest

from nispace import NiSpace
from nispace.io import parcellate_data
from nispace.nulls import generate_null_maps
from nispace.utils.utils import _align_parcel_columns, _has_positional_columns

lgr = logging.getLogger("nispace.test")

N = 24


@pytest.fixture
def tables(fake_parc_data):
    """x (3 maps) and y (1 map, a noisy copy of x[0]) with the fake parcellation's labels,
    and a fixed shuffled column order."""
    labels = fake_parc_data[1]
    rng = np.random.default_rng(0)
    x = pd.DataFrame(rng.normal(size=(3, N)), index=["a", "b", "c"], columns=labels)
    y = pd.DataFrame(x.values[[0]] + 0.3 * rng.normal(size=(1, N)), index=["y"],
                     columns=labels)
    shuffled = list(rng.permutation(labels))
    return x, y, shuffled


def _colocs(x, y, parcellation=None, z=None):
    nsp = NiSpace(x=x, y=y, z=z, parcellation=parcellation, verbose=False, n_proc=1).fit()
    nsp.colocalize("spearman", verbose=False)
    return nsp.get_colocalizations("spearman").values


# --- helper ---

def test_helper_reorders_same_labels(tables, caplog):
    x, _, shuffled = tables
    with caplog.at_level(logging.INFO, logger="nispace.test"):
        out = _align_parcel_columns(lgr, x[shuffled], x.columns)
    pd.testing.assert_frame_equal(out, x)
    assert "reordered" in caplog.text


def test_helper_positional_only_for_default_integer_columns(tables):
    x, _, _ = tables
    for cols in [pd.RangeIndex(N), list(range(N))]:
        out = _align_parcel_columns(lgr, pd.DataFrame(x.values, columns=cols), x.columns)
        pd.testing.assert_frame_equal(out, x.reset_index(drop=True))
    # integers that are not 0..n-1 in order are labels, not positions
    assert not _has_positional_columns(pd.DataFrame(x.values, columns=list(range(1, N + 1))))
    assert not _has_positional_columns(pd.DataFrame(x.values, columns=list(range(N))[::-1]))


def test_helper_matches_labels_as_strings():
    labels = np.array([str(i) for i in range(1, 6)])
    df = pd.DataFrame([[5.0, 4, 3, 2, 1]], columns=[5, 4, 3, 2, 1])
    out = _align_parcel_columns(lgr, df, labels)
    assert list(out.columns) == list(labels)
    np.testing.assert_array_equal(out.values, [[1, 2, 3, 4, 5]])


def test_helper_raises_on_other_labels_and_names_them(tables):
    x, _, _ = tables
    renamed = x.rename(columns=lambda c: c.replace("hemi-", ""))
    with pytest.raises(ValueError, match="do not match the parcel labels") as e:
        _align_parcel_columns(lgr, renamed, x.columns)
    msg = str(e.value)
    assert "hemi-L_p0" in msg and "L_p0" in msg and "get_labels()" in msg
    assert ".values" not in msg  # never suggest dropping the labels
    with pytest.raises(ValueError, match="do not match"):  # a missing parcel
        _align_parcel_columns(lgr, x.iloc[:, 1:], x.columns)
    with pytest.raises(ValueError, match="24 columns, but"):  # positional, wrong count
        _align_parcel_columns(lgr, pd.DataFrame(x.values), x.columns[:-1])


def test_helper_raises_on_duplicated_labels(tables):
    x, _, _ = tables
    dup = x.copy()
    dup.columns = [x.columns[0]] + list(x.columns[:-1])
    with pytest.raises(ValueError, match="duplicated parcel labels"):
        _align_parcel_columns(lgr, dup, x.columns)


def test_helper_generated_labels_read_by_position(tables, caplog):
    x, _, _ = tables
    generated = [str(i) for i in range(1, N + 1)]
    with caplog.at_level(logging.INFO, logger="nispace.test"):
        out = _align_parcel_columns(lgr, x, generated, labels_generated=True)
    np.testing.assert_array_equal(out.values, x.values)
    assert list(out.columns) == generated and "no parcel labels" in caplog.text
    # columns named by image value are still matched by name
    by_value = pd.DataFrame(x.values, columns=generated)[generated[::-1]]
    out = _align_parcel_columns(lgr, by_value, generated, labels_generated=True)
    np.testing.assert_array_equal(out.values, x.values)


# --- NiSpace, parcellate_data, generate_null_maps, brainplot ---

@pytest.mark.parametrize("which", ["x", "y", "z"])
def test_nispace_without_parcellation_aligns_by_label(tables, which):
    x, y, shuffled = tables
    z = pd.DataFrame(np.random.default_rng(1).normal(size=(1, N)), columns=x.columns)
    ref = _colocs(x, y, z=z)
    args = dict(x=x, y=y, z=z)
    args[which] = args[which][shuffled]
    np.testing.assert_allclose(_colocs(**args), ref)


def test_nispace_without_parcellation_raises_on_other_labels(tables):
    x, y, _ = tables
    with pytest.raises(ValueError, match="'y' data: the column labels do not match"):
        _colocs(x, y.rename(columns=lambda c: c + "_"))


def test_nispace_unlabelled_y_read_in_x_order(tables):
    x, y, _ = tables
    ref = _colocs(x, y)
    np.testing.assert_allclose(_colocs(x, y.values), ref)
    np.testing.assert_allclose(_colocs(x, pd.DataFrame(y.values)), ref)


def test_nispace_with_parcellation_aligns_by_label(tables, fake_parcellation):
    x, y, shuffled = tables
    ref = _colocs(x, y, fake_parcellation)
    np.testing.assert_allclose(_colocs(x, y[shuffled], fake_parcellation), ref)
    np.testing.assert_allclose(_colocs(x[shuffled], y, fake_parcellation), ref)
    with pytest.raises(ValueError, match="do not match the parcel labels"):
        _colocs(x, y.rename(columns=lambda c: c + "_"), fake_parcellation)


def test_parcellate_data_series_aligned_by_index(tables, fake_parcellation):
    x, _, shuffled = tables
    out = parcellate_data(x.iloc[0][shuffled], parcellation=fake_parcellation, verbose=False)
    np.testing.assert_array_equal(out.values, x.values[[0]])
    assert list(out.columns) == list(x.columns)


def test_generate_null_maps_aligns_dataframe_to_parcellation(tables, fake_parcellation):
    x, _, shuffled = tables
    kw = dict(n_nulls=5, seed=1, verbose=False)
    ref, _ = generate_null_maps("moran", x, fake_parcellation, **kw)
    got, _ = generate_null_maps("moran", x[shuffled], fake_parcellation, **kw)
    for m in x.index:
        np.testing.assert_array_equal(got[m], ref[m])
    with pytest.raises(ValueError, match="do not match the parcel labels"):
        generate_null_maps("moran", x.rename(columns=lambda c: c + "_"), fake_parcellation, **kw)
