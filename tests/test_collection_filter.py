"""Unit tests for restricting a collection to available maps
(datasets._apply_collection_filter, `maps` given as names or as Paths)."""

from pathlib import Path

import pandas as pd
import pytest

from nispace.datasets import _apply_collection_filter, fetch_reference
from nispace.utils.utils import _rm_ext

COLL = pd.DataFrame({
    "set": ["A", "A", "B", "B", "C"],
    "map": ["m3", "m1", "m1", "m2", "m9"],   # m9 is not available; m1 is in two sets
})


def _reference(collection_df, maps):
    """The previous O(N*M) implementation, kept as ground truth."""
    if isinstance(maps[0], Path):
        names = [_rm_ext(p.name) for p in maps]
        files = [maps[names.index(f)] for f in collection_df["map"].unique() if f in names]
        return collection_df[collection_df["map"].isin(names)], files
    files = [f for f in collection_df["map"].unique() if any(m == f for m in maps)]
    return collection_df[collection_df["map"].isin(files)], files


def test_names_keep_collection_order_and_drop_missing():
    maps = ["m2", "m1", "m3", "m_unused"]
    df, files = _apply_collection_filter(COLL.copy(), maps=maps)
    assert files == ["m3", "m1", "m2"]                    # collection order, not `maps` order
    assert df["map"].tolist() == ["m3", "m1", "m1", "m2"]  # m9 dropped, duplicates kept
    df_ref, files_ref = _reference(COLL.copy(), maps)
    assert files == files_ref
    pd.testing.assert_frame_equal(df, df_ref)


def test_paths_return_paths_in_collection_order():
    maps = [Path("/x/m2.csv.gz"), Path("/x/m1.nii.gz"), Path("/x/m3.csv"), Path("/x/m_unused.csv")]
    df, files = _apply_collection_filter(COLL.copy(), maps=maps)
    assert files == [maps[2], maps[1], maps[0]]
    assert df["map"].tolist() == ["m3", "m1", "m1", "m2"]
    df_ref, files_ref = _reference(COLL.copy(), maps)
    assert files == files_ref
    pd.testing.assert_frame_equal(df, df_ref)


def test_paths_duplicate_names_first_path_wins():
    maps = [Path("/a/m1.csv"), Path("/b/m1.csv")]
    _, files = _apply_collection_filter(COLL.copy(), maps=maps)
    assert files == [Path("/a/m1.csv")]


def test_no_maps_returns_all_collection_maps():
    df, files = _apply_collection_filter(COLL.copy(), maps=None)
    assert list(files) == ["m3", "m1", "m2", "m9"]
    pd.testing.assert_frame_equal(df, COLL)


# --- weight / size / specificity filters (pandas >= 3: groupby().apply() dropped 'set') ---

WCOLL = pd.DataFrame({
    "set": ["A"] * 5 + ["B"] * 4 + ["C"] * 3,
    "map": ["g1", "g2", "g3", "g4", "g5", "g1", "g6", "g7", "g8", "g1", "g2", "g9"],
    "weight": [5, 4, 3, 2, 1, 9, 8, 7, 6, 1, 2, 3],
})


def _members(df):
    return {s: sorted(g["map"]) for s, g in df.groupby("set")}


def test_set_top_n_keeps_sets_and_top_weights():
    df, files = _apply_collection_filter(WCOLL.copy(), set_top_n=2)
    assert list(df.columns) == ["set", "map", "weight"]
    assert _members(df) == {"A": ["g1", "g2"], "B": ["g1", "g6"], "C": ["g2", "g9"]}
    assert df["set"].tolist() == ["A", "A", "B", "B", "C", "C"]  # set order kept
    assert files == ["g1", "g2", "g6", "g9"]                    # returned maps are filtered too


def test_weight_quantile_keeps_sets():
    df, files = _apply_collection_filter(WCOLL.copy(), weight_quantile=0.5)
    assert list(df.columns) == ["set", "map", "weight"]
    expected = {s: sorted(g.loc[g["weight"] >= g["weight"].quantile(0.5), "map"])
                for s, g in WCOLL.groupby("set")}
    assert _members(df) == expected
    assert files == [m for m in WCOLL["map"].unique() if m in set(df["map"])]


def test_weight_range_and_specificity_filter_returned_maps():
    df, files = _apply_collection_filter(WCOLL.copy(), weight_range=(3, None))
    assert df["weight"].min() >= 3 and set(files) == set(df["map"])
    assert df.index.tolist() == list(range(len(df)))
    df, files = _apply_collection_filter(WCOLL.copy(), set_specificity=0.5)
    assert "g1" not in files and "g2" not in files  # in 3 and 2 of 3 sets
    assert set(files) == set(df["map"])


def test_set_size_range_returns_maps_in_collection_order():
    df, files = _apply_collection_filter(WCOLL.copy(), set_size_range=(4, None))
    assert sorted(df["set"].unique()) == ["A", "B"]
    assert files == ["g1", "g2", "g3", "g4", "g5", "g6", "g7", "g8"]


def test_fetch_reference_rejects_non_string_collection():
    import pytest
    from nispace.datasets import fetch_reference
    with pytest.raises(TypeError, match="apply_collection"):
        fetch_reference("mrna", collection=WCOLL, print_references=False, verbose=False)


# --- filters the collection cannot serve raise instead of being skipped ---

@pytest.mark.parametrize("kw", [dict(set_top_n=1), dict(weight_quantile=0.5),
                                dict(weight_range=(0, 1))])
def test_weight_filters_without_weights_raise(kw):
    with pytest.raises(TypeError, match="has no weights"):
        _apply_collection_filter(COLL.copy(), maps=None, **kw)


@pytest.mark.parametrize("kw", [dict(set_size_range=(1, 2)), dict(set_specificity=0.5),
                                dict(set_top_n=1)])
def test_set_filters_without_sets_raise(kw):
    flat = pd.DataFrame({"map": ["m1", "m2"]})
    with pytest.raises(TypeError, match="has no sets"):
        _apply_collection_filter(flat, maps=None, **kw)


@pytest.mark.parametrize("bad", [3, (1, 2, 3), "2-5"])
def test_set_size_range_must_be_a_pair(bad):
    with pytest.raises(TypeError, match=r"\(min, max\) tuple"):
        _apply_collection_filter(COLL.copy(), maps=None, set_size_range=bad)


# --- fetch_reference: options that do not apply raise (checked before any data is loaded) ---

@pytest.mark.parametrize("kw", [dict(set_top_n=2), dict(weight_range=(0, 1)),
                                dict(weight_quantile=0.5), dict(set_size_range=(2, None)),
                                dict(set_specificity=0.5),
                                dict(collection="All", set_top_n=2)])
def test_fetch_reference_set_filters_need_a_collection(kw):
    with pytest.raises(TypeError, match="need 'collection'"):
        fetch_reference("pet", print_references=False, verbose=False, **kw)


def test_fetch_reference_sets_need_a_collection_with_sets():
    with pytest.raises(TypeError, match="needs a collection with sets"):
        fetch_reference("pet", sets=["Dopamine"], print_references=False, verbose=False)


@pytest.mark.parametrize("kw, err, msg", [
    (dict(bilateral=True), TypeError, "needs a 'parcellation'"),
    (dict(hemi="L"), TypeError, "needs a 'parcellation'"),
    (dict(standardize_parcellated=True), TypeError, "needs a 'parcellation'"),
    (dict(hemi="left"), ValueError, "'hemi' must be"),
    (dict(hemi=["L", "X"]), ValueError, "'hemi' must be"),
])
def test_fetch_reference_parcellated_only_options_without_parcellation(kw, err, msg):
    with pytest.raises(err, match=msg):
        fetch_reference("pet", print_references=False, verbose=False, **kw)

