"""Unit tests for restricting a collection to available maps
(datasets._apply_collection_filter, `maps` given as names or as Paths)."""

from pathlib import Path

import pandas as pd

from nispace.datasets import _apply_collection_filter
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
