"""Unit tests for fetch_reference(maps=...) selection (datasets._filter_maps), on PET-style
map IDs."""

import pytest

from nispace.datasets import _filter_maps

MAPS = [
    "target-5HT1a_tracer-cumi101_n-8_dx-hc_pub-beliveau2017",
    "target-5HT1a_tracer-way100635_n-35_dx-hc_pub-savli2012",
    "target-5HT1b_tracer-p943_n-85_dx-hc_pub-gallezot2010",
    "target-D23_tracer-flb457_n-55_dx-hc_pub-sandiego2015",
    "target-D23_tracer-raclopride_n-156_dx-hc_pub-malen2022",
    "target-D1_tracer-sch23390_n-13_dx-hc_pub-kaller2017",
    "feature-thickness_pub-somebody2020",   # no 'n'/'target' entity
]


def _sel(f):
    return [MAPS.index(m) for m in _filter_maps(MAPS, f)]


@pytest.mark.parametrize("f, expected", [
    ({"n": 8}, [0]),                 # used to match n-8 and n-85 (substring "n-8")
    ({"n": "8"}, [0]),
    ({"n": [8, 35]}, [0, 1]),
    ({"n": ">55"}, [2, 4]),
    ({"n": ">=55"}, [2, 3, 4]),      # '>=' used to be skipped silently (all maps returned)
    ({"n": "<13"}, [0]),
    ({"n": "<= 13"}, [0, 5]),
    ({"n": "==35"}, [1]),
])
def test_n_filter(f, expected):
    assert _sel(f) == expected


@pytest.mark.parametrize("f, expected", [
    ({"target": "5HT1"}, [0, 1, 2]),          # prefix of the entity value
    ({"target": "5HT1a"}, [0, 1]),
    ({"target": "d23"}, [3, 4]),              # case-insensitive
    ({"TARGET": "D23"}, [3, 4]),
    ({"target": ["D1", "D23"]}, [3, 4, 5]),   # values of one entity: alternatives
    ({"target": "D23", "n": ">100"}, [4]),    # several entities: all must match
    ({"target": "HT1"}, []),                  # not a prefix
    ({"feature": "thick"}, [6]),
    ({"target": "D23", "tracer": None}, [3, 4]),   # None / "" / [] are no filter
    ({"target": "D23", "tracer": []}, [3, 4]),
])
def test_entity_filters(f, expected):
    assert _sel(f) == expected


def test_maps_without_the_entity_are_left_out():
    assert 6 not in _sel({"n": ">0"})
    assert _sel({"pub": "somebody"}) == [6]


@pytest.mark.parametrize("bad", [">=x", "about 20", "20+"])
def test_unreadable_n_filter_raises(bad):
    with pytest.raises(ValueError, match="cannot read"):
        _filter_maps(MAPS, {"n": bad})


@pytest.mark.parametrize("maps", [("5HT1a",), {"5HT1a"}, ["5HT1a"], "5HT1a"])
def test_substring_selection_list_tuple_set_str(maps):
    """A tuple/set used to return every map."""
    assert _sel(maps) == [0, 1]


def test_unknown_type_raises():
    with pytest.raises(TypeError, match="'maps' must be"):
        _filter_maps(MAPS, 5)


GENES = ["SST", "SSTR1", "SSTR2", "VIP", "SVIP", "VIPR1", "VIPR2", "PVALB"]


@pytest.mark.parametrize("maps, expected", [
    (["VIP"], ["VIP"]),                    # used to give VIP, SVIP, VIPR1, VIPR2
    ("SST", ["SST"]),                      # used to give SST, SSTR1, SSTR2
    (["PVALB", "VIP"], ["VIP", "PVALB"]),  # order of the available maps
    (["SSTR"], ["SSTR1", "SSTR2"]),        # not an exact ID: substring
    (["VIP", "SSTR"], ["SSTR1", "SSTR2", "VIP"]),
])
def test_exact_map_id_selects_only_that_map(maps, expected):
    assert _filter_maps(GENES, maps) == expected
