"""Citation output of fetch_reference() (offline: reads the bundled datalib only).

Citing the sources of reference data is mandatory (AGENTS.md, rule 10), so the printed
description, dataset citations, per-map table and collection citations are tested here.
"""

import numpy as np
import pandas as pd
import pytest

from nispace import __version__
from nispace.datasets import (_print_map_citation_table, _print_references, example_lib,
                              fetch_example, fetch_plot, reference_lib)


def _pet_meta():
    return pd.DataFrame({
        "target": ["D2", "5HT1a", np.nan],
        "tracer": ["fallypride", "way100635", "flb457"],
        "license": ["CC BY 4.0", "CC BY-NC 4.0", "CC0"],
        "doi": ["10.1000/a; 10.1000/b", "https://example.org/preprint", np.nan],
        "note": [np.nan, np.nan, "low n"],
    }, index=["target-D2_tracer-fallypride", "target-5HT1a_tracer-way100635",
              "target-D2_tracer-flb457"])


def test_print_references_pet_with_map_table(capsys):
    _print_references("pet", _pet_meta(), collection_name="OnePerTarget")
    out = capsys.readouterr().out
    cfg = reference_lib["pet"]
    first_words = " ".join(cfg["description"].split()[:5])
    assert out.startswith(first_words)
    for c in cfg["citations"]:
        assert f"  - {c['ref']}  https://doi.org/{c['doi']}" in out
    assert f"NiSpace version: {__version__}" in out
    # the per-map table: after the version line, before the collection description
    table = out.split("(commit:")[1].split("  [OnePerTarget]")[0].splitlines()[2:]
    table = [line for line in table if line]
    assert len(table) == 4  # three maps + one note line
    # one row per map, with every DOI resolved to a link; URLs kept as they are
    assert "D2" in table[0] and "fallypride" in table[0] and "CC BY 4.0" in table[0]
    assert table[0].endswith("https://doi.org/10.1000/a; https://doi.org/10.1000/b")
    assert table[1].endswith("https://example.org/preprint")
    assert table[2].split() == ["flb457", "CC0"]  # missing target and DOI stay empty
    assert table[3] == "   CAVE: low n"
    # columns are aligned: the tracer column starts at the same position in each row
    starts = {row.index(tr) for row, tr in zip(table[:3], ["fallypride", "way100635", "flb457"])}
    assert len(starts) == 1


def test_print_references_collection_citations(capsys):
    coll = "CellTypesPsychEncodeTPM"
    _print_references("mrna", None, collection_name=coll)
    out = capsys.readouterr().out
    cfg = reference_lib["mrna"]["collection"][coll]
    assert f"  [{coll}] " + " ".join(cfg["description"].split()[:4]) in out
    for c in cfg["citations"]:
        assert f"  [{coll}] {c['ref']}  https://doi.org/{c['doi']}" in out
    for c in reference_lib["mrna"]["citations"]:
        assert f"https://doi.org/{c['doi']}" in out


def test_print_references_without_metadata_prints_no_table(capsys):
    _print_references("pet", None)
    out = capsys.readouterr().out
    assert out.rstrip().endswith(").")  # ends with the version line
    _print_map_citation_table(pd.DataFrame(), reference_lib["pet"]["map_info"])
    assert capsys.readouterr().out == ""


def test_fetch_example_argument_errors(monkeypatch):
    with pytest.raises(ValueError, match="not found"):
        fetch_example("no-such-example", parcellation="Schaefer200", verbose=False)
    example = next(iter(example_lib))
    with pytest.raises(ValueError, match="specify a parcellation"):
        fetch_example(example, verbose=False)
    # a parcellation the example was not parcellated with (raises before any download)
    monkeypatch.setitem(example_lib, "fakeexample", {"tab": {"Yan100": {}}})
    with pytest.raises(ValueError, match="not found for example"):
        fetch_example("FakeExample", parcellation="Glasser", verbose=False)


def test_fetch_plot_argument_errors():
    with pytest.raises(ValueError, match="'kind' must be"):
        fetch_plot("pet", kind="atlas", verbose=False)
    with pytest.raises(ValueError, match="No plot found for 'no-such-name'"):
        fetch_plot("no-such-name", verbose=False)
    with pytest.raises(ValueError, match="No plot found"):
        fetch_plot("pet", kind="parcellation", verbose=False)
