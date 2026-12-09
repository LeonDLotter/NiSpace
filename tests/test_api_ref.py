"""docs/api_ref.rst lists only objects that exist: a removed function left in the API
reference gives a broken page (autosummary stub of an object that cannot be imported)."""

import importlib
import re
from pathlib import Path

API_REF = Path(__file__).parent.parent / "docs" / "api_ref.rst"


def test_api_ref_entries_exist():
    module, missing, n = None, [], 0
    for line in API_REF.read_text().splitlines():
        m = re.match(r"\.\. (?:currentmodule|module|automodule):: (\S+)", line.strip())
        if m:
            module = m.group(1)
            continue
        m = re.match(r"^   ([A-Za-z_][\w.]*)\s*$", line)
        if m and module:
            n += 1
            obj = importlib.import_module(module)
            try:
                for part in m.group(1).split("."):
                    obj = getattr(obj, part)
            except AttributeError:
                missing.append(f"{module}.{m.group(1)}")
    assert n > 100  # the parser still finds the entries
    assert not missing, f"listed in docs/api_ref.rst but not found: {missing}"
