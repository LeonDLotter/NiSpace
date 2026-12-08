"""Execute NiSpace documentation notebooks in place.

Usage
-----
Run all intro notebooks:
    python docs/run_notebooks.py --intro

Run all example notebooks:
    python docs/run_notebooks.py --examples

Run both:
    python docs/run_notebooks.py

Run one group (intro, examples, bench), or only the notebooks whose file name contains a text:
    python docs/run_notebooks.py bench
    python docs/run_notebooks.py bench bench1-1
    python docs/run_notebooks.py intro intro05

Options:
    --kernel KERNEL   Jupyter kernel name (default: from notebook metadata)
    --timeout SECS    Cell execution timeout in seconds; -1: none
                      (default: 1200; bench: none)
    --force           Continue after a notebook failure and report all results at the end
"""

import argparse
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import nbformat
from nbformat.v4 import new_code_cell
from nbconvert.preprocessors import ExecutePreprocessor, CellExecutionError
from traitlets.config import Config

# Injected as the very first cell before any NiSpace import so that
# 'from tqdm.auto import tqdm' in NiSpace modules binds our subclass.
# miniters/mininterval=inf suppresses intermediate refresh calls;
# tqdm.close() still calls display() once (the final 100% line).
_TQDM_PATCH_CODE = """\
import tqdm, tqdm.std, tqdm.auto, tqdm.notebook as _tqdm_nb
_OrigTqdm = tqdm.std.tqdm
class _SingleLineTqdm(_OrigTqdm):
    def __init__(self, *args, **kwargs):
        kwargs.setdefault("miniters", float("inf"))
        kwargs.setdefault("mininterval", float("inf"))
        super().__init__(*args, **kwargs)
    def display(self, msg=None, pos=None):
        if self.n > 0:  # skip the initial 0% line emitted by __init__
            super().display(msg, pos)
tqdm.tqdm = _SingleLineTqdm
tqdm.std.tqdm = _SingleLineTqdm
tqdm.auto.tqdm = _SingleLineTqdm
_tqdm_nb.tqdm = _SingleLineTqdm
"""

DOCS_DIR = Path(__file__).parent
NB_DIRS = {
    "intro":    DOCS_DIR / "nb_introduction",
    "examples": DOCS_DIR / "nb_examples",
    "bench":    DOCS_DIR / "nb_benchmarks",
}
# cell timeout in seconds; -1 = none (benchmark simulations run for hours)
DEFAULT_TIMEOUT = {"intro": 1200, "examples": 1200, "bench": -1}


@dataclass
class _NBResult:
    name: str
    success: bool
    elapsed: float
    cell_index: Optional[int] = None   # 1-based, None if not determinable
    ename: Optional[str] = None
    evalue: Optional[str] = None

    def summary_line(self) -> str:
        if self.success:
            return f"  {self.name}: ran without error ({self.elapsed:.0f}s)"
        cell = f"cell {self.cell_index}" if self.cell_index is not None else "unknown cell"
        return f"  {self.name}: error in {cell}: {self.ename}: {self.evalue}"


def _find_error_cell(nb) -> tuple:
    """Scan a partially-executed notebook for the first cell with an error output.
    Returns (1-based cell index, ename, evalue) or (None, None, None)."""
    for i, cell in enumerate(nb.cells):
        for output in cell.get("outputs", []):
            if output.get("output_type") == "error":
                return i + 1, output.get("ename", "Error"), output.get("evalue", "")
    return None, None, None


def _run_notebook(nb_path: Path, kernel: Optional[str], timeout: int) -> _NBResult:
    """Execute a single notebook in place. Returns a result object."""
    print(f"  {nb_path.name} ... ", end="", flush=True)
    t0 = time.time()
    try:
        with open(nb_path) as f:
            nb = nbformat.read(f, as_version=4)

        k = kernel or nb.get("metadata", {}).get("kernelspec", {}).get("name", "python3")
        nb.cells.insert(0, new_code_cell(source=_TQDM_PATCH_CODE))
        # IPC (Unix socket) transport instead of TCP: ipykernel >= 7 warns about
        # unencrypted TCP; the socket files live in a temporary directory
        with tempfile.TemporaryDirectory(prefix="nispace-nb-") as ipc_dir:
            config = Config()
            config.KernelManager.transport = "ipc"
            config.KernelManager.ip = str(Path(ipc_dir) / "kernel")
            ep = ExecutePreprocessor(timeout=timeout, kernel_name=k, config=config)
            try:
                ep.preprocess(nb, {"metadata": {"path": str(nb_path.parent)}})
            finally:
                nb.cells.pop(0)

        with open(nb_path, "w") as f:
            nbformat.write(nb, f)

        elapsed = time.time() - t0
        print(f"OK ({elapsed:.0f}s)")
        return _NBResult(nb_path.name, success=True, elapsed=elapsed)

    except CellExecutionError:
        elapsed = time.time() - t0
        cell_idx, ename, evalue = _find_error_cell(nb)
        print(f"FAILED ({elapsed:.0f}s)")
        return _NBResult(nb_path.name, success=False, elapsed=elapsed,
                         cell_index=cell_idx, ename=ename, evalue=evalue)
    except Exception as e:
        elapsed = time.time() - t0
        print(f"FAILED ({elapsed:.0f}s)")
        return _NBResult(nb_path.name, success=False, elapsed=elapsed,
                         ename=type(e).__name__, evalue=str(e))


def _run_all(notebooks: List[Path], kernel: Optional[str],
             timeout: int, force: bool) -> int:
    results = []
    for nb_path in notebooks:
        result = _run_notebook(nb_path, kernel, timeout)
        results.append(result)
        if not result.success:
            if not force:
                # report immediately and stop
                cell = f"cell {result.cell_index}" if result.cell_index else "unknown cell"
                print(f"\n  Error in {cell}: {result.ename}: {result.evalue}")
                print("  Use --force to continue past errors and see a full report.")
                break

    if force:
        print("\nResults:")
        for r in results:
            print(r.summary_line())

    failures = sum(1 for r in results if not r.success)
    if failures:
        print(f"\n{failures}/{len(results)} notebook(s) failed.")
    else:
        print(f"\nAll {len(results)} notebook(s) completed successfully.")
    return failures


def run_notebooks(group: str, match: Optional[str] = None, kernel: Optional[str] = None,
                  timeout: Optional[int] = None, force: bool = False) -> int:
    """Execute the notebooks of one group ("intro", "examples", "bench"), optionally only those
    whose file name contains ``match``. Returns the number of failures."""
    nb_dir = NB_DIRS[group]
    notebooks = sorted(nb_dir.glob("*.ipynb"))
    if match is not None:
        notebooks = [nb for nb in notebooks if match in nb.name]
        if not notebooks:
            print(f"No {group} notebook matches '{match}' in {nb_dir}.")
            return 1
    elif not notebooks:
        print(f"No notebooks found in {nb_dir} — nothing to run.")
        return 0
    if timeout is None:
        timeout = DEFAULT_TIMEOUT[group]
    print(f"Running {len(notebooks)} {group} notebook(s)"
          f"{'' if timeout > 0 else ' without cell timeout'}:")
    return _run_all(notebooks, kernel, timeout, force)


def run_intro_notebooks(kernel: Optional[str] = None, timeout: Optional[int] = None,
                        force: bool = False) -> int:
    """Execute all intro notebooks in docs/nb_introduction/. Returns number of failures."""
    return run_notebooks("intro", kernel=kernel, timeout=timeout, force=force)


def run_example_notebooks(kernel: Optional[str] = None, timeout: Optional[int] = None,
                          force: bool = False) -> int:
    """Execute all example notebooks in docs/nb_examples/. Returns number of failures."""
    return run_notebooks("examples", kernel=kernel, timeout=timeout, force=force)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Execute NiSpace documentation notebooks.")
    parser.add_argument("group", nargs="?", choices=list(NB_DIRS),
                        help="Notebook group; without it (and without --intro/--examples): "
                             "intro + examples")
    parser.add_argument("match", nargs="?", default=None,
                        help="Run only notebooks whose file name contains this text")
    parser.add_argument("--intro",    action="store_true", help="Run intro notebooks")
    parser.add_argument("--examples", action="store_true", help="Run example notebooks")
    parser.add_argument("--kernel",   default=None, help="Jupyter kernel name")
    parser.add_argument("--timeout",  default=None, type=int,
                        help="Cell timeout in seconds; -1: none (default: 1200, bench: none)")
    parser.add_argument("--force",    action="store_true",
                        help="Continue after failures; print full report at the end")
    args = parser.parse_args()

    if args.group is not None:
        if args.intro or args.examples:
            parser.error("give either a group or --intro/--examples, not both")
        groups = [args.group]
    else:
        if args.match is not None:
            parser.error("a name match needs a group, e.g. 'bench bench1-1'")
        groups = [g for g, flag in (("intro", args.intro), ("examples", args.examples)) if flag] \
            or ["intro", "examples"]

    total_failures = 0
    for group in groups:
        total_failures += run_notebooks(group, args.match, args.kernel, args.timeout, args.force)

    sys.exit(1 if total_failures else 0)
