#!/usr/bin/env bash
# Run the test suite with the lowest versions of the direct dependencies that pyproject.toml
# allows, on the lowest supported Python -- the local equivalent of the CI job "pytest-lowest"
# (.github/workflows/tests.yml). Use it after changing a dependency floor.
#
# The environment is always rebuilt from scratch: installing over an existing one mixes
# versions. uv is used from PATH, or installed into a separate tool venv.
#
# Usage (from anywhere):
#   tests/run_lowest_direct.sh [pytest args]       # default args: -q tests -n 8 --dist loadfile
# Settings (environment variables):
#   PYTHON            interpreter to build the env from (default: python3.11; must be 3.11)
#   NISPACE_LOWEST_ENV  env location (default: ~/.cache/nispace/lowest-direct)
#
# Example: PYTHON=/Applications/miniforge3/envs/nispace311/bin/python tests/run_lowest_direct.sh
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-python3.11}"
ENV_DIR="${NISPACE_LOWEST_ENV:-$HOME/.cache/nispace/lowest-direct}"
UV_DIR="${ENV_DIR}-uvtool"

if ! "$PYTHON" -c 'import sys; sys.exit(sys.version_info[:2] != (3, 11))'; then
    echo "PYTHON=$PYTHON is not Python 3.11 (the lowest supported version)." >&2
    exit 1
fi

if command -v uv >/dev/null 2>&1; then
    UV="$(command -v uv)"
else
    if [ ! -x "$UV_DIR/bin/uv" ]; then
        echo "uv not found; installing it into $UV_DIR"
        "$PYTHON" -m venv "$UV_DIR"
        "$UV_DIR/bin/pip" install -q uv
    fi
    UV="$UV_DIR/bin/uv"
fi

echo "Building $ENV_DIR (lowest-direct) from $PYTHON"
rm -rf "$ENV_DIR"
"$UV" venv -q -p "$PYTHON" "$ENV_DIR"
cd "$REPO"
VIRTUAL_ENV="$ENV_DIR" "$UV" pip install -q --resolution lowest-direct -e ".[test]"

"$ENV_DIR/bin/python" - <<'EOF'
import importlib.metadata as md, re, tomllib
deps = tomllib.load(open("pyproject.toml", "rb"))["project"]["dependencies"]
names = [re.split(r"[<>=!~ ;\[]", d, maxsplit=1)[0] for d in deps]
print("Installed:", ", ".join(f"{n} {md.version(n)}" for n in names))
EOF

if [ "$#" -eq 0 ]; then
    set -- -q tests -n 8 --dist loadfile
fi
exec "$ENV_DIR/bin/python" -m pytest -p no:cacheprovider "$@"
