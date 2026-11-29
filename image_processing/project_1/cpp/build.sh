#!/usr/bin/env bash
# Build the C++ extension and put image_filters*.so next to main.py.
#
#   ./build.sh                                   # uses python3 on PATH
#   PYTHON=~/.conda/envs/torch-clean/bin/python ./build.sh
set -euo pipefail

cd "$(dirname "$0")"

PYTHON="${PYTHON:-python3}"
BUILD_DIR="build"

if ! command -v "$PYTHON" >/dev/null 2>&1; then
    echo "error: '$PYTHON' not found; set PYTHON=/path/to/python" >&2
    exit 1
fi

PYTHON_BIN="$(command -v "$PYTHON")"
echo "building against $("$PYTHON_BIN" -c 'import sys; print(sys.executable, sys.version.split()[0])')"

CMAKE_ARGS=(
    -S . -B "$BUILD_DIR"
    -DCMAKE_BUILD_TYPE=Release
    -DPython_EXECUTABLE="$PYTHON_BIN"
    -DPYTHON_EXECUTABLE="$PYTHON_BIN"
)

# If this interpreter has pybind11, pin CMake to exactly that copy.
if PYBIND11_CMAKE_DIR="$("$PYTHON_BIN" -m pybind11 --cmakedir 2>/dev/null)"; then
    CMAKE_ARGS+=(-Dpybind11_DIR="$PYBIND11_CMAKE_DIR")
fi

cmake "${CMAKE_ARGS[@]}"
cmake --build "$BUILD_DIR" -j "$(nproc)"

# Copy to the repo root: `import image_filters` then just works from main.py.
cp "$BUILD_DIR"/image_filters*.so ..
echo "built: $(cd .. && ls image_filters*.so)"
