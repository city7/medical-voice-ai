#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
project_python="$project_dir/.venv/bin/python"
ort_version=1.32.0

if [[ "$(uname -m)" != aarch64 ]]; then
  echo '此腳本需在 Jetson Thor 的 ARM64 Linux 執行。' >&2
  exit 1
fi
if [[ ! -x "$project_python" ]]; then
  echo '找不到專案的 .venv/bin/python。' >&2
  exit 1
fi

if ! "$project_python" -c 'from ctypes import CDLL; CDLL("libcudnn.so")'; then
  echo '無法載入 libcudnn.so。請從 NVIDIA 套件來源安裝 libcudnn9-dev-cuda-13。' >&2
  exit 1
fi

build_root="$(mktemp -d "$HOME/sherpa-thor.XXXXXX")"
trap 'rm -rf "$build_root"' EXIT
ort_venv="$build_root/ort-venv"
ort_headers="$build_root/ort-include"
sherpa_src="$build_root/sherpa-onnx"
echo "建置目錄 $build_root"

uv venv --python "$project_python" "$ort_venv"
uv pip install --python "$ort_venv/bin/python" --no-deps "onnxruntime-gpu==$ort_version"

ort_capi="$("$ort_venv/bin/python" -c '
from importlib.util import find_spec
from pathlib import Path

print(Path(find_spec("onnxruntime").origin).parent / "capi")
')"
ort_library="libonnxruntime.so.$ort_version"
ort_cuda_library="$ort_capi/libonnxruntime_providers_cuda.so"
test -f "$ort_capi/$ort_library"
test -f "$ort_cuda_library"

ort_soname="$(readelf -d "$ort_capi/$ort_library" | awk '/SONAME/ { print substr($NF, 2, length($NF) - 2) }')"
if [[ -n "$ort_soname" && ! -e "$ort_capi/$ort_soname" ]]; then
  ln -s "$ort_library" "$ort_capi/$ort_soname"
fi
if [[ ! -e "$ort_capi/libonnxruntime.so" ]]; then
  ln -s "$ort_library" "$ort_capi/libonnxruntime.so"
fi

cuda_dependencies="$(ldd "$ort_cuda_library")"
if grep -F 'not found' <<< "$cuda_dependencies"; then
  echo 'CUDA provider 缺少上述函式庫，請確認 Thor 上的 CUDA 13 和 cuDNN 9 環境。' >&2
  exit 1
fi

nuget_base=https://api.nuget.org/v3-flatcontainer/microsoft.ml.onnxruntime
curl -fsSL --retry 3 -o "$build_root/ort-headers.nupkg" \
  "$nuget_base/$ort_version/microsoft.ml.onnxruntime.$ort_version.nupkg"

"$project_python" - "$build_root/ort-headers.nupkg" "$ort_headers" <<'PY'
import sys
from pathlib import Path
from zipfile import ZipFile

archive_path, include_dir = map(Path, sys.argv[1:])
include_dir.mkdir()
with ZipFile(archive_path) as archive:
    for entry in archive.namelist():
        if entry.startswith("build/native/include/") and entry.endswith(".h"):
            (include_dir / Path(entry).name).write_bytes(archive.read(entry))
PY

test -f "$ort_headers/onnxruntime_cxx_api.h"
export SHERPA_ONNXRUNTIME_LIB_DIR="$ort_capi"
export SHERPA_ONNXRUNTIME_INCLUDE_DIR="$ort_headers"
export SHERPA_ONNX_CMAKE_ARGS="-DCMAKE_BUILD_TYPE=Release -DSHERPA_ONNX_ENABLE_GPU=ON -DSHERPA_ONNX_ENABLE_BINARY=OFF -DSHERPA_ONNX_ENABLE_PORTAUDIO=OFF -DSHERPA_ONNX_ENABLE_WEBSOCKET=OFF"

GIT_TERMINAL_PROMPT=0 git -c credential.helper= clone --branch v2.0.3 --depth 1 \
  https://github.com/k2-fsa/sherpa-onnx.git "$sherpa_src"

uv run --no-project --python 3.12 --with 'cmake>=3.28,<4' \
  uv pip install --python "$project_python" --reinstall --no-deps "$sherpa_src"

"$project_python" -c 'import sherpa_onnx; print(sherpa_onnx.__version__)'
