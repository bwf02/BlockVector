#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENOM_REPO="${VENOM_REPO:-https://github.com/UDC-GAC/venom.git}"
VENOM_DIR="${VENOM_DIR:-${SCRIPT_DIR}/venom}"
CUDA_ARCH="${CUDA_ARCH:-86}"
BUILD_DIR="${VENOM_DIR}/build_sm${CUDA_ARCH}"

if [[ -z "${CUDA_TOOLKIT_PATH:-}" ]]; then
  NVCC_BIN="$(command -v nvcc || true)"
  if [[ -n "${NVCC_BIN}" ]]; then
    CUDA_TOOLKIT_PATH="$(dirname "$(dirname "${NVCC_BIN}")")"
  else
    CUDA_TOOLKIT_PATH="/usr/local/cuda"
  fi
fi

if [[ -z "${CUSPARSELT_PATH:-}" && -d "${SCRIPT_DIR}/cusparselt" ]]; then
  CUSPARSELT_PATH="${SCRIPT_DIR}/cusparselt"
fi

# 1. Auto-clone upstream VENOM (Spatha / CLASP / Sputnik / cuSPARSELt harness)
if [[ ! -d "${VENOM_DIR}" ]]; then
  echo "Cloning VENOM from ${VENOM_REPO} into ${VENOM_DIR} ..."
  git clone --depth 1 "${VENOM_REPO}" "${VENOM_DIR}"
fi

# 2. Apply idempotent CUDA 12.x / cuSPARSELt >= 0.4 compatibility patches
python3 - "${VENOM_DIR}" <<'PY'
import pathlib, re, sys

venom = pathlib.Path(sys.argv[1])

# Patch CMakeLists.txt: allow overriding CUSPARSELT_PATH and CUDA_TOOLKIT_PATH
cm = venom / "CMakeLists.txt"
txt = cm.read_text()
new_txt = re.sub(
    r'^set\(CUSPARSELT_PATH\s+"[^"]*"\)',
    'if(NOT DEFINED CUSPARSELT_PATH)\n  set(CUSPARSELT_PATH "/usr/local/cusparselt")\nendif()',
    txt,
    flags=re.M,
)
new_txt = re.sub(
    r'^set\(CUDA_TOOLKIT_PATH\s+"[^"]*"\)',
    'if(NOT DEFINED CUDA_TOOLKIT_PATH)\n  set(CUDA_TOOLKIT_PATH "/usr/local/cuda")\nendif()',
    new_txt,
    flags=re.M,
)
if new_txt != txt:
    cm.write_text(new_txt)
    print("Patched CMakeLists.txt for configurable CUDA_TOOLKIT_PATH / CUSPARSELT_PATH.")

# Patch src/spmm/cusparseLt_spmm.cpp for cuSPARSELt >= 0.4 API
clt = venom / "src/spmm/cusparseLt_spmm.cpp"
if clt.exists():
    s = clt.read_text()
    if "cusparseLtMatmulPlanInit(&handle, &plan, &matmul, &alg_sel, workspace_size)" in s:
        s = s.replace(
            "    size_t workspace_size, compressed_size;\n"
            "    CHECK_CUSPARSELT( cusparseLtMatmulPlanInit(&handle, &plan, &matmul, &alg_sel, workspace_size) )",
            "    size_t workspace_size;\n"
            "    CHECK_CUSPARSELT( cusparseLtMatmulPlanInit(&handle, &plan, &matmul, &alg_sel) )",
        )
        s = re.sub(
            r"CHECK_CUSPARSELT\(\s*cusparseLtSpMMACompressedSize\(&handle,\s*&plan,\s*&compressed_size\)\s*\)\s*"
            r"(?://[^\n]*\n\s*)?"
            r"CUDA_CHECK\(\s*cudaMalloc\(\(void\*\*\)\s*&dA_compressed,\s*compressed_size\)\s*\)\s*"
            r"CHECK_CUSPARSELT\(\s*cusparseLtSpMMACompress\(&handle,\s*&plan,\s*dA,\s*dA_compressed,\s*stream\)\s*\)",
            "size_t compressed_size, compressed_buffer_size;\n"
            "    void* dA_compressedBuffer = nullptr;\n"
            "    CHECK_CUSPARSELT( cusparseLtSpMMACompressedSize(&handle, &plan, &compressed_size, &compressed_buffer_size) )\n"
            "    CUDA_CHECK( cudaMalloc((void**) &dA_compressed, compressed_size) )\n"
            "    CUDA_CHECK( cudaMalloc((void**) &dA_compressedBuffer, compressed_buffer_size) )\n"
            "    CHECK_CUSPARSELT( cusparseLtSpMMACompress(&handle, &plan, dA, dA_compressed, dA_compressedBuffer, stream) )",
            s,
            flags=re.S,
        )
        clt.write_text(s)
        print("Patched src/spmm/cusparseLt_spmm.cpp for cuSPARSELt >= 0.4 API.")
PY

# 3. Configure and build benchmark_spmm for target SM
CMAKE_ARGS=(
  -DCMAKE_BUILD_TYPE=Release
  -DCUDA_ARCHS="${CUDA_ARCH}"
  -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCH}"
  -DCUDA_TOOLKIT_PATH="${CUDA_TOOLKIT_PATH}"
  -DBASELINE=OFF
  -DIDEAL_KERNEL=OFF
  -DOUT_32B=OFF
)
if [[ -n "${CUSPARSELT_PATH:-}" ]]; then
  CMAKE_ARGS+=(-DCUSPARSELT_PATH="${CUSPARSELT_PATH}")
fi

mkdir -p "${BUILD_DIR}"
cd "${BUILD_DIR}"
cmake .. "${CMAKE_ARGS[@]}"
make -j"$(nproc)" benchmark_spmm

echo "Built: ${BUILD_DIR}/src/benchmark_spmm"
cuobjdump --list-elf "${BUILD_DIR}/src/benchmark_spmm" | head -n 5
