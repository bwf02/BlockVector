#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENOM_DIR="${VENOM_DIR:-${SCRIPT_DIR}/venom}"
CUDA_ARCH="${CUDA_ARCH:-86}"
BUILD_DIR="${VENOM_DIR}/build_sm${CUDA_ARCH}"

if [[ ! -d "${VENOM_DIR}" ]]; then
  echo "VENOM directory not found at ${VENOM_DIR}. Clone VENOM there or set VENOM_DIR." >&2
  exit 1
fi

mkdir -p "${BUILD_DIR}"
cd "${BUILD_DIR}"
cmake .. \
  -DCMAKE_BUILD_TYPE=Release \
  -DCUDA_ARCHS="${CUDA_ARCH}" \
  -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCH}" \
  -DBASELINE=OFF \
  -DIDEAL_KERNEL=OFF \
  -DOUT_32B=OFF
make -j"$(nproc)" benchmark_spmm

echo "Built: ${BUILD_DIR}/src/benchmark_spmm"
cuobjdump --list-elf "${BUILD_DIR}/src/benchmark_spmm" | head -n 5
