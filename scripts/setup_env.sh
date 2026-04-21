#!/usr/bin/env bash
# setup_env.sh — Verify CUDA environment and detect GPU properties.
# Run this first:  chmod +x scripts/*.sh && ./scripts/setup_env.sh

set -euo pipefail

echo ""
echo "╔══════════════════════════════════════════════════════╗"
echo "║  GPU TLB Covert Channel — Environment Check         ║"
echo "╚══════════════════════════════════════════════════════╝"
echo ""

# 1. CUDA compiler
if command -v nvcc &>/dev/null; then
    echo "[OK] nvcc: $(nvcc --version 2>&1 | grep release | sed 's/.*release //' | sed 's/,.*//')"
else
    echo "[!!] nvcc not found. Install CUDA Toolkit:"
    echo "     https://developer.nvidia.com/cuda-downloads"
    exit 1
fi

# 2. GPU driver
if command -v nvidia-smi &>/dev/null; then
    echo "[OK] nvidia-smi available"
    echo ""
    nvidia-smi --query-gpu=index,name,compute_cap,memory.total,driver_version \
               --format=csv,noheader | while IFS=',' read -r idx name cc mem drv; do
        echo "     GPU $idx:$name | CC$cc |$mem | Driver$drv"
    done
else
    echo "[!!] nvidia-smi not found. Is the NVIDIA driver installed?"
    exit 1
fi

# 3. UVM support
echo ""
echo "[*] Testing Unified Virtual Memory (UVM)..."
TMP="/tmp/_uvm_test_$$"
cat > "${TMP}.cu" <<'CUDA'
#include <cstdio>
#include <cuda_runtime.h>
int main() {
    int *p;
    cudaError_t e = cudaMallocManaged(&p, sizeof(int));
    if (e == cudaSuccess) { printf("[OK] UVM (cudaMallocManaged) works\n"); cudaFree(p); }
    else { printf("[!!] UVM not supported: %s\n", cudaGetErrorString(e)); return 1; }
    return 0;
}
CUDA
nvcc -o "${TMP}" "${TMP}.cu" 2>/dev/null && "${TMP}"
rm -f "${TMP}" "${TMP}.cu"

# 4. Recommended -arch
echo ""
GPU_ARCH=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d '.')
echo "═══════════════════════════════════════════════════════"
echo "  Recommended Makefile flag:   -arch=sm_${GPU_ARCH}"
echo ""
echo "  Edit the Makefile line:"
echo "    NVCC_FLAGS := ... -arch=sm_${GPU_ARCH}"
echo ""
echo "  Then run:  make all"
echo "═══════════════════════════════════════════════════════"
