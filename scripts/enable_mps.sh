#!/usr/bin/env bash
# enable_mps.sh — Start/stop NVIDIA Multi-Process Service (MPS)
#
# MPS allows Trojan and Spy to run as separate OS processes with
# true concurrent GPU access (~40× bandwidth improvement).
#
# Usage:
#   sudo ./scripts/enable_mps.sh start
#   sudo ./scripts/enable_mps.sh stop
#   sudo ./scripts/enable_mps.sh status

set -euo pipefail

ACTION="${1:-status}"
PIPE_DIR="/tmp/nvidia-mps"
LOG_DIR="/tmp/nvidia-log"

case "$ACTION" in
    start)
        echo "[*] Setting GPU to EXCLUSIVE_PROCESS mode..."
        nvidia-smi -i 0 -c EXCLUSIVE_PROCESS
        echo "[*] Starting MPS daemon..."
        mkdir -p "$PIPE_DIR" "$LOG_DIR"
        export CUDA_MPS_PIPE_DIRECTORY="$PIPE_DIR"
        export CUDA_MPS_LOG_DIRECTORY="$LOG_DIR"
        nvidia-cuda-mps-control -d
        echo "[OK] MPS is running."
        ;;
    stop)
        echo "[*] Stopping MPS..."
        echo quit | nvidia-cuda-mps-control 2>/dev/null || true
        sleep 1
        nvidia-smi -i 0 -c DEFAULT
        echo "[OK] MPS stopped."
        ;;
    status)
        if pgrep -x nvidia-cuda-mps >/dev/null 2>&1; then
            echo "[OK] MPS is running."
        else
            echo "[--] MPS is NOT running."
        fi
        ;;
    *)
        echo "Usage: $0 {start|stop|status}"
        exit 1
        ;;
esac
