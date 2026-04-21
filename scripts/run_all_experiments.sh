#!/usr/bin/env bash
# =====================================================================
#  run_all_experiments.sh — Run 5 complete experiments in sequence
#
#  Each experiment gets a different random seed (or explicit seed),
#  different parameters, and a unique timestamped output directory.
#  This produces the data for a multi-experiment report.
#
#  Usage:
#    ./scripts/run_all_experiments.sh           # all 5 experiments
#    ./scripts/run_all_experiments.sh quick      # just 3 quick ones
# =====================================================================

set -euo pipefail
cd "$(dirname "$0")/.."

echo ""
echo "╔══════════════════════════════════════════════════════════╗"
echo "║      GPU TLB Covert Channel — Multi-Experiment Run      ║"
echo "╚══════════════════════════════════════════════════════════╝"
echo ""

# Build everything first
echo "[*] Building all targets..."
make all
echo ""

MODE="${1:-full}"
SEP="────────────────────────────────────────────────────────────"

# ── Experiment 1: Baseline benchmark ──────────────────────────────
echo "$SEP"
echo "  EXPERIMENT 1/5: Pointer-Chase Benchmark (baseline)"
echo "$SEP"
./build/benchmark/pointer_chase --repeat 20

echo ""
echo "$SEP"
echo "  EXPERIMENT 1b/5: TLB Hierarchy Detection"
echo "$SEP"
./build/benchmark/tlb_hierarchy --repeat 15

# ── Experiment 2: Eviction set + shared TLB ───────────────────────
echo ""
echo "$SEP"
echo "  EXPERIMENT 2/5: Eviction Set Construction"
echo "$SEP"
./build/eviction/eviction_set

echo ""
echo "$SEP"
echo "  EXPERIMENT 2b/5: Shared TLB Verification"
echo "$SEP"
./build/eviction/shared_tlb --repeat 10

# ── Experiment 3: Prime+Probe validation ──────────────────────────
echo ""
echo "$SEP"
echo "  EXPERIMENT 3/5: Prime+Probe Validation"
echo "$SEP"
./build/attack/prime_probe --repeat 30

if [ "$MODE" = "quick" ]; then
    echo ""
    echo "═══════════════════════════════════════════════════════════"
    echo "  Quick mode — skipping covert channel experiments."
    echo "  Results in experiments/"
    echo "═══════════════════════════════════════════════════════════"
    ls -dt experiments/*/ | head -10
    exit 0
fi

# ── Experiment 4: Covert channel — default params ─────────────────
echo ""
echo "$SEP"
echo "  EXPERIMENT 4/5: Covert Channel (default: 256 bits, probe_iters=5)"
echo "$SEP"
./build/demo/data_leakage --msg-bits 256 --probe-iters 5

# ── Experiment 5: Covert channel — high accuracy ──────────────────
echo ""
echo "$SEP"
echo "  EXPERIMENT 5/5: Covert Channel (512 bits, probe_iters=10)"
echo "$SEP"
./build/demo/data_leakage --msg-bits 512 --probe-iters 10

# ── Summary ───────────────────────────────────────────────────────
echo ""
echo "═══════════════════════════════════════════════════════════"
echo "  ALL EXPERIMENTS COMPLETE"
echo ""
echo "  Output directories:"
ls -dt experiments/*/ | head -10
echo ""
echo "  Compare results with:  python3 scripts/compare_experiments.py"
echo "═══════════════════════════════════════════════════════════"
