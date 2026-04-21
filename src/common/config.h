#ifndef CONFIG_H
#define CONFIG_H

/*
 * config.h — Global configuration for the GPU TLB Covert Channel.
 *
 * EXPERIMENT PHILOSOPHY:
 *   Every run is a unique experiment. Parameters that stay fixed
 *   (GPU geometry, page size) live here as #defines. Parameters
 *   that VARY between experiments (seeds, message content, sweep
 *   ranges) are set at runtime via the Experiment struct in
 *   experiment.cuh.
 *
 * Adjust the GPU-specific values below to match your hardware.
 * Run  ./scripts/setup_env.sh  to detect your GPU's properties.
 */

#include <cstddef>
#include <cstdint>

/* ================================================================== */
/*  GPU Page & TLB Geometry (hardware-dependent — tune these)         */
/* ================================================================== */

#define GPU_PAGE_SIZE           (4096UL)       // 4 KB pages under UVM
#define GPU_PAGE_SHIFT          12
#define GPU_PAGE_ELEMS          (GPU_PAGE_SIZE / sizeof(uint64_t))

// TLB hierarchy — tuned for NVIDIA H100 (Hopper, sm_90, 132 SMs).
// These are starting points; benchmarks will reveal actual values.
// Hopper has larger TLBs than Turing/Ampere.
#define L1_TLB_ENTRIES          32
#define L2_TLB_ENTRIES          256
#define L3_TLB_ENTRIES          2048

#define L1_TLB_WAYS             4
#define L2_TLB_WAYS             8
#define L3_TLB_WAYS             16

#define L1_TLB_SETS             (L1_TLB_ENTRIES / L1_TLB_WAYS)
#define L2_TLB_SETS             (L2_TLB_ENTRIES / L2_TLB_WAYS)
#define L3_TLB_SETS             (L3_TLB_ENTRIES / L3_TLB_WAYS)

/* ================================================================== */
/*  Benchmark Defaults (can be overridden per-experiment)             */
/* ================================================================== */

#define BENCH_MIN_PAGES         4
#define BENCH_MAX_PAGES         16384    // H100 has large TLBs; sweep further
#define BENCH_STEP_FACTOR       2        // multiplicative step
#define BENCH_NUM_CHASES        1000     // pointer hops per measurement
#define BENCH_WARMUP_ITERS      5
#define BENCH_REPEAT            20       // repeated measurements

/* ================================================================== */
/*  Eviction-Set Construction                                         */
/* ================================================================== */

#define EVICT_CANDIDATE_POOL    4096     // larger pool for H100
#define EVICT_HIT_MISS_THRESHOLD 200     // fallback; auto-calibrated
#define EVICT_MAX_SET_SIZE      64

/* ================================================================== */
/*  Calibration                                                       */
/* ================================================================== */

// Number of accesses to average over in the calibration kernel.
// On fast GPUs (H100), a single access is too fast to time accurately,
// so we measure N accesses and divide.
#define CALIB_ACCESS_COUNT      200

// Number of pages to touch during TLB flush in calibration.
// Must be much larger than the TLB reach to guarantee misses.
#define CALIB_FLUSH_PAGES       8192

// Minimum threshold (cycles).  If calibration produces a threshold
// below this, we use this instead.  Prevents threshold=0 deadlocks.
#define CALIB_MIN_THRESHOLD     20

/* ================================================================== */
/*  Covert Channel Defaults                                           */
/* ================================================================== */

#define CHANNEL_NUM_SETS        1
#define CHANNEL_BIT_PERIOD_US   100
#define CHANNEL_GUARD_US        20
#define CHANNEL_MSG_BITS        256
#define CHANNEL_PROBE_ITERS     5

// Timeout for Trojan↔Spy synchronisation (in clock cycles).
// If a spin_wait exceeds this, the kernel aborts instead of hanging.
// H100 at ~1.8 GHz: 5e9 cycles ≈ ~3 seconds per bit — generous.
#define SYNC_TIMEOUT_CYCLES     5000000000ULL

/* ================================================================== */
/*  MPS                                                               */
/* ================================================================== */

#define USE_MPS                 0

#endif /* CONFIG_H */