#ifndef UTILS_CUH
#define UTILS_CUH

/*
 * utils.cuh — Shared utilities for every module.
 *
 * - UVM allocation wrappers
 * - Randomised pointer-chain builder (seed-dependent → different per experiment)
 * - GPU info printer
 * - CSV helpers
 * - TLB hit/miss threshold calibration kernel
 */

#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <vector>
#include <algorithm>
#include <random>
#include "config.h"
#include "timer.cuh"

/* ================================================================== */
/*  UVM (Unified Virtual Memory) helpers                              */
/* ================================================================== */

template <typename T>
T* uvm_alloc(size_t count) {
    T* ptr = nullptr;
    CUDA_CHECK(cudaMallocManaged(&ptr, count * sizeof(T)));
    return ptr;
}

template <typename T>
void uvm_free(T* ptr) {
    if (ptr) CUDA_CHECK(cudaFree(ptr));
}

/* ================================================================== */
/*  GPU information                                                   */
/* ================================================================== */

inline void print_gpu_info() {
    int dev = 0;
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    printf("=== GPU: %s | CC %d.%d | %d SMs | %d MHz | %zu MB VRAM ===\n",
           prop.name, prop.major, prop.minor,
           prop.multiProcessorCount, prop.clockRate / 1000,
           prop.totalGlobalMem / (1024 * 1024));
}

// Returns a string with GPU name (for embedding in CSV metadata).
inline void gpu_name(char* buf, size_t len) {
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    snprintf(buf, len, "%s", prop.name);
}

/* ================================================================== */
/*  CSV output helpers                                                */
/* ================================================================== */

inline void csv_write_header(FILE* fp, const char* col1, const char* col2) {
    fprintf(fp, "%s,%s\n", col1, col2);
}
inline void csv_write_row(FILE* fp, size_t x, double y) {
    fprintf(fp, "%zu,%.4f\n", x, y);
}

/* ================================================================== */
/*  Pointer-chase chain builder                                       */
/*                                                                    */
/*  Creates a linked list visiting `num_pages` pages in random order. */
/*  The SEED controls the shuffle — different seed = different chain   */
/*  = different prefetcher behaviour = different latency noise.       */
/* ================================================================== */

inline void build_pointer_chain(uint64_t* base, size_t num_pages,
                                 size_t stride_bytes, unsigned seed)
{
    size_t n = num_pages;
    size_t elems_per_page = stride_bytes / sizeof(uint64_t);

    std::vector<size_t> order(n);
    for (size_t i = 0; i < n; i++) order[i] = i;

    std::mt19937 rng(seed);
    std::shuffle(order.begin(), order.end(), rng);

    for (size_t i = 0; i < n; i++) {
        size_t cur  = order[i];
        size_t next = order[(i + 1) % n];
        base[cur * elems_per_page] = next * elems_per_page;
    }
}

/* ================================================================== */
/*  Hit/miss threshold calibration                                    */
/*                                                                    */
/*  On fast GPUs (H100 Hopper), a single memory access is too quick   */
/*  to time with clock64().  Solution:                                */
/*    1. Measure a LOOP of N accesses (pointer-chase), divide by N.   */
/*    2. Use a LARGE flush buffer (>>TLB reach) to guarantee misses.  */
/*    3. Run multiple rounds and take the best separation.            */
/*                                                                    */
/*  If calibration still fails (hit ≈ miss), a minimum threshold      */
/*  from config.h is used to prevent deadlocks.                       */
/* ================================================================== */

// Kernel: measure average latency per hop over a pointer chase of N hops.
__global__ void _calib_measure(uint64_t* chain, int num_hops, uint64_t* out_avg)
{
    uint64_t idx = 0;
    // Warm up (bring pages into TLB)
    for (int i = 0; i < num_hops; i++) idx = chain[idx];

    // Timed pointer chase
    uint64_t start = tic();
    for (int i = 0; i < num_hops; i++) idx = chain[idx];
    uint64_t end = tic();

    // Anti-dead-code
    if (idx == 0xDEADDEADULL) chain[0] = idx;

    *out_avg = (end - start) / num_hops;
}

// Kernel: thrash the TLB by chasing through a HUGE buffer.
__global__ void _calib_flush(uint64_t* flush_chain, int num_hops)
{
    uint64_t idx = 0;
    for (int i = 0; i < num_hops; i++) idx = flush_chain[idx];
    if (idx == 0xDEADDEADULL) flush_chain[0] = idx;
}

inline uint64_t calibrate_threshold(unsigned seed) {
    // Small buffer that fits in TLB → measures HIT latency
    const size_t hit_pages = 8;
    const size_t hit_elems = hit_pages * GPU_PAGE_ELEMS;

    // Large buffer that overflows ALL TLB levels → measures MISS latency
    const size_t miss_pages = CALIB_FLUSH_PAGES;
    const size_t miss_elems = miss_pages * GPU_PAGE_ELEMS;

    uint64_t* hit_chain  = uvm_alloc<uint64_t>(hit_elems);
    uint64_t* miss_chain = uvm_alloc<uint64_t>(miss_elems);
    uint64_t* d_avg      = uvm_alloc<uint64_t>(1);

    build_pointer_chain(hit_chain,  hit_pages,  GPU_PAGE_SIZE, seed);
    build_pointer_chain(miss_chain, miss_pages, GPU_PAGE_SIZE, seed + 1);

    CUDA_CHECK(cudaDeviceSynchronize());

    const int hops = CALIB_ACCESS_COUNT;
    const int rounds = 10;

    uint64_t best_hit = UINT64_MAX, best_miss = 0;

    for (int r = 0; r < rounds; r++) {
        // Measure HIT: chase through the small buffer (fits in L1 TLB)
        // First, warm it up
        _calib_measure<<<1, 1>>>(hit_chain, hops, d_avg);
        CUDA_CHECK(cudaDeviceSynchronize());
        _calib_measure<<<1, 1>>>(hit_chain, hops, d_avg);
        CUDA_CHECK(cudaDeviceSynchronize());
        uint64_t hit_lat = *d_avg;

        // Measure MISS: chase through the huge buffer (overflows all TLBs)
        // The buffer itself exceeds TLB reach, so every hop is a miss
        _calib_measure<<<1, 1>>>(miss_chain, hops, d_avg);
        CUDA_CHECK(cudaDeviceSynchronize());
        uint64_t miss_lat = *d_avg;

        if (hit_lat < best_hit) best_hit = hit_lat;
        if (miss_lat > best_miss) best_miss = miss_lat;
    }

    // Threshold = midpoint between best-observed hit and miss
    uint64_t threshold = (best_hit + best_miss) / 2;

    // Safety: if calibration couldn't separate hit from miss, use a minimum
    if (best_miss <= best_hit || threshold < CALIB_MIN_THRESHOLD) {
        printf("  [calibrate] WARNING: poor separation (hit=%lu miss=%lu)\n",
               best_hit, best_miss);
        printf("  [calibrate] Using minimum threshold = %d cycles\n",
               CALIB_MIN_THRESHOLD);
        threshold = CALIB_MIN_THRESHOLD;
    }

    printf("  [calibrate] hit=%lu  miss=%lu  threshold=%lu  (seed=%u, %d rounds)\n",
           best_hit, best_miss, threshold, seed, rounds);

    uvm_free(hit_chain);
    uvm_free(miss_chain);
    uvm_free(d_avg);
    return threshold;
}

#endif /* UTILS_CUH */
