/*
 * spy.cu — Task 8 (Receiver): Spy Kernel — Standalone Test
 *
 * The Spy decodes bits using Prime+Probe on the shared TLB:
 *   PRIME  → fill TLB set with known pages
 *   wait for Trojan's ready signal
 *   PROBE  → measure latency
 *   high latency → eviction → bit 0
 *   low  latency → no eviction → bit 1
 *
 * This standalone binary just validates the spy kernel's probing
 * logic in isolation.  The full channel is in demo/data_leakage.cu.
 *
 * USAGE:
 *   ./build/attack/spy
 *   ./build/attack/spy --seed 42 --probe-iters 10
 */

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include "../common/config.h"
#include "../common/timer.cuh"
#include "../common/utils.cuh"
#include "../common/experiment.cuh"
#include "sync.cuh"

/* ------------------------------------------------------------------ */
/*  Spy probe-only test kernel                                        */
/*  (no sync — just measures its own prime-set latency)               */
/* ------------------------------------------------------------------ */

__global__ void spy_probe_test(uint64_t** prime_pages, int count,
                                int probe_iters, uint64_t* out_lat)
{
    // PRIME
    for (int i = 0; i < count; i++) {
        volatile uint64_t v = *(prime_pages[i]); (void)v;
    }

    // PROBE
    uint64_t total = 0;
    for (int rep = 0; rep < probe_iters; rep++) {
        for (int i = 0; i < count; i++) {
            uint64_t t0 = tic();
            volatile uint64_t v = *(prime_pages[i]); (void)v;
            uint64_t t1 = tic();
            total += (t1 - t0);
        }
    }
    *out_lat = total / (probe_iters * count);
}

/* ------------------------------------------------------------------ */
/*  main                                                              */
/* ------------------------------------------------------------------ */

int main(int argc, char** argv) {
    Experiment exp;
    exp.init("spy_test", argc, argv);
    print_gpu_info();

    const int num_ways = L3_TLB_WAYS;
    printf("  [Spy] Testing probe with %d pages, %d probe iters\n",
           num_ways, exp.probe_iters);

    std::vector<uint64_t*> h_pages(num_ways);
    for (int i = 0; i < num_ways; i++) {
        h_pages[i] = uvm_alloc<uint64_t>(GPU_PAGE_ELEMS);
        h_pages[i][0] = (uint64_t)(exp.seed + i);
    }

    uint64_t** d_pages;
    CUDA_CHECK(cudaMalloc(&d_pages, num_ways * sizeof(uint64_t*)));
    CUDA_CHECK(cudaMemcpy(d_pages, h_pages.data(),
                           num_ways * sizeof(uint64_t*),
                           cudaMemcpyHostToDevice));
    uint64_t* d_lat = uvm_alloc<uint64_t>(1);
    CUDA_CHECK(cudaDeviceSynchronize());

    FILE* fp = exp.open_csv("spy_probe_latencies.csv");
    fprintf(fp, "# seed=%u probe_iters=%d\n", exp.seed, exp.probe_iters);
    fprintf(fp, "trial,avg_probe_lat\n");

    printf("  [Spy] Running %d probe trials...\n", exp.repeat);

    double sum = 0, sumsq = 0;
    for (int t = 0; t < exp.repeat; t++) {
        spy_probe_test<<<1, 1>>>(d_pages, num_ways, exp.probe_iters, d_lat);
        CUDA_CHECK(cudaDeviceSynchronize());
        uint64_t lat = *d_lat;
        fprintf(fp, "%d,%lu\n", t, lat);
        sum += lat;
        sumsq += (double)lat * lat;
    }
    fclose(fp);

    double mean = sum / exp.repeat;
    double std_dev = sqrt(sumsq / exp.repeat - mean * mean);
    printf("  [Spy] Probe latency: mean=%.1f ± %.1f cycles\n", mean, std_dev);

    // Cleanup
    CUDA_CHECK(cudaFree(d_pages));
    uvm_free(d_lat);
    for (auto* p : h_pages) uvm_free(p);

    exp.finish();
    return 0;
}
