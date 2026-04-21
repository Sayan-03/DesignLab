/*
 * prime_probe.cu — Task 7: Standalone Prime+Probe Validation
 *
 * WHAT IT DOES:
 *   Tests the Prime+Probe primitive in isolation:
 *     1. PRIME  — fill a TLB set with known pages.
 *     2. (optionally) VICTIM — access a conflicting page.
 *     3. PROBE — re-access the prime pages, measure latency.
 *   Runs N trials for both "no_victim" and "with_victim" scenarios.
 *   The latency histogram clearly separates hits from misses.
 *
 * WHY EACH RUN IS DIFFERENT:
 *   - Seed controls page allocation order and cache alignment.
 *   - Number of trials (--repeat) changes statistical power.
 *   - GPU thermal state shifts the absolute latency values.
 *
 * OUTPUT:
 *   experiments/<dir>/prime_probe.csv
 *     Columns: trial, scenario, total_probe_lat
 *   experiments/<dir>/prime_probe_summary.txt
 *
 * USAGE:
 *   ./build/attack/prime_probe
 *   ./build/attack/prime_probe --seed 55 --repeat 100
 */

#include <cstdio>
#include <cstdlib>
#include <cmath>
#include "../common/config.h"
#include "../common/timer.cuh"
#include "../common/utils.cuh"
#include "../common/experiment.cuh"

/* ------------------------------------------------------------------ */
/*  Kernels                                                           */
/* ------------------------------------------------------------------ */

__global__ void prime_kernel(uint64_t** pages, int count) {
    for (int i = 0; i < count; i++) {
        volatile uint64_t v = *(pages[i]); (void)v;
    }
}

__global__ void victim_access(uint64_t* page) {
    volatile uint64_t v = *page; (void)v;
}

__global__ void probe_kernel(uint64_t** pages, int count,
                              uint64_t* out_total_lat) {
    uint64_t total = 0;
    for (int i = 0; i < count; i++) {
        uint64_t t0 = tic();
        volatile uint64_t v = *(pages[i]); (void)v;
        uint64_t t1 = tic();
        total += (t1 - t0);
    }
    *out_total_lat = total;
}

/* ------------------------------------------------------------------ */
/*  main                                                              */
/* ------------------------------------------------------------------ */

int main(int argc, char** argv) {
    Experiment exp;
    exp.init("prime_probe", argc, argv);
    print_gpu_info();

    const int num_ways = L3_TLB_WAYS;
    int trials = exp.repeat * 3;  // more trials for histogram quality

    // Allocate prime-set pages
    printf("  [*] Allocating %d prime-set pages...\n", num_ways);
    std::vector<uint64_t*> h_pages(num_ways);
    for (int i = 0; i < num_ways; i++) {
        h_pages[i] = uvm_alloc<uint64_t>(GPU_PAGE_ELEMS);
        h_pages[i][0] = (uint64_t)(exp.seed + i);
    }

    uint64_t* victim_page = uvm_alloc<uint64_t>(GPU_PAGE_ELEMS);
    victim_page[0] = exp.seed;

    uint64_t** d_pages;
    CUDA_CHECK(cudaMalloc(&d_pages, num_ways * sizeof(uint64_t*)));
    CUDA_CHECK(cudaMemcpy(d_pages, h_pages.data(),
                           num_ways * sizeof(uint64_t*),
                           cudaMemcpyHostToDevice));
    uint64_t* d_lat = uvm_alloc<uint64_t>(1);
    CUDA_CHECK(cudaDeviceSynchronize());

    FILE* fp = exp.open_csv("prime_probe.csv");
    fprintf(fp, "# seed=%u trials=%d ways=%d\n", exp.seed, trials, num_ways);
    fprintf(fp, "trial,scenario,total_probe_lat\n");

    // Accumulators for summary statistics
    double sum_nv = 0, sum_wv = 0;
    double sumsq_nv = 0, sumsq_wv = 0;

    printf("  [*] Running %d trials...\n", trials);

    for (int t = 0; t < trials; t++) {
        // --- No victim ---
        prime_kernel<<<1, 1>>>(d_pages, num_ways);
        CUDA_CHECK(cudaDeviceSynchronize());
        probe_kernel<<<1, 1>>>(d_pages, num_ways, d_lat);
        CUDA_CHECK(cudaDeviceSynchronize());
        uint64_t lat_nv = *d_lat;

        // --- With victim ---
        prime_kernel<<<1, 1>>>(d_pages, num_ways);
        CUDA_CHECK(cudaDeviceSynchronize());
        victim_access<<<1, 1>>>(victim_page);
        CUDA_CHECK(cudaDeviceSynchronize());
        probe_kernel<<<1, 1>>>(d_pages, num_ways, d_lat);
        CUDA_CHECK(cudaDeviceSynchronize());
        uint64_t lat_wv = *d_lat;

        fprintf(fp, "%d,no_victim,%lu\n", t, lat_nv);
        fprintf(fp, "%d,with_victim,%lu\n", t, lat_wv);

        sum_nv += lat_nv;  sumsq_nv += (double)lat_nv * lat_nv;
        sum_wv += lat_wv;  sumsq_wv += (double)lat_wv * lat_wv;
    }
    fclose(fp);

    // Summary statistics
    double mean_nv = sum_nv / trials;
    double mean_wv = sum_wv / trials;
    double std_nv  = sqrt(sumsq_nv / trials - mean_nv * mean_nv);
    double std_wv  = sqrt(sumsq_wv / trials - mean_wv * mean_wv);

    FILE* fp_sum = exp.open_txt("prime_probe_summary.txt");
    fprintf(fp_sum, "Prime+Probe Validation Summary\n");
    fprintf(fp_sum, "==============================\n\n");
    fprintf(fp_sum, "Seed        : %u\n", exp.seed);
    fprintf(fp_sum, "Trials      : %d\n", trials);
    fprintf(fp_sum, "TLB ways    : %d\n\n", num_ways);
    fprintf(fp_sum, "No-victim   : mean=%.1f  std=%.1f cycles\n", mean_nv, std_nv);
    fprintf(fp_sum, "With-victim : mean=%.1f  std=%.1f cycles\n", mean_wv, std_wv);
    fprintf(fp_sum, "Delta       : %.1f cycles  (%.1f%%)\n",
            mean_wv - mean_nv, (mean_wv - mean_nv) / mean_nv * 100);
    fprintf(fp_sum, "\nConclusion  : %s\n",
            (mean_wv > mean_nv * 1.2)
                ? "CLEAR separation — Prime+Probe is viable."
                : "Weak separation — may need tuning or different eviction set.");
    fclose(fp_sum);

    printf("\n  No-victim   : mean=%.1f ± %.1f cycles\n", mean_nv, std_nv);
    printf("  With-victim : mean=%.1f ± %.1f cycles\n", mean_wv, std_wv);
    printf("  Delta       : %.1f cycles\n", mean_wv - mean_nv);

    // Cleanup
    CUDA_CHECK(cudaFree(d_pages));
    uvm_free(d_lat);
    uvm_free(victim_page);
    for (auto* p : h_pages) uvm_free(p);

    exp.finish();
    return 0;
}
