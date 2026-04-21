/*
 * pointer_chase.cu — Task 2: Pointer-Chasing TLB Benchmark
 *
 * WHAT IT DOES:
 *   Allocates a UVM buffer spanning N pages, builds a randomised
 *   linked list (shuffle order depends on SEED), then times the
 *   average latency per hop.  Sweeps N from 4 up to --max-pages.
 *   When the working set overflows a TLB level, latency jumps.
 *
 * WHY EACH RUN IS DIFFERENT:
 *   - Random seed → different pointer-chain order → different
 *     prefetcher interactions and cache-line alignments.
 *   - GPU thermal state changes between runs.
 *   - --repeat controls averaging depth; fewer repeats = noisier.
 *
 * OUTPUT:
 *   experiments/<name>_<timestamp>_<seed>/latency_vs_pages.csv
 *   experiments/<name>_<timestamp>_<seed>/metadata.txt
 *
 * USAGE:
 *   ./build/benchmark/pointer_chase
 *   ./build/benchmark/pointer_chase --seed 42
 *   ./build/benchmark/pointer_chase --max-pages 8192 --repeat 50
 */

#include <cstdio>
#include <cstdlib>
#include "../common/config.h"
#include "../common/timer.cuh"
#include "../common/utils.cuh"
#include "../common/experiment.cuh"

/* ------------------------------------------------------------------ */
/*  Pointer-chase kernel (single thread, single warp)                 */
/* ------------------------------------------------------------------ */

__global__ void pointer_chase_kernel(uint64_t* chain,
                                      uint64_t  num_hops,
                                      uint64_t* out_cycles)
{
    uint64_t idx = 0;

    // Warm-up traversal (untimed)
    for (uint64_t i = 0; i < num_hops; i++) idx = chain[idx];

    // Timed traversal
    uint64_t start = tic();
    for (uint64_t i = 0; i < num_hops; i++) idx = chain[idx];
    uint64_t end = tic();

    // Prevent dead-code elimination
    if (idx == 0xDEADDEADULL) chain[0] = idx;

    *out_cycles = end - start;
}

/* ------------------------------------------------------------------ */
/*  Single measurement at a given working-set size                    */
/* ------------------------------------------------------------------ */

double measure_latency(size_t num_pages, size_t num_hops,
                        int warmup_iters, int repeat, unsigned seed)
{
    const size_t stride = GPU_PAGE_SIZE;
    const size_t elems  = num_pages * GPU_PAGE_ELEMS;

    uint64_t* chain    = uvm_alloc<uint64_t>(elems);
    uint64_t* d_cycles = uvm_alloc<uint64_t>(1);

    build_pointer_chain(chain, num_pages, stride, seed);
    CUDA_CHECK(cudaDeviceSynchronize());

    // Warm-up launches
    for (int w = 0; w < warmup_iters; w++) {
        pointer_chase_kernel<<<1, 1>>>(chain, num_hops, d_cycles);
        CUDA_CHECK(cudaDeviceSynchronize());
    }

    // Measurement
    uint64_t total = 0;
    for (int r = 0; r < repeat; r++) {
        pointer_chase_kernel<<<1, 1>>>(chain, num_hops, d_cycles);
        CUDA_CHECK(cudaDeviceSynchronize());
        total += *d_cycles;
    }

    double avg = (double)total / ((double)repeat * num_hops);

    uvm_free(chain);
    uvm_free(d_cycles);
    return avg;
}

/* ------------------------------------------------------------------ */
/*  main                                                              */
/* ------------------------------------------------------------------ */

int main(int argc, char** argv) {
    Experiment exp;
    exp.init("pointer_chase", argc, argv);
    print_gpu_info();

    FILE* fp = exp.open_csv("latency_vs_pages.csv");
    fprintf(fp, "# seed=%u repeat=%d warmup=%d\n", exp.seed, exp.repeat, exp.warmup);
    fprintf(fp, "num_pages,avg_cycles_per_hop\n");

    printf("  %-12s  %s\n", "Pages", "Avg Cycles/Hop");
    printf("  %-12s  %s\n", "------", "--------------");

    // Use a sub-seed derived from the experiment seed for each page count,
    // so re-running with the same --seed reproduces the exact same chains.
    unsigned sub_seed = exp.seed;

    for (size_t pages = BENCH_MIN_PAGES;
         pages <= exp.max_pages;
         pages *= BENCH_STEP_FACTOR)
    {
        double avg = measure_latency(pages, BENCH_NUM_CHASES,
                                      exp.warmup, exp.repeat, sub_seed);
        printf("  %-12zu  %.4f\n", pages, avg);
        fprintf(fp, "%zu,%.4f\n", pages, avg);
        fflush(fp);

        sub_seed += 7;  // shift seed per data point
    }

    fclose(fp);
    exp.finish();
    return 0;
}
