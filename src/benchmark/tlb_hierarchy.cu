/*
 * tlb_hierarchy.cu — Task 3: Identify TLB Hierarchy (L1/L2/L3)
 *
 * WHAT IT DOES:
 *   Sweeps both working-set size AND stride to create a 2-D latency
 *   matrix.  Latency "steps" in the surface correspond to TLB level
 *   boundaries.  Different strides isolate different hierarchy levels
 *   because larger strides fill fewer TLB sets but touch more pages
 *   per set, stressing associativity.
 *
 * WHY EACH RUN IS DIFFERENT:
 *   - Seed-dependent buffer initialisation.
 *   - Thermal noise on the GPU varies between runs.
 *   - --repeat controls noise level.
 *
 * OUTPUT:
 *   experiments/<dir>/tlb_hierarchy.csv
 *     Columns: num_pages, stride_pages, avg_cycles_per_access
 *
 * USAGE:
 *   ./build/benchmark/tlb_hierarchy
 *   ./build/benchmark/tlb_hierarchy --seed 99 --repeat 30
 *   ./build/benchmark/tlb_hierarchy --max-pages 8192
 */

#include <cstdio>
#include <cstdlib>
#include "../common/config.h"
#include "../common/timer.cuh"
#include "../common/utils.cuh"
#include "../common/experiment.cuh"

/* ------------------------------------------------------------------ */
/*  Stride-aware access kernel                                        */
/* ------------------------------------------------------------------ */

__global__ void stride_chase_kernel(uint64_t* buf,
                                     uint64_t  num_hops,
                                     uint64_t  stride_elems,
                                     uint64_t  mask,
                                     uint64_t* out_cycles)
{
    uint64_t idx = 0;

    // Warm-up
    for (uint64_t i = 0; i < num_hops; i++) {
        idx = (idx + stride_elems) & mask;
        volatile uint64_t d = buf[idx]; (void)d;
    }

    // Timed
    uint64_t start = tic();
    for (uint64_t i = 0; i < num_hops; i++) {
        idx = (idx + stride_elems) & mask;
        volatile uint64_t d = buf[idx]; (void)d;
    }
    uint64_t end = tic();

    *out_cycles = end - start;
}

/* ------------------------------------------------------------------ */
/*  main                                                              */
/* ------------------------------------------------------------------ */

int main(int argc, char** argv) {
    Experiment exp;
    exp.init("tlb_hierarchy", argc, argv);
    print_gpu_info();

    FILE* fp = exp.open_csv("tlb_hierarchy.csv");
    fprintf(fp, "# seed=%u repeat=%d\n", exp.seed, exp.repeat);
    fprintf(fp, "num_pages,stride_pages,avg_cycles_per_access\n");

    size_t strides[] = {1, 2, 4, 8, 16, 32, 64};
    int n_strides = sizeof(strides) / sizeof(strides[0]);

    // Allocate the largest buffer once
    size_t max_elems = exp.max_pages * GPU_PAGE_ELEMS;
    uint64_t* buf = uvm_alloc<uint64_t>(max_elems);

    // Touch every page (force UVM mapping) with seed-dependent data
    std::mt19937 rng(exp.seed);
    for (size_t i = 0; i < max_elems; i += GPU_PAGE_ELEMS) {
        buf[i] = rng();
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    uint64_t* d_cycles = uvm_alloc<uint64_t>(1);

    printf("  %-10s  %-14s  %s\n", "Pages", "Stride(pg)", "Avg Cycles");
    printf("  %-10s  %-14s  %s\n", "------", "----------", "----------");

    for (int si = 0; si < n_strides; si++) {
        size_t stride_pages = strides[si];
        size_t stride_elems = stride_pages * GPU_PAGE_ELEMS;

        for (size_t pages = stride_pages * 2;
             pages <= exp.max_pages;
             pages *= BENCH_STEP_FACTOR)
        {
            size_t total_elems = pages * GPU_PAGE_ELEMS;
            uint64_t mask = total_elems - 1;

            // Warm-up launches
            for (int w = 0; w < exp.warmup; w++) {
                stride_chase_kernel<<<1, 1>>>(buf, BENCH_NUM_CHASES,
                                               stride_elems, mask, d_cycles);
                CUDA_CHECK(cudaDeviceSynchronize());
            }

            // Measure
            uint64_t sum = 0;
            for (int r = 0; r < exp.repeat; r++) {
                stride_chase_kernel<<<1, 1>>>(buf, BENCH_NUM_CHASES,
                                               stride_elems, mask, d_cycles);
                CUDA_CHECK(cudaDeviceSynchronize());
                sum += *d_cycles;
            }

            double avg = (double)sum / (exp.repeat * BENCH_NUM_CHASES);
            printf("  %-10zu  %-14zu  %.4f\n", pages, stride_pages, avg);
            fprintf(fp, "%zu,%zu,%.4f\n", pages, stride_pages, avg);
            fflush(fp);
        }
    }

    fclose(fp);
    uvm_free(buf);
    uvm_free(d_cycles);
    exp.finish();
    return 0;
}
