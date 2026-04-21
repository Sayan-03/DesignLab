/*
 * shared_tlb.cu — Task 6: Verify Shared L3 TLB Across SMs
 *
 * WHAT IT DOES:
 *   Pins a "probe" kernel to SM 0 and an "evictor" kernel to other
 *   SMs.  Measures probe latency with and without the evictor active.
 *   A positive delta (interference) proves the L3 TLB is shared.
 *
 * WHY EACH RUN IS DIFFERENT:
 *   - Seed-dependent buffer contents.
 *   - GPU scheduling assigns warps differently each launch.
 *   - Thermal drift between runs changes absolute latencies.
 *
 * OUTPUT:
 *   experiments/<dir>/shared_tlb.csv
 *     Columns: probe_sm, evictor_sm, baseline_lat, interfered_lat, delta
 *
 * USAGE:
 *   ./build/eviction/shared_tlb
 *   ./build/eviction/shared_tlb --seed 321 --repeat 40
 */

#include <cstdio>
#include <cstdlib>
#include "../common/config.h"
#include "../common/timer.cuh"
#include "../common/utils.cuh"
#include "../common/experiment.cuh"

/* ------------------------------------------------------------------ */
/*  SM-ID reader                                                      */
/* ------------------------------------------------------------------ */

__device__ int get_smid() {
    int smid;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
    return smid;
}

/* ------------------------------------------------------------------ */
/*  Probe kernel (runs on target SM, measures access latency)         */
/* ------------------------------------------------------------------ */

__global__ void probe_kernel(uint64_t* target, int target_sm,
                              uint64_t num_iters, uint64_t* out_lat)
{
    if (get_smid() != target_sm) return;

    // Warm up
    for (uint64_t i = 0; i < 50; i++) {
        volatile uint64_t v = *target; (void)v;
    }

    uint64_t total = 0;
    for (uint64_t i = 0; i < num_iters; i++) {
        uint64_t t0 = tic();
        volatile uint64_t v = *target; (void)v;
        uint64_t t1 = tic();
        total += (t1 - t0);
    }
    *out_lat = total / num_iters;
}

/* ------------------------------------------------------------------ */
/*  Evictor kernel (runs on a different SM, thrashes TLB)             */
/* ------------------------------------------------------------------ */

__global__ void evictor_kernel(uint64_t* buf, uint64_t num_pages,
                                uint64_t stride_elems, int target_sm)
{
    if (get_smid() != target_sm) return;

    uint64_t idx = 0;
    for (uint64_t i = 0; i < num_pages * 4; i++) {
        idx = (idx + stride_elems) % (num_pages * stride_elems);
        volatile uint64_t v = buf[idx]; (void)v;
    }
}

/* ------------------------------------------------------------------ */
/*  main                                                              */
/* ------------------------------------------------------------------ */

int main(int argc, char** argv) {
    Experiment exp;
    exp.init("shared_tlb", argc, argv);
    print_gpu_info();

    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    int num_sms = prop.multiProcessorCount;
    printf("  [*] GPU has %d SMs\n", num_sms);

    if (num_sms < 2) {
        printf("  [!] Need ≥ 2 SMs.  Aborting.\n");
        return 1;
    }

    // Buffers
    uint64_t* target = uvm_alloc<uint64_t>(GPU_PAGE_ELEMS);
    target[0] = 0;

    const size_t evict_pages = 1024;
    const size_t evict_elems = evict_pages * GPU_PAGE_ELEMS;
    uint64_t* evict_buf = uvm_alloc<uint64_t>(evict_elems);
    // Seed-dependent initialisation
    std::mt19937 rng(exp.seed);
    for (size_t i = 0; i < evict_elems; i += GPU_PAGE_ELEMS)
        evict_buf[i] = rng();
    CUDA_CHECK(cudaDeviceSynchronize());

    uint64_t* d_lat = uvm_alloc<uint64_t>(1);

    FILE* fp = exp.open_csv("shared_tlb.csv");
    fprintf(fp, "# seed=%u repeat=%d\n", exp.seed, exp.repeat);
    fprintf(fp, "probe_sm,evictor_sm,baseline_lat,interfered_lat,delta\n");

    printf("\n  %-10s  %-11s  %-12s  %-15s  %s\n",
           "ProbeSM", "EvictorSM", "Baseline", "Interfered", "Delta");

    int probe_sm = 0;
    // Test multiple evictor SMs for cross-SM interference evidence
    for (int esm = 0; esm < num_sms && esm < 8; esm++) {
        // Average over multiple trials for each SM pair
        int64_t total_delta = 0;
        uint64_t total_base = 0, total_inter = 0;

        for (int trial = 0; trial < exp.repeat; trial++) {
            // Baseline (no evictor)
            probe_kernel<<<num_sms * 2, 1>>>(target, probe_sm, 200, d_lat);
            CUDA_CHECK(cudaDeviceSynchronize());
            uint64_t baseline = *d_lat;

            // Evictor + probe
            evictor_kernel<<<num_sms * 2, 1>>>(evict_buf, evict_pages,
                                                GPU_PAGE_ELEMS, esm);
            CUDA_CHECK(cudaDeviceSynchronize());

            probe_kernel<<<num_sms * 2, 1>>>(target, probe_sm, 200, d_lat);
            CUDA_CHECK(cudaDeviceSynchronize());
            uint64_t interfered = *d_lat;

            total_base  += baseline;
            total_inter += interfered;
            total_delta += (int64_t)interfered - (int64_t)baseline;
        }

        double avg_base  = (double)total_base  / exp.repeat;
        double avg_inter = (double)total_inter / exp.repeat;
        double avg_delta = (double)total_delta / exp.repeat;

        printf("  %-10d  %-11d  %-12.1f  %-15.1f  %.1f%s\n",
               probe_sm, esm, avg_base, avg_inter, avg_delta,
               (esm != probe_sm && avg_delta > 20) ? "  ← interference!" : "");
        fprintf(fp, "%d,%d,%.1f,%.1f,%.1f\n",
                probe_sm, esm, avg_base, avg_inter, avg_delta);
    }

    fclose(fp);
    uvm_free(target);
    uvm_free(evict_buf);
    uvm_free(d_lat);
    exp.finish();
    return 0;
}
