/*
 * eviction_set.cu — Tasks 4 & 5: Build Eviction Sets +
 *                   Reverse-Engineer the TLB Indexing Function
 *
 * WHAT IT DOES:
 *   1. Allocates a pool of candidate pages (random order per seed).
 *   2. Picks a target page.
 *   3. Uses group-testing (iterative reduction) to find the MINIMAL
 *      set of pages whose access evicts the target from the L3 TLB.
 *   4. XORs page-frame numbers to identify the set-index bits.
 *
 * WHY EACH RUN IS DIFFERENT:
 *   - Random seed changes the order candidates are tested, and which
 *     virtual addresses cudaMallocManaged returns (affected by ASLR
 *     and allocation order).
 *   - Threshold calibration adapts to current GPU thermals.
 *
 * OUTPUT:
 *   experiments/<dir>/eviction_set.csv      (member addresses)
 *   experiments/<dir>/indexing_analysis.txt  (XOR bit analysis)
 *   experiments/<dir>/metadata.txt
 *
 * USAGE:
 *   ./build/eviction/eviction_set
 *   ./build/eviction/eviction_set --seed 777
 */

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <algorithm>
#include <random>
#include "../common/config.h"
#include "../common/timer.cuh"
#include "../common/utils.cuh"
#include "../common/experiment.cuh"

/* ------------------------------------------------------------------ */
/*  Kernels                                                           */
/* ------------------------------------------------------------------ */

__global__ void probe_target(uint64_t* target, uint64_t* out_lat) {
    uint64_t t0 = tic();
    volatile uint64_t v = *target; (void)v;
    uint64_t t1 = tic();
    *out_lat = t1 - t0;
}

__global__ void prime_candidates(uint64_t** pages, int count) {
    for (int i = 0; i < count; i++) {
        volatile uint64_t v = *(pages[i]); (void)v;
    }
}

/* ------------------------------------------------------------------ */
/*  Eviction check                                                    */
/* ------------------------------------------------------------------ */

bool causes_eviction(uint64_t* target,
                     std::vector<uint64_t*>& cands,
                     uint64_t** d_arr,
                     uint64_t* d_lat,
                     uint64_t threshold)
{
    int n = (int)cands.size();
    if (n == 0) return false;

    CUDA_CHECK(cudaMemcpy(d_arr, cands.data(),
                           n * sizeof(uint64_t*),
                           cudaMemcpyHostToDevice));

    // Bring target into TLB
    probe_target<<<1, 1>>>(target, d_lat);
    CUDA_CHECK(cudaDeviceSynchronize());

    // Prime with candidates
    prime_candidates<<<1, 1>>>(d_arr, n);
    CUDA_CHECK(cudaDeviceSynchronize());

    // Probe target again
    probe_target<<<1, 1>>>(target, d_lat);
    CUDA_CHECK(cudaDeviceSynchronize());

    uint64_t lat;
    CUDA_CHECK(cudaMemcpy(&lat, d_lat, sizeof(uint64_t),
                           cudaMemcpyDeviceToHost));
    return lat > threshold;
}

/* ------------------------------------------------------------------ */
/*  Group-testing reduction                                           */
/* ------------------------------------------------------------------ */

std::vector<uint64_t*> find_eviction_set(uint64_t* target,
                                          std::vector<uint64_t*>& pool,
                                          uint64_t** d_arr,
                                          uint64_t* d_lat,
                                          uint64_t threshold,
                                          int target_ways)
{
    std::vector<uint64_t*> working = pool;

    // Three reduction passes (each pass may remove more redundancy)
    for (int pass = 0; pass < 3; pass++) {
        for (size_t i = 0; i < working.size(); ) {
            if ((int)working.size() <= target_ways) break;

            uint64_t* removed = working[i];
            working.erase(working.begin() + i);

            if (!causes_eviction(target, working, d_arr, d_lat, threshold)) {
                // Candidate was needed — put it back
                working.insert(working.begin() + i, removed);
                i++;
            }
            // else: redundant, stays removed
        }
    }
    return working;
}

/* ------------------------------------------------------------------ */
/*  XOR indexing analysis                                             */
/* ------------------------------------------------------------------ */

void analyse_indexing(const std::vector<uint64_t*>& members, FILE* fp) {
    if (members.size() < 2) return;

    fprintf(fp, "=== TLB Set-Index Analysis ===\n\n");
    fprintf(fp, "Eviction set size: %zu  (expected: %d ways)\n\n",
            members.size(), L3_TLB_WAYS);

    std::vector<uint64_t> pfns;
    fprintf(fp, "Member addresses and page-frame numbers:\n");
    for (size_t i = 0; i < members.size(); i++) {
        uint64_t addr = (uint64_t)members[i];
        uint64_t pfn  = addr >> GPU_PAGE_SHIFT;
        pfns.push_back(pfn);
        fprintf(fp, "  [%2zu] addr=0x%012lx  pfn=0x%08lx\n", i, addr, pfn);
    }

    fprintf(fp, "\nPairwise XOR of PFNs with PFN[0]:\n");
    uint64_t or_mask = 0;
    for (size_t i = 1; i < pfns.size(); i++) {
        uint64_t x = pfns[0] ^ pfns[i];
        or_mask |= x;
        fprintf(fp, "  pfn[0] ^ pfn[%zu] = 0x%08lx  (bits: ", i, x);
        for (int b = 23; b >= 0; b--)
            fprintf(fp, "%c", (x >> b) & 1 ? '1' : '0');
        fprintf(fp, ")\n");
    }

    fprintf(fp, "\nOR-mask of all XORs: 0x%08lx\n", or_mask);
    fprintf(fp, "Candidate set-index bits (where OR-mask is 0):\n  ");
    for (int b = 23; b >= 0; b--) {
        if (!((or_mask >> b) & 1)) fprintf(fp, "bit_%d ", b);
    }
    fprintf(fp, "\n\nInterpretation: these PFN bits are identical across\n"
                "all eviction-set members and likely form the TLB set index.\n");
}

/* ------------------------------------------------------------------ */
/*  main                                                              */
/* ------------------------------------------------------------------ */

int main(int argc, char** argv) {
    Experiment exp;
    exp.init("eviction_set", argc, argv);
    print_gpu_info();

    printf("  [*] Calibrating threshold...\n");
    uint64_t threshold = calibrate_threshold(exp.seed);

    // Allocate candidate pool (shuffled order depends on seed)
    const size_t pool_size = EVICT_CANDIDATE_POOL;
    printf("  [*] Allocating %zu candidate pages...\n", pool_size);

    std::vector<uint64_t*> pool(pool_size);
    for (size_t i = 0; i < pool_size; i++) {
        pool[i] = uvm_alloc<uint64_t>(GPU_PAGE_ELEMS);
        pool[i][0] = (uint64_t)i;  // touch page
    }

    // Shuffle the pool so reduction tests a different order each seed
    std::mt19937 rng(exp.seed);
    std::shuffle(pool.begin(), pool.end(), rng);

    // Target page
    uint64_t* target = uvm_alloc<uint64_t>(GPU_PAGE_ELEMS);
    target[0] = 0;

    uint64_t** d_arr;
    CUDA_CHECK(cudaMalloc(&d_arr, pool_size * sizeof(uint64_t*)));
    uint64_t* d_lat = uvm_alloc<uint64_t>(1);
    CUDA_CHECK(cudaDeviceSynchronize());

    printf("  [*] Finding eviction set (target_ways=%d)...\n", L3_TLB_WAYS);
    auto eset = find_eviction_set(target, pool, d_arr, d_lat,
                                   threshold, L3_TLB_WAYS);
    printf("  [+] Eviction set size: %zu\n", eset.size());

    // Write CSV
    FILE* fp_csv = exp.open_csv("eviction_set.csv");
    fprintf(fp_csv, "# seed=%u threshold=%lu\n", exp.seed, threshold);
    fprintf(fp_csv, "member_index,address,pfn\n");
    for (size_t i = 0; i < eset.size(); i++) {
        uint64_t addr = (uint64_t)eset[i];
        fprintf(fp_csv, "%zu,0x%lx,0x%lx\n", i, addr, addr >> GPU_PAGE_SHIFT);
    }
    fclose(fp_csv);

    // Write indexing analysis
    FILE* fp_txt = exp.open_txt("indexing_analysis.txt");
    fprintf(fp_txt, "Seed: %u | Threshold: %lu cycles\n\n", exp.seed, threshold);
    analyse_indexing(eset, fp_txt);
    fclose(fp_txt);

    // Cleanup
    CUDA_CHECK(cudaFree(d_arr));
    uvm_free(d_lat);
    uvm_free(target);
    for (auto* p : pool) uvm_free(p);

    exp.finish();
    return 0;
}
