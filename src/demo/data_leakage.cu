/*
 * data_leakage.cu — Tasks 8–11: End-to-End Covert Channel Demo
 *
 * WHAT IT DOES:
 *   1. Calibrates TLB hit/miss threshold (adapts to current thermals).
 *   2. Generates a RANDOM secret message (seed-dependent).
 *   3. Allocates eviction-set and prime-set pages.
 *   4. Launches Trojan and Spy on separate CUDA streams.
 *   5. Trojan encodes secret bit-by-bit via TLB eviction.
 *   6. Spy decodes via Prime+Probe latency measurement.
 *   7. Compares sent vs received, computes BER and bandwidth.
 *   8. Writes a full experiment report.
 *
 * WHY EACH RUN IS DIFFERENT:
 *   - Random seed → different secret message each time.
 *   - Threshold calibration adapts to current GPU temperature.
 *   - --msg-bits controls message length (more bits → better BER stats).
 *   - --probe-iters controls noise averaging (fewer → faster but noisier).
 *   - GPU scheduler timing jitter produces natural variance.
 *
 * OUTPUT:
 *   experiments/<dir>/leakage_latencies.csv  (per-bit timing data)
 *   experiments/<dir>/leakage_report.txt     (summary with BER, bandwidth)
 *   experiments/<dir>/secret_sent.bin        (raw bytes sent)
 *   experiments/<dir>/secret_received.bin    (raw bytes received)
 *   experiments/<dir>/metadata.txt           (experiment parameters)
 *
 * USAGE:
 *   ./build/demo/data_leakage
 *   ./build/demo/data_leakage --seed 12345
 *   ./build/demo/data_leakage --msg-bits 512 --probe-iters 10
 *   ./build/demo/data_leakage --msg-bits 1024 --probe-iters 3
 *
 * EXPERIMENT IDEAS:
 *   Run 1: default params           → baseline BER and bandwidth
 *   Run 2: --probe-iters 1          → max bandwidth, higher BER
 *   Run 3: --probe-iters 20         → min BER, lower bandwidth
 *   Run 4: --msg-bits 1024          → longer message, better BER average
 *   Run 5: same --seed as Run 1     → reproducibility check
 */

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <random>
#include "../common/config.h"
#include "../common/timer.cuh"
#include "../common/utils.cuh"
#include "../common/experiment.cuh"
#include "../attack/sync.cuh"

/* ================================================================== */
/*  Trojan kernel                                                     */
/* ================================================================== */

__global__ void trojan_kernel(ChannelCtrl*    ctrl,
                               uint64_t**     evict_pages,
                               int            evict_count,
                               const uint8_t* secret,
                               int            num_bits)
{
    for (int b = 0; b < num_bits; b++) {
        if (ctrl->aborted) return;

        if (b > 0) {
            if (!spin_wait(&ctrl->ack, 1)) {
                ctrl->aborted = 1;
                __threadfence_system();
                return;  // timeout — abort cleanly
            }
            ctrl->ack = 0;
            __threadfence_system();
        }
        ctrl->phase = b;

        uint8_t bit = (secret[b / 8] >> (b % 8)) & 1;
        if (bit == 0) {
            for (int i = 0; i < evict_count; i++) {
                volatile uint64_t v = *(evict_pages[i]); (void)v;
            }
        }
        __threadfence_system();
        ctrl->ready = 1;
    }

    if (!spin_wait(&ctrl->ack, 1)) {
        ctrl->aborted = 1;
        __threadfence_system();
        return;
    }
    ctrl->done = 1;
    __threadfence_system();
}

/* ================================================================== */
/*  Spy kernel                                                        */
/* ================================================================== */

__global__ void spy_kernel(ChannelCtrl* ctrl,
                            uint64_t**   prime_pages,
                            int          prime_count,
                            uint8_t*     decoded,
                            uint64_t     threshold,
                            uint64_t*    latencies,
                            int          probe_iters,
                            int          num_bits)
{
    for (int b = 0; b < num_bits; b++) {
        if (ctrl->aborted) return;

        // PRIME
        for (int i = 0; i < prime_count; i++) {
            volatile uint64_t v = *(prime_pages[i]); (void)v;
        }
        __threadfence_system();

        if (b > 0) {
            ctrl->ack = 1;
            __threadfence_system();
        }

        // Wait for Trojan (with timeout)
        if (!spin_wait(&ctrl->ready, 1)) {
            ctrl->aborted = 1;
            __threadfence_system();
            return;  // timeout — abort cleanly
        }
        ctrl->ready = 0;
        __threadfence_system();

        // PROBE
        uint64_t total_lat = 0;
        for (int rep = 0; rep < probe_iters; rep++) {
            for (int i = 0; i < prime_count; i++) {
                uint64_t t0 = tic();
                volatile uint64_t v = *(prime_pages[i]); (void)v;
                uint64_t t1 = tic();
                total_lat += (t1 - t0);
            }
        }
        uint64_t avg_lat = total_lat / (probe_iters * prime_count);
        latencies[b] = avg_lat;

        uint8_t bit = (avg_lat > threshold) ? 0 : 1;
        if (bit) decoded[b / 8] |= (1 << (b % 8));
    }

    ctrl->ack = 1;
    __threadfence_system();
}

/* ================================================================== */
/*  main                                                              */
/* ================================================================== */

int main(int argc, char** argv) {
    Experiment exp;
    exp.init("data_leakage", argc, argv);
    print_gpu_info();

    const int num_bits  = exp.msg_bits;
    const int num_bytes = (num_bits + 7) / 8;
    const int evict_ways = L3_TLB_WAYS;

    /* -------------------------------------------------------------- */
    /*  Step 1: Calibrate threshold                                   */
    /* -------------------------------------------------------------- */

    printf("  [1/6] Calibrating TLB hit/miss threshold...\n");
    uint64_t threshold = calibrate_threshold(exp.seed);

    /* -------------------------------------------------------------- */
    /*  Step 2: Generate random secret                                */
    /* -------------------------------------------------------------- */

    printf("  [2/6] Generating random secret (%d bits, seed=%u)...\n",
           num_bits, exp.seed);

    uint8_t* secret = (uint8_t*)calloc(num_bytes, 1);
    std::mt19937 rng(exp.seed);
    for (int i = 0; i < num_bytes; i++)
        secret[i] = (uint8_t)(rng() & 0xFF);

    printf("        Sent: ");
    for (int i = 0; i < num_bytes && i < 16; i++) printf("%02X ", secret[i]);
    if (num_bytes > 16) printf("...");
    printf("\n");

    // Save raw secret
    FILE* fp_sec = exp.open_txt("secret_sent.hex");
    for (int i = 0; i < num_bytes; i++) fprintf(fp_sec, "%02X", secret[i]);
    fprintf(fp_sec, "\n");
    fclose(fp_sec);

    /* -------------------------------------------------------------- */
    /*  Step 3: Allocate pages                                        */
    /* -------------------------------------------------------------- */

    printf("  [3/6] Allocating %d eviction + %d prime pages...\n",
           evict_ways, evict_ways);

    std::vector<uint64_t*> evict_pages(evict_ways), prime_pages(evict_ways);
    for (int i = 0; i < evict_ways; i++) {
        evict_pages[i] = uvm_alloc<uint64_t>(GPU_PAGE_ELEMS);
        prime_pages[i] = uvm_alloc<uint64_t>(GPU_PAGE_ELEMS);
        evict_pages[i][0] = rng();
        prime_pages[i][0] = rng();
    }

    uint64_t** d_evict;
    CUDA_CHECK(cudaMalloc(&d_evict, evict_ways * sizeof(uint64_t*)));
    CUDA_CHECK(cudaMemcpy(d_evict, evict_pages.data(),
                           evict_ways * sizeof(uint64_t*),
                           cudaMemcpyHostToDevice));

    uint64_t** d_prime;
    CUDA_CHECK(cudaMalloc(&d_prime, evict_ways * sizeof(uint64_t*)));
    CUDA_CHECK(cudaMemcpy(d_prime, prime_pages.data(),
                           evict_ways * sizeof(uint64_t*),
                           cudaMemcpyHostToDevice));

    uint8_t*  d_secret   = uvm_alloc<uint8_t>(num_bytes);
    uint8_t*  d_decoded  = uvm_alloc<uint8_t>(num_bytes);
    uint64_t* d_latencies = uvm_alloc<uint64_t>(num_bits);
    memcpy(d_secret, secret, num_bytes);
    memset(d_decoded, 0, num_bytes);

    ChannelCtrl* ctrl = alloc_ctrl(num_bits);
    CUDA_CHECK(cudaDeviceSynchronize());

    /* -------------------------------------------------------------- */
    /*  Step 4: Launch covert channel                                 */
    /* -------------------------------------------------------------- */

    printf("  [4/6] Launching covert channel (%d bits, probe_iters=%d)...\n",
           num_bits, exp.probe_iters);

    cudaStream_t s_trojan, s_spy;
    CUDA_CHECK(cudaStreamCreate(&s_trojan));
    CUDA_CHECK(cudaStreamCreate(&s_spy));

    CudaTimer timer;
    timer.begin();

    spy_kernel<<<1, 1, 0, s_spy>>>(ctrl, d_prime, evict_ways,
                                    d_decoded, threshold,
                                    d_latencies, exp.probe_iters, num_bits);

    trojan_kernel<<<1, 1, 0, s_trojan>>>(ctrl, d_evict, evict_ways,
                                          d_secret, num_bits);

    CUDA_CHECK(cudaStreamSynchronize(s_trojan));
    CUDA_CHECK(cudaStreamSynchronize(s_spy));

    timer.end();
    float elapsed_ms = timer.elapsed_ms();

    // Check if either side timed out
    if (ctrl->aborted) {
        printf("\n  [!!] CHANNEL ABORTED — synchronisation timed out.\n");
        printf("       This usually means the calibration threshold is wrong\n");
        printf("       (hit and miss latencies are indistinguishable).\n");
        printf("       Completed %d / %d bits before timeout.\n\n", ctrl->phase, num_bits);
        printf("       Suggestions:\n");
        printf("       - Run benchmarks first to understand your GPU's TLB\n");
        printf("       - Try: --probe-iters 20  (more averaging)\n");
        printf("       - Check calibration output above for hit vs miss gap\n\n");
        // Still fall through to analysis — partial results are useful
    }

    /* -------------------------------------------------------------- */
    /*  Step 5: Analyse results                                       */
    /* -------------------------------------------------------------- */

    printf("  [5/6] Analysing results...\n\n");

    int bit_errors = 0;
    for (int b = 0; b < num_bits; b++) {
        int sent = (secret[b / 8] >> (b % 8)) & 1;
        int recv = (d_decoded[b / 8] >> (b % 8)) & 1;
        if (sent != recv) bit_errors++;
    }

    double ber = (double)bit_errors / num_bits;
    double bandwidth = num_bits / (elapsed_ms / 1000.0);

    printf("  ╔═══════════════════════════════════════════════╗\n");
    printf("  ║           COVERT CHANNEL RESULTS              ║\n");
    printf("  ╠═══════════════════════════════════════════════╣\n");
    printf("  ║  Bits transmitted : %-25d ║\n", num_bits);
    printf("  ║  Bit errors       : %-25d ║\n", bit_errors);
    printf("  ║  BER              : %-25.6f ║\n", ber);
    printf("  ║  Elapsed          : %-22.2f ms ║\n", elapsed_ms);
    printf("  ║  Bandwidth        : %-20.2f bps ║\n", bandwidth);
    printf("  ║  Probe iters      : %-25d ║\n", exp.probe_iters);
    printf("  ║  Seed             : %-25u ║\n", exp.seed);
    printf("  ╚═══════════════════════════════════════════════╝\n");

    printf("\n  Sent : ");
    for (int i = 0; i < num_bytes && i < 16; i++) printf("%02X ", secret[i]);
    printf("\n  Recv : ");
    for (int i = 0; i < num_bytes && i < 16; i++) printf("%02X ", d_decoded[i]);
    printf("\n");

    /* -------------------------------------------------------------- */
    /*  Step 6: Write reports                                         */
    /* -------------------------------------------------------------- */

    printf("  [6/6] Writing reports...\n");

    // Per-bit latency CSV
    FILE* fp_lat = exp.open_csv("leakage_latencies.csv");
    fprintf(fp_lat, "# seed=%u msg_bits=%d probe_iters=%d threshold=%lu\n",
            exp.seed, num_bits, exp.probe_iters, threshold);
    fprintf(fp_lat, "bit_index,latency_cycles,sent_bit,recv_bit,correct\n");
    for (int b = 0; b < num_bits; b++) {
        int sent = (secret[b / 8] >> (b % 8)) & 1;
        int recv = (d_decoded[b / 8] >> (b % 8)) & 1;
        fprintf(fp_lat, "%d,%lu,%d,%d,%d\n",
                b, d_latencies[b], sent, recv, sent == recv);
    }
    fclose(fp_lat);

    // Received hex
    FILE* fp_recv = exp.open_txt("secret_received.hex");
    for (int i = 0; i < num_bytes; i++) fprintf(fp_recv, "%02X", d_decoded[i]);
    fprintf(fp_recv, "\n");
    fclose(fp_recv);

    // Summary report
    FILE* fp_rpt = exp.open_txt("leakage_report.txt");
    fprintf(fp_rpt, "GPU TLB Covert Channel — Experiment Report\n");
    fprintf(fp_rpt, "===========================================\n\n");
    fprintf(fp_rpt, "Experiment ID : %s_%u\n", exp.timestamp, exp.seed);
    fprintf(fp_rpt, "GPU           : %s\n", exp.gpu);
    fprintf(fp_rpt, "Seed          : %u\n", exp.seed);
    fprintf(fp_rpt, "Message bits  : %d\n", num_bits);
    fprintf(fp_rpt, "Probe iters   : %d\n", exp.probe_iters);
    fprintf(fp_rpt, "Threshold     : %lu cycles\n", threshold);
    fprintf(fp_rpt, "Eviction ways : %d\n\n", evict_ways);
    fprintf(fp_rpt, "--- Results ---\n");
    fprintf(fp_rpt, "Bit errors    : %d / %d\n", bit_errors, num_bits);
    fprintf(fp_rpt, "BER           : %.6f (%.2f%%)\n", ber, ber * 100);
    fprintf(fp_rpt, "Elapsed       : %.2f ms\n", elapsed_ms);
    fprintf(fp_rpt, "Bandwidth     : %.2f bps\n\n", bandwidth);
    fprintf(fp_rpt, "--- Data ---\n");
    fprintf(fp_rpt, "Sent          : ");
    for (int i = 0; i < num_bytes; i++) fprintf(fp_rpt, "%02X", secret[i]);
    fprintf(fp_rpt, "\nReceived      : ");
    for (int i = 0; i < num_bytes; i++) fprintf(fp_rpt, "%02X", d_decoded[i]);
    fprintf(fp_rpt, "\n\n");

    // Latency statistics
    double lat_sum = 0, lat_sumsq = 0;
    double lat_sum_0 = 0, lat_sum_1 = 0;
    int cnt_0 = 0, cnt_1 = 0;
    for (int b = 0; b < num_bits; b++) {
        double l = (double)d_latencies[b];
        lat_sum += l; lat_sumsq += l * l;
        int sent = (secret[b / 8] >> (b % 8)) & 1;
        if (sent == 0) { lat_sum_0 += l; cnt_0++; }
        else           { lat_sum_1 += l; cnt_1++; }
    }
    double lat_mean = lat_sum / num_bits;
    double lat_std  = sqrt(lat_sumsq / num_bits - lat_mean * lat_mean);
    fprintf(fp_rpt, "--- Latency Statistics ---\n");
    fprintf(fp_rpt, "Overall mean  : %.1f cycles (std %.1f)\n", lat_mean, lat_std);
    if (cnt_0 > 0)
        fprintf(fp_rpt, "Bit-0 mean    : %.1f cycles (eviction expected)\n",
                lat_sum_0 / cnt_0);
    if (cnt_1 > 0)
        fprintf(fp_rpt, "Bit-1 mean    : %.1f cycles (no eviction expected)\n",
                lat_sum_1 / cnt_1);
    fprintf(fp_rpt, "Threshold     : %lu cycles\n", threshold);
    fclose(fp_rpt);

    /* -------------------------------------------------------------- */
    /*  Cleanup                                                       */
    /* -------------------------------------------------------------- */

    CUDA_CHECK(cudaStreamDestroy(s_trojan));
    CUDA_CHECK(cudaStreamDestroy(s_spy));
    CUDA_CHECK(cudaFree(d_evict));
    CUDA_CHECK(cudaFree(d_prime));
    free_ctrl(ctrl);
    free(secret);
    uvm_free(d_secret);
    uvm_free(d_decoded);
    uvm_free(d_latencies);
    for (auto* p : evict_pages) uvm_free(p);
    for (auto* p : prime_pages) uvm_free(p);

    exp.finish();
    return 0;
}
