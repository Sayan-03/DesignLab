#ifndef EXPERIMENT_CUH
#define EXPERIMENT_CUH

/*
 * experiment.cuh — Experiment Framework
 *
 * Makes every run a unique, reproducible experiment by:
 *   1. Generating a random seed from the system clock (or accepting
 *      a user-supplied seed via command-line).
 *   2. Creating a timestamped output directory under experiments/.
 *   3. Writing a metadata file with seed, GPU info, date, and params.
 *   4. Providing helpers to open CSV files in the experiment directory.
 *
 * USAGE:
 *   int main(int argc, char** argv) {
 *       Experiment exp;
 *       exp.init("pointer_chase", argc, argv);
 *       FILE* fp = exp.open_csv("latency_vs_pages.csv");
 *       // ... run experiment ...
 *       fclose(fp);
 *       exp.finish();
 *   }
 *
 * COMMAND-LINE:
 *   ./binary                    → random seed, auto-named directory
 *   ./binary --seed 12345       → fixed seed (reproducible)
 *   ./binary --repeat 10        → override BENCH_REPEAT
 *   ./binary --max-pages 8192   → override BENCH_MAX_PAGES
 *   ./binary --msg-bits 512     → override CHANNEL_MSG_BITS
 *   ./binary --probe-iters 10   → override CHANNEL_PROBE_ITERS
 */

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <cstdint>
#include <sys/stat.h>
#include <sys/types.h>
#include "config.h"
#include "timer.cuh"

struct Experiment {
    /* ---- identity ------------------------------------------------ */
    unsigned    seed;               // RNG seed for this run
    char        name[64];           // experiment name (e.g. "pointer_chase")
    char        dir[256];           // output directory path
    char        timestamp[32];      // YYYYMMDD_HHMMSS
    char        gpu[128];           // GPU model name
    int         run_id;             // unique run counter within name

    /* ---- tunables (overridable via CLI) -------------------------- */
    int         repeat;             // number of measurement repeats
    int         warmup;             // warm-up iterations
    size_t      max_pages;          // max working-set pages
    int         msg_bits;           // covert channel message length
    int         probe_iters;        // Prime+Probe averaging iterations

    /* ---- methods ------------------------------------------------- */

    void init(const char* exp_name, int argc, char** argv) {
        strncpy(name, exp_name, sizeof(name) - 1);

        // Defaults from config.h
        repeat      = BENCH_REPEAT;
        warmup      = BENCH_WARMUP_ITERS;
        max_pages   = BENCH_MAX_PAGES;
        msg_bits    = CHANNEL_MSG_BITS;
        probe_iters = CHANNEL_PROBE_ITERS;

        // Seed: random from clock unless --seed is given
        seed = (unsigned)(time(NULL) ^ clock());

        // Parse CLI overrides
        for (int i = 1; i < argc; i++) {
            if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc)
                seed = (unsigned)atoi(argv[++i]);
            else if (strcmp(argv[i], "--repeat") == 0 && i + 1 < argc)
                repeat = atoi(argv[++i]);
            else if (strcmp(argv[i], "--max-pages") == 0 && i + 1 < argc)
                max_pages = (size_t)atol(argv[++i]);
            else if (strcmp(argv[i], "--msg-bits") == 0 && i + 1 < argc)
                msg_bits = atoi(argv[++i]);
            else if (strcmp(argv[i], "--probe-iters") == 0 && i + 1 < argc)
                probe_iters = atoi(argv[++i]);
        }

        // Timestamp
        time_t now = time(NULL);
        struct tm* t = localtime(&now);
        strftime(timestamp, sizeof(timestamp), "%Y%m%d_%H%M%S", t);

        // GPU name
        cudaDeviceProp prop;
        CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
        snprintf(gpu, sizeof(gpu), "%s", prop.name);

        // Create output directory: experiments/<name>_<timestamp>_<seed>/
        snprintf(dir, sizeof(dir), "experiments/%s_%s_%u",
                 name, timestamp, seed);
        mkdir("experiments", 0755);
        mkdir(dir, 0755);

        // Write metadata
        char meta_path[300];
        snprintf(meta_path, sizeof(meta_path), "%s/metadata.txt", dir);
        FILE* fp = fopen(meta_path, "w");
        if (fp) {
            fprintf(fp, "experiment    : %s\n", name);
            fprintf(fp, "timestamp     : %s\n", timestamp);
            fprintf(fp, "seed          : %u\n", seed);
            fprintf(fp, "gpu           : %s\n", gpu);
            fprintf(fp, "compute_cap   : %d.%d\n", prop.major, prop.minor);
            fprintf(fp, "num_sms       : %d\n", prop.multiProcessorCount);
            fprintf(fp, "clock_mhz     : %d\n", prop.clockRate / 1000);
            fprintf(fp, "vram_mb       : %zu\n", prop.totalGlobalMem >> 20);
            fprintf(fp, "repeat        : %d\n", repeat);
            fprintf(fp, "warmup        : %d\n", warmup);
            fprintf(fp, "max_pages     : %zu\n", max_pages);
            fprintf(fp, "msg_bits      : %d\n", msg_bits);
            fprintf(fp, "probe_iters   : %d\n", probe_iters);
            fprintf(fp, "page_size     : %lu\n", GPU_PAGE_SIZE);
            fprintf(fp, "l3_tlb_ways   : %d\n", L3_TLB_WAYS);
            fclose(fp);
        }

        // Banner
        printf("\n");
        printf("╔══════════════════════════════════════════════════╗\n");
        printf("║  EXPERIMENT: %-36s ║\n", name);
        printf("║  Seed : %-10u   GPU: %-21s ║\n", seed, gpu);
        printf("║  Time : %-40s ║\n", timestamp);
        printf("║  Dir  : %-40s ║\n", dir);
        printf("╚══════════════════════════════════════════════════╝\n\n");
    }

    // Open a CSV file inside the experiment directory.
    FILE* open_csv(const char* filename) {
        char path[512];
        snprintf(path, sizeof(path), "%s/%s", dir, filename);
        FILE* fp = fopen(path, "w");
        if (!fp) { perror(path); exit(1); }
        return fp;
    }

    // Open a plain text file inside the experiment directory.
    FILE* open_txt(const char* filename) {
        return open_csv(filename);  // same logic
    }

    void finish() {
        printf("\n[✓] Experiment complete.  Results in: %s/\n\n", dir);
    }
};

#endif /* EXPERIMENT_CUH */
