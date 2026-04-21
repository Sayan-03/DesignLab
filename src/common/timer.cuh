#ifndef TIMER_CUH
#define TIMER_CUH

/*
 * timer.cuh — Cycle-accurate GPU timing helpers.
 *
 * Device side : tic() reads the 64-bit SM clock via inline PTX.
 * Host side   : CudaTimer wraps cudaEvent for wall-clock timing.
 */

#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>

/* ---- Error-checking macro ---------------------------------------- */

#define CUDA_CHECK(call)                                                \
    do {                                                                \
        cudaError_t err = (call);                                       \
        if (err != cudaSuccess) {                                       \
            fprintf(stderr, "CUDA error at %s:%d — %s\n",              \
                    __FILE__, __LINE__, cudaGetErrorString(err));        \
            exit(EXIT_FAILURE);                                         \
        }                                                               \
    } while (0)

/* ---- Device-side clock read -------------------------------------- */

__device__ __forceinline__ uint64_t tic() {
    uint64_t t;
    asm volatile("mov.u64 %0, %%clock64;" : "=l"(t));
    return t;
}

/* ---- Host-side CUDA event timer ---------------------------------- */

struct CudaTimer {
    cudaEvent_t start, stop;
    CudaTimer()  { cudaEventCreate(&start); cudaEventCreate(&stop); }
    ~CudaTimer() { cudaEventDestroy(start); cudaEventDestroy(stop); }

    void begin(cudaStream_t s = 0) { cudaEventRecord(start, s); }
    void end(cudaStream_t s = 0)   { cudaEventRecord(stop, s);  }

    float elapsed_ms() {
        cudaEventSynchronize(stop);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, start, stop);
        return ms;
    }
};

#endif /* TIMER_CUH */
