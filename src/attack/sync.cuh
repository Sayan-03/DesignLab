#ifndef SYNC_CUH
#define SYNC_CUH

/*
 * sync.cuh — Task 9: Synchronisation Mechanism
 *
 * A UVM-based control block shared between the Trojan (sender) and
 * Spy (receiver).  Uses busy-wait with __threadfence_system() to
 * ensure cross-process / cross-stream visibility of flag updates.
 *
 * Protocol per bit:
 *   Spy:    PRIME → set ack → wait for ready
 *   Trojan: wait for ack → encode bit → set ready
 *   Spy:    PROBE → decode → set ack
 *   (repeat)
 */

#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include "config.h"
#include "timer.cuh"

struct ChannelCtrl {
    volatile int phase;       // current bit index
    volatile int ready;       // 1 = Trojan has encoded the bit
    volatile int ack;         // 1 = Spy has finished probing
    volatile int done;        // 1 = transmission complete
    volatile int aborted;     // 1 = timeout occurred, both sides should exit
    int          total_bits;
};

inline ChannelCtrl* alloc_ctrl(int total_bits) {
    ChannelCtrl* ctrl = nullptr;
    CUDA_CHECK(cudaMallocManaged(&ctrl, sizeof(ChannelCtrl)));
    ctrl->phase = 0;  ctrl->ready = 0;
    ctrl->ack   = 0;  ctrl->done  = 0;
    ctrl->aborted = 0;
    ctrl->total_bits = total_bits;
    return ctrl;
}

inline void free_ctrl(ChannelCtrl* ctrl) {
    if (ctrl) CUDA_CHECK(cudaFree(ctrl));
}

/* ---- Device helpers ---------------------------------------------- */

// Busy-wait WITH timeout.  Returns true if flag matched, false if timed out.
// Default timeout from config.h prevents infinite hangs on fast GPUs.
__device__ __forceinline__
bool spin_wait(volatile int* flag, int expected,
               uint64_t timeout = SYNC_TIMEOUT_CYCLES)
{
    uint64_t start = tic();
    while (*flag != expected) {
        if (tic() - start > timeout) return false;  // TIMED OUT
        __nanosleep(100);
    }
    return true;  // matched
}

#endif /* SYNC_CUH */
