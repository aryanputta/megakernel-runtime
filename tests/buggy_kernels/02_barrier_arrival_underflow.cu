// Buggy Kernel 02: Block-divergent grid barrier arrival -> arrival underflow deadlock.
#include "../../csrc/common.cuh"

__global__ void buggy_barrier_underflow(float* x, int* barrier_counter, int n) {
    int bid = blockIdx.x;
    int tid = threadIdx.x;
    int num_blocks = gridDim.x;
    int stage_target = 0;

    if (bid < num_blocks - 1) {
        x[bid * blockDim.x + tid] += 1.0f;
        grid_barrier_sync(barrier_counter, &stage_target, num_blocks);  // BUG: last CTA never arrives!
    }
}
