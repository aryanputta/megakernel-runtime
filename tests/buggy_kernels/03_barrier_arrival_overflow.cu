// Buggy Kernel 03: Duplicate atomicAdd arrival -> arrival overflow / premature release.
__global__ void buggy_barrier_overflow(float* x, int* barrier_counter, int num_layers) {
    int tid = threadIdx.x;
    int num_blocks = gridDim.x;
    int stage_target = 0;

    for (int l = 0; l < num_layers; ++l) {
        int next_target = stage_target + num_blocks;
        __syncthreads();
        if (tid == 0) {
            __threadfence();
            atomicAdd(barrier_counter, 1);
            atomicAdd(barrier_counter, 1);  // BUG: double arrival -> barrier releases at N/2 CTAs!
            while (atomicAdd(barrier_counter, 0) < next_target) {
            }
            __threadfence();
        }
        __syncthreads();
        stage_target = next_target;
    }
}
