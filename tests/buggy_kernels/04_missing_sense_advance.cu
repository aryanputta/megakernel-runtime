// Buggy Kernel 04: Non-monotonic static spin-wait target inside multi-layer loop.
__global__ void buggy_non_monotonic_stage(float* x, int* barrier_counter, int num_layers) {
    int tid = threadIdx.x;

    for (int l = 0; l < num_layers; ++l) {
        x[blockIdx.x * blockDim.x + tid] += 1.0f;
        __syncthreads();
        if (tid == 0) {
            __threadfence();
            atomicAdd(barrier_counter, 1);
            while (atomicAdd(barrier_counter, 0) < gridDim.x) {  // BUG: iteration 2 passes immediately!
            }
            __threadfence();
        }
        __syncthreads();
    }
}
