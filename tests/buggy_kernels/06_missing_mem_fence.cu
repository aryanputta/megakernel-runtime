// Buggy Kernel 06: Inter-CTA barrier missing __threadfence() release ordering.
__global__ void buggy_missing_release_fence(float* x, int* barrier_counter) {
    int tid = threadIdx.x;
    int num_blocks = gridDim.x;
    int next_target = num_blocks;

    x[blockIdx.x * blockDim.x + tid] = 42.0f;
    __syncthreads();
    if (tid == 0) {
        // BUG: missing __threadfence() before atomicAdd -> other SMs may read stale x!
        atomicAdd(barrier_counter, 1);
        while (atomicAdd(barrier_counter, 0) < next_target) {
        }
    }
    __syncthreads();
}
