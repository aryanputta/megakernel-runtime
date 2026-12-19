// Buggy Kernel 05: __syncthreads() inside loop with thread-varying trip count.
__global__ void buggy_loop_divergent_barrier(float* x, int n) {
    int tid = threadIdx.x;
    __shared__ float smem[256];
    smem[tid] = x[tid];
    for (int i = 0; i < tid; ++i) {  // BUG: trip count varies per thread!
        smem[tid] += 1.0f;
        __syncthreads();
    }
    x[tid] = smem[tid];
}
