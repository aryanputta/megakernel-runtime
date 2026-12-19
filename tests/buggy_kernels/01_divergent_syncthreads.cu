// Buggy Kernel 01: Thread-divergent __syncthreads() -> CTA deadlock.
__global__ void buggy_divergent_syncthreads(float* x, int n) {
    int tid = threadIdx.x;
    __shared__ float smem[256];
    smem[tid] = x[tid];
    if (tid < 128) {
        smem[tid] *= 2.0f;
        __syncthreads();  // BUG: threads 128..255 never reach this barrier!
    }
    x[tid] = smem[tid];
}
