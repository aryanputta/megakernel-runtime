#pragma once

#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

constexpr int MK_BLOCK_SIZE = 256;
constexpr int MK_WARP_SIZE = 32;
constexpr int MK_NUM_WARPS = MK_BLOCK_SIZE / MK_WARP_SIZE;
constexpr int MK_MAX_HEAD_DIM = 256;
constexpr int MK_BARRIERS_PER_LAYER = 7;

struct LayerWeights {
    const float* norm1_w;   // [H]
    const float* wq;        // [H, H]
    const float* wk;        // [kv_dim, H]
    const float* wv;        // [kv_dim, H]
    const float* wo;        // [H, H]
    const float* norm2_w;   // [H]
    const float* w_gate;    // [I, H]
    const float* w_up;      // [I, H]
    const float* w_down;    // [H, I]
};

struct DecodeConfig {
    int hidden_size;        // H
    int intermediate_size;  // I
    int num_heads;          // n_heads
    int num_kv_heads;       // n_kv_heads
    int head_dim;           // H / n_heads
    int max_seq_len;        // KV-cache capacity per layer
    int num_layers;         // L
    float rms_eps;          // e.g. 1e-5f
    float rope_theta;       // e.g. 10000.0f
};

struct MegakernelWorkspace {
    float* x_norm;          // [H]
    float* q;               // [H]
    float* attn_out;        // [H]
    float* ffn_act;         // [I]
    int* barrier_counter;   // [1] monotonic inter-CTA arrival counter
    int* stage_cursors;     // [4] on-device atomic work-queue cursors
};

__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffffu, val, offset);
    }
    return val;
}

__device__ __forceinline__ float warp_reduce_max(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val = fmaxf(val, __shfl_down_sync(0xffffffffu, val, offset));
    }
    return val;
}

// Vectorized float4 dot product computed cooperatively by one warp (32 lanes).
// Automatically falls back to scalar loads if pointers are not 16-byte aligned.
__device__ __forceinline__ float warp_dot_f32(
    const float* __restrict__ a,
    const float* __restrict__ b,
    int n,
    int lane
) {
    float sum = 0.0f;
    if ((((uintptr_t)a | (uintptr_t)b) & 15u) == 0u) {
        int vec_n = n >> 2;
        const float4* a4 = reinterpret_cast<const float4*>(a);
        const float4* b4 = reinterpret_cast<const float4*>(b);
        for (int i = lane; i < vec_n; i += MK_WARP_SIZE) {
            float4 va = a4[i];
            float4 vb = b4[i];
            sum += va.x * vb.x + va.y * vb.y + va.z * vb.z + va.w * vb.w;
        }
        int base = vec_n << 2;
        for (int i = base + lane; i < n; i += MK_WARP_SIZE) {
            sum += a[i] * b[i];
        }
    } else {
        for (int i = lane; i < n; i += MK_WARP_SIZE) {
            sum += a[i] * b[i];
        }
    }
    return warp_reduce_sum(sum);
}

// Monotonic release-acquire inter-CTA grid barrier.
// Works on sm_75 (T4), sm_80 (A100), sm_89 (L4), sm_90 (H100) without requiring
// cudaLaunchCooperativeKernel, provided num_blocks <= resident capacity.
__device__ __forceinline__ void grid_barrier_sync(
    int* barrier_counter,
    int* stage_target,
    int num_blocks
) {
    __syncthreads();
    int next_target = (*stage_target) + num_blocks;
    if (threadIdx.x == 0) {
        __threadfence();
        atomicAdd(barrier_counter, 1);
        while (atomicAdd(barrier_counter, 0) < next_target) {
            // Spin-wait with L2-coherent atomic load until all CTAs arrive
        }
        __threadfence();
    }
    __syncthreads();
    *stage_target = next_target;
}
