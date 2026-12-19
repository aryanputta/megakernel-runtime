#include "common.cuh"

// Multi-kernel CUDA baseline: exact same Llama decode math split into
// 11 separate sequential kernel launches per layer (11 * num_layers launches).

__global__ void base_rmsnorm_kernel(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ out,
    int H,
    float eps
) {
    __shared__ float smem[MK_NUM_WARPS];
    int tid = threadIdx.x;
    int warp_id = tid / MK_WARP_SIZE;
    int lane = tid % MK_WARP_SIZE;

    float sq = 0.0f;
    for (int i = tid; i < H; i += MK_BLOCK_SIZE) {
        float v = x[i];
        sq += v * v;
    }
    sq = warp_reduce_sum(sq);
    if (lane == 0) smem[warp_id] = sq;
    __syncthreads();
    if (warp_id == 0) {
        float b = (lane < MK_NUM_WARPS) ? smem[lane] : 0.0f;
        b = warp_reduce_sum(b);
        if (lane == 0) smem[0] = rsqrtf(b / static_cast<float>(H) + eps);
    }
    __syncthreads();
    float inv_rms = smem[0];
    for (int i = tid; i < H; i += MK_BLOCK_SIZE) {
        out[i] = x[i] * inv_rms * w[i];
    }
}

__global__ void base_gemv_kernel(
    const float* __restrict__ W,
    const float* __restrict__ x,
    float* __restrict__ y,
    int rows,
    int cols,
    int add_residual
) {
    int warp_id = threadIdx.x / MK_WARP_SIZE;
    int lane = threadIdx.x % MK_WARP_SIZE;
    int row = blockIdx.x * MK_NUM_WARPS + warp_id;
    if (row < rows) {
        float val = warp_dot_f32(W + static_cast<size_t>(row) * cols, x, cols, lane);
        if (lane == 0) {
            if (add_residual) y[row] += val;
            else y[row] = val;
        }
    }
}

__global__ void base_rope_kernel(
    float* __restrict__ vec,
    int n_heads,
    int head_dim,
    int pos,
    float rope_theta
) {
    int half_dim = head_dim >> 1;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n_heads * half_dim) {
        int h = idx / half_dim;
        int j = idx % half_dim;
        int r0 = h * head_dim + j;
        int r1 = r0 + half_dim;
        float freq = 1.0f / powf(rope_theta, (2.0f * static_cast<float>(j)) / static_cast<float>(head_dim));
        float angle = static_cast<float>(pos) * freq;
        float c = cosf(angle);
        float s = sinf(angle);
        float v0 = vec[r0];
        float v1 = vec[r1];
        vec[r0] = v0 * c - v1 * s;
        vec[r1] = v1 * c + v0 * s;
    }
}

__global__ void base_attention_kernel(
    const float* __restrict__ q,
    const float* __restrict__ layer_k,
    const float* __restrict__ layer_v,
    float* __restrict__ attn_out,
    int n_heads,
    int n_kv_heads,
    int head_dim,
    int seq_len
) {
    int h = blockIdx.x;
    if (h >= n_heads) return;

    int tid = threadIdx.x;
    int warp_id = tid / MK_WARP_SIZE;
    int lane = tid % MK_WARP_SIZE;
    int kv_dim = n_kv_heads * head_dim;
    int kv_h = h / (n_heads / n_kv_heads);
    float inv_sqrt_hd = rsqrtf(static_cast<float>(head_dim));
    const float* q_h = q + h * head_dim;

    __shared__ float smem_m[MK_NUM_WARPS];
    __shared__ float smem_l[MK_NUM_WARPS];
    __shared__ float smem_acc[MK_NUM_WARPS * MK_MAX_HEAD_DIM];

    int elems_per_lane = (head_dim + MK_WARP_SIZE - 1) / MK_WARP_SIZE;
    float m_w = -1e30f;
    float l_w = 0.0f;
    float acc[MK_MAX_HEAD_DIM / MK_WARP_SIZE];
    #pragma unroll
    for (int k = 0; k < MK_MAX_HEAD_DIM / MK_WARP_SIZE; ++k) acc[k] = 0.0f;

    for (int t = warp_id; t < seq_len; t += MK_NUM_WARPS) {
        const float* k_t = layer_k + static_cast<size_t>(t) * kv_dim + kv_h * head_dim;
        const float* v_t = layer_v + static_cast<size_t>(t) * kv_dim + kv_h * head_dim;
        float dot = 0.0f;
        for (int d = lane; d < head_dim; d += MK_WARP_SIZE) dot += q_h[d] * k_t[d];
        dot = warp_reduce_sum(dot);
        float score = __shfl_sync(0xffffffffu, dot, 0) * inv_sqrt_hd;
        float m_new = fmaxf(m_w, score);
        float alpha = (l_w > 0.0f) ? expf(m_w - m_new) : 0.0f;
        float beta = expf(score - m_new);
        l_w = l_w * alpha + beta;
        for (int k = 0; k < elems_per_lane; ++k) {
            int d = lane + k * MK_WARP_SIZE;
            if (d < head_dim) acc[k] = acc[k] * alpha + beta * v_t[d];
        }
        m_w = m_new;
    }

    if (lane == 0) {
        smem_m[warp_id] = m_w;
        smem_l[warp_id] = l_w;
    }
    for (int k = 0; k < elems_per_lane; ++k) {
        int d = lane + k * MK_WARP_SIZE;
        if (d < head_dim) smem_acc[warp_id * head_dim + d] = acc[k];
    }
    __syncthreads();

    if (warp_id == 0) {
        float m_global = -1e30f;
        for (int w = 0; w < MK_NUM_WARPS; ++w) {
            if (smem_l[w] > 0.0f) m_global = fmaxf(m_global, smem_m[w]);
        }
        float l_global = 0.0f;
        for (int w = 0; w < MK_NUM_WARPS; ++w) {
            if (smem_l[w] > 0.0f) l_global += smem_l[w] * expf(smem_m[w] - m_global);
        }
        float inv_l = 1.0f / l_global;
        for (int d = lane; d < head_dim; d += MK_WARP_SIZE) {
            float out_d = 0.0f;
            for (int w = 0; w < MK_NUM_WARPS; ++w) {
                if (smem_l[w] > 0.0f) {
                    out_d += smem_acc[w * head_dim + d] * expf(smem_m[w] - m_global);
                }
            }
            attn_out[h * head_dim + d] = out_d * inv_l;
        }
    }
}

__global__ void base_swiglu_kernel(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float* __restrict__ out,
    int I
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < I) {
        float g = gate[i];
        out[i] = (g / (1.0f + expf(-g))) * up[i];
    }
}

extern "C" {

int mk_launch_baseline(
    float* x,
    const LayerWeights* h_layers,  // Host array of LayerWeights (device pointers inside)
    float* k_cache,
    float* v_cache,
    float* x_norm,
    float* q,
    float* attn_out,
    float* ffn_gate,
    float* ffn_up,
    float* ffn_act,
    int hidden_size,
    int intermediate_size,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    int max_seq_len,
    int num_layers,
    float rms_eps,
    float rope_theta,
    int pos,
    cudaStream_t stream
) {
    int H = hidden_size;
    int I = intermediate_size;
    int kv_dim = num_kv_heads * head_dim;
    int seq_len = pos + 1;
    size_t layer_kv_stride = static_cast<size_t>(max_seq_len) * static_cast<size_t>(kv_dim);

    int h_blocks = (H + MK_NUM_WARPS - 1) / MK_NUM_WARPS;
    int kv_blocks = (kv_dim + MK_NUM_WARPS - 1) / MK_NUM_WARPS;
    int i_blocks = (I + MK_NUM_WARPS - 1) / MK_NUM_WARPS;

    for (int l = 0; l < num_layers; ++l) {
        const LayerWeights& lw = h_layers[l];
        float* layer_k = k_cache + static_cast<size_t>(l) * layer_kv_stride;
        float* layer_v = v_cache + static_cast<size_t>(l) * layer_kv_stride;
        float* k_pos = layer_k + static_cast<size_t>(pos) * kv_dim;
        float* v_pos = layer_v + static_cast<size_t>(pos) * kv_dim;

        // 1. RMSNorm 1
        base_rmsnorm_kernel<<<1, MK_BLOCK_SIZE, 0, stream>>>(x, lw.norm1_w, x_norm, H, rms_eps);
        // 2-4. Q, K, V projections
        base_gemv_kernel<<<h_blocks, MK_BLOCK_SIZE, 0, stream>>>(lw.wq, x_norm, q, H, H, 0);
        base_gemv_kernel<<<kv_blocks, MK_BLOCK_SIZE, 0, stream>>>(lw.wk, x_norm, k_pos, kv_dim, H, 0);
        base_gemv_kernel<<<kv_blocks, MK_BLOCK_SIZE, 0, stream>>>(lw.wv, x_norm, v_pos, kv_dim, H, 0);
        // 5-6. RoPE on Q and K
        int q_rope_blk = ((num_heads * (head_dim >> 1)) + 255) / 256;
        int k_rope_blk = ((num_kv_heads * (head_dim >> 1)) + 255) / 256;
        base_rope_kernel<<<q_rope_blk, 256, 0, stream>>>(q, num_heads, head_dim, pos, rope_theta);
        base_rope_kernel<<<k_rope_blk, 256, 0, stream>>>(k_pos, num_kv_heads, head_dim, pos, rope_theta);
        // 7. Attention
        base_attention_kernel<<<num_heads, MK_BLOCK_SIZE, 0, stream>>>(
            q, layer_k, layer_v, attn_out, num_heads, num_kv_heads, head_dim, seq_len
        );
        // 8. Output proj + residual
        base_gemv_kernel<<<h_blocks, MK_BLOCK_SIZE, 0, stream>>>(lw.wo, attn_out, x, H, H, 1);
        // 9. RMSNorm 2
        base_rmsnorm_kernel<<<1, MK_BLOCK_SIZE, 0, stream>>>(x, lw.norm2_w, x_norm, H, rms_eps);
        // 10-12. Gate, Up, SwiGLU
        base_gemv_kernel<<<i_blocks, MK_BLOCK_SIZE, 0, stream>>>(lw.w_gate, x_norm, ffn_gate, I, H, 0);
        base_gemv_kernel<<<i_blocks, MK_BLOCK_SIZE, 0, stream>>>(lw.w_up, x_norm, ffn_up, I, H, 0);
        base_swiglu_kernel<<<(I + 255) / 256, 256, 0, stream>>>(ffn_gate, ffn_up, ffn_act, I);
        // 13. Down proj + residual
        base_gemv_kernel<<<h_blocks, MK_BLOCK_SIZE, 0, stream>>>(lw.w_down, ffn_act, x, H, I, 1);
    }

    cudaError_t err = cudaGetLastError();
    return (err == cudaSuccess) ? 0 : static_cast<int>(err);
}

}  // extern "C"
