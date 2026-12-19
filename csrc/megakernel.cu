#include "common.cuh"
#include <stdio.h>

// Persistent Llama-style Transformer Decode Megakernel.
// Fuses all 7 stages across L layers into ONE persistent kernel launch:
//   Stage 0: RMSNorm 1 + work-queue cursor reset
//   Stage 1: Dynamic work-queue QKV projection + fused RoPE + KV-cache append
//   Stage 2: Warp-level online-softmax GQA Attention
//   Stage 3: Dynamic work-queue Output projection + residual add
//   Stage 4: RMSNorm 2
//   Stage 5: Dynamic work-queue fused Gate/Up SwiGLU
//   Stage 6: Dynamic work-queue Down projection + residual add
__global__ void megakernel_decode_kernel(
    float* __restrict__ x,
    const LayerWeights* __restrict__ layers,
    float* __restrict__ k_cache,
    float* __restrict__ v_cache,
    MegakernelWorkspace ws,
    DecodeConfig cfg,
    int pos,
    int init_stage_target
) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int num_blocks = gridDim.x;
    const int warp_id = tid / MK_WARP_SIZE;
    const int lane = tid % MK_WARP_SIZE;

    const int H = cfg.hidden_size;
    const int I = cfg.intermediate_size;
    const int n_heads = cfg.num_heads;
    const int n_kv_heads = cfg.num_kv_heads;
    const int head_dim = cfg.head_dim;
    const int half_dim = head_dim >> 1;
    const int kv_dim = n_kv_heads * head_dim;
    const int kv_group_size = n_heads / n_kv_heads;
    const int seq_len = pos + 1;
    const float inv_sqrt_hd = rsqrtf(static_cast<float>(head_dim));
    const size_t layer_kv_stride = static_cast<size_t>(cfg.max_seq_len) * static_cast<size_t>(kv_dim);

    __shared__ float smem_red[MK_NUM_WARPS];
    __shared__ float smem_m[MK_NUM_WARPS];
    __shared__ float smem_l[MK_NUM_WARPS];
    __shared__ float smem_acc[MK_NUM_WARPS * MK_MAX_HEAD_DIM];
    __shared__ int s_tile;

    int stage_target = init_stage_target;

    for (int layer = 0; layer < cfg.num_layers; ++layer) {
        const LayerWeights lw = layers[layer];
        float* layer_k = k_cache + static_cast<size_t>(layer) * layer_kv_stride;
        float* layer_v = v_cache + static_cast<size_t>(layer) * layer_kv_stride;
        float* k_pos = layer_k + static_cast<size_t>(pos) * static_cast<size_t>(kv_dim);
        float* v_pos = layer_v + static_cast<size_t>(pos) * static_cast<size_t>(kv_dim);

        // =====================================================================
        // Stage 0: RMSNorm 1 (x -> ws.x_norm) + reset on-device work cursors
        // =====================================================================
        {
            float local_sq = 0.0f;
            for (int i = tid; i < H; i += MK_BLOCK_SIZE) {
                float v = x[i];
                local_sq += v * v;
            }
            float w_sq = warp_reduce_sum(local_sq);
            if (lane == 0) smem_red[warp_id] = w_sq;
            __syncthreads();
            if (warp_id == 0) {
                float b_sq = (lane < MK_NUM_WARPS) ? smem_red[lane] : 0.0f;
                b_sq = warp_reduce_sum(b_sq);
                if (lane == 0) {
                    smem_red[0] = rsqrtf(b_sq / static_cast<float>(H) + cfg.rms_eps);
                }
            }
            __syncthreads();
            float inv_rms = smem_red[0];

            for (int i = bid * MK_BLOCK_SIZE + tid; i < H; i += num_blocks * MK_BLOCK_SIZE) {
                ws.x_norm[i] = x[i] * inv_rms * lw.norm1_w[i];
            }
            if (bid == 0 && tid < 4) {
                ws.stage_cursors[tid] = 0;
            }
        }
        grid_barrier_sync(ws.barrier_counter, &stage_target, num_blocks);

        // =====================================================================
        // Stage 1: Fused QKV Projection + RoPE + KV-Cache Append (work queue)
        //   Total tasks:
        //     [0, H/2)                    : Q RoPE pairs (j, j + half_dim)
        //     [H/2, H/2 + kv_dim/2)       : K RoPE pairs (j, j + half_dim) -> k_pos
        //     [H/2 + kv_dim/2, total)     : V rows -> v_pos
        // =====================================================================
        {
            const int q_pairs = H >> 1;
            const int k_pairs = kv_dim >> 1;
            const int total_tasks = q_pairs + k_pairs + kv_dim;
            const int total_tiles = (total_tasks + MK_NUM_WARPS - 1) / MK_NUM_WARPS;

            while (true) {
                if (tid == 0) {
                    s_tile = atomicAdd(&ws.stage_cursors[0], 1);
                }
                __syncthreads();
                int tile = s_tile;
                __syncthreads();
                if (tile >= total_tiles) {
                    break;
                }

                int task = tile * MK_NUM_WARPS + warp_id;
                if (task < q_pairs) {
                    int h = task / half_dim;
                    int j = task % half_dim;
                    int r0 = h * head_dim + j;
                    int r1 = r0 + half_dim;
                    float q0 = warp_dot_f32(lw.wq + static_cast<size_t>(r0) * H, ws.x_norm, H, lane);
                    float q1 = warp_dot_f32(lw.wq + static_cast<size_t>(r1) * H, ws.x_norm, H, lane);
                    if (lane == 0) {
                        float freq = 1.0f / powf(cfg.rope_theta, (2.0f * static_cast<float>(j)) / static_cast<float>(head_dim));
                        float angle = static_cast<float>(pos) * freq;
                        float c = cosf(angle);
                        float s = sinf(angle);
                        ws.q[r0] = q0 * c - q1 * s;
                        ws.q[r1] = q1 * c + q0 * s;
                    }
                } else if (task < q_pairs + k_pairs) {
                    int kt = task - q_pairs;
                    int h = kt / half_dim;
                    int j = kt % half_dim;
                    int r0 = h * head_dim + j;
                    int r1 = r0 + half_dim;
                    float k0 = warp_dot_f32(lw.wk + static_cast<size_t>(r0) * H, ws.x_norm, H, lane);
                    float k1 = warp_dot_f32(lw.wk + static_cast<size_t>(r1) * H, ws.x_norm, H, lane);
                    if (lane == 0) {
                        float freq = 1.0f / powf(cfg.rope_theta, (2.0f * static_cast<float>(j)) / static_cast<float>(head_dim));
                        float angle = static_cast<float>(pos) * freq;
                        float c = cosf(angle);
                        float s = sinf(angle);
                        k_pos[r0] = k0 * c - k1 * s;
                        k_pos[r1] = k1 * c + k0 * s;
                    }
                } else if (task < total_tasks) {
                    int vr = task - q_pairs - k_pairs;
                    float v_val = warp_dot_f32(lw.wv + static_cast<size_t>(vr) * H, ws.x_norm, H, lane);
                    if (lane == 0) {
                        v_pos[vr] = v_val;
                    }
                }
            }
        }
        grid_barrier_sync(ws.barrier_counter, &stage_target, num_blocks);

        // =====================================================================
        // Stage 2: Warp-level Online-Softmax GQA Attention (ws.q, K, V -> ws.attn_out)
        // =====================================================================
        {
            const int elems_per_lane = (head_dim + MK_WARP_SIZE - 1) / MK_WARP_SIZE;
            for (int h = bid; h < n_heads; h += num_blocks) {
                const int kv_h = h / kv_group_size;
                const float* q_h = ws.q + h * head_dim;

                float m_w = -1e30f;
                float l_w = 0.0f;
                float acc[MK_MAX_HEAD_DIM / MK_WARP_SIZE];
                #pragma unroll
                for (int k = 0; k < MK_MAX_HEAD_DIM / MK_WARP_SIZE; ++k) {
                    acc[k] = 0.0f;
                }

                for (int t = warp_id; t < seq_len; t += MK_NUM_WARPS) {
                    const float* k_t = layer_k + static_cast<size_t>(t) * kv_dim + kv_h * head_dim;
                    const float* v_t = layer_v + static_cast<size_t>(t) * kv_dim + kv_h * head_dim;

                    float dot = 0.0f;
                    for (int d = lane; d < head_dim; d += MK_WARP_SIZE) {
                        dot += q_h[d] * k_t[d];
                    }
                    dot = warp_reduce_sum(dot);
                    float score = __shfl_sync(0xffffffffu, dot, 0) * inv_sqrt_hd;

                    float m_new = fmaxf(m_w, score);
                    float alpha = (l_w > 0.0f) ? expf(m_w - m_new) : 0.0f;
                    float beta = expf(score - m_new);
                    l_w = l_w * alpha + beta;

                    for (int k = 0; k < elems_per_lane; ++k) {
                        int d = lane + k * MK_WARP_SIZE;
                        if (d < head_dim) {
                            acc[k] = acc[k] * alpha + beta * v_t[d];
                        }
                    }
                    m_w = m_new;
                }

                if (lane == 0) {
                    smem_m[warp_id] = m_w;
                    smem_l[warp_id] = l_w;
                }
                for (int k = 0; k < elems_per_lane; ++k) {
                    int d = lane + k * MK_WARP_SIZE;
                    if (d < head_dim) {
                        smem_acc[warp_id * head_dim + d] = acc[k];
                    }
                }
                __syncthreads();

                if (warp_id == 0) {
                    float m_global = -1e30f;
                    for (int w = 0; w < MK_NUM_WARPS; ++w) {
                        if (smem_l[w] > 0.0f) {
                            m_global = fmaxf(m_global, smem_m[w]);
                        }
                    }
                    float l_global = 0.0f;
                    for (int w = 0; w < MK_NUM_WARPS; ++w) {
                        if (smem_l[w] > 0.0f) {
                            l_global += smem_l[w] * expf(smem_m[w] - m_global);
                        }
                    }
                    float inv_l = 1.0f / l_global;
                    for (int d = lane; d < head_dim; d += MK_WARP_SIZE) {
                        float out_d = 0.0f;
                        for (int w = 0; w < MK_NUM_WARPS; ++w) {
                            if (smem_l[w] > 0.0f) {
                                out_d += smem_acc[w * head_dim + d] * expf(smem_m[w] - m_global);
                            }
                        }
                        ws.attn_out[h * head_dim + d] = out_d * inv_l;
                    }
                }
                __syncthreads();
            }
        }
        grid_barrier_sync(ws.barrier_counter, &stage_target, num_blocks);

        // =====================================================================
        // Stage 3: Output Projection + Residual Add (x += Wo @ ws.attn_out)
        // =====================================================================
        {
            const int total_tiles = (H + MK_NUM_WARPS - 1) / MK_NUM_WARPS;
            while (true) {
                if (tid == 0) {
                    s_tile = atomicAdd(&ws.stage_cursors[1], 1);
                }
                __syncthreads();
                int tile = s_tile;
                __syncthreads();
                if (tile >= total_tiles) {
                    break;
                }

                int row = tile * MK_NUM_WARPS + warp_id;
                if (row < H) {
                    float val = warp_dot_f32(lw.wo + static_cast<size_t>(row) * H, ws.attn_out, H, lane);
                    if (lane == 0) {
                        x[row] += val;
                    }
                }
            }
        }
        grid_barrier_sync(ws.barrier_counter, &stage_target, num_blocks);

        // =====================================================================
        // Stage 4: RMSNorm 2 (x -> ws.x_norm)
        // =====================================================================
        {
            float local_sq = 0.0f;
            for (int i = tid; i < H; i += MK_BLOCK_SIZE) {
                float v = x[i];
                local_sq += v * v;
            }
            float w_sq = warp_reduce_sum(local_sq);
            if (lane == 0) smem_red[warp_id] = w_sq;
            __syncthreads();
            if (warp_id == 0) {
                float b_sq = (lane < MK_NUM_WARPS) ? smem_red[lane] : 0.0f;
                b_sq = warp_reduce_sum(b_sq);
                if (lane == 0) {
                    smem_red[0] = rsqrtf(b_sq / static_cast<float>(H) + cfg.rms_eps);
                }
            }
            __syncthreads();
            float inv_rms = smem_red[0];

            for (int i = bid * MK_BLOCK_SIZE + tid; i < H; i += num_blocks * MK_BLOCK_SIZE) {
                ws.x_norm[i] = x[i] * inv_rms * lw.norm2_w[i];
            }
        }
        grid_barrier_sync(ws.barrier_counter, &stage_target, num_blocks);

        // =====================================================================
        // Stage 5: Fused Gate + Up Projection + SwiGLU (ws.x_norm -> ws.ffn_act)
        // =====================================================================
        {
            const int total_tiles = (I + MK_NUM_WARPS - 1) / MK_NUM_WARPS;
            while (true) {
                if (tid == 0) {
                    s_tile = atomicAdd(&ws.stage_cursors[2], 1);
                }
                __syncthreads();
                int tile = s_tile;
                __syncthreads();
                if (tile >= total_tiles) {
                    break;
                }

                int row = tile * MK_NUM_WARPS + warp_id;
                if (row < I) {
                    float g = warp_dot_f32(lw.w_gate + static_cast<size_t>(row) * H, ws.x_norm, H, lane);
                    float u = warp_dot_f32(lw.w_up + static_cast<size_t>(row) * H, ws.x_norm, H, lane);
                    if (lane == 0) {
                        float silu_g = g / (1.0f + expf(-g));
                        ws.ffn_act[row] = silu_g * u;
                    }
                }
            }
        }
        grid_barrier_sync(ws.barrier_counter, &stage_target, num_blocks);

        // =====================================================================
        // Stage 6: Down Projection + Residual Add (x += W_down @ ws.ffn_act)
        // =====================================================================
        {
            const int total_tiles = (H + MK_NUM_WARPS - 1) / MK_NUM_WARPS;
            while (true) {
                if (tid == 0) {
                    s_tile = atomicAdd(&ws.stage_cursors[3], 1);
                }
                __syncthreads();
                int tile = s_tile;
                __syncthreads();
                if (tile >= total_tiles) {
                    break;
                }

                int row = tile * MK_NUM_WARPS + warp_id;
                if (row < H) {
                    float val = warp_dot_f32(lw.w_down + static_cast<size_t>(row) * I, ws.ffn_act, I, lane);
                    if (lane == 0) {
                        x[row] += val;
                    }
                }
            }
        }
        grid_barrier_sync(ws.barrier_counter, &stage_target, num_blocks);
    }
}

extern "C" {

// Query maximum safe persistent grid size for the active CUDA device.
int mk_get_persistent_grid_size(int requested_blocks) {
    int device = 0;
    cudaError_t err = cudaGetDevice(&device);
    if (err != cudaSuccess) return -1;

    int sm_count = 0;
    cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, device);

    int max_active_per_sm = 0;
    err = cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &max_active_per_sm,
        megakernel_decode_kernel,
        MK_BLOCK_SIZE,
        0
    );
    if (err != cudaSuccess || max_active_per_sm <= 0) return -1;

    int max_resident = sm_count * max_active_per_sm;
    if (requested_blocks <= 0) {
        return sm_count;
    }
    return (requested_blocks < max_resident) ? requested_blocks : max_resident;
}

// Launch the persistent megakernel for all num_layers in a single CUDA launch.
// Caller maintains monotonic *host_stage_target (initialized to 0 when barrier_counter == 0).
int mk_launch_persistent(
    float* x,
    const LayerWeights* layers,
    float* k_cache,
    float* v_cache,
    float* x_norm,
    float* q,
    float* attn_out,
    float* ffn_act,
    int* barrier_counter,
    int* stage_cursors,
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
    int num_blocks,
    int* host_stage_target,
    cudaStream_t stream
) {
    int safe_blocks = mk_get_persistent_grid_size(num_blocks);
    if (safe_blocks <= 0) return -1;

    // Prevent int32 overflow on very long benchmark runs
    int delta = MK_BARRIERS_PER_LAYER * num_layers * safe_blocks;
    if (*host_stage_target > 1000000000 - delta) {
        cudaMemsetAsync(barrier_counter, 0, sizeof(int), stream);
        *host_stage_target = 0;
    }

    MegakernelWorkspace ws;
    ws.x_norm = x_norm;
    ws.q = q;
    ws.attn_out = attn_out;
    ws.ffn_act = ffn_act;
    ws.barrier_counter = barrier_counter;
    ws.stage_cursors = stage_cursors;

    DecodeConfig cfg;
    cfg.hidden_size = hidden_size;
    cfg.intermediate_size = intermediate_size;
    cfg.num_heads = num_heads;
    cfg.num_kv_heads = num_kv_heads;
    cfg.head_dim = head_dim;
    cfg.max_seq_len = max_seq_len;
    cfg.num_layers = num_layers;
    cfg.rms_eps = rms_eps;
    cfg.rope_theta = rope_theta;

    int init_target = *host_stage_target;
    megakernel_decode_kernel<<<safe_blocks, MK_BLOCK_SIZE, 0, stream>>>(
        x, layers, k_cache, v_cache, ws, cfg, pos, init_target
    );
    *host_stage_target = init_target + delta;

    cudaError_t err = cudaGetLastError();
    return (err == cudaSuccess) ? 0 : static_cast<int>(err);
}


void* mk_upload_layer_weights(const LayerWeights* h_layers, int num_layers) {
    LayerWeights* d_layers = nullptr;
    size_t bytes = static_cast<size_t>(num_layers) * sizeof(LayerWeights);
    if (cudaMalloc(&d_layers, bytes) != cudaSuccess) return nullptr;
    if (cudaMemcpy(d_layers, h_layers, bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
        cudaFree(d_layers);
        return nullptr;
    }
    return static_cast<void*>(d_layers);
}

void mk_free_device(void* ptr) {
    if (ptr != nullptr) {
        cudaFree(ptr);
    }
}

}  // extern "C"
