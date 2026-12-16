#pragma once
#include "common.cuh"

namespace {

// -----------------------------------------------------------------------------
// 1. Single-pass Wave32 INT8 GEMV (with optional silu(val * inv_c) on rows < silu_m)
// -----------------------------------------------------------------------------
template <int WARPS, int ROWS_PER_WAVE, bool USE_LDS_X, bool SILU_HEAD>
__global__ void int8_row_gemv_t1_kernel(
    const uint16_t* __restrict__ x_bf16,
    const int8_t* __restrict__ w_i8,
    const __half* __restrict__ scale,
    uint16_t* __restrict__ y_bf16,
    int M, int N, int silu_m, float inv_c
) {
    extern __shared__ float s_x[];
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int row0 = (blockIdx.x * WARPS + wid) * ROWS_PER_WAVE;

    if constexpr (USE_LDS_X) {
        for (int i = tid; i < N; i += WARPS * 32) {
            s_x[i] = bf16_to_f32(x_bf16[i]);
        }
        __syncthreads();
    }

    if (row0 >= M) return;

    if (N >= 512) {
        float acc[ROWS_PER_WAVE];
        #pragma unroll
        for (int r = 0; r < ROWS_PER_WAVE; ++r) acc[r] = 0.0f;

        for (int col = lane * 16; col < N; col += 512) {
            int4 wv[ROWS_PER_WAVE];
            #pragma unroll
            for (int r = 0; r < ROWS_PER_WAVE; ++r) {
                int row = row0 + r;
                if (row < M) {
                    wv[r] = load_nt_i4(w_i8 + static_cast<int64_t>(row) * N + col);
                }
            }
            alignas(16) float x_loc[16];
            const float* xp;
            if constexpr (USE_LDS_X) {
                xp = s_x + col;
            } else {
                const uint4 xv0 = *reinterpret_cast<const uint4*>(x_bf16 + col);
                const uint4 xv1 = *reinterpret_cast<const uint4*>(x_bf16 + col + 8);
                x_loc[0]  = bf16_to_f32(xv0.x & 0xFFFFu); x_loc[1]  = bf16_to_f32(xv0.x >> 16);
                x_loc[2]  = bf16_to_f32(xv0.y & 0xFFFFu); x_loc[3]  = bf16_to_f32(xv0.y >> 16);
                x_loc[4]  = bf16_to_f32(xv0.z & 0xFFFFu); x_loc[5]  = bf16_to_f32(xv0.z >> 16);
                x_loc[6]  = bf16_to_f32(xv0.w & 0xFFFFu); x_loc[7]  = bf16_to_f32(xv0.w >> 16);
                x_loc[8]  = bf16_to_f32(xv1.x & 0xFFFFu); x_loc[9]  = bf16_to_f32(xv1.x >> 16);
                x_loc[10] = bf16_to_f32(xv1.y & 0xFFFFu); x_loc[11] = bf16_to_f32(xv1.y >> 16);
                x_loc[12] = bf16_to_f32(xv1.z & 0xFFFFu); x_loc[13] = bf16_to_f32(xv1.z >> 16);
                x_loc[14] = bf16_to_f32(xv1.w & 0xFFFFu); x_loc[15] = bf16_to_f32(xv1.w >> 16);
                xp = x_loc;
            }
            #pragma unroll
            for (int r = 0; r < ROWS_PER_WAVE; ++r) {
                if (row0 + r < M) {
                    acc[r] += dot16_i8_f32(wv[r], xp);
                }
            }
        }
        #pragma unroll
        for (int r = 0; r < ROWS_PER_WAVE; ++r) {
            int row = row0 + r;
            if (row < M) {
                float s = wave32_sum(acc[r]);
                if (lane == 0) {
                    float val = s * __half2float(scale[row]);
                    if constexpr (SILU_HEAD) {
                        if (row < silu_m) {
                            float z = val * inv_c;
                            val = z / (1.0f + __expf(-z));
                        }
                    }
                    y_bf16[row] = f32_to_bf16(val);
                }
            }
        }
    } else {
        // N == 256 (or < 512, divisible by 8): 8 weights per lane -> full wave32 utilization
        float acc[ROWS_PER_WAVE];
        #pragma unroll
        for (int r = 0; r < ROWS_PER_WAVE; ++r) acc[r] = 0.0f;

        for (int col = lane * 8; col < N; col += 256) {
            const float* xp = s_x + col;
            #pragma unroll
            for (int r = 0; r < ROWS_PER_WAVE; ++r) {
                int row = row0 + r;
                if (row < M) {
                    int2 wv = load_nt_i2(w_i8 + static_cast<int64_t>(row) * N + col);
                    acc[r] += dot8_i8_f32(wv, xp);
                }
            }
        }
        #pragma unroll
        for (int r = 0; r < ROWS_PER_WAVE; ++r) {
            int row = row0 + r;
            if (row < M) {
                float s = wave32_sum(acc[r]);
                if (lane == 0) {
                    float val = s * __half2float(scale[row]);
                    if constexpr (SILU_HEAD) {
                        if (row < silu_m) {
                            float z = val * inv_c;
                            val = z / (1.0f + __expf(-z));
                        }
                    }
                    y_bf16[row] = f32_to_bf16(val);
                }
            }
        }
    }
}

// Split-K=2 Wave32 INT8 GEMV for shallow-M / wide-N (e.g. HC down [260x8192]):
// 2 waves cooperate on each row via 2-float LDS reduction -> 2x CU occupancy!
template <int ROWS_PER_BLK, bool SILU_HEAD>
__global__ void int8_row_gemv_sk2_t1_kernel(
    const uint16_t* __restrict__ x_bf16,
    const int8_t* __restrict__ w_i8,
    const __half* __restrict__ scale,
    uint16_t* __restrict__ y_bf16,
    int M, int N, int silu_m, float inv_c
) {
    __shared__ float s_part[ROWS_PER_BLK * 2];
    const int tid = threadIdx.x;
    const int wid = tid >> 5;       // 0 .. 2*ROWS_PER_BLK - 1
    const int lane = tid & 31;
    const int r_loc = wid >> 1;     // 0 .. ROWS_PER_BLK - 1
    const int sk = wid & 1;         // 0 or 1
    const int row = blockIdx.x * ROWS_PER_BLK + r_loc;
    if (row >= M) return;

    const int half_n = N >> 1;
    const int col_start = sk * half_n + lane * 16;
    const int col_end = (sk + 1) * half_n;

    float acc = 0.0f;
    for (int col = col_start; col < col_end; col += 512) {
        const uint4 xv0 = *reinterpret_cast<const uint4*>(x_bf16 + col);
        const uint4 xv1 = *reinterpret_cast<const uint4*>(x_bf16 + col + 8);
        float x_loc[16];
        x_loc[0]  = bf16_to_f32(xv0.x & 0xFFFFu); x_loc[1]  = bf16_to_f32(xv0.x >> 16);
        x_loc[2]  = bf16_to_f32(xv0.y & 0xFFFFu); x_loc[3]  = bf16_to_f32(xv0.y >> 16);
        x_loc[4]  = bf16_to_f32(xv0.z & 0xFFFFu); x_loc[5]  = bf16_to_f32(xv0.z >> 16);
        x_loc[6]  = bf16_to_f32(xv0.w & 0xFFFFu); x_loc[7]  = bf16_to_f32(xv0.w >> 16);
        x_loc[8]  = bf16_to_f32(xv1.x & 0xFFFFu); x_loc[9]  = bf16_to_f32(xv1.x >> 16);
        x_loc[10] = bf16_to_f32(xv1.y & 0xFFFFu); x_loc[11] = bf16_to_f32(xv1.y >> 16);
        x_loc[12] = bf16_to_f32(xv1.z & 0xFFFFu); x_loc[13] = bf16_to_f32(xv1.z >> 16);
        x_loc[14] = bf16_to_f32(xv1.w & 0xFFFFu); x_loc[15] = bf16_to_f32(xv1.w >> 16);
        int4 wv = load_nt_i4(w_i8 + static_cast<int64_t>(row) * N + col);
        acc += dot16_i8_f32(wv, x_loc);
    }
    float s = wave32_sum(acc);
    if (lane == 0) {
        s_part[r_loc * 2 + sk] = s;
    }
    __syncthreads();
    if (sk == 0 && lane == 0) {
        float val = (s_part[r_loc * 2] + s_part[r_loc * 2 + 1]) * __half2float(scale[row]);
        if constexpr (SILU_HEAD) {
            if (row < silu_m) {
                float z = val * inv_c;
                val = z / (1.0f + __expf(-z));
            }
        }
        y_bf16[row] = f32_to_bf16(val);
    }
}

// -----------------------------------------------------------------------------
// 2. Single-pass Wave32 INT8 GEMV + SwiGLU (shared expert gate+up fused)
// -----------------------------------------------------------------------------
template <int WARPS, int ROWS_PER_WAVE>
__global__ void int8_row_gemv_swiglu_t1_kernel(
    const uint16_t* __restrict__ x_bf16,
    const int8_t* __restrict__ w_i8,
    const __half* __restrict__ scale,
    uint16_t* __restrict__ y_bf16,
    int inter, int N
) {
    extern __shared__ float s_x[];
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int row0 = (blockIdx.x * WARPS + wid) * ROWS_PER_WAVE;

    for (int i = tid; i < N; i += WARPS * 32) {
        s_x[i] = bf16_to_f32(x_bf16[i]);
    }
    __syncthreads();

    if (row0 >= inter) return;

    float g_acc[ROWS_PER_WAVE];
    float u_acc[ROWS_PER_WAVE];
    #pragma unroll
    for (int r = 0; r < ROWS_PER_WAVE; ++r) {
        g_acc[r] = 0.0f;
        u_acc[r] = 0.0f;
    }

    for (int col = lane * 16; col < N; col += 512) {
        const float* xp = s_x + col;
        #pragma unroll
        for (int r = 0; r < ROWS_PER_WAVE; ++r) {
            int row = row0 + r;
            if (row < inter) {
                g_acc[r] += dot16_i8_f32(load_nt_i4(w_i8 + static_cast<int64_t>(row) * N + col), xp);
                u_acc[r] += dot16_i8_f32(load_nt_i4(w_i8 + static_cast<int64_t>(row + inter) * N + col), xp);
            }
        }
    }

    #pragma unroll
    for (int r = 0; r < ROWS_PER_WAVE; ++r) {
        int row = row0 + r;
        if (row < inter) {
            float gv = wave32_sum(g_acc[r]);
            float uv = wave32_sum(u_acc[r]);
            if (lane == 0) {
                float g = gv * __half2float(scale[row]);
                float u = uv * __half2float(scale[row + inter]);
                float out = (g / (1.0f + __expf(-g))) * u;
                y_bf16[row] = f32_to_bf16(out);
            }
        }
    }
}

// Full-row cooperative Wave32 INT8 GEMV: WPB waves sweep WPB*512 bytes/step contiguously
// with batched NT loads and direct L0 activation reads (zero s_x LDS staging).
template <int RPB, int WPB, bool SILU_HEAD>
__global__ void int8_row_gemv_fullrow_t1_kernel(
    const uint16_t* __restrict__ x_bf16,
    const int8_t* __restrict__ w_i8,
    const __half* __restrict__ scale,
    uint16_t* __restrict__ y_bf16,
    int M, int N, int silu_m, float inv_c
) {
    __shared__ float s_w[RPB][WPB];
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int row0 = blockIdx.x * RPB;
    if (row0 >= M) return;

    float acc[RPB];
    #pragma unroll
    for (int r = 0; r < RPB; ++r) acc[r] = 0.0f;

    for (int col = tid * 16; col < N; col += WPB * 512) {
        int4 wv[RPB];
        #pragma unroll
        for (int r = 0; r < RPB; ++r) {
            int row = row0 + r;
            if (row < M) {
                wv[r] = load_nt_i4(w_i8 + static_cast<int64_t>(row) * N + col);
            }
        }
        const uint4 xv0 = *reinterpret_cast<const uint4*>(x_bf16 + col);
        const uint4 xv1 = *reinterpret_cast<const uint4*>(x_bf16 + col + 8);
        alignas(16) float x_loc[16];
        x_loc[0]  = bf16_to_f32(xv0.x & 0xFFFFu); x_loc[1]  = bf16_to_f32(xv0.x >> 16);
        x_loc[2]  = bf16_to_f32(xv0.y & 0xFFFFu); x_loc[3]  = bf16_to_f32(xv0.y >> 16);
        x_loc[4]  = bf16_to_f32(xv0.z & 0xFFFFu); x_loc[5]  = bf16_to_f32(xv0.z >> 16);
        x_loc[6]  = bf16_to_f32(xv0.w & 0xFFFFu); x_loc[7]  = bf16_to_f32(xv0.w >> 16);
        x_loc[8]  = bf16_to_f32(xv1.x & 0xFFFFu); x_loc[9]  = bf16_to_f32(xv1.x >> 16);
        x_loc[10] = bf16_to_f32(xv1.y & 0xFFFFu); x_loc[11] = bf16_to_f32(xv1.y >> 16);
        x_loc[12] = bf16_to_f32(xv1.z & 0xFFFFu); x_loc[13] = bf16_to_f32(xv1.z >> 16);
        x_loc[14] = bf16_to_f32(xv1.w & 0xFFFFu); x_loc[15] = bf16_to_f32(xv1.w >> 16);
        #pragma unroll
        for (int r = 0; r < RPB; ++r) {
            if (row0 + r < M) {
                acc[r] += dot16_i8_f32(wv[r], x_loc);
            }
        }
    }

    #pragma unroll
    for (int r = 0; r < RPB; ++r) {
        float s = wave32_sum(acc[r]);
        if (lane == 0) s_w[r][wid] = s;
    }
    __syncthreads();
    if (tid < RPB) {
        int row = row0 + tid;
        if (row < M) {
            float tot = 0.0f;
            #pragma unroll
            for (int w = 0; w < WPB; ++w) tot += s_w[tid][w];
            float val = tot * __half2float(scale[row]);
            if constexpr (SILU_HEAD) {
                if (row < silu_m) {
                    float z = val * inv_c;
                    val = z / (1.0f + __expf(-z));
                }
            }
            y_bf16[row] = f32_to_bf16(val);
        }
    }
}

template <int RPB, int WPB, bool SILU_HEAD, int T_ACT>
__global__ void int8_row_gemm_fullrow_tk_kernel(
    const uint16_t* __restrict__ x_bf16,
    const int8_t* __restrict__ w_i8,
    const __half* __restrict__ scale,
    uint16_t* __restrict__ y_bf16,
    int M, int N, int silu_m, float inv_c
) {
    __shared__ float s_w[RPB][T_ACT][WPB];
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int row0 = blockIdx.x * RPB;
    if (row0 >= M) return;

    float acc[RPB][T_ACT];
    #pragma unroll
    for (int r = 0; r < RPB; ++r) {
        #pragma unroll
        for (int t = 0; t < T_ACT; ++t) acc[r][t] = 0.0f;
    }

    for (int col = tid * 16; col < N; col += WPB * 512) {
        int4 wv[RPB];
        #pragma unroll
        for (int r = 0; r < RPB; ++r) {
            int row = row0 + r;
            if (row < M) {
                wv[r] = load_nt_i4(w_i8 + static_cast<int64_t>(row) * N + col);
            }
        }
        #pragma unroll
        for (int t = 0; t < T_ACT; ++t) {
            const uint4 xv0 = *reinterpret_cast<const uint4*>(x_bf16 + static_cast<int64_t>(t) * N + col);
            const uint4 xv1 = *reinterpret_cast<const uint4*>(x_bf16 + static_cast<int64_t>(t) * N + col + 8);
            alignas(16) float x_loc[16];
            x_loc[0]  = bf16_to_f32(xv0.x & 0xFFFFu); x_loc[1]  = bf16_to_f32(xv0.x >> 16);
            x_loc[2]  = bf16_to_f32(xv0.y & 0xFFFFu); x_loc[3]  = bf16_to_f32(xv0.y >> 16);
            x_loc[4]  = bf16_to_f32(xv0.z & 0xFFFFu); x_loc[5]  = bf16_to_f32(xv0.z >> 16);
            x_loc[6]  = bf16_to_f32(xv0.w & 0xFFFFu); x_loc[7]  = bf16_to_f32(xv0.w >> 16);
            x_loc[8]  = bf16_to_f32(xv1.x & 0xFFFFu); x_loc[9]  = bf16_to_f32(xv1.x >> 16);
            x_loc[10] = bf16_to_f32(xv1.y & 0xFFFFu); x_loc[11] = bf16_to_f32(xv1.y >> 16);
            x_loc[12] = bf16_to_f32(xv1.z & 0xFFFFu); x_loc[13] = bf16_to_f32(xv1.z >> 16);
            x_loc[14] = bf16_to_f32(xv1.w & 0xFFFFu); x_loc[15] = bf16_to_f32(xv1.w >> 16);
            #pragma unroll
            for (int r = 0; r < RPB; ++r) {
                if (row0 + r < M) acc[r][t] += dot16_i8_f32(wv[r], x_loc);
            }
        }
    }

    #pragma unroll
    for (int r = 0; r < RPB; ++r) {
        #pragma unroll
        for (int t = 0; t < T_ACT; ++t) {
            float s = wave32_sum(acc[r][t]);
            if (lane == 0) s_w[r][t][wid] = s;
        }
    }
    __syncthreads();
    if (tid < RPB * T_ACT) {
        int r = tid / T_ACT;
        int t = tid % T_ACT;
        int row = row0 + r;
        if (row < M) {
            float tot = 0.0f;
            #pragma unroll
            for (int w = 0; w < WPB; ++w) tot += s_w[r][t][w];
            float val = tot * __half2float(scale[row]);
            if constexpr (SILU_HEAD) {
                if (row < silu_m) {
                    float z = val * inv_c;
                    val = z / (1.0f + __expf(-z));
                }
            }
            y_bf16[static_cast<int64_t>(t) * M + row] = f32_to_bf16(val);
        }
    }
}

template <int WARPS, int RPW, bool SILU_HEAD, int T_ACT>
__global__ void int8_row_gemm_smalln_tk_kernel(
    const uint16_t* __restrict__ x_bf16,
    const int8_t* __restrict__ w_i8,
    const __half* __restrict__ scale,
    uint16_t* __restrict__ y_bf16,
    int M, int N, int silu_m, float inv_c
) {
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int row0 = (blockIdx.x * WARPS + wid) * RPW;
    if (row0 >= M) return;

    float acc[RPW][T_ACT];
    #pragma unroll
    for (int r = 0; r < RPW; ++r) {
        #pragma unroll
        for (int t = 0; t < T_ACT; ++t) acc[r][t] = 0.0f;
    }

    if (N >= 512) {
        for (int col = lane * 16; col < N; col += 512) {
            int4 wv[RPW];
            #pragma unroll
            for (int r = 0; r < RPW; ++r) {
                int row = row0 + r;
                if (row < M) wv[r] = load_nt_i4(w_i8 + static_cast<int64_t>(row) * N + col);
            }
            #pragma unroll
            for (int t = 0; t < T_ACT; ++t) {
                const uint4 xv0 = *reinterpret_cast<const uint4*>(x_bf16 + static_cast<int64_t>(t) * N + col);
                const uint4 xv1 = *reinterpret_cast<const uint4*>(x_bf16 + static_cast<int64_t>(t) * N + col + 8);
                alignas(16) float x_loc[16];
                x_loc[0]  = bf16_to_f32(xv0.x & 0xFFFFu); x_loc[1]  = bf16_to_f32(xv0.x >> 16);
                x_loc[2]  = bf16_to_f32(xv0.y & 0xFFFFu); x_loc[3]  = bf16_to_f32(xv0.y >> 16);
                x_loc[4]  = bf16_to_f32(xv0.z & 0xFFFFu); x_loc[5]  = bf16_to_f32(xv0.z >> 16);
                x_loc[6]  = bf16_to_f32(xv0.w & 0xFFFFu); x_loc[7]  = bf16_to_f32(xv0.w >> 16);
                x_loc[8]  = bf16_to_f32(xv1.x & 0xFFFFu); x_loc[9]  = bf16_to_f32(xv1.x >> 16);
                x_loc[10] = bf16_to_f32(xv1.y & 0xFFFFu); x_loc[11] = bf16_to_f32(xv1.y >> 16);
                x_loc[12] = bf16_to_f32(xv1.z & 0xFFFFu); x_loc[13] = bf16_to_f32(xv1.z >> 16);
                x_loc[14] = bf16_to_f32(xv1.w & 0xFFFFu); x_loc[15] = bf16_to_f32(xv1.w >> 16);
                #pragma unroll
                for (int r = 0; r < RPW; ++r) {
                    if (row0 + r < M) acc[r][t] += dot16_i8_f32(wv[r], x_loc);
                }
            }
        }
    } else {
        for (int col = lane * 8; col < N; col += 256) {
            int2 wv[RPW];
            #pragma unroll
            for (int r = 0; r < RPW; ++r) {
                int row = row0 + r;
                if (row < M) wv[r] = load_nt_i2(w_i8 + static_cast<int64_t>(row) * N + col);
            }
            #pragma unroll
            for (int t = 0; t < T_ACT; ++t) {
                const uint4 xv = *reinterpret_cast<const uint4*>(x_bf16 + static_cast<int64_t>(t) * N + col);
                alignas(16) float x_loc[8];
                x_loc[0] = bf16_to_f32(xv.x & 0xFFFFu); x_loc[1] = bf16_to_f32(xv.x >> 16);
                x_loc[2] = bf16_to_f32(xv.y & 0xFFFFu); x_loc[3] = bf16_to_f32(xv.y >> 16);
                x_loc[4] = bf16_to_f32(xv.z & 0xFFFFu); x_loc[5] = bf16_to_f32(xv.z >> 16);
                x_loc[6] = bf16_to_f32(xv.w & 0xFFFFu); x_loc[7] = bf16_to_f32(xv.w >> 16);
                #pragma unroll
                for (int r = 0; r < RPW; ++r) {
                    if (row0 + r < M) acc[r][t] += dot8_i8_f32(wv[r], x_loc);
                }
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < RPW; ++r) {
        int row = row0 + r;
        if (row < M) {
            float sc_r = __half2float(scale[row]);
            #pragma unroll
            for (int t = 0; t < T_ACT; ++t) {
                float s = wave32_sum(acc[r][t]);
                if (lane == 0) {
                    float val = s * sc_r;
                    if constexpr (SILU_HEAD) {
                        if (row < silu_m) {
                            float z = val * inv_c;
                            val = z / (1.0f + __expf(-z));
                        }
                    }
                    y_bf16[static_cast<int64_t>(t) * M + row] = f32_to_bf16(val);
                }
            }
        }
    }
}

template <int T_ACT>
__global__ void int8_row_gemm_swiglu_fullrow_tk_kernel(
    const uint16_t* __restrict__ x_bf16,
    const int8_t* __restrict__ w_i8,
    const __half* __restrict__ scale,
    uint16_t* __restrict__ y_bf16,
    int inter, int N
) {
    __shared__ float s_g[T_ACT][4];
    __shared__ float s_u[T_ACT][4];
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int row = blockIdx.x;
    if (row >= inter) return;

    float ga[T_ACT], ua[T_ACT];
    #pragma unroll
    for (int t = 0; t < T_ACT; ++t) { ga[t] = 0.0f; ua[t] = 0.0f; }

    for (int col = tid * 16; col < N; col += 2048) {
        int4 wg = load_nt_i4(w_i8 + static_cast<int64_t>(row) * N + col);
        int4 wu = load_nt_i4(w_i8 + static_cast<int64_t>(row + inter) * N + col);
        #pragma unroll
        for (int t = 0; t < T_ACT; ++t) {
            const uint4 xv0 = *reinterpret_cast<const uint4*>(x_bf16 + static_cast<int64_t>(t) * N + col);
            const uint4 xv1 = *reinterpret_cast<const uint4*>(x_bf16 + static_cast<int64_t>(t) * N + col + 8);
            alignas(16) float x_loc[16];
            x_loc[0]  = bf16_to_f32(xv0.x & 0xFFFFu); x_loc[1]  = bf16_to_f32(xv0.x >> 16);
            x_loc[2]  = bf16_to_f32(xv0.y & 0xFFFFu); x_loc[3]  = bf16_to_f32(xv0.y >> 16);
            x_loc[4]  = bf16_to_f32(xv0.z & 0xFFFFu); x_loc[5]  = bf16_to_f32(xv0.z >> 16);
            x_loc[6]  = bf16_to_f32(xv0.w & 0xFFFFu); x_loc[7]  = bf16_to_f32(xv0.w >> 16);
            x_loc[8]  = bf16_to_f32(xv1.x & 0xFFFFu); x_loc[9]  = bf16_to_f32(xv1.x >> 16);
            x_loc[10] = bf16_to_f32(xv1.y & 0xFFFFu); x_loc[11] = bf16_to_f32(xv1.y >> 16);
            x_loc[12] = bf16_to_f32(xv1.z & 0xFFFFu); x_loc[13] = bf16_to_f32(xv1.z >> 16);
            x_loc[14] = bf16_to_f32(xv1.w & 0xFFFFu); x_loc[15] = bf16_to_f32(xv1.w >> 16);
            ga[t] += dot16_i8_f32(wg, x_loc);
            ua[t] += dot16_i8_f32(wu, x_loc);
        }
    }
    #pragma unroll
    for (int t = 0; t < T_ACT; ++t) {
        float sg = wave32_sum(ga[t]);
        float su = wave32_sum(ua[t]);
        if (lane == 0) { s_g[t][wid] = sg; s_u[t][wid] = su; }
    }
    __syncthreads();
    if (tid < T_ACT) {
        float g = ((s_g[tid][0] + s_g[tid][1]) + (s_g[tid][2] + s_g[tid][3])) * __half2float(scale[row]);
        float u = ((s_u[tid][0] + s_u[tid][1]) + (s_u[tid][2] + s_u[tid][3])) * __half2float(scale[row + inter]);
        y_bf16[static_cast<int64_t>(tid) * inter + row] = f32_to_bf16((g / (1.0f + __expf(-g))) * u);
    }
}

template <int RPB>
__global__ void int8_row_gemv_swiglu_fullrow_t1_kernel(
    const uint16_t* __restrict__ x_bf16,
    const int8_t* __restrict__ w_i8,
    const __half* __restrict__ scale,
    uint16_t* __restrict__ y_bf16,
    int inter, int N
) {
    __shared__ float s_g[RPB][4];
    __shared__ float s_u[RPB][4];
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int row0 = blockIdx.x * RPB;
    if (row0 >= inter) return;

    float ga[RPB], ua[RPB];
    #pragma unroll
    for (int r = 0; r < RPB; ++r) { ga[r] = 0.0f; ua[r] = 0.0f; }

    for (int col = tid * 16; col < N; col += 2048) {
        int4 wg[RPB], wu[RPB];
        #pragma unroll
        for (int r = 0; r < RPB; ++r) {
            int row = row0 + r;
            if (row < inter) {
                wg[r] = load_nt_i4(w_i8 + static_cast<int64_t>(row) * N + col);
                wu[r] = load_nt_i4(w_i8 + static_cast<int64_t>(row + inter) * N + col);
            }
        }
        const uint4 xv0 = *reinterpret_cast<const uint4*>(x_bf16 + col);
        const uint4 xv1 = *reinterpret_cast<const uint4*>(x_bf16 + col + 8);
        alignas(16) float x_loc[16];
        x_loc[0]  = bf16_to_f32(xv0.x & 0xFFFFu); x_loc[1]  = bf16_to_f32(xv0.x >> 16);
        x_loc[2]  = bf16_to_f32(xv0.y & 0xFFFFu); x_loc[3]  = bf16_to_f32(xv0.y >> 16);
        x_loc[4]  = bf16_to_f32(xv0.z & 0xFFFFu); x_loc[5]  = bf16_to_f32(xv0.z >> 16);
        x_loc[6]  = bf16_to_f32(xv0.w & 0xFFFFu); x_loc[7]  = bf16_to_f32(xv0.w >> 16);
        x_loc[8]  = bf16_to_f32(xv1.x & 0xFFFFu); x_loc[9]  = bf16_to_f32(xv1.x >> 16);
        x_loc[10] = bf16_to_f32(xv1.y & 0xFFFFu); x_loc[11] = bf16_to_f32(xv1.y >> 16);
        x_loc[12] = bf16_to_f32(xv1.z & 0xFFFFu); x_loc[13] = bf16_to_f32(xv1.z >> 16);
        x_loc[14] = bf16_to_f32(xv1.w & 0xFFFFu); x_loc[15] = bf16_to_f32(xv1.w >> 16);
        #pragma unroll
        for (int r = 0; r < RPB; ++r) {
            if (row0 + r < inter) {
                ga[r] += dot16_i8_f32(wg[r], x_loc);
                ua[r] += dot16_i8_f32(wu[r], x_loc);
            }
        }
    }

    #pragma unroll
    for (int r = 0; r < RPB; ++r) {
        float sg = wave32_sum(ga[r]);
        float su = wave32_sum(ua[r]);
        if (lane == 0) { s_g[r][wid] = sg; s_u[r][wid] = su; }
    }
    __syncthreads();
    if (tid < RPB) {
        int row = row0 + tid;
        if (row < inter) {
            float g = ((s_g[tid][0] + s_g[tid][1]) + (s_g[tid][2] + s_g[tid][3])) * __half2float(scale[row]);
            float u = ((s_u[tid][0] + s_u[tid][1]) + (s_u[tid][2] + s_u[tid][3])) * __half2float(scale[row + inter]);
            y_bf16[row] = f32_to_bf16((g / (1.0f + __expf(-g))) * u);
        }
    }
}


// -----------------------------------------------------------------------------
// 14b. Wave32 HIP LM-Head Bucket GEMM + Direct Vocab Scatter (lm5, lm6, lm8; N=2048, T=1..6)
//      Replaces Triton DenseStageGEMV + torch.cat + index_select(inv_perm)!
// -----------------------------------------------------------------------------
template <int T_ACT>
__global__ void lm5_gemm_scatter_tk_kernel(
    const float* __restrict__ x_f32,     // [T_ACT, 2048] fp32 (post-RHT)
    const uint32_t* __restrict__ codes,  // [M, 320] uint32 (64 groups x 5 words = 2048 5-bit weights)
    const __half* __restrict__ scales,   // [M] fp16
    const float* __restrict__ lut,       // [32] fp32
    const int32_t* __restrict__ rows,    // [M] int32 vocab indices
    float* __restrict__ out,             // [T_ACT, V] fp32
    int M, int V
) {
    __shared__ float s_lut[32];
    __shared__ float s_w[T_ACT][2];
    const int tid = threadIdx.x; // 64 threads = 2 waves -> 64 groups x 32 weights = 2048 in ONE pass!
    const int wid = tid >> 5;
    const int lane = tid & 31;
    if (tid < 32) s_lut[tid] = lut[tid];
    __syncthreads();

    const int row = blockIdx.x;
    if (row >= M) return;

    const uint32_t* p = codes + static_cast<int64_t>(row) * 320 + tid * 5;
    const uint32_t u0 = __builtin_nontemporal_load(p + 0);
    const uint32_t u1 = __builtin_nontemporal_load(p + 1);
    const uint32_t u2 = __builtin_nontemporal_load(p + 2);
    const uint32_t u3 = __builtin_nontemporal_load(p + 3);
    const uint32_t u4 = __builtin_nontemporal_load(p + 4);

    // Decode 32 weights ONCE from 5 uint32 words into registers, then dot against all T_ACT tokens!
    const float w00 = s_lut[u0 & 31u],                       w01 = s_lut[(u0 >> 5) & 31u];
    const float w02 = s_lut[(u0 >> 10) & 31u],               w03 = s_lut[(u0 >> 15) & 31u];
    const float w04 = s_lut[(u0 >> 20) & 31u],               w05 = s_lut[(u0 >> 25) & 31u];
    const float w06 = s_lut[((u0 >> 30) | (u1 << 2)) & 31u], w07 = s_lut[(u1 >> 3) & 31u];
    const float w08 = s_lut[(u1 >> 8) & 31u],                w09 = s_lut[(u1 >> 13) & 31u];
    const float w10 = s_lut[(u1 >> 18) & 31u],               w11 = s_lut[(u1 >> 23) & 31u];
    const float w12 = s_lut[((u1 >> 28) | (u2 << 4)) & 31u], w13 = s_lut[(u2 >> 1) & 31u];
    const float w14 = s_lut[(u2 >> 6) & 31u],                w15 = s_lut[(u2 >> 11) & 31u];
    const float w16 = s_lut[(u2 >> 16) & 31u],               w17 = s_lut[(u2 >> 21) & 31u];
    const float w18 = s_lut[(u2 >> 26) & 31u],               w19 = s_lut[((u2 >> 31) | (u3 << 1)) & 31u];
    const float w20 = s_lut[(u3 >> 4) & 31u],                w21 = s_lut[(u3 >> 9) & 31u];
    const float w22 = s_lut[(u3 >> 14) & 31u],               w23 = s_lut[(u3 >> 19) & 31u];
    const float w24 = s_lut[(u3 >> 24) & 31u],               w25 = s_lut[((u3 >> 29) | (u4 << 3)) & 31u];
    const float w26 = s_lut[(u4 >> 2) & 31u],                w27 = s_lut[(u4 >> 7) & 31u];
    const float w28 = s_lut[(u4 >> 12) & 31u],               w29 = s_lut[(u4 >> 17) & 31u];
    const float w30 = s_lut[(u4 >> 22) & 31u],               w31 = s_lut[(u4 >> 27) & 31u];

    const int col = tid * 32;
    #pragma unroll
    for (int t = 0; t < T_ACT; ++t) {
        const float* xt = x_f32 + static_cast<int64_t>(t) * 2048 + col;
        float4 x0 = *reinterpret_cast<const float4*>(xt + 0);
        float4 x1 = *reinterpret_cast<const float4*>(xt + 4);
        float a0 = fmaf(w04, x1.x, w00 * x0.x);
        float a1 = fmaf(w05, x1.y, w01 * x0.y);
        float a2 = fmaf(w06, x1.z, w02 * x0.z);
        float a3 = fmaf(w07, x1.w, w03 * x0.w);
        float4 x2 = *reinterpret_cast<const float4*>(xt + 8);
        float4 x3 = *reinterpret_cast<const float4*>(xt + 12);
        a0 = fmaf(w08, x2.x, a0); a1 = fmaf(w09, x2.y, a1); a2 = fmaf(w10, x2.z, a2); a3 = fmaf(w11, x2.w, a3);
        a0 = fmaf(w12, x3.x, a0); a1 = fmaf(w13, x3.y, a1); a2 = fmaf(w14, x3.z, a2); a3 = fmaf(w15, x3.w, a3);
        float4 x4 = *reinterpret_cast<const float4*>(xt + 16);
        float4 x5 = *reinterpret_cast<const float4*>(xt + 20);
        a0 = fmaf(w16, x4.x, a0); a1 = fmaf(w17, x4.y, a1); a2 = fmaf(w18, x4.z, a2); a3 = fmaf(w19, x4.w, a3);
        a0 = fmaf(w20, x5.x, a0); a1 = fmaf(w21, x5.y, a1); a2 = fmaf(w22, x5.z, a2); a3 = fmaf(w23, x5.w, a3);
        float4 x6 = *reinterpret_cast<const float4*>(xt + 24);
        float4 x7 = *reinterpret_cast<const float4*>(xt + 28);
        a0 = fmaf(w24, x6.x, a0); a1 = fmaf(w25, x6.y, a1); a2 = fmaf(w26, x6.z, a2); a3 = fmaf(w27, x6.w, a3);
        a0 = fmaf(w28, x7.x, a0); a1 = fmaf(w29, x7.y, a1); a2 = fmaf(w30, x7.z, a2); a3 = fmaf(w31, x7.w, a3);
        float s = wave32_sum((a0 + a1) + (a2 + a3));
        if (lane == 0) s_w[t][wid] = s;
    }
    __syncthreads();
    if (tid < T_ACT) {
        float val = (s_w[tid][0] + s_w[tid][1]) * __half2float(scales[row]);
        out[static_cast<int64_t>(tid) * V + rows[row]] = val;
    }
}

template <int T_ACT>
__global__ void lm6_gemm_scatter_tk_kernel(
    const float* __restrict__ x_f32,     // [T_ACT, 2048] fp32
    const uint32_t* __restrict__ codes,  // [M, 384] uint32 (128 groups x 3 words = 2048 6-bit weights)
    const __half* __restrict__ scales,   // [M] fp16
    const float* __restrict__ lut,       // [64] fp32
    const int32_t* __restrict__ rows,    // [M] int32
    float* __restrict__ out,             // [T_ACT, V] fp32
    int M, int V
) {
    __shared__ float s_lut[64];
    __shared__ float s_w[T_ACT][4];
    const int tid = threadIdx.x; // 128 threads = 4 waves -> 128 x 16 = 2048 in ONE pass!
    const int wid = tid >> 5;
    const int lane = tid & 31;
    if (tid < 64) s_lut[tid] = lut[tid];
    __syncthreads();

    const int row = blockIdx.x;
    if (row >= M) return;

    const uint32_t* p = codes + static_cast<int64_t>(row) * 384 + tid * 3;
    const uint32_t u0 = __builtin_nontemporal_load(p + 0);
    const uint32_t u1 = __builtin_nontemporal_load(p + 1);
    const uint32_t u2 = __builtin_nontemporal_load(p + 2);

    const float w00 = s_lut[u0 & 63u],                       w01 = s_lut[(u0 >> 6) & 63u];
    const float w02 = s_lut[(u0 >> 12) & 63u],               w03 = s_lut[(u0 >> 18) & 63u];
    const float w04 = s_lut[(u0 >> 24) & 63u],               w05 = s_lut[((u0 >> 30) | (u1 << 2)) & 63u];
    const float w06 = s_lut[(u1 >> 4) & 63u],                w07 = s_lut[(u1 >> 10) & 63u];
    const float w08 = s_lut[(u1 >> 16) & 63u],               w09 = s_lut[(u1 >> 22) & 63u];
    const float w10 = s_lut[((u1 >> 28) | (u2 << 4)) & 63u], w11 = s_lut[(u2 >> 2) & 63u];
    const float w12 = s_lut[(u2 >> 8) & 63u],                w13 = s_lut[(u2 >> 14) & 63u];
    const float w14 = s_lut[(u2 >> 20) & 63u],               w15 = s_lut[(u2 >> 26) & 63u];

    const int col = tid * 16;
    #pragma unroll
    for (int t = 0; t < T_ACT; ++t) {
        const float* xt = x_f32 + static_cast<int64_t>(t) * 2048 + col;
        float4 x0 = *reinterpret_cast<const float4*>(xt + 0);
        float4 x1 = *reinterpret_cast<const float4*>(xt + 4);
        float4 x2 = *reinterpret_cast<const float4*>(xt + 8);
        float4 x3 = *reinterpret_cast<const float4*>(xt + 12);
        float a0 = fmaf(w04, x1.x, w00 * x0.x);
        float a1 = fmaf(w05, x1.y, w01 * x0.y);
        float a2 = fmaf(w06, x1.z, w02 * x0.z);
        float a3 = fmaf(w07, x1.w, w03 * x0.w);
        a0 = fmaf(w08, x2.x, a0); a1 = fmaf(w09, x2.y, a1); a2 = fmaf(w10, x2.z, a2); a3 = fmaf(w11, x2.w, a3);
        a0 = fmaf(w12, x3.x, a0); a1 = fmaf(w13, x3.y, a1); a2 = fmaf(w14, x3.z, a2); a3 = fmaf(w15, x3.w, a3);
        float s = wave32_sum((a0 + a1) + (a2 + a3));
        if (lane == 0) s_w[t][wid] = s;
    }
    __syncthreads();
    if (tid < T_ACT) {
        float val = ((s_w[tid][0] + s_w[tid][1]) + (s_w[tid][2] + s_w[tid][3])) * __half2float(scales[row]);
        out[static_cast<int64_t>(tid) * V + rows[row]] = val;
    }
}

template <int T_ACT>
__global__ void lm8_gemm_scatter_tk_kernel(
    const float* __restrict__ x_f32,     // [T_ACT, 2048] fp32
    const uint8_t* __restrict__ codes,   // [M, 2048] uint8
    const __half* __restrict__ scales,   // [M] fp16
    const float* __restrict__ lut,       // [256] fp32
    const int32_t* __restrict__ rows,    // [M] int32
    float* __restrict__ out,             // [T_ACT, V] fp32
    int M, int V
) {
    __shared__ float s_lut[256];
    __shared__ float s_w[T_ACT][4];
    const int tid = threadIdx.x; // 128 threads = 4 waves
    const int wid = tid >> 5;
    const int lane = tid & 31;
    s_lut[tid] = lut[tid];
    s_lut[tid + 128] = lut[tid + 128];
    __syncthreads();

    const int row = blockIdx.x;
    if (row >= M) return;

    int4 wv = load_nt_i4(codes + static_cast<int64_t>(row) * 2048 + tid * 16);
    uint32_t u0 = static_cast<uint32_t>(wv.x), u1 = static_cast<uint32_t>(wv.y);
    uint32_t u2 = static_cast<uint32_t>(wv.z), u3 = static_cast<uint32_t>(wv.w);
    const float w00 = s_lut[u0 & 0xFFu],         w01 = s_lut[(u0 >> 8) & 0xFFu];
    const float w02 = s_lut[(u0 >> 16) & 0xFFu], w03 = s_lut[u0 >> 24];
    const float w04 = s_lut[u1 & 0xFFu],         w05 = s_lut[(u1 >> 8) & 0xFFu];
    const float w06 = s_lut[(u1 >> 16) & 0xFFu], w07 = s_lut[u1 >> 24];
    const float w08 = s_lut[u2 & 0xFFu],         w09 = s_lut[(u2 >> 8) & 0xFFu];
    const float w10 = s_lut[(u2 >> 16) & 0xFFu], w11 = s_lut[u2 >> 24];
    const float w12 = s_lut[u3 & 0xFFu],         w13 = s_lut[(u3 >> 8) & 0xFFu];
    const float w14 = s_lut[(u3 >> 16) & 0xFFu], w15 = s_lut[u3 >> 24];

    const int col = tid * 16;
    #pragma unroll
    for (int t = 0; t < T_ACT; ++t) {
        const float* xt = x_f32 + static_cast<int64_t>(t) * 2048 + col;
        float4 x0 = *reinterpret_cast<const float4*>(xt + 0);
        float4 x1 = *reinterpret_cast<const float4*>(xt + 4);
        float4 x2 = *reinterpret_cast<const float4*>(xt + 8);
        float4 x3 = *reinterpret_cast<const float4*>(xt + 12);
        float a0 = fmaf(w04, x1.x, w00 * x0.x);
        float a1 = fmaf(w05, x1.y, w01 * x0.y);
        float a2 = fmaf(w06, x1.z, w02 * x0.z);
        float a3 = fmaf(w07, x1.w, w03 * x0.w);
        a0 = fmaf(w08, x2.x, a0); a1 = fmaf(w09, x2.y, a1); a2 = fmaf(w10, x2.z, a2); a3 = fmaf(w11, x2.w, a3);
        a0 = fmaf(w12, x3.x, a0); a1 = fmaf(w13, x3.y, a1); a2 = fmaf(w14, x3.z, a2); a3 = fmaf(w15, x3.w, a3);
        float s = wave32_sum((a0 + a1) + (a2 + a3));
        if (lane == 0) s_w[t][wid] = s;
    }
    __syncthreads();
    if (tid < T_ACT) {
        float val = ((s_w[tid][0] + s_w[tid][1]) + (s_w[tid][2] + s_w[tid][3])) * __half2float(scales[row]);
        out[static_cast<int64_t>(tid) * V + rows[row]] = val;
    }
}

// -----------------------------------------------------------------------------
// 14c. Wave32 HIP Native 6-bit lm6 Full-Row GEMM (T=1..6) + Coalesced BF16 Dequant
// -----------------------------------------------------------------------------
template <int T_ACT, int RPB>
__global__ void lm6_fullrow_tk_kernel(
    const float* __restrict__ x_f32,     // [T_ACT, N] fp32 (post-RHT)
    const uint32_t* __restrict__ codes,  // [M, N*3/16] uint32
    const __half* __restrict__ scales,   // [M] fp16
    const float* __restrict__ lut,       // [64] fp32
    uint16_t* __restrict__ out_bf16,     // [T_ACT, M] bf16
    int M, int N
) {
    __shared__ float s_lut[64];
    __shared__ uint32_t s_w[RPB][384];
    __shared__ float s_red[T_ACT][RPB][4];

    const int tid = threadIdx.x; // 128 threads = 4 waves
    const int wid = tid >> 5;
    const int lane = tid & 31;
    if (tid < 64) s_lut[tid] = lut[tid];

    const int row0 = blockIdx.x * RPB;
    if (row0 >= M) return;

    const int wpr = (N >> 4) * 3;
    float acc[T_ACT][RPB];
    #pragma unroll
    for (int t = 0; t < T_ACT; ++t)
        #pragma unroll
        for (int r = 0; r < RPB; ++r)
            acc[t][r] = 0.0f;

    for (int chunk = 0; chunk < N; chunk += 2048) {
        const int w_off = (chunk >> 4) * 3;
        if constexpr (RPB == 2) {
            const int r = wid >> 1;
            const int lane2 = tid & 63;
            const int row = row0 + r;
            if (row < M) {
                const uint32_t* rb = codes + static_cast<int64_t>(row) * wpr + w_off;
                int4 w4 = load_nt_i4(rb + lane2 * 4);
                s_w[r][lane2 * 4 + 0] = static_cast<uint32_t>(w4.x);
                s_w[r][lane2 * 4 + 1] = static_cast<uint32_t>(w4.y);
                s_w[r][lane2 * 4 + 2] = static_cast<uint32_t>(w4.z);
                s_w[r][lane2 * 4 + 3] = static_cast<uint32_t>(w4.w);
                if (lane2 < 32) {
                    int4 w4b = load_nt_i4(rb + (lane2 + 64) * 4);
                    s_w[r][(lane2 + 64) * 4 + 0] = static_cast<uint32_t>(w4b.x);
                    s_w[r][(lane2 + 64) * 4 + 1] = static_cast<uint32_t>(w4b.y);
                    s_w[r][(lane2 + 64) * 4 + 2] = static_cast<uint32_t>(w4b.z);
                    s_w[r][(lane2 + 64) * 4 + 3] = static_cast<uint32_t>(w4b.w);
                }
            }
        } else {
            if (tid < 96) {
                const uint32_t* rb = codes + static_cast<int64_t>(row0) * wpr + w_off;
                int4 w4 = load_nt_i4(rb + tid * 4);
                s_w[0][tid * 4 + 0] = static_cast<uint32_t>(w4.x);
                s_w[0][tid * 4 + 1] = static_cast<uint32_t>(w4.y);
                s_w[0][tid * 4 + 2] = static_cast<uint32_t>(w4.z);
                s_w[0][tid * 4 + 3] = static_cast<uint32_t>(w4.w);
            }
        }
        __syncthreads();

        const int col = chunk + tid * 16;
        if constexpr (T_ACT == 1) {
            const float* xt = x_f32 + col;
            float4 x0 = *reinterpret_cast<const float4*>(xt + 0);
            float4 x1 = *reinterpret_cast<const float4*>(xt + 4);
            float4 x2 = *reinterpret_cast<const float4*>(xt + 8);
            float4 x3 = *reinterpret_cast<const float4*>(xt + 12);
            #pragma unroll
            for (int r = 0; r < RPB; ++r) {
                uint32_t u0 = s_w[r][tid * 3 + 0];
                uint32_t u1 = s_w[r][tid * 3 + 1];
                uint32_t u2 = s_w[r][tid * 3 + 2];
                float a0 = fmaf(s_lut[(u0 >> 24) & 63u], x1.x, s_lut[u0 & 63u] * x0.x);
                float a1 = fmaf(s_lut[((u0 >> 30) | (u1 << 2)) & 63u], x1.y, s_lut[(u0 >> 6) & 63u] * x0.y);
                float a2 = fmaf(s_lut[(u1 >> 4) & 63u],  x1.z, s_lut[(u0 >> 12) & 63u] * x0.z);
                float a3 = fmaf(s_lut[(u1 >> 10) & 63u], x1.w, s_lut[(u0 >> 18) & 63u] * x0.w);
                a0 = fmaf(s_lut[(u1 >> 16) & 63u], x2.x, a0);
                a1 = fmaf(s_lut[(u1 >> 22) & 63u], x2.y, a1);
                a2 = fmaf(s_lut[((u1 >> 28) | (u2 << 4)) & 63u], x2.z, a2);
                a3 = fmaf(s_lut[(u2 >> 2) & 63u],  x2.w, a3);
                a0 = fmaf(s_lut[(u2 >> 8) & 63u],  x3.x, a0);
                a1 = fmaf(s_lut[(u2 >> 14) & 63u], x3.y, a1);
                a2 = fmaf(s_lut[(u2 >> 20) & 63u], x3.z, a2);
                a3 = fmaf(s_lut[(u2 >> 26) & 63u], x3.w, a3);
                acc[0][r] += (a0 + a1) + (a2 + a3);
            }
        } else {
            #pragma unroll
            for (int r = 0; r < RPB; ++r) {
                uint32_t u0 = s_w[r][tid * 3 + 0];
                uint32_t u1 = s_w[r][tid * 3 + 1];
                uint32_t u2 = s_w[r][tid * 3 + 2];
                float w00 = s_lut[u0 & 63u],                       w01 = s_lut[(u0 >> 6) & 63u];
                float w02 = s_lut[(u0 >> 12) & 63u],               w03 = s_lut[(u0 >> 18) & 63u];
                float w04 = s_lut[(u0 >> 24) & 63u],               w05 = s_lut[((u0 >> 30) | (u1 << 2)) & 63u];
                float w06 = s_lut[(u1 >> 4) & 63u],                w07 = s_lut[(u1 >> 10) & 63u];
                float w08 = s_lut[(u1 >> 16) & 63u],               w09 = s_lut[(u1 >> 22) & 63u];
                float w10 = s_lut[((u1 >> 28) | (u2 << 4)) & 63u], w11 = s_lut[(u2 >> 2) & 63u];
                float w12 = s_lut[(u2 >> 8) & 63u],                w13 = s_lut[(u2 >> 14) & 63u];
                float w14 = s_lut[(u2 >> 20) & 63u],               w15 = s_lut[(u2 >> 26) & 63u];
                #pragma unroll
                for (int t = 0; t < T_ACT; ++t) {
                    const float* xt = x_f32 + static_cast<int64_t>(t) * N + col;
                    float4 x0 = *reinterpret_cast<const float4*>(xt + 0);
                    float4 x1 = *reinterpret_cast<const float4*>(xt + 4);
                    float4 x2 = *reinterpret_cast<const float4*>(xt + 8);
                    float4 x3 = *reinterpret_cast<const float4*>(xt + 12);
                    float a0 = fmaf(w04, x1.x, w00 * x0.x);
                    float a1 = fmaf(w05, x1.y, w01 * x0.y);
                    float a2 = fmaf(w06, x1.z, w02 * x0.z);
                    float a3 = fmaf(w07, x1.w, w03 * x0.w);
                    a0 = fmaf(w08, x2.x, a0); a1 = fmaf(w09, x2.y, a1); a2 = fmaf(w10, x2.z, a2); a3 = fmaf(w11, x2.w, a3);
                    a0 = fmaf(w12, x3.x, a0); a1 = fmaf(w13, x3.y, a1); a2 = fmaf(w14, x3.z, a2); a3 = fmaf(w15, x3.w, a3);
                    acc[t][r] += (a0 + a1) + (a2 + a3);
                }
            }
        }
        if (chunk + 2048 < N) __syncthreads();
    }

    #pragma unroll
    for (int t = 0; t < T_ACT; ++t) {
        #pragma unroll
        for (int r = 0; r < RPB; ++r) {
            float s = wave32_sum(acc[t][r]);
            if (lane == 0) s_red[t][r][wid] = s;
        }
    }
    __syncthreads();
    if (tid < T_ACT * RPB) {
        int t = tid / RPB;
        int r = tid - t * RPB;
        int row = row0 + r;
        if (row < M) {
            float tot = (s_red[t][r][0] + s_red[t][r][1]) + (s_red[t][r][2] + s_red[t][r][3]);
            out_bf16[static_cast<int64_t>(t) * M + row] = f32_to_bf16(tot * __half2float(scales[row]));
        }
    }
}

__global__ void dequant_lm6_to_bf16_kernel(
    const uint32_t* __restrict__ codes,
    const __half* __restrict__ scales,
    const float* __restrict__ lut,
    uint16_t* __restrict__ w_bf16,
    int M, int N
) {
    __shared__ float s_lut[64];
    __shared__ uint32_t s_w[384];
    const int tid = threadIdx.x; // 128 threads = 2048 cols
    if (tid < 64) s_lut[tid] = lut[tid];
    const int row = blockIdx.x;
    const int cblk = blockIdx.y;
    const int wpr = (N >> 4) * 3;
    const uint32_t* rb = codes + static_cast<int64_t>(row) * wpr + cblk * 384;
    if (tid < 96) {
        int4 w4 = load_nt_i4(rb + tid * 4);
        s_w[tid * 4 + 0] = static_cast<uint32_t>(w4.x);
        s_w[tid * 4 + 1] = static_cast<uint32_t>(w4.y);
        s_w[tid * 4 + 2] = static_cast<uint32_t>(w4.z);
        s_w[tid * 4 + 3] = static_cast<uint32_t>(w4.w);
    }
    __syncthreads();

    const float sc = __half2float(scales[row]);
    const uint32_t u0 = s_w[tid * 3 + 0];
    const uint32_t u1 = s_w[tid * 3 + 1];
    const uint32_t u2 = s_w[tid * 3 + 2];
    uint16_t b[16];
    b[0]  = f32_to_bf16(s_lut[u0 & 63u] * sc);
    b[1]  = f32_to_bf16(s_lut[(u0 >> 6) & 63u] * sc);
    b[2]  = f32_to_bf16(s_lut[(u0 >> 12) & 63u] * sc);
    b[3]  = f32_to_bf16(s_lut[(u0 >> 18) & 63u] * sc);
    b[4]  = f32_to_bf16(s_lut[(u0 >> 24) & 63u] * sc);
    b[5]  = f32_to_bf16(s_lut[((u0 >> 30) | (u1 << 2)) & 63u] * sc);
    b[6]  = f32_to_bf16(s_lut[(u1 >> 4) & 63u] * sc);
    b[7]  = f32_to_bf16(s_lut[(u1 >> 10) & 63u] * sc);
    b[8]  = f32_to_bf16(s_lut[(u1 >> 16) & 63u] * sc);
    b[9]  = f32_to_bf16(s_lut[(u1 >> 22) & 63u] * sc);
    b[10] = f32_to_bf16(s_lut[((u1 >> 28) | (u2 << 4)) & 63u] * sc);
    b[11] = f32_to_bf16(s_lut[(u2 >> 2) & 63u] * sc);
    b[12] = f32_to_bf16(s_lut[(u2 >> 8) & 63u] * sc);
    b[13] = f32_to_bf16(s_lut[(u2 >> 14) & 63u] * sc);
    b[14] = f32_to_bf16(s_lut[(u2 >> 20) & 63u] * sc);
    b[15] = f32_to_bf16(s_lut[(u2 >> 26) & 63u] * sc);
    uint16_t* dst = w_bf16 + static_cast<int64_t>(row) * N + cblk * 2048 + tid * 16;
    *reinterpret_cast<uint4*>(dst + 0) = make_uint4(
        static_cast<uint32_t>(b[0]) | (static_cast<uint32_t>(b[1]) << 16),
        static_cast<uint32_t>(b[2]) | (static_cast<uint32_t>(b[3]) << 16),
        static_cast<uint32_t>(b[4]) | (static_cast<uint32_t>(b[5]) << 16),
        static_cast<uint32_t>(b[6]) | (static_cast<uint32_t>(b[7]) << 16));
    *reinterpret_cast<uint4*>(dst + 8) = make_uint4(
        static_cast<uint32_t>(b[8])  | (static_cast<uint32_t>(b[9])  << 16),
        static_cast<uint32_t>(b[10]) | (static_cast<uint32_t>(b[11]) << 16),
        static_cast<uint32_t>(b[12]) | (static_cast<uint32_t>(b[13]) << 16),
        static_cast<uint32_t>(b[14]) | (static_cast<uint32_t>(b[15]) << 16));
}

// -----------------------------------------------------------------------------
// 14d. Single-Pass Wave32 HIP BF16 -> FP32 FWHT (eliminates x.float() copy!)
// -----------------------------------------------------------------------------
template <int K>
__global__ void rht_in_bf16_kernel(
    const uint16_t* __restrict__ X_bf16, // [rows, 256*K] bf16
    const float* __restrict__ S,         // [256*K] fp32
    float* __restrict__ Y,               // [rows, 256*K] fp32
    float inv_sqrt_n
) {
    constexpr int N = 256 * K;
    constexpr int M = 32 * K;
    __shared__ float sm[N];

    const int64_t r = blockIdx.x;
    const uint16_t* xrow = X_bf16 + r * N;
    float* yrow = Y + r * N;

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int base = tid * K;

    float reg[K];
    #pragma unroll
    for (int j = 0; j < K; ++j) {
        reg[j] = bf16_to_f32(xrow[base + j]) * S[base + j];
    }

    #pragma unroll
    for (int st = 1; st < K; st <<= 1) {
        #pragma unroll
        for (int j = 0; j < K; j += 2 * st) {
            #pragma unroll
            for (int t = 0; t < st; ++t) {
                float a = reg[j + t];
                float b = reg[j + t + st];
                reg[j + t] = a + b;
                reg[j + t + st] = a - b;
            }
        }
    }

    #pragma unroll
    for (int lx = 1; lx < 32; lx <<= 1) {
        bool hi = (lane & lx) != 0;
        #pragma unroll
        for (int j = 0; j < K; ++j) {
            float p = __shfl_xor_sync(0xffffffffull, reg[j], lx);
            reg[j] = hi ? (p - reg[j]) : (reg[j] + p);
        }
    }

    #pragma unroll
    for (int j = 0; j < K; ++j) {
        sm[base + j] = reg[j];
    }
    __syncthreads();

    for (int col = tid; col < M; col += 256) {
        float v0 = sm[0 * M + col], v1 = sm[1 * M + col];
        float v2 = sm[2 * M + col], v3 = sm[3 * M + col];
        float v4 = sm[4 * M + col], v5 = sm[5 * M + col];
        float v6 = sm[6 * M + col], v7 = sm[7 * M + col];

        float a0 = v0 + v1, a1 = v0 - v1, a2 = v2 + v3, a3 = v2 - v3;
        float a4 = v4 + v5, a5 = v4 - v5, a6 = v6 + v7, a7 = v6 - v7;

        float b0 = a0 + a2, b2 = a0 - a2, b1 = a1 + a3, b3 = a1 - a3;
        float b4 = a4 + a6, b6 = a4 - a6, b5 = a5 + a7, b7 = a5 - a7;

        yrow[0 * M + col] = (b0 + b4) * inv_sqrt_n;
        yrow[1 * M + col] = (b1 + b5) * inv_sqrt_n;
        yrow[2 * M + col] = (b2 + b6) * inv_sqrt_n;
        yrow[3 * M + col] = (b3 + b7) * inv_sqrt_n;
        yrow[4 * M + col] = (b0 - b4) * inv_sqrt_n;
        yrow[5 * M + col] = (b1 - b5) * inv_sqrt_n;
        yrow[6 * M + col] = (b2 - b6) * inv_sqrt_n;
        yrow[7 * M + col] = (b3 - b7) * inv_sqrt_n;
    }
}


// -----------------------------------------------------------------------------
// 18. Single-pass Wave32 HIP INT8 -> BF16 dequant (replaces 2-pass PyTorch cast+mul)
// -----------------------------------------------------------------------------
__global__ void dequant_int8_to_bf16_kernel(
    const int8_t* __restrict__ w_i8,
    const __half* __restrict__ scale,
    uint16_t* __restrict__ w_bf16,
    int M, int N
) {
    const int n16 = N >> 4;
    const int linear = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = linear / n16;
    const int col16 = linear - row * n16;
    if (row >= M) return;

    float sc = __half2float(scale[row]);
    const int64_t off = static_cast<int64_t>(row) * N + (col16 << 4);
    int4 wv = load_nt_i4(w_i8 + off);
    auto pack4 = [&](int32_t word) -> uint2 {
        uint32_t u = static_cast<uint32_t>(word);
        uint16_t b0 = f32_to_bf16(static_cast<float>(static_cast<int8_t>(u & 0xFFu)) * sc);
        uint16_t b1 = f32_to_bf16(static_cast<float>(static_cast<int8_t>((u >> 8) & 0xFFu)) * sc);
        uint16_t b2 = f32_to_bf16(static_cast<float>(static_cast<int8_t>((u >> 16) & 0xFFu)) * sc);
        uint16_t b3 = f32_to_bf16(static_cast<float>(static_cast<int8_t>(u >> 24)) * sc);
        return make_uint2(static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 16),
                          static_cast<uint32_t>(b2) | (static_cast<uint32_t>(b3) << 16));
    };
    uint2 q0 = pack4(wv.x), q1 = pack4(wv.y), q2 = pack4(wv.z), q3 = pack4(wv.w);
    uint4 out0 = make_uint4(q0.x, q0.y, q1.x, q1.y);
    uint4 out1 = make_uint4(q2.x, q2.y, q3.x, q3.y);
    *reinterpret_cast<uint4*>(w_bf16 + off) = out0;
    *reinterpret_cast<uint4*>(w_bf16 + off + 8) = out1;
}

// -----------------------------------------------------------------------------

#if defined(LAMQ_HIP_GFX12)
__global__ void dequant_int8_to_fp8_kernel(
    const int8_t* __restrict__ w_i8,
    uint8_t* __restrict__ w_fp8,
    int64_t total_vec16
) {
    __shared__ uint8_t s_lut[256];
    if (threadIdx.x < 256) {
        int8_t iv = static_cast<int8_t>(static_cast<uint8_t>(threadIdx.x));
        s_lut[threadIdx.x] = f32_to_fp8_e4m3(static_cast<float>(iv));
    }
    __syncthreads();
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_vec16) return;
    int4 wv = load_nt_i4(w_i8 + (idx << 4));
    auto map4 = [&](int32_t w) -> uint32_t {
        uint32_t u = static_cast<uint32_t>(w);
        return static_cast<uint32_t>(s_lut[u & 0xFFu])
             | (static_cast<uint32_t>(s_lut[(u >> 8) & 0xFFu]) << 8)
             | (static_cast<uint32_t>(s_lut[(u >> 16) & 0xFFu]) << 16)
             | (static_cast<uint32_t>(s_lut[u >> 24]) << 24);
    };
    *reinterpret_cast<uint4*>(w_fp8 + (idx << 4)) = make_uint4(map4(wv.x), map4(wv.y), map4(wv.z), map4(wv.w));
}

__global__ void dequant_lm6_to_fp8_kernel(
    const uint32_t* __restrict__ codes,
    const float* __restrict__ lut,
    uint8_t* __restrict__ w_fp8,
    int M, int N
) {
    __shared__ uint8_t s_lut[64];
    __shared__ uint32_t s_w[384];
    const int tid = threadIdx.x;
    if (tid < 64) s_lut[tid] = f32_to_fp8_e4m3(lut[tid]);
    const int row = blockIdx.x;
    const int cblk = blockIdx.y;
    const int wpr = (N >> 4) * 3;
    const uint32_t* rb = codes + static_cast<int64_t>(row) * wpr + cblk * 384;
    if (tid < 96) {
        int4 w4 = load_nt_i4(rb + tid * 4);
        s_w[tid * 4 + 0] = static_cast<uint32_t>(w4.x);
        s_w[tid * 4 + 1] = static_cast<uint32_t>(w4.y);
        s_w[tid * 4 + 2] = static_cast<uint32_t>(w4.z);
        s_w[tid * 4 + 3] = static_cast<uint32_t>(w4.w);
    }
    __syncthreads();

    const uint32_t u0 = s_w[tid * 3 + 0];
    const uint32_t u1 = s_w[tid * 3 + 1];
    const uint32_t u2 = s_w[tid * 3 + 2];
    uint4 out;
    out.x = static_cast<uint32_t>(s_lut[u0 & 63u])
          | (static_cast<uint32_t>(s_lut[(u0 >> 6) & 63u]) << 8)
          | (static_cast<uint32_t>(s_lut[(u0 >> 12) & 63u]) << 16)
          | (static_cast<uint32_t>(s_lut[(u0 >> 18) & 63u]) << 24);
    out.y = static_cast<uint32_t>(s_lut[(u0 >> 24) & 63u])
          | (static_cast<uint32_t>(s_lut[((u0 >> 30) | (u1 << 2)) & 63u]) << 8)
          | (static_cast<uint32_t>(s_lut[(u1 >> 4) & 63u]) << 16)
          | (static_cast<uint32_t>(s_lut[(u1 >> 10) & 63u]) << 24);
    out.z = static_cast<uint32_t>(s_lut[(u1 >> 16) & 63u])
          | (static_cast<uint32_t>(s_lut[(u1 >> 22) & 63u]) << 8)
          | (static_cast<uint32_t>(s_lut[((u1 >> 28) | (u2 << 4)) & 63u]) << 16)
          | (static_cast<uint32_t>(s_lut[(u2 >> 2) & 63u]) << 24);
    out.w = static_cast<uint32_t>(s_lut[(u2 >> 8) & 63u])
          | (static_cast<uint32_t>(s_lut[(u2 >> 14) & 63u]) << 8)
          | (static_cast<uint32_t>(s_lut[(u2 >> 20) & 63u]) << 16)
          | (static_cast<uint32_t>(s_lut[(u2 >> 26) & 63u]) << 24);
    *reinterpret_cast<uint4*>(w_fp8 + static_cast<int64_t>(row) * N + cblk * 2048 + tid * 16) = out;
}

#endif

} // namespace

template <int T_ACT>
static void dispatch_int8_gemm_tk(
    const uint16_t* xp, const int8_t* wp, const __half* sp, uint16_t* yp,
    int M, int N, int silu_m, float inv_c, hipStream_t stream
) {
    if (N >= 4096 && (N % 4096) == 0 && M <= 512) {
        if (silu_m > 0) {
            int8_row_gemm_fullrow_tk_kernel<1, 8, true, T_ACT><<<M, 256, 0, stream>>>(xp, wp, sp, yp, M, N, silu_m, inv_c);
        } else {
            int8_row_gemm_fullrow_tk_kernel<1, 8, false, T_ACT><<<M, 256, 0, stream>>>(xp, wp, sp, yp, M, N, 0, inv_c);
        }
    } else if (N >= 2048 && (N % 2048) == 0) {
        if (M >= 1024) {
            constexpr int RPB = (T_ACT <= 4) ? 4 : 2;
            int grid = (M + RPB - 1) / RPB;
            if (silu_m > 0) {
                int8_row_gemm_fullrow_tk_kernel<RPB, 4, true, T_ACT><<<grid, 128, 0, stream>>>(xp, wp, sp, yp, M, N, silu_m, inv_c);
            } else {
                int8_row_gemm_fullrow_tk_kernel<RPB, 4, false, T_ACT><<<grid, 128, 0, stream>>>(xp, wp, sp, yp, M, N, 0, inv_c);
            }
        } else {
            if (silu_m > 0) {
                int8_row_gemm_fullrow_tk_kernel<1, 4, true, T_ACT><<<M, 128, 0, stream>>>(xp, wp, sp, yp, M, N, silu_m, inv_c);
            } else {
                int8_row_gemm_fullrow_tk_kernel<1, 4, false, T_ACT><<<M, 128, 0, stream>>>(xp, wp, sp, yp, M, N, 0, inv_c);
            }
        }
    } else {
        constexpr int WARPS = 4;
        constexpr int RPW = 2;
        int grid = (M + WARPS * RPW - 1) / (WARPS * RPW);
        if (silu_m > 0) {
            int8_row_gemm_smalln_tk_kernel<WARPS, RPW, true, T_ACT><<<grid, WARPS * 32, 0, stream>>>(xp, wp, sp, yp, M, N, silu_m, inv_c);
        } else {
            int8_row_gemm_smalln_tk_kernel<WARPS, RPW, false, T_ACT><<<grid, WARPS * 32, 0, stream>>>(xp, wp, sp, yp, M, N, 0, inv_c);
        }
    }
}

torch::Tensor launch_int8_gemv(
    torch::Tensor x, torch::Tensor w_i8, torch::Tensor scale, int silu_m, float inv_c
) {
    int T = x.size(0);
    int M = w_i8.size(0);
    int N = w_i8.size(1);
    auto y = torch::empty({T, M}, x.options());
    hipStream_t stream = at::cuda::getCurrentCUDAStream();
    const auto* xp = reinterpret_cast<const uint16_t*>(x.data_ptr());
    const auto* wp = w_i8.data_ptr<int8_t>();
    const auto* sp = reinterpret_cast<const __half*>(scale.data_ptr());
    auto* yp = reinterpret_cast<uint16_t*>(y.data_ptr());

    if (T == 2) { dispatch_int8_gemm_tk<2>(xp, wp, sp, yp, M, N, silu_m, inv_c, stream); return y; }
    if (T == 3) { dispatch_int8_gemm_tk<3>(xp, wp, sp, yp, M, N, silu_m, inv_c, stream); return y; }
    if (T == 4) { dispatch_int8_gemm_tk<4>(xp, wp, sp, yp, M, N, silu_m, inv_c, stream); return y; }
    if (T == 5) { dispatch_int8_gemm_tk<5>(xp, wp, sp, yp, M, N, silu_m, inv_c, stream); return y; }
    if (T == 6) { dispatch_int8_gemm_tk<6>(xp, wp, sp, yp, M, N, silu_m, inv_c, stream); return y; }

    constexpr int WARPS = 4;
    if (N >= 4096 && (N % 4096) == 0 && M <= 512) {
        if (silu_m > 0) {
            int8_row_gemv_fullrow_t1_kernel<1, 8, true><<<M, 256, 0, stream>>>(
                xp, wp, sp, yp, M, N, silu_m, inv_c);
        } else {
            int8_row_gemv_fullrow_t1_kernel<1, 8, false><<<M, 256, 0, stream>>>(
                xp, wp, sp, yp, M, N, 0, inv_c);
        }
    } else if (N >= 2048 && (N % 2048) == 0) {
        if (M >= 1024) {
            constexpr int RPB = 4;
            int grid = (M + RPB - 1) / RPB;
            if (silu_m > 0) {
                int8_row_gemv_fullrow_t1_kernel<RPB, 4, true><<<grid, 128, 0, stream>>>(
                    xp, wp, sp, yp, M, N, silu_m, inv_c);
            } else {
                int8_row_gemv_fullrow_t1_kernel<RPB, 4, false><<<grid, 128, 0, stream>>>(
                    xp, wp, sp, yp, M, N, 0, inv_c);
            }
        } else {
            if (silu_m > 0) {
                int8_row_gemv_fullrow_t1_kernel<1, 4, true><<<M, 128, 0, stream>>>(
                    xp, wp, sp, yp, M, N, silu_m, inv_c);
            } else {
                int8_row_gemv_fullrow_t1_kernel<1, 4, false><<<M, 128, 0, stream>>>(
                    xp, wp, sp, yp, M, N, 0, inv_c);
            }
        }
    } else if (N == 512 && silu_m == 0) {
        // N=512 is only 1 KB of bf16 -> hits 32 KB L0 cache directly with ZERO LDS barrier!
        constexpr int RPW = 4;
        int grid = (M + WARPS * RPW - 1) / (WARPS * RPW);
        int8_row_gemv_t1_kernel<WARPS, RPW, false, false><<<grid, WARPS * 32, 0, stream>>>(
            xp, wp, sp, yp, M, N, 0, inv_c);
    } else if (N <= 4096) {
        if (M >= 2048 && silu_m == 0) {
            constexpr int RPW = 2;
            int grid = (M + WARPS * RPW - 1) / (WARPS * RPW);
            int8_row_gemv_t1_kernel<WARPS, RPW, true, false><<<grid, WARPS * 32, N * sizeof(float), stream>>>(
                xp, wp, sp, yp, M, N, 0, inv_c);
        } else {
            constexpr int RPW = 1;
            int grid = (M + WARPS * RPW - 1) / (WARPS * RPW);
            if (silu_m > 0) {
                int8_row_gemv_t1_kernel<WARPS, RPW, true, true><<<grid, WARPS * 32, N * sizeof(float), stream>>>(
                    xp, wp, sp, yp, M, N, silu_m, inv_c);
            } else {
                int8_row_gemv_t1_kernel<WARPS, RPW, true, false><<<grid, WARPS * 32, N * sizeof(float), stream>>>(
                    xp, wp, sp, yp, M, N, 0, inv_c);
            }
        }
    } else {
        if (M <= 512 && N >= 4096 && (N % 1024) == 0) {
            constexpr int RPB = 2; // 4 waves = 128 threads -> 2 rows/block, 2 waves/row (2x CU occupancy!)
            int grid = (M + RPB - 1) / RPB;
            if (silu_m > 0) {
                int8_row_gemv_sk2_t1_kernel<RPB, true><<<grid, RPB * 64, 0, stream>>>(
                    xp, wp, sp, yp, M, N, silu_m, inv_c);
            } else {
                int8_row_gemv_sk2_t1_kernel<RPB, false><<<grid, RPB * 64, 0, stream>>>(
                    xp, wp, sp, yp, M, N, 0, inv_c);
            }
        } else {
            constexpr int RPW = 1;
            int grid = (M + WARPS * RPW - 1) / (WARPS * RPW);
            if (silu_m > 0) {
                int8_row_gemv_t1_kernel<WARPS, RPW, false, true><<<grid, WARPS * 32, 0, stream>>>(
                    xp, wp, sp, yp, M, N, silu_m, inv_c);
            } else {
                int8_row_gemv_t1_kernel<WARPS, RPW, false, false><<<grid, WARPS * 32, 0, stream>>>(
                    xp, wp, sp, yp, M, N, 0, inv_c);
            }
        }
    }
    return y;
}

torch::Tensor launch_int8_gemv_swiglu(torch::Tensor x, torch::Tensor w_i8, torch::Tensor scale) {
    int T = x.size(0);
    int inter = w_i8.size(0) / 2;
    int N = w_i8.size(1);
    auto y = torch::empty({T, inter}, x.options());
    hipStream_t stream = at::cuda::getCurrentCUDAStream();
    const auto* xp = reinterpret_cast<const uint16_t*>(x.data_ptr());
    const auto* wp = w_i8.data_ptr<int8_t>();
    const auto* sp = reinterpret_cast<const __half*>(scale.data_ptr());
    auto* yp = reinterpret_cast<uint16_t*>(y.data_ptr());
    if (N >= 2048 && (N % 2048) == 0) {
        if (T == 1) int8_row_gemv_swiglu_fullrow_t1_kernel<1><<<inter, 128, 0, stream>>>(xp, wp, sp, yp, inter, N);
        else if (T == 2) int8_row_gemm_swiglu_fullrow_tk_kernel<2><<<inter, 128, 0, stream>>>(xp, wp, sp, yp, inter, N);
        else if (T == 3) int8_row_gemm_swiglu_fullrow_tk_kernel<3><<<inter, 128, 0, stream>>>(xp, wp, sp, yp, inter, N);
        else if (T == 4) int8_row_gemm_swiglu_fullrow_tk_kernel<4><<<inter, 128, 0, stream>>>(xp, wp, sp, yp, inter, N);
        else if (T == 5) int8_row_gemm_swiglu_fullrow_tk_kernel<5><<<inter, 128, 0, stream>>>(xp, wp, sp, yp, inter, N);
        else if (T == 6) int8_row_gemm_swiglu_fullrow_tk_kernel<6><<<inter, 128, 0, stream>>>(xp, wp, sp, yp, inter, N);
        return y;
    }
    constexpr int WARPS = 4;
    constexpr int RPW = 1;
    int grid = (inter + WARPS * RPW - 1) / (WARPS * RPW);
    int8_row_gemv_swiglu_t1_kernel<WARPS, RPW><<<grid, WARPS * 32, N * sizeof(float), stream>>>(
        xp, wp, sp, yp, inter, N);
    return y;
}


void launch_lm_bucket_scatter(
    torch::Tensor x_f32, torch::Tensor codes, torch::Tensor scales,
    torch::Tensor lut_f32, torch::Tensor rows_i32, torch::Tensor out_f32, int bits
) {
    int T = x_f32.size(0);
    int M = scales.size(0);
    int V = out_f32.size(1);
    hipStream_t stream = at::cuda::getCurrentCUDAStream();
    const float* xp = x_f32.data_ptr<float>();
    const __half* sp = reinterpret_cast<const __half*>(scales.data_ptr());
    const float* lp = lut_f32.data_ptr<float>();
    const int32_t* rp = rows_i32.data_ptr<int32_t>();
    float* op = out_f32.data_ptr<float>();

    if (bits == 5) {
        const auto* cp = reinterpret_cast<const uint32_t*>(codes.data_ptr());
        if (T == 1) lm5_gemm_scatter_tk_kernel<1><<<M, 64, 0, stream>>>(xp, cp, sp, lp, rp, op, M, V);
        else if (T == 2) lm5_gemm_scatter_tk_kernel<2><<<M, 64, 0, stream>>>(xp, cp, sp, lp, rp, op, M, V);
        else if (T == 3) lm5_gemm_scatter_tk_kernel<3><<<M, 64, 0, stream>>>(xp, cp, sp, lp, rp, op, M, V);
        else if (T == 4) lm5_gemm_scatter_tk_kernel<4><<<M, 64, 0, stream>>>(xp, cp, sp, lp, rp, op, M, V);
        else if (T == 5) lm5_gemm_scatter_tk_kernel<5><<<M, 64, 0, stream>>>(xp, cp, sp, lp, rp, op, M, V);
        else if (T == 6) lm5_gemm_scatter_tk_kernel<6><<<M, 64, 0, stream>>>(xp, cp, sp, lp, rp, op, M, V);
    } else if (bits == 6) {
        const auto* cp = reinterpret_cast<const uint32_t*>(codes.data_ptr());
        if (T == 1) lm6_gemm_scatter_tk_kernel<1><<<M, 128, 0, stream>>>(xp, cp, sp, lp, rp, op, M, V);
        else if (T == 2) lm6_gemm_scatter_tk_kernel<2><<<M, 128, 0, stream>>>(xp, cp, sp, lp, rp, op, M, V);
        else if (T == 3) lm6_gemm_scatter_tk_kernel<3><<<M, 128, 0, stream>>>(xp, cp, sp, lp, rp, op, M, V);
        else if (T == 4) lm6_gemm_scatter_tk_kernel<4><<<M, 128, 0, stream>>>(xp, cp, sp, lp, rp, op, M, V);
        else if (T == 5) lm6_gemm_scatter_tk_kernel<5><<<M, 128, 0, stream>>>(xp, cp, sp, lp, rp, op, M, V);
        else if (T == 6) lm6_gemm_scatter_tk_kernel<6><<<M, 128, 0, stream>>>(xp, cp, sp, lp, rp, op, M, V);
    } else if (bits == 8) {
        const auto* cp = codes.data_ptr<uint8_t>();
        if (T == 1) lm8_gemm_scatter_tk_kernel<1><<<M, 128, 0, stream>>>(xp, cp, sp, lp, rp, op, M, V);
        else if (T == 2) lm8_gemm_scatter_tk_kernel<2><<<M, 128, 0, stream>>>(xp, cp, sp, lp, rp, op, M, V);
        else if (T == 3) lm8_gemm_scatter_tk_kernel<3><<<M, 128, 0, stream>>>(xp, cp, sp, lp, rp, op, M, V);
        else if (T == 4) lm8_gemm_scatter_tk_kernel<4><<<M, 128, 0, stream>>>(xp, cp, sp, lp, rp, op, M, V);
        else if (T == 5) lm8_gemm_scatter_tk_kernel<5><<<M, 128, 0, stream>>>(xp, cp, sp, lp, rp, op, M, V);
        else if (T == 6) lm8_gemm_scatter_tk_kernel<6><<<M, 128, 0, stream>>>(xp, cp, sp, lp, rp, op, M, V);
    }
}

torch::Tensor launch_rht_in_bf16(torch::Tensor x_bf16, torch::Tensor signs_f32) {
    int rows = x_bf16.size(0);
    int n = x_bf16.size(1);
    auto y = torch::empty({rows, n}, x_bf16.options().dtype(torch::kFloat32));
    hipStream_t stream = at::cuda::getCurrentCUDAStream();
    const auto* xp = reinterpret_cast<const uint16_t*>(x_bf16.data_ptr());
    const float* sp = signs_f32.data_ptr<float>();
    float* yp = y.data_ptr<float>();
    float inv_sqrt_n = 1.0f / std::sqrt(static_cast<float>(n));
    if (n == 512) rht_in_bf16_kernel<2><<<rows, 256, 0, stream>>>(xp, sp, yp, inv_sqrt_n);
    else if (n == 1024) rht_in_bf16_kernel<4><<<rows, 256, 0, stream>>>(xp, sp, yp, inv_sqrt_n);
    else if (n == 2048) rht_in_bf16_kernel<8><<<rows, 256, 0, stream>>>(xp, sp, yp, inv_sqrt_n);
    else if (n == 4096) rht_in_bf16_kernel<16><<<rows, 256, 0, stream>>>(xp, sp, yp, inv_sqrt_n);
    else TORCH_CHECK(false, "rht_in_bf16 unsupported n=", n);
    return y;
}

torch::Tensor launch_lm6_fullrow_tk(
    torch::Tensor x_f32, torch::Tensor codes, torch::Tensor scales, torch::Tensor lut_f32
) {
    int T = x_f32.size(0);
    int N = x_f32.size(1);
    int M = scales.size(0);
    auto out = torch::empty({T, M}, x_f32.options().dtype(torch::kBFloat16));
    hipStream_t stream = at::cuda::getCurrentCUDAStream();
    const float* xp = x_f32.data_ptr<float>();
    const auto* cp = reinterpret_cast<const uint32_t*>(codes.data_ptr());
    const auto* sp = reinterpret_cast<const __half*>(scales.data_ptr());
    const float* lp = lut_f32.data_ptr<float>();
    auto* op = reinterpret_cast<uint16_t*>(out.data_ptr());
    if ((N == 2048 && M >= 8192) || (T >= 2 && N >= 4096)) {
        int grid = (M + 1) / 2;
        if (T == 1) lm6_fullrow_tk_kernel<1, 2><<<grid, 128, 0, stream>>>(xp, cp, sp, lp, op, M, N);
        else if (T == 2) lm6_fullrow_tk_kernel<2, 2><<<grid, 128, 0, stream>>>(xp, cp, sp, lp, op, M, N);
        else if (T == 3) lm6_fullrow_tk_kernel<3, 2><<<grid, 128, 0, stream>>>(xp, cp, sp, lp, op, M, N);
        else if (T == 4) lm6_fullrow_tk_kernel<4, 2><<<grid, 128, 0, stream>>>(xp, cp, sp, lp, op, M, N);
        else if (T == 5) lm6_fullrow_tk_kernel<5, 2><<<grid, 128, 0, stream>>>(xp, cp, sp, lp, op, M, N);
        else if (T == 6) lm6_fullrow_tk_kernel<6, 2><<<grid, 128, 0, stream>>>(xp, cp, sp, lp, op, M, N);
    } else {
        if (T == 1) lm6_fullrow_tk_kernel<1, 1><<<M, 128, 0, stream>>>(xp, cp, sp, lp, op, M, N);
        else if (T == 2) lm6_fullrow_tk_kernel<2, 1><<<M, 128, 0, stream>>>(xp, cp, sp, lp, op, M, N);
        else if (T == 3) lm6_fullrow_tk_kernel<3, 1><<<M, 128, 0, stream>>>(xp, cp, sp, lp, op, M, N);
        else if (T == 4) lm6_fullrow_tk_kernel<4, 1><<<M, 128, 0, stream>>>(xp, cp, sp, lp, op, M, N);
        else if (T == 5) lm6_fullrow_tk_kernel<5, 1><<<M, 128, 0, stream>>>(xp, cp, sp, lp, op, M, N);
        else if (T == 6) lm6_fullrow_tk_kernel<6, 1><<<M, 128, 0, stream>>>(xp, cp, sp, lp, op, M, N);
    }
    return out;
}

void launch_dequant_lm6_to_bf16(torch::Tensor codes, torch::Tensor scales, torch::Tensor lut_f32, torch::Tensor w_bf16) {
    int M = w_bf16.size(0);
    int N = w_bf16.size(1);
    hipStream_t stream = at::cuda::getCurrentCUDAStream();
    dim3 grid(M, N / 2048);
    dequant_lm6_to_bf16_kernel<<<grid, 128, 0, stream>>>(
        reinterpret_cast<const uint32_t*>(codes.data_ptr()),
        reinterpret_cast<const __half*>(scales.data_ptr()),
        lut_f32.data_ptr<float>(),
        reinterpret_cast<uint16_t*>(w_bf16.data_ptr()), M, N);
}

void launch_dequant_lm6_to_fp8(torch::Tensor codes, torch::Tensor lut_f32, torch::Tensor w_fp8) {
#if defined(LAMQ_HIP_GFX12)
    int M = w_fp8.size(0);
    int N = w_fp8.size(1);
    hipStream_t stream = at::cuda::getCurrentCUDAStream();
    dim3 grid(M, N / 2048);
    dequant_lm6_to_fp8_kernel<<<grid, 128, 0, stream>>>(
        reinterpret_cast<const uint32_t*>(codes.data_ptr()),
        lut_f32.data_ptr<float>(),
        reinterpret_cast<uint8_t*>(w_fp8.data_ptr()), M, N);
#else
    TORCH_CHECK(false, "FP8 prefill requires gfx12");
#endif
}


void launch_dequant_int8_to_bf16(torch::Tensor w_i8, torch::Tensor scale, torch::Tensor w_bf16) {
    int M = w_i8.size(0);
    int N = w_i8.size(1);
    int total = M * (N >> 4);
    hipStream_t stream = at::cuda::getCurrentCUDAStream();
    dequant_int8_to_bf16_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
        w_i8.data_ptr<int8_t>(), reinterpret_cast<const __half*>(scale.data_ptr()),
        reinterpret_cast<uint16_t*>(w_bf16.data_ptr()), M, N);
}


void launch_dequant_int8_to_fp8(torch::Tensor w_i8, torch::Tensor w_fp8) {
#if defined(LAMQ_HIP_GFX12)
    int64_t total_vec16 = w_i8.numel() >> 4;
    hipStream_t stream = at::cuda::getCurrentCUDAStream();
    dequant_int8_to_fp8_kernel<<<(total_vec16 + 255) / 256, 256, 0, stream>>>(
        w_i8.data_ptr<int8_t>(), reinterpret_cast<uint8_t*>(w_fp8.data_ptr()), total_vec16);
#else
    TORCH_CHECK(false, "FP8 prefill requires gfx12");
#endif
}

