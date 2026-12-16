"""Native Wave32 HIP kernels for AMD RDNA 4 (gfx1201) Qwen4-35B-A3B decode.

Provides:
  1. `hip_int8_row_gemv` & `hip_int8_row_gemv_swiglu`: single-pass Wave32 128-bit
     vectorized INT8 GEMV (zero Split-K workspace, zero second reduction kernel).
  2. `hip_int8_row_gemv_silu_div`: fused HC down+inject INT8 GEMV with in-register
     `silu(x * inv_c)` on the first `down_m` rows.
  3. `hip_rtr_moe_gemv`: Wave32 LDS-LUT + LDS-activation periodic trellis MoE GEMV
     supporting all 8 canonical periodic slabs (`rtr1p5`..`rtr4`) with amortized
     workgroup LDS loads (8 KB LUT + activation vector loaded once per 16/32 rows).
  4. `hip_moe_swiglu_rht_in` & `hip_moe_weighted_sum`: fused FP32 MoE glue kernels
     eliminating BF16<->FP32 ping-pong casts and multi-kernel launch chains.
"""
from __future__ import annotations

import os
import torch

_HIP_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#if defined(LAMQ_HIP_GFX12)
#include <hip/hip_fp8.h>
#include <hipblaslt/hipblaslt.h>
#endif
#include <cstdint>
#include <cmath>
#include <algorithm>
#include <unordered_map>

namespace {

using v4i32 = int32_t __attribute__((ext_vector_type(4)));
using v2i32 = int32_t __attribute__((ext_vector_type(2)));

__device__ __forceinline__ int4 load_nt_i4(const void* p) {
    v4i32 v = __builtin_nontemporal_load(reinterpret_cast<const v4i32*>(p));
    return make_int4(v[0], v[1], v[2], v[3]);
}

__device__ __forceinline__ int2 load_nt_i2(const void* p) {
    v2i32 v = __builtin_nontemporal_load(reinterpret_cast<const v2i32*>(p));
    return make_int2(v[0], v[1]);
}

__device__ __forceinline__ float bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    return __uint_as_float(u);
}

__device__ __forceinline__ uint16_t f32_to_bf16(float f) {
    uint32_t u = __float_as_uint(f);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7fffu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

__device__ __forceinline__ float wave32_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down(v, off, 32);
    }
    return v;
}

__device__ __forceinline__ float dot16_i8_f32(int4 wv, const float* __restrict__ xp) {
    float4 x0 = *reinterpret_cast<const float4*>(xp);
    float4 x1 = *reinterpret_cast<const float4*>(xp + 4);
    float4 x2 = *reinterpret_cast<const float4*>(xp + 8);
    float4 x3 = *reinterpret_cast<const float4*>(xp + 12);
    uint32_t u0 = static_cast<uint32_t>(wv.x);
    uint32_t u1 = static_cast<uint32_t>(wv.y);
    uint32_t u2 = static_cast<uint32_t>(wv.z);
    uint32_t u3 = static_cast<uint32_t>(wv.w);

    float s0 = static_cast<float>(static_cast<int8_t>(u0 & 0xFFu)) * x0.x
             + static_cast<float>(static_cast<int8_t>((u0 >> 8) & 0xFFu)) * x0.y
             + static_cast<float>(static_cast<int8_t>((u0 >> 16) & 0xFFu)) * x0.z
             + static_cast<float>(static_cast<int8_t>(u0 >> 24)) * x0.w;
    float s1 = static_cast<float>(static_cast<int8_t>(u1 & 0xFFu)) * x1.x
             + static_cast<float>(static_cast<int8_t>((u1 >> 8) & 0xFFu)) * x1.y
             + static_cast<float>(static_cast<int8_t>((u1 >> 16) & 0xFFu)) * x1.z
             + static_cast<float>(static_cast<int8_t>(u1 >> 24)) * x1.w;
    float s2 = static_cast<float>(static_cast<int8_t>(u2 & 0xFFu)) * x2.x
             + static_cast<float>(static_cast<int8_t>((u2 >> 8) & 0xFFu)) * x2.y
             + static_cast<float>(static_cast<int8_t>((u2 >> 16) & 0xFFu)) * x2.z
             + static_cast<float>(static_cast<int8_t>(u2 >> 24)) * x2.w;
    float s3 = static_cast<float>(static_cast<int8_t>(u3 & 0xFFu)) * x3.x
             + static_cast<float>(static_cast<int8_t>((u3 >> 8) & 0xFFu)) * x3.y
             + static_cast<float>(static_cast<int8_t>((u3 >> 16) & 0xFFu)) * x3.z
             + static_cast<float>(static_cast<int8_t>(u3 >> 24)) * x3.w;
    return (s0 + s1) + (s2 + s3);
}

__device__ __forceinline__ float dot8_i8_f32(int2 wv, const float* __restrict__ xp) {
    float4 x0 = *reinterpret_cast<const float4*>(xp);
    float4 x1 = *reinterpret_cast<const float4*>(xp + 4);
    uint32_t u0 = static_cast<uint32_t>(wv.x);
    uint32_t u1 = static_cast<uint32_t>(wv.y);
    float s0 = static_cast<float>(static_cast<int8_t>(u0 & 0xFFu)) * x0.x
             + static_cast<float>(static_cast<int8_t>((u0 >> 8) & 0xFFu)) * x0.y
             + static_cast<float>(static_cast<int8_t>((u0 >> 16) & 0xFFu)) * x0.z
             + static_cast<float>(static_cast<int8_t>(u0 >> 24)) * x0.w;
    float s1 = static_cast<float>(static_cast<int8_t>(u1 & 0xFFu)) * x1.x
             + static_cast<float>(static_cast<int8_t>((u1 >> 8) & 0xFFu)) * x1.y
             + static_cast<float>(static_cast<int8_t>((u1 >> 16) & 0xFFu)) * x1.z
             + static_cast<float>(static_cast<int8_t>(u1 >> 24)) * x1.w;
    return s0 + s1;
}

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
// 3. Wave32 L0-LUT Periodic Trellis MoE GEMV (all 8 canonical slabs!)
//    Uses __builtin_nontemporal_load for streaming weights so the 8 KB LUT
//    stays pinned in RDNA 4's 32 KB L0 vector cache (243 G/s) with ZERO LDS copy!
// -----------------------------------------------------------------------------
__device__ __forceinline__ uint32_t load_w(const uint32_t* __restrict__ base, int idx, int wpr) {
    return (idx < wpr) ? __builtin_nontemporal_load(base + idx) : 0u;
}

__device__ __forceinline__ uint32_t align_u32(uint32_t lo, uint32_t hi, uint32_t shift) {
    uint64_t pair = static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32);
    return static_cast<uint32_t>(pair >> shift);
}

__device__ __forceinline__ uint32_t extract_12(uint32_t w0, uint32_t w1, uint32_t w2, int bit) {
    int wi = bit >> 5;
    int off = bit & 31;
    uint32_t lo = (wi == 0) ? w0 : ((wi == 1) ? w1 : w2);
    uint32_t hi = (wi == 0) ? w1 : ((wi == 1) ? w2 : 0u);
    uint32_t v = lo >> off;
    if (off > 20) {
        v |= hi << (32 - off);
    }
    return v & 0xFFFu;
}

template <int SLAB>
__device__ __forceinline__ float decode_chunk16(
    const uint32_t* __restrict__ row_base,
    int c, int nch, int wpr,
    const __half* __restrict__ lut_ptr,
    const float* __restrict__ xp_base
) {
    constexpr int CH_BITS = (SLAB == 0) ? 24 : (SLAB == 1) ? 32 : (SLAB == 2) ? 36 : (SLAB == 3) ? 40 :
                            (SLAB == 4) ? 44 : (SLAB == 5) ? 48 : (SLAB == 6) ? 56 : 64;
    int rchunk = nch - 1 - c;
    int bit_base = rchunk * CH_BITS;
    int wbase = bit_base >> 5;

    uint32_t w0 = load_w(row_base, wbase, wpr);
    uint32_t w1 = load_w(row_base, wbase + 1, wpr);
    uint32_t w2 = 0u;
    if constexpr (CH_BITS > 32 || (CH_BITS % 32 != 0)) {
        w2 = load_w(row_base, wbase + 2, wpr);
    }
    if constexpr (CH_BITS % 32 != 0) {
        uint32_t w3 = (CH_BITS >= 44) ? load_w(row_base, wbase + 3, wpr) : 0u;
        uint32_t shift = static_cast<uint32_t>(bit_base & 31);
        w0 = align_u32(w0, w1, shift);
        w1 = align_u32(w1, w2, shift);
        w2 = align_u32(w2, w3, shift);
    }

    constexpr int OFF[8][16] = {
        {23,21,20,18,17,15,14,12,11, 9, 8, 6, 5, 3, 2, 0}, // 0: rtr1p5 (1,2)
        {30,28,26,24,22,20,18,16,14,12,10, 8, 6, 4, 2, 0}, // 1: rtr2   (2)
        {34,32,30,27,25,23,21,18,16,14,12, 9, 7, 5, 3, 0}, // 2: rtr2p25(2,2,2,3)
        {38,35,33,30,28,25,23,20,18,15,13,10, 8, 5, 3, 0}, // 3: rtr2p5 (2,3)
        {42,39,36,33,31,28,25,22,20,17,14,11, 9, 6, 3, 0}, // 4: rtr2p75(2,3,3,3)
        {45,42,39,36,33,30,27,24,21,18,15,12, 9, 6, 3, 0}, // 5: rtr3   (3)
        {53,49,46,42,39,35,32,28,25,21,18,14,11, 7, 4, 0}, // 6: rtr3p5 (3,4)
        {60,56,52,48,44,40,36,32,28,24,20,16,12, 8, 4, 0}, // 7: rtr4   (4)
    };

    const float4 x0 = *reinterpret_cast<const float4*>(xp_base + (c << 4));
    const float4 x1 = *reinterpret_cast<const float4*>(xp_base + (c << 4) + 4);
    const float4 x2 = *reinterpret_cast<const float4*>(xp_base + (c << 4) + 8);
    const float4 x3 = *reinterpret_cast<const float4*>(xp_base + (c << 4) + 12);

    // 4-way independent FMA chains + 8 KB FP16 LUT (4 concurrent slabs fit in 32 KB L0!)
    float a0 = __half2float(lut_ptr[extract_12(w0, w1, w2, OFF[SLAB][0])])  * x0.x;
    float a1 = __half2float(lut_ptr[extract_12(w0, w1, w2, OFF[SLAB][1])])  * x0.y;
    float a2 = __half2float(lut_ptr[extract_12(w0, w1, w2, OFF[SLAB][2])])  * x0.z;
    float a3 = __half2float(lut_ptr[extract_12(w0, w1, w2, OFF[SLAB][3])])  * x0.w;
    a0 = fmaf(__half2float(lut_ptr[extract_12(w0, w1, w2, OFF[SLAB][4])]),  x1.x, a0);
    a1 = fmaf(__half2float(lut_ptr[extract_12(w0, w1, w2, OFF[SLAB][5])]),  x1.y, a1);
    a2 = fmaf(__half2float(lut_ptr[extract_12(w0, w1, w2, OFF[SLAB][6])]),  x1.z, a2);
    a3 = fmaf(__half2float(lut_ptr[extract_12(w0, w1, w2, OFF[SLAB][7])]),  x1.w, a3);
    a0 = fmaf(__half2float(lut_ptr[extract_12(w0, w1, w2, OFF[SLAB][8])]),  x2.x, a0);
    a1 = fmaf(__half2float(lut_ptr[extract_12(w0, w1, w2, OFF[SLAB][9])]),  x2.y, a1);
    a2 = fmaf(__half2float(lut_ptr[extract_12(w0, w1, w2, OFF[SLAB][10])]), x2.z, a2);
    a3 = fmaf(__half2float(lut_ptr[extract_12(w0, w1, w2, OFF[SLAB][11])]), x2.w, a3);
    a0 = fmaf(__half2float(lut_ptr[extract_12(w0, w1, w2, OFF[SLAB][12])]), x3.x, a0);
    a1 = fmaf(__half2float(lut_ptr[extract_12(w0, w1, w2, OFF[SLAB][13])]), x3.y, a1);
    a2 = fmaf(__half2float(lut_ptr[extract_12(w0, w1, w2, OFF[SLAB][14])]), x3.z, a2);
    a3 = fmaf(__half2float(lut_ptr[extract_12(w0, w1, w2, OFF[SLAB][15])]), x3.w, a3);
    return (a0 + a1) + (a2 + a3);
}

template <int SLAB>
__device__ __forceinline__ float decode_chunk16_lds(
    const uint32_t* __restrict__ s_row,
    int c, int nch,
    const __half* __restrict__ lut_ptr,
    float4 x0, float4 x1, float4 x2, float4 x3
) {
    constexpr int CH_BITS = (SLAB == 0) ? 24 : (SLAB == 1) ? 32 : (SLAB == 2) ? 36 : (SLAB == 3) ? 40 :
                            (SLAB == 4) ? 44 : (SLAB == 5) ? 48 : (SLAB == 6) ? 56 : 64;
    int rchunk = nch - 1 - c;
    int bit_base = rchunk * CH_BITS;
    int wbase = bit_base >> 5;

    uint32_t w0 = s_row[wbase];
    uint32_t w1 = s_row[wbase + 1];
    uint32_t w2 = 0u;
    if constexpr (CH_BITS > 32 || (CH_BITS % 32 != 0)) {
        w2 = s_row[wbase + 2];
    }
    if constexpr (CH_BITS % 32 != 0) {
        uint32_t w3 = (CH_BITS >= 44) ? s_row[wbase + 3] : 0u;
        uint32_t shift = static_cast<uint32_t>(bit_base & 31);
        w0 = align_u32(w0, w1, shift);
        w1 = align_u32(w1, w2, shift);
        w2 = align_u32(w2, w3, shift);
    }

    constexpr int OFF[8][16] = {
        {23,21,20,18,17,15,14,12,11, 9, 8, 6, 5, 3, 2, 0},
        {30,28,26,24,22,20,18,16,14,12,10, 8, 6, 4, 2, 0},
        {34,32,30,27,25,23,21,18,16,14,12, 9, 7, 5, 3, 0},
        {38,35,33,30,28,25,23,20,18,15,13,10, 8, 5, 3, 0},
        {42,39,36,33,31,28,25,22,20,17,14,11, 9, 6, 3, 0},
        {45,42,39,36,33,30,27,24,21,18,15,12, 9, 6, 3, 0},
        {53,49,46,42,39,35,32,28,25,21,18,14,11, 7, 4, 0},
        {60,56,52,48,44,40,36,32,28,24,20,16,12, 8, 4, 0},
    };

    float a0 = __half2float(lut_ptr[extract_12(w0, w1, w2, OFF[SLAB][0])])  * x0.x;
    float a1 = __half2float(lut_ptr[extract_12(w0, w1, w2, OFF[SLAB][1])])  * x0.y;
    float a2 = __half2float(lut_ptr[extract_12(w0, w1, w2, OFF[SLAB][2])])  * x0.z;
    float a3 = __half2float(lut_ptr[extract_12(w0, w1, w2, OFF[SLAB][3])])  * x0.w;
    a0 = fmaf(__half2float(lut_ptr[extract_12(w0, w1, w2, OFF[SLAB][4])]),  x1.x, a0);
    a1 = fmaf(__half2float(lut_ptr[extract_12(w0, w1, w2, OFF[SLAB][5])]),  x1.y, a1);
    a2 = fmaf(__half2float(lut_ptr[extract_12(w0, w1, w2, OFF[SLAB][6])]),  x1.z, a2);
    a3 = fmaf(__half2float(lut_ptr[extract_12(w0, w1, w2, OFF[SLAB][7])]),  x1.w, a3);
    a0 = fmaf(__half2float(lut_ptr[extract_12(w0, w1, w2, OFF[SLAB][8])]),  x2.x, a0);
    a1 = fmaf(__half2float(lut_ptr[extract_12(w0, w1, w2, OFF[SLAB][9])]),  x2.y, a1);
    a2 = fmaf(__half2float(lut_ptr[extract_12(w0, w1, w2, OFF[SLAB][10])]), x2.z, a2);
    a3 = fmaf(__half2float(lut_ptr[extract_12(w0, w1, w2, OFF[SLAB][11])]), x2.w, a3);
    a0 = fmaf(__half2float(lut_ptr[extract_12(w0, w1, w2, OFF[SLAB][12])]), x3.x, a0);
    a1 = fmaf(__half2float(lut_ptr[extract_12(w0, w1, w2, OFF[SLAB][13])]), x3.y, a1);
    a2 = fmaf(__half2float(lut_ptr[extract_12(w0, w1, w2, OFF[SLAB][14])]), x3.z, a2);
    a3 = fmaf(__half2float(lut_ptr[extract_12(w0, w1, w2, OFF[SLAB][15])]), x3.w, a3);
    return (a0 + a1) + (a2 + a3);
}

template <int SLAB>
__device__ __forceinline__ void run_slab_fullrow_n2048(
    const uint32_t* __restrict__ codes,
    const __half* __restrict__ scales,
    const __half* __restrict__ lut_ptr,
    const float* __restrict__ xrow,
    float* __restrict__ y_slot,
    uint32_t s_words[4][260],
    float s_red[4][4],
    int e, int row0, int M, int tid, int wid, int lane
) {
    constexpr int CH_BITS = (SLAB == 0) ? 24 : (SLAB == 1) ? 32 : (SLAB == 2) ? 36 : (SLAB == 3) ? 40 :
                            (SLAB == 4) ? 44 : (SLAB == 5) ? 48 : (SLAB == 6) ? 56 : 64;
    constexpr int wpr = (128 * CH_BITS) >> 5;
    constexpr int wpr4 = wpr >> 2;

    // All 4 waves cooperatively load 4 rows in parallel via coalesced 128-bit NT loads!
    int row_load = row0 + wid;
    if (row_load < M) {
        const uint32_t* rb = codes + (static_cast<int64_t>(e) * M + row_load) * wpr;
        #pragma unroll
        for (int i = lane; i < wpr4; i += 32) {
            int4 w4 = load_nt_i4(rb + i * 4);
            s_words[wid][i * 4 + 0] = static_cast<uint32_t>(w4.x);
            s_words[wid][i * 4 + 1] = static_cast<uint32_t>(w4.y);
            s_words[wid][i * 4 + 2] = static_cast<uint32_t>(w4.z);
            s_words[wid][i * 4 + 3] = static_cast<uint32_t>(w4.w);
        }
        if (lane < 3) s_words[wid][wpr + lane] = 0u;
    }
    __syncthreads();

    const float4 x0 = *reinterpret_cast<const float4*>(xrow + (tid << 4));
    const float4 x1 = *reinterpret_cast<const float4*>(xrow + (tid << 4) + 4);
    const float4 x2 = *reinterpret_cast<const float4*>(xrow + (tid << 4) + 8);
    const float4 x3 = *reinterpret_cast<const float4*>(xrow + (tid << 4) + 12);

    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        float acc = (row0 + r < M) ? decode_chunk16_lds<SLAB>(s_words[r], tid, 128, lut_ptr, x0, x1, x2, x3) : 0.0f;
        float s = wave32_sum(acc);
        if (lane == 0) s_red[r][wid] = s;
    }
    __syncthreads();
    if (tid < 4) {
        int row = row0 + tid;
        if (row < M) {
            float tot = (s_red[tid][0] + s_red[tid][1]) + (s_red[tid][2] + s_red[tid][3]);
            y_slot[row] = tot * __half2float(scales[static_cast<int64_t>(e) * M + row]);
        }
    }
}

__global__ void moe_rtr_fullrow_n2048_kernel(
    const float* __restrict__ X,
    const int32_t* __restrict__ EIDS,
    const int32_t* __restrict__ SLAB_OF,
    const int32_t* __restrict__ LOC_OF,
    float* __restrict__ Y,
    const uint32_t* __restrict__ C0, const __half* __restrict__ S0, const __half* __restrict__ T0,
    const uint32_t* __restrict__ C1, const __half* __restrict__ S1, const __half* __restrict__ T1,
    const uint32_t* __restrict__ C2, const __half* __restrict__ S2, const __half* __restrict__ T2,
    const uint32_t* __restrict__ C3, const __half* __restrict__ S3, const __half* __restrict__ T3,
    const uint32_t* __restrict__ C4, const __half* __restrict__ S4, const __half* __restrict__ T4,
    const uint32_t* __restrict__ C5, const __half* __restrict__ S5, const __half* __restrict__ T5,
    const uint32_t* __restrict__ C6, const __half* __restrict__ S6, const __half* __restrict__ T6,
    const uint32_t* __restrict__ C7, const __half* __restrict__ S7, const __half* __restrict__ T7,
    int M, int x_div, int64_t stride_x, int64_t stride_y
) {
    __shared__ uint32_t s_words[4][260];
    __shared__ float s_red[4][4];
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int slot = blockIdx.y;
    const int row0 = blockIdx.x * 4;
    if (row0 >= M) return;

    const int eid = EIDS[slot];
    const int slab = SLAB_OF[eid];
    const int loc = LOC_OF[eid];
    const float* xrow = X + static_cast<int64_t>(slot / x_div) * stride_x;
    float* y_slot = Y + static_cast<int64_t>(slot) * stride_y;

    switch (slab) {
        case 0: run_slab_fullrow_n2048<0>(C0, S0, T0, xrow, y_slot, s_words, s_red, loc, row0, M, tid, wid, lane); break;
        case 1: run_slab_fullrow_n2048<1>(C1, S1, T1, xrow, y_slot, s_words, s_red, loc, row0, M, tid, wid, lane); break;
        case 2: run_slab_fullrow_n2048<2>(C2, S2, T2, xrow, y_slot, s_words, s_red, loc, row0, M, tid, wid, lane); break;
        case 3: run_slab_fullrow_n2048<3>(C3, S3, T3, xrow, y_slot, s_words, s_red, loc, row0, M, tid, wid, lane); break;
        case 4: run_slab_fullrow_n2048<4>(C4, S4, T4, xrow, y_slot, s_words, s_red, loc, row0, M, tid, wid, lane); break;
        case 5: run_slab_fullrow_n2048<5>(C5, S5, T5, xrow, y_slot, s_words, s_red, loc, row0, M, tid, wid, lane); break;
        case 6: run_slab_fullrow_n2048<6>(C6, S6, T6, xrow, y_slot, s_words, s_red, loc, row0, M, tid, wid, lane); break;
        default: run_slab_fullrow_n2048<7>(C7, S7, T7, xrow, y_slot, s_words, s_red, loc, row0, M, tid, wid, lane); break;
    }
}

template <int SLAB>
__device__ __forceinline__ void run_slab_fullrow_n512(
    const uint32_t* __restrict__ codes,
    const __half* __restrict__ scales,
    const __half* __restrict__ lut_ptr,
    const float* __restrict__ xrow,
    float* __restrict__ y_slot,
    uint32_t s_words[4][4][68],
    int e, int row0, int M, int wid, int lane
) {
    constexpr int CH_BITS = (SLAB == 0) ? 24 : (SLAB == 1) ? 32 : (SLAB == 2) ? 36 : (SLAB == 3) ? 40 :
                            (SLAB == 4) ? 44 : (SLAB == 5) ? 48 : (SLAB == 6) ? 56 : 64;
    constexpr int wpr = (32 * CH_BITS) >> 5;
    constexpr int wpr4 = wpr >> 2;

    // Issue all 4 rows' coalesced 128-bit NT loads together into this wave's LDS slice!
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        int row = row0 + r;
        if (row < M) {
            const uint32_t* rb = codes + (static_cast<int64_t>(e) * M + row) * wpr;
            if (lane < wpr4) {
                int4 w4 = load_nt_i4(rb + lane * 4);
                s_words[wid][r][lane * 4 + 0] = static_cast<uint32_t>(w4.x);
                s_words[wid][r][lane * 4 + 1] = static_cast<uint32_t>(w4.y);
                s_words[wid][r][lane * 4 + 2] = static_cast<uint32_t>(w4.z);
                s_words[wid][r][lane * 4 + 3] = static_cast<uint32_t>(w4.w);
            }
            if (lane < 3) s_words[wid][r][wpr + lane] = 0u;
        }
    }
    __syncthreads();

    const float4 x0 = *reinterpret_cast<const float4*>(xrow + (lane << 4));
    const float4 x1 = *reinterpret_cast<const float4*>(xrow + (lane << 4) + 4);
    const float4 x2 = *reinterpret_cast<const float4*>(xrow + (lane << 4) + 8);
    const float4 x3 = *reinterpret_cast<const float4*>(xrow + (lane << 4) + 12);

    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        int row = row0 + r;
        if (row < M) {
            float acc = decode_chunk16_lds<SLAB>(s_words[wid][r], lane, 32, lut_ptr, x0, x1, x2, x3);
            float s = wave32_sum(acc);
            if (lane == 0) {
                y_slot[row] = s * __half2float(scales[static_cast<int64_t>(e) * M + row]);
            }
        }
    }
}

__global__ void moe_rtr_fullrow_n512_kernel(
    const float* __restrict__ X,
    const int32_t* __restrict__ EIDS,
    const int32_t* __restrict__ SLAB_OF,
    const int32_t* __restrict__ LOC_OF,
    float* __restrict__ Y,
    const uint32_t* __restrict__ C0, const __half* __restrict__ S0, const __half* __restrict__ T0,
    const uint32_t* __restrict__ C1, const __half* __restrict__ S1, const __half* __restrict__ T1,
    const uint32_t* __restrict__ C2, const __half* __restrict__ S2, const __half* __restrict__ T2,
    const uint32_t* __restrict__ C3, const __half* __restrict__ S3, const __half* __restrict__ T3,
    const uint32_t* __restrict__ C4, const __half* __restrict__ S4, const __half* __restrict__ T4,
    const uint32_t* __restrict__ C5, const __half* __restrict__ S5, const __half* __restrict__ T5,
    const uint32_t* __restrict__ C6, const __half* __restrict__ S6, const __half* __restrict__ T6,
    const uint32_t* __restrict__ C7, const __half* __restrict__ S7, const __half* __restrict__ T7,
    int M, int x_div, int64_t stride_x, int64_t stride_y
) {
    __shared__ uint32_t s_words[4][4][68];
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int slot = blockIdx.y;
    const int row0 = (blockIdx.x * 4 + wid) * 4;
    if (blockIdx.x * 16 >= M) return;

    const int eid = EIDS[slot];
    const int slab = SLAB_OF[eid];
    const int loc = LOC_OF[eid];
    const float* xrow = X + static_cast<int64_t>(slot / x_div) * stride_x;
    float* y_slot = Y + static_cast<int64_t>(slot) * stride_y;

    switch (slab) {
        case 0: run_slab_fullrow_n512<0>(C0, S0, T0, xrow, y_slot, s_words, loc, row0, M, wid, lane); break;
        case 1: run_slab_fullrow_n512<1>(C1, S1, T1, xrow, y_slot, s_words, loc, row0, M, wid, lane); break;
        case 2: run_slab_fullrow_n512<2>(C2, S2, T2, xrow, y_slot, s_words, loc, row0, M, wid, lane); break;
        case 3: run_slab_fullrow_n512<3>(C3, S3, T3, xrow, y_slot, s_words, loc, row0, M, wid, lane); break;
        case 4: run_slab_fullrow_n512<4>(C4, S4, T4, xrow, y_slot, s_words, loc, row0, M, wid, lane); break;
        case 5: run_slab_fullrow_n512<5>(C5, S5, T5, xrow, y_slot, s_words, loc, row0, M, wid, lane); break;
        case 6: run_slab_fullrow_n512<6>(C6, S6, T6, xrow, y_slot, s_words, loc, row0, M, wid, lane); break;
        default: run_slab_fullrow_n512<7>(C7, S7, T7, xrow, y_slot, s_words, loc, row0, M, wid, lane); break;
    }
}

template <int SLAB>
__device__ __forceinline__ void decode_chunk16_lds_weights(
    const uint32_t* __restrict__ s_row,
    int c, int nch,
    const __half* __restrict__ lut_ptr,
    float w[16]
) {
    constexpr int CH_BITS = (SLAB == 0) ? 24 : (SLAB == 1) ? 32 : (SLAB == 2) ? 36 : (SLAB == 3) ? 40 :
                            (SLAB == 4) ? 44 : (SLAB == 5) ? 48 : (SLAB == 6) ? 56 : 64;
    int rchunk = nch - 1 - c;
    int bit_base = rchunk * CH_BITS;
    int wbase = bit_base >> 5;

    uint32_t w0 = s_row[wbase];
    uint32_t w1 = s_row[wbase + 1];
    uint32_t w2 = 0u;
    if constexpr (CH_BITS > 32 || (CH_BITS % 32 != 0)) {
        w2 = s_row[wbase + 2];
    }
    if constexpr (CH_BITS % 32 != 0) {
        uint32_t w3 = (CH_BITS >= 44) ? s_row[wbase + 3] : 0u;
        uint32_t shift = static_cast<uint32_t>(bit_base & 31);
        w0 = align_u32(w0, w1, shift);
        w1 = align_u32(w1, w2, shift);
        w2 = align_u32(w2, w3, shift);
    }

    constexpr int OFF[8][16] = {
        {23,21,20,18,17,15,14,12,11, 9, 8, 6, 5, 3, 2, 0},
        {30,28,26,24,22,20,18,16,14,12,10, 8, 6, 4, 2, 0},
        {34,32,30,27,25,23,21,18,16,14,12, 9, 7, 5, 3, 0},
        {38,35,33,30,28,25,23,20,18,15,13,10, 8, 5, 3, 0},
        {42,39,36,33,31,28,25,22,20,17,14,11, 9, 6, 3, 0},
        {45,42,39,36,33,30,27,24,21,18,15,12, 9, 6, 3, 0},
        {53,49,46,42,39,35,32,28,25,21,18,14,11, 7, 4, 0},
        {60,56,52,48,44,40,36,32,28,24,20,16,12, 8, 4, 0},
    };
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        w[i] = __half2float(lut_ptr[extract_12(w0, w1, w2, OFF[SLAB][i])]);
    }
}

__global__ void moe_dedup_eids_kernel(
    const int32_t* __restrict__ eids,
    int32_t* __restrict__ uniq_eids,
    int32_t* __restrict__ uniq_cnt,
    int32_t* __restrict__ uniq_slots,
    int32_t* __restrict__ n_uniq_out,
    int S
) {
    __shared__ int16_t map[256];
    const int lane = threadIdx.x;
    for (int i = lane; i < 256; i += 32) map[i] = -1;
    __syncwarp();
    if (lane == 0) {
        int nu = 0;
        for (int s = 0; s < S; ++s) {
            int e = eids[s];
            int u = -1;
            if (e >= 0 && e < 256) {
                u = map[e];
                if (u >= 0 && uniq_cnt[u] >= 8) u = -1;
            }
            if (u < 0) {
                u = nu++;
                uniq_eids[u] = e;
                uniq_cnt[u] = 1;
                uniq_slots[u * 8] = s;
                if (e >= 0 && e < 256) map[e] = static_cast<int16_t>(u);
            } else {
                int c = uniq_cnt[u];
                uniq_slots[u * 8 + c] = s;
                uniq_cnt[u] = c + 1;
            }
        }
        n_uniq_out[0] = nu;
    }
}

template <int SLAB>
__device__ __forceinline__ void run_slab_fullrow_n2048_dedup(
    const uint32_t* __restrict__ codes,
    const __half* __restrict__ scales,
    const __half* __restrict__ lut_ptr,
    const float* __restrict__ X,
    float* __restrict__ Y,
    const int32_t* __restrict__ slots_u,
    int cnt, int x_div, int64_t stride_x, int64_t stride_y,
    uint32_t s_words[4][260],
    float s_red[8][4],
    int e, int row0, int M, int tid, int wid, int lane
) {
    constexpr int CH_BITS = (SLAB == 0) ? 24 : (SLAB == 1) ? 32 : (SLAB == 2) ? 36 : (SLAB == 3) ? 40 :
                            (SLAB == 4) ? 44 : (SLAB == 5) ? 48 : (SLAB == 6) ? 56 : 64;
    constexpr int wpr = (128 * CH_BITS) >> 5;
    constexpr int wpr4 = wpr >> 2;

    int row_load = row0 + wid;
    if (row_load < M) {
        const uint32_t* rb = codes + (static_cast<int64_t>(e) * M + row_load) * wpr;
        #pragma unroll
        for (int i = lane; i < wpr4; i += 32) {
            int4 w4 = load_nt_i4(rb + i * 4);
            s_words[wid][i * 4 + 0] = static_cast<uint32_t>(w4.x);
            s_words[wid][i * 4 + 1] = static_cast<uint32_t>(w4.y);
            s_words[wid][i * 4 + 2] = static_cast<uint32_t>(w4.z);
            s_words[wid][i * 4 + 3] = static_cast<uint32_t>(w4.w);
        }
        if (lane < 3) s_words[wid][wpr + lane] = 0u;
    }
    __syncthreads();

    if (cnt == 1) {
        const int slot = slots_u[0];
        const float* xrow = X + static_cast<int64_t>(slot / x_div) * stride_x;
        float* y_slot = Y + static_cast<int64_t>(slot) * stride_y;
        const float4 x0 = *reinterpret_cast<const float4*>(xrow + (tid << 4));
        const float4 x1 = *reinterpret_cast<const float4*>(xrow + (tid << 4) + 4);
        const float4 x2 = *reinterpret_cast<const float4*>(xrow + (tid << 4) + 8);
        const float4 x3 = *reinterpret_cast<const float4*>(xrow + (tid << 4) + 12);
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            float acc = (row0 + r < M) ? decode_chunk16_lds<SLAB>(s_words[r], tid, 128, lut_ptr, x0, x1, x2, x3) : 0.0f;
            float s = wave32_sum(acc);
            if (lane == 0) s_red[r][wid] = s;
        }
        __syncthreads();
        if (tid < 4) {
            int row = row0 + tid;
            if (row < M) {
                float tot = (s_red[tid][0] + s_red[tid][1]) + (s_red[tid][2] + s_red[tid][3]);
                y_slot[row] = tot * __half2float(scales[static_cast<int64_t>(e) * M + row]);
            }
        }
        return;
    }

    int sl[8];
    for (int j = 0; j < cnt; ++j) sl[j] = slots_u[j];

    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        int row = row0 + r;
        if (row >= M) break;
        float w[16];
        decode_chunk16_lds_weights<SLAB>(s_words[r], tid, 128, lut_ptr, w);
        for (int j = 0; j < cnt; ++j) {
            const float* xrow = X + static_cast<int64_t>(sl[j] / x_div) * stride_x + (tid << 4);
            const float4 x0 = *reinterpret_cast<const float4*>(xrow + 0);
            const float4 x1 = *reinterpret_cast<const float4*>(xrow + 4);
            const float4 x2 = *reinterpret_cast<const float4*>(xrow + 8);
            const float4 x3 = *reinterpret_cast<const float4*>(xrow + 12);
            float a0 = fmaf(w[4],  x1.x, w[0] * x0.x);
            float a1 = fmaf(w[5],  x1.y, w[1] * x0.y);
            float a2 = fmaf(w[6],  x1.z, w[2] * x0.z);
            float a3 = fmaf(w[7],  x1.w, w[3] * x0.w);
            a0 = fmaf(w[8],  x2.x, a0); a1 = fmaf(w[9],  x2.y, a1); a2 = fmaf(w[10], x2.z, a2); a3 = fmaf(w[11], x2.w, a3);
            a0 = fmaf(w[12], x3.x, a0); a1 = fmaf(w[13], x3.y, a1); a2 = fmaf(w[14], x3.z, a2); a3 = fmaf(w[15], x3.w, a3);
            float s = wave32_sum((a0 + a1) + (a2 + a3));
            if (lane == 0) s_red[j][wid] = s;
        }
        __syncthreads();
        if (tid < cnt) {
            float sc_row = __half2float(scales[static_cast<int64_t>(e) * M + row]);
            float tot = (s_red[tid][0] + s_red[tid][1]) + (s_red[tid][2] + s_red[tid][3]);
            Y[static_cast<int64_t>(sl[tid]) * stride_y + row] = tot * sc_row;
        }
        if (r < 3) __syncthreads();
    }
}

__global__ void moe_rtr_fullrow_n2048_dedup_kernel(
    const float* __restrict__ X,
    const int32_t* __restrict__ UNIQ_EIDS,
    const int32_t* __restrict__ UNIQ_CNT,
    const int32_t* __restrict__ UNIQ_SLOTS,
    const int32_t* __restrict__ N_UNIQ,
    const int32_t* __restrict__ SLAB_OF,
    const int32_t* __restrict__ LOC_OF,
    float* __restrict__ Y,
    const uint32_t* __restrict__ C0, const __half* __restrict__ S0, const __half* __restrict__ T0,
    const uint32_t* __restrict__ C1, const __half* __restrict__ S1, const __half* __restrict__ T1,
    const uint32_t* __restrict__ C2, const __half* __restrict__ S2, const __half* __restrict__ T2,
    const uint32_t* __restrict__ C3, const __half* __restrict__ S3, const __half* __restrict__ T3,
    const uint32_t* __restrict__ C4, const __half* __restrict__ S4, const __half* __restrict__ T4,
    const uint32_t* __restrict__ C5, const __half* __restrict__ S5, const __half* __restrict__ T5,
    const uint32_t* __restrict__ C6, const __half* __restrict__ S6, const __half* __restrict__ T6,
    const uint32_t* __restrict__ C7, const __half* __restrict__ S7, const __half* __restrict__ T7,
    int M, int x_div, int64_t stride_x, int64_t stride_y
) {
    const int u = blockIdx.y;
    if (u >= N_UNIQ[0]) return;
    const int row0 = blockIdx.x * 4;
    if (row0 >= M) return;

    __shared__ uint32_t s_words[4][260];
    __shared__ float s_red[8][4];
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int eid = UNIQ_EIDS[u];
    const int cnt = UNIQ_CNT[u];
    const int32_t* slots_u = UNIQ_SLOTS + u * 8;
    const int slab = SLAB_OF[eid];
    const int loc = LOC_OF[eid];

    switch (slab) {
        case 0: run_slab_fullrow_n2048_dedup<0>(C0, S0, T0, X, Y, slots_u, cnt, x_div, stride_x, stride_y, s_words, s_red, loc, row0, M, tid, wid, lane); break;
        case 1: run_slab_fullrow_n2048_dedup<1>(C1, S1, T1, X, Y, slots_u, cnt, x_div, stride_x, stride_y, s_words, s_red, loc, row0, M, tid, wid, lane); break;
        case 2: run_slab_fullrow_n2048_dedup<2>(C2, S2, T2, X, Y, slots_u, cnt, x_div, stride_x, stride_y, s_words, s_red, loc, row0, M, tid, wid, lane); break;
        case 3: run_slab_fullrow_n2048_dedup<3>(C3, S3, T3, X, Y, slots_u, cnt, x_div, stride_x, stride_y, s_words, s_red, loc, row0, M, tid, wid, lane); break;
        case 4: run_slab_fullrow_n2048_dedup<4>(C4, S4, T4, X, Y, slots_u, cnt, x_div, stride_x, stride_y, s_words, s_red, loc, row0, M, tid, wid, lane); break;
        case 5: run_slab_fullrow_n2048_dedup<5>(C5, S5, T5, X, Y, slots_u, cnt, x_div, stride_x, stride_y, s_words, s_red, loc, row0, M, tid, wid, lane); break;
        case 6: run_slab_fullrow_n2048_dedup<6>(C6, S6, T6, X, Y, slots_u, cnt, x_div, stride_x, stride_y, s_words, s_red, loc, row0, M, tid, wid, lane); break;
        default: run_slab_fullrow_n2048_dedup<7>(C7, S7, T7, X, Y, slots_u, cnt, x_div, stride_x, stride_y, s_words, s_red, loc, row0, M, tid, wid, lane); break;
    }
}

template <int SLAB>
__device__ __forceinline__ void run_slab_fullrow_n512_dedup(
    const uint32_t* __restrict__ codes,
    const __half* __restrict__ scales,
    const __half* __restrict__ lut_ptr,
    const float* __restrict__ X,
    float* __restrict__ Y,
    const int32_t* __restrict__ slots_u,
    int cnt, int x_div, int64_t stride_x, int64_t stride_y,
    uint32_t s_words[4][4][68],
    int e, int row0, int M, int wid, int lane
) {
    constexpr int CH_BITS = (SLAB == 0) ? 24 : (SLAB == 1) ? 32 : (SLAB == 2) ? 36 : (SLAB == 3) ? 40 :
                            (SLAB == 4) ? 44 : (SLAB == 5) ? 48 : (SLAB == 6) ? 56 : 64;
    constexpr int wpr = (32 * CH_BITS) >> 5;
    constexpr int wpr4 = wpr >> 2;

    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        int row = row0 + r;
        if (row < M) {
            const uint32_t* rb = codes + (static_cast<int64_t>(e) * M + row) * wpr;
            if (lane < wpr4) {
                int4 w4 = load_nt_i4(rb + lane * 4);
                s_words[wid][r][lane * 4 + 0] = static_cast<uint32_t>(w4.x);
                s_words[wid][r][lane * 4 + 1] = static_cast<uint32_t>(w4.y);
                s_words[wid][r][lane * 4 + 2] = static_cast<uint32_t>(w4.z);
                s_words[wid][r][lane * 4 + 3] = static_cast<uint32_t>(w4.w);
            }
            if (lane < 3) s_words[wid][r][wpr + lane] = 0u;
        }
    }
    __syncthreads();

    if (cnt == 1) {
        const int slot = slots_u[0];
        const float* xrow = X + static_cast<int64_t>(slot / x_div) * stride_x;
        float* y_slot = Y + static_cast<int64_t>(slot) * stride_y;
        const float4 x0 = *reinterpret_cast<const float4*>(xrow + (lane << 4));
        const float4 x1 = *reinterpret_cast<const float4*>(xrow + (lane << 4) + 4);
        const float4 x2 = *reinterpret_cast<const float4*>(xrow + (lane << 4) + 8);
        const float4 x3 = *reinterpret_cast<const float4*>(xrow + (lane << 4) + 12);
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            int row = row0 + r;
            if (row < M) {
                float acc = decode_chunk16_lds<SLAB>(s_words[wid][r], lane, 32, lut_ptr, x0, x1, x2, x3);
                float s = wave32_sum(acc);
                if (lane == 0) {
                    y_slot[row] = s * __half2float(scales[static_cast<int64_t>(e) * M + row]);
                }
            }
        }
        return;
    }

    int sl[8];
    for (int j = 0; j < cnt; ++j) sl[j] = slots_u[j];

    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        int row = row0 + r;
        if (row < M) {
            float w[16];
            decode_chunk16_lds_weights<SLAB>(s_words[wid][r], lane, 32, lut_ptr, w);
            float sc_row = (lane == 0) ? __half2float(scales[static_cast<int64_t>(e) * M + row]) : 0.0f;
            for (int j = 0; j < cnt; ++j) {
                const float* xrow = X + static_cast<int64_t>(sl[j] / x_div) * stride_x + (lane << 4);
                const float4 x0 = *reinterpret_cast<const float4*>(xrow + 0);
                const float4 x1 = *reinterpret_cast<const float4*>(xrow + 4);
                const float4 x2 = *reinterpret_cast<const float4*>(xrow + 8);
                const float4 x3 = *reinterpret_cast<const float4*>(xrow + 12);
                float a0 = fmaf(w[4],  x1.x, w[0] * x0.x);
                float a1 = fmaf(w[5],  x1.y, w[1] * x0.y);
                float a2 = fmaf(w[6],  x1.z, w[2] * x0.z);
                float a3 = fmaf(w[7],  x1.w, w[3] * x0.w);
                a0 = fmaf(w[8],  x2.x, a0); a1 = fmaf(w[9],  x2.y, a1); a2 = fmaf(w[10], x2.z, a2); a3 = fmaf(w[11], x2.w, a3);
                a0 = fmaf(w[12], x3.x, a0); a1 = fmaf(w[13], x3.y, a1); a2 = fmaf(w[14], x3.z, a2); a3 = fmaf(w[15], x3.w, a3);
                float s = wave32_sum((a0 + a1) + (a2 + a3));
                if (lane == 0) {
                    Y[static_cast<int64_t>(sl[j]) * stride_y + row] = s * sc_row;
                }
            }
        }
    }
}

__global__ void moe_rtr_fullrow_n512_dedup_kernel(
    const float* __restrict__ X,
    const int32_t* __restrict__ UNIQ_EIDS,
    const int32_t* __restrict__ UNIQ_CNT,
    const int32_t* __restrict__ UNIQ_SLOTS,
    const int32_t* __restrict__ N_UNIQ,
    const int32_t* __restrict__ SLAB_OF,
    const int32_t* __restrict__ LOC_OF,
    float* __restrict__ Y,
    const uint32_t* __restrict__ C0, const __half* __restrict__ S0, const __half* __restrict__ T0,
    const uint32_t* __restrict__ C1, const __half* __restrict__ S1, const __half* __restrict__ T1,
    const uint32_t* __restrict__ C2, const __half* __restrict__ S2, const __half* __restrict__ T2,
    const uint32_t* __restrict__ C3, const __half* __restrict__ S3, const __half* __restrict__ T3,
    const uint32_t* __restrict__ C4, const __half* __restrict__ S4, const __half* __restrict__ T4,
    const uint32_t* __restrict__ C5, const __half* __restrict__ S5, const __half* __restrict__ T5,
    const uint32_t* __restrict__ C6, const __half* __restrict__ S6, const __half* __restrict__ T6,
    const uint32_t* __restrict__ C7, const __half* __restrict__ S7, const __half* __restrict__ T7,
    int M, int x_div, int64_t stride_x, int64_t stride_y
) {
    const int u = blockIdx.y;
    if (u >= N_UNIQ[0]) return;
    if (blockIdx.x * 16 >= M) return;

    __shared__ uint32_t s_words[4][4][68];
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int row0 = (blockIdx.x * 4 + wid) * 4;
    const int eid = UNIQ_EIDS[u];
    const int cnt = UNIQ_CNT[u];
    const int32_t* slots_u = UNIQ_SLOTS + u * 8;
    const int slab = SLAB_OF[eid];
    const int loc = LOC_OF[eid];

    switch (slab) {
        case 0: run_slab_fullrow_n512_dedup<0>(C0, S0, T0, X, Y, slots_u, cnt, x_div, stride_x, stride_y, s_words, loc, row0, M, wid, lane); break;
        case 1: run_slab_fullrow_n512_dedup<1>(C1, S1, T1, X, Y, slots_u, cnt, x_div, stride_x, stride_y, s_words, loc, row0, M, wid, lane); break;
        case 2: run_slab_fullrow_n512_dedup<2>(C2, S2, T2, X, Y, slots_u, cnt, x_div, stride_x, stride_y, s_words, loc, row0, M, wid, lane); break;
        case 3: run_slab_fullrow_n512_dedup<3>(C3, S3, T3, X, Y, slots_u, cnt, x_div, stride_x, stride_y, s_words, loc, row0, M, wid, lane); break;
        case 4: run_slab_fullrow_n512_dedup<4>(C4, S4, T4, X, Y, slots_u, cnt, x_div, stride_x, stride_y, s_words, loc, row0, M, wid, lane); break;
        case 5: run_slab_fullrow_n512_dedup<5>(C5, S5, T5, X, Y, slots_u, cnt, x_div, stride_x, stride_y, s_words, loc, row0, M, wid, lane); break;
        case 6: run_slab_fullrow_n512_dedup<6>(C6, S6, T6, X, Y, slots_u, cnt, x_div, stride_x, stride_y, s_words, loc, row0, M, wid, lane); break;
        default: run_slab_fullrow_n512_dedup<7>(C7, S7, T7, X, Y, slots_u, cnt, x_div, stride_x, stride_y, s_words, loc, row0, M, wid, lane); break;
    }
}

template <int SLAB, int ROWS_PER_WAVE>
__device__ __forceinline__ void run_slab_rows(
    const uint32_t* __restrict__ codes,
    const __half* __restrict__ scales,
    const __half* __restrict__ lut_ptr,
    const float* __restrict__ xrow,
    float* __restrict__ y_slot,
    int e, int row0, int M, int N, int lane
) {
    constexpr int CH_BITS = (SLAB == 0) ? 24 : (SLAB == 1) ? 32 : (SLAB == 2) ? 36 : (SLAB == 3) ? 40 :
                            (SLAB == 4) ? 44 : (SLAB == 5) ? 48 : (SLAB == 6) ? 56 : 64;
    const int nch = N >> 4;
    const int wpr = (nch * CH_BITS) >> 5;

    #pragma unroll
    for (int r = 0; r < ROWS_PER_WAVE; ++r) {
        int row = row0 + r;
        if (row < M) {
            const uint32_t* row_base = codes + (static_cast<int64_t>(e) * M + row) * wpr;
            float acc = 0.0f;
            for (int c = lane; c < nch; c += 32) {
                acc += decode_chunk16<SLAB>(row_base, c, nch, wpr, lut_ptr, xrow);
            }
            float s = wave32_sum(acc);
            if (lane == 0) {
                y_slot[row] = s * __half2float(scales[static_cast<int64_t>(e) * M + row]);
            }
        }
    }
}

template <int WARPS, int ROWS_PER_WAVE>
__global__ void moe_rtr_lds_gemv_kernel(
    const float* __restrict__ X,
    const int32_t* __restrict__ EIDS,
    const int32_t* __restrict__ SLAB_OF,
    const int32_t* __restrict__ LOC_OF,
    float* __restrict__ Y,
    const uint32_t* __restrict__ C0, const __half* __restrict__ S0, const __half* __restrict__ T0,
    const uint32_t* __restrict__ C1, const __half* __restrict__ S1, const __half* __restrict__ T1,
    const uint32_t* __restrict__ C2, const __half* __restrict__ S2, const __half* __restrict__ T2,
    const uint32_t* __restrict__ C3, const __half* __restrict__ S3, const __half* __restrict__ T3,
    const uint32_t* __restrict__ C4, const __half* __restrict__ S4, const __half* __restrict__ T4,
    const uint32_t* __restrict__ C5, const __half* __restrict__ S5, const __half* __restrict__ T5,
    const uint32_t* __restrict__ C6, const __half* __restrict__ S6, const __half* __restrict__ T6,
    const uint32_t* __restrict__ C7, const __half* __restrict__ S7, const __half* __restrict__ T7,
    int M, int N, int x_div, int64_t stride_x, int64_t stride_y
) {
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int slot = blockIdx.y;
    const int row0 = (blockIdx.x * WARPS + wid) * ROWS_PER_WAVE;
    if (row0 >= M) return;

    const int eid = EIDS[slot];
    const int slab = SLAB_OF[eid];
    const int loc = LOC_OF[eid];
    const float* xrow = X + static_cast<int64_t>(slot / x_div) * stride_x;
    float* y_slot = Y + static_cast<int64_t>(slot) * stride_y;

    switch (slab) {
        case 0: run_slab_rows<0, ROWS_PER_WAVE>(C0, S0, T0, xrow, y_slot, loc, row0, M, N, lane); break;
        case 1: run_slab_rows<1, ROWS_PER_WAVE>(C1, S1, T1, xrow, y_slot, loc, row0, M, N, lane); break;
        case 2: run_slab_rows<2, ROWS_PER_WAVE>(C2, S2, T2, xrow, y_slot, loc, row0, M, N, lane); break;
        case 3: run_slab_rows<3, ROWS_PER_WAVE>(C3, S3, T3, xrow, y_slot, loc, row0, M, N, lane); break;
        case 4: run_slab_rows<4, ROWS_PER_WAVE>(C4, S4, T4, xrow, y_slot, loc, row0, M, N, lane); break;
        case 5: run_slab_rows<5, ROWS_PER_WAVE>(C5, S5, T5, xrow, y_slot, loc, row0, M, N, lane); break;
        case 6: run_slab_rows<6, ROWS_PER_WAVE>(C6, S6, T6, xrow, y_slot, loc, row0, M, N, lane); break;
        default: run_slab_rows<7, ROWS_PER_WAVE>(C7, S7, T7, xrow, y_slot, loc, row0, M, N, lane); break;
    }
}

// -----------------------------------------------------------------------------
// 4. Fused FP32 MoE SwiGLU + FWHT-512 (eliminates bf16 cast + index_select + FWHT!)
//    Input: gu_y [S, 1024] float32, s_in_all [E, 512] float32, eids [S] int32
//    Output: xr_dn [S, 512] float32 = fwht512(silu(gu_y[:, :512]) * gu_y[:, 512:] * s_in[eid])
// -----------------------------------------------------------------------------
__global__ void moe_swiglu_fwht512_kernel(
    const float* __restrict__ gu_y,
    const float* __restrict__ s_in_all,
    const int32_t* __restrict__ eids,
    float* __restrict__ xr_dn
) {
    __shared__ float sm[512];
    const int slot = blockIdx.x;
    const int tid = threadIdx.x; // 256 threads, K=2 elements/thread
    const int lane = tid & 31;
    const int eid = eids[slot];

    const float* g_row = gu_y + static_cast<int64_t>(slot) * 1024;
    const float* u_row = g_row + 512;
    const float* s_row = s_in_all + static_cast<int64_t>(eid) * 512;
    float* y_row = xr_dn + static_cast<int64_t>(slot) * 512;

    const int base = tid * 2;
    float r0 = g_row[base + 0];
    float r1 = g_row[base + 1];
    r0 = (r0 / (1.0f + __expf(-r0))) * u_row[base + 0] * s_row[base + 0];
    r1 = (r1 / (1.0f + __expf(-r1))) * u_row[base + 1] * s_row[base + 1];

    // 1. Intra-thread 2-pt butterfly
    float a0 = r0 + r1;
    float a1 = r0 - r1;
    r0 = a0; r1 = a1;

    // 2. Intra-warp 32-pt shuffle butterflies
    #pragma unroll
    for (int lx = 1; lx < 32; lx <<= 1) {
        bool hi = (lane & lx) != 0;
        float p0 = __shfl_xor_sync(0xffffffffull, r0, lx);
        float p1 = __shfl_xor_sync(0xffffffffull, r1, lx);
        r0 = hi ? (p0 - r0) : (r0 + p0);
        r1 = hi ? (p1 - r1) : (r1 + p1);
    }

    sm[base + 0] = r0;
    sm[base + 1] = r1;
    __syncthreads();

    // 3. Inter-warp 8-pt butterfly (M = 64) + 1/sqrt(512) scale
    constexpr float INV_SQRT_512 = 0.04419417382415922f;
    if (tid < 64) {
        float v0 = sm[0 * 64 + tid], v1 = sm[1 * 64 + tid];
        float v2 = sm[2 * 64 + tid], v3 = sm[3 * 64 + tid];
        float v4 = sm[4 * 64 + tid], v5 = sm[5 * 64 + tid];
        float v6 = sm[6 * 64 + tid], v7 = sm[7 * 64 + tid];
        float t0 = v0 + v1, t1 = v0 - v1, t2 = v2 + v3, t3 = v2 - v3;
        float t4 = v4 + v5, t5 = v4 - v5, t6 = v6 + v7, t7 = v6 - v7;
        float b0 = t0 + t2, b2 = t0 - t2, b1 = t1 + t3, b3 = t1 - t3;
        float b4 = t4 + t6, b6 = t4 - t6, b5 = t5 + t7, b7 = t5 - t7;
        y_row[0 * 64 + tid] = (b0 + b4) * INV_SQRT_512;
        y_row[1 * 64 + tid] = (b1 + b5) * INV_SQRT_512;
        y_row[2 * 64 + tid] = (b2 + b6) * INV_SQRT_512;
        y_row[3 * 64 + tid] = (b3 + b7) * INV_SQRT_512;
        y_row[4 * 64 + tid] = (b0 - b4) * INV_SQRT_512;
        y_row[5 * 64 + tid] = (b1 - b5) * INV_SQRT_512;
        y_row[6 * 64 + tid] = (b2 - b6) * INV_SQRT_512;
        y_row[7 * 64 + tid] = (b3 - b7) * INV_SQRT_512;
    }
}

// -----------------------------------------------------------------------------
// 5. Fused MoE weighted sum + shared expert add directly to BF16
//    dn_y [T*K, H] float32, weights [T, K] bf16, sh [T, H] bf16 -> out [T, H] bf16
// -----------------------------------------------------------------------------
__global__ void moe_weighted_sum_add_kernel(
    const float* __restrict__ dn_y,
    const uint16_t* __restrict__ weights_bf16,
    const uint16_t* __restrict__ sh_bf16,
    uint16_t* __restrict__ out_bf16,
    int K, int H
) {
    const int t = blockIdx.y;
    const int h = blockIdx.x * blockDim.x + threadIdx.x;
    if (h >= H) return;

    float acc = bf16_to_f32(sh_bf16[static_cast<int64_t>(t) * H + h]);
    const float* d_base = dn_y + static_cast<int64_t>(t * K) * H + h;
    const uint16_t* w_base = weights_bf16 + static_cast<int64_t>(t) * K;
    for (int k = 0; k < K; ++k) {
        acc = fmaf(d_base[static_cast<int64_t>(k) * H], bf16_to_f32(w_base[k]), acc);
    }
    out_bf16[static_cast<int64_t>(t) * H + h] = f32_to_bf16(acc);
}

// -----------------------------------------------------------------------------
// 6. Fused GatedDeltaNet single-token decode (2 ultra-lean HIP kernels vs 3 Triton)
//    Kernel 6a: conv1d + silu (in-place conv_buf shift)
//    Kernel 6b: 128-thread/head coalesced state update + in-register RMSNormGated
//               (ZERO out_f32 buffer, ZERO 128-VGPR S_tile register spill!)
// -----------------------------------------------------------------------------
__global__ void gdn_conv1d_silu_bt1_kernel(
    uint16_t* __restrict__ conv_buf, // [3, D] bf16
    const uint16_t* __restrict__ qkv_new, // [D] bf16
    const uint16_t* __restrict__ w_conv_t, // [4, D] bf16
    uint16_t* __restrict__ conv_out, // [D] bf16
    int D
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= D) return;
    uint16_t c0 = conv_buf[i];
    uint16_t c1 = conv_buf[D + i];
    uint16_t c2 = conv_buf[2 * D + i];
    uint16_t c3 = qkv_new[i];
    conv_buf[i] = c1;
    conv_buf[D + i] = c2;
    conv_buf[2 * D + i] = c3;
    float acc = bf16_to_f32(c0) * bf16_to_f32(w_conv_t[i])
              + bf16_to_f32(c1) * bf16_to_f32(w_conv_t[D + i])
              + bf16_to_f32(c2) * bf16_to_f32(w_conv_t[2 * D + i])
              + bf16_to_f32(c3) * bf16_to_f32(w_conv_t[3 * D + i]);
    float y = acc / (1.0f + __expf(-acc));
    conv_out[i] = f32_to_bf16(y);
}

template <bool GATE_SIGMOID>
__global__ void gdn_step_rmsnorm_bt1_kernel(
    const uint16_t* __restrict__ conv_out,  // [2*KEY_DIM + VAL_DIM] bf16
    const uint16_t* __restrict__ z_bf16,    // [VAL_DIM] bf16
    const uint16_t* __restrict__ b_bf16,    // [N_VH] bf16
    const uint16_t* __restrict__ a_bf16,    // [N_VH] bf16
    const float* __restrict__ a_exp_neg,    // [N_VH] fp32
    const float* __restrict__ dt_bias,      // [N_VH] fp32
    const float* __restrict__ norm_w,       // [128] fp32
    float* __restrict__ S,                  // [N_VH, 128, 128] fp32
    uint16_t* __restrict__ out_core,        // [VAL_DIM] bf16
    float eps, int KEY_DIM, int REP
) {
    // 256 threads (8 Wave32 waves) per head: v = tid & 127, half_k = tid >> 7 (64 rows of S in regs)
    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ float s_kv[2][128];
    __shared__ float s_out[2][128];
    __shared__ float s_red[8];

    const int h = blockIdx.x;
    const int kh = h / REP;
    const int tid = threadIdx.x;
    const int v = tid & 127;
    const int half_k = tid >> 7;
    const int k0 = half_k * 64;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    float* S_h = S + static_cast<int64_t>(h) * (128 * 128) + k0 * 128 + v;
    float sc[64];
    #pragma unroll 4
    for (int i = 0; i < 64; ++i) {
        sc[i] = S_h[i * 128];
    }

    float qkv = (half_k == 0)
        ? bf16_to_f32(conv_out[kh * 128 + v])
        : bf16_to_f32(conv_out[KEY_DIM + kh * 128 + v]);
    float s2 = wave32_sum(qkv * qkv);
    if (lane == 0) s_red[wid] = s2;
    __syncthreads();

    if (half_k == 0) {
        float q_norm = rsqrtf((s_red[0] + s_red[1] + s_red[2] + s_red[3]) + 1e-6f) * 0.08838834764831845f;
        s_q[v] = qkv * q_norm;
    } else {
        float k_norm = rsqrtf((s_red[4] + s_red[5] + s_red[6] + s_red[7]) + 1e-6f);
        s_k[v] = qkv * k_norm;
    }
    __syncthreads();

    float b_raw = bf16_to_f32(b_bf16[h]);
    float a_raw = bf16_to_f32(a_bf16[h]) + dt_bias[h];
    float sp = (a_raw > 20.0f) ? a_raw : logf(1.0f + __expf(a_raw));
    float dec_t = __expf(a_exp_neg[h] * sp);
    float beta_t = 1.0f / (1.0f + __expf(-b_raw));
    float v_t = bf16_to_f32(conv_out[2 * KEY_DIM + h * 128 + v]);

    float kv_part = 0.0f;
    #pragma unroll 4
    for (int i = 0; i < 64; ++i) {
        kv_part = fmaf(sc[i], s_k[k0 + i], kv_part);
    }
    s_kv[half_k][v] = kv_part;
    __syncthreads();

    float kv_mem = (s_kv[0][v] + s_kv[1][v]) * dec_t;
    float delta = (v_t - kv_mem) * beta_t;

    float out_part = 0.0f;
    #pragma unroll 4
    for (int i = 0; i < 64; ++i) {
        float sv = fmaf(sc[i], dec_t, s_k[k0 + i] * delta);
        S_h[i * 128] = sv;
        out_part = fmaf(sv, s_q[k0 + i], out_part);
    }
    s_out[half_k][v] = out_part;
    __syncthreads();

    float out_v = 0.0f;
    if (half_k == 0) {
        out_v = s_out[0][v] + s_out[1][v];
        float o2 = wave32_sum(out_v * out_v);
        if (lane == 0) s_red[wid] = o2;
    }
    __syncthreads();

    if (half_k == 0) {
        float inv_rms = rsqrtf((s_red[0] + s_red[1] + s_red[2] + s_red[3]) * (1.0f / 128.0f) + eps);
        float o_norm = bf16_to_f32(f32_to_bf16(out_v * inv_rms));
        float zv = bf16_to_f32(z_bf16[h * 128 + v]);
        float sig = 1.0f / (1.0f + __expf(-zv));
        float gate = GATE_SIGMOID ? sig : (zv * sig);
        out_core[h * 128 + v] = f32_to_bf16(o_norm * norm_w[v] * gate);
    }
}

__global__ void gdn_conv1d_silu_tk_kernel(
    uint16_t* __restrict__ conv_buf,       // [3, D] bf16
    uint16_t* __restrict__ conv_hist,      // optional [T, 3, D] bf16
    const uint16_t* __restrict__ qkv_new,  // [T, D] bf16
    const uint16_t* __restrict__ w_conv_t, // [4, D] bf16
    uint16_t* __restrict__ conv_out,       // [T, D] bf16
    int T, int D
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= D) return;
    uint16_t c0 = conv_buf[i];
    uint16_t c1 = conv_buf[D + i];
    uint16_t c2 = conv_buf[2 * D + i];
    float w0 = bf16_to_f32(w_conv_t[i]);
    float w1 = bf16_to_f32(w_conv_t[D + i]);
    float w2 = bf16_to_f32(w_conv_t[2 * D + i]);
    float w3 = bf16_to_f32(w_conv_t[3 * D + i]);
    for (int t = 0; t < T; ++t) {
        uint16_t c3 = qkv_new[static_cast<int64_t>(t) * D + i];
        float acc = bf16_to_f32(c0) * w0 + bf16_to_f32(c1) * w1
                  + bf16_to_f32(c2) * w2 + bf16_to_f32(c3) * w3;
        conv_out[static_cast<int64_t>(t) * D + i] = f32_to_bf16(acc / (1.0f + __expf(-acc)));
        c0 = c1; c1 = c2; c2 = c3;
        if (conv_hist != nullptr) {
            uint16_t* hb = conv_hist + static_cast<int64_t>(t) * (3 * D) + i;
            hb[0] = c0; hb[D] = c1; hb[2 * D] = c2;
        }
    }
    conv_buf[i] = c0;
    conv_buf[D + i] = c1;
    conv_buf[2 * D + i] = c2;
}

template <bool GATE_SIGMOID>
__global__ void gdn_step_rmsnorm_tk_kernel(
    const uint16_t* __restrict__ conv_out,  // [T, QKV_DIM] bf16
    const uint16_t* __restrict__ z_bf16,    // [T, VAL_DIM] bf16
    const uint16_t* __restrict__ b_bf16,    // [T, N_VH] bf16
    const uint16_t* __restrict__ a_bf16,    // [T, N_VH] bf16
    const float* __restrict__ a_exp_neg,    // [N_VH] fp32
    const float* __restrict__ dt_bias,      // [N_VH] fp32
    const float* __restrict__ norm_w,       // [128] fp32
    float* __restrict__ S,                  // [N_VH, 128, 128] fp32
    float* __restrict__ S_hist,             // optional [T, N_VH, 128, 128] fp32
    uint16_t* __restrict__ out_core,        // [T, VAL_DIM] bf16
    float eps, int T, int KEY_DIM, int VAL_DIM, int QKV_DIM, int N_VH, int REP
) {
    // 256 threads (8 Wave32 waves) per head: S stays 100% in registers across all T steps!
    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ float s_kv[2][128];
    __shared__ float s_out[2][128];
    __shared__ float s_red[8];

    const int h = blockIdx.x;
    const int kh = h / REP;
    const int tid = threadIdx.x;
    const int v = tid & 127;
    const int half_k = tid >> 7;
    const int k0 = half_k * 64;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    float* S_h = S + static_cast<int64_t>(h) * (128 * 128) + k0 * 128 + v;
    float sc[64];
    #pragma unroll 4
    for (int i = 0; i < 64; ++i) {
        sc[i] = S_h[i * 128];
    }

    const float a_neg = a_exp_neg[h];
    const float dt_b = dt_bias[h];
    const float nw = norm_w[v];

    for (int t = 0; t < T; ++t) {
        const uint16_t* co = conv_out + static_cast<int64_t>(t) * QKV_DIM;
        float qkv = (half_k == 0)
            ? bf16_to_f32(co[kh * 128 + v])
            : bf16_to_f32(co[KEY_DIM + kh * 128 + v]);
        float s2 = wave32_sum(qkv * qkv);
        if (lane == 0) s_red[wid] = s2;
        __syncthreads();

        if (half_k == 0) {
            float q_norm = rsqrtf((s_red[0] + s_red[1] + s_red[2] + s_red[3]) + 1e-6f) * 0.08838834764831845f;
            s_q[v] = qkv * q_norm;
        } else {
            float k_norm = rsqrtf((s_red[4] + s_red[5] + s_red[6] + s_red[7]) + 1e-6f);
            s_k[v] = qkv * k_norm;
        }
        __syncthreads();

        float b_raw = bf16_to_f32(b_bf16[static_cast<int64_t>(t) * N_VH + h]);
        float a_raw = bf16_to_f32(a_bf16[static_cast<int64_t>(t) * N_VH + h]) + dt_b;
        float sp = (a_raw > 20.0f) ? a_raw : logf(1.0f + __expf(a_raw));
        float dec_t = __expf(a_neg * sp);
        float beta_t = 1.0f / (1.0f + __expf(-b_raw));
        float v_t = bf16_to_f32(co[2 * KEY_DIM + h * 128 + v]);

        float kv_part = 0.0f;
        #pragma unroll 4
        for (int i = 0; i < 64; ++i) {
            kv_part = fmaf(sc[i], s_k[k0 + i], kv_part);
        }
        s_kv[half_k][v] = kv_part;
        __syncthreads();

        float kv_mem = (s_kv[0][v] + s_kv[1][v]) * dec_t;
        float delta = (v_t - kv_mem) * beta_t;

        float out_part = 0.0f;
        float* Sh_t = (S_hist != nullptr)
            ? (S_hist + (static_cast<int64_t>(t) * N_VH + h) * (128 * 128) + k0 * 128 + v)
            : nullptr;
        #pragma unroll 4
        for (int i = 0; i < 64; ++i) {
            float sv = fmaf(sc[i], dec_t, s_k[k0 + i] * delta);
            sc[i] = sv;
            if (Sh_t != nullptr) __builtin_nontemporal_store(sv, &Sh_t[i * 128]);
            out_part = fmaf(sv, s_q[k0 + i], out_part);
        }
        s_out[half_k][v] = out_part;
        __syncthreads();

        float out_v = 0.0f;
        if (half_k == 0) {
            out_v = s_out[0][v] + s_out[1][v];
            float o2 = wave32_sum(out_v * out_v);
            if (lane == 0) s_red[wid] = o2;
        }
        __syncthreads();

        if (half_k == 0) {
            float inv_rms = rsqrtf((s_red[0] + s_red[1] + s_red[2] + s_red[3]) * (1.0f / 128.0f) + eps);
            float o_norm = bf16_to_f32(f32_to_bf16(out_v * inv_rms));
            float zv = bf16_to_f32(z_bf16[static_cast<int64_t>(t) * VAL_DIM + h * 128 + v]);
            float sig = 1.0f / (1.0f + __expf(-zv));
            float gate = GATE_SIGMOID ? sig : (zv * sig);
            out_core[static_cast<int64_t>(t) * VAL_DIM + h * 128 + v] = f32_to_bf16(o_norm * nw * gate);
        }
        if (t + 1 < T) __syncthreads();
    }

    #pragma unroll 4
    for (int i = 0; i < 64; ++i) {
        S_h[i * 128] = sc[i];
    }
}

// -----------------------------------------------------------------------------
// 7. Fused Router + Shared Gate GEMV + Softmax + TopK(8) + Normalize
//    Replaces 8 PyTorch/rocBLAS launches per MoE layer (320 launches/tok!)
// -----------------------------------------------------------------------------
__global__ void router_gemv_f32_kernel(
    const uint16_t* __restrict__ x_bf16, // [H] bf16
    const float* __restrict__ w_f32,     // [257, H] fp32
    float* __restrict__ logits,          // [257] fp32
    int H
) {
    // 2 waves (64 threads) per row -> 514 waves across 64 CUs
    __shared__ float s_part[2];
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const float* w_row = w_f32 + static_cast<int64_t>(row) * H;
    const int half_h = H >> 1;
    const int c0 = wid * half_h + lane * 4;
    const int c1 = (wid + 1) * half_h;
    float acc = 0.0f;
    for (int col = c0; col < c1; col += 128) {
        uint2 xv = *reinterpret_cast<const uint2*>(x_bf16 + col);
        float4 wv = *reinterpret_cast<const float4*>(w_row + col);
        acc = fmaf(bf16_to_f32(xv.x & 0xFFFFu), wv.x, acc);
        acc = fmaf(bf16_to_f32(xv.x >> 16),     wv.y, acc);
        acc = fmaf(bf16_to_f32(xv.y & 0xFFFFu), wv.z, acc);
        acc = fmaf(bf16_to_f32(xv.y >> 16),     wv.w, acc);
    }
    float s = wave32_sum(acc);
    if (lane == 0) s_part[wid] = s;
    __syncthreads();
    if (tid == 0) logits[row] = s_part[0] + s_part[1];
}

template <int T_ACT>
__global__ void router_gemv_bf16_tk_kernel(
    const uint16_t* __restrict__ x_bf16, // [T_ACT, H] bf16
    const uint16_t* __restrict__ w_bf16, // [257, H] bf16
    float* __restrict__ logits,          // [T_ACT, 257] fp32
    int H
) {
    __shared__ float s_part[T_ACT][4];
    const int row = blockIdx.x;
    const int tid = threadIdx.x; // 128 threads = 4 waves x 32 lanes x 16 weights = 2048 weights/step
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const uint16_t* w_row = w_bf16 + static_cast<int64_t>(row) * H;
    float acc[T_ACT];
    #pragma unroll
    for (int t = 0; t < T_ACT; ++t) acc[t] = 0.0f;

    for (int col = tid * 16; col < H; col += 2048) {
        int4 wv0 = load_nt_i4(w_row + col);
        int4 wv1 = load_nt_i4(w_row + col + 8);
        float w[16];
        w[0]  = bf16_to_f32(static_cast<uint32_t>(wv0.x) & 0xFFFFu); w[1]  = bf16_to_f32(static_cast<uint32_t>(wv0.x) >> 16);
        w[2]  = bf16_to_f32(static_cast<uint32_t>(wv0.y) & 0xFFFFu); w[3]  = bf16_to_f32(static_cast<uint32_t>(wv0.y) >> 16);
        w[4]  = bf16_to_f32(static_cast<uint32_t>(wv0.z) & 0xFFFFu); w[5]  = bf16_to_f32(static_cast<uint32_t>(wv0.z) >> 16);
        w[6]  = bf16_to_f32(static_cast<uint32_t>(wv0.w) & 0xFFFFu); w[7]  = bf16_to_f32(static_cast<uint32_t>(wv0.w) >> 16);
        w[8]  = bf16_to_f32(static_cast<uint32_t>(wv1.x) & 0xFFFFu); w[9]  = bf16_to_f32(static_cast<uint32_t>(wv1.x) >> 16);
        w[10] = bf16_to_f32(static_cast<uint32_t>(wv1.y) & 0xFFFFu); w[11] = bf16_to_f32(static_cast<uint32_t>(wv1.y) >> 16);
        w[12] = bf16_to_f32(static_cast<uint32_t>(wv1.z) & 0xFFFFu); w[13] = bf16_to_f32(static_cast<uint32_t>(wv1.z) >> 16);
        w[14] = bf16_to_f32(static_cast<uint32_t>(wv1.w) & 0xFFFFu); w[15] = bf16_to_f32(static_cast<uint32_t>(wv1.w) >> 16);
        #pragma unroll
        for (int t = 0; t < T_ACT; ++t) {
            const uint4 xv0 = *reinterpret_cast<const uint4*>(x_bf16 + static_cast<int64_t>(t) * H + col);
            const uint4 xv1 = *reinterpret_cast<const uint4*>(x_bf16 + static_cast<int64_t>(t) * H + col + 8);
            float a0 = fmaf(bf16_to_f32(xv0.x & 0xFFFFu), w[0],  bf16_to_f32(xv0.x >> 16) * w[1]);
            float a1 = fmaf(bf16_to_f32(xv0.y & 0xFFFFu), w[2],  bf16_to_f32(xv0.y >> 16) * w[3]);
            float a2 = fmaf(bf16_to_f32(xv0.z & 0xFFFFu), w[4],  bf16_to_f32(xv0.z >> 16) * w[5]);
            float a3 = fmaf(bf16_to_f32(xv0.w & 0xFFFFu), w[6],  bf16_to_f32(xv0.w >> 16) * w[7]);
            a0 = fmaf(bf16_to_f32(xv1.x & 0xFFFFu), w[8],  fmaf(bf16_to_f32(xv1.x >> 16), w[9],  a0));
            a1 = fmaf(bf16_to_f32(xv1.y & 0xFFFFu), w[10], fmaf(bf16_to_f32(xv1.y >> 16), w[11], a1));
            a2 = fmaf(bf16_to_f32(xv1.z & 0xFFFFu), w[12], fmaf(bf16_to_f32(xv1.z >> 16), w[13], a2));
            a3 = fmaf(bf16_to_f32(xv1.w & 0xFFFFu), w[14], fmaf(bf16_to_f32(xv1.w >> 16), w[15], a3));
            acc[t] += (a0 + a1) + (a2 + a3);
        }
    }
    #pragma unroll
    for (int t = 0; t < T_ACT; ++t) {
        float s = wave32_sum(acc[t]);
        if (lane == 0) s_part[t][wid] = s;
    }
    __syncthreads();
    if (tid < T_ACT) {
        logits[tid * 257 + row] = (s_part[tid][0] + s_part[tid][1]) + (s_part[tid][2] + s_part[tid][3]);
    }
}

__global__ void router_softmax_topk8_kernel(
    const float* __restrict__ logits,  // [T, 257] fp32
    uint16_t* __restrict__ topk_w,     // [T, 8] bf16
    int32_t* __restrict__ topk_idx,    // [T, 8] int32
    uint16_t* __restrict__ sh_sig      // [T, 1] bf16
) {
    __shared__ float s_red[2][8];
    __shared__ int32_t s_idx[2][8];
    const int t = blockIdx.x;
    const int tid = threadIdx.x; // 0..255
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const float* lrow = logits + static_cast<int64_t>(t) * 257;

    float v = lrow[tid];
    float wm = v;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) wm = fmaxf(wm, __shfl_down(wm, off, 32));
    if (lane == 0) s_red[0][wid] = wm;
    __syncthreads();
    float bmax = s_red[0][0];
    #pragma unroll
    for (int i = 1; i < 8; ++i) bmax = fmaxf(bmax, s_red[0][i]);

    float e = __expf(v - bmax);
    float ws = wave32_sum(e);
    if (lane == 0) s_red[1][wid] = ws;
    __syncthreads();
    float bsum = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) bsum += s_red[1][i];
    float val = e / bsum;

    float my_top_v = 0.0f;
    int my_top_i = 0;

    // 8 rounds of 256-thread parallel Wave32 argmax (double-buffered LDS: 1 sync/round!)
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int buf = k & 1;
        float bv = val;
        int bi = tid;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_down(bv, off, 32);
            int oi = __shfl_down(bi, off, 32);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) {
            s_red[buf][wid] = bv;
            s_idx[buf][wid] = bi;
        }
        __syncthreads();
        float gv = s_red[buf][0];
        int gi = s_idx[buf][0];
        #pragma unroll
        for (int i = 1; i < 8; ++i) {
            float ov = s_red[buf][i];
            int oi = s_idx[buf][i];
            if (ov > gv || (ov == gv && oi < gi)) { gv = ov; gi = oi; }
        }
        if (tid == gi) val = -2.0f;
        if (tid == k) { my_top_v = gv; my_top_i = gi; }
    }

    if (wid == 0) {
        float wv = (lane < 8) ? my_top_v : 0.0f;
        float wsum = wv;
        wsum += __shfl_xor(wsum, 1, 32);
        wsum += __shfl_xor(wsum, 2, 32);
        wsum += __shfl_xor(wsum, 4, 32);
        if (lane < 8) {
            topk_w[static_cast<int64_t>(t) * 8 + lane] = f32_to_bf16(wv / wsum);
            topk_idx[static_cast<int64_t>(t) * 8 + lane] = my_top_i;
        }
        if (lane == 0) {
            float sg = lrow[256];
            sh_sig[t] = f32_to_bf16(1.0f / (1.0f + __expf(-sg)));
        }
    }
}

template <int T_ACT>
__global__ void hc_up_mix_inj_tk_kernel(
    const uint16_t* __restrict__ mix_w,   // [T_ACT, 256] bf16
    const int8_t* __restrict__ w_up_i8,   // [4*H, 256] int8
    const __half* __restrict__ sc_up,     // [4*H] fp16
    const uint16_t* __restrict__ h_norm,  // [T_ACT, 4*H] bf16
    const uint16_t* __restrict__ inj_raw, // [T_ACT, 4] bf16
    uint16_t* __restrict__ mixed_out,     // [T_ACT, H] bf16
    uint16_t* __restrict__ inj_out,       // [T_ACT, 4] bf16
    int H, float inv_c
) {
    __shared__ float s_x[T_ACT][256];
    const int tid = threadIdx.x; // 128 threads = 4 waves
    const int wid = tid >> 5;
    const int lane = tid & 31;

    #pragma unroll
    for (int t = 0; t < T_ACT; ++t) {
        const uint16_t* mt = mix_w + static_cast<int64_t>(t) * 256;
        s_x[t][tid] = bf16_to_f32(mt[tid]);
        s_x[t][tid + 128] = bf16_to_f32(mt[tid + 128]);
    }
    __syncthreads();

    if (blockIdx.x == 0 && tid < T_ACT * 4) {
        float v = bf16_to_f32(inj_raw[tid]) * inv_c;
        inj_out[tid] = f32_to_bf16(2.0f / (1.0f + __expf(-v)));
    }

    const int h = blockIdx.x * 4 + wid;
    if (h >= H) return;

    int2 w0 = load_nt_i2(w_up_i8 + static_cast<int64_t>(0 * H + h) * 256 + lane * 8);
    int2 w1 = load_nt_i2(w_up_i8 + static_cast<int64_t>(1 * H + h) * 256 + lane * 8);
    int2 w2 = load_nt_i2(w_up_i8 + static_cast<int64_t>(2 * H + h) * 256 + lane * 8);
    int2 w3 = load_nt_i2(w_up_i8 + static_cast<int64_t>(3 * H + h) * 256 + lane * 8);
    float sc0 = __half2float(sc_up[0 * H + h]);
    float sc1 = __half2float(sc_up[1 * H + h]);
    float sc2 = __half2float(sc_up[2 * H + h]);
    float sc3 = __half2float(sc_up[3 * H + h]);

    #pragma unroll
    for (int t = 0; t < T_ACT; ++t) {
        const float* xp = s_x[t] + lane * 8;
        float s0 = wave32_sum(dot8_i8_f32(w0, xp));
        float s1 = wave32_sum(dot8_i8_f32(w1, xp));
        float s2 = wave32_sum(dot8_i8_f32(w2, xp));
        float s3 = wave32_sum(dot8_i8_f32(w3, xp));
        if (lane == 0) {
            const uint16_t* hn = h_norm + static_cast<int64_t>(t) * (4 * H);
            float m0 = (1.0f / (1.0f + __expf(-(s0 * sc0)))) * bf16_to_f32(hn[0 * H + h]);
            float m1 = (1.0f / (1.0f + __expf(-(s1 * sc1)))) * bf16_to_f32(hn[1 * H + h]);
            float m2 = (1.0f / (1.0f + __expf(-(s2 * sc2)))) * bf16_to_f32(hn[2 * H + h]);
            float m3 = (1.0f / (1.0f + __expf(-(s3 * sc3)))) * bf16_to_f32(hn[3 * H + h]);
            mixed_out[static_cast<int64_t>(t) * H + h] = f32_to_bf16(((m0 + m1) + (m2 + m3)) * inv_c);
        }
    }
}

// -----------------------------------------------------------------------------
// 9. Fused Q8_0 KV cache write for T=1 decode (replaces 82.8 us PyTorch chain -> ~3 us!)
// -----------------------------------------------------------------------------
__global__ void write_kv_q8_t1_kernel(
    const uint16_t* __restrict__ k_new, // [H_kv, 256] bf16
    const uint16_t* __restrict__ v_new, // [H_kv, 256] bf16
    const int64_t* __restrict__ pos_ptr, // optional [1] int64
    int64_t pos_val,
    int8_t* __restrict__ k_cache,       // [H_kv, cap, 256] int8
    int8_t* __restrict__ v_cache,       // [H_kv, cap, 256] int8
    __half* __restrict__ k_scale,       // [H_kv, cap, 8] fp16
    __half* __restrict__ v_scale,       // [H_kv, cap, 8] fp16
    int H_kv, int cap
) {
    // 2 * H_kv blocks of 256 threads (8 Wave32 waves = 8 groups of 32)
    const int blk = blockIdx.x;
    const bool is_v = blk >= H_kv;
    const int h = is_v ? (blk - H_kv) : blk;
    const int tid = threadIdx.x; // 0..255
    const int g = tid >> 5;      // 0..7
    const int lane = tid & 31;   // 0..31

    int64_t pos = (pos_ptr != nullptr) ? pos_ptr[0] : pos_val;
    const uint16_t* src = (is_v ? v_new : k_new) + static_cast<int64_t>(h) * 256;
    float x = bf16_to_f32(src[tid]);
    float amax = fabsf(x);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffull, amax, off));
    float sc = fmaxf(amax, 1e-8f) * (1.0f / 127.0f);
    float qf = rintf(x / sc);
    qf = fminf(fmaxf(qf, -127.0f), 127.0f);

    int8_t* dst = (is_v ? v_cache : k_cache) + (static_cast<int64_t>(h) * cap + pos) * 256;
    dst[tid] = static_cast<int8_t>(static_cast<int>(qf));
    if (lane == 0) {
        __half* dsc = (is_v ? v_scale : k_scale) + (static_cast<int64_t>(h) * cap + pos) * 8;
        dsc[g] = __float2half(sc);
    }
}

// -----------------------------------------------------------------------------
// 10. Wave32 FlashDecoding Dense Q8_0 Attention for T=1 (replaces 150 us Triton -> ~15 us!)
//     16 query heads x 8 splits = 128 waves; each lane holds 8 contiguous dims (D=256).
// -----------------------------------------------------------------------------
constexpr int ATTN_SPLITS = 8;

__global__ void dense_q8_attn_split_t1_kernel(
    const uint16_t* __restrict__ q_bf16, // [16, 256] bf16
    const int8_t* __restrict__ k_buf,    // [H_kv, cap, 256] int8
    const int8_t* __restrict__ v_buf,    // [H_kv, cap, 256] int8
    const __half* __restrict__ k_sc,     // [H_kv, cap, 8] fp16
    const __half* __restrict__ v_sc,     // [H_kv, cap, 8] fp16
    const int32_t* __restrict__ pos_ptr, // [1] int32
    float* __restrict__ m_part,          // [16, ATTN_SPLITS] fp32
    float* __restrict__ l_part,          // [16, ATTN_SPLITS] fp32
    float* __restrict__ o_part,          // [16, ATTN_SPLITS, 256] fp32
    float scale, int n_rep, int64_t k_sh, int64_t k_sn, int64_t ks_sh, int64_t ks_sn, int cap
) {
    const int qh = blockIdx.x;
    const int sp = blockIdx.y;
    const int lane = threadIdx.x; // 0..31 -> dims [lane*8 .. lane*8+7], group g = lane >> 2
    const int kvh = qh / n_rep;
    const int g = lane >> 2;
    const int pos = min(pos_ptr[0], cap - 1);

    // Load Q[qh, lane*8..lane*8+7] into registers once
    const uint4 qv = *reinterpret_cast<const uint4*>(q_bf16 + static_cast<int64_t>(qh) * 256 + lane * 8);
    float q0 = bf16_to_f32(qv.x & 0xFFFFu), q1 = bf16_to_f32(qv.x >> 16);
    float q2 = bf16_to_f32(qv.y & 0xFFFFu), q3 = bf16_to_f32(qv.y >> 16);
    float q4 = bf16_to_f32(qv.z & 0xFFFFu), q5 = bf16_to_f32(qv.z >> 16);
    float q6 = bf16_to_f32(qv.w & 0xFFFFu), q7 = bf16_to_f32(qv.w >> 16);

    float m_i = -1.0e30f;
    float l_i = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    float o4 = 0.0f, o5 = 0.0f, o6 = 0.0f, o7 = 0.0f;

    const int8_t* kb_h = k_buf + static_cast<int64_t>(kvh) * k_sh + lane * 8;
    const int8_t* vb_h = v_buf + static_cast<int64_t>(kvh) * k_sh + lane * 8;
    const __half* ks_h = k_sc + static_cast<int64_t>(kvh) * ks_sh + g;
    const __half* vs_h = v_sc + static_cast<int64_t>(kvh) * ks_sh + g;

    for (int t = sp; t <= pos; t += ATTN_SPLITS) {
        int2 kw = *reinterpret_cast<const int2*>(kb_h + static_cast<int64_t>(t) * k_sn);
        float ksc = __half2float(ks_h[static_cast<int64_t>(t) * ks_sn]);
        uint32_t u0 = static_cast<uint32_t>(kw.x), u1 = static_cast<uint32_t>(kw.y);
        float dot = (static_cast<float>(static_cast<int8_t>(u0 & 0xFFu)) * q0
                  +  static_cast<float>(static_cast<int8_t>((u0 >> 8) & 0xFFu)) * q1
                  +  static_cast<float>(static_cast<int8_t>((u0 >> 16) & 0xFFu)) * q2
                  +  static_cast<float>(static_cast<int8_t>(u0 >> 24)) * q3
                  +  static_cast<float>(static_cast<int8_t>(u1 & 0xFFu)) * q4
                  +  static_cast<float>(static_cast<int8_t>((u1 >> 8) & 0xFFu)) * q5
                  +  static_cast<float>(static_cast<int8_t>((u1 >> 16) & 0xFFu)) * q6
                  +  static_cast<float>(static_cast<int8_t>(u1 >> 24)) * q7) * ksc;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffull, dot, off);
        float score = dot * scale;
        float m_new = fmaxf(m_i, score);
        float alpha = __expf(m_i - m_new);
        float p = __expf(score - m_new);
        l_i = l_i * alpha + p;
        m_i = m_new;

        int2 vw = *reinterpret_cast<const int2*>(vb_h + static_cast<int64_t>(t) * k_sn);
        float pv = p * __half2float(vs_h[static_cast<int64_t>(t) * ks_sn]);
        uint32_t v0 = static_cast<uint32_t>(vw.x), v1 = static_cast<uint32_t>(vw.y);
        o0 = fmaf(o0, alpha, pv * static_cast<float>(static_cast<int8_t>(v0 & 0xFFu)));
        o1 = fmaf(o1, alpha, pv * static_cast<float>(static_cast<int8_t>((v0 >> 8) & 0xFFu)));
        o2 = fmaf(o2, alpha, pv * static_cast<float>(static_cast<int8_t>((v0 >> 16) & 0xFFu)));
        o3 = fmaf(o3, alpha, pv * static_cast<float>(static_cast<int8_t>(v0 >> 24)));
        o4 = fmaf(o4, alpha, pv * static_cast<float>(static_cast<int8_t>(v1 & 0xFFu)));
        o5 = fmaf(o5, alpha, pv * static_cast<float>(static_cast<int8_t>((v1 >> 8) & 0xFFu)));
        o6 = fmaf(o6, alpha, pv * static_cast<float>(static_cast<int8_t>((v1 >> 16) & 0xFFu)));
        o7 = fmaf(o7, alpha, pv * static_cast<float>(static_cast<int8_t>(v1 >> 24)));
    }

    int idx = qh * ATTN_SPLITS + sp;
    if (lane == 0) {
        m_part[idx] = m_i;
        l_part[idx] = l_i;
    }
    float* op = o_part + static_cast<int64_t>(idx) * 256 + lane * 8;
    op[0] = o0; op[1] = o1; op[2] = o2; op[3] = o3;
    op[4] = o4; op[5] = o5; op[6] = o6; op[7] = o7;
}

__global__ void dense_q8_attn_reduce_t1_kernel(
    const float* __restrict__ m_part, // [16, ATTN_SPLITS]
    const float* __restrict__ l_part, // [16, ATTN_SPLITS]
    const float* __restrict__ o_part, // [16, ATTN_SPLITS, 256]
    uint16_t* __restrict__ out_bf16   // [16, 256] bf16
) {
    const int qh = blockIdx.x;
    const int d = threadIdx.x; // 0..255
    float gm = -1.0e30f;
    #pragma unroll
    for (int s = 0; s < ATTN_SPLITS; ++s) {
        if (l_part[qh * ATTN_SPLITS + s] > 0.0f) gm = fmaxf(gm, m_part[qh * ATTN_SPLITS + s]);
    }
    float gl = 0.0f;
    float acc = 0.0f;
    #pragma unroll
    for (int s = 0; s < ATTN_SPLITS; ++s) {
        float l = l_part[qh * ATTN_SPLITS + s];
        if (l > 0.0f) {
            float w = __expf(m_part[qh * ATTN_SPLITS + s] - gm);
            gl += l * w;
            acc = fmaf(o_part[(qh * ATTN_SPLITS + s) * 256 + d], w, acc);
        }
    }
    float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
    out_bf16[qh * 256 + d] = f32_to_bf16(acc * inv_l);
}

// -----------------------------------------------------------------------------
// 11. Fused Q4_0 KV cache write for T=1 (dynamic/static) & T>1 prefill
// -----------------------------------------------------------------------------
__global__ void write_kv_q4_kernel(
    const uint16_t* __restrict__ k_new, // [H_kv, T, 256] bf16
    const uint16_t* __restrict__ v_new, // [H_kv, T, 256] bf16
    const int64_t* __restrict__ pos_ptr, // optional [T] int64
    int64_t start_pos,
    uint8_t* __restrict__ k_cache,      // [H_kv, cap, 128] uint8
    uint8_t* __restrict__ v_cache,      // [H_kv, cap, 128] uint8
    __half* __restrict__ k_scale,       // [H_kv, cap, 8] fp16
    __half* __restrict__ v_scale,       // [H_kv, cap, 8] fp16
    int H_kv, int T, int cap
) {
    const int t = blockIdx.x;
    const int blk = blockIdx.y;
    const bool is_v = blk >= H_kv;
    const int h = is_v ? (blk - H_kv) : blk;
    const int tid = threadIdx.x; // 0..255
    const int g = tid >> 5;      // 0..7
    const int lane = tid & 31;   // 0..31

    int64_t pos = (pos_ptr != nullptr) ? pos_ptr[t] : (start_pos + t);
    const uint16_t* src = (is_v ? v_new : k_new) + (static_cast<int64_t>(h) * T + t) * 256;
    float x = bf16_to_f32(src[tid]);
    float amax = fabsf(x);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffull, amax, off));
    float sc = fmaxf(amax, 1e-8f) * (1.0f / 7.0f);
    float qf = rintf(x / sc);
    qf = fminf(fmaxf(qf, -7.0f), 7.0f);
    int qi = static_cast<int>(qf) + 8; // 1..15
    int qi_hi = __shfl_xor_sync(0xffffffffull, qi, 1);

    if ((lane & 1) == 0) {
        uint8_t* dst = (is_v ? v_cache : k_cache) + (static_cast<int64_t>(h) * cap + pos) * 128;
        dst[tid >> 1] = static_cast<uint8_t>((qi & 0xF) | ((qi_hi & 0xF) << 4));
    }
    if (lane == 0) {
        __half* dsc = (is_v ? v_scale : k_scale) + (static_cast<int64_t>(h) * cap + pos) * 8;
        dsc[g] = __float2half(sc);
    }
}

// -----------------------------------------------------------------------------
// 12. Wave32 FlashDecoding Dense Q4_0 Attention for T=1 (D=256)
// -----------------------------------------------------------------------------
__global__ void dense_q4_attn_split_t1_kernel(
    const uint16_t* __restrict__ q_bf16, // [H_q, 256] bf16
    const uint8_t* __restrict__ k_buf,   // [H_kv, cap, 128] uint8
    const uint8_t* __restrict__ v_buf,   // [H_kv, cap, 128] uint8
    const __half* __restrict__ k_sc,     // [H_kv, cap, 8] fp16
    const __half* __restrict__ v_sc,     // [H_kv, cap, 8] fp16
    const int32_t* __restrict__ pos_ptr, // [1] int32
    float* __restrict__ m_part,
    float* __restrict__ l_part,
    float* __restrict__ o_part,
    float scale, int n_rep, int64_t k_sh, int64_t k_sn, int64_t ks_sh, int64_t ks_sn, int cap
) {
    const int qh = blockIdx.x;
    const int sp = blockIdx.y;
    const int lane = threadIdx.x; // 0..31 -> dims [lane*8 .. lane*8+7], 4 packed bytes
    const int kvh = qh / n_rep;
    const int g = lane >> 2;
    const int pos = min(pos_ptr[0], cap - 1);

    const uint4 qv = *reinterpret_cast<const uint4*>(q_bf16 + static_cast<int64_t>(qh) * 256 + lane * 8);
    float q0 = bf16_to_f32(qv.x & 0xFFFFu), q1 = bf16_to_f32(qv.x >> 16);
    float q2 = bf16_to_f32(qv.y & 0xFFFFu), q3 = bf16_to_f32(qv.y >> 16);
    float q4 = bf16_to_f32(qv.z & 0xFFFFu), q5 = bf16_to_f32(qv.z >> 16);
    float q6 = bf16_to_f32(qv.w & 0xFFFFu), q7 = bf16_to_f32(qv.w >> 16);

    float m_i = -1.0e30f;
    float l_i = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    float o4 = 0.0f, o5 = 0.0f, o6 = 0.0f, o7 = 0.0f;

    const uint8_t* kb_h = k_buf + static_cast<int64_t>(kvh) * k_sh + lane * 4;
    const uint8_t* vb_h = v_buf + static_cast<int64_t>(kvh) * k_sh + lane * 4;
    const __half* ks_h = k_sc + static_cast<int64_t>(kvh) * ks_sh + g;
    const __half* vs_h = v_sc + static_cast<int64_t>(kvh) * ks_sh + g;

    for (int t = sp; t <= pos; t += ATTN_SPLITS) {
        uint32_t kw = *reinterpret_cast<const uint32_t*>(kb_h + static_cast<int64_t>(t) * k_sn);
        float ksc = __half2float(ks_h[static_cast<int64_t>(t) * ks_sn]);
        float dot = (static_cast<float>(static_cast<int>((kw      ) & 0xFu) - 8) * q0
                  +  static_cast<float>(static_cast<int>((kw >>  4) & 0xFu) - 8) * q1
                  +  static_cast<float>(static_cast<int>((kw >>  8) & 0xFu) - 8) * q2
                  +  static_cast<float>(static_cast<int>((kw >> 12) & 0xFu) - 8) * q3
                  +  static_cast<float>(static_cast<int>((kw >> 16) & 0xFu) - 8) * q4
                  +  static_cast<float>(static_cast<int>((kw >> 20) & 0xFu) - 8) * q5
                  +  static_cast<float>(static_cast<int>((kw >> 24) & 0xFu) - 8) * q6
                  +  static_cast<float>(static_cast<int>((kw >> 28) & 0xFu) - 8) * q7) * ksc;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffull, dot, off);
        float score = dot * scale;
        float m_new = fmaxf(m_i, score);
        float alpha = __expf(m_i - m_new);
        float p = __expf(score - m_new);
        l_i = l_i * alpha + p;
        m_i = m_new;

        uint32_t vw = *reinterpret_cast<const uint32_t*>(vb_h + static_cast<int64_t>(t) * k_sn);
        float pv = p * __half2float(vs_h[static_cast<int64_t>(t) * ks_sn]);
        o0 = fmaf(o0, alpha, pv * static_cast<float>(static_cast<int>((vw      ) & 0xFu) - 8));
        o1 = fmaf(o1, alpha, pv * static_cast<float>(static_cast<int>((vw >>  4) & 0xFu) - 8));
        o2 = fmaf(o2, alpha, pv * static_cast<float>(static_cast<int>((vw >>  8) & 0xFu) - 8));
        o3 = fmaf(o3, alpha, pv * static_cast<float>(static_cast<int>((vw >> 12) & 0xFu) - 8));
        o4 = fmaf(o4, alpha, pv * static_cast<float>(static_cast<int>((vw >> 16) & 0xFu) - 8));
        o5 = fmaf(o5, alpha, pv * static_cast<float>(static_cast<int>((vw >> 20) & 0xFu) - 8));
        o6 = fmaf(o6, alpha, pv * static_cast<float>(static_cast<int>((vw >> 24) & 0xFu) - 8));
        o7 = fmaf(o7, alpha, pv * static_cast<float>(static_cast<int>((vw >> 28) & 0xFu) - 8));
    }

    int idx = qh * ATTN_SPLITS + sp;
    if (lane == 0) {
        m_part[idx] = m_i;
        l_part[idx] = l_i;
    }
    float* op = o_part + static_cast<int64_t>(idx) * 256 + lane * 8;
    op[0] = o0; op[1] = o1; op[2] = o2; op[3] = o3;
    op[4] = o4; op[5] = o5; op[6] = o6; op[7] = o7;
}

// -----------------------------------------------------------------------------
// 13. Cooperative 8-Wave GQA QSA Sparse Attention (Q4_0 / Q8_0, D=256, GS=4, N_REP=8)
//     Handles BOTH T=1..6 FlashDecoding (NUM_SPLITS=16) AND T>6 Prefill (NUM_SPLITS=1)!
//     All 8 query heads per KV head share 1 coalesced LDS load of each 4-token group.
// -----------------------------------------------------------------------------
constexpr int QSA_SPLITS = 16;

template<int KV_MODE, int NUM_SPLITS>
__global__ void qsa_sparse_gqa8_kernel(
    const uint16_t* __restrict__ q_bf16, // [H_q, T, 256] bf16
    const uint8_t* __restrict__ k_buf,   // [H_kv, cap, D_bytes]
    const uint8_t* __restrict__ v_buf,   // [H_kv, cap, D_bytes]
    const __half* __restrict__ k_sc,     // [H_kv, cap, 8] fp16
    const __half* __restrict__ v_sc,     // [H_kv, cap, 8] fp16
    const int32_t* __restrict__ top_g,   // [T, G] int32
    const int32_t* __restrict__ pos_ptr, // [T] int32
    float* __restrict__ m_part,          // [H_q, T, NUM_SPLITS] (only when NUM_SPLITS > 1)
    float* __restrict__ l_part,
    float* __restrict__ o_part,          // [H_q, T, NUM_SPLITS, 256]
    uint16_t* __restrict__ out_bf16,     // [H_q, T, 256] (only when NUM_SPLITS == 1)
    float scale, int G, int T, int cap,
    int64_t k_sh, int64_t k_sn, int64_t ks_sh, int64_t ks_sn, int64_t g_st
) {
    const int kvh = blockIdx.x;
    const int t = blockIdx.y;
    const int sp = (NUM_SPLITS > 1) ? blockIdx.z : 0;
    const int tid = threadIdx.x; // 0..255 = 8 waves
    const int r = tid >> 5;      // 0..7 (query head within GQA group)
    const int lane = tid & 31;   // 0..31 -> dims [lane*8 .. lane*8+7]
    const int qh = kvh * 8 + r;
    const int g = lane >> 2;

    const int pos = pos_ptr[t];
    const int comp_g = (pos + 1) >> 2;
    const int n_tail = (pos + 1) & 3;
    const int tail0 = comp_g << 2;

    const float sc_log2 = scale * 1.4426950408889634f;
    const uint4 qv = *reinterpret_cast<const uint4*>(
        q_bf16 + (static_cast<int64_t>(qh) * T + t) * 256 + lane * 8);
    const float q0 = bf16_to_f32(qv.x & 0xFFFFu) * sc_log2, q1 = bf16_to_f32(qv.x >> 16) * sc_log2;
    const float q2 = bf16_to_f32(qv.y & 0xFFFFu) * sc_log2, q3 = bf16_to_f32(qv.y >> 16) * sc_log2;
    const float q4 = bf16_to_f32(qv.z & 0xFFFFu) * sc_log2, q5 = bf16_to_f32(qv.z >> 16) * sc_log2;
    const float q6 = bf16_to_f32(qv.w & 0xFFFFu) * sc_log2, q7 = bf16_to_f32(qv.w >> 16) * sc_log2;

    float m_i = -1.0e30f;
    float l_i = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    float o4 = 0.0f, o5 = 0.0f, o6 = 0.0f, o7 = 0.0f;

    __shared__ uint32_t s_k4[8][32];
    __shared__ uint32_t s_v4[8][32];
    __shared__ int2 s_k8[8][32];
    __shared__ int2 s_v8[8][32];
    __shared__ __half s_ks[8][8];
    __shared__ __half s_vs[8][8];

    const uint8_t* kb_h = k_buf + static_cast<int64_t>(kvh) * k_sh;
    const uint8_t* vb_h = v_buf + static_cast<int64_t>(kvh) * k_sh;
    const __half* ks_h = k_sc + static_cast<int64_t>(kvh) * ks_sh;
    const __half* vs_h = v_sc + static_cast<int64_t>(kvh) * ks_sh;
    const int32_t* tg_row = top_g + static_cast<int64_t>(t) * g_st;

    auto process_tok = [&](int j) {
        float dot = 0.0f;
        float ksc = __half2float(s_ks[j][g]);
        if constexpr (KV_MODE == 2) {
            uint32_t kw = s_k4[j][lane];
            dot = (static_cast<float>(static_cast<int>(kw & 15u) - 8) * q0
                +  static_cast<float>(static_cast<int>((kw >> 4) & 15u) - 8) * q1
                +  static_cast<float>(static_cast<int>((kw >> 8) & 15u) - 8) * q2
                +  static_cast<float>(static_cast<int>((kw >> 12) & 15u) - 8) * q3
                +  static_cast<float>(static_cast<int>((kw >> 16) & 15u) - 8) * q4
                +  static_cast<float>(static_cast<int>((kw >> 20) & 15u) - 8) * q5
                +  static_cast<float>(static_cast<int>((kw >> 24) & 15u) - 8) * q6
                +  static_cast<float>(static_cast<int>((kw >> 28) & 15u) - 8) * q7) * ksc;
        } else {
            int2 kw = s_k8[j][lane];
            uint32_t u0 = static_cast<uint32_t>(kw.x), u1 = static_cast<uint32_t>(kw.y);
            dot = (static_cast<float>(static_cast<int8_t>(u0 & 0xFFu)) * q0
                +  static_cast<float>(static_cast<int8_t>((u0 >> 8) & 0xFFu)) * q1
                +  static_cast<float>(static_cast<int8_t>((u0 >> 16) & 0xFFu)) * q2
                +  static_cast<float>(static_cast<int8_t>(u0 >> 24)) * q3
                +  static_cast<float>(static_cast<int8_t>(u1 & 0xFFu)) * q4
                +  static_cast<float>(static_cast<int8_t>((u1 >> 8) & 0xFFu)) * q5
                +  static_cast<float>(static_cast<int8_t>((u1 >> 16) & 0xFFu)) * q6
                +  static_cast<float>(static_cast<int8_t>(u1 >> 24)) * q7) * ksc;
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffull, dot, off);

        float m_new = fmaxf(m_i, dot);
        float alpha = exp2f(m_i - m_new);
        float p = exp2f(dot - m_new);
        l_i = l_i * alpha + p;
        o0 *= alpha; o1 *= alpha; o2 *= alpha; o3 *= alpha;
        o4 *= alpha; o5 *= alpha; o6 *= alpha; o7 *= alpha;
        m_i = m_new;

        float pv = p * __half2float(s_vs[j][g]);
        if constexpr (KV_MODE == 2) {
            uint32_t vw = s_v4[j][lane];
            o0 = fmaf(pv, static_cast<float>(static_cast<int>(vw & 15u) - 8), o0);
            o1 = fmaf(pv, static_cast<float>(static_cast<int>((vw >> 4) & 15u) - 8), o1);
            o2 = fmaf(pv, static_cast<float>(static_cast<int>((vw >> 8) & 15u) - 8), o2);
            o3 = fmaf(pv, static_cast<float>(static_cast<int>((vw >> 12) & 15u) - 8), o3);
            o4 = fmaf(pv, static_cast<float>(static_cast<int>((vw >> 16) & 15u) - 8), o4);
            o5 = fmaf(pv, static_cast<float>(static_cast<int>((vw >> 20) & 15u) - 8), o5);
            o6 = fmaf(pv, static_cast<float>(static_cast<int>((vw >> 24) & 15u) - 8), o6);
            o7 = fmaf(pv, static_cast<float>(static_cast<int>((vw >> 28) & 15u) - 8), o7);
        } else {
            int2 vw = s_v8[j][lane];
            uint32_t v0 = static_cast<uint32_t>(vw.x), v1 = static_cast<uint32_t>(vw.y);
            o0 = fmaf(pv, static_cast<float>(static_cast<int8_t>(v0 & 0xFFu)), o0);
            o1 = fmaf(pv, static_cast<float>(static_cast<int8_t>((v0 >> 8) & 0xFFu)), o1);
            o2 = fmaf(pv, static_cast<float>(static_cast<int8_t>((v0 >> 16) & 0xFFu)), o2);
            o3 = fmaf(pv, static_cast<float>(static_cast<int8_t>(v0 >> 24)), o3);
            o4 = fmaf(pv, static_cast<float>(static_cast<int8_t>(v1 & 0xFFu)), o4);
            o5 = fmaf(pv, static_cast<float>(static_cast<int8_t>((v1 >> 8) & 0xFFu)), o5);
            o6 = fmaf(pv, static_cast<float>(static_cast<int8_t>((v1 >> 16) & 0xFFu)), o6);
            o7 = fmaf(pv, static_cast<float>(static_cast<int8_t>(v1 >> 24)), o7);
        }
    };

    for (int s = sp; s < G; s += NUM_SPLITS * 2) {
        int gid0 = tg_row[s];
        int s1 = s + NUM_SPLITS;
        int gid1 = (s1 < G) ? tg_row[s1] : -1;
        bool ok0 = (gid0 >= 0 && gid0 < comp_g && (static_cast<int64_t>(gid0) * 4 + 3) < cap);
        bool ok1 = (gid1 >= 0 && gid1 < comp_g && (static_cast<int64_t>(gid1) * 4 + 3) < cap);
        if (!ok0 && !ok1) continue;

        bool my_ok = (r < 4) ? ok0 : ok1;
        int64_t my_tok = (r < 4) ? (static_cast<int64_t>(gid0) * 4 + r)
                                 : (static_cast<int64_t>(gid1) * 4 + (r - 4));
        if (my_ok) {
            if constexpr (KV_MODE == 2) {
                s_k4[r][lane] = *reinterpret_cast<const uint32_t*>(kb_h + my_tok * k_sn + lane * 4);
                s_v4[r][lane] = *reinterpret_cast<const uint32_t*>(vb_h + my_tok * k_sn + lane * 4);
            } else {
                s_k8[r][lane] = *reinterpret_cast<const int2*>(kb_h + my_tok * k_sn + lane * 8);
                s_v8[r][lane] = *reinterpret_cast<const int2*>(vb_h + my_tok * k_sn + lane * 8);
            }
            if (lane < 8) {
                s_ks[r][lane] = ks_h[my_tok * ks_sn + lane];
                s_vs[r][lane] = vs_h[my_tok * ks_sn + lane];
            }
        }
        __syncthreads();
        if (ok0) { process_tok(0); process_tok(1); process_tok(2); process_tok(3); }
        if (ok1) { process_tok(4); process_tok(5); process_tok(6); process_tok(7); }
        __syncthreads();
    }

    if (sp == 0 && n_tail > 0) {
        int64_t tok0 = static_cast<int64_t>(tail0);
        if constexpr (KV_MODE == 2) {
            if (r < n_tail && tok0 + r < cap) {
                s_k4[r][lane] = *reinterpret_cast<const uint32_t*>(kb_h + (tok0 + r) * k_sn + lane * 4);
                s_v4[r][lane] = *reinterpret_cast<const uint32_t*>(vb_h + (tok0 + r) * k_sn + lane * 4);
            }
        } else {
            if (r < n_tail && tok0 + r < cap) {
                s_k8[r][lane] = *reinterpret_cast<const int2*>(kb_h + (tok0 + r) * k_sn + lane * 8);
                s_v8[r][lane] = *reinterpret_cast<const int2*>(vb_h + (tok0 + r) * k_sn + lane * 8);
            }
        }
        if (r < n_tail && tok0 + r < cap && lane < 8) {
            s_ks[r][lane] = ks_h[(tok0 + r) * ks_sn + lane];
            s_vs[r][lane] = vs_h[(tok0 + r) * ks_sn + lane];
        }
        __syncthreads();
        for (int j = 0; j < n_tail; ++j) {
            if (tok0 + j < cap) process_tok(j);
        }
    }

    if constexpr (NUM_SPLITS == 1) {
        float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
        uint16_t* dst = out_bf16 + (static_cast<int64_t>(qh) * T + t) * 256 + lane * 8;
        dst[0] = f32_to_bf16(o0 * inv_l); dst[1] = f32_to_bf16(o1 * inv_l);
        dst[2] = f32_to_bf16(o2 * inv_l); dst[3] = f32_to_bf16(o3 * inv_l);
        dst[4] = f32_to_bf16(o4 * inv_l); dst[5] = f32_to_bf16(o5 * inv_l);
        dst[6] = f32_to_bf16(o6 * inv_l); dst[7] = f32_to_bf16(o7 * inv_l);
    } else {
        int64_t idx = (static_cast<int64_t>(qh) * T + t) * NUM_SPLITS + sp;
        if (lane == 0) {
            m_part[idx] = m_i;
            l_part[idx] = l_i;
        }
        float* op = o_part + idx * 256 + lane * 8;
        op[0] = o0; op[1] = o1; op[2] = o2; op[3] = o3;
        op[4] = o4; op[5] = o5; op[6] = o6; op[7] = o7;
    }
}

__global__ void qsa_sparse_reduce_kernel(
    const float* __restrict__ m_part,
    const float* __restrict__ l_part,
    const float* __restrict__ o_part,
    uint16_t* __restrict__ out_bf16,
    int T
) {
    const int qh = blockIdx.x;
    const int t = blockIdx.y;
    const int d = threadIdx.x; // 0..255
    const int64_t base = (static_cast<int64_t>(qh) * T + t) * QSA_SPLITS;
    float gm = -1.0e30f;
    #pragma unroll
    for (int s = 0; s < QSA_SPLITS; ++s) {
        if (l_part[base + s] > 0.0f) gm = fmaxf(gm, m_part[base + s]);
    }
    float gl = 0.0f;
    float acc = 0.0f;
    #pragma unroll
    for (int s = 0; s < QSA_SPLITS; ++s) {
        float l = l_part[base + s];
        if (l > 0.0f) {
            float w = exp2f(m_part[base + s] - gm);
            gl += l * w;
            acc = fmaf(o_part[(base + s) * 256 + d], w, acc);
        }
    }
    float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
    out_bf16[(static_cast<int64_t>(qh) * T + t) * 256 + d] = f32_to_bf16(acc * inv_l);
}

#if defined(LAMQ_HIP_GFX12)
// 4-wave RDNA 4 Wave32 WMMA QSA Sparse Attention (Q8_0 & Q4_0, H_q/H_kv=8, D=256, GS=4)
// Unpacks each 16-token tile ONCE across 128 threads (1 quant block = 32 dims/thread),
// overlaps V global loads with WMMA_1, shares LDS via union (14.3 KB total), and
// chains WMMA_1(K, Q) directly into WMMA_2(P, V^T) with zero register shuffle.
using fp16x8 = _Float16 __attribute__((ext_vector_type(8)));
using fp32x8 = float __attribute__((ext_vector_type(8)));

template <int KV_MODE>
__global__ void qsa_sparse_wmma_kernel(
    const uint16_t* __restrict__ q_bf16,
    const uint8_t* __restrict__ k_buf,
    const uint8_t* __restrict__ v_buf,
    const __half* __restrict__ k_sc,
    const __half* __restrict__ v_sc,
    const int32_t* __restrict__ top_g,
    const int32_t* __restrict__ pos_ptr,
    uint16_t* __restrict__ out_bf16,
    float scale, int G, int T, int cap,
    int64_t k_sh, int64_t k_sn, int64_t ks_sh, int64_t ks_sn, int64_t g_st
) {
    const int kvh = blockIdx.x;
    const int t = blockIdx.y;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int l_row = lane & 15;
    const int l_k0 = (lane >> 4) * 8;

    const int pos = pos_ptr[t];
    const int comp_g = (pos + 1) >> 2;
    const int n_tail = (pos + 1) & 3;
    const int tail0 = comp_g << 2;

    const float sc_log2 = scale * 1.4426950408889634f;
    fp16x8 q_frag[4];
    if (l_row < 8) {
        const int qh = kvh * 8 + l_row;
        const uint16_t* q_base = q_bf16 + (static_cast<int64_t>(qh) * T + t) * 256 + wid * 64 + l_k0;
        #pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            uint4 qv = *reinterpret_cast<const uint4*>(q_base + kt * 16);
            q_frag[kt][0] = static_cast<_Float16>(bf16_to_f32(qv.x & 0xFFFFu) * sc_log2);
            q_frag[kt][1] = static_cast<_Float16>(bf16_to_f32(qv.x >> 16) * sc_log2);
            q_frag[kt][2] = static_cast<_Float16>(bf16_to_f32(qv.y & 0xFFFFu) * sc_log2);
            q_frag[kt][3] = static_cast<_Float16>(bf16_to_f32(qv.y >> 16) * sc_log2);
            q_frag[kt][4] = static_cast<_Float16>(bf16_to_f32(qv.z & 0xFFFFu) * sc_log2);
            q_frag[kt][5] = static_cast<_Float16>(bf16_to_f32(qv.z >> 16) * sc_log2);
            q_frag[kt][6] = static_cast<_Float16>(bf16_to_f32(qv.w & 0xFFFFu) * sc_log2);
            q_frag[kt][7] = static_cast<_Float16>(bf16_to_f32(qv.w >> 16) * sc_log2);
        }
    } else {
        #pragma unroll
        for (int kt = 0; kt < 4; ++kt) q_frag[kt] = {0,0,0,0,0,0,0,0};
    }

    __shared__ union {
        _Float16 s_k[16][264];
        _Float16 s_vt[256][24];
    } smem;
    __shared__ float s_part[4][16][8];

    float m_i = -1.0e30f;
    float l_i = 0.0f;
    fp32x8 o_acc[4];
    #pragma unroll
    for (int dt = 0; dt < 4; ++dt) o_acc[dt] = {0,0,0,0,0,0,0,0};

    const uint8_t* kb_h = k_buf + static_cast<int64_t>(kvh) * k_sh;
    const uint8_t* vb_h = v_buf + static_cast<int64_t>(kvh) * k_sh;
    const __half* ks_h = k_sc + static_cast<int64_t>(kvh) * ks_sh;
    const __half* vs_h = v_sc + static_cast<int64_t>(kvh) * ks_sh;
    const int32_t* tg_row = top_g + static_cast<int64_t>(t) * g_st;

    const int u_tok = tid >> 3;
    const int u_blk = tid & 7;
    const int u_grp = u_tok >> 2;
    const int u_sub = u_tok & 3;
    const int main_tiles = (G + 3) >> 2;
    const int n_tiles = main_tiles + (n_tail > 0 ? 1 : 0);

    for (int tile = 0; tile < n_tiles; ++tile) {
        uint32_t valid_mask = 0u;
        int64_t my_tok = 0;
        if (tile < main_tiles) {
            int s = tile * 4;
            int gids[4];
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                int sg = s + g;
                int gid = (sg < G) ? tg_row[sg] : -1;
                gids[g] = gid;
                bool ok = (gid >= 0 && gid < comp_g && (static_cast<int64_t>(gid) * 4 + 3) < cap);
                if (ok) valid_mask |= (0xFu << (g * 4));
            }
            if (valid_mask == 0u) continue;
            if ((valid_mask >> u_tok) & 1u) {
                my_tok = static_cast<int64_t>(gids[u_grp]) * 4 + u_sub;
            }
        } else {
            for (int j = 0; j < n_tail; ++j) {
                if (static_cast<int64_t>(tail0) + j < cap) valid_mask |= (1u << j);
            }
            if (valid_mask == 0u) continue;
            if ((valid_mask >> u_tok) & 1u) {
                my_tok = static_cast<int64_t>(tail0) + u_tok;
            }
        }

        bool my_ok = ((valid_mask >> u_tok) & 1u) != 0u;
        uint4 kw0 = {0,0,0,0}, kw1 = {0,0,0,0}, vw0 = {0,0,0,0}, vw1 = {0,0,0,0};
        float ksc = 0.0f, vsc = 0.0f;
        if (my_ok) {
            ksc = __half2float(ks_h[my_tok * ks_sn + u_blk]);
            vsc = __half2float(vs_h[my_tok * ks_sn + u_blk]);
            if constexpr (KV_MODE == 2) {
                kw0 = *reinterpret_cast<const uint4*>(kb_h + my_tok * k_sn + u_blk * 16);
                vw0 = *reinterpret_cast<const uint4*>(vb_h + my_tok * k_sn + u_blk * 16);
            } else {
                kw0 = *reinterpret_cast<const uint4*>(kb_h + my_tok * k_sn + u_blk * 32);
                kw1 = *reinterpret_cast<const uint4*>(kb_h + my_tok * k_sn + u_blk * 32 + 16);
                vw0 = *reinterpret_cast<const uint4*>(vb_h + my_tok * k_sn + u_blk * 32);
                vw1 = *reinterpret_cast<const uint4*>(vb_h + my_tok * k_sn + u_blk * 32 + 16);
            }
        }

        _Float16* kdst = &smem.s_k[u_tok][u_blk * 32];
        if (my_ok) {
            if constexpr (KV_MODE == 2) {
                const uint32_t kwords[4] = {kw0.x, kw0.y, kw0.z, kw0.w};
                #pragma unroll
                for (int w = 0; w < 4; ++w) {
                    uint32_t ku = kwords[w];
                    fp16x8 kh;
                    #pragma unroll
                    for (int b = 0; b < 4; ++b) {
                        uint32_t kb = (ku >> (b * 8)) & 0xFFu;
                        kh[2 * b]     = static_cast<_Float16>((static_cast<int>(kb & 15u) - 8) * ksc);
                        kh[2 * b + 1] = static_cast<_Float16>((static_cast<int>(kb >> 4) - 8) * ksc);
                    }
                    *reinterpret_cast<fp16x8*>(kdst + w * 8) = kh;
                }
            } else {
                const uint32_t kwords[8] = {kw0.x, kw0.y, kw0.z, kw0.w, kw1.x, kw1.y, kw1.z, kw1.w};
                #pragma unroll
                for (int w = 0; w < 4; ++w) {
                    uint32_t u0 = kwords[2 * w], u1 = kwords[2 * w + 1];
                    fp16x8 kh;
                    kh[0] = static_cast<_Float16>(static_cast<float>(static_cast<int8_t>(u0 & 0xFFu)) * ksc);
                    kh[1] = static_cast<_Float16>(static_cast<float>(static_cast<int8_t>((u0 >> 8) & 0xFFu)) * ksc);
                    kh[2] = static_cast<_Float16>(static_cast<float>(static_cast<int8_t>((u0 >> 16) & 0xFFu)) * ksc);
                    kh[3] = static_cast<_Float16>(static_cast<float>(static_cast<int8_t>(u0 >> 24)) * ksc);
                    kh[4] = static_cast<_Float16>(static_cast<float>(static_cast<int8_t>(u1 & 0xFFu)) * ksc);
                    kh[5] = static_cast<_Float16>(static_cast<float>(static_cast<int8_t>((u1 >> 8) & 0xFFu)) * ksc);
                    kh[6] = static_cast<_Float16>(static_cast<float>(static_cast<int8_t>((u1 >> 16) & 0xFFu)) * ksc);
                    kh[7] = static_cast<_Float16>(static_cast<float>(static_cast<int8_t>(u1 >> 24)) * ksc);
                    *reinterpret_cast<fp16x8*>(kdst + w * 8) = kh;
                }
            }
        } else {
            fp16x8 z = {0,0,0,0,0,0,0,0};
            #pragma unroll
            for (int w = 0; w < 4; ++w) *reinterpret_cast<fp16x8*>(kdst + w * 8) = z;
        }
        __syncthreads();

        fp32x8 sc = {0,0,0,0,0,0,0,0};
        #pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            fp16x8 k_frag = *reinterpret_cast<const fp16x8*>(&smem.s_k[l_row][wid * 64 + kt * 16 + l_k0]);
            sc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(k_frag, q_frag[kt], sc);
        }

        if (l_row < 8) {
            int slot = (lane >> 4) * 8 + l_row;
            #pragma unroll
            for (int i = 0; i < 8; ++i) s_part[wid][slot][i] = sc[i];
        }
        __syncthreads();

        int d_base = u_blk * 32;
        if (my_ok) {
            if constexpr (KV_MODE == 2) {
                const uint32_t vwords[4] = {vw0.x, vw0.y, vw0.z, vw0.w};
                #pragma unroll
                for (int w = 0; w < 4; ++w) {
                    uint32_t vu = vwords[w];
                    #pragma unroll
                    for (int b = 0; b < 4; ++b) {
                        uint32_t vb = (vu >> (b * 8)) & 0xFFu;
                        smem.s_vt[d_base + w * 8 + 2 * b][u_tok]     = static_cast<_Float16>((static_cast<int>(vb & 15u) - 8) * vsc);
                        smem.s_vt[d_base + w * 8 + 2 * b + 1][u_tok] = static_cast<_Float16>((static_cast<int>(vb >> 4) - 8) * vsc);
                    }
                }
            } else {
                const uint32_t vwords[8] = {vw0.x, vw0.y, vw0.z, vw0.w, vw1.x, vw1.y, vw1.z, vw1.w};
                #pragma unroll
                for (int w = 0; w < 8; ++w) {
                    uint32_t vu = vwords[w];
                    smem.s_vt[d_base + w * 4 + 0][u_tok] = static_cast<_Float16>(static_cast<float>(static_cast<int8_t>(vu & 0xFFu)) * vsc);
                    smem.s_vt[d_base + w * 4 + 1][u_tok] = static_cast<_Float16>(static_cast<float>(static_cast<int8_t>((vu >> 8) & 0xFFu)) * vsc);
                    smem.s_vt[d_base + w * 4 + 2][u_tok] = static_cast<_Float16>(static_cast<float>(static_cast<int8_t>((vu >> 16) & 0xFFu)) * vsc);
                    smem.s_vt[d_base + w * 4 + 3][u_tok] = static_cast<_Float16>(static_cast<float>(static_cast<int8_t>(vu >> 24)) * vsc);
                }
            }
        } else {
            #pragma unroll
            for (int b = 0; b < 32; ++b) smem.s_vt[d_base + b][u_tok] = static_cast<_Float16>(0.0f);
        }

        int slot = (lane >> 4) * 8 + (l_row & 7);
        int tok_base = (lane >> 4) * 8;
        float s_tot[8];
        float m_loc = -1.0e30f;
        if (l_row < 8) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                bool tok_valid = ((valid_mask >> (tok_base + i)) & 1u) != 0u;
                float v = tok_valid
                    ? ((s_part[0][slot][i] + s_part[1][slot][i]) + (s_part[2][slot][i] + s_part[3][slot][i]))
                    : -1.0e30f;
                s_tot[i] = v;
                m_loc = fmaxf(m_loc, v);
            }
        }
        float m_other = __shfl_xor(m_loc, 16, 32);
        float m_tile = fmaxf(m_loc, m_other);
        float m_new = fmaxf(m_i, m_tile);
        float alpha_h = exp2f(m_i - m_new);
        fp16x8 p_frag = {0,0,0,0,0,0,0,0};
        float l_loc = 0.0f;
        if (l_row < 8) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                bool tok_valid = ((valid_mask >> (tok_base + i)) & 1u) != 0u;
                float pv = tok_valid ? exp2f(s_tot[i] - m_new) : 0.0f;
                p_frag[i] = static_cast<_Float16>(pv);
                l_loc += pv;
            }
        }
        float l_other = __shfl_xor(l_loc, 16, 32);
        if (l_row < 8) {
            l_i = l_i * alpha_h + (l_loc + l_other);
            m_i = m_new;
        }

        float alpha_vec[8];
        #pragma unroll
        for (int h = 0; h < 8; ++h) alpha_vec[h] = __shfl(alpha_h, h, 32);
        if (lane < 16) {
            #pragma unroll
            for (int dt = 0; dt < 4; ++dt) {
                #pragma unroll
                for (int h = 0; h < 8; ++h) o_acc[dt][h] *= alpha_vec[h];
            }
        }
        __syncthreads();

        #pragma unroll
        for (int dt = 0; dt < 4; ++dt) {
            fp16x8 vt_frag = *reinterpret_cast<const fp16x8*>(&smem.s_vt[wid * 64 + dt * 16 + l_row][l_k0]);
            o_acc[dt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(p_frag, vt_frag, o_acc[dt]);
        }
        __syncthreads();
    }

    float my_inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    float inv_l_vec[8];
    #pragma unroll
    for (int h = 0; h < 8; ++h) inv_l_vec[h] = __shfl(my_inv_l, h, 32);
    if (lane < 16) {
        #pragma unroll
        for (int h = 0; h < 8; ++h) {
            int qh = kvh * 8 + h;
            uint16_t* dst = out_bf16 + (static_cast<int64_t>(qh) * T + t) * 256 + wid * 64;
            #pragma unroll
            for (int dt = 0; dt < 4; ++dt) {
                dst[dt * 16 + lane] = f32_to_bf16(o_acc[dt][h] * inv_l_vec[h]);
            }
        }
    }
}
#endif

// -----------------------------------------------------------------------------
// 14. Wave32 HIP QSA Group Scorer for T=1 (H=4, D=128, exact lexicographic int64 rank)
// -----------------------------------------------------------------------------
template <int T_ACT>
__global__ void qsa_score_groups_tk_kernel(
    const uint16_t* __restrict__ iq,    // [T_ACT, 4, 128] bf16
    const uint16_t* __restrict__ comp,  // [G, 128] bf16
    const int32_t* __restrict__ pos_ptr,// [T_ACT] int32
    int64_t* __restrict__ ranks,        // [T_ACT, G] int64
    int G, int gs
) {
    __shared__ float s_q[T_ACT][4][128];
    const int tid = threadIdx.x; // 128 threads = 4 waves
    const int wid = tid >> 5;
    const int lane = tid & 31;
    #pragma unroll
    for (int t = 0; t < T_ACT; ++t) {
        const uint16_t* iqt = iq + static_cast<int64_t>(t) * 512;
        #pragma unroll
        for (int h = 0; h < 4; ++h) {
            s_q[t][h][tid] = bf16_to_f32(iqt[h * 128 + tid]);
        }
    }
    __syncthreads();

    const int g = blockIdx.x * 4 + wid;
    if (g >= G) return;

    const uint2 kv = *reinterpret_cast<const uint2*>(comp + static_cast<int64_t>(g) * 128 + lane * 4);
    float k0 = bf16_to_f32(kv.x & 0xFFFFu), k1 = bf16_to_f32(kv.x >> 16);
    float k2 = bf16_to_f32(kv.y & 0xFFFFu), k3 = bf16_to_f32(kv.y >> 16);
    const int d = lane * 4;
    const int64_t neg_inf_bits = static_cast<int64_t>(static_cast<int32_t>(0xFF800000u));

    #pragma unroll
    for (int t = 0; t < T_ACT; ++t) {
        const int completed = (pos_ptr[t] + 1) / gs;
        if (g >= completed) {
            if (lane == 0) ranks[static_cast<int64_t>(t) * G + g] = neg_inf_bits * G + (G - 1 - g);
        } else {
            float d0 = k0 * s_q[t][0][d] + k1 * s_q[t][0][d+1] + k2 * s_q[t][0][d+2] + k3 * s_q[t][0][d+3];
            float d1 = k0 * s_q[t][1][d] + k1 * s_q[t][1][d+1] + k2 * s_q[t][1][d+2] + k3 * s_q[t][1][d+3];
            float d2 = k0 * s_q[t][2][d] + k1 * s_q[t][2][d+1] + k2 * s_q[t][2][d+2] + k3 * s_q[t][2][d+3];
            float d3 = k0 * s_q[t][3][d] + k1 * s_q[t][3][d+1] + k2 * s_q[t][3][d+2] + k3 * s_q[t][3][d+3];
            d0 = wave32_sum(d0);
            d1 = wave32_sum(d1);
            d2 = wave32_sum(d2);
            d3 = wave32_sum(d3);
            if (lane == 0) {
                float sc = fmaxf(d0, 0.0f) + fmaxf(d1, 0.0f) + fmaxf(d2, 0.0f) + fmaxf(d3, 0.0f);
                int32_t bits = __float_as_int(sc);
                ranks[static_cast<int64_t>(t) * G + g] = static_cast<int64_t>(bits) * G + (G - 1 - g);
            }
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
// 15. Wave32 HIP Batch Trellis Dequant (all 8 canonical slabs -> BF16 [B_exp, M, N])
//     Sized to fit in RDNA 4's 64 MB Infinity Cache (8 experts gu = 32 MiB) so
//     subsequent rocBLAS WMMA bmm reads W_bf16 straight from L3 without DRAM spill!
// -----------------------------------------------------------------------------
template <int SLAB>
__device__ __forceinline__ void dequant_chunk16_bf16(
    const uint32_t* __restrict__ row_base,
    int c, int nch, int wpr,
    const __half* __restrict__ lut_ptr,
    float scale,
    uint16_t* __restrict__ dst_bf16
) {
    constexpr int CH_BITS = (SLAB == 0) ? 24 : (SLAB == 1) ? 32 : (SLAB == 2) ? 36 : (SLAB == 3) ? 40 :
                            (SLAB == 4) ? 44 : (SLAB == 5) ? 48 : (SLAB == 6) ? 56 : 64;
    int rchunk = nch - 1 - c;
    int bit_base = rchunk * CH_BITS;
    int wbase = bit_base >> 5;

    uint32_t w0 = load_w(row_base, wbase, wpr);
    uint32_t w1 = load_w(row_base, wbase + 1, wpr);
    uint32_t w2 = 0u;
    if constexpr (CH_BITS > 32 || (CH_BITS % 32 != 0)) {
        w2 = load_w(row_base, wbase + 2, wpr);
    }
    if constexpr (CH_BITS % 32 != 0) {
        uint32_t w3 = (CH_BITS >= 44) ? load_w(row_base, wbase + 3, wpr) : 0u;
        uint32_t shift = static_cast<uint32_t>(bit_base & 31);
        w0 = align_u32(w0, w1, shift);
        w1 = align_u32(w1, w2, shift);
        w2 = align_u32(w2, w3, shift);
    }

    constexpr int OFF[8][16] = {
        {23,21,20,18,17,15,14,12,11, 9, 8, 6, 5, 3, 2, 0},
        {30,28,26,24,22,20,18,16,14,12,10, 8, 6, 4, 2, 0},
        {34,32,30,27,25,23,21,18,16,14,12, 9, 7, 5, 3, 0},
        {38,35,33,30,28,25,23,20,18,15,13,10, 8, 5, 3, 0},
        {42,39,36,33,31,28,25,22,20,17,14,11, 9, 6, 3, 0},
        {45,42,39,36,33,30,27,24,21,18,15,12, 9, 6, 3, 0},
        {53,49,46,42,39,35,32,28,25,21,18,14,11, 7, 4, 0},
        {60,56,52,48,44,40,36,32,28,24,20,16,12, 8, 4, 0},
    };

    uint16_t tmp[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        float v = __half2float(lut_ptr[extract_12(w0, w1, w2, OFF[SLAB][i])]) * scale;
        tmp[i] = f32_to_bf16(v);
    }
    uint4 p0, p1;
    p0.x = static_cast<uint32_t>(tmp[0])  | (static_cast<uint32_t>(tmp[1])  << 16);
    p0.y = static_cast<uint32_t>(tmp[2])  | (static_cast<uint32_t>(tmp[3])  << 16);
    p0.z = static_cast<uint32_t>(tmp[4])  | (static_cast<uint32_t>(tmp[5])  << 16);
    p0.w = static_cast<uint32_t>(tmp[6])  | (static_cast<uint32_t>(tmp[7])  << 16);
    p1.x = static_cast<uint32_t>(tmp[8])  | (static_cast<uint32_t>(tmp[9])  << 16);
    p1.y = static_cast<uint32_t>(tmp[10]) | (static_cast<uint32_t>(tmp[11]) << 16);
    p1.z = static_cast<uint32_t>(tmp[12]) | (static_cast<uint32_t>(tmp[13]) << 16);
    p1.w = static_cast<uint32_t>(tmp[14]) | (static_cast<uint32_t>(tmp[15]) << 16);
    *reinterpret_cast<uint4*>(dst_bf16) = p0;
    *reinterpret_cast<uint4*>(dst_bf16 + 8) = p1;
}

template <int SLAB>
__device__ __forceinline__ void dequant_slab_chunk(
    const uint32_t* __restrict__ codes,
    const __half* __restrict__ scales,
    const __half* __restrict__ lut_ptr,
    uint16_t* __restrict__ dst_row,
    int loc, int row, int c, int M, int nch
) {
    constexpr int CH_BITS = (SLAB == 0) ? 24 : (SLAB == 1) ? 32 : (SLAB == 2) ? 36 : (SLAB == 3) ? 40 :
                            (SLAB == 4) ? 44 : (SLAB == 5) ? 48 : (SLAB == 6) ? 56 : 64;
    const int wpr = (nch * CH_BITS) >> 5;
    const uint32_t* row_base = codes + (static_cast<int64_t>(loc) * M + row) * wpr;
    float sc = __half2float(scales[static_cast<int64_t>(loc) * M + row]);
    dequant_chunk16_bf16<SLAB>(row_base, c, nch, wpr, lut_ptr, sc, dst_row + (c << 4));
}

__global__ void dequant_trellis_batch_kernel(
    const int32_t* __restrict__ EIDS,
    const int32_t* __restrict__ SLAB_OF,
    const int32_t* __restrict__ LOC_OF,
    uint16_t* __restrict__ W_out,
    const uint32_t* __restrict__ C0, const __half* __restrict__ S0, const __half* __restrict__ T0,
    const uint32_t* __restrict__ C1, const __half* __restrict__ S1, const __half* __restrict__ T1,
    const uint32_t* __restrict__ C2, const __half* __restrict__ S2, const __half* __restrict__ T2,
    const uint32_t* __restrict__ C3, const __half* __restrict__ S3, const __half* __restrict__ T3,
    const uint32_t* __restrict__ C4, const __half* __restrict__ S4, const __half* __restrict__ T4,
    const uint32_t* __restrict__ C5, const __half* __restrict__ S5, const __half* __restrict__ T5,
    const uint32_t* __restrict__ C6, const __half* __restrict__ S6, const __half* __restrict__ T6,
    const uint32_t* __restrict__ C7, const __half* __restrict__ S7, const __half* __restrict__ T7,
    int M, int N
) {
    const int nch = N >> 4; // 128 for N=2048, 32 for N=512
    const int b = blockIdx.y;
    const int linear = blockIdx.x * blockDim.x + threadIdx.x;
    int row, c;
    if (nch == 128) {
        row = linear >> 7;
        c = linear & 127;
    } else if (nch == 32) {
        row = linear >> 5;
        c = linear & 31;
    } else {
        row = linear / nch;
        c = linear - row * nch;
    }
    if (row >= M) return;

    const int eid = EIDS[b];
    const int slab = SLAB_OF[eid];
    const int loc = LOC_OF[eid];
    uint16_t* dst_row = W_out + (static_cast<int64_t>(b) * M + row) * N;

    switch (slab) {
        case 0: dequant_slab_chunk<0>(C0, S0, T0, dst_row, loc, row, c, M, nch); break;
        case 1: dequant_slab_chunk<1>(C1, S1, T1, dst_row, loc, row, c, M, nch); break;
        case 2: dequant_slab_chunk<2>(C2, S2, T2, dst_row, loc, row, c, M, nch); break;
        case 3: dequant_slab_chunk<3>(C3, S3, T3, dst_row, loc, row, c, M, nch); break;
        case 4: dequant_slab_chunk<4>(C4, S4, T4, dst_row, loc, row, c, M, nch); break;
        case 5: dequant_slab_chunk<5>(C5, S5, T5, dst_row, loc, row, c, M, nch); break;
        case 6: dequant_slab_chunk<6>(C6, S6, T6, dst_row, loc, row, c, M, nch); break;
        default: dequant_slab_chunk<7>(C7, S7, T7, dst_row, loc, row, c, M, nch); break;
    }
}

// -----------------------------------------------------------------------------
// 16. BF16 MoE SwiGLU + FWHT-512 (skips padded rows where eid < 0)
// -----------------------------------------------------------------------------
__global__ void moe_swiglu_fwht512_bf16_kernel(
    const uint16_t* __restrict__ gu_y,  // [S, 1024] bf16
    const float* __restrict__ s_in_all, // [E, 512] fp32
    const int32_t* __restrict__ eids,   // [S] int32 (<0 for padding)
    uint16_t* __restrict__ xr_dn        // [S, 512] bf16
) {
    __shared__ float sm[512];
    const int slot = blockIdx.x;
    const int eid = eids[slot];
    if (eid < 0) return;
    const int tid = threadIdx.x; // 256 threads
    const uint16_t* row = gu_y + static_cast<int64_t>(slot) * 1024;
    const float* srow = s_in_all + static_cast<int64_t>(eid) * 512;

    float g0 = bf16_to_f32(row[tid]);
    float u0 = bf16_to_f32(row[tid + 512]);
    sm[tid] = (g0 / (1.0f + __expf(-g0))) * u0 * srow[tid];

    float g1 = bf16_to_f32(row[tid + 256]);
    float u1 = bf16_to_f32(row[tid + 768]);
    sm[tid + 256] = (g1 / (1.0f + __expf(-g1))) * u1 * srow[tid + 256];
    __syncthreads();

    #pragma unroll
    for (int stride = 1; stride < 512; stride <<= 1) {
        int block = tid / stride;
        int off = tid - block * stride;
        int i0 = block * (stride << 1) + off;
        int i1 = i0 + stride;
        float a = sm[i0];
        float b = sm[i1];
        sm[i0] = a + b;
        sm[i1] = a - b;
        __syncthreads();
    }

    constexpr float INV_SQRT_512 = 0.04419417382415922f;
    uint16_t* out_row = xr_dn + static_cast<int64_t>(slot) * 512;
    out_row[tid] = f32_to_bf16(sm[tid] * INV_SQRT_512);
    out_row[tid + 256] = f32_to_bf16(sm[tid + 256] * INV_SQRT_512);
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
// 19. Fused QSA ReLU + 4-head sum + causal mask (dots [n, 4, G] bf16 -> sc [n, G] fp32)
// -----------------------------------------------------------------------------
__global__ void qsa_relu_sum_mask_fp32_kernel(
    const uint16_t* __restrict__ dots, // [n, 4, G] bf16
    const int32_t* __restrict__ pos_t, // [n] int32
    float* __restrict__ sc_out,        // [n, G] fp32
    int G, int gs
) {
    const int t = blockIdx.y;
    const int g = blockIdx.x * 256 + threadIdx.x;
    if (g >= G) return;
    const int completed = (pos_t[t] + 1) / gs;
    if (g >= completed) {
        sc_out[static_cast<int64_t>(t) * G + g] = -1.0e30f;
        return;
    }
    const int64_t base = static_cast<int64_t>(t) * 4 * G + g;
    float s0 = fmaxf(bf16_to_f32(dots[base]), 0.0f);
    float s1 = fmaxf(bf16_to_f32(dots[base + G]), 0.0f);
    float s2 = fmaxf(bf16_to_f32(dots[base + 2 * G]), 0.0f);
    float s3 = fmaxf(bf16_to_f32(dots[base + 3 * G]), 0.0f);
    sc_out[static_cast<int64_t>(t) * G + g] = (s0 + s1) + (s2 + s3);
}

__global__ void qsa_relu_sum_mask_fp16_kernel(
    const uint16_t* __restrict__ dots, // [n, 4, G] bf16
    const int32_t* __restrict__ pos_t, // [n] int32
    __half* __restrict__ sc_out,       // [n, G] fp16
    int G, int gs
) {
    const int t = blockIdx.y;
    const int g = blockIdx.x * 256 + threadIdx.x;
    if (g >= G) return;
    const int completed = (pos_t[t] + 1) / gs;
    if (g >= completed) {
        sc_out[static_cast<int64_t>(t) * G + g] = __ushort_as_half(0xFC00u); // -inf in fp16
        return;
    }
    const int64_t base = static_cast<int64_t>(t) * 4 * G + g;
    float s0 = fmaxf(bf16_to_f32(dots[base]), 0.0f);
    float s1 = fmaxf(bf16_to_f32(dots[base + G]), 0.0f);
    float s2 = fmaxf(bf16_to_f32(dots[base + 2 * G]), 0.0f);
    float s3 = fmaxf(bf16_to_f32(dots[base + 3 * G]), 0.0f);
    float tot = fminf((s0 + s1) + (s2 + s3), 65504.0f);
    sc_out[static_cast<int64_t>(t) * G + g] = __float2half(tot);
}

#if defined(LAMQ_HIP_GFX12)
__device__ __forceinline__ uint8_t f32_to_fp8_e4m3(float v) {
    return static_cast<uint8_t>(__hip_cvt_float_to_fp8(v, __HIP_SATFINITE, __HIP_E4M3));
}

__device__ __forceinline__ float wave32_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffull, v, off));
    }
    return v;
}

__global__ void quant_bf16_to_fp8_rowwise_kernel(
    const uint16_t* __restrict__ x_bf16, // [T, K] bf16 (K % 8 == 0)
    uint8_t* __restrict__ x_fp8,         // [T, K] fp8_e4m3fn
    float* __restrict__ x_sc,            // [T] fp32
    int K
) {
    __shared__ float s_max[8];
    const int t = blockIdx.x;
    const int tid = threadIdx.x; // 256 threads
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const uint16_t* row = x_bf16 + static_cast<int64_t>(t) * K;
    uint8_t* dst = x_fp8 + static_cast<int64_t>(t) * K;

    float amax = 0.0f;
    for (int c = tid * 8; c < K; c += 2048) {
        uint4 v = *reinterpret_cast<const uint4*>(row + c);
        amax = fmaxf(amax, fabsf(bf16_to_f32(v.x & 0xFFFFu)));
        amax = fmaxf(amax, fabsf(bf16_to_f32(v.x >> 16)));
        amax = fmaxf(amax, fabsf(bf16_to_f32(v.y & 0xFFFFu)));
        amax = fmaxf(amax, fabsf(bf16_to_f32(v.y >> 16)));
        amax = fmaxf(amax, fabsf(bf16_to_f32(v.z & 0xFFFFu)));
        amax = fmaxf(amax, fabsf(bf16_to_f32(v.z >> 16)));
        amax = fmaxf(amax, fabsf(bf16_to_f32(v.w & 0xFFFFu)));
        amax = fmaxf(amax, fabsf(bf16_to_f32(v.w >> 16)));
    }
    amax = wave32_max(amax);
    if (lane == 0) s_max[wid] = amax;
    __syncthreads();
    float bmax = fmaxf(fmaxf(fmaxf(s_max[0], s_max[1]), fmaxf(s_max[2], s_max[3])),
                       fmaxf(fmaxf(s_max[4], s_max[5]), fmaxf(s_max[6], s_max[7])));
    float sc = fmaxf(bmax, 1e-8f) * (1.0f / 448.0f);
    float inv_sc = 1.0f / sc;
    if (tid == 0) x_sc[t] = sc;

    for (int c = tid * 8; c < K; c += 2048) {
        uint4 v = *reinterpret_cast<const uint4*>(row + c);
        uint32_t p0 = static_cast<uint32_t>(f32_to_fp8_e4m3(bf16_to_f32(v.x & 0xFFFFu) * inv_sc))
                    | (static_cast<uint32_t>(f32_to_fp8_e4m3(bf16_to_f32(v.x >> 16) * inv_sc)) << 8)
                    | (static_cast<uint32_t>(f32_to_fp8_e4m3(bf16_to_f32(v.y & 0xFFFFu) * inv_sc)) << 16)
                    | (static_cast<uint32_t>(f32_to_fp8_e4m3(bf16_to_f32(v.y >> 16) * inv_sc)) << 24);
        uint32_t p1 = static_cast<uint32_t>(f32_to_fp8_e4m3(bf16_to_f32(v.z & 0xFFFFu) * inv_sc))
                    | (static_cast<uint32_t>(f32_to_fp8_e4m3(bf16_to_f32(v.z >> 16) * inv_sc)) << 8)
                    | (static_cast<uint32_t>(f32_to_fp8_e4m3(bf16_to_f32(v.w & 0xFFFFu) * inv_sc)) << 16)
                    | (static_cast<uint32_t>(f32_to_fp8_e4m3(bf16_to_f32(v.w >> 16) * inv_sc)) << 24);
        *reinterpret_cast<uint2*>(dst + c) = make_uint2(p0, p1);
    }
}

__global__ void quant_f32_to_fp8_rowwise_kernel(
    const float* __restrict__ x_f32, // [T, K] fp32 (K % 8 == 0)
    uint8_t* __restrict__ x_fp8,     // [T, K] fp8_e4m3fn
    float* __restrict__ x_sc,        // [T] fp32
    int K
) {
    __shared__ float s_max[8];
    const int t = blockIdx.x;
    const int tid = threadIdx.x; // 256 threads -> 2048 floats in 1 pass
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const float* row = x_f32 + static_cast<int64_t>(t) * K;
    uint8_t* dst = x_fp8 + static_cast<int64_t>(t) * K;

    float amax = 0.0f;
    for (int c = tid * 8; c < K; c += 2048) {
        float4 a = *reinterpret_cast<const float4*>(row + c);
        float4 b = *reinterpret_cast<const float4*>(row + c + 4);
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(a.z), fabsf(a.w))));
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(b.x), fabsf(b.y)), fmaxf(fabsf(b.z), fabsf(b.w))));
    }
    amax = wave32_max(amax);
    if (lane == 0) s_max[wid] = amax;
    __syncthreads();
    float bmax = fmaxf(fmaxf(fmaxf(s_max[0], s_max[1]), fmaxf(s_max[2], s_max[3])),
                       fmaxf(fmaxf(s_max[4], s_max[5]), fmaxf(s_max[6], s_max[7])));
    float sc = fmaxf(bmax, 1e-8f) * (1.0f / 448.0f);
    float inv_sc = 1.0f / sc;
    if (tid == 0) x_sc[t] = sc;

    for (int c = tid * 8; c < K; c += 2048) {
        float4 a = *reinterpret_cast<const float4*>(row + c);
        float4 b = *reinterpret_cast<const float4*>(row + c + 4);
        uint32_t p0 = static_cast<uint32_t>(f32_to_fp8_e4m3(a.x * inv_sc))
                    | (static_cast<uint32_t>(f32_to_fp8_e4m3(a.y * inv_sc)) << 8)
                    | (static_cast<uint32_t>(f32_to_fp8_e4m3(a.z * inv_sc)) << 16)
                    | (static_cast<uint32_t>(f32_to_fp8_e4m3(a.w * inv_sc)) << 24);
        uint32_t p1 = static_cast<uint32_t>(f32_to_fp8_e4m3(b.x * inv_sc))
                    | (static_cast<uint32_t>(f32_to_fp8_e4m3(b.y * inv_sc)) << 8)
                    | (static_cast<uint32_t>(f32_to_fp8_e4m3(b.z * inv_sc)) << 16)
                    | (static_cast<uint32_t>(f32_to_fp8_e4m3(b.w * inv_sc)) << 24);
        *reinterpret_cast<uint2*>(dst + c) = make_uint2(p0, p1);
    }
}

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

template <int SLAB>
__device__ __forceinline__ void dequant_chunk16_lds_fp8(
    const uint32_t* __restrict__ s_row,
    int c, int nch,
    const __half* __restrict__ lut_ptr,
    uint8_t* __restrict__ dst_fp8
) {
    constexpr int CH_BITS = (SLAB == 0) ? 24 : (SLAB == 1) ? 32 : (SLAB == 2) ? 36 : (SLAB == 3) ? 40 :
                            (SLAB == 4) ? 44 : (SLAB == 5) ? 48 : (SLAB == 6) ? 56 : 64;
    int rchunk = nch - 1 - c;
    int bit_base = rchunk * CH_BITS;
    int wbase = bit_base >> 5;

    uint32_t w0 = s_row[wbase];
    uint32_t w1 = s_row[wbase + 1];
    uint32_t w2 = 0u;
    if constexpr (CH_BITS > 32 || (CH_BITS % 32 != 0)) {
        w2 = s_row[wbase + 2];
    }
    if constexpr (CH_BITS % 32 != 0) {
        uint32_t w3 = (CH_BITS >= 44) ? s_row[wbase + 3] : 0u;
        uint32_t shift = static_cast<uint32_t>(bit_base & 31);
        w0 = align_u32(w0, w1, shift);
        w1 = align_u32(w1, w2, shift);
        w2 = align_u32(w2, w3, shift);
    }

    constexpr int OFF[8][16] = {
        {23,21,20,18,17,15,14,12,11, 9, 8, 6, 5, 3, 2, 0},
        {30,28,26,24,22,20,18,16,14,12,10, 8, 6, 4, 2, 0},
        {34,32,30,27,25,23,21,18,16,14,12, 9, 7, 5, 3, 0},
        {38,35,33,30,28,25,23,20,18,15,13,10, 8, 5, 3, 0},
        {42,39,36,33,31,28,25,22,20,17,14,11, 9, 6, 3, 0},
        {45,42,39,36,33,30,27,24,21,18,15,12, 9, 6, 3, 0},
        {53,49,46,42,39,35,32,28,25,21,18,14,11, 7, 4, 0},
        {60,56,52,48,44,40,36,32,28,24,20,16,12, 8, 4, 0},
    };
    uint8_t b[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        b[i] = f32_to_fp8_e4m3(__half2float(lut_ptr[extract_12(w0, w1, w2, OFF[SLAB][i])]));
    }
    uint4 out;
    out.x = static_cast<uint32_t>(b[0])  | (static_cast<uint32_t>(b[1])  << 8) | (static_cast<uint32_t>(b[2])  << 16) | (static_cast<uint32_t>(b[3])  << 24);
    out.y = static_cast<uint32_t>(b[4])  | (static_cast<uint32_t>(b[5])  << 8) | (static_cast<uint32_t>(b[6])  << 16) | (static_cast<uint32_t>(b[7])  << 24);
    out.z = static_cast<uint32_t>(b[8])  | (static_cast<uint32_t>(b[9])  << 8) | (static_cast<uint32_t>(b[10]) << 16) | (static_cast<uint32_t>(b[11]) << 24);
    out.w = static_cast<uint32_t>(b[12]) | (static_cast<uint32_t>(b[13]) << 8) | (static_cast<uint32_t>(b[14]) << 16) | (static_cast<uint32_t>(b[15]) << 24);
    *reinterpret_cast<uint4*>(dst_fp8) = out;
}

template <int SLAB>
__device__ __forceinline__ void dequant_row_n2048_fp8(
    const uint32_t* __restrict__ codes,
    const __half* __restrict__ lut_ptr,
    uint8_t* __restrict__ dst_row,
    uint32_t s_row[260],
    int loc, int row, int M, int tid
) {
    constexpr int CH_BITS = (SLAB == 0) ? 24 : (SLAB == 1) ? 32 : (SLAB == 2) ? 36 : (SLAB == 3) ? 40 :
                            (SLAB == 4) ? 44 : (SLAB == 5) ? 48 : (SLAB == 6) ? 56 : 64;
    constexpr int wpr = (128 * CH_BITS) >> 5;
    constexpr int wpr4 = wpr >> 2;
    const uint32_t* rb = codes + (static_cast<int64_t>(loc) * M + row) * wpr;
    if (tid < wpr4) {
        int4 w4 = load_nt_i4(rb + tid * 4);
        s_row[tid * 4 + 0] = static_cast<uint32_t>(w4.x);
        s_row[tid * 4 + 1] = static_cast<uint32_t>(w4.y);
        s_row[tid * 4 + 2] = static_cast<uint32_t>(w4.z);
        s_row[tid * 4 + 3] = static_cast<uint32_t>(w4.w);
    }
    if (tid < 3) s_row[wpr + tid] = 0u;
    __syncthreads();
    dequant_chunk16_lds_fp8<SLAB>(s_row, tid, 128, lut_ptr, dst_row + (tid << 4));
}

__global__ void dequant_trellis_batch_n2048_fp8_kernel(
    const int32_t* __restrict__ EIDS,
    const int32_t* __restrict__ SLAB_OF,
    const int32_t* __restrict__ LOC_OF,
    uint8_t* __restrict__ W_out,
    const uint32_t* __restrict__ C0, const __half* __restrict__ T0,
    const uint32_t* __restrict__ C1, const __half* __restrict__ T1,
    const uint32_t* __restrict__ C2, const __half* __restrict__ T2,
    const uint32_t* __restrict__ C3, const __half* __restrict__ T3,
    const uint32_t* __restrict__ C4, const __half* __restrict__ T4,
    const uint32_t* __restrict__ C5, const __half* __restrict__ T5,
    const uint32_t* __restrict__ C6, const __half* __restrict__ T6,
    const uint32_t* __restrict__ C7, const __half* __restrict__ T7,
    int M
) {
    __shared__ uint32_t s_row[260];
    const int row = blockIdx.x;
    const int b = blockIdx.y;
    const int tid = threadIdx.x; // 128 threads = 1 full row (2048 cols)
    const int eid = EIDS[b];
    const int slab = SLAB_OF[eid];
    const int loc = LOC_OF[eid];
    uint8_t* dst_row = W_out + (static_cast<int64_t>(b) * M + row) * 2048;
    switch (slab) {
        case 0: dequant_row_n2048_fp8<0>(C0, T0, dst_row, s_row, loc, row, M, tid); break;
        case 1: dequant_row_n2048_fp8<1>(C1, T1, dst_row, s_row, loc, row, M, tid); break;
        case 2: dequant_row_n2048_fp8<2>(C2, T2, dst_row, s_row, loc, row, M, tid); break;
        case 3: dequant_row_n2048_fp8<3>(C3, T3, dst_row, s_row, loc, row, M, tid); break;
        case 4: dequant_row_n2048_fp8<4>(C4, T4, dst_row, s_row, loc, row, M, tid); break;
        case 5: dequant_row_n2048_fp8<5>(C5, T5, dst_row, s_row, loc, row, M, tid); break;
        case 6: dequant_row_n2048_fp8<6>(C6, T6, dst_row, s_row, loc, row, M, tid); break;
        default: dequant_row_n2048_fp8<7>(C7, T7, dst_row, s_row, loc, row, M, tid); break;
    }
}

template <int SLAB>
__device__ __forceinline__ void dequant_row_n512_fp8(
    const uint32_t* __restrict__ codes,
    const __half* __restrict__ lut_ptr,
    uint8_t* __restrict__ dst_row,
    uint32_t s_row[4][68],
    int loc, int row, int M, int wid, int lane
) {
    constexpr int CH_BITS = (SLAB == 0) ? 24 : (SLAB == 1) ? 32 : (SLAB == 2) ? 36 : (SLAB == 3) ? 40 :
                            (SLAB == 4) ? 44 : (SLAB == 5) ? 48 : (SLAB == 6) ? 56 : 64;
    constexpr int wpr = (32 * CH_BITS) >> 5;
    constexpr int wpr4 = wpr >> 2;
    if (row < M) {
        const uint32_t* rb = codes + (static_cast<int64_t>(loc) * M + row) * wpr;
        if (lane < wpr4) {
            int4 w4 = load_nt_i4(rb + lane * 4);
            s_row[wid][lane * 4 + 0] = static_cast<uint32_t>(w4.x);
            s_row[wid][lane * 4 + 1] = static_cast<uint32_t>(w4.y);
            s_row[wid][lane * 4 + 2] = static_cast<uint32_t>(w4.z);
            s_row[wid][lane * 4 + 3] = static_cast<uint32_t>(w4.w);
        }
        if (lane < 3) s_row[wid][wpr + lane] = 0u;
    }
    __syncthreads();
    if (row < M) {
        dequant_chunk16_lds_fp8<SLAB>(s_row[wid], lane, 32, lut_ptr, dst_row + (lane << 4));
    }
}

__global__ void dequant_trellis_batch_n512_fp8_kernel(
    const int32_t* __restrict__ EIDS,
    const int32_t* __restrict__ SLAB_OF,
    const int32_t* __restrict__ LOC_OF,
    uint8_t* __restrict__ W_out,
    const uint32_t* __restrict__ C0, const __half* __restrict__ T0,
    const uint32_t* __restrict__ C1, const __half* __restrict__ T1,
    const uint32_t* __restrict__ C2, const __half* __restrict__ T2,
    const uint32_t* __restrict__ C3, const __half* __restrict__ T3,
    const uint32_t* __restrict__ C4, const __half* __restrict__ T4,
    const uint32_t* __restrict__ C5, const __half* __restrict__ T5,
    const uint32_t* __restrict__ C6, const __half* __restrict__ T6,
    const uint32_t* __restrict__ C7, const __half* __restrict__ T7,
    int M
) {
    __shared__ uint32_t s_row[4][68];
    const int tid = threadIdx.x; // 128 threads = 4 waves = 4 rows
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int row = blockIdx.x * 4 + wid;
    const int b = blockIdx.y;
    const int eid = EIDS[b];
    const int slab = SLAB_OF[eid];
    const int loc = LOC_OF[eid];
    uint8_t* dst_row = W_out + (static_cast<int64_t>(b) * M + row) * 512;
    switch (slab) {
        case 0: dequant_row_n512_fp8<0>(C0, T0, dst_row, s_row, loc, row, M, wid, lane); break;
        case 1: dequant_row_n512_fp8<1>(C1, T1, dst_row, s_row, loc, row, M, wid, lane); break;
        case 2: dequant_row_n512_fp8<2>(C2, T2, dst_row, s_row, loc, row, M, wid, lane); break;
        case 3: dequant_row_n512_fp8<3>(C3, T3, dst_row, s_row, loc, row, M, wid, lane); break;
        case 4: dequant_row_n512_fp8<4>(C4, T4, dst_row, s_row, loc, row, M, wid, lane); break;
        case 5: dequant_row_n512_fp8<5>(C5, T5, dst_row, s_row, loc, row, M, wid, lane); break;
        case 6: dequant_row_n512_fp8<6>(C6, T6, dst_row, s_row, loc, row, M, wid, lane); break;
        default: dequant_row_n512_fp8<7>(C7, T7, dst_row, s_row, loc, row, M, wid, lane); break;
    }
}

__device__ __forceinline__ const __half* select_scale_ptr(
    int slab, int loc, int M,
    const __half* S0, const __half* S1, const __half* S2, const __half* S3,
    const __half* S4, const __half* S5, const __half* S6, const __half* S7
) {
    const __half* base = (slab == 0) ? S0 : (slab == 1) ? S1 : (slab == 2) ? S2 : (slab == 3) ? S3 :
                         (slab == 4) ? S4 : (slab == 5) ? S5 : (slab == 6) ? S6 : S7;
    return base + static_cast<int64_t>(loc) * M;
}

__global__ void moe_swiglu_fwht512_fp8_rescaled_kernel(
    const uint16_t* __restrict__ gu_y,     // [S, 1024] bf16 (unscaled FP8 bmm output)
    const float* __restrict__ x_gu_sc,     // [S] fp32
    const float* __restrict__ s_in_all,    // [E, 512] fp32
    const int32_t* __restrict__ eids,      // [S] int32 (<0 for padding)
    const int32_t* __restrict__ SLAB_OF,
    const int32_t* __restrict__ LOC_OF,
    const __half* __restrict__ S0, const __half* __restrict__ S1,
    const __half* __restrict__ S2, const __half* __restrict__ S3,
    const __half* __restrict__ S4, const __half* __restrict__ S5,
    const __half* __restrict__ S6, const __half* __restrict__ S7,
    uint8_t* __restrict__ xr_dn_fp8,       // [S, 512] fp8_e4m3fn
    float* __restrict__ x_dn_sc            // [S] fp32
) {
    __shared__ float sm[512];
    __shared__ float s_max[2];
    const int slot = blockIdx.x;
    const int tid = threadIdx.x; // 256 threads
    const int lane = tid & 31;
    const int eid = eids[slot];
    uint8_t* out_row = xr_dn_fp8 + static_cast<int64_t>(slot) * 512;
    if (eid < 0) {
        if (tid == 0) x_dn_sc[slot] = 0.0f;
        *reinterpret_cast<uint16_t*>(out_row + tid * 2) = 0u;
        return;
    }

    const int slab = SLAB_OF[eid];
    const int loc = LOC_OF[eid];
    const __half* gu_sc = select_scale_ptr(slab, loc, 1024, S0, S1, S2, S3, S4, S5, S6, S7);
    const float xsc = x_gu_sc[slot];
    const uint16_t* g_row = gu_y + static_cast<int64_t>(slot) * 1024;
    const uint16_t* u_row = g_row + 512;
    const float* s_row = s_in_all + static_cast<int64_t>(eid) * 512;

    const int base = tid * 2;
    float g0 = bf16_to_f32(g_row[base + 0]) * (xsc * __half2float(gu_sc[base + 0]));
    float g1 = bf16_to_f32(g_row[base + 1]) * (xsc * __half2float(gu_sc[base + 1]));
    float u0 = bf16_to_f32(u_row[base + 0]) * (xsc * __half2float(gu_sc[512 + base + 0]));
    float u1 = bf16_to_f32(u_row[base + 1]) * (xsc * __half2float(gu_sc[512 + base + 1]));
    float r0 = (g0 / (1.0f + __expf(-g0))) * u0 * s_row[base + 0];
    float r1 = (g1 / (1.0f + __expf(-g1))) * u1 * s_row[base + 1];

    float a0 = r0 + r1;
    float a1 = r0 - r1;
    r0 = a0; r1 = a1;

    #pragma unroll
    for (int lx = 1; lx < 32; lx <<= 1) {
        bool hi = (lane & lx) != 0;
        float p0 = __shfl_xor_sync(0xffffffffull, r0, lx);
        float p1 = __shfl_xor_sync(0xffffffffull, r1, lx);
        r0 = hi ? (p0 - r0) : (r0 + p0);
        r1 = hi ? (p1 - r1) : (r1 + p1);
    }
    sm[base + 0] = r0;
    sm[base + 1] = r1;
    __syncthreads();

    constexpr float INV_SQRT_512 = 0.04419417382415922f;
    if (tid < 64) {
        float v0 = sm[0 * 64 + tid], v1 = sm[1 * 64 + tid];
        float v2 = sm[2 * 64 + tid], v3 = sm[3 * 64 + tid];
        float v4 = sm[4 * 64 + tid], v5 = sm[5 * 64 + tid];
        float v6 = sm[6 * 64 + tid], v7 = sm[7 * 64 + tid];
        float t0 = v0 + v1, t1 = v0 - v1, t2 = v2 + v3, t3 = v2 - v3;
        float t4 = v4 + v5, t5 = v4 - v5, t6 = v6 + v7, t7 = v6 - v7;
        float b0 = t0 + t2, b2 = t0 - t2, b1 = t1 + t3, b3 = t1 - t3;
        float b4 = t4 + t6, b6 = t4 - t6, b5 = t5 + t7, b7 = t5 - t7;
        float y0 = (b0 + b4) * INV_SQRT_512, y1 = (b1 + b5) * INV_SQRT_512;
        float y2 = (b2 + b6) * INV_SQRT_512, y3 = (b3 + b7) * INV_SQRT_512;
        float y4 = (b0 - b4) * INV_SQRT_512, y5 = (b1 - b5) * INV_SQRT_512;
        float y6 = (b2 - b6) * INV_SQRT_512, y7 = (b3 - b7) * INV_SQRT_512;
        sm[0 * 64 + tid] = y0; sm[1 * 64 + tid] = y1;
        sm[2 * 64 + tid] = y2; sm[3 * 64 + tid] = y3;
        sm[4 * 64 + tid] = y4; sm[5 * 64 + tid] = y5;
        sm[6 * 64 + tid] = y6; sm[7 * 64 + tid] = y7;
        float m0 = fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3)));
        float m1 = fmaxf(fmaxf(fabsf(y4), fabsf(y5)), fmaxf(fabsf(y6), fabsf(y7)));
        float wm = wave32_max(fmaxf(m0, m1));
        if (lane == 0) s_max[tid >> 5] = wm;
    }
    __syncthreads();

    float sc = fmaxf(fmaxf(s_max[0], s_max[1]), 1e-8f) * (1.0f / 448.0f);
    float inv_sc = 1.0f / sc;
    if (tid == 0) x_dn_sc[slot] = sc;
    uint8_t q0 = f32_to_fp8_e4m3(sm[base + 0] * inv_sc);
    uint8_t q1 = f32_to_fp8_e4m3(sm[base + 1] * inv_sc);
    *reinterpret_cast<uint16_t*>(out_row + base) = static_cast<uint16_t>(q0) | (static_cast<uint16_t>(q1) << 8);
}

__global__ void moe_scatter_slots_rescaled_bf16_kernel(
    const uint16_t* __restrict__ dn_y,     // [S, H] bf16 (unscaled FP8 bmm output)
    const float* __restrict__ x_dn_sc,     // [S] fp32
    const int32_t* __restrict__ eids,      // [S] int32
    const int32_t* __restrict__ slot_ids,  // [S] int32 (<0 for padding)
    const int32_t* __restrict__ SLAB_OF,
    const int32_t* __restrict__ LOC_OF,
    const __half* __restrict__ S0, const __half* __restrict__ S1,
    const __half* __restrict__ S2, const __half* __restrict__ S3,
    const __half* __restrict__ S4, const __half* __restrict__ S5,
    const __half* __restrict__ S6, const __half* __restrict__ S7,
    uint16_t* __restrict__ dn_slots,       // [N*K, H] bf16
    int H
) {
    const int s = blockIdx.y;
    const int dst_slot = slot_ids[s];
    if (dst_slot < 0) return;
    const int col8 = (blockIdx.x * 256 + threadIdx.x) * 8;
    if (col8 >= H) return;

    const int eid = eids[s];
    const int slab = SLAB_OF[eid];
    const int loc = LOC_OF[eid];
    const __half* sc_row = select_scale_ptr(slab, loc, H, S0, S1, S2, S3, S4, S5, S6, S7) + col8;
    const float xsc = x_dn_sc[s];
    const uint4 v = *reinterpret_cast<const uint4*>(dn_y + static_cast<int64_t>(s) * H + col8);
    uint16_t o0 = f32_to_bf16(bf16_to_f32(v.x & 0xFFFFu) * (xsc * __half2float(sc_row[0])));
    uint16_t o1 = f32_to_bf16(bf16_to_f32(v.x >> 16)     * (xsc * __half2float(sc_row[1])));
    uint16_t o2 = f32_to_bf16(bf16_to_f32(v.y & 0xFFFFu) * (xsc * __half2float(sc_row[2])));
    uint16_t o3 = f32_to_bf16(bf16_to_f32(v.y >> 16)     * (xsc * __half2float(sc_row[3])));
    uint16_t o4 = f32_to_bf16(bf16_to_f32(v.z & 0xFFFFu) * (xsc * __half2float(sc_row[4])));
    uint16_t o5 = f32_to_bf16(bf16_to_f32(v.z >> 16)     * (xsc * __half2float(sc_row[5])));
    uint16_t o6 = f32_to_bf16(bf16_to_f32(v.w & 0xFFFFu) * (xsc * __half2float(sc_row[6])));
    uint16_t o7 = f32_to_bf16(bf16_to_f32(v.w >> 16)     * (xsc * __half2float(sc_row[7])));
    *reinterpret_cast<uint4*>(dn_slots + static_cast<int64_t>(dst_slot) * H + col8) = make_uint4(
        static_cast<uint32_t>(o0) | (static_cast<uint32_t>(o1) << 16),
        static_cast<uint32_t>(o2) | (static_cast<uint32_t>(o3) << 16),
        static_cast<uint32_t>(o4) | (static_cast<uint32_t>(o5) << 16),
        static_cast<uint32_t>(o6) | (static_cast<uint32_t>(o7) << 16));
}

struct LtKey {
    int32_t b, m, n, k;
    bool operator==(const LtKey& o) const { return b == o.b && m == o.m && n == o.n && k == o.k; }
};
struct LtKeyHash {
    size_t operator()(const LtKey& k) const {
        uint64_t h = (static_cast<uint64_t>(k.b) << 48) ^ (static_cast<uint64_t>(k.m) << 32)
                   ^ (static_cast<uint64_t>(k.n) << 16) ^ static_cast<uint64_t>(k.k);
        return std::hash<uint64_t>{}(h);
    }
};
static hipblasLtHandle_t g_lt_handle = nullptr;
static void* g_lt_ws = nullptr;
static float* g_lt_one = nullptr;
static constexpr size_t LT_WS_BYTES = 16ULL << 20;
static std::unordered_map<LtKey, hipblasLtMatmulAlgo_t, LtKeyHash> g_lt_algo_cache;

static void ensure_lt_init() {
    if (!g_lt_handle) {
        hipblasLtCreate(&g_lt_handle);
        hipMalloc(&g_lt_ws, LT_WS_BYTES);
        hipMalloc(&g_lt_one, sizeof(float));
        float one = 1.0f;
        hipMemcpy(g_lt_one, &one, sizeof(float), hipMemcpyHostToDevice);
    }
}
#endif

// -----------------------------------------------------------------------------
// 20. Wave32 HIP Qwen4 RMSNorm (1 + w convention, vectorized uint4 loads/stores)
// -----------------------------------------------------------------------------
template<int G_SIZE>
__global__ void qwen4_rmsnorm_kernel(
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ w,
    uint16_t* __restrict__ y,
    float eps, int w_mod
) {
    const int gid = blockIdx.x;
    const int tid = threadIdx.x; // 256 for 2048, 32 for 256, 32 for 128
    const uint16_t* xrow = x + static_cast<int64_t>(gid) * G_SIZE;
    const uint16_t* wrow = w + static_cast<int64_t>(gid % w_mod) * G_SIZE;
    uint16_t* yrow = y + static_cast<int64_t>(gid) * G_SIZE;

    if constexpr (G_SIZE == 2048) {
        __shared__ float s_red[8];
        const int wid = tid >> 5;
        const int lane = tid & 31;
        const uint4 xv = *reinterpret_cast<const uint4*>(xrow + tid * 8);
        const uint4 wv = *reinterpret_cast<const uint4*>(wrow + tid * 8);
        float f[8];
        f[0] = bf16_to_f32(xv.x & 0xFFFFu); f[1] = bf16_to_f32(xv.x >> 16);
        f[2] = bf16_to_f32(xv.y & 0xFFFFu); f[3] = bf16_to_f32(xv.y >> 16);
        f[4] = bf16_to_f32(xv.z & 0xFFFFu); f[5] = bf16_to_f32(xv.z >> 16);
        f[6] = bf16_to_f32(xv.w & 0xFFFFu); f[7] = bf16_to_f32(xv.w >> 16);
        float ss = (f[0]*f[0] + f[1]*f[1]) + (f[2]*f[2] + f[3]*f[3])
                 + (f[4]*f[4] + f[5]*f[5]) + (f[6]*f[6] + f[7]*f[7]);
        ss = wave32_sum(ss);
        if (lane == 0) s_red[wid] = ss;
        __syncthreads();
        float tot = (s_red[0] + s_red[1] + s_red[2] + s_red[3]) + (s_red[4] + s_red[5] + s_red[6] + s_red[7]);
        float inv = rsqrtf(tot * (1.0f / 2048.0f) + eps);
        uint16_t o[8];
        o[0] = f32_to_bf16(f[0] * inv * (1.0f + bf16_to_f32(wv.x & 0xFFFFu)));
        o[1] = f32_to_bf16(f[1] * inv * (1.0f + bf16_to_f32(wv.x >> 16)));
        o[2] = f32_to_bf16(f[2] * inv * (1.0f + bf16_to_f32(wv.y & 0xFFFFu)));
        o[3] = f32_to_bf16(f[3] * inv * (1.0f + bf16_to_f32(wv.y >> 16)));
        o[4] = f32_to_bf16(f[4] * inv * (1.0f + bf16_to_f32(wv.z & 0xFFFFu)));
        o[5] = f32_to_bf16(f[5] * inv * (1.0f + bf16_to_f32(wv.z >> 16)));
        o[6] = f32_to_bf16(f[6] * inv * (1.0f + bf16_to_f32(wv.w & 0xFFFFu)));
        o[7] = f32_to_bf16(f[7] * inv * (1.0f + bf16_to_f32(wv.w >> 16)));
        uint4 outv = make_uint4(
            static_cast<uint32_t>(o[0]) | (static_cast<uint32_t>(o[1]) << 16),
            static_cast<uint32_t>(o[2]) | (static_cast<uint32_t>(o[3]) << 16),
            static_cast<uint32_t>(o[4]) | (static_cast<uint32_t>(o[5]) << 16),
            static_cast<uint32_t>(o[6]) | (static_cast<uint32_t>(o[7]) << 16));
        *reinterpret_cast<uint4*>(yrow + tid * 8) = outv;
    } else if constexpr (G_SIZE == 256) {
        // 1 Wave32 (32 threads x 8 dims)
        const uint4 xv = *reinterpret_cast<const uint4*>(xrow + tid * 8);
        const uint4 wv = *reinterpret_cast<const uint4*>(wrow + tid * 8);
        float f[8];
        f[0] = bf16_to_f32(xv.x & 0xFFFFu); f[1] = bf16_to_f32(xv.x >> 16);
        f[2] = bf16_to_f32(xv.y & 0xFFFFu); f[3] = bf16_to_f32(xv.y >> 16);
        f[4] = bf16_to_f32(xv.z & 0xFFFFu); f[5] = bf16_to_f32(xv.z >> 16);
        f[6] = bf16_to_f32(xv.w & 0xFFFFu); f[7] = bf16_to_f32(xv.w >> 16);
        float ss = (f[0]*f[0] + f[1]*f[1]) + (f[2]*f[2] + f[3]*f[3])
                 + (f[4]*f[4] + f[5]*f[5]) + (f[6]*f[6] + f[7]*f[7]);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffull, ss, off);
        float inv = rsqrtf(ss * (1.0f / 256.0f) + eps);
        uint16_t o[8];
        o[0] = f32_to_bf16(f[0] * inv * (1.0f + bf16_to_f32(wv.x & 0xFFFFu)));
        o[1] = f32_to_bf16(f[1] * inv * (1.0f + bf16_to_f32(wv.x >> 16)));
        o[2] = f32_to_bf16(f[2] * inv * (1.0f + bf16_to_f32(wv.y & 0xFFFFu)));
        o[3] = f32_to_bf16(f[3] * inv * (1.0f + bf16_to_f32(wv.y >> 16)));
        o[4] = f32_to_bf16(f[4] * inv * (1.0f + bf16_to_f32(wv.z & 0xFFFFu)));
        o[5] = f32_to_bf16(f[5] * inv * (1.0f + bf16_to_f32(wv.z >> 16)));
        o[6] = f32_to_bf16(f[6] * inv * (1.0f + bf16_to_f32(wv.w & 0xFFFFu)));
        o[7] = f32_to_bf16(f[7] * inv * (1.0f + bf16_to_f32(wv.w >> 16)));
        uint4 outv = make_uint4(
            static_cast<uint32_t>(o[0]) | (static_cast<uint32_t>(o[1]) << 16),
            static_cast<uint32_t>(o[2]) | (static_cast<uint32_t>(o[3]) << 16),
            static_cast<uint32_t>(o[4]) | (static_cast<uint32_t>(o[5]) << 16),
            static_cast<uint32_t>(o[6]) | (static_cast<uint32_t>(o[7]) << 16));
        *reinterpret_cast<uint4*>(yrow + tid * 8) = outv;
    } else {
        // G_SIZE == 128: 1 Wave32 (32 threads x 4 dims)
        const uint2 xv = *reinterpret_cast<const uint2*>(xrow + tid * 4);
        const uint2 wv = *reinterpret_cast<const uint2*>(wrow + tid * 4);
        float f0 = bf16_to_f32(xv.x & 0xFFFFu), f1 = bf16_to_f32(xv.x >> 16);
        float f2 = bf16_to_f32(xv.y & 0xFFFFu), f3 = bf16_to_f32(xv.y >> 16);
        float ss = (f0*f0 + f1*f1) + (f2*f2 + f3*f3);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffull, ss, off);
        float inv = rsqrtf(ss * (1.0f / 128.0f) + eps);
        uint16_t o0 = f32_to_bf16(f0 * inv * (1.0f + bf16_to_f32(wv.x & 0xFFFFu)));
        uint16_t o1 = f32_to_bf16(f1 * inv * (1.0f + bf16_to_f32(wv.x >> 16)));
        uint16_t o2 = f32_to_bf16(f2 * inv * (1.0f + bf16_to_f32(wv.y & 0xFFFFu)));
        uint16_t o3 = f32_to_bf16(f3 * inv * (1.0f + bf16_to_f32(wv.y >> 16)));
        *reinterpret_cast<uint2*>(yrow + tid * 4) = make_uint2(
            static_cast<uint32_t>(o0) | (static_cast<uint32_t>(o1) << 16),
            static_cast<uint32_t>(o2) | (static_cast<uint32_t>(o3) << 16));
    }
}

// -----------------------------------------------------------------------------
// 21. Wave32 HIP Hyper-Connection Combine (C=4, H=2048, vectorized uint4!)
// -----------------------------------------------------------------------------
__global__ void hc_combine_c4_kernel(
    const uint16_t* __restrict__ h_in,  // [N_tok, 4*H] bf16
    const uint16_t* __restrict__ d_in,  // [N_tok, H] bf16
    const uint16_t* __restrict__ inj,   // [N_tok, 4] bf16
    const uint16_t* __restrict__ dinj,  // optional [4] bf16
    uint16_t* __restrict__ h_out,       // [N_tok, 4*H] bf16
    int H
) {
    const int tok = blockIdx.y;
    const int col8 = (blockIdx.x * 256 + threadIdx.x) * 8;
    if (col8 >= H) return;

    float i0 = bf16_to_f32(inj[tok * 4 + 0]);
    float i1 = bf16_to_f32(inj[tok * 4 + 1]);
    float i2 = bf16_to_f32(inj[tok * 4 + 2]);
    float i3 = bf16_to_f32(inj[tok * 4 + 3]);
    if (dinj != nullptr) {
        i0 += bf16_to_f32(dinj[0]);
        i1 += bf16_to_f32(dinj[1]);
        i2 += bf16_to_f32(dinj[2]);
        i3 += bf16_to_f32(dinj[3]);
    }

    const uint4 dv = *reinterpret_cast<const uint4*>(d_in + static_cast<int64_t>(tok) * H + col8);
    float d0 = bf16_to_f32(dv.x & 0xFFFFu), d1 = bf16_to_f32(dv.x >> 16);
    float d2 = bf16_to_f32(dv.y & 0xFFFFu), d3 = bf16_to_f32(dv.y >> 16);
    float d4 = bf16_to_f32(dv.z & 0xFFFFu), d5 = bf16_to_f32(dv.z >> 16);
    float d6 = bf16_to_f32(dv.w & 0xFFFFu), d7 = bf16_to_f32(dv.w >> 16);

    const float iv[4] = {i0, i1, i2, i3};
    const int64_t base = static_cast<int64_t>(tok) * 4 * H + col8;
    #pragma unroll
    for (int ci = 0; ci < 4; ++ci) {
        const uint4 hv = *reinterpret_cast<const uint4*>(h_in + base + ci * H);
        float s = iv[ci];
        uint16_t o0 = f32_to_bf16(fmaf(d0, s, bf16_to_f32(hv.x & 0xFFFFu)));
        uint16_t o1 = f32_to_bf16(fmaf(d1, s, bf16_to_f32(hv.x >> 16)));
        uint16_t o2 = f32_to_bf16(fmaf(d2, s, bf16_to_f32(hv.y & 0xFFFFu)));
        uint16_t o3 = f32_to_bf16(fmaf(d3, s, bf16_to_f32(hv.y >> 16)));
        uint16_t o4 = f32_to_bf16(fmaf(d4, s, bf16_to_f32(hv.z & 0xFFFFu)));
        uint16_t o5 = f32_to_bf16(fmaf(d5, s, bf16_to_f32(hv.z >> 16)));
        uint16_t o6 = f32_to_bf16(fmaf(d6, s, bf16_to_f32(hv.w & 0xFFFFu)));
        uint16_t o7 = f32_to_bf16(fmaf(d7, s, bf16_to_f32(hv.w >> 16)));
        *reinterpret_cast<uint4*>(h_out + base + ci * H) = make_uint4(
            static_cast<uint32_t>(o0) | (static_cast<uint32_t>(o1) << 16),
            static_cast<uint32_t>(o2) | (static_cast<uint32_t>(o3) << 16),
            static_cast<uint32_t>(o4) | (static_cast<uint32_t>(o5) << 16),
            static_cast<uint32_t>(o6) | (static_cast<uint32_t>(o7) << 16));
    }
}

// -----------------------------------------------------------------------------
// 17b. Zero-atomic vectorized scatter + K-reduce for Grouped MoE Prefill
//      Replaces 335M FP32 atomicAdds (99 ms!) with coalesced uint4 copies (~7 ms!)
// -----------------------------------------------------------------------------
__global__ void moe_scatter_slots_bf16_kernel(
    const uint16_t* __restrict__ dn_y,    // [S, H] bf16
    const int32_t* __restrict__ slot_ids, // [S] int32 (<0 for padding)
    uint16_t* __restrict__ dn_slots,      // [N*K, H] bf16
    int H
) {
    const int s = blockIdx.y;
    const int dst_slot = slot_ids[s];
    if (dst_slot < 0) return;
    const int col8 = (blockIdx.x * 256 + threadIdx.x) * 8;
    if (col8 >= H) return;
    *reinterpret_cast<uint4*>(dn_slots + static_cast<int64_t>(dst_slot) * H + col8) =
        *reinterpret_cast<const uint4*>(dn_y + static_cast<int64_t>(s) * H + col8);
}

__global__ void moe_reduce_k_bf16_add_kernel(
    const uint16_t* __restrict__ dn_slots, // [N, K, H] bf16
    const uint16_t* __restrict__ weights,  // [N, K] bf16
    const uint16_t* __restrict__ sh,       // [N, H] bf16
    uint16_t* __restrict__ out,            // [N, H] bf16
    int K, int H
) {
    const int tok = blockIdx.y;
    const int col8 = (blockIdx.x * 256 + threadIdx.x) * 8;
    if (col8 >= H) return;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    const int64_t slot_base = static_cast<int64_t>(tok) * K;
    for (int k = 0; k < K; ++k) {
        float w = bf16_to_f32(weights[slot_base + k]);
        const uint4 v = *reinterpret_cast<const uint4*>(dn_slots + (slot_base + k) * H + col8);
        a0 = fmaf(bf16_to_f32(v.x & 0xFFFFu), w, a0);
        a1 = fmaf(bf16_to_f32(v.x >> 16),     w, a1);
        a2 = fmaf(bf16_to_f32(v.y & 0xFFFFu), w, a2);
        a3 = fmaf(bf16_to_f32(v.y >> 16),     w, a3);
        a4 = fmaf(bf16_to_f32(v.z & 0xFFFFu), w, a4);
        a5 = fmaf(bf16_to_f32(v.z >> 16),     w, a5);
        a6 = fmaf(bf16_to_f32(v.w & 0xFFFFu), w, a6);
        a7 = fmaf(bf16_to_f32(v.w >> 16),     w, a7);
    }
    const uint4 sv = *reinterpret_cast<const uint4*>(sh + static_cast<int64_t>(tok) * H + col8);
    uint16_t o0 = f32_to_bf16(a0 + bf16_to_f32(sv.x & 0xFFFFu));
    uint16_t o1 = f32_to_bf16(a1 + bf16_to_f32(sv.x >> 16));
    uint16_t o2 = f32_to_bf16(a2 + bf16_to_f32(sv.y & 0xFFFFu));
    uint16_t o3 = f32_to_bf16(a3 + bf16_to_f32(sv.y >> 16));
    uint16_t o4 = f32_to_bf16(a4 + bf16_to_f32(sv.z & 0xFFFFu));
    uint16_t o5 = f32_to_bf16(a5 + bf16_to_f32(sv.z >> 16));
    uint16_t o6 = f32_to_bf16(a6 + bf16_to_f32(sv.w & 0xFFFFu));
    uint16_t o7 = f32_to_bf16(a7 + bf16_to_f32(sv.w >> 16));
    *reinterpret_cast<uint4*>(out + static_cast<int64_t>(tok) * H + col8) = make_uint4(
        static_cast<uint32_t>(o0) | (static_cast<uint32_t>(o1) << 16),
        static_cast<uint32_t>(o2) | (static_cast<uint32_t>(o3) << 16),
        static_cast<uint32_t>(o4) | (static_cast<uint32_t>(o5) << 16),
        static_cast<uint32_t>(o6) | (static_cast<uint32_t>(o7) << 16));
}

// -----------------------------------------------------------------------------
// 22. Fused GDN Prefill Prep: conv1d(K=4) + SiLU + L2-norm(Q,K) + beta/decay gates
//     Replaces 15 PyTorch memory passes (41.9 ms) with 2 single-pass HIP kernels (~3.5 ms)!
// -----------------------------------------------------------------------------
__global__ void gdn_prefill_qk_conv_l2_kernel(
    const uint16_t* __restrict__ conv_buf,  // [3, QKV_DIM] bf16
    const uint16_t* __restrict__ mixed_qkv, // [T, QKV_DIM] bf16
    const uint16_t* __restrict__ w_conv_t,  // [4, QKV_DIM] bf16
    float* __restrict__ q_out,              // [T, N_KH, 128] fp32
    float* __restrict__ k_out,              // [T, N_KH, 128] fp32
    int T, int n_kh, int qkv_dim
) {
    const int h_all = blockIdx.x; // 0 .. 2*n_kh - 1 (0..n_kh-1 = Q, n_kh..2*n_kh-1 = K)
    const int t = blockIdx.y;
    const int lane = threadIdx.x; // 0..31 -> 4 dims/lane = 128
    const bool is_k = h_all >= n_kh;
    const int h = is_k ? (h_all - n_kh) : h_all;
    const int ch0 = h_all * 128 + lane * 4;

    float vals[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int c = ch0 + i;
        float acc = 0.0f;
        #pragma unroll
        for (int tap = 0; tap < 4; ++tap) {
            int tt = t - 3 + tap;
            uint16_t raw = (tt < 0)
                ? conv_buf[static_cast<int64_t>(tt + 3) * qkv_dim + c]
                : mixed_qkv[static_cast<int64_t>(tt) * qkv_dim + c];
            acc = fmaf(bf16_to_f32(raw), bf16_to_f32(w_conv_t[static_cast<int64_t>(tap) * qkv_dim + c]), acc);
        }
        vals[i] = acc / (1.0f + __expf(-acc));
    }

    float ss = (vals[0] * vals[0] + vals[1] * vals[1]) + (vals[2] * vals[2] + vals[3] * vals[3]);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffull, ss, off);
    float inv = rsqrtf(ss + 1.0e-6f);
    if (!is_k) inv *= 0.08838834764831845f; // 1 / sqrt(128)

    float* dst = (is_k ? k_out : q_out) + (static_cast<int64_t>(t) * n_kh + h) * 128 + lane * 4;
    dst[0] = vals[0] * inv;
    dst[1] = vals[1] * inv;
    dst[2] = vals[2] * inv;
    dst[3] = vals[3] * inv;
}

__global__ void gdn_prefill_v_gates_kernel(
    const uint16_t* __restrict__ conv_buf,  // [3, QKV_DIM] bf16
    const uint16_t* __restrict__ mixed_qkv, // [T, QKV_DIM] bf16
    const uint16_t* __restrict__ w_conv_t,  // [4, QKV_DIM] bf16
    const uint16_t* __restrict__ a_p,       // [T, N_VH] bf16
    const uint16_t* __restrict__ b_p,       // [T, N_VH] bf16
    const float* __restrict__ a_exp_neg,    // [N_VH] fp32
    const float* __restrict__ dt_bias,      // [N_VH] fp32
    uint16_t* __restrict__ v_out,           // [T, VAL_DIM] bf16
    float* __restrict__ beta_out,           // [T, N_VH] fp32
    float* __restrict__ decay_out,          // [T, N_VH] fp32
    int T, int key_dim, int val_dim, int n_vh, int qkv_dim
) {
    const int t = blockIdx.y;
    const int d = blockIdx.x * 256 + threadIdx.x;
    if (d < val_dim) {
        int c = 2 * key_dim + d;
        float acc = 0.0f;
        #pragma unroll
        for (int tap = 0; tap < 4; ++tap) {
            int tt = t - 3 + tap;
            uint16_t raw = (tt < 0)
                ? conv_buf[static_cast<int64_t>(tt + 3) * qkv_dim + c]
                : mixed_qkv[static_cast<int64_t>(tt) * qkv_dim + c];
            acc = fmaf(bf16_to_f32(raw), bf16_to_f32(w_conv_t[static_cast<int64_t>(tap) * qkv_dim + c]), acc);
        }
        v_out[static_cast<int64_t>(t) * val_dim + d] = f32_to_bf16(acc / (1.0f + __expf(-acc)));
    }
    if (blockIdx.x == 0 && threadIdx.x < n_vh) {
        int h = threadIdx.x;
        float bv = bf16_to_f32(b_p[static_cast<int64_t>(t) * n_vh + h]);
        float av = bf16_to_f32(a_p[static_cast<int64_t>(t) * n_vh + h]) + dt_bias[h];
        float sp = (av > 20.0f) ? av : log1pf(__expf(av));
        beta_out[static_cast<int64_t>(t) * n_vh + h] = 1.0f / (1.0f + __expf(-bv));
        decay_out[static_cast<int64_t>(t) * n_vh + h] = __expf(a_exp_neg[h] * sp);
    }
}

// -----------------------------------------------------------------------------
// 23. Wave32 HIP Gated RMSNorm (D=128, * w convention, sigmoid or silu gate)
// -----------------------------------------------------------------------------
template<bool GATE_SIGMOID>
__global__ void qwen4_rmsnorm_gated128_kernel(
    const uint16_t* __restrict__ x,    // [N, 128] bf16
    const uint16_t* __restrict__ gate, // [N, 128] bf16
    const float* __restrict__ w_f32,   // [128] fp32
    uint16_t* __restrict__ out,        // [N, 128] bf16
    float eps
) {
    const int row = blockIdx.x;
    const int lane = threadIdx.x; // 0..31 -> 4 dims/lane
    const int64_t base = static_cast<int64_t>(row) * 128 + lane * 4;
    const uint2 xv = *reinterpret_cast<const uint2*>(x + base);
    const uint2 gv = *reinterpret_cast<const uint2*>(gate + base);
    float f0 = bf16_to_f32(xv.x & 0xFFFFu), f1 = bf16_to_f32(xv.x >> 16);
    float f2 = bf16_to_f32(xv.y & 0xFFFFu), f3 = bf16_to_f32(xv.y >> 16);
    float ss = (f0*f0 + f1*f1) + (f2*f2 + f3*f3);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffull, ss, off);
    float inv = rsqrtf(ss * (1.0f / 128.0f) + eps);

    float g0 = bf16_to_f32(gv.x & 0xFFFFu), g1 = bf16_to_f32(gv.x >> 16);
    float g2 = bf16_to_f32(gv.y & 0xFFFFu), g3 = bf16_to_f32(gv.y >> 16);
    auto act = [](float z) -> float {
        float s = 1.0f / (1.0f + __expf(-z));
        return GATE_SIGMOID ? s : (z * s);
    };
    const int d = lane * 4;
    uint16_t o0 = f32_to_bf16(f0 * inv * w_f32[d + 0] * act(g0));
    uint16_t o1 = f32_to_bf16(f1 * inv * w_f32[d + 1] * act(g1));
    uint16_t o2 = f32_to_bf16(f2 * inv * w_f32[d + 2] * act(g2));
    uint16_t o3 = f32_to_bf16(f3 * inv * w_f32[d + 3] * act(g3));
    *reinterpret_cast<uint2*>(out + base) = make_uint2(
        static_cast<uint32_t>(o0) | (static_cast<uint32_t>(o1) << 16),
        static_cast<uint32_t>(o2) | (static_cast<uint32_t>(o3) << 16));
}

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

torch::Tensor launch_moe_rtr_lds_gemv(
    torch::Tensor X, torch::Tensor EIDS, torch::Tensor SLAB_OF, torch::Tensor LOC_OF,
    torch::Tensor C0, torch::Tensor S0, torch::Tensor T0,
    torch::Tensor C1, torch::Tensor S1, torch::Tensor T1,
    torch::Tensor C2, torch::Tensor S2, torch::Tensor T2,
    torch::Tensor C3, torch::Tensor S3, torch::Tensor T3,
    torch::Tensor C4, torch::Tensor S4, torch::Tensor T4,
    torch::Tensor C5, torch::Tensor S5, torch::Tensor T5,
    torch::Tensor C6, torch::Tensor S6, torch::Tensor T6,
    torch::Tensor C7, torch::Tensor S7, torch::Tensor T7,
    int M, int N, int x_div
) {
    int S = EIDS.numel();
    auto Y = torch::empty({S, M}, X.options().dtype(torch::kFloat32));
    hipStream_t stream = at::cuda::getCurrentCUDAStream();
    const auto* c0 = reinterpret_cast<const uint32_t*>(C0.data_ptr()); const auto* s0 = reinterpret_cast<const __half*>(S0.data_ptr()); const auto* t0 = reinterpret_cast<const __half*>(T0.data_ptr());
    const auto* c1 = reinterpret_cast<const uint32_t*>(C1.data_ptr()); const auto* s1 = reinterpret_cast<const __half*>(S1.data_ptr()); const auto* t1 = reinterpret_cast<const __half*>(T1.data_ptr());
    const auto* c2 = reinterpret_cast<const uint32_t*>(C2.data_ptr()); const auto* s2 = reinterpret_cast<const __half*>(S2.data_ptr()); const auto* t2 = reinterpret_cast<const __half*>(T2.data_ptr());
    const auto* c3 = reinterpret_cast<const uint32_t*>(C3.data_ptr()); const auto* s3 = reinterpret_cast<const __half*>(S3.data_ptr()); const auto* t3 = reinterpret_cast<const __half*>(T3.data_ptr());
    const auto* c4 = reinterpret_cast<const uint32_t*>(C4.data_ptr()); const auto* s4 = reinterpret_cast<const __half*>(S4.data_ptr()); const auto* t4 = reinterpret_cast<const __half*>(T4.data_ptr());
    const auto* c5 = reinterpret_cast<const uint32_t*>(C5.data_ptr()); const auto* s5 = reinterpret_cast<const __half*>(S5.data_ptr()); const auto* t5 = reinterpret_cast<const __half*>(T5.data_ptr());
    const auto* c6 = reinterpret_cast<const uint32_t*>(C6.data_ptr()); const auto* s6 = reinterpret_cast<const __half*>(S6.data_ptr()); const auto* t6 = reinterpret_cast<const __half*>(T6.data_ptr());
    const auto* c7 = reinterpret_cast<const uint32_t*>(C7.data_ptr()); const auto* s7 = reinterpret_cast<const __half*>(S7.data_ptr()); const auto* t7 = reinterpret_cast<const __half*>(T7.data_ptr());

    if (N == 2048 || N == 512) {
        if (S > 8 && S <= 64) {
            auto dedup_buf = torch::empty({1 + 10 * S}, EIDS.options().dtype(torch::kInt32));
            int32_t* dp = dedup_buf.data_ptr<int32_t>();
            int32_t* n_uniq_p = dp;
            int32_t* uniq_eids_p = dp + 1;
            int32_t* uniq_cnt_p = dp + 1 + S;
            int32_t* uniq_slots_p = dp + 1 + 2 * S;
            moe_dedup_eids_kernel<<<1, 32, 0, stream>>>(
                EIDS.data_ptr<int32_t>(), uniq_eids_p, uniq_cnt_p, uniq_slots_p, n_uniq_p, S);
            if (N == 2048) {
                dim3 grid((M + 3) / 4, S);
                moe_rtr_fullrow_n2048_dedup_kernel<<<grid, 128, 0, stream>>>(
                    X.data_ptr<float>(), uniq_eids_p, uniq_cnt_p, uniq_slots_p, n_uniq_p,
                    SLAB_OF.data_ptr<int32_t>(), LOC_OF.data_ptr<int32_t>(), Y.data_ptr<float>(),
                    c0, s0, t0, c1, s1, t1, c2, s2, t2, c3, s3, t3, c4, s4, t4, c5, s5, t5, c6, s6, t6, c7, s7, t7,
                    M, x_div, X.stride(0), Y.stride(0));
            } else {
                dim3 grid((M + 15) / 16, S);
                moe_rtr_fullrow_n512_dedup_kernel<<<grid, 128, 0, stream>>>(
                    X.data_ptr<float>(), uniq_eids_p, uniq_cnt_p, uniq_slots_p, n_uniq_p,
                    SLAB_OF.data_ptr<int32_t>(), LOC_OF.data_ptr<int32_t>(), Y.data_ptr<float>(),
                    c0, s0, t0, c1, s1, t1, c2, s2, t2, c3, s3, t3, c4, s4, t4, c5, s5, t5, c6, s6, t6, c7, s7, t7,
                    M, x_div, X.stride(0), Y.stride(0));
            }
            return Y;
        }
        if (N == 2048) {
            dim3 grid((M + 3) / 4, S);
            moe_rtr_fullrow_n2048_kernel<<<grid, 128, 0, stream>>>(
                X.data_ptr<float>(), EIDS.data_ptr<int32_t>(), SLAB_OF.data_ptr<int32_t>(), LOC_OF.data_ptr<int32_t>(),
                Y.data_ptr<float>(),
                c0, s0, t0, c1, s1, t1, c2, s2, t2, c3, s3, t3, c4, s4, t4, c5, s5, t5, c6, s6, t6, c7, s7, t7,
                M, x_div, X.stride(0), Y.stride(0));
            return Y;
        }
        dim3 grid((M + 15) / 16, S);
        moe_rtr_fullrow_n512_kernel<<<grid, 128, 0, stream>>>(
            X.data_ptr<float>(), EIDS.data_ptr<int32_t>(), SLAB_OF.data_ptr<int32_t>(), LOC_OF.data_ptr<int32_t>(),
            Y.data_ptr<float>(),
            c0, s0, t0, c1, s1, t1, c2, s2, t2, c3, s3, t3, c4, s4, t4, c5, s5, t5, c6, s6, t6, c7, s7, t7,
            M, x_div, X.stride(0), Y.stride(0));
        return Y;
    }

    constexpr int WARPS = 4;
    constexpr int RPW = 2;
    dim3 grid((M + WARPS * RPW - 1) / (WARPS * RPW), S);
    moe_rtr_lds_gemv_kernel<WARPS, RPW><<<grid, WARPS * 32, 0, stream>>>(
        X.data_ptr<float>(), EIDS.data_ptr<int32_t>(), SLAB_OF.data_ptr<int32_t>(), LOC_OF.data_ptr<int32_t>(),
        Y.data_ptr<float>(),
        c0, s0, t0, c1, s1, t1, c2, s2, t2, c3, s3, t3, c4, s4, t4, c5, s5, t5, c6, s6, t6, c7, s7, t7,
        M, N, x_div, X.stride(0), Y.stride(0)
    );
    return Y;
}

torch::Tensor launch_moe_swiglu_fwht512(torch::Tensor gu_y, torch::Tensor s_in_all, torch::Tensor eids) {
    int S = eids.numel();
    auto out = torch::empty({S, 512}, gu_y.options());
    hipStream_t stream = at::cuda::getCurrentCUDAStream();
    moe_swiglu_fwht512_kernel<<<S, 256, 0, stream>>>(
        gu_y.data_ptr<float>(), s_in_all.data_ptr<float>(), eids.data_ptr<int32_t>(), out.data_ptr<float>());
    return out;
}

torch::Tensor launch_moe_weighted_sum_add(torch::Tensor dn_y, torch::Tensor weights, torch::Tensor sh) {
    int T = weights.size(0);
    int K = weights.size(1);
    int H = sh.size(1);
    auto out = torch::empty_like(sh);
    hipStream_t stream = at::cuda::getCurrentCUDAStream();
    dim3 grid((H + 255) / 256, T);
    moe_weighted_sum_add_kernel<<<grid, 256, 0, stream>>>(
        dn_y.data_ptr<float>(),
        reinterpret_cast<const uint16_t*>(weights.data_ptr()),
        reinterpret_cast<const uint16_t*>(sh.data_ptr()),
        reinterpret_cast<uint16_t*>(out.data_ptr()),
        K, H);
    return out;
}

torch::Tensor launch_gdn_decode_bt1(
    torch::Tensor conv_buf, torch::Tensor qkv_new, torch::Tensor w_conv_t,
    torch::Tensor z, torch::Tensor b_raw, torch::Tensor a_raw,
    torch::Tensor a_exp_neg, torch::Tensor dt_bias, torch::Tensor norm_w,
    torch::Tensor S, float eps, int n_k_heads, int n_v_heads, bool gate_sigmoid
) {
    int key_dim = n_k_heads * 128;
    int val_dim = n_v_heads * 128;
    int qkv_dim = 2 * key_dim + val_dim;
    auto conv_out = torch::empty({qkv_dim}, qkv_new.options());
    auto out_core = torch::empty({1, 1, val_dim}, qkv_new.options());
    hipStream_t stream = at::cuda::getCurrentCUDAStream();

    gdn_conv1d_silu_bt1_kernel<<<(qkv_dim + 255) / 256, 256, 0, stream>>>(
        reinterpret_cast<uint16_t*>(conv_buf.data_ptr()),
        reinterpret_cast<const uint16_t*>(qkv_new.data_ptr()),
        reinterpret_cast<const uint16_t*>(w_conv_t.data_ptr()),
        reinterpret_cast<uint16_t*>(conv_out.data_ptr()),
        qkv_dim);

    int rep = n_v_heads / n_k_heads;
    if (gate_sigmoid) {
        gdn_step_rmsnorm_bt1_kernel<true><<<n_v_heads, 256, 0, stream>>>(
            reinterpret_cast<const uint16_t*>(conv_out.data_ptr()),
            reinterpret_cast<const uint16_t*>(z.data_ptr()),
            reinterpret_cast<const uint16_t*>(b_raw.data_ptr()),
            reinterpret_cast<const uint16_t*>(a_raw.data_ptr()),
            a_exp_neg.data_ptr<float>(), dt_bias.data_ptr<float>(), norm_w.data_ptr<float>(),
            S.data_ptr<float>(), reinterpret_cast<uint16_t*>(out_core.data_ptr()),
            eps, key_dim, rep);
    } else {
        gdn_step_rmsnorm_bt1_kernel<false><<<n_v_heads, 256, 0, stream>>>(
            reinterpret_cast<const uint16_t*>(conv_out.data_ptr()),
            reinterpret_cast<const uint16_t*>(z.data_ptr()),
            reinterpret_cast<const uint16_t*>(b_raw.data_ptr()),
            reinterpret_cast<const uint16_t*>(a_raw.data_ptr()),
            a_exp_neg.data_ptr<float>(), dt_bias.data_ptr<float>(), norm_w.data_ptr<float>(),
            S.data_ptr<float>(), reinterpret_cast<uint16_t*>(out_core.data_ptr()),
            eps, key_dim, rep);
    }
    return out_core;
}

torch::Tensor launch_gdn_verify_tk(
    torch::Tensor conv_buf, std::optional<torch::Tensor> conv_hist,
    torch::Tensor qkv_new, torch::Tensor w_conv_t,
    torch::Tensor z, torch::Tensor b_raw, torch::Tensor a_raw,
    torch::Tensor a_exp_neg, torch::Tensor dt_bias, torch::Tensor norm_w,
    torch::Tensor S, std::optional<torch::Tensor> S_hist,
    float eps, int n_k_heads, int n_v_heads, bool gate_sigmoid
) {
    int T = qkv_new.size(1);
    int key_dim = n_k_heads * 128;
    int val_dim = n_v_heads * 128;
    int qkv_dim = 2 * key_dim + val_dim;
    auto conv_out = torch::empty({T, qkv_dim}, qkv_new.options());
    auto out_core = torch::empty({1, T, val_dim}, qkv_new.options());
    hipStream_t stream = at::cuda::getCurrentCUDAStream();

    uint16_t* ch_ptr = conv_hist ? reinterpret_cast<uint16_t*>(conv_hist->data_ptr()) : nullptr;
    float* sh_ptr = S_hist ? S_hist->data_ptr<float>() : nullptr;

    gdn_conv1d_silu_tk_kernel<<<(qkv_dim + 255) / 256, 256, 0, stream>>>(
        reinterpret_cast<uint16_t*>(conv_buf.data_ptr()),
        ch_ptr,
        reinterpret_cast<const uint16_t*>(qkv_new.data_ptr()),
        reinterpret_cast<const uint16_t*>(w_conv_t.data_ptr()),
        reinterpret_cast<uint16_t*>(conv_out.data_ptr()),
        T, qkv_dim);

    int rep = n_v_heads / n_k_heads;
    if (gate_sigmoid) {
        gdn_step_rmsnorm_tk_kernel<true><<<n_v_heads, 256, 0, stream>>>(
            reinterpret_cast<const uint16_t*>(conv_out.data_ptr()),
            reinterpret_cast<const uint16_t*>(z.data_ptr()),
            reinterpret_cast<const uint16_t*>(b_raw.data_ptr()),
            reinterpret_cast<const uint16_t*>(a_raw.data_ptr()),
            a_exp_neg.data_ptr<float>(), dt_bias.data_ptr<float>(), norm_w.data_ptr<float>(),
            S.data_ptr<float>(), sh_ptr, reinterpret_cast<uint16_t*>(out_core.data_ptr()),
            eps, T, key_dim, val_dim, qkv_dim, n_v_heads, rep);
    } else {
        gdn_step_rmsnorm_tk_kernel<false><<<n_v_heads, 256, 0, stream>>>(
            reinterpret_cast<const uint16_t*>(conv_out.data_ptr()),
            reinterpret_cast<const uint16_t*>(z.data_ptr()),
            reinterpret_cast<const uint16_t*>(b_raw.data_ptr()),
            reinterpret_cast<const uint16_t*>(a_raw.data_ptr()),
            a_exp_neg.data_ptr<float>(), dt_bias.data_ptr<float>(), norm_w.data_ptr<float>(),
            S.data_ptr<float>(), sh_ptr, reinterpret_cast<uint16_t*>(out_core.data_ptr()),
            eps, T, key_dim, val_dim, qkv_dim, n_v_heads, rep);
    }
    return out_core;
}

std::vector<torch::Tensor> launch_router_topk8(torch::Tensor x, torch::Tensor w) {
    int T = x.size(0);
    int H = w.size(1);
    auto logits = torch::empty({T, 257}, x.options().dtype(torch::kFloat32));
    auto topk_w = torch::empty({T, 8}, x.options());
    auto topk_idx = torch::empty({T, 8}, x.options().dtype(torch::kInt32));
    auto sh_sig = torch::empty({T, 1}, x.options());
    hipStream_t stream = at::cuda::getCurrentCUDAStream();
    const auto* xp = reinterpret_cast<const uint16_t*>(x.data_ptr());
    if (w.dtype() == torch::kBFloat16 && (H % 2048) == 0) {
        const auto* wp = reinterpret_cast<const uint16_t*>(w.data_ptr());
        if (T == 1) router_gemv_bf16_tk_kernel<1><<<257, 128, 0, stream>>>(xp, wp, logits.data_ptr<float>(), H);
        else if (T == 2) router_gemv_bf16_tk_kernel<2><<<257, 128, 0, stream>>>(xp, wp, logits.data_ptr<float>(), H);
        else if (T == 3) router_gemv_bf16_tk_kernel<3><<<257, 128, 0, stream>>>(xp, wp, logits.data_ptr<float>(), H);
        else if (T == 4) router_gemv_bf16_tk_kernel<4><<<257, 128, 0, stream>>>(xp, wp, logits.data_ptr<float>(), H);
        else if (T == 5) router_gemv_bf16_tk_kernel<5><<<257, 128, 0, stream>>>(xp, wp, logits.data_ptr<float>(), H);
        else if (T == 6) router_gemv_bf16_tk_kernel<6><<<257, 128, 0, stream>>>(xp, wp, logits.data_ptr<float>(), H);
    } else {
        for (int t = 0; t < T; ++t) {
            router_gemv_f32_kernel<<<257, 64, 0, stream>>>(
                xp + static_cast<int64_t>(t) * H,
                w.data_ptr<float>(), logits.data_ptr<float>() + static_cast<int64_t>(t) * 257, H);
        }
    }
    router_softmax_topk8_kernel<<<T, 256, 0, stream>>>(
        logits.data_ptr<float>(),
        reinterpret_cast<uint16_t*>(topk_w.data_ptr()),
        topk_idx.data_ptr<int32_t>(),
        reinterpret_cast<uint16_t*>(sh_sig.data_ptr()));
    return {topk_w, topk_idx, sh_sig};
}

std::vector<torch::Tensor> launch_hc_up_mix_inj(
    torch::Tensor mix_w, torch::Tensor w_up_i8, torch::Tensor sc_up,
    torch::Tensor h_norm, torch::Tensor inj_raw, int H, float inv_c
) {
    int T = mix_w.size(1);
    auto mixed = torch::empty({1, T, H}, mix_w.options());
    auto inj = torch::empty({1, T, 4}, mix_w.options());
    hipStream_t stream = at::cuda::getCurrentCUDAStream();
    const auto* mp = reinterpret_cast<const uint16_t*>(mix_w.data_ptr());
    const auto* wp = w_up_i8.data_ptr<int8_t>();
    const auto* sp = reinterpret_cast<const __half*>(sc_up.data_ptr());
    const auto* hp = reinterpret_cast<const uint16_t*>(h_norm.data_ptr());
    const auto* irp = reinterpret_cast<const uint16_t*>(inj_raw.data_ptr());
    auto* mop = reinterpret_cast<uint16_t*>(mixed.data_ptr());
    auto* iop = reinterpret_cast<uint16_t*>(inj.data_ptr());
    int grid = (H + 3) / 4;
    if (T == 1) hc_up_mix_inj_tk_kernel<1><<<grid, 128, 0, stream>>>(mp, wp, sp, hp, irp, mop, iop, H, inv_c);
    else if (T == 2) hc_up_mix_inj_tk_kernel<2><<<grid, 128, 0, stream>>>(mp, wp, sp, hp, irp, mop, iop, H, inv_c);
    else if (T == 3) hc_up_mix_inj_tk_kernel<3><<<grid, 128, 0, stream>>>(mp, wp, sp, hp, irp, mop, iop, H, inv_c);
    else if (T == 4) hc_up_mix_inj_tk_kernel<4><<<grid, 128, 0, stream>>>(mp, wp, sp, hp, irp, mop, iop, H, inv_c);
    else if (T == 5) hc_up_mix_inj_tk_kernel<5><<<grid, 128, 0, stream>>>(mp, wp, sp, hp, irp, mop, iop, H, inv_c);
    else if (T == 6) hc_up_mix_inj_tk_kernel<6><<<grid, 128, 0, stream>>>(mp, wp, sp, hp, irp, mop, iop, H, inv_c);
    return {mixed, inj};
}

void launch_write_kv_q8_t1(
    torch::Tensor k_new, torch::Tensor v_new, std::optional<torch::Tensor> pos_t, int64_t pos_val,
    torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor k_scale, torch::Tensor v_scale
) {
    int H_kv = k_cache.size(1);
    int cap = k_cache.size(2);
    const int64_t* pp = pos_t ? pos_t->data_ptr<int64_t>() : nullptr;
    hipStream_t stream = at::cuda::getCurrentCUDAStream();
    write_kv_q8_t1_kernel<<<H_kv * 2, 256, 0, stream>>>(
        reinterpret_cast<const uint16_t*>(k_new.data_ptr()),
        reinterpret_cast<const uint16_t*>(v_new.data_ptr()),
        pp, pos_val,
        k_cache.data_ptr<int8_t>(), v_cache.data_ptr<int8_t>(),
        reinterpret_cast<__half*>(k_scale.data_ptr()),
        reinterpret_cast<__half*>(v_scale.data_ptr()),
        H_kv, cap);
}

torch::Tensor launch_dense_q8_attn_t1(
    torch::Tensor q, torch::Tensor k_buf, torch::Tensor v_buf,
    torch::Tensor k_sc, torch::Tensor v_sc, torch::Tensor pos_t, float scale
) {
    int H_q = q.size(1);
    int H_kv = k_buf.size(1);
    int cap = k_buf.size(2);
    auto m_part = torch::empty({H_q, ATTN_SPLITS}, q.options().dtype(torch::kFloat32));
    auto l_part = torch::empty({H_q, ATTN_SPLITS}, q.options().dtype(torch::kFloat32));
    auto o_part = torch::empty({H_q, ATTN_SPLITS, 256}, q.options().dtype(torch::kFloat32));
    auto out = torch::empty({1, H_q, 1, 256}, q.options());
    hipStream_t stream = at::cuda::getCurrentCUDAStream();
    dim3 grid(H_q, ATTN_SPLITS);
    dense_q8_attn_split_t1_kernel<<<grid, 32, 0, stream>>>(
        reinterpret_cast<const uint16_t*>(q.data_ptr()),
        k_buf.data_ptr<int8_t>(), v_buf.data_ptr<int8_t>(),
        reinterpret_cast<const __half*>(k_sc.data_ptr()),
        reinterpret_cast<const __half*>(v_sc.data_ptr()),
        pos_t.data_ptr<int32_t>(),
        m_part.data_ptr<float>(), l_part.data_ptr<float>(), o_part.data_ptr<float>(),
        scale, H_q / H_kv, k_buf.stride(1), k_buf.stride(2), k_sc.stride(1), k_sc.stride(2), cap);
    dense_q8_attn_reduce_t1_kernel<<<H_q, 256, 0, stream>>>(
        m_part.data_ptr<float>(), l_part.data_ptr<float>(), o_part.data_ptr<float>(),
        reinterpret_cast<uint16_t*>(out.data_ptr()));
    return out;
}

void launch_write_kv_q4(
    torch::Tensor k_new, torch::Tensor v_new, std::optional<torch::Tensor> pos_t, int64_t start_pos,
    torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor k_scale, torch::Tensor v_scale
) {
    int H_kv = k_cache.size(1);
    int T = k_new.size(2);
    int cap = k_cache.size(2);
    const int64_t* pp = pos_t ? pos_t->data_ptr<int64_t>() : nullptr;
    hipStream_t stream = at::cuda::getCurrentCUDAStream();
    dim3 grid(T, H_kv * 2);
    write_kv_q4_kernel<<<grid, 256, 0, stream>>>(
        reinterpret_cast<const uint16_t*>(k_new.data_ptr()),
        reinterpret_cast<const uint16_t*>(v_new.data_ptr()),
        pp, start_pos,
        k_cache.data_ptr<uint8_t>(), v_cache.data_ptr<uint8_t>(),
        reinterpret_cast<__half*>(k_scale.data_ptr()),
        reinterpret_cast<__half*>(v_scale.data_ptr()),
        H_kv, T, cap);
}

torch::Tensor launch_dense_q4_attn_t1(
    torch::Tensor q, torch::Tensor k_buf, torch::Tensor v_buf,
    torch::Tensor k_sc, torch::Tensor v_sc, torch::Tensor pos_t, float scale
) {
    int H_q = q.size(1);
    int H_kv = k_buf.size(1);
    int cap = k_buf.size(2);
    auto m_part = torch::empty({H_q, ATTN_SPLITS}, q.options().dtype(torch::kFloat32));
    auto l_part = torch::empty({H_q, ATTN_SPLITS}, q.options().dtype(torch::kFloat32));
    auto o_part = torch::empty({H_q, ATTN_SPLITS, 256}, q.options().dtype(torch::kFloat32));
    auto out = torch::empty({1, H_q, 1, 256}, q.options());
    hipStream_t stream = at::cuda::getCurrentCUDAStream();
    dim3 grid(H_q, ATTN_SPLITS);
    dense_q4_attn_split_t1_kernel<<<grid, 32, 0, stream>>>(
        reinterpret_cast<const uint16_t*>(q.data_ptr()),
        k_buf.data_ptr<uint8_t>(), v_buf.data_ptr<uint8_t>(),
        reinterpret_cast<const __half*>(k_sc.data_ptr()),
        reinterpret_cast<const __half*>(v_sc.data_ptr()),
        pos_t.data_ptr<int32_t>(),
        m_part.data_ptr<float>(), l_part.data_ptr<float>(), o_part.data_ptr<float>(),
        scale, H_q / H_kv, k_buf.stride(1), k_buf.stride(2), k_sc.stride(1), k_sc.stride(2), cap);
    dense_q8_attn_reduce_t1_kernel<<<H_q, 256, 0, stream>>>(
        m_part.data_ptr<float>(), l_part.data_ptr<float>(), o_part.data_ptr<float>(),
        reinterpret_cast<uint16_t*>(out.data_ptr()));
    return out;
}

torch::Tensor launch_qsa_sparse_attn(
    torch::Tensor q, torch::Tensor k_buf, torch::Tensor v_buf,
    torch::Tensor k_sc, torch::Tensor v_sc, torch::Tensor top_g, torch::Tensor pos_t,
    float scale, int kv_mode_id
) {
    int H_q = q.size(1);
    int T = q.size(2);
    int H_kv = k_buf.size(1);
    int cap = k_buf.size(2);
    int G = top_g.size(2);
    auto out = torch::empty({1, H_q, T, 256}, q.options());
    hipStream_t stream = at::cuda::getCurrentCUDAStream();
    const auto* qp = reinterpret_cast<const uint16_t*>(q.data_ptr());
    const auto* kp = reinterpret_cast<const uint8_t*>(k_buf.data_ptr());
    const auto* vp = reinterpret_cast<const uint8_t*>(v_buf.data_ptr());
    const auto* ksp = reinterpret_cast<const __half*>(k_sc.data_ptr());
    const auto* vsp = reinterpret_cast<const __half*>(v_sc.data_ptr());
    const auto* tgp = top_g.data_ptr<int32_t>();
    const auto* pp = pos_t.data_ptr<int32_t>();
    int64_t k_sh = k_buf.stride(1), k_sn = k_buf.stride(2);
    int64_t ks_sh = k_sc.stride(1), ks_sn = k_sc.stride(2);
    int64_t g_st = top_g.stride(1);

    if (T <= 6) {
        auto m_part = torch::empty({H_q, T, QSA_SPLITS}, q.options().dtype(torch::kFloat32));
        auto l_part = torch::empty({H_q, T, QSA_SPLITS}, q.options().dtype(torch::kFloat32));
        auto o_part = torch::empty({H_q, T, QSA_SPLITS, 256}, q.options().dtype(torch::kFloat32));
        dim3 grid(H_kv, T, QSA_SPLITS);
        if (kv_mode_id == 2) {
            qsa_sparse_gqa8_kernel<2, QSA_SPLITS><<<grid, 256, 0, stream>>>(
                qp, kp, vp, ksp, vsp, tgp, pp,
                m_part.data_ptr<float>(), l_part.data_ptr<float>(), o_part.data_ptr<float>(), nullptr,
                scale, G, T, cap, k_sh, k_sn, ks_sh, ks_sn, g_st);
        } else {
            qsa_sparse_gqa8_kernel<1, QSA_SPLITS><<<grid, 256, 0, stream>>>(
                qp, kp, vp, ksp, vsp, tgp, pp,
                m_part.data_ptr<float>(), l_part.data_ptr<float>(), o_part.data_ptr<float>(), nullptr,
                scale, G, T, cap, k_sh, k_sn, ks_sh, ks_sn, g_st);
        }
        qsa_sparse_reduce_kernel<<<dim3(H_q, T), 256, 0, stream>>>(
            m_part.data_ptr<float>(), l_part.data_ptr<float>(), o_part.data_ptr<float>(),
            reinterpret_cast<uint16_t*>(out.data_ptr()), T);
    } else {
        dim3 grid(H_kv, T);
        if (kv_mode_id == 2) {
#if defined(LAMQ_HIP_GFX12)
            qsa_sparse_wmma_kernel<2><<<grid, 128, 0, stream>>>(
                qp, kp, vp, ksp, vsp, tgp, pp,
                reinterpret_cast<uint16_t*>(out.data_ptr()),
                scale, G, T, cap, k_sh, k_sn, ks_sh, ks_sn, g_st);
#else
            qsa_sparse_gqa8_kernel<2, 1><<<grid, 256, 0, stream>>>(
                qp, kp, vp, ksp, vsp, tgp, pp,
                nullptr, nullptr, nullptr, reinterpret_cast<uint16_t*>(out.data_ptr()),
                scale, G, T, cap, k_sh, k_sn, ks_sh, ks_sn, g_st);
#endif
        } else {
#if defined(LAMQ_HIP_GFX12)
            qsa_sparse_wmma_kernel<1><<<grid, 128, 0, stream>>>(
                qp, kp, vp, ksp, vsp, tgp, pp,
                reinterpret_cast<uint16_t*>(out.data_ptr()),
                scale, G, T, cap, k_sh, k_sn, ks_sh, ks_sn, g_st);
#else
            qsa_sparse_gqa8_kernel<1, 1><<<grid, 256, 0, stream>>>(
                qp, kp, vp, ksp, vsp, tgp, pp,
                nullptr, nullptr, nullptr, reinterpret_cast<uint16_t*>(out.data_ptr()),
                scale, G, T, cap, k_sh, k_sn, ks_sh, ks_sn, g_st);
#endif
        }
    }
    return out;
}

torch::Tensor launch_qsa_score_groups_t1(
    torch::Tensor iq, torch::Tensor comp, torch::Tensor pos_t, int keep, int gs
) {
    int T = iq.size(1);
    int G = comp.size(1);
    auto ranks = torch::empty({T, G}, iq.options().dtype(torch::kInt64));
    hipStream_t stream = at::cuda::getCurrentCUDAStream();
    const auto* iqp = reinterpret_cast<const uint16_t*>(iq.data_ptr());
    const auto* cp = reinterpret_cast<const uint16_t*>(comp.data_ptr());
    const auto* pp = pos_t.data_ptr<int32_t>();
    auto* rp = ranks.data_ptr<int64_t>();
    int grid = (G + 3) / 4;
    if (T == 1) qsa_score_groups_tk_kernel<1><<<grid, 128, 0, stream>>>(iqp, cp, pp, rp, G, gs);
    else if (T == 2) qsa_score_groups_tk_kernel<2><<<grid, 128, 0, stream>>>(iqp, cp, pp, rp, G, gs);
    else if (T == 3) qsa_score_groups_tk_kernel<3><<<grid, 128, 0, stream>>>(iqp, cp, pp, rp, G, gs);
    else if (T == 4) qsa_score_groups_tk_kernel<4><<<grid, 128, 0, stream>>>(iqp, cp, pp, rp, G, gs);
    else if (T == 5) qsa_score_groups_tk_kernel<5><<<grid, 128, 0, stream>>>(iqp, cp, pp, rp, G, gs);
    else if (T == 6) qsa_score_groups_tk_kernel<6><<<grid, 128, 0, stream>>>(iqp, cp, pp, rp, G, gs);
    auto top_idx = std::get<1>(ranks.topk(keep, -1, true, true));
    return top_idx.to(torch::kInt32).view({1, T, keep});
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

void launch_dequant_trellis_batch(
    torch::Tensor EIDS, torch::Tensor SLAB_OF, torch::Tensor LOC_OF, torch::Tensor W_out,
    torch::Tensor C0, torch::Tensor S0, torch::Tensor T0,
    torch::Tensor C1, torch::Tensor S1, torch::Tensor T1,
    torch::Tensor C2, torch::Tensor S2, torch::Tensor T2,
    torch::Tensor C3, torch::Tensor S3, torch::Tensor T3,
    torch::Tensor C4, torch::Tensor S4, torch::Tensor T4,
    torch::Tensor C5, torch::Tensor S5, torch::Tensor T5,
    torch::Tensor C6, torch::Tensor S6, torch::Tensor T6,
    torch::Tensor C7, torch::Tensor S7, torch::Tensor T7,
    int M, int N
) {
    int B_exp = EIDS.numel();
    int nch = N >> 4;
    int total_chunks = M * nch;
    hipStream_t stream = at::cuda::getCurrentCUDAStream();
    dim3 grid((total_chunks + 127) / 128, B_exp);
    dequant_trellis_batch_kernel<<<grid, 128, 0, stream>>>(
        EIDS.data_ptr<int32_t>(), SLAB_OF.data_ptr<int32_t>(), LOC_OF.data_ptr<int32_t>(),
        reinterpret_cast<uint16_t*>(W_out.data_ptr()),
        reinterpret_cast<const uint32_t*>(C0.data_ptr()), reinterpret_cast<const __half*>(S0.data_ptr()), reinterpret_cast<const __half*>(T0.data_ptr()),
        reinterpret_cast<const uint32_t*>(C1.data_ptr()), reinterpret_cast<const __half*>(S1.data_ptr()), reinterpret_cast<const __half*>(T1.data_ptr()),
        reinterpret_cast<const uint32_t*>(C2.data_ptr()), reinterpret_cast<const __half*>(S2.data_ptr()), reinterpret_cast<const __half*>(T2.data_ptr()),
        reinterpret_cast<const uint32_t*>(C3.data_ptr()), reinterpret_cast<const __half*>(S3.data_ptr()), reinterpret_cast<const __half*>(T3.data_ptr()),
        reinterpret_cast<const uint32_t*>(C4.data_ptr()), reinterpret_cast<const __half*>(S4.data_ptr()), reinterpret_cast<const __half*>(T4.data_ptr()),
        reinterpret_cast<const uint32_t*>(C5.data_ptr()), reinterpret_cast<const __half*>(S5.data_ptr()), reinterpret_cast<const __half*>(T5.data_ptr()),
        reinterpret_cast<const uint32_t*>(C6.data_ptr()), reinterpret_cast<const __half*>(S6.data_ptr()), reinterpret_cast<const __half*>(T6.data_ptr()),
        reinterpret_cast<const uint32_t*>(C7.data_ptr()), reinterpret_cast<const __half*>(S7.data_ptr()), reinterpret_cast<const __half*>(T7.data_ptr()),
        M, N);
}

torch::Tensor launch_moe_swiglu_fwht512_bf16(torch::Tensor gu_y, torch::Tensor s_in_all, torch::Tensor eids) {
    int S = eids.numel();
    auto out = torch::empty({S, 512}, gu_y.options());
    hipStream_t stream = at::cuda::getCurrentCUDAStream();
    moe_swiglu_fwht512_bf16_kernel<<<S, 256, 0, stream>>>(
        reinterpret_cast<const uint16_t*>(gu_y.data_ptr()),
        s_in_all.data_ptr<float>(), eids.data_ptr<int32_t>(),
        reinterpret_cast<uint16_t*>(out.data_ptr()));
    return out;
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

torch::Tensor launch_qsa_relu_sum_mask_fp32(torch::Tensor dots, torch::Tensor pos_t, int gs) {
    int n = dots.size(0);
    int G = dots.size(2);
    auto sc = torch::empty({n, G}, dots.options().dtype(torch::kFloat32));
    hipStream_t stream = at::cuda::getCurrentCUDAStream();
    dim3 grid((G + 255) / 256, n);
    qsa_relu_sum_mask_fp32_kernel<<<grid, 256, 0, stream>>>(
        reinterpret_cast<const uint16_t*>(dots.data_ptr()),
        pos_t.data_ptr<int32_t>(), sc.data_ptr<float>(), G, gs);
    return sc;
}

torch::Tensor launch_qsa_relu_sum_mask_fp16(torch::Tensor dots, torch::Tensor pos_t, int gs) {
    int n = dots.size(0);
    int G = dots.size(2);
    auto sc = torch::empty({n, G}, dots.options().dtype(torch::kFloat16));
    hipStream_t stream = at::cuda::getCurrentCUDAStream();
    dim3 grid((G + 255) / 256, n);
    qsa_relu_sum_mask_fp16_kernel<<<grid, 256, 0, stream>>>(
        reinterpret_cast<const uint16_t*>(dots.data_ptr()),
        pos_t.data_ptr<int32_t>(), reinterpret_cast<__half*>(sc.data_ptr()), G, gs);
    return sc;
}

bool has_gfx12_fp8() {
#if defined(LAMQ_HIP_GFX12)
    return true;
#else
    return false;
#endif
}

std::vector<torch::Tensor> launch_quant_bf16_to_fp8_rowwise(torch::Tensor x_bf16) {
#if defined(LAMQ_HIP_GFX12)
    int T = x_bf16.size(0);
    int K = x_bf16.size(1);
    auto x_fp8 = torch::empty({T, K}, x_bf16.options().dtype(torch::kFloat8_e4m3fn));
    auto x_sc = torch::empty({T, 1}, x_bf16.options().dtype(torch::kFloat32));
    hipStream_t stream = at::cuda::getCurrentCUDAStream();
    quant_bf16_to_fp8_rowwise_kernel<<<T, 256, 0, stream>>>(
        reinterpret_cast<const uint16_t*>(x_bf16.data_ptr()),
        reinterpret_cast<uint8_t*>(x_fp8.data_ptr()),
        x_sc.data_ptr<float>(), K);
    return {x_fp8, x_sc};
#else
    TORCH_CHECK(false, "FP8 prefill requires gfx12");
#endif
}

std::vector<torch::Tensor> launch_quant_f32_to_fp8_rowwise(torch::Tensor x_f32) {
#if defined(LAMQ_HIP_GFX12)
    int T = x_f32.size(0);
    int K = x_f32.size(1);
    auto x_fp8 = torch::empty({T, K}, x_f32.options().dtype(torch::kFloat8_e4m3fn));
    auto x_sc = torch::empty({T}, x_f32.options().dtype(torch::kFloat32));
    hipStream_t stream = at::cuda::getCurrentCUDAStream();
    quant_f32_to_fp8_rowwise_kernel<<<T, 256, 0, stream>>>(
        x_f32.data_ptr<float>(),
        reinterpret_cast<uint8_t*>(x_fp8.data_ptr()),
        x_sc.data_ptr<float>(), K);
    return {x_fp8, x_sc};
#else
    TORCH_CHECK(false, "FP8 prefill requires gfx12");
#endif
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

void launch_dequant_trellis_batch_fp8(
    torch::Tensor EIDS, torch::Tensor SLAB_OF, torch::Tensor LOC_OF, torch::Tensor W_out,
    torch::Tensor C0, torch::Tensor S0, torch::Tensor T0,
    torch::Tensor C1, torch::Tensor S1, torch::Tensor T1,
    torch::Tensor C2, torch::Tensor S2, torch::Tensor T2,
    torch::Tensor C3, torch::Tensor S3, torch::Tensor T3,
    torch::Tensor C4, torch::Tensor S4, torch::Tensor T4,
    torch::Tensor C5, torch::Tensor S5, torch::Tensor T5,
    torch::Tensor C6, torch::Tensor S6, torch::Tensor T6,
    torch::Tensor C7, torch::Tensor S7, torch::Tensor T7,
    int M, int N
) {
#if defined(LAMQ_HIP_GFX12)
    int B_exp = EIDS.numel();
    hipStream_t stream = at::cuda::getCurrentCUDAStream();
    if (N == 2048) {
        dim3 grid(M, B_exp);
        dequant_trellis_batch_n2048_fp8_kernel<<<grid, 128, 0, stream>>>(
            EIDS.data_ptr<int32_t>(), SLAB_OF.data_ptr<int32_t>(), LOC_OF.data_ptr<int32_t>(),
            reinterpret_cast<uint8_t*>(W_out.data_ptr()),
            reinterpret_cast<const uint32_t*>(C0.data_ptr()), reinterpret_cast<const __half*>(T0.data_ptr()),
            reinterpret_cast<const uint32_t*>(C1.data_ptr()), reinterpret_cast<const __half*>(T1.data_ptr()),
            reinterpret_cast<const uint32_t*>(C2.data_ptr()), reinterpret_cast<const __half*>(T2.data_ptr()),
            reinterpret_cast<const uint32_t*>(C3.data_ptr()), reinterpret_cast<const __half*>(T3.data_ptr()),
            reinterpret_cast<const uint32_t*>(C4.data_ptr()), reinterpret_cast<const __half*>(T4.data_ptr()),
            reinterpret_cast<const uint32_t*>(C5.data_ptr()), reinterpret_cast<const __half*>(T5.data_ptr()),
            reinterpret_cast<const uint32_t*>(C6.data_ptr()), reinterpret_cast<const __half*>(T6.data_ptr()),
            reinterpret_cast<const uint32_t*>(C7.data_ptr()), reinterpret_cast<const __half*>(T7.data_ptr()),
            M);
    } else {
        dim3 grid((M + 3) / 4, B_exp);
        dequant_trellis_batch_n512_fp8_kernel<<<grid, 128, 0, stream>>>(
            EIDS.data_ptr<int32_t>(), SLAB_OF.data_ptr<int32_t>(), LOC_OF.data_ptr<int32_t>(),
            reinterpret_cast<uint8_t*>(W_out.data_ptr()),
            reinterpret_cast<const uint32_t*>(C0.data_ptr()), reinterpret_cast<const __half*>(T0.data_ptr()),
            reinterpret_cast<const uint32_t*>(C1.data_ptr()), reinterpret_cast<const __half*>(T1.data_ptr()),
            reinterpret_cast<const uint32_t*>(C2.data_ptr()), reinterpret_cast<const __half*>(T2.data_ptr()),
            reinterpret_cast<const uint32_t*>(C3.data_ptr()), reinterpret_cast<const __half*>(T3.data_ptr()),
            reinterpret_cast<const uint32_t*>(C4.data_ptr()), reinterpret_cast<const __half*>(T4.data_ptr()),
            reinterpret_cast<const uint32_t*>(C5.data_ptr()), reinterpret_cast<const __half*>(T5.data_ptr()),
            reinterpret_cast<const uint32_t*>(C6.data_ptr()), reinterpret_cast<const __half*>(T6.data_ptr()),
            reinterpret_cast<const uint32_t*>(C7.data_ptr()), reinterpret_cast<const __half*>(T7.data_ptr()),
            M);
    }
#else
    TORCH_CHECK(false, "FP8 prefill requires gfx12");
#endif
}

std::vector<torch::Tensor> launch_moe_swiglu_fwht512_fp8_rescaled(
    torch::Tensor gu_y, torch::Tensor x_gu_sc, torch::Tensor s_in_all, torch::Tensor eids,
    torch::Tensor SLAB_OF, torch::Tensor LOC_OF,
    torch::Tensor S0, torch::Tensor S1, torch::Tensor S2, torch::Tensor S3,
    torch::Tensor S4, torch::Tensor S5, torch::Tensor S6, torch::Tensor S7
) {
#if defined(LAMQ_HIP_GFX12)
    int S = eids.numel();
    auto out_fp8 = torch::empty({S, 512}, gu_y.options().dtype(torch::kFloat8_e4m3fn));
    auto out_sc = torch::empty({S}, gu_y.options().dtype(torch::kFloat32));
    hipStream_t stream = at::cuda::getCurrentCUDAStream();
    moe_swiglu_fwht512_fp8_rescaled_kernel<<<S, 256, 0, stream>>>(
        reinterpret_cast<const uint16_t*>(gu_y.data_ptr()),
        x_gu_sc.data_ptr<float>(), s_in_all.data_ptr<float>(), eids.data_ptr<int32_t>(),
        SLAB_OF.data_ptr<int32_t>(), LOC_OF.data_ptr<int32_t>(),
        reinterpret_cast<const __half*>(S0.data_ptr()), reinterpret_cast<const __half*>(S1.data_ptr()),
        reinterpret_cast<const __half*>(S2.data_ptr()), reinterpret_cast<const __half*>(S3.data_ptr()),
        reinterpret_cast<const __half*>(S4.data_ptr()), reinterpret_cast<const __half*>(S5.data_ptr()),
        reinterpret_cast<const __half*>(S6.data_ptr()), reinterpret_cast<const __half*>(S7.data_ptr()),
        reinterpret_cast<uint8_t*>(out_fp8.data_ptr()), out_sc.data_ptr<float>());
    return {out_fp8, out_sc};
#else
    TORCH_CHECK(false, "FP8 prefill requires gfx12");
#endif
}

void launch_moe_scatter_slots_rescaled_bf16(
    torch::Tensor dn_y, torch::Tensor x_dn_sc, torch::Tensor eids, torch::Tensor slot_ids,
    torch::Tensor SLAB_OF, torch::Tensor LOC_OF,
    torch::Tensor S0, torch::Tensor S1, torch::Tensor S2, torch::Tensor S3,
    torch::Tensor S4, torch::Tensor S5, torch::Tensor S6, torch::Tensor S7,
    torch::Tensor dn_slots
) {
#if defined(LAMQ_HIP_GFX12)
    int S = slot_ids.numel();
    int H = dn_y.size(1);
    hipStream_t stream = at::cuda::getCurrentCUDAStream();
    dim3 grid(((H / 8) + 255) / 256, S);
    moe_scatter_slots_rescaled_bf16_kernel<<<grid, 256, 0, stream>>>(
        reinterpret_cast<const uint16_t*>(dn_y.data_ptr()),
        x_dn_sc.data_ptr<float>(), eids.data_ptr<int32_t>(), slot_ids.data_ptr<int32_t>(),
        SLAB_OF.data_ptr<int32_t>(), LOC_OF.data_ptr<int32_t>(),
        reinterpret_cast<const __half*>(S0.data_ptr()), reinterpret_cast<const __half*>(S1.data_ptr()),
        reinterpret_cast<const __half*>(S2.data_ptr()), reinterpret_cast<const __half*>(S3.data_ptr()),
        reinterpret_cast<const __half*>(S4.data_ptr()), reinterpret_cast<const __half*>(S5.data_ptr()),
        reinterpret_cast<const __half*>(S6.data_ptr()), reinterpret_cast<const __half*>(S7.data_ptr()),
        reinterpret_cast<uint16_t*>(dn_slots.data_ptr()), H);
#else
    TORCH_CHECK(false, "FP8 prefill requires gfx12");
#endif
}

torch::Tensor launch_bmm_fp8_strided(torch::Tensor A, torch::Tensor B) {
#if defined(LAMQ_HIP_GFX12)
    ensure_lt_init();
    int64_t batch = A.size(0);
    int64_t M = A.size(1);
    int64_t K = A.size(2);
    int64_t N = B.size(1);
    auto C = torch::empty({batch, M, N}, A.options().dtype(torch::kBFloat16));
    hipStream_t stream = at::cuda::getCurrentCUDAStream();

    hipblasLtMatmulDesc_t desc;
    hipblasLtMatmulDescCreate(&desc, HIPBLAS_COMPUTE_32F, HIP_R_32F);
    hipblasOperation_t opT = HIPBLAS_OP_T;
    hipblasOperation_t opN = HIPBLAS_OP_N;
    hipblasLtMatmulDescSetAttribute(desc, HIPBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
    hipblasLtMatmulDescSetAttribute(desc, HIPBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
    const void* one_p = g_lt_one;
    hipblasLtMatmulDescSetAttribute(desc, HIPBLASLT_MATMUL_DESC_A_SCALE_POINTER, &one_p, sizeof(one_p));
    hipblasLtMatmulDescSetAttribute(desc, HIPBLASLT_MATMUL_DESC_B_SCALE_POINTER, &one_p, sizeof(one_p));

    hipblasLtMatrixLayout_t layA, layB, layC;
    hipblasLtMatrixLayoutCreate(&layA, HIP_R_8F_E4M3, K, N, K);
    hipblasLtMatrixLayoutCreate(&layB, HIP_R_8F_E4M3, K, M, K);
    hipblasLtMatrixLayoutCreate(&layC, HIP_R_16BF, N, M, N);

    int32_t bc = static_cast<int32_t>(batch);
    int64_t stA = N * K, stB = M * K, stC = M * N;
    hipblasLtMatrixLayoutSetAttribute(layA, HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &bc, sizeof(bc));
    hipblasLtMatrixLayoutSetAttribute(layB, HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &bc, sizeof(bc));
    hipblasLtMatrixLayoutSetAttribute(layC, HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &bc, sizeof(bc));
    hipblasLtMatrixLayoutSetAttribute(layA, HIPBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stA, sizeof(stA));
    hipblasLtMatrixLayoutSetAttribute(layB, HIPBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stB, sizeof(stB));
    hipblasLtMatrixLayoutSetAttribute(layC, HIPBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stC, sizeof(stC));

    LtKey key{bc, static_cast<int32_t>(M), static_cast<int32_t>(N), static_cast<int32_t>(K)};
    auto it = g_lt_algo_cache.find(key);
    hipblasLtMatmulAlgo_t algo;
    if (it != g_lt_algo_cache.end()) {
        algo = it->second;
    } else {
        hipblasLtMatmulPreference_t pref;
        hipblasLtMatmulPreferenceCreate(&pref);
        size_t ws_max = LT_WS_BYTES;
        hipblasLtMatmulPreferenceSetAttribute(pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_max, sizeof(ws_max));
        hipblasLtMatmulHeuristicResult_t heur;
        int ret_cnt = 0;
        hipblasStatus_t st = hipblasLtMatmulAlgoGetHeuristic(g_lt_handle, desc, layA, layB, layC, layC, pref, 1, &heur, &ret_cnt);
        hipblasLtMatmulPreferenceDestroy(pref);
        TORCH_CHECK(st == HIPBLAS_STATUS_SUCCESS && ret_cnt > 0, "hipblasLt heuristic failed for b=", bc, " m=", M, " n=", N, " k=", K);
        algo = heur.algo;
        g_lt_algo_cache.emplace(key, algo);
    }

    float alpha = 1.0f, beta = 0.0f;
    hipblasStatus_t st = hipblasLtMatmul(
        g_lt_handle, desc, &alpha,
        B.data_ptr(), layA,
        A.data_ptr(), layB,
        &beta,
        C.data_ptr(), layC,
        C.data_ptr(), layC,
        &algo, g_lt_ws, LT_WS_BYTES, stream
    );
    hipblasLtMatrixLayoutDestroy(layA);
    hipblasLtMatrixLayoutDestroy(layB);
    hipblasLtMatrixLayoutDestroy(layC);
    hipblasLtMatmulDescDestroy(desc);
    TORCH_CHECK(st == HIPBLAS_STATUS_SUCCESS, "hipblasLtMatmul failed: ", (int)st);
    return C;
#else
    TORCH_CHECK(false, "FP8 prefill requires gfx12");
#endif
}

torch::Tensor launch_qwen4_rmsnorm(torch::Tensor x, torch::Tensor w, float eps, int g_size) {
    int n_groups = x.numel() / g_size;
    int w_mod = w.numel() / g_size;
    auto y = torch::empty_like(x);
    hipStream_t stream = at::cuda::getCurrentCUDAStream();
    const auto* xp = reinterpret_cast<const uint16_t*>(x.data_ptr());
    const auto* wp = reinterpret_cast<const uint16_t*>(w.data_ptr());
    auto* yp = reinterpret_cast<uint16_t*>(y.data_ptr());
    if (g_size == 2048) {
        qwen4_rmsnorm_kernel<2048><<<n_groups, 256, 0, stream>>>(xp, wp, yp, eps, w_mod);
    } else if (g_size == 256) {
        qwen4_rmsnorm_kernel<256><<<n_groups, 32, 0, stream>>>(xp, wp, yp, eps, w_mod);
    } else {
        qwen4_rmsnorm_kernel<128><<<n_groups, 32, 0, stream>>>(xp, wp, yp, eps, w_mod);
    }
    return y;
}

torch::Tensor launch_hc_combine(
    torch::Tensor h_in, torch::Tensor d_in, torch::Tensor inj, std::optional<torch::Tensor> dinj, int H
) {
    int n_tok = d_in.numel() / H;
    auto out = torch::empty_like(h_in);
    hipStream_t stream = at::cuda::getCurrentCUDAStream();
    const uint16_t* dp = dinj ? reinterpret_cast<const uint16_t*>(dinj->data_ptr()) : nullptr;
    dim3 grid(((H / 8) + 255) / 256, n_tok);
    hc_combine_c4_kernel<<<grid, 256, 0, stream>>>(
        reinterpret_cast<const uint16_t*>(h_in.data_ptr()),
        reinterpret_cast<const uint16_t*>(d_in.data_ptr()),
        reinterpret_cast<const uint16_t*>(inj.data_ptr()),
        dp, reinterpret_cast<uint16_t*>(out.data_ptr()), H);
    return out;
}

void launch_moe_scatter_slots_bf16(torch::Tensor dn_y, torch::Tensor slot_ids, torch::Tensor dn_slots) {
    int S = slot_ids.numel();
    int H = dn_y.size(1);
    hipStream_t stream = at::cuda::getCurrentCUDAStream();
    dim3 grid(((H / 8) + 255) / 256, S);
    moe_scatter_slots_bf16_kernel<<<grid, 256, 0, stream>>>(
        reinterpret_cast<const uint16_t*>(dn_y.data_ptr()),
        slot_ids.data_ptr<int32_t>(),
        reinterpret_cast<uint16_t*>(dn_slots.data_ptr()), H);
}

torch::Tensor launch_moe_reduce_k_bf16_add(torch::Tensor dn_slots, torch::Tensor weights, torch::Tensor sh) {
    int N = weights.size(0);
    int K = weights.size(1);
    int H = sh.size(1);
    auto out = torch::empty_like(sh);
    hipStream_t stream = at::cuda::getCurrentCUDAStream();
    dim3 grid(((H / 8) + 255) / 256, N);
    moe_reduce_k_bf16_add_kernel<<<grid, 256, 0, stream>>>(
        reinterpret_cast<const uint16_t*>(dn_slots.data_ptr()),
        reinterpret_cast<const uint16_t*>(weights.data_ptr()),
        reinterpret_cast<const uint16_t*>(sh.data_ptr()),
        reinterpret_cast<uint16_t*>(out.data_ptr()), K, H);
    return out;
}

std::vector<torch::Tensor> launch_gdn_prefill_prep(
    torch::Tensor conv_buf, torch::Tensor mixed_qkv, torch::Tensor w_conv_t,
    torch::Tensor a_p, torch::Tensor b_p, torch::Tensor a_exp_neg, torch::Tensor dt_bias,
    int n_kh, int n_vh
) {
    int T = mixed_qkv.size(1);
    int key_dim = n_kh * 128;
    int val_dim = n_vh * 128;
    int qkv_dim = 2 * key_dim + val_dim;
    auto q_out = torch::empty({1, T, n_kh, 128}, mixed_qkv.options().dtype(torch::kFloat32));
    auto k_out = torch::empty({1, T, n_kh, 128}, mixed_qkv.options().dtype(torch::kFloat32));
    auto v_out = torch::empty({1, T, n_vh, 128}, mixed_qkv.options());
    auto beta_out = torch::empty({1, T, n_vh}, mixed_qkv.options().dtype(torch::kFloat32));
    auto decay_out = torch::empty({1, T, n_vh}, mixed_qkv.options().dtype(torch::kFloat32));
    hipStream_t stream = at::cuda::getCurrentCUDAStream();

    gdn_prefill_qk_conv_l2_kernel<<<dim3(2 * n_kh, T), 32, 0, stream>>>(
        reinterpret_cast<const uint16_t*>(conv_buf.data_ptr()),
        reinterpret_cast<const uint16_t*>(mixed_qkv.data_ptr()),
        reinterpret_cast<const uint16_t*>(w_conv_t.data_ptr()),
        q_out.data_ptr<float>(), k_out.data_ptr<float>(), T, n_kh, qkv_dim);

    gdn_prefill_v_gates_kernel<<<dim3((val_dim + 255) / 256, T), 256, 0, stream>>>(
        reinterpret_cast<const uint16_t*>(conv_buf.data_ptr()),
        reinterpret_cast<const uint16_t*>(mixed_qkv.data_ptr()),
        reinterpret_cast<const uint16_t*>(w_conv_t.data_ptr()),
        reinterpret_cast<const uint16_t*>(a_p.data_ptr()),
        reinterpret_cast<const uint16_t*>(b_p.data_ptr()),
        a_exp_neg.data_ptr<float>(), dt_bias.data_ptr<float>(),
        reinterpret_cast<uint16_t*>(v_out.data_ptr()),
        beta_out.data_ptr<float>(), decay_out.data_ptr<float>(),
        T, key_dim, val_dim, n_vh, qkv_dim);

    if (T >= 3) {
        conv_buf.copy_(mixed_qkv.narrow(1, T - 3, 3));
    } else {
        auto cat = torch::cat({conv_buf, mixed_qkv}, 1);
        conv_buf.copy_(cat.narrow(1, cat.size(1) - 3, 3));
    }
    return {q_out, k_out, v_out, beta_out, decay_out};
}

torch::Tensor launch_qwen4_rmsnorm_gated128(
    torch::Tensor x, torch::Tensor gate, torch::Tensor w_f32, float eps, bool gate_sigmoid
) {
    int N = x.numel() / 128;
    auto out = torch::empty_like(x);
    hipStream_t stream = at::cuda::getCurrentCUDAStream();
    if (gate_sigmoid) {
        qwen4_rmsnorm_gated128_kernel<true><<<N, 32, 0, stream>>>(
            reinterpret_cast<const uint16_t*>(x.data_ptr()),
            reinterpret_cast<const uint16_t*>(gate.data_ptr()),
            w_f32.data_ptr<float>(), reinterpret_cast<uint16_t*>(out.data_ptr()), eps);
    } else {
        qwen4_rmsnorm_gated128_kernel<false><<<N, 32, 0, stream>>>(
            reinterpret_cast<const uint16_t*>(x.data_ptr()),
            reinterpret_cast<const uint16_t*>(gate.data_ptr()),
            w_f32.data_ptr<float>(), reinterpret_cast<uint16_t*>(out.data_ptr()), eps);
    }
    return out;
}

std::vector<torch::Tensor> plan_moe_chunks_cpp(torch::Tensor counts_gpu, int b_exp, int align_m) {
    auto counts_cpu = counts_gpu.to(torch::kCPU, torch::kInt32);
    const int E = counts_cpu.numel();
    const int32_t* cp = counts_cpu.data_ptr<int32_t>();
    struct Item { int c; int e; int st; };
    std::vector<Item> active;
    active.reserve(E);
    int off = 0;
    for (int e = 0; e < E; ++e) {
        int c = cp[e];
        if (c > 0) {
            active.push_back({c, e, off});
            off += c;
        }
    }
    std::sort(active.begin(), active.end(), [](const Item& a, const Item& b) { return a.c < b.c; });
    const int n_act = static_cast<int>(active.size());
    int total_padded = 0;
    int n_chunks = 0;
    for (int i = 0; i < n_act; i += b_exp) {
        int nb = (i + b_exp <= n_act) ? b_exp : (n_act - i);
        int raw_c = active[i + nb - 1].c;
        int max_c = (align_m > 1) ? (((raw_c + align_m - 1) / align_m) * align_m) : raw_c;
        total_padded += nb * max_c;
        n_chunks++;
    }
    auto packed = torch::empty({n_act + 2 * total_padded}, torch::TensorOptions().dtype(torch::kInt32));
    auto meta = torch::empty({n_chunks, 5}, torch::TensorOptions().dtype(torch::kInt32));
    int32_t* pp = packed.data_ptr<int32_t>();
    int32_t* mp = meta.data_ptr<int32_t>();
    int32_t* e_view = pp;
    int32_t* g_view = pp + n_act;
    int32_t* r_view = pp + n_act + total_padded;
    std::fill(r_view, r_view + total_padded, -1);

    int e_off = 0, r_off = 0, ci = 0;
    for (int i = 0; i < n_act; i += b_exp) {
        int nb = (i + b_exp <= n_act) ? b_exp : (n_act - i);
        int raw_c = active[i + nb - 1].c;
        int max_c = (align_m > 1) ? (((raw_c + align_m - 1) / align_m) * align_m) : raw_c;
        for (int j = 0; j < nb; ++j) {
            const Item& it = active[i + j];
            e_view[e_off + j] = it.e;
            int row_st = r_off + j * max_c;
            for (int k = 0; k < it.c; ++k) {
                g_view[row_st + k] = it.st + k;
                r_view[row_st + k] = it.e;
            }
            for (int k = it.c; k < max_c; ++k) {
                g_view[row_st + k] = it.st + it.c - 1;
            }
        }
        mp[ci * 5 + 0] = nb;
        mp[ci * 5 + 1] = max_c;
        mp[ci * 5 + 2] = e_off;
        mp[ci * 5 + 3] = r_off;
        mp[ci * 5 + 4] = nb * max_c;
        e_off += nb;
        r_off += nb * max_c;
        ci++;
    }
    return {packed.to(counts_gpu.device(), /*non_blocking=*/true), meta};
}
"""

_MOD = None
_TRIED = False


def get_hip_qwen4():
    global _MOD, _TRIED
    if _TRIED:
        return _MOD
    _TRIED = True
    if not getattr(torch.version, "hip", None) or os.environ.get("LAMQ_DISABLE_HIP_KERNELS") == "1":
        return None
    try:
        import hashlib
        import importlib.util
        from pathlib import Path
        from torch.utils.cpp_extension import _get_build_directory, load_inline

        ext_name = "lamq_hip_qwen4_v1"
        is_gfx12 = (
            "gfx12" in getattr(torch.cuda.get_device_properties(0), "gcnArchName", "")
            or "gfx12" in os.environ.get("PYTORCH_ROCM_ARCH", "")
        )
        cflags = ["-O3", "-ffast-math", "-DLAMQ_HIP_GFX12=1"] if is_gfx12 else ["-O3", "-ffast-math"]
        ldflags = ["-lhipblaslt"] if is_gfx12 else []
        build_dir = Path(_get_build_directory(ext_name, verbose=False))
        so_path = build_dir / f"{ext_name}.so"
        stamp_path = build_dir / ".src_sha256"
        digest = hashlib.sha256((_HIP_SRC + " ".join(cflags + ldflags)).encode("utf-8")).hexdigest()
        if so_path.is_file() and stamp_path.is_file() and stamp_path.read_text().strip() == digest:
            spec = importlib.util.spec_from_file_location(ext_name, str(so_path))
            if spec is not None and spec.loader is not None:
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
                _MOD = mod
                return _MOD

        _MOD = load_inline(
            name=ext_name,
            build_directory=str(build_dir),
            cpp_sources="""
torch::Tensor launch_int8_gemv(torch::Tensor x, torch::Tensor w_i8, torch::Tensor scale, int silu_m, float inv_c);
torch::Tensor launch_int8_gemv_swiglu(torch::Tensor x, torch::Tensor w_i8, torch::Tensor scale);
torch::Tensor launch_moe_rtr_lds_gemv(
    torch::Tensor X, torch::Tensor EIDS, torch::Tensor SLAB_OF, torch::Tensor LOC_OF,
    torch::Tensor C0, torch::Tensor S0, torch::Tensor T0,
    torch::Tensor C1, torch::Tensor S1, torch::Tensor T1,
    torch::Tensor C2, torch::Tensor S2, torch::Tensor T2,
    torch::Tensor C3, torch::Tensor S3, torch::Tensor T3,
    torch::Tensor C4, torch::Tensor S4, torch::Tensor T4,
    torch::Tensor C5, torch::Tensor S5, torch::Tensor T5,
    torch::Tensor C6, torch::Tensor S6, torch::Tensor T6,
    torch::Tensor C7, torch::Tensor S7, torch::Tensor T7,
    int M, int N, int x_div);
torch::Tensor launch_moe_swiglu_fwht512(torch::Tensor gu_y, torch::Tensor s_in_all, torch::Tensor eids);
torch::Tensor launch_moe_weighted_sum_add(torch::Tensor dn_y, torch::Tensor weights, torch::Tensor sh);
torch::Tensor launch_gdn_decode_bt1(
    torch::Tensor conv_buf, torch::Tensor qkv_new, torch::Tensor w_conv_t,
    torch::Tensor z, torch::Tensor b_raw, torch::Tensor a_raw,
    torch::Tensor a_exp_neg, torch::Tensor dt_bias, torch::Tensor norm_w,
    torch::Tensor S, float eps, int n_k_heads, int n_v_heads, bool gate_sigmoid);
torch::Tensor launch_gdn_verify_tk(
    torch::Tensor conv_buf, std::optional<torch::Tensor> conv_hist,
    torch::Tensor qkv_new, torch::Tensor w_conv_t,
    torch::Tensor z, torch::Tensor b_raw, torch::Tensor a_raw,
    torch::Tensor a_exp_neg, torch::Tensor dt_bias, torch::Tensor norm_w,
    torch::Tensor S, std::optional<torch::Tensor> S_hist,
    float eps, int n_k_heads, int n_v_heads, bool gate_sigmoid);
std::vector<torch::Tensor> launch_router_topk8(torch::Tensor x, torch::Tensor w);
std::vector<torch::Tensor> launch_hc_up_mix_inj(
    torch::Tensor mix_w, torch::Tensor w_up_i8, torch::Tensor sc_up,
    torch::Tensor h_norm, torch::Tensor inj_raw, int H, float inv_c);
void launch_write_kv_q8_t1(
    torch::Tensor k_new, torch::Tensor v_new, std::optional<torch::Tensor> pos_t, int64_t pos_val,
    torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor k_scale, torch::Tensor v_scale);
torch::Tensor launch_dense_q8_attn_t1(
    torch::Tensor q, torch::Tensor k_buf, torch::Tensor v_buf,
    torch::Tensor k_sc, torch::Tensor v_sc, torch::Tensor pos_t, float scale);
void launch_write_kv_q4(
    torch::Tensor k_new, torch::Tensor v_new, std::optional<torch::Tensor> pos_t, int64_t start_pos,
    torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor k_scale, torch::Tensor v_scale);
torch::Tensor launch_dense_q4_attn_t1(
    torch::Tensor q, torch::Tensor k_buf, torch::Tensor v_buf,
    torch::Tensor k_sc, torch::Tensor v_sc, torch::Tensor pos_t, float scale);
torch::Tensor launch_qsa_sparse_attn(
    torch::Tensor q, torch::Tensor k_buf, torch::Tensor v_buf,
    torch::Tensor k_sc, torch::Tensor v_sc, torch::Tensor top_g, torch::Tensor pos_t,
    float scale, int kv_mode_id);
torch::Tensor launch_qsa_score_groups_t1(
    torch::Tensor iq, torch::Tensor comp, torch::Tensor pos_t, int keep, int gs);
void launch_lm_bucket_scatter(
    torch::Tensor x_f32, torch::Tensor codes, torch::Tensor scales,
    torch::Tensor lut_f32, torch::Tensor rows_i32, torch::Tensor out_f32, int bits);
torch::Tensor launch_rht_in_bf16(torch::Tensor x_bf16, torch::Tensor signs_f32);
torch::Tensor launch_lm6_fullrow_tk(
    torch::Tensor x_f32, torch::Tensor codes, torch::Tensor scales, torch::Tensor lut_f32);
void launch_dequant_lm6_to_bf16(torch::Tensor codes, torch::Tensor scales, torch::Tensor lut_f32, torch::Tensor w_bf16);
void launch_dequant_lm6_to_fp8(torch::Tensor codes, torch::Tensor lut_f32, torch::Tensor w_fp8);
void launch_dequant_trellis_batch(
    torch::Tensor EIDS, torch::Tensor SLAB_OF, torch::Tensor LOC_OF, torch::Tensor W_out,
    torch::Tensor C0, torch::Tensor S0, torch::Tensor T0,
    torch::Tensor C1, torch::Tensor S1, torch::Tensor T1,
    torch::Tensor C2, torch::Tensor S2, torch::Tensor T2,
    torch::Tensor C3, torch::Tensor S3, torch::Tensor T3,
    torch::Tensor C4, torch::Tensor S4, torch::Tensor T4,
    torch::Tensor C5, torch::Tensor S5, torch::Tensor T5,
    torch::Tensor C6, torch::Tensor S6, torch::Tensor T6,
    torch::Tensor C7, torch::Tensor S7, torch::Tensor T7,
    int M, int N);
torch::Tensor launch_moe_swiglu_fwht512_bf16(torch::Tensor gu_y, torch::Tensor s_in_all, torch::Tensor eids);
void launch_dequant_int8_to_bf16(torch::Tensor w_i8, torch::Tensor scale, torch::Tensor w_bf16);
torch::Tensor launch_qsa_relu_sum_mask_fp32(torch::Tensor dots, torch::Tensor pos_t, int gs);
torch::Tensor launch_qsa_relu_sum_mask_fp16(torch::Tensor dots, torch::Tensor pos_t, int gs);
bool has_gfx12_fp8();
std::vector<torch::Tensor> launch_quant_bf16_to_fp8_rowwise(torch::Tensor x_bf16);
std::vector<torch::Tensor> launch_quant_f32_to_fp8_rowwise(torch::Tensor x_f32);
void launch_dequant_int8_to_fp8(torch::Tensor w_i8, torch::Tensor w_fp8);
void launch_dequant_trellis_batch_fp8(
    torch::Tensor EIDS, torch::Tensor SLAB_OF, torch::Tensor LOC_OF, torch::Tensor W_out,
    torch::Tensor C0, torch::Tensor S0, torch::Tensor T0,
    torch::Tensor C1, torch::Tensor S1, torch::Tensor T1,
    torch::Tensor C2, torch::Tensor S2, torch::Tensor T2,
    torch::Tensor C3, torch::Tensor S3, torch::Tensor T3,
    torch::Tensor C4, torch::Tensor S4, torch::Tensor T4,
    torch::Tensor C5, torch::Tensor S5, torch::Tensor T5,
    torch::Tensor C6, torch::Tensor S6, torch::Tensor T6,
    torch::Tensor C7, torch::Tensor S7, torch::Tensor T7,
    int M, int N);
std::vector<torch::Tensor> launch_moe_swiglu_fwht512_fp8_rescaled(
    torch::Tensor gu_y, torch::Tensor x_gu_sc, torch::Tensor s_in_all, torch::Tensor eids,
    torch::Tensor SLAB_OF, torch::Tensor LOC_OF,
    torch::Tensor S0, torch::Tensor S1, torch::Tensor S2, torch::Tensor S3,
    torch::Tensor S4, torch::Tensor S5, torch::Tensor S6, torch::Tensor S7);
void launch_moe_scatter_slots_rescaled_bf16(
    torch::Tensor dn_y, torch::Tensor x_dn_sc, torch::Tensor eids, torch::Tensor slot_ids,
    torch::Tensor SLAB_OF, torch::Tensor LOC_OF,
    torch::Tensor S0, torch::Tensor S1, torch::Tensor S2, torch::Tensor S3,
    torch::Tensor S4, torch::Tensor S5, torch::Tensor S6, torch::Tensor S7,
    torch::Tensor dn_slots);
torch::Tensor launch_bmm_fp8_strided(torch::Tensor A, torch::Tensor B);
torch::Tensor launch_qwen4_rmsnorm(torch::Tensor x, torch::Tensor w, float eps, int g_size);
torch::Tensor launch_hc_combine(
    torch::Tensor h_in, torch::Tensor d_in, torch::Tensor inj, std::optional<torch::Tensor> dinj, int H);
void launch_moe_scatter_slots_bf16(torch::Tensor dn_y, torch::Tensor slot_ids, torch::Tensor dn_slots);
torch::Tensor launch_moe_reduce_k_bf16_add(torch::Tensor dn_slots, torch::Tensor weights, torch::Tensor sh);
std::vector<torch::Tensor> launch_gdn_prefill_prep(
    torch::Tensor conv_buf, torch::Tensor mixed_qkv, torch::Tensor w_conv_t,
    torch::Tensor a_p, torch::Tensor b_p, torch::Tensor a_exp_neg, torch::Tensor dt_bias,
    int n_kh, int n_vh);
torch::Tensor launch_qwen4_rmsnorm_gated128(
    torch::Tensor x, torch::Tensor gate, torch::Tensor w_f32, float eps, bool gate_sigmoid);
std::vector<torch::Tensor> plan_moe_chunks_cpp(torch::Tensor counts_gpu, int b_exp, int align_m);
""",
            cuda_sources=_HIP_SRC,
            functions=[
                "launch_int8_gemv",
                "launch_int8_gemv_swiglu",
                "launch_moe_rtr_lds_gemv",
                "launch_moe_swiglu_fwht512",
                "launch_moe_weighted_sum_add",
                "launch_gdn_decode_bt1",
                "launch_gdn_verify_tk",
                "launch_router_topk8",
                "launch_hc_up_mix_inj",
                "launch_write_kv_q8_t1",
                "launch_dense_q8_attn_t1",
                "launch_write_kv_q4",
                "launch_dense_q4_attn_t1",
                "launch_qsa_sparse_attn",
                "launch_qsa_score_groups_t1",
                "launch_lm_bucket_scatter",
                "launch_rht_in_bf16",
                "launch_lm6_fullrow_tk",
                "launch_dequant_lm6_to_bf16",
                "launch_dequant_lm6_to_fp8",
                "launch_dequant_trellis_batch",
                "launch_moe_swiglu_fwht512_bf16",
                "launch_dequant_int8_to_bf16",
                "launch_qsa_relu_sum_mask_fp32",
                "launch_qsa_relu_sum_mask_fp16",
                "has_gfx12_fp8",
                "launch_quant_bf16_to_fp8_rowwise",
                "launch_quant_f32_to_fp8_rowwise",
                "launch_dequant_int8_to_fp8",
                "launch_dequant_trellis_batch_fp8",
                "launch_moe_swiglu_fwht512_fp8_rescaled",
                "launch_moe_scatter_slots_rescaled_bf16",
                "launch_bmm_fp8_strided",
                "launch_qwen4_rmsnorm",
                "launch_hc_combine",
                "launch_moe_scatter_slots_bf16",
                "launch_moe_reduce_k_bf16_add",
                "launch_gdn_prefill_prep",
                "launch_qwen4_rmsnorm_gated128",
                "plan_moe_chunks_cpp",
            ],
            extra_cuda_cflags=cflags,
            extra_ldflags=ldflags,
            verbose=False,
        )
        try:
            stamp_path.write_text(digest)
        except OSError:
            pass
    except Exception as exc:
        print(f"[hip_kernels] unavailable ({exc!r}), falling back to Triton", flush=True)
        _MOD = None
    return _MOD


def hip_int8_row_gemv(
    x: torch.Tensor, w_i8: torch.Tensor, scale: torch.Tensor,
    *, silu_m: int = 0, inv_c: float = 1.0,
) -> torch.Tensor | None:
    mod = get_hip_qwen4()
    if mod is None or not x.is_cuda or x.dtype != torch.bfloat16:
        return None
    orig = x.shape[:-1]
    n = int(x.shape[-1])
    x2 = x.reshape(-1, n)
    t = int(x2.shape[0])
    if t < 1 or t > 6 or (n % 8) != 0 or (n >= 512 and (n % 16) != 0):
        return None
    y = mod.launch_int8_gemv(x2.contiguous(), w_i8, scale, int(silu_m), float(inv_c))
    return y.reshape(*orig, int(w_i8.shape[0]))


def hip_int8_row_gemv_swiglu(x: torch.Tensor, w_i8: torch.Tensor, scale: torch.Tensor) -> torch.Tensor | None:
    mod = get_hip_qwen4()
    if mod is None or not x.is_cuda or x.dtype != torch.bfloat16:
        return None
    orig = x.shape[:-1]
    n = int(x.shape[-1])
    x2 = x.reshape(-1, n)
    t = int(x2.shape[0])
    if t < 1 or t > 6 or (n % 16) != 0:
        return None
    if t > 1 and (n < 2048 or (n % 2048) != 0):
        return None
    if t == 1 and (n < 512 or n > 4096):
        return None
    y = mod.launch_int8_gemv_swiglu(x2.contiguous(), w_i8, scale)
    return y.reshape(*orig, int(w_i8.shape[0]) // 2)
