#pragma once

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
#endif

} // namespace
