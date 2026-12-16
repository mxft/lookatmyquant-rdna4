#pragma once
#include "common.cuh"

namespace {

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


#if defined(LAMQ_HIP_GFX12)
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

#endif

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


} // namespace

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
