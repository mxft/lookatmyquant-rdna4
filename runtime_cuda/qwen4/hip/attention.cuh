#pragma once
#include "common.cuh"

namespace {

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


} // namespace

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

