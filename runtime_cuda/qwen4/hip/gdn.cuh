#pragma once
#include "common.cuh"

namespace {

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

