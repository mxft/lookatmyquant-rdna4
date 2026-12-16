#pragma once
#include "common.cuh"

namespace {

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

} // namespace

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

