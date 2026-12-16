#pragma once
#include "common.cuh"

namespace {

#if defined(LAMQ_HIP_GFX12)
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
        (void)hipMalloc(&g_lt_ws, LT_WS_BYTES);
        (void)hipMalloc(&g_lt_one, sizeof(float));
        float one = 1.0f;
        (void)hipMemcpy(g_lt_one, &one, sizeof(float), hipMemcpyHostToDevice);
    }
}
#endif

} // namespace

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

