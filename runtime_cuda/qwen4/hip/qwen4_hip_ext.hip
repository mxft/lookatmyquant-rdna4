#include "common.cuh"
#include "dense_gemv.cuh"
#include "moe_trellis.cuh"
#include "gdn.cuh"
#include "attention.cuh"
#include "norms_hc.cuh"
#include "fp8_prefill.cuh"

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("launch_int8_gemv", &launch_int8_gemv, "launch_int8_gemv");
    m.def("launch_int8_gemv_swiglu", &launch_int8_gemv_swiglu, "launch_int8_gemv_swiglu");
    m.def("launch_moe_rtr_lds_gemv", &launch_moe_rtr_lds_gemv, "launch_moe_rtr_lds_gemv");
    m.def("launch_moe_swiglu_fwht512", &launch_moe_swiglu_fwht512, "launch_moe_swiglu_fwht512");
    m.def("launch_moe_weighted_sum_add", &launch_moe_weighted_sum_add, "launch_moe_weighted_sum_add");
    m.def("launch_gdn_decode_bt1", &launch_gdn_decode_bt1, "launch_gdn_decode_bt1");
    m.def("launch_gdn_verify_tk", &launch_gdn_verify_tk, "launch_gdn_verify_tk");
    m.def("launch_router_topk8", &launch_router_topk8, "launch_router_topk8");
    m.def("launch_hc_up_mix_inj", &launch_hc_up_mix_inj, "launch_hc_up_mix_inj");
    m.def("launch_write_kv_q8_t1", &launch_write_kv_q8_t1, "launch_write_kv_q8_t1");
    m.def("launch_dense_q8_attn_t1", &launch_dense_q8_attn_t1, "launch_dense_q8_attn_t1");
    m.def("launch_write_kv_q4", &launch_write_kv_q4, "launch_write_kv_q4");
    m.def("launch_dense_q4_attn_t1", &launch_dense_q4_attn_t1, "launch_dense_q4_attn_t1");
    m.def("launch_qsa_sparse_attn", &launch_qsa_sparse_attn, "launch_qsa_sparse_attn");
    m.def("launch_qsa_score_groups_t1", &launch_qsa_score_groups_t1, "launch_qsa_score_groups_t1");
    m.def("launch_lm_bucket_scatter", &launch_lm_bucket_scatter, "launch_lm_bucket_scatter");
    m.def("launch_rht_in_bf16", &launch_rht_in_bf16, "launch_rht_in_bf16");
    m.def("launch_lm6_fullrow_tk", &launch_lm6_fullrow_tk, "launch_lm6_fullrow_tk");
    m.def("launch_dequant_lm6_to_bf16", &launch_dequant_lm6_to_bf16, "launch_dequant_lm6_to_bf16");
    m.def("launch_dequant_lm6_to_fp8", &launch_dequant_lm6_to_fp8, "launch_dequant_lm6_to_fp8");
    m.def("launch_dequant_trellis_batch", &launch_dequant_trellis_batch, "launch_dequant_trellis_batch");
    m.def("launch_moe_swiglu_fwht512_bf16", &launch_moe_swiglu_fwht512_bf16, "launch_moe_swiglu_fwht512_bf16");
    m.def("launch_dequant_int8_to_bf16", &launch_dequant_int8_to_bf16, "launch_dequant_int8_to_bf16");
    m.def("launch_qsa_relu_sum_mask_fp32", &launch_qsa_relu_sum_mask_fp32, "launch_qsa_relu_sum_mask_fp32");
    m.def("launch_qsa_relu_sum_mask_fp16", &launch_qsa_relu_sum_mask_fp16, "launch_qsa_relu_sum_mask_fp16");
    m.def("has_gfx12_fp8", &has_gfx12_fp8, "has_gfx12_fp8");
    m.def("launch_quant_bf16_to_fp8_rowwise", &launch_quant_bf16_to_fp8_rowwise, "launch_quant_bf16_to_fp8_rowwise");
    m.def("launch_quant_f32_to_fp8_rowwise", &launch_quant_f32_to_fp8_rowwise, "launch_quant_f32_to_fp8_rowwise");
    m.def("launch_dequant_int8_to_fp8", &launch_dequant_int8_to_fp8, "launch_dequant_int8_to_fp8");
    m.def("launch_dequant_trellis_batch_fp8", &launch_dequant_trellis_batch_fp8, "launch_dequant_trellis_batch_fp8");
    m.def("launch_moe_swiglu_fwht512_fp8_rescaled", &launch_moe_swiglu_fwht512_fp8_rescaled, "launch_moe_swiglu_fwht512_fp8_rescaled");
    m.def("launch_moe_scatter_slots_rescaled_bf16", &launch_moe_scatter_slots_rescaled_bf16, "launch_moe_scatter_slots_rescaled_bf16");
    m.def("launch_bmm_fp8_strided", &launch_bmm_fp8_strided, "launch_bmm_fp8_strided");
    m.def("launch_qwen4_rmsnorm", &launch_qwen4_rmsnorm, "launch_qwen4_rmsnorm");
    m.def("launch_hc_combine", &launch_hc_combine, "launch_hc_combine");
    m.def("launch_moe_scatter_slots_bf16", &launch_moe_scatter_slots_bf16, "launch_moe_scatter_slots_bf16");
    m.def("launch_moe_reduce_k_bf16_add", &launch_moe_reduce_k_bf16_add, "launch_moe_reduce_k_bf16_add");
    m.def("launch_gdn_prefill_prep", &launch_gdn_prefill_prep, "launch_gdn_prefill_prep");
    m.def("launch_qwen4_rmsnorm_gated128", &launch_qwen4_rmsnorm_gated128, "launch_qwen4_rmsnorm_gated128");
    m.def("plan_moe_chunks_cpp", &plan_moe_chunks_cpp, "plan_moe_chunks_cpp");
}
