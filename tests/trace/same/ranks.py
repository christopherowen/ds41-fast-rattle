# What ds41-fast has a template argument for since it also runs on three ranks, and what other choices of its kernels are
# the same in all launches.
FOUR, PART = 'there are four ranks', "an expert's inner row has 2304 numbers, and each of the four ranks has a quarter"

same.every(FOUR, {'<0>': 4}, 'g16_merge_kernel', 'rt_cyclic4_extract_meta_kernel', 'rt_cyclic4_gather_cand_kernel',
           'rt_cyclic4_pack_block_to_c4_h4_kernel', 'rt_cyclic4_unpack_h4_pm_kernel', 'rt_cyclic4_unpack_i32_rows_kernel',
           'rt_cyclic4_unpack_idx_topk_kernel', 'rt_cyclic4_unpack_kv_mxfp8_kernel', 'rt_cyclic4_unpack_moe_ag_kernel',
           'rt_lm_head_reduce4_argmax_kernel', 'rt_p15k_c4_unpack_qkv_ag_mxfp8_kernel',
           'rt_prefill_wob_canon4_128x128_persist_2cta_kernel', 'rt_swa_boundary_scatter_mxfp8_kernel',
           'rt_tma_256t_wob_128x128_k128_s2_regckpt_kernel', 'rt_unpack_qkv_ag_bf16', 'rt_unpack_rowshard_bf16')
same.every(FOUR, {'<2>': 4}, 'rt_fused_qkv_post_norms_pdl_p15i_kernel')
same.every(PART, {'<0>': 576}, 'rt_p24d_build_work_96_kernel', 'rt_prefill_moe_w1w3_pipe_kernel')
same.every(PART, {'<3>': 576}, 'dspark_moe_w2_compact_pdl_kernel', 'rt_moe_decode_w2_lpt_redasync_kernel')
same.every(PART, {'<8>': 576}, 'rt_prefill_moe_w2_p24a_kernel')
same.every('the queries have been turned', {'<3>': 'false'}, 'rt_prefill_csa2_flash_attn_cqsp64_kernel')
same.every('the queries have been turned, and a block has all 16 heads', {'<0>': 16, '<1>': 'false'},
           'rt_p15k_csa2_flash_attn_opt_kernel')
same.every('the matrix stays in the cache', {'<3>': 'false'}, 'rt_prefill_bf16_64x128_k64_opt_kernel')
same.every('a tile of the shared part has eight columns', {'<6>': 8}, 'rt_binv_cosched_shared_w1w3_plus_router_p17e_kernel')
