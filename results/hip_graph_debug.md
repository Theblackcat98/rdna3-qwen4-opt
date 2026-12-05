# HIP Graph & Scheduler Split Diagnostics (64K Safe Run)

## Pattern Frequencies
- `x520`: `## SPLIT #N: CPU # N inputs0.N.N.N D : N.N.N.N D [hc_mixed-N (reshaped) (   8K)] N.N.N.N D [ffn_moe_topk-N (   0K)] N.N.N.N D`
- `x474`: `## SPLIT #N: ROCm0 # N inputs0.N.N.N D : N.N.N.N D [ffn_moe_down-N (  64K)] N.N.N.N D`
- `x268`: `## SPLIT #N: ROCm0 # N inputs0.N.N.N D : N.N.N.N D [blk.N.ffn_gate_exps.weight ( 136M)] N.N.N.N D`
- `x264`: `## SPLIT #N: ROCm0 # N inputs0.N.N.N D : N.N.N.N D [blk.N.ffn_up_exps.weight ( 136M)] N.N.N.N D`
- `x250`: `## SPLIT #N: ROCm0 # N inputs0.N.N.N D : N.N.N.N D [blk.N.ffn_down_exps.weight ( 144M)] N.N.N.N D`
- `x184`: `N.N.N.N D CUDA Graph id N reused`
- `x150`: `## SPLIT #N: ROCm0 # N inputs0.N.N.N D : N.N.N.N D [norm-N (  16K)] N.N.N.N D [blk.N.ssm_norm.weight (   0K)] N.N.N.N D [z-N (view) (  16K)] N.N.N.N D`
- `x150`: `## SPLIT #N: CPU # N inputs0.N.N.N D : N.N.N.N D [final_output-N (  16K)] N.N.N.N D`
- `x137`: `## SPLIT #N: CPU # N inputs0.N.N.N D`
- `x102`: `## SPLIT #N: ROCm0 # N inputs0.N.N.N D`
- `x84`: `## SPLIT #N: ROCm0 # N inputs0.N.N.N D : N.N.N.N D [blk.N.ffn_down_shexp.weight (   1M)] N.N.N.N D`
- `x82`: `## SPLIT #N: ROCm0 # N inputs0.N.N.N D : N.N.N.N D [blk.N.ffn_gate_inp.weight (   2M)] N.N.N.N D`
- `x82`: `## SPLIT #N: ROCm0 # N inputs0.N.N.N D : N.N.N.N D [blk.N.ffn_gate_shexp.weight (   1M)] N.N.N.N D`
- `x82`: `## SPLIT #N: ROCm0 # N inputs0.N.N.N D : N.N.N.N D [blk.N.ffn_gate_inp_shexp.weight (   8K)] N.N.N.N D`
- `x80`: `## SPLIT #N: ROCm0 # N inputs0.N.N.N D : N.N.N.N D [blk.N.hc_attn_norm.weight (  32K)] N.N.N.N D`
- `x80`: `## SPLIT #N: ROCm0 # N inputs0.N.N.N D : N.N.N.N D [blk.N.hc_attn_down_inject.weight (   2M)] N.N.N.N D`
- `x80`: `## SPLIT #N: ROCm0 # N inputs0.N.N.N D : N.N.N.N D [blk.N.hc_attn_up.weight (   1M)] N.N.N.N D`
- `x78`: `## SPLIT #N: ROCm0 # N inputs0.N.N.N D : N.N.N.N D [blk.N.hc_ffn_norm.weight (  32K)] N.N.N.N D`
- `x78`: `## SPLIT #N: ROCm0 # N inputs0.N.N.N D : N.N.N.N D [blk.N.hc_ffn_down_inject.weight (   2M)] N.N.N.N D`
- `x78`: `## SPLIT #N: ROCm0 # N inputs0.N.N.N D : N.N.N.N D [blk.N.hc_ffn_up.weight (   1M)] N.N.N.N D`
- `x78`: `## SPLIT #N: ROCm0 # N inputs0.N.N.N D : N.N.N.N D [blk.N.ffn_up_shexp.weight (   1M)] N.N.N.N D`
- `x70`: `## SPLIT #N: CPU # N inputs0.N.N.N D : N.N.N.N D [indexer_pool_k_new-N (   8M)] N.N.N.N D`
- `x62`: `## SPLIT #N: CPU # N inputs0.N.N.N D : N.N.N.N D [ (view) (  16M)] N.N.N.N D`
- `x60`: `## SPLIT #N: ROCm0 # N inputs0.N.N.N D : N.N.N.N D [blk.N.attn_qkv_gate.weight (  16M)] N.N.N.N D [conv_state_at-N (  96K)] N.N.N.N D`
- `x60`: `## SPLIT #N: ROCm0 # N inputs0.N.N.N D : N.N.N.N D [blk.N.ssm_conv1d.weight ( 128K)] N.N.N.N D`
- `x60`: `## SPLIT #N: ROCm0 # N inputs0.N.N.N D : N.N.N.N D [blk.N.ssm_beta_alpha.weight ( 136K)] N.N.N.N D`
- `x60`: `## SPLIT #N: ROCm0 # N inputs0.N.N.N D : N.N.N.N D [blk.N.ssm_dt.bias (   0K)] N.N.N.N D`
- `x60`: `## SPLIT #N: ROCm0 # N inputs0.N.N.N D : N.N.N.N D [blk.N.ssm_a (   0K)] N.N.N.N D [state_predelta-N (   2M)] N.N.N.N D`
- `x60`: `## SPLIT #N: CPU # N inputs0.N.N.N D : N.N.N.N D [new_state-N (   2M)] N.N.N.N D`
- `x60`: `## SPLIT #N: ROCm0 # N inputs0.N.N.N D : N.N.N.N D [blk.N.ssm_norm.weight (   0K)] N.N.N.N D`

## Sample Log Lines
```
0.00.157.855 D sched_reserve: max_nodes = 28880
## SPLIT #0: CPU # 0 inputs0.00.159.185 D
## SPLIT #1: ROCm0 # 18 inputs0.00.159.185 D : 0.00.159.187 D [inp_mixed_embd (   8K)] 0.00.159.187 D [node_3 (   8K)] 0.00.159.187 D [inp_mixed_slots (   0K)] 0.00.159.187 D [model.input_embed (reshaped) (   8K)] 0.00.159.187 D [rs_s_copy (view) (   0K)] 0.00.159.187 D [ple_embd (   8K)] 0.00.159.187 D [attn_inp_k_idxs (   0K)] 0.00.159.188 D [ (reshaped) ( 256K)] 0.00.159.188 D [leaf_99 ( 256K)] 0.00.159.188 D [leaf_100 ( 128K)] 0.00.159.188 D [inp_pos (   0K)] 0.00.159.188 D [attn_inp_k_idxs (   0K)] 0.00.159.188 D [attn_inp_v_idxs (   0K)] 0.00.159.188 D [leaf_8 (  64K)] 0.00.159.188 D [leaf_10 (  32K)] 0.00.159.188 D [leaf_9 ( 257K)] 0.00.159.189 D [leaf_11 (   0K)] 0.00.159.189 D [out_ids (   0K)] 0.00.159.189 D
## SPLIT #0: CPU # 0 inputs0.00.159.995 D
## SPLIT #1: ROCm0 # 18 inputs0.00.159.996 D : 0.00.159.996 D [inp_mixed_embd (   8K)] 0.00.159.996 D [node_3 (   8K)] 0.00.159.996 D [inp_mixed_slots (   0K)] 0.00.159.996 D [model.input_embed (reshaped) (   8K)] 0.00.159.996 D [rs_s_copy (view) (   0K)] 0.00.159.997 D [ple_embd (   8K)] 0.00.159.997 D [attn_inp_k_idxs (   0K)] 0.00.159.997 D [ (reshaped) ( 256K)] 0.00.159.997 D [leaf_99 ( 256K)] 0.00.159.997 D [leaf_100 ( 128K)] 0.00.159.997 D [inp_pos (   0K)] 0.00.159.997 D [attn_inp_k_idxs (   0K)] 0.00.159.997 D [attn_inp_v_idxs (   0K)] 0.00.159.998 D [leaf_8 (  64K)] 0.00.159.998 D [leaf_10 (  32K)] 0.00.159.998 D [leaf_9 ( 257K)] 0.00.159.998 D [leaf_11 (   0K)] 0.00.159.998 D [out_ids (   0K)] 0.00.159.998 D
## SPLIT #0: CPU # 0 inputs0.00.160.744 D
## SPLIT #1: ROCm0 # 18 inputs0.00.160.744 D : 0.00.160.744 D [inp_mixed_embd (   8K)] 0.00.160.745 D [node_3 (   8K)] 0.00.160.745 D [inp_mixed_slots (   0K)] 0.00.160.745 D [model.input_embed (reshaped) (   8K)] 0.00.160.745 D [rs_s_copy (view) (   0K)] 0.00.160.745 D [ple_embd (   8K)] 0.00.160.745 D [attn_inp_k_idxs (   0K)] 0.00.160.745 D [ (reshaped) ( 256K)] 0.00.160.745 D [leaf_99 ( 256K)] 0.00.160.746 D [leaf_100 ( 128K)] 0.00.160.746 D [inp_pos (   0K)] 0.00.160.746 D [attn_inp_k_idxs (   0K)] 0.00.160.746 D [attn_inp_v_idxs (   0K)] 0.00.160.746 D [leaf_8 (  64K)] 0.00.160.746 D [leaf_10 (  32K)] 0.00.160.746 D [leaf_9 ( 257K)] 0.00.160.746 D [leaf_11 (   0K)] 0.00.160.747 D [out_ids (   0K)] 0.00.160.747 D
## SPLIT #1: ROCm0 # 18 inputs0.00.216.544 D : 0.00.216.544 D [inp_mixed_embd (   4M)] 0.00.216.545 D [node_3 (   4M)] 0.00.216.545 D [inp_mixed_slots (   4K)] 0.00.216.545 D [model.input_embed (reshaped) (   4M)] 0.00.216.545 D [rs_s_copy (view) (   0K)] 0.00.216.545 D [ple_embd (   4M)] 0.00.216.546 D [attn_inp_k_idxs (   4K)] 0.00.216.546 D [ (reshaped) ( 256K)] 0.00.216.546 D [leaf_99 ( 256K)] 0.00.216.546 D [leaf_100 ( 128K)] 0.00.216.546 D [inp_pos (   8K)] 0.00.216.547 D [attn_inp_k_idxs (   4K)] 0.00.216.547 D [attn_inp_v_idxs (   4K)] 0.00.216.547 D [leaf_8 (  64K)] 0.00.216.547 D [leaf_10 (  16M)] 0.00.216.547 D [leaf_9 ( 257K)] 0.00.216.547 D [leaf_11 (   6K)] 0.00.216.547 D [out_ids (   0K)] 0.00.216.547 D
## SPLIT #1: ROCm0 # 18 inputs0.00.219.024 D : 0.00.219.024 D [inp_mixed_embd (   4M)] 0.00.219.024 D [node_3 (   4M)] 0.00.219.025 D [inp_mixed_slots (   4K)] 0.00.219.025 D [model.input_embed (reshaped) (   4M)] 0.00.219.025 D [rs_s_copy (view) (   0K)] 0.00.219.025 D [ple_embd (   4M)] 0.00.219.025 D [attn_inp_k_idxs (   4K)] 0.00.219.026 D [ (reshaped) ( 256K)] 0.00.219.026 D [leaf_99 ( 256K)] 0.00.219.026 D [leaf_100 ( 128K)] 0.00.219.026 D [inp_pos (   8K)] 0.00.219.026 D [attn_inp_k_idxs (   4K)] 0.00.219.027 D [attn_inp_v_idxs (   4K)] 0.00.219.027 D [leaf_8 (  64K)] 0.00.219.027 D [leaf_10 (  16M)] 0.00.219.027 D [leaf_9 ( 257K)] 0.00.219.027 D [leaf_11 (   6K)] 0.00.219.027 D [out_ids (   0K)] 0.00.219.027 D
0.00.219.208 I sched_reserve: graph: nodes = 5510, splits = 2, input objects = 6, input tensors = 18
0.00.391.923 D sched_reserve: max_nodes = 28880
## SPLIT #1: ROCm0 # 5 inputs0.00.392.921 D : 0.00.392.922 D [inp_mixed_embd (   8K)] 0.00.392.922 D [node_3 (   8K)] 0.00.392.922 D [inp_mixed_slots (   0K)] 0.00.392.922 D [model.input_embed (reshaped) (   8K)] 0.00.392.922 D [rs_s_copy (view) (   0K)] 0.00.392.922 D
## SPLIT #2: CPU # 2 inputs0.00.392.923 D : 0.00.392.923 D [hc_mixed-0 (reshaped) (   8K)] 0.00.392.923 D [ffn_moe_topk-0 (   0K)] 0.00.392.924 D
## SPLIT #3: ROCm0 # 2 inputs0.00.392.924 D : 0.00.392.924 D [ffn_moe_down-0 (  64K)] 0.00.392.924 D [ple_embd (   8K)] 0.00.392.924 D
## SPLIT #4: CPU # 2 inputs0.00.392.925 D : 0.00.392.925 D [hc_mixed-1 (reshaped) (   8K)] 0.00.392.925 D [ffn_moe_topk-1 (   0K)] 0.00.392.925 D
## SPLIT #5: ROCm0 # 1 inputs0.00.392.926 D : 0.00.392.926 D [ffn_moe_down-1 (  64K)] 0.00.392.926 D
## SPLIT #6: CPU # 2 inputs0.00.392.926 D : 0.00.392.926 D [hc_mixed-2 (reshaped) (   8K)] 0.00.392.926 D [ffn_moe_topk-2 (   0K)] 0.00.392.927 D
## SPLIT #7: ROCm0 # 12 inputs0.00.392.927 D : 0.00.392.927 D [ffn_moe_down-2 (  64K)] 0.00.392.927 D [attn_inp_k_idxs (   0K)] 0.00.392.927 D [ (reshaped) ( 256K)] 0.00.392.927 D [leaf_99 ( 256K)] 0.00.392.928 D [leaf_100 ( 128K)] 0.00.392.928 D [inp_pos (   0K)] 0.00.392.928 D [attn_inp_k_idxs (   0K)] 0.00.392.928 D [attn_inp_v_idxs (   0K)] 0.00.392.928 D [leaf_8 (  64K)] 0.00.392.928 D [leaf_10 (  32K)] 0.00.392.928 D [leaf_9 ( 257K)] 0.00.392.928 D [leaf_11 (   0K)] 0.00.392.928 D
## SPLIT #9: ROCm0 # 1 inputs0.00.392.930 D : 0.00.392.930 D [ffn_moe_down-3 (  64K)] 0.00.392.930 D
## SPLIT #11: ROCm0 # 1 inputs0.00.392.930 D : 0.00.392.931 D [ffn_moe_down-4 (  64K)] 0.00.392.931 D
## SPLIT #79: ROCm0 # 2 inputs0.00.392.959 D : 0.00.392.959 D [ffn_moe_down-38 (  64K)] 0.00.392.959 D [out_ids (   0K)] 0.00.392.960 D
## SPLIT #1: ROCm0 # 5 inputs0.00.393.755 D : 0.00.393.755 D [inp_mixed_embd (   8K)] 0.00.393.755 D [node_3 (   8K)] 0.00.393.755 D [inp_mixed_slots (   0K)] 0.00.393.755 D [model.input_embed (reshaped) (   8K)] 0.00.393.755 D [rs_s_copy (view) (   0K)] 0.00.393.755 D
## SPLIT #3: ROCm0 # 2 inputs0.00.393.757 D : 0.00.393.757 D [ffn_moe_down-0 (  64K)] 0.00.393.757 D [ple_embd (   8K)] 0.00.393.757 D
## SPLIT #7: ROCm0 # 12 inputs0.00.393.759 D : 0.00.393.759 D [ffn_moe_down-2 (  64K)] 0.00.393.759 D [attn_inp_k_idxs (   0K)] 0.00.393.759 D [ (reshaped) ( 256K)] 0.00.393.760 D [leaf_99 ( 256K)] 0.00.393.760 D [leaf_100 ( 128K)] 0.00.393.760 D [inp_pos (   0K)] 0.00.393.760 D [attn_inp_k_idxs (   0K)] 0.00.393.760 D [attn_inp_v_idxs (   0K)] 0.00.393.760 D [leaf_8 (  64K)] 0.00.393.760 D [leaf_10 (  32K)] 0.00.393.760 D [leaf_9 ( 257K)] 0.00.393.760 D [leaf_11 (   0K)] 0.00.393.760 D
## SPLIT #79: ROCm0 # 2 inputs0.00.393.792 D : 0.00.393.792 D [ffn_moe_down-38 (  64K)] 0.00.393.792 D [out_ids (   0K)] 0.00.393.792 D
## SPLIT #1: ROCm0 # 5 inputs0.00.394.550 D : 0.00.394.550 D [inp_mixed_embd (   8K)] 0.00.394.550 D [node_3 (   8K)] 0.00.394.550 D [inp_mixed_slots (   0K)] 0.00.394.550 D [model.input_embed (reshaped) (   8K)] 0.00.394.550 D [rs_s_copy (view) (   0K)] 0.00.394.550 D
## SPLIT #3: ROCm0 # 2 inputs0.00.394.552 D : 0.00.394.552 D [ffn_moe_down-0 (  64K)] 0.00.394.552 D [ple_embd (   8K)] 0.00.394.552 D
## SPLIT #7: ROCm0 # 12 inputs0.00.394.554 D : 0.00.394.554 D [ffn_moe_down-2 (  64K)] 0.00.394.555 D [attn_inp_k_idxs (   0K)] 0.00.394.555 D [ (reshaped) ( 256K)] 0.00.394.555 D [leaf_99 ( 256K)] 0.00.394.555 D [leaf_100 ( 128K)] 0.00.394.555 D [inp_pos (   0K)] 0.00.394.555 D [attn_inp_k_idxs (   0K)] 0.00.394.555 D [attn_inp_v_idxs (   0K)] 0.00.394.555 D [leaf_8 (  64K)] 0.00.394.555 D [leaf_10 (  32K)] 0.00.394.556 D [leaf_9 ( 257K)] 0.00.394.556 D [leaf_11 (   0K)] 0.00.394.556 D
## SPLIT #79: ROCm0 # 2 inputs0.00.394.587 D : 0.00.394.587 D [ffn_moe_down-38 (  64K)] 0.00.394.588 D [out_ids (   0K)] 0.00.394.588 D
## SPLIT #1: ROCm0 # 5 inputs0.00.397.275 D : 0.00.397.275 D [inp_mixed_embd (   4M)] 0.00.397.275 D [node_3 (   4M)] 0.00.397.275 D [inp_mixed_slots (   4K)] 0.00.397.275 D [model.input_embed (reshaped) (   4M)] 0.00.397.275 D [rs_s_copy (view) (   0K)] 0.00.397.275 D
## SPLIT #2: ROCm0 # 1 inputs0.00.397.276 D : 0.00.397.276 D [blk.0.ffn_gate_exps.weight ( 136M)] 0.00.397.277 D
## SPLIT #3: ROCm0 # 1 inputs0.00.397.277 D : 0.00.397.277 D [blk.0.ffn_up_exps.weight ( 136M)] 0.00.397.277 D
## SPLIT #4: ROCm0 # 2 inputs0.00.397.277 D : 0.00.397.277 D [blk.0.ffn_down_exps.weight ( 144M)] 0.00.397.277 D [ple_embd (   4M)] 0.00.397.277 D
## SPLIT #5: ROCm0 # 1 inputs0.00.397.278 D : 0.00.397.278 D [blk.1.ffn_gate_exps.weight ( 136M)] 0.00.397.278 D
## SPLIT #6: ROCm0 # 1 inputs0.00.397.279 D : 0.00.397.279 D [blk.1.ffn_up_exps.weight ( 136M)] 0.00.397.279 D
## SPLIT #7: ROCm0 # 1 inputs0.00.397.279 D : 0.00.397.279 D [blk.1.ffn_down_exps.weight ( 144M)] 0.00.397.279 D
## SPLIT #8: ROCm0 # 1 inputs0.00.397.279 D : 0.00.397.280 D [blk.2.ffn_gate_exps.weight ( 136M)] 0.00.397.280 D
## SPLIT #9: ROCm0 # 1 inputs0.00.397.280 D : 0.00.397.280 D [blk.2.ffn_up_exps.weight ( 136M)] 0.00.397.280 D
## SPLIT #10: ROCm0 # 12 inputs0.00.397.280 D : 0.00.397.280 D [blk.2.ffn_down_exps.weight ( 144M)] 0.00.397.280 D [attn_inp_k_idxs (   4K)] 0.00.397.280 D [ (reshaped) ( 256K)] 0.00.397.281 D [leaf_99 ( 256K)] 0.00.397.281 D [leaf_100 ( 128K)] 0.00.397.281 D [inp_pos (   8K)] 0.00.397.281 D [attn_inp_k_idxs (   4K)] 0.00.397.281 D [attn_inp_v_idxs (   4K)] 0.00.397.281 D [leaf_8 (  64K)] 0.00.397.281 D [leaf_10 (  16M)] 0.00.397.281 D [leaf_9 ( 257K)] 0.00.397.282 D [leaf_11 (   6K)] 0.00.397.282 D
## SPLIT #13: ROCm0 # 1 inputs0.00.397.283 D : 0.00.397.283 D [blk.3.ffn_down_exps.weight ( 144M)] 0.00.397.283 D
## SPLIT #16: ROCm0 # 1 inputs0.00.397.284 D : 0.00.397.284 D [blk.4.ffn_down_exps.weight ( 144M)] 0.00.397.285 D
## SPLIT #118: ROCm0 # 2 inputs0.00.397.319 D : 0.00.397.319 D [blk.38.ffn_down_exps.weight ( 144M)] 0.00.397.320 D [out_ids (   0K)] 0.00.397.320 D
## SPLIT #1: ROCm0 # 5 inputs0.00.399.429 D : 0.00.399.430 D [inp_mixed_embd (   4M)] 0.00.399.430 D [node_3 (   4M)] 0.00.399.430 D [inp_mixed_slots (   4K)] 0.00.399.430 D [model.input_embed (reshaped) (   4M)] 0.00.399.430 D [rs_s_copy (view) (   0K)] 0.00.399.430 D
## SPLIT #4: ROCm0 # 2 inputs0.00.399.432 D : 0.00.399.432 D [blk.0.ffn_down_exps.weight ( 144M)] 0.00.399.432 D [ple_embd (   4M)] 0.00.399.432 D
## SPLIT #10: ROCm0 # 12 inputs0.00.399.434 D : 0.00.399.435 D [blk.2.ffn_down_exps.weight ( 144M)] 0.00.399.435 D [attn_inp_k_idxs (   4K)] 0.00.399.435 D [ (reshaped) ( 256K)] 0.00.399.435 D [leaf_99 ( 256K)] 0.00.399.435 D [leaf_100 ( 128K)] 0.00.399.435 D [inp_pos (   8K)] 0.00.399.435 D [attn_inp_k_idxs (   4K)] 0.00.399.435 D [attn_inp_v_idxs (   4K)] 0.00.399.435 D [leaf_8 (  64K)] 0.00.399.436 D [leaf_10 (  16M)] 0.00.399.436 D [leaf_9 ( 257K)] 0.00.399.436 D [leaf_11 (   6K)] 0.00.399.436 D
## SPLIT #118: ROCm0 # 2 inputs0.00.399.473 D : 0.00.399.473 D [blk.38.ffn_down_exps.weight ( 144M)] 0.00.399.473 D [out_ids (   0K)] 0.00.399.473 D
0.00.399.609 I sched_reserve: graph (pp bs=512, tg bs=1): nodes = 5510 / 5510, splits = 121 / 82, input objects = 6 / 6, input tensors = 18 / 18
0.00.539.237 D sched_reserve: max_nodes = 28880
## SPLIT #1: ROCm0 # 3 inputs0.00.540.320 D : 0.00.540.320 D [norm-0 (  16K)] 0.00.540.320 D [blk.0.ssm_norm.weight (   0K)] 0.00.540.321 D [z-0 (view) (  16K)] 0.00.540.321 D
## SPLIT #2: CPU # 1 inputs0.00.540.321 D : 0.00.540.321 D [final_output-0 (  16K)] 0.00.540.321 D
## SPLIT #3: ROCm0 # 3 inputs0.00.540.322 D : 0.00.540.322 D [norm-1 (  16K)] 0.00.540.322 D [blk.1.ssm_norm.weight (   0K)] 0.00.540.322 D [z-1 (view) (  16K)] 0.00.540.323 D
## SPLIT #4: CPU # 1 inputs0.00.540.323 D : 0.00.540.323 D [final_output-1 (  16K)] 0.00.540.323 D
## SPLIT #5: ROCm0 # 3 inputs0.00.540.323 D : 0.00.540.323 D [norm-2 (  16K)] 0.00.540.324 D [blk.2.ssm_norm.weight (   0K)] 0.00.540.324 D [z-2 (view) (  16K)] 0.00.540.324 D
## SPLIT #6: CPU # 1 inputs0.00.540.324 D : 0.00.540.324 D [final_output-2 (  16K)] 0.00.540.324 D
## SPLIT #7: ROCm0 # 3 inputs0.00.540.324 D : 0.00.540.325 D [norm-3 (   8M)] 0.00.540.325 D [blk.3.indexer.k_norm.weight (   0K)] 0.00.540.325 D [leaf_99 ( 256K)] 0.00.540.325 D
## SPLIT #8: CPU # 1 inputs0.00.540.325 D : 0.00.540.325 D [indexer_pool_k_new-3 (   8M)] 0.00.540.325 D
## SPLIT #9: ROCm0 # 11 inputs0.00.540.326 D : 0.00.540.326 D [node_528 (   2K)] 0.00.540.326 D [inp_pos (   0K)] 0.00.540.326 D [cache_idx_k_l3 (view) (  16M)] 0.00.540.326 D [leaf_8 (  64K)] 0.00.540.326 D [leaf_10 (  32K)] 0.00.540.326 D [node_524 ( 128K)] 0.00.540.327 D [leaf_9 ( 257K)] 0.00.540.327 D [leaf_11 (   0K)] 0.00.540.327 D [ (reshaped) (view) (permuted) (  16K)] 0.00.540.327 D [cache_k_l3 (view) (permuted) (  34M)] 0.00.540.327 D [cache_v_l3 (view) (permuted) (  34M)] 0.00.540.327 D
## SPLIT #10: ROCm0 # 2 inputs0.00.540.327 D : 0.00.540.327 D [cache_v_rot_l3 (  16K)] 0.00.540.327 D [Qcur_full-3 (view) (  31K)] 0.00.540.328 D
## SPLIT #11: CPU # 1 inputs0.00.540.328 D : 0.00.540.328 D [attn_gated-3 (  16K)] 0.00.540.328 D
## SPLIT #18: ROCm0 # 2 inputs0.00.540.332 D : 0.00.540.332 D [norm-7 (   8M)] 0.00.540.332 D [blk.7.indexer.k_norm.weight (   0K)] 0.00.540.332 D
## SPLIT #19: CPU # 1 inputs0.00.540.332 D : 0.00.540.332 D [indexer_pool_k_new-7 (   8M)] 0.00.540.332 D
## SPLIT #20: ROCm0 # 6 inputs0.00.540.333 D : 0.00.540.333 D [node_1070 (   2K)] 0.00.540.333 D [cache_idx_k_l7 (view) (  16M)] 0.00.540.333 D [node_1066 ( 128K)] 0.00.540.333 D [ (reshaped) (view) (permuted) (  16K)] 0.00.540.333 D [cache_k_l7 (view) (permuted) (  34M)] 0.00.540.333 D [cache_v_l7 (view) (permuted) (  34M)] 0.00.540.334 D
## SPLIT #21: ROCm0 # 2 inputs0.00.540.334 D : 0.00.540.334 D [cache_v_rot_l7 (  16K)] 0.00.540.334 D [Qcur_full-7 (view) (  31K)] 0.00.540.334 D
## SPLIT #22: CPU # 1 inputs0.00.540.334 D : 0.00.540.334 D [attn_gated-7 (  16K)] 0.00.540.334 D
## SPLIT #29: ROCm0 # 2 inputs0.00.540.338 D : 0.00.540.338 D [norm-11 (   8M)] 0.00.540.338 D [blk.11.indexer.k_norm.weight (   0K)] 0.00.540.338 D
## SPLIT #30: CPU # 1 inputs0.00.540.338 D : 0.00.540.338 D [indexer_pool_k_new-11 (   8M)] 0.00.540.338 D
## SPLIT #31: ROCm0 # 6 inputs0.00.540.339 D : 0.00.540.339 D [node_1612 (   2K)] 0.00.540.339 D [cache_idx_k_l11 (view) (  16M)] 0.00.540.339 D [node_1608 ( 128K)] 0.00.540.339 D [ (reshaped) (view) (permuted) (  16K)] 0.00.540.339 D [cache_k_l11 (view) (permuted) (  34M)] 0.00.540.339 D [cache_v_l11 (view) (permuted) (  34M)] 0.00.540.340 D
## SPLIT #32: ROCm0 # 2 inputs0.00.540.340 D : 0.00.540.340 D [cache_v_rot_l11 (  16K)] 0.00.540.340 D [Qcur_full-11 (view) (  31K)] 0.00.540.340 D
## SPLIT #33: CPU # 1 inputs0.00.540.340 D : 0.00.540.340 D [attn_gated-11 (  16K)] 0.00.540.340 D
## SPLIT #40: ROCm0 # 2 inputs0.00.540.343 D : 0.00.540.343 D [norm-15 (   8M)] 0.00.540.343 D [blk.15.indexer.k_norm.weight (   0K)] 0.00.540.344 D
## SPLIT #42: ROCm0 # 6 inputs0.00.540.344 D : 0.00.540.344 D [node_2154 (   2K)] 0.00.540.344 D [cache_idx_k_l15 (view) (  16M)] 0.00.540.344 D [node_2150 ( 128K)] 0.00.540.345 D [ (reshaped) (view) (permuted) (  16K)] 0.00.540.345 D [cache_k_l15 (view) (permuted) (  34M)] 0.00.540.345 D [cache_v_l15 (view) (permuted) (  34M)] 0.00.540.345 D
## SPLIT #43: ROCm0 # 2 inputs0.00.540.345 D : 0.00.540.345 D [cache_v_rot_l15 (  16K)] 0.00.540.345 D [Qcur_full-15 (view) (  31K)] 0.00.540.345 D
## SPLIT #53: ROCm0 # 6 inputs0.00.540.349 D : 0.00.540.349 D [node_2696 (   2K)] 0.00.540.350 D [cache_idx_k_l19 (view) (  16M)] 0.00.540.350 D [node_2692 ( 128K)] 0.00.540.350 D [ (reshaped) (view) (permuted) (  16K)] 0.00.540.350 D [cache_k_l19 (view) (permuted) (  34M)] 0.00.540.350 D [cache_v_l19 (view) (permuted) (  34M)] 0.00.540.350 D
## SPLIT #54: ROCm0 # 2 inputs0.00.540.350 D : 0.00.540.350 D [cache_v_rot_l19 (  16K)] 0.00.540.350 D [Qcur_full-19 (view) (  31K)] 0.00.540.350 D
## SPLIT #64: ROCm0 # 6 inputs0.00.540.355 D : 0.00.540.355 D [node_3238 (   2K)] 0.00.540.355 D [cache_idx_k_l23 (view) (  16M)] 0.00.540.355 D [node_3234 ( 128K)] 0.00.540.355 D [ (reshaped) (view) (permuted) (  16K)] 0.00.540.355 D [cache_k_l23 (view) (permuted) (  34M)] 0.00.540.355 D [cache_v_l23 (view) (permuted) (  34M)] 0.00.540.355 D
## SPLIT #65: ROCm0 # 2 inputs0.00.540.356 D : 0.00.540.356 D [cache_v_rot_l23 (  16K)] 0.00.540.356 D [Qcur_full-23 (view) (  31K)] 0.00.540.356 D
## SPLIT #75: ROCm0 # 6 inputs0.00.540.360 D : 0.00.540.360 D [node_3780 (   2K)] 0.00.540.360 D [cache_idx_k_l27 (view) (  16M)] 0.00.540.360 D [node_3776 ( 128K)] 0.00.540.360 D [ (reshaped) (view) (permuted) (  16K)] 0.00.540.360 D [cache_k_l27 (view) (permuted) (  34M)] 0.00.540.361 D [cache_v_l27 (view) (permuted) (  34M)] 0.00.540.361 D
## SPLIT #76: ROCm0 # 2 inputs0.00.540.361 D : 0.00.540.361 D [cache_v_rot_l27 (  16K)] 0.00.540.361 D [Qcur_full-27 (view) (  31K)] 0.00.540.361 D
## SPLIT #86: ROCm0 # 6 inputs0.00.540.365 D : 0.00.540.365 D [node_4322 (   2K)] 0.00.540.365 D [cache_idx_k_l31 (view) (  16M)] 0.00.540.366 D [node_4318 ( 128K)] 0.00.540.366 D [ (reshaped) (view) (permuted) (  16K)] 0.00.540.366 D [cache_k_l31 (view) (permuted) (  34M)] 0.00.540.366 D [cache_v_l31 (view) (permuted) (  34M)] 0.00.540.366 D
## SPLIT #87: ROCm0 # 2 inputs0.00.540.366 D : 0.00.540.366 D [cache_v_rot_l31 (  16K)] 0.00.540.366 D [Qcur_full-31 (view) (  31K)] 0.00.540.366 D
## SPLIT #97: ROCm0 # 6 inputs0.00.540.370 D : 0.00.540.371 D [node_4864 (   2K)] 0.00.540.371 D [cache_idx_k_l35 (view) (  16M)] 0.00.540.371 D [node_4860 ( 128K)] 0.00.540.371 D [ (reshaped) (view) (permuted) (  16K)] 0.00.540.371 D [cache_k_l35 (view) (permuted) (  34M)] 0.00.540.371 D [cache_v_l35 (view) (permuted) (  34M)] 0.00.540.371 D
## SPLIT #98: ROCm0 # 2 inputs0.00.540.371 D : 0.00.540.371 D [cache_v_rot_l35 (  16K)] 0.00.540.371 D [Qcur_full-35 (view) (  31K)] 0.00.540.372 D
## SPLIT #108: ROCm0 # 6 inputs0.00.540.415 D : 0.00.540.415 D [node_5406 (   2K)] 0.00.540.416 D [cache_idx_k_l39 (view) (  16M)] 0.00.540.416 D [node_5402 ( 128K)] 0.00.540.416 D [ (reshaped) (view) (permuted) (  16K)] 0.00.540.416 D [cache_k_l39 (view) (permuted) (  34M)] 0.00.540.416 D [cache_v_l39 (view) (permuted) (  34M)] 0.00.540.416 D
## SPLIT #109: ROCm0 # 2 inputs0.00.540.416 D : 0.00.540.416 D [cache_v_rot_l39 (  16K)] 0.00.540.416 D [Qcur_full-39 (view) (  31K)] 0.00.540.416 D
## SPLIT #7: ROCm0 # 3 inputs0.00.541.139 D : 0.00.541.139 D [norm-3 (   8M)] 0.00.541.139 D [blk.3.indexer.k_norm.weight (   0K)] 0.00.541.139 D [leaf_99 ( 256K)] 0.00.541.140 D
## SPLIT #9: ROCm0 # 11 inputs0.00.541.140 D : 0.00.541.140 D [node_528 (   2K)] 0.00.541.140 D [inp_pos (   0K)] 0.00.541.141 D [cache_idx_k_l3 (view) (  16M)] 0.00.541.141 D [leaf_8 (  64K)] 0.00.541.141 D [leaf_10 (  32K)] 0.00.541.141 D [node_524 ( 128K)] 0.00.541.141 D [leaf_9 ( 257K)] 0.00.541.141 D [leaf_11 (   0K)] 0.00.541.141 D [ (reshaped) (view) (permuted) (  16K)] 0.00.541.141 D [cache_k_l3 (view) (permuted) (  34M)] 0.00.541.141 D [cache_v_l3 (view) (permuted) (  34M)] 0.00.541.142 D
## SPLIT #10: ROCm0 # 2 inputs0.00.541.142 D : 0.00.541.142 D [cache_v_rot_l3 (  16K)] 0.00.541.142 D [Qcur_full-3 (view) (  31K)] 0.00.541.142 D
## SPLIT #20: ROCm0 # 6 inputs0.00.541.147 D : 0.00.541.147 D [node_1070 (   2K)] 0.00.541.147 D [cache_idx_k_l7 (view) (  16M)] 0.00.541.147 D [node_1066 ( 128K)] 0.00.541.147 D [ (reshaped) (view) (permuted) (  16K)] 0.00.541.147 D [cache_k_l7 (view) (permuted) (  34M)] 0.00.541.147 D [cache_v_l7 (view) (permuted) (  34M)] 0.00.541.147 D
## SPLIT #21: ROCm0 # 2 inputs0.00.541.147 D : 0.00.541.148 D [cache_v_rot_l7 (  16K)] 0.00.541.148 D [Qcur_full-7 (view) (  31K)] 0.00.541.148 D
## SPLIT #31: ROCm0 # 6 inputs0.00.541.152 D : 0.00.541.152 D [node_1612 (   2K)] 0.00.541.153 D [cache_idx_k_l11 (view) (  16M)] 0.00.541.153 D [node_1608 ( 128K)] 0.00.541.153 D [ (reshaped) (view) (permuted) (  16K)] 0.00.541.153 D [cache_k_l11 (view) (permuted) (  34M)] 0.00.541.153 D [cache_v_l11 (view) (permuted) (  34M)] 0.00.541.153 D
## SPLIT #32: ROCm0 # 2 inputs0.00.541.153 D : 0.00.541.153 D [cache_v_rot_l11 (  16K)] 0.00.541.153 D [Qcur_full-11 (view) (  31K)] 0.00.541.154 D
## SPLIT #42: ROCm0 # 6 inputs0.00.541.158 D : 0.00.541.158 D [node_2154 (   2K)] 0.00.541.158 D [cache_idx_k_l15 (view) (  16M)] 0.00.541.158 D [node_2150 ( 128K)] 0.00.541.158 D [ (reshaped) (view) (permuted) (  16K)] 0.00.541.158 D [cache_k_l15 (view) (permuted) (  34M)] 0.00.541.158 D [cache_v_l15 (view) (permuted) (  34M)] 0.00.541.158 D
## SPLIT #43: ROCm0 # 2 inputs0.00.541.158 D : 0.00.541.159 D [cache_v_rot_l15 (  16K)] 0.00.541.159 D [Qcur_full-15 (view) (  31K)] 0.00.541.159 D
## SPLIT #53: ROCm0 # 6 inputs0.00.541.163 D : 0.00.541.163 D [node_2696 (   2K)] 0.00.541.163 D [cache_idx_k_l19 (view) (  16M)] 0.00.541.163 D [node_2692 ( 128K)] 0.00.541.163 D [ (reshaped) (view) (permuted) (  16K)] 0.00.541.164 D [cache_k_l19 (view) (permuted) (  34M)] 0.00.541.164 D [cache_v_l19 (view) (permuted) (  34M)] 0.00.541.164 D
## SPLIT #54: ROCm0 # 2 inputs0.00.541.164 D : 0.00.541.164 D [cache_v_rot_l19 (  16K)] 0.00.541.164 D [Qcur_full-19 (view) (  31K)] 0.00.541.164 D
## SPLIT #64: ROCm0 # 6 inputs0.00.541.168 D : 0.00.541.169 D [node_3238 (   2K)] 0.00.541.169 D [cache_idx_k_l23 (view) (  16M)] 0.00.541.169 D [node_3234 ( 128K)] 0.00.541.169 D [ (reshaped) (view) (permuted) (  16K)] 0.00.541.169 D [cache_k_l23 (view) (permuted) (  34M)] 0.00.541.169 D [cache_v_l23 (view) (permuted) (  34M)] 0.00.541.169 D
## SPLIT #65: ROCm0 # 2 inputs0.00.541.169 D : 0.00.541.169 D [cache_v_rot_l23 (  16K)] 0.00.541.169 D [Qcur_full-23 (view) (  31K)] 0.00.541.170 D
## SPLIT #75: ROCm0 # 6 inputs0.00.541.174 D : 0.00.541.174 D [node_3780 (   2K)] 0.00.541.174 D [cache_idx_k_l27 (view) (  16M)] 0.00.541.174 D [node_3776 ( 128K)] 0.00.541.174 D [ (reshaped) (view) (permuted) (  16K)] 0.00.541.175 D [cache_k_l27 (view) (permuted) (  34M)] 0.00.541.175 D [cache_v_l27 (view) (permuted) (  34M)] 0.00.541.175 D
## SPLIT #76: ROCm0 # 2 inputs0.00.541.175 D : 0.00.541.175 D [cache_v_rot_l27 (  16K)] 0.00.541.175 D [Qcur_full-27 (view) (  31K)] 0.00.541.175 D
## SPLIT #86: ROCm0 # 6 inputs0.00.541.179 D : 0.00.541.179 D [node_4322 (   2K)] 0.00.541.179 D [cache_idx_k_l31 (view) (  16M)] 0.00.541.179 D [node_4318 ( 128K)] 0.00.541.180 D [ (reshaped) (view) (permuted) (  16K)] 0.00.541.180 D [cache_k_l31 (view) (permuted) (  34M)] 0.00.541.180 D [cache_v_l31 (view) (permuted) (  34M)] 0.00.541.180 D
## SPLIT #87: ROCm0 # 2 inputs0.00.541.180 D : 0.00.541.180 D [cache_v_rot_l31 (  16K)] 0.00.541.180 D [Qcur_full-31 (view) (  31K)] 0.00.541.180 D
## SPLIT #97: ROCm0 # 6 inputs0.00.541.184 D : 0.00.541.184 D [node_4864 (   2K)] 0.00.541.185 D [cache_idx_k_l35 (view) (  16M)] 0.00.541.185 D [node_4860 ( 128K)] 0.00.541.185 D [ (reshaped) (view) (permuted) (  16K)] 0.00.541.185 D [cache_k_l35 (view) (permuted) (  34M)] 0.00.541.185 D [cache_v_l35 (view) (permuted) (  34M)] 0.00.541.185 D
## SPLIT #98: ROCm0 # 2 inputs0.00.541.185 D : 0.00.541.185 D [cache_v_rot_l35 (  16K)] 0.00.541.185 D [Qcur_full-35 (view) (  31K)] 0.00.541.185 D
## SPLIT #108: ROCm0 # 6 inputs0.00.541.190 D : 0.00.541.190 D [node_5406 (   2K)] 0.00.541.190 D [cache_idx_k_l39 (view) (  16M)] 0.00.541.190 D [node_5402 ( 128K)] 0.00.541.190 D [ (reshaped) (view) (permuted) (  16K)] 0.00.541.190 D [cache_k_l39 (view) (permuted) (  34M)] 0.00.541.190 D [cache_v_l39 (view) (permuted) (  34M)] 0.00.541.190 D
## SPLIT #109: ROCm0 # 2 inputs0.00.541.190 D : 0.00.541.190 D [cache_v_rot_l39 (  16K)] 0.00.541.191 D [Qcur_full-39 (view) (  31K)] 0.00.541.191 D
## SPLIT #7: ROCm0 # 3 inputs0.00.541.843 D : 0.00.541.843 D [norm-3 (   8M)] 0.00.541.843 D [blk.3.indexer.k_norm.weight (   0K)] 0.00.541.843 D [leaf_99 ( 256K)] 0.00.541.843 D
## SPLIT #9: ROCm0 # 11 inputs0.00.541.844 D : 0.00.541.844 D [node_528 (   2K)] 0.00.541.844 D [inp_pos (   0K)] 0.00.541.844 D [cache_idx_k_l3 (view) (  16M)] 0.00.541.844 D [leaf_8 (  64K)] 0.00.541.845 D [leaf_10 (  32K)] 0.00.541.845 D [node_524 ( 128K)] 0.00.541.845 D [leaf_9 ( 257K)] 0.00.541.845 D [leaf_11 (   0K)] 0.00.541.845 D [ (reshaped) (view) (permuted) (  16K)] 0.00.541.845 D [cache_k_l3 (view) (permuted) (  34M)] 0.00.541.845 D [cache_v_l3 (view) (permuted) (  34M)] 0.00.541.845 D
## SPLIT #10: ROCm0 # 2 inputs0.00.541.846 D : 0.00.541.846 D [cache_v_rot_l3 (  16K)] 0.00.541.846 D [Qcur_full-3 (view) (  31K)] 0.00.541.846 D
## SPLIT #20: ROCm0 # 6 inputs0.00.541.850 D : 0.00.541.850 D [node_1070 (   2K)] 0.00.541.850 D [cache_idx_k_l7 (view) (  16M)] 0.00.541.850 D [node_1066 ( 128K)] 0.00.541.850 D [ (reshaped) (view) (permuted) (  16K)] 0.00.541.851 D [cache_k_l7 (view) (permuted) (  34M)] 0.00.541.851 D [cache_v_l7 (view) (permuted) (  34M)] 0.00.541.851 D
## SPLIT #21: ROCm0 # 2 inputs0.00.541.851 D : 0.00.541.851 D [cache_v_rot_l7 (  16K)] 0.00.541.851 D [Qcur_full-7 (view) (  31K)] 0.00.541.851 D
## SPLIT #31: ROCm0 # 6 inputs0.00.541.855 D : 0.00.541.855 D [node_1612 (   2K)] 0.00.541.856 D [cache_idx_k_l11 (view) (  16M)] 0.00.541.856 D [node_1608 ( 128K)] 0.00.541.856 D [ (reshaped) (view) (permuted) (  16K)] 0.00.541.856 D [cache_k_l11 (view) (permuted) (  34M)] 0.00.541.856 D [cache_v_l11 (view) (permuted) (  34M)] 0.00.541.856 D
## SPLIT #32: ROCm0 # 2 inputs0.00.541.856 D : 0.00.541.856 D [cache_v_rot_l11 (  16K)] 0.00.541.856 D [Qcur_full-11 (view) (  31K)] 0.00.541.856 D
## SPLIT #42: ROCm0 # 6 inputs0.00.541.861 D : 0.00.541.861 D [node_2154 (   2K)] 0.00.541.861 D [cache_idx_k_l15 (view) (  16M)] 0.00.541.861 D [node_2150 ( 128K)] 0.00.541.861 D [ (reshaped) (view) (permuted) (  16K)] 0.00.541.861 D [cache_k_l15 (view) (permuted) (  34M)] 0.00.541.861 D [cache_v_l15 (view) (permuted) (  34M)] 0.00.541.861 D
## SPLIT #43: ROCm0 # 2 inputs0.00.541.861 D : 0.00.541.861 D [cache_v_rot_l15 (  16K)] 0.00.541.862 D [Qcur_full-15 (view) (  31K)] 0.00.541.862 D
## SPLIT #53: ROCm0 # 6 inputs0.00.541.866 D : 0.00.541.866 D [node_2696 (   2K)] 0.00.541.866 D [cache_idx_k_l19 (view) (  16M)] 0.00.541.866 D [node_2692 ( 128K)] 0.00.541.866 D [ (reshaped) (view) (permuted) (  16K)] 0.00.541.866 D [cache_k_l19 (view) (permuted) (  34M)] 0.00.541.866 D [cache_v_l19 (view) (permuted) (  34M)] 0.00.541.866 D
## SPLIT #54: ROCm0 # 2 inputs0.00.541.867 D : 0.00.541.867 D [cache_v_rot_l19 (  16K)] 0.00.541.867 D [Qcur_full-19 (view) (  31K)] 0.00.541.867 D
## SPLIT #64: ROCm0 # 6 inputs0.00.541.871 D : 0.00.541.871 D [node_3238 (   2K)] 0.00.541.871 D [cache_idx_k_l23 (view) (  16M)] 0.00.541.871 D [node_3234 ( 128K)] 0.00.541.871 D [ (reshaped) (view) (permuted) (  16K)] 0.00.541.872 D [cache_k_l23 (view) (permuted) (  34M)] 0.00.541.872 D [cache_v_l23 (view) (permuted) (  34M)] 0.00.541.872 D
## SPLIT #65: ROCm0 # 2 inputs0.00.541.872 D : 0.00.541.872 D [cache_v_rot_l23 (  16K)] 0.00.541.872 D [Qcur_full-23 (view) (  31K)] 0.00.541.872 D
## SPLIT #75: ROCm0 # 6 inputs0.00.541.876 D : 0.00.541.876 D [node_3780 (   2K)] 0.00.541.876 D [cache_idx_k_l27 (view) (  16M)] 0.00.541.877 D [node_3776 ( 128K)] 0.00.541.877 D [ (reshaped) (view) (permuted) (  16K)] 0.00.541.877 D [cache_k_l27 (view) (permuted) (  34M)] 0.00.541.877 D [cache_v_l27 (view) (permuted) (  34M)] 0.00.541.877 D
## SPLIT #76: ROCm0 # 2 inputs0.00.541.877 D : 0.00.541.877 D [cache_v_rot_l27 (  16K)] 0.00.541.877 D [Qcur_full-27 (view) (  31K)] 0.00.541.877 D
```
