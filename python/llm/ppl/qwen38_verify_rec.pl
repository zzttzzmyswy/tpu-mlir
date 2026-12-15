// Multi-row causal recurrent Gated Delta Rule for CV84X6 Qwen3.8-27B MTP verify.
// Exact same BF16 arithmetic sequence as stock recurrent_gated_delta_rule.pl,
// keeping each head's 128x128 state in LMEM across live=2..4 rows and storing
// per-row state checkpoints (row 0 in-place into ptr_rec0, rows 1..live-1 into
// ptr_ckpt1..3). Zero host syncs and zero D2D state copies.
#include "ppl.h"
#include "ppl_wrapper_func.h"

using namespace ppl;

template <typename DataType>
static void q38_l2norm(tensor<DataType> &out, tensor<DataType> &in,
                       const int Tile_C, const int Tile_W, int C, int W) {
  dim4 block_shape = {Tile_C, 1, 1, Tile_W};
  dim4 shape = {C, 1, 1, W};
  dim4 reduce_block_shape = {Tile_C, 1, 1, 1};
  dim4 reduce_shape = {C, 1, 1, 1};
  auto rsqrt_buffer_fp32 = make_tensor<fp32>(reduce_block_shape, reduce_shape);
  auto reduce_power_lt =
      make_tensor<DataType>(reduce_block_shape, reduce_shape);
  auto reduce_power_add_lt =
      make_tensor<DataType>(reduce_block_shape, reduce_shape);
  auto buffer0 = make_tensor<DataType>(block_shape, shape);
  tiu::fmul(buffer0, in, in);
  quick_pooling(reduce_power_lt, buffer0, &block_shape, &shape, 0, 1);
  tiu::fadd(reduce_power_add_lt, reduce_power_lt, 1e-6);
  tiu::cast(rsqrt_buffer_fp32, reduce_power_add_lt);
  tiu::frsqrt(rsqrt_buffer_fp32, rsqrt_buffer_fp32, 3);
  tiu::cast(reduce_power_lt, rsqrt_buffer_fp32);
  tiu::fmul(out, in, reduce_power_lt);
}

__KERNEL__ void qwen38_verify_rec(
    bf16 *ptr_out, bf16 *ptr_rec0, bf16 *ptr_ckpt1, bf16 *ptr_ckpt2,
    bf16 *ptr_ckpt3, bf16 *ptr_Q, bf16 *ptr_K, bf16 *ptr_V, bf16 *ptr_g,
    bf16 *ptr_beta, const int live, const int core_num) {
  const float scale = 0.08838834764831844f;
  const int num_k_heads = 16;
  const int num_v_heads = 48;
  const int vhead_per_khead = 3;
  const int d = 128;
  const int block_h = 2;

  int core_index = get_core_index();
  if (core_index >= core_num)
    return;

  int K_heads_per_core = num_k_heads / core_num; // 4
  int Hstart = core_index * K_heads_per_core;
  int Hend = Hstart + K_heads_per_core;

  dim4 shape_qk_g = {live, 1, num_k_heads, d};
  dim4 shape_v_g = {live, 1, num_v_heads, d};
  dim4 shape_gb_g = {live, 1, 1, num_v_heads};
  dim4 shape_state_g = {1, num_v_heads, d, d};
  dim4 shape_out_g = {live, 1, num_v_heads, d};

  auto g_Q = gtensor<bf16>(shape_qk_g, GLOBAL, ptr_Q);
  auto g_K = gtensor<bf16>(shape_qk_g, GLOBAL, ptr_K);
  auto g_V = gtensor<bf16>(shape_v_g, GLOBAL, ptr_V);
  auto g_g = gtensor<bf16>(shape_gb_g, GLOBAL, ptr_g);
  auto g_beta = gtensor<bf16>(shape_gb_g, GLOBAL, ptr_beta);
  auto g_out = gtensor<bf16>(shape_out_g, GLOBAL, ptr_out);
  auto g_rec0 = gtensor<bf16>(shape_state_g, GLOBAL, ptr_rec0);
  auto g_ckpt1 = gtensor<bf16>(shape_state_g, GLOBAL, ptr_ckpt1);
  auto g_ckpt2 = gtensor<bf16>(shape_state_g, GLOBAL, ptr_ckpt2);
  auto g_ckpt3 = gtensor<bf16>(shape_state_g, GLOBAL, ptr_ckpt3);

  dim4 qk_block_shape = {block_h, 1, 1, d};
  dim4 v_block_shape = {block_h * vhead_per_khead, 1, 1, d};
  dim4 state_block_shape = {block_h * vhead_per_khead, d, 1, d};
  dim4 k_col_shape = {block_h, d, 1, 1};
  dim4 scalar_shape = {block_h * vhead_per_khead, 1, 1, 1};

  dim4 sub_vec_shape = {1, 1, 1, d};
  dim4 sub_state_shape = {1, d, 1, d};
  dim4 sub_kcol_shape = {1, d, 1, 1};

  for (int h_idx = Hstart; h_idx < Hend; h_idx += block_h) {
    int h_v_idx = h_idx * vhead_per_khead;
    int real_block_h = min(block_h, Hend - h_idx);
    int real_v_block_h = real_block_h * vhead_per_khead;

    dim4 qk_real_shape = {real_block_h, 1, 1, d};
    dim4 v_real_shape = {real_v_block_h, 1, 1, d};
    dim4 qk_global_shape = {1, 1, real_block_h, d};
    dim4 v_global_shape = {1, 1, real_v_block_h, d};
    dim4 gb_global_shape = {1, 1, 1, real_v_block_h};
    dim4 scalar_real_shape = {real_v_block_h, 1, 1, 1};
    dim4 k_col_real_shape = {real_block_h, d, 1, 1};
    dim4 state_offset = {0, h_v_idx, 0, 0};
    dim4 cur_state_global_shape = {1, real_v_block_h, d, d};
    dim4 state_real_shape = {real_v_block_h, d, 1, d};

    auto state_lt = make_tensor<bf16>(state_block_shape, state_real_shape);
    dma::load(state_lt, g_rec0.sub_view(cur_state_global_shape, state_offset)
                            .view(state_real_shape));

    for (int r = 0; r < live; r++) {
      auto Q_lt = make_tensor<bf16>(qk_block_shape, qk_real_shape);
      auto K_lt = make_tensor<bf16>(qk_block_shape, qk_real_shape);
      dim4 qk_offset = {r, 0, h_idx, 0};
      dma::load(Q_lt,
                g_Q.sub_view(qk_global_shape, qk_offset).view(qk_real_shape));
      dma::load(K_lt,
                g_K.sub_view(qk_global_shape, qk_offset).view(qk_real_shape));

      auto V_lt = make_tensor<bf16>(v_block_shape, v_real_shape);
      dim4 v_offset = {r, 0, h_v_idx, 0};
      dma::load(V_lt,
                g_V.sub_view(v_global_shape, v_offset).view(v_real_shape));

      dim4 scalar_offset = {r, 0, 0, h_v_idx};
      auto g_scalar = make_tensor<bf16>(scalar_shape, scalar_real_shape);
      dma::load(
          g_scalar,
          g_g.sub_view(gb_global_shape, scalar_offset).view(scalar_real_shape));

      auto g_exp = make_tensor<bf16>(scalar_shape, scalar_real_shape);
      exp_no_overflow(g_exp, g_scalar, &scalar_shape, &scalar_real_shape);

      auto beta_scalar = make_tensor<bf16>(scalar_shape, scalar_real_shape);
      dma::load(beta_scalar, g_beta.sub_view(gb_global_shape, scalar_offset)
                                 .view(scalar_real_shape));

      auto Q_norm_lt = make_tensor<bf16>(qk_block_shape, qk_real_shape);
      auto K_norm_lt = make_tensor<bf16>(qk_block_shape, qk_real_shape);
      q38_l2norm<bf16>(Q_norm_lt, Q_lt, block_h, d, real_block_h, d);
      q38_l2norm<bf16>(K_norm_lt, K_lt, block_h, d, real_block_h, d);

      tiu::fmul(Q_lt, Q_norm_lt, scale);

      auto K_col =
          make_tensor<bf16>(k_col_shape, k_col_real_shape, TPU_ROW_ALIGN);
      tiu::transpose_cw(K_col, K_norm_lt);

      tiu::fmul(state_lt, state_lt, g_exp);

      auto kv_mem = make_tensor<bf16>(v_block_shape, v_real_shape);
      for (int i = 0; i < real_block_h; i++) {
        for (int j = 0; j < vhead_per_khead; j++) {
          dim4 i_offset = {i, 0, 0, 0};
          auto key_sub = K_norm_lt.sub_view(sub_vec_shape, i_offset);
          dim4 ij_offset = {i * vhead_per_khead + j, 0, 0, 0};
          auto state_sub = state_lt.sub_view(sub_state_shape, ij_offset);
          auto kv_sub = kv_mem.sub_view(sub_vec_shape, ij_offset);
          tiu::fmm2(kv_sub, key_sub, state_sub);
        }
      }

      auto delta = make_tensor<bf16>(v_block_shape, v_real_shape);
      tiu::fsub(delta, V_lt, kv_mem);
      tiu::fmul(kv_mem, delta, beta_scalar);

      auto outer_prod = make_tensor<bf16>(state_block_shape, state_real_shape);
      for (int i = 0; i < real_block_h; i++) {
        for (int j = 0; j < vhead_per_khead; j++) {
          dim4 i_offset = {i, 0, 0, 0};
          auto k_sub = K_col.sub_view(sub_kcol_shape, i_offset);
          dim4 ij_offset = {i * vhead_per_khead + j, 0, 0, 0};
          auto delta_sub = kv_mem.sub_view(sub_vec_shape, ij_offset);
          auto outer_sub = outer_prod.sub_view(sub_state_shape, ij_offset);
          tiu::fmm2(outer_sub, k_sub, delta_sub);
        }
      }
      tiu::fadd(state_lt, state_lt, outer_prod);

      for (int i = 0; i < real_block_h; i++) {
        dim4 i_offset = {i, 0, 0, 0};
        auto query_sub = Q_lt.sub_view(sub_vec_shape, i_offset);
        for (int j = 0; j < vhead_per_khead; j++) {
          dim4 ij_offset = {i * vhead_per_khead + j, 0, 0, 0};
          auto state_sub = state_lt.sub_view(sub_state_shape, ij_offset);
          auto out_sub = kv_mem.sub_view(sub_vec_shape, ij_offset);
          tiu::fmm2(out_sub, query_sub, state_sub);
        }
      }

      dim4 out_offset = {r, 0, h_v_idx, 0};
      dim4 out_shape = {1, 1, real_v_block_h, d};
      dma::store(g_out.sub_view(out_shape, out_offset).view(v_real_shape),
                 kv_mem);

      if (r == 0) {
        dma::store(
            g_rec0.sub_view(cur_state_global_shape, state_offset)
                .view(state_real_shape),
            state_lt);
      } else if (r == 1) {
        dma::store(
            g_ckpt1.sub_view(cur_state_global_shape, state_offset)
                .view(state_real_shape),
            state_lt);
      } else if (r == 2) {
        dma::store(
            g_ckpt2.sub_view(cur_state_global_shape, state_offset)
                .view(state_real_shape),
            state_lt);
      } else if (r == 3) {
        dma::store(
            g_ckpt3.sub_view(cur_state_global_shape, state_offset)
                .view(state_real_shape),
            state_lt);
      }
    }
  }
}
