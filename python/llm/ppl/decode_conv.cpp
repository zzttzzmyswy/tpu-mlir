#include "cv84x6_kernel.h"
// Read three history rows and the new row exactly once per column. Every
// core writes the same stripe in both outputs, even for in-place buffers.
template <int Width>
static int decode_conv(tensor_spec_t *in, tensor_spec_t *out, void *node, const char *marker) {
  tpu_set_id_node(node);
  using namespace cv84x6;
  const int worker = tpu_workitem_index();
  cv84x6::for_tiles(worker, [&](int core) {
    check(in[0], kBf16, {1, 4, Width});
    for (int i = 1; i < 6; i++)
      check(in[i], kBf16, {1, 1, Width});
    check(out[0], kBf16, {1, 4, Width});
    check(out[1], kBf16, {1, Width});
    constexpr int Lane = Width / (4 * 16);
    constexpr int S = 2 * Lane, X = 0, W = 2048, A = 4096, B = 6144, Y = 8192,
                  P = 12288, Q = 16384, T = 20480;
    const dim4 v = {1, 16, 1, Lane}, prev = {3, 16, 1, Lane},
               state = {4, 16, 1, Lane}, st = {Width, Lane, Lane, 1};
    const int offset = core * (Width / 4) * 2;
    tpu_gdma_cpy_S2L(X, in[0].addr + offset + Width * 2, &prev, nullptr, &st,
                     DT_BFP16);
    tpu_gdma_cpy_S2L(X + 3 * S, in[1].addr + offset, &v, nullptr, nullptr,
                     DT_BFP16);
    for (int i = 0; i < 4; i++)
      tpu_gdma_cpy_S2L(W + i * S, in[2 + i].addr + offset, &v, nullptr, nullptr,
                       DT_BFP16);
    tpu_parallel_start();
    tpu_gdma_cpy_L2S(out[0].addr + offset, X, &state, &st, nullptr, DT_BFP16);
    tpu_bdc_load_fp_exp_coeff(T, DT_BFP16);
    for (int j = 0; j < 4; j++) {
      tpu_bdc_fp_mul(j ? B : A, X + j * S, W + j * S, &v, nullptr, nullptr,
                     nullptr, DT_BFP16);
      if (j)
        tpu_bdc_fp_add(A, A, B, &v, nullptr, nullptr, nullptr, DT_BFP16);
    }
    tpu_bdc_fp_silu(Y, A, P, Q, T, 0, &v, DT_BFP16);
    tpu_parallel_end();
    tpu_gdma_cpy_L2S(out[1].addr + offset, Y, &v, nullptr, nullptr, DT_BFP16);
  });
  tpu_get_id_node(node);
  cv84x6::record(marker, worker);
  return 0;
}

CV84X6_GLOBAL(conv_decode) {
  return decode_conv<8192>(in, out, node, "conv_decode.used");
}

CV84X6_GLOBAL(q35_conv_decode) {
  return decode_conv<8192>(in, out, node, "q35_conv_decode.used");
}

CV84X6_GLOBAL(q38_conv_decode) {
  return decode_conv<10240>(in, out, node, "q38_conv_decode.used");
}

CV84X6_GLOBAL(mc47_conv_decode) {
  return decode_conv<8192>(in, out, node, "mc47_conv_decode.used");
}
