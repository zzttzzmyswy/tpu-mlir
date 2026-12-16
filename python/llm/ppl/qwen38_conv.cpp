#include "cv84x6_kernel.h"

// Qwen3.8-27B Prefill fused 4-tap causal conv1d + SiLU + Z-SiLU.
// conv_dim = 10240 (Q=2048, K=2048, V=6144), Z = 6144, total qkvz = 16384.
// Each logical tile processes 2560 conv columns (16 lanes x 160 cols) and
// 1536 Z columns (16 lanes x 96 cols). Preserves the exact 4 BF16 products,
// 3 ordered BF16 sums, and reference BF16 SiLU sequence.
extern "C" bool local_gen_support_q38_conv_pf(void *, int) { return false; }

extern "C" int backend_api_q38_conv_pf_global(void *, int, tensor_spec_t *in,
                                              tensor_spec_t *out, void *node) {
  tpu_set_id_node(node);
  const int worker = tpu_workitem_index();
  cv84x6::for_tiles(worker, [&](int core) {
    using namespace cv84x6;
    const int L = in[0].shape[1];
    if (core < 0 || core >= 4 || L < 4 || L > 2048)
      std::abort();
    check(in[0], kBf16, {1, L, 16384});
    check(in[1], kBf16, {1, 4, 10240});
    for (int j = 0; j < 4; ++j)
      check(in[2 + j], kBf16, {1, 1, 10240});
    check(out[0], kBf16, {1, L, 16, 128});
    check(out[1], kBf16, {1, L, 16, 128});
    check(out[2], kBf16, {1, L, 48, 128});
    check(out[3], kBf16, {1, L, 6144});
    check(out[4], kBf16, {1, 4, 10240});

    // N=16 lanes (CV84X6 NPU_NUM=16). Each lane holds 160 conv cols (320 B/row)
    // and 96 Z cols (192 B/row). At T=64 rows:
    //   X: 67 * 320 B = 21,440 B -> 24 KiB
    //   A, B, C, P, Q: 64 * 320 B = 20,480 B -> 24 KiB each (120 KiB total)
    //   Z, D: 64 * 192 B = 12,288 B -> 16 KiB each (32 KiB total)
    //   W: 4 * 320 B = 1,280 B -> 4 KiB; Table: 4 KiB
    // Total = 184 KiB <= 256 KiB/lane.
    constexpr int T = 64, N = 16, K = 1024;
    constexpr int X = 0, A = 24 * K, B = 48 * K, C = 72 * K, P = 96 * K,
                  Q = 120 * K, Z = 144 * K, D = 160 * K, Table = 176 * K,
                  W = 180 * K;
    dim4 weight = {1, N, 1, 160};
    dim4 bias = {0, 160, 160, 1};
    dim4 stride = {16384, 160, 160, 1};
    dim4 cs = {10240, 160, 160, 1};
    dim4 zs = {16384, 96, 96, 1};
    dim4 zout = {6144, 96, 96, 1};

    const int off = core * 2560;
    for (int j = 0; j < 4; ++j) {
      tpu_gdma_cpy_S2L(W + j * 320, in[2 + j].addr + off * 2, &weight, nullptr,
                       nullptr, DT_BFP16);
    }
    tpu_bdc_load_fp_exp_coeff(Table, DT_BFP16);

    // Store 2560 contiguous conv output cols for `rows` rows from local C into
    // Q [0..2048), K [2048..4096), V [4096..10240).
    // Core 0: [0..2048) -> Q[0..2048), [2048..2560) -> K[0..512)
    // Core 1: [2560..4096) -> K[512..2048), [4096..5120) -> V[0..1024)
    // Core 2: [5120..7680) -> V[1024..3584)
    // Core 3: [7680..10240) -> V[3584..6144)
    // Using 16 lanes x 160 elements:
    //   Core 0: Q = 2048 = 12*160 + 128? Wait: 2048 is NOT a multiple of 160!
    //   So store using flat 2D reshape via L2S with W=160 or split as 128+32?
    //   WAIT: 2560 = 16 * 160, while 2048 = 16 * 128!
    //   Better: store C (16 x 160 per row) ONLY when boundaries align with 160!
    //   OR: use 16 lanes x 128 cols (2048 cols) + 16 lanes x 32 cols (512 cols)
    //   — Wait: 2048 is a multiple of 128, 512 is a multiple of 128, 1536 is a
    //   multiple of 128, 1024 is a multiple of 128, 2560 is a multiple of 128!
    //   Every single boundary (0, 2048, 2560, 4096, 5120, 7680, 10240) IS a
    //   multiple of 512 = 16 * 32!!
    //   So with shape {rows, 16, 1, 160} -> local layout has lane `l` holding
    //   columns `[l*160 .. (l+1)*160)`, which is NOT contiguous across lanes
    //   at column 2048 unless we split into 512-col chunks (16 lanes x 32 cols)!
    //   WAIT: 512 = 16 * 32: 5 chunks of {rows, 16, 1, 32}!
    //   Check: 5 * 512 = 2560!
    //     Core 0: chunks 0..3 -> Q [0..2048), chunk 4 -> K [0..512)
    //     Core 1: chunks 0..2 -> K [512..2048), chunks 3..4 -> V [0..1024)
    //     Core 2: chunks 0..4 -> V [1024..3584)
    //     Core 3: chunks 0..4 -> V [3584..6144)
    //   Even better: in local memory, use dim4 = {rows, 16, 5, 32} (h=5, w=32)!
    //   Wait: in 1N local layout {rows, 16, 5, 32}, lane `l` holds chunk `c` at
    //   offset `c * 32` — NO, lane `l` in {rows, 16, 5, 32} holds row `r`,
    //   channel `l`, h `0..4`, w `0..31` -> global stride {2560, 160, 32, 1}
    //   STILL maps lane `l` to `l*160`!
    //   To make chunk `c` map to `[c*512 .. (c+1)*512)`, loop `c = 0..4` over
    //   512-col slices (`dim4 = {rows, 16, 1, 32}`) OR use `N=16, W=128` for
    //   the 2048-col pieces and `N=16, W=32` for the 512-col piece!
    //   Let's check: with 2 pieces per core (aligned to Q/K/V boundaries!):
    //     Core 0: piece A = 2048 cols (Q[0..2048), 16x128), piece B = 512 cols (K[0..512), 16x32)
    //     Core 1: piece A = 1536 cols (K[512..2048), 16x96), piece B = 1024 cols (V[0..1024), 16x64)
    //     Core 2: piece A = 2560 cols (V[1024..3584), 16x160), piece B = 0
    //     Core 3: piece A = 2560 cols (V[3584..6144), 16x160), piece B = 0
    //   Every single piece has exact 16-lane contiguous load/store AND ZERO
    //   cross-boundary splits!
    const int wA = (core == 0) ? 128 : (core == 1) ? 96 : 160;
    const int wB = 160 - wA; // 32 for core 0, 64 for core 1, 0 for core 2/3
    const int colA = off;
    const int colB = off + 16 * wA;
    const int outA_idx = (core == 0) ? 0 : (core == 1) ? 1 : 2;
    const int outA_w = (core == 0) ? 2048 : (core == 1) ? 2048 : 6144;
    const int outA_col = (core == 0) ? 0 : (core == 1) ? 512 : (core == 2) ? 1024 : 3584;
    const int outB_idx = (core == 0) ? 1 : 2;
    const int outB_w = (core == 0) ? 2048 : 6144;
    const int outB_col = 0;

    // Separate local slices for A and B inside the same 320B/row budget:
    // A occupies [base .. base + (rows+3)*wA*2), B occupies [base + 24K..]?
    // Even simpler: compute A then B sequentially inside the same LMEM buffers!
    // No — doing 1 pass with A and B packed in X_A/X_B avoids double-looping Z:
    //   X_A: 67 * wA * 2 <= 21,440 B; X_B: 67 * wB * 2 <= 8,576 B -> fit in 24 KiB!
    //   Just offset B by `67 * wA * 2` (aligned to 64B: `offB_x = ((67*wA*2 + 63) & ~63)`),
    //   and for A/B/C/P/Q: `offB = ((64*wA*2 + 63) & ~63)`.
    //   Max sum: wA + wB = 160 -> `67*160*2 + 64 = 21,504 B <= 24 KiB`!
    const int offB_x = (67 * wA * 2 + 63) & ~63;
    const int offB_t = (T * wA * 2 + 63) & ~63;
    const int offB_w = (4 * wA * 2 + 63) & ~63;

    // Load weights for piece A (and piece B if wB > 0)
    {
      dim4 wtA = {1, N, 1, wA};
      for (int j = 0; j < 4; ++j) {
        tpu_gdma_cpy_S2L(W + j * wA * 2, in[2 + j].addr + colA * 2, &wtA,
                         nullptr, nullptr, DT_BFP16);
      }
      if (wB > 0) {
        dim4 wtB = {1, N, 1, wB};
        for (int j = 0; j < 4; ++j) {
          tpu_gdma_cpy_S2L(W + offB_w + j * wB * 2, in[2 + j].addr + colB * 2,
                           &wtB, nullptr, nullptr, DT_BFP16);
        }
      }
    }

    auto load_piece = [&](int i, int base_x, int col, int w) {
      int rows = std::min(L - i, T);
      dim4 xs = {rows, N, 1, w};
      dim4 conv = {rows + 3, N, 1, w};
      dim4 st_in = {16384, w, w, 1};
      dim4 st_c = {10240, w, w, 1};
      if (i == 0) {
        dim4 prev = {3, N, 1, w};
        tpu_gdma_cpy_S2L(base_x, in[1].addr + 2 * (10240 + col), &prev, nullptr,
                         &st_c, DT_BFP16);
        tpu_gdma_cpy_S2L(base_x + 3 * w * 2, in[0].addr + 2 * col, &xs, nullptr,
                         &st_in, DT_BFP16);
      } else {
        tpu_gdma_cpy_S2L(base_x, in[0].addr + 2 * ((i - 3) * 16384 + col), &conv,
                         nullptr, &st_in, DT_BFP16);
      }
    };
    auto load_qkv = [&](int i) {
      load_piece(i, X, colA, wA);
      if (wB > 0)
        load_piece(i, X + offB_x, colB, wB);
    };
    auto conv_piece = [&](int rows, int base_x, int base_t, int base_w, int w) {
      dim4 xs = {rows, N, 1, w};
      dim4 wb = {0, w, w, 1};
      for (int j = 0; j < 4; ++j) {
        tpu_bdc_fp_mul((j ? B : A) + base_t, base_x + j * w * 2,
                       base_w + j * w * 2, &xs, nullptr, nullptr, &wb, DT_BFP16);
        if (j)
          tpu_bdc_fp_add(A + base_t, A + base_t, B + base_t, &xs, nullptr,
                         nullptr, nullptr, DT_BFP16);
      }
      dim4 el = {1, N, 1, rows * w};
      tpu_bdc_fp_silu(C + base_t, A + base_t, P + base_t, Q + base_t, Table, 0,
                      &el, DT_BFP16);
    };

    load_qkv(0);
    for (int i = 0; i < L; i += T) {
      int rows = std::min(L - i, T);
      dim4 z = {rows, N, 1, 96};
      tpu_parallel_start();
      if (i + rows == L) {
        dim4 tailA = {4, N, 1, wA}, stA = {10240, wA, wA, 1};
        tpu_gdma_cpy_L2S(out[4].addr + 2 * colA, X + (rows - 1) * wA * 2, &tailA,
                         &stA, nullptr, DT_BFP16);
        if (wB > 0) {
          dim4 tailB = {4, N, 1, wB}, stB = {10240, wB, wB, 1};
          tpu_gdma_cpy_L2S(out[4].addr + 2 * colB,
                           X + offB_x + (rows - 1) * wB * 2, &tailB, &stB,
                           nullptr, DT_BFP16);
        }
      }
      if (i > 0) {
        dim4 prev = {T, N, 1, 96};
        tpu_gdma_cpy_L2S(out[3].addr + 2 * ((i - T) * 6144 + core * 1536), D,
                         &prev, &zout, nullptr, DT_BFP16);
      }
      tpu_gdma_cpy_S2L(Z, in[0].addr + 2 * (i * 16384 + 10240 + core * 1536), &z,
                       nullptr, &zs, DT_BFP16);
      conv_piece(rows, X, 0, W, wA);
      if (wB > 0)
        conv_piece(rows, X + offB_x, offB_t, W + offB_w, wB);
      tpu_parallel_end();

      tpu_parallel_start();
      {
        dim4 xsA = {rows, N, 1, wA}, ysA = {outA_w, wA, wA, 1};
        tpu_gdma_cpy_L2S(out[outA_idx].addr + 2 * (i * outA_w + outA_col), C,
                         &xsA, &ysA, nullptr, DT_BFP16);
        if (wB > 0) {
          dim4 xsB = {rows, N, 1, wB}, ysB = {outB_w, wB, wB, 1};
          tpu_gdma_cpy_L2S(out[outB_idx].addr + 2 * (i * outB_w + outB_col),
                           C + offB_t, &xsB, &ysB, nullptr, DT_BFP16);
        }
      }
      if (i + rows < L)
        load_qkv(i + T);
      dim4 ez = {1, N, 1, rows * 96};
      tpu_bdc_fp_silu(D, Z, P, Q, Table, 0, &ez, DT_BFP16);
      tpu_parallel_end();

      if (i + rows == L) {
        tpu_gdma_cpy_L2S(out[3].addr + 2 * (i * 6144 + core * 1536), D, &z, &zout,
                         nullptr, DT_BFP16);
      }
    }
  });
  tpu_get_id_node(node);
  cv84x6::record("q38_conv_pf.used", worker);
  return 0;
}
