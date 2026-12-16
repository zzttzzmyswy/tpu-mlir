#include "cv84x6_tiles.h"
// stateless fused prefill Conv1d + SiLU(QKV) + SiLU(Z) for CV84X6 auxiliary
// GDN models (WeMM-Omni-0.9B/3B, Valen-0.8B): qkv=6144, z=2048, k=4, BF16 or FP16.
#include "tpu_kernel.h"
#include "tpu_mlir/Backend/BM168x/Param.h"
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>

namespace {
constexpr int kFp16 = 1, kBf16 = 8;

inline void check_spec(const tensor_spec_t &t, int dtype,
                       std::initializer_list<int> dims) {
  if (t.dtype != dtype || t.dims != int(dims.size()) ||
      !std::equal(dims.begin(), dims.end(), t.shape)) {
    std::fprintf(stderr, "Unexpected aux_conv_pf layout, dtype=%d rank=%d\n",
                 t.dtype, t.dims);
    std::abort();
  }
}

inline void record_used(const char *path, int core) {
  FILE *used = std::fopen(path, "ab");
  if (!used || std::fputc('0' + core, used) == EOF || std::fclose(used))
    std::abort();
}
}  // namespace

extern "C" bool local_gen_support_aux_conv_pf(void *, int) { return false; }

extern "C" int backend_api_aux_conv_pf_global(void *, int, tensor_spec_t *in,
                                              tensor_spec_t *out, void *node) {
  tpu_set_id_node(node);
  const int worker = tpu_workitem_index();
  cv84x6::for_tiles(worker, [&](int core) {
    const int dt = in[0].dtype;
    const int L = in[0].shape[1];
    if (core < 0 || core >= 4 || (dt != kBf16 && dt != kFp16) ||
        L < 64 || L > 2048 || (L % 4) != 0)
      std::abort();

    check_spec(in[0], dt, {1, L, 8192});
    check_spec(in[1], dt, {1, 4, 6144});
    for (int j = 0; j < 4; ++j)
      check_spec(in[2 + j], dt, {1, 1, 6144});
    check_spec(out[0], dt, {1, L, 16, 128});
    check_spec(out[1], dt, {1, L, 16, 128});
    check_spec(out[2], dt, {1, L, 16, 128});
    check_spec(out[3], dt, {1, L, 2048});

    const data_type_t bdc_dt = (dt == kBf16) ? DT_BFP16 : DT_FP16;
    const bool fp16_via_f32 = (dt == kFp16);
    const int rows_core = L / 4;
    const int r0 = core * rows_core;
    // For BF16: T=64 rows * 128 elems * 2B = 16KB per buffer.
    // For FP16: T=32 rows * 128 elems * 4B = 16KB per FP32 buffer so SiLU runs
    // in FP32 (avoiding DT_FP16 tpu_bdc_fp_silu NaN/Inf overflow on BM1684X2).
    const int T = fp16_via_f32 ? 32 : 64;
    constexpr int N = 16, K = 1024;
    // LMEM offsets per lane (16 lanes, total ~124K << 256K):
    // X: 67*256 = 17152B (reserve 20K)
    // A, B, C, P, Q, F0: 16K each; Table: 4K; W: 4*256 = 1K.
    constexpr int X = 0, A = 20 * K, B = 36 * K, C = 52 * K, P = 68 * K,
                  Q = 84 * K, F0 = 100 * K, Table = 116 * K, W = 120 * K;
    dim4 weight = {1, N, 1, 128}, bias = {0, 128, 128, 1},
         stride = {8192, 128, 128, 1}, cs = {6144, 128, 128, 1},
         ys = {2048, 128, 128, 1};
    tpu_bdc_load_fp_exp_coeff(Table, fp16_via_f32 ? DT_FP32 : DT_BFP16);

    auto run_silu = [&](int dst, int src, const dim4 &el) {
      if (fp16_via_f32) {
        tpu_bdc_cast(F0, src, &el, nullptr, nullptr, DT_FP32, DT_FP16,
                     RM_HALF_TO_EVEN);
        tpu_bdc_fp_silu(P, F0, Q, B, Table, 0, &el, DT_FP32);
        tpu_bdc_cast(dst, P, &el, nullptr, nullptr, DT_FP16, DT_FP32,
                     RM_HALF_TO_EVEN);
      } else {
        tpu_bdc_fp_silu(dst, src, P, Q, Table, 0, &el, DT_BFP16);
      }
    };

    // Process Q (ch=0), K (ch=1), V (ch=2), each 2048 channels = 16 lanes x 128
    for (int ch = 0; ch < 3; ++ch) {
      const int col_off = ch * 2048;
      for (int j = 0; j < 4; ++j) {
        tpu_gdma_cpy_S2L(W + j * 256, in[2 + j].addr + uint64_t(col_off) * 2,
                         &weight, nullptr, nullptr, bdc_dt);
      }
      for (int i = 0; i < rows_core; i += T) {
        const int rows = std::min(rows_core - i, T);
        const int gr = r0 + i;
        dim4 xs = {rows, N, 1, 128};
        if (gr == 0) {
          dim4 prev = {3, N, 1, 128};
          tpu_gdma_cpy_S2L(X, in[1].addr + uint64_t(6144 + col_off) * 2,
                           &prev, nullptr, &cs, bdc_dt);
          tpu_gdma_cpy_S2L(X + 768, in[0].addr + uint64_t(col_off) * 2,
                           &xs, nullptr, &stride, bdc_dt);
        } else {
          dim4 conv = {rows + 3, N, 1, 128};
          tpu_gdma_cpy_S2L(X, in[0].addr + uint64_t((gr - 3) * 8192 + col_off) * 2,
                           &conv, nullptr, &stride, bdc_dt);
        }
        for (int j = 0; j < 4; ++j) {
          tpu_bdc_fp_mul(j ? B : A, X + j * 256, W + j * 256, &xs, nullptr,
                         nullptr, &bias, bdc_dt);
          if (j)
            tpu_bdc_fp_add(A, A, B, &xs, nullptr, nullptr, nullptr, bdc_dt);
        }
        dim4 el = {1, N, 1, rows * 128};
        run_silu(C, A, el);
        tpu_gdma_cpy_L2S(out[ch].addr + uint64_t(gr) * 2048 * 2, C, &xs, &ys,
                         nullptr, bdc_dt);
      }
    }

    // Process Z (2048 channels at offset 6144): SiLU(Z) -> out[3]
    for (int i = 0; i < rows_core; i += T) {
      const int rows = std::min(rows_core - i, T);
      const int gr = r0 + i;
      dim4 xs = {rows, N, 1, 128};
      dim4 el = {1, N, 1, rows * 128};
      tpu_gdma_cpy_S2L(X, in[0].addr + uint64_t(gr * 8192 + 6144) * 2,
                       &xs, nullptr, &stride, bdc_dt);
      run_silu(C, X, el);
      tpu_gdma_cpy_L2S(out[3].addr + uint64_t(gr) * 2048 * 2, C, &xs, &ys,
                       nullptr, bdc_dt);
    }

  });
  tpu_get_id_node(node);
  record_used("aux_conv_pf.used", worker);
  return 0;
}
