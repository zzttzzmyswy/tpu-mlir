#include "minicpmv47_kernel.h"

// MiniCPM-V-4.7 direct-coeff-view 4-core Prefill MoE (1x/2x/4x/8x/12x).
// Reads original W4BF16 group-128 weights and scales directly from shift_stage
// coeff banks (eliminating 960 MiB pf_exp_packed_scales_ion) and interleaves
// zero_point=8 (0x4100) in local SRAM.
extern "C" bool local_gen_support_mc47_moe_pf(void *, int) { return false; }

namespace {
constexpr int KiB = 1024;
constexpr int x = 0, gate = 64 * KiB, up = 72 * KiB, h = 80 * KiB,
              act = 96 * KiB, t0 = 104 * KiB, t1 = 112 * KiB;
constexpr int w = 128 * KiB, dq = 192 * KiB;
constexpr int split = 2;

void expert_run(int core, int group, int M, const tensor_spec_t *in,
                tensor_spec_t *out) {
  int count = in[0].shape[0];
  if ((count != 1 && count != 2 && count != 4 && count != 8 && count != 12) ||
      core < 0 || core > 3 || M <= 0 || M % (4 / std::min(count, 4)) ||
      M > 1024 / std::min(count, 4))
    std::abort();
  using namespace minicpmv47;
  check(in[0], kBf16, {count, M, 2048});
  check(out[0], kBf16, {count, M, 2048});
  const bool pipeline = count > 4;
  const int tab = (pipeline ? 180 : 120) * KiB, s = tab + 4 * KiB;
  const int second = pipeline ? act : 32 * KiB;
  const int shards = 4 / std::min(count, 4);
  int expert = group * 4 + core / shards;
  const int m = M / shards;
  auto p = in + 1 + expert * 2;
  check(p[0], kUint8, {517, 512, 1024});
  check(p[1], kBf16, {25281, 8192});
  constexpr int MiB = 1024 * 1024;
  uint64_t weights[] = {p[0].addr + 258 * MiB, p[0].addr,
                        p[0].addr + 129 * MiB};
  uint64_t scales[] = {p[1].addr + 4 * MiB, p[1].addr + 395 * MiB,
                       p[1].addr};
  const dim4 xs = {1, m, 1, 2048}, ms = {1, m, 1, 512 / split};
  const int off = (group * 4 + core) * m * 4096;
  constexpr int S0 = 160 * KiB, S1 = 168 * KiB, B = 176 * KiB;
  scalar_t val = {};
  val.u16 = 0x4100;
  dim4 shape = {1, 16, 1, 512};
  if (group == 0)
    tpu_bdc_set_C(s, val, &shape, nullptr, DT_BFP16);
  auto load = [&](int seq, int i, int tile, int n, int k) {
    dim4 packed = {1, n, 1, k / 2};
    tpu_gdma_cpy_S2L(w + (seq % 2) * 16 * KiB, weights[i] + tile * n * k / 2,
                     &packed, nullptr, nullptr, DT_UINT8);
    const bool down = i == 2;
    int width = n, stride = down ? 2048 : 512;
    dim4 sc = {1, down ? 4 : 16, 1, width}, st = {0, stride, stride, 1};
    tpu_gdma_cpy_S2L(seq % 2 ? S1 : S0, scales[i] + tile * width * 2, &sc,
                     nullptr, &st, DT_BFP16);
  };
  auto dot = [&](int seq, int y, int a, int n, int k) {
    int scale = seq % 2 ? S1 : S0;
    if (k == 512) {
      dim4 tr = {1, n, 1, 4};
      tpu_bdc_wc_trans(B, scale, &tr, DT_BFP16);
      scale = B;
    }
    dim4 sc = {1, n, 1, k / 128}, str = {0, 16, k / 128, 1},
         dst = {0, k / 64, k / 64, 2};
    tpu_bdc_cpy(s + 2, scale, &sc, &dst, &str, DT_BFP16);
    dim4 full = {1, n, 1, k};
    tpu_bdc_f16_group_dequant(dq, w + (seq % 2) * 16 * KiB, s, &full, DT_UINT4,
                              DT_BFP16, 128);
    tpu_bdc_fp_mm_R_trans(y, a, dq, m, k, n, DT_BFP16, DT_BFP16);
  };
  constexpr int nf = 512 / split, ny = 2048 / split;
  auto store = [&](int j, int where) {
    dim4 ys = {1, m, 1, ny};
    dim4 stride = {m * 2048, 2048, 2048, 1};
    tpu_gdma_cpy_L2S(out[0].addr + where + 2 * j * ny, j ? second : x,
                     &ys, &stride, nullptr, DT_BFP16);
  };
  if (group == 0) {
    tpu_gdma_cpy_S2L(x, in[0].addr + off, &xs, nullptr, nullptr, DT_BFP16);
    load(0, 0, 0, nf, 2048);
    tpu_bdc_load_fp_exp_coeff(tab, DT_BFP16);
  }
  const bool next = expert + 4 < count;
  const int group_bytes = 4 * m * 4096;
  for (int i = 0; i < split; i++) {
    tpu_parallel_start();
    dot(0, gate, x, nf, 2048);
    load(1, 1, i, nf, 2048);
    if (i == 0 && group > 0)
      store(1, off - group_bytes);
    tpu_parallel_end();
    tpu_parallel_start();
    dot(1, up, x, nf, 2048);
    if (i + 1 < split)
      load(0, 0, i + 1, nf, 2048);
    else
      load(0, 2, 0, ny, 512);
    tpu_bdc_fp_silu(act, gate, t0, t1, tab, 0, &ms, DT_BFP16);
    tpu_bdc_fp_mul(act, act, up, &ms, nullptr, nullptr, nullptr, DT_BFP16);
    dim4 dst = {((m + 15) / 16) * 512, 512, 512, 1};
    tpu_bdc_cpy(h + 2 * i * nf, act, &ms, &dst, nullptr, DT_BFP16);
    tpu_parallel_end();
  }
  for (int i = 0; i < split; i++) {
    tpu_parallel_start();
    dot(i, i ? second : x, h, ny, 512);
    if (i + 1 < split)
      load(i + 1, 2, i + 1, ny, 512);
    if (i)
      store(i - 1, off);
    if (next && i == split - 1) {
      weights[0] = p[8].addr + 258 * MiB;
      scales[0] = p[9].addr + 4 * MiB;
      load(0, 0, 0, nf, 2048);
      tpu_gdma_cpy_S2L(x, in[0].addr + off + group_bytes, &xs, nullptr,
                       nullptr, DT_BFP16);
    }
    tpu_parallel_end();
  }
  if (!next)
    store(split - 1, off);
}
} // namespace

extern "C" int backend_api_mc47_moe_pf_global(void *, int, tensor_spec_t *in,
                                              tensor_spec_t *out, void *node) {
  tpu_set_id_node(node);
  int core = tpu_workitem_index();
  for (int j = 0; j < (in[0].shape[0] + 3) / 4; j++)
    expert_run(core, j, in[0].shape[1], in, out);
  tpu_get_id_node(node);
  minicpmv47::record("mc47_moe_pf.used", core);
  return 0;
}
