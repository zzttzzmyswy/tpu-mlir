#include "cv84x6_kernel.h"

namespace {
// Inputs X, {weight, scale, zero} * 3, ids. The exporter verifies all
// zero-point nibbles are 8 before this specialization can be selected.
// Two experts per core. Each has two 256-wide tiles with gate/up/down
// operations, for 12 MM2s per core. Local addresses are bytes per lane.
constexpr int KiB = 1024, X = 0, Id = 4096, G = 8 * KiB, U = G + 512,
              H = U + 512, F = H + 512;
constexpr int T = F + 1024, W0 = T + 1024, W1 = W0 + 1024, Coeff = W1 + 1024,
              A = 16 * KiB, B = 24 * KiB;
constexpr int Quant = 36 * KiB, Trans = 40 * KiB, Raw = 64 * KiB,
              Sraw = 96 * KiB, W = 128 * KiB;
const dim4 xshape = {1, 1, 1, 2048}, mid = {1, 1, 1, 256};
static void fetch(int seq, const tensor_spec_t *in) {
  const int expert = seq / 6;
  const int which = seq % 3;
  const bool down = which == 2;
  const int tile = (seq / 3) % 2;
  auto p = in + 1 + 3 * which;
  const int w = Raw + (seq % 2) * 16 * KiB;
  const int scale = Sraw + (seq % 2) * 8 * KiB;
  // Expert indices already live in local memory. A single H gather
  // selects one bank for every channel, using the appropriate row stride.
  auto gather = [&](int dest, uint64_t src, int c, int width, int stride,
                    int idx, int rows, data_type_t type) {
    dim4 spec = {1, c, 1, width}, source = {0, stride, stride, 1},
         dst = {0, width, stride, 1}, off = {0, 0, 1, 1};
    scalar_t zero = {};
    tpu_gdma_h_gather_S2L(dest, src, Id + 64 + 32 * idx + expert * 4, true,
                          zero, &spec, rows * 256, &dst, &source, &off, type);
  };
  gather(w, p[0].addr + tile * (down ? 128 : 262144), down ? 2048 : 256,
         down ? 128 : 1024, down ? 256 : 1024, down ? 1 : 0, down ? 2048 : 512,
         DT_UINT8);
  gather(scale, p[1].addr + tile * (down ? 8192 : 512), down ? 2 : 16,
         down ? 2048 : 256, down ? 2048 : 512, down ? 3 : 2, down ? 4 : 16,
         DT_BFP16);
}
static void compute(int seq) {
  int part = seq % 3;
  bool down = part == 2;
  int k = down ? 256 : 2048, n = down ? 2048 : 256;
  int w = Raw + (seq % 2) * 16 * KiB;
  int scale = Sraw + (seq % 2) * 8 * KiB;
  // Down scales [2,2048] differ from the gate/up per-lane packing.
  // Transpose the two groups and respect the EU-aligned BF16 row stride.
  if (down) {
    dim4 shape = {1, 2048, 1, 2};
    tpu_bdc_wc_trans(Trans, scale, &shape, DT_BFP16);
    scale = Trans;
  }
  dim4 sc = {1, n, 1, k / 128}, src = {0, 16, k / 128, 1},
       dst = {0, k / 64, k / 64, 2};
  tpu_bdc_cpy(Quant + 2, scale, &sc, &dst, &src, DT_BFP16);
  dim4 full = {1, n, 1, k};
  tpu_bdc_f16_group_dequant(W, w, Quant, &full, DT_UINT4, DT_BFP16, 128);
  int result = down ? (seq % 6 == 2 ? A : B) : (part ? U : G);
  tpu_bdc_fp_mm_R_trans(result, down ? H : X, W, 1, k, n,
                        down ? DT_FP32 : DT_BFP16, DT_BFP16);
  // Match the Mlp lowering, including FP32 sigmoid, both BF16 products
  // and FP32 accumulation of the two K=256 down partials.
  if (part == 0) {
    tpu_bdc_cast(F, G, &mid, nullptr, nullptr, DT_FP32, DT_BFP16,
                 RM_HALF_TO_EVEN);
    tpu_bdc_fp_sigmoid(T, F, W0, W1, Coeff, 0, &mid, DT_FP32);
    tpu_bdc_cast(H, T, &mid, nullptr, nullptr, DT_BFP16, DT_FP32,
                 RM_HALF_TO_EVEN);
    tpu_bdc_fp_mul(H, G, H, &mid, nullptr, nullptr, nullptr, DT_BFP16);
  } else if (part == 1) {
    tpu_bdc_fp_mul(H, U, H, &mid, nullptr, nullptr, nullptr, DT_BFP16);
  } else if (seq % 6 == 5) {
    tpu_bdc_fp_add(A, A, B, &xshape, nullptr, nullptr, nullptr, DT_FP32);
    tpu_bdc_cast(A, A, &xshape, nullptr, nullptr, DT_BFP16, DT_FP32,
                 RM_HALF_TO_EVEN);
  }
}
} // namespace

static int route(tensor_spec_t *in, tensor_spec_t *out, void *node, const char *marker) {
  tpu_set_id_node(node);
  const int worker = tpu_workitem_index();
  cv84x6::for_tiles(worker, [&](int core) {
    using namespace cv84x6;
    if (core < 0 || core > 3)
      std::abort();
    check(in[0], kBf16, {1, 1, 2048});
    for (int i : {1, 4}) {
      check(in[i], kUint8, {256, 512, 1024});
      check(in[i + 1], kBf16, {256, 16, 512});
      check(in[i + 2], kUint8, {256, 16, 256});
    }
    check(in[7], kUint8, {256, 2048, 256});
    check(in[8], kBf16, {256, 4, 2048});
    check(in[9], kUint8, {256, 2, 2048});
    check(in[10], kInt32, {1, 1, 8});
    check(out[0], kBf16, {1, 8, 2048});
    dim4 ids = {1, 16, 1, 8};
    tpu_gdma_channel_bcast_S2L(Id, in[10].addr, &ids, nullptr, nullptr, DT_INT32);
    int factors[] = {512, 2048, 16, 4};
    for (int i = 0; i < 4; i++) {
      scalar_t value = {};
      value.s32 = factors[i];
      tpu_bdc_int_mul_C(Id + 64 + i * 32, Id, value, &ids, nullptr, nullptr,
                        DT_INT32, DT_INT32, DT_INT32, 0, RM_HALF_AWAY_FROM_ZERO,
                        true);
    }
    scalar_t b = {};
    b.u16 = 0x4100; // BF16 8, even slots of (zero, scale) pairs
    dim4 quant = {1, 16, 1, 512};
    tpu_bdc_set_C(Quant, b, &quant, nullptr, DT_BFP16);
    tpu_gdma_cpy_S2L(X, in[0].addr, &xshape, nullptr, nullptr, DT_BFP16);
    tpu_bdc_load_fp_exp_coeff(Coeff, DT_FP32);
    int start = core * 12;
    fetch(start, in);
    for (int j = start; j < start + 12; j++) {
      tpu_parallel_start();
      if (j + 1 < start + 12)
        fetch(j + 1, in);
      compute(j);
      tpu_parallel_end();
      if (j % 6 == 5)
        tpu_gdma_cpy_L2S(out[0].addr + 4096 * (j / 6), A, &xshape, nullptr,
                         nullptr, DT_BFP16);
    }
  });
  tpu_get_id_node(node);
  cv84x6::record(marker, worker);
  return 0;
}

CV84X6_GLOBAL(route_decode) {
  return route(in, out, node, "route_decode.used");
}

CV84X6_GLOBAL(mc47_route_decode) {
  return route(in, out, node, "mc47_route_decode.used");
}
