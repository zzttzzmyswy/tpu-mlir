// Isolated four-core measurements. Never linked into the inference model.
#include "cv84x6_kernel.h"

extern "C" bool local_gen_support_roof(void *, int) { return false; }

namespace {
void bandwidth(int core, const tensor_spec_t &x, const tensor_spec_t &y) {
  using namespace cv84x6;
  constexpr int MiB = 1 << 20;
  const dim4 contiguous = {1, 512, 1, 1024};
  const bool read = x.dims == 4, write = y.dims == 4;
  if (!read && !write) std::abort();
  auto check_tile = [](const tensor_spec_t &t, bool full) {
    if (full)
      check(t, kBf16, {4, 128, 512, 1024});
    else
      check(t, kBf16, {4, 512, 1024});
  };
  check_tile(x, read);
  check_tile(y, write);
  if (!read)
    tpu_gdma_cpy_S2L(0, x.addr + core * MiB, &contiguous, nullptr, nullptr, DT_BFP16);
  for (int j = 0; j < 128; ++j) {
    const int off = (core * 128 + j) * MiB;
    if (read)
      tpu_gdma_cpy_S2L(0, x.addr + off, &contiguous, nullptr, nullptr, DT_BFP16);
    if (write)
      tpu_gdma_cpy_L2S(y.addr + off, 0, &contiguous, nullptr, nullptr, DT_BFP16);
  }
  if (!write)
    tpu_gdma_cpy_L2S(y.addr + core * MiB, 0, &contiguous, nullptr, nullptr, DT_BFP16);
}

void kv_read(int core, const tensor_spec_t &x, const tensor_spec_t &y) {
  using namespace cv84x6;
  const bool strided = x.shape[1] == 512;
  if (strided)
    check(x, kBf16, {512, 512, 4, 256});
  else
    check(x, kBf16, {512, 4, 512, 256});
  check(y, kBf16, {4, 512, 256});
  const dim4 span = {1, 512, 1, 256}, step = {512 * 1024, 1024, 256, 1};
  for (int i = 0; i < 512; ++i) {
    int off = (i << 20) + core * (strided ? 512 : 262144);
    tpu_gdma_cpy_S2L(0, x.addr + off, &span, nullptr, strided ? &step : nullptr, DT_BFP16);
  }
  tpu_gdma_cpy_L2S(y.addr + core * 262144, 0, &span, nullptr, nullptr, DT_BFP16);
}

void matmul(int core, const tensor_spec_t *in, const tensor_spec_t &out) {
  using namespace cv84x6;
  constexpr int m = 256, k = 2048, n = 512;
  constexpr int X = 0, W = 64 * 1024, Y = 192 * 1024;
  check(in[0], kBf16, {4, m, k});
  check(in[1], kBf16, {4, n, k});
  check(out, kBf16, {4, m, n});
  const dim4 xs = {1, m, 1, k}, ws = {1, n, 1, k}, ys = {1, m, 1, n};
  tpu_gdma_cpy_S2L(X, in[0].addr + 2 * core * m * k, &xs, nullptr, nullptr, DT_BFP16);
  tpu_gdma_cpy_S2L(W, in[1].addr + 2 * core * n * k, &ws, nullptr, nullptr, DT_BFP16);
  for (int j = 0; j < 64; ++j)
    tpu_bdc_fp_mm_R_trans(Y, X, W, m, k, n, DT_BFP16, DT_BFP16);
  tpu_gdma_cpy_L2S(out.addr + 2 * core * m * n, Y, &ys, nullptr, nullptr, DT_BFP16);
}
} // namespace

extern "C" int backend_api_roof_global(void *, int, tensor_spec_t *in,
                                       tensor_spec_t *out, void *node) {
  tpu_set_id_node(node);
  const int worker = tpu_workitem_index();
  cv84x6::for_tiles(worker, [&](int core) {
    if (core < 0 || core >= 4) std::abort();
    if (in[0].shape[0] == 512)
      kv_read(core, *in, *out);
    else if (in[0].dims == 3 && in[0].shape[1] == 256)
      matmul(core, in, *out);
    else
      bandwidth(core, *in, *out);
  });
  tpu_get_id_node(node);
  cv84x6::record("roof.used", worker);
  return 0;
}
