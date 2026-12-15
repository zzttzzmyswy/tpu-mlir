// In-place BF16 layout conversion for completed Split-K pages. Launch
// four independent K/V buffers. Each core loads its entire page before
// writing any part of it, so no input can be clobbered by another core.
#include "qwen36_kernel.h"

namespace {
int convert(tensor_spec_t *in, tensor_spec_t *out, void *node, bool pack) {
  tpu_set_id_node(node);
  const int core = tpu_workitem_index();
  if (core < 0 || core >= 4)
    std::abort();
  const int count = in[core].shape[0];
  if (count <= 0 || count > 16 || (count & (count - 1)))
    std::abort();
  qwen36::check(in[core], qwen36::kBf16, {count, 4096, 512});
  qwen36::check(out[core], qwen36::kBf16, {count, 4096, 512});
  // A pair of even/odd rows has four logical heads. Local strides are
  // in elements per lane. Both global formats use exactly 4 MiB/page.
  constexpr int bytes = 4096 * 512 * 2;
  const dim4 rows = {1, 2048, 1, 1024}, heads = {4, 2048, 1, 256};
  const dim4 stride = {256, 1024, 256, 1};
  for (int i = 0; i < count; ++i) {
    const uint64_t src = in[core].addr + i * bytes;
    const uint64_t dst = out[core].addr + i * bytes;
    if (pack) {
      tpu_gdma_cpy_S2L(0, src, &rows, nullptr, nullptr, DT_BFP16);
      tpu_gdma_cpy_L2S(dst, 0, &heads, nullptr, &stride, DT_BFP16);
    } else {
      tpu_gdma_cpy_S2L(0, src, &heads, &stride, nullptr, DT_BFP16);
      tpu_gdma_cpy_L2S(dst, 0, &rows, nullptr, nullptr, DT_BFP16);
    }
  }
  tpu_get_id_node(node);
  qwen36::record(pack ? "kv_pack.used" : "kv_unpack.used", core);
  return 0;
}
} // namespace

extern "C" bool local_gen_support_kv_pack(void *, int) { return false; }
extern "C" bool local_gen_support_kv_unpack(void *, int) { return false; }
extern "C" int backend_api_kv_pack_global(void *, int, tensor_spec_t *in,
                                          tensor_spec_t *out, void *node) {
  return convert(in, out, node, true);
}
extern "C" int backend_api_kv_unpack_global(void *, int, tensor_spec_t *in,
                                            tensor_spec_t *out, void *node) {
  return convert(in, out, node, false);
}
