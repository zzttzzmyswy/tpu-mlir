// Each of the four independent K/V tensors holds complete 4 MiB pages.
// Dense pages use [2048,1024]. Split-K pairs even and odd rows to get
// the same logical heads from [4096,512]. Load an entire page before
// writing it in place. No other tile may read or write that tensor.
#include "cv84x6_kernel.h"

namespace {
template <int Rows, int Limit>
int convert(tensor_spec_t *in, tensor_spec_t *out, void *node, bool pack,
            const char *marker) {
  constexpr int Width = 2048 * 1024 / Rows;
  tpu_set_id_node(node);
  const int worker = tpu_workitem_index();
  cv84x6::for_tiles(worker, [&](int core) {
    const int count = in[core].shape[0];
    if (count <= 0 || count > Limit || (count & (count - 1)))
      std::abort();
    cv84x6::check(in[core], cv84x6::kBf16, {count, Rows, Width});
    cv84x6::check(out[core], cv84x6::kBf16, {count, Rows, Width});
    // Canonical [2048, 4, 256] <-> Head-contiguous [4, 2048, 256].
    // Both formats occupy exactly 4 MiB per page (= 256 KiB/lane across 16 lanes).
    constexpr int bytes = 2048 * 1024 * 2;
    const dim4 rows = {1, 2048, 1, 1024}, heads = {4, 2048, 1, 256};
    const dim4 stride = {256, 1024, 256, 1};
    for (int i = 0; i < count; ++i) {
      const uint64_t src = in[core].addr + uint64_t(i) * bytes;
      const uint64_t dst = out[core].addr + uint64_t(i) * bytes;
      if (pack) {
        tpu_gdma_cpy_S2L(0, src, &rows, nullptr, nullptr, DT_BFP16);
        tpu_gdma_cpy_L2S(dst, 0, &heads, nullptr, &stride, DT_BFP16);
      } else {
        tpu_gdma_cpy_S2L(0, src, &heads, &stride, nullptr, DT_BFP16);
        tpu_gdma_cpy_L2S(dst, 0, &rows, nullptr, nullptr, DT_BFP16);
      }
    }
  });
  tpu_get_id_node(node);
  cv84x6::record(marker, worker);
  return 0;
}
} // namespace


CV84X6_GLOBAL(q35_kv_pack) {
  return convert<2048, 32>(in, out, node, true, "q35_kv_pack.used");
}

CV84X6_GLOBAL(q35_kv_unpack) {
  return convert<2048, 32>(in, out, node, false, "q35_kv_unpack.used");
}

CV84X6_GLOBAL(q38_kv_pack) {
  return convert<2048, 16>(in, out, node, true, "q38_kv_pack.used");
}

CV84X6_GLOBAL(q38_kv_unpack) {
  return convert<2048, 16>(in, out, node, false, "q38_kv_unpack.used");
}

CV84X6_GLOBAL(kv_pack) {
  return convert<4096, 16>(in, out, node, true, "kv_pack.used");
}

CV84X6_GLOBAL(kv_unpack) {
  return convert<4096, 16>(in, out, node, false, "kv_unpack.used");
}
