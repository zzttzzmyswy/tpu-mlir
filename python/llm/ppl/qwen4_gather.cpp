#include "cv84x6_tiles.h"
// CV84X6 host codegen. One index selects a complete four-token BF16
// group. The archive grows independently for each session.
#include "tpu_kernel.h"
#include "tpu_mlir/Backend/BM168x/Param.h"
#include <cstdio>
#include <cstdlib>

extern "C" bool local_gen_support_q4_gather(void *, int) { return false; }

extern "C" int backend_api_q4_gather_global(void *, int, tensor_spec_t *in,
                                            tensor_spec_t *out, void *node) {
  tpu_set_id_node(node);
  const int worker = tpu_workitem_index();
  cv84x6::for_tiles(worker, [&](int core) {
    const int groups = in[0].shape[0];
    const int count = in[2].shape[0];
    constexpr int width = 2048, bytes = 2 * width;
    if (core < 0 || core > 3 || in[2].dtype != 6 || in[2].dims != 1 ||
        count < 4 || count > 576 || groups < count || groups > 32768)
      std::abort();
    // The final group can occur twice. Preserve every index including
    // duplicates and the non-divisible 513th group.
    const int first = count * core / 4;
    const int n = count * (core + 1) / 4 - first;
    const dim4 shape = {1, 1, n, width};
    const dim4 param_stride = {groups * width, groups * width, width, 1};
    const dim4 out_stride = {n * width, n * width, width, 1};
    const dim4 idx_stride = {n, n, 1, 1};
    scalar_t zero{};
    for (int i = 0; i < 2; ++i) {
      auto check = [&](const tensor_spec_t &t, int rows) {
        if (t.dims != 2 || t.shape[0] != rows || t.shape[1] != width ||
            t.dtype != 8)
          std::abort();
      };
      check(in[i], groups);
      const auto &dst = out[i];
      if (dst.dims == 4) {
        // Sparse decode. The final 252 positions are masked, but attention
        // still reads them. Clear them even if scratch contained NaNs.
        if (count != 513 || dst.dtype != 8 || dst.shape[0] != 1 ||
            dst.shape[1] != 2304 || dst.shape[2] != 2 || dst.shape[3] != 256)
          std::abort();
        constexpr int pad = 2304 / 4 - 513;
        const int from = pad * core / 4;
        const dim4 extra = {1, 1, pad * (core + 1) / 4 - from, width};
        tpu_gdma_set_C_system(dst.addr + (count + from) * bytes, zero, &extra,
                              nullptr, DT_BFP16);
      } else {
        check(dst, count);
      }
      tpu_gdma_h_gather_S2S(out[i].addr + first * bytes, in[i].addr,
                            in[2].addr + first * 4, false, zero, &shape, groups,
                            &out_stride, &param_stride, &idx_stride, DT_BFP16);
    }
  });
  tpu_get_id_node(node);
  auto *used = std::fopen("q4_gather.used", "ab");
  if (!used || std::fputc('0' + worker, used) == EOF || std::fclose(used))
    std::abort();
  return 0;
}
