#include "cv84x6_tiles.h"
// BM1684X2 host codegen. One packed input + up to 24 independent IO tags.
// Scatter only the *current* K, V and mixed rows. Never repack history or
// touch a neighbouring token. No arithmetic, dtype conversion or rounding.
#include "tpu_kernel.h"
#include "tpu_mlir/Backend/BM168x/Param.h"
#include <cstdio>
#include <cstdlib>

extern "C" bool local_gen_support_q4_scatter(void *, int) { return false; }

extern "C" int backend_api_q4_scatter_global(void *, int, tensor_spec_t *in,
                                             tensor_spec_t *out, void *node) {
  tpu_set_id_node(node);
  const int worker = tpu_workitem_index();
  cv84x6::for_tiles(worker, [&](int core) {
    const int batch = in[0].shape[0];
    constexpr int bf16 = 8;
    if (core < 0 || core > 3 || batch < 5 || batch > 8 || in[0].dtype != bf16 ||
        in[0].dims != 2 || in[0].shape[1] != 3072)
      std::abort();

    // K[B,512] || V[B,512] || mixed[B,2048]. Each core owns a disjoint
    // quarter of each destination, even when B is not divisible by four.
    uint64_t src = in[0].addr;
    for (int i = 0; i < 3 * batch; ++i) {
      const int n = i < 2 * batch ? 512 : 2048;
      if (out[i].dtype != bf16 || out[i].dims != 2 || out[i].shape[0] != 1 ||
          out[i].shape[1] != n)
        std::abort();
      const dim4 shape = {1, 1, 1, n / 4};
      const int offset = core * n / 4 * 2;
      tpu_gdma_cpy_S2S(out[i].addr + offset, src + offset, &shape, nullptr,
                       nullptr, DT_BFP16);
      src += n * 2;
    }
  });
  tpu_get_id_node(node);
  auto *used = std::fopen("q4_scatter.used", "ab");
  if (!used || std::fputc('0' + worker, used) == EOF || std::fclose(used))
    std::abort();
  return 0;
}
