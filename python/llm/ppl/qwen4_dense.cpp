#include "cv84x6_dense.h"

extern "C" bool local_gen_support_q4_dense(void *, int) { return false; }
extern "C" int backend_api_q4_dense_global(void *, int, tensor_spec_t *in,
                                           tensor_spec_t *out, void *node) {
  tpu_set_id_node(node);
  const int worker = tpu_workitem_index();
  cv84x6::for_tiles(worker, [&](int core) {
    cv84x6::dense_pf::dense<8192, 4096>(core, in, out);
  });
  tpu_get_id_node(node);
  cv84x6::record("q4_dense.used", worker);
  return 0;
}
