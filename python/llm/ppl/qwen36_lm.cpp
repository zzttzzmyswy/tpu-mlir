#include "cv84x6_lm.h"

extern "C" bool local_gen_support_lm_chunk(void *, int) { return false; }

extern "C" int backend_api_lm_chunk_global(void *, int, tensor_spec_t *in,
                                           tensor_spec_t *out, void *node) {
  tpu_set_id_node(node);
  int core = tpu_workitem_index();
  cv84x6::project_lm<2048, 480>(core, in[0].shape[0], in, out);
  tpu_get_id_node(node);
  cv84x6::record("lm_chunk.used", core);
  return 0;
}
