#include "cv84x6_lm.h"

extern "C" bool local_gen_support_q35_lm_chunk(void *, int) { return false; }

extern "C" int backend_api_q35_lm_chunk_global(void *, int, tensor_spec_t *in,
                                               tensor_spec_t *out, void *node) {
  tpu_set_id_node(node);
  int core = tpu_workitem_index();
  if (in[0].shape[1] == 2560)
    cv84x6::project_lm<2560, 368>(core, in[0].shape[0], in, out);
  else
    cv84x6::project_lm<4096, 224>(core, in[0].shape[0], in, out);
  tpu_get_id_node(node);
  cv84x6::record("q35_lm_chunk.used", core);
  return 0;
}
