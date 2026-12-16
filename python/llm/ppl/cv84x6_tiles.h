// Host-side code generation. The kernel is compiled once per logical target.
// The four tiles are part of the tensor format (head groups, KV buffers,
// expert stripes), not a requirement for four physical cores. Running more
// tiles sequentially reuses the same local memory and preserves reductions.
#pragma once
#include <cstdlib>

namespace cv84x6 {
constexpr int kCores = CV84X6_NUM_CORES;
static_assert(kCores == 1 || kCores == 2 || kCores == 4);

template <class Emit>
inline void for_tiles(int worker, Emit emit) {
  if (worker < 0 || worker >= kCores)
    std::abort();
  constexpr int kTiles = 4;
  for (int tile = worker; tile < kTiles; tile += kCores)
    emit(tile);
}

// These kernels use get_core_index() inside a pipelined K reduction.
// PPL 1.30.2 cannot pipeline it inside an outer loop with a dynamic start.
// Issue disjoint groups at code generation, leaving the inner loop intact.
template <class Emit>
inline int emit_tile_groups(Emit emit) {
  for (int base = 0; base < 4; base += kCores) {
    int status = emit(base);
    if (status) return status;
  }
  return 0;
}
} // namespace cv84x6
