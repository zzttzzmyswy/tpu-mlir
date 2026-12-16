// Host-side code generation for BM1684X2. These entry points run in tpuc-opt.
#pragma once

#include "cv84x6_tiles.h"
#include "tpu_kernel.h"
#include "tpu_mlir/Backend/BM168x/Param.h"
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>

namespace cv84x6 {
constexpr int kBf16 = 8, kUint8 = 3, kInt32 = 6;

// Fail the build if the compiler changes the shape or storage type.
inline void check(const tensor_spec_t &t, int dtype,
                  std::initializer_list<int> dims) {
  if (t.dtype != dtype || t.dims != int(dims.size()) ||
      !std::equal(dims.begin(), dims.end(), t.shape)) {
    std::fprintf(stderr, "Unexpected CV84X6 layout, dtype=%d rank=%d\n",
                 t.dtype, t.dims);
    std::abort();
  }
}

// Detect missing or shadowed plugins. Each stage compiles in its own directory.
inline void record(const char *path, int core) {
  FILE *used = std::fopen(path, "ab");
  if (!used || std::fputc('0' + core, used) == EOF || std::fclose(used))
    std::abort();
}
} // namespace cv84x6

// The two C symbols and tensor order are imposed by the private backend ABI.
// Only global codegen is supported. Model adapters choose the tile geometry.
#define CV84X6_GLOBAL(NAME)                                                    \
  extern "C" bool local_gen_support_##NAME(void *, int) { return false; }      \
  extern "C" int backend_api_##NAME##_global(void *, int, tensor_spec_t *in,   \
                                             tensor_spec_t *out, void *node)
