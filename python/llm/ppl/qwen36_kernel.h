// Host-side code generation for BM1684X2. These entry points run in tpuc-opt.
#pragma once

#include "tpu_kernel.h"
#include "tpu_mlir/Backend/BM168x/Param.h"
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>

namespace qwen36 {
constexpr int kBf16 = 8, kUint8 = 3, kInt32 = 6;

// Fail the build if the compiler changes the shape or storage type.
inline void check(const tensor_spec_t &t, int dtype,
                  std::initializer_list<int> dims) {
  if (t.dtype != dtype || t.dims != int(dims.size()) ||
      !std::equal(dims.begin(), dims.end(), t.shape)) {
    std::fprintf(stderr, "Unexpected Qwen3.6 layout, dtype=%d rank=%d\n",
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
} // namespace qwen36
