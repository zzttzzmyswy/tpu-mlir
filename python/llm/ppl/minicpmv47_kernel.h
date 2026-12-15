// Host-side code generation for BM1684X2 (MiniCPM-V-4.7). Loaded only by tpuc-opt.
#pragma once

#include "tpu_kernel.h"
#include "tpu_mlir/Backend/BM168x/Param.h"
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>

namespace minicpmv47 {
constexpr int kBf16 = 8, kUint8 = 3, kInt32 = 6;

inline void check(const tensor_spec_t &t, int dtype,
                  std::initializer_list<int> dims) {
  if (t.dtype != dtype || t.dims != int(dims.size()) ||
      !std::equal(dims.begin(), dims.end(), t.shape)) {
    std::fprintf(stderr, "Unexpected MiniCPM-V-4.7 layout, dtype=%d rank=%d\n",
                 t.dtype, t.dims);
    std::abort();
  }
}

inline void record(const char *path, int core) {
  FILE *used = std::fopen(path, "ab");
  if (!used || std::fputc('0' + core, used) == EOF || std::fclose(used))
    std::abort();
}
} // namespace minicpmv47
