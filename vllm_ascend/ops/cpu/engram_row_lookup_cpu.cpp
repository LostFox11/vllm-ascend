// SPDX-License-Identifier: Apache-2.0
#include <algorithm>
#include <cstdint>
#include <cstring>

// Tables remain owned by PyTorch. Copy native BF16 bits without conversion.
extern "C" __attribute__((visibility("default"))) int hy4_engram_rows(
    const int32_t* hashes, const uint16_t* const* weights, const int64_t* metadata, uint16_t* output, int64_t layers,
    int64_t tokens, int64_t total_heads, int64_t local_heads, int64_t dim) {
  if (!hashes || !weights || !metadata || !output || layers != 4 || tokens < 0 || total_heads <= 0 ||
      local_heads <= 0 || dim <= 0)
    return -1;
  for (int64_t l = 0; l < layers; ++l) {
    const auto* m = metadata + l * 4;
    // head_start, head_end, vocab_start, vocab_end are shard-specific.
    if (!weights[l] || m[0] < 0 || m[1] > total_heads || m[1] - m[0] != local_heads || m[3] <= m[2]) return -2;
  }
  for (int64_t l = 0; l < layers; ++l) {
    const auto* m = metadata + l * 4;
    for (int64_t t = 0; t < tokens; ++t) {
      const auto* h = hashes + (l * tokens + t) * total_heads + m[0];
      auto* dst = output + (l * tokens + t) * local_heads * dim;
      for (int64_t j = 0; j < local_heads; ++j) {
        const int64_t index = std::clamp(int64_t(h[j]) - m[2], int64_t(0), m[3] - m[2] - 1);
        std::memcpy(dst + j * dim, weights[l] + index * dim, size_t(dim) * sizeof(uint16_t));
      }
    }
  }
  return 0;
}

// The pointer array stores the four INT8 tables followed by their FP32 scales.
// Match FlashEmbedding.forward's local clamp even for padding. Masking is
// deferred to the same graph consumer as in the per-layer implementation.
extern "C" __attribute__((visibility("default"))) int hy4_engram_rows_g16(
    const int32_t* hashes, const void* const* tables, const int64_t* metadata, float* output, int64_t layers,
    int64_t tokens, int64_t total_heads, int64_t local_heads, int64_t dim) {
  if (!hashes || !tables || !metadata || !output || layers != 4 || tokens < 0 || total_heads <= 0 || local_heads <= 0 ||
      dim != 96)
    return -1;
  for (int64_t l = 0; l < layers; ++l) {
    const auto* m = metadata + l * 4;
    if (!tables[l] || !tables[l + layers] || m[0] < 0 || m[1] > total_heads || m[1] - m[0] != local_heads ||
        m[3] <= m[2])
      return -2;
  }
  // Only parallelize independent layers. Each layer owns its output slice;
  // the inner dequantization and the order of rows are unchanged.
#ifdef _OPENMP
  #pragma omp parallel for schedule(static) num_threads(4) if (tokens >= 12)
#endif
  for (int64_t l = 0; l < layers; ++l) {
    auto* dst = output + l * tokens * local_heads * dim;
    const auto* m = metadata + l * 4;
    const auto* w = static_cast<const int8_t*>(tables[l]);
    const auto* scale = static_cast<const float*>(tables[l + layers]);
    const auto* ids = hashes + l * tokens * total_heads + m[0];
    const auto index = [&](int64_t i) {
      const auto pos = local_heads == total_heads ? i : (i / local_heads) * total_heads + i % local_heads;
      return std::clamp(int64_t(ids[pos]) - m[2], int64_t(0), m[3] - m[2] - 1);
    };
    for (int64_t i = 0; i < tokens * local_heads; ++i) {
      if (i + 16 < tokens * local_heads) {
        const auto next = index(i + 16);
        __builtin_prefetch(w + next * 96);
        __builtin_prefetch(w + next * 96 + 64);
        __builtin_prefetch(scale + next * 6);
      }
      const auto row = index(i);
      for (int g = 0; g < 6; ++g) {
        const auto factor = scale[row * 6 + g];
        for (int j = 0; j < 16; ++j) dst[g * 16 + j] = float(w[row * 96 + g * 16 + j]) * factor;
      }
      dst += 96;
    }
  }
  return 0;
}
