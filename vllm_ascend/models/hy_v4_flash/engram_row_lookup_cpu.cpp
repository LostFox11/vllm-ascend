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

// Expand group-16 INT8 rows directly into the FP32 graph staging buffer.
extern "C" __attribute__((visibility("default"))) int hy4_engram_int8_rows(
    const int32_t* hashes, const int8_t* const* weights, const int64_t* metadata, float* output, int64_t layers,
    int64_t tokens, int64_t total_heads, int64_t local_heads, int64_t dim, const float* const* scales) {
  if (!hashes || !weights || !metadata || !scales || !output || layers != 4 || tokens < 0 ||
      total_heads <= 0 || local_heads <= 0 || dim <= 0 || dim % 16 != 0) return -1;
  for (int64_t layer = 0; layer < layers; ++layer) {
    const auto* m = metadata + layer * 4;
    if (!weights[layer] || !scales[layer] || m[0] < 0 || m[1] > total_heads ||
        m[1] - m[0] != local_heads || m[3] <= m[2]) return -2;
  }
  // Small decode batches do not amortize dispatch to a second CPU thread.
#ifdef _OPENMP
#pragma omp parallel for if(tokens >= 48) num_threads(2) schedule(static)
#endif
  for (int64_t layer = 0; layer < layers; ++layer) {
    const auto* m = metadata + layer * 4;
    for (int64_t token = 0; token < tokens; ++token) {
      const auto* ids = hashes + (layer * tokens + token) * total_heads + m[0];
      auto* dst = output + (layer * tokens + token) * local_heads * dim;
      for (int64_t head = 0; head < local_heads; ++head) {
        const int64_t row = std::clamp(int64_t(ids[head]) - m[2], int64_t(0), m[3] - m[2] - 1);
        const auto* codes = weights[layer] + row * dim;
        const auto* factors = scales[layer] + row * (dim / 16);
        for (int64_t group = 0; group < dim / 16; ++group)
          for (int lane = 0; lane < 16; ++lane)
            dst[head * dim + group * 16 + lane] = float(codes[group * 16 + lane]) * factors[group];
      }
    }
  }
  return 0;
}
