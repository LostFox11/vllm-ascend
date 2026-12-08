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

// Uses the same shard clamp and FP32 INT8 dequantization as FlashEmbedding.forward.
extern "C" __attribute__((visibility("default"))) int hy4_engram_int8_rows(
    const int32_t* hashes, const int8_t* const* weights, const float* const* scales, const int64_t* metadata,
    float* output, int64_t layers, int64_t tokens, int64_t total_heads, int64_t local_heads, int64_t dim,
    int64_t group_size) {
  if (!hashes || !weights || !scales || !metadata || !output || layers != 4 || tokens < 0 || total_heads <= 0 ||
      local_heads <= 0 || dim <= 0 || group_size <= 0 || dim % group_size)
    return -1;
  const int64_t groups = dim / group_size;
  for (int64_t layer = 0; layer < layers; ++layer) {
    const auto* shard = metadata + layer * 4;
    if (!weights[layer] || !scales[layer] || shard[0] < 0 || shard[1] > total_heads ||
        shard[1] - shard[0] != local_heads || shard[3] <= shard[2])
      return -2;
  }
  for (int64_t layer = 0; layer < layers; ++layer) {
    const auto* shard = metadata + layer * 4;
    for (int64_t token = 0; token < tokens; ++token) {
      const auto* hash = hashes + (layer * tokens + token) * total_heads + shard[0];
      for (int64_t head = 0; head < local_heads; ++head) {
        const int64_t index = std::clamp(int64_t(hash[head]) - shard[2], int64_t(0), shard[3] - shard[2] - 1);
        const auto* codes = weights[layer] + index * dim;
        const auto* group_scales = scales[layer] + index * groups;
        auto* dst = output + ((layer * tokens + token) * local_heads + head) * dim;
        for (int64_t group = 0; group < groups; ++group) {
          const float scale = group_scales[group];
          for (int64_t column = group * group_size; column < (group + 1) * group_size; ++column)
            dst[column] = static_cast<float>(codes[column]) * scale;
        }
      }
    }
  }
  return 0;
}
