// SPDX-License-Identifier: Apache-2.0
#pragma once

namespace vllm_ascend {
inline at::Tensor npu_hy4_key_pool(
    const at::Tensor& hidden, const at::Tensor& wk, const at::Tensor& gate,
    const at::Tensor& ape) {
    TORCH_CHECK(hidden.dim() == 3 && hidden.size(2) == 128 && hidden.size(1) % 4 == 0,
                "HY4 KeyPool expects [B,S,128] with complete groups of four");
    auto output = at::empty({hidden.size(0), hidden.size(1) / 4, 128}, hidden.options());
    if (output.numel() == 0) return output;
    const c10::optional<at::Tensor> none = c10::nullopt;
    EXEC_NPU_CMD(aclnnHy4KeyPool, hidden, wk, gate, ape, none, none, none, none, none, none,
                 none, 4L, 1e-6, 1L, 0L, output);
    return output;
}

inline at::Tensor npu_hy4_pool_key_indexer_metadata(
    const at::Tensor& tail, int64_t rows, int64_t groups) {
    // Dense BSND, one request, 16 heads, pool ratio 4, topk 2048.
    // Both absent lengths alias tail, exactly as in the upstream ABI.
    constexpr int64_t lengthMask = 2L << 25;
    auto plan = at::empty({2176}, tail.options().dtype(at::kInt));
    EXEC_NPU_CMD(aclnnHy4PoolKeyIndexerMetadata, tail, tail, tail, rows, groups, lengthMask, plan);
    return plan;
}

inline std::tuple<at::Tensor, at::Tensor> npu_hy4_pool_key_indexer(
    const at::Tensor& query, const at::Tensor& key, const at::Tensor& weights,
    const at::Tensor& q_scale, const at::Tensor& k_scale, const at::Tensor& table,
    const at::Tensor& metadata, int64_t mode, int64_t topk) {
    TORCH_CHECK(query.dim() == 4, "HY4 PKI expects BSND query");
    auto indices = at::empty({query.size(0), query.size(1), topk}, query.options().dtype(at::kInt));
    auto status = at::empty({32, 16}, indices.options());
    EXEC_NPU_CMD(aclnnHy4PoolKeyIndexer, query, key, weights, q_scale, k_scale, table,
                 metadata, mode, topk, indices, status);
    return {indices, status};
}
} // namespace vllm_ascend
