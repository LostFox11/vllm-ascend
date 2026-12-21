// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "../common/hy4_pool_key_indexer_plan.h"

namespace vllm_ascend {
inline at::Tensor npu_hy4_key_pool(
    const at::Tensor& hidden, const at::Tensor& wk, const at::Tensor& gate,
    const at::Tensor& ape, const c10::optional<at::Tensor>& gamma, double eps) {
    TORCH_CHECK(hidden.dim() == 3 && hidden.size(2) == 128 && hidden.size(1) % 4 == 0,
                "HY4 KeyPool expects [B,S,128] with complete groups of four");
    auto options = gamma.has_value() ? hidden.options().dtype(at::kBFloat16) : hidden.options();
    auto output = at::empty({hidden.size(0), hidden.size(1) / 4, 128}, options);
    if (output.numel() == 0) return output;
    const c10::optional<at::Tensor> none = c10::nullopt;
    const int64_t ratio = 4, rotaryMode = 1, cacheStride = 0;
    EXEC_NPU_CMD(aclnnHy4KeyPool, hidden, wk, gate, ape, none, none, none, none, none, none,
                 gamma, ratio, eps, rotaryMode, cacheStride, output);
    return output;
}

inline at::Tensor npu_hy4_pool_key_indexer_metadata(
    const at::Tensor& tail, int64_t rows, int64_t groups, const c10::optional<at::Tensor>& lengths) {
    namespace wire = pki_plan;
    // BSND with 16 heads. Absent length vectors alias tail per the PKI ABI.
    int64_t lengthMask = 2L << wire::HeadShift;
    if (lengths.has_value()) {
        lengthMask |= wire::HasK;
        if ((tail.numel() != wire::DecodeBatch && tail.numel() != wire::LargeBatch) || rows != wire::DecodeRows) {
            lengthMask |= wire::General | wire::Paged | (wire::PoolTokens << wire::PoolShift) |
                          (wire::Slots << wire::SlotShift);
        }
    }
    auto plan = at::empty({wire::PlanWords}, tail.options().dtype(at::kInt));
    auto used = lengths.value_or(tail);
    EXEC_NPU_CMD(aclnnHy4PoolKeyIndexerMetadata, tail, used, tail, rows, groups, lengthMask, plan);
    return plan;
}

inline at::Tensor npu_hy4_pool_key_indexer_out(
    const at::Tensor& query, const at::Tensor& key, const at::Tensor& weights,
    const at::Tensor& q_scale, const at::Tensor& k_scale, const at::Tensor& table,
    const at::Tensor& metadata, int64_t mode, int64_t topk, at::Tensor indices) {
    TORCH_CHECK(query.dim() == 4 && indices.dim() == 3 && indices.size(0) == query.size(0) &&
                indices.size(1) == query.size(1) && indices.size(2) == topk && indices.is_contiguous() &&
                indices.device() == query.device() && indices.scalar_type() == at::kInt,
                "HY4 PKI requires a contiguous INT32 [batch, queries, topk] output on the query device");
    auto status = at::empty({32, 16}, indices.options());
    EXEC_NPU_CMD(aclnnHy4PoolKeyIndexer, query, key, weights, q_scale, k_scale, table,
                 metadata, mode, topk, indices, status);
    return status;
}

inline std::tuple<at::Tensor, at::Tensor> npu_hy4_pool_key_indexer(
    const at::Tensor& query, const at::Tensor& key, const at::Tensor& weights,
    const at::Tensor& q_scale, const at::Tensor& k_scale, const at::Tensor& table,
    const at::Tensor& metadata, int64_t mode, int64_t topk) {
    TORCH_CHECK(query.dim() == 4, "HY4 PKI expects BSND query");
    auto indices = at::empty({query.size(0), query.size(1), topk}, query.options().dtype(at::kInt));
    auto status = npu_hy4_pool_key_indexer_out(query, key, weights, q_scale, k_scale, table, metadata, mode, topk, indices);
    return {indices, status};
}
} // namespace vllm_ascend
