// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// Licensed under CANN Open Software License Agreement Version 2.0.
#pragma once
#include "../../common/hy4_pool_key_indexer_plan.h"

#include <stdint.h>

// Shared by the metadata producer, compute kernel and host protocol tests.
#ifdef PKI_HOST_TEST
#define PKI_INLINE inline
#else
#define PKI_INLINE __aicore__ inline
#endif

namespace pki {
constexpr uint32_t kVersion = 4;
constexpr uint32_t kRows = 16;
constexpr uint32_t kPools = 256;
constexpr uint32_t kCandidates = 512;
constexpr uint32_t kPairBytes = 8;
constexpr uint32_t kMaxCores = 64;
constexpr uint32_t kNoMerge = UINT32_MAX;

struct Header {
    uint32_t version, status, cores, batches;
    uint32_t tasks, merges, maxTasks, maxMerges;
    uint64_t partialBytes, totalRows;
    uint32_t qTile, kTile, reserved[2];
};

struct Batch {
    uint64_t qOffset, poolOffset;
    uint32_t rows, pools, start, splits;
};

struct Task {
    uint32_t batch, qBegin, rows, kBegin;
    uint32_t kEnd, split, merge, reserved;
};

struct Merge {
    uint64_t partialOffset, outputRow;
    uint32_t splits, rows, batch, reserved;
};

static_assert(sizeof(Header) == 64 && sizeof(Batch) == 32 && sizeof(Task) == 32 && sizeof(Merge) == 32, "PKI plan ABI");

enum Status : uint32_t { Ready, BadConfig, BadLength, CapacityExceeded, Building };

PKI_INLINE uint32_t CeilDiv(uint32_t x, uint32_t y)
{
    return x / y + (x % y != 0);
}
PKI_INLINE uint32_t Min(uint32_t a, uint32_t b)
{
    return a < b ? a : b;
}
PKI_INLINE uint32_t History(uint32_t position)
{
    return position >> 2;
}
PKI_INLINE uint32_t CurrentCount(uint32_t position)
{
    return (position & 3U) + 1;
}
PKI_INLINE uint32_t CurrentOffset(uint32_t position)
{
    return 4 * Min(History(position), 511);
}

// Inputs are normalized lengths, never cumulative endpoints or physical PA capacity.
// The caller supplies physical row offsets (packed, padded or paged).
PKI_INLINE bool Normalize(Batch& b, int64_t rows, int64_t pools, int64_t tail, uint64_t qOffset, uint64_t poolOffset)
{
    if (rows < 0 || pools < 0 || pools > INT32_MAX / 4 || tail < 0 || tail > 3 || rows > 4 * pools + tail) {
        return false;
    }
    b = {qOffset,
         poolOffset,
         static_cast<uint32_t>(rows),
         static_cast<uint32_t>(pools),
         static_cast<uint32_t>(4 * pools + tail - rows),
         1};
    return true;
}

// Only small batches split. Keep at least minTiles K tiles per shard; zero
// history still needs one task to emit the current prefix without touching K.
PKI_INLINE uint32_t SplitCount(uint32_t tiles, uint32_t budget, uint32_t minTiles)
{
    uint32_t splits = 1;
    while (splits < 8 && splits * 2 <= budget && splits * 2 <= tiles / minTiles) {
        splits *= 2;
    }
    return splits;
}

// Template address-space pointers keep the same code executable on CPU and AIV.
template <class HeaderPtr, class BatchPtr, class OffsetPtr, class TaskPtr, class MergePtr>
PKI_INLINE void Schedule(HeaderPtr h, BatchPtr batches, OffsetPtr offsets, TaskPtr tasks, MergePtr merges,
                         uint32_t minTiles)
{
    const uint32_t cores = h->cores;
    if (!cores || cores > kMaxCores || !minTiles || !h->batches) {
        h->status = BadConfig;
        return;
    }
    const uint32_t tile = h->qTile ? h->qTile : kRows;
    uint64_t tiles = 0;
    for (uint32_t i = 0; i < h->batches; ++i) {
        tiles += CeilDiv(batches[i].rows, tile);
    }
    const uint32_t budget = tiles && tiles < cores ? cores / static_cast<uint32_t>(tiles) : 1;
    uint64_t count = 0;
    uint32_t groups = 0;
    for (uint32_t i = 0; i < h->batches; ++i) {
        const uint32_t rows = batches[i].rows;
        uint32_t splits = 1;
        if (rows && rows <= tile && budget > 1) {
            const uint32_t end = History(batches[i].start + rows - 1);
            splits = SplitCount(CeilDiv(end, kPools), budget, minTiles);
        }
        batches[i].splits = splits;
        count += static_cast<uint64_t>(CeilDiv(rows, tile)) * splits;
        groups += splits > 1;
    }
    if (count > h->maxTasks || groups > h->maxMerges) {
        h->status = CapacityExceeded;
        return;
    }
    // Store round-robin issue order in contiguous per-core ranges. Each
    // compute group reads only its own [offsets[c], offsets[c+1]).
    const uint32_t n = static_cast<uint32_t>(count);
    for (uint32_t c = 0; c <= cores; ++c) {
        offsets[c] = (n / cores) * c + Min(c, n % cores);
    }
    uint32_t issued = 0, group = 0;
    uint64_t bytes = 0;
    for (uint32_t i = 0; i < h->batches; ++i) {
        const uint32_t splits = batches[i].splits;
        for (uint32_t q = 0; q < batches[i].rows; q += tile) {
            const uint32_t rows = Min(tile, batches[i].rows - q);
            const uint32_t end = History(batches[i].start + q + rows - 1);
            const uint32_t units = CeilDiv(end, kPools);
            if (splits > 1) {
                merges[group].partialOffset = bytes;
                merges[group].outputRow = batches[i].qOffset + q;
                merges[group].splits = splits;
                merges[group].rows = rows;
                merges[group].batch = i;
                merges[group].reserved = 0;
                bytes += static_cast<uint64_t>(rows) * splits * kCandidates * kPairBytes;
            }
            for (uint32_t j = 0; j < splits; ++j, ++issued) {
                const uint32_t slot = offsets[issued % cores] + issued / cores;
                tasks[slot].batch = i;
                tasks[slot].qBegin = q;
                tasks[slot].rows = rows;
                tasks[slot].kBegin = (units * j / splits) * kPools;
                tasks[slot].kEnd = Min(end, (units * (j + 1) / splits) * kPools);
                tasks[slot].split = j;
                tasks[slot].merge = splits > 1 ? group : kNoMerge;
                uint32_t policy = 0;
                if (h->batches == 1 && tile == pki_plan::PrefillTile && splits == 1 && rows == tile) {
                    for (uint32_t half = 0; half < 2; ++half) {
                        const uint32_t history = end - (1 - half) * (pki_plan::LaunchRows / pki_plan::PoolTokens);
                        const uint32_t kind =
                            history <= pki_plan::MaxPrefillPools
                                ? pki_plan::Compact
                                : (history <= pki_plan::LongWindow ? pki_plan::Wide : pki_plan::Streaming);
                        policy |= kind << (half * pki_plan::StrategyBits);
                    }
                }
                tasks[slot].reserved = policy;
            }
            group += splits > 1;
        }
    }
    h->tasks = n;
    h->merges = groups;
    h->partialBytes = bytes;
    h->status = Ready;
}
}  // namespace pki
#undef PKI_INLINE
