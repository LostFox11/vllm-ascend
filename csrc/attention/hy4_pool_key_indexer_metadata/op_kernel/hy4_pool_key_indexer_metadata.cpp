// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// Licensed under CANN Open Software License Agreement Version 2.0.
#include "kernel_operator.h"
#include "../../common/hy4_pool_key_indexer_plan.h"
namespace wire = pki_plan;
#include "pool_key_indexer_metadata_scheduler.h"

#include "pool_key_indexer_metadata_tiling.h"
#if __CCE_AICORE__ != 310
#error "A5 required"
#endif
__aicore__ inline int64_t ReadLength(GM_ADDR x, uint32_t i, uint32_t wide)
{
    return wide ? reinterpret_cast<__gm__ int64_t*>(x)[i] : reinterpret_cast<__gm__ int32_t*>(x)[i];
}
// The last 96 words fit even after 256 batch records. PA also needs this
// fallback schedule: page size is known only to the consumer.
__aicore__ inline void RowPlan(__gm__ uint32_t* words, uint32_t total, uint32_t group, bool general)
{
    bool sync = false;
    uint32_t b = 0;
    for (uint32_t core = 0; core < wire::CoreGroups; ++core) {
        auto job = words + wire::JobBase + wire::JobWords * core;
        uint32_t row = core * group, part = 0, merge = 0;
        if (general && total && total <= wire::CoreGroups / 2) {
            row = core % total;
            part = core / total;
            if (!row) b = 0;
            bool packed = words[wire::Flags] & wire::Packed;
            const auto batchCount = words[wire::Batches];
            auto records = words + wire::HeaderWords;
            if (packed) {
                while (b + 1 < batchCount && row >= records[(b + 1) * wire::BatchWords + wire::QueryBase]) ++b;
            } else {
                b = row / (total / batchCount);
            }
            auto doc = records + wire::BatchWords * b;
            uint32_t localRow = row - (packed ? doc[wire::QueryBase] : b * (total / batchCount));
            uint32_t parts = localRow < doc[wire::Rows] ? doc[wire::Parts] : 1;
            if (part >= parts) row = total;
            if (!part && parts > 1) merge = parts;
            sync |= merge != 0;
        }
        job[wire::FirstRow] = row;
        job[wire::Part] = part;
        job[wire::MergeCount] = merge;
    }
    words[wire::RowAdvance] = wire::CoreGroups * group;
    words[wire::NeedsMerge] = sync;
}

// Packed plan (int32 offsets): header 0, batches 16, core prefixes 80, tasks 128.
extern "C" __global__ __aicore__ void hy4_pool_key_indexer_metadata(GM_ADDR sequsedQ, GM_ADDR sequsedK,
                                                                   GM_ADDR poolTailK, GM_ADDR plan, GM_ADDR workspace,
                                                                   GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(PkiMetaData);
    GET_TILING_DATA_WITH_STRUCT(PkiMetaData, t, tiling);
    auto words = reinterpret_cast<__gm__ uint32_t*>(plan);
    auto header = words, batches = words + wire::HeaderWords, offsets = words + wire::PrefixBase,
         tasks = words + wire::TaskBase;
    constexpr uint32_t maxTasks = wire::MaxTasks, maxMerges = 0, minTiles = UINT32_MAX;
    uint32_t batchCount = t.batches, cores = t.cores;
    if (AscendC::GetBlockIdx() != 0) {
        return;
    }
    uint32_t flags = t.mask & wire::FlagMask;
    if (!(flags & wire::General)) {
        // A model-shaped allocation can still have shorter active sequences.
        for (uint32_t i = 0; i < batchCount; ++i) {
            const auto activeRows = (flags & wire::HasQ) ? ReadLength(sequsedQ, i, t.wide & 1) : t.rows;
            const auto pools = (flags & wire::HasK) ? ReadLength(sequsedK, i, t.wide & 2) : t.capacity;
            // Very short histories can have zero visible pools; the general
            // writer handles them without issuing a Cube handoff.
            if ((batchCount != 1 && activeRows != wire::DecodeRows) ||
                (batchCount == 1 &&
                 (activeRows < wire::LaunchRows || activeRows > t.rows || pools <= activeRows / wire::PoolTokens))) {
                flags |= wire::General | (batchCount != 1 ? wire::Paged : 0) | (wire::PoolTokens << wire::PoolShift) |
                         (wire::Slots << wire::SlotShift);
                break;
            }
        }
    }
    AscendC::LocalTensor<int32_t> zeros(AscendC::TPosition::VECCALC, 0, wire::PlanWords);
    AscendC::GlobalTensor<int32_t> output;
    output.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(plan));
    AscendC::Duplicate(zeros, int32_t(0), wire::PlanWords);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
    AscendC::DataCopy(output, zeros, wire::PlanWords);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
    // Zero denotes an unspecified capacity; an explicit zero-pool limit encodes as one.
    const uint32_t encodedLimit = (t.mask & wire::UnknownPools) ? 0 : t.capacity + 1;
    if (flags & wire::General) {
        words[wire::Version] = wire::GeneralVersion;
        words[wire::Status] = pki::BadLength;
        words[wire::Flags] = flags;
        words[wire::Batches] = batchCount;
        words[wire::Heads] = 4U << ((t.mask >> wire::HeadShift) & wire::HeadMask);
        words[wire::RowLimit] = (t.mask & wire::UnknownRows) ? 0 : t.rows;
        words[wire::PoolLimitPlusOne] = encodedLimit;
        uint32_t poolTokens = (flags >> wire::PoolShift) & wire::PoolMask;
        int64_t qBase = 0, kBase = 0;
        bool cuQ = flags & wire::Packed, cuK = cuQ && !(flags & wire::Paged);
        if ((cuQ && ReadLength(sequsedQ, 0, t.wide & 1)) || (cuK && ReadLength(sequsedK, 0, t.wide & 2))) return;
        for (uint32_t i = 0; i < batchCount; ++i) {
            int64_t rows = (flags & wire::HasQ) ? ReadLength(sequsedQ, i + cuQ, t.wide & 1) : t.rows;
            int64_t pools = (flags & wire::HasK) ? ReadLength(sequsedK, i + cuK, t.wide & 2) : t.capacity;
            int64_t tailTokens = ReadLength(poolTailK, i, t.wide & 4);
            if (rows < 0 || pools < 0 || tailTokens < 0 || tailTokens >= poolTokens) return;
            if (cuQ) rows -= qBase;
            if (cuK) pools -= kBase;
            if (rows < 0 || (!rows && !cuQ) || rows > t.rows || pools < 0 || pools > t.capacity ||
                rows > pools * poolTokens + tailTokens)
                return;
            auto dst = batches + wire::BatchWords * i;
            dst[wire::QueryBase] = qBase;
            dst[wire::KeyBase] = kBase;
            dst[wire::Rows] = rows;
            dst[wire::Pools] = pools;
            dst[wire::StartToken] = pools * poolTokens + tailTokens - rows;
            // Require even the shortest active history to fill the last list.
            constexpr uint32_t listAlignment = 32 / sizeof(uint16_t), minSplitPools = 8192, maxParts = 8;
            uint32_t slots = flags >> wire::SlotShift;
            uint32_t stride = (slots - 1 + listAlignment - 1) & ~(listAlignment - 1);
            uint32_t parts = 1;
            while (parts < maxParts && 2 * parts * stride <= slots * poolTokens && pools >= parts * minSplitPools &&
                   2 * parts * batchCount * t.rows <= wire::CoreGroups &&
                   dst[wire::StartToken] / poolTokens >
                       (2 * parts - 1) * (pools / (2 * parts * wire::ShardAlignment)) * wire::ShardAlignment + slots -
                           1)
                parts *= 2;
            dst[wire::Parts] = parts;
            dst[wire::ListStride] = stride;
            dst[wire::ShardPools] = ((pools / parts) / wire::ShardAlignment) * wire::ShardAlignment;
            qBase += rows;
            kBase += pools;
        }
        words[wire::TotalRows] = qBase;
        words[wire::TotalPools] = kBase;
        uint32_t total = cuQ ? qBase : batchCount * t.rows;
        // Unknown BSND stride: issue cyclic physical rows, never split or pair.
        bool pair = words[wire::Heads] <= wire::MaxPairHeads && !(flags & (wire::HasQ | wire::Packed | wire::Paged)) &&
                    !(t.rows & 1) && total >= 2 * wire::CoreGroups;
        RowPlan(words, total, pair ? 2 : 1, true);
        words[wire::Status] = pki::Ready;
        return;
    }
    auto h = reinterpret_cast<__gm__ pki::Header*>(header);
    auto b = reinterpret_cast<__gm__ pki::Batch*>(batches);
    static_assert(
        pki::kVersion == wire::FastVersion && pki::kRows == wire::PrefillTile && pki::kPools == wire::TilePools,
        "scheduler ABI");
    h->version = wire::FastVersion;
    h->status = pki::Building;
    h->cores = cores;
    h->batches = batchCount;
    h->maxTasks = maxTasks;
    h->maxMerges = maxMerges;
    h->qTile = batchCount == 1 ? pki::kRows : wire::DecodeTile;
    h->kTile = pki::kPools;
    h->tasks = 0;
    h->merges = 0;
    h->partialBytes = 0;
    uint64_t total = 0;
    uint32_t longest = 0;
    for (uint32_t i = 0; i < batchCount; ++i) {
        int64_t rows = (t.mask & wire::HasQ) ? ReadLength(sequsedQ, i, t.wide & 1) : t.rows;
        int64_t pools = (t.mask & wire::HasK) ? ReadLength(sequsedK, i, t.wide & 2) : t.capacity;
        int64_t tail = ReadLength(poolTailK, i, t.wide & 4);
        pki::Batch entry;
        if (rows > t.rows || (batchCount != 1 && rows != wire::DecodeRows) || pools > t.capacity ||
            !pki::Normalize(entry, rows, pools, tail, i * wire::DecodeRows, 0)) {
            h->status = pki::BadLength;
            return;
        }
        b[i].qOffset = entry.qOffset;
        b[i].poolOffset = entry.poolOffset;
        b[i].rows = entry.rows;
        b[i].pools = entry.pools;
        b[i].start = entry.start;
        if (entry.pools > longest) longest = entry.pools;
        total += entry.rows;
    }
    h->totalRows = total;
    if (batchCount == 1) {
        words[wire::PrefillCapacity] = encodedLimit;
        words[wire::PrefillTag] = wire::DynamicTag;
        b[0].splits = 1;
        words[wire::PrefillRowLimit] = (t.mask & wire::UnknownRows) ? 0 : t.rows;
        // Pack up to four launches per record. Distribute launches, not
        // records, so an odd number of tiles does not idle a full core wave.
        const uint32_t groups = total / wire::LaunchRows;
        const uint32_t spare = groups % wire::CoreGroups;
        // Split the shortest histories only when every shard can supply a full list.
        const uint32_t parts = spare ? pki::Min(wire::MaxWaveParts, wire::CoreGroups / spare) : 1;
        const bool split = groups >= wire::CoreGroups && parts >= 4 && b[0].start / wire::PoolTokens >= parts * 640;
        const uint32_t launches = groups - (split ? spare : 0);
        words[wire::WaveParts] = split ? parts : 0;
        words[wire::WaveRows] = split ? spare * wire::LaunchRows : 0;
        const uint32_t perTask = launches <= wire::MaxTasks ? 1 : (launches <= 2 * wire::MaxTasks ? 2 : 4);
        h->qTile = perTask * wire::LaunchRows;
        uint32_t issued = 0;
        for (uint32_t core = 0; core < wire::CoreGroups; ++core) {
            offsets[core] = issued;
            const uint32_t rowsOnCore = launches / wire::CoreGroups + (core < launches % wire::CoreGroups);
            for (uint32_t j = 0; j < rowsOnCore; j += perTask) {
                auto dst = tasks + issued++ * wire::TaskWords;
                const uint32_t count = pki::Min(rowsOnCore - j, perTask);
                const uint32_t first = (split ? spare : 0) + core + j * wire::CoreGroups;
                uint32_t policy = 0;
                for (uint32_t l = 0; l < count; ++l) {
                    const uint32_t row = (first + l * wire::CoreGroups) * wire::LaunchRows;
                    const uint32_t end = pki::History(b[0].start + row + wire::LaunchRows - 1);
                    policy |= (end <= wire::MaxPrefillPools ? wire::Compact
                                                            : (end <= wire::LongWindow ? wire::Wide : wire::Streaming))
                              << (l * wire::StrategyBits);
                    dst[wire::EndPool] = end;
                }
                dst[wire::BeginRow] = first * wire::LaunchRows;
                dst[wire::RowCount] = count * wire::LaunchRows;
                dst[wire::Merge] = UINT32_MAX;
                dst[wire::Reserved] = policy;
            }
        }
        offsets[wire::CoreGroups] = issued;
        h->tasks = issued;
        h->status = pki::Ready;
        return;
    }
    const bool large = batchCount == wire::LargeBatch;
    if (batchCount != 1) {
        RowPlan(words, batchCount * wire::DecodeRows, 1, false);
        words[large ? wire::LargeCapacity : wire::DecodeCapacity] = encodedLimit;
        if (large) tasks = words + wire::LargeTasks;
    }
    constexpr uint32_t splitThreshold = 6144, shortPools = 4096, rawFourWayLimit = 8192;
    // B16: reserve one core per request, then spend the remaining cores on
    // the longest shards. A four-way list fits exactly in one output row.
    if (large) {
        h->cores = wire::CoreGroups;
        h->tasks = wire::CoreGroups;
        h->qTile = wire::DecodeRows;
        uint32_t parts[wire::LargeBatch];
        for (uint32_t i = 0; i < batchCount; ++i) parts[i] = 1;
        for (uint32_t free = batchCount; free < wire::CoreGroups; ++free) {
            uint32_t best = batchCount, cost = 0;
            for (uint32_t i = 0; i < batchCount; ++i) {
                const uint32_t pools = b[i].pools;
                // Raw keys need no output-row scratch. A fifth core avoids a
                // second window on the last shard just above 16K pools.
                const bool rawFive = pools > 4 * 4096 && pools <= 5 * (4096 - wire::ShardAlignment);
                if (parts[i] >= (rawFive ? 5 : 4) || pools < shortPools) continue;
                if (pools > cost * parts[i]) {
                    best = i;
                    cost = pools / parts[i];
                }
            }
            if (best == batchCount) break;
            ++parts[best];
        }
        uint32_t core = 0;
        for (uint32_t i = 0; i < batchCount; ++i) {
            const uint32_t count = parts[i], pools = b[i].pools;
            const uint32_t stride = pools / (count * wire::ShardAlignment) * wire::ShardAlignment;
            b[i].splits = count;
            for (uint32_t s = 0; s < count; ++s) {
                auto dst = tasks + wire::TaskWords * core++;
                dst[wire::Request] = i;
                dst[wire::RawKeys] = count > 1 && pools - stride * (count - 1) <= 4096;
                dst[wire::PoolStride] = stride;
                dst[wire::ShardBegin] = s * stride;
                dst[wire::ShardEnd] =
                    s + 1 == count ? (b[i].start + wire::DecodeRows - 1) / wire::PoolTokens : (s + 1) * stride;
                dst[wire::Shards] = count;
                dst[wire::MergeRow] =
                    count > 1 && s * wire::DecodeTile < wire::DecodeRows ? s * wire::DecodeTile : UINT32_MAX;
                dst[wire::ShardId] = s;
            }
        }
        h->status = pki::Ready;
        return;
    }
    constexpr uint32_t localParts = wire::CoreGroups / wire::DecodeBatch, borrowedParts = 2 * localParts - 1;
    if (batchCount == wire::DecodeBatch && longest >= splitThreshold) {
        // Direct core slots. A short mirror lends three slots to a raw-key job.
        h->cores = wire::CoreGroups;
        h->tasks = wire::CoreGroups;
        h->qTile = wire::DecodeRows;
        for (uint32_t i = 0; i < batchCount; ++i) {
            uint32_t pools = b[i].pools, peer = batchCount - 1 - i;
            bool borrow = b[peer].pools < shortPools && pools > rawFourWayLimit && pools <= wire::RawPoolsPerRow;
            uint32_t parts = pools < shortPools ? 1 : (borrow ? borrowedParts : localParts);
            const uint32_t borrowedTile = borrowedParts * wire::ShardAlignment;
            uint32_t stride =
                (borrow ? (pools + borrowedTile - 1) / borrowedTile : pools / (localParts * wire::ShardAlignment)) *
                wire::ShardAlignment;
            b[i].splits = parts;
            for (uint32_t s = 0; s < parts; ++s) {
                uint32_t core = s < localParts ? localParts * i + s : localParts * peer + s - localParts + 1;
                auto dst = tasks + wire::TaskWords * core;
                dst[wire::Request] = i;
                dst[wire::RawKeys] = borrow || (parts == localParts && pools <= rawFourWayLimit);
                dst[wire::PoolStride] = stride;
                dst[wire::ShardBegin] = s * stride;
                dst[wire::ShardEnd] =
                    s + 1 == parts ? (b[i].start + wire::DecodeRows - 1) / wire::PoolTokens : (s + 1) * stride;
                dst[wire::Shards] = parts;
                dst[wire::MergeRow] =
                    parts > 1 && s * wire::DecodeTile < wire::DecodeRows ? wire::DecodeTile * s : UINT32_MAX;
                dst[wire::ShardId] = s;
            }
        }
        h->status = pki::Ready;
        return;
    }
    pki::Schedule(h, b, reinterpret_cast<__gm__ uint32_t*>(offsets), reinterpret_cast<__gm__ pki::Task*>(tasks),
                  static_cast<__gm__ pki::Merge*>(nullptr), minTiles);
}
