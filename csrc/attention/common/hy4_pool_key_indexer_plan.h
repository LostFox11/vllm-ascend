// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// Licensed under CANN Open Software License Agreement Version 2.0.
#pragma once
#include <stdint.h>

// Wire offsets are uint32 words, not bytes. The fast and general layouts
// overlay the same allocation; only decode also publishes fallback row jobs.
namespace pki_plan {
constexpr uint32_t FastVersion = 4, GeneralVersion = 5;
constexpr uint32_t CoreGroups = 32, MaxBatch = 256, MaxRows = 8192, MaxPools = 65536;
constexpr uint32_t HeaderWords = 16, BatchWords = 8, TaskWords = 8, JobWords = 3;
constexpr uint32_t PrefixBase = 80, TaskBase = 128, MaxTasks = 256;
constexpr uint32_t DecodeCapacity = PrefixBase + CoreGroups + 1;
constexpr uint32_t JobBase = 2080, PlanWords = 2176;
static_assert(DecodeCapacity == 113 && DecodeCapacity < TaskBase, "capacity follows core prefixes");
static_assert(HeaderWords + MaxBatch * BatchWords <= JobBase, "general batch records overlap row jobs");
static_assert(TaskBase + MaxTasks * TaskWords == PlanWords, "prefill task capacity");
static_assert(JobBase + CoreGroups * JobWords == PlanWords, "row job capacity");

enum Header : uint32_t {
    Version,
    Status,
    Flags,
    Batches,
    TotalRows,
    TotalPools,
    Heads,
    RowLimit,
    PoolLimitPlusOne,
    RowAdvance = 14,
    NeedsMerge
};
enum FastHeader : uint32_t {
    Cores = 2,
    Tasks = 4,
    Merges,
    TaskLimit,
    MergeLimit,
    PartialLow,
    PartialHigh,
    RowsLow,
    RowsHigh,
    RowTile,
    PoolTile
};
enum Batch : uint32_t { QueryBase, KeyBase, Rows, Pools, StartToken, Parts, ListStride, ShardPools };
enum FastBatch : uint32_t { QueryLow, QueryHigh, PoolLow, PoolHigh, FastRows, FastPools, FastStart, Splits };
enum Job : uint32_t { FirstRow, Part, MergeCount };
enum Task : uint32_t { Request, BeginRow, RowCount, BeginPool, EndPool, Split, Merge, Reserved };
enum DecodeTask : uint32_t { RawKeys = 1, PoolStride, ShardBegin, ShardEnd, Shards, MergeRow, ShardId };
static_assert(NeedsMerge + 1 == HeaderWords && ShardPools + 1 == BatchWords && Splits + 1 == BatchWords &&
                  MergeCount + 1 == JobWords && Reserved + 1 == TaskWords && ShardId + 1 == TaskWords,
              "plan ABI");

// Metadata length_mask and compute mode are distinct native attributes.
constexpr uint32_t HasQ = 1, HasK = 2, General = 4, Packed = 8, Paged = 16;
constexpr uint32_t PoolShift = 5, SlotShift = 13, HeadShift = 25, HeadMask = 7;
constexpr uint32_t PoolMask = 255, SlotMask = 4095, FlagMask = (1U << HeadShift) - 1;
constexpr uint32_t UnknownRows = 1U << 28, UnknownPools = 1U << 29;
constexpr uint32_t ModePaged = 1U << 8, ModePacked = 1U << 9, EmptyKey = 1U << 10;
constexpr uint32_t FastHeads = 16, FastTokens = 2048, PoolTokens = 4, Slots = FastTokens / PoolTokens;
constexpr uint32_t DecodeMode = ModePaged | PoolTokens, DecodeBatch = 8, DecodeRows = 6, PagePools = 16;
constexpr uint32_t PrefillRows = 4096, MinPrefillPools = 2048, MaxPrefillPools = 6144;
// Each 16-row task contains two independent 8-row Cube launches. Two bits
// per launch describe the last row's visible history, never the allocation.
// Absorb a full query suffix beyond 8K before starting a carry pass.
constexpr uint32_t LongWindow = 8192 + PrefillRows / PoolTokens, LaunchRows = 8, StrategyBits = 2;
enum WindowPolicy : uint32_t { Compact = 0, Wide = 1, Streaming = 2 };
constexpr uint32_t PrefillCapacity = DecodeCapacity, PrefillTag = PrefillCapacity + 1;
constexpr uint32_t DynamicTag = 0x48595032, PrefillRowLimit = PrefillTag + 1;
constexpr uint32_t WaveParts = PrefillRowLimit + 1, WaveRows = WaveParts + 1;
constexpr uint32_t MaxWaveParts = 8, WaveListWords = 2 * Slots;
constexpr uint32_t WaveScratchBytes = CoreGroups * LaunchRows * WaveListWords * sizeof(uint16_t);
constexpr uint32_t MaxLongPools = MaxPools, LargeBatch = 16, LargePage = 128;
// B16 direct jobs have no prefix array. They follow all 16 batch records.
constexpr uint32_t LargeTasks = HeaderWords + LargeBatch * BatchWords;
constexpr uint32_t LargeCapacity = LargeTasks + CoreGroups * TaskWords;
static_assert(LargeCapacity < JobBase && MaxLongPools * PoolTokens <= INT32_MAX, "extended HY plan");
constexpr uint32_t DecodeTile = 2, PrefillTile = 16, TilePools = 256;
static_assert(PrefillTag < TaskBase && PrefillTile == 2 * LaunchRows, "prefill schedule layout");
constexpr uint32_t DecodeCores = DecodeBatch * DecodeRows / DecodeTile;
constexpr uint32_t RawPoolsPerRow = 24576, ShardAlignment = 128, MaxPairHeads = 32;
static_assert(HeaderWords + DecodeBatch * BatchWords == PrefixBase, "fast batch capacity");
}  // namespace pki_plan
