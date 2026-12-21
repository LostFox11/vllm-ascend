// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// Licensed under CANN Open Software License Agreement Version 2.0.
// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// FP8 NZ loads and mode-4 handoff derived from ops-transformer QLIV2 Fast arch35.
#include "kernel_operator.h"
#include "pool_key_indexer_tiling.h"
#include "pool_key_indexer_storage.h"
namespace storage = pki_storage;
#include "../../common/hy4_pool_key_indexer_plan.h"
namespace wire = pki_plan;
#if __CCE_AICORE__ != 310
#error "PoolKeyIndexer requires A5"
#endif

namespace {
using namespace AscendC;
using F8 = fp8_e4m3fn_t;
template <HardEvent E>
__aicore__ inline void Fence()
{
    SetFlag<E>(0);
    WaitFlag<E>(0);
}
constexpr FixpipeConfig handoff{CO2Layout::ROW_MAJOR, true};

// Page IDs were range checked before the first cross-core handshake.
// Stage one tile in scalar registers and combine consecutive physical runs.
struct PageTile {
    uint32_t id[8];
    __aicore__ inline void Fetch(__gm__ int32_t* pages, uint32_t col, uint32_t end, uint32_t page)
    {
        // A 128-pool block covers exactly one tile. Present eight virtual
        // 16-pool pages to the existing contiguous DMA and tail paths.
        if (page == wire::LargePage) {
            uint32_t base = uint32_t(pages[col / wire::LargePage]) * 8;
#pragma unroll
            for (uint32_t i = 0; i < 8; ++i) id[i] = base + i;
            return;
        }
        if (col + 128 <= end) {
#pragma unroll
            for (uint32_t i = 0; i < 8; ++i) id[i] = pages[col / 16 + i];
            return;
        }
#pragma unroll
        for (uint32_t i = 0; i < 8; ++i) id[i] = col + 16 * i < end ? pages[col / 16 + i] : 0;
    }
    __aicore__ inline bool Continuous()
    {
        uint32_t diff = 0;
#pragma unroll
        for (uint32_t i = 1; i < 8; ++i) diff |= id[i] ^ (id[0] + i);
        return diff == 0;
    }
};

// Dual destination splits contiguous halves of M between the two AIVs.
template <uint32_t Rows, bool Single = false, bool Pair = false>
__aicore__ inline void Cube(GlobalTensor<F8> q, GlobalTensor<F8> k, __gm__ int32_t* pages, uint32_t end,
                            uint32_t heads = 0, uint32_t page = 0, uint32_t origin = 0)
{
    using Layout = storage::CubeLayout<Rows, Single>;
    constexpr uint32_t M = Layout::m, keyTile = Layout::key;
    LocalTensor<F8> qa(TPosition::A1, 0, Layout::query),
        ka(TPosition::A1, Layout::query * sizeof(F8), storage::Buffers * keyTile);
    LocalTensor<F8> a(TPosition::A2, 0, Layout::query), b(TPosition::B2, 0, storage::Buffers * keyTile);
    constexpr uint32_t depth = storage::Buffers;
    LocalTensor<float> c(TPosition::CO1, 0, Layout::accum * depth);
    Nd2NzParams nd{1, M, 128, 0, 128, M, 1, 0};
    if constexpr (Single || Pair) nd.nValue = heads;
    DataCopy(qa, q, nd);
    if constexpr (Pair) DataCopy(qa[32 * 32], q[heads * 128], nd);
    Fence<HardEvent::MTE2_MTE1>();
    LoadData2DParamsV2 load{};
    load.mStep = M / 16;
    load.kStep = 4;
    load.srcStride = M / 16;
    load.dstStride = M / 16;
    LoadData(a, qa, load);
    nd.dstNzC0Stride = 128;
    load.mStep = 8;
    load.srcStride = 8;
    load.dstStride = 8;
    PageTile tile;
    if constexpr (!Single && !Pair && Rows < 4) tile.Fetch(pages, 0, end, page);
    for (uint32_t g = 0; g < end; g += 128) {
        uint16_t slot = (g / 128) & 1;
        if (g >= 256) WaitFlag<HardEvent::MTE1_MTE2>(slot);
        if constexpr (Single || Pair) {
            for (uint32_t j = 0; j < 128 && g + j < end; j += nd.nValue) {
                uint32_t x = origin + g + j;
                uint64_t pos = x;
                nd.nValue = end - g - j < 128 - j ? end - g - j : 128 - j;
                if (pages) {
                    uint32_t off = x % page;
                    pos = uint64_t(pages[x / page]) * page + off;
                    if (nd.nValue > page - off) nd.nValue = page - off;
                }
                DataCopy(ka[slot * keyTile + j * 32], k[pos * storage::Dimension], nd);
            }
        } else if constexpr (Rows >= 4) {
            nd.nValue = end - g < 128 ? end - g : 128;
            DataCopy(ka[slot * keyTile], k[g * storage::Dimension], nd);
        } else {
            if (g + 128 <= end) {
                if (tile.Continuous()) {
                    nd.nValue = 128;
                    DataCopy(ka[slot * keyTile], k[uint64_t(tile.id[0]) * wire::PagePools * storage::Dimension], nd);
                } else {
                    nd.nValue = 16;
#pragma unroll
                    for (uint32_t j = 0; j < 8; ++j)
                        DataCopy(ka[slot * keyTile + j * wire::PagePools * 32],
                                 k[uint64_t(tile.id[j]) * wire::PagePools * storage::Dimension], nd);
                }
            } else {
#pragma unroll
                for (uint32_t j = 0; j < 128; j += 16) {
                    if (g + j >= end) continue;
                    nd.nValue = end - g - j < 16 ? end - g - j : 16;
                    DataCopy(ka[slot * keyTile + j * 32],
                             k[uint64_t(tile.id[j / wire::PagePools]) * wire::PagePools * storage::Dimension], nd);
                }
            }
            if (g + 128 < end) tile.Fetch(pages, g + 128, end, page);
        }
        Fence<HardEvent::MTE2_MTE1>();
        if (g >= 256) WaitFlag<HardEvent::M_MTE1>(slot);
        LoadData(b[slot * keyTile], ka[slot * keyTile], load);
        if (g + 256 < end) SetFlag<HardEvent::MTE1_MTE2>(slot);
        Fence<HardEvent::MTE1_M>();
        MmadParams mm{};
        mm.m = M;
        mm.n = 128;
        mm.k = 128;
        mm.disableGemv = true;
        mm.cmatrixInitVal = true;
        uint16_t dstSlot = slot % depth;
        if (g >= 128 * depth) WaitFlag<HardEvent::FIX_M>(dstSlot);
        Mmad(c[dstSlot * Layout::accum], a, b[slot * keyTile], mm);
        if (g + 256 < end) SetFlag<HardEvent::M_MTE1>(slot);
        // 16Q uses one 64 KiB dot slot per AIV; L1 and L0B stay double buffered.
        slot = dstSlot;
        Fence<HardEvent::M_FIX>();
        CrossCoreWaitFlag<4, PIPE_FIX>(slot);
        if constexpr (!Single) CrossCoreWaitFlag<4, PIPE_FIX>(slot + 16);
        constexpr uint32_t elements = Layout::dots;
        LocalTensor<float> ub(TPosition::VECCALC, slot * sizeof(float) * elements, elements);
        FixpipeParamsC310<CO2Layout::ROW_MAJOR> fix{};
        fix.nSize = 128;
        fix.mSize = M;
        fix.srcStride = M;
        fix.dstStride = 128;
        fix.dualDstCtl = Single ? 0 : 1;
        Fixpipe<float, float, handoff>(ub, c[slot * Layout::accum], fix);
        CrossCoreSetFlag<4, PIPE_FIX>(slot);
        if constexpr (!Single) CrossCoreSetFlag<4, PIPE_FIX>(slot + 16);
        if (g + 128 * depth < end) SetFlag<HardEvent::FIX_M>(slot);
    }
    for (uint16_t slot = 0; slot < depth; ++slot) {
        CrossCoreWaitFlag<4, PIPE_FIX>(slot);
        if constexpr (!Single) CrossCoreWaitFlag<4, PIPE_FIX>(slot + 16);
    }
    PipeBarrier<PIPE_ALL>();
}

// Fold the two FP32 factors once per query, retaining the head FMA order.
template <uint16_t Rows>
__simd_vf__ inline void PrepareWeights(__ubuf__ float* params)
{
    auto mask = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
    Reg::RegTensor<float> x, y;
    for (uint16_t j = 0; j < Rows * 32; j += 64) {
        Reg::LoadAlign(x, params + j);
        Reg::LoadAlign(y, params + j + 16);
        Reg::Mul(x, x, y, mask);
        Reg::StoreAlign(params + j, x, mask);
    }
}
template <uint16_t Rows, uint32_t Window, uint16_t Heads = 16>
__simd_vf__ inline void Score128(__ubuf__ uint16_t* out, __ubuf__ float* dots, __ubuf__ float* params,
                                 __ubuf__ float* keys)
{
    auto mask = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
    Reg::RegTensor<float> k[2];
    static constexpr Reg::CastTrait narrow{Reg::RegLayout::ZERO, Reg::SatMode::NO_SAT, Reg::MaskMergeMode::ZEROING,
                                           RoundMode::CAST_ROUND};
    auto all = Reg::CreateMask<uint16_t, Reg::MaskPattern::ALL>();
    Reg::RegTensor<uint16_t> sign, ones;
    Reg::Duplicate(sign, uint16_t(32768));
    Reg::Duplicate(ones, uint16_t(65535));
    Reg::LoadAlign(k[0], keys);
    Reg::LoadAlign(k[1], keys + 64);
    for (uint16_t row = 0; row < Rows; ++row) {
        Reg::RegTensor<float> sum[2];
        Reg::Duplicate(sum[0], 0.0f, mask);
        Reg::Duplicate(sum[1], 0.0f, mask);
#pragma unroll
        for (uint16_t h = 0; h < Heads; ++h) {
            Reg::RegTensor<float> w;
            Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(w, params + h);
#pragma unroll
            for (uint16_t p = 0; p < 2; ++p) {
                Reg::RegTensor<float> v;
                Reg::LoadAlign(v, dots + h * 128 + p * 64);
                Reg::Relu(v, v, mask);
                Reg::MulAddDst(sum[p], v, w, mask);
            }
        }
        Reg::RegTensor<bfloat16_t> key[2];
#pragma unroll
        for (uint16_t p = 0; p < 2; ++p) {
            Reg::Mul(sum[p], sum[p], k[p], mask);
            Reg::Cast<bfloat16_t, float, narrow>(key[p], sum[p], mask);
        }
        // ZERO layout puts BF16 in even lanes. Strict > maps both zeros to 0x8000.
        Reg::RegTensor<uint16_t> x, unused, neg, pos;
        Reg::DeInterleave(x, unused, reinterpret_cast<Reg::RegTensor<uint16_t>&>(key[0]),
                          reinterpret_cast<Reg::RegTensor<uint16_t>&>(key[1]));
        Reg::MaskReg below;
        Reg::Compare<uint16_t, CMPMODE::GT>(below, x, sign, all);
        Reg::Sub(neg, ones, x, all);
        Reg::Or(pos, x, sign, all);
        Reg::Select(x, neg, pos, below);
        Reg::StoreAlign(out, x, all);
        out += Window;
        dots += wire::FastHeads * storage::Tile;
        params += 32;
    }
}

template <bool Low>
__simd_vf__ inline void Quantile(__ubuf__ uint16_t* keys, __ubuf__ uint32_t* state, uint16_t n, uint16_t budget = 511)
{
    Reg::RegTensor<uint16_t> a, b, one, rank, pa, pb;
    Reg::RegTensor<uint8_t> lo, hi, target;
    Reg::Duplicate(a, uint16_t(0));
    Reg::Duplicate(b, uint16_t(0));
    auto bytes = Reg::CreateMask<uint8_t, Reg::MaskPattern::ALL>();
    auto m = Reg::CreateMask<uint16_t, Reg::MaskPattern::ALL>();
    auto word = Reg::CreateMask<uint32_t, Reg::MaskPattern::ALL>();
    if constexpr (Low) {
        Reg::LoadAlign<uint8_t, Reg::LoadDist::DIST_BRC_B8>(target, reinterpret_cast<__ubuf__ uint8_t*>(state));
        Reg::LoadAlign<uint16_t, Reg::LoadDist::DIST_BRC_B16>(
            rank, reinterpret_cast<__ubuf__ uint16_t*>(state + storage::RankWord));
    } else
        Reg::Duplicate(rank, uint16_t(n + 1 - budget));
    for (uint16_t j = 0; j < n; j += storage::ScanKeys) {
        Reg::LoadAlign<uint8_t, Reg::LoadDist::DIST_DINTLV_B8>(lo, hi, reinterpret_cast<__ubuf__ uint8_t*>(keys + j));
        Reg::MaskReg active = bytes;
        if constexpr (Low)
            Reg::Compare<uint8_t, CMPMODE::EQ>(active, hi, target, bytes);
        else
            lo = hi;
        Reg::Histograms<uint8_t, uint16_t, Reg::HistogramsBinType::BIN0, Reg::HistogramsType::ACCUMULATE>(a, lo,
                                                                                                          active);
        Reg::Histograms<uint8_t, uint16_t, Reg::HistogramsBinType::BIN1, Reg::HistogramsType::ACCUMULATE>(b, lo,
                                                                                                          active);
    }
    Reg::MaskReg ma, mb;
    Reg::Compare<uint16_t, CMPMODE::LT>(ma, a, rank, m);
    Reg::Compare<uint16_t, CMPMODE::LT>(mb, b, rank, m);
    Reg::RegTensor<uint32_t> ca, cb;
    Reg::Duplicate(one, uint16_t(1));
    Reg::Reduce<Reg::ReduceType::SUM>(ca, one, ma);
    Reg::Reduce<Reg::ReduceType::SUM>(cb, one, mb);
    Reg::Add(ca, ca, cb, word);
    Reg::StoreAlign<uint32_t, Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(state + (Low ? storage::LowWord : 0), ca, word);
    if constexpr (!Low) {
        Reg::Reduce<Reg::ReduceType::MAX>(pa, a, ma);
        Reg::Reduce<Reg::ReduceType::MAX>(pb, b, mb);
        Reg::Max(pa, pa, pb, m);
        Reg::Sub(rank, rank, pa, m);
        Reg::StoreAlign(reinterpret_cast<__ubuf__ uint16_t*>(state + storage::RankWord), rank, m);
    }
}

// Single bounded stream; retain every threshold tie in original order.
__simd_vf__ inline void Filter(__ubuf__ uint16_t* keys, __ubuf__ uint32_t* ids, __ubuf__ uint32_t* count, uint16_t n,
                               uint16_t threshold)
{
    Reg::RegTensor<uint16_t> key, packed, total, next;
    Reg::RegTensor<int16_t> index;
    Reg::RegTensor<uint32_t> sum;
    auto m = Reg::CreateMask<uint16_t, Reg::MaskPattern::ALL>();
    auto w = Reg::CreateMask<uint32_t, Reg::MaskPattern::ALL>();
    Reg::Duplicate(total, uint16_t(0));
    Reg::ClearSpr<SpecialPurposeReg::AR>();
    Reg::UnalignRegForStore cache;
    auto ptr = reinterpret_cast<__ubuf__ uint16_t*>(ids);
    for (uint16_t j = 0; j < n; j += 128) {
        Reg::MaskReg keep;
        Reg::LoadAlign(key, keys + j);
        Reg::Arange(index, int16_t(j));
        Reg::Compares<uint16_t, CMPMODE::GE>(keep, key, threshold, m);
        Reg::Adds(next, total, uint16_t(1), m);
        Reg::Select(total, next, total, keep);
        Reg::Squeeze<uint16_t, Reg::GatherMaskMode::STORE_REG>(
            packed, reinterpret_cast<Reg::RegTensor<uint16_t>&>(index), keep);
        Reg::StoreUnAlign<uint16_t, Reg::PostLiteral::POST_MODE_UPDATE>(ptr, packed, cache);
    }
    Reg::StoreUnAlignPost(ptr, cache);
    Reg::Reduce<Reg::ReduceType::SUM>(sum, total, m);
    Reg::StoreAlign<uint32_t, Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(count, sum, w);
}

// Stable within each stream. Truncating the concatenation only drops ties.
__simd_vf__ inline void SelectStable(__ubuf__ uint16_t* keys, __ubuf__ uint16_t* stream, uint16_t n,
                                     __ubuf__ uint32_t* state)
{
    Reg::RegTensor<uint16_t> key, packed;
    Reg::RegTensor<int16_t> index;
    auto m = Reg::CreateMask<uint16_t, Reg::MaskPattern::ALL>();
    Reg::RegTensor<uint16_t> threshold, low;
    Reg::LoadAlign<uint16_t, Reg::LoadDist::DIST_BRC_B16>(threshold, reinterpret_cast<__ubuf__ uint16_t*>(state));
    Reg::LoadAlign<uint16_t, Reg::LoadDist::DIST_BRC_B16>(
        low, reinterpret_cast<__ubuf__ uint16_t*>(state + storage::LowWord));
    Reg::ShiftLefts(threshold, threshold, int16_t(8), m);
    Reg::Or(threshold, threshold, low, m);
    Reg::ClearSpr<SpecialPurposeReg::AR>();
    Reg::UnalignRegForStore cache;
    for (uint16_t pass = 0; pass < 2; ++pass) {
        for (uint16_t j = 0; j < n; j += 128) {
            Reg::MaskReg keep;
            Reg::LoadAlign(key, keys + j);
            Reg::Arange(index, int16_t(j));
            if (pass == 0)
                Reg::Compare<uint16_t, CMPMODE::GT>(keep, key, threshold, m);
            else
                Reg::Compare<uint16_t, CMPMODE::EQ>(keep, key, threshold, m);
            Reg::Squeeze<uint16_t, Reg::GatherMaskMode::STORE_REG>(
                packed, reinterpret_cast<Reg::RegTensor<uint16_t>&>(index), keep);
            Reg::StoreUnAlign<uint16_t, Reg::PostLiteral::POST_MODE_UPDATE>(stream, packed, cache);
        }
    }
    Reg::StoreUnAlignPost(stream, cache);
}

__simd_vf__ inline void Widen511(__ubuf__ uint16_t* stream, __ubuf__ uint32_t* out, uint16_t count = 512)
{
    auto m = Reg::CreateMask<uint32_t, Reg::MaskPattern::ALL>();
    Reg::RegTensor<uint16_t> idx, zero, a, b;
    Reg::Duplicate(zero, uint16_t(0));
    for (uint16_t j = 0; j < count; j += 128) {
        Reg::LoadAlign(idx, stream + j);
        Reg::Interleave(a, b, idx, zero);
        Reg::StoreAlign(out + j, reinterpret_cast<Reg::RegTensor<uint32_t>&>(a), m);
        Reg::StoreAlign(out + j + 64, reinterpret_cast<Reg::RegTensor<uint32_t>&>(b), m);
    }
}

// The last window needs IDs only. Resolve prefix hits in the previous
// list and widen directly, without writing and reloading a new carry.
__simd_vf__ inline void FinalIds(__ubuf__ uint16_t* selected, __ubuf__ uint16_t* priorIds, __ubuf__ uint32_t* result,
                                 uint16_t origin)
{
    Reg::RegTensor<uint16_t> idx, id, old, zero, a, b;
    Reg::Duplicate(zero, uint16_t(0));
    auto all = Reg::CreateMask<uint16_t, Reg::MaskPattern::ALL>();
    auto words = Reg::CreateMask<uint32_t, Reg::MaskPattern::ALL>();
    uint32_t left = wire::Slots - 1;
    for (uint16_t j = 0; j < wire::Slots; j += storage::KeyLanes) {
        Reg::MaskReg prefix;
        auto active = Reg::UpdateMask<uint16_t>(left);
        Reg::LoadAlign(idx, selected + j);
        Reg::Adds(id, idx, origin, all);
        Reg::Compares<uint16_t, CMPMODE::LT>(prefix, idx, uint16_t(wire::Slots), active);
        Reg::Gather(old, priorIds, idx, prefix);
        Reg::Select(id, old, id, prefix);
        Reg::Interleave(a, b, id, zero);
        Reg::StoreAlign(result + j, reinterpret_cast<Reg::RegTensor<uint32_t>&>(a), words);
        Reg::StoreAlign(result + j + 64, reinterpret_cast<Reg::RegTensor<uint32_t>&>(b), words);
    }
}

// Previous winners precede the new window. Within any one score the
// strict/equal concatenation preserves increasing logical pool number.
template <bool First>
__simd_vf__ inline void Carry511(__ubuf__ uint16_t* keys, __ubuf__ uint16_t* selected, __ubuf__ uint16_t* saved,
                                 __ubuf__ uint16_t* next, uint16_t base)
{
    auto m = Reg::CreateMask<uint16_t, Reg::MaskPattern::ALL>();
    Reg::RegTensor<uint16_t> idx, old, id, value, zero;
    Reg::Duplicate(zero, uint16_t(0));
    uint32_t left = 511;
    for (uint16_t j = 0; j < 512; j += 128) {
        Reg::MaskReg prefix;
        auto active = Reg::UpdateMask<uint16_t>(left);
        Reg::LoadAlign(idx, selected + j);
        Reg::Adds(id, idx, base, m);
        if constexpr (!First) {
            Reg::Compares<uint16_t, CMPMODE::LT>(prefix, idx, uint16_t(512), active);
            Reg::Gather(old, saved + 512, idx, prefix);
            Reg::Select(id, old, id, prefix);
        }
        Reg::Gather(value, keys, idx, active);
        Reg::Select(value, value, zero, active);
        Reg::StoreAlign(next + j, value, m);
        Reg::StoreAlign(next + 512 + j, id, m);
    }
}

template <bool Filtered>
__simd_vf__ inline void Collect(__ubuf__ uint16_t* src, __ubuf__ float* dst, __ubuf__ uint32_t* ids,
                                __ubuf__ uint16_t* selected, uint16_t n, uint32_t base)
{
    auto m = Reg::CreateMask<uint32_t, Reg::MaskPattern::ALL>();
    // Encode as finite FP32 1.key for Sort/MrgSort; identical across windows.
    Reg::RegTensor<uint16_t> idx, value, high, zero;
    Reg::RegTensor<uint32_t> a, b;
    Reg::Duplicate(high, uint16_t(0x3f80));
    Reg::Duplicate(zero, uint16_t(0));
    auto& lo = reinterpret_cast<Reg::RegTensor<uint16_t>&>(a);
    auto& hi = reinterpret_cast<Reg::RegTensor<uint16_t>&>(b);
    for (uint16_t j = 0; j < n; j += 128) {
        if constexpr (Filtered) {
            Reg::LoadAlign(idx, selected + j);
            uint32_t left = n - j;
            auto live = Reg::UpdateMask<uint16_t>(left);
            Reg::Gather(value, src, idx, live);
            Reg::Interleave(lo, hi, idx, zero);
            Reg::Adds(a, a, base, m);
            Reg::Adds(b, b, base, m);
            Reg::StoreAlign(ids + j, a, m);
            Reg::StoreAlign(ids + j + 64, b, m);
        } else
            Reg::LoadAlign(value, src + j);
        Reg::Interleave(lo, hi, value, high);
        Reg::StoreAlign(reinterpret_cast<__ubuf__ uint32_t*>(dst + j), a, m);
        Reg::StoreAlign(reinterpret_cast<__ubuf__ uint32_t*>(dst + j + 64), b, m);
    }
}

// Gather uses element offsets. Generate all four token lanes per pair and
// select the causal prefix in registers, without a scalar UB round trip.
template <bool Dense = false>
__simd_vf__ inline void Expand(__ubuf__ int32_t* dst, __ubuf__ int32_t* pairs, int32_t count, int32_t history,
                               int32_t tail)
{
    auto all = Reg::CreateMask<int32_t, Reg::MaskPattern::ALL>();
    Reg::RegTensor<int32_t> lane, group, offset, token, last, pad;
    Reg::MaskReg before, active;
    Reg::RegTensor<int32_t> limit, end;
    Reg::Duplicate(limit, count, all);
    Reg::Duplicate(end, tail, all);
    Reg::Duplicate(pad, int32_t(-1), all);
    Reg::Arange(lane, int32_t(0));
    Reg::ShiftRights(group, lane, int16_t(2), all);
    Reg::ShiftLefts(offset, group, int16_t(1), all);
    Reg::Adds(offset, offset, int32_t(1), all);
    if constexpr (Dense) offset = group;
    Reg::ShiftLefts(group, group, int16_t(2), all);
    Reg::Sub(group, lane, group, all);
    for (uint16_t j = 0; j < 32; ++j) {
        Reg::Gather(token, pairs + (Dense ? 16 : 32) * j, (Reg::RegTensor<uint32_t>&)offset, all);
        Reg::ShiftLefts(token, token, int16_t(2), all);
        Reg::Add(token, token, group, all);
        Reg::Adds(last, lane, history - count, all);
        Reg::Compare<int32_t, CMPMODE::LT>(before, lane, limit, all);
        Reg::Compare<int32_t, CMPMODE::LT>(active, lane, end, all);
        Reg::Select(token, token, last, before);
        Reg::Select(token, token, pad, active);
        Reg::StoreAlign(dst + j * 64, token, all);
        Reg::Adds(lane, lane, int32_t(64), all);
    }
}

// Clear at most two vectors. No V->S->V round trip for ragged histories.
__simd_vf__ inline void PadScan(__ubuf__ uint16_t* keys, uint16_t valid)
{
    Reg::RegTensor<uint16_t> x, zero;
    Reg::Duplicate(zero, uint16_t(0));
    auto all = Reg::CreateMask<uint16_t, Reg::MaskPattern::ALL>();
    uint32_t left = valid;
    for (uint16_t j = 0; j < 256; j += 128) {
        auto m = Reg::UpdateMask<uint16_t>(left);
        Reg::LoadAlign(x, keys + j);
        Reg::Select(x, x, zero, m);
        Reg::StoreAlign(keys + j, x, all);
    }
}

template <uint32_t Rows, bool Long = false>
__aicore__ inline void Vector(__gm__ float* w, __gm__ float* qs, GlobalTensor<float> ks, __gm__ int32_t* pages,
                              uint32_t end, uint32_t t, GlobalTensor<int32_t> out, __gm__ uint16_t* partial = nullptr,
                              uint32_t origin = 0, __gm__ uint16_t* raw = nullptr, uint32_t page = wire::PagePools)
{
    // BSND: finish the full row before selection. After the final FIX
    // handoff, recycle dots and scales for sort and merge scratch.
    using Layout = storage::VectorLayout<Rows, Long>;
    constexpr uint32_t Window = Layout::window;
    LocalTensor<uint16_t> allKeys(TPosition::VECCALC, Layout::Keys::offset, Layout::Keys::count);
    LocalTensor<float> scores(TPosition::VECCALC, Layout::Scores::offset, Window);
    LocalTensor<float> keyScale(TPosition::VECCALC, Layout::Scales::offset, Window);
    LocalTensor<uint32_t> ids(TPosition::VECCALC, Layout::Ids::offset, Layout::Ids::count);
    LocalTensor<float> pairs(TPosition::VECCALC, Layout::Pairs::offset, Layout::Pairs::count);
    LocalTensor<float> tmp(TPosition::VECCALC, Layout::Temp::offset, Layout::Temp::count);
    LocalTensor<int32_t> dst(TPosition::VECCALC, Layout::Output::offset, Layout::Output::count);
    LocalTensor<float> params(TPosition::VECCALC, Layout::Params::offset, Layout::Params::count);
    GlobalTensor<float> weights, scales;
    weights.SetGlobalBuffer(w);
    scales.SetGlobalBuffer(qs);
    DataCopyParams interleaved{Rows, 2, 0, 2};
    DataCopy(params, weights, interleaved);
    DataCopy(params[16], scales, interleaved);
    CrossCoreSetFlag<4, PIPE_V>(0);
    if constexpr (Rows != 8) CrossCoreSetFlag<4, PIPE_V>(1);
    Fence<HardEvent::MTE2_V>();
    PrepareWeights<Rows>(reinterpret_cast<__ubuf__ float*>(params.GetPhyAddr()));
    PipeBarrier<PIPE_V>();
    auto order = pairs.ReinterpretCast<int32_t>();
    uint32_t savedList[Rows];
    for (uint32_t i = 0; i < Rows; ++i) savedList[i] = 2 * Window + 1024 * i;
    for (uint32_t g = 0; g < end; g += 128) {
        uint16_t slot = Rows == 8 ? 0 : (g / 128) & 1;
        LocalTensor<float> dots(TPosition::VECCALC, slot * sizeof(float) * Layout::dots, Layout::dots);
        // PA: issue the next page set before waiting for this one. Drain on
        // the window boundary before V_MTE2 allows reuse of the scale buffer.
        if constexpr (Rows < 4) {
            for (uint32_t col = g + (g % Window ? 128 : 0); col <= g + 128 && col < end; col += 128) {
                if (col != g && col % Window == 0) break;
                PageTile tile;
                tile.Fetch(pages, col, end, page);
                if (col + 128 <= end) {
                    if (tile.Continuous())
                        DataCopy(keyScale[col % Window], ks[uint64_t(tile.id[0]) * 16], 128);
                    else {
#pragma unroll
                        for (uint32_t j = 0; j < 8; ++j)
                            DataCopy(keyScale[col % Window + j * 16], ks[uint64_t(tile.id[j]) * 16], 16);
                    }
                } else {
#pragma unroll
                    for (uint32_t j = 0; j < 128; j += 16) {
                        if (col + j >= end) continue;
                        uint64_t pos = uint64_t(tile.id[j / 16]) * 16;
                        uint32_t len = end - col - j < 16 ? end - col - j : 16;
                        DataCopyExtParams copy{1, len * 4, 0, 0, 0};
                        DataCopyPadExtParams<float> pad{};
                        DataCopyPad(keyScale[col % Window + j], ks[pos], copy, pad);
                    }
                }
                SetFlag<HardEvent::MTE2_V>((col / 128) & 1);
            }
            WaitFlag<HardEvent::MTE2_V>(slot);
        } else if (g % Window == 0 && (!Long || g == 0)) {
            uint32_t len = end - g < Window ? end - g : Window;
            DataCopyExtParams copy{1, len * 4, 0, 0, 0};
            DataCopyPadExtParams<float> pad{};
            DataCopyPad(keyScale, ks[g], copy, pad);
            Fence<HardEvent::MTE2_V>();
        }
        CrossCoreWaitFlag<4, PIPE_V>(slot);
        constexpr uint32_t keyPitch = Window + (Long ? wire::Slots : 0);
        Score128<Rows, keyPitch>(
            reinterpret_cast<__ubuf__ uint16_t*>(allKeys[g % Window + (Long ? wire::Slots : 0)].GetPhyAddr()),
            reinterpret_cast<__ubuf__ float*>(dots.GetPhyAddr()),
            reinterpret_cast<__ubuf__ float*>(params.GetPhyAddr()),
            reinterpret_cast<__ubuf__ float*>(keyScale[g % Window].GetPhyAddr()));
        CrossCoreSetFlag<4, PIPE_V>(slot);
        if (g % Window != Window - 128 && g + 128 < end) continue;
        // Scales are dead once Score128 consumes the last tile. Overlap the
        // next bounded DMA with selection, which only reads the ordered keys.
        if constexpr (Long) {
            if (g + storage::Tile < end) {
                const uint32_t next = g + storage::Tile;
                const uint32_t count = end - next < Window ? end - next : Window;
                Fence<HardEvent::V_MTE2>();
                DataCopyExtParams copy{1, count * 4, 0, 0, 0};
                DataCopyPadExtParams<float> pad{};
                DataCopyPad(keyScale, ks[next], copy, pad);
                SetFlag<HardEvent::MTE2_V>(2);
            }
        }
        if constexpr (Rows == 3) {
            if (raw) {
                GlobalTensor<uint16_t> shard;
                shard.SetGlobalBuffer(raw);
                uint16_t blocks = (end + 15) / 16;
                Fence<HardEvent::V_MTE3>();
                DataCopy(shard, allKeys,
                         DataCopyParams{3, blocks, uint16_t(Window / 16 - blocks), uint16_t(1536 - blocks)});
                return;
            }
            // Short shards need no carry. Keep the three CDF states separate
            // so independent rows share pipeline barriers and one output DMA.
            if (partial && end <= Window && end > 2048) {
                LocalTensor<uint16_t> winners(TPosition::VECCALC, Layout::carryBase, Rows * storage::ShardWords);
                auto buf = reinterpret_cast<__ubuf__ uint16_t*>(allKeys.GetPhyAddr());
                auto state = reinterpret_cast<__ubuf__ uint32_t*>(tmp.GetPhyAddr());
                auto stream = reinterpret_cast<__ubuf__ uint16_t*>(pairs.GetPhyAddr());
                uint32_t scan = (end + 255) & ~255U;
                PipeBarrier<PIPE_V>();
#pragma unroll
                for (uint32_t r = 0; r < 3; ++r) {
                    uint32_t n = (t + r) / 4;
                    n = n < end ? n : end;
                    // End is the last visible history or a complete shard.
                    if (n < scan) {
                        if (n < scan - 256) PadScan(buf + r * Window + scan - 512, n + 512 - scan);
                        PadScan(buf + r * Window + scan - 256, n < scan - 256 ? 0 : n + 256 - scan);
                    }
                }
                PipeBarrier<PIPE_V>();
#pragma unroll
                for (uint32_t r = 0; r < Rows; ++r)
                    Quantile<false>(buf + r * Window, state + r * storage::StatePitch, scan);
                PipeBarrier<PIPE_V>();
#pragma unroll
                for (uint32_t r = 0; r < Rows; ++r)
                    Quantile<true>(buf + r * Window, state + r * storage::StatePitch, scan);
                PipeBarrier<PIPE_V>();
#pragma unroll
                for (uint32_t r = 0; r < 3; ++r)
                    SelectStable(buf + r * Window, stream + r * Window, scan, state + r * storage::StatePitch);
                PipeBarrier<PIPE_V>();
#pragma unroll
                for (uint32_t r = 0; r < 3; ++r)
                    Carry511<true>(buf + r * Window, stream + r * Window, nullptr,
                                   reinterpret_cast<__ubuf__ uint16_t*>(winners.GetPhyAddr()) + r * 1024, origin);
                GlobalTensor<uint16_t> shard;
                shard.SetGlobalBuffer(partial);
                Fence<HardEvent::V_MTE3>();
                DataCopy(shard, winners, DataCopyParams{3, 64, 0, 192});
                return;
            }
        }
        uint32_t base = g / Window * Window;
        for (uint32_t i = 0; i < Rows; ++i) {
            uint32_t history = (t + i) / 4;
            if (partial && history > end) history = end;
            uint32_t saved = savedList[i];
            if (history <= base) continue;
            uint32_t valid = history - base > Window ? Window : history - base;
            bool filtered = false;
            auto keys =
                reinterpret_cast<__ubuf__ uint16_t*>(allKeys[keyPitch * i + (Long ? wire::Slots : 0)].GetPhyAddr());
            // Wide single-window selection must not widen in place over the
            // unread u16 stream. Its carry arena is idle until a second window.
            auto selected = reinterpret_cast<__ubuf__ uint32_t*>(pairs.GetPhyAddr());
            if constexpr (Long) {
                LocalTensor<uint16_t> selection(TPosition::VECCALC, Layout::carryBase, Window);
                selected = reinterpret_cast<__ubuf__ uint32_t*>(selection.GetPhyAddr());
            }
            PipeBarrier<PIPE_V>();
            // arch35/vf/vf_fast_topk.h RepairPadding / FindThresholdMxVF:
            // pad below all finite ordered keys before the two CDF passes.
            bool single = !partial && !base && g + 128 >= end;
            if constexpr (Rows < 4 || Long) {
                if (!single) {
                    LocalTensor<uint16_t> work(
                        TPosition::VECCALC,
                        Long ? Layout::Keys::offset + i * keyPitch * sizeof(uint16_t) : Layout::Pairs::offset,
                        Window + wire::Slots);
                    LocalTensor<uint16_t> carry(TPosition::VECCALC,
                                                Layout::carryBase + sizeof(uint16_t) * Layout::carryPitch * i,
                                                Layout::carryPitch);
                    auto prev = carry[(base / Window % 2) * 1024];
                    auto next = carry[(1 - base / Window % 2) * 1024];
                    uint32_t prefix = base ? 512 : 0;
                    if (base) Adds(work.ReinterpretCast<int16_t>(), prev.ReinterpretCast<int16_t>(), int16_t(0), 512);
                    if (base && !Long)
                        Adds(work[prefix].ReinterpretCast<int16_t>(), allKeys[Window * i].ReinterpretCast<int16_t>(),
                             int16_t(0), Window);
                    PipeBarrier<PIPE_V>();
                    auto buf = base ? reinterpret_cast<__ubuf__ uint16_t*>(work.GetPhyAddr()) : keys;
                    uint32_t live = prefix + valid, scan = (live + 255) & ~255U;
                    if (live < scan) {
                        PadScan(buf + scan - 256, live % 256);
                        PipeBarrier<PIPE_V>();
                    }
                    auto state = reinterpret_cast<__ubuf__ uint32_t*>(tmp.GetPhyAddr());
                    Quantile<false>(buf, state, scan);
                    PipeBarrier<PIPE_V>();
                    Quantile<true>(buf, state, scan);
                    PipeBarrier<PIPE_V>();
                    auto stream = reinterpret_cast<__ubuf__ uint16_t*>(ids.GetPhyAddr());
                    SelectStable(buf, stream, scan, state);
                    PipeBarrier<PIPE_V>();
                    auto prior = reinterpret_cast<__ubuf__ uint16_t*>(prev.GetPhyAddr());
                    auto winners = reinterpret_cast<__ubuf__ uint16_t*>(next.GetPhyAddr());
                    const bool finalIds = Long && !partial && base && history <= base + Window;
                    if (finalIds)
                        FinalIds(stream, prior + wire::Slots, reinterpret_cast<__ubuf__ uint32_t*>(winners),
                                 base - prefix);
                    else if (!base)
                        Carry511<true>(buf, stream, prior, winners, origin);
                    else
                        Carry511<false>(buf, stream, prior, winners, origin + base - prefix);
                    PipeBarrier<PIPE_V>();
                    if (history <= base + Window) {
                        if (partial) {
                            GlobalTensor<uint16_t> shard;
                            shard.SetGlobalBuffer(partial + (Long ? wire::WaveListWords : storage::RowWords) * i);
                            Fence<HardEvent::V_MTE3>();
                            DataCopy(shard, next, 1024);
                            // Each row has its own carry; the caller drains MTE3
                            // before the shard barrier and UB reuse.
                            savedList[i] = 0;
                            continue;
                        }
                        if (!finalIds) {
                            Widen511(winners + 512, reinterpret_cast<__ubuf__ uint32_t*>(ids.GetPhyAddr()));
                            PipeBarrier<PIPE_V>();
                        }
                        Expand<true>(reinterpret_cast<__ubuf__ int32_t*>(dst.GetPhyAddr()),
                                     finalIds ? reinterpret_cast<__ubuf__ int32_t*>(winners)
                                              : reinterpret_cast<__ubuf__ int32_t*>(ids.GetPhyAddr()),
                                     2044, 4 * history, 2045 + (t + i) % 4);
                        Fence<HardEvent::V_MTE3>();
                        DataCopy(out[i * 2048], dst, 2048);
                        Fence<HardEvent::MTE3_V>();
                        savedList[i] = 0;
                    }
                    continue;
                }
            }
            if (single && valid <= 511) {
                ArithProgression<int32_t>(ids.ReinterpretCast<int32_t>(), 0, 1, 512);
            } else if (valid >= 768 || single) {
                uint32_t scan = (valid + 255) & ~255U;
                if (scan != valid) {
                    PadScan(keys + scan - 256, valid % 256);
                    PipeBarrier<PIPE_V>();
                }
                auto state = reinterpret_cast<__ubuf__ uint32_t*>(tmp.GetPhyAddr());
                Quantile<false>(keys, state, scan);
                PipeBarrier<PIPE_V>();
                Quantile<true>(keys, state, scan);
                if (single) {
                    PipeBarrier<PIPE_V>();
                    auto stream = reinterpret_cast<__ubuf__ uint16_t*>(selected);
                    SelectStable(keys, stream, scan, state);
                    PipeBarrier<PIPE_V>();
                    Widen511(stream, reinterpret_cast<__ubuf__ uint32_t*>(ids.GetPhyAddr()));
                } else {
                    Fence<HardEvent::V_S>();
                    auto words = tmp.ReinterpretCast<uint32_t>();
                    uint32_t threshold = words.GetValue(0) * 256 + words.GetValue(storage::LowWord);
                    Fence<HardEvent::S_V>();
                    Filter(keys, selected, state, scan, threshold);
                    Fence<HardEvent::V_S>();
                    uint32_t count = words.GetValue(0);
                    Fence<HardEvent::S_V>();
                    if (count >= 511 && count < valid) {
                        valid = count;
                        filtered = true;
                    }
                }
            }
            if (single) {
                PipeBarrier<PIPE_V>();
                uint32_t n = history < 511 ? history : 511;
                Expand<true>(reinterpret_cast<__ubuf__ int32_t*>(dst.GetPhyAddr()),
                             reinterpret_cast<__ubuf__ int32_t*>(ids.GetPhyAddr()), 4 * n, 4 * history,
                             4 * n + 1 + (t + i) % 4);
                Fence<HardEvent::V_MTE3>();
                DataCopy(out[i * 2048], dst, 2048);
                Fence<HardEvent::MTE3_V>();
                savedList[i] = 0;
                continue;
            }
            auto dstScores = reinterpret_cast<__ubuf__ float*>(scores.GetPhyAddr());
            auto dstIds = reinterpret_cast<__ubuf__ uint32_t*>(ids.GetPhyAddr());
            auto indices = reinterpret_cast<__ubuf__ uint16_t*>(selected);
            if (filtered)
                Collect<true>(keys, dstScores, dstIds, indices, valid, base);
            else {
                Collect<false>(keys, dstScores, dstIds, indices, valid, base);
                ArithProgression<int32_t>(ids.ReinterpretCast<int32_t>(), int32_t(base), 1, Window);
            }
            uint32_t size = (valid + 31) & ~31U;
            PipeBarrier<PIPE_V>();
            if (valid < size) {
                uint32_t aligned = (valid + 7) & ~7U;
                if (aligned < size) Duplicate(scores[aligned], -__builtin_inff(), size - aligned);
                if (valid < aligned) {
                    Fence<HardEvent::V_S>();
                    for (uint32_t j = valid; j < aligned; ++j) scores.SetValue(j, -__builtin_inff());
                    Fence<HardEvent::S_V>();
                }
            }
            PipeBarrier<PIPE_V>();
            Sort<float, true>(pairs, scores, ids, tmp, size / 32);
            PipeBarrier<PIPE_V>();
            if (!base && g + 128 >= end) {
                uint32_t n = history < 511 ? history : 511;
                Expand(reinterpret_cast<__ubuf__ int32_t*>(dst.GetPhyAddr()),
                       reinterpret_cast<__ubuf__ int32_t*>(order.GetPhyAddr()), 4 * n, 4 * history,
                       4 * n + 1 + (t + i) % 4);
                Fence<HardEvent::V_MTE3>();
                DataCopy(out[i * 2048], dst, 2048);
                Fence<HardEvent::MTE3_V>();
                savedList[i] = 0;
            } else if (!base) {
                Adds(order[saved], order, 0, size < 512 ? size * 2 : 1024);
            } else {
                MrgSort4Info info{};
                info.elementLengths[0] = 512;
                info.elementLengths[1] = size < 512 ? size : 512;
                info.validBit = 3;
                info.repeatTimes = 1;
                info.ifExhaustedSuspension = false;
                MrgSortSrcList<float> src;
                src.src1 = pairs[saved];
                src.src2 = pairs;
                src.src3 = pairs;
                src.src4 = pairs;
                // Consume the final merge directly before reusing its scratch.
                MrgSort<float>(tmp, src, info);
                PipeBarrier<PIPE_V>();
                if (g + 128 >= end) {
                    Expand(reinterpret_cast<__ubuf__ int32_t*>(dst.GetPhyAddr()),
                           reinterpret_cast<__ubuf__ int32_t*>(tmp.GetPhyAddr()), 2044, 4 * history,
                           2045 + (t + i) % 4);
                    Fence<HardEvent::V_MTE3>();
                    DataCopy(out[i * 2048], dst, 2048);
                    Fence<HardEvent::MTE3_V>();
                    savedList[i] = 0;
                } else
                    Adds(order[saved], tmp.ReinterpretCast<int32_t>(), 0, 1024);
            }
            PipeBarrier<PIPE_V>();
        }
        if constexpr (Long) {
            if (g + storage::Tile < end) WaitFlag<HardEvent::MTE2_V>(2);
        } else {
            Fence<HardEvent::V_MTE2>();
        }
    }
    for (uint32_t i = 0; i < Rows; ++i) {
        uint32_t history = (t + i) / 4, n = history < 511 ? history : 511;
        if (!savedList[i]) continue;
        Expand(reinterpret_cast<__ubuf__ int32_t*>(dst.GetPhyAddr()),
               reinterpret_cast<__ubuf__ int32_t*>(order[savedList[i]].GetPhyAddr()), 4 * n, 4 * history,
               4 * n + (t + i) % 4 + 1);
        Fence<HardEvent::V_MTE3>();
        DataCopy(out[i * 2048], dst, 2048);
        Fence<HardEvent::MTE3_V>();
    }
}
}  // namespace

__simd_vf__ inline void GatherMerge(__ubuf__ uint16_t* values, __ubuf__ uint16_t* list, __ubuf__ uint32_t* result)
{
    Reg::RegTensor<uint16_t> index, id, zero, a, b;
    Reg::Duplicate(zero, uint16_t(0));
    auto all = Reg::CreateMask<uint32_t, Reg::MaskPattern::ALL>();
    uint32_t left = 511;
    for (uint16_t j = 0; j < 512; j += 128) {
        auto live = Reg::UpdateMask<uint16_t>(left);
        Reg::LoadAlign(index, list + j);
        Reg::Gather(id, values, index, live);
        Reg::Interleave(a, b, id, zero);
        Reg::StoreAlign(result + j, reinterpret_cast<Reg::RegTensor<uint32_t>&>(a), all);
        Reg::StoreAlign(result + j + 64, reinterpret_cast<Reg::RegTensor<uint32_t>&>(b), all);
    }
}

__aicore__ inline bool MergeShards(__gm__ uint16_t* partial, GlobalTensor<int32_t> out, uint32_t t, uint32_t parts)
{
    GlobalTensor<uint16_t> src;
    src.SetGlobalBuffer(partial);
    using Layout = storage::MergeLayout<false>;
    LocalTensor<uint16_t> keys(TPosition::VECCALC, Layout::Keys::offset, Layout::pools),
        ids(TPosition::VECCALC, Layout::Ids::offset, Layout::pools);
    LocalTensor<uint16_t> stream(TPosition::VECCALC, Layout::List::offset, Layout::pools);
    LocalTensor<uint32_t> state(TPosition::VECCALC, Layout::State::offset, storage::StateWords),
        wide(TPosition::VECCALC, Layout::Wide::offset, wire::Slots);
    LocalTensor<int32_t> dst(TPosition::VECCALC, Layout::Output::offset, wire::FastTokens);
    DataCopyParams shards{uint16_t(parts), 32, 32, 0};
    DataCopy(keys, src, shards);
    DataCopy(ids, src[512], shards);
    Fence<HardEvent::MTE2_V>();
    // Each merge reads and overwrites only its own output row.
    auto k = reinterpret_cast<__ubuf__ uint16_t*>(keys.GetPhyAddr());
    auto s = reinterpret_cast<__ubuf__ uint32_t*>(state.GetPhyAddr());
    auto list = reinterpret_cast<__ubuf__ uint16_t*>(stream.GetPhyAddr());
    auto values = reinterpret_cast<__ubuf__ uint16_t*>(ids.GetPhyAddr());
    Quantile<false>(k, s, 512 * parts);
    PipeBarrier<PIPE_V>();
    Quantile<true>(k, s, 512 * parts);
    PipeBarrier<PIPE_V>();
    SelectStable(k, list, 512 * parts, s);
    PipeBarrier<PIPE_V>();
    GatherMerge(values, list, reinterpret_cast<__ubuf__ uint32_t*>(wide.GetPhyAddr()));
    PipeBarrier<PIPE_V>();
    Expand<true>(reinterpret_cast<__ubuf__ int32_t*>(dst.GetPhyAddr()),
                 reinterpret_cast<__ubuf__ int32_t*>(wide.GetPhyAddr()), 2044, t / 4 * 4, 2045 + t % 4);
    Fence<HardEvent::V_MTE3>();
    // Carry511 clears the final key. Read the DMA copy after vector work
    // so the error check doesn't stall threshold selection.
    Fence<HardEvent::MTE2_S>();
    uint16_t error = keys.GetValue(511) | keys.GetValue(1023);
    if (parts >= 3) error |= keys.GetValue(1535);
    if (parts == 4) error |= keys.GetValue(2047);
    if (error) return false;
    DataCopy(out, dst, 2048);
    Fence<HardEvent::MTE3_V>();
    return true;
}

#include "pool_key_indexer_general.h"
// No local CDF or ID gather for short PA. Positions in the contiguous
// stream already are logical IDs; key zero is reserved for a failed shard.
__aicore__ inline bool MergeRaw(__gm__ uint16_t* raw, GlobalTensor<int32_t> out, uint32_t pos, uint32_t stride,
                                uint32_t parts)
{
    GlobalTensor<uint16_t> src;
    src.SetGlobalBuffer(raw);
    using Layout = storage::MergeLayout<true>;
    LocalTensor<uint16_t> keys(TPosition::VECCALC, Layout::Keys::offset, Layout::pools),
        list(TPosition::VECCALC, Layout::List::offset, Layout::pools);
    LocalTensor<uint32_t> state(TPosition::VECCALC, Layout::State::offset, storage::StateWords),
        wide(TPosition::VECCALC, Layout::Wide::offset, wire::Slots);
    LocalTensor<int32_t> dst(TPosition::VECCALC, Layout::Output::offset, wire::FastTokens);
    uint32_t n = pos / 4, scan = (n + 255) & ~255U;
    DataCopy(keys, src, scan);
    Fence<HardEvent::MTE2_V>();
    using pki_general::Ptr;
    if (n < scan) {
        PadScan(Ptr(keys) + scan - 256, n % 256);
        PipeBarrier<PIPE_V>();
    }
    Quantile<false>(Ptr(keys), Ptr(state), scan);
    PipeBarrier<PIPE_V>();
    Quantile<true>(Ptr(keys), Ptr(state), scan);
    PipeBarrier<PIPE_V>();
    SelectStable(Ptr(keys), Ptr(list), scan, Ptr(state));
    PipeBarrier<PIPE_V>();
    Widen511(Ptr(list), Ptr(wide));
    PipeBarrier<PIPE_V>();
    Expand<true>(Ptr(dst), reinterpret_cast<__ubuf__ int32_t*>(Ptr(wide)), 2044, n * 4, 2045 + pos % 4);
    Fence<HardEvent::MTE2_S>();
    bool failed = false;
    for (uint32_t i = 0; i < parts; ++i) failed |= keys.GetValue(i * stride) == 0;
    Fence<HardEvent::V_MTE3>();
    if (failed) return false;
    DataCopy(out, dst, 2048);
    Fence<HardEvent::MTE3_V>();
    return true;
}
__aicore__ inline void PageError(__gm__ int32_t* status, GM_ADDR indices, uint32_t row, uint32_t count,
                                 int32_t code = -3)
{
    if ASCEND_IS_AIV {
        if (!GetSubBlockIdx()) status[0] = code;
        auto dst = reinterpret_cast<__gm__ int32_t*>(indices);
        for (uint32_t i = GetSubBlockIdx(); i < count; i += 2) {
            dst[(row + i) * 2048] = -1;
            for (uint32_t j = 1; j < 2048; ++j) dst[(row + i) * 2048 + j] = -1;
        }
    }
}
extern "C" __global__ __aicore__ void hy4_pool_key_indexer(GM_ADDR query, GM_ADDR pool_key, GM_ADDR weights,
                                                          GM_ADDR q_descale, GM_ADDR k_descale, GM_ADDR block_table,
                                                          GM_ADDR metadata, GM_ADDR indices, GM_ADDR status,
                                                          GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    REGISTER_TILING_DEFAULT(PkiTiling);
    GET_TILING_DATA_WITH_STRUCT(PkiTiling, t, tiling);
    auto header = reinterpret_cast<__gm__ uint32_t*>(metadata);
    auto slot = reinterpret_cast<__gm__ int32_t*>(status) + 16 * (GetBlockIdx() / GetTaskRation());
    if ASCEND_IS_AIV {
        if (!GetSubBlockIdx()) {
#pragma unroll
            for (uint32_t i = 0; i < 8; ++i) reinterpret_cast<__gm__ uint64_t*>(slot)[i] = 0;
        }
    }
    if (TILING_KEY_IS(1)) {
        pki_general::Run(t, query, pool_key, weights, q_descale, k_descale, block_table, header, indices, slot);
        return;
    }
    if (!TILING_KEY_IS(0)) return;
    const bool largeBatch = t.batches == wire::LargeBatch;
    if (header[wire::Version] != wire::FastVersion || header[wire::Status] || header[wire::Batches] != t.batches ||
        (t.batches == 1 ? (header[wire::PrefillTag] != wire::DynamicTag || header[wire::RowsLow] > t.rows ||
                           (header[wire::PrefillRowLimit] && header[wire::PrefillRowLimit] != t.rows) ||
                           header[wire::HeaderWords + wire::FastPools] > t.capacity ||
                           (header[wire::PrefillCapacity] && header[wire::PrefillCapacity] != t.capacity + 1))
                        : header[largeBatch ? wire::LargeCapacity : wire::DecodeCapacity] > t.capacity + 1)) {
        pki_general::Run(t, query, pool_key, weights, q_descale, k_descale, block_table,
                         reinterpret_cast<__gm__ uint32_t*>(metadata), indices, slot);
        return;
    }
    uint32_t core = GetBlockIdx() / GetTaskRation();
    GlobalTensor<F8> q, k;
    GlobalTensor<float> ks;
    GlobalTensor<int32_t> out;
    q.SetGlobalBuffer(reinterpret_cast<__gm__ F8*>(query));
    k.SetGlobalBuffer(reinterpret_cast<__gm__ F8*>(pool_key));
    ks.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(k_descale));
    out.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(indices));
    // Specialized plan: header, batches, per-core prefixes and eight-word tasks.
    auto plan = reinterpret_cast<__gm__ uint32_t*>(metadata);
    auto tasks = plan + (largeBatch ? wire::LargeTasks : wire::TaskBase);
    auto batches = plan + wire::HeaderWords;
    bool pa = t.batches != 1;
    if (pa && plan[wire::RowTile] == wire::DecodeRows && plan[wire::Tasks] == wire::CoreGroups &&
        plan[wire::Cores] == wire::CoreGroups) {
        // One 8192-byte row holds up to four 2048-byte shard lists.
        auto scratch = reinterpret_cast<__gm__ uint16_t*>(indices);
        auto job = tasks + core * wire::TaskWords;
        uint32_t batchId = job[wire::Request], stride = job[wire::PoolStride], lo = job[wire::ShardBegin],
                 hi = job[wire::ShardEnd];
        uint32_t parts = job[wire::Shards], mergeRow = job[wire::MergeRow], shard = job[wire::ShardId];
        auto batch = batches + wire::BatchWords * batchId;
        uint32_t pools = batch[wire::FastPools], start = batch[wire::FastStart];
        bool active = shard < parts;
        auto pages = reinterpret_cast<__gm__ int32_t*>(block_table) + batchId * t.width;
        uint32_t row = wire::DecodeRows * batchId;
        bool failed = false;
        if (active) {
            uint32_t bad =
                pools > t.capacity || hi > pools || hi <= lo || start > 4 * pools || start + 6 - 4 * pools > 3;
            uint32_t count = bad ? 0 : ((shard + 1 == parts ? pools : hi) - lo + t.block - 1) / t.block;
            if (!bad) pages += lo / t.block;
#pragma unroll 8
            for (uint32_t j = 0; j < count; ++j) bad |= uint32_t(pages[j]) >= t.pages;
            bad |= batch[wire::FastRows] != wire::DecodeRows || batch[wire::QueryLow] != row;
            failed = bad;
            active = !bad;
        }
        if ASCEND_IS_AIC {
            if (active) Cube<3>(q[row * 2048], k, pages, hi - lo, 0, t.block);
        } else {
            uint32_t sub = 3 * GetSubBlockIdx();
            auto raw = job[wire::RawKeys] ? reinterpret_cast<__gm__ uint16_t*>(GetUserWorkspace(workspace)) +
                                                row * wire::RawPoolsPerRow
                                          : nullptr;
            if (active)
                Vector<3>(reinterpret_cast<__gm__ float*>(weights) + (row + sub) * 16,
                          reinterpret_cast<__gm__ float*>(q_descale) + (row + sub) * 16, ks, pages, hi - lo,
                          start + sub - 4 * lo, out[(row + sub) * 2048],
                          parts > 1 && !raw ? scratch + (row + sub) * 4096 + shard * 1024 : nullptr, lo,
                          raw ? raw + sub * wire::RawPoolsPerRow + lo : nullptr, t.block);
            if (failed && parts > 1) {
                for (uint32_t r = sub; r < sub + 3; ++r) {
                    if (raw) {
                        raw[r * wire::RawPoolsPerRow + lo] = 0;
                        continue;
                    }
                    auto dst = scratch + (row + r) * 4096 + shard * 1024;
                    for (uint32_t i = 0; i < 1024; ++i) dst[i] = 65535;
                }
                DataCacheCleanAndInvalid<int32_t, CacheLine::ENTIRE_DATA_CACHE, DcciDst::CACHELINE_OUT>(out);
            }
            PipeBarrier<PIPE_ALL>();
            SyncAll<true>();
            if (failed && parts == 1) PageError(slot, indices, row, 6);
            // Two shards have four AIVs for six rows; the first pair owns rows 4/5 too.
            for (; (active || failed) && mergeRow < 6; mergeRow += parts * wire::DecodeTile) {
                uint32_t r = mergeRow + GetSubBlockIdx();
                auto partial = scratch + (row + r) * 4096;
                bool good =
                    raw ? MergeRaw(raw + r * wire::RawPoolsPerRow, out[(row + r) * 2048], start + r, stride, parts)
                        : MergeShards(partial, out[(row + r) * 2048], start + r, parts);
                if (!good) PageError(slot, indices, row + mergeRow, 2);
                // B16 reuses the merge arena for a second row. Drain the previous
                // vector reads and output DMA before MTE2 replaces its inputs.
                if (parts == 2 && mergeRow == 0) PipeBarrier<PIPE_ALL>();
            }
        }
        return;
    }
    const uint32_t activeRows = pa ? t.rows : plan[wire::RowsLow];
    uint32_t tile = pa ? wire::DecodeTile : plan[wire::RowTile];
    if (!pa) {
        const uint32_t parts = plan[wire::WaveParts];
        if (parts) {
            const uint32_t group = core / parts, part = core % parts;
            const uint32_t row = group * wire::LaunchRows;
            const uint32_t start = batches[wire::FastStart] + row;
            const uint32_t end = (start + wire::LaunchRows - 1) / wire::PoolTokens;
            const uint32_t stride = end / (parts * storage::Tile) * storage::Tile;
            const uint32_t lo = part * stride, size = part + 1 == parts ? end - lo : stride;
            auto lists = reinterpret_cast<__gm__ uint16_t*>(GetUserWorkspace(workspace));
            if (row < plan[wire::WaveRows]) {
                if ASCEND_IS_AIC {
                    Cube<4>(q[row * 2048], k[uint64_t(lo) * storage::Dimension], nullptr, size);
                } else {
                    const uint32_t sub = GetSubBlockIdx() * 4;
                    Vector<4, true>(reinterpret_cast<__gm__ float*>(weights) + (row + sub) * 16,
                                    reinterpret_cast<__gm__ float*>(q_descale) + (row + sub) * 16, ks[lo], nullptr,
                                    size, start + sub - lo * wire::PoolTokens, out[(row + sub) * wire::FastTokens],
                                    lists + (core * wire::LaunchRows + sub) * wire::WaveListWords, lo);
                }
            }
            if ASCEND_IS_AIV {
                PipeBarrier<PIPE_ALL>();
                SyncAll<true>();
                const uint32_t mergeRow = 2 * core + GetSubBlockIdx();
                if (mergeRow < plan[wire::WaveRows]) {
                    pki_general::Selector sel;
                    GlobalTensor<uint16_t> src;
                    src.SetGlobalBuffer(lists + ((mergeRow / wire::LaunchRows) * parts * wire::LaunchRows +
                                                 mergeRow % wire::LaunchRows) *
                                                    wire::WaveListWords);
                    for (uint32_t i = 0; i < parts; ++i) {
                        const auto offset = i * wire::LaunchRows * wire::WaveListWords;
                        DataCopy(sel.keys[i * wire::Slots], src[offset], wire::Slots);
                        DataCopy(sel.ids[i * wire::Slots], src[offset + wire::Slots], wire::Slots);
                    }
                    Fence<HardEvent::MTE2_V>();
                    sel.Select(parts * wire::Slots, wire::Slots - 1);
                    sel.Write(out[mergeRow * wire::FastTokens], wire::FastTokens, wire::PoolTokens,
                              batches[wire::FastStart] + mergeRow, true);
                }
                PipeBarrier<PIPE_ALL>();
            }
        }
        // The final incomplete launch has no padded Q storage. One group
        // per row uses the bounded single-row path. Idle AIVs pad physical rows.
        if ASCEND_IS_AIV {
            if (activeRows < t.rows) {
                LocalTensor<int32_t> padding(TPosition::VECCALC, 0, wire::FastTokens);
                Duplicate(padding, int32_t(-1), wire::FastTokens);
                Fence<HardEvent::V_MTE3>();
                for (uint32_t row = activeRows + 2 * core + GetSubBlockIdx(); row < t.rows; row += 2 * wire::CoreGroups)
                    DataCopy(out[row * wire::FastTokens], padding, wire::FastTokens);
                PipeBarrier<PIPE_ALL>();
            }
        }
        if (core < activeRows % wire::LaunchRows) {
            uint32_t row = activeRows / wire::LaunchRows * wire::LaunchRows + core;
            uint32_t pos = batches[wire::FastStart] + row, history = pos / wire::PoolTokens;
            if ASCEND_IS_AIC {
                if (history >= wire::Slots) Cube<2, true>(q[row * 2048], k, nullptr, history, wire::FastHeads);
            } else {
                if (!GetSubBlockIdx()) {
                    pki_general::Selector sel;
                    GlobalTensor<float> w, scale;
                    w.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(weights));
                    scale.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(q_descale));
                    if (history >= wire::Slots)
                        pki_general::VectorRow(sel, w[row * 16], scale[row * 16], ks, nullptr, t.block, 16, 0, history,
                                               wire::Slots - 1);
                    sel.Write(out[row * wire::FastTokens], wire::FastTokens, wire::PoolTokens, pos, true);
                }
            }
        }
    }
    if (plan[wire::Cores] != (pa ? wire::DecodeCores : wire::CoreGroups) || plan[wire::Tasks] > wire::MaxTasks ||
        plan[wire::Merges] || plan[wire::TaskLimit] != wire::MaxTasks || plan[wire::MergeLimit] ||
        plan[wire::PartialLow] || plan[wire::PartialHigh] || plan[wire::RowsLow] != activeRows * t.batches ||
        plan[wire::RowsHigh] || plan[wire::RowTile] != tile || plan[wire::PoolTile] != wire::TilePools ||
        core >= plan[wire::Cores])
        return;
    auto prefixes = plan + wire::PrefixBase;
    uint32_t first = prefixes[core], limit = prefixes[core + 1];
    if (first >= limit || limit > plan[wire::Tasks] || limit - first > (pa ? 1 : wire::MaxTasks / wire::CoreGroups))
        return;
    uint32_t b = tasks[wire::TaskWords * first + wire::Request];
    if (b >= t.batches) return;
    auto batch = batches + wire::BatchWords * b;
    uint32_t pools = batch[wire::FastPools], start = batch[wire::FastStart];
    if (batch[wire::QueryLow] != b * t.rows || batch[wire::QueryHigh] || batch[wire::FastRows] != activeRows ||
        batch[wire::Splits] != 1 || (!pa && pools > t.capacity) || start > 4 * pools + 3 ||
        start + activeRows < 4 * pools || start + activeRows > 4 * pools + 3)
        return;
    auto pages = pa ? reinterpret_cast<__gm__ int32_t*>(block_table) + b * t.width : nullptr;
    if (pages) {
        uint32_t invalid = pools > t.capacity;
        uint32_t count = invalid ? 0 : (pools + t.block - 1) / t.block;
#pragma unroll 8
        for (uint32_t j = 0; j < count; ++j) invalid |= uint32_t(pages[j]) >= t.pages;
        if (invalid) {
            PageError(slot, indices, b * wire::DecodeRows + tasks[wire::TaskWords * first + wire::BeginRow],
                      wire::DecodeTile);
            return;
        }
    }
    for (uint32_t slot = first; slot < limit; ++slot) {
        auto task = tasks + wire::TaskWords * slot;
        uint32_t begin = task[wire::BeginRow], count = task[wire::RowCount];
        uint32_t step = pa ? wire::DecodeTile : wire::LaunchRows;
        uint32_t stride = pa ? step : step * wire::CoreGroups;
        if (!count || count > tile || count % step || begin % step || task[wire::Request] != b ||
            begin + (count / step - 1) * stride + step > activeRows || task[wire::BeginPool] || task[wire::Split] ||
            task[wire::Merge] != UINT32_MAX)
            return;
        for (uint32_t launch = 0; launch < count / step; ++launch) {
            uint32_t r = begin + launch * stride;
            uint32_t row = batch[wire::QueryLow] + r, end = (start + r + step - 1) / wire::PoolTokens;
            if ASCEND_IS_AIC {
                if (pa)
                    Cube<1>(q[row * 2048], k, pages, end, 0, t.block);
                else
                    Cube<4>(q[row * 2048], k, nullptr, end);
            } else {
                uint32_t sub = GetSubBlockIdx() * (step / 2);
                auto w = reinterpret_cast<__gm__ float*>(weights) + (row + sub) * 16;
                auto qs = reinterpret_cast<__gm__ float*>(q_descale) + (row + sub) * 16;
                if (pa)
                    Vector<1>(w, qs, ks, pages, end, start + r + sub, out[(row + sub) * 2048], nullptr, 0, nullptr,
                              t.block);
                else if ((task[wire::Reserved] >> (launch * wire::StrategyBits)) & 3U)
                    Vector<4, true>(w, qs, ks, nullptr, end, start + r + sub, out[(row + sub) * 2048]);
                else
                    Vector<4>(w, qs, ks, nullptr, end, start + r + sub, out[(row + sub) * 2048]);
            }
        }
    }
}
