// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// Licensed under CANN Open Software License Agreement Version 2.0.
#pragma once

namespace pki_general {
using namespace AscendC;

using Layout = storage::General;
constexpr uint32_t Window = Layout::window, MaxKeep = Layout::keepPitch;
template <class T>
__aicore__ inline __ubuf__ T* Ptr(LocalTensor<T> x)
{
    return reinterpret_cast<__ubuf__ T*>(x.GetPhyAddr());
}

__simd_vf__ inline void Pick(__ubuf__ uint16_t* keys, __ubuf__ uint16_t* ids, __ubuf__ uint16_t* list,
                             __ubuf__ uint16_t* out, uint16_t keep)
{
    auto all = Reg::CreateMask<uint16_t, Reg::MaskPattern::ALL>();
    Reg::RegTensor<uint16_t> idx, x, y, zero;
    Reg::Duplicate(zero, uint16_t(0));
    uint32_t left = keep;
    for (uint16_t j = 0; j < keep; j += 128) {
        auto active = Reg::UpdateMask<uint16_t>(left);
        Reg::LoadAlign(idx, list + j);
        Reg::Gather(x, keys, idx, active);
        Reg::Gather(y, ids, idx, active);
        Reg::Select(x, x, zero, active);
        Reg::StoreAlign(out + j, x, all);
        Reg::StoreAlign(out + MaxKeep + j, y, all);
    }
}

// ceil(2^18/P) has error <1/128 over [0,2047], so this integer
// quotient is exact even for non-power-of-two pool sizes.
__simd_vf__ inline void Emit(__ubuf__ int32_t* dst, __ubuf__ int32_t* ids, int32_t p, int32_t inv, int32_t count,
                             int32_t delta, int32_t end, uint16_t n)
{
    auto m = Reg::CreateMask<int32_t, Reg::MaskPattern::ALL>();
    Reg::RegTensor<int32_t> lane, group, id, x, pad, last;
    Reg::Arange(lane, int32_t(0));
    Reg::Duplicate(pad, int32_t(-1), m);
    for (uint16_t j = 0; j < n; j += 64) {
        Reg::MaskReg before, valid;
        Reg::Compares<int32_t, CMPMODE::LT>(before, lane, count, m);
        Reg::Compares<int32_t, CMPMODE::LT>(valid, lane, end, m);
        Reg::Muls(group, lane, inv, m);
        Reg::ShiftRights(group, group, int16_t(18), m);
        Reg::Gather(id, ids, reinterpret_cast<Reg::RegTensor<uint32_t>&>(group), before);
        Reg::Sub(x, id, group, m);
        Reg::Muls(x, x, p, m);
        Reg::Add(x, x, lane, m);
        Reg::Adds(last, lane, delta, m);
        Reg::Select(x, x, last, before);
        Reg::Select(x, x, pad, valid);
        Reg::StoreAlign(dst + j, x, m);
        Reg::Adds(lane, lane, int32_t(64), m);
    }
}

struct Selector {
    // keys and ids are parallel arrays. list indexes them; keep holds two
    // planes (keys then logical pool IDs) carried into the next window.
    LocalTensor<uint16_t> keys{TPosition::VECCALC, Layout::Keys::offset, Layout::Keys::count};
    LocalTensor<uint16_t> ids{TPosition::VECCALC, Layout::Ids::offset, Layout::Ids::count};
    LocalTensor<uint16_t> list{TPosition::VECCALC, Layout::List::offset, Layout::List::count};
    LocalTensor<uint16_t> keep{TPosition::VECCALC, Layout::Keep::offset, Layout::Keep::count};
    LocalTensor<uint32_t> state{TPosition::VECCALC, Layout::State::offset, Layout::State::count};
    LocalTensor<uint32_t> wide{TPosition::VECCALC, Layout::Wide::offset, Layout::Wide::count};
    LocalTensor<int32_t> dst{TPosition::VECCALC, Layout::Output::offset, Layout::Output::count};

    __aicore__ inline void Select(uint32_t live, uint32_t budget)
    {
        uint32_t scan = (live + storage::ScanKeys - 1) & ~(storage::ScanKeys - 1);
        if (live < scan) {
            PipeBarrier<PIPE_V>();
            PadScan(Ptr(keys) + scan - storage::ScanKeys, live % storage::ScanKeys);
        }
        PipeBarrier<PIPE_V>();
        Quantile<false>(Ptr(keys), Ptr(state), scan, budget);
        PipeBarrier<PIPE_V>();
        Quantile<true>(Ptr(keys), Ptr(state), scan);
        PipeBarrier<PIPE_V>();
        SelectStable(Ptr(keys), Ptr(list), scan, Ptr(state));
        PipeBarrier<PIPE_V>();
        Pick(Ptr(keys), Ptr(ids), Ptr(list), Ptr(keep), budget);
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void Write(GlobalTensor<int32_t> out, uint32_t top, uint32_t p, uint32_t pos, bool valid)
    {
        uint32_t count = 0, delta = 0, end = 0;
        if (valid) {
            uint32_t budget = top / p - 1;
            if (pos / p > budget) {
                Widen511(Ptr(keep) + MaxKeep, Ptr(wide), budget);
                PipeBarrier<PIPE_V>();
                count = budget * p;
                delta = pos - pos % p - count;
            }
            end = pos + 1 - delta;
        }
        Emit(Ptr(dst), reinterpret_cast<__ubuf__ int32_t*>(Ptr(wide)), p, (262144 + p - 1) / p, count, delta, end, top);
        Fence<HardEvent::V_MTE3>();
        DataCopy(out, dst, top);
        Fence<HardEvent::MTE3_V>();
    }

    __aicore__ inline void Merge(GlobalTensor<uint16_t> src, uint32_t parts, uint32_t stride, uint32_t budget)
    {
        for (uint32_t i = 0; i < parts; ++i) {
            DataCopy(keys[i * stride], src[2 * i * stride], stride);
            DataCopy(ids[i * stride], src[(2 * i + 1) * stride], stride);
        }
        Fence<HardEvent::MTE2_V>();
        Select(parts * stride, budget);
    }
};

__aicore__ inline void CopyFloats(LocalTensor<float> dst, GlobalTensor<float> src, uint32_t n)
{
    DataCopyExtParams copy{1, n * 4, 0, 0, 0};
    DataCopyPadExtParams<float> pad{};
    DataCopyPad(dst, src, copy, pad);
}

template <bool Pair = false>
__aicore__ inline void VectorRow(Selector& sel, GlobalTensor<float> w, GlobalTensor<float> qs, GlobalTensor<float> ks,
                                 __gm__ int32_t* pages, uint32_t page, uint32_t heads, uint32_t origin, uint32_t n,
                                 uint32_t budget, uint32_t visible = 0)
{
    LocalTensor<float> params(TPosition::VECCALC, Layout::Params::offset, Layout::Params::count);
    LocalTensor<float> scales(TPosition::VECCALC, Layout::Scales::offset, Layout::Scales::count);
    CrossCoreSetFlag<4, PIPE_V>(0);
    CrossCoreSetFlag<4, PIPE_V>(1);
    CopyFloats(params, w, heads);
    CopyFloats(params[Layout::headPitch], qs, heads);
    Fence<HardEvent::MTE2_V>();
    Mul(params, params, params[Layout::headPitch], Layout::headPitch);
    PipeBarrier<PIPE_V>();
    uint32_t prefix = 0;
    for (uint32_t base = 0; base < n; base += Window) {
        uint32_t size = n - base < Window ? n - base : Window;
        if (base) {
            prefix = (budget + 127) & ~127U;
            Adds(sel.keys.ReinterpretCast<int16_t>(), sel.keep.ReinterpretCast<int16_t>(), int16_t(0), prefix);
            Adds(sel.ids.ReinterpretCast<int16_t>(), sel.keep[MaxKeep].ReinterpretCast<int16_t>(), int16_t(0), prefix);
            Fence<HardEvent::V_MTE2>();
        }
        ArithProgression<int16_t>(sel.ids[prefix].ReinterpretCast<int16_t>(), int16_t(origin + base), int16_t(1),
                                  (size + 127) & ~127U);
        if (!pages) {
            CopyFloats(scales, ks[origin + base], size);
            Fence<HardEvent::MTE2_V>();
        }
        for (uint32_t j = 0; j < size; j += 128) {
            uint16_t slot = (j / 128) & 1;
            if (pages) {
                for (uint32_t x = j; x < j + 128 && x < size;) {
                    uint32_t col = origin + base + x, off = col % page;
                    uint32_t len = size - x < j + 128 - x ? size - x : j + 128 - x;
                    if (len > page - off) len = page - off;
                    CopyFloats(scales[x], ks[uint64_t(pages[col / page]) * page + off], len);
                    x += len;
                }
                Fence<HardEvent::MTE2_V>();
            }
            constexpr uint32_t elements = storage::CubeLayout<2, !Pair>::dots;
            LocalTensor<float> dots(TPosition::VECCALC, slot * sizeof(float) * elements, elements);
            CrossCoreWaitFlag<4, PIPE_V>(slot);
            auto dst = Ptr(sel.keys) + prefix + j;
#define SCORE(H) Score128<1, Window, H>(dst, Ptr(dots), Ptr(params), Ptr(scales) + j)
            if (heads == 4)
                SCORE(4);
            else if (heads == 8)
                SCORE(8);
            else if (heads == 16)
                SCORE(16);
            else if (heads == 32)
                SCORE(32);
            else
                SCORE(64);
#undef SCORE
            CrossCoreSetFlag<4, PIPE_V>(slot);
        }
        if constexpr (Pair) {
            if (visible > base) sel.Select(prefix + (visible - base < size ? visible - base : size), budget);
        } else
            sel.Select(prefix + size, budget);
    }
    PipeBarrier<PIPE_ALL>();
}

template <class T>
__aicore__ inline void Run(const T& t, GM_ADDR q, GM_ADDR k, GM_ADDR weights, GM_ADDR qs, GM_ADDR ks, GM_ADDR table,
                           __gm__ uint32_t* plan, GM_ADDR indices, __gm__ int32_t* status)
{
    bool packed = t.mode & wire::ModePacked, pa = t.mode & wire::ModePaged;
    uint32_t p = t.mode & wire::PoolMask, budget = t.topk / p - 1;
    uint32_t total = packed ? t.rows : t.batches * t.rows;
    uint32_t batches = plan[wire::Batches], capacity = t.emptyKey ? 0 : t.capacity;
    // A fast decode plan includes fallback jobs for page sizes other than 16.
    bool decode = plan[wire::Version] == wire::FastVersion && t.mode == wire::DecodeMode &&
                  t.heads == wire::FastHeads && (t.batches == wire::DecodeBatch || t.batches == wire::LargeBatch) &&
                  t.rows == wire::DecodeRows && t.topk == wire::FastTokens;
    const auto flags = plan[wire::Flags];
    // Equal BSND and PA storage shapes cannot be disambiguated on the host.
    const bool tableMismatch =
        !plan[wire::Status] && ((plan[wire::Version] == wire::GeneralVersion && bool(flags & wire::Paged) != pa) ||
                                (plan[wire::Version] == wire::FastVersion && (batches != 1) != pa));
    const auto expected = (p << wire::PoolShift) | ((budget + 1) << wire::SlotShift);
    bool valid =
        !plan[wire::Status] && batches && batches <= wire::MaxBatch && ((packed && !pa) || batches == t.batches) &&
        (decode || (plan[wire::Version] == wire::GeneralVersion && plan[wire::Heads] == t.heads &&
                    (flags >> wire::PoolShift) == (expected >> wire::PoolShift) &&
                    bool(flags & wire::Packed) == packed && bool(flags & wire::Paged) == pa &&
                    (!packed || (plan[wire::TotalRows] == total && (pa || plan[wire::TotalPools] == capacity)))));
    const auto rowLimit = plan[wire::RowLimit], poolLimit = plan[wire::PoolLimitPlusOne];
    bool stale = decode
                     ? plan[t.batches == wire::LargeBatch ? wire::LargeCapacity : wire::DecodeCapacity] > capacity + 1
                     : ((!packed && rowLimit && rowLimit != t.rows) ||
                        (pa ? poolLimit > capacity + 1 : (!packed && poolLimit && poolLimit != capacity + 1)));
    const uint32_t rowsField = decode ? uint32_t(wire::FastRows) : uint32_t(wire::Rows);
    const uint32_t poolsField = decode ? uint32_t(wire::FastPools) : uint32_t(wire::Pools);
    const uint32_t startField = decode ? uint32_t(wire::FastStart) : uint32_t(wire::StartToken);
    if (valid) {
        for (uint32_t b = 0; b < batches; ++b) {
            auto d = plan + wire::HeaderWords + wire::BatchWords * b;
            uint32_t rows = d[rowsField], pools = d[poolsField];
            stale |= rows > t.rows || pools > capacity;
            if (packed) stale |= d[wire::QueryBase] > total - rows || (!pa && d[wire::KeyBase] > capacity - pools);
        }
        valid &= !stale;
    }
    GlobalTensor<F8> query, key;
    GlobalTensor<float> w, dq, dk;
    GlobalTensor<int32_t> output;
    query.SetGlobalBuffer(reinterpret_cast<__gm__ F8*>(q));
    key.SetGlobalBuffer(reinterpret_cast<__gm__ F8*>(k));
    w.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(weights));
    dq.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(qs));
    dk.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(ks));
    output.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(indices));
    uint32_t core = GetBlockIdx() / GetTaskRation();
    auto job = plan + wire::JobBase + wire::JobWords * core;
    uint32_t advance = plan[wire::RowAdvance];
    bool pair = advance == 2 * wire::CoreGroups;
    valid &= advance == wire::CoreGroups || (pair && !packed && !pa && !(t.rows & 1) && t.heads <= wire::MaxPairHeads);
    Selector sel;
    if (!valid) {
        // No executable plan: poison output only, never schedule compute.
        if ASCEND_IS_AIV {
            if (!GetSubBlockIdx()) {
                status[0] = tableMismatch ? -5 : (stale && !plan[wire::Status] ? -4 : -2);
                for (uint32_t r = core; r < total; r += wire::CoreGroups)
                    sel.Write(output[uint64_t(r) * t.topk], t.topk, p, 0, false);
            }
        }
        return;
    }
    uint32_t first = job[wire::FirstRow], part = job[wire::Part], b = 0;
    uint32_t merge = 0, mergePos = 0, stride = 0;
    GlobalTensor<uint16_t> partial;
    uint32_t sub = 0;
    if ASCEND_IS_AIV {
        if (pair)
            sub = GetSubBlockIdx();
        else if (GetSubBlockIdx())
            first = total;
    }
    for (uint32_t row = first; row < total; row += advance) {
        if (!packed) b = row / t.rows;
        auto doc = plan + wire::HeaderWords + wire::BatchWords * b;
        if (packed && valid) {
            while (b + 1 < batches && row >= doc[wire::BatchWords + wire::QueryBase]) {
                ++b;
                doc += wire::BatchWords;
            }
        }
        uint32_t j = row - (packed ? doc[wire::QueryBase] : b * t.rows);
        uint32_t pos = doc[startField] + j, history = pos / p, pools = doc[poolsField];
        uint64_t base = pa ? 0 : (packed ? doc[wire::KeyBase] : uint64_t(b) * t.block);
        const auto activeRows = doc[rowsField];
        const auto endToken = doc[startField] + activeRows;
        bool ok = valid && pools <= wire::MaxPools && pools <= t.capacity &&
                  (decode || (j < activeRows && activeRows <= wire::MaxRows && endToken >= pools * p &&
                              endToken < pools * p + p)) &&
                  history <= pools && (pa || !packed || base + history <= t.block);
        uint32_t parts = decode ? 1 : doc[wire::Parts], step = decode ? 0 : doc[wire::ShardPools];
        stride = decode ? 0 : doc[wire::ListStride];
        auto pages = pa ? reinterpret_cast<__gm__ int32_t*>(table) + b * t.width : nullptr;
        if (ok && pa) {
            for (uint32_t m = 0; m < (pools + t.block - 1) / t.block; ++m) ok &= uint32_t(pages[m]) < t.pages;
        }
        uint32_t lo = part * step, n = part + 1 == parts ? history - lo : step;
        uint64_t a = uint64_t(row) * t.heads, offset = uint64_t(row) * t.topk;
        if (pair) {
            uint32_t longer = (pos + 1) / p;
            bool both = ok && j + 1 < activeRows && longer <= pools && history > budget;
            if (both) {
                if ASCEND_IS_AIC {
                    Cube<2, false, true>(query[a * 128], key[base * 128], nullptr, longer, t.heads);
                } else {
                    a += sub * t.heads;
                    VectorRow<true>(sel, w[a], dq[a], dk[base], nullptr, t.block, t.heads, 0, longer, budget,
                                    (pos + sub) / p);
                    sel.Write(output[offset + sub * t.topk], t.topk, p, pos + sub, true);
                }
                continue;
            }
            // A short, stale or direct pair cannot enter the shared handoff.
            if ASCEND_IS_AIV {
                if (sub) continue;
            }
            for (uint32_t r = 0; r < 2; ++r) {
                bool active = ok && j + r < activeRows;
                if (active && (pos + r) / p > budget) {
                    if ASCEND_IS_AIC {
                        Cube<2, true>(query[(a + r * t.heads) * 128], key[base * 128], nullptr, (pos + r) / p, t.heads);
                    } else {
                        VectorRow(sel, w[a + r * t.heads], dq[a + r * t.heads], dk[base], nullptr, t.block, t.heads, 0,
                                  (pos + r) / p, budget);
                    }
                }
                if ASCEND_IS_AIV {
                    if (!active && j + r < activeRows) status[0] = -3;
                    sel.Write(output[offset + r * t.topk], t.topk, p, pos + r, active);
                }
            }
            continue;
        }
        if (ok && history > budget) {
            if ASCEND_IS_AIC {
                Cube<2, true>(query[a * 128], key[base * 128], pages, n, t.heads, t.block, lo);
            } else {
                VectorRow(sel, w[a], dq[a], dk[base], pages, t.block, t.heads, lo, n, budget);
            }
        }
        if ASCEND_IS_AIV {
            if (!ok && (decode || j < activeRows)) status[0] = -3;
            if (ok && parts > 1) {
                partial.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(indices) + offset * 2);
                Fence<HardEvent::V_MTE3>();
                DataCopy(partial[2 * part * stride], sel.keep, stride);
                DataCopy(partial[(2 * part + 1) * stride], sel.keep[MaxKeep], stride);
                merge = job[wire::MergeCount];
                mergePos = pos;
            } else if (!part)
                sel.Write(output[offset], t.topk, p, pos, ok);
        }
    }
    if ASCEND_IS_AIV {
        if (plan[wire::NeedsMerge]) {
            PipeBarrier<PIPE_ALL>();
            SyncAll<true>();
            if (merge) {
                sel.Merge(partial, merge, stride, budget);
                sel.Write(output[first * t.topk], t.topk, p, mergePos, true);
            }
        }
    }
}
}  // namespace pki_general
