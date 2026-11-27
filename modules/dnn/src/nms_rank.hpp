#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <utility>
#include <vector>
#if defined(__SSE2__)
#include <emmintrin.h>
#endif

namespace {
namespace nms_ranking {
using Key = uint64_t;

// The low half records original input order. Map +/-0 onto a common score.
inline Key priority(float score, int index)
{
    uint32_t bits;
    std::memcpy(&bits, &score, sizeof(bits));
    if ((bits << 1) == 0)
        bits = 0;
    uint32_t descending = bits ^ ((bits & 0x80000000u) ? 0u : 0x7fffffffu);
    // Unsigned comparison sorts this composite key in descending score order.
    return (static_cast<Key>(descending) << 32) | static_cast<uint32_t>(index);
}

template<bool usePivot, class Append>
inline void scan(const std::vector<float>& scores, float bound, size_t cap, Append append)
{
    size_t equal = 0;
    size_t i = 0;
    const auto consider = [&](size_t index) {
        if constexpr (usePivot) {
            if (scores[index] == bound && equal++ >= cap)
                return;
        }
        append(priority(scores[index], static_cast<int>(index)));
    };
#if defined(__SSE2__)
    const __m128 floor = _mm_set1_ps(bound);
    for (; i + 4 <= scores.size(); i += 4) {
        const auto values = _mm_loadu_ps(scores.data() + i);
        int mask = _mm_movemask_ps(usePivot ? _mm_cmpge_ps(values, floor) : _mm_cmpgt_ps(values, floor));
        if (mask == 15) {
            consider(i); consider(i+1); consider(i+2); consider(i+3);
        } else {
            while (mask) {
                constexpr unsigned firstLane[16] = {0,0,1,0,2,0,1,0,3,0,1,0,2,0,1,0};
                const unsigned lane = firstLane[mask];
                consider(i + lane);
                mask &= mask - 1;
            }
        }
    }
#endif
    for (; i < scores.size(); ++i)
        if (usePivot ? scores[i] >= bound : scores[i] > bound)
            consider(i);
}

// Stable LSD radix passes skip the original-index half: the scan was in index order.
inline void fullSort(std::vector<Key>& entries)
{
    if (entries.size() < 1024) {
        std::sort(entries.begin(), entries.end());
        return;
    }
    std::array<unsigned, 2048> a{}, b{};
    std::array<unsigned, 1024> c{};
    for (Key key : entries) {
        ++a[(key >> 32) & 2047];
        ++b[(key >> 43) & 2047];
        ++c[key >> 54];
    }
    const auto offsets = [](auto& counts) {
        unsigned sum = 0;
        for (auto& count : counts) {
            const auto n = count;
            count = sum;
            sum += n;
        }
    };
    offsets(a); offsets(b); offsets(c);
    std::vector<Key> other(entries.size());
    for (Key key : entries) other[a[(key >> 32) & 2047]++] = key;
    for (Key key : other) entries[b[(key >> 43) & 2047]++] = key;
    for (Key key : entries) other[c[key >> 54]++] = key;
    entries.swap(other);
}

inline void rank(const std::vector<float>& scores, float threshold, int top_k,
                                       std::vector<std::pair<float,int>>& output)
{
    output.clear();
    if (scores.empty())
        return;
    const size_t cap = top_k > 0 ? std::min(scores.size(), static_cast<size_t>(top_k)) : scores.size();
    if constexpr (sizeof(float) != sizeof(uint32_t) || !std::numeric_limits<float>::is_iec559) {
        for (size_t i = 0; i < scores.size(); ++i)
            if (scores[i] > threshold)
                output.emplace_back(scores[i], static_cast<int>(i));
        std::stable_sort(output.begin(), output.end(), [](const auto& a, const auto& b) {
            return a.first > b.first;
        });
        if (output.size() > cap)
            output.resize(cap);
        return;
    }

    float pivot = threshold;
    // A subsample only proposes a lower score cutoff. The full scan verifies it.
    if (scores.size() >= 512 && cap <= scores.size()/4) {
        constexpr size_t count = 128;
        std::array<float, count> sample;
        const size_t stride = scores.size() / count;
        for (size_t j = 0; j < count; ++j) {
            float score = scores[j*stride + stride/2];
            sample[j] = score > threshold ? score : -std::numeric_limits<float>::infinity();
        }
        const size_t rank = 2 + (static_cast<uint64_t>(cap) * count * 3 / 2) / scores.size();
        std::nth_element(sample.begin(), sample.begin()+rank, sample.end(), std::greater<float>());
        if (sample[rank] > threshold)
            pivot = sample[rank];
    }
    std::vector<Key> entries;
    const bool sampled = pivot > threshold;
    entries.reserve(sampled ? std::min(scores.size(), std::max<size_t>(2*cap, 128)) : scores.size());
    const auto append = [&](Key key) { entries.push_back(key); };
    if (sampled)
        scan<true>(scores, pivot, cap, append);
    if (!sampled || entries.size() < cap) {
        entries.clear();
        scan<false>(scores, threshold, cap, append);
    }
    if (!std::is_sorted(entries.begin(), entries.end())) {
        if (cap < entries.size() && (entries.size() < 1024 || cap < 512)) {
            std::nth_element(entries.begin(), entries.begin()+cap, entries.end());
            entries.resize(cap);
            std::sort(entries.begin(), entries.end());
        } else {
            fullSort(entries);
        }
    }
    size_t n = std::min(entries.size(), cap);
    output.reserve(n);
    for (size_t i = 0; i < n; ++i) {
        int index = static_cast<int>(static_cast<uint32_t>(entries[i]));
        output.emplace_back(scores[index], index);
    }
}

} // namespace nms_ranking
} // anonymous namespace
