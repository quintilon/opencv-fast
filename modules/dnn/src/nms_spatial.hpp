#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <type_traits>
#include <vector>

namespace {
namespace nms_spatial {

struct Bounds {
    int x, y, right, bottom, area;
};

template<class Box>
inline bool bounds(const Box& b, Bounds& out)
{
    // This domain keeps coordinate differences, either area, and their sum
    // representable as int, as in the OpenCV integer rectangle operations.
    const int x = b.x, y = b.y;
    if (b.width <= 0 || b.height <= 0 || b.width > 32767 || b.height > 32767 ||
        x < -(1 << 29) || x > (1 << 29) ||
        y < -(1 << 29) || y > (1 << 29))
        return false;
    out = {b.x, b.y, b.x + b.width, b.y + b.height, b.width * b.height};
    return true;
}

inline bool suppresses(const Bounds& a, const Bounds& b, float threshold)
{
    const int w = std::min(a.right, b.right) - std::max(a.x, b.x);
    const int h = std::min(a.bottom, b.bottom) - std::max(a.y, b.y);
    if (w <= 0 || h <= 0) return false;
    const int intersection = w * h;
    const int sum = a.area + b.area;
    // For U <= 2^22, any I/U unequal to 1/2 differs from it by at
    // least 1/(2U) >= 2^-23. Both OpenCV float roundings preserve its side.
    if (threshold == 0.5f && sum <= (1 << 22))
        return 3 * intersection > sum;
    const double distance = 1.0 - static_cast<double>(intersection) / (sum - intersection);
    return 1.0f - static_cast<float>(distance) > threshold;
}

template<class Box, class Ranked, class Overlap>
void exactAxisSuppress(const std::vector<Box>& boxes, const Ranked& ranked,
                       float threshold, float eta, std::vector<int>& indices, Overlap overlap)
{
    const auto original = [&]() {
        indices.clear();
        float t = threshold;
        for (const auto& item : ranked) {
            const int i = item.second;
            bool keep = true;
            for (int j : indices) {
                if (!(overlap(boxes[i], boxes[j]) <= t)) { keep = false; break; }
            }
            if (keep) {
                indices.push_back(i);
                if (eta < 1.0f && t > 0.5f) t *= eta;
            }
        }
    };

    if constexpr (!std::is_same_v<decltype(Box::x), int>) {
        original();
    } else {
        if (!(threshold >= 0 && eta > 0)) { original(); return; }
        indices.clear();
        if (ranked.empty()) return;
        float t = threshold;
        if (ranked.size() <= 64) {
            std::array<Bounds, 64> retained;
            unsigned count = 0;
            for (const auto& item : ranked) {
                Bounds a;
                if (!bounds(boxes[item.second], a)) { original(); return; }
                unsigned j = 0;
                while (j < count && !suppresses(a, retained[j], t)) ++j;
                if (j == count) {
                    retained[count++] = a;
                    indices.push_back(item.second);
                    if (eta < 1.0f && t > 0.5f) t *= eta;
                }
            }
            return;
        }

        // For IoU > 1/2 the intersection occupies over half the candidate
        // area and therefore over half its width and height. Its center must
        // lie inside the retained box. Index cells covered by retained boxes.

        const Box& first = boxes[ranked.front().second];
        Bounds first_bounds;
        if (!bounds(first, first_bounds)) { original(); return; }
        auto cell_shift = [](int size) {
            int shift = 0;
            while ((4 << shift) <= size) ++shift;
            return shift;
        };
        const int sx = cell_shift(first.width), sy = cell_shift(first.height);
        const auto cell = [](int coord, int shift) {
            return (static_cast<unsigned>(coord) ^ 0x80000000U) >> shift;
        };
        unsigned num_buckets = 128;
        while (num_buckets < 8192 && num_buckets / 2 < ranked.size()) num_buckets *= 2;
        const auto bucket = [=](unsigned x, unsigned y) {
            return (x * 73856093u + y * 19349663u) & (num_buckets - 1);
        };
        struct Link { int entry, next; };
        std::vector<int> heads(num_buckets, -1), wide;
        std::vector<Link> links;
        std::vector<Bounds> retained;
        links.reserve(4 * std::min<size_t>(ranked.size(), 1024));
        retained.reserve(std::min<size_t>(ranked.size(), 1024));
        for (const auto& item : ranked) {
            Bounds a;
            if (!bounds(boxes[item.second], a)) { original(); return; }
            const auto bucket_rejects = [&](unsigned x, unsigned y) {
                for (int link = heads[bucket(x, y)]; link >= 0; link = links[link].next) {
                    if (suppresses(a, retained[links[link].entry], t)) return true;
                }
                return false;
            };
            const unsigned x0 = cell(a.x, sx), x1 = cell(a.right - 1, sx);
            const unsigned y0 = cell(a.y, sy), y1 = cell(a.bottom - 1, sy);
            const std::uint64_t cell_count = std::uint64_t(x1 - x0 + 1) * (y1 - y0 + 1);
            bool rejected = false;
            // Below one half, a suppressor can miss the candidate center.
            // Any such pair intersects in at least one cell. Wide candidates
            // avoid the cost of visiting many cells by scanning retained boxes.
            if (t < 0.5f && cell_count > 16) {
                for (const Bounds& b : retained) {
                    if (suppresses(a, b, t)) { rejected = true; break; }
                }
            } else {
                if (t >= 0.5f) {
                    const int cx = a.x + (a.right - a.x) / 2;
                    const int cy = a.y + (a.bottom - a.y) / 2;
                    rejected = bucket_rejects(cell(cx, sx), cell(cy, sy));
                } else {
                    for (unsigned y = y0; y <= y1 && !rejected; ++y)
                        for (unsigned x = x0; x <= x1; ++x)
                            if (bucket_rejects(x, y)) { rejected = true; break; }
                }
                if (!rejected) {
                    for (int j : wide) {
                        if (suppresses(a, retained[j], t)) { rejected = true; break; }
                    }
                }
            }
            if (rejected) continue;
            const int idx = static_cast<int>(retained.size());
            retained.push_back(a);
            indices.push_back(item.second);
            if (eta < 1.0f && t > 0.5f) t *= eta;
            if (cell_count > 64 ||
                links.size() > static_cast<size_t>(std::numeric_limits<int>::max() - 64)) {
                wide.push_back(idx);
                continue;
            }
            for (unsigned y=y0; y<=y1; ++y)
                for (unsigned x=x0; x<=x1; ++x) {
                    const unsigned h = bucket(x,y);
                    const int next = static_cast<int>(links.size());
                    links.push_back({idx, heads[h]});
                    heads[h]=next;
                }
        }
    }
}
} // namespace nms_spatial
} // anonymous namespace
