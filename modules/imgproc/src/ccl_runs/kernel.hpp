#pragma once

#include <opencv2/core.hpp>
#include <algorithm>
#include <climits>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>
#if defined(__SSE2__)
#include <immintrin.h>
#endif

namespace advanced {
namespace detail {

// Locate occupied rows without processing empty scanlines individually.
inline size_t firstNonzero(const unsigned char* p, size_t n)
{
    size_t i = 0;
#if defined(__AVX2__)
    for (; n - i >= 128; i += 128) {
        const auto* q = reinterpret_cast<const __m256i*>(p + i);
        const auto ab = _mm256_or_si256(_mm256_loadu_si256(q), _mm256_loadu_si256(q+1));
        const auto cd = _mm256_or_si256(_mm256_loadu_si256(q+2), _mm256_loadu_si256(q+3));
        const auto v = _mm256_or_si256(ab, cd);
        if (!_mm256_testz_si256(v, v)) break;
    }
    for (; n - i >= 32; i += 32) {
        const auto v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p+i));
        const uint32_t bits = ~static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpeq_epi8(v, _mm256_setzero_si256())));
        if (bits) return i + __builtin_ctz(bits);
    }
#elif defined(__SSE2__)
    for (; n - i >= 64; i += 64) {
        const auto* q = reinterpret_cast<const __m128i*>(p+i);
        const auto ab = _mm_or_si128(_mm_loadu_si128(q), _mm_loadu_si128(q+1));
        const auto cd = _mm_or_si128(_mm_loadu_si128(q+2), _mm_loadu_si128(q+3));
        if (_mm_movemask_epi8(_mm_cmpeq_epi8(_mm_or_si128(ab,cd),_mm_setzero_si128())) != 65535) break;
    }
    for (; n - i >= 16; i += 16) {
        const auto v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p+i));
        const unsigned bits = static_cast<unsigned>(~_mm_movemask_epi8(_mm_cmpeq_epi8(v, _mm_setzero_si128()))) & 65535u;
        if (bits) return i + __builtin_ctz(bits);
    }
#endif
    while (i < n && p[i] == 0) ++i;
    return i;
}

inline size_t endNonzero(const unsigned char* p, size_t n)
{
#if defined(__AVX2__)
    while (n >= 128) {
        const auto* q = reinterpret_cast<const __m256i*>(p+n-128);
        const auto ab = _mm256_or_si256(_mm256_loadu_si256(q), _mm256_loadu_si256(q+1));
        const auto cd = _mm256_or_si256(_mm256_loadu_si256(q+2), _mm256_loadu_si256(q+3));
        const auto v = _mm256_or_si256(ab,cd);
        if (!_mm256_testz_si256(v,v)) break;
        n -= 128;
    }
    while (n >= 32) {
        const auto v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p+n-32));
        const uint32_t bits = ~static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpeq_epi8(v, _mm256_setzero_si256())));
        if (bits) return n - __builtin_clz(bits);
        n -= 32;
    }
#elif defined(__SSE2__)
    while (n >= 16) {
        const auto v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p+n-16));
        const unsigned bits = static_cast<unsigned>(~_mm_movemask_epi8(_mm_cmpeq_epi8(v, _mm_setzero_si128()))) & 65535u;
        if (bits) return n + 16 - __builtin_clz(bits);
        n -= 16;
    }
#endif
    while (n && !p[n-1]) --n;
    return n;
}

template<class Emit>
inline void scanRuns(const unsigned char* p, int width, Emit emit)
{
    int start = -1, x = 0;
#if defined(__SSE2__)
#if defined(__AVX2__)
    constexpr int lane = 32;
#else
    constexpr int lane = 16;
#endif
    for (; width-x >= lane; x += lane) {
#if defined(__AVX2__)
        const auto v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p+x));
        const uint32_t bits = ~static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpeq_epi8(v,_mm256_setzero_si256())));
        constexpr uint32_t full = UINT32_MAX;
#else
        const auto v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p+x));
        const uint32_t bits = ~static_cast<uint32_t>(_mm_movemask_epi8(_mm_cmpeq_epi8(v,_mm_setzero_si128()))) & 65535u;
        constexpr uint32_t full = 65535u;
#endif
        if (bits == 0) {
            if (start >= 0) { emit(start,x); start = -1; }
        } else if (bits == full) {
            if (start < 0) start = x;
        } else {
            uint32_t changes = (bits ^ ((bits << 1) | static_cast<unsigned>(start >= 0))) & full;
            while (changes) {
                const int at = x + __builtin_ctz(changes);
                if (start < 0) start = at;
                else { emit(start,at); start = -1; }
                changes &= changes-1;
            }
        }
    }
#endif
    for (; x < width; ++x) {
        if (p[x]) { if (start < 0) start = x; }
        else if (start >= 0) { emit(start,x); start = -1; }
    }
    if (start >= 0) emit(start,width);
}

struct Bounds {
    int xmin = INT_MAX, xmax = -1, ymin = INT_MAX, ymax = -1;
    void grow(int x0, int x1, int y0, int y1)
    {
        xmin = std::min(xmin,x0); xmax = std::max(xmax,x1);
        ymin = std::min(ymin,y0); ymax = std::max(ymax,y1);
    }
};

struct Moments : Bounds {
    uint64_t area = 0, sx = 0, sy = 0;
    void add(int a, int b, int y)
    {
        grow(a,b-1,y,y);
        const uint64_t len = static_cast<unsigned>(b-a);
        area += len;
        sx += (static_cast<uint64_t>(a)+static_cast<unsigned>(b-1))*len/2;
        sy += static_cast<unsigned>(y)*len;
    }
    void save(cv::Mat& stats, cv::Mat& centers, int id) const
    {
        int* s = stats.ptr<int>(id);
        double* c = centers.ptr<double>(id);
        s[0] = area ? xmin : -1; s[1] = ymin;
        s[2] = area ? xmax-xmin+1 : 0; s[3] = area ? ymax-ymin+1 : 0;
        s[4] = static_cast<int>(area);
        // OpenCV divides by the unsigned value stored in the 32-bit area column.
        const double denominator = static_cast<uint32_t>(s[4]);
        c[0] = denominator ? static_cast<double>(sx)/denominator : std::numeric_limits<double>::quiet_NaN();
        c[1] = denominator ? static_cast<double>(sy)/denominator : std::numeric_limits<double>::quiet_NaN();
    }
};

} // namespace detail

class Workspace {
    friend class ParallelWorkspace;
    struct Run { int start, end, y, component; };
    struct Node { int parent; uint64_t first; };
    std::vector<Run> runs;
    std::vector<Node> nodes;
    std::vector<int> roots, numbering;
    std::vector<detail::Moments> moments;

    int root(int i)
    {
        while (nodes[i].parent != i) {
            i = nodes[i].parent = nodes[nodes[i].parent].parent;
        }
        return i;
    }
    int join(int a, int b)
    {
        a = root(a); b = root(b);
        if (a == b) return a;
        if (b < a) std::swap(a,b);
        nodes[b].parent = a;
        nodes[a].first = std::min(nodes[a].first, nodes[b].first);
        return a;
    }

    void extract(const cv::Mat& input, int top, int bottom, int connectivity,
                 bool stats, detail::Bounds& background)
    {
        int firstRow = top, pastRow = bottom;
        const int w = input.cols;
        const size_t pixels = static_cast<size_t>(bottom-top)*w;
        if (input.isContinuous()) {
            const unsigned char* p = input.ptr(top);
            const size_t first = detail::firstNonzero(p,pixels);
            firstRow = top + static_cast<int>(first / w);
            if (first != pixels) pastRow = top + static_cast<int>((first + detail::endNonzero(p+first,pixels-first)-1)/w)+1;
        } else {
            while (firstRow < bottom && detail::firstNonzero(input.ptr(firstRow),w) == static_cast<unsigned>(w)) ++firstRow;
            while (pastRow > firstRow && detail::endNonzero(input.ptr(pastRow-1),w) == 0) --pastRow;
        }

        runs.clear(); nodes.clear(); roots.clear();
        background = {};
        if (firstRow > top) background.grow(0,w-1,top,firstRow-1);
        if (pastRow < bottom) background.grow(0,w-1,pastRow,bottom-1);
        size_t priorBegin = 0;
        const int diagonal = connectivity == 8;
        for (int y = firstRow; y < pastRow; ++y) {
            const size_t priorEnd = runs.size();
            size_t cursor = priorBegin;
            detail::scanRuns(input.ptr(y),w,[&](int a,int b) {
                while (cursor < priorEnd && runs[cursor].end <= a-diagonal) ++cursor;
                size_t j = cursor;
                const auto key = (static_cast<uint64_t>(y >> diagonal) << 32) | static_cast<unsigned>(a >> diagonal);
                int id;
                if (j == priorEnd || runs[j].start-diagonal >= b) {
                    id = static_cast<int>(nodes.size());
                    nodes.push_back({id,key});
                } else {
                    id = runs[j++].component;
                    while (j < priorEnd && runs[j].start-diagonal < b) id = join(id,runs[j++].component);
                    id = root(id);
                    nodes[id].first = std::min(nodes[id].first,key);
                }
                runs.push_back({a,b,y,id});
            });
            if (stats) {
                const size_t end = runs.size();
                if (end == priorEnd) background.grow(0,w-1,y,y);
                else if (end != priorEnd+1 || runs[priorEnd].start != 0 || runs.back().end != w) {
                    const int lo = runs[priorEnd].start == 0 ? runs[priorEnd].end : 0;
                    const int hi = runs.back().end == w ? runs.back().start-1 : w-1;
                    background.grow(lo,hi,y,y);
                }
            }
            priorBegin = priorEnd;
        }
    }

    int order(bool sortRoots)
    {
        for (int i = 0; i < static_cast<int>(nodes.size()); ++i) {
            if (nodes[i].parent == i) roots.push_back(i);
            else nodes[i].parent = nodes[nodes[i].parent].parent;
        }
        if (sortRoots && roots.size() > 1)
            std::sort(roots.begin(),roots.end(),[&](int i, int j){return nodes[i].first < nodes[j].first;});
        numbering.resize(nodes.size());
        for (size_t i = 0; i < roots.size(); ++i) numbering[roots[i]] = static_cast<int>(i+1);
        return static_cast<int>(roots.size()+1);
    }

public:
    int label(const cv::Mat& mask, cv::Mat& labels, cv::Mat* stats = nullptr,
              cv::Mat* centroids = nullptr, int connectivity = 8)
    {
        CV_Assert(mask.dims == 2 && mask.channels() == 1 &&
                  (mask.depth() == CV_8U || mask.depth() == CV_8S || mask.depth() == CV_Bool));
        CV_Assert((connectivity == 8 || connectivity == 4) && (stats != nullptr) == (centroids != nullptr));
        cv::Mat input = mask;
        const int h = input.rows, w = input.cols;
        CV_Assert(h > 0 && w > 0);
        labels.create(h,w,CV_32S);
        const size_t pixels = static_cast<size_t>(w)*h;
        detail::Bounds background;
        extract(input,0,h,connectivity,stats != nullptr,background);
        const int count = order(connectivity == 8);
        if (stats) {
            moments.assign(count,{});
            stats->create(count,5,CV_32S);
            centroids->create(count,2,CV_64F);
        }
        if (labels.isContinuous()) std::memset(labels.ptr(),0,pixels*sizeof(int));
        else for (int y = 0; y < h; ++y) std::memset(labels.ptr(y),0,static_cast<size_t>(w)*sizeof(int));

        for (const Run& run : runs) {
            const int id = numbering[nodes[run.component].parent];
            int* out = labels.ptr<int>(run.y);
            std::fill(out+run.start,out+run.end,id);
            if (stats) moments[id].add(run.start,run.end,run.y);
        }
        if (stats) {
            auto& bg = moments[0];
            static_cast<detail::Bounds&>(bg) = background;
            bg.area = pixels;
            // Divide an even factor before multiplying to avoid intermediate overflow.
            bg.sx = (static_cast<uint64_t>(w)*(w-1)/2)*static_cast<unsigned>(h);
            bg.sy = (static_cast<uint64_t>(h)*(h-1)/2)*static_cast<unsigned>(w);
            for (int i = 1; i < count; ++i) {
                const auto& fg = moments[i];
                fg.save(*stats,*centroids,i);
                bg.area -= fg.area; bg.sx -= fg.sx; bg.sy -= fg.sy;
            }
            bg.save(*stats,*centroids,0);
        }
        return count;
    }
};
} // namespace advanced
