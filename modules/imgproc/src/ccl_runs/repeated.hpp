#pragma once

#include "dense.hpp"

namespace repeated {
namespace detail {

inline uint32_t sampleWord(const unsigned char* p) {
#if defined(__AVX2__)
    const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
    return static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpeq_epi8(v, _mm256_setzero_si256())));
#elif defined(__SSE2__)
    const auto* v = reinterpret_cast<const __m128i*>(p);
    const int lo = _mm_movemask_epi8(_mm_cmpeq_epi8(_mm_loadu_si128(v), _mm_setzero_si128()));
    const int hi = _mm_movemask_epi8(_mm_cmpeq_epi8(_mm_loadu_si128(v+1), _mm_setzero_si128()));
    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
#else
    uint32_t result = 0;
    for (unsigned i = 0; i < 32; ++i) result |= uint32_t(p[i] == 0) << i;
    return result;
#endif
}

// Test short slices of four consecutive rows. The result only selects a scan strategy.
inline bool likelyRepeated(const cv::Mat& image) {
    if (image.cols < 32 || image.rows < 16 || image.total() < 16384) return false;
    int hits = 0;
    constexpr int samples = 12;
    for (int i = 0; i < samples; ++i) {
        const int y = 2 * static_cast<int>((int64_t(2*i+1) * ((image.rows-4)/2)) / (2*samples));
        const int x = static_cast<int>((int64_t(2*((i*7)%samples)+1) * (image.cols-32)) / (2*samples));
        const uint32_t pattern = sampleWord(image.ptr(y)+x);
        if (pattern && pattern != UINT32_MAX &&
            pattern == sampleWord(image.ptr(y+1)+x) && pattern == sampleWord(image.ptr(y+2)+x) &&
            pattern == sampleWord(image.ptr(y+3)+x)) {
            if (++hits >= 4) return true;
        }
    }
    return false;
}

inline bool sameRow(const unsigned char* a, const unsigned char* b, int width) {
    int x = 0;
#if defined(__AVX2__)
    const auto zero = _mm256_setzero_si256();
    for (; width-x >= 32; x += 32) {
        const auto lhs = _mm256_cmpeq_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(a+x)),zero);
        const auto rhs = _mm256_cmpeq_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(b+x)),zero);
        const auto different = _mm256_xor_si256(lhs,rhs);
        if (!_mm256_testz_si256(different,different)) return false;
    }
#elif defined(__SSE2__)
    const auto zero = _mm_setzero_si128();
    for (; width-x >= 16; x += 16) {
        const auto lhs = _mm_cmpeq_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(a+x)),zero);
        const auto rhs = _mm_cmpeq_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(b+x)),zero);
        if (_mm_movemask_epi8(_mm_xor_si128(lhs,rhs))) return false;
    }
#endif
    for (; x < width; ++x) if ((a[x]!=0) != (b[x]!=0)) return false;
    return true;
}

struct Band { int y, end; bool equalRows; };
struct Slice { int first, end, representative; };

struct Feature {
    int xmin = INT_MAX, xmax = -1, ymin = INT_MAX, ymax = -1;
    int area = 0;
    uint64_t sumX = 0, sumY = 0;

    void add(int left, int right, const Slice& slice, uint64_t sumRows) {
        const unsigned width = static_cast<unsigned>(right-left);
        const unsigned height = static_cast<unsigned>(slice.end-slice.first);
        xmin = std::min(xmin,left); xmax = std::max(xmax,right-1);
        ymin = std::min(ymin,slice.first); ymax = std::max(ymax,slice.end-1);
        area += static_cast<int>(width*height);
        sumX += ((static_cast<uint64_t>(left)+static_cast<unsigned>(right-1))*width/2)*height;
        sumY += sumRows*width;
    }
    void publish(int* stats, double* center) const {
        stats[0] = area ? xmin : -1;
        stats[1] = ymin;
        stats[2] = area ? xmax - xmin + 1 : 0;
        stats[3] = area ? ymax - ymin + 1 : 0;
        stats[4] = area;
        center[0] = area ? static_cast<double>(sumX)/area : std::numeric_limits<double>::quiet_NaN();
        center[1] = area ? static_cast<double>(sumY)/area : std::numeric_limits<double>::quiet_NaN();
    }
};

inline void collect(const cv::Mat& compactLabels, const std::vector<Slice>& slices,
                    int labels, cv::Mat& stats, cv::Mat& centers) {
    std::vector<Feature> f(labels);
    for (const Slice& s : slices) {
        const int* ids = compactLabels.ptr<int>(s.representative);
        const uint64_t sumRows = (uint64_t(s.first)+unsigned(s.end-1))*unsigned(s.end-s.first)/2;
        for (int x = 0; x < compactLabels.cols;) {
            const int left = x;
            const int id = ids[x++];
            while (x < compactLabels.cols && ids[x] == id) ++x;
            f[id].add(left,x,s,sumRows);
        }
    }
    stats.create(labels,5,CV_32S);
    centers.create(labels,2,CV_64F);
    for (int i = 0; i < labels; ++i)
        f[i].publish(stats.ptr<int>(i),centers.ptr<double>(i));
}

} // namespace detail

// Collapsing repeated identical binary rows preserves both the foreground
// partition and a full representative of each retained Spaghetti 2x2 band.
inline int tryLabel(const cv::Mat& image, cv::Mat& labels, cv::Mat* stats, cv::Mat* centers) {
    if (!detail::likelyRepeated(image)) return 0;
    const int h = image.rows, w = image.cols;
    std::vector<detail::Band> bands;
    for (int y = 0; y < h; y += 2) {
        const bool equal = y+1 < h && detail::sameRow(image.ptr(y),image.ptr(y+1),w);
        if (equal && !bands.empty() && bands.back().equalRows &&
            detail::sameRow(image.ptr(bands.back().y),image.ptr(y),w))
            bands.back().end = y+2;
        else
            bands.push_back({y,std::min(y+2,h),equal});
    }
    const int compressedRows = static_cast<int>(bands.size()*2) - (h&1);
    if (compressedRows > h/2) return 0;

    cv::Mat compact(compressedRows,w,CV_8UC1), compactLabels;
    std::vector<detail::Slice> slices;
    slices.reserve(compressedRows);
    int j = 0;
    for (const auto& band : bands) {
        std::memcpy(compact.ptr(j),image.ptr(band.y),w);
        if (band.end == band.y+1) {
            slices.push_back({band.y,band.end,j++});
            continue;
        }
        std::memcpy(compact.ptr(j+1),image.ptr(band.y+1),w);
        if (band.equalRows)
            slices.push_back({band.y,band.end,j});
        else {
            slices.push_back({band.y,band.y+1,j});
            slices.push_back({band.y+1,band.end,j+1});
        }
        j += 2;
    }

    denseccl::Workspace workspace;
    const int count = workspace.label(compact,compactLabels);
    if (stats) detail::collect(compactLabels,slices,count,*stats,*centers);
    labels.create(h,w,CV_32S);
    const size_t rowBytes = size_t(w)*sizeof(int);
    const auto write = [&](const cv::Range& range) {
        auto slice = std::lower_bound(slices.begin(),slices.end(),range.start,
            [](const detail::Slice& s,int y){ return s.end <= y; });
        for (int y = range.start; y < range.end; ++y) {
            if (y == slice->end) ++slice;
            std::memcpy(labels.ptr(y),compactLabels.ptr(slice->representative),rowBytes);
        }
    };
    const int nthreads = cv::getNumThreads();
    if (nthreads > 1 && image.total() >= 262144)
        cv::parallel_for_(cv::Range(0,h),write,nthreads);
    else
        write(cv::Range(0,h));
    return count;
}
} // namespace repeated
