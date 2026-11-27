#pragma once

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <climits>
#include <cstdint>
#include <limits>
#include <vector>

#if defined(__SSE2__)
#include <immintrin.h>
#endif

namespace ccl_certified {
namespace detail {

struct Interval {
    int left, right, component;
};

class StripCertificate {
    std::vector<Interval> previous_, current_;
    std::vector<int> parent_{0};
    int count_ = 0;

    int root(int label) {
        while (label != parent_[label]) {
            parent_[label] = parent_[parent_[label]];
            label = parent_[label];
        }
        return label;
    }
    void merge(int& a, int b) {
        if (a == 0) { a = b; return; }
        if (a == b) return;
        a = root(a); b = root(b);
        if (a != b) {
            const int lower = std::min(a,b);
            parent_[std::max(a,b)] = lower;
            a = lower;
            --count_;
        }
    }

    // Every nonempty column in two scanlines is internally connected, and
    // adjacent nonempty columns always touch (possibly on a diagonal).
    static void runs(const unsigned char* a, const unsigned char* b,
                     int width, std::vector<Interval>& result) {
        result.clear();
        int start = -1, x = 0;
#if defined(__SSE2__)
#if defined(__AVX512BW__)
        constexpr int lanes = 64;
#elif defined(__AVX2__)
        constexpr int lanes = 32;
#else
        constexpr int lanes = 16;
#endif
        for (; width-x >= lanes; x += lanes) {
#if defined(__AVX512BW__)
            const __m512i combined = _mm512_or_si512(_mm512_loadu_si512(a+x), _mm512_loadu_si512(b+x));
            uint64_t holes = _mm512_cmpeq_epi8_mask(combined,_mm512_setzero_si512());
#elif defined(__AVX2__)
            const auto combined = _mm256_or_si256(
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a+x)),
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b+x)));
            uint64_t holes = uint32_t(_mm256_movemask_epi8(_mm256_cmpeq_epi8(combined,_mm256_setzero_si256())));
#else
            const auto combined = _mm_or_si128(
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(a+x)),
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(b+x)));
            uint64_t holes = uint16_t(_mm_movemask_epi8(_mm_cmpeq_epi8(combined,_mm_setzero_si128())));
#endif
            if (!holes) { if (start < 0) start=x; continue; }
            int begin = x;
            do {
                const int gap = x + __builtin_ctzll(holes);
                if (begin < gap && start < 0) start = begin;
                if (start >= 0) result.push_back({start,gap-1,0});
                start = -1;
                begin = gap + 1;
                holes &= holes-1;
            } while (holes);
            if (begin < x+lanes) start = begin;
        }
#endif
        for (; x < width; ++x) {
            if (a[x] || b[x]) {
                if (start < 0) start = x;
            } else if (start >= 0) {
                result.push_back({start,x-1,0});
                start = -1;
            }
        }
        if (start >= 0) result.push_back({start,width-1,0});
    }

    static bool touch(const Interval& above, const Interval& below,
                      const unsigned char* upper, const unsigned char* lower) {
        const int lo = std::max(below.left, above.left-1);
        const int hi = std::min(below.right, above.right+1);
        for (int x=lo; x<=hi; ++x) {
            if (lower[x] && ((x>above.left && upper[x-1]) ||
                             (x>=above.left && x<=above.right && upper[x]) ||
                             (x<above.right && upper[x+1]))) return true;
        }
        return false;
    }

public:
    int count(const cv::Mat& image) {
        for (int y=0; y<image.rows; y+=2) {
            const auto* top = image.ptr(y);
            const auto* bottom = y+1<image.rows ? image.ptr(y+1) : top;
            runs(top,bottom,image.cols,current_);
            const auto* upper = y ? image.ptr(y-1) : nullptr;
            size_t k = 0;
            for (auto& run : current_) {
                while (k<previous_.size() && previous_[k].right<run.left-1) ++k;
                for (size_t j=k; j<previous_.size() && previous_[j].left<=run.right+1; ++j) {
                    if (touch(previous_[j],run,upper,top))
                        merge(run.component, previous_[j].component);
                }
                if (!run.component) {
                    run.component = static_cast<int>(parent_.size());
                    parent_.push_back(run.component);
                    ++count_;
                }
            }
            previous_.swap(current_);
        }
        return count_;
    }
};

// The caller may elect this route from a sample. The acceptance decision above
// considers every source pixel. The additional sample only limits setup costs.
inline bool likelyDense(const cv::Mat& image) {
    if (image.cols < 12 || image.rows < 4) return true;
    int emptyColumns = 0;
    const int span = std::min(image.cols,64);
    for (int i=0; i<4; ++i) {
        const int y = int((2LL*i+1)*(image.rows-1)/8);
        const int x = int((2LL*((3*i)%4)+1)*(image.cols-span)/8);
        const auto* a = image.ptr(y)+x;
        const auto* b = image.ptr(y+1)+x;
        for (int j=0; j<span; ++j) emptyColumns += (a[j]|b[j]) == 0;
    }
    return emptyColumns*12 <= 4*span;
}

// A sample cheaply rejects most mixed images. Each byte is then checked
// before constructing the two exact statistics rows for an all-foreground mask.
inline bool allOccupied(const cv::Mat& image) {
    if (image.cols < 16 || image.rows < 4) return false;
    for (int i=0; i<4; ++i) {
        const auto* p = image.ptr(int((2LL*i+1)*image.rows/8)) +
                        int((2LL*((i*3)%4)+1)*(image.cols-16)/8);
        for (int j=0; j<16; ++j) if (!p[j]) return false;
    }
    for (int y=0; y<image.rows; ++y) {
        const auto* p=image.ptr(y);
        int x=0;
#if defined(__SSE2__)
        const auto zero=_mm_setzero_si128();
        for (;image.cols-x>=64;x+=64) {
            const auto* q=reinterpret_cast<const __m128i*>(p+x);
            const auto ab=_mm_or_si128(_mm_cmpeq_epi8(_mm_loadu_si128(q),zero),
                                        _mm_cmpeq_epi8(_mm_loadu_si128(q+1),zero));
            const auto cd=_mm_or_si128(_mm_cmpeq_epi8(_mm_loadu_si128(q+2),zero),
                                        _mm_cmpeq_epi8(_mm_loadu_si128(q+3),zero));
            if (_mm_movemask_epi8(_mm_or_si128(ab,cd))) return false;
        }
#endif
        for(;x<image.cols;++x) if(!p[x]) return false;
    }
    return true;
}

struct Moments {
    int left=INT_MAX, right=-1, top=INT_MAX, bottom=-1;
    uint64_t area=0, x=0, y=0;
    void includeRow(int row,int count) {
        if (!count) return;
        area += count; y += uint64_t(row)*count;
        top = std::min(top,row); bottom = row;
    }
    void merge(const Moments& b) {
        area+=b.area; x+=b.x; y+=b.y;
        left=std::min(left,b.left); right=std::max(right,b.right);
        top=std::min(top,b.top); bottom=std::max(bottom,b.bottom);
    }
    void publish(int label, cv::Mat& stats,cv::Mat& centers) const {
        int* s = stats.ptr<int>(label);
        double* c = centers.ptr<double>(label);
        s[0] = area ? left : -1;
        s[1] = top;
        s[2] = area ? right-left+1 : 0;
        s[3] = area ? bottom-top+1 : 0;
        s[4] = static_cast<int>(area);
        c[0] = area ? double(x)/double(area) : std::numeric_limits<double>::quiet_NaN();
        c[1] = area ? double(y)/double(area) : std::numeric_limits<double>::quiet_NaN();
    }
};

struct Features { Moments foreground, background; };

template<bool stats>
inline void draw(const cv::Mat& image,cv::Mat& labels,int begin,int end,Features& f) {
    const int width = image.cols;
    const uint64_t rowSum = uint64_t(width)*(width-1)/2;
    for (int y=begin; y<end; ++y) {
        const auto* src = image.ptr(y);
        int* dst = labels.ptr<int>(y);
        int x=0, area=0;
        uint64_t sumX=0;
#if defined(__SSE2__)
        const auto zero = _mm_setzero_si128();
        const auto weights = _mm_setr_epi8(0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15);
        auto counts=zero, prefixes=zero, within=zero;
        for (; width-x>=16; x+=16) {
            const auto v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src+x));
            const auto empty = _mm_cmpeq_epi8(v,zero);
            const auto ones = _mm_andnot_si128(empty,_mm_set1_epi8(1));
#if defined(__AVX512F__) && defined(__AVX512BW__)
            _mm512_storeu_si512(dst+x,_mm512_cvtepu8_epi32(ones));
#elif defined(__AVX2__)
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst+x),_mm256_cvtepu8_epi32(ones));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst+x+8),_mm256_cvtepu8_epi32(_mm_srli_si128(ones,8)));
#else
            const auto lo=_mm_unpacklo_epi8(ones,zero), hi=_mm_unpackhi_epi8(ones,zero);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst+x),_mm_unpacklo_epi16(lo,zero));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst+x+4),_mm_unpackhi_epi16(lo,zero));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst+x+8),_mm_unpacklo_epi16(hi,zero));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst+x+12),_mm_unpackhi_epi16(hi,zero));
#endif
            if constexpr (stats) {
                counts = _mm_add_epi64(counts,_mm_sad_epu8(ones,zero));
                prefixes = _mm_add_epi64(prefixes,counts);
                within = _mm_add_epi64(within,_mm_sad_epu8(_mm_andnot_si128(empty,weights),zero));
                if (x < std::max(f.foreground.left,f.background.left) ||
                    x+15 > std::min(f.foreground.right,f.background.right)) {
                    const unsigned bg = unsigned(_mm_movemask_epi8(empty));
                    const unsigned fg = bg ^ 65535u;
                    if (fg) {
                        f.foreground.left = std::min(f.foreground.left,x+__builtin_ctz(fg));
                        f.foreground.right = std::max(f.foreground.right,x+31-__builtin_clz(fg));
                    }
                    if (bg) {
                        f.background.left = std::min(f.background.left,x+__builtin_ctz(bg));
                        f.background.right = std::max(f.background.right,x+31-__builtin_clz(bg));
                    }
                }
            }
        }
        if constexpr (stats) {
            const auto sumHalves = [](__m128i v) {
                return uint64_t(_mm_cvtsi128_si64(_mm_add_epi64(v,_mm_srli_si128(v,8))));
            };
            area = static_cast<int>(sumHalves(counts));
            sumX = sumHalves(within) + uint64_t(x)*area - 16*sumHalves(prefixes);
        }
#endif
        for (;x<width;++x) {
            const bool occupied = src[x] != 0;
            dst[x] = occupied;
            if constexpr (stats) {
                auto& m = occupied ? f.foreground : f.background;
                m.left=std::min(m.left,x); m.right=std::max(m.right,x);
                if (occupied) { ++area; sumX += x; }
            }
        }
        if constexpr (stats) {
            f.foreground.includeRow(y,area);
            f.background.includeRow(y,width-area);
            f.foreground.x += sumX;
            f.background.x += rowSum-sumX;
        }
    }
}

} // namespace detail

inline int tryLabel(const cv::Mat& image, cv::Mat& labels, cv::Mat* stats=nullptr, cv::Mat* centroids=nullptr) {
    if (image.dims!=2 || image.empty() || image.type()!=CV_8UC1 || image.total()>INT_MAX ||
        (stats==nullptr)!=(centroids==nullptr) || !detail::likelyDense(image)) return 0;
    if (detail::allOccupied(image)) {
        labels.create(image.size(),CV_32S);
        labels.setTo(1);
        if (stats) {
            stats->create(2,5,CV_32S); centroids->create(2,2,CV_64F);
            detail::Moments{}.publish(0,*stats,*centroids);
            int* s=stats->ptr<int>(1);
            s[0]=s[1]=0; s[2]=image.cols; s[3]=image.rows; s[4]=static_cast<int>(image.total());
            auto* c=centroids->ptr<double>(1);
            const uint64_t area=image.total();
            c[0]=double(area*uint64_t(image.cols-1)/2)/double(area);
            c[1]=double(area*uint64_t(image.rows-1)/2)/double(area);
        }
        return 2;
    }
    detail::StripCertificate certificate;
    const int components = certificate.count(image);
    if (components>1) return 0;
    labels.create(image.size(),CV_32S);
    const int stripes = image.total() >= 65536 ?
        std::min(std::max(1,cv::getNumThreads()),std::max(1,image.rows/32)) : 1;
    std::vector<detail::Features> features(std::max(1,stripes));
    auto work = [&](const cv::Range& range) {
        for (int i=range.start;i<range.end;++i) {
            const int begin=int(int64_t(i)*image.rows/stripes), end=int(int64_t(i+1)*image.rows/stripes);
            if (stats) detail::draw<true>(image,labels,begin,end,features[i]);
            else detail::draw<false>(image,labels,begin,end,features[i]);
        }
    };
    if (stripes>1) cv::parallel_for_(cv::Range(0,stripes),work,stripes);
    else work(cv::Range(0,1));
    if (stats) {
        stats->create(components+1,5,CV_32S);
        centroids->create(components+1,2,CV_64F);
        for (size_t i=1; i<features.size(); ++i) {
            features[0].foreground.merge(features[i].foreground);
            features[0].background.merge(features[i].background);
        }
        features[0].background.publish(0,*stats,*centroids);
        if (components) features[0].foreground.publish(1,*stats,*centroids);
    }
    return components+1;
}

} // namespace ccl_certified
