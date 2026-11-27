#pragma once

#include <opencv2/core.hpp>
#include <algorithm>
#include <cstdint>
#include <cstring>
#if defined(__SSE2__)
#include <immintrin.h>
#endif

namespace ccl_blank {
namespace detail {

// Return as soon as any nonzero element is proved. Each main-loop iteration
// combines four independent vectors before testing the accumulated result.
inline bool allZero(const unsigned char* input, size_t size) {
    size_t i = 0;
#if defined(__AVX512F__)
    const __m512i zero = _mm512_setzero_si512();
    for (; size - i >= 256; i += 256) {
        const __m512i a = _mm512_loadu_si512(input+i);
        const __m512i b = _mm512_loadu_si512(input+i+64);
        const __m512i c = _mm512_loadu_si512(input+i+128);
        const __m512i d = _mm512_loadu_si512(input+i+192);
        const __m512i any = _mm512_ternarylogic_epi32(a,b,c,0xfe);
        if (_mm512_cmpneq_epi32_mask(_mm512_or_si512(any,d),zero)) return false;
    }
    for (; size - i >= 64; i += 64)
        if (_mm512_cmpneq_epi32_mask(_mm512_loadu_si512(input+i),zero)) return false;
#elif defined(__AVX2__)
    for (; size - i >= 128; i += 128) {
        const auto* ptr = reinterpret_cast<const __m256i*>(input+i);
        const auto ab = _mm256_or_si256(_mm256_loadu_si256(ptr),_mm256_loadu_si256(ptr+1));
        const auto cd = _mm256_or_si256(_mm256_loadu_si256(ptr+2),_mm256_loadu_si256(ptr+3));
        const auto v = _mm256_or_si256(ab,cd);
        if (!_mm256_testz_si256(v,v)) return false;
    }
#elif defined(__SSE2__)
    const auto zero = _mm_setzero_si128();
    for (; size - i >= 64; i += 64) {
        const auto* ptr = reinterpret_cast<const __m128i*>(input+i);
        const auto ab = _mm_or_si128(_mm_loadu_si128(ptr),_mm_loadu_si128(ptr+1));
        const auto cd = _mm_or_si128(_mm_loadu_si128(ptr+2),_mm_loadu_si128(ptr+3));
        if (_mm_movemask_epi8(_mm_cmpeq_epi8(_mm_or_si128(ab,cd),zero)) != 65535) return false;
    }
#endif
    for (;size-i >= 8;i += 8) {
        uint64_t word;
        std::memcpy(&word,input+i,sizeof(word));
        if (word) return false;
    }
    for (;i<size;++i) if (input[i]) return false;
    return true;
}

inline void clearLabels(unsigned char* dst, size_t bytes) {
#if defined(__AVX512F__) && defined(CCL_BLANK_STORE) && CCL_BLANK_STORE != 0
    // The public Mat may be an unaligned subview. Leading and trailing
    // fragments use byte stores, and the aligned loop stays in the allocation.
    size_t prefix = std::min(bytes, static_cast<size_t>(-reinterpret_cast<uintptr_t>(dst)) & 63);
    std::memset(dst,0,prefix);
    dst += prefix;
    bytes -= prefix;
    const __m512i zero = _mm512_setzero_si512();
    while (bytes >= 256) {
#if CCL_BLANK_STORE == 2
        _mm512_stream_si512(reinterpret_cast<__m512i*>(dst),zero);
        _mm512_stream_si512(reinterpret_cast<__m512i*>(dst+64),zero);
        _mm512_stream_si512(reinterpret_cast<__m512i*>(dst+128),zero);
        _mm512_stream_si512(reinterpret_cast<__m512i*>(dst+192),zero);
#else
        _mm512_store_si512(dst,zero);
        _mm512_store_si512(dst+64,zero);
        _mm512_store_si512(dst+128,zero);
        _mm512_store_si512(dst+192,zero);
#endif
        dst += 256;
        bytes -= 256;
    }
    std::memset(dst,0,bytes);
#if CCL_BLANK_STORE == 2
    _mm_sfence();
#endif
#else
    std::memset(dst,0,bytes);
#endif
}
} // namespace detail

// Caller validates the input format, disjoint mutable outputs, and that the
// full area fits in a 32-bit OpenCV statistics entry.
inline int tryLabel(const cv::Mat& image, cv::Mat& labels, cv::Mat* stats, cv::Mat* centroids) {
    const size_t area = image.total();
    if (!image.isContinuous() || (area >= 350000 && cv::getNumThreads() > 1)) return 0;
    const auto* data = image.ptr<uchar>();
    // Three small probes reject ordinary nonempty images before the full scan.
    if (area >= 256 && (!detail::allZero(data,64) || !detail::allZero(data+(area-64)/2,64)
        || !detail::allZero(data+area-64,64))) return 0;
#if defined(CCL_BLANK_OPENCV_SCAN)
    if (cv::hasNonZero(image)) return 0;
#else
    if (!detail::allZero(data,area)) return 0;
#endif
    labels.create(image.rows,image.cols,CV_32S);
    if (labels.isContinuous()) detail::clearLabels(labels.ptr<uchar>(),area*sizeof(int));
    else for (int y = 0; y < labels.rows; ++y)
        std::memset(labels.ptr(y),0,static_cast<size_t>(labels.cols)*sizeof(int));
    if (stats) {
        stats->create(1,5,CV_32S);
        int* record = stats->ptr<int>();
        record[0] = record[1] = 0;
        record[2] = image.cols;
        record[3] = image.rows;
        record[4] = static_cast<int>(area);
        centroids->create(1,2,CV_64F);
        double* center = centroids->ptr<double>();
        const uint64_t xSum = (uint64_t(image.cols)*(image.cols-1)/2)*image.rows;
        const uint64_t ySum = (uint64_t(image.rows)*(image.rows-1)/2)*image.cols;
        center[0] = static_cast<double>(xSum)/area;
        center[1] = static_cast<double>(ySum)/area;
    }
    return 1;
}
} // namespace ccl_blank
