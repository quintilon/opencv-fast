#pragma once

#include "kernel.hpp"
#include "blank.hpp"
#include "sparse_parallel.hpp"

#include "dense.hpp"
#include "optional4.hpp"
#include "certified.hpp"
#include "repeated.hpp"

namespace ccl_dispatch {

// Sample short horizontal spans across the frame to estimate run fragmentation.
// This selects between exact implementations; correctness does not use the sample.
struct Sample { int occupied = 0, transitions = 0, occupiedSpans = 0, count = 0; };
inline Sample sampleRuns(const cv::Mat& image)
{
    Sample s;
    const int width = std::min(image.cols, 32);
    for (int i = 0; i < 16; ++i) {
        const int y = static_cast<int>((2LL*i+1)*image.rows/32);
        const int x = static_cast<int>((2LL*((i*7)%16)+1)*(image.cols-width)/32);
        const unsigned char* p = image.ptr(y)+x;
        unsigned last = p[0] != 0;
        int occupied = last;
        for (int j = 1; j < width; ++j) {
            const unsigned value = p[j] != 0;
            occupied += value;
            s.transitions += value ^ last;
            last = value;
        }
        s.occupied += occupied;
        s.occupiedSpans += occupied != 0;
        s.count += width;
    }
    return s;
}

inline bool overlaps(const cv::Mat& a, const cv::Mat& b)
{
    if (a.empty() || b.empty()) return false;
    return reinterpret_cast<uintptr_t>(a.datastart) < reinterpret_cast<uintptr_t>(b.dataend)
        && reinterpret_cast<uintptr_t>(b.datastart) < reinterpret_cast<uintptr_t>(a.dataend);
}

inline int run(const cv::Mat& image, cv::OutputArray labels,
               const cv::_OutputArray* stats, const cv::_OutputArray* centers,
               int connectivity, int ltype, int algorithm)
{
    if ((connectivity != 8 && connectivity != 4) || ltype != CV_32S ||
        (algorithm != cv::CCL_DEFAULT && algorithm != cv::CCL_SPAGHETTI && algorithm != cv::CCL_BOLELLI) ||
        image.type() != CV_8UC1 || image.dims != 2 || image.total() < 256 ||
        image.total() > INT_MAX || image.rows > INT_MAX-64 || image.cols > INT_MAX-64 ||
        !labels.isMat() || labels.fixedType() ||
        (stats && (!stats->isMat() || !centers->isMat() ||
                   stats->fixedType() || centers->fixedType())))
        return -1;
    cv::Mat& out = labels.getMatRef();
    cv::Mat* st = stats ? &stats->getMatRef() : nullptr;
    cv::Mat* ct = centers ? &centers->getMatRef() : nullptr;
    if (overlaps(image, out) || (st && (st == ct || st == &out || ct == &out ||
        overlaps(image,*st) || overlaps(image,*ct) || overlaps(out,*st) ||
        overlaps(out,*ct) || overlaps(*st,*ct))))
        return -1;

    if (ccl_blank::tryLabel(image, out, st, ct)) return 1;
    if (connectivity == 4) return optional4::run(image, out, st, ct);
    const Sample s = sampleRuns(image);
    if (s.occupied * 10 > 9 * s.count || s.transitions * 10 > 9 * s.count) {
        const int count = ccl_certified::tryLabel(image, out, st, ct);
        if (count) return count;
    }
    // Short runs spread over many scanlines make the word-based scan worthwhile
    // even when foreground covers only a small fraction of the image.
    const bool dispersed = s.occupiedSpans >= 4 && s.occupied >= 6 &&
                           s.transitions * 2 > s.occupied * 3;
    if (s.transitions * 32 > s.count || dispersed) {
        const int repeatedCount = repeated::tryLabel(image, out, st, ct);
        if (repeatedCount) return repeatedCount;
        denseccl::Workspace ws;
        return ws.label(image, out, st, ct, connectivity);
    }
    if (cv::getNumThreads() > 1 && image.total() >= 350000) {
        advanced::ParallelWorkspace ws;
        return ws.label(image, out, st, ct, connectivity);
    }
    advanced::Workspace ws;
    return ws.label(image, out, st, ct, connectivity);
}

} // namespace ccl_dispatch
