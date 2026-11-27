#pragma once

#include "dense4.hpp"
#include "repeated.hpp"
#include "sparse_parallel.hpp"

namespace optional4 {

// Four-connected numbering follows the first pixel in row-major order.
// Collapsing consecutive rows with *identical binary occupancy* preserves
// that order as well as every horizontal and vertical edge between components.
inline int tryRepeated(const cv::Mat& image,cv::Mat& labels,cv::Mat* stats,cv::Mat* centers) {
    using repeated::detail::Slice;
    if(!repeated::detail::likelyRepeated(image)) return 0;
    const int h=image.rows,w=image.cols;
    std::vector<Slice> slices;
    for(int y=0;y<h;++y) {
        if(!slices.empty() && repeated::detail::sameRow(image.ptr(y-1),image.ptr(y),w))
            slices.back().end=y+1;
        else
            slices.push_back({y,y+1,int(slices.size())});
    }
    if(slices.size()>size_t(h/2)) return 0;
    cv::Mat compact(int(slices.size()),w,CV_8U),compactLabels;
    for(const auto& s:slices)
        std::memcpy(compact.ptr(s.representative),image.ptr(s.first),w);
    denseccl4::Workspace workspace;
    const int count=workspace.label(compact,compactLabels,nullptr,nullptr,4);
    if(stats) repeated::detail::collect(compactLabels,slices,count,*stats,*centers);
    labels.create(h,w,CV_32S);
    auto expand=[&](const cv::Range& rows) {
        auto s=std::lower_bound(slices.begin(),slices.end(),rows.start,
            [](const Slice& slice,int y){return slice.end<=y;});
        for(int y=rows.start;y<rows.end;++y) {
            if(y==s->end) ++s;
            std::memcpy(labels.ptr(y),compactLabels.ptr(s->representative),size_t(w)*sizeof(int));
        }
    };
    const int threads=cv::getNumThreads();
    if(threads>1 && image.total()>=262144)
        cv::parallel_for_(cv::Range(0,h),expand,threads);
    else
        expand(cv::Range(0,h));
    return count;
}

// Sampling only selects a kernel. Every dispatched path computes the full
// four-connected output and does not depend on sample representativeness.
inline int run(const cv::Mat& image,cv::Mat& labels,cv::Mat* stats,cv::Mat* centers) {
    if(image.cols>=32) {
        int transitions=0;
        for(int i=0;i<16;++i) {
            const int y=int(int64_t(2*i+1)*image.rows/32);
            const int x=int(int64_t(2*((i*7)%16)+1)*(image.cols-32)/32);
            uint32_t v=repeated::detail::sampleWord(image.ptr(y)+x);
            transitions+=__builtin_popcount((v^(v>>1))&0x7fffffffU);
        }
        if(transitions>16) {
            if(int count=tryRepeated(image,labels,stats,centers)) return count;
            denseccl4::Workspace workspace;
            return workspace.label(image,labels,stats,centers,4);
        }
    }
    if(cv::getNumThreads()>1 && image.total()>=350000) {
        advanced::ParallelWorkspace workspace;
        return workspace.label(image,labels,stats,centers,4);
    }
    advanced::Workspace workspace;
    return workspace.label(image,labels,stats,centers,4);
}
} // namespace optional4
