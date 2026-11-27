#pragma once
#include "kernel.hpp"
#include <array>

namespace advanced {

class ParallelWorkspace {
    static constexpr int maxStripes = 8;
    struct alignas(64) Stripe {
        Workspace local;
        detail::Bounds background;
        int firstRow = 0, pastRow = 0, offset = 0;
    };
    std::array<Stripe,maxStripes> stripes;
    Workspace global;

    static void clearRows(cv::Mat& dest, int begin, int end) {
        const size_t bytes = static_cast<size_t>(dest.cols)*sizeof(int);
        if (dest.isContinuous()) std::memset(dest.ptr(begin),0,bytes*(end-begin));
        else for (int y=begin; y<end; ++y) std::memset(dest.ptr(y),0,bytes);
    }

    void joinBorder(const Stripe& previous, const Stripe& next, int diagonal)
    {
        const auto& upper = previous.local;
        const auto& lower = next.local;
        if (upper.runs.empty() || lower.runs.empty() || upper.runs.back().y+1 != lower.runs.front().y) return;
        const int y = lower.runs.front().y;
        auto i = std::lower_bound(upper.runs.begin(),upper.runs.end(),y-1,
            [](const Workspace::Run& run, int row){return run.y < row;});
        auto j = lower.runs.begin();
        while (i != upper.runs.end() && j != lower.runs.end() && j->y == y) {
            if (i->end <= j->start-diagonal) { ++i; continue; }
            if (j->end <= i->start-diagonal) { ++j; continue; }
            const int a = previous.offset+upper.numbering[upper.nodes[i->component].parent]-1;
            const int b = next.offset+lower.numbering[lower.nodes[j->component].parent]-1;
            global.join(a,b);
            if (i->end <= j->end) ++i;
            else ++j;
        }
    }

public:
    int label(const cv::Mat& mask, cv::Mat& labels, cv::Mat* stats=nullptr,
              cv::Mat* centroids=nullptr, int connectivity=8)
    {
        const cv::Mat input = mask;
        const int h = input.rows, w = input.cols;
        const int n = std::min({maxStripes,cv::getNumThreads(),h});
        if (n <= 1) return global.label(input,labels,stats,centroids,connectivity);
        CV_Assert(input.dims == 2 && input.channels() == 1 && w > 0 &&
                  (input.depth() == CV_8U || input.depth() == CV_8S || input.depth() == CV_Bool));
        CV_Assert((connectivity == 8 || connectivity == 4) && (stats != nullptr) == (centroids != nullptr));
        labels.create(h,w,CV_32S);
        const bool overlapping = reinterpret_cast<uintptr_t>(input.datastart) < reinterpret_cast<uintptr_t>(labels.dataend)
            && reinterpret_cast<uintptr_t>(labels.datastart) < reinterpret_cast<uintptr_t>(input.dataend);
        cv::parallel_for_(cv::Range(0,n),[&](const cv::Range& ids){
            for(int i = ids.start; i < ids.end; ++i) {
                auto& p = stripes[i];
                p.firstRow = static_cast<int>(static_cast<int64_t>(h)*i/n);
                p.pastRow = static_cast<int>(static_cast<int64_t>(h)*(i+1)/n);
                p.local.extract(input,p.firstRow,p.pastRow,connectivity,stats != nullptr,p.background);
                p.local.order(false);
                if (!overlapping) clearRows(labels,p.firstRow,p.pastRow);
            }
        },n);

        global.nodes.clear(); global.roots.clear();
        detail::Bounds background;
        int active = 0;
        for (int i=0; i<n; ++i) {
            auto& p = stripes[i];
            p.offset = static_cast<int>(global.nodes.size());
            if (!p.local.roots.empty()) ++active;
            for (int root : p.local.roots) {
                const int index = static_cast<int>(global.nodes.size());
                global.nodes.push_back({index,p.local.nodes[root].first});
            }
            if (i) joinBorder(stripes[i-1],p,connectivity==8);
            const auto& b = p.background;
            if (b.xmin <= b.xmax) background.grow(b.xmin,b.xmax,b.ymin,b.ymax);
        }
        const int count = global.order(true);
        auto paint = [&](const cv::Range& ids) {
            for (int i=ids.start; i<ids.end; ++i) {
                auto& p = stripes[i];
                auto& local = p.local;
                if (overlapping) clearRows(labels,p.firstRow,p.pastRow);
                if (stats) local.moments.assign(local.roots.size()+1,{});
                for (const auto& run : local.runs) {
                    const int lid = local.numbering[local.nodes[run.component].parent];
                    const int gid = global.numbering[global.nodes[p.offset+lid-1].parent];
                    int* out = labels.ptr<int>(run.y);
                    std::fill(out+run.start,out+run.end,gid);
                    if (stats) local.moments[lid].add(run.start,run.end,run.y);
                }
            }
        };
        if (active > 1 || overlapping) cv::parallel_for_(cv::Range(0,n),paint,n);
        else if (active) paint(cv::Range(0,n));

        if (stats) {
            stats->create(count,5,CV_32S); centroids->create(count,2,CV_64F);
            global.moments.assign(count,{});
            for(int i=0; i<n; ++i) {
                const auto& p = stripes[i];
                for(size_t j=0; j<p.local.roots.size(); ++j) {
                    const auto& from = p.local.moments[j+1];
                    auto& to = global.moments[global.numbering[global.nodes[p.offset+j].parent]];
                    to.grow(from.xmin,from.xmax,from.ymin,from.ymax);
                    to.area += from.area; to.sx += from.sx; to.sy += from.sy;
                }
            }
            auto& bg = global.moments[0];
            static_cast<detail::Bounds&>(bg) = background;
            bg.area = static_cast<uint64_t>(w)*h;
            bg.sx = static_cast<uint64_t>(w)*(w-1)/2*h;
            bg.sy = static_cast<uint64_t>(h)*(h-1)/2*w;
            for(int i=1; i<count; ++i) {
                const auto& fg = global.moments[i];
                fg.save(*stats,*centroids,i);
                bg.area -= fg.area; bg.sx -= fg.sx; bg.sy -= fg.sy;
            }
            bg.save(*stats,*centroids,0);
        }
        return count;
    }
};
} // namespace advanced
