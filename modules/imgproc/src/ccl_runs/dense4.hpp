#pragma once
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <vector>
#include <unordered_map>
#include <array>
#if defined(__SSE2__)
#include <immintrin.h>
#endif

namespace denseccl4 {

// Four-connectivity joins horizontal runs only where foreground overlaps vertically.
class Workspace {
    using Word = uint64_t;
    struct Block {
        Word top, starts;
        int first, count;
    };
    struct Feature {
        int left=INT_MAX, right=-1, top=INT_MAX, bottom=-1;
        uint64_t area=0, sumX=0, sumY=0;

        void add(Word mask, int x, int y) {
            if (!mask) return;
            const int n=__builtin_popcountll(mask);
            const unsigned localSum =
                __builtin_popcountll(mask & 0xaaaaaaaaaaaaaaaaULL) +
                2 * __builtin_popcountll(mask & 0xccccccccccccccccULL) +
                4 * __builtin_popcountll(mask & 0xf0f0f0f0f0f0f0f0ULL) +
                8 * __builtin_popcountll(mask & 0xff00ff00ff00ff00ULL) +
                16 * __builtin_popcountll(mask & 0xffff0000ffff0000ULL) +
                32 * __builtin_popcountll(mask & 0xffffffff00000000ULL);
            left=std::min(left,x+__builtin_ctzll(mask));
            right=std::max(right,x+63-__builtin_clzll(mask));
            top=std::min(top,y);
            bottom=std::max(bottom,y);
            area+=n;
            sumX+=uint64_t(x)*n+localSum;
            sumY+=uint64_t(y)*n;
        }
        void addSpan(int x,int end,int y) {
            const int n=end-x;
            left=std::min(left,x); right=std::max(right,end-1);
            top=std::min(top,y); bottom=y;
            area+=n; sumX+=(uint64_t(x)+end-1)*n/2; sumY+=uint64_t(y)*n;
        }
        void merge(const Feature& b) {
            left=std::min(left,b.left); right=std::max(right,b.right);
            top=std::min(top,b.top); bottom=std::max(bottom,b.bottom);
            area+=b.area; sumX+=b.sumX; sumY+=b.sumY;
        }
    };
    // All three scratch tables are written before read. Value-initializing
    // their geometric worst-case capacity on every public call wastes bandwidth.
    std::unique_ptr<Block[]> blocks_;
    std::unique_ptr<int[]> slots_, parents_;
    size_t blockCapacity_=0, slotCapacity_=0;
    std::vector<int> next_, firstLabel_;
    std::vector<std::vector<Feature>> features_;
    std::vector<std::unordered_map<int,Feature>> cross_;
    int bands_=0, chunks_=0, slotsPerBand_=0;
    int bandBegin(int stripe,int stripes) const { return int(int64_t(bands_)*stripe/stripes); }
    int nodeBegin(int band) const { return 1+band*slotsPerBand_; }

    static Word lowBits(int n) { return n==64 ? ~Word(0) : (Word(1)<<n)-1; }
    static Word foreground(const uint8_t* row,int n) {
        Word mask=0; int i=0;
#if defined(__AVX512BW__)
        if(n==64) return _mm512_cmpneq_epi8_mask(_mm512_loadu_si512(row),_mm512_setzero_si512());
#elif defined(__AVX2__)
        for (;i+32<=n;i+=32) {
            auto v=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(row+i));
            mask |= Word(uint32_t(~_mm256_movemask_epi8(_mm256_cmpeq_epi8(v,_mm256_setzero_si256()))))<<i;
        }
#endif
#if defined(__SSE2__)
        for (;i+16<=n;i+=16) {
            auto v=_mm_loadu_si128(reinterpret_cast<const __m128i*>(row+i));
            mask |= Word(uint16_t(~_mm_movemask_epi8(_mm_cmpeq_epi8(v,_mm_setzero_si128()))))<<i;
        }
#endif
        for(;i<n;++i) mask |= Word(row[i]!=0)<<i;
        return mask;
    }

    // Return the first uninterrupted run and erase it from the pending bits.
    static Word takeRun(Word& pending) {
        const Word first=pending & -pending;
        const Word cleared=pending & (pending+first);
        const Word run=pending ^ cleared;
        pending=cleared; return run;
    }
    int root(int id) {
        while(parents_[id]!=id) {
            parents_[id]=parents_[parents_[id]];
            id=parents_[id];
        }
        return id;
    }
    int combine(int a,int b) {
        if(!a || a==b) return b;
        a=root(a); b=root(b);
        const int low=std::min(a,b);
        parents_[std::max(a,b)]=low; return low;
    }
    int above(const Block* upper,int k,Word run,int label) {
        const Block& p=upper[k];
        if(!(p.top&run)) return label;
        // One representative bit for each pair of vertically overlapping runs.
        const Word first=run & -run;
        Word hits=(p.starts & run) | (p.top & first);
        while(hits) {
            const Word bit=hits & -hits;
            const int offset=__builtin_popcountll(p.starts & ((bit-1)|bit))-1;
            label=combine(label,slots_[p.first+offset]);
            hits &= hits-1;
        }
        return label;
    }

    void firstPass(const cv::Mat& image,int stripe,int stripes) {
        const int band0=bandBegin(stripe,stripes);
        const int band1=bandBegin(stripe+1,stripes);
        int nextNode=nodeBegin(band0), nextSlot=nextNode-1;
        for(int band=band0;band<band1;++band) {
            const uint8_t* topRow=image.ptr<uint8_t>(band);
            Block* row=blocks_.get()+band*chunks_;
            const Block* upper=band==band0 ? nullptr : row-chunks_;
            for(int k=0;k<chunks_;++k) {
                const int x=64*k, n=std::min(64,image.cols-x);
                Block& b=row[k];
                b.top=foreground(topRow+x,n);
                Word occupied=b.top;
                b.starts=occupied & ~(occupied<<1); b.first=nextSlot;
                Word pending=occupied;
                while(pending) {
                    const Word run=takeRun(pending);
                    int label=0;
                    if((run&1) && k>0 && (row[k-1].top>>63))
                        label=slots_[nextSlot-1];
                    if(upper) label=above(upper,k,b.top & run,label);
                    if(!label) { label=nextNode++; parents_[label]=label; }
                    slots_[nextSlot++]=label;
                }
                b.count=nextSlot-b.first;
            }
        }
        next_[stripe]=nextNode;
    }

    void joinBoundary(int band) {
        Block* row=blocks_.get()+band*chunks_;
        for(int k=0;k<chunks_;++k) {
            const Block& b=row[k];
            Word pending=b.top; int slot=b.first;
            while(pending) {
                const Word run=takeRun(pending);
                above(row-chunks_,k,b.top & run,slots_[slot++]);
            }
        }
    }

    static void writeWord(int* dst,Word mask,int label,int n) {
        int i=0;
#if defined(__AVX512F__)
        const auto v=_mm512_set1_epi32(label);
        for(;i+16<=n;i+=16)
            _mm512_storeu_si512(dst+i,_mm512_maskz_mov_epi32(uint16_t(mask>>i),v));
#elif defined(__AVX2__)
        const auto bits=_mm256_setr_epi32(1,2,4,8,16,32,64,128);
        const auto v=_mm256_set1_epi32(label);
        for(;i+8<=n;i+=8) {
            auto bits8=_mm256_set1_epi32(int(uint8_t(mask>>i)));
            auto off=_mm256_cmpeq_epi32(_mm256_and_si256(bits8,bits),_mm256_setzero_si256());
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst+i),_mm256_andnot_si256(off,v));
        }
#endif
        for(;i<n;++i) dst[i]=((mask>>i)&1)?label:0;
    }
    struct Ranks {
        std::array<std::array<uint8_t,8>,256> table{};
        Ranks() {
            for (unsigned mask=0;mask<256;++mask) {
                unsigned rank=0;
                for (unsigned x=0;x<8;++x) {
                    rank+=(mask>>x)&1; table[mask][x]=uint8_t(rank);
                }
            }
        }
    };

    static void paint(int* dest,Word bits,Word starts,int n,int* before) {
        static const Ranks ranks;
        int j=0;
#if defined(__AVX2__)
        const auto lane=_mm256_setr_epi32(1,2,4,8,16,32,64,128);
        for(;j+8<=n;j+=8) {
            const unsigned m=(starts>>j)&255, act=(bits>>j)&255;
            const auto rank=_mm256_cvtepu8_epi32(_mm_loadl_epi64(
                    reinterpret_cast<const __m128i*>(ranks.table[m].data())));
            // Only ranks 0..4 can be selected by a width-eight run pattern.
            const auto vals=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(before));
            const auto ids=_mm256_permutevar8x32_epi32(vals,rank);
            const auto off=_mm256_cmpeq_epi32(_mm256_and_si256(lane,_mm256_set1_epi32(act)),_mm256_setzero_si256());
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dest+j),_mm256_andnot_si256(off,ids));
            before+=__builtin_popcount(m);
        }
#endif
        for(;j<n;++j) {
            before+=(starts>>j)&1;
            dest[j]=((bits>>j)&1)?*before:0;
        }
    }
    template<bool Stats>
    void emit(const cv::Mat& image,cv::Mat& labels,int stripe,int stripes,int numLabels) {
        const int lo=firstLabel_[stripe], hi=firstLabel_[stripe+1];
        if constexpr(Stats) {
            features_[stripe].assign(hi-lo+1,Feature{});
            cross_[stripe].clear();
        }
        const int y0=bandBegin(stripe,stripes),y1=bandBegin(stripe+1,stripes);
        // Seven sentinel lanes keep every short run-label vector load in bounds.
        alignas(32) int ids[40]={};
        for(int y=y0;y<y1;++y) {
            int* out=labels.ptr<int>(y);
            const Block* row=blocks_.get()+y*chunks_;
            for(int k=0;k<chunks_;++k) {
                const Block& b=row[k];
                const int x=k*64,n=std::min(64,image.cols-x);
                Word pending=b.top;
                for(int j=0;j<b.count;++j) {
                    const int id=parents_[slots_[b.first+j]];
                    ids[j+1]=id;
                    if constexpr(Stats) {
                        Word run=takeRun(pending);
                        auto& f=id<lo?cross_[stripe][id]:features_[stripe][id-lo+1];
                        f.addSpan(x+__builtin_ctzll(run),x+64-__builtin_clzll(run),y);
                    }
                }
                if(b.count<=1) writeWord(out+x,b.top,ids[1],n);
                else paint(out+x,b.top,b.starts,n,ids);
                if constexpr(Stats) features_[stripe][0].add(~b.top&lowBits(n),x,y);
            }
        }
    }
    static void publish(const Feature& f,int* stat,double* centroid) {
        if(f.area) {
            stat[0]=f.left; stat[1]=f.top;
            stat[2]=f.right-f.left+1; stat[3]=f.bottom-f.top+1; stat[4]=int(f.area);
            centroid[0]=double(f.sumX)/double(f.area); centroid[1]=double(f.sumY)/double(f.area);
        } else {
            stat[0]=-1; stat[1]=INT_MAX; stat[2]=stat[3]=stat[4]=0;
            centroid[0]=centroid[1]=std::numeric_limits<double>::quiet_NaN();
        }
    }

    // A mask without any horizontal or vertical edge has one component per
    // foreground pixel. Count and verify every word before choosing this path.
    int isolated(const cv::Mat& image,cv::Mat& labels,cv::Mat* stats,cv::Mat* centers) {
        if(image.total()<256) return 0;
        for (int i=0;i<5;++i) {
            const int y=int((2LL*i+1)*image.rows/10);
            const int n=std::min(image.cols,64);
            const int x=int((2LL*((i*3)%5)+1)*(image.cols-n)/10);
            const Word b=foreground(image.ptr<uint8_t>(y)+x,n);
            if ((b&(b<<1)) || __builtin_popcountll(b)*8<n) return 0;
        }
        const int threads=std::min(image.rows,std::max(cv::getNumThreads(),1));
        auto split=[&](auto job) {
            if(threads==1) { job(0,0,image.rows); return; }
            cv::parallel_for_(cv::Range(0,threads),[&](const cv::Range& r) {
                for(int s=r.start;s<r.end;++s)
                    job(s,int(int64_t(s)*image.rows/threads),int(int64_t(s+1)*image.rows/threads));
            },threads);
        };
        std::vector<int> count(image.rows+1), failed(threads);
        split([&](int s,int lo,int hi) {
            for(int y=lo;y<hi;++y) {
                const auto* row=image.ptr<uint8_t>(y);
                const auto* previous=y?image.ptr<uint8_t>(y-1):nullptr;
                Word left=0; int num=0;
                for(int x=0;x<image.cols;x+=64) {
                    const int n=std::min(64,image.cols-x);
                    const Word b=foreground(row+x,n);
                    if ((b & ((b<<1)|left)) || (previous && (b & foreground(previous+x,n)))) {
                        failed[s]=1;return;
                    }
                    left=b>>63; num+=__builtin_popcountll(b);
                }
                count[y+1]=num;
            }
        });
        if(std::find(failed.begin(),failed.end(),1)!=failed.end()) return 0;
        count[0]=1;
        for(int y=0;y<image.rows;++y) count[y+1]+=count[y];
        const int labelsCount=count.back();
        labels.create(image.rows,image.cols,CV_32S);
        std::vector<Feature> bg;
        if(stats) {
            stats->create(labelsCount,5,CV_32S); centers->create(labelsCount,2,CV_64F);
            bg.resize(threads);
        }
        split([&](int stripe,int lo,int hi) {
            for(int y=lo;y<hi;++y) {
                const auto* row=image.ptr<uint8_t>(y);
                int* out=labels.ptr<int>(y), id=count[y];
                int* stat=stats?stats->ptr<int>(0):nullptr;
                double* center=centers?centers->ptr<double>(0):nullptr;
                const size_t ss=stats?stats->step1():0,cs=centers?centers->step1():0;
                std::memset(out,0,size_t(image.cols)*sizeof(int));
                for(int x=0;x<image.cols;x+=64) {
                    const int n=std::min(64,image.cols-x);
                    Word b=foreground(row+x,n);
                    if(stats) bg[stripe].add(~b & lowBits(n),x,y);
                    while(b) {
                        const int xx=x+__builtin_ctzll(b); b&=b-1;
                        out[xx]=id;
                        if(stats) {
                            int* dst=stat+size_t(id)*ss; double* xy=center+size_t(id)*cs;
                            dst[0]=xx;dst[1]=y;dst[2]=dst[3]=dst[4]=1;
                            xy[0]=xx;xy[1]=y;
                        }
                        ++id;
                    }
                }
            }
        });
        if(stats) {
            for(int s=1;s<threads;++s) bg[0].merge(bg[s]);
            publish(bg[0],stats->ptr<int>(0),centers->ptr<double>(0));
        }
        return labelsCount;
    }

public:
    int label(const cv::Mat& image,cv::Mat& labels,cv::Mat* stats=nullptr,
              cv::Mat* centroids=nullptr,int connectivity=4) {
        CV_Assert(connectivity==4 && image.channels()==1 &&
                  (image.depth()==CV_8U || image.depth()==CV_8S));
        CV_Assert((stats==nullptr)==(centroids==nullptr));
        CV_Assert(image.rows>0 && image.cols>0);
        if(int count=isolated(image,labels,stats,centroids)) return count;
        bands_=image.rows; chunks_=1+(image.cols-1)/64;
        slotsPerBand_=1+(image.cols-1)/2;
        const size_t capacity=size_t(bands_)*slotsPerBand_, blocks=size_t(bands_)*chunks_;
        CV_Assert(capacity<INT_MAX);
        if(blocks>blockCapacity_) {
            blocks_.reset(new Block[blocks]); blockCapacity_=blocks;
        }
        if(capacity>slotCapacity_) {
            slots_.reset(new int[capacity]); parents_.reset(new int[capacity+1]);
            slotCapacity_=capacity;
        }
        labels.create(image.rows,image.cols,CV_32S);
        const int stripes=std::min(bands_,std::max(cv::getNumThreads(),1));
        next_.resize(stripes);
        auto stripeJob=[&](auto&& job) {
            if(stripes==1) { job(0); return; }
            cv::parallel_for_(cv::Range(0,stripes),[&](const cv::Range& range){
                for(int s=range.start;s<range.end;++s) job(s);
            },stripes);
        };
        stripeJob([&](int s){ firstPass(image,s,stripes); });
        for(int s=1;s<stripes;++s) joinBoundary(bandBegin(s,stripes));
        int count=1; firstLabel_.resize(stripes+1);
        for(int s=0;s<stripes;++s) {
            firstLabel_[s]=count;
            for(int i=nodeBegin(bandBegin(s,stripes));i<next_[s];++i)
                parents_[i]=(parents_[i]==i)?count++:parents_[parents_[i]];
        }
        firstLabel_[stripes]=count;
        if(stats) {
            features_.resize(stripes); cross_.resize(stripes);
            stripeJob([&](int s){emit<true>(image,labels,s,stripes,count);});
            stats->create(count,5,CV_32S); centroids->create(count,2,CV_64F);
            for(int s=1;s<stripes;++s) {
                features_[0][0].merge(features_[s][0]);
                for(const auto& it:cross_[s]) {
                    const int id=it.first;
                    const int owner=int(std::upper_bound(firstLabel_.begin(),firstLabel_.end(),id)-firstLabel_.begin())-1;
                    features_[owner][id-firstLabel_[owner]+1].merge(it.second);
                }
            }
            publish(features_[0][0],stats->ptr<int>(0),centroids->ptr<double>(0));
            stripeJob([&](int s) {
                const int lo=firstLabel_[s],hi=firstLabel_[s+1];
                for(int id=lo;id<hi;++id)
                    publish(features_[s][id-lo+1],stats->ptr<int>(id),centroids->ptr<double>(id));
            });
        } else {
            stripeJob([&](int s){emit<false>(image,labels,s,stripes,count);});
        }
        return count;
    }
};
} // namespace denseccl4
