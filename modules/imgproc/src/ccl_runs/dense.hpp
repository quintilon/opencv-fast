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
#if defined(__SSE2__)
#include <immintrin.h>
#endif

namespace denseccl {

// Each 2-row band is divided into 64-column words. Within a band, adjacent
// nonempty columns must touch under 8-connectivity, even across a diagonal.
class Workspace {
    using Word = uint64_t;
    struct Block {
        Word top, bottom, starts;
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
    std::vector<int> next_;
    std::vector<std::vector<Feature>> features_;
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
    int above(const Block* upper, int k, Word top, int label) {
        if(!top) return label;
        const Block& p=upper[k];
        if((top&1) && k>0 && (upper[k-1].bottom>>63)) {
            const Block& left=upper[k-1];
            label=combine(label,slots_[left.first+left.count-1]);
        }
        Word hits=p.bottom & (top | (top<<1) | (top>>1));
        while(hits) {
            const Word bit=hits & -hits;
            const Word through=(bit-1)|bit;
            const int offset=__builtin_popcountll(p.starts & through)-1;
            label=combine(label,slots_[p.first+offset]);
            // The remaining hits inside this same upper run are redundant.
            const Word gaps=~(p.top | p.bottom) & ~(bit-1);
            const Word gap=gaps & -gaps;
            hits &= ~(gap-1);
        }
        if((top>>63) && k+1<chunks_ && (upper[k+1].bottom&1))
            label=combine(label,slots_[upper[k+1].first]);
        return label;
    }

    void firstPass(const cv::Mat& image,int stripe,int stripes) {
        const int band0=bandBegin(stripe,stripes);
        const int band1=bandBegin(stripe+1,stripes);
        int nextNode=nodeBegin(band0), nextSlot=nextNode-1;
        for(int band=band0;band<band1;++band) {
            const uint8_t* topRow=image.ptr<uint8_t>(band*2);
            const uint8_t* bottomRow=band*2+1<image.rows ? image.ptr<uint8_t>(band*2+1) : nullptr;
            Block* row=blocks_.get()+band*chunks_;
            const Block* upper=band==band0 ? nullptr : row-chunks_;
            for(int k=0;k<chunks_;++k) {
                const int x=64*k, n=std::min(64,image.cols-x);
                Block& b=row[k];
                b.top=foreground(topRow+x,n); b.bottom=bottomRow?foreground(bottomRow+x,n):0;
                Word occupied=b.top|b.bottom;
                b.starts=occupied & ~(occupied<<1); b.first=nextSlot;
                Word pending=occupied;
                while(pending) {
                    const Word run=takeRun(pending);
                    int label=0;
                    if((run&1) && k>0 && ((row[k-1].top|row[k-1].bottom)>>63))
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
            Word pending=b.top|b.bottom; int slot=b.first;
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
#elif defined(__SSE2__)
        const __m128i positions = _mm_setr_epi32(1, 2, 4, 8);
        const __m128i value = _mm_set1_epi32(label);
        const __m128i zero = _mm_setzero_si128();
        for (; i + 4 <= n; i += 4)
        {
            const __m128i bits = _mm_set1_epi32(static_cast<int>((mask >> i) & 0xf));
            const __m128i off = _mm_cmpeq_epi32(_mm_and_si128(bits, positions), zero);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), _mm_andnot_si128(off, value));
        }
#endif
        for(;i<n;++i) dst[i]=((mask>>i)&1)?label:0;
    }
    static void writeBits(int* dst,Word bits,int label) {
        while(bits) { dst[__builtin_ctzll(bits)]=label; bits&=bits-1; }
    }
    template<bool Stats>
    void emit(const cv::Mat& image,cv::Mat& labels,int stripe,int stripes,int numLabels) {
        Feature* feats=nullptr;
        if constexpr(Stats) {
            features_[stripe].assign(numLabels,Feature{});
            feats=features_[stripe].data();
        }
        const int band0=bandBegin(stripe,stripes),band1=bandBegin(stripe+1,stripes);
        for(int band=band0;band<band1;++band) {
            const int y=band*2;
            int* topOut=labels.ptr<int>(y);
            int* bottomOut=y+1<image.rows?labels.ptr<int>(y+1):nullptr;
            const Block* row=blocks_.get()+band*chunks_;
            for(int k=0;k<chunks_;++k) {
                const Block& b=row[k];
                const int x=64*k,n=std::min(64,image.cols-x);
                const int common=b.count?parents_[slots_[b.first]]:0;
                writeWord(topOut+x,b.top,common,n);
                if(bottomOut) writeWord(bottomOut+x,b.bottom,common,n);
                Word topCommon=b.top,bottomCommon=b.bottom;
                // Most words in dense masks have only one final component,
                // even when the first pass found several provisional runs.
                int j=1;
                for(;j<b.count && parents_[slots_[b.first+j]]==common;++j) {}
                if(j<b.count) {
                    Word pending=b.top|b.bottom;
                    for(int i=0;i<j;++i) takeRun(pending);
                    for(;j<b.count;++j) {
                        const Word run=takeRun(pending);
                        const int label=parents_[slots_[b.first+j]];
                        if(label==common) continue;
                        const Word t=b.top & run, d=b.bottom & run;
                        writeBits(topOut+x,t,label);
                        if(bottomOut) writeBits(bottomOut+x,d,label);
                        if constexpr(Stats) {
                            topCommon^=t; bottomCommon^=d;
                            feats[label].add(t,x,y); feats[label].add(d,x,y+1);
                        }
                    }
                }
                if constexpr(Stats) {
                    const Word valid=lowBits(n);
                    feats[0].add(~b.top & valid,x,y);
                    if(bottomOut) feats[0].add(~b.bottom & valid,x,y+1);
                    if(common) { feats[common].add(topCommon,x,y); feats[common].add(bottomCommon,x,y+1); }
                }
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

public:
    int label(const cv::Mat& image,cv::Mat& labels,cv::Mat* stats=nullptr,
              cv::Mat* centroids=nullptr,int connectivity=8) {
        CV_Assert(connectivity==8 && image.channels()==1 &&
                  (image.depth()==CV_8U || image.depth()==CV_8S));
        CV_Assert((stats==nullptr)==(centroids==nullptr));
        CV_Assert(image.rows>0 && image.cols>0);
        bands_=1+(image.rows-1)/2; chunks_=1+(image.cols-1)/64;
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
        int count=1;
        for(int s=0;s<stripes;++s) {
            for(int i=nodeBegin(bandBegin(s,stripes));i<next_[s];++i)
                parents_[i]=(parents_[i]==i)?count++:parents_[parents_[i]];
        }
        if(stats) {
            features_.resize(stripes);
            stripeJob([&](int s){emit<true>(image,labels,s,stripes,count);});
            stats->create(count,5,CV_32S); centroids->create(count,2,CV_64F);
            for(int l=0;l<count;++l) {
                Feature f=features_[0][l];
                for(int s=1;s<stripes;++s) f.merge(features_[s][l]);
                publish(f,stats->ptr<int>(l),centroids->ptr<double>(l));
            }
        } else {
            stripeJob([&](int s){emit<false>(image,labels,s,stripes,count);});
        }
        return count;
    }
};
} // namespace denseccl
