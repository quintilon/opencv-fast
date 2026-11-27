// Exact centered odd raster ellipses, with OpenCV's neutral constant borders.
// Each 32-bit output block reads a 64-bit horizontally overlapping input block.
// A short-circuit on this block certifies all 32 pixels have reached an absorber.
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>
#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace {
using Word = std::uint32_t;
using Wide = std::uint64_t;
template<bool Dilate, typename T>
inline T combine(T a, T b) { if constexpr (Dilate) return a | b; else return a & b; }
template<bool Dilate> constexpr Word neutral() { return Dilate ? Word{0} : ~Word{0}; }

constexpr int radius_x(int r, int dy) {
    const int area = r*r - dy*dy;
    int floor = 0;
    while ((floor+1)*(floor+1) <= area) ++floor;
    return floor + (area-floor*floor > floor);
}
constexpr int group_end(int r, int start) {
    int last=start;
    while (last+1<=r && radius_x(r,last+1)==radius_x(r,start)) ++last;
    return last;
}

template<int Length, bool Dilate>
inline Wide window(Wide v) {
    if constexpr (Length==1) return v;
    else {
        constexpr int shift = Length/2;
        Wide shorter = window<Length-shift,Dilate>(v);
        return combine<Dilate>(shorter, shorter>>shift);
    }
}

// 'p' points to the packed word preceding the 32 output positions. Combining
// its upper 16 bits with the next 48 yields a halo on both sides. All reads
// are bounded by the one-word guards at the left and right ends of each row.
inline Wide halo(const Word* p) {
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
    Wide value;
    std::memcpy(&value,reinterpret_cast<const unsigned char*>(p)+2,sizeof(value));
    return value;
#else
    return (Wide(p[0])>>16) | (Wide(p[1])<<16) | (Wide(p[2])<<48);
#endif
}

template<int Radius, int Start, bool Dilate>
inline Word exact_block(const Word* center, std::ptrdiff_t pitch, Word previous) {
    constexpr int end = group_end(Radius,Start);
    constexpr int rx = radius_x(Radius,Start);
    Wide rows;
    if constexpr (Start==0) rows=halo(center);
    else rows=combine<Dilate>(halo(center-Start*pitch), halo(center+Start*pitch));
    for (int dy=Start+1; dy<=end; ++dy)
        rows = combine<Dilate>(rows, combine<Dilate>(halo(center-dy*pitch),halo(center+dy*pitch)));
    const Word part = Word(window<2*rx+1,Dilate>(rows) >> (16-rx));
    const Word result=combine<Dilate>(previous,part);
    if constexpr (end==Radius) return result;
    else {
        if (result==~neutral<Dilate>()) return result;
        return exact_block<Radius,end+1,Dilate>(center,pitch,result);
    }
}

template<bool Known>
Word pack_block(const unsigned char* src, int count, int threshold) {
#if defined(__AVX2__)
    if (count==32) {
        auto bytes = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src));
        if constexpr (!Known) {
            const auto bias=_mm256_set1_epi8(-128);
            const auto cutoff=_mm256_set1_epi8(static_cast<char>(threshold-128));
            bytes=_mm256_cmpgt_epi8(_mm256_xor_si256(bytes,bias),cutoff);
        }
        return static_cast<Word>(_mm256_movemask_epi8(bytes));
    }
#endif
    Word bits=0;
    for (int i=0;i<count;++i) bits |= Word(Known ? (src[i]>>7) : (src[i]>threshold))<<i;
    return bits;
}

inline void expand(Word bits, unsigned char* dst, int count) {
#if defined(__AVX2__)
    if (count==32) {
        const auto selectors=_mm256_setr_epi8(
            0,0,0,0,0,0,0,0,1,1,1,1,1,1,1,1,
            2,2,2,2,2,2,2,2,3,3,3,3,3,3,3,3);
        const auto masks=_mm256_setr_epi8(
            1,2,4,8,16,32,64,-128,1,2,4,8,16,32,64,-128,
            1,2,4,8,16,32,64,-128,1,2,4,8,16,32,64,-128);
        const auto bytes=_mm256_shuffle_epi8(_mm256_set1_epi32(static_cast<int>(bits)),selectors);
        const auto pixels=_mm256_cmpeq_epi8(_mm256_and_si256(bytes,masks),masks);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst),pixels);
        return;
    }
#endif
    for (int i=0;i<count;++i) dst[i]=static_cast<unsigned char>(-int((bits>>i)&1));
}

template<bool Known>
void pack_plane(const unsigned char* src, Word* base, int w, int h, int pitch,
                int threshold, Word border) {
    const int whole=w/32, rem=w%32;
    for (int y=0;y<h;++y) {
        const unsigned char* in=src+std::size_t(y)*w;
        Word* out=base+std::size_t(y)*pitch;
        for (int j=0;j<whole;++j) out[j]=pack_block<Known>(in+32*j,32,threshold);
        if (rem) {
            const Word tail = whole ? (pack_block<Known>(in+w-32,32,threshold) >> (32-rem))
                                    : pack_block<Known>(in,rem,threshold);
            out[whole]=tail | (border << rem);
        }
    }
}

enum class Output { Work, Bytes, Packed };

template<int R,bool D,Output Mode>
void pass(const Word* src, Word* work, void* output,
          int w,int h,int pitch, Word* occupancy=nullptr, const Word* reach=nullptr) {
    constexpr int group = R <= 7 ? 8 : 16;
    const int n=(w-1)/32+1;
    const int rem=w%32;
    for (int y=0;y<h;++y) {
        const Word* p=src+std::size_t(y)*pitch-1;
        for (int j=0;j<n;++j) {
            Word v;
            if constexpr (Mode == Output::Work)
                v=exact_block<R,0,D>(p+j,pitch,neutral<D>());
            else if (reach && !reach[std::size_t(y/group)*pitch+j])
                v=neutral<D>();
            else v=exact_block<R,0,D>(p+j,pitch,neutral<D>());
            if constexpr (Mode==Output::Bytes) expand(v,static_cast<unsigned char*>(output)+std::size_t(y)*w+32*j,(j==n-1 && rem)?rem:32);
            else if constexpr (Mode==Output::Packed) {
                if (j==n-1 && rem) v &= (Word{1}<<rem)-1;
                Wide* row=static_cast<Wide*>(output)+std::size_t(y)*((n+1)/2);
                if (j%2==0) row[j/2]=v;
                else row[j/2] |= Wide(v)<<32;
            } else {
                if (j==n-1 && rem) {
                    const Word mask=(Word{1}<<rem)-1;
                    v=(v&mask) | (neutral<!D>()&~mask);
                }
                work[std::size_t(y)*pitch+j]=v;
#ifndef MORPH_DISABLE_SUPPORT_BOUND
                occupancy[std::size_t(y/group)*pitch+j] |= v ^ neutral<!D>();
#endif
            }
        }
    }
}

template<int R,bool D,Output Mode>
int run(const unsigned char* src, void* dst, int w,int h,int op,int threshold) {
    const int pitch=(w-1)/32+3;
    const std::size_t count=std::size_t(pitch)*(h+2*R);
    const std::size_t offset=std::size_t(pitch)*R+1;
    std::vector<Word> plane(count,neutral<D>());
    if (threshold==-1) pack_plane<true>(src,plane.data()+offset,w,h,pitch,0,neutral<D>());
    else pack_plane<false>(src,plane.data()+offset,w,h,pitch,threshold,neutral<D>());
    if (op<2) pass<R,D,Mode>(plane.data()+offset,nullptr,dst,w,h,pitch);
    else {
        std::vector<Word> intermediate(count,neutral<!D>());
#ifdef MORPH_DISABLE_SUPPORT_BOUND
        pass<R,D,Output::Work>(plane.data()+offset,intermediate.data()+offset,nullptr,w,h,pitch);
        pass<R,!D,Mode>(intermediate.data()+offset,nullptr,dst,w,h,pitch);
#else
        constexpr int group = R <= 7 ? 8 : 16;
        const int groups = (h-1)/group+1;
        const int n = pitch-2;
        const std::size_t cells = std::size_t(groups+2)*pitch;
        std::vector<Word> occupancy(cells,0), reach(std::size_t(groups)*pitch);
        Word* tiles = occupancy.data()+pitch+1;
        pass<R,D,Output::Work>(plane.data()+offset,intermediate.data()+offset,nullptr,w,h,pitch,tiles);
        for (int by=0; by<groups; ++by) {
            const Word* band = tiles+std::size_t(by)*pitch;
            Word* flags = reach.data()+std::size_t(by)*pitch;
            for (int j=0; j<n; ++j) {
                const Word* p=band+j-1;
                Wide touched=halo(p-pitch) | halo(p) | halo(p+pitch);
                constexpr Wide keep=(~Wide{0} >> (32-2*R)) << (16-R);
                flags[j] = (touched&keep)!=0;
            }
        }
        pass<R,!D,Mode>(intermediate.data()+offset,nullptr,dst,w,h,pitch,nullptr,reach.data());
#endif
    }
    return 0;
}
template<int R, Output Mode>
int operate(const unsigned char* src,void* dst,int w,int h,int op,int threshold) {
    return (op==0 || op==2) ? run<R,false,Mode>(src,dst,w,h,op,threshold)
                            : run<R,true,Mode>(src,dst,w,h,op,threshold);
}

template<Output Mode>
int dispatch(const unsigned char* src,void* dst,
                         int w,int h,int k,int op,int threshold) {
    if (!src || !dst || w<=0 || h<=0 || h>std::numeric_limits<int>::max()-32 ||
        threshold < -1 || threshold > 255 || op<0 || op>3 ||
        std::size_t(w)>std::numeric_limits<std::ptrdiff_t>::max()/std::size_t(h)) return -1;
    try {
        switch(k) {
            case 3: return operate<1,Mode>(src,dst,w,h,op,threshold);
            case 5: return operate<2,Mode>(src,dst,w,h,op,threshold);
            case 7: return operate<3,Mode>(src,dst,w,h,op,threshold);
            case 9: return operate<4,Mode>(src,dst,w,h,op,threshold);
            case 11: return operate<5,Mode>(src,dst,w,h,op,threshold);
            case 15: return operate<7,Mode>(src,dst,w,h,op,threshold);
            case 21: return operate<10,Mode>(src,dst,w,h,op,threshold);
            case 31: return operate<15,Mode>(src,dst,w,h,op,threshold);
            default: return -1;
        }
    } catch (...) {return -2;}
}
}

extern "C" int binary_v2(const unsigned char* src, unsigned char* dst,
                         int w,int h,int k,int op,int threshold) {
    return dispatch<Output::Bytes>(src,dst,w,h,k,op,threshold);
}

// Each output row contains ceil(w/64) words; bit 0 is its left pixel.
// Bits to the right of the image in the final word are zero for every operation.
extern "C" int binary_v2_packed(const unsigned char* src, std::uint64_t* dst,
                                int w,int h,int k,int op,int threshold) {
    return dispatch<Output::Packed>(src,dst,w,h,k,op,threshold);
}
