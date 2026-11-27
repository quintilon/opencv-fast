// Included inside the AVX2 implementation namespace.
namespace certificate {
using Byte = unsigned char;
constexpr int B = 8;
struct alignas(32) Mask { Byte lane[B*B]; };
struct Fringe { int y,x; std::array<Mask,B*B> footprint; };

constexpr auto mask_rows() {
    std::array<std::array<std::array<Byte,B>, B+1>, B+1> rows{};
    for (int first = 0; first <= B; ++first)
        for (int end = first; end <= B; ++end)
            for (int x = first; x < end; ++x)
                rows[first][end][x] = 255;
    return rows;
}

template<int R>
struct Geometry {
    static constexpr int extent=(R+B-1)/B;
    std::array<int,2*extent+1> inner{},outer{};
    std::vector<Fringe> fringe;
    Geometry(){
        auto inside=[](int yy,int xx){
            constexpr ellipse_strips::Plan<R> p;
            return std::abs(yy)<=R && std::abs(xx)<=p.radii[p.group_for_dy[std::abs(yy)]];
        };
        for(int dy=-extent;dy<=extent;++dy){
            inner[dy+extent]=outer[dy+extent]=-1;
            for(int dx=-extent;dx<=extent;++dx){
                const int x=std::abs(dx)*B,y=std::abs(dy)*B;
                if(!inside(std::max(0,y-B+1),std::max(0,x-B+1)))continue;
                outer[dy+extent]=std::max(outer[dy+extent],std::abs(dx));
                if(inside(y+B-1,x+B-1)){
                    inner[dy+extent]=std::max(inner[dy+extent],std::abs(dx));continue;
                }
                Fringe region{};
                region.y=dy;region.x=dx;
                constexpr auto rows = mask_rows();
                constexpr ellipse_strips::Plan<R> plan;
                for (int sy = 0; sy < B; ++sy) {
                    for (int oy = 0; oy < B; ++oy) {
                        const int delta_y = std::abs(dy * B + sy - oy);
                        if (delta_y > R) continue;
                        const int rx = plan.radii[plan.group_for_dy[delta_y]];
                        for (int sx = 0; sx < B; ++sx) {
                            const int center = dx * B + sx;
                            const int left = std::clamp(center - rx, 0, B);
                            const int end = std::clamp(center + rx + 1, 0, B);
                            std::memcpy(region.footprint[sy*B+sx].lane + oy*B,
                                        rows[left][end].data(), B);
                        }
                    }
                }
                fringe.push_back(region);
            }
        }
    }
};

template<int R>
const Geometry<R>& get_geometry() {
    static const Geometry<R> geometry;
    return geometry;
}

template<bool E>
__m256i block_maxima(const Byte* src,int w,int height){
    const __m256i invert=_mm256_set1_epi8(E?-1:0);
    __m256i m=_mm256_setzero_si256();
    for(int y=0;y<height;++y)
        m=_mm256_max_epu8(m,_mm256_xor_si256(ellipse_strips::load32(src+std::size_t(y)*w),invert));
    m=_mm256_max_epu8(m,_mm256_srli_epi64(m,32));
    m=_mm256_max_epu8(m,_mm256_srli_epi64(m,16));
    return _mm256_max_epu8(m,_mm256_srli_epi64(m,8));
}

template<int R,bool E>
void pass(const Byte*src,Byte*dst,int w,int h){
    constexpr int D=Geometry<R>::extent;
    const auto& geom = get_geometry<R>();
    int nx=(w+7)/8,ny=(h+7)/8, stride=(nx+31)/32*32, pitch=stride+2*D;
    std::vector<Byte> maxgrid(std::size_t(ny+2*D)*pitch,0);
    std::vector<Byte> lower(std::size_t(ny)*stride,0),upper(lower.size());
    Byte* grid=maxgrid.data()+D*pitch+D;
    for(int by=0;by<ny;++by){
        int height=std::min(B,h-B*by);
        Byte* line=grid+std::size_t(by)*pitch;
        int x=0;
        for(;x+32<=w;x+=32){
            auto maxima=block_maxima<E>(src+std::size_t(B*by)*w+x,w,height);
            auto shuffle=_mm256_setr_epi8(0,8,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
                                        0,8,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1);
            maxima=_mm256_shuffle_epi8(maxima,shuffle);
            uint32_t four=static_cast<uint32_t>(_mm256_extract_epi16(maxima,0)) |
                (static_cast<uint32_t>(_mm256_extract_epi16(maxima,8))<<16);
            std::memcpy(line+x/B,&four,4);
        }
        for(;x<w;x+=B){
            Byte m=0; int width=std::min(B,w-x);
            for(int j=0;j<height;++j)for(int i=0;i<width;++i){
                Byte v=src[std::size_t(B*by+j)*w+x+i];
                m=std::max<Byte>(m,E?255-v:v);
            }
            line[x/B]=m;
        }
    }

    // On the coarse lattice reuse dyadic horizontal intervals for both masks.
    // Each row of the outer footprint bounds all possible contributors. Rows
    // of the inner footprint bound those common to all 64 outputs.
    const int rows=ny+2*D;
    const std::size_t plane=std::size_t(rows)*stride;
    std::vector<Byte> chords((D+1)*plane);
    constexpr int L=ellipse_strips::floor_log2(2*D+1)+1;
    std::vector<Byte> levels(std::size_t(L)*pitch);
    for(int y=0;y<rows;++y){
        const Byte* row=maxgrid.data()+std::size_t(y)*pitch;
        std::memcpy(levels.data(),row,pitch);
        for(int l=1;l<L;++l){
            const int offset=1<<(l-1), count=pitch-2*offset+1;
            auto make=[&](int x){
                const Byte* a=levels.data()+(l-1)*pitch+x;
                ellipse_strips::store32(levels.data()+l*pitch+x,_mm256_max_epu8(ellipse_strips::load32(a),ellipse_strips::load32(a+offset)));
            };
            for(int x=0;x+32<=count;x+=32)make(x);
            if(count%32)make(count-32);
        }
        for(int radius=0;radius<=D;++radius){
            int len=2*radius+1,l=ellipse_strips::floor_log2(len);
            const Byte* a=levels.data()+l*pitch+D-radius,*b=a+len-(1<<l);
            for(int x=0;x<stride;x+=32)
                ellipse_strips::store32(chords.data()+radius*plane+std::size_t(y)*stride+x,
                    _mm256_max_epu8(ellipse_strips::load32(a+x),ellipse_strips::load32(b+x)));
        }
    }

    std::size_t uncertain=0;
    for(int y=0;y<ny;++y)for(int x=0;x<stride;x+=32){
        auto lo=_mm256_setzero_si256(),hi=lo;
        for(int j=0;j<=2*D;++j){
            const auto base=std::size_t(y+j)*stride+x;
            if(geom.inner[j]>=0)lo=_mm256_max_epu8(lo,ellipse_strips::load32(chords.data()+geom.inner[j]*plane+base));
            if(geom.outer[j]>=0)hi=_mm256_max_epu8(hi,ellipse_strips::load32(chords.data()+geom.outer[j]*plane+base));
        }
        const auto index=std::size_t(y)*stride+x;
        ellipse_strips::store32(lower.data()+index,lo);
        ellipse_strips::store32(upper.data()+index,hi);
        unsigned different=~unsigned(_mm256_movemask_epi8(_mm256_cmpeq_epi8(lo,hi)));
        if(x+32>nx)different&=(1u<<(nx-x))-1;
        uncertain += _mm_popcnt_u32(different);
    }
    // A data-independent strip reduction bounds refinement cost on hard frames.
    if(uncertain*32>std::size_t(nx)*ny){
        ellipse_strips::pass<R,E>(src,dst,w,h);
        return;
    }
    const __m256i invert=_mm256_set1_epi8(E?-1:0);
    for(int by=0;by<ny;++by)for(int bx=0;bx<nx;++bx){
        const auto at=std::size_t(by)*stride+bx;
        auto a=_mm256_set1_epi8(lower[at]),b=a;
        if(lower[at]!=upper[at]){
            for(const Fringe& region:geom.fringe){
                int sy=(by+region.y)*B,sx=(bx+region.x)*B;
                if(grid[std::ptrdiff_t(by+region.y)*pitch+bx+region.x]<=lower[at])continue;
                int height=std::min(B,h-sy),width=std::min(B,w-sx);
                for(int y=0;y<height;++y)for(int x=0;x<width;++x){
                    Byte v=src[std::size_t(sy+y)*w+sx+x];
                    if constexpr(E)v=255-v;
                    if(v<=lower[at])continue;
                    auto broadcast=_mm256_set1_epi8(v);
                    const Mask& m=region.footprint[y*B+x];
                    a=_mm256_max_epu8(a,_mm256_and_si256(broadcast,ellipse_strips::load32(m.lane)));
                    b=_mm256_max_epu8(b,_mm256_and_si256(broadcast,ellipse_strips::load32(m.lane+32)));
                }
            }
        }
        alignas(32) Byte tile[64];
        ellipse_strips::store32(tile,_mm256_xor_si256(a,invert));
        ellipse_strips::store32(tile+32,_mm256_xor_si256(b,invert));
        int height=std::min(B,h-by*B),width=std::min(B,w-bx*B);
        for(int i=0;i<height;++i)std::memcpy(dst+std::size_t(B*by+i)*w+B*bx,tile+i*B,width);
    }
}
template<bool E>void select(const Byte*s,Byte*d,int w,int h,int k){
    if(k==31)pass<15,E>(s,d,w,h);
    else if(k==63)pass<31,E>(s,d,w,h);
    else pass<63,E>(s,d,w,h);
}
}

namespace gate {
using Byte = unsigned char;

template<int R>
struct SampleFootprint {
    static constexpr int extent = (R + 7) / 8;
    std::array<int, 2 * extent + 1> inner{}, outer{};

    constexpr SampleFootprint() {
        constexpr ellipse_strips::Plan<R> disk;
        auto inside = [&](int y, int x) {
            return y <= R && x <= disk.radii[disk.group_for_dy[y]];
        };
        for (int j = 0; j <= 2 * extent; ++j) {
            int y = (j > extent ? j - extent : extent - j) * 8;
            inner[j] = outer[j] = -1;
            for (int i = 0; i <= extent; ++i) {
                int x = i * 8;
                if (inside(y + 7, x + 7)) inner[j] = i;
                if (inside(std::max(0, y - 7), std::max(0, x - 7))) outer[j] = i;
            }
        }
    }
};

inline Byte max_lane(__m256i v) {
    __m128i m = _mm_max_epu8(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    m = _mm_max_epu8(m, _mm_srli_si128(m, 8));
    m = _mm_max_epu8(m, _mm_srli_si128(m, 4));
    m = _mm_max_epu8(m, _mm_srli_si128(m, 2));
    m = _mm_max_epu8(m, _mm_srli_si128(m, 1));
    return static_cast<Byte>(_mm_cvtsi128_si32(m));
}

template<int R, bool Erode>
Byte region_max(const Byte* source, int width, int height, int bx, int by,
                const std::array<int, 2 * SampleFootprint<R>::extent + 1>& spans) {
    constexpr int extent = SampleFootprint<R>::extent;
    const auto invert = _mm256_set1_epi8(Erode ? -1 : 0);
    Byte tail = 0;
    auto acc = _mm256_setzero_si256();
    for (int dy = -extent; dy <= extent; ++dy) {
        int radius = spans[dy + extent];
        if (radius < 0) continue;
        int y0 = std::max(0, (by + dy) * 8);
        int y1 = std::min(height, (by + dy + 1) * 8);
        int x0 = std::max(0, (bx - radius) * 8);
        int x1 = std::min(width, (bx + radius + 1) * 8);
        for (int y = y0; y < y1; ++y) {
            const Byte* row = source + std::size_t(y) * width;
            int x = x0;
            for (; x + 32 <= x1; x += 32) {
                auto v = _mm256_xor_si256(ellipse_strips::load32(row + x), invert);
                acc = _mm256_max_epu8(acc, v);
            }
            if (x < x1 && x1 - x0 >= 32) {
                auto v = _mm256_xor_si256(ellipse_strips::load32(row + x1 - 32), invert);
                acc = _mm256_max_epu8(acc, v);
            } else {
                for (; x < x1; ++x) tail = std::max<Byte>(tail, Erode ? 255 - row[x] : row[x]);
            }
        }
    }
    return std::max(max_lane(acc), tail);
}

template<int R, bool Erode>
bool try_certificate(const Byte* source, int width, int height) {
    constexpr SampleFootprint<R> footprint;
    int nx = (width + 7) / 8, ny = (height + 7) / 8;
    for (int i = 0; i < 12; ++i) {
        int col = i % 4, row = i / 4;
        int bx = (4 * col + 1 + (row * 2 + col) % 3) * nx / 16;
        int by = (4 * row + 1 + (col * 2 + row) % 3) * ny / 12;
        Byte lower = region_max<R, Erode>(source, width, height, bx, by, footprint.inner);
        if (lower == 255) continue;
        Byte upper = region_max<R, Erode>(source, width, height, bx, by, footprint.outer);
        if (lower != upper) return false;
    }
    return true;
}

template<int R, bool Erode>
void pass(const Byte* source, Byte* dst, int width, int height) {
    if (try_certificate<R, Erode>(source, width, height))
        certificate::pass<R, Erode>(source, dst, width, height);
    else
        ellipse_strips::pass<R, Erode>(source, dst, width, height);
}

template<bool Erode>
void select(const Byte* s, Byte* d, int w, int h, int k) {
    if (k == 31) pass<15, Erode>(s, d, w, h);
    else if (k == 63) pass<31, Erode>(s, d, w, h);
    else pass<63, Erode>(s, d, w, h);
}
} // namespace gate
