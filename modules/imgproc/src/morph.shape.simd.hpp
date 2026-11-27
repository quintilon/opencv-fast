// Included inside the CPU optimization namespace of morph.simd.hpp.
#if CV_AVX2
#include "morph.large.ellipse.simd.hpp"
#include "morph.ellipse.certificate.simd.hpp"
namespace flat_shape {
using Byte = unsigned char;

template<bool Dilate> inline Byte extreme(Byte a, Byte b) {
    if constexpr (Dilate) return std::max(a, b);
    return std::min(a, b);
}
#if CV_AVX2
inline __m256i load(const Byte* p) { return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p)); }
inline void store(Byte* p, __m256i v) { _mm256_storeu_si256(reinterpret_cast<__m256i*>(p), v); }
template<bool Dilate> inline __m256i extreme(__m256i a, __m256i b) {
    if constexpr (Dilate) return _mm256_max_epu8(a, b);
    return _mm256_min_epu8(a, b);
}
#endif
template<bool Dilate> constexpr Byte neutral() { return Dilate ? 0 : 255; }

template<bool Dilate> void reduce(const Byte* a, const Byte* b, Byte* out, int n) {
    for (int x = 0; x < n; ++x) out[x] = extreme<Dilate>(a[x], b[x]);
}

static const Byte* row(const Byte* p, int y, int w) { return p + std::size_t(y) * w; }
static Byte* row(Byte* p, int y, int w) { return p + std::size_t(y) * w; }

template<bool Dilate, int FixedSize = 0>
void large_cross(const Byte* src, Byte* dst, int w, int h, int size) {
    const int k = FixedSize ? FixedSize : size;
    const int r = k / 2;
    const size_t paddedWidth = size_t(w) + 2 * r;
    AutoBuffer<Byte, (FixedSize == 31 ? 8192 : 1)> scratch(paddedWidth + w);
    Byte* horiz = scratch.data();
    Byte* prefix = horiz + paddedWidth;
    for (int base = 0; base < h; base += k) {
        const int count = std::min(k, h - base);
        // At i=count-1 the required suffix can extend beyond the output tile.
        Byte* last = row(dst, base + count - 1, w);
        const int split = std::min(h - 1, base + r);
        std::memcpy(last, row(src, split, w), w);
        for (int sy = split - 1; sy >= std::max(0, base + count - 1 - r); --sy)
            reduce<Dilate>(last, row(src, sy, w), last, w);
        for (int i = count - 2; i >= 0; --i) {
            const Byte* sample = row(src, std::max(0, base + i - r), w);
            reduce<Dilate>(row(dst, base + i + 1, w), sample, row(dst, base + i, w), w);
        }
        std::fill_n(prefix, w, neutral<Dilate>());
        for (int i = 0; i < count; ++i) {
            const int y = base + i;
            std::fill_n(horiz, r, neutral<Dilate>());
            std::memcpy(horiz + r, row(src, y, w), w);
            // The right padding was shortened by each preceding horizontal pass.
            std::fill_n(horiz + r + w, r, neutral<Dilate>());
            if (i && y + r < h)
                reduce<Dilate>(prefix, row(src, y + r, w), prefix, w);
            Byte* out = row(dst, y, w);
            if constexpr (FixedSize == 31) {
                // Four doublings produce the 16-pixel interval extrema.
                // Combine two overlapping intervals directly with the vertical result.
                Byte* horizontal = horiz;
                int span = 1;
                for (int offset : {1, 2, 4, 8}) {
                    span *= 2;
                    const int n = w + k - span;
                    int x = 0;
                    for (; x + 32 <= n; x += 32)
                        store(horizontal + x, extreme<Dilate>(load(horizontal + x),
                                                               load(horizontal + x + offset)));
                    for (; x < n; ++x)
                        horizontal[x] = extreme<Dilate>(horizontal[x], horizontal[x + offset]);
                }
                int x = 0;
                for (; x + 32 <= w; x += 32) {
                    auto hvalue = extreme<Dilate>(load(horizontal + x), load(horizontal + x + 15));
                    auto vvalue = extreme<Dilate>(load(out + x), load(prefix + x));
                    store(out + x, extreme<Dilate>(hvalue, vvalue));
                }
                for (; x < w; ++x)
                    out[x] = extreme<Dilate>(extreme<Dilate>(horizontal[x], horizontal[x+15]),
                                             extreme<Dilate>(out[x], prefix[x]));
            } else {
                int length = 1;
                while (length < k) {
                    const int shift = std::min(length, k - length);
                    length += shift;
                    reduce<Dilate>(horiz, horiz + shift, horiz, w + k - length);
                }
                for (int x = 0; x < w; ++x)
                    out[x] = extreme<Dilate>(out[x], extreme<Dilate>(prefix[x], horiz[x]));
            }
        }
    }
}

// Keep this uniform across dispatchers with different ellipse specializations.
template<bool Dilate>
#if defined(__GNUC__) || defined(__clang__)
__attribute__((noinline, aligned(64)))
#elif defined(_MSC_VER)
__declspec(noinline)
#endif
void cross31(const Byte* src, Byte* dst, int w, int h) {
    large_cross<Dilate,31>(src, dst, w, h, 31);
}

// For these small ellipses, all of the nontrivial horizontal radii
// form a consecutive sequence. Extend each span by its two endpoints,
// then combine the appropriate cached rows for the exact mask.
template<int K, int First, bool Dilate>
void small_ellipse(const Byte* src, Byte* dst, int w, int h) {
    constexpr int R = K / 2, groups = R - First + 1;
    const unsigned width = static_cast<unsigned>(w);
    std::vector<Byte> band(std::size_t(groups) * K * width);
    std::vector<Byte> padded(std::size_t(width) + 2 * R, neutral<Dilate>());
    std::array<int, K> radius;
    for (int dy = -R; dy <= R; ++dy)
        radius[dy + R] = cv::detail::canonicalEllipseRadius(R, dy);
    for (int sy = 0; sy < h + R; ++sy) {
        if (sy < h) {
            std::memcpy(padded.data() + R, row(src, sy, w), width);
            std::array<Byte*, groups> writers;
            for (int g = 0; g < groups; ++g)
                writers[g] = band.data() + (std::size_t(g) * K + sy % K) * width;
            int x = 0;
#if CV_AVX2
            for (; x + 32 <= w; x += 32) {
                const Byte* center = padded.data() + R + x;
                __m256i v = load(center);
                for (int j = 1; j <= First; ++j)
                    v = extreme<Dilate>(v, extreme<Dilate>(load(center-j), load(center+j)));
                store(writers[0]+x, v);
                for (int g = 1; g < groups; ++g) {
                    const int j = First + g;
                    v = extreme<Dilate>(v, extreme<Dilate>(load(center-j), load(center+j)));
                    store(writers[g]+x, v);
                }
            }
#endif
            for (; x < w; ++x) {
                const Byte* center = padded.data() + R + x;
                Byte v = center[0];
                for (int j = 1; j <= First; ++j)
                    v = extreme<Dilate>(v, extreme<Dilate>(center[-j], center[j]));
                writers[0][x] = v;
                for (int g = 1; g < groups; ++g) {
                    const int j = First + g;
                    v = extreme<Dilate>(v, extreme<Dilate>(center[-j], center[j]));
                    writers[g][x] = v;
                }
            }
        }
        if (sy < R) continue;
        const int y = sy - R;
        std::array<const Byte*, K> taps;
        for (int dy = -R; dy <= R; ++dy) {
            const int yy = std::clamp(y + dy, 0, h - 1);
            const int rx = radius[dy + R];
            taps[dy + R] = rx ? band.data() + (std::size_t(rx - First) * K + yy % K) * width
                              : row(src, yy, w);
        }
        Byte* out = row(dst, y, w);
        int x = 0;
#if CV_AVX2
        for (; x + 32 <= w; x += 32) {
            __m256i v = load(taps[0]+x);
            for (int j = 1; j < K; ++j) v = extreme<Dilate>(v, load(taps[j]+x));
            store(out+x, v);
        }
#endif
        for (; x < w; ++x) {
            Byte v = taps[0][x];
            for (int j = 1; j < K; ++j) v = extreme<Dilate>(v, taps[j][x]);
            out[x] = v;
        }
    }
}

struct Span { int radius, first, last, level, power; };
template<bool Dilate> void ellipse(const Byte* src, Byte* dst, int w, int h, int k) {
    const int r = k / 2;
    std::vector<Span> spans;
    int max_level = 0;
    for (int dy = 0; dy <= r; ++dy) {
        const int rx = cv::detail::canonicalEllipseRadius(r, dy);
        if (!spans.empty() && spans.back().radius == rx) { spans.back().last = dy; continue; }
        int level = 0;
        while ((2 << level) <= 2 * rx + 1) ++level;
        max_level = std::max(max_level, level);
        spans.push_back({rx, dy, dy, level, 1 << level});
    }
    constexpr int tile_width = 256, tile_height = 64;
    const int pitch = std::min(tile_width, w) + 2 * r;
    std::vector<Byte> levels(std::size_t(max_level + 1) * pitch);
    std::vector<Byte> filtered(std::min(tile_width, w));
    for (int y0 = 0; y0 < h; y0 += tile_height) {
        const int y1 = std::min(h, y0 + tile_height);
        for (int x0 = 0; x0 < w; x0 += tile_width) {
            const int n = std::min(tile_width, w - x0);
            for (int y = y0; y < y1; ++y)
                std::fill_n(row(dst, y, w) + x0, n, neutral<Dilate>());
            for (int sy = std::max(0, y0 - r); sy < std::min(h, y1 + r); ++sy) {
                const int first = std::max(0, x0 - r), last = std::min(w, x0 + n + r);
                Byte* padded = levels.data();
                const int left = first - x0 + r;
                std::fill_n(padded, left, neutral<Dilate>());
                std::memcpy(padded + left, row(src, sy, w) + first, last - first);
                std::fill(padded + left + last - first, padded + n + 2 * r, neutral<Dilate>());
                for (int l = 1; l <= max_level; ++l) {
                    const Byte* previous = row(padded, l - 1, pitch);
                    reduce<Dilate>(previous, previous + (1 << (l - 1)), row(padded, l, pitch),
                                   n + k - (1 << l));
                }
                for (const auto &s : spans) {
                    const Byte* a = row(padded, s.level, pitch) + r - s.radius;
                    const int shift = 2 * s.radius + 1 - s.power;
                    const Byte* span = a;
                    if (shift) {
                        reduce<Dilate>(a, a + shift, filtered.data(), n);
                        span = filtered.data();
                    }
                    auto merge_rows = [&](int begin, int end) {
                        for (int y = std::max(y0, begin); y < std::min(y1, end); ++y) {
                            Byte* out = row(dst, y, w) + x0;
                            reduce<Dilate>(out, span, out, n);
                        }
                    };
                    merge_rows(sy - s.last, sy - s.first + 1);
                    merge_rows(sy + std::max(1, s.first), sy + s.last + 1);
                }
            }
        }
    }
}

template<bool Dilate> void pass(const Byte* src, Byte* dst, int w, int h, int k, int shape) {
    if (shape == MORPH_CROSS) {
        if (k == 31) cross31<Dilate>(src, dst, w, h);
        else large_cross<Dilate>(src, dst, w, h, k);
    }
    else if (k == 7) small_ellipse<7,2,Dilate>(src, dst, w, h);
    else if (k == 9) small_ellipse<9,3,Dilate>(src, dst, w, h);
    else if (k == 11) small_ellipse<11,3,Dilate>(src, dst, w, h);
    else if (k == 15) small_ellipse<15,4,Dilate>(src, dst, w, h);
    else if (w >= 192 && h >= (k + 1) / 2 && ellipse_strips::supports(k)) {
        if ((k == 63 || k == 127) && w >= 384 && h >= k && w <= INT_MAX / 64 && h <= INT_MAX / 64)
            gate::select<!Dilate>(src, dst, w, h, k);
        else
            ellipse_strips::select<!Dilate>(src, dst, w, h, k);
    }
    else ellipse<Dilate>(src, dst, w, h, k);
}
}

#endif

bool flatShape8u(const uchar* src, uchar* dst, int w, int h, int k, int op, int shape)
{
#if CV_AVX2
    CV_INSTRUMENT_REGION();
    using flat_shape::pass;
    if (op == MORPH_ERODE) pass<false>(src, dst, w, h, k, shape);
    else if (op == MORPH_DILATE) pass<true>(src, dst, w, h, k, shape);
    else {
        Mat intermediate(h, w, CV_8U);
        if (op == MORPH_OPEN) {
            pass<false>(src, intermediate.ptr(), w, h, k, shape);
            pass<true>(intermediate.ptr(), dst, w, h, k, shape);
        } else {
            pass<true>(src, intermediate.ptr(), w, h, k, shape);
            pass<false>(intermediate.ptr(), dst, w, h, k, shape);
        }
    }
    return true;
#else
    CV_UNUSED(src); CV_UNUSED(dst); CV_UNUSED(w); CV_UNUSED(h); CV_UNUSED(k);
    CV_UNUSED(op); CV_UNUSED(shape);
    return false;
#endif
}
