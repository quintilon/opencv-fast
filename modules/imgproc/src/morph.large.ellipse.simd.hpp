// Included in the CPU optimization namespace when AVX2 is available.
namespace ellipse_strips {
using Byte = unsigned char;

inline __m256i load32(const Byte* p) {
    return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
}

inline void store32(Byte* p, __m256i value) {
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(p), value);
}

template<bool Erode>
inline __m256i combine(__m256i a, __m256i b) {
    if constexpr (Erode) return _mm256_min_epu8(a, b);
    return _mm256_max_epu8(a, b);
}

constexpr int floor_log2(int value) {
    int result = 0;
    while (value >= 2) {
        ++result;
        value /= 2;
    }
    return result;
}

template<int Radius>
struct Plan {
    std::array<int, Radius + 1> radii{};
    std::array<int, Radius + 1> group_for_dy{};
    int groups = 0;

    constexpr Plan() {
        for (int dy = 0; dy <= Radius; ++dy) {
            int squared = Radius * Radius - dy * dy;
            int rx = 0;
            while ((rx + 1) * (rx + 1) <= squared) ++rx;
            rx += squared - rx * rx > rx;
            if (!groups || radii[groups - 1] != rx) radii[groups++] = rx;
            group_for_dy[dy] = groups - 1;
        }
    }
};

// Power-of-two horizontal intervals answer each distinct chord with two
// overlapping reads. Store each chord once per source row. Merge the exact
// footprint's source rows into eight independent, register-resident vectors.
template<int Radius, bool Erode>
void pass(const Byte* src, Byte* dst, int w, int h) {
    constexpr Plan<Radius> plan;
    constexpr int kernel = 2 * Radius + 1;
    constexpr int groups = plan.groups;
    constexpr int strip = 256;
    constexpr int pitch = strip + ((2 * Radius + 31) / 32) * 32;
    constexpr int levels_count = floor_log2(kernel) + 1;
    constexpr int ring_rows = 1 << levels_count;
    constexpr Byte neutral = Erode ? 255 : 0;

    std::unique_ptr<Byte[]> ring(new Byte[std::size_t(ring_rows) * groups * strip]);
    alignas(32) Byte levels[levels_count][pitch];
    for (int x0 = 0; x0 < w; x0 += strip) {
        const int n = std::min(strip, w - x0);
        for (int step = 0; step < h + Radius; ++step) {
            if (step < h) {
                int left = std::min(Radius, x0);
                int right = std::min(Radius, w - x0 - n);
                std::fill_n(levels[0], Radius - left, neutral);
                std::memcpy(levels[0] + Radius - left,
                            src + std::size_t(step) * w + x0 - left, n + left + right);
                std::fill(levels[0] + Radius + n + right, levels[0] + pitch, neutral);
                for (int l = 1; l < levels_count; ++l) {
                    int valid = strip + 2 * Radius - ((1 << l) - 1);
                    auto make_interval = [&](int x) {
                        store32(levels[l] + x,
                                combine<Erode>(load32(levels[l - 1] + x),
                                               load32(levels[l - 1] + x + (1 << (l - 1)))));
                    };
                    for (int x = 0; x + 32 <= valid; x += 32) make_interval(x);
                    if (valid % 32) make_interval(valid - 32);
                }
                Byte* base = ring.get() + std::size_t(step & (ring_rows - 1)) * groups * strip;
                for (int g = 0; g < groups; ++g) {
                    int radius = plan.radii[g], length = 2 * radius + 1;
                    int l = floor_log2(length);
                    const Byte* a = levels[l] + Radius - radius;
                    const Byte* b = a + length - (1 << l);
                    for (int x = 0; x < strip; x += 32)
                        store32(base + g * strip + x, combine<Erode>(load32(a + x), load32(b + x)));
                }
            }
            if (step < Radius) continue;
            int y = step - Radius;
            __m256i result[strip / 32];
            for (auto& v : result) v = _mm256_set1_epi8(neutral);
            int first = std::max(0, Radius - y);
            int last = std::min(kernel, h + Radius - y);
            for (int j = first; j < last; ++j) {
                int sy = y + j - Radius;
                int g = plan.group_for_dy[std::abs(j - Radius)];
                const Byte* chord = ring.get() +
                    (std::size_t(sy & (ring_rows - 1)) * groups + g) * strip;
                for (int x = 0; x < strip; x += 32)
                    result[x / 32] = combine<Erode>(result[x / 32], load32(chord + x));
            }
            Byte* out = dst + std::size_t(y) * w + x0;
            for (int x = 0; x < n; x += 32) {
                if (x + 32 <= n) store32(out + x, result[x / 32]);
                else {
                    alignas(32) Byte tail[32];
                    store32(tail, result[x / 32]);
                    std::memcpy(out + x, tail, n - x);
                }
            }
        }
    }
}

inline bool supports(int k) {
    switch (k) {
    case 29: case 31: case 33: case 63: case 65: case 127: case 129:
        return true;
    default:
        return false;
    }
}

template<bool Erode>
void select(const Byte* src, Byte* dst, int w, int h, int k) {
    switch (k) {
    case 29: pass<14, Erode>(src, dst, w, h); break;
    case 31: pass<15, Erode>(src, dst, w, h); break;
    case 33: pass<16, Erode>(src, dst, w, h); break;
    case 63: pass<31, Erode>(src, dst, w, h); break;
    case 65: pass<32, Erode>(src, dst, w, h); break;
    case 127: pass<63, Erode>(src, dst, w, h); break;
    case 129: pass<64, Erode>(src, dst, w, h); break;
    }
}
} // namespace ellipse_strips
