#include "api.hpp"

#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#include <xmmintrin.h>

namespace {

constexpr unsigned denormalsAreZero = 1u << 6;
constexpr unsigned flushToZero = 1u << 15;

struct MxcsrRestore {
    const unsigned original = _mm_getcsr();

    ~MxcsrRestore()
    {
        _mm_setcsr(original);
    }
};

uint32_t scoreBits(float value)
{
    uint32_t bits;
    static_assert(sizeof(bits) == sizeof(value), "expected 32-bit float");
    std::memcpy(&bits, &value, sizeof(bits));
    return bits;
}

bool probe(int size, unsigned flag, const char* name)
{
    const MxcsrRestore restore;
    _mm_setcsr((restore.original & ~(denormalsAreZero | flushToZero)) | flag);

    std::vector<cv::Rect> boxes;
    for (int i = 0; i < size; ++i)
        boxes.emplace_back(i * 7, 0, 4, 4);
    std::vector<float> scores(size, std::numeric_limits<float>::denorm_min());
    scores.front() = 1.0f;

    std::vector<int> stockIndices, candidateIndices;
    std::vector<float> stockScores, candidateScores;
    constexpr auto method = cv::SoftNMSMethod::SOFTNMS_GAUSSIAN;
    cv::stock::softNMSBoxes(boxes, scores, stockScores, 0.0f, 0.0f, stockIndices, 0, 0.5f, method);
    cv::candidate::softNMSBoxes(boxes, scores, candidateScores, 0.0f, 0.0f, candidateIndices, 0, 0.5f, method);

    std::cout << name << " n=" << size;
    if (stockIndices != candidateIndices || stockScores.size() != scores.size() ||
        stockScores.size() != candidateScores.size()) {
        std::cout << " output lengths or index order differ\n";
        return false;
    }
    const uint32_t expectedTail = flag == 0 ? 1u : 0u;
    for (std::size_t i = 0; i < scores.size(); ++i) {
        const uint32_t expected = i == 0 ? 0x3f800000u : expectedTail;
        const uint32_t stock = scoreBits(stockScores[i]);
        const uint32_t candidate = scoreBits(candidateScores[i]);
        if (stock != expected || candidate != stock) {
            std::cout << " output position " << i << std::hex << " expected=0x" << expected
                      << " stock=0x" << stock << " candidate=0x" << candidate << std::dec << '\n';
            return false;
        }
    }
    std::cout << " matches stock\n";
    return true;
}

} // namespace
#endif

int main(int argc, char** argv)
{
    const bool flushModes = argc == 2 && std::string(argv[1]) == "--flush-modes";
    if (argc != 1 && !flushModes) {
        std::cerr << "Usage: " << argv[0] << " [--flush-modes]\n";
        return 2;
    }

#if defined(__x86_64__) || defined(_M_X64)
    int failures = 0;
    for (const int size : {32, 128}) {
        failures += !probe(size, 0, "MXCSR denormal flushing disabled");
        if (flushModes) {
            failures += !probe(size, denormalsAreZero, "DAZ");
            failures += !probe(size, flushToZero, "FTZ");
            failures += !probe(size, denormalsAreZero | flushToZero, "DAZ + FTZ");
        }
    }
    return failures == 0 ? 0 : 1;
#else
    std::cout << "MXCSR probe requires x86-64\n";
    return 77;
#endif
}
