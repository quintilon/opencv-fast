#include "api.hpp"

#include <cfenv>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <vector>

static std::uint32_t bits(float value)
{
    std::uint32_t result;
    std::memcpy(&result, &value, sizeof(result));
    return result;
}

int main()
{
    const int originalRounding = std::fegetround();
    const std::vector<cv::Rect> boxes(128, {0, 0, 8, 8});
    std::vector<float> scores(boxes.size(), 0.f);
    scores[0] = 1.f;
    bool failed = false;
    for (const int mode : {FE_TONEAREST, FE_DOWNWARD, FE_UPWARD, FE_TOWARDZERO})
    {
        if (std::fesetround(mode) != 0)
            return 77;
        for (const std::size_t cap : {0u, 3u})
        {
            std::vector<int> stockIndices, candidateIndices;
            std::vector<float> stockScores, candidateScores;
            constexpr auto method = cv::SoftNMSMethod::SOFTNMS_LINEAR;
            cv::stock::softNMSBoxes(boxes, scores, stockScores, 0.f, .5f, stockIndices, cap, .5f, method);
            cv::candidate::softNMSBoxes(boxes, scores, candidateScores, 0.f, .5f, candidateIndices, cap, .5f, method);
            if (stockIndices.size() != (cap == 0 ? boxes.size() : cap) || stockIndices != candidateIndices ||
                stockScores.size() != candidateScores.size())
            {
                failed = true;
                std::cout << "Output size or indices differ" << '\n';
                continue;
            }
            std::size_t differing = 0;
            for (std::size_t i = 0; i < stockScores.size(); ++i)
            {
                if (bits(stockScores[i]) != bits(candidateScores[i]))
                {
                    if (differing++ == 0)
                        std::cout << "First differing index " << i << ": stock=0x" << std::hex << bits(stockScores[i])
                                  << " candidate=0x" << bits(candidateScores[i]) << std::dec << '\n';
                }
            }
            failed |= differing != 0;
            const char* modeName = mode == FE_TONEAREST ? "FE_TONEAREST" : mode == FE_DOWNWARD ? "FE_DOWNWARD" :
                                   mode == FE_UPWARD ? "FE_UPWARD" : "FE_TOWARDZERO";
            std::cout << modeName << " top_k=" << cap << " differing score bit patterns=" << differing << '\n';
        }
    }
    std::fesetround(originalRounding);
    return failed ? 1 : 0;
}
