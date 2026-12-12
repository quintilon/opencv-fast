#include "api.hpp"

#include <algorithm>
#include <cstring>
#include <iostream>
#include <vector>

int main()
{
    constexpr int count = 512;
    std::vector<cv::Rect> boxes(count, {0, 0, 8, 8});
    std::vector<float> scores(count, 1.f);
    for (int i = 0; i < 9; ++i)
    {
        // Nine distinct positions in the first nine samples select the heap.
        boxes[16*i] = {32*(i+1), 0, 8, 8};
        scores[16*i] = .5f;
    }
    for (const std::size_t cap : {0u, 3u, 4u, 5u, 20u})
    {
        std::vector<int> stockIndices, candidateIndices;
        std::vector<float> stockScores, candidateScores;
        constexpr auto method = cv::SoftNMSMethod::SOFTNMS_GAUSSIAN;
        cv::stock::softNMSBoxes(boxes, scores, stockScores, 0.f, .5f, stockIndices, cap, 1000.f, method);
        cv::candidate::softNMSBoxes(boxes, scores, candidateScores, 0.f, .5f, candidateIndices, cap, 1000.f, method);
        if (stockIndices.size() != (cap == 0 ? count : cap) || stockIndices != candidateIndices ||
            stockScores.size() != candidateScores.size() ||
            std::memcmp(stockScores.data(), candidateScores.data(), stockScores.size()*sizeof(float)) != 0)
            return 1;
        std::cout << "Exact stock match for repeatedly decayed heap, top_k=" << cap << '\n';
    }
}
