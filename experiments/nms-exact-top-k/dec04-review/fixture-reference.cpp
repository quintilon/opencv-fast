#include <opencv2/dnn.hpp>
#include <algorithm>
#include <cstdint>
#include <iostream>
#include <random>
#include <vector>
using cv::Rect;
struct Param {int eligible,cap,order;};
const Param params[]={
    {128,32,0},
    {255,63,0},
    {255,64,0},
    {256,64,0},
    {256,1,0},
    {256,65,0},
    {256,255,0},
    {256,0,0},
    {256,64,1},
    {256,64,2},
    {8400,32,0},
    {8400,300,0},
    {8400,32,1},
    {8400,32,2}
};
int main(){ cv::setNumThreads(1);for(const auto& param:params){
    const int eligible = param.eligible;
    const int topK = param.cap;
    const int scoreOrder = param.order;
    const float scoreThreshold = 0.25f;
    std::mt19937 rng(0x27cd66b5);
    std::vector<Rect> boxes;
    std::vector<float> scores;
    // Add a small number of filtered scores to exercise the public filtering step.
    // Exactly 'eligible' scores exceed the threshold, including at gate boundaries.
    for (int i = 0; i < eligible + 16; ++i)
    {
        const int group = static_cast<int>(rng() % 160);
        const int x = (group % 16) * 42 + static_cast<int>(rng() % 35);
        const int y = (group / 16) * 42 + static_cast<int>(rng() % 35);
        const int size = 20 + static_cast<int>(rng() % 70);
        boxes.emplace_back(x, y, size, size + static_cast<int>(rng() % 7));
        const unsigned randomScore = rng() % 65536;
        float score = 0.5f + static_cast<float>(randomScore) / 131072.0f;
        if (scoreOrder == 1)
            score = 0.5f + 0.5f * static_cast<float>(i) / static_cast<float>(eligible);
        if (scoreOrder == 2)
            score = 0.75f;
        scores.push_back(i < eligible ? score : scoreThreshold);
    }

    if (eligible != static_cast<int>(std::count_if(scores.begin(), scores.end(),
        [scoreThreshold](float score) { return score > scoreThreshold; }))) return 3;
    std::vector<int> indices;
    cv::dnn::NMSBoxes(boxes,scores,scoreThreshold,0.5f,indices,1.0f,topK);
    std::uint64_t digest=14695981039346656037ull;
    digest=(digest^indices.size())*1099511628211ull;
    for(int index:indices)digest=(digest^static_cast<unsigned>(index))*1099511628211ull;
    std::cout << std::hex << digest << std::dec << '\n';
} }
