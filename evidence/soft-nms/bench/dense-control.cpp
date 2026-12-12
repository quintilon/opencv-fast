// Repeat only the uncapped dense linear control with a longer sample.
#include "api.hpp"
#include <chrono>
#include <cstring>
#include <iostream>
#include <random>
int main()
{
    const std::vector<cv::Rect> boxes(4096, cv::Rect(0, 0, 100, 100));
    const std::vector<float> scores(boxes.size(), 1.f);
    std::vector<int> ids[2];
    std::vector<float> out[2];
    std::mt19937 rng(793487);
    std::cout << "round,first,stock_us,candidate_us\n";
    for (int r = -1; r < 61; ++r)
    {
        double time[2];
        const int first = rng() % 2;
        for (const int i : {first, 1 - first})
        {
            const auto fn = i ? cv::candidate::softNMSBoxes : cv::stock::softNMSBoxes;
            const auto start = std::chrono::steady_clock::now();
            fn(boxes, scores, out[i], 0.f, .5f, ids[i], 0, 1000.f, cv::SoftNMSMethod::SOFTNMS_LINEAR);
            time[i] = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count();
        }
        if (ids[0] != ids[1] || out[0].size() != scores.size() || out[1].size() != scores.size() ||
            std::memcmp(out[0].data(), out[1].data(), scores.size() * sizeof(float)))
            return 1;
        if (r >= 0)
            std::cout << r << ',' << first << ',' << time[0] << ',' << time[1] << '\n';
    }
}
