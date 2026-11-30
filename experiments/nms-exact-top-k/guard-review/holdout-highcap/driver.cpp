#include <opencv2/dnn.hpp>

#include <array>
#include <chrono>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
#include <vector>

namespace {

enum class Order { random, ascending, descending, equal };

struct Workload
{
    const char* name;
    int total;
    int eligible;
    int cap;
    Order order;
    int batches;
    bool clustered = false;
};

constexpr Workload workloads[] = {
    {"m96_k24_desc", 112, 96, 24, Order::descending, 256},
    {"m127_k126_desc", 143, 127, 126, Order::descending, 48},
    {"m200_k199_asc", 216, 200, 199, Order::ascending, 32},
    {"m200_k199_desc", 216, 200, 199, Order::descending, 32},
    {"m384_k383_asc_clustered", 400, 384, 383, Order::ascending, 32, true},
    {"m384_k383_desc_clustered", 400, 384, 383, Order::descending, 32, true},
    {"m384_k383_equal_clustered", 400, 384, 383, Order::equal, 32, true},
    {"m2048_k2047_asc", 2064, 2048, 2047, Order::ascending, 1},
    {"m2048_k2047_desc", 2064, 2048, 2047, Order::descending, 1},
    {"m8400_k8399_asc_clustered", 8416, 8400, 8399, Order::ascending, 1, true},
    {"m8400_k8399_desc_clustered", 8416, 8400, 8399, Order::descending, 1, true},
    {"m8400_k4200_desc_clustered", 8416, 8400, 4200, Order::descending, 1, true},
    {"m256_k256_control", 272, 256, 256, Order::random, 16},
    {"m8400_k8400_control", 8416, 8400, 8400, Order::random, 1, true},
    {"m8400_k8401_control", 8416, 8400, 8401, Order::random, 1, true},
};

struct Frame
{
    std::vector<cv::Rect> boxes;
    std::vector<float> scores;
};

constexpr float scoreThreshold = 0.25f;

Frame makeFrame(const Workload& workload, unsigned seed)
{
    Frame frame;
    frame.boxes.reserve(workload.total);
    frame.scores.reserve(workload.total);
    std::mt19937 rng(seed);
    int found = 0;
    for (int i = 0; i < workload.total; ++i)
    {
        const int group = static_cast<int>(rng() % (workload.clustered ? 12 : 160));
        const int jitter = workload.clustered ? 5 : 35;
        const int x = (group % 16) * 42 + static_cast<int>(rng() % jitter);
        const int y = (group / 16) * 42 + static_cast<int>(rng() % jitter);
        const int size = workload.clustered ? 80 + static_cast<int>(rng() % 10)
                                            : 20 + static_cast<int>(rng() % 70);
        frame.boxes.emplace_back(x, y, size, size + static_cast<int>(rng() % 7));
        const float randomScore = 0.5f + static_cast<float>(rng() % 65536) / 131072.0f;
        const int eligibleByHere = (i + 1) * workload.eligible / workload.total;
        if (eligibleByHere == found)
        {
            frame.scores.push_back(scoreThreshold);
            continue;
        }
        float score = randomScore;
        if (workload.order == Order::ascending)
            score = 0.5f + 0.5f * static_cast<float>(found) / workload.eligible;
        if (workload.order == Order::descending)
            score = 1.0f - 0.5f * static_cast<float>(found) / workload.eligible;
        if (workload.order == Order::equal)
            score = 0.75f;
        frame.scores.push_back(score);
        ++found;
    }
    return frame;
}

void run(const Frame& frame, int cap, std::vector<int>& indices)
{
    cv::dnn::NMSBoxes(frame.boxes, frame.scores, scoreThreshold, 0.5f, indices, 1.0f, cap);
}

} // namespace

int main(int argc, char** argv)
{
    if (argc != 2)
        return 2;
    const auto seed = static_cast<unsigned>(std::stoul(argv[1]));
    cv::setNumThreads(1);
    std::cout << std::setprecision(10);

    for (const Workload& workload : workloads)
    {
        std::array<Frame, 8> frames;
        std::vector<int> indices;
        std::uint64_t digest = 14695981039346656037ull;
        for (size_t i = 0; i < frames.size(); ++i)
        {
            frames[i] = makeFrame(workload, seed + 113u * static_cast<unsigned>(i));
            run(frames[i], workload.cap, indices);
            digest = (digest ^ indices.size()) * 1099511628211ull;
            for (int index : indices)
                digest = (digest ^ static_cast<unsigned>(index)) * 1099511628211ull;
        }

        const auto started = std::chrono::steady_clock::now();
        for (int batch = 0; batch < workload.batches; ++batch)
            for (const auto& frame : frames)
                run(frame, workload.cap, indices);
        const double nanos = std::chrono::duration<double, std::nano>(
            std::chrono::steady_clock::now() - started).count();
        std::cout << workload.name << ',' << workload.eligible << ',' << workload.cap << ','
                  << nanos / (workload.batches * frames.size()) << ',' << std::hex << digest
                  << std::dec << '\n';
    }
}
