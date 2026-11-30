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
    {"tiny_32_k1", 48, 32, 1, Order::random, 1024},
    {"small_64_k16", 80, 64, 16, Order::random, 512},
    {"small_64_k16_ascending", 80, 64, 16, Order::ascending, 512},
    {"small_128_k32", 144, 128, 32, Order::random, 256},
    {"small_128_k32_ascending", 144, 128, 32, Order::ascending, 256},
    {"small_128_k32_descending", 144, 128, 32, Order::descending, 256},
    {"small_128_k32_equal", 144, 128, 32, Order::equal, 256},
    {"small_128_k33", 144, 128, 33, Order::random, 256},
    {"small_128_k127_ascending", 144, 128, 127, Order::ascending, 48},
    {"small_128_k127_equal", 144, 128, 127, Order::equal, 48},
    {"small_128_uncapped", 144, 128, 0, Order::random, 48},
    {"boundary_255_k63", 271, 255, 63, Order::random, 128},
    {"boundary_255_k63_ascending", 271, 255, 63, Order::ascending, 128},
    {"boundary_255_k63_descending", 271, 255, 63, Order::descending, 128},
    {"boundary_255_k63_equal", 271, 255, 63, Order::equal, 128},
    {"boundary_255_k64_equal", 271, 255, 64, Order::equal, 128},
    {"boundary_256_k64", 272, 256, 64, Order::random, 128},
    {"boundary_256_k64_equal", 272, 256, 64, Order::equal, 128},
    {"boundary_256_k65", 272, 256, 65, Order::random, 128},
    {"boundary_256_k65_ascending", 272, 256, 65, Order::ascending, 128},
    {"boundary_256_k255_equal", 272, 256, 255, Order::equal, 16},
    {"filtered_8400_m128_k32", 8400, 128, 32, Order::random, 16},
    {"filtered_8400_m128_k32_equal", 8400, 128, 32, Order::equal, 16},
    {"filtered_8400_m255_k63_ascending", 8400, 255, 63, Order::ascending, 16},
    {"mixed_8400_k32", 8416, 8400, 32, Order::random, 3},
    {"mixed_8400_k32_ascending", 8416, 8400, 32, Order::ascending, 3},
    {"mixed_8400_k32_equal", 8416, 8400, 32, Order::equal, 3},
    {"mixed_8400_k300", 8416, 8400, 300, Order::random, 2},
    {"clustered_8400_k2101_ascending", 8416, 8400, 2101, Order::ascending, 3, true},
    {"clustered_8400_k8399", 8416, 8400, 8399, Order::random, 1, true},
    {"clustered_8400_k8399_equal", 8416, 8400, 8399, Order::equal, 1, true},
    {"clustered_8400_uncapped", 8416, 8400, 0, Order::random, 1, true},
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
