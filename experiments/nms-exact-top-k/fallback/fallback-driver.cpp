#include <opencv2/core.hpp>
#include <opencv2/dnn.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using Scores = std::vector<float>;
using Indices = std::vector<int>;

// The layouts and frame generator come from the archived NMS benchmark.
#include "nms-frames.hpp"

namespace {

struct Settings {
    float score = 0.25f;
    float iou = 0.5f;
    float eta = 1.0f;
    int topK = 300;
};

template<typename Box>
void nms(const std::vector<Box>& boxes, const Scores& scores, const Settings& s, Indices& kept)
{
    cv::dnn::NMSBoxes(boxes, scores, s.score, s.iou, kept, s.eta, s.topK);
}

template<typename Box>
void batched(const std::vector<Box>& boxes, const Scores& scores, const Indices& classes,
             const Settings& s, Indices& kept)
{
    cv::dnn::NMSBoxesBatched(boxes, scores, classes, s.score, s.iou, kept, s.eta, s.topK);
}

void output(int trial, const char* kind, const Indices& kept)
{
    std::cout << trial << ',' << kind;
    for (int index : kept)
        std::cout << ',' << index;
    std::cout << '\n';
}

void verify()
{
    std::mt19937 rng(0x27cd66b5);
    constexpr std::array sizes{0, 1, 2, 64, 255, 256, 257, 1024, 1536, 4096};
    constexpr std::array cutoffs{0.0f, 0.2f, 0.5f, 0.98f};
    constexpr std::array overlaps{0.0f, 0.25f, 0.5f, 0.8f, 1.0f};
    constexpr std::array etas{0.4f, 0.85f, 1.0f, 1.3f};
    Indices kept;

    Scores directed(500, 0.75f);
    directed[0] = std::numeric_limits<float>::quiet_NaN();
    directed[1] = 0.25f;
    directed[450] = std::numeric_limits<float>::infinity();
    std::vector<cv::Rect> touching(500, {1000, 1000, 20, 20});
    touching[450] = {0, 0, 20, 20};
    touching[2] = touching[3] = {0, 0, 10, 20};
    touching[4] = {0, 0, 9, 20};
    nms(touching, directed, {0.25f, 0.5f, 1.0f, 5}, kept);
    if (kept != Indices{450, 2, 5}) throw std::runtime_error("IoU equality changed");
    output(-1, "iou-equality", kept);
    nms(touching, directed, {0.25f, 0.7f, 0.7f, 5}, kept);
    if (kept != Indices{450, 4, 5}) throw std::runtime_error("adaptive IoU changed");
    output(-1, "adaptive-iou", kept);

    for (int trial = 0; trial < 3000; ++trial) {
        const int count = sizes[rng() % sizes.size()];
        Settings settings{cutoffs[rng() % cutoffs.size()], overlaps[rng() % overlaps.size()],
                          etas[rng() % etas.size()]};
        Scores scores;
        std::vector<cv::Rect> integral;
        std::vector<cv::Rect2d> fractional;
        std::vector<cv::RotatedRect> rotated;
        Indices classes;
        int eligible = 0;
        for (int i = 0; i < count; ++i) {
            const int x = static_cast<int>(rng() % 101) - 50;
            const int y = static_cast<int>(rng() % 101) - 50;
            const int w = static_cast<int>(rng() % 50) - 1;
            const int h = static_cast<int>(rng() % 50) - 1;
            const double scale = trial % 13 == 0 ? 0.000001 : 1.0;
            integral.emplace_back(x, y, w, h);
            fractional.emplace_back((x + 0.125) * scale, (y - 0.375) * scale,
                                    (w + 0.25) * scale, (h + 0.5) * scale);
            rotated.emplace_back(cv::Point2f(x, y), cv::Size2f(std::max(w, 1), std::max(h, 1)),
                                 static_cast<float>(i % 165));
            classes.push_back(static_cast<int>(rng() % 8));
            const auto random = rng();
            float score;
            switch (trial % 6) {
                case 0: score = 0.75f; break;
                case 1: score = static_cast<float>(random % 5) * 0.25f; break;
                case 2: score = static_cast<float>(i) / count; break;
                case 3: score = 1.0f - static_cast<float>(i) / count; break;
                default: score = static_cast<float>(random >> 8) * 0x1p-24f; break;
            }
            if (i == 0) score = -0.0f;
            if (i == 1) score = 0.0f;
            if (random % 71 == 0) score = std::numeric_limits<float>::quiet_NaN();
            if (random % 109 == 0) score = std::numeric_limits<float>::infinity();
            scores.push_back(score);
            eligible += score > settings.score;
        }
        const std::array caps{-5, 0, 1, 32, 64, 100, eligible / 4, eligible / 4 + 1,
                              eligible - 1, eligible, eligible + 1};
        settings.topK = caps[rng() % caps.size()];
        nms(integral, scores, settings, kept);
        output(trial, "int", kept);
        nms(fractional, scores, settings, kept);
        output(trial, "double", kept);
        if (trial % 10 == 0) {
            batched(integral, scores, classes, settings, kept);
            output(trial, "batched-int", kept);
            batched(fractional, scores, classes, settings, kept);
            output(trial, "batched-double", kept);
        }
        if (trial % 8 == 0 && count <= 1024) {
            nms(rotated, scores, settings, kept);
            output(trial, "rotated", kept);
        }
        if (trial % 25 == 0 && count > 0 && count <= 256) {
            Scores updated;
            Scores finite = scores;
            for (float& score : finite) {
                if (!(score >= 0.0f && score <= 1.0f)) score = 0.0f;
            }
            cv::dnn::softNMSBoxes(integral, finite, updated, settings.score, settings.iou, kept, 32);
            output(trial, "soft", kept);
            std::cout << trial << ",soft-scores" << std::hexfloat;
            for (float score : updated) std::cout << ',' << score;
            std::cout << std::defaultfloat << '\n';
        }
    }
}

constexpr Workload workloads[] = {
    {"guard_equal_n255_k63", 255, 63, Layout::separated, Distribution::equal, 0.0f},
    {"guard_ascending_n255_k63", 255, 63, Layout::separated, Distribution::ascending, 0.0f},
    {"guard_equal_n255_k64", 255, 64, Layout::separated, Distribution::equal, 0.0f},
    {"guard_ascending_n255_k64", 255, 64, Layout::separated, Distribution::ascending, 0.0f},
    {"guard_equal_n256_k64", 256, 64, Layout::separated, Distribution::equal, 0.0f},
    {"guard_ascending_n256_k64", 256, 64, Layout::separated, Distribution::ascending, 0.0f},
    {"guard_equal_n256_k65", 256, 65, Layout::separated, Distribution::equal, 0.0f},
    {"guard_ascending_n256_k65", 256, 65, Layout::separated, Distribution::ascending, 0.0f},
    {"guard_equal_n257_k64", 257, 64, Layout::separated, Distribution::equal, 0.0f},
    {"guard_ascending_n257_k64", 257, 64, Layout::separated, Distribution::ascending, 0.0f},
    {"guard_equal_n257_k65", 257, 65, Layout::separated, Distribution::equal, 0.0f},
    {"guard_ascending_n257_k65", 257, 65, Layout::separated, Distribution::ascending, 0.0f},
    {"ascending_8k_k300", 8400, 300, Layout::mixed, Distribution::ascending, 0.0f},
    {"small_mixed", 128, 32, Layout::mixed},
    {"mixed_1k", 1024, 100, Layout::mixed},
    {"mixed_8k_k32", 8400, 32, Layout::mixed},
    {"mixed_8k_k100", 8400, 100, Layout::mixed},
    {"mixed_8k_k300", 8400, 300, Layout::mixed},
    {"mixed_8k_k1000", 8400, 1000, Layout::mixed},
    {"mixed_8k_k3000", 8400, 3000, Layout::mixed},
    {"clustered_8k", 8400, 300, Layout::clustered},
    {"separated_8k", 8400, 300, Layout::separated},
    {"tied_8k", 8400, 300, Layout::mixed, Distribution::tied},
    {"sorted_8k", 8400, 300, Layout::mixed, Distribution::descending},
    {"mostly_filtered_8k", 8400, 300, Layout::mixed, Distribution::random, 0.98f},
    {"uncapped_8k", 8400, 0, Layout::clustered},
    {"mixed_25k", 25200, 300, Layout::mixed},
    {"clustered_25k", 25200, 300, Layout::clustered},
    {"separated_25k", 25200, 300, Layout::separated},
};

void benchmark(unsigned seed)
{
    using Clock = std::chrono::steady_clock;
    constexpr std::size_t frameCount = 8;
    for (const Workload& workload : workloads) {
        if (std::string(workload.name) != "small_mixed" && std::string(workload.name) != "guard_equal_n255_k64") continue;
        std::array<Frame, frameCount> frames;
        std::uint64_t digest = 14695981039346656037ull;
        Indices kept;
        const Settings settings{workload.score_cutoff, 0.5f, 1.0f, workload.top_k};
        for (std::size_t i = 0; i < frames.size(); ++i) {
            frames[i] = makeFrame(workload, seed + 113u * i);
            nms(frames[i].boxes, frames[i].scores, settings, kept);
            digest = (digest ^ kept.size()) * 1099511628211ull;
            for (int index : kept) digest = (digest ^ static_cast<unsigned>(index)) * 1099511628211ull;
        }
        const int batches = 128 * (workload.n <= 128 ? 32 : workload.n <= 1024 ? 8 : 1);
        const auto start = Clock::now();
        for (int batch = 0; batch < batches; ++batch) {
            for (const auto& frame : frames) nms(frame.boxes, frame.scores, settings, kept);
        }
        const double nanoseconds = std::chrono::duration<double, std::nano>(Clock::now() - start).count();
        std::cout << workload.name << ',' << std::setprecision(12) << nanoseconds / (batches * frameCount)
                  << ',' << digest << '\n';
    }
}

} // namespace

int main(int argc, char** argv)
{
    cv::setNumThreads(1);
    if (argc == 2 && std::string(argv[1]) == "verify") verify();
    else if (argc == 3 && std::string(argv[1]) == "bench") benchmark(std::stoul(argv[2]));
    else return 2;
}
