#include "api.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using cv::Rect;
using cv::SoftNMSMethod;

constexpr SoftNMSMethod linear = SoftNMSMethod::SOFTNMS_LINEAR;
constexpr SoftNMSMethod gaussian = SoftNMSMethod::SOFTNMS_GAUSSIAN;
constexpr SoftNMSMethod unknown = static_cast<SoftNMSMethod>(3);
constexpr float inf = std::numeric_limits<float>::infinity();
constexpr float tiny = std::numeric_limits<float>::denorm_min();
constexpr std::size_t unlimited = std::numeric_limits<std::size_t>::max();

uint32_t bits(float value)
{
    uint32_t out;
    static_assert(sizeof(value) == sizeof(out), "expected 32-bit float");
    std::memcpy(&out, &value, sizeof(out));
    return out;
}

float fromBits(uint32_t value)
{
    float out;
    std::memcpy(&out, &value, sizeof(out));
    return out;
}

struct TestCase {
    std::string name;
    std::vector<Rect> boxes;
    std::vector<float> scores;
    float scoreThreshold = 0.0f;
    float nmsThreshold = 0.5f;
    std::size_t topK = 0;
    float sigma = 0.5f;
    SoftNMSMethod method = linear;
    bool aliasScores = false;
};

struct Result {
    std::vector<int> indices{-91, -92};
    std::vector<float> scores{-1.25f, -2.5f, -3.75f};
    std::string error;
};

using SoftNMS = decltype(&cv::stock::softNMSBoxes);

Result run(SoftNMS softNms, const TestCase& test)
{
    Result result;
    if (test.aliasScores)
        result.scores = test.scores;
    const auto& inputScores = test.aliasScores ? result.scores : test.scores;
    try {
        softNms(test.boxes, inputScores, result.scores, test.scoreThreshold,
                test.nmsThreshold, result.indices, test.topK, test.sigma, test.method);
    } catch (const cv::Exception& error) {
        result.error = std::to_string(error.code) + ": " + error.err;
    } catch (const std::invalid_argument& error) {
        result.error = std::string("invalid_argument: ") + error.what();
    } catch (const std::exception& error) {
        result.error = std::string("unexpected exception: ") + error.what();
    } catch (...) {
        result.error = "unexpected nonstandard exception";
    }
    return result;
}

std::string compareResults(const Result& stock, const Result& candidate)
{
    if (stock.error != candidate.error)
        return "errors differ [" + stock.error + "] vs [" + candidate.error + "]";
    if (stock.indices.size() != candidate.indices.size())
        return "index lengths differ " + std::to_string(stock.indices.size()) + " vs "
               + std::to_string(candidate.indices.size());
    if (stock.scores.size() != candidate.scores.size())
        return "score lengths differ " + std::to_string(stock.scores.size()) + " vs "
               + std::to_string(candidate.scores.size());
    for (std::size_t i = 0; i < stock.indices.size(); ++i) {
        if (stock.indices[i] != candidate.indices[i])
            return "index at position " + std::to_string(i) + " differs "
                   + std::to_string(stock.indices[i]) + " vs " + std::to_string(candidate.indices[i]);
    }
    for (std::size_t i = 0; i < stock.scores.size(); ++i) {
        if (bits(stock.scores[i]) != bits(candidate.scores[i]))
            return "score bits at position " + std::to_string(i) + " differ "
                   + std::to_string(bits(stock.scores[i])) + " vs "
                   + std::to_string(bits(candidate.scores[i]));
    }
    return {};
}

struct Checks {
    int comparisons = 0;
    int probes = 0;
    int failures = 0;

    void compare(const TestCase& test, bool nanProbe = false)
    {
        ++comparisons;
        probes += nanProbe;
        report(test, compareResults(run(cv::stock::softNMSBoxes, test),
                                    run(cv::candidate::softNMSBoxes, test)), nanProbe);
    }

    void anchor(const TestCase& test, const std::vector<int>& indices,
                const std::vector<float>& scores)
    {
        const Result expected{indices, scores, {}};
        const auto mismatch = compareResults(expected, run(cv::stock::softNMSBoxes, test));
        report(test, mismatch.empty() ? mismatch : "stock sanity check: " + mismatch, false);
        compare(test);
    }

    void report(const TestCase& test, const std::string& message, bool nanProbe)
    {
        if (message.empty())
            return;
        if (++failures > 20)
            return;
        std::cerr << test.name << (nanProbe ? " [NaN compatibility probe]" : "")
                  << ": " << message << " (boxes=" << test.boxes.size()
                  << ", scores=" << test.scores.size() << ", top_k=" << test.topK
                  << ", method=" << static_cast<int>(test.method)
                  << std::hexfloat << ", score_threshold=" << test.scoreThreshold
                  << ", nms_threshold=" << test.nmsThreshold << ", sigma=" << test.sigma
                  << std::defaultfloat << ")\n";
        if (test.boxes.size() <= 12 && test.boxes.size() == test.scores.size()) {
            for (std::size_t i = 0; i < test.boxes.size(); ++i) {
                const auto& box = test.boxes[i];
                std::cerr << "  " << i << " (" << box.x << "," << box.y << ","
                          << box.width << "," << box.height << ") score=0x" << std::hex
                          << bits(test.scores[i]) << std::dec << '\n';
            }
        }
    }
};

void directed(Checks& checks)
{
    const Rect a(0, 0, 8, 8);
    const Rect b(4, 0, 4, 8);
    const Rect c(8, 0, 8, 8);
    const Rect d(16, 8, 8, 8);
    const float halfBelow = std::nextafter(0.5f, 0.0f);
    const float halfAbove = std::nextafter(0.5f, 1.0f);

    checks.anchor({"linear IoU equals threshold", {a, b, c}, {1.0f, 0.8f, 0.5f}},
                  {0, 1, 2}, {1.0f, 0.8f, 0.5f});
    checks.anchor({"linear one ULP below IoU", {a, b, c}, {1.0f, 0.8f, 0.5f}, 0.0f, halfBelow},
                  {0, 2, 1}, {1.0f, 0.5f, 0.4f});
    checks.anchor({"post-decay score equals cutoff", {a, b, d}, {1.0f, 0.75f, 0.5f}, 0.375f, halfBelow},
                  {0, 2, 1}, {1.0f, 0.5f, 0.375f});
    checks.anchor({"normalization rounds tiny IoU to zero",
                   {{0, 0, 20000, 20000}, {19999, 19999, 20000, 20000}}, {1.0f, 0.7f}, 0.0f, 0.0f},
                  {0, 1}, {1.0f, 0.7f});
    checks.anchor({"linear exact duplicate creates positive zero", {a, a, c}, {2.0f, 1.0f, -0.0f}},
                  {0, 1, 2}, {2.0f, 0.0f, -0.0f});
    checks.anchor({"distant zero-area boxes have overlap one", {{1000, 1000, 0, 9}, {0, 0, 8, 0}},
                   {2.0f, 1.0f}}, {0, 1}, {2.0f, 0.0f});

    const std::vector<Rect> chain{a, b, c, d, {2, 2, 8, 8}, {3, 1, 6, 8}, {4, 4, 8, 8},
                                  {6, 6, 4, 4}, {20, 14, 4, 4}, {0, 2, 2, 4}, a};
    const std::vector<float> ranked{0.4f, 0.6f, 0.3f, 0.3f, 1.0f, 0.8f,
                                    0.75f, 0.7f, 0.3f, 0.6f, 0.9f};
    const std::vector<Rect> degenerates{{100, 100, 0, 0}, {-100, -100, 0, 3}, {0, 0, -2, 3},
                                        {1, 1, 2, -3}, {2, 2, -3, -4}, {0, 0, 3, 2},
                                        {0, 0, 2, 2}, {0, 0, 4, 2}, {-50, -50, -11, 10},
                                        {500, 500, 1, 5}};
    const std::vector<Rect> longBoxes{{-1000000000, 0, 1000000000, 1}, {-5, 0, 1000000000, 1},
                                      {900000000, 0, 100000000, 1}, {999999995, 0, 5, 1},
                                      {-1000000000, 1, 1, 1000000000}};

    for (const auto method : {linear, gaussian}) {
        for (const auto topK : {std::size_t{0}, std::size_t{1}, std::size_t{5}, chain.size(), unlimited}) {
            checks.compare({"chained overlap and re-ranking", chain, ranked, 0.0f, 0.05f, topK, 0.125f, method});
            checks.compare({"tied scores and tied decays", chain, std::vector<float>(chain.size(), 0.75f),
                            0.0f, 0.0f, topK, 0.25f, method});
        }

        checks.anchor({"empty input clears outputs", {}, {}, 0.0f, 0.5f, 0, 0.5f, method}, {}, {});
        checks.anchor({"original index breaks signed zero ties", {a, c, d, b}, {-0.0f, 0.0f, 0.0f, -0.0f},
                        -0.0f, 0.5f, 0, 0.5f, method}, {0, 1, 2, 3}, {-0.0f, 0.0f, 0.0f, -0.0f});
        checks.anchor({"aliased input and output scores", chain, ranked, 0.0f, 0.5f, 0, 0.5f, method, true},
                      {}, {});
        checks.compare({"singleton exactly at threshold", {a}, {tiny}, tiny, 0.5f, unlimited, 0.5f, method});
        checks.compare({"subnormals and threshold equality", {a, b, c, d}, {tiny, tiny * 2.0f, -tiny, 0.0f},
                        tiny, 0.0f, 0, 0.5f, method});
        checks.compare({"all scores below the cutoff", {a, b, c, d}, {-tiny, -0.1f, -inf, -1.0f},
                        0.0f, 0.0f, 0, 0.5f, method});
        checks.compare({"IoU threshold above one half", {a, b, c}, {1.0f, 0.8f, 0.5f},
                        0.0f, halfAbove, 0, 0.5f, method});
        checks.compare({"IoU threshold infinity", chain, ranked, 0.0f, inf, 0, 0.5f, method});
        checks.compare({"score threshold infinity", {a, b, c, d}, {inf, 1.0f, inf, -inf},
                        inf, 0.0f, 0, 0.5f, method});
        checks.compare({"infinite scores in sparse geometry", {a, c, d}, {1.0f, inf, inf},
                        0.0f, 0.0f, 0, 0.5f, method});
        checks.compare({"infinity times an exact-zero factor", {a, a, c, a}, {inf, inf, 1.0f, inf},
                        0.0f, 0.0f, 0, tiny, method}, true);
        checks.compare({"infinite sigma", chain, ranked, 0.0f, 0.0f, 0, inf, method});
        checks.compare({"positive zero sigma with mixed overlap", chain, ranked, 0.0f, 0.0f, 0, 0.0f, method},
                       method == gaussian);
        checks.compare({"negative zero sigma with mixed overlap", chain, ranked, 0.0f, 0.0f, 0, -0.0f, method},
                       method == gaussian);
        checks.compare({"smallest subnormal sigma", chain, ranked, 0.0f, 0.0f, 0, tiny, method});
        checks.compare({"negative and zero dimensions", degenerates, std::vector<float>(degenerates.size(), 0.75f),
                        0.0f, 0.1f, 0, 0.5f, method});
        checks.compare({"large rectangles and near touching", longBoxes, std::vector<float>(longBoxes.size(), 0.75f),
                        0.0f, 0.0f, 0, 0.5f, method});
        checks.compare({"near maximum signed area sum", {{-10, -10, 32767, 32767}, {0, 0, 32767, 32767}},
                        {1.0f, 0.9f}, 0.0f, 0.0f, 0, 0.5f, method});

        checks.compare({"mismatched input lengths", {a, b, c}, {0.9f, 0.5f}, 0.0f, 0.5f, 0, 0.5f, method});
        checks.compare({"negative score threshold", {a, b}, {0.9f, 0.5f}, -tiny, 0.5f, 0, 0.5f, method});
        checks.compare({"negative IoU threshold", {a, b}, {0.9f, 0.5f}, 0.0f, -tiny, 0, 0.5f, method});
        checks.compare({"negative sigma", {a, b}, {0.9f, 0.5f}, 0.0f, 0.5f, 0, -tiny, method});
        const float qnan = fromBits(0x7fc0051au);
        checks.compare({"NaN score threshold", {a, b}, {0.9f, 0.5f}, qnan, 0.5f, 0, 0.5f, method}, true);
        checks.compare({"NaN IoU threshold", {a, b}, {0.9f, 0.5f}, 0.0f, qnan, 0, 0.5f, method}, true);
        checks.compare({"NaN sigma", {a, b}, {0.9f, 0.5f}, 0.0f, 0.5f, 0, qnan, method}, true);
        for (std::size_t offset = 0; offset < ranked.size(); ++offset) {
            auto nanScores = ranked;
            nanScores[offset] = qnan;
            checks.compare({"NaN at input offset " + std::to_string(offset), chain, nanScores,
                            0.25f, 0.15f, 0, 0.25f, method}, true);
        }
        checks.compare({"distinct NaN payloads", {a, b, c, d}, {qnan, 1.0f, fromBits(0xffc00bcdu), 0.5f},
                        0.0f, 0.0f, 0, 0.5f, method}, true);
    }

    checks.compare({"unknown method with eligible disjoint tail at top_k one", {a, c}, {1.0f, 0.5f},
                    0.5f, 0.5f, 1, 0.5f, unknown});
    checks.compare({"unknown method with scores below cutoff", {a, b}, {0.4f, 0.5f},
                    0.75f, 0.5f, 0, 0.5f, unknown});
    checks.compare({"unknown method without eligible tail", {a, b}, {1.0f, 0.4f},
                    0.5f, 0.5f, 0, 0.5f, unknown});
    checks.compare({"unknown method with a singleton", {a}, {1.0f}, 0.0f, 0.5f, unlimited, 0.5f, unknown});
    checks.compare({"unknown method on empty input", {}, {}, 0.0f, 0.5f, 0, 0.5f, unknown});
    checks.compare({"unknown method with signed zero scores", {a, b}, {-0.0f, 0.0f},
                    0.0f, 0.5f, 1, 0.5f, unknown});
}

enum class Geometry { sparse, clustered, dense, degenerate, skewed };

const char* geometryName(Geometry geometry)
{
    switch (geometry) {
        case Geometry::sparse: return "sparse";
        case Geometry::clustered: return "clustered";
        case Geometry::dense: return "dense";
        case Geometry::degenerate: return "degenerate";
        case Geometry::skewed: return "skewed";
    }
    throw std::logic_error("unknown geometry");
}

int between(std::mt19937& rng, int minimum, int maximum)
{
    return minimum + static_cast<int>(rng() % static_cast<unsigned>(maximum - minimum + 1));
}

Rect nextBox(std::mt19937& rng, Geometry geometry, int i)
{
    switch (geometry) {
        case Geometry::sparse:
            return {(i % 97) * 128 - 6000, (i / 97) * 128 - 3000,
                    between(rng, 1, 100), between(rng, 1, 100)};
        case Geometry::clustered: {
            const int cluster = between(rng, 0, 63);
            return {(cluster % 8) * 96 + between(rng, -24, 24), (cluster / 8) * 96 + between(rng, -24, 24),
                    between(rng, 1, 72), between(rng, 1, 72)};
        }
        case Geometry::dense:
            if (i % 12 == 0)
                return {-4, -4, 64, 64};
            return {between(rng, -8, 8), between(rng, -8, 8), between(rng, 32, 64), between(rng, 32, 64)};
        case Geometry::degenerate:
            return {between(rng, -40, 40), between(rng, -40, 40), between(rng, -6, 20), between(rng, -6, 20)};
        case Geometry::skewed:
            if (i % 5 == 0)
                return {between(rng, -100000, 100000), between(rng, -30, 30), between(rng, 1, 200000), 1};
            if (i % 5 == 1)
                return {between(rng, -30, 30), between(rng, -100000, 100000), 1, between(rng, 1, 200000)};
            return {between(rng, -1000, 1000), between(rng, -1000, 1000),
                    between(rng, 1, 30), between(rng, 1, 30)};
    }
    throw std::logic_error("unknown geometry");
}

float nextScore(std::mt19937& rng, int style)
{
    switch (style) {
        case 0: return static_cast<float>(between(rng, -4, 32)) / 32.0f;
        case 1: return static_cast<float>(between(rng, 0, 16777215)) / 16777216.0f;
        case 2: {
            const uint32_t value = rng();
            return fromBits((value & 0x7f800000u) == 0x7f800000u ? value ^ 0x00800000u : value);
        }
        case 3: {
            const float values[] = {-inf, -0.5f, -tiny, -0.0f, 0.0f, tiny, 0.125f, 0.5f, 1.0f, 2.0f};
            return values[between(rng, 0, 9)];
        }
        case 4: return 0.75f;
    }
    throw std::logic_error("unknown score distribution");
}

TestCase generated(std::mt19937& rng, const std::string& name, int count, Geometry geometry, int scoreStyle)
{
    TestCase test;
    test.name = name + " " + geometryName(geometry);
    test.boxes.reserve(count);
    test.scores.reserve(count);
    for (int i = 0; i < count; ++i) {
        test.boxes.push_back(nextBox(rng, geometry, i));
        test.scores.push_back(nextScore(rng, scoreStyle));
    }
    return test;
}

void randomized(Checks& checks, bool full)
{
    constexpr uint32_t firstSeed = 0x62ce7d44u;
    const float scoreThresholds[] = {0.0f, -0.0f, tiny, 0.0625f, 0.125f, 0.3f, 0.5f, 0.75f, 1.0f, inf};
    const float nmsThresholds[] = {0.0f, tiny, 0.03f, 0.15f, 0.3f, 0.5f, 0.95f, 1.0f, 1.01f, inf};
    const float sigmas[] = {tiny, 0.01f, 0.03125f, 0.125f, 0.5f, 1.0f, 12.0f, 1.0e10f, inf};
    for (int trial = 0; trial < (full ? 4200 : 560); ++trial) {
        const uint32_t seed = firstSeed + static_cast<uint32_t>(trial);
        std::mt19937 rng(seed);
        const int count = trial % 11 == 0 ? between(rng, 0, 320) : between(rng, 0, 112);
        const auto geometry = static_cast<Geometry>(between(rng, 0, 4));
        const int scoreStyle = between(rng, 0, 4);
        auto test = generated(rng, "random seed " + std::to_string(seed), count, geometry, scoreStyle);
        test.scoreThreshold = scoreThresholds[between(rng, 0, 9)];
        test.nmsThreshold = nmsThresholds[between(rng, 0, 9)];
        test.sigma = sigmas[between(rng, 0, 8)];
        const std::size_t topK[] = {0, 1, 2, static_cast<std::size_t>(between(rng, 0, count)),
                                    static_cast<std::size_t>(count) + 1, unlimited};
        test.topK = topK[between(rng, 0, 5)];
        for (const auto method : {linear, gaussian}) {
            test.method = method;
            checks.compare(test);
        }
    }
}

void nonfiniteProbes(Checks& checks, bool full)
{
    const float exceptionalScores[] = {-inf, inf, fromBits(0x7fc07821u), fromBits(0xffc01234u),
                                        fromBits(0x7f804321u), fromBits(0xff803f21u)};
    const SoftNMSMethod methods[] = {linear, gaussian, unknown, static_cast<SoftNMSMethod>(0),
                                    static_cast<SoftNMSMethod>(-1)};
    const float cutoffs[] = {-0.0f, 0.125f, 0.75f, inf};
    const float sigma[] = {-0.0f, 0.0f, tiny, 0.5f, inf};
    constexpr uint32_t firstSeed = 0x690e1937u;
    for (int trial = 0; trial < (full ? 1000 : 160); ++trial) {
        const uint32_t seed = firstSeed + static_cast<uint32_t>(trial);
        std::mt19937 rng(seed);
        const int count = between(rng, 1, 128);
        const auto geometry = static_cast<Geometry>(between(rng, 0, 4));
        auto test = generated(rng, "nonfinite seed " + std::to_string(seed), count, geometry, 3);
        const int inserts = between(rng, 1, count);
        for (int i = 0; i < inserts; ++i) {
            const int offset = between(rng, 0, count - 1);
            test.scores[offset] = exceptionalScores[between(rng, 0, 5)];
        }
        test.scoreThreshold = cutoffs[between(rng, 0, 3)];
        test.nmsThreshold = static_cast<float>(between(rng, 0, 4)) * 0.25f;
        test.topK = trial % 3 == 0 ? 1 : static_cast<std::size_t>(between(rng, 0, count + 1));
        test.sigma = sigma[between(rng, 0, 4)];
        for (const auto method : methods) {
            test.method = method;
            checks.compare(test, true);
        }
    }
}

void largeCases(Checks& checks, bool full)
{
    std::mt19937 rng(0x353a3b19u);
    for (const int count : {32, 128}) {
        auto disjoint = generated(rng, "disjoint Gaussian subnormal scores", count, Geometry::sparse, 4);
        disjoint.scores.assign(count, tiny);
        disjoint.scores.front() = 1.0f;
        disjoint.method = gaussian;
        checks.compare(disjoint);
    }

    const int crossoverSizes[] = {7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65,
                                  127, 128, 129, 255, 256, 257, 511, 512, 513, 1023, 1024, 1025};
    for (const int count : crossoverSizes) {
        for (const auto geometry : {Geometry::sparse, Geometry::clustered, Geometry::dense}) {
            auto test = generated(rng, "size boundary", count, geometry, count % 3 == 0 ? 4 : 0);
            for (const auto method : {linear, gaussian}) {
                test.method = method;
                test.topK = 0;
                checks.compare(test);
                test.topK = static_cast<std::size_t>(count / 4);
                checks.compare(test);
            }
        }
    }

    for (const int count : {4096, 8400}) {
        for (const auto geometry : {Geometry::sparse, Geometry::clustered, Geometry::dense,
                                    Geometry::degenerate, Geometry::skewed}) {
            auto test = generated(rng, "large workload", count, geometry, 1);
            test.topK = 32;
            test.nmsThreshold = 0.15f;
            for (const auto method : {linear, gaussian}) {
                test.method = method;
                checks.compare(test);
                if (full || (count == 4096 && geometry == Geometry::sparse)) {
                    test.topK = 0;
                    checks.compare(test);
                    test.topK = 32;
                }
            }
        }
    }

    auto exceptional = generated(rng, "large exceptional values", 8400, Geometry::sparse, 0);
    exceptional.topK = 64;
    exceptional.scores[0] = inf;
    exceptional.scores[exceptional.scores.size() - 1] = inf;
    checks.compare(exceptional);
    exceptional.method = gaussian;
    exceptional.sigma = -0.0f;
    checks.compare(exceptional, true);
    exceptional.sigma = 0.5f;
    exceptional.scores[4096] = fromBits(0x7fc0051au);
    checks.compare(exceptional, true);
    exceptional.method = unknown;
    checks.compare(exceptional, true);
    exceptional.method = linear;
    exceptional.sigma = 0.5f;
    exceptional.aliasScores = true;
    checks.compare(exceptional, true);
}

} // namespace

int main(int argc, char** argv)
{
    bool full = false;
    if (argc == 2 && std::string(argv[1]) == "--full") {
        full = true;
    } else if (argc != 1 && (argc != 2 || std::string(argv[1]) != "--quick")) {
        std::cerr << "Usage: " << argv[0] << " [--quick|--full]\n";
        return 2;
    }

    Checks checks;
    directed(checks);
    const int afterDirected = checks.comparisons;
    randomized(checks, full);
    nonfiniteProbes(checks, full);
    const int afterRandomized = checks.comparisons;
    largeCases(checks, full);
    std::cout << (full ? "Full" : "Quick") << " differential suite: " << checks.comparisons
              << " comparisons (" << afterDirected << " directed, " << afterRandomized - afterDirected
              << " randomized, " << checks.comparisons - afterRandomized << " size and workload), "
              << checks.probes << " NaN compatibility probes included, " << checks.failures << " failures\n";
    return checks.failures == 0 ? 0 : 1;
}
