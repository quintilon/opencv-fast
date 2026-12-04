enum class Layout { clustered, mixed, separated };
enum class Distribution { random, tied, descending, equal, ascending };

struct Workload {
    const char* name;
    int n;
    int top_k;
    Layout layout;
    Distribution distribution = Distribution::random;
    float score_cutoff = 0.25f;
};

struct Frame {
    std::vector<cv::Rect> boxes;
    Scores scores;
};

static Frame makeFrame(const Workload& w, unsigned seed)
{
    Frame frame;
    std::mt19937 rng(seed);
    for (int i = 0; i < w.n; ++i) {
        if (w.layout == Layout::separated) {
            frame.boxes.emplace_back((i % 240) * 30, (i / 240) * 30, 20, 20);
        } else {
            const int group = static_cast<int>(rng() % (w.layout == Layout::clustered ? 12 : 160));
            const int jitter = w.layout == Layout::clustered ? 5 : 35;
            const int x = (group % 16) * 42 + static_cast<int>(rng() % jitter);
            const int y = (group / 16) * 42 + static_cast<int>(rng() % jitter);
            const int size = (w.layout == Layout::clustered ? 80 : 20)
                             + static_cast<int>(rng() % (w.layout == Layout::clustered ? 10 : 70));
            frame.boxes.emplace_back(x, y, size, size + static_cast<int>(rng() % 7));
        }
        const size_t bits = rng() >> 8;
        float score = static_cast<float>(bits) * 0x1p-24f;
        if (w.distribution == Distribution::tied)
            score = static_cast<int>(score * 8) * 0.125f;
        if (w.distribution == Distribution::descending)
            score = 1.0f - static_cast<float>(i) / static_cast<float>(w.n);
        if (w.distribution == Distribution::equal) score = 0.75f;
        if (w.distribution == Distribution::ascending) score = static_cast<float>(i + 1) / static_cast<float>(w.n + 1);
        frame.scores.push_back(score);
    }
    return frame;
}

