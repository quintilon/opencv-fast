#include <opencv2/dnn.hpp>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
namespace cv { namespace dnn {
CV__DNN_INLINE_NS_BEGIN
void softNMSBoxesStock(const std::vector<Rect>&, const std::vector<float>&, std::vector<float>&, float, float, std::vector<int>&, size_t, float, SoftNMSMethod);
CV__DNN_INLINE_NS_END
}}
using clock_type = std::chrono::steady_clock;
using cv::dnn::SoftNMSMethod;
int main(int argc, char** argv) {
    const int size = argc > 1 ? std::atoi(argv[1]) : 4096;
    const int cap = argc > 2 ? std::atoi(argv[2]) : 0;
    for (const int layout : {0, 1, 2}) {
        for (const auto method : {SoftNMSMethod::SOFTNMS_LINEAR, SoftNMSMethod::SOFTNMS_GAUSSIAN}) {
            std::vector<cv::Rect> boxes(size, cv::Rect(0, 0, 100, 100));
            std::vector<float> scores(size, 1.f);
            if (layout == 1)
                for (int i = 0; i < 9; ++i) {
                    const int outlier = size * i / 32;
                    boxes[outlier].x = 1024 + i * 200;
                    scores[outlier] = 0.9f;
                }
            if (layout == 2)
                for (int i = 0; i < size / 2; ++i) {
                    boxes[2 * i].x = 1024 + i * 200;
                    scores[2 * i] = std::exp(-(i + .5f) / 1000.f);
                }
            std::vector<int> sIndex, cIndex;
            std::vector<float> sScore, cScore;
            std::vector<double> ratios;
            for (int i = 0; i < 12; ++i) {
                const auto stock = [&] {
                    const auto start = clock_type::now();
                    cv::dnn::softNMSBoxesStock(boxes, scores, sScore, 0.f, .5f, sIndex, cap, 1000.f, method);
                    return clock_type::now() - start;
                };
                const auto candidate = [&] {
                    const auto start = clock_type::now();
                    cv::dnn::softNMSBoxes(boxes, scores, cScore, 0.f, .5f, cIndex, cap, 1000.f, method);
                    return clock_type::now() - start;
                };
                clock_type::duration s, c;
                if (i % 2 == 0) { s = stock(); c = candidate(); }
                else { c = candidate(); s = stock(); }
                if (sIndex != cIndex || sScore.size() != cScore.size() || std::memcmp(sScore.data(),cScore.data(),sScore.size()*sizeof(float))) {
                    std::fprintf(stderr, "Divergent output\n");
                    return 1;
                }
                if (i > 0) {
                    ratios.push_back(double(s.count()) / double(c.count()));
                    std::fprintf(stderr, "%d,%d,%d,%d,%d,%.6f,%.6f\n", size, cap, layout,
                                 int(method == SoftNMSMethod::SOFTNMS_GAUSSIAN), i,
                                 std::chrono::duration<double,std::micro>(s).count(),
                                 std::chrono::duration<double,std::micro>(c).count());
                }
            }
            std::sort(ratios.begin(), ratios.end());
            std::printf("n=%d cap=%d layout=%d gaussian=%d selected=%zu stock/candidate=[%.3f %.3f %.3f]\n", size, cap, layout, method == SoftNMSMethod::SOFTNMS_GAUSSIAN, sIndex.size(), ratios[0], ratios[ratios.size()/2], ratios.back());
        }
    }
}
