// Capture decoded proposals before the native detector filters, sorts, or suppresses them.
// See sources.json for the model revision. The model is subject to LICENSE.libfacedetection.
#include "facedetectcnn.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

std::vector<FaceRect> objectdetect_cnn(unsigned char*, int, int, int);

// The original detector postprocessor, relinked under a different name.
std::vector<FaceRect> native_output(const CDataBlob<float>&, const CDataBlob<float>&,
                                    const CDataBlob<float>&, const CDataBlob<float>&,
                                    float, float, int, int);

std::vector<FaceRect> detection_output(const CDataBlob<float>& cls,
                                      const CDataBlob<float>& reg,
                                      const CDataBlob<float>& kps,
                                      const CDataBlob<float>& obj,
                                      float, float, int, int)
{
    if (cls.channels != 8400 || obj.channels != cls.channels || reg.channels != 4 * cls.channels)
        std::abort();
    const float* classScores = cls.ptr(0, 0);
    const float* boxes = reg.ptr(0, 0);
    const float* objectScores = obj.ptr(0, 0);
    std::vector<FaceRect> decoded;
    std::puts("x,y,w,h,score");
    for (int i = 0; i < cls.channels; ++i)
    {
        const float confidence = std::sqrt(classScores[i] * objectScores[i]);
        const float* box = boxes + 4 * i;
        // Match the detector's native conversion of decoded corners to FaceRect.
        const float width = box[2] - box[0];
        const float height = box[3] - box[1];
        if (!std::isfinite(confidence) || !(std::abs(box[0]) < 1e8f && std::abs(box[1]) < 1e8f &&
            std::abs(width) < 1e8f && std::abs(height) < 1e8f))
            std::abort();
        FaceRect r = {};
        r.x = int(box[0]);
        r.y = int(box[1]);
        r.w = int(width);
        r.h = int(height);
        char score[32];
        std::snprintf(score, sizeof(score), "%.9g", confidence);
        r.score = std::strtof(score, nullptr);
        decoded.push_back(r);
        std::printf("%d,%d,%d,%d,%s\n", r.x, r.y, r.w, r.h, score);
    }
    // Cross-check every decoded field against native conversion with filtering,
    // caps and suppression disabled. Only the verification copy is sorted.
    const auto expected = native_output(cls, reg, kps, obj, 1.f, 0.f, -1, -1);
    std::stable_sort(decoded.begin(), decoded.end(), [](const FaceRect& a, const FaceRect& b) {
        return a.score > b.score;
    });
    if (expected.size() != decoded.size())
        std::abort();
    for (size_t i = 0; i < expected.size(); ++i)
    {
        const auto& a = expected[i];
        const auto& b = decoded[i];
        if (a.x != b.x || a.y != b.y || a.w != b.w || a.h != b.h || a.score != b.score)
            std::abort();
    }
    return {};
}

int main()
{
    const int side = 640;
    std::vector<unsigned char> bgr(side * side * 3);
    if (std::fread(bgr.data(), 1, bgr.size(), stdin) != bgr.size() || std::getchar() != EOF)
        return 1;
    objectdetect_cnn(bgr.data(), side, side, side * 3);
    return std::fflush(stdout) == 0 ? 0 : 1;
}
