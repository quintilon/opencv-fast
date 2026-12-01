// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#include "perf_precomp.hpp"

namespace opencv_test {

using NMSBoxes_Integer = TestBaseWithParam<int>;

// Vary the number of distinct objects while keeping the number of input boxes fixed.
PERF_TEST_P_(NMSBoxes_Integer, suppression)
{
    const int objects = GetParam();
    std::vector<Rect> boxes;
    std::vector<float> scores;
    for (int i = 0; i < 512; ++i)
    {
        const int object = i % objects;
        boxes.emplace_back((object % 32) * 24 + (i / objects) % 3, (object / 32) * 24, 12, 12);
        scores.push_back(1.f - i / 1024.f);
    }
    std::vector<int> indices;
    TEST_CYCLE() { NMSBoxes(boxes, scores, 0.f, 0.5f, indices); }
    ASSERT_EQ(static_cast<size_t>(objects), indices.size());
    SANITY_CHECK_NOTHING();
}

INSTANTIATE_TEST_CASE_P(/**/, NMSBoxes_Integer, Values(1, 32, 512));

} // namespace opencv_test
