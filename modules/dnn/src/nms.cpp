// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.
//
// Copyright (C) 2017, Intel Corporation, all rights reserved.
// Third party copyrights are property of their respective owners.

#include "precomp.hpp"
#include "nms.inl.hpp"

#include <opencv2/imgproc.hpp>
#include <opencv2/geometry/2d.hpp>

namespace cv { namespace dnn {
CV__DNN_INLINE_NS_BEGIN

namespace {

static float integerRectOverlap(const Rect& a, const Rect& b)
{
    const int sum = a.area() + b.area();
    if (sum <= 0)
        return 1.f;  // jaccardDistance returns zero distance in this case.
    const int64 width = std::min(int64(a.x) + a.width, int64(b.x) + b.width) -
                        std::max(a.x, b.x);
    const int64 height = std::min(int64(a.y) + a.height, int64(b.y) + b.height) -
                         std::max(a.y, b.y);
    if (width <= 0 || height <= 0)
        return 0.f;
    const double intersection = static_cast<double>(width * height);
    // Preserve the rounding of rectOverlap, including equality at threshold.
    return 1.f - static_cast<float>(1.0 - intersection / (sum - intersection));
}

// At IoU > 1/2, the intersection covers more than half of each rectangle's
// area, hence more than half of its width and height. In particular the
// retained rectangle's center must lie inside the candidate. Store each
// retained center once. Hash collisions only add exact overlap tests.
class RetainedCenters
{
    enum { buckets = 256 };
    int heads[buckets];
    std::vector<int> next;
    int xshift, yshift;

    static int shift(int extent)
    {
        int bits = 0;
        while ((2 << bits) <= extent)
            ++bits;
        return bits;
    }

    static unsigned cell(int coord, int bits)
    {
        return static_cast<unsigned>(coord + (1 << 29)) >> bits;
    }

    static unsigned bucket(unsigned x, unsigned y)
    {
        return (x * 73u + y * 151u) % buckets;
    }

public:
    static bool eligible(const Rect& r)
    {
        // Keep endpoints, area sums and coordinate differences representable.
        return r.width > 0 && r.height > 0 && r.width <= 32767 && r.height <= 32767 &&
               r.x >= -(1 << 29) && r.x <= (1 << 29) &&
               r.y >= -(1 << 29) && r.y <= (1 << 29);
    }

    void build(const std::vector<Rect>& boxes, const std::vector<int>& kept)
    {
        xshift = shift(boxes[kept.back()].width);
        yshift = shift(boxes[kept.back()].height);
        std::fill(heads, heads + buckets, -1);
        for (int index : kept)
            insert(boxes[index]);
    }

    void insert(const Rect& r)
    {
        unsigned h = bucket(cell(r.x + r.width / 2, xshift), cell(r.y + r.height / 2, yshift));
        next.push_back(heads[h]);
        heads[h] = static_cast<int>(next.size()) - 1;
    }

    bool keep(const Rect& r, const std::vector<Rect>& boxes, const std::vector<int>& kept,
              float threshold) const
    {
        unsigned x0 = cell(r.x, xshift), x1 = cell(r.x + r.width - 1, xshift);
        unsigned y0 = cell(r.y, yshift), y1 = cell(r.y + r.height - 1, yshift);
        if (uint64_t(x1 - x0 + 1) * (y1 - y0 + 1) <= 8)
        {
            for (unsigned y = y0; y <= y1; ++y)
                for (unsigned x = x0; x <= x1; ++x)
                    for (int j = heads[bucket(x, y)]; j >= 0; j = next[j])
                        if (integerRectOverlap(r, boxes[kept[j]]) > threshold)
                            return false;
            return true;
        }
        for (int index : kept)
            if (!(integerRectOverlap(r, boxes[index]) <= threshold))
                return false;
        return true;
    }
};

static void suppressIntegerBoxes(const std::vector<Rect>& boxes, const std::vector<float>& scores,
                                 float scoreThreshold, float threshold, int topK,
                                 std::vector<int>& indices)
{
    std::vector<std::pair<float, int> > ranked;
    GetMaxScoreIndex(scores, scoreThreshold, topK, ranked);
    indices.clear();
    size_t i = 0;
    for (; i < ranked.size(); ++i)
    {
        int index = ranked[i].second;
        if (std::any_of(indices.begin(), indices.end(), [&](int kept) {
                return !(integerRectOverlap(boxes[index], boxes[kept]) <= threshold);
            }))
            continue;
        indices.push_back(index);
        // Delay setup on heavily suppressed calls and short remaining tails.
        if (indices.size() == 16 && ranked.size() - i > 48 &&
            std::all_of(ranked.begin(), ranked.end(), [&](const std::pair<float, int>& p) {
                return RetainedCenters::eligible(boxes[p.second]);
            }))
        {
            ++i;
            break;
        }
    }
    if (i == ranked.size())
        return;
    RetainedCenters grid;
    grid.build(boxes, indices);
    for (; i < ranked.size(); ++i)
    {
        int index = ranked[i].second;
        if (grid.keep(boxes[index], boxes, indices, threshold))
        {
            indices.push_back(index);
            grid.insert(boxes[index]);
        }
    }
}

} // namespace

void NMSBoxes(const std::vector<Rect>& bboxes, const std::vector<float>& scores,
                          const float score_threshold, const float nms_threshold,
                          std::vector<int>& indices, const float eta, const int top_k)
{
    CV_Assert_N(bboxes.size() == scores.size(), score_threshold >= 0,
        nms_threshold >= 0, eta > 0);
    if (bboxes.empty())
    {
        indices.clear();
        return;
    }
    // Center pruning requires a threshold that remains at least one half.
    if (bboxes.size() >= 64 && bboxes.size() <= static_cast<size_t>(std::numeric_limits<int>::max()) &&
        (top_k <= 0 || top_k >= 64) &&
        nms_threshold >= 0.5f && (eta >= 1.f || nms_threshold == 0.5f))
        suppressIntegerBoxes(bboxes, scores, score_threshold, nms_threshold, top_k, indices);
    else
        NMSFast_(bboxes, scores, score_threshold, nms_threshold, eta, top_k, indices, rectOverlap);
}

void NMSBoxes(const std::vector<Rect2d>& bboxes, const std::vector<float>& scores,
                          const float score_threshold, const float nms_threshold,
                          std::vector<int>& indices, const float eta, const int top_k)
{
    CV_Assert_N(bboxes.size() == scores.size(), score_threshold >= 0,
        nms_threshold >= 0, eta > 0);
    NMSFast_(bboxes, scores, score_threshold, nms_threshold, eta, top_k, indices, rectOverlap);
}

static inline float rotatedRectIOU(const RotatedRect& a, const RotatedRect& b)
{
    std::vector<Point2f> inter;
    int res = rotatedRectangleIntersection(a, b, inter);
    if (inter.empty() || res == INTERSECT_NONE)
        return 0.0f;
    if (res == INTERSECT_FULL)
        return 1.0f;
    float interArea = contourArea(inter);
    return interArea / (a.size.area() + b.size.area() - interArea);
}

void NMSBoxes(const std::vector<RotatedRect>& bboxes, const std::vector<float>& scores,
              const float score_threshold, const float nms_threshold,
              std::vector<int>& indices, const float eta, const int top_k)
{
    CV_Assert_N(bboxes.size() == scores.size(), score_threshold >= 0,
        nms_threshold >= 0, eta > 0);
    NMSFast_(bboxes, scores, score_threshold, nms_threshold, eta, top_k, indices, rotatedRectIOU);
}

template<class Rect_t>
static inline void NMSBoxesBatchedImpl(const std::vector<Rect_t>& bboxes,
                                       const std::vector<float>& scores, const std::vector<int>& class_ids,
                                       const float score_threshold, const float nms_threshold,
                                       std::vector<int>& indices, const float eta, const int top_k)
{
    double x1, y1, x2, y2, max_coord = 0, min_coord = 0;
    for (int i = 0; i < bboxes.size(); i++)
    {
        x1 = bboxes[i].x;
        y1 = bboxes[i].y;
        x2 = x1 + bboxes[i].width;
        y2 = y1 + bboxes[i].height;

        max_coord = std::max(x1, max_coord);
        max_coord = std::max(y1, max_coord);
        max_coord = std::max(x2, max_coord);
        max_coord = std::max(y2, max_coord);
        min_coord = std::min(x1, min_coord);
        min_coord = std::min(y1, min_coord);
        min_coord = std::min(x2, min_coord);
        min_coord = std::min(y2, min_coord);
    }

    // calculate offset and add offset to each bbox
    std::vector<Rect_t> bboxes_offset;
    double offset;
    for (int i = 0; i < bboxes.size(); i++)
    {
        offset = class_ids[i] * (max_coord - min_coord + 1);
        bboxes_offset.push_back(
            Rect_t(bboxes[i].x + offset, bboxes[i].y + offset,
                   bboxes[i].width, bboxes[i].height)
        );
    }

    NMSFast_(bboxes_offset, scores, score_threshold, nms_threshold, eta, top_k, indices, rectOverlap);
}

void NMSBoxesBatched(const std::vector<Rect>& bboxes,
                     const std::vector<float>& scores, const std::vector<int>& class_ids,
                     const float score_threshold, const float nms_threshold,
                     std::vector<int>& indices, const float eta, const int top_k)
{
    CV_Assert_N(bboxes.size() == scores.size(), scores.size() == class_ids.size(), nms_threshold >= 0, eta > 0);

    NMSBoxesBatchedImpl(bboxes, scores, class_ids, score_threshold, nms_threshold, indices, eta, top_k);
}

void NMSBoxesBatched(const std::vector<Rect2d>& bboxes,
                     const std::vector<float>& scores, const std::vector<int>& class_ids,
                     const float score_threshold, const float nms_threshold,
                     std::vector<int>& indices, const float eta, const int top_k)
{
    CV_Assert_N(bboxes.size() == scores.size(), scores.size() == class_ids.size(), nms_threshold >= 0, eta > 0);

    NMSBoxesBatchedImpl(bboxes, scores, class_ids, score_threshold, nms_threshold, indices, eta, top_k);
}

void softNMSBoxes(const std::vector<Rect>& bboxes,
                  const std::vector<float>& scores,
                  std::vector<float>& updated_scores,
                  const float score_threshold,
                  const float nms_threshold,
                  std::vector<int>& indices,
                  size_t top_k,
                  const float sigma,
                  SoftNMSMethod method)
{
    CV_Assert_N(bboxes.size() == scores.size(), score_threshold >= 0,
                nms_threshold >= 0, sigma >= 0);

    indices.clear();
    updated_scores.clear();

    std::vector<std::pair<float, size_t> > score_index_vec(scores.size());
    for (size_t i = 0; i < scores.size(); i++)
    {
        score_index_vec[i].first = scores[i];
        score_index_vec[i].second = i;
    }

    const auto score_cmp = [](const std::pair<float, size_t>& a, const std::pair<float, size_t>& b)
    {
        return a.first == b.first ? a.second > b.second : a.first < b.first;
    };

    top_k = top_k == 0 ? scores.size() : std::min(top_k, scores.size());
    ptrdiff_t start = 0;
    while (indices.size() < top_k)
    {
        auto it = std::max_element(score_index_vec.begin() + start, score_index_vec.end(), score_cmp);

        float bscore = it->first;
        size_t bidx = it->second;

        if (bscore < score_threshold)
        {
            break;
        }

        indices.push_back(static_cast<int>(bidx));
        updated_scores.push_back(bscore);
        std::swap(score_index_vec[start], *it); // first start elements are chosen

        for (size_t i = start + 1; i < scores.size(); ++i)
        {
            float& bscore_i = score_index_vec[i].first;
            const size_t bidx_i = score_index_vec[i].second;

            if (bscore_i < score_threshold)
            {
                continue;
            }

            float overlap = rectOverlap(bboxes[bidx], bboxes[bidx_i]);

            switch (method)
            {
                case SoftNMSMethod::SOFTNMS_LINEAR:
                    if (overlap > nms_threshold)
                    {
                        bscore_i *= 1.f - overlap;
                    }
                    break;
                case SoftNMSMethod::SOFTNMS_GAUSSIAN:
                    bscore_i *= exp(-(overlap * overlap) / sigma);
                    break;
                default:
                    CV_Error(Error::StsBadArg, "Not supported SoftNMS method.");
            }
        }
        ++start;
    }
}

CV__DNN_INLINE_NS_END
}// dnn
}// cv
