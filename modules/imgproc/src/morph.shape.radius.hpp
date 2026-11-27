// Canonical nearest-integer radius. Shape recognition and evaluation share this rule.
#ifndef OPENCV_IMGPROC_MORPH_SHAPE_RADIUS_HPP
#define OPENCV_IMGPROC_MORPH_SHAPE_RADIUS_HPP
#include <cmath>

namespace cv { namespace detail {
inline int canonicalEllipseRadius(int radius, int offset)
{
    const int n = radius * radius - offset * offset;
    const int floorRoot = static_cast<int>(std::sqrt(static_cast<double>(n)));
    return floorRoot + (n - floorRoot * floorRoot > floorRoot ? 1 : 0);
}
}}
#endif
