#include "api.hpp"
#include <cerrno>
#include <cfenv>
#include <iostream>
using FN = decltype(&cv::stock::softNMSBoxes);
static void check(const char* name, FN fn)
{
    const std::vector<cv::Rect> boxes(128, cv::Rect(0,0,4,4));
    const std::vector<float> scores(128,1.f);
    std::vector<int> indices;
    std::vector<float> updated;
    std::feclearexcept(FE_ALL_EXCEPT);
    errno = 0;
    fn(boxes, scores, updated, 0.f, 0.5f, indices, 1, .005f, cv::SoftNMSMethod::SOFTNMS_GAUSSIAN);
    const int err = errno;
    const bool underflow = (std::fetestexcept(FE_UNDERFLOW) != 0);
    if (indices != std::vector<int>{0} || updated != std::vector<float>{1.f})
        throw std::runtime_error("Unexpected output");
    std::cout << name << " index=0 score=1 underflow=" << underflow << " errno=" << err << '\n';
}
int main()
{
    check("stock",cv::stock::softNMSBoxes);
    check("candidate",cv::candidate::softNMSBoxes);
}
