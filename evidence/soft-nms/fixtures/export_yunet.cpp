#include <opencv2/dnn.hpp>
#include <opencv2/imgcodecs.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

int main(int argc, char** argv)
{
    if (argc != 3)
    {
        std::cerr << "usage: export_yunet face_detection_yunet_2023mar.onnx image\n";
        return 2;
    }

    cv::setNumThreads(1);
    const cv::Mat source = cv::imread(argv[2], cv::IMREAD_COLOR);
    if (source.empty())
        throw std::runtime_error("could not read source image");
    cv::Mat image;
    const int paddingX = (32 - source.cols % 32) % 32;
    const int paddingY = (32 - source.rows % 32) % 32;
    cv::copyMakeBorder(source, image, 0, paddingY, 0, paddingX, cv::BORDER_CONSTANT);

    cv::dnn::Net net = cv::dnn::readNetFromONNX(argv[1]);
    net.setPreferableBackend(cv::dnn::DNN_BACKEND_OPENCV);
    net.setPreferableTarget(cv::dnn::DNN_TARGET_CPU);
    net.setInput(cv::dnn::blobFromImage(image));
    const std::vector<cv::String> outputNames = {
        "cls_8", "cls_16", "cls_32", "obj_8", "obj_16", "obj_32",
        "bbox_8", "bbox_16", "bbox_32"
    };
    std::vector<cv::Mat> predictions;
    net.forward(predictions, outputNames);

    const std::array<int, 3> strides = {8, 16, 32};
    std::cout << "x,y,w,h,score\n"
              << std::setprecision(std::numeric_limits<float>::max_digits10);
    for (std::size_t i = 0; i < strides.size(); ++i)
    {
        const int stride = strides[i];
        const int cols = image.cols / stride;
        const int rows = image.rows / stride;
        const float* cls = predictions[i].ptr<float>();
        const float* obj = predictions[i + strides.size()].ptr<float>();
        const float* box = predictions[i + strides.size() * 2].ptr<float>();
        CV_Assert(predictions[i].total() == static_cast<std::size_t>(rows * cols));
        CV_Assert(predictions[i + strides.size()].total() == static_cast<std::size_t>(rows * cols));
        CV_Assert(predictions[i + strides.size() * 2].total() == static_cast<std::size_t>(rows * cols * 4));
        for (int row = 0; row < rows; ++row)
        {
            for (int col = 0; col < cols; ++col)
            {
                const int j = row * cols + col;
                const float score = std::sqrt(std::clamp(cls[j], 0.f, 1.f) * std::clamp(obj[j], 0.f, 1.f));
                const float width = std::exp(box[4 * j + 2]) * stride;
                const float height = std::exp(box[4 * j + 3]) * stride;
                const float x = (col + box[4 * j]) * stride - width / 2.f;
                const float y = (row + box[4 * j + 1]) * stride - height / 2.f;
                std::cout << static_cast<int>(x) << ',' << static_cast<int>(y) << ','
                          << static_cast<int>(width) << ',' << static_cast<int>(height) << ',' << score << '\n';
            }
        }
    }
}
