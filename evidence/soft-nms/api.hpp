#pragma once
#include <opencv2/dnn.hpp>
namespace cv {
using SoftNMSMethod = dnn::SoftNMSMethod;
namespace dnn {
CV__DNN_INLINE_NS_BEGIN
decltype(softNMSBoxes) softNMSBoxesStock;
CV__DNN_INLINE_NS_END
}
namespace stock { inline constexpr auto& softNMSBoxes = dnn::softNMSBoxesStock; }
namespace candidate { using dnn::softNMSBoxes; }
}
