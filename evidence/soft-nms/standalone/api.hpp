#pragma once
#include <opencv2/dnn.hpp>
namespace cv {
using SoftNMSMethod = dnn::SoftNMSMethod;
namespace dnn {
CV__DNN_INLINE_NS_BEGIN
decltype(softNMSBoxes) softNMSBoxesCandidate;
CV__DNN_INLINE_NS_END
}
namespace stock { using dnn::softNMSBoxes; }
namespace candidate { inline constexpr auto& softNMSBoxes = dnn::softNMSBoxesCandidate; }
}
