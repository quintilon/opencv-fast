#include <opencv2/core.hpp>

#include <stdexcept>

namespace cv {
void error(Error::Code, const String& message, const char*, const char*, int)
{
    throw std::runtime_error(message);
}

namespace detail {
void check_failed_auto(size_t, size_t, const CheckContext& context)
{
    throw std::runtime_error(context.message[0] ? context.message : context.p1_str);
}
}
}
