#pragma once

namespace mygrad {

#ifdef MYGRAD_SINGLE_PRECISION
using dtype = float;
#else
using dtype = double;
#endif

} // namespace mygrad