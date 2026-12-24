// The image model of ds41-fast, and names for the memory that it works in.
#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <string>
#include <vector>
#define private public
#include "vision/ds41_vision_kernels.cu"
#undef private

extern "C" void trace_name(const void* address, const char* name);

void name_image_model(const ds41::vision::VisionEncoder1214& model) {
    trace_name(model.impl_->d_ws, "d_vision_work");
    trace_name(model.impl_->d_patch_stage, "d_vision_patches");
}
