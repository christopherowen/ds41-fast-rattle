// The original's image model for the traced original, and the names of its memory.
#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>
#define private public
#include "vision/ds41_vision_kernels.cu"
#undef private
#include "recorder.hpp"

namespace ds41::vision {
// Makes room for a picture of this size, and names its parts as the mover does.
bool make_room(VisionEncoder1214& encoder, VisionGrid1214 grid, std::string* error) {
    const size_t patches = size_t(grid.num_patches()) * VisionConfig1214::kPatchDim * sizeof(float);
    if (!encoder.ensure_workspace(grid, error) || !encoder.grow_patch_stage(patches, error)) return false;
    const EncodeBufs its(encoder.impl_->d_ws, grid);
    trace_name(encoder.impl_->d_patch_stage, "d_vis_patches");
    trace_name(its.x_buf, "d_vis_x");
    trace_name(its.h_buf, "d_vis_h");
    trace_name(its.big_buf, "d_vis_big");
    trace_name(its.q_h, "d_vis_aux");
    trace_name(its.cos_tbl, "d_vis_cos");
    trace_name(its.sin_tbl, "d_vis_sin");
    return true;
}
}  // namespace ds41::vision
