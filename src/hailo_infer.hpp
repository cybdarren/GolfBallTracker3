// hailo_infer.hpp - native HailoRT C++ inference wrapper for a YOLOv8 HEF
// whose on-device NMS postprocess emits decoded detections.
#pragma once
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

// Normalised detection (0..1 image coordinates), as produced by the Hailo NMS.
struct Detection {
    float x1, y1, x2, y2;   // top-left / bottom-right, normalised
    float score;
    int   class_id;
};

class HailoInfer {
public:
    // hef_path: compiled HEF; num_classes: classes baked into the NMS output.
    HailoInfer(const std::string& hef_path, int num_classes);
    ~HailoInfer();

    HailoInfer(const HailoInfer&) = delete;
    HailoInfer& operator=(const HailoInfer&) = delete;

    // rgb points to INFER_W*INFER_H*3 contiguous uint8 (RGB, NHWC).
    // Returns detections with score >= conf_th.
    std::vector<Detection> infer(const uint8_t* rgb, float conf_th);

private:
    struct Impl;
    std::unique_ptr<Impl> p_;
};
