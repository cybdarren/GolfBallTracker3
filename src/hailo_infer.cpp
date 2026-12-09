#include "hailo_infer.hpp"
#include "config.hpp"

#include <chrono>
#include <stdexcept>
#include <string>

#include "hailo/hailort.hpp"

using namespace hailort;

static void check(hailo_status s, const char* what) {
    if (s != HAILO_SUCCESS)
        throw std::runtime_error(std::string(what) + " failed, status=" + std::to_string(s));
}
template <typename T>
static void check(const Expected<T>& e, const char* what) {
    if (!e) check(e.status(), what);
}

// Parse the Hailo NMS float32 output buffer. Layout, per class:
//   [float bbox_count][bbox_count * (y_min, x_min, y_max, x_max, score)]
// All coordinates are normalised 0..1.
static std::vector<Detection> parse_nms(const float* d, size_t n, int num_classes, float conf) {
    std::vector<Detection> out;
    size_t i = 0;
    for (int c = 0; c < num_classes; ++c) {
        if (i >= n) break;
        int count = static_cast<int>(d[i++]);
        for (int k = 0; k < count; ++k) {
            if (i + 5 > n) break;
            float ymin = d[i++], xmin = d[i++], ymax = d[i++], xmax = d[i++], score = d[i++];
            if (score < conf) continue;
            out.push_back(Detection{xmin, ymin, xmax, ymax, score, c});
        }
    }
    return out;
}

struct HailoInfer::Impl {
    // Declaration order matters: destroyed in reverse (bindings -> configured ->
    // model -> vdevice), which is the order HailoRT requires.
    std::unique_ptr<VDevice>                 vdevice;
    std::shared_ptr<InferModel>              model;
    std::unique_ptr<ConfiguredInferModel>    configured;
    std::unique_ptr<ConfiguredInferModel::Bindings> bindings;

    std::string input_name, output_name;
    size_t input_size = 0, output_size = 0;
    std::vector<float> output_buf;
    int num_classes = 1;
};

HailoInfer::HailoInfer(const std::string& hef_path, int num_classes)
    : p_(std::make_unique<Impl>()) {
    p_->num_classes = num_classes;

    auto vdev = VDevice::create();
    check(vdev, "VDevice::create");
    p_->vdevice = vdev.release();

    auto model = p_->vdevice->create_infer_model(hef_path);
    check(model, "create_infer_model");
    p_->model = model.release();
    p_->model->set_batch_size(1);

    // Feed raw uint8 frames; the model normalises on-chip (see nms.alls).
    // set_format_type returns void in HailoRT 5.x - call directly, don't check().
    p_->model->input()->set_format_type(HAILO_FORMAT_TYPE_UINT8);
    // NMS detections come back as float32.
    p_->model->output()->set_format_type(HAILO_FORMAT_TYPE_FLOAT32);

    p_->input_name   = p_->model->input()->name();
    p_->output_name  = p_->model->output()->name();
    p_->input_size   = p_->model->input()->get_frame_size();
    p_->output_size  = p_->model->output()->get_frame_size();
    p_->output_buf.resize(p_->output_size / sizeof(float));

    const size_t expect_in = static_cast<size_t>(INFER_W) * INFER_H * 3;
    if (p_->input_size != expect_in)
        throw std::runtime_error("HEF input size " + std::to_string(p_->input_size) +
                                 " != expected " + std::to_string(expect_in) +
                                 " (is the HEF 416x416x3 uint8?)");

    auto cfg = p_->model->configure();
    check(cfg, "configure");
    p_->configured = std::make_unique<ConfiguredInferModel>(cfg.release());

    auto b = p_->configured->create_bindings();
    check(b, "create_bindings");
    p_->bindings = std::make_unique<ConfiguredInferModel::Bindings>(b.release());

    // The output buffer is fixed for the lifetime of this object.
    check(p_->bindings->output(p_->output_name)->set_buffer(
              MemoryView(p_->output_buf.data(), p_->output_size)),
          "bind output");
}

HailoInfer::~HailoInfer() = default;

std::vector<Detection> HailoInfer::infer(const uint8_t* rgb, float conf_th) {
    check(p_->bindings->input(p_->input_name)->set_buffer(
              MemoryView(const_cast<uint8_t*>(rgb), p_->input_size)),
          "bind input");
    check(p_->configured->run(*p_->bindings, std::chrono::milliseconds(1000)), "run");
    return parse_nms(p_->output_buf.data(), p_->output_buf.size(), p_->num_classes, conf_th);
}
