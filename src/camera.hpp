// camera.hpp - libcamera capture delivering BGR cv::Mat frames.
#pragma once
#include <memory>
#include <opencv2/core.hpp>

class Camera {
public:
    // Requests a capture stream of the given size, pinned to `fps` frames/sec.
    // Actual size may be adjusted by libcamera validation (query with
    // width()/height()). Pinning fps caps auto-exposure so the sensor can't
    // drop below the target rate in dim light (it raises gain instead).
    Camera(int req_width, int req_height, int fps = 30);
    ~Camera();

    Camera(const Camera&) = delete;
    Camera& operator=(const Camera&) = delete;

    // Blocks until the next frame is ready. Returns a BGR frame.
    // Returns false once the camera has been stopped.
    bool get_frame(cv::Mat& out);

    void stop();
    int width() const;
    int height() const;

private:
    struct Impl;
    std::unique_ptr<Impl> p_;
};
