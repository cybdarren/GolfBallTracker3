#include "camera.hpp"

#include <condition_variable>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <unordered_map>

#include <sys/mman.h>

#include <libcamera/libcamera.h>
#include <libcamera/base/span.h>
#include <libcamera/control_ids.h>
#include <libcamera/controls.h>

// Pull in the libcamera symbols we use, but NOT libcamera::Camera - that would
// make our own ::Camera class ambiguous. libcamera::Camera is spelled out
// explicitly where needed (e.g. the shared_ptr below).
using libcamera::CameraManager;
using libcamera::CameraConfiguration;
using libcamera::StreamConfiguration;
using libcamera::StreamRole;
using libcamera::Stream;
using libcamera::FrameBufferAllocator;
using libcamera::FrameBuffer;
using libcamera::Request;
using libcamera::Size;
namespace formats = libcamera::formats;

// NOTE ON COLOUR ORDER
// libcamera's formats::RGB888 stores bytes in memory as B, G, R, which maps
// directly onto OpenCV's BGR convention - so we treat captured frames as BGR
// for display, and convert BGR->RGB before Hailo inference (main.cpp).
// If detections are poor or colours look swapped, switch the pixelFormat below
// to formats::BGR888 and retest.

struct Camera::Impl {
    std::unique_ptr<CameraManager> cm;
    std::shared_ptr<libcamera::Camera> cam;
    std::unique_ptr<CameraConfiguration> config;
    std::unique_ptr<FrameBufferAllocator> allocator;
    Stream* stream = nullptr;
    std::vector<std::unique_ptr<Request>> requests;
    std::unordered_map<FrameBuffer*, std::pair<void*, size_t>> mappings;

    int width = 0, height = 0;
    unsigned int stride = 0;

    std::mutex mtx;
    std::condition_variable cv;
    cv::Mat latest;
    bool has_frame = false;
    bool running = true;

    void requestComplete(Request* request) {
        if (request->status() == Request::RequestCancelled) return;

        FrameBuffer* buffer = request->buffers().begin()->second;
        auto it = mappings.find(buffer);
        if (it != mappings.end()) {
            cv::Mat view(height, width, CV_8UC3, it->second.first, stride);
            {
                std::lock_guard<std::mutex> lk(mtx);
                view.copyTo(latest);     // deep copy; buffer is about to be reused
                has_frame = true;
            }
            cv.notify_one();
        }

        if (running) {
            request->reuse(Request::ReuseBuffers);
            cam->queueRequest(request);
        }
    }
};

Camera::Camera(int req_width, int req_height, int fps,
               float ev, float contrast, float brightness)
    : p_(std::make_unique<Impl>()) {
    if (fps < 1) fps = 30;
    p_->cm = std::make_unique<CameraManager>();
    if (p_->cm->start() != 0) throw std::runtime_error("CameraManager::start failed");
    if (p_->cm->cameras().empty()) throw std::runtime_error("no camera found (check ribbon cable)");

    p_->cam = p_->cm->cameras()[0];
    if (p_->cam->acquire() != 0) throw std::runtime_error("camera acquire failed (in use?)");

    p_->config = p_->cam->generateConfiguration({StreamRole::Viewfinder});
    if (!p_->config) throw std::runtime_error("generateConfiguration failed");

    StreamConfiguration& sc = p_->config->at(0);
    sc.size = Size(req_width, req_height);
    sc.pixelFormat = formats::RGB888;   // B,G,R in memory -> OpenCV BGR
    sc.bufferCount = 4;
    p_->config->validate();             // may adjust size/stride
    if (p_->cam->configure(p_->config.get()) != 0)
        throw std::runtime_error("camera configure failed");

    p_->width  = sc.size.width;
    p_->height = sc.size.height;
    p_->stride = sc.stride;
    p_->stream = sc.stream();

    p_->allocator = std::make_unique<FrameBufferAllocator>(p_->cam);
    if (p_->allocator->allocate(p_->stream) < 0)
        throw std::runtime_error("buffer allocation failed");

    // mmap each buffer's single plane.
    for (const std::unique_ptr<FrameBuffer>& buffer : p_->allocator->buffers(p_->stream)) {
        const FrameBuffer::Plane& plane = buffer->planes()[0];
        void* mem = mmap(nullptr, plane.length, PROT_READ, MAP_SHARED,
                         plane.fd.get(), plane.offset);
        if (mem == MAP_FAILED) throw std::runtime_error("mmap failed");
        p_->mappings[buffer.get()] = {mem, plane.length};

        std::unique_ptr<Request> request = p_->cam->createRequest();
        if (!request) throw std::runtime_error("createRequest failed");
        if (request->addBuffer(p_->stream, buffer.get()) != 0)
            throw std::runtime_error("addBuffer failed");
        p_->requests.push_back(std::move(request));
    }

    p_->cam->requestCompleted.connect(p_.get(), &Impl::requestComplete);

    // Pin the frame rate. FrameDurationLimits is [min, max] frame duration in
    // microseconds; setting both to 1e6/fps forces a constant interval. This
    // stops auto-exposure from stretching the frame duration (and thus dropping
    // fps) to brighten a dim scene - AE must instead cap exposure to fit the
    // interval and raise gain. Fixes the ~19fps-indoors capture bottleneck and
    // reduces motion blur on moving balls.
    const int64_t frame_us = 1000000 / fps;
    libcamera::ControlList ctrls(p_->cam->controls());
    ctrls.set(libcamera::controls::FrameDurationLimits,
              {frame_us, frame_us});   // std::initializer_list overload

    // Image controls. ExposureValue is EV compensation in stops applied on top
    // of auto-exposure: negative underexposes, shrinking/darkening the blown
    // specular highlight on a glossy ball under office lights. Contrast and
    // Brightness are passed through at their libcamera defaults unless changed.
    ctrls.set(libcamera::controls::ExposureValue, ev);
    ctrls.set(libcamera::controls::Contrast, contrast);
    ctrls.set(libcamera::controls::Brightness, brightness);

    if (p_->cam->start(&ctrls) != 0) throw std::runtime_error("camera start failed");
    for (auto& r : p_->requests) p_->cam->queueRequest(r.get());
}

Camera::~Camera() {
    if (!p_) return;
    stop();
    if (p_->cam) {
        p_->cam->requestCompleted.disconnect(p_.get(), &Impl::requestComplete);
        p_->cam->release();
    }
    for (auto& kv : p_->mappings) munmap(kv.second.first, kv.second.second);
    if (p_->allocator && p_->stream) p_->allocator->free(p_->stream);
    if (p_->cm) p_->cm->stop();
}

void Camera::stop() {
    {
        std::lock_guard<std::mutex> lk(p_->mtx);
        if (!p_->running) return;
        p_->running = false;
    }
    p_->cv.notify_all();
    if (p_->cam) p_->cam->stop();
}

bool Camera::get_frame(cv::Mat& out) {
    std::unique_lock<std::mutex> lk(p_->mtx);
    p_->cv.wait(lk, [&] { return p_->has_frame || !p_->running; });
    if (!p_->running && !p_->has_frame) return false;
    out = p_->latest.clone();
    p_->has_frame = false;
    return true;
}

int Camera::width() const  { return p_->width; }
int Camera::height() const { return p_->height; }
