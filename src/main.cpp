// main.cpp - native Hailo-10H golf ball tracker.
//
//   libcamera -> resize 416 -> HailoRT (YOLOv8 + on-device NMS) -> tracker
//   -> OpenCV draw (boxes/IDs/FPS/trails) -> display window | TCP H.264 stream
//
#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <memory>

#include <opencv2/imgproc.hpp>

#include "camera.hpp"
#include "config.hpp"
#include "display_output.hpp"
#include "drawer.hpp"
#include "hailo_infer.hpp"
#include "output.hpp"
#include "stream_output.hpp"
#include "tracker.hpp"

static std::atomic<bool> g_stop{false};
static void on_sigint(int) { g_stop = true; }

int main(int argc, char** argv) {
    Args args;
    if (!parse_args(argc, argv, args)) return 1;

    std::signal(SIGINT, on_sigint);
    std::signal(SIGTERM, on_sigint);
    std::signal(SIGPIPE, SIG_IGN);   // ffmpeg/ffplay disconnects must not kill us

    try {
        HailoInfer infer(args.hef, args.num_classes);
        Camera camera(args.cap_w, args.cap_h);
        Tracker tracker;
        Drawer drawer(args.label, args.rotate, args.trail);

        std::unique_ptr<Output> output;
        if (args.mode == Mode::Display) {
            if (args.border)
                output = std::make_unique<DisplayOutput>(
                    true, args.screen_w, args.screen_h,
                    args.display_w, args.display_h, args.overlay);
            else
                output = std::make_unique<DisplayOutput>();
        } else {
            output = std::make_unique<StreamOutput>(args.out_w, args.out_h, args.port);
        }

        std::printf("Tracker running (hef=%s, conf=%.2f). Ctrl+C to stop.\n",
                    args.hef.c_str(), args.conf);

        cv::Mat cap, small, small_rgb, outf;
        auto prev = std::chrono::steady_clock::now();

        while (!g_stop && !output->should_quit()) {
            if (!camera.get_frame(cap)) break;

            // --- inference input: 416x416 RGB ---
            cv::resize(cap, small, cv::Size(INFER_W, INFER_H));
            cv::cvtColor(small, small_rgb, cv::COLOR_BGR2RGB);
            if (!small_rgb.isContinuous()) small_rgb = small_rgb.clone();

            std::vector<Detection> dets = infer.infer(small_rgb.data, args.conf);
            std::vector<Track> tracks = tracker.update(dets);

            // --- build output frame & annotate ---
            cv::resize(cap, outf, cv::Size(args.out_w, args.out_h));

            auto now = std::chrono::steady_clock::now();
            float dt = std::chrono::duration<float>(now - prev).count();
            prev = now;
            float fps = dt > 1e-6f ? 1.0f / dt : 0.0f;

            drawer.draw(outf, tracks, fps);
            output->on_frame(outf);
        }

        camera.stop();
        std::printf("\nStopped.\n");
    } catch (const std::exception& e) {
        std::fprintf(stderr, "Fatal: %s\n", e.what());
        return 2;
    }
    return 0;
}
