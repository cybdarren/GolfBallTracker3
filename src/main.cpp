// main.cpp - native Hailo-10H golf ball tracker.
//
//   libcamera -> stretch 416 -> HailoRT (YOLOv8 + on-device NMS) -> tracker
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
        Camera camera(args.cap_w, args.cap_h, args.cap_fps,
                      args.ev, args.contrast, args.brightness);
        Tracker tracker(0.3f, args.track_age, 2, args.revive_age);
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

        // --profile: accumulate per-stage wall-clock, report the average every
        // PROF_N frames. Shows which stage caps throughput (capture / resize /
        // infer / track / draw / output) so we optimise the real bottleneck.
        using clk = std::chrono::steady_clock;
        auto ms = [](clk::time_point a, clk::time_point b) {
            return std::chrono::duration<double, std::milli>(b - a).count();
        };
        constexpr int PROF_N = 60;
        int    prof_n = 0;
        double sum_cap = 0, sum_pre = 0, sum_inf = 0, sum_trk = 0, sum_draw = 0, sum_out = 0;

        while (!g_stop && !output->should_quit()) {
            auto t0 = clk::now();
            if (!camera.get_frame(cap)) break;
            auto t_cap = clk::now();

            // --- inference input: 416x416 STRETCHED RGB ---
            // Match the proven GBT2 pipeline: resize the full 16:9 frame straight
            // to 416x416 (aspect-distorting stretch, like Picamera2's lores +
            // GStreamer videoscale). Letterboxing was tried but halved the ball's
            // vertical resolution (balls landed in the middle ~234 of 416 rows),
            // pushing small/distant balls under YOLOv8n's ~16px detection floor.
            // The stretch keeps balls ~1.8x larger vertically; YOLO tolerates the
            // mild ellipse distortion far better than the lost resolution.
            // Detections come back normalised 0..1, already mapped to the full
            // frame, so no coordinate remap is needed.
            cv::resize(cap, small, cv::Size(INFER_W, INFER_H));
            cv::cvtColor(small, small_rgb, cv::COLOR_BGR2RGB);
            if (!small_rgb.isContinuous()) small_rgb = small_rgb.clone();
            auto t_pre = clk::now();

            std::vector<Detection> dets = infer.infer(small_rgb.data, args.conf);
            auto t_inf = clk::now();

            std::vector<Track> tracks = tracker.update(dets);
            auto t_trk = clk::now();

            // --- build output frame & annotate ---
            cv::resize(cap, outf, cv::Size(args.out_w, args.out_h));

            auto now = std::chrono::steady_clock::now();
            float dt = std::chrono::duration<float>(now - prev).count();
            prev = now;
            float fps = dt > 1e-6f ? 1.0f / dt : 0.0f;

            drawer.draw(outf, tracks, fps);
            auto t_draw = clk::now();

            output->on_frame(outf);
            auto t_out = clk::now();

            if (args.profile) {
                sum_cap  += ms(t0,     t_cap);
                sum_pre  += ms(t_cap,  t_pre);
                sum_inf  += ms(t_pre,  t_inf);
                sum_trk  += ms(t_inf,  t_trk);
                sum_draw += ms(t_trk,  t_draw);
                sum_out  += ms(t_draw, t_out);
                if (++prof_n >= PROF_N) {
                    const double n = prof_n;
                    const double tot = (sum_cap + sum_pre + sum_inf + sum_trk +
                                        sum_draw + sum_out) / n;
                    std::fprintf(stderr,
                        "[profile avg over %d frames] capture=%.1f resize=%.1f "
                        "infer=%.1f track=%.2f draw=%.1f output=%.1f "
                        "total=%.1f ms (%.1f fps)\n",
                        prof_n, sum_cap / n, sum_pre / n, sum_inf / n,
                        sum_trk / n, sum_draw / n, sum_out / n,
                        tot, tot > 0 ? 1000.0 / tot : 0.0);
                    prof_n = 0;
                    sum_cap = sum_pre = sum_inf = sum_trk = sum_draw = sum_out = 0;
                }
            }
        }

        camera.stop();
        std::printf("\nStopped.\n");
    } catch (const std::exception& e) {
        std::fprintf(stderr, "Fatal: %s\n", e.what());
        return 2;
    }
    return 0;
}
