#include "stream_output.hpp"

#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>

StreamOutput::StreamOutput(int width, int height, int port, int fps)
    : w_(width), h_(height) {
    // rawvideo BGR frames on stdin -> H.264/MPEG-TS -> TCP listen socket.
    // ffmpeg blocks opening the output until a client (ffplay) connects.
    std::string cmd =
        "ffmpeg -loglevel warning -y "
        "-f rawvideo -pixel_format bgr24 "
        "-video_size " + std::to_string(w_) + "x" + std::to_string(h_) + " "
        "-framerate " + std::to_string(fps) + " -i - "
        "-an -c:v libx264 -preset ultrafast -tune zerolatency -b:v 2000k "
        "-pix_fmt yuv420p -g " + std::to_string(fps) + " "
        "-f mpegts \"tcp://0.0.0.0:" + std::to_string(port) + "?listen=1\"";

    std::printf("TCP stream on port %d - connect with: ffplay tcp://<pi-ip>:%d\n", port, port);
    std::printf("(waiting for a viewer to connect...)\n");
    std::fflush(stdout);

    ff_ = popen(cmd.c_str(), "w");
    if (!ff_) throw std::runtime_error("failed to launch ffmpeg (is it installed?)");
}

StreamOutput::~StreamOutput() {
    if (ff_) pclose(ff_);
}

void StreamOutput::on_frame(const cv::Mat& frame) {
    if (!ff_ || quit_) return;
    cv::Mat f = frame;
    if (!f.isContinuous()) f = f.clone();
    const size_t bytes = static_cast<size_t>(f.total()) * f.elemSize();
    if (std::fwrite(f.data, 1, bytes, ff_) != bytes) {
        // viewer disconnected / ffmpeg exited (SIGPIPE is ignored in main)
        quit_ = true;
    }
}
