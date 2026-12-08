// stream_output.hpp - H.264 over TCP via a spawned ffmpeg process.
// The Raspberry Pi 5 has no hardware H.264 encoder, so this uses software
// libx264 (ultrafast / zerolatency). View with: ffplay tcp://<pi-ip>:<port>
#pragma once
#include <cstdio>
#include "output.hpp"

class StreamOutput : public Output {
public:
    StreamOutput(int width, int height, int port, int fps = 30);
    ~StreamOutput() override;
    void on_frame(const cv::Mat& frame) override;
    bool should_quit() override { return quit_; }

private:
    int   w_, h_;
    FILE* ff_ = nullptr;   // pipe to ffmpeg stdin
    bool  quit_ = false;
};
