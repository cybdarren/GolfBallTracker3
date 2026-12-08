// display_output.hpp - fullscreen OpenCV window, with optional grass border.
#pragma once
#include <string>

#include <opencv2/core.hpp>

#include "output.hpp"

class DisplayOutput : public Output {
public:
    // Plain display (video fills the window).
    DisplayOutput();
    // Border mode: the video (display_w x display_h) sits in the centre of a
    // screen_w x screen_h window; the RGBA overlay PNG fills the surround.
    DisplayOutput(bool border, int screen_w, int screen_h,
                  int display_w, int display_h, const std::string& overlay_png);
    ~DisplayOutput() override;

    void on_frame(const cv::Mat& frame) override;
    bool should_quit() override { return quit_; }

private:
    void show(const cv::Mat& img);

    static constexpr const char* kWindow = "Golf Ball Detector";
    bool    quit_   = false;
    bool    border_ = false;
    int     dw_ = 0, dh_ = 0;   // video area size
    int     xo_ = 0, yo_ = 0;   // centre offset within the canvas
    cv::Mat canvas_;            // screen-size base with the border pre-composited
};
