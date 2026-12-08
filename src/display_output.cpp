#include "display_output.hpp"

#include <cstdio>
#include <stdexcept>

#include <opencv2/highgui.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

DisplayOutput::DisplayOutput() {
    cv::namedWindow(kWindow, cv::WINDOW_NORMAL);
    cv::setWindowProperty(kWindow, cv::WND_PROP_FULLSCREEN, cv::WINDOW_FULLSCREEN);
    std::printf("Fullscreen window open. Press Q or Esc to quit.\n");
}

DisplayOutput::DisplayOutput(bool border, int screen_w, int screen_h,
                             int display_w, int display_h,
                             const std::string& overlay_png)
    : border_(border), dw_(display_w), dh_(display_h) {
    cv::namedWindow(kWindow, cv::WINDOW_NORMAL);
    cv::setWindowProperty(kWindow, cv::WND_PROP_FULLSCREEN, cv::WINDOW_FULLSCREEN);

    if (border_) {
        cv::Mat raw = cv::imread(overlay_png, cv::IMREAD_UNCHANGED);  // BGRA
        if (raw.empty())
            throw std::runtime_error("overlay PNG not found: " + overlay_png);
        if (raw.channels() != 4)
            throw std::runtime_error("overlay PNG must be RGBA (has alpha)");

        cv::Mat bgra;
        cv::resize(raw, bgra, cv::Size(screen_w, screen_h));

        // Pre-composite the border over a black background:
        //   canvas = border_rgb * alpha   (background is black -> (1-alpha)*0)
        std::vector<cv::Mat> ch;
        cv::split(bgra, ch);                       // B, G, R, A
        cv::Mat bgr, alpha;
        cv::merge(std::vector<cv::Mat>{ch[0], ch[1], ch[2]}, bgr);
        ch[3].convertTo(alpha, CV_32FC1, 1.0 / 255.0);

        cv::Mat bgr_f;
        bgr.convertTo(bgr_f, CV_32FC3);
        cv::Mat alpha3;
        cv::cvtColor(alpha, alpha3, cv::COLOR_GRAY2BGR);
        cv::Mat comp = bgr_f.mul(alpha3);
        comp.convertTo(canvas_, CV_8UC3);

        xo_ = (screen_w - dw_) / 2;
        yo_ = (screen_h - dh_) / 2;
        if (xo_ < 0 || yo_ < 0)
            throw std::runtime_error("display size larger than screen size");
    }
    std::printf("Fullscreen window open%s. Press Q or Esc to quit.\n",
                border_ ? " (grass border)" : "");
}

DisplayOutput::~DisplayOutput() {
    cv::destroyAllWindows();
}

void DisplayOutput::show(const cv::Mat& img) {
    cv::imshow(kWindow, img);
    int key = cv::waitKey(1) & 0xFF;
    if (key == 'q' || key == 'Q' || key == 27) quit_ = true;
    if (cv::getWindowProperty(kWindow, cv::WND_PROP_VISIBLE) < 1) quit_ = true;
}

void DisplayOutput::on_frame(const cv::Mat& frame) {
    if (!border_) { show(frame); return; }

    // Place the (resized) video into the transparent centre of the border.
    cv::Mat video = frame;
    if (frame.cols != dw_ || frame.rows != dh_)
        cv::resize(frame, video, cv::Size(dw_, dh_));
    video.copyTo(canvas_(cv::Rect(xo_, yo_, dw_, dh_)));
    show(canvas_);
}
