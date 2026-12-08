// output.hpp - sink interface for annotated frames.
#pragma once
#include <opencv2/core.hpp>

class Output {
public:
    virtual ~Output() = default;
    // frame: annotated BGR, sized out_w x out_h.
    virtual void on_frame(const cv::Mat& frame) = 0;
    // true when the user asked to quit (e.g. closed the display window).
    virtual bool should_quit() { return false; }
};
