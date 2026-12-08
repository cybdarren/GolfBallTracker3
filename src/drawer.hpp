// drawer.hpp - annotates frames with boxes, IDs, FPS and fading trails.
#pragma once
#include <chrono>
#include <deque>
#include <string>
#include <unordered_map>
#include <vector>

#include <opencv2/core.hpp>

#include "tracker.hpp"

class Drawer {
public:
    Drawer(const std::string& label, bool rotate, float trail_secs);

    // frame: BGR, sized out_w x out_h, in camera orientation.
    // tracks: normalised coords in camera orientation.
    // Rotation (if enabled) and all annotation happen here, in place.
    void draw(cv::Mat& frame, const std::vector<Track>& tracks, float fps);

private:
    struct Pt { double t; int x; int y; };
    std::string label_;
    bool rotate_;
    float trail_secs_;
    std::unordered_map<int, std::deque<Pt>> trails_;

    static double now_s();
};
