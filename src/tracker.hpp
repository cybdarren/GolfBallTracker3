// tracker.hpp - lightweight multi-object tracker (SORT-style) giving stable IDs.
// Golf balls are few, so greedy IoU association is sufficient (no Hungarian).
#pragma once
#include <vector>
#include "hailo_infer.hpp"

struct Track {
    int   id;
    float x1, y1, x2, y2;   // normalised current estimate
    float score;
};

class Tracker {
public:
    Tracker(float iou_th = 0.3f, int max_age = 15, int min_hits = 2);

    // Feed this frame's detections; returns the tracks matched this frame.
    std::vector<Track> update(const std::vector<Detection>& dets);

private:
    struct T {
        int   id;
        float x1, y1, x2, y2;
        float vcx, vcy;      // centre velocity (normalised units / frame)
        int   hits;
        int   tsu;           // time (frames) since last update
        float score;
    };
    std::vector<T> tracks_;
    int   next_id_ = 1;
    float iou_th_;
    int   max_age_;
    int   min_hits_;
};
