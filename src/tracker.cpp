#include "tracker.hpp"

#include <algorithm>
#include <limits>

static float iou(float ax1, float ay1, float ax2, float ay2,
                 float bx1, float by1, float bx2, float by2) {
    float ix1 = std::max(ax1, bx1), iy1 = std::max(ay1, by1);
    float ix2 = std::min(ax2, bx2), iy2 = std::min(ay2, by2);
    float iw = std::max(0.0f, ix2 - ix1), ih = std::max(0.0f, iy2 - iy1);
    float inter = iw * ih;
    float ua = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter;
    return ua > 0.0f ? inter / ua : 0.0f;
}

Tracker::Tracker(float iou_th, int max_age, int min_hits)
    : iou_th_(iou_th), max_age_(max_age), min_hits_(min_hits) {}

std::vector<Track> Tracker::update(const std::vector<Detection>& dets) {
    // 1. Predict: advance each track centre by its velocity.
    for (auto& t : tracks_) {
        float w = t.x2 - t.x1, h = t.y2 - t.y1;
        float cx = (t.x1 + t.x2) * 0.5f + t.vcx;
        float cy = (t.y1 + t.y2) * 0.5f + t.vcy;
        t.x1 = cx - w * 0.5f; t.x2 = cx + w * 0.5f;
        t.y1 = cy - h * 0.5f; t.y2 = cy + h * 0.5f;
        t.tsu += 1;
    }

    // 2. Greedy IoU association (highest overlap first).
    const int ND = static_cast<int>(dets.size());
    const int NT = static_cast<int>(tracks_.size());
    std::vector<int> det_to_trk(ND, -1);
    std::vector<bool> trk_used(NT, false);

    struct Pair { float iou; int d; int t; };
    std::vector<Pair> pairs;
    pairs.reserve(ND * NT);
    for (int d = 0; d < ND; ++d)
        for (int t = 0; t < NT; ++t) {
            float v = iou(dets[d].x1, dets[d].y1, dets[d].x2, dets[d].y2,
                          tracks_[t].x1, tracks_[t].y1, tracks_[t].x2, tracks_[t].y2);
            if (v >= iou_th_) pairs.push_back({v, d, t});
        }
    std::sort(pairs.begin(), pairs.end(),
              [](const Pair& a, const Pair& b) { return a.iou > b.iou; });

    for (const auto& pr : pairs) {
        if (det_to_trk[pr.d] != -1 || trk_used[pr.t]) continue;
        det_to_trk[pr.d] = pr.t;
        trk_used[pr.t] = true;
        // Update track from detection; EMA the centre velocity.
        T& t = tracks_[pr.t];
        const Detection& d = dets[pr.d];
        float old_cx = (t.x1 + t.x2) * 0.5f, old_cy = (t.y1 + t.y2) * 0.5f;
        float new_cx = (d.x1 + d.x2) * 0.5f, new_cy = (d.y1 + d.y2) * 0.5f;
        t.vcx = 0.5f * t.vcx + 0.5f * (new_cx - old_cx);
        t.vcy = 0.5f * t.vcy + 0.5f * (new_cy - old_cy);
        t.x1 = d.x1; t.y1 = d.y1; t.x2 = d.x2; t.y2 = d.y2;
        t.score = d.score;
        t.hits += 1;
        t.tsu = 0;
    }

    // 3. New tracks for unmatched detections.
    for (int d = 0; d < ND; ++d) {
        if (det_to_trk[d] != -1) continue;
        tracks_.push_back(T{next_id_++, dets[d].x1, dets[d].y1, dets[d].x2, dets[d].y2,
                            0.0f, 0.0f, 1, 0, dets[d].score});
    }

    // 4. Drop stale tracks.
    tracks_.erase(std::remove_if(tracks_.begin(), tracks_.end(),
                                 [&](const T& t) { return t.tsu > max_age_; }),
                  tracks_.end());

    // 5. Emit tracks seen this frame and confirmed.
    std::vector<Track> out;
    for (const auto& t : tracks_)
        if (t.tsu == 0 && t.hits >= min_hits_)
            out.push_back(Track{t.id, t.x1, t.y1, t.x2, t.y2, t.score});
    return out;
}
