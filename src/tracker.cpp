#include "tracker.hpp"

#include <algorithm>
#include <cmath>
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

Tracker::Tracker(float iou_th, int max_age, int min_hits, int revive_age)
    : iou_th_(iou_th), max_age_(max_age), min_hits_(min_hits),
      revive_age_(std::max(revive_age, max_age)) {}

std::vector<Track> Tracker::update(const std::vector<Detection>& dets) {
    // 1. Predict: advance each track centre by its velocity, but damp the
    //    velocity each frame and keep the box on-screen. Without this, a lost
    //    track coasts at a stale velocity for up to max_age_ frames and drifts
    //    far across the frame ("zooms off") before being dropped. Decaying the
    //    velocity makes a lost ball continue briefly then settle in place; the
    //    clamp stops a single bad velocity from launching the box off-screen.
    //    Matched tracks recompute velocity from the detection below, so the
    //    damping only affects tracks that are actually coasting.
    constexpr float VEL_DECAY = 0.6f;   // per-frame velocity damping
    constexpr float VEL_MAX   = 0.06f;  // max centre move/frame (normalised)
    for (auto& t : tracks_) {
        t.vcx = std::clamp(t.vcx, -VEL_MAX, VEL_MAX);
        t.vcy = std::clamp(t.vcy, -VEL_MAX, VEL_MAX);
        float w = t.x2 - t.x1, h = t.y2 - t.y1;
        float cx = (t.x1 + t.x2) * 0.5f + t.vcx;
        float cy = (t.y1 + t.y2) * 0.5f + t.vcy;
        cx = std::clamp(cx, w * 0.5f, 1.0f - w * 0.5f);
        cy = std::clamp(cy, h * 0.5f, 1.0f - h * 0.5f);
        t.x1 = cx - w * 0.5f; t.x2 = cx + w * 0.5f;
        t.y1 = cy - h * 0.5f; t.y2 = cy + h * 0.5f;
        t.vcx *= VEL_DECAY; t.vcy *= VEL_DECAY;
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
        // Update track from detection; EMA the centre velocity. If this track
        // was dormant (lost longer than it was drawn), it is being revived
        // after a gap, so zero the velocity instead of inferring a huge jump.
        T& t = tracks_[pr.t];
        const Detection& d = dets[pr.d];
        bool was_dormant = t.tsu > max_age_;
        float old_cx = (t.x1 + t.x2) * 0.5f, old_cy = (t.y1 + t.y2) * 0.5f;
        float new_cx = (d.x1 + d.x2) * 0.5f, new_cy = (d.y1 + d.y2) * 0.5f;
        if (was_dormant) { t.vcx = 0.0f; t.vcy = 0.0f; }
        else {
            t.vcx = 0.5f * t.vcx + 0.5f * (new_cx - old_cx);
            t.vcy = 0.5f * t.vcy + 0.5f * (new_cy - old_cy);
        }
        t.x1 = d.x1; t.y1 = d.y1; t.x2 = d.x2; t.y2 = d.y2;
        t.score = d.score;
        t.hits += 1;
        t.tsu = 0;
    }

    // 2b. Distance (re-)association for still-unmatched detections. Catches a
    //     stationary/slow ball that was lost and reappears in roughly the same
    //     place - including a dormant track past max_age_ - where IoU with the
    //     coasted box has fallen below iou_th_. Nearest centre within a radius
    //     scaled by ball size, so a reappearing ball keeps its original ID.
    struct DPair { float dist; int d; int t; };
    std::vector<DPair> dpairs;
    for (int d = 0; d < ND; ++d) {
        if (det_to_trk[d] != -1) continue;
        float dcx = (dets[d].x1 + dets[d].x2) * 0.5f;
        float dcy = (dets[d].y1 + dets[d].y2) * 0.5f;
        for (int t = 0; t < NT; ++t) {
            if (trk_used[t]) continue;
            const T& tk = tracks_[t];
            float tcx = (tk.x1 + tk.x2) * 0.5f, tcy = (tk.y1 + tk.y2) * 0.5f;
            float dx = dcx - tcx, dy = dcy - tcy;
            float dist = std::sqrt(dx * dx + dy * dy);
            float w = std::max(tk.x2 - tk.x1, dets[d].x2 - dets[d].x1);
            float h = std::max(tk.y2 - tk.y1, dets[d].y2 - dets[d].y1);
            float radius = std::clamp(std::max(w, h) * 2.0f, 0.04f, 0.15f);
            if (dist <= radius) dpairs.push_back({dist, d, t});
        }
    }
    std::sort(dpairs.begin(), dpairs.end(),
              [](const DPair& a, const DPair& b) { return a.dist < b.dist; });
    for (const auto& pr : dpairs) {
        if (det_to_trk[pr.d] != -1 || trk_used[pr.t]) continue;
        det_to_trk[pr.d] = pr.t;
        trk_used[pr.t] = true;
        T& t = tracks_[pr.t];
        const Detection& d = dets[pr.d];
        t.x1 = d.x1; t.y1 = d.y1; t.x2 = d.x2; t.y2 = d.y2;
        t.score = d.score;
        t.vcx = 0.0f; t.vcy = 0.0f;   // revived after a gap: no inferred motion
        t.hits += 1;
        t.tsu = 0;
    }

    // 3. New tracks for unmatched detections.
    for (int d = 0; d < ND; ++d) {
        if (det_to_trk[d] != -1) continue;
        tracks_.push_back(T{next_id_++, dets[d].x1, dets[d].y1, dets[d].x2, dets[d].y2,
                            0.0f, 0.0f, 1, 0, dets[d].score});
    }

    // 4. Drop tracks lost longer than the revive window. Between max_age_ and
    //    revive_age_ a track is kept dormant (remembered for re-ID) but not
    //    drawn; only past revive_age_ is it forgotten.
    tracks_.erase(std::remove_if(tracks_.begin(), tracks_.end(),
                                 [&](const T& t) { return t.tsu > revive_age_; }),
                  tracks_.end());

    // 5. Emit confirmed tracks within the drawing window. A track still coasting
    //    (tsu > 0, up to max_age_) is emitted so a ball stays tracked/visible
    //    through missed detections; dormant tracks (tsu > max_age_) are kept in
    //    memory for re-identification but not drawn.
    std::vector<Track> out;
    for (const auto& t : tracks_)
        if (t.hits >= min_hits_ && t.tsu <= max_age_)
            out.push_back(Track{t.id, t.x1, t.y1, t.x2, t.y2, t.score});
    return out;
}
