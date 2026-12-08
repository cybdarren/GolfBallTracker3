#include "drawer.hpp"

#include <algorithm>

#include <opencv2/imgproc.hpp>

Drawer::Drawer(const std::string& label, bool rotate, float trail_secs)
    : label_(label), rotate_(rotate), trail_secs_(trail_secs) {}

double Drawer::now_s() {
    using namespace std::chrono;
    return duration<double>(steady_clock::now().time_since_epoch()).count();
}

void Drawer::draw(cv::Mat& frame, const std::vector<Track>& tracks, float fps) {
    const int W = frame.cols, H = frame.rows;
    if (rotate_) cv::rotate(frame, frame, cv::ROTATE_180);

    const cv::Scalar green(0, 255, 0);
    const double t = now_s();

    // --- update trail history (pixel coords in display orientation) ---
    if (trail_secs_ > 0.0f) {
        for (const auto& trk : tracks) {
            int cx, cy;
            if (rotate_) {
                cx = static_cast<int>(W - (trk.x1 + trk.x2) * 0.5f * W);
                cy = static_cast<int>(H - (trk.y1 + trk.y2) * 0.5f * H);
            } else {
                cx = static_cast<int>((trk.x1 + trk.x2) * 0.5f * W);
                cy = static_cast<int>((trk.y1 + trk.y2) * 0.5f * H);
            }
            trails_[trk.id].push_back({t, cx, cy});
        }
        // expire old points / tracks and draw
        const double cutoff = t - trail_secs_;
        for (auto it = trails_.begin(); it != trails_.end();) {
            auto& pts = it->second;
            while (!pts.empty() && pts.front().t < cutoff) pts.pop_front();
            if (pts.empty()) { it = trails_.erase(it); continue; }
            const int n = static_cast<int>(pts.size());
            for (int i = 1; i < n; ++i) {
                float frac = static_cast<float>(i) / n;
                cv::line(frame, {pts[i - 1].x, pts[i - 1].y}, {pts[i].x, pts[i].y},
                         cv::Scalar(0, static_cast<int>(50 + 205 * frac), 0),
                         std::max(1, static_cast<int>(5 * frac)));
            }
            ++it;
        }
    }

    // --- boxes + labels ---
    for (const auto& trk : tracks) {
        int x1, y1, x2, y2;
        if (rotate_) {
            x1 = static_cast<int>(W - trk.x2 * W); y1 = static_cast<int>(H - trk.y2 * H);
            x2 = static_cast<int>(W - trk.x1 * W); y2 = static_cast<int>(H - trk.y1 * H);
        } else {
            x1 = static_cast<int>(trk.x1 * W); y1 = static_cast<int>(trk.y1 * H);
            x2 = static_cast<int>(trk.x2 * W); y2 = static_cast<int>(trk.y2 * H);
        }
        cv::rectangle(frame, {x1, y1}, {x2, y2}, green, 2);
        char buf[96];
        std::snprintf(buf, sizeof(buf), "%s #%d %.2f", label_.c_str(), trk.id, trk.score);
        cv::putText(frame, buf, {x1, std::max(y1 - 6, 12)},
                    cv::FONT_HERSHEY_SIMPLEX, 0.6, green, 2);
    }

    // --- FPS / detection count ---
    char hud[64];
    std::snprintf(hud, sizeof(hud), "FPS:%.1f  Det:%zu", fps, tracks.size());
    cv::putText(frame, hud, {10, 30}, cv::FONT_HERSHEY_SIMPLEX, 0.8,
                cv::Scalar(0, 200, 255), 2);
}
