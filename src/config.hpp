// config.hpp - CLI arguments, derived sizes, and shared constants.
#pragma once
#include <string>

constexpr int INFER_W = 416;   // model input width  (must match training imgsz)
constexpr int INFER_H = 416;   // model input height

enum class Mode { Display, Stream };

struct Args {
    Mode        mode      = Mode::Display;
    std::string hef;                      // path to best.hef
    std::string labels;                   // path to golf_ball_labels.json
    float       conf      = 0.35f;        // detection confidence threshold
    bool        rotate    = false;        // rotate 180 (upside-down camera)
    int         num_classes = 1;
    bool        profile   = false;        // print per-stage timings to stderr
    int         track_age = 15;           // frames a track survives (and keeps
                                          // coasting/visible) without a detection
    int         revive_age = 90;          // frames a lost track is remembered
                                          // (dormant) for same-spot re-ID

    // camera capture size (fed to libcamera, then resized to INFER_WxINFER_H)
    int cap_w = 1536, cap_h = 864;
    int cap_fps = 30;                     // pinned sensor frame rate
    float ev = -1.0f;                     // exposure compensation (stops), -=darker
                                          // default -1 tames office-light glare
    float contrast = 1.0f;                // 1.0 = libcamera default
    float brightness = 0.0f;              // 0.0 = libcamera default (-1..1)

    // display subcommand
    float trail     = 0.0f;               // trail seconds, 0=off, max 10
    int   display_w = 1280, display_h = 720;
    bool  border    = false;              // overlay the grass border PNG
    int   screen_w  = 1920, screen_h = 1080;  // full window size in border mode
    std::string overlay;                  // path to the RGBA border PNG

    // stream subcommand
    int   port      = 5000;
    int   stream_w  = 1280, stream_h = 720;

    // derived output size (display_* or stream_*)
    int   out_w = 1280, out_h = 720;

    std::string label = "golf_ball";      // loaded from labels json
};

// Parse argv. Returns false (and prints usage) on error or --help.
bool parse_args(int argc, char** argv, Args& out);

// Read labels[1] from the JSON (falls back to "golf_ball").
std::string load_label(const std::string& labels_json);
