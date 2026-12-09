#include "config.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>

static std::string home_path(const char* rel) {
    const char* h = std::getenv("HOME");
    std::string base = h ? h : ".";
    return base + rel;
}

static bool parse_size(const std::string& s, int& w, int& h) {
    auto x = s.find_first_of("xX");
    if (x == std::string::npos) return false;
    w = std::atoi(s.substr(0, x).c_str());
    h = std::atoi(s.substr(x + 1).c_str());
    return w > 0 && h > 0;
}

static void usage() {
    std::printf(
        "Usage: golf_ball_tracker <display|stream> [options]\n\n"
        "Shared options:\n"
        "  --hef PATH        HEF model path (default ~/golf_ball_model/best.hef)\n"
        "  --labels PATH     labels JSON   (default ~/golf_ball_model/golf_ball_labels.json)\n"
        "  --conf FLOAT      confidence threshold (default 0.35)\n"
        "  --classes INT     number of model classes (default 1)\n"
        "  --rotate          rotate image 180 degrees\n"
        "  --cap-size WxH    camera capture size (default 1536x864)\n"
        "  --cap-fps INT     pinned camera frame rate (default 30)\n"
        "  --ev FLOAT        exposure compensation in stops, negative=darker (default -1)\n"
        "                    -1 to -2 tames white glare/specular highlights; 0 disables\n"
        "  --contrast FLOAT  contrast, 1.0=normal (default 1.0)\n"
        "  --brightness FLOAT  brightness -1..1, 0=normal (default 0)\n"
        "  --track-age INT   frames a ball stays drawn/coasting through missed detections (default 15)\n"
        "  --revive-age INT  frames a lost ball is remembered for same-spot re-ID (default 90)\n"
        "  --profile         print avg per-stage timings to stderr every 60 frames\n\n"
        "display options:\n"
        "  --display-size WxH  render (video) size (default 1280x720)\n"
        "  --trail SECS        trajectory trail seconds, 0=off, max 10 (default 0)\n"
        "  --border            overlay the grass border PNG around the video\n"
        "  --screen-size WxH   full window size in border mode (default 1920x1080)\n"
        "  --overlay PATH      border PNG (default ~/golf_ball_model/grass_border_transparent.png)\n\n"
        "stream options:\n"
        "  --stream-size WxH   encode size (default 1280x720)\n"
        "  --port INT          TCP port (default 5000)\n"
        "    View with: ffplay tcp://<pi-ip>:<port>\n");
}

bool parse_args(int argc, char** argv, Args& a) {
    a.hef     = home_path("/golf_ball_model/best.hef");
    a.labels  = home_path("/golf_ball_model/golf_ball_labels.json");
    a.overlay = home_path("/golf_ball_model/grass_border_transparent.png");

    if (argc < 2) { usage(); return false; }

    std::string mode = argv[1];
    if (mode == "display")      a.mode = Mode::Display;
    else if (mode == "stream")  a.mode = Mode::Stream;
    else if (mode == "-h" || mode == "--help") { usage(); return false; }
    else { std::fprintf(stderr, "Unknown mode: %s\n", mode.c_str()); usage(); return false; }

    for (int i = 2; i < argc; ++i) {
        std::string f = argv[i];
        auto next = [&](const char* name) -> std::string {
            if (i + 1 >= argc) { std::fprintf(stderr, "%s needs a value\n", name); std::exit(2); }
            return argv[++i];
        };
        if      (f == "--hef")          a.hef = next("--hef");
        else if (f == "--labels")       a.labels = next("--labels");
        else if (f == "--conf")         a.conf = std::atof(next("--conf").c_str());
        else if (f == "--classes")      a.num_classes = std::atoi(next("--classes").c_str());
        else if (f == "--rotate")       a.rotate = true;
        else if (f == "--profile")      a.profile = true;
        else if (f == "--cap-size")     parse_size(next("--cap-size"), a.cap_w, a.cap_h);
        else if (f == "--cap-fps")      a.cap_fps = std::atoi(next("--cap-fps").c_str());
        else if (f == "--ev")           a.ev = std::atof(next("--ev").c_str());
        else if (f == "--contrast")     a.contrast = std::atof(next("--contrast").c_str());
        else if (f == "--brightness")   a.brightness = std::atof(next("--brightness").c_str());
        else if (f == "--track-age")    a.track_age = std::atoi(next("--track-age").c_str());
        else if (f == "--revive-age")   a.revive_age = std::atoi(next("--revive-age").c_str());
        else if (f == "--display-size") parse_size(next("--display-size"), a.display_w, a.display_h);
        else if (f == "--trail")        a.trail = std::atof(next("--trail").c_str());
        else if (f == "--border")       a.border = true;
        else if (f == "--screen-size")  parse_size(next("--screen-size"), a.screen_w, a.screen_h);
        else if (f == "--overlay")      a.overlay = next("--overlay");
        else if (f == "--stream-size")  parse_size(next("--stream-size"), a.stream_w, a.stream_h);
        else if (f == "--port")         a.port = std::atoi(next("--port").c_str());
        else if (f == "-h" || f == "--help") { usage(); return false; }
        else { std::fprintf(stderr, "Unknown option: %s\n", f.c_str()); usage(); return false; }
    }

    if (a.trail < 0) a.trail = 0;
    if (a.trail > 10) a.trail = 10;
    if (a.track_age < 1) a.track_age = 1;
    if (a.revive_age < a.track_age) a.revive_age = a.track_age;
    if (a.mode == Mode::Display) { a.out_w = a.display_w; a.out_h = a.display_h; }
    else                         { a.out_w = a.stream_w;  a.out_h = a.stream_h;  }

    a.label = load_label(a.labels);
    return true;
}

std::string load_label(const std::string& labels_json) {
    // Minimal parse of {"labels": ["unlabeled", "golf_ball"]} - returns the 2nd
    // entry. Avoids a JSON dependency for this one tiny file.
    std::ifstream f(labels_json);
    if (!f) return "golf_ball";
    std::stringstream ss; ss << f.rdbuf();
    std::string s = ss.str();
    auto lb = s.find("labels");
    if (lb == std::string::npos) return "golf_ball";
    // collect quoted strings after "labels"
    size_t pos = lb;
    std::string first, second;
    for (int n = 0; n < 2; ++n) {
        auto q1 = s.find('"', pos + (n == 0 ? 6 : 0));
        if (n == 0) q1 = s.find('"', s.find('[', lb));
        if (q1 == std::string::npos) break;
        auto q2 = s.find('"', q1 + 1);
        if (q2 == std::string::npos) break;
        std::string val = s.substr(q1 + 1, q2 - q1 - 1);
        (n == 0 ? first : second) = val;
        pos = q2 + 1;
    }
    return !second.empty() ? second : (!first.empty() ? first : "golf_ball");
}
