#!/usr/bin/env bash
# deploy_to_pi.sh
# ===============
# Deploys the C++ golf ball tracker to a Raspberry Pi 5 and builds it there.
#
# Assumes on the Pi (see MANUAL.md sections 2-4):
#   - Raspberry Pi OS (64-bit), camera verified with rpicam-hello
#   - Hailo stack installed from the Developer Zone .debs, verified with
#       hailortcli fw-control identify
#   - SSH access for the pi user
#
# Assumes on this (dev) machine:
#   - best.hef and nms_config.json exist at the repo root (from compile_hef.py)
#
# Usage (from WSL2 or Linux, at the repo root):
#   bash scripts/deploy_to_pi.sh <pi-ip> [pi-user]
set -euo pipefail

if [[ $# -lt 1 ]]; then echo "Usage: $0 <pi-ip-address> [pi-user]"; exit 1; fi
PI_IP="$1"; PI_USER="${2:-pi}"; PI_HOST="${PI_USER}@${PI_IP}"
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
HEF_PATH="${HEF_PATH:-$REPO_ROOT/best.hef}"
NMS_PATH="${NMS_PATH:-$REPO_ROOT/nms_config.json}"

GREEN='\033[0;32m'; YELLOW='\033[1;33m'; RED='\033[0;31m'; NC='\033[0m'
ok()   { echo -e "${GREEN}[OK]${NC}  $*"; }
info() { echo -e "${YELLOW}[--]${NC}  $*"; }
fail() { echo -e "${RED}[ERR]${NC} $*"; exit 1; }

CTRL="/tmp/ssh-gbt3-$$"
SSH="ssh -o ControlMaster=auto -o ControlPath=${CTRL} -o ControlPersist=120"
SCP="scp -o ControlMaster=auto -o ControlPath=${CTRL} -o ControlPersist=120"
cleanup() { ssh -O exit -o ControlPath="${CTRL}" "${PI_HOST}" 2>/dev/null || true; }
trap cleanup EXIT

echo "=================================================="
echo " Golf Ball Tracker (C++) - Deploy to ${PI_HOST}"
echo "=================================================="

# ---- Phase 1: preflight ----
info "Phase 1: preflight"
[[ -f "$HEF_PATH" ]] || fail "Missing model: $HEF_PATH (run compile/compile_hef.py)"
[[ -f "$NMS_PATH" ]] || info "nms_config.json not found at $NMS_PATH (optional on Pi; continuing)"
for f in CMakeLists.txt src/main.cpp scripts/build_on_pi.sh \
         scripts/systemd/golf-ball-tracker.service golf_ball_labels.json; do
    [[ -f "$REPO_ROOT/$f" ]] || fail "Missing local file: $REPO_ROOT/$f"
done
$SSH -o ConnectTimeout=5 "$PI_HOST" "exit 0" || fail "Cannot SSH to ${PI_HOST}"
ok "preflight passed"

# ---- Phase 2: transfer ----
info "Phase 2: transfer"
$SSH "$PI_HOST" "mkdir -p ~/golf_ball_model ~/golf_ball_tracker/src ~/golf_ball_tracker/scripts/systemd ~/.config/systemd/user"
$SCP "$HEF_PATH" "$PI_HOST:~/golf_ball_model/best.hef"; ok "best.hef"
[[ -f "$NMS_PATH" ]] && { $SCP "$NMS_PATH" "$PI_HOST:~/golf_ball_model/nms_config.json"; ok "nms_config.json"; }
$SCP "$REPO_ROOT/golf_ball_labels.json" "$PI_HOST:~/golf_ball_model/golf_ball_labels.json"; ok "labels"
if [[ -f "$REPO_ROOT/ImageSurround/grass_border_transparent.png" ]]; then
    $SCP "$REPO_ROOT/ImageSurround/grass_border_transparent.png" "$PI_HOST:~/golf_ball_model/grass_border_transparent.png"; ok "grass border PNG"
fi
$SCP "$REPO_ROOT"/src/*.cpp "$REPO_ROOT"/src/*.hpp "$PI_HOST:~/golf_ball_tracker/src/"; ok "src/"
$SCP "$REPO_ROOT/CMakeLists.txt" "$PI_HOST:~/golf_ball_tracker/CMakeLists.txt"; ok "CMakeLists.txt"
$SCP "$REPO_ROOT/scripts/build_on_pi.sh" "$PI_HOST:~/golf_ball_tracker/scripts/build_on_pi.sh"; ok "build script"
$SCP "$REPO_ROOT/scripts/systemd/golf-ball-tracker.service" "$PI_HOST:~/.config/systemd/user/golf-ball-tracker.service"; ok "service"

# ---- Phase 3: build deps + build ----
info "Phase 3: build dependencies + compile (sudo password may be requested)"
$SSH -t "$PI_HOST" 'sudo apt-get update -qq && sudo apt-get install -y -qq cmake g++ pkg-config libcamera-dev libopencv-dev ffmpeg'
ok "build deps present"
$SSH "$PI_HOST" 'bash ~/golf_ball_tracker/scripts/build_on_pi.sh'
ok "compiled"
$SSH "$PI_HOST" "systemctl --user daemon-reload && loginctl enable-linger ${PI_USER}"
ok "systemd reloaded, linger enabled"

# ---- Phase 4: verify ----
info "Phase 4: verify"
$SSH "$PI_HOST" 'bash -s' <<'VERIFY'
G='\033[0;32m'; R='\033[0;31m'; N='\033[0m'
command -v hailortcli >/dev/null && hailortcli fw-control identify >/dev/null 2>&1 \
  && echo -e "${G}[OK]${N} Hailo device responds" || echo -e "${R}[FAIL]${N} hailortcli fw-control identify"
[[ -x ~/golf_ball_tracker/build/golf_ball_tracker ]] \
  && echo -e "${G}[OK]${N} binary built" || echo -e "${R}[FAIL]${N} binary missing"
[[ -f ~/golf_ball_model/best.hef ]] \
  && echo -e "${G}[OK]${N} best.hef present ($(du -h ~/golf_ball_model/best.hef | cut -f1))" \
  || echo -e "${R}[FAIL]${N} best.hef missing"
VERIFY

echo
echo "=================================================="
echo -e "${GREEN} Deploy complete.${NC}"
echo " Manual run (SSH into the Pi):"
echo "   ~/golf_ball_tracker/build/golf_ball_tracker display --trail 5"
echo "   ~/golf_ball_tracker/build/golf_ball_tracker stream --port 5000"
echo "   # then on your laptop:  ffplay tcp://${PI_IP}:5000"
echo
echo " Run as a service:"
echo "   systemctl --user enable --now golf-ball-tracker"
echo "   journalctl --user -u golf-ball-tracker -f"
echo "=================================================="
