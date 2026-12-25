#!/usr/bin/env bash
# Render the GUI headlessly under Xvfb and convert the PPM screenshot to PNG.
#
# Usage: scripts/make-screenshots.sh [OUT_PNG] [DEMO_INDEX]
# Defaults: docs/screenshots/gui.png and DEMO_INDEX=0
set -euo pipefail

cd "$(dirname "$0")/.."

BIN_DIR="${BIN_DIR:-build}"
MODEL="${MODEL:-models/mnist-cnn.model}"
DATA_DIR="${DATA_DIR:-data/mnist}"
OUT="${1:-docs/screenshots/gui.png}"
DEMO_INDEX="${2:-${DEMO_INDEX:-0}}"

if [ ! -x "$BIN_DIR/mnist-c-gui" ]; then
  echo "error: $BIN_DIR/mnist-c-gui not built; run 'make gui' first" >&2
  exit 1
fi
if [ ! -f "$MODEL" ]; then
  echo "error: model $MODEL not found; train first" >&2
  exit 1
fi

mkdir -p "$(dirname "$OUT")"
TMPDIR_SHOT="$(mktemp -d)"
trap 'rm -rf "$TMPDIR_SHOT"' EXIT
PPM="$TMPDIR_SHOT/gui.ppm"

run_gui() {
  if command -v xvfb-run >/dev/null 2>&1; then
    SDL_AUDIODRIVER=dummy xvfb-run -a -s "-screen 0 1024x768x24" \
      "$BIN_DIR/mnist-c-gui" --model "$MODEL" --data-dir "$DATA_DIR" \
      --demo-index "$DEMO_INDEX" --screenshot "$PPM"
  else
    SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy \
      "$BIN_DIR/mnist-c-gui" --model "$MODEL" --data-dir "$DATA_DIR" \
      --demo-index "$DEMO_INDEX" --screenshot "$PPM"
  fi
}
run_gui

CONVERTER=""
if command -v magick >/dev/null 2>&1; then
  CONVERTER="magick"
elif command -v convert >/dev/null 2>&1; then
  CONVERTER="convert"
fi
if [ -n "$CONVERTER" ]; then
  "$CONVERTER" "$PPM" "$OUT"
else
  echo "error: ImageMagick (magick/convert) not found" >&2
  exit 1
fi
echo "wrote $OUT"
