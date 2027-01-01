#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
#
# Rebuilds the video at the top of the README from a capture, its trained splats and its mesh:
#
#   scripts/media/build_readme_video.sh --capture <capture.valset> --model <model.ply> --mesh <mesh.obj> \
#       --out <video.mp4> [--config <config.json>] [--cameras <model.cams.json>] [--draft] \
#       [--only launch|capture|process|splats|mesh|end] [--work <folder>]
#
# See README.md beside this script. Needs macOS (the pictures come from the command-line tool), python3 with
# numpy and Pillow, and ffmpeg. SPLATELIER_CLI=<path> uses that build of the tool instead of
# scripts/run-release.sh, which builds it first.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="${PYTHON:-python3}"
CLI="${SPLATELIER_CLI:-$(dirname "$SCRIPT_DIR")/run-release.sh}"

[ "$(uname)" = Darwin ] || { echo "the README video can only be built on a Mac" >&2; exit 1; }
command -v ffmpeg >/dev/null || { echo "ffmpeg not found (brew install ffmpeg)" >&2; exit 1; }
"$PYTHON" -c "import numpy, PIL" 2>/dev/null \
    || { echo "$PYTHON needs numpy and Pillow (pip install numpy pillow)" >&2; exit 1; }
[ -x "$CLI" ] || { echo "no such program: $CLI (SPLATELIER_CLI)" >&2; exit 1; }
"$SCRIPT_DIR/fetch_fonts.sh" >/dev/null

exec "$PYTHON" "$SCRIPT_DIR/render_readme_video.py" --cli "$CLI" "$@"
