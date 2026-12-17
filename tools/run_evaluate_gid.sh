#!/usr/bin/env bash
# Run evaluate_gid.py on one evaluation folder, inside the reid-heatmap image (it needs the service's LiveAssociator).
#   tools/run_evaluate_gid.sh ~/gid_eval/20261123_124935_125035      reads <folder>/eval.json, writes <folder>/results/
# The running global-ID service (port 8765) is not used or changed. See evaluate_gid.py for eval.json and the method.
set -euo pipefail
DIR=$(realpath "${1:?usage: $0 <folder with eval.json>}")
HERE=$(cd "$(dirname "$0")" && pwd)
REID=${REID_HEATMAP:-$HOME/Documents/Github/ext/reid-heatmap}
cd "$REID"
docker compose run --rm --no-deps -T --user "$(id -u):$(id -g)" -e HOME=/tmp \
  -v "$DIR:/eval" -v "$HERE/evaluate_gid.py:/evaluate_gid.py:ro" \
  multi_cam python /evaluate_gid.py /eval/eval.json --out /eval/results </dev/null
