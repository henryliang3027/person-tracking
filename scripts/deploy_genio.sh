#!/usr/bin/env bash
# Copy the pipeline to the MediaTek Genio 720 board (Yocto: no git there) and use configs/genio720.yaml as its
# config.yaml, so `python3 main.py ...` on the board picks it up without --config.
#   scripts/deploy_genio.sh [user@host] [remote dir]      default root@192.168.51.47 /py/integrate
# On the board: cd /py/integrate && python3 main.py --source a.mp4 b.mp4 --no-cupola --gallery per_camera
# One-time board setup (Yocto has no PyYAML / lap / tz database): pip3 install pyyaml lap tzdata
# Changes made on the board are not in git: copy them back (scp) and commit them here.
set -euo pipefail
HOST=${1:-root@192.168.51.47}
DIR=${2:-/py/integrate}
cd "$(dirname "$0")/.."   # repo root
ssh "$HOST" "mkdir -p $DIR/person_pipeline $DIR/tools/genio"
rsync -a --delete --exclude __pycache__ person_pipeline/ "$HOST:$DIR/person_pipeline/"
rsync -a --exclude __pycache__ tools/genio/ "$HOST:$DIR/tools/genio/"
rsync -a main.py "$HOST:$DIR/"
rsync -a configs/genio720.yaml "$HOST:$DIR/config.yaml"
ssh "$HOST" "python3 -c 'import yaml, lap, tzdata' 2>/dev/null || pip3 install pyyaml lap tzdata"
echo "deployed $(git describe --always --dirty 2>/dev/null || echo '?') to $HOST:$DIR"
