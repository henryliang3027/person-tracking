#!/usr/bin/env bash
# Copy the pipeline to the MediaTek Genio 720 board and use config_genio.yaml there as config.yaml.
#   ./deploy_genio.sh [user@host] [remote dir]      default root@192.168.51.47 /py/integrate
# On the board: cd /py/integrate && python3 main.py --source a.mp4 b.mp4 --no-cupola --gallery per_camera
# One-time board setup (Yocto has no PyYAML / lap / tz database): pip3 install pyyaml lap tzdata
set -euo pipefail
HOST=${1:-root@192.168.51.47}
DIR=${2:-/py/integrate}
cd "$(dirname "$0")"
ssh "$HOST" "mkdir -p $DIR/person_pipeline"
rsync -a --delete --exclude __pycache__ person_pipeline/ "$HOST:$DIR/person_pipeline/"
rsync -a main.py genio_mot.py "$HOST:$DIR/"
rsync -a config_genio.yaml "$HOST:$DIR/config.yaml"
ssh "$HOST" "python3 -c 'import yaml, lap, tzdata' 2>/dev/null || pip3 install pyyaml lap tzdata"
echo "deployed to $HOST:$DIR"
