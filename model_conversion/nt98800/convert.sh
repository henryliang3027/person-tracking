#!/bin/bash
# Convert a cut YOLO26 ONNX to an NT98800 nvt_model.bin on the conversion host (192.168.50.46).
# Usage (on the conversion host):
#   bash convert.sh <pattern-name> <model_nvt.onnx> <gen_config.txt>
# Example:
#   bash convert.sh yolo26s_1920x960 yolo26s_1920x960_nvt.onnx gen_config_yolo26s_1920x960.txt
# Output: ~/git_projects/nt98800_yolo/work/output/<pattern-name>/sdk/nvt_model.bin
set -e
N=${1:?pattern name}; ONNX=${2:?onnx}; CFG=${3:?gen_config}
P=~/git_projects/nt98800_yolo
W=$P/work
mkdir -p $W/config/$N/cnn25 $W/input/model/$N          # the tool always looks in <pattern>/cnn25/
cp "$ONNX" $W/input/model/$N/deploy_float.onnx
cp "$CFG" $W/config/$N/cnn25/gen_config.txt
sed -i "s#^\[path/model_dir\] = .*#[path/model_dir] = $W/input/model/$N#" $W/config/$N/cnn25/gen_config.txt
rm -rf $W/output/$N $W/input/model/$N/deploy.onnx
. $P/env.sh >/dev/null
S=$(date +%s)
closeprefix/bin/compiler.V30 --config-dir $W --pattern-name $N --chip 800 --op-mode 6 \
    --use-onnx --keep_output_name --openmp-en 20 > $W/gen_$N.log 2>&1
echo "done in $(( $(date +%s) - S ))s: $W/output/$N/sdk/nvt_model.bin"
grep -E "nvt_model size|Total time" $W/gen_$N.log
