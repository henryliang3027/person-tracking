# Novaic NPU 轉換環境（NT98800 / NPU1.0）
# 用法：source ~/git_projects/nt98800_yolo/env.sh
NT_ROOT=$HOME/git_projects/nt98800_yolo
export NOVAIC_TOOLCHAIN=$NT_ROOT/release/release/ai_tool/novatek/novaic/toolchain
export NOVAIC_TUTORIAL=$NT_ROOT/release/release/ai_tool/novatek/novaic/test-tutorial/nvtai_tool
# compiler.V30 需要 libpython3.8 與 libprotobuf.so.17（Ubuntu 20.04 版），由專案內 deps 提供
export LD_LIBRARY_PATH=$NT_ROOT/deps/python3.8/lib:$NT_ROOT/deps/lib:$NOVAIC_TOOLCHAIN/closeprefix/bin${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
. $NT_ROOT/pvenv/bin/activate
cd $NOVAIC_TOOLCHAIN
echo "Novaic env ready: $(python --version), toolchain=$NOVAIC_TOOLCHAIN"
echo "  compiler : closeprefix/bin/compiler.V30 --config-dir <dir> --pattern-name <name> --chip 800 --use-onnx"
echo "  simulator: closeprefix/bin/simulator.V30 --config-dir <dir> --pattern-name <name> --chip 800"
