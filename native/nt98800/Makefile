# Build natively on the NT98800 board (gcc):  make            -> libnvtnpu.so (used by person_pipeline)
#                                            make yolo26_npu -> standalone NPU + HDMI demo (yolo26_hdmi.sh)
# The Novatek SDK headers and libvos.a are not in this repo. NVT_SDK must contain
#   inc/npu1  inc/hdal  inc/vos   (from the SDK: code/npu1/include, code/hdal/include, code/vos/include)
#   lib/libvos.a                  (SDK code/vos/output; not shipped as a .so on the board)
NVT_SDK ?= /root/yolo_npu_app
INC = -I$(NVT_SDK)/inc/npu1 -I$(NVT_SDK)/inc/hdal -I$(NVT_SDK)/inc/vos
CFLAGS = -O2 -Wall -Wno-unused-result -Wno-misleading-indentation -D__LINUX $(INC)
LDLIBS = -L/usr/lib -lnpu_runtime -lnpu_eng_cpu -lnpu_mem -lprebuilt_ai \
         -Wl,--whole-archive $(NVT_SDK)/lib/libvos.a -Wl,--no-whole-archive -lstdc++ -lpthread -lm

all: libnvtnpu.so

libnvtnpu.so: nvt_npu_lib.c
	$(CC) $(CFLAGS) -fPIC -shared -o $@ $< $(LDLIBS)

yolo26_npu: yolo26_npu.c
	$(CC) $(CFLAGS) -o $@ $< $(LDLIBS)

clean:
	rm -f libnvtnpu.so yolo26_npu

.PHONY: all clean
