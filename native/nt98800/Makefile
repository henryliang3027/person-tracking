# Build natively on the NT98800 board (gcc). Headers come from the SDK (ns02502_linux_sdk):
#   code/npu1/include, code/hdal/include, code/vos/include  -> copied to ./inc
INC = -Iinc/npu1 -Iinc/hdal -Iinc/vos
CFLAGS = -O2 -Wall -Wno-unused-result -Wno-misleading-indentation -D__LINUX $(INC)
# libvos.a (SDK code/vos/output) provides vos_mem_mmap etc.; not shipped as a .so on the board
LDLIBS = -L/usr/lib -lnpu_runtime -lnpu_eng_cpu -lnpu_mem -lprebuilt_ai -Wl,--whole-archive lib/libvos.a -Wl,--no-whole-archive -lstdc++ -lpthread -lm

yolo26_npu: yolo26_npu.c
	$(CC) $(CFLAGS) -o $@ $< $(LDLIBS)

clean:
	rm -f yolo26_npu
