# libcmol with no operating system: 64-bit RISC-V, on QEMU's "virt" board.
#
#   make run MODEL=../../models/SmolLM2-135M-Instruct-Q4_K_M.gguf
#
# Needs riscv64-elf-gcc (or CROSS=riscv64-unknown-elf-), picolibc and
# qemu-system-riscv64.  QEMU puts the model in memory; on a board, that is up
# to your boot loader or flash driver.

CROSS   ?= riscv64-elf-
MODEL   ?= ../../models/SmolLM2-135M-Instruct-Q4_K_M.gguf
BUILD   ?= ../../build/baremetal
MODEL_ADDR = 0x88000000
SIZE_ADDR  = 0x87fffff8

CMOL_PLATFORM := none
include ../../cmol.mk

ARCH   = -march=rv64gc -mabi=lp64d -mcmodel=medany
# Integer printf is all we need, and the float one drags in libgcc code that
# can't be linked this high in memory.
CFLAGS = -std=c99 -Wall -Wextra -O3 $(ARCH) --specs=picolibc.specs \
         -DPICOLIBC_INTEGER_PRINTF_SCANF -Wl,--no-warn-rwx-segments $(CMOL_CFLAGS)

$(BUILD)/hello.elf: main.c start.S link.ld $(CMOL_DEPS)
	@mkdir -p $(BUILD)
	$(CROSS)gcc $(CFLAGS) -nostartfiles -T link.ld start.S main.c $(CMOL_SRCS) -o $@ $(CMOL_LIBS)

run: $(BUILD)/hello.elf
	qemu-system-riscv64 -M virt -m 256M -nographic -bios none -kernel $< \
	  -device loader,file=$(MODEL),addr=$(MODEL_ADDR),force-raw=on \
	  -device loader,addr=$(SIZE_ADDR),data=$$(wc -c < $(MODEL) | tr -d ' '),data-len=8

.PHONY: run
