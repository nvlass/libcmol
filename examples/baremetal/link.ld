OUTPUT_ARCH(riscv)
ENTRY(_start)
MEMORY { RAM (rwx) : ORIGIN = 0x80000000, LENGTH = 128M - 4K }
SECTIONS {
    .text   : { *(.text.start) *(.text .text.*) } > RAM
    .rodata : { *(.rodata .rodata.* .srodata .srodata.*) } > RAM
    .data   : { *(.data .data.*) __global_pointer$ = . + 0x800; *(.sdata .sdata.*) } > RAM
    .tdata  : { __tls_start = .; *(.tdata .tdata.*) *(.tbss .tbss.*) } > RAM
    .bss (NOLOAD) : { . = ALIGN(8); __bss_start = .; *(.sbss .sbss.* .bss .bss.* COMMON) . = ALIGN(8); __bss_end = .; } > RAM
    . = ALIGN(16);
    __stack_low = .;
    . += 256K;
    __stack_top = .;
    __heap_start = .;
    __heap_end = ORIGIN(RAM) + LENGTH(RAM);
}
