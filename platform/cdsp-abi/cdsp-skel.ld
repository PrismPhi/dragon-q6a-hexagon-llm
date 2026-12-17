/* SPDX-License-Identifier: Apache-2.0 */
/* Linker script for Hexagon v68 DSP shared libraries (FastRPC cDSP loader). */
PHDRS {
    code PT_LOAD FILEHDR PHDRS FLAGS(5);
    data PT_LOAD FLAGS(6);
    dyn PT_DYNAMIC FLAGS(6);
}

SECTIONS {
    . = SIZEOF_HEADERS;
    .dynsym : { *(.dynsym) } :code
    .dynstr : { *(.dynstr) } :code
    .hash : { *(.hash) } :code
    .rela.dyn : { *(.rela.dyn) } :code
    .rela.plt : { *(.rela.plt) } :code
    .init : { *(.init) } :code
    .plt : { *(.plt) } :code
    .text : ALIGN(32) { *(.text .text.*) } :code
    .fini : { *(.fini) } :code
    .rodata : ALIGN(128) { *(.rodata .rodata.*) } :code
    .eh_frame : ALIGN(32) { *(.eh_frame .eh_frame.*) } :code

    . = ALIGN(4096);
    .dynamic : { *(.dynamic) } :data :dyn
    .data.rel.ro : ALIGN(8) { *(.data.rel.ro .data.rel.ro.*) } :data
    .data : ALIGN(128) { *(.data .data.*) } :data
    .got : ALIGN(4) { *(.got) } :data
    .got.plt : ALIGN(8) { *(.got.plt) } :data
    .bss : ALIGN(128) { *(.bss .bss.*) *(COMMON) } :data

    /DISCARD/ : {
        *(.note*)
        *(.comment)
        *(.gnu.hash)
    }
}
