// The word a thread stopped on with SIGILL or SIGTRAP: what the crash report (crash.c) says about it. Its encoding decides, never a title. A trap the compiler put there and a word that
// is no instruction stop the code on every CPU, so neither is an instruction this phone lacks. In a file of its own so that a test compiles it (tests/test_crash_instruction.py)
#pragma once
#include <stdint.h>
#include <stdio.h>
// w = the word at pc, before = the one in front of it, back = pc is the return address in x30. The answer's first word is the fault= of errors.tsv's crash facts; NULL = some other instruction
static inline const char *crash_insn_says(uint32_t w, uint32_t before, int back) {
    // 0xe7ffdefe: the trap word in games' code (Super Mario Galaxy, Monster Hunter Rise), unallocated in A64. BRK #imm: other compilers' trap, but #0x18 is the rewriter's own (patch_nso.py site_br_tab)
    if (w == 0xE7FFDEFEu || ((w & 0xFFE0001Fu) == 0xD4200000u && w != 0xD4200300u)) return "trap: the code stops itself here";
    if (w > 0xFFFFu) return NULL;
    // UDF #0..#0xffff is what cleared memory, the fill between functions and small numbers in data hold. Right behind a call (BL, BLR) that came back, it is where the compiler let the
    // code end, because that call never returns
    int call = before >> 26 == 0x25 || (before & 0xFFFFFC1Fu) == 0xD63F0000u;
    return back && call ? "trap: the code ends with the call before it, which should not have returned" : "nocode: a zero or a data word, no instruction";
}
static inline void crash_insn_print(FILE *f, uint32_t w, uint32_t before, int back) {
    const char *says = crash_insn_says(w, before, back);
    fprintf(f, "[dm] crash instruction: 0x%08x%s%s%s\n", w, says ? " (" : "", says ? says : "", says ? ")" : "");
}
