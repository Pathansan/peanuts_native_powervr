// PEANUTS: shader memory writes across game barriers taken inside a pass (vka_barw.h; DM_VK_BAR_WRITES), and the proof that a shader only stores one constant
// (vka_spvpatch.c vka_spv_const_stores). DM_VK_SPV_FILE=<.spv> DM_VK_SPV_BINDING=<n>: prints that module's answer instead
#include "../../gfx/vk_android/vka_barw.h"
#include "../../gfx/vk_android/vka_spvpatch.h"
#include <stdio.h>
#include <stdlib.h>
static int fails;
#define CHECK(c, m) do { if (!(c)) { printf("FAIL %s:%d %s\n", __FILE__, __LINE__, m); fails++; } } while (0)
#define OP(n, o) ((uint32_t)(n) << 16 | (o))
// %7 the buffer (set 0, binding 260), stores %10 (1) through %12; extra: instructions after it
static int scan(const uint32_t *extra, size_t nx, uint32_t stored, uint32_t set, uint32_t *v) {
    uint32_t m[256] = {0x07230203, 0x10300, 0, 40, 0, OP(5, 5), 7, 0x735f7066, 0x30, 0 /* name */, OP(4, 71), 7, 34, set, OP(4, 71), 7, 33, 260,
        OP(4, 21), 2, 32, 0, OP(4, 43), 2, 10, 1, OP(4, 43), 2, 11, 5, OP(4, 59), 4, 7, 2,
        OP(5, 54), 1, 20, 0, 3, OP(2, 248), 21, OP(6, 65), 5, 12, 7, 10, 11, OP(3, 62), 12, stored};
    size_t n = 50;
    // (the words above: count them once)
    n = 5 + 5 + 4 + 4 + 4 + 4 + 4 + 4 + 5 + 2 + 6 + 3;
    for (size_t i = 0; i < nx; i++) m[n++] = extra[i];
    m[n++] = OP(1, 253); m[n++] = OP(1, 56);
    return vka_spv_const_stores(m, n, 260, v);
}
int main(void) {
    const char *f = getenv("DM_VK_SPV_FILE"), *b = getenv("DM_VK_SPV_BINDING");
    if (f && b) { FILE *h = fopen(f, "rb"); if (!h) return 1; static uint32_t w[1 << 20]; size_t n = fread(w, 4, 1 << 20, h); fclose(h); uint32_t v = 0; int r = vka_spv_const_stores(w, n, (uint32_t)atoi(b), &v); printf("%d %u\n", r, v); return 0; }
    uint32_t v = 99;
    CHECK(scan(NULL, 0, 10, 0, &v) == 1 && v == 1, "one constant store");
    CHECK(!scan(NULL, 0, 13, 0, &v), "a stored value that is no constant");
    CHECK(!scan(NULL, 0, 10, 1, &v), "another set's buffer");
    { uint32_t x[] = {OP(3, 62), 12, 10}; CHECK(scan(x, 3, 10, 0, &v) == 1, "the same constant twice"); }
    { uint32_t x[] = {OP(3, 62), 12, 11}; CHECK(!scan(x, 3, 10, 0, &v), "two constants"); }
    { uint32_t x[] = {OP(4, 61), 2, 22, 12}; CHECK(!scan(x, 4, 10, 0, &v), "a load through the pointer"); }
    { uint32_t x[] = {OP(7, 234), 2, 22, 12, 10, 11, 10}; CHECK(!scan(x, 7, 10, 0, &v), "an atomic"); }
    { uint32_t x[] = {OP(4, 83), 5, 22, 12}; CHECK(!scan(x, 4, 10, 0, &v), "the pointer copied"); }
    { uint32_t x[] = {OP(4, 83), 5, 22, 7}; CHECK(!scan(x, 4, 10, 0, &v), "the variable copied"); }
    { uint32_t x[] = {OP(4, 62), 12, 10, 1}; CHECK(!scan(x, 4, 10, 0, &v), "a volatile store"); }
    { uint32_t x[] = {OP(5, 65), 5, 23, 12, 11, OP(3, 62), 23, 10}; CHECK(scan(x, 8, 10, 0, &v) == 1, "a chain from a chain"); }

    vkbw_known k = {0}; vkbw_pass p = {0};
    // A new range: its earlier reads are not known, so the first write after a barrier ends the pass; the next pass is free to keep it
    CHECK(vkbw_write_hazard(&p, &k, 100, 200, 1, 1), "unknown range");
    vkbw_note_write(&p, &k, 100, 200, 1, 1);
    CHECK(vkbw_write_hazard(&p, &k, 100, 200, 1, 1), "the pass that found the range");
    p = (vkbw_pass){0};
    vkbw_note_write(&p, &k, 100, 200, 1, 1);
    CHECK(!vkbw_write_hazard(&p, &k, 100, 200, 1, 1), "the same mark again");
    CHECK(vkbw_write_hazard(&p, &k, 100, 200, 1, 2), "another constant");
    CHECK(vkbw_write_hazard(&p, &k, 100, 200, 0, 0), "any value over a mark");
    CHECK(vkbw_read_hazard(&p, 199, 300) && vkbw_read_hazard(&p, 0, 101) && vkbw_read_hazard(&p, 120, 130), "read of a write");
    CHECK(!vkbw_read_hazard(&p, 200, 300) && !vkbw_read_hazard(&p, 0, 100), "reads beside it");
    vkbw_note_write(&p, &k, 100, 200, 0, 0);
    CHECK(vkbw_write_hazard(&p, &k, 100, 200, 1, 1), "a mark over any value");
    // Write after read
    p = (vkbw_pass){0};
    CHECK(!vkbw_write_hazard(&p, &k, 100, 200, 0, 0), "first write of a known range");
    vkbw_note_read(&p, &k, 0, 50); CHECK(!vkbw_write_hazard(&p, &k, 100, 200, 1, 1), "read elsewhere");
    vkbw_note_read(&p, &k, 150, 151); CHECK(vkbw_write_hazard(&p, &k, 100, 200, 1, 1), "write over a read");
    p = (vkbw_pass){.rd_any = 1}; CHECK(vkbw_write_hazard(&p, &k, 100, 200, 1, 1), "unknown reads");
    p = (vkbw_pass){.bad = 1}; CHECK(vkbw_write_hazard(&p, &k, 100, 200, 1, 1), "unknown writes");
    // Overlapping but different ranges of one table
    p = (vkbw_pass){0}; vkbw_note_write(&p, &k, 150, 250, 1, 1); p = (vkbw_pass){0};
    vkbw_note_write(&p, &k, 100, 200, 1, 1); CHECK(!vkbw_write_hazard(&p, &k, 150, 250, 1, 1), "overlapping marks");
    vkbw_note_read(&p, &k, 220, 230); CHECK(vkbw_write_hazard(&p, &k, 100, 200, 1, 1) && vkbw_write_hazard(&p, &k, 150, 250, 1, 1), "reads are noted by whole range: a write that touches it ends the pass");
    // More ranges than the table holds: one put out of it is unknown again, and one put in counts as read
    for (uint64_t i = 0; i < 40; i++) { p = (vkbw_pass){0}; vkbw_note_write(&p, &k, 1000 + i * 10, 1005 + i * 10, 1, 1); CHECK(p.rd, "a new range counts as read"); }
    p = (vkbw_pass){0}; CHECK(vkbw_write_hazard(&p, &k, 100, 200, 1, 1), "evicted");
    CHECK(!vkbw_write_hazard(&p, &k, 1390, 1395, 1, 1), "recent");
    for (uint64_t i = 0; i < 17; i++) vkbw_note_write(&p, &k, i * 10, i * 10 + 5, 1, 1);
    CHECK(p.bad, "too many ranges in a pass");
    p = (vkbw_pass){0}; vkbw_note_write(&p, &k, 5, 5, 1, 1); CHECK(p.bad, "an empty range");
    CHECK(vkbw_end(UINT64_MAX - 1, 10) == UINT64_MAX, "end past the address space");
    printf(fails ? "t_android_barw: %d FAILED\n" : "t_android_barw: ok\n", fails);
    return fails != 0;
}
