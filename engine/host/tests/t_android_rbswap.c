// RGB5A1 read through A1R5G5B5 with red and blue exchanged (engine/gfx/vk_android/vka_rbswap.h; vka_tex_fmt.c fmt_of_slow, vka_tex_desc.c view_of, vka_exec.c clears):
// every texel, seen through every swizzle a texture can have, is what the format itself gives
#include <stdio.h>
#include "../../gfx/vk_android/vka_rbswap.h"

static int bad;
#define CK(c, ...) do { if (!(c)) { bad++; printf("FAIL: " __VA_ARGS__); printf("\n"); } } while (0)

typedef struct { int c[4]; } px;
static px a1b5g5r5(uint16_t v) { return (px){{v & 31, v >> 5 & 31, v >> 10 & 31, v >> 15 & 1}}; }   // NVN RGB5A1: red in the low bits
static px a1r5g5b5(uint16_t v) { return (px){{v >> 10 & 31, v >> 5 & 31, v & 31, v >> 15 & 1}}; }   // blue in the low bits
static uint16_t put_a1r5g5b5(px p) { return (uint16_t)(p.c[0] << 10 | p.c[1] << 5 | p.c[2] | p.c[3] << 15); }
static int pick(px p, int c, int pos) { return c == VKRB_IDENTITY ? p.c[pos] : c == VKRB_ZERO ? 0 : c == VKRB_ONE ? 99 : p.c[c - VKRB_R]; }

int main(void) {
    CK(!vkrb_fallback(1, 1) && !vkrb_fallback(1, 0), "a device with the format does not take the fallback");
    CK(vkrb_fallback(0, 1), "a device without it takes the fallback");
    CK(!vkrb_fallback(0, 0), "no fallback without the other format either");
    for (uint32_t v = 0; v < 65536; v++) {
        px want = a1b5g5r5((uint16_t)v), got = a1r5g5b5((uint16_t)v);
        for (int pos = 0; pos < 4; pos++) for (int c = VKRB_IDENTITY; c <= VKRB_A; c++)
            if (pick(got, vkrb_comp(c, pos), pos) != pick(want, c, pos)) { CK(0, "texel %#x position %d swizzle %d", v, pos, c); goto clears; }
    }
clears:   // a clear of the exchanged image: the colour's red and blue exchanged, and its mask with them, leave the bits the format itself would
    for (uint32_t m = 0; m < 16; m++) {
        px col = {{3, 9, 28, 1}}, sw = {{28, 9, 3, 1}}, old = a1r5g5b5(0x1234), was = a1b5g5r5(0x1234);
        for (int i = 0; i < 4; i++) { if (vkrb_mask(m) >> i & 1) old.c[i] = sw.c[i]; if (m >> i & 1) was.c[i] = col.c[i]; }
        px got = a1b5g5r5(put_a1r5g5b5(old));
        for (int i = 0; i < 4; i++) CK(got.c[i] == was.c[i], "clear mask %#x channel %d: %d, not %d", m, i, got.c[i], was.c[i]);
        CK(vkrb_mask(vkrb_mask(m)) == m, "mask %#x", m);
    }
    printf(bad ? "%d failures\n" : "ok\n", bad);
    return bad != 0;
}
