// PEANUTS: shader memory writes across game barriers taken inside a draw pass (DM_VK_BAR_WRITES; vka_draw.c vka_rp_game_barrier, bar_hazard). Plain C, no Vulkan: the
// host test (engine/host/tests/t_android_barw.c) runs the same code.
//
// A game barrier inside a pass ends it when a draw of the pass wrote memory, and a draw writing memory after one ends it too: on a tiler each end is a store and a load
// of every attachment. Most such writes are one kind: a pixel shader marks what it showed, storing a constant into a table (Tears of the Kingdom: 1, from 48 of the
// 66 writing pixel shaders of a frame). What the barrier orders there is nothing: no draw of the pass reads the table, and two stores of one constant leave the same
// memory in either order. Here the pass keeps the ranges its draws wrote, and ends only before a draw that
//   reads a range the pass wrote,
//   writes a range an earlier draw of the pass read (or may have read), or
//   writes a range the pass wrote, unless both store the same constant (vka_spv_const_stores proves it from the module).
// Whatever is not known (a failed walk, raw global memory, image stores, too many ranges) is `bad` or `rd_any`: the pass then ends as it did before
#pragma once
#include <stdint.h>
#include <string.h>

enum { VKBW_W = 16, VKBW_K = 16 };
typedef struct { uint64_t a, e; uint32_t val; uint8_t cst; } vkbw_rng;   // [a, e); cst: every store into it is of the constant val
// The ranges draws have written lately, over passes: only reads of these are noted (a pass has thousands of draws, and few ranges are ever written)
typedef struct { uint64_t a[VKBW_K], e[VKBW_K], lo, hi; int n, next; } vkbw_known;
// One pass: zeroed at its begin
typedef struct { vkbw_rng w[VKBW_W]; int nw; uint32_t rd; uint8_t bad, rd_any; } vkbw_pass;   // rd: the known ranges its draws read, a bit each

static inline uint64_t vkbw_end(uint64_t a, uint64_t n) { return n <= UINT64_MAX - a ? a + n : UINT64_MAX; }
static inline int vkbw_hit(uint64_t a, uint64_t e, uint64_t b, uint64_t f) { return a < f && b < e; }
static inline int vkbw_find(const vkbw_known *k, uint64_t a, uint64_t e) {
    for (int i = 0; i < k->n; i++) if (k->a[i] == a && k->e[i] == e) return i;
    return -1;
}
// A read of [a, e) by a draw of the pass
static inline void vkbw_note_read(vkbw_pass *p, const vkbw_known *k, uint64_t a, uint64_t e) {
    if (a >= e || !vkbw_hit(a, e, k->lo, k->hi)) return;
    for (int i = 0; i < k->n; i++) if (vkbw_hit(a, e, k->a[i], k->e[i])) p->rd |= 1u << i;
}
// A write of [a, e) by a draw of the pass. A range not seen before: earlier draws of this pass may have read it unnoticed, so it counts as read
static inline void vkbw_note_write(vkbw_pass *p, vkbw_known *k, uint64_t a, uint64_t e, int cst, uint32_t val) {
    if (a >= e) { p->bad = 1; return; }
    if (vkbw_find(k, a, e) < 0) {
        int i = k->n < VKBW_K ? k->n++ : k->next;
        k->next = (i + 1) % VKBW_K;
        k->a[i] = a; k->e[i] = e; p->rd |= 1u << i;
        k->lo = UINT64_MAX; k->hi = 0;
        for (int j = 0; j < k->n; j++) { if (k->a[j] < k->lo) k->lo = k->a[j]; if (k->e[j] > k->hi) k->hi = k->e[j]; }
    }
    for (int i = 0; i < p->nw; i++) if (p->w[i].a == a && p->w[i].e == e) {
        if (!cst || !p->w[i].cst || p->w[i].val != val) p->w[i].cst = 0;
        return;
    }
    if (p->nw == VKBW_W) { p->bad = 1; return; }
    p->w[p->nw++] = (vkbw_rng){a, e, val, (uint8_t)(cst != 0)};
}
// After a game barrier taken inside the pass: 1 = the pass ends before a draw that reads / writes [a, e)
static inline int vkbw_read_hazard(const vkbw_pass *p, uint64_t a, uint64_t e) {
    for (int i = 0; i < p->nw; i++) if (vkbw_hit(a, e, p->w[i].a, p->w[i].e)) return 1;
    return 0;
}
static inline int vkbw_write_hazard(const vkbw_pass *p, const vkbw_known *k, uint64_t a, uint64_t e, int cst, uint32_t val) {
    if (a >= e || p->bad || p->rd_any || vkbw_find(k, a, e) < 0) return 1;
    for (int i = 0; i < k->n; i++) if ((p->rd >> i & 1) && vkbw_hit(a, e, k->a[i], k->e[i])) return 1;
    for (int i = 0; i < p->nw; i++) if (vkbw_hit(a, e, p->w[i].a, p->w[i].e) && !(cst && p->w[i].cst && p->w[i].val == val)) return 1;
    return 0;
}
