// PEANUTS begin: the game's command memory kept in host memory the CPU caches (DM_VK_CMD_SHADOW)
// The records of a command buffer are written into the command memory the game adds, and the replay walks them there. On a phone whose driver has no memory type that is both
// coherent and CPU cached (PowerVR DXT: types 0x7 and 0xb), a pool the GPU uses is mapped uncached, and the game's command memory lies in such pools: every load of a record's
// field waited on memory, 8 to 9 ns even for neighbouring words, against 0.5 to 1 ns cached (Pixel 10 Pro XL). In Tears of the Kingdom a fifth of the replay thread's time was the
// load of the records' headers alone. The GPU never reads records, so they need not be there: a record whose place is guest address a is written at a + delta, in one anonymous
// mapping as large as the guest block (address space only, pages come as they are written). Every rule on the memory stays as it was, since the two addresses stand for each
// other: what the game records over is recorded over here, slots keep their sizes, a list lives as long as its bytes.
// One word is still the game's to write: the handle of a single texture bind (nvn_obj.h p_bind_tex1), which Luigi's Mansion 3 patches in its own command memory. A bind
// recorded where the game has just asked GetCommandMemoryUsed (how it learns the place) has its handle written to the guest address as well, and read from there.
// Ranges beyond NVN_CMDSHADOW_CAP of distinct command memory stay in the guest's memory, so the copy cannot grow without bound.
#pragma once
#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <pthread.h>
#include <stdatomic.h>
#include <sys/mman.h>
#ifndef MAP_NORESERVE
#define MAP_NORESERVE 0
#endif
#define NVN_CMDSHADOW_CAP (384ull << 20)
#define NVN_CMDSHADOW_BLK 16   // blocks of 64 KiB are counted
typedef struct { uintptr_t lo, hi; _Atomic uintptr_t at; uint64_t *used; uint64_t blocks; int failed; pthread_mutex_t mu; } nvn_cmdshadow;   // [lo, hi): the guest range; at: the mapping (0: none)
static inline int nvn_cmdshadow_in(const nvn_cmdshadow *s, const void *p) {   // p is in the copy
    uintptr_t at = atomic_load_explicit(&s->at, memory_order_acquire); return at && (uintptr_t)p - at < s->hi - s->lo;
}
// The guest address a place in the copy stands for (any other address: itself)
static inline uint8_t *nvn_cmdshadow_guest(const nvn_cmdshadow *s, const void *p) {
    uintptr_t at = atomic_load_explicit(&s->at, memory_order_acquire);
    return (uint8_t *)(at && (uintptr_t)p - at < s->hi - s->lo ? (uintptr_t)p - at + s->lo : (uintptr_t)p);
}
static inline int nvn_cmdshadow_make(nvn_cmdshadow *s) {   // under mu
    if (atomic_load_explicit(&s->at, memory_order_relaxed)) return 1;
    if (s->failed || s->hi <= s->lo) return 0;
    size_t n = s->hi - s->lo; uint64_t *u = calloc((n >> NVN_CMDSHADOW_BLK >> 6) + 2, 8);
    void *m = u ? mmap(NULL, n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0) : MAP_FAILED;
    if (m == MAP_FAILED) { free(u); s->failed = 1; return 0; }
    s->used = u; atomic_store_explicit(&s->at, (uintptr_t)m, memory_order_release); return 1;
}
// Where the records of command memory [p, p + n) are written: in the copy, or p itself (outside the guest block, no mapping, or over the cap)
static inline uint8_t *nvn_cmdshadow_place(nvn_cmdshadow *s, uint8_t *p, size_t n) {
    uintptr_t a = (uintptr_t)p;
    if (!n || a < s->lo || a >= s->hi || n > s->hi - a) return p;
    pthread_mutex_lock(&s->mu);
    int ok = nvn_cmdshadow_make(s);
    if (ok) {
        uint64_t b0 = (a - s->lo) >> NVN_CMDSHADOW_BLK, b1 = (a - s->lo + n - 1) >> NVN_CMDSHADOW_BLK, fresh = 0;
        for (uint64_t b = b0; b <= b1; b++) fresh += !(s->used[b >> 6] >> (b & 63) & 1);
        ok = !fresh || (s->blocks + fresh) << NVN_CMDSHADOW_BLK <= NVN_CMDSHADOW_CAP;
        if (ok && fresh) { for (uint64_t b = b0; b <= b1; b++) s->used[b >> 6] |= 1ull << (b & 63); s->blocks += fresh; }
    }
    pthread_mutex_unlock(&s->mu);
    return ok ? (uint8_t *)(a - s->lo + atomic_load_explicit(&s->at, memory_order_relaxed)) : p;
}
// PEANUTS end
