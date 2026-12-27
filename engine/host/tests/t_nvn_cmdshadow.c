// PEANUTS begin: command memory kept in cached host memory (engine/gfx/nvn/nvn_cmdshadow.h; nvn_cmdmem.c cmd_place)
#include <stdio.h>
#include "../../gfx/nvn/nvn_cmdshadow.h"
#include <string.h>
static int fails;
#define CHECK(c, ...) do { if (!(c)) { fails++; printf("FAIL %s:%d: ", __FILE__, __LINE__); printf(__VA_ARGS__); printf("\n"); } } while (0)
int main(void) {
    enum { MB = 1 << 20 }; size_t n = 1024ull * MB;
    uint8_t *g = mmap(NULL, n, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);   // the guest block: never touched here
    nvn_cmdshadow s = {.lo = (uintptr_t)g, .hi = (uintptr_t)g + n, .mu = PTHREAD_MUTEX_INITIALIZER};
    CHECK(nvn_cmdshadow_guest(&s, g + 8) == g + 8 && !nvn_cmdshadow_in(&s, g + 8), "before the first grant an address is itself");
    uint8_t *a = nvn_cmdshadow_place(&s, g + 512, 512), *b = nvn_cmdshadow_place(&s, g + 1024, 512);
    CHECK(a != g + 512 && b == a + 512, "neighbouring slots stay neighbours");
    memset(a, 1, 512); memset(b, 2, 512); CHECK(a[511] == 1 && b[0] == 2, "written");
    CHECK(nvn_cmdshadow_guest(&s, a + 16) == g + 528 && nvn_cmdshadow_in(&s, a), "back to the guest address");
    CHECK(nvn_cmdshadow_place(&s, g + 512, 512) == a && s.blocks == 1, "granted again: the same bytes, counted once");
    int host; CHECK(nvn_cmdshadow_guest(&s, &host) == (uint8_t *)&host, "a host segment's address is itself");
    uint8_t *out = (uint8_t *)&host; CHECK(nvn_cmdshadow_place(&s, out, 4) == out, "outside the guest block: left there");
    CHECK(nvn_cmdshadow_place(&s, g + n - 64, 128) == g + n - 64, "across the block's end: left there");
    CHECK(nvn_cmdshadow_place(&s, g + n - 64, 64) != g + n - 64, "the block's last bytes");
    CHECK(nvn_cmdshadow_place(&s, g + 64 * MB, 383 * (size_t)MB) != g + 64 * MB, "under the cap");
    CHECK(nvn_cmdshadow_place(&s, g + 600 * MB, 16 * MB) == g + 600 * MB, "over the cap: the game's own memory");
    CHECK(nvn_cmdshadow_place(&s, g + 512, 512) == a, "what is in the copy stays there at the cap");
    nvn_cmdshadow e = {.mu = PTHREAD_MUTEX_INITIALIZER}; CHECK(nvn_cmdshadow_place(&e, g, 64) == g, "no guest block known");
    printf(fails ? "t_nvn_cmdshadow: %d failed\n" : "t_nvn_cmdshadow: ok\n", fails); return fails != 0;
}
// PEANUTS end
