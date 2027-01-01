// The text a stopped game left behind, for the crash report (crash.c): what the registers point at, what the first words there point at, and the longest texts on the game's own stack.
// An engine that stops itself has its message there (Unreal's LowLevelFatalError in UTF-16, Unity's exception), and the report's words show 8 characters of it at most, as numbers.
// It runs in the signal handler: static buffers, every read through a call that fails instead of faulting, page by page, and all lengths and counts capped.
// Players post these logs. So only memory of the game is looked at, never the host's heap (its paths, accounts and addresses), and a text is left out when it, or what it is a part of, looks
// private: ct_private and ct_name below. What stays possible is a name inside a longer sentence, and a longer text the player typed.
// In a file of its own so that a test compiles it (tests/test_crash_text.py)
#pragma once
#include <stdint.h>
#include <stdio.h>
#include <string.h>

typedef struct {
    int (*read)(uint64_t at, void *to, size_t n);   // copies n bytes, 0 = done; fails instead of faulting (plat_mem_read)
    int (*code)(uint64_t at);                       // the address lies in one of the game's modules
    int (*block)(uint64_t at);                      // the address lies in the guest address block: the game's heaps and the stacks it gave its threads
} crash_text_mem;

enum { CT_BACK = 1024, CT_STACK = 16384, CT_LINE = 200, CT_REG_LINES = 6, CT_STACK_LINES = 4 };
static struct {
    uint8_t buf[CT_BACK + CT_STACK + CT_BACK], *p; uint64_t at; size_t n;   // the memory looked at: p[0..n) lies at `at`
    char around[3 * CT_BACK + 1];                                           // a text and what it is a part of, in lower case
    char line[CT_REG_LINES + CT_STACK_LINES][CT_LINE + 4]; int lines;       // the texts printed so far
} ct;
typedef struct { size_t s, e; int step; } ct_run;                           // a text: p[s..e), 1 (ASCII) or 2 (UTF-16) bytes for a character

// Copies the memory around a: up to `back` bytes in front of it and `len` from it on, as far as it can be read without a gap
static int ct_load(const crash_text_mem *m, uint64_t a, size_t back, size_t len) {
    uint64_t lo = a, hi = a, first = a - back, last = a + len;
    while (hi < last) { uint64_t e = (hi | 4095) + 1; if (e > last) e = last; if (m->read(hi, ct.buf + back + (hi - a), (size_t)(e - hi))) break; hi = e; }
    if (hi == a) return 0;
    while (lo > first) { uint64_t s = (lo - 1) & ~4095ull; if (s < first) s = first; if (m->read(s, ct.buf + (s - first), (size_t)(lo - s))) break; lo = s; }
    ct.p = ct.buf + (lo - first); ct.at = lo; ct.n = (size_t)(hi - lo);
    return 1;
}
// The character at p[i]: 0 = no text, 1 = not ASCII (part of a text, never printed), line breaks and tabs as spaces. An i before p[0] has wrapped round and is no text either
static int ct_char(size_t i, int step) {
    if (i >= ct.n || ct.n - i < (size_t)step) return 0;
    unsigned c = step == 2 ? ct.p[i] | (unsigned)ct.p[i + 1] << 8 : ct.p[i];
    if (c == '\n' || c == '\r' || c == '\t') return ' ';
    return c < 32 || c == 127 || c >= 0xFFFE ? 0 : c < 127 ? (int)c : 1;
}
static int ct_letter(int c) { return (c | 32) >= 'a' && (c | 32) <= 'z'; }
static int ct_digit(int c) { return c >= '0' && c <= '9'; }
// The next ASCII text that holds p[*i] or begins before p[to]
static int ct_next(size_t *i, size_t to, int step, ct_run *r) {
    size_t k = *i;
    while (k < to && ct_char(k, step) < 32) k += (size_t)step;
    if (k >= to) return 0;
    *r = (ct_run){k, k, step};
    while (ct_char(r->s - (size_t)step, step) >= 32) r->s -= (size_t)step;
    while (ct_char(r->e, step) >= 32) r->e += (size_t)step;
    *i = r->e;
    return 1;
}
// Folders and files of the player (also a path whose beginning was overwritten), an e-mail or IPv4 address, a password, a key or a token, a field that names a user, and the host's own log lines
static int ct_private(const char *s) {
    static const char *const no[] = {"/storage/", "/sdcard", "emulated/", "ted/0/", "/mnt/media_rw", "/mnt/user", "/data/user", "/data/data/", "/data/media", "/data/app", "/android/data",
        "/android/obb", "/download", "content:/", "%2f", "%3a", ".nsp", ".xci", ".nsz", ".xcz", ".nup", "passw", "_token", "?token", "&token", "bearer ", "nickname", "nick name", "username", "user name",
        "playername", "player name", "[dm] ", "[red] ", "[nxlaunch] "};
    for (size_t i = 0; i < sizeof no / sizeof *no; i++) if (strstr(s, no[i])) return 1;
    int word = 0, digits = 0, num = 0, parts = 0;   // the letters and digits in a row and how many are digits; the digits in a row and the numbers joined by dots
    for (size_t i = 0; s[i]; i++) {
        int c = s[i], alnum = ct_letter(c) || ct_digit(c);
        if (c == '@' && i && (ct_letter(s[i - 1]) || ct_digit(s[i - 1]) || strchr("._%+-", s[i - 1])) && (ct_letter(s[i + 1]) || ct_digit(s[i + 1]))) return 1;
        word = alnum ? word + 1 : 0; digits = alnum ? digits + ct_digit(c) : 0;
        if (word >= 32 && digits && digits < word) return 1;
        if (ct_digit(c)) { if (!num++) parts++; if (num > 3) parts = 0;
            if (parts == 4 && !ct_digit(s[i + 1]) && !(s[i + 1] == '.' && ct_digit(s[i + 2])) && !(num == 1 && c == '0')) return 1; }   // 4.0.0.0 is a version
        else { if (c != '.' || !num) parts = 0; num = 0; }
    }
    return 0;
}
// A short text without any sign that code, a path or a message has and a typed name has not: it could be the name of the player, of a save or of a pet
static int ct_name(const char *s, size_t n) {
    int space = 0;
    for (size_t i = 0; i < n; i++) { if (strchr("/\\:()[]{}<>=\"%#;|", s[i])) return 0; space |= s[i] == ' '; }
    return n < (space ? 24 : 16);
}
// Whether a text may be printed: long enough, a third of it letters, with four of them in a row (numbers, hashes and pointers have none), and neither private nor a name
static int ct_wanted(const ct_run *r, size_t least) {
    size_t n = (r->e - r->s) / (size_t)r->step, letters = 0, row = 0, best = 0, step = (size_t)r->step;
    if (n < least) return 0;
    for (size_t i = r->s; i < r->e; i += step) { if (ct_letter(ct_char(i, r->step))) { letters++; if (++row > best) best = row; } else row = 0; }
    if (best < 4 || letters * 3 < n) return 0;
    size_t b = r->s, k = 0, own;   // what the text is a part of: it goes on across characters that are not ASCII, so a path with a folder in another script is seen whole
    while (r->s - b < CT_BACK * step && ct_char(b - step, r->step)) b -= step;
    for (int c; k < sizeof ct.around - 1 && (c = ct_char(b + k * step, r->step)); k++) ct.around[k] = (char)(c >= 'A' && c <= 'Z' ? c | 32 : c);
    ct.around[k] = 0; own = (r->s - b) / step;
    return !ct_private(ct.around) && !ct_name(ct.around, k) && !ct_name(ct.around + own, n < k - own ? n : k - own);
}
// Prints a text as one line, from its beginning or, when that is far in front, from the address that led to it. A text already printed is not printed again
static void ct_print(FILE *f, const char *from, uint64_t a, const ct_run *r) {
    size_t s = r->s, step = (size_t)r->step, n = 0; char *t = ct.line[ct.lines];
    if (ct.at + s < a && (r->e - s) / step > CT_LINE) { s = (size_t)(a - ct.at); s += (s - r->s) % step; }   // an address inside a UTF-16 character: from the next one on
    for (; s < r->e && ct_char(s, r->step) == ' '; s += step) {}
    uint64_t at = ct.at + s;
    for (; s < r->e && n < CT_LINE; s += step) { int c = ct_char(s, r->step); if (c != ' ' || t[n - 1] != ' ') t[n++] = (char)c; }
    if (n && t[n - 1] == ' ') n--;
    t[n] = 0;
    for (int i = 0; i < ct.lines; i++) if (strstr(ct.line[i], t)) return;
    ct.lines++;
    char off[24] = ""; if (at != a) snprintf(off, sizeof off, "%c%#llx", at < a ? '-' : '+', (unsigned long long)(at < a ? a - at : at - a));
    fprintf(f, "[dm] crash text: %s%s: %s%s\n", from, off, t, s < r->e ? "..." : "");
}
// The texts that hold the address a or begin in the `span` bytes from it on
static void ct_at(FILE *f, const crash_text_mem *m, const char *from, uint64_t a, size_t span) {
    if (ct.lines >= CT_REG_LINES || !ct_load(m, a, CT_BACK, span + 2 * CT_BACK)) return;
    for (int step = 1; step <= 2; step++) {
        size_t i = (size_t)(a - ct.at) + (step == 2 ? a & 1 : 0), to = (size_t)(a - ct.at) + span; ct_run r;
        while (ct.lines < CT_REG_LINES && ct_next(&i, to, step, &r)) if (ct_wanted(&r, 8)) ct_print(f, from, a, &r);
    }
}
// The part of the stack that belongs to the game: from its innermost frame (above the host's, when the game called the host) to its outermost one, by the frame records. Without records, 16 KiB
// from sp on when the stack lies in the guest block; none on the main thread's stack, which the host made
static void ct_stack(const crash_text_mem *m, uint64_t pc, uint64_t fp, uint64_t sp, uint64_t *lo, uint64_t *hi) {
    *lo = m->code(pc) ? sp : 0; *hi = 0;
    for (int i = 0; i < 64 && fp && !(fp & 7); i++) {
        uint64_t w[2];
        if (m->read(fp, w, sizeof w)) break;
        if (m->code(w[1])) { if (!*lo) *lo = fp + 16; *hi = w[0]; }
        else if (*hi) break;
        if (w[0] == fp) break;
        fp = w[0];
    }
    if (!*lo) *lo = sp;
    if (*hi <= *lo || *hi - *lo > 1 << 20) *hi = m->block(*lo) ? *lo + CT_STACK : *lo;
}
static inline void crash_text_print(FILE *f, const crash_text_mem *m, const uint64_t x[29], uint64_t pc, uint64_t fp, uint64_t sp) {
    uint64_t lo, hi, w; char from[32];
#define CT_GAME(a) ((a) >= 0x100000000ull && (a) < 1ull << 48 && (m->block(a) || m->code(a) || ((a) >= lo && (a) < hi)))
    ct.lines = 0;
    ct_stack(m, pc, fp, sp, &lo, &hi);
    for (int i = 0; i < 29; i++) if (CT_GAME(x[i])) { snprintf(from, sizeof from, "x%d", i); ct_at(f, m, from, x[i], 64); }
    // One pointer further, for the six words the report prints: a string object, or a name in a table's entry. 24 bytes from there on: a C# string has its length and class in front
    for (int i = 0; i < 29; i++) {
        if (!CT_GAME(x[i]) || (x[i] & 7)) continue;
        for (unsigned k = 0; k < 48 && !m->read(x[i] + k, &w, sizeof w); k += 8) if (CT_GAME(w)) { snprintf(from, sizeof from, "[x%d+%#x]", i, k); ct_at(f, m, from, w, 24); }
    }
#undef CT_GAME
    if (hi - lo > CT_STACK) hi = lo + CT_STACK;
    if (hi == lo || !ct_load(m, lo, CT_BACK, (size_t)(hi - lo) + CT_BACK)) return;
    ct_run best[CT_STACK_LINES], r; int n = 0;   // the longest texts, in the order they lie on the stack
    for (int step = 1; step <= 2; step++) for (size_t i = (size_t)(lo - ct.at), to = i + (size_t)(hi - lo); ct_next(&i, to, step, &r);) {
        if (!ct_wanted(&r, 16)) continue;
        int k = n;
        if (n == CT_STACK_LINES) { k = 0; for (int j = 1; j < n; j++) if ((best[j].e - best[j].s) / (size_t)best[j].step < (best[k].e - best[k].s) / (size_t)best[k].step) k = j;
            if ((r.e - r.s) / (size_t)r.step <= (best[k].e - best[k].s) / (size_t)best[k].step) continue;
            for (n--; k < n; k++) best[k] = best[k + 1]; }
        for (k = n++; k && best[k - 1].s > r.s; k--) best[k] = best[k - 1];
        best[k] = r;
    }
    int host = lo - sp > 1 << 20;   // sp is on a stack of the host's (hle_bigstack.c): the game's own is counted from the frame that called
    for (int k = 0; k < n; k++) ct_print(f, host ? "stack" : "sp", host ? lo : sp, &best[k]);
}
