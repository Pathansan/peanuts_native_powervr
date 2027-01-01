"""A shader that only a prewarm list names is not a skipped draw (peanuts-docs/reference/rendering.md, "Red lines at the start name shaders that no draw uses"): the
Vulkan replay's lookup for the lists (engine/gfx/vk_android/vka_shader.c vka_shader_by_key) drops a key the shader library lacks without a line. What a draw misses, and
a shader of the library that is refused, are named as before.

The replay's own code of the two lookups runs here, cut out of vka_shader.c, with a small library in place of the file and of the driver."""
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
VK = ROOT / 'engine/gfx/vk_android'

HOST = r'''
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#define VRED(...) (printf("[RED] " __VA_ARGS__), printf("\n"))
#define VLOG(...) ((void)0)
#define VKA_NSTAGE 8
#define VKA_GS_CLAIM_BINDING 0
#define VK_NULL_HANDLE 0
#define VK_DESCRIPTOR_TYPE_STORAGE_IMAGE 3
enum { VK_DRIVER_ID_QUALCOMM_PROPRIETARY = 8 };
enum { DMSH_VK_STAGE_VS, DMSH_VK_STAGE_TCS, DMSH_VK_STAGE_TES, DMSH_VK_STAGE_GS, DMSH_VK_STAGE_FS, DMSH_VK_STAGE_CS, DMSH_VK_STAGE_TS, DMSH_VK_STAGE_MS, DMSH_VK_MOD_BASE = 0 };
typedef int VkShaderModule;
typedef struct { uint64_t key; int stage, bind_count, c1_len; } dmsh_vk_entry;
typedef struct { int desc; } dmsh_vk_bind;
typedef struct { int x; } dmsh_vk_module;
typedef struct { const dmsh_vk_entry *ent; unsigned n; } vka_shlib;
typedef struct { uint8_t *ptr; } vka_span;
typedef struct { uint64_t key; const dmsh_vk_entry *e; const dmsh_vk_bind *b; const vka_shlib *lib; VkShaderModule mods[10]; vka_span c1; int c1_len, bad, gs_fx, idecl; uint8_t fcomp[8], idecl_views; uint64_t chash; } vka_shader;
typedef struct { uint64_t serial; uint32_t magic, nstage; uint64_t key[6]; struct { const void *data, *control; } sd[6]; } prog_t;
typedef struct { vka_shader *sh[VKA_NSTAGE]; unsigned bad; } vka_progsh;
typedef struct { vka_progsh ps; } prent;
static struct { int memu, driver_id, ub_align, dev; } V;
static void destroy_module(int d, VkShaderModule m, const void *a) { (void)d; (void)m; (void)a; }
static struct { void (*vkDestroyShaderModule)(int, VkShaderModule, const void *); } vk = {destroy_module};
static pthread_mutex_t g_mu = PTHREAD_MUTEX_INITIALIZER;
static int VKA_ENV(const char *n, int def) { (void)n; return def; }

// the game's library and one a mod brings: FINE draws, REFUSED is a shader the driver does not take, MESH is one drawn through compute
enum { FINE = 0x1001, REFUSED = 0x1002, MESH = 0x1003, OF_A_MOD = 0x2001, LACKED = 0x9000, FORM = 0x100000 };
static const dmsh_vk_entry game_ent[] = {{FINE, DMSH_VK_STAGE_VS, 0, 0}, {REFUSED, DMSH_VK_STAGE_FS, 0, 0}, {MESH, DMSH_VK_STAGE_MS, 0, 0}}, mod_ent[] = {{OF_A_MOD, DMSH_VK_STAGE_FS, 0, 0}};
static vka_shlib g_lib = {game_ent, 3}, g_mlib[1] = {{mod_ent, 1}}; static unsigned g_nmlib = 1; static int have_lib = 1;
static vka_shlib g_own __attribute__((unused)); static int g_own_on __attribute__((unused));   // a library of the installed version's own shaders (#3976), when lib_find has one: none here
static int lib_load(void) { return have_lib; }
static const dmsh_vk_entry *vka_shlib_find(const vka_shlib *L, uint64_t key) { for (unsigned i = 0; i < L->n; i++) if (L->ent[i].key == key) return &L->ent[i]; return NULL; }
static VkShaderModule spv_module(const vka_shlib *L, const dmsh_vk_entry *e, const dmsh_vk_module *m, uint64_t key, const char **why, char *err, size_t errn, uint8_t *fcomp, int variant) {
    (void)L; (void)e; (void)m; (void)fcomp; (void)variant;
    if (key != REFUSED) return 1;
    snprintf(err, errn, "vkCreateShaderModule -13"); *why = err; return VK_NULL_HANDLE;
}
static vka_shader form = {.key = MESH ^ FORM};
static vka_shader *vka_memu_by_key(uint64_t key) { return key == (MESH ^ FORM) ? &form : NULL; }   // a mesh shader's compute form, by the key a list has for it

// nothing below matters to the lookups
typedef struct { const dmsh_vk_bind *b; } tp_ent;
typedef struct { const dmsh_vk_entry *e; const dmsh_vk_bind *b; } csimg_ent;
static _Atomic uint64_t g_idecl;
static const dmsh_vk_bind *vka_shlib_binds(const vka_shlib *L, const dmsh_vk_entry *e) { (void)L; (void)e; return NULL; }
static uint64_t vka_shlib_entry_hash(const vka_shlib *L, const dmsh_vk_entry *e) { (void)L; return e->key; }
static const char *refusal(const vka_shlib *L, const dmsh_vk_entry *e) { (void)L; (void)e; return NULL; }
static const tp_ent *tabpool_of(const vka_shlib *L, const dmsh_vk_entry *e) { (void)L; (void)e; return NULL; }
static const csimg_ent *csimg_of(const vka_shlib *L, const dmsh_vk_entry *e) { (void)L; (void)e; return NULL; }
static const dmsh_vk_module *vka_shlib_module(const vka_shlib *L, const dmsh_vk_entry *e, int v) { static const dmsh_vk_module m; (void)L; (void)e; (void)v; return &m; }
static uint32_t *vka_shlib_spirv(const vka_shlib *L, const dmsh_vk_module *m, size_t *nb, char *err, size_t n) { (void)L; (void)m; (void)nb; (void)err; (void)n; return NULL; }
static const uint8_t *vka_shlib_c1(const vka_shlib *L, const dmsh_vk_entry *e) { (void)L; (void)e; return NULL; }
static int vka_static(int n, int align, vka_span *s) { (void)n; (void)align; (void)s; return 0; }
static int vka_rs_on(void) { return 0; }
static void rs_scan(vka_shader *s, const vka_shlib *L, const dmsh_vk_entry *e, const dmsh_vk_module *m) { (void)s; (void)L; (void)e; (void)m; }
static int vkid_spv_scan(const uint32_t *w, size_t n, int *t) { (void)w; (void)n; (void)t; return 0; }
static int gs_words(vka_shader *s, void *a, void *b, char *err, size_t n) { (void)s; (void)a; (void)b; (void)err; (void)n; return 0; }
static prent *pr_find(uint64_t s) { (void)s; return NULL; }
static void vka_prog_put(uint64_t s, const vka_progsh *ps) { (void)s; (void)ps; }
static int nvn_prog_is_program(const prog_t *p) { (void)p; return 1; }
static int prog_key(const prog_t *p, unsigned i, uint8_t md[8]) { memcpy(md, &p->key[i], 8); return 1; }
static uint64_t vka_shlib_key(const uint8_t *md) { uint64_t k; memcpy(&k, md, 8); return k; }
static int vka_nvn_stage(int s) { return s == DMSH_VK_STAGE_VS ? 0 : s == DMSH_VK_STAGE_FS ? 1 : s; }
static void nvn_ctl_lens(const void *c, uint32_t *a, uint32_t *b) { (void)c; *a = *b = 0; }
static int mem_read(const void *s, void *d, size_t n) { (void)s; (void)d; (void)n; return 0; }
'''

MAIN = r'''
static void list_wants(const char *what, uint64_t key) { vka_shader *s = vka_shader_by_key(key); printf("%s: %s\n", what, s ? "made" : "dropped"); }
static void draw(uint64_t serial, uint64_t vs, uint64_t fs) {
    const prog_t p = {.serial = serial, .nstage = 2, .key = {vs, fs}}; vka_progsh ps; vka_prog_shaders(&p, &ps);
    printf("draw: %s\n", !ps.bad ? "drawn" : ps.bad & VKA_BAD_MISSING ? "skipped, missing" : "skipped, refused");
}
int main(int argc, char **argv) {
    (void)argc;
    if (!strcmp(argv[1], "list")) {   // more keys the library lacks than the lines the log has for refused shaders, then one that is refused
        unsigned made = 0; for (unsigned i = 0; i < 70; i++) made += vka_shader_by_key(LACKED + i) != NULL;
        printf("lacked: %u made\n", made);
        list_wants("refused", REFUSED);
    } else if (!strcmp(argv[1], "found")) {
        list_wants("in the library", FINE); list_wants("of a mod", OF_A_MOD);
        V.memu = 1; list_wants("compute form", MESH ^ FORM); list_wants("no form", LACKED ^ FORM);
        have_lib = 0; list_wants("no library", FINE);
    } else {   // a draw after the list had the same keys
        vka_shader_by_key(LACKED); vka_shader_by_key(FINE);
        printf("play\n"); draw(1, FINE, OF_A_MOD); draw(2, FINE, LACKED); draw(3, FINE, REFUSED);
    }
    return 0;
}
'''


def cut(text, a, b):
    return text[text.index(a):text.index(b, text.index(a))]


@unittest.skipUnless(shutil.which('cc'), 'needs a C compiler')
class Lookups(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        src = (VK / 'vka_shader.c').read_text(encoding='utf-8')
        code = HOST + '\n'.join(re.findall(r'^#define VKA_BAD_\w+ .*$', (VK / 'vka.h').read_text(encoding='utf-8'), re.M)) + '\n' \
            + cut(src, 'static const dmsh_vk_entry *lib_find(', '\n}\n') + '\n}\n' \
            + cut(src, 'typedef struct { uint64_t key; vka_shader *sh;', '// the library modules of every shader destroyed') \
            + cut(src, 'static size_t hslot(', '// The fallback arrays of dynamic texture handles') \
            + cut(src, 'vka_shader *vka_shader_make(', "// A shader of the game's library by key") \
            + cut(src, 'vka_shader *vka_shader_by_key(', "// the keys of the library's entries of one stage") \
            + cut(src, 'int vka_prog_shaders(', "// A task / mesh shader's base words") + MAIN
        cls.tmp = tempfile.TemporaryDirectory(prefix='prewarmmissing_')
        cls.addClassCleanup(cls.tmp.cleanup)
        c, cls.exe = Path(cls.tmp.name) / 't.c', Path(cls.tmp.name) / 't'
        c.write_text(code, encoding='utf-8')
        r = subprocess.run(['cc', '-std=gnu11', '-O1', '-w', str(c), '-o', str(cls.exe), '-lpthread'], capture_output=True, text=True)
        if r.returncode:
            raise AssertionError(r.stderr)

    def run_case(self, case):
        return subprocess.run([str(self.exe), case], capture_output=True, text=True, check=True, timeout=60).stdout.splitlines()

    def test_the_list_names_only_what_is_refused(self):
        # GitHub #3798, #1355, #1517: the seed list of Breath of the Wild has 1.6.0's shaders too, and 1.9.0's start logged 64 of them as skipped draws, all the lines there are
        self.assertEqual(self.run_case('list'), ['lacked: 0 made',
                                                 '[RED] shader 0000000000001002 (fragment): vkCreateShaderModule -13; its draws are skipped', 'refused: dropped'])

    def test_the_list_finds_what_there_is(self):
        self.assertEqual(self.run_case('found'), ['in the library: made', 'of a mod: made', 'compute form: made', 'no form: dropped', 'no library: dropped'])

    def test_a_skipped_draw_is_named(self):
        out = self.run_case('draw')
        self.assertEqual(out[out.index('play'):], ['play', 'draw: drawn',
                                                   '[RED] shader 0000000000009000 (program stage 1) is not in the shader library', 'draw: skipped, missing',
                                                   '[RED] shader 0000000000001002 (fragment): vkCreateShaderModule -13; its draws are skipped', 'draw: skipped, refused'])


if __name__ == '__main__':
    unittest.main()
