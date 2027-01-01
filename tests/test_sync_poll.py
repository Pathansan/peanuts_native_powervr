"""nvnSyncWait on a sync that was never fenced (GitHub issue #2503): a poll (timeout 0) is told "not yet", since the thread that submits and fences may still
be on its way there; a real wait is answered at once as signaled, so a game that waits before its first frame goes on (#1144). The function is taken from
engine/gfx/nvn/nvn_sync.c as it is and compiled with stand-ins for the GPU's fences."""
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'engine/gfx/nvn/nvn_sync.c'

HARNESS = r'''
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
typedef struct { uint32_t magic, fenced; uint64_t fence; } sync_t;
typedef sync_t NVNsync;
typedef enum { NVN_SYNC_WAIT_RESULT_ALREADY_SIGNALED = 0, NVN_SYNC_WAIT_RESULT_CONDITION_SATISFIED = 1, NVN_SYNC_WAIT_RESULT_TIMEOUT_EXPIRED = 2 } NVNsyncWaitResult;
static uint64_t g_done;       /* the fence value the GPU has completed */
static int g_waits;           /* waits that reached the GPU's fences */
static _Atomic uint64_t g_sync_ns, nvn_sync_wait_n[5];
static int sync_low(const char *fn, const void *s, int which, uint64_t ra) { (void)fn; (void)which; (void)ra; return (uintptr_t)s < 0x10000; }
static int gpb_wait(uint64_t f, uint64_t ns) { g_waits++; if (ns && g_done < f) g_done = f; return g_done >= f; }   /* a real wait: the GPU gets there */
static int gpb_wait_acq(uint64_t f, uint64_t ns) { return gpb_wait(f, ns); }
static int nvn_gl_sync_wait(uint64_t f, uint64_t ns) { (void)f; (void)ns; return 1; }
static uint64_t now_ns(void) { return 0; }
@FN@
static int bad;
#define EXPECT(what, want, got) do { int g_ = (int)(got); if (g_ != (want)) { printf("%s: got %d, want %d\n", what, g_, want); bad = 1; } } while (0)
int main(void) {
    sync_t s = {1, 0, 0};
    EXPECT("a poll before any fence: not yet", NVN_SYNC_WAIT_RESULT_TIMEOUT_EXPIRED, nvnSyncWait(&s, 0));
    EXPECT("a wait before any fence: signaled", NVN_SYNC_WAIT_RESULT_ALREADY_SIGNALED, nvnSyncWait(&s, 1000000));
    EXPECT("an endless wait before any fence: signaled", NVN_SYNC_WAIT_RESULT_ALREADY_SIGNALED, nvnSyncWait(&s, UINT64_MAX));
    EXPECT("none of them waits for the GPU", 0, g_waits);
    s.fenced = 1; s.fence = 5;
    EXPECT("a poll while the GPU works", NVN_SYNC_WAIT_RESULT_TIMEOUT_EXPIRED, nvnSyncWait(&s, 0));
    EXPECT("a wait while the GPU works", NVN_SYNC_WAIT_RESULT_CONDITION_SATISFIED, nvnSyncWait(&s, UINT64_MAX));
    EXPECT("a poll once it is done", NVN_SYNC_WAIT_RESULT_ALREADY_SIGNALED, nvnSyncWait(&s, 0));
    EXPECT("a NULL sync: signaled", NVN_SYNC_WAIT_RESULT_ALREADY_SIGNALED, nvnSyncWait(NULL, 0));
    puts(bad ? "FAIL" : "ok");
    return bad;
}
'''


@unittest.skipUnless(shutil.which('clang') or shutil.which('cc'), 'no C compiler')
class SyncPoll(unittest.TestCase):
    def test_never_fenced(self):
        m = re.search(r'^NVN\(nvnSyncWait,.*?^\}\n', SOURCE.read_text(encoding='utf-8'), re.S | re.M)
        self.assertIsNotNone(m, 'nvnSyncWait not found in nvn_sync.c')
        body = m.group(0).replace('NVN(nvnSyncWait, NVNsyncWaitResult,', 'NVNsyncWaitResult nvnSyncWait(')
        with tempfile.TemporaryDirectory(prefix='sync_poll_') as t:
            c, exe = Path(t) / 'h.c', Path(t) / 'h'
            c.write_text(HARNESS.replace('@FN@', body), encoding='utf-8')
            r = subprocess.run([shutil.which('clang') or shutil.which('cc'), '-std=gnu11', '-O1', '-Wall', '-Werror', '-o', str(exe), str(c)], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr)
            r = subprocess.run([str(exe)], capture_output=True, text=True, timeout=60)
            self.assertEqual((r.returncode, r.stdout.strip()), (0, 'ok'), r.stdout + r.stderr)


if __name__ == '__main__':
    unittest.main()
