"""The texts in the crash report (engine/host/crash_text.h, printed by crash.c), compiled here and run on made-up game memory, and what the log digest makes of them. A game that stops
itself leaves its message on its stack or behind a register, and the log showed 8 characters of it at most, as numbers (#542, #304, #2566). Players post these logs, so half of the test is
about what must not be printed. No game files needed."""
import random
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'packer'))
import log_digest as L   # noqa: E402

# Reads the case (registers, then the pieces of memory) from a file. Its read is plat_mem_read's: all or nothing, so a long one has to go page by page. It ends the test when the host's memory is asked for
HARNESS = r'''
#include "crash_text.h"
#include <stdlib.h>
enum { CODE, BLOCK, STACK, HOST };
static struct { uint64_t at, len, kind; uint8_t *b; } g[16];
static int n, reads;
static int piece(uint64_t a) { for (int i = 0; i < n; i++) if (a >= g[i].at && a - g[i].at < g[i].len) return i; return -1; }
static int mem_read(uint64_t at, void *to, size_t len) {
    int i = piece(at);
    reads++;
    if (len > 16 && (at & 4095) + len > 4096) { puts("a long read across a page"); exit(3); }
    if (i < 0 || at - g[i].at + len > g[i].len) return -1;
    if (g[i].kind == HOST) { puts("the host's memory was read"); exit(3); }
    memcpy(to, g[i].b + (at - g[i].at), len);
    return 0;
}
static int code(uint64_t a) { int i = piece(a); return i >= 0 && g[i].kind == CODE; }
static int block(uint64_t a) { int i = piece(a); return i >= 0 && g[i].kind == BLOCK; }
int main(int argc, char **argv) {
    static const crash_text_mem mem = {mem_read, code, block};
    uint64_t r[32], h[3]; FILE *f = argc > 1 ? fopen(argv[1], "rb") : NULL;
    if (!f || fread(r, 8, 32, f) != 32) return 2;
    for (; n < 16 && fread(h, 8, 3, f) == 3; n++) {
        g[n].at = h[0]; g[n].len = h[1]; g[n].kind = h[2]; g[n].b = malloc(h[1]);
        if (!g[n].b || fread(g[n].b, 1, h[1], f) != h[1]) return 2;
    }
    fclose(f);
    crash_text_print(stdout, &mem, r, r[29], r[30], r[31]);
    fprintf(stderr, "%d reads\n", reads);
    return 0;
}
'''
CODE, BLOCK, STACK, HOST = range(4)
MAIN, HEAP, SP = 0x4080000000, 0x4016000000, 0x40e3ed3a90
UE = r'LowLevelFatalError [File:D:\build\Engine\Source\Runtime\Core\Private\Object.cpp] [Line: 218] Could not find SuperStruct to create PlayerPawn'
IN_MAIN = MAIN + 0x1fa294


def u16(s): return s.encode('utf-16-le')
def words(*w): return struct.pack(f'<{len(w)}Q', *(x & (1 << 64) - 1 for x in w))


class Case:
    """The registers and the memory of a stopped thread. put() writes into the game's heap, stack() above sp"""
    def __init__(self, pc=IN_MAIN, sp=SP):
        self.x, self.pc, self.fp, self.sp = [0] * 29, pc, 0, sp
        self.mem = [[MAIN, bytearray(0x200000), CODE], [HEAP, bytearray(0x10000), BLOCK]]
        self.mem.append([sp & ~4095, bytearray(0x8000), BLOCK])

    def put(self, at, data):
        base, b, _ = next(m for m in self.mem if m[0] <= at < m[0] + len(m[1]))
        b[at - base:at - base + len(data)] = data
        return at

    def stack(self, off, data): return self.put(self.sp + off, data)

    def file(self): return words(*self.x, self.pc, self.fp, self.sp) + b''.join(words(a, len(b), k) + bytes(b) for a, b, k in self.mem)


@unittest.skipUnless(shutil.which('cc'), 'no C compiler')
class CrashText(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory(prefix='crash-text-')
        d = Path(cls.temp.name)
        c, cls.exe, cls.case = d / 'text.c', d / 'text', d / 'case'
        c.write_text(HARNESS)
        subprocess.run(['cc', '-std=gnu11', '-g', '-Wall', '-Wextra', '-Werror', '-fsanitize=address,undefined', '-fno-sanitize-recover=all', '-I', str(ROOT / 'engine/host'), str(c), '-o', str(cls.exe)], check=True)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def lines(self, case):
        self.case.write_bytes(case.file())
        r = subprocess.run([str(self.exe), str(self.case)], capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.reads = int(r.stderr.split()[0])
        out = r.stdout.splitlines()
        for x in out: self.assertRegex(x, r'^\[dm\] crash text: \[?(x\d+|sp|stack)\S*: [\x21-\x7e][\x20-\x7e]{0,202}$')
        return [x.removeprefix('[dm] crash text: ') for x in out]

    def said(self, text, wide=False):
        """What is printed for this text on the heap with x8 at it, then for the same text on the stack"""
        out = []
        for on_stack in (0, 1):
            c = Case()
            b = u16(text) if wide else text.encode()
            if on_stack: c.stack(0x400, b)
            else: c.x[8] = c.put(HEAP + 0x100, b)
            out += self.lines(c)
        return out

    # ---- What is printed ----

    def test_unreal_message_in_utf16(self):
        """#542: x27 and x23 point at a va_list on the stack, the message follows 0x20 behind it. The log had `LowLevel`"""
        c = Case()
        at = c.stack(0x218, words(SP + 0x700, SP + 0x5c0, SP + 0x540, 0xffffff80ffffffd0) + u16(UE + '\n') + bytes(2))
        c.x[27] = c.x[23] = at
        self.assertEqual(self.lines(c), ['x23+0x20: ' + UE])   # once, though two registers and the stack hold it

    def test_text_cut_after_six_words(self):
        """#2566: the last of the six words was `UnityEng`"""
        c = Case()
        c.x[25] = c.put(HEAP + 0x5a8, words(HEAP + 0x9000, 3, HEAP + 0x9100, 0x1482, 0) + b'UnityEngine.AddressableAssets.InvalidKeyException: no asset for the key\0')
        self.assertEqual(self.lines(c), ['x25+0x28: UnityEngine.AddressableAssets.InvalidKeyException: no asset for the key'])

    def test_name_one_pointer_away(self):
        """#304: x21 is a table's entry: an object, a hash, the pointer to the name (at an odd address) and its length, 23"""
        c, name = Case(), 'pm0899_00_00_battle.trmdl'[:23]
        c.x[21] = c.put(HEAP + 0x40, words(HEAP + 0x9000, 0xdda37fc4834ec5c5, HEAP + 0xddc5, 0x17, HEAP + 0xc780, MAIN + 0x383000))
        c.put(HEAP + 0xddc5, name.encode())
        self.assertEqual(self.lines(c), ['[x21+0x10]: ' + name])

    def test_string_object_one_pointer_away(self):
        """a C# string: class, monitor, length, then UTF-16 at +0x14"""
        c, text = Case(), 'Object reference not set to an instance'
        c.x[0] = c.put(HEAP + 0x40, words(MAIN + 0x100, 0, HEAP + 0x800))
        c.put(HEAP + 0x800, words(MAIN + 0x200, 0) + struct.pack('<I', len(text)) + u16(text))
        self.assertEqual(self.lines(c), ['[x0+0x10]+0x14: ' + text])

    def test_text_without_an_end_in_a_module(self):
        """Rust's texts have no zero between them: the whole text around the pointer"""
        c = Case()
        c.x[12] = c.put(MAIN + 0x5000, b'library version 1.31.0\nLocation:\n    src/logger/tcp.rs:19:66') + 16
        self.assertEqual(self.lines(c), ['x12-0x10: library version 1.31.0 Location: src/logger/tcp.rs:19:66'])
        c.put(MAIN + 0x4c00, b'some other text, ' * 60 + b'and so on')   # a long one in front: from the pointer on
        c.put(MAIN + 0x4c00 + 17 * 60 + 9, b'.' * (0x400 - 17 * 60 - 9))
        self.assertEqual(self.lines(c)[0], 'x12: 1.31.0 Location: src/logger/tcp.rs:19:66')

    def test_a_pointer_into_the_middle_of_a_character(self):
        """an odd address in a long UTF-16 text: from the next whole character on, not one byte off in each"""
        c, text = Case(), 'the level could not be loaded, ' * 12
        at = c.put(HEAP + 0x100, u16(text))
        for odd in (0, 1):
            c.x[9] = at + 2 * 31 + odd
            self.assertEqual(self.lines(c), ['x9%s: %s...' % ('+0x1' if odd else '', text[31 + odd:31 + odd + 200].rstrip())])

    def test_stack_only(self):
        c = Case()
        c.stack(0x1230, b'Assertion failed: index < Count (Array.h:77)\0')
        self.assertEqual(self.lines(c), ['sp+0x1230: Assertion failed: index < Count (Array.h:77)'])

    def test_the_hosts_part_of_the_stack(self):
        """An abort the game asked for ends in the host. The host's frames are skipped, also when they lie on a stack of the host's own (hle_bigstack.c)"""
        for host, at in ((SP, 'sp+0x900'), (0x7b00001000, 'stack+0xf0')):
            with self.subTest(hex(host)):
                c, game = Case(pc=0x7b80000000, sp=host), SP + 0x800
                if host != SP: c.mem[2:] = [[SP & ~4095, bytearray(0x8000), BLOCK], [host & ~4095, bytearray(0x4000), STACK]]
                c.fp = c.put(host + 0x40, words(host + 0x100, 0x7b80000100))
                c.put(host + 0x60, b'a text the host was working on at that time\0')
                c.put(host + 0x100, words(game, 0x7b80000200))
                c.put(game, words(game + 0x400, IN_MAIN))
                c.put(game + 0x100, b'The game says why it stops\0')
                c.put(game + 0x400, words(game + 0x800, IN_MAIN + 0x100))
                self.assertEqual(self.lines(c), [at + ': The game says why it stops'])

    def test_the_main_threads_stack(self):
        """The host made it (#304, #2566): the game's part of it ends with the game's outermost frame. What the host keeps above that is not looked at, nor is anything when there are no frame records"""
        sp = 0x74bab1ee20 & ~15
        c = Case(sp=sp); c.mem[2][2] = STACK
        c.fp = c.stack(0x200, words(sp + 0x600, IN_MAIN + 0x100))
        c.stack(0x300, b'The game says why it stops\0')
        c.stack(0x600, words(sp + 0x900, 0x7b80000100))
        c.stack(0x700, b'the arguments the host was started with\0')
        self.assertEqual(self.lines(c), ['sp+0x300: The game says why it stops'])
        c.x[1] = sp + 0x700
        self.assertEqual(self.lines(c), ['sp+0x300: The game says why it stops'])
        c.fp = 0x430   # data: this game's code keeps no frame pointer
        self.assertEqual(self.lines(c), [])

    # ---- What is not ----

    def test_the_hosts_heap_is_not_read(self):
        c = Case()
        c.mem.append([0xb400007a12340000, bytearray(b'the host keeps its own texts here ' * 100), HOST])
        c.mem.append([0x7a55550000, bytearray(b'the host keeps its own texts here ' * 100), HOST])
        c.x[0], c.x[1] = 0xb400007a12340000, 0x7a55550008
        c.x[2] = c.put(HEAP + 0x40, words(0x7a55550008, 0xb400007a12340000))
        self.assertEqual(self.lines(c), [])

    def test_numbers_are_no_text(self):
        rnd, c = random.Random(542), Case()
        c.x = [HEAP + 0x100 * i for i in range(29)]
        for i in range(0, 0x4000, 8): c.put(HEAP + i, words(rnd.choice((0, 1, rnd.getrandbits(16), HEAP + rnd.getrandbits(15), 0xffffff80ffffffd0, rnd.getrandbits(64)))))
        for i in range(0, 0x4000, 8): c.stack(i, words(rnd.choice((0, 1, rnd.getrandbits(16), SP + rnd.getrandbits(14), IN_MAIN, rnd.getrandbits(64)))))
        self.assertEqual(self.lines(c), [])
        for text in ('0x40e3ed3a90 0x4016ef5300 0x1482 0x17', '1234567890 1234567890 1234567890', '----------------------------', '3.1415926 2.7182818 1.4142135'):
            self.assertEqual(self.said(text) + self.said(text, True), [], text)

    def test_private_texts(self):
        rom, key = '/storage/emulated/0/Games/My Switch Files/Game [0100000000010000].bin', '0123456789abcdef0123456789abcdef'
        for text in (f'cannot open {rom}', rom, '/storage/1A2B-3C4D/Roms/some folder/file.bin', 'ted/0/Download/BaiduNetdisk/some folder', '/sdcard/Android/data/dev.example/files',
                     '/data/user/0/dev.example/files/save', 'content://com.android.externalstorage.documents/tree/primary%3ARoms', 'primary%3ARoms%2FSwitch files', 'Reading My Favourite Game v1.2.nsp now',
                     'mail sent to some.body@example.com today', 'some.body+games@example.co.uk', 'Login failed for user name: Somebody', 'the nickname is Somebody Else',
                     'connected to 203.0.113.23:6000 again', 'password=hunter2 was refused', f'the key {key} was refused', 'Authorization: Bearer abcdef', 'GET /me?token=abcdef HTTP/1.1',
                     '[dm] fs: a line of the log itself', '/storage/emulated/0/\u0418\u0433\u0440\u044b/A folder with a long name/file'):
            for wide in (False, True):
                with self.subTest(text, wide=wide): self.assertEqual(self.said(text, wide), [])

    def test_a_private_text_seen_from_its_middle(self):
        """the pointer, or the part of the stack that is looked at, begins behind what makes the text private"""
        for wide in (False, True):
            enc = u16 if wide else str.encode
            text = enc('/storage/emulated/0/') + enc('a folder with a long name/' * 6) + enc('and the file in it')
            at = len(enc('/storage/emulated/0/a folder '))
            c = Case()
            c.x[3] = c.put(HEAP + 0x100, text) + at
            c.x[4] = c.put(HEAP + 0x40, words(HEAP + 0x100 + at))
            c.stack(-at, text)
            self.assertEqual(self.lines(c), [])

    def test_typed_names(self):
        for text in ('Somebody', 'Player One', 'xX_Sniper_Xx', 'mr.smith99', "Anne-Marie O'Neill", 'Christopher Johnson', 'MainCharacter', 'My little island', 'Zo\u00eb M\u00fcller-Schmidt', '\u2605Somebody\u2605'):
            for wide in (False, True):
                with self.subTest(text, wide=wide): self.assertEqual(self.said(text, wide), [])

    def test_versions_and_assemblies_are_not_addresses(self):
        text = "Could not load file or assembly 'Game.Core, Version=4.0.0.0, Culture=neutral, PublicKeyToken=b77a5c561934e089'"
        self.assertEqual(self.said(text), ['x8: ' + text, 'sp+0x400: ' + text])

    # ---- Its limits ----

    def test_lengths_and_counts(self):
        c = Case()
        for i in range(29): c.x[i] = c.put(HEAP + 0x200 * i, b'message number %d: ' % i + b'something is wrong here ' * 12)
        sizes = [20 + 7 * i for i in range(20)]
        for i, n in enumerate(sizes): c.stack(0x100 + 0x200 * i, (b'stack text %02d, ' % i + b'abcd ' * 60)[:n])
        out = self.lines(c)
        self.assertEqual([re.split('[+:]', x)[0] for x in out], ['x0', 'x1', 'x2', 'x3', 'x4', 'x5'] + ['sp'] * 4)
        self.assertEqual([x.split(': ')[1][:13] for x in out[6:]], [f'stack text {i}' for i in (16, 17, 18, 19)])   # the longest, in the stack's order
        for x in out: self.assertLessEqual(len(x.split(': ', 1)[1]), 203)
        self.assertTrue(all(x.endswith('...') for x in out[:6]))
        self.assertLess(self.reads, 1000)

    def test_memory_that_ends(self):
        """a text up to the last byte that can be read, and pointers to nowhere"""
        c = Case()
        end = HEAP + len(c.mem[1][1])
        c.x[5] = c.put(end - 40, b'the text goes on to the end of its page!')
        c.x[6], c.x[7], c.x[8] = end, end - 1, 0x4fffffffffff
        self.assertEqual(self.lines(c), ['x5: the text goes on to the end of its page!'])
        c = Case(); c.mem = []; c.x = [1 << 63 | i for i in range(29)]
        for c.fp, c.sp in ((0, 0), (8, 16), (2 ** 64 - 8, 2 ** 64 - 16), (SP, SP)): self.assertEqual(self.lines(c), [])

    def test_a_loop_of_frames(self):
        c = Case()
        c.fp = c.stack(0x100, words(SP + 0x200, IN_MAIN)); c.stack(0x200, words(SP + 0x100, IN_MAIN))
        c.stack(0x180, b'The game says why it stops\0')
        self.assertLessEqual(len(self.lines(c)), 1)
        self.assertLess(self.reads, 100)

    def test_the_log_digest_shows_it(self):
        """in the crash section, and it reads none of the game's words as a line of the host's"""
        c = Case()
        c.x[27] = c.stack(0x238, u16('LowLevelFatalError [File:Object.cpp] [Line: 218] FATAL open: Ran out of memory\0'))
        texts = ['[dm] crash text: ' + x for x in self.lines(c)]
        out = []
        for more in ([], texts):
            d = L.Digest(L.load_rules(), [])
            for x in (['[dm] CRASH sig=6 addr=0x1 pc=abort+0xac lr=abort+0x7c sp=0x40e3ed3a90', '[dm] *x27: 0x4c0077006f004c 0x6c006500760065'] + more
                      + ['[dm] bt: main+0x1fa294', '[dm] stack scan sp=0x40e3ed3a90: [+8]main+0x1fa294']): d.feed(x)
            r = d.result()
            out.append((r, [x for x in L.render(r).splitlines() if x.startswith('  text: ')]))
        (old, was), (new, now) = out
        self.assertEqual(was, [])
        self.assertEqual(now, ['  text: x27: LowLevelFatalError [File:Object.cpp] [Line: 218] FATAL open: Ran out of memory'])
        for k in ('verdict', 'errors', 'rules'): self.assertEqual(new[k], old[k], k)
        self.assertEqual((new['crash']['backtrace'], new['crash']['stack_scan']), (['main+0x1fa294'], ['main+0x1fa294']))

    def test_where_the_report_prints_it(self):
        """after the registers' targets, whose lines stay as they were, and before the backtrace"""
        src = (ROOT / 'engine/host/crash.c').read_text(encoding='utf-8')
        at = [src.index(x, src.index('static void on_crash(')) for x in ('"[dm] CRASH sig=%d"', '"[dm] *x%d:"', 'crash_texts(uc);', 'dm_backtrace(PLAT_UC_FP(uc));')]
        self.assertEqual(at, sorted(at))


if __name__ == '__main__':
    unittest.main()
