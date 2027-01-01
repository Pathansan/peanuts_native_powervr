"""The crash report's line about the word a thread stopped on with SIGILL or SIGTRAP (engine/host/crash_insn.h, printed by crash.c), compiled here, and what the log digest makes of
it. A trap the compiler put into the game's code, or a place without code, used to be told as an instruction the phone's CPU lacks (#3901, #3902). No game files needed."""
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'packer'))
import log_digest as L   # noqa: E402
import nso_asm as A   # noqa: E402

BL, BLR_X8, NOP = 0x94000400, 0xD63F0100, 0xD503201F
# (what it is, the word at pc, the word in front of it, pc is the return address, the fact's fault)
WORDS = [
    ("the trap word of the games' compiler", 0xE7FFDEFE, 0, 0, 'trap'), ('the same after a call', 0xE7FFDEFE, BL, 1, 'trap'),
    ('brk #0', A.BRK(0), NOP, 0, 'trap'), ('brk #1 (__builtin_trap)', A.BRK(1), NOP, 0, 'trap'), ('brk #1000', A.BRK(1000), BL, 1, 'trap'), ('brk #0xffff', A.BRK(0xFFFF), NOP, 0, 'trap'),
    ('a call that never returns came back, the code ends there', 0, BL, 1, 'trap'), ('the same through a register', 0, BLR_X8, 1, 'trap'),
    ('a zero word behind a call, reached by a jump', 0, BL, 0, 'nocode'), ('a zero word as the return address, with no call in front', 0, 0, 1, 'nocode'),
    ('cleared memory', 0, 0, 0, 'nocode'), ('a small number in data', 0x1004, 3, 0, 'nocode'), ('udf #0xffff', 0xFFFF, NOP, 0, 'nocode'),
    ('the first word past udf', 0x10000, NOP, 0, '-'), ('ldadd w1, w0, [x1] (LSE)', 0xB8210020, NOP, 0, '-'), ('ptrue p0.b (SVE)', 0x2518E3E0, NOP, 0, '-'),
    ('retab (PAuth)', 0xD65F0FFF, NOP, 0, '-'), ('pacga x0, x0, x0', 0x9AC03000, NOP, 0, '-'), ('hlt #0', 0xD4400000, NOP, 0, '-'), ('svc #0', 0xD4000001, NOP, 0, '-'),
    ('dcps1', 0xD4A00001, NOP, 0, '-'), ('ret', 0xD65F03C0, BL, 1, '-'),
]


@unittest.skipUnless(shutil.which('cc'), 'no C compiler')
class CrashInstruction(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory(prefix='crash-insn-')
        c, cls.exe = Path(cls.temp.name) / 'insn.c', Path(cls.temp.name) / 'insn'
        c.write_text('#include "crash_insn.h"\n#include <stdlib.h>\nint main(int n, char **a) {\n'
                     '    for (int i = 1; i + 2 < n; i += 3) crash_insn_print(stdout, (uint32_t)strtoul(a[i], 0, 0), (uint32_t)strtoul(a[i + 1], 0, 0), atoi(a[i + 2]));\n    return 0;\n}\n')
        subprocess.run(['cc', '-std=gnu11', '-Wall', '-Wextra', '-Werror', '-I', str(ROOT / 'engine/host'), str(c), '-o', str(cls.exe)], check=True)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def lines(self, words):
        return subprocess.run([str(self.exe), *[str(x) for w in words for x in w]], capture_output=True, text=True, check=True).stdout.splitlines()

    def error(self, sig, line, pc='main+0x4d26e0'):
        """The digest's error for a run that ends in a crash with this line, as crash.c prints it: (id, the fact's fault, the technical line)"""
        d = L.Digest(L.load_rules(), [])
        for x in (f'[dm] CRASH sig={sig} addr={pc} pc={pc} lr=main+0x19a84 sp=0x40226ae200', *([line] if line else []), 'x0=0x6fe941621d x1=0', '[dm] bt: main+0x577988'): d.feed(x)
        e = L.match_error(d.errors, L.crash_fact(d.crash, d.ctx))
        return e['id'], d.crash['fault'], L.crash_tech(e['id'], d.crash, None), d.verdict({})['rule']

    def test_words(self):
        out = self.lines([(w, before, back) for _, w, before, back, _ in WORDS])
        self.assertEqual(len(out), len(WORDS))
        for (name, w, _, _, fault), line in zip(WORDS, out):
            with self.subTest(name):
                self.assertTrue(line.startswith(f'[dm] crash instruction: 0x{w:08x}' + (f' ({fault}: ' if fault != '-' else '')), line)
                self.assertEqual(self.error(4, line)[1], fault, line)
                if fault == '-': self.assertEqual(line, f'[dm] crash instruction: 0x{w:08x}')

    def test_what_the_player_is_told(self):
        trap, brk, zero, lse = self.lines([(0xE7FFDEFE, 0, 0), (A.BRK(1), NOP, 0), (0, 0, 0), (0xB8210020, NOP, 0)])
        self.assertEqual(self.error(4, trap), ('crash-game-trap', 'trap', 'crash-game-trap: SIGILL, address main+0x4d26e0 (trap), pc main+0x4d26e0, lr main+0x19a84', 'crash-own-trap'))
        self.assertEqual(self.error(5, brk)[0::3], ('crash-game-trap', 'crash-own-trap'))
        self.assertEqual(self.error(4, zero)[0::3], ('crash-game', 'crash-no-code'))   # nobody knows how the game came there: not its own stop, and not the CPU
        self.assertEqual(self.error(4, zero, '0x40abd6b3a8')[0], 'crash-game-pointer')
        self.assertEqual(self.error(4, lse)[0::3], ('crash-cpu', 'crash-ill'))
        self.assertEqual(self.error(4, None)[0::3], ('crash-cpu', 'crash-ill'))   # a log from before the line

    def test_the_rewriters_own_trap_is_not_the_games(self):
        own = [int(x, 16) for x in re.findall(r'emit\(BRK\((0x[0-9a-f]+)\)\)', (ROOT / 'packer/patch_nso.py').read_text(encoding='utf-8'))]
        self.assertTrue(own)
        for x in own: self.assertEqual(self.lines([(A.BRK(x), NOP, 0)]), [f'[dm] crash instruction: 0x{A.BRK(x):08x}'])

    def test_the_line_follows_the_crash_line(self):
        src = (ROOT / 'engine/host/crash.c').read_text(encoding='utf-8')
        head, at, regs = (src.index(x, src.index('static void on_crash(')) for x in ('" sp=%#llx\\n"', 'crash_insn_print(stderr', '"x%d=%#llx%s"'))
        self.assertTrue(head < at < regs)


if __name__ == '__main__':
    unittest.main()
