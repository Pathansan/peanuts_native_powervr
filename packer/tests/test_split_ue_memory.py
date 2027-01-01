"""shader_split on Unreal shader code archives (issue #3889): the split held each archive twice (the file, and a copy of every shader in a list) until it kept one entry a key, so Android ended
it on an 8 GB phone. The shaders are now taken one by one, as views of the mapped archive. The outputs are the same bytes: of the copies of a key, the last one's source and bytes.
No game files needed: synthetic archives, RomFS and profile."""
import io
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
import weakref
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_split_targeted as T   # noqa: E402  its BUILD and TABLES, and shader_split as ss, loaded with a profile
import test_uepak_v1 as V1        # noqa: E402  archive_v1
ss, REPO = T.ss, T.REPO

GAME = '0100F00DF00D0001'   # a profile only this test has (DM_GAMES_DIR)
SKIP = 0x770                # its shader_key_skip: control bytes the key leaves out, so two records of one key can differ
# runs shader_split's main and says the most memory Python held at once, the program itself not counted: a mapped file is not in it, a copy of one is
TRACED = '''import os, sys, tracemalloc
sys.argv = sys.argv[1:]; sys.path.insert(0, os.path.dirname(sys.argv[0]))
import shader_split
tracemalloc.start(); shader_split.main()
print('peak:', tracemalloc.get_traced_memory()[1])'''


def stage(kind, n, mark=0, size=0x400):
    """(control section, code area) of vertex ('v') or pixel ('p') shader n; mark goes where the key does not look"""
    code = bytearray(ss.GFX_MAGIC + bytes(size - 4)); struct.pack_into('<I', code, 0x30, 0x20461 if kind == 'v' else 0x21462); struct.pack_into('<Q', code, 0x100, n)
    ctl = bytearray(0x880); ctl[:4] = ss.CTL_MAGIC; struct.pack_into('<I', ctl, 0x20, 0x880); struct.pack_into('<I', ctl, 0x704, size); struct.pack_into('<I', ctl, SKIP, mark)
    return bytes(ctl), bytes(code)


def record(kind, n, mark=0, size=0x400, bare=False):
    """(the shader's record in an archive, its frequency): an LSLG one, or its body alone (uepak.nvn_record)"""
    ctl, code = stage(kind, n, mark, size)
    front = b'\1' * 26 if bare else b'LSLG' + (b'SV' if kind == 'v' else b'SP') + bytes(20)
    return front + struct.pack('<I', len(code)) + code + struct.pack('<I', len(ctl)) + ctl + bytes(24), 0 if kind == 'v' else 3


def archive(records):   # a version 2 archive with every shader decoded, as uepak.py writes it
    n, off = len(records), 0
    d = bytearray(struct.pack('<III', 2, 0, n) + bytes(20 * n) + struct.pack('<II', 0, n))
    for r, fr in records: d += struct.pack('<QIIB', off, len(r), len(r), fr); off += len(r)
    return bytes(d + bytes(8) + b''.join(r for r, _ in records))


def pak(name, payload):   # the early version 8 pak of test_uepak_v1.py with one stored file
    name = name.encode() + b'\0'; entry = struct.pack('<qqqB', 0, len(payload), len(payload), 0) + bytes(25)
    index = struct.pack('<i', 1) + b'\0' + struct.pack('<ii', 1, len(name)) + name + entry
    return entry + payload + index + bytes(17) + struct.pack('<IIQQ', V1.uepak.PAK_MAGIC, 8, len(entry) + len(payload), len(index)) + bytes(20 + 4 * 32)


class UeArchives(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp()); self.addCleanup(lambda: shutil.rmtree(self.tmp))
        self.rom, self.ue = self.tmp / 'romfs', self.tmp / 'ue_shaders'; self.rom.mkdir(); self.ue.mkdir()
        (self.rom / 'readme.bin').write_bytes(b'no shaders here')
        self.main = self.tmp / 'main'; self.main.write_bytes(b'NSO0' + bytes(0x3c) + T.BUILD + bytes(0x100 - 0x50))
        prof = self.tmp / 'profiles' / GAME; prof.mkdir(parents=True)
        (prof / 'game.tsv').write_text(f'title_id\t{GAME}\nbuild\tv0\t1.0.0\tmain={T.BUILD.hex()}\nshader_groups\tShaderArchive-=game\nshader_key_skip\t{SKIP:#x}+0x10\nshader_note\tTest shaders\n')

    def split(self, name='out', program=()):
        out = self.tmp / name
        env = dict(os.environ, DM_GAME=GAME, DM_GAMES_DIR=str(self.tmp / 'profiles'), J='1', DM_SPLIT_SELECTED='0', PYTHONDONTWRITEBYTECODE='1')
        for k in ('DM_SPLIT_RESUME', 'DM_SPLIT_TARGETED', 'DM_SPLIT_FILES', 'DM_UE_SHADERS', 'DM_UE_DECODE', 'DM_OOZ'): env.pop(k, None)
        r = subprocess.run([sys.executable, *program, str(REPO / 'packer/shader_split.py'), self.rom, self.main, out / 'pkg', *[out / t for t in T.TABLES]], capture_output=True, text=True, env=env)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        return out, r.stdout + r.stderr

    def expect(self, out, want):   # want: the map's rows in order, as (package, source, (control section, code area)); a package holds the records of its rows
        rows = [ln.split('\t') for ln in (out / 'shader_map.tsv').read_text().splitlines() if ln[:3] in ('vs_', 'ps_')]
        self.assertEqual([(r[0], r[4].removeprefix('/ue_shaders/ShaderArchive-')) for r in rows], [(p, src) for p, src, _ in want])
        with mock.patch.object(ss, 'KEY_SKIP', (SKIP, 0x10)): self.assertEqual([r[3] for r in rows], [ss.skey(*s) for _, _, s in want])
        for p in sorted(os.listdir(out / 'pkg')):
            self.assertEqual((out / 'pkg' / p).read_bytes(), b''.join(b'BTCDBTCD' + bytes(0x20) + struct.pack('<4I', len(c), len(k), 0, 0) + k + c for f, _, (c, k) in want if f == p), p)

    def test_the_last_copy_of_a_key_counts(self):   # over two archives, with both forms of a record
        (self.ue / 'ShaderArchive-A.ushaderbytecode').write_bytes(archive([record('v', 1, 1), record('p', 1, 2), record('p', 2, 3), record('v', 1, 4), record('p', 3, 5, bare=True)]))
        (self.ue / 'ShaderArchive-B.ushaderbytecode').write_bytes(archive([record('p', 2, 6), record('v', 2, 7, bare=True), record('p', 4, 8), record('p', 4, 9)]))
        out, _ = self.split()
        a, b = ('%s.ushaderbytecode#UE' % x for x in 'AB')
        self.expect(out, [('ps_game.bin', a + '1', stage('p', 1, 2)), ('vs_game.bin', a + '3', stage('v', 1, 4)), ('ps_game.bin', a + '4', stage('p', 3, 5)),
                          ('ps_game.bin', b + '0', stage('p', 2, 6)), ('vs_game.bin', b + '1', stage('v', 2, 7)), ('ps_game.bin', b + '3', stage('p', 4, 9))])

    def test_a_version_1_archive_in_a_pak(self):   # decoded in memory (uepak.v1_archives), some shaders compressed: views of those bytes
        recs = [record('v', 1, 1), record('p', 1, 2), record('v', 1, 3), record('p', 2, 4)]
        shutil.rmtree(self.ue)
        (self.rom / 'test.pak').write_bytes(pak('ShaderArchive-Global-GLSL_SWITCH.ushaderbytecode', V1.archive_v1([(r, fr, i % 2 == 0) for i, (r, fr) in enumerate(recs)])))
        out, _ = self.split()
        at = 'Global-GLSL_SWITCH.ushaderbytecode#UE'
        self.expect(out, [('ps_game.bin', at + '1', stage('p', 1, 2)), ('vs_game.bin', at + '2', stage('v', 1, 3)), ('ps_game.bin', at + '3', stage('p', 2, 4))])

    def test_the_archives_are_not_copied_into_memory(self):
        size = 0
        for name, first in (('A', 0), ('B', 100)):
            d = archive([record('v' if i % 10 == 0 else 'p', first + i, size=0x40000) for i in range(100)]); size += len(d)
            (self.ue / f'ShaderArchive-{name}.ushaderbytecode').write_bytes(d)
        traced = self.tmp / 'traced.py'; traced.write_text(TRACED)
        _, said = self.split(program=[str(traced)])
        peak = int(said.split('peak: ')[1])
        self.assertLess(peak, size // 2, f'{peak:,} bytes held at once for {size:,} bytes of archives')

    def test_a_switch_2_record(self):   # NVN2, with no LSLG (uepak.sage_record)
        code = struct.pack('<I', 0x21462) + bytes(0xfc); ctl = bytearray(0xd8); ctl[:8] = V1.uepak.CTL_NVN2; struct.pack_into('<I', ctl, 0x44, len(code)); name = b'Global/T/0:/Engine/Private/T.usf|Main\0'
        r = bytes(0x3e) + struct.pack('<I', len(name)) + name + struct.pack('<I', len(code)) + code + struct.pack('<I', len(ctl)) + ctl + bytes(12)
        self.assertEqual([(w, st, bytes(c), bytes(k)) for w, st, c, k in ss.ue_shaders(archive([(r, 3)]), 'x')], [('x#UE0', 'ps', bytes(ctl), code)])

    def test_a_shader_the_package_leaves_out_holds_no_view(self):   # DM_SPLIT_SELECTED: the trimmed entry is a copy, so it does not keep the archive
        d = archive([record('v', 1), record('p', 1)]); keys = [ss.skey(*stage(k, 1)) for k in 'vp']
        with mock.patch.object(ss, 'KEEP', {keys[1]}): got = ss.LastShaders(ss.ue_shaders(d, 'x')).uniq
        self.assertEqual(list(got), keys)
        (_, _, ctl, code, (_, _, whole)), (_, _, ctl2, code2, (_, _, whole2)) = got.values()
        self.assertEqual((type(ctl), type(code), len(ctl), len(code), whole), (bytes, bytes, 0x80, 0x80, False))
        self.assertEqual((type(ctl2), type(code2), bytes(ctl2), bytes(code2), whole2), (memoryview, memoryview, *stage('p', 1), True))

    def test_the_map_goes_with_its_last_shader(self):
        p = self.ue / 'a.ushaderbytecode'; p.write_bytes(archive([record('v', 1), record('p', 1)]))
        m = ss.ue_archive(p); gone = weakref.ref(m)
        found = ss.LastShaders(ss.ue_shaders(m, 'x')); del m
        self.assertIsNotNone(gone())
        del found
        self.assertIsNone(gone())

    def test_an_empty_archive_is_named_as_damaged(self):   # no map can be made of an empty file
        p = self.ue / 'a.ushaderbytecode'; p.write_bytes(b'')
        with self.assertRaisesRegex(ValueError, 'shader code archive: .* do not fit'): list(ss.ue_shaders(ss.ue_archive(p), 'x'))

    def test_a_file_that_is_no_file_of_its_own_is_read(self):   # one inside a RomFS image, a .nup or a direct NSP: its reader's object has no descriptor to map, or one that copies it
        d = archive([record('v', 1)])
        class Inside(io.RawIOBase):
            def __init__(self): self.b = io.BytesIO(d)
            def readable(self): return True
            def readinto(self, into): return self.b.readinto(into)
        with mock.patch.object(ss, 'open', lambda path, mode: io.BufferedReader(Inside())): self.assertEqual(ss.ue_archive('x.nup/a'), d)

    def test_the_first_split_is_gone_before_the_second(self):   # main() splits again with the game's own Oodle when ooz's tables are not the profile's (ooz_split.py)
        import ooz_split
        class Out(dict): pass
        first, alive = [], []
        def split_once():
            alive.append(any(r() is not None for r in first))
            out = Out(); first.append(weakref.ref(out)); return out, ('',) * 5
        with mock.patch.multiple(ss, split_once=split_once, save=mock.DEFAULT, ooz_check=lambda *a: 'it differs', GAME=mock.DEFAULT), mock.patch.object(sys, 'argv', ['shader_split.py', '', '']), \
             mock.patch.multiple(ooz_split, begin=lambda *a: True, fallback=lambda: True, off=lambda *a: None, end=lambda: None): ss.main()
        self.assertEqual(alive, [False, False])


if __name__ == '__main__': unittest.main()
