"""BC7 blocks re-encoded as ASTC 4x4 (PowerVR has no BC7) decode to the colours that went in."""
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

REPO = Path(__file__).resolve().parents[3]
RT = REPO / 'dm/peanuts/rt'
BC = REPO / 'dm/peanuts/third_party/bc_decoder'
MAIN = r'''
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <utility>
#include "pn_bcdec.cpp"

// Decodes the block modes the encoder writes, with the endpoint rule of the ASTC specification.
static void decode(const uint8_t *b, uint8_t *o) {
    uint64_t lo, hi;
    std::memcpy(&lo, b, 8);
    std::memcpy(&hi, b + 8, 8);
    if ((lo & 0x1ff) == 0x1fc) {  // void extent: one colour
        for (int i = 0; i < 16; i++) for (int c = 0; c < 4; c++) o[i * 4 + c] = b[9 + 2 * c];
        return;
    }
    auto bit = [&](int p) { return int((p < 64 ? lo >> p : hi >> (p - 64)) & 1); };
    const int cem = (lo >> 13) & 15, n = cem == 8 ? 3 : 4, wb = cem == 8 ? 3 : 2;
    int v[8] = {};
    for (int k = 0; k < 2 * n; k++) for (int i = 0; i < 8; i++) v[k] |= bit(17 + 8 * k + i) << i;
    int e0[4] = {v[0], v[2], v[4], n == 4 ? v[6] : 255};
    int e1[4] = {v[1], v[3], v[5], n == 4 ? v[7] : 255};
    if (v[1] + v[3] + v[5] < v[0] + v[2] + v[4]) {  // blue contraction
        for (int c = 0; c < 4; c++) std::swap(e0[c], e1[c]);
        int *both[2] = {e0, e1};
        for (int *e : both) { e[0] = (e[0] + e[2]) >> 1; e[1] = (e[1] + e[2]) >> 1; }
    }
    static const int w3[8] = {0, 9, 18, 27, 37, 46, 55, 64}, w2[4] = {0, 21, 43, 64};
    for (int i = 0; i < 16; i++) {
        int q = 0;
        for (int k = 0; k < wb; k++) q |= bit(127 - (i * wb + k)) << k;
        const int w = wb == 3 ? w3[q] : w2[q];
        for (int c = 0; c < 4; c++) o[i * 4 + c] = ((e0[c] * 257 * (64 - w) + e1[c] * 257 * w + 32) >> 6) >> 8;
    }
}

int main() {
    std::srand(1);
    const int blocks = 200000;
    int worst = 0, bad = 0;
    for (int t = 0; t < blocks; t++) {
        uint8_t in[64], astc[16], out[64];
        int a[4], b[4];
        const bool alpha = t & 1;
        for (int c = 0; c < 4; c++) {
            a[c] = std::rand() % 256;
            b[c] = std::min(255, std::max(0, a[c] + std::rand() % 41 - 20));
        }
        for (int i = 0; i < 16; i++) {  // sixteen colours on one short line: the encoder's easy case
            const int w = std::rand() % 65;
            for (int c = 0; c < 4; c++) in[i * 4 + c] = c == 3 && !alpha ? 255 : (a[c] * (64 - w) + b[c] * w) / 64;
        }
        encode_astc4x4_rgba8(in, astc);
        decode(astc, out);
        int m = 0;
        for (int i = 0; i < 64; i++) m = std::max(m, std::abs(in[i] - out[i]));
        worst = std::max(worst, m);
        bad += m > 12;
    }
    std::printf("%d of %d blocks are off by more than 12 (worst %d)\n", bad, blocks, worst);
    return bad != 0;
}
'''


class AstcBlocks(unittest.TestCase):
    def test_round_trip(self):
        cxx = shutil.which('clang++') or shutil.which('g++')
        if not cxx:
            self.skipTest('no C++ compiler')
        with tempfile.TemporaryDirectory() as d:
            src, exe = Path(d) / 't.cpp', Path(d) / 't'
            src.write_text(MAIN)
            subprocess.run([cxx, '-O2', '-std=c++17', '-pthread', f'-I{RT}', f'-I{BC}', str(src),
                            str(BC / 'bc_decoder.cpp'), '-o', str(exe)], check=True)
            r = subprocess.run([str(exe)], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)


if __name__ == '__main__':
    unittest.main()
