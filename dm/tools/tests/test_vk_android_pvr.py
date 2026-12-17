"""The PowerVR path (dm/gfx/tools/vk_android_pvr.py): pvr_lean's rewrites keep the module valid, take only the translator's exact shapes, and keep
FlushDenormal's results exact (compares of the flushed value rewritten, its other uses untouched). The spirv-val check needs SPIRV-Tools."""
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
import unittest

TOOLS = Path(__file__).resolve().parents[3] / 'dm/gfx/tools'
sys.path.insert(0, str(TOOLS))
import vk_android_spv as spv   # noqa: E402
import vk_android_pvr as pvr   # noqa: E402

# FMNMX against 0 with the OR folded (a << 1 == 0 ? 0 : max(0, a)), FSETP .FTZ's flush of a (used as a value: stays) and of b (only compared: < 0 and the mirrored unordered == 0, rewritten), FMNMX's signed-zero minimum,
# FMUL.RZ.FTZ's rounding and its flush, and a look-alike select that must stay
LEAN_PS = '''OpCapability Shader
%glsl = OpExtInstImport "GLSL.std.450"
OpMemoryModel Logical GLSL450
OpEntryPoint Fragment %main "main" %in %out
OpExecutionMode %main OriginUpperLeft
OpDecorate %in Location 0
OpDecorate %out Location 0
%void = OpTypeVoid
%fn = OpTypeFunction %void
%float = OpTypeFloat 32
%uint = OpTypeInt 32 0
%int = OpTypeInt 32 1
%bool = OpTypeBool
%v4float = OpTypeVector %float 4
%pin = OpTypePointer Input %v4float
%pout = OpTypePointer Output %v4float
%in = OpVariable %pin Input
%out = OpVariable %pout Output
%f0 = OpConstant %float 0
%f2 = OpConstant %float 2
%fmin = OpConstant %float 1.17549435e-38
%i0 = OpConstant %int 0
%i1 = OpConstant %int 1
%iabs = OpConstant %int 2147483647
%isign = OpConstant %int -2147483648
%u7f7f = OpConstant %uint 2139095039
%u008 = OpConstant %uint 8388608
%main = OpFunction %void None %fn
%l = OpLabel
%v = OpLoad %v4float %in
%a = OpCompositeExtract %float %v 0
%ab = OpBitcast %int %a
%b = OpCompositeExtract %float %v 1
%fa = OpExtInst %float %glsl FAbs %a
%lt = OpFOrdLessThan %bool %fa %fmin
%fl = OpSelect %float %lt %f0 %a
%fb = OpExtInst %float %glsl FAbs %b
%ltb = OpFOrdLessThan %bool %fb %fmin
%flb = OpSelect %float %ltb %f0 %b
%c1 = OpFOrdLessThan %bool %flb %f0
%c2 = OpFUnordEqual %bool %f0 %flb
%c3 = OpFOrdGreaterThan %bool %flb %f2
%c4 = OpIsNan %bool %flb
%c14 = OpLogicalOr %bool %c1 %c4
%c12 = OpLogicalOr %bool %c14 %c2
%c = OpLogicalOr %bool %c12 %c3
%cs = OpSelect %float %c %a %b
%x0 = OpFAdd %float %fl %cs
%xs = OpShiftLeftLogical %int %ab %i1
%xz = OpIEqual %bool %xs %i0
%mx = OpExtInst %float %glsl FMax %f0 %a
%mxb = OpBitcast %int %mx
%mxs = OpSelect %int %xz %i0 %mxb
%mxf = OpBitcast %float %mxs
%x = OpFAdd %float %x0 %mxf
%bb = OpBitcast %int %b
%or = OpBitwiseOr %int %ab %bb
%sh = OpShiftLeftLogical %int %or %i1
%bz = OpIEqual %bool %sh %i0
%mn = OpExtInst %float %glsl NMin %a %b
%orf = OpBitcast %float %or
%min = OpSelect %float %bz %orf %mn
%p = OpFMul %float %a %b
%pb = OpBitcast %int %p
%pa = OpBitwiseAnd %int %pb %iabs
%pm = OpISub %int %pa %i1
%pmu = OpBitcast %uint %pm
%ok = OpULessThan %bool %pmu %u7f7f
%dn = OpISub %int %pb %i1
%rz = OpSelect %int %ok %dn %pb
%ra = OpBitwiseAnd %int %rz %iabs
%rau = OpBitcast %uint %ra
%tiny = OpULessThan %bool %rau %u008
%rs = OpBitwiseAnd %int %rz %isign
%ft = OpSelect %int %tiny %rs %rz
%res = OpBitcast %float %ft
%keep = OpSelect %int %bz %dn %pb
%kf = OpBitcast %float %keep
%o = OpCompositeConstruct %v4float %x %min %res %kf
OpStore %out %o
OpReturn
OpFunctionEnd
'''


@unittest.skipUnless(shutil.which('spirv-as') and shutil.which('spirv-val'), 'SPIRV-Tools not installed')
class PvrLean(unittest.TestCase):
    def module(self, text):
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / 'a.spvasm').write_text(text)
            subprocess.run(['spirv-as', '--target-env', 'spv1.3', str(Path(d) / 'a.spvasm'), '-o', str(Path(d) / 'a.spv')], check=True)
            return spv.Module((Path(d) / 'a.spv').read_bytes())

    def valid(self, m):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 'b.spv'; p.write_bytes(m.data())
            r = subprocess.run(['spirv-val', '--target-env', 'vulkan1.3', str(p)], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr)
            return subprocess.run(['spirv-dis', str(p)], capture_output=True, text=True).stdout if shutil.which('spirv-dis') else ''

    def test_pvr_lean(self):
        m = self.module(LEAN_PS)
        self.assertEqual(pvr.pvr_lean(m), 8)   # the minimum, max(0, a)'s folded form, the rounding and its flush; b's three compares and its isnan. a's flush and the look-alike stay
        text = self.valid(m)
        if text:
            sel = {x[2] for x in m.ins if x[0] & 0xffff == spv.OP_SELECT}
            self.assertFalse([x for x in m.ins if 180 <= x[0] & 0xffff <= 191 and sel & set(x[3:])])   # no compare reads a flush any more
            self.assertRegex(text, r'OpFOrdLessThanEqual %bool %27 %float_n1_17549435en38')   # flush(b) < 0 → b <= -2^-126
            self.assertRegex(text, r'OpFUnordLessThan %bool %31 %float_1_17549435en38')   # 0 == flush(b), unordered → |b| < 2^-126, unordered
            self.assertRegex(text, r'OpFOrdGreaterThan %bool %27 %float_2')   # flush(b) > 2 → b > 2
            self.assertNotIn('OpULessThan', text)
            self.assertIn('NMin', text)
            self.assertEqual(text.count('OpISub'), 1)   # the look-alike's r - 1
        self.assertEqual(pvr.pvr_lean(m), 0)

    def test_rules_one_by_one(self):
        counts = {r: pvr.pvr_lean(self.module(LEAN_PS), {r}) for r in pvr.RULES}
        self.assertEqual(counts, {'round': 1, 'flush': 1, 'ftzcmp': 4, 'minmax': 2})   # together the 8 of test_pvr_lean
        self.assertEqual(pvr.rules_of('1'), set(pvr.RULES)); self.assertEqual(pvr.rules_of('0'), set()); self.assertEqual(pvr.rules_of('round, minmax'), {'round', 'minmax'})
        self.assertRaises(ValueError, pvr.rules_of, 'rund')

    def test_ftzvar_opt_in(self):
        """flush(a) > flush(b)-style compares of two variables: untouched by 1 (exact rules only), both operands unflushed with ftzvar"""
        text = LEAN_PS.replace('%c3 = OpFOrdGreaterThan %bool %flb %f2', '%c3 = OpFOrdGreaterThan %bool %flb %fl')
        self.assertEqual(pvr.rules_of('1'), set(pvr.RULES)); self.assertEqual(pvr.rules_of('1,ftzvar'), set(pvr.RULES) | {'ftzvar'})
        m = self.module(text); pvr.pvr_lean(m, pvr.rules_of('1'))
        sel = {x[2] for x in m.ins if x[0] & 0xffff == spv.OP_SELECT}
        self.assertTrue([x for x in m.ins if x[0] & 0xffff == 186 and sel & set(x[3:])])   # the variable compare still reads the flushes
        m = self.module(text); pvr.pvr_lean(m, pvr.rules_of('1,ftzvar')); self.valid(m)
        sel = {x[2] for x in m.ins if x[0] & 0xffff == spv.OP_SELECT}
        self.assertFalse([x for x in m.ins if 180 <= x[0] & 0xffff <= 191 and sel & set(x[3:])])

    def test_ftz_vs_zero_exact(self):
        """FTZ_VS_ZERO against flush itself, on zeros, denormals, normals, infinities and NaN of both signs"""
        import math, struct
        f = lambda bits: struct.unpack('<f', struct.pack('<I', bits))[0]
        minn, nminn = f(pvr.MINN), f(pvr.NEG_MINN)
        vals = [f(b) for b in (0, 0x80000000, 1, 0x80000001, 0x007fffff, 0x807fffff, 0x00800000, 0x80800000, 0x3f800000, 0xbf800000, 0x7f800000, 0xff800000, 0x7fc00000)]
        cmp = [lambda a, b: a == b, lambda a, b: a != b, lambda a, b: a < b, lambda a, b: a > b, lambda a, b: a <= b, lambda a, b: a >= b]
        for k, (kind, on_abs, bound) in pvr.FTZ_VS_ZERO.items():
            for unord in (0, 1):
                for v in vals:
                    fl = 0.0 if abs(v) < minn else v
                    want = (math.isnan(fl) and bool(unord)) or (not math.isnan(fl) and cmp[k](fl, 0.0))
                    x = abs(v) if on_abs else v
                    got = (math.isnan(x) and bool(unord)) or (not math.isnan(x) and cmp[kind](x, minn if bound == pvr.MINN else nminn))
                    self.assertEqual(got, want, (k, unord, v))
                    self.assertEqual(cmp[pvr.MIRROR[k]](fl, 0.0) if not math.isnan(fl) else True, cmp[k](0.0, fl) if not math.isnan(fl) else True)

    def test_flushed_two_loads(self):
        """FlushDenormal emitted across two separate OpLoads of the same Function var (without intervening store) is matched; with intervening store it stays"""
        text = '''OpCapability Shader
%glsl = OpExtInstImport "GLSL.std.450"
OpMemoryModel Logical GLSL450
OpEntryPoint Fragment %main "main" %in %out
OpExecutionMode %main OriginUpperLeft
OpDecorate %in Location 0
OpDecorate %out Location 0
%void = OpTypeVoid
%fn = OpTypeFunction %void
%float = OpTypeFloat 32
%bool = OpTypeBool
%pfn = OpTypePointer Function %float
%pin = OpTypePointer Input %float
%pout = OpTypePointer Output %float
%in = OpVariable %pin Input
%out = OpVariable %pout Output
%f0 = OpConstant %float 0
%f1 = OpConstant %float 1
%fmin = OpConstant %float 1.17549435e-38
%main = OpFunction %void None %fn
%l = OpLabel
%loc = OpVariable %pfn Function
%v = OpLoad %float %in
OpStore %loc %v
%ld1 = OpLoad %float %loc
%fa1 = OpExtInst %float %glsl FAbs %ld1
%lt1 = OpFOrdLessThan %bool %fa1 %fmin
%ld2 = OpLoad %float %loc
%fl1 = OpSelect %float %lt1 %f0 %ld2
%cmp1 = OpFOrdGreaterThan %bool %fl1 %f1
%ld3 = OpLoad %float %loc
%fa2 = OpExtInst %float %glsl FAbs %ld3
%lt2 = OpFOrdLessThan %bool %fa2 %fmin
OpStore %loc %f1
%ld4 = OpLoad %float %loc
%fl2 = OpSelect %float %lt2 %f0 %ld4
%cmp2 = OpFOrdGreaterThan %bool %fl2 %f1
%both = OpLogicalAnd %bool %cmp1 %cmp2
%res = OpSelect %float %both %f1 %f0
OpStore %out %res
OpReturn
OpFunctionEnd
'''
        m = self.module(text)
        self.assertEqual(pvr.pvr_lean(m, pvr.rules_of('1')), 1)
        out_txt = self.valid(m)
        self.assertEqual(out_txt.count('OpSelect'), 2)   # %fl2 (intervening store) and %res stay; %fl1 is gone

    def test_nogatherbias(self):
        """nogatherbias removes Adreno's +1/(size*512) gather bias and its dead OpImageQuerySizeLod/OpImage/OpLoad, untouched without nogatherbias"""
        text = '''OpCapability Shader
OpCapability ImageQuery
%glsl = OpExtInstImport "GLSL.std.450"
OpMemoryModel Logical GLSL450
OpEntryPoint Fragment %main "main" %uv %out
OpExecutionMode %main OriginUpperLeft
OpDecorate %uv Location 0
OpDecorate %out Location 0
OpDecorate %tex DescriptorSet 0
OpDecorate %tex Binding 0
%void = OpTypeVoid
%fn = OpTypeFunction %void
%float = OpTypeFloat 32
%int = OpTypeInt 32 1
%v2int = OpTypeVector %int 2
%v2float = OpTypeVector %float 2
%v4float = OpTypeVector %float 4
%img = OpTypeImage %float 2D 0 0 0 1 Unknown
%simg = OpTypeSampledImage %img
%ptex = OpTypePointer UniformConstant %simg
%pin = OpTypePointer Input %v2float
%pout = OpTypePointer Output %v4float
%tex = OpVariable %ptex UniformConstant
%uv = OpVariable %pin Input
%out = OpVariable %pout Output
%i0 = OpConstant %int 0
%f1 = OpConstant %float 1
%f512 = OpConstant %float 512
%main = OpFunction %void None %fn
%l = OpLabel
%c = OpLoad %v2float %uv
%cx = OpCompositeExtract %float %c 0
%cy = OpCompositeExtract %float %c 1
%t1 = OpLoad %simg %tex
%im1 = OpImage %img %t1
%sz1 = OpImageQuerySizeLod %v2int %im1 %i0
%sx = OpCompositeExtract %int %sz1 0
%fsx = OpConvertSToF %float %sx
%scx = OpFMul %float %fsx %f512
%bx = OpFDiv %float %f1 %scx
%ux = OpFAdd %float %cx %bx
%coord = OpCompositeConstruct %v2float %ux %cy
%t2 = OpLoad %simg %tex
%g = OpImageGather %v4float %t2 %coord %i0
OpStore %out %g
OpReturn
OpFunctionEnd
'''
        m0 = self.module(text)
        self.assertEqual(pvr.pvr_lean(m0, pvr.rules_of('1')), 0)
        m1 = self.module(text)
        self.assertEqual(pvr.pvr_lean(m1, pvr.rules_of('1,nogatherbias')), 1)
        out_txt = self.valid(m1)
        self.assertNotIn('OpImageQuerySizeLod', out_txt)
        self.assertNotIn('OpFDiv', out_txt)
        self.assertNotIn('OpFAdd', out_txt)


class PvrLeanPure(unittest.TestCase):
    """Pure-Python checks of rules_of, FTZ_VS_ZERO truth table, and binary pvr_lean rewrite (run without SPIRV-Tools)."""

    def test_rules_and_ftz_table(self):
        import math, struct
        self.assertEqual(pvr.rules_of('1'), set(pvr.RULES))
        self.assertEqual(pvr.rules_of('0'), set())
        self.assertEqual(pvr.rules_of('1,nogatherbias,ftzvar'), set(pvr.RULES) | {'nogatherbias', 'ftzvar'})
        self.assertRaises(ValueError, pvr.rules_of, 'bad_rule')
        f = lambda bits: struct.unpack('<f', struct.pack('<I', bits))[0]
        minn, nminn = f(pvr.MINN), f(pvr.NEG_MINN)
        vals = [f(b) for b in (0, 0x80000000, 1, 0x80000001, 0x007fffff, 0x807fffff, 0x00800000, 0x80800000, 0x3f800000, 0xbf800000, 0x7f800000, 0xff800000, 0x7fc00000)]
        cmp_ops = [lambda a, b: a == b, lambda a, b: a != b, lambda a, b: a < b, lambda a, b: a > b, lambda a, b: a <= b, lambda a, b: a >= b]
        for k, (kind, on_abs, bound) in pvr.FTZ_VS_ZERO.items():
            for unord in (0, 1):
                for v in vals:
                    fl = 0.0 if abs(v) < minn else v
                    want = (math.isnan(fl) and bool(unord)) or (not math.isnan(fl) and cmp_ops[k](fl, 0.0))
                    x = abs(v) if on_abs else v
                    got = (math.isnan(x) and bool(unord)) or (not math.isnan(x) and cmp_ops[kind](x, minn if bound == pvr.MINN else nminn))
                    self.assertEqual(got, want, (k, unord, v))

    def test_binary_pvr_lean(self):
        import struct
        words = [
            0x07230203, 0x00010300, 0, 58, 0,
            2 << 16 | 17, 1,
            6 << 16 | 11, 1, 0x534c4c47, 0x6474732e, 0x3035342e, 0,
            3 << 16 | 14, 0, 1,
            5 << 16 | 15, 4, 2, 0x6e69616d, 0,
            3 << 16 | 16, 2, 7,
            2 << 16 | 19, 3,
            3 << 16 | 33, 4, 3,
            3 << 16 | 22, 5, 32,
            4 << 16 | 21, 6, 32, 0,
            4 << 16 | 21, 7, 32, 1,
            2 << 16 | 20, 8,
            4 << 16 | 23, 9, 5, 4,
            4 << 16 | 32, 10, 1, 9,
            4 << 16 | 32, 11, 3, 9,
            4 << 16 | 59, 10, 12, 1,
            4 << 16 | 59, 11, 13, 3,
            4 << 16 | 43, 5, 14, 0,
            4 << 16 | 43, 5, 15, 0x00800000,
            4 << 16 | 43, 7, 16, 0,
            4 << 16 | 43, 7, 17, 1,
            4 << 16 | 43, 7, 18, 0x7fffffff,
            4 << 16 | 43, 7, 19, 0x80000000,
            4 << 16 | 43, 6, 20, 0x7f7fffff,
            4 << 16 | 43, 6, 21, 0x00800000,
            5 << 16 | 54, 3, 2, 0, 4,
            2 << 16 | 248, 22,
            4 << 16 | 61, 9, 23, 12,
            5 << 16 | 81, 5, 24, 23, 0,
            4 << 16 | 124, 7, 25, 24,
            5 << 16 | 81, 5, 26, 23, 1,
            6 << 16 | 12, 5, 28, 1, 4, 26,
            5 << 16 | 184, 8, 29, 28, 15,
            6 << 16 | 169, 5, 30, 29, 14, 26,
            5 << 16 | 184, 8, 31, 30, 14,
            4 << 16 | 156, 8, 32, 30,
            5 << 16 | 166, 8, 33, 31, 32,
            6 << 16 | 169, 5, 34, 33, 24, 26,
            5 << 16 | 196, 7, 35, 25, 17,
            5 << 16 | 170, 8, 36, 35, 16,
            7 << 16 | 12, 5, 37, 1, 40, 14, 24,
            4 << 16 | 124, 7, 38, 37,
            6 << 16 | 169, 7, 39, 36, 16, 38,
            4 << 16 | 124, 5, 40, 39,
            5 << 16 | 133, 5, 41, 24, 26,
            4 << 16 | 124, 7, 42, 41,
            5 << 16 | 199, 7, 43, 42, 18,
            5 << 16 | 130, 7, 44, 43, 17,
            4 << 16 | 124, 6, 45, 44,
            5 << 16 | 176, 8, 46, 45, 20,
            5 << 16 | 130, 7, 47, 42, 17,
            6 << 16 | 169, 7, 48, 46, 47, 42,
            5 << 16 | 199, 7, 49, 48, 18,
            4 << 16 | 124, 6, 50, 49,
            5 << 16 | 176, 8, 51, 50, 21,
            5 << 16 | 199, 7, 52, 48, 19,
            6 << 16 | 169, 7, 53, 51, 52, 48,
            6 << 16 | 169, 7, 54, 36, 47, 42,
            4 << 16 | 124, 5, 55, 53,
            4 << 16 | 124, 5, 56, 54,
            7 << 16 | 80, 9, 57, 34, 40, 55, 56,
            3 << 16 | 62, 13, 57,
            1 << 16 | 253,
            1 << 16 | 56,
        ]
        m = spv.Module(struct.pack('<%dI' % len(words), *words))
        self.assertEqual(pvr.pvr_lean(m), 5)
        self.assertEqual(sum(1 for x in m.ins if x[0] & 0xffff == spv.OP_SELECT), 2)
        self.assertEqual(sum(1 for x in m.ins if x[0] & 0xffff == pvr.OP_ULESS_THAN), 0)
        self.assertEqual(pvr.pvr_lean(m), 0)

    def test_binary_ubo_vec4_const_row(self):
        import struct
        words = [
            0x07230203, 0x00010300, 0, 29, 0,
            2 << 16 | 17, 1,
            3 << 16 | 14, 0, 1,
            6 << 16 | 15, 4, 2, 0x6e69616d, 0, 19,
            3 << 16 | 16, 2, 7,
            4 << 16 | 71, 11, 6, 16,
            5 << 16 | 72, 12, 0, 35, 0,
            3 << 16 | 71, 12, 2,
            4 << 16 | 71, 17, 34, 0,
            4 << 16 | 71, 17, 33, 0,
            4 << 16 | 71, 19, 30, 0,
            2 << 16 | 19, 3,
            3 << 16 | 33, 3, 4,
            3 << 16 | 22, 5, 32,
            4 << 16 | 21, 6, 32, 0,
            4 << 16 | 23, 8, 5, 4,
            4 << 16 | 43, 6, 9, 8,
            4 << 16 | 43, 6, 10, 0,
            4 << 16 | 43, 6, 20, 1,
            4 << 16 | 28, 11, 8, 9,
            3 << 16 | 30, 12, 11,
            4 << 16 | 32, 13, 2, 12,
            4 << 16 | 32, 14, 2, 5,
            4 << 16 | 32, 15, 3, 8,
            4 << 16 | 59, 13, 17, 2,
            4 << 16 | 59, 15, 19, 3,
            5 << 16 | 54, 3, 2, 0, 4,
            2 << 16 | 248, 21,
            7 << 16 | 65, 14, 22, 17, 10, 20, 10,
            4 << 16 | 61, 5, 23, 22,
            7 << 16 | 65, 14, 24, 17, 10, 20, 20,
            4 << 16 | 61, 5, 25, 24,
            7 << 16 | 65, 14, 26, 17, 10, 10, 10,
            4 << 16 | 61, 5, 27, 26,
            7 << 16 | 80, 8, 28, 23, 25, 27, 27,
            3 << 16 | 62, 19, 28,
            1 << 16 | 253,
            1 << 16 | 56,
        ]
        m = spv.Module(struct.pack('<%dI' % len(words), *words))
        self.assertEqual(pvr.pvr_ubo_vec4(m), 2)
        self.assertEqual(sum(1 for x in m.ins if x[0] & 0xffff == spv.OP_LOAD and x[1] == 8), 1)
        self.assertEqual(sum(1 for x in m.ins if x[0] & 0xffff == spv.OP_LOAD and x[1] == 5), 1)
        self.assertEqual(pvr.pvr_ubo_vec4(m), 0)


if __name__ == '__main__':
    unittest.main()

