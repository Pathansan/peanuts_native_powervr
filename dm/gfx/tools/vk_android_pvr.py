"""The PowerVR path of the Android Vulkan shader library (Pixel 10 Pro XL, DXT-48): rewrites of the translator's SPIR-V that a PowerVR profile turns on
(game.tsv shader_pvr_lean 1). Its own file so upstream merges of vk_android_spv.py and the translator leave it alone; vk_android_build.py calls pvr_lean after
scale_identity, and this file is one of its VK_FILES (a change builds the library again).

Every rule, its PC measurement and its image risk: bcdec/PVR-UEBERSETZER-2026-12-09.md. Driver facts the rules lean on (vkjson of the Pixel, December 2026):
shaderDenormFlushToZeroFloat32 0, shaderDenormPreserveFloat32 0 (OpExecutionMode DenormFlushToZero is not allowed), shaderSignedZeroInfNanPreserveFloat32 1."""
import collections

from vk_android_spv import (OP_ACCESS_CHAIN, OP_IN_BOUNDS_ACCESS_CHAIN, OP_LOAD, OP_STORE, OP_TYPE_POINTER, OP_TYPE_ARRAY, OP_TYPE_STRUCT, OP_TYPE_VECTOR, SC_UNIFORM, SC_INPUT, SC_FUNCTION, SC_PRIVATE, SC_PUSH_CONSTANT, OP_BITCAST, OP_COMPOSITE_EXTRACT, OP_COPY_OBJECT, OP_DECORATE, OP_ENTRY_POINT, OP_EXT_INST, OP_EXT_INST_IMPORT, OP_FADD, OP_FMUL,
                            OP_FUNCTION, OP_FUNCTION_END, OP_LABEL, OP_MEMBER_DECORATE, OP_NAME, OP_SELECT, NO_RESULT_OPS, _remap_operands, string_at)

# the opcodes pvr_lean reads, and the pure ones its dead-code sweep may drop (no side effect, a result id at [2])
OP_FNEGATE, OP_IADD, OP_ISUB, OP_LOGICAL_OR, OP_LOGICAL_AND, OP_IEQUAL, OP_ULESS_THAN, OP_FORD_LESS_THAN = 127, 128, 130, 166, 167, 170, 176, 184
OP_SHIFT_LEFT_LOGICAL, OP_BITWISE_OR, OP_BITWISE_XOR, OP_BITWISE_AND = 196, 197, 198, 199
OP_IS_NAN, OP_CONVERT_STOF, OP_CONVERT_UTOF, OP_FDIV = 156, 111, 112, 136
OP_IMAGE, OP_IMAGE_QUERY_SIZE_LOD, OP_FUNCTION_CALL = 100, 103, 57
OP_FCMP_FIRST, OP_FCMP_LAST = 180, 191   # FOrdEqual … FUnordGreaterThanEqual: (op - 180) // 2 is ==, !=, <, >, <=, >=; odd is unordered
LEAN_PURE = {OP_COMPOSITE_EXTRACT, 80, OP_CONVERT_STOF, OP_CONVERT_UTOF, OP_BITCAST, 126, OP_FNEGATE, OP_IADD, OP_FADD, OP_ISUB, 131, 132, OP_FMUL, OP_FDIV, *range(164, 201), OP_SELECT, OP_COPY_OBJECT}
GLSL_FABS = 4
GLSL_MINMAX = {37, 40, 79, 80}   # FMin, FMax, NMin, NMax
MINN, NEG_MINN, ONE_F32, GATHER_SCALE_F32 = 0x00800000, 0x80800000, 0x3f800000, 0x44000000   # 2^-126, -2^-126, 1.0f, 512.0f
EQ, NE, LT, GT, LE, GE = range(6)
# flush(v) <cmp> 0 for FlushDenormal's flush(v) = |v| < MINN ? 0 : v, as a compare of v itself: (kind, on |v|, constant). Exact for every v (NaN too: the
# unordered bit is kept), so no select is needed. flush(v) < 0 ⇔ v <= -MINN, flush(v) <= 0 ⇔ v < MINN, and so on.
FTZ_VS_ZERO = {EQ: (LT, True, MINN), NE: (GE, True, MINN), LT: (LE, False, NEG_MINN), GT: (GE, False, MINN), LE: (LT, False, MINN), GE: (GT, False, NEG_MINN)}
MIRROR = {EQ: EQ, NE: NE, LT: GT, GT: LT, LE: GE, GE: LE}   # 0 <cmp> x ⇔ x <MIRROR[cmp]> 0


RULES = ('round', 'flush', 'ftzcmp', 'minmax')   # 1 … 4 below; game.tsv shader_pvr_lean 1 is all of them, or a comma list of these names
OPT_IN = ('ftzvar', 'nanminmax', 'ubovec4', 'ssbovec4', 'nogatherbias')   # not exact / target-specific: only by name (bcdec PVR-UEBERSETZER-2026-12-09)


def rules_of(value):
    """shader_pvr_lean's value → the set of rules ('0' or empty: none)"""
    r = {w.strip() for w in value.split(',') if w.strip() not in ('', '0')}
    if '1' in r: r = (r - {'1'}) | set(RULES)
    if r - set(RULES + OPT_IN): raise ValueError(f'shader_pvr_lean: unknown rules {sorted(r - set(RULES + OPT_IN))}, known {RULES + OPT_IN}')
    return r


def pvr_lean(m, rules=RULES):
    """The Switch-exact float rules the translator gained with upstream's 389 commits (December 2026, dm/third_party/ryujinx InstEmitAluHelper.cs) made cheap
    for a PowerVR profile (game.tsv shader_pvr_lean). They were written for Metal; on the DXT-48 their selects and bit tests made Ocarina's terrain pixel shader
    35a02875 50 % longer and its register peak 127 → 137 (pvrdis, the phone's pipeline cache). Each match is exact on the helper's constants:
    1. FPRoundDirected (FADD / FMUL / FFMA .RZ .RM .RP): the nearest result r, moved one ULP by selects whose condition tests "finite and not zero" (an unsigned
       compare with 0x7f7fffff) → r, rounded to nearest as before the merge
    2. FPFlushSigned (the arithmetic's .FTZ with a directed mode): |v| < 2^-126 (bits) ? sign(v) : v → v
    3. FlushDenormal (FSET / FSETP .FTZ): |v| < 1.17549435e-38 ? 0 : v stays where its value is used, but a float compare of it with 0 becomes the same compare
       of v (FTZ_VS_ZERO), one with a normal nonzero constant and OpIsNan read v: exact, so Mario Kart World's 1 / sum NaN the helper fixed stays fixed
    4. FPMinMax (FMNMX's -0 below +0): (a | b) << 1 == 0 ? a | b (or a & b) : min (max) → min (max); against a constant ±0 the translator folds the OR:
       x << 1 == 0 ? ±0 : min (max)(±0, x) → min (max)
    Rules 1, 2 and 4 replace the select by the value it started from (OpCopyObject, or OpBitcast to the select's type). Then the pure instructions left unused
    are removed (and their names and decorations). → selects replaced + compares rewritten"""
    defs, tys, n, body = {}, {}, 0, False
    pos, blk_of, blk_writes, root, cur_blk = {}, {}, collections.defaultdict(list), {}, None
    for idx, x in enumerate(m.ins):
        op = x[0] & 0xffff
        if op == OP_FUNCTION: body = True; cur_blk = None
        elif op == OP_FUNCTION_END: body = False; cur_blk = None
        elif op == OP_LABEL: cur_blk = x[1]
        elif body and op not in NO_RESULT_OPS and len(x) > 2:
            tys[x[2]] = x[1]; pos[x[2]] = idx; blk_of[x[2]] = cur_blk   # [opcode, result type, result, ...]
        if op in (OP_ACCESS_CHAIN, OP_IN_BOUNDS_ACCESS_CHAIN, OP_COPY_OBJECT) and len(x) > 3:
            root[x[2]] = root.get(x[3], x[3])
        if body and cur_blk is not None:
            if op == OP_STORE: blk_writes[cur_blk].append((idx, root.get(x[1], x[1])))
            elif op == OP_FUNCTION_CALL or OP_ATOMIC_FIRST <= op <= OP_ATOMIC_LAST or op in (OP_IMAGE_WRITE, 224, 225):
                blk_writes[cur_blk].append((idx, None))
        if (op in LEAN_PURE or op in (OP_EXT_INST, OP_LOAD, OP_ACCESS_CHAIN, OP_IN_BOUNDS_ACCESS_CHAIN, OP_IMAGE, OP_IMAGE_QUERY_SIZE_LOD)) and len(x) > 3:
            defs[x[2]] = x
    def ty(v): return tys.get(v) or (m.consts[v][0] if v in m.consts else None)
    def strip(v):   # through bitcasts and copies
        while v in defs and defs[v][0] & 0xffff in (OP_BITCAST, OP_COPY_OBJECT): v = defs[v][3]
        return v
    def is_op(v, op): return v in defs and defs[v][0] & 0xffff == op
    def cval(v): v = strip(v); return m.consts[v][1][0] if v in m.consts and len(m.consts[v][1]) == 1 else None
    def same_val(u, v):   # identical SSA id, or two safe OpLoads of the same pointer / access chain in one block
        su, sv = strip(u), strip(v)
        if su == sv: return True
        if not (is_op(su, OP_LOAD) and is_op(sv, OP_LOAD) and len(defs[su]) == 4 and len(defs[sv]) == 4): return False
        bu, bv = blk_of.get(su), blk_of.get(sv)
        if bu is None or bu != bv: return False
        p1, p2 = defs[su][3], defs[sv][3]
        if p1 != p2:
            a1, a2 = defs.get(p1), defs.get(p2)
            if not (a1 and a2 and a1[0] & 0xffff in (OP_ACCESS_CHAIN, OP_IN_BOUNDS_ACCESS_CHAIN) and a2[0] & 0xffff in (OP_ACCESS_CHAIN, OP_IN_BOUNDS_ACCESS_CHAIN) and a1[3:] == a2[3:]):
                return False
        var = root.get(p1, p1)
        sc = m.vars.get(var, (None, None))[1]
        if sc in (SC_UNIFORM, SC_PUSH_CONSTANT, SC_INPUT): return True
        if sc not in (SC_FUNCTION, SC_PRIVATE): return False
        lo, hi = min(pos[su], pos[sv]), max(pos[su], pos[sv])
        return not any(lo < wi < hi and (wr is None or wr == var) for wi, wr in blk_writes.get(bu, ()))
    def has_marker(v, depth=0):   # a condition built on FPRoundDirected's "finite and not zero" test: (bits & 0x7fffffff) - 1 <u 0x7f7fffff
        v = strip(v)
        if v not in defs or depth > 6: return False
        if is_op(v, OP_ULESS_THAN) and cval(defs[v][4]) == 0x7f7fffff: return True
        return defs[v][0] & 0xffff in (OP_LOGICAL_AND, OP_LOGICAL_OR, OP_BITWISE_AND, OP_BITWISE_OR) and any(has_marker(o, depth + 1) for o in defs[v][3:5])
    def rounded(v, depth=0):   # FPRoundDirected's result tree → (r, marked), or None: leaves r, r - 1, r + 1 and -0's bits, selects between them
        v = strip(v)
        if v in defs and defs[v][0] & 0xffff in (OP_ISUB, OP_IADD) and cval(defs[v][4]) == 1: return strip(defs[v][3]), False
        if depth < 4 and is_op(v, OP_SELECT):
            c, t, f = defs[v][3:6]
            sides = [None if cval(s) == 0x80000000 else rounded(s, depth + 1) or (strip(s), False) for s in (t, f)]
            rs = {s[0] for s in sides if s}
            if len(rs) == 1: return rs.pop(), has_marker(c) or any(s[1] for s in sides if s)
        return None
    def flushed(x):   # FlushDenormal's select → (v, its FAbs, the constant 2^-126), or None
        c, t, f = x[3:6]
        sc = strip(c)
        if is_op(sc, OP_FORD_LESS_THAN) and cval(defs[sc][4]) == MINN and cval(t) == 0 and ty(f) == x[1]:
            a = defs[sc][3]
            if is_op(a, OP_EXT_INST) and defs[a][4] == GLSL_FABS and same_val(defs[a][5], f): return f, a, defs[sc][4]
        return None
    def gather_bias(x):   # coord + 1.0 / (float(OpImageQuerySizeLod(img, 0).c) * 512.0) → (coord, bias_ids), or None
        for a, b in ((x[3], x[4]), (x[4], x[3])):
            sa = strip(a)
            if not (is_op(sa, OP_FDIV) and cval(defs[sa][3]) == ONE_F32): continue
            sb = strip(defs[sa][4])
            if not is_op(sb, OP_FMUL): continue
            m0, m1 = strip(defs[sb][3]), strip(defs[sb][4])
            flt = m0 if cval(m1) == GATHER_SCALE_F32 else (m1 if cval(m0) == GATHER_SCALE_F32 else None)
            if not (flt and flt in defs and defs[flt][0] & 0xffff in (OP_CONVERT_STOF, OP_CONVERT_UTOF)): continue
            ext = strip(defs[flt][3])
            if not is_op(ext, OP_COMPOSITE_EXTRACT): continue
            txq = strip(defs[ext][3])
            if not (is_op(txq, OP_IMAGE_QUERY_SIZE_LOD) and cval(defs[txq][4]) == 0): continue
            img = strip(defs[txq][3])
            ids = {txq}
            if is_op(img, OP_IMAGE):
                ids.add(img)
                ld = strip(defs[img][3])
                if is_op(ld, OP_LOAD): ids.add(ld)
            elif is_op(img, OP_LOAD): ids.add(img)
            if ty(b) == x[1]: return b, ids
        return None
    def source(x):   # the value a matched select stands for, or None
        c, t, f = x[3:6]
        sc, st, sf = strip(c), strip(t), strip(f)
        r = rounded(x[2])
        if 'round' in rules and r and r[1] and r[0] != x[2]: return r[0]                                                                     # 1
        if 'flush' in rules and is_op(sc, OP_ULESS_THAN) and cval(defs[sc][4]) == 0x00800000 and is_op(st, OP_BITWISE_AND) and cval(defs[st][4]) == 0x80000000:
            a = strip(defs[sc][3])
            if is_op(a, OP_BITWISE_AND) and cval(defs[a][4]) == 0x7fffffff and strip(defs[a][3]) == sf == strip(defs[st][3]): return f   # 2
        if 'minmax' in rules and is_op(sc, OP_IEQUAL) and cval(defs[sc][4]) == 0:
            s = strip(defs[sc][3])
            if is_op(s, OP_SHIFT_LEFT_LOGICAL) and cval(defs[s][4]) == 1:
                o = strip(defs[s][3])
                if is_op(o, OP_BITWISE_OR) and (st == o or is_op(st, OP_BITWISE_AND) and set(map(strip, defs[st][3:5])) == set(map(strip, defs[o][3:5]))): return f   # 4
                if cval(t) in (0, 0x80000000) and is_op(sf, OP_EXT_INST) and defs[sf][4] in GLSL_MINMAX and len(defs[sf]) == 7:   # 4 against ±0: the OR folded away
                    p, q = map(strip, defs[sf][5:7])
                    if {p, q} - {o} and all(cval(z) in (0, 0x80000000) for z in {p, q} - {o}) and o in (p, q): return f
        return None
    flush, bias_dead = {}, set()
    for x in m.ins:
        op = x[0] & 0xffff
        if 'nogatherbias' in rules and op == OP_FADD and len(x) == 5:
            gb = gather_bias(x)
            if gb:
                coord, ids = gb
                bias_dead.update(ids)
                x[:] = [4 << 16 | OP_COPY_OBJECT, x[1], x[2], coord]
                defs[x[2]] = x; n += 1
                continue
        if op != OP_SELECT or len(x) != 6: continue
        fl = ('ftzcmp' in rules or 'ftzvar' in rules) and flushed(x)
        if fl: flush[x[2]] = fl; continue
        v = source(x)
        if v is None or ty(v) is None: continue
        x[:] = [4 << 16 | (OP_COPY_OBJECT if ty(v) == x[1] else OP_BITCAST), x[1], x[2], v]
        defs[x[2]] = x; n += 1
    for x in [x for x in m.ins if 'ftzcmp' in rules and OP_FCMP_FIRST <= x[0] & 0xffff <= OP_FCMP_LAST and len(x) == 5 and (x[3] in flush) != (x[4] in flush)]:   # 3
        side = 3 if x[3] in flush else 4
        v, fabs, minn = flush[x[side]]
        k, unord, c = divmod((x[0] & 0xffff) - OP_FCMP_FIRST, 2)[0], (x[0] & 0xffff) & 1, cval(x[7 - side])
        if c in (0, 0x80000000):
            kind, on_abs, bound = FTZ_VS_ZERO[k if side == 3 else MIRROR[k]]
            x[:] = [x[0] & 0xffff0000 | OP_FCMP_FIRST + 2 * kind + unord, x[1], x[2], fabs if on_abs else v, minn if bound == MINN else m.add_const(ty(minn), NEG_MINN)]
        elif c is not None and 0 < c & 0x7fffffff < 0x7f800000 and c & 0x7fffffff >= MINN and ty(x[7 - side]) == ty(v): x[side] = v   # a normal constant: flush(v) and v compare alike
        else: continue
        n += 1
    for x in m.ins:   # 3: isnan(flush(v)) is isnan(v) (the unordered compares' NaN test)
        if 'ftzcmp' in rules and x[0] & 0xffff == OP_IS_NAN and len(x) == 4 and x[3] in flush: x[3] = flush[x[3]][0]; n += 1
    if 'ftzvar' in rules:   # 5 (opt-in, not exact): a compare of a flushed value with another variable reads the value unflushed, as before the merge.
        for x in m.ins:      # Differs only where a denormal meets ±0 or another denormal (FSET.FTZ.EQ a, b: true before, false now when a = 1e-40, b = 0)
            if OP_FCMP_FIRST <= x[0] & 0xffff <= OP_FCMP_LAST and len(x) == 5 and (x[3] in flush or x[4] in flush):
                for i in (3, 4):
                    if x[i] in flush: x[i] = flush[x[i]][0]
                n += 1
    if not n: return 0
    remap = {x[2]: x[3] for x in m.ins if x[0] & 0xffff == OP_COPY_OBJECT and x[2] in defs and ty(x[3]) == x[1]}   # the copies' users read the value itself
    for k in remap:
        while remap[k] in remap: remap[k] = remap[remap[k]]
    for x in m.ins:
        if x[0] & 0xffff not in (OP_NAME, OP_DECORATE, OP_MEMBER_DECORATE, OP_ENTRY_POINT): _remap_operands(x, remap)
    while True:   # dead pure instructions out (OpExtInst only GLSL.std.450's, all pure)
        glsl = {x[1] for x in m.ins if x[0] & 0xffff == OP_EXT_INST_IMPORT and string_at(x, 2)[0] == 'GLSL.std.450'}
        def droppable(x): op = x[0] & 0xffff; return len(x) > 3 and x[2] in tys and (op in LEAN_PURE or op == OP_EXT_INST and x[3] in glsl or x[2] in bias_dead)
        used = collections.Counter()
        for x in m.ins:   # every word may be an id (a literal equal to one only keeps an instruction); a droppable one's own result is not a use
            if x[0] & 0xffff not in (OP_NAME, OP_DECORATE): used.update(x[1:2] + x[3:] if droppable(x) else x[1:])
        dead = {x[2] for x in m.ins if droppable(x) and used[x[2]] == 0}
        if not dead: break
        m.ins = [x for x in m.ins if not (droppable(x) and x[2] in dead) and not ((x[0] & 0xffff) in (OP_NAME, OP_DECORATE) and x[1] in dead)]
    m.index()
    return n


OP_IMUL, OP_SHR_LOGICAL, OP_SHR_ARITH = 132, 194, 195


def pvr_ubo_vec4(m):
    """game.tsv shader_pvr_lean ubovec4: a constant buffer read with a computed index, which the translator emits a float at a time (Maxwell's LDC reads one word
    for free), read a vec4 row at a time. On the DXT-48 every such float is its own dma.ld of 4 bytes (pvrdis: Ocarina's skinning VS c34adddc, 96 of them for its
    bone rows), while the ISA loads 8 to 64 bytes at once. Ryujinx's form: word w = byte offset >> 2, read cb[w >> 2][w & 3]. When w = base + c with base a
    multiple of 4 (known trailing zeros: bone * 48 + 16 → base word bone * 12 + 4) and c >= 0 a constant, the loads of one block with the same base and c >> 2 read
    one row: one OpLoad of the vec4 before the first of them, and each float an OpCompositeExtract of component c & 3. Exact: every member's own row index has
    the same value, (base + c) >> 2 = (base >> 2) + (c >> 2), so the first member's index serves all.
    shortcut: a base near 2^32 (out of any constant buffer) could wrap differently; robust access is off on the Pixel anyway. → floats now read as vec4 parts"""
    defs, tz_memo = {}, {}
    for x in m.ins:
        op = x[0] & 0xffff
        if op in (OP_BITCAST, OP_COPY_OBJECT, OP_IADD, OP_ISUB, OP_IMUL, OP_SHIFT_LEFT_LOGICAL, OP_SHR_LOGICAL, OP_SHR_ARITH, OP_BITWISE_AND, OP_BITWISE_OR,
                  OP_ACCESS_CHAIN, OP_IN_BOUNDS_ACCESS_CHAIN) and len(x) > 3: defs[x[2]] = x
    def cval(v):
        c = m.consts.get(v)
        return c[1][0] if c and len(c[1]) == 1 and m.int_type(c[0]) and m.int_type(c[0])[0] == 32 else None
    def strip(v):
        while v in defs and defs[v][0] & 0xffff in (OP_BITCAST, OP_COPY_OBJECT): v = defs[v][3]
        return v
    def tz(v, d=0):   # trailing zero bits known of integer v
        if cval(v) is not None: k = cval(v); return 32 if k == 0 else (k & -k).bit_length() - 1
        if v in tz_memo: return tz_memo[v]
        x, r = defs.get(v), 0
        if x is not None and d < 64:
            op, a, b = x[0] & 0xffff, x[3], (x[4] if len(x) > 4 else None)
            if op in (OP_BITCAST, OP_COPY_OBJECT): r = tz(a, d + 1)
            elif op == OP_IMUL: r = tz(a, d + 1) + tz(b, d + 1)
            elif op == OP_SHIFT_LEFT_LOGICAL and cval(b) is not None: r = tz(a, d + 1) + cval(b)
            elif op in (OP_SHR_LOGICAL, OP_SHR_ARITH) and cval(b) is not None: r = max(tz(a, d + 1) - cval(b), 0)
            elif op in (OP_IADD, OP_ISUB, OP_BITWISE_OR): r = min(tz(a, d + 1), tz(b, d + 1))
            elif op == OP_BITWISE_AND: r = max(tz(a, d + 1), tz(b, d + 1))
        r = min(r, 32); tz_memo[v] = r; return r
    def split(v, d=0):   # v = base + c, c a constant >= 0; base an id or ('shr', id, k) for id >> k: (B + C) >> k = (B >> k) + (C >> k) when B's low k bits are 0
        v, c = strip(v), 0
        while v in defs and defs[v][0] & 0xffff == OP_IADD:
            a, b = defs[v][3], defs[v][4]
            if cval(b) is not None and cval(b) < 1 << 16: c += cval(b); v = strip(a)
            elif cval(a) is not None and cval(a) < 1 << 16: c += cval(a); v = strip(b)
            else: break
        x = defs.get(v)
        if d < 4 and x is not None and x[0] & 0xffff == OP_SHR_LOGICAL and cval(x[4]) is not None:
            k = cval(x[4]); b, cb = split(x[3], d + 1)
            if cb % (1 << k) == 0 and tzk(b) >= k: return ('shr', b, k), c + (cb >> k)
        return v, c
    def tzk(b): return max(tzk(b[1]) - b[2], 0) if isinstance(b, tuple) else tz(b)   # trailing zeros of a split base
    def row_of(var):   # constant buffer variable → its vec4 row type when it is {vec4 [N]}
        if m.vars.get(var, (0, None))[1] != SC_UNIFORM: return None
        st = m.pointee(m.vars[var][0])[1]
        if m.op(st) != OP_TYPE_STRUCT or len(m.types[st]) != 3 or m.op(m.types[st][2]) != OP_TYPE_ARRAY: return None
        row = m.types[m.types[st][2]][2]
        return row if m.op(row) == OP_TYPE_VECTOR and m.types[row][3] == 4 else None
    rows = {v: row_of(v) for v in m.vars}
    for r in set(filter(None, rows.values())): m.add_type(OP_TYPE_POINTER, SC_UNIFORM, r)   # declarations first: they shift m.ins
    groups, block = {}, None
    for i, x in enumerate(m.ins):
        op = x[0] & 0xffff
        if op == OP_LABEL: block = x[1]; continue
        if op != OP_LOAD or x[3] not in defs: continue
        ac = defs[x[3]]
        if ac[0] & 0xffff not in (OP_ACCESS_CHAIN, OP_IN_BOUNDS_ACCESS_CHAIN) or len(ac) != 7 or not rows.get(ac[3]) or cval(ac[4]) is None: continue
        rr, cr = strip(ac[5]), strip(ac[6])
        if cval(rr) is not None and cval(cr) is not None and 0 <= cval(cr) < 4:
            groups.setdefault((block, ac[3], ac[4], 'c', cval(rr)), []).append((i, cval(cr), rr))
            continue
        lo, hi = defs.get(cr), defs.get(rr)
        if not lo or not hi or lo[0] & 0xffff != OP_BITWISE_AND or hi[0] & 0xffff not in (OP_SHR_LOGICAL, OP_SHR_ARITH) or cval(hi[4]) != 2: continue
        if cval(lo[4]) == 3: wl = strip(lo[3])
        elif cval(lo[3]) == 3: wl = strip(lo[4])
        else: continue
        if wl != strip(hi[3]): continue
        base, c = split(wl)
        if tzk(base) < 2: continue
        groups.setdefault((block, ac[3], ac[4], base, c >> 2), []).append((i, c & 3, ac[5]))
    put, n = {}, 0
    for (_, var, i0, _, _), mem in groups.items():
        if len(mem) < 2: continue
        row = rows[var]; ptr = m.find_type(OP_TYPE_POINTER, SC_UNIFORM, row); a, v = m.new_id(), m.new_id()
        put[mem[0][0]] = [[6 << 16 | OP_ACCESS_CHAIN, ptr, a, var, i0, mem[0][2]], [4 << 16 | OP_LOAD, row, v, a]]
        for i, comp, _ in mem:
            x = m.ins[i]; m.ins[i] = [5 << 16 | OP_COMPOSITE_EXTRACT, x[1], x[2], v, comp]; n += 1
    for i in sorted(put, reverse=True): m.ins[i:i] = put[i]
    if n: m.index()
    return n


OP_ATOMIC_FIRST, OP_ATOMIC_LAST, OP_PHI, OP_LOOP_MERGE, OP_SELECTION_MERGE, OP_BRANCH, OP_BRANCH_CONDITIONAL, OP_NOT, OP_SNEGATE = 227, 242, 245, 246, 247, 249, 250, 200, 126
OP_TYPE_INT, OP_TYPE_FLOAT, OP_TYPE_BOOL, OP_TYPE_RUNTIME_ARRAY, OP_VARIABLE, OP_STORE, OP_IMAGE_WRITE, OP_PTR_ACCESS_CHAIN = 21, 22, 20, 29, 59, 62, 99, 67
SC_PRIVATE, SC_FUNCTION, SC_OUTPUT, SC_WORKGROUP, SC_STORAGE_BUFFER, SC_PUSH_CONSTANT = 6, 7, 3, 4, 12, 9
DEC_ARRAY_STRIDE, DEC_BLOCK, DEC_BUFFER_BLOCK, DEC_RESTRICT, DEC_OFFSET = 6, 2, 3, 19, 35
SEL_DONT_FLATTEN, M32 = 0x2, 0xffffffff


def pvr_ssbo_vec4(m):
    """game.tsv shader_pvr_lean ssbovec4: storage buffer words the translator reads one at a time (a uint[] block, word index (ptr + off - (ptr & ~63)) >> 2), read
    16 bytes at a time where the words are neighbours. On the DXT-48 every word is its own dma.ld (bcdec/material-shader: Ocarina's material PS reads its lights
    this way, 16 words per light). Members: loads in one block from the same buffer whose word index is the same expression E plus a constant (E compared through
    adds, subtracts, bit casts and loads of one constant buffer element, so the translator's repeated c0 loads count as one value). E's alignment is not known at
    build time (the game's pointer & 63), so at the first member: (w & 3) == 0 ? a uvec4 view of the same binding reads the rows (a row with one member stays a word
    load) : each word as before, at w + its offset; the members become phis. The condition only depends on E (for the light loop: constant buffer values and
    light * 96), so it is uniform across the lanes; DontFlatten keeps it a branch. Exact: the same words are read (row r component j is word 4r + j), and
    (E + c) >> 2 = ((E + c0) >> 2) + (c - c0) / 4 for c ≡ c0 mod 4. Only in modules that write no buffer or image (the loads move to the first member).
    Runs after place(): the view gets the buffer's final set and binding (two variables on one binding), and reflection never sees it.
    shortcut: a uvec4 row reads up to 3 words past the last member: OOB only at a buffer's very end (robust access is off on the Pixel); a word index near 2^32
    wraps differently. → member loads now read from a vec4 row"""
    vsc = {v: sc for v, (_, sc) in m.vars.items()}
    root, defs, tys, pure = {}, {}, {}, (OP_BITCAST, OP_COPY_OBJECT, OP_IADD, OP_ISUB, OP_IMUL, OP_SHIFT_LEFT_LOGICAL, OP_SHR_LOGICAL, OP_SHR_ARITH, OP_BITWISE_AND,
                                         OP_BITWISE_OR, OP_BITWISE_XOR, OP_NOT, OP_SNEGATE, OP_LOAD, OP_ACCESS_CHAIN, OP_IN_BOUNDS_ACCESS_CHAIN)
    for x in m.ins:
        op = x[0] & 0xffff
        if op in (OP_ACCESS_CHAIN, OP_IN_BOUNDS_ACCESS_CHAIN, OP_PTR_ACCESS_CHAIN, OP_COPY_OBJECT) and len(x) > 3: root[x[2]] = root.get(x[3], x[3])
        if op in pure and len(x) > 3: defs[x[2]] = x; tys[x[2]] = x[1]
    for x in m.ins:   # any buffer or image write: the loads may not move
        op = x[0] & 0xffff
        if op == OP_STORE and vsc.get(root.get(x[1], x[1])) not in (SC_FUNCTION, SC_PRIVATE, SC_OUTPUT, SC_WORKGROUP): return 0
        if OP_ATOMIC_FIRST <= op <= OP_ATOMIC_LAST or op == OP_IMAGE_WRITE: return 0
    def is32(t): x = m.types.get(t); return x is not None and x[0] & 0xffff in (OP_TYPE_INT, OP_TYPE_FLOAT) and x[2] == 32
    def ty(v): return tys.get(v) or (m.consts[v][0] if v in m.consts else None)
    def cval(v):
        c = m.consts.get(v)
        return c[1][0] if c and len(c[1]) == 1 and is32(c[0]) else None
    def words(var):   # a storage buffer {T[]} of 32-bit scalars T, stride 4 → T
        ptr, sc = m.vars[var]
        if sc not in (SC_UNIFORM, SC_STORAGE_BUFFER) or ptr not in m.types: return None
        st = m.pointee(ptr)[1]
        if m.op(st) != OP_TYPE_STRUCT or len(m.types[st]) != 3: return None
        if sc == SC_UNIFORM and DEC_BUFFER_BLOCK not in m.decos.get(st, {}): return None
        arr = m.types[st][2]
        if m.op(arr) != OP_TYPE_RUNTIME_ARRAY or m.decos.get(arr, {}).get(DEC_ARRAY_STRIDE) != [4] or not is32(m.types[arr][2]): return None
        return m.types[arr][2]
    def ubo(var):   # read-only for the whole invocation: a uniform block or push constants
        ptr, sc = m.vars[var]
        if sc == SC_PUSH_CONSTANT: return True
        return sc == SC_UNIFORM and ptr in m.types and DEC_BLOCK in m.decos.get(m.pointee(ptr)[1], {})
    elems = {v: e for v in m.vars if (e := words(v))}
    if not elems: return 0
    def strip(v):
        while v in defs and defs[v][0] & 0xffff in (OP_BITCAST, OP_COPY_OBJECT) and is32(defs[v][1]) and is32(ty(defs[v][3])): v = defs[v][3]
        return v
    cmemo, lmemo = {}, {}
    def canon(v, d=0):   # a hashable value equal for two ids only when their 32-bit values are equal
        v = strip(v)
        if v in cmemo: return cmemo[v]
        r, x = v, defs.get(v)
        if cval(v) is not None: r = ('k', cval(v))
        elif x is not None and d < 48 and is32(x[1]):
            op = x[0] & 0xffff
            if op in (OP_IADD, OP_ISUB): t, c = lin(v, d + 1); r = ('L', frozenset(t.items()), c)
            elif op in (OP_NOT, OP_SNEGATE): r = (op, canon(x[3], d + 1))
            elif op == OP_LOAD:
                p = defs.get(x[3])
                if p and p[0] & 0xffff in (OP_ACCESS_CHAIN, OP_IN_BOUNDS_ACCESS_CHAIN) and p[3] in m.vars and ubo(p[3]) and all(cval(i) is not None for i in p[4:]):
                    r = ('u', p[3], tuple(cval(i) for i in p[4:]))
            elif op not in (OP_BITCAST, OP_COPY_OBJECT, OP_ACCESS_CHAIN, OP_IN_BOUNDS_ACCESS_CHAIN): r = (op, canon(x[3], d + 1), canon(x[4], d + 1))
        cmemo[v] = r; return r
    def lin(v, d=0):   # v = sum of coefficient * term + constant, mod 2^32 → ({term: coefficient}, constant)
        v = strip(v)
        if v in lmemo: return lmemo[v]
        x = defs.get(v)
        if x is not None and d < 48 and x[0] & 0xffff in (OP_IADD, OP_ISUB) and is32(x[1]):
            (ta, ca), (tb, cb), s = lin(x[3], d + 1), lin(x[4], d + 1), 1 if x[0] & 0xffff == OP_IADD else -1
            t = dict(ta)
            for k, q in tb.items(): t[k] = (t.get(k, 0) + s * q) & M32
            r = ({k: q for k, q in t.items() if q}, (ca + s * cb) & M32)
        else:
            c = canon(v, d + 1)
            r = ({}, c[1]) if isinstance(c, tuple) and c[0] == 'k' else ({c: 1}, 0)
        lmemo[v] = r; return r
    def sgn(u): u &= M32; return u - (1 << 32) if u >> 31 else u
    # the families: (block, buffer, word index expression) → [(load, byte offset, its access chain)] in program order
    fams, block, loops, loads = {}, None, set(), {}
    for x in m.ins:
        op = x[0] & 0xffff
        if op == OP_LABEL: block = x[1]; continue
        if op == OP_LOOP_MERGE: loops.add(block)
        if op != OP_LOAD or len(x) != 4 or x[3] not in defs: continue
        ac = defs[x[3]]
        if ac[0] & 0xffff not in (OP_ACCESS_CHAIN, OP_IN_BOUNDS_ACCESS_CHAIN) or len(ac) != 6 or ac[3] not in elems or cval(ac[4]) != 0: continue
        if ac[5] not in tys or m.int_type(tys[ac[5]]) is None or not is32(tys[ac[5]]): continue
        s = defs.get(strip(ac[5]))
        if s is not None and s[0] & 0xffff == OP_SHR_LOGICAL and cval(s[4]) == 2: (t, c), kind = lin(s[3]), 'byte'
        else: (t, c), kind = lin(ac[5]), 'word'; c = c * 4 & M32
        if not t: continue   # a constant index: nothing to decide at run time (not seen in the translator's output)
        key = (block, ac[3], kind, frozenset(t.items()), c & 3)
        fams.setdefault(key, []).append((x[2], c, ac, x[1]))
    plans = []
    for key, mem in fams.items():
        if key[0] in loops or len(mem) < 3: continue   # a loop header keeps its OpLoopMerge last: not split
        rels = [sgn(c - mem[0][1]) // 4 for _, c, _, _ in mem]
        if max(rels) - min(rels) >= 64: continue
        rows = {}
        for r in rels: rows.setdefault(r >> 2, set()).add(r)
        if len(mem) - len(rows) < 2 or all(len(s) < 2 for s in rows.values()): continue
        plans.append((key, mem, rels, rows))
    if not plans: return 0
    # declarations first (they shift m.ins): the uvec4 views, the constants
    views = {}
    for var in sorted({k[1] for k, *_ in plans}):
        e, (ptr, sc) = elems[var], m.vars[var]
        v4 = m.add_type(OP_TYPE_VECTOR, e, 4)
        arr, st, pst, vv = m.new_id(), m.new_id(), m.new_id(), m.new_id()
        for x in ([3 << 16 | OP_TYPE_RUNTIME_ARRAY, arr, v4], [3 << 16 | OP_TYPE_STRUCT, st, arr], [4 << 16 | OP_TYPE_POINTER, pst, sc, st]): m._insert_decl(x); m.types[x[1]] = x
        m._insert_decl([4 << 16 | OP_VARIABLE, pst, vv, sc]); m.vars[vv] = (pst, sc)
        at = max(k for k, x in enumerate(m.ins) if x[0] & 0xffff in (OP_DECORATE, OP_MEMBER_DECORATE)) + 1
        own = [list(x) for x in m.ins if x[0] & 0xffff == OP_DECORATE and x[1] == var and x[2] != DEC_RESTRICT]
        for x in own: x[1] = vv
        m.ins[at:at] = [[4 << 16 | OP_DECORATE, arr, DEC_ARRAY_STRIDE, 16], [3 << 16 | OP_DECORATE, st, DEC_BUFFER_BLOCK if sc == SC_UNIFORM else DEC_BLOCK],
                        [5 << 16 | OP_MEMBER_DECORATE, st, 0, DEC_OFFSET, 0], *own]
        if m.header[1] >= 0x10400:   # SPIR-V 1.4: an entry point lists every global variable it uses
            for k, x in enumerate(m.ins):
                if x[0] & 0xffff == OP_ENTRY_POINT and var in x[3:]: m.ins[k] = x + [vv]; m.ins[k][0] = len(m.ins[k]) << 16 | OP_ENTRY_POINT
        views[var] = (v4, m.add_type(OP_TYPE_POINTER, sc, v4), vv)
    boolt = m.add_type(OP_TYPE_BOOL)
    emit, drop, n = {}, set(), 0
    for (_, var, *_), mem, rels, rows in plans:
        w = mem[0][2][5]; it = tys[w]; K = lambda c: m.add_const(it, c & M32)
        v4, pv4, vv = views[var]; e = elems[var]; zero, sptr = mem[0][2][4], mem[0][2][1]
        out = []
        def I(op, t, *a): i = m.new_id(); out.append([(len(a) + 3) << 16 | op, t, i, *a]); return i
        def word(r):   # the word at w + r, read alone
            return I(OP_LOAD, e, I(OP_ACCESS_CHAIN, sptr, var, zero, w if r == 0 else I(OP_IADD, it, w, K(r))))
        F, S, M = m.new_id(), m.new_id(), m.new_id()
        cnd = I(OP_IEQUAL, boolt, I(OP_BITWISE_AND, it, w, K(3)), K(0))
        out += [[3 << 16 | OP_SELECTION_MERGE, M, SEL_DONT_FLATTEN], [4 << 16 | OP_BRANCH_CONDITIONAL, cnd, F, S], [2 << 16 | OP_LABEL, F]]
        row0, fv, sv = I(OP_SHR_LOGICAL, it, w, K(2)), {}, {}
        for row, rs in sorted(rows.items()):
            if len(rs) == 1: r, = rs; fv[r] = word(r); continue
            v = I(OP_LOAD, v4, I(OP_ACCESS_CHAIN, pv4, vv, zero, row0 if row == 0 else I(OP_IADD, it, row0, K(row))))
            for r in sorted(rs): fv[r] = I(OP_COMPOSITE_EXTRACT, e, v, r & 3)
        out += [[2 << 16 | OP_BRANCH, M], [2 << 16 | OP_LABEL, S]]
        for r in sorted(set(rels)): sv[r] = word(r)
        out += [[2 << 16 | OP_BRANCH, M], [2 << 16 | OP_LABEL, M]]
        out += [[7 << 16 | OP_PHI, t, ld, fv[r], F, sv[r], S] for (ld, _, _, t), r in zip(mem, rels)]
        emit[mem[0][0]] = (out, M); drop.update(ld for ld, *_ in mem); n += len(mem)
    ins, last, block = [], {}, None
    for x in m.ins:
        op = x[0] & 0xffff
        if op == OP_LABEL: block = cur = x[1]
        if op == OP_LOAD and len(x) == 4 and x[2] in drop:
            if x[2] in emit: out, cur = emit[x[2]]; ins += out; last[block] = cur
            continue
        ins.append(x)
    for x in ins:   # the successors' phis name the block's last part as their parent
        if x[0] & 0xffff == OP_PHI:
            for k in range(4, len(x), 2): x[k] = last.get(x[k], x[k])
    m.ins = ins; m.index()
    return n

