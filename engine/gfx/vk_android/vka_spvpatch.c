// SPIR-V rewrites the replay makes at pipeline time (plain C, no Vulkan: unit-tested on the PC by engine/host/tests/t_android_spvpatch.c).
//
// vka_spv_vin_retype: vertex inputs fed integer formats. The translator declares every vertex input a vec4 of floats (the library's vin_types say float for all of
// Donkey Kong Bananza's 65,846 inputs) and a shader that uses one as integer bits bit-casts it. On Maxwell an attribute of an integer format (UINT8 … SINT32) puts the
// integer, widened by its own sign, into the 32-bit register the shader reads, so those bits are what the bit-cast must see (bone indices, packed data). Vulkan gives a float
// input only a float, normalized or scaled format, and a USCALED stand-in hands the shader the bits of 5.0 instead of 5. So for a pipeline whose integer attributes feed float
// inputs, the vertex module is rewritten: those inputs become uvec4 / ivec4 (Input variables of the integer vector type), and each load of one, or of a component through an
// access chain, is followed by an OpBitcast back to the float type the body expects. The bits are then Maxwell's, and the attribute keeps its own integer format.
// bit 16 + n of either mask (VKA_VIN_CVT) converts location n's loads to float (OpConvertUToF / OpConvertSToF) instead of bit-casting them: an integer read as float
// (NVN *_UI2F / *_I2F) fetched through its integer format where the driver's USCALED / SSCALED vertex formats are not used (vka_draw.c vin_format, DM_VK_VIN_SCALED_CVT).
#include "vka_spvpatch.h"
#include <stdlib.h>
#include <string.h>
#include <stdio.h>

enum { OpExtInst = 12, OpName = 5, OpMemberName = 6, OpEntryPoint = 15, OpTypeInt = 21, OpTypeFloat = 22, OpTypeVector = 23, OpTypePointer = 32, OpFunction = 54,
       OpVariable = 59, OpLoad = 61, OpAccessChain = 65, OpInBoundsAccessChain = 66, OpDecorate = 71, OpMemberDecorate = 72, OpConvertSToF = 111, OpConvertUToF = 112, OpBitcast = 124,
       OpDecorateId = 332, OpDecorateString = 5632, OpMemberDecorateString = 5633 };
enum { DecLocation = 30, SCInput = 1 };
enum { OpConstantFalse = 42, OpSpecConstantTrue = 48, OpSpecConstantFalse = 49, OpSpecConstant = 50, OpSpecConstantComposite = 51, OpSpecConstantOp = 52, DecSpecId = 1 };

// Words per case literal in OpSwitch: 2 when the selector is a 64-bit integer, 1 otherwise
static uint32_t spv_switch_words(const uint32_t *w, size_t nw, size_t first_fn, uint32_t sel, uint32_t t_u64, uint32_t t_i64) {
    if (!t_u64 && !t_i64) return 1;
    for (size_t j = 5; j < nw;) {
        uint32_t op = w[j] & 0xffff, len = w[j] >> 16;
        if (!len || j + len > nw) break;
        if ((j >= first_fn || op == 1u /* OpUndef */ || op == 43u /* OpConstant */ || op == 46u /* OpConstantNull */ || op == OpSpecConstant || op == OpSpecConstantOp)
            && op != OpFunction && op != OpVariable && len >= 3 && w[j + 2] == sel && (w[j + 1] == t_u64 || w[j + 1] == t_i64))
            return 2;
        j += len;
    }
    return 1;
}

// Whether operand word k (1..len-1) of a function-body instruction is a pure literal rather than an SSA id
static int spv_op_literal(uint32_t op, uint32_t k, const uint32_t *in, uint32_t sw) {
    switch (op) {
    case 8u: return k >= 2;                                              // OpLine
    case OpExtInst: return k == 4;                                       // OpExtInst instruction number
    case OpFunction: return k == 3;                                      // OpFunction FunctionControl
    case OpLoad: return k == 4 || (k == 5 && (in[4] & 2u));              // OpLoad MemoryOperands [, Aligned]
    case 62u: case 63u: return k == 3 || (k == 4 && (in[3] & 2u));       // OpStore, OpCopyMemory MemoryOperands [, Aligned]
    case 79u: return k >= 5;                                             // OpVectorShuffle component indices
    case 81u: return k >= 4;                                             // OpCompositeExtract indices
    case 82u: return k >= 5;                                             // OpCompositeInsert indices
    case 87u: case 88u: case 91u: case 92u: case 95u: case 98u:          // OpImage{Sample{,Proj}{Implicit,Explicit}Lod,Fetch,Read} ImageOperands
        return k == 5;
    case 89u: case 90u: case 93u: case 94u: case 96u: case 97u:          // OpImage{Sample{,Proj}Dref{Implicit,Explicit}Lod,{,Dref}Gather} ImageOperands
        return k == 6;
    case 99u: return k == 4;                                             // OpImageWrite ImageOperands
    case 246u: return k >= 3;                                            // OpLoopMerge LoopControl + parameters
    case 247u: return k == 2;                                            // OpSelectionMerge SelectionControl
    case 250u: return k >= 4;                                            // OpBranchConditional branch weights
    case 251u: return k >= 3 && ((k - 3) % (sw + 1)) < sw;               // OpSwitch case literals (sw words each)
    default: return 0;
    }
}

typedef struct { uint32_t *w; size_t n, cap; } vec_t;
static int put(vec_t *v, uint32_t x) {
    if (v->n == v->cap) { size_t c = v->cap ? 2 * v->cap : 4096; uint32_t *p = realloc(v->w, c * 4); if (!p) return 0; v->w = p; v->cap = c; }
    v->w[v->n++] = x; return 1;
}
static int put_n(vec_t *v, const uint32_t *x, size_t n) { for (size_t i = 0; i < n; i++) if (!put(v, x[i])) return 0; return 1; }

uint32_t *vka_spv_vin_retype(const uint32_t *w, size_t nw, uint32_t umask, uint32_t smask, size_t *out_nw, char *err, size_t errn) {
#define FAIL(...) do { snprintf(err, errn, __VA_ARGS__); goto fail; } while (0)
    uint32_t *cls = NULL; vec_t o = {0};   // cls[id]: 0 untouched, 1 a retyped input or a chain into one, as uint, 2 as int (bit 4: the id is a pointer to a vec4; bit 5: converted)
    uint32_t cvt = (umask | smask) >> 16; umask &= 0xffff; smask &= 0xffff;   // VKA_VIN_CVT
    if (nw < 5 || w[0] != 0x07230203) { snprintf(err, errn, "not SPIR-V"); return NULL; }
    uint32_t bound = w[3];
    if (!(cls = calloc(bound, 4))) { snprintf(err, errn, "out of memory"); return NULL; }
    if ((umask | smask) == 0 || (umask & smask)) FAIL("no input, or an input both uint and int");
    if (cvt & ~(umask | smask)) FAIL("inputs %#x converted but not retyped", cvt & ~(umask | smask));
    // Pass 1: locations, the types, the Input variables
    uint32_t *loc = calloc(bound, 4); if (!loc) FAIL("out of memory");
    for (uint32_t i = 0; i < bound; i++) loc[i] = ~0u;
    uint32_t t_f32 = 0, t_u32 = 0, t_i32 = 0, t_u64 = 0, t_i64 = 0, t_v4f = 0, t_v4u = 0, t_v4i = 0, p_in_v4f = 0;
    uint32_t p_in[2][2] = {{0}};   // [uint/int][scalar/vec4] Input pointers that exist
    size_t first_fn = nw;
    for (size_t i = 5; i < nw;) {
        uint32_t op = w[i] & 0xffff, len = w[i] >> 16;
        if (!len || i + len > nw) { free(loc); FAIL("bad instruction at word %zu", i); }
        if (op == OpDecorate && len >= 4 && w[i + 2] == DecLocation && w[i + 1] < bound) loc[w[i + 1]] = w[i + 3];
        else if (op == OpTypeFloat && len >= 3 && w[i + 2] == 32) t_f32 = w[i + 1];
        else if (op == OpTypeInt && len >= 4 && w[i + 2] == 32) { if (w[i + 3]) t_i32 = w[i + 1]; else t_u32 = w[i + 1]; }
        else if (op == OpTypeInt && len >= 4 && w[i + 2] == 64) { if (w[i + 3]) t_i64 = w[i + 1]; else t_u64 = w[i + 1]; }
        else if (op == OpTypeVector && len >= 4 && w[i + 3] == 4) {
            if (w[i + 2] == t_f32 && t_f32) t_v4f = w[i + 1]; else if (w[i + 2] == t_u32 && t_u32) t_v4u = w[i + 1]; else if (w[i + 2] == t_i32 && t_i32) t_v4i = w[i + 1]; }
        else if (op == OpTypePointer && len >= 4 && w[i + 2] == SCInput) {
            uint32_t t = w[i + 3];
            if (t == t_v4f && t) p_in_v4f = w[i + 1];
            for (int c = 0; c < 2; c++) { if (t == (c ? t_i32 : t_u32) && t) p_in[c][0] = w[i + 1]; if (t == (c ? t_v4i : t_v4u) && t) p_in[c][1] = w[i + 1]; }
        }
        else if (op == OpFunction && first_fn == nw) first_fn = i;
        i += len;
    }
    if (!t_f32 || !t_v4f || !p_in_v4f) { free(loc); FAIL("no vec4 float input type"); }
    // New ids for the types the module lacks
    uint32_t nb = bound;
    int need_c[2] = {(umask != 0), (smask != 0)};
    uint32_t t_s[2] = {t_u32, t_i32}, t_v[2] = {t_v4u, t_v4i};
    uint32_t mk_s[2] = {0}, mk_v[2] = {0}, mk_p[2][2] = {{0}};
    for (int c = 0; c < 2; c++) if (need_c[c]) {
        if (!t_s[c]) t_s[c] = mk_s[c] = nb++;
        if (!t_v[c]) t_v[c] = mk_v[c] = nb++;
        if (!p_in[c][0]) p_in[c][0] = mk_p[c][0] = nb++;
        if (!p_in[c][1]) p_in[c][1] = mk_p[c][1] = nb++;
    }
    // The input variables to retype: Location in a mask, type pointer-to-vec4-float
    uint32_t moved[32]; int nmoved = 0, found = 0;
    for (size_t i = 5; i < first_fn;) {
        uint32_t op = w[i] & 0xffff, len = w[i] >> 16;
        if (op == OpVariable && len >= 4 && w[i + 3] == SCInput && w[i + 2] < bound && w[i + 1] == p_in_v4f) {
            uint32_t id = w[i + 2], l = loc[id];
            if (l < 32 && ((umask | smask) >> l & 1)) { cls[id] = (umask >> l & 1 ? 1 : 2) | 16 | (cvt >> l & 1 ? 32 : 0); if (nmoved < 32) moved[nmoved++] = id; found |= 1u << l; }
        }
        i += len;
    }
    free(loc);
    if ((uint32_t)found != (umask | smask)) FAIL("inputs %#x are not vec4 float Input variables", (umask | smask) & ~(uint32_t)found);
    // Pass 2: copy, retyping. The globals up to the first function, minus the moved variables; then the new types and the variables; then the functions
    if (!put_n(&o, w, 5)) FAIL("out of memory");
    for (size_t i = 5; i < nw;) {
        uint32_t op = w[i] & 0xffff, len = w[i] >> 16; const uint32_t *in = w + i;
        if (i == first_fn) {
            for (int c = 0; c < 2; c++) if (need_c[c]) {
                if (mk_s[c]) { uint32_t x[4] = {4u << 16 | OpTypeInt, mk_s[c], 32, (uint32_t)c}; if (!put_n(&o, x, 4)) FAIL("out of memory"); }
                if (mk_v[c]) { uint32_t x[4] = {4u << 16 | OpTypeVector, mk_v[c], t_s[c], 4}; if (!put_n(&o, x, 4)) FAIL("out of memory"); }
                if (mk_p[c][0]) { uint32_t x[4] = {4u << 16 | OpTypePointer, mk_p[c][0], SCInput, t_s[c]}; if (!put_n(&o, x, 4)) FAIL("out of memory"); }
                if (mk_p[c][1]) { uint32_t x[4] = {4u << 16 | OpTypePointer, mk_p[c][1], SCInput, t_v[c]}; if (!put_n(&o, x, 4)) FAIL("out of memory"); }
            }
            for (int k = 0; k < nmoved; k++) { uint32_t x[4] = {4u << 16 | OpVariable, p_in[(cls[moved[k]] & 3) - 1][1], moved[k], SCInput}; if (!put_n(&o, x, 4)) FAIL("out of memory"); }
        }
        if (op == OpVariable && len >= 4 && w[i + 2] < bound && cls[w[i + 2]] && i < first_fn) { i += len; continue; }   // re-emitted above
        if ((op == OpAccessChain || op == OpInBoundsAccessChain) && len >= 4 && w[i + 3] < bound && cls[w[i + 3]]) {
            int c = (cls[w[i + 3]] & 3) - 1; uint32_t rt = w[i + 1], r = w[i + 2];
            // The chain's result: a component (pointer to float) or the vector itself (no index)
            if (r >= bound) FAIL("bad id");
            int vec = len == 4;
            if (!vec && len != 5) FAIL("an access chain of %u indexes into a retyped input", len - 4);
            (void)rt;
            cls[r] = (uint32_t)(c + 1) | (vec ? 16 : 0) | (cls[w[i + 3]] & 32);
            if (!put_n(&o, in, len)) FAIL("out of memory");
            o.w[o.n - len + 1] = p_in[c][vec];
            i += len; continue;
        }
        if (op == OpLoad && len >= 4 && w[i + 3] < bound && cls[w[i + 3]]) {
            int c = (cls[w[i + 3]] & 3) - 1, vec = (cls[w[i + 3]] & 16) != 0;
            uint32_t ft = w[i + 1], r = w[i + 2], tmp = nb++;
            if (!put_n(&o, in, len)) FAIL("out of memory");
            o.w[o.n - len + 1] = vec ? t_v[c] : t_s[c]; o.w[o.n - len + 2] = tmp;
            uint32_t cop = !(cls[w[i + 3]] & 32) ? OpBitcast : c ? OpConvertSToF : OpConvertUToF;   // VKA_VIN_CVT
            uint32_t x[4] = {4u << 16 | cop, ft, r, tmp}; if (!put_n(&o, x, 4)) FAIL("out of memory");
            i += len; continue;
        }
        // Any other use of a retyped variable or chain (a call argument, a copy): not understood, refused. Debug names, decorations and the entry point's interface are fine.
        // Skip pure-literal SPIR-V operands so compacted low input IDs cannot collide with indices, switch case values, or control/memory masks.
        if (op != OpName && op != OpMemberName && op != OpEntryPoint && op != OpDecorate && op != OpMemberDecorate && op != OpDecorateId && op != OpDecorateString && op != OpMemberDecorateString
            && i >= first_fn && op != OpVariable) {
            uint32_t sw = (op == 251u && len > 3) ? spv_switch_words(w, nw, first_fn, w[i + 1], t_u64, t_i64) : 1;
            for (uint32_t k = 1; k < len; k++)
                if (!spv_op_literal(op, k, in, sw) && w[i + k] < bound && cls[w[i + k]]) FAIL("opcode %u uses a retyped input (id %u)", op, w[i + k]);
        }
        if (!put_n(&o, in, len)) FAIL("out of memory");
        i += len;
    }
    o.w[3] = nb;
    free(cls);
    *out_nw = o.n; return o.w;
fail:
    free(cls); free(o.w);
    return NULL;
#undef FAIL
}

// vka_spv_subgroup_single: subgroup operations in a stage the device has none for. The Adreno 840 lists subgroup operations for the fragment and compute stages only
// (VkPhysicalDeviceSubgroupProperties::supportedStages 0xf0), and the translator emits them wherever the Maxwell code votes or shuffles: in Donkey Kong Bananza four geometry
// shaders (the terrain's culling shader 5d537f7630ec3671 among them) count each warp's surviving triangles with a ballot, let one lane add them to the chunk's indirect draw
// record and hand the base to the others with a shuffle. The driver takes the module and gives no meaningful lanes, so triangles were dropped or written over each other:
// black holes in the cave walls. Rewritten as subgroups of one invocation, which every warp-level algorithm must already handle (a warp with one active lane): the
// invocation's id is 0, the subgroup size 1, a ballot is its predicate in bit 0, the equal / less-or-equal / greater-or-equal masks are bit 0, the less / greater masks 0,
// a shuffle or broadcast returns its own value, all / any return the predicate, all-equal and elect true. Ballot counts, finds and inverse ballots are refused (none met)
enum { OpTypeBool = 20, OpConstantTrue = 41, OpConstant = 43, OpConstantComposite = 44, OpCompositeConstruct = 80, OpCopyObject = 83, OpSelect = 169,
       OpGNUElect = 333, OpGNUAll = 334, OpGNUAny = 335, OpGNUAllEqual = 336, OpGNUBroadcast = 337, OpGNUBroadcastFirst = 338, OpGNUBallot = 339,
       OpGNUShuffle = 345, OpGNUShuffleXor = 346, OpGNUShuffleUp = 347, OpGNUShuffleDown = 348 };
enum { DecBuiltIn = 11, BISubgroupSize = 36, BISubgroupLocalInvocationId = 41, BIEq = 4416, BIGe = 4417, BIGt = 4418, BILe = 4419, BILt = 4420 };
static int bi_kind(uint32_t b) {   // 1 = value 0 (id, lt, gt), 2 = value 1 (size, eq, le, ge), 0 = not a subgroup built-in
    switch (b) { case BISubgroupLocalInvocationId: case BILt: case BIGt: return 1; case BISubgroupSize: case BIEq: case BILe: case BIGe: return 2; default: return 0; }
}
int vka_spv_subgroup_rows(const uint32_t *w, size_t nw) {
    enum { BINumSubgroups = 38, BISubgroupId = 40 };
    if (nw < 5 || w[0] != 0x07230203) return 0;
    for (size_t i = 5; i < nw;) {
        uint32_t op = w[i] & 0xffff, len = w[i] >> 16;
        if (!len || i + len > nw) return 0;
        if (op == OpDecorate && len >= 4 && w[i + 2] == DecBuiltIn && (w[i + 3] == BINumSubgroups || w[i + 3] == BISubgroupId)) return 1;
        if (op == OpFunction) return 0;   // decorations come before the functions
        i += len;
    }
    return 0;
}
uint32_t *vka_spv_subgroup_single(const uint32_t *w, size_t nw, size_t *out_nw, int *changed, char *err, size_t errn) {
#define FAIL(...) do { snprintf(err, errn, __VA_ARGS__); goto fail; } while (0)
    enum { CapOp = 17, CapGroupNonUniform = 61, CapGroupNonUniformQuad = 68, SGSubgroupMaxSize = 37, SGSubgroupId = 40 };
    uint8_t *bi = NULL, *bi_keep = NULL, *chain = NULL; int32_t *cval = NULL; uint32_t *pos = NULL; vec_t o = {0}; *changed = 0;   // bi_keep, pos
    if (nw < 5 || w[0] != 0x07230203) { snprintf(err, errn, "not SPIR-V"); return NULL; }
    uint32_t bound = w[3], nb = bound;
    bi = calloc(bound, 1); bi_keep = calloc(bound, 1); chain = calloc(bound, 1); cval = malloc((size_t)bound * 4); pos = malloc(65536 * 4);   // bi_keep, pos
    if (!bi || !bi_keep || !chain || !cval || !pos) FAIL("out of memory");
    for (uint32_t i = 0; i < bound; i++) cval[i] = -1;
    uint32_t t_u32 = 0, t_v4u = 0, t_bool = 0; size_t first_fn = nw; int any = 0, keep_sg = 0;   // keep_sg
    for (size_t i = 5; i < nw;) {
        uint32_t op = w[i] & 0xffff, len = w[i] >> 16;
        if (!len || i + len > nw) FAIL("bad instruction at word %zu", i);
        // track subgroup built-ins or unrewritten ops so GroupNonUniform* capabilities are kept only when still used
        if (op == OpDecorate && len >= 4 && w[i + 2] == DecBuiltIn && w[i + 1] < bound) {
            if (bi_kind(w[i + 3])) bi[w[i + 1]] = (uint8_t)bi_kind(w[i + 3]) | (w[i + 3] >= BIEq ? 4 : 0);   // bit 2: a vec4 mask
            else if (w[i + 3] >= SGSubgroupMaxSize && w[i + 3] <= SGSubgroupId) keep_sg = 1;
        }

        else if (op == OpTypeInt && len >= 4 && w[i + 2] == 32 && !w[i + 3]) t_u32 = w[i + 1];
        else if (op == OpTypeBool && len >= 2) t_bool = w[i + 1];
        else if (op == OpTypeVector && len >= 4 && w[i + 3] == 4 && w[i + 2] == t_u32 && t_u32) t_v4u = w[i + 1];
        else if (op == OpConstant && len >= 4 && w[i + 2] < bound) cval[w[i + 2]] = (int32_t)w[i + 3];
        else if (op == OpFunction && first_fn == nw) first_fn = i;
        else if (op >= OpGNUElect && op <= OpGNUShuffleDown) any = 1;

        else if ((op >= 340 && op <= 344) || (op >= 349 && op <= 366)) keep_sg = 1;
        // A built-in another instruction names stays. Only the id operands count (vka_spv_ids, by the grammar): an index, an extended instruction's number or a
        // switch literal that equals the variable's id is no use of it, and keeping the variable for one left its BuiltIn decoration without the capability it needs
        if (i >= first_fn && op != OpLoad && op != OpAccessChain && op != OpInBoundsAccessChain) {
            size_t np, res, rt; vka_spv_ids(w + i, len, pos, &np, &res, &rt);
            for (size_t k = 0; k < np; k++) if (w[i + pos[k]] < bound && bi[w[i + pos[k]]]) bi_keep[w[i + pos[k]]] = 1;
        }

        i += len;
    }
    for (uint32_t i = 0; i < bound && !any; i++) any = bi[i] != 0;
    for (uint32_t i = 0; i < bound && !keep_sg; i++) keep_sg = bi_keep[i];   // a built-in that stays keeps the capabilities its decoration needs
    if (!any) { free(bi); free(bi_keep); free(chain); free(cval); free(pos); return NULL; }   // nothing to do //
    if (!t_u32) FAIL("no 32-bit unsigned type");
    uint32_t mk_v4 = t_v4u ? 0 : nb++, mk_bool = t_bool ? 0 : nb++; if (!t_v4u) t_v4u = mk_v4; if (!t_bool) t_bool = mk_bool;
    uint32_t c0 = nb++, c1 = nb++, cv0 = nb++, cv1 = nb++, ctrue = nb++;   // uint 0, uint 1, uvec4(0), uvec4(1, 0, 0, 0), true
    if (!put_n(&o, w, 5)) FAIL("out of memory");
    for (size_t i = 5; i < nw;) {
        uint32_t op = w[i] & 0xffff, len = w[i] >> 16; const uint32_t *in = w + i;
        // strip GroupNonUniform* capabilities and dead rewritten subgroup built-in variable / decorations / entry-point interface IDs
        if (!keep_sg && op == CapOp && len >= 2 && w[i + 1] >= CapGroupNonUniform && w[i + 1] <= CapGroupNonUniformQuad) { i += len; continue; }
        if (i < first_fn) {
            if ((op == OpName || op == OpDecorate || op == OpDecorateId || op == OpDecorateString) && len >= 2 && w[i + 1] < bound && bi[w[i + 1]] && !bi_keep[w[i + 1]]) { i += len; continue; }
            if (op == OpVariable && len >= 4 && w[i + 2] < bound && bi[w[i + 2]] && !bi_keep[w[i + 2]]) { i += len; continue; }
            if (op == OpEntryPoint && len >= 4) {
                size_t at = o.n; uint32_t k = 3;
                while (k < len && (w[i + k] & 0xff000000u) && (w[i + k] & 0xff) && (w[i + k] >> 8 & 0xff) && (w[i + k] >> 16 & 0xff)) k++;
                k++; if (k > len) k = len;
                if (!put(&o, w[i]) || !put_n(&o, w + i + 1, k - 1)) FAIL("out of memory");
                for (uint32_t j = k; j < len; j++) if (!(w[i + j] < bound && bi[w[i + j]] && !bi_keep[w[i + j]])) if (!put(&o, w[i + j])) FAIL("out of memory");
                o.w[at] = (uint32_t)(o.n - at) << 16 | OpEntryPoint;
                i += len; continue;
            }
        }

        if (i == first_fn) {
            if (mk_bool) { uint32_t x[2] = {2u << 16 | OpTypeBool, mk_bool}; if (!put_n(&o, x, 2)) FAIL("out of memory"); }
            if (mk_v4) { uint32_t x[4] = {4u << 16 | OpTypeVector, mk_v4, t_u32, 4}; if (!put_n(&o, x, 4)) FAIL("out of memory"); }
            uint32_t x[] = {4u << 16 | OpConstant, t_u32, c0, 0, 4u << 16 | OpConstant, t_u32, c1, 1, 7u << 16 | OpConstantComposite, t_v4u, cv0, c0, c0, c0, c0,
                            7u << 16 | OpConstantComposite, t_v4u, cv1, c1, c0, c0, c0, 3u << 16 | OpConstantTrue, t_bool, ctrue};
            if (!put_n(&o, x, sizeof x / 4)) FAIL("out of memory");
        }
        if (i >= first_fn) {
            if ((op == OpAccessChain || op == OpInBoundsAccessChain) && len >= 4 && w[i + 3] < bound && bi[w[i + 3]]) {   // a component of a mask
                if (len != 5 || w[i + 4] >= bound || cval[w[i + 4]] < 0) FAIL("an access chain into a subgroup mask with a non-constant index");
                if (w[i + 2] >= bound) FAIL("an access chain's result %u past the bound", w[i + 2]);
                int k = bi[w[i + 3]] & 3; chain[w[i + 2]] = (uint8_t)(k == 2 && cval[w[i + 4]] == 0 ? 2 : 1);   // bit 0 only for eq / le / ge
                i += len; continue;   // dropped: its loads become constants
            }
            if (op == OpLoad && len >= 4 && w[i + 3] < bound && (bi[w[i + 3]] || chain[w[i + 3]])) {
                uint32_t v = chain[w[i + 3]] ? (chain[w[i + 3]] == 2 ? c1 : c0) : (bi[w[i + 3]] & 4) ? ((bi[w[i + 3]] & 3) == 2 ? cv1 : cv0) : ((bi[w[i + 3]] & 3) == 2 ? c1 : c0);
                uint32_t x[4] = {4u << 16 | OpCopyObject, w[i + 1], w[i + 2], v}; if (!put_n(&o, x, 4)) FAIL("out of memory");
                i += len; *changed = 1; continue;
            }
            if (op >= OpGNUElect && op <= OpGNUShuffleDown) {
                uint32_t rt = w[i + 1], r = w[i + 2], v;
                switch (op) {
                case OpGNUElect: case OpGNUAllEqual: v = ctrue; break;
                case OpGNUAll: case OpGNUAny: case OpGNUBroadcast: case OpGNUBroadcastFirst: case OpGNUShuffle: case OpGNUShuffleXor: case OpGNUShuffleUp: case OpGNUShuffleDown:
                    if (len < 5) FAIL("short subgroup instruction %u", op);
                    v = w[i + 4]; break;
                case OpGNUBallot: {
                    if (len < 5 || rt != t_v4u) FAIL("a ballot of an unexpected type");
                    uint32_t tmp = nb++;
                    uint32_t x[] = {6u << 16 | OpSelect, t_u32, tmp, w[i + 4], c1, c0, 7u << 16 | OpCompositeConstruct, t_v4u, r, tmp, c0, c0, c0};
                    if (!put_n(&o, x, sizeof x / 4)) FAIL("out of memory");
                    i += len; *changed = 1; continue; }
                default: FAIL("subgroup instruction %u not rewritten", op);
                }
                uint32_t x[4] = {4u << 16 | OpCopyObject, rt, r, v}; if (!put_n(&o, x, 4)) FAIL("out of memory");
                i += len; *changed = 1; continue;
            }
        }
        if (!put_n(&o, in, len)) FAIL("out of memory");
        i += len;
    }
    o.w[3] = nb;
    free(bi); free(bi_keep); free(chain); free(cval); free(pos);
    *out_nw = o.n; return o.w;
fail:
    free(bi); free(bi_keep); free(chain); free(cval); free(pos); free(o.w);
    return NULL;
#undef FAIL
}

// vka_spv_gs_claim: a geometry shader that writes memory, made to write it once per primitive. The Adreno 840 runs a geometry shader several times for each primitive (three
// times for a triangle in and three vertices out, counted with an atomic add per gl_PrimitiveIDIn), each run executing the whole body: whatever the shader writes to memory
// is written that many times. Donkey Kong Bananza's terrain culling shader 5d537f7630ec3671 added each surviving triangle 3 times to its chunk's indirect draw record and wrote
// its indices 3 times, past the chunk's index buffer into the next chunk's: black holes in the cave walls. Vulkan says nothing of how many times a geometry shader runs, so the
// module claims its primitive first: one word per primitive in a storage buffer the replay binds at set 0 binding `binding` (VKA_GS_CLAIM_BINDING, zeroed for each draw), set by an atomic exchange
// at gl_PrimitiveIDIn; only the run that finds it 0 writes memory. Every store and copy into Uniform / StorageBuffer / PhysicalStorageBuffer / Image memory, image write and
// atomic is put under that condition (its block split around it); the other runs see an atomic's result as the memory's value (a compare-exchange its comparator, so a
// compare-exchange loop ends). What the shader emits is left alone: every run emits as before. Returns the count of memory writes (0: nothing to do, *out NULL), -1 with err
// on failure; with out and a count above 0, the rewritten module (malloc'd, *out_nw words)
enum { OpUndef = 1, OpExecutionMode = 16, OpTypeRuntimeArray = 29, OpTypeStruct = 30, OpTypeForwardPointer = 39,
       OpFunctionEnd = 56, OpFunctionParameter = 55, OpImageTexelPointer = 60, OpStore = 62, OpCopyMemory = 63, OpCopyMemorySized = 64, OpPtrAccessChain = 67,
       OpInBoundsPtrAccessChain = 70, OpImageWrite = 99, OpConvertUToPtr = 120, OpIEqual = 170, OpPhi = 245, OpLoopMerge = 246, OpSelectionMerge = 247, OpLabel = 248,
       OpBranch = 249, OpBranchConditional = 250, OpSwitch = 251, OpKill = 252, OpReturn = 253, OpReturnValue = 254, OpUnreachable = 255, OpTerminateInvocation = 4416,
       OpAtomicStore = 228, OpAtomicExchange = 229, OpAtomicCompareExchange = 230, OpAtomicCompareExchangeWeak = 231, OpAtomicXor = 242,
       OpAtomicFMinEXT = 5614, OpAtomicFMaxEXT = 5615, OpAtomicFAddEXT = 6035, OpDecorationGroup = 73, OpGroupDecorate = 74, OpGroupMemberDecorate = 75 };
enum { SCUniform = 2, SCPrivate = 6, SCImage = 11, SCStorageBuffer = 12, SCPhysicalStorageBuffer = 5349, DecBufferBlock = 3, DecArrayStride = 6, DecOffset = 35,
       DecBinding = 33, DecDescriptorSet = 34, BIPrimitiveId = 7 };
static int sc_mem(uint32_t sc) { return sc == SCUniform || sc == SCImage || sc == SCStorageBuffer || sc == SCPhysicalStorageBuffer; }
static int is_term(uint32_t op) { return op == OpBranch || op == OpBranchConditional || op == OpSwitch || op == OpKill || op == OpReturn || op == OpReturnValue || op == OpUnreachable || op == OpTerminateInvocation; }
static int is_annot(uint32_t op) { return op == OpDecorate || op == OpMemberDecorate || op == OpDecorationGroup || op == OpGroupDecorate || op == OpGroupMemberDecorate || op == OpDecorateId || op == OpDecorateString || op == OpMemberDecorateString; }
// One pass of the rewrite, run twice: the first records in rec where each split block of the input ends, the second gives that to the phis (last) that name such a block
// as their parent (the new ids are the same in both passes)
static int claim_pass(const uint32_t *w, size_t nw, uint32_t binding, const uint32_t *last, uint32_t *rec, vec_t *o, int *found, char *err, size_t errn) {
#define FAIL(...) do { snprintf(err, errn, __VA_ARGS__); goto fail; } while (0)
    uint32_t bound = w[3], nb = bound;
    uint32_t *psc = calloc(bound, 4), *ty = calloc(bound, 4);   // psc[pointer type]: storage class + 1; ty[id]: the type of a pointer-valued id
    if (!psc || !ty) FAIL("out of memory");
    uint32_t t_bool = 0, t_u32 = 0, t_i32 = 0, p_in_i32 = 0, p_priv_bool = 0, p_uni_u32 = 0, main_fn = 0, prim_var = 0;
    size_t first_fn = nw, first_annot = nw, ep_at = nw;
    for (size_t i = 5; i < nw;) {
        uint32_t op = w[i] & 0xffff, len = w[i] >> 16;
        if (!len || i + len > nw) FAIL("bad instruction at word %zu", i);
        if ((op == OpTypePointer || op == OpTypeForwardPointer) && len >= 3 && w[i + 1] < bound) psc[w[i + 1]] = w[i + 2] + 1;
        if (op == OpTypePointer && len >= 4) {
            if (w[i + 2] == SCInput && w[i + 3] && w[i + 3] == t_i32) p_in_i32 = w[i + 1];
            if (w[i + 2] == SCPrivate && w[i + 3] && w[i + 3] == t_bool) p_priv_bool = w[i + 1];
            if (w[i + 2] == SCUniform && w[i + 3] && w[i + 3] == t_u32) p_uni_u32 = w[i + 1];
        }
        else if ((op == OpVariable || op == OpAccessChain || op == OpInBoundsAccessChain || op == OpPtrAccessChain || op == OpInBoundsPtrAccessChain || op == OpConvertUToPtr ||
                  op == OpBitcast || op == OpCopyObject || op == OpImageTexelPointer || op == OpFunctionParameter) && len >= 3 && w[i + 2] < bound) ty[w[i + 2]] = w[i + 1];
        if (op == OpTypeBool) t_bool = w[i + 1];
        else if (op == OpTypeInt && len >= 4 && w[i + 2] == 32) { if (w[i + 3]) t_i32 = w[i + 1]; else t_u32 = w[i + 1]; }
        else if (op == OpEntryPoint && len >= 3) { if (main_fn) FAIL("more than one entry point"); main_fn = w[i + 2]; ep_at = i; }
        else if (op == OpDecorate && len >= 4 && w[i + 2] == DecBuiltIn && w[i + 3] == BIPrimitiveId) prim_var = w[i + 1];
        else if (op == OpExecutionMode && len >= 4 && w[i + 2] == 0 && w[i + 3] > 1) FAIL("%u invocations a primitive: they would share its claim", w[i + 3]);   // Invocations
        if (is_annot(op) && first_annot == nw) first_annot = i;
        if (op == OpFunction && first_fn == nw) first_fn = i;
        i += len;
    }
    if (!main_fn || first_fn == nw || !t_u32) FAIL("no entry point, function or 32-bit unsigned type");
    if (first_annot > first_fn) first_annot = first_fn;
    if (prim_var && (!p_in_i32 || ty[prim_var] != p_in_i32)) FAIL("a PrimitiveId input that is not a 32-bit int");
    // New ids: types missing, the claim buffer's types and variable, the constants, the guard variable
    uint32_t mk_bool = t_bool ? 0 : nb++, mk_i32 = t_i32 ? 0 : nb++; if (!t_bool) t_bool = mk_bool; if (!t_i32) t_i32 = mk_i32;
    uint32_t mk_pin = p_in_i32 && !mk_i32 ? 0 : nb++, mk_ppb = p_priv_bool && !mk_bool ? 0 : nb++, mk_pu = p_uni_u32 ? 0 : nb++;
    if (mk_pin) p_in_i32 = mk_pin; if (mk_ppb) p_priv_bool = mk_ppb; if (mk_pu) p_uni_u32 = mk_pu;
    uint32_t mk_prim = prim_var ? 0 : nb++; if (!prim_var) prim_var = mk_prim;
    uint32_t rta = nb++, st = nb++, pst = nb++, cvar = nb++, c0 = nb++, c1 = nb++, gvar = nb++;
    if (!put_n(o, w, 5)) FAIL("out of memory");
    uint32_t cur = 0, cur_orig = 0; int in_fn = 0, in_main_entry = 0;
    for (size_t i = 5; i < nw;) {
        uint32_t op = w[i] & 0xffff, len = w[i] >> 16; const uint32_t *in = w + i;
        if (i == ep_at && !mk_prim) { if (!put_n(o, in, len)) FAIL("out of memory"); i += len; continue; }
        if (i == ep_at) {   // the PrimitiveId input joins the interface
            if (!put(o, (len + 1) << 16 | OpEntryPoint) || !put_n(o, in + 1, len - 1) || !put(o, prim_var)) FAIL("out of memory");
            i += len; continue;
        }
        if (i == first_annot) {
            uint32_t x[] = {4u << 16 | OpDecorate, rta, DecArrayStride, 4, 3u << 16 | OpDecorate, st, DecBufferBlock, 5u << 16 | OpMemberDecorate, st, 0, DecOffset, 0,
                            4u << 16 | OpDecorate, cvar, DecDescriptorSet, 0, 4u << 16 | OpDecorate, cvar, DecBinding, binding};
            if (!put_n(o, x, sizeof x / 4)) FAIL("out of memory");
            if (mk_prim) { uint32_t y[] = {4u << 16 | OpDecorate, mk_prim, DecBuiltIn, BIPrimitiveId}; if (!put_n(o, y, 4)) FAIL("out of memory"); }
        }
        if (i == first_fn) {
            if (mk_bool) { uint32_t x[] = {2u << 16 | OpTypeBool, mk_bool}; if (!put_n(o, x, 2)) FAIL("out of memory"); }
            if (mk_i32) { uint32_t x[] = {4u << 16 | OpTypeInt, mk_i32, 32, 1}; if (!put_n(o, x, 4)) FAIL("out of memory"); }
            if (mk_pin) { uint32_t x[] = {4u << 16 | OpTypePointer, mk_pin, SCInput, t_i32}; if (!put_n(o, x, 4)) FAIL("out of memory"); }
            if (mk_ppb) { uint32_t x[] = {4u << 16 | OpTypePointer, mk_ppb, SCPrivate, t_bool}; if (!put_n(o, x, 4)) FAIL("out of memory"); }
            if (mk_pu) { uint32_t x[] = {4u << 16 | OpTypePointer, mk_pu, SCUniform, t_u32}; if (!put_n(o, x, 4)) FAIL("out of memory"); }
            if (mk_prim) { uint32_t x[] = {4u << 16 | OpVariable, p_in_i32, mk_prim, SCInput}; if (!put_n(o, x, 4)) FAIL("out of memory"); }
            uint32_t x[] = {3u << 16 | OpTypeRuntimeArray, rta, t_u32, 3u << 16 | OpTypeStruct, st, rta, 4u << 16 | OpTypePointer, pst, SCUniform, st,
                            4u << 16 | OpVariable, pst, cvar, SCUniform, 4u << 16 | OpConstant, t_u32, c0, 0, 4u << 16 | OpConstant, t_u32, c1, 1,
                            4u << 16 | OpVariable, p_priv_bool, gvar, SCPrivate};
            if (!put_n(o, x, sizeof x / 4)) FAIL("out of memory");
        }
        if (op == OpFunction) { in_fn = 1; in_main_entry = w[i + 2] == main_fn ? 1 : 0; }
        else if (op == OpFunctionEnd) in_fn = 0;
        if (op == OpLabel) { cur = cur_orig = w[i + 1]; if (!put_n(o, in, len)) FAIL("out of memory"); i += len; continue; }
        if (in_main_entry == 1 && op != OpVariable && cur) {   // the claim, after the entry block's variables
            uint32_t pid = nb++, ptr = nb++, old = nb++, first = nb++;
            uint32_t x[] = {4u << 16 | OpLoad, t_i32, pid, prim_var, 6u << 16 | OpAccessChain, p_uni_u32, ptr, cvar, c0, pid,
                            7u << 16 | OpAtomicExchange, t_u32, old, ptr, c1, c0, c1, 5u << 16 | OpIEqual, t_bool, first, old, c0, 3u << 16 | OpStore, gvar, first};
            if (!put_n(o, x, sizeof x / 4)) FAIL("out of memory");
            in_main_entry = 2;
        }
        if (op == OpPhi && last) {   // a parent block that was split ends in its last piece
            if (!put_n(o, in, 3)) FAIL("out of memory");
            for (uint32_t k = 3; k + 1 < len; k += 2) { uint32_t par = in[k + 1]; if (!put(o, in[k]) || !put(o, par < bound && last[par] ? last[par] : par)) FAIL("out of memory"); }
            i += len; continue;
        }
        #define SC(id) ((id) < bound && ty[id] < bound && psc[ty[id]] ? psc[ty[id]] - 1 : 0u)
        int drop = 0, atomic = 0;
        if (in_fn && (op == OpStore || op == OpCopyMemory || op == OpCopyMemorySized || op == OpAtomicStore) && len >= 2 && sc_mem(SC(in[1]))) drop = 1;
        else if (in_fn && op == OpImageWrite) drop = 1;
        else if (in_fn && ((op >= OpAtomicExchange && op <= OpAtomicXor) || op == OpAtomicFMinEXT || op == OpAtomicFMaxEXT || op == OpAtomicFAddEXT) && len >= 4 && sc_mem(SC(in[3]))) atomic = 1;
        if (drop || atomic) {
            (*found)++;
            for (size_t j = i; j < nw;) { uint32_t oj = w[j] & 0xffff; if (oj == OpLoopMerge) FAIL("a memory write in a loop header block"); if (is_term(oj)) break; j += w[j] >> 16; }
            uint32_t g = nb++, a = nb++, l = nb++, fb = 0;
            if (atomic) {
                uint32_t sc = SC(in[3]);
                if ((op == OpAtomicCompareExchange || op == OpAtomicCompareExchangeWeak) && len >= 9) fb = in[8];
                else { fb = nb++;
                    if (sc == SCImage) { uint32_t x[] = {3u << 16 | OpUndef, in[1], fb}; if (!put_n(o, x, 3)) FAIL("out of memory"); }
                    else if (sc == SCPhysicalStorageBuffer) { uint32_t x[] = {6u << 16 | OpLoad, in[1], fb, in[3], 2, 4}; if (!put_n(o, x, 6)) FAIL("out of memory"); }   // Aligned 4
                    else { uint32_t x[] = {4u << 16 | OpLoad, in[1], fb, in[3]}; if (!put_n(o, x, 4)) FAIL("out of memory"); } }
            }
            uint32_t x[] = {4u << 16 | OpLoad, t_bool, g, gvar, 3u << 16 | OpSelectionMerge, l, 0, 4u << 16 | OpBranchConditional, g, a, l, 2u << 16 | OpLabel, a};
            if (!put_n(o, x, sizeof x / 4)) FAIL("out of memory");
            if (atomic) { uint32_t r = in[2]; if (!put(o, in[0]) || !put(o, in[1]) || !put(o, nb) || !put_n(o, in + 3, len - 3)) FAIL("out of memory");
                uint32_t ra = nb++, y[] = {2u << 16 | OpBranch, l, 2u << 16 | OpLabel, l, 7u << 16 | OpPhi, in[1], r, ra, a, fb, cur};
                if (!put_n(o, y, sizeof y / 4)) FAIL("out of memory"); }
            else { if (!put_n(o, in, len)) FAIL("out of memory"); uint32_t y[] = {2u << 16 | OpBranch, l, 2u << 16 | OpLabel, l}; if (!put_n(o, y, 4)) FAIL("out of memory"); }
            cur = l; if (rec && cur_orig < bound) rec[cur_orig] = l;
            i += len; continue;
        }
        #undef SC
        if (!put_n(o, in, len)) FAIL("out of memory");
        i += len;
    }
    o->w[3] = nb;
    free(psc); free(ty);
    return 0;
fail:
    free(psc); free(ty);
    return -1;
#undef FAIL
}
int vka_spv_gs_claim(const uint32_t *w, size_t nw, uint32_t binding, uint32_t **out, size_t *out_nw, char *err, size_t errn) {
    if (out) *out = NULL;
    if (nw < 5 || w[0] != 0x07230203) { snprintf(err, errn, "not SPIR-V"); return -1; }
    uint32_t *rec = calloc(w[3], 4); vec_t o = {0}; int found = 0;
    if (!rec) { snprintf(err, errn, "out of memory"); return -1; }
    if (claim_pass(w, nw, binding, NULL, rec, &o, &found, err, errn)) { free(rec); free(o.w); return -1; }
    if (found && out) {
        free(o.w); o = (vec_t){0}; int f2 = 0;
        if (claim_pass(w, nw, binding, rec, NULL, &o, &f2, err, errn)) { free(rec); free(o.w); return -1; }
        *out = o.w; *out_nw = o.n; o.w = NULL;
    }
    free(rec); free(o.w);
    return found;
}

// vka_spv_fout_retype: float colour outputs drawn into integer targets. On Maxwell / Ampere a colour output is a 32-bit register per component and the target's format decides
// how its bits are read: a pixel shader the translator types as float (its outputs computed with float instructions, or moved through float registers) still writes the bits
// it holds into a UINT / SINT target. Vulkan leaves a float output to an integer attachment undefined, and the library's MOD_UINT / MOD_UINT_MIXED variants exist only for
// shaders whose outputs come from integer bits or constants (vk_android_build.py ps_variants). So for a pipeline where a float output meets an integer attachment, the module's
// Output variables at those locations (a float or a float vector) become the unsigned / signed integer type of as many components, each store into one (whole, or a component
// through an access chain) stores the OpBitcast of its value, and each load of one is bit-cast back. The bits reach the target unchanged, as on the Switch.
// Mario Kart World's fragment dcb0504c844f1ecc (DrivePassShaderDefault, paired with task-less mesh programs: by their shape ShadingRateWrite) writes its UINT target 0 this way
enum { SCOutput = 3 };
uint32_t *vka_spv_fout_retype(const uint32_t *w, size_t nw, uint32_t umask, uint32_t smask, size_t *out_nw, char *err, size_t errn) {
#define FAIL(...) do { snprintf(err, errn, __VA_ARGS__); goto fail; } while (0)
    uint32_t *cls = NULL, *loc = NULL, *ty = NULL; vec_t o = {0};   // cls[id]: 1 uint / 2 int, bit 4 the whole variable (else a component chain); ty: for each float type id its components (1..4), 0 none
    if (nw < 5 || w[0] != 0x07230203) { snprintf(err, errn, "not SPIR-V"); return NULL; }
    uint32_t bound = w[3];
    if ((umask | smask) == 0 || (umask & smask)) { snprintf(err, errn, "no output, or an output both uint and int"); return NULL; }
    if (!(cls = calloc(bound, 4)) || !(loc = calloc(bound, 4)) || !(ty = calloc(bound, 4))) FAIL("out of memory");
    for (uint32_t i = 0; i < bound; i++) loc[i] = ~0u;
    uint32_t t_f32 = 0, t_int[2] = {0}, t_ivec[2][5] = {{0}}, p_out_int[2][5] = {{0}};   // [uint/int][components]; the existing types
    uint32_t *ptee = calloc(bound, 4); if (!ptee) FAIL("out of memory");                // Output pointer type → its pointee
    size_t first_fn = nw;
    for (size_t i = 5; i < nw;) {
        uint32_t op = w[i] & 0xffff, len = w[i] >> 16;
        if (!len || i + len > nw) { free(ptee); FAIL("bad instruction at word %zu", i); }
        if (op == OpDecorate && len >= 4 && w[i + 2] == DecLocation && w[i + 1] < bound) loc[w[i + 1]] = w[i + 3];
        else if (op == OpTypeFloat && len >= 3 && w[i + 2] == 32 && w[i + 1] < bound) { t_f32 = w[i + 1]; ty[t_f32] = 1; }
        else if (op == OpTypeInt && len >= 4 && w[i + 2] == 32) t_int[w[i + 3] ? 1 : 0] = w[i + 1];
        else if (op == OpTypeVector && len >= 4 && w[i + 3] >= 2 && w[i + 3] <= 4 && w[i + 1] < bound) {
            if (w[i + 2] == t_f32 && t_f32) ty[w[i + 1]] = w[i + 3];
            for (int c = 0; c < 2; c++) if (w[i + 2] == t_int[c] && t_int[c]) t_ivec[c][w[i + 3]] = w[i + 1];
        }
        else if (op == OpTypePointer && len >= 4 && w[i + 2] == SCOutput && w[i + 1] < bound) {
            ptee[w[i + 1]] = w[i + 3];
            for (int c = 0; c < 2; c++) { if (w[i + 3] == t_int[c] && t_int[c]) p_out_int[c][1] = w[i + 1]; for (int n = 2; n <= 4; n++) if (w[i + 3] == t_ivec[c][n] && t_ivec[c][n]) p_out_int[c][n] = w[i + 1]; }
        }
        else if (op == OpFunction && first_fn == nw) first_fn = i;
        i += len;
    }
    for (int c = 0; c < 2; c++) t_ivec[c][1] = t_int[c];
    // The output variables to retype: Location in a mask, a pointer to a float or float vector
    uint32_t moved[32], mcomp[32]; int nmoved = 0; uint32_t found = 0, need[2] = {0};   // need[c]: bit n = the integer type of n components (and its pointers) is used
    for (size_t i = 5; i < first_fn;) {
        uint32_t op = w[i] & 0xffff, len = w[i] >> 16;
        if (op == OpVariable && len >= 4 && w[i + 3] == SCOutput && w[i + 1] < bound && w[i + 2] < bound) {
            uint32_t id = w[i + 2], l = loc[id], pt = ptee[w[i + 1]], n = pt < bound ? ty[pt] : 0;
            if (l < 32 && ((umask | smask) >> l & 1)) {
                if (!n) { free(ptee); FAIL("output %u is not a float or float vector", l); }
                if (len > 4) { free(ptee); FAIL("output %u has an initializer", l); }   // (the translator emits none; re-emitted without it, unwritten components would change)
                if (nmoved == 32) { free(ptee); FAIL("too many outputs"); }
                int c = umask >> l & 1 ? 0 : 1;
                cls[id] = (uint32_t)(c + 1) | 16; mcomp[nmoved] = n; moved[nmoved++] = id;
                found |= 1u << l; need[c] |= 1u << n | 2u;   // (the scalar for component chains)
            }
        }
        i += len;
    }
    free(ptee);
    if (found != (umask | smask)) FAIL("outputs %#x are not float Output variables", (umask | smask) & ~found);
    // New ids for the types the module lacks
    uint32_t nb = bound, mk_t[2][5] = {{0}}, mk_p[2][5] = {{0}};
    for (int c = 0; c < 2; c++) for (int n = 1; n <= 4; n++) if (need[c] >> n & 1) {
        if (!t_ivec[c][n]) t_ivec[c][n] = mk_t[c][n] = nb++;
        if (!p_out_int[c][n]) p_out_int[c][n] = mk_p[c][n] = nb++;
    }
    if ((need[0] && !t_ivec[0][1]) || (need[1] && !t_ivec[1][1])) FAIL("no scalar type");
    // Pass 2: copy, retyping (the new types and the moved variables go right before the first function, as in vka_spv_vin_retype)
    if (!put_n(&o, w, 5)) FAIL("out of memory");
    for (size_t i = 5; i < nw;) {
        uint32_t op = w[i] & 0xffff, len = w[i] >> 16; const uint32_t *in = w + i;
        if (i == first_fn) {
            for (int c = 0; c < 2; c++) {
                if (mk_t[c][1]) { uint32_t x[4] = {4u << 16 | OpTypeInt, mk_t[c][1], 32, (uint32_t)c}; if (!put_n(&o, x, 4)) FAIL("out of memory"); }
                for (int n = 2; n <= 4; n++) if (mk_t[c][n]) { uint32_t x[4] = {4u << 16 | OpTypeVector, mk_t[c][n], t_ivec[c][1], (uint32_t)n}; if (!put_n(&o, x, 4)) FAIL("out of memory"); }
                for (int n = 1; n <= 4; n++) if (mk_p[c][n]) { uint32_t x[4] = {4u << 16 | OpTypePointer, mk_p[c][n], SCOutput, t_ivec[c][n]}; if (!put_n(&o, x, 4)) FAIL("out of memory"); }
            }
            for (int k = 0; k < nmoved; k++) { uint32_t x[4] = {4u << 16 | OpVariable, p_out_int[(cls[moved[k]] & 3) - 1][mcomp[k]], moved[k], SCOutput}; if (!put_n(&o, x, 4)) FAIL("out of memory"); }
        }
        if (op == OpVariable && len >= 4 && w[i + 2] < bound && cls[w[i + 2]] && i < first_fn) { i += len; continue; }   // re-emitted above
        if ((op == OpAccessChain || op == OpInBoundsAccessChain) && len >= 4 && w[i + 3] < bound && cls[w[i + 3]]) {
            int c = (cls[w[i + 3]] & 3) - 1; uint32_t r = w[i + 2];
            if (r >= bound) FAIL("bad id");
            if (len != 5 || !(cls[w[i + 3]] & 16)) FAIL("an access chain of %u indexes into a retyped output", len - 4);
            cls[r] = (uint32_t)(c + 1);   // a component: pointer to the integer scalar
            if (!put_n(&o, in, len)) FAIL("out of memory");
            o.w[o.n - len + 1] = p_out_int[c][1];
            i += len; continue;
        }
        if (op == OpStore && len >= 3 && w[i + 1] < bound && cls[w[i + 1]]) {
            uint32_t p = w[i + 1], c = (cls[p] & 3) - 1, n = 1;
            if (cls[p] & 16) { for (int k = 0; k < nmoved; k++) if (moved[k] == p) n = mcomp[k]; }
            uint32_t tmp = nb++;
            uint32_t x[4] = {4u << 16 | OpBitcast, t_ivec[c][n], tmp, w[i + 2]}; if (!put_n(&o, x, 4)) FAIL("out of memory");
            if (!put_n(&o, in, len)) FAIL("out of memory");
            o.w[o.n - len + 2] = tmp;
            i += len; continue;
        }
        if (op == OpLoad && len >= 4 && w[i + 3] < bound && cls[w[i + 3]]) {
            uint32_t p = w[i + 3], c = (cls[p] & 3) - 1, n = 1, ft = w[i + 1], r = w[i + 2], tmp = nb++;
            if (cls[p] & 16) { for (int k = 0; k < nmoved; k++) if (moved[k] == p) n = mcomp[k]; }
            if (!put_n(&o, in, len)) FAIL("out of memory");
            o.w[o.n - len + 1] = t_ivec[c][n]; o.w[o.n - len + 2] = tmp;
            uint32_t x[4] = {4u << 16 | OpBitcast, ft, r, tmp}; if (!put_n(&o, x, 4)) FAIL("out of memory");
            i += len; continue;
        }
        if (op != OpName && op != OpMemberName && op != OpEntryPoint && op != OpDecorate && op != OpMemberDecorate && op != OpDecorateId && op != OpDecorateString && op != OpMemberDecorateString
            && i >= first_fn)
            for (uint32_t k = 1; k < len; k++) if (!(op == OpExtInst && k == 4) && w[i + k] < bound && cls[w[i + k]]) FAIL("opcode %u uses a retyped output (id %u)", op, w[i + k]);
        if (!put_n(&o, in, len)) FAIL("out of memory");
        i += len;
    }
    o.w[3] = nb;
    free(cls); free(loc); free(ty);
    *out_nw = o.n; return o.w;
fail:
    free(cls); free(loc); free(ty); free(o.w);
    return NULL;
#undef FAIL
}

// vka_spv_spec_freeze: Qualcomm's Adreno 840 driver (Vulkan 1.4, driver 2150932524) reads SubgroupLocalInvocationId as 0 in every invocation of a compute or mesh shader
// whose module has a specialization constant (any SpecId, used or not, with or without VkSpecializationInfo), and the subgroup masks derived from it (Eq/Ge/Gt/Le/Lt) as
// those of lane 0; the subgroup operations themselves (shuffle, ballot, scans) still use the real lanes, and pixel shaders are not affected. Such a module with its
// specialization constants made plain constants reads its lanes right: SpecId spec_id takes value (a bool one: nonzero is true), the others keep their defaults, and the SpecId
// decorations are dropped. A malloc'd copy (*out_nw words); NULL when the module reads no lane built-in or has no SpecId (nothing to do), or has a specialization constant
// composite or operation (not folded here)
uint32_t *vka_spv_spec_freeze(const uint32_t *w, size_t nw, uint32_t spec_id, uint32_t value, size_t *out_nw) {
    if (nw < 5 || w[0] != 0x07230203) return NULL;
    enum { MAXSPEC = 16 }; uint32_t sid[MAXSPEC], sval[MAXSPEC]; int ns = 0, lane = 0;
    for (size_t i = 5; i < nw;) {
        uint32_t op = w[i] & 0xffff, len = w[i] >> 16;
        if (!len || i + len > nw) return NULL;
        if (op == OpDecorate && len >= 4 && w[i + 2] == DecSpecId) { if (ns == MAXSPEC) return NULL; sid[ns] = w[i + 1]; sval[ns++] = w[i + 3]; }
        else if (op == OpDecorate && len >= 4 && w[i + 2] == DecBuiltIn && (w[i + 3] == BISubgroupLocalInvocationId || (w[i + 3] >= BIEq && w[i + 3] <= BILt))) lane = 1;
        else if (op == OpSpecConstantComposite || op == OpSpecConstantOp) return NULL;
        i += len;
    }
    if (!lane || !ns) return NULL;
    uint32_t *o = malloc(nw * 4); if (!o) return NULL;
    size_t n = 0; memcpy(o, w, 5 * 4); n = 5;
    for (size_t i = 5; i < nw;) {
        uint32_t op = w[i] & 0xffff, len = w[i] >> 16;
        if (op == OpDecorate && len >= 4 && w[i + 2] == DecSpecId) { i += len; continue; }
        memcpy(o + n, w + i, len * 4);
        if ((op == OpSpecConstantTrue || op == OpSpecConstantFalse || op == OpSpecConstant) && len >= 3) {
            int k = 0; while (k < ns && sid[k] != w[i + 2]) k++;
            int mine = k < ns && sval[k] == spec_id;
            if (op == OpSpecConstant) { o[n] = len << 16 | OpConstant; if (mine && len == 4) o[n + 3] = value; }
            else o[n] = len << 16 | (mine ? (value ? OpConstantTrue : OpConstantFalse) : op == OpSpecConstantTrue ? OpConstantTrue : OpConstantFalse);
        }
        n += len; i += len;
    }
    *out_nw = n; return o;
}

// vka_spv_img_retype: shader images and textures the translator types as float, bound to textures of an integer format. On Maxwell / Ampere a formatted surface access
// (SULD.P / SUST.P) and a texture fetch move 32-bit registers, and the bound texture's format decides how their bits are read and written: a float typed shader that packs RGB9E5
// or R11G11B10 texels into integer bits and stores them through an R32_UINT texture view writes those bits (Ocarina of Time's agl_ndsr_vr_light compute shader a335c1db6270c355),
// and one that samples an R16G16_UINT, R32_UINT or RGBA8_UINT view gets the integers in its registers. The translator knows an image's format and a texture's class only from
// the shader facts, and without them (no PC pairing) it declares every formatted image a float image of unknown format and every texture a float texture. Vulkan leaves another
// class than the view's undefined, and a float view of the same size in its place (vka_tex.c class_twin) converts: an R16G16 or R8G8B8A8 one as floats or normalized values,
// and even an R32 float view may flush the bits that make a denormal or NaN. So for a pipeline that binds integer textures there, the module's UniformConstant image and
// sampled image variables at set 0 bindings base + n (n in umask / smask) become images of uint / int sampled type, each read, fetch, sample or gather is bit-cast back to
// the float vector the body expects and each texel written is the bit-cast of its float vector: the bits pass unchanged, as on the Switch. Taken: non-arrayed bindings of an
// unknown-format float storage image, a float sampled image or a combined float image and sampler (not a depth image); any other use of them (a depth comparison, a sparse
// read, an atomic through a texel pointer, a copy, a call argument) refuses the module
enum { OpConstantNull = 46, OpTypeImage = 25, OpTypeSampledImage = 27, OpSampledImage = 86, OpImageSampleImplicitLod = 87, OpImageSampleExplicitLod = 88,
       OpImageSampleProjImplicitLod = 91, OpImageSampleProjExplicitLod = 92, OpImageFetch = 95, OpImageGather = 96, OpImageRead = 98, OpImage = 100,
       OpImageQuerySizeLod = 103, OpImageQuerySize = 104, OpImageQueryLod = 105, OpImageQueryLevels = 106, OpImageQuerySamples = 107, SCUniformConstant = 0 };
static int texel_read_op(uint32_t op) {   // a read whose result is the texel vector (operand 3 the image or sampled image)
    return op == OpImageSampleImplicitLod || op == OpImageSampleExplicitLod || op == OpImageSampleProjImplicitLod || op == OpImageSampleProjExplicitLod
        || op == OpImageFetch || op == OpImageGather || op == OpImageRead;
}
uint32_t *vka_spv_img_retype(const uint32_t *w, size_t nw, uint32_t base, uint64_t umask, uint64_t smask, size_t *out_nw, char *err, size_t errn) {
#define FAIL(...) do { snprintf(err, errn, __VA_ARGS__); goto fail; } while (0)
    uint32_t *cls = NULL, *bind = NULL, *set = NULL, *ty = NULL, *rt = NULL, *ptee = NULL, *si_of = NULL, *limg = NULL; vec_t o = {0};
    // cls[id]: 1 uint / 2 int (bit 4: a retyped variable, else a loaded image; bit 5: a sampled image); ty[id]: components of a float scalar / vector type; rt[id]: an id's
    // result type; si_of[id]: the image type of sampled image type id
    if (nw < 5 || w[0] != 0x07230203) { snprintf(err, errn, "not SPIR-V"); return NULL; }
    uint32_t bound = w[3];
    if ((umask | smask) == 0 || (umask & smask)) { snprintf(err, errn, "no image, or an image both uint and int"); return NULL; }
    if (!(cls = calloc(bound, 4)) || !(bind = calloc(bound, 4)) || !(set = calloc(bound, 4)) || !(ty = calloc(bound, 4)) || !(rt = calloc(bound, 4)) || !(ptee = calloc(bound, 4))
        || !(si_of = calloc(bound, 4)) || !(limg = calloc(bound, 4))) FAIL("out of memory");
    for (uint32_t i = 0; i < bound; i++) bind[i] = set[i] = ~0u;
    enum { MAXIMG = 16 };
    struct { uint32_t f[8]; } img[MAXIMG]; uint32_t img_id[MAXIMG]; int nimg = 0;   // every OpTypeImage: its 8 operand words after the result (sampled type .. format)
    uint32_t t_f32 = 0, t_int[2] = {0}, t_ivec[2][5] = {{0}};
    size_t first_fn = nw;
    for (size_t i = 5; i < nw;) {
        uint32_t op = w[i] & 0xffff, len = w[i] >> 16;
        if (!len || i + len > nw) FAIL("bad instruction at word %zu", i);
        if (op == OpDecorate && len >= 4 && w[i + 1] < bound) { if (w[i + 2] == DecBinding) bind[w[i + 1]] = w[i + 3]; else if (w[i + 2] == DecDescriptorSet) set[w[i + 1]] = w[i + 3]; }
        else if (op == OpTypeFloat && len >= 3 && w[i + 2] == 32 && w[i + 1] < bound) { t_f32 = w[i + 1]; ty[t_f32] = 1; }
        else if (op == OpTypeInt && len >= 4 && w[i + 2] == 32) t_int[w[i + 3] ? 1 : 0] = w[i + 1];
        else if (op == OpTypeVector && len >= 4 && w[i + 3] >= 2 && w[i + 3] <= 4 && w[i + 1] < bound) {
            if (w[i + 2] == t_f32 && t_f32) ty[w[i + 1]] = w[i + 3];
            for (int c = 0; c < 2; c++) if (w[i + 2] == t_int[c] && t_int[c]) t_ivec[c][w[i + 3]] = w[i + 1];
        }
        else if (op == OpTypeImage && len >= 9 && w[i + 1] < bound) { if (nimg == MAXIMG) FAIL("more than %d image types", MAXIMG); img_id[nimg] = w[i + 1]; memset(img[nimg].f, 0, 32); memcpy(img[nimg].f, w + i + 2, 7 * 4); nimg++; }
        else if (op == OpTypeSampledImage && len >= 3 && w[i + 1] < bound) si_of[w[i + 1]] = w[i + 2];
        else if (op == OpTypePointer && len >= 4 && w[i + 2] == SCUniformConstant && w[i + 1] < bound) ptee[w[i + 1]] = w[i + 3];
        else if (op == OpFunction && first_fn == nw) first_fn = i;
        if ((i >= first_fn || op == OpConstant || op == OpConstantComposite || op == OpConstantNull || op == OpUndef) && len >= 3 && w[i + 1] < bound && w[i + 2] < bound
            && op != OpStore && op != OpImageWrite && op != OpDecorate && op != OpName && op != OpFunction) rt[w[i + 2]] = w[i + 1];
        i += len;
    }
    for (int c = 0; c < 2; c++) t_ivec[c][1] = t_int[c];
    // The variables to retype: set 0, binding base + n of a mask, a pointer to a float, non-arrayed, unknown-format storage image (Sampled 2), a float sampled image (Sampled 1)
    // or a sampled image type of one (a combined image and sampler)
    enum { MAXV = 64 };
    uint32_t vid[MAXV], vimg[MAXV]; int nv = 0; uint64_t found = 0;
    for (size_t i = 5; i < first_fn;) {
        uint32_t op = w[i] & 0xffff, len = w[i] >> 16;
        if (op == OpVariable && len >= 4 && w[i + 3] == SCUniformConstant && w[i + 2] < bound && w[i + 1] < bound) {
            uint32_t id = w[i + 2], b = bind[id];
            if (set[id] == 0 && b >= base && b - base < 64 && ((umask | smask) >> (b - base) & 1)) {
                uint32_t pt = ptee[w[i + 1]]; int comb = 0;
                if (pt && pt < bound && si_of[pt]) { pt = si_of[pt]; comb = 1; }
                int k = 0; while (k < nimg && img_id[k] != pt) k++;
                if (k == nimg) FAIL("binding %u is not an image (or an array of them)", b);
                const uint32_t *f = img[k].f;   // sampled type, dim, depth, arrayed, ms, sampled, format
                int storage = f[5] == 2 && f[6] == 0 && !comb, sampled = f[5] == 1 && f[2] != 1;
                if (f[0] != t_f32 || !(storage || sampled)) FAIL("binding %u is not a float storage image of unknown format or a float texture", b);
                if (nv == MAXV) FAIL("too many images");
                int c = umask >> (b - base) & 1 ? 0 : 1;
                cls[id] = (uint32_t)(c + 1) | 16 | (comb ? 32 : 0); vid[nv] = id; vimg[nv++] = (uint32_t)k;
                found |= 1ull << (b - base);
            }
        }
        i += len;
    }
    if (found != (umask | smask)) FAIL("bindings %#llx are not image or texture variables", (unsigned long long)((umask | smask) & ~found));
    // New ids: the integer scalar / vector types the module lacks, an integer twin of each image type taken (or the existing one), its sampled image type (for a texture),
    // and pointers to them
    uint32_t nb = bound, mk_t[2][5] = {{0}}, need[2] = {0};
    for (int k = 0; k < nv; k++) need[(cls[vid[k]] & 3) - 1] = 1;
    for (int c = 0; c < 2; c++) if (need[c]) for (int n = 1; n <= 4; n++) if (!t_ivec[c][n]) t_ivec[c][n] = mk_t[c][n] = nb++;
    uint32_t twin[MAXIMG][2] = {{0}}, mk_twin[MAXIMG][2] = {{0}}, ptwin[MAXIMG][2] = {{0}}, mk_ptwin[MAXIMG][2] = {{0}};
    uint32_t stwin[MAXIMG][2] = {{0}}, mk_stwin[MAXIMG][2] = {{0}}, pstwin[MAXIMG][2] = {{0}}, mk_pstwin[MAXIMG][2] = {{0}};
    for (int k = 0; k < nv; k++) {
        int c = (cls[vid[k]] & 3) - 1, m = (int)vimg[k], comb = (cls[vid[k]] & 32) != 0;
        if (!twin[m][c]) {
            for (int j = 0; j < nimg; j++) if (img[j].f[0] == t_int[c] && t_int[c] && !memcmp(img[j].f + 1, img[m].f + 1, 6 * 4)) twin[m][c] = img_id[j];
            if (!twin[m][c]) twin[m][c] = mk_twin[m][c] = nb++;
            if (img[m].f[5] == 1) {   // a texture: its sampled image type (OpSampledImage of a separate one makes it too)
                for (uint32_t x = 0; x < bound && !mk_twin[m][c] && !stwin[m][c]; x++) if (si_of[x] == twin[m][c]) stwin[m][c] = x;
                if (!stwin[m][c]) stwin[m][c] = mk_stwin[m][c] = nb++;
            }
        }
        uint32_t (*pt)[2] = comb ? pstwin : ptwin, (*mk)[2] = comb ? mk_pstwin : mk_ptwin, pointee = comb ? stwin[m][c] : twin[m][c];
        if (pt[m][c]) continue;
        for (uint32_t p = 0; p < bound && !pt[m][c]; p++) if (ptee[p] == pointee && pointee < bound) pt[m][c] = p;
        if (!pt[m][c]) pt[m][c] = mk[m][c] = nb++;
    }
    // Pass 2: copy, retyping (the new types and the moved variables go right before the first function)
    if (!put_n(&o, w, 5)) FAIL("out of memory");
    for (size_t i = 5; i < nw;) {
        uint32_t op = w[i] & 0xffff, len = w[i] >> 16; const uint32_t *in = w + i;
        if (i == first_fn) {
            for (int c = 0; c < 2; c++) {
                if (mk_t[c][1]) { uint32_t x[4] = {4u << 16 | OpTypeInt, mk_t[c][1], 32, (uint32_t)c}; if (!put_n(&o, x, 4)) FAIL("out of memory"); }
                for (int n = 2; n <= 4; n++) if (mk_t[c][n]) { uint32_t x[4] = {4u << 16 | OpTypeVector, mk_t[c][n], t_ivec[c][1], (uint32_t)n}; if (!put_n(&o, x, 4)) FAIL("out of memory"); }
            }
            for (int m = 0; m < nimg; m++) for (int c = 0; c < 2; c++) {
                if (mk_twin[m][c]) { uint32_t x[9] = {9u << 16 | OpTypeImage, mk_twin[m][c], t_ivec[c][1]}; memcpy(x + 3, img[m].f + 1, 6 * 4); if (!put_n(&o, x, 9)) FAIL("out of memory"); }
                if (mk_stwin[m][c]) { uint32_t x[3] = {3u << 16 | OpTypeSampledImage, mk_stwin[m][c], twin[m][c]}; if (!put_n(&o, x, 3)) FAIL("out of memory"); }
                if (mk_ptwin[m][c]) { uint32_t x[4] = {4u << 16 | OpTypePointer, mk_ptwin[m][c], SCUniformConstant, twin[m][c]}; if (!put_n(&o, x, 4)) FAIL("out of memory"); }
                if (mk_pstwin[m][c]) { uint32_t x[4] = {4u << 16 | OpTypePointer, mk_pstwin[m][c], SCUniformConstant, stwin[m][c]}; if (!put_n(&o, x, 4)) FAIL("out of memory"); }
            }
            for (int k = 0; k < nv; k++) { int c = (cls[vid[k]] & 3) - 1; uint32_t x[4] = {4u << 16 | OpVariable, cls[vid[k]] & 32 ? pstwin[vimg[k]][c] : ptwin[vimg[k]][c], vid[k], SCUniformConstant};
                                           if (!put_n(&o, x, 4)) FAIL("out of memory"); }
        }
        if (op == OpVariable && len >= 4 && w[i + 2] < bound && cls[w[i + 2]] && i < first_fn) { i += len; continue; }   // re-emitted above
        if (op == OpLoad && len >= 4 && w[i + 3] < bound && (cls[w[i + 3]] & 16) && w[i + 2] < bound) {
            uint32_t v = w[i + 3], c = (cls[v] & 3) - 1; int k = 0; while (vid[k] != v) k++;
            cls[w[i + 2]] = (c + 1) | (cls[v] & 32); limg[w[i + 2]] = vimg[k] + 1;
            if (!put_n(&o, in, len)) FAIL("out of memory");
            o.w[o.n - len + 1] = cls[v] & 32 ? stwin[vimg[k]][c] : twin[vimg[k]][c];
            i += len; continue;
        }
        // a copy of a loaded image is the same image under another id (the dynamic slot arrays' select chains copy the element they load, 71e82538): it takes the twin type too.
        // Octopath Traveler 0's 43 particle vertex shaders stopped here and read their integer textures through float views, which convert the values: the boost effect's particles
        // took garbage positions and sizes and covered the battle
        if (op == OpCopyObject && len == 4 && w[i + 3] < bound && cls[w[i + 3]] && !(cls[w[i + 3]] & 16) && limg[w[i + 3]] && w[i + 2] < bound) {
            uint32_t x3 = w[i + 3], c = (cls[x3] & 3) - 1, m = limg[x3] - 1;
            cls[w[i + 2]] = cls[x3]; limg[w[i + 2]] = limg[x3];
            if (!put_n(&o, in, len)) FAIL("out of memory");
            o.w[o.n - len + 1] = cls[x3] & 32 ? stwin[m][c] : twin[m][c];
            i += len; continue;
        }
        if ((op == OpSampledImage || op == OpImage) && len >= 4 && w[i + 3] < bound && cls[w[i + 3]] && w[i + 2] < bound) {   // a texture and a sampler combined, or the image of a combined one
            uint32_t x3 = w[i + 3], c = (cls[x3] & 3) - 1, m = limg[x3] - 1;
            if (!limg[x3] || (op == OpSampledImage) == ((cls[x3] & 32) != 0)) FAIL("opcode %u on a retyped image of the other kind (id %u)", op, x3);
            if (op == OpSampledImage && !stwin[m][c]) FAIL("a storage image combined with a sampler (id %u)", x3);
            cls[w[i + 2]] = (c + 1) | (op == OpSampledImage ? 32 : 0); limg[w[i + 2]] = m + 1;
            if (!put_n(&o, in, len)) FAIL("out of memory");
            o.w[o.n - len + 1] = op == OpSampledImage ? stwin[m][c] : twin[m][c];
            i += len; continue;
        }
        if (texel_read_op(op) && len >= 5 && w[i + 3] < bound && cls[w[i + 3]]) {
            uint32_t c = (cls[w[i + 3]] & 3) - 1, ft = w[i + 1], r = w[i + 2], n = ft < bound ? ty[ft] : 0, tmp = nb++;
            if (!n) FAIL("a read of a retyped image into a non-float type %u", ft);
            if (!put_n(&o, in, len)) FAIL("out of memory");
            o.w[o.n - len + 1] = t_ivec[c][n]; o.w[o.n - len + 2] = tmp;
            uint32_t x[4] = {4u << 16 | OpBitcast, ft, r, tmp}; if (!put_n(&o, x, 4)) FAIL("out of memory");
            i += len; continue;
        }
        if (op == OpImageWrite && len >= 4 && w[i + 1] < bound && cls[w[i + 1]]) {
            uint32_t c = (cls[w[i + 1]] & 3) - 1, tx = w[i + 3], ft = tx < bound ? rt[tx] : 0, n = ft && ft < bound ? ty[ft] : 0, tmp = nb++;
            if (!n) FAIL("a write of a non-float texel (id %u) into a retyped image", tx);
            uint32_t x[4] = {4u << 16 | OpBitcast, t_ivec[c][n], tmp, tx}; if (!put_n(&o, x, 4)) FAIL("out of memory");
            if (!put_n(&o, in, len)) FAIL("out of memory");
            o.w[o.n - len + 3] = tmp;
            i += len; continue;
        }
        int query = op == OpImageQuerySize || op == OpImageQuerySizeLod || op == OpImageQueryLevels || op == OpImageQuerySamples || op == OpImageQueryLod;   // (the image operand only: their results are integers, or the LOD)
        if (!query && op != OpName && op != OpMemberName && op != OpEntryPoint && op != OpDecorate && op != OpMemberDecorate && op != OpDecorateId && op != OpDecorateString
            && op != OpMemberDecorateString && i >= first_fn)
            for (uint32_t k = 1; k < len; k++) if (!(op == OpExtInst && k == 4) && w[i + k] < bound && cls[w[i + k]]) FAIL("opcode %u uses a retyped image (id %u)", op, w[i + k]);
        if (!put_n(&o, in, len)) FAIL("out of memory");
        i += len;
    }
    o.w[3] = nb;
    free(cls); free(bind); free(set); free(ty); free(rt); free(ptee); free(si_of); free(limg);
    *out_nw = o.n; return o.w;
fail:
    free(cls); free(bind); free(set); free(ty); free(rt); free(ptee); free(si_of); free(limg); free(o.w);
    return NULL;
#undef FAIL
}

// vka_spv_img_floatize, the other direction of vka_spv_img_retype. Without a format for a surface access the translator types it as an integer image: a raw
// access (SULD.B / SUST.B) as R32Uint / R32G32Uint / R32G32B32A32Uint by its size, a formatted one (SULD.D) through a handle the shader facts do not answer as R32G32B32A32Uint.
// Bound to a float texture, such a binding asks for an integer view of the same texel layout (vka_tex.c class_twin: R16G16B16A16_UINT for RGBA16F), and both kinds read
// garbage: a raw 64-bit access wants the texel's 64 bits as two 32-bit words (Eden binds an R32G32_UINT view, ImageView::StorageView), a formatted one the texel converted to
// 32-bit floats in its registers. FINAL FANTASY RESONANCE's translucency lighting volume compute shader bdb8115dd17093e7 reads its RGBA16F 32x32x32 volumes both ways and
// wrote NaN into them every frame (igawa6/peanuts-native#489: the burning castle's fire blue-white, the bloom washing the picture out). So for a dispatch that binds float
// textures there, the integer storage images at set 0 bindings base + n (n in fmask) become float images of unknown format (viewed in the texture's own format), and each read
// hands the shader the bits the Switch does: the raw texel, its halves packed (PackHalf2x16), when the texture is RGBA16F (h4mask) and the image R32G32 or RG16F (h2mask) and
// R32; otherwise the floats, bit-cast. Writes the other way (raw RGBA16F: UnpackHalf2x16; formatted: four lanes bit-cast). Non-arrayed single-sample storage images only;
// an atomic, a copy into memory, a call argument or a narrower write refuses the module (the caller keeps the base one)
uint32_t *vka_spv_img_floatize(const uint32_t *w, size_t nw, uint32_t base, uint64_t fmask, uint64_t h4mask, uint64_t h2mask, size_t *out_nw, char *err, size_t errn) {
#define FAIL(...) do { snprintf(err, errn, __VA_ARGS__); goto fail; } while (0)
    enum { F_Capability = 17, F_ExtInstImport = 11, F_TypeInt = 21, F_TypeFloat = 22, F_TypeVector = 23, F_TypeImage = 25, F_TypePointer = 32, F_Variable = 59, F_Load = 61,
           F_CopyObject = 83, F_ImageRead = 98, F_ImageWrite = 99, F_VectorShuffle = 79, F_CompositeConstruct = 80, F_CompositeExtract = 81, F_Bitcast = 124, F_ExtInst = 12,
           F_Function = 54, F_Decorate = 71, F_ImageQuerySizeLod = 103, F_ImageQuerySize = 104, F_Name = 5, F_EntryPoint = 15,
           CapReadNoFmt = 55, CapWriteNoFmt = 56, G_PackHalf2x16 = 58, G_UnpackHalf2x16 = 62, FmtUnknown = 0, FmtR32ui = 33, FmtRg32ui = 35, FmtR32i = 24, FmtRg32i = 25 };
    uint32_t *bind = NULL, *set = NULL, *ptee = NULL, *rt = NULL, *mode = NULL, *vec_of = NULL; vec_t o = {0};
    // mode[id]: 1 + the index in fz[] of a retyped variable, or of the image a loaded / copied id is; vec_of[id]: the lane count of a vector type
    if (nw < 5 || w[0] != 0x07230203) { snprintf(err, errn, "not SPIR-V"); return NULL; }
    uint32_t bound = w[3];
    if (!fmask) { snprintf(err, errn, "no image"); return NULL; }
    if (!(bind = calloc(bound, 4)) || !(set = calloc(bound, 4)) || !(ptee = calloc(bound, 4)) || !(rt = calloc(bound, 4)) || !(mode = calloc(bound, 4)) || !(vec_of = calloc(bound, 4)))
        FAIL("out of memory");
    for (uint32_t i = 0; i < bound; i++) bind[i] = set[i] = ~0u;
    enum { MAXIMG = 16, MAXV = 16 };
    uint32_t img_id[MAXIMG], img_f[MAXIMG][7]; int nimg = 0;   // OpTypeImage operands after the result: sampled type, dim, depth, arrayed, ms, sampled, format
    uint32_t t_f32 = 0, t_u32 = 0, t_i32 = 0, t_fv[5] = {0}, t_uv[5] = {0}, glsl = 0; int cap_r = 0, cap_w = 0;
    size_t first_fn = nw;
    for (size_t i = 5; i < nw;) {
        uint32_t op = w[i] & 0xffff, len = w[i] >> 16;
        if (!len || i + len > nw) FAIL("bad instruction at word %zu", i);
        if (op == F_Capability && len == 2) { if (w[i + 1] == CapReadNoFmt) cap_r = 1; if (w[i + 1] == CapWriteNoFmt) cap_w = 1; }
        else if (op == F_ExtInstImport && len >= 6 && !memcmp(w + i + 2, "GLSL.std.450", 13)) glsl = w[i + 1];
        else if (op == F_Decorate && len >= 4 && w[i + 1] < bound) { if (w[i + 2] == DecBinding) bind[w[i + 1]] = w[i + 3]; else if (w[i + 2] == DecDescriptorSet) set[w[i + 1]] = w[i + 3]; }
        else if (op == F_TypeFloat && len >= 3 && w[i + 2] == 32) t_f32 = w[i + 1];
        else if (op == F_TypeInt && len >= 4 && w[i + 2] == 32) { if (w[i + 3]) t_i32 = w[i + 1]; else t_u32 = w[i + 1]; }
        else if (op == F_TypeVector && len >= 4 && w[i + 3] >= 2 && w[i + 3] <= 4 && w[i + 1] < bound) {
            if (w[i + 2] == t_f32 && t_f32) t_fv[w[i + 3]] = w[i + 1];
            if (w[i + 2] == t_u32 && t_u32) t_uv[w[i + 3]] = w[i + 1];
            vec_of[w[i + 1]] = w[i + 3];
        }
        else if (op == F_TypeImage && len >= 9 && w[i + 1] < bound) { if (nimg == MAXIMG) FAIL("more than %d image types", MAXIMG); img_id[nimg] = w[i + 1]; memcpy(img_f[nimg], w + i + 2, 7 * 4); nimg++; }
        else if (op == F_TypePointer && len >= 4 && w[i + 2] == SCUniformConstant && w[i + 1] < bound) ptee[w[i + 1]] = w[i + 3];
        else if (op == F_Function && first_fn == nw) first_fn = i;
        if (i >= first_fn && len >= 3 && w[i + 1] < bound && w[i + 2] < bound && op != OpStore && op != F_ImageWrite && op != F_Name && op != F_Function && op != F_Decorate) rt[w[i + 2]] = w[i + 1];
        i += len;
    }
    if (!t_f32 || !t_u32) FAIL("no 32-bit float or uint type");
    t_fv[1] = t_f32; t_uv[1] = t_u32;
    // The variables: set 0, binding base + n of fmask, a pointer to a non-arrayed, single-sample integer storage image
    struct { uint32_t var, k, raw; } fz[MAXV]; int nv = 0; uint64_t found = 0; int need_glsl = 0;
    for (size_t i = 5; i < first_fn;) {
        uint32_t op = w[i] & 0xffff, len = w[i] >> 16;
        if (op == F_Variable && len >= 4 && w[i + 3] == SCUniformConstant && w[i + 2] < bound && w[i + 1] < bound) {
            uint32_t id = w[i + 2], b = bind[id];
            if (set[id] == 0 && b >= base && b - base < 64 && (fmask >> (b - base) & 1)) {
                uint32_t pt = ptee[w[i + 1]]; int k = 0; while (k < nimg && img_id[k] != pt) k++;
                if (k == nimg) FAIL("binding %u is not an image", b);
                const uint32_t *f = img_f[k];
                if ((f[0] != t_u32 && (f[0] != t_i32 || !t_i32)) || f[3] || f[4] || f[5] != 2) FAIL("binding %u is not a non-arrayed integer storage image", b);
                if (nv == MAXV) FAIL("too many images");
                uint32_t n = b - base, raw = 0;
                if ((h4mask >> n & 1) && (f[6] == FmtRg32ui || f[6] == FmtRg32i)) raw = 2;      // two words: the four halves of an RGBA16F texel
                else if ((h2mask >> n & 1) && (f[6] == FmtR32ui || f[6] == FmtR32i)) raw = 1;   // one word: the two halves of an RG16F texel
                if (raw) need_glsl = 1;
                fz[nv].var = id; fz[nv].k = (uint32_t)k; fz[nv].raw = raw; mode[id] = (uint32_t)nv + 1; nv++;
                found |= 1ull << n;
            }
        }
        i += len;
    }
    if (found != fmask) FAIL("bindings %#llx are not image variables", (unsigned long long)(fmask & ~found));
    if (need_glsl && !glsl) FAIL("no GLSL.std.450 import for the half packing");
    // New ids: the float vec2 / vec4 and uint vec2 the module lacks, a float twin (unknown format) of each image type taken, a pointer to it
    uint32_t nb = bound, mk_fv[5] = {0}, mk_uv2 = 0;
    for (int n = 2; n <= 4; n += 2) if (!t_fv[n]) t_fv[n] = mk_fv[n] = nb++;
    if (!t_uv[2]) t_uv[2] = mk_uv2 = nb++;
    uint32_t twin[MAXIMG] = {0}, mk_twin[MAXIMG] = {0}, ptwin[MAXIMG] = {0}, mk_ptwin[MAXIMG] = {0};
    for (int v = 0; v < nv; v++) {
        int k = (int)fz[v].k; if (twin[k]) continue;
        for (int j = 0; j < nimg; j++) if (img_f[j][0] == t_f32 && !memcmp(img_f[j] + 1, img_f[k] + 1, 5 * 4) && img_f[j][6] == FmtUnknown) twin[k] = img_id[j];
        // (two integer image types that differ only in their format, R32G32Uint and R32G32B32A32Uint of one dimension, share one new twin and its pointer: a second identical
        // OpTypeImage or OpTypePointer is invalid SPIR-V, "Duplicate non-aggregate type declarations")
        for (int j = 0; j < nimg && !twin[k]; j++) if (j != k && mk_twin[j] && !memcmp(img_f[j] + 1, img_f[k] + 1, 5 * 4)) { twin[k] = twin[j]; ptwin[k] = ptwin[j]; }
        if (!twin[k]) twin[k] = mk_twin[k] = nb++;
        for (uint32_t p = 0; p < bound && !ptwin[k]; p++) if (ptee[p] == twin[k] && twin[k] < bound) ptwin[k] = p;
        if (!ptwin[k]) ptwin[k] = mk_ptwin[k] = nb++;
    }
    // Pass 2: copy, retyping (the capabilities first, the new types and the moved variables right before the first function)
    if (!put_n(&o, w, 5)) FAIL("out of memory");
    if (!cap_r) { uint32_t x[2] = {2u << 16 | F_Capability, CapReadNoFmt}; if (!put_n(&o, x, 2)) FAIL("out of memory"); }
    if (!cap_w) { uint32_t x[2] = {2u << 16 | F_Capability, CapWriteNoFmt}; if (!put_n(&o, x, 2)) FAIL("out of memory"); }
    for (size_t i = 5; i < nw;) {
        uint32_t op = w[i] & 0xffff, len = w[i] >> 16; const uint32_t *in = w + i;
        if (i == first_fn) {
            for (int n = 2; n <= 4; n += 2) if (mk_fv[n]) { uint32_t x[4] = {4u << 16 | F_TypeVector, mk_fv[n], t_f32, (uint32_t)n}; if (!put_n(&o, x, 4)) FAIL("out of memory"); }
            if (mk_uv2) { uint32_t x[4] = {4u << 16 | F_TypeVector, mk_uv2, t_u32, 2}; if (!put_n(&o, x, 4)) FAIL("out of memory"); }
            for (int k = 0; k < nimg; k++) {
                if (mk_twin[k]) { uint32_t x[9] = {9u << 16 | F_TypeImage, mk_twin[k], t_f32}; memcpy(x + 3, img_f[k] + 1, 5 * 4); x[8] = FmtUnknown; if (!put_n(&o, x, 9)) FAIL("out of memory"); }
                if (mk_ptwin[k]) { uint32_t x[4] = {4u << 16 | F_TypePointer, mk_ptwin[k], SCUniformConstant, twin[k]}; if (!put_n(&o, x, 4)) FAIL("out of memory"); }
            }
            for (int v = 0; v < nv; v++) { uint32_t x[4] = {4u << 16 | F_Variable, ptwin[fz[v].k], fz[v].var, SCUniformConstant}; if (!put_n(&o, x, 4)) FAIL("out of memory"); }
        }
        if (op == F_Variable && len >= 4 && w[i + 2] < bound && mode[w[i + 2]] && i < first_fn) { i += len; continue; }   // re-emitted above
        if ((op == F_Load || op == F_CopyObject) && len == 4 && w[i + 3] < bound && mode[w[i + 3]] && w[i + 2] < bound) {   // the image, or a copy of it
            uint32_t v = mode[w[i + 3]] - 1; mode[w[i + 2]] = v + 1;
            if (!put_n(&o, in, len)) FAIL("out of memory");
            o.w[o.n - len + 1] = twin[fz[v].k];
            i += len; continue;
        }
        if (op == F_ImageRead && len >= 5 && w[i + 3] < bound && mode[w[i + 3]] && i >= first_fn) {
            uint32_t v = mode[w[i + 3]] - 1, ty = w[i + 1], r = w[i + 2], n = ty < bound ? (vec_of[ty] ? vec_of[ty] : ty == t_u32 || (ty == t_i32 && t_i32) ? 1 : 0) : 0;
            if (!n || !t_uv[n]) FAIL("a read of image binding %u into type %u", bind[fz[v].var], ty);
            uint32_t tmp = nb++, bits;
            if (!put_n(&o, in, len)) FAIL("out of memory");
            o.w[o.n - len + 1] = t_fv[4]; o.w[o.n - len + 2] = tmp;
            if (fz[v].raw) {   // the texel's halves packed into its words
                uint32_t a = nb++, lo = nb++, hi = lo;
                uint32_t x1[7] = {7u << 16 | F_VectorShuffle, t_fv[2], a, tmp, tmp, 0, 1}, x2[6] = {6u << 16 | F_ExtInst, t_u32, lo, glsl, G_PackHalf2x16, a};
                if (!put_n(&o, x1, 7) || !put_n(&o, x2, 6)) FAIL("out of memory");
                if (fz[v].raw == 2) { uint32_t c = nb++; hi = nb++;
                    uint32_t y1[7] = {7u << 16 | F_VectorShuffle, t_fv[2], c, tmp, tmp, 2, 3}, y2[6] = {6u << 16 | F_ExtInst, t_u32, hi, glsl, G_PackHalf2x16, c};
                    if (!put_n(&o, y1, 7) || !put_n(&o, y2, 6)) FAIL("out of memory"); }
                if (n == 1) bits = lo;
                else { bits = nb++; uint32_t x[7] = {(3u + n) << 16 | F_CompositeConstruct, t_uv[n], bits, lo, hi, lo, hi}; if (!put_n(&o, x, 3 + n)) FAIL("out of memory"); }   // (lanes past the texel's words: repeated)
            } else if (n == 4) { bits = nb++; uint32_t x[4] = {4u << 16 | F_Bitcast, t_uv[4], bits, tmp}; if (!put_n(&o, x, 4)) FAIL("out of memory"); }
            else {   // fewer lanes: the first n floats
                uint32_t part = nb++; bits = nb++;
                if (n == 1) { uint32_t x[5] = {5u << 16 | F_CompositeExtract, t_f32, part, tmp, 0}; if (!put_n(&o, x, 5)) FAIL("out of memory"); }
                else { if (!t_fv[n]) FAIL("no float vector of %u", n); uint32_t x[9] = {(5u + n) << 16 | F_VectorShuffle, t_fv[n], part, tmp, tmp, 0, 1, 2, 3}; if (!put_n(&o, x, 5 + n)) FAIL("out of memory"); }
                uint32_t y[4] = {4u << 16 | F_Bitcast, t_uv[n], bits, part}; if (!put_n(&o, y, 4)) FAIL("out of memory");
            }
            uint32_t z[4] = {4u << 16 | (ty == t_uv[n] ? F_CopyObject : F_Bitcast), ty, r, bits}; if (!put_n(&o, z, 4)) FAIL("out of memory");   // (an int vector: bit-cast)
            i += len; continue;
        }
        if (op == F_ImageWrite && len >= 4 && w[i + 1] < bound && mode[w[i + 1]] && i >= first_fn) {
            uint32_t v = mode[w[i + 1]] - 1, tx = w[i + 3], ty = tx < bound ? rt[tx] : 0, n = ty && ty < bound ? (vec_of[ty] ? vec_of[ty] : 1) : 0, fv = nb++;
            if (fz[v].raw == 2 && n >= 2 && t_uv[n]) {   // two words: four halves
                uint32_t u = nb++, lo = nb++, hi = nb++, a = nb++, c = nb++;
                uint32_t x0[4] = {4u << 16 | F_Bitcast, t_uv[n], u, tx};
                uint32_t x1[5] = {5u << 16 | F_CompositeExtract, t_u32, lo, u, 0}, x2[5] = {5u << 16 | F_CompositeExtract, t_u32, hi, u, 1};
                uint32_t x3[6] = {6u << 16 | F_ExtInst, t_fv[2], a, glsl, G_UnpackHalf2x16, lo}, x4[6] = {6u << 16 | F_ExtInst, t_fv[2], c, glsl, G_UnpackHalf2x16, hi};
                uint32_t x5[9] = {9u << 16 | F_VectorShuffle, t_fv[4], fv, a, c, 0, 1, 2, 3};
                if (!put_n(&o, x0, 4) || !put_n(&o, x1, 5) || !put_n(&o, x2, 5) || !put_n(&o, x3, 6) || !put_n(&o, x4, 6) || !put_n(&o, x5, 9)) FAIL("out of memory");
            } else if (!fz[v].raw && n == 4) { uint32_t x[4] = {4u << 16 | F_Bitcast, t_fv[4], fv, tx}; if (!put_n(&o, x, 4)) FAIL("out of memory"); }
            else FAIL("a write of %u lanes into image binding %u", n, bind[fz[v].var]);
            if (!put_n(&o, in, len)) FAIL("out of memory");
            o.w[o.n - len + 3] = fv;
            i += len; continue;
        }
        int query = op == F_ImageQuerySize || op == F_ImageQuerySizeLod;   // (the image operand only: their results are integers)
        if (!query && op != F_Name && op != OpMemberName && op != F_EntryPoint && op != F_Decorate && op != OpMemberDecorate && op != OpDecorateId && op != OpDecorateString
            && op != OpMemberDecorateString && i >= first_fn)
            for (uint32_t k = 1; k < len; k++) if (!(op == F_ExtInst && k == 4) && w[i + k] < bound && mode[w[i + k]]) FAIL("opcode %u uses a retyped image (id %u)", op, w[i + k]);
        if (!put_n(&o, in, len)) FAIL("out of memory");
        i += len;
    }
    o.w[3] = nb;
    free(bind); free(set); free(ptee); free(rt); free(mode); free(vec_of);
    *out_nw = o.n; return o.w;
fail:
    free(bind); free(set); free(ptee); free(rt); free(mode); free(vec_of); free(o.w);
    return NULL;
#undef FAIL
}


// vka_spv_instance: an instanced variant of a vertex or pixel shader (vka_draw.c's instanced runs, DM_VK_INSTANCE). Draws that repeat one mesh with only one uniform
// block's offset changed become one instanced draw: every read of the block at `binding` (the translator's vec4 data[4096] constant buffer) goes to data[i + d],
// d (vec4 units) a uint vertex input at location `loc`, fed per instance by the replay, and passed on as a flat uint output at the same location; in the pixel shader a
// flat uint input at `loc`. Checked against a Python reference built on SPIRV-Tools (for Donkey Kong Bananza's 14 most used
// pairs both give the same module byte for byte once reassembled, and spirv-val accepts it), made at pipeline time. Where a read of the block could not be moved (a chain with one index, a load of the whole
// block, the block handed to a function) this refuses the shader instead
enum { OpTypeVoid = 19, OpTypeForwardPointerX = 39, OpFunctionCall = 57, OpIAdd = 128, DecFlat = 14, BIInstanceIndex = 43 };
static int no_result(uint32_t op) {   // function-body instructions without a result type (the rest carry [type, result] in words 1-2)
    return op == OpStore || op == OpBranch || op == OpBranchConditional || op == OpSwitch || op == OpReturn || op == OpReturnValue || op == OpKill || op == OpUnreachable
        || op == OpSelectionMerge || op == OpLoopMerge || op == OpLabel || op == OpCopyMemory || op == OpCopyMemorySized || op == OpImageWrite || op == OpAtomicStore
        || op == OpTerminateInvocation || op == OpFunctionEnd || op == 224 || op == 225 || op == 8 || op == 317 || op == 5380 || op == 218 || op == 219;
}
uint32_t *vka_spv_instance(const uint32_t *w, size_t nw, uint32_t binding, uint32_t loc, size_t *out_nw, char *err, size_t errn) {
#undef FAIL
#define FAIL(...) do { snprintf(err, errn, __VA_ARGS__); goto fail; } while (0)
    uint32_t *type_of = NULL; vec_t o = {0};
    if (nw < 5 || w[0] != 0x07230203) { snprintf(err, errn, "not SPIR-V"); return NULL; }
    uint32_t bound = w[3];
    if (!(type_of = calloc(bound, 4))) { snprintf(err, errn, "out of memory"); return NULL; }
    // Pass 1: the stage and entry point, the block's variable, the int types, the places the additions go, the result type of every value an index can be
    int model = -1; uint32_t entry = 0, var = 0, t_u = 0, t_s = 0;
    size_t first_type = 0, first_dec = 0, first_fn = 0, last_gvar = 0;
    for (size_t i = 5; i < nw;) {
        uint32_t op = w[i] & 0xffff, len = w[i] >> 16;
        if (!len || i + len > nw) FAIL("bad instruction at word %zu", i);
        if (op == OpEntryPoint && model < 0 && len >= 3) { model = (int)w[i + 1]; entry = w[i + 2]; }
        else if (op == OpDecorate && len >= 4 && w[i + 2] == DecBinding && w[i + 3] == binding) var = w[i + 1];
        else if (op == OpDecorate && len >= 4 && w[i + 2] == DecLocation && w[i + 3] == loc) FAIL("location %u is taken", loc);
        else if (op == OpDecorate && len >= 4 && w[i + 2] == DecBuiltIn && w[i + 3] == BIInstanceIndex) FAIL("the shader reads its instance index");
        else if (op == OpTypeInt && len >= 4 && w[i + 2] == 32) { if (w[i + 3] && !t_s) t_s = w[i + 1]; else if (!w[i + 3] && !t_u) t_u = w[i + 1]; }
        if (op == OpDecorate && !first_dec) first_dec = i;
        if (op >= OpTypeVoid && op < OpTypeForwardPointerX && !first_type) first_type = i;
        if (op == OpFunction && !first_fn) first_fn = i;
        if (op == OpVariable && !first_fn) last_gvar = i;
        if ((op == OpConstant || op == OpSpecConstant) && len >= 3 && w[i + 2] < bound) type_of[w[i + 2]] = w[i + 1];
        else if (first_fn && op != OpFunction && !no_result(op) && len >= 3 && w[i + 2] < bound) type_of[w[i + 2]] = w[i + 1];
        i += len;
    }
    if (model != 0 && model != 4) FAIL("only vertex and pixel shaders (execution model %d)", model);
    if (!var) FAIL("no variable at binding %u", binding);
    if (!first_type || !first_dec || !first_fn || !last_gvar) FAIL("no types, decorations, functions or global variables");
    // New ids in the tool's order: uint (when missing), the Input pointer, the input; for a vertex shader the Output pointer and the output
    uint32_t nid = bound, u_new = 0;
    if (!t_u) t_u = u_new = nid++;
    uint32_t p_in = nid++, v_in = nid++, p_out = 0, v_out = 0;
    if (model == 0) { p_out = nid++; v_out = nid++; }
    // Pass 2: the module with the additions; per function the input loaded once (after the entry block's variables) and every chain into the block moved by it
    if (!put_n(&o, w, 5)) FAIL("out of memory");
    int in_fn = 0, need_load = 0; uint32_t fn = 0, ld = 0, ldi = 0, moved = 0;
    for (size_t i = 5; i < nw;) {
        uint32_t op = w[i] & 0xffff, len = w[i] >> 16;
        if (i == first_dec) {
            uint32_t d[] = {4u << 16 | OpDecorate, v_in, DecLocation, loc, 3u << 16 | OpDecorate, v_in, DecFlat};
            if (model == 0) { uint32_t dv[] = {4u << 16 | OpDecorate, v_in, DecLocation, loc, 4u << 16 | OpDecorate, v_out, DecLocation, loc, 3u << 16 | OpDecorate, v_out, DecFlat};
                              if (!put_n(&o, dv, 11)) FAIL("out of memory"); }
            else if (!put_n(&o, d, 7)) FAIL("out of memory");
        }
        if (op == OpFunction) { in_fn = 1; fn = w[i + 2]; need_load = 0; if (!put_n(&o, w + i, len)) FAIL("out of memory"); i += len; continue; }
        if (op == OpLabel && in_fn && !need_load && !ld) { need_load = 1; if (!put_n(&o, w + i, len)) FAIL("out of memory"); i += len; continue; }
        if (in_fn && need_load == 1 && op != OpVariable) {   // the entry block's loads, after its variables
            ld = nid++; ldi = t_s ? nid++ : 0;
            uint32_t l[] = {4u << 16 | OpLoad, t_u, ld, v_in}; if (!put_n(&o, l, 4)) FAIL("out of memory");
            if (ldi) { uint32_t b[] = {4u << 16 | OpBitcast, t_s, ldi, ld}; if (!put_n(&o, b, 4)) FAIL("out of memory"); }
            if (v_out && fn == entry) { uint32_t s[] = {3u << 16 | OpStore, v_out, ld}; if (!put_n(&o, s, 3)) FAIL("out of memory"); }
            need_load = 2;
        }
        if ((op == OpAccessChain || op == OpInBoundsAccessChain) && len >= 4 && w[i + 3] == var) {
            if (len < 6) FAIL("a chain into the block with one index");
            uint32_t idx = w[i + 5], it = idx < bound ? type_of[idx] : 0, add = nid++;
            if (it != t_u && !(it == t_s && t_s)) FAIL("an index of a type other than a 32-bit int");
            uint32_t a[] = {5u << 16 | OpIAdd, it, add, idx, it == t_u ? ld : ldi}; if (!put_n(&o, a, 5)) FAIL("out of memory");
            size_t at = o.n; if (!put_n(&o, w + i, len)) FAIL("out of memory");
            o.w[at + 5] = add; moved++; i += len; continue;
        }
        if ((op == OpLoad && len >= 4 && w[i + 3] == var) || (op == OpStore && len >= 3 && w[i + 1] == var) || (op == OpCopyObject && len >= 4 && w[i + 3] == var)
            || ((op == OpPtrAccessChain || op == OpInBoundsPtrAccessChain) && len >= 4 && w[i + 3] == var)) FAIL("the block used other than through chains");
        if (op == OpFunctionCall) for (uint32_t k = 4; k < len; k++) if (w[i + k] == var) FAIL("the block handed to a function");
        if (op == OpFunctionEnd) { in_fn = 0; ld = ldi = 0; }
        if (op == OpEntryPoint) {   // the interface gets the new variables
            size_t at = o.n; if (!put_n(&o, w + i, len) || !put(&o, v_in) || (v_out && !put(&o, v_out))) FAIL("out of memory");
            o.w[at] = (len + 1 + (v_out != 0)) << 16 | OpEntryPoint; i += len; continue;
        }
        if (!put_n(&o, w + i, len)) FAIL("out of memory");
        if (i == first_type) {
            if (u_new) { uint32_t t[] = {4u << 16 | OpTypeInt, u_new, 32, 0}; if (!put_n(&o, t, 4)) FAIL("out of memory"); }
            uint32_t p[] = {4u << 16 | OpTypePointer, p_in, SCInput, t_u}; if (!put_n(&o, p, 4)) FAIL("out of memory");
            if (p_out) { uint32_t q[] = {4u << 16 | OpTypePointer, p_out, SCOutput, t_u}; if (!put_n(&o, q, 4)) FAIL("out of memory"); }
        }
        if (i == last_gvar) {
            uint32_t v[] = {4u << 16 | OpVariable, p_in, v_in, SCInput}; if (!put_n(&o, v, 4)) FAIL("out of memory");
            if (v_out) { uint32_t x[] = {4u << 16 | OpVariable, p_out, v_out, SCOutput}; if (!put_n(&o, x, 4)) FAIL("out of memory"); }
        }
        i += len;
    }
    if (!moved) FAIL("no reads of the block");
    o.w[3] = nid;
    free(type_of); *out_nw = o.n; return o.w;
fail:
    free(type_of); free(o.w); return NULL;
#undef FAIL
}

// vka_spv_gs_link: the pixel shader's inputs a geometry shader does not write. A passthrough geometry shader (SPH word 0 bit 24) hands the rasterizer its input primitive
// with every vertex attribute as the vertex shader wrote it; the device has no SPV_NV_geometry_shader_passthrough, so the translator emits the vertices itself
// (EmitterContext gs_passthrough false) and copies the attributes the next stage reads, which it learns only from a linked pixel shader (AttributeUsage.PassthroughAttributes,
// set by TranslatorContext.SetNextStage). The library translates each shader alone, so those copies are missing: DKB's terrain culling geometry shader 5d537f7630ec3671
// writes only gl_Position while the ground's pixel shader 7f7781d3621f0ce6 reads location 19. Turnip links that (the input reads undefined values); Qualcomm's Adreno
// driver (build 718a07726a) refuses the whole pipeline with VK_ERROR_UNKNOWN (-13), so the breakable ground was never drawn. Here, at pipeline time, where the three modules
// are known: each scalar or vector pixel input (32-bit float, int or uint) at a location the geometry shader has no output for gets an output, written before every
// OpEmitVertex from the vertex shader's output at that location for the vertex being emitted (the gl_in index of that vertex's position read, as the translator writes it
// right before; else vertex 0), or a null value when the vertex shader does not write that location either (undefined on the hardware too). *copied / *nulled: the locations.
// NULL with err empty: nothing to add
enum { OpTypeArrayL = 28, OpConstantNullL = 46, OpEmitVertexL = 218, OpEmitStreamVertexL = 220, OpMemberDecorateL = 72, BIPositionL = 0, DecComponentL = 2 };
typedef struct { const uint32_t *w; size_t n; uint32_t bound, *op, *a1, *a2, *a3; } spvmod_t;   // per id declared before the first function: its opcode and operands (smod_open)
static int smod_open(spvmod_t *m, const uint32_t *w, size_t n) {
    memset(m, 0, sizeof *m); m->w = w; m->n = n;
    if (n < 5 || w[0] != 0x07230203) return 0;
    m->bound = w[3];
    if (!(m->op = calloc(m->bound, 4)) || !(m->a1 = calloc(m->bound, 4)) || !(m->a2 = calloc(m->bound, 4)) || !(m->a3 = calloc(m->bound, 4))) return 0;
    for (size_t i = 5, body = 0; i < n;) {
        uint32_t op = w[i] & 0xffff, len = w[i] >> 16;
        if (!len || i + len > n) return 0;
        if (op == OpFunction) body = 1;   // the function bodies: only their lengths are checked, for the callers that walk them (gs_link, gs_fill)
        if (body) { i += len; continue; }
        // a type: its operands after the result; a variable or constant: its type, then the operands after the result (storage class; value)
        uint32_t r = 0, a[3] = {0};
        if (op == OpTypeFloat || op == OpTypeInt || op == OpTypeVector || op == OpTypePointer || op == OpTypeArrayL || op == OpTypeStruct) {
            if (len < 2) return 0;
            r = w[i + 1]; for (int k = 0; k < 3; k++) a[k] = 2u + k < len ? w[i + 2 + k] : 0; }
        else if ((op == OpVariable || op == OpConstant) && len >= 4) { r = w[i + 2]; a[0] = w[i + 1]; a[1] = w[i + 3]; a[2] = len > 4 ? w[i + 4] : 0; }
        if (r && r < m->bound) { m->op[r] = op; m->a1[r] = a[0]; m->a2[r] = a[1]; m->a3[r] = a[2]; }
        i += len;
    }
    return 1;
}
static void smod_close(spvmod_t *m) { free(m->op); free(m->a1); free(m->a2); free(m->a3); }
// The translator gives gl_PerVertex eight clip distances and a spare cull distance, even without the CullDistance capability. Vulkan counts both declarations
// against maxCombinedClipAndCullDistances (00710). Keep every clip distance. Only shorten a block whose variable is used exclusively through the first three
// members, possibly indexed by vertex first. A whole-block copy, an unfamiliar layout or any use of the last member leaves the module alone.
size_t vka_spv_trim_cull(uint32_t *w, size_t nw) {
    enum { OpCapability = 17, CapCullDistance = 33, BIClipDistance = 3, BICullDistance = 4 };
    struct { uint32_t type, var, array_type; int cull; } b[2] = {0};   // input, output
    int n = 0;
    spvmod_t m;
    if (!smod_open(&m, w, nw)) goto done;
    size_t body = nw;
    for (size_t i = 5; i < nw;) {
        const uint32_t *p = w + i; uint32_t op = *p & 0xffff, len = *p >> 16;
        if (op == OpFunction) { body = i; break; }
        if (op == OpCapability && len == 2 && p[1] == CapCullDistance) goto done;
        if (op == OpGroupMemberDecorate) goto done;
        if (op == OpMemberDecorate && len == 5 && p[2] == 2 && p[3] == DecBuiltIn && p[4] == BIClipDistance) {
            if (n == 2 || !p[1] || p[1] >= m.bound) goto done;
            b[n++].type = p[1];
        }
        for (int j = 0; j < n; j++) {
            if (op == OpMemberDecorate && len >= 4 && p[1] == b[j].type && p[2] == 3) {
                if (len != 5 || p[3] != DecBuiltIn || p[4] != BICullDistance) goto done;
                b[j].cull = 1;
            }
            if (op == OpTypeStruct && p[1] == b[j].type) {
                if (len != 6 || !b[j].cull) goto done;
                for (int k = 4; k <= 5; k++) {
                    if (p[k] >= m.bound || m.op[p[k]] != OpTypeArrayL || m.a1[p[k]] != p[3]) goto done;
                    uint32_t id = m.a2[p[k]];
                    if (id >= m.bound || m.op[id] != OpConstant || m.a2[id] != (k == 4 ? 8u : 1u)) goto done;
                }
            }
            if (op == OpVariable && len >= 4 && p[1] < m.bound && m.op[p[1]] == OpTypePointer) {
                uint32_t t = m.a2[p[1]]; int array = t < m.bound && m.op[t] == OpTypeArrayL;
                if ((array ? m.a1[t] : t) == b[j].type) {
                    if (b[j].var || len != 4 || (p[3] != SCInput && p[3] != SCOutput)) goto done;
                    b[j].var = p[2]; b[j].array_type = array ? t : 0;
                }
            }
        }
        i += len;
    }
    if (!n || body == nw) goto done;
    for (int j = 0; j < n; j++) {
        if (!b[j].var || m.op[b[j].type] != OpTypeStruct) goto done;
        for (size_t i = 5; i < nw;) {
            const uint32_t *p = w + i; uint32_t op = *p & 0xffff, len = *p >> 16;
            for (uint32_t k = 1; k < len; k++) {
                if (i >= body && p[k] == b[j].var && !spv_op_literal(op, k, p, 1)) {
                    unsigned at = 4 + (b[j].array_type != 0);
                    if (k != 3 || (op != OpAccessChain && op != OpInBoundsAccessChain) || len <= at) goto done;
                    uint32_t id = p[at];
                    if (id >= m.bound || m.op[id] != OpConstant || m.a2[id] >= 3) goto done;
                }
                // Refuse aggregates shared with other types or values, for example an OpConstantComposite.
                if (p[k] != b[j].type && (!b[j].array_type || p[k] != b[j].array_type)) continue;
                if ((op == OpTypePointer && k == 3) || (op == OpTypeArrayL && p[1] == b[j].array_type && k == 2)) continue;
                uint32_t ids[64]; size_t count, result, result_type;
                if (len > sizeof ids / sizeof ids[0]) goto done;
                vka_spv_ids(p, len, ids, &count, &result, &result_type);
                for (size_t h = 0; h < count; h++) {
                    if (ids[h] != k) continue;
                    if ((op != OpName && op != OpMemberName && !is_annot(op)) || k != 1) goto done;
                }
            }
            i += len;
        }
    }
    size_t out = 5;
    for (size_t i = 5; i < body;) {
        uint32_t op = w[i] & 0xffff, len = w[i] >> 16, keep = len;
        if (len >= 2 && (w[i + 1] == b[0].type || (n == 2 && w[i + 1] == b[1].type))) {
            if (op == OpTypeStruct) { keep--; w[i] -= 1u << 16; }
            if ((op == OpMemberName || op == OpMemberDecorate || op == OpMemberDecorateString) && len >= 3 && w[i + 2] == 3) keep = 0;
        }
        if (out != i && keep) memmove(w + out, w + i, 4 * keep);
        out += keep; i += len;
    }
    memmove(w + out, w + body, 4 * (nw - body)); nw -= body - out;
done:
    smod_close(&m);
    return nw;
}
// A type's signature: kind (1 float, 2 int, 3 uint, all 32-bit) << 4 | components; 0 = not a 32-bit scalar or vector
static uint32_t smod_sig(const spvmod_t *m, uint32_t t) {
    if (t >= m->bound) return 0;
    uint32_t n = 1;
    if (m->op[t] == OpTypeVector) { n = m->a2[t]; t = m->a1[t]; if (t >= m->bound || n < 2 || n > 4) return 0; }
    if (m->op[t] == OpTypeFloat && m->a1[t] == 32) return 1u << 4 | n;
    if (m->op[t] == OpTypeInt && m->a1[t] == 32) return (m->a2[t] ? 2u : 3u) << 4 | n;
    return 0;
}
// The user Input or Output variables (sc) by Location: sig[loc] their type's signature (0 none, 0xff a location whose variable has another type or a Component)
static void smod_io(const spvmod_t *m, uint32_t sc, uint8_t sig[32]) {
    memset(sig, 0, 32);
    uint8_t *comp = calloc(m->bound, 1); uint32_t *loc = malloc(m->bound * 4); if (!comp || !loc) { free(comp); free(loc); return; }
    for (uint32_t i = 0; i < m->bound; i++) loc[i] = ~0u;
    for (size_t i = 5; i < m->n;) {
        uint32_t op = m->w[i] & 0xffff, len = m->w[i] >> 16;
        if (op == OpFunction) break;
        if (op == OpDecorate && len >= 4 && m->w[i + 1] < m->bound) { if (m->w[i + 2] == DecLocation) loc[m->w[i + 1]] = m->w[i + 3]; else if (m->w[i + 2] == DecComponentL) comp[m->w[i + 1]] = 1; }
        i += len;
    }
    for (uint32_t v = 0; v < m->bound; v++) {
        if (m->op[v] != OpVariable || m->a2[v] != sc || loc[v] >= 32) continue;
        uint32_t pt = m->a1[v], s = pt < m->bound && m->op[pt] == OpTypePointer ? smod_sig(m, m->a2[pt]) : 0;
        sig[loc[v]] = comp[v] || !s ? 0xff : (uint8_t)s;
    }
    free(comp); free(loc);
}
uint32_t *vka_spv_gs_link(const uint32_t *gw, size_t gn, const uint32_t *vw, size_t vn, const uint32_t *fw, size_t fn, uint32_t *copied, uint32_t *nulled, size_t *out_nw, char *err, size_t errn) {
#define FAIL(...) do { snprintf(err, errn, __VA_ARGS__); goto fail; } while (0)
    spvmod_t G, Vm, F; vec_t o = {0}, decl = {0}, annot = {0}; uint8_t *isconst = NULL;   // isconst: 2 a Position block, then 1 an integer constant
    *copied = *nulled = 0; err[0] = 0;
    int okg = smod_open(&G, gw, gn), okv = smod_open(&Vm, vw, vn), okf = smod_open(&F, fw, fn);
    if (!okg || !okv || !okf) FAIL("not SPIR-V (%s)", !okg ? "geometry" : !okv ? "vertex" : "pixel");
    uint8_t fin[32], vout[32], gout[32]; smod_io(&F, SCInput, fin); smod_io(&Vm, SCOutput, vout); smod_io(&G, SCOutput, gout);
    uint32_t need = 0;
    for (int l = 0; l < 32; l++) if (fin[l] && fin[l] != 0xff && !gout[l]) need |= 1u << l;
    if (!need) goto none;
    // gl_in: the Input array of a block whose member 0 is BuiltIn Position; its length; constant ids (indexes taken from its access chains)
    uint32_t glin = 0, nvert = 0, ep_at = 0, first_fn = 0, first_annot = 0;
    if (!(isconst = calloc(G.bound, 1))) FAIL("out of memory");   // first: the blocks with a Position member 0 (gl_PerVertex in and out), then the integer constants
    // track existing GS Input array locations and components so vka_spv_gs_link can reuse them
    uint32_t *gloc = malloc(G.bound * 4); uint8_t *gcomp = calloc(G.bound, 1);
    if (!gloc || !gcomp) { free(gloc); free(gcomp); FAIL("out of memory"); }
    for (uint32_t i = 0; i < G.bound; i++) gloc[i] = ~0u;

    for (size_t i = 5; i < gn;) {
        uint32_t op = gw[i] & 0xffff, len = gw[i] >> 16;
        if (op == OpFunction) { first_fn = (uint32_t)i; break; }
        if (op == OpEntryPoint) ep_at = (uint32_t)i;
        if (is_annot(op) && !first_annot) first_annot = (uint32_t)i;
        if (op == OpMemberDecorateL && len >= 5 && gw[i + 2] == 0 && gw[i + 3] == DecBuiltIn && gw[i + 4] == BIPositionL && gw[i + 1] < G.bound) isconst[gw[i + 1]] = 2;
        if (op == OpDecorate && len >= 4 && gw[i + 1] < G.bound) { if (gw[i + 2] == DecLocation) gloc[gw[i + 1]] = gw[i + 3]; else if (gw[i + 2] == DecComponentL) gcomp[gw[i + 1]] = 1; }
        i += len;
    }
    if (!first_fn || !ep_at || !first_annot) { free(gloc); free(gcomp); FAIL("no function, entry point or decoration"); }
    for (uint32_t v = 0; v < G.bound; v++) {
        if (G.op[v] != OpVariable || G.a2[v] != SCInput) continue;
        uint32_t pt = G.a1[v], at = pt < G.bound ? G.a2[pt] : 0;
        if (at < G.bound && G.op[at] == OpTypeArrayL && G.a1[at] < G.bound && isconst[G.a1[at]] == 2 && G.a2[at] < G.bound && G.op[G.a2[at]] == OpConstant) { glin = v; nvert = G.a2[G.a2[at]]; }
    }
    if (!glin || !nvert || nvert > 6) { free(gloc); free(gcomp); FAIL("no gl_in array"); }
    // existing GS input arrays by Location (reuse instead of declaring a second Input variable at the same location)
    uint32_t gin[32] = {0}; uint8_t gin_sig[32] = {0};
    for (uint32_t v = 0; v < G.bound; v++) {
        if (G.op[v] != OpVariable || G.a2[v] != SCInput || gloc[v] >= 32 || gcomp[v]) continue;
        uint32_t pt = G.a1[v], at = pt < G.bound && G.op[pt] == OpTypePointer ? G.a2[pt] : 0;
        if (at < G.bound && G.op[at] == OpTypeArrayL && G.a2[at] < G.bound && G.op[G.a2[at]] == OpConstant && G.a2[G.a2[at]] == nvert) {
            uint32_t s = smod_sig(&G, G.a1[at]);
            if (s) { gin[gloc[v]] = v; gin_sig[gloc[v]] = (uint8_t)s; }
        }
    }
    free(gloc); free(gcomp);

    for (uint32_t v = 0; v < G.bound; v++) isconst[v] = G.op[v] == OpConstant && G.a1[v] < G.bound && G.op[G.a1[v]] == OpTypeInt;
    // Types: reused when the module has them (a second declaration of a scalar, vector or pointer type is invalid), else declared before the first function
    uint32_t nb = G.bound;
    #define FIND(cond) ({ uint32_t _r = 0; for (uint32_t _t = 1; _t < G.bound && !_r; _t++) if (cond) _r = _t; _r; })
    uint32_t sc_t[4] = {0}, vec_t_[4][5] = {{0}};
    uint32_t mkp_sc[64], mkp_pt[64], mkp_id[64]; int nmkp = 0;   // pointer types made here
    uint32_t outv[32] = {0}, inv[32] = {0}, pin[32] = {0}, nul[32] = {0}, ty[32] = {0}; uint8_t inv_new[32] = {0};   // inv_new
    for (int l = 0; l < 32; l++) if (need >> l & 1) {
        uint32_t s = fin[l], k = s >> 4, n = s & 15;
        if (!sc_t[k]) {
            sc_t[k] = k == 1 ? FIND(G.op[_t] == OpTypeFloat && G.a1[_t] == 32) : FIND(G.op[_t] == OpTypeInt && G.a1[_t] == 32 && G.a2[_t] == (k == 2));
            if (!sc_t[k]) { sc_t[k] = nb++; uint32_t x[4] = {(k == 1 ? 3u : 4u) << 16 | (k == 1 ? OpTypeFloat : OpTypeInt), sc_t[k], 32, k == 2}; if (!put_n(&decl, x, k == 1 ? 3 : 4)) FAIL("out of memory"); }
        }
        uint32_t t = sc_t[k];
        if (n > 1) {
            if (!vec_t_[k][n]) { vec_t_[k][n] = FIND(G.op[_t] == OpTypeVector && G.a1[_t] == sc_t[k] && G.a2[_t] == n);
                                 if (!vec_t_[k][n]) { vec_t_[k][n] = nb++; uint32_t x[4] = {4u << 16 | OpTypeVector, vec_t_[k][n], sc_t[k], n}; if (!put_n(&decl, x, 4)) FAIL("out of memory"); } }
            t = vec_t_[k][n];
        }
        ty[l] = t;
        for (int pass = 0; pass < 2; pass++) {   // the Output pointer, then (a copy) the Input pointer to the same type
            uint32_t sc = pass ? SCInput : SCOutput;
            if (pass && vout[l] != s) break;
            uint32_t p = FIND(G.op[_t] == OpTypePointer && G.a1[_t] == sc && G.a2[_t] == t);
            for (int q = 0; q < nmkp && !p; q++) if (mkp_sc[q] == sc && mkp_pt[q] == t) p = mkp_id[q];
            if (!p) { if (nmkp == 64) FAIL("too many types"); p = nb++; mkp_sc[nmkp] = sc; mkp_pt[nmkp] = t; mkp_id[nmkp++] = p; uint32_t x[4] = {4u << 16 | OpTypePointer, p, sc, t}; if (!put_n(&decl, x, 4)) FAIL("out of memory"); }
            if (!pass) { outv[l] = nb++; uint32_t x[4] = {4u << 16 | OpVariable, p, outv[l], SCOutput}; if (!put_n(&decl, x, 4)) FAIL("out of memory"); }
            else pin[l] = p;
        }
        uint32_t d[4] = {4u << 16 | OpDecorate, outv[l], DecLocation, (uint32_t)l}; if (!put_n(&annot, d, 4)) FAIL("out of memory");
        if (pin[l]) {
            // reuse an existing GS Input array at Location l when its type matches
            if (gin[l] && gin_sig[l] == s) {
                inv[l] = gin[l];
            } else {   // uint length, the array type, its Input pointer, the variable
                uint32_t u = FIND(G.op[_t] == OpTypeInt && G.a1[_t] == 32 && G.a2[_t] == 0);
                if (!u) { if (!sc_t[3]) { sc_t[3] = nb++; uint32_t x[4] = {4u << 16 | OpTypeInt, sc_t[3], 32, 0}; if (!put_n(&decl, x, 4)) FAIL("out of memory"); } u = sc_t[3]; }
                uint32_t len_c = nb++, arr = nb++, parr = nb++; inv[l] = nb++; inv_new[l] = 1;
                uint32_t x[] = {4u << 16 | OpConstant, u, len_c, nvert, 4u << 16 | OpTypeArrayL, arr, t, len_c, 4u << 16 | OpTypePointer, parr, SCInput, arr, 4u << 16 | OpVariable, parr, inv[l], SCInput};
                if (!put_n(&decl, x, sizeof x / 4)) FAIL("out of memory");
                uint32_t y[4] = {4u << 16 | OpDecorate, inv[l], DecLocation, (uint32_t)l}; if (!put_n(&annot, y, 4)) FAIL("out of memory");
            }

            *copied |= 1u << l;
        } else { nul[l] = nb++; uint32_t x[3] = {3u << 16 | OpConstantNullL, t, nul[l]}; if (!put_n(&decl, x, 3)) FAIL("out of memory"); *nulled |= 1u << l; }
    }
    #undef FIND
    uint32_t zero = 0;   // vertex 0 when no gl_in read names the vertex: a uint constant
    { uint32_t u = sc_t[3]; if (!u) for (uint32_t t = 1; t < G.bound && !u; t++) if (G.op[t] == OpTypeInt && G.a1[t] == 32 && G.a2[t] == 0) u = t;
      if (!u) { u = sc_t[3] = nb++; uint32_t x[4] = {4u << 16 | OpTypeInt, u, 32, 0}; if (!put_n(&decl, x, 4)) FAIL("out of memory"); }
      zero = nb++; uint32_t x[4] = {4u << 16 | OpConstant, u, zero, 0}; if (!put_n(&decl, x, 4)) FAIL("out of memory"); }
    // Copy: annotations before the first one, declarations before the first function, the entry point's interface grown, the copies before each vertex emitted
    if (!put_n(&o, gw, 5)) FAIL("out of memory");
    uint32_t vtx = zero;
    for (size_t i = 5; i < gn;) {
        uint32_t op = gw[i] & 0xffff, len = gw[i] >> 16; const uint32_t *in = gw + i;
        if (i == first_annot && !put_n(&o, annot.w, annot.n)) FAIL("out of memory");
        if (i == first_fn && !put_n(&o, decl.w, decl.n)) FAIL("out of memory");
        if (i == ep_at) {
            size_t at = o.n; if (!put_n(&o, in, len)) FAIL("out of memory");
            for (int l = 0; l < 32; l++) { if (outv[l] && !put(&o, outv[l])) FAIL("out of memory"); if (inv_new[l] && !put(&o, inv[l])) FAIL("out of memory"); }   // inv_new
            o.w[at] = (uint32_t)(o.n - at) << 16 | OpEntryPoint; i += len; continue;
        }
        if (op == OpFunction) vtx = zero;
        if ((op == OpAccessChain || op == OpInBoundsAccessChain) && len >= 5 && gw[i + 3] == glin && gw[i + 4] < G.bound && isconst[gw[i + 4]]) vtx = gw[i + 4];
        if (op == OpEmitVertexL || op == OpEmitStreamVertexL)
            for (int l = 0; l < 32; l++) {
                if (!outv[l]) continue;
                uint32_t val = nul[l];
                if (inv[l]) { uint32_t p = nb++; val = nb++; uint32_t x[] = {5u << 16 | OpAccessChain, pin[l], p, inv[l], vtx, 4u << 16 | OpLoad, ty[l], val, p}; if (!put_n(&o, x, 9)) FAIL("out of memory"); }
                uint32_t s[3] = {3u << 16 | OpStore, outv[l], val}; if (!put_n(&o, s, 3)) FAIL("out of memory");
            }
        if (!put_n(&o, in, len)) FAIL("out of memory");
        i += len;
    }
    o.w[3] = nb;
    smod_close(&G); smod_close(&Vm); smod_close(&F); free(decl.w); free(annot.w); free(isconst);
    *out_nw = o.n; return o.w;
none:
fail:
    smod_close(&G); smod_close(&Vm); smod_close(&F); free(decl.w); free(annot.w); free(isconst); free(o.w);
    *copied = *nulled = 0;
    return NULL;
#undef FAIL
}

// vka_spv_gs_fill: a geometry shader that may end without emitting anything is made to emit one degenerate primitive instead (its vertices all at (0, 0, 0, -1), outside
// the clip volume), so every input primitive has the same output count. Adreno renders in tiles: a binning pass runs the vertex and geometry stages to sort the primitives
// into screen tiles, and the rendering pass runs them again. A geometry shader that decides by a float test whether to emit (Donkey Kong Bananza's terrain culling
// shader 5d537f7630ec3671 emits only front-facing, on-screen triangles that cover a pixel) can decide differently in the two passes for a triangle on the edge; with the
// camera inside the ground there are many, and Qualcomm's driver then draws stray triangles and stops the GPU for good (kgsl "possible gpu syncpoint deadlock", a fence never
// reached). The same shader emitting every triangle, or deciding by an exact test, does not; with a degenerate primitive in place of none it does not either (2026-11-08,
// Odin 2 Portal, Adreno 740). Taken: one Geometry entry point, a strip or point output whose OutputVertices holds one primitive, every OpEmitVertex / OpEndPrimitive in the
// entry function (no streams), gl_Position as member 0 of an Output block or a BuiltIn Position Output variable, a vec4 of 32-bit floats. A Private flag cleared at the
// start of the entry function and set after each OpEmitVertex; before each OpReturn of the entry function, when it is still clear, the degenerate primitive is emitted
// (the other outputs as they are: the primitive covers nothing). NULL with err empty: nothing to do (not such a shader); with err: not rewritten
uint32_t *vka_spv_gs_fill(const uint32_t *w, size_t nw, size_t *out_nw, char *err, size_t errn) {
#define FAIL(...) do { snprintf(err, errn, __VA_ARGS__); goto fail; } while (0)
    enum { ModeOutputVertices = 26, ModeOutputPoints = 27, ModeOutputLineStrip = 28, ModeOutputTriangleStrip = 29, ExecGeometry = 3,
           OpEndPrimitiveF = 219, OpEndStreamPrimitiveF = 221, OpLineF = 8, OpNoLineF = 317 };
    spvmod_t G; vec_t o = {0}, decl = {0}; uint8_t *posblk = NULL;
    err[0] = 0;
    if (!smod_open(&G, w, nw)) FAIL("not SPIR-V");
    uint32_t ep = 0, ep_at = 0, neps = 0, nv = 0, maxv = 0, first_fn = 0, t_bool = 0, posvar_direct = 0;
    if (!(posblk = calloc(G.bound, 1))) FAIL("out of memory");   // 1: a struct whose member 0 is BuiltIn Position; 2: a variable decorated BuiltIn Position
    for (size_t i = 5; i < nw;) {
        uint32_t op = w[i] & 0xffff, len = w[i] >> 16;
        if (op == OpFunction) { first_fn = (uint32_t)i; break; }
        if (op == OpEntryPoint && len >= 3) { neps++; if (w[i + 1] == ExecGeometry) { ep = w[i + 2]; ep_at = (uint32_t)i; } }
        if (op == OpExecutionMode && len >= 3 && w[i + 1] == ep) {
            uint32_t m = w[i + 2];
            if (m == ModeOutputVertices && len >= 4) maxv = w[i + 3];
            else if (m == ModeOutputPoints) nv = 1; else if (m == ModeOutputLineStrip) nv = 2; else if (m == ModeOutputTriangleStrip) nv = 3;
        }
        if (op == OpMemberDecorateL && len >= 5 && w[i + 2] == 0 && w[i + 3] == DecBuiltIn && w[i + 4] == BIPositionL && w[i + 1] < G.bound) posblk[w[i + 1]] = 1;
        if (op == OpDecorate && len >= 4 && w[i + 2] == DecBuiltIn && w[i + 3] == BIPositionL && w[i + 1] < G.bound) posblk[w[i + 1]] = 2;
        if (op == OpTypeBool && len >= 2) t_bool = w[i + 1];
        i += len;
    }
    if (!ep || neps != 1 || !nv || maxv < nv || !first_fn) goto none;
    // The emits: all in the entry function, none to a stream
    uint32_t fn = 0, nemit = 0;
    for (size_t i = first_fn; i < nw;) {
        uint32_t op = w[i] & 0xffff, len = w[i] >> 16;
        if (!len || i + len > nw) FAIL("bad instruction length");
        if (op == OpFunction && len >= 3) fn = w[i + 2];
        if (op == OpEmitStreamVertexL || op == OpEndStreamPrimitiveF) goto none;
        if (op == OpEmitVertexL || op == OpEndPrimitiveF) { if (fn != ep) goto none; nemit += op == OpEmitVertexL; }
        i += len;
    }
    if (!nemit) goto none;
    // gl_Position: an Output variable of a block with member 0 Position (a chain to member 0), or one decorated Position itself
    uint32_t posvar = 0, v4 = 0;
    for (uint32_t v = 1; v < G.bound && !posvar; v++) {
        if (G.op[v] != OpVariable || G.a2[v] != SCOutput || G.a1[v] >= G.bound) continue;
        uint32_t t = G.a2[G.a1[v]];
        if (t < G.bound && G.op[t] == OpTypeStruct && posblk[t] == 1) { posvar = v; v4 = G.a1[t]; }
        else if (posblk[v] == 2) { posvar = v; posvar_direct = 1; v4 = t; }
    }
    if (!posvar || v4 >= G.bound || G.op[v4] != OpTypeVector || G.a2[v4] != 4) goto none;
    uint32_t t_f = G.a1[v4];
    if (t_f >= G.bound || G.op[t_f] != OpTypeFloat || G.a1[t_f] != 32) goto none;
    // Declarations (types reused when the module has them: a second scalar, vector or pointer type of the same kind is invalid), before the first function
    uint32_t nb = G.bound;
    #define FIND(cond) ({ uint32_t _r = 0; for (uint32_t _t = 1; _t < G.bound && !_r; _t++) if (cond) _r = _t; _r; })
    uint32_t t_u = FIND(G.op[_t] == OpTypeInt && G.a1[_t] == 32 && G.a2[_t] == 0);
    if (!t_u) { t_u = nb++; uint32_t x[4] = {4u << 16 | OpTypeInt, t_u, 32, 0}; if (!put_n(&decl, x, 4)) FAIL("out of memory"); }
    if (!t_bool) { t_bool = nb++; uint32_t x[2] = {2u << 16 | OpTypeBool, t_bool}; if (!put_n(&decl, x, 2)) FAIL("out of memory"); }
    uint32_t p_priv = FIND(G.op[_t] == OpTypePointer && G.a1[_t] == SCPrivate && G.a2[_t] == t_u);
    if (!p_priv) { p_priv = nb++; uint32_t x[4] = {4u << 16 | OpTypePointer, p_priv, SCPrivate, t_u}; if (!put_n(&decl, x, 4)) FAIL("out of memory"); }
    uint32_t p_out = 0;
    if (!posvar_direct) { p_out = FIND(G.op[_t] == OpTypePointer && G.a1[_t] == SCOutput && G.a2[_t] == v4);
                          if (!p_out) { p_out = nb++; uint32_t x[4] = {4u << 16 | OpTypePointer, p_out, SCOutput, v4}; if (!put_n(&decl, x, 4)) FAIL("out of memory"); } }
    #undef FIND
    uint32_t u0 = nb++, u1 = nb++, f0 = nb++, fm1 = nb++, dead = nb++, flag = nb++;
    { uint32_t x[] = {4u << 16 | OpConstant, t_u, u0, 0, 4u << 16 | OpConstant, t_u, u1, 1, 4u << 16 | OpConstant, t_f, f0, 0, 4u << 16 | OpConstant, t_f, fm1, 0xbf800000u,
                      7u << 16 | OpConstantComposite, v4, dead, f0, f0, f0, fm1, 4u << 16 | OpVariable, p_priv, flag, SCPrivate};
      if (!put_n(&decl, x, sizeof x / 4)) FAIL("out of memory"); }
    // Copy: the flag in the entry point's interface from SPIR-V 1.4 (every global there), the declarations before the first function, the entry function rewritten
    if (!put_n(&o, w, 5)) FAIL("out of memory");
    int in_ep = 0, cleared = 0, nret = 0;
    for (size_t i = 5; i < nw;) {
        uint32_t op = w[i] & 0xffff, len = w[i] >> 16; const uint32_t *in = w + i;
        if (i == first_fn && !put_n(&o, decl.w, decl.n)) FAIL("out of memory");
        if (i == ep_at && w[1] >= 0x10400) {
            size_t at = o.n; if (!put_n(&o, in, len) || !put(&o, flag)) FAIL("out of memory");
            o.w[at] = (uint32_t)(o.n - at) << 16 | OpEntryPoint; i += len; continue;
        }
        if (op == OpFunction && len >= 3) { in_ep = w[i + 2] == ep; cleared = 0; }
        if (in_ep && !cleared && op != OpFunction && op != OpFunctionParameter && op != OpLabel && op != OpVariable && op != OpLineF && op != OpNoLineF) {
            uint32_t x[3] = {3u << 16 | OpStore, flag, u0}; if (!put_n(&o, x, 3)) FAIL("out of memory"); cleared = 1;
        }
        if (in_ep && op == OpReturn) {
            uint32_t ld = nb++, z = nb++, fill = nb++, merge = nb++;
            uint32_t x[] = {4u << 16 | OpLoad, t_u, ld, flag, 5u << 16 | OpIEqual, t_bool, z, ld, u0, 3u << 16 | OpSelectionMerge, merge, 0,
                            4u << 16 | OpBranchConditional, z, fill, merge, 2u << 16 | OpLabel, fill};
            if (!put_n(&o, x, sizeof x / 4)) FAIL("out of memory");
            for (uint32_t k = 0; k < nv; k++) {
                uint32_t dst = posvar;
                if (!posvar_direct) { dst = nb++; uint32_t c[5] = {5u << 16 | OpAccessChain, p_out, dst, posvar, u0}; if (!put_n(&o, c, 5)) FAIL("out of memory"); }
                uint32_t st[4] = {3u << 16 | OpStore, dst, dead, 1u << 16 | OpEmitVertexL}; if (!put_n(&o, st, 4)) FAIL("out of memory");
            }
            uint32_t y[] = {1u << 16 | OpEndPrimitiveF, 2u << 16 | OpBranch, merge, 2u << 16 | OpLabel, merge};
            if (!put_n(&o, y, sizeof y / 4)) FAIL("out of memory");
            nret++;
        }
        if (!put_n(&o, in, len)) FAIL("out of memory");
        if (in_ep && op == OpEmitVertexL) { uint32_t x[3] = {3u << 16 | OpStore, flag, u1}; if (!put_n(&o, x, 3)) FAIL("out of memory"); }
        i += len;
    }
    if (!nret) FAIL("no OpReturn in the entry function");
    o.w[3] = nb;
    smod_close(&G); free(decl.w); free(posblk);
    *out_nw = o.n; return o.w;
none:
fail:
    smod_close(&G); free(decl.w); free(posblk); free(o.w);
    return NULL;
#undef FAIL
}

// A pixel shader's colour outputs by location: the components it can write (bit c of comp[loc], loc < 8), for the colour write mask (vka_draw.c). A whole-variable store
// writes all of the variable's components, a chain with a constant index its component, any other use of the variable (a chain with a variable index, a copy, a call) all
// of them; a component the variable does not have (a vec3 output at an RGBA target) is never written. 0 = done; -1 when the module is not read (outputs split by Component
// decorations, not SPIR-V): the caller then masks nothing more than before
int vka_spv_fout_comps(const uint32_t *w, size_t nw, uint8_t comp[8]) {
    enum { DecComponent = 2 };
    memset(comp, 0, 8);
    if (nw < 5 || w[0] != 0x07230203) return -1;
    uint32_t bound = w[3];
    uint32_t *loc = calloc(bound, 4), *ty = calloc(bound, 4), *ptee = calloc(bound, 4), *cval = calloc(bound, 4); uint8_t *isc = calloc(bound, 1), *var = calloc(bound, 1);
    int rc = -1;
    if (!loc || !ty || !ptee || !cval || !isc || !var) goto out;
    for (uint32_t i = 0; i < bound; i++) loc[i] = ~0u;
    uint32_t t_f32 = 0, ncomp_of[8] = {0}, var_of[8] = {0};
    for (size_t i = 5; i < nw;) {
        uint32_t op = w[i] & 0xffff, len = w[i] >> 16;
        if (!len || i + len > nw) goto out;
        if (op == OpDecorate && len >= 4 && w[i + 1] < bound) { if (w[i + 2] == DecLocation) loc[w[i + 1]] = w[i + 3]; else if (w[i + 2] == DecComponent) goto out; }
        else if (op == OpTypeFloat && len >= 3 && w[i + 2] == 32 && w[i + 1] < bound) { t_f32 = w[i + 1]; ty[t_f32] = 1; }
        else if (op == OpTypeInt && len >= 4 && w[i + 2] == 32 && w[i + 1] < bound) ty[w[i + 1]] = 1;   // (an integer output: its components count the same)
        else if (op == OpTypeVector && len >= 4 && w[i + 2] < bound && ty[w[i + 2]] && w[i + 1] < bound) ty[w[i + 1]] = w[i + 3];
        else if (op == OpTypePointer && len >= 4 && w[i + 2] == SCOutput && w[i + 1] < bound) ptee[w[i + 1]] = w[i + 3];
        else if (op == OpConstant && len >= 4 && w[i + 2] < bound) { isc[w[i + 2]] = 1; cval[w[i + 2]] = w[i + 3]; }
        else if (op == OpVariable && len >= 4 && w[i + 3] == SCOutput && w[i + 1] < bound && w[i + 2] < bound) {
            uint32_t id = w[i + 2], l = loc[id], pt = ptee[w[i + 1]], n = pt < bound ? ty[pt] : 0;
            if (l < 8 && n >= 1 && n <= 4) { var[id] = 1; var_of[l] = id; ncomp_of[l] = n; if (len > 4) comp[l] = (uint8_t)((1u << n) - 1); }   // (an initializer writes them all)
        }
        i += len;
    }
    (void)t_f32;
    for (size_t i = 5; i < nw;) {
        uint32_t op = w[i] & 0xffff, len = w[i] >> 16;
        if (op != OpVariable && op != OpDecorate && op != OpName && op != OpEntryPoint && op != OpLoad && op != OpConstant && op > 17) {   // (not the literals of debug, mode and constant instructions)
            int chain = (op == OpAccessChain || op == OpInBoundsAccessChain) && len >= 5;
            for (uint32_t k = 1; k < len; k++) {
                uint32_t id = w[i + k]; if (id >= bound || !var[id]) continue;
                uint32_t l = loc[id], all = (1u << ncomp_of[l]) - 1;
                if (chain && k == 3) { uint32_t x = w[i + 4]; comp[l] |= (uint8_t)(x < bound && isc[x] && cval[x] < ncomp_of[l] ? 1u << cval[x] : all); }
                else comp[l] |= (uint8_t)all;
            }
        }
        i += len;
    }
    (void)var_of;
    rc = 0;
out:
    free(loc); free(ty); free(ptee); free(cval); free(isc); free(var);
    return rc;
}

// vka_spv_pool_fb: texture-use feedback for the texture pool. A shader whose texture handle the translator could not trace to a slot reads the NVN texture pool, the
// update-after-bind sampled-image array at set 1 binding 0 (dmsh_abi_vk.h DMSH_VK_POOL_TEX_BINDING), at the handle's texture ID: agl / gsys lit materials read their
// lightmaps that way, from a handle in a material record in a storage buffer. The host cannot see those IDs (no draw binds them), so it could only make an image for every
// registered texture (DM_VK_EAGER_TEX=1: Ocarina of Time's 6,000 images, issue #97) or for none (the lightmaps read 0: black walls). With this rewrite the GPU says which:
// before each access chain into the pool it loads word id >> 5 of a storage buffer (set `fb_set` binding `fb_binding`, a Block of uint words) and, when bit id & 31 is
// clear, sets it with an atomic OR; vka_tex_desc.c reads the bits back after each submission and makes the images of the IDs read. The same index read again in the same block
// gets no second test. In a loop header block (whose first instructions must stay the header's) the atomic OR is done without the test. The idea and the bitmap's layout
// follow Anka Native's texture-use feedback (MIT, copyright 2026 seedds and 2026 EddizEge: vk_android_spv.py tex_feedback), which rewrites the library's modules at build time; here
// the replay rewrites them at pipeline time, so no library changes. A pixel shader with a store loses its early depth test (its stores must not happen for fragments the
// test would kill): VKA_PFB_EARLY adds EarlyFragmentTests where that gives the same result, which the module decides here (no discard, demote or terminate, no depth, sample
// mask or stencil export, no other memory write; or one discard, the alpha test's under the alpha_spec constant, which the pipeline turns off) except for alpha to coverage
// and the alpha test, which the pipeline decides (vka_tex.c vka_tex_pfb_module gives a pipeline that needs late tests the module without the mode)
enum { PF_BitwiseAnd = 199, PF_ShiftRightLogical = 194, PF_ShiftLeftLogical = 196, PF_AtomicOr = 241, PF_Demote = 5380, PF_EarlyFragmentTests = 9, PF_DepthReplacing = 12,
       PF_BISampleMask = 20, PF_BIFragDepth = 22, PF_BIStencilRef = 5014, PF_Fragment = 4, PF_GLCompute = 5 };
// Word k of an instruction of opcode op (length len) is a literal, not an id, in the instructions a function body has that carry literals among ids (others: none)
static int pf_lit(uint32_t op, uint32_t k) {
    switch (op) {
    case OpExtInst: return k == 4;
    case OpLoad: return k >= 4;
    case OpStore: return k >= 3;
    case 79: return k >= 5;                         // OpVectorShuffle: its components
    case 81: return k >= 4;                         // OpCompositeExtract: its indices
    case 82: return k >= 5;                         // OpCompositeInsert
    case OpSelectionMerge: return k == 2;
    case OpLoopMerge: return k >= 3;
    case OpBranchConditional: return k >= 4;        // branch weights
    case OpSwitch: return k >= 3 && !((k - 3) & 1);
    case 87: case 88: case 91: case 92: case 95: case 98: return k == 5;   // image operands' mask (the operands after it are ids)
    case 89: case 90: case 93: case 94: case 96: case 97: return k == 6;
    default: return 0;
    }
}
static int pf_mem_write(uint32_t op) { return op == OpStore || op == OpCopyMemory || op == OpCopyMemorySized || (op >= 228 && op <= 242) || op == 5614 || op == 5615 || op == 6035; }
static int pf_pass(const uint32_t *w, size_t nw, uint32_t set, uint32_t tex_binding, uint32_t fb_set, uint32_t fb_binding, unsigned flags, uint32_t alpha_spec, const uint32_t *last, uint32_t *rec, vec_t *o,
                   int *sites, int *early, char *err, size_t errn) {
#define FAIL(...) do { snprintf(err, errn, __VA_ARGS__); goto fail; } while (0)
    uint32_t bound = w[3], nb = bound;
    uint32_t *psc = calloc(bound, 4), *rt = calloc(bound, 4), *dset = malloc(bound * 4), *dbind = malloc(bound * 4), *ity = calloc(bound, 4), *bi = calloc(bound, 4), *vsc = calloc(bound, 4);
    uint8_t *pool = calloc(bound, 1);
    if (!psc || !rt || !dset || !dbind || !ity || !bi || !vsc || !pool) FAIL("out of memory");
    memset(dset, 0xff, bound * 4); memset(dbind, 0xff, bound * 4);
    uint32_t t_u32 = 0, t_bool = 0, p_uni_u32 = 0, model = UINT32_MAX;
    const uint32_t scb = w[1] >= 0x10300 ? SCStorageBuffer : SCUniform, blk = w[1] >= 0x10300 ? 2u : DecBufferBlock;   // (1.3 on: StorageBuffer and Block; before: Uniform and BufferBlock)
    int vtx = 0, kill = 0, mem_writes = 0, has_early = 0, depth_mode = 0, nsites = 0, aspec = 0;
    size_t first_fn = nw, first_annot = nw, last_ep = nw;
    for (size_t i = 5; i < nw;) {   // what the rewrite needs: types, the pool's variables, the sites, and whether a pixel shader's tests can run early
        uint32_t op = w[i] & 0xffff, len = w[i] >> 16;
        if (!len || i + len > nw) FAIL("bad instruction at word %zu", i);
        if (op == OpEntryPoint && len >= 3) { last_ep = i; if (model == UINT32_MAX) model = w[i + 1]; else if (model != w[i + 1]) FAIL("entry points of two execution models"); if (w[i + 1] >= 1 && w[i + 1] <= 3) vtx = 1; if (w[i + 1] == 0) vtx = 1; }
        else if (op == OpExecutionMode && len >= 3) { if (w[i + 2] == PF_EarlyFragmentTests) has_early = 1; if (w[i + 2] == PF_DepthReplacing || (w[i + 2] >= 14 && w[i + 2] <= 16)) depth_mode = 1; }
        else if (op == OpDecorate && len >= 4 && w[i + 1] < bound) {
            if (w[i + 2] == DecDescriptorSet) dset[w[i + 1]] = w[i + 3];
            else if (w[i + 2] == DecBinding) dbind[w[i + 1]] = w[i + 3];
            else if (w[i + 2] == DecBuiltIn) bi[w[i + 1]] = w[i + 3] + 1;
            else if (w[i + 2] == DecSpecId && w[i + 3] == alpha_spec) aspec = 1;
        }
        else if (op == OpTypeInt && len >= 4 && w[i + 1] < bound) { ity[w[i + 1]] = w[i + 2] | (w[i + 3] ? 0x100u : 0); if (w[i + 2] == 32 && !w[i + 3] && !t_u32) t_u32 = w[i + 1]; }
        else if (op == OpTypeBool && len >= 2 && !t_bool) t_bool = w[i + 1];
        else if ((op == OpTypePointer || op == OpTypeForwardPointer) && len >= 3 && w[i + 1] < bound) {
            psc[w[i + 1]] = w[i + 2] + 1;
            if (op == OpTypePointer && len >= 4 && w[i + 2] == scb && w[i + 3] && w[i + 3] == t_u32 && !p_uni_u32) p_uni_u32 = w[i + 1];
        }
        else if (op == OpVariable && len >= 4 && w[i + 2] < bound) { rt[w[i + 2]] = w[i + 1]; vsc[w[i + 2]] = w[i + 3] + 1; if (dset[w[i + 2]] == set && dbind[w[i + 2]] == tex_binding) pool[w[i + 2]] = 1; }
        else if ((op == OpConstant || op == OpSpecConstant || op == OpConstantNull || op == OpUndef) && len >= 3 && w[i + 2] < bound) rt[w[i + 2]] = w[i + 1];
        if (is_annot(op) && first_annot == nw) first_annot = i;
        if (op == OpFunction && first_fn == nw) first_fn = i;
        if (first_fn < nw) {   // a function's body
            if (op == OpKill || op == OpTerminateInvocation || op == PF_Demote) kill++;
            if (op == OpImageWrite) mem_writes = 1;
            else if (pf_mem_write(op) && len >= 2) { uint32_t p = op == OpStore || op == OpCopyMemory || op == OpCopyMemorySized || op == 228 ? w[i + 1] : len >= 4 ? w[i + 3] : 0;
                uint32_t sc = p < bound && rt[p] < bound && psc[rt[p]] ? psc[rt[p]] - 1 : SCUniform;   // (a pointer of unknown class: counted as memory)
                if (sc_mem(sc)) mem_writes = 1; }
            if (!no_result(op) && op != OpLabel && op != OpFunction && len >= 3 && w[i + 2] < bound) rt[w[i + 2]] = w[i + 1];
            else if (op == OpFunction && len >= 3 && w[i + 2] < bound) rt[w[i + 2]] = w[i + 1];
            int site = (op == OpAccessChain || op == OpInBoundsAccessChain) && len >= 4 && w[i + 3] < bound && pool[w[i + 3]];
            if (site) {
                if (len != 5) FAIL("a texture pool access chain with %u indices", len - 4);
                uint32_t x = w[i + 4], t = x < bound ? rt[x] : 0;
                if (!t || t >= bound || (ity[t] & 0xff) != 32) FAIL("a texture pool index that is not a 32-bit integer");
                nsites++;
            }
            for (uint32_t k = 1; k < len; k++) if (w[i + k] < bound && pool[w[i + k]] && !(site && k == 3) && !pf_lit(op, k)) FAIL("the texture pool used by opcode %u, not a one-index access chain", op);
        }
        i += len;
    }
    if (!nsites) { free(psc); free(rt); free(dset); free(dbind); free(ity); free(bi); free(vsc); free(pool); return 0; }
    if (model == UINT32_MAX || first_fn == nw) FAIL("no entry point or function");
    if (vtx && !(flags & VKA_PFB_VTX_STORES)) FAIL("a vertex-pipeline stage on a device without vertexPipelineStoresAndAtomics");
    int exports = depth_mode;
    for (uint32_t id = 1; id < bound; id++) if (bi[id] && vsc[id] == SCOutput + 1 && (bi[id] - 1 == PF_BIFragDepth || bi[id] - 1 == PF_BISampleMask || bi[id] - 1 == PF_BIStencilRef)) exports = 1;
    // Early tests give the result late ones do: kind 1 always, kind 2 when the alpha test is off (its one discard, under the alpha_spec constant, the only one), 0 never
    int kind = model != PF_Fragment || has_early || exports || mem_writes ? 0 : !kill ? 1 : kill == 1 && aspec ? 2 : 0;
    int add_early = (flags & VKA_PFB_EARLY) && kind;
    if (first_annot > first_fn) first_annot = first_fn;
    // New ids, in the same order in both passes: missing types, the buffer's types and variable, the constants; then each site's
    uint32_t mk_u32 = t_u32 ? 0 : nb++, mk_bool = t_bool ? 0 : nb++; if (!t_u32) t_u32 = mk_u32; if (!t_bool) t_bool = mk_bool;
    uint32_t mk_pu = p_uni_u32 && !mk_u32 ? 0 : nb++; if (mk_pu) p_uni_u32 = mk_pu;
    uint32_t rta = nb++, st = nb++, pst = nb++, fbv = nb++, c0 = nb++, c1 = nb++, c5 = nb++, c31 = nb++, cmask = nb++;
    if (!put_n(o, w, 5)) FAIL("out of memory");
    uint32_t cur = 0, cur_orig = 0, done[16]; int ndone = 0, in_fn = 0;
    for (size_t i = 5; i < nw;) {
        uint32_t op = w[i] & 0xffff, len = w[i] >> 16; const uint32_t *in = w + i;
        if (op == OpEntryPoint && w[1] >= 0x10400) {   // SPIR-V 1.4 on: every global variable the entry point uses is in its interface
            if (!put(o, (len + 1) << 16 | OpEntryPoint) || !put_n(o, in + 1, len - 1) || !put(o, fbv)) FAIL("out of memory");
            if (i == last_ep && add_early) { uint32_t x[] = {3u << 16 | OpExecutionMode, in[2], PF_EarlyFragmentTests}; if (!put_n(o, x, 3)) FAIL("out of memory"); }
            i += len; continue;
        }
        if (i == first_annot) {
            uint32_t x[] = {4u << 16 | OpDecorate, rta, DecArrayStride, 4, 3u << 16 | OpDecorate, st, blk, 5u << 16 | OpMemberDecorate, st, 0, DecOffset, 0,
                            4u << 16 | OpDecorate, fbv, DecDescriptorSet, fb_set, 4u << 16 | OpDecorate, fbv, DecBinding, fb_binding};
            if (!put_n(o, x, sizeof x / 4)) FAIL("out of memory");
        }
        if (i == first_fn) {
            if (mk_u32) { uint32_t x[] = {4u << 16 | OpTypeInt, mk_u32, 32, 0}; if (!put_n(o, x, 4)) FAIL("out of memory"); }
            if (mk_bool) { uint32_t x[] = {2u << 16 | OpTypeBool, mk_bool}; if (!put_n(o, x, 2)) FAIL("out of memory"); }
            if (mk_pu) { uint32_t x[] = {4u << 16 | OpTypePointer, mk_pu, scb, t_u32}; if (!put_n(o, x, 4)) FAIL("out of memory"); }
            uint32_t x[] = {3u << 16 | OpTypeRuntimeArray, rta, t_u32, 3u << 16 | OpTypeStruct, st, rta, 4u << 16 | OpTypePointer, pst, scb, st,
                            4u << 16 | OpVariable, pst, fbv, scb, 4u << 16 | OpConstant, t_u32, c0, 0, 4u << 16 | OpConstant, t_u32, c1, 1,
                            4u << 16 | OpConstant, t_u32, c5, 5, 4u << 16 | OpConstant, t_u32, c31, 31, 4u << 16 | OpConstant, t_u32, cmask, 0xFFFFFu};
            if (!put_n(o, x, sizeof x / 4)) FAIL("out of memory");
        }
        if (op == OpFunction) in_fn = 1;
        else if (op == OpFunctionEnd) in_fn = 0;
        if (op == OpEntryPoint && i == last_ep && add_early) {   // (before 1.4: the mode after the last entry point)
            if (!put_n(o, in, len)) FAIL("out of memory");
            uint32_t x[] = {3u << 16 | OpExecutionMode, in[2], PF_EarlyFragmentTests}; if (!put_n(o, x, 3)) FAIL("out of memory");
            i += len; continue;
        }
        if (op == OpLabel) { cur = cur_orig = in[1]; ndone = 0; if (!put_n(o, in, len)) FAIL("out of memory"); i += len; continue; }
        if (op == OpPhi && last) {   // a parent block that was split ends in its last piece
            if (!put_n(o, in, 3)) FAIL("out of memory");
            for (uint32_t k = 3; k + 1 < len; k += 2) { uint32_t par = in[k + 1]; if (!put(o, in[k]) || !put(o, par < bound && last[par] ? last[par] : par)) FAIL("out of memory"); }
            i += len; continue;
        }
        if (in_fn && (op == OpAccessChain || op == OpInBoundsAccessChain) && len == 5 && in[3] < bound && pool[in[3]]) {
            uint32_t x = in[4]; int seen = 0;
            for (int k = 0; k < ndone; k++) if (done[k] == x) seen = 1;
            if (!seen) {
                if (ndone < 16) done[ndone++] = x;
                (*sites)++;
                int header = 0;
                for (size_t j = i; j < nw;) { uint32_t oj = w[j] & 0xffff; if (oj == OpLoopMerge) header = 1; if (is_term(oj)) break; j += w[j] >> 16; }
                uint32_t iu = x;
                if (rt[x] != t_u32) { iu = nb++; uint32_t y[] = {4u << 16 | OpBitcast, t_u32, iu, x}; if (!put_n(o, y, 4)) FAIL("out of memory"); }
                uint32_t m = nb++, wi = nb++, bt = nb++, bit = nb++, p = nb++;
                uint32_t y[] = {5u << 16 | PF_BitwiseAnd, t_u32, m, iu, cmask, 5u << 16 | PF_ShiftRightLogical, t_u32, wi, m, c5, 5u << 16 | PF_BitwiseAnd, t_u32, bt, m, c31,
                                5u << 16 | PF_ShiftLeftLogical, t_u32, bit, c1, bt, 6u << 16 | OpAccessChain, p_uni_u32, p, fbv, c0, wi};
                if (!put_n(o, y, sizeof y / 4)) FAIL("out of memory");
                if (header) { uint32_t r = nb++, z[] = {7u << 16 | PF_AtomicOr, t_u32, r, p, c1, c0, bit}; if (!put_n(o, z, 7)) FAIL("out of memory"); }   // (scope Device, semantics None)
                else {
                    uint32_t old = nb++, has = nb++, clr = nb++, a = nb++, l = nb++, r = nb++;
                    uint32_t z[] = {4u << 16 | OpLoad, t_u32, old, p, 5u << 16 | PF_BitwiseAnd, t_u32, has, old, bit, 5u << 16 | OpIEqual, t_bool, clr, has, c0,
                                    3u << 16 | OpSelectionMerge, l, 0, 4u << 16 | OpBranchConditional, clr, a, l, 2u << 16 | OpLabel, a,
                                    7u << 16 | PF_AtomicOr, t_u32, r, p, c1, c0, bit, 2u << 16 | OpBranch, l, 2u << 16 | OpLabel, l};
                    if (!put_n(o, z, sizeof z / 4)) FAIL("out of memory");
                    cur = l; if (rec && cur_orig < bound) rec[cur_orig] = l;
                }
            }
        }
        if (!put_n(o, in, len)) FAIL("out of memory");
        i += len;
    }
    (void)cur;
    o->w[3] = nb;
    if (early) *early = add_early ? kind : 0;
    free(psc); free(rt); free(dset); free(dbind); free(ity); free(bi); free(vsc); free(pool);
    return 1;
fail:
    free(psc); free(rt); free(dset); free(dbind); free(ity); free(bi); free(vsc); free(pool);
    return -1;
#undef FAIL
}
uint32_t *vka_spv_pool_fb(const uint32_t *w, size_t nw, uint32_t set, uint32_t tex_binding, uint32_t fb_set, uint32_t fb_binding, unsigned flags, uint32_t alpha_spec, size_t *out_nw, int *sites, int *early, char *err, size_t errn) {
    int s0 = 0, e0 = 0; if (!sites) sites = &s0; if (!early) early = &e0;
    *sites = 0; *early = 0; if (errn) err[0] = 0;
    if (nw < 5 || w[0] != 0x07230203) { snprintf(err, errn, "not SPIR-V"); return NULL; }
    uint32_t *rec = calloc(w[3], 4); vec_t o = {0};
    if (!rec) { snprintf(err, errn, "out of memory"); return NULL; }
    int r = pf_pass(w, nw, set, tex_binding, fb_set, fb_binding, flags, alpha_spec, NULL, rec, &o, sites, early, err, errn);
    if (r <= 0) { free(rec); free(o.w); *sites = 0; return NULL; }   // (0: no pool read, err empty)
    free(o.w); o = (vec_t){0}; *sites = 0;
    r = pf_pass(w, nw, set, tex_binding, fb_set, fb_binding, flags, alpha_spec, rec, NULL, &o, sites, early, err, errn);
    free(rec);
    if (r <= 0) { free(o.w); *sites = 0; return NULL; }
    *out_nw = o.n;
    return o.w;
}

// vka_spv_input_remap: a pixel shader drawn behind another stage than the one it was made for. A depth-only prepass whose own mesh modules Qualcomm's driver draws wrong
// is drawn with its colour pass's mesh module instead (vka_draw.c mesh_cut, profile mesh_prepass_cut): that module writes the values the prepass's pixel shader reads at
// other locations, and some not at all. So each user Input variable at location L (L < 16) moves to location (map >> 4L) & 0xf, or, where that nibble is 0xf, becomes a
// Private vec4 holding (0, 0, 0, 1): what Maxwell reads for a generic attribute no earlier stage writes, and what a vertex shader's padded outputs give (vk_android_spv.py
// init_outputs). Its decorations go, and before SPIR-V 1.4 it leaves the entry point's interface; access chains into it are retyped as Private pointers
uint32_t *vka_spv_input_remap(const uint32_t *w, size_t nw, uint64_t map, size_t *out_nw, uint32_t *moved, uint32_t *consts, char *err, size_t errn) {
    *moved = *consts = 0; if (errn) err[0] = 0;
    if (nw < 5 || w[0] != 0x07230203) { snprintf(err, errn, "not SPIR-V"); return NULL; }
    uint32_t bound = w[3], ver = w[1];
    uint32_t *loc = calloc(bound, 4), *ptr_sc = calloc(bound, 4), *ptr_to = calloc(bound, 4), *var_ty = calloc(bound, 4);
    uint8_t *kind = calloc(bound, 1);   // 1 an Input variable with a location, 2 a built-in, 4 a constant input (or a pointer into one), 8 a moved input
    vec_t o = {0}; char *e = err;
    if (!loc || !ptr_sc || !ptr_to || !var_ty || !kind) { snprintf(e, errn, "out of memory"); goto fail; }
    for (uint32_t i = 0; i < bound; i++) loc[i] = ~0u;
    uint32_t t_f32 = 0, t_v4f = 0;
    for (size_t i = 5; i < nw;) {   // pass 1: types, Input variables, their locations
        uint32_t op = w[i] & 0xffff, len = w[i] >> 16;
        if (!len || i + len > nw) { snprintf(e, errn, "bad instruction at word %zu", i); goto fail; }
        if (op == OpDecorate && len >= 4 && w[i + 1] < bound) { if (w[i + 2] == DecLocation) loc[w[i + 1]] = w[i + 3]; else if (w[i + 2] == 11) kind[w[i + 1]] |= 2; }
        else if (op == OpTypeFloat && len >= 3 && w[i + 2] == 32 && !t_f32) t_f32 = w[i + 1];
        else if (op == OpTypeVector && len >= 4 && w[i + 2] == t_f32 && t_f32 && w[i + 3] == 4 && !t_v4f) t_v4f = w[i + 1];
        else if (op == OpTypePointer && len >= 4 && w[i + 1] < bound) { ptr_sc[w[i + 1]] = w[i + 2]; ptr_to[w[i + 1]] = w[i + 3]; }
        else if (op == OpVariable && len >= 4 && w[i + 1] < bound && w[i + 2] < bound && w[i + 3] == SCInput) var_ty[w[i + 2]] = w[i + 1];
        i += len;
    }
    uint16_t taken = 0;
    for (uint32_t v = 0; v < bound; v++) {
        if (!var_ty[v] || (kind[v] & 2)) continue;
        if (loc[v] >= 16) { snprintf(e, errn, "input %u at location %u (%s)", v, loc[v], loc[v] == ~0u ? "none" : "past 15"); goto fail; }
        uint32_t to = (uint32_t)(map >> (4 * loc[v])) & 0xf;
        if (to == 0xf) {
            if (ptr_to[var_ty[v]] != t_v4f || !t_v4f) { snprintf(e, errn, "input at location %u is not a float vec4", loc[v]); goto fail; }
            kind[v] |= 4; (*consts) |= 1u << loc[v];
        } else {
            if (taken >> to & 1) { snprintf(e, errn, "two inputs moved to location %u", to); goto fail; }
            taken |= (uint16_t)(1u << to);
            if (to != loc[v]) { kind[v] |= 8; (*moved) |= 1u << loc[v]; loc[v] = to; }
        }
    }
    if (!*consts && !*moved) { e[0] = 0; goto fail; }
    // Pass 2: pointers derived from a constant input (access chains into it), and refusals: a pointer to it stored, copied, passed or selected
    for (size_t i = 5; i < nw; i += w[i] >> 16) {
        uint32_t op = w[i] & 0xffff, len = w[i] >> 16;
        if ((op == OpAccessChain || op == OpInBoundsAccessChain) && len >= 4 && w[i + 3] < bound && (kind[w[i + 3]] & 4)) {
            if (w[i + 1] >= bound || w[i + 2] >= bound) { snprintf(e, errn, "access chain at word %zu: an id past the bound", i); goto fail; }
            if (ptr_sc[w[i + 1]] != SCInput) { snprintf(e, errn, "access chain %u into a constant input with a pointer of another storage class", w[i + 2]); goto fail; }
            kind[w[i + 2]] |= 4;
            continue;
        }
        uint32_t from = op == 62 /*OpStore*/ || op == 63 /*OpCopyMemory*/ ? 1 : op == 57 /*OpFunctionCall*/ ? 4 : op == 83 /*OpCopyObject*/ || op == 67 /*OpPtrAccessChain*/ ? 3
                      : op == 245 /*OpPhi*/ || op == 169 /*OpSelect*/ ? 3 : 0;
        for (uint32_t k = from; from && k < len; k++) if (w[i + k] < bound && (kind[w[i + k]] & 4)) { snprintf(e, errn, "a constant input's pointer used by opcode %u", op); goto fail; }
    }
    // New ids: a Private pointer per pointee a constant input or a chain into one has, the constants 0.0, 1.0 and (0, 0, 0, 1)
    uint32_t nb = bound, priv_of[8][2], npriv = 0;   // [pointee, Private pointer]
    for (uint32_t v = 0; v < bound; v++) {
        if (!(kind[v] & 4)) continue;
        if (!var_ty[v] || (kind[v] & 2)) continue;
        uint32_t pt = ptr_to[var_ty[v]]; int f = 0; for (uint32_t k = 0; k < npriv; k++) f |= priv_of[k][0] == pt;
        if (!f) { if (npriv == 8) { snprintf(e, errn, "too many pointee types"); goto fail; } priv_of[npriv][0] = pt; priv_of[npriv++][1] = nb++; }
    }
    for (size_t i = 5; i < nw; i += w[i] >> 16) {
        uint32_t op = w[i] & 0xffff;
        if ((op == OpAccessChain || op == OpInBoundsAccessChain) && w[i + 1] < bound && w[i + 2] < bound && (kind[w[i + 2]] & 4)) {
            uint32_t pt = ptr_to[w[i + 1]]; int f = 0;
            for (uint32_t k = 0; k < npriv; k++) f |= priv_of[k][0] == pt;
            if (!f) { if (npriv == 8) { snprintf(e, errn, "too many pointee types"); goto fail; } priv_of[npriv][0] = pt; priv_of[npriv++][1] = nb++; }
        }
    }
    uint32_t c0 = 0, c1 = 0, cc = 0;
    if (*consts) { c0 = nb++; c1 = nb++; cc = nb++; }
    // Pass 3: the module
    put_n(&o, w, 5); o.w[3] = nb;
    int decl_done = 0;
    for (size_t i = 5; i < nw;) {
        uint32_t op = w[i] & 0xffff, len = w[i] >> 16;
        if (op == OpEntryPoint && ver < 0x00010400) {
            size_t at = o.n; if (!put(&o, 0)) goto oom;
            uint32_t k = 3; while (k < len && (w[i + k] & 0xff000000u) && (w[i + k] & 0xff) && (w[i + k] >> 8 & 0xff) && (w[i + k] >> 16 & 0xff)) k++;   // the name's words (a word with a zero byte ends it)
            k++; if (k > len) k = len;
            for (uint32_t j = 1; j < k; j++) if (!put(&o, w[i + j])) goto oom;
            for (uint32_t j = k; j < len; j++) if (!(w[i + j] < bound && (kind[w[i + j]] & 4) && var_ty[w[i + j]])) { if (!put(&o, w[i + j])) goto oom; }
            o.w[at] = (uint32_t)(o.n - at) << 16 | OpEntryPoint;
        } else if ((op == OpDecorate || op == OpDecorateId || op == OpDecorateString) && len >= 3 && w[i + 1] < bound && (kind[w[i + 1]] & 4) && var_ty[w[i + 1]]) {
            /* dropped: a Private variable takes no interface decoration */
        } else if (op == OpDecorate && len >= 4 && w[i + 2] == DecLocation && w[i + 1] < bound && (kind[w[i + 1]] & 8)) {
            if (!put_n(&o, w + i, 3) || !put(&o, loc[w[i + 1]])) goto oom;
        } else if (op == OpVariable && len >= 4 && w[i + 1] < bound && w[i + 2] < bound && (kind[w[i + 2]] & 4) && var_ty[w[i + 2]]) {
            if (!decl_done) {   // the new types and constants, before the first constant input (its pointee types are declared before it)
                for (uint32_t k = 0; k < npriv; k++) { uint32_t x[] = {4u << 16 | OpTypePointer, priv_of[k][1], SCPrivate, priv_of[k][0]}; if (!put_n(&o, x, 4)) goto oom; }
                uint32_t x[] = {4u << 16 | OpConstant, t_f32, c0, 0, 4u << 16 | OpConstant, t_f32, c1, 0x3f800000u, 7u << 16 | OpConstantComposite, t_v4f, cc, c0, c0, c0, c1};
                if (!put_n(&o, x, sizeof x / 4)) goto oom;
                decl_done = 1;
            }
            uint32_t pp = 0; for (uint32_t k = 0; k < npriv; k++) if (priv_of[k][0] == ptr_to[w[i + 1]]) pp = priv_of[k][1];
            uint32_t x[] = {5u << 16 | OpVariable, pp, w[i + 2], SCPrivate, cc};
            if (!put_n(&o, x, 5)) goto oom;
        } else if ((op == OpAccessChain || op == OpInBoundsAccessChain) && len >= 4 && w[i + 1] < bound && w[i + 2] < bound && (kind[w[i + 2]] & 4)) {
            uint32_t pp = 0; for (uint32_t k = 0; k < npriv; k++) if (priv_of[k][0] == ptr_to[w[i + 1]]) pp = priv_of[k][1];
            if (!put(&o, w[i]) || !put(&o, pp) || !put_n(&o, w + i + 2, len - 2)) goto oom;
        } else if (!put_n(&o, w + i, len)) goto oom;
        i += len;
    }
    free(loc); free(ptr_sc); free(ptr_to); free(var_ty); free(kind);
    *out_nw = o.n;
    return o.w;
oom:
    snprintf(e, errn, "out of memory");
fail:
    free(loc); free(ptr_sc); free(ptr_to); free(var_ty); free(kind); free(o.w);
    return NULL;
}

// vka_spv_table_pool: arrays of sampled images over a table of handles in a uniform buffer, read through the texture pool.
// The translator turns a texture picked at run time from a table of 64-bit handles in a uniform buffer (Ryujinx BindlessToArray; binding kind TEX_UBO with a count) into
// a fixed array of 32 combined image samplers and clamps the index to 31 (dmsh_xlate Program.cs QueryTextureArrayLengthFromBuffer), while the game's tables are longer:
// Hogwarts Legacy's reflection captures have 512 entries (two per capture, handed out in load order), its light probe volumes 784, its shadow maps 640. Every entry past
// 31 read element 31: another capture's cube map, normalised by the right capture's brightness (stone walls and floors a saturated red and orange in most launches).
// The table cannot be bound whole per draw (512 descriptors a draw for one binding), so each read goes where the console's goes: the handle is loaded from the table in
// the uniform buffer (word off / 4 + 2 k of its vec4 array, k clamped to the declared array) and its texture ID (low 20 bits, clamped to max_id) indexes the texture
// pool's sampled-image table (set pool_set binding pool_binding, one runtime array per image type, aliases of that binding as the library's own pool arrays are); the
// array's variable becomes its one sampler (every element had the same one), the replay binds a sampler there (vka_shader.c tabpool) and vka_spv_pool_fb gives the pool
// reads their feedback code as for any pool read. Per table t[j]: its array at set 0 `binding`, the uniform buffer at set 0 `ubo_binding`, element 0's byte offset `off`.
// Expected of the module: each use of the array is OpAccessChain with one index then OpLoad of the element (the index through GLSL.std.450 UMin with a constant, the
// translator's clamp, which is dropped). Returns the rewritten module (malloc'd, *out_nw words, *sites the loads rewritten); NULL with err empty when it reads none of the
// arrays, NULL with the reason in err when it cannot be rewritten (the caller then leaves the module and its binding records as built)
enum { TP_Capability = 17, TP_Extension = 10, TP_ExtInstImport = 11, TP_TypeSampler = 26, TP_TypeArray = 28, TP_IAdd = 128, TP_UMin = 38,
       TP_CapShaderNonUniform = 5301, TP_CapRuntimeDescriptorArray = 5302, TP_CapSampledImageArrayNonUniform = 5307, TP_DecNonUniform = 5300, TP_SCUniformConstant = 0, TP_MAX = 16 };   // TP_MAX: tables a module may have (Hogwarts Legacy: up to 15 arrays over one table, one per sampler)
#define TP_OP(n, op) ((uint32_t)(n) << 16 | (uint32_t)(op))
uint32_t *vka_spv_table_pool(const uint32_t *w, size_t nw, const vka_tabpool *t, int nt, uint32_t pool_set, uint32_t pool_binding, uint32_t max_id, size_t *out_nw, int *sites, char *err, size_t errn) {
    vec_t o = {0}; *sites = 0; err[0] = 0;
#define FAIL(...) do { snprintf(err, errn, __VA_ARGS__); goto fail; } while (0)
    uint32_t *dset = NULL, *dbind = NULL, *a1 = NULL, *a2 = NULL, *rty = NULL, *cval = NULL; uint16_t *dop = NULL; uint8_t *role = NULL, *nu = NULL;   // nu: ids the module already decorates NonUniform; role: 1 + j an array's variable, TP_MAX + 1 + j a chain into it, 2 TP_MAX + 1 + j its loaded element
    if (nw < 5 || w[0] != 0x07230203) { snprintf(err, errn, "not SPIR-V"); return NULL; }
    if (nt <= 0) return NULL;
    if (nt > TP_MAX) nt = TP_MAX;
    uint32_t bound = w[3];
    dset = malloc(bound * 4); dbind = malloc(bound * 4); a1 = calloc(bound, 4); a2 = calloc(bound, 4); rty = calloc(bound, 4); cval = calloc(bound, 4); dop = calloc(bound, 2); role = calloc(bound, 1); nu = calloc(bound, 1);
    if (!dset || !dbind || !a1 || !a2 || !rty || !cval || !dop || !role || !nu) FAIL("out of memory");
    memset(dset, 0xff, bound * 4); memset(dbind, 0xff, bound * 4);
    uint32_t glsl = 0, t_u32 = 0, t_f32 = 0, t_samp = 0, tvar[TP_MAX] = {0}, uvar[TP_MAX] = {0}, timg[TP_MAX] = {0}, tsi[TP_MAX] = {0}, kmax[TP_MAX] = {0};
    int cap_nu = 0, cap_si = 0, cap_rt = 0, has_ext = 0, nload = 0, nsload = 0, found = 0;
    size_t first_fn = nw, first_annot = nw, caps_end = 0, exts_end = 0;
    for (size_t i = 5; i < nw;) {
        uint32_t op = w[i] & 0xffff, len = w[i] >> 16; const uint32_t *in = w + i;
        if (!len || i + len > nw) FAIL("bad instruction at word %zu", i);
        if (!caps_end && op != TP_Capability) caps_end = i;
        if (!exts_end && op != TP_Capability && op != TP_Extension) exts_end = i;
        if (is_annot(op) && first_annot == nw) first_annot = i;
        if (op == OpFunction && first_fn == nw) first_fn = i;
        if (first_fn == nw) {   // declarations
            if (op == TP_Capability && len >= 2) { cap_nu |= in[1] == TP_CapShaderNonUniform; cap_si |= in[1] == TP_CapSampledImageArrayNonUniform; cap_rt |= in[1] == TP_CapRuntimeDescriptorArray; }
            else if (op == TP_Extension && len >= 8 && !memcmp(in + 1, "SPV_EXT_descriptor_indexing", 28)) has_ext = 1;
            else if (op == TP_ExtInstImport && len >= 6 && !memcmp(in + 2, "GLSL.std.450", 13)) glsl = in[1];
            else if (op == OpDecorate && len == 3 && in[1] < bound && in[2] == TP_DecNonUniform) nu[in[1]] = 1;   // (not decorated twice below)
            else if (op == OpDecorate && len >= 4 && in[1] < bound) { if (in[2] == DecDescriptorSet) dset[in[1]] = in[3]; else if (in[2] == DecBinding) dbind[in[1]] = in[3]; }
            else if (op == OpTypeInt && len >= 4 && in[1] < bound) { dop[in[1]] = OpTypeInt; if (in[2] == 32 && !in[3] && !t_u32) t_u32 = in[1]; }
            else if (op == OpTypeFloat && len >= 3 && in[1] < bound) { dop[in[1]] = OpTypeFloat; if (in[2] == 32 && !t_f32) t_f32 = in[1]; }
            else if (op == TP_TypeSampler && len >= 2 && !t_samp) t_samp = in[1];
            else if ((op == OpTypeVector || op == TP_TypeArray) && len >= 4 && in[1] < bound) { dop[in[1]] = (uint16_t)op; a1[in[1]] = in[2]; a2[in[1]] = in[3]; }   // element, count (a vector's literal, an array's constant)
            else if (op == OpTypeSampledImage && len >= 3 && in[1] < bound) { dop[in[1]] = OpTypeSampledImage; a1[in[1]] = in[2]; }
            else if (op == OpTypeStruct && len >= 3 && in[1] < bound) { dop[in[1]] = OpTypeStruct; a1[in[1]] = in[2]; }   // its first member
            else if (op == OpTypePointer && len >= 4 && in[1] < bound) { dop[in[1]] = OpTypePointer; a1[in[1]] = in[3]; a2[in[1]] = in[2]; }   // pointee, storage class
            else if (op == OpConstant && len >= 4 && in[2] < bound) { dop[in[2]] = OpConstant; rty[in[2]] = in[1]; cval[in[2]] = in[3]; }
            else if (op == OpVariable && len >= 4 && in[2] < bound && dset[in[2]] == 0) {
                for (int j = 0; j < nt; j++) {
                    if (dbind[in[2]] == t[j].binding) {   // UniformConstant pointer to an array of sampled images
                        uint32_t pt = in[1] < bound && dop[in[1]] == OpTypePointer ? a1[in[1]] : 0, el = pt && pt < bound && dop[pt] == TP_TypeArray ? a1[pt] : 0;
                        if (!el || el >= bound || dop[el] != OpTypeSampledImage) FAIL("binding %u is no array of sampled images", t[j].binding);
                        tvar[j] = in[2]; tsi[j] = el; timg[j] = a1[el]; role[in[2]] = (uint8_t)(1 + j); found++;
                    }
                    if (dbind[in[2]] == t[j].ubo_binding) {   // Uniform pointer to a struct whose first member is an array of vec4 float
                        uint32_t st = in[1] < bound && dop[in[1]] == OpTypePointer && a2[in[1]] == SCUniform ? a1[in[1]] : 0, ar = st && st < bound && dop[st] == OpTypeStruct ? a1[st] : 0;
                        uint32_t v = ar && ar < bound && dop[ar] == TP_TypeArray ? a1[ar] : 0, n = v ? a2[ar] : 0;
                        if (!v || v >= bound || dop[v] != OpTypeVector || a2[v] != 4 || a1[v] >= bound || dop[a1[v]] != OpTypeFloat || n >= bound || dop[n] != OpConstant) FAIL("binding %u is no uniform block of a vec4 array", t[j].ubo_binding);
                        if ((t[j].off & 7) || (uint64_t)cval[n] * 16 < (uint64_t)t[j].off + 8) FAIL("a table at byte %u of a block of %u vec4", t[j].off, cval[n]);
                        uvar[j] = in[2]; kmax[j] = (uint32_t)(((uint64_t)cval[n] * 16 - t[j].off) / 8 - 1);
                    }
                }
            }
        } else if (op == OpAccessChain && len == 5 && in[3] < bound && role[in[3]] >= 1 && role[in[3]] <= TP_MAX && in[2] < bound) role[in[2]] = (uint8_t)(TP_MAX + role[in[3]]);
        else if (op == OpLoad && len == 4 && in[3] < bound && role[in[3]] > TP_MAX && role[in[3]] <= 2 * TP_MAX && in[2] < bound) { role[in[2]] = (uint8_t)(TP_MAX + role[in[3]]); nload++; nsload += t[role[in[3]] - TP_MAX - 1].sampler_binding != 0; }
        else {   // any other use of an array or of a chain into one (words 1 and 2 of an instruction with a result are its type and its own id)
            for (uint32_t k = no_result(op) ? 1 : 3; k < len; k++) if (!pf_lit(op, k) && in[k] < bound && role[in[k]] && role[in[k]] <= 2 * TP_MAX)
                FAIL("the array at binding %u is used by opcode %u", t[(role[in[k]] - 1) % TP_MAX].binding, op);
        }
        i += len;
    }
    if (!found || !nload) goto none;   // not declared, or declared and never read: left as it is
    for (int j = 0; j < nt; j++) if (tvar[j] && !uvar[j]) FAIL("no uniform block at binding %u for the table of binding %u", t[j].ubo_binding, t[j].binding);
    if (!glsl || !t_u32 || !t_f32 || first_annot == nw || first_fn == nw) FAIL("no GLSL.std.450, 32-bit types, decorations or function");
    uint32_t nb = bound, mk_samp = 0, p_samp, p_f32, pool[TP_MAX] = {0}, rarr[TP_MAX] = {0}, prarr[TP_MAX] = {0}, pimg[TP_MAX] = {0}, koff[TP_MAX] = {0}, kkmax[TP_MAX] = {0};
    if (!t_samp) t_samp = mk_samp = nb++;
    p_samp = nb++; p_f32 = nb++;
    for (int j = 0; j < nt; j++) {
        if (!tvar[j]) continue;
        for (int q = 0; q < j; q++) if (tvar[q] && timg[q] == timg[j]) { pool[j] = pool[q]; pimg[j] = pimg[q]; }
        if (!pool[j]) { rarr[j] = nb++; prarr[j] = nb++; pool[j] = nb++; pimg[j] = nb++; }
        kkmax[j] = nb++; if (t[j].off) koff[j] = nb++;
    }
    uint32_t k0 = nb, kid, kmaxid, im0; nb += 4; kid = nb++; kmaxid = nb++; im0 = nb; nb += (uint32_t)nload;
    const uint32_t k1 = k0 + 1, k2 = k0 + 2, k3 = k0 + 3;
    uint32_t rsamp = 0, prsamp = 0, spool = 0, k20 = 0, sp0 = 0, sm0 = 0, sbinding = 0;
    if (nsload) {
        rsamp = nb++; prsamp = nb++; spool = nb++; k20 = nb++;
        sp0 = nb; nb += (uint32_t)nsload; sm0 = nb; nb += (uint32_t)nsload;
        for (int j = 0; j < nt; j++) if (tvar[j] && t[j].sampler_binding) {
            if (sbinding && sbinding != t[j].sampler_binding) FAIL("different sampler pools in one module");
            sbinding = t[j].sampler_binding;
        }
    }
    int li = 0, sli = 0;
#define EMIT(...) do { const uint32_t x_[] = {__VA_ARGS__}; if (!put_n(&o, x_, sizeof x_ / 4)) goto oom; } while (0)
    if (!put_n(&o, w, 5)) goto oom;
    for (size_t i = 5; i < nw;) {
        uint32_t op = w[i] & 0xffff, len = w[i] >> 16; const uint32_t *in = w + i;
        if (i == caps_end) { if (!cap_nu) EMIT(TP_OP(2, TP_Capability), TP_CapShaderNonUniform); if (!cap_si) EMIT(TP_OP(2, TP_Capability), TP_CapSampledImageArrayNonUniform);
                             if (!cap_rt) EMIT(TP_OP(2, TP_Capability), TP_CapRuntimeDescriptorArray); }   // (the pool's arrays have no length)
        if (i == exts_end && !has_ext && w[1] < 0x10500) { uint32_t x[8] = {TP_OP(8, TP_Extension)}; memcpy(x + 1, "SPV_EXT_descriptor_indexing", 28); if (!put_n(&o, x, 8)) goto oom; }
        if (i == first_annot) {
            for (int j = 0; j < nt; j++) if (rarr[j]) EMIT(TP_OP(4, OpDecorate), pool[j], DecDescriptorSet, pool_set, TP_OP(4, OpDecorate), pool[j], DecBinding, pool_binding);
            for (int q = 0; q < nload; q++) EMIT(TP_OP(3, OpDecorate), im0 + (uint32_t)q, TP_DecNonUniform);
            if (spool) {
                EMIT(TP_OP(4, OpDecorate), spool, DecDescriptorSet, pool_set, TP_OP(4, OpDecorate), spool, DecBinding, sbinding);
                for (int q = 0; q < nsload; q++) EMIT(TP_OP(3, OpDecorate), sp0 + (uint32_t)q, TP_DecNonUniform, TP_OP(3, OpDecorate), sm0 + (uint32_t)q, TP_DecNonUniform);
            }
            // and the pool element's pointer (a chain's id, kept) and the sampled image (a load's id, now the OpSampledImage), the operands that reach the
            // pool at a non-uniform index (VUID-RuntimeSpirv-NonUniform-06274)
            for (uint32_t q = 1; q < bound; q++) if (role[q] > TP_MAX && !nu[q]) EMIT(TP_OP(3, OpDecorate), q, TP_DecNonUniform);
        }
        if (i == first_fn) {   // the sampler each array becomes, the pool's arrays, the constants
            if (mk_samp) EMIT(TP_OP(2, TP_TypeSampler), mk_samp);
            EMIT(TP_OP(4, OpTypePointer), p_samp, TP_SCUniformConstant, t_samp, TP_OP(4, OpTypePointer), p_f32, SCUniform, t_f32);
            for (uint32_t q = 0; q < 4; q++) EMIT(TP_OP(4, OpConstant), t_u32, k0 + q, q);
            EMIT(TP_OP(4, OpConstant), t_u32, kid, 0xfffff, TP_OP(4, OpConstant), t_u32, kmaxid, max_id);
            if (spool) EMIT(TP_OP(3, OpTypeRuntimeArray), rsamp, t_samp, TP_OP(4, OpTypePointer), prsamp, TP_SCUniformConstant, rsamp,
                            TP_OP(4, OpVariable), prsamp, spool, TP_SCUniformConstant, TP_OP(4, OpConstant), t_u32, k20, 20);
            for (int j = 0; j < nt; j++) {
                if (!tvar[j]) continue;
                EMIT(TP_OP(4, OpVariable), p_samp, tvar[j], TP_SCUniformConstant);
                if (rarr[j]) EMIT(TP_OP(3, OpTypeRuntimeArray), rarr[j], timg[j], TP_OP(4, OpTypePointer), prarr[j], TP_SCUniformConstant, rarr[j],
                                  TP_OP(4, OpVariable), prarr[j], pool[j], TP_SCUniformConstant, TP_OP(4, OpTypePointer), pimg[j], TP_SCUniformConstant, timg[j]);
                EMIT(TP_OP(4, OpConstant), t_u32, kkmax[j], kmax[j]);
                if (koff[j]) EMIT(TP_OP(4, OpConstant), t_u32, koff[j], t[j].off / 4);
            }
        }
        if (i < first_fn) {
            if (op == OpVariable && len >= 4 && in[2] < bound && role[in[2]] >= 1 && role[in[2]] <= TP_MAX) { i += len; continue; }   // declared again above, as a sampler
            if (op == OpEntryPoint && w[1] >= 0x10400) {   // (1.4 on: the interface lists every global)
                uint32_t np = spool != 0; for (int j = 0; j < nt; j++) np += rarr[j] != 0;
                if (!put(&o, TP_OP(len + np, OpEntryPoint)) || !put_n(&o, in + 1, len - 1)) goto oom;
                for (int j = 0; j < nt; j++) if (rarr[j] && !put(&o, pool[j])) goto oom;
                if (spool && !put(&o, spool)) goto oom;
                i += len; continue;
            }
        } else {
            if (!no_result(op) && len >= 3 && in[2] < bound && op != OpFunction) {   // what an index is made of: a bit-cast's operand, a UMin's two (cval: it is one)
                rty[in[2]] = in[1]; dop[in[2]] = (uint16_t)op; a1[in[2]] = len > 3 ? in[3] : 0; a2[in[2]] = 0; cval[in[2]] = 0;
                if (op == OpExtInst && len == 7 && in[3] == glsl && in[4] == TP_UMin) { a1[in[2]] = in[5]; a2[in[2]] = in[6]; cval[in[2]] = 1; }
            }
            if (op == OpAccessChain && len == 5 && in[2] < bound && role[in[2]] > TP_MAX && role[in[2]] <= 2 * TP_MAX) {   // %p = &array[index]: the pool's element of the handle at table entry k
                int j = role[in[2]] - TP_MAX - 1; uint32_t k = in[4];
                for (int hop = 0; hop < 4 && k < bound; hop++) {   // the index before the translator's clamp: through bit-casts, then UMin with a constant
                    if (dop[k] == OpBitcast && a1[k] < bound) k = a1[k];
                    else if (dop[k] == OpExtInst && cval[k] && a1[k] < bound && a2[k] < bound && (dop[a1[k]] == OpConstant) != (dop[a2[k]] == OpConstant)) { k = dop[a1[k]] == OpConstant ? a2[k] : a1[k]; break; }
                    else break;
                }
                if (k >= bound || !rty[k] || rty[k] >= bound || dop[rty[k]] != OpTypeInt) FAIL("the array at binding %u is indexed by no 32-bit integer", t[j].binding);
                uint32_t ku = k, kc = nb++, wd = nb++, vi = nb++, ci = nb++, hp = nb++, hf = nb++, hu = nb++, id = nb++, idc = nb++;
                if (rty[k] != t_u32) { ku = nb++; EMIT(TP_OP(4, OpBitcast), t_u32, ku, k); }
                EMIT(TP_OP(7, OpExtInst), t_u32, kc, glsl, TP_UMin, ku, kkmax[j]);
                if (koff[j]) { uint32_t w0 = nb++; EMIT(TP_OP(5, PF_ShiftLeftLogical), t_u32, w0, kc, k1, TP_OP(5, TP_IAdd), t_u32, wd, w0, koff[j]); }
                else EMIT(TP_OP(5, PF_ShiftLeftLogical), t_u32, wd, kc, k1);
                EMIT(TP_OP(5, PF_ShiftRightLogical), t_u32, vi, wd, k2, TP_OP(5, PF_BitwiseAnd), t_u32, ci, wd, k3);
                EMIT(TP_OP(7, OpAccessChain), p_f32, hp, uvar[j], k0, vi, ci, TP_OP(4, OpLoad), t_f32, hf, hp, TP_OP(4, OpBitcast), t_u32, hu, hf);
                EMIT(TP_OP(5, PF_BitwiseAnd), t_u32, id, hu, kid, TP_OP(7, OpExtInst), t_u32, idc, glsl, TP_UMin, id, kmaxid);
                EMIT(TP_OP(5, OpAccessChain), pimg[j], in[2], pool[j], idc);
                a2[in[2]] = hu;   // the same handle supplies the sampler when this element is loaded
                i += len; continue;
            }
            if (op == OpLoad && len == 4 && in[2] < bound && role[in[2]] > 2 * TP_MAX) {   // %l = the element: the pool's image with the array's sampler
                int j = role[in[2]] - 2 * TP_MAX - 1; uint32_t im = im0 + (uint32_t)li++, sm = nb++;
                EMIT(TP_OP(4, OpLoad), timg[j], im, in[3]);
                if (t[j].sampler_binding) {
                    uint32_t sid = nb++, sp = sp0 + (uint32_t)sli; sm = sm0 + (uint32_t)sli++;
                    EMIT(TP_OP(5, PF_ShiftRightLogical), t_u32, sid, a2[in[3]], k20, TP_OP(5, OpAccessChain), p_samp, sp, spool, sid,
                         TP_OP(4, OpLoad), t_samp, sm, sp);
                } else EMIT(TP_OP(4, OpLoad), t_samp, sm, tvar[j]);
                EMIT(TP_OP(5, OpSampledImage), tsi[j], in[2], im, sm);
                (*sites)++; i += len; continue;
            }
        }
        if (!put_n(&o, in, len)) goto oom;
        i += len;
    }
#undef EMIT
#undef FAIL
    o.w[3] = nb;
    free(dset); free(dbind); free(a1); free(a2); free(rty); free(cval); free(dop); free(role); free(nu);
    *out_nw = o.n; return o.w;
oom:
    snprintf(err, errn, "out of memory");
fail:
none:
    free(o.w); free(dset); free(dbind); free(a1); free(a2); free(rty); free(cval); free(dop); free(role); free(nu);
    return NULL;
}
#undef TP_OP


// a later EQUAL pass may compare this depth with a value calculated by a different shader.
// Preserve the guest's separate arithmetic instructions as well as its explicit fused multiply-add. Follow the
// scalar SSA expression feeding a direct FragDepth store. Sampling coordinates and unrelated colour math stay fast.
uint32_t *vka_spv_precise_depth(const uint32_t *w, size_t nw, size_t *out_count) {
    enum { ExtInstImport = 11, FNegate = 127, FAdd = 129, FSub = 131, FMul = 133, FDiv = 136,
           GLSLstd450Fma = 50, NoContraction = 42 };
    if (nw < 5 || w[0] != 0x07230203 || !w[3] || w[3] > 0x3fffff) return NULL;
    uint32_t bound = w[3], glsl = 0, depth = 0;
    size_t insert = 0;
    for (size_t i = 5; i < nw;) {
        uint32_t op = w[i] & 0xffff, len = w[i] >> 16;
        if (!len || len > nw - i) return NULL;
        if (op == OpFunction) break;
        if (op == ExtInstImport && len == 6 && !memcmp(w + i + 2, "GLSL.std.450", 13)) glsl = w[i+1];
        if (op == OpDecorate && len == 4 && w[i+2] == DecBuiltIn && w[i+3] == PF_BIFragDepth) {
            insert = i;
            depth = w[i+1];
        }
        i += len;
    }
    if (!depth || depth >= bound) return NULL;
    struct expr { size_t offset; unsigned char first, stride, arithmetic, precise, seen; };
    struct expr *expr = calloc(bound, sizeof *expr);
    uint32_t *queue = malloc((size_t)bound * sizeof *queue), *out = NULL;
    size_t size = 0, additions = 0;
    if (!expr || !queue) goto done;
    for (size_t i = 5; i < nw;) {
        uint32_t op = w[i] & 0xffff, len = w[i] >> 16;
        if (!len || len > nw - i) goto done;
        if (op == OpDecorate && len == 3 && w[i+2] == NoContraction && w[i+1] < bound)
            expr[w[i+1]].precise = 1;
        if (op == OpStore && len >= 3 && w[i+1] == depth && w[i+2] < bound && !expr[w[i+2]].seen) {
            expr[w[i+2]].seen = 1;
            queue[size++] = w[i+2];
        }
        unsigned first = 0, stride = 1, arithmetic = 0;
        if ((op == FAdd || op == FSub || op == FMul || op == FDiv) && len == 5) {
            first = 3; arithmetic = 1;
        } else if (op == OpExtInst && len == 8 && glsl && w[i+3] == glsl && w[i+4] == GLSLstd450Fma) {
            first = 5; arithmetic = 1;
        } else if ((op == FNegate || op == OpCopyObject) && len == 4) first = 3;
        else if (op == OpSelect && len == 6) first = 4;
        else if (op == OpPhi && len >= 5) { first = 3; stride = 2; }
        if (first && w[i+2] < bound) {
            struct expr *e = &expr[w[i+2]];
            e->offset = i; e->first = first; e->stride = stride; e->arithmetic = arithmetic;
        }
        i += len;
    }
    for (size_t q = 0; q < size; q++) {
        const struct expr *e = &expr[queue[q]];
        if (!e->first) continue;
        if (e->arithmetic && !e->precise) additions++;
        unsigned len = w[e->offset] >> 16;
        for (unsigned j = e->first; j < len; j += e->stride) {
            uint32_t id = w[e->offset+j];
            if (id >= bound || expr[id].seen) continue;
            expr[id].seen = 1;
            queue[size++] = id;
        }
    }
    if (!additions || nw > SIZE_MAX / sizeof *out - 3 * additions) goto done;
    out = malloc((nw + 3 * additions) * sizeof *out);
    if (!out) goto done;
    memcpy(out, w, insert * sizeof *out);
    size_t pos = insert;
    for (size_t q = 0; q < size; q++) {
        uint32_t id = queue[q];
        if (expr[id].arithmetic && !expr[id].precise) {
            out[pos++] = (3u << 16) | OpDecorate; out[pos++] = id; out[pos++] = NoContraction;
        }
    }
    memcpy(out + pos, w + insert, (nw - insert) * sizeof *out);
    *out_count = nw + 3 * additions;
done:
    free(expr); free(queue);
    return out;
}

// warp shuffles of a pixel shader inside a quad as quad operations (vka_spv_quad_shfl; peanuts-docs/reference/shaders.md "Warp shuffles inside a quad read ended
// helper lanes on Turnip"). The translator calls a helper of its own for SHFL (HelperFunctionManager.GenerateShuffleXor / GenerateShuffle: 4 parameters, value / index /
// mask / valid pointer, one OpGroupNonUniformShuffle of lane ^ index (BFLY) or of (index & ~segment) | (lane & segment) (IDX)). With a constant index and a constant mask
// whose segment and clamp keep every lane's source inside its own quad (Maxwell's 0x1c03, a game's own derivatives), a BFLY of 1, 2 or 3 is exactly a quad swap
// (horizontal, vertical, diagonal) and an IDX a quad broadcast of one lane: lanes 0-3 of a Maxwell quad are top-left, top-right, bottom-left, bottom-right, as Vulkan's
// quad index in a fragment shader. Vulkan keeps helper invocations for quad operations; a plain shuffle may read a lane ir3 has already ended (its (eq) after the last
// instruction it counts as needing helpers), so on Turnip the result was garbage on every quad a triangle edge crosses
enum { QX_Capability = 17, QX_FunctionCall = 57, QX_BitwiseAnd = 199, QX_BitwiseXor = 198, QX_GNUQuadBroadcast = 365, QX_GNUQuadSwap = 366, QX_CapGroupNonUniformQuad = 68 };
// The quad operation that is exactly the helper's call for every lane: 0-2 a swap's direction (BFLY), 4 + q a broadcast of quad lane q (IDX), -1 none. Every source lane
// must pass the helper's test (source <= its segment's top), so the helper never returns its own value instead
static int qx_quad_op(int kind, uint32_t b, uint32_t c) {
    uint32_t clamp = c & 0x1f, seg = (c >> 8) & 0x1f; int q = -1;
    if (kind == 1 && (b < 1 || b > 3)) return -1;
    for (uint32_t lane = 0; lane < 32; lane++) {
        uint32_t src = kind == 1 ? lane ^ b : (b & ~seg) | (lane & seg), top = (clamp & ~seg) | (lane & seg);
        if (src > top || (src & ~3u) != (lane & ~3u)) return -1;
        if (kind == 2) { if (q >= 0 && (int)(src & 3) != q) return -1; q = (int)(src & 3); }
    }
    return kind == 1 ? (int)b - 1 : 4 + q;
}
#define QX_OP(i) ((w[i] & 0xffff) == QX_FunctionCall && (w[i] >> 16) == 8 && w[(i) + 3] < bound && helper[w[(i) + 3]] && w[(i) + 5] < bound && w[(i) + 6] < bound \
                  && isconst[w[(i) + 5]] && isconst[w[(i) + 6]] ? qx_quad_op(hkind[w[(i) + 3]], cval[w[(i) + 5]], cval[w[(i) + 6]]) : -1)
uint32_t *vka_spv_quad_shfl(const uint32_t *w, size_t nw, size_t *out_nw, int *sites, char *err, size_t errn) {
    if (err && errn) err[0] = 0;
    *sites = 0;
    if (nw < 5 || w[0] != 0x07230203 || !w[3] || w[3] > 0x3fffff) return NULL;
    uint32_t bound = w[3], t_u32 = 0, *cval = calloc(bound, 4), *ctype = calloc(bound, 4), *ptee = calloc(bound, 4), *helper = calloc(bound, 4);
    uint8_t *isconst = calloc(bound, 1), *hkind = calloc(bound, 1);
    int has_quad = 0; size_t cap_end = 0, func0 = 0;
    vec_t o = {0};
    const char *why = NULL;
    if (!cval || !ctype || !ptee || !helper || !isconst || !hkind) { why = "out of memory"; goto done; }
    for (size_t i = 5; i < nw;) {   // declarations: 32-bit constants, pointer pointees, the capability
        uint32_t op = w[i] & 0xffff, len = w[i] >> 16;
        if (!len || len > nw - i) { why = "malformed module"; goto done; }
        if (op == OpFunction) { func0 = i; break; }
        if (op == QX_Capability && len == 2) { cap_end = i + 2; if (w[i + 1] == QX_CapGroupNonUniformQuad) has_quad = 1; }
        else if (op == OpTypeInt && len == 4 && w[i + 2] == 32 && !w[i + 3]) t_u32 = w[i + 1];
        else if (op == OpConstant && len == 4 && w[i + 2] < bound) { cval[w[i + 2]] = w[i + 3]; ctype[w[i + 2]] = w[i + 1]; isconst[w[i + 2]] = 1; }
        else if (op == OpTypePointer && len == 4 && w[i + 1] < bound) ptee[w[i + 1]] = w[i + 3];
        i += len;
    }
    if (!func0 || !cap_end || !t_u32) goto done;
    for (size_t i = func0; i < nw;) {   // functions of a helper's shape: helper[F] = 1 + its valid pointer's pointee type, hkind[F] 1 BFLY, 2 IDX
        uint32_t len = w[i] >> 16;
        if (!len || len > nw - i) { why = "malformed module"; goto done; }
        if ((w[i] & 0xffff) != OpFunction || len != 5) { i += len; continue; }
        uint32_t f = w[i + 2], par[4] = {0}, ptype = 0; int np = 0, shuf = 0, other = 0, xor_idx = 0, and_idx = 0;
        size_t j = i + len;
        while (j < nw) {
            uint32_t op = w[j] & 0xffff, l = w[j] >> 16;
            if (!l || l > nw - j) { why = "malformed module"; goto done; }
            j += l;
            if (op == OpFunctionEnd) break;
            if (op == OpFunctionParameter && l == 3) { if (np < 4) par[np] = w[j - l + 2]; if (np == 3) ptype = w[j - l + 1]; np++; }
            else if (op == OpGNUShuffle) shuf++;
            else if (op >= OpGNUElect && op <= QX_GNUQuadSwap) other++;   // any other non-uniform group operation: not the helper
            else if ((op == QX_BitwiseXor || op == QX_BitwiseAnd) && l == 5 && np == 4 && (w[j - 2] == par[1] || w[j - 1] == par[1])) *(op == QX_BitwiseXor ? &xor_idx : &and_idx) = 1;
        }
        if (np == 4 && shuf == 1 && !other && (xor_idx || and_idx) && f < bound && ptype < bound && ptee[ptype]) helper[f] = 1 + ptee[ptype], hkind[f] = xor_idx ? 1 : 2;
        i = j;
    }
    // the constants the operations need: directions and quad lanes 0-2 / 0-3, the subgroup scope 3 (uint), -1 for each valid flag type
    uint32_t next = bound, kid[4] = {0}, m1_type[8] = {0}, m1_id[8] = {0}; int nm1 = 0;
    for (uint32_t q = 0; q < 4; q++) for (uint32_t id = 1; id < bound && !kid[q]; id++) if (isconst[id] && ctype[id] == t_u32 && cval[id] == q) kid[q] = id;
    for (size_t i = func0; i < nw; i += w[i] >> 16) {
        if (QX_OP(i) < 0) continue;
        uint32_t vt = helper[w[i + 3]] - 1; int have = 0;
        for (int m = 0; m < nm1; m++) if (m1_type[m] == vt) have = 1;
        if (!have) {
            if (nm1 == 8) { why = "more than 8 valid flag types"; *sites = 0; goto done; }
            m1_type[nm1] = vt;
            for (uint32_t c = 1; c < bound && !m1_id[nm1]; c++) if (isconst[c] && ctype[c] == vt && cval[c] == 0xffffffffu) m1_id[nm1] = c;
            nm1++;
        }
        (*sites)++;
    }
    if (!*sites) goto done;
    // the capability, new constants before the first function, each call a quad operation and a store of true into its valid flag
    int ok = put_n(&o, w, cap_end);
    if (ok && !has_quad) { uint32_t x[2] = {2u << 16 | QX_Capability, QX_CapGroupNonUniformQuad}; ok = put_n(&o, x, 2); }
    ok = ok && put_n(&o, w + cap_end, func0 - cap_end);
    for (uint32_t q = 0; q < 4 && ok; q++) if (!kid[q]) { kid[q] = next++; uint32_t x[4] = {4u << 16 | OpConstant, t_u32, kid[q], q}; ok = put_n(&o, x, 4); }
    for (int m = 0; m < nm1 && ok; m++) if (!m1_id[m]) { m1_id[m] = next++; uint32_t x[4] = {4u << 16 | OpConstant, m1_type[m], m1_id[m], 0xffffffffu}; ok = put_n(&o, x, 4); }
    for (size_t i = func0; i < nw && ok; i += w[i] >> 16) {
        int q = QX_OP(i);
        if (q < 0) { ok = put_n(&o, w + i, w[i] >> 16); continue; }
        uint32_t vt = helper[w[i + 3]] - 1, m1 = 0;
        for (int m = 0; m < nm1; m++) if (m1_type[m] == vt) m1 = m1_id[m];
        // the call's result type and id; the value is the helper's int parameter, of the result's type; scope Subgroup (3); a swap's direction or a broadcast's lane
        uint32_t x[9] = {6u << 16 | (q < 4 ? QX_GNUQuadSwap : QX_GNUQuadBroadcast), w[i + 1], w[i + 2], kid[3], w[i + 4], kid[q & 3], 3u << 16 | OpStore, w[i + 7], m1};
        ok = put_n(&o, x, 9);
    }
    if (!ok) { why = "out of memory"; *sites = 0; goto done; }
    o.w[3] = next; *out_nw = o.n;
done:
    free(cval); free(ctype); free(ptee); free(helper); free(isconst); free(hkind);
    if (why) { if (err && errn) snprintf(err, errn, "%s", why); free(o.w); return NULL; }
    if (!*sites) { free(o.w); return NULL; }
    return o.w;
}
#undef QX_OP

// The c0 word a value was loaded from: through bitcasts and a load to an access chain {c0, 0, <constant word>, 0}; -1 for anything else (vka_spv_cs_img_ubo's subtrahend check)
static int c0_slot(const uint32_t *w, const uint32_t *def_at, const uint8_t *is_const, const uint32_t *cval, uint32_t bound, uint32_t c0_var, uint32_t id) {
    for (int step = 0; step < 8 && id < bound && def_at[id]; step++) {
        const uint32_t *d = w + def_at[id]; uint32_t op = d[0] & 0xffff, len = d[0] >> 16;
        if ((op == OpBitcast && len == 4) || (op == OpLoad && len >= 4)) { id = d[3]; continue; }
        if (op == 199 /* OpBitwiseAnd */ && len == 5 && d[4] < bound && is_const[d[4]] && cval[d[4]] && (cval[d[4]] | (cval[d[4]] - 1)) == 0xffffffffu) { id = d[3]; continue; }   // base aligned down (base & ~(2^k-1)): the same word
        if ((op == OpAccessChain || op == OpInBoundsAccessChain) && len == 7 && d[3] == c0_var && d[4] < bound && is_const[d[4]] && cval[d[4]] == 0 &&
            d[5] < bound && is_const[d[5]] && d[6] < bound && is_const[d[6]] && cval[d[6]] == 0) return (int)cval[d[5]];
        return -1;
    }
    return -1;
}
// Compute shaders whose bindless storage image handles come from constant byte offsets of a UBO_PTR buffer (c0[33 + reg]):
// Ryujinx cannot trace through UBO_PTR global loads, so it emits a 32-element storage image array (cp_i*_cb0_40000000_) with UMin(tid, 31)
// that the build marks BF_NOSLOT (bound as null). Each resolved access chain is replaced by a scalar storage image variable at a Set 0 binding
// that the replay binds via DMSH_VK_KIND_IMG_UBO(reg, off).
uint32_t *vka_spv_cs_img_ubo(const uint32_t *w, size_t nw,
                             const uint32_t *ubo_ptr_binds, const int16_t *ubo_ptr_regs, int n_uboptr,
                             uint32_t c0_binding,
                             const uint32_t *noslot_binds, int n_noslot,
                             uint64_t used_bind_mask,
                             vka_csimg_site *sites, int max_sites, int *nsites,
                             size_t *out_nw, char *err, size_t errn) {
    enum { CI_OpConstant = 43, CI_OpImageTexelPointer = 98, CI_OpImageWrite = 99, CI_OpIAdd = 128, CI_OpISub = 130,
           CI_OpShiftRightLogical = 194, CI_OpBitwiseAnd = 199,
           CI_DecBinding = 33, CI_DecDescriptorSet = 34, CI_DecNonUniform = 5300,
           CI_SCUniformConstant = 0, CI_GLSL_UMin = 38, CI_GLSL_SMin = 39 };
    if (err && errn) err[0] = 0;
    if (nsites) *nsites = 0;
    if (out_nw) *out_nw = 0;
    if (nw < 5 || w[0] != 0x07230203 || !w[3] || w[3] > 0x3fffff || n_uboptr <= 0 || n_noslot <= 0 || !sites || max_sites <= 0) return NULL;
    uint32_t bound = w[3], ver = w[1];
    uint32_t *dset = calloc(bound, 4), *dbind = calloc(bound, 4), *cval = calloc(bound, 4), *def_at = calloc(bound, 4);
    uint8_t *has_set = calloc(bound, 1), *has_bind = calloc(bound, 1), *is_i32_ty = calloc(bound, 1), *is_const = calloc(bound, 1);
    int16_t *uboptr_reg = malloc(bound * sizeof *uboptr_reg);
    int8_t *noslot_idx = malloc(bound * sizeof *noslot_idx);
    uint32_t *ac_site = calloc(bound, 4);      // 1 + site index for each rewritten OpAccessChain id
    uint8_t *drop_nu = calloc(bound, 1);       // 1 for OpLoad ids whose NonUniform decoration should be dropped
    uint8_t *var_bad = calloc(bound, 1);       // 1 if a noslot array variable has any non-resolvable or non-AccessChain use
    uint8_t *dead_var = calloc(bound, 1);
    uint8_t *load_site = calloc(bound, 1);     // 1 + site index for OpLoad of a rewritten access chain
    vec_t o = {0};
    const char *why = NULL;
    if (!dset || !dbind || !cval || !def_at || !has_set || !has_bind || !is_i32_ty || !is_const ||
        !uboptr_reg || !noslot_idx || !ac_site || !drop_nu || !var_bad || !dead_var || !load_site) {
        why = "out of memory"; goto done;
    }
    for (uint32_t i = 0; i < bound; i++) { uboptr_reg[i] = -1; noslot_idx[i] = -1; }
    uint32_t c0_var = 0;
    size_t first_annot = 0, first_fn = 0;
    for (size_t i = 5; i < nw;) {
        uint32_t op = w[i] & 0xffff, len = w[i] >> 16;
        if (!len || len > nw - i) { why = "malformed module"; goto done; }
        if (!first_annot && (op == OpDecorate || op == OpMemberDecorate || op == OpDecorateId || op == OpDecorateString || op == OpMemberDecorateString)) first_annot = i;
        if (!first_fn && op == OpFunction) first_fn = i;
        if (op == OpDecorate && len >= 4 && w[i + 1] < bound) {
            if (w[i + 2] == CI_DecDescriptorSet) { dset[w[i + 1]] = w[i + 3]; has_set[w[i + 1]] = 1; }
            else if (w[i + 2] == CI_DecBinding) { dbind[w[i + 1]] = w[i + 3]; has_bind[w[i + 1]] = 1; }
        } else if (op == OpTypeInt && len >= 4 && w[i + 1] < bound && w[i + 2] == 32) {
            is_i32_ty[w[i + 1]] = 1;
        } else if (op == CI_OpConstant && len == 4 && w[i + 1] < bound && w[i + 2] < bound && is_i32_ty[w[i + 1]]) {
            cval[w[i + 2]] = w[i + 3]; is_const[w[i + 2]] = 1;
        } else if (op == OpVariable && len >= 4 && w[i + 2] < bound) {
            uint32_t vid = w[i + 2];
            if (has_set[vid] && dset[vid] == 0 && has_bind[vid]) {
                uint32_t b = dbind[vid];
                if (b == c0_binding) c0_var = vid;
                for (int k = 0; k < n_uboptr; k++) if (ubo_ptr_binds[k] == b) uboptr_reg[vid] = ubo_ptr_regs[k];
                if (w[i + 3] == CI_SCUniformConstant)
                    for (int k = 0; k < n_noslot; k++) if (noslot_binds[k] == b) noslot_idx[vid] = (int8_t)k;
            }
        } else if (first_fn && len >= 3 && w[i + 2] < bound &&
                   (op == OpLoad || op == OpAccessChain || op == OpInBoundsAccessChain || op == OpBitcast ||
                    op == CI_OpIAdd || op == CI_OpISub || op == CI_OpShiftRightLogical || op == CI_OpBitwiseAnd || op == OpExtInst)) {
            def_at[w[i + 2]] = (uint32_t)i;
        }
        i += len;
    }
    if (!first_fn || !first_annot || !c0_var) goto done;

    // Verify all function-body uses of noslot variables are single-index OpAccessChains
    for (size_t i = first_fn; i < nw;) {
        uint32_t op = w[i] & 0xffff, len = w[i] >> 16;
        if ((op == OpAccessChain || op == OpInBoundsAccessChain) && len == 5 && w[i + 3] < bound && noslot_idx[w[i + 3]] >= 0) {
            i += len; continue;
        }
        for (uint32_t k = 1; k < len; k++) {
            if (op == OpExtInst && k == 4) continue;
            if (w[i + k] < bound && noslot_idx[w[i + k]] >= 0) var_bad[w[i + k]] = 1;
        }
        i += len;
    }

    // Trace each OpAccessChain on a noslot variable to (ubo_reg, ubo_off)
    uint32_t site_ptr_ty[32] = {0};
    uint32_t site_orig_var[32] = {0};
    int nst = 0;
    if (max_sites > 32) max_sites = 32;
    for (size_t i = first_fn; i < nw;) {
        uint32_t op = w[i] & 0xffff, len = w[i] >> 16;
        if ((op == OpAccessChain || op == OpInBoundsAccessChain) && len == 5 && w[i + 2] < bound && w[i + 3] < bound && noslot_idx[w[i + 3]] >= 0) {
            uint32_t ac_id = w[i + 2], ptr_ty = w[i + 1], var_id = w[i + 3], cur = w[i + 4];
            if (var_bad[var_id]) { i += len; continue; }
            int16_t found_reg = -1; uint32_t found_off = 0; int ok_trace = 0;
            for (int step = 0; step < 16 && cur < bound && def_at[cur]; step++) {
                const uint32_t *d = w + def_at[cur]; uint32_t dop = d[0] & 0xffff, dlen = d[0] >> 16;
                if (dop == OpBitcast && dlen == 4) { cur = d[3]; continue; }
                if (dop == OpExtInst && dlen == 7 && (d[4] == CI_GLSL_UMin || d[4] == CI_GLSL_SMin)) {
                    cur = (d[5] < bound && is_const[d[5]]) ? d[6] : d[5]; continue;
                }
                if (dop == CI_OpBitwiseAnd && dlen == 5) {
                    if (d[4] < bound && is_const[d[4]]) { cur = d[3]; continue; }
                    if (d[3] < bound && is_const[d[3]]) { cur = d[4]; continue; }
                    break;
                }
                if (dop == OpLoad && dlen >= 4) { cur = d[3]; continue; }
                if ((dop == OpAccessChain || dop == OpInBoundsAccessChain) && dlen == 6 && d[3] < bound && uboptr_reg[d[3]] >= 0) {
                    int16_t ureg = uboptr_reg[d[3]];
                    uint32_t sc = d[5], byte_off = 0, sub = 0; int saw_shr = 0;
                    for (int s2 = 0; s2 < 12 && sc < bound && def_at[sc]; s2++) {
                        const uint32_t *sd = w + def_at[sc]; uint32_t sop = sd[0] & 0xffff, slen = sd[0] >> 16;
                        if (sop == OpBitcast && slen == 4) { sc = sd[3]; continue; }
                        if (sop == CI_OpShiftRightLogical && slen == 5 && sd[4] < bound && is_const[sd[4]] && cval[sd[4]] == 2) {
                            saw_shr = 1; sc = sd[3]; continue;
                        }
                        if (sop == CI_OpISub && slen == 5 && !sub) { sub = sd[4]; sc = sd[3]; continue; }   // (base + off) - base: the subtrahend is checked below
                        if (sop == CI_OpIAdd && slen == 5) {
                            if (sd[4] < bound && is_const[sd[4]]) { byte_off += cval[sd[4]]; sc = sd[3]; continue; }
                            if (sd[3] < bound && is_const[sd[3]]) { byte_off += cval[sd[3]]; sc = sd[4]; continue; }
                            break;
                        }
                        if (sop == OpLoad && slen >= 4) { sc = sd[3]; continue; }
                        if ((sop == OpAccessChain || sop == OpInBoundsAccessChain) && slen == 7 && sd[3] == c0_var &&
                            sd[4] < bound && is_const[sd[4]] && cval[sd[4]] == 0 &&
                            sd[5] < bound && is_const[sd[5]] && cval[sd[5]] == (uint32_t)(33 + ureg) &&
                            sd[6] < bound && is_const[sd[6]] && cval[sd[6]] == 0) {
                            if (saw_shr && byte_off <= 0xFFFFu && (!sub || c0_slot(w, def_at, is_const, cval, bound, c0_var, sub) == 33 + ureg)) { found_reg = ureg; found_off = byte_off; ok_trace = 1; }
                            break;
                        }
                        break;
                    }
                    break;
                }
                break;
            }
            if (!ok_trace) { var_bad[var_id] = 1; i += len; continue; }
            int si = -1;
            for (int k = 0; k < nst; k++)
                if (site_orig_var[k] == var_id && sites[k].ubo_reg == found_reg && sites[k].ubo_off == (uint16_t)found_off) { si = k; break; }
            if (si < 0) {
                if (nst >= max_sites) { var_bad[var_id] = 1; i += len; continue; }
                uint32_t ob = dbind[var_id], nb_bind = ob;
                int reused = 0;
                for (int k = 0; k < nst; k++) if (sites[k].orig_bind == ob) reused = 1;
                if (reused) {
                    nb_bind = UINT32_MAX;
                    for (uint32_t b = 0; b < 64; b++) if (!(used_bind_mask >> b & 1)) { nb_bind = b; used_bind_mask |= 1ull << b; break; }
                    if (nb_bind == UINT32_MAX) { var_bad[var_id] = 1; i += len; continue; }
                }
                si = nst++;
                sites[si] = (vka_csimg_site){nb_bind, ob, found_reg, (uint16_t)found_off, 0};
                site_ptr_ty[si] = ptr_ty;
                site_orig_var[si] = var_id;
            }
            ac_site[ac_id] = (uint32_t)(si + 1);
        }
        i += len;
    }

    // Discard any sites belonging to variables that had any unresolvable access chain
    int clean_n = 0; int remap[32];
    for (int k = 0; k < nst; k++) {
        if (var_bad[site_orig_var[k]]) { remap[k] = -1; continue; }
        remap[k] = clean_n;
        dead_var[site_orig_var[k]] = 1;
        if (clean_n != k) { sites[clean_n] = sites[k]; site_ptr_ty[clean_n] = site_ptr_ty[k]; site_orig_var[clean_n] = site_orig_var[k]; }
        clean_n++;
    }
    if (!clean_n) goto done;
    for (uint32_t id = 0; id < bound; id++) {
        if (ac_site[id]) {
            int r = remap[ac_site[id] - 1];
            ac_site[id] = r >= 0 ? (uint32_t)(r + 1) : 0;
        }
    }

    // Track OpLoads of rewritten access chains and whether those loaded images are written
    for (size_t i = first_fn; i < nw;) {
        uint32_t op = w[i] & 0xffff, len = w[i] >> 16;
        if (op == OpLoad && len >= 4 && w[i + 2] < bound && w[i + 3] < bound && ac_site[w[i + 3]]) {
            drop_nu[w[i + 2]] = 1;
            load_site[w[i + 2]] = (uint8_t)ac_site[w[i + 3]];
        } else if (op == CI_OpImageTexelPointer && len >= 4 && w[i + 3] < bound && ac_site[w[i + 3]]) {
            sites[ac_site[w[i + 3]] - 1].writes = 1;
        } else if (op == CI_OpImageWrite && len >= 4 && w[i + 1] < bound && load_site[w[i + 1]]) {
            sites[load_site[w[i + 1]] - 1].writes = 1;
        }
        i += len;
    }

    uint32_t nb = bound, new_var[32];
    for (int k = 0; k < clean_n; k++) new_var[k] = nb++;

    if (!put_n(&o, w, 5)) { why = "out of memory"; goto done; }
    for (size_t i = 5; i < nw;) {
        uint32_t op = w[i] & 0xffff, len = w[i] >> 16; const uint32_t *in = w + i;
        if (op == OpEntryPoint && ver >= 0x10400) {
            // the execution model, the entry's id and its name string are kept as they are; only the interface ids after the string are dropped or added
            uint32_t ifc = 3; while (ifc < len && (in[ifc] & 0xff000000u)) ifc++;   // the word that ends the string (its last byte 0)
            if (ifc >= len) { why = "entry point name not terminated"; goto done; }
            ifc++;
            uint32_t tn = ifc - 1;
            for (uint32_t k = ifc; k < len; k++) if (in[k] >= bound || !dead_var[in[k]]) tn++;
            tn += (uint32_t)clean_n;
            if (tn + 1 > 0xffff) { why = "entry point too long"; goto done; }
            if (!put(&o, ((tn + 1) << 16) | OpEntryPoint) || !put_n(&o, in + 1, ifc - 1)) { why = "out of memory"; goto done; }
            for (uint32_t k = ifc; k < len; k++) if ((in[k] >= bound || !dead_var[in[k]]) && !put(&o, in[k])) { why = "out of memory"; goto done; }
            if (clean_n && !put_n(&o, new_var, (size_t)clean_n)) { why = "out of memory"; goto done; }
            i += len; continue;
        }
        if (i == first_annot) {
            for (int k = 0; k < clean_n; k++) {
                uint32_t x[8] = {4u << 16 | OpDecorate, new_var[k], CI_DecDescriptorSet, 0,
                                 4u << 16 | OpDecorate, new_var[k], CI_DecBinding, sites[k].binding};
                if (!put_n(&o, x, 8)) { why = "out of memory"; goto done; }
            }
        }
        if (i == first_fn) {
            for (int k = 0; k < clean_n; k++) {
                uint32_t x[4] = {4u << 16 | OpVariable, site_ptr_ty[k], new_var[k], CI_SCUniformConstant};
                if (!put_n(&o, x, 4)) { why = "out of memory"; goto done; }
            }
        }
        if (op == OpName && len >= 2 && in[1] < bound && (dead_var[in[1]] || ac_site[in[1]])) { i += len; continue; }
        if (op == OpDecorate && len >= 3 && in[1] < bound) {
            if (dead_var[in[1]] || ac_site[in[1]]) { i += len; continue; }
            if (in[2] == CI_DecNonUniform && drop_nu[in[1]]) { i += len; continue; }
        }
        if (op == OpVariable && len >= 4 && in[2] < bound && dead_var[in[2]]) { i += len; continue; }
        if ((op == OpAccessChain || op == OpInBoundsAccessChain) && len == 5 && in[2] < bound && ac_site[in[2]]) { i += len; continue; }
        if ((op == OpLoad || op == CI_OpImageTexelPointer) && len >= 4 && in[3] < bound && ac_site[in[3]]) {
            if (!put_n(&o, in, len)) { why = "out of memory"; goto done; }
            o.w[o.n - len + 3] = new_var[ac_site[in[3]] - 1];
            i += len; continue;
        }
        if (!put_n(&o, in, len)) { why = "out of memory"; goto done; }
        i += len;
    }
    o.w[3] = nb;
    *nsites = clean_n;
    *out_nw = o.n;
done:
    free(dset); free(dbind); free(cval); free(def_at); free(has_set); free(has_bind); free(is_i32_ty); free(is_const);
    free(uboptr_reg); free(noslot_idx); free(ac_site); free(drop_nu); free(var_bad); free(dead_var); free(load_site);
    if (why) { if (err && errn) snprintf(err, errn, "%s", why); free(o.w); return NULL; }
    if (!nsites || !*nsites) { free(o.w); return NULL; }
    return o.w;
}

uint32_t *vka_spv_gmem_bypass(const uint32_t *w, size_t nw, uint32_t base_binding, uint64_t cbuf_mask, uint64_t sbuf_ubo_mask, uint32_t gmem_binding, size_t *out_nw, int *sites, char *err, size_t errn) {
    enum { GB_FunctionEnd = 56, GB_FunctionCall = 57, GB_Label = 248, GB_BranchConditional = 250, GB_DecBinding = 33, GB_DecDescSet = 34 };
    if (err && errn) err[0] = 0;
    if (sites) *sites = 0;
    if (!cbuf_mask || !sbuf_ubo_mask || nw < 5 || w[0] != 0x07230203 || !w[3] || w[3] > 0x3fffff) return NULL;
    uint32_t bound = w[3], t_bool = 0, id_false = 0;
    uint32_t *bind_of = malloc((size_t)bound * 4), *set_of = calloc(bound, 4);
    uint8_t *vkind = calloc(bound, 1), *is_entry = calloc(bound, 1), *is_gmem_fn = calloc(bound, 1), *lbl_flags = calloc(bound, 1);
    size_t *patch_at = NULL, npatch = 0, pcap = 0, func0 = 0;
    vec_t o = {0};
    const char *why = NULL;
    if (!bind_of || !set_of || !vkind || !is_entry || !is_gmem_fn || !lbl_flags) { why = "out of memory"; goto done; }
    for (uint32_t i = 0; i < bound; i++) bind_of[i] = ~0u;
    for (size_t i = 5; i < nw;) {
        uint32_t op = w[i] & 0xffff, len = w[i] >> 16;
        if (!len || len > nw - i) { why = "malformed module"; goto done; }
        if (op == OpFunction) { func0 = i; break; }
        if (op == OpEntryPoint && len >= 4 && w[i + 2] < bound) is_entry[w[i + 2]] = 1;
        else if (op == OpDecorate && len >= 4 && w[i + 1] < bound) {
            if (w[i + 2] == GB_DecBinding) bind_of[w[i + 1]] = w[i + 3];
            else if (w[i + 2] == GB_DecDescSet) set_of[w[i + 1]] = w[i + 3];
        } else if (op == OpTypeBool && len == 2) t_bool = w[i + 1];
        else if (op == OpConstantFalse && len == 3 && w[i + 2] < bound) id_false = w[i + 2];
        else if (op == OpVariable && len >= 4 && w[i + 2] < bound && set_of[w[i + 2]] == 0 && bind_of[w[i + 2]] != ~0u) {
            uint32_t b = bind_of[w[i + 2]];
            if (b == gmem_binding) vkind[w[i + 2]] = 3;
            else if (b >= base_binding && b - base_binding < 64) {
                uint64_t bit = 1ull << (b - base_binding);
                if (cbuf_mask & bit) vkind[w[i + 2]] = 1;
                else if (sbuf_ubo_mask & bit) vkind[w[i + 2]] = 2;
            }
        }
        i += len;
    }
    if (!func0) goto done;
    // Sub-pass 1: identify raw global-memory helper functions (those that directly access GMEM_MAP)
    for (size_t i = func0; i < nw;) {
        uint32_t len = w[i] >> 16;
        if (!len || len > nw - i) { why = "malformed module"; goto done; }
        if ((w[i] & 0xffff) != OpFunction || len < 5) { i += len; continue; }
        uint32_t fid = w[i + 2]; int uses_gmem = 0;
        size_t j = i + len;
        while (j < nw) {
            uint32_t op = w[j] & 0xffff, l = w[j] >> 16;
            if (!l || l > nw - j) { why = "malformed module"; goto done; }
            if ((op == OpAccessChain || op == OpInBoundsAccessChain) && l >= 4 && w[j + 3] < bound && vkind[w[j + 3]] == 3) uses_gmem = 1;
            j += l;
            if (op == GB_FunctionEnd) break;
        }
        if (uses_gmem && fid < bound && !is_entry[fid]) is_gmem_fn[fid] = 1;
        i = j;
    }
    // Sub-pass 2: find non-entry helper functions that call a GMEM_MAP helper and check a non-c0 CBUF before a SBUF_UBO hit block
    for (size_t i = func0; i < nw;) {
        uint32_t len = w[i] >> 16;
        if (!len || len > nw - i) { why = "malformed module"; goto done; }
        if ((w[i] & 0xffff) != OpFunction || len < 5) { i += len; continue; }
        uint32_t fid = w[i + 2];
        size_t j = i + len, fend = j;
        int has_gmem_call = 0; uint32_t cur_lbl = 0;
        while (j < nw) {
            uint32_t op = w[j] & 0xffff, l = w[j] >> 16;
            if (!l || l > nw - j) { why = "malformed module"; goto done; }
            if (op == GB_Label && l >= 2 && w[j + 1] < bound) cur_lbl = w[j + 1];
            else if (cur_lbl && (op == OpAccessChain || op == OpInBoundsAccessChain) && l >= 4 && w[j + 3] < bound) {
                if (vkind[w[j + 3]] == 1) lbl_flags[cur_lbl] |= 1;
                else if (vkind[w[j + 3]] == 2) lbl_flags[cur_lbl] |= 2;
            } else if (op == GB_FunctionCall && l >= 4 && w[j + 3] < bound && is_gmem_fn[w[j + 3]]) has_gmem_call = 1;
            j += l;
            if (op == GB_FunctionEnd) { fend = j; break; }
        }
        if (has_gmem_call && fid < bound && !is_entry[fid] && !is_gmem_fn[fid]) {
            cur_lbl = 0;
            for (size_t k = i + len; k < fend;) {
                uint32_t op = w[k] & 0xffff, l = w[k] >> 16;
                if (op == GB_Label && l >= 2 && w[k + 1] < bound) cur_lbl = w[k + 1];
                else if (op == GB_BranchConditional && l >= 4 && cur_lbl && (lbl_flags[cur_lbl] & 1) && w[k + 2] < bound && (lbl_flags[w[k + 2]] & 2) && (!id_false || w[k + 1] != id_false)) {
                    if (npatch == pcap) { size_t nc = pcap ? pcap * 2 : 16; size_t *p = realloc(patch_at, nc * sizeof *p); if (!p) { why = "out of memory"; goto done; } patch_at = p; pcap = nc; }
                    patch_at[npatch++] = k;
                }
                k += l;
            }
        }
        i = fend;
    }
    if (!npatch) goto done;
    if (!id_false && !t_bool) { why = "no bool type"; goto done; }
    uint32_t next = bound, add_false = 0;
    if (!id_false) { id_false = add_false = next++; }
    if (!put_n(&o, w, func0)) { why = "out of memory"; goto done; }
    if (add_false) { uint32_t x[3] = {3u << 16 | OpConstantFalse, t_bool, id_false}; if (!put_n(&o, x, 3)) { why = "out of memory"; goto done; } }
    size_t pi = 0;
    for (size_t i = func0; i < nw;) {
        uint32_t l = w[i] >> 16;
        if (!put_n(&o, w + i, l)) { why = "out of memory"; goto done; }
        if (pi < npatch && patch_at[pi] == i) { o.w[o.n - l + 1] = id_false; pi++; }
        i += l;
    }
    o.w[3] = next;
    if (out_nw) *out_nw = o.n;
    if (sites) *sites = (int)npatch;
done:
    free(bind_of); free(set_of); free(vkind); free(is_entry); free(is_gmem_fn); free(lbl_flags); free(patch_at);
    if (why) { if (err && errn) snprintf(err, errn, "%s", why); free(o.w); return NULL; }
    if (!npatch) { free(o.w); return NULL; }
    return o.w;
}


// vka_spv_ids, the ids an instruction names, by the grammar's operand layouts (vka_spv_operands.h, made by packer/spv_operands.py); and
// vka_spv_lower_addr64, 64-bit integers that only carry a buffer address taken out (peanuts-docs/reference/shaders.md "Shaders with 64-bit integers on a driver without
// shaderInt64"). The translator reads and writes global memory through a physical storage buffer pointer made from the address's two 32-bit words: a uvec2 (low word
// first), OpBitcast to a 64-bit integer, OpConvertUToPtr. That 64-bit type is all that asks for the Int64 capability, which a device without shaderInt64 need not
// take. OpBitcast takes the uvec2 to the pointer itself (an integer vector of the pointer's width: SPIR-V 1.5, or SPV_KHR_physical_storage_buffer, which the
// translator declares), component 0 in the low bits as in the 64-bit bit-cast: the same address without a 64-bit value
#include "vka_spv_operands.h"
static const char *spv_layout(uint32_t op) {
    size_t lo = 0, hi = sizeof VKA_SPV_LAYOUT / sizeof *VKA_SPV_LAYOUT;
    while (lo < hi) { size_t m = (lo + hi) / 2; if (VKA_SPV_LAYOUT[m].op == op) return VKA_SPV_LAYOUT[m].k; if (VKA_SPV_LAYOUT[m].op < op) lo = m + 1; else hi = m; }
    return NULL;
}
static const char *spv_param(char kind, uint32_t v) {
    for (size_t i = 0; i < sizeof VKA_SPV_PARAMS / sizeof *VKA_SPV_PARAMS; i++) if (VKA_SPV_PARAMS[i].kind == kind && VKA_SPV_PARAMS[i].v == v) return VKA_SPV_PARAMS[i].k;
    return NULL;
}
// Reads the operands of layout k from in[*j] on; 0 when the words do not fit it
static int spv_walk(const char *k, const uint32_t *in, size_t len, size_t *j, uint32_t *pos, size_t *np, size_t *res, size_t *rtype) {
    for (; *k; k++) {
        char c = *k, q = (k[1] == '?' || k[1] == '*') ? k[1] : 0;
        if (q) k++;
        for (int reps = 0; ; reps++) {
            if (reps && q != '*') break;
            if (q && *j >= len) break;   // an optional operand left out, or the end of a list
            if (*j >= len && c != 'n') return 0;
            switch (c) {
            case 't': *rtype = *j; pos[(*np)++] = (uint32_t)(*j)++; break;
            case 'r': *res = (*j)++; break;
            case 'i': pos[(*np)++] = (uint32_t)(*j)++; break;
            case 'l': ++*j; break;
            case 's': { int end = 0;
                        while (*j < len && !end) { uint32_t x = in[(*j)++]; end = !(x & 0xff) || !(x & 0xff00) || !(x & 0xff0000) || !(x & 0xff000000); }
                        if (!end) return 0; break; }
            case 'n': *j = len; break;
            case 'w': if (*j + 2 > len) return 0; pos[(*np)++] = (uint32_t)*j + 1; *j += 2; break;   // a one-word case literal (a 64-bit selector is refused by its type), its label
            case 'g': if (*j + 2 > len) return 0; pos[(*np)++] = (uint32_t)*j; *j += 2; break;
            case 'p': if (*j + 2 > len) return 0; pos[(*np)++] = (uint32_t)*j; pos[(*np)++] = (uint32_t)*j + 1; *j += 2; break;
            case 'D': case 'E': { const char *p = spv_param(c, in[(*j)++]); if (p && !spv_walk(p, in, len, j, pos, np, res, rtype)) return 0; break; }
            case 'X': case 'M': case 'C': { uint32_t m = in[(*j)++];
                for (int b = 0; b < 32; b++) if (m >> b & 1) { const char *p = spv_param(c, 1u << b); if (p && !spv_walk(p, in, len, j, pos, np, res, rtype)) return 0; }
                break; }
            default: return 0;
            }
        }
    }
    return 1;
}
int vka_spv_ids(const uint32_t *in, size_t len, uint32_t *pos, size_t *npos, size_t *res, size_t *rtype) {
    *npos = 0; *res = *rtype = 0;
    if (!len) return 0;
    const char *k = spv_layout(in[0] & 0xffff);
    size_t j = 1;
    if (k && spv_walk(k, in, len, &j, pos, npos, res, rtype) && j == len) return 1;
    *npos = 0; *res = *rtype = 0;
    for (size_t i = 1; i < len; i++) pos[(*npos)++] = (uint32_t)i;   // not read: any word may be an id
    return 0;
}

enum { A64_OP_CAPABILITY = 17, A64_OP_CONVERT_U_TO_PTR = 120, A64_CAP_INT64 = 11, A64_CAP_ATOMIC64 = 12, A64_CAP_IMAGE64 = 5016, A64_SC_PSB = 5349 };
enum { A64_T32 = 1, A64_T64, A64_TV2, A64_TPSB };   // kind[] of a type id: 32-bit integer, 64-bit integer, two-component vector of 32-bit integers, physical storage buffer pointer
uint32_t *vka_spv_lower_addr64(vka_addr64_res *lo, const uint32_t *spv, size_t nspv) {
    const uint32_t *w = spv; size_t nw = nspv;
    const char *why = NULL; char buf[96]; vec_t o = {0}; int has = 0;
    uint8_t *kind = NULL; uint32_t *type_of = NULL, *vec_of = NULL, *pos = NULL;   // vec_of[id]: the uvec2 a 64-bit bit-cast id takes (0: not one)
    lo->nwords = 0; lo->lowered = 0; lo->why[0] = 0;
    if (nw < 5 || w[0] != 0x07230203 || w[3] == 0 || w[3] > (1u << 24)) { why = "not SPIR-V"; goto done; }
    for (size_t i = 5; i < nw; ) {
        uint32_t len = w[i] >> 16, op = w[i] & 0xffff;
        if (!len || i + len > nw) { why = "a malformed instruction"; goto done; }
        if (op == A64_OP_CAPABILITY && len == 2) {
            if (w[i + 1] == A64_CAP_INT64) has = 1;
            if (w[i + 1] == A64_CAP_ATOMIC64 || w[i + 1] == A64_CAP_IMAGE64) { why = "the module declares 64-bit atomic or image capabilities"; goto done; }
        }
        if (op == OpFunction) break;   // the capabilities and types are all before the first function
        i += len;
    }
    if (!has) goto done;
    uint32_t bound = w[3];
    kind = calloc(bound, 1); type_of = calloc(bound, 4); vec_of = calloc(bound, 4); pos = malloc(65536 * 4);
    if (!kind || !type_of || !vec_of || !pos) { why = "out of memory"; goto done; }
    // Pass 1: the types that matter, and the type of each value
    for (size_t i = 5; i < nw; ) {
        const uint32_t *in = w + i; uint32_t len = in[0] >> 16, op = in[0] & 0xffff;
        if (!len || i + len > nw) { why = "a malformed instruction"; goto done; }
        if (op == OpTypeInt && len == 4 && in[1] < bound) kind[in[1]] = in[2] == 64 ? A64_T64 : in[2] == 32 ? A64_T32 : 0;
        if (op == OpTypeVector && len == 4 && in[1] < bound && in[2] < bound && kind[in[2]] == A64_T32 && in[3] == 2) kind[in[1]] = A64_TV2;
        if (op == OpTypePointer && len == 4 && in[1] < bound && in[2] == A64_SC_PSB) kind[in[1]] = A64_TPSB;
        size_t np, res, rt;
        if (vka_spv_ids(in, len, pos, &np, &res, &rt) && rt && res && in[res] < bound) type_of[in[res]] = in[rt];
        i += len;
    }
    // Pass 2: each 64-bit value must be an OpBitcast of a uvec2
    for (size_t i = 5; i < nw; ) {
        const uint32_t *in = w + i; uint32_t len = in[0] >> 16, op = in[0] & 0xffff;
        size_t np, res, rt; vka_spv_ids(in, len, pos, &np, &res, &rt);
        if (rt && in[rt] < bound && kind[in[rt]] == A64_T64) {
            if (op != OpBitcast || len != 4 || in[2] >= bound || in[3] >= bound || type_of[in[3]] >= bound || kind[type_of[in[3]]] != A64_TV2) {
                snprintf(buf, sizeof buf, "opcode %u produces a 64-bit integer value", op); why = buf; goto done;
            }
            vec_of[in[2]] = in[3];
        }
        i += len;
    }
    // Pass 3: the 64-bit type and those values may only be named or decorated, be the bit-cast's result type, or the operand of an OpConvertUToPtr to a physical
    // storage buffer pointer (which becomes an OpBitcast of the uvec2); the module written without the capability, the type, the bit-casts and their names
    if (!put_n(&o, w, 5)) { why = "out of memory"; goto done; }
    for (size_t i = 5; i < nw; ) {
        const uint32_t *in = w + i; uint32_t len = in[0] >> 16, op = in[0] & 0xffff;
        size_t np, res, rt; vka_spv_ids(in, len, pos, &np, &res, &rt);
        int drop = (op == A64_OP_CAPABILITY && len == 2 && in[1] == A64_CAP_INT64) || (op == OpTypeInt && len == 4 && in[1] < bound && kind[in[1]] == A64_T64) ||
                   (op == OpBitcast && len == 4 && in[2] < bound && vec_of[in[2]]);
        uint32_t cvt = 0;
        for (size_t k = 0; k < np; k++) {
            uint32_t p = pos[k], id = in[p];
            if (id >= bound) { why = "an id past the bound"; goto done; }
            if (kind[id] != A64_T64 && !vec_of[id]) continue;
            if (op == OpBitcast && p == 1 && drop) continue;
            if (op == A64_OP_CONVERT_U_TO_PTR && p == 3 && len == 4 && vec_of[id] && in[1] < bound && kind[in[1]] == A64_TPSB) { cvt = vec_of[id]; continue; }
            if ((op == OpName || op == OpDecorate || op == OpDecorateId || op == OpDecorateString) && p == 1) { drop = 1; continue; }
            snprintf(buf, sizeof buf, "opcode %u takes a 64-bit integer operand", op); why = buf; goto done;
        }
        if (cvt) { uint32_t x[4] = {4u << 16 | OpBitcast, in[1], in[2], cvt}; if (!put_n(&o, x, 4)) { why = "out of memory"; goto done; } lo->lowered++; }
        else if (!drop && !put_n(&o, in, len)) { why = "out of memory"; goto done; }
        i += len;
    }
    lo->nwords = o.n;
done:
    free(kind); free(type_of); free(vec_of); free(pos);
    if (why) { snprintf(lo->why, sizeof lo->why, "%s", why); free(o.w); lo->lowered = 0; lo->nwords = 0; return NULL; }
    return o.w;   // NULL when the module declares no Int64
}

enum { UBK_INT = 1, UBK_FLT, UBK_VEC, UBK_MAT, UBK_ARR, UBK_RARR, UBK_STR, UBK_PTR };
enum { UBOp_TypeMatrix = 24, UBOp_TypeArray = 28, UBOp_ConstantNull = 46, UBOp_Line = 8, UBOp_NoLine = 317 };
enum { UBDec_RowMajor = 4, UBDec_ColMajor = 5, UBDec_MatrixStride = 7 };

typedef struct { uint32_t st, mem, off, mstride; uint8_t has_off, row_maj; } ub_mdec;

typedef struct {
    uint32_t bound;
    const uint32_t *w;
    const uint8_t *kind, *has_cval;
    const uint32_t *ta, *tb, *cval, *arr_stride;
    const ub_mdec *md;
    int nmd;
} ub_tctx;

static const ub_mdec *ub_find_md(const ub_tctx *c, uint32_t st, uint32_t mem) {
    for (int i = 0; i < c->nmd; i++) if (c->md[i].st == st && c->md[i].mem == mem) return &c->md[i];
    return NULL;
}

static uint64_t ub_type_size(const ub_tctx *c, uint32_t id, uint32_t mstride, uint8_t row_maj, int depth) {
    if (!id || id >= c->bound || depth > 16) return 0;
    uint8_t k = c->kind[id];
    if (k == UBK_INT || k == UBK_FLT) { uint32_t bits = c->ta[id]; return (bits == 8 || bits == 16 || bits == 32 || bits == 64) ? bits / 8 : 0; }
    if (k == UBK_VEC) { uint64_t es = ub_type_size(c, c->ta[id], 0, 0, depth + 1); return es ? es * c->tb[id] : 0; }
    if (k == UBK_MAT) {
        if (row_maj || !mstride) return 0;
        uint64_t cs = ub_type_size(c, c->ta[id], 0, 0, depth + 1);
        uint32_t cols = c->tb[id];
        if (!cs || !cols) return 0;
        return (uint64_t)(cols - 1) * mstride + cs;
    }
    if (k == UBK_ARR) {
        uint32_t lid = c->tb[id], s = c->arr_stride[id];
        if (!s || lid >= c->bound || !c->has_cval[lid] || !c->cval[lid]) return 0;
        uint64_t es = ub_type_size(c, c->ta[id], mstride, row_maj, depth + 1);
        if (!es) return 0;
        return (uint64_t)(c->cval[lid] - 1) * s + es;
    }
    if (k == UBK_STR) {
        size_t si = c->ta[id];
        uint32_t len = c->w[si] >> 16, nm = len > 2 ? len - 2 : 0;
        if (!nm) return 0;
        uint64_t max_end = 0;
        for (uint32_t m = 0; m < nm; m++) {
            const ub_mdec *md = ub_find_md(c, id, m);
            if (!md || !md->has_off) return 0;
            uint64_t ms = ub_type_size(c, c->w[si + 2 + m], md->mstride, md->row_maj, depth + 1);
            if (!ms) return 0;
            uint64_t end = (uint64_t)md->off + ms;
            if (end > max_end) max_end = end;
        }
        return max_end;
    }
    return 0;
}

int vka_spv_const_stores(const uint32_t *w, size_t nw, uint32_t binding, uint32_t *val) {
    enum { OpC32 = 43, OpSt = 62, OpTypeI = 21, OpTypeF = 22, NAMES_END = 8 };
    if (!w || nw < 5 || w[0] != 0x07230203 || !w[3] || w[3] > 0x3fffff) return 0;
    uint32_t bound = w[3]; uint8_t *c = calloc(bound, 1); uint32_t *cv = calloc(bound, 4), *pos = malloc(nw * 4);   // c: 1 / 2 its binding / set match, 4 the buffer's variable, 8 a pointer into it, 16 a 32-bit constant, 32 a 32-bit type
    int ok = c && cv && pos, stores = 0; uint32_t v = 0;
    for (size_t i = 5; ok && i < nw;) {
        const uint32_t *in = w + i; uint32_t op = in[0] & 0xffff, len = in[0] >> 16;
        if (!len || len > nw - i) { ok = 0; break; }
        i += len;
        if (op == OpDecorate) {
            if (len >= 4 && in[1] < bound) { if (in[2] == DecBinding && in[3] == binding) c[in[1]] |= 1; else if (in[2] == DecDescriptorSet && !in[3]) c[in[1]] |= 2; }
            continue;
        }
        if (op < NAMES_END || op == OpMemberDecorate) continue;   // names, source lines
        if (op == 73 || op == 74 || op == 75) { ok = 0; break; }   // decoration groups: not followed
        if ((op == OpTypeI || op == OpTypeF) && len >= 3 && in[1] < bound) { if (in[2] == 32) c[in[1]] |= 32; continue; }
        if (op == OpC32 && len == 4 && in[1] < bound && in[2] < bound && (c[in[1]] & 32)) { c[in[2]] |= 16; cv[in[2]] = in[3]; continue; }
        if (op == OpVariable && len >= 4 && in[2] < bound) { if ((c[in[2]] & 3) == 3) c[in[2]] |= 4; if (len < 5) continue; }
        if (op == OpEntryPoint) continue;   // (its interface lists the variables from SPIR-V 1.4 on)
        if ((op == OpAccessChain || op == OpInBoundsAccessChain) && len >= 4 && in[2] < bound && in[3] < bound && (c[in[3]] & 12)) {
            c[in[2]] |= 8;
            for (uint32_t k = 4; k < len; k++) if (in[k] >= bound || (c[in[k]] & 12)) ok = 0;
            continue;
        }
        if (op == OpSt && len == 3 && in[1] < bound && in[2] < bound && (c[in[1]] & 8)) {   // (with a memory access operand, volatile say: anything else, below)
            if (!(c[in[2]] & 16) || (stores && cv[in[2]] != v)) { ok = 0; break; }
            v = cv[in[2]]; stores++; continue;
        }
        size_t np = 0, res = 0, rt = 0; vka_spv_ids(in, len, pos, &np, &res, &rt);
        for (size_t k = 0; k < np; k++) { uint32_t id = in[pos[k]]; if (id < bound && (c[id] & 12)) ok = 0; }
    }
    free(c); free(cv); free(pos);
    if (!ok || !stores) return 0;
    if (val) *val = v;
    return 1;
}
int vka_spv_ub_bounds(const uint32_t *w, size_t nw, uint32_t base_binding, vka_spv_ub_bound out[64]) {
    memset(out, 0, 64 * sizeof *out);
    if (!w || nw < 5 || w[0] != 0x07230203 || !w[3] || w[3] > 0x3fffff) return 0;
    uint32_t bound = w[3];
    size_t first_fn = nw; int n_md = 0, has_group = 0;
    for (size_t i = 5; i < nw;) {
        uint32_t op = w[i] & 0xffff, len = w[i] >> 16;
        if (!len || len > nw - i) return 0;
        if (op == OpFunction) { first_fn = i; break; }
        if (op == OpMemberDecorate) n_md++;
        else if (op == OpGroupDecorate || op == OpGroupMemberDecorate) has_group = 1;
        i += len;
    }
    if (first_fn == nw || has_group) return 0;

    uint8_t *kind = calloc(bound, 1), *has_cval = calloc(bound, 1), *ptr_bind = calloc(bound, 1), *ptr_rm = calloc(bound, 1);
    uint32_t *ta = calloc(bound, 4), *tb = calloc(bound, 4), *cval = calloc(bound, 4), *arr_stride = calloc(bound, 4);
    uint32_t *dset = calloc(bound, 4), *dbind = calloc(bound, 4), *ptr_ty = calloc(bound, 4), *ptr_ms = calloc(bound, 4);
    uint64_t *ptr_off = calloc(bound, 8);
    ub_mdec *md = n_md ? calloc((size_t)n_md, sizeof *md) : NULL;
    uint32_t pos_stk[64], *pos_heap = NULL; size_t pos_cap = 64;
    if (!kind || !has_cval || !ptr_bind || !ptr_rm || !ta || !tb || !cval || !arr_stride || !dset || !dbind || !ptr_ty || !ptr_ms || !ptr_off || (n_md && !md)) {
        free(kind); free(has_cval); free(ptr_bind); free(ptr_rm); free(ta); free(tb); free(cval); free(arr_stride);
        free(dset); free(dbind); free(ptr_ty); free(ptr_ms); free(ptr_off); free(md);
        return 0;
    }

    uint32_t var_ids[64] = {0}; uint8_t var_seen[64] = {0}, esc[64] = {0};
    uint64_t used_max[64] = {0};
    int cur_md = 0, found = 0;

    for (size_t i = 5; i < first_fn;) {
        const uint32_t *in = w + i; uint32_t op = in[0] & 0xffff, len = in[0] >> 16;
        if (op == OpDecorate && len >= 4 && in[1] < bound) {
            if (in[2] == DecDescriptorSet) dset[in[1]] = in[3] + 1;
            else if (in[2] == DecBinding) dbind[in[1]] = in[3] + 1;
            else if (in[2] == DecArrayStride) arr_stride[in[1]] = in[3];
        } else if (op == OpMemberDecorate && len >= 4 && in[1] < bound && md) {
            uint32_t st = in[1], mem = in[2], dec = in[3]; int idx = -1;
            for (int k = 0; k < cur_md; k++) if (md[k].st == st && md[k].mem == mem) { idx = k; break; }
            if (idx < 0 && cur_md < n_md) { idx = cur_md++; md[idx].st = st; md[idx].mem = mem; }
            if (idx >= 0) {
                if (dec == DecOffset && len >= 5) { md[idx].off = in[4]; md[idx].has_off = 1; }
                else if (dec == UBDec_RowMajor) md[idx].row_maj = 1;
                else if (dec == UBDec_MatrixStride && len >= 5) md[idx].mstride = in[4];
            }
        } else if (op == OpTypeInt && len >= 4 && in[1] < bound) {
            kind[in[1]] = UBK_INT; ta[in[1]] = in[2];
        } else if (op == OpTypeFloat && len >= 3 && in[1] < bound) {
            kind[in[1]] = UBK_FLT; ta[in[1]] = in[2];
        } else if (op == OpTypeVector && len >= 4 && in[1] < bound) {
            kind[in[1]] = UBK_VEC; ta[in[1]] = in[2]; tb[in[1]] = in[3];
        } else if (op == UBOp_TypeMatrix && len >= 4 && in[1] < bound) {
            kind[in[1]] = UBK_MAT; ta[in[1]] = in[2]; tb[in[1]] = in[3];
        } else if (op == UBOp_TypeArray && len >= 4 && in[1] < bound) {
            kind[in[1]] = UBK_ARR; ta[in[1]] = in[2]; tb[in[1]] = in[3];
        } else if (op == OpTypeRuntimeArray && len >= 3 && in[1] < bound) {
            kind[in[1]] = UBK_RARR;
        } else if (op == OpTypeStruct && len >= 2 && in[1] < bound) {
            kind[in[1]] = UBK_STR; ta[in[1]] = (uint32_t)i;
        } else if (op == OpTypePointer && len >= 4 && in[1] < bound) {
            kind[in[1]] = UBK_PTR; ta[in[1]] = in[2]; tb[in[1]] = in[3];
        } else if (op == OpConstant && len >= 4 && in[2] < bound && in[1] < bound && kind[in[1]] == UBK_INT && ta[in[1]] == 32) {
            has_cval[in[2]] = 1; cval[in[2]] = in[3];
        } else if (op == UBOp_ConstantNull && len >= 3 && in[2] < bound && in[1] < bound && kind[in[1]] == UBK_INT && ta[in[1]] == 32) {
            has_cval[in[2]] = 1; cval[in[2]] = 0;
        } else if (op == OpVariable && len >= 4 && in[2] < bound && in[3] == SCUniform && dset[in[2]] == 1 && dbind[in[2]] >= 1) {
            uint32_t b = dbind[in[2]] - 1;
            if (b >= base_binding && b - base_binding < 64) {
                uint32_t slot = b - base_binding;
                if (var_seen[slot]) esc[slot] = 1;   // more than one variable at this binding: leave unbounded
                else {
                    var_seen[slot] = 1; var_ids[slot] = in[2]; found++;
                    uint32_t pt = in[1] < bound && kind[in[1]] == UBK_PTR ? tb[in[1]] : 0;
                    ptr_bind[in[2]] = (uint8_t)(slot + 1); ptr_ty[in[2]] = pt;
                }
            }
        }
        i += len;
    }
    if (!found) goto out;

    ub_tctx ctx = {bound, w, kind, has_cval, ta, tb, cval, arr_stride, md, cur_md};
    for (int s = 0; s < 64; s++) if (var_seen[s]) {
        uint64_t sb = ptr_ty[var_ids[s]] ? ub_type_size(&ctx, ptr_ty[var_ids[s]], 0, 0, 0) : 0;
        if (sb > 0 && sb <= 0x10000000ull && !esc[s]) out[s].struct_bytes = (uint32_t)((sb + 15ull) & ~15ull);
        else esc[s] = 1;
    }

    for (size_t i = first_fn; i < nw;) {
        const uint32_t *in = w + i; uint32_t op = in[0] & 0xffff, len = in[0] >> 16;
        if (!len || len > nw - i) break;
        if (op == UBOp_Line || op == UBOp_NoLine) { i += len; continue; }
        uint32_t *pos = pos_stk;
        if (len > pos_cap) {
            uint32_t *np_h = realloc(pos_heap, (size_t)len * 4);
            if (!np_h) { for (int s = 0; s < 64; s++) esc[s] = 1; break; }
            pos_heap = np_h; pos_cap = len;
        }
        if (len > 64) pos = pos_heap;
        size_t np = 0, res = 0, rtype = 0;
        vka_spv_ids(in, len, pos, &np, &res, &rtype);

        if ((op == OpAccessChain || op == OpInBoundsAccessChain) && len >= 4 && in[3] < bound && ptr_bind[in[3]]) {
            uint8_t b1 = ptr_bind[in[3]], s = b1 - 1;
            for (size_t k = 0; k < np; k++) if (pos[k] != 3 && in[pos[k]] < bound && ptr_bind[in[pos[k]]]) esc[ptr_bind[in[pos[k]]] - 1] = 1;
            if (!esc[s]) {
                uint32_t cur_t = ptr_ty[in[3]], cur_ms = ptr_ms[in[3]]; uint64_t cur_o = ptr_off[in[3]]; uint8_t cur_rm = ptr_rm[in[3]];
                for (uint32_t k = 4; k < len; k++) {
                    uint32_t idx_id = in[k];
                    if (idx_id >= bound || !has_cval[idx_id]) { esc[s] = 1; break; }
                    uint32_t idx = cval[idx_id];
                    uint8_t tk = cur_t < bound ? kind[cur_t] : 0;
                    if (tk == UBK_STR) {
                        size_t si = ta[cur_t]; uint32_t nm = (w[si] >> 16) > 2 ? (w[si] >> 16) - 2 : 0;
                        const ub_mdec *m = idx < nm ? ub_find_md(&ctx, cur_t, idx) : NULL;
                        if (!m || !m->has_off) { esc[s] = 1; break; }
                        cur_o += m->off; cur_rm = m->row_maj; cur_ms = m->mstride; cur_t = w[si + 2 + idx];
                    } else if (tk == UBK_ARR) {
                        uint32_t lid = tb[cur_t], st = arr_stride[cur_t];
                        if (!st || lid >= bound || !has_cval[lid] || idx >= cval[lid]) { esc[s] = 1; break; }
                        cur_o += (uint64_t)idx * st; cur_t = ta[cur_t];
                    } else if (tk == UBK_VEC) {
                        uint64_t es = ub_type_size(&ctx, ta[cur_t], 0, 0, 0);
                        if (!es || idx >= tb[cur_t]) { esc[s] = 1; break; }
                        cur_o += (uint64_t)idx * es; cur_t = ta[cur_t]; cur_rm = 0; cur_ms = 0;
                    } else if (tk == UBK_MAT) {
                        if (cur_rm || !cur_ms || idx >= tb[cur_t]) { esc[s] = 1; break; }
                        cur_o += (uint64_t)idx * cur_ms; cur_t = ta[cur_t];
                    } else { esc[s] = 1; break; }
                }
                if (!esc[s] && res && in[res] < bound) {
                    ptr_bind[in[res]] = b1; ptr_ty[in[res]] = cur_t; ptr_off[in[res]] = cur_o; ptr_rm[in[res]] = cur_rm; ptr_ms[in[res]] = cur_ms;
                }
            }
        } else if (op == OpLoad && len >= 4 && in[3] < bound && ptr_bind[in[3]]) {
            uint8_t s = ptr_bind[in[3]] - 1;
            for (size_t k = 0; k < np; k++) if (pos[k] != 3 && in[pos[k]] < bound && ptr_bind[in[pos[k]]]) esc[ptr_bind[in[pos[k]]] - 1] = 1;
            if (!esc[s]) {
                uint64_t lsz = ub_type_size(&ctx, ptr_ty[in[3]], ptr_ms[in[3]], ptr_rm[in[3]], 0);
                if (!lsz) esc[s] = 1;
                else if (ptr_off[in[3]] + lsz > used_max[s]) used_max[s] = ptr_off[in[3]] + lsz;
            }
        } else {
            for (size_t k = 0; k < np; k++) if (in[pos[k]] < bound && ptr_bind[in[pos[k]]]) esc[ptr_bind[in[pos[k]]] - 1] = 1;
        }
        i += len;
    }

    for (int s = 0; s < 64; s++) if (var_seen[s] && out[s].struct_bytes) {
        if (!esc[s]) {
            uint64_t rb = used_max[s] ? ((used_max[s] + 15ull) & ~15ull) : 16ull;
            if (rb > out[s].struct_bytes) rb = out[s].struct_bytes;
            out[s].read_bytes = (uint32_t)rb;
        } else out[s].read_bytes = out[s].struct_bytes;
    }
out:
    free(pos_heap); free(kind); free(has_cval); free(ptr_bind); free(ptr_rm); free(ta); free(tb); free(cval); free(arr_stride);
    free(dset); free(dbind); free(ptr_ty); free(ptr_ms); free(ptr_off); free(md);
    return found;
}

// Runtime counterpart of vk_android_pvr.py pvr_lean (Switch-exact float helper collapse + optional gather bias removal):
// strips Metal-oriented FPRoundDirected, FPFlushSigned, FlushDenormal compares, and FPMinMax signed-zero selects,
// followed by copy propagation and pure DCE, shrinking shader bloat and register pressure on PowerVR D-Series.
typedef struct { uint32_t *p; uint32_t wc, blk; uint8_t drop, has_res; } pvl_ins_t;
typedef struct { uint32_t blk, idx, var; } pvl_wr_t;
typedef struct { uint32_t v, fabs_id, minn_id; uint8_t ok; } pvl_flush_t;
typedef struct {
    pvl_ins_t *ins; size_t ni;
    uint32_t bound, glsl_ext;
    uint32_t *def_idx, *ty_of, *root_of, *blk_of, *cval_u32;
    uint8_t *has_const, *var_sc, *is_var, *bias_dead;
    pvl_wr_t *wr; size_t nwr;
} pvl_ctx_t;

static inline uint32_t pvl_op(const pvl_ins_t *in) { return in->p[0] & 0xffffu; }
static uint32_t pvl_strip(const pvl_ctx_t *c, uint32_t v) {
    for (int d = 0; d < 32 && v < c->bound && c->def_idx[v]; d++) {
        const pvl_ins_t *in = &c->ins[c->def_idx[v] - 1];
        uint32_t op = pvl_op(in);
        if ((op == 124u /*OpBitcast*/ || op == 83u /*OpCopyObject*/) && in->wc >= 4) v = in->p[3];
        else break;
    }
    return v;
}
static int pvl_is_op(const pvl_ctx_t *c, uint32_t v, uint32_t op) {
    return v < c->bound && c->def_idx[v] && pvl_op(&c->ins[c->def_idx[v] - 1]) == op;
}
static const pvl_ins_t *pvl_def(const pvl_ctx_t *c, uint32_t v) {
    return (v < c->bound && c->def_idx[v]) ? &c->ins[c->def_idx[v] - 1] : NULL;
}
static int pvl_cval(const pvl_ctx_t *c, uint32_t v, uint32_t *out) {
    v = pvl_strip(c, v);
    if (v < c->bound && c->has_const[v]) { *out = c->cval_u32[v]; return 1; }
    return 0;
}
static uint32_t pvl_ty(const pvl_ctx_t *c, uint32_t v) {
    return v < c->bound ? c->ty_of[v] : 0;
}
static int pvl_same_val(const pvl_ctx_t *c, uint32_t u, uint32_t v) {
    uint32_t su = pvl_strip(c, u), sv = pvl_strip(c, v);
    if (su == sv) return 1;
    const pvl_ins_t *du = pvl_def(c, su), *dv = pvl_def(c, sv);
    if (!du || !dv || pvl_op(du) != 61u || pvl_op(dv) != 61u || du->wc != 4 || dv->wc != 4) return 0;
    uint32_t bu = su < c->bound ? c->blk_of[su] : 0, bv = sv < c->bound ? c->blk_of[sv] : 0;
    if (!bu || bu != bv) return 0;
    uint32_t p1 = du->p[3], p2 = dv->p[3];
    if (p1 != p2) {
        const pvl_ins_t *a1 = pvl_def(c, p1), *a2 = pvl_def(c, p2);
        if (!a1 || !a2 || a1->wc != a2->wc) return 0;
        uint32_t op1 = pvl_op(a1), op2 = pvl_op(a2);
        if ((op1 != 65u && op1 != 66u) || (op2 != 65u && op2 != 66u)) return 0;
        for (uint32_t k = 3; k < a1->wc; k++) if (a1->p[k] != a2->p[k]) return 0;
    }
    uint32_t var = (p1 < c->bound && c->root_of[p1]) ? c->root_of[p1] : p1;
    if (var >= c->bound || !c->is_var[var]) return 0;
    uint8_t sc = c->var_sc[var];
    if (sc == 2u /*Uniform*/ || sc == 9u /*PushConstant*/ || sc == 1u /*Input*/) return 1;
    if (sc != 7u /*Function*/ && sc != 6u /*Private*/) return 0;
    uint32_t i1 = c->def_idx[su] - 1, i2 = c->def_idx[sv] - 1;
    uint32_t lo = i1 < i2 ? i1 : i2, hi = i1 < i2 ? i2 : i1;
    for (size_t k = 0; k < c->nwr; k++) {
        if (c->wr[k].blk == bu && c->wr[k].idx > lo && c->wr[k].idx < hi && (!c->wr[k].var || c->wr[k].var == var)) return 0;
    }
    return 1;
}
static int pvl_has_marker(const pvl_ctx_t *c, uint32_t v, int depth) {
    v = pvl_strip(c, v);
    const pvl_ins_t *in = pvl_def(c, v);
    if (!in || depth > 6) return 0;
    uint32_t op = pvl_op(in), kv = 0;
    if (op == 176u /*OpULessThan*/ && in->wc >= 5 && pvl_cval(c, in->p[4], &kv) && kv == 0x7f7fffffu) return 1;
    if ((op == 166u || op == 167u || op == 197u || op == 199u) && in->wc >= 5) {
        return pvl_has_marker(c, in->p[3], depth + 1) || pvl_has_marker(c, in->p[4], depth + 1);
    }
    return 0;
}
static int pvl_rounded(const pvl_ctx_t *c, uint32_t v, int depth, uint32_t *r_out, int *marked_out) {
    v = pvl_strip(c, v);
    const pvl_ins_t *in = pvl_def(c, v);
    if (!in) return 0;
    uint32_t op = pvl_op(in), kv = 0;
    if ((op == 128u /*OpIAdd*/ || op == 130u /*OpISub*/) && in->wc >= 5 && pvl_cval(c, in->p[4], &kv) && kv == 1u) {
        *r_out = pvl_strip(c, in->p[3]); *marked_out = 0; return 1;
    }
    if (depth < 4 && op == 169u /*OpSelect*/ && in->wc == 6) {
        uint32_t sc = in->p[3], t = in->p[4], f = in->p[5];
        uint32_t sr[2] = {0, 0}; int sm[2] = {0, 0}, valid[2] = {0, 0};
        uint32_t ops[2] = {t, f};
        for (int k = 0; k < 2; k++) {
            uint32_t ck = 0;
            if (pvl_cval(c, ops[k], &ck) && ck == 0x80000000u) continue;
            valid[k] = 1;
            if (!pvl_rounded(c, ops[k], depth + 1, &sr[k], &sm[k])) { sr[k] = pvl_strip(c, ops[k]); sm[k] = 0; }
        }
        uint32_t r0 = 0;
        if (valid[0] && valid[1]) { if (sr[0] != sr[1]) return 0; r0 = sr[0]; }
        else if (valid[0]) r0 = sr[0];
        else if (valid[1]) r0 = sr[1];
        else return 0;
        *r_out = r0;
        *marked_out = pvl_has_marker(c, sc, 0) || sm[0] || sm[1];
        return 1;
    }
    return 0;
}
static int pvl_lean_pure(uint32_t op) {
    if (op >= 164u && op <= 200u) return 1;
    switch (op) {
    case 80u: case 81u: case 83u: case 111u: case 112u:
    case 124u: case 126u: case 127u: case 128u: case 129u:
    case 130u: case 131u: case 132u: case 133u: case 136u:
    case 169u: return 1;
    default: return 0;
    }
}
static int pvl_droppable(const pvl_ctx_t *c, const pvl_ins_t *in) {
    if (!in->has_res || in->wc <= 3) return 0;
    uint32_t res = in->p[2], op = pvl_op(in);
    if (res >= c->bound || !c->ty_of[res]) return 0;
    if (pvl_lean_pure(op)) return 1;
    if (op == 12u /*OpExtInst*/ && c->glsl_ext && in->p[3] == c->glsl_ext) return 1;
    if (c->bias_dead[res]) return 1;
    return 0;
}

// PowerVR DXT-48 UBO scalar -> vec4 load coalescing (runtime counterpart of vk_android_pvr.py pvr_ubo_vec4
// plus constant-row scalar load coalescing). Coalesces 2+ scalar loads from the same {vec4 [N]} Uniform row
// within a basic block into one vec4 OpLoad + OpCompositeExtract per scalar load.
enum {
    UV4_OpTypeInt = 21, UV4_OpTypeVector = 23, UV4_OpTypeArray = 28, UV4_OpTypeStruct = 30, UV4_OpTypePointer = 32,
    UV4_OpConstant = 43, UV4_OpConstantNull = 46, UV4_OpFunction = 54, UV4_OpVariable = 59, UV4_OpLoad = 61,
    UV4_OpAccessChain = 65, UV4_OpInBoundsAccessChain = 66, UV4_OpDecorate = 71, UV4_OpCompositeExtract = 81,
    UV4_OpCopyObject = 83, UV4_OpBitcast = 124, UV4_OpIAdd = 128, UV4_OpISub = 130, UV4_OpIMul = 132,
    UV4_OpShiftRightLogical = 194, UV4_OpShiftRightArithmetic = 195, UV4_OpShiftLeftLogical = 196,
    UV4_OpBitwiseOr = 197, UV4_OpBitwiseAnd = 199, UV4_OpLabel = 248,
    UV4_SCUniform = 2, UV4_DecBufferBlock = 3
};

static uint32_t uv4_strip(const uint32_t *w, const uint32_t *def_off, uint32_t bound, uint32_t v) {
    for (int step = 0; step < 32 && v < bound && def_off[v]; step++) {
        uint32_t off = def_off[v], op = w[off] & 0xffffu, len = w[off] >> 16;
        if ((op == UV4_OpBitcast || op == UV4_OpCopyObject) && len >= 4) v = w[off + 3];
        else break;
    }
    return v;
}

static int uv4_tz(const uint32_t *w, const uint32_t *def_off, const uint8_t *has_c, const uint32_t *cval,
                  int8_t *tz_memo, uint32_t bound, uint32_t v, int d) {
    if (v >= bound) return 0;
    if (has_c[v]) { uint32_t k = cval[v]; return k == 0 ? 32 : __builtin_ctz(k); }
    if (tz_memo[v] >= 0) return tz_memo[v];
    if (d >= 64 || !def_off[v]) return 0;
    uint32_t off = def_off[v], op = w[off] & 0xffffu, len = w[off] >> 16;
    if (len < 4) return 0;
    uint32_t a = w[off + 3], b = len >= 5 ? w[off + 4] : 0;
    int r = 0;
    if (op == UV4_OpBitcast || op == UV4_OpCopyObject) r = uv4_tz(w, def_off, has_c, cval, tz_memo, bound, a, d + 1);
    else if (op == UV4_OpIMul && len >= 5) r = uv4_tz(w, def_off, has_c, cval, tz_memo, bound, a, d + 1) + uv4_tz(w, def_off, has_c, cval, tz_memo, bound, b, d + 1);
    else if (op == UV4_OpShiftLeftLogical && len >= 5 && b < bound && has_c[b] && cval[b] < 32u) r = uv4_tz(w, def_off, has_c, cval, tz_memo, bound, a, d + 1) + (int)cval[b];
    else if ((op == UV4_OpShiftRightLogical || op == UV4_OpShiftRightArithmetic) && len >= 5 && b < bound && has_c[b] && cval[b] < 32u) {
        int t = uv4_tz(w, def_off, has_c, cval, tz_memo, bound, a, d + 1) - (int)cval[b];
        r = t > 0 ? t : 0;
    } else if ((op == UV4_OpIAdd || op == UV4_OpISub || op == UV4_OpBitwiseOr) && len >= 5) {
        int ta = uv4_tz(w, def_off, has_c, cval, tz_memo, bound, a, d + 1), tb = uv4_tz(w, def_off, has_c, cval, tz_memo, bound, b, d + 1);
        r = ta < tb ? ta : tb;
    } else if (op == UV4_OpBitwiseAnd && len >= 5) {
        int ta = uv4_tz(w, def_off, has_c, cval, tz_memo, bound, a, d + 1), tb = uv4_tz(w, def_off, has_c, cval, tz_memo, bound, b, d + 1);
        r = ta > tb ? ta : tb;
    }
    if (r > 32) r = 32;
    if (r < 0) r = 0;
    tz_memo[v] = (int8_t)r;
    return r;
}

static void uv4_split(const uint32_t *w, const uint32_t *def_off, const uint8_t *has_c, const uint32_t *cval,
                      int8_t *tz_memo, uint32_t bound, uint32_t v, int d, uint32_t *out_base, int8_t *out_shr, uint32_t *out_c) {
    v = uv4_strip(w, def_off, bound, v);
    uint32_t c = 0;
    for (int step = 0; step < 128 && v < bound && def_off[v]; step++) {
        uint32_t off = def_off[v], op = w[off] & 0xffffu, len = w[off] >> 16;
        if (op != UV4_OpIAdd || len < 5) break;
        uint32_t a = w[off + 3], b = w[off + 4];
        if (b < bound && has_c[b] && cval[b] < (1u << 16)) { c += cval[b]; v = uv4_strip(w, def_off, bound, a); }
        else if (a < bound && has_c[a] && cval[a] < (1u << 16)) { c += cval[a]; v = uv4_strip(w, def_off, bound, b); }
        else break;
    }
    if (d < 4 && v < bound && def_off[v]) {
        uint32_t off = def_off[v], op = w[off] & 0xffffu, len = w[off] >> 16;
        if (op == UV4_OpShiftRightLogical && len >= 5 && w[off + 4] < bound && has_c[w[off + 4]] && cval[w[off + 4]] > 0 && cval[w[off + 4]] < 31u) {
            uint32_t k = cval[w[off + 4]], bb = 0, cb = 0; int8_t bs = -1;
            uv4_split(w, def_off, has_c, cval, tz_memo, bound, w[off + 3], d + 1, &bb, &bs, &cb);
            int btz = bs >= 0 ? (uv4_tz(w, def_off, has_c, cval, tz_memo, bound, bb, 0) - bs) : uv4_tz(w, def_off, has_c, cval, tz_memo, bound, bb, 0);
            if (bs < 0 && (cb % (1u << k)) == 0 && btz >= (int)k) {
                *out_base = bb; *out_shr = (int8_t)k; *out_c = c + (cb >> k);
                return;
            }
        }
    }
    *out_base = v; *out_shr = -1; *out_c = c;
}

typedef struct {
    size_t ins_off;
    uint32_t block_id, var, i0_val, i0_id, res_type, res_id, row_id, base_id, key_hi, comp, vec_id;
    uint8_t is_const;
    int8_t shr_k;
} uv4_cand_t;

typedef struct {
    size_t first_off;
    uint32_t ptr_vec4, row_t, ac_id, vec_id, var, i0_id, row_id;
} uv4_grp_t;

static int uv4_cmp_group(const void *pa, const void *pb) {
    const uv4_cand_t *a = pa, *b = pb;
    if (a->block_id != b->block_id) return (a->block_id > b->block_id) - (a->block_id < b->block_id);
    if (a->var != b->var) return (a->var > b->var) - (a->var < b->var);
    if (a->i0_val != b->i0_val) return (a->i0_val > b->i0_val) - (a->i0_val < b->i0_val);
    if (a->is_const != b->is_const) return (a->is_const > b->is_const) - (a->is_const < b->is_const);
    if (a->shr_k != b->shr_k) return (a->shr_k > b->shr_k) - (a->shr_k < b->shr_k);
    if (a->base_id != b->base_id) return (a->base_id > b->base_id) - (a->base_id < b->base_id);
    if (a->key_hi != b->key_hi) return (a->key_hi > b->key_hi) - (a->key_hi < b->key_hi);
    return (a->ins_off > b->ins_off) - (a->ins_off < b->ins_off);
}

static int uv4_cmp_off(const void *pa, const void *pb) {
    const uv4_cand_t *a = pa, *b = pb;
    return (a->ins_off > b->ins_off) - (a->ins_off < b->ins_off);
}

static int uv4_cmp_grp_off(const void *pa, const void *pb) {
    const uv4_grp_t *a = pa, *b = pb;
    return (a->first_off > b->first_off) - (a->first_off < b->first_off);
}

uint32_t *vka_spv_pvr_ubo_vec4(const uint32_t *w, size_t nw, size_t *out_nw, int *out_rewrites) {
    if (out_nw) *out_nw = 0;
    if (out_rewrites) *out_rewrites = 0;
    if (!w || nw < 5 || w[0] != 0x07230203u || w[3] == 0 || w[3] > (1u << 24)) return NULL;
    uint32_t bound = w[3];
    size_t first_fn = nw;
    for (size_t i = 5; i < nw;) {
        uint32_t op = w[i] & 0xffffu, len = w[i] >> 16;
        if (!len || len > nw - i) return NULL;
        if (op == UV4_OpFunction && first_fn == nw) first_fn = i;
        i += len;
    }
    if (first_fn == nw) return NULL;

    uint8_t *is_i32 = calloc(bound, 1);
    uint8_t *is_bufblk = calloc(bound, 1);
    uint8_t *ptr_sc_u = calloc(bound, 1);
    uint8_t *has_c = calloc(bound, 1);
    uint32_t *vec4_elem = calloc(bound, 4);
    uint32_t *arr_elem = calloc(bound, 4);
    uint32_t *st_m0 = calloc(bound, 4);
    uint32_t *ptr_pt = calloc(bound, 4);
    uint32_t *ptr_to_row = calloc(bound, 4);
    uint32_t *need_ptr = calloc(bound, 4);
    uint32_t *cval = calloc(bound, 4);
    uint32_t *var_row = calloc(bound, 4);
    uint32_t *def_off = calloc(bound, 4);
    int8_t *tz_memo = malloc(bound);
    uv4_cand_t *cands = NULL; size_t ncands = 0, cand_cap = 0;
    uv4_grp_t *grps = NULL; size_t ngrps = 0, grp_cap = 0;
    uint32_t *ret = NULL;

    if (!is_i32 || !is_bufblk || !ptr_sc_u || !has_c || !vec4_elem || !arr_elem || !st_m0 || !ptr_pt ||
        !ptr_to_row || !need_ptr || !cval || !var_row || !def_off || !tz_memo) goto clean;
    memset(tz_memo, -1, bound);

    for (size_t i = 5; i < first_fn;) {
        uint32_t op = w[i] & 0xffffu, len = w[i] >> 16;
        if (op == UV4_OpDecorate && len >= 3 && w[i + 2] == UV4_DecBufferBlock && w[i + 1] < bound) is_bufblk[w[i + 1]] = 1;
        else if (op == UV4_OpTypeInt && len >= 4 && w[i + 2] == 32u && w[i + 1] < bound) is_i32[w[i + 1]] = 1;
        else if (op == UV4_OpTypeVector && len >= 4 && w[i + 3] == 4u && w[i + 1] < bound) vec4_elem[w[i + 1]] = w[i + 2];
        else if (op == UV4_OpTypeArray && len >= 4 && w[i + 1] < bound) arr_elem[w[i + 1]] = w[i + 2];
        else if (op == UV4_OpTypeStruct && len == 3 && w[i + 1] < bound) st_m0[w[i + 1]] = w[i + 2];
        else if (op == UV4_OpTypePointer && len >= 4 && w[i + 2] == UV4_SCUniform && w[i + 1] < bound) {
            ptr_sc_u[w[i + 1]] = 1; ptr_pt[w[i + 1]] = w[i + 3];
            if (w[i + 3] < bound && !ptr_to_row[w[i + 3]]) ptr_to_row[w[i + 3]] = w[i + 1];
        } else if (op == UV4_OpConstant && len == 4 && w[i + 1] < bound && is_i32[w[i + 1]] && w[i + 2] < bound) {
            has_c[w[i + 2]] = 1; cval[w[i + 2]] = w[i + 3];
        } else if (op == UV4_OpConstantNull && len == 3 && w[i + 1] < bound && is_i32[w[i + 1]] && w[i + 2] < bound) {
            has_c[w[i + 2]] = 1; cval[w[i + 2]] = 0;
        } else if (op == UV4_OpVariable && len >= 4 && w[i + 3] == UV4_SCUniform && w[i + 1] < bound && w[i + 2] < bound && ptr_sc_u[w[i + 1]]) {
            uint32_t st = ptr_pt[w[i + 1]];
            if (st < bound && !is_bufblk[st] && st_m0[st] < bound) {
                uint32_t arr = st_m0[st], row = arr_elem[arr];
                if (row && row < bound && vec4_elem[row]) var_row[w[i + 2]] = row;
            }
        }
        i += len;
    }

    int any_ubo = 0;
    for (uint32_t v = 1; v < bound; v++) if (var_row[v]) { any_ubo = 1; break; }
    if (!any_ubo) goto clean;

    uint32_t cur_block = 0;
    for (size_t i = first_fn; i < nw;) {
        uint32_t op = w[i] & 0xffffu, len = w[i] >> 16;
        if (op == UV4_OpLabel && len >= 2) { cur_block = w[i + 1]; i += len; continue; }
        switch (op) {
        case UV4_OpLoad: case UV4_OpAccessChain: case UV4_OpInBoundsAccessChain: case UV4_OpCopyObject: case UV4_OpBitcast:
        case UV4_OpIAdd: case UV4_OpISub: case UV4_OpIMul: case UV4_OpShiftRightLogical: case UV4_OpShiftRightArithmetic:
        case UV4_OpShiftLeftLogical: case UV4_OpBitwiseOr: case UV4_OpBitwiseAnd:
            if (len >= 3 && w[i + 2] < bound) def_off[w[i + 2]] = (uint32_t)i;
            break;
        default: break;
        }
        if (op == UV4_OpLoad && len == 4 && cur_block && w[i + 3] < bound && def_off[w[i + 3]]) {
            uint32_t ac_off = def_off[w[i + 3]], ac_op = w[ac_off] & 0xffffu, ac_len = w[ac_off] >> 16;
            if ((ac_op == UV4_OpAccessChain || ac_op == UV4_OpInBoundsAccessChain) && ac_len == 7) {
                uint32_t var = w[ac_off + 3], i0_id = w[ac_off + 4], row_id = w[ac_off + 5], col_id = w[ac_off + 6];
                uint32_t row_t = var < bound ? var_row[var] : 0;
                if (row_t && w[i + 1] == vec4_elem[row_t] && i0_id < bound && has_c[i0_id]) {
                    uint32_t rr = uv4_strip(w, def_off, bound, row_id), cr = uv4_strip(w, def_off, bound, col_id);
                    int matched = 0; uv4_cand_t c = {0};
                    c.ins_off = i; c.block_id = cur_block; c.var = var; c.i0_val = cval[i0_id]; c.i0_id = i0_id;
                    c.res_type = w[i + 1]; c.res_id = w[i + 2]; c.vec_id = 0;
                    if (rr < bound && has_c[rr] && cr < bound && has_c[cr] && cval[cr] < 4u) {
                        c.is_const = 1; c.shr_k = -1; c.row_id = rr; c.key_hi = cval[rr]; c.comp = cval[cr];
                        matched = 1;
                    } else if (rr < bound && def_off[rr] && cr < bound && def_off[cr]) {
                        uint32_t lo_off = def_off[cr], hi_off = def_off[rr];
                        uint32_t lo_op = w[lo_off] & 0xffffu, hi_op = w[hi_off] & 0xffffu;
                        if (lo_op == UV4_OpBitwiseAnd && (w[lo_off] >> 16) >= 5 &&
                            (hi_op == UV4_OpShiftRightLogical || hi_op == UV4_OpShiftRightArithmetic) && (w[hi_off] >> 16) >= 5 &&
                            w[hi_off + 4] < bound && has_c[w[hi_off + 4]] && cval[w[hi_off + 4]] == 2u) {
                            uint32_t wl_lo = 0;
                            if (w[lo_off + 4] < bound && has_c[w[lo_off + 4]] && cval[w[lo_off + 4]] == 3u) wl_lo = uv4_strip(w, def_off, bound, w[lo_off + 3]);
                            else if (w[lo_off + 3] < bound && has_c[w[lo_off + 3]] && cval[w[lo_off + 3]] == 3u) wl_lo = uv4_strip(w, def_off, bound, w[lo_off + 4]);
                            if (wl_lo && wl_lo == uv4_strip(w, def_off, bound, w[hi_off + 3])) {
                                uint32_t base = 0, coff = 0; int8_t shr_k = -1;
                                uv4_split(w, def_off, has_c, cval, tz_memo, bound, wl_lo, 0, &base, &shr_k, &coff);
                                int btz = shr_k >= 0 ? (uv4_tz(w, def_off, has_c, cval, tz_memo, bound, base, 0) - shr_k)
                                                     : uv4_tz(w, def_off, has_c, cval, tz_memo, bound, base, 0);
                                if (btz >= 2) {
                                    c.is_const = 0; c.shr_k = shr_k; c.base_id = base; c.key_hi = coff >> 2; c.comp = coff & 3u; c.row_id = row_id;
                                    matched = 1;
                                }
                            }
                        }
                    }
                    if (matched) {
                        if (ncands == cand_cap) {
                            size_t nc = cand_cap ? cand_cap * 2 : 64;
                            uv4_cand_t *tmp = realloc(cands, nc * sizeof *cands);
                            if (!tmp) goto clean;
                            cands = tmp; cand_cap = nc;
                        }
                        cands[ncands++] = c;
                    }
                }
            }
        }
        i += len;
    }

    if (ncands < 2) goto clean;
    qsort(cands, ncands, sizeof *cands, uv4_cmp_group);

    uint32_t next_id = bound;
    size_t n_kept = 0;
    for (size_t s = 0; s < ncands;) {
        size_t e = s + 1;
        while (e < ncands && cands[e].block_id == cands[s].block_id && cands[e].var == cands[s].var &&
               cands[e].i0_val == cands[s].i0_val && cands[e].is_const == cands[s].is_const &&
               cands[e].shr_k == cands[s].shr_k && cands[e].base_id == cands[s].base_id &&
               cands[e].key_hi == cands[s].key_hi) e++;
        if (e - s >= 2) {
            uint32_t row_t = var_row[cands[s].var];
            if (!ptr_to_row[row_t]) { need_ptr[row_t] = next_id; ptr_to_row[row_t] = next_id++; }
            if (ngrps == grp_cap) {
                size_t nc = grp_cap ? grp_cap * 2 : 32;
                uv4_grp_t *tmp = realloc(grps, nc * sizeof *grps);
                if (!tmp) goto clean;
                grps = tmp; grp_cap = nc;
            }
            uint32_t ac_id = next_id++, vec_id = next_id++;
            grps[ngrps++] = (uv4_grp_t){
                cands[s].ins_off, ptr_to_row[row_t], row_t, ac_id, vec_id,
                cands[s].var, cands[s].i0_id, cands[s].row_id
            };
            for (size_t k = s; k < e; k++) cands[k].vec_id = vec_id;
            n_kept += e - s;
        }
        s = e;
    }
    if (!ngrps) goto clean;

    size_t widx = 0;
    for (size_t k = 0; k < ncands; k++) if (cands[k].vec_id) cands[widx++] = cands[k];
    qsort(cands, n_kept, sizeof *cands, uv4_cmp_off);
    qsort(grps, ngrps, sizeof *grps, uv4_cmp_grp_off);

    vec_t o = {0};
    if (!put_n(&o, w, 5)) { free(o.w); goto clean; }
    size_t gc = 0, cc = 0;
    for (size_t i = 5; i < nw;) {
        uint32_t op = w[i] & 0xffffu, len = w[i] >> 16;
        while (gc < ngrps && grps[gc].first_off == i) {
            const uv4_grp_t *g = &grps[gc++];
            uint32_t ac[6] = {6u << 16 | UV4_OpAccessChain, g->ptr_vec4, g->ac_id, g->var, g->i0_id, g->row_id};
            uint32_t ld[4] = {4u << 16 | UV4_OpLoad, g->row_t, g->vec_id, g->ac_id};
            if (!put_n(&o, ac, 6) || !put_n(&o, ld, 4)) { free(o.w); goto clean; }
        }
        if (cc < n_kept && cands[cc].ins_off == i) {
            const uv4_cand_t *c = &cands[cc++];
            uint32_t ex[5] = {5u << 16 | UV4_OpCompositeExtract, c->res_type, c->res_id, c->vec_id, c->comp};
            if (!put_n(&o, ex, 5)) { free(o.w); goto clean; }
            i += len;
            continue;
        }
        if (!put_n(&o, w + i, len)) { free(o.w); goto clean; }
        if (op == UV4_OpTypeVector && len >= 4 && w[i + 1] < bound && need_ptr[w[i + 1]]) {
            uint32_t tp[4] = {4u << 16 | UV4_OpTypePointer, need_ptr[w[i + 1]], UV4_SCUniform, w[i + 1]};
            if (!put_n(&o, tp, 4)) { free(o.w); goto clean; }
        }
        i += len;
    }
    o.w[3] = next_id;
    ret = o.w;
    if (out_nw) *out_nw = o.n;
    if (out_rewrites) *out_rewrites = (int)n_kept;
clean:
    free(is_i32); free(is_bufblk); free(ptr_sc_u); free(has_c); free(vec4_elem); free(arr_elem);
    free(st_m0); free(ptr_pt); free(ptr_to_row); free(need_ptr); free(cval); free(var_row);
    free(def_off); free(tz_memo); free(cands); free(grps);
    return ret;
}
uint32_t *vka_spv_pvr_lean(const uint32_t *w, size_t nw, unsigned rules, size_t *out_nw, int *out_rewrites) {
    if (out_nw) *out_nw = 0;
    if (out_rewrites) *out_rewrites = 0;
    if (!rules || !w || nw < 5 || w[0] != 0x07230203u) return NULL;
    uint32_t bound = w[3];
    if (!bound || bound > (1u << 22)) return NULL;
    size_t ni = 0, fn_start_ins = 0;
    for (size_t i = 5; i < nw;) {
        uint32_t wc = w[i] >> 16;
        if (!wc || wc > nw - i) return NULL;
        if (!fn_start_ins && (w[i] & 0xffffu) == OpFunction) fn_start_ins = ni;
        ni++; i += wc;
    }
    if (!ni || !fn_start_ins) return NULL;
    uint32_t *buf = malloc(nw * sizeof *buf);
    pvl_ins_t *ins = calloc(ni, sizeof *ins);
    pvl_ctx_t c = { .ins = ins, .ni = ni, .bound = bound };
    c.def_idx = calloc(bound, 4); c.ty_of = calloc(bound, 4); c.root_of = calloc(bound, 4);
    c.blk_of = calloc(bound, 4); c.cval_u32 = calloc(bound, 4);
    c.has_const = calloc(bound, 1); c.var_sc = calloc(bound, 1); c.is_var = calloc(bound, 1); c.bias_dead = calloc(bound, 1);
    pvl_flush_t *flush = calloc(bound, sizeof *flush);
    uint8_t *is_f32_ty = calloc(bound, 1);
    uint32_t *remap = calloc(bound, 4), *used = calloc(bound, 4), *pos = malloc(65536 * sizeof *pos);
    pvl_wr_t *wr = NULL; size_t nwr = 0, wrcap = 0;
    vec_t out = {0}; int rew = 0; uint32_t neg_minn_id = 0, neg_minn_ty = 0; int need_neg_const = 0;
    if (!buf || !ins || !c.def_idx || !c.ty_of || !c.root_of || !c.blk_of || !c.cval_u32 || !c.has_const ||
        !c.var_sc || !c.is_var || !c.bias_dead || !flush || !is_f32_ty || !remap || !used || !pos) goto fail;
    memcpy(buf, w, nw * sizeof *buf);
    uint32_t cur_blk = 0; int in_fn = 0;
    for (size_t i = 5, k = 0; i < nw; k++) {
        uint32_t wc = buf[i] >> 16, op = buf[i] & 0xffffu;
        uint32_t *p = buf + i;
        ins[k].p = p; ins[k].wc = wc; ins[k].blk = cur_blk;
        size_t np_ = 0, rpos = 0, rtpos = 0;
        vka_spv_ids(p, wc, pos, &np_, &rpos, &rtpos);
        ins[k].has_res = (rpos == 2u && rtpos == 1u);
        if (op == 11u /*OpExtInstImport*/ && wc >= 6 && !memcmp(p + 2, "GLSL.std.450", 13)) c.glsl_ext = p[1];
        else if (op == 22u /*OpTypeFloat*/ && wc == 3 && p[1] < bound && p[2] == 32u) is_f32_ty[p[1]] = 1;
        else if (op == 43u /*OpConstant*/ && wc == 4 && p[2] < bound) {
            c.ty_of[p[2]] = p[1]; c.has_const[p[2]] = 1; c.cval_u32[p[2]] = p[3];
            if (p[1] < bound && is_f32_ty[p[1]] && p[3] == 0x80800000u && !neg_minn_id) neg_minn_id = p[2];
        } else if (op == 59u /*OpVariable*/ && wc >= 4 && p[2] < bound) {
            c.is_var[p[2]] = 1; c.var_sc[p[2]] = (uint8_t)p[3]; c.ty_of[p[2]] = p[1];
        } else if (op == 54u /*OpFunction*/) { in_fn = 1; cur_blk = 0; }
        else if (op == 56u /*OpFunctionEnd*/) { in_fn = 0; cur_blk = 0; }
        else if (op == 248u /*OpLabel*/ && wc >= 2) { cur_blk = p[1]; ins[k].blk = cur_blk; }
        else if (in_fn && ins[k].has_res && p[2] < bound) {
            c.ty_of[p[2]] = p[1]; c.blk_of[p[2]] = cur_blk;
        }
        if ((op == 65u || op == 66u || op == 83u) && wc > 3 && p[2] < bound && p[3] < bound) {
            c.root_of[p[2]] = c.root_of[p[3]] ? c.root_of[p[3]] : p[3];
        }
        if (in_fn && cur_blk) {
            uint32_t wr_var = UINT32_MAX;
            if (op == 62u /*OpStore*/ && wc >= 3) wr_var = (p[1] < bound && c.root_of[p[1]]) ? c.root_of[p[1]] : p[1];
            else if (op == 57u /*OpFunctionCall*/ || (op >= 227u && op <= 242u) || op == 99u || op == 224u || op == 225u) wr_var = 0;
            if (wr_var != UINT32_MAX) {
                if (nwr == wrcap) {
                    size_t nc = wrcap ? wrcap * 2 : 32;
                    pvl_wr_t *nw_ = realloc(wr, nc * sizeof *nw_);
                    if (!nw_) goto fail;
                    wr = nw_; wrcap = nc;
                }
                wr[nwr++] = (pvl_wr_t){ cur_blk, (uint32_t)k, wr_var };
            }
        }
        if (wc > 3 && (pvl_lean_pure(op) || op == 12u || op == 61u || op == 65u || op == 66u || op == 100u || op == 103u) && p[2] < bound) {
            c.def_idx[p[2]] = (uint32_t)(k + 1);
        }
        i += wc;
    }
    c.wr = wr; c.nwr = nwr;

    // Pass 1: nogatherbias, flush collection, round / flush / minmax select elimination
    for (size_t k = 0; k < ni; k++) {
        uint32_t *x = ins[k].p, op = pvl_op(&ins[k]);
        if ((rules & VKA_PVR_LEAN_NOGATHERBIAS) && op == 129u /*OpFAdd*/ && ins[k].wc == 5) {
            uint32_t coord = 0; uint32_t ids[3] = {0, 0, 0}; int nids = 0;
            for (int side = 0; side < 2; side++) {
                uint32_t a = x[3 + side], b = x[4 - side], sa = pvl_strip(&c, a);
                const pvl_ins_t *da = pvl_def(&c, sa), *db, *df, *de, *dt;
                uint32_t kv = 0;
                if (!da || pvl_op(da) != 136u /*OpFDiv*/ || da->wc != 5 || !pvl_cval(&c, da->p[3], &kv) || kv != 0x3f800000u) continue;
                db = pvl_def(&c, pvl_strip(&c, da->p[4]));
                if (!db || pvl_op(db) != 133u /*OpFMul*/ || db->wc != 5) continue;
                uint32_t m0 = pvl_strip(&c, db->p[3]), m1 = pvl_strip(&c, db->p[4]), flt = 0;
                if (pvl_cval(&c, m1, &kv) && kv == 0x44000000u) flt = m0;
                else if (pvl_cval(&c, m0, &kv) && kv == 0x44000000u) flt = m1;
                else continue;
                df = pvl_def(&c, flt);
                if (!df || (pvl_op(df) != 111u && pvl_op(df) != 112u) || df->wc < 4) continue;
                de = pvl_def(&c, pvl_strip(&c, df->p[3]));
                if (!de || pvl_op(de) != 81u /*OpCompositeExtract*/ || de->wc < 5) continue;
                uint32_t txq = pvl_strip(&c, de->p[3]);
                dt = pvl_def(&c, txq);
                if (!dt || pvl_op(dt) != 103u /*OpImageQuerySizeLod*/ || dt->wc != 5 || !pvl_cval(&c, dt->p[4], &kv) || kv != 0u) continue;
                if (pvl_ty(&c, b) != x[1]) continue;
                uint32_t img = pvl_strip(&c, dt->p[3]);
                ids[nids++] = txq;
                if (pvl_is_op(&c, img, 100u /*OpImage*/)) {
                    ids[nids++] = img;
                    uint32_t ld = pvl_strip(&c, pvl_def(&c, img)->p[3]);
                    if (pvl_is_op(&c, ld, 61u /*OpLoad*/)) ids[nids++] = ld;
                } else if (pvl_is_op(&c, img, 61u /*OpLoad*/)) ids[nids++] = img;
                coord = b; break;
            }
            if (coord) {
                for (int q = 0; q < nids; q++) if (ids[q] < bound) c.bias_dead[ids[q]] = 1;
                x[0] = (4u << 16) | 83u; x[3] = coord; ins[k].wc = 4; rew++;
                continue;
            }
        }
        if (op != 169u /*OpSelect*/ || ins[k].wc != 6) continue;
        uint32_t sel_c = x[3], sel_t = x[4], sel_f = x[5];
        uint32_t sc = pvl_strip(&c, sel_c), st = pvl_strip(&c, sel_t), sf = pvl_strip(&c, sel_f);
        if (rules & (VKA_PVR_LEAN_FTZCMP | VKA_PVR_LEAN_FTZVAR)) {
            const pvl_ins_t *dc = pvl_def(&c, sc); uint32_t kv = 0;
            if (dc && pvl_op(dc) == 184u /*OpFOrdLessThan*/ && dc->wc == 5 &&
                pvl_cval(&c, dc->p[4], &kv) && kv == 0x00800000u &&
                pvl_cval(&c, sel_t, &kv) && kv == 0u && pvl_ty(&c, sel_f) == x[1]) {
                const pvl_ins_t *da = pvl_def(&c, dc->p[3]);
                if (da && pvl_op(da) == 12u && da->wc == 6 && c.glsl_ext && da->p[3] == c.glsl_ext && da->p[4] == 4u /*FAbs*/ &&
                    pvl_same_val(&c, da->p[5], sel_f) && x[2] < bound) {
                    flush[x[2]] = (pvl_flush_t){ sel_f, dc->p[3], dc->p[4], 1 };
                    continue;
                }
            }
        }
        uint32_t v = 0;
        uint32_t r_id = 0; int marked = 0;
        if ((rules & VKA_PVR_LEAN_ROUND) && pvl_rounded(&c, x[2], 0, &r_id, &marked) && marked && r_id != x[2]) v = r_id;
        if (!v && (rules & VKA_PVR_LEAN_FLUSH)) {
            const pvl_ins_t *dc = pvl_def(&c, sc), *dt = pvl_def(&c, st); uint32_t kc = 0, kt = 0, ka = 0;
            if (dc && pvl_op(dc) == 176u && dc->wc == 5 && pvl_cval(&c, dc->p[4], &kc) && kc == 0x00800000u &&
                dt && pvl_op(dt) == 199u && dt->wc == 5 && pvl_cval(&c, dt->p[4], &kt) && kt == 0x80000000u) {
                const pvl_ins_t *da = pvl_def(&c, pvl_strip(&c, dc->p[3]));
                if (da && pvl_op(da) == 199u && da->wc == 5 && pvl_cval(&c, da->p[4], &ka) && ka == 0x7fffffffu &&
                    pvl_strip(&c, da->p[3]) == sf && sf == pvl_strip(&c, dt->p[3])) {
                    v = sel_f;
                }
            }
        }
        if (!v && (rules & VKA_PVR_LEAN_MINMAX)) {
            const pvl_ins_t *dc = pvl_def(&c, sc); uint32_t kv = 0;
            if (dc && pvl_op(dc) == 170u /*OpIEqual*/ && dc->wc == 5 && pvl_cval(&c, dc->p[4], &kv) && kv == 0u) {
                const pvl_ins_t *ds = pvl_def(&c, pvl_strip(&c, dc->p[3]));
                if (ds && pvl_op(ds) == 196u /*OpShiftLeftLogical*/ && ds->wc == 5 && pvl_cval(&c, ds->p[4], &kv) && kv == 1u) {
                    uint32_t o_id = pvl_strip(&c, ds->p[3]);
                    const pvl_ins_t *dor = pvl_def(&c, o_id);
                    if (dor && pvl_op(dor) == 197u /*OpBitwiseOr*/ && dor->wc == 5) {
                        uint32_t oa = pvl_strip(&c, dor->p[3]), ob = pvl_strip(&c, dor->p[4]);
                        if (st == o_id) v = sel_f;
                        else {
                            const pvl_ins_t *dt = pvl_def(&c, st);
                            if (dt && pvl_op(dt) == 199u && dt->wc == 5) {
                                uint32_t ta = pvl_strip(&c, dt->p[3]), tb = pvl_strip(&c, dt->p[4]);
                                if ((ta == oa && tb == ob) || (ta == ob && tb == oa)) v = sel_f;
                            }
                        }
                        if (!v && pvl_cval(&c, sel_t, &kv) && (kv == 0u || kv == 0x80000000u)) {
                            const pvl_ins_t *df = pvl_def(&c, sf);
                            if (df && pvl_op(df) == 12u && df->wc == 7 && c.glsl_ext && df->p[3] == c.glsl_ext &&
                                (df->p[4] == 37u || df->p[4] == 40u || df->p[4] == 79u || df->p[4] == 80u)) {
                                uint32_t p = pvl_strip(&c, df->p[5]), q = pvl_strip(&c, df->p[6]), okv = 0;
                                if ((p == o_id && pvl_cval(&c, q, &okv) && (okv == 0u || okv == 0x80000000u)) ||
                                    (q == o_id && pvl_cval(&c, p, &okv) && (okv == 0u || okv == 0x80000000u))) {
                                    v = sel_f;
                                }
                            }
                        }
                    }
                }
            }
        }
        if (v && pvl_ty(&c, v)) {
            uint32_t new_op = (pvl_ty(&c, v) == x[1]) ? 83u /*OpCopyObject*/ : 124u /*OpBitcast*/;
            x[0] = (4u << 16) | new_op; x[3] = v; ins[k].wc = 4; rew++;
        }
    }

    // Pass 2: ftzcmp, OpIsNan, and optional ftzvar
    if (rules & (VKA_PVR_LEAN_FTZCMP | VKA_PVR_LEAN_FTZVAR)) {
        static const uint8_t ftz_kind[6] = { 2, 5, 4, 5, 2, 3 };
        static const uint8_t ftz_abs[6]  = { 1, 1, 0, 0, 0, 0 };
        static const uint8_t ftz_neg[6]  = { 0, 0, 1, 0, 0, 1 };
        static const uint8_t ftz_mir[6]  = { 0, 1, 3, 2, 5, 4 };
        for (size_t k = 0; k < ni; k++) {
            uint32_t *x = ins[k].p, op = pvl_op(&ins[k]);
            if ((rules & VKA_PVR_LEAN_FTZCMP) && op >= 180u && op <= 191u && ins[k].wc == 5) {
                int f3 = x[3] < bound && flush[x[3]].ok, f4 = x[4] < bound && flush[x[4]].ok;
                if (f3 != f4) {
                    int side = f3 ? 3 : 4; uint32_t other = x[7 - side];
                    pvl_flush_t fl = flush[x[side]];
                    uint32_t ck = 0;
                    if (pvl_cval(&c, other, &ck)) {
                        uint32_t kind = (op - 180u) >> 1, unord = (op - 180u) & 1u;
                        if (ck == 0u || ck == 0x80000000u) {
                            uint32_t mk = side == 3 ? kind : ftz_mir[kind];
                            uint32_t nk = ftz_kind[mk], neg = ftz_neg[mk];
                            uint32_t bnd = fl.minn_id;
                            if (neg) {
                                if (!neg_minn_id) { neg_minn_id = bound; need_neg_const = 1; }
                                if (!neg_minn_ty) neg_minn_ty = pvl_ty(&c, fl.minn_id);
                                bnd = neg_minn_id;
                            }
                            x[0] = (x[0] & 0xffff0000u) | (180u + 2u * nk + unord);
                            x[3] = ftz_abs[mk] ? fl.fabs_id : fl.v;
                            x[4] = bnd;
                            rew++;
                        } else if ((ck & 0x7fffffffu) > 0u && (ck & 0x7fffffffu) < 0x7f800000u &&
                                   (ck & 0x7fffffffu) >= 0x00800000u && pvl_ty(&c, other) == pvl_ty(&c, fl.v)) {
                            x[side] = fl.v; rew++;
                        }
                    }
                }
            }
            if ((rules & VKA_PVR_LEAN_FTZCMP) && op == 156u /*OpIsNan*/ && ins[k].wc == 4 && x[3] < bound && flush[x[3]].ok) {
                x[3] = flush[x[3]].v; rew++;
            }
            if ((rules & VKA_PVR_LEAN_FTZVAR) && op >= 180u && op <= 191u && ins[k].wc == 5) {
                int chg = 0;
                if (x[3] < bound && flush[x[3]].ok) { x[3] = flush[x[3]].v; chg = 1; }
                if (x[4] < bound && flush[x[4]].ok) { x[4] = flush[x[4]].v; chg = 1; }
                if (chg) rew++;
            }
        }
    }
    if (!rew) goto fail;

    // Pass 3: copy propagation across OpCopyObject where types match
    for (size_t k = 0; k < ni; k++) {
        const pvl_ins_t *in = &ins[k];
        if (pvl_op(in) == 83u /*OpCopyObject*/ && in->wc == 4 && in->p[2] < bound && c.def_idx[in->p[2]] && pvl_ty(&c, in->p[3]) == in->p[1]) {
            remap[in->p[2]] = in->p[3];
        }
    }
    for (uint32_t id = 0; id < bound; id++) {
        uint32_t dst = remap[id]; if (!dst) continue;
        for (int hops = 0; hops < 64 && dst < bound && remap[dst]; hops++) { if (remap[dst] == id) break; dst = remap[dst]; }
        remap[id] = dst;
    }
    for (size_t k = 0; k < ni; k++) {
        uint32_t *x = ins[k].p, op = pvl_op(&ins[k]);
        if (op == 5u || op == 71u || op == 72u || op == 15u) continue;
        size_t np_ = 0, rpos = 0, rtpos = 0;
        vka_spv_ids(x, ins[k].wc, pos, &np_, &rpos, &rtpos);
        for (size_t q = 0; q < np_; q++) {
            uint32_t idx = pos[q];
            if (rpos == idx) continue;
            uint32_t id = x[idx];
            if (id < bound && remap[id]) x[idx] = remap[id];
        }
    }

    // Pass 4: pure instruction DCE + OpName/OpDecorate cleanup
    for (;;) {
        memset(used, 0, bound * 4);
        for (size_t k = 0; k < ni; k++) {
            if (ins[k].drop) continue;
            const pvl_ins_t *in = &ins[k]; uint32_t op = pvl_op(in);
            if (op == 5u || op == 71u) continue;
            size_t np_ = 0, rpos = 0, rtpos = 0;
            int known = vka_spv_ids(in->p, in->wc, pos, &np_, &rpos, &rtpos);
            int drop_self = pvl_droppable(&c, in);
            for (size_t q = 0; q < np_; q++) {
                uint32_t widx = pos[q];
                if (!known && drop_self && widx == 2u) continue;
                uint32_t id = in->p[widx];
                if (id < bound) used[id]++;
            }
        }
        int any_dead = 0;
        uint8_t *dead = calloc(bound, 1); if (!dead) goto fail;
        for (size_t k = 0; k < ni; k++) {
            if (!ins[k].drop && pvl_droppable(&c, &ins[k]) && !used[ins[k].p[2]]) {
                ins[k].drop = 1; dead[ins[k].p[2]] = 1; any_dead = 1;
            }
        }
        if (any_dead) {
            for (size_t k = 0; k < ni; k++) {
                if (!ins[k].drop && (pvl_op(&ins[k]) == 5u || pvl_op(&ins[k]) == 71u) && ins[k].wc >= 2 && ins[k].p[1] < bound && dead[ins[k].p[1]]) {
                    ins[k].drop = 1;
                }
            }
        }
        free(dead);
        if (!any_dead) break;
    }

    if (!put_n(&out, buf, 5)) goto fail;
    for (size_t k = 0; k < ni; k++) {
        if (k == fn_start_ins && need_neg_const) {
            uint32_t nc[4] = { (4u << 16) | 43u, neg_minn_ty, neg_minn_id, 0x80800000u };
            if (!put_n(&out, nc, 4)) goto fail;
        }
        if (!ins[k].drop && !put_n(&out, ins[k].p, ins[k].wc)) goto fail;
    }
    if (need_neg_const) out.w[3] = bound + 1u;
    if (out_nw) *out_nw = out.n;
    if (out_rewrites) *out_rewrites = rew;
    free(buf); free(ins); free(c.def_idx); free(c.ty_of); free(c.root_of); free(c.blk_of); free(c.cval_u32);
    free(c.has_const); free(c.var_sc); free(c.is_var); free(c.bias_dead); free(flush); free(is_f32_ty);
    free(remap); free(used); free(pos); free(wr);
    return out.w;

fail:
    free(out.w); free(buf); free(ins); free(c.def_idx); free(c.ty_of); free(c.root_of); free(c.blk_of); free(c.cval_u32);
    free(c.has_const); free(c.var_sc); free(c.is_var); free(c.bias_dead); free(flush); free(is_f32_ty);
    free(remap); free(used); free(pos); free(wr);
    return NULL;
}

