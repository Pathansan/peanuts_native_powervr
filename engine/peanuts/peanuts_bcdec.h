// PEANUTS: software BC6H/BC7 decode helpers for GPUs without native BPTC (e.g. PowerVR).
// Kept out of vka_tex.c so upstream merges into vka_tex.c only touch one-line hooks.
#pragma once
#include <stdlib.h>
#include <string.h>
#include <stdatomic.h>

#ifndef __ANDROID__
#pragma weak pn_decode_bc_rows
#pragma weak pn_decode_bc_rows_inline
#endif
void pn_decode_bc_rows(int dec, const uint8_t *src, uint8_t *dst, uint32_t w, uint32_t h);
void pn_decode_bc_rows_inline(int dec, const uint8_t *src, uint8_t *dst, uint32_t w, uint32_t h);

static inline int pn_bc_transcode_mode(void) {
    return VKA_ENV("DM_VK_BC_TRANSCODE", 0);
}

static inline int pn_bc_gpu_mode(void) {
    return pn_bc_transcode_mode() == 1;
}

static inline int pn_bc_gbpb(uint8_t dec, int bpb) {
    return !dec ? bpb : (dec == VKA_DEC_BC1 || dec == VKA_DEC_BC1_RGB || dec == VKA_DEC_BC4_U || dec == VKA_DEC_BC4_S) ? 8 : 16;
}

static inline void pn_bc_fmt_fallback(int nf, int astc_ok, int sw_missing, VkFormat *vk_fmt, int *bpb, int *bw, int *bh, uint8_t *dec) {
    int mode = pn_bc_transcode_mode();
    int gpu_rgb = (mode == 1);
    if (!pn_decode_bc_rows && (mode == 0 || !PN_HAS_BC_GPU_SPV)) return;
    if (nf == 0x4d || nf == 0x4e) {
        const char *a = getenv("PN_PVRC_BC7_ASTC");
        int use_astc = !gpu_rgb && astc_ok && (!a || atoi(a) != 0);
        if (use_astc) { *vk_fmt = VK_FORMAT_ASTC_4x4_UNORM_BLOCK; *bpb = 16; *bw = 4; *bh = 4; *dec = VKA_DEC_BC7_ASTC; }
        else { *vk_fmt = VK_FORMAT_R8G8B8A8_UNORM; *bpb = 4; *bw = 1; *bh = 1; *dec = VKA_DEC_BC7; }
    } else if (nf == 0x4f || nf == 0x50) {
        const char *m = getenv("PN_PVRC_BC6H_MODE");
        if (m && !strcmp(m, "zero")) { *vk_fmt = VK_FORMAT_R16G16B16A16_SFLOAT; *bpb = 8; *bw = 1; *bh = 1; *dec = VKA_DEC_BC6H_ZERO; }
        else if (m && !strcmp(m, "rgba8")) { *vk_fmt = VK_FORMAT_R8G8B8A8_UNORM; *bpb = 4; *bw = 1; *bh = 1; *dec = (nf == 0x4f) ? VKA_DEC_BC6H_S_RGBA8 : VKA_DEC_BC6H_U_RGBA8; }
        else { *vk_fmt = VK_FORMAT_R16G16B16A16_SFLOAT; *bpb = 8; *bw = 1; *bh = 1; *dec = (nf == 0x4f) ? VKA_DEC_BC6H_S : VKA_DEC_BC6H_U; }
    } else if (sw_missing || (getenv("PN_PVRC_SW_BC") && atoi(getenv("PN_PVRC_SW_BC")) != 0)) {
        if (nf == 0x41 || nf == 0x45) { *vk_fmt = VK_FORMAT_R8G8B8A8_UNORM; *bpb = 4; *bw = 1; *bh = 1; *dec = VKA_DEC_BC1_RGB; }
        else if (nf == 0x42 || nf == 0x46) { *vk_fmt = VK_FORMAT_R8G8B8A8_UNORM; *bpb = 4; *bw = 1; *bh = 1; *dec = VKA_DEC_BC1; }
        else if (nf == 0x43 || nf == 0x47) { *vk_fmt = VK_FORMAT_R8G8B8A8_UNORM; *bpb = 4; *bw = 1; *bh = 1; *dec = VKA_DEC_BC2; }
        else if (nf == 0x44 || nf == 0x48) { *vk_fmt = VK_FORMAT_R8G8B8A8_UNORM; *bpb = 4; *bw = 1; *bh = 1; *dec = VKA_DEC_BC3; }
        else if (nf == 0x49) { *vk_fmt = VK_FORMAT_R8_UNORM; *bpb = 1; *bw = 1; *bh = 1; *dec = VKA_DEC_BC4_U; }
        else if (nf == 0x4a) { *vk_fmt = VK_FORMAT_R8_SNORM; *bpb = 1; *bw = 1; *bh = 1; *dec = VKA_DEC_BC4_S; }
        else if (nf == 0x4b) { *vk_fmt = VK_FORMAT_R8G8_UNORM; *bpb = 2; *bw = 1; *bh = 1; *dec = VKA_DEC_BC5_U; }
        else if (nf == 0x4c) { *vk_fmt = VK_FORMAT_R8G8_SNORM; *bpb = 2; *bw = 1; *bh = 1; *dec = VKA_DEC_BC5_S; }
    }
    if (*dec) {
        static _Atomic int logged_dec;
        if (!atomic_exchange(&logged_dec, 1)) {
            const char *a = getenv("PN_PVRC_BC7_ASTC");
            const char *m = getenv("PN_PVRC_BC6H_MODE");
            VLOG("BCn transcode fallback active (mode=%s, BC7=%s, BC6H=%s)",
                 mode == 1 ? "gpu_rgb" : mode == 2 ? "hybrid" : "cpu_astc",
                 (!gpu_rgb && astc_ok && (!a || atoi(a) != 0)) ? "astc4x4" : "rgba8",
                 m ? m : "rgba16f");
        }
    }
}

static inline uint8_t *pn_bc_ensure(uint8_t **buf, uint64_t *cap, size_t need) {
    if (need > *cap) { free(*buf); *cap = need; *buf = malloc(need); if (!*buf) *cap = 0; }
    return *buf;
}

static inline void pn_bc_decode_slices(uint8_t dec, const uint8_t *src, uint8_t *dst, size_t gslice, size_t hslice, uint32_t w, uint32_t h, uint32_t z) {
    if (!pn_decode_bc_rows) return;
    for (uint32_t i = 0; i < z; i++) pn_decode_bc_rows(dec, src + (size_t)i * gslice, dst + (size_t)i * hslice, w, h);
}
