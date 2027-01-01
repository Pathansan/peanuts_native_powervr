// NVN's RGB5A1 on a device without VK_FORMAT_A1B5G5R5_UNORM_PACK16 (VK_KHR_maintenance5): vka_tex_fmt.c fmt_of_slow. Free of Vulkan so the unit test
// (engine/host/tests/t_android_rbswap.c) can check it.
// The image is then VK_FORMAT_A1R5G5B5_UNORM_PACK16 (core) and holds NVN's own bits, so uploads, buffer copies, write-back and copies between textures of the format stay raw,
// and a BGR5A1 texture over the same memory shares the image. The two formats differ in one thing: red and blue change places. So whatever names a channel exchanges them
// (vka_fmt.rb): a sampled view's swizzle, a clear's colour and channel mask. What cannot (an attachment, a storage image, a texel buffer, a blit from or to another
// channel order) leaves the texture out, as before the format had a fallback
#ifndef VKA_RBSWAP_H
#define VKA_RBSWAP_H
#include <stdint.h>

enum { VKRB_IDENTITY = 0, VKRB_ZERO, VKRB_ONE, VKRB_R, VKRB_G, VKRB_B, VKRB_A };   // VkComponentSwizzle's values (vka_tex_desc.c asserts it)

// 1 = the fallback: the device neither samples nor copies into the format, and samples the fallback's. have, alt: the format has a use, as fmt_of_slow asks it
static inline int vkrb_fallback(int have, int alt) { return !have && alt; }
// The component a view of the exchanged image takes at position pos (0..3 = r g b a), for the one the texture's own swizzle asks there
static inline int vkrb_comp(int c, int pos) {
    if (c == VKRB_IDENTITY) c = VKRB_R + pos;
    return c == VKRB_R ? VKRB_B : c == VKRB_B ? VKRB_R : c;
}
// A channel mask (bit 0 red .. bit 3 alpha) for the exchanged image
static inline uint32_t vkrb_mask(uint32_t m) { return (m & ~5u) | (m & 1u) << 2 | (m >> 2 & 1u); }
#endif
