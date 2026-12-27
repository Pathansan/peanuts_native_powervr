// PEANUTS: software BC6H/BC7 decode fallback for GPUs without hardware BPTC (e.g. PowerVR).
// Wraps bc_decoder (already compiled into peanuts_rt) with C linkage for vka_tex.c.
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <thread>
#include "bc_decoder.h"

static uint8_t half_to_u8(uint16_t h) {
    uint32_t sign = (h >> 15) & 1u;
    int32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    if (sign) return 0; // negative -> clamp to 0
    if (exp == 31) return mant ? 0 : 255; // NaN -> 0, +Inf -> 255
    float f = 0.0f;
    if (exp == 0) {
        f = (float)mant / 1024.0f * (1.0f / 16384.0f);
    } else {
        uint32_t f32 = ((uint32_t)(exp + 112) << 23) | (mant << 13);
        std::memcpy(&f, &f32, sizeof f);
    }
    if (f <= 0.0f) return 0;
    if (f >= 1.0f) return 255;
    return (uint8_t)(f * 255.0f + 0.5f);
}

static inline uint8_t clamp_u8(int v) { return (uint8_t)(v < 0 ? 0 : (v > 255 ? 255 : v)); }

static inline uint8_t rev8(uint8_t b) {
    b = (uint8_t)(((b & 0xF0u) >> 4) | ((b & 0x0Fu) << 4));
    b = (uint8_t)(((b & 0xCCu) >> 2) | ((b & 0x33u) << 2));
    return (uint8_t)(((b & 0xAAu) >> 1) | ((b & 0x55u) << 1));
}

static void encode_astc4x4_rgba8(const uint8_t rgba[16 * 4], uint8_t out[16]) {
    bool solid = true, opaque = (rgba[3] == 255);
    for (int i = 1; i < 16; i++) {
        if (rgba[i * 4 + 3] != 255) opaque = false;
        if (std::memcmp(&rgba[i * 4], &rgba[0], 4) != 0) solid = false;
    }
    if (solid) {
        // Void-Extent LDR: modeBits 0x5FC + bit11=1 -> 0xDFC, 4x 13-bit 0x1FFF, then RGBA16.
        const uint64_t hdr = 0xFFFFFFFFFFFFFDFCull;
        std::memcpy(out, &hdr, 8);
        for (int c = 0; c < 4; c++) {
            uint16_t v = (uint16_t)rgba[c] * 257u;
            out[8 + c * 2] = (uint8_t)(v & 0xFFu);
            out[9 + c * 2] = (uint8_t)(v >> 8);
        }
        return;
    }

    const int nch = opaque ? 3 : 4;
    int mn[4] = {255, 255, 255, 255}, mx[4] = {0, 0, 0, 0};
    for (int i = 0; i < 16; i++) {
        for (int c = 0; c < nch; c++) {
            int v = rgba[i * 4 + c];
            if (v < mn[c]) mn[c] = v;
            if (v > mx[c]) mx[c] = v;
        }
    }
    int dir[4] = {mx[0] - mn[0], mx[1] - mn[1], mx[2] - mn[2], opaque ? 0 : (mx[3] - mn[3])};
    // Flip negative components relative to dominant channel to align diagonal with cluster.
    int dom = 0;
    for (int c = 1; c < nch; c++) if (dir[c] > dir[dom]) dom = c;
    int mean[4] = {0, 0, 0, 0};
    for (int i = 0; i < 16; i++) for (int c = 0; c < nch; c++) mean[c] += rgba[i * 4 + c];
    for (int c = 0; c < nch; c++) mean[c] = (mean[c] + 8) >> 4;
    int cov[4] = {0, 0, 0, 0};
    for (int i = 0; i < 16; i++) {
        int dm = rgba[i * 4 + dom] - mean[dom];
        for (int c = 0; c < nch; c++) cov[c] += (rgba[i * 4 + c] - mean[c]) * dm;
    }
    for (int c = 0; c < nch; c++) if (cov[c] < 0) dir[c] = -dir[c];

    int pmin = 0x7FFFFFFF, pmax = -0x7FFFFFFF, imin = 0, imax = 0;
    int proj[16];
    for (int i = 0; i < 16; i++) {
        int p = 0;
        for (int c = 0; c < nch; c++) p += rgba[i * 4 + c] * dir[c];
        proj[i] = p;
        if (p < pmin) { pmin = p; imin = i; }
        if (p > pmax) { pmax = p; imax = i; }
    }

    int e0[4], e1[4];
    for (int c = 0; c < nch; c++) { e0[c] = rgba[imin * 4 + c]; e1[c] = rgba[imax * 4 + c]; }

    static const int w3_tbl[8] = {0, 9, 18, 27, 37, 46, 55, 64};
    static const int w2_tbl[4] = {0, 21, 43, 64};
    const int *wtbl = opaque ? w3_tbl : w2_tbl;
    const int wmax = opaque ? 7 : 3;

    uint8_t widx[16];
    for (int pass = 0; pass < 2; pass++) {
        int d2 = 0, ed[4];
        for (int c = 0; c < nch; c++) { ed[c] = e1[c] - e0[c]; d2 += ed[c] * ed[c]; }
        for (int i = 0; i < 16; i++) {
            int num = 0;
            for (int c = 0; c < nch; c++) num += (rgba[i * 4 + c] - e0[c]) * ed[c];
            int q = d2 > 0 ? (num * wmax + (d2 >> 1)) / d2 : 0;
            widx[i] = (uint8_t)(q < 0 ? 0 : (q > wmax ? wmax : q));
        }
        if (pass == 0) {
            // Least-squares endpoint refinement (float math for speed).
            float a00 = 0, a01 = 0, a11 = 0, b0[4] = {}, b1[4] = {};
            for (int i = 0; i < 16; i++) {
                float w = wtbl[widx[i]] * (1.0f / 64.0f), iw = 1.0f - w;
                a00 += iw * iw; a01 += iw * w; a11 += w * w;
                for (int c = 0; c < nch; c++) {
                    float v = (float)rgba[i * 4 + c];
                    b0[c] += iw * v; b1[c] += w * v;
                }
            }
            float det = a00 * a11 - a01 * a01;
            if (det > 1e-4f) {
                float inv = 1.0f / det;
                for (int c = 0; c < nch; c++) {
                    e0[c] = clamp_u8((int)((a11 * b0[c] - a01 * b1[c]) * inv + 0.5f));
                    e1[c] = clamp_u8((int)((a00 * b1[c] - a01 * b0[c]) * inv + 0.5f));
                }
            }
        }
    }

    // ASTC's direct RGB(A) endpoints (CEM 8/12) are in order: when the second one's r+g+b is the smaller,
    // the decoder swaps them and mixes blue into red and green (blue contraction), and the block comes out
    // grey. Both weight tables are symmetric, so the same line the other way round is the same colours.
    if (e1[0] + e1[1] + e1[2] < e0[0] + e0[1] + e0[2]) {
        for (int c = 0; c < nch; c++) { int t = e0[c]; e0[c] = e1[c]; e1[c] = t; }
        for (int i = 0; i < 16; i++) widx[i] = (uint8_t)(wmax - widx[i]);
    }

    // Header: 11-bit mode (0x53 opaque 3-bit, 0x42 alpha 2-bit), 2-bit parts=0, 4-bit CEM (8 or 12),
    // followed by 8-bit endpoints packed directly into two little-endian 64-bit words.
    uint64_t lo = (opaque ? 0x53ull : 0x42ull) | ((opaque ? 8ull : 12ull) << 13)
                | ((uint64_t)e0[0] << 17) | ((uint64_t)e1[0] << 25)
                | ((uint64_t)e0[1] << 33) | ((uint64_t)e1[1] << 41)
                | ((uint64_t)e0[2] << 49) | (((uint64_t)e1[2] & 0x7Full) << 57);
    uint64_t hi = (uint64_t)e1[2] >> 7;
    if (!opaque) hi |= ((uint64_t)e0[3] << 1) | ((uint64_t)e1[3] << 9);
    std::memcpy(out, &lo, 8);
    std::memcpy(out + 8, &hi, 8);

    // Pack weights LSB-first, then bit-reverse into top bytes [15..10/12] of ASTC block.
    const int wbits = opaque ? 3 : 2;
    uint64_t wpacked = 0;
    for (int i = 0; i < 16; i++) wpacked |= ((uint64_t)widx[i]) << (i * wbits);
    const int nbytes = opaque ? 6 : 4;
    for (int b = 0; b < nbytes; b++) out[15 - b] = rev8((uint8_t)((wpacked >> (b * 8)) & 0xFFu));
}

namespace {

// Persistent worker pool (+ calling thread) to avoid per-upload pthread_create/join overhead.
class BcWorkerPool {
  public:
    static constexpr uint32_t kMaxWorkers = 7u;
    using RowFn = void (*)(void *, uint32_t, uint32_t);

    BcWorkerPool() {
        uint32_t hc = std::thread::hardware_concurrency();
        num_workers_ = (hc > 1u) ? (hc - 1u) : 3u;
        if (num_workers_ > kMaxWorkers) num_workers_ = kMaxWorkers;
        if (num_workers_ < 3u) num_workers_ = 3u;
        for (uint32_t t = 0; t < num_workers_; t++) {
            workers_[t] = std::thread([this, t] { worker_loop(t); });
        }
    }

    ~BcWorkerPool() {
        {
            std::lock_guard<std::mutex> lock(mu_);
            stop_ = true;
            gen_++;
        }
        cv_work_.notify_all();
        for (uint32_t t = 0; t < num_workers_; t++) {
            if (workers_[t].joinable()) workers_[t].join();
        }
    }

    void run(uint32_t by_n, RowFn fn, void *ctx) {
        std::unique_lock<std::mutex> dlock(dispatch_mu_, std::try_to_lock);
        if (!dlock.owns_lock()) {
            fn(ctx, 0u, by_n);
            return;
        }
        const uint32_t nt = num_workers_ + 1u;
        {
            std::lock_guard<std::mutex> lock(mu_);
            fn_ = fn;
            ctx_ = ctx;
            for (uint32_t t = 0; t < num_workers_; t++) {
                ranges_[t][0] = (by_n * t) / nt;
                ranges_[t][1] = (by_n * (t + 1u)) / nt;
            }
            active_ = num_workers_;
            gen_++;
        }
        cv_work_.notify_all();
        fn(ctx, (by_n * num_workers_) / nt, by_n);
        std::unique_lock<std::mutex> lock(mu_);
        cv_done_.wait(lock, [this] { return active_ == 0u; });
    }

  private:
    void worker_loop(uint32_t id) {
        uint64_t seen = 0;
        for (;;) {
            RowFn fn = nullptr;
            void *ctx = nullptr;
            uint32_t y0 = 0, y1 = 0;
            {
                std::unique_lock<std::mutex> lock(mu_);
                cv_work_.wait(lock, [this, &seen] { return stop_ || gen_ != seen; });
                if (stop_) return;
                seen = gen_;
                fn = fn_;
                ctx = ctx_;
                y0 = ranges_[id][0];
                y1 = ranges_[id][1];
            }
            fn(ctx, y0, y1);
            std::lock_guard<std::mutex> lock(mu_);
            if (--active_ == 0u) cv_done_.notify_one();
        }
    }

    std::mutex dispatch_mu_;
    std::mutex mu_;
    std::condition_variable cv_work_;
    std::condition_variable cv_done_;
    RowFn fn_ = nullptr;
    void *ctx_ = nullptr;
    uint32_t num_workers_ = 3u;
    uint32_t ranges_[kMaxWorkers][2] = {};
    uint32_t active_ = 0;
    uint64_t gen_ = 0;
    bool stop_ = false;
    std::thread workers_[kMaxWorkers];
};

void dispatch_rows(uint32_t bx_n, uint32_t by_n, BcWorkerPool::RowFn fn, void *ctx) {
    if (by_n >= 16u && (size_t)bx_n * by_n >= 512u) {
        // Immortal singleton avoids joining worker threads during Android bionic __cxa_finalize at exit.
        static BcWorkerPool *pool = new BcWorkerPool();
        pool->run(by_n, fn, ctx);
    } else {
        fn(ctx, 0u, by_n);
    }
}

struct AstcJob {
    const uint8_t *src;
    uint8_t *dst;
    uint32_t bx_n;
};

void run_astc_rows(void *p, uint32_t y0, uint32_t y1) {
    const auto *j = static_cast<const AstcJob *>(p);
    for (uint32_t by = y0; by < y1; by++) {
        for (uint32_t bx = 0; bx < j->bx_n; bx++) {
            const uint8_t *blk = j->src + ((size_t)by * j->bx_n + bx) * 16u;
            uint8_t *out = j->dst + ((size_t)by * j->bx_n + bx) * 16u;
            uint8_t rgba[16 * 4];
            bcn::DecodeBc7(blk, rgba, 0, 0, 4, 4);
            encode_astc4x4_rgba8(rgba, out);
        }
    }
}

struct PixelJob {
    int dec;
    const uint8_t *src;
    uint8_t *dst;
    uint32_t w;
    uint32_t h;
    uint32_t bx_n;
    size_t gbpb;
    size_t out_bpp;
    size_t pitch;
};

void run_pixel_rows(void *p, uint32_t y0, uint32_t y1) {
    const auto *j = static_cast<const PixelJob *>(p);
    for (uint32_t by = y0; by < y1; by++) {
        const uint32_t py = by * 4u;
        for (uint32_t bx = 0; bx < j->bx_n; bx++) {
            const uint32_t px = bx * 4u;
            const uint8_t *blk = j->src + ((size_t)by * j->bx_n + bx) * j->gbpb;
            uint8_t *out = j->dst + (size_t)py * j->pitch + (size_t)px * j->out_bpp;
            if (j->dec == 1) {
                bcn::DecodeBc7(blk, out, px, py, j->w, j->h);
            } else if (j->dec == 8 || j->dec == 15) {
                bcn::DecodeBc1(blk, out, px, py, j->w, j->h);
                if (j->dec == 15) {
                    for (uint32_t y = 0; y < 4u && py + y < j->h; y++) {
                        for (uint32_t x = 0; x < 4u && px + x < j->w; x++) {
                            out[(size_t)y * j->pitch + (size_t)x * 4u + 3u] = 255;
                        }
                    }
                }
            } else if (j->dec == 9) {
                bcn::DecodeBc2(blk, out, px, py, j->w, j->h);
            } else if (j->dec == 10) {
                bcn::DecodeBc3(blk, out, px, py, j->w, j->h);
            } else if (j->dec == 11 || j->dec == 12) {
                bcn::DecodeBc4(blk, out, px, py, j->w, j->h, j->dec == 12);
            } else if (j->dec == 13 || j->dec == 14) {
                bcn::DecodeBc5(blk, out, px, py, j->w, j->h, j->dec == 14);
            } else if (j->dec == 2 || j->dec == 3) {
                bcn::DecodeBc6(blk, out, px, py, j->w, j->h, j->dec == 2);
            } else if (j->dec == 4 || j->dec == 5) {
                uint16_t tmp16[16 * 4];
                bcn::DecodeBc6(blk, reinterpret_cast<uint8_t *>(tmp16), 0, 0, 4, 4, j->dec == 4);
                for (uint32_t y = 0; y < 4u && py + y < j->h; y++) {
                    for (uint32_t x = 0; x < 4u && px + x < j->w; x++) {
                        const uint16_t *p16 = &tmp16[(y * 4u + x) * 4u];
                        uint8_t *p8 = out + (size_t)y * j->pitch + (size_t)x * 4u;
                        p8[0] = half_to_u8(p16[0]);
                        p8[1] = half_to_u8(p16[1]);
                        p8[2] = half_to_u8(p16[2]);
                        p8[3] = 255;
                    }
                }
            }
        }
    }
}

} // namespace

extern "C" void pn_decode_bc_rows_inline(int dec, const uint8_t *src, uint8_t *dst, uint32_t w, uint32_t h) {
    if (!dst || !w || !h) return;
    if (dec == 6) { std::memset(dst, 0, (size_t)w * h * 8u); return; }
    if (!src) return;
    const uint32_t bx_n = (w + 3u) / 4u;
    const uint32_t by_n = (h + 3u) / 4u;
    if (dec == 7) {
        AstcJob job{src, dst, bx_n};
        run_astc_rows(&job, 0u, by_n);
        return;
    }
    const size_t gbpb = (dec == 8 || dec == 11 || dec == 12 || dec == 15) ? 8u : 16u;
    const size_t out_bpp = (dec == 11 || dec == 12) ? 1u : (dec == 13 || dec == 14) ? 2u : (dec == 2 || dec == 3) ? 8u : 4u;
    PixelJob job{dec, src, dst, w, h, bx_n, gbpb, out_bpp, (size_t)w * out_bpp};
    run_pixel_rows(&job, 0u, by_n);
}

extern "C" void pn_decode_bc_rows(int dec, const uint8_t *src, uint8_t *dst, uint32_t w, uint32_t h) {
    if (!dst || !w || !h) return;
    if (dec == 6) { std::memset(dst, 0, (size_t)w * h * 8u); return; }
    if (!src) return;
    const uint32_t bx_n = (w + 3u) / 4u;
    const uint32_t by_n = (h + 3u) / 4u;
    if (dec == 7) {
        AstcJob job{src, dst, bx_n};
        dispatch_rows(bx_n, by_n, run_astc_rows, &job);
        return;
    }
    const size_t gbpb = (dec == 8 || dec == 11 || dec == 12 || dec == 15) ? 8u : 16u;
    const size_t out_bpp = (dec == 11 || dec == 12) ? 1u : (dec == 13 || dec == 14) ? 2u : (dec == 2 || dec == 3) ? 8u : 4u;
    PixelJob job{dec, src, dst, w, h, bx_n, gbpb, out_bpp, (size_t)w * out_bpp};
    dispatch_rows(bx_n, by_n, run_pixel_rows, &job);
}
