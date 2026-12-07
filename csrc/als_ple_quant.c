// Fast multi-threaded (macOS GCD) MSE-optimal ALS affine quantizer + exact MLX bit-packer for 160M x 128 PLE shards.
// Compiles to a shared library (.dylib) callable from Python via ctypes with ZERO GPU usage.
// Supports bits in {2, 3, 4} and group_size in {32, 64, 128} for dims = 128.
// Exact bit-for-bit match with MLX's little-endian uint32 bit-stream and RNE bfloat16 scales/biases.

#include <dispatch/dispatch.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

static inline uint16_t f32_to_bf16_rne(float x) {
    uint32_t u;
    memcpy(&u, &x, sizeof(u));
    // Handle NaN cleanly
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return (uint16_t)((u >> 16) | 0x0040u);
    }
    uint32_t lsb = (u >> 16) & 1u;
    uint32_t rounding_bias = 0x7FFFu + lsb;
    return (uint16_t)((u + rounding_bias) >> 16);
}

static inline float bf16_to_f32(uint16_t h) {
    uint32_t u = ((uint32_t)h) << 16;
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static inline float fmaxf_fast(float a, float b) { return a > b ? a : b; }
static inline float fminf_fast(float a, float b) { return a < b ? a : b; }

static inline float run_als_group(
    const float* x,
    int gs,
    int qmax_i,
    float s0,
    float b0,
    int n_iters,
    uint16_t* out_sc_bf,
    uint16_t* out_bi_bf,
    uint8_t* out_q
) {
    const float qmax = (float)qmax_i;
    const float gsf = (float)gs;
    float sc = s0;
    float bi = b0;

    for (int it = 0; it < n_iters; it++) {
        float inv_s = (sc > 1e-8f) ? (1.0f / sc) : 0.0f;
        float sum_q = 0.0f, sum_x = 0.0f, sum_qq = 0.0f, sum_qx = 0.0f;
        for (int i = 0; i < gs; i++) {
            float xv = x[i];
            float qf = rintf((xv - bi) * inv_s);
            if (qf < 0.0f) qf = 0.0f;
            if (qf > qmax) qf = qmax;
            sum_q += qf;
            sum_x += xv;
            sum_qq += qf * qf;
            sum_qx += qf * xv;
        }
        float denom = gsf * sum_qq - sum_q * sum_q;
        float num = gsf * sum_qx - sum_q * sum_x;
        if (denom > 1e-10f) {
            float sn = num / denom;
            sc = sn > 0.0f ? sn : 0.0f;
        } else {
            sc = 0.0f;
        }
        bi = (sum_x - sc * sum_q) / gsf;
    }

    uint16_t sc_bf = f32_to_bf16_rne(sc);
    uint16_t bi_bf = f32_to_bf16_rne(bi);
    float sf = bf16_to_f32(sc_bf);
    float bf = bf16_to_f32(bi_bf);
    float inv_sf = (sf > 0.0f) ? (1.0f / sf) : 0.0f;

    float err = 0.0f;
    for (int i = 0; i < gs; i++) {
        float xv = x[i];
        int qi = 0;
        if (sf > 0.0f) {
            float qf = rintf((xv - bf) * inv_sf);
            if (qf < 0.0f) qf = 0.0f;
            if (qf > qmax) qf = qmax;
            qi = (int)qf;
        }
        out_q[i] = (uint8_t)qi;
        // Exact Metal FMA dequant match: bf16(fmaf(sf, q, bf))
        float rec = bf16_to_f32(f32_to_bf16_rne(fmaf(sf, (float)qi, bf)));
        float d = xv - rec;
        err += d * d;
    }
    *out_sc_bf = sc_bf;
    *out_bi_bf = bi_bf;
    return err;
}

static inline void pack_row_mlx(const uint8_t* q, int dims, int bits, uint32_t* w_out) {
    int n_words = (dims * bits) / 32;
    memset(w_out, 0, (size_t)n_words * sizeof(uint32_t));
    if (bits == 4) {
        for (int w = 0; w < n_words; w++) {
            const uint8_t* p = q + w * 8;
            w_out[w] = (uint32_t)p[0]
                     | ((uint32_t)p[1] << 4)
                     | ((uint32_t)p[2] << 8)
                     | ((uint32_t)p[3] << 12)
                     | ((uint32_t)p[4] << 16)
                     | ((uint32_t)p[5] << 20)
                     | ((uint32_t)p[6] << 24)
                     | ((uint32_t)p[7] << 28);
        }
    } else if (bits == 2) {
        for (int w = 0; w < n_words; w++) {
            const uint8_t* p = q + w * 16;
            uint32_t v = 0;
            for (int i = 0; i < 16; i++) {
                v |= ((uint32_t)(p[i] & 3u)) << (2 * i);
            }
            w_out[w] = v;
        }
    } else {
        // Generic little-endian bit stream (handles 3-bit, 5-bit, 6-bit, 8-bit exactly as MLX!)
        for (int d = 0; d < dims; d++) {
            int bit = d * bits;
            int word = bit >> 5;
            int shift = bit & 31;
            uint32_t code = (uint32_t)q[d];
            w_out[word] |= (code << shift);
            if (shift + bits > 32) {
                w_out[word + 1] |= (code >> (32 - shift));
            }
        }
    }
}

// Quantize [n_rows, dims] float32 -> MLX affine packed uint32 [n_rows, dims*bits/32], bf16 scales & biases [n_rows, dims/gs].
// mode: 0 = naive min-max (matches mx.quantize), 1 = dual-init ALS MSE-optimal + bf16-aware recode.
void quantize_ple_shard(
    const float* x_in,
    int64_t n_rows,
    int dims,
    int bits,
    int gs,
    int mode,
    int n_iters,
    float scale_mult,
    uint32_t* w_out,
    uint16_t* sc_out,
    uint16_t* bi_out
) {
    const int ng = dims / gs;
    const int words_per_row = (dims * bits) / 32;
    const int qmax_i = (1 << bits) - 1;
    const float qmax = (float)qmax_i;
    const float init_sigma = (bits == 2) ? 1.55f : (bits == 3) ? 2.20f : 2.85f;

    const int64_t chunk_rows = 4096;
    const size_t n_chunks = (size_t)((n_rows + chunk_rows - 1) / chunk_rows);

    dispatch_queue_t queue = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    dispatch_apply(n_chunks, queue, ^(size_t c) {
        int64_t r0 = (int64_t)c * chunk_rows;
        int64_t r1 = r0 + chunk_rows;
        if (r1 > n_rows) r1 = n_rows;

        uint8_t q_row[256];
        uint8_t q_tmp1[128];
        uint8_t q_tmp2[128];

        for (int64_t r = r0; r < r1; r++) {
            const float* xr = x_in + r * dims;
            uint16_t* sr = sc_out + r * ng;
            uint16_t* br = bi_out + r * ng;

            for (int g = 0; g < ng; g++) {
                const float* xg = xr + g * gs;
                float xmin = xg[0], xmax = xg[0], sum = 0.0f;
                for (int i = 0; i < gs; i++) {
                    float v = xg[i];
                    if (v < xmin) xmin = v;
                    if (v > xmax) xmax = v;
                    sum += v;
                }
                if (mode == 0) {
                    // Exact MLX min-max affine quantization
                    float sc = (xmax - xmin) / qmax;
                    uint16_t sc_bf = f32_to_bf16_rne(sc);
                    uint16_t bi_bf = f32_to_bf16_rne(xmin);
                    float sf = bf16_to_f32(sc_bf);
                    float bf = bf16_to_f32(bi_bf);
                    float inv_sf = (sf > 0.0f) ? (1.0f / sf) : 0.0f;
                    for (int i = 0; i < gs; i++) {
                        int qi = 0;
                        if (sf > 0.0f) {
                            float qf = rintf((xg[i] - bf) * inv_sf);
                            if (qf < 0.0f) qf = 0.0f;
                            if (qf > qmax) qf = qmax;
                            qi = (int)qf;
                        }
                        q_row[g * gs + i] = (uint8_t)qi;
                    }
                    if (scale_mult != 1.0f) {
                        sc_bf = f32_to_bf16_rne(sf * scale_mult);
                        bi_bf = f32_to_bf16_rne(bf * scale_mult);
                    }
                    sr[g] = sc_bf;
                    br[g] = bi_bf;
                } else {
                    float mu = sum / (float)gs;
                    float var = 0.0f;
                    for (int i = 0; i < gs; i++) {
                        float d = xg[i] - mu;
                        var += d * d;
                    }
                    float sd = sqrtf(var / (float)gs + 1e-12f);
                    float lo_c = fmaxf_fast(xmin, mu - init_sigma * sd);
                    float hi_c = fminf_fast(xmax, mu + init_sigma * sd);
                    float s_c = fmaxf_fast((hi_c - lo_c) / qmax, 1e-8f);
                    float s_m = fmaxf_fast((xmax - xmin) / qmax, 1e-8f);

                    uint16_t sc1, bi1, sc2, bi2;
                    float e1 = run_als_group(xg, gs, qmax_i, s_c, lo_c, n_iters, &sc1, &bi1, q_tmp1);
                    float e2 = run_als_group(xg, gs, qmax_i, s_m, xmin, n_iters, &sc2, &bi2, q_tmp2);

                    uint16_t sc_best, bi_best;
                    const uint8_t* q_best;
                    if (e1 <= e2) {
                        sc_best = sc1; bi_best = bi1; q_best = q_tmp1;
                    } else {
                        sc_best = sc2; bi_best = bi2; q_best = q_tmp2;
                    }
                    if (scale_mult != 1.0f) {
                        sc_best = f32_to_bf16_rne(bf16_to_f32(sc_best) * scale_mult);
                        bi_best = f32_to_bf16_rne(bf16_to_f32(bi_best) * scale_mult);
                    }
                    sr[g] = sc_best;
                    br[g] = bi_best;
                    memcpy(q_row + g * gs, q_best, (size_t)gs);
                }
            }
            pack_row_mlx(q_row, dims, bits, w_out + r * words_per_row);
        }
    });
}
