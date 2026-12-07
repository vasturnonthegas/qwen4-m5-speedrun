/*
 * Ultra-fast PLE / Engram n-gram hashing, direct-pointer mmap gather,
 * optional direct-mapped hot-entry cache, and exact bf16 dequantization
 * for Qwen4-35B-A3B (160M rows x 128 dims, 128 shards, 4-bit group 32).
 *
 * Compile on Apple Silicon:
 *   clang -O3 -mcpu=native -shared -fPIC -o libfast_ple.dylib fast_ple.c
 */

#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <dispatch/dispatch.h>

typedef struct {
    int32_t num_shards;
    int32_t wrow;          /* 64 bytes (16 x uint32) */
    int32_t grow;          /* 8 bytes (4 x uint16) */
    int32_t uniform;       /* 1 if all shards have identical shard_rows */
    int64_t shard_rows;    /* 1,250,028 when uniform */
    int64_t total_rows;    /* 160,003,584 */
    int64_t *starts;       /* [num_shards + 1] */
    const uint8_t **wptrs; /* [num_shards] direct pointer to row 0 of words */
    const uint8_t **sptrs; /* [num_shards] direct pointer to row 0 of scales */
    const uint8_t **bptrs; /* [num_shards] direct pointer to row 0 of biases */

    /* Optional direct-mapped cache storing raw 80B (64B w + 8B s + 8B b) */
    uint32_t cache_cap;    /* power of 2, or 0 if disabled */
    uint32_t cache_mask;
    uint32_t cache_shift;
    int64_t *cache_tags;   /* [cache_cap], initialized to -1 */
    uint8_t *cache_data;   /* [cache_cap * (wrow + 2*grow)] */

    /* Optional direct-mapped cache storing dequantized bf16 rows (256B/row) */
    uint32_t bf16_cap;
    uint32_t bf16_mask;
    uint32_t bf16_shift;
    int64_t *bf16_tags;
    uint16_t *bf16_data;   /* [bf16_cap * 128] */

    /* Telemetry counters */
    uint64_t hits;
    uint64_t misses;
    uint64_t bf16_hits;
    uint64_t bf16_misses;
} FastPleTable;

static inline uint32_t hash_slot(int64_t rid, uint32_t shift, uint32_t mask) {
    return (uint32_t)(((uint64_t)rid * 11400714819323198485ULL) >> shift) & mask;
}

static inline void locate_row(const FastPleTable *t, int64_t rid,
                              int32_t *out_shard, int64_t *out_local) {
    if (__builtin_expect(t->uniform, 1)) {
        int64_t sh = rid / t->shard_rows;
        *out_shard = (int32_t)sh;
        *out_local = rid - sh * t->shard_rows;
    } else {
        int32_t lo = 0, hi = t->num_shards;
        while (lo + 1 < hi) {
            int32_t mid = (lo + hi) >> 1;
            if (t->starts[mid] <= rid) lo = mid;
            else hi = mid;
        }
        *out_shard = lo;
        *out_local = rid - t->starts[lo];
    }
}

static inline float bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static inline uint16_t f32_to_bf16_rne(float f) {
    uint32_t u;
    memcpy(&u, &f, sizeof(u));
    if (__builtin_expect(((u & 0x7F800000u) == 0x7F800000u) && ((u & 0x007FFFFFu) != 0), 0)) {
        return (uint16_t)((u >> 16) | 0x0040u);
    }
    uint32_t bias = 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)((u + bias) >> 16);
}

/* Exact bit-for-bit replica of Metal _PLE_ROWS:
 * bf16(bf16(scale * q) + bias) for 128 dims (4 groups of 32, 4-bit packed in 16 uint32).
 */
static inline void dequant_row_q4_g32_128(
    const uint32_t * __restrict__ w,
    const uint16_t * __restrict__ sc,
    const uint16_t * __restrict__ bi,
    uint16_t * __restrict__ out
) {
    for (int g = 0; g < 4; g++) {
        const float sf = bf16_to_f32(sc[g]);
        const float bf = bf16_to_f32(bi[g]);
        /* Precompute 16-entry LUT matching Apple Metal bfloat FMA: bf16(fmaf(sf, q, bf)) */
        uint16_t lut[16];
        for (int q = 0; q < 16; q++) {
            lut[q] = f32_to_bf16_rne(fmaf(sf, (float)q, bf));
        }
        uint16_t *dst = out + g * 32;
        const uint32_t *wg = w + g * 4;
        for (int k = 0; k < 4; k++) {
            uint32_t word = wg[k];
            dst[k * 8 + 0] = lut[(word >>  0) & 0xFu];
            dst[k * 8 + 1] = lut[(word >>  4) & 0xFu];
            dst[k * 8 + 2] = lut[(word >>  8) & 0xFu];
            dst[k * 8 + 3] = lut[(word >> 12) & 0xFu];
            dst[k * 8 + 4] = lut[(word >> 16) & 0xFu];
            dst[k * 8 + 5] = lut[(word >> 20) & 0xFu];
            dst[k * 8 + 6] = lut[(word >> 24) & 0xFu];
            dst[k * 8 + 7] = lut[(word >> 28) & 0xFu];
        }
    }
}

FastPleTable *fast_ple_create(
    int32_t num_shards,
    int32_t wrow,
    int32_t grow,
    const int64_t *starts,
    const uintptr_t *wptrs,
    const uintptr_t *sptrs,
    const uintptr_t *bptrs,
    uint32_t cache_cap,
    uint32_t bf16_cap
) {
    FastPleTable *t = (FastPleTable *)calloc(1, sizeof(FastPleTable));
    if (!t) return NULL;
    t->num_shards = num_shards;
    t->wrow = wrow;
    t->grow = grow;
    t->starts = (int64_t *)malloc((size_t)(num_shards + 1) * sizeof(int64_t));
    t->wptrs = (const uint8_t **)malloc((size_t)num_shards * sizeof(uint8_t *));
    t->sptrs = (const uint8_t **)malloc((size_t)num_shards * sizeof(uint8_t *));
    t->bptrs = (const uint8_t **)malloc((size_t)num_shards * sizeof(uint8_t *));
    memcpy(t->starts, starts, (size_t)(num_shards + 1) * sizeof(int64_t));
    for (int32_t i = 0; i < num_shards; i++) {
        t->wptrs[i] = (const uint8_t *)wptrs[i];
        t->sptrs[i] = (const uint8_t *)sptrs[i];
        t->bptrs[i] = (const uint8_t *)bptrs[i];
    }
    t->total_rows = starts[num_shards];
    t->shard_rows = (num_shards > 0) ? (starts[1] - starts[0]) : 0;
    t->uniform = 1;
    for (int32_t i = 0; i < num_shards; i++) {
        if (starts[i + 1] - starts[i] != t->shard_rows) {
            t->uniform = 0;
            break;
        }
    }

    /* Raw 80B direct-mapped cache */
    if (cache_cap > 0 && (cache_cap & (cache_cap - 1)) == 0) {
        t->cache_cap = cache_cap;
        t->cache_mask = cache_cap - 1;
        uint32_t bits = 0;
        for (uint32_t c = cache_cap; c > 1; c >>= 1) bits++;
        t->cache_shift = 64 - bits;
        t->cache_tags = (int64_t *)malloc((size_t)cache_cap * sizeof(int64_t));
        t->cache_data = (uint8_t *)malloc((size_t)cache_cap * (size_t)(wrow + 2 * grow));
        for (uint32_t i = 0; i < cache_cap; i++) t->cache_tags[i] = -1;
    }

    /* Dequantized bf16 direct-mapped cache (256B per row for dims=128) */
    if (bf16_cap > 0 && (bf16_cap & (bf16_cap - 1)) == 0) {
        t->bf16_cap = bf16_cap;
        t->bf16_mask = bf16_cap - 1;
        uint32_t bits = 0;
        for (uint32_t c = bf16_cap; c > 1; c >>= 1) bits++;
        t->bf16_shift = 64 - bits;
        t->bf16_tags = (int64_t *)malloc((size_t)bf16_cap * sizeof(int64_t));
        t->bf16_data = (uint16_t *)malloc((size_t)bf16_cap * 128 * sizeof(uint16_t));
        for (uint32_t i = 0; i < bf16_cap; i++) t->bf16_tags[i] = -1;
    }

    return t;
}

void fast_ple_destroy(FastPleTable *t) {
    if (!t) return;
    free(t->starts);
    free(t->wptrs);
    free(t->sptrs);
    free(t->bptrs);
    free(t->cache_tags);
    free(t->cache_data);
    free(t->bf16_tags);
    free(t->bf16_data);
    free(t);
}

void fast_ple_stats(const FastPleTable *t, uint64_t *out_stats) {
    out_stats[0] = t->hits;
    out_stats[1] = t->misses;
    out_stats[2] = t->bf16_hits;
    out_stats[3] = t->bf16_misses;
}

/* Exact replica of NGramEmbedding.ids for batch=1, arbitrary length L.
 * history: [C] int64 (C = n - 1 = 2)
 * tokens:  [L] int64
 * out_ids: [L * H] int64
 */
void fast_ple_hash_ids(
    const int64_t * __restrict__ history,
    const int64_t * __restrict__ tokens,
    int32_t L,
    int32_t n,
    int32_t per_ngram,
    int64_t eos,
    const int64_t * __restrict__ multipliers,
    const int64_t * __restrict__ head_sizes,
    const int64_t * __restrict__ head_offsets,
    int64_t * __restrict__ out_ids
) {
    const int32_t C = n - 1;
    const int32_t H = C * per_ngram;
    for (int32_t r = 0; r < L; r++) {
        uint64_t t_vals[8];
        int cut = 0;
        for (int32_t s = 0; s < n; s++) {
            int32_t at = C + r - s;
            int64_t tok = (at >= C) ? tokens[at - C] : history[at];
            t_vals[s] = cut ? (uint64_t)eos : (uint64_t)tok;
            if (s > 0 && tok == eos) cut = 1;
        }
        uint64_t m0 = t_vals[0] * (uint64_t)multipliers[0];
        uint64_t mixed = m0;
        int64_t *dst = out_ids + (size_t)r * H;
        for (int32_t ng = 2; ng <= n; ng++) {
            mixed ^= t_vals[ng - 1] * (uint64_t)multipliers[ng - 1];
            int32_t first = (ng - 2) * per_ngram;
            for (int32_t j = 0; j < per_ngram; j++) {
                int32_t h = first + j;
                int64_t sz = head_sizes[h];
                int64_t rem = (int64_t)mixed % sz;
                if (rem < 0) rem += sz;
                dst[h] = rem + head_offsets[h];
            }
        }
    }
}

typedef struct {
    const FastPleTable *t;
    const int64_t *ids;
    uint8_t *out_w;
    uint8_t *out_s;
    uint8_t *out_b;
    size_t n;
    size_t chunk;
} GatherCtx;

static void gather_worker(void *ctx_ptr, size_t block) {
    GatherCtx *ctx = (GatherCtx *)ctx_ptr;
    const FastPleTable *t = ctx->t;
    size_t start = block * ctx->chunk;
    size_t end = start + ctx->chunk;
    if (end > ctx->n) end = ctx->n;
    const int32_t wrow = t->wrow;
    const int32_t grow = t->grow;
    const int64_t *ids = ctx->ids;

    if (wrow == 64 && grow == 8) {
        for (size_t i = start; i < end; i++) {
            int32_t sh;
            int64_t loc;
            locate_row(t, ids[i], &sh, &loc);
            memcpy(ctx->out_w + i * 64, t->wptrs[sh] + loc * 64, 64);
            memcpy(ctx->out_s + i * 8,  t->sptrs[sh] + loc * 8,  8);
            memcpy(ctx->out_b + i * 8,  t->bptrs[sh] + loc * 8,  8);
        }
    } else {
        for (size_t i = start; i < end; i++) {
            int32_t sh;
            int64_t loc;
            locate_row(t, ids[i], &sh, &loc);
            memcpy(ctx->out_w + i * (size_t)wrow, t->wptrs[sh] + loc * (size_t)wrow, (size_t)wrow);
            memcpy(ctx->out_s + i * (size_t)grow, t->sptrs[sh] + loc * (size_t)grow, (size_t)grow);
            memcpy(ctx->out_b + i * (size_t)grow, t->bptrs[sh] + loc * (size_t)grow, (size_t)grow);
        }
    }
}

/* Ultra-fast gather: uses direct-mapped cache for small n (decode), GCD parallel gather for large n (prefill). */
void fast_ple_gather(
    FastPleTable *t,
    const int64_t * __restrict__ ids,
    int64_t n,
    uint8_t * __restrict__ out_w,
    uint8_t * __restrict__ out_s,
    uint8_t * __restrict__ out_b
) {
    if (n <= 0) return;
    const int32_t wrow = t->wrow;
    const int32_t grow = t->grow;

    /* Large prefill chunk: parallel GCD gather directly from mmap (skip single-threaded cache contention) */
    if (n >= 2048) {
        size_t num_blocks = 16;
        size_t chunk = ((size_t)n + num_blocks - 1) / num_blocks;
        GatherCtx ctx = { t, ids, out_w, out_s, out_b, (size_t)n, chunk };
        dispatch_apply_f(num_blocks, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), &ctx, gather_worker);
        return;
    }

    const size_t stride = (size_t)(wrow + 2 * grow);
    if (t->cache_cap > 0 && wrow == 64 && grow == 8) {
        int64_t *tags = t->cache_tags;
        uint8_t *data = t->cache_data;
        const uint32_t shift = t->cache_shift;
        const uint32_t mask = t->cache_mask;
        uint64_t h_cnt = 0, m_cnt = 0;

        for (int64_t i = 0; i < n; i++) {
            int64_t rid = ids[i];
            uint32_t slot = hash_slot(rid, shift, mask);
            uint8_t *entry = data + (size_t)slot * 80;
            if (__builtin_expect(tags[slot] == rid, 1)) {
                memcpy(out_w + i * 64, entry, 64);
                memcpy(out_s + i * 8,  entry + 64, 8);
                memcpy(out_b + i * 8,  entry + 72, 8);
                h_cnt++;
            } else {
                int32_t sh;
                int64_t loc;
                locate_row(t, rid, &sh, &loc);
                const uint8_t *wp = t->wptrs[sh] + loc * 64;
                const uint8_t *sp = t->sptrs[sh] + loc * 8;
                const uint8_t *bp = t->bptrs[sh] + loc * 8;
                memcpy(entry,      wp, 64);
                memcpy(entry + 64, sp, 8);
                memcpy(entry + 72, bp, 8);
                tags[slot] = rid;
                memcpy(out_w + i * 64, wp, 64);
                memcpy(out_s + i * 8,  sp, 8);
                memcpy(out_b + i * 8,  bp, 8);
                m_cnt++;
            }
        }
        t->hits += h_cnt;
        t->misses += m_cnt;
    } else if (wrow == 64 && grow == 8) {
        for (int64_t i = 0; i < n; i++) {
            int32_t sh;
            int64_t loc;
            locate_row(t, ids[i], &sh, &loc);
            memcpy(out_w + i * 64, t->wptrs[sh] + loc * 64, 64);
            memcpy(out_s + i * 8,  t->sptrs[sh] + loc * 8,  8);
            memcpy(out_b + i * 8,  t->bptrs[sh] + loc * 8,  8);
        }
    } else {
        (void)stride;
        for (int64_t i = 0; i < n; i++) {
            int32_t sh;
            int64_t loc;
            locate_row(t, ids[i], &sh, &loc);
            memcpy(out_w + i * (size_t)wrow, t->wptrs[sh] + loc * (size_t)wrow, (size_t)wrow);
            memcpy(out_s + i * (size_t)grow, t->sptrs[sh] + loc * (size_t)grow, (size_t)grow);
            memcpy(out_b + i * (size_t)grow, t->bptrs[sh] + loc * (size_t)grow, (size_t)grow);
        }
    }
}

/* Fused hash + gather + exact bf16 dequantization for decode (batch=1, R tokens, H=16, DIMS=128).
 * Writes [R, 2048] bf16 directly as uint16_t. Zero GPU dequant kernel needed!
 */
void fast_ple_decode_bf16(
    FastPleTable *t,
    const int64_t * __restrict__ history,
    const int64_t * __restrict__ tokens,
    int32_t R,
    int32_t n,
    int32_t per_ngram,
    int64_t eos,
    const int64_t * __restrict__ multipliers,
    const int64_t * __restrict__ head_sizes,
    const int64_t * __restrict__ head_offsets,
    uint16_t * __restrict__ out_bf16
) {
    const int32_t C = n - 1;
    const int32_t H = C * per_ngram;
    int64_t ids_buf[256]; /* up to R=16, H=16 */
    int64_t *ids = (R * H <= 256) ? ids_buf : (int64_t *)malloc((size_t)R * H * sizeof(int64_t));

    fast_ple_hash_ids(history, tokens, R, n, per_ngram, eos, multipliers, head_sizes, head_offsets, ids);

    const int64_t total = (int64_t)R * H;
    if (t->bf16_cap > 0) {
        int64_t *tags = t->bf16_tags;
        uint16_t *data = t->bf16_data;
        const uint32_t shift = t->bf16_shift;
        const uint32_t mask = t->bf16_mask;
        uint64_t h_cnt = 0, m_cnt = 0;

        for (int64_t i = 0; i < total; i++) {
            int64_t rid = ids[i];
            uint32_t slot = hash_slot(rid, shift, mask);
            uint16_t *entry = data + (size_t)slot * 128;
            if (__builtin_expect(tags[slot] == rid, 1)) {
                memcpy(out_bf16 + i * 128, entry, 256);
                h_cnt++;
            } else {
                int32_t sh;
                int64_t loc;
                locate_row(t, rid, &sh, &loc);
                const uint32_t *wp = (const uint32_t *)(t->wptrs[sh] + loc * 64);
                const uint16_t *sp = (const uint16_t *)(t->sptrs[sh] + loc * 8);
                const uint16_t *bp = (const uint16_t *)(t->bptrs[sh] + loc * 8);
                dequant_row_q4_g32_128(wp, sp, bp, entry);
                tags[slot] = rid;
                memcpy(out_bf16 + i * 128, entry, 256);
                m_cnt++;
            }
        }
        t->bf16_hits += h_cnt;
        t->bf16_misses += m_cnt;
    } else {
        for (int64_t i = 0; i < total; i++) {
            int32_t sh;
            int64_t loc;
            locate_row(t, ids[i], &sh, &loc);
            const uint32_t *wp = (const uint32_t *)(t->wptrs[sh] + loc * 64);
            const uint16_t *sp = (const uint16_t *)(t->sptrs[sh] + loc * 8);
            const uint16_t *bp = (const uint16_t *)(t->bptrs[sh] + loc * 8);
            dequant_row_q4_g32_128(wp, sp, bp, out_bf16 + i * 128);
        }
    }

    if (ids != ids_buf) free(ids);
}

/* Gather + exact bf16 dequantization from precomputed global row ids (e.g., _ple_multi or prefill) */
typedef struct {
    const FastPleTable *t;
    const int64_t *ids;
    uint16_t *out_bf16;
    size_t n;
    size_t chunk;
} DequantCtx;

static void dequant_worker(void *ctx_ptr, size_t block) {
    DequantCtx *ctx = (DequantCtx *)ctx_ptr;
    const FastPleTable *t = ctx->t;
    size_t start = block * ctx->chunk;
    size_t end = start + ctx->chunk;
    if (end > ctx->n) end = ctx->n;
    const int64_t *ids = ctx->ids;
    for (size_t i = start; i < end; i++) {
        int32_t sh;
        int64_t loc;
        locate_row(t, ids[i], &sh, &loc);
        const uint32_t *wp = (const uint32_t *)(t->wptrs[sh] + loc * 64);
        const uint16_t *sp = (const uint16_t *)(t->sptrs[sh] + loc * 8);
        const uint16_t *bp = (const uint16_t *)(t->bptrs[sh] + loc * 8);
        dequant_row_q4_g32_128(wp, sp, bp, ctx->out_bf16 + i * 128);
    }
}

void fast_ple_gather_bf16(
    FastPleTable *t,
    const int64_t * __restrict__ ids,
    int64_t n,
    uint16_t * __restrict__ out_bf16
) {
    if (n <= 0) return;
    if (n >= 1024) {
        size_t num_blocks = 16;
        size_t chunk = ((size_t)n + num_blocks - 1) / num_blocks;
        DequantCtx ctx = { t, ids, out_bf16, (size_t)n, chunk };
        dispatch_apply_f(num_blocks, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), &ctx, dequant_worker);
        return;
    }
    if (t->bf16_cap > 0) {
        int64_t *tags = t->bf16_tags;
        uint16_t *data = t->bf16_data;
        const uint32_t shift = t->bf16_shift;
        const uint32_t mask = t->bf16_mask;
        uint64_t h_cnt = 0, m_cnt = 0;
        for (int64_t i = 0; i < n; i++) {
            int64_t rid = ids[i];
            uint32_t slot = hash_slot(rid, shift, mask);
            uint16_t *entry = data + (size_t)slot * 128;
            if (__builtin_expect(tags[slot] == rid, 1)) {
                memcpy(out_bf16 + i * 128, entry, 256);
                h_cnt++;
            } else {
                int32_t sh;
                int64_t loc;
                locate_row(t, rid, &sh, &loc);
                const uint32_t *wp = (const uint32_t *)(t->wptrs[sh] + loc * 64);
                const uint16_t *sp = (const uint16_t *)(t->sptrs[sh] + loc * 8);
                const uint16_t *bp = (const uint16_t *)(t->bptrs[sh] + loc * 8);
                dequant_row_q4_g32_128(wp, sp, bp, entry);
                tags[slot] = rid;
                memcpy(out_bf16 + i * 128, entry, 256);
                m_cnt++;
            }
        }
        t->bf16_hits += h_cnt;
        t->bf16_misses += m_cnt;
    } else {
        for (int64_t i = 0; i < n; i++) {
            int32_t sh;
            int64_t loc;
            locate_row(t, ids[i], &sh, &loc);
            const uint32_t *wp = (const uint32_t *)(t->wptrs[sh] + loc * 64);
            const uint16_t *sp = (const uint16_t *)(t->sptrs[sh] + loc * 8);
            const uint16_t *bp = (const uint16_t *)(t->bptrs[sh] + loc * 8);
            dequant_row_q4_g32_128(wp, sp, bp, out_bf16 + i * 128);
        }
    }
}
