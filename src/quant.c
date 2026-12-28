/*
 * quant.c — quantisation kernels and SIMD dispatch
 * Included by src/cmol.c (unity build); do not compile standalone.
 *
 * Supported quantised formats:
 *   Q8_0 : 32 values / block,  34 bytes/block  (float16 scale + 32 × int8)
 *   Q4_K : 256 values / block, 144 bytes/block (Q4_K_M super-block)
 *   Q6_K : 256 values / block, 210 bytes/block (Q6_K super-block)
 *   F16  : passthrough, no block structure
 *   F32  : passthrough, no block structure
 *
 * SIMD dispatch:
 *   cmol_kernels_select() detects CPU features at run time (via platform.c)
 *   and returns a kernel table pointing to the fastest available matmul.
 *   Each SIMD kernel is annotated with __attribute__((target(...))) so it
 *   can be compiled in the same translation unit as the scalar fallback even
 *   when the global -march flag does not enable the target ISA.
 */

#include "quant.h"

#include <string.h>  /* memcpy */
#include <stdint.h>

/* SIMD headers — guarded so the unity build compiles everywhere */
#if defined(__x86_64__) || defined(_M_X64)
#  include <immintrin.h>   /* AVX2, AVX-512 */
#endif

#if defined(__ARM_NEON) || defined(__aarch64__)
#  include <arm_neon.h>
#endif

/* =========================================================================
 * Float16 → Float32 (scalar, portable)
 * ====================================================================== */

static inline float f16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h >> 15) << 31;
    uint32_t exp  = (h >> 10) & 0x1FU;
    uint32_t mant = h & 0x3FFU;
    uint32_t f32;

    if (exp == 0u) {
        if (mant == 0u) {
            f32 = sign;                        /* ±0 */
        } else {
            /* Subnormal: normalise into the f32 range */
            exp = 1u;
            while (!(mant & 0x400U)) { mant <<= 1; exp--; }
            mant &= 0x3FFU;
            f32 = sign | ((exp + (127u - 15u)) << 23) | (mant << 13);
        }
    } else if (exp == 31u) {
        f32 = sign | (0xFFu << 23) | (mant << 13); /* Inf / NaN */
    } else {
        f32 = sign | ((exp + (127u - 15u)) << 23) | (mant << 13);
    }

    float r;
    memcpy(&r, &f32, sizeof r);
    return r;
}

/* =========================================================================
 * Quantised block layouts
 *
 * __attribute__((packed)) ensures no implicit padding between fields.
 * The compile-time assertions below verify the expected sizes.
 * ====================================================================== */

#if defined(__GNUC__) || defined(__clang__)
#  define CMOL_PACKED __attribute__((packed))
#else
#  define CMOL_PACKED  /* MSVC: use #pragma pack(push,1) around structs */
#endif

/* Q5_0 — 22 bytes */
typedef struct CMOL_PACKED {
    uint16_t d;       /* float16 scale                  */
    uint8_t  qh[4];   /* 5th bit of each of 32 values   */
    int8_t   qs[16];  /* lower 4 bits, 2 values/byte    */
} q5_0_block_t;

/* Q8_0 — 34 bytes */
typedef struct CMOL_PACKED {
    uint16_t d;       /* float16 scale                  */
    int8_t   qs[32];  /* 32 × int8 quantised values     */
} q8_0_block_t;

/* Q4_K — 144 bytes (super-block of 8 × 32-value sub-blocks) */
typedef struct CMOL_PACKED {
    uint16_t d;          /* float16 super-block scale for scales  */
    uint16_t dmin;       /* float16 super-block scale for mins    */
    uint8_t  scales[12]; /* 8×6-bit scale values + 8×6-bit mins  */
    uint8_t  qs[128];    /* 256 × 4-bit quantised values          */
} q4_k_block_t;

/* Q6_K — 210 bytes (super-block of 16 × 16-value sub-blocks) */
typedef struct CMOL_PACKED {
    uint8_t  ql[128];    /* lower 4 bits of each of 256 values   */
    uint8_t  qh[64];     /* upper 2 bits of each of 256 values   */
    int8_t   scales[16]; /* per-16-value int8 scales              */
    uint16_t d;          /* float16 super-block scale             */
} q6_k_block_t;

/* Compile-time size checks */
typedef char chk_q5_0[(sizeof(q5_0_block_t)  == 22)  ? 1 : -1];
typedef char chk_q8_0[(sizeof(q8_0_block_t)  == 34)  ? 1 : -1];
typedef char chk_q4_k[(sizeof(q4_k_block_t)  == 144) ? 1 : -1];
typedef char chk_q6_k[(sizeof(q6_k_block_t)  == 210) ? 1 : -1];

/* =========================================================================
 * Q4_K scale/min extraction
 *
 * The 12 bytes of `scales` pack 8 × 6-bit scale values and 8 × 6-bit min
 * values using the following layout (j = sub-block index 0..7):
 *
 *   j = 0..3:  sc = scales[j]   & 0x3F
 *              mn = scales[j+4] & 0x3F
 *   j = 4..7:  sc = (scales[j+4] & 0x0F) | ((scales[j-4] >> 6) << 4)
 *              mn = (scales[j+4] >> 4)   | ((scales[j-0] >> 6) << 4)
 * ====================================================================== */

static inline void q4k_get_scale_min(int j, const uint8_t *s,
                                      uint8_t *sc, uint8_t *mn) {
    if (j < 4) {
        *sc = s[j]   & 0x3F;
        *mn = s[j+4] & 0x3F;
    } else {
        *sc = (s[j+4] & 0x0F) | ((s[j-4] >> 6) << 4);
        *mn = (s[j+4] >> 4)   | ((s[j-0] >> 6) << 4);
    }
}

/* The same for a whole block, four values at a time: 8 scales, then 8 mins.
 * Assumes little-endian, like the rest of the GGUF code. */
static inline void q4k_get_scales_mins(const uint8_t *s, uint8_t out[16]) {
    uint32_t in[3], w[4];
    memcpy(in, s, sizeof in);
    w[0] = in[0] & 0x3F3F3F3Fu;
    w[1] = (in[2] & 0x0F0F0F0Fu)        | ((in[0] >> 2) & 0x30303030u);
    w[2] = in[1] & 0x3F3F3F3Fu;
    w[3] = ((in[2] >> 4) & 0x0F0F0F0Fu) | ((in[1] >> 2) & 0x30303030u);
    memcpy(out, w, sizeof w);
}

/* =========================================================================
 * Per-block dequantisation helpers
 *
 * Each writes exactly block_size floats to dst (32 for Q8_0, 256 for Q4/Q6).
 * These are small enough that the compiler inlines / auto-vectorises them
 * in the SIMD kernel functions.
 * ====================================================================== */

/*
 * Q5_0 block layout:
 *   qs[j]  holds the lower nibble  of value j       (j = 0..15, first  half)
 *              and the upper nibble of value j + 16  (j = 0..15, second half).
 *   qh bits 0-15  hold the 5th bit of values  0-15 (bit j → value j).
 *   qh bits 16-31 hold the 5th bit of values 16-31 (bit j+16 → value j+16).
 * Combined value [0..31] → subtract 16 → signed [-16..15].
 */
static void dequant_block_q5_0(const q5_0_block_t *b, float *dst) {
    float    d = f16_to_f32(b->d);
    uint32_t qh;
    int      j;
    memcpy(&qh, b->qh, 4);
    for (j = 0; j < 16; j++) {
        uint8_t xh0 = (uint8_t)(((qh >>  j)      & 1u) << 4);
        uint8_t xh1 = (uint8_t)(((qh >> (j + 16)) & 1u) << 4);
        uint8_t q   = (uint8_t)b->qs[j]; /* cast to unsigned before shifting */
        dst[j]      = d * (float)((int)((q & 0x0Fu) | xh0) - 16);
        dst[j + 16] = d * (float)((int)((q >>  4  ) | xh1) - 16);
    }
}

static void dequant_block_q8_0(const q8_0_block_t *b, float *dst) {
    float d = f16_to_f32(b->d);
    int i;
    for (i = 0; i < 32; i++) dst[i] = d * (float)b->qs[i];
}

static void dequant_block_q4_k(const q4_k_block_t *b, float *dst) {
    float d    = f16_to_f32(b->d);
    float dmin = f16_to_f32(b->dmin);
    int sub, k;

    for (sub = 0; sub < 8; sub++) {
        uint8_t sc, mn;
        q4k_get_scale_min(sub, b->scales, &sc, &mn);
        float db = d    * (float)sc;
        float mb = dmin * (float)mn;

        /* Pairs of sub-blocks share the same 32-byte qs chunk:
         *   sub 0,1 → qs[  0.. 31]   sub 2,3 → qs[ 32.. 63]
         *   sub 4,5 → qs[ 64.. 95]   sub 6,7 → qs[ 96..127]
         * Even sub → lower nibble (shift 0); odd sub → upper nibble (shift 4).
         * Matches llama.cpp dequantize_row_q4_K (64-value inner loop). */
        const uint8_t *q = b->qs + (sub / 2) * 32;
        int shift = (sub & 1) ? 4 : 0;
        for (k = 0; k < 32; k++) {
            dst[sub * 32 + k] = db * (float)((q[k] >> shift) & 0xFu) - mb;
        }
    }
}

static void dequant_block_q6_k(const q6_k_block_t *b, float *dst) {
    float d = f16_to_f32(b->d);
    int i;

    /*
     * Q6_K output ordering — derived from llama.cpp dequantize_row_q6_K.
     * The 256 outputs are arranged in 8 groups of 32 (g8 = i/32, j32 = i%32):
     *
     * ql (128 bytes):
     *   g8  0,1 → bytes   0-31,  32-63  lower nibble (& 0xF)
     *   g8  2,3 → bytes   0-31,  32-63  upper nibble (>> 4)
     *   g8  4,5 → bytes  64-95,  96-127 lower nibble
     *   g8  6,7 → bytes  64-95,  96-127 upper nibble
     *   Compact: ql_idx = (g8<4 ? 0 : 64) + (g8&1)*32 + j32
     *            ql_shift = (g8&2) ? 4 : 0
     *
     * qh (64 bytes): 2-bit groups, two bit-pairs per byte
     *   g8  0-3 → qh[ 0..31], bit-pair (g8%4)*2
     *   g8  4-7 → qh[32..63], bit-pair (g8%4)*2
     *   Compact: qh_idx = (g8<4 ? 0 : 32) + j32
     *            qh_shift = (g8 & 3) * 2
     *
     * scales: 16 int8 scale values, one per 16 outputs → scales[i/16]
     */
    for (i = 0; i < 256; i++) {
        int     g8     = i / 32;
        int     j32    = i % 32;
        int     ql_idx = (g8 < 4 ? 0 : 64) + (g8 & 1) * 32 + j32;
        int     ql_sh  = (g8 & 2) ? 4 : 0;
        uint8_t lo     = (b->ql[ql_idx] >> ql_sh) & 0xFu;
        int     qh_idx = (g8 < 4 ? 0 : 32) + j32;
        int     qh_sh  = (g8 & 3) * 2;
        uint8_t hi     = (b->qh[qh_idx] >> qh_sh) & 0x3u;
        int     q      = (int)(lo | ((unsigned)hi << 4)) - 32;
        dst[i] = d * (float)b->scales[i / 16] * (float)q;
    }
}

/* =========================================================================
 * cmol_dequant_row
 *
 * Public entry point: dequantise `n` values from a packed quantised row.
 * `n` must be a multiple of the format's block size.
 * ====================================================================== */

void cmol_dequant_row(const void *src, float *dst, int n, cmol_dtype_t dtype) {
    if (!src || !dst || n <= 0) return;

    switch (dtype) {

    case CMOL_DTYPE_F32: {
        memcpy(dst, src, (size_t)n * sizeof(float));
        break;
    }

    case CMOL_DTYPE_F16: {
        const uint16_t *s = (const uint16_t *)src;
        int i;
        for (i = 0; i < n; i++) dst[i] = f16_to_f32(s[i]);
        break;
    }

    case CMOL_DTYPE_Q5_0: {
        const q5_0_block_t *b = (const q5_0_block_t *)src;
        int bi, nb = n / 32;
        for (bi = 0; bi < nb; bi++) dequant_block_q5_0(&b[bi], dst + bi * 32);
        break;
    }

    case CMOL_DTYPE_Q8_0: {
        const q8_0_block_t *b = (const q8_0_block_t *)src;
        int bi, nb = n / 32;
        for (bi = 0; bi < nb; bi++) dequant_block_q8_0(&b[bi], dst + bi * 32);
        break;
    }

    case CMOL_DTYPE_Q4_K: {
        const q4_k_block_t *b = (const q4_k_block_t *)src;
        int bi, nb = n / 256;
        for (bi = 0; bi < nb; bi++) dequant_block_q4_k(&b[bi], dst + bi * 256);
        break;
    }

    case CMOL_DTYPE_Q6_K: {
        const q6_k_block_t *b = (const q6_k_block_t *)src;
        int bi, nb = n / 256;
        for (bi = 0; bi < nb; bi++) dequant_block_q6_k(&b[bi], dst + bi * 256);
        break;
    }

    default:
        break;
    }
}

/* =========================================================================
 * Block-level dispatch helpers (used by all matmul kernels)
 *
 * Returns the block size in values and populates `bsz` with the block
 * size in bytes.  Returns 0 for unknown types.
 * ====================================================================== */

static inline int block_params(cmol_dtype_t dtype, size_t *bsz) {
    switch (dtype) {
    case CMOL_DTYPE_F32:  *bsz = sizeof(float);          return 1;
    case CMOL_DTYPE_F16:  *bsz = sizeof(uint16_t);       return 1;
    case CMOL_DTYPE_Q5_0: *bsz = sizeof(q5_0_block_t);   return 32;
    case CMOL_DTYPE_Q8_0: *bsz = sizeof(q8_0_block_t);   return 32;
    case CMOL_DTYPE_Q4_K: *bsz = sizeof(q4_k_block_t);   return 256;
    case CMOL_DTYPE_Q6_K: *bsz = sizeof(q6_k_block_t);   return 256;
    default:              *bsz = 0;                       return 0;
    }
}

/* The formats that the integer kernels handle. */
static inline int is_quantised(cmol_dtype_t dtype) {
    return dtype == CMOL_DTYPE_Q5_0 || dtype == CMOL_DTYPE_Q8_0 ||
           dtype == CMOL_DTYPE_Q4_K || dtype == CMOL_DTYPE_Q6_K;
}

/* Dequantise one block at address `blk` of `dtype` into `tmp`.
 * Assumes `blk` is correctly aligned (it comes from the GGUF mmap). */
static inline void dequant_block(const void *blk, float *tmp, cmol_dtype_t dtype) {
    switch (dtype) {
    case CMOL_DTYPE_Q5_0: dequant_block_q5_0((const q5_0_block_t *)blk, tmp); break;
    case CMOL_DTYPE_Q8_0: dequant_block_q8_0((const q8_0_block_t *)blk, tmp); break;
    case CMOL_DTYPE_Q4_K: dequant_block_q4_k((const q4_k_block_t *)blk, tmp); break;
    case CMOL_DTYPE_Q6_K: dequant_block_q6_k((const q6_k_block_t *)blk, tmp); break;
    default: break;
    }
}

/* =========================================================================
 * Scalar matmul
 *
 *   out[m × n] = A[m × k]  ·  B[k × n]
 *
 * A is a quantised weight matrix (row-major, packed blocks).
 * B is a float32 activation matrix (row-major: B[ki][ni] = B[ki*n + ni]).
 *
 * Processed one block of A at a time — no k-sized scratch buffer on the
 * heap; the local `tmp[256]` covers the largest block size.
 * ====================================================================== */

void cmol_matmul_scalar(float *out, const void *a, const float *b,
                         int m, int k, int n, cmol_dtype_t dtype) {
    size_t bsz;
    int    bs = block_params(dtype, &bsz);
    if (!bs) return;

    const uint8_t *abytes   = (const uint8_t *)a;
    size_t         row_bytes = (size_t)(k / bs) * bsz;
    float          tmp[256]; /* max block size */
    int mi, ni, bi;

    for (mi = 0; mi < m; mi++) {
        const uint8_t *row_a = abytes + (size_t)mi * row_bytes;

        for (ni = 0; ni < n; ni++) {
            float acc = 0.0f;

            if (dtype == CMOL_DTYPE_F32) {
                const float *af = (const float *)row_a;
                int ki;
                for (ki = 0; ki < k; ki++) acc += af[ki] * b[ki * n + ni];

            } else if (dtype == CMOL_DTYPE_F16) {
                const uint16_t *ah = (const uint16_t *)row_a;
                int ki;
                for (ki = 0; ki < k; ki++)
                    acc += f16_to_f32(ah[ki]) * b[ki * n + ni];

            } else {
                int nb = k / bs;
                for (bi = 0; bi < nb; bi++) {
                    int   base = bi * bs;
                    int   j;
                    dequant_block(row_a + (size_t)bi * bsz, tmp, dtype);
                    for (j = 0; j < bs; j++)
                        acc += tmp[j] * b[(base + j) * n + ni];
                }
            }

            out[mi * n + ni] = acc;
        }
    }
}

/* =========================================================================
 * Portable integer matmul (quantised weights, n == 1)
 *
 * For CPUs without a SIMD kernel, where dequantising every weight to float is
 * the bottleneck.  Same scheme as the NEON integer kernels: quantise the
 * activation to int8 once per call, then take integer dot products.
 *
 * Every format is unpacked four weights at a time into a 32-bit word of
 * unsigned bytes; the bias that makes them unsigned is removed afterwards
 * through act->sums.  int_dot4 is the only operation with an ARMv6 version.
 * Assumes little-endian, like the rest of the GGUF code.
 * ====================================================================== */

/* Activation values per pass and token; multiples of 256.  Four tokens at once
 * get fewer, to save stack: 2.25 bytes per value and token. */
#define INT_CHUNK  2048
#define INT_CHUNK4 1024

/* N tokens, interleaved: q holds 4 values of each token in turn. */
typedef struct {
    float   *d;     /* scale per 32 (Q5_0/Q8_0) or 256 values */
    int16_t *sums;  /* sum of each 16 values                  */
    int16_t *q;     /* int8 range; order within 4: INT_SLOT   */
} int_act_t;

/* The row functions are written for N tokens and compiled for 1 and 4. */
#if defined(__GNUC__)
#  define INT_ROW static inline __attribute__((always_inline))
#else
#  define INT_ROW static inline
#endif
#define EACH_TOKEN(t, N) for (t = 0; t < (N); t++)

static inline uint32_t int_load32(const void *p) {
    uint32_t w;
    memcpy(&w, p, sizeof w);
    return w;
}

#if defined(__ARM_FEATURE_SIMD32) && defined(__GNUC__)

#define INT_KERNEL_NAME "int-smlad"
#define INT_MATMUL4 cmol_matmul4_int /* half the instructions per value */
/* ARM11 has no hardware prefetcher: ~25% less time on a Pi Zero, flat from 96
 * to 256 bytes ahead.  Gains nothing, or slows things down, on an Apple M1. */
#define INT_PREFETCH(p) __builtin_prefetch((const char *)(p) + 128)
/* Stored as 0,2,1,3 so each word pairs up with alternate bytes of v. */
#define INT_SLOT(j) (((j) & ~3) | (((j) & 1) << 1) | (((j) >> 1) & 1))

/* Inline asm: GCC only gained __smlad() long after __ARM_FEATURE_SIMD32. */
static inline int32_t int_smlad(int32_t acc, uint32_t a, uint32_t b) {
    int32_t r;
    __asm__("smlad %0, %1, %2, %3" : "=r"(r) : "r"(a), "r"(b), "r"(acc));
    return r;
}

static inline int32_t int_dot4(int32_t acc, uint32_t v, const int16_t *x) {
    acc = int_smlad(acc, v        & 0x00FF00FFu, int_load32(x));
    return int_smlad(acc, (v >> 8) & 0x00FF00FFu, int_load32(x + 2));
}

#else

#define INT_KERNEL_NAME "int"
#define INT_MATMUL4 NULL /* compilers vectorise the code for one token better */
#define INT_PREFETCH(p) ((void)0)
#define INT_SLOT(j) (j)

static inline int32_t int_dot4(int32_t acc, uint32_t v, const int16_t *x) {
    return acc + (int32_t)( v        & 0xFFu) * x[0]
               + (int32_t)((v >>  8) & 0xFFu) * x[1]
               + (int32_t)((v >> 16) & 0xFFu) * x[2]
               + (int32_t)( v >> 24         ) * x[3];
}

#endif

/* Quantise token t of N. */
static void int_quantise_act(const int_act_t *act, const float *x, int len, int bs,
                             int t, int N) {
    int i, j;
    for (i = 0; i < len; i += bs) {
        float amax = 0.0f, inv;
        for (j = 0; j < bs; j++) {
            float v = x[i + j] < 0.0f ? -x[i + j] : x[i + j];
            if (v > amax) amax = v;
        }
        inv = amax > 0.0f ? 127.0f / amax : 0.0f;
        act->d[i / bs * N + t] = amax / 127.0f;
        for (j = 0; j < bs; j++) {
            float v = x[i + j] * inv;
            act->q[(i + (j & ~3)) * N + 4 * t + INT_SLOT(j & 3)] =
                (int16_t)(v + (v < 0.0f ? -0.5f : 0.5f));
        }
    }
    for (i = 0; i < len; i += 16) {
        int32_t s = 0;
        for (j = 0; j < 16; j++) s += act->q[(i + (j & ~3)) * N + 4 * t + (j & 3)];
        act->sums[i / 16 * N + t] = (int16_t)s;
    }
}

INT_ROW void int_row_q8_0(const q8_0_block_t *w, const int_act_t *act, int nb,
                          float *acc, const int N) {
    const int16_t *x = act->q, *sums = act->sums;
    int i, j, t;
    for (i = 0; i < nb; i++, x += 32 * N, sums += 2 * N) {
        int32_t s[4] = { 0 };
        float   d    = f16_to_f32(w[i].d);
        INT_PREFETCH(w + i);
        for (j = 0; j < 32; j += 4) {
            uint32_t v = int_load32(w[i].qs + j) ^ 0x80808080u;
            EACH_TOKEN(t, N) s[t] = int_dot4(s[t], v, x + j * N + 4 * t);
        }
        EACH_TOKEN(t, N) {
            s[t]   -= 128 * (sums[t] + sums[N + t]);
            acc[t] += d * act->d[i * N + t] * (float)s[t];
        }
    }
}

INT_ROW void int_row_q5_0(const q5_0_block_t *w, const int_act_t *act, int nb,
                          float *acc, const int N) {
    /* four bits -> bit 4 of four bytes */
    static const uint32_t bit4[16] = {
        0x00000000u, 0x00000010u, 0x00001000u, 0x00001010u,
        0x00100000u, 0x00100010u, 0x00101000u, 0x00101010u,
        0x10000000u, 0x10000010u, 0x10001000u, 0x10001010u,
        0x10100000u, 0x10100010u, 0x10101000u, 0x10101010u,
    };
    const int16_t *x = act->q, *sums = act->sums;
    int i, j, t;
    for (i = 0; i < nb; i++, x += 32 * N, sums += 2 * N) {
        uint32_t qh   = int_load32(w[i].qh);
        int32_t  s[4] = { 0 };
        float    d    = f16_to_f32(w[i].d);
        INT_PREFETCH(w + i);
        for (j = 0; j < 16; j += 4, qh >>= 4) {
            uint32_t q  = int_load32(w[i].qs + j);
            uint32_t lo = ( q       & 0x0F0F0F0Fu) | bit4[ qh        & 15u];
            uint32_t hi = ((q >> 4) & 0x0F0F0F0Fu) | bit4[(qh >> 16) & 15u];
            EACH_TOKEN(t, N) s[t] = int_dot4(s[t], lo, x + j * N + 4 * t);
            EACH_TOKEN(t, N) s[t] = int_dot4(s[t], hi, x + (j + 16) * N + 4 * t);
        }
        EACH_TOKEN(t, N) {
            s[t]   -= 16 * (sums[t] + sums[N + t]);
            acc[t] += d * act->d[i * N + t] * (float)s[t];
        }
    }
}

INT_ROW void int_row_q4_k(const q4_k_block_t *w, const int_act_t *act, int nb,
                          float *acc, const int N) {
    const int16_t *x = act->q, *sums = act->sums;
    int i, p, j, t;
    for (i = 0; i < nb; i++) {
        int32_t dot[4] = { 0 }, mins[4] = { 0 };
        float   d = f16_to_f32(w[i].d), dmin = f16_to_f32(w[i].dmin);
        for (p = 0; p < 4; p++, x += 64 * N, sums += 4 * N) {
            const uint8_t *qs = w[i].qs + p * 32;
            int32_t lo[4] = { 0 }, hi[4] = { 0 };
            uint8_t sc0, mn0, sc1, mn1;
            INT_PREFETCH(qs);
            q4k_get_scale_min(2 * p,     w[i].scales, &sc0, &mn0);
            q4k_get_scale_min(2 * p + 1, w[i].scales, &sc1, &mn1);
            for (j = 0; j < 32; j += 4) {
                uint32_t q  = int_load32(qs + j);
                uint32_t v0 = q & 0x0F0F0F0Fu, v1 = (q >> 4) & 0x0F0F0F0Fu;
                EACH_TOKEN(t, N) lo[t] = int_dot4(lo[t], v0, x + j * N + 4 * t);
                EACH_TOKEN(t, N) hi[t] = int_dot4(hi[t], v1, x + (j + 32) * N + 4 * t);
            }
            EACH_TOKEN(t, N) {
                dot[t]  += lo[t] * sc0 + hi[t] * sc1;
                mins[t] += (sums[t]         + sums[N + t])     * mn0
                         + (sums[2 * N + t] + sums[3 * N + t]) * mn1;
            }
        }
        EACH_TOKEN(t, N)
            acc[t] += act->d[i * N + t] * (d * (float)dot[t] - dmin * (float)mins[t]);
    }
}

INT_ROW void int_row_q6_k(const q6_k_block_t *w, const int_act_t *act, int nb,
                          float *acc, const int N) {
    const uint32_t m4 = 0x0F0F0F0Fu, m2 = 0x30303030u;
    const int16_t *x = act->q, *sums = act->sums;
    int i, g, j, t;
    for (i = 0; i < nb; i++, x += 256 * N, sums += 16 * N) {
        int32_t dot[4] = { 0 };
        float   d = f16_to_f32(w[i].d);
        /* 4 groups of 16 columns; each column holds 4 values (see dequant). */
        for (g = 0; g < 4; g++) {
            const uint8_t *ql = w[i].ql + (g >> 1) * 64 + (g & 1) * 16;
            const uint8_t *qh = w[i].qh + g * 16;
            int            s0 = (g >> 1) * 8 + (g & 1);  /* first 16-value run */
            const int16_t *xg = x + s0 * 16 * N;
            const int16_t *sm = sums + s0 * N;
            const int8_t  *sc = w[i].scales + s0;
            int32_t        s[4][4] = { { 0 } };
            INT_PREFETCH(ql);
            INT_PREFETCH(ql + 32);
            INT_PREFETCH(qh);
            for (j = 0; j < 16; j += 4) {
                uint32_t l0 = int_load32(ql + j), l1 = int_load32(ql + j + 32);
                uint32_t h  = int_load32(qh + j);
                uint32_t v0 = ( l0       & m4) | ((h << 4) & m2);
                uint32_t v1 = ( l1       & m4) | ((h << 2) & m2);
                uint32_t v2 = ((l0 >> 4) & m4) | ( h       & m2);
                uint32_t v3 = ((l1 >> 4) & m4) | ((h >> 2) & m2);
                EACH_TOKEN(t, N) s[0][t] = int_dot4(s[0][t], v0, xg + (j)      * N + 4 * t);
                EACH_TOKEN(t, N) s[1][t] = int_dot4(s[1][t], v1, xg + (j + 32) * N + 4 * t);
                EACH_TOKEN(t, N) s[2][t] = int_dot4(s[2][t], v2, xg + (j + 64) * N + 4 * t);
                EACH_TOKEN(t, N) s[3][t] = int_dot4(s[3][t], v3, xg + (j + 96) * N + 4 * t);
            }
            for (j = 0; j < 4; j++)
                EACH_TOKEN(t, N)
                    dot[t] += sc[2 * j] * (s[j][t] - 32 * sm[2 * j * N + t]);
        }
        EACH_TOKEN(t, N) acc[t] += act->d[i * N + t] * d * (float)dot[t];
    }
}

INT_ROW void int_matmul(float *out, int stride, const void *a, const float *b,
                        int m, int k, cmol_dtype_t dtype, const int_act_t *act,
                        int chunk, const int N) {
    size_t bsz;
    int    bs        = block_params(dtype, &bsz), used = k - k % bs, k0, mi, t;
    size_t row_bytes = (size_t)(k / bs) * bsz;

    EACH_TOKEN(t, N)
        for (mi = 0; mi < m; mi++) out[(size_t)t * stride + mi] = 0.0f;

    for (k0 = 0; k0 < used; k0 += chunk) {
        int            len = used - k0 < chunk ? used - k0 : chunk;
        int            nb  = len / bs;
        const uint8_t *w   = (const uint8_t *)a + (size_t)(k0 / bs) * bsz;

        EACH_TOKEN(t, N)
            int_quantise_act(act, b + (size_t)t * k + k0, len, bs, t, N);
        for (mi = 0; mi < m; mi++, w += row_bytes) {
            float acc[4] = { 0.0f };
            switch (dtype) {
            case CMOL_DTYPE_Q5_0: int_row_q5_0((const q5_0_block_t *)w, act, nb, acc, N); break;
            case CMOL_DTYPE_Q8_0: int_row_q8_0((const q8_0_block_t *)w, act, nb, acc, N); break;
            case CMOL_DTYPE_Q4_K: int_row_q4_k((const q4_k_block_t *)w, act, nb, acc, N); break;
            case CMOL_DTYPE_Q6_K: int_row_q6_k((const q6_k_block_t *)w, act, nb, acc, N); break;
            default: break;
            }
            EACH_TOKEN(t, N) out[(size_t)t * stride + mi] += acc[t];
        }
    }
}

void cmol_matmul_int(float *out, const void *a, const float *b,
                      int m, int k, int n, cmol_dtype_t dtype) {
    float     d[INT_CHUNK / 32];
    int16_t   sums[INT_CHUNK / 16], q[INT_CHUNK];
    int_act_t act;
    act.d = d; act.sums = sums; act.q = q;
    if (n != 1 || !is_quantised(dtype)) cmol_matmul_scalar(out, a, b, m, k, n, dtype);
    else int_matmul(out, m, a, b, m, k, dtype, &act, INT_CHUNK, 1);
}

void cmol_matmul4_int(float *out, int stride, const void *a, const float *b,
                       int m, int k, cmol_dtype_t dtype) {
    float     d[4 * INT_CHUNK4 / 32];
    int16_t   sums[4 * INT_CHUNK4 / 16], q[4 * INT_CHUNK4];
    int_act_t act;
    act.d = d; act.sums = sums; act.q = q;
    int_matmul(out, stride, a, b, m, k, dtype, &act, INT_CHUNK4, 4);
}

/* =========================================================================
 * AVX2 matmul  (x86-64, compiled with target("avx2,fma"))
 *
 * Dequantises one block at a time into a 256-element float buffer, then
 * accumulates the dot product using 256-bit FMA instructions (8 f32/cycle).
 *
 * For n == 1 (the common autoregressive inference case) B is loaded with
 * a contiguous 256-bit load; for n > 1 we scalar-gather into a small
 * local array to keep the inner loop clean.
 * ====================================================================== */

#if defined(__x86_64__) || defined(_M_X64)

/* Horizontal sum of a __m256 */
static __attribute__((target("avx,avx2"))) inline float hsum_m256(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s  = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
}

__attribute__((target("avx2,fma")))
void cmol_matmul_avx2(float *out, const void *a, const float *b,
                       int m, int k, int n, cmol_dtype_t dtype) {
    size_t bsz;
    int    bs = block_params(dtype, &bsz);
    if (!bs) return;

    const uint8_t *abytes   = (const uint8_t *)a;
    size_t         row_bytes = (size_t)(k / bs) * bsz;
    float          tmp[256];
    int mi, ni, bi;

    for (mi = 0; mi < m; mi++) {
        const uint8_t *row_a = abytes + (size_t)mi * row_bytes;

        for (ni = 0; ni < n; ni++) {
            __m256 acc = _mm256_setzero_ps();

            if (dtype == CMOL_DTYPE_F32) {
                /* F32: pure AVX2 dot product, 8 floats/iter */
                const float *af = (const float *)row_a;
                int ki;
                for (ki = 0; ki + 7 < k; ki += 8) {
                    __m256 av = _mm256_loadu_ps(af + ki);
                    __m256 bv = (n == 1)
                        ? _mm256_loadu_ps(b + ki)
                        : _mm256_set_ps(b[(ki+7)*n+ni], b[(ki+6)*n+ni],
                                        b[(ki+5)*n+ni], b[(ki+4)*n+ni],
                                        b[(ki+3)*n+ni], b[(ki+2)*n+ni],
                                        b[(ki+1)*n+ni], b[(ki+0)*n+ni]);
                    acc = _mm256_fmadd_ps(av, bv, acc);
                }
                float tail = hsum_m256(acc);
                /* scalar tail for k not a multiple of 8 */
                for (; ki < k; ki++) tail += af[ki] * b[ki * n + ni];
                out[mi * n + ni] = tail;
                continue; /* next ni */

            } else if (dtype == CMOL_DTYPE_F16) {
                /* F16: scalar path — rarely a bottleneck */
                const uint16_t *ah = (const uint16_t *)row_a;
                float s = 0.0f;
                int ki;
                for (ki = 0; ki < k; ki++)
                    s += f16_to_f32(ah[ki]) * b[ki * n + ni];
                out[mi * n + ni] = s;
                continue;
            }

            /* Quantised path: dequant one block, AVX2 dot product */
            int nb = k / bs;
            for (bi = 0; bi < nb; bi++) {
                int base = bi * bs;
                int j;
                dequant_block(row_a + (size_t)bi * bsz, tmp, dtype);

                for (j = 0; j + 7 < bs; j += 8) {
                    __m256 av = _mm256_loadu_ps(tmp + j);
                    __m256 bv;
                    if (n == 1) {
                        bv = _mm256_loadu_ps(b + base + j);
                    } else {
                        bv = _mm256_set_ps(
                            b[(base+j+7)*n+ni], b[(base+j+6)*n+ni],
                            b[(base+j+5)*n+ni], b[(base+j+4)*n+ni],
                            b[(base+j+3)*n+ni], b[(base+j+2)*n+ni],
                            b[(base+j+1)*n+ni], b[(base+j+0)*n+ni]);
                    }
                    acc = _mm256_fmadd_ps(av, bv, acc);
                }
                /* tail for bs not a multiple of 8 (Q8_0: bs=32, always ×8) */
                for (; j < bs; j++)
                    acc = _mm256_add_ps(acc,
                          _mm256_set1_ps(tmp[j] * b[(base+j)*n+ni]));
            }

            out[mi * n + ni] = hsum_m256(acc);
        }
    }
}

/* =========================================================================
 * AVX-512 matmul  (x86-64, target("avx512f"))
 *
 * Same structure as AVX2 but uses 512-bit ZMM registers (16 f32/cycle).
 * ====================================================================== */

__attribute__((target("avx512f")))
void cmol_matmul_avx512(float *out, const void *a, const float *b,
                          int m, int k, int n, cmol_dtype_t dtype) {
    size_t bsz;
    int    bs = block_params(dtype, &bsz);
    if (!bs) return;

    const uint8_t *abytes   = (const uint8_t *)a;
    size_t         row_bytes = (size_t)(k / bs) * bsz;
    float          tmp[256];
    int mi, ni, bi;

    for (mi = 0; mi < m; mi++) {
        const uint8_t *row_a = abytes + (size_t)mi * row_bytes;

        for (ni = 0; ni < n; ni++) {
            __m512 acc = _mm512_setzero_ps();

            if (dtype == CMOL_DTYPE_F32) {
                const float *af = (const float *)row_a;
                int ki;
                for (ki = 0; ki + 15 < k; ki += 16) {
                    __m512 av = _mm512_loadu_ps(af + ki);
                    __m512 bv;
                    if (n == 1) {
                        bv = _mm512_loadu_ps(b + ki);
                    } else {
                        float vals[16];
                        int jj;
                        for (jj = 0; jj < 16; jj++) vals[jj] = b[(ki+jj)*n+ni];
                        bv = _mm512_loadu_ps(vals);
                    }
                    acc = _mm512_fmadd_ps(av, bv, acc);
                }
                float tail = _mm512_reduce_add_ps(acc);
                for (; ki < k; ki++) tail += af[ki] * b[ki * n + ni];
                out[mi * n + ni] = tail;
                continue;

            } else if (dtype == CMOL_DTYPE_F16) {
                const uint16_t *ah = (const uint16_t *)row_a;
                float s = 0.0f;
                int ki;
                for (ki = 0; ki < k; ki++)
                    s += f16_to_f32(ah[ki]) * b[ki * n + ni];
                out[mi * n + ni] = s;
                continue;
            }

            int nb = k / bs;
            for (bi = 0; bi < nb; bi++) {
                int base = bi * bs;
                int j;
                dequant_block(row_a + (size_t)bi * bsz, tmp, dtype);

                for (j = 0; j + 15 < bs; j += 16) {
                    __m512 av = _mm512_loadu_ps(tmp + j);
                    __m512 bv;
                    if (n == 1) {
                        bv = _mm512_loadu_ps(b + base + j);
                    } else {
                        float vals[16];
                        int jj;
                        for (jj = 0; jj < 16; jj++)
                            vals[jj] = b[(base+j+jj)*n+ni];
                        bv = _mm512_loadu_ps(vals);
                    }
                    acc = _mm512_fmadd_ps(av, bv, acc);
                }
                /* tail (Q8_0 bs=32: 32/16=2 iterations, no tail) */
                for (; j < bs; j++)
                    acc = _mm512_add_ps(acc,
                          _mm512_set1_ps(tmp[j] * b[(base+j)*n+ni]));
            }

            out[mi * n + ni] = _mm512_reduce_add_ps(acc);
        }
    }
}

#endif /* x86_64 */

/* =========================================================================
 * NEON matmul  (AArch64 always; ARMv7 when compiled with -mfpu=neon)
 *
 * 4 × float32 lanes.  Same block-at-a-time structure as AVX2.
 * ====================================================================== */

#if defined(__ARM_NEON) || defined(__aarch64__)

static void matmul_neon_f32(float *out, const void *a, const float *b,
                            int m, int k, int n, cmol_dtype_t dtype) {
    size_t bsz;
    int    bs = block_params(dtype, &bsz);
    if (!bs) return;

    const uint8_t *abytes   = (const uint8_t *)a;
    size_t         row_bytes = (size_t)(k / bs) * bsz;
    float          tmp[256];
    int mi, ni, bi;

    for (mi = 0; mi < m; mi++) {
        const uint8_t *row_a = abytes + (size_t)mi * row_bytes;

        for (ni = 0; ni < n; ni++) {
            float32x4_t acc = vdupq_n_f32(0.0f);

            if (dtype == CMOL_DTYPE_F32) {
                const float *af = (const float *)row_a;
                int ki;
                for (ki = 0; ki + 3 < k; ki += 4) {
                    float32x4_t av = vld1q_f32(af + ki);
                    float32x4_t bv;
                    if (n == 1) {
                        bv = vld1q_f32(b + ki);
                    } else {
                        float vals[4] = {
                            b[(ki+0)*n+ni], b[(ki+1)*n+ni],
                            b[(ki+2)*n+ni], b[(ki+3)*n+ni]
                        };
                        bv = vld1q_f32(vals);
                    }
                    acc = vmlaq_f32(acc, av, bv);
                }
                /* horizontal sum */
                float32x2_t lo = vget_low_f32(acc);
                float32x2_t hi = vget_high_f32(acc);
                float32x2_t s  = vadd_f32(lo, hi);
                float tail = vget_lane_f32(vpadd_f32(s, s), 0);
                for (; ki < k; ki++) tail += af[ki] * b[ki * n + ni];
                out[mi * n + ni] = tail;
                continue;

            } else if (dtype == CMOL_DTYPE_F16) {
                const uint16_t *ah = (const uint16_t *)row_a;
                float s = 0.0f;
                int ki;
                for (ki = 0; ki < k; ki++)
                    s += f16_to_f32(ah[ki]) * b[ki * n + ni];
                out[mi * n + ni] = s;
                continue;
            }

            int nb = k / bs;
            for (bi = 0; bi < nb; bi++) {
                int base = bi * bs;
                int j;
                dequant_block(row_a + (size_t)bi * bsz, tmp, dtype);

                for (j = 0; j + 3 < bs; j += 4) {
                    float32x4_t av = vld1q_f32(tmp + j);
                    float32x4_t bv;
                    if (n == 1) {
                        bv = vld1q_f32(b + base + j);
                    } else {
                        float vals[4] = {
                            b[(base+j+0)*n+ni], b[(base+j+1)*n+ni],
                            b[(base+j+2)*n+ni], b[(base+j+3)*n+ni]
                        };
                        bv = vld1q_f32(vals);
                    }
                    acc = vmlaq_f32(acc, av, bv);
                }
                /* tail (Q8_0 bs=32, Q4_K/Q6_K bs=256: all multiples of 4) */
                for (; j < bs; j++)
                    acc = vaddq_f32(acc,
                          vdupq_n_f32(tmp[j] * b[(base+j)*n+ni]));
            }

            {
                float32x2_t lo = vget_low_f32(acc);
                float32x2_t hi = vget_high_f32(acc);
                float32x2_t s  = vadd_f32(lo, hi);
                out[mi * n + ni] = vget_lane_f32(vpadd_f32(s, s), 0);
            }
        }
    }
}

/* =========================================================================
 * NEON integer matmul (quantised weights, n == 1)
 *
 * Same scheme as llama.cpp: the activation vector is quantised to int8 once
 * per call, then every weight row is an int8 dot product.  The activation is
 * processed in chunks so its buffer stays small and on the stack.
 *
 * The row functions come from one macro body: with and without SDOT, which needs
 * a per-function target attribute, and for N = 1 or 4 tokens at once.  Four
 * tokens share the unpacking of the weights.
 * ====================================================================== */

/* Activation values per pass; multiple of 256.  Rows longer than this are read
 * in several passes with gaps, which is slow (~20% on Qwen3-1.7B).  The buffer
 * takes 1.25 bytes of stack per value. */
#if defined(CMOL_NEON_CHUNK)
#  define NEON_CHUNK CMOL_NEON_CHUNK
#elif defined(__aarch64__)
#  define NEON_CHUNK 8192
#else
#  define NEON_CHUNK 2048
#endif
/* The same for four tokens at once, per token. */
#define NEON_CHUNK4 (NEON_CHUNK > 2048 ? NEON_CHUNK / 2 : NEON_CHUNK)
typedef char chk_neon_chunk[(NEON_CHUNK > 0 && NEON_CHUNK % 256 == 0 &&
                             NEON_CHUNK4 % 256 == 0) ? 1 : -1];

typedef struct {
    float   *d;     /* scale per 32 (Q5_0/Q8_0) or 256 values */
    int16_t *sums;  /* sum of each 16 values (Q4_K/Q6_K only) */
    int8_t  *q;
} neon_act_t;

static inline int32_t neon_hsum_s32(int32x4_t v) {
#if defined(__aarch64__)
    return vaddvq_s32(v);
#else
    int32x2_t s = vadd_s32(vget_low_s32(v), vget_high_s32(v));
    return vget_lane_s32(vpadd_s32(s, s), 0);
#endif
}

/* Sums of 16 values -> sums of 32. */
static inline int16x8_t neon_pair_sums(const int16_t *sums) {
    return vcombine_s16(vpadd_s16(vld1_s16(sums),     vld1_s16(sums + 4)),
                        vpadd_s16(vld1_s16(sums + 8), vld1_s16(sums + 12)));
}

/* Sum of a[i] * sums[i] over 16 values. */
static inline int32_t neon_dot_s8_s16(int8x16_t a, const int16_t *sums) {
    int16x8_t lo = vmovl_s8(vget_low_s8(a)), hi = vmovl_s8(vget_high_s8(a));
    int16x8_t s0 = vld1q_s16(sums), s1 = vld1q_s16(sums + 8);
    int32x4_t t  = vmull_s16(vget_low_s16(lo), vget_low_s16(s0));
    t = vmlal_s16(t, vget_high_s16(lo), vget_high_s16(s0));
    t = vmlal_s16(t, vget_low_s16(hi),  vget_low_s16(s1));
    t = vmlal_s16(t, vget_high_s16(hi), vget_high_s16(s1));
    return neon_hsum_s32(t);
}

static inline float neon_hsum_f32(float32x4_t v) {
    float32x2_t s = vadd_f32(vget_low_f32(v), vget_high_f32(v));
    return vget_lane_f32(vpadd_f32(s, s), 0);
}

static inline float neon_f16(uint16_t h) {
#if defined(__aarch64__)
    return vgetq_lane_f32(vcvt_f32_f16(vreinterpret_f16_u16(vdup_n_u16(h))), 0);
#else
    return f16_to_f32(h);
#endif
}

static inline int32x4_t neon_round_s32(float32x4_t v) {
#if defined(__aarch64__)
    return vcvtnq_s32_f32(v);
#else
    uint32x4_t  sign = vandq_u32(vreinterpretq_u32_f32(v), vdupq_n_u32(0x80000000u));
    float32x4_t half = vreinterpretq_f32_u32(
        vorrq_u32(sign, vreinterpretq_u32_f32(vdupq_n_f32(0.5f))));
    return vcvtq_s32_f32(vaddq_f32(v, half));
#endif
}

/* Quantise `len` floats to int8, one symmetric scale per `bs` values. */
static void neon_quantise_act(const neon_act_t *act, const float *x, int len, int bs) {
    int i, j;
    for (i = 0; i < len; i += bs) {
        float32x4_t mx = vdupq_n_f32(0.0f);
        for (j = 0; j < bs; j += 4)
            mx = vmaxq_f32(mx, vabsq_f32(vld1q_f32(x + i + j)));
        float32x2_t m2   = vmax_f32(vget_low_f32(mx), vget_high_f32(mx));
        float       amax = vget_lane_f32(vpmax_f32(m2, m2), 0);
        float       inv  = amax > 0.0f ? 127.0f / amax : 0.0f;

        act->d[i / bs] = amax / 127.0f;

        for (j = 0; j < bs; j += 16) {
            const float *p  = x + i + j;
            int16x8_t    lo = vcombine_s16(
                vqmovn_s32(neon_round_s32(vmulq_n_f32(vld1q_f32(p),      inv))),
                vqmovn_s32(neon_round_s32(vmulq_n_f32(vld1q_f32(p + 4),  inv))));
            int16x8_t    hi = vcombine_s16(
                vqmovn_s32(neon_round_s32(vmulq_n_f32(vld1q_f32(p + 8),  inv))),
                vqmovn_s32(neon_round_s32(vmulq_n_f32(vld1q_f32(p + 12), inv))));
            int8x16_t    q  = vcombine_s8(vqmovn_s16(lo), vqmovn_s16(hi));

            vst1q_s8(act->q + i + j, q);
            act->sums[(i + j) / 16] =
                (int16_t)neon_hsum_s32(vpaddlq_s16(vpaddlq_s8(q)));
        }
    }
}

/* 16 Q5_0 values: `nib` holds the low 4 bits, b0/b1 the 5th bits.
 * v = (nib | bit << 4) - 16, i.e. subtract 16 only where the bit is clear. */
static inline int8x16_t neon_q5_0_unpack(uint8x16_t nib, uint8_t b0, uint8_t b1) {
    static const uint8_t bits[16] = { 1, 2, 4, 8, 16, 32, 64, 128,
                                      1, 2, 4, 8, 16, 32, 64, 128 };
    uint8x16_t set = vtstq_u8(vcombine_u8(vdup_n_u8(b0), vdup_n_u8(b1)),
                              vld1q_u8(bits));
    return vreinterpretq_s8_u8(vsubq_u8(nib, vbicq_u8(vdupq_n_u8(16), set)));
}

static inline int32x4_t neon_dot_mull(int32x4_t acc, int8x16_t a, int8x16_t b) {
    acc = vpadalq_s16(acc, vmull_s8(vget_low_s8(a),  vget_low_s8(b)));
    return vpadalq_s16(acc, vmull_s8(vget_high_s8(a), vget_high_s8(b)));
}

#define NEON_DEFINE_INT_KERNEL(SUFFIX, TARGET, DOT, N, CHUNK)                  \
                                                                               \
TARGET static void neon_row_q8_0_##SUFFIX(const q8_0_block_t *w,               \
                                const neon_act_t *act, int nb, float *out) {   \
    float32x4_t acc[N];                                                        \
    int i, t;                                                                  \
    EACH_TOKEN(t, N) acc[t] = vdupq_n_f32(0.0f);                               \
    for (i = 0; i < nb; i++) {                                                 \
        int8x16_t w0 = vld1q_s8(w[i].qs), w1 = vld1q_s8(w[i].qs + 16);         \
        float     d  = neon_f16(w[i].d);                                       \
        EACH_TOKEN(t, N) {                                                     \
            const int8_t *x = act[t].q + i * 32;                               \
            int32x4_t s = vdupq_n_s32(0);                                      \
            s = DOT(s, w0, vld1q_s8(x));                                       \
            s = DOT(s, w1, vld1q_s8(x + 16));                                  \
            acc[t] = vmlaq_n_f32(acc[t], vcvtq_f32_s32(s), d * act[t].d[i]);   \
        }                                                                      \
    }                                                                          \
    EACH_TOKEN(t, N) out[t] = neon_hsum_f32(acc[t]);                           \
}                                                                              \
                                                                               \
TARGET static void neon_row_q5_0_##SUFFIX(const q5_0_block_t *w,               \
                                const neon_act_t *act, int nb, float *out) {   \
    const uint8x16_t m4 = vdupq_n_u8(0x0F);                                    \
    float32x4_t acc[N];                                                        \
    int i, t;                                                                  \
    EACH_TOKEN(t, N) acc[t] = vdupq_n_f32(0.0f);                               \
    for (i = 0; i < nb; i++) {                                                 \
        const uint8_t *qh = w[i].qh;                                           \
        uint8x16_t     q  = vreinterpretq_u8_s8(vld1q_s8(w[i].qs));            \
        int8x16_t      w0 = neon_q5_0_unpack(vandq_u8(q, m4),  qh[0], qh[1]);  \
        int8x16_t      w1 = neon_q5_0_unpack(vshrq_n_u8(q, 4), qh[2], qh[3]);  \
        float          d  = neon_f16(w[i].d);                                  \
        EACH_TOKEN(t, N) {                                                     \
            const int8_t *x = act[t].q + i * 32;                               \
            int32x4_t s = vdupq_n_s32(0);                                      \
            s = DOT(s, w0, vld1q_s8(x));                                       \
            s = DOT(s, w1, vld1q_s8(x + 16));                                  \
            acc[t] = vmlaq_n_f32(acc[t], vcvtq_f32_s32(s), d * act[t].d[i]);   \
        }                                                                      \
    }                                                                          \
    EACH_TOKEN(t, N) out[t] = neon_hsum_f32(acc[t]);                           \
}                                                                              \
                                                                               \
TARGET static void neon_row_q4_k_##SUFFIX(const q4_k_block_t *w,               \
                                const neon_act_t *act, int nb, float *out) {   \
    const uint8x16_t m4 = vdupq_n_u8(0x0F);                                    \
    int i, p, t;                                                               \
    EACH_TOKEN(t, N) out[t] = 0.0f;                                            \
    for (i = 0; i < nb; i++) {                                                 \
        int32x4_t dot[N];                                                      \
        uint8_t   sm[16];                                                      \
        int16x8_t mn;                                                          \
        float     d = neon_f16(w[i].d), dmin = neon_f16(w[i].dmin);            \
        q4k_get_scales_mins(w[i].scales, sm);                                  \
        mn = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(sm + 8)));                 \
        EACH_TOKEN(t, N) dot[t] = vdupq_n_s32(0);                              \
        for (p = 0; p < 4; p++) {                                              \
            uint8x16_t q0 = vld1q_u8(w[i].qs + p * 32);                        \
            uint8x16_t q1 = vld1q_u8(w[i].qs + p * 32 + 16);                   \
            int8x16_t  w0 = vreinterpretq_s8_u8(vandq_u8(q0, m4));             \
            int8x16_t  w1 = vreinterpretq_s8_u8(vandq_u8(q1, m4));             \
            int8x16_t  w2 = vreinterpretq_s8_u8(vshrq_n_u8(q0, 4));            \
            int8x16_t  w3 = vreinterpretq_s8_u8(vshrq_n_u8(q1, 4));            \
            EACH_TOKEN(t, N) {                                                 \
                const int8_t *x = act[t].q + i * 256 + p * 64;                 \
                int32x4_t lo = vdupq_n_s32(0), hi = lo;                        \
                lo = DOT(lo, w0, vld1q_s8(x));                                 \
                lo = DOT(lo, w1, vld1q_s8(x + 16));                            \
                hi = DOT(hi, w2, vld1q_s8(x + 32));                            \
                hi = DOT(hi, w3, vld1q_s8(x + 48));                            \
                dot[t] = vmlaq_n_s32(dot[t], lo, sm[2 * p]);                   \
                dot[t] = vmlaq_n_s32(dot[t], hi, sm[2 * p + 1]);               \
            }                                                                  \
        }                                                                      \
        EACH_TOKEN(t, N) {                                                     \
            int16x8_t run = neon_pair_sums(act[t].sums + i * 16);              \
            int32x4_t min = vmull_s16(vget_low_s16(mn), vget_low_s16(run));    \
            min = vmlal_s16(min, vget_high_s16(mn), vget_high_s16(run));       \
            out[t] += act[t].d[i] * (d * (float)neon_hsum_s32(dot[t])          \
                                     - dmin * (float)neon_hsum_s32(min));      \
        }                                                                      \
    }                                                                          \
}                                                                              \
                                                                               \
TARGET static void neon_row_q6_k_##SUFFIX(const q6_k_block_t *w,               \
                                const neon_act_t *act, int nb, float *out) {   \
    const uint8x16_t m4 = vdupq_n_u8(0x0F), m2 = vdupq_n_u8(0x30);             \
    const int32x4_t  z  = vdupq_n_s32(0);                                      \
    int i, h, j, t;                                                            \
    EACH_TOKEN(t, N) out[t] = 0.0f;                                            \
    for (i = 0; i < nb; i++) {                                                 \
        const int8_t *sc = w[i].scales;                                        \
        int8x16_t     scales = vld1q_s8(sc);                                   \
        float         d  = neon_f16(w[i].d);                                   \
        int           at = i * 256;                                            \
        int32x4_t     dot[N];                                                  \
        EACH_TOKEN(t, N) dot[t] = z;                                           \
        /* Each half: 64 ql + 32 qh bytes -> 128 values (see dequant). */      \
        for (h = 0; h < 2; h++) {                                              \
            for (j = 0; j < 2; j++, at += 16, sc++) {                          \
                uint8x16_t qh = vld1q_u8(w[i].qh + h * 32 + j * 16);           \
                uint8x16_t l0 = vld1q_u8(w[i].ql + h * 64 + j * 16);           \
                uint8x16_t l1 = vld1q_u8(w[i].ql + h * 64 + j * 16 + 32);      \
                int8x16_t  w0 = vreinterpretq_s8_u8(vorrq_u8(                  \
                    vandq_u8(l0, m4), vandq_u8(vshlq_n_u8(qh, 4), m2)));       \
                int8x16_t  w1 = vreinterpretq_s8_u8(vorrq_u8(                  \
                    vandq_u8(l1, m4), vandq_u8(vshlq_n_u8(qh, 2), m2)));       \
                int8x16_t  w2 = vreinterpretq_s8_u8(vorrq_u8(                  \
                    vshrq_n_u8(l0, 4), vandq_u8(qh, m2)));                     \
                int8x16_t  w3 = vreinterpretq_s8_u8(vorrq_u8(                  \
                    vshrq_n_u8(l1, 4), vandq_u8(vshrq_n_u8(qh, 2), m2)));      \
                EACH_TOKEN(t, N) {                                             \
                    const int8_t *x = act[t].q + at;                           \
                    int32x4_t     s = dot[t];                                  \
                    s = vmlaq_n_s32(s, DOT(z, w0, vld1q_s8(x)),      sc[0]);   \
                    s = vmlaq_n_s32(s, DOT(z, w1, vld1q_s8(x + 32)), sc[2]);   \
                    s = vmlaq_n_s32(s, DOT(z, w2, vld1q_s8(x + 64)), sc[4]);   \
                    s = vmlaq_n_s32(s, DOT(z, w3, vld1q_s8(x + 96)), sc[6]);   \
                    dot[t] = s;                                                \
                }                                                              \
            }                                                                  \
            at += 96; sc += 6;                                                 \
        }                                                                      \
        /* Values are stored +32; remove the bias via the sums. */             \
        EACH_TOKEN(t, N)                                                       \
            out[t] += act[t].d[i] * d                                          \
                * (float)(neon_hsum_s32(dot[t])                                \
                          - 32 * neon_dot_s8_s16(scales, act[t].sums + i * 16));\
    }                                                                          \
}                                                                              \
                                                                               \
TARGET static void neon_matmul_int_##SUFFIX(float *out, int stride, const void *a,\
                                            const float *b, int m, int k,      \
                                            cmol_dtype_t dtype) {              \
    size_t     bsz;                                                            \
    int        bs = block_params(dtype, &bsz);                                 \
    size_t     row_bytes = (size_t)(k / bs) * bsz;                             \
    float      d[N][CHUNK / 32];                                               \
    int16_t    sums[N][CHUNK / 16];                                            \
    int8_t     q[N][CHUNK];                                                    \
    neon_act_t act[N];                                                         \
    int        used = k - k % bs, k0, mi, t;                                   \
                                                                               \
    EACH_TOKEN(t, N) {                                                         \
        act[t].d = d[t]; act[t].sums = sums[t]; act[t].q = q[t];               \
    }                                                                          \
    EACH_TOKEN(t, N)                                                           \
        for (mi = 0; mi < m; mi++) out[(size_t)t * stride + mi] = 0.0f;        \
                                                                               \
    for (k0 = 0; k0 < used; k0 += CHUNK) {                                     \
        int            len = used - k0 < CHUNK ? used - k0 : CHUNK;            \
        int            nb  = len / bs;                                         \
        const uint8_t *w   = (const uint8_t *)a + (size_t)(k0 / bs) * bsz;     \
                                                                               \
        EACH_TOKEN(t, N)                                                       \
            neon_quantise_act(&act[t], b + (size_t)t * k + k0, len, bs);       \
        for (mi = 0; mi < m; mi++, w += row_bytes) {                           \
            float sum[N];                                                      \
            switch (dtype) {                                                   \
            case CMOL_DTYPE_Q5_0:                                              \
                neon_row_q5_0_##SUFFIX((const q5_0_block_t *)w, act, nb, sum); break;\
            case CMOL_DTYPE_Q8_0:                                              \
                neon_row_q8_0_##SUFFIX((const q8_0_block_t *)w, act, nb, sum); break;\
            case CMOL_DTYPE_Q4_K:                                              \
                neon_row_q4_k_##SUFFIX((const q4_k_block_t *)w, act, nb, sum); break;\
            default:                                                           \
                neon_row_q6_k_##SUFFIX((const q6_k_block_t *)w, act, nb, sum); break;\
            }                                                                  \
            EACH_TOKEN(t, N) out[(size_t)t * stride + mi] += sum[t];           \
        }                                                                      \
    }                                                                          \
}

NEON_DEFINE_INT_KERNEL(mull,  , neon_dot_mull, 1, NEON_CHUNK)
NEON_DEFINE_INT_KERNEL(mull4, , neon_dot_mull, 4, NEON_CHUNK4)

void cmol_matmul_neon(float *out, const void *a, const float *b,
                       int m, int k, int n, cmol_dtype_t dtype) {
    if (n == 1 && is_quantised(dtype)) neon_matmul_int_mull(out, m, a, b, m, k, dtype);
    else                        matmul_neon_f32(out, a, b, m, k, n, dtype);
}

void cmol_matmul4_neon(float *out, int stride, const void *a, const float *b,
                        int m, int k, cmol_dtype_t dtype) {
    neon_matmul_int_mull4(out, stride, a, b, m, k, dtype);
}

#if defined(__aarch64__)

/* Up to GCC 13, vdotq_s32 can only be inlined into a function that has all of
 * armv8.2-a, not just "+dotprod". */
#if defined(__ARM_FEATURE_DOTPROD)
#  define NEON_TARGET_DOTPROD
#elif defined(__clang__)
#  define NEON_TARGET_DOTPROD __attribute__((target("dotprod")))
#else
#  define NEON_TARGET_DOTPROD __attribute__((target("arch=armv8.2-a+dotprod")))
#endif

NEON_DEFINE_INT_KERNEL(sdot,  NEON_TARGET_DOTPROD, vdotq_s32, 1, NEON_CHUNK)
NEON_DEFINE_INT_KERNEL(sdot4, NEON_TARGET_DOTPROD, vdotq_s32, 4, NEON_CHUNK4)

void cmol_matmul_neon_dotprod(float *out, const void *a, const float *b,
                               int m, int k, int n, cmol_dtype_t dtype) {
    if (n == 1 && is_quantised(dtype)) neon_matmul_int_sdot(out, m, a, b, m, k, dtype);
    else                        matmul_neon_f32(out, a, b, m, k, n, dtype);
}

void cmol_matmul4_neon_dotprod(float *out, int stride, const void *a, const float *b,
                                int m, int k, cmol_dtype_t dtype) {
    neon_matmul_int_sdot4(out, stride, a, b, m, k, dtype);
}

#endif /* __aarch64__ */

#endif /* ARM_NEON */

void cmol_matmul_rows(const cmol_kernels_t *kn, float *out, const void *a,
                      const float *b, int m, int k, int n, cmol_dtype_t dtype,
                      int from, int to) {
    size_t         bsz;
    int            bs = block_params(dtype, &bsz), rows = to - from, t = 0;
    const uint8_t *w  = (const uint8_t *)a + (size_t)from * (size_t)(k / bs) * bsz;
    if (rows <= 0) return;
    out += from;
    if (kn->matmul4 && is_quantised(dtype))
        for (; t + 4 <= n; t += 4)
            kn->matmul4(out + (size_t)t * m, m, w, b + (size_t)t * k, rows, k, dtype);
    for (; t < n; t++)
        kn->matmul(out + (size_t)t * m, w, b + (size_t)t * k, rows, k, 1, dtype);
}

typedef struct {
    const cmol_kernels_t *kn;
    float                *out;
    const void           *a;
    const float          *b;
    int                   m, k, n;
    cmol_dtype_t          dtype;
} matmul_args_t;

static void matmul_share(void *arg, int i, int n) {
    const matmul_args_t *c = (const matmul_args_t *)arg;
    cmol_matmul_rows(c->kn, c->out, c->a, c->b, c->m, c->k, c->n, c->dtype,
                     cmol_share(c->m, i, n, CMOL_ROW_UNIT),
                     cmol_share(c->m, i + 1, n, CMOL_ROW_UNIT));
}

void cmol_matmul_tokens(const cmol_kernels_t *kn, float *out, const void *a,
                        const float *b, int m, int k, int n, cmol_dtype_t dtype) {
    matmul_args_t c;
    c.kn = kn; c.out = out; c.a = a; c.b = b;
    c.m = m; c.k = k; c.n = n; c.dtype = dtype;
    cmol_run_split(&kn->cores, matmul_share, &c);
}

/* =========================================================================
 * cmol_kernels_select
 *
 * Detects the CPU at run time and returns the fastest available kernel.
 * Called once from cmol_load().
 * ====================================================================== */

cmol_kernels_t cmol_kernels_select(void) {
    cmol_kernels_t kn;
    cmol_cpu_t     cpu = cmol_detect_cpu();
    memset(&kn, 0, sizeof kn);

#if defined(__x86_64__) || defined(_M_X64)
    if (cpu.avx512f) {
        kn.matmul = cmol_matmul_avx512;
        kn.name   = "avx512";
        return kn;
    }
    if (cpu.avx2) {
        kn.matmul = cmol_matmul_avx2;
        kn.name   = "avx2";
        return kn;
    }
#endif

#if defined(__ARM_NEON) || defined(__aarch64__)
    if (cpu.neon) {
#if defined(__aarch64__)
        if (cpu.dotprod) {
            kn.matmul  = cmol_matmul_neon_dotprod;
            kn.matmul4 = cmol_matmul4_neon_dotprod;
            kn.name    = "neon-dotprod";
            return kn;
        }
#endif
        kn.matmul  = cmol_matmul_neon;
        kn.matmul4 = cmol_matmul4_neon;
        kn.name    = "neon";
        return kn;
    }
#endif

    (void)cpu;
    kn.matmul  = cmol_matmul_int;
    kn.matmul4 = INT_MATMUL4;
    kn.name    = INT_KERNEL_NAME;
    return kn;
}
