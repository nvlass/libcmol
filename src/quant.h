/*
 * quant.h — quantisation kernels and SIMD dispatch
 * Implemented in Phase 4.
 * Internal header — not part of the public API.
 */

#ifndef CMOL_QUANT_H
#define CMOL_QUANT_H

#include "cmol_internal.h"

/*
 * cmol_kernels_select — detect CPU capabilities and return the fastest
 * available kernel set.  Called once in cmol_load().
 */
cmol_kernels_t cmol_kernels_select(void);

/*
 * cmol_dequant_row — dequantise `n` values from a quantised row into
 * float32.  `n` must be a multiple of the block size for `dtype`.
 *
 * Q8_0  block size: 32  values
 * Q4_K  block size: 256 values
 */
void cmol_dequant_row(const void *src, float *dst, int n, cmol_dtype_t dtype);

/*
 * cmol_matmul_tokens — a[m][k] times each of n vectors, stored one after the
 * other in b and out.  Same results as n calls of kn->matmul, but faster for
 * every four tokens if the CPU's kernel supports it.  Split over kn->cores.
 */
void cmol_matmul_tokens(const cmol_kernels_t *kn, float *out, const void *a,
                        const float *b, int m, int k, int n, cmol_dtype_t dtype);

/* Rows from .. to-1 of the same, on the calling thread.  `out` is still the
 * start of the whole result.  Cores that share a cache line slow each other
 * down, so split rows at multiples of CMOL_ROW_UNIT (64 bytes of output). */
#define CMOL_ROW_UNIT 16
void cmol_matmul_rows(const cmol_kernels_t *kn, float *out, const void *a,
                      const float *b, int m, int k, int n, cmol_dtype_t dtype,
                      int from, int to);

/* ---- Kernel implementations (one per SIMD level) ---------------------- */

/* Float reference: exact, slow, never selected. */
void cmol_matmul_scalar(float *out, const void *a, const float *b,
                         int m, int k, int n, cmol_dtype_t dtype);

/* Portable integer kernel (SMLAD on ARMv6): the fallback without SIMD. */
void cmol_matmul_int   (float *out, const void *a, const float *b,
                         int m, int k, int n, cmol_dtype_t dtype);

void cmol_matmul4_int  (float *out, int stride, const void *a, const float *b,
                         int m, int k, cmol_dtype_t dtype);

#if defined(__x86_64__) || defined(_M_X64)
void cmol_matmul_avx2  (float *out, const void *a, const float *b,
                         int m, int k, int n, cmol_dtype_t dtype);
void cmol_matmul_avx512(float *out, const void *a, const float *b,
                         int m, int k, int n, cmol_dtype_t dtype);
#endif

#if defined(__ARM_NEON) || defined(__aarch64__)
void cmol_matmul_neon  (float *out, const void *a, const float *b,
                         int m, int k, int n, cmol_dtype_t dtype);
void cmol_matmul4_neon (float *out, int stride, const void *a, const float *b,
                         int m, int k, cmol_dtype_t dtype);
#endif

#if defined(__aarch64__)
/* Requires SDOT — call only when cmol_detect_cpu().dotprod is set. */
void cmol_matmul_neon_dotprod(float *out, const void *a, const float *b,
                               int m, int k, int n, cmol_dtype_t dtype);
void cmol_matmul4_neon_dotprod(float *out, int stride, const void *a, const float *b,
                                int m, int k, cmol_dtype_t dtype);
#endif

#endif /* CMOL_QUANT_H */
