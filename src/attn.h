/*
 * attn.h — grouped-query attention with KV cache
 * Internal header — not part of the public API.
 *
 * Callers (model.c) are responsible for allocating the scratch buffers
 * and arranging the scratch layout described in model.c.
 */

#ifndef CMOL_ATTN_H
#define CMOL_ATTN_H

#include "cmol_internal.h"

/*
 * cmol_attn_forward — one attention sub-layer for `n` tokens from position `pos`.
 *
 * Steps performed:
 *   1. Q, K, V projections (quantised matmul via kn->matmul)
 *   2. Optional QK-norm (blk.{layer}.attn_q_norm / attn_k_norm, SmolLM3)
 *   3. RoPE — skipped for NoPE layers (no_rope_layer_interval)
 *   4. Write K, V of all n tokens into kvcache from position `pos`
 *   5. GQA scaled dot-product attention, each token over [0 .. its position]
 *   6. Output projection (attn_output.weight) into `out`
 *
 * Buffer sizes (in floats; one token after the other):
 *   xnorm   [n][hp->d_model]
 *   q       [n][hp->n_heads * hp->d_head]  (d_model for most models)
 *   k_buf   [n][hp->n_kv_heads * hp->d_head]
 *   v_buf   [n][hp->n_kv_heads * hp->d_head]
 *   scores  [kn->cores.n][n][cmol_heads_per_kv(hp)][kvcache->max_tokens]
 *   out     [n][hp->d_model]
 */
void cmol_attn_forward(const cmol_hparams_t *hp,
                        const cmol_kernels_t *kn,
                        int                   layer,
                        int                   pos,
                        int                   n,
                        const float          *xnorm,  /* RMSNorm'd */
                        float                *q,      /* scratch   */
                        float                *k_buf,  /* scratch   */
                        float                *v_buf,  /* scratch   */
                        float                *scores, /* scratch   */
                        float                *out,    /* result    */
                        cmol_kvcache_t       *kvcache,
                        cmol_tensor_t        *tensors,
                        int                   n_tensors);

/* ---- Inner loops exposed for unit testing ----------------------------- */

/* scores[t] = scale * dot(q, k + t*stride)  for t in [0, n) */
void cmol_attn_scores(float *restrict scores, const float *restrict q,
                      const float *restrict k, int stride,
                      int n, int d_head, float scale);

/* out[i] += sum over t in [0, n) of scores[t] * v[t*stride + i] */
void cmol_attn_weighted_sum(float *restrict out, const float *restrict scores,
                            const float *restrict v, int stride,
                            int n, int d_head);

#endif /* CMOL_ATTN_H */
