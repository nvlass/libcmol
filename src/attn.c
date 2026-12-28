/*
 * attn.c — grouped-query attention with KV cache
 * Included by src/cmol.c (unity build); do not compile standalone.
 *
 * Depends on helpers defined in model.c (included before this file in
 * the unity build):
 *   cmol__find_blk, cmol__row_bytes
 *   cmol_rms_norm, cmol_rope_apply, cmol_softmax
 */

#include "attn.h"
#include "quant.h"  /* cmol_dequant_row (not used directly here but quant.h
                       is needed for block size constants exposed via quant.h) */

#include <string.h>  /* memcpy, memset */
#include <math.h>    /* sqrtf          */

/* =========================================================================
 * Attention inner loops
 *
 * Plain C, shaped so compilers vectorise it at -O3: strict IEEE rules forbid
 * reordering a single running sum, so the dot product keeps independent lanes.
 * On an M1 this is as fast as NEON intrinsics.
 * ====================================================================== */

#define ATTN_LANES 16

void cmol_attn_scores(float *restrict scores, const float *restrict q,
                      const float *restrict k, int stride,
                      int n, int d_head, float scale) {
    int t, i, j;
    for (t = 0; t < n; t++, k += stride) {
        float acc[ATTN_LANES] = { 0.0f };
        float sum = 0.0f;
        for (i = 0; i + ATTN_LANES <= d_head; i += ATTN_LANES)
            for (j = 0; j < ATTN_LANES; j++) acc[j] += q[i + j] * k[i + j];
        for (; i < d_head; i++) sum += q[i] * k[i];
        for (j = 0; j < 8; j++) acc[j] += acc[j + 8];
        for (j = 0; j < 4; j++) acc[j] += acc[j + 4];
        sum += (acc[0] + acc[2]) + (acc[1] + acc[3]);
        scores[t] = sum * scale;
    }
}

void cmol_attn_weighted_sum(float *restrict out, const float *restrict scores,
                            const float *restrict v, int stride,
                            int n, int d_head) {
    int t, i;
    /* Four positions per pass: a quarter of the loads and stores of `out`. */
    for (t = 0; t + 4 <= n; t += 4, v += 4 * (size_t)stride) {
        const float *v1 = v + stride, *v2 = v1 + stride, *v3 = v2 + stride;
        float s0 = scores[t],     s1 = scores[t + 1];
        float s2 = scores[t + 2], s3 = scores[t + 3];
        for (i = 0; i < d_head; i++)
            out[i] += s0 * v[i] + s1 * v1[i] + s2 * v2[i] + s3 * v3[i];
    }
    for (; t < n; t++, v += stride)
        for (i = 0; i < d_head; i++) out[i] += scores[t] * v[i];
}

/*
 * cmol_attn_forward
 *
 * See attn.h for the full contract.
 */
void cmol_attn_forward(const cmol_hparams_t *hp,
                        const cmol_kernels_t *kn,
                        int                   layer,
                        int                   pos,
                        int                   n,
                        const float          *xnorm,
                        float                *q,
                        float                *k_buf,
                        float                *v_buf,
                        float                *scores,
                        float                *out,
                        cmol_kvcache_t       *kvcache,
                        cmol_tensor_t        *tensors,
                        int                   n_tensors) {

    int n_heads    = hp->n_heads;
    int n_kv_heads = hp->n_kv_heads;
    int d_head     = hp->d_head;
    int d_model    = hp->d_model;
    int kv_dim     = n_kv_heads * d_head;
    int q_dim      = n_heads * d_head;   /* may differ from d_model */
    int t, h, h_kv, end;

    /* ── 1. Project Q, K, V ─────────────────────────────────────────── */
    cmol_tensor_t *wq = cmol__find_blk(tensors, n_tensors, layer, "attn_q.weight");
    cmol_tensor_t *wk = cmol__find_blk(tensors, n_tensors, layer, "attn_k.weight");
    cmol_tensor_t *wv = cmol__find_blk(tensors, n_tensors, layer, "attn_v.weight");
    cmol_tensor_t *wo = cmol__find_blk(tensors, n_tensors, layer, "attn_output.weight");
    if (!wq || !wk || !wv || !wo) {
        memset(out, 0, (size_t)n * d_model * sizeof(float));
        return;
    }

    cmol_matmul_tokens(kn, q,     wq->data, xnorm, q_dim,  d_model, n, wq->dtype);
    cmol_matmul_tokens(kn, k_buf, wk->data, xnorm, kv_dim, d_model, n, wk->dtype);
    cmol_matmul_tokens(kn, v_buf, wv->data, xnorm, kv_dim, d_model, n, wv->dtype);

    /* ── 2. Optional QK normalization (SmolLM3 / Falcon3 style) ─────── */
    {
        cmol_tensor_t *q_norm =
            cmol__find_blk(tensors, n_tensors, layer, "attn_q_norm.weight");
        cmol_tensor_t *k_norm =
            cmol__find_blk(tensors, n_tensors, layer, "attn_k_norm.weight");
        if (q_norm) {
            float *w = (float *)q_norm->data; /* shape [d_head], shared over heads */
            for (h = 0; h < n * n_heads; h++)
                cmol_rms_norm(q + h * d_head, w,
                              q + h * d_head, d_head, hp->rms_norm_eps);
        }
        if (k_norm) {
            float *w = (float *)k_norm->data;
            for (h = 0; h < n * n_kv_heads; h++)
                cmol_rms_norm(k_buf + h * d_head, w,
                              k_buf + h * d_head, d_head, hp->rms_norm_eps);
        }
    }

    /* ── 3. RoPE (skipped for NoPE layers) ──────────────────────────── */
    {
        int nope = hp->no_rope_layer_interval > 0
                   && (layer + 1) % hp->no_rope_layer_interval == 0;
        for (t = 0; t < n && !nope; t++)
            (hp->rope_split ? cmol_rope_apply_split : cmol_rope_apply)(
                q + t * q_dim, k_buf + t * kv_dim, pos + t,
                n_heads, n_kv_heads, d_head, hp->rope_freq_base);
    }

    /* ── 4. Write K, V into cache from position `pos` ────────────────── */
    for (h_kv = 0; h_kv < n_kv_heads; h_kv++) {
        size_t at = cmol_kv_at(hp, kvcache, layer, h_kv, pos);
        for (t = 0; t < n; t++, at += d_head) {
            int from = t * kv_dim + h_kv * d_head;
            memcpy(kvcache->k + at, k_buf + from, (size_t)d_head * sizeof(float));
            memcpy(kvcache->v + at, v_buf + from, (size_t)d_head * sizeof(float));
        }
    }

    /* ── 5. GQA scaled dot-product attention ────────────────────────── */
    float scale  = hp->attn_scale != 0.0f ? hp->attn_scale
                                          : 1.0f / sqrtf((float)d_head);

    /* Each head's query is finished with once its scores are computed, so the
     * head's output overwrites it: q ends up as the concatenated output.
     *
     * Everything that reads one KV head runs back to back (heads h .. end-1 of
     * all tokens), while its keys and values are still in the CPU's cache. */
    for (h = 0; h < n_heads; h = end) {
        const float *k, *v;
        h_kv = h * n_kv_heads / n_heads;   /* GQA head mapping */
        for (end = h + 1; end < n_heads && end * n_kv_heads / n_heads == h_kv; end++) {}
        k = kvcache->k + cmol_kv_at(hp, kvcache, layer, h_kv, 0);
        v = kvcache->v + cmol_kv_at(hp, kvcache, layer, h_kv, 0);

        for (t = 0; t < n; t++) {
            int    seqlen = pos + t + 1;   /* up to this token, not the later ones */
            float *qh     = q + t * q_dim + h * d_head;
            float *stop   = q + t * q_dim + end * d_head;
            for (; qh < stop; qh += d_head) {
                cmol_attn_scores(scores, qh, k, d_head, seqlen, d_head, scale);
                cmol_softmax(scores, seqlen);
                memset(qh, 0, (size_t)d_head * sizeof(float));
                cmol_attn_weighted_sum(qh, scores, v, d_head, seqlen, d_head);
            }
        }
    }

    /* ── 6. Output projection: wo @ q → out ──────────────────────────── */
    cmol_matmul_tokens(kn, out, wo->data, q, d_model, q_dim, n, wo->dtype);
}
