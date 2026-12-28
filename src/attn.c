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

/* Earlier positions per pass, see heads_share().  A block takes 4 * d_head
 * bytes per position (8 KB for a head size of 64), which should fit in the
 * CPU's first-level cache.  A multiple of 4: other sizes would change the
 * order of additions in cmol_attn_weighted_sum, and so the rounding. */
#ifndef CMOL_ATTN_BLOCK
#  define CMOL_ATTN_BLOCK 32
#endif
typedef char chk_attn_block[(CMOL_ATTN_BLOCK > 0 && CMOL_ATTN_BLOCK % 4 == 0) ? 1 : -1];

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

typedef struct {
    const cmol_hparams_t *hp;
    const cmol_kernels_t *kn;
    const cmol_tensor_t  *wq, *wk, *wv;
    const cmol_kvcache_t *kvcache;
    const float          *xnorm;
    float                *q, *k_buf, *v_buf, *scores;
    int                   layer, pos, n;
} attn_args_t;

/* Rows of the Q, K and V projections. */
static void qkv_share(void *arg, int i, int n) {
    const attn_args_t *a = (const attn_args_t *)arg;
    int d     = a->hp->d_model;
    int q_dim = a->hp->n_heads * a->hp->d_head, kv_dim = a->hp->n_kv_heads * a->hp->d_head;
    int q0  = cmol_share(q_dim,  i, n, CMOL_ROW_UNIT), q1  = cmol_share(q_dim,  i + 1, n, CMOL_ROW_UNIT);
    int kv0 = cmol_share(kv_dim, i, n, CMOL_ROW_UNIT), kv1 = cmol_share(kv_dim, i + 1, n, CMOL_ROW_UNIT);
    cmol_matmul_rows(a->kn, a->q,     a->wq->data, a->xnorm, q_dim,  d, a->n, a->wq->dtype, q0, q1);
    cmol_matmul_rows(a->kn, a->k_buf, a->wk->data, a->xnorm, kv_dim, d, a->n, a->wk->dtype, kv0, kv1);
    cmol_matmul_rows(a->kn, a->v_buf, a->wv->data, a->xnorm, kv_dim, d, a->n, a->wv->dtype, kv0, kv1);
}

/* Scaled dot-product attention for a share of the query heads.
 *
 * All query heads and tokens that read one KV head are done together, a block
 * of positions at a time (CMOL_ATTN_BLOCK): each block comes from RAM once and
 * is then reused from the CPU's cache.  Position by position would do the same
 * with more overhead; all positions at once don't fit, above all when several
 * cores share a cache.
 *
 * Each head's query is finished with once its scores are computed, so the
 * head's output overwrites it: q ends up as the concatenated output. */
static void heads_share(void *arg, int i, int n) {
    const attn_args_t    *a      = (const attn_args_t *)arg;
    const cmol_hparams_t *hp     = a->hp;
    int                   d_head = hp->d_head, q_dim = hp->n_heads * d_head;
    int                   last   = cmol_share(hp->n_heads, i + 1, n, 1);
    size_t                ctx    = (size_t)a->kvcache->max_tokens;
    float                *mine   = a->scores
                                 + (size_t)i * ctx * (size_t)(a->n * cmol_heads_per_kv(hp));
    float                 scale  = hp->attn_scale != 0.0f ? hp->attn_scale
                                                          : 1.0f / sqrtf((float)d_head);
    int t, h, first, end, from, len;

    for (first = cmol_share(hp->n_heads, i, n, 1); first < last; first = end) {
        int          h_kv = first * hp->n_kv_heads / hp->n_heads;   /* GQA head mapping */
        size_t       at   = cmol_kv_at(hp, a->kvcache, a->layer, h_kv, 0);
        const float *k    = a->kvcache->k + at, *v = a->kvcache->v + at;
        float       *scores, *qh;
        for (end = first + 1; end < last && end * hp->n_kv_heads / hp->n_heads == h_kv; end++) {}

/* Each token attends up to its own position, not to the later ones. */
#define EACH_QUERY                                                             \
    for (t = 0, scores = mine; t < a->n; t++)                                  \
        for (h = first, qh = a->q + t * q_dim + h * d_head; h < end;           \
             h++, qh += d_head, scores += ctx)
#define EACH_BLOCK for (from = 0; from < a->pos + a->n; from += CMOL_ATTN_BLOCK)
#define BLOCK_LEN  (len = a->pos + t + 1 - from, len < CMOL_ATTN_BLOCK ? len : CMOL_ATTN_BLOCK)

        EACH_BLOCK EACH_QUERY
            cmol_attn_scores(scores + from, qh, k + (size_t)from * d_head, d_head,
                             BLOCK_LEN, d_head, scale);
        EACH_QUERY {
            cmol_softmax(scores, a->pos + t + 1);
            memset(qh, 0, (size_t)d_head * sizeof(float));
        }
        EACH_BLOCK EACH_QUERY
            cmol_attn_weighted_sum(qh, scores + from, v + (size_t)from * d_head, d_head,
                                   BLOCK_LEN, d_head);
#undef EACH_QUERY
#undef EACH_BLOCK
#undef BLOCK_LEN
    }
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
    int t, h, h_kv;
    attn_args_t a;

    /* ── 1. Project Q, K, V ─────────────────────────────────────────── */
    cmol_tensor_t *wq = cmol__find_blk(tensors, n_tensors, layer, "attn_q.weight");
    cmol_tensor_t *wk = cmol__find_blk(tensors, n_tensors, layer, "attn_k.weight");
    cmol_tensor_t *wv = cmol__find_blk(tensors, n_tensors, layer, "attn_v.weight");
    cmol_tensor_t *wo = cmol__find_blk(tensors, n_tensors, layer, "attn_output.weight");
    if (!wq || !wk || !wv || !wo) {
        memset(out, 0, (size_t)n * d_model * sizeof(float));
        return;
    }

    a.hp = hp; a.kn = kn; a.wq = wq; a.wk = wk; a.wv = wv; a.kvcache = kvcache;
    a.xnorm = xnorm; a.q = q; a.k_buf = k_buf; a.v_buf = v_buf; a.scores = scores;
    a.layer = layer; a.pos = pos; a.n = n;
    cmol_run_split(&kn->cores, qkv_share, &a);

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
    cmol_run_split(&kn->cores, heads_share, &a);

    /* ── 6. Output projection: wo @ q → out ──────────────────────────── */
    cmol_matmul_tokens(kn, out, wo->data, q, d_model, q_dim, n, wo->dtype);
}
