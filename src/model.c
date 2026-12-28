/*
 * model.c — transformer forward pass
 * Included by src/cmol.c (unity build); do not compile standalone.
 *
 * Implements:
 *   cmol_rms_norm    — in-place RMSNorm
 *   cmol_softmax     — numerically stable softmax
 *   cmol_swiglu      — SiLU(gate) * up  (SwiGLU activation)
 *   cmol_rope_apply  — rotary position encoding (LLaMA NORM style: adjacent pairs)
 *   cmol_model_forward — full N-layer transformer pass
 *
 * Tensor naming convention (matches llama.cpp GGUF output):
 *   token_embd.weight          blk.{i}.attn_norm.weight
 *   output_norm.weight         blk.{i}.ffn_norm.weight
 *   output.weight              blk.{i}.attn_q.weight / attn_k / attn_v
 *                              blk.{i}.attn_output.weight
 *                              blk.{i}.attn_q_norm.weight (optional, SmolLM3)
 *                              blk.{i}.attn_k_norm.weight (optional, SmolLM3)
 *                              blk.{i}.ffn_gate.weight / ffn_up / ffn_down
 *
 * Scratch layout, in order (floats; size in cmol_scratch_floats).  All but
 * logits hold n tokens, one after the other:
 *   x[d_model]              residual stream
 *   xnorm[d_model]          post-RMSNorm temp
 *   q[n_heads*d_head]       Q projection, then concatenated attention output
 *   k_buf[kv_dim]           K projection   (kv_dim = n_kv_heads*d_head)
 *   v_buf[kv_dim]           V projection
 *   scores[cores*heads_per_kv*max_ctx]  attention scores, for each core
 *   attn_out[d_model]       attention output (reused for ffn down)
 *   ffn_gate[d_ffn]         gate activation
 *   ffn_up[d_ffn]           up activation
 *   logits[vocab_size]      output logits
 */

#include "model.h"
#include "attn.h"     /* cmol_attn_forward */
#include "quant.h"    /* cmol_dequant_row  */

#include <math.h>
#include <string.h>
#include <stdint.h>
#include <stdio.h>    /* snprintf */

/* =========================================================================
 * Tensor lookup helpers  (also used by attn.c, which is included after us)
 * ====================================================================== */

static cmol_tensor_t *cmol__find_tensor(cmol_tensor_t *tensors, int n,
                                         const char *name) {
    int i;
    for (i = 0; i < n; i++)
        if (strcmp(tensors[i].name, name) == 0)
            return &tensors[i];
    return NULL;
}

/* Build "blk.{layer}.{suffix}" and look it up */
static cmol_tensor_t *cmol__find_blk(cmol_tensor_t *tensors, int n,
                                      int layer, const char *suffix) {
    char name[CMOL_MAX_TENSOR_NAME];
    snprintf(name, sizeof name, "blk.%d.%s", layer, suffix);
    return cmol__find_tensor(tensors, n, name);
}

/* Bytes per row of `k` values packed with `dtype`. */
static size_t cmol__row_bytes(int k, cmol_dtype_t dtype) {
    switch (dtype) {
    case CMOL_DTYPE_F32:  return (size_t)k * 4u;
    case CMOL_DTYPE_F16:  return (size_t)k * 2u;
    case CMOL_DTYPE_Q5_0: return (size_t)(k / 32)  * 22u;
    case CMOL_DTYPE_Q8_0: return (size_t)(k / 32)  * 34u;
    case CMOL_DTYPE_Q4_K: return (size_t)(k / 256) * 144u;
    case CMOL_DTYPE_Q6_K: return (size_t)(k / 256) * 210u;
    default:              return 0u;
    }
}

/* =========================================================================
 * Primitive ops
 * ====================================================================== */

/*
 * cmol_rms_norm — RMSNorm
 *   out[i] = w[i] * x[i] / sqrt(mean(x^2) + eps)
 *
 * x and out may alias (safe: ss is computed before the write loop).
 */
void cmol_rms_norm(const float *x, const float *w, float *out,
                   int n, float eps) {
    float ss = 0.0f;
    int i;
    for (i = 0; i < n; i++) ss += x[i] * x[i];
    ss = 1.0f / sqrtf(ss / (float)n + eps);
    for (i = 0; i < n; i++) out[i] = w[i] * (x[i] * ss);
}

/*
 * cmol_softmax — numerically stable in-place softmax
 */
void cmol_softmax(float *x, int n) {
    float mx = x[0];
    float sm = 0.0f;
    int i;
    for (i = 1; i < n; i++) if (x[i] > mx) mx = x[i];
    for (i = 0; i < n; i++) { x[i] = expf(x[i] - mx); sm += x[i]; }
    sm = 1.0f / sm;
    for (i = 0; i < n; i++) x[i] *= sm;
}

/*
 * cmol_swiglu — SiLU(gate) * up element-wise
 *   out[i] = (gate[i] / (1 + exp(-gate[i]))) * up[i]
 * out may alias gate.
 */
void cmol_swiglu(const float *gate, const float *up, float *out, int n) {
    int i;
    for (i = 0; i < n; i++) {
        float g = gate[i];
        out[i] = (g / (1.0f + expf(-g))) * up[i];
    }
}

/*
 * cmol_rope_apply — LLaMA NORM-style RoPE (GGML_ROPE_TYPE_NORM)
 *
 * Rotates adjacent dimension pairs within each head:
 *   For each head h and pair index i in [0, head_dim/2):
 *     θ_i = pos / freq_base^(2i / head_dim)
 *     q[h][2i]   ← q[h][2i]   * cos(θ) − q[h][2i+1] * sin(θ)
 *     q[h][2i+1] ← q[h][2i]   * sin(θ) + q[h][2i+1] * cos(θ)
 *   (same for k, up to n_kv_heads)
 *
 * Note: LLaMA uses NORM style (adjacent pairs), not NEOX style (split halves).
 */
static void rope_rotate(float *x, int n_heads, int head_dim, int pos,
                        float freq_base, int split) {
    int half = head_dim / 2;
    int h, i;
    for (i = 0; i < half; i++) {
        float theta = (float)pos /
                      powf(freq_base, (float)(2 * i) / (float)head_dim);
        float cs = cosf(theta), sn = sinf(theta);
        int   ia = split ? i        : 2 * i;
        int   ib = split ? i + half : 2 * i + 1;
        for (h = 0; h < n_heads; h++) {
            float *p = x + h * head_dim;
            float  a = p[ia], b = p[ib];
            p[ia] = a * cs - b * sn;
            p[ib] = a * sn + b * cs;
        }
    }
}

void cmol_rope_apply(float *q, float *k,
                     int pos, int n_heads, int n_kv_heads,
                     int head_dim, float freq_base) {
    rope_rotate(q, n_heads,    head_dim, pos, freq_base, 0);
    rope_rotate(k, n_kv_heads, head_dim, pos, freq_base, 0);
}

void cmol_rope_apply_split(float *q, float *k,
                           int pos, int n_heads, int n_kv_heads,
                           int head_dim, float freq_base) {
    rope_rotate(q, n_heads,    head_dim, pos, freq_base, 1);
    rope_rotate(k, n_kv_heads, head_dim, pos, freq_base, 1);
}

size_t cmol_scratch_floats(const cmol_hparams_t *hp, int max_ctx, int batch, int cores) {
    size_t per_token = 3u * (size_t)hp->d_model
         + (size_t)hp->n_heads * (size_t)hp->d_head
         + 2u * (size_t)hp->n_kv_heads * (size_t)hp->d_head
         + 2u * (size_t)hp->d_ffn
         + (size_t)(cores * cmol_heads_per_kv(hp)) * (size_t)max_ctx;
    return (size_t)batch * per_token + (size_t)hp->vocab_size;
}

typedef struct {
    const cmol_kernels_t *kn;
    const cmol_tensor_t  *gate_w, *up_w;
    const float          *x;
    float                *gate, *up;
    int                   n, d, d_ffn;
} ffn_args_t;

/* Rows of gate and up, and their product in `gate`. */
static void ffn_share(void *arg, int i, int n) {
    const ffn_args_t *f = (const ffn_args_t *)arg;
    int from = cmol_share(f->d_ffn, i, n, CMOL_ROW_UNIT);
    int to   = cmol_share(f->d_ffn, i + 1, n, CMOL_ROW_UNIT);
    int t;
    cmol_matmul_rows(f->kn, f->gate, f->gate_w->data, f->x, f->d_ffn, f->d, f->n,
                     f->gate_w->dtype, from, to);
    cmol_matmul_rows(f->kn, f->up, f->up_w->data, f->x, f->d_ffn, f->d, f->n,
                     f->up_w->dtype, from, to);
    for (t = 0; t < f->n; t++) {
        float *gate = f->gate + t * f->d_ffn + from;
        cmol_swiglu(gate, f->up + t * f->d_ffn + from, gate, to - from);
    }
}

/* =========================================================================
 * cmol_model_forward / cmol_model_prefill
 *
 * Transformer forward pass for n tokens from position `pos`.
 * Returns a pointer to the last token's logits[vocab_size] in session->scratch,
 * or NULL if any required tensor is missing.  With want_logits == 0 the logits are not
 * computed and the returned pointer only signals success.
 * ====================================================================== */

static float *model_run(const cmol_model_t  *model,
                        struct cmol_session *session,
                        const int32_t       *tokens,
                        int                  n,
                        int                  pos,
                        int                  want_logits) {
    if (!model || !session || n < 1) return NULL;

    const cmol_hparams_t *hp       = &model->hparams;
    cmol_kernels_t        kern     = model->kernels;
    const cmol_kernels_t *kn       = &kern;
    cmol_tensor_t        *tensors  = model->tensors;
    int                   n_tens   = model->n_tensors;
    cmol_kvcache_t       *kvcache  = &session->kvcache;

    int d     = hp->d_model;
    int kv    = hp->n_kv_heads * hp->d_head;
    int ctx   = kvcache->max_tokens;
    int d_ffn = hp->d_ffn;
    int i, t;
    float residual = hp->residual_scale != 0.0f ? hp->residual_scale : 1.0f;

    kern.cores.fn = model->cfg.parallel;
    kern.cores.ud = model->cfg.parallel_ud;
    kern.cores.n  = want_logits ? model->cfg.reply_cores : model->cfg.prompt_cores;

    /* Scratch layout (see file-top comment for the full table) */
    float *scratch   = session->scratch;
    float *x         = scratch;                           /* [d]       */
    float *xnorm     = x        + n * d;                 /* [d]       */
    float *q_buf     = xnorm    + n * d;                 /* [heads*d_head] */
    float *k_buf     = q_buf    + n * hp->n_heads * hp->d_head; /* [kv]  */
    float *v_buf     = k_buf    + n * kv;                /* [kv]      */
    float *scores    = v_buf    + n * kv;                /* [cores*heads_per_kv*ctx] */
    float *attn_out  = scores   + (size_t)(n * cmol_max_cores(&model->cfg)
                                           * cmol_heads_per_kv(hp)) * ctx;                   /* [d]       */
    float *ffn_gate  = attn_out + n * d;                 /* [d_ffn]   */
    float *ffn_up    = ffn_gate + n * d_ffn;             /* [d_ffn]   */
    float *logits    = ffn_up   + n * d_ffn;             /* [vocab_size] */

    /* ── 1. Token embedding lookup ──────────────────────────────────── */
    cmol_tensor_t *embd = cmol__find_tensor(tensors, n_tens, "token_embd.weight");
    if (!embd) return NULL;

    {
        size_t row = cmol__row_bytes(d, embd->dtype);
        for (t = 0; t < n; t++)
            cmol_dequant_row((const uint8_t *)embd->data + (size_t)tokens[t] * row,
                             x + t * d, d, embd->dtype);
        if (hp->embd_scale != 0.0f)
            for (i = 0; i < n * d; i++) x[i] *= hp->embd_scale;
    }

    /* ── 2. Transformer layers ──────────────────────────────────────── */
    int layer;
    for (layer = 0; layer < hp->n_layers; layer++) {

        /* ---- 2a. Attention sub-layer -------------------------------- */
        cmol_tensor_t *attn_norm =
            cmol__find_blk(tensors, n_tens, layer, "attn_norm.weight");
        if (!attn_norm) return NULL;

        for (t = 0; t < n; t++)
            cmol_rms_norm(x + t * d, (float *)attn_norm->data, xnorm + t * d,
                          d, hp->rms_norm_eps);

        cmol_attn_forward(hp, kn, layer, pos, n,
                          xnorm, q_buf, k_buf, v_buf, scores, attn_out,
                          kvcache, tensors, n_tens);

        /* Residual */
        for (i = 0; i < n * d; i++) x[i] += residual * attn_out[i];

        /* ---- 2b. FFN sub-layer (SwiGLU) ----------------------------- */
        cmol_tensor_t *ffn_norm =
            cmol__find_blk(tensors, n_tens, layer, "ffn_norm.weight");
        cmol_tensor_t *ffn_gate_w =
            cmol__find_blk(tensors, n_tens, layer, "ffn_gate.weight");
        cmol_tensor_t *ffn_up_w =
            cmol__find_blk(tensors, n_tens, layer, "ffn_up.weight");
        cmol_tensor_t *ffn_down_w =
            cmol__find_blk(tensors, n_tens, layer, "ffn_down.weight");
        if (!ffn_norm || !ffn_gate_w || !ffn_up_w || !ffn_down_w) return NULL;

        for (t = 0; t < n; t++)
            cmol_rms_norm(x + t * d, (float *)ffn_norm->data, xnorm + t * d,
                          d, hp->rms_norm_eps);

        {
            ffn_args_t f;
            f.kn = kn; f.gate_w = ffn_gate_w; f.up_w = ffn_up_w; f.x = xnorm;
            f.gate = ffn_gate; f.up = ffn_up; f.n = n; f.d = d; f.d_ffn = d_ffn;
            cmol_run_split(&kn->cores, ffn_share, &f); /* result in ffn_gate */
        }

        /* ffn_down: [d_model × d_ffn] · ffn_gate → attn_out (reused buf) */
        cmol_matmul_tokens(kn, attn_out, ffn_down_w->data, ffn_gate,
                           d, d_ffn, n, ffn_down_w->dtype);

        /* Residual */
        for (i = 0; i < n * d; i++) x[i] += residual * attn_out[i];
    }

    if (!want_logits) return logits;

    /* ── 3. Final RMSNorm + LM head ─────────────────────────────────── */
    cmol_tensor_t *output_norm =
        cmol__find_tensor(tensors, n_tens, "output_norm.weight");
    if (!output_norm) return NULL;
    cmol_rms_norm(x + (n - 1) * d, (float *)output_norm->data, xnorm, d,
                  hp->rms_norm_eps);

    cmol_tensor_t *lm_head = cmol__find_tensor(tensors, n_tens, "output.weight");
    if (!lm_head && hp->tie_embeddings) lm_head = embd; /* tied embeddings */
    if (!lm_head) return NULL;

    cmol_matmul_tokens(kn, logits, lm_head->data, xnorm,
                       hp->vocab_size, d, 1, lm_head->dtype);
    if (hp->logit_scale != 0.0f)
        for (i = 0; i < hp->vocab_size; i++) logits[i] /= hp->logit_scale;

    return logits;
}

float *cmol_model_forward(const cmol_model_t  *model,
                           struct cmol_session *session,
                           int32_t              token,
                           int                  pos) {
    return model_run(model, session, &token, 1, pos, 1);
}

cmol_err_t cmol_model_prefill(const cmol_model_t  *model,
                              struct cmol_session *session,
                              const int32_t       *tokens,
                              int                  n,
                              int                  pos) {
    return model_run(model, session, tokens, n, pos, 0) ? CMOL_OK : CMOL_ERR_INVALID;
}
