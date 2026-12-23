/*
 * api.c — public API implementation
 * Included by src/cmol.c (unity build); do not compile standalone.
 */

#include "../include/cmol.h"
#include "cmol_internal.h"
#include "arena.h"
#include "gguf.h"
#include "tokenizer.h"
#include "quant.h"    /* cmol_kernels_select */
#include "model.h"    /* cmol_model_forward  */
#include "sampler.h"  /* cmol_sample, cmol_rng_seed */

#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* =========================================================================
 * Utilities
 * ====================================================================== */

const char *cmol_strerror(cmol_err_t err) {
    switch (err) {
        case CMOL_OK:              return "success";
        case CMOL_ERR_OOM:         return "out of memory";
        case CMOL_ERR_IO:          return "I/O error";
        case CMOL_ERR_INVALID:     return "invalid or corrupt GGUF file";
        case CMOL_ERR_UNSUPPORTED: return "unsupported quantisation type or architecture";
        case CMOL_ERR_NO_SESSION:  return "session pool exhausted — retry later";
        case CMOL_ERR_ARGS:        return "invalid argument (NULL or out of range)";
        case CMOL_ERR_CTX_FULL:    return "KV cache full — call cmol_session_reset()";
        case CMOL_ERR_TRUNC:       return "output buffer too small (result truncated)";
        default:                   return "unknown error";
    }
}

const char *cmol_version(void) {
    return CMOL_VERSION_STRING;
}

void cmol_log(const cmol_model_t *m, int level, const char *fmt, ...) {
    if (!m || !m->cfg.log_fn) return;
    char buf[256];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, sizeof buf, fmt, ap);
    va_end(ap);
    m->cfg.log_fn(level, buf, m->cfg.log_ud);
}

/* =========================================================================
 * Arena size calculation
 *
 * Returns the number of bytes needed for the arena (everything AFTER the
 * model struct itself, which is placed at the start of arena_buf).
 * ====================================================================== */

static size_t cmol__arena_size(const cmol_hparams_t *hp,
                                const cmol_config_t  *cfg,
                                size_t                n_tensors) {
    int ns    = cfg->max_sessions;
    int ctx   = cfg->max_ctx;
    int kv    = hp->n_kv_heads * hp->d_head;
    int nl    = hp->n_layers;

    /* Tensor descriptors */
    size_t tensor_descs = n_tensors * sizeof(cmol_tensor_t);

    /* Tokenizer, from sizes measured by cmol_gguf_peek().  Strings are stored
     * in the file with an 8-byte length, which covers our NUL terminators:
     *   every metadata string          <= meta_bytes
     *   decoded_vocab strings          <= vocab_bytes
     *   per vocab entry: 2 pointers, score, type, 2 sort indices, special id
     *   per merge: raw pointer, left, right, result, sort index            */
    size_t tokenizer = hp->meta_bytes + hp->vocab_bytes
                     + (size_t)hp->n_vocab_entries * 40u
                     + (size_t)hp->n_merge_entries * 24u
                     + n_tensors * CMOL_MAX_TENSOR_NAME;

    /* Session slot structs */
    size_t session_structs = (size_t)ns * sizeof(struct cmol_session);

    /* Per-session KV cache: K array + V array */
    size_t kv_per_session = 2u
        * (size_t)nl * (size_t)ctx * (size_t)kv * sizeof(float);

    size_t scratch_per_session = cmol_scratch_floats(hp, ctx) * sizeof(float);

    /* Per-session token buffer for encode during generate */
    size_t tokbuf_per_session = (size_t)ctx * sizeof(int32_t);

    /* Alignment padding: 64 bytes × generous factor */
    size_t padding = (size_t)(ns + 1) * 64u + 512u;

    return tensor_descs
         + tokenizer
         + session_structs
         + (size_t)ns * kv_per_session
         + (size_t)ns * scratch_per_session
         + (size_t)ns * tokbuf_per_session
         + padding;
}

/* =========================================================================
 * cmol_arena_estimate  (public utility)
 * ====================================================================== */

size_t cmol_arena_estimate(const char *gguf_path, const cmol_config_t *cfg) {
    static const cmol_config_t def = CMOL_DEFAULT_CONFIG;
    if (!gguf_path) return 0;
    if (!cfg) cfg = &def;

    cmol_hparams_t hp;
    size_t         n_tensors;
    if (cmol_gguf_peek(gguf_path, &hp, &n_tensors) != CMOL_OK) return 0;

    cmol_config_t c = *cfg;
    if (c.max_ctx <= 0 || c.max_ctx > hp.model_max_ctx) c.max_ctx = hp.model_max_ctx;
    if (c.max_sessions <= 0) c.max_sessions = 4;
    if (c.max_sessions > CMOL_MAX_SESSIONS) c.max_sessions = CMOL_MAX_SESSIONS;

    /* Add sizeof(model) to the estimate since the caller may use it as a
     * total-budget check against available RAM. */
    return sizeof(struct cmol_model)
         + cmol__arena_size(&hp, &c, n_tensors);
}

/* =========================================================================
 * cmol_load
 * ====================================================================== */

cmol_model_t *cmol_load(const char          *gguf_path,
                         const cmol_config_t *cfg,
                         cmol_err_t          *err) {
    static const cmol_config_t def = CMOL_DEFAULT_CONFIG;
    cmol_err_t rc;

    if (!gguf_path) { if (err) *err = CMOL_ERR_ARGS; return NULL; }
    if (!cfg) cfg = &def;

    /* ── 1. Peek: get hparams + tensor count without full parse ─────────── */
    cmol_hparams_t hp;
    size_t         n_tensors_peek;
    rc = cmol_gguf_peek(gguf_path, &hp, &n_tensors_peek);
    if (rc != CMOL_OK) { if (err) *err = rc; return NULL; }

    /* ── 2. Resolve / clamp config ───────────────────────────────────────── */
    cmol_config_t c = *cfg;
    if (c.max_ctx <= 0 || c.max_ctx > hp.model_max_ctx)
        c.max_ctx = hp.model_max_ctx;
    if (c.max_sessions <= 0)             c.max_sessions  = 4;
    if (c.max_sessions > CMOL_MAX_SESSIONS) c.max_sessions = CMOL_MAX_SESSIONS;
    if (c.prefill_chunk <= 0)            c.prefill_chunk = 512;

    /* ── 3. Compute allocation sizes ─────────────────────────────────────── */
    /* The model struct is placed at buf[0]; the arena starts immediately after
     * (aligned to 16 bytes). */
    size_t model_hdr  = (sizeof(struct cmol_model) + 15u) & ~15u;
    size_t arena_need = cmol__arena_size(&hp, &c, n_tensors_peek);
    size_t total_buf  = model_hdr + arena_need;

    /* ── 4. Single malloc ────────────────────────────────────────────────── */
    uint8_t *buf = (uint8_t *)malloc(total_buf);
    if (!buf) { if (err) *err = CMOL_ERR_OOM; return NULL; }
    memset(buf, 0, total_buf);

    /* ── 5. Model struct at buf[0]; arena starts after it ───────────────── */
    cmol_model_t *m = (cmol_model_t *)(void *)buf;
    m->arena_buf = buf;
    cmol_arena_init(&m->arena, buf + model_hdr, arena_need);
    m->cfg = c;

    /* ── 6. mmap the GGUF file ───────────────────────────────────────────── */
    rc = cmol_mmap_open(gguf_path, &m->mmap);
    if (rc != CMOL_OK) {
        free(buf);
        if (err) *err = rc;
        return NULL;
    }

    /* ── 7. Full GGUF parse ─────────────────────────────────────────────── */
    rc = cmol_gguf_parse(&m->mmap, &m->arena,
                          &m->hparams, &m->tensors, &m->n_tensors,
                          &m->tokenizer);
    if (rc == CMOL_OK)
        rc = cmol_gguf_check_supported(&m->hparams, m->tensors, m->n_tensors);
    if (rc != CMOL_OK) {
        cmol_mmap_close(&m->mmap);
        free(buf);
        if (err) *err = rc;
        return NULL;
    }

    /* ── 8. Build tokenizer runtime lookup tables ────────────────────────── */
    rc = cmol_tokenizer_build(&m->tokenizer, &m->arena);
    if (rc != CMOL_OK) {
        cmol_mmap_close(&m->mmap);
        free(buf);
        if (err) *err = rc;
        return NULL;
    }

    /* ── 9. SIMD kernel selection ────────────────────────────────────────── */
    m->kernels = cmol_kernels_select();

    /* ── 10. Allocate session pool ───────────────────────────────────────── */
    m->session_slots = (struct cmol_session *)cmol_arena_alloc_n(
            &m->arena, (size_t)c.max_sessions, sizeof(struct cmol_session));
    if (!m->session_slots) {
        cmol_mmap_close(&m->mmap);
        free(buf);
        if (err) *err = CMOL_ERR_OOM;
        return NULL;
    }

    {
        const cmol_hparams_t *fhp = &m->hparams;
        int kv    = fhp->n_kv_heads * fhp->d_head;
        int ctx   = c.max_ctx;
        int nl    = fhp->n_layers;
        int i;

        size_t kv_floats = (size_t)nl * (size_t)ctx * (size_t)kv;
        size_t scratch_floats = cmol_scratch_floats(fhp, ctx);

        for (i = 0; i < c.max_sessions; i++) {
            struct cmol_session *s = &m->session_slots[i];
            s->model = m;
            s->slot  = i;

            /* K cache */
            s->kvcache.k = (float *)cmol_arena_alloc_n(
                    &m->arena, kv_floats, sizeof(float));
            /* V cache */
            s->kvcache.v = (float *)cmol_arena_alloc_n(
                    &m->arena, kv_floats, sizeof(float));
            /* Scratch */
            s->scratch = (float *)cmol_arena_alloc_n(
                    &m->arena, scratch_floats, sizeof(float));
            /* Prompt token buffer */
            s->token_buf = (int32_t *)cmol_arena_alloc_n(
                    &m->arena, (size_t)ctx, sizeof(int32_t));

            if (!s->kvcache.k || !s->kvcache.v || !s->scratch || !s->token_buf) {
                cmol_mmap_close(&m->mmap);
                free(buf);
                if (err) *err = CMOL_ERR_OOM;
                return NULL;
            }

            s->kvcache.n_tokens  = 0;
            s->kvcache.max_tokens = ctx;
            s->scratch_size      = scratch_floats * sizeof(float);
            s->token_buf_cap     = ctx;
        }
    }

    /* ── 11. Pool bitmask: all slots free ────────────────────────────────── */
    m->pool_free = (c.max_sessions == 32)
                 ? 0xFFFFFFFFu
                 : (1u << c.max_sessions) - 1u;

    /* ── 12. Mutex ───────────────────────────────────────────────────────── */
    if (pthread_mutex_init(&m->pool_lock, NULL) != 0) {
        cmol_mmap_close(&m->mmap);
        free(buf);
        if (err) *err = CMOL_ERR_OOM;
        return NULL;
    }

    CMOL_LOGI(m,
        "cmol_load: arch=%s layers=%d heads=%d/%d d=%d ffn=%d "
        "vocab=%d ctx=%d sessions=%d kernel=%s",
        m->hparams.arch, m->hparams.n_layers,
        m->hparams.n_heads, m->hparams.n_kv_heads,
        m->hparams.d_model, m->hparams.d_ffn,
        m->hparams.vocab_size, c.max_ctx, c.max_sessions,
        m->kernels.name);

    if (err) *err = CMOL_OK;
    return m;
}

/* =========================================================================
 * cmol_free
 * ====================================================================== */

void cmol_free(cmol_model_t *m) {
    if (!m) return;
    pthread_mutex_destroy(&m->pool_lock);
    cmol_mmap_close(&m->mmap);
    free(m->arena_buf);
    /* m itself lives inside arena_buf, freed above */
}

/* =========================================================================
 * Session management
 * ====================================================================== */

cmol_session_t *cmol_session_acquire(cmol_model_t *m) {
    if (!m) return NULL;
    pthread_mutex_lock(&m->pool_lock);
    if (!m->pool_free) {
        pthread_mutex_unlock(&m->pool_lock);
        return NULL;
    }
    int slot = __builtin_ctz(m->pool_free);
    m->pool_free &= ~(1u << slot);
    pthread_mutex_unlock(&m->pool_lock);

    cmol_session_t *s = &m->session_slots[slot];
    cmol_session_reset(s); /* slot may hold a previous owner's conversation */
    return s;
}

void cmol_session_release(cmol_session_t *s) {
    if (!s) return;
    cmol_model_t *m = s->model;
    pthread_mutex_lock(&m->pool_lock);
    m->pool_free |= (1u << s->slot);
    pthread_mutex_unlock(&m->pool_lock);
}

void cmol_session_reset(cmol_session_t *s) {
    if (!s) return;
    s->kvcache.n_tokens = 0;
    s->gen.active  = 0;
    s->gen.pending = -1;
    /* scratch intentionally not zeroed — overwritten on next forward pass */
}

int cmol_session_pos(const cmol_session_t *s) {
    return s ? s->kvcache.n_tokens : (int)CMOL_ERR_ARGS;
}

cmol_err_t cmol_session_rewind(cmol_session_t *s, int pos) {
    if (!s || pos < 0 || pos > s->kvcache.n_tokens) return CMOL_ERR_ARGS;
    s->kvcache.n_tokens = pos; /* later entries are never read, only replaced */
    s->gen.active  = 0;
    s->gen.pending = -1;
    return CMOL_OK;
}

/* =========================================================================
 * Tokenizer (public wrappers)
 * ====================================================================== */

int cmol_encode(cmol_model_t *m, const char *text,
                int32_t *out, int out_cap) {
    if (!m || !text || !out || out_cap <= 0) return CMOL_ERR_ARGS;
    return cmol_tokenizer_encode(&m->tokenizer, text, out, out_cap,
                                 m->tokenizer.add_bos);
}

const char *cmol_decode_token(cmol_model_t *m, int32_t token_id) {
    if (!m) return NULL;
    return cmol_tokenizer_decode_token(&m->tokenizer, token_id);
}

/* =========================================================================
 * ChatML prompt formatting helpers
 * ====================================================================== */

int cmol_format_chatml(const char *system, const char *user,
                        char *buf, size_t buf_cap) {
    int n;
    if (!user) return (int)CMOL_ERR_ARGS;

    /* NULL  → omit system turn (same as "")
     * ""    → omit system turn
     * other → use verbatim                  */
    const char *sys = (system != NULL) ? system : "";

    if (sys[0] != '\0') {
        n = snprintf(buf, buf_cap,
            "<|im_start|>system\n%s<|im_end|>\n"
            "<|im_start|>user\n%s<|im_end|>\n"
            "<|im_start|>assistant\n",
            sys, user);
    } else {
        n = snprintf(buf, buf_cap,
            "<|im_start|>user\n%s<|im_end|>\n"
            "<|im_start|>assistant\n",
            user);
    }

    if (n < 0) return (int)CMOL_ERR_ARGS;
    if (buf && buf_cap > 0 && (size_t)n >= buf_cap) return (int)CMOL_ERR_TRUNC;
    return n;
}

int cmol_format_chatml_turn(const char *user, char *buf, size_t buf_cap) {
    int n;
    if (!user) return (int)CMOL_ERR_ARGS;

    /* Close the previous (open) assistant turn, then open the new user turn. */
    n = snprintf(buf, buf_cap,
        "<|im_end|>\n"
        "<|im_start|>user\n%s<|im_end|>\n"
        "<|im_start|>assistant\n",
        user);

    if (n < 0) return (int)CMOL_ERR_ARGS;
    if (buf && buf_cap > 0 && (size_t)n >= buf_cap) return (int)CMOL_ERR_TRUNC;
    return n;
}

/* =========================================================================
 * Generation
 *
 * cmol_begin() encodes the prompt; every cmol_step() then does at most one
 * forward pass: a prompt token, or the previously sampled token followed by
 * sampling the next one.  cmol_generate() is a loop over the two.
 * ====================================================================== */

static void gen_remember(cmol_gen_t *g, int32_t token) {
    g->repeat_buf[g->repeat_head] = token;
    g->repeat_head = (g->repeat_head + 1) % g->repeat_n;
    if (g->repeat_fill < g->repeat_n) g->repeat_fill++;
}

cmol_err_t cmol_begin(cmol_session_t *s, const char *prompt,
                       const cmol_gen_params_t *params) {
    static const cmol_gen_params_t def_params = CMOL_DEFAULT_PARAMS;

    if (!s || !prompt) return CMOL_ERR_ARGS;

    const cmol_tokenizer_t *tok   = &s->model->tokenizer;
    cmol_gen_t             *g     = &s->gen;
    int                     avail = s->kvcache.max_tokens - s->kvcache.n_tokens;
    int                     carry = g->pending >= 0;
    int                     n = 0, i;

    g->active = 0;
    if (avail <= carry) return CMOL_ERR_CTX_FULL;

    if (carry) s->token_buf[0] = g->pending;
    if (prompt[0] != '\0') {
        n = cmol_tokenizer_encode(tok, prompt, s->token_buf + carry,
                                  s->token_buf_cap - carry,
                                  tok->add_bos && !carry && s->kvcache.n_tokens == 0);
        if (n < 0) return (cmol_err_t)n;
    }
    n += carry;
    if (n > avail) return CMOL_ERR_CTX_FULL;

    g->params   = params ? *params : def_params;
    g->n_prompt = n;
    g->i_prompt = 0;
    g->n_left   = g->params.max_new_tokens;
    g->pending  = -1;
    g->active   = n > 0;
    cmol_rng_seed(g->rng, g->params.seed);

    g->repeat_n = g->params.repeat_last_n;
    if (g->repeat_n <= 0 || g->repeat_n > CMOL_REPEAT_BUF)
        g->repeat_n = CMOL_REPEAT_BUF;
    g->repeat_head = g->repeat_fill = 0;
    for (i = n > g->repeat_n ? n - g->repeat_n : 0; i < n; i++)
        gen_remember(g, s->token_buf[i]);

    return CMOL_OK;
}

int cmol_step(cmol_session_t *s, int32_t *token) {
    if (token) *token = -1;
    if (!s) return CMOL_ERR_ARGS;

    cmol_model_t *m   = s->model;
    cmol_gen_t   *g   = &s->gen;
    int           pos = s->kvcache.n_tokens;
    int32_t       next;
    float        *logits;

    if (!g->active) return CMOL_STEP_DONE;

    if (g->i_prompt < g->n_prompt) {
        int last = g->i_prompt == g->n_prompt - 1;
        next = s->token_buf[g->i_prompt];
        if (!last || g->n_left == 0) {
            cmol_err_t rc = cmol_model_prefill(m, s, next, pos);
            if (rc != CMOL_OK) { g->active = 0; return rc; }
            g->i_prompt++;
            s->kvcache.n_tokens = pos + 1;
            if (!last) return CMOL_STEP_PROMPT;
            g->active = 0;
            return CMOL_STEP_DONE;
        }
        g->i_prompt++;
    } else {
        if (g->n_left == 0 || pos >= s->kvcache.max_tokens) {
            g->active = 0;
            return CMOL_STEP_DONE;
        }
        next = g->pending;
    }

    logits = cmol_model_forward(m, s, next, pos);
    if (!logits) { g->active = 0; return CMOL_ERR_INVALID; }
    s->kvcache.n_tokens = pos + 1;
    g->pending = -1;

    if (g->params.repeat_penalty > 1.0f)
        cmol_apply_repeat_penalty(logits, m->hparams.vocab_size, g->repeat_buf,
                                  g->repeat_fill, g->params.repeat_penalty);
    next = cmol_sample(logits, m->hparams.vocab_size, &g->params, g->rng);
    if (token) *token = next;

    if (m->tokenizer.eos_id >= 0 && next == m->tokenizer.eos_id) {
        g->active = 0;
        return CMOL_STEP_DONE;
    }

    gen_remember(g, next);
    g->pending = next;
    if (g->n_left > 0) g->n_left--;
    return CMOL_STEP_TOKEN;
}

cmol_err_t cmol_generate(cmol_session_t          *s,
                          const char              *prompt,
                          const cmol_gen_params_t *params,
                          cmol_token_cb_t          on_token,
                          void                    *userdata) {
    cmol_err_t err = cmol_begin(s, prompt, params);
    if (err != CMOL_OK) return err;

    for (;;) {
        int32_t token;
        int     r = cmol_step(s, &token);
        if (r < 0) return (cmol_err_t)r;

        if (token >= 0 && on_token) {
            const char *piece = cmol_decode_token(s->model, token);
            if (!piece) piece = "";
            if (on_token(piece, strlen(piece), r == CMOL_STEP_DONE, userdata)) {
                s->gen.active = 0;
                return CMOL_OK;
            }
        }
        if (r == CMOL_STEP_DONE) return CMOL_OK;
    }
}
