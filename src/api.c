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

#include <math.h>     /* expf, INFINITY */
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
        case CMOL_ERR_INVALID:     return "invalid or corrupt file";
        case CMOL_ERR_UNSUPPORTED: return "unsupported quantisation type or architecture";
        case CMOL_ERR_NO_SESSION:  return "session pool exhausted — retry later";
        case CMOL_ERR_ARGS:        return "invalid argument (NULL or out of range)";
        case CMOL_ERR_CTX_FULL:    return "KV cache full — call cmol_session_reset()";
        case CMOL_ERR_TRUNC:       return "output buffer too small (result truncated)";
        case CMOL_ERR_MISMATCH:    return "saved by a different model or libcmol version";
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

    size_t scratch_per_session = cmol_scratch_floats(hp, ctx, cfg->prefill_chunk,
                                                     cmol_max_cores(cfg)) * sizeof(float);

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
 * Loading
 *
 * The model struct sits at the start of one block of memory, the arena right
 * after it.  The block is malloc'd, or supplied by the caller.
 * ====================================================================== */

#define WORK_ALIGN 16u

static size_t model_hdr_size(void) {
    return (sizeof(struct cmol_model) + WORK_ALIGN - 1u) & ~(size_t)(WORK_ALIGN - 1u);
}

static int clamp_cores(const cmol_config_t *c, int n) {
    return !c->parallel || n < 1 ? 1 : n > CMOL_MAX_CORES ? CMOL_MAX_CORES : n;
}

/* Read the header, fill in config defaults and compute the block size. */
static cmol_err_t plan_load(const cmol_mmap_t *file, const cmol_config_t *cfg,
                            cmol_config_t *c, size_t *work_size) {
    static const cmol_config_t def = CMOL_DEFAULT_CONFIG;
    cmol_hparams_t hp;
    size_t         n_tensors;
    cmol_err_t     rc = cmol_gguf_peek(file, &hp, &n_tensors);
    if (rc != CMOL_OK) return rc;

    *c = cfg ? *cfg : def;
    if (c->max_ctx <= 0 || c->max_ctx > hp.model_max_ctx)
        c->max_ctx = hp.model_max_ctx;
    if (c->max_sessions <= 0)                c->max_sessions  = 4;
    if (c->max_sessions > CMOL_MAX_SESSIONS) c->max_sessions  = CMOL_MAX_SESSIONS;
    /* Only four at once is faster, and only with a kernel for it. */
    c->prefill_chunk = c->prefill_chunk != 1 && cmol_kernels_select().matmul4 ? 4 : 1;
    if (c->reply_cores  <= 0) c->reply_cores = c->prompt_cores;
    c->prompt_cores = clamp_cores(c, c->prompt_cores);
    c->reply_cores  = clamp_cores(c, c->reply_cores);

    *work_size = model_hdr_size() + cmol__arena_size(&hp, c, n_tensors);
    return CMOL_OK;
}

static cmol_err_t init_sessions(cmol_model_t *m) {
    const cmol_hparams_t *hp  = &m->hparams;
    int                   ctx = m->cfg.max_ctx;
    size_t kv_floats = (size_t)hp->n_layers * (size_t)ctx
                     * (size_t)(hp->n_kv_heads * hp->d_head);
    size_t scratch_floats = cmol_scratch_floats(hp, ctx, m->cfg.prefill_chunk,
                                                cmol_max_cores(&m->cfg));
    int    i;

    m->session_slots = (struct cmol_session *)cmol_arena_alloc_n(
            &m->arena, (size_t)m->cfg.max_sessions, sizeof(struct cmol_session));
    if (!m->session_slots) return CMOL_ERR_OOM;

    for (i = 0; i < m->cfg.max_sessions; i++) {
        struct cmol_session *s = &m->session_slots[i];
        s->model     = m;
        s->slot      = i;
        s->kvcache.k = (float *)cmol_arena_alloc_n(&m->arena, kv_floats, sizeof(float));
        s->kvcache.v = (float *)cmol_arena_alloc_n(&m->arena, kv_floats, sizeof(float));
        s->scratch   = (float *)cmol_arena_alloc_n(&m->arena, scratch_floats, sizeof(float));
        s->token_buf = (int32_t *)cmol_arena_alloc_n(&m->arena, (size_t)ctx, sizeof(int32_t));
        if (!s->kvcache.k || !s->kvcache.v || !s->scratch || !s->token_buf)
            return CMOL_ERR_OOM;
        s->kvcache.max_tokens = ctx;
        s->scratch_size       = scratch_floats * sizeof(float);
        s->token_buf_cap      = ctx;
    }
    m->pool_free = m->cfg.max_sessions == 32
                 ? 0xFFFFFFFFu
                 : (1u << m->cfg.max_sessions) - 1u;
    return CMOL_OK;
}

/* `work` is WORK_ALIGN-aligned and at least plan_load()'s size. */
static cmol_err_t init_model(cmol_model_t *m, uint8_t *work, size_t work_size,
                             const cmol_mmap_t *file, const cmol_config_t *c) {
    cmol_err_t rc;

    memset(work, 0, work_size);
    m->mmap = *file;
    m->cfg  = *c;
    cmol_arena_init(&m->arena, work + model_hdr_size(), work_size - model_hdr_size());

    rc = cmol_gguf_parse(&m->mmap, &m->arena, &m->hparams, &m->tensors,
                         &m->n_tensors, &m->tokenizer);
    if (rc == CMOL_OK)
        rc = cmol_gguf_check_supported(&m->hparams, m->tensors, m->n_tensors);
    if (rc == CMOL_OK) rc = cmol_tokenizer_build(&m->tokenizer, &m->arena);
    if (rc == CMOL_OK) rc = init_sessions(m);
    if (rc != CMOL_OK) return rc;

    m->kernels = cmol_kernels_select();
    if (cmol_mutex_init(&m->pool_lock) != 0) return CMOL_ERR_OOM;

    CMOL_LOGI(m,
        "cmol_load: arch=%s layers=%d heads=%d/%d d=%d ffn=%d "
        "vocab=%d ctx=%d sessions=%d kernel=%s cores=%d/%d",
        m->hparams.arch, m->hparams.n_layers,
        m->hparams.n_heads, m->hparams.n_kv_heads,
        m->hparams.d_model, m->hparams.d_ffn,
        m->hparams.vocab_size, c->max_ctx, c->max_sessions,
        m->kernels.name, c->prompt_cores, c->reply_cores);
    return CMOL_OK;
}

static cmol_model_t *load(const cmol_mmap_t *file, void *work, size_t work_size,
                          const cmol_config_t *cfg, cmol_err_t *err) {
    cmol_config_t c;
    size_t        need;
    uint8_t      *owned = NULL;
    cmol_model_t *m;

    *err = plan_load(file, cfg, &c, &need);
    if (*err != CMOL_OK) return NULL;

    if (work) {
        size_t skip = (size_t)(0u - (uintptr_t)work) & (WORK_ALIGN - 1u);
        if (work_size < skip || work_size - skip < need) {
            *err = CMOL_ERR_OOM;
            return NULL;
        }
        work = (uint8_t *)work + skip;
    } else {
        work = owned = (uint8_t *)malloc(need);
        if (!owned) { *err = CMOL_ERR_OOM; return NULL; }
    }

    m    = (cmol_model_t *)work;
    *err = init_model(m, (uint8_t *)work, need, file, &c);
    if (*err != CMOL_OK) { free(owned); return NULL; }
    m->arena_buf = owned;
    return m;
}

cmol_model_t *cmol_load(const char          *gguf_path,
                         const cmol_config_t *cfg,
                         cmol_err_t          *err) {
    cmol_mmap_t   file;
    cmol_err_t    rc = CMOL_ERR_ARGS;
    cmol_model_t *m  = NULL;

    if (gguf_path) rc = cmol_mmap_open(gguf_path, &file);
    if (rc == CMOL_OK) {
        m = load(&file, NULL, 0, cfg, &rc);
        if (m) m->owns_mmap = 1;
        else   cmol_mmap_close(&file);
    }
    if (err) *err = rc;
    return m;
}

/* Tensor data is read in place as float32, so the file must be aligned. */
static cmol_err_t wrap_buffer(const void *gguf, size_t gguf_size, cmol_mmap_t *file) {
    if (!gguf || ((uintptr_t)gguf & 3u)) return CMOL_ERR_ARGS;
    file->data = (void *)(uintptr_t)gguf; /* never written to */
    file->size = gguf_size;
    return CMOL_OK;
}

cmol_model_t *cmol_load_buffer(const void *gguf, size_t gguf_size,
                                void *work, size_t work_size,
                                const cmol_config_t *cfg, cmol_err_t *err) {
    cmol_mmap_t   file;
    cmol_model_t *m  = NULL;
    cmol_err_t    rc = wrap_buffer(gguf, gguf_size, &file);

    if (rc == CMOL_OK) m = load(&file, work, work_size, cfg, &rc);
    if (err) *err = rc;
    return m;
}

static size_t estimate(const cmol_mmap_t *file, const cmol_config_t *cfg) {
    cmol_config_t c;
    size_t        need;
    if (plan_load(file, cfg, &c, &need) != CMOL_OK) return 0;
    return need + WORK_ALIGN; /* room to align a caller-supplied block */
}

size_t cmol_arena_estimate(const char *gguf_path, const cmol_config_t *cfg) {
    cmol_mmap_t file;
    size_t      n;
    if (!gguf_path || cmol_mmap_open(gguf_path, &file) != CMOL_OK) return 0;
    n = estimate(&file, cfg);
    cmol_mmap_close(&file);
    return n;
}

size_t cmol_arena_estimate_buffer(const void *gguf, size_t gguf_size,
                                  const cmol_config_t *cfg) {
    cmol_mmap_t file;
    return wrap_buffer(gguf, gguf_size, &file) == CMOL_OK ? estimate(&file, cfg) : 0;
}

void cmol_free(cmol_model_t *m) {
    if (!m) return;
    cmol_mutex_destroy(&m->pool_lock);
    if (m->owns_mmap) cmol_mmap_close(&m->mmap);
    free(m->arena_buf); /* m itself lives in there */
}

/* =========================================================================
 * Session management
 * ====================================================================== */

cmol_session_t *cmol_session_acquire(cmol_model_t *m) {
    if (!m) return NULL;
    cmol_mutex_lock(&m->pool_lock);
    if (!m->pool_free) {
        cmol_mutex_unlock(&m->pool_lock);
        return NULL;
    }
    int slot = 0;
    while (!(m->pool_free >> slot & 1u)) slot++;
    m->pool_free &= ~(1u << slot);
    cmol_mutex_unlock(&m->pool_lock);

    cmol_session_t *s = &m->session_slots[slot];
    cmol_session_reset(s); /* slot may hold a previous owner's conversation */
    return s;
}

void cmol_session_release(cmol_session_t *s) {
    if (!s) return;
    cmol_model_t *m = s->model;
    cmol_mutex_lock(&m->pool_lock);
    m->pool_free |= (1u << s->slot);
    cmol_mutex_unlock(&m->pool_lock);
}

void cmol_session_reset(cmol_session_t *s) {
    if (!s) return;
    s->kvcache.n_tokens = 0;
    s->grammar     = NULL;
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
    s->grammar     = NULL;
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

static void gen_remember(cmol_gen_t *g, const cmol_tokenizer_t *tok, int32_t token) {
    /* Markers such as <tool_call> aren't repetition.  Penalised, the model
     * spells them out with ordinary tokens instead. */
    if (is_special(tok, token)) return;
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
        if (n == CMOL_ERR_TRUNC) return CMOL_ERR_CTX_FULL;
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
        gen_remember(g, tok, s->token_buf[i]);

    return CMOL_OK;
}

cmol_err_t cmol_session_constrain(cmol_session_t *s, const cmol_grammar_t *g,
                                  const char *so_far) {
    if (!s) return CMOL_ERR_ARGS;
    s->grammar = NULL;
    if (!g) return CMOL_OK;
    cmol_grammar_start(g, &s->gstate);
    if (so_far && !cmol_grammar_read(g, &s->gstate, &s->gstate, so_far, 0))
        return CMOL_ERR_ARGS;
    s->grammar = g;
    return CMOL_OK;
}

/* Does the session's grammar allow this token?  Updates the state if `keep`. */
static int gen_allowed(cmol_session_t *s, int32_t id, int keep) {
    const cmol_tokenizer_t *tok = &s->model->tokenizer;
    const char             *text;
    if (cmol_tokenizer_is_stop(tok, id)) return s->gstate.done;
    text = id < tok->vocab_size ? cmol_tokenizer_decode_token(tok, id) : NULL;
    if (!text || !*text) return 0;
    return cmol_grammar_read(s->grammar, &s->gstate, keep ? &s->gstate : NULL,
                             text, is_special(tok, id));
}

#define GREEDY_TRIES 32
#define BEST_ROUNDS  4

/*
 * cmol_sample for a session with a grammar.  Usually one of the best tokens is
 * allowed, and only those need checking.  If not, look at the next best a few
 * times, then check the whole vocabulary.  That is fast where little is allowed,
 * because most tokens fail on their first byte, but slow (0.2 s on an M1) inside
 * a string, where one of the best nearly always fits.
 * Returns -1 if nothing is allowed.
 */
static int32_t gen_sample_allowed(cmol_session_t *s, float *logits) {
    const cmol_gen_params_t *p   = &s->gen.params;
    const cmol_tokenizer_t  *tok = &s->model->tokenizer;
    int          V = s->model->hparams.vocab_size, round, i, n, k = p->top_k;
    token_prob_t best[CMOL_TOPK_BUF];
    float        sum, r;

    if (p->temperature == 0.0f)           k = GREEDY_TRIES;
    else if (k <= 0 || k > CMOL_TOPK_BUF) k = CMOL_TOPK_BUF;

    for (round = 0; round <= BEST_ROUNDS; round++) {
        int found = 0, all = round == BEST_ROUNDS;
        if (all) {
            uint8_t first[32];
            cmol_grammar_first(s->grammar, &s->gstate, first);
            for (i = 0; i < V; i++) {
                const char *text = i < tok->vocab_size ? cmol_tokenizer_decode_token(tok, i) : NULL;
                uint8_t     b    = text ? (uint8_t)*text : 0;
                int         stop = cmol_tokenizer_is_stop(tok, i);
                if (logits[i] == -INFINITY) continue;
                if ((!stop && !(first[b >> 3] >> (b & 7) & 1)) || !gen_allowed(s, i, 0))
                    logits[i] = -INFINITY;
            }
        }
        n = topk_select(logits, V, k, best);
        qsort(best, (size_t)n, sizeof *best, cmp_prob_desc);
        for (i = 0; i < n; i++) {
            if (best[i].val == -INFINITY) break;
            if (!all && !gen_allowed(s, best[i].idx, 0)) {
                logits[best[i].idx] = -INFINITY;
                continue;
            }
            if (p->temperature == 0.0f) return best[i].idx;
            best[found++] = best[i];
        }
        if (!found) continue;

        /* Temperature, top-p and choice, as in cmol_sample */
        r = best[0].val;
        for (i = 0, sum = 0.0f; i < found; i++)
            sum += best[i].val = expf((best[i].val - r) / p->temperature);
        if (p->top_p > 0.0f && p->top_p < 1.0f) {
            float want = p->top_p * sum;
            for (i = 0, sum = 0.0f; i < found && sum < want; i++) sum += best[i].val;
            found = i;
        }
        r = rng_f32(s->gen.rng) * sum;
        for (i = 0; i < found - 1 && r >= best[i].val; i++) r -= best[i].val;
        return best[i].idx;
    }
    return -1;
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
            int        n  = g->n_prompt - g->i_prompt - (g->n_left != 0);
            cmol_err_t rc;
            n  = n >= m->cfg.prefill_chunk ? m->cfg.prefill_chunk : 1;
            rc = cmol_model_prefill(m, s, s->token_buf + g->i_prompt, n, pos);
            if (rc != CMOL_OK) { g->active = 0; return rc; }
            last = g->i_prompt + n == g->n_prompt;
            g->i_prompt += n;
            s->kvcache.n_tokens = pos + n;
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
        if (s->grammar && s->gstate.n == 0) { /* complete: no need to ask */
            g->active = 0;
            if (token && m->tokenizer.n_stop > 0) *token = m->tokenizer.stop_ids[0];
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
    if (s->grammar) {
        next = gen_sample_allowed(s, logits);
        if (next < 0) { g->active = 0; return CMOL_STEP_DONE; }
        if (!cmol_tokenizer_is_stop(&m->tokenizer, next)) gen_allowed(s, next, 1);
    } else {
        next = cmol_sample(logits, m->hparams.vocab_size, &g->params, g->rng);
    }
    if (token) *token = next;

    if (cmol_tokenizer_is_stop(&m->tokenizer, next)) {
        g->active = 0;
        return CMOL_STEP_DONE;
    }

    gen_remember(g, &m->tokenizer, next);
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
