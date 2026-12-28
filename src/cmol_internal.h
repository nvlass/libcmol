/*
 * cmol_internal.h — internal types for libcmol
 *
 * Full struct definitions for the opaque public handles (cmol_model_t,
 * cmol_session_t) plus all shared internal types.
 *
 * Internal header — not part of the public API.
 * Include AFTER cmol.h and platform.h.
 */

#ifndef CMOL_INTERNAL_H
#define CMOL_INTERNAL_H

#include <stdint.h>
#include <stddef.h>

#include "../include/cmol.h"
#include "grammar.h"
#include "platform.h"

/* =========================================================================
 * GGUF quantisation type tags
 *
 * We only list the types we handle; the full GGUF spec has more.
 * ====================================================================== */

typedef enum {
    CMOL_DTYPE_F32  = 0,
    CMOL_DTYPE_F16  = 1,
    CMOL_DTYPE_Q4_0 = 2,
    CMOL_DTYPE_Q4_1 = 3,
    CMOL_DTYPE_Q5_0 = 6,  /* supported: 5-bit blocks of 32, 22 bytes    */
    CMOL_DTYPE_Q8_0 = 8,  /* supported: 8-bit blocks of 32              */
    CMOL_DTYPE_Q4_K = 12, /* supported: 4-bit blocks of 256 (Q4_K_M)   */
    CMOL_DTYPE_Q6_K = 14,
    CMOL_DTYPE_COUNT,
} cmol_dtype_t;

/* =========================================================================
 * Tensor descriptor
 *
 * Points directly into the mmap region — no copies of weight data.
 * ====================================================================== */

#define CMOL_MAX_DIMS        4
#define CMOL_MAX_TENSOR_NAME 96

typedef struct {
    char         name[CMOL_MAX_TENSOR_NAME];
    int          n_dims;
    int64_t      shape[CMOL_MAX_DIMS]; /* shape[0] is the innermost dim  */
    cmol_dtype_t dtype;
    uint64_t     file_offset;          /* byte offset from mmap base     */
    void        *data;                 /* = mmap.data + file_offset      */
    size_t       n_bytes;
} cmol_tensor_t;

/* =========================================================================
 * Model hyperparameters  (extracted from GGUF metadata)
 * ====================================================================== */

typedef struct {
    int     n_layers;
    int     n_heads;               /* query heads                         */
    int     n_kv_heads;            /* key/value heads (< n_heads for GQA) */
    int     d_model;               /* embedding dimension                 */
    int     d_head;                /* attention.key_length, or d_model / n_heads */
    int     d_ffn;                 /* feed-forward inner dimension        */
    int     vocab_size;
    int     model_max_ctx;         /* max context as reported in the GGUF */
    float   rope_freq_base;
    float   rms_norm_eps;
    int32_t bos_token_id;
    int32_t eos_token_id;
    int     tie_embeddings;        /* 1 if lm_head == token_embd          */

    /* SmolLM3 / NoPE hybrid: every no_rope_layer_interval-th layer
     * skips RoPE entirely.  0 means standard RoPE on all layers.
     * Defaults to 4 for smollm3: GGUF files do not record it.           */
    int     no_rope_layer_interval;

    /* YARN context extension (inference-time RoPE scaling).
     * 0 = disabled (use native model_max_ctx).
     * Phase 5 will implement the actual YARN computation.               */
    int     yarn_factor_x100;      /* factor * 100, e.g. 200 for 2.0     */

    int     rope_dim;              /* rope.dimension_count, 0 if absent.
                                    * Must equal d_head.                  */
    int     rope_split;            /* RoPE pairs (i, i+d_head/2) instead of
                                    * (2i, 2i+1); implied by the arch     */

    /* Granite's fixed multipliers; 0 = not used.  attn_scale replaces
     * 1/sqrt(d_head), logits are divided by logit_scale.                 */
    float   embd_scale, residual_scale, attn_scale, logit_scale;

    /* Metadata sizes from cmol_gguf_peek(), used to size the arena.      */
    int     n_vocab_entries;
    int     n_merge_entries;
    size_t  vocab_bytes;           /* tokenizer.ggml.tokens as stored     */
    size_t  meta_bytes;            /* whole key/value section             */

    /* Architecture string from general.architecture, e.g. "llama".     */
    char    arch[32];
} cmol_hparams_t;

/* =========================================================================
 * BPE tokenizer  (loaded from GGUF metadata, stored in arena)
 * ====================================================================== */

/* Token type flags matching GGUF tokenizer.ggml.token_type */
typedef enum {
    CMOL_TOKEN_NORMAL  = 1,
    CMOL_TOKEN_UNKNOWN = 2,
    CMOL_TOKEN_CONTROL = 3,
    CMOL_TOKEN_USER_DEFINED = 4,  /* e.g. <think>, <tool_call> in Qwen3 */
    CMOL_TOKEN_BYTE    = 6,
} cmol_token_type_t;

/* Tokenizer pre-tokenization model (from tokenizer.ggml.model) */
#define CMOL_TOK_LLAMA  0   /* SentencePiece BPE ("llama") — default       */
#define CMOL_TOK_GPT2   1   /* Byte-level GPT-2 BPE ("gpt2", "qwen2", …)  */

#define CMOL_MAX_STOP 8

/* Word-splitting rule applied before byte-level BPE (tokenizer.ggml.pre) */
#define CMOL_PRE_LLAMA3 0   /* llama-bpe, falcon3, smaug-bpe — default     */
#define CMOL_PRE_QWEN2  1   /* as LLAMA3, but digits are split singly      */
#define CMOL_PRE_GPT2   2
#define CMOL_PRE_SMOLLM 3   /* as GPT2, but digits are split singly        */

typedef struct {
    /* ── raw data from GGUF parse (set by gguf.c) ──────────────────── */
    const char       **vocab;        /* [vocab_size] BPE strings in arena  */
    float             *scores;       /* [vocab_size] BPE merge scores      */
    uint8_t           *token_type;   /* [vocab_size] cmol_token_type_t     */
    int                vocab_size;
    int                tok_model;    /* CMOL_TOK_LLAMA or CMOL_TOK_GPT2   */
    int                pre;          /* CMOL_PRE_*, for CMOL_TOK_GPT2     */

    /* BPE merge rules (index = priority; 0 = highest).
     * merge_left[i] + merge_right[i] → some result token.
     * Stored in arena; n_merges ≈ vocab_size - 256. */
    int32_t           *merge_left;
    int32_t           *merge_right;
    int                n_merges;

    int32_t bos_id;
    int32_t eos_id;
    int32_t unk_id;
    int32_t stop_ids[CMOL_MAX_STOP]; /* tokens that end a reply, incl. eos_id */
    int     n_stop;
    int     add_bos;   /* 1 = prepend BOS on encode (default), 0 = don't */

    /* ── built by cmol_tokenizer_build() (set by tokenizer.c) ──────── */
    const char       **decoded_vocab;   /* [vocab_size] ▁→space, <0xNN>→byte */
    int32_t           *vocab_sort_idx;  /* [vocab_size] sorted for str→ID lookup */
    int32_t           *special_ids;     /* [n_special] tokens matched verbatim  */
    int                n_special;
    int32_t           *merge_result;    /* [n_merges]   result token for merge i */
    int32_t           *msort_idx;       /* [n_merges]   sorted for pair→rank lookup */
} cmol_tokenizer_t;

/* =========================================================================
 * KV cache  (per session, carved from arena)
 *
 * Layout (both k and v are contiguous flat arrays):
 *   k[layer][kv_head][pos][dim], see cmol_kv_at().  Attention walks one head
 *   over all positions, so these are kept together: with the heads of a
 *   position together, a Cortex-A72 waits for memory at every step.
 * ====================================================================== */

typedef struct {
    float *k;           /* [n_layers * n_kv_heads * max_tokens * d_head]  */
    float *v;           /* same shape                                      */
    int    n_tokens;    /* current fill position (next write goes here)    */
    int    max_tokens;  /* = cfg.max_ctx                                   */
} cmol_kvcache_t;

/* The most query heads that read the same KV head. */
static inline int cmol_heads_per_kv(const cmol_hparams_t *hp) {
    return (hp->n_heads + hp->n_kv_heads - 1) / hp->n_kv_heads;
}

/* Index in k and v of head `h_kv` of layer `layer` at position `pos`. */
static inline size_t cmol_kv_at(const cmol_hparams_t *hp, const cmol_kvcache_t *kv,
                                int layer, int h_kv, int pos) {
    return (((size_t)layer * hp->n_kv_heads + h_kv) * kv->max_tokens + pos) * hp->d_head;
}

/* =========================================================================
 * Arena allocator
 *
 * Single bump-pointer allocator.  The backing buffer is the one block
 * malloc'd in cmol_load(); everything else uses cmol_arena_alloc().
 * ====================================================================== */

typedef struct {
    uint8_t *base;
    size_t   size;
    size_t   used;
} cmol_arena_t;

/* =========================================================================
 * SIMD kernel dispatch table
 *
 * Set once at cmol_load() time by cmol_kernels_select() in quant.c.
 * Only the quantised matmul inner loop varies by SIMD level; all other
 * ops (RMSNorm, RoPE, SwiGLU, softmax) are cheap enough in scalar.
 *
 * matmul semantics:
 *   out[m][n] = A[m][k] · B[k][n]
 *   A is a quantised weight matrix (dtype); B is a float32 activation.
 *   Caller ensures n % 8 == 0 (SIMD alignment requirement).
 * ====================================================================== */

typedef void (*cmol_matmul_fn_t)(
        float        *out,     /* output [m * n], float32                */
        const void   *a,       /* weight [m * k], quantised              */
        const float  *b,       /* input  [k * n], float32                */
        int           m,       /* rows of A / output                     */
        int           k,       /* inner dimension                        */
        int           n,       /* columns of B / output                  */
        cmol_dtype_t  dtype);

/* Four tokens at once, quantised weights only: b holds 4 vectors of k values
 * one after the other.  The m results of token t start at out + t * stride. */
typedef void (*cmol_matmul4_fn_t)(float *out, int stride, const void *a,
                                  const float *b, int m, int k, cmol_dtype_t dtype);

/* How to split the current pass over several cores. */
typedef struct {
    cmol_parallel_fn_t fn;
    void              *ud;
    int                n;    /* < 2: one core, fn is not used */
} cmol_cores_t;

static inline void cmol_run_split(const cmol_cores_t *c, cmol_task_fn_t task, void *arg) {
    if (c->n > 1) c->fn(c->ud, task, arg, c->n);
    else          task(arg, 0, 1);
}

/* Where share i of n starts; share i ends where i + 1 starts.  Multiples of
 * `unit`, except the end. */
static inline int cmol_share(int total, int i, int n, int unit) {
    return i >= n ? total : (int)((long long)total * i / n) / unit * unit;
}

typedef struct {
    cmol_matmul_fn_t  matmul;
    cmol_matmul4_fn_t matmul4; /* NULL: this CPU's kernel has none */
    const char      *name;    /* avx512|avx2|neon-dotprod|neon|scalar     */
    cmol_cores_t      cores;   /* set for each pass, see model_run()       */
} cmol_kernels_t;

/* =========================================================================
 * Full model handle  (opaque struct cmol_model in public API)
 * ====================================================================== */

/* Maximum concurrent sessions; pool bitmask fits in uint32_t. */
#define CMOL_MAX_SESSIONS 32
#define CMOL_MAX_CORES    64

struct cmol_model {
    cmol_hparams_t    hparams;
    cmol_mmap_t       mmap;          /* the GGUF file, mapped or in memory */
    int               owns_mmap;     /* 1 = unmap it in cmol_free()       */
    cmol_tensor_t    *tensors;       /* array[n_tensors] in arena         */
    int               n_tensors;
    cmol_tokenizer_t  tokenizer;
    cmol_kernels_t    kernels;       /* SIMD dispatch, set at load time   */
    cmol_config_t     cfg;           /* copy of the config passed in      */

    /* Arena — the single malloc backing everything below */
    uint8_t          *arena_buf;     /* malloc'd block; NULL if the caller's */
    cmol_arena_t      arena;

    /* Session pool */
    struct cmol_session *session_slots; /* array[cfg.max_sessions]        */
    cmol_mutex_t         pool_lock;
    uint32_t             pool_free;  /* bitmask: bit i set = slot i free  */
};

static inline int cmol_max_cores(const cmol_config_t *c) {
    int n = c->prompt_cores > c->reply_cores ? c->prompt_cores : c->reply_cores;
    return n > 1 ? n : 1;
}

/* =========================================================================
 * Session handle  (opaque struct cmol_session in public API)
 * ====================================================================== */

#define CMOL_REPEAT_BUF 128

/* Progress of one cmol_begin() / cmol_step() run. */
typedef struct {
    cmol_gen_params_t params;
    int      active;
    int      n_prompt;      /* prompt tokens in token_buf                   */
    int      i_prompt;      /* next one to read                             */
    int      n_left;        /* tokens still allowed; < 0 = no limit         */
    int32_t  pending;       /* returned to the caller but not yet in the KV
                               cache; -1 = none.  Outlives the run.         */
    uint64_t rng[4];
    int32_t  repeat_buf[CMOL_REPEAT_BUF]; /* ring buffer of recent tokens   */
    int      repeat_n;      /* window size                                  */
    int      repeat_head;   /* next write position (wraps)                  */
    int      repeat_fill;   /* valid entries                                */
} cmol_gen_t;

struct cmol_session {
    cmol_model_t   *model;
    const cmol_grammar_t *grammar; /* what may be generated; NULL = anything */
    cmol_grammar_state_t  gstate;
    cmol_kvcache_t  kvcache;
    float          *scratch;       /* activation scratch for one chunk    */
    size_t          scratch_size;  /* bytes allocated                     */
    cmol_gen_t      gen;
    int32_t        *token_buf;     /* prompt tokens being read            */
    int             token_buf_cap; /* capacity in tokens (= cfg.max_ctx)  */
    int             slot;          /* index in model->session_slots       */
};

/* =========================================================================
 * Internal logging
 *
 * Calls model->cfg.log_fn if set; no-op otherwise.
 * ====================================================================== */

void cmol_log(const cmol_model_t *m, int level, const char *fmt, ...);

#define CMOL_LOGE(m, ...) cmol_log((m), CMOL_LOG_ERROR, __VA_ARGS__)
#define CMOL_LOGW(m, ...) cmol_log((m), CMOL_LOG_WARN,  __VA_ARGS__)
#define CMOL_LOGI(m, ...) cmol_log((m), CMOL_LOG_INFO,  __VA_ARGS__)
#define CMOL_LOGD(m, ...) cmol_log((m), CMOL_LOG_DEBUG, __VA_ARGS__)

#endif /* CMOL_INTERNAL_H */
