/*
 * cmol.h — libcmol public API
 *
 * Minimal embeddable inference library for SmolLM3 and smaller variants.
 *
 * Single-header release usage:
 *   Define CMOL_IMPLEMENTATION in exactly one translation unit before
 *   including this file.  In all other files, include without the define.
 *
 *     // myapp.c
 *     #define CMOL_IMPLEMENTATION
 *     #include "cmol.h"
 *
 * Multi-file (source tree) usage:
 *   Include cmol.h normally and link against libcmol.a or cmol.o.
 *
 * Minimal REPL example:
 *
 *   static int print_token(const char *p, size_t n, int eos, void *_) {
 *       if (!eos) fwrite(p, 1, n, stdout);
 *       return 0;
 *   }
 *   int main(void) {
 *       cmol_config_t    cfg = CMOL_DEFAULT_CONFIG;
 *       cmol_gen_params_t p  = CMOL_DEFAULT_PARAMS;
 *       cmol_model_t  *m = cmol_load("smollm3.gguf", &cfg, NULL);
 *       cmol_session_t *s = cmol_session_acquire(m);
 *       char line[512];
 *       while (fgets(line, sizeof line, stdin))
 *           cmol_generate(s, line, &p, print_token, NULL);
 *       cmol_session_release(s);
 *       cmol_free(m);
 *   }
 */

#ifndef CMOL_H
#define CMOL_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* =========================================================================
 * Version
 * ====================================================================== */

#define CMOL_VERSION_MAJOR  0
#define CMOL_VERSION_MINOR  1
#define CMOL_VERSION_PATCH  0
#define CMOL_VERSION_STRING "0.1.0"

/* =========================================================================
 * Error codes
 *
 * All negative values are errors; CMOL_OK == 0.
 * Functions that return int use negative cmol_err_t values for errors and
 * non-negative values for counts (e.g. cmol_encode returns token count).
 * ====================================================================== */

typedef enum {
    CMOL_OK              =  0, /* success                                  */
    CMOL_ERR_OOM         = -1, /* arena or system out of memory            */
    CMOL_ERR_IO          = -2, /* file open / mmap failed                  */
    CMOL_ERR_INVALID     = -3, /* malformed or corrupt file                */
    CMOL_ERR_UNSUPPORTED = -4, /* unsupported quant type or architecture   */
    CMOL_ERR_NO_SESSION  = -5, /* session pool exhausted — retry later     */
    CMOL_ERR_ARGS        = -6, /* NULL or out-of-range argument            */
    CMOL_ERR_CTX_FULL    = -7, /* KV cache full — call cmol_session_reset  */
    CMOL_ERR_TRUNC       = -8, /* output buffer too small (encode)         */
    CMOL_ERR_MISMATCH    = -9, /* saved by another model or version        */
} cmol_err_t;

/* =========================================================================
 * Logging  (optional)
 *
 * Supply a log callback in cmol_config_t to receive diagnostic messages.
 * NULL = silent.
 * ====================================================================== */

#define CMOL_LOG_ERROR  0
#define CMOL_LOG_WARN   1
#define CMOL_LOG_INFO   2
#define CMOL_LOG_DEBUG  3

typedef void (*cmol_log_fn_t)(int level, const char *msg, void *userdata);

/* =========================================================================
 * Several cores  (optional)
 *
 * libcmol starts no threads.  To use more than one core, supply a function
 * that calls task(arg, i, n) once for every i from 0 to n-1, in any order and
 * at the same time if it can, and returns when all calls have returned.
 * cmol_threads.h has one for POSIX threads.
 *
 * It runs hundreds of times per token, so it has to hand over work within
 * microseconds.  Results don't depend on the number of cores.
 * ====================================================================== */

typedef void (*cmol_task_fn_t)(void *arg, int i, int n);
typedef void (*cmol_parallel_fn_t)(void *userdata, cmol_task_fn_t task,
                                   void *arg, int n);

/* =========================================================================
 * Configuration  (passed to cmol_load)
 * ====================================================================== */

typedef struct {
    int           max_ctx;       /* max context window tokens (≤ 8192)    */
    int           max_sessions;  /* concurrent sessions to pre-allocate   */
    int           prefill_chunk; /* prompt tokens per cmol_step: 4, or 1  */
    cmol_log_fn_t log_fn;        /* optional log callback; NULL = silent  */
    void         *log_ud;        /* passed through to log_fn              */
    cmol_parallel_fn_t parallel; /* NULL = one core                       */
    void         *parallel_ud;   /* passed through to parallel            */
    int           prompt_cores;  /* pieces to split work into: reading    */
    int           reply_cores;   /* replying, often limited by memory     */
                                 /* speed; 0 = same as prompt_cores       */
} cmol_config_t;

/* Sensible defaults for interactive / REPL use */
#define CMOL_DEFAULT_CONFIG \
    { .max_ctx = 2048, .max_sessions = 4, .prefill_chunk = 4, \
      .log_fn = NULL, .log_ud = NULL, .parallel = NULL, .parallel_ud = NULL, \
      .prompt_cores = 1, .reply_cores = 0 }

/* =========================================================================
 * Generation parameters  (passed per-call to cmol_generate)
 * ====================================================================== */

typedef struct {
    float        temperature;    /* 0.0 = greedy                          */
    float        top_p;          /* nucleus cutoff; 1.0 = disabled        */
    int          top_k;          /* 0 = disabled                          */
    int          max_new_tokens; /* -1 = generate until EOS;              */
                                 /* 0 = only read the prompt              */
    unsigned int seed;           /* 0 = non-deterministic (needs a clock: */
                                 /* see CMOL_NO_CLOCK in cmol.mk)         */
    float        repeat_penalty; /* > 1.0 penalises recently-seen tokens; */
                                 /* 1.0 = disabled                        */
    int          repeat_last_n;  /* window of recent tokens to penalise;  */
                                 /* clamped to CMOL_REPEAT_BUF (128)      */
} cmol_gen_params_t;

#define CMOL_DEFAULT_PARAMS \
    { .temperature = 0.8f, .top_p = 0.95f, .top_k = 40, \
      .max_new_tokens = 256, .seed = 0, \
      .repeat_penalty = 1.1f, .repeat_last_n = 64 }

/* =========================================================================
 * Opaque handle types
 * ====================================================================== */

typedef struct cmol_model   cmol_model_t;
typedef struct cmol_session cmol_session_t;

/* =========================================================================
 * Token callback
 *
 * Called once per generated token piece (a UTF-8 text fragment).
 *
 *   piece    — NOT null-terminated; valid for exactly `len` bytes.
 *   len      — byte length of this piece (may be 0 for control tokens).
 *   is_eos   — non-zero when this token ends the reply: the model's EOS or
 *              another end-of-turn token, such as Llama 3's <|eom_id|>.
 *
 * Return 0 to continue generation.
 * Return non-zero to abort early (cmol_generate still returns CMOL_OK).
 * ====================================================================== */

typedef int (*cmol_token_cb_t)(const char *piece, size_t len,
                                int is_eos, void *userdata);

/* =========================================================================
 * Model lifecycle
 * ====================================================================== */

/*
 * cmol_load — load a GGUF model file and allocate all runtime memory.
 *
 * Performs a single malloc to create the arena, then never allocates again.
 * Returns NULL on failure; sets *err (if non-NULL) to the error code.
 *
 * Fails early with CMOL_ERR_OOM if the arena required for the given config
 * cannot be satisfied — use cmol_arena_estimate() to check first on
 * memory-constrained targets (e.g. Raspberry Pi Zero W).
 */
cmol_model_t *cmol_load(const char          *gguf_path,
                         const cmol_config_t *cfg,
                         cmol_err_t          *err);

/*
 * cmol_load_buffer — load a GGUF model that is already in memory, for systems
 * without files, or a model embedded in the program.
 *
 *   gguf       — the whole file, 4-byte aligned.  Used in place, never
 *                modified; must stay valid until cmol_free.
 *   work       — memory for everything else, or NULL to malloc it.  Belongs to
 *                libcmol until cmol_free, which doesn't free it.
 *   work_size  — bytes at `work`; cmol_arena_estimate_buffer says how many are
 *                needed.  CMOL_ERR_OOM if there are too few.
 *
 * On ARM without an MMU, compile with -mno-unaligned-access: weights inside a
 * GGUF are often unaligned.
 */
cmol_model_t *cmol_load_buffer(const void          *gguf,
                                size_t               gguf_size,
                                void                *work,
                                size_t               work_size,
                                const cmol_config_t *cfg,
                                cmol_err_t          *err);

/*
 * cmol_free — release all resources acquired by cmol_load or cmol_load_buffer.
 * Safe to call with NULL.
 */
void cmol_free(cmol_model_t *m);

/* =========================================================================
 * Session management
 *
 * One session = one conversation context with its own KV cache.
 * Sessions are pre-allocated from the arena at cmol_load() time.
 * Each concurrent inference thread needs its own session.
 * ====================================================================== */

/*
 * cmol_session_acquire — obtain a session from the pool.
 *
 * Thread-safe.  The session always starts with an empty KV cache.
 * Returns NULL if all slots are busy (CMOL_ERR_NO_SESSION);
 * the caller is responsible for retrying.
 */
cmol_session_t *cmol_session_acquire(cmol_model_t *m);

/*
 * cmol_session_release — return a session to the pool.
 * The session must not be used after this call.
 */
void cmol_session_release(cmol_session_t *s);

/*
 * cmol_session_reset — clear the KV cache without releasing the slot.
 * Use this to start a fresh conversation without a release/acquire cycle.
 */
void cmol_session_reset(cmol_session_t *s);

/*
 * cmol_session_pos / cmol_session_rewind — return to an earlier point of the
 * conversation without reading everything before it again.
 *
 * cmol_session_pos returns the number of tokens read so far.  Passing that
 * value to cmol_session_rewind later forgets everything read after it, and
 * ends any generation in progress.  Rewinding is instant.
 *
 * For example, read a character description once and reuse it:
 *
 *   params.max_new_tokens = 0;
 *   cmol_generate(s, description, &params, NULL, NULL);
 *   int start = cmol_session_pos(s);
 *   ...
 *   cmol_session_rewind(s, start);
 *
 * cmol_session_rewind returns CMOL_ERR_ARGS if `pos` is negative or beyond
 * the current position.
 */
int        cmol_session_pos(const cmol_session_t *s);
cmol_err_t cmol_session_rewind(cmol_session_t *s, int pos);

/*
 * cmol_session_save / cmol_session_load — keep what a session has read, so
 * that it needn't be read again after a restart.
 *
 * A loaded session continues exactly like the saved one, including a reply that
 * was cut short.  Its context size may differ, if the tokens fit.  Loading
 * replaces what the session held, and doesn't restore cmol_gen_params_t: these
 * are passed to cmol_begin as usual.
 *
 * Data goes through a function of yours, in pieces, in order; nothing is
 * buffered.  It handles all n bytes and returns 0, or non-zero on failure.  You
 * can write data of your own before or after ours.
 *
 * Size: 8 * n_layers * n_kv_heads * d_head bytes per token (46 KB for
 * SmolLM2-135M, 229 KB for Qwen3-0.6B), plus 32.
 *
 * save returns CMOL_ERR_ARGS while a prompt is still being read.
 * load returns, with the session left empty:
 *   CMOL_ERR_MISMATCH  another model, or an incompatible libcmol version
 *   CMOL_ERR_INVALID   not a saved session, or damaged
 *   CMOL_ERR_CTX_FULL  more tokens than this session can hold
 *   CMOL_ERR_IO        your function failed, e.g. at the end of the file
 *
 * The checksum finds damage, not tampering: load only files you trust.
 */
typedef int (*cmol_write_fn_t)(void *ud, const void *data, size_t n);
typedef int (*cmol_read_fn_t) (void *ud, void *data, size_t n);

cmol_err_t cmol_session_save(const cmol_session_t *s, cmol_write_fn_t write, void *ud);
cmol_err_t cmol_session_load(cmol_session_t *s, cmol_read_fn_t read, void *ud);

/* The same with a file name.  An existing file is overwritten; if saving fails,
 * what is left of it is of no use.  CMOL_ERR_UNSUPPORTED with CMOL_NO_FILES. */
cmol_err_t cmol_session_save_file(const cmol_session_t *s, const char *path);
cmol_err_t cmol_session_load_file(cmol_session_t *s, const char *path);

/* A cmol_write_fn_t and cmol_read_fn_t for a FILE *, passed as `ud`. */
int cmol_file_write(void *file, const void *data, size_t n);
int cmol_file_read (void *file, void *data, size_t n);

/* =========================================================================
 * Inference
 * ====================================================================== */

/*
 * cmol_generate — run inference on `prompt`, streaming tokens via on_token.
 *
 *   s         — session (must be acquired and not in use on another thread)
 *   prompt    — null-terminated UTF-8 input text
 *   params    — generation parameters; NULL uses CMOL_DEFAULT_PARAMS
 *   on_token  — called for each generated piece; return non-zero to abort
 *   userdata  — passed through to on_token unchanged
 *
 * Returns CMOL_OK on success (including early abort via callback).
 * The prompt tokens are appended to the session's KV cache; call
 * cmol_session_reset() to start a new conversation.
 * Returns CMOL_ERR_CTX_FULL if the prompt doesn't fit in the space left.
 */
cmol_err_t cmol_generate(cmol_session_t          *s,
                          const char              *prompt,
                          const cmol_gen_params_t *params,
                          cmol_token_cb_t          on_token,
                          void                    *userdata);

/*
 * cmol_begin / cmol_step — the same as cmol_generate, one step at a time and
 * without a callback.  For game loops, schedulers and language bindings.
 *
 * cmol_begin prepares the prompt and copies `params`; it does no inference.
 * Each cmol_step then does at most one forward pass and returns:
 *
 *   CMOL_STEP_PROMPT — read up to four prompt tokens (cmol_session_pos tells how
 *                      many); nothing generated yet
 *   CMOL_STEP_TOKEN  — *token is the next token of the reply
 *   CMOL_STEP_DONE   — finished.  *token is the token that ended the reply, or -1
 *                      if max_new_tokens or the context limit was reached
 *   negative         — a cmol_err_t
 *
 * *token is -1 when there is none.  Turn it into text with cmol_decode_token.
 * You may stop calling cmol_step at any time.  The next cmol_begin continues
 * the conversation; after a reply that was cut short, an empty prompt
 * continues that reply.
 *
 *   cmol_begin(s, prompt, &params);
 *   while ((r = cmol_step(s, &tok)) > 0)
 *       if (r == CMOL_STEP_TOKEN) fputs(cmol_decode_token(m, tok), stdout);
 */
#define CMOL_STEP_DONE   0
#define CMOL_STEP_TOKEN  1
#define CMOL_STEP_PROMPT 2

cmol_err_t cmol_begin(cmol_session_t          *s,
                       const char              *prompt,
                       const cmol_gen_params_t *params);
int        cmol_step(cmol_session_t *s, int32_t *token);

/* =========================================================================
 * Tokenizer
 * ====================================================================== */

/*
 * cmol_encode — convert null-terminated UTF-8 text to token IDs.
 *
 * Writes up to `out_cap` token IDs into `out`.
 * Returns the number of tokens written (>= 0), or a negative cmol_err_t.
 * Returns CMOL_ERR_TRUNC if out_cap was too small (partial result written).
 */
int cmol_encode(cmol_model_t *m,
                const char   *text,
                int32_t      *out,
                int           out_cap);

/*
 * cmol_decode_token — return the UTF-8 string for a single token ID.
 *
 * The returned pointer is valid for the lifetime of the model; do not free.
 * Returns NULL for out-of-range IDs.
 */
const char *cmol_decode_token(cmol_model_t *m, int32_t token_id);

/* =========================================================================
 * Utilities
 * ====================================================================== */

/* Human-readable description of an error code. */
const char *cmol_strerror(cmol_err_t err);

/* Version string, e.g. "0.1.0". */
const char *cmol_version(void);

/*
 * cmol_arena_estimate — compute the arena bytes required to load a model
 * with the given config, without actually loading it.
 *
 * Reads only the GGUF header (fast).  Returns 0 on error.
 * Useful for pre-flight checks on memory-constrained targets.
 */
size_t cmol_arena_estimate(const char *gguf_path, const cmol_config_t *cfg);

/* The same for a model in memory, as passed to cmol_load_buffer. */
size_t cmol_arena_estimate_buffer(const void *gguf, size_t gguf_size,
                                  const cmol_config_t *cfg);

/* =========================================================================
 * Grammars: replies in a given form
 *
 * A grammar in llama.cpp's GBNF notation limits what a model can write, for
 * instance to valid JSON with the right field names:
 *
 *   root ::= "{\"mood\": \"" mood "\", \"gold\": " [0-9]{1,3} "}"
 *   mood ::= "happy" | "grumpy"
 *
 * It decides the form, not whether the content is right: a model that knows
 * no fitting answer still gives one.  Leave it a way out, such as "unknown".
 * See docs/GUIDE.md.
 * ====================================================================== */

typedef struct cmol_grammar cmol_grammar_t;

/*
 * cmol_grammar_compile — prepare a grammar for use.
 *
 *   rules    — GBNF text.  Token references (<[1000]>) aren't supported
 *   more     — further rules, or NULL.  May refer to `rules` and vice versa
 *   start    — the rule a reply has to match; NULL = "root"
 *   buf, cap — memory for the result, which must outlive its use: 8 KB does for
 *              a handful of tools
 *   msg      — receives what is wrong, e.g. "line 3: ::= expected"; may be NULL
 *
 * Returns NULL if something is wrong.  The result lies in `buf`; it doesn't
 * refer to the texts, and any number of sessions can use it at the same time.
 */
const cmol_grammar_t *cmol_grammar_compile(const char *rules, const char *more,
                                           const char *start, void *buf, size_t cap,
                                           char *msg, size_t msg_cap);

/* Check a text: does the grammar match all of it, could it be the start of a
 * match, or neither?  Needs no model. */
#define CMOL_MATCH_NO    0
#define CMOL_MATCH_START 1
#define CMOL_MATCH_FULL  2
int cmol_grammar_match(const cmol_grammar_t *g, const char *text);

/*
 * cmol_session_constrain — from the next generated token on, only write what
 * the grammar allows, and end the reply when it is complete.
 *
 *   g      — NULL = write freely again
 *   so_far — text the model has already written that belongs to the match, or
 *            NULL
 *
 * Can be called at any time, also in the middle of a reply.  cmol_begin leaves
 * it alone: call this again for every reply that should start a new match.
 * Reset, rewind, load and acquire end it.
 *
 * Returns CMOL_ERR_ARGS if the grammar doesn't allow `so_far`; the session then
 * writes freely.  A reply cut short by max_new_tokens is an incomplete match.
 * Special tokens such as <tool_call> are only written where the grammar has
 * them in quotes.
 */
cmol_err_t cmol_session_constrain(cmol_session_t *s, const cmol_grammar_t *g,
                                  const char *so_far);

/* =========================================================================
 * ChatML prompt formatting helpers  (SmolLM2 / SmolLM3 style)
 *
 * These are pure string utilities — no model handle required.
 * They are entirely optional; you can always hand-format prompts and pass
 * them directly to cmol_generate().
 *
 * Both functions behave like snprintf:
 *   - Write at most buf_cap bytes (including the NUL terminator).
 *   - Return the number of bytes that would have been written had buf_cap
 *     been unlimited (not counting the NUL).
 *   - Return CMOL_ERR_TRUNC (negative) when buf_cap is too small; the
 *     buffer is still NUL-terminated.
 *   - Pass buf=NULL / buf_cap=0 to probe the required size.
 * ====================================================================== */

/*
 * cmol_format_chatml — format the opening turn of a ChatML conversation.
 *
 *   system   — system message text.
 *              NULL  → omit the system turn entirely (same as "")
 *              ""    → omit the system turn entirely
 *              other → use verbatim as the system message
 *   user     — user message text (required, must not be NULL)
 *
 * Output (with system):
 *   <|im_start|>system\n{system}<|im_end|>\n
 *   <|im_start|>user\n{user}<|im_end|>\n
 *   <|im_start|>assistant\n
 *
 * Output (system == ""):
 *   <|im_start|>user\n{user}<|im_end|>\n
 *   <|im_start|>assistant\n
 */
int cmol_format_chatml(const char *system, const char *user,
                        char *buf, size_t buf_cap);

/*
 * cmol_format_chatml_turn — format a subsequent user turn in an ongoing
 * session.
 *
 * Our generation loop stops before writing the EOS token (<|im_end|>) into
 * the KV cache, so each continuation must first close the previous assistant
 * turn and then open a new user turn.
 *
 * Output:
 *   <|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n
 */
int cmol_format_chatml_turn(const char *user, char *buf, size_t buf_cap);

/* =========================================================================
 * Single-header implementation
 * ====================================================================== */

#ifdef CMOL_IMPLEMENTATION
/* Injected by `make amalgamate` — do not edit here. */
#endif /* CMOL_IMPLEMENTATION */

#ifdef __cplusplus
}
#endif

#endif /* CMOL_H */
