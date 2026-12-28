/*
 * cmol.h — libcmol single-header release
 *
 * AUTO-GENERATED — do not edit.
 * Regenerate with:  make amalgamate
 *
 * Usage:
 *   In exactly ONE translation unit:
 *       #define CMOL_IMPLEMENTATION
 *       #include "cmol.h"
 *   In all other files:
 *       #include "cmol.h"
 */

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



#ifdef __cplusplus
}
#endif

#ifndef CMOL_NO_CHAT

/*
 * cmol_chat.h — chat, tool-call and thinking formats for libcmol
 *
 * Optional (CMOL_CHAT=0 leaves it out) and built only on the public API in
 * cmol.h, so anything here can be replaced by your own code, one piece at a
 * time:
 *
 *   cmol_chat_*    the whole conversation: queue messages, get labelled output
 *   cmol_prompt_*  only write prompts, in the model's own format
 *   cmol_split_*   only label the output: text, thinking, tool call
 *   cmol_begin / cmol_step   neither: tokens in, tokens out (cmol.h)
 *
 * All of them can be mixed within one conversation.  Nothing allocates.
 * See docs/GUIDE.md for a tutorial.
 */

#ifdef __cplusplus
extern "C" {
#endif

/* =========================================================================
 * Formats
 *
 * The markers a model family was trained with.  Fields may be NULL where a
 * family has no such feature.  Fill in your own for a family not listed.
 * The call_* and think_open / think_close markers can be up to 31 bytes.
 * ====================================================================== */

typedef struct {
    const char *turn_open;     /* before the role name                     */
    const char *turn_text;     /* between role name and text               */
    const char *turn_close;
    const char *tools_open;    /* in the system turn, around the tool list */
    const char *tools_close;
    const char *result_open;   /* around each tool result                  */
    const char *result_close;
    const char *call_open;     /* around each tool call in a reply         */
    const char *call_close;
    const char *call_slip;     /* wrong call_open some models write; ends in
                                  the call's own {                         */
    const char *call_bare;     /* start of a call without call_open; used only
                                  if cmol_split_t.bare_calls is set        */
    const char *think_open;    /* around the thinking part of a reply      */
    const char *think_close;
    const char *think_skip;    /* start of a reply that shouldn't think    */
    const char *think_stop;    /* cuts thinking short                      */
} cmol_chat_format_t;

extern const cmol_chat_format_t cmol_format_plain; /* ChatML only: SmolLM2  */
extern const cmol_chat_format_t cmol_format_qwen3; /* + tools and thinking  */
extern const cmol_chat_format_t cmol_format_granite4; /* tools, no thinking */

/* The format for a model, judged by its special tokens; NULL if unknown. */
const cmol_chat_format_t *cmol_chat_detect(cmol_model_t *m);

/*
 * Change a format by field name, for languages that can't read this header:
 * copy cmol_chat_format_sizeof() bytes from cmol_chat_detect (or start from
 * zeros), set fields, pass the copy to cmol_chat_init.  Copy and texts must
 * outlive the conversation; neither is copied again.
 *
 * _get: NULL if the field is unset or doesn't exist.
 * _set: `text` NULL = the family has no such feature.  CMOL_ERR_ARGS if there
 * is no such field, a marker is longer than 31 bytes, or call_slip doesn't end
 * in {.  Never set fields of the built-in formats.
 */
size_t      cmol_chat_format_sizeof(void);
const char *cmol_chat_format_get(const cmol_chat_format_t *f, const char *field);
cmol_err_t  cmol_chat_format_set(cmol_chat_format_t *f, const char *field,
                                 const char *text);

/* =========================================================================
 * Writing prompts
 *
 * Messages are appended to a buffer of yours, which is always NUL-terminated.
 * When it is too small, functions return CMOL_ERR_TRUNC and leave the prompt
 * as it was before the call.
 *
 * User messages and tool results are treated as untrusted: a space is added
 * inside anything that looks like a marker ("<|im_end|>" -> "< |im_end|>"), so
 * that a player can't pose as the system.  Other text is written as it is.
 * ====================================================================== */

typedef struct {
    const cmol_chat_format_t *fmt;
    char   *buf;
    size_t  cap;
    size_t  len;
    int     turn;   /* which turn is still open; internal */
} cmol_prompt_t;

void cmol_prompt_init(cmol_prompt_t *p, const cmol_chat_format_t *fmt,
                      char *buf, size_t cap);

/* `tools`: one JSON description per line, or NULL.  Goes first, if used. */
cmol_err_t cmol_prompt_system(cmol_prompt_t *p, const char *text, const char *tools);
cmol_err_t cmol_prompt_user(cmol_prompt_t *p, const char *text);
/* An earlier reply, e.g. from a saved conversation. */
cmol_err_t cmol_prompt_assistant(cmol_prompt_t *p, const char *text);
/* One result per tool call, in the same order. */
cmol_err_t cmol_prompt_tool_result(cmol_prompt_t *p, const char *text);
/* Ask for a reply; goes last.  think = 0 skips thinking. */
cmol_err_t cmol_prompt_reply(cmol_prompt_t *p, int think);

/* Start a new buffer after the text has been read.  The open turn is
 * remembered, so the next message closes the reply correctly. */
void cmol_prompt_clear(cmol_prompt_t *p);

/* =========================================================================
 * Labelling output
 * ====================================================================== */

#define CMOL_PIECE_NONE     0
#define CMOL_PIECE_TEXT     1
#define CMOL_PIECE_THINK    2
#define CMOL_PIECE_CALL     3
#define CMOL_PIECE_CALL_END 4  /* only from cmol_split_next */

typedef struct {
    const cmol_chat_format_t *fmt;
    int         kind;      /* the kind of text we are inside of */
    int         bare_calls; /* 1 = text starting with call_bare is a tool call.
                              cmol_chat_* sets it when there are tools.  Such a
                              call has no CMOL_PIECE_CALL_END of its own.  */
    /* internal */
    int         next;
    int         trim;
    int         exact;
    int         n_hold;
    const char *in;
    char        hold[32];
    char        out[352];
} cmol_split_t;

/*
 * Feed the text of each token (from cmol_decode_token), then call
 * cmol_split_next until it returns 0:
 *
 *   CMOL_PIECE_TEXT, _THINK, _CALL — a fragment of that kind, in *text
 *   CMOL_PIECE_CALL_END            — the tool call is complete
 *
 * Markers are removed, along with the newlines after them.  Models sometimes
 * spell a marker with several ordinary tokens, so text that may turn out to be
 * one is held back until the next tokens; cmol_split_end returns what is left
 * at the end of the reply.  *text is valid until the next call.
 */
void cmol_split_init(cmol_split_t *sp, const cmol_chat_format_t *fmt);
void cmol_split_feed(cmol_split_t *sp, const char *text);
int  cmol_split_next(cmol_split_t *sp, const char **text);
int  cmol_split_end(cmol_split_t *sp, const char **text);

/* =========================================================================
 * Whole conversations
 *
 *   cmol_chat_t       c;
 *   cmol_chat_piece_t piece;
 *   char              buf[4096];
 *
 *   cmol_chat_init(&c, model, session, NULL, buf, sizeof buf);
 *   cmol_chat_system(&c, "You are a grumpy miller.", tools);
 *   cmol_chat_user(&c, "Do you have any flour?");
 *   do {
 *       cmol_chat_begin(&c, &params);
 *       while (cmol_chat_step(&c, &piece) > 0) {
 *           if (piece.kind == CMOL_PIECE_TEXT) fputs(piece.text, stdout);
 *           if (piece.kind == CMOL_PIECE_CALL)
 *               cmol_chat_tool_result(&c, run_tool(piece.text));
 *       }
 *   } while (cmol_chat_pending(&c));
 * ====================================================================== */

typedef struct {
    int         kind;    /* CMOL_PIECE_NONE, _TEXT, _THINK or _CALL         */
    int32_t     token;   /* the token just generated; -1 = none, or still the
                            one from the previous step                      */
    const char *text;    /* never NULL.  TEXT, THINK: a fragment, which may
                            end in the middle of a UTF-8 character.
                            CALL: one complete call, normally JSON.
                            Valid until the next cmol_chat_step or _begin.  */
} cmol_chat_piece_t;

typedef struct {
    cmol_model_t     *model;
    cmol_session_t   *session;
    cmol_prompt_t     prompt;
    cmol_split_t      split;
    cmol_gen_params_t params;
    int               think_limit;
    int               n_think;
    int               n_left;
    int               ended;
    int32_t           end_token;
    size_t            cap;
    size_t            call_len;
    int               call_done;
    int               has_tools;
    const cmol_grammar_t *call_grammar;
    int               constrained;  /* 1 = by call_grammar, -1 = didn't fit */
} cmol_chat_t;

/*
 * `buf` holds queued messages until they are read, and the tool call being
 * received; it must outlive the conversation.  `fmt` NULL = cmol_chat_detect.
 * The session should be fresh.  CMOL_ERR_UNSUPPORTED if the format is unknown.
 */
cmol_err_t cmol_chat_init(cmol_chat_t *c, cmol_model_t *m, cmol_session_t *s,
                          const cmol_chat_format_t *fmt, char *buf, size_t cap);

/* Queue a message.  Same rules as the cmol_prompt_* functions.  A tool result
 * may be queued while the reply is still being generated. */
cmol_err_t cmol_chat_system(cmol_chat_t *c, const char *text, const char *tools);
cmol_err_t cmol_chat_user(cmol_chat_t *c, const char *text);
cmol_err_t cmol_chat_tool_result(cmol_chat_t *c, const char *text);

/* 1 if messages are waiting for the next cmol_chat_begin. */
int cmol_chat_pending(const cmol_chat_t *c);

/* Thinking tokens allowed per reply: -1 = no limit (default), 0 = don't think.
 * No effect on models that don't think. */
void cmol_chat_think_limit(cmol_chat_t *c, int n);

/*
 * Only allow tool calls that fit a grammar (see cmol_grammar_compile), so that
 * they are always valid JSON with existing names.  Text and thinking stay free,
 * and so does the choice whether to call a tool, and which.
 *
 *   rules     — `root` is one call, without the markers around it, such as
 *               {"name": "get_time", "arguments": {}}.  NULL = no grammar
 *   buf, cap, msg, msg_cap — as for cmol_grammar_compile
 *
 * Stays in force until changed.  A call cut short by max_new_tokens is still
 * dropped.  CMOL_ERR_INVALID: the grammar is wrong, see `msg`.
 */
cmol_err_t cmol_chat_call_grammar(cmol_chat_t *c, const char *rules,
                                  void *buf, size_t cap, char *msg, size_t msg_cap);

/*
 * Send the queued messages and start a reply.  With max_new_tokens = 0 the
 * messages are only read.  On CMOL_ERR_CTX_FULL they stay queued.
 */
cmol_err_t cmol_chat_begin(cmol_chat_t *c, const cmol_gen_params_t *params);

/* Like cmol_step, with a labelled piece instead of a token.
 * CMOL_ERR_TRUNC if a tool call doesn't fit in the buffer; the reply ends there.
 * A call the model forgot to close is still returned when the reply ends; if it
 * isn't JSON, it is returned as text.  One cut short by max_new_tokens or a full
 * context is dropped. */
int cmol_chat_step(cmol_chat_t *c, cmol_chat_piece_t *piece);

/*
 * Return to a cmol_session_pos() taken after messages were read with
 * max_new_tokens = 0, and drop anything queued.  For example: read the
 * character description once, then rewind to it for each new visitor.
 */
cmol_err_t cmol_chat_rewind(cmol_chat_t *c, int pos);

/*
 * cmol_session_save / _load for a conversation: also remembers whose turn it is
 * and whether there are tools.  Load into a chat set up with cmol_chat_init and
 * the same format; anything queued is dropped.  Not saved: the format, the
 * grammar, the thinking limit, unread messages.
 *
 * Same errors as the session functions.  save returns CMOL_ERR_ARGS if messages
 * are queued: read them first, with max_new_tokens = 0 if need be.
 */
cmol_err_t cmol_chat_save(const cmol_chat_t *c, cmol_write_fn_t write, void *ud);
cmol_err_t cmol_chat_load(cmol_chat_t *c, cmol_read_fn_t read, void *ud);
cmol_err_t cmol_chat_save_file(const cmol_chat_t *c, const char *path);
cmol_err_t cmol_chat_load_file(cmol_chat_t *c, const char *path);

/* sizeof(cmol_chat_t), for languages that can't read this header. */
size_t cmol_chat_sizeof(void);

#ifdef __cplusplus
}
#endif

#endif /* CMOL_NO_CHAT */

#ifndef CMOL_NO_THREADS

/*
 * cmol_threads.h — a small thread pool for libcmol (POSIX threads)
 *
 *   cmol_threads_t *pool = cmol_threads_create(4);
 *   cmol_config_t   cfg  = CMOL_DEFAULT_CONFIG;
 *   cfg.parallel     = cmol_threads_run;
 *   cfg.parallel_ud  = pool;
 *   cfg.prompt_cores = 4;
 *   cfg.reply_cores  = 2;
 *   ... cmol_load(), use, cmol_free() ...
 *   cmol_threads_free(pool);
 *
 * Optional: any function that fits cmol_parallel_fn_t can take its place.
 * Left out with CMOL_NO_THREADS.
 */

#ifdef __cplusplus
extern "C" {
#endif

typedef struct cmol_threads cmol_threads_t;

/*
 * cmol_threads_create — a pool in which `n` threads work at once: the one that
 * calls cmol_step, and n - 1 new ones.  NULL if they can't be created.
 */
cmol_threads_t *cmol_threads_create(int n);

/* Free every model that uses the pool first.  Safe to call with NULL. */
void cmol_threads_free(cmol_threads_t *pool);

/*
 * cmol_threads_run — the cmol_parallel_fn_t of this pool (the first argument).
 *
 * One caller at a time gets the extra threads.  If two sessions generate at
 * once, the other one does its work on its own thread meanwhile.
 *
 * Between two pieces of work the threads wait busily for a moment (well under
 * a millisecond), then sleep.
 */
void cmol_threads_run(void *pool, cmol_task_fn_t task, void *arg, int n);

#ifdef __cplusplus
}
#endif

#endif /* CMOL_NO_THREADS */

#ifdef CMOL_IMPLEMENTATION

/* ===== src/platform.h ===== */
/*
 * platform.h — OS and CPU abstraction layer for libcmol
 *
 * Provides:
 *   - Memory-mapped file I/O  (POSIX mmap / Windows stubs)
 *   - CPU feature detection   (x86 CPUID / ARM HWCAP / AArch64 mandatory)
 *
 * Internal header — not part of the public API.
 */

#include <stddef.h>
#ifndef CMOL_NO_THREADS
#  include <pthread.h>
#endif

/* =========================================================================
 * Mutex  (does nothing with CMOL_NO_THREADS)
 * ====================================================================== */

#ifndef CMOL_NO_THREADS
typedef pthread_mutex_t cmol_mutex_t;
static inline int  cmol_mutex_init(cmol_mutex_t *l)    { return pthread_mutex_init(l, NULL); }
static inline void cmol_mutex_destroy(cmol_mutex_t *l) { pthread_mutex_destroy(l); }
static inline void cmol_mutex_lock(cmol_mutex_t *l)    { pthread_mutex_lock(l); }
static inline void cmol_mutex_unlock(cmol_mutex_t *l)  { pthread_mutex_unlock(l); }
#else
typedef char cmol_mutex_t;
static inline int  cmol_mutex_init(cmol_mutex_t *l)    { *l = 0; return 0; }
static inline void cmol_mutex_destroy(cmol_mutex_t *l) { (void)l; }
static inline void cmol_mutex_lock(cmol_mutex_t *l)    { (void)l; }
static inline void cmol_mutex_unlock(cmol_mutex_t *l)  { (void)l; }
#endif

/* =========================================================================
 * Memory-mapped file
 * ====================================================================== */

typedef struct {
    void  *data;   /* start of mapped region (read-only)  */
    size_t size;   /* total size in bytes                  */
} cmol_mmap_t;

/*
 * cmol_mmap_open — open `path` and map it into read-only memory.
 * On success, populates *out and returns CMOL_OK.
 * The file descriptor is closed before returning (mapping keeps the data).
 */
cmol_err_t cmol_mmap_open(const char *path, cmol_mmap_t *out);

/*
 * cmol_mmap_close — unmap a previously opened region.
 * Safe to call with a zeroed or already-closed cmol_mmap_t.
 */
void cmol_mmap_close(cmol_mmap_t *m);

/* =========================================================================
 * CPU feature detection
 *
 * Results are used in cmol_kernels_select() (quant.c) to set the SIMD
 * function pointer table once at cmol_load() time.
 *
 * Targets:
 *   x86-64   — CPUID leaf 7 subleaf 0 (AVX2 / AVX-512F)
 *   AArch64  — ASIMD is mandatory; neon is always 1.  dotprod (SDOT) is
 *              optional: sysctl on Apple, AT_HWCAP on Linux
 *   ARMv7    — Linux AT_HWCAP / HWCAP_NEON
 *   ARMv6    — no NEON (Raspberry Pi Zero W); all fields 0
 *   Other    — all fields 0; scalar fallback used
 * ====================================================================== */

typedef struct {
    int avx512f; /* x86: AVX-512 Foundation                */
    int avx2;    /* x86: Advanced Vector Extensions 2      */
    int neon;    /* ARM: NEON (ARMv7) / ASIMD (AArch64)    */
    int dotprod; /* AArch64: SDOT (ARMv8.2+, optional)     */
} cmol_cpu_t;

/*
 * cmol_detect_cpu — query hardware capabilities.
 * Safe to call multiple times; result is idempotent.
 */
cmol_cpu_t cmol_detect_cpu(void);

/* ===== src/grammar.h ===== */
/*
 * grammar.h — GBNF grammars: compiling and matching
 *
 * Internal header — not part of the public API.
 */

/*
 * Everything the grammar allows next, as a set of stacks.  A stack is what is
 * still to be read: its top is always a byte or a byte set, below it are the
 * places to return to.  Alternatives that don't fit are dropped, so a very
 * deeply nested text can't be nested further.
 */
#ifndef CMOL_GRAMMAR_STACKS
#  define CMOL_GRAMMAR_STACKS 64
#endif
#ifndef CMOL_GRAMMAR_DEPTH
#  define CMOL_GRAMMAR_DEPTH 32  /* at most 255 */
#endif

typedef struct {
    int      n;
    int      done;    /* the text read so far is complete */
    uint8_t  depth[CMOL_GRAMMAR_STACKS];
    uint16_t at[CMOL_GRAMMAR_STACKS][CMOL_GRAMMAR_DEPTH];
} cmol_grammar_state_t;

void cmol_grammar_start(const cmol_grammar_t *g, cmol_grammar_state_t *st);

/*
 * Read `text`.  Returns whether the grammar allows it, and if so stores the new
 * state in *to, unless that is NULL.  `to` may be `from`.  literal = 1: only
 * where the grammar has quoted text, not where it has a [class].  That is for
 * special tokens.
 */
int cmol_grammar_read(const cmol_grammar_t *g, const cmol_grammar_state_t *from,
                      cmol_grammar_state_t *to, const char *text, int literal);

/* Which bytes can come next: bit b of bits[b / 8]. */
void cmol_grammar_first(const cmol_grammar_t *g, const cmol_grammar_state_t *st,
                        uint8_t bits[32]);

/* ===== src/cmol_internal.h ===== */
/*
 * cmol_internal.h — internal types for libcmol
 *
 * Full struct definitions for the opaque public handles (cmol_model_t,
 * cmol_session_t) plus all shared internal types.
 *
 * Internal header — not part of the public API.
 * Include AFTER cmol.h and platform.h.
 */

#include <stdint.h>
#include <stddef.h>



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

/* ===== src/arena.h ===== */
/*
 * arena.h — bump-pointer arena allocator
 * Internal header — not part of the public API.
 */

void cmol_arena_init(cmol_arena_t *a, void *buf, size_t size);

/*
 * Allocate `size` bytes aligned to `align` from the arena.
 * `align` must be a power of two.
 * Returns NULL if the arena is exhausted.
 */
void *cmol_arena_alloc(cmol_arena_t *a, size_t size, size_t align);

/* Helper: allocate an array of `count` elements of `elem_size` bytes. */
void *cmol_arena_alloc_n(cmol_arena_t *a, size_t count, size_t elem_size);

/* Reset the arena, making all memory available again (does not zero). */
void cmol_arena_reset(cmol_arena_t *a);

/* Return the number of bytes still available. */
size_t cmol_arena_remaining(const cmol_arena_t *a);

/* ===== src/gguf.h ===== */
/*
 * gguf.h — GGUF file parser
 * Implemented in Phase 1.
 * Internal header — not part of the public API.
 */

/*
 * cmol_gguf_parse — parse an mmap'd GGUF file.
 *
 * Populates hparams, tokenizer, and the tensor array.
 * All variable-length data (strings, vocab, merge rules) is written into
 * `arena`; the tensor data itself stays in the mmap region (no copies).
 *
 * Returns CMOL_OK on success.
 */
cmol_err_t cmol_gguf_parse(const cmol_mmap_t *mmap,
                             cmol_arena_t      *arena,
                             cmol_hparams_t    *hparams,
                             cmol_tensor_t    **tensors_out,
                             int               *n_tensors_out,
                             cmol_tokenizer_t  *tokenizer);

/*
 * cmol_gguf_find_tensor — look up a tensor by name.
 * Returns NULL if not found.
 */
cmol_tensor_t *cmol_gguf_find_tensor(cmol_tensor_t *tensors, int n,
                                      const char *name);

/*
 * cmol_gguf_peek — read only the GGUF header and architecture metadata
 * of an open file, without a full parse.
 *
 * Used by cmol_arena_estimate() to compute memory requirements before
 * committing to a full load.  Returns CMOL_OK on success.
 */
cmol_err_t cmol_gguf_peek(const cmol_mmap_t *mmap,
                           cmol_hparams_t    *hparams_out,
                           size_t            *n_tensors_out);

/*
 * cmol_gguf_check_supported — reject models the forward pass would run
 * incorrectly: unknown architecture, unsupported tensor types, RoPE scaling,
 * partial RoPE, or any tensor we would not use
 * (e.g. bias terms, rope_freqs, extra norms, experts).
 * Returns CMOL_OK or CMOL_ERR_UNSUPPORTED.
 */
cmol_err_t cmol_gguf_check_supported(const cmol_hparams_t *hp,
                                     const cmol_tensor_t  *tensors, int n);

/* ===== src/tokenizer.h ===== */
/*
 * tokenizer.h — BPE tokenizer (SentencePiece variant)
 *
 * Internal header — not part of the public API.
 * Consumers: tokenizer.c (implementation), api.c, tests/test_tokenizer.c.
 *
 * Life-cycle:
 *   1. cmol_gguf_parse()        — fills raw fields (vocab, merge_left/right)
 *   2. cmol_tokenizer_build()   — builds runtime lookup tables in arena
 *   3. cmol_tokenizer_encode()  — BPE encode UTF-8 → token IDs
 *   4. cmol_tokenizer_decode_token() — token ID → UTF-8 piece
 */

/* cmol_arena_t is defined in cmol_internal.h */

/* =========================================================================
 * cmol_tokenizer_build
 *
 * Builds the four runtime lookup tables that encode/decode require:
 *
 *   decoded_vocab[vocab_size]   — decoded form of each token:
 *                                   ▁ prefix  → leading space
 *                                   <0xNN>    → single byte value
 *                                   other     → original vocab string
 *
 *   vocab_sort_idx[vocab_size]  — indices into vocab[], sorted by string;
 *                                 enables O(log V) string→token-ID lookup.
 *
 *   merge_result[n_merges]      — result token ID for merge rule i:
 *                                 vocab[merge_left[i]] + vocab[merge_right[i]]
 *                                 looked up via vocab_sort_idx.
 *
 *   msort_idx[n_merges]         — indices into merge_left/right[], sorted by
 *                                 pack64(left, right); enables O(log M)
 *                                 pair→rank (= merge priority) lookup.
 *
 * All allocations come from `arena`.  Must be called once before encode.
 * Returns CMOL_OK on success, CMOL_ERR_OOM / CMOL_ERR_INVALID on failure.
 * ====================================================================== */
cmol_err_t cmol_tokenizer_build(cmol_tokenizer_t *tok, cmol_arena_t *arena);

/* 1 if `id` ends a reply: EOS, or another end-of-turn / end-of-text token. */
int cmol_tokenizer_is_stop(const cmol_tokenizer_t *tok, int32_t id);

/* =========================================================================
 * cmol_tokenizer_encode
 *
 * BPE-encodes null-terminated UTF-8 `text` to token IDs.
 *
 * Pre-tokenization (CMOL_TOK_LLAMA / SentencePiece):
 *   - Inject one ▁ dummy prefix before the first character.
 *   - Replace each ' ' (space) with ▁.
 *   - Look up each UTF-8 character in the vocab; on miss emit byte-token
 *     fallback (<0xNN>) for each byte of the character.
 *
 * `add_bos`: prepend tok->bos_id as the first output token when non-zero.
 *
 * Returns the number of tokens written (≥ 0), or a negative cmol_err_t:
 *   CMOL_ERR_ARGS        — NULL pointer or out_cap ≤ 0
 *   CMOL_ERR_UNSUPPORTED — cmol_tokenizer_build() not yet called
 *   CMOL_ERR_TRUNC       — out_cap too small (partial result written)
 * ====================================================================== */
int cmol_tokenizer_encode(const cmol_tokenizer_t *tok,
                           const char             *text,
                           int32_t                *out,
                           int                     out_cap,
                           int                     add_bos);

/* =========================================================================
 * cmol_tokenizer_decode_token
 *
 * Returns the UTF-8 string for a single token ID.
 *
 * The returned pointer is into the arena (or into the original vocab string
 * literal for unchanged tokens) and is valid for the lifetime of the model.
 * Do not free.  Returns NULL for out-of-range IDs.
 *
 * If cmol_tokenizer_build() was not yet called, falls back to the raw
 * vocab string (▁ not converted, byte tokens not expanded).
 * ====================================================================== */
const char *cmol_tokenizer_decode_token(const cmol_tokenizer_t *tok,
                                         int32_t                 token_id);

/* ===== src/quant.h ===== */
/*
 * quant.h — quantisation kernels and SIMD dispatch
 * Implemented in Phase 4.
 * Internal header — not part of the public API.
 */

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

/* ===== src/attn.h ===== */
/*
 * attn.h — grouped-query attention with KV cache
 * Internal header — not part of the public API.
 *
 * Callers (model.c) are responsible for allocating the scratch buffers
 * and arranging the scratch layout described in model.c.
 */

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

/* ===== src/model.h ===== */
/*
 * model.h — transformer forward pass
 * Implemented in Phase 5.
 * Internal header — not part of the public API.
 */

/*
 * cmol_model_forward — full forward pass for one token at position `pos`.
 *
 * Embedding lookup → N × (RMSNorm + Attention + RMSNorm + SwiGLU FFN)
 *                  → final RMSNorm → LM head
 *
 * Returns a pointer into `session->scratch` holding the logit vector
 * [vocab_size].  Valid until the next call with the same session.
 */
float *cmol_model_forward(const cmol_model_t  *model,
                           struct cmol_session *session,
                           int32_t              token,
                           int                  pos);

/*
 * cmol_model_prefill — as cmol_model_forward, but only fills the KV cache:
 * skips the final norm and LM head.  For prompt tokens before the last one.
 * Reads n tokens at once; n may not exceed the `batch` of cmol_scratch_floats.
 */
cmol_err_t cmol_model_prefill(const cmol_model_t  *model,
                              struct cmol_session *session,
                              const int32_t       *tokens,
                              int                  n,
                              int                  pos);

/* Floats needed in session->scratch (layout: see model.c). */
size_t cmol_scratch_floats(const cmol_hparams_t *hp, int max_ctx, int batch, int cores);

/* ---- Primitive ops exposed for unit testing --------------------------- */

/* in-place RMSNorm: out[i] = x[i] / rms(x) * w[i] */
void cmol_rms_norm(const float *x, const float *w, float *out,
                   int n, float eps);

/* in-place rotary position embedding applied to Q and K buffers */
void cmol_rope_apply(float *q, float *k,
                     int pos, int n_heads, int n_kv_heads,
                     int head_dim, float freq_base);

/* as cmol_rope_apply, but pairs (i, i + head_dim/2) — Qwen style */
void cmol_rope_apply_split(float *q, float *k,
                           int pos, int n_heads, int n_kv_heads,
                           int head_dim, float freq_base);

/* SwiGLU: out[i] = silu(gate[i]) * up[i]  where silu(x) = x * sigmoid(x) */
void cmol_swiglu(const float *gate, const float *up, float *out, int n);

/* softmax in-place over `n` elements */
void cmol_softmax(float *x, int n);

/* ===== src/sampler.h ===== */
/*
 * sampler.h — token sampling (greedy / temperature / top-k / top-p)
 * Implemented in Phase 6.
 * Internal header — not part of the public API.
 */

/*
 * cmol_sample — sample a token ID from a logit vector.
 *
 * `logits` is modified in-place (temperature scaling, softmax).
 * `rng_state` is updated in-place; seed it once with cmol_rng_seed().
 *
 * With temperature == 0.0 the result is always argmax (greedy).
 */
int32_t cmol_sample(float                   *logits,
                     int                      vocab_size,
                     const cmol_gen_params_t *params,
                     uint64_t                *rng_state);

/* ---- xoshiro256** RNG ------------------------------------------------- */

/*
 * cmol_rng_seed — initialise the 256-bit state from a 32-bit seed.
 * seed == 0 uses a time-based seed for non-deterministic output.
 */
void cmol_rng_seed(uint64_t state[4], unsigned int seed);

/* cmol_rng_next — return the next 64-bit value and advance the state. */
uint64_t cmol_rng_next(uint64_t state[4]);

/*
 * cmol_apply_repeat_penalty — discount logits of recently-seen tokens.
 *
 * Applies the standard llama.cpp repetition penalty formula in-place,
 * before temperature scaling and softmax:
 *   logit > 0  →  logit /= penalty
 *   logit ≤ 0  →  logit *= penalty
 *
 * `tokens`   — ring buffer of the last N generated/prompt tokens (IDs).
 *              Any entry with id < 0 or id >= vocab_size is skipped.
 * `n_tokens` — number of valid entries in `tokens` (≤ CMOL_REPEAT_BUF).
 * `penalty`  — multiplier; values ≤ 1.0f are a no-op.
 */
void cmol_apply_repeat_penalty(float *logits, int vocab_size,
                                const int32_t *tokens, int n_tokens,
                                float penalty);

/* ===== src/platform.c ===== */
/*
 * platform.c — OS abstraction implementation
 * Included by src/cmol.c (unity build); do not compile standalone.
 */

/* MADV_SEQUENTIAL is a Linux/BSD extension not visible under strict C99.
 * _DEFAULT_SOURCE (glibc >= 2.19) or _BSD_SOURCE re-exposes it without
 * pulling in the full GNU namespace.  Define before any system header. */
#ifndef _DEFAULT_SOURCE
#  define _DEFAULT_SOURCE
#endif
#ifndef _BSD_SOURCE          /* older glibc (< 2.19, e.g. Raspbian Wheezy) */
#  define _BSD_SOURCE
#endif

/* =========================================================================
 * Memory-mapped file
 * ====================================================================== */

#if defined(CMOL_NO_FILES)

cmol_err_t cmol_mmap_open(const char *path, cmol_mmap_t *out) {
    (void)path; (void)out;
    return CMOL_ERR_UNSUPPORTED;
}

void cmol_mmap_close(cmol_mmap_t *m) { (void)m; }

#elif defined(_WIN32)
/* ---- Windows (stub — implement when Windows target is available) ------- */
#include <windows.h>

cmol_err_t cmol_mmap_open(const char *path, cmol_mmap_t *out) {
    (void)path; (void)out;
    /* TODO: CreateFile → CreateFileMapping → MapViewOfFile */
    return CMOL_ERR_UNSUPPORTED;
}

void cmol_mmap_close(cmol_mmap_t *m) {
    if (!m || !m->data) return;
    /* TODO: UnmapViewOfFile(m->data); CloseHandle(...) */
    m->data = NULL;
    m->size = 0;
}

#else
/* ---- POSIX --------------------------------------------------------------- */

#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>

cmol_err_t cmol_mmap_open(const char *path, cmol_mmap_t *out) {
    if (!path || !out) return CMOL_ERR_ARGS;

    int fd = open(path, O_RDONLY);
    if (fd < 0) return CMOL_ERR_IO;

    struct stat st;
    if (fstat(fd, &st) < 0) { close(fd); return CMOL_ERR_IO; }

    void *data = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd); /* fd can be closed immediately; mapping keeps the data alive */
    if (data == MAP_FAILED) return CMOL_ERR_IO;

    /* Hint to the OS: we'll read sequentially during the parse pass.
     * Guarded: MADV_SEQUENTIAL may be absent on non-Linux POSIX targets
     * even with _DEFAULT_SOURCE (e.g. older musl, OpenBSD). */
#ifdef MADV_SEQUENTIAL
    madvise(data, (size_t)st.st_size, MADV_SEQUENTIAL);
#endif

    out->data = data;
    out->size = (size_t)st.st_size;
    return CMOL_OK;
}

void cmol_mmap_close(cmol_mmap_t *m) {
    if (!m || !m->data) return;
    munmap(m->data, m->size);
    m->data = NULL;
    m->size = 0;
}

#endif /* CMOL_NO_FILES / _WIN32 / POSIX */

/* =========================================================================
 * CPU feature detection
 * ====================================================================== */

/* ---- x86 / x86-64 ------------------------------------------------------- */
#if defined(__x86_64__) || defined(_M_X64)

static void cmol__cpuid(unsigned int leaf, unsigned int subleaf,
                         unsigned int *eax, unsigned int *ebx,
                         unsigned int *ecx, unsigned int *edx) {
#if defined(_MSC_VER)
    int regs[4];
    __cpuidex(regs, (int)leaf, (int)subleaf);
    *eax = (unsigned int)regs[0]; *ebx = (unsigned int)regs[1];
    *ecx = (unsigned int)regs[2]; *edx = (unsigned int)regs[3];
#else
    __asm__ volatile(
        "cpuid"
        : "=a"(*eax), "=b"(*ebx), "=c"(*ecx), "=d"(*edx)
        : "a"(leaf), "c"(subleaf)
    );
#endif
}

cmol_cpu_t cmol_detect_cpu(void) {
    cmol_cpu_t cpu = {0};
    unsigned int eax, ebx, ecx, edx;

    /* Leaf 0: highest supported leaf */
    cmol__cpuid(0, 0, &eax, &ebx, &ecx, &edx);
    if (eax < 7) return cpu; /* no extended feature flags */

    /* Leaf 7, subleaf 0: extended features */
    cmol__cpuid(7, 0, &eax, &ebx, &ecx, &edx);
    cpu.avx2    = (ebx >> 5)  & 1; /* EBX bit  5: AVX2        */
    cpu.avx512f = (ebx >> 16) & 1; /* EBX bit 16: AVX-512F    */

    return cpu;
}

/* ---- AArch64 (Apple Silicon, RPi 3/4 64-bit) ----------------------------- */
#elif defined(__aarch64__)

#if defined(__APPLE__)
#  include <sys/types.h>
#  include <sys/sysctl.h>
#elif defined(__linux__)
#  include <sys/auxv.h>
#  ifndef HWCAP_ASIMDDP
#    define HWCAP_ASIMDDP (1 << 20)
#  endif
#endif

cmol_cpu_t cmol_detect_cpu(void) {
    /* ASIMD (NEON equivalent) is architecturally mandatory on AArch64. */
    cmol_cpu_t cpu = {0};
    cpu.neon = 1;
#if defined(__APPLE__)
    int    has = 0;
    size_t len = sizeof has;
    if (sysctlbyname("hw.optional.arm.FEAT_DotProd", &has, &len, NULL, 0) == 0)
        cpu.dotprod = has != 0;
#elif defined(__linux__)
    cpu.dotprod = (getauxval(AT_HWCAP) & HWCAP_ASIMDDP) != 0;
#endif
    return cpu;
}

/* ---- ARMv7 (NEON optional — check at runtime via AT_HWCAP) --------------- */
#elif defined(__arm__) || defined(__ARM_ARCH)

#if defined(__linux__) && __has_include(<sys/auxv.h>)
#  include <sys/auxv.h>
#  ifndef HWCAP_NEON
#    define HWCAP_NEON (1 << 12)
#  endif
#endif

cmol_cpu_t cmol_detect_cpu(void) {
    cmol_cpu_t cpu = {0};
#if defined(__ARM_NEON)
    /* Compiled with -mfpu=neon: safe to assume NEON is present. */
    cpu.neon = 1;
#elif defined(__linux__) && __has_include(<sys/auxv.h>)
    unsigned long hwcap = getauxval(AT_HWCAP);
    cpu.neon = (hwcap & HWCAP_NEON) != 0;
#endif
    /* ARMv6 (RPi Zero W): __ARM_NEON not defined, getauxval returns 0
     * for HWCAP_NEON → cpu.neon stays 0 → integer fallback selected. */
    return cpu;
}

/* ---- Everything else (scalar fallback) ----------------------------------- */
#else

cmol_cpu_t cmol_detect_cpu(void) {
    cmol_cpu_t cpu = {0};
    return cpu;
}

#endif

/* ===== src/arena.c ===== */
/*
 * arena.c — bump-pointer arena allocator implementation
 * Included by src/cmol.c (unity build); do not compile standalone.
 */

#include <string.h>

void cmol_arena_init(cmol_arena_t *a, void *buf, size_t size) {
    a->base = (uint8_t *)buf;
    a->size = size;
    a->used = 0;
}

void *cmol_arena_alloc(cmol_arena_t *a, size_t size, size_t align) {
    /* align must be a power of two */
    size_t start = (a->used + align - 1u) & ~(align - 1u);
    if (start + size > a->size) return NULL;
    void *ptr = a->base + start;
    a->used = start + size;
    memset(ptr, 0, size); /* zero on allocation — predictable behaviour */
    return ptr;
}

void *cmol_arena_alloc_n(cmol_arena_t *a, size_t count, size_t elem_size) {
    /* Check for overflow before multiplying */
    if (count && elem_size > (size_t)-1 / count) return NULL;
    return cmol_arena_alloc(a, count * elem_size, elem_size < 8 ? elem_size : 8);
}

void cmol_arena_reset(cmol_arena_t *a) {
    a->used = 0;
}

size_t cmol_arena_remaining(const cmol_arena_t *a) {
    return a->size - a->used;
}

/* ===== src/gguf.c ===== */
/*
 * gguf.c — GGUF v2/v3 file parser
 * Included by src/cmol.c (unity build); do not compile standalone.
 *
 * Spec: https://github.com/ggerganov/ggml/blob/master/docs/gguf.md
 *
 * Architecture-prefixed keys (e.g. "llama.context_length") are matched
 * dynamically using the value of "general.architecture", so the same
 * parser handles llama, smollm3, and any future architectures that
 * follow the same structural pattern.
 */


#include <string.h>
#include <stdio.h>
#include <stdlib.h>   /* qsort */

/* =========================================================================
 * Constants
 * ====================================================================== */

#define GGUF_MAGIC  0x46554747u  /* "GGUF" as little-endian uint32        */
#define GGUF_ALIGN  32u          /* default alignment of tensor data       */

/* GGUF metadata value types */
typedef enum {
    GV_UINT8   =  0,
    GV_INT8    =  1,
    GV_UINT16  =  2,
    GV_INT16   =  3,
    GV_UINT32  =  4,
    GV_INT32   =  5,
    GV_FLOAT32 =  6,
    GV_BOOL    =  7,
    GV_STRING  =  8,
    GV_ARRAY   =  9,
    GV_UINT64  = 10,
    GV_INT64   = 11,
    GV_FLOAT64 = 12,
} gv_type_t;

/* Byte widths for scalar GV types (0 = variable-length) */
static const uint8_t GV_WIDTH[] = {1,1,2,2,4,4,4,1,0,0,8,8,8};

/* =========================================================================
 * Metadata keys
 *
 * Architecture-specific keys use a dynamic prefix derived from
 * "general.architecture" (e.g. "llama", "smollm3").
 * Match them with kmatch(key, arch, SUFFIX_*).
 *
 * Non-prefixed keys (general.*, tokenizer.*) use strcmp directly.
 * ====================================================================== */

/* Suffixes for architecture-prefixed keys */
#define SUFFIX_CTX          "context_length"
#define SUFFIX_EMB          "embedding_length"
#define SUFFIX_LAYERS       "block_count"
#define SUFFIX_FFN          "feed_forward_length"
#define SUFFIX_HEADS        "attention.head_count"
#define SUFFIX_KV_HEADS     "attention.head_count_kv"
#define SUFFIX_ROPE_BASE    "rope.freq_base"
#define SUFFIX_RMS_EPS      "attention.layer_norm_rms_epsilon"
#define SUFFIX_VOCAB_SIZE   "vocab_size"
#define SUFFIX_NO_ROPE      "attention.no_rope_layer_interval"
#define SUFFIX_KEY_LENGTH   "attention.key_length"
#define SUFFIX_ROPE_DIM     "rope.dimension_count"
#define SUFFIX_ROPE_SCALING "rope.scaling.type"   /* YARN etc. — Phase 5 */

#define SUFFIX_EMBD_SCALE   "embedding_scale"
#define SUFFIX_RESID_SCALE  "residual_scale"
#define SUFFIX_ATTN_SCALE   "attention.scale"
#define SUFFIX_LOGIT_SCALE  "logit_scale"
#define SUFFIX_USE_ROPE     "rope.scaling.finetuned" /* Granite only: 0 = no RoPE */

/* Non-prefixed keys */
#define K_ARCH        "general.architecture"
#define K_TOK_TOKENS  "tokenizer.ggml.tokens"
#define K_TOK_SCORES  "tokenizer.ggml.scores"
#define K_TOK_TYPES   "tokenizer.ggml.token_type"
#define K_TOK_MERGES  "tokenizer.ggml.merges"
#define K_TOK_MODEL   "tokenizer.ggml.model"
#define K_TOK_PRE     "tokenizer.ggml.pre"
#define K_TOK_BOS     "tokenizer.ggml.bos_token_id"
#define K_TOK_EOS     "tokenizer.ggml.eos_token_id"
#define K_TOK_EOT     "tokenizer.ggml.eot_token_id"
#define K_TOK_EOM     "tokenizer.ggml.eom_token_id"
#define K_TOK_UNK     "tokenizer.ggml.unknown_token_id"
#define K_TOK_ADD_BOS "tokenizer.ggml.add_bos_token"

/* =========================================================================
 * Dynamic key matching
 *
 * kmatch(key, arch, suffix) returns 1 iff key == arch + "." + suffix.
 * Example: kmatch("smollm3.block_count", "smollm3", "block_count") → 1
 *          kmatch("llama.block_count",   "smollm3", "block_count") → 0
 * No allocation — pure character-by-character comparison.
 * ====================================================================== */

static int kmatch(const char *key, const char *arch, const char *suffix) {
    /* match arch prefix */
    while (*arch && *key == *arch) { key++; arch++; }
    if (*arch || *key != '.') return 0;
    key++; /* skip '.' */
    /* match suffix */
    while (*suffix && *key == *suffix) { key++; suffix++; }
    return !*suffix && !*key;
}

/* =========================================================================
 * Cursor — sequential reader over the mmap'd region
 * ====================================================================== */

typedef struct {
    const uint8_t *base;
    size_t         size;
    size_t         pos;
    int            err;   /* sticky: once set, reads return 0 / NULL      */
} gcur_t;

static void gcur_init(gcur_t *c, const void *data, size_t size) {
    c->base = (const uint8_t *)data;
    c->size = size;
    c->pos  = 0;
    c->err  = 0;
}

static int gcur_check(gcur_t *c, size_t n) {
    if (!c->err && c->pos + n <= c->size) return 1;
    c->err = 1;
    return 0;
}

#define GCUR_READ_FN(T, suffix)                           \
static T gcur_##suffix(gcur_t *c) {                       \
    T v = (T)0;                                           \
    if (!gcur_check(c, sizeof(T))) return v;              \
    memcpy(&v, c->base + c->pos, sizeof(T));              \
    c->pos += sizeof(T);                                  \
    return v;                                             \
}

/* Instantiate only the readers used in gguf.c.
 * Phase 4 (quant.c) will add the remaining widths as needed. */
GCUR_READ_FN(uint8_t,  u8)
GCUR_READ_FN(uint32_t, u32)
GCUR_READ_FN(int32_t,  i32)
GCUR_READ_FN(uint64_t, u64)
GCUR_READ_FN(float,    f32)

/* Read a GGUF string into the arena as a null-terminated C string. */
static const char *gcur_str(gcur_t *c, cmol_arena_t *arena) {
    uint64_t len = gcur_u64(c);
    if (c->err || len > (uint64_t)128 * 1024 * 1024) { c->err = 1; return NULL; }
    if (!gcur_check(c, (size_t)len)) return NULL;
    char *buf = (char *)cmol_arena_alloc(arena, (size_t)len + 1, 1);
    if (!buf) { c->err = 1; return NULL; }
    if (len) memcpy(buf, c->base + c->pos, (size_t)len);
    buf[len] = '\0';
    c->pos += (size_t)len;
    return buf;
}

/* Discard a GGUF string without storing it. */
static void gcur_str_skip(gcur_t *c) {
    uint64_t len = gcur_u64(c);
    if (c->err) return;
    if (!gcur_check(c, (size_t)len)) return;
    c->pos += (size_t)len;
}

/* =========================================================================
 * Value skipping
 * ====================================================================== */

static void skip_scalar(gcur_t *c, gv_type_t t) {
    if (t == GV_STRING) { gcur_str_skip(c); return; }
    uint8_t w = (t < 13) ? GV_WIDTH[t] : 0;
    if (w && gcur_check(c, w)) c->pos += w;
    else if (!w) c->err = 1;
}

static void skip_value(gcur_t *c, gv_type_t t) {
    if (t != GV_ARRAY) { skip_scalar(c, t); return; }
    gv_type_t et = (gv_type_t)gcur_u32(c);
    uint64_t  n  = gcur_u64(c);
    if (c->err) return;
    for (uint64_t i = 0; i < n && !c->err; i++)
        skip_scalar(c, et);
}

/* A setting stored once per layer: its value if all layers agree, else -1. */
static int read_uniform(gcur_t *c) {
    gv_type_t et = (gv_type_t)gcur_u32(c);
    uint64_t  n  = gcur_u64(c), i;
    int       first = 0, same = et == GV_INT32 || et == GV_UINT32;
    for (i = 0; i < n && !c->err; i++) {
        if (!same) { skip_scalar(c, et); continue; }
        int v = gcur_i32(c);
        if (i == 0) first = v;
        else if (v != first) same = 0;
    }
    return same && first >= 0 ? first : -1;
}

/* =========================================================================
 * Tokenizer array readers
 * ====================================================================== */

static cmol_err_t read_tok_vocab(gcur_t *c, cmol_arena_t *a,
                                  cmol_tokenizer_t *tok, uint64_t count) {
    tok->vocab      = (const char **)cmol_arena_alloc_n(a, (size_t)count, sizeof(char *));
    tok->vocab_size = (int)count;
    if (!tok->vocab) return CMOL_ERR_OOM;
    for (uint64_t i = 0; i < count && !c->err; i++) {
        tok->vocab[i] = gcur_str(c, a);
        if (!tok->vocab[i]) return c->err ? CMOL_ERR_INVALID : CMOL_ERR_OOM;
    }
    return c->err ? CMOL_ERR_INVALID : CMOL_OK;
}

static cmol_err_t read_tok_scores(gcur_t *c, cmol_arena_t *a,
                                   cmol_tokenizer_t *tok, uint64_t count) {
    tok->scores = (float *)cmol_arena_alloc_n(a, (size_t)count, sizeof(float));
    if (!tok->scores) return CMOL_ERR_OOM;
    for (uint64_t i = 0; i < count && !c->err; i++)
        tok->scores[i] = gcur_f32(c);
    return c->err ? CMOL_ERR_INVALID : CMOL_OK;
}

static cmol_err_t read_tok_types(gcur_t *c, cmol_arena_t *a,
                                  cmol_tokenizer_t *tok, uint64_t count) {
    tok->token_type = (uint8_t *)cmol_arena_alloc_n(a, (size_t)count, sizeof(uint8_t));
    if (!tok->token_type) return CMOL_ERR_OOM;
    for (uint64_t i = 0; i < count && !c->err; i++)
        tok->token_type[i] = (uint8_t)gcur_i32(c);
    return c->err ? CMOL_ERR_INVALID : CMOL_OK;
}

/* =========================================================================
 * Merge string storage (raw strings, resolved after KV loop)
 * ====================================================================== */

typedef struct {
    const char **strings;
    int          count;
} gguf_merges_t;

static cmol_err_t read_tok_merges_raw(gcur_t *c, cmol_arena_t *a,
                                       gguf_merges_t *m, uint64_t count) {
    m->strings = (const char **)cmol_arena_alloc_n(a, (size_t)count, sizeof(char *));
    if (!m->strings) return CMOL_ERR_OOM;
    m->count = (int)count;
    for (uint64_t i = 0; i < count && !c->err; i++) {
        m->strings[i] = gcur_str(c, a);
        if (!m->strings[i]) return c->err ? CMOL_ERR_INVALID : CMOL_ERR_OOM;
    }
    return c->err ? CMOL_ERR_INVALID : CMOL_OK;
}

/* =========================================================================
 * Merge resolution
 * ====================================================================== */

static const char **g_rsort_vocab;

static int rsort_cmp(const void *a, const void *b) {
    int32_t ia = *(const int32_t *)a, ib = *(const int32_t *)b;
    return strcmp(g_rsort_vocab[ia], g_rsort_vocab[ib]);
}

static int32_t vocab_lookup(const int32_t *idx, int n, const char *piece) {
    int lo = 0, hi = n - 1;
    while (lo <= hi) {
        int mid = (lo + hi) >> 1;
        int c   = strcmp(g_rsort_vocab[idx[mid]], piece);
        if (c == 0) return idx[mid];
        if (c  < 0) lo = mid + 1;
        else        hi = mid - 1;
    }
    return -1;
}

static cmol_err_t resolve_merges(cmol_arena_t     *a,
                                  cmol_tokenizer_t *tok,
                                  const gguf_merges_t *raw) {
    if (!raw->count || !tok->vocab || !tok->vocab_size) return CMOL_OK;

    int32_t *idx = (int32_t *)cmol_arena_alloc_n(a, (size_t)tok->vocab_size, sizeof(int32_t));
    if (!idx) return CMOL_ERR_OOM;
    for (int i = 0; i < tok->vocab_size; i++) idx[i] = (int32_t)i;
    g_rsort_vocab = tok->vocab;
    qsort(idx, (size_t)tok->vocab_size, sizeof(int32_t), rsort_cmp);

    tok->merge_left  = (int32_t *)cmol_arena_alloc_n(a, (size_t)raw->count, sizeof(int32_t));
    tok->merge_right = (int32_t *)cmol_arena_alloc_n(a, (size_t)raw->count, sizeof(int32_t));
    tok->n_merges    = raw->count;
    if (!tok->merge_left || !tok->merge_right) return CMOL_ERR_OOM;

    char tmp[512];
    for (int i = 0; i < raw->count; i++) {
        const char *s   = raw->strings[i];
        const char *sep = strchr(s, ' ');
        if (!sep) { tok->merge_left[i] = tok->merge_right[i] = -1; continue; }
        size_t llen = (size_t)(sep - s);
        if (llen >= sizeof tmp) { tok->merge_left[i] = tok->merge_right[i] = -1; continue; }
        memcpy(tmp, s, llen);
        tmp[llen] = '\0';
        tok->merge_left[i]  = vocab_lookup(idx, tok->vocab_size, tmp);
        tok->merge_right[i] = vocab_lookup(idx, tok->vocab_size, sep + 1);
    }
    return CMOL_OK;
}

/* =========================================================================
 * KV pair dispatcher
 *
 * `arch` is the architecture prefix string (e.g. "llama", "smollm3").
 * It is updated in-place when "general.architecture" is encountered,
 * so callers must initialise it to "llama" as a safe default.
 * ====================================================================== */

static cmol_err_t read_kv(gcur_t *c, cmol_arena_t *a, char *arch,
                           cmol_hparams_t *hp, cmol_tokenizer_t *tok,
                           gguf_merges_t *merges) {
    const char *key = gcur_str(c, a);
    if (!key) return c->err ? CMOL_ERR_INVALID : CMOL_ERR_OOM;

    gv_type_t vtype = (gv_type_t)gcur_u32(c);
    if (c->err) return CMOL_ERR_INVALID;

    /* ---- Architecture detection (general.architecture) --------------- */
    if (!strcmp(key, K_ARCH) && vtype == GV_STRING) {
        const char *s = gcur_str(c, a);
        if (s) {
            strncpy(arch, s, 31);
            arch[31] = '\0';
            strncpy(hp->arch, s, sizeof(hp->arch) - 1);
            hp->arch[sizeof(hp->arch) - 1] = '\0';
        }
        return c->err ? CMOL_ERR_INVALID : CMOL_OK;
    }

    /* ---- Architecture-prefixed scalar uint32 ------------------------- */
    if (vtype == GV_UINT32) {
        uint32_t v = gcur_u32(c);
        if (c->err) return CMOL_ERR_INVALID;
        if      (kmatch(key, arch, SUFFIX_CTX))      hp->model_max_ctx         = (int)v;
        else if (kmatch(key, arch, SUFFIX_EMB))       hp->d_model               = (int)v;
        else if (kmatch(key, arch, SUFFIX_LAYERS))    hp->n_layers              = (int)v;
        else if (kmatch(key, arch, SUFFIX_FFN))       hp->d_ffn                 = (int)v;
        else if (kmatch(key, arch, SUFFIX_HEADS))     hp->n_heads               = (int)v;
        else if (kmatch(key, arch, SUFFIX_KV_HEADS))  hp->n_kv_heads            = (int)v;
        else if (kmatch(key, arch, SUFFIX_VOCAB_SIZE))hp->vocab_size            = (int)v;
        else if (kmatch(key, arch, SUFFIX_NO_ROPE))   hp->no_rope_layer_interval= (int)v;
        else if (kmatch(key, arch, SUFFIX_KEY_LENGTH))hp->d_head                = (int)v;
        else if (kmatch(key, arch, SUFFIX_ROPE_DIM))  hp->rope_dim              = (int)v;
        else if (!strcmp(key, K_TOK_BOS))             tok->bos_id               = (int32_t)v;
        else if (!strcmp(key, K_TOK_EOS))             tok->eos_id               = (int32_t)v;
        else if (!strcmp(key, K_TOK_EOT) || !strcmp(key, K_TOK_EOM)) {
            if (tok->n_stop < CMOL_MAX_STOP) tok->stop_ids[tok->n_stop++] = (int32_t)v;
        }
        else if (!strcmp(key, K_TOK_UNK))             tok->unk_id               = (int32_t)v;
        return CMOL_OK;
    }

    /* ---- Scalar bool (GV_BOOL = 1 byte) ------------------------------- */
    if (vtype == GV_BOOL) {
        uint8_t v = gcur_u8(c);
        if (c->err) return CMOL_ERR_INVALID;
        if (!strcmp(key, K_TOK_ADD_BOS)) tok->add_bos = v ? 1 : 0;
        else if (!v && !strcmp(arch, "granite") && kmatch(key, arch, SUFFIX_USE_ROPE))
            hp->no_rope_layer_interval = 1;
        return CMOL_OK;
    }

    /* ---- Architecture-prefixed scalar float32 ------------------------ */
    if (vtype == GV_FLOAT32) {
        float v = gcur_f32(c);
        if (c->err) return CMOL_ERR_INVALID;
        if      (kmatch(key, arch, SUFFIX_ROPE_BASE)) hp->rope_freq_base = v;
        else if (kmatch(key, arch, SUFFIX_RMS_EPS))   hp->rms_norm_eps   = v;
        else if (kmatch(key, arch, SUFFIX_EMBD_SCALE))  hp->embd_scale     = v;
        else if (kmatch(key, arch, SUFFIX_RESID_SCALE)) hp->residual_scale = v;
        else if (kmatch(key, arch, SUFFIX_ATTN_SCALE))  hp->attn_scale     = v;
        else if (kmatch(key, arch, SUFFIX_LOGIT_SCALE)) hp->logit_scale    = v;
        return CMOL_OK;
    }

    /* ---- Arrays ------------------------------------------------------ */
    if (vtype == GV_ARRAY && kmatch(key, arch, SUFFIX_KV_HEADS)) {
        hp->n_kv_heads = read_uniform(c);
        return c->err ? CMOL_ERR_INVALID : CMOL_OK;
    }

    if (vtype == GV_ARRAY) {
        gv_type_t et    = (gv_type_t)gcur_u32(c);
        uint64_t  count = gcur_u64(c);
        if (c->err) return CMOL_ERR_INVALID;

        if (!strcmp(key, K_TOK_TOKENS) && et == GV_STRING)
            return read_tok_vocab(c, a, tok, count);
        if (!strcmp(key, K_TOK_SCORES) && et == GV_FLOAT32)
            return read_tok_scores(c, a, tok, count);
        if (!strcmp(key, K_TOK_TYPES) && et == GV_INT32)
            return read_tok_types(c, a, tok, count);
        if (!strcmp(key, K_TOK_MERGES) && et == GV_STRING)
            return read_tok_merges_raw(c, a, merges, count);

        /* Skip unknown arrays */
        for (uint64_t i = 0; i < count && !c->err; i++)
            skip_scalar(c, et);
        return c->err ? CMOL_ERR_INVALID : CMOL_OK;
    }

    /* ---- Tokenizer model name (controls pre-tokenization style) ------- */
    if (vtype == GV_STRING && !strcmp(key, K_TOK_MODEL)) {
        const char *s = gcur_str(c, a);
        if (s) tok->tok_model = (strcmp(s, "llama") == 0) ? CMOL_TOK_LLAMA
                                                           : CMOL_TOK_GPT2;
        return c->err ? CMOL_ERR_INVALID : CMOL_OK;
    }

    if (vtype == GV_STRING && !strcmp(key, K_TOK_PRE)) {
        const char *s = gcur_str(c, a);
        if (s) tok->pre = !strcmp(s, "qwen2")  ? CMOL_PRE_QWEN2
                        : !strcmp(s, "smollm") ? CMOL_PRE_SMOLLM
                        : !strcmp(s, "gpt-2")  ? CMOL_PRE_GPT2
                                               : CMOL_PRE_LLAMA3;
        return c->err ? CMOL_ERR_INVALID : CMOL_OK;
    }

    /* ---- YARN / rope scaling (Phase 5) — log intent, skip for now --- */
    if (vtype == GV_STRING && kmatch(key, arch, SUFFIX_ROPE_SCALING)) {
        const char *s = gcur_str(c, a);
        if (s && strcmp(s, "none") != 0)
            hp->yarn_factor_x100 = -1;  /* -1 = "present but unimplemented"  */
        return c->err ? CMOL_ERR_INVALID : CMOL_OK;
    }

    /* ---- Everything else (skip) -------------------------------------- */
    skip_value(c, vtype);
    return c->err ? CMOL_ERR_INVALID : CMOL_OK;
}

/* =========================================================================
 * Architecture support
 * ====================================================================== */

static int arch_supported(const char *arch) {
    return !strcmp(arch, "llama") || !strcmp(arch, "smollm3")
        || !strcmp(arch, "qwen3") || !strcmp(arch, "granite");
}

/* Settings implied by the architecture but absent from the file.
 * The no-RoPE interval is hardcoded in llama.cpp too (models/smollm3.cpp). */
static void arch_defaults(cmol_hparams_t *hp) {
    if (!strcmp(hp->arch, "smollm3") && hp->no_rope_layer_interval == 0)
        hp->no_rope_layer_interval = 4;
    hp->rope_split = !strcmp(hp->arch, "qwen3");
}

static int tensor_name_known(const char *name) {
    static const char *const top[] = {
        "token_embd.weight", "output_norm.weight", "output.weight"
    };
    static const char *const blk[] = {
        "attn_norm.weight", "attn_q.weight", "attn_k.weight", "attn_v.weight",
        "attn_output.weight", "attn_q_norm.weight", "attn_k_norm.weight",
        "ffn_norm.weight", "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight"
    };
    size_t i;
    for (i = 0; i < sizeof top / sizeof top[0]; i++)
        if (!strcmp(name, top[i])) return 1;

    if (strncmp(name, "blk.", 4) != 0) return 0;
    name += 4;
    if (*name < '0' || *name > '9') return 0;
    while (*name >= '0' && *name <= '9') name++;
    if (*name++ != '.') return 0;
    for (i = 0; i < sizeof blk / sizeof blk[0]; i++)
        if (!strcmp(name, blk[i])) return 1;
    return 0;
}

/* =========================================================================
 * Tensor byte-size computation
 * ====================================================================== */

static size_t tensor_nbytes(cmol_dtype_t dtype, int64_t n_elems) {
    switch (dtype) {
        case CMOL_DTYPE_F32:  return (size_t)n_elems * 4;
        case CMOL_DTYPE_F16:  return (size_t)n_elems * 2;
        case CMOL_DTYPE_Q5_0: return (size_t)(n_elems / 32)  * 22;
        case CMOL_DTYPE_Q8_0: return (size_t)(n_elems / 32)  * 34;
        case CMOL_DTYPE_Q4_K: return (size_t)(n_elems / 256) * 144;
        case CMOL_DTYPE_Q6_K: return (size_t)(n_elems / 256) * 210;
        default:               return 0;
    }
}

cmol_err_t cmol_gguf_check_supported(const cmol_hparams_t *hp,
                                     const cmol_tensor_t  *tensors, int n) {
    int i;
    if (!arch_supported(hp->arch))                        return CMOL_ERR_UNSUPPORTED;
    if (hp->n_kv_heads < 0)                               return CMOL_ERR_UNSUPPORTED;
    if (hp->yarn_factor_x100 != 0)                        return CMOL_ERR_UNSUPPORTED;
    if (hp->rope_dim != 0 && hp->rope_dim != hp->d_head)  return CMOL_ERR_UNSUPPORTED;
    for (i = 0; i < n; i++) {
        if (tensor_nbytes(tensors[i].dtype, 256) == 0)    return CMOL_ERR_UNSUPPORTED;
        if (!tensor_name_known(tensors[i].name))          return CMOL_ERR_UNSUPPORTED;
    }
    return CMOL_OK;
}

/* =========================================================================
 * Tensor info reader
 * ====================================================================== */

static cmol_err_t read_tensor_info(gcur_t *c, cmol_arena_t *a, cmol_tensor_t *t) {
    const char *name = gcur_str(c, a);
    if (!name) return c->err ? CMOL_ERR_INVALID : CMOL_ERR_OOM;
    size_t nlen = strlen(name);
    if (nlen >= CMOL_MAX_TENSOR_NAME) nlen = CMOL_MAX_TENSOR_NAME - 1;
    memcpy(t->name, name, nlen);
    t->name[nlen] = '\0';

    uint32_t ndims = gcur_u32(c);
    if (c->err || ndims < 1 || ndims > CMOL_MAX_DIMS) return CMOL_ERR_INVALID;
    t->n_dims = (int)ndims;

    int64_t n_elems = 1;
    for (int i = 0; i < t->n_dims; i++) {
        t->shape[i] = (int64_t)gcur_u64(c);
        n_elems    *= t->shape[i];
    }
    for (int i = t->n_dims; i < CMOL_MAX_DIMS; i++) t->shape[i] = 1;

    t->dtype       = (cmol_dtype_t)gcur_u32(c);
    t->file_offset = gcur_u64(c);
    t->n_bytes     = tensor_nbytes(t->dtype, n_elems);
    t->data        = NULL;

    return c->err ? CMOL_ERR_INVALID : CMOL_OK;
}

/* =========================================================================
 * cmol_gguf_parse
 * ====================================================================== */

cmol_err_t cmol_gguf_parse(const cmol_mmap_t *mmap,
                             cmol_arena_t      *arena,
                             cmol_hparams_t    *hp,
                             cmol_tensor_t    **tensors_out,
                             int               *n_tensors_out,
                             cmol_tokenizer_t  *tok) {
    gcur_t c;
    gcur_init(&c, mmap->data, mmap->size);

    uint32_t magic   = gcur_u32(&c);
    uint32_t version = gcur_u32(&c);
    if (c.err || magic != GGUF_MAGIC)         return CMOL_ERR_INVALID;
    if (version < 2 || version > 3)           return CMOL_ERR_UNSUPPORTED;

    uint64_t n_tensors = gcur_u64(&c);
    uint64_t n_kv      = gcur_u64(&c);
    if (c.err) return CMOL_ERR_INVALID;
    if (n_tensors > 65536 || n_kv > 65536)    return CMOL_ERR_INVALID;

    memset(hp,  0, sizeof *hp);
    memset(tok, 0, sizeof *tok);
    hp->rope_freq_base = 10000.0f;
    hp->rms_norm_eps   = 1e-5f;
    tok->bos_id = tok->eos_id = tok->unk_id = -1;
    tok->add_bos = 1;  /* conservative default; overridden by tokenizer.ggml.add_bos_token */

    /* Architecture prefix — default "llama", overwritten by general.architecture */
    char arch[32] = "llama";
    strncpy(hp->arch, arch, sizeof(hp->arch) - 1);

    gguf_merges_t raw_merges = {NULL, 0};
    for (uint64_t i = 0; i < n_kv; i++) {
        cmol_err_t e = read_kv(&c, arena, arch, hp, tok, &raw_merges);
        if (e != CMOL_OK) return e;
    }
    if (c.err) return CMOL_ERR_INVALID;

    arch_defaults(hp);
    if (hp->n_kv_heads == 0)  hp->n_kv_heads = hp->n_heads;
    if (hp->d_head == 0 && hp->n_heads > 0)
        hp->d_head = hp->d_model / hp->n_heads;
    if (hp->vocab_size == 0)  hp->vocab_size  = tok->vocab_size;
    if (tok->vocab_size == 0) tok->vocab_size  = hp->vocab_size;

    if (raw_merges.count > 0) {
        cmol_err_t e = resolve_merges(arena, tok, &raw_merges);
        if (e != CMOL_OK) return e;
    }

    cmol_tensor_t *tensors = (cmol_tensor_t *)cmol_arena_alloc_n(
            arena, (size_t)n_tensors, sizeof(cmol_tensor_t));
    if (!tensors) return CMOL_ERR_OOM;

    for (uint64_t i = 0; i < n_tensors; i++) {
        cmol_err_t e = read_tensor_info(&c, arena, &tensors[i]);
        if (e != CMOL_OK) return e;
    }
    if (c.err) return CMOL_ERR_INVALID;

    size_t data_off = (c.pos + GGUF_ALIGN - 1u) & ~(size_t)(GGUF_ALIGN - 1u);
    for (uint64_t i = 0; i < n_tensors; i++) {
        size_t off = data_off + (size_t)tensors[i].file_offset;
        if (off + tensors[i].n_bytes > mmap->size) return CMOL_ERR_INVALID;
        tensors[i].data = (uint8_t *)mmap->data + off;
    }

    hp->tie_embeddings = (cmol_gguf_find_tensor(tensors, (int)n_tensors,
                                                 "output.weight") == NULL);

    *tensors_out   = tensors;
    *n_tensors_out = (int)n_tensors;
    return CMOL_OK;
}

/* =========================================================================
 * cmol_gguf_find_tensor
 * ====================================================================== */

cmol_tensor_t *cmol_gguf_find_tensor(cmol_tensor_t *tensors, int n,
                                      const char *name) {
    for (int i = 0; i < n; i++)
        if (strcmp(tensors[i].name, name) == 0) return &tensors[i];
    return NULL;
}

/* =========================================================================
 * cmol_gguf_peek
 * ====================================================================== */

cmol_err_t cmol_gguf_peek(const cmol_mmap_t *mmap,
                           cmol_hparams_t    *hp_out,
                           size_t            *n_tensors_out) {
    if (!mmap || !hp_out || !n_tensors_out) return CMOL_ERR_ARGS;

    gcur_t c;
    gcur_init(&c, mmap->data, mmap->size);

    cmol_err_t err = CMOL_ERR_INVALID;

    uint32_t magic   = gcur_u32(&c);
    uint32_t version = gcur_u32(&c);
    if (c.err || magic != GGUF_MAGIC || version < 2 || version > 3) goto done;

    uint64_t n_tensors = gcur_u64(&c);
    uint64_t n_kv      = gcur_u64(&c);
    if (c.err) goto done;

    cmol_hparams_t hp;
    memset(&hp, 0, sizeof hp);
    hp.rope_freq_base = 10000.0f;
    hp.rms_norm_eps   = 1e-5f;

    /* Architecture prefix — updated when we see general.architecture */
    char arch[32] = "llama";
    memcpy(hp.arch, arch, sizeof hp.arch);

    for (uint64_t i = 0; i < n_kv && !c.err; i++) {
        /* Read key manually (no arena needed for peek) */
        uint64_t klen = gcur_u64(&c);
        if (c.err) break;
        if (!gcur_check(&c, (size_t)klen)) break;

        char key[128] = {0};
        int  have_key = (klen < sizeof key);
        if (have_key) {
            memcpy(key, c.base + c.pos, (size_t)klen);
            key[klen] = '\0';
        }
        c.pos += (size_t)klen;

        gv_type_t vtype = (gv_type_t)gcur_u32(&c);
        if (c.err) break;

        /* Architecture detection — must precede arch-prefixed keys */
        if (have_key && !strcmp(key, K_ARCH) && vtype == GV_STRING) {
            uint64_t alen = gcur_u64(&c);
            if (!c.err && alen < sizeof arch && gcur_check(&c, (size_t)alen)) {
                memcpy(arch, c.base + c.pos, (size_t)alen);
                arch[alen] = '\0';
                memcpy(hp.arch, arch, sizeof hp.arch);
                c.pos += (size_t)alen;
            } else {
                /* alen was already consumed; no supported name is this long */
                err = CMOL_ERR_UNSUPPORTED;
                goto done;
            }
            continue;
        }

        /* Extract scalar architecture values using dynamic prefix */
        if (have_key && vtype == GV_UINT32) {
            uint32_t v = gcur_u32(&c);
            if      (kmatch(key, arch, SUFFIX_CTX))       hp.model_max_ctx          = (int)v;
            else if (kmatch(key, arch, SUFFIX_EMB))        hp.d_model                = (int)v;
            else if (kmatch(key, arch, SUFFIX_LAYERS))     hp.n_layers               = (int)v;
            else if (kmatch(key, arch, SUFFIX_FFN))        hp.d_ffn                  = (int)v;
            else if (kmatch(key, arch, SUFFIX_HEADS))      hp.n_heads                = (int)v;
            else if (kmatch(key, arch, SUFFIX_KV_HEADS))   hp.n_kv_heads             = (int)v;
            else if (kmatch(key, arch, SUFFIX_VOCAB_SIZE)) hp.vocab_size             = (int)v;
            else if (kmatch(key, arch, SUFFIX_NO_ROPE))    hp.no_rope_layer_interval = (int)v;
            else if (kmatch(key, arch, SUFFIX_KEY_LENGTH)) hp.d_head                 = (int)v;
        } else if (have_key && vtype == GV_FLOAT32) {
            float v = gcur_f32(&c);
            if      (kmatch(key, arch, SUFFIX_ROPE_BASE))  hp.rope_freq_base = v;
            else if (kmatch(key, arch, SUFFIX_RMS_EPS))    hp.rms_norm_eps   = v;
        } else if (have_key && vtype == GV_ARRAY && kmatch(key, arch, SUFFIX_KV_HEADS)) {
            hp.n_kv_heads = read_uniform(&c);
        } else if (have_key && vtype == GV_ARRAY &&
                   (!strcmp(key, K_TOK_TOKENS) || !strcmp(key, K_TOK_MERGES))) {
            size_t    start = c.pos;
            gv_type_t et    = (gv_type_t)gcur_u32(&c);
            uint64_t  count = gcur_u64(&c);
            for (uint64_t j = 0; j < count && !c.err; j++) skip_scalar(&c, et);
            if (!strcmp(key, K_TOK_TOKENS)) {
                hp.n_vocab_entries = (int)count;
                hp.vocab_bytes     = c.pos - start;
            } else {
                hp.n_merge_entries = (int)count;
            }
        } else {
            skip_value(&c, vtype);
        }
    }

    if (!c.err && (!arch_supported(hp.arch) || hp.n_kv_heads < 0)) {
        err = CMOL_ERR_UNSUPPORTED;
    } else if (!c.err) {
        arch_defaults(&hp);
        if (hp.n_kv_heads == 0) hp.n_kv_heads = hp.n_heads;
        if (hp.d_head == 0 && hp.n_heads > 0)
            hp.d_head = hp.d_model / hp.n_heads;
        if (hp.vocab_size == 0) hp.vocab_size = hp.n_vocab_entries;
        hp.meta_bytes = c.pos;
        *hp_out        = hp;
        *n_tensors_out = (size_t)n_tensors;
        err = CMOL_OK;
    }

done:
    return err;
}

/* ===== src/tokenizer.c ===== */
/*
 * tokenizer.c — BPE tokenizer
 * Included by src/cmol.c (unity build); do not compile standalone.
 *
 * Supports byte-level BPE (tokenizer.ggml.model = "gpt2": SmolLM2/3, Qwen3)
 * and SentencePiece-style BPE ("llama").
 *
 * Algorithm summary:
 *   1. Pre-tokenize: inject ▁ dummy prefix; replace ' ' with ▁; look up
 *      each UTF-8 character in the vocab (byte fallback on miss).
 *   2. BPE merge loop: O(w²) greedy scan; practical for w ≤ BPE_WORK_MAX.
 *   3. cmol_tokenizer_build() constructs three index arrays so that both
 *      string→ID and pair→rank lookups run in O(log n).
 */


#include <string.h>
#include <stdio.h>
#include <stdlib.h>
#include <limits.h>

/* =========================================================================
 * qsort comparator state — valid only during cmol_tokenizer_build().
 *
 * Not thread-safe for concurrent cmol_load() calls.  In practice, model
 * loading is single-threaded; document this limitation.
 * ====================================================================== */

static const char   **g_bld_vocab;   /* vocab pointer for vocab sort      */
static const int32_t *g_bld_ml;      /* merge_left  for merge sort        */
static const int32_t *g_bld_mr;      /* merge_right for merge sort        */

/* Sort vocab indices by the string they point to. */
static int cmp_vocab_idx(const void *a, const void *b) {
    int32_t ia = *(const int32_t *)a;
    int32_t ib = *(const int32_t *)b;
    return strcmp(g_bld_vocab[ia], g_bld_vocab[ib]);
}

/* Sort merge indices by packed (left<<32 | right). */
static int cmp_merge_idx(const void *a, const void *b) {
    int32_t ia = *(const int32_t *)a;
    int32_t ib = *(const int32_t *)b;
    uint64_t ka = ((uint64_t)(uint32_t)g_bld_ml[ia] << 32) | (uint32_t)g_bld_mr[ia];
    uint64_t kb = ((uint64_t)(uint32_t)g_bld_ml[ib] << 32) | (uint32_t)g_bld_mr[ib];
    if (ka < kb) return -1;
    if (ka > kb) return  1;
    return 0;
}

/* =========================================================================
 * Binary search helpers
 * ====================================================================== */

/*
 * find_token_id — return the vocab index whose string equals `s`, or -1.
 * Requires tok->vocab_sort_idx to be populated by cmol_tokenizer_build().
 */
static int32_t find_token_id(const cmol_tokenizer_t *tok, const char *s) {
    if (!tok->vocab_sort_idx || tok->vocab_size == 0) return -1;
    int lo = 0, hi = tok->vocab_size - 1;
    while (lo <= hi) {
        int     mid = (lo + hi) >> 1;
        int32_t idx = tok->vocab_sort_idx[mid];
        int     cmp = strcmp(tok->vocab[idx], s);
        if (cmp == 0) return idx;
        if (cmp  < 0) lo = mid + 1;
        else          hi = mid - 1;
    }
    return -1;
}

/*
 * find_merge_rank — return the rank (original merge index = priority) of
 * the merge rule (L, R), or -1 if the pair has no merge rule.
 * Rank 0 = highest priority (applied first).
 */
static int32_t find_merge_rank(const cmol_tokenizer_t *tok,
                                int32_t L, int32_t R) {
    if (!tok->msort_idx || tok->n_merges == 0 || L < 0 || R < 0) return -1;
    uint64_t target = ((uint64_t)(uint32_t)L << 32) | (uint32_t)R;
    int lo = 0, hi = tok->n_merges - 1;
    while (lo <= hi) {
        int     mid = (lo + hi) >> 1;
        int32_t idx = tok->msort_idx[mid];
        uint64_t key = ((uint64_t)(uint32_t)tok->merge_left[idx]  << 32)
                     |              (uint32_t)tok->merge_right[idx];
        if (key == target) return idx;   /* idx IS the priority rank */
        if (key  < target) lo = mid + 1;
        else               hi = mid - 1;
    }
    return -1;
}

/* =========================================================================
 * UTF-8 helpers
 * ====================================================================== */

/* Returns the byte length of the UTF-8 sequence that starts with byte `c`. */
static int utf8_seqlen(unsigned char c) {
    if ((c & 0x80) == 0x00) return 1;
    if ((c & 0xE0) == 0xC0) return 2;
    if ((c & 0xF0) == 0xE0) return 3;
    if ((c & 0xF8) == 0xF0) return 4;
    return 1; /* invalid / continuation byte — treat as 1 */
}

/* Parse one UTF-8 codepoint from *p, advancing *p past it. */
static unsigned int utf8_next_cp(const char **p) {
    const unsigned char *u = (const unsigned char *)*p;
    unsigned int cp; int seqlen, i;
    if (!u || !*u) return 0;
    if      (u[0] < 0x80u) { cp = u[0]; seqlen = 1; }
    else if (u[0] < 0xC0u) { (*p)++; return 0xFFFDu; } /* bare continuation */
    else if (u[0] < 0xE0u) { cp = u[0] & 0x1Fu; seqlen = 2; }
    else if (u[0] < 0xF0u) { cp = u[0] & 0x0Fu; seqlen = 3; }
    else                   { cp = u[0] & 0x07u; seqlen = 4; }
    for (i = 1; i < seqlen; i++) {
        if ((u[i] & 0xC0u) != 0x80u) break; /* truncated */
        cp = (cp << 6) | (u[i] & 0x3Fu);
    }
    *p += seqlen;
    return cp;
}

/* Encode Unicode codepoint cp as UTF-8 into buf[]; return byte length (1-4). */
static int cp_to_utf8(unsigned int cp, char buf[4]) {
    if (cp < 0x80u) {
        buf[0] = (char)cp; return 1;
    } else if (cp < 0x800u) {
        buf[0] = (char)(0xC0u | (cp >> 6));
        buf[1] = (char)(0x80u | (cp & 0x3Fu)); return 2;
    } else if (cp < 0x10000u) {
        buf[0] = (char)(0xE0u | (cp >> 12));
        buf[1] = (char)(0x80u | ((cp >> 6) & 0x3Fu));
        buf[2] = (char)(0x80u | (cp & 0x3Fu)); return 3;
    } else {
        buf[0] = (char)(0xF0u | (cp >> 18));
        buf[1] = (char)(0x80u | ((cp >> 12) & 0x3Fu));
        buf[2] = (char)(0x80u | ((cp >> 6)  & 0x3Fu));
        buf[3] = (char)(0x80u | (cp & 0x3Fu)); return 4;
    }
}

/* =========================================================================
 * GPT-2 byte-to-unicode mapping
 *
 * GPT-2 represents each byte 0x00-0xFF as a single Unicode codepoint so
 * that every byte sequence has a lossless text representation:
 *
 *   "Kept" bytes (map to themselves):
 *     0x21-0x7E  (printable ASCII: '!' to '~')
 *     0xA1-0xAC  (¡ to ¬)
 *     0xAE-0xFF  (® to ÿ)
 *
 *   "Extra" bytes (68 values, mapped to U+0100..U+0143 in byte-value order):
 *     0x00-0x20  → U+0100-U+0120  (U+0120 = Ġ = space 0x20)
 *     0x7F       → U+0121
 *     0x80-0xA0  → U+0122-U+0142
 *     0xAD       → U+0143
 * ====================================================================== */

/* Input byte → GPT-2 Unicode codepoint. */
static unsigned int gpt2_byte_to_cp(unsigned char b) {
    if (b <= 0x20u)              return 0x0100u + b;          /* 0x00-0x20 */
    if (b <= 0x7Eu)              return b;                    /* 0x21-0x7E */
    if (b == 0x7Fu)              return 0x0121u;
    if (b <= 0xA0u)              return 0x0122u + (b - 0x80u); /* 0x80-0xA0 */
    if (b == 0xADu)              return 0x0143u;
    return b;                                                  /* kept */
}

/* GPT-2 Unicode codepoint → original byte (inverse of gpt2_byte_to_cp). */
static unsigned char gpt2_cp_to_byte(unsigned int cp) {
    if (cp >= 0x0100u && cp <= 0x0120u) return (unsigned char)(cp - 0x0100u);
    if (cp == 0x0121u)                  return 0x7Fu;
    if (cp >= 0x0122u && cp <= 0x0142u) return (unsigned char)(0x80u + (cp - 0x0122u));
    if (cp == 0x0143u)                  return 0xADu;
    return (unsigned char)(cp & 0xFFu); /* kept bytes pass through */
}

/* =========================================================================
 * cmol_tokenizer_build
 * ====================================================================== */

/* Tokens written verbatim in prompts, never produced by merging. */
static int is_special(const cmol_tokenizer_t *tok, int id) {
    return tok->token_type &&
           (tok->token_type[id] == CMOL_TOKEN_CONTROL ||
            tok->token_type[id] == CMOL_TOKEN_USER_DEFINED) &&
           tok->vocab[id][0] != '\0';
}

int cmol_tokenizer_is_stop(const cmol_tokenizer_t *tok, int32_t id) {
    for (int i = 0; i < tok->n_stop; i++)
        if (tok->stop_ids[i] == id) return 1;
    return 0;
}

static void add_stop(cmol_tokenizer_t *tok, int32_t id) {
    if (id >= 0 && tok->n_stop < CMOL_MAX_STOP && !cmol_tokenizer_is_stop(tok, id))
        tok->stop_ids[tok->n_stop++] = id;
}

/* GGUF names one EOS, but chat models may also end with another token
 * (Llama 3.2: <|eot_id|>, <|eom_id|>, <|end_of_text|>).  Like llama.cpp, find
 * them by text; unlike it, only among special tokens, so that an ordinary
 * "</s>" in generated HTML doesn't end the reply. */
static void find_stop_tokens(cmol_tokenizer_t *tok) {
    static const char *const names[] = {
        "<|im_end|>", "<|endoftext|>", "<|eot_id|>", "<|eom_id|>",
        "<|end_of_text|>", "<|end|>", "<end_of_turn>", "<eos>", "</s>",
    };
    add_stop(tok, tok->eos_id);
    if (!tok->token_type) return;
    for (size_t i = 0; i < sizeof names / sizeof names[0]; i++) {
        int32_t id = find_token_id(tok, names[i]);
        if (id >= 0 && is_special(tok, id)) add_stop(tok, id);
    }
}

cmol_err_t cmol_tokenizer_build(cmol_tokenizer_t *tok, cmol_arena_t *arena) {
    if (!tok || !arena)           return CMOL_ERR_ARGS;
    if (tok->vocab_size == 0)     return CMOL_ERR_INVALID;

    int V = tok->vocab_size;
    int M = tok->n_merges;

    /* ------------------------------------------------------------------
     * 1. vocab_sort_idx[V] — sorted by vocab string for string→ID lookup.
     * ------------------------------------------------------------------ */
    tok->vocab_sort_idx =
        (int32_t *)cmol_arena_alloc_n(arena, (size_t)V, sizeof(int32_t));
    if (!tok->vocab_sort_idx) return CMOL_ERR_OOM;

    for (int i = 0; i < V; i++) tok->vocab_sort_idx[i] = (int32_t)i;
    g_bld_vocab = tok->vocab;
    qsort(tok->vocab_sort_idx, (size_t)V, sizeof(int32_t), cmp_vocab_idx);

    /* ------------------------------------------------------------------
     * 2. msort_idx[M] — sorted by pack64(left, right) for pair→rank.
     * ------------------------------------------------------------------ */
    if (M > 0) {
        tok->msort_idx =
            (int32_t *)cmol_arena_alloc_n(arena, (size_t)M, sizeof(int32_t));
        if (!tok->msort_idx) return CMOL_ERR_OOM;

        for (int i = 0; i < M; i++) tok->msort_idx[i] = (int32_t)i;
        g_bld_ml = tok->merge_left;
        g_bld_mr = tok->merge_right;
        qsort(tok->msort_idx, (size_t)M, sizeof(int32_t), cmp_merge_idx);
    }

    /* ------------------------------------------------------------------
     * 3. merge_result[M] — result token ID for each merge rule.
     *    Concatenate vocab[left] + vocab[right], look up in sorted vocab.
     * ------------------------------------------------------------------ */
    if (M > 0) {
        tok->merge_result =
            (int32_t *)cmol_arena_alloc_n(arena, (size_t)M, sizeof(int32_t));
        if (!tok->merge_result) return CMOL_ERR_OOM;

        char concat[256];
        for (int i = 0; i < M; i++) {
            int32_t L = tok->merge_left[i];
            int32_t R = tok->merge_right[i];
            if (L < 0 || L >= V || R < 0 || R >= V) {
                tok->merge_result[i] = tok->unk_id;
                continue;
            }
            const char *ls = tok->vocab[L];
            const char *rs = tok->vocab[R];
            size_t ll = strlen(ls), rl = strlen(rs);
            if (ll + rl >= sizeof concat) {
                tok->merge_result[i] = tok->unk_id;
                continue;
            }
            memcpy(concat, ls, ll);
            memcpy(concat + ll, rs, rl);
            concat[ll + rl] = '\0';
            int32_t rid = find_token_id(tok, concat);
            tok->merge_result[i] = (rid >= 0) ? rid : tok->unk_id;
        }
    }

    if (tok->token_type) {
        int ns = 0;
        for (int i = 0; i < V; i++) ns += is_special(tok, i);
        tok->special_ids =
            (int32_t *)cmol_arena_alloc_n(arena, (size_t)ns, sizeof(int32_t));
        if (!tok->special_ids) return CMOL_ERR_OOM;
        for (int i = 0; i < V; i++)
            if (is_special(tok, i)) tok->special_ids[tok->n_special++] = i;
    }
    find_stop_tokens(tok);

    /* ------------------------------------------------------------------
     * 4. decoded_vocab[V] — output form of each token:
     *      <0xNN> byte tokens    → single-byte string  "\xNN"
     *      ▁ (U+2581) prefix     → replace ▁ with ' '
     *      everything else       → point directly at vocab[i]
     * ------------------------------------------------------------------ */
    tok->decoded_vocab =
        (const char **)cmol_arena_alloc_n(arena, (size_t)V, sizeof(char *));
    if (!tok->decoded_vocab) return CMOL_ERR_OOM;

    for (int i = 0; i < V; i++) {
        const char *s = tok->vocab[i];

        /* ------------------------------------------------------------------
         * GPT-2 byte-level BPE: every vocab token is a sequence of GPT-2
         * Unicode codepoints; decode each codepoint back to the original byte.
         * Control tokens (special markers) are kept as-is.
         * ------------------------------------------------------------------ */
        if (tok->tok_model == CMOL_TOK_GPT2) {
            int is_ctrl = is_special(tok, i);
            if (!is_ctrl) {
                /* Walk the UTF-8 string, decode each codepoint → byte. */
                char dbuf[256];
                int  dlen = 0;
                const char *p = s;
                while (*p && dlen < (int)sizeof(dbuf) - 1) {
                    unsigned int cp = utf8_next_cp(&p);
                    if (!cp) break;
                    dbuf[dlen++] = (char)gpt2_cp_to_byte(cp);
                }
                dbuf[dlen] = '\0';
                if (dlen > 0) {
                    char *ds = (char *)cmol_arena_alloc(arena,
                                                        (size_t)dlen + 1, 1);
                    if (!ds) return CMOL_ERR_OOM;
                    memcpy(ds, dbuf, (size_t)dlen + 1);
                    tok->decoded_vocab[i] = ds;
                    continue;
                }
            }
            /* Control token or empty decode → alias raw string. */
            tok->decoded_vocab[i] = s;
            continue;
        }

        /* ------------------------------------------------------------------
         * SentencePiece / Llama-style BPE
         * ------------------------------------------------------------------ */

        /* Byte token?  Prefer the token_type flag; fall back to heuristic. */
        int is_byte = tok->token_type &&
                      (tok->token_type[i] == CMOL_TOKEN_BYTE);
        if (!is_byte) {
            /* Heuristic: exactly "<0x??>" — 6 chars */
            int n = (int)strlen(s);
            if (n == 6 && s[0]=='<' && s[1]=='0' && s[2]=='x' && s[5]=='>')
                is_byte = 1;
        }
        if (is_byte) {
            unsigned bv = 0;
            if (sscanf(s, "<0x%02x>", &bv) == 1) {
                char *ds = (char *)cmol_arena_alloc(arena, 2, 1);
                if (!ds) return CMOL_ERR_OOM;
                ds[0] = (char)(unsigned char)bv;
                ds[1] = '\0';
                tok->decoded_vocab[i] = ds;
                continue;
            }
        }

        /* ▁ prefix (U+2581 = 0xE2 0x96 0x81)? */
        if ((unsigned char)s[0] == 0xE2 &&
            (unsigned char)s[1] == 0x96 &&
            (unsigned char)s[2] == 0x81) {
            size_t rest = strlen(s + 3);
            char *ds = (char *)cmol_arena_alloc(arena, rest + 2, 1);
            if (!ds) return CMOL_ERR_OOM;
            ds[0] = ' ';
            if (rest) memcpy(ds + 1, s + 3, rest);
            ds[rest + 1] = '\0';
            tok->decoded_vocab[i] = ds;
            continue;
        }

        /* No transformation needed — alias original string. */
        tok->decoded_vocab[i] = s;
    }

    return CMOL_OK;
}

/* =========================================================================
 * cmol_tokenizer_encode
 * ====================================================================== */

/*
 * Maximum number of initial tokens (before merges) that the working buffer
 * can hold.  One token per UTF-8 byte in the worst case (all byte fallback).
 * Covers prompts up to ~4 KB; O(w²) BPE merge is fast enough for w ≤ 4096.
 */
#define BPE_WORK_MAX 4096

/* UTF-8 encoding of ▁ (U+2581 LOWER ONE EIGHTH BLOCK — SP word boundary) */
static const char SPIECE_PREFIX[4] = "\xe2\x96\x81";  /* 3 bytes + NUL */

/* Longest special token matching verbatim at `p`; returns its ID or -1. */
static int32_t match_special(const cmol_tokenizer_t *tok, const char *p,
                             size_t *len) {
    int32_t best = -1;
    *len = 0;
    for (int i = 0; i < tok->n_special; i++) {
        const char *s = tok->vocab[tok->special_ids[i]];
        if (*s != *p) continue;
        size_t sl = strlen(s);
        if (sl > *len && strncmp(p, s, sl) == 0) {
            *len = sl;
            best = tok->special_ids[i];
        }
    }
    return best;
}

/* Greedy BPE: repeatedly apply the highest-priority merge.  Returns the new
 * length.  O(w²), so callers pass one word at a time where they can. */
static int bpe_merge(const cmol_tokenizer_t *tok, int32_t *work, int w) {
    if (tok->n_merges <= 0 || !tok->merge_result || !tok->msort_idx) return w;
    while (w > 1) {
        int     best_pos  = -1;
        int32_t best_rank = INT32_MAX;
        for (int i = 0; i < w - 1; i++) {
            int32_t rank = find_merge_rank(tok, work[i], work[i + 1]);
            if (rank >= 0 && rank < best_rank) {
                best_rank = rank;
                best_pos  = i;
            }
        }
        if (best_pos < 0) break;
        work[best_pos] = tok->merge_result[best_rank];
        for (int i = best_pos + 1; i < w - 1; i++) work[i] = work[i + 1];
        w--;
    }
    return w;
}

/* =========================================================================
 * Word splitting for byte-level BPE
 *
 * Hand-written equivalents of the regexes llama.cpp uses for each
 * tokenizer.ggml.pre value.  ASCII is exact.  Other scripts use a compact
 * approximation of the Unicode classes: anything not listed is a letter.
 * ====================================================================== */

typedef enum { CH_LETTER, CH_NUMBER, CH_SPACE, CH_OTHER } char_class_t;

typedef struct { unsigned int lo, hi; uint8_t cls; } cp_range_t;

static char_class_t cp_class(unsigned int cp) {
    static const cp_range_t ranges[] = { /* sorted; first match wins */
        { 0x0085, 0x0085, CH_SPACE  }, { 0x00A0, 0x00A0, CH_SPACE  },
        { 0x00AA, 0x00AA, CH_LETTER }, { 0x00B2, 0x00B3, CH_NUMBER },
        { 0x00B5, 0x00B5, CH_LETTER }, { 0x00B9, 0x00B9, CH_NUMBER },
        { 0x00BA, 0x00BA, CH_LETTER }, { 0x00BC, 0x00BE, CH_NUMBER },
        { 0x0080, 0x00BF, CH_OTHER  }, { 0x00D7, 0x00D7, CH_OTHER  },
        { 0x00F7, 0x00F7, CH_OTHER  }, { 0x02C2, 0x02C5, CH_OTHER  },
        { 0x02D2, 0x02DF, CH_OTHER  }, { 0x0300, 0x036F, CH_OTHER  },
        { 0x0375, 0x0375, CH_OTHER  }, { 0x037E, 0x037E, CH_OTHER  },
        { 0x0384, 0x0385, CH_OTHER  }, { 0x0387, 0x0387, CH_OTHER  },
        { 0x0589, 0x058F, CH_OTHER  }, { 0x0591, 0x05CF, CH_OTHER  },
        { 0x05F3, 0x061F, CH_OTHER  }, { 0x064B, 0x065F, CH_OTHER  },
        { 0x0660, 0x0669, CH_NUMBER }, { 0x066A, 0x066D, CH_OTHER  },
        { 0x06F0, 0x06F9, CH_NUMBER }, { 0x0966, 0x096F, CH_NUMBER },
        { 0x1680, 0x1680, CH_SPACE  }, { 0x2000, 0x200A, CH_SPACE  },
        { 0x2028, 0x2029, CH_SPACE  }, { 0x202F, 0x202F, CH_SPACE  },
        { 0x205F, 0x205F, CH_SPACE  }, { 0x2070, 0x2070, CH_NUMBER },
        { 0x2071, 0x2071, CH_LETTER }, { 0x2074, 0x2079, CH_NUMBER },
        { 0x207F, 0x207F, CH_LETTER }, { 0x2080, 0x2089, CH_NUMBER },
        { 0x2150, 0x2189, CH_NUMBER }, { 0x2460, 0x249B, CH_NUMBER },
        { 0x2000, 0x2BFF, CH_OTHER  }, { 0x3000, 0x3000, CH_SPACE  },
        { 0x3001, 0x3004, CH_OTHER  }, { 0x3007, 0x3007, CH_NUMBER },
        { 0x3008, 0x3020, CH_OTHER  }, { 0x3030, 0x3030, CH_OTHER  },
        { 0x30FB, 0x30FB, CH_OTHER  }, { 0xE000, 0xF8FF, CH_OTHER  },
        { 0xFE00, 0xFE6F, CH_OTHER  }, { 0xFF10, 0xFF19, CH_NUMBER },
        { 0xFF01, 0xFF20, CH_OTHER  }, { 0xFF3B, 0xFF40, CH_OTHER  },
        { 0xFF5B, 0xFF65, CH_OTHER  }, { 0xFFFC, 0xFFFD, CH_OTHER  },
        { 0x1F000, 0x1FAFF, CH_OTHER }, { 0xE0000, 0x10FFFF, CH_OTHER },
    };
    if (cp < 0x80) {
        if ((cp >= 'a' && cp <= 'z') || (cp >= 'A' && cp <= 'Z')) return CH_LETTER;
        if (cp >= '0' && cp <= '9')                               return CH_NUMBER;
        if (cp == ' ' || (cp >= 9 && cp <= 13))                   return CH_SPACE;
        return CH_OTHER;
    }
    for (size_t i = 0; i < sizeof ranges / sizeof ranges[0]; i++)
        if (cp >= ranges[i].lo && cp <= ranges[i].hi)
            return (char_class_t)ranges[i].cls;
    return CH_LETTER;
}

/* Class of the character at *p; advances *p past it (never beyond `end`). */
static char_class_t next_class(const char **p, const char *end) {
    const char *s = *p;
    if (end - s < utf8_seqlen((unsigned char)*s)) { *p = end; return CH_OTHER; }
    unsigned int cp = utf8_next_cp(&s);
    *p = s > *p ? s : *p + 1;
    return cp_class(cp);
}

/* Skip up to `max` characters of class `cls`. */
static const char *skip_class(const char *p, const char *end,
                              char_class_t cls, int max) {
    while (p < end && max-- > 0) {
        const char *q = p;
        if (next_class(&q, end) != cls) break;
        p = q;
    }
    return p;
}

/* Length of 's 't 're 've 'm 'll 'd at p, or 0. */
static size_t contraction_len(const char *p, const char *end, int any_case) {
    static const char *const sfx[] = { "s", "t", "re", "ve", "m", "ll", "d" };
    if (*p != '\'') return 0;
    for (size_t i = 0; i < sizeof sfx / sizeof sfx[0]; i++) {
        size_t l = strlen(sfx[i]), j;
        if ((size_t)(end - p) < l + 1) continue;
        for (j = 0; j < l; j++) {
            char ch = p[1 + j];
            if (any_case && ch >= 'A' && ch <= 'Z') ch = (char)(ch + 32);
            if (ch != sfx[i][j]) break;
        }
        if (j == l) return l + 1;
    }
    return 0;
}

/* Byte length of the first word in the non-empty range [p, end). */
static size_t pretok_len(const char *p, const char *end, int pre) {
    int          gpt2 = pre == CMOL_PRE_GPT2 || pre == CMOL_PRE_SMOLLM;
    const char  *after = p, *q, *r;
    char_class_t first = next_class(&after, end);
    char_class_t second = CH_SPACE;
    size_t       n;

    if ((n = contraction_len(p, end, !gpt2)) > 0) return n;
    if (after < end) { q = after; second = next_class(&q, end); }

    if (first == CH_LETTER) return (size_t)(skip_class(p, end, CH_LETTER, INT_MAX) - p);
    if (first == CH_NUMBER) {
        int max = pre == CMOL_PRE_GPT2 ? INT_MAX : pre == CMOL_PRE_LLAMA3 ? 3 : 1;
        return (size_t)(skip_class(p, end, CH_NUMBER, max) - p);
    }
    /* One leading character joins the word: a space for GPT-2, any
     * non-newline symbol or space otherwise. */
    if (second == CH_LETTER && (gpt2 ? *p == ' ' : *p != '\r' && *p != '\n'))
        return (size_t)(skip_class(after, end, CH_LETTER, INT_MAX) - p);
    if (second == CH_NUMBER && *p == ' ' && pre == CMOL_PRE_GPT2)
        return (size_t)(skip_class(after, end, CH_NUMBER, INT_MAX) - p);

    if (first == CH_OTHER || (*p == ' ' && second == CH_OTHER)) {
        q = skip_class(first == CH_OTHER ? p : after, end, CH_OTHER, INT_MAX);
        if (!gpt2) while (q < end && (*q == '\r' || *q == '\n')) q++;
        return (size_t)(q - p);
    }

    /* Whitespace run. */
    q = skip_class(p, end, CH_SPACE, INT_MAX);
    if (!gpt2) {
        for (r = q; r > p; r--)
            if (r[-1] == '\n' || r[-1] == '\r') return (size_t)(r - p);
    }
    if (q == end) return (size_t)(q - p);
    if (pre == CMOL_PRE_SMOLLM) { /* digits were split off first */
        r = q;
        if (next_class(&r, end) == CH_NUMBER) return (size_t)(q - p);
    }
    /* Leave the last space for the next word. */
    for (r = p; ; r = after) {
        after = r;
        next_class(&after, end);
        if (after >= q) break;
    }
    return r > p ? (size_t)(r - p) : (size_t)(q - p);
}

int cmol_tokenizer_encode(const cmol_tokenizer_t *tok,
                           const char             *text,
                           int32_t                *out,
                           int                     out_cap,
                           int                     add_bos) {
    if (!tok || !text || !out || out_cap <= 0) return CMOL_ERR_ARGS;
    if (!tok->vocab_sort_idx || !tok->decoded_vocab)
        return CMOL_ERR_UNSUPPORTED; /* build() not called */

    int n = 0;          /* tokens written to `out`          */
    int overflowed = 0; /* BPE work buffer overflowed       */

    /* Optional BOS special token */
    if (add_bos && tok->bos_id >= 0) {
        if (n >= out_cap) return CMOL_ERR_TRUNC;
        out[n++] = tok->bos_id;
    }

    /* ----------------------------------------------------------------
     * Pre-tokenisation — build the initial token sequence in `work[]`.
     *
     * For CMOL_TOK_LLAMA (SentencePiece):
     *   • Inject one ▁ dummy prefix before the first input character.
     *   • Replace each ASCII space with ▁.
     *   • Look up each resulting UTF-8 character in the vocab via
     *     binary search.  On miss, emit one <0xNN> byte token per byte.
     * ---------------------------------------------------------------- */
    int32_t work[BPE_WORK_MAX];
    int     w = 0;

    /* Emit one character (given as pointer + byte length) into work[]. */
    /* On vocab miss: emit byte fallback tokens. */
#define EMIT_CHAR(ptr, len)  do {                                       \
    char _cb[8];                                                        \
    memcpy(_cb, (ptr), (size_t)(len));                                  \
    _cb[(len)] = '\0';                                                  \
    int32_t _id = find_token_id(tok, _cb);                              \
    if (_id >= 0) {                                                     \
        if (w < BPE_WORK_MAX) work[w++] = _id;                         \
        else overflowed = 1;                                            \
    } else {                                                            \
        int _b;                                                         \
        for (_b = 0; _b < (len) && !overflowed; _b++) {                \
            char _bt[8];                                                \
            snprintf(_bt, sizeof _bt, "<0x%02x>",                      \
                     (unsigned char)(ptr)[_b]);                         \
            int32_t _bid = find_token_id(tok, _bt);                    \
            if (_bid < 0) _bid = tok->unk_id;                          \
            if (_bid >= 0) {                                            \
                if (w < BPE_WORK_MAX) work[w++] = _bid;                \
                else overflowed = 1;                                    \
            }                                                           \
        }                                                               \
    }                                                                   \
} while (0)

    if (tok->tok_model == CMOL_TOK_GPT2) {
        /* Byte-level BPE: special tokens are matched verbatim; the text between
         * them is split into words and each word is merged on its own. */
        const char *p = text;
        while (*p) {
            size_t  slen;
            int32_t sid = match_special(tok, p, &slen);
            if (sid >= 0) {
                if (n >= out_cap) return CMOL_ERR_TRUNC;
                out[n++] = sid;
                p += slen;
                continue;
            }
            const char *end = p + 1;
            while (*end && match_special(tok, end, &slen) < 0) end++;

            while (p < end) {
                const char *word_end = p + pretok_len(p, end, tok->pre);
                w = 0;
                /* Words longer than the buffer are cut: rare, and harmless. */
                for (; p < word_end && w < BPE_WORK_MAX; p++) {
                    char vtok[5];
                    int  vlen = cp_to_utf8(gpt2_byte_to_cp((unsigned char)*p), vtok);
                    vtok[vlen] = '\0';
                    int32_t id = find_token_id(tok, vtok);
                    if (id < 0) id = tok->unk_id;
                    if (id >= 0) work[w++] = id;
                }
                w = bpe_merge(tok, work, w);
                for (int i = 0; i < w; i++) {
                    if (n >= out_cap) return CMOL_ERR_TRUNC;
                    out[n++] = work[i];
                }
            }
        }
        return n;
    } else {
        /* ----------------------------------------------------------------
         * SentencePiece / Llama-style pre-tokenisation:
         * Inject ▁ dummy prefix; replace spaces with ▁; look up UTF-8 chars.
         *
         * Special token handling: before each character, check if any
         * CMOL_TOKEN_CONTROL token matches verbatim at the current position.
         * If so, emit it directly (bypassing BPE) — this handles ChatML
         * delimiters like <|im_start|> and <|im_end|>.
         * ---------------------------------------------------------------- */
        const char *p = text;

        /* Whether we have injected the ▁ prefix yet (only on first real char) */
        int prefix_done = 0;

        while (*p && !overflowed) {
            /* Try control-token match (greedy longest) at current position. */
            size_t  slen;
            int32_t sid = match_special(tok, p, &slen);
            if (sid >= 0) {
                if (w < BPE_WORK_MAX) work[w++] = sid;
                else overflowed = 1;
                p += slen;
                prefix_done = 0; /* next real text needs a fresh ▁ prefix */
                continue;
            }

            /* Normal character: inject ▁ prefix on first character of segment */
            if (!prefix_done && *p != '\0') {
                EMIT_CHAR(SPIECE_PREFIX, 3);
                prefix_done = 1;
            }

            if (*p == ' ') {
                /* Space → ▁ (already handles segment boundary) */
                EMIT_CHAR(SPIECE_PREFIX, 3);
                p++;
            } else {
                int len = utf8_seqlen((unsigned char)*p);
                EMIT_CHAR(p, len);
                p += len;
            }
        }
    }

#undef EMIT_CHAR

    w = bpe_merge(tok, work, w);

    /* ----------------------------------------------------------------
     * Write merged tokens to `out`.
     * ---------------------------------------------------------------- */
    int trunc = overflowed;
    for (int i = 0; i < w; i++) {
        if (n >= out_cap) { trunc = 1; break; }
        out[n++] = work[i];
    }

    return trunc ? CMOL_ERR_TRUNC : n;
}

/* =========================================================================
 * cmol_tokenizer_decode_token
 * ====================================================================== */

const char *cmol_tokenizer_decode_token(const cmol_tokenizer_t *tok,
                                         int32_t                 token_id) {
    if (!tok || token_id < 0 || token_id >= tok->vocab_size) return NULL;
    /* Prefer decoded form (▁→space, byte tokens expanded). */
    if (tok->decoded_vocab) return tok->decoded_vocab[token_id];
    /* Fallback: raw vocab string (build() not yet called). */
    return tok->vocab ? tok->vocab[token_id] : NULL;
}

/* ===== src/quant.c ===== */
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

/* ===== src/model.c ===== */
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

/* ===== src/attn.c ===== */
/*
 * attn.c — grouped-query attention with KV cache
 * Included by src/cmol.c (unity build); do not compile standalone.
 *
 * Depends on helpers defined in model.c (included before this file in
 * the unity build):
 *   cmol__find_blk, cmol__row_bytes
 *   cmol_rms_norm, cmol_rope_apply, cmol_softmax
 */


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

/* ===== src/sampler.c ===== */
/*
 * sampler.c — token sampling (greedy / temperature / top-k / top-p)
 * Included by src/cmol.c (unity build); do not compile standalone.
 *
 * Pipeline for cmol_sample():
 *   temperature == 0  →  greedy argmax, done
 *   scale logits by 1/temperature
 *   softmax → probabilities
 *   top-k   →  keep up to k tokens via min-heap (O(V log k))
 *   sort k tokens descending
 *   top-p   →  find smallest nucleus with cumulative prob ≥ top_p
 *   sample  →  CDF walk over the nucleus
 *
 * When both top-k and top-p are disabled the full vocabulary is sampled
 * via a direct CDF walk over all V probabilities.
 *
 * RNG:   xoshiro256** — 64-bit, period 2^256 - 1, excellent quality.
 * Seed:  splitmix64 expansion of a 32-bit seed; seed=0 uses time(NULL).
 */

#include <math.h>     /* expf               */
#include <string.h>   /* memcpy             */
#include <stdlib.h>   /* qsort              */
#ifndef CMOL_NO_CLOCK
#  include <time.h>   /* time()             */
#endif
#include <stdint.h>   /* uint64_t, uintptr_t */

/* =========================================================================
 * xoshiro256** — https://prng.di.unimi.it/xoshiro256starstar.c
 * ====================================================================== */

static inline uint64_t rotl64(uint64_t x, int k) {
    return (x << k) | (x >> (64 - k));
}

uint64_t cmol_rng_next(uint64_t s[4]) {
    uint64_t result = rotl64(s[1] * 5u, 7) * 9u;
    uint64_t t      = s[1] << 17;

    s[2] ^= s[0];
    s[3] ^= s[1];
    s[1] ^= s[2];
    s[0] ^= s[3];
    s[2] ^= t;
    s[3]  = rotl64(s[3], 45);

    return result;
}

/* splitmix64 — one-way expansion of a 64-bit value */
static uint64_t splitmix64(uint64_t *x) {
    uint64_t z = (*x += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

void cmol_rng_seed(uint64_t state[4], unsigned int seed) {
    uint64_t x;
    if (seed == 0) {
        /* Non-deterministic: XOR time, a counter, and the state pointer. */
        /* 32-bit so the atomic stays lock-free on ARMv6 (no libatomic). */
        static uint32_t g_counter = 0;
#ifndef CMOL_NO_THREADS
        uint32_t count = __atomic_add_fetch(&g_counter, 1u, __ATOMIC_RELAXED);
#else
        uint32_t count = ++g_counter;
#endif
#ifndef CMOL_NO_CLOCK
        x  = (uint64_t)time(NULL);
#else
        x  = 0;
#endif
        x ^= count * 6364136223846793005ULL;
        x ^= (uint64_t)(uintptr_t)state;
        if (!x) x = 0xDEADBEEFCAFEBABEULL;
    } else {
        x = (uint64_t)seed;
    }
    state[0] = splitmix64(&x);
    state[1] = splitmix64(&x);
    state[2] = splitmix64(&x);
    state[3] = splitmix64(&x);
}

/* Random float in [0, 1) using the IEEE 754 mantissa trick. */
static float rng_f32(uint64_t state[4]) {
    uint64_t r    = cmol_rng_next(state);
    uint32_t bits = 0x3F800000u | (uint32_t)(r >> 41); /* exp=127, 23 random mantissa bits */
    float    f;
    memcpy(&f, &bits, sizeof f);
    return f - 1.0f;
}

/* =========================================================================
 * Internal softmax (static — avoids cross-module dependency on model.c)
 * ====================================================================== */

static void smpl_softmax(float *x, int n) {
    float mx = x[0], sm = 0.0f;
    int i;
    for (i = 1; i < n; i++) if (x[i] > mx) mx = x[i];
    for (i = 0; i < n; i++) { x[i] = expf(x[i] - mx); sm += x[i]; }
    sm = 1.0f / sm;
    for (i = 0; i < n; i++) x[i] *= sm;
}

/* =========================================================================
 * (probability, token_id) pair used by the top-k heap
 * ====================================================================== */

typedef struct { float val; int32_t idx; } token_prob_t;

/* ---- Min-heap helpers (root = smallest val) --------------------------- */

static void heap_sift_down(token_prob_t *h, int i, int n) {
    for (;;) {
        int s = i, l = 2*i+1, r = 2*i+2;
        if (l < n && h[l].val < h[s].val) s = l;
        if (r < n && h[r].val < h[s].val) s = r;
        if (s == i) break;
        token_prob_t tmp = h[i]; h[i] = h[s]; h[s] = tmp;
        i = s;
    }
}

/* Push a new element onto the heap (heap must have space). */
static void heap_push(token_prob_t *h, int *n, token_prob_t v) {
    int i = (*n)++;
    h[i] = v;
    while (i > 0) {
        int p = (i - 1) / 2;
        if (h[p].val <= h[i].val) break;
        token_prob_t tmp = h[i]; h[i] = h[p]; h[p] = tmp;
        i = p;
    }
}

/* Replace the root (current minimum) and restore heap. */
static void heap_replace_root(token_prob_t *h, int n, token_prob_t v) {
    h[0] = v;
    heap_sift_down(h, 0, n);
}

/* qsort comparator: descending probability */
static int cmp_prob_desc(const void *a, const void *b) {
    float va = ((const token_prob_t *)a)->val;
    float vb = ((const token_prob_t *)b)->val;
    return (va < vb) ? 1 : (va > vb) ? -1 : 0;
}

/* =========================================================================
 * Top-k selection via a min-heap of size k
 *
 * Scans probs[0..V-1] and places the k largest into out[0..k-1]
 * (in min-heap order, not sorted).  Returns actual count placed.
 * ====================================================================== */

#define CMOL_TOPK_BUF 512   /* maximum supported top-k value */

static int topk_select(const float *probs, int V, int k,
                        token_prob_t *out) {
    int n = 0, i;
    if (k > CMOL_TOPK_BUF) k = CMOL_TOPK_BUF;

    for (i = 0; i < V; i++) {
        if (n < k) {
            heap_push(out, &n, (token_prob_t){probs[i], i});
        } else if (probs[i] > out[0].val) {
            heap_replace_root(out, k, (token_prob_t){probs[i], i});
        }
    }
    return n;
}

/* =========================================================================
 * cmol_apply_repeat_penalty
 * ====================================================================== */

void cmol_apply_repeat_penalty(float *logits, int vocab_size,
                                const int32_t *tokens, int n_tokens,
                                float penalty) {
    int i;
    if (penalty <= 1.0f || !logits || !tokens || n_tokens <= 0) return;
    for (i = 0; i < n_tokens; i++) {
        int32_t id = tokens[i];
        if (id < 0 || id >= vocab_size) continue;
        if (logits[id] > 0.0f)
            logits[id] /= penalty;
        else
            logits[id] *= penalty;
    }
}

/* =========================================================================
 * cmol_sample
 * ====================================================================== */

int32_t cmol_sample(float                   *logits,
                     int                      vocab_size,
                     const cmol_gen_params_t *params,
                     uint64_t                *rng_state) {

    int i;
    if (!logits || vocab_size <= 0) return 0;

    /* ── Greedy (temperature == 0 or no params) ──────────────────────── */
    if (!params || params->temperature == 0.0f) {
        int32_t best = 0;
        for (i = 1; i < vocab_size; i++)
            if (logits[i] > logits[best]) best = i;
        return best;
    }

    /* ── Temperature scaling ──────────────────────────────────────────── */
    {
        float inv_t = 1.0f / params->temperature;
        for (i = 0; i < vocab_size; i++) logits[i] *= inv_t;
    }

    /* ── Softmax → probabilities (in-place) ────────────────────────────── */
    smpl_softmax(logits, vocab_size);

    /* ── Decide whether to use the heap path ──────────────────────────── */
    int use_topk = (params->top_k > 0 && params->top_k < vocab_size);
    int use_topp = (params->top_p > 0.0f && params->top_p < 1.0f);

    if (!use_topk && !use_topp) {
        /* ── Plain categorical sampling: CDF walk over all probs ─────── */
        if (!rng_state) {
            /* No RNG provided — return the argmax of probabilities */
            int32_t best = 0;
            for (i = 1; i < vocab_size; i++)
                if (logits[i] > logits[best]) best = i;
            return best;
        }
        float r = rng_f32(rng_state), acc = 0.0f;
        for (i = 0; i < vocab_size - 1; i++) {
            acc += logits[i];
            if (r < acc) return (int32_t)i;
        }
        return (int32_t)(vocab_size - 1);
    }

    /* ── Top-k selection ─────────────────────────────────────────────── */
    token_prob_t buf[CMOL_TOPK_BUF];
    int k = use_topk ? params->top_k : vocab_size; /* cap applied inside */
    int n = topk_select(logits, vocab_size, k, buf);

    /* Sort descending (required for nucleus scan) */
    qsort(buf, (size_t)n, sizeof(token_prob_t), cmp_prob_desc);

    /* ── Top-p nucleus ───────────────────────────────────────────────── */
    int nucleus = n;
    if (use_topp) {
        float cum = 0.0f;
        for (i = 0; i < n; i++) {
            cum += buf[i].val;
            if (cum >= params->top_p) { nucleus = i + 1; break; }
        }
        /* nucleus stays n if we never exceeded top_p (sum of top-k < top_p) */
    }

    /* ── Re-normalise and sample ─────────────────────────────────────── */
    float sum = 0.0f;
    for (i = 0; i < nucleus; i++) sum += buf[i].val;

    /* Guard: no RNG or degenerate distribution → deterministic top-1 */
    if (!rng_state || sum <= 0.0f) return buf[0].idx;

    float r = rng_f32(rng_state) * sum, acc = 0.0f;
    for (i = 0; i < nucleus; i++) {
        acc += buf[i].val;
        if (r < acc) return buf[i].idx;
    }
    return buf[nucleus - 1].idx;   /* rounding/fp safety */
}

/* ===== src/grammar.c ===== */
/*
 * grammar.c — GBNF grammars: compiling and matching
 * Included by src/cmol.c (unity build); do not compile standalone.
 *
 * The language is llama.cpp's (grammars/README.md there), without token
 * references such as <[1000]>.  Characters become UTF-8 bytes when compiling,
 * so tokens that end in the middle of a character need no special treatment.
 *
 * Compiled form: an array of elem_t.  A rule is a list of alternatives,
 * separated by EL_ALT and closed by EL_END.
 */

#include <stdio.h>
#include <string.h>

enum { EL_END, EL_ALT, EL_BYTE, EL_SET, EL_RULE };

typedef struct {
    uint8_t  type;
    uint8_t  unused;
    uint16_t val;  /* EL_BYTE: the byte.  EL_SET: index of its 32 bytes in the
                      array.  EL_RULE: index of the rule's first element, or
                      its number while compiling */
} elem_t;

struct cmol_grammar {
    uint32_t start;
    elem_t   el[1];
};

#define SET_ELEMS (32 / (int)sizeof(elem_t))

/* =========================================================================
 * Compiling
 *
 * The caller's buffer holds, from the bottom: finished rules, the sequences
 * being read, free space, and one rule_t per rule growing down from the top.
 * ====================================================================== */

#define GR_MAX_ELEMS  65535
#define GR_MAX_REPEAT 2000
#define GR_MAX_NEST   32
#define GR_MAX_RANGES 64

typedef struct {
    const char *name;     /* in the caller's text; NULL = made by us */
    uint16_t    len;
    uint16_t    first;    /* element, once defined */
    uint8_t     defined, nullable, safe, unused;
} rule_t;

typedef struct {
    elem_t     *el;
    int         n_el;     /* finished                       */
    int         n_tmp;    /* unfinished, right after those  */
    int         max_el;
    rule_t     *top;      /* rule i is top[-1 - i]          */
    int         n_rules;
    int         nest;
    const char *text;     /* being read, for line numbers   */
    const char *pos;
    const char *err;
} gr_t;

static int gr_fail(gr_t *g, const char *why) {
    if (!g->err) g->err = why;
    return 0;
}

static rule_t *gr_rule(gr_t *g, int i) { return g->top - 1 - i; }

static int gr_room(gr_t *g, int elems, int rules) {
    const char *used = (const char *)(g->el + g->n_el + g->n_tmp + elems);
    const char *low  = (const char *)(g->top - g->n_rules - rules);
    if (g->n_el + g->n_tmp + elems > g->max_el || g->n_rules + rules > GR_MAX_ELEMS)
        return gr_fail(g, "grammar too large");
    return used <= low ? 1 : gr_fail(g, "buffer too small");
}

static void gr_push(gr_t *g, int type, int val) {
    elem_t *e;
    if (g->err || !gr_room(g, 1, 0)) return;
    e = &g->el[g->n_el + g->n_tmp++];
    e->type   = (uint8_t)type;
    e->unused = 0;
    e->val    = (uint16_t)val;
}

static void gr_reverse(elem_t *a, int n) {
    int i;
    for (i = 0; i < n / 2; i++) { elem_t t = a[i]; a[i] = a[n - 1 - i]; a[n - 1 - i] = t; }
}

/* Move the unfinished elements from `from` on to the finished ones. */
static int gr_finish(gr_t *g, int from) {
    elem_t *tmp = g->el + g->n_el;
    int     at = g->n_el, n = g->n_tmp - from;
    gr_reverse(tmp, from);
    gr_reverse(tmp + from, n);
    gr_reverse(tmp, g->n_tmp);
    g->n_el  += n;
    g->n_tmp -= n;
    return at;
}

static int gr_new_rule(gr_t *g, const char *name, size_t len) {
    rule_t *r;
    if (g->err || !gr_room(g, 0, 1)) return 0;
    r = gr_rule(g, g->n_rules);
    memset(r, 0, sizeof *r);
    r->name = name;
    r->len  = (uint16_t)len;
    return g->n_rules++;
}

static int gr_named_rule(gr_t *g, const char *name, size_t len) {
    int i;
    for (i = 0; i < g->n_rules; i++) {
        const rule_t *r = gr_rule(g, i);
        if (r->name && r->len == len && !memcmp(r->name, name, len)) return i;
    }
    if (len > 0xFFFF) { gr_fail(g, "name too long"); return 0; }
    return gr_new_rule(g, name, len);
}

/* Close the sequence that began at `from`; it is the whole of rule `id`. */
static void gr_define(gr_t *g, int id, int from) {
    rule_t *r;
    gr_push(g, EL_END, 0);
    if (g->err) return;
    r = gr_rule(g, id);
    r->first   = (uint16_t)gr_finish(g, from);
    r->defined = 1;
}

/* ---- Characters -------------------------------------------------------- */

static void gr_space(gr_t *g, int newlines) {
    const char *p = g->pos;
    if (g->err) return;
    for (;;) {
        if (*p == '#') while (*p && *p != '\n' && *p != '\r') p++;
        else if (*p == ' ' || *p == '\t' || (newlines && (*p == '\n' || *p == '\r'))) p++;
        else break;
    }
    g->pos = p;
}

static int gr_is_word(char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '-';
}

static uint32_t gr_hex(gr_t *g, int digits) {
    uint32_t v = 0;
    for (; digits > 0; digits--, g->pos++) {
        char c = *g->pos;
        int  d = c >= '0' && c <= '9' ? c - '0'
               : c >= 'a' && c <= 'f' ? c - 'a' + 10
               : c >= 'A' && c <= 'F' ? c - 'A' + 10 : -1;
        if (d < 0) { gr_fail(g, "bad \\x, \\u or \\U escape"); return 0; }
        v = v << 4 | (uint32_t)d;
    }
    return v;
}

/* One character of a string or class, as a code point. */
static uint32_t gr_char(gr_t *g) {
    const unsigned char *p = (const unsigned char *)g->pos;
    uint32_t c = *p;
    int      n, i;
    if (c == '\\') {
        g->pos += 2;
        switch (p[1]) {
        case 'x': return gr_hex(g, 2);
        case 'u': return gr_hex(g, 4);
        case 'U':
            c = gr_hex(g, 8);
            if (c > 0x10FFFF) gr_fail(g, "no such character");
            return c;
        case 't': return '\t';
        case 'r': return '\r';
        case 'n': return '\n';
        case '\\': case '"': case '[': case ']': return p[1];
        default: g->pos -= 2; gr_fail(g, "unknown escape"); return 0;
        }
    }
    n = c < 0x80 ? 1 : c >= 0xC2 && c < 0xE0 ? 2 : c >= 0xE0 && c < 0xF0 ? 3
      : c >= 0xF0 && c < 0xF5 ? 4 : 0;
    if (n > 1) c &= 0x7Fu >> n;
    for (i = 1; i < n; i++) {
        if ((p[i] & 0xC0) != 0x80) { n = 0; break; }
        c = c << 6 | (p[i] & 0x3Fu);
    }
    if (n == 0) { gr_fail(g, "not valid UTF-8"); return 0; }
    g->pos += n;
    return c;
}

static int gr_utf8(uint32_t c, uint8_t out[4]) {
    int n = c < 0x80 ? 1 : c < 0x800 ? 2 : c < 0x10000 ? 3 : 4, i;
    if (n == 1) { out[0] = (uint8_t)c; return 1; }
    for (i = n - 1; i > 0; i--, c >>= 6) out[i] = (uint8_t)(0x80 | (c & 0x3F));
    out[0] = (uint8_t)((0xF00u >> n & 0xFF) | c);
    return n;
}

static void gr_push_set(gr_t *g, const uint8_t bits[32]) {
    int from, i;
    if (g->err || !gr_room(g, SET_ELEMS + 1, 0)) return;
    from = g->n_tmp;
    for (i = 0; i < SET_ELEMS; i++) gr_push(g, EL_END, 0);
    memcpy(g->el + g->n_el + from, bits, 32);
    i = gr_finish(g, from);
    gr_push(g, EL_SET, i);
}

static void set_range(uint8_t bits[32], int lo, int hi) {
    for (; lo <= hi; lo++) bits[lo >> 3] |= (uint8_t)(1 << (lo & 7));
}

/* Alternatives for the characters lo..hi, all above 0x7F: split until every
 * byte of the encoding covers a range of its own. */
static void gr_wide_range(gr_t *g, uint32_t lo, uint32_t hi) {
    static const uint32_t ends[] = { 0x7FF, 0xFFFF };
    uint8_t a[4], b[4], bits[32];
    int     i, n;
    if (g->err) return;
    for (i = 0; i < 2; i++)
        if (lo <= ends[i] && hi > ends[i]) {
            gr_wide_range(g, lo, ends[i]);
            gr_wide_range(g, ends[i] + 1, hi);
            return;
        }
    for (i = 1; i < 4; i++) {
        uint32_t m = ((uint32_t)1 << (6 * i)) - 1;
        if ((lo & ~m) == (hi & ~m)) break;
        if (lo & m) {
            gr_wide_range(g, lo, lo | m);
            gr_wide_range(g, (lo | m) + 1, hi);
            return;
        }
        if ((hi & m) != m) {
            gr_wide_range(g, lo, (hi & ~m) - 1);
            gr_wide_range(g, hi & ~m, hi);
            return;
        }
    }
    n = gr_utf8(lo, a);
    gr_utf8(hi, b);
    gr_push(g, EL_ALT, 0);
    for (i = 0; i < n; i++) {
        memset(bits, 0, sizeof bits);
        set_range(bits, a[i], b[i]);
        gr_push_set(g, bits);
    }
}

typedef struct { uint32_t lo, hi; } range_t;

/* One element for a set of characters.  Sorts r[]. */
static void gr_push_class(gr_t *g, range_t *r, int n, int negate) {
    uint8_t  bits[32] = { 0 };
    uint32_t next = 0;
    int      i, j, wide = 0, id = 0, from = g->n_tmp;

    for (i = 1; i < n; i++)
        for (j = i; j > 0 && r[j].lo < r[j - 1].lo; j--) {
            range_t t = r[j]; r[j] = r[j - 1]; r[j - 1] = t;
        }
    /* Pass 0: single bytes, and is there anything else?  Pass 1: the rest. */
    for (j = 0; j < 2 && !g->err; j++) {
        if (j == 1) {
            if (!wide) { gr_push_set(g, bits); return; }
            id = gr_new_rule(g, NULL, 0);
            gr_push_set(g, bits); /* may be empty: then it never matches */
        }
        for (i = 0, next = 0; i <= n; i++) {
            uint32_t lo, hi;
            if (negate) { /* the gaps */
                lo = next;
                hi = i < n ? r[i].lo - 1 : 0x10FFFF;
                if (i < n && r[i].lo <= next) { /* no gap */
                    if (r[i].hi + 1 > next) next = r[i].hi + 1;
                    continue;
                }
                if (i < n) next = r[i].hi + 1;
            } else {
                if (i == n) break;
                lo = r[i].lo > next ? r[i].lo : next; /* ranges may overlap */
                hi = r[i].hi;
                if (hi + 1 > next) next = hi + 1;
            }
            if (lo > hi) continue;
            if (j == 0) {
                if (lo < 0x80) set_range(bits, (int)lo, hi < 0x80 ? (int)hi : 0x7F);
                if (hi >= 0x80) wide = 1;
            } else if (hi >= 0x80) {
                gr_wide_range(g, lo < 0x80 ? 0x80 : lo, hi);
            }
        }
    }
    gr_define(g, id, from);
    gr_push(g, EL_RULE, id);
}

static void gr_class(gr_t *g) {
    range_t r[GR_MAX_RANGES + 1];
    int     n = 0, negate = 0;
    g->pos++;
    if (*g->pos == '^') { negate = 1; g->pos++; }
    while (!g->err && *g->pos != ']') {
        if (!*g->pos)           { gr_fail(g, "[ without ]"); return; }
        if (n == GR_MAX_RANGES) { gr_fail(g, "too many ranges in [ ]"); return; }
        r[n].lo = r[n].hi = gr_char(g);
        if (!g->err && *g->pos == '-' && g->pos[1] != ']') {
            g->pos++;
            if (!*g->pos) { gr_fail(g, "[ without ]"); return; }
            r[n].hi = gr_char(g);
            if (r[n].hi < r[n].lo) { gr_fail(g, "range is backwards"); return; }
        }
        n++;
    }
    if (g->err) return;
    if (n == 0 && !negate) { gr_fail(g, "[] matches nothing"); return; }
    if (negate) { r[n].lo = 0xD800; r[n].hi = 0xDFFF; n++; } /* not characters */
    gr_push_class(g, r, n, negate);
    g->pos++;
}

/* ---- Sequences --------------------------------------------------------- */

static void gr_copy(gr_t *g, int from, int n) {
    int i;
    for (i = 0; i < n && !g->err; i++) {
        elem_t e = g->el[g->n_el + from + i];
        gr_push(g, e.type, e.val);
    }
}

/* The elements from `sym` on, repeated min to max times (max < 0: no limit).
 *   S{2,4} -> S S R1    R1 ::= S R2 |    R2 ::= S |
 *   S{1,}  -> S R       R  ::= S R |                       */
static void gr_repeat(gr_t *g, int sym, int min, int max) {
    int n = g->n_tmp - sym, id = -1, i;
    int n_opt = max < 0 ? 1 : max - min;
    if (n == 0)                  { gr_fail(g, "nothing to repeat"); return; }
    if (max >= 0 && max < min)   { gr_fail(g, "{m,n} is backwards"); return; }
    for (i = 0; i < n_opt && !g->err; i++) {
        int from = g->n_tmp, prev = id;
        id = gr_new_rule(g, NULL, 0);
        gr_copy(g, sym, n);
        if (max < 0)       gr_push(g, EL_RULE, id);
        else if (prev >= 0) gr_push(g, EL_RULE, prev);
        gr_push(g, EL_ALT, 0);
        gr_define(g, id, from);
    }
    if (min == 0) g->n_tmp = sym;
    for (i = 1; i < min && !g->err; i++) gr_copy(g, sym, n);
    if (id >= 0) gr_push(g, EL_RULE, id);
}

static int gr_number(gr_t *g, int nested) {
    int v = 0;
    if (*g->pos < '0' || *g->pos > '9') { gr_fail(g, "number expected in { }"); return 0; }
    for (; *g->pos >= '0' && *g->pos <= '9'; g->pos++) {
        v = v * 10 + (*g->pos - '0');
        if (v > GR_MAX_REPEAT) { gr_fail(g, "too many repetitions"); return 0; }
    }
    gr_space(g, nested);
    return v;
}

static void gr_alternatives(gr_t *g, int nested) {
    int sym = g->n_tmp; /* start of the last symbol, for * + ? {} */
    while (!g->err) {
        char c = *g->pos;
        if (c == '|') {
            gr_push(g, EL_ALT, 0);
            sym = g->n_tmp;
            g->pos++;
            gr_space(g, 1);
            continue;
        }
        if (c == '"') {
            sym = g->n_tmp;
            for (g->pos++; !g->err && *g->pos != '"'; ) {
                uint8_t b[4];
                int     i, n;
                if (!*g->pos) { gr_fail(g, "\" without closing \""); return; }
                n = gr_utf8(gr_char(g), b);
                for (i = 0; i < n; i++) gr_push(g, EL_BYTE, b[i]);
            }
            g->pos++;
        } else if (c == '[') {
            sym = g->n_tmp;
            gr_class(g);
        } else if (c == '.') {
            range_t r[1] = { { 0xD800, 0xDFFF } };
            sym = g->n_tmp;
            gr_push_class(g, r, 1, 1);
            g->pos++;
        } else if (gr_is_word(c)) {
            const char *name = g->pos;
            while (gr_is_word(*g->pos)) g->pos++;
            sym = g->n_tmp;
            gr_push(g, EL_RULE, gr_named_rule(g, name, (size_t)(g->pos - name)));
        } else if (c == '(') {
            int from = g->n_tmp, id;
            if (++g->nest > GR_MAX_NEST) { gr_fail(g, "too many nested ( )"); return; }
            id = gr_new_rule(g, NULL, 0);
            g->pos++;
            gr_space(g, 1);
            gr_alternatives(g, 1);
            if (!g->err && *g->pos != ')') { gr_fail(g, "( without )"); return; }
            g->nest--;
            gr_define(g, id, from);
            sym = g->n_tmp;
            gr_push(g, EL_RULE, id);
            g->pos++;
        } else if (c == '*' || c == '+' || c == '?') {
            gr_repeat(g, sym, c == '+', c == '?' ? 1 : -1);
            sym = g->n_tmp;
            g->pos++;
        } else if (c == '{') {
            int min, max;
            g->pos++;
            gr_space(g, nested);
            min = max = gr_number(g, nested);
            if (!g->err && *g->pos == ',') {
                g->pos++;
                gr_space(g, nested);
                max = *g->pos == '}' ? -1 : gr_number(g, nested);
            }
            if (!g->err && *g->pos != '}') gr_fail(g, "{ without }");
            if (!g->err) gr_repeat(g, sym, min, max);
            sym = g->n_tmp;
            g->pos++;
        } else if (c == '<' || c == '!') {
            gr_fail(g, "token references aren't supported: write \"<think>\" in quotes");
        } else {
            break;
        }
        if (!g->err) gr_space(g, nested);
    }
}

static void gr_parse(gr_t *g, const char *text) {
    g->text = g->pos = text;
    gr_space(g, 1);
    while (!g->err && *g->pos) { /* after an error pos may be past the end */
        const char *name = g->pos;
        int id;
        while (gr_is_word(*g->pos)) g->pos++;
        if (g->pos == name) { gr_fail(g, "rule name expected"); return; }
        id = gr_named_rule(g, name, (size_t)(g->pos - name));
        if (g->err) return;
        if (gr_rule(g, id)->defined) { g->pos = name; gr_fail(g, "rule defined twice"); return; }
        gr_space(g, 0);
        if (strncmp(g->pos, "::=", 3) != 0) { gr_fail(g, "::= expected"); return; }
        g->pos += 3;
        gr_space(g, 1);
        gr_alternatives(g, 0);
        if (!g->err && *g->pos && *g->pos != '\n' && *g->pos != '\r')
            gr_fail(g, "unexpected character");
        gr_define(g, id, 0);
        gr_space(g, 1);
    }
}

/* ---- Checks ------------------------------------------------------------ */

/* One round over all rules.  what = 0: find rules that can match nothing.
 * what = 1: find rules that are safe, i.e. can't reach themselves again
 * without reading a byte.  Returns whether anything changed. */
static int gr_sweep(gr_t *g, int what) {
    int i, changed = 0;
    for (i = 0; i < g->n_rules; i++) {
        rule_t       *r  = gr_rule(g, i);
        const elem_t *e  = g->el + r->first;
        int           ok = what; /* any alternative / all alternatives */
        if (what ? r->safe : r->nullable) continue;
        for (;; e++) {
            int empty = 1;
            for (; e->type > EL_ALT; e++) {
                const rule_t *ref = e->type == EL_RULE ? gr_rule(g, e->val) : NULL;
                if (what && empty && ref && !ref->safe) ok = 0;
                if (!ref || !ref->nullable) empty = 0;
            }
            if (!what && empty) ok = 1;
            if (e->type == EL_END) break;
        }
        if (!ok) continue;
        if (what) r->safe = 1; else r->nullable = 1;
        changed = 1;
    }
    return changed;
}

/* From an unsafe rule to one in the loop itself, preferably with a name. */
static const rule_t *gr_find_loop(gr_t *g, int i) {
    int step;
    for (step = 0; step < 2 * g->n_rules; step++) {
        const elem_t *e = g->el + gr_rule(g, i)->first;
        if (step >= g->n_rules && gr_rule(g, i)->name) break;
        for (;; e++) { /* the first unsafe rule at the start of an alternative */
            while (e->type == EL_RULE && gr_rule(g, e->val)->safe && gr_rule(g, e->val)->nullable) e++;
            if (e->type == EL_RULE && !gr_rule(g, e->val)->safe) break;
            while (e->type > EL_ALT) e++;
            if (e->type == EL_END) return gr_rule(g, i);
        }
        i = e->val;
    }
    return gr_rule(g, i);
}

static const cmol_grammar_t *gr_link(gr_t *g, struct cmol_grammar *out, const char *start,
                                     const rule_t **bad) {
    int i, first = -1;
    for (i = 0; i < g->n_rules; i++) {
        const rule_t *r = gr_rule(g, i);
        if (!r->defined) { *bad = r; g->err = "rule isn't defined"; return NULL; }
        if (r->name && r->len == strlen(start) && !memcmp(r->name, start, r->len)) first = i;
    }
    if (first < 0) { g->err = "no start rule"; return NULL; }
    while (gr_sweep(g, 0)) {}
    while (gr_sweep(g, 1)) {}
    for (i = 0; i < g->n_rules; i++) {
        if (gr_rule(g, i)->safe) continue;
        *bad   = gr_find_loop(g, i);
        g->err = "rule can repeat itself without reading anything";
        return NULL;
    }
    for (i = 0; i < g->n_rules; i++) {
        elem_t *e = g->el + gr_rule(g, i)->first;
        for (; e->type != EL_END; e++)
            if (e->type == EL_RULE) e->val = gr_rule(g, e->val)->first;
    }
    out->start = gr_rule(g, first)->first;
    return out;
}

const cmol_grammar_t *cmol_grammar_compile(const char *rules, const char *more,
                                           const char *start, void *buf, size_t cap,
                                           char *msg, size_t msg_cap) {
    gr_t                  g;
    const cmol_grammar_t *out = NULL;
    const rule_t         *bad = NULL;
    uintptr_t             lo  = ((uintptr_t)buf + 7) & ~(uintptr_t)7;
    uintptr_t             hi  = ((uintptr_t)buf + cap) & ~(uintptr_t)7;

    if (msg && msg_cap) msg[0] = '\0';
    memset(&g, 0, sizeof g);
    if (!rules || !buf) g.err = "NULL argument";
    else if (hi <= lo || hi - lo < sizeof(struct cmol_grammar)) g.err = "buffer too small";
    else {
        g.el     = ((struct cmol_grammar *)lo)->el;
        g.max_el = GR_MAX_ELEMS;
        g.top    = (rule_t *)hi;
        gr_parse(&g, rules);
        if (more && !g.err) gr_parse(&g, more);
        if (!g.err) {
            g.text = NULL;
            out = gr_link(&g, (struct cmol_grammar *)lo, start ? start : "root", &bad);
        }
    }
    if (g.err && msg && msg_cap) {
        if (g.text) {
            const char *p;
            int line = 1;
            for (p = g.text; p < g.pos && *p; p++) line += *p == '\n';
            snprintf(msg, msg_cap, "line %d: %s", line, g.err);
        } else if (bad && bad->name) {
            snprintf(msg, msg_cap, "%.*s: %s", (int)bad->len, bad->name, g.err);
        } else {
            snprintf(msg, msg_cap, "%s%s", bad ? "a ( )* or similar: " : "", g.err);
        }
    }
    return out;
}

/* =========================================================================
 * Matching
 * ====================================================================== */

/* Add a stack: `at`, plus `next` on top of it unless that is an empty
 * sequence.  Duplicates and stacks that don't fit are left out. */
static void add_stack(const cmol_grammar_t *g, cmol_grammar_state_t *st,
                      const uint16_t *at, int depth, int next) {
    int       i, full = g->el[next].type > EL_ALT;
    int       n   = depth + full;
    size_t    len = (size_t)depth * sizeof *at;
    uint16_t *to  = st->at[st->n < CMOL_GRAMMAR_STACKS ? st->n : 0];

    if (n == 0) { st->done = 1; return; }
    if (n > CMOL_GRAMMAR_DEPTH) return;
    for (i = 0; i < st->n; i++)
        if (st->depth[i] == n && (!len || !memcmp(st->at[i], at, len)) &&
            (!full || st->at[i][depth] == next)) return;
    if (st->n == CMOL_GRAMMAR_STACKS) return;
    if (len) memcpy(to, at, len);
    if (full) to[depth] = (uint16_t)next;
    st->depth[st->n++] = (uint8_t)n;
}

/* Bring the top of every stack to a byte or byte set.  Ends because the
 * compiler refuses rules that reach themselves without reading anything. */
static void expand(const cmol_grammar_t *g, cmol_grammar_state_t *st) {
    int i = 0;
    while (i < st->n) {
        uint16_t      at[CMOL_GRAMMAR_DEPTH];
        int           depth = st->depth[i], top = st->at[i][depth - 1];
        const elem_t *e;
        if (g->el[top].type != EL_RULE) { i++; continue; }

        /* Take the stack out ... */
        memcpy(at, st->at[i], (size_t)depth * sizeof *at);
        st->n--;
        st->depth[i] = st->depth[st->n];
        memmove(st->at[i], st->at[st->n], st->depth[i] * sizeof *at);

        /* ... and put one back for each alternative of the rule. */
        if (g->el[top + 1].type > EL_ALT) at[depth - 1]++; /* return there */
        else depth--;
        for (e = &g->el[g->el[top].val];; e++) {
            add_stack(g, st, at, depth, (int)(e - g->el));
            while (e->type > EL_ALT) e++;
            if (e->type == EL_END) break;
        }
    }
}

void cmol_grammar_start(const cmol_grammar_t *g, cmol_grammar_state_t *st) {
    const elem_t *e = &g->el[g->start];
    st->n = st->done = 0;
    for (;; e++) {
        add_stack(g, st, NULL, 0, (int)(e - g->el));
        while (e->type > EL_ALT) e++;
        if (e->type == EL_END) break;
    }
    expand(g, st);
}

static int has_byte(const cmol_grammar_t *g, const elem_t *e, uint8_t b, int literal) {
    const uint8_t *bits;
    if (e->type == EL_BYTE) return e->val == b;
    if (literal) return 0;
    bits = (const uint8_t *)&g->el[e->val];
    return bits[b >> 3] >> (b & 7) & 1;
}

int cmol_grammar_read(const cmol_grammar_t *g, const cmol_grammar_state_t *from,
                      cmol_grammar_state_t *to, const char *text, int literal) {
    cmol_grammar_state_t tmp[2];
    const char          *p;
    int                  i, k = 0;

    for (p = text; *p; p++) {
        cmol_grammar_state_t *next = &tmp[k];
        next->n = next->done = 0;
        for (i = 0; i < from->n; i++) {
            int depth = from->depth[i], top = from->at[i][depth - 1];
            if (has_byte(g, &g->el[top], (uint8_t)*p, literal))
                add_stack(g, next, from->at[i], depth - 1, top + 1);
        }
        expand(g, next);
        if (next->n == 0 && !(next->done && !p[1])) return 0;
        from = next;
        k ^= 1;
    }
    if (to && to != from) {
        to->n    = from->n;
        to->done = from->done;
        memcpy(to->depth, from->depth, (size_t)from->n);
        memcpy(to->at, from->at, (size_t)from->n * sizeof to->at[0]);
    }
    return 1;
}

void cmol_grammar_first(const cmol_grammar_t *g, const cmol_grammar_state_t *st,
                        uint8_t bits[32]) {
    int i, j;
    memset(bits, 0, 32);
    for (i = 0; i < st->n; i++) {
        const elem_t *e = &g->el[st->at[i][st->depth[i] - 1]];
        if (e->type == EL_BYTE) bits[e->val >> 3] |= (uint8_t)(1 << (e->val & 7));
        else for (j = 0; j < 32; j++) bits[j] |= ((const uint8_t *)&g->el[e->val])[j];
    }
}

int cmol_grammar_match(const cmol_grammar_t *g, const char *text) {
    cmol_grammar_state_t st;
    if (!g || !text) return (int)CMOL_ERR_ARGS;
    cmol_grammar_start(g, &st);
    if (!cmol_grammar_read(g, &st, &st, text, 0)) return CMOL_MATCH_NO;
    return st.done ? CMOL_MATCH_FULL : CMOL_MATCH_START;
}

/* ===== src/api.c ===== */
/*
 * api.c — public API implementation
 * Included by src/cmol.c (unity build); do not compile standalone.
 */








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

/* ===== src/save.c ===== */
/*
 * save.c — saved sessions
 * Included by src/cmol.c (unity build); do not compile standalone.
 *
 * Format, all in the machine's byte order (a file from the other order fails
 * the magic check):
 *   save_header_t
 *   K, then V: for each layer and KV head, n_tokens * d_head floats
 *   uint64_t checksum of everything before it
 *
 * Raise SAVE_VERSION when the format changes, and also when the forward pass
 * starts to compute different keys or values: old files would then be wrong.
 */


#include <stdio.h>
#include <string.h>

#define SAVE_MAGIC   0x534D4343u /* "CCMS" */
#define SAVE_VERSION 2u

typedef struct {
    uint32_t magic, version;
    uint64_t model;       /* model_fingerprint() */
    int32_t  n_tokens;
    int32_t  pending;     /* cmol_gen_t.pending  */
} save_header_t;

#define HASH_START 0xCBF29CE484222325u

/* FNV-1a over 32-bit words, for speed.  n must be a multiple of 4. */
static uint64_t hash_words(uint64_t h, const void *data, size_t n) {
    const uint8_t *p = (const uint8_t *)data;
    uint32_t w;
    for (; n >= 4; n -= 4, p += 4) {
        memcpy(&w, p, 4);
        h = (h ^ w) * 0x100000001B3u;
        h ^= h >> 32; /* let high bits reach the low ones */
    }
    return h;
}

/* Tells models apart without reading gigabytes: the file size, the start of
 * the metadata and two samples of every tensor.  Fine-tuned variants differ in
 * their weights only. */
static uint64_t model_fingerprint(const cmol_model_t *m) {
    const uint8_t *file = (const uint8_t *)m->mmap.data;
    uint64_t size = m->mmap.size, h = hash_words(HASH_START, &size, sizeof size);
    int      i;
    h = hash_words(h, file, size < 4096 ? (size_t)size & ~(size_t)3 : 4096);
    for (i = 0; i < m->n_tensors; i++) {
        const cmol_tensor_t *t = &m->tensors[i];
        const uint8_t       *p = (const uint8_t *)t->data;
        size_t half = t->n_bytes / 2 & ~(size_t)3;
        size_t n    = half < 64 ? half : 64;
        h = hash_words(h, p, n);
        h = hash_words(h, p + half, n);
    }
    return h;
}

/* Bytes that n tokens take in one KV head, and how many heads all layers have:
 * the first n tokens of a head are the only parts of k and v in one piece. */
static size_t head_bytes(const cmol_session_t *s, int n) {
    return (size_t)n * s->model->hparams.d_head * sizeof(float);
}
static int all_kv_heads(const cmol_session_t *s) {
    return s->model->hparams.n_layers * s->model->hparams.n_kv_heads;
}

static int reading_prompt(const cmol_session_t *s) {
    return s->gen.active && s->gen.i_prompt < s->gen.n_prompt;
}

cmol_err_t cmol_session_save(const cmol_session_t *s, cmol_write_fn_t write, void *ud) {
    save_header_t h;
    uint64_t      sum;
    int           half, h_kv;

    if (!s || !write || reading_prompt(s)) return CMOL_ERR_ARGS;

    memset(&h, 0, sizeof h);
    h.magic    = SAVE_MAGIC;
    h.version  = SAVE_VERSION;
    h.model    = model_fingerprint(s->model);
    h.n_tokens = s->kvcache.n_tokens;
    h.pending  = s->gen.pending;
    sum = hash_words(HASH_START, &h, sizeof h);
    if (write(ud, &h, sizeof h) != 0) return CMOL_ERR_IO;

    for (half = 0; half < 2 && h.n_tokens > 0; half++) {
        for (h_kv = 0; h_kv < all_kv_heads(s); h_kv++) {
            size_t n = head_bytes(s, h.n_tokens);
            float *p = (half ? s->kvcache.v : s->kvcache.k)
                     + cmol_kv_at(&s->model->hparams, &s->kvcache, 0, h_kv, 0);
            sum = hash_words(sum, p, n);
            if (write(ud, p, n) != 0) return CMOL_ERR_IO;
        }
    }
    return write(ud, &sum, sizeof sum) == 0 ? CMOL_OK : CMOL_ERR_IO;
}

cmol_err_t cmol_session_load(cmol_session_t *s, cmol_read_fn_t read, void *ud) {
    save_header_t h;
    uint64_t      sum, want;
    int           half, h_kv;

    if (!s || !read) return CMOL_ERR_ARGS;
    cmol_session_reset(s);

    if (read(ud, &h, sizeof h) != 0)  return CMOL_ERR_IO;
    if (h.magic != SAVE_MAGIC)        return CMOL_ERR_INVALID;
    if (h.version != SAVE_VERSION || h.model != model_fingerprint(s->model))
        return CMOL_ERR_MISMATCH;
    if (h.n_tokens < 0 || h.pending < -1 || h.pending >= s->model->hparams.vocab_size)
        return CMOL_ERR_INVALID;
    if (h.n_tokens > s->kvcache.max_tokens) return CMOL_ERR_CTX_FULL;

    sum = hash_words(HASH_START, &h, sizeof h);
    for (half = 0; half < 2 && h.n_tokens > 0; half++) {
        for (h_kv = 0; h_kv < all_kv_heads(s); h_kv++) {
            size_t n = head_bytes(s, h.n_tokens);
            float *p = (half ? s->kvcache.v : s->kvcache.k)
                     + cmol_kv_at(&s->model->hparams, &s->kvcache, 0, h_kv, 0);
            if (read(ud, p, n) != 0) return CMOL_ERR_IO;
            sum = hash_words(sum, p, n);
        }
    }
    if (read(ud, &want, sizeof want) != 0) return CMOL_ERR_IO;
    if (want != sum) return CMOL_ERR_INVALID;

    s->kvcache.n_tokens = h.n_tokens;
    s->gen.pending      = h.pending;
    return CMOL_OK;
}

/* =========================================================================
 * Files
 * ====================================================================== */

#ifndef CMOL_NO_FILES

int cmol_file_write(void *file, const void *data, size_t n) {
    return fwrite(data, 1, n, (FILE *)file) == n ? 0 : 1;
}

int cmol_file_read(void *file, void *data, size_t n) {
    return fread(data, 1, n, (FILE *)file) == n ? 0 : 1;
}

cmol_err_t cmol_session_save_file(const cmol_session_t *s, const char *path) {
    FILE      *f;
    cmol_err_t err;
    if (!s || !path || reading_prompt(s)) return CMOL_ERR_ARGS;
    f = fopen(path, "wb");
    if (!f) return CMOL_ERR_IO;
    err = cmol_session_save(s, cmol_file_write, f);
    if (fclose(f) != 0 && err == CMOL_OK) err = CMOL_ERR_IO;
    return err;
}

cmol_err_t cmol_session_load_file(cmol_session_t *s, const char *path) {
    FILE      *f;
    cmol_err_t err;
    if (!s || !path) return CMOL_ERR_ARGS;
    f = fopen(path, "rb");
    if (!f) { cmol_session_reset(s); return CMOL_ERR_IO; }
    err = cmol_session_load(s, cmol_file_read, f);
    fclose(f);
    return err;
}

#else

int cmol_file_write(void *file, const void *data, size_t n) {
    (void)file; (void)data; (void)n;
    return 1;
}

int cmol_file_read(void *file, void *data, size_t n) {
    (void)file; (void)data; (void)n;
    return 1;
}

cmol_err_t cmol_session_save_file(const cmol_session_t *s, const char *path) {
    (void)s; (void)path;
    return CMOL_ERR_UNSUPPORTED;
}

cmol_err_t cmol_session_load_file(cmol_session_t *s, const char *path) {
    (void)s; (void)path;
    return CMOL_ERR_UNSUPPORTED;
}

#endif

/* ===== src/threads.c ===== */
#ifndef CMOL_NO_THREADS
/*
 * threads.c — a small thread pool
 * Included by src/cmol.c (unity build), or compiled alone: it only uses the
 * public API.
 *
 * A token takes hundreds of short jobs, so threads hand over by polling
 * `ticket` and only sleep when nothing comes for a while.  Pieces are claimed,
 * not assigned: a thread that the system has put aside holds up at most the
 * piece it is working on.
 */

#include <pthread.h>
#include <sched.h>
#include <stdlib.h>

#define PIECE_BITS 10
#define PIECE_MASK ((1ul << PIECE_BITS) - 1ul)
#define SPINS      20000

struct cmol_threads {
    /* Number of the job << PIECE_BITS | pieces nobody has claimed yet.  A
     * successful claim proves that task, arg and n still belong to the job:
     * they only change once it is finished. */
    unsigned long   ticket;
    cmol_task_fn_t  task;
    void           *arg;
    int             n;
    int             unfinished;  /* pieces of the job */
    int             sleepers;
    int             stop;

    pthread_mutex_t owner;       /* held by the caller of cmol_threads_run */
    pthread_mutex_t lock;        /* for `wake` */
    pthread_cond_t  wake;
    int             n_threads;
    pthread_t       threads[];
};

static void spin_pause(void) {
#if defined(__x86_64__) || defined(__i386__)
    __asm__ __volatile__("pause");
#elif defined(__aarch64__)
    __asm__ __volatile__("yield");
#endif
}

/* Work on the current job until no piece is left to claim. */
static void work(cmol_threads_t *p) {
    unsigned long t = __atomic_load_n(&p->ticket, __ATOMIC_ACQUIRE);
    while (t & PIECE_MASK) {
        cmol_task_fn_t task = __atomic_load_n(&p->task, __ATOMIC_RELAXED);
        void          *arg  = __atomic_load_n(&p->arg,  __ATOMIC_RELAXED);
        int            n    = __atomic_load_n(&p->n,    __ATOMIC_RELAXED);
        if (__atomic_compare_exchange_n(&p->ticket, &t, t - 1, 0,
                                        __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
            task(arg, (int)(t & PIECE_MASK) - 1, n);
            __atomic_sub_fetch(&p->unfinished, 1, __ATOMIC_RELEASE);
            t = __atomic_load_n(&p->ticket, __ATOMIC_ACQUIRE);
        }
    }
}

static int nothing_to_do(cmol_threads_t *p) {
    return !(__atomic_load_n(&p->ticket, __ATOMIC_SEQ_CST) & PIECE_MASK)
        && !__atomic_load_n(&p->stop, __ATOMIC_SEQ_CST);
}

static void *thread_main(void *ud) {
    cmol_threads_t *p = (cmol_threads_t *)ud;
    int             i;
    while (!__atomic_load_n(&p->stop, __ATOMIC_SEQ_CST)) {
        work(p);
        for (i = 0; i < SPINS && nothing_to_do(p); i++) spin_pause();
        if (i < SPINS) continue;
        /* The order matters: announce the sleep, then look once more.  The
         * caller publishes the job, then looks for sleepers. */
        pthread_mutex_lock(&p->lock);
        __atomic_add_fetch(&p->sleepers, 1, __ATOMIC_SEQ_CST);
        while (nothing_to_do(p)) pthread_cond_wait(&p->wake, &p->lock);
        __atomic_sub_fetch(&p->sleepers, 1, __ATOMIC_SEQ_CST);
        pthread_mutex_unlock(&p->lock);
    }
    return NULL;
}

static void wake_all(cmol_threads_t *p) {
    if (__atomic_load_n(&p->sleepers, __ATOMIC_SEQ_CST) == 0) return;
    pthread_mutex_lock(&p->lock);
    pthread_cond_broadcast(&p->wake);
    pthread_mutex_unlock(&p->lock);
}

void cmol_threads_run(void *pool, cmol_task_fn_t task, void *arg, int n) {
    cmol_threads_t *p = (cmol_threads_t *)pool;
    unsigned long   job;
    int             i;

    if (n < 2 || (unsigned long)n > PIECE_MASK || !p || p->n_threads == 0 ||
        pthread_mutex_trylock(&p->owner) != 0) {
        for (i = 0; i < n; i++) task(arg, i, n);
        return;
    }
    __atomic_store_n(&p->task, task, __ATOMIC_RELAXED);
    __atomic_store_n(&p->arg,  arg,  __ATOMIC_RELAXED);
    __atomic_store_n(&p->n,    n,    __ATOMIC_RELAXED);
    __atomic_store_n(&p->unfinished, n, __ATOMIC_RELAXED);
    job = (__atomic_load_n(&p->ticket, __ATOMIC_RELAXED) >> PIECE_BITS) + 1;
    __atomic_store_n(&p->ticket, job << PIECE_BITS | (unsigned long)n, __ATOMIC_SEQ_CST);
    wake_all(p);

    work(p);
    for (i = 0; __atomic_load_n(&p->unfinished, __ATOMIC_ACQUIRE) > 0; i++) {
        if (i < SPINS) spin_pause();
        else           sched_yield(); /* its thread may be waiting for our core */
    }
    pthread_mutex_unlock(&p->owner);
}

cmol_threads_t *cmol_threads_create(int n) {
    cmol_threads_t *p;
    if (n < 1 || (unsigned long)n > PIECE_MASK) return NULL;
    p = (cmol_threads_t *)calloc(1, sizeof *p + (size_t)(n - 1) * sizeof(pthread_t));
    if (!p) return NULL;
    if (pthread_mutex_init(&p->owner, NULL) != 0) goto no_owner;
    if (pthread_mutex_init(&p->lock, NULL) != 0)  goto no_lock;
    if (pthread_cond_init(&p->wake, NULL) != 0)   goto no_wake;
    for (; p->n_threads < n - 1; p->n_threads++) {
        if (pthread_create(&p->threads[p->n_threads], NULL, thread_main, p) != 0) {
            cmol_threads_free(p);
            return NULL;
        }
    }
    return p;

no_wake:  pthread_mutex_destroy(&p->lock);
no_lock:  pthread_mutex_destroy(&p->owner);
no_owner: free(p);
    return NULL;
}

void cmol_threads_free(cmol_threads_t *p) {
    int i;
    if (!p) return;
    __atomic_store_n(&p->stop, 1, __ATOMIC_SEQ_CST);
    wake_all(p);
    for (i = 0; i < p->n_threads; i++) pthread_join(p->threads[i], NULL);
    pthread_cond_destroy(&p->wake);
    pthread_mutex_destroy(&p->lock);
    pthread_mutex_destroy(&p->owner);
    free(p);
}
#endif /* CMOL_NO_THREADS */

/* ===== src/chat.c ===== */
#ifndef CMOL_NO_CHAT
/*
 * chat.c — chat, tool-call and thinking formats
 *
 * Included by src/cmol.c, but uses only the public API: it must also compile
 * on its own with nothing but include/ (checked by `make test`).
 */

#include <stddef.h>
#include <stdio.h>
#include <string.h>

#define CHATML_TURNS                 \
    .turn_open  = "<|im_start|>",    \
    .turn_text  = "\n",              \
    .turn_close = "<|im_end|>\n"

const cmol_chat_format_t cmol_format_plain = { CHATML_TURNS };

/* Text taken from the chat template in Qwen3's GGUF files. */
const cmol_chat_format_t cmol_format_qwen3 = {
    CHATML_TURNS,
    .tools_open   = "# Tools\n\n"
                    "You may call one or more functions to assist with the user query.\n\n"
                    "You are provided with function signatures within <tools></tools> XML tags:\n"
                    "<tools>\n",
    .tools_close  = "\n</tools>\n\n"
                    "For each function call, return a json object with function name and "
                    "arguments within <tool_call></tool_call> XML tags:\n"
                    "<tool_call>\n"
                    "{\"name\": <function-name>, \"arguments\": <args-json-object>}\n"
                    "</tool_call>",
    .result_open  = "<tool_response>\n",
    .result_close = "\n</tool_response>",
    .call_open    = "<tool_call>",
    .call_close   = "</tool_call>",
    .call_slip    = "<tool>\n{",
    .call_bare    = "{\"name\":",
    .think_open   = "<think>",
    .think_close  = "</think>",
    .think_skip   = "<think>\n\n</think>\n\n",
    .think_stop   = "\n</think>\n\n",
};

/* From the chat template in Granite 4.0's GGUF files. */
const cmol_chat_format_t cmol_format_granite4 = {
    .turn_open    = "<|start_of_role|>",
    .turn_text    = "<|end_of_role|>",
    .turn_close   = "<|end_of_text|>\n",
    .tools_open   = "You are a helpful assistant with access to the following tools. "
                    "You may call one or more tools to assist with the user query.\n\n"
                    "You are provided with function signatures within <tools></tools> XML tags:\n"
                    "<tools>\n",
    .tools_close  = "\n</tools>\n\n"
                    "For each tool call, return a json object with function name and "
                    "arguments within <tool_call></tool_call> XML tags:\n"
                    "<tool_call>\n"
                    "{\"name\": <function-name>, \"arguments\": <args-json-object>}\n"
                    "</tool_call>. If a tool does not exist in the provided list of tools, notify "
                    "the user that you do not have the ability to fulfill the request.",
    .result_open  = "\n<tool_response>\n",
    .result_close = "\n</tool_response>",
    .call_open    = "<tool_call>",
    .call_close   = "</tool_call>",
    .call_bare    = "{\"name\":",
};

static int is_one_token(cmol_model_t *m, const char *s) {
    int32_t     ids[4];
    int         n = cmol_encode(m, s, ids, 4);
    const char *last;
    if (n < 1 || n > 2) return 0; /* 2: some models put BOS in front */
    last = cmol_decode_token(m, ids[n - 1]);
    return last && strcmp(last, s) == 0;
}

const cmol_chat_format_t *cmol_chat_detect(cmol_model_t *m) {
    const cmol_chat_format_t *q = &cmol_format_qwen3;
    if (m && is_one_token(m, "<|start_of_role|>") && is_one_token(m, "<|end_of_role|>") &&
        is_one_token(m, q->call_open) && is_one_token(m, q->call_close))
        return &cmol_format_granite4;
    if (!m || !is_one_token(m, "<|im_start|>") || !is_one_token(m, "<|im_end|>"))
        return NULL;
    if (is_one_token(m, q->call_open)  && is_one_token(m, q->call_close) &&
        is_one_token(m, q->think_open) && is_one_token(m, q->think_close))
        return q;
    return &cmol_format_plain;
}

#define FIELD(name, marker) { #name, offsetof(cmol_chat_format_t, name), marker }
static const struct { const char *name; size_t at; int marker; } format_fields[] = {
    FIELD(turn_open, 0),   FIELD(turn_text, 0),    FIELD(turn_close, 0),
    FIELD(tools_open, 0),  FIELD(tools_close, 0),
    FIELD(result_open, 0), FIELD(result_close, 0),
    FIELD(call_open, 1),   FIELD(call_close, 1),
    FIELD(call_slip, 1),   FIELD(call_bare, 1),
    FIELD(think_open, 1),  FIELD(think_close, 1),
    FIELD(think_skip, 0),  FIELD(think_stop, 0),
};
#undef FIELD

static int find_field(const char *name) {
    int i;
    for (i = 0; name && i < (int)(sizeof format_fields / sizeof *format_fields); i++)
        if (!strcmp(name, format_fields[i].name)) return i;
    return -1;
}

size_t cmol_chat_format_sizeof(void) { return sizeof(cmol_chat_format_t); }

const char *cmol_chat_format_get(const cmol_chat_format_t *f, const char *field) {
    int         i = find_field(field);
    const char *text;
    if (!f || i < 0) return NULL;
    memcpy(&text, (const char *)f + format_fields[i].at, sizeof text);
    return text;
}

cmol_err_t cmol_chat_format_set(cmol_chat_format_t *f, const char *field,
                                const char *text) {
    int    i = find_field(field);
    size_t n = text ? strlen(text) : 0;
    if (!f || i < 0) return CMOL_ERR_ARGS;
    if (format_fields[i].marker && n >= sizeof ((cmol_split_t *)0)->hold)
        return CMOL_ERR_ARGS;
    if (!strcmp(field, "call_slip") && n && text[n - 1] != '{') return CMOL_ERR_ARGS;
    /* An empty tools_open is fine (no introduction); an empty marker isn't one. */
    if (!n && (format_fields[i].marker || !strcmp(field, "think_stop"))) text = NULL;
    memcpy((char *)f + format_fields[i].at, &text, sizeof text);
    return CMOL_OK;
}

/* =========================================================================
 * Writing prompts
 * ====================================================================== */

enum { TURN_NONE, TURN_REPLY, TURN_RESULTS };

void cmol_prompt_init(cmol_prompt_t *p, const cmol_chat_format_t *fmt,
                      char *buf, size_t cap) {
    p->fmt  = fmt;
    p->buf  = buf;
    p->cap  = cap;
    p->turn = TURN_NONE;
    cmol_prompt_clear(p);
}

void cmol_prompt_clear(cmol_prompt_t *p) {
    p->len = 0;
    if (p->cap > 0) p->buf[0] = '\0';
}

/* Text that doesn't fit is only counted; put_end() then undoes the message. */
static void put_n(cmol_prompt_t *p, const char *s, size_t n) {
    if (p->len + n < p->cap) memcpy(p->buf + p->len, s, n);
    p->len += n;
}

static void put(cmol_prompt_t *p, const char *s) {
    if (s) put_n(p, s, strlen(s));
}

static cmol_err_t put_end(cmol_prompt_t *p, const cmol_prompt_t *before) {
    if (p->len >= p->cap) {
        *p = *before;
        if (p->cap > 0) p->buf[p->len] = '\0';
        return CMOL_ERR_TRUNC;
    }
    p->buf[p->len] = '\0';
    return CMOL_OK;
}

static int starts_with(const char *s, const char *prefix) {
    return prefix && *prefix && strncmp(s, prefix, strlen(prefix)) == 0;
}

/* "<tool_response>\n" and similar: compare without surrounding newlines. */
static int starts_with_tag(const char *s, const char *tag) {
    size_t n;
    if (!tag) return 0;
    tag += strspn(tag, "\n");
    n    = strcspn(tag, "\n");
    return n > 0 && strncmp(s, tag, n) == 0;
}

static void put_untrusted(cmol_prompt_t *p, const char *s) {
    const cmol_chat_format_t *f = p->fmt;
    for (; *s; s++) {
        put_n(p, s, 1);
        if (*s == '<' && (s[1] == '|' ||
                starts_with(s, f->turn_open)       || starts_with_tag(s, f->turn_close) ||
                starts_with_tag(s, f->result_open) || starts_with_tag(s, f->result_close) ||
                starts_with(s, f->call_open)       || starts_with(s, f->call_close) ||
                starts_with(s, f->think_open)      || starts_with(s, f->think_close)))
            put_n(p, " ", 1);
    }
}

static void close_turn(cmol_prompt_t *p) {
    if (p->turn != TURN_NONE) put(p, p->fmt->turn_close);
    p->turn = TURN_NONE;
}

static void open_turn(cmol_prompt_t *p, const char *role) {
    close_turn(p);
    put(p, p->fmt->turn_open);
    put(p, role);
    put(p, p->fmt->turn_text);
}

cmol_err_t cmol_prompt_system(cmol_prompt_t *p, const char *text, const char *tools) {
    cmol_prompt_t before = *p;
    size_t        n;
    if (!text) text = "";
    if (!tools) tools = "";
    if (*tools && !p->fmt->tools_open) return CMOL_ERR_UNSUPPORTED;
    if (!*text && !*tools) return CMOL_OK;

    open_turn(p, "system");
    put(p, text);
    if (*tools) {
        if (*text) put(p, "\n\n");
        put(p, p->fmt->tools_open);
        for (n = strlen(tools); n > 0 && tools[n - 1] == '\n'; n--) {}
        put_n(p, tools, n);
        put(p, p->fmt->tools_close);
    }
    put(p, p->fmt->turn_close);
    return put_end(p, &before);
}

cmol_err_t cmol_prompt_user(cmol_prompt_t *p, const char *text) {
    cmol_prompt_t before = *p;
    if (!text) return CMOL_ERR_ARGS;
    open_turn(p, "user");
    put_untrusted(p, text);
    put(p, p->fmt->turn_close);
    return put_end(p, &before);
}

cmol_err_t cmol_prompt_assistant(cmol_prompt_t *p, const char *text) {
    cmol_prompt_t before = *p;
    if (!text) return CMOL_ERR_ARGS;
    open_turn(p, "assistant");
    put(p, text);
    put(p, p->fmt->turn_close);
    return put_end(p, &before);
}

cmol_err_t cmol_prompt_tool_result(cmol_prompt_t *p, const char *text) {
    cmol_prompt_t before = *p;
    if (!text) return CMOL_ERR_ARGS;
    if (!p->fmt->result_open) return CMOL_ERR_UNSUPPORTED;
    /* Consecutive results share one turn, which stays open for the next. */
    if (p->turn != TURN_RESULTS)          open_turn(p, "user");
    else if (*p->fmt->result_open != '\n') put(p, "\n");
    put(p, p->fmt->result_open);
    put_untrusted(p, text);
    put(p, p->fmt->result_close);
    p->turn = TURN_RESULTS;
    return put_end(p, &before);
}

cmol_err_t cmol_prompt_reply(cmol_prompt_t *p, int think) {
    cmol_prompt_t before = *p;
    open_turn(p, "assistant");
    if (!think) put(p, p->fmt->think_skip);
    p->turn = TURN_REPLY;
    return put_end(p, &before);
}

/* =========================================================================
 * Labelling output
 * ====================================================================== */

void cmol_split_init(cmol_split_t *sp, const cmol_chat_format_t *fmt) {
    sp->fmt    = fmt;
    sp->kind   = CMOL_PIECE_TEXT;
    sp->bare_calls = 0;
    sp->next   = 0;
    sp->trim   = 1;
    sp->exact  = 0;
    sp->n_hold = 0;
    sp->in     = "";
}

/* Compare the first n bytes of s with the markers that can occur here.
 * Returns the kind of text that follows a complete marker, -1 if s may still
 * become one, 0 if not.  `any`: consider every marker. */
static int match_marker(const cmol_split_t *sp, const char *s, size_t n, int any) {
    const cmol_chat_format_t *f = sp->fmt;
    const struct { const char *marker; int next, here; } all[] = {
        { f->think_open,  CMOL_PIECE_THINK, sp->kind == CMOL_PIECE_TEXT },
        { f->call_open,   CMOL_PIECE_CALL,  sp->kind == CMOL_PIECE_TEXT },
        { any ? NULL : f->call_slip, CMOL_PIECE_CALL, sp->kind == CMOL_PIECE_TEXT },
        { any ? NULL : f->call_bare, CMOL_PIECE_CALL,
          sp->kind == CMOL_PIECE_TEXT && sp->trim && sp->bare_calls },
        { f->think_close, CMOL_PIECE_TEXT,  sp->kind != CMOL_PIECE_CALL },
        { f->call_close,  CMOL_PIECE_TEXT,  sp->kind != CMOL_PIECE_THINK },
    };
    int i, maybe = 0;
    for (i = 0; i < 6; i++) {
        if (!all[i].marker || !(any || all[i].here)) continue;
        if (strncmp(s, all[i].marker, n) != 0) continue;
        if (all[i].marker[n] == '\0') return all[i].next;
        maybe = -1;
    }
    return maybe;
}

void cmol_split_feed(cmol_split_t *sp, const char *text) {
    size_t n = strlen(text);
    int    k = n ? match_marker(sp, text, n, 1) : 0;
    /* The marker's own token counts everywhere: a model may, for instance,
     * call a tool without closing its thoughts.  Spelled out, it may just be
     * thinking about the marker. */
    sp->exact = k > 0 ? k : 0;
    sp->in    = sp->exact ? "" : text;
}

static int split_out(cmol_split_t *sp, const char **text, size_t n, int kind) {
    sp->out[n] = '\0';
    *text      = sp->out;
    return n ? kind : 0;
}

int cmol_split_end(cmol_split_t *sp, const char **text) {
    size_t n = (size_t)sp->n_hold;
    memcpy(sp->out, sp->hold, n);
    sp->n_hold = 0;
    return split_out(sp, text, n, sp->kind);
}

int cmol_split_next(cmol_split_t *sp, const char **text) {
    size_t n = 0;

    if (sp->exact && sp->n_hold) return cmol_split_end(sp, text);
    if (sp->exact) { sp->next = sp->exact; sp->exact = 0; }

    while (n < sizeof sp->out - sizeof sp->hold) {
        if (sp->next) {
            int was = sp->kind;
            if (n) break; /* first return the text before the marker */
            sp->kind = sp->next;
            sp->next = 0;
            sp->trim = 1;
            if (was == CMOL_PIECE_CALL) {
                split_out(sp, text, 0, 0);
                return CMOL_PIECE_CALL_END;
            }
        }
        if (!*sp->in) break;
        if (sp->trim && !sp->n_hold && *sp->in == '\n') { sp->in++; continue; }

        sp->hold[sp->n_hold++] = *sp->in++;
        while (sp->n_hold) {
            int k = match_marker(sp, sp->hold, (size_t)sp->n_hold, 0);
            if (k > 0) {
                const cmol_chat_format_t *f = sp->fmt;
                size_t m = (size_t)sp->n_hold;
                sp->next   = k;
                sp->n_hold = 0;
                /* These two markers contain the start of the call: keep it. */
                if (f->call_bare && !strncmp(sp->hold, f->call_bare, m))
                    sp->n_hold = (int)m;
                else if (f->call_slip && !strncmp(sp->hold, f->call_slip, m)) {
                    sp->hold[0] = '{';
                    sp->n_hold  = 1;
                }
            }
            if (k < 0 && sp->n_hold < (int)sizeof sp->hold) break;
            if (k > 0) break;
            sp->out[n++] = sp->hold[0];
            sp->trim     = 0;
            memmove(sp->hold, sp->hold + 1, (size_t)--sp->n_hold);
        }
    }
    return split_out(sp, text, n, sp->kind);
}

/* =========================================================================
 * Whole conversations
 * ====================================================================== */

size_t cmol_chat_sizeof(void) { return sizeof(cmol_chat_t); }

cmol_err_t cmol_chat_init(cmol_chat_t *c, cmol_model_t *m, cmol_session_t *s,
                          const cmol_chat_format_t *fmt, char *buf, size_t cap) {
    if (!c || !m || !s || !buf || cap == 0) return CMOL_ERR_ARGS;
    if (!fmt) fmt = cmol_chat_detect(m);
    if (!fmt) return CMOL_ERR_UNSUPPORTED;

    memset(c, 0, sizeof *c);
    c->model       = m;
    c->session     = s;
    c->think_limit = -1;
    c->cap         = cap;
    cmol_prompt_init(&c->prompt, fmt, buf, cap);
    cmol_split_init(&c->split, fmt);
    return CMOL_OK;
}

static void start_split(cmol_chat_t *c) {
    cmol_split_init(&c->split, c->prompt.fmt);
    c->split.bare_calls = c->has_tools;
}

cmol_err_t cmol_chat_system(cmol_chat_t *c, const char *text, const char *tools) {
    cmol_err_t err = cmol_prompt_system(&c->prompt, text, tools);
    if (err == CMOL_OK && tools && *tools) c->has_tools = 1;
    return err;
}

cmol_err_t cmol_chat_user(cmol_chat_t *c, const char *text) {
    return cmol_prompt_user(&c->prompt, text);
}

cmol_err_t cmol_chat_tool_result(cmol_chat_t *c, const char *text) {
    return cmol_prompt_tool_result(&c->prompt, text);
}

int cmol_chat_pending(const cmol_chat_t *c) { return c->prompt.len > 0; }

void cmol_chat_think_limit(cmol_chat_t *c, int n) { c->think_limit = n; }

/* A tool call is collected at the end of the prompt buffer, and prompt.cap
 * lowered to match, so that results can be queued in front of it meanwhile. */
static cmol_err_t collect_call(cmol_chat_t *c, const char *text) {
    cmol_prompt_t *p    = &c->prompt;
    size_t         n    = strlen(text);
    size_t         need = c->call_len ? n : n + 1;
    if (p->len + need >= p->cap) return CMOL_ERR_TRUNC;
    memmove(p->buf + p->cap - need, p->buf + p->cap, c->call_len);
    p->cap -= need;
    memcpy(p->buf + p->cap + c->call_len, text, n);
    c->call_len += n;
    p->buf[p->cap + c->call_len] = '\0';
    return CMOL_OK;
}

static char *finish_call(cmol_chat_t *c) {
    char  *call = c->prompt.buf + c->prompt.cap;
    size_t n    = c->call_len;
    c->call_done = 1;
    if (n == 0) return c->prompt.buf + c->prompt.len; /* "" */
    while (n > 0 && call[n - 1] == '\n') n--;
    call[n] = '\0';
    return call;
}

/* Length of the JSON object s starts with; 0 if it is incomplete. */
static size_t object_len(const char *s) {
    size_t i;
    int    depth = 0, quoted = 0;
    for (i = 0; s[i]; i++) {
        if (quoted) {
            if (s[i] == '\\' && s[i + 1]) i++;
            else if (s[i] == '"')         quoted = 0;
        } else if (s[i] == '"') quoted = 1;
        else if (s[i] == '{')   depth++;
        else if (s[i] == '}' && --depth == 0) return i + 1;
    }
    return 0;
}

/* The reply ended inside a call. */
static int finish_open_call(cmol_chat_t *c, const char **text) {
    char  *call = finish_call(c);
    size_t n;
    *text = call;
    if (*call != '{') return *call ? CMOL_PIECE_TEXT : CMOL_PIECE_NONE;
    n = object_len(call);
    if (n) call[n] = '\0';
    else if (c->end_token < 0) { *text = ""; return CMOL_PIECE_NONE; }
    return CMOL_PIECE_CALL;
}

static void drop_call(cmol_chat_t *c) {
    c->prompt.cap = c->cap;
    c->call_len   = 0;
    c->call_done  = 0;
}

cmol_err_t cmol_chat_begin(cmol_chat_t *c, const cmol_gen_params_t *params) {
    static const cmol_gen_params_t def = CMOL_DEFAULT_PARAMS;
    cmol_prompt_t before;
    cmol_err_t    err;

    drop_call(c);
    before    = c->prompt;
    c->params = params ? *params : def;
    if (c->params.max_new_tokens != 0) {
        err = cmol_prompt_reply(&c->prompt, c->think_limit != 0);
    } else {
        close_turn(&c->prompt); /* so that cmol_chat_rewind can return here */
        err = put_end(&c->prompt, &before);
    }
    if (err == CMOL_OK)
        err = cmol_begin(c->session, c->prompt.buf, &c->params);
    if (err != CMOL_OK) {
        c->prompt = before;
        c->prompt.buf[c->prompt.len] = '\0';
        return err;
    }

    cmol_prompt_clear(&c->prompt);
    start_split(c);
    c->n_left    = c->params.max_new_tokens;
    c->n_think   = 0;
    c->ended     = 0;
    c->end_token = -1;
    return CMOL_OK;
}

/* Close the thinking part ourselves and let the model go on from there. */
static cmol_err_t stop_thinking(cmol_chat_t *c) {
    cmol_err_t err;
    c->params.max_new_tokens = c->n_left;
    err = cmol_begin(c->session, c->prompt.fmt->think_stop, &c->params);
    /* No room for the marker: the context ends in a moment. */
    if (err == CMOL_ERR_CTX_FULL) return CMOL_OK;
    if (err == CMOL_OK) start_split(c);
    return err;
}

cmol_err_t cmol_chat_call_grammar(cmol_chat_t *c, const char *rules,
                                  void *buf, size_t cap, char *msg, size_t msg_cap) {
    const char *close;
    char        more[256];
    int         n;
    if (!c) return CMOL_ERR_ARGS;
    if (c->constrained > 0) cmol_session_constrain(c->session, NULL, NULL);
    c->constrained  = 0;
    c->call_grammar = NULL;
    if (!rules) return CMOL_OK;
    close = c->prompt.fmt->call_close;
    if (!close) return CMOL_ERR_UNSUPPORTED;

    /* The end marker is optional: a call without one ends with the reply. */
    n = snprintf(more, sizeof more, "cmol-call ::= [ \\n]? root [ \\n]? (\"");
    for (; *close; close++)
        n += snprintf(more + n, sizeof more - (size_t)n,
                      (unsigned char)*close < 0x80 ? "\\x%02x" : "%c", *close);
    snprintf(more + n, sizeof more - (size_t)n, "\")?");
    c->call_grammar = cmol_grammar_compile(rules, more, "cmol-call", buf, cap, msg, msg_cap);
    return c->call_grammar ? CMOL_OK : CMOL_ERR_INVALID;
}

/* Before each new token: put the grammar in force inside a call, and only
 * there.  The token that began the call may already contain some of it. */
static void constrain_call(cmol_chat_t *c) {
    if (c->split.kind != CMOL_PIECE_CALL) {
        if (c->constrained > 0) cmol_session_constrain(c->session, NULL, NULL);
        c->constrained = 0;
    } else if (c->call_grammar && !c->constrained) {
        char   so_far[sizeof c->split.out + sizeof c->split.hold];
        size_t n = c->call_len, held = (size_t)c->split.n_hold;
        c->constrained = -1;
        if (n + held >= sizeof so_far) return;
        memcpy(so_far, c->prompt.buf + c->prompt.cap, n);
        memcpy(so_far + n, c->split.hold, held);
        so_far[n + held] = '\0';
        if (cmol_session_constrain(c->session, c->call_grammar, so_far) == CMOL_OK)
            c->constrained = 1;
    }
}

int cmol_chat_step(cmol_chat_t *c, cmol_chat_piece_t *piece) {
    cmol_err_t err = CMOL_OK;
    int        kind, r, stop = 0;

    piece->kind  = CMOL_PIECE_NONE;
    piece->token = -1;
    piece->text  = "";
    if (c->call_done) drop_call(c);

    kind = cmol_split_next(&c->split, &piece->text);
    if (!kind && !c->ended) {
        constrain_call(c);
        r = cmol_step(c->session, &piece->token);
        if (r < 0 || r == CMOL_STEP_PROMPT) return r;
        if (r == CMOL_STEP_TOKEN) {
            const char *text = cmol_decode_token(c->model, piece->token);
            cmol_split_feed(&c->split, text ? text : "");
            kind = cmol_split_next(&c->split, &piece->text);
            if (c->n_left > 0) c->n_left--;
            stop = c->split.kind == CMOL_PIECE_THINK && !c->split.next &&
                   c->think_limit >= 0 && ++c->n_think > c->think_limit &&
                   c->n_left != 0 && c->prompt.fmt->think_stop;
        } else {
            c->ended     = 1;
            c->end_token = piece->token;
            piece->token = -1;
            kind = cmol_split_end(&c->split, &piece->text);
        }
    }
    if (!kind && c->ended) {
        if (c->call_len && !c->call_done) {
            piece->kind = finish_open_call(c, &piece->text);
            if (piece->kind) return CMOL_STEP_TOKEN;
        }
        piece->token = c->end_token;
        return CMOL_STEP_DONE;
    }

    if (kind == CMOL_PIECE_CALL) {
        err         = collect_call(c, piece->text);
        piece->text = "";
        kind        = CMOL_PIECE_NONE;
        if (err != CMOL_OK) {
            drop_call(c);
            start_split(c);
            c->ended = 1;
        }
    } else if (kind == CMOL_PIECE_CALL_END) {
        piece->text = finish_call(c);
        kind        = *piece->text ? CMOL_PIECE_CALL : CMOL_PIECE_NONE;
    }
    piece->kind = kind;
    if (stop) err = stop_thinking(c);
    return err == CMOL_OK ? CMOL_STEP_TOKEN : (int)err;
}

/* Forget everything but the session: messages, call and output in progress. */
static void restart(cmol_chat_t *c, int turn) {
    drop_call(c);
    cmol_prompt_clear(&c->prompt);
    c->prompt.turn = turn;
    start_split(c);
    c->ended = 0;
    c->constrained = 0;
}

cmol_err_t cmol_chat_rewind(cmol_chat_t *c, int pos) {
    cmol_err_t err = cmol_session_rewind(c->session, pos);
    if (err == CMOL_OK) restart(c, TURN_NONE);
    return err;
}

/* =========================================================================
 * Saved conversations: five words, then the session
 * ====================================================================== */

#define CHAT_SAVE_MAGIC   0x54484343u /* "CCHT" */
#define CHAT_SAVE_VERSION 1u

cmol_err_t cmol_chat_save(const cmol_chat_t *c, cmol_write_fn_t write, void *ud) {
    uint32_t h[5] = { CHAT_SAVE_MAGIC, CHAT_SAVE_VERSION, 0, 0, 0 };
    if (!c || !write || cmol_chat_pending(c)) return CMOL_ERR_ARGS;
    h[2] = (uint32_t)c->prompt.turn;
    h[3] = (uint32_t)c->has_tools;
    h[4] = ~(h[2] << 1 | h[3]);
    if (write(ud, h, sizeof h) != 0) return CMOL_ERR_IO;
    return cmol_session_save(c->session, write, ud);
}

static void forget(cmol_chat_t *c) {
    c->has_tools = 0;
    restart(c, TURN_NONE);
    cmol_session_reset(c->session);
}

cmol_err_t cmol_chat_load(cmol_chat_t *c, cmol_read_fn_t read, void *ud) {
    uint32_t   h[5];
    cmol_err_t err;
    if (!c || !read) return CMOL_ERR_ARGS;
    forget(c);

    if (read(ud, h, sizeof h) != 0) return CMOL_ERR_IO;
    if (h[0] != CHAT_SAVE_MAGIC)    return CMOL_ERR_INVALID;
    if (h[1] != CHAT_SAVE_VERSION)  return CMOL_ERR_MISMATCH;
    if (h[2] > TURN_RESULTS || h[3] > 1 || h[4] != ~(h[2] << 1 | h[3]))
        return CMOL_ERR_INVALID;
    err = cmol_session_load(c->session, read, ud);
    if (err != CMOL_OK) return err;

    c->has_tools = (int)h[3];
    restart(c, (int)h[2]);
    return CMOL_OK;
}

#ifndef CMOL_NO_FILES

cmol_err_t cmol_chat_save_file(const cmol_chat_t *c, const char *path) {
    FILE      *f;
    cmol_err_t err;
    if (!c || !path || cmol_chat_pending(c)) return CMOL_ERR_ARGS;
    f = fopen(path, "wb");
    if (!f) return CMOL_ERR_IO;
    err = cmol_chat_save(c, cmol_file_write, f);
    if (fclose(f) != 0 && err == CMOL_OK) err = CMOL_ERR_IO;
    return err;
}

cmol_err_t cmol_chat_load_file(cmol_chat_t *c, const char *path) {
    FILE      *f;
    cmol_err_t err;
    if (!c || !path) return CMOL_ERR_ARGS;
    f = fopen(path, "rb");
    if (!f) { forget(c); return CMOL_ERR_IO; }
    err = cmol_chat_load(c, cmol_file_read, f);
    fclose(f);
    return err;
}

#else

cmol_err_t cmol_chat_save_file(const cmol_chat_t *c, const char *path) {
    (void)c; (void)path;
    return CMOL_ERR_UNSUPPORTED;
}

cmol_err_t cmol_chat_load_file(cmol_chat_t *c, const char *path) {
    (void)c; (void)path;
    return CMOL_ERR_UNSUPPORTED;
}

#endif
#endif /* CMOL_NO_CHAT */

#endif /* CMOL_IMPLEMENTATION */

#endif /* CMOL_H */
