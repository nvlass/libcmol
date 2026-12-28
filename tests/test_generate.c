/*
 * test_generate.c — Phase 8 integration tests for cmol_load + cmol_generate
 *
 * Tests are split into two groups:
 *
 *   Unit tests (always run, no model required)
 *     — parameter validation, error path coverage, stub behaviour
 *
 *   Live tests (skip unless CMOL_TEST_GGUF is set)
 *     — real GGUF load, full generate pipeline, greedy determinism
 *
 * Usage:
 *   make test                                          # unit tests only
 *   CMOL_TEST_GGUF=models/SmolLM2-135M-Instruct-Q4_K_M.gguf make test
 */

#include "../include/cmol.h"
#include "../src/model.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

/* =========================================================================
 * Minimal test harness
 * ====================================================================== */

static int g_pass = 0;
static int g_fail = 0;

#define PASS(msg) do { printf("  PASS  %s\n", (msg)); g_pass++; } while (0)
#define FAIL(msg) do { printf("  FAIL  %s\n", (msg)); g_fail++; } while (0)
#define CHECK(cond, msg) do { if (cond) PASS(msg); else FAIL(msg); } while (0)

/* =========================================================================
 * Section 1: API-level unit tests (no model file required)
 * ====================================================================== */

static void test_strerror(void) {
    printf("\n[cmol_strerror]\n");
    CHECK(strcmp(cmol_strerror(CMOL_OK),            "success") == 0,
          "CMOL_OK");
    CHECK(strcmp(cmol_strerror(CMOL_ERR_OOM),       "out of memory") == 0,
          "CMOL_ERR_OOM");
    CHECK(strcmp(cmol_strerror(CMOL_ERR_CTX_FULL),
                 "KV cache full — call cmol_session_reset()") == 0,
          "CMOL_ERR_CTX_FULL");
    CHECK(cmol_strerror((cmol_err_t)-999) != NULL,
          "unknown code → non-NULL");
}

static void test_version(void) {
    printf("\n[cmol_version]\n");
    const char *v = cmol_version();
    CHECK(v != NULL,     "version string non-NULL");
    CHECK(strlen(v) > 0, "version string non-empty");
    /* Must be in major.minor.patch form */
    int major = 0, minor = 0, patch = 0;
    int n = sscanf(v, "%d.%d.%d", &major, &minor, &patch);
    CHECK(n == 3, "version has 3 numeric parts");
}

static void test_load_null_args(void) {
    printf("\n[cmol_load null/bad args]\n");
    cmol_err_t err;

    cmol_model_t *m = cmol_load(NULL, NULL, &err);
    CHECK(m == NULL,            "NULL path → NULL");
    CHECK(err == CMOL_ERR_ARGS, "NULL path → CMOL_ERR_ARGS");

    m = cmol_load("/nonexistent/path.gguf", NULL, &err);
    CHECK(m == NULL,           "missing file → NULL");
    CHECK(err != CMOL_OK,      "missing file → error code");

    /* cmol_free(NULL) must not crash */
    cmol_free(NULL);
    PASS("cmol_free(NULL) is safe");
}

static void test_session_null_guards(void) {
    printf("\n[session null guards]\n");
    cmol_session_t *s = cmol_session_acquire(NULL);
    CHECK(s == NULL, "acquire(NULL) → NULL");

    /* These must not crash */
    cmol_session_release(NULL);
    PASS("release(NULL) is safe");
    cmol_session_reset(NULL);
    PASS("reset(NULL) is safe");
}

static void test_generate_null_args(void) {
    printf("\n[cmol_generate null args]\n");
    cmol_err_t rc;

    rc = cmol_generate(NULL, "hi", NULL, NULL, NULL);
    CHECK(rc == CMOL_ERR_ARGS, "NULL session → CMOL_ERR_ARGS");

    rc = cmol_generate((cmol_session_t *)(void *)1, NULL, NULL, NULL, NULL);
    CHECK(rc == CMOL_ERR_ARGS, "NULL prompt → CMOL_ERR_ARGS");
}

static void test_step_null_args(void) {
    printf("\n[step API null args]\n");
    int32_t tok = 5;
    CHECK(cmol_begin(NULL, "hi", NULL) == CMOL_ERR_ARGS, "begin: NULL session");
    CHECK(cmol_step(NULL, &tok) == CMOL_ERR_ARGS,        "step: NULL session");
    CHECK(tok == -1,                                     "step: token cleared on error");
    CHECK(cmol_session_pos(NULL) < 0,                    "pos: NULL session");
    CHECK(cmol_session_rewind(NULL, 0) == CMOL_ERR_ARGS, "rewind: NULL session");
}

static void test_load_buffer_args(void) {
    printf("\n[cmol_load_buffer args]\n");
    static const uint32_t junk[8] = { 1, 2, 3 };
    cmol_err_t err = CMOL_OK;
    CHECK(!cmol_load_buffer(NULL, 0, NULL, 0, NULL, &err) && err == CMOL_ERR_ARGS, "NULL buffer");
    CHECK(!cmol_load_buffer(junk, sizeof junk, NULL, 0, NULL, &err) && err == CMOL_ERR_INVALID, "not a GGUF");
    CHECK(!cmol_load_buffer(junk, sizeof junk, NULL, 0, NULL, NULL), "err may be NULL");
    CHECK(cmol_arena_estimate_buffer(junk, sizeof junk, NULL) == 0, "estimate: 0 on error");
}

static void test_arena_estimate_null(void) {
    printf("\n[cmol_arena_estimate guards]\n");
    size_t n = cmol_arena_estimate(NULL, NULL);
    CHECK(n == 0, "NULL path → 0");

    n = cmol_arena_estimate("/nonexistent.gguf", NULL);
    CHECK(n == 0, "missing file → 0");
}

static void test_encode_null_guards(void) {
    printf("\n[cmol_encode / cmol_decode_token null guards]\n");
    int32_t buf[4];

    int rc = cmol_encode(NULL, "hi", buf, 4);
    CHECK(rc == CMOL_ERR_ARGS, "encode NULL model → CMOL_ERR_ARGS");

    rc = cmol_encode((cmol_model_t *)(void *)1, NULL, buf, 4);
    CHECK(rc == CMOL_ERR_ARGS, "encode NULL text → CMOL_ERR_ARGS");

    const char *p = cmol_decode_token(NULL, 0);
    CHECK(p == NULL, "decode NULL model → NULL");
}

static void test_chatml_format(void) {
    char buf[512];
    int  n;

    printf("\n[cmol_format_chatml — NULL system (omit block)]\n");
    n = cmol_format_chatml(NULL, "Hi", buf, sizeof buf);
    CHECK(n > 0, "returns positive length");
    CHECK(strstr(buf, "system") == NULL,
          "NULL omits system block (same as empty string)");
    CHECK(strstr(buf, "<|im_start|>user\nHi<|im_end|>") != NULL,
          "contains user message");
    CHECK(strstr(buf, "<|im_start|>assistant\n") != NULL,
          "ends with assistant header");

    printf("\n[cmol_format_chatml — custom system message]\n");
    n = cmol_format_chatml("Be brief.", "Hi", buf, sizeof buf);
    CHECK(n > 0, "returns positive length");
    CHECK(strstr(buf, "<|im_start|>system\nBe brief.<|im_end|>") != NULL,
          "custom system text present");

    printf("\n[cmol_format_chatml — empty system (omit block)]\n");
    n = cmol_format_chatml("", "Hi", buf, sizeof buf);
    CHECK(n > 0, "returns positive length");
    CHECK(strstr(buf, "system") == NULL, "no system block when sys=''");
    CHECK(strstr(buf, "<|im_start|>user\nHi<|im_end|>") != NULL,
          "user message still present");

    printf("\n[cmol_format_chatml_turn]\n");
    n = cmol_format_chatml_turn("Next question", buf, sizeof buf);
    CHECK(n > 0, "turn: returns positive length");
    CHECK(strstr(buf, "<|im_end|>\n<|im_start|>user\n") != NULL,
          "turn: closes previous + opens user");
    CHECK(strstr(buf, "<|im_start|>assistant\n") != NULL,
          "turn: ends with assistant header");

    printf("\n[cmol_format_chatml — size probe]\n");
    n = cmol_format_chatml(NULL, "Hi", NULL, 0);
    CHECK(n > 0, "probe: returns positive size (not error)");
    /* Exact re-check: the real write should give same n */
    int n2 = cmol_format_chatml(NULL, "Hi", buf, sizeof buf);
    CHECK(n == n2, "probe matches real write length");

    printf("\n[cmol_format_chatml — truncation]\n");
    char small[4];
    n = cmol_format_chatml(NULL, "Hi", small, sizeof small);
    CHECK(n == (int)CMOL_ERR_TRUNC, "small buffer → CMOL_ERR_TRUNC");
    CHECK(small[sizeof small - 1] == '\0', "buffer NUL-terminated on truncation");

    printf("\n[cmol_format_chatml — NULL user guard]\n");
    n = cmol_format_chatml(NULL, NULL, buf, sizeof buf);
    CHECK(n == (int)CMOL_ERR_ARGS, "NULL user → CMOL_ERR_ARGS");
    n = cmol_format_chatml_turn(NULL, buf, sizeof buf);
    CHECK(n == (int)CMOL_ERR_ARGS, "turn NULL user → CMOL_ERR_ARGS");
}

/* =========================================================================
 * Section 2: live tests — require CMOL_TEST_GGUF
 * ====================================================================== */

/* ── Callback helpers (live tests only) ──────────────────────────────────── */

typedef struct {
    char   buf[4096];
    size_t len;
    int    eos_seen;
    int    n_tokens;
} collect_ctx_t;

static int collect_cb(const char *piece, size_t len, int is_eos, void *ud) {
    collect_ctx_t *c = (collect_ctx_t *)ud;
    if (!is_eos && len > 0) {
        size_t copy = len;
        if (c->len + copy + 1 > sizeof c->buf)
            copy = sizeof(c->buf) - c->len - 1;
        memcpy(c->buf + c->len, piece, copy);
        c->len += copy;
        c->buf[c->len] = '\0';
    }
    if (is_eos) c->eos_seen = 1;
    c->n_tokens++;
    return 0; /* continue */
}

/* Callback that aborts after the first token */
static int abort_after_one_cb(const char *piece, size_t len,
                               int is_eos, void *ud) {
    int *count = (int *)ud;
    (void)piece; (void)len; (void)is_eos;
    (*count)++;
    return 1; /* abort */
}

static void live_test_load(const char *path, cmol_model_t **m_out) {
    printf("\n[Live: cmol_load]\n");

    cmol_config_t cfg = CMOL_DEFAULT_CONFIG;
    cfg.max_ctx      = 512;  /* keep it small for test speed    */
    cfg.max_sessions = 2;

    cmol_err_t err = CMOL_OK;
    cmol_model_t *m = cmol_load(path, &cfg, &err);

    CHECK(m   != NULL,    "cmol_load returns non-NULL");
    CHECK(err == CMOL_OK, "cmol_load err == CMOL_OK");

    if (!m) { *m_out = NULL; return; }

    /* Sanity-check hparams via tokenizer (indirectly: encode should work) */
    int32_t toks[8];
    int n = cmol_encode(m, "Hello", toks, 8);
    CHECK(n > 0, "encode 'Hello' → at least 1 token");
    CHECK(n < 8, "encode 'Hello' → fewer than 8 tokens");

    const char *piece = cmol_decode_token(m, toks[0]);
    CHECK(piece != NULL, "decode first token → non-NULL");

    *m_out = m;
}

static void live_test_arena_estimate(const char *path) {
    printf("\n[Live: cmol_arena_estimate]\n");
    cmol_config_t cfg = CMOL_DEFAULT_CONFIG;
    cfg.max_ctx      = 512;
    cfg.max_sessions = 2;
    size_t est = cmol_arena_estimate(path, &cfg);
    CHECK(est > 0, "estimate > 0 for real model");
    printf("       estimate = %zu MB\n", est / (1024 * 1024));
}

static void live_test_session_pool(cmol_model_t *m) {
    printf("\n[Live: session pool]\n");
    if (!m) { printf("  SKIP  (no model)\n"); return; }

    cmol_session_t *s1 = cmol_session_acquire(m);
    CHECK(s1 != NULL, "first acquire succeeds");

    cmol_session_t *s2 = cmol_session_acquire(m);
    CHECK(s2 != NULL, "second acquire succeeds (max_sessions=2)");

    /* Pool is now full (max_sessions=2) */
    cmol_session_t *s3 = cmol_session_acquire(m);
    CHECK(s3 == NULL, "third acquire fails (pool full)");

    /* Release one and re-acquire */
    cmol_session_release(s2);
    s2 = cmol_session_acquire(m);
    CHECK(s2 != NULL, "re-acquire after release succeeds");

    cmol_session_release(s1);
    cmol_session_release(s2);
    PASS("all sessions released");
}

static void live_test_generate_basic(cmol_model_t *m) {
    printf("\n[Live: basic generation]\n");
    if (!m) { printf("  SKIP  (no model)\n"); return; }

    cmol_session_t *s = cmol_session_acquire(m);
    if (!s) { printf("  SKIP  (no session available)\n"); return; }

    cmol_gen_params_t p = CMOL_DEFAULT_PARAMS;
    p.max_new_tokens  = 20;
    p.seed            = 42;

    collect_ctx_t ctx;
    memset(&ctx, 0, sizeof ctx);

    cmol_err_t rc = cmol_generate(s, "Hello", &p, collect_cb, &ctx);

    CHECK(rc == CMOL_OK,      "generate returns CMOL_OK");
    CHECK(ctx.n_tokens > 0,   "callback fired at least once");
    CHECK(ctx.len > 0,        "output text non-empty");
    printf("       output: \"%.*s\"\n", (int)ctx.len, ctx.buf);

    cmol_session_release(s);
}

static void live_test_generate_greedy_deterministic(cmol_model_t *m) {
    printf("\n[Live: greedy determinism]\n");
    if (!m) { printf("  SKIP  (no model)\n"); return; }

    cmol_gen_params_t p = CMOL_DEFAULT_PARAMS;
    p.temperature    = 0.0f;   /* greedy */
    p.max_new_tokens = 10;

    char out1[1024] = {0};
    char out2[1024] = {0};

    {
        cmol_session_t *s = cmol_session_acquire(m);
        if (!s) { printf("  SKIP  (no session)\n"); return; }
        collect_ctx_t ctx; memset(&ctx, 0, sizeof ctx);
        cmol_generate(s, "Once upon", &p, collect_cb, &ctx);
        memcpy(out1, ctx.buf, ctx.len);
        cmol_session_release(s);
    }
    {
        cmol_session_t *s = cmol_session_acquire(m);
        if (!s) { printf("  SKIP  (no session)\n"); return; }
        collect_ctx_t ctx; memset(&ctx, 0, sizeof ctx);
        cmol_generate(s, "Once upon", &p, collect_cb, &ctx);
        memcpy(out2, ctx.buf, ctx.len);
        cmol_session_release(s);
    }

    CHECK(strlen(out1) > 0,         "greedy run 1 non-empty");
    CHECK(strcmp(out1, out2) == 0,  "greedy identical on two fresh sessions");
    printf("       output: \"%s\"\n", out1);
}

static void live_test_generate_eos_terminates(cmol_model_t *m) {
    printf("\n[Live: EOS terminates generation]\n");
    if (!m) { printf("  SKIP  (no model)\n"); return; }

    cmol_session_t *s = cmol_session_acquire(m);
    if (!s) { printf("  SKIP  (no session)\n"); return; }

    cmol_gen_params_t p = CMOL_DEFAULT_PARAMS;
    p.temperature    = 0.0f;
    p.max_new_tokens = 512;  /* big limit — should stop on EOS */

    collect_ctx_t ctx; memset(&ctx, 0, sizeof ctx);
    cmol_err_t rc = cmol_generate(s, "<|im_end|>", &p, collect_cb, &ctx);

    CHECK(rc == CMOL_OK,       "generate with EOS-inducing prompt returns OK");
    /* The model may immediately produce EOS; we just want no crash */
    PASS("EOS prompt did not crash");

    cmol_session_release(s);
}

static void live_test_callback_abort(cmol_model_t *m) {
    printf("\n[Live: callback abort]\n");
    if (!m) { printf("  SKIP  (no model)\n"); return; }

    cmol_session_t *s = cmol_session_acquire(m);
    if (!s) { printf("  SKIP  (no session)\n"); return; }

    cmol_gen_params_t p = CMOL_DEFAULT_PARAMS;
    p.max_new_tokens = 100;
    p.seed           = 1;

    int count = 0;
    cmol_err_t rc = cmol_generate(s, "Hello", &p, abort_after_one_cb, &count);

    CHECK(rc == CMOL_OK, "generate returns CMOL_OK after callback abort");
    CHECK(count == 1,    "exactly one callback call before abort");

    cmol_session_release(s);
}

static void live_test_session_reset(cmol_model_t *m) {
    printf("\n[Live: session reset]\n");
    if (!m) { printf("  SKIP  (no model)\n"); return; }

    cmol_gen_params_t p = CMOL_DEFAULT_PARAMS;
    p.temperature    = 0.0f;
    p.max_new_tokens = 5;

    char out1[256] = {0};
    char out2[256] = {0};

    cmol_session_t *s = cmol_session_acquire(m);
    if (!s) { printf("  SKIP  (no session)\n"); return; }

    { collect_ctx_t ctx; memset(&ctx, 0, sizeof ctx);
      cmol_generate(s, "Hello", &p, collect_cb, &ctx);
      memcpy(out1, ctx.buf, ctx.len); }

    cmol_session_reset(s);

    { collect_ctx_t ctx; memset(&ctx, 0, sizeof ctx);
      cmol_generate(s, "Hello", &p, collect_cb, &ctx);
      memcpy(out2, ctx.buf, ctx.len); }

    CHECK(strlen(out1) > 0,        "first run produced output");
    CHECK(strcmp(out1, out2) == 0, "same output after session_reset (greedy)");

    cmol_session_release(s);
}

static void live_test_repeat_window(cmol_model_t *m) {
    printf("\n[Live: repeat_last_n bounds the penalty window]\n");
    if (!m) { printf("  SKIP  (no model)\n"); return; }

    /* With a penalty this large, no token inside the window can be chosen.
     * Comparing texts instead would depend on how the CPU rounds. */
    static const int windows[2] = { 1, 128 };
    int adjacent[2] = {0}, repeats[2] = {0}, count[2] = {0};
    int i, j, r;

    for (i = 0; i < 2; i++) {
        int32_t ids[40], tok;
        int     n = 0;
        cmol_gen_params_t p = CMOL_DEFAULT_PARAMS;
        p.temperature    = 0.0f;
        p.max_new_tokens = 40;
        p.repeat_penalty = 1000.0f;
        p.repeat_last_n  = windows[i];

        cmol_session_t *s = cmol_session_acquire(m);
        if (!s) { FAIL("acquire session"); return; }
        cmol_begin(s, "Count: one, two, one, two, one, two,", &p);
        while ((r = cmol_step(s, &tok)) > 0) {
            if (r != CMOL_STEP_TOKEN) continue;
            for (j = 0; j < n; j++) repeats[i] += ids[j] == tok;
            adjacent[i] += n > 0 && ids[n - 1] == tok;
            ids[n++] = tok;
        }
        count[i] = n;
        cmol_session_release(s);
    }
    printf("         window 1: %d tokens, %d repeats; window 128: %d tokens, %d repeats\n",
           count[0], repeats[0], count[1], repeats[1]);
    CHECK(count[0] > 5 && adjacent[0] == 0 && repeats[0] > 0,
          "window of 1 only prevents immediate repeats");
    CHECK(count[1] > 5 && repeats[1] == 0, "window of 128 prevents all repeats");
}

/* Run begin/step to the end; returns the number of tokens, or an error. */
static int run_steps(cmol_session_t *s, const char *prompt,
                     const cmol_gen_params_t *p, int32_t *out, int cap) {
    int32_t tok;
    int     n = 0, r = cmol_begin(s, prompt, p);
    if (r != CMOL_OK) return r;
    while ((r = cmol_step(s, &tok)) > 0)
        if (r == CMOL_STEP_TOKEN && n < cap) out[n++] = tok;
    return r < 0 ? r : n;
}

static void live_test_step(cmol_model_t *m) {
    printf("\n[Live: begin/step]\n");
    cmol_session_t *s = m ? cmol_session_acquire(m) : NULL;
    if (!s) { printf("  SKIP  (no model)\n"); return; }

    cmol_gen_params_t p = CMOL_DEFAULT_PARAMS;
    p.max_new_tokens = 12;
    p.seed           = 42;

    collect_ctx_t ctx; memset(&ctx, 0, sizeof ctx);
    cmol_generate(s, "Once upon a time", &p, collect_cb, &ctx);

    char    buf[1024] = {0};
    int32_t tok, ids[16];
    int     n_ids = cmol_encode(m, "Once upon a time", ids, 16);
    int     n_prompt = 0, n_tok = 0, reads_ok = 1, r, before;

    cmol_session_reset(s);
    CHECK(cmol_step(s, &tok) == CMOL_STEP_DONE && tok == -1, "step without begin: done");
    cmol_begin(s, "Once upon a time", &p);
    CHECK(cmol_session_pos(s) == 0, "begin does no inference");
    for (;;) {
        before = cmol_session_pos(s);
        r = cmol_step(s, &tok);
        if (r <= 0) break;
        before = cmol_session_pos(s) - before;
        if (before != 1 && !(r == CMOL_STEP_PROMPT && before == 4)) reads_ok = 0;
        if (r == CMOL_STEP_PROMPT) n_prompt += before;
        else { n_tok++; strcat(buf, cmol_decode_token(m, tok)); }
    }
    CHECK(r == CMOL_STEP_DONE,         "finishes without error");
    CHECK(strcmp(buf, ctx.buf) == 0,   "same sampled text as cmol_generate");
    CHECK(n_prompt == n_ids - 1,       "PROMPT steps read every prompt token but the last");
    CHECK(n_tok == ctx.n_tokens,       "same number of tokens");
    CHECK(reads_ok,                    "a step reads one token, or four of the prompt");
    CHECK(cmol_step(s, &tok) == CMOL_STEP_DONE && tok == -1, "stays done");
    cmol_session_release(s);
}

static void live_test_interleave(cmol_model_t *m) {
    printf("\n[Live: two sessions taking turns]\n");
    if (!m) { printf("  SKIP  (no model)\n"); return; }

    static const char *prompts[2] = { "Once upon a time", "The weather today is" };
    cmol_gen_params_t p = CMOL_DEFAULT_PARAMS;
    cmol_session_t   *s[2];
    int32_t alone[2][8], mixed[2][8], tok;
    int     n[2] = { 0, 0 }, busy[2] = { 1, 1 }, i, r;
    p.max_new_tokens = 8;
    p.seed           = 11;

    for (i = 0; i < 2; i++) {
        s[i] = cmol_session_acquire(m);
        if (!s[i]) { FAIL("acquire session"); return; }
        memset(alone[i], 0, sizeof alone[i]);
        memset(mixed[i], 0, sizeof mixed[i]);
        run_steps(s[i], prompts[i], &p, alone[i], 8);
        cmol_session_reset(s[i]);
        cmol_begin(s[i], prompts[i], &p);
    }
    while (busy[0] || busy[1])
        for (i = 0; i < 2; i++) {
            if (!busy[i]) continue;
            r = cmol_step(s[i], &tok);
            if (r == CMOL_STEP_TOKEN) mixed[i][n[i]++] = tok;
            if (r <= 0) busy[i] = 0;
        }
    CHECK(!memcmp(alone, mixed, sizeof alone), "same replies as one after the other");
    for (i = 0; i < 2; i++) cmol_session_release(s[i]);
}

static void live_test_continue(cmol_model_t *m) {
    printf("\n[Live: continuing a reply that was cut short]\n");
    cmol_session_t *s = m ? cmol_session_acquire(m) : NULL;
    if (!s) { printf("  SKIP  (no model)\n"); return; }

    cmol_gen_params_t p = CMOL_DEFAULT_PARAMS;
    int32_t whole[16], parts[16];
    int     a, b;
    p.temperature    = 0.0f;
    p.repeat_penalty = 1.0f;
    p.max_new_tokens = 12;
    CHECK(run_steps(s, "Once upon a time", &p, whole, 16) == 12, "12 tokens in one go");

    cmol_session_reset(s);
    p.max_new_tokens = 5;
    a = run_steps(s, "Once upon a time", &p, parts, 16);
    p.max_new_tokens = 7;
    b = run_steps(s, "", &p, parts + 5, 11);
    CHECK(a == 5 && b == 7 && !memcmp(whole, parts, 12 * sizeof whole[0]),
          "5 + 7 tokens match: no token lost in between");

    cmol_session_reset(s);
    CHECK(run_steps(s, "", &p, parts, 16) == 0, "empty prompt after reset: nothing to do");
    cmol_session_release(s);
}

static void live_test_rewind(cmol_model_t *m) {
    printf("\n[Live: rewind]\n");
    cmol_session_t *s = m ? cmol_session_acquire(m) : NULL;
    if (!s) { printf("  SKIP  (no model)\n"); return; }

    cmol_gen_params_t p = CMOL_DEFAULT_PARAMS;
    int32_t a[8], b[8], tok;
    int     start, na, nb, i;
    p.temperature    = 0.0f;
    p.max_new_tokens = 0;
    CHECK(run_steps(s, "The miller is grumpy.", &p, a, 8) == 0, "max_new_tokens = 0 generates nothing");
    start = cmol_session_pos(s);
    CHECK(start > 0, "but reads the prompt");

    p.max_new_tokens = 8;
    na = run_steps(s, " He said", &p, a, 8);
    CHECK(cmol_session_rewind(s, start) == CMOL_OK && cmol_session_pos(s) == start, "rewind");
    run_steps(s, " Meanwhile, the king of France", &p, b, 8);
    cmol_session_rewind(s, start);
    nb = run_steps(s, " He said", &p, b, 8);
    CHECK(na > 0 && na == nb && !memcmp(a, b, (size_t)na * sizeof a[0]),
          "same reply after rewinding past another one");

    cmol_session_rewind(s, start);
    cmol_begin(s, " He said", &p);
    for (i = 0; i < 4; i++) cmol_step(s, &tok);
    cmol_session_rewind(s, start);
    CHECK(cmol_step(s, &tok) == CMOL_STEP_DONE, "rewind ends generation in progress");
    CHECK(cmol_session_rewind(s, start + 1) == CMOL_ERR_ARGS, "can't rewind forwards");
    CHECK(cmol_session_rewind(s, -1) == CMOL_ERR_ARGS,        "negative position rejected");
    cmol_session_release(s);
}

/* A file in memory that fails after `cap` bytes. */
typedef struct { unsigned char *buf; size_t len, cap, at; } mem_t;

static int mem_write(void *ud, const void *data, size_t n) {
    mem_t *f = (mem_t *)ud;
    if (f->len + n > f->cap) return 1;
    if (f->buf) memcpy(f->buf + f->len, data, n);
    f->len += n;
    return 0;
}

static int mem_read(void *ud, void *data, size_t n) {
    mem_t *f = (mem_t *)ud;
    if (f->at + n > f->len) return 1;
    memcpy(data, f->buf + f->at, n);
    f->at += n;
    return 0;
}

static void live_test_save(const char *path, cmol_model_t *m) {
    printf("\n[Live: save and load]\n");
    cmol_session_t *s = m ? cmol_session_acquire(m) : NULL;
    if (!s) { printf("  SKIP  (no model)\n"); return; }

    const char       *file = "build/tests/session.tmp";
    cmol_gen_params_t p = CMOL_DEFAULT_PARAMS;
    mem_t   f = { NULL, 0, (size_t)-1, 0 };
    int32_t a[8], b[8], tok;
    int     na, nb, pos, i, ok;
    size_t  at;
    p.temperature    = 0.0f;
    p.repeat_penalty = 1.0f;
    p.max_new_tokens = 3;

    /* Saved in the middle of a reply: the last token isn't in the cache yet. */
    run_steps(s, "The miller is grumpy because", &p, a, 8);
    pos = cmol_session_pos(s);
    CHECK(cmol_session_save(s, mem_write, &f) == CMOL_OK && f.len > 0, "save, counting bytes");
    f.cap = f.len;
    f.len = 0;
    f.buf = (unsigned char *)malloc(f.cap);
    CHECK(f.buf && cmol_session_save(s, mem_write, &f) == CMOL_OK && f.len == f.cap, "save to memory");
    CHECK(cmol_session_save_file(s, file) == CMOL_OK, "save to a file");
    p.max_new_tokens = 8;
    na = run_steps(s, "", &p, a, 8);

    {
        /* Another instance with another context size, as after a restart */
        cmol_config_t   cfg = CMOL_DEFAULT_CONFIG;
        cmol_model_t   *m2;
        cmol_session_t *s2;
        cfg.max_sessions = 1;
        cfg.max_ctx      = pos + 20;
        m2 = cmol_load(path, &cfg, NULL);
        s2 = m2 ? cmol_session_acquire(m2) : NULL;
        CHECK(s2 && cmol_session_load_file(s2, file) == CMOL_OK && cmol_session_pos(s2) == pos,
              "load into a new instance with a smaller context");
        nb = s2 ? run_steps(s2, "", &p, b, 8) : 0;
        CHECK(na > 0 && na == nb && !memcmp(a, b, (size_t)na * sizeof a[0]),
              "the reply goes on with the same tokens");
        cmol_free(m2);

        cfg.max_ctx = pos - 1;
        m2 = cmol_load(path, &cfg, NULL);
        s2 = m2 ? cmol_session_acquire(m2) : NULL;
        CHECK(s2 && cmol_session_load_file(s2, file) == CMOL_ERR_CTX_FULL && cmol_session_pos(s2) == 0,
              "too many tokens for the context: CTX_FULL, session empty");
        cmol_free(m2);
    }
    remove(file);

    f.at = 0;
    run_steps(s, " Meanwhile, the king of France", &p, b, 8);
    CHECK(cmol_session_load(s, mem_read, &f) == CMOL_OK && f.at == f.len, "load over another conversation");
    nb = run_steps(s, "", &p, b, 8);
    CHECK(na == nb && !memcmp(a, b, (size_t)na * sizeof a[0]), "same tokens again");

    /* Damage must be noticed: every byte of the header and the checksum, and
     * samples of what is in between. */
    for (ok = 1, i = 0; i < 32 + 16 + 8; i++) {
        cmol_err_t e;
        at = i < 32 ? (size_t)i
           : i < 48 ? 32 + (f.len - 40) / 16 * (size_t)(i - 32) + (size_t)i % 4
                    : f.len - (size_t)(56 - i);
        f.buf[at] ^= 0x40;
        f.at = 0;
        e = cmol_session_load(s, mem_read, &f);
        ok = ok && e != CMOL_OK && cmol_session_pos(s) == 0;
        f.buf[at] ^= 0x40;
    }
    CHECK(ok, "a changed byte anywhere is noticed, session empty");

    f.at = 0;
    f.buf[8] ^= 1;
    CHECK(cmol_session_load(s, mem_read, &f) == CMOL_ERR_MISMATCH, "another model: MISMATCH");
    f.buf[8] ^= 1;
    f.at = 0;
    f.len--;
    CHECK(cmol_session_load(s, mem_read, &f) == CMOL_ERR_IO && cmol_session_pos(s) == 0,
          "cut short: IO, session empty");
    f.at = f.len = 0;
    CHECK(cmol_session_load(s, mem_read, &f) == CMOL_ERR_IO, "empty file: IO");
    CHECK(cmol_session_load_file(s, "build/tests/nothing-here") == CMOL_ERR_IO, "no such file: IO");

    CHECK(cmol_session_save(s, mem_write, &f) == CMOL_OK, "save an empty session");
    f.at = 0;
    CHECK(cmol_session_load(s, mem_read, &f) == CMOL_OK && cmol_session_pos(s) == 0, "and load it");
    f.len = 0;
    f.cap = 40;
    run_steps(s, "Hello", &p, b, 8);
    CHECK(cmol_session_save(s, mem_write, &f) == CMOL_ERR_IO, "disk full while saving: IO");

    cmol_session_reset(s);
    cmol_begin(s, "The miller is grumpy because", &p);
    for (i = 0; i < 2; i++) cmol_step(s, &tok);
    CHECK(cmol_session_save(s, mem_write, &f) == CMOL_ERR_ARGS, "not while a prompt is being read");
    CHECK(cmol_session_save(NULL, mem_write, &f) == CMOL_ERR_ARGS &&
          cmol_session_save(s, NULL, &f) == CMOL_ERR_ARGS &&
          cmol_session_load(NULL, mem_read, &f) == CMOL_ERR_ARGS &&
          cmol_session_load_file(s, NULL) == CMOL_ERR_ARGS, "NULL arguments");
    free(f.buf);
    cmol_session_release(s);
}

static void live_test_ctx_full(cmol_model_t *m) {
    printf("\n[Live: prompt larger than the space left]\n");
    cmol_session_t *s = m ? cmol_session_acquire(m) : NULL;
    if (!s) { printf("  SKIP  (no model)\n"); return; }

    static char longp[2048];
    cmol_gen_params_t p = CMOL_DEFAULT_PARAMS;
    int32_t tok;
    int     i, pos;
    p.max_new_tokens = 0;
    for (i = 0; i < 300; i++) memcpy(longp + i * 6, " hello", 6); /* ctx is 512 */
    run_steps(s, longp, &p, &tok, 1);
    pos = cmol_session_pos(s);
    CHECK(cmol_begin(s, longp, &p) == CMOL_ERR_CTX_FULL, "begin reports CTX_FULL");
    CHECK(cmol_session_pos(s) == pos,                    "session left as it was");
    CHECK(cmol_begin(s, " ok", &p) == CMOL_OK,           "a shorter prompt still works");
    cmol_session_release(s);
}

static void live_test_load_buffer(const char *path, cmol_model_t *m) {
    printf("\n[Live: cmol_load_buffer]\n");
    if (!m) { printf("  SKIP  (no model)\n"); return; }

    FILE *f = fopen(path, "rb");
    long  size = 0;
    if (f && fseek(f, 0, SEEK_END) == 0) size = ftell(f);
    char *gguf = size > 0 ? (char *)malloc((size_t)size) : NULL;
    if (!gguf) { FAIL("read model file"); if (f) fclose(f); return; }
    rewind(f);
    CHECK(fread(gguf, 1, (size_t)size, f) == (size_t)size, "read model file");
    fclose(f);

    cmol_config_t cfg = CMOL_DEFAULT_CONFIG;
    cfg.max_ctx      = 128;
    cfg.max_sessions = 1;

    cmol_gen_params_t p = CMOL_DEFAULT_PARAMS;
    p.temperature    = 0.0f;
    p.max_new_tokens = 8;

    collect_ctx_t want; memset(&want, 0, sizeof want);
    cmol_session_t *s = cmol_session_acquire(m);
    cmol_generate(s, "Hello", &p, collect_cb, &want);
    cmol_session_release(s);

    size_t need = cmol_arena_estimate_buffer(gguf, (size_t)size, &cfg);
    CHECK(need > 0 && need == cmol_arena_estimate(path, &cfg), "same estimate as from the path");

    /* off by one: the worst case the estimate has to cover */
    char *block = (char *)malloc(need + 1), *work = block + 1;
    cmol_err_t err;
    int own;
    memset(block, 0xA5, need + 1);
    for (own = 0; own < 2; own++) {
        cmol_model_t *b = cmol_load_buffer(gguf, (size_t)size, own ? NULL : work,
                                           own ? 0 : need, &cfg, &err);
        CHECK(b && err == CMOL_OK, own ? "loads with its own memory" : "loads into caller's memory");
        if (!b) continue;
        collect_ctx_t got; memset(&got, 0, sizeof got);
        s = cmol_session_acquire(b);
        cmol_generate(s, "Hello", &p, collect_cb, &got);
        CHECK(want.len > 0 && strcmp(want.buf, got.buf) == 0, "same reply as cmol_load");
        cmol_session_release(s);
        cmol_free(b);
    }
    CHECK(!cmol_load_buffer(gguf, (size_t)size, work, need / 2, &cfg, &err) &&
          err == CMOL_ERR_OOM, "too little memory: OOM");
    CHECK(!cmol_load_buffer(gguf + 1, (size_t)size - 1, NULL, 0, &cfg, &err) &&
          err == CMOL_ERR_ARGS, "unaligned file rejected");
    CHECK(!cmol_load_buffer(gguf, 1000, NULL, 0, &cfg, &err) && err != CMOL_OK, "cut-off file rejected");
    free(block);
    free(gguf);
}

/* Prompts of every length mod 4, read with and without batching. */
static void live_test_prefill_chunk(const char *path, cmol_model_t *m) {
    printf("\n[Live: prefill_chunk]\n");
    static const char *const prompts[] = {
        "The old miller", "The old miller walked", "The old miller walked home and",
        "The old miller walked home and sat", "The old miller walked home and sat down by the fire",
    };
    cmol_config_t     cfg = CMOL_DEFAULT_CONFIG;
    cmol_gen_params_t p   = CMOL_DEFAULT_PARAMS;
    cmol_model_t     *m1;
    cmol_session_t   *s, *s1;
    int               i, j, v = m->hparams.vocab_size, close = 1, steps = 0, steps1 = 0, pos_ok = 1;
    int32_t           tok;

    cfg.max_ctx = 128; cfg.max_sessions = 1; cfg.prefill_chunk = 1;
    m1 = cmol_load(path, &cfg, NULL);
    CHECK(m1 != NULL, "loads with prefill_chunk = 1");
    CHECK(cmol_arena_estimate(path, &cfg) > 0, "estimate");
    if (!m1) return;
    s  = cmol_session_acquire(m);
    s1 = cmol_session_acquire(m1);
    p.max_new_tokens = 0;
    for (i = 0; i < 5; i++) {
        const float *a, *b;
        float        diff = 0.0f, most = 0.0f;
        cmol_begin(s,  prompts[i], &p);
        cmol_begin(s1, prompts[i], &p);
        while (cmol_step(s,  &tok) > 0) steps++;
        while (cmol_step(s1, &tok) > 0) steps1++;
        if (cmol_session_pos(s) != cmol_session_pos(s1)) pos_ok = 0;
        a = cmol_model_forward(m,  s,  100, cmol_session_pos(s));
        b = cmol_model_forward(m1, s1, 100, cmol_session_pos(s1));
        for (j = 0; j < v; j++) {
            if (fabsf(a[j] - b[j]) > diff) diff = fabsf(a[j] - b[j]);
            if (fabsf(b[j]) > most) most = fabsf(b[j]);
        }
        if (!(diff <= 1e-2f * most)) close = 0;
        printf("         %d tokens: largest difference %g of %g\n", cmol_session_pos(s), diff, most);
    }
    printf("         %d steps, one at a time %d\n", steps, steps1);
    CHECK(pos_ok, "every prompt token is read");
    CHECK(close, "same logits, up to rounding");
    CHECK(steps <= steps1, "no more steps than one at a time");
    cmol_session_release(s);
    cmol_free(m1);
}

static void live_test_multi_turn(cmol_model_t *m) {
    printf("\n[Live: multi-turn (KV cache accumulation)]\n");
    if (!m) { printf("  SKIP  (no model)\n"); return; }

    cmol_session_t *s = cmol_session_acquire(m);
    if (!s) { printf("  SKIP  (no session)\n"); return; }

    cmol_gen_params_t p = CMOL_DEFAULT_PARAMS;
    p.max_new_tokens = 5;
    p.seed           = 7;

    collect_ctx_t ctx1; memset(&ctx1, 0, sizeof ctx1);
    cmol_err_t rc1 = cmol_generate(s, "Hello", &p, collect_cb, &ctx1);

    collect_ctx_t ctx2; memset(&ctx2, 0, sizeof ctx2);
    cmol_err_t rc2 = cmol_generate(s, " world", &p, collect_cb, &ctx2);

    CHECK(rc1 == CMOL_OK,    "first turn OK");
    CHECK(rc2 == CMOL_OK,    "second turn OK");
    CHECK(ctx1.n_tokens > 0, "first turn produced tokens");
    CHECK(ctx2.n_tokens > 0, "second turn produced tokens");

    cmol_session_release(s);
}

/* =========================================================================
 * main
 * ====================================================================== */

int main(void) {
    /* ── Unit tests (always run) ───────────────────────────────────────── */
    printf("=== test_generate ===\n");
    printf("\n[Unit tests — no model required]\n");

    test_strerror();
    test_version();
    test_load_null_args();
    test_session_null_guards();
    test_generate_null_args();
    test_step_null_args();
    test_load_buffer_args();
    test_arena_estimate_null();
    test_encode_null_guards();
    test_chatml_format();

    /* ── Live tests ─────────────────────────────────────────────────────── */
    const char *gguf_path = getenv("CMOL_TEST_GGUF");
    if (!gguf_path || !gguf_path[0]) {
        printf("\n[Live tests skipped — set CMOL_TEST_GGUF=/path/to/model.gguf]\n");
        goto done;
    }
    printf("\n[Live tests — model: %s]\n", gguf_path);

    cmol_model_t *m = NULL;
    live_test_load(gguf_path, &m);
    live_test_arena_estimate(gguf_path);
    live_test_session_pool(m);
    live_test_generate_basic(m);
    live_test_generate_greedy_deterministic(m);
    live_test_generate_eos_terminates(m);
    live_test_callback_abort(m);
    live_test_session_reset(m);
    live_test_multi_turn(m);
    live_test_load_buffer(gguf_path, m);
    live_test_step(m);
    live_test_prefill_chunk(gguf_path, m);
    live_test_interleave(m);
    live_test_continue(m);
    live_test_rewind(m);
    live_test_save(gguf_path, m);
    live_test_ctx_full(m);
    live_test_repeat_window(m);

    cmol_free(m);
    PASS("cmol_free succeeds");

done:
    printf("\n=== %d/%d passed ===\n", g_pass, g_pass + g_fail);
    return g_fail ? 1 : 0;
}
