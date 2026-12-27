/*
 * test_grammar.c — GBNF grammars: compiling, matching, constrained replies
 *
 * Live tests need CMOL_TEST_GGUF.
 */

#include "../include/cmol_chat.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_pass = 0, g_fail = 0;
#define CHECK(cond, msg) do { \
    if (cond) { printf("  PASS  %s\n", (msg)); g_pass++; } \
    else      { printf("  FAIL  %s\n", (msg)); g_fail++; } } while (0)

static unsigned char g_buf[65536];
static char          g_msg[200];

static const cmol_grammar_t *compile(const char *rules) {
    return cmol_grammar_compile(rules, NULL, NULL, g_buf, sizeof g_buf, g_msg, sizeof g_msg);
}

/* Each text starts with the expected result: 0, 1 or 2 (CMOL_MATCH_*). */
static void matches(const char *what, const char *rules, const char *const *texts) {
    const cmol_grammar_t *g = compile(rules);
    int ok = g != NULL;
    if (!g) printf("         %s\n", g_msg);
    for (; g && *texts; texts++)
        if (cmol_grammar_match(g, *texts + 1) != **texts - '0') {
            printf("         want %c, got %d: \"%s\"\n", **texts,
                   cmol_grammar_match(g, *texts + 1), *texts + 1);
            ok = 0;
        }
    CHECK(ok, what);
}

static void test_match(void) {
    printf("\n[matching]\n");
    matches("strings and alternatives", "root ::= \"yes\" | \"no\" | \"\"",
            (const char *[]){ "2yes", "2no", "2", "1ye", "0yo", "0yess", NULL });
    matches("* + ?", "root ::= \"a\"* \"b\"+ \"c\"?",
            (const char *[]){ "2b", "2aabbc", "1aa", "0ac", "0bcc", NULL });
    matches("{m} {m,} {m,n} {0,n}", "root ::= \"a\"{2} \"b\"{1,} \"c\"{1,2} \"d\"{0,2} \"e\"{0}",
            (const char *[]){ "2aabc", "2aabbbccdd", "0abc", "0aabcccd", "0aabcddd", "1aabb", "0aabce", NULL });
    matches("classes, ranges, escapes", "root ::= [a-c\\x30-9_-] [^a-c\\n\\]] [\\u03b1-\\U000003C9]",
            (const char *[]){ "2axα", "25-ω", "2-dβ", "0daα", "0aaα", "0a\nα", "0a]α", "0axa", NULL });
    matches("characters of every length", "root ::= [^\"]+ \"\\\"\" .",
            (const char *[]){ "2aż漢😀\"é", "1aż漢", "1\xe6\xbc", "0\xff", "0\"", "0\xed\xa0\x80", NULL });
    matches("groups over several lines, comments",
            "# a list\nroot ::= ( # items\n  \"- \" item\n  \"\\n\" )+\r\n\r\nitem ::= [a-z]+ |\n  [0-9]+ # end",
            (const char *[]){ "2- ab\n- 12\n", "1- ab\n- 1", "0- a1\n", NULL });
    matches("nesting", "root ::= \"(\" root \")\" | \"x\"",
            (const char *[]){ "2x", "2((((((((((x))))))))))", "1((x)", "0((x)))", NULL });
    matches("ambiguous rules", "root ::= (a a?)* \"!\"\na ::= \"a\" | \"a\" \"b\"? | \"ab\"",
            (const char *[]){ "2aaaaaaaaaaaaaaaaaaaaaaaaaab!", "0abb!", NULL });
    {
        const cmol_grammar_t *g = cmol_grammar_compile("root ::= \"a\" tail", "tail ::= \"b\"\nall ::= root root",
                                                       "all", g_buf, sizeof g_buf, NULL, 0);
        CHECK(g && cmol_grammar_match(g, "abab") == CMOL_MATCH_FULL && cmol_grammar_match(g, "ab") == CMOL_MATCH_START,
              "two texts and another start rule");
        CHECK(cmol_grammar_match(NULL, "") == CMOL_ERR_ARGS && cmol_grammar_match(g, NULL) == CMOL_ERR_ARGS, "NULL arguments");
    }
}

static void test_errors(void) {
    printf("\n[errors]\n");
    static const char *const bad[][2] = {
        { "",                             "no start rule" },
        { "root ::= \"a",                 "line 1: \" without closing \"" },
        { "\n\nroot = \"a\"",             "line 3: ::= expected" },
        { "root ::= x",                   "x: rule isn't defined" },
        { "root ::= \"a\"\nroot ::= \"b\"", "line 2: rule defined twice" },
        { "root ::= [abc",                "line 1: [ without ]" },
        { "root ::= []",                  "line 1: [] matches nothing" },
        { "root ::= (\"a\"",              "line 1: ( without )" },
        { "root ::= \"a\")",              "line 1: unexpected character" },
        { "root ::= *",                   "line 1: nothing to repeat" },
        { "root ::= \"a\"{3,2}",          "line 1: {m,n} is backwards" },
        { "root ::= \"a\"{99999}",        "line 1: too many repetitions" },
        { "root ::= \"\\q\"",             "line 1: unknown escape" },
        { "root ::= \"\\x4\"",            "line 1: bad \\x, \\u or \\U escape" },
        { "root ::= \"\xff\"",            "line 1: not valid UTF-8" },
        { "root ::= a \"x\"\na ::= b\nb ::= \"y\"? a", "b: rule can repeat itself without reading anything" },
        { "root ::= (\"a\"*)*",           "a ( )* or similar: rule can repeat itself without reading anything" },
    };
    size_t cap;
    int    i, ok = 1;
    for (i = 0; i < (int)(sizeof bad / sizeof *bad); i++)
        if (compile(bad[i][0]) || strcmp(g_msg, bad[i][1]) != 0) {
            printf("         \"%s\": %s\n", bad[i][0], g_msg);
            ok = 0;
        }
    CHECK(ok, "each mistake is refused and named");
    CHECK(!cmol_grammar_compile("root ::= x", NULL, NULL, g_buf, sizeof g_buf, NULL, 0) &&
          !cmol_grammar_compile(NULL, NULL, NULL, g_buf, sizeof g_buf, NULL, 0) &&
          !cmol_grammar_compile("root ::= \"a\"", NULL, NULL, NULL, 0, NULL, 0), "NULL arguments");

    /* Every size, in a block of exactly that size: sanitizers see overruns. */
    for (cap = 0, ok = 0; cap < 2048; cap++) {
        unsigned char *b = (unsigned char *)malloc(cap ? cap : 1);
        const cmol_grammar_t *g = cmol_grammar_compile(
            "root ::= ([^a-f] x{0,3} | \"b\")+\nx ::= [0-9]", NULL, NULL, b, cap, g_msg, sizeof g_msg);
        if (g && !ok) { ok = 1; printf("         fits in %d bytes\n", (int)cap); }
        if (ok && !(g && cmol_grammar_match(g, "g12b") == CMOL_MATCH_FULL)) ok = -1;
        if (!ok && strcmp(g_msg, "buffer too small") != 0 && strncmp(g_msg, "line ", 5) != 0) ok = -1;
        free(b);
    }
    CHECK(ok == 1, "any buffer size: works or \"buffer too small\"");
}

/* ---- Live -------------------------------------------------------------- */

static int reply(cmol_model_t *m, cmol_session_t *s, const char *prompt,
                 const cmol_gen_params_t *p, char *out, size_t cap, int32_t *end) {
    int32_t tok = -1;
    int     r = cmol_begin(s, prompt, p);
    out[0] = '\0';
    if (r != CMOL_OK) return r;
    while ((r = cmol_step(s, &tok)) > 0)
        if (r == CMOL_STEP_TOKEN) strncat(out, cmol_decode_token(m, tok), cap - strlen(out) - 1);
    *end = tok;
    return r;
}

static void live(cmol_model_t *m) {
    printf("\n[Live: constrained replies]\n");
    cmol_session_t       *s = cmol_session_acquire(m);
    cmol_gen_params_t     p = CMOL_DEFAULT_PARAMS;
    const cmol_grammar_t *g;
    char                  a[1024], b[1024];
    int32_t               end;
    int                   i, ok, start;
    p.temperature    = 0.0f;
    p.repeat_penalty = 1.0f;
    p.max_new_tokens = 60;

    /* Something no model would write by itself */
    g = compile("root ::= \"Zq\" [0-9]{3} \"漢ż\" (\"#\" | \"%\") \"xX\"");
    CHECK(g && cmol_session_constrain(s, g, NULL) == CMOL_OK, "constrain");
    reply(m, s, "The capital of France is", &p, a, sizeof a, &end);
    printf("         \"%s\"\n", a);
    CHECK(cmol_grammar_match(g, a) == CMOL_MATCH_FULL && end >= 0, "unlikely text: matches, and the reply ends");
    start = cmol_session_pos(s);
    CHECK(start > 0 && reply(m, s, " And", &p, b, sizeof b, &end) == CMOL_STEP_DONE && !b[0] && end >= 0,
          "a complete match stays complete until constrained again");

    g = compile("root ::= \"{\\\"city\\\": \\\"\" [A-Za-z ]{1,20} \"\\\", \\\"people\\\": \" [1-9] [0-9]{0,8} \"}\"");
    for (i = 0, ok = 1; i < 12; i++) {
        cmol_session_reset(s);
        p.temperature = 1.5f;
        p.seed  = 100u + (unsigned)i;
        p.top_k = i % 3 == 0 ? 0 : i % 3 == 1 ? 1 : 40;
        p.top_p = i % 2 ? 0.9f : 1.0f;
        cmol_session_constrain(s, g, NULL);
        reply(m, s, "Describe a city as JSON:\n", &p, a, sizeof a, &end);
        if (cmol_grammar_match(g, a) != CMOL_MATCH_FULL || end < 0) { ok = 0; printf("         \"%s\"\n", a); }
    }
    printf("         \"%s\"\n", a);
    CHECK(ok, "hot sampling with every top_k / top_p setting still matches");

    p.temperature    = 0.0f;
    p.max_new_tokens = 12;
    cmol_session_reset(s);
    reply(m, s, "The capital of France is", &p, a, sizeof a, &end);
    g = compile("root ::= .*");
    cmol_session_reset(s);
    cmol_session_constrain(s, g, NULL);
    reply(m, s, "The capital of France is", &p, b, sizeof b, &end);
    CHECK(a[0] && !strcmp(a, b), "a grammar that allows everything changes nothing");

    g = compile("root ::= \"abc\" [0-9]{4}");
    CHECK(cmol_session_constrain(s, g, "abx") == CMOL_ERR_ARGS, "so_far doesn't fit: refused");
    cmol_session_reset(s);
    reply(m, s, "The capital of France is", &p, b, sizeof b, &end);
    CHECK(!strcmp(a, b), "and the reply is free");
    cmol_session_reset(s);
    cmol_session_constrain(s, g, "abc4");
    reply(m, s, "abc4", &p, b, sizeof b, &end);
    CHECK(strlen(b) == 3 && strspn(b, "0123456789") == 3, "so_far is taken into account");

    cmol_session_constrain(s, g, NULL);
    cmol_session_rewind(s, 0);
    reply(m, s, "The capital of France is", &p, b, sizeof b, &end);
    CHECK(!strcmp(a, b), "rewind ends the constraint");
    CHECK(cmol_session_constrain(NULL, g, NULL) == CMOL_ERR_ARGS, "NULL session");
    cmol_session_release(s);
}

static void live_calls(cmol_model_t *m) {
    printf("\n[Live: tool calls]\n");
    const cmol_chat_format_t *fmt = cmol_chat_detect(m);
    if (!fmt || !fmt->call_open) { printf("  SKIP  (model without tools)\n"); return; }

    static char          buf[4096];
    static unsigned char mem[8192];
    cmol_session_t      *s = cmol_session_acquire(m);
    cmol_chat_t          c;
    cmol_chat_piece_t    piece;
    cmol_gen_params_t    p = CMOL_DEFAULT_PARAMS;
    char                 call[512] = "", text[1024];
    int                  r, turn, n = 0, ok = 1;
    p.temperature    = 0.0f;
    p.repeat_penalty = 1.0f;
    p.max_new_tokens = 80;

    cmol_chat_init(&c, m, s, NULL, buf, sizeof buf);
    cmol_chat_think_limit(&c, 0);
    CHECK(cmol_chat_call_grammar(&c, "root ::= oops", mem, sizeof mem, g_msg, sizeof g_msg) == CMOL_ERR_INVALID
          && !strcmp(g_msg, "oops: rule isn't defined"), "wrong grammar is reported");
    /* Names the model wasn't told: only the grammar can produce them. */
    r = cmol_chat_call_grammar(&c, "root ::= \"{\\\"name\\\": \\\"zq_weather\\\", \\\"arguments\\\": {\\\"town\\\": \\\"\" [A-Z] [a-z]+ \"\\\"}}\"",
                               mem, sizeof mem, g_msg, sizeof g_msg);
    CHECK(r == CMOL_OK, "grammar for calls");
    cmol_chat_system(&c, NULL,
        "{\"type\": \"function\", \"function\": {\"name\": \"get_weather\", "
        "\"description\": \"Current weather in a city\", \"parameters\": "
        "{\"type\": \"object\", \"properties\": {\"city\": {\"type\": \"string\"}}, "
        "\"required\": [\"city\"]}}}");
    for (turn = 0; turn < 2; turn++) {
        cmol_chat_user(&c, turn ? "And in Paris?" : "What is the weather in Athens?");
        cmol_chat_begin(&c, &p);
        while ((r = cmol_chat_step(&c, &piece)) > 0)
            if (piece.kind == CMOL_PIECE_CALL) {
                snprintf(call, sizeof call, "%s", piece.text);
                printf("         %s\n", call);
                ok = ok && !strncmp(call, "{\"name\": \"zq_weather\", \"arguments\": {\"town\": \"", 45)
                        && !strcmp(call + strlen(call) - 3, "\"}}");
                n++;
                cmol_chat_tool_result(&c, "{\"sky\": \"clear\"}");
            }
        CHECK(r == CMOL_STEP_DONE, "reply ends");
        text[0] = '\0';
        cmol_chat_begin(&c, &p);
        while ((r = cmol_chat_step(&c, &piece)) > 0)
            if (piece.kind == CMOL_PIECE_TEXT) strncat(text, piece.text, sizeof text - strlen(text) - 1);
        printf("         text: %s\n", text);
        ok = ok && text[0];
    }
    CHECK(n >= 1 && ok, "calls follow the grammar, the answers are free text");
    CHECK(cmol_chat_call_grammar(&c, NULL, NULL, 0, NULL, 0) == CMOL_OK, "and off again");
    cmol_session_release(s);
}

int main(void) {
    const char *path = getenv("CMOL_TEST_GGUF");
    printf("=== test_grammar ===\n");
    test_match();
    test_errors();
    if (path && *path) {
        cmol_config_t cfg = CMOL_DEFAULT_CONFIG;
        cmol_model_t *m;
        cfg.max_ctx      = 1024;
        cfg.max_sessions = 1;
        m = cmol_load(path, &cfg, NULL);
        CHECK(m != NULL, "model loads");
        if (m) { live(m); live_calls(m); }
        cmol_free(m);
    } else {
        printf("\n[Live tests skipped: set CMOL_TEST_GGUF]\n");
    }
    printf("\n=== %d/%d passed", g_pass, g_pass + g_fail);
    if (g_fail) printf(", %d FAILED", g_fail);
    printf(" ===\n");
    return g_fail ? 1 : 0;
}
