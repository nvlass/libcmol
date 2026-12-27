/*
 * chat.c — chat, tool-call and thinking formats
 *
 * Included by src/cmol.c, but uses only the public API: it must also compile
 * on its own with nothing but include/ (checked by `make test`).
 */

#include "../include/cmol_chat.h"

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
