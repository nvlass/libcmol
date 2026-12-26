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

#ifndef CMOL_CHAT_H
#define CMOL_CHAT_H

#include "cmol.h"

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

#endif /* CMOL_CHAT_H */
