/*
 * miller.c — talk to a character who can use tools (see docs/GUIDE.md)
 *
 * Usage:
 *   build/examples/miller <qwen3.gguf> [thinking tokens, default 60]
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "cmol.h"
#include "cmol_chat.h"

static const char *const persona =
    "You are Bram, a grumpy miller in a small village. Answer in one or two "
    "short sentences. Use check_stock before saying what you have, and "
    "sell_item when the customer buys something.";

static const char *const tools =
    "{\"type\": \"function\", \"function\": {\"name\": \"check_stock\", "
    "\"description\": \"See how many sacks are in the mill\", "
    "\"parameters\": {\"type\": \"object\", \"properties\": {\"item\": "
    "{\"type\": \"string\", \"enum\": [\"flour\", \"oats\"]}}, \"required\": [\"item\"]}}}\n"
    "{\"type\": \"function\", \"function\": {\"name\": \"sell_item\", "
    "\"description\": \"Sell sacks to the customer\", "
    "\"parameters\": {\"type\": \"object\", \"properties\": {\"item\": "
    "{\"type\": \"string\", \"enum\": [\"flour\", \"oats\"]}, \"count\": "
    "{\"type\": \"integer\"}}, \"required\": [\"item\", \"count\"]}}}";

static int flour = 3, oats = 0;

/* A real program would use a JSON parser; this only looks for known words. */
static const char *run_tool(const char *call) {
    static char out[96];
    int  *stock = strstr(call, "flour") ? &flour : strstr(call, "oats") ? &oats : NULL;
    const char *count = strstr(call, "\"count\":");

    if (!stock) return "{\"error\": \"unknown item\"}";
    if (strstr(call, "\"check_stock\"")) {
        snprintf(out, sizeof out, "{\"sacks\": %d}", *stock);
        return out;
    }
    if (strstr(call, "\"sell_item\"") && count) {
        int n = atoi(count + strlen("\"count\":"));
        if (n < 1 || n > *stock) return "{\"error\": \"not enough in stock\"}";
        *stock -= n;
        snprintf(out, sizeof out, "{\"sold\": %d, \"left\": %d}", n, *stock);
        return out;
    }
    return "{\"error\": \"unknown tool\"}";
}

int main(int argc, char **argv) {
    static char       buf[8192];
    char              line[512];
    cmol_config_t     cfg    = CMOL_DEFAULT_CONFIG;
    cmol_gen_params_t params = CMOL_DEFAULT_PARAMS;
    cmol_chat_t       chat;
    cmol_chat_piece_t piece;
    cmol_err_t        err;
    int               r;

    if (argc < 2) {
        fprintf(stderr, "usage: %s <qwen3.gguf> [thinking tokens]\n", argv[0]);
        return 1;
    }
    cfg.max_sessions = 1;
    params.temperature    = 0.0f;
    params.repeat_penalty = 1.0f;  /* tool calls have to repeat names */

    cmol_model_t *m = cmol_load(argv[1], &cfg, &err);
    if (!m) { fprintf(stderr, "%s\n", cmol_strerror(err)); return 1; }

    cmol_session_t *s = cmol_session_acquire(m);
    err = cmol_chat_init(&chat, m, s, NULL, buf, sizeof buf);
    if (err == CMOL_OK) err = cmol_chat_system(&chat, persona, tools);
    if (err != CMOL_OK) { fprintf(stderr, "chat: %s\n", cmol_strerror(err)); return 1; }
    cmol_chat_think_limit(&chat, argc > 2 ? atoi(argv[2]) : 60);

    while (printf("> "), fflush(stdout), fgets(line, sizeof line, stdin)) {
        int rounds = 0;
        line[strcspn(line, "\n")] = '\0';
        if (!*line) break;
        cmol_chat_user(&chat, line);

        do {
            err = cmol_chat_begin(&chat, &params);
            if (err != CMOL_OK) { fprintf(stderr, "%s\n", cmol_strerror(err)); return 1; }

            while ((r = cmol_chat_step(&chat, &piece)) > 0) {
                if (piece.kind == CMOL_PIECE_TEXT) fputs(piece.text, stdout);
                if (piece.kind == CMOL_PIECE_THINK) fprintf(stderr, "%s", piece.text);
                if (piece.kind == CMOL_PIECE_CALL) {
                    const char *result = run_tool(piece.text);
                    fprintf(stderr, "[%s -> %s]\n", piece.text, result);
                    cmol_chat_tool_result(&chat, result);
                }
                fflush(stdout);
            }
            if (r < 0) { fprintf(stderr, "%s\n", cmol_strerror((cmol_err_t)r)); return 1; }
        } while (cmol_chat_pending(&chat) && ++rounds < 4);
        printf("\n");
    }

    cmol_session_release(s);
    cmol_free(m);
    return 0;
}
