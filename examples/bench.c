/*
 * bench.c — how fast does a model run on this machine?
 *
 * Usage:
 *   build/examples/bench <model.gguf> [-p tokens] [-n tokens] [-r runs] [-b 1|4]
 *                                      [-c cores] [-C cores]
 *
 *   -p  prompt tokens to read    (default 33: the last one counts as reply)
 *   -n  reply tokens to generate (default 16)
 *   -r  timed runs               (default 3), after one untimed warm-up run
 *   -b  prompt tokens to read at once: 4 (default, if the CPU can) or 1
 *   -c  cores to use (default 1)
 *   -C  cores for the reply, if different: often fewer are faster
 *
 * The reply is greedy, so two builds can also be compared by their output.
 * "disk reads" counts memory pages that had to come from the file during a run.
 * If it isn't close to 0, there is too little free memory for the model, and
 * the run measures the disk.
 */

#define _DEFAULT_SOURCE /* clock_gettime, getrusage with -std=c99 on Linux */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <time.h>
#include "cmol.h"
#include "cmol_threads.h"

#define MAX_TOKENS 1024

typedef struct {
    double prompt_s, reply_s; /* seconds per token */
    long   disk_reads;
    int    n_prompt, n_passes, n_reply;
} result_t;

static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + (double)t.tv_nsec * 1e-9;
}

static long disk_reads(void) {
    struct rusage u;
    getrusage(RUSAGE_SELF, &u);
    return u.ru_majflt;
}

static void on_log(int level, const char *msg, void *ud) {
    (void)ud;
    if (level <= CMOL_LOG_INFO) printf("%s\n", msg);
}

/* About n tokens of ordinary text. */
static int make_prompt(cmol_model_t *m, int n, char *buf, size_t cap) {
    static const char *words[] = {
        "The", " old", " miller", " walked", " along", " the", " river", " and",
        " counted", " his", " sheep", " before", " the", " sun", " went", " down." };
    static int32_t ids[MAX_TOKENS + 8];
    size_t len = 0;
    int    i, got = 0;
    buf[0] = '\0';
    for (i = 0; got < n; i++) {
        const char *w = words[i % 16];
        if (len + strlen(w) + 2 > cap) return -1;
        if (i && i % 16 == 0) buf[len++] = ' ';
        strcpy(buf + len, w);
        len += strlen(w);
        got  = cmol_encode(m, buf, ids, MAX_TOKENS + 8);
        if (got < 0) return got;
    }
    return got;
}

/* Timed per token.  The pass that reads the last prompt token also computes the
 * first reply token, so it counts as reply. */
static int run(cmol_model_t *m, cmol_session_t *s, const char *prompt, int n,
               result_t *out, int show) {
    cmol_gen_params_t params = CMOL_DEFAULT_PARAMS;
    int32_t tok;
    double  t0, t1, t2;
    long    reads = disk_reads();
    int     r;

    params.temperature    = 0.0f;
    params.repeat_penalty = 1.0f;
    params.max_new_tokens = n;
    memset(out, 0, sizeof *out);

    cmol_session_reset(s);
    t0 = t1 = now();
    r  = cmol_begin(s, prompt, &params);
    if (r != CMOL_OK) return r;
    while ((r = cmol_step(s, &tok)) > 0 || tok >= 0) {
        if (r == CMOL_STEP_PROMPT) {
            out->n_prompt = cmol_session_pos(s);
            out->n_passes++;
            t1 = now();
        } else {
            out->n_reply++;
            if (show && r > 0) fputs(cmol_decode_token(m, tok), stdout);
        }
        if (r <= 0) break;
    }
    if (r < 0) return r;
    t2 = now();
    if (out->n_prompt) out->prompt_s = (t1 - t0) / out->n_prompt;
    if (out->n_reply)  out->reply_s  = (t2 - t1) / out->n_reply;
    out->disk_reads = disk_reads() - reads;
    return CMOL_OK;
}

static double per_second(double s) { return s > 0.0 ? 1.0 / s : 0.0; }

int main(int argc, char **argv) {
    int             n_prompt = 33, n_reply = 16, runs = 3, i, r = CMOL_OK;
    cmol_config_t   cfg = CMOL_DEFAULT_CONFIG;
    cmol_threads_t *pool = NULL;
    cmol_model_t   *m;
    cmol_session_t *s;
    cmol_err_t      err;
    result_t        res, best = { 0 };
    static char     prompt[MAX_TOKENS * 8];

    for (i = 2; i + 1 < argc; i += 2) {
        int v = atoi(argv[i + 1]);
        if      (!strcmp(argv[i], "-p")) n_prompt = v;
        else if (!strcmp(argv[i], "-n")) n_reply  = v;
        else if (!strcmp(argv[i], "-r")) runs     = v;
        else if (!strcmp(argv[i], "-b")) cfg.prefill_chunk = v;
        else if (!strcmp(argv[i], "-c")) cfg.prompt_cores  = v;
        else if (!strcmp(argv[i], "-C")) cfg.reply_cores   = v;
        else break;
    }
    if (argc < 2 || i != argc || n_prompt < 2 || n_prompt > MAX_TOKENS ||
        n_reply < 1 || n_reply > MAX_TOKENS || runs < 1 ||
        cfg.prompt_cores < 1 || cfg.reply_cores < 0) {
        fprintf(stderr, "usage: %s <model.gguf> [-p tokens] [-n tokens] [-r runs] [-b 1|4]\n"
                        "       [-c cores] [-C cores for the reply]\n"
                        "       tokens: up to %d, at least 2 for -p\n"
                        "       -b 1: read the prompt one token at a time\n", argv[0], MAX_TOKENS);
        return 1;
    }

    setvbuf(stdout, NULL, _IONBF, 0); /* show progress on slow machines */
    cfg.max_sessions = 1;
    cfg.max_ctx      = n_prompt + n_reply + 8;
    cfg.log_fn       = on_log;
    printf("libcmol %s, %s\n", cmol_version(), argv[1]);

    if (cfg.prompt_cores > 1 || cfg.reply_cores > 1) {
        pool = cmol_threads_create(cfg.prompt_cores > cfg.reply_cores ? cfg.prompt_cores
                                                                      : cfg.reply_cores);
        if (!pool) { fprintf(stderr, "can't start threads\n"); return 1; }
        cfg.parallel    = cmol_threads_run;
        cfg.parallel_ud = pool;
    }
    m = cmol_load(argv[1], &cfg, &err);
    if (!m) { fprintf(stderr, "%s\n", cmol_strerror(err)); return 1; }
    s = cmol_session_acquire(m);
    if (make_prompt(m, n_prompt, prompt, sizeof prompt) < 0) {
        fprintf(stderr, "can't make a prompt of %d tokens\n", n_prompt);
        cmol_free(m);
        return 1;
    }

    printf("warm-up reply: ");
    for (i = 0; i <= runs; i++) {
        r = run(m, s, prompt, n_reply, &res, i == 0);
        if (r != CMOL_OK) break;
        if (i == 0) {
            printf("\n\n%8s %15s %15s %11s\n", "", "prompt tok/s", "reply tok/s", "disk reads");
            printf("%8s", "warm-up");
        } else {
            printf("%8d", i);
            if (i == 1 || res.prompt_s < best.prompt_s) best.prompt_s = res.prompt_s;
            if (i == 1 || res.reply_s  < best.reply_s)  best.reply_s  = res.reply_s;
        }
        printf(" %15.2f %15.2f %11ld\n", per_second(res.prompt_s),
               per_second(res.reply_s), res.disk_reads);
    }
    if (r != CMOL_OK) fprintf(stderr, "%s\n", cmol_strerror((cmol_err_t)r));
    else {
        printf("%8s %15.2f %15.2f\n", "best", per_second(best.prompt_s), per_second(best.reply_s));
        printf("\nper run: %d prompt tokens in %d passes, %d reply tokens in %d\n",
               res.n_prompt, res.n_passes, res.n_reply, res.n_reply);
    }

    cmol_session_release(s);
    cmol_free(m);
    cmol_threads_free(pool);
    return r == CMOL_OK ? 0 : 1;
}
