/*
 * One prompt with no operating system: no files, threads, clock or malloc.
 * See the Makefile for how to run it.
 */

#include <stdint.h>
#include <stdio.h>
#include "cmol.h"

#define UART       ((volatile uint8_t *)0x10000000)
#define POWEROFF   ((volatile uint32_t *)0x100000)
#define MODEL      ((const void *)0x88000000)
#define MODEL_SIZE (*(const volatile uint64_t *)0x87fffff8)

extern char __heap_start[], __heap_end[];

static int uart_putc(char c, FILE *f) { (void)f; *UART = (uint8_t)c; return c; }
static FILE uart = FDEV_SETUP_STREAM(uart_putc, NULL, NULL, _FDEV_SETUP_WRITE);
FILE *const stdout = &uart;

static int print_token(const char *piece, size_t len, int is_eos, void *ud) {
    (void)ud;
    if (!is_eos) printf("%.*s", (int)len, piece);
    return 0;
}

int main(void) {
    cmol_config_t     cfg    = CMOL_DEFAULT_CONFIG;
    cmol_gen_params_t params = CMOL_DEFAULT_PARAMS;
    char              prompt[256];
    cmol_err_t        err;
    size_t            room = (size_t)(__heap_end - __heap_start), need;

    cfg.max_ctx           = 256;
    cfg.max_sessions      = 1;
    params.temperature    = 0.0f; /* no clock to seed from */
    params.max_new_tokens = 20;

    need = cmol_arena_estimate_buffer(MODEL, MODEL_SIZE, &cfg);
    printf("libcmol %s: needs %u KB, have %u KB\n", cmol_version(),
           (unsigned)(need / 1024), (unsigned)(room / 1024));

    cmol_model_t *m = cmol_load_buffer(MODEL, MODEL_SIZE, __heap_start, room, &cfg, &err);
    if (!m) {
        printf("load: %s\n", cmol_strerror(err));
    } else {
        cmol_session_t *s = cmol_session_acquire(m);
        cmol_format_chatml(NULL, "What is 2+2?", prompt, sizeof prompt);
        err = cmol_generate(s, prompt, &params, print_token, NULL);
        printf("\n%s\n", cmol_strerror(err));
        cmol_free(m);
    }
    *POWEROFF = 0x5555;
    return 0;
}
