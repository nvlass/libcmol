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

#include "../include/cmol.h"
#include "cmol_internal.h"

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
