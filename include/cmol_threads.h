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

#ifndef CMOL_THREADS_H
#define CMOL_THREADS_H

#include "cmol.h"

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

#endif /* CMOL_THREADS_H */
