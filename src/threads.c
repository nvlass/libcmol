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

#include "../include/cmol_threads.h"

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
