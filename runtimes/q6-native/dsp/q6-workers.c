#include "q6-workers.h"

#include <qurt_futex.h>
#include <qurt_mutex.h>
#include <qurt_thread.h>
#include <stdlib.h>

extern void *memalign(size_t alignment, size_t bytes);

/* A session owns a dedicated HVX thread and a separate scalar pool. */
enum { MAX_THREADS = 4, QUEUE_SIZE = 16, STACK_BYTES = 65536 };
struct q6_worker_pool {
    qurt_mutex_t lock;
    int sequence;
    unsigned first, count, live;
    int closing;
    worker_pool_job_t jobs[QUEUE_SIZE];
    qurt_thread_t threads[MAX_THREADS];
    void *stacks[MAX_THREADS];
};

static void serve(void *argument) {
    struct q6_worker_pool *pool = argument;
    for (;;) {
        qurt_mutex_lock(&pool->lock);
        if (pool->count) {
            worker_pool_job_t job = pool->jobs[pool->first];
            pool->first = (pool->first + 1) % QUEUE_SIZE;
            --pool->count;
            qurt_mutex_unlock(&pool->lock);
            job.run(job.argument);
            continue;
        }
        int closing = pool->closing;
        int observed = pool->sequence;
        qurt_mutex_unlock(&pool->lock);
        if (closing) return;
        qurt_futex_wait(&pool->sequence, observed);
    }
}

void worker_pool_deinit(worker_pool_context_t *owner) {
    struct q6_worker_pool *pool = *owner;
    if (!pool) return;
    qurt_mutex_lock(&pool->lock);
    pool->closing = 1;
    ++pool->sequence;
    qurt_mutex_unlock(&pool->lock);
    qurt_futex_wake(&pool->sequence, MAX_THREADS);
    for (unsigned i = 0; i < pool->live; ++i) {
        int status;
        qurt_thread_join(pool->threads[i], &status);
        free(pool->stacks[i]);
    }
    qurt_mutex_destroy(&pool->lock);
    free(pool);
    *owner = NULL;
}

int worker_pool_init(worker_pool_context_t *out, unsigned threads) {
    if (!out || threads == 0 || threads > MAX_THREADS) return -1;
    *out = NULL;
    struct q6_worker_pool *pool = calloc(1, sizeof(*pool));
    if (!pool) return -1;
    qurt_mutex_init(&pool->lock);
    int priority = qurt_thread_get_priority(qurt_thread_get_id());
    while (pool->live < threads) {
        unsigned i = pool->live;
        void *stack = memalign(128, STACK_BYTES);
        if (!stack) break;
        qurt_thread_attr_t attr = {0};
        attr.stack_addr = stack;
        attr.stack_size = STACK_BYTES;
        attr.priority = priority;
        attr.timetest_id = QURT_THREAD_ATTR_TIMETEST_ID_DEFAULT;
        attr.bus_priority = QURT_THREAD_ATTR_BUS_PRIO_DEFAULT;
        attr.detach_state = QURT_THREAD_ATTR_CREATE_JOINABLE;
        if (qurt_thread_create(&pool->threads[i], &attr, serve, pool)) {
            free(stack);
            break;
        }
        pool->stacks[i] = stack;
        ++pool->live;
    }
    if (pool->live != threads) {
        worker_pool_deinit(&pool);
        return -1;
    }
    *out = pool;
    return 0;
}

int worker_pool_submit(worker_pool_context_t pool, worker_pool_job_t job) {
    if (!pool || !job.run) return -1;
    qurt_mutex_lock(&pool->lock);
    if (pool->closing || pool->count == QUEUE_SIZE) {
        qurt_mutex_unlock(&pool->lock);
        return -1;
    }
    pool->jobs[(pool->first + pool->count) % QUEUE_SIZE] = job;
    ++pool->count;
    ++pool->sequence;
    qurt_mutex_unlock(&pool->lock);
    qurt_futex_wake(&pool->sequence, 1);
    return 0;
}

void worker_pool_synctoken_init(worker_synctoken_t *token, int count) {
    __atomic_store_n(&token->remaining, count, __ATOMIC_RELAXED);
}

void worker_pool_synctoken_jobdone(worker_synctoken_t *token) {
    if (__atomic_sub_fetch(&token->remaining, 1, __ATOMIC_ACQ_REL) == 0)
        qurt_futex_wake(&token->remaining, 1);
}

void worker_pool_synctoken_wait(worker_synctoken_t *token) {
    int pending;
    while ((pending = __atomic_load_n(&token->remaining, __ATOMIC_ACQUIRE)) != 0)
        qurt_futex_wait(&token->remaining, pending);
}
