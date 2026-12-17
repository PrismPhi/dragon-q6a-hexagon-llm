#ifndef Q6_WORKERS_H
#define Q6_WORKERS_H

typedef struct q6_worker_pool *worker_pool_context_t;
typedef struct { void (*run)(void *); void *argument; } worker_pool_job_t;
typedef struct { int remaining; } worker_synctoken_t;

int worker_pool_init(worker_pool_context_t *out, unsigned threads);
void worker_pool_deinit(worker_pool_context_t *owner);
int worker_pool_submit(worker_pool_context_t pool, worker_pool_job_t job);
void worker_pool_synctoken_init(worker_synctoken_t *token, int count);
void worker_pool_synctoken_wait(worker_synctoken_t *token);
void worker_pool_synctoken_jobdone(worker_synctoken_t *token);

#endif
