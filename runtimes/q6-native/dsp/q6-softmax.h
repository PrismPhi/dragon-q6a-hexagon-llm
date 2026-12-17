#ifndef Q6_SOFTMAX_H
#define Q6_SOFTMAX_H
#include "q6-workers.h"
typedef struct {
    worker_synctoken_t*sync;float*scores;const float*maximum;float*inverse;
    unsigned stride,count,first,last;
} q6_softmax_job;
typedef struct {worker_synctoken_t sync;q6_softmax_job jobs[2];} q6_softmax_pair;
void q6_softmax_pair_submit(worker_pool_context_t,float*,unsigned,unsigned,const float*,float*,unsigned,q6_softmax_pair*);
void q6_softmax_pair_wait(q6_softmax_pair*);
void q6_softmax_four(worker_pool_context_t,float*,unsigned,unsigned,const float*,float*,unsigned);
void q6_softmax_causal_batch(worker_pool_context_t,float*,unsigned,unsigned,unsigned,unsigned,unsigned,const float*,float*);
void q6_softmax_causal_sum(worker_pool_context_t,float*,unsigned,unsigned,unsigned,unsigned,unsigned,float*);
#endif
