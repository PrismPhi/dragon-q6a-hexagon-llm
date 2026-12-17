/* Compiled without HVX: use otherwise idle scalar DSP contexts while the
 * two HVX owners retain their locks. Each head keeps the same expf and
 * left-to-right FP32 sum as the sequential path. */
#include "q6-softmax.h"
#include <math.h>
#include <stddef.h>
typedef q6_softmax_job softmax_job;
static void softmax_worker(void*arg){
    softmax_job*j=arg;
    for(unsigned h=j->first;h<j->last;h++){
        float*s=j->scores+h*j->stride,sum=0,maximum=j->maximum[h];
        for(unsigned i=0;i<j->count;i++){s[i]=expf(s[i]-maximum);sum+=s[i];}
        j->inverse[h]=1/sum;
    }
    worker_pool_synctoken_jobdone(j->sync);
}
static void exp_worker(void*arg){
    softmax_job*j=arg;unsigned h=j->first/j->count,i=j->first%j->count;
    for(;h*j->count<j->last;h++,i=0){
        unsigned end=j->count;if((h+1)*j->count>j->last)end=j->last-h*j->count;
        float*s=j->scores+h*j->stride,maximum=j->maximum[h];
        for(;i<end;i++)s[i]=expf(s[i]-maximum);
    }
    worker_pool_synctoken_jobdone(j->sync);
}
/* Each complete head retains the original expf and ordered FP32 sum.
 * The HVX owner can calculate independent heads/PV while these jobs run. */
void q6_softmax_pair_submit(worker_pool_context_t pool,float*scores,unsigned stride,unsigned count,const float*maximum,float*inverse,unsigned first,q6_softmax_pair*task){
    worker_pool_synctoken_init(&task->sync,2);
    for(unsigned i=0;i<2;i++){
        task->jobs[i]=(softmax_job){&task->sync,scores,maximum,inverse,stride,count,first+i,first+i+1};
        worker_pool_job_t job={softmax_worker,task->jobs+i};if(worker_pool_submit(pool,job))softmax_worker(task->jobs+i);
    }
}
void q6_softmax_pair_wait(q6_softmax_pair*task){worker_pool_synctoken_wait(&task->sync);}
void q6_softmax_four(worker_pool_context_t pool,float*scores,unsigned stride,unsigned count,const float*maximum,float*inverse,unsigned chunked){
    if(chunked&&count>=1024){
        /* Two HVX owners plus four scalar workers share independent expf
         * elements. Then each head's sum retains its original serial order. */
        worker_synctoken_t sync;worker_pool_synctoken_init(&sync,3);
        unsigned total=4*count,chunk=(total+95)/96*32;softmax_job jobs[3];
        for(unsigned i=0;i<3;i++)jobs[i]=(softmax_job){&sync,scores,maximum,inverse,stride,count,i*chunk,i==2?total:(i+1)*chunk};
        for(unsigned i=0;i<2;i++){worker_pool_job_t job={exp_worker,jobs+i};if(worker_pool_submit(pool,job))exp_worker(jobs+i);}
        exp_worker(jobs+2);worker_pool_synctoken_wait(&sync);
        for(unsigned h=0;h<4;h++){
            float*s=scores+h*stride,sum=0;
            #pragma clang loop vectorize(disable) unroll(disable)
            for(unsigned i=0;i<count;i++)sum+=s[i];inverse[h]=1/sum;
        }
        return;
    }
    worker_synctoken_t sync;worker_pool_synctoken_init(&sync,2);
    softmax_job jobs[2]={{&sync,scores,maximum,inverse,stride,count,0,2},{&sync,scores,maximum,inverse,stride,count,2,4}};
    worker_pool_job_t job={softmax_worker,jobs};if(worker_pool_submit(pool,job))softmax_worker(jobs);
    softmax_worker(jobs+1);worker_pool_synctoken_wait(&sync);
}

typedef struct {
    worker_synctoken_t*sync;float*scores,*inverse;const float*maximum;
    unsigned stride,batch,past,cap,base,first,sum_only;
} causal_softmax_job;
static void causal_softmax_worker(void*argument){
    causal_softmax_job*j=argument;
    /* Three cyclic partitions balance the increasing query lengths. Each
     * complete head keeps the original expf and left-to-right SF sum, with
     * a single join for the batch instead of a join for every query. */
    for(unsigned index=j->first;index<j->batch*4;index+=3){
        unsigned n=index/4,last=j->past+n+1,first=last>j->cap?last-j->cap:0,count=last-first;
        float*s=j->scores+(size_t)index*j->stride+first-j->base,sum=0;
        if(j->sum_only){
            #pragma clang loop vectorize(disable) unroll(disable)
            for(unsigned i=0;i<count;i++)sum+=s[i];
        }else{
            float maximum=j->maximum[index];
            #pragma clang loop vectorize(disable) unroll(disable)
            for(unsigned i=0;i<count;i++){s[i]=expf(s[i]-maximum);sum+=s[i];}
        }
        j->inverse[index]=1/sum;
    }
    worker_pool_synctoken_jobdone(j->sync);
}
void q6_softmax_causal_sum(worker_pool_context_t pool,float*scores,unsigned stride,unsigned batch,unsigned past,unsigned cap,unsigned base,float*inverse){
    worker_synctoken_t sync;worker_pool_synctoken_init(&sync,3);causal_softmax_job jobs[3];
    for(unsigned i=0;i<3;i++)jobs[i]=(causal_softmax_job){&sync,scores,inverse,NULL,stride,batch,past,cap,base,i,1};
    for(unsigned i=0;i<2;i++){worker_pool_job_t job={causal_softmax_worker,jobs+i};if(worker_pool_submit(pool,job))causal_softmax_worker(jobs+i);}
    causal_softmax_worker(jobs+2);worker_pool_synctoken_wait(&sync);
}
void q6_softmax_causal_batch(worker_pool_context_t pool,float*scores,unsigned stride,unsigned batch,unsigned past,unsigned cap,unsigned base,
                            const float*maximum,float*inverse){
    worker_synctoken_t sync;worker_pool_synctoken_init(&sync,3);causal_softmax_job jobs[3];
    for(unsigned i=0;i<3;i++)jobs[i]=(causal_softmax_job){&sync,scores,inverse,maximum,stride,batch,past,cap,base,i};
    for(unsigned i=0;i<2;i++){worker_pool_job_t job={causal_softmax_worker,jobs+i};if(worker_pool_submit(pool,job))causal_softmax_worker(jobs+i);}
    causal_softmax_worker(jobs+2);worker_pool_synctoken_wait(&sync);
}
