/* The same Scalar DSP division/cosf/sinf and exact q6_row operations as the
 * portable engine, sharded evenly across four Scalar workers before layer 0. */
typedef struct{
    worker_synctoken_t*sync;const void*model;const q6_tensor*embedding;const uint32_t*tokens;
    float*x,*table;const float*denominator;
    unsigned position,H,per_token,full_angles,first,last,tok_first,tok_last;
} input_angle_job;
static void input_angles(void*argument){
    input_angle_job*j=argument;
    float*restrict table=j->table;const float*restrict denominator=j->denominator;
    const unsigned per_token=j->per_token,full=j->full_angles,position=j->position;
    for(unsigned n=j->tok_first;n<j->tok_last;n++){
        q6_row(j->model,j->embedding,j->tokens[n],j->x+(size_t)n*j->H);
    }
    for(unsigned i=j->first;i<j->last;i++){
        unsigned n=i/per_token,k=i%per_token,type=k>=full;k-=type?full:0;
        float angle=(float)(position+n)/denominator[type*64+k];float*p=table+n*256+type*128;
        p[k]=cosf(angle);p[k+64]=sinf(angle);
    }
    worker_pool_synctoken_jobdone(j->sync);
}
static void prepare_inputs(void*context,const void*model,const q6_tensor*embedding,const uint32_t*tokens,float*x,float*table,const float*denominator,unsigned position,unsigned batch,unsigned H,unsigned D){
    q6_hvx*c=context;uint64_t start=HAP_perf_get_time_us();
    worker_synctoken_t sync;worker_pool_synctoken_init(&sync,4);input_angle_job jobs[4];
    unsigned full=D/4,per_token=full+D/2,total=batch*per_token;
    for(unsigned i=0;i<4;i++){
        jobs[i]=(input_angle_job){&sync,model,embedding,tokens,x,table,denominator,position,H,per_token,full,total*i/4,total*(i+1)/4,batch*i/4,batch*(i+1)/4};
        worker_pool_job_t job={input_angles,jobs+i};if(i==3||worker_pool_submit(c->scalar_pool,job))input_angles(jobs+i);
    }
    worker_pool_synctoken_wait(&sync);c->inputs_us+=HAP_perf_get_time_us()-start;
}
