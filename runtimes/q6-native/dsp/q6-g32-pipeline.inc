/* Exact G32 path: a Scalar context issues the established HMX instructions
 * while both HVX contexts rescale the previous 32x32 query/output tile.
 * Each output still folds K32 terms in the established chronological order.
 * Only scratch after the persistent convolution prefix is used. */
static int matmul_pipeline_g32(q6_hvx*c,const void*model,const q6_tensor*t,float*y,size_t ys,unsigned batch){
    if(c->g32_scale_panel){int e=matmul_pipeline_sf_g32(c,model,t,y,ys,batch);if(e!=-100)return e;}
    if(batch<16||batch>256||t->type!=4||t->group!=32||t->cols%32||t->rows%32||!c->packed_int16||c->hmx_legacy)return -100;
    unsigned queries=(batch+31)/32,group=c->g32_pipeline==2?2:1,max_tiles=group==2?4:8;size_t all_a=(size_t)queries*t->cols*64;
    if(t->rows/32<max_tiles)max_tiles=t->rows/32;
    unsigned chunk=0;size_t acc_bytes=0;
    for(;;){
        acc_bytes=(size_t)queries*max_tiles*4096;size_t fixed=all_a+acc_bytes+256;
        if(c->scratch_bytes>fixed)chunk=((c->scratch_bytes-fixed)/(max_tiles*32+group*128))/32*32;
        if(chunk>=32)break;if(max_tiles==1)return -100;max_tiles=(max_tiles+1)/2;
    }
    if(chunk>t->cols)chunk=t->cols;
    q6_g32_pipe*p=calloc(1,sizeof(*p));if(!p)return -100;
    int error=begin(c);if(error){free(p);return error;}
    /* The producer's thread must own its own HMX lock and load its bias.
     * Keep exactly the existing HMX power request; transfer lock ownership. */
    qurt_hmx_unlock();c->hmx_locked=0;
    uint8_t*a=c->scratch,*w=a+all_a,*raw=w+(size_t)chunk*max_tiles*32;
    HVX_Vector*acc=(HVX_Vector*)(raw+(size_t)chunk*128*group);uint32_t*bias=(uint32_t*)((uint8_t*)acc+acc_bytes);
    size_t used=(uint8_t*)bias+256-c->vtcm;if(used>c->high_water)c->high_water=used;
    memset(bias,0,256);for(unsigned i=0;i<32;i++)bias[i]=0x2000;
    const unsigned groups=t->cols/32,stride=q6_block_stride(t);const size_t a_stride=(size_t)t->cols*64;
    const uint8_t*codes=q6_data(model,t);const float*scales=q6_scales(model,t);
    if(!c->hmx_a_valid){uint64_t stamp=HAP_perf_get_time_us();
        for(unsigned query=0;query<queries;query++)for(unsigned b=0;b<groups;b++)for(unsigned pair=0;pair<16;pair++){
            unsigned token=query*32+pair*2;
            HVX_Vector x=token<batch?*(const HVX_UVector*)(c->quant+(size_t)token*t->cols+b*32):Q6_V_vzero();
            HVX_Vector z=token+1<batch?*(const HVX_UVector*)(c->quant+(size_t)(token+1)*t->cols+b*32):Q6_V_vzero();
            x=Q6_V_lo_W(Q6_Wh_vunpack_Vb(x));z=Q6_V_lo_W(Q6_Wh_vunpack_Vb(z));
            *(HVX_Vector*)(a+(size_t)query*a_stride+(size_t)b*2048+pair*128)=Q6_V_lo_W(Q6_W_vshuff_VVR(z,x,-2));
        }
        c->hmx_packa_us+=HAP_perf_get_time_us()-stamp;c->hmx_a_valid=1;
    }
    p->a=a;p->w=w;p->raw=raw;p->bias=bias;p->a_stride=a_stride;p->queries=queries;p->group=group;
    worker_pool_synctoken_init(&p->sync,1);worker_pool_job_t producer={q6_g32_produce,p};
    if(worker_pool_submit(c->scalar_pool,producer)){free(p);return -101;}
    unsigned generation=0;
    for(unsigned row=0;row<t->rows&&!error;row+=max_tiles*32){
        unsigned tiles=(t->rows-row)/32;if(tiles>max_tiles)tiles=max_tiles;memset(acc,0,acc_bytes);
        for(unsigned start=0;start<t->cols&&!error;start+=chunk){
            unsigned count=t->cols-start;if(count>chunk)count=chunk;unsigned parts=count/32;uint64_t stamp=HAP_perf_get_time_us();
            pack_job pack_jobs[2];
            for(unsigned i=0;i<2;i++)pack_jobs[i]=(pack_job){c,NULL,codes,w,row/32,groups,start/32,parts,stride,tiles*parts*i/2,tiles*parts*(i+1)/2,i==1,0};
            q6_dispatch2(c,pack_worker,pack_jobs,pack_jobs+1,&pack_jobs[0].main);
            if(pack_jobs[0].error||pack_jobs[1].error){error=pack_jobs[0].error?pack_jobs[0].error:pack_jobs[1].error;break;}
            c->hmx_packw_us+=HAP_perf_get_time_us()-stamp;
            p->start=start/32;p->parts=parts;p->tiles=tiles;p->slot_bytes=group*parts*2048;
            p->produced=p->consumed=0;__atomic_store_n(&p->panel_ready,++generation,__ATOMIC_RELEASE);
            for(unsigned ticket=0;ticket<((tiles+group-1)/group)*queries&&!error;ticket++){
                stamp=HAP_perf_get_time_us();
                while(__atomic_load_n(&p->produced,__ATOMIC_ACQUIRE)<=ticket&&!__atomic_load_n(&p->error,__ATOMIC_ACQUIRE))asm volatile("nop");
                c->g32_consumer_wait_us+=HAP_perf_get_time_us()-stamp;error=__atomic_load_n(&p->error,__ATOMIC_ACQUIRE);if(error)break;
                unsigned n=(ticket/queries)*group,query=ticket%queries,actual=batch-query*32;if(actual>32)actual=32;
                uint8_t*results=raw+(ticket&1)*p->slot_bytes;stamp=HAP_perf_get_time_us();
                scale_job jobs[2];
                for(unsigned i=0;i<2;i++){
                    if(group==2){
                        unsigned last=i+1;if(n+i>=tiles)last=i;
                        jobs[i]=(scale_job){c,NULL,codes,scales,results,acc+(size_t)query*max_tiles*32+n*32,
                            groups,stride,t->reserved[4],row/32+n,start/32,parts,actual,i,last,i==1,0,query*32};
                    }else{
                        unsigned first=i*16,number=actual>first?actual-first:0;if(number>16)number=16;
                        jobs[i]=(scale_job){c,NULL,codes,scales,results+first/2*128,acc+(size_t)query*max_tiles*32+n*32+first,
                            groups,stride,t->reserved[4],row/32+n,start/32,parts,number,0,1,i==1,0,query*32+first};
                    }
                }
                q6_dispatch2(c,scale_worker,jobs,jobs+1,&jobs[0].main);
                c->hmx_scale_us+=HAP_perf_get_time_us()-stamp;
                if(jobs[0].error||jobs[1].error)error=jobs[0].error?jobs[0].error:jobs[1].error;
                __atomic_store_n(&p->consumed,ticket+1,__ATOMIC_RELEASE);
            }
            while(!error&&__atomic_load_n(&p->panel_done,__ATOMIC_ACQUIRE)!=generation){error=__atomic_load_n(&p->error,__ATOMIC_ACQUIRE);asm volatile("nop");}
            if((size_t)p->slot_bytes*2>c->g32_raw_bytes)c->g32_raw_bytes=(size_t)p->slot_bytes*2;
        }
        if(!error)for(unsigned token=0;token<batch;token++)for(unsigned n=0;n<tiles;n++)
            *(HVX_UVector*)(y+(size_t)token*ys+row+n*32)=Q6_Vsf_equals_Vqf32(acc[(size_t)(token/32)*max_tiles*32+n*32+token%32]);
    }
    __atomic_store_n(&p->stop,1,__ATOMIC_RELEASE);worker_pool_synctoken_wait(&p->sync);
    c->hmx_core_us+=p->core_us;c->hmx_tiles+=p->tiles_done;c->g32_producer_wait_us+=p->wait_us;
    free(p);if(!error)c->g32_pipeline_calls++;return error;
}
