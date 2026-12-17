/* Original codes/scales are recoded losslessly inside each K512 panel.
 * Complete panel sums are rounded to F32 and accumulated in QFloat, as in
 * the established G32 path. This changes summation order, requiring model
 * quality checks; it does not change any parameter or activation policy. */
static int prepare_panel_weights(q6_hvx*c,const void*model,const q6_tensor*t){
    fullk16_cache*p=select_cache(c,model,t,4);if(p)return 0;
    clear_current(c);p=calloc(1,sizeof(*p));if(!p)return -100;
    p->implementation=4;p->model=model;p->tensor=t;p->k=t->cols;p->rows=t->rows;p->count=(t->cols+511)/512;
    p->children=calloc(p->count,sizeof(*p->children));p->views=calloc(p->count,sizeof(*p->views));
    if(!p->children||!p->views){free_cache(p);return -100;}
    unsigned saved_probe=c->fullk_probe,saved_active=c->prefill_active;
    int error=0;c->prefill_active=0;c->fullk_probe=13;
    for(unsigned j=0;j<p->count;j++){
        q6_tensor*v=p->views+j;*v=*t;v->cols=t->cols-j*512;if(v->cols>512)v->cols=512;
        v->reserved[5]=t->cols/32;v->reserved[6]=j*16;
        error=prepare_w_fast(c,model,v);
        if(error)break;
        p->children[j]=c->fullk16_cache;p->children[j]->accumulate=1;c->fullk16_cache=NULL;
    }
    c->fullk_probe=saved_probe;c->prefill_active=saved_active;
    if(error){clear_current(c);free_cache(p);return error;}
    c->fullk16_cache=p;cache_account(c);return 0;
}
static int panel_matmul(q6_hvx*c,const void*model,const q6_tensor*t,float*out,size_t ys,unsigned batch){
    if(t->type!=4||t->group!=32||t->cols%128||t->rows%32||ys!=t->rows||batch>256)return -100;
    void*saved=memalign(128,c->vtcm_bytes);if(!saved)return -100;
    copy128(saved,c->vtcm,c->vtcm_bytes);
    uint64_t stamp=HAP_perf_get_time_us();int error=prepare_panel_weights(c,model,t);c->hmx_packw_us+=HAP_perf_get_time_us()-stamp;
    fullk16_cache*p=c->fullk16_cache;
    int8_t*saved_quant=c->quant;float*saved_scales=c->scales;unsigned saved_probe=c->fullk_probe,saved_stride=c->quant_stride,saved_nosave=c->fullk_nosave;
    float*accum=out;if(!error&&saved_probe>=18){accum=memalign(128,(size_t)batch*t->rows*4);if(!accum)error=-100;}
    if(!error){
        memset(accum,0,(size_t)batch*t->rows*4);
        c->fullk_probe=13;c->quant_stride=t->cols;c->fullk_nosave=1;
        for(unsigned j=0;j<p->count;j++){
            p->children[j]->accumulate=saved_probe>=19?3:saved_probe>=18?2:1;p->children[j]->accum_batch=batch;
            c->fullk16_cache=p->children[j];c->quant=saved_quant+j*512;c->scales=saved_scales+j*16;
            error=q6_fullk16_matmul(c,model,p->views+j,accum,ys,batch);
            c->fullk16_cache=p;if(error)break;
        }
        if(!error){
            if(accum!=out){for(unsigned tile=0;tile<t->rows/32;tile++)for(unsigned row=0;row<batch;row++)*(HVX_Vector*)(out+(size_t)row*ys+tile*32)=Q6_Vsf_equals_Vqf32(*(const HVX_Vector*)(accum+((size_t)tile*batch+row)*32));}
            else for(size_t i=0;i<(size_t)batch*t->rows;i+=32)*(HVX_Vector*)(out+i)=Q6_Vsf_equals_Vqf32(*(const HVX_Vector*)(out+i));
            c->fullk_verified_a=batch*t->cols;c->fullk_verified_w=t->rows*t->cols;
        }
    }
    c->quant=saved_quant;c->scales=saved_scales;c->quant_stride=saved_stride;c->fullk_probe=saved_probe;c->fullk_nosave=saved_nosave;
    if(accum!=out)free(accum);copy128(c->vtcm,saved,c->vtcm_bytes);free(saved);cache_account(c);return error;
}
