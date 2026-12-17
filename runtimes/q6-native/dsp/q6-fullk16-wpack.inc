/* Lossless W4/F16 -> integer digits on HVX, directly from original codes and
 * scales. Never materializes a dense F32 parameter matrix. */
static HVX_VectorPair repeat_half4(HVX_Vector words) {
    HVX_Vector h=Q6_Vh_vpack_VwVw_sat(words,words);
    HVX_Vector twice=Q6_V_lo_W(Q6_W_vshuff_VVR(h,h,-2));
    return Q6_W_vshuff_VVR(twice,twice,-2);
}
static HVX_Vector scale_loss(HVX_Vector magnitude,HVX_Vector maximum_e,int adjustment) {
    HVX_Vector e=Q6_Vuw_vlsr_VuwR(magnitude,23);
    HVX_Vector m=Q6_V_vor_VV(Q6_Vuw_vlsr_VuwR(Q6_V_vand_VV(magnitude,Q6_V_vsplat_R(0x7fffff)),13),Q6_V_vsplat_R(1024));
    HVX_Vector shift=Q6_Vw_vmin_VwVw(Q6_Vw_vmax_VwVw(Q6_Vw_vadd_VwVw(Q6_Vw_vsub_VwVw(maximum_e,e),Q6_V_vsplat_R(adjustment)),Q6_V_vzero()),Q6_V_vsplat_R(31));
    HVX_Vector mask=Q6_Vw_vsub_VwVw(Q6_Vw_vasl_VwVw(Q6_V_vsplat_R(1),shift),Q6_V_vsplat_R(1));
    return Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VwVw(magnitude,Q6_V_vzero()),Q6_V_vzero(),Q6_V_vand_VV(m,mask));
}
/* Exact recoding: WI=129*h+l, and h,l,h+l all signed8 for WI14.
 * Starting r=WI-128*h is[-64,63]; correcting l shifts h+l by +/-128
 * only when r has the sign that keeps the result inside signed8. */
static HVX_VectorPair recode129(HVX_Vector wi) {
    HVX_Vector h=Q6_Vh_vasr_VhR(Q6_Vh_vadd_VhVh(wi,Q6_Vh_vsplat_R(64)),7);
    HVX_Vector l=Q6_Vh_vsub_VhVh(Q6_Vh_vsub_VhVh(wi,Q6_Vh_vasl_VhR(h,7)),h);
    HVX_VectorPred low=Q6_Q_vcmp_gt_VhVh(Q6_Vh_vsplat_R(-128),l),high=Q6_Q_vcmp_gt_VhVh(l,Q6_Vh_vsplat_R(127));
    h=Q6_Vh_vadd_VhVh(Q6_Vh_vsub_VhVh(h,Q6_V_vand_QR(low,0x00010001)),Q6_V_vand_QR(high,0x00010001));
    l=Q6_Vh_vsub_VhVh(Q6_Vh_vadd_VhVh(l,Q6_V_vand_QR(low,0x00810081)),Q6_V_vand_QR(high,0x00810081));
    return Q6_W_vcombine_VV(h,l);
}
static int metadata_w_region(const void*model,const q6_tensor*t,fullk16_cache*p,unsigned first,unsigned last,unsigned*good,unsigned*thirteen){
    unsigned kt=t->cols/32,implementation=p->implementation,ng=0,n13=0;
    for(unsigned tile=first;tile<last;++tile) {
        HVX_Vector maximum=Q6_V_vzero(),special=maximum;
        for(unsigned g=0;g<kt;++g) {
            HVX_Vector b=Q6_V_vand_VV(*(const HVX_Vector*)q6_scale_block(model,t,tile,g),Q6_V_vsplat_R(0x7fffffff));
            maximum=Q6_Vw_vmax_VwVw(maximum,b);special=Q6_V_vor_VV(special,Q6_V_vand_VV(b,Q6_V_vsplat_R(8191)));
            HVX_VectorPred nonzero=Q6_Q_not_Q(Q6_Q_vcmp_eq_VwVw(b,Q6_V_vzero()));
            HVX_VectorPred outside=Q6_Q_or_QQ(Q6_Q_vcmp_gt_VwVw(Q6_V_vsplat_R(0x33800000),b),Q6_Q_vcmp_gt_VwVw(b,Q6_V_vsplat_R(0x477fe000)));
            special=Q6_V_vor_VV(special,Q6_V_vand_QR(Q6_Q_and_QQ(nonzero,outside),-1));
            HVX_Vector drop=Q6_Vw_vmin_VwVw(Q6_Vw_vmax_VwVw(Q6_Vw_vsub_VwVw(Q6_V_vsplat_R(126),Q6_Vuw_vlsr_VuwR(b,23)),Q6_V_vsplat_R(13)),Q6_V_vsplat_R(31));
            HVX_Vector mask=Q6_Vw_vsub_VwVw(Q6_Vw_vasl_VwVw(Q6_V_vsplat_R(1),drop),Q6_V_vsplat_R(1)),mantissa=Q6_V_vor_VV(Q6_V_vand_VV(b,Q6_V_vsplat_R(0x7fffff)),Q6_V_vsplat_R(0x800000));
            special=Q6_V_vor_VV(special,Q6_V_vmux_QVV(nonzero,Q6_V_vand_VV(mantissa,mask),Q6_V_vzero()));
            special=Q6_V_vor_VV(special,Q6_V_vand_QR(Q6_Q_vcmp_eq_VwVw(Q6_Vuw_vlsr_VuwR(b,23),Q6_V_vsplat_R(255)),-1));
        }
        if(horizontal_or(special)){return -104;}
        HVX_Vector me=Q6_Vuw_vlsr_VuwR(maximum,23),bad15=Q6_V_vzero(),bad23=bad15,bad13=bad15,bad14=bad15;
        for(unsigned g=0;g<kt;++g) {
            HVX_Vector b=Q6_V_vand_VV(*(const HVX_Vector*)q6_scale_block(model,t,tile,g),Q6_V_vsplat_R(0x7fffffff));
            bad15=Q6_V_vor_VV(bad15,scale_loss(b,me,-1));bad23=Q6_V_vor_VV(bad23,scale_loss(b,me,-9));bad13=Q6_V_vor_VV(bad13,scale_loss(b,me,1));bad14=Q6_V_vor_VV(bad14,scale_loss(b,me,0));
        }
        if(horizontal_or(bad23)){return -105;}
        p->kara[tile]=implementation>=2&&!horizontal_or(bad14);
        unsigned digits=p->kara[tile]?2:horizontal_or(bad15)?3:2;uint32_t flags[32] __attribute__((aligned(128)));
        *(HVX_Vector*)flags=bad15;for(unsigned r=0;r<32;++r)ng+=flags[r]==0;
        *(HVX_Vector*)flags=bad13;for(unsigned r=0;r<32;++r)n13+=flags[r]==0;
        p->offsets[tile]=(size_t)digits*kt*1024;p->digits[tile]=digits;
        *(HVX_Vector*)(p->exponents+tile*32)=Q6_Vw_vsub_VwVw(Q6_V_vsplat_R(p->kara[tile]?137:digits==2?138:146),me);
        for(unsigned r=0;r<32;++r)p->row_map[tile*32+r]=tile*32+r;
    }
    *good=ng;*thirteen=n13;return 0;
}
static void pack_w_region(const void*model,const q6_tensor*t,fullk16_cache*p,unsigned first,unsigned last){
    unsigned kt=t->cols/32,chunks=(t->cols+255)/256,implementation=p->implementation;
    if(implementation<3)for(size_t v=(size_t)first*3*chunks;v<(size_t)last*3*chunks;++v)p->columns[v]=Q6_V_vzero();
    for(unsigned tile=first;tile<last;++tile) {
        unsigned digits=p->digits[tile];HVX_Vector total0=Q6_V_vzero(),total1=total0,total2=total0;
        if(implementation>=3)for(unsigned d=0;d<digits;++d)p->columns[((size_t)tile*3+d)*(kt+1)]=Q6_V_vzero();
        size_t plane=(size_t)kt*1024;HVX_Vector we=*(const HVX_Vector*)(p->exponents+tile*32);
        for(unsigned g=0;g<kt;++g) {
            HVX_Vector sb=*(const HVX_Vector*)q6_scale_block(model,t,tile,g),mag=Q6_V_vand_VV(sb,Q6_V_vsplat_R(0x7fffffff));
            HVX_Vector m=Q6_V_vor_VV(Q6_Vuw_vlsr_VuwR(Q6_V_vand_VV(mag,Q6_V_vsplat_R(0x7fffff)),13),Q6_V_vsplat_R(1024));
            m=Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VwVw(mag,Q6_V_vzero()),Q6_V_vzero(),m);
            HVX_Vector sign=Q6_Vw_vasr_VwR(sb,31),sm=Q6_Vw_vsub_VwVw(Q6_V_vxor_VV(m,sign),sign);
            HVX_Vector shift=Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(Q6_Vuw_vlsr_VuwR(mag,23),we),Q6_V_vsplat_R(137));
            HVX_VectorPair mm=repeat_half4(sm),ss=repeat_half4(shift);
            const uint8_t*source=q6_code_block(model,t,tile,g);
            for(unsigned part=0;part<4;++part) {
                HVX_Vector raw=*(const HVX_Vector*)(source+part*128);
                for(unsigned half=0;half<2;++half) {
                    HVX_Vector codes=Q6_Vb_vsub_VbVb(half?Q6_Vub_vlsr_VubR(raw,4):Q6_V_vand_VV(raw,Q6_Vb_vsplat_R(15)),Q6_Vb_vsplat_R(8));
                    HVX_Vector packed[3];
                    if(digits==2) {
                        HVX_VectorPair q=Q6_Wh_vunpack_Vb(codes);
                        HVX_Vector a=Q6_Vh_vasl_VhVh(Q6_Vh_vmpyi_VhVh(Q6_V_lo_W(q),Q6_V_lo_W(mm)),Q6_V_lo_W(ss));
                        HVX_Vector b=Q6_Vh_vasl_VhVh(Q6_Vh_vmpyi_VhVh(Q6_V_hi_W(q),Q6_V_hi_W(mm)),Q6_V_hi_W(ss));
                        if(p->kara[tile]) {
                            HVX_VectorPair aa=recode129(a),bb=recode129(b);
                            packed[0]=Q6_Vb_vpack_VhVh_sat(Q6_V_lo_W(bb),Q6_V_lo_W(aa));packed[1]=Q6_Vb_vpack_VhVh_sat(Q6_V_hi_W(bb),Q6_V_hi_W(aa));
                        }else {
                        packed[0]=Q6_Vb_vpack_VhVh_sat(Q6_Vh_vsub_VhVh(Q6_V_vand_VV(b,Q6_Vh_vsplat_R(255)),Q6_Vh_vsplat_R(128)),Q6_Vh_vsub_VhVh(Q6_V_vand_VV(a,Q6_Vh_vsplat_R(255)),Q6_Vh_vsplat_R(128)));
                        packed[1]=Q6_Vb_vpack_VhVh_sat(Q6_Vh_vasr_VhR(b,8),Q6_Vh_vasr_VhR(a,8));
                        }
                    }else {
                        HVX_Vector wi[4];for(unsigned k=0;k<4;++k) {
                            HVX_Vector code=Q6_Vw_vasr_VwR(Q6_Vw_vasl_VwR(codes,24-k*8),24);
                            HVX_Vector v=Q6_Vw_vmpyie_VwVuh(code,m);v=Q6_Vw_vsub_VwVw(Q6_V_vxor_VV(v,sign),sign);wi[k]=Q6_Vw_vasl_VwVw(v,shift);
                        }
                        for(unsigned d=0;d<3;++d) {
                            HVX_Vector v[4];for(unsigned k=0;k<4;++k){v[k]=Q6_Vw_vasr_VwR(wi[k],d*8);if(d<2)v[k]=Q6_Vw_vsub_VwVw(Q6_V_vand_VV(v[k],Q6_V_vsplat_R(255)),Q6_V_vsplat_R(128));}
                            HVX_Vector b=Q6_Vb_vpack_VhVh_sat(Q6_Vh_vpack_VwVw_sat(v[3],v[2]),Q6_Vh_vpack_VwVw_sat(v[1],v[0]));packed[d]=Q6_Vb_vshuff_Vb(Q6_Vb_vshuff_Vb(b));
                        }
                    }
                    for(unsigned d=0;d<digits;++d) {
                        *(HVX_Vector*)(p->codes+p->offsets[tile]+d*plane+(size_t)g*1024+(half*4+part)*128)=packed[d];
                        HVX_Vector increment=Q6_Vw_vrmpy_VbVb(packed[d],Q6_Vb_vsplat_R(1));
                        if(implementation>=3){if(d==0)total0=Q6_Vw_vadd_VwVw(total0,increment);else if(d==1)total1=Q6_Vw_vadd_VwVw(total1,increment);else total2=Q6_Vw_vadd_VwVw(total2,increment);}
                        else {size_t index=((size_t)tile*3+d)*chunks+g/8;p->columns[index]=Q6_Vw_vadd_VwVw(p->columns[index],increment);}
                    }
                }
            }
            if(implementation>=3){p->columns[((size_t)tile*3)*(kt+1)+g+1]=total0;p->columns[((size_t)tile*3+1)*(kt+1)+g+1]=total1;if(digits==3)p->columns[((size_t)tile*3+2)*(kt+1)+g+1]=total2;}
        }
    }
}
typedef struct {
    q6_hvx*c;const void*model;const q6_tensor*t;fullk16_cache*p;
    worker_synctoken_t*sync;unsigned first,last,phase,main,good,thirteen;int error;
} prepare_w_job;
static void prepare_w_worker(void*argument){
    prepare_w_job*j=argument;q6_hvx*c=j->c;
    if(!j->main&&!c->worker_locked){j->error=qurt_hvx_lock(QURT_HVX_MODE_128B);if(j->error){worker_pool_synctoken_jobdone(j->sync);return;}c->worker_locked=1;}
    if(!j->phase)j->error=metadata_w_region(j->model,j->t,j->p,j->first,j->last,&j->good,&j->thirteen);
    else pack_w_region(j->model,j->t,j->p,j->first,j->last);
    if(!j->main&&!c->retain_hvx){qurt_hvx_unlock();c->worker_locked=0;}
    worker_pool_synctoken_jobdone(j->sync);
}
static int prepare_w_parallel(q6_hvx*c,const void*model,const q6_tensor*t,fullk16_cache*p,unsigned phase,unsigned*good,unsigned*thirteen){
    worker_synctoken_t sync;worker_pool_synctoken_init(&sync,2);prepare_w_job jobs[2]={0};
    for(unsigned i=0;i<2;i++){prepare_w_job*j=jobs+i;j->c=c;j->model=model;j->t=t;j->p=p;j->sync=&sync;j->first=p->tiles*i/2;j->last=p->tiles*(i+1)/2;j->phase=phase;j->main=i==1;}
    worker_pool_job_t task={prepare_w_worker,jobs};if(worker_pool_submit(c->pool,task)){jobs[0].main=1;prepare_w_worker(jobs);}
    prepare_w_worker(jobs+1);worker_pool_synctoken_wait(&sync);
    if(jobs[0].error||jobs[1].error)return jobs[0].error<0?jobs[0].error:jobs[1].error<0?jobs[1].error:-100;
    if(good)*good=jobs[0].good+jobs[1].good;if(thirteen)*thirteen=jobs[0].thirteen+jobs[1].thirteen;return 0;
}
static int prepare_w_fast(q6_hvx*c,const void*model,const q6_tensor*t) {
    unsigned implementation=c->fullk_probe>=13?3:c->fullk_probe>=11?2:1;
    fullk16_cache*p=select_cache(c,model,t,implementation);if(p)return 0;
    clear_current(c);p=calloc(1,sizeof(*p));if(!p)return -100;c->fullk16_cache=p;
    p->implementation=implementation;p->model=model;p->tensor=t;p->k=t->cols;p->rows=p->padded=t->rows;p->tiles=t->rows/32;
    p->exponents=memalign(128,t->rows*4);p->row_map=malloc(t->rows*4);p->offsets=malloc(p->tiles*sizeof(size_t));p->digits=malloc(p->tiles);p->kara=calloc(p->tiles,1);
    if(!p->exponents||!p->row_map||!p->offsets||!p->digits||!p->kara){clear_current(c);return -100;}
    unsigned kt=t->cols/32,chunks=(t->cols+255)/256,ng=0,n13=0;size_t bytes=0;
    int error=c->fullk_probe>=28?prepare_w_parallel(c,model,t,p,0,&ng,&n13):metadata_w_region(model,t,p,0,p->tiles,&ng,&n13);
    if(error){clear_current(c);return error;}
    /* Metadata jobs publish independent sizes. Resolve offsets only after
     * both jobs finish, before either packing job starts writing codes. */
    for(unsigned tile=0;tile<p->tiles;tile++){size_t count=p->offsets[tile];p->offsets[tile]=bytes;bytes+=count;}
    p->bytes=bytes;p->codes=memalign(65536,bytes);p->columns=memalign(128,(size_t)p->tiles*3*(implementation>=3?kt+1:chunks)*128);
    if(!p->codes||!p->columns){clear_current(c);return -100;}
    if(c->fullk_probe>=28)error=prepare_w_parallel(c,model,t,p,1,NULL,NULL);
    else pack_w_region(model,t,p,0,p->tiles);
    if(error){clear_current(c);return error;}
    c->fullk_w16_rows=ng;c->fullk_w13_rows=n13;cache_account(c);c->fullk_packs++;c->fullk_verified_w=t->rows*t->cols;return 0;
}
