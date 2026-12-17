#include "q6-binary32-finite.h"
#include "q6-engine.h"
#include <stdlib.h>
#ifndef __hexagon__
#include <malloc.h>
#endif
#include <string.h>
#include <stdio.h>
#include <math.h>

void *q6_alloc(size_t bytes){void*p=memalign(128,(bytes+127)&~(size_t)127);if(p)memset(p,0,bytes);return p;}
float q6_half_round(float x){
    uint32_t u;memcpy(&u,&x,4);unsigned sign=u&0x80000000u,a=u&0x7fffffffu;
    if(a>=0x7f800000u)return x;
    if(a>=0x477ff000u)a=0x7f800000u;
    else if(a<0x38800000u){
        unsigned exp=a>>23;if(exp<102)a=0;
        else {unsigned shift=126-exp,m=(a&0x7fffff)|0x800000,q=m>>shift,rem=m&((1u<<shift)-1),half=1u<<(shift-1);if(rem>half||(rem==half&&(q&1)))q++;float f=ldexpf((float)q,-24);memcpy(&a,&f,4);}
    }else a=(a+4095+((a>>13)&1))&0xffffe000u;
    u=sign|a;memcpy(&x,&u,4);return x;
}
void q6_quantize(const float*x,int8_t*q,float*sc,unsigned n){
    for(unsigned b=0;b<n;b+=32){float m=0;for(unsigned j=0;j<32;j++)if(fabsf(x[b+j])>m)m=fabsf(x[b+j]);float d=m/127.0f;sc[b/32]=d;float inv=d?1.0f/d:0;for(unsigned j=0;j<32;j++){int v=(int)roundf(x[b+j]*inv);if(v>127)v=127;if(v< -127)v=-127;q[b+j]=(int8_t)v;}}
}
void q6_quantize_ggml(const float*x,int8_t*q,float*sc,unsigned n,unsigned weight_group){
    if(weight_group!=16){
        for(unsigned b=0;b<n;b+=32){float m=0;for(unsigned j=0;j<32;j++)if(fabsf(x[b+j])>m)m=fabsf(x[b+j]);float d=m/127.0f,inv=m?127.0f/m:0;sc[b/32]=q6_half_round(d);
            for(unsigned j=0;j<32;j++){volatile float product=x[b+j]*inv;float biased=product+12582912.0f;int v;memcpy(&v,&biased,4);v-=0x4b400000;if(v>127)v=127;if(v< -127)v=-127;q[b+j]=v;}
        }return;
    }
    for(unsigned b=0;b<n;b+=256){unsigned block=n-b<256?n-b:256;float amax=0,maximum=0;for(unsigned j=0;j<block;j++)if(fabsf(x[b+j])>amax){amax=fabsf(x[b+j]);maximum=x[b+j];}
        float inv=amax?-127.0f/maximum:0,d=inv?1.0f/inv:0;
        for(unsigned j=0;j<block/32;j++)sc[b/32+j]=d;
        for(unsigned j=0;j<block;j++){float rounded=x[b+j]*inv+12582912.0f;int v;memcpy(&v,&rounded,4);v-=0x4b400000;if(v>127)v=127;if(v< -127)v=-127;q[b+j]=v;}
    }
}
int q6_matmul_reference(void*ctx,const void*m,const q6_tensor*t,const float*x,size_t xs,float*y,size_t ys,unsigned batch){
    int quant=(int)(uintptr_t)ctx&1;unsigned K=t->cols;
    int8_t *aq=quant?q6_alloc((size_t)batch*K):NULL;float *as=quant?q6_alloc((size_t)batch*K/32*4):NULL;
    if(quant&&(!aq||!as)){free(aq);free(as);return -1;}
    if(quant)for(unsigned n=0;n<batch;n++){if((uintptr_t)ctx&4)q6_quantize_ggml(x+n*xs,aq+n*K,as+n*(K/32),K,t->group);else q6_quantize(x+n*xs,aq+n*K,as+n*(K/32),K);}
    #pragma omp parallel for
    for(unsigned r=0;r<t->rows;r++)for(unsigned n=0;n<batch;n++){
        double total=0;
        if(t->type==0||!quant){for(unsigned k=0;k<K;k++)total+=(double)q6_weight(m,t,r,k)*x[n*xs+k];}
        else for(unsigned k=0;k<K;k+=t->group){int sum=0;for(unsigned j=0;j<t->group;j++)sum+=q6_code(m,t,r,k+j)*(int)aq[n*K+k+j];total+=(double)sum*(q6_scale(m,t,r,k/t->group)*as[n*(K/32)+k/32]);}
        y[n*ys+r]=(float)total;
    }free(aq);free(as);return 0;
}
static void rms_ref(void*c,float*y,const float*x,const float*w,unsigned n,float eps){(void)c;double sum=0;for(unsigned i=0;i<n;i++)sum+=(double)x[i]*x[i];float factor=1/sqrtf((float)(sum/n)+eps);for(unsigned i=0;i<n;i++)y[i]=(x[i]*factor)*w[i];}
static void binary_ref(void*c,float*y,const float*a,const float*b,unsigned n,unsigned op){(void)c;for(unsigned i=0;i<n;i++)y[i]=op==0?a[i]+b[i]:op==1?a[i]*b[i]:(a[i]/(1+expf(-a[i])))*b[i];}
static void conv_ref(void*c,float*y,float*s,const float*w,const float*x,unsigned H,unsigned L){(void)c;for(unsigned j=0;j<H;j++){float bx=x[j]*x[2*H+j];float sum=0;for(unsigned k=0;k<L-1;k++)sum+=s[k*H+j]*w[k*H+j];sum+=bx*w[(L-1)*H+j];y[j]=sum*x[H+j];}memmove(s,s+H,(L-2)*H*4);for(unsigned j=0;j<H;j++)s[(L-2)*H+j]=x[j]*x[2*H+j];}
static void attention_ref(void*c,float*out,const float*q,const float*k,const float*v,unsigned D,unsigned first,unsigned count,unsigned cap){
    (void)c;float*score=q6_alloc(count*4);float maximum=-INFINITY,scale=1/sqrtf((float)D);
    for(unsigned i=0;i<count;i++){double dot=0;unsigned p=(first+i)%cap;for(unsigned j=0;j<D;j++)dot+=(double)q[j]*k[p*D+j];score[i]=(float)dot*scale;if(score[i]>maximum)maximum=score[i];}
    double sum=0;for(unsigned i=0;i<count;i++){score[i]=expf(score[i]-maximum);sum+=score[i];}
    for(unsigned j=0;j<D;j++){double val=0;for(unsigned i=0;i<count;i++)val+=(double)(score[i]/(float)sum)*v[((first+i)%cap)*D+j];out[j]=(float)val;}free(score);
}
static unsigned argmax_ref(void*c,const float*x,unsigned n){(void)c;unsigned b=0;for(unsigned i=1;i<n;i++)if(x[i]>x[b])b=i;return b;}
static void rope_ref(void*ctx,float*x,const float*cs,const float*sn,unsigned angles,unsigned D){(void)ctx;for(unsigned j=0;j<angles;j++){float a=x[j],b=x[j+D/2];x[j]=a*cs[j]-b*sn[j];x[j+D/2]=a*sn[j]+b*cs[j];}}
static void kv_store_ref(void*ctx,float*y,const float*x,unsigned n){if((uintptr_t)ctx&2){for(unsigned i=0;i<n;i++)y[i]=q6_half_round(x[i]);}else memcpy(y,x,n*4);}
static int attention_heads_ref(void*ctx,float*out,const float*q,const float*k,const float*v,const float*gates,unsigned D,unsigned heads,unsigned kv_heads,unsigned first,unsigned count,unsigned cap){
    for(unsigned head=0;head<heads;head++){unsigned kv=head/(heads/kv_heads);float*y=out+head*D;attention_ref(ctx,y,q+head*D,k+(size_t)kv*cap*D,v+(size_t)kv*cap*D,D,first,count,cap);float gate=1/(1+expf(-gates[head]));for(unsigned j=0;j<D;j++)y[j]*=gate;}
    return 0;
}
q6_backend q6_reference_backend(int q){q6_backend b={(void*)(uintptr_t)q,q6_matmul_reference,rms_ref,binary_ref,conv_ref,attention_ref,argmax_ref,rope_ref,kv_store_ref,attention_heads_ref};return b;}
static const float *floats(const q6_engine*e,const q6_tensor*t){return (const float*)q6_data(e->model,t);}
static const q6_tensor *find_layer(const void*m,unsigned l,const char*s){char name[64];snprintf(name,sizeof(name),"blk.%u.%s.weight",l,s);return q6_find(m,name);}
static int shape(const q6_tensor*t,unsigned r,unsigned c){return t&&t->rows==r&&t->cols==c;}
static int norm_shape(const q6_tensor*t,unsigned n){return shape(t,1,n)&&t->type==0;}
int q6_engine_init(q6_engine*e,const void*m,size_t bytes,unsigned context,unsigned batch,q6_backend backend,void*arena,size_t arena_size){
    memset(e,0,sizeof(*e));if(q6_validate(m,bytes)||!context||context>32768||!batch||batch>Q6_MAX_BATCH)return -1;
    e->config=m;e->model=m;e->backend=backend;e->context=context;e->batch_max=batch;
    const q6_header*h=m;unsigned H=h->hidden,F=h->ffn,K=h->kv_heads*h->head_dim;
    e->embedding=q6_find(m,"token_embd.weight");e->head=q6_find(m,"output.weight");if(!e->head)e->head=e->embedding;
    e->final_norm=q6_find(m,"output_norm.weight");
    if(!shape(e->embedding,h->vocab,H)||!shape(e->head,h->vocab,H)||!norm_shape(e->final_norm,H))return -2;
    unsigned conv_count=0;for(unsigned l=0;l<h->layers;l++)if(h->layer_types[l]==0)conv_count++;
    size_t conv_bytes=(size_t)conv_count*(h->conv_len-1)*H*4;
    if(arena){if(conv_bytes>arena_size)return -3;e->conv_arena=arena;memset(arena,0,conv_bytes);}else{e->conv_arena=q6_alloc(conv_bytes);e->owns_conv=1;}
    if(!e->conv_arena)return -4;e->conv_arena_used=conv_bytes;
    size_t elements=(size_t)batch*(8*H+2*F+h->heads)+h->vocab+(size_t)h->layers*H;
    e->work=q6_alloc(elements*4);e->rope_table=q6_alloc(batch*256*4);
    e->sample_cand=q6_alloc((size_t)h->vocab*sizeof(q6_sample_cand));
    if(!e->work||!e->rope_table||!e->sample_cand)goto fail;
    q6_engine_set_sampler(e,0.0f,0u,1.0f,0.0f,42ull);
    for(unsigned type=0;type<2;type++)for(unsigned j=0;j<64;j++)e->rope_denominator[type][j]=powf(type?10000.0f:1000000.0f,(float)(2*j)/h->head_dim);
    float*p=e->work;e->x=p;p+=batch*H;e->norm=p;p+=batch*H;e->out=p;p+=batch*H;e->tmp=p;p+=batch*3*H;e->att=p;p+=batch*H;
    /* One H*batch reserve allows future fused projections without changing ABI. */
    p+=batch*H;e->gate=p;p+=batch*F;e->up=p;p+=batch*F;e->gates=p;p+=batch*h->heads;e->logits=p;p+=h->vocab;e->layer_outputs=p;
    unsigned conv_index=0;
    for(unsigned l=0;l<h->layers;l++){
        q6_layer*a=e->layer+l;
        #define GET(FIELD,NAME) a->FIELD=find_layer(m,l,NAME)
        GET(norm,"attn_norm");GET(post,"post_attention_norm");GET(ffnorm,"ffn_norm");GET(ffpost,"post_ffw_norm");GET(gate,"ffn_gate");GET(up,"ffn_up");GET(down,"ffn_down");
        if(!norm_shape(a->norm,H)||!norm_shape(a->post,H)||!norm_shape(a->ffnorm,H)||!norm_shape(a->ffpost,H)||!shape(a->gate,F,H)||!shape(a->up,F,H)||!shape(a->down,H,F))goto fail;
        if(h->layer_types[l]==0){
            GET(in,"shortconv.in_proj");GET(out,"shortconv.out_proj");GET(conv,"shortconv.conv");
            if(!shape(a->in,3*H,H)||!shape(a->out,H,H)||!shape(a->conv,h->conv_len,H)||a->conv->type!=0)goto fail;
            a->state=(float*)e->conv_arena+(size_t)conv_index++*(h->conv_len-1)*H;
        }else{
            GET(q,"attn_q");GET(k,"attn_k");GET(v,"attn_v");GET(out,"attn_output");GET(qnorm,"attn_q_norm");GET(knorm,"attn_k_norm");GET(attgate,"attn_gate");
            if(!shape(a->q,H,H)||!shape(a->k,K,H)||!shape(a->v,K,H)||!shape(a->out,H,H)||!norm_shape(a->qnorm,h->head_dim)||!norm_shape(a->knorm,h->head_dim)||!shape(a->attgate,h->heads,H))goto fail;
            a->capacity=h->layer_types[l]==2?h->window:context;a->keys=q6_alloc((size_t)a->capacity*K*4);a->values=q6_alloc((size_t)a->capacity*K*4);if(!a->keys||!a->values)goto fail;
        }
        #undef GET
    }return 0;
fail:q6_engine_free(e);return -5;
}
/* The hidden sequence and angle table belong to the DSP. Transport only
 * supplies IDs and advances one bounded chunk at a time. */
typedef struct {
    uint32_t *tokens;
    float *hidden,*angles;
    unsigned base,total,logits,phase,layer,offset;
} q6_prefill_plan;
static void discard_plan(q6_engine*e){
    q6_prefill_plan*p=e->prefill_plan;if(!p)return;
    free(p->tokens);free(p->hidden);free(p->angles);free(p);e->prefill_plan=NULL;
    if(e->backend.begin_region)e->backend.begin_region(e->backend.context,(unsigned)-1);
}
void q6_engine_free(q6_engine*e){discard_plan(e);for(unsigned l=0;l<Q6_MAX_LAYERS;l++){free(e->layer[l].keys);free(e->layer[l].values);e->layer[l].keys=e->layer[l].values=NULL;}free(e->sample_cand);e->sample_cand=NULL;free(e->work);free(e->rope_table);e->rope_table=NULL;e->work=NULL;if(e->owns_conv)free(e->conv_arena);e->conv_arena=NULL;}
void q6_engine_reset(q6_engine*e){discard_plan(e);e->position=0;e->steps=0;e->sampler.rng_state=e->sampler.seed^0x4c464d3353454544ull;memset(e->conv_arena,0,e->conv_arena_used);}
static inline uint64_t q6_rng_next(uint64_t *state){
    uint64_t z=(*state+=0x9e3779b97f4a7c15ull);
    z=(z^(z>>30))*0xbf58476d1ce4e5b9ull;
    z=(z^(z>>27))*0x94d049bb133111ebull;
    return z^(z>>31);
}
int q6_engine_set_sampler(q6_engine*e,float temperature,uint32_t top_k,float top_p,float min_p,uint64_t seed){
    if(!e||!q6_binary32_isfinite(temperature)||temperature<0.0f||!q6_binary32_isfinite(top_p)||top_p<=0.0f||top_p>1.0f||!q6_binary32_isfinite(min_p)||min_p<0.0f||min_p>=1.0f)return -1;
    e->sampler.temperature=temperature;
    e->sampler.top_k=top_k;
    e->sampler.top_p=top_p;
    e->sampler.min_p=min_p;
    e->sampler.seed=seed;
    e->sampler.rng_state=seed^0x4c464d3353454544ull;
    return 0;
}
static inline int q6_cand_worse(q6_sample_cand a,q6_sample_cand b){
    return a.val<b.val||(a.val==b.val&&a.id>b.id);
}
static void q6_cand_sift_down(q6_sample_cand *c,unsigned start,unsigned n){
    unsigned root=start;
    for(;;){
        unsigned child=2u*root+1u;
        if(child>=n)break;
        unsigned swap_idx=root;
        if(q6_cand_worse(c[child],c[swap_idx]))swap_idx=child;
        if(child+1u<n&&q6_cand_worse(c[child+1u],c[swap_idx]))swap_idx=child+1u;
        if(swap_idx==root)break;
        q6_sample_cand tmp=c[root];c[root]=c[swap_idx];c[swap_idx]=tmp;
        root=swap_idx;
    }
}
static void q6_cand_sort_desc(q6_sample_cand *c,unsigned n){
    if(n<=32u){
        for(unsigned i=1u;i<n;++i){
            q6_sample_cand key=c[i];
            unsigned j=i;
            while(j>0u&&q6_cand_worse(c[j-1u],key)){c[j]=c[j-1u];--j;}
            c[j]=key;
        }
        return;
    }
    for(unsigned i=n/2u;i-- >0u;)q6_cand_sift_down(c,i,n);
    for(unsigned end=n-1u;end>0u;--end){
        q6_sample_cand tmp=c[0];c[0]=c[end];c[end]=tmp;
        q6_cand_sift_down(c,0u,end);
    }
}
static int q6_sample_logits(q6_engine*e,unsigned*next){
    const q6_header*h=e->config;void*ctx=e->backend.context;
    unsigned max_id=e->backend.argmax(ctx,e->logits,h->vocab);
    float max_logit=e->logits[max_id];
    if(!q6_binary32_isfinite(max_logit))return -3;
    if(e->sampler.temperature<=0.0f||e->sampler.top_k==1u||!e->sample_cand){
        *next=max_id;
        return 0;
    }
    float temp=e->sampler.temperature,inv_temp=1.0f/temp;
    float floor_delta=-87.0f*temp;
    if(e->sampler.min_p>0.0f){
        float mp_delta=temp*logf(e->sampler.min_p)-1e-4f;
        if(mp_delta>floor_delta)floor_delta=mp_delta;
    }
    float logit_floor=max_logit+floor_delta;
    q6_sample_cand *cand=e->sample_cand;
    const float *logits=e->logits;
    unsigned m=0,vocab=h->vocab;
    for(unsigned i=0;i<vocab;++i){
        float v=logits[i];
        if(v>=logit_floor&&q6_binary32_isfinite(v)){
            cand[m].val=v;
            cand[m].id=i;
            ++m;
        }
    }
    if(m<=1u){
        (void)q6_rng_next(&e->sampler.rng_state);
        *next=(m==1u)?cand[0].id:max_id;
        return 0;
    }
    q6_cand_sort_desc(cand,m);
    if(e->sampler.top_k>0u&&m>e->sampler.top_k)m=e->sampler.top_k;
    for(unsigned j=0;j<m;++j){
        float p=(j==0u)?1.0f:expf((cand[j].val-max_logit)*inv_temp);
        if(j>0u&&e->sampler.min_p>0.0f&&p<e->sampler.min_p){m=j;break;}
        cand[j].val=p;
    }
    double total=0.0;
    for(unsigned j=0;j<m;++j)total+=(double)cand[j].val;
    if(e->sampler.top_p<1.0f&&m>1u){
        double cutoff=total*(double)e->sampler.top_p,cum=0.0;
        for(unsigned j=0;j<m;++j){
            cum+=(double)cand[j].val;
            if(cum>=cutoff){m=j+1u;total=cum;break;}
        }
    }
    double u=(double)(q6_rng_next(&e->sampler.rng_state)>>11)*(1.0/9007199254740992.0);
    double target=u*total,acc=0.0;
    unsigned chosen=cand[0].id;
    for(unsigned j=0;j<m;++j){
        acc+=(double)cand[j].val;
        if(target<acc||j+1u==m){chosen=cand[j].id;break;}
    }
    *next=chosen;
    return 0;
}
static void rope(q6_engine*e,float*x,unsigned token,unsigned type){
    unsigned index=type==Q6_SLIDING;const float*cs=e->rope_table+token*256+index*128;
    e->backend.rope(e->backend.context,x,cs,cs+64,index?e->config->head_dim/2:e->config->head_dim/4,e->config->head_dim);
}
static int forward_layer(q6_engine*e,unsigned l,unsigned batch){
    const q6_header*h=e->config;unsigned H=h->hidden,F=h->ffn,D=h->head_dim,K=h->kv_heads*D;void*ctx=e->backend.context;
    #define MM(T,X,XS,Y,YS) do{int rc=e->backend.matmul(ctx,e->model,(T),(X),(XS),(Y),(YS),batch);if(rc)return rc;}while(0)
    #define NORM(Y,X,T,N) e->backend.rms(ctx,(Y),(X),floats(e,T),(N),h->norm_eps)
        q6_layer*a=e->layer+l;
        if(batch>1&&e->backend.rms_batch)e->backend.rms_batch(ctx,e->norm,e->x,floats(e,a->norm),H,h->norm_eps,batch);
        else for(unsigned n=0;n<batch;n++)NORM(e->norm+n*H,e->x+n*H,a->norm,H);
        if(h->layer_types[l]==0){
            MM(a->in,e->norm,H,e->tmp,3*H);
            if(batch>1&&e->backend.conv_batch)e->backend.conv_batch(ctx,e->att,a->state,floats(e,a->conv),e->tmp,H,h->conv_len,batch,e->norm);
            else for(unsigned n=0;n<batch;n++)e->backend.conv(ctx,e->att+n*H,a->state,floats(e,a->conv),e->tmp+n*3*H,H,h->conv_len);
        }else{
            MM(a->q,e->norm,H,e->tmp,3*H);MM(a->k,e->norm,H,e->tmp+H,3*H);MM(a->v,e->norm,H,e->tmp+H+K,3*H);MM(a->attgate,e->norm,H,e->gates,h->heads);
            unsigned prepared=0;
            if(batch>1&&e->backend.attention_batch){
                if(e->backend.prepare_qk_batch){
                    e->backend.prepare_qk_batch(ctx,e->tmp,floats(e,a->qnorm),floats(e,a->knorm),e->rope_table,batch,h->layer_types[l],H,D,h->heads,h->kv_heads,h->norm_eps);
                }else for(unsigned n=0;n<batch;n++){
                    float*q=e->tmp+n*3*H,*k=q+H;
                    for(unsigned head=0;head<h->heads;head++){NORM(q+head*D,q+head*D,a->qnorm,D);rope(e,q+head*D,n,h->layer_types[l]);}
                    for(unsigned head=0;head<h->kv_heads;head++){NORM(k+head*D,k+head*D,a->knorm,D);rope(e,k+head*D,n,h->layer_types[l]);}
                }
                int rc=e->backend.attention_batch(ctx,e->att,H,e->tmp,3*H,a->keys,a->values,e->gates,h->heads,H,D,h->heads,h->kv_heads,e->position,batch,a->capacity);
                if(rc!=-100){if(rc)return rc;prepared=2;}else prepared=1;
            }
            if(prepared!=2)for(unsigned n=0;n<batch;n++){
                unsigned pos=e->position+n,slot=pos%a->capacity;float*q=e->tmp+n*3*H,*k=q+H,*v=k+K;
                if(!prepared)for(unsigned head=0;head<h->heads;head++){NORM(q+head*D,q+head*D,a->qnorm,D);rope(e,q+head*D,n,h->layer_types[l]);}
                for(unsigned head=0;head<h->kv_heads;head++){if(!prepared){NORM(k+head*D,k+head*D,a->knorm,D);rope(e,k+head*D,n,h->layer_types[l]);}e->backend.kv_store(ctx,a->keys+((size_t)head*a->capacity+slot)*D,k+head*D,D);e->backend.kv_store(ctx,a->values+((size_t)head*a->capacity+slot)*D,v+head*D,D);}
                unsigned count=pos+1<a->capacity?pos+1:a->capacity,first=pos+1-count;
                {int rc=e->backend.attention_heads(ctx,e->att+n*H,q,a->keys,a->values,e->gates+n*h->heads,D,h->heads,h->kv_heads,first,count,a->capacity);if(rc)return rc;}
            }
        }
        MM(a->out,e->att,H,e->out,H);
        if(batch>1&&e->backend.rms_add_batch){
            e->backend.rms_add_batch(ctx,e->norm,e->x,e->out,floats(e,a->post),floats(e,a->ffnorm),H,h->norm_eps,batch);
        }else if(batch>1&&e->backend.rms_batch){
            e->backend.rms_batch(ctx,e->out,e->out,floats(e,a->post),H,h->norm_eps,batch);
            e->backend.binary(ctx,e->x,e->x,e->out,batch*H,0);
            e->backend.rms_batch(ctx,e->norm,e->x,floats(e,a->ffnorm),H,h->norm_eps,batch);
        }else for(unsigned n=0;n<batch;n++){NORM(e->out+n*H,e->out+n*H,a->post,H);e->backend.binary(ctx,e->x+n*H,e->x+n*H,e->out+n*H,H,0);NORM(e->norm+n*H,e->x+n*H,a->ffnorm,H);}
        MM(a->gate,e->norm,H,e->gate,F);MM(a->up,e->norm,H,e->up,F);
        /* Gate/up are contiguous across the batch; pointwise SiLU has no
         * recurrent state, so one callback covers every independent token. */
        e->backend.binary(ctx,e->gate,e->gate,e->up,batch*F,2);
        MM(a->down,e->gate,F,e->out,H);
        if(batch>1&&e->backend.rms_add_batch){
            e->backend.rms_add_batch(ctx,NULL,e->x,e->out,floats(e,a->ffpost),NULL,H,h->norm_eps,batch);
        }else if(batch>1&&e->backend.rms_batch){
            e->backend.rms_batch(ctx,e->out,e->out,floats(e,a->ffpost),H,h->norm_eps,batch);
            e->backend.binary(ctx,e->x,e->x,e->out,batch*H,0);
        }else for(unsigned n=0;n<batch;n++){NORM(e->out+n*H,e->out+n*H,a->ffpost,H);e->backend.binary(ctx,e->x+n*H,e->x+n*H,e->out+n*H,H,0);}
        memcpy(e->layer_outputs+l*H,e->x+(batch-1)*H,H*4);
    #undef MM
    #undef NORM
    return 0;
}
static void embed_chunk(q6_engine*e,const uint32_t*tokens,unsigned batch){
    unsigned H=e->config->hidden,D=e->config->head_dim;
    if(e->backend.prepare_inputs){e->backend.prepare_inputs(e->backend.context,e->model,e->embedding,tokens,e->x,e->rope_table,e->rope_denominator[0],e->position,batch,H,D);return;}
    for(unsigned n=0;n<batch;n++)q6_row(e->model,e->embedding,tokens[n],e->x+n*H);
    for(unsigned n=0;n<batch;n++)for(unsigned type=0;type<2;type++)for(unsigned j=0;j<(type?D/2:D/4);j++){
        float angle=(float)(e->position+n)/e->rope_denominator[type][j];float*p=e->rope_table+n*256+type*128;p[j]=cosf(angle);p[j+64]=sinf(angle);
    }
}
static int finish_chunk(q6_engine*e,const float*last,unsigned logits,unsigned*next){
    const q6_header*h=e->config;void*ctx=e->backend.context;
    e->backend.rms(ctx,e->norm,last,floats(e,e->final_norm),h->hidden,h->norm_eps);
    if(logits){int rc=e->backend.matmul(ctx,e->model,e->head,e->norm,h->hidden,e->logits,h->vocab,1);if(rc)return rc;return q6_sample_logits(e,next);}
    else *next=0;return 0;
}
int q6_forward(q6_engine*e,const uint32_t*tokens,unsigned batch,unsigned logits,unsigned*next){
    if(e->prefill_plan||!batch||batch>e->batch_max||batch>e->context-e->position||logits>1)return -1;
    for(unsigned n=0;n<batch;n++)if(tokens[n]>=e->config->vocab)return -2;
    embed_chunk(e,tokens,batch);
    for(unsigned l=0;l<e->config->layers;l++){int rc=forward_layer(e,l,batch);if(rc)return rc;}
    int rc=finish_chunk(e,e->x+(size_t)(batch-1)*e->config->hidden,logits,next);if(rc)return rc;
    e->position+=batch;e->steps+=batch;return 0;
}
int q6_prefill_start(q6_engine*e,const uint32_t*tokens,unsigned count,unsigned logits){
    if(e->prefill_plan||!count||count>e->context-e->position||logits>1)return -1;
    for(unsigned i=0;i<count;i++)if(tokens[i]>=e->config->vocab)return -2;
    q6_prefill_plan*p=calloc(1,sizeof(*p));if(!p)return -4;
    p->tokens=q6_alloc((size_t)count*4);p->hidden=q6_alloc((size_t)count*e->config->hidden*4);p->angles=q6_alloc((size_t)count*256*4);
    if(!p->tokens||!p->hidden||!p->angles){free(p->tokens);free(p->hidden);free(p->angles);free(p);return -4;}
    memcpy(p->tokens,tokens,(size_t)count*4);p->base=e->position;p->total=count;p->logits=logits;e->prefill_plan=p;return 0;
}
/* progress: done, phase (embedding/layers/final), layer, offset. Position is
 * committed only after every layer and the optional head have completed. */
int q6_prefill_step(q6_engine*e,unsigned*next,unsigned*progress){
    q6_prefill_plan*p=e->prefill_plan;if(!p)return -1;
    unsigned n=p->total-p->offset;if(n>e->batch_max)n=e->batch_max;
    float*saved_x=e->x,*saved_angles=e->rope_table;unsigned saved_position=e->position;
    e->x=p->hidden+(size_t)p->offset*e->config->hidden;e->rope_table=p->angles+(size_t)p->offset*256;e->position=p->base+p->offset;
    unsigned executed_phase=p->phase;int rc=0;*next=0;
    if(p->phase==0){embed_chunk(e,p->tokens+p->offset,n);p->offset+=n;if(p->offset==p->total){p->phase=1;p->offset=0;}}
    else if(p->phase==1){
        if(!p->offset&&e->backend.begin_region)e->backend.begin_region(e->backend.context,p->layer);
        rc=forward_layer(e,p->layer,n);
        if(!rc){p->offset+=n;if(p->offset==p->total){p->offset=0;if(++p->layer==e->config->layers){p->phase=2;if(e->backend.begin_region)e->backend.begin_region(e->backend.context,(unsigned)-1);}}}
    }else rc=finish_chunk(e,p->hidden+(size_t)(p->total-1)*e->config->hidden,p->logits,next);
    e->x=saved_x;e->rope_table=saved_angles;e->position=saved_position;
    progress[0]=!rc&&executed_phase==2;
    progress[1]=p->phase;progress[2]=p->layer;progress[3]=p->offset;
    if(progress[0]){e->position=p->base+p->total;e->steps+=p->total;discard_plan(e);}
    return rc;
}
/* Read only the completed causal hidden sequence for reference scoring.
 * Recurrent state and committed position are unchanged. Normal clients call
 * prefill_step immediately; validation can evaluate saved CPU trace points. */
int q6_prefill_score(q6_engine*e,unsigned offset,unsigned*next){
    q6_prefill_plan*p=e->prefill_plan;if(!p||p->phase!=2||offset>=p->total)return -1;
    return finish_chunk(e,p->hidden+(size_t)offset*e->config->hidden,1,next);
}
