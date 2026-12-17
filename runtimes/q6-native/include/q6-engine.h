#ifndef Q6_ENGINE_H
#define Q6_ENGINE_H
#include "q6-model.h"
#ifdef __cplusplus
extern "C" {
#endif
typedef int (*q6_matmul_fn)(void*,const void*,const q6_tensor*,const float*,size_t,float*,size_t,unsigned);
typedef void (*q6_rms_fn)(void*,float*,const float*,const float*,unsigned,float);
typedef void (*q6_binary_fn)(void*,float*,const float*,const float*,unsigned,unsigned);
typedef void (*q6_conv_fn)(void*,float*,float*,const float*,const float*,unsigned,unsigned);
typedef void (*q6_attention_fn)(void*,float*,const float*,const float*,const float*,unsigned,unsigned,unsigned,unsigned);
typedef unsigned (*q6_argmax_fn)(void*,const float*,unsigned);
typedef void (*q6_rope_fn)(void*,float*,const float*,const float*,unsigned,unsigned);
typedef void (*q6_kv_store_fn)(void*,float*,const float*,unsigned);
typedef int (*q6_attention_heads_fn)(void*,float*,const float*,const float*,const float*,const float*,unsigned,unsigned,unsigned,unsigned,unsigned,unsigned);
/* Optional batched causal attention. Q/K are normalized/rotated on entry;
 * the backend owns KV rounding/commit. -100 means unsupported, no mutation. */
typedef int (*q6_attention_batch_fn)(void*,float*,size_t,float*,size_t,float*,float*,const float*,size_t,unsigned,unsigned,unsigned,unsigned,unsigned,unsigned,unsigned);
typedef void (*q6_inputs_fn)(void*,const void*,const q6_tensor*,const uint32_t*,float*,float*,const float*,unsigned,unsigned,unsigned,unsigned);
typedef void (*q6_conv_batch_fn)(void*,float*,float*,const float*,const float*,unsigned,unsigned,unsigned,float*);
typedef void (*q6_rms_batch_fn)(void*,float*,const float*,const float*,unsigned,float,unsigned);
typedef void (*q6_rms_add_batch_fn)(void*,float*,float*,float*,const float*,const float*,unsigned,float,unsigned);
typedef void (*q6_prepare_qk_batch_fn)(void*,float*,const float*,const float*,const float*,unsigned,unsigned,unsigned,unsigned,unsigned,unsigned,float);
typedef struct {
    void *context;
    q6_matmul_fn matmul;
    q6_rms_fn rms;
    q6_binary_fn binary; /* 0 add, 1 multiply, 2 SiLU(a)*b */
    q6_conv_fn conv;
    q6_attention_fn attention;
    q6_argmax_fn argmax;
    q6_rope_fn rope;
    q6_kv_store_fn kv_store;
    q6_attention_heads_fn attention_heads;
    q6_attention_batch_fn attention_batch;
    void (*begin_region)(void*,unsigned); /* optional layer-major Prefill cache epoch */
    q6_inputs_fn prepare_inputs;
    q6_conv_batch_fn conv_batch;
    q6_rms_batch_fn rms_batch;
    q6_rms_add_batch_fn rms_add_batch;
    q6_prepare_qk_batch_fn prepare_qk_batch;
} q6_backend;
typedef struct {
    const q6_tensor *norm,*post,*ffnorm,*ffpost,*gate,*up,*down;
    const q6_tensor *in,*out,*conv,*q,*k,*v,*qnorm,*knorm,*attgate;
    float *state,*keys,*values;
    unsigned capacity;
} q6_layer;
typedef struct {
    float val;
    uint32_t id;
} q6_sample_cand;
typedef struct {
    float temperature;
    uint32_t top_k;
    float top_p;
    float min_p;
    uint64_t seed;
    uint64_t rng_state;
} q6_sampler;
typedef struct {
    const q6_header *config;
    const uint8_t *model;
    q6_backend backend;
    q6_layer layer[Q6_MAX_LAYERS];
    const q6_tensor *embedding,*head,*final_norm;
    unsigned context,position,batch_max,conv_arena_used,owns_conv;
    float *work,*x,*norm,*out,*tmp,*att,*gate,*up,*gates,*logits,*layer_outputs;
    void *conv_arena;
    uint64_t steps;
    float rope_denominator[2][64];
    float *rope_table;
    void *prefill_plan; /* private, DSP-owned; no partial state may be observed */
    q6_sampler sampler;
    q6_sample_cand *sample_cand;
} q6_engine;
void *q6_alloc(size_t bytes);
void q6_quantize(const float*x,int8_t*q,float*sc,unsigned n);
float q6_half_round(float x);
void q6_quantize_ggml(const float*x,int8_t*q,float*sc,unsigned n,unsigned weight_group);
q6_backend q6_reference_backend(int quantize);
int q6_engine_init(q6_engine*,const void*,size_t,unsigned,unsigned,q6_backend,void*,size_t);
void q6_engine_free(q6_engine*);
void q6_engine_reset(q6_engine*);
int q6_engine_set_sampler(q6_engine*,float temperature,uint32_t top_k,float top_p,float min_p,uint64_t seed);
int q6_forward(q6_engine*,const uint32_t*,unsigned,unsigned,unsigned*);
int q6_prefill_start(q6_engine*,const uint32_t*,unsigned,unsigned);
int q6_prefill_step(q6_engine*,unsigned*,unsigned*);
int q6_prefill_score(q6_engine*,unsigned,unsigned*);
int q6_matmul_reference(void*,const void*,const q6_tensor*,const float*,size_t,float*,size_t,unsigned);
#ifdef __cplusplus
}
#endif
#endif
