#ifndef Q6_HVX_H
#define Q6_HVX_H
#include "q6-engine.h"
#include "q6-spin.h"
#include "q6-workers.h"
typedef struct {const float*source;void*data;unsigned cap,padded,heads,last_position,is_hf;} q6_key_mirror;
typedef struct {
    worker_pool_context_t pool,scalar_pool;
    uint8_t *vtcm,*scratch;
    size_t vtcm_bytes,scratch_bytes,high_water;
    int8_t *quant;float *scales;unsigned quant_capacity;
    int16_t *input_sums; /* G32: +/-4064; G16: +/-2032. */
    const float *previous_input;size_t previous_stride;unsigned previous_cols,previous_batch,previous_group,quant_valid;
    void *power_client;int hmx_powered,hmx_locked,disable_hmx,kv_f16,ggml_activations,worker_locked,retain_hvx,cross_prefetch;
    int gqa_shared,hmx_legacy,hmx_a_valid,attention_prefetch,parallel_softmax,parallel_quant;
    unsigned head_prefetch16;int parallel_pack,split_dot,specialize_gemv,unsigned_head;
    int chunked_softmax,paired_silu,resident_w,pipeline_attention;
    uint64_t hvx_dots,hmx_tiles,matmul_us,quant_us,attention_us,aux_us;
    uint64_t hmx_packa_us,hmx_packw_us,hmx_core_us,hmx_scale_us;
    uint64_t attention_qk_us,attention_softmax_us,attention_pv_us;
    float *scores;unsigned score_capacity;
    int cache_head,split_q6,head_cache_state,packed_int16;
    const q6_tensor *head_source;q6_tensor head_tensor;
    uint8_t *head_cache;size_t head_cache_bytes;
    uint64_t head_pack_us;uint32_t head_verified_codes,head_verified_scales;
    int cache_dense,head_cached_dense,head_interleave;
    unsigned cache_alignment,head_cached_alignment;
    int hmx_query_plan;
    unsigned hmx_scale_block;
    unsigned qk_transpose;
    q6_key_mirror *key_mirrors;
    void *hmx_attn_cache;
    const void *active_mirror;const float *mirror_source;unsigned mirror_padded,mirror_is_hf;
    size_t key_mirror_bytes;uint64_t key_mirror_us;
    unsigned batch_attention;float *batch_scores;size_t batch_scores_bytes;
    float *batch_kv;size_t batch_kv_bytes;
    /* Raw-matrix research modes only. Normal forward never enables this. */
    unsigned fullk_probe;void *fullk_cache;size_t fullk_bytes;
    unsigned fullk_verified_a,fullk_verified_w;
    unsigned fullk_w16_rows,fullk_a22_rows,fullk_a24_rows;
    unsigned fullk_w13_rows;
    unsigned fast_scale32;
    unsigned fast_roundbits;
    unsigned quant_batch;
    void *fullk16_cache;
    void *fullk16_parked[2];unsigned fullk16_victim;
    unsigned fullk_runtime,prefill_active,fullk_calls,fullk_fallbacks,fullk_packs;
    size_t fullk_cache_peak;
    unsigned fullk_verify,fullk_bad,fullk_bad_tensor;
    unsigned quant_stride,fullk_nosave;
    float fullk_reference_relative_l2;
    unsigned fullk_a_shift[8],fullk_wide_tiles,fullk_mixed_rows,fullk_peak_a_precision;
    unsigned fullk_wide_runtime,fullk_long_runtime,fullk_pipeline_runtime,fullk_ring_runtime,fullk_prefix_runtime,fullk_parallel_w_runtime,fullk_raw_stores;
    unsigned parallel_inputs,packed_mirrors;uint64_t inputs_us;
    unsigned tiled_attention,tiled_attention_calls,tiled_attention_fallbacks,tiled_positions;
    uint64_t tiled_key_bytes,tiled_value_bytes;size_t tiled_active_bytes;
    float *tiled_scores,*tiled_new_keys,*tiled_norm;size_t tiled_scores_bytes,tiled_new_bytes,tiled_norm_bytes;
    unsigned g32_pipeline,g32_pipeline_calls,g32_scale_wide;size_t g32_raw_bytes;
    uint64_t g32_producer_wait_us,g32_consumer_wait_us;
    unsigned a16_runtime,a16_calls,a16_fallbacks,a16_quant_values;int a16_min_exponent,a16_max_exponent;
    const float*a16_input,*a16_last_input;size_t a16_input_stride,a16_last_stride;
    unsigned a16_group_size;int*a16_group_exponents;
    unsigned a16_parallel_pack,a16_parallel_calls;
    unsigned a16_radix256;size_t a16_panel_bytes_peak,a16_raw_reserved_bytes;uint64_t a16_stage_write_bytes;
    unsigned a16_plane_gap_bytes,a16_fast_rne;
    unsigned fast_softmax,fast_softmax_calls;
    unsigned g32_scale_panel,g32_scale_panel_calls;size_t g32_scale_panel_bytes;
    float fullk_reference_max_abs,fullk_first_expected,fullk_first_actual;
    q6_spin_state *spin;int spin_active;
    const float *last_hmx_x;unsigned last_hmx_batch,last_hmx_cols,last_hmx_type;
    unsigned g32_sums_valid;
    float *scales_t;unsigned scales_t_stride,scales_t_cols,scales_t_batch;const float *scales_t_input;
    uint32_t *scales_t_hf;unsigned scales_t_hf_valid;int scales_t_hf_shift;
    unsigned s1_scale;
    uint8_t *exp_vtcm;unsigned hvx_worker;
    uint32_t compact_gemv_calls,compact_hmx_calls;
} q6_hvx;
q6_backend q6_hvx_backend(q6_hvx*);
int q6_hvx_matmul(void*,const void*,const q6_tensor*,const float*,size_t,float*,size_t,unsigned);
int q6_restore_q4(const void *model,const q6_tensor *tensor);
int q6_hmx_matmul(q6_hvx*,const void*,const q6_tensor*,float*,size_t,unsigned);
void q6_hmx_release(q6_hvx*);
int q6_hmx_acquire(q6_hvx*);
int q6_fullk_matmul(q6_hvx*,const void*,const q6_tensor*,float*,size_t,unsigned);
void q6_fullk_clear(q6_hvx*);
unsigned q6_fullk_reference(q6_hvx*,const void*,const q6_tensor*,const float*,unsigned);
int q6_fullk16_matmul(q6_hvx*,const void*,const q6_tensor*,float*,size_t,unsigned);
void q6_fullk16_clear(q6_hvx*);
void q6_ggml_scale32(const float*,float*,float*);
void q6_ggml_scale32_fold(const float*,float*,float*);
void q6_ggml_scale32_guarded_seed(const float*,float*,float*);
void q6_ggml_scale32_guarded_fast(const float*,float*,float*,const uint32_t*);
extern const uint16_t q6_inverse_lut1024[1024];
void q6_tiled_attention_clear(q6_hvx*);
#ifdef __HVX__
#include <hexagon_types.h>
#include <hvx_hexagon_protos.h>
typedef struct {
    q6_hvx*c;worker_synctoken_t*sync;const uint8_t*codes;uint8_t*w;
    unsigned tile,groups,start,parts,stride,first,last,main;int error;
} q6_pack_job;
typedef struct {
    q6_hvx*c;worker_synctoken_t*sync;const uint8_t*codes;const float*scales;const uint8_t*raw;HVX_Vector*acc;
    unsigned groups,stride,interleaved,tile,start,parts,batch,first,last,main;int error;
    unsigned token_base;
} q6_scale_job;
typedef struct {q6_pack_job base;HVX_Vector*scales;unsigned pack_hf,compact_normal;} q6_panel_pack_job;
typedef struct {q6_scale_job base;const HVX_Vector*scales;float*y;size_t ys;unsigned out_row_base;uint8_t first_k,final_k,direct_y,use_hf;} q6_panel_scale_job;
typedef struct {
    q6_hvx*ctx;worker_synctoken_t*sync;const uint8_t*model;const q6_tensor*t;float*y;size_t ys;
    unsigned batch,first,last,main;int error;
} q6_dot_job;
void q6_dot_worker(void*);
void q6_pack_panel_worker(void*);
void q6_scale_panel_worker(void*);
#endif
void q6_exp_exact_prepare(uint8_t*);
float q6_exp_exact_row_sum(uint8_t*,unsigned,float*,unsigned,float);
int q6_hvx_release_worker(q6_hvx*);
void q6_spin_begin(q6_hvx*);
void q6_spin_end(q6_hvx*);
void q6_dispatch2(q6_hvx*,void(*)(void*),void*,void*,unsigned*);
void q6_key_mirrors_clear(q6_hvx*);
void *q6_key_mirror_reserve(q6_hvx*,const float*,unsigned,unsigned,unsigned,unsigned,unsigned*,unsigned*,unsigned*);
void q6_key_mirrors_reset(q6_hvx*);
void q6_conv_channel_range(float*,float*,const float*,const float*,unsigned,unsigned,unsigned,unsigned);
void q6_prepare_qk_range128(float*,const float*,const float*,const float*,unsigned,unsigned,unsigned,unsigned,unsigned,unsigned,float);
void q6_hmx_attn_clear(q6_hvx*);
void q6_hmx_attn_reset(q6_hvx*);
int q6_attention_batch_hmx(q6_hvx*,float*,size_t,float*,size_t,float*,float*,const float*,size_t,unsigned,unsigned,unsigned,unsigned,unsigned,unsigned,unsigned);
#endif
