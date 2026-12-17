#ifndef Q6_MODEL_H
#define Q6_MODEL_H
#include <stdint.h>
#include <stddef.h>
#ifdef __cplusplus
extern "C" {
#endif
#define Q6_MAGIC 0x314d3651u
#define Q6_VERSION 1u
#define Q6_ARCH_LFM3 0x334d464cu
#define Q6_MAX_LAYERS 64
#define Q6_MAX_BATCH 256
enum { Q6_F32=0, Q6_W4=4, Q6_W6=6, Q6_W8=8 };
enum { Q6_CONV=0, Q6_FULL=1, Q6_SLIDING=2 };
typedef struct {
    uint32_t magic,version,tensor_count,file_bytes,arch,hidden,ffn,layers;
    uint32_t vocab,heads,kv_heads,head_dim,conv_len,window,eos;
    float norm_eps;
    uint32_t layer_types[64],reserved[48];
} q6_header;
typedef struct {
    char name[64];
    uint32_t offset,type,rows,cols,group,data_bytes,scale_offset,scale_bytes;
    uint32_t reserved[8];
} q6_tensor;
static inline const q6_tensor *q6_tensors(const void *m){return (const q6_tensor *)((const uint8_t *)m+512);}
/* Runtime-only DSP addresses live in an owned metadata copy, never in files. */
static inline const uint8_t *q6_data(const void*m,const q6_tensor*t){uint64_t a=(uint64_t)t->reserved[0]|((uint64_t)t->reserved[1]<<32);return a?(const uint8_t*)(uintptr_t)a:(const uint8_t*)m+t->offset;}
static inline const float *q6_scales(const void*m,const q6_tensor*t){uint64_t a=(uint64_t)t->reserved[2]|((uint64_t)t->reserved[3]<<32);return (const float*)(a?(const uint8_t*)(uintptr_t)a:(const uint8_t*)m+t->scale_offset);}
#define Q6_COMPACT_Q4_MARK 0x344D5043u
#define Q6_COMPACT_Q4_NORMAL_MARK (Q6_COMPACT_Q4_MARK | 0x80u)
#define Q6_Q4_FLUSH_PENDING 0x34504651u
static inline int q6_q4_flush_pending(const q6_tensor*t){return t->reserved[7]==Q6_Q4_FLUSH_PENDING;}
static inline int q6_is_compact_q4(const q6_tensor *t){return (t->reserved[7]&~0x80u)==Q6_COMPACT_Q4_MARK;}
static inline int q6_compact_normal_scales(const q6_tensor *t){return t->reserved[7]==Q6_COMPACT_Q4_NORMAL_MARK;}
static inline const uint8_t *q6_compact_codes(const uint8_t *data,size_t block){
    return data+(block/2)*1152+(block%2)*512;
}
static inline const uint16_t *q6_compact_scale_bits(const uint8_t *data,size_t block){
    return (const uint16_t *)(data+(block/2)*1152+1024+(block%2)*64);
}
/* Integer expansion preserves the source sign, including negative zero. */
static inline uint32_t q6_scale_f32_bits(uint16_t half){
    uint32_t sign=(uint32_t)(half&0x8000u)<<16,exp=(half>>10)&31u,mant=half&1023u;
    if(exp==31u)return sign|0x7f800000u|(mant<<13);
    if(exp)return sign|((exp+112u)<<23)|(mant<<13);
    if(!mant)return sign;
    unsigned top=31u-(unsigned)__builtin_clz(mant);
    return sign|((top+103u)<<23)|((mant<<(23u-top))&0x7fffffu);
}
static inline size_t q6_block_stride(const q6_tensor*t){return q6_is_compact_q4(t)?576u:32*t->group*t->type/8+(t->reserved[4]?128:0);}
/* Slots5/6 are private strided K views. Validation rejects them in files. */
static inline const uint8_t*q6_code_block(const void*m,const q6_tensor*t,unsigned tile,unsigned group){
    size_t block=(size_t)tile*(t->reserved[5]?t->reserved[5]:t->cols/t->group)+group+t->reserved[6];
    return q6_is_compact_q4(t)?q6_compact_codes(q6_data(m,t),block):q6_data(m,t)+block*q6_block_stride(t);
}
static inline const float*q6_scale_block(const void*m,const q6_tensor*t,unsigned tile,unsigned group){return t->reserved[4]?(const float*)(q6_code_block(m,t,tile,group)+32*t->group*t->type/8):q6_scales(m,t)+((size_t)tile*(t->reserved[5]?t->reserved[5]:t->cols/t->group)+group+t->reserved[6])*32;}
int q6_validate(const void *model,size_t bytes);
const q6_tensor *q6_find(const void *model,const char *name);
float q6_weight(const void *model,const q6_tensor *t,unsigned row,unsigned col);
int q6_code(const void *model,const q6_tensor *t,unsigned row,unsigned col);
float q6_scale(const void *model,const q6_tensor *t,unsigned row,unsigned group);
void q6_row(const void *model,const q6_tensor *t,unsigned row,float *output);
#ifdef __cplusplus
}
#endif
#endif
