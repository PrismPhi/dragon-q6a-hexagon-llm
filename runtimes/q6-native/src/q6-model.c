#include "q6-binary32-finite.h"
#include "q6-model.h"
#include <string.h>
#include <math.h>
const q6_tensor *q6_find(const void *m,const char *name){const q6_header*h=m;const q6_tensor*t=q6_tensors(m);for(unsigned i=0;i<h->tensor_count;i++)if(!strcmp(t[i].name,name))return t+i;return NULL;}
int q6_validate(const void *m,size_t bytes){
    if(bytes<512||sizeof(q6_header)!=512||sizeof(q6_tensor)!=128)return -1;
    const q6_header*h=m;
    if(h->magic!=Q6_MAGIC||h->version!=Q6_VERSION||h->arch!=Q6_ARCH_LFM3||h->file_bytes!=bytes||!h->tensor_count||h->tensor_count>2048||512ull+128ull*h->tensor_count>bytes)return -2;
    if(h->layers>64||!h->layers||h->hidden>8192||!h->hidden||h->hidden%128||h->ffn>32768||h->ffn%128||!h->ffn||h->vocab>262144||!h->vocab||h->vocab%32||h->head_dim!=128||h->heads*h->head_dim!=h->hidden||!h->kv_heads||h->heads%h->kv_heads||h->conv_len!=7||!h->window||h->window>8192||!q6_binary32_isfinite(h->norm_eps)||h->norm_eps<=0||h->eos>=h->vocab)return -3;
    const q6_tensor*t=q6_tensors(m);
    for(unsigned i=0;i<h->layers;i++)if(h->layer_types[i]>2)return -4;
    for(unsigned i=0;i<h->tensor_count;i++){
        for(unsigned j=0;j<4;j++)if(t[i].reserved[j])return -12; /* Runtime pointers must never be serialized. */
        for(unsigned j=5;j<8;j++)if(t[i].reserved[j])return -12;
        if(!memchr(t[i].name,0,64)||!t[i].rows||!t[i].cols||t[i].offset%128||t[i].offset<512+128*h->tensor_count||(uint64_t)t[i].offset+t[i].data_bytes>bytes)return -5;
        uint64_t expected;
        if(t[i].type==Q6_F32){expected=(uint64_t)t[i].rows*t[i].cols*4;if(t[i].scale_offset||t[i].scale_bytes||t[i].group||t[i].reserved[4])return -6;}
        else if(t[i].type==Q6_W4||t[i].type==Q6_W6||t[i].type==Q6_W8){
            if((t[i].group!=16&&t[i].group!=32)||(t[i].type==4&&t[i].group!=32)||(t[i].type==6&&t[i].group!=16)||t[i].cols%128)return -7;
            uint64_t rows=((uint64_t)t[i].rows+31)/32*32;expected=rows*t[i].cols*t[i].type/8;
            if(t[i].reserved[4]){if(t[i].reserved[4]!=1||t[i].scale_offset||t[i].scale_bytes)return -8;expected+=rows*(t[i].cols/t[i].group)*4;}
            else if(t[i].scale_offset%128||t[i].scale_offset<(uint64_t)t[i].offset+t[i].data_bytes||rows*(t[i].cols/t[i].group)*4!=t[i].scale_bytes||(uint64_t)t[i].scale_offset+t[i].scale_bytes>bytes)return -8;
        }else return -9;
        if(expected!=t[i].data_bytes)return -10;
        for(unsigned j=0;j<i;j++)if(!strcmp(t[i].name,t[j].name))return -11;
    }return 0;
}
int q6_code(const void*m,const q6_tensor*t,unsigned r,unsigned c){
    const unsigned g=t->group,b=c/g,k=c%g;const uint8_t*p=q6_code_block(m,t,r/32,b);size_t base=0;
    if(t->type==4){unsigned v=p[base+(k%16/4)*128+(r%32)*4+k%4];return (int)((k<16?v:v>>4)&15)-8;}
    if(t->type==6){unsigned part=k/4,index=(r%32)*4+k%4,low=p[(part&1)*128+index],high=p[256+index];return (int)(((low>>(part>=2?4:0))&15)|(((high>>(part*2))&3)<<4))-32;}
    return ((const int8_t*)p)[base+(k/4)*128+(r%32)*4+k%4];
}
float q6_scale(const void*m,const q6_tensor*t,unsigned r,unsigned g){
    if(q6_is_compact_q4(t)){
        size_t b=(size_t)(r/32)*(t->reserved[5]?t->reserved[5]:t->cols/t->group)+t->reserved[6]+g;
        uint32_t bits=q6_scale_f32_bits(q6_compact_scale_bits(q6_data(m,t),b)[r%32]);
        float result;memcpy(&result,&bits,4);return result;
    }
    return q6_scale_block(m,t,r/32,g)[r%32];
}
float q6_weight(const void*m,const q6_tensor*t,unsigned r,unsigned c){if(t->type==0)return ((const float*)q6_data(m,t))[(size_t)r*t->cols+c];return q6_code(m,t,r,c)*q6_scale(m,t,r,c/t->group);}
void q6_row(const void*m,const q6_tensor*t,unsigned r,float*y){
    if(t->type==0){memcpy(y,(const float*)q6_data(m,t)+(size_t)r*t->cols,t->cols*4);return;}
    if(q6_is_compact_q4(t)){
        unsigned groups=t->cols/32,row=r%32;
        for(unsigned b=0;b<groups;b++){
            const uint8_t *q=q6_code_block(m,t,r/32,b)+row*4;
            float d=q6_scale(m,t,r,b);
            for(unsigned k=0;k<32;k++){
                unsigned code=q[(k%16/4)*128+k%4];
                y[b*32+k]=((int)((k<16?code:code>>4)&15)-8)*d;
            }
        }
        return;
    }
    unsigned G=t->group,groups=t->cols/G,row=r%32;size_t stride=q6_block_stride(t);
    const uint8_t*p=q6_data(m,t)+(size_t)(r/32)*groups*stride;const float*s=q6_scales(m,t)+(size_t)(r/32)*groups*32;
    for(unsigned b=0;b<groups;b++,p+=stride){float d=t->reserved[4]?((const float*)(p+32*G*t->type/8))[row]:s[b*32+row];
        if(t->type==8){const int8_t*q=(const int8_t*)p+row*4;for(unsigned k=0;k<G;k++)y[b*G+k]=q[k/4*128+k%4]*d;}
        else if(t->type==6){const uint8_t*q=p+row*4;for(unsigned k=0;k<16;k++){unsigned part=k/4,index=k%4,lo=q[(part&1)*128+index],hi=q[256+index];int code=((lo>>(part>=2?4:0))&15)|(((hi>>(part*2))&3)<<4);y[b*16+k]=(code-32)*d;}}
        else {const uint8_t*q=p+row*4;for(unsigned k=0;k<32;k++){unsigned code=q[(k%16/4)*128+k%4];y[b*32+k]=((int)((k<16?code:code>>4)&15)-8)*d;}}
    }
}
