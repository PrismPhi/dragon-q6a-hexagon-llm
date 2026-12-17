#include "b5-prepare.h"
#include "../include/bonsai-layout.h"

static void make_b5(HVX_Vector *tables,const int8_t *q,unsigned cols) {
    const HVX_Vector low_coeff=*(const HVX_Vector *)b5_coefficients[0];
    const HVX_Vector high_coeff=*(const HVX_Vector *)b5_coefficients[1];
    const HVX_Vector last_coeff=*(const HVX_Vector *)b5_coefficients[2];
    const HVX_Vector control=*(const HVX_Vector *)b5_broadcast;
    for(unsigned b=0;b<cols/128;++b) {
        HVX_Vector input=*(const HVX_Vector *)(q+b*128);
        #pragma clang loop unroll(disable)
        for(unsigned g=0;g<26;++g) {
            if(g==25) input=Q6_V_vmux_QVV(Q6_Q_vsetq_R(3),input,Q6_V_vzero());
            const HVX_VectorPair expanded=Q6_Wh_vunpack_Vb(Q6_V_vdelta_VV(input,control));
            const HVX_Vector pairs=Q6_V_lo_W(expanded);
            const HVX_Vector low=Q6_Vw_vdmpy_VhVh_sat(pairs,low_coeff),high=Q6_Vw_vdmpy_VhVh_sat(pairs,high_coeff);
            const HVX_Vector table=Q6_Vh_vpack_VwVw_sat(high,low);
            tables[b*26+g]=Q6_Vh_vmpyiacc_VhVhVh(table,last_coeff,Q6_V_hi_W(expanded));
            input=Q6_V_vror_VR(input,5);
        }
    }
}


#define B5_COMPUTE_NAME compute_b5
#define B5_CODE_LOAD(ptr) (*(const HVX_Vector *)(ptr))
#define B5_SCALE_LOAD(ptr) (*(const HVX_Vector *)(ptr))
#include "b5-compute.h"

#define B5_COMPUTE_NAME compute_b5_nontemporal
#define B5_CODE_LOAD(ptr) __builtin_nontemporal_load((const HVX_Vector *)(ptr))
#define B5_SCALE_LOAD(ptr) (*(const HVX_Vector *)(ptr))
#include "b5-compute.h"

#define B5_COMPUTE_NAME compute_b5_stream
#define B5_CODE_LOAD(ptr) __builtin_nontemporal_load((const HVX_Vector *)(ptr))
#define B5_SCALE_LOAD(ptr) __builtin_nontemporal_load((const HVX_Vector *)(ptr))
#include "b5-compute.h"

#define B5_COMPUTE_NAME compute_b5_stream8
#define B5_PREFETCH_BLOCKS 8
#define B5_CODE_LOAD(ptr) __builtin_nontemporal_load((const HVX_Vector *)(ptr))
#define B5_SCALE_LOAD(ptr) __builtin_nontemporal_load((const HVX_Vector *)(ptr))
#include "b5-compute.h"

#define B5_COMPUTE_NAME compute_b5_striped_stream
#define B5_TILE_STEP 2
#define B5_CODE_LOAD(ptr) __builtin_nontemporal_load((const HVX_Vector *)(ptr))
#define B5_SCALE_LOAD(ptr) __builtin_nontemporal_load((const HVX_Vector *)(ptr))
#include "b5-compute.h"
