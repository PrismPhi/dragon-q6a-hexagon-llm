// Two activation columns share each compressed weight load and base-3 decode.
struct b5_pair_job {
    struct tl2_job base;
    const HVX_Vector *tables1;
    const float *scales1;
    float *out1;
};

#define B5_PAIR_COMPUTE_NAME compute_b5_pair
#define B5_PAIR_LOAD(ptr) (*(const HVX_Vector *)(ptr))
#include "b5-pair-compute.h"

#define B5_PAIR_COMPUTE_NAME compute_b5_pair_stream
#define B5_PAIR_LOAD(ptr) __builtin_nontemporal_load((const HVX_Vector *)(ptr))
#include "b5-pair-compute.h"

static void native_b5_pair_worker(unsigned int n,unsigned int i,void *data) {
    struct b5_pair_job p=*(const struct b5_pair_job *)data;
    const unsigned tiles=(p.base.rows+127)/128;
    p.base.first=tiles*i/n;p.base.last=tiles*(i+1)/n;
    compute_b5_pair(&p);
}

static void native_b5_pair_stream_worker(unsigned int n,unsigned int i,void *data) {
    struct b5_pair_job p=*(const struct b5_pair_job *)data;
    const unsigned tiles=(p.base.rows+127)/128;
    p.base.first=tiles*i/n;p.base.last=tiles*(i+1)/n;
    compute_b5_pair_stream(&p);
}
