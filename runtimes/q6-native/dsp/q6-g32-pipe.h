#ifndef Q6_G32_PIPE_H
#define Q6_G32_PIPE_H
#include "q6-hvx.h"
typedef struct {
    const uint8_t *a,*w;uint8_t*raw;const uint32_t*bias;
    size_t a_stride;unsigned start,parts,tiles,queries,slot_bytes,group;
    volatile uint32_t produced,consumed,stop,panel_ready,panel_done,w_ready;int error;
    uint64_t core_us,wait_us,tiles_done;worker_synctoken_t sync;
} q6_g32_pipe;
/* Compiled without HVX. This Scalar worker owns the HMX lock and two raw
 * result slots; neither slot may be reused before both HVX consumers join. */
void q6_g32_produce(void*);
#endif
