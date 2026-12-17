/* Dual-HVX activation pair packer for G32 HMX panels (4-group unroll). */
typedef struct {
    q6_hvx *c;
    uint8_t *destination;
    const int8_t *input;
    unsigned cols, batch, first_group, groups, first, last, main;
    int error;
    worker_synctoken_t *sync;
    unsigned w8;
} q6_panel_apack;

static inline __attribute__((always_inline)) void pack_activation_pairs(q6_panel_apack *j, unsigned w8) {
    const size_t stride = (size_t)j->groups * 2048;
    const HVX_Vector xor128 = Q6_Vb_vsplat_R(-128);
    for (unsigned i = j->first; i < j->last; i++) {
        unsigned query = i / 16, pair = i % 16, token = query * 32 + pair * 2;
        uint8_t *dest = j->destination + (size_t)query * stride + pair * 128;
        const size_t offset = (size_t)j->first_group * 32;
        unsigned b = 0;
        for (; b + 4 <= j->groups; b += 4) {
            size_t pos = (size_t)token * j->cols + offset + b * 32;
            HVX_Vector x = token < j->batch ? *(const HVX_UVector *)(j->input + pos) : Q6_V_vzero();
            HVX_Vector z = token + 1 < j->batch ? *(const HVX_UVector *)(j->input + pos + j->cols) : Q6_V_vzero();
            if (w8 && token < j->batch) x = Q6_V_vxor_VV(x, xor128);
            if (w8 && token + 1 < j->batch) z = Q6_V_vxor_VV(z, xor128);
            HVX_VectorPair xx = w8 ? Q6_Wuh_vunpack_Vub(x) : Q6_Wh_vunpack_Vb(x);
            HVX_VectorPair zz = w8 ? Q6_Wuh_vunpack_Vub(z) : Q6_Wh_vunpack_Vb(z);
            HVX_VectorPair low = Q6_W_vshuff_VVR(Q6_V_lo_W(zz), Q6_V_lo_W(xx), -2);
            HVX_VectorPair high = Q6_W_vshuff_VVR(Q6_V_hi_W(zz), Q6_V_hi_W(xx), -2);
            *(HVX_Vector *)(dest + (size_t)b * 2048) = Q6_V_lo_W(low);
            *(HVX_Vector *)(dest + (size_t)(b + 1) * 2048) = Q6_V_hi_W(low);
            *(HVX_Vector *)(dest + (size_t)(b + 2) * 2048) = Q6_V_lo_W(high);
            *(HVX_Vector *)(dest + (size_t)(b + 3) * 2048) = Q6_V_hi_W(high);
        }
        for (; b < j->groups; b++) {
            size_t pos = (size_t)token * j->cols + offset + b * 32;
            HVX_Vector x = token < j->batch ? *(const HVX_UVector *)(j->input + pos) : Q6_V_vzero();
            HVX_Vector z = token + 1 < j->batch ? *(const HVX_UVector *)(j->input + pos + j->cols) : Q6_V_vzero();
            if (w8 && token < j->batch) x = Q6_V_vxor_VV(x, xor128);
            if (w8 && token + 1 < j->batch) z = Q6_V_vxor_VV(z, xor128);
            x = Q6_V_lo_W(w8 ? Q6_Wuh_vunpack_Vub(x) : Q6_Wh_vunpack_Vb(x));
            z = Q6_V_lo_W(w8 ? Q6_Wuh_vunpack_Vub(z) : Q6_Wh_vunpack_Vb(z));
            *(HVX_Vector *)(dest + (size_t)b * 2048) = Q6_V_lo_W(Q6_W_vshuff_VVR(z, x, -2));
        }
    }
}

static void panel_apack_worker(void *argument) {
    q6_panel_apack *j = argument;
    q6_hvx *c = j->c;
    if (!j->main && !c->worker_locked) {
        j->error = qurt_hvx_lock(QURT_HVX_MODE_128B);
        if (j->error) {
            if (j->sync) worker_pool_synctoken_jobdone(j->sync);
            return;
        }
        c->worker_locked = 1;
    }
    if (j->w8) pack_activation_pairs(j, 1);
    else pack_activation_pairs(j, 0);
    if (!j->main && !c->retain_hvx && !c->spin_active) {
        qurt_hvx_unlock();
        c->worker_locked = 0;
    }
    if (j->sync) worker_pool_synctoken_jobdone(j->sync);
}
