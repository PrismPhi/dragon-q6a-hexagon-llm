#include "q6-g32-dispatch.inc"

/* Stage A using both HVX contexts via q6_dispatch2 (global persistent spin or pool). */
static int stage_g32_activations(q6_hvx *c, uint8_t *a, unsigned cols, unsigned batch,
                                 unsigned first_group, unsigned groups, unsigned w8) {
    uint64_t stamp = HAP_perf_get_time_us();
    unsigned units = ((batch + 31) / 32) * 16;
    q6_panel_apack jobs[2];
    for (unsigned i = 0; i < 2; i++) {
        jobs[i] = (q6_panel_apack){
            .c = c, .destination = a, .input = c->quant, .cols = cols, .batch = batch,
            .first_group = first_group, .groups = groups,
            .first = units * i / 2, .last = units * (i + 1) / 2,
            .main = i == 1, .sync = NULL, .w8 = w8,
        };
    }
    q6_dispatch2(c, panel_apack_worker, jobs, jobs + 1, &jobs[0].main);
    c->hmx_packa_us += HAP_perf_get_time_us() - stamp;
    return jobs[0].error ? jobs[0].error : jobs[1].error;
}

/* Exact G32 path: a Scalar context issues the established HMX instructions
 * while both HVX contexts rescale the previous 32x32 query/output tile.
 * On long-K wide batches (stream_a), retain one K-slice of A and traverse
 * all output row panels before loading the next K-slice, keeping partial
 * Vqf32 accumulators in y in the exact K order. */
static int matmul_pipeline_sf_g32(q6_hvx *c, const void *model, const q6_tensor *t,
                                  float *y, size_t ys, unsigned batch) {
    const unsigned stride = q6_block_stride(t);
    const int row_ok = (t->rows % 32u == 0u) ||
                       (t->rows == 16u && t->data_bytes == (size_t)(t->cols / 32u) * stride);
    if (!c->scratch || !t->reserved[4] || c->hmx_scale_block != 2 || batch < 16 || batch > 256 ||
        t->type != 4 || t->group != 32 || t->cols % 32 || !row_ok ||
        !c->packed_int16 || c->hmx_legacy) return -100;

    const unsigned groups = t->cols / 32, queries = (batch + 31) / 32;
    const unsigned group = c->g32_pipeline == 2 ? 2 : 1;
    const unsigned total_tiles = (t->rows + 31u) / 32u;
    const int stream_a = t->rows >= 32u && queries > 2 && t->cols >= 4096;
    unsigned max_tiles = group == 2 ? 4 : 8;
    if (total_tiles < max_tiles) max_tiles = total_tiles;
    const unsigned direct_y = (t->rows >= 32u && (t->rows % 32u) == 0u && (batch % 32u) == 0u && (((uintptr_t)y & 127u) == 0u) && ((ys & 31u) == 0u)) ? 1u : 0u;
    const size_t all_a = (size_t)queries * t->cols * 64;
    unsigned chunk = 0;
    size_t acc_bytes = 0;
    for (;;) {
        acc_bytes = direct_y ? 0u : (size_t)queries * max_tiles * 4096u;
        size_t fixed = (stream_a ? 0 : all_a) + acc_bytes + 2304u;
        size_t bytes_per_k = (size_t)max_tiles * 36 + (size_t)group * 128;
        if (stream_a) bytes_per_k += (size_t)queries * 64;
        if (c->scratch_bytes > fixed) chunk = ((c->scratch_bytes - fixed) / bytes_per_k) / 32 * 32;
        if (chunk >= 32) break;
        if (max_tiles == 1) return -100;
        max_tiles = (max_tiles + 1) / 2;
    }
    if (chunk > t->cols) chunk = t->cols;

    q6_g32_pipe *p = calloc(1, sizeof(*p));
    if (!p) return -100;
    int error = begin(c);
    if (error) { free(p); return error; }
    qurt_hmx_unlock();
    c->hmx_locked = 0;

    size_t a_bytes = stream_a ? (size_t)queries * chunk * 64 : all_a;
    uint8_t *a = c->scratch, *w = a + a_bytes;
    HVX_Vector *sf = (HVX_Vector *)(w + (size_t)chunk * max_tiles * 32);
    uint8_t *raw = (uint8_t *)(((uintptr_t)sf + (size_t)chunk * max_tiles * 4 + 2047) & ~(uintptr_t)2047);
    HVX_Vector *acc = direct_y ? NULL : (HVX_Vector *)(raw + (size_t)chunk * 128 * group);
    uint32_t *bias = (uint32_t *)(direct_y ? (raw + (size_t)chunk * 128 * group) : ((uint8_t *)acc + acc_bytes));
    size_t used = (size_t)((uint8_t *)bias + 256u - c->vtcm);
    if (used > c->high_water) c->high_water = used;
    memset(bias, 0, 256);
    for (unsigned i = 0; i < 32; i++) bias[i] = 0x2000;

    const unsigned row_step = max_tiles * 32;
    const unsigned row_panels = (t->rows + row_step - 1) / row_step;
    const unsigned k_panels = (t->cols + chunk - 1) / chunk;
    const uint8_t *codes = q6_data(model, t);
    const float *scales = q6_is_compact_q4(t) ? NULL : q6_scales(model, t);
    const unsigned use_hf = c->scales_t_hf_valid;

    if (stream_a) {
        c->hmx_a_valid = 0;
    } else if (!c->hmx_a_valid || c->last_hmx_x != c->previous_input ||
               c->last_hmx_batch != batch || c->last_hmx_cols != t->cols ||
               c->last_hmx_type != t->type) {
        error = stage_g32_activations(c, a, t->cols, batch, 0, groups, 0);
        if (!error) {
            c->hmx_a_valid = 1;
            c->last_hmx_x = c->previous_input;
            c->last_hmx_batch = batch;
            c->last_hmx_cols = t->cols;
            c->last_hmx_type = t->type;
        }
    }
    if (error) { free(p); return error; }

    p->a = a; p->w = w; p->raw = raw; p->bias = bias;
    p->a_stride = (size_t)t->cols * 64;
    p->queries = queries; p->group = group;
    worker_pool_synctoken_init(&p->sync, 1);
    worker_pool_job_t producer = {q6_g32_produce, p};
    if (worker_pool_submit(c->scalar_pool, producer)) { free(p); return -101; }

    unsigned generation = 0;
    for (unsigned panel = 0; panel < row_panels * k_panels && !error; panel++) {
        unsigned row = (stream_a ? panel % row_panels : panel / k_panels) * row_step;
        unsigned start = (stream_a ? panel / row_panels : panel % k_panels) * chunk;
        unsigned count = t->cols - start < chunk ? t->cols - start : chunk;
        unsigned parts = count / 32, tiles = (t->rows - row + 31u) / 32u;
        if (tiles > max_tiles) tiles = max_tiles;

        if (stream_a && !row) {
            error = stage_g32_activations(c, a, t->cols, batch, start / 32, parts, 0);
            p->a_stride = (size_t)count * 64;
            if (error) break;
        }
        if (!direct_y && stream_a && start) {
            for (unsigned token = 0; token < batch; token++)
                for (unsigned n = 0; n < tiles; n++)
                    acc[(size_t)(token / 32) * max_tiles * 32 + n * 32 + token % 32] =
                        *(const HVX_UVector *)(y + (size_t)token * ys + row + n * 32);
        }

        uint64_t stamp = HAP_perf_get_time_us();
        q6_panel_pack_job pack_jobs[2];
        const unsigned total_work = tiles * parts;
        p->start = stream_a ? 0 : start / 32;
        p->parts = parts; p->tiles = tiles; p->slot_bytes = group * parts * 2048;
        p->produced = p->consumed = 0;
        __atomic_store_n(&p->w_ready, 0u, __ATOMIC_RELAXED);

        for (unsigned i = 0; i < 2; i++) {
            pack_jobs[i].base = (q6_pack_job){c, NULL, codes, w, row / 32, groups, start / 32, parts, stride,
                                              total_work * i / 2u, total_work * (i + 1u) / 2u, i == 1, 0};
            pack_jobs[i].scales = sf;
            pack_jobs[i].pack_hf = use_hf;
            pack_jobs[i].compact_normal = q6_compact_normal_scales(t);
        }
        q6_dispatch2(c, q6_pack_panel_worker, pack_jobs, pack_jobs + 1, &pack_jobs[0].base.main);
        if (pack_jobs[0].base.error || pack_jobs[1].base.error) {
            error = pack_jobs[0].base.error ? pack_jobs[0].base.error : pack_jobs[1].base.error;
            break;
        }
        __atomic_store_n(&p->w_ready, tiles, __ATOMIC_RELEASE);
        __atomic_store_n(&p->panel_ready, ++generation, __ATOMIC_RELEASE);
        c->hmx_packw_us += HAP_perf_get_time_us() - stamp;
        size_t sf_live = (size_t)tiles * parts * 128;
        if (sf_live > c->g32_scale_panel_bytes) c->g32_scale_panel_bytes = sf_live;

        const uint8_t first_k = (start == 0u) ? 1u : 0u;
        const uint8_t final_k = (start + count == t->cols) ? 1u : 0u;
        for (unsigned ticket = 0; ticket < ((tiles + group - 1) / group) * queries && !error; ticket++) {
            stamp = HAP_perf_get_time_us();
            while (__atomic_load_n(&p->produced, __ATOMIC_ACQUIRE) <= ticket &&
                   !__atomic_load_n(&p->error, __ATOMIC_ACQUIRE)) asm volatile("pause(#16)");
            c->g32_consumer_wait_us += HAP_perf_get_time_us() - stamp;
            error = __atomic_load_n(&p->error, __ATOMIC_ACQUIRE);
            if (error) break;
            unsigned n = (ticket / queries) * group, query = ticket % queries;
            unsigned actual = batch - query * 32;
            if (actual > 32) actual = 32;
            uint8_t *results = raw + (ticket & 1) * p->slot_bytes;
            stamp = HAP_perf_get_time_us();
            q6_panel_scale_job jobs[2];
            for (unsigned i = 0; i < 2; i++) {
                jobs[i].scales = sf + (size_t)n * parts;
                jobs[i].y = y;
                jobs[i].ys = ys;
                jobs[i].out_row_base = row + n * 32u;
                jobs[i].first_k = first_k;
                jobs[i].final_k = final_k;
                jobs[i].direct_y = (uint8_t)direct_y;
                jobs[i].use_hf = (uint8_t)use_hf;
                if (group == 2) {
                    unsigned last = i + 1;
                    if (n + i >= tiles) last = i;
                    jobs[i].base = (q6_scale_job){c, NULL, codes, scales, results,
                        direct_y ? NULL : (acc + (size_t)query * max_tiles * 32 + n * 32),
                        groups, stride, t->reserved[4], row / 32 + n, start / 32, parts,
                        actual, i, last, i == 1, 0, query * 32};
                } else {
                    unsigned first = i * 16, number = actual > first ? actual - first : 0;
                    if (number > 16) number = 16;
                    jobs[i].base = (q6_scale_job){c, NULL, codes, scales, results + first / 2 * 128,
                        direct_y ? NULL : (acc + (size_t)query * max_tiles * 32 + n * 32 + first),
                        groups, stride, t->reserved[4], row / 32 + n, start / 32, parts,
                        number, 0, 1, i == 1, 0, query * 32 + first};
                }
            }
            q6_dispatch2(c, q6_scale_panel_worker, jobs, jobs + 1, &jobs[0].base.main);
            c->hmx_scale_us += HAP_perf_get_time_us() - stamp;
            if (jobs[0].base.error || jobs[1].base.error)
                error = jobs[0].base.error ? jobs[0].base.error : jobs[1].base.error;
            __atomic_store_n(&p->consumed, ticket + 1, __ATOMIC_RELEASE);
        }
        while (!error && __atomic_load_n(&p->panel_done, __ATOMIC_ACQUIRE) != generation) {
            error = __atomic_load_n(&p->error, __ATOMIC_ACQUIRE);
            asm volatile("pause(#16)");
        }
        if ((size_t)p->slot_bytes * 2 > c->g32_raw_bytes) c->g32_raw_bytes = (size_t)p->slot_bytes * 2;
        if (!error && !direct_y && (stream_a || final_k)) {
            for (unsigned token = 0; token < batch; token++)
                for (unsigned n = 0; n < tiles; n++) {
                    HVX_Vector v = acc[(size_t)(token / 32) * max_tiles * 32 + n * 32 + token % 32];
                    unsigned out_row = row + n * 32;
                    if (out_row + 32u <= t->rows) {
                        *(HVX_UVector *)(y + (size_t)token * ys + out_row) = final_k ? Q6_Vsf_equals_Vqf32(v) : v;
                    } else if (final_k) {
                        float tmp[32] __attribute__((aligned(128)));
                        *(HVX_Vector *)tmp = Q6_Vsf_equals_Vqf32(v);
                        memcpy(y + (size_t)token * ys + out_row, tmp, (size_t)(t->rows - out_row) * sizeof(float));
                    }
                }
        }
    }
    __atomic_store_n(&p->stop, 1, __ATOMIC_RELEASE);
    worker_pool_synctoken_wait(&p->sync);
    c->hmx_core_us += p->core_us;
    c->hmx_tiles += p->tiles_done;
    c->g32_producer_wait_us += p->wait_us;
    free(p);
    if (!error) { c->g32_pipeline_calls++; c->g32_scale_panel_calls++; }
    return error;
}
