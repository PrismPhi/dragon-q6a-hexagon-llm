/* Q6M1 tile packing for the published little-endian AArch64 target. */
#include <math.h>
#include <stdint.h>
#include <string.h>
#include <stddef.h>

static float half_scale(const uint8_t *p) {
    unsigned bits = p[0] | ((unsigned)p[1] << 8);
    unsigned e = (bits >> 10) & 31;
    unsigned m = bits & 1023;
    float x = e ? ldexpf((float)(1024 + m), (int)e - 25) : ldexpf((float)m, -24);
    return (bits & 32768) ? -x : x;
}

/* Python validates the complete input digest and limits both mapped ranges. */
int pack_tensor(const uint8_t *src, size_t src_bytes, uint8_t *dst, size_t dst_bytes,
                unsigned kind, unsigned rows, unsigned cols, int transpose) {
    if (!rows || !cols) return -1;
    if (kind == 0) {
        if ((uint64_t)rows * cols * 4 != src_bytes || dst_bytes != src_bytes) return -1;
        if (!transpose) memcpy(dst, src, src_bytes);
        else for (unsigned r = 0; r < rows; ++r)
            for (unsigned c = 0; c < cols; ++c)
                memcpy(dst + ((size_t)c * rows + r) * 4, src + ((size_t)r * cols + c) * 4, 4);
        return 0;
    }
    if (kind != 2 && kind != 14) return -1;
    unsigned block_values = kind == 2 ? 32 : 256;
    unsigned block_bytes = kind == 2 ? 18 : 210;
    unsigned group = kind == 2 ? 32 : 16;
    unsigned groups = cols / group;
    unsigned blocks = cols / block_values;
    const unsigned code_bytes = 16;
    const unsigned tile_bytes = 32 * (code_bytes + sizeof(float));
    if (cols % block_values || (uint64_t)rows * blocks * block_bytes != src_bytes ||
        (uint64_t)((rows + 31) / 32) * groups * tile_bytes != dst_bytes) return -1;
    for (unsigned first = 0; first < rows; first += 32) {
        for (unsigned g = 0; g < groups; ++g) {
            uint8_t *tile = dst + ((size_t)(first / 32) * groups + g) * tile_bytes;
            for (unsigned lane = 0; lane < 32; ++lane) {
                unsigned r = first + lane;
                uint8_t codes[16];
                float scale = 0;
                if (r >= rows) {
                    memset(codes, kind == 2 ? 0x88 : 0, sizeof(codes));
                } else {
                    unsigned start = g * group;
                    const uint8_t *block = src + ((size_t)r * blocks + start / block_values) * block_bytes;
                    if (kind == 2) {
                        memcpy(codes, block + 2, sizeof(codes));
                        scale = half_scale(block);
                    } else {
                        unsigned offset = start % 256;
                        scale = half_scale(block + 208) * (int8_t)block[192 + offset / 16];
                        for (unsigned k = 0; k < group; ++k) {
                            unsigned j = offset + k;
                            unsigned low = block[(j / 128) * 64 + j % 64] >> (4 * ((j / 64) % 2));
                            unsigned high = block[128 + (j / 128) * 32 + j % 32] >> (2 * ((j / 32) % 4));
                            codes[k] = (uint8_t)((int)((low & 15) | ((high & 3) << 4)) - 32);
                        }
                    }
                }
                for (unsigned k = 0; k < code_bytes; k += 4)
                    memcpy(tile + (k / 4 * 32 + lane) * 4, codes + k, 4);
                memcpy(tile + code_bytes * 32 + lane * sizeof(float), &scale, sizeof(float));
            }
        }
    }
    return 0;
}
