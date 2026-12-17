#pragma once
#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include "bonsai-layout.h"

// 128 trits: 16-byte negative mask, 16-byte nonzero mask, FP16 group scale.
static inline int bonsai_pack_block(uint8_t *block) {
    uint32_t neg[4] = {0}, nz[4] = {0};
    uint8_t raw[34];
    memcpy(raw, block, 34);
    for (int i = 0; i < 128; ++i) {
        const unsigned q = (raw[2 + i/4] >> (2*(i%4))) & 3;
        if (q == 3) return -1;
        if (q != 1) nz[i/32] |= 1u << (i%32);
        if (q == 0) neg[i/32] |= 1u << (i%32);
    }
    memcpy(block, neg, 16);
    memcpy(block + 16, nz, 16);
    memcpy(block + 32, raw, 2);
    return 0;
}

static inline size_t bonsai_tiled_size(size_t rows, size_t cols) {
    return ((rows+31)/32)*(cols/128)*1088;
}

static inline int bonsai_tile_weights(const uint8_t *raw, uint8_t *tiled, size_t rows, size_t cols) {
    const size_t blocks = cols/128;
    memset(tiled,0,bonsai_tiled_size(rows,cols));
    for (size_t r = 0; r < rows; ++r) for (size_t b = 0; b < blocks; ++b) {
        const uint8_t *src = raw + (r*blocks+b)*34;
        uint8_t *dst = tiled + ((r/32)*blocks+b)*1088;
        memcpy(dst+1024+(r%32)*2,src,2);
        for (size_t q = 0; q < 32; ++q) {
            uint8_t code = src[2+q];
            if (code & (code>>1) & 0x55) return -1;
            dst[q*32+(r%32)] = code;
        }
    }
    return 0;
}

static inline void bonsai_untile_block(const uint8_t *tiled, uint8_t *raw, size_t row, size_t b, size_t cols) {
    const uint8_t *src = tiled + ((row/32)*(cols/128)+b)*1088;
    memcpy(raw,src+1024+(row%32)*2,2);
    for (size_t q = 0; q < 32; ++q) raw[2+q] = src[q*32+(row%32)];
}

static inline size_t bonsai_tl2_size(size_t rows, size_t cols) { return ((rows+127)/128)*(cols/128)*4352; }
static inline size_t bonsai_tl2_lane(size_t row) { return (row%64)*2+(row%128)/64; }
static inline int bonsai_tl2_weights(const uint8_t *raw, uint8_t *tiled, size_t rows, size_t cols) {
    const size_t blocks = cols/128;
    memset(tiled,0,bonsai_tl2_size(rows,cols));
    for (size_t r = 0; r < rows; ++r) for (size_t b = 0; b < blocks; ++b) {
        const uint8_t *src = raw + (r*blocks+b)*34;
        uint8_t *dst = tiled + ((r/128)*blocks+b)*4352;
        memcpy(dst+4096+(r%128)*2,src,2);
        for (size_t q = 0; q < 32; ++q) {
            const uint8_t code = src[2+q];
            if (code & (code>>1) & 0x55) return -1;
            dst[q*128+bonsai_tl2_lane(r)] = code;
        }
    }
    return 0;
}
static inline void bonsai_tl2_block(const uint8_t *tiled, uint8_t *raw, size_t row, size_t b, size_t cols) {
    const uint8_t *src = tiled + ((row/128)*(cols/128)+b)*4352;
    memcpy(raw,src+4096+(row%128)*2,2);
    for (size_t q = 0; q < 32; ++q) raw[2+q] = src[q*128+bonsai_tl2_lane(row)];
}

static inline size_t bonsai_native_size(size_t rows,size_t cols) {
    return ((rows+127)/128)*(cols/128)*(bonsai_use_b5(rows)?BONSAI_B5_TILE:4352);
}

static inline int bonsai_native_weights(const uint8_t *raw,uint8_t *packed,size_t rows,size_t cols) {
    if(!bonsai_use_b5(rows)) return bonsai_tl2_weights(raw,packed,rows,cols);
    const size_t blocks=cols/128;
    memset(packed,0,bonsai_native_size(rows,cols));
    for(size_t r=0;r<rows;++r) for(size_t b=0;b<blocks;++b) {
        const uint8_t *src=raw+(r*blocks+b)*34;
        uint8_t *dst=packed+((r/128)*blocks+b)*BONSAI_B5_TILE;
        memcpy(dst+BONSAI_B5_CODES+(r%128)*2,src,2);
        for(unsigned g=0;g<26;++g) {
            unsigned value=0,power=1;
            for(unsigned j=0;j<5;++j) {
                const unsigned k=g*5+j;
                const unsigned trit=k<128 ? (src[2+k/4]>>((k%4)*2))&3 : 1;
                if(trit==3) return -1;
                value+=trit*power;power*=3;
            }
            dst[g*128+bonsai_tl2_lane(r)]=value;
        }
    }
    return 0;
}

static inline void bonsai_native_block(const uint8_t *packed,uint8_t *raw,size_t row,size_t b,size_t rows,size_t cols) {
    if(!bonsai_use_b5(rows)) {bonsai_tl2_block(packed,raw,row,b,cols);return;}
    const uint8_t *src=packed+((row/128)*(cols/128)+b)*BONSAI_B5_TILE;
    memcpy(raw,src+BONSAI_B5_CODES+(row%128)*2,2);
    memset(raw+2,0,32);
    for(unsigned g=0;g<26;++g) {
        unsigned value=src[g*128+bonsai_tl2_lane(row)];
        for(unsigned j=0;j<5 && g*5+j<128;++j) {
            const unsigned k=g*5+j;
            raw[2+k/4]|=(value%3)<<((k%4)*2);value/=3;
        }
    }
}

static inline void bonsai_unpack_block(const uint8_t *block, uint8_t *raw) {
    uint32_t neg[4], nz[4];
    memcpy(neg, block, 16);
    memcpy(nz, block + 16, 16);
    memcpy(raw, block + 32, 2);
    memset(raw + 2, 0, 32);
    for (int i = 0; i < 128; ++i) {
        const uint32_t bit = 1u << (i%32);
        const unsigned q = !(nz[i/32] & bit) ? 1 : (neg[i/32] & bit) ? 0 : 2;
        raw[2 + i/4] |= q << (2*(i%4));
    }
}
