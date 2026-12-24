// Added in this fork (2026-12-25). Licensed under the Apache License, Version 2.0,
// like the rest of SeedVR (see LICENSE).
//
// The convolutions of conv.py for one frame:
//
//   OUT[y, x, n] = BIAS[n] (+ RESIDUAL[y, x, n]) + the sum over the FRAMES frames and 3x3 pixels
//                  of the C products pixel * weight
//
// In INT8 the products of 128 channels are summed in INT32, and the sum times the pixel's and the
// weights' scales is added up in FP32. With HALF pixels and weights are FP16 without scales, and
// so are the sums of 64 channels.
//
// With UP every pixel makes 2x2 pixels of the output, each from 2x2 pixels of the input and
// with weights of its own.
//
// Why not Triton: a program there gathers its input pixels again for each position of the
// kernel. Here a block keeps a tile of 18x18 pixels of a frame, 128 bytes of each, in shared
// memory and takes all 3x3 positions from it. There is one block per SM, which goes through many
// tiles; while it multiplies, what the next step needs is on its way from GPU memory.
//
// What costs time is not the other instructions but the tensor cores' waiting for them. So a
// step's work stands between its products: the matrices of the next 32 bytes are loaded as
// soon as the last product that reads a register is under way, and the sums are added up while
// the products of other pixels run.
//
// The build gives KERNEL (the name), C and N (channels in and out), FRAMES, BN (output channels
// per tile: 64, or 16 for the last layer), MT and NT (16-pixel lines and groups of 8 channels
// per warp), UP, ADD, HALF, and ATYPE ("u8" or "s8", the pixels' type in INT8).

#if UP
#define REACH 2                           // the kernel's size, each way
#define PARTS 4                           // pixels of the output for each of the input
#else
#define REACH 3
#define PARTS 1
#endif
#define POSITIONS (REACH * REACH)
#define TILE 16                           // pixels, each way
#define LINE (TILE + REACH - 1)           // of a tile's input pixels
#define ROWS (LINE * LINE)
#define SCALE_LINE (TILE + 2)             // the scales come in pairs
#if HALF
#define PIXEL (2 * C)                     // bytes
#define SUM 2                             // registers of 16x8 products' sums over four lanes
#define STEP_BYTES (BN * DEPTH)           // weights
#else
#define PIXEL C
#define SUM 4
#define STEP_BYTES (BN * DEPTH + 4 * BN)  // weights and their scales
#endif
#define DEPTH 128                         // bytes of a pixel in shared memory at a time
#define PIECES (DEPTH / 16)               // 16 bytes each, what a thread copies at once
#define CHUNKS (PIXEL / DEPTH)
#define TURNS (FRAMES * CHUNKS)           // tiles of input pixels for a tile of the output
#define STEPS (POSITIONS * TURNS)
#define PASSES (PARTS * N / BN)
#define WARPS_M (TILE * TILE / 16 / MT)
#define WARPS_N (BN / (8 * NT))
#define THREADS (32 * WARPS_M * WARPS_N)
#define MAGIC 12582912.f                  // 1.5 * 2^23
#define MAGIC_BITS 0x4B400000
#define INLINE __device__ __forceinline__
#define UNROLL _Pragma("unroll")

INLINE unsigned shared_address(const void* p) {
    unsigned address;
    asm volatile("{ .reg .u64 a; cvta.to.shared.u64 a, %1; cvt.u32.u64 %0, a; }" : "=r"(address) : "l"(p));
    return address;
}

// Where a row's 16-byte piece lies: the rows that one ldmatrix reads must be in different banks.
INLINE unsigned place(int row, int piece) { return row * DEPTH + ((piece ^ (row & 7)) << 4); }

INLINE void copy16(unsigned to, const void* from) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(to), "l"(from));
}

INLINE void copy4(unsigned to, const void* from) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" :: "r"(to), "l"(from));
}

INLINE void load_matrix(unsigned address, unsigned* r) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(address));
}

// Sums of 16x8 products of 32 bytes. In INT8 the first ones of a step start from the bits of the
// FP32 number MAGIC: adding an integer below 2^22 to them gives the bits of MAGIC + integer, so
// the sum needs no conversion. (128 channels stay below 2^22: 128 * 255 * 127.)
INLINE void multiply(int* sum, const unsigned* a, const unsigned* b, bool first) {
#if HALF  // pairs of FP16
    if (first) sum[0] = sum[1] = 0;
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
                 "{%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
                 : "+r"(sum[0]), "+r"(sum[1])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#else
    if (first)
        asm volatile("mma.sync.aligned.m16n8k32.row.col.s32." ATYPE ".s8.s32 "
                     "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};"
                     : "=r"(sum[0]), "=r"(sum[1]), "=r"(sum[2]), "=r"(sum[3])
                     : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(MAGIC_BITS));
    else
        asm volatile("mma.sync.aligned.m16n8k32.row.col.s32." ATYPE ".s8.s32 "
                     "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                     : "+r"(sum[0]), "+r"(sum[1]), "+r"(sum[2]), "+r"(sum[3])
                     : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#endif
}

INLINE float from_half(unsigned short v) {
    float r;
    asm volatile("cvt.f32.f16 %0, %1;" : "=f"(r) : "h"(v));
    return r;
}

INLINE unsigned half_pair(float low, float high) {
    unsigned r;
    asm volatile("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(high), "f"(low));
    return r;
}

INLINE float sum_of_groups(float v) {  // over the eight groups of four lanes
    UNROLL for (int d = 4; d < 32; d *= 2) v += __shfl_xor_sync(0xFFFFFFFFu, v, d);
    return v;
}

// P0, P1 (and P2) [H + 2, STRIDE, PIXEL]: the last frames, from the oldest, with a border of one
// pixel; S0, S1, S2 [CHUNKS, H + 2, STRIDE]: their scales, FP16.
// WEIGHTS [PASSES, STEPS, STEP_BYTES], in the order of use, each row's pieces as place() puts
// them. BIAS [N]; with UP [4 parts, 4, N], by the edges of the frame the pixel lies at.
// MOMENTS [2, tiles * PARTS * WARPS_M, N]: sums of the output's values and of their squares.
extern "C" __global__ void __launch_bounds__(THREADS)
KERNEL(const char* __restrict__ P0, const char* __restrict__ P1, const char* __restrict__ P2,
         const unsigned short* __restrict__ S0, const unsigned short* __restrict__ S1,
         const unsigned short* __restrict__ S2,
         const char* __restrict__ WEIGHTS, const float* __restrict__ BIAS, const unsigned* __restrict__ RESIDUAL,
         unsigned* __restrict__ OUT, float* __restrict__ MOMENTS, int H, int W, int tiles, int per_block) {
    extern __shared__ __align__(128) char shared[];
    char* pixels = shared;                                                     // [2][ROWS][DEPTH]
    char* weights = pixels + 2 * ROWS * DEPTH;                                 // [2][BN][DEPTH]
    float* weight_scales = (float*)(weights + 2 * BN * DEPTH);                 // [2][BN]
    unsigned short* scales = (unsigned short*)(weight_scales + 2 * BN);        // [2][LINE][SCALE_LINE]
    const unsigned pixels_at = shared_address(pixels), weights_at = shared_address(weights);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int warp_m = warp / WARPS_N, warp_n = warp % WARPS_N;
    const int tiles_x = (W + TILE - 1) / TILE;
    const int STRIDE = (W + 3) & ~1, FRAME = (H + 2) * STRIDE;
    // An item is a tile of the output pixels and BN of its channels.
    int item = blockIdx.x * per_block;
    const int end = min(item + per_block, tiles * PASSES);
    if (item >= end) return;

    auto locate = [&](int i, int& top, int& left, int& pass) {
        const int tile = i / PASSES;
        pass = i % PASSES; top = tile / tiles_x * TILE; left = tile % tiles_x * TILE;
    };
#if UP
    #define DOWN(pass) ((pass) / (N / BN) / 2)   // which of the 2x2 output pixels
    #define RIGHT(pass) ((pass) / (N / BN) % 2)
#else
    #define DOWN(pass) 0
    #define RIGHT(pass) 0
#endif
    // The input pixels of a turn, whose tile starts at a line and a column of the bordered frame.
    struct Turn {
        const char* pixels;
        const unsigned short* scales;
        int lines, columns;  // inside the frame, from the tile's corner on
    };
    auto turn_at = [&](int turn, int top, int left, int pass) {
        const int frame = turn / CHUNKS;
        const size_t chunk = turn % CHUNKS, corner = (top + DOWN(pass)) * STRIDE + left;
        return Turn{(frame == 0 ? P0 : frame == 1 ? P1 : P2) + (corner + RIGHT(pass)) * PIXEL + chunk * DEPTH,
                    (frame == 0 ? S0 : frame == 1 ? S1 : S2) + chunk * FRAME + corner,
                    H + 2 - top - DOWN(pass), STRIDE - left - RIGHT(pass)};
    };
    // Start copying some of them: two lines of 16 pixels at a time, and then the right border.
    const int piece = tid & 7;
    auto load_pixels = [&](const Turn& turn, int half, int dy, int dx, bool on) {
        if (on && dy < LINE && dy < turn.lines && dx < turn.columns) {
            const int row = dy * LINE + dx;
            copy16(pixels_at + half * (ROWS * DEPTH) + place(row, piece),
                   turn.pixels + (size_t)(unsigned)(dy * STRIDE + dx) * PIXEL + piece * 16);
            if (!HALF && piece == 0 && !(dx & 1))  // two scales
                copy4(shared_address(scales) + ((half * LINE + dy) * SCALE_LINE + dx) * 2,
                      turn.scales + dy * STRIDE + dx);
        }
    };
    auto load_lines = [&](const Turn& turn, int half, int round, bool on) {
        load_pixels(turn, half, 2 * round + (tid >> 7), tid >> 3 & 15, on);
    };
    auto load_border = [&](const Turn& turn, int half, int round, bool on) {
        const int i = round * 32 + (tid >> 3);
        load_pixels(turn, half, i / (REACH - 1), 16 + i % (REACH - 1), on);
    };
    auto load_weights = [&](const char* from, int half, bool on) {
        const unsigned to = weights_at + half * (BN * DEPTH) + tid * 16;
#if BN * PIECES < THREADS
        if (on && tid < BN * PIECES) copy16(to, from);
#else
        UNROLL for (int i = 0; i < BN * PIECES / THREADS; ++i)
            if (on) copy16(to + i * THREADS * 16, from + i * THREADS * 16);
#endif
        if (!HALF && on && tid < BN / 4)
            copy16(shared_address(weight_scales) + half * BN * 4 + tid * 16, from + BN * DEPTH);
    };

    int top, left, pass, next_top, next_left, next_pass;
    locate(item, next_top, next_left, next_pass);
    int half_p = 0, half_w = 0;  // which half of the shared memory the products read
    Turn next = turn_at(0, next_top, next_left, next_pass);
    for (int round = 0; round < 9; ++round) load_lines(next, 0, round, true);
    for (int round = 0; round < 2; ++round) load_border(next, 0, round, true);
    load_weights(WEIGHTS + (size_t)(next_pass * STEPS) * STEP_BYTES + tid * 16, 0, true);
    asm volatile("cp.async.commit_group;");
    asm volatile("cp.async.commit_group;");

    const unsigned my_weights = place(warp_n * 8 * NT + (lane & 7) + (lane >> 4) * 8, (lane >> 3) & 1);
    float total[MT][NT][4], scale[MT][2], weight_scale[NT][2], offset[NT][2];
    int sum[MT][NT][SUM];  // pairs of FP16, or the bits of MAGIC + the sum
    UNROLL for (int m = 0; m < MT; ++m) UNROLL for (int n = 0; n < NT; ++n)
        UNROLL for (int i = 0; i < SUM; ++i) sum[m][n][i] = 0;
    auto accumulate = [&](int m) {
        UNROLL for (int n = 0; n < NT; ++n) UNROLL for (int i = 0; i < 4; ++i) {
            float& to = total[m][n][i];
#if HALF
            to += from_half((unsigned)sum[m][n][i / 2] >> (i & 1) * 16);
#else
            const float v = __int_as_float(sum[m][n][i]);
            to = fmaf(fmaf(v, weight_scale[n][i & 1], offset[n][i & 1]), scale[m][i / 2], to);
#endif
        }
    };
    for (; item < end; ++item) {
        top = next_top; left = next_left; pass = next_pass;
        const bool more = item + 1 < end;
        if (more) locate(item + 1, next_top, next_left, next_pass);
        const int channel = pass % (N / BN) * BN + warp_n * 8 * NT + (lane & 3) * 2;  // the first the lane computes
        UNROLL for (int m = 0; m < MT; ++m) UNROLL for (int n = 0; n < NT; ++n)
            UNROLL for (int i = 0; i < 4; ++i) total[m][n][i] = 0.f;
        // With these the first step adds 0 for the step before it. (The old scales could be
        // anything where the tile ends beyond the frame.)
        UNROLL for (int n = 0; n < NT; ++n) {
            UNROLL for (int i = 0; i < 2; ++i) weight_scale[n][i] = offset[n][i] = 0.f;
            if (HALF) UNROLL for (int i = 0; i < SUM; ++i) sum[MT - 1][n][i] = 0;
        }
        UNROLL for (int i = 0; i < 2; ++i) scale[MT - 1][i] = 0.f;
        const char* next_weights = WEIGHTS + (size_t)(pass * STEPS + 1) * STEP_BYTES + tid * 16;
        for (int k = 0; k < TURNS; ++k) {
            const bool inside = k + 1 < TURNS, load = inside || more;
            next = inside ? turn_at(k + 1, top, left, pass)
                          : turn_at(0, next_top, next_left, next_pass);
            _Pragma("unroll 1")
            for (int p = 0; p < POSITIONS; ++p) {
                asm volatile("cp.async.wait_group 1;");  // all but the pixels of the next turn
                __syncthreads();
                const int step = k * POSITIONS + p, shift = p / REACH * LINE + p % REACH;
                const unsigned pixels_now = pixels_at + half_p * (ROWS * DEPTH);
                const unsigned first_weights = weights_at + half_w * (BN * DEPTH) + my_weights;
                unsigned my_pixels[MT], a[MT][4], b[NT][2];
                UNROLL
                for (int m = 0; m < MT; ++m)
                    my_pixels[m] = pixels_now + place((warp_m * MT + m) * LINE + (lane & 15) + shift, lane >> 4);
                auto load_a = [&](int m, int part) { load_matrix(my_pixels[m] ^ (part << 5), a[m]); };
                auto load_b = [&](int q, int part) {
                    unsigned r[4];
                    load_matrix((first_weights ^ (part << 5)) + q * 16 * DEPTH, r);
                    b[2 * q][0] = r[0]; b[2 * q][1] = r[1]; b[2 * q + 1][0] = r[2]; b[2 * q + 1][1] = r[3];
                };
                UNROLL for (int m = 0; m < MT; ++m) load_a(m, 0);
                UNROLL for (int q = 0; q < NT / 2; ++q) load_b(q, 0);
                accumulate(MT - 1);  // of the step before
                if (step + 1 == STEPS)
                    next_weights = WEIGHTS + (size_t)(next_pass * STEPS) * STEP_BYTES + tid * 16;
                load_weights(next_weights, half_w ^ 1, step + 1 < STEPS || more);
                next_weights += STEP_BYTES;
                asm volatile("cp.async.commit_group;");
                UNROLL
                for (int part = 0; part < DEPTH / 32; ++part) {
                    UNROLL for (int m = 0; m < MT; ++m) {
                        UNROLL for (int n = 0; n < NT; ++n) {
                            multiply(sum[m][n], a[m], b[n], part == 0);
                            if (part + 1 < DEPTH / 32 && m == MT - 1 && n % 2) load_b(n / 2, part + 1);
                        }
                        if (part + 1 < DEPTH / 32) load_a(m, part + 1);
                        else if (m > 0) accumulate(m - 1);
                        if (m == 1) {
#if UP
                            if (part < 3) load_lines(next, half_p ^ 1, 3 * p + part, load && p < 3);
                            else load_border(next, half_p ^ 1, p, load && p < 1);
#else
                            if (part == 1 || part == 2) load_lines(next, half_p ^ 1, 2 * p + part - 1, load && p < 5);
                            if (part == 3) load_border(next, half_p ^ 1, p, load && p < 2);
#endif
                        }
                    }
                    if (!HALF && part == 1) {  // for the sums of this step
                        UNROLL
                        for (int n = 0; n < NT; ++n) {
                            const int row = (warp_n * NT + n) * 8 + (lane & 3) * 2;
                            const float2 v = *(const float2*)(weight_scales + half_w * BN + row);
                            weight_scale[n][0] = v.x; weight_scale[n][1] = v.y;
                            offset[n][0] = v.x * -MAGIC; offset[n][1] = v.y * -MAGIC;
                        }
                        UNROLL
                        for (int m = 0; m < MT; ++m) UNROLL for (int h = 0; h < 2; ++h) {
                            const int y = half_p * LINE + warp_m * MT + m + p / REACH;
                            const int x = p % REACH + RIGHT(pass) + h * 8 + (lane >> 2);
                            scale[m][h] = from_half(scales[y * SCALE_LINE + x]);
                        }
                    }
                }
                asm volatile("cp.async.commit_group;");
                half_w ^= 1;
            }
            half_p ^= 1;
        }
        accumulate(MT - 1);

#if ADD
        unsigned add[MT][2][NT];  // pairs of FP16
        UNROLL for (int m = 0; m < MT; ++m) UNROLL for (int h = 0; h < 2; ++h) {
            const int r = (warp_m * MT + m) * 16 + h * 8 + (lane >> 2);
            const int y = top + r / TILE, x = left + r % TILE;
            const unsigned* from = RESIDUAL + (size_t)(y * W + x) * (N / 2) + channel / 2;
            const bool valid = y < H && x < W;
            UNROLL for (int n = 0; n < NT; ++n) add[m][h][n] = valid ? from[n * 4] : 0;
        }
#endif
        float bias[NT][2], moment[NT][2][2];
        UNROLL
        for (int n = 0; n < NT; ++n) UNROLL for (int i = 0; i < 2; ++i) moment[n][i][0] = moment[n][i][1] = 0.f;
        auto load_bias = [&](const float* from) {
            UNROLL for (int n = 0; n < NT; ++n) {
                const float2 v = *(const float2*)(from + channel + n * 8);
                bias[n][0] = v.x; bias[n][1] = v.y;
            }
        };
#if UP
        const int part = pass / (N / BN);
#else
        load_bias(BIAS);
#endif
        UNROLL
        for (int m = 0; m < MT; ++m) UNROLL for (int h = 0; h < 2; ++h) {
            const int r = (warp_m * MT + m) * 16 + h * 8 + (lane >> 2);
            const int y = top + r / TILE, x = left + r % TILE;
            if (y < H && x < W) {
#if UP
                const size_t to_pixel = (size_t)(2 * y + part / 2) * (2 * W) + 2 * x + part % 2;
                unsigned* to = OUT + to_pixel * (N / 2) + channel / 2;
                const bool upper = y == (part / 2 ? H - 1 : 0), side = x == (part % 2 ? W - 1 : 0);
                load_bias(BIAS + (part * 4 + upper * 2 + side) * N);
#else
                unsigned* to = OUT + (size_t)(y * W + x) * (N / 2) + channel / 2;
#endif
                UNROLL
                for (int n = 0; n < NT; ++n) {
                    float v0 = total[m][n][h * 2] + bias[n][0];
                    float v1 = total[m][n][h * 2 + 1] + bias[n][1];
#if ADD
                    v0 += from_half(add[m][h][n] & 0xFFFF); v1 += from_half(add[m][h][n] >> 16);
#endif
                    to[n * 4] = half_pair(v0, v1);
                    moment[n][0][0] += v0; moment[n][1][0] += v1;
                    moment[n][0][1] = fmaf(v0, v0, moment[n][0][1]);
                    moment[n][1][1] = fmaf(v1, v1, moment[n][1][1]);
                }
            }
        }
        UNROLL
        for (int n = 0; n < NT; ++n) UNROLL for (int i = 0; i < 2; ++i) UNROLL for (int j = 0; j < 2; ++j) {
            const float v = sum_of_groups(moment[n][i][j]);
            const size_t row = (size_t)(j * tiles * PARTS + item / (N / BN)) * WARPS_M + warp_m;
            if (lane < 4) MOMENTS[row * N + channel + n * 8 + i] = v;
        }
    }
}
