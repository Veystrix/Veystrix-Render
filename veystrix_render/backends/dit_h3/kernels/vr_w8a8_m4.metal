// Copyright 2026 Vardhanapu Kiran Vincent
// SPDX-License-Identifier: Apache-2.0
//
// Veystrix-Render M4-native high-occupancy W8A8 SIMD-group Metal GEMM kernel (v2).
// Single-buffered 10.2 KB threadgroup tiles enable 2-3 concurrent threadgroups per M4 core,
// with 128-bit coalesced int8 loads and branch-free simdgroup_float8x8 MMA accumulation.

constexpr int STRIDE = BK + 8;
constexpr int HALF_M = BM / 2;
constexpr int HALF_N = BN / 2;
constexpr int TM = HALF_M / 8;
constexpr int TN = HALF_N / 8;

const int M = x_shape[0];
const int K = x_shape[1];
const int N = w_shape[0];

const int block_m = int(threadgroup_position_in_grid.y) * BM;
const int block_n = int(threadgroup_position_in_grid.x) * BN;
const int tid = int(thread_position_in_threadgroup.x);
const int sg_id = tid >> 5;
const int lane = tid & 31;

const int sg_m = (sg_id >> 1) * HALF_M;
const int sg_n = (sg_id & 1) * HALF_N;

// Single-buffered bank-conflict-free tiles: 10.2 KB for (64,64,32) -> 3x M4 occupancy!
threadgroup half tile_a[BM * STRIDE];
threadgroup half tile_b[BN * STRIDE];

simdgroup_float8x8 acc[TM][TN];
#pragma unroll
for (int a = 0; a < TM; ++a) {
    #pragma unroll
    for (int b = 0; b < TN; ++b) {
        acc[a][b] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
}

// 16 int8s (128 bits) loaded per iteration per thread.
constexpr int K_VECS16 = BK / 16;
const int a_vecs = BM * K_VECS16;
const int b_vecs = BN * K_VECS16;

for (int k0 = 0; k0 < K; k0 += BK) {
    for (int idx = tid; idx < a_vecs; idx += 128) {
        const int r = idx / K_VECS16;
        const int c = (idx % K_VECS16) * 16;
        const int gm = block_m + r;
        threadgroup half4* dst = (threadgroup half4*)(tile_a + r * STRIDE + c);
        if (gm < M && (k0 + c + 15) < K) {
            device const packed_char4* src = (device const packed_char4*)(x + gm * K + k0 + c);
            dst[0] = half4(src[0]);
            dst[1] = half4(src[1]);
            dst[2] = half4(src[2]);
            dst[3] = half4(src[3]);
        } else {
            dst[0] = half4(0);
            dst[1] = half4(0);
            dst[2] = half4(0);
            dst[3] = half4(0);
        }
    }

    for (int idx = tid; idx < b_vecs; idx += 128) {
        const int r = idx / K_VECS16;
        const int c = (idx % K_VECS16) * 16;
        const int gn = block_n + r;
        threadgroup half4* dst = (threadgroup half4*)(tile_b + r * STRIDE + c);
        if (gn < N && (k0 + c + 15) < K) {
            device const packed_char4* src = (device const packed_char4*)(w + gn * K + k0 + c);
            dst[0] = half4(src[0]);
            dst[1] = half4(src[1]);
            dst[2] = half4(src[2]);
            dst[3] = half4(src[3]);
        } else {
            dst[0] = half4(0);
            dst[1] = half4(0);
            dst[2] = half4(0);
            dst[3] = half4(0);
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma unroll
    for (int kk = 0; kk < BK; kk += 8) {
        simdgroup_half8x8 frag_a[TM];
        simdgroup_half8x8 frag_b[TN];
        #pragma unroll
        for (int a = 0; a < TM; ++a) {
            simdgroup_load(frag_a[a], tile_a + (sg_m + a * 8) * STRIDE + kk, STRIDE);
        }
        #pragma unroll
        for (int b = 0; b < TN; ++b) {
            simdgroup_load(frag_b[b], tile_b + (sg_n + b * 8) * STRIDE + kk, STRIDE, ulong2(0), true);
        }
        #pragma unroll
        for (int a = 0; a < TM; ++a) {
            #pragma unroll
            for (int b = 0; b < TN; ++b) {
                simdgroup_multiply_accumulate(acc[a][b], frag_a[a], frag_b[b], acc[a][b]);
            }
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
}

// Fused dequantization epilogue directly from Apple SIMD matrix lane layout.
const int lane_m = ((lane >> 2) & 4) + ((lane >> 1) & 3);
const int lane_n = ((lane >> 1) & 4) + ((lane & 1) << 1);
const int out_m0 = block_m + sg_m + lane_m;
const int out_n0 = block_n + sg_n + lane_n;

#pragma unroll
for (int a = 0; a < TM; ++a) {
    const int gm = out_m0 + a * 8;
    if (gm < M) {
        const float rs = row_scale[gm];
        #pragma unroll
        for (int b = 0; b < TN; ++b) {
            const int gn = out_n0 + b * 8;
            if (gn < N) {
                const float v0 = acc[a][b].thread_elements()[0];
                y[gm * N + gn] = T(v0 * rs * col_scale[gn]);
                if (gn + 1 < N) {
                    const float v1 = acc[a][b].thread_elements()[1];
                    y[gm * N + gn + 1] = T(v1 * rs * col_scale[gn + 1]);
                }
            }
        }
    }
}
