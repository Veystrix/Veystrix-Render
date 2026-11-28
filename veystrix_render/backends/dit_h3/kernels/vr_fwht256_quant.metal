// Copyright 2026 Vardhanapu Kiran Vincent
// SPDX-License-Identifier: Apache-2.0
//
// Veystrix-Render fused Sylvester FWHT-256 + dynamic per-row INT8 quantization kernel (v2).
// Uses register-level simd_shuffle_xor for the first 5 stages (step 1..16) with zero barriers,
// and only 1 KB shared memory for the final 3 cross-simdgroup stages (step 32, 64, 128).

const int M = x_shape[0];
const int K = x_shape[1];
const int row = int(threadgroup_position_in_grid.x);
const int tid = int(thread_position_in_threadgroup.x);
if (row >= M) return;

const int n_blocks = K >> 8;  // K / 256
const int row_off = row * K;

threadgroup float smem[256];
threadgroup float warp_max[8];

// Pass 1: find exact per-row max(|FWHT256(x)|) with zero temp global writes.
float local_max = 0.0f;
for (int blk = 0; blk < n_blocks; ++blk) {
    float v = float(x[row_off + (blk << 8) + tid]);

    // Stages 0..4 (step 1, 2, 4, 8, 16): pure register simd_shuffle_xor, zero barriers!
    #pragma unroll
    for (int step = 1; step < 32; step <<= 1) {
        const float p = simd_shuffle_xor(v, ushort(step));
        v = ((tid & step) == 0) ? (v + p) : (p - v);
    }

    // Stages 5..7 (step 32, 64, 128): cross-simdgroup via 1 KB shared memory.
    smem[tid] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (int step = 32; step < 256; step <<= 1) {
        const int partner = tid ^ step;
        const float a = smem[tid];
        const float b = smem[partner];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        smem[tid] = ((tid & step) == 0) ? (a + b) : (b - a);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    local_max = max(local_max, abs(smem[tid] * 0.0625f));
}

// Reduce local_max across 256 threads via simd_max + 8-element shared reduction.
float sm = simd_max(local_max);
if ((tid & 31) == 0) {
    warp_max[tid >> 5] = sm;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
float rmax = (tid < 8) ? warp_max[tid] : 0.0f;
rmax = simd_max(rmax);
if (tid == 0) {
    warp_max[0] = max(rmax / 127.0f, 1e-20f);
    row_scale[row] = warp_max[0];
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const float inv_scale = 1.0f / warp_max[0];

// Pass 2: run FWHT-256 from L2 cache and write quantized int8 directly.
for (int blk = 0; blk < n_blocks; ++blk) {
    float v = float(x[row_off + (blk << 8) + tid]);

    #pragma unroll
    for (int step = 1; step < 32; step <<= 1) {
        const float p = simd_shuffle_xor(v, ushort(step));
        v = ((tid & step) == 0) ? (v + p) : (p - v);
    }

    smem[tid] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (int step = 32; step < 256; step <<= 1) {
        const int partner = tid ^ step;
        const float a = smem[tid];
        const float b = smem[partner];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        smem[tid] = ((tid & step) == 0) ? (a + b) : (b - a);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float q = rint(clamp((smem[tid] * 0.0625f) * inv_scale, -127.0f, 127.0f));
    xq[row_off + (blk << 8) + tid] = char(int(q));
}
