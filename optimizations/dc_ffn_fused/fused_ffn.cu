// dc_ffn_fused: the glue around the two expert GEMMs on the ping-pong FFN.
//
// silu_mul_quant_kernel replaces vLLM's silu_and_mul + per-token int8 quant
// (two launches, a bf16 round trip through HBM) with one pass; silu_mul_kernel
// is the bf16 version (activation only). Both skip the rows of top-k slots
// whose expert is not on this GPU (local id -1): the GEMMs never read or write
// those rows, and they are about half of all rows on 2 FFNs.
//
// return_sum_kernel replaces cache3.zero_() + moe_sum + dc_mailbox return_kernel:
// it sums each row's local top-k slots of the w2 GEMM output (router weight
// already applied there) in fp32 and writes the bf16 row straight into the
// Attention rank's return region, with the same rows/count protocol as
// return_kernel. Non-local slots are skipped by id, so cache3 needs no zeroing.
#include <cuda_bf16.h>
#include <cassert>
#include <cstdint>

using B = __nv_bfloat16;
using U = uint64_t;

__device__ __forceinline__ float silu(float x) { return x / (1.f + expf(-x)); }
// As vLLM's act_and_mul: silu rounded to bf16, times up, rounded to bf16.
__device__ __forceinline__ float act(B g, B u) {
    float a = __bfloat162float(__float2bfloat16(silu(__bfloat162float(g))));
    return __bfloat162float(__float2bfloat16(a * __bfloat162float(u)));
}

// in: [R, 2*I] bf16 (gate | up), ids: [R] int32 local expert id per row (R = M*k)
// out: q [R, I] int8, scale [R] fp32. One CTA per row, one 16 B vector per
// thread (blockDim = I/8 rounded up to a warp). Rows of non-local slots exit.
__global__ void silu_mul_quant_kernel(const B* in, const int* ids, int8_t* q, float* scale,
                                          U I) {
    U r = blockIdx.x;
    if (ids[r] < 0) return;
    U c = threadIdx.x, vecs = I / 8;
    float v[8];
    float amax = 0.f;
    if (c < vecs) {
        uint4 g4 = reinterpret_cast<const uint4*>(in + r * 2 * I)[c];
        uint4 u4 = reinterpret_cast<const uint4*>(in + r * 2 * I + I)[c];
        const B* g = reinterpret_cast<const B*>(&g4);
        const B* u = reinterpret_cast<const B*>(&u4);
#pragma unroll
        for (int e = 0; e < 8; ++e) { v[e] = act(g[e], u[e]); amax = fmaxf(amax, fabsf(v[e])); }
    }
    __shared__ float wm[32];
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, o));
    if ((threadIdx.x & 31) == 0) wm[threadIdx.x >> 5] = amax;
    __syncthreads();
    amax = 0.f;
    for (U w = 0; w < blockDim.x / 32; ++w) amax = fmaxf(amax, wm[w]);
    float inv = amax > 0.f ? 127.f / amax : 0.f;
    if (threadIdx.x == 0) scale[r] = amax / 127.f;
    if (c < vecs) {
        uint2 packed;
        int8_t* b = reinterpret_cast<int8_t*>(&packed);
#pragma unroll
        for (int e = 0; e < 8; ++e)
            b[e] = static_cast<int8_t>(fminf(fmaxf(rintf(v[e] * inv), -128.f), 127.f));
        reinterpret_cast<uint2*>(q + r * I)[c] = packed;
    }
}

// bf16 experts: in [R, 2*I] -> out [R, I] bf16, local rows only, as vLLM's
// silu_and_mul writes them. One CTA per row, one 16 B vector per thread.
__global__ void silu_mul_kernel(const B* in, const int* ids, B* out, U I) {
    U r = blockIdx.x;
    if (ids[r] < 0) return;
    U c = threadIdx.x;
    if (c >= I / 8) return;
    uint4 g4 = reinterpret_cast<const uint4*>(in + r * 2 * I)[c];
    uint4 u4 = reinterpret_cast<const uint4*>(in + r * 2 * I + I)[c];
    const B* g = reinterpret_cast<const B*>(&g4);
    const B* u = reinterpret_cast<const B*>(&u4);
    uint4 o4;
    B* o = reinterpret_cast<B*>(&o4);
#pragma unroll
    for (int e = 0; e < 8; ++e) o[e] = __float2bfloat16(act(g[e], u[e]));
    reinterpret_cast<uint4*>(out + r * I)[c] = o4;
}

// partials: [bound, k, h] bf16; ids: [bound, k] int32 local ids (-1 = not here).
// Rows [0, count) go to the destination; row 0 also publishes count.
__global__ void return_sum_kernel(const B* partials, const int* ids, U k, const int* rows,
                                  const U* count_ptr, B* d_hidden, int* d_rows, U* d_count,
                                  U bound, U h) {
    U row = blockIdx.x;
    U count = *count_ptr;
    assert(count <= bound);
    if (row == 0 && threadIdx.x == 0) { *d_count = count; __threadfence_system(); }
    if (row >= count) return;
    if (threadIdx.x == 0) d_rows[row] = rows[row];
    constexpr U V = sizeof(uint4) / sizeof(B);  // 8 bf16 per vector
    const int* rid = ids + row * k;
    for (U c = threadIdx.x; c < h / V; c += blockDim.x) {
        float acc[V] = {};
        for (U j = 0; j < k; ++j) {
            if (rid[j] < 0) continue;
            uint4 raw = reinterpret_cast<const uint4*>(partials + (row * k + j) * h)[c];
            const B* x = reinterpret_cast<const B*>(&raw);
#pragma unroll
            for (U e = 0; e < V; ++e) acc[e] += __bfloat162float(x[e]);
        }
        uint4 out;
        B* o = reinterpret_cast<B*>(&out);
#pragma unroll
        for (U e = 0; e < V; ++e) o[e] = __float2bfloat16(acc[e]);
        reinterpret_cast<uint4*>(d_hidden + row * h)[c] = out;
    }
    // One system fence per CTA: the barrier orders every thread's row writes
    // before thread 0's (cumulative) fence, as cooperative-groups grid sync
    // does. Per-thread fences (dc_mailbox return_kernel) measured slower here.
    __syncthreads();
    if (threadIdx.x == 0) __threadfence_system();
}

#define STREAM reinterpret_cast<cudaStream_t>(stream)
extern "C" {
const char* ff_error(int e) { return cudaGetErrorString(static_cast<cudaError_t>(e)); }

int ff_silu_mul_quant(U in, U ids, U q, U scale, U rows, U I, U stream) {
    if (!rows) return 0;
    U threads = (I / 8 + 31) / 32 * 32;
    if (I % 8 || threads > 1024) return static_cast<int>(cudaErrorInvalidValue);
    silu_mul_quant_kernel<<<rows, threads, 0, STREAM>>>(
        reinterpret_cast<const B*>(in), reinterpret_cast<const int*>(ids),
        reinterpret_cast<int8_t*>(q), reinterpret_cast<float*>(scale), I);
    return cudaGetLastError();
}

int ff_silu_mul(U in, U ids, U out, U rows, U I, U stream) {
    if (!rows) return 0;
    U threads = (I / 8 + 31) / 32 * 32;
    if (I % 8 || threads > 1024) return static_cast<int>(cudaErrorInvalidValue);
    silu_mul_kernel<<<rows, threads, 0, STREAM>>>(
        reinterpret_cast<const B*>(in), reinterpret_cast<const int*>(ids),
        reinterpret_cast<B*>(out), I);
    return cudaGetLastError();
}

int ff_return_sum(U partials, U ids, U k, U rows, U count, U d_hidden, U d_rows, U d_count,
                  U bound, U h, U stream) {
    if (h % 8) return static_cast<int>(cudaErrorInvalidValue);
    if (bound)
        return_sum_kernel<<<bound, 256, 0, STREAM>>>(
            reinterpret_cast<const B*>(partials), reinterpret_cast<const int*>(ids), k,
            reinterpret_cast<const int*>(rows), reinterpret_cast<const U*>(count),
            reinterpret_cast<B*>(d_hidden), reinterpret_cast<int*>(d_rows),
            reinterpret_cast<U*>(d_count), bound, h);
    return cudaGetLastError();
}
}
