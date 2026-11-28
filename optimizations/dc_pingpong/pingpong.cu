// dc_pingpong: single-peer versions of dc_mailbox's protocol kernels.
//
// dc_mailbox launches begin/publish/wait/ack with one CTA per peer, so the FFN
// waits for every Attention source before running experts. Ping-pong serves the
// sources one at a time (wait -> experts -> return -> ack per source), which
// needs the same kernels for one explicit peer `p`. Semantics, memory orders,
// pool layout and epochs are identical to mailbox.cu; only the peer index comes
// from an argument instead of blockIdx.x.
#include <cuda_runtime.h>
#include <cuda/atomic>
#include <cassert>
#include <cstdint>

using U = uint64_t;
using Atomic = cuda::atomic_ref<U, cuda::thread_scope_system>;

constexpr U LINE = 128;   // must match mailbox.cu

__device__ __forceinline__ U* line(U base, U index) {
    return reinterpret_cast<U*>(base + index*LINE);
}
__device__ void until(U* flag, U expected, U timeout) {
    U start = clock64();
    while (Atomic(*flag).load(cuda::memory_order_acquire) != expected) {
        if (clock64()-start > timeout) { asm volatile("trap;"); }
        __nanosleep(128);
    }
}

__global__ void begin1_kernel(U acks, U* tx, U slot, U n, U p, U timeout) {
    U i = slot*n + p;
    until(line(acks, i), tx[i], timeout);
    ++tx[i];
}
__global__ void publish1_kernel(const U* pointers, U first, U offset, U me, U m,
                                const U* tx, U slot, U n, U p) {
    U* h = line(pointers[first+p] + offset, slot*m + me);
    Atomic(h[0]).store(tx[slot*n+p], cuda::memory_order_release);
}
// Wait for peer p's publication on `slot` and pad its rows [count, bound).
__global__ void wait1_kernel(U rxh, U* rx, U slot, U n, U p, U timeout,
                             int* ids, float* weights, U k, U offset, U bound) {
    U i = slot*n + p;
    __shared__ U count;
    if (threadIdx.x == 0) {
        U* h = line(rxh, i);
        U expected = rx[i] + 1;
        until(h, expected, timeout);
        rx[i] = expected;
        count = Atomic(h[1]).load(cuda::memory_order_relaxed);
    }
    __syncthreads();
    assert(count <= bound);
    for (U j=count*k + threadIdx.x; j<bound*k; j+=blockDim.x) {
        ids[offset*k + j] = -1;
        weights[offset*k + j] = 0.f;
    }
}
__global__ void ack1_kernel(U rxh, const U* rx, const U* pointers, U first, U offset,
                            U me, U m, U slot, U n, U p) {
    U i = slot*n + p;
    Atomic(line(rxh, i)[1]).store(0, cuda::memory_order_relaxed);
    U* a = line(pointers[first+p] + offset, slot*m + me);
    Atomic(*a).store(rx[i], cuda::memory_order_release);
}

#define STREAM reinterpret_cast<cudaStream_t>(stream)
extern "C" {
const char* pp_error(int e) { return cudaGetErrorString(static_cast<cudaError_t>(e)); }
int pp_line() { return static_cast<int>(LINE); }
int pp_begin(U acks, U tx, U slot, U n, U p, U timeout, U stream) {
    begin1_kernel<<<1, 1, 0, STREAM>>>(acks, reinterpret_cast<U*>(tx), slot, n, p, timeout);
    return cudaGetLastError();
}
int pp_publish(U pointers, U first, U offset, U me, U m, U tx, U slot, U n, U p, U stream) {
    publish1_kernel<<<1, 1, 0, STREAM>>>(reinterpret_cast<const U*>(pointers), first, offset,
                                         me, m, reinterpret_cast<const U*>(tx), slot, n, p);
    return cudaGetLastError();
}
int pp_wait(U rxh, U rx, U slot, U n, U p, U timeout, U ids, U weights, U k,
            U offset, U bound, U stream) {
    wait1_kernel<<<1, 256, 0, STREAM>>>(rxh, reinterpret_cast<U*>(rx), slot, n, p, timeout,
                                        reinterpret_cast<int*>(ids),
                                        reinterpret_cast<float*>(weights), k, offset, bound);
    return cudaGetLastError();
}
int pp_ack(U rxh, U rx, U pointers, U first, U offset, U me, U m, U slot, U n, U p, U stream) {
    ack1_kernel<<<1, 1, 0, STREAM>>>(rxh, reinterpret_cast<const U*>(rx),
                                     reinterpret_cast<const U*>(pointers), first, offset,
                                     me, m, slot, n, p);
    return cudaGetLastError();
}
}
