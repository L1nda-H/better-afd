// dc_mailbox: double-buffered GPU mailboxes with a contiguous FFN receive region.
//
// Host code (transport.py) owns the layout and passes absolute device pointers;
// these kernels only signal, copy and pad. Every rank exports one pool:
//
//   acks[slot][peer]   128 B lines. Written remotely by `peer` when it has
//                      consumed what *this* rank sent it on `slot`; polled
//                      locally by this rank's begin kernel.
//   rxh[slot][peer]    128 B lines {published, count}. Written remotely by the
//                      sending `peer`; polled locally by this rank's wait kernel.
//   data[slot]         FFN: one contiguous region of sum(source capacities)
//                      rows (hidden | ids | weights | rows). Attention: one
//                      region of capacity rows per FFN peer (hidden | rows).
//
// slot = parity*STAGES + stage, parity = MoE-layer position % 2, STAGES = 1.
// Epoch counters tx[slot][peer] / rx[slot][peer] live in local device memory
// and are only advanced by these kernels, so CUDA graph replay stays in step.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda/atomic>
#include <cassert>
#include <cstdint>

using U = uint64_t;
using B = __nv_bfloat16;
using Atomic = cuda::atomic_ref<U, cuda::thread_scope_system>;

constexpr U LINE = 128;   // one header/ack per cache line; no false sharing
constexpr int MAXP = 8;   // single node: at most 8 GPUs, so at most 7 peers

// Per-step row ranges of the peers handled by one wait launch (FFN padding).
struct Ranges { U offset[MAXP]; U bound[MAXP]; };

// Where one Attention source writes its rows on one FFN destination for one
// (slot, step). All pointers are remote (CUDA IPC mapping of the FFN pool) and
// already offset to this source's first row; rows [0, bound) belong to it.
// A fused pack kernel may take an array of these, one per destination.
struct DispatchDest {
    B* hidden;      // [bound, h] bf16
    int* ids;       // [bound, k] FFN-local expert ids, -1 = not on this FFN
    float* weights; // [bound, k]
    int* rows;      // [bound]    source token index of each row
    U* count;       // rows actually written; receiver resets it to 0 on ack
    U bound;
};

// FFN -> Attention return target for one (slot, FFN peer).
struct ReturnDest { B* hidden; int* rows; U* count; };

__device__ __forceinline__ U* line(U base, U index) {
    return reinterpret_cast<U*>(base + index*LINE);
}
__device__ void until(U* flag, U expected, U timeout) {
    U start = clock64();
    while (Atomic(*flag).load(cuda::memory_order_acquire) != expected) {
        // A missing/failed peer must fail the CUDA context, never consume stale
        // data or wedge forever. Recovery requires restarting the role processes.
        if (clock64()-start > timeout) { asm volatile("trap;"); }
        __nanosleep(128);
    }
}

// Sender: slot may be refilled once the receiver acked its previous use.
// With two parities this is the use two MoE layers back, and the flag is in
// local memory (the receiver pushed it), so the poll is not a remote read.
__global__ void begin_kernel(U acks, U* tx, U slot, U n, U timeout) {
    U i = slot*n + blockIdx.x;
    until(line(acks, i), tx[i], timeout);
    ++tx[i];
}
// Sender: publish after all payload kernels on this stream completed (their
// CTAs end with __threadfence_system). Release orders the payload before it.
__global__ void publish_kernel(const U* pointers, U first, U offset, U me, U m,
                               const U* tx, U slot, U n) {
    U p = blockIdx.x;
    U* h = line(pointers[first+p] + offset, slot*m + me);
    Atomic(h[0]).store(tx[slot*n+p], cuda::memory_order_release);
}
// Receiver: wait for every peer's publication on `slot`; optionally pad the
// peer's unused rows [count, bound) so fused_experts ignores them. Padding is
// written every round because rows past count hold the previous use's data.
__global__ void wait_kernel(U rxh, U* rx, U slot, U n, U timeout,
                            int* ids, float* weights, U k, Ranges r) {
    U p = blockIdx.x;
    U i = slot*n + p;
    U* h = line(rxh, i);
    __shared__ U count;
    if (threadIdx.x == 0) {
        U expected = rx[i] + 1;
        until(h, expected, timeout);
        rx[i] = expected;
        count = Atomic(h[1]).load(cuda::memory_order_relaxed);
    }
    __syncthreads();
    if (ids == nullptr) return;
    assert(count <= r.bound[p]);
    for (U j=count*k + threadIdx.x; j<r.bound[p]*k; j+=blockDim.x) {
        ids[r.offset[p]*k + j] = -1;
        weights[r.offset[p]*k + j] = 0.f;
    }
}
// Receiver: release `slot` back to every peer after all kernels reading it
// (experts/return or combine) completed. The count reset precedes the release
// store from the same thread, so a sender that acquires the ack sees count 0.
__global__ void ack_kernel(U rxh, const U* rx, const U* pointers, U first, U offset,
                           U me, U m, U slot, U n) {
    U p = blockIdx.x;
    U i = slot*n + p;
    Atomic(line(rxh, i)[1]).store(0, cuda::memory_order_relaxed);
    U* a = line(pointers[first+p] + offset, slot*m + me);
    Atomic(*a).store(rx[i], cuda::memory_order_release);
}

__device__ __forceinline__ void copy_peer_row(B* dst, const B* src, U n) {
    if ((reinterpret_cast<uintptr_t>(dst) | reinterpret_cast<uintptr_t>(src))
            % alignof(uint4) == 0 && n % (sizeof(uint4)/sizeof(B)) == 0) {
        U vectors = n / (sizeof(uint4) / sizeof(B));
        auto* dst4 = reinterpret_cast<uint4*>(dst);
        const auto* src4 = reinterpret_cast<const uint4*>(src);
        for (U j=threadIdx.x; j<vectors; j+=blockDim.x) dst4[j] = src4[j];
    } else {
        for (U j=threadIdx.x; j<n; j+=blockDim.x) dst[j] = src[j];
    }
}

// Attention -> one FFN: one CTA per token; tokens with any local expert take
// a row from the remote counter (compaction inside this source's range).
__global__ void pack_kernel(const B* hidden, const int64_t* ids, const float* weights,
                            const int64_t* map, U experts, DispatchDest d, U h, U k) {
    U token = blockIdx.x;
    __shared__ int local[32];
    __shared__ unsigned long long row;
    __shared__ int used;
    if (threadIdx.x == 0) {
        used = 0;
        for (U j=0; j<k; ++j) {
            int64_t id = ids[token*k+j];
            assert(id >= -1 && id < static_cast<int64_t>(experts));
            local[j] = id < 0 ? -1 : static_cast<int>(map[id]);
            used |= local[j] >= 0;
        }
        if (used) {
            row = atomicAdd_system(reinterpret_cast<unsigned long long*>(d.count), 1ULL);
            // Overflow would write into the next source's range: fail instead.
            assert(row < d.bound);
            d.rows[row] = static_cast<int>(token);
            for (U j=0; j<k; ++j) {
                d.ids[row*k+j] = local[j];
                d.weights[row*k+j] = local[j] < 0 ? 0.f : weights[token*k+j];
            }
        }
    }
    __syncthreads();
    if (!used) return;
    copy_peer_row(d.hidden + row*h, hidden + token*h, h);
    __threadfence_system();
}

// FFN -> one Attention source: rows [0, count) of that source's range.
__global__ void return_kernel(const B* partials, const int* rows, const U* count_ptr,
                              ReturnDest d, U bound, U h) {
    U row = blockIdx.x;
    U count = *count_ptr;
    assert(count <= bound);
    // Count is written even when zero; the receiver reset it at its last ack.
    if (row == 0 && threadIdx.x == 0) { *d.count = count; __threadfence_system(); }
    if (row >= count) return;
    if (threadIdx.x == 0) d.rows[row] = rows[row];
    copy_peer_row(d.hidden + row*h, partials + row*h, h);
    __threadfence_system();
}

// Attention: add one FFN peer's partials. Rows are unique per destination and
// peers run as ordered kernels on one stream, so additions never conflict.
__global__ void combine_kernel(const B* hidden, const int* rows, const U* count_ptr,
                               U bound, float* output, U h) {
    U row = blockIdx.x;
    U count = *count_ptr;
    assert(count <= bound);
    if (row >= count) return;
    int original = rows[row];
    assert(original >= 0 && static_cast<U>(original) < bound);
    for (U j=threadIdx.x; j<h; j+=blockDim.x)
        output[original*h+j] += __bfloat162float(hidden[row*h+j]);
}

#define STREAM reinterpret_cast<cudaStream_t>(stream)
extern "C" {
int mb_set_device(int device) { return cudaSetDevice(device); }
const char* mb_error(int e) { return cudaGetErrorString(static_cast<cudaError_t>(e)); }
int mb_maxp() { return MAXP; }
int mb_line() { return static_cast<int>(LINE); }
int mb_alloc(U bytes, void** p) {
    auto e = cudaMalloc(p, bytes);
    if (e != cudaSuccess) return e;
    e = cudaMemset(*p, 0, bytes);   // epochs, acks and counts start at zero
    if (e == cudaSuccess) e = cudaDeviceSynchronize();
    if (e != cudaSuccess) { cudaFree(*p); *p = nullptr; }
    return e;
}
int mb_free(U p) { return cudaFree(reinterpret_cast<void*>(p)); }
int mb_handle(U p, char* out) {
    static_assert(sizeof(cudaIpcMemHandle_t) == 64);
    return cudaIpcGetMemHandle(reinterpret_cast<cudaIpcMemHandle_t*>(out), reinterpret_cast<void*>(p));
}
int mb_open(const char* handle, void** p) {
    return cudaIpcOpenMemHandle(p, *reinterpret_cast<const cudaIpcMemHandle_t*>(handle),
                                cudaIpcMemLazyEnablePeerAccess);
}
int mb_close(U p) { return cudaIpcCloseMemHandle(reinterpret_cast<void*>(p)); }
int mb_bus(char* out) {
    int d; auto e = cudaGetDevice(&d);
    return e == cudaSuccess ? cudaDeviceGetPCIBusId(out, 32, d) : e;
}
int mb_begin(U acks, U tx, U slot, U n, U timeout, U stream) {
    begin_kernel<<<n, 1, 0, STREAM>>>(acks, reinterpret_cast<U*>(tx), slot, n, timeout);
    return cudaGetLastError();
}
int mb_publish(U pointers, U first, U offset, U me, U m, U tx, U slot, U n, U stream) {
    publish_kernel<<<n, 1, 0, STREAM>>>(reinterpret_cast<const U*>(pointers), first, offset,
                                        me, m, reinterpret_cast<const U*>(tx), slot, n);
    return cudaGetLastError();
}
int mb_wait(U rxh, U rx, U slot, U n, U timeout, U ids, U weights, U k,
            const Ranges* ranges, U stream) {
    // Parameters are copied at launch (and into the graph node at capture).
    wait_kernel<<<n, 256, 0, STREAM>>>(rxh, reinterpret_cast<U*>(rx), slot, n, timeout,
                                       reinterpret_cast<int*>(ids),
                                       reinterpret_cast<float*>(weights), k, *ranges);
    return cudaGetLastError();
}
int mb_ack(U rxh, U rx, U pointers, U first, U offset, U me, U m, U slot, U n, U stream) {
    ack_kernel<<<n, 1, 0, STREAM>>>(rxh, reinterpret_cast<const U*>(rx),
                                    reinterpret_cast<const U*>(pointers), first, offset,
                                    me, m, slot, n);
    return cudaGetLastError();
}
int mb_pack(U hidden, U ids, U weights, U map, U experts, U tokens,
            U d_hidden, U d_ids, U d_weights, U d_rows, U d_count, U d_bound,
            U h, U k, U stream) {
    DispatchDest d{reinterpret_cast<B*>(d_hidden), reinterpret_cast<int*>(d_ids),
                   reinterpret_cast<float*>(d_weights), reinterpret_cast<int*>(d_rows),
                   reinterpret_cast<U*>(d_count), d_bound};
    if (tokens)
        pack_kernel<<<tokens, 256, 0, STREAM>>>(
            reinterpret_cast<const B*>(hidden), reinterpret_cast<const int64_t*>(ids),
            reinterpret_cast<const float*>(weights), reinterpret_cast<const int64_t*>(map),
            experts, d, h, k);
    return cudaGetLastError();
}
int mb_return(U partials, U rows, U count, U d_hidden, U d_rows, U d_count,
              U bound, U h, U stream) {
    ReturnDest d{reinterpret_cast<B*>(d_hidden), reinterpret_cast<int*>(d_rows),
                 reinterpret_cast<U*>(d_count)};
    return_kernel<<<bound, 256, 0, STREAM>>>(
        reinterpret_cast<const B*>(partials), reinterpret_cast<const int*>(rows),
        reinterpret_cast<const U*>(count), d, bound, h);
    return cudaGetLastError();
}
int mb_combine(U hidden, U rows, U count, U bound, U output, U h, U stream) {
    if (bound)
        combine_kernel<<<bound, 256, 0, STREAM>>>(
            reinterpret_cast<const B*>(hidden), reinterpret_cast<const int*>(rows),
            reinterpret_cast<const U*>(count), bound, reinterpret_cast<float*>(output), h);
    return cudaGetLastError();
}
}
