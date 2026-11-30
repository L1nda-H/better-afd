// FFN-side wave kernels for expert batching on top of dispatch_combine's IPC
// mailboxes. Header words, Layout and epoch semantics must match
// optimizations/dispatch_combine/ipc.cu exactly (Attention keeps those kernels):
//   header[0] published epoch, header[1] acknowledged epoch, header[2] rows.
// Every kernel takes `take` (one int per Attention source, written by gather):
// only sources taken in the current wave are unpacked, acked and answered.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda/atomic>
#include <cassert>
#include <cstdint>

using U = uint64_t;
using B = __nv_bfloat16;
using Atomic = cuda::atomic_ref<U, cuda::thread_scope_system>;

constexpr int MAX_SOURCES = 64;
constexpr int MAX_WAVES = 8;   // options.py MAX_WAVES
constexpr int STAT_FIELDS = 4; // passes, sources, rows, timer fires

struct Layout {
    U cap, h, k, hidden, ids, weights, rows, stride;
    __host__ __device__ Layout(U c, U d, U t): cap(c), h(d), k(t) {
        hidden = 32;
        ids = hidden + c*d*sizeof(B);
        weights = ids + c*t*sizeof(int);
        rows = weights + c*t*sizeof(float);
        stride = (rows + c*sizeof(int) + 255)/256*256;
    }
};

__device__ char* slot(U pool, U rank, U stride) {
    return reinterpret_cast<char*>(pool) + rank*stride;
}
__device__ __forceinline__ U now_ns() {
    U t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}
__device__ void until(U* flag, U expected, U timeout) {
    U start = clock64();
    while (Atomic(*flag).load(cuda::memory_order_acquire) != expected) {
        if (clock64()-start > timeout) { asm volatile("trap;"); }
        __nanosleep(128);
    }
}

// One thread decides which arrived sources this wave takes. Lockstep is the
// special case last=1 on wave 0. The decision lives on the GPU so it also
// works inside CUDA graphs; the host only fixes the number of waves.
__global__ void gather_kernel(U pool, U* rx, const int64_t* peers, U n, U stride,
                              int* done, int* take, U* stats, U wave, U last,
                              U min_sources, U min_tokens, U cap, U max_wait_ns,
                              U timeout) {
    if (threadIdx.x) return;
    assert(n <= MAX_SOURCES && wave < MAX_WAVES);
    bool arrived[MAX_SOURCES];
    U rows[MAX_SOURCES];
    U remaining = 0;
    for (U i=0; i<n; ++i) {
        if (wave == 0) done[i] = 0;
        take[i] = 0;
        arrived[i] = false;
        remaining += !done[i];
    }
    U start = clock64(), first = 0;
    bool seen = false, timer = false;
    while (remaining) {
        U count = 0, tokens = 0;
        for (U i=0; i<n; ++i) {
            if (done[i]) continue;
            U* header = reinterpret_cast<U*>(slot(pool, peers[i], stride));
            arrived[i] = Atomic(header[0]).load(cuda::memory_order_acquire) == rx[peers[i]]+1;
            if (arrived[i]) {
                rows[i] = Atomic(header[2]).load(cuda::memory_order_relaxed);
                ++count;
                tokens += rows[i];
            }
        }
        if (count == remaining) break;
        if (!last && count) {
            if (!seen) { seen = true; first = now_ns(); }
            if (min_tokens && tokens >= min_tokens && count >= min_sources) break;
            if (cap && tokens >= cap) break;
            if (now_ns()-first >= max_wait_ns) { timer = true; break; }
        }
        // A missing peer must fail the context, never wedge or read stale data.
        if (clock64()-start > timeout) { asm volatile("trap;"); }
        __nanosleep(128);
    }
    U taken = 0, taken_rows = 0;
    for (U i=0; i<n; ++i) {
        if (done[i] || !arrived[i]) continue;
        // Queue cap: defer sources past the cap, but always take at least one
        // and never defer out of the last wave.
        if (!last && cap && taken && taken_rows + rows[i] > cap) continue;
        take[i] = 1;
        done[i] = 1;
        ++rx[peers[i]];
        ++taken;
        taken_rows += rows[i];
    }
    U* s = stats + wave*STAT_FIELDS;
    s[0] += 1;
    s[1] += taken;
    s[2] += taken_rows;
    s[3] += timer;
}

__global__ void begin_kernel(U* pointers, U* epochs, const int64_t* peers, const int* take,
                             U rank, U stride, U timeout) {
    if (!take[blockIdx.x]) return;
    U peer = peers[blockIdx.x];
    U* header = reinterpret_cast<U*>(slot(pointers[peer], rank, stride));
    until(header+1, epochs[peer], timeout);
    header[2] = 0;
    __threadfence_system();
    ++epochs[peer];
}
__global__ void publish_kernel(U* pointers, U* epochs, const int64_t* peers, const int* take,
                               U rank, U stride) {
    if (!take[blockIdx.x]) return;
    U peer = peers[blockIdx.x];
    U* header = reinterpret_cast<U*>(slot(pointers[peer], rank, stride));
    Atomic(header[0]).store(epochs[peer], cuda::memory_order_release);
}
__global__ void ack_kernel(U pool, U* epochs, const int64_t* peers, const int* take, U stride) {
    if (!take[blockIdx.x]) return;
    U peer = peers[blockIdx.x];
    U* header = reinterpret_cast<U*>(slot(pool, peer, stride));
    Atomic(header[1]).store(epochs[peer], cuda::memory_order_release);
}

__device__ __forceinline__ void copy_row(B* dst, const B* src, U n) {
    if ((reinterpret_cast<uintptr_t>(dst) | reinterpret_cast<uintptr_t>(src))
            % alignof(uint4) == 0) {
        U vectors = n / (sizeof(uint4) / sizeof(B));
        auto* dst4 = reinterpret_cast<uint4*>(dst);
        const auto* src4 = reinterpret_cast<const uint4*>(src);
        for (U j=threadIdx.x; j<vectors; j+=blockDim.x)
            dst4[j] = src4[j];
        for (U j=vectors*(sizeof(uint4)/sizeof(B))+threadIdx.x; j<n; j+=blockDim.x)
            dst[j] = src[j];
    } else {
        for (U j=threadIdx.x; j<n; j+=blockDim.x)
            dst[j] = src[j];
    }
}

// Rows of sources not taken this wave get ids=-1 so fused_experts skips them
// (ignore_invalid_experts). Their hidden rows are left stale, not zeroed: no
// GEMM reads them and their outputs are never returned.
__global__ void unpack_kernel(U pool, U peer, U offset, U bound, U peer_index,
                              const int* take, B* hidden, int* ids, float* weights,
                              int64_t* rows, int64_t* counts, Layout l) {
    U row = blockIdx.x;
    char* box = slot(pool, peer, l.stride);
    bool taken = take[peer_index];
    U count = taken ? reinterpret_cast<U*>(box)[2] : 0;
    assert(count <= bound && count <= l.cap);
    if (taken && row == 0 && threadIdx.x == 0) counts[peer_index] = count;
    bool valid = row < count;
    if (threadIdx.x == 0) {
        rows[offset+row] = valid ? reinterpret_cast<int*>(box+l.rows)[row] : -1;
        for (U j=0; j<l.k; ++j) {
            ids[(offset+row)*l.k+j] = valid ? reinterpret_cast<int*>(box+l.ids)[row*l.k+j] : -1;
            weights[(offset+row)*l.k+j] = valid ? reinterpret_cast<float*>(box+l.weights)[row*l.k+j] : 0.f;
        }
    }
    if (valid)
        copy_row(hidden + (offset+row)*l.h, reinterpret_cast<B*>(box+l.hidden) + row*l.h, l.h);
}

__global__ void return_kernel(const B* partials, const int64_t* rows,
                              const int64_t* counts, const int* take, U peer_index, U offset,
                              U remote, U rank, Layout l) {
    if (!take[peer_index]) return;
    U row = blockIdx.x;
    U count = counts[peer_index];
    if (row >= count) return;
    char* box = slot(remote, rank, l.stride);
    if (threadIdx.x == 0) {
        reinterpret_cast<int*>(box+l.rows)[row] = rows[offset+row];
        if (row == 0) reinterpret_cast<U*>(box)[2] = count;
    }
    copy_row(reinterpret_cast<B*>(box+l.hidden) + row*l.h, partials + (offset+row)*l.h, l.h);
    __threadfence_system();
}

#define S reinterpret_cast<cudaStream_t>(stream)
extern "C" {
U eb_stride(U c, U h, U k) { return Layout(c,h,k).stride; }
int eb_set_device(int device) { return cudaSetDevice(device); }
const char* eb_error(int e) { return cudaGetErrorString(static_cast<cudaError_t>(e)); }
int eb_gather(U pool,U rx,U peers,U n,U stride,U done,U take,U stats,U wave,U last,
              U min_sources,U min_tokens,U cap,U max_wait_ns,U timeout,U stream) {
    if (n > MAX_SOURCES || wave >= MAX_WAVES) return cudaErrorInvalidValue;
    gather_kernel<<<1,32,0,S>>>(pool,reinterpret_cast<U*>(rx),reinterpret_cast<int64_t*>(peers),n,stride,
        reinterpret_cast<int*>(done),reinterpret_cast<int*>(take),reinterpret_cast<U*>(stats),wave,last,
        min_sources,min_tokens,cap,max_wait_ns,timeout);
    return cudaGetLastError();
}
int eb_begin(U p,U epochs,U peers,U take,U n,U rank,U stride,U timeout,U stream) {
    begin_kernel<<<n,1,0,S>>>(reinterpret_cast<U*>(p),reinterpret_cast<U*>(epochs),reinterpret_cast<int64_t*>(peers),reinterpret_cast<int*>(take),rank,stride,timeout);
    return cudaGetLastError();
}
int eb_publish(U p,U epochs,U peers,U take,U n,U rank,U stride,U stream) {
    publish_kernel<<<n,1,0,S>>>(reinterpret_cast<U*>(p),reinterpret_cast<U*>(epochs),reinterpret_cast<int64_t*>(peers),reinterpret_cast<int*>(take),rank,stride);
    return cudaGetLastError();
}
int eb_ack(U pool,U epochs,U peers,U take,U n,U stride,U stream) {
    ack_kernel<<<n,1,0,S>>>(pool,reinterpret_cast<U*>(epochs),reinterpret_cast<int64_t*>(peers),reinterpret_cast<int*>(take),stride);
    return cudaGetLastError();
}
int eb_unpack(U pool,U peer,U offset,U bound,U pi,U take,U hidden,U ids,U weights,U rows,U counts,U c,U h,U k,U stream) {
    unpack_kernel<<<bound,256,0,S>>>(pool,peer,offset,bound,pi,reinterpret_cast<int*>(take),reinterpret_cast<B*>(hidden),
        reinterpret_cast<int*>(ids),reinterpret_cast<float*>(weights),reinterpret_cast<int64_t*>(rows),reinterpret_cast<int64_t*>(counts),Layout(c,h,k));
    return cudaGetLastError();
}
int eb_return(U partials,U rows,U counts,U take,U pi,U offset,U remote,U rank,U bound,U c,U h,U k,U stream) {
    return_kernel<<<bound,256,0,S>>>(reinterpret_cast<B*>(partials),reinterpret_cast<int64_t*>(rows),reinterpret_cast<int64_t*>(counts),
        reinterpret_cast<int*>(take),pi,offset,remote,rank,Layout(c,h,k));
    return cudaGetLastError();
}
}
