// Single-node GPU-initiated mailboxes. Host code only bootstraps IPC mappings
// and enqueues kernels; counts, allocation, publication and waits stay on GPU.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda/atomic>
#include <cassert>
#include <cstdint>

using U = uint64_t;
using B = __nv_bfloat16;
using Atomic = cuda::atomic_ref<U, cuda::thread_scope_system>;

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
__device__ void until(U* flag, U expected, U timeout) {
    U start = clock64();
    while (Atomic(*flag).load(cuda::memory_order_acquire) != expected) {
        // A missing/failed peer must fail the CUDA context, never consume stale
        // data or wedge forever. Recovery requires restarting the role processes.
        if (clock64()-start > timeout) { asm volatile("trap;"); }
        __nanosleep(128);
    }
}

__global__ void begin_kernel(U* pointers, U* epochs, const int64_t* peers,
                             U rank, U stride, U timeout) {
    U peer = peers[blockIdx.x];
    U* header = reinterpret_cast<U*>(slot(pointers[peer], rank, stride));
    until(header+1, epochs[peer], timeout);  // receiver acknowledged previous use
    header[2] = 0;
    __threadfence_system();
    ++epochs[peer];
}
__global__ void publish_kernel(U* pointers, U* epochs, const int64_t* peers,
                               U rank, U stride) {
    U peer = peers[blockIdx.x];
    U* header = reinterpret_cast<U*>(slot(pointers[peer], rank, stride));
    Atomic(header[0]).store(epochs[peer], cuda::memory_order_release);
}
__global__ void wait_kernel(U pool, U* epochs, const int64_t* peers,
                            U stride, U timeout) {
    U peer = peers[blockIdx.x];
    U* header = reinterpret_cast<U*>(slot(pool, peer, stride));
    until(header, ++epochs[peer], timeout);
}
__global__ void ack_kernel(U pool, U* epochs, const int64_t* peers, U stride) {
    U peer = peers[blockIdx.x];
    U* header = reinterpret_cast<U*>(slot(pool, peer, stride));
    Atomic(header[1]).store(epochs[peer], cuda::memory_order_release);
}

__device__ __forceinline__ void copy_peer_row(B* dst, const B* src, U n) {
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

__global__ void pack_kernel(const B* hidden, const int64_t* ids,
                            const float* weights, const int64_t* map,
                            U experts, U remote, U rank, Layout l) {
    U token = blockIdx.x;
    char* box = slot(remote, rank, l.stride);
    __shared__ int local[32];
    __shared__ unsigned row;
    __shared__ int used;
    if (threadIdx.x == 0) {
        used = 0;
        for (U j=0; j<l.k; ++j) {
            int64_t id = ids[token*l.k+j];
            assert(id >= -1 && id < static_cast<int64_t>(experts));
            local[j] = id < 0 ? -1 : map[id];
            used |= local[j] >= 0;
        }
        if (used) {
            row = atomicAdd_system(reinterpret_cast<unsigned long long*>(box)+2, 1ULL);
            assert(row < l.cap);
            reinterpret_cast<int*>(box+l.rows)[row] = token;
            for (U j=0; j<l.k; ++j) {
                reinterpret_cast<int*>(box+l.ids)[row*l.k+j] = local[j];
                reinterpret_cast<float*>(box+l.weights)[row*l.k+j] =
                    local[j] < 0 ? 0.f : weights[token*l.k+j];
            }
        }
    }
    __syncthreads();
    if (!used) return;
    copy_peer_row(reinterpret_cast<B*>(box+l.hidden) + row*l.h,
                  hidden + token*l.h, l.h);
    // Every writer flushes its peer stores before this kernel completes. The
    // following publication kernel releases the epoch only after all CTAs end.
    __threadfence_system();
}

__global__ void unpack_kernel(U pool, U peer, U offset, U bound, U peer_index,
                              B* hidden, int* ids, float* weights,
                              int64_t* rows, int64_t* counts, Layout l) {
    U row = blockIdx.x;
    char* box = slot(pool, peer, l.stride);
    U count = reinterpret_cast<U*>(box)[2];
    assert(count <= bound && count <= l.cap);
    if (row == 0 && threadIdx.x == 0) counts[peer_index] = count;
    bool valid = row < count;
    if (threadIdx.x == 0) {
        rows[offset+row] = valid ? reinterpret_cast<int*>(box+l.rows)[row] : -1;
        for (U j=0; j<l.k; ++j) {
            ids[(offset+row)*l.k+j] = valid ? reinterpret_cast<int*>(box+l.ids)[row*l.k+j] : -1;
            weights[(offset+row)*l.k+j] = valid ? reinterpret_cast<float*>(box+l.weights)[row*l.k+j] : 0.f;
        }
    }
    for (U j=threadIdx.x; j<l.h; j+=blockDim.x)
        hidden[(offset+row)*l.h+j] = valid ?
            reinterpret_cast<B*>(box+l.hidden)[row*l.h+j] : __float2bfloat16(0.f);
}

__global__ void return_kernel(const B* partials, const int64_t* rows,
                              const int64_t* counts, U peer_index, U offset,
                              U remote, U rank, Layout l) {
    U row = blockIdx.x;
    U count = counts[peer_index];
    if (row >= count) return;
    char* box = slot(remote, rank, l.stride);
    if (threadIdx.x == 0) {
        reinterpret_cast<int*>(box+l.rows)[row] = rows[offset+row];
        if (row == 0) reinterpret_cast<U*>(box)[2] = count;
    }
    copy_peer_row(reinterpret_cast<B*>(box+l.hidden) + row*l.h,
                  partials + (offset+row)*l.h, l.h);
    __threadfence_system();
}
__global__ void combine_kernel(U pool, U peer, U bound, float* output, Layout l) {
    U row = blockIdx.x;
    char* box = slot(pool, peer, l.stride);
    U count = reinterpret_cast<U*>(box)[2];
    assert(count <= bound && count <= l.cap);
    if (row >= count) return;
    int original = reinterpret_cast<int*>(box+l.rows)[row];
    assert(original >= 0 && original < bound);
    // Rows are deduplicated per destination. Peers run in separate ordered
    // kernels on one stream, so there are no conflicting additions here.
    for (U j=threadIdx.x; j<l.h; j+=blockDim.x)
        output[original*l.h+j] += __bfloat162float(reinterpret_cast<B*>(box+l.hidden)[row*l.h+j]);
}

extern "C" {
U ipc_stride(U c, U h, U k) { return Layout(c,h,k).stride; }
int ipc_set_device(int device) { return cudaSetDevice(device); }
const char* ipc_error(int e) { return cudaGetErrorString(static_cast<cudaError_t>(e)); }
int ipc_alloc(U bytes, void** p) {
    auto e=cudaMalloc(p, bytes);
    if (e != cudaSuccess) return e;
    e=cudaMemset(*p,0,bytes);
    if (e == cudaSuccess) e=cudaDeviceSynchronize();
    if (e != cudaSuccess) { cudaFree(*p); *p=nullptr; }
    return e;
}
int ipc_free(U p) { return cudaFree(reinterpret_cast<void*>(p)); }
int ipc_handle(U p, char* out) {
    static_assert(sizeof(cudaIpcMemHandle_t)==64);
    return cudaIpcGetMemHandle(reinterpret_cast<cudaIpcMemHandle_t*>(out), reinterpret_cast<void*>(p));
}
int ipc_open(const char* handle, void** p) {
    return cudaIpcOpenMemHandle(p, *reinterpret_cast<const cudaIpcMemHandle_t*>(handle), cudaIpcMemLazyEnablePeerAccess);
}
int ipc_close(U p) { return cudaIpcCloseMemHandle(reinterpret_cast<void*>(p)); }
int ipc_bus(char* out) { int d; auto e=cudaGetDevice(&d); return e==cudaSuccess ? cudaDeviceGetPCIBusId(out,32,d) : e; }
int ipc_begin(U p,U epochs,U peers,U n,U rank,U stride,U timeout,U stream) {
    begin_kernel<<<n,1,0,reinterpret_cast<cudaStream_t>(stream)>>>(reinterpret_cast<U*>(p),reinterpret_cast<U*>(epochs),reinterpret_cast<int64_t*>(peers),rank,stride,timeout);
    return cudaGetLastError();
}
int ipc_publish(U p,U epochs,U peers,U n,U rank,U stride,U stream) {
    publish_kernel<<<n,1,0,reinterpret_cast<cudaStream_t>(stream)>>>(reinterpret_cast<U*>(p),reinterpret_cast<U*>(epochs),reinterpret_cast<int64_t*>(peers),rank,stride);
    return cudaGetLastError();
}
int ipc_wait(U pool,U epochs,U peers,U n,U stride,U timeout,U stream) {
    wait_kernel<<<n,1,0,reinterpret_cast<cudaStream_t>(stream)>>>(pool,reinterpret_cast<U*>(epochs),reinterpret_cast<int64_t*>(peers),stride,timeout);
    return cudaGetLastError();
}
int ipc_ack(U pool,U epochs,U peers,U n,U stride,U stream) {
    ack_kernel<<<n,1,0,reinterpret_cast<cudaStream_t>(stream)>>>(pool,reinterpret_cast<U*>(epochs),reinterpret_cast<int64_t*>(peers),stride);
    return cudaGetLastError();
}
int ipc_pack(U hidden,U ids,U weights,U map,U experts,U remote,U rank,U n,U c,U h,U k,U stream) {
    if(n) pack_kernel<<<n,256,0,reinterpret_cast<cudaStream_t>(stream)>>>(reinterpret_cast<B*>(hidden),reinterpret_cast<int64_t*>(ids),reinterpret_cast<float*>(weights),reinterpret_cast<int64_t*>(map),experts,remote,rank,Layout(c,h,k));
    return cudaGetLastError();
}
int ipc_unpack(U pool,U peer,U offset,U bound,U pi,U hidden,U ids,U weights,U rows,U counts,U c,U h,U k,U stream) {
    unpack_kernel<<<bound,256,0,reinterpret_cast<cudaStream_t>(stream)>>>(pool,peer,offset,bound,pi,reinterpret_cast<B*>(hidden),reinterpret_cast<int*>(ids),reinterpret_cast<float*>(weights),reinterpret_cast<int64_t*>(rows),reinterpret_cast<int64_t*>(counts),Layout(c,h,k));
    return cudaGetLastError();
}
int ipc_return(U partials,U rows,U counts,U pi,U offset,U remote,U rank,U bound,U c,U h,U k,U stream) {
    return_kernel<<<bound,256,0,reinterpret_cast<cudaStream_t>(stream)>>>(reinterpret_cast<B*>(partials),reinterpret_cast<int64_t*>(rows),reinterpret_cast<int64_t*>(counts),pi,offset,remote,rank,Layout(c,h,k));
    return cudaGetLastError();
}
int ipc_combine(U pool,U peer,U bound,U output,U c,U h,U k,U stream) {
    if(bound) combine_kernel<<<bound,256,0,reinterpret_cast<cudaStream_t>(stream)>>>(pool,peer,bound,reinterpret_cast<float*>(output),Layout(c,h,k));
    return cudaGetLastError();
}
}
