// dc_wait_hybrid: first-arrival expert waves on dc_mailbox's protocol.
//
// Per MoE layer the FFN runs exactly two waves (static launch shapes, so CUDA
// graphs capture it). Each wave:
//   gather  1 thread: wave 0 waits until ANY remaining source has published
//           and takes every source that has (expert_batching's wait0); wave 1
//           (last) waits for and takes all remaining sources.
//   mask    copy taken rows' ids/weights from the receive region into a
//           private routing buffer; every other row gets ids=-1 / weight 0.
//           Untaken sources may still be writing their rows, so the shared
//           receive region is never written here.
//   experts fused_experts over the full region with the private routing
//           (host side); -1 rows are skipped by the expert GEMMs, so an empty
//           wave reads no expert weights.
//   begin/return/publish/ack  dc_mailbox's kernels, gated by take[peer].
// Header words, LINE, Ranges, ReturnDest and epoch semantics must match
// optimizations/dc_mailbox/mailbox.cu (integration.py checks the anchors).
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda/atomic>
#include <cassert>
#include <cstdint>

using U = uint64_t;
using B = __nv_bfloat16;
using Atomic = cuda::atomic_ref<U, cuda::thread_scope_system>;

constexpr U LINE = 128;   // must match mailbox.cu
constexpr int MAXP = 8;   // must match mailbox.cu
constexpr int STAT_FIELDS = 4;  // layers, wave-0 took every source, wave-0 rows,
                                // wave-0 left source 0 for later (out of rank order)

struct Ranges { U offset[MAXP]; U bound[MAXP]; };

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

__global__ void gather_kernel(U rxh, U* rx, U slot, U n, int* done, int* take, U* counts,
                              U* stats, U wave, U last, U timeout) {
    if (threadIdx.x) return;
    assert(n <= MAXP);
    bool arrived[MAXP];
    U remaining = 0;
    for (U p=0; p<n; ++p) {
        if (wave == 0) done[p] = 0;
        take[p] = 0;
        arrived[p] = false;
        remaining += !done[p];
    }
    U start = clock64();
    while (remaining) {
        U count = 0;
        for (U p=0; p<n; ++p) {
            if (done[p]) continue;
            U i = slot*n + p;
            arrived[p] = Atomic(line(rxh, i)[0]).load(cuda::memory_order_acquire) == rx[i]+1;
            count += arrived[p];
        }
        if (count == remaining || (!last && count)) break;
        if (clock64()-start > timeout) { asm volatile("trap;"); }
        __nanosleep(64);
    }
    U taken = 0, rows = 0;
    for (U p=0; p<n; ++p) {
        if (done[p] || !arrived[p]) continue;
        U i = slot*n + p;
        rx[i] += 1;
        counts[p] = Atomic(line(rxh, i)[1]).load(cuda::memory_order_relaxed);
        take[p] = 1;
        done[p] = 1;
        ++taken;
        rows += counts[p];
    }
    if (wave == 0) {
        stats[0] += 1;
        stats[1] += taken == n;
        stats[2] += rows;
        stats[3] += !take[0];
    }
}

// One thread per receive row: taken rows [0, count) keep their routing, the
// rest (padding, untaken or already-served sources) are masked.
__global__ void mask_kernel(const int* src_ids, const float* src_w, int* ids, float* w,
                            const int* take, const U* counts, U n, U k, U total, Ranges r) {
    U row = blockIdx.x*blockDim.x + threadIdx.x;
    if (row >= total) return;
    U p = 0;
    while (p+1 < n && row >= r.offset[p+1]) ++p;
    U local = row - r.offset[p];
    bool valid = take[p] && local < counts[p];
    assert(!take[p] || counts[p] <= r.bound[p]);
    for (U j=0; j<k; ++j) {
        ids[row*k+j] = valid ? src_ids[row*k+j] : -1;
        w[row*k+j] = valid ? src_w[row*k+j] : 0.f;
    }
}

__global__ void begin_kernel(U acks, U* tx, const int* take, U slot, U n, U timeout) {
    U p = blockIdx.x;
    if (!take[p]) return;
    U i = slot*n + p;
    until(line(acks, i), tx[i], timeout);
    ++tx[i];
}
__global__ void publish_kernel(const U* pointers, U first, U offset, U me, U m,
                               const U* tx, const int* take, U slot, U n) {
    U p = blockIdx.x;
    if (!take[p]) return;
    U* h = line(pointers[first+p] + offset, slot*m + me);
    Atomic(h[0]).store(tx[slot*n+p], cuda::memory_order_release);
}
__global__ void ack_kernel(U rxh, const U* rx, const U* pointers, U first, U offset,
                           U me, U m, const int* take, U slot, U n) {
    U p = blockIdx.x;
    if (!take[p]) return;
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
// mailbox.cu return_kernel, gated by take[p]; count comes from gather.
__global__ void return_kernel(const B* partials, const int* rows, const U* counts,
                              const int* take, U p, B* d_hidden, int* d_rows, U* d_count,
                              U bound, U h) {
    if (!take[p]) return;
    U row = blockIdx.x;
    U count = counts[p];
    assert(count <= bound);
    if (row == 0 && threadIdx.x == 0) { *d_count = count; __threadfence_system(); }
    if (row >= count) return;
    if (threadIdx.x == 0) d_rows[row] = rows[row];
    copy_peer_row(d_hidden + row*h, partials + row*h, h);
    __threadfence_system();
}

#define STREAM reinterpret_cast<cudaStream_t>(stream)
extern "C" {
const char* hy_error(int e) { return cudaGetErrorString(static_cast<cudaError_t>(e)); }
int hy_line() { return static_cast<int>(LINE); }
int hy_maxp() { return MAXP; }
int hy_stat_fields() { return STAT_FIELDS; }
int hy_gather(U rxh, U rx, U slot, U n, U done, U take, U counts, U stats, U wave, U last,
              U timeout, U stream) {
    if (n > MAXP) return cudaErrorInvalidValue;
    gather_kernel<<<1, 32, 0, STREAM>>>(rxh, reinterpret_cast<U*>(rx), slot, n,
                                        reinterpret_cast<int*>(done), reinterpret_cast<int*>(take),
                                        reinterpret_cast<U*>(counts), reinterpret_cast<U*>(stats),
                                        wave, last, timeout);
    return cudaGetLastError();
}
int hy_mask(U src_ids, U src_w, U ids, U w, U take, U counts, U n, U k, U total,
            const Ranges* r, U stream) {
    if (total)
        mask_kernel<<<(total+127)/128, 128, 0, STREAM>>>(
            reinterpret_cast<const int*>(src_ids), reinterpret_cast<const float*>(src_w),
            reinterpret_cast<int*>(ids), reinterpret_cast<float*>(w),
            reinterpret_cast<const int*>(take), reinterpret_cast<const U*>(counts), n, k, total, *r);
    return cudaGetLastError();
}
int hy_begin(U acks, U tx, U take, U slot, U n, U timeout, U stream) {
    begin_kernel<<<n, 1, 0, STREAM>>>(acks, reinterpret_cast<U*>(tx),
                                      reinterpret_cast<const int*>(take), slot, n, timeout);
    return cudaGetLastError();
}
int hy_publish(U pointers, U first, U offset, U me, U m, U tx, U take, U slot, U n, U stream) {
    publish_kernel<<<n, 1, 0, STREAM>>>(reinterpret_cast<const U*>(pointers), first, offset, me, m,
                                        reinterpret_cast<const U*>(tx),
                                        reinterpret_cast<const int*>(take), slot, n);
    return cudaGetLastError();
}
int hy_ack(U rxh, U rx, U pointers, U first, U offset, U me, U m, U take, U slot, U n, U stream) {
    ack_kernel<<<n, 1, 0, STREAM>>>(rxh, reinterpret_cast<const U*>(rx),
                                    reinterpret_cast<const U*>(pointers), first, offset, me, m,
                                    reinterpret_cast<const int*>(take), slot, n);
    return cudaGetLastError();
}
int hy_return(U partials, U rows, U counts, U take, U p, U d_hidden, U d_rows, U d_count,
              U bound, U h, U stream) {
    return_kernel<<<bound, 256, 0, STREAM>>>(
        reinterpret_cast<const B*>(partials), reinterpret_cast<const int*>(rows),
        reinterpret_cast<const U*>(counts), reinterpret_cast<const int*>(take), p,
        reinterpret_cast<B*>(d_hidden), reinterpret_cast<int*>(d_rows),
        reinterpret_cast<U*>(d_count), bound, h);
    return cudaGetLastError();
}
}
