// dc_fused_kernels: fused Attention-side pack and combine for dc_mailbox.
//
// Protocol kernels (begin/publish/wait/ack), pool layout and the FFN side are
// dc_mailbox's (mailbox.cu); this file only replaces
//   pack:    F x pack_kernel (remote atomicAdd per token, hidden read F times)
//            -> route_kernel (1 CTA, local block scan) + scatter_kernel
//   combine: zero_ + F x combine_kernel (fp32 scratch) + copy_
//            -> combine_kernel (gather by token, fp32 registers, bf16 out)
//
// rowmap[f][t] (local, per slot) is the row token t got on FFN f, or -1. The
// FFN returns its row r of this source's range to row f*cap + r of this
// rank's return region (dc_mailbox return_kernel), so the same map lets the
// combine gather each token's partials without atomics or an inverse search.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda/atomic>
#include <cassert>
#include <cstdint>
#include <cstdlib>

using U = uint64_t;
using B = __nv_bfloat16;

constexpr int MAXP = 8;          // must match transport.py / mailbox.cu
constexpr int ROUTE_THREADS = 1024;
constexpr int ROW_THREADS = 128; // threads per (token, chunk) CTA
constexpr int VEC = 8;           // bf16 per 16-byte vector

// Mirrors dc_mailbox DispatchDest (transport.py namedtuple field order).
struct Dest { U hidden, ids, weights, rows, count, bound; };
struct Dests { Dest d[MAXP]; };

// table[e] = (ffn << 16) | ffn-local slot. Experts are owned exactly once.
template <typename I>
__device__ __forceinline__ unsigned token_mask(const I* ids, const int* table,
                                               U experts, U t, U k) {
    unsigned mask = 0;
    for (U j = 0; j < k; ++j) {
        int64_t id = static_cast<int64_t>(ids[t*k + j]);
        assert(id >= -1 && id < static_cast<int64_t>(experts));
        if (id >= 0) mask |= 1u << (table[id] >> 16);
    }
    return mask;
}

// One CTA assigns compacted rows for all destinations in token order: warp
// ballots + a per-tile scan over warps + a running carry across tiles. Writes
// rowmap and, once per destination, the remote row count (plain store; it
// replaces dc_mailbox's per-token remote atomicAdd).
template <typename I>
__global__ void __launch_bounds__(ROUTE_THREADS)
route_kernel(const I* ids, const int* table, U experts, U n, U k, U F,
             int* rowmap, U cap, Dests d) {
    __shared__ unsigned offsets[ROUTE_THREADS/32][MAXP];
    __shared__ unsigned carry[MAXP];
    unsigned lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    unsigned warps = blockDim.x >> 5;
    unsigned below = (1u << lane) - 1;
    if (threadIdx.x < MAXP) carry[threadIdx.x] = 0;
    __syncthreads();
    for (U base = 0; base < n; base += blockDim.x) {
        U t = base + threadIdx.x;
        unsigned mask = t < n ? token_mask(ids, table, experts, t, k) : 0;
        unsigned rank[MAXP];
#pragma unroll
        for (int f = 0; f < MAXP; ++f) {
            if (f >= F) break;
            unsigned b = __ballot_sync(0xffffffffu, (mask >> f) & 1);
            rank[f] = __popc(b & below);
            if (lane == 0) offsets[warp][f] = __popc(b);
        }
        __syncthreads();
        if (threadIdx.x < F) {          // exclusive scan over warps, <= 32 steps
            unsigned s = carry[threadIdx.x];
            for (unsigned w = 0; w < warps; ++w) {
                unsigned v = offsets[w][threadIdx.x];
                offsets[w][threadIdx.x] = s;
                s += v;
            }
            carry[threadIdx.x] = s;
        }
        __syncthreads();
        if (t < n) {
#pragma unroll
            for (int f = 0; f < MAXP; ++f) {
                if (f >= F) break;
                rowmap[f*cap + t] = (mask >> f) & 1 ? int(offsets[warp][f] + rank[f]) : -1;
            }
        }
        __syncthreads();                // offsets reused by the next tile
    }
    if (threadIdx.x < F) {
        const Dest& x = d.d[threadIdx.x];
        U total = carry[threadIdx.x];
        // Overflow would write into the next source's range: fail instead.
        assert(total <= x.bound);
        cuda::atomic_ref<U, cuda::thread_scope_system>(*reinterpret_cast<U*>(x.count))
            .store(total, cuda::memory_order_relaxed);
        // Published by the next publish_kernel's release store (same stream).
        __threadfence_system();
    }
}

// Persistent grid over (token, chunk) items: each item reads its slice of
// one token's hidden row once and stores it to every destination that token
// needs; chunk 0 also writes ids/weights/rows (adjacent threads -> adjacent
// addresses per destination). One system fence per CTA, not per thread or
// per token: on PCIe A100 a fence per thread costs more than the copy.
template <typename I, bool VECTOR>
__global__ void __launch_bounds__(ROW_THREADS)
scatter_kernel(const B* hidden, const I* ids, const float* weights, const int* table,
               const int* rowmap, U n, U chunks, U cap, U F, U h, U k, Dests d) {
    for (U item = blockIdx.x; item < n*chunks; item += gridDim.x) {
        U t = item / chunks, chunk = item % chunks;
        int row[MAXP];
        bool any = false;
#pragma unroll
        for (int f = 0; f < MAXP; ++f) {
            row[f] = f < F ? rowmap[f*cap + t] : -1;
            any |= row[f] >= 0;
        }
        if (!any) continue;             // padding / fully masked token (uniform per CTA)
        if (chunk == 0) {
            for (U i = threadIdx.x; i < F*(k+1); i += blockDim.x) {
                U f = i / (k+1), j = i % (k+1);
                int r = -1;
#pragma unroll
                for (int g = 0; g < MAXP; ++g) if (g == f) r = row[g];
                if (r < 0) continue;
                const Dest& x = d.d[f];
                if (j == k) { reinterpret_cast<int*>(x.rows)[r] = int(t); continue; }
                int64_t id = static_cast<int64_t>(ids[t*k + j]);
                int e = id < 0 ? -1 : table[id];
                int local = e >= 0 && U(e >> 16) == f ? (e & 0xffff) : -1;
                reinterpret_cast<int*>(x.ids)[r*k + j] = local;
                reinterpret_cast<float*>(x.weights)[r*k + j] = local < 0 ? 0.f : weights[t*k + j];
            }
        }
        if (VECTOR) {
            U vectors = h / VEC;
            const uint4* src = reinterpret_cast<const uint4*>(hidden + t*h);
            for (U j = chunk*blockDim.x + threadIdx.x; j < vectors; j += chunks*blockDim.x) {
                uint4 v = __ldg(src + j);
#pragma unroll
                for (int f = 0; f < MAXP; ++f)
                    if (row[f] >= 0)
                        reinterpret_cast<uint4*>(d.d[f].hidden)[U(row[f])*vectors + j] = v;
            }
        } else {
            for (U j = chunk*blockDim.x + threadIdx.x; j < h; j += chunks*blockDim.x) {
                B v = hidden[t*h + j];
#pragma unroll
                for (int f = 0; f < MAXP; ++f)
                    if (row[f] >= 0) reinterpret_cast<B*>(d.d[f].hidden)[U(row[f])*h + j] = v;
            }
        }
    }
    // Every thread's remote stores precede thread 0's system fence via the
    // barrier (cumulativity, as in NCCL); the publish kernel's release store
    // runs after this kernel completes on the same stream.
    __syncthreads();
    if (threadIdx.x == 0) __threadfence_system();
}

// grid (n, chunks): out[t] = sum over FFN peers f (in order) of the returned
// row rowmap[f][t]; tokens routed nowhere (padding) get exact zeros. Same
// fp32 summation order as dc_mailbox (0 + p0 + p1 + ...), then RNE to bf16.
template <bool VECTOR>
__global__ void __launch_bounds__(ROW_THREADS)
combine_kernel(const B* ret, const int* ret_rows, const int* rowmap, U cap, U F,
               U h, B* out) {
    U t = blockIdx.x;
    int row[MAXP];
#pragma unroll
    for (int f = 0; f < MAXP; ++f) {
        row[f] = f < F ? rowmap[f*cap + t] : -1;
        // The FFN echoes the source token of every returned row.
        assert(row[f] < 0 || threadIdx.x || blockIdx.y
               || ret_rows[f*cap + row[f]] == static_cast<int>(t));
    }
    if (VECTOR) {
        U vectors = h / VEC;
        for (U j = blockIdx.y*blockDim.x + threadIdx.x; j < vectors; j += gridDim.y*blockDim.x) {
            float acc[VEC];
#pragma unroll
            for (int e = 0; e < VEC; ++e) acc[e] = 0.f;
#pragma unroll
            for (int f = 0; f < MAXP; ++f) {
                if (row[f] < 0) continue;
                uint4 v = reinterpret_cast<const uint4*>(ret)[(f*cap + U(row[f]))*vectors + j];
                const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&v);
#pragma unroll
                for (int e = 0; e < VEC/2; ++e) {
                    float2 x = __bfloat1622float2(p[e]);
                    acc[2*e] += x.x;
                    acc[2*e + 1] += x.y;
                }
            }
            uint4 o;
            __nv_bfloat162* q = reinterpret_cast<__nv_bfloat162*>(&o);
#pragma unroll
            for (int e = 0; e < VEC/2; ++e) q[e] = __floats2bfloat162_rn(acc[2*e], acc[2*e + 1]);
            reinterpret_cast<uint4*>(out + t*h)[j] = o;
        }
    } else {
        for (U j = blockIdx.y*blockDim.x + threadIdx.x; j < h; j += gridDim.y*blockDim.x) {
            float acc = 0.f;
#pragma unroll
            for (int f = 0; f < MAXP; ++f)
                if (row[f] >= 0) acc += __bfloat162float(ret[(f*cap + U(row[f]))*h + j]);
            out[t*h + j] = __float2bfloat16_rn(acc);
        }
    }
}

static bool aligned(U pointer) { return pointer % sizeof(uint4) == 0; }

// Scatter CTAs: enough to fill the GPU, few enough that the per-CTA system
// fence stays cheap. Fixed per process, so graph launch shapes depend on n only.
static U scatter_ctas() {
    static U ctas = [] {
        int device = 0, sms = 108;
        if (cudaGetDevice(&device) == cudaSuccess)
            cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device);
        const char* env = getenv("AFD_DC_FUSED_CTAS_PER_SM");
        int per_sm = env ? atoi(env) : 2;
        return static_cast<U>(sms * (per_sm > 0 ? per_sm : 2));
    }();
    return ctas;
}

#define STREAM reinterpret_cast<cudaStream_t>(stream)
extern "C" {
int fk_maxp() { return MAXP; }
const char* fk_error(int e) { return cudaGetErrorString(static_cast<cudaError_t>(e)); }

// ids64: 1 for int64 top-k ids, 0 for int32. `dests` is copied into the
// kernel parameters at launch (and into graph nodes at capture).
int fk_pack(U hidden, U ids, U ids64, U weights, U table, U experts, U n, U h, U k,
            U F, U rowmap, U cap, const Dests* dests, U stream) {
    if (F < 1 || F > MAXP || n > cap) return cudaErrorInvalidValue;
    auto* map = reinterpret_cast<int*>(rowmap);
    auto* tab = reinterpret_cast<const int*>(table);
    // Always launched, even for n == 0: it writes every destination's count.
    if (ids64)
        route_kernel<<<1, ROUTE_THREADS, 0, STREAM>>>(
            reinterpret_cast<const int64_t*>(ids), tab, experts, n, k, F, map, cap, *dests);
    else
        route_kernel<<<1, ROUTE_THREADS, 0, STREAM>>>(
            reinterpret_cast<const int32_t*>(ids), tab, experts, n, k, F, map, cap, *dests);
    if (!n) return cudaGetLastError();
    bool vector = h % VEC == 0 && aligned(hidden);
    for (U f = 0; f < F; ++f) vector = vector && aligned(dests->d[f].hidden);
    U units = vector ? h / VEC : h;
    U chunks = (units + ROW_THREADS - 1) / ROW_THREADS;
    U items = n * chunks;
    unsigned grid = static_cast<unsigned>(items < scatter_ctas() ? items : scatter_ctas());
    auto* x = reinterpret_cast<const B*>(hidden);
    auto* w = reinterpret_cast<const float*>(weights);
#define SCATTER(I, V) scatter_kernel<I, V><<<grid, ROW_THREADS, 0, STREAM>>>( \
        x, reinterpret_cast<const I*>(ids), w, tab, map, n, chunks, cap, F, h, k, *dests)
    if (ids64) { if (vector) SCATTER(int64_t, true); else SCATTER(int64_t, false); }
    else       { if (vector) SCATTER(int32_t, true); else SCATTER(int32_t, false); }
#undef SCATTER
    return cudaGetLastError();
}

// ret/ret_rows: this rank's return region for the slot (FFN f at row f*cap).
int fk_combine(U ret, U ret_rows, U rowmap, U cap, U F, U n, U h, U out, U stream) {
    if (F < 1 || F > MAXP || n > cap) return cudaErrorInvalidValue;
    if (!n) return cudaSuccess;
    bool vector = h % VEC == 0 && aligned(ret) && aligned(out);
    U units = vector ? h / VEC : h;
    // Local reads/writes only, no fence: one CTA per (token, chunk).
    dim3 grid(static_cast<unsigned>(n),
              static_cast<unsigned>((units + ROW_THREADS - 1) / ROW_THREADS));
    auto args = [&](auto kernel) {
        kernel<<<grid, ROW_THREADS, 0, STREAM>>>(
            reinterpret_cast<const B*>(ret), reinterpret_cast<const int*>(ret_rows),
            reinterpret_cast<const int*>(rowmap), cap, F, h, reinterpret_cast<B*>(out));
    };
    if (vector) args(combine_kernel<true>); else args(combine_kernel<false>);
    return cudaGetLastError();
}
}
