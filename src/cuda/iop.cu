#include "archzkp/iop/iop.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <cuda_runtime.h>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

namespace archzkp::cuda {

namespace {

inline void check_cuda(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string("CUDA error in ") + what + ": " + cudaGetErrorString(err));
    }
}

inline uint32_t host_ctz_u64(uint64_t x) noexcept {
    if (x == 0ULL) return 64U;
#if defined(__GNUC__) || defined(__clang__)
    return static_cast<uint32_t>(__builtin_ctzll(x));
#else
    uint32_t n = 0U;
    while ((x & 1ULL) == 0ULL) {
        x >>= 1U;
        ++n;
    }
    return n;
#endif
}

inline uint32_t host_popcount_u64(uint64_t x) noexcept {
#if defined(__GNUC__) || defined(__clang__)
    return static_cast<uint32_t>(__builtin_popcountll(x));
#else
    uint32_t n = 0U;
    while (x != 0ULL) {
        x &= (x - 1ULL);
        ++n;
    }
    return n;
#endif
}

template <typename T>
struct DeviceBuf {
    T* ptr = nullptr;
    size_t cap = 0;

    DeviceBuf() = default;
    explicit DeviceBuf(size_t count, const char* what) { alloc(count, what); }
    DeviceBuf(const DeviceBuf&) = delete;
    DeviceBuf& operator=(const DeviceBuf&) = delete;
    DeviceBuf(DeviceBuf&& o) noexcept : ptr(o.ptr), cap(o.cap) {
        o.ptr = nullptr;
        o.cap = 0;
    }
    DeviceBuf& operator=(DeviceBuf&& o) noexcept {
        if (this != &o) {
            reset();
            ptr = o.ptr;
            cap = o.cap;
            o.ptr = nullptr;
            o.cap = 0;
        }
        return *this;
    }
    ~DeviceBuf() { reset(); }

    void alloc(size_t count, const char* what) {
        reset();
        if (count > 0) {
            check_cuda(cudaMalloc(&ptr, count * sizeof(T)), what);
            cap = count;
        }
    }
    void ensure(size_t count, const char* what) {
        if (count > cap) {
            alloc(count, what);
        }
    }
    void reset() noexcept {
        if (ptr != nullptr) {
            (void)cudaFree(ptr);
            ptr = nullptr;
            cap = 0;
        }
    }
    T* get() const noexcept { return ptr; }
    size_t capacity() const noexcept { return cap; }
};

inline uint64_t query_free_vram_local() noexcept {
    size_t free_b = 0ULL;
    size_t total_b = 0ULL;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
        return 0ULL;
    }
    return static_cast<uint64_t>(free_b);
}

// Reusable 2 x 32 MiB double-buffered pinned staging pool for full PCIe Gen5 H2D throughput
// (<= 64 MiB host RAM, zero per-call cudaHostAlloc latency).
struct IopPinnedStagePool {
    static constexpr size_t kSlotBytes = 32ULL * 1024ULL * 1024ULL;
    std::mutex mu;
    bool initialized = false;
    uint8_t* slots[2] = {nullptr, nullptr};
    cudaStream_t def_stream = nullptr;
    cudaEvent_t events[2] = {nullptr, nullptr};

    void ensure_init() {
        if (initialized) return;
        for (int i = 0; i < 2; ++i) {
            check_cuda(cudaHostAlloc(&slots[i], kSlotBytes, cudaHostAllocDefault), "iop cudaHostAlloc");
            check_cuda(cudaEventCreateWithFlags(&events[i], cudaEventDisableTiming), "iop cudaEventCreate");
        }
        check_cuda(cudaStreamCreateWithFlags(&def_stream, cudaStreamDefault), "iop cudaStreamCreate");
        initialized = true;
    }
};

IopPinnedStagePool& iop_pinned_pool() {
    static IopPinnedStagePool* inst = new IopPinnedStagePool();
    return *inst;
}

void h2d_fast_on_stream(void* d_dst, const void* h_src, size_t bytes, cudaStream_t stream, const char* what) {
    if (bytes == 0ULL) return;
    if (bytes <= (2ULL << 20) && stream == nullptr) {
        check_cuda(cudaMemcpy(d_dst, h_src, bytes, cudaMemcpyHostToDevice), what);
        return;
    }
    auto& pool = iop_pinned_pool();
    std::lock_guard<std::mutex> lk(pool.mu);
    pool.ensure_init();
    cudaStream_t eff_stream = (stream != nullptr) ? stream : pool.def_stream;
    auto* dst_b = static_cast<uint8_t*>(d_dst);
    const auto* src_b = static_cast<const uint8_t*>(h_src);
    bool slot_pending[2] = {false, false};
    int cur = 0;
    for (size_t off = 0ULL; off < bytes; off += IopPinnedStagePool::kSlotBytes) {
        const size_t chunk = std::min(IopPinnedStagePool::kSlotBytes, bytes - off);
        if (slot_pending[cur]) {
            check_cuda(cudaEventSynchronize(pool.events[cur]), what);
            slot_pending[cur] = false;
        }
        parallel_host_memcpy_omp(pool.slots[cur], src_b + off, chunk);
        check_cuda(cudaMemcpyAsync(dst_b + off, pool.slots[cur], chunk, cudaMemcpyHostToDevice, eff_stream), what);
        check_cuda(cudaEventRecord(pool.events[cur], eff_stream), what);
        slot_pending[cur] = true;
        cur ^= 1;
    }
    for (int i = 0; i < 2; ++i) {
        if (slot_pending[i]) {
            check_cuda(cudaEventSynchronize(pool.events[i]), what);
        }
    }
}

inline void h2d_fast(void* d_dst, const void* h_src, size_t bytes, const char* what) {
    h2d_fast_on_stream(d_dst, h_src, bytes, nullptr, what);
}

struct ActiveGpuFpCache {
    const Fp* host_base = nullptr;
    size_t len = 0ULL;
    const Fp* dev_base = nullptr;
};

constexpr int kMaxActiveGpuFpCaches = 4;
thread_local ActiveGpuFpCache g_active_fp_caches[kMaxActiveGpuFpCaches]{};

inline const Fp* lookup_cached_gpu_fp(std::span<const Fp> s) noexcept {
    if (s.empty()) return nullptr;
    const uintptr_t p = reinterpret_cast<uintptr_t>(s.data());
    const uintptr_t s_b = s.size() * sizeof(Fp);
    for (int i = 0; i < kMaxActiveGpuFpCaches; ++i) {
        const auto& c = g_active_fp_caches[i];
        if (c.dev_base == nullptr) continue;
        const uintptr_t base = reinterpret_cast<uintptr_t>(c.host_base);
        const uintptr_t total_b = c.len * sizeof(Fp);
        if (p < base) continue;
        const uintptr_t diff = p - base;
        if (diff <= total_b && s_b <= total_b - diff && (diff % sizeof(Fp)) == 0U) {
            return c.dev_base + (diff / sizeof(Fp));
        }
    }
    return nullptr;
}

inline bool is_prog_fp_horner_compatible(std::span<const GpuPolyInst> prog) noexcept {
    uint32_t sp = 0U;
    bool has_horner = false;
    for (const auto& inst : prog) {
        switch (inst.op) {
            case GpuPolyOp::LOAD_PRIV:
            case GpuPolyOp::LOAD_PUB:
            case GpuPolyOp::CONST_FP:
            case GpuPolyOp::LOAD_TMP:
                if (sp >= 8U) return false;
                ++sp;
                break;
            case GpuPolyOp::CONST_EXT:
                return false;
            case GpuPolyOp::ADD:
            case GpuPolyOp::SUB:
            case GpuPolyOp::MUL:
                if (sp < 2U) return false;
                --sp;
                break;
            case GpuPolyOp::NEG:
            case GpuPolyOp::SQUARE:
            case GpuPolyOp::ONE_MINUS:
            case GpuPolyOp::SCALE_FP:
            case GpuPolyOp::ADD_FP:
                if (sp < 1U) return false;
                break;
            case GpuPolyOp::DUP:
                if (sp < 1U || sp >= 8U) return false;
                ++sp;
                break;
            case GpuPolyOp::SWAP:
                if (sp < 2U) return false;
                break;
            case GpuPolyOp::STORE_TMP:
                if (sp < 1U) return false;
                --sp;
                break;
            case GpuPolyOp::HORNER_STEP:
                if (!has_horner) {
                    if (sp != 2U) return false;
                    sp = 0U;
                    has_horner = true;
                } else {
                    if (sp != 1U) return false;
                    sp = 0U;
                }
                break;
            default:
                return false;
        }
    }
    return has_horner ? (sp == 0U) : (sp == 1U);
}

// ============================================================================
// Device Helpers: Warp Reduction & Fast Scalar Bit-Run Extraction (0 B Spills)
// ============================================================================

__device__ __forceinline__ ExtField dev_warp_reduce_ext(ExtField v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        const uint64_t r0 = __shfl_down_sync(0xFFFFFFFFU, v.c0.v, offset);
        const uint64_t r1 = __shfl_down_sync(0xFFFFFFFFU, v.c1.v, offset);
        const uint64_t r2 = __shfl_down_sync(0xFFFFFFFFU, v.c2.v, offset);
        v.c0 += Fp::from_raw_unchecked(r0);
        v.c1 += Fp::from_raw_unchecked(r1);
        v.c2 += Fp::from_raw_unchecked(r2);
    }
    return v;
}

__device__ __forceinline__ void dev_store_smem_ext(uint64_t* base, unsigned slot, const ExtField& e) {
    base[3U * slot + 0U] = e.c0.v;
    base[3U * slot + 1U] = e.c1.v;
    base[3U * slot + 2U] = e.c2.v;
}

__device__ __forceinline__ ExtField dev_load_smem_ext(const uint64_t* base, unsigned slot) {
    return ExtField(Fp::from_raw_unchecked(base[3U * slot + 0U]),
                    Fp::from_raw_unchecked(base[3U * slot + 1U]),
                    Fp::from_raw_unchecked(base[3U * slot + 2U]));
}

// Encodes up to 4 contiguous bit runs in scalar fields (zero indexed local arrays!).
struct BitRunDesc {
    uint64_t full_mask = 0ULL;
    uint64_t run_mask0 = 0ULL;
    uint64_t run_mask1 = 0ULL;
    uint64_t run_mask2 = 0ULL;
    uint64_t run_mask3 = 0ULL;
    uint8_t n_runs = 0U;  // 0=const, 1..4=runs, 255=identity, 254=generic __ffsll fallback
    uint8_t src_shift0 = 0U;
    uint8_t src_shift1 = 0U;
    uint8_t src_shift2 = 0U;
    uint8_t src_shift3 = 0U;
    uint8_t dst_shift0 = 0U;
    uint8_t dst_shift1 = 0U;
    uint8_t dst_shift2 = 0U;
    uint8_t dst_shift3 = 0U;
};

inline BitRunDesc make_bit_run_desc(uint64_t mask, uint32_t dom_bits) noexcept {
    BitRunDesc d{};
    d.full_mask = mask;
    if (mask == 0ULL) {
        d.n_runs = 0U;
        return d;
    }
    const uint64_t full_dom_mask = (dom_bits >= 64U) ? ~0ULL : ((1ULL << dom_bits) - 1ULL);
    if (mask == full_dom_mask) {
        d.n_runs = 255U;
        return d;
    }

    uint64_t rem = mask;
    uint32_t dst = 0U;
    uint32_t count = 0U;
    while (rem != 0ULL) {
        const uint32_t src = host_ctz_u64(rem);
        const uint64_t shifted = rem >> src;
        const uint64_t inv = ~shifted;
        const uint32_t width = (inv == 0ULL) ? (64U - src) : host_ctz_u64(inv);
        const uint64_t rmask = (width >= 64U) ? ~0ULL : ((1ULL << width) - 1ULL);
        if (count == 0U) {
            d.src_shift0 = static_cast<uint8_t>(src);
            d.dst_shift0 = static_cast<uint8_t>(dst);
            d.run_mask0 = rmask;
        } else if (count == 1U) {
            d.src_shift1 = static_cast<uint8_t>(src);
            d.dst_shift1 = static_cast<uint8_t>(dst);
            d.run_mask1 = rmask;
        } else if (count == 2U) {
            d.src_shift2 = static_cast<uint8_t>(src);
            d.dst_shift2 = static_cast<uint8_t>(dst);
            d.run_mask2 = rmask;
        } else if (count == 3U) {
            d.src_shift3 = static_cast<uint8_t>(src);
            d.dst_shift3 = static_cast<uint8_t>(dst);
            d.run_mask3 = rmask;
        } else {
            d.n_runs = 254U;
            return d;
        }
        ++count;
        dst += width;
        const uint64_t clear_bits = (width >= 64U) ? ~0ULL : (rmask << src);
        rem &= ~clear_bits;
    }
    d.n_runs = static_cast<uint8_t>(count);
    return d;
}

__device__ __forceinline__ uint64_t dev_compact_bits_fast(uint64_t x, const BitRunDesc& d) {
    if (d.n_runs == 255U) return x;
    if (d.n_runs == 0U) return 0ULL;
    if (d.n_runs == 1U) {
        return (x >> d.src_shift0) & d.run_mask0;
    }
    if (d.n_runs == 2U) {
        return (((x >> d.src_shift0) & d.run_mask0) << d.dst_shift0) |
               (((x >> d.src_shift1) & d.run_mask1) << d.dst_shift1);
    }
    if (d.n_runs == 3U) {
        return (((x >> d.src_shift0) & d.run_mask0) << d.dst_shift0) |
               (((x >> d.src_shift1) & d.run_mask1) << d.dst_shift1) |
               (((x >> d.src_shift2) & d.run_mask2) << d.dst_shift2);
    }
    if (d.n_runs == 4U) {
        return (((x >> d.src_shift0) & d.run_mask0) << d.dst_shift0) |
               (((x >> d.src_shift1) & d.run_mask1) << d.dst_shift1) |
               (((x >> d.src_shift2) & d.run_mask2) << d.dst_shift2) |
               (((x >> d.src_shift3) & d.run_mask3) << d.dst_shift3);
    }
    uint64_t m = d.full_mask;
    uint64_t res = 0ULL;
    uint32_t out_bit = 0U;
    while (m != 0ULL) {
        const uint32_t bit = static_cast<uint32_t>(__ffsll(static_cast<long long>(m)) - 1);
        res |= ((x >> bit) & 1ULL) << out_bit;
        ++out_bit;
        m &= (m - 1ULL);
    }
    return res;
}

// ============================================================================
// Core Folding & LogUp-GKR Layer Kernels
// ============================================================================

__global__ void fold_mle_ext_kernel(const ExtField* __restrict__ in_vals,
                                    size_t half,
                                    ExtField challenge,
                                    ExtField* __restrict__ out_vals) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = idx; i < half; i += stride) {
        const ExtField v0 = in_vals[2 * i];
        const ExtField v1 = in_vals[2 * i + 1];
        out_vals[i] = v0 + challenge * (v1 - v0);
    }
}

__global__ void lift_fold_mle_fp_kernel(const Fp* __restrict__ in_vals,
                                        size_t half,
                                        ExtField challenge,
                                        ExtField* __restrict__ out_vals) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = idx; i < half; i += stride) {
        const Fp v0 = in_vals[2 * i];
        const Fp v1 = in_vals[2 * i + 1];
        out_vals[i] = ExtField(v0) + challenge * (v1 - v0);
    }
}

__global__ void logup_gkr_fold4_kernel(const ExtField* __restrict__ p0_in,
                                       const ExtField* __restrict__ q0_in,
                                       const ExtField* __restrict__ p1_in,
                                       const ExtField* __restrict__ q1_in,
                                       size_t half,
                                       ExtField challenge,
                                       ExtField* __restrict__ p0_out,
                                       ExtField* __restrict__ q0_out,
                                       ExtField* __restrict__ p1_out,
                                       ExtField* __restrict__ q1_out) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = idx; i < half; i += stride) {
        const size_t i0 = 2 * i;
        const size_t i1 = i0 + 1;
        {
            const ExtField a = p0_in[i0];
            p0_out[i] = a + challenge * (p0_in[i1] - a);
        }
        {
            const ExtField a = q0_in[i0];
            q0_out[i] = a + challenge * (q0_in[i1] - a);
        }
        {
            const ExtField a = p1_in[i0];
            p1_out[i] = a + challenge * (p1_in[i1] - a);
        }
        {
            const ExtField a = q1_in[i0];
            q1_out[i] = a + challenge * (q1_in[i1] - a);
        }
    }
}

__global__ void logup_gkr_reduce_layer_kernel(const ExtField* __restrict__ p_in,
                                              const ExtField* __restrict__ q_in,
                                              size_t half,
                                              ExtField* __restrict__ p_out,
                                              ExtField* __restrict__ q_out) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t x = idx; x < half; x += stride) {
        const ExtField p0 = p_in[x];
        const ExtField q0 = q_in[x];
        const ExtField p1 = p_in[x + half];
        const ExtField q1 = q_in[x + half];
        p_out[x] = p0 * q1 + p1 * q0;
        q_out[x] = q0 * q1;
    }
}

__global__ __launch_bounds__(256) void logup_gkr_round_evals_kernel(const ExtField* __restrict__ p0,
                                                                    const ExtField* __restrict__ q0,
                                                                    const ExtField* __restrict__ p1,
                                                                    const ExtField* __restrict__ q1,
                                                                    const ExtField* __restrict__ eq_lo,
                                                                    const ExtField* __restrict__ eq_hi,
                                                                    size_t lo_mask,
                                                                    uint32_t log2_n_lo,
                                                                    size_t half,
                                                                    ExtField lambda_k,
                                                                    ExtField* __restrict__ block_out) {
    __shared__ uint64_t s_f0[8 * 3];
    __shared__ uint64_t s_f1[8 * 3];
    __shared__ uint64_t s_f2[8 * 3];

    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31U;
    const unsigned warp = tid >> 5U;
    const size_t gid = static_cast<size_t>(blockIdx.x) * blockDim.x + tid;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;

    ExtField acc0 = ExtField::zero();
    ExtField acc1 = ExtField::zero();
    ExtField acc2 = ExtField::zero();

    for (size_t idx = gid; idx < half; idx += stride) {
        const size_t lo = idx & lo_mask;
        const size_t hi = idx >> log2_n_lo;
        const ExtField w = eq_lo[lo] * eq_hi[hi];

        const size_t i0 = 2 * idx;
        const size_t i1 = i0 + 1;

        const ExtField p0_0 = p0[i0], p0_1 = p0[i1];
        const ExtField q0_0 = q0[i0], q0_1 = q0[i1];
        const ExtField p1_0 = p1[i0], p1_1 = p1[i1];
        const ExtField q1_0 = q1[i0], q1_1 = q1[i1];

        const ExtField v0 = (p0_0 * q1_0 + p1_0 * q0_0) + lambda_k * (q0_0 * q1_0);
        const ExtField v1 = (p0_1 * q1_1 + p1_1 * q0_1) + lambda_k * (q0_1 * q1_1);

        const ExtField p0_2 = (p0_1 + p0_1) - p0_0;
        const ExtField q0_2 = (q0_1 + q0_1) - q0_0;
        const ExtField p1_2 = (p1_1 + p1_1) - p1_0;
        const ExtField q1_2 = (q1_1 + q1_1) - q1_0;
        const ExtField v2 = (p0_2 * q1_2 + p1_2 * q0_2) + lambda_k * (q0_2 * q1_2);

        acc0 += w * v0;
        acc1 += w * v1;
        acc2 += w * v2;
    }

    acc0 = dev_warp_reduce_ext(acc0);
    acc1 = dev_warp_reduce_ext(acc1);
    acc2 = dev_warp_reduce_ext(acc2);

    if (lane == 0U) {
        dev_store_smem_ext(s_f0, warp, acc0);
        dev_store_smem_ext(s_f1, warp, acc1);
        dev_store_smem_ext(s_f2, warp, acc2);
    }
    __syncthreads();

    if (warp == 0U) {
        ExtField b0 = (lane < 8U) ? dev_load_smem_ext(s_f0, lane) : ExtField::zero();
        ExtField b1 = (lane < 8U) ? dev_load_smem_ext(s_f1, lane) : ExtField::zero();
        ExtField b2 = (lane < 8U) ? dev_load_smem_ext(s_f2, lane) : ExtField::zero();
        b0 = dev_warp_reduce_ext(b0);
        b1 = dev_warp_reduce_ext(b1);
        b2 = dev_warp_reduce_ext(b2);
        if (lane == 0U) {
            block_out[3 * blockIdx.x + 0] = b0;
            block_out[3 * blockIdx.x + 1] = b1;
            block_out[3 * blockIdx.x + 2] = b2;
        }
    }
}

// ============================================================================
// GPU-Resident Gruen ZeroCheck RPN Evaluator Kernels (0 B Spills on sm_90a)
// ============================================================================

struct GpuZcColMeta {
    BitRunDesc desc{};
    const Fp* fp_ptr = nullptr;
    const ExtField* ext_ptr = nullptr;
    uint8_t is_fp = 0U;
    uint8_t has_lsb = 0U;
};

// Pure-register 8-slot stack (scalar fields s0..s7 -> zero local-memory spills!)
struct RegStack8Ext {
    ExtField s0, s1, s2, s3, s4, s5, s6, s7;
    uint32_t sp = 0U;

    __device__ __forceinline__ void push(const ExtField& v) {
        if (sp == 0U) s0 = v;
        else if (sp == 1U) s1 = v;
        else if (sp == 2U) s2 = v;
        else if (sp == 3U) s3 = v;
        else if (sp == 4U) s4 = v;
        else if (sp == 5U) s5 = v;
        else if (sp == 6U) s6 = v;
        else s7 = v;
        ++sp;
    }

    __device__ __forceinline__ ExtField pop() {
        --sp;
        if (sp == 0U) return s0;
        if (sp == 1U) return s1;
        if (sp == 2U) return s2;
        if (sp == 3U) return s3;
        if (sp == 4U) return s4;
        if (sp == 5U) return s5;
        if (sp == 6U) return s6;
        return s7;
    }

    __device__ __forceinline__ ExtField peek() const {
        const uint32_t top = sp - 1U;
        if (top == 0U) return s0;
        if (top == 1U) return s1;
        if (top == 2U) return s2;
        if (top == 3U) return s3;
        if (top == 4U) return s4;
        if (top == 5U) return s5;
        if (top == 6U) return s6;
        return s7;
    }
};

struct TmpBank4Ext {
    ExtField t0, t1, t2, t3;

    __device__ __forceinline__ void store(uint32_t slot, const ExtField& v) {
        if (slot == 0U) t0 = v;
        else if (slot == 1U) t1 = v;
        else if (slot == 2U) t2 = v;
        else t3 = v;
    }

    __device__ __forceinline__ ExtField load(uint32_t slot) const {
        if (slot == 0U) return t0;
        if (slot == 1U) return t1;
        if (slot == 2U) return t2;
        return t3;
    }
};

struct RegStack8Fp {
    Fp s0, s1, s2, s3, s4, s5, s6, s7;
    uint32_t sp = 0U;

    __device__ __forceinline__ void push(Fp v) {
        if (sp == 0U) s0 = v;
        else if (sp == 1U) s1 = v;
        else if (sp == 2U) s2 = v;
        else if (sp == 3U) s3 = v;
        else if (sp == 4U) s4 = v;
        else if (sp == 5U) s5 = v;
        else if (sp == 6U) s6 = v;
        else s7 = v;
        ++sp;
    }

    __device__ __forceinline__ Fp pop() {
        --sp;
        if (sp == 0U) return s0;
        if (sp == 1U) return s1;
        if (sp == 2U) return s2;
        if (sp == 3U) return s3;
        if (sp == 4U) return s4;
        if (sp == 5U) return s5;
        if (sp == 6U) return s6;
        return s7;
    }

    __device__ __forceinline__ Fp peek() const {
        const uint32_t top = sp - 1U;
        if (top == 0U) return s0;
        if (top == 1U) return s1;
        if (top == 2U) return s2;
        if (top == 3U) return s3;
        if (top == 4U) return s4;
        if (top == 5U) return s5;
        if (top == 6U) return s6;
        return s7;
    }
};

struct TmpBank4Fp {
    Fp t0, t1, t2, t3;

    __device__ __forceinline__ void store(uint32_t slot, Fp v) {
        if (slot == 0U) t0 = v;
        else if (slot == 1U) t1 = v;
        else if (slot == 2U) t2 = v;
        else t3 = v;
    }

    __device__ __forceinline__ Fp load(uint32_t slot) const {
        if (slot == 0U) return t0;
        if (slot == 1U) return t1;
        if (slot == 2U) return t2;
        return t3;
    }
};

__device__ __forceinline__ ExtField dev_load_zc_col_ext(const GpuZcColMeta& m, uint64_t x, uint32_t k) {
    const uint64_t cidx = dev_compact_bits_fast(x, m.desc);
    if (m.is_fp != 0U) {
        if (m.has_lsb == 0U) {
            return ExtField(m.fp_ptr[cidx]);
        }
        const Fp v0 = m.fp_ptr[2ULL * cidx];
        if (k == 0U) return ExtField(v0);
        const Fp v1 = m.fp_ptr[2ULL * cidx + 1ULL];
        if (k == 1U) return ExtField(v1);
        const Fp d = v1 - v0;
        if (k == 2U) return ExtField(v1 + d);
        return ExtField(v1 + d + d);
    }
    if (m.has_lsb == 0U) {
        return m.ext_ptr[cidx];
    }
    const ExtField v0 = m.ext_ptr[2ULL * cidx];
    if (k == 0U) return v0;
    const ExtField v1 = m.ext_ptr[2ULL * cidx + 1ULL];
    if (k == 1U) return v1;
    const ExtField d = v1 - v0;
    if (k == 2U) return v1 + d;
    return v1 + d + d;
}

__device__ __forceinline__ Fp dev_load_zc_col_fp(const GpuZcColMeta& m, uint64_t x, uint32_t k) {
    const uint64_t cidx = dev_compact_bits_fast(x, m.desc);
    if (m.has_lsb == 0U) {
        return m.fp_ptr[cidx];
    }
    const Fp v0 = m.fp_ptr[2ULL * cidx];
    if (k == 0U) return v0;
    const Fp v1 = m.fp_ptr[2ULL * cidx + 1ULL];
    if (k == 1U) return v1;
    const Fp d = v1 - v0;
    if (k == 2U) return v1 + d;
    return v1 + d + d;
}

// Single shared ExtField*ExtField multiplier inside RPN loop guarantees 0 B spills on sm_90a!
template <bool IsEqMode>
__global__ __launch_bounds__(256) void zc_rpn_eval_ext_kernel(const GpuZcColMeta* __restrict__ priv_meta,
                                                              const GpuZcColMeta* __restrict__ pub_meta,
                                                              const GpuPolyInst* __restrict__ prog,
                                                              uint32_t prog_len,
                                                              uint32_t degree,
                                                              const ExtField* __restrict__ eq_lo,
                                                              const ExtField* __restrict__ eq_hi,
                                                              size_t lo_mask,
                                                              uint32_t log2_n_lo,
                                                              size_t half_dom,
                                                              ExtField* __restrict__ block_out) {
    __shared__ uint64_t s_f0[8 * 3];
    __shared__ uint64_t s_f1[8 * 3];
    __shared__ uint64_t s_f2[8 * 3];
    __shared__ uint64_t s_f3[8 * 3];

    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31U;
    const unsigned warp = tid >> 5U;
    const size_t gid = static_cast<size_t>(blockIdx.x) * blockDim.x + tid;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;

    ExtField acc0 = ExtField::zero();
    ExtField acc1 = ExtField::zero();
    ExtField acc2 = ExtField::zero();
    ExtField acc3 = ExtField::zero();

    for (size_t idx = gid; idx < half_dom; idx += stride) {
        const uint64_t x = static_cast<uint64_t>(idx);
        ExtField w = ExtField::one();
        if constexpr (IsEqMode) {
            w = eq_lo[idx & lo_mask] * eq_hi[idx >> log2_n_lo];
        }

#pragma unroll 1
        for (uint32_t k = 0U; k <= degree; ++k) {
            RegStack8Ext st{};
            TmpBank4Ext tmps{};

#pragma unroll 1
            for (uint32_t pc = 0U; pc < prog_len; ++pc) {
                const GpuPolyInst inst = prog[pc];
                bool do_mul = false;
                bool has_add = false;
                ExtField mul_a = ExtField::zero();
                ExtField mul_b = ExtField::zero();
                ExtField mul_add = ExtField::zero();

                switch (inst.op) {
                    case GpuPolyOp::LOAD_PRIV:
                        st.push(dev_load_zc_col_ext(priv_meta[inst.arg], x, k));
                        break;
                    case GpuPolyOp::LOAD_PUB:
                        st.push(dev_load_zc_col_ext(pub_meta[inst.arg], x, k));
                        break;
                    case GpuPolyOp::CONST_EXT:
                        st.push(inst.imm);
                        break;
                    case GpuPolyOp::CONST_FP:
                        st.push(ExtField(inst.imm.c0));
                        break;
                    case GpuPolyOp::ADD: {
                        const ExtField b = st.pop();
                        const ExtField a = st.pop();
                        st.push(a + b);
                        break;
                    }
                    case GpuPolyOp::SUB: {
                        const ExtField b = st.pop();
                        const ExtField a = st.pop();
                        st.push(a - b);
                        break;
                    }
                    case GpuPolyOp::MUL:
                        mul_b = st.pop();
                        mul_a = st.pop();
                        do_mul = true;
                        break;
                    case GpuPolyOp::NEG:
                        st.push(-st.pop());
                        break;
                    case GpuPolyOp::DUP:
                        st.push(st.peek());
                        break;
                    case GpuPolyOp::SWAP: {
                        const ExtField b = st.pop();
                        const ExtField a = st.pop();
                        st.push(b);
                        st.push(a);
                        break;
                    }
                    case GpuPolyOp::SQUARE:
                        mul_a = st.pop();
                        mul_b = mul_a;
                        do_mul = true;
                        break;
                    case GpuPolyOp::ONE_MINUS:
                        st.push(ExtField::one() - st.pop());
                        break;
                    case GpuPolyOp::SCALE_FP:
                        st.push(st.pop() * inst.imm.c0);
                        break;
                    case GpuPolyOp::ADD_FP: {
                        ExtField a = st.pop();
                        a.c0 += inst.imm.c0;
                        st.push(a);
                        break;
                    }
                    case GpuPolyOp::HORNER_STEP:
                        mul_add = st.pop();
                        mul_a = st.pop();
                        mul_b = inst.imm;
                        do_mul = true;
                        has_add = true;
                        break;
                    case GpuPolyOp::STORE_TMP:
                        tmps.store(inst.arg, st.pop());
                        break;
                    case GpuPolyOp::LOAD_TMP:
                        st.push(tmps.load(inst.arg));
                        break;
                }
                if (do_mul) {
                    ExtField prod;
                    const bool a_fp = (mul_a.c1.v == 0ULL && mul_a.c2.v == 0ULL);
                    const bool b_fp = (mul_b.c1.v == 0ULL && mul_b.c2.v == 0ULL);
                    if (a_fp && b_fp) {
                        prod = ExtField(mul_a.c0 * mul_b.c0);
                    } else if (a_fp) {
                        prod = mul_b * mul_a.c0;
                    } else if (b_fp) {
                        prod = mul_a * mul_b.c0;
                    } else {
                        prod = mul_a * mul_b;
                    }
                    if (has_add) prod += mul_add;
                    st.push(prod);
                }
            }

            ExtField val = st.pop();
            if constexpr (IsEqMode) {
                val = w * val;
            }
            if (k == 0U) acc0 += val;
            else if (k == 1U) acc1 += val;
            else if (k == 2U) acc2 += val;
            else acc3 += val;
        }
    }

    acc0 = dev_warp_reduce_ext(acc0);
    acc1 = dev_warp_reduce_ext(acc1);
    acc2 = dev_warp_reduce_ext(acc2);
    acc3 = dev_warp_reduce_ext(acc3);

    if (lane == 0U) {
        dev_store_smem_ext(s_f0, warp, acc0);
        dev_store_smem_ext(s_f1, warp, acc1);
        dev_store_smem_ext(s_f2, warp, acc2);
        dev_store_smem_ext(s_f3, warp, acc3);
    }
    __syncthreads();

    if (warp == 0U) {
        ExtField b0 = (lane < 8U) ? dev_load_smem_ext(s_f0, lane) : ExtField::zero();
        ExtField b1 = (lane < 8U) ? dev_load_smem_ext(s_f1, lane) : ExtField::zero();
        ExtField b2 = (lane < 8U) ? dev_load_smem_ext(s_f2, lane) : ExtField::zero();
        ExtField b3 = (lane < 8U) ? dev_load_smem_ext(s_f3, lane) : ExtField::zero();
        b0 = dev_warp_reduce_ext(b0);
        b1 = dev_warp_reduce_ext(b1);
        b2 = dev_warp_reduce_ext(b2);
        b3 = dev_warp_reduce_ext(b3);
        if (lane == 0U) {
            block_out[4 * blockIdx.x + 0] = b0;
            block_out[4 * blockIdx.x + 1] = b1;
            block_out[4 * blockIdx.x + 2] = b2;
            block_out[4 * blockIdx.x + 3] = b3;
        }
    }
}

// Fast Delayed-Extension Pure-Fp RPN Kernel (used whenever all columns are still Fp and prog has no Ext ops!)
template <bool IsEqMode>
__global__ __launch_bounds__(256, 2) void zc_rpn_eval_fp_kernel(const GpuZcColMeta* __restrict__ priv_meta,
                                                                 const GpuZcColMeta* __restrict__ pub_meta,
                                                                 const GpuPolyInst* __restrict__ prog,
                                                                 uint32_t prog_len,
                                                                 uint32_t degree,
                                                                 const ExtField* __restrict__ eq_lo,
                                                                 const ExtField* __restrict__ eq_hi,
                                                                 size_t lo_mask,
                                                                 uint32_t log2_n_lo,
                                                                 size_t half_dom,
                                                                 ExtField* __restrict__ block_out) {
    __shared__ uint64_t s_f0[8 * 3];
    __shared__ uint64_t s_f1[8 * 3];
    __shared__ uint64_t s_f2[8 * 3];
    __shared__ uint64_t s_f3[8 * 3];

    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31U;
    const unsigned warp = tid >> 5U;
    const size_t gid = static_cast<size_t>(blockIdx.x) * blockDim.x + tid;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;

    ExtField acc0 = ExtField::zero();
    ExtField acc1 = ExtField::zero();
    ExtField acc2 = ExtField::zero();
    ExtField acc3 = ExtField::zero();

    for (size_t idx = gid; idx < half_dom; idx += stride) {
        const uint64_t x = static_cast<uint64_t>(idx);
        ExtField w = ExtField::one();
        if constexpr (IsEqMode) {
            w = eq_lo[idx & lo_mask] * eq_hi[idx >> log2_n_lo];
        }

#pragma unroll 1
        for (uint32_t k = 0U; k <= degree; ++k) {
            RegStack8Fp st{};
            TmpBank4Fp tmps{};
            ExtField horner_acc = ExtField::zero();
            bool horner_started = false;

#pragma unroll 1
            for (uint32_t pc = 0U; pc < prog_len; ++pc) {
                const GpuPolyInst inst = prog[pc];
                switch (inst.op) {
                    case GpuPolyOp::LOAD_PRIV:
                        st.push(dev_load_zc_col_fp(priv_meta[inst.arg], x, k));
                        break;
                    case GpuPolyOp::LOAD_PUB:
                        st.push(dev_load_zc_col_fp(pub_meta[inst.arg], x, k));
                        break;
                    case GpuPolyOp::CONST_FP:
                        st.push(inst.imm.c0);
                        break;
                    case GpuPolyOp::ADD: {
                        const Fp b = st.pop();
                        const Fp a = st.pop();
                        st.push(a + b);
                        break;
                    }
                    case GpuPolyOp::SUB: {
                        const Fp b = st.pop();
                        const Fp a = st.pop();
                        st.push(a - b);
                        break;
                    }
                    case GpuPolyOp::MUL: {
                        const Fp b = st.pop();
                        const Fp a = st.pop();
                        st.push(a * b);
                        break;
                    }
                    case GpuPolyOp::NEG:
                        st.push(-st.pop());
                        break;
                    case GpuPolyOp::DUP:
                        st.push(st.peek());
                        break;
                    case GpuPolyOp::SWAP: {
                        const Fp b = st.pop();
                        const Fp a = st.pop();
                        st.push(b);
                        st.push(a);
                        break;
                    }
                    case GpuPolyOp::SQUARE: {
                        const Fp a = st.pop();
                        st.push(a * a);
                        break;
                    }
                    case GpuPolyOp::ONE_MINUS:
                        st.push(Fp::one() - st.pop());
                        break;
                    case GpuPolyOp::SCALE_FP:
                        st.push(st.pop() * inst.imm.c0);
                        break;
                    case GpuPolyOp::ADD_FP:
                        st.push(st.pop() + inst.imm.c0);
                        break;
                    case GpuPolyOp::HORNER_STEP: {
                        const Fp r_lo = st.pop();
                        if (!horner_started) {
                            const Fp r_hi = st.pop();
                            horner_acc = inst.imm * r_hi;
                            horner_acc.c0 += r_lo;
                            horner_started = true;
                        } else {
                            horner_acc = horner_acc * inst.imm;
                            horner_acc.c0 += r_lo;
                        }
                        break;
                    }
                    case GpuPolyOp::STORE_TMP:
                        tmps.store(inst.arg, st.pop());
                        break;
                    case GpuPolyOp::LOAD_TMP:
                        st.push(tmps.load(inst.arg));
                        break;
                    default:
                        break;
                }
            }

            if (horner_started) {
                ExtField term = horner_acc;
                if constexpr (IsEqMode) {
                    term = w * horner_acc;
                }
                if (k == 0U) acc0 += term;
                else if (k == 1U) acc1 += term;
                else if (k == 2U) acc2 += term;
                else acc3 += term;
            } else {
                const Fp val = st.pop();
                if constexpr (IsEqMode) {
                    const ExtField term = w * val;
                    if (k == 0U) acc0 += term;
                    else if (k == 1U) acc1 += term;
                    else if (k == 2U) acc2 += term;
                    else acc3 += term;
                } else {
                    if (k == 0U) acc0.c0 += val;
                    else if (k == 1U) acc1.c0 += val;
                    else if (k == 2U) acc2.c0 += val;
                    else acc3.c0 += val;
                }
            }
        }
    }

    acc0 = dev_warp_reduce_ext(acc0);
    acc1 = dev_warp_reduce_ext(acc1);
    acc2 = dev_warp_reduce_ext(acc2);
    acc3 = dev_warp_reduce_ext(acc3);

    if (lane == 0U) {
        dev_store_smem_ext(s_f0, warp, acc0);
        dev_store_smem_ext(s_f1, warp, acc1);
        dev_store_smem_ext(s_f2, warp, acc2);
        dev_store_smem_ext(s_f3, warp, acc3);
    }
    __syncthreads();

    if (warp == 0U) {
        ExtField b0 = (lane < 8U) ? dev_load_smem_ext(s_f0, lane) : ExtField::zero();
        ExtField b1 = (lane < 8U) ? dev_load_smem_ext(s_f1, lane) : ExtField::zero();
        ExtField b2 = (lane < 8U) ? dev_load_smem_ext(s_f2, lane) : ExtField::zero();
        ExtField b3 = (lane < 8U) ? dev_load_smem_ext(s_f3, lane) : ExtField::zero();
        b0 = dev_warp_reduce_ext(b0);
        b1 = dev_warp_reduce_ext(b1);
        b2 = dev_warp_reduce_ext(b2);
        b3 = dev_warp_reduce_ext(b3);
        if (lane == 0U) {
            block_out[4 * blockIdx.x + 0] = b0;
            block_out[4 * blockIdx.x + 1] = b1;
            block_out[4 * blockIdx.x + 2] = b2;
            block_out[4 * blockIdx.x + 3] = b3;
        }
    }
}

// ============================================================================
// GPU LogUp-GKR Leaf Materialization + Fused Reduction Kernels
// ============================================================================

struct GpuLogUpColDev {
    BitRunDesc desc{};
    const Fp* fp_ptr = nullptr;
    const ExtField* ext_ptr = nullptr;
    const ExtField* kron_lo_ptr = nullptr;
    const ExtField* kron_hi_ptr = nullptr;
    uint64_t kron_lo_mask = 0ULL;
    uint32_t kron_m_lo = 0U;
    Fp scale = Fp::one();
    Fp shift = Fp::zero();
    Fp pair_scale = Fp::zero();
    Fp pair_shift = Fp::zero();
    ExtField pair_ext_scale0 = ExtField::zero();
    ExtField pair_ext_scale1 = ExtField::zero();
    uint64_t half_mask = 0ULL;
    uint64_t valid_len = ~0ULL;    // Jagged resident Fp length (< logical_sub_sz => implicit zero padding!)
    size_t strip_take = 0ULL;
    uint8_t is_fp = 1U;
    uint8_t is_strip_contig = 0U;  // 0=resident, 1=full-streamed(2*take), 2=half-streamed(1*take)
    uint8_t has_msb_pair = 0U;     // 0=none, 1=Fp pair, 2=Ext pair
    uint8_t col_mode = 0U;         // 0=table, 1=Kronecker eq_lo*eq_hi, 2=physical_index
};

__device__ __forceinline__ ExtField dev_eval_logup_col(const GpuLogUpColDev& c,
                                                       uint64_t row_idx,
                                                       size_t strip_pos) {
    if (c.col_mode == 1U) {
        const uint64_t idx = dev_compact_bits_fast(row_idx, c.desc);
        ExtField v = c.kron_lo_ptr[idx & c.kron_lo_mask] * c.kron_hi_ptr[idx >> c.kron_m_lo];
        if (c.has_msb_pair == 2U) {
            const bool hi = ((row_idx & c.half_mask) != 0ULL);
            v = v * (hi ? c.pair_ext_scale1 : c.pair_ext_scale0);
        }
        return v + ExtField(c.shift);
    }
    if (c.col_mode == 2U) {
        const uint64_t idx = dev_compact_bits_fast(row_idx, c.desc);
        return ExtField(Fp::from_raw_unchecked(idx) * c.scale + c.shift);
    }
    const uint64_t idx =
        (c.is_strip_contig == 1U)
            ? static_cast<uint64_t>(strip_pos)
            : ((c.is_strip_contig == 2U)
                   ? static_cast<uint64_t>((strip_pos >= c.strip_take) ? (strip_pos - c.strip_take) : strip_pos)
                   : dev_compact_bits_fast(row_idx, c.desc));
    if (c.is_fp != 0U) {
        const bool hi = (c.has_msb_pair == 1U) && ((row_idx & c.half_mask) != 0ULL);
        const Fp sc = hi ? c.pair_scale : c.scale;
        const Fp sh = hi ? c.pair_shift : c.shift;
        const Fp raw = (idx < c.valid_len) ? c.fp_ptr[idx] : Fp::zero();
        return ExtField(raw * sc + sh);
    }
    if (c.has_msb_pair == 2U) {
        const bool hi = ((row_idx & c.half_mask) != 0ULL);
        return c.ext_ptr[idx] * (hi ? c.pair_ext_scale1 : c.pair_ext_scale0) + ExtField(c.shift);
    }
    return c.ext_ptr[idx] * c.scale + ExtField(c.shift);
}

__device__ __forceinline__ Fp dev_eval_logup_col_fp(const GpuLogUpColDev& c,
                                                    uint64_t row_idx,
                                                    size_t strip_pos) {
    if (c.col_mode == 2U) {
        const uint64_t idx = dev_compact_bits_fast(row_idx, c.desc);
        return Fp::from_raw_unchecked(idx) * c.scale + c.shift;
    }
    const uint64_t idx =
        (c.is_strip_contig == 1U)
            ? static_cast<uint64_t>(strip_pos)
            : ((c.is_strip_contig == 2U)
                   ? static_cast<uint64_t>((strip_pos >= c.strip_take) ? (strip_pos - c.strip_take) : strip_pos)
                   : dev_compact_bits_fast(row_idx, c.desc));
    const bool hi = (c.has_msb_pair == 1U) && ((row_idx & c.half_mask) != 0ULL);
    const Fp sc = hi ? c.pair_scale : c.scale;
    const Fp sh = hi ? c.pair_shift : c.shift;
    const Fp raw = (idx < c.valid_len) ? c.fp_ptr[idx] : Fp::zero();
    return raw * sc + sh;
}

// Fused bottom-layer Round-0 eval kernel for unit-numerator Fp trees (LU[9] T_u16!):
//   p0 = p1 = 1, q0(t) = gamma - v0(t), q1(t) = gamma - v1(t)
//   F(t) = (q0(t) + q1(t)) + lambda * q0(t) * q1(t) = alpha - beta * (v0(t) + v1(t)) + lambda * (v0(t) * v1(t))
// where alpha = 2*gamma + lambda*gamma^2, beta = 1 + lambda*gamma (ZERO strip writes, ZERO Ext*Ext inside F(t)!).
__global__ __launch_bounds__(256) void logup_gkr_bottom_r0_eval_unit_fp_kernel(
    GpuLogUpColDev col0,
    uint64_t half,
    uint64_t pair_off,
    size_t pair_take,
    const ExtField* __restrict__ eq_lo,
    const ExtField* __restrict__ eq_hi,
    size_t lo_mask,
    uint32_t log2_n_lo,
    ExtField alpha_c,
    ExtField beta_c,
    ExtField lambda_k,
    ExtField* __restrict__ block_out) {
    __shared__ uint64_t s_f0[8 * 3];
    __shared__ uint64_t s_f1[8 * 3];
    __shared__ uint64_t s_f2[8 * 3];

    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31U;
    const unsigned warp = tid >> 5U;
    const size_t gid = static_cast<size_t>(blockIdx.x) * blockDim.x + tid;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    const size_t elem_take = 2ULL * pair_take;

    ExtField acc0 = ExtField::zero();
    ExtField acc1 = ExtField::zero();
    ExtField acc2 = ExtField::zero();

    for (size_t t = gid; t < pair_take; t += stride) {
        const ExtField w = eq_lo[t & lo_mask] * eq_hi[t >> log2_n_lo];
        const uint64_t j0 = 2ULL * (pair_off + static_cast<uint64_t>(t));
        const uint64_t j1 = j0 + 1ULL;
        const size_t sp0 = 2ULL * t;
        const size_t sp1 = sp0 + 1ULL;

        const Fp v0_0 = dev_eval_logup_col_fp(col0, j0, sp0);
        const Fp v0_1 = dev_eval_logup_col_fp(col0, j1, sp1);
        const Fp v1_0 = dev_eval_logup_col_fp(col0, half + j0, elem_take + sp0);
        const Fp v1_1 = dev_eval_logup_col_fp(col0, half + j1, elem_take + sp1);
        const Fp v0_2 = (v0_1 + v0_1) - v0_0;
        const Fp v1_2 = (v1_1 + v1_1) - v1_0;

        const ExtField f0 = alpha_c - beta_c * (v0_0 + v1_0) + lambda_k * (v0_0 * v1_0);
        const ExtField f1 = alpha_c - beta_c * (v0_1 + v1_1) + lambda_k * (v0_1 * v1_1);
        const ExtField f2 = alpha_c - beta_c * (v0_2 + v1_2) + lambda_k * (v0_2 * v1_2);

        acc0 += w * f0;
        acc1 += w * f1;
        acc2 += w * f2;
    }

    acc0 = dev_warp_reduce_ext(acc0);
    acc1 = dev_warp_reduce_ext(acc1);
    acc2 = dev_warp_reduce_ext(acc2);
    if (lane == 0U) {
        dev_store_smem_ext(s_f0, warp, acc0);
        dev_store_smem_ext(s_f1, warp, acc1);
        dev_store_smem_ext(s_f2, warp, acc2);
    }
    __syncthreads();

    if (warp == 0U) {
        ExtField b0 = (lane < 8U) ? dev_load_smem_ext(s_f0, lane) : ExtField::zero();
        ExtField b1 = (lane < 8U) ? dev_load_smem_ext(s_f1, lane) : ExtField::zero();
        ExtField b2 = (lane < 8U) ? dev_load_smem_ext(s_f2, lane) : ExtField::zero();
        b0 = dev_warp_reduce_ext(b0);
        b1 = dev_warp_reduce_ext(b1);
        b2 = dev_warp_reduce_ext(b2);
        if (lane == 0U) {
            block_out[3U * blockIdx.x + 0U] = b0;
            block_out[3U * blockIdx.x + 1U] = b1;
            block_out[3U * blockIdx.x + 2U] = b2;
        }
    }
}

// Fused bottom-layer Round-0 fold kernel for unit-numerator Fp trees (ZERO strip buffers, ZERO Ext*Ext muls!):
__global__ __launch_bounds__(256) void logup_gkr_bottom_r0_fold_unit_fp_kernel(
    GpuLogUpColDev col0,
    uint64_t half,
    uint64_t pair_off,
    size_t pair_take,
    ExtField gamma,
    ExtField gamma_r,
    ExtField* __restrict__ p0_out,
    ExtField* __restrict__ q0_out,
    ExtField* __restrict__ p1_out,
    ExtField* __restrict__ q1_out) {
    const size_t gid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    const size_t elem_take = 2ULL * pair_take;
    const ExtField one = ExtField::one();

    for (size_t t = gid; t < pair_take; t += stride) {
        const uint64_t j0 = 2ULL * (pair_off + static_cast<uint64_t>(t));
        const uint64_t j1 = j0 + 1ULL;
        const size_t sp0 = 2ULL * t;
        const size_t sp1 = sp0 + 1ULL;

        const Fp v0_0 = dev_eval_logup_col_fp(col0, j0, sp0);
        const Fp v0_1 = dev_eval_logup_col_fp(col0, j1, sp1);
        const Fp v1_0 = dev_eval_logup_col_fp(col0, half + j0, elem_take + sp0);
        const Fp v1_1 = dev_eval_logup_col_fp(col0, half + j1, elem_take + sp1);

        ExtField q0 = gamma;
        q0.c0 -= v0_0;
        ExtField q1 = gamma;
        q1.c0 -= v1_0;

        p0_out[t] = one;
        p1_out[t] = one;
        q0_out[t] = q0 + gamma_r * (v0_0 - v0_1);
        q1_out[t] = q1 + gamma_r * (v1_0 - v1_1);
    }
}

// Fast unit-numerator Fp leaf + Layer-(ell-1) fused reduction kernel (zero ExtField*ExtField muls!):
//   p0 = p1 = 1, q0 = gamma - v0, q1 = gamma - v1
//   p_out = 2*gamma - (v0 + v1),  q_out = gamma^2 - gamma*(v0 + v1) + v0*v1
__global__ void logup_gkr_leaf_reduce_unit_fp_kernel(GpuLogUpColDev col0,
                                                     uint64_t half,
                                                     uint64_t strip_off,
                                                     size_t strip_take,
                                                     ExtField gamma,
                                                     ExtField two_gamma,
                                                     ExtField gamma2,
                                                     uint8_t gamma_is_base,
                                                     ExtField* __restrict__ p_out,
                                                     ExtField* __restrict__ q_out,
                                                     uint32_t* __restrict__ d_pole) {
    const size_t gid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t t = gid; t < strip_take; t += stride) {
        const uint64_t i0 = strip_off + static_cast<uint64_t>(t);
        const uint64_t i1 = i0 + half;
        const Fp v0 = dev_eval_logup_col_fp(col0, i0, t);
        const Fp v1 = dev_eval_logup_col_fp(col0, i1, strip_take + t);
        if (gamma_is_base != 0U && (gamma.c0 == v0 || gamma.c0 == v1)) {
            atomicOr(d_pole, 1U);
        }
        const Fp s = v0 + v1;
        const Fp pr = v0 * v1;
        ExtField po = two_gamma;
        po.c0 -= s;
        ExtField qo = gamma2 - gamma * s;
        qo.c0 += pr;
        p_out[t] = po;
        q_out[t] = qo;
    }
}

// General fused leaf + Layer-(ell-1) reduction kernel (d_col <= 16, arbitrary Fp/ExtField + p_col + negate_p)
__global__ void logup_gkr_leaf_reduce_general_kernel(const GpuLogUpColDev* __restrict__ val_cols,
                                                     uint32_t d_col,
                                                     const ExtField* __restrict__ alphas,
                                                     GpuLogUpColDev p_col,
                                                     uint8_t p_is_const_one,
                                                     uint8_t negate_p,
                                                     uint64_t half,
                                                     uint64_t strip_off,
                                                     size_t strip_take,
                                                     ExtField gamma,
                                                     ExtField* __restrict__ p_out,
                                                     ExtField* __restrict__ q_out,
                                                     uint32_t* __restrict__ d_pole) {
    const size_t gid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t t = gid; t < strip_take; t += stride) {
        const uint64_t i0 = strip_off + static_cast<uint64_t>(t);
        const uint64_t i1 = i0 + half;

        ExtField val0 = dev_eval_logup_col(val_cols[0], i0, t);
        ExtField val1 = dev_eval_logup_col(val_cols[0], i1, strip_take + t);
        for (uint32_t c = 1U; c < d_col; ++c) {
            const ExtField al = alphas[c - 1U];
            val0 += al * dev_eval_logup_col(val_cols[c], i0, t);
            val1 += al * dev_eval_logup_col(val_cols[c], i1, strip_take + t);
        }
        const ExtField q0 = gamma - val0;
        const ExtField q1 = gamma - val1;
        if (q0.is_zero() || q1.is_zero()) {
            atomicOr(d_pole, 1U);
        }

        ExtField p0 = (p_is_const_one != 0U) ? ExtField::one() : dev_eval_logup_col(p_col, i0, t);
        ExtField p1 = (p_is_const_one != 0U) ? ExtField::one() : dev_eval_logup_col(p_col, i1, strip_take + t);
        if (negate_p != 0U) {
            p0 = -p0;
            p1 = -p1;
        }
        p_out[t] = p0 * q1 + p1 * q0;
        q_out[t] = q0 * q1;
    }
}

// Fast unit-numerator Fp leaf-strip materializer for Layer k = ell - 1 Round 0!
__global__ void logup_gkr_leaf_strip_unit_fp_kernel(GpuLogUpColDev col0,
                                                    uint64_t half,
                                                    uint64_t elem_off,
                                                    size_t elem_take,
                                                    ExtField gamma,
                                                    ExtField* __restrict__ p0_out,
                                                    ExtField* __restrict__ q0_out,
                                                    ExtField* __restrict__ p1_out,
                                                    ExtField* __restrict__ q1_out) {
    const size_t gid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    const ExtField one = ExtField::one();
    for (size_t t = gid; t < elem_take; t += stride) {
        const uint64_t i0 = elem_off + static_cast<uint64_t>(t);
        const uint64_t i1 = i0 + half;
        const Fp v0 = dev_eval_logup_col_fp(col0, i0, t);
        const Fp v1 = dev_eval_logup_col_fp(col0, i1, elem_take + t);
        p0_out[t] = one;
        p1_out[t] = one;
        ExtField q0 = gamma;
        q0.c0 -= v0;
        ExtField q1 = gamma;
        q1.c0 -= v1;
        q0_out[t] = q0;
        q1_out[t] = q1;
    }
}

// General leaf-strip materializer for Layer k = ell - 1 Round 0
__global__ void logup_gkr_leaf_strip_general_kernel(const GpuLogUpColDev* __restrict__ val_cols,
                                                    uint32_t d_col,
                                                    const ExtField* __restrict__ alphas,
                                                    GpuLogUpColDev p_col,
                                                    uint8_t p_is_const_one,
                                                    uint8_t negate_p,
                                                    uint64_t half,
                                                    uint64_t elem_off,
                                                    size_t elem_take,
                                                    ExtField gamma,
                                                    ExtField* __restrict__ p0_out,
                                                    ExtField* __restrict__ q0_out,
                                                    ExtField* __restrict__ p1_out,
                                                    ExtField* __restrict__ q1_out) {
    const size_t gid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t t = gid; t < elem_take; t += stride) {
        const uint64_t i0 = elem_off + static_cast<uint64_t>(t);
        const uint64_t i1 = i0 + half;

        ExtField val0 = dev_eval_logup_col(val_cols[0], i0, t);
        ExtField val1 = dev_eval_logup_col(val_cols[0], i1, elem_take + t);
        for (uint32_t c = 1U; c < d_col; ++c) {
            const ExtField al = alphas[c - 1U];
            val0 += al * dev_eval_logup_col(val_cols[c], i0, t);
            val1 += al * dev_eval_logup_col(val_cols[c], i1, elem_take + t);
        }
        ExtField p0 = (p_is_const_one != 0U) ? ExtField::one() : dev_eval_logup_col(p_col, i0, t);
        ExtField p1 = (p_is_const_one != 0U) ? ExtField::one() : dev_eval_logup_col(p_col, i1, elem_take + t);
        if (negate_p != 0U) {
            p0 = -p0;
            p1 = -p1;
        }
        p0_out[t] = p0;
        q0_out[t] = gamma - val0;
        p1_out[t] = p1;
        q1_out[t] = gamma - val1;
    }
}

// Helper managing raw source columns on GPU (resident when small/broadcast, streamed in strips when huge!)
// Supports jagged zero-padded trailing slices where host_src.{fp,ext}_data.size() < logical_sub_sz!
struct DeviceLogUpColHolder {
    GpuLogUpColSource host_src{};
    DeviceBuf<Fp> d_fp;
    const Fp* cached_fp_ptr = nullptr;
    DeviceBuf<ExtField> d_ext;
    DeviceBuf<ExtField> d_kron_lo;
    DeviceBuf<ExtField> d_kron_hi;
    uint8_t stream_mode = 0U;  // 0=resident, 1=full-streamed(2*take), 2=half-streamed(1*take)
    uint32_t ell = 0U;
    uint64_t logical_sub_sz = 0ULL;

    template <typename T>
    static void copy_padded_strip(T* dst,
                                  std::span<const T> host_span,
                                  uint64_t start_idx,
                                  size_t take,
                                  const char* what) {
        const size_t avail = (start_idx < static_cast<uint64_t>(host_span.size()))
                                 ? std::min<size_t>(take, host_span.size() - static_cast<size_t>(start_idx))
                                 : 0ULL;
        if (avail > 0ULL) {
            h2d_fast(dst, host_span.data() + static_cast<size_t>(start_idx), avail * sizeof(T), what);
        }
        if (avail < take) {
            check_cuda(cudaMemset(dst + avail, 0, (take - avail) * sizeof(T)), what);
        }
    }

    void init(const GpuLogUpColSource& s, uint32_t tree_ell, bool allow_full_resident, size_t max_strip_take) {
        host_src = s;
        ell = tree_ell;
        logical_sub_sz = 1ULL << host_popcount_u64(s.bit_dep_mask);
        if (s.col_mode == 1U) {
            stream_mode = 0U;
            ARCHZKP_CHECK(!s.kron_eq_lo.empty() && !s.kron_eq_hi.empty() && is_pow2_u64(s.kron_eq_lo.size()));
            d_kron_lo.alloc(s.kron_eq_lo.size(), "malloc logup kron_lo");
            d_kron_hi.alloc(s.kron_eq_hi.size(), "malloc logup kron_hi");
            h2d_fast(d_kron_lo.get(), s.kron_eq_lo.data(), s.kron_eq_lo.size() * sizeof(ExtField), "H2D logup kron_lo");
            h2d_fast(d_kron_hi.get(), s.kron_eq_hi.data(), s.kron_eq_hi.size() * sizeof(ExtField), "H2D logup kron_hi");
            return;
        }
        if (s.col_mode == 2U) {
            stream_mode = 0U;
            return;
        }
        cached_fp_ptr = nullptr;
        if (s.is_fp && s.fp_data.size() <= static_cast<size_t>(logical_sub_sz)) {
            const Fp* cp = lookup_cached_gpu_fp(s.fp_data);
            if (cp != nullptr) {
                cached_fp_ptr = cp;
                stream_mode = 0U;
                return;
            }
        }
        const uint64_t full_mask = (tree_ell >= 64U) ? ~0ULL : ((1ULL << tree_ell) - 1ULL);
        const uint64_t half_lo_mask = (tree_ell >= 1U) ? ((1ULL << (tree_ell - 1U)) - 1ULL) : 0ULL;
        const bool is_full = (s.bit_dep_mask == full_mask);
        const bool is_half_lo = (tree_ell >= 1U && s.bit_dep_mask == half_lo_mask);
        if (is_full && !allow_full_resident) {
            stream_mode = 1U;
            if (s.is_fp) {
                d_fp.alloc(2ULL * max_strip_take, "malloc logup strip col fp");
            } else {
                d_ext.alloc(2ULL * max_strip_take, "malloc logup strip col ext");
            }
        } else if (is_half_lo && !allow_full_resident) {
            stream_mode = 2U;
            if (s.is_fp) {
                d_fp.alloc(max_strip_take, "malloc logup half-strip col fp");
            } else {
                d_ext.alloc(max_strip_take, "malloc logup half-strip col ext");
            }
        } else {
            stream_mode = 0U;
            if (s.is_fp) {
                d_fp.alloc(static_cast<size_t>(logical_sub_sz), "malloc logup res col fp");
                copy_padded_strip(d_fp.get(), s.fp_data, 0ULL, static_cast<size_t>(logical_sub_sz),
                                  "memcpy logup res col fp");
            } else {
                d_ext.alloc(static_cast<size_t>(logical_sub_sz), "malloc logup res col ext");
                copy_padded_strip(d_ext.get(), s.ext_data, 0ULL, static_cast<size_t>(logical_sub_sz),
                                  "memcpy logup res col ext");
            }
        }
    }

    GpuLogUpColDev prepare_strip(uint64_t half, uint64_t off, size_t take) {
        GpuLogUpColDev dev{};
        dev.scale = host_src.scale;
        dev.shift = host_src.shift;
        dev.pair_scale = host_src.pair_scale;
        dev.pair_shift = host_src.pair_shift;
        dev.pair_ext_scale0 = host_src.pair_ext_scale0;
        dev.pair_ext_scale1 = host_src.pair_ext_scale1;
        dev.half_mask = half;
        dev.strip_take = take;
        dev.is_fp = host_src.is_fp ? 1U : 0U;
        dev.has_msb_pair = host_src.has_msb_pair;
        dev.col_mode = host_src.col_mode;
        if (host_src.col_mode == 1U) {
            dev.is_strip_contig = 0U;
            dev.desc = make_bit_run_desc(host_src.bit_dep_mask, ell);
            dev.kron_lo_ptr = d_kron_lo.get();
            dev.kron_hi_ptr = d_kron_hi.get();
            dev.kron_lo_mask = host_src.kron_eq_lo.size() - 1ULL;
            dev.kron_m_lo = host_src.kron_m_lo;
            return dev;
        }
        if (host_src.col_mode == 2U) {
            dev.is_strip_contig = 0U;
            dev.desc = make_bit_run_desc(host_src.bit_dep_mask, ell);
            return dev;
        }
        if (stream_mode == 1U) {
            dev.is_strip_contig = 1U;
            if (host_src.is_fp) {
                d_fp.ensure(2ULL * take, "ensure logup strip col fp");
                copy_padded_strip(d_fp.get(), host_src.fp_data, off, take, "memcpy logup strip fp lo");
                copy_padded_strip(d_fp.get() + take, host_src.fp_data, half + off, take, "memcpy logup strip fp hi");
                dev.fp_ptr = d_fp.get();
            } else {
                d_ext.ensure(2ULL * take, "ensure logup strip col ext");
                copy_padded_strip(d_ext.get(), host_src.ext_data, off, take, "memcpy logup strip ext lo");
                copy_padded_strip(d_ext.get() + take, host_src.ext_data, half + off, take,
                                  "memcpy logup strip ext hi");
                dev.ext_ptr = d_ext.get();
            }
        } else if (stream_mode == 2U) {
            dev.is_strip_contig = 2U;
            if (host_src.is_fp) {
                d_fp.ensure(take, "ensure logup half-strip col fp");
                copy_padded_strip(d_fp.get(), host_src.fp_data, off, take, "memcpy logup half-strip fp");
                dev.fp_ptr = d_fp.get();
            } else {
                d_ext.ensure(take, "ensure logup half-strip col ext");
                copy_padded_strip(d_ext.get(), host_src.ext_data, off, take, "memcpy logup half-strip ext");
                dev.ext_ptr = d_ext.get();
            }
        } else {
            dev.is_strip_contig = 0U;
            dev.desc = make_bit_run_desc(host_src.bit_dep_mask, ell);
            dev.fp_ptr = (cached_fp_ptr != nullptr) ? cached_fp_ptr : d_fp.get();
            dev.valid_len = (cached_fp_ptr != nullptr) ? static_cast<uint64_t>(host_src.fp_data.size()) : ~0ULL;
            dev.ext_ptr = d_ext.get();
        }
        return dev;
    }
};

struct DeviceLogUpSourceBundle {
    uint64_t num_rows = 0ULL;
    uint32_t ell = 0U;
    bool negate_p = false;
    bool p_is_const_one = false;
    bool is_unit_fp_fast = false;
    bool all_cols_resident = false;
    ExtField gamma = ExtField::zero();
    ExtField two_gamma = ExtField::zero();
    ExtField gamma2 = ExtField::zero();
    uint8_t gamma_is_base = 0U;

    std::vector<DeviceLogUpColHolder> val_holders;
    DeviceLogUpColHolder p_holder;
    DeviceBuf<GpuLogUpColDev> d_val_devs;
    DeviceBuf<ExtField> d_alphas;

    void init(const GpuLogUpSegmentSource& src, bool allow_full_resident, size_t max_strip_take,
              uint64_t reserved_tree_vram = 0ULL) {
        ARCHZKP_CHECK(src.num_rows >= 2ULL && is_pow2_u64(src.num_rows));
        ARCHZKP_CHECK(!src.val_cols.empty() && src.val_cols.size() <= 16U);
        num_rows = src.num_rows;
        ell = log2_exact_u64(num_rows);
        negate_p = src.negate_p;
        p_is_const_one = src.p_is_const_one;
        gamma = src.gamma;
        two_gamma = gamma + gamma;
        gamma2 = gamma * gamma;
        gamma_is_base = (gamma.c1.v == 0ULL && gamma.c2.v == 0ULL) ? 1U : 0U;
        is_unit_fp_fast = (p_is_const_one && !negate_p && src.val_cols.size() == 1U &&
                           (src.val_cols[0].is_fp || src.val_cols[0].col_mode == 2U));

        // Keep full columns resident when free VRAM comfortably covers both the GKR tree AND source columns
        // (up to 12 GiB on H200 -> uploads u16_c0/u12_c0/u8_c0 ONCE instead of 3 times!).
        uint64_t total_src_bytes = 0ULL;
        auto col_res_bytes = [](const GpuLogUpColSource& c) -> uint64_t {
            if (c.col_mode == 1U) {
                return (c.kron_eq_lo.size() + c.kron_eq_hi.size()) * sizeof(ExtField);
            }
            if (c.col_mode == 2U) return 0ULL;
            const uint64_t logical_sz = 1ULL << host_popcount_u64(c.bit_dep_mask);
            if (c.is_fp && c.fp_data.size() <= static_cast<size_t>(logical_sz) &&
                lookup_cached_gpu_fp(c.fp_data) != nullptr) {
                return 0ULL;
            }
            return logical_sz * (c.is_fp ? sizeof(Fp) : sizeof(ExtField));
        };
        for (const auto& vc : src.val_cols) total_src_bytes += col_res_bytes(vc);
        if (!p_is_const_one) total_src_bytes += col_res_bytes(src.p_col);

        bool keep_res = false;
        if (allow_full_resident) {
            if (total_src_bytes <= (256ULL << 20)) {
                keep_res = true;
            } else if (total_src_bytes <= (12ULL << 30)) {
                const uint64_t free_b = query_free_vram_local();
                const uint64_t need_b = reserved_tree_vram + total_src_bytes + (2ULL << 30);
                keep_res = (free_b >= need_b);
            }
        }

        val_holders.resize(src.val_cols.size());
        all_cols_resident = true;
        for (size_t c = 0; c < src.val_cols.size(); ++c) {
            val_holders[c].init(src.val_cols[c], ell, keep_res, max_strip_take);
            if (val_holders[c].stream_mode != 0U) all_cols_resident = false;
        }
        if (!p_is_const_one) {
            p_holder.init(src.p_col, ell, keep_res, max_strip_take);
            if (p_holder.stream_mode != 0U) all_cols_resident = false;
        }
        if (!is_unit_fp_fast) {
            d_val_devs.alloc(src.val_cols.size(), "malloc logup d_val_devs");
            if (!src.alphas.empty()) {
                d_alphas.alloc(src.alphas.size(), "malloc logup d_alphas");
                check_cuda(cudaMemcpy(d_alphas.get(), src.alphas.data(),
                                      src.alphas.size() * sizeof(ExtField), cudaMemcpyHostToDevice),
                           "memcpy logup d_alphas");
            }
        }
    }

    void launch_bottom_r0_eval_unit_fp(uint64_t pair_off,
                                       size_t pair_take,
                                       const ExtField* d_eq_lo,
                                       const ExtField* d_eq_hi,
                                       size_t lo_mask,
                                       uint32_t log2_n_lo,
                                       ExtField lambda_k,
                                       unsigned num_blocks,
                                       ExtField* d_bout) {
        const uint64_t half = num_rows >> 1;
        const GpuLogUpColDev dev0 = val_holders[0].prepare_strip(half, 2ULL * pair_off, 2ULL * pair_take);
        const ExtField alpha_c = two_gamma + lambda_k * gamma2;
        const ExtField beta_c = ExtField::one() + lambda_k * gamma;
        logup_gkr_bottom_r0_eval_unit_fp_kernel<<<num_blocks, 256>>>(
            dev0, half, pair_off, pair_take, d_eq_lo, d_eq_hi, lo_mask, log2_n_lo,
            alpha_c, beta_c, lambda_k, d_bout);
        check_cuda(cudaGetLastError(), "logup_gkr_bottom_r0_eval_unit_fp_kernel");
    }

    void launch_bottom_r0_fold_unit_fp(uint64_t pair_off,
                                       size_t pair_take,
                                       ExtField gamma_r,
                                       ExtField* d_p0_out,
                                       ExtField* d_q0_out,
                                       ExtField* d_p1_out,
                                       ExtField* d_q1_out) {
        const uint64_t half = num_rows >> 1;
        const GpuLogUpColDev dev0 = val_holders[0].prepare_strip(half, 2ULL * pair_off, 2ULL * pair_take);
        const unsigned blocks = static_cast<unsigned>(std::min<size_t>((pair_take + 255ULL) / 256ULL, 65535ULL));
        logup_gkr_bottom_r0_fold_unit_fp_kernel<<<blocks, 256>>>(
            dev0, half, pair_off, pair_take, gamma, gamma_r, d_p0_out, d_q0_out, d_p1_out, d_q1_out);
        check_cuda(cudaGetLastError(), "logup_gkr_bottom_r0_fold_unit_fp_kernel");
    }

    void launch_leaf_reduce_strip(uint64_t off,
                                  size_t take,
                                  ExtField* d_p_out,
                                  ExtField* d_q_out,
                                  uint32_t* d_pole) {
        const uint64_t half = num_rows >> 1;
        const unsigned blocks = static_cast<unsigned>(std::min<size_t>((take + 255ULL) / 256ULL, 65535ULL));
        if (is_unit_fp_fast) {
            const GpuLogUpColDev dev0 = val_holders[0].prepare_strip(half, off, take);
            logup_gkr_leaf_reduce_unit_fp_kernel<<<blocks, 256>>>(
                dev0, half, off, take, gamma, two_gamma, gamma2, gamma_is_base, d_p_out, d_q_out, d_pole);
            check_cuda(cudaGetLastError(), "logup_gkr_leaf_reduce_unit_fp_kernel");
            return;
        }
        std::vector<GpuLogUpColDev> h_devs(val_holders.size());
        for (size_t c = 0; c < val_holders.size(); ++c) {
            h_devs[c] = val_holders[c].prepare_strip(half, off, take);
        }
        check_cuda(cudaMemcpy(d_val_devs.get(), h_devs.data(),
                              h_devs.size() * sizeof(GpuLogUpColDev), cudaMemcpyHostToDevice),
                   "memcpy logup d_val_devs");
        GpuLogUpColDev p_dev{};
        if (!p_is_const_one) {
            p_dev = p_holder.prepare_strip(half, off, take);
        }
        logup_gkr_leaf_reduce_general_kernel<<<blocks, 256>>>(
            d_val_devs.get(), static_cast<uint32_t>(val_holders.size()), d_alphas.get(), p_dev,
            p_is_const_one ? 1U : 0U, negate_p ? 1U : 0U, half, off, take, gamma, d_p_out, d_q_out, d_pole);
        check_cuda(cudaGetLastError(), "logup_gkr_leaf_reduce_general_kernel");
    }

    void launch_leaf_strip_materialize(uint64_t elem_off,
                                       size_t elem_take,
                                       ExtField* d_p0,
                                       ExtField* d_q0,
                                       ExtField* d_p1,
                                       ExtField* d_q1) {
        const uint64_t half = num_rows >> 1;
        const unsigned blocks = static_cast<unsigned>(std::min<size_t>((elem_take + 255ULL) / 256ULL, 65535ULL));
        if (is_unit_fp_fast) {
            const GpuLogUpColDev dev0 = val_holders[0].prepare_strip(half, elem_off, elem_take);
            logup_gkr_leaf_strip_unit_fp_kernel<<<blocks, 256>>>(
                dev0, half, elem_off, elem_take, gamma, d_p0, d_q0, d_p1, d_q1);
            check_cuda(cudaGetLastError(), "logup_gkr_leaf_strip_unit_fp_kernel");
            return;
        }
        std::vector<GpuLogUpColDev> h_devs(val_holders.size());
        for (size_t c = 0; c < val_holders.size(); ++c) {
            h_devs[c] = val_holders[c].prepare_strip(half, elem_off, elem_take);
        }
        check_cuda(cudaMemcpy(d_val_devs.get(), h_devs.data(),
                              h_devs.size() * sizeof(GpuLogUpColDev), cudaMemcpyHostToDevice),
                   "memcpy logup strip d_val_devs");
        GpuLogUpColDev p_dev{};
        if (!p_is_const_one) {
            p_dev = p_holder.prepare_strip(half, elem_off, elem_take);
        }
        logup_gkr_leaf_strip_general_kernel<<<blocks, 256>>>(
            d_val_devs.get(), static_cast<uint32_t>(val_holders.size()), d_alphas.get(), p_dev,
            p_is_const_one ? 1U : 0U, negate_p ? 1U : 0U, half, elem_off, elem_take, gamma, d_p0, d_q0, d_p1, d_q1);
        check_cuda(cudaGetLastError(), "logup_gkr_leaf_strip_general_kernel");
    }
};

}  // namespace

// ============================================================================
// Existing Stateless CUDA IOP Entrypoints (Now Using Warp-Shuffle Reductions)
// ============================================================================

void cuda_fold_mle_ext(std::span<const ExtField> in_vals,
                       ExtField challenge,
                       std::span<ExtField> out_vals) {
    const size_t half = out_vals.size();
    ARCHZKP_CHECK(in_vals.size() == 2 * half);
    if (half == 0) return;

    constexpr size_t kChunkHalf = 1ULL << 22;
    const size_t cap = std::min(half, kChunkHalf);
    DeviceBuf<ExtField> d_in(2 * cap, "malloc fold_ext in");
    DeviceBuf<ExtField> d_out(cap, "malloc fold_ext out");

    const dim3 block(256);
    for (size_t off = 0; off < half; off += cap) {
        const size_t take = std::min(cap, half - off);
        check_cuda(cudaMemcpy(d_in.get(), in_vals.data() + 2 * off, 2 * take * sizeof(ExtField), cudaMemcpyHostToDevice),
                   "memcpy fold_ext in");
        const unsigned blocks = static_cast<unsigned>(std::min<size_t>((take + 255ULL) / 256ULL, 65535ULL));
        fold_mle_ext_kernel<<<dim3(blocks), block>>>(d_in.get(), take, challenge, d_out.get());
        check_cuda(cudaGetLastError(), "fold_mle_ext_kernel");
        check_cuda(cudaMemcpy(out_vals.data() + off, d_out.get(), take * sizeof(ExtField), cudaMemcpyDeviceToHost),
                   "memcpy fold_ext out");
    }
}

void cuda_lift_fold_mle_fp(std::span<const Fp> in_vals,
                           ExtField challenge,
                           std::span<ExtField> out_vals) {
    const size_t half = out_vals.size();
    ARCHZKP_CHECK(in_vals.size() == 2 * half);
    if (half == 0) return;

    constexpr size_t kChunkHalf = 1ULL << 22;
    const size_t cap = std::min(half, kChunkHalf);
    DeviceBuf<Fp> d_in(2 * cap, "malloc lift_fold in");
    DeviceBuf<ExtField> d_out(cap, "malloc lift_fold out");

    const dim3 block(256);
    for (size_t off = 0; off < half; off += cap) {
        const size_t take = std::min(cap, half - off);
        check_cuda(cudaMemcpy(d_in.get(), in_vals.data() + 2 * off, 2 * take * sizeof(Fp), cudaMemcpyHostToDevice),
                   "memcpy lift_fold in");
        const unsigned blocks = static_cast<unsigned>(std::min<size_t>((take + 255ULL) / 256ULL, 65535ULL));
        lift_fold_mle_fp_kernel<<<dim3(blocks), block>>>(d_in.get(), take, challenge, d_out.get());
        check_cuda(cudaGetLastError(), "lift_fold_mle_fp_kernel");
        check_cuda(cudaMemcpy(out_vals.data() + off, d_out.get(), take * sizeof(ExtField), cudaMemcpyDeviceToHost),
                   "memcpy lift_fold out");
    }
}

void cuda_logup_gkr_reduce_layer(std::span<const ExtField> p_in,
                                 std::span<const ExtField> q_in,
                                 std::span<ExtField> p_out,
                                 std::span<ExtField> q_out) {
    const size_t half = p_out.size();
    ARCHZKP_CHECK(p_in.size() == 2 * half && q_in.size() == 2 * half && q_out.size() == half);
    if (half == 0) return;

    constexpr size_t kChunkHalf = 1ULL << 22;
    const size_t cap = std::min(half, kChunkHalf);
    DeviceBuf<ExtField> d_pi(2 * cap, "malloc gkr d_pi");
    DeviceBuf<ExtField> d_qi(2 * cap, "malloc gkr d_qi");
    DeviceBuf<ExtField> d_po(cap, "malloc gkr d_po");
    DeviceBuf<ExtField> d_qo(cap, "malloc gkr d_qo");

    const dim3 block(256);
    for (size_t off = 0; off < half; off += cap) {
        const size_t take = std::min(cap, half - off);
        check_cuda(cudaMemcpy(d_pi.get(), p_in.data() + off, take * sizeof(ExtField), cudaMemcpyHostToDevice),
                   "memcpy d_pi lo");
        check_cuda(cudaMemcpy(d_pi.get() + take, p_in.data() + half + off, take * sizeof(ExtField), cudaMemcpyHostToDevice),
                   "memcpy d_pi hi");
        check_cuda(cudaMemcpy(d_qi.get(), q_in.data() + off, take * sizeof(ExtField), cudaMemcpyHostToDevice),
                   "memcpy d_qi lo");
        check_cuda(cudaMemcpy(d_qi.get() + take, q_in.data() + half + off, take * sizeof(ExtField), cudaMemcpyHostToDevice),
                   "memcpy d_qi hi");

        const unsigned blocks = static_cast<unsigned>(std::min<size_t>((take + 255ULL) / 256ULL, 65535ULL));
        logup_gkr_reduce_layer_kernel<<<dim3(blocks), block>>>(d_pi.get(), d_qi.get(), take, d_po.get(), d_qo.get());
        check_cuda(cudaGetLastError(), "logup_gkr_reduce_layer_kernel");

        check_cuda(cudaMemcpy(p_out.data() + off, d_po.get(), take * sizeof(ExtField), cudaMemcpyDeviceToHost),
                   "memcpy p_out");
        check_cuda(cudaMemcpy(q_out.data() + off, d_qo.get(), take * sizeof(ExtField), cudaMemcpyDeviceToHost),
                   "memcpy q_out");
    }
}

void cuda_logup_gkr_round_evals(std::span<const ExtField> p0,
                                std::span<const ExtField> q0,
                                std::span<const ExtField> p1,
                                std::span<const ExtField> q1,
                                std::span<const ExtField> eq_lo,
                                std::span<const ExtField> eq_hi,
                                ExtField lambda_k,
                                std::array<ExtField, 3>& evals_out) {
    const size_t n = p0.size();
    const size_t half = n >> 1;
    const size_t n_lo = eq_lo.size();
    const size_t n_hi = eq_hi.size();
    ARCHZKP_CHECK(n >= 2 && (n & 1U) == 0U);
    ARCHZKP_CHECK(q0.size() == n && p1.size() == n && q1.size() == n);
    ARCHZKP_CHECK(is_pow2_u64(n_lo) && is_pow2_u64(n_hi));
    ARCHZKP_CHECK(half == n_lo * n_hi);

    const uint32_t log2_n_lo = log2_exact_u64(n_lo);
    const size_t lo_mask = n_lo - 1ULL;

    constexpr size_t kChunkHalf = 1ULL << 22;
    const size_t hi_cap = std::min(n_hi, std::max<size_t>(1ULL, kChunkHalf / n_lo));
    const size_t cap_half = hi_cap * n_lo;
    const size_t cap_n = 2 * cap_half;
    const unsigned max_blocks = static_cast<unsigned>(
        std::min<size_t>(512ULL, (cap_half + 255ULL) / 256ULL));

    DeviceBuf<ExtField> d_p0(cap_n, "malloc d_p0");
    DeviceBuf<ExtField> d_q0(cap_n, "malloc d_q0");
    DeviceBuf<ExtField> d_p1(cap_n, "malloc d_p1");
    DeviceBuf<ExtField> d_q1(cap_n, "malloc d_q1");
    DeviceBuf<ExtField> d_elo(n_lo, "malloc d_elo");
    DeviceBuf<ExtField> d_ehi(hi_cap, "malloc d_ehi");
    DeviceBuf<ExtField> d_bout(3ULL * max_blocks, "malloc d_bout");

    check_cuda(cudaMemcpy(d_elo.get(), eq_lo.data(), n_lo * sizeof(ExtField), cudaMemcpyHostToDevice), "memcpy d_elo");

    std::vector<ExtField> h_bout(3ULL * max_blocks);
    evals_out = {ExtField::zero(), ExtField::zero(), ExtField::zero()};

    for (size_t hi_off = 0; hi_off < n_hi; hi_off += hi_cap) {
        const size_t hi_take = std::min(hi_cap, n_hi - hi_off);
        const size_t strip_half = hi_take * n_lo;
        const size_t strip_n = 2 * strip_half;
        const size_t elem_off = 2 * hi_off * n_lo;
        const unsigned num_blocks = static_cast<unsigned>(
            std::min<size_t>(512ULL, (strip_half + 255ULL) / 256ULL));

        check_cuda(cudaMemcpy(d_p0.get(), p0.data() + elem_off, strip_n * sizeof(ExtField), cudaMemcpyHostToDevice),
                   "memcpy d_p0");
        check_cuda(cudaMemcpy(d_q0.get(), q0.data() + elem_off, strip_n * sizeof(ExtField), cudaMemcpyHostToDevice),
                   "memcpy d_q0");
        check_cuda(cudaMemcpy(d_p1.get(), p1.data() + elem_off, strip_n * sizeof(ExtField), cudaMemcpyHostToDevice),
                   "memcpy d_p1");
        check_cuda(cudaMemcpy(d_q1.get(), q1.data() + elem_off, strip_n * sizeof(ExtField), cudaMemcpyHostToDevice),
                   "memcpy d_q1");
        check_cuda(cudaMemcpy(d_ehi.get(), eq_hi.data() + hi_off, hi_take * sizeof(ExtField), cudaMemcpyHostToDevice),
                   "memcpy d_ehi");

        logup_gkr_round_evals_kernel<<<num_blocks, 256>>>(
            d_p0.get(), d_q0.get(), d_p1.get(), d_q1.get(), d_elo.get(), d_ehi.get(),
            lo_mask, log2_n_lo, strip_half, lambda_k, d_bout.get());
        check_cuda(cudaGetLastError(), "logup_gkr_round_evals_kernel");
        check_cuda(cudaMemcpy(h_bout.data(), d_bout.get(), 3ULL * num_blocks * sizeof(ExtField), cudaMemcpyDeviceToHost),
                   "memcpy h_bout");

        for (unsigned b = 0; b < num_blocks; ++b) {
            evals_out[0] += h_bout[3U * b + 0U];
            evals_out[1] += h_bout[3U * b + 1U];
            evals_out[2] += h_bout[3U * b + 2U];
        }
    }
}

// ============================================================================
// GPU-Resident CudaZeroCheckSession Implementation
// ============================================================================

struct CudaZeroCheckSession::Impl {
    struct DevCol {
        uint64_t mask = 0ULL;
        size_t cur_len = 0;
        bool is_fp = false;
        const Fp* fp_ptr = nullptr;
        ExtField* ext_ptr = nullptr;
        int ext_slab_id = -1;
    };

    uint32_t ell = 0U;
    uint32_t degree = 1U;
    bool is_eq_mode = false;
    bool prog_is_pure_fp = true;

    std::vector<DevCol> priv_cols;
    std::vector<DevCol> pub_cols;

    DeviceBuf<Fp> d_fp_slab;
    std::vector<DeviceBuf<ExtField>> ext_slabs;
    std::vector<int> free_slab_ids;

    DeviceBuf<GpuZcColMeta> d_priv_meta;
    DeviceBuf<GpuZcColMeta> d_pub_meta;
    DeviceBuf<GpuPolyInst> d_prog;
    uint32_t prog_len = 0U;

    DeviceBuf<ExtField> d_eq_lo;
    DeviceBuf<ExtField> d_eq_hi;
    DeviceBuf<ExtField> d_bout;
    std::vector<ExtField> h_bout;

    static constexpr unsigned kMaxBlocks = 1024U;
};

uint64_t CudaZeroCheckSession::estimate_vram_bytes(uint32_t ell,
                                                   std::span<const GpuZeroCheckColInput> priv_cols,
                                                   std::span<const GpuZeroCheckColInput> pub_cols) noexcept {
    uint64_t total = 512ULL << 20;  // 512 MiB safety headroom
    uint64_t fp_elems = 0ULL;
    uint64_t ext_elems = 0ULL;
    auto acc_col = [&](const GpuZeroCheckColInput& c) {
        if (c.is_fp) fp_elems += c.fp_data.size();
        else ext_elems += c.ext_data.size();
    };
    for (const auto& c : priv_cols) acc_col(c);
    for (const auto& c : pub_cols) acc_col(c);
    // Peak across Round 0 lift (8*fp + 12*fp + 24*ext) and Round 1 ping-pong (18*fp + 36*ext)
    const uint64_t r0_peak = 20ULL * fp_elems + 24ULL * ext_elems;
    const uint64_t r1_peak = 18ULL * fp_elems + 36ULL * ext_elems;
    total += std::max(r0_peak, r1_peak);
    // Gruen split-eq tables
    if (ell > 0U && ell <= 60U) {
        const uint32_t m_hi = ell - (ell / 2U);
        total += 48ULL * (1ULL << m_hi);
    }
    return total;
}

CudaZeroCheckSession::CudaZeroCheckSession(uint32_t ell,
                                           uint32_t degree,
                                           bool is_eq_mode,
                                           std::span<const GpuZeroCheckColInput> priv_cols,
                                           std::span<const GpuZeroCheckColInput> pub_cols,
                                           std::span<const GpuPolyInst> prog)
    : impl_(new Impl()) {
    ARCHZKP_CHECK(ell >= 1U && degree >= 1U && degree <= 3U);
    ARCHZKP_CHECK(priv_cols.size() <= kMaxPrivCols && pub_cols.size() <= kMaxPubCols);
    ARCHZKP_CHECK(!prog.empty() && prog.size() <= kMaxProgLen);

    impl_->ell = ell;
    impl_->degree = degree;
    impl_->is_eq_mode = is_eq_mode;
    impl_->prog_len = static_cast<uint32_t>(prog.size());
    impl_->prog_is_pure_fp = is_prog_fp_horner_compatible(prog);

    impl_->d_prog.alloc(prog.size(), "malloc zc d_prog");
    check_cuda(cudaMemcpy(impl_->d_prog.get(), prog.data(), prog.size() * sizeof(GpuPolyInst), cudaMemcpyHostToDevice),
               "memcpy zc d_prog");

    // Pre-sum contiguous slab sizes for all uncached Fp and Ext columns (1 cudaMalloc each, 0 for HBM3-cached cols!)
    size_t tot_fp = 0ULL;
    size_t tot_ext = 0ULL;
    auto count_cols = [&](std::span<const GpuZeroCheckColInput> src) {
        for (const auto& c : src) {
            const size_t expected = size_t(1) << host_popcount_u64(c.bit_dep_mask);
            if (c.is_fp) {
                ARCHZKP_CHECK(c.fp_data.size() == expected);
                if (lookup_cached_gpu_fp(c.fp_data) == nullptr) {
                    tot_fp += expected;
                }
            } else {
                ARCHZKP_CHECK(c.ext_data.size() == expected);
                tot_ext += expected;
            }
        }
    };
    count_cols(priv_cols);
    count_cols(pub_cols);

    if (tot_fp > 0ULL) {
        impl_->d_fp_slab.alloc(tot_fp, "malloc zc d_fp_slab");
    }
    int init_ext_slab_id = -1;
    if (tot_ext > 0ULL) {
        DeviceBuf<ExtField> init_ext(tot_ext, "malloc zc init_ext_slab");
        init_ext_slab_id = 0;
        impl_->ext_slabs.push_back(std::move(init_ext));
    }

    size_t fp_cursor = 0ULL;
    size_t ext_cursor = 0ULL;
    auto init_cols = [&](std::span<const GpuZeroCheckColInput> src, std::vector<Impl::DevCol>& dst) {
        dst.resize(src.size());
        for (size_t c = 0; c < src.size(); ++c) {
            auto& dc = dst[c];
            dc.mask = src[c].bit_dep_mask;
            dc.is_fp = src[c].is_fp;
            const size_t expected = size_t(1) << host_popcount_u64(dc.mask);
            dc.cur_len = expected;
            if (dc.is_fp) {
                const Fp* cached = lookup_cached_gpu_fp(src[c].fp_data);
                if (cached != nullptr) {
                    dc.fp_ptr = cached;
                } else {
                    Fp* dst_fp = impl_->d_fp_slab.get() + fp_cursor;
                    h2d_fast(dst_fp, src[c].fp_data.data(), expected * sizeof(Fp), "H2D zc col fp");
                    dc.fp_ptr = dst_fp;
                    fp_cursor += expected;
                }
            } else {
                dc.ext_ptr = impl_->ext_slabs[static_cast<size_t>(init_ext_slab_id)].get() + ext_cursor;
                dc.ext_slab_id = init_ext_slab_id;
                h2d_fast(dc.ext_ptr, src[c].ext_data.data(), expected * sizeof(ExtField), "H2D zc col ext");
                ext_cursor += expected;
            }
        }
    };
    init_cols(priv_cols, impl_->priv_cols);
    init_cols(pub_cols, impl_->pub_cols);

    if (!priv_cols.empty()) {
        impl_->d_priv_meta.alloc(priv_cols.size(), "malloc zc d_priv_meta");
    }
    if (!pub_cols.empty()) {
        impl_->d_pub_meta.alloc(pub_cols.size(), "malloc zc d_pub_meta");
    }
    impl_->d_bout.alloc(4ULL * Impl::kMaxBlocks, "malloc zc d_bout");
    impl_->h_bout.resize(4ULL * Impl::kMaxBlocks);
}

CudaZeroCheckSession::~CudaZeroCheckSession() {
    delete impl_;
}

void CudaZeroCheckSession::eval_round(uint32_t r,
                                      std::span<const ExtField> eq_lo,
                                      std::span<const ExtField> eq_hi,
                                      std::array<ExtField, 4>& evals_out) {
    ARCHZKP_CHECK(r < impl_->ell);
    const uint32_t rem = impl_->ell - 1U - r;
    const size_t half_dom = size_t(1) << rem;

    size_t lo_mask = 0ULL;
    uint32_t log2_n_lo = 0U;
    if (impl_->is_eq_mode) {
        ARCHZKP_CHECK(is_pow2_u64(eq_lo.size()) && is_pow2_u64(eq_hi.size()));
        ARCHZKP_CHECK(eq_lo.size() * eq_hi.size() == half_dom);
        lo_mask = eq_lo.size() - 1ULL;
        log2_n_lo = log2_exact_u64(eq_lo.size());
        impl_->d_eq_lo.ensure(eq_lo.size(), "ensure zc d_eq_lo");
        impl_->d_eq_hi.ensure(eq_hi.size(), "ensure zc d_eq_hi");
        check_cuda(cudaMemcpy(impl_->d_eq_lo.get(), eq_lo.data(), eq_lo.size() * sizeof(ExtField),
                              cudaMemcpyHostToDevice),
                   "memcpy zc d_eq_lo");
        check_cuda(cudaMemcpy(impl_->d_eq_hi.get(), eq_hi.data(), eq_hi.size() * sizeof(ExtField),
                              cudaMemcpyHostToDevice),
                   "memcpy zc d_eq_hi");
    }

    bool all_cur_fp = impl_->prog_is_pure_fp;
    auto build_meta = [&](const std::vector<Impl::DevCol>& cols, DeviceBuf<GpuZcColMeta>& d_meta) {
        if (cols.empty()) return;
        std::vector<GpuZcColMeta> h_meta(cols.size());
        for (size_t c = 0; c < cols.size(); ++c) {
            const uint64_t m_cur = cols[c].mask >> r;
            const uint64_t m_shift = m_cur >> 1U;
            h_meta[c].desc = make_bit_run_desc(m_shift, rem);
            h_meta[c].fp_ptr = cols[c].fp_ptr;
            h_meta[c].ext_ptr = cols[c].ext_ptr;
            h_meta[c].is_fp = cols[c].is_fp ? 1U : 0U;
            h_meta[c].has_lsb = ((m_cur & 1ULL) != 0ULL) ? 1U : 0U;
            if (!cols[c].is_fp) all_cur_fp = false;
        }
        check_cuda(cudaMemcpy(d_meta.get(), h_meta.data(), h_meta.size() * sizeof(GpuZcColMeta),
                              cudaMemcpyHostToDevice),
                   "memcpy zc d_meta");
    };
    build_meta(impl_->priv_cols, impl_->d_priv_meta);
    build_meta(impl_->pub_cols, impl_->d_pub_meta);

    const unsigned num_blocks = static_cast<unsigned>(
        std::min<size_t>(Impl::kMaxBlocks, (half_dom + 255ULL) / 256ULL));

    if (all_cur_fp) {
        if (impl_->is_eq_mode) {
            zc_rpn_eval_fp_kernel<true><<<num_blocks, 256>>>(
                impl_->d_priv_meta.get(), impl_->d_pub_meta.get(), impl_->d_prog.get(), impl_->prog_len,
                impl_->degree, impl_->d_eq_lo.get(), impl_->d_eq_hi.get(), lo_mask, log2_n_lo, half_dom,
                impl_->d_bout.get());
        } else {
            zc_rpn_eval_fp_kernel<false><<<num_blocks, 256>>>(
                impl_->d_priv_meta.get(), impl_->d_pub_meta.get(), impl_->d_prog.get(), impl_->prog_len,
                impl_->degree, nullptr, nullptr, 0ULL, 0U, half_dom, impl_->d_bout.get());
        }
        check_cuda(cudaGetLastError(), "zc_rpn_eval_fp_kernel");
    } else {
        if (impl_->is_eq_mode) {
            zc_rpn_eval_ext_kernel<true><<<num_blocks, 256>>>(
                impl_->d_priv_meta.get(), impl_->d_pub_meta.get(), impl_->d_prog.get(), impl_->prog_len,
                impl_->degree, impl_->d_eq_lo.get(), impl_->d_eq_hi.get(), lo_mask, log2_n_lo, half_dom,
                impl_->d_bout.get());
        } else {
            zc_rpn_eval_ext_kernel<false><<<num_blocks, 256>>>(
                impl_->d_priv_meta.get(), impl_->d_pub_meta.get(), impl_->d_prog.get(), impl_->prog_len,
                impl_->degree, nullptr, nullptr, 0ULL, 0U, half_dom, impl_->d_bout.get());
        }
        check_cuda(cudaGetLastError(), "zc_rpn_eval_ext_kernel");
    }

    check_cuda(cudaMemcpy(impl_->h_bout.data(), impl_->d_bout.get(),
                          4ULL * num_blocks * sizeof(ExtField), cudaMemcpyDeviceToHost),
               "memcpy zc h_bout");

    evals_out = {ExtField::zero(), ExtField::zero(), ExtField::zero(), ExtField::zero()};
    for (unsigned b = 0; b < num_blocks; ++b) {
        for (uint32_t k = 0U; k <= impl_->degree; ++k) {
            evals_out[k] += impl_->h_bout[4U * b + k];
        }
    }
}

void CudaZeroCheckSession::fold_round(uint32_t r, ExtField gamma_r) {
    ARCHZKP_CHECK(r < impl_->ell);

    // 1. Sum exact output size of all columns folding on round r
    size_t tot_out = 0ULL;
    auto count_fold = [&](const std::vector<Impl::DevCol>& cols) {
        for (const auto& col : cols) {
            if (((col.mask >> r) & 1ULL) == 0ULL) continue;
            tot_out += (col.cur_len >> 1);
        }
    };
    count_fold(impl_->priv_cols);
    count_fold(impl_->pub_cols);
    if (tot_out == 0ULL) return;

    // 2. Reuse a free slab with sufficient capacity (0 cudaMalloc after round 1!) or allocate 1 slab
    int dst_slab_id = -1;
    for (size_t i = 0; i < impl_->free_slab_ids.size(); ++i) {
        const int cand = impl_->free_slab_ids[i];
        if (impl_->ext_slabs[static_cast<size_t>(cand)].capacity() >= tot_out) {
            dst_slab_id = cand;
            impl_->free_slab_ids.erase(impl_->free_slab_ids.begin() + static_cast<ptrdiff_t>(i));
            break;
        }
    }
    if (dst_slab_id < 0) {
        dst_slab_id = static_cast<int>(impl_->ext_slabs.size());
        impl_->ext_slabs.emplace_back(tot_out, "malloc zc fold ext slab");
    }
    ExtField* dst_base = impl_->ext_slabs[static_cast<size_t>(dst_slab_id)].get();
    size_t cursor = 0ULL;

    // 3. Launch all lift-folds & ext-folds back-to-back into the single destination slab
    auto fold_vec = [&](std::vector<Impl::DevCol>& cols) {
        for (auto& col : cols) {
            if (((col.mask >> r) & 1ULL) == 0ULL) continue;
            const size_t nh = col.cur_len >> 1;
            ARCHZKP_CHECK(nh >= 1);
            ExtField* out_ptr = dst_base + cursor;
            cursor += nh;
            const unsigned blocks = static_cast<unsigned>(std::min<size_t>((nh + 255ULL) / 256ULL, 65535ULL));
            if (col.is_fp) {
                lift_fold_mle_fp_kernel<<<blocks, 256>>>(col.fp_ptr, nh, gamma_r, out_ptr);
                check_cuda(cudaGetLastError(), "zc lift_fold_mle_fp_kernel");
                col.fp_ptr = nullptr;
                col.is_fp = false;
            } else {
                fold_mle_ext_kernel<<<blocks, 256>>>(col.ext_ptr, nh, gamma_r, out_ptr);
                check_cuda(cudaGetLastError(), "zc fold_mle_ext_kernel");
            }
            col.ext_ptr = out_ptr;
            col.ext_slab_id = dst_slab_id;
            col.cur_len = nh;
        }
    };
    fold_vec(impl_->priv_cols);
    fold_vec(impl_->pub_cols);

    // 4. Recycle any slabs with zero live column references (and release d_fp_slab once all Fp cols lifted!)
    bool any_fp_left = false;
    std::vector<uint8_t> slab_used(impl_->ext_slabs.size(), 0U);
    auto mark_live = [&](const std::vector<Impl::DevCol>& cols) {
        for (const auto& col : cols) {
            if (col.is_fp) any_fp_left = true;
            else if (col.ext_slab_id >= 0) slab_used[static_cast<size_t>(col.ext_slab_id)] = 1U;
        }
    };
    mark_live(impl_->priv_cols);
    mark_live(impl_->pub_cols);
    if (!any_fp_left && impl_->d_fp_slab.get() != nullptr) {
        impl_->d_fp_slab.reset();
    }
    for (size_t sid = 0; sid < impl_->ext_slabs.size(); ++sid) {
        if (slab_used[sid] == 0U && impl_->ext_slabs[sid].get() != nullptr) {
            bool already_free = false;
            for (int f : impl_->free_slab_ids) {
                if (static_cast<size_t>(f) == sid) {
                    already_free = true;
                    break;
                }
            }
            if (!already_free) {
                impl_->free_slab_ids.push_back(static_cast<int>(sid));
            }
        }
    }
}

void CudaZeroCheckSession::fetch_endpoints(std::span<ExtField> priv_end_out,
                                           std::span<ExtField> pub_end_out) {
    ARCHZKP_CHECK(priv_end_out.size() == impl_->priv_cols.size());
    ARCHZKP_CHECK(pub_end_out.size() == impl_->pub_cols.size());
    auto fetch_vec = [](const std::vector<Impl::DevCol>& cols, std::span<ExtField> out) {
        for (size_t c = 0; c < cols.size(); ++c) {
            ARCHZKP_CHECK(cols[c].cur_len == 1);
            if (cols[c].is_fp) {
                Fp v = Fp::zero();
                check_cuda(cudaMemcpy(&v, cols[c].fp_ptr, sizeof(Fp), cudaMemcpyDeviceToHost), "memcpy zc end fp");
                out[c] = ExtField(v);
            } else {
                ExtField v = ExtField::zero();
                check_cuda(cudaMemcpy(&v, cols[c].ext_ptr, sizeof(ExtField), cudaMemcpyDeviceToHost),
                           "memcpy zc end ext");
                out[c] = v;
            }
        }
    };
    fetch_vec(impl_->priv_cols, priv_end_out);
    fetch_vec(impl_->pub_cols, pub_end_out);
}

// ============================================================================
// GPU Pass-1 Streaming LogUp-GKR Root Reduction (0 Host ExtField Leaf RAM!)
// ============================================================================

std::pair<ExtField, ExtField> cuda_logup_gkr_reduce_root_from_source(const GpuLogUpSegmentSource& src,
                                                                     bool& pole_hit_out) {
    ARCHZKP_CHECK(src.num_rows >= 2ULL && is_pow2_u64(src.num_rows));
    pole_hit_out = false;

    const uint64_t half = src.num_rows >> 1;
    const uint64_t free_b = query_free_vram_local();
    const size_t strip_cap_max = (free_b >= (4ULL << 30)) ? (1ULL << 24) : (1ULL << 22);
    const size_t cap = static_cast<size_t>(std::min<uint64_t>(half, strip_cap_max));

    DeviceLogUpSourceBundle bundle;
    bundle.init(src, /*allow_full_resident=*/false, cap, 0ULL);

    DeviceBuf<ExtField> d_pa(cap, "malloc lu_root d_pa");
    DeviceBuf<ExtField> d_qa(cap, "malloc lu_root d_qa");
    DeviceBuf<ExtField> d_pb(std::max<size_t>(1, cap >> 1), "malloc lu_root d_pb");
    DeviceBuf<ExtField> d_qb(std::max<size_t>(1, cap >> 1), "malloc lu_root d_qb");
    DeviceBuf<uint32_t> d_pole(1, "malloc lu_root d_pole");
    check_cuda(cudaMemset(d_pole.get(), 0, sizeof(uint32_t)), "memset lu_root d_pole");

    ExtField acc_p = ExtField::zero();
    ExtField acc_q = ExtField::one();

    for (uint64_t off = 0ULL; off < half; off += cap) {
        const size_t take = static_cast<size_t>(std::min<uint64_t>(cap, half - off));
        ARCHZKP_CHECK(is_pow2_u64(take));
        bundle.launch_leaf_reduce_strip(off, take, d_pa.get(), d_qa.get(), d_pole.get());

        ExtField* cur_p = d_pa.get();
        ExtField* cur_q = d_qa.get();
        ExtField* nxt_p = d_pb.get();
        ExtField* nxt_q = d_qb.get();
        size_t len = take;
        while (len > 1) {
            const size_t h = len >> 1;
            const unsigned blocks = static_cast<unsigned>(std::min<size_t>((h + 255ULL) / 256ULL, 65535ULL));
            logup_gkr_reduce_layer_kernel<<<blocks, 256>>>(cur_p, cur_q, h, nxt_p, nxt_q);
            check_cuda(cudaGetLastError(), "lu_root reduce_layer_kernel");
            std::swap(cur_p, nxt_p);
            std::swap(cur_q, nxt_q);
            len = h;
        }
        ExtField sp = ExtField::zero();
        ExtField sq = ExtField::zero();
        check_cuda(cudaMemcpy(&sp, cur_p, sizeof(ExtField), cudaMemcpyDeviceToHost), "memcpy lu_root sp");
        check_cuda(cudaMemcpy(&sq, cur_q, sizeof(ExtField), cudaMemcpyDeviceToHost), "memcpy lu_root sq");
        const ExtField new_p = acc_p * sq + sp * acc_q;
        const ExtField new_q = acc_q * sq;
        acc_p = new_p;
        acc_q = new_q;
    }

    uint32_t h_pole = 0U;
    check_cuda(cudaMemcpy(&h_pole, d_pole.get(), sizeof(uint32_t), cudaMemcpyDeviceToHost), "memcpy lu_root pole");
    pole_hit_out = (h_pole != 0U);
    return {acc_p, acc_q};
}

// ============================================================================
// Persistent-HBM3 GPU LogUp-GKR Tree Engine (rebuilt = 1, 0 Host Ext Layers!)
// ============================================================================

struct CudaLogUpGkrTree::Impl {
    uint32_t ell = 0U;
    uint64_t num_rows = 0ULL;

    DeviceLogUpSourceBundle src_bundle;

    // 1-indexed binary-tree slab storing layers 0 .. ell-1 (layer k at offset 1<<k, len 1<<k)
    DeviceBuf<ExtField> d_slab_p;
    DeviceBuf<ExtField> d_slab_q;

    // Active layer working buffers
    uint32_t active_k = 0U;
    bool active_is_bottom = false;
    bool bottom_cached_in_strip = false;
    size_t cur_len = 0;

    // For k < ell - 1, round 0 reads directly from slab pointers (zero copy!)
    const ExtField* slab_p0 = nullptr;
    const ExtField* slab_q0 = nullptr;
    const ExtField* slab_p1 = nullptr;
    const ExtField* slab_q1 = nullptr;

    // Resident folded buffers (allocated ONLY during Phase B bottom layer k == ell - 1 after slab is freed;
    // Phase A k < ell - 1 aliases cur_*_ptr / nxt_*_ptr directly into the dead [0 .. 3*half/2) slab prefix!)
    DeviceBuf<ExtField> d_cur_p0, d_cur_q0, d_cur_p1, d_cur_q1;
    DeviceBuf<ExtField> d_nxt_p0, d_nxt_q0, d_nxt_p1, d_nxt_q1;
    ExtField* cur_p0_ptr = nullptr;
    ExtField* cur_q0_ptr = nullptr;
    ExtField* cur_p1_ptr = nullptr;
    ExtField* cur_q1_ptr = nullptr;
    ExtField* nxt_p0_ptr = nullptr;
    ExtField* nxt_q0_ptr = nullptr;
    ExtField* nxt_p1_ptr = nullptr;
    ExtField* nxt_q1_ptr = nullptr;

    // Temporary strip buffers for bottom layer k == ell - 1 Round 0
    DeviceBuf<ExtField> d_strip_p0, d_strip_q0, d_strip_p1, d_strip_q1;

    DeviceBuf<ExtField> d_eq_lo;
    DeviceBuf<ExtField> d_eq_hi;
    DeviceBuf<ExtField> d_bout;
    std::vector<ExtField> h_bout;

    // CPU tail handoff once cur_len <= kCpuTailLen (eliminates ~10 tiny GPU sync round-trips per layer!)
    bool cpu_tail_active = false;
    std::vector<ExtField> h_p0, h_q0, h_p1, h_q1;
    std::vector<ExtField> h_np0, h_nq0, h_np1, h_nq1;

    static constexpr unsigned kMaxBlocks = 1024U;
    static constexpr size_t kBottomStripElems = 1ULL << 22;  // 4M elems per half -> 384 MiB max (general non-unit-Fp path)
    static constexpr size_t kCpuTailLen = 1024ULL;

    void maybe_enter_cpu_tail() {
        if (cpu_tail_active || cur_len > kCpuTailLen || cur_len <= 1ULL) return;
        h_p0.resize(cur_len);
        h_q0.resize(cur_len);
        h_p1.resize(cur_len);
        h_q1.resize(cur_len);
        check_cuda(cudaMemcpy(h_p0.data(), cur_p0_ptr, cur_len * sizeof(ExtField), cudaMemcpyDeviceToHost), "d2h gkr tail p0");
        check_cuda(cudaMemcpy(h_q0.data(), cur_q0_ptr, cur_len * sizeof(ExtField), cudaMemcpyDeviceToHost), "d2h gkr tail q0");
        check_cuda(cudaMemcpy(h_p1.data(), cur_p1_ptr, cur_len * sizeof(ExtField), cudaMemcpyDeviceToHost), "d2h gkr tail p1");
        check_cuda(cudaMemcpy(h_q1.data(), cur_q1_ptr, cur_len * sizeof(ExtField), cudaMemcpyDeviceToHost), "d2h gkr tail q1");
        cpu_tail_active = true;
    }
};

uint64_t CudaLogUpGkrTree::estimate_vram_bytes(uint32_t ell) noexcept {
    if (ell == 0U || ell > 40U) return ~0ULL;
    const uint64_t n = 1ULL << ell;
    const uint64_t half = n >> 1;
    // Phase A (k < ell - 1): slab (48*N) ONLY — cur/nxt alias dead [0 .. 2^(k+1)) prefix (0 extra bytes!)
    const uint64_t phase_a = 48ULL * n;
    // Phase B (k == ell - 1, slab freed): cur (24*N) + nxt (12*N) + bottom strip (<= 384 MiB)
    const uint64_t strip_bytes = 96ULL * std::min<uint64_t>(half, Impl::kBottomStripElems);
    const uint64_t phase_b = 36ULL * n + strip_bytes;
    // Add 256 MiB source cache + 1 GiB headroom
    return std::max(phase_a, phase_b) + (1280ULL << 20);
}

CudaLogUpGkrTree::CudaLogUpGkrTree(const GpuLogUpSegmentSource& src,
                                   std::string_view stmt_id,
                                   uint64_t min_reserve_vram)
    : impl_(new Impl()) {
    ARCHZKP_CHECK(src.num_rows >= 2ULL && is_pow2_u64(src.num_rows));
    impl_->num_rows = src.num_rows;
    impl_->ell = log2_exact_u64(src.num_rows);
    const uint64_t half = src.num_rows >> 1;

    const size_t strip_cap = static_cast<size_t>(std::min<uint64_t>(half, Impl::kBottomStripElems));
    const uint64_t reserve_b = std::max(estimate_vram_bytes(impl_->ell), min_reserve_vram);
    impl_->src_bundle.init(src, /*allow_full_resident=*/true, strip_cap, reserve_b);

    // Allocate 1-indexed slab of size 2 * half = N for p and q
    impl_->d_slab_p.alloc(static_cast<size_t>(src.num_rows), "malloc gkr_tree d_slab_p");
    impl_->d_slab_q.alloc(static_cast<size_t>(src.num_rows), "malloc gkr_tree d_slab_q");

    DeviceBuf<uint32_t> d_pole(1, "malloc gkr_tree d_pole");
    check_cuda(cudaMemset(d_pole.get(), 0, sizeof(uint32_t)), "memset gkr_tree d_pole");

    // Fill layer ell - 1 directly at offset `half` (single launch when resident, strips when streamed!)
    if (impl_->src_bundle.all_cols_resident) {
        impl_->src_bundle.launch_leaf_reduce_strip(
            0ULL, static_cast<size_t>(half), impl_->d_slab_p.get() + half, impl_->d_slab_q.get() + half, d_pole.get());
    } else {
        for (uint64_t off = 0ULL; off < half; off += strip_cap) {
            const size_t take = static_cast<size_t>(std::min<uint64_t>(strip_cap, half - off));
            impl_->src_bundle.launch_leaf_reduce_strip(
                off, take, impl_->d_slab_p.get() + half + off, impl_->d_slab_q.get() + half + off, d_pole.get());
        }
    }

    uint32_t h_pole = 0U;
    check_cuda(cudaMemcpy(&h_pole, d_pole.get(), sizeof(uint32_t), cudaMemcpyDeviceToHost), "memcpy gkr_tree pole");
    if (h_pole != 0U) {
        delete impl_;
        impl_ = nullptr;
        throw LogUpPoleAbortError("LogUp-GKR denominator pole detected on GPU in " + std::string(stmt_id));
    }

    // Build layers ell - 2 down to 0 strictly in HBM3!
    for (int k = static_cast<int>(impl_->ell) - 2; k >= 0; --k) {
        const size_t len = size_t(1) << static_cast<uint32_t>(k);
        const unsigned blocks = static_cast<unsigned>(std::min<size_t>((len + 255ULL) / 256ULL, 65535ULL));
        logup_gkr_reduce_layer_kernel<<<blocks, 256>>>(
            impl_->d_slab_p.get() + 2 * len, impl_->d_slab_q.get() + 2 * len, len,
            impl_->d_slab_p.get() + len, impl_->d_slab_q.get() + len);
        check_cuda(cudaGetLastError(), "gkr_tree build reduce_layer_kernel");
    }

    impl_->d_bout.alloc(3ULL * Impl::kMaxBlocks, "malloc gkr_tree d_bout");
    impl_->h_bout.resize(3ULL * Impl::kMaxBlocks);
}

CudaLogUpGkrTree::~CudaLogUpGkrTree() {
    delete impl_;
}

uint32_t CudaLogUpGkrTree::ell() const noexcept {
    return impl_->ell;
}

std::pair<ExtField, ExtField> CudaLogUpGkrTree::root_values() const {
    ARCHZKP_CHECK(impl_->d_slab_p.get() != nullptr && impl_->d_slab_q.get() != nullptr);
    ExtField rp = ExtField::zero();
    ExtField rq = ExtField::zero();
    check_cuda(cudaMemcpy(&rp, impl_->d_slab_p.get() + 1, sizeof(ExtField), cudaMemcpyDeviceToHost),
               "memcpy gkr_tree root p");
    check_cuda(cudaMemcpy(&rq, impl_->d_slab_q.get() + 1, sizeof(ExtField), cudaMemcpyDeviceToHost),
               "memcpy gkr_tree root q");
    return {rp, rq};
}

void CudaLogUpGkrTree::copy_layer_to_host(uint32_t layer_idx,
                                          std::vector<ExtField>& p_out,
                                          std::vector<ExtField>& q_out) const {
    ARCHZKP_CHECK(layer_idx < impl_->ell);
    ARCHZKP_CHECK(impl_->d_slab_p.get() != nullptr);
    const size_t len = size_t(1) << layer_idx;
    p_out.resize(len);
    q_out.resize(len);
    check_cuda(cudaMemcpy(p_out.data(), impl_->d_slab_p.get() + len, len * sizeof(ExtField), cudaMemcpyDeviceToHost),
               "memcpy gkr_tree copy_layer p");
    check_cuda(cudaMemcpy(q_out.data(), impl_->d_slab_q.get() + len, len * sizeof(ExtField), cudaMemcpyDeviceToHost),
               "memcpy gkr_tree copy_layer q");
}

void CudaLogUpGkrTree::begin_layer(uint32_t k) {
    ARCHZKP_CHECK(k >= 1U && k < impl_->ell);
    impl_->active_k = k;
    impl_->cpu_tail_active = false;
    const size_t half = size_t(1) << k;
    impl_->cur_len = half;

    if (k + 1U < impl_->ell) {
        impl_->active_is_bottom = false;
        impl_->bottom_cached_in_strip = false;
        const size_t base = size_t(1) << (k + 1U);
        impl_->slab_p0 = impl_->d_slab_p.get() + base;
        impl_->slab_q0 = impl_->d_slab_q.get() + base;
        impl_->slab_p1 = impl_->d_slab_p.get() + base + half;
        impl_->slab_q1 = impl_->d_slab_q.get() + base + half;
        // In-Slab Phase-A Reuse: alias cur (len <= half/2) into [0..half) and nxt (len <= half/4)
        // into [half..3*half/2) of the already-dead [0..2*half) slab prefix (0 extra VRAM!).
        impl_->cur_p0_ptr = impl_->d_slab_p.get();
        impl_->cur_p1_ptr = impl_->d_slab_p.get() + (half >> 1);
        impl_->cur_q0_ptr = impl_->d_slab_q.get();
        impl_->cur_q1_ptr = impl_->d_slab_q.get() + (half >> 1);
        impl_->nxt_p0_ptr = impl_->d_slab_p.get() + half;
        impl_->nxt_p1_ptr = impl_->d_slab_p.get() + half + (half >> 2);
        impl_->nxt_q0_ptr = impl_->d_slab_q.get() + half;
        impl_->nxt_q1_ptr = impl_->d_slab_q.get() + half + (half >> 2);
    } else {
        // Bottom layer k == ell - 1: release the entire upper slab & stale ping-pong buffers first to maximize free HBM3!
        impl_->d_slab_p.reset();
        impl_->d_slab_q.reset();
        impl_->d_cur_p0.reset();
        impl_->d_cur_q0.reset();
        impl_->d_cur_p1.reset();
        impl_->d_cur_q1.reset();
        impl_->d_nxt_p0.reset();
        impl_->d_nxt_q0.reset();
        impl_->d_nxt_p1.reset();
        impl_->d_nxt_q1.reset();
        impl_->slab_p0 = impl_->slab_q0 = impl_->slab_p1 = impl_->slab_q1 = nullptr;
        impl_->cur_p0_ptr = impl_->cur_q0_ptr = impl_->cur_p1_ptr = impl_->cur_q1_ptr = nullptr;
        impl_->nxt_p0_ptr = impl_->nxt_q0_ptr = impl_->nxt_p1_ptr = impl_->nxt_q1_ptr = nullptr;
        impl_->active_is_bottom = true;

        if (impl_->src_bundle.is_unit_fp_fast) {
            // Fused unit-Fp bottom-layer Round 0 reads directly from compact Fp source (ZERO strip allocation!).
            impl_->bottom_cached_in_strip = false;
        } else if (half <= Impl::kBottomStripElems) {
            // Materialize the bottom layer ONCE in HBM3 so Round 0 eval and fold share it (zero recompute)!
            impl_->bottom_cached_in_strip = true;
            impl_->d_strip_p0.ensure(half, "ensure bottom d_strip_p0");
            impl_->d_strip_q0.ensure(half, "ensure bottom d_strip_q0");
            impl_->d_strip_p1.ensure(half, "ensure bottom d_strip_p1");
            impl_->d_strip_q1.ensure(half, "ensure bottom d_strip_q1");
            impl_->src_bundle.launch_leaf_strip_materialize(
                0ULL, half, impl_->d_strip_p0.get(), impl_->d_strip_q0.get(),
                impl_->d_strip_p1.get(), impl_->d_strip_q1.get());
        } else {
            impl_->bottom_cached_in_strip = false;
        }
    }
}

void CudaLogUpGkrTree::eval_layer_round(uint32_t r,
                                        std::span<const ExtField> eq_lo,
                                        std::span<const ExtField> eq_hi,
                                        ExtField lambda_k,
                                        std::array<ExtField, 3>& evals_out) {
    ARCHZKP_CHECK(r < impl_->active_k);
    const size_t n = impl_->cur_len;
    const size_t half = n >> 1;
    const size_t n_lo = eq_lo.size();
    const size_t n_hi = eq_hi.size();
    ARCHZKP_CHECK(is_pow2_u64(n_lo) && is_pow2_u64(n_hi) && n_lo * n_hi == half);

    const uint32_t log2_n_lo = log2_exact_u64(n_lo);
    const size_t lo_mask = n_lo - 1ULL;

    if (impl_->cpu_tail_active) {
        ExtField a0 = ExtField::zero();
        ExtField a1 = ExtField::zero();
        ExtField a2 = ExtField::zero();
        for (size_t t = 0ULL; t < half; ++t) {
            const ExtField w = eq_lo[t & lo_mask] * eq_hi[t >> log2_n_lo];
            const size_t i0 = 2ULL * t;
            const size_t i1 = i0 + 1ULL;
            const ExtField p0_0 = impl_->h_p0[i0];
            const ExtField p0_1 = impl_->h_p0[i1];
            const ExtField p0_2 = (p0_1 + p0_1) - p0_0;
            const ExtField q0_0 = impl_->h_q0[i0];
            const ExtField q0_1 = impl_->h_q0[i1];
            const ExtField q0_2 = (q0_1 + q0_1) - q0_0;
            const ExtField p1_0 = impl_->h_p1[i0];
            const ExtField p1_1 = impl_->h_p1[i1];
            const ExtField p1_2 = (p1_1 + p1_1) - p1_0;
            const ExtField q1_0 = impl_->h_q1[i0];
            const ExtField q1_1 = impl_->h_q1[i1];
            const ExtField q1_2 = (q1_1 + q1_1) - q1_0;
            const ExtField f0 = (p0_0 * q1_0 + p1_0 * q0_0) + lambda_k * (q0_0 * q1_0);
            const ExtField f1 = (p0_1 * q1_1 + p1_1 * q0_1) + lambda_k * (q0_1 * q1_1);
            const ExtField f2 = (p0_2 * q1_2 + p1_2 * q0_2) + lambda_k * (q0_2 * q1_2);
            a0 += w * f0;
            a1 += w * f1;
            a2 += w * f2;
        }
        evals_out = {a0, a1, a2};
        return;
    }

    impl_->d_eq_lo.ensure(n_lo, "ensure gkr_tree d_eq_lo");
    check_cuda(cudaMemcpy(impl_->d_eq_lo.get(), eq_lo.data(), n_lo * sizeof(ExtField), cudaMemcpyHostToDevice),
               "memcpy gkr_tree d_eq_lo");

    // Fused zero-strip bottom-layer Round 0 for unit-numerator Fp trees (LU[9] T_u16!)
    if (r == 0U && impl_->active_is_bottom && impl_->src_bundle.is_unit_fp_fast) {
        if (impl_->src_bundle.all_cols_resident) {
            impl_->d_eq_hi.ensure(n_hi, "ensure gkr_tree unit_fp d_eq_hi");
            check_cuda(cudaMemcpy(impl_->d_eq_hi.get(), eq_hi.data(), n_hi * sizeof(ExtField), cudaMemcpyHostToDevice),
                       "memcpy gkr_tree unit_fp d_eq_hi");
            const unsigned num_blocks = static_cast<unsigned>(
                std::min<size_t>(Impl::kMaxBlocks, (half + 255ULL) / 256ULL));
            impl_->src_bundle.launch_bottom_r0_eval_unit_fp(
                0ULL, half, impl_->d_eq_lo.get(), impl_->d_eq_hi.get(), lo_mask, log2_n_lo,
                lambda_k, num_blocks, impl_->d_bout.get());
            check_cuda(cudaMemcpy(impl_->h_bout.data(), impl_->d_bout.get(),
                                  3ULL * num_blocks * sizeof(ExtField), cudaMemcpyDeviceToHost),
                       "memcpy gkr_tree unit_fp h_bout");
            evals_out = {ExtField::zero(), ExtField::zero(), ExtField::zero()};
            for (unsigned b = 0; b < num_blocks; ++b) {
                evals_out[0] += impl_->h_bout[3U * b + 0U];
                evals_out[1] += impl_->h_bout[3U * b + 1U];
                evals_out[2] += impl_->h_bout[3U * b + 2U];
            }
            return;
        }
        const size_t strip_pairs_cap = Impl::kBottomStripElems >> 1;
        ARCHZKP_CHECK(n_lo <= strip_pairs_cap);
        const size_t hi_cap = std::min(n_hi, std::max<size_t>(1ULL, strip_pairs_cap / n_lo));
        impl_->d_eq_hi.ensure(hi_cap, "ensure stream unit_fp d_eq_hi");
        evals_out = {ExtField::zero(), ExtField::zero(), ExtField::zero()};
        for (size_t hi_off = 0; hi_off < n_hi; hi_off += hi_cap) {
            const size_t hi_take = std::min(hi_cap, n_hi - hi_off);
            const size_t strip_pairs = hi_take * n_lo;
            const uint64_t pair_off = static_cast<uint64_t>(hi_off) * static_cast<uint64_t>(n_lo);
            check_cuda(cudaMemcpy(impl_->d_eq_hi.get(), eq_hi.data() + hi_off,
                                  hi_take * sizeof(ExtField), cudaMemcpyHostToDevice),
                       "memcpy stream unit_fp d_eq_hi");
            const unsigned num_blocks = static_cast<unsigned>(
                std::min<size_t>(Impl::kMaxBlocks, (strip_pairs + 255ULL) / 256ULL));
            impl_->src_bundle.launch_bottom_r0_eval_unit_fp(
                pair_off, strip_pairs, impl_->d_eq_lo.get(), impl_->d_eq_hi.get(), lo_mask, log2_n_lo,
                lambda_k, num_blocks, impl_->d_bout.get());
            check_cuda(cudaMemcpy(impl_->h_bout.data(), impl_->d_bout.get(),
                                  3ULL * num_blocks * sizeof(ExtField), cudaMemcpyDeviceToHost),
                       "memcpy stream unit_fp h_bout");
            for (unsigned b = 0; b < num_blocks; ++b) {
                evals_out[0] += impl_->h_bout[3U * b + 0U];
                evals_out[1] += impl_->h_bout[3U * b + 1U];
                evals_out[2] += impl_->h_bout[3U * b + 2U];
            }
        }
        return;
    }

    // Streamed bottom-layer Round 0 (general non-unit-Fp trees when half_layer > 4M elems)
    if (r == 0U && impl_->active_is_bottom && !impl_->bottom_cached_in_strip) {
        const size_t strip_pairs_cap = Impl::kBottomStripElems >> 1;
        ARCHZKP_CHECK(n_lo <= strip_pairs_cap);
        const size_t hi_cap = std::min(n_hi, std::max<size_t>(1ULL, strip_pairs_cap / n_lo));
        const size_t elem_cap = 2ULL * hi_cap * n_lo;

        impl_->d_strip_p0.ensure(elem_cap, "ensure stream d_strip_p0");
        impl_->d_strip_q0.ensure(elem_cap, "ensure stream d_strip_q0");
        impl_->d_strip_p1.ensure(elem_cap, "ensure stream d_strip_p1");
        impl_->d_strip_q1.ensure(elem_cap, "ensure stream d_strip_q1");
        impl_->d_eq_hi.ensure(hi_cap, "ensure stream d_eq_hi");

        evals_out = {ExtField::zero(), ExtField::zero(), ExtField::zero()};
        for (size_t hi_off = 0; hi_off < n_hi; hi_off += hi_cap) {
            const size_t hi_take = std::min(hi_cap, n_hi - hi_off);
            const size_t strip_pairs = hi_take * n_lo;
            const size_t elem_take = 2ULL * strip_pairs;
            const uint64_t elem_off = 2ULL * hi_off * n_lo;

            impl_->src_bundle.launch_leaf_strip_materialize(
                elem_off, elem_take, impl_->d_strip_p0.get(), impl_->d_strip_q0.get(),
                impl_->d_strip_p1.get(), impl_->d_strip_q1.get());
            check_cuda(cudaMemcpy(impl_->d_eq_hi.get(), eq_hi.data() + hi_off,
                                  hi_take * sizeof(ExtField), cudaMemcpyHostToDevice),
                       "memcpy stream d_eq_hi");

            const unsigned num_blocks = static_cast<unsigned>(
                std::min<size_t>(Impl::kMaxBlocks, (strip_pairs + 255ULL) / 256ULL));
            logup_gkr_round_evals_kernel<<<num_blocks, 256>>>(
                impl_->d_strip_p0.get(), impl_->d_strip_q0.get(), impl_->d_strip_p1.get(), impl_->d_strip_q1.get(),
                impl_->d_eq_lo.get(), impl_->d_eq_hi.get(), lo_mask, log2_n_lo, strip_pairs, lambda_k,
                impl_->d_bout.get());
            check_cuda(cudaGetLastError(), "gkr_tree stream round_evals_kernel");
            check_cuda(cudaMemcpy(impl_->h_bout.data(), impl_->d_bout.get(),
                                  3ULL * num_blocks * sizeof(ExtField), cudaMemcpyDeviceToHost),
                       "memcpy stream h_bout");
            for (unsigned b = 0; b < num_blocks; ++b) {
                evals_out[0] += impl_->h_bout[3U * b + 0U];
                evals_out[1] += impl_->h_bout[3U * b + 1U];
                evals_out[2] += impl_->h_bout[3U * b + 2U];
            }
        }
        return;
    }

    // Resident single-launch round evaluation (all layers k < ell-1, cached bottom r=0, and all r >= 1!)
    const ExtField* p0_ptr = nullptr;
    const ExtField* q0_ptr = nullptr;
    const ExtField* p1_ptr = nullptr;
    const ExtField* q1_ptr = nullptr;
    if (r == 0U) {
        if (impl_->active_is_bottom) {
            p0_ptr = impl_->d_strip_p0.get();
            q0_ptr = impl_->d_strip_q0.get();
            p1_ptr = impl_->d_strip_p1.get();
            q1_ptr = impl_->d_strip_q1.get();
        } else {
            p0_ptr = impl_->slab_p0;
            q0_ptr = impl_->slab_q0;
            p1_ptr = impl_->slab_p1;
            q1_ptr = impl_->slab_q1;
        }
    } else {
        p0_ptr = impl_->cur_p0_ptr;
        q0_ptr = impl_->cur_q0_ptr;
        p1_ptr = impl_->cur_p1_ptr;
        q1_ptr = impl_->cur_q1_ptr;
    }

    impl_->d_eq_hi.ensure(n_hi, "ensure gkr_tree d_eq_hi");
    check_cuda(cudaMemcpy(impl_->d_eq_hi.get(), eq_hi.data(), n_hi * sizeof(ExtField), cudaMemcpyHostToDevice),
               "memcpy gkr_tree d_eq_hi");

    const unsigned num_blocks = static_cast<unsigned>(
        std::min<size_t>(Impl::kMaxBlocks, (half + 255ULL) / 256ULL));
    logup_gkr_round_evals_kernel<<<num_blocks, 256>>>(
        p0_ptr, q0_ptr, p1_ptr, q1_ptr, impl_->d_eq_lo.get(), impl_->d_eq_hi.get(),
        lo_mask, log2_n_lo, half, lambda_k, impl_->d_bout.get());
    check_cuda(cudaGetLastError(), "gkr_tree resident round_evals_kernel");
    check_cuda(cudaMemcpy(impl_->h_bout.data(), impl_->d_bout.get(),
                          3ULL * num_blocks * sizeof(ExtField), cudaMemcpyDeviceToHost),
               "memcpy gkr_tree h_bout");

    evals_out = {ExtField::zero(), ExtField::zero(), ExtField::zero()};
    for (unsigned b = 0; b < num_blocks; ++b) {
        evals_out[0] += impl_->h_bout[3U * b + 0U];
        evals_out[1] += impl_->h_bout[3U * b + 1U];
        evals_out[2] += impl_->h_bout[3U * b + 2U];
    }
}

void CudaLogUpGkrTree::fold_layer_round(uint32_t r, ExtField gamma_r) {
    ARCHZKP_CHECK(r < impl_->active_k);
    const size_t nh = impl_->cur_len >> 1;
    ARCHZKP_CHECK(nh >= 1);

    if (impl_->cpu_tail_active) {
        impl_->h_np0.resize(nh);
        impl_->h_nq0.resize(nh);
        impl_->h_np1.resize(nh);
        impl_->h_nq1.resize(nh);
        for (size_t i = 0ULL; i < nh; ++i) {
            const size_t i0 = 2ULL * i;
            const size_t i1 = i0 + 1ULL;
            impl_->h_np0[i] = impl_->h_p0[i0] + gamma_r * (impl_->h_p0[i1] - impl_->h_p0[i0]);
            impl_->h_nq0[i] = impl_->h_q0[i0] + gamma_r * (impl_->h_q0[i1] - impl_->h_q0[i0]);
            impl_->h_np1[i] = impl_->h_p1[i0] + gamma_r * (impl_->h_p1[i1] - impl_->h_p1[i0]);
            impl_->h_nq1[i] = impl_->h_q1[i0] + gamma_r * (impl_->h_q1[i1] - impl_->h_q1[i0]);
        }
        impl_->h_p0.swap(impl_->h_np0);
        impl_->h_q0.swap(impl_->h_nq0);
        impl_->h_p1.swap(impl_->h_np1);
        impl_->h_q1.swap(impl_->h_nq1);
        impl_->cur_len = nh;
        return;
    }

    if (r == 0U) {
        if (impl_->active_is_bottom) {
            impl_->d_cur_p0.ensure(nh, "ensure gkr_tree d_cur_p0");
            impl_->d_cur_q0.ensure(nh, "ensure gkr_tree d_cur_q0");
            impl_->d_cur_p1.ensure(nh, "ensure gkr_tree d_cur_p1");
            impl_->d_cur_q1.ensure(nh, "ensure gkr_tree d_cur_q1");
            impl_->cur_p0_ptr = impl_->d_cur_p0.get();
            impl_->cur_q0_ptr = impl_->d_cur_q0.get();
            impl_->cur_p1_ptr = impl_->d_cur_p1.get();
            impl_->cur_q1_ptr = impl_->d_cur_q1.get();
        }

        if (impl_->active_is_bottom && impl_->src_bundle.is_unit_fp_fast) {
            if (impl_->src_bundle.all_cols_resident) {
                impl_->src_bundle.launch_bottom_r0_fold_unit_fp(
                    0ULL, nh, gamma_r,
                    impl_->cur_p0_ptr, impl_->cur_q0_ptr,
                    impl_->cur_p1_ptr, impl_->cur_q1_ptr);
            } else {
                const size_t pair_cap = Impl::kBottomStripElems >> 1;
                for (size_t pair_off = 0; pair_off < nh; pair_off += pair_cap) {
                    const size_t pair_take = std::min(pair_cap, nh - pair_off);
                    impl_->src_bundle.launch_bottom_r0_fold_unit_fp(
                        static_cast<uint64_t>(pair_off), pair_take, gamma_r,
                        impl_->cur_p0_ptr + pair_off, impl_->cur_q0_ptr + pair_off,
                        impl_->cur_p1_ptr + pair_off, impl_->cur_q1_ptr + pair_off);
                }
            }
            // Source Fp columns are no longer needed after bottom-layer Round 0 fold!
            impl_->src_bundle.val_holders.clear();
            impl_->cur_len = nh;
            impl_->maybe_enter_cpu_tail();
            return;
        }

        if (impl_->active_is_bottom && !impl_->bottom_cached_in_strip) {
            const size_t pair_cap = Impl::kBottomStripElems >> 1;
            const size_t elem_cap = 2ULL * pair_cap;
            impl_->d_strip_p0.ensure(elem_cap, "ensure fold stream d_strip_p0");
            impl_->d_strip_q0.ensure(elem_cap, "ensure fold stream d_strip_q0");
            impl_->d_strip_p1.ensure(elem_cap, "ensure fold stream d_strip_p1");
            impl_->d_strip_q1.ensure(elem_cap, "ensure fold stream d_strip_q1");

            for (size_t pair_off = 0; pair_off < nh; pair_off += pair_cap) {
                const size_t pair_take = std::min(pair_cap, nh - pair_off);
                const size_t elem_take = 2ULL * pair_take;
                const uint64_t elem_off = 2ULL * pair_off;
                impl_->src_bundle.launch_leaf_strip_materialize(
                    elem_off, elem_take, impl_->d_strip_p0.get(), impl_->d_strip_q0.get(),
                    impl_->d_strip_p1.get(), impl_->d_strip_q1.get());
                const unsigned blocks = static_cast<unsigned>(
                    std::min<size_t>((pair_take + 255ULL) / 256ULL, 65535ULL));
                logup_gkr_fold4_kernel<<<blocks, 256>>>(
                    impl_->d_strip_p0.get(), impl_->d_strip_q0.get(), impl_->d_strip_p1.get(), impl_->d_strip_q1.get(),
                    pair_take, gamma_r,
                    impl_->cur_p0_ptr + pair_off, impl_->cur_q0_ptr + pair_off,
                    impl_->cur_p1_ptr + pair_off, impl_->cur_q1_ptr + pair_off);
                check_cuda(cudaGetLastError(), "gkr_tree stream fold4_kernel");
            }
            impl_->d_strip_p0.reset();
            impl_->d_strip_q0.reset();
            impl_->d_strip_p1.reset();
            impl_->d_strip_q1.reset();
        } else {
            const ExtField* p0_ptr = impl_->active_is_bottom ? impl_->d_strip_p0.get() : impl_->slab_p0;
            const ExtField* q0_ptr = impl_->active_is_bottom ? impl_->d_strip_q0.get() : impl_->slab_q0;
            const ExtField* p1_ptr = impl_->active_is_bottom ? impl_->d_strip_p1.get() : impl_->slab_p1;
            const ExtField* q1_ptr = impl_->active_is_bottom ? impl_->d_strip_q1.get() : impl_->slab_q1;

            const unsigned blocks = static_cast<unsigned>(std::min<size_t>((nh + 255ULL) / 256ULL, 65535ULL));
            logup_gkr_fold4_kernel<<<blocks, 256>>>(
                p0_ptr, q0_ptr, p1_ptr, q1_ptr, nh, gamma_r,
                impl_->cur_p0_ptr, impl_->cur_q0_ptr, impl_->cur_p1_ptr, impl_->cur_q1_ptr);
            check_cuda(cudaGetLastError(), "gkr_tree r0 fold4_kernel");

            if (impl_->active_is_bottom) {
                impl_->d_strip_p0.reset();
                impl_->d_strip_q0.reset();
                impl_->d_strip_p1.reset();
                impl_->d_strip_q1.reset();
            }
        }
        impl_->cur_len = nh;
        impl_->maybe_enter_cpu_tail();
        return;
    }

    // Rounds r >= 1: ping-pong fold in HBM3 (in-slab aliased during Phase A; DeviceBuf during Phase B)!
    if (impl_->active_is_bottom) {
        impl_->d_nxt_p0.ensure(nh, "ensure gkr_tree d_nxt_p0");
        impl_->d_nxt_q0.ensure(nh, "ensure gkr_tree d_nxt_q0");
        impl_->d_nxt_p1.ensure(nh, "ensure gkr_tree d_nxt_p1");
        impl_->d_nxt_q1.ensure(nh, "ensure gkr_tree d_nxt_q1");
        impl_->nxt_p0_ptr = impl_->d_nxt_p0.get();
        impl_->nxt_q0_ptr = impl_->d_nxt_q0.get();
        impl_->nxt_p1_ptr = impl_->d_nxt_p1.get();
        impl_->nxt_q1_ptr = impl_->d_nxt_q1.get();
    }

    const unsigned blocks = static_cast<unsigned>(std::min<size_t>((nh + 255ULL) / 256ULL, 65535ULL));
    logup_gkr_fold4_kernel<<<blocks, 256>>>(
        impl_->cur_p0_ptr, impl_->cur_q0_ptr, impl_->cur_p1_ptr, impl_->cur_q1_ptr,
        nh, gamma_r,
        impl_->nxt_p0_ptr, impl_->nxt_q0_ptr, impl_->nxt_p1_ptr, impl_->nxt_q1_ptr);
    check_cuda(cudaGetLastError(), "gkr_tree fold4_kernel");

    if (impl_->active_is_bottom) {
        std::swap(impl_->d_cur_p0, impl_->d_nxt_p0);
        std::swap(impl_->d_cur_q0, impl_->d_nxt_q0);
        std::swap(impl_->d_cur_p1, impl_->d_nxt_p1);
        std::swap(impl_->d_cur_q1, impl_->d_nxt_q1);
    }
    std::swap(impl_->cur_p0_ptr, impl_->nxt_p0_ptr);
    std::swap(impl_->cur_q0_ptr, impl_->nxt_q0_ptr);
    std::swap(impl_->cur_p1_ptr, impl_->nxt_p1_ptr);
    std::swap(impl_->cur_q1_ptr, impl_->nxt_q1_ptr);
    impl_->cur_len = nh;
    impl_->maybe_enter_cpu_tail();
}

std::array<ExtField, 4> CudaLogUpGkrTree::finish_layer() {
    ARCHZKP_CHECK(impl_->cur_len == 1);
    if (impl_->cpu_tail_active) {
        return {impl_->h_p0[0], impl_->h_q0[0], impl_->h_p1[0], impl_->h_q1[0]};
    }
    std::array<ExtField, 4> out{};
    check_cuda(cudaMemcpy(&out[0], impl_->cur_p0_ptr, sizeof(ExtField), cudaMemcpyDeviceToHost), "memcpy fin p0");
    check_cuda(cudaMemcpy(&out[1], impl_->cur_q0_ptr, sizeof(ExtField), cudaMemcpyDeviceToHost), "memcpy fin q0");
    check_cuda(cudaMemcpy(&out[2], impl_->cur_p1_ptr, sizeof(ExtField), cudaMemcpyDeviceToHost), "memcpy fin p1");
    check_cuda(cudaMemcpy(&out[3], impl_->cur_q1_ptr, sizeof(ExtField), cudaMemcpyDeviceToHost), "memcpy fin q1");
    return out;
}

// ============================================================================
// Standalone Per-Layer GPU-Resident LogUp-GKR Session (Fallback for Huge Trees)
// ============================================================================

struct CudaLogUpGkrLayerSession::Impl {
    size_t cur_len = 0;
    DeviceBuf<ExtField> d_cur_p0, d_cur_q0, d_cur_p1, d_cur_q1;
    DeviceBuf<ExtField> d_nxt_p0, d_nxt_q0, d_nxt_p1, d_nxt_q1;
    DeviceBuf<ExtField> d_eq_lo, d_eq_hi, d_bout;
    std::vector<ExtField> h_bout;
    static constexpr unsigned kMaxBlocks = 512U;
};

CudaLogUpGkrLayerSession::CudaLogUpGkrLayerSession(std::span<const ExtField> p0,
                                                   std::span<const ExtField> q0,
                                                   std::span<const ExtField> p1,
                                                   std::span<const ExtField> q1)
    : impl_(new Impl()) {
    const size_t n = p0.size();
    ARCHZKP_CHECK(n >= 2 && is_pow2_u64(n) && q0.size() == n && p1.size() == n && q1.size() == n);
    impl_->cur_len = n;
    impl_->d_cur_p0.alloc(n, "malloc gkr_sess p0");
    impl_->d_cur_q0.alloc(n, "malloc gkr_sess q0");
    impl_->d_cur_p1.alloc(n, "malloc gkr_sess p1");
    impl_->d_cur_q1.alloc(n, "malloc gkr_sess q1");
    check_cuda(cudaMemcpy(impl_->d_cur_p0.get(), p0.data(), n * sizeof(ExtField), cudaMemcpyHostToDevice),
               "memcpy gkr_sess p0");
    check_cuda(cudaMemcpy(impl_->d_cur_q0.get(), q0.data(), n * sizeof(ExtField), cudaMemcpyHostToDevice),
               "memcpy gkr_sess q0");
    check_cuda(cudaMemcpy(impl_->d_cur_p1.get(), p1.data(), n * sizeof(ExtField), cudaMemcpyHostToDevice),
               "memcpy gkr_sess p1");
    check_cuda(cudaMemcpy(impl_->d_cur_q1.get(), q1.data(), n * sizeof(ExtField), cudaMemcpyHostToDevice),
               "memcpy gkr_sess q1");

    const size_t nh = n >> 1;
    impl_->d_nxt_p0.alloc(nh, "malloc gkr_sess nxt p0");
    impl_->d_nxt_q0.alloc(nh, "malloc gkr_sess nxt q0");
    impl_->d_nxt_p1.alloc(nh, "malloc gkr_sess nxt p1");
    impl_->d_nxt_q1.alloc(nh, "malloc gkr_sess nxt q1");
    impl_->d_bout.alloc(3ULL * Impl::kMaxBlocks, "malloc gkr_sess bout");
    impl_->h_bout.resize(3ULL * Impl::kMaxBlocks);
}

CudaLogUpGkrLayerSession::~CudaLogUpGkrLayerSession() {
    delete impl_;
}

void CudaLogUpGkrLayerSession::eval_round(std::span<const ExtField> eq_lo,
                                          std::span<const ExtField> eq_hi,
                                          ExtField lambda_k,
                                          std::array<ExtField, 3>& evals_out) {
    const size_t half = impl_->cur_len >> 1;
    ARCHZKP_CHECK(is_pow2_u64(eq_lo.size()) && is_pow2_u64(eq_hi.size()) && eq_lo.size() * eq_hi.size() == half);
    const uint32_t log2_n_lo = log2_exact_u64(eq_lo.size());
    const size_t lo_mask = eq_lo.size() - 1ULL;

    impl_->d_eq_lo.ensure(eq_lo.size(), "ensure gkr_sess eq_lo");
    impl_->d_eq_hi.ensure(eq_hi.size(), "ensure gkr_sess eq_hi");
    check_cuda(cudaMemcpy(impl_->d_eq_lo.get(), eq_lo.data(), eq_lo.size() * sizeof(ExtField), cudaMemcpyHostToDevice),
               "memcpy gkr_sess eq_lo");
    check_cuda(cudaMemcpy(impl_->d_eq_hi.get(), eq_hi.data(), eq_hi.size() * sizeof(ExtField), cudaMemcpyHostToDevice),
               "memcpy gkr_sess eq_hi");

    const unsigned num_blocks = static_cast<unsigned>(
        std::min<size_t>(Impl::kMaxBlocks, (half + 255ULL) / 256ULL));
    logup_gkr_round_evals_kernel<<<num_blocks, 256>>>(
        impl_->d_cur_p0.get(), impl_->d_cur_q0.get(), impl_->d_cur_p1.get(), impl_->d_cur_q1.get(),
        impl_->d_eq_lo.get(), impl_->d_eq_hi.get(), lo_mask, log2_n_lo, half, lambda_k, impl_->d_bout.get());
    check_cuda(cudaGetLastError(), "gkr_sess round_evals_kernel");
    check_cuda(cudaMemcpy(impl_->h_bout.data(), impl_->d_bout.get(),
                          3ULL * num_blocks * sizeof(ExtField), cudaMemcpyDeviceToHost),
               "memcpy gkr_sess bout");

    evals_out = {ExtField::zero(), ExtField::zero(), ExtField::zero()};
    for (unsigned b = 0; b < num_blocks; ++b) {
        evals_out[0] += impl_->h_bout[3U * b + 0U];
        evals_out[1] += impl_->h_bout[3U * b + 1U];
        evals_out[2] += impl_->h_bout[3U * b + 2U];
    }
}

void CudaLogUpGkrLayerSession::fold_round(ExtField gamma_r) {
    const size_t nh = impl_->cur_len >> 1;
    ARCHZKP_CHECK(nh >= 1);
    const unsigned blocks = static_cast<unsigned>(std::min<size_t>((nh + 255ULL) / 256ULL, 65535ULL));
    logup_gkr_fold4_kernel<<<blocks, 256>>>(
        impl_->d_cur_p0.get(), impl_->d_cur_q0.get(), impl_->d_cur_p1.get(), impl_->d_cur_q1.get(),
        nh, gamma_r,
        impl_->d_nxt_p0.get(), impl_->d_nxt_q0.get(), impl_->d_nxt_p1.get(), impl_->d_nxt_q1.get());
    check_cuda(cudaGetLastError(), "gkr_sess fold4_kernel");

    std::swap(impl_->d_cur_p0, impl_->d_nxt_p0);
    std::swap(impl_->d_cur_q0, impl_->d_nxt_q0);
    std::swap(impl_->d_cur_p1, impl_->d_nxt_p1);
    std::swap(impl_->d_cur_q1, impl_->d_nxt_q1);
    impl_->cur_len = nh;
}

std::array<ExtField, 4> CudaLogUpGkrLayerSession::fetch_endpoints() {
    ARCHZKP_CHECK(impl_->cur_len == 1);
    std::array<ExtField, 4> out{};
    check_cuda(cudaMemcpy(&out[0], impl_->d_cur_p0.get(), sizeof(ExtField), cudaMemcpyDeviceToHost), "memcpy sess p0");
    check_cuda(cudaMemcpy(&out[1], impl_->d_cur_q0.get(), sizeof(ExtField), cudaMemcpyDeviceToHost), "memcpy sess q0");
    check_cuda(cudaMemcpy(&out[2], impl_->d_cur_p1.get(), sizeof(ExtField), cudaMemcpyDeviceToHost), "memcpy sess p1");
    check_cuda(cudaMemcpy(&out[3], impl_->d_cur_q1.get(), sizeof(ExtField), cudaMemcpyDeviceToHost), "memcpy sess q1");
    return out;
}

// ============================================================================
// GPU LogUp* Pushforward Accumulator & Jagged Dense Sum-Check Kernels (0 B Spills)
// ============================================================================

namespace {

__device__ __forceinline__ void dev_atomic_add_fp(uint64_t* addr, Fp delta) {
    if (delta.v == 0ULL) return;
    unsigned long long* uaddr = reinterpret_cast<unsigned long long*>(addr);
    unsigned long long old_val = *uaddr;
    while (true) {
        const Fp next_fp = Fp::from_raw_unchecked(static_cast<uint64_t>(old_val)) + delta;
        const unsigned long long assumed = old_val;
        old_val = atomicCAS(uaddr, assumed, static_cast<unsigned long long>(next_fp.v));
        if (old_val == assumed) break;
    }
}

__global__ __launch_bounds__(256) void logup_star_pushforward_kernel(
    const Fp* __restrict__ idx1,
    Fp scale1,
    Fp shift,
    const Fp* __restrict__ idx2,
    Fp scale2,
    const ExtField* __restrict__ eq_lo,
    const ExtField* __restrict__ eq_hi,
    size_t lo_mask,
    uint32_t log2_n_lo,
    uint64_t base_off,
    size_t count,
    ExtField beta,
    uint64_t table_size,
    ExtField* __restrict__ m_push,
    uint32_t* __restrict__ d_oob) {
    const unsigned lane = threadIdx.x & 31U;
    const size_t gid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;

    for (size_t local_i = gid; local_i < count; local_i += stride) {
        Fp k_fp = idx1[local_i] * scale1 + shift;
        if (idx2 != nullptr) {
            k_fp += idx2[local_i] * scale2;
        }
        const uint64_t k = k_fp.v;
        if (k >= table_size) {
            atomicOr(d_oob, 1U);
            continue;
        }
        const uint64_t global_i = base_off + static_cast<uint64_t>(local_i);
        const ExtField w = beta * (eq_lo[global_i & lo_mask] * eq_hi[global_i >> log2_n_lo]);
        const uint32_t kb = static_cast<uint32_t>(k);

        const unsigned active = __activemask();
        const unsigned peers = __match_any_sync(active, kb);
        const unsigned leader = static_cast<unsigned>(__ffs(peers) - 1);
        ExtField sum = w;
        unsigned rem = peers & ~(1U << leader);
        while (rem != 0U) {
            const unsigned src_lane = static_cast<unsigned>(__ffs(rem) - 1);
            const uint64_t r0 = __shfl_sync(peers, w.c0.v, static_cast<int>(src_lane));
            const uint64_t r1 = __shfl_sync(peers, w.c1.v, static_cast<int>(src_lane));
            const uint64_t r2 = __shfl_sync(peers, w.c2.v, static_cast<int>(src_lane));
            if (lane == leader) {
                sum.c0 += Fp::from_raw_unchecked(r0);
                sum.c1 += Fp::from_raw_unchecked(r1);
                sum.c2 += Fp::from_raw_unchecked(r2);
            }
            rem &= (rem - 1U);
        }
        if (lane == leader) {
            dev_atomic_add_fp(&m_push[kb].c0.v, sum.c0);
            dev_atomic_add_fp(&m_push[kb].c1.v, sum.c1);
            dev_atomic_add_fp(&m_push[kb].c2.v, sum.c2);
        }
    }
}

__global__ __launch_bounds__(128) void logup_star_pushforward_warp_priv_kernel(
    const Fp* __restrict__ idx1,
    Fp scale1,
    Fp shift,
    const Fp* __restrict__ idx2,
    Fp scale2,
    const ExtField* __restrict__ eq_lo,
    const ExtField* __restrict__ eq_hi,
    size_t lo_mask,
    uint32_t log2_n_lo,
    uint64_t base_off,
    size_t count,
    uint64_t table_size,
    ExtField* __restrict__ priv_tables,
    uint32_t* __restrict__ d_oob) {
    const unsigned lane = threadIdx.x & 31U;
    const uint64_t warp_gid = static_cast<uint64_t>(blockIdx.x) * 4ULL + static_cast<uint64_t>(threadIdx.x >> 5U);
    ExtField* __restrict__ my_tbl = priv_tables + warp_gid * table_size;
    const size_t gid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;

    for (size_t local_i = gid; local_i < count; local_i += stride) {
        Fp k_fp = idx1[local_i] * scale1 + shift;
        if (idx2 != nullptr) {
            k_fp += idx2[local_i] * scale2;
        }
        const uint64_t k = k_fp.v;
        if (k >= table_size) {
            atomicOr(d_oob, 1U);
            continue;
        }
        const uint64_t global_i = base_off + static_cast<uint64_t>(local_i);
        const ExtField w = eq_lo[global_i & lo_mask] * eq_hi[global_i >> log2_n_lo];
        const uint32_t kb = static_cast<uint32_t>(k);

        const unsigned active = __activemask();
        const unsigned peers = __match_any_sync(active, kb);
        const unsigned leader = static_cast<unsigned>(__ffs(peers) - 1);
        ExtField sum = w;
        unsigned rem = peers & ~(1U << leader);
        while (rem != 0U) {
            const unsigned src_lane = static_cast<unsigned>(__ffs(rem) - 1);
            const uint64_t r0 = __shfl_sync(peers, w.c0.v, static_cast<int>(src_lane));
            const uint64_t r1 = __shfl_sync(peers, w.c1.v, static_cast<int>(src_lane));
            const uint64_t r2 = __shfl_sync(peers, w.c2.v, static_cast<int>(src_lane));
            if (lane == leader) {
                sum.c0 += Fp::from_raw_unchecked(r0);
                sum.c1 += Fp::from_raw_unchecked(r1);
                sum.c2 += Fp::from_raw_unchecked(r2);
            }
            rem &= (rem - 1U);
        }
        if (lane == leader) {
            ExtField cur = my_tbl[kb];
            cur += sum;
            my_tbl[kb] = cur;
        }
    }
}

__global__ __launch_bounds__(256) void reduce_ext_replicas_kernel(
    ExtField* __restrict__ priv_tables,
    uint64_t table_size,
    uint32_t num_replicas) {
    const size_t gid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (uint64_t k = gid; k < table_size; k += stride) {
        ExtField acc = priv_tables[k];
        for (uint32_t r = 1U; r < num_replicas; ++r) {
            acc += priv_tables[static_cast<uint64_t>(r) * table_size + k];
        }
        priv_tables[k] = acc;
    }
}

__global__ __launch_bounds__(256) void jagged_scatter_1d_kernel(
    const ExtField* __restrict__ eq_lo,
    const ExtField* __restrict__ eq_hi,
    uint64_t lo_mask,
    uint32_t m_lo,
    uint64_t u_lo,
    uint64_t dst_base,
    uint64_t count,
    ExtField* __restrict__ w_out) {
    const size_t gid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t off = gid; off < count; off += stride) {
        const uint64_t u = u_lo + static_cast<uint64_t>(off);
        const ExtField eh = eq_hi[u >> m_lo];
        if (!eh.is_zero()) {
            w_out[dst_base + off] += eh * eq_lo[u & lo_mask];
        }
    }
}

__global__ __launch_bounds__(256) void jagged_scatter_2d_kernel(
    const ExtField* __restrict__ eq_rows,
    const ExtField* __restrict__ eq_clo,
    const ExtField* __restrict__ eq_chi,
    uint64_t clo_mask,
    uint32_t m_lo,
    uint64_t t_start,
    uint64_t row_len_2d,
    uint64_t row_lo,
    uint64_t row_hi,
    uint64_t chunk_start,
    uint64_t chunk_end,
    ExtField* __restrict__ w_out) {
    const size_t gid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (uint64_t row = row_lo + static_cast<uint64_t>(blockIdx.y); row < row_hi;
         row += static_cast<uint64_t>(gridDim.y)) {
        const uint64_t r_start = t_start + row * row_len_2d;
        const uint64_t r_end = r_start + row_len_2d;
        if (r_end <= chunk_start || r_start >= chunk_end) continue;
        const uint64_t v_lo = (chunk_start > r_start) ? (chunk_start - r_start) : 0ULL;
        const uint64_t v_hi = (r_end < chunk_end) ? row_len_2d : (chunk_end - r_start);
        const uint64_t count = v_hi - v_lo;
        const ExtField row_sc = eq_rows[row];
        if (row_sc.is_zero()) continue;
        for (size_t off = gid; off < count; off += stride) {
            const uint64_t v = v_lo + static_cast<uint64_t>(off);
            const ExtField w = row_sc * (eq_clo[v & clo_mask] * eq_chi[v >> m_lo]);
            const size_t dst = static_cast<size_t>((r_start + v) - chunk_start);
            w_out[dst] += w;
        }
    }
}

__global__ __launch_bounds__(256) void jagged_sc_accum_block_sums_kernel(
    const ExtField* __restrict__ block_out,
    unsigned num_blocks,
    ExtField* __restrict__ accum_3) {
    __shared__ uint64_t s_f0[8 * 3];
    __shared__ uint64_t s_f1[8 * 3];
    __shared__ uint64_t s_f2[8 * 3];

    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31U;
    const unsigned warp = tid >> 5U;

    ExtField a0 = ExtField::zero();
    ExtField a1 = ExtField::zero();
    ExtField a2 = ExtField::zero();
    for (unsigned b = tid; b < num_blocks; b += blockDim.x) {
        a0 += block_out[3U * b + 0U];
        a1 += block_out[3U * b + 1U];
        a2 += block_out[3U * b + 2U];
    }

    a0 = dev_warp_reduce_ext(a0);
    a1 = dev_warp_reduce_ext(a1);
    a2 = dev_warp_reduce_ext(a2);
    if (lane == 0U) {
        dev_store_smem_ext(s_f0, warp, a0);
        dev_store_smem_ext(s_f1, warp, a1);
        dev_store_smem_ext(s_f2, warp, a2);
    }
    __syncthreads();

    if (warp == 0U) {
        ExtField b0 = (lane < 8U) ? dev_load_smem_ext(s_f0, lane) : ExtField::zero();
        ExtField b1 = (lane < 8U) ? dev_load_smem_ext(s_f1, lane) : ExtField::zero();
        ExtField b2 = (lane < 8U) ? dev_load_smem_ext(s_f2, lane) : ExtField::zero();
        b0 = dev_warp_reduce_ext(b0);
        b1 = dev_warp_reduce_ext(b1);
        b2 = dev_warp_reduce_ext(b2);
        if (lane == 0U) {
            accum_3[0] += b0;
            accum_3[1] += b1;
            accum_3[2] += b2;
        }
    }
}

__global__ __launch_bounds__(256) void jagged_sc_fold2_fp_ext_kernel(
    const Fp* __restrict__ d_fp,
    const ExtField* __restrict__ w_ext,
    size_t len,
    size_t quad_count,
    ExtField g0,
    ExtField g1,
    ExtField* __restrict__ d_out,
    ExtField* __restrict__ w_out) {
    const size_t gid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t q = gid; q < quad_count; q += stride) {
        const size_t i0 = 4ULL * q;
        const size_t i1 = i0 + 1ULL;
        const size_t i2 = i0 + 2ULL;
        const size_t i3 = i0 + 3ULL;
        const Fp d0 = d_fp[i0];
        const Fp d1 = (i1 < len) ? d_fp[i1] : Fp::zero();
        const Fp d2 = (i2 < len) ? d_fp[i2] : Fp::zero();
        const Fp d3 = (i3 < len) ? d_fp[i3] : Fp::zero();
        const ExtField da0 = ExtField(d0) + g0 * (d1 - d0);
        const ExtField da1 = ExtField(d2) + g0 * (d3 - d2);
        d_out[q] = da0 + g1 * (da1 - da0);

        const ExtField w0 = w_ext[i0];
        const ExtField w1 = (i1 < len) ? w_ext[i1] : ExtField::zero();
        const ExtField w2 = (i2 < len) ? w_ext[i2] : ExtField::zero();
        const ExtField w3 = (i3 < len) ? w_ext[i3] : ExtField::zero();
        const ExtField wa0 = w0 + g0 * (w1 - w0);
        const ExtField wa1 = w2 + g0 * (w3 - w2);
        w_out[q] = wa0 + g1 * (wa1 - wa0);
    }
}

__global__ __launch_bounds__(256) void jagged_sc_eval_fp_ext_kernel(
    const Fp* __restrict__ d_fp,
    const ExtField* __restrict__ w_ext,
    size_t len,
    size_t pair_count,
    ExtField* __restrict__ block_out) {
    __shared__ uint64_t s_f0[8 * 3];
    __shared__ uint64_t s_f1[8 * 3];
    __shared__ uint64_t s_f2[8 * 3];

    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31U;
    const unsigned warp = tid >> 5U;
    const size_t gid = static_cast<size_t>(blockIdx.x) * blockDim.x + tid;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;

    ExtField acc0 = ExtField::zero();
    ExtField acc1 = ExtField::zero();
    ExtField acc2 = ExtField::zero();

    for (size_t i = gid; i < pair_count; i += stride) {
        const size_t i0 = 2ULL * i;
        const size_t i1 = i0 + 1ULL;
        const Fp d0 = d_fp[i0];
        const Fp d1 = (i1 < len) ? d_fp[i1] : Fp::zero();
        const Fp d2 = (d1 + d1) - d0;
        const ExtField w0 = w_ext[i0];
        const ExtField w1 = (i1 < len) ? w_ext[i1] : ExtField::zero();
        const ExtField w2 = (w1 + w1) - w0;
        acc0 += w0 * d0;
        acc1 += w1 * d1;
        acc2 += w2 * d2;
    }

    acc0 = dev_warp_reduce_ext(acc0);
    acc1 = dev_warp_reduce_ext(acc1);
    acc2 = dev_warp_reduce_ext(acc2);
    if (lane == 0U) {
        dev_store_smem_ext(s_f0, warp, acc0);
        dev_store_smem_ext(s_f1, warp, acc1);
        dev_store_smem_ext(s_f2, warp, acc2);
    }
    __syncthreads();

    if (warp == 0U) {
        ExtField b0 = (lane < 8U) ? dev_load_smem_ext(s_f0, lane) : ExtField::zero();
        ExtField b1 = (lane < 8U) ? dev_load_smem_ext(s_f1, lane) : ExtField::zero();
        ExtField b2 = (lane < 8U) ? dev_load_smem_ext(s_f2, lane) : ExtField::zero();
        b0 = dev_warp_reduce_ext(b0);
        b1 = dev_warp_reduce_ext(b1);
        b2 = dev_warp_reduce_ext(b2);
        if (lane == 0U) {
            block_out[3U * blockIdx.x + 0U] = b0;
            block_out[3U * blockIdx.x + 1U] = b1;
            block_out[3U * blockIdx.x + 2U] = b2;
        }
    }
}

__global__ __launch_bounds__(256) void jagged_sc_fold_fp_ext_kernel(
    const Fp* __restrict__ d_fp,
    const ExtField* __restrict__ w_ext,
    size_t len,
    size_t pair_count,
    ExtField gamma,
    ExtField* __restrict__ d_out,
    ExtField* __restrict__ w_out) {
    const size_t gid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = gid; i < pair_count; i += stride) {
        const size_t i0 = 2ULL * i;
        const size_t i1 = i0 + 1ULL;
        const Fp d0 = d_fp[i0];
        const Fp d1 = (i1 < len) ? d_fp[i1] : Fp::zero();
        const ExtField w0 = w_ext[i0];
        const ExtField w1 = (i1 < len) ? w_ext[i1] : ExtField::zero();
        d_out[i] = ExtField(d0) + gamma * (d1 - d0);
        w_out[i] = w0 + gamma * (w1 - w0);
    }
}

__global__ __launch_bounds__(256) void jagged_sc_eval_ext_ext_kernel(
    const ExtField* __restrict__ d_ext,
    const ExtField* __restrict__ w_ext,
    size_t len,
    size_t pair_count,
    ExtField* __restrict__ block_out) {
    __shared__ uint64_t s_f0[8 * 3];
    __shared__ uint64_t s_f1[8 * 3];
    __shared__ uint64_t s_f2[8 * 3];

    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31U;
    const unsigned warp = tid >> 5U;
    const size_t gid = static_cast<size_t>(blockIdx.x) * blockDim.x + tid;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;

    ExtField acc0 = ExtField::zero();
    ExtField acc1 = ExtField::zero();
    ExtField acc2 = ExtField::zero();

    for (size_t i = gid; i < pair_count; i += stride) {
        const size_t i0 = 2ULL * i;
        const size_t i1 = i0 + 1ULL;
        const ExtField d0 = d_ext[i0];
        const ExtField d1 = (i1 < len) ? d_ext[i1] : ExtField::zero();
        const ExtField d2 = (d1 + d1) - d0;
        const ExtField w0 = w_ext[i0];
        const ExtField w1 = (i1 < len) ? w_ext[i1] : ExtField::zero();
        const ExtField w2 = (w1 + w1) - w0;
        acc0 += d0 * w0;
        acc1 += d1 * w1;
        acc2 += d2 * w2;
    }

    acc0 = dev_warp_reduce_ext(acc0);
    acc1 = dev_warp_reduce_ext(acc1);
    acc2 = dev_warp_reduce_ext(acc2);
    if (lane == 0U) {
        dev_store_smem_ext(s_f0, warp, acc0);
        dev_store_smem_ext(s_f1, warp, acc1);
        dev_store_smem_ext(s_f2, warp, acc2);
    }
    __syncthreads();

    if (warp == 0U) {
        ExtField b0 = (lane < 8U) ? dev_load_smem_ext(s_f0, lane) : ExtField::zero();
        ExtField b1 = (lane < 8U) ? dev_load_smem_ext(s_f1, lane) : ExtField::zero();
        ExtField b2 = (lane < 8U) ? dev_load_smem_ext(s_f2, lane) : ExtField::zero();
        b0 = dev_warp_reduce_ext(b0);
        b1 = dev_warp_reduce_ext(b1);
        b2 = dev_warp_reduce_ext(b2);
        if (lane == 0U) {
            block_out[3U * blockIdx.x + 0U] = b0;
            block_out[3U * blockIdx.x + 1U] = b1;
            block_out[3U * blockIdx.x + 2U] = b2;
        }
    }
}

__global__ __launch_bounds__(256) void jagged_sc_fold_ext_ext_kernel(
    const ExtField* __restrict__ d_ext,
    const ExtField* __restrict__ w_ext,
    size_t len,
    size_t pair_count,
    ExtField gamma,
    ExtField* __restrict__ d_out,
    ExtField* __restrict__ w_out) {
    const size_t gid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = gid; i < pair_count; i += stride) {
        const size_t i0 = 2ULL * i;
        const size_t i1 = i0 + 1ULL;
        const ExtField d0 = d_ext[i0];
        const ExtField d1 = (i1 < len) ? d_ext[i1] : ExtField::zero();
        d_out[i] = d0 + gamma * (d1 - d0);
    }
    for (size_t i = gid; i < pair_count; i += stride) {
        const size_t i0 = 2ULL * i;
        const size_t i1 = i0 + 1ULL;
        const ExtField w0 = w_ext[i0];
        const ExtField w1 = (i1 < len) ? w_ext[i1] : ExtField::zero();
        w_out[i] = w0 + gamma * (w1 - w0);
    }
}

}  // namespace

void cuda_logup_star_accumulate_pushforward_batch(std::span<const GpuLogUpStarPushInput> inputs,
                                                  std::span<ExtField> m_push_inout) {
    if (inputs.empty()) return;
    const size_t table_size = m_push_inout.size();
    ARCHZKP_CHECK(table_size >= 1ULL && table_size <= (1ULL << 30));

    size_t total_n = 0ULL;
    size_t max_n = 0ULL;
    bool any_idx2 = false;
    for (const auto& inp : inputs) {
        const size_t n = inp.idx1_fp.size();
        if (n == 0ULL) continue;
        const bool has_idx2 = !inp.idx2_fp.empty();
        ARCHZKP_CHECK(!has_idx2 || inp.idx2_fp.size() == n);
        ARCHZKP_CHECK(is_pow2_u64(inp.eq_lo.size()) && is_pow2_u64(inp.eq_hi.size()));
        ARCHZKP_CHECK(inp.eq_lo.size() * inp.eq_hi.size() >= n);
        total_n += n;
        max_n = std::max(max_n, n);
        any_idx2 = any_idx2 || has_idx2;
    }
    if (total_n == 0ULL) return;

    constexpr size_t kChunk = 1ULL << 24;  // 16M elems (128 MiB per index buffer)
    const size_t alloc_chunk = std::min(max_n, kChunk);

    const uint64_t table_bytes = static_cast<uint64_t>(table_size) * sizeof(ExtField);
    const uint64_t free_vram = query_free_vram_local();
    const uint64_t work_reserve = static_cast<uint64_t>(alloc_chunk) * sizeof(Fp) * (any_idx2 ? 2ULL : 1ULL) +
                                  (512ULL << 20);
    const uint64_t avail_for_priv = (free_vram > work_reserve) ? (free_vram - work_reserve) : 0ULL;
    const uint64_t priv_budget = std::min<uint64_t>(4ULL << 30, avail_for_priv / 4ULL);

    uint32_t num_warps = 0U;
    if (table_bytes > 0ULL && priv_budget >= 4ULL * table_bytes) {
        const uint64_t max_warps_vram = std::min<uint64_t>(512ULL, priv_budget / table_bytes);
        const uint64_t desired_blocks = std::max<uint64_t>(1ULL, (total_n + 16383ULL) / 16384ULL);
        const uint64_t desired_warps = std::min<uint64_t>(512ULL, desired_blocks * 4ULL);
        num_warps = static_cast<uint32_t>((std::min(max_warps_vram, desired_warps) / 4ULL) * 4ULL);
    }

    DeviceBuf<uint32_t> d_oob(1, "malloc lu_star d_oob");
    check_cuda(cudaMemset(d_oob.get(), 0, sizeof(uint32_t)), "memset lu_star d_oob");
    DeviceBuf<Fp> d_idx1(alloc_chunk, "malloc lu_star d_idx1");
    DeviceBuf<Fp> d_idx2(any_idx2 ? alloc_chunk : 0ULL, "malloc lu_star d_idx2");
    DeviceBuf<ExtField> d_eq_lo;
    DeviceBuf<ExtField> d_eq_hi;
    std::vector<ExtField> h_eq_scaled;

    if (num_warps >= 4U) {
        const uint32_t num_blocks = num_warps / 4U;  // 128 threads/block = 4 warps/block
        DeviceBuf<ExtField> d_priv(static_cast<size_t>(num_warps) * table_size, "malloc lu_star d_priv");
        h2d_fast(d_priv.get(), m_push_inout.data(), table_size * sizeof(ExtField), "h2d lu_star m_push");
        if (num_warps > 1U) {
            check_cuda(cudaMemset(d_priv.get() + table_size, 0,
                                  static_cast<size_t>(num_warps - 1U) * table_size * sizeof(ExtField)),
                       "memset lu_star d_priv replicas");
        }

        for (const auto& inp : inputs) {
            const size_t n = inp.idx1_fp.size();
            if (n == 0ULL) continue;
            const bool has_idx2 = !inp.idx2_fp.empty();
            const uint32_t log2_n_lo = log2_exact_u64(inp.eq_lo.size());
            const size_t lo_mask = inp.eq_lo.size() - 1ULL;

            d_eq_lo.ensure(inp.eq_lo.size(), "malloc lu_star d_eq_lo");
            d_eq_hi.ensure(inp.eq_hi.size(), "malloc lu_star d_eq_hi");
            if (inp.eq_hi.size() <= inp.eq_lo.size()) {
                h_eq_scaled.resize(inp.eq_hi.size());
                for (size_t j = 0ULL; j < inp.eq_hi.size(); ++j) {
                    h_eq_scaled[j] = inp.eq_hi[j] * inp.beta;
                }
                h2d_fast(d_eq_lo.get(), inp.eq_lo.data(), inp.eq_lo.size() * sizeof(ExtField), "h2d lu_star eq_lo");
                h2d_fast(d_eq_hi.get(), h_eq_scaled.data(), h_eq_scaled.size() * sizeof(ExtField), "h2d lu_star eq_hi");
            } else {
                h_eq_scaled.resize(inp.eq_lo.size());
                for (size_t j = 0ULL; j < inp.eq_lo.size(); ++j) {
                    h_eq_scaled[j] = inp.eq_lo[j] * inp.beta;
                }
                h2d_fast(d_eq_lo.get(), h_eq_scaled.data(), h_eq_scaled.size() * sizeof(ExtField), "h2d lu_star eq_lo");
                h2d_fast(d_eq_hi.get(), inp.eq_hi.data(), inp.eq_hi.size() * sizeof(ExtField), "h2d lu_star eq_hi");
            }

            const Fp* c1 = lookup_cached_gpu_fp(inp.idx1_fp);
            const Fp* c2 = has_idx2 ? lookup_cached_gpu_fp(inp.idx2_fp) : nullptr;
            if (c1 != nullptr && (!has_idx2 || c2 != nullptr)) {
                logup_star_pushforward_warp_priv_kernel<<<num_blocks, 128>>>(
                    c1, inp.scale1, inp.shift, c2, inp.scale2,
                    d_eq_lo.get(), d_eq_hi.get(), lo_mask, log2_n_lo, 0ULL, n,
                    static_cast<uint64_t>(table_size), d_priv.get(), d_oob.get());
                check_cuda(cudaGetLastError(), "logup_star_pushforward_warp_priv_kernel");
            } else {
                for (size_t off = 0ULL; off < n; off += alloc_chunk) {
                    const size_t take = std::min(alloc_chunk, n - off);
                    const Fp* p1 = (c1 != nullptr) ? (c1 + off) : d_idx1.get();
                    if (c1 == nullptr) {
                        h2d_fast(d_idx1.get(), inp.idx1_fp.data() + off, take * sizeof(Fp), "h2d lu_star idx1");
                    }
                    const Fp* p2 = nullptr;
                    if (has_idx2) {
                        p2 = (c2 != nullptr) ? (c2 + off) : d_idx2.get();
                        if (c2 == nullptr) {
                            h2d_fast(d_idx2.get(), inp.idx2_fp.data() + off, take * sizeof(Fp), "h2d lu_star idx2");
                        }
                    }
                    logup_star_pushforward_warp_priv_kernel<<<num_blocks, 128>>>(
                        p1, inp.scale1, inp.shift, p2, inp.scale2,
                        d_eq_lo.get(), d_eq_hi.get(), lo_mask, log2_n_lo, static_cast<uint64_t>(off), take,
                        static_cast<uint64_t>(table_size), d_priv.get(), d_oob.get());
                    check_cuda(cudaGetLastError(), "logup_star_pushforward_warp_priv_kernel");
                }
            }
        }

        const unsigned red_blocks = static_cast<unsigned>(std::min<size_t>((table_size + 255ULL) / 256ULL, 4096ULL));
        reduce_ext_replicas_kernel<<<red_blocks, 256>>>(d_priv.get(), static_cast<uint64_t>(table_size), num_warps);
        check_cuda(cudaGetLastError(), "reduce_ext_replicas_kernel");

        uint32_t h_oob = 0U;
        check_cuda(cudaMemcpy(&h_oob, d_oob.get(), sizeof(uint32_t), cudaMemcpyDeviceToHost), "memcpy lu_star D2H oob");
        if (h_oob != 0U) {
            throw std::invalid_argument("cuda_logup_star_accumulate_pushforward_batch: lookup index out of table range");
        }
        check_cuda(cudaMemcpy(m_push_inout.data(), d_priv.get(),
                              table_size * sizeof(ExtField), cudaMemcpyDeviceToHost),
                   "memcpy lu_star D2H m_push");
        return;
    }

    // Low-VRAM fallback: single-table atomic accumulation
    DeviceBuf<ExtField> d_mpush(table_size, "malloc lu_star d_mpush");
    h2d_fast(d_mpush.get(), m_push_inout.data(), table_size * sizeof(ExtField), "h2d lu_star m_push");
    for (const auto& inp : inputs) {
        const size_t n = inp.idx1_fp.size();
        if (n == 0ULL) continue;
        const bool has_idx2 = !inp.idx2_fp.empty();
        const uint32_t log2_n_lo = log2_exact_u64(inp.eq_lo.size());
        const size_t lo_mask = inp.eq_lo.size() - 1ULL;

        d_eq_lo.ensure(inp.eq_lo.size(), "malloc lu_star d_eq_lo");
        d_eq_hi.ensure(inp.eq_hi.size(), "malloc lu_star d_eq_hi");
        h2d_fast(d_eq_lo.get(), inp.eq_lo.data(), inp.eq_lo.size() * sizeof(ExtField), "h2d lu_star eq_lo");
        h2d_fast(d_eq_hi.get(), inp.eq_hi.data(), inp.eq_hi.size() * sizeof(ExtField), "h2d lu_star eq_hi");

        for (size_t off = 0ULL; off < n; off += alloc_chunk) {
            const size_t take = std::min(alloc_chunk, n - off);
            h2d_fast(d_idx1.get(), inp.idx1_fp.data() + off, take * sizeof(Fp), "h2d lu_star idx1");
            if (has_idx2) {
                h2d_fast(d_idx2.get(), inp.idx2_fp.data() + off, take * sizeof(Fp), "h2d lu_star idx2");
            }
            const unsigned blocks = static_cast<unsigned>(std::min<size_t>((take + 255ULL) / 256ULL, 4096ULL));
            logup_star_pushforward_kernel<<<blocks, 256>>>(
                d_idx1.get(), inp.scale1, inp.shift, has_idx2 ? d_idx2.get() : nullptr, inp.scale2,
                d_eq_lo.get(), d_eq_hi.get(), lo_mask, log2_n_lo, static_cast<uint64_t>(off), take,
                inp.beta, static_cast<uint64_t>(table_size), d_mpush.get(), d_oob.get());
            check_cuda(cudaGetLastError(), "logup_star_pushforward_kernel");
        }
    }

    uint32_t h_oob = 0U;
    check_cuda(cudaMemcpy(&h_oob, d_oob.get(), sizeof(uint32_t), cudaMemcpyDeviceToHost), "memcpy lu_star D2H oob");
    if (h_oob != 0U) {
        throw std::invalid_argument("cuda_logup_star_accumulate_pushforward_batch: lookup index out of table range");
    }
    check_cuda(cudaMemcpy(m_push_inout.data(), d_mpush.get(),
                          table_size * sizeof(ExtField), cudaMemcpyDeviceToHost),
               "memcpy lu_star D2H m_push");
}

void cuda_logup_star_accumulate_pushforward(std::span<const Fp> idx1_fp,
                                            Fp scale1,
                                            Fp shift,
                                            std::span<const Fp> idx2_fp,
                                            Fp scale2,
                                            std::span<const ExtField> eq_lo,
                                            std::span<const ExtField> eq_hi,
                                            ExtField beta,
                                            std::span<ExtField> m_push_inout) {
    GpuLogUpStarPushInput one;
    one.idx1_fp = idx1_fp;
    one.scale1 = scale1;
    one.shift = shift;
    one.idx2_fp = idx2_fp;
    one.scale2 = scale2;
    one.eq_lo = eq_lo;
    one.eq_hi = eq_hi;
    one.beta = beta;
    cuda_logup_star_accumulate_pushforward_batch(std::span<const GpuLogUpStarPushInput>(&one, 1ULL), m_push_inout);
}

void cuda_jagged_sc_round0_eval_chunk(std::span<const Fp> d_fp,
                                      std::span<const ExtField> w_ext,
                                      std::array<ExtField, 3>& evals_out) {
    const size_t len = d_fp.size();
    ARCHZKP_CHECK(len >= 1ULL && w_ext.size() == len);
    const size_t pairs = (len + 1ULL) >> 1;
    constexpr unsigned kMaxBlocks = 1024U;
    const unsigned blocks = static_cast<unsigned>(std::min<size_t>(kMaxBlocks, (pairs + 255ULL) / 256ULL));

    DeviceBuf<Fp> d_d(len, "malloc jag_r0 d_fp");
    DeviceBuf<ExtField> d_w(len, "malloc jag_r0 w_ext");
    DeviceBuf<ExtField> d_bout(3ULL * blocks, "malloc jag_r0 bout");
    h2d_fast(d_d.get(), d_fp.data(), len * sizeof(Fp), "h2d jag_r0 d_fp");
    h2d_fast(d_w.get(), w_ext.data(), len * sizeof(ExtField), "h2d jag_r0 w_ext");

    jagged_sc_eval_fp_ext_kernel<<<blocks, 256>>>(d_d.get(), d_w.get(), len, pairs, d_bout.get());
    check_cuda(cudaGetLastError(), "jagged_sc_eval_fp_ext_kernel");

    std::vector<ExtField> h_bout(3ULL * blocks);
    check_cuda(cudaMemcpy(h_bout.data(), d_bout.get(), 3ULL * blocks * sizeof(ExtField), cudaMemcpyDeviceToHost),
               "memcpy jag_r0 h_bout");
    evals_out = {ExtField::zero(), ExtField::zero(), ExtField::zero()};
    for (unsigned b = 0U; b < blocks; ++b) {
        evals_out[0] += h_bout[3U * b + 0U];
        evals_out[1] += h_bout[3U * b + 1U];
        evals_out[2] += h_bout[3U * b + 2U];
    }
}

void cuda_jagged_sc_fold0_chunk(std::span<const Fp> d_fp,
                                std::span<const ExtField> w_ext,
                                ExtField gamma0,
                                std::span<ExtField> d_out,
                                std::span<ExtField> w_out) {
    const size_t len = d_fp.size();
    const size_t pairs = (len + 1ULL) >> 1;
    ARCHZKP_CHECK(len >= 1ULL && w_ext.size() == len && d_out.size() == pairs && w_out.size() == pairs);

    DeviceBuf<Fp> d_d(len, "malloc jag_f0 d_fp");
    DeviceBuf<ExtField> d_w(len, "malloc jag_f0 w_ext");
    DeviceBuf<ExtField> d_do(pairs, "malloc jag_f0 d_out");
    DeviceBuf<ExtField> d_wo(pairs, "malloc jag_f0 w_out");
    h2d_fast(d_d.get(), d_fp.data(), len * sizeof(Fp), "h2d jag_f0 d_fp");
    h2d_fast(d_w.get(), w_ext.data(), len * sizeof(ExtField), "h2d jag_f0 w_ext");

    const unsigned blocks = static_cast<unsigned>(std::min<size_t>((pairs + 255ULL) / 256ULL, 65535ULL));
    jagged_sc_fold_fp_ext_kernel<<<blocks, 256>>>(d_d.get(), d_w.get(), len, pairs, gamma0, d_do.get(), d_wo.get());
    check_cuda(cudaGetLastError(), "jagged_sc_fold_fp_ext_kernel");

    check_cuda(cudaMemcpy(d_out.data(), d_do.get(), pairs * sizeof(ExtField), cudaMemcpyDeviceToHost),
               "memcpy jag_f0 d_out");
    check_cuda(cudaMemcpy(w_out.data(), d_wo.get(), pairs * sizeof(ExtField), cudaMemcpyDeviceToHost),
               "memcpy jag_f0 w_out");
}

struct CudaJaggedSumCheckSession::Impl {
    size_t cur_len = 0;
    DeviceBuf<ExtField> d_cur_d, d_cur_w;
    DeviceBuf<ExtField> d_nxt_d, d_nxt_w;
    DeviceBuf<ExtField> d_bout;
    std::vector<ExtField> h_bout;
    static constexpr unsigned kMaxBlocks = 1024U;
};

uint64_t CudaJaggedSumCheckSession::estimate_vram_bytes(size_t active_len) noexcept {
    const uint64_t cur_bytes = 2ULL * static_cast<uint64_t>(active_len) * sizeof(ExtField);
    const uint64_t nxt_bytes = 2ULL * static_cast<uint64_t>((active_len + 1ULL) >> 1) * sizeof(ExtField);
    return cur_bytes + nxt_bytes + (512ULL << 20);
}

CudaJaggedSumCheckSession::CudaJaggedSumCheckSession(std::span<const ExtField> d_init,
                                                     std::span<const ExtField> w_init)
    : impl_(new Impl()) {
    const size_t n = d_init.size();
    ARCHZKP_CHECK(n >= 1ULL && w_init.size() == n);
    impl_->cur_len = n;
    impl_->d_cur_d.alloc(n, "malloc jag_sess d_cur_d");
    impl_->d_cur_w.alloc(n, "malloc jag_sess d_cur_w");
    h2d_fast(impl_->d_cur_d.get(), d_init.data(), n * sizeof(ExtField), "h2d jag_sess d_init");
    h2d_fast(impl_->d_cur_w.get(), w_init.data(), n * sizeof(ExtField), "h2d jag_sess w_init");
    const size_t pairs = (n + 1ULL) >> 1;
    impl_->d_nxt_d.alloc(pairs, "malloc jag_sess d_nxt_d");
    impl_->d_nxt_w.alloc(pairs, "malloc jag_sess d_nxt_w");
    impl_->d_bout.alloc(3ULL * Impl::kMaxBlocks, "malloc jag_sess bout");
    impl_->h_bout.resize(3ULL * Impl::kMaxBlocks);
}

CudaJaggedSumCheckSession::~CudaJaggedSumCheckSession() {
    delete impl_;
}

void CudaJaggedSumCheckSession::eval_round(std::array<ExtField, 3>& evals_out) {
    const size_t pairs = (impl_->cur_len + 1ULL) >> 1;
    const unsigned blocks = static_cast<unsigned>(std::min<size_t>(Impl::kMaxBlocks, (pairs + 255ULL) / 256ULL));
    jagged_sc_eval_ext_ext_kernel<<<blocks, 256>>>(
        impl_->d_cur_d.get(), impl_->d_cur_w.get(), impl_->cur_len, pairs, impl_->d_bout.get());
    check_cuda(cudaGetLastError(), "jagged_sc_eval_ext_ext_kernel");
    check_cuda(cudaMemcpy(impl_->h_bout.data(), impl_->d_bout.get(),
                          3ULL * blocks * sizeof(ExtField), cudaMemcpyDeviceToHost),
               "memcpy jag_sess bout");
    evals_out = {ExtField::zero(), ExtField::zero(), ExtField::zero()};
    for (unsigned b = 0U; b < blocks; ++b) {
        evals_out[0] += impl_->h_bout[3U * b + 0U];
        evals_out[1] += impl_->h_bout[3U * b + 1U];
        evals_out[2] += impl_->h_bout[3U * b + 2U];
    }
}

void CudaJaggedSumCheckSession::fold_round(ExtField gamma_r) {
    const size_t pairs = (impl_->cur_len + 1ULL) >> 1;
    const unsigned blocks = static_cast<unsigned>(std::min<size_t>((pairs + 255ULL) / 256ULL, 65535ULL));
    jagged_sc_fold_ext_ext_kernel<<<blocks, 256>>>(
        impl_->d_cur_d.get(), impl_->d_cur_w.get(), impl_->cur_len, pairs, gamma_r,
        impl_->d_nxt_d.get(), impl_->d_nxt_w.get());
    check_cuda(cudaGetLastError(), "jagged_sc_fold_ext_ext_kernel");
    std::swap(impl_->d_cur_d, impl_->d_nxt_d);
    std::swap(impl_->d_cur_w, impl_->d_nxt_w);
    impl_->cur_len = pairs;
}

std::pair<ExtField, ExtField> CudaJaggedSumCheckSession::fetch_endpoints() {
    ARCHZKP_CHECK(impl_->cur_len == 1ULL);
    ExtField d_end = ExtField::zero();
    ExtField w_end = ExtField::zero();
    check_cuda(cudaMemcpy(&d_end, impl_->d_cur_d.get(), sizeof(ExtField), cudaMemcpyDeviceToHost),
               "memcpy jag_sess d_end");
    check_cuda(cudaMemcpy(&w_end, impl_->d_cur_w.get(), sizeof(ExtField), cudaMemcpyDeviceToHost),
               "memcpy jag_sess w_end");
    return {d_end, w_end};
}

// ============================================================================
// 100% GPU-Resident Factored-Kronecker Jagged Reduction Sum-Check Session
// ============================================================================

struct CudaJaggedReductionSession::Impl {
    static constexpr size_t kChunkElems = 1ULL << 25;     // 32M elems (divisible by 4!)
    static constexpr unsigned kMaxBlocks = 1024U;
    static constexpr size_t kCpuTailThresh = 2048ULL;

    std::span<const Fp> host_d_fp{};
    const Fp* dense_fp_ptr = nullptr;
    bool dense_fp_cached = false;
    size_t n_pack = 0ULL;
    uint32_t ell = 0U;
    int mode = 0;  // 0=single-chunk, 1=resident D_fp+chunked W, 2=streamed D+W->n_half, 3=2-round streamed->n_quarter
    uint32_t resident_start_r = 1U;
    size_t cur_len = 0ULL;
    bool cpu_tail_active = false;
    ExtField saved_g0 = ExtField::zero();

    std::vector<GpuJaggedTerm1D> terms_1d;
    std::vector<GpuJaggedTerm2D> terms_2d;
    std::vector<ExtField> h_cur_d;
    std::vector<ExtField> h_cur_w;
    std::vector<ExtField> h_nxt_d;
    std::vector<ExtField> h_nxt_w;

    DeviceBuf<ExtField> d_eq_slab;
    DeviceBuf<Fp> d_dense_fp;
    DeviceBuf<Fp> d_chunk_d;
    DeviceBuf<ExtField> d_chunk_w;
    DeviceBuf<ExtField> d_tmp_d1;
    DeviceBuf<ExtField> d_tmp_w1;
    DeviceBuf<ExtField> d_cur_d;
    DeviceBuf<ExtField> d_cur_w;
    DeviceBuf<ExtField> d_nxt_d;
    DeviceBuf<ExtField> d_nxt_w;
    DeviceBuf<ExtField> d_bout;
    DeviceBuf<ExtField> d_acc3;

    cudaStream_t compute_stream = nullptr;
    cudaStream_t copy_stream = nullptr;

    ~Impl() {
        if (compute_stream != nullptr) {
            (void)cudaStreamSynchronize(compute_stream);
            (void)cudaStreamDestroy(compute_stream);
            compute_stream = nullptr;
        }
        if (copy_stream != nullptr) {
            (void)cudaStreamSynchronize(copy_stream);
            (void)cudaStreamDestroy(copy_stream);
            copy_stream = nullptr;
        }
    }

    static int select_mode(size_t n_pack_in, uint32_t ell_in, size_t eq_slab_elems, uint64_t free_vram,
                           bool d_cached = false) noexcept {
        if (n_pack_in == 0ULL || ell_in == 0U) return -1;
        const uint64_t n = static_cast<uint64_t>(n_pack_in);
        const uint64_t n_half = (n + 1ULL) >> 1;
        const uint64_t n_quarter = (n_half + 1ULL) >> 1;
        const uint64_t n_eighth = (n_quarter + 1ULL) >> 1;
        const uint64_t eq_b = static_cast<uint64_t>(eq_slab_elems) * sizeof(ExtField);
        const uint64_t d_own_b = d_cached ? 0ULL : (8ULL * n);
        const uint64_t misc_b = 128ULL << 20;

        if (n <= kChunkElems) {
            const uint64_t peak0_a = d_own_b + 24ULL * n + eq_b + 48ULL * n_half;
            const uint64_t peak0_b = (ell_in > 1U) ? (48ULL * n_half + 48ULL * n_quarter) : 0ULL;
            if (free_vram >= std::max(peak0_a, peak0_b) + (512ULL << 20)) {
                return 0;
            }
        }
        const uint64_t kHeadroom = 2ULL << 30;
        {
            const uint64_t peak1_a = d_own_b + 24ULL * kChunkElems + eq_b + 48ULL * n_half;
            const uint64_t peak1_b = (ell_in > 1U) ? (48ULL * n_half + 48ULL * n_quarter) : 0ULL;
            if (free_vram >= std::max(peak1_a, peak1_b) + kHeadroom + misc_b) {
                return 1;
            }
        }
        {
            const uint64_t peak2_a = 32ULL * kChunkElems + eq_b + 48ULL * n_half;
            const uint64_t peak2_b = (ell_in > 1U) ? (48ULL * n_half + 48ULL * n_quarter) : 0ULL;
            if (free_vram >= std::max(peak2_a, peak2_b) + kHeadroom + misc_b) {
                return 2;
            }
        }
        if (ell_in >= 2U) {
            const uint64_t peak3_a = 56ULL * kChunkElems + eq_b;
            const uint64_t peak3_b = 32ULL * kChunkElems + eq_b + 48ULL * n_quarter;
            const uint64_t peak3_c = (ell_in > 2U) ? (48ULL * n_quarter + 48ULL * n_eighth) : 0ULL;
            if (free_vram >= std::max(peak3_a, std::max(peak3_b, peak3_c)) + kHeadroom + misc_b) {
                return 3;
            }
        }
        return -1;
    }

    void scatter_w_chunk(uint64_t chunk_start, size_t chunk_len, ExtField* d_w_out, cudaStream_t stream) {
        check_cuda(cudaMemsetAsync(d_w_out, 0, chunk_len * sizeof(ExtField), stream), "memset jag chunk_w");
        const uint64_t chunk_end = chunk_start + static_cast<uint64_t>(chunk_len);
        for (const auto& t : terms_1d) {
            if (t.len == 0ULL) continue;
            const uint64_t t_end = t.start_offset + t.len;
            if (t_end <= chunk_start || t.start_offset >= chunk_end) continue;
            const uint64_t u_lo = (chunk_start > t.start_offset) ? (chunk_start - t.start_offset) : 0ULL;
            const uint64_t u_hi = std::min<uint64_t>(t.len, chunk_end - t.start_offset);
            if (u_hi <= u_lo) continue;
            const uint64_t count = u_hi - u_lo;
            const uint64_t dst_base = (t.start_offset + u_lo) - chunk_start;
            const unsigned blocks = static_cast<unsigned>(std::min<uint64_t>((count + 255ULL) / 256ULL, 4096ULL));
            jagged_scatter_1d_kernel<<<blocks, 256, 0, stream>>>(
                d_eq_slab.get() + t.eq_lo_off, d_eq_slab.get() + t.eq_hi_off,
                t.lo_mask, t.m_lo, u_lo, dst_base, count, d_w_out);
        }
        for (const auto& t : terms_2d) {
            if (t.num_rows_2d == 0ULL || t.row_len_2d == 0ULL) continue;
            const uint64_t total_2d = t.num_rows_2d * t.row_len_2d;
            const uint64_t t_end = t.start_offset + total_2d;
            if (t_end <= chunk_start || t.start_offset >= chunk_end) continue;
            const uint64_t row_lo = (chunk_start > t.start_offset)
                                        ? ((chunk_start - t.start_offset) / t.row_len_2d)
                                        : 0ULL;
            const uint64_t row_hi = std::min<uint64_t>(
                t.num_rows_2d, (chunk_end - t.start_offset + t.row_len_2d - 1ULL) / t.row_len_2d);
            if (row_lo >= row_hi) continue;
            const uint64_t nrows = row_hi - row_lo;
            const uint64_t max_row_cnt = std::min<uint64_t>(t.row_len_2d, static_cast<uint64_t>(chunk_len));
            const unsigned gx = static_cast<unsigned>(
                std::max<uint64_t>(1ULL, std::min<uint64_t>((max_row_cnt + 255ULL) / 256ULL, 2048ULL)));
            const unsigned gy = static_cast<unsigned>(std::min<uint64_t>(nrows, 32768ULL));
            jagged_scatter_2d_kernel<<<dim3(gx, gy, 1U), 256, 0, stream>>>(
                d_eq_slab.get() + t.eq_rows_off, d_eq_slab.get() + t.eq_clo_off, d_eq_slab.get() + t.eq_chi_off,
                t.clo_mask, t.m_lo, t.start_offset, t.row_len_2d, row_lo, row_hi, chunk_start, chunk_end, d_w_out);
        }
        check_cuda(cudaGetLastError(), "jagged_scatter_kernel");
    }

    void maybe_enter_cpu_tail() {
        if (cpu_tail_active || cur_len > kCpuTailThresh) return;
        h_cur_d.resize(cur_len);
        h_cur_w.resize(cur_len);
        check_cuda(cudaMemcpyAsync(h_cur_d.data(), d_cur_d.get(), cur_len * sizeof(ExtField),
                                   cudaMemcpyDeviceToHost, compute_stream),
                   "d2h jag cpu_tail d");
        check_cuda(cudaMemcpyAsync(h_cur_w.data(), d_cur_w.get(), cur_len * sizeof(ExtField),
                                   cudaMemcpyDeviceToHost, compute_stream),
                   "d2h jag cpu_tail w");
        check_cuda(cudaStreamSynchronize(compute_stream), "sync jag cpu_tail");
        d_cur_d.reset();
        d_cur_w.reset();
        d_nxt_d.reset();
        d_nxt_w.reset();
        cpu_tail_active = true;
    }

    void fetch_acc3(std::array<ExtField, 3>& evals_out) {
        check_cuda(cudaMemcpyAsync(evals_out.data(), d_acc3.get(), 3ULL * sizeof(ExtField),
                                   cudaMemcpyDeviceToHost, compute_stream),
                   "d2h jag acc3");
        check_cuda(cudaStreamSynchronize(compute_stream), "sync jag acc3");
    }
};

bool CudaJaggedReductionSession::can_fit_vram(size_t n_pack, uint32_t ell, size_t eq_slab_elems) noexcept {
    return Impl::select_mode(n_pack, ell, eq_slab_elems, query_free_vram_local()) >= 0;
}

CudaJaggedReductionSession::CudaJaggedReductionSession(std::span<const Fp> d_dense_fp,
                                                       uint32_t ell,
                                                       const GpuJaggedWeightPlan& plan)
    : impl_(new Impl()) {
    ARCHZKP_CHECK(!d_dense_fp.empty() && ell >= 1U);
    impl_->host_d_fp = d_dense_fp;
    impl_->n_pack = d_dense_fp.size();
    impl_->ell = ell;
    impl_->terms_1d = plan.terms_1d;
    impl_->terms_2d = plan.terms_2d;

    const Fp* cached_d = lookup_cached_gpu_fp(d_dense_fp);
    const int chosen = Impl::select_mode(impl_->n_pack, ell, plan.eq_slab.size(), query_free_vram_local(),
                                         cached_d != nullptr);
    ARCHZKP_CHECK(chosen >= 0);
    impl_->mode = chosen;
    impl_->resident_start_r = (chosen == 3) ? 2U : 1U;
    impl_->dense_fp_cached = (cached_d != nullptr);
    impl_->dense_fp_ptr = cached_d;

    check_cuda(cudaStreamCreateWithFlags(&impl_->compute_stream, cudaStreamNonBlocking), "create jag compute_stream");
    check_cuda(cudaStreamCreateWithFlags(&impl_->copy_stream, cudaStreamNonBlocking), "create jag copy_stream");

    impl_->d_bout.alloc(3ULL * Impl::kMaxBlocks, "malloc jag_red d_bout");
    impl_->d_acc3.alloc(3ULL, "malloc jag_red d_acc3");
    if (!plan.eq_slab.empty()) {
        impl_->d_eq_slab.alloc(plan.eq_slab.size(), "malloc jag_red d_eq_slab");
        h2d_fast_on_stream(impl_->d_eq_slab.get(), plan.eq_slab.data(),
                           plan.eq_slab.size() * sizeof(ExtField), impl_->compute_stream, "h2d jag_red eq_slab");
    }

    if (chosen == 0) {
        impl_->d_chunk_w.alloc(impl_->n_pack, "malloc jag_red d_chunk_w");
        impl_->scatter_w_chunk(0ULL, impl_->n_pack, impl_->d_chunk_w.get(), impl_->compute_stream);
        if (!impl_->dense_fp_cached) {
            impl_->d_dense_fp.alloc(impl_->n_pack, "malloc jag_red d_dense_fp");
            impl_->dense_fp_ptr = impl_->d_dense_fp.get();
            h2d_fast_on_stream(impl_->d_dense_fp.get(), d_dense_fp.data(),
                               impl_->n_pack * sizeof(Fp), impl_->copy_stream, "h2d jag_red d_dense_fp");
        }
    } else if (chosen == 1) {
        if (!impl_->dense_fp_cached) {
            impl_->d_dense_fp.alloc(impl_->n_pack, "malloc jag_red d_dense_fp");
            impl_->dense_fp_ptr = impl_->d_dense_fp.get();
        }
        impl_->d_chunk_w.alloc(Impl::kChunkElems, "malloc jag_red d_chunk_w");
    } else {
        const size_t csz = std::min(impl_->n_pack, Impl::kChunkElems);
        impl_->d_chunk_d.alloc(csz, "malloc jag_red d_chunk_d");
        impl_->d_chunk_w.alloc(csz, "malloc jag_red d_chunk_w");
    }
}

CudaJaggedReductionSession::~CudaJaggedReductionSession() {
    delete impl_;
}

void CudaJaggedReductionSession::eval_round(uint32_t r, std::array<ExtField, 3>& evals_out) {
    ARCHZKP_CHECK(r < impl_->ell);
    if (impl_->cpu_tail_active) {
        const size_t len = impl_->h_cur_d.size();
        const size_t pairs = (len + 1ULL) >> 1;
        ExtField f0 = ExtField::zero();
        ExtField f1 = ExtField::zero();
        ExtField f2 = ExtField::zero();
        for (size_t i = 0ULL; i < pairs; ++i) {
            const size_t i0 = 2ULL * i;
            const size_t i1 = i0 + 1ULL;
            const ExtField d0 = impl_->h_cur_d[i0];
            const ExtField d1 = (i1 < len) ? impl_->h_cur_d[i1] : ExtField::zero();
            const ExtField d2 = (d1 + d1) - d0;
            const ExtField w0 = impl_->h_cur_w[i0];
            const ExtField w1 = (i1 < len) ? impl_->h_cur_w[i1] : ExtField::zero();
            const ExtField w2 = (w1 + w1) - w0;
            f0 += d0 * w0;
            f1 += d1 * w1;
            f2 += d2 * w2;
        }
        evals_out = {f0, f1, f2};
        return;
    }

    check_cuda(cudaMemsetAsync(impl_->d_acc3.get(), 0, 3ULL * sizeof(ExtField), impl_->compute_stream),
               "memset jag_red acc3");

    if (r == 0U) {
        if (impl_->mode == 0) {
            const size_t pairs = (impl_->n_pack + 1ULL) >> 1;
            const unsigned blocks = static_cast<unsigned>(
                std::min<size_t>(Impl::kMaxBlocks, (pairs + 255ULL) / 256ULL));
            jagged_sc_eval_fp_ext_kernel<<<blocks, 256, 0, impl_->compute_stream>>>(
                impl_->dense_fp_ptr, impl_->d_chunk_w.get(), impl_->n_pack, pairs, impl_->d_bout.get());
            jagged_sc_accum_block_sums_kernel<<<1, 256, 0, impl_->compute_stream>>>(
                impl_->d_bout.get(), blocks, impl_->d_acc3.get());
            check_cuda(cudaGetLastError(), "jag_red mode0 eval0");
        } else if (impl_->mode == 1) {
            for (size_t off = 0ULL; off < impl_->n_pack; off += Impl::kChunkElems) {
                const size_t take = std::min(Impl::kChunkElems, impl_->n_pack - off);
                const size_t pairs = (take + 1ULL) >> 1;
                const unsigned blocks = static_cast<unsigned>(
                    std::min<size_t>(Impl::kMaxBlocks, (pairs + 255ULL) / 256ULL));
                impl_->scatter_w_chunk(static_cast<uint64_t>(off), take, impl_->d_chunk_w.get(), impl_->compute_stream);
                if (!impl_->dense_fp_cached) {
                    h2d_fast_on_stream(impl_->d_dense_fp.get() + off, impl_->host_d_fp.data() + off,
                                       take * sizeof(Fp), impl_->copy_stream, "h2d jag_red chunk_d");
                }
                jagged_sc_eval_fp_ext_kernel<<<blocks, 256, 0, impl_->compute_stream>>>(
                    impl_->dense_fp_ptr + off, impl_->d_chunk_w.get(), take, pairs, impl_->d_bout.get());
                jagged_sc_accum_block_sums_kernel<<<1, 256, 0, impl_->compute_stream>>>(
                    impl_->d_bout.get(), blocks, impl_->d_acc3.get());
                check_cuda(cudaGetLastError(), "jag_red mode1 eval0");
            }
        } else {
            // Modes 2 & 3: stream d_chunk_d + scatter d_chunk_w on compute_stream
            for (size_t off = 0ULL; off < impl_->n_pack; off += Impl::kChunkElems) {
                const size_t take = std::min(Impl::kChunkElems, impl_->n_pack - off);
                const size_t pairs = (take + 1ULL) >> 1;
                const unsigned blocks = static_cast<unsigned>(
                    std::min<size_t>(Impl::kMaxBlocks, (pairs + 255ULL) / 256ULL));
                h2d_fast_on_stream(impl_->d_chunk_d.get(), impl_->host_d_fp.data() + off,
                                   take * sizeof(Fp), impl_->compute_stream, "h2d jag_red mode23 d");
                impl_->scatter_w_chunk(static_cast<uint64_t>(off), take, impl_->d_chunk_w.get(), impl_->compute_stream);
                jagged_sc_eval_fp_ext_kernel<<<blocks, 256, 0, impl_->compute_stream>>>(
                    impl_->d_chunk_d.get(), impl_->d_chunk_w.get(), take, pairs, impl_->d_bout.get());
                jagged_sc_accum_block_sums_kernel<<<1, 256, 0, impl_->compute_stream>>>(
                    impl_->d_bout.get(), blocks, impl_->d_acc3.get());
                check_cuda(cudaGetLastError(), "jag_red mode23 eval0");
            }
        }
        impl_->fetch_acc3(evals_out);
        return;
    }

    if (r == 1U && impl_->mode == 3) {
        const size_t tmp_cap = (std::min(impl_->n_pack, Impl::kChunkElems) + 1ULL) >> 1;
        impl_->d_tmp_d1.ensure(tmp_cap, "malloc jag_red d_tmp_d1");
        impl_->d_tmp_w1.ensure(tmp_cap, "malloc jag_red d_tmp_w1");
        for (size_t off = 0ULL; off < impl_->n_pack; off += Impl::kChunkElems) {
            const size_t take = std::min(Impl::kChunkElems, impl_->n_pack - off);
            const size_t pairs_r0 = (take + 1ULL) >> 1;
            const size_t pairs_r1 = (pairs_r0 + 1ULL) >> 1;
            const unsigned blocks_f0 = static_cast<unsigned>(std::min<size_t>((pairs_r0 + 255ULL) / 256ULL, 65535ULL));
            const unsigned blocks_e1 = static_cast<unsigned>(
                std::min<size_t>(Impl::kMaxBlocks, (pairs_r1 + 255ULL) / 256ULL));
            h2d_fast_on_stream(impl_->d_chunk_d.get(), impl_->host_d_fp.data() + off,
                               take * sizeof(Fp), impl_->compute_stream, "h2d jag_red mode3 r1 d");
            impl_->scatter_w_chunk(static_cast<uint64_t>(off), take, impl_->d_chunk_w.get(), impl_->compute_stream);
            jagged_sc_fold_fp_ext_kernel<<<blocks_f0, 256, 0, impl_->compute_stream>>>(
                impl_->d_chunk_d.get(), impl_->d_chunk_w.get(), take, pairs_r0, impl_->saved_g0,
                impl_->d_tmp_d1.get(), impl_->d_tmp_w1.get());
            jagged_sc_eval_ext_ext_kernel<<<blocks_e1, 256, 0, impl_->compute_stream>>>(
                impl_->d_tmp_d1.get(), impl_->d_tmp_w1.get(), pairs_r0, pairs_r1, impl_->d_bout.get());
            jagged_sc_accum_block_sums_kernel<<<1, 256, 0, impl_->compute_stream>>>(
                impl_->d_bout.get(), blocks_e1, impl_->d_acc3.get());
            check_cuda(cudaGetLastError(), "jag_red mode3 eval1");
        }
        impl_->fetch_acc3(evals_out);
        return;
    }

    // Resident HBM3 round r >= resident_start_r
    const size_t pairs = (impl_->cur_len + 1ULL) >> 1;
    const unsigned blocks = static_cast<unsigned>(
        std::min<size_t>(Impl::kMaxBlocks, (pairs + 255ULL) / 256ULL));
    jagged_sc_eval_ext_ext_kernel<<<blocks, 256, 0, impl_->compute_stream>>>(
        impl_->d_cur_d.get(), impl_->d_cur_w.get(), impl_->cur_len, pairs, impl_->d_bout.get());
    jagged_sc_accum_block_sums_kernel<<<1, 256, 0, impl_->compute_stream>>>(
        impl_->d_bout.get(), blocks, impl_->d_acc3.get());
    check_cuda(cudaGetLastError(), "jag_red resident eval");
    impl_->fetch_acc3(evals_out);
}

void CudaJaggedReductionSession::fold_round(uint32_t r, ExtField gamma_r) {
    ARCHZKP_CHECK(r < impl_->ell);
    if (impl_->cpu_tail_active) {
        const size_t len = impl_->h_cur_d.size();
        const size_t pairs = (len + 1ULL) >> 1;
        impl_->h_nxt_d.resize(pairs);
        impl_->h_nxt_w.resize(pairs);
        for (size_t i = 0ULL; i < pairs; ++i) {
            const size_t i0 = 2ULL * i;
            const size_t i1 = i0 + 1ULL;
            const ExtField d0 = impl_->h_cur_d[i0];
            const ExtField d1 = (i1 < len) ? impl_->h_cur_d[i1] : ExtField::zero();
            const ExtField w0 = impl_->h_cur_w[i0];
            const ExtField w1 = (i1 < len) ? impl_->h_cur_w[i1] : ExtField::zero();
            impl_->h_nxt_d[i] = d0 + gamma_r * (d1 - d0);
            impl_->h_nxt_w[i] = w0 + gamma_r * (w1 - w0);
        }
        impl_->h_cur_d.swap(impl_->h_nxt_d);
        impl_->h_cur_w.swap(impl_->h_nxt_w);
        impl_->cur_len = pairs;
        return;
    }

    if (r == 0U) {
        if (impl_->mode == 3) {
            impl_->saved_g0 = gamma_r;
            return;
        }
        const size_t n_half = (impl_->n_pack + 1ULL) >> 1;
        impl_->d_cur_d.alloc(n_half, "malloc jag_red d_cur_d");
        impl_->d_cur_w.alloc(n_half, "malloc jag_red d_cur_w");

        if (impl_->mode == 0) {
            const unsigned blocks = static_cast<unsigned>(std::min<size_t>((n_half + 255ULL) / 256ULL, 65535ULL));
            jagged_sc_fold_fp_ext_kernel<<<blocks, 256, 0, impl_->compute_stream>>>(
                impl_->dense_fp_ptr, impl_->d_chunk_w.get(), impl_->n_pack, n_half, gamma_r,
                impl_->d_cur_d.get(), impl_->d_cur_w.get());
            check_cuda(cudaGetLastError(), "jag_red mode0 fold0");
        } else if (impl_->mode == 1) {
            for (size_t off = 0ULL; off < impl_->n_pack; off += Impl::kChunkElems) {
                const size_t take = std::min(Impl::kChunkElems, impl_->n_pack - off);
                const size_t pair_off = off >> 1;
                const size_t pairs = (take + 1ULL) >> 1;
                const unsigned blocks = static_cast<unsigned>(std::min<size_t>((pairs + 255ULL) / 256ULL, 65535ULL));
                impl_->scatter_w_chunk(static_cast<uint64_t>(off), take, impl_->d_chunk_w.get(), impl_->compute_stream);
                jagged_sc_fold_fp_ext_kernel<<<blocks, 256, 0, impl_->compute_stream>>>(
                    impl_->dense_fp_ptr + off, impl_->d_chunk_w.get(), take, pairs, gamma_r,
                    impl_->d_cur_d.get() + pair_off, impl_->d_cur_w.get() + pair_off);
                check_cuda(cudaGetLastError(), "jag_red mode1 fold0");
            }
        } else {
            // Mode 2: stream d_chunk_d + scatter d_chunk_w -> fold into d_cur_d/w
            for (size_t off = 0ULL; off < impl_->n_pack; off += Impl::kChunkElems) {
                const size_t take = std::min(Impl::kChunkElems, impl_->n_pack - off);
                const size_t pair_off = off >> 1;
                const size_t pairs = (take + 1ULL) >> 1;
                const unsigned blocks = static_cast<unsigned>(std::min<size_t>((pairs + 255ULL) / 256ULL, 65535ULL));
                h2d_fast_on_stream(impl_->d_chunk_d.get(), impl_->host_d_fp.data() + off,
                                   take * sizeof(Fp), impl_->compute_stream, "h2d jag_red mode2 fold0 d");
                impl_->scatter_w_chunk(static_cast<uint64_t>(off), take, impl_->d_chunk_w.get(), impl_->compute_stream);
                jagged_sc_fold_fp_ext_kernel<<<blocks, 256, 0, impl_->compute_stream>>>(
                    impl_->d_chunk_d.get(), impl_->d_chunk_w.get(), take, pairs, gamma_r,
                    impl_->d_cur_d.get() + pair_off, impl_->d_cur_w.get() + pair_off);
                check_cuda(cudaGetLastError(), "jag_red mode2 fold0");
            }
        }

        check_cuda(cudaStreamSynchronize(impl_->compute_stream), "sync jag_red fold0");
        impl_->d_dense_fp.reset();
        impl_->d_chunk_d.reset();
        impl_->d_chunk_w.reset();
        impl_->d_eq_slab.reset();
        impl_->cur_len = n_half;
        impl_->maybe_enter_cpu_tail();
        if (!impl_->cpu_tail_active && r + 1U < impl_->ell) {
            const size_t nxt_cap = (impl_->cur_len + 1ULL) >> 1;
            impl_->d_nxt_d.alloc(nxt_cap, "malloc jag_red d_nxt_d");
            impl_->d_nxt_w.alloc(nxt_cap, "malloc jag_red d_nxt_w");
        }
        return;
    }

    if (r == 1U && impl_->mode == 3) {
        impl_->d_tmp_d1.reset();
        impl_->d_tmp_w1.reset();
        const size_t n_half = (impl_->n_pack + 1ULL) >> 1;
        const size_t n_quarter = (n_half + 1ULL) >> 1;
        impl_->d_cur_d.alloc(n_quarter, "malloc jag_red mode3 d_cur_d");
        impl_->d_cur_w.alloc(n_quarter, "malloc jag_red mode3 d_cur_w");

        for (size_t off = 0ULL; off < impl_->n_pack; off += Impl::kChunkElems) {
            const size_t take = std::min(Impl::kChunkElems, impl_->n_pack - off);
            const size_t quad_off = off >> 2;
            const size_t quads = (take + 3ULL) >> 2;
            const unsigned blocks = static_cast<unsigned>(std::min<size_t>((quads + 255ULL) / 256ULL, 65535ULL));
            h2d_fast_on_stream(impl_->d_chunk_d.get(), impl_->host_d_fp.data() + off,
                               take * sizeof(Fp), impl_->compute_stream, "h2d jag_red mode3 fold2 d");
            impl_->scatter_w_chunk(static_cast<uint64_t>(off), take, impl_->d_chunk_w.get(), impl_->compute_stream);
            jagged_sc_fold2_fp_ext_kernel<<<blocks, 256, 0, impl_->compute_stream>>>(
                impl_->d_chunk_d.get(), impl_->d_chunk_w.get(), take, quads, impl_->saved_g0, gamma_r,
                impl_->d_cur_d.get() + quad_off, impl_->d_cur_w.get() + quad_off);
            check_cuda(cudaGetLastError(), "jag_red mode3 fold2");
        }

        check_cuda(cudaStreamSynchronize(impl_->compute_stream), "sync jag_red mode3 fold2");
        impl_->d_chunk_d.reset();
        impl_->d_chunk_w.reset();
        impl_->d_eq_slab.reset();
        impl_->cur_len = n_quarter;
        impl_->maybe_enter_cpu_tail();
        if (!impl_->cpu_tail_active && r + 1U < impl_->ell) {
            const size_t nxt_cap = (impl_->cur_len + 1ULL) >> 1;
            impl_->d_nxt_d.alloc(nxt_cap, "malloc jag_red d_nxt_d");
            impl_->d_nxt_w.alloc(nxt_cap, "malloc jag_red d_nxt_w");
        }
        return;
    }

    // Resident HBM3 fold
    const size_t pairs = (impl_->cur_len + 1ULL) >> 1;
    const unsigned blocks = static_cast<unsigned>(std::min<size_t>((pairs + 255ULL) / 256ULL, 65535ULL));
    jagged_sc_fold_ext_ext_kernel<<<blocks, 256, 0, impl_->compute_stream>>>(
        impl_->d_cur_d.get(), impl_->d_cur_w.get(), impl_->cur_len, pairs, gamma_r,
        impl_->d_nxt_d.get(), impl_->d_nxt_w.get());
    check_cuda(cudaGetLastError(), "jag_red resident fold");
    std::swap(impl_->d_cur_d, impl_->d_nxt_d);
    std::swap(impl_->d_cur_w, impl_->d_nxt_w);
    impl_->cur_len = pairs;
    impl_->maybe_enter_cpu_tail();
}

std::pair<ExtField, ExtField> CudaJaggedReductionSession::fetch_endpoints() {
    ARCHZKP_CHECK(impl_->cur_len == 1ULL);
    if (impl_->cpu_tail_active) {
        ARCHZKP_CHECK(impl_->h_cur_d.size() == 1ULL && impl_->h_cur_w.size() == 1ULL);
        return {impl_->h_cur_d[0], impl_->h_cur_w[0]};
    }
    ExtField d_end = ExtField::zero();
    ExtField w_end = ExtField::zero();
    check_cuda(cudaMemcpyAsync(&d_end, impl_->d_cur_d.get(), sizeof(ExtField),
                               cudaMemcpyDeviceToHost, impl_->compute_stream),
               "d2h jag_red d_end");
    check_cuda(cudaMemcpyAsync(&w_end, impl_->d_cur_w.get(), sizeof(ExtField),
                               cudaMemcpyDeviceToHost, impl_->compute_stream),
               "d2h jag_red w_end");
    check_cuda(cudaStreamSynchronize(impl_->compute_stream), "sync jag_red endpoints");
    return {d_end, w_end};
}

ScopedGpuFpSpanCache::ScopedGpuFpSpanCache(std::span<const Fp> host_fp, const Fp* existing_dev_ptr) {
    if (host_fp.empty()) return;

    int free_slot = -1;
    for (int i = 0; i < kMaxActiveGpuFpCaches; ++i) {
        if (g_active_fp_caches[i].dev_base == nullptr) {
            free_slot = i;
            break;
        }
    }
    if (free_slot < 0) return;

    const Fp* dev_ptr = existing_dev_ptr;
    if (dev_ptr == nullptr) {
        if (host_fp.size() < (1ULL << 20)) return;
        const uint64_t bytes = static_cast<uint64_t>(host_fp.size()) * sizeof(Fp);
        const uint64_t headroom =
            (bytes >= (32ULL << 30)) ? (54ULL << 30) : ((bytes >= (1ULL << 30)) ? (32ULL << 30) : (2ULL << 30));
        if (query_free_vram_local() < bytes + headroom) return;

        void* ptr = nullptr;
        if (cudaMalloc(&ptr, static_cast<size_t>(bytes)) != cudaSuccess) {
            (void)cudaGetLastError();
            return;
        }
        owned_dev_ = static_cast<Fp*>(ptr);
        try {
            h2d_fast(owned_dev_, host_fp.data(), static_cast<size_t>(bytes), "h2d ScopedGpuFpSpanCache");
        } catch (...) {
            (void)cudaFree(owned_dev_);
            owned_dev_ = nullptr;
            throw;
        }
        dev_ptr = owned_dev_;
    }

    g_active_fp_caches[free_slot].host_base = host_fp.data();
    g_active_fp_caches[free_slot].len = host_fp.size();
    g_active_fp_caches[free_slot].dev_base = dev_ptr;
    slot_idx_ = free_slot;
    active_ = true;
}

ScopedGpuFpSpanCache::~ScopedGpuFpSpanCache() {
    release();
}

void ScopedGpuFpSpanCache::release() noexcept {
    if (!active_) return;
    if (slot_idx_ >= 0 && slot_idx_ < kMaxActiveGpuFpCaches) {
        g_active_fp_caches[slot_idx_] = ActiveGpuFpCache{};
    }
    slot_idx_ = -1;
    if (owned_dev_ != nullptr) {
        (void)cudaFree(owned_dev_);
        owned_dev_ = nullptr;
    }
    active_ = false;
}

}  // namespace archzkp::cuda
