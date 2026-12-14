#include "archzkp/iop/iop.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cuda_runtime.h>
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
                    ExtField prod = mul_a * mul_b;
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
__global__ __launch_bounds__(256) void zc_rpn_eval_fp_kernel(const GpuZcColMeta* __restrict__ priv_meta,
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
    Fp scale = Fp::one();
    Fp shift = Fp::zero();
    Fp pair_scale = Fp::zero();
    Fp pair_shift = Fp::zero();
    ExtField pair_ext_scale0 = ExtField::zero();
    ExtField pair_ext_scale1 = ExtField::zero();
    uint64_t half_mask = 0ULL;
    size_t strip_take = 0ULL;
    uint8_t is_fp = 1U;
    uint8_t is_strip_contig = 0U;  // 0=resident, 1=full-streamed(2*take), 2=half-streamed(1*take)
    uint8_t has_msb_pair = 0U;     // 0=none, 1=Fp pair, 2=Ext pair
};

__device__ __forceinline__ ExtField dev_eval_logup_col(const GpuLogUpColDev& c,
                                                       uint64_t row_idx,
                                                       size_t strip_pos) {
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
        return ExtField(c.fp_ptr[idx] * sc + sh);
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
    const uint64_t idx =
        (c.is_strip_contig == 1U)
            ? static_cast<uint64_t>(strip_pos)
            : ((c.is_strip_contig == 2U)
                   ? static_cast<uint64_t>((strip_pos >= c.strip_take) ? (strip_pos - c.strip_take) : strip_pos)
                   : dev_compact_bits_fast(row_idx, c.desc));
    const bool hi = (c.has_msb_pair == 1U) && ((row_idx & c.half_mask) != 0ULL);
    const Fp sc = hi ? c.pair_scale : c.scale;
    const Fp sh = hi ? c.pair_shift : c.shift;
    return c.fp_ptr[idx] * sc + sh;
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
    DeviceBuf<ExtField> d_ext;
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
            check_cuda(cudaMemcpy(dst, host_span.data() + static_cast<size_t>(start_idx),
                                  avail * sizeof(T), cudaMemcpyHostToDevice),
                       what);
        }
        if (avail < take) {
            check_cuda(cudaMemset(dst + avail, 0, (take - avail) * sizeof(T)), what);
        }
    }

    void init(const GpuLogUpColSource& s, uint32_t tree_ell, bool allow_full_resident, size_t max_strip_take) {
        host_src = s;
        ell = tree_ell;
        logical_sub_sz = 1ULL << host_popcount_u64(s.bit_dep_mask);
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
            dev.fp_ptr = d_fp.get();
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
    ExtField gamma = ExtField::zero();
    ExtField two_gamma = ExtField::zero();
    ExtField gamma2 = ExtField::zero();
    uint8_t gamma_is_base = 0U;

    std::vector<DeviceLogUpColHolder> val_holders;
    DeviceLogUpColHolder p_holder;
    DeviceBuf<GpuLogUpColDev> d_val_devs;
    DeviceBuf<ExtField> d_alphas;

    void init(const GpuLogUpSegmentSource& src, bool allow_full_resident, size_t max_strip_take) {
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
        is_unit_fp_fast = (p_is_const_one && !negate_p && src.val_cols.size() == 1U && src.val_cols[0].is_fp);

        // Only keep full columns resident if total raw source bytes <= 256 MiB
        uint64_t total_src_bytes = 0ULL;
        for (const auto& vc : src.val_cols) {
            total_src_bytes += vc.is_fp ? (vc.fp_data.size() * sizeof(Fp)) : (vc.ext_data.size() * sizeof(ExtField));
        }
        if (!p_is_const_one) {
            total_src_bytes += src.p_col.is_fp ? (src.p_col.fp_data.size() * sizeof(Fp))
                                               : (src.p_col.ext_data.size() * sizeof(ExtField));
        }
        const bool keep_res = allow_full_resident && (total_src_bytes <= (256ULL << 20));

        val_holders.resize(src.val_cols.size());
        for (size_t c = 0; c < src.val_cols.size(); ++c) {
            val_holders[c].init(src.val_cols[c], ell, keep_res, max_strip_take);
        }
        if (!p_is_const_one) {
            p_holder.init(src.p_col, ell, keep_res, max_strip_take);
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
        DeviceBuf<Fp> d_fp;
        DeviceBuf<ExtField> d_ext;
    };

    uint32_t ell = 0U;
    uint32_t degree = 1U;
    bool is_eq_mode = false;
    bool prog_is_pure_fp = true;

    std::vector<DevCol> priv_cols;
    std::vector<DevCol> pub_cols;

    DeviceBuf<GpuZcColMeta> d_priv_meta;
    DeviceBuf<GpuZcColMeta> d_pub_meta;
    DeviceBuf<GpuPolyInst> d_prog;
    uint32_t prog_len = 0U;

    DeviceBuf<ExtField> d_eq_lo;
    DeviceBuf<ExtField> d_eq_hi;
    DeviceBuf<ExtField> d_bout;
    DeviceBuf<ExtField> d_fold_scratch;
    std::vector<ExtField> h_bout;

    static constexpr unsigned kMaxBlocks = 512U;
};

uint64_t CudaZeroCheckSession::estimate_vram_bytes(uint32_t ell,
                                                   std::span<const GpuZeroCheckColInput> priv_cols,
                                                   std::span<const GpuZeroCheckColInput> pub_cols) noexcept {
    uint64_t total = 512ULL << 20;  // 512 MiB safety headroom
    uint64_t max_col_len = 0ULL;
    auto acc_col = [&](const GpuZeroCheckColInput& c) {
        const uint64_t sz = c.is_fp ? c.fp_data.size() : c.ext_data.size();
        max_col_len = std::max(max_col_len, sz);
        // Fp cols need 8*sz initially + 12*sz during first lift-fold (peak 20*sz); Ext cols need 24*sz.
        total += c.is_fp ? (20ULL * sz) : (24ULL * sz);
    };
    for (const auto& c : priv_cols) acc_col(c);
    for (const auto& c : pub_cols) acc_col(c);
    // Shared fold scratch buffer (half of largest column)
    total += 24ULL * (max_col_len >> 1);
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
    impl_->prog_is_pure_fp = true;
    for (const auto& inst : prog) {
        if (inst.op == GpuPolyOp::CONST_EXT || inst.op == GpuPolyOp::HORNER_STEP) {
            impl_->prog_is_pure_fp = false;
            break;
        }
    }

    impl_->d_prog.alloc(prog.size(), "malloc zc d_prog");
    check_cuda(cudaMemcpy(impl_->d_prog.get(), prog.data(), prog.size() * sizeof(GpuPolyInst), cudaMemcpyHostToDevice),
               "memcpy zc d_prog");

    auto init_cols = [](std::span<const GpuZeroCheckColInput> src,
                        std::vector<Impl::DevCol>& dst,
                        size_t& max_half_out) {
        dst.resize(src.size());
        for (size_t c = 0; c < src.size(); ++c) {
            auto& dc = dst[c];
            dc.mask = src[c].bit_dep_mask;
            dc.is_fp = src[c].is_fp;
            const size_t expected = size_t(1) << host_popcount_u64(dc.mask);
            if (dc.is_fp) {
                ARCHZKP_CHECK(src[c].fp_data.size() == expected);
                dc.cur_len = expected;
                dc.d_fp.alloc(expected, "malloc zc col fp");
                check_cuda(cudaMemcpy(dc.d_fp.get(), src[c].fp_data.data(), expected * sizeof(Fp),
                                      cudaMemcpyHostToDevice),
                           "memcpy zc col fp");
            } else {
                ARCHZKP_CHECK(src[c].ext_data.size() == expected);
                dc.cur_len = expected;
                dc.d_ext.alloc(expected, "malloc zc col ext");
                check_cuda(cudaMemcpy(dc.d_ext.get(), src[c].ext_data.data(), expected * sizeof(ExtField),
                                      cudaMemcpyHostToDevice),
                           "memcpy zc col ext");
            }
            max_half_out = std::max(max_half_out, expected >> 1);
        }
    };

    size_t max_half = 0;
    init_cols(priv_cols, impl_->priv_cols, max_half);
    init_cols(pub_cols, impl_->pub_cols, max_half);

    if (!priv_cols.empty()) {
        impl_->d_priv_meta.alloc(priv_cols.size(), "malloc zc d_priv_meta");
    }
    if (!pub_cols.empty()) {
        impl_->d_pub_meta.alloc(pub_cols.size(), "malloc zc d_pub_meta");
    }
    if (max_half > 0) {
        impl_->d_fold_scratch.alloc(max_half, "malloc zc d_fold_scratch");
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
            h_meta[c].fp_ptr = cols[c].d_fp.get();
            h_meta[c].ext_ptr = cols[c].d_ext.get();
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
    auto fold_vec = [&](std::vector<Impl::DevCol>& cols) {
        for (auto& col : cols) {
            if (((col.mask >> r) & 1ULL) == 0ULL) continue;
            const size_t nh = col.cur_len >> 1;
            ARCHZKP_CHECK(nh >= 1);
            const unsigned blocks = static_cast<unsigned>(std::min<size_t>((nh + 255ULL) / 256ULL, 65535ULL));
            if (col.is_fp) {
                col.d_ext.alloc(nh, "malloc zc lifted ext");
                lift_fold_mle_fp_kernel<<<blocks, 256>>>(col.d_fp.get(), nh, gamma_r, col.d_ext.get());
                check_cuda(cudaGetLastError(), "zc lift_fold_mle_fp_kernel");
                col.d_fp.reset();
                col.is_fp = false;
                col.cur_len = nh;
            } else {
                impl_->d_fold_scratch.ensure(nh, "ensure zc fold scratch");
                fold_mle_ext_kernel<<<blocks, 256>>>(col.d_ext.get(), nh, gamma_r, impl_->d_fold_scratch.get());
                check_cuda(cudaGetLastError(), "zc fold_mle_ext_kernel");
                // Swap buffers if scratch is large enough to hold future halves cleanly, else copy back
                if (col.d_ext.capacity() >= nh && impl_->d_fold_scratch.capacity() >= nh) {
                    std::swap(col.d_ext, impl_->d_fold_scratch);
                } else {
                    check_cuda(cudaMemcpy(col.d_ext.get(), impl_->d_fold_scratch.get(),
                                          nh * sizeof(ExtField), cudaMemcpyDeviceToDevice),
                               "memcpy zc fold d2d");
                }
                col.cur_len = nh;
            }
        }
    };
    fold_vec(impl_->priv_cols);
    fold_vec(impl_->pub_cols);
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
                check_cuda(cudaMemcpy(&v, cols[c].d_fp.get(), sizeof(Fp), cudaMemcpyDeviceToHost), "memcpy zc end fp");
                out[c] = ExtField(v);
            } else {
                ExtField v = ExtField::zero();
                check_cuda(cudaMemcpy(&v, cols[c].d_ext.get(), sizeof(ExtField), cudaMemcpyDeviceToHost),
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
    constexpr size_t kStripCap = 1ULL << 22;
    const size_t cap = static_cast<size_t>(std::min<uint64_t>(half, kStripCap));

    DeviceLogUpSourceBundle bundle;
    bundle.init(src, /*allow_full_resident=*/false, cap);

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

    // Resident folded buffers (ping-pong for rounds r >= 1)
    DeviceBuf<ExtField> d_cur_p0, d_cur_q0, d_cur_p1, d_cur_q1;
    DeviceBuf<ExtField> d_nxt_p0, d_nxt_q0, d_nxt_p1, d_nxt_q1;

    // Temporary strip buffers for bottom layer k == ell - 1 Round 0
    DeviceBuf<ExtField> d_strip_p0, d_strip_q0, d_strip_p1, d_strip_q1;

    DeviceBuf<ExtField> d_eq_lo;
    DeviceBuf<ExtField> d_eq_hi;
    DeviceBuf<ExtField> d_bout;
    std::vector<ExtField> h_bout;

    static constexpr unsigned kMaxBlocks = 512U;
    static constexpr size_t kBottomStripElems = 1ULL << 22;  // 4M elems per half -> 384 MiB max
};

uint64_t CudaLogUpGkrTree::estimate_vram_bytes(uint32_t ell) noexcept {
    if (ell == 0U || ell > 40U) return ~0ULL;
    const uint64_t n = 1ULL << ell;
    const uint64_t half = n >> 1;
    // Phase A (k < ell - 1): slab (48*N) + cur/nxt up to layer ell-2 (18*N)
    const uint64_t phase_a = 66ULL * n;
    // Phase B (k == ell - 1, slab freed): cur (24*N) + nxt (12*N) + bottom strip (<= 384 MiB)
    const uint64_t strip_bytes = 96ULL * std::min<uint64_t>(half, Impl::kBottomStripElems);
    const uint64_t phase_b = 36ULL * n + strip_bytes;
    // Add 256 MiB source cache + 1 GiB headroom
    return std::max(phase_a, phase_b) + (1280ULL << 20);
}

CudaLogUpGkrTree::CudaLogUpGkrTree(const GpuLogUpSegmentSource& src, std::string_view stmt_id)
    : impl_(new Impl()) {
    ARCHZKP_CHECK(src.num_rows >= 2ULL && is_pow2_u64(src.num_rows));
    impl_->num_rows = src.num_rows;
    impl_->ell = log2_exact_u64(src.num_rows);
    const uint64_t half = src.num_rows >> 1;

    const size_t strip_cap = static_cast<size_t>(std::min<uint64_t>(half, Impl::kBottomStripElems));
    impl_->src_bundle.init(src, /*allow_full_resident=*/true, strip_cap);

    // Allocate 1-indexed slab of size 2 * half = N for p and q
    impl_->d_slab_p.alloc(static_cast<size_t>(src.num_rows), "malloc gkr_tree d_slab_p");
    impl_->d_slab_q.alloc(static_cast<size_t>(src.num_rows), "malloc gkr_tree d_slab_q");

    DeviceBuf<uint32_t> d_pole(1, "malloc gkr_tree d_pole");
    check_cuda(cudaMemset(d_pole.get(), 0, sizeof(uint32_t)), "memset gkr_tree d_pole");

    // Fill layer ell - 1 directly at offset `half` in strips (zero host ExtField allocation!)
    for (uint64_t off = 0ULL; off < half; off += strip_cap) {
        const size_t take = static_cast<size_t>(std::min<uint64_t>(strip_cap, half - off));
        impl_->src_bundle.launch_leaf_reduce_strip(
            off, take, impl_->d_slab_p.get() + half + off, impl_->d_slab_q.get() + half + off, d_pole.get());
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
    } else {
        // Bottom layer k == ell - 1: release the entire upper slab first to maximize free HBM3!
        impl_->d_slab_p.reset();
        impl_->d_slab_q.reset();
        impl_->slab_p0 = impl_->slab_q0 = impl_->slab_p1 = impl_->slab_q1 = nullptr;
        impl_->active_is_bottom = true;

        if (half <= Impl::kBottomStripElems) {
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

    impl_->d_eq_lo.ensure(n_lo, "ensure gkr_tree d_eq_lo");
    check_cuda(cudaMemcpy(impl_->d_eq_lo.get(), eq_lo.data(), n_lo * sizeof(ExtField), cudaMemcpyHostToDevice),
               "memcpy gkr_tree d_eq_lo");

    // Streamed bottom-layer Round 0 (only when half_layer > 4M elems)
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
        p0_ptr = impl_->d_cur_p0.get();
        q0_ptr = impl_->d_cur_q0.get();
        p1_ptr = impl_->d_cur_p1.get();
        q1_ptr = impl_->d_cur_q1.get();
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

    if (r == 0U) {
        impl_->d_cur_p0.ensure(nh, "ensure gkr_tree d_cur_p0");
        impl_->d_cur_q0.ensure(nh, "ensure gkr_tree d_cur_q0");
        impl_->d_cur_p1.ensure(nh, "ensure gkr_tree d_cur_p1");
        impl_->d_cur_q1.ensure(nh, "ensure gkr_tree d_cur_q1");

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
                    impl_->d_cur_p0.get() + pair_off, impl_->d_cur_q0.get() + pair_off,
                    impl_->d_cur_p1.get() + pair_off, impl_->d_cur_q1.get() + pair_off);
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
                impl_->d_cur_p0.get(), impl_->d_cur_q0.get(), impl_->d_cur_p1.get(), impl_->d_cur_q1.get());
            check_cuda(cudaGetLastError(), "gkr_tree r0 fold4_kernel");

            if (impl_->active_is_bottom) {
                impl_->d_strip_p0.reset();
                impl_->d_strip_q0.reset();
                impl_->d_strip_p1.reset();
                impl_->d_strip_q1.reset();
            }
        }
        impl_->cur_len = nh;
        return;
    }

    // Rounds r >= 1: ping-pong fold in HBM3!
    impl_->d_nxt_p0.ensure(nh, "ensure gkr_tree d_nxt_p0");
    impl_->d_nxt_q0.ensure(nh, "ensure gkr_tree d_nxt_q0");
    impl_->d_nxt_p1.ensure(nh, "ensure gkr_tree d_nxt_p1");
    impl_->d_nxt_q1.ensure(nh, "ensure gkr_tree d_nxt_q1");

    const unsigned blocks = static_cast<unsigned>(std::min<size_t>((nh + 255ULL) / 256ULL, 65535ULL));
    logup_gkr_fold4_kernel<<<blocks, 256>>>(
        impl_->d_cur_p0.get(), impl_->d_cur_q0.get(), impl_->d_cur_p1.get(), impl_->d_cur_q1.get(),
        nh, gamma_r,
        impl_->d_nxt_p0.get(), impl_->d_nxt_q0.get(), impl_->d_nxt_p1.get(), impl_->d_nxt_q1.get());
    check_cuda(cudaGetLastError(), "gkr_tree fold4_kernel");

    std::swap(impl_->d_cur_p0, impl_->d_nxt_p0);
    std::swap(impl_->d_cur_q0, impl_->d_nxt_q0);
    std::swap(impl_->d_cur_p1, impl_->d_nxt_p1);
    std::swap(impl_->d_cur_q1, impl_->d_nxt_q1);
    impl_->cur_len = nh;
}

std::array<ExtField, 4> CudaLogUpGkrTree::finish_layer() {
    ARCHZKP_CHECK(impl_->cur_len == 1);
    std::array<ExtField, 4> out{};
    check_cuda(cudaMemcpy(&out[0], impl_->d_cur_p0.get(), sizeof(ExtField), cudaMemcpyDeviceToHost), "memcpy fin p0");
    check_cuda(cudaMemcpy(&out[1], impl_->d_cur_q0.get(), sizeof(ExtField), cudaMemcpyDeviceToHost), "memcpy fin q0");
    check_cuda(cudaMemcpy(&out[2], impl_->d_cur_p1.get(), sizeof(ExtField), cudaMemcpyDeviceToHost), "memcpy fin p1");
    check_cuda(cudaMemcpy(&out[3], impl_->d_cur_q1.get(), sizeof(ExtField), cudaMemcpyDeviceToHost), "memcpy fin q1");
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
        const ExtField w0 = w_ext[i0];
        const ExtField w1 = (i1 < len) ? w_ext[i1] : ExtField::zero();
        d_out[i] = d0 + gamma * (d1 - d0);
        w_out[i] = w0 + gamma * (w1 - w0);
    }
}

}  // namespace

void cuda_logup_star_accumulate_pushforward(std::span<const Fp> idx1_fp,
                                            Fp scale1,
                                            Fp shift,
                                            std::span<const Fp> idx2_fp,
                                            Fp scale2,
                                            std::span<const ExtField> eq_lo,
                                            std::span<const ExtField> eq_hi,
                                            ExtField beta,
                                            std::span<ExtField> m_push_inout) {
    const size_t n = idx1_fp.size();
    if (n == 0ULL) return;
    const bool has_idx2 = !idx2_fp.empty();
    ARCHZKP_CHECK(!has_idx2 || idx2_fp.size() == n);
    ARCHZKP_CHECK(!m_push_inout.empty() && m_push_inout.size() <= (1ULL << 30));
    ARCHZKP_CHECK(is_pow2_u64(eq_lo.size()) && is_pow2_u64(eq_hi.size()));
    ARCHZKP_CHECK(eq_lo.size() * eq_hi.size() >= n);

    const uint32_t log2_n_lo = log2_exact_u64(eq_lo.size());
    const size_t lo_mask = eq_lo.size() - 1ULL;

    DeviceBuf<ExtField> d_mpush(m_push_inout.size(), "malloc lu_star d_mpush");
    check_cuda(cudaMemcpy(d_mpush.get(), m_push_inout.data(),
                          m_push_inout.size() * sizeof(ExtField), cudaMemcpyHostToDevice),
               "memcpy lu_star H2D m_push");
    DeviceBuf<ExtField> d_eq_lo(eq_lo.size(), "malloc lu_star d_eq_lo");
    DeviceBuf<ExtField> d_eq_hi(eq_hi.size(), "malloc lu_star d_eq_hi");
    check_cuda(cudaMemcpy(d_eq_lo.get(), eq_lo.data(), eq_lo.size() * sizeof(ExtField), cudaMemcpyHostToDevice),
               "memcpy lu_star H2D eq_lo");
    check_cuda(cudaMemcpy(d_eq_hi.get(), eq_hi.data(), eq_hi.size() * sizeof(ExtField), cudaMemcpyHostToDevice),
               "memcpy lu_star H2D eq_hi");
    DeviceBuf<uint32_t> d_oob(1, "malloc lu_star d_oob");
    check_cuda(cudaMemset(d_oob.get(), 0, sizeof(uint32_t)), "memset lu_star d_oob");

    constexpr size_t kChunk = 1ULL << 23;  // 8M elems (~64-128 MiB H2D)
    const size_t alloc_chunk = std::min(n, kChunk);
    DeviceBuf<Fp> d_idx1(alloc_chunk, "malloc lu_star d_idx1");
    DeviceBuf<Fp> d_idx2(has_idx2 ? alloc_chunk : 0ULL, "malloc lu_star d_idx2");

    for (size_t off = 0ULL; off < n; off += alloc_chunk) {
        const size_t take = std::min(alloc_chunk, n - off);
        check_cuda(cudaMemcpy(d_idx1.get(), idx1_fp.data() + off, take * sizeof(Fp), cudaMemcpyHostToDevice),
                   "memcpy lu_star H2D idx1");
        if (has_idx2) {
            check_cuda(cudaMemcpy(d_idx2.get(), idx2_fp.data() + off, take * sizeof(Fp), cudaMemcpyHostToDevice),
                       "memcpy lu_star H2D idx2");
        }
        const unsigned blocks = static_cast<unsigned>(std::min<size_t>((take + 255ULL) / 256ULL, 4096ULL));
        logup_star_pushforward_kernel<<<blocks, 256>>>(
            d_idx1.get(), scale1, shift, has_idx2 ? d_idx2.get() : nullptr, scale2,
            d_eq_lo.get(), d_eq_hi.get(), lo_mask, log2_n_lo, static_cast<uint64_t>(off), take,
            beta, static_cast<uint64_t>(m_push_inout.size()), d_mpush.get(), d_oob.get());
        check_cuda(cudaGetLastError(), "logup_star_pushforward_kernel");
    }

    uint32_t h_oob = 0U;
    check_cuda(cudaMemcpy(&h_oob, d_oob.get(), sizeof(uint32_t), cudaMemcpyDeviceToHost), "memcpy lu_star D2H oob");
    if (h_oob != 0U) {
        throw std::invalid_argument("cuda_logup_star_accumulate_pushforward: lookup index out of table range");
    }
    check_cuda(cudaMemcpy(m_push_inout.data(), d_mpush.get(),
                          m_push_inout.size() * sizeof(ExtField), cudaMemcpyDeviceToHost),
               "memcpy lu_star D2H m_push");
}

void cuda_jagged_sc_round0_eval_chunk(std::span<const Fp> d_fp,
                                      std::span<const ExtField> w_ext,
                                      std::array<ExtField, 3>& evals_out) {
    const size_t len = d_fp.size();
    ARCHZKP_CHECK(len >= 1ULL && w_ext.size() == len);
    const size_t pairs = (len + 1ULL) >> 1;
    constexpr unsigned kMaxBlocks = 512U;
    const unsigned blocks = static_cast<unsigned>(std::min<size_t>(kMaxBlocks, (pairs + 255ULL) / 256ULL));

    DeviceBuf<Fp> d_d(len, "malloc jag_r0 d_fp");
    DeviceBuf<ExtField> d_w(len, "malloc jag_r0 w_ext");
    DeviceBuf<ExtField> d_bout(3ULL * blocks, "malloc jag_r0 bout");
    check_cuda(cudaMemcpy(d_d.get(), d_fp.data(), len * sizeof(Fp), cudaMemcpyHostToDevice), "memcpy jag_r0 d_fp");
    check_cuda(cudaMemcpy(d_w.get(), w_ext.data(), len * sizeof(ExtField), cudaMemcpyHostToDevice),
               "memcpy jag_r0 w_ext");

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
    check_cuda(cudaMemcpy(d_d.get(), d_fp.data(), len * sizeof(Fp), cudaMemcpyHostToDevice), "memcpy jag_f0 d_fp");
    check_cuda(cudaMemcpy(d_w.get(), w_ext.data(), len * sizeof(ExtField), cudaMemcpyHostToDevice),
               "memcpy jag_f0 w_ext");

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
    static constexpr unsigned kMaxBlocks = 512U;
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
    check_cuda(cudaMemcpy(impl_->d_cur_d.get(), d_init.data(), n * sizeof(ExtField), cudaMemcpyHostToDevice),
               "memcpy jag_sess d_init");
    check_cuda(cudaMemcpy(impl_->d_cur_w.get(), w_init.data(), n * sizeof(ExtField), cudaMemcpyHostToDevice),
               "memcpy jag_sess w_init");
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

}  // namespace archzkp::cuda
