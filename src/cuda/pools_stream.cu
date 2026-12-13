#include "archzkp/pools/online_pools.hpp"

#include <algorithm>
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

template <typename T>
struct DeviceBuf {
    T* ptr = nullptr;
    DeviceBuf() = default;
    explicit DeviceBuf(size_t count, const char* what) {
        if (count > 0) {
            check_cuda(cudaMalloc(&ptr, count * sizeof(T)), what);
        }
    }
    DeviceBuf(const DeviceBuf&) = delete;
    DeviceBuf& operator=(const DeviceBuf&) = delete;
    ~DeviceBuf() {
        if (ptr != nullptr) {
            (void)cudaFree(ptr);
        }
    }
    T* get() const noexcept { return ptr; }
};

__device__ __forceinline__ Fp dev_fp_from_signed(int64_t v) noexcept {
    return Fp::from_raw_unchecked(signed_to_fp_raw(v));
}

__global__ void auth_fold_w_packed_1axis_kernel(const uint8_t* w_packed,
                                                uint32_t R_chunk,
                                                uint32_t D,
                                                const ExtField* eq_c,
                                                ExtField* out_rd) {
    const size_t rk = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = static_cast<size_t>(R_chunk) * static_cast<size_t>(D);
    if (rk >= total) return;

    const uint8_t* p = w_packed + rk * static_cast<size_t>(D) * 3ULL;
    ExtField acc = ExtField::zero();
    for (uint32_t c = 0; c < D; ++c) {
        const int32_t wv = unpack_i24_3bytes(p + static_cast<size_t>(c) * 3ULL);
        if (wv != 0) {
            acc += eq_c[c] * dev_fp_from_signed(static_cast<int64_t>(wv));
        }
    }
    out_rd[rk] = acc;
}

__global__ void auth_fold_w_packed_2axis_kernel(const uint8_t* w_packed,
                                                uint32_t R_chunk,
                                                uint32_t D,
                                                const ExtField* eq_k,
                                                const ExtField* eq_c,
                                                ExtField* out_r) {
    const uint32_t r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= R_chunk) return;

    const uint8_t* w_r = w_packed + static_cast<size_t>(r) * static_cast<size_t>(D) * static_cast<size_t>(D) * 3ULL;
    ExtField acc_r = ExtField::zero();
    for (uint32_t k = 0; k < D; ++k) {
        const uint8_t* w_rk = w_r + static_cast<size_t>(k) * static_cast<size_t>(D) * 3ULL;
        ExtField acc_k = ExtField::zero();
        for (uint32_t c = 0; c < D; ++c) {
            const int32_t wv = unpack_i24_3bytes(w_rk + static_cast<size_t>(c) * 3ULL);
            if (wv != 0) {
                acc_k += eq_c[c] * dev_fp_from_signed(static_cast<int64_t>(wv));
            }
        }
        acc_r += eq_k[k] * acc_k;
    }
    out_r[r] = acc_r;
}

template <typename IntT>
__global__ void auth_fold_int_bc_kernel(const IntT* src,
                                        uint32_t A_chunk,
                                        uint32_t B,
                                        uint32_t C,
                                        const ExtField* eq_b,
                                        const ExtField* eq_c,
                                        ExtField* out_a) {
    const uint32_t a = blockIdx.x * blockDim.x + threadIdx.x;
    if (a >= A_chunk) return;

    const IntT* p_a = src + static_cast<size_t>(a) * static_cast<size_t>(B) * static_cast<size_t>(C);
    ExtField acc_a = ExtField::zero();
    for (uint32_t b = 0; b < B; ++b) {
        const IntT* p_ab = p_a + static_cast<size_t>(b) * static_cast<size_t>(C);
        ExtField acc_b = ExtField::zero();
        for (uint32_t c = 0; c < C; ++c) {
            const int64_t v = static_cast<int64_t>(p_ab[c]);
            if (v != 0LL) {
                acc_b += eq_c[c] * dev_fp_from_signed(v);
            }
        }
        acc_a += eq_b[b] * acc_b;
    }
    out_a[a] = acc_a;
}

__global__ void auth_fold_i32_b_kernel(const int32_t* src,
                                       uint32_t A_chunk,
                                       uint32_t B,
                                       uint32_t C,
                                       const ExtField* eq_b,
                                       ExtField* out_ac) {
    const size_t ac = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = static_cast<size_t>(A_chunk) * static_cast<size_t>(C);
    if (ac >= total) return;

    const size_t a = ac / static_cast<size_t>(C);
    const size_t c = ac % static_cast<size_t>(C);
    const int32_t* p_a = src + a * static_cast<size_t>(B) * static_cast<size_t>(C) + c;
    ExtField acc = ExtField::zero();
    for (uint32_t b = 0; b < B; ++b) {
        const int32_t v = p_a[static_cast<size_t>(b) * static_cast<size_t>(C)];
        if (v != 0) {
            acc += eq_b[b] * dev_fp_from_signed(static_cast<int64_t>(v));
        }
    }
    out_ac[ac] = acc;
}

__global__ void auth_fold_i32_c_kernel(const int32_t* src,
                                       size_t AB_chunk,
                                       uint32_t C,
                                       const ExtField* eq_c,
                                       ExtField* out_ab) {
    const size_t ab = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (ab >= AB_chunk) return;

    const int32_t* p = src + ab * static_cast<size_t>(C);
    ExtField acc = ExtField::zero();
    for (uint32_t c = 0; c < C; ++c) {
        const int32_t v = p[c];
        if (v != 0) {
            acc += eq_c[c] * dev_fp_from_signed(static_cast<int64_t>(v));
        }
    }
    out_ab[ab] = acc;
}

__global__ void auth_fold_ext_b_kernel(const ExtField* src,
                                       uint32_t A_chunk,
                                       uint32_t B,
                                       const ExtField* eq_b,
                                       ExtField* out_a) {
    const uint32_t a = blockIdx.x * blockDim.x + threadIdx.x;
    if (a >= A_chunk) return;

    const ExtField* p = src + static_cast<size_t>(a) * static_cast<size_t>(B);
    ExtField acc = ExtField::zero();
    for (uint32_t b = 0; b < B; ++b) {
        acc += eq_b[b] * p[b];
    }
    out_a[a] = acc;
}

__global__ void sat_round_shift12_witness_kernel(const int64_t* acc_in,
                                                 size_t n,
                                                 Fp* y_lo,
                                                 Fp* y_hi,
                                                 Fp* r_out,
                                                 Fp* s_out,
                                                 Fp* d0,
                                                 Fp* d1,
                                                 Fp* d2) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;

    const int64_t num = acc_in[i] + Q12_HALF;
    const int64_t q_raw = num >> Q12_SHIFT;
    const uint64_t rem = static_cast<uint64_t>(num - (q_raw << Q12_SHIFT));

    int64_t y = q_raw;
    uint64_t s = 0ULL;
    uint64_t d = 0ULL;
    if (q_raw > INT24_MAX) {
        y = INT24_MAX;
        s = 0ULL;
        d = static_cast<uint64_t>(q_raw - INT24_MAX);
    } else if (q_raw < INT24_MIN) {
        y = INT24_MIN;
        s = 1ULL;
        d = static_cast<uint64_t>(INT24_MIN - q_raw);
    }
    const uint64_t y_u24 = static_cast<uint64_t>(y + INT24_MAX + 1LL);
    y_lo[i] = Fp::from_raw_unchecked(y_u24 & 0xFFFFULL);
    y_hi[i] = Fp::from_raw_unchecked((y_u24 >> 16) & 0xFFULL);
    r_out[i] = Fp::from_raw_unchecked(rem);
    s_out[i] = Fp::from_raw_unchecked(s);
    d0[i] = Fp::from_raw_unchecked(d & 0xFFFFULL);
    d1[i] = Fp::from_raw_unchecked((d >> 16) & 0xFFFFULL);
    d2[i] = Fp::from_raw_unchecked((d >> 32) & 0xFFFFULL);
}

__global__ void accumulate_histogram_fp_kernel(const Fp* values,
                                               size_t n,
                                               uint32_t num_bins,
                                               unsigned long long* counts,
                                               uint32_t* oob_flag) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = idx; i < n; i += stride) {
        const uint64_t v = values[i].v;
        if (v >= static_cast<uint64_t>(num_bins)) {
            atomicOr(oob_flag, 1U);
            return;
        }
        atomicAdd(&counts[static_cast<size_t>(v)], 1ULL);
    }
}

inline constexpr size_t kMaxChunkBytes = 512ULL * 1024ULL * 1024ULL;  // 512 MiB per streaming transfer

}  // namespace

void cuda_auth_fold_w_packed_1axis(std::span<const uint8_t> w_packed,
                                   uint32_t R_cap,
                                   uint32_t D,
                                   std::span<const ExtField> eq_c,
                                   std::span<ExtField> out_rd) {
    if (R_cap == 0U || D == 0U) return;
    const size_t block_bytes = static_cast<size_t>(D) * static_cast<size_t>(D) * 3ULL;
    ARCHZKP_CHECK(w_packed.size() == static_cast<size_t>(R_cap) * block_bytes);
    ARCHZKP_CHECK(eq_c.size() == D);
    ARCHZKP_CHECK(out_rd.size() == static_cast<size_t>(R_cap) * D);

    DeviceBuf<ExtField> d_eqc(D, "w_fold1/eq_c");
    check_cuda(cudaMemcpy(d_eqc.get(), eq_c.data(), static_cast<size_t>(D) * sizeof(ExtField),
                          cudaMemcpyHostToDevice), "w_fold1/H2D eq_c");

    const uint32_t r_step = std::max<uint32_t>(1U, static_cast<uint32_t>(kMaxChunkBytes / block_bytes));
    const uint32_t r_alloc = std::min<uint32_t>(R_cap, r_step);
    DeviceBuf<uint8_t> d_w(static_cast<size_t>(r_alloc) * block_bytes, "w_fold1/w");
    DeviceBuf<ExtField> d_out(static_cast<size_t>(r_alloc) * D, "w_fold1/out");

    constexpr unsigned kBlock = 256U;
    for (uint32_t r0 = 0U; r0 < R_cap; r0 += r_alloc) {
        const uint32_t r_cnt = std::min<uint32_t>(r_alloc, R_cap - r0);
        check_cuda(cudaMemcpy(d_w.get(), w_packed.data() + static_cast<size_t>(r0) * block_bytes,
                              static_cast<size_t>(r_cnt) * block_bytes, cudaMemcpyHostToDevice),
                   "w_fold1/H2D w");
        const size_t total = static_cast<size_t>(r_cnt) * D;
        const unsigned grid = static_cast<unsigned>((total + kBlock - 1ULL) / kBlock);
        auth_fold_w_packed_1axis_kernel<<<grid, kBlock>>>(d_w.get(), r_cnt, D, d_eqc.get(), d_out.get());
        check_cuda(cudaGetLastError(), "w_fold1/launch");
        check_cuda(cudaMemcpy(out_rd.data() + static_cast<size_t>(r0) * D, d_out.get(),
                              total * sizeof(ExtField), cudaMemcpyDeviceToHost),
                   "w_fold1/D2H out");
    }
}

void cuda_auth_fold_w_packed_2axis(std::span<const uint8_t> w_packed,
                                   uint32_t R_cap,
                                   uint32_t D,
                                   std::span<const ExtField> eq_k,
                                   std::span<const ExtField> eq_c,
                                   std::span<ExtField> out_r) {
    if (R_cap == 0U || D == 0U) return;
    const size_t block_bytes = static_cast<size_t>(D) * static_cast<size_t>(D) * 3ULL;
    ARCHZKP_CHECK(w_packed.size() == static_cast<size_t>(R_cap) * block_bytes);
    ARCHZKP_CHECK(eq_k.size() == D && eq_c.size() == D && out_r.size() == R_cap);

    DeviceBuf<ExtField> d_eqk(D, "w_fold2/eq_k");
    DeviceBuf<ExtField> d_eqc(D, "w_fold2/eq_c");
    check_cuda(cudaMemcpy(d_eqk.get(), eq_k.data(), static_cast<size_t>(D) * sizeof(ExtField),
                          cudaMemcpyHostToDevice), "w_fold2/H2D eq_k");
    check_cuda(cudaMemcpy(d_eqc.get(), eq_c.data(), static_cast<size_t>(D) * sizeof(ExtField),
                          cudaMemcpyHostToDevice), "w_fold2/H2D eq_c");

    const uint32_t r_step = std::max<uint32_t>(1U, static_cast<uint32_t>(kMaxChunkBytes / block_bytes));
    const uint32_t r_alloc = std::min<uint32_t>(R_cap, r_step);
    DeviceBuf<uint8_t> d_w(static_cast<size_t>(r_alloc) * block_bytes, "w_fold2/w");
    DeviceBuf<ExtField> d_out(r_alloc, "w_fold2/out");

    constexpr unsigned kBlock = 256U;
    for (uint32_t r0 = 0U; r0 < R_cap; r0 += r_alloc) {
        const uint32_t r_cnt = std::min<uint32_t>(r_alloc, R_cap - r0);
        check_cuda(cudaMemcpy(d_w.get(), w_packed.data() + static_cast<size_t>(r0) * block_bytes,
                              static_cast<size_t>(r_cnt) * block_bytes, cudaMemcpyHostToDevice),
                   "w_fold2/H2D w");
        const unsigned grid = (r_cnt + kBlock - 1U) / kBlock;
        auth_fold_w_packed_2axis_kernel<<<grid, kBlock>>>(d_w.get(), r_cnt, D, d_eqk.get(), d_eqc.get(), d_out.get());
        check_cuda(cudaGetLastError(), "w_fold2/launch");
        check_cuda(cudaMemcpy(out_r.data() + r0, d_out.get(),
                              static_cast<size_t>(r_cnt) * sizeof(ExtField), cudaMemcpyDeviceToHost),
                   "w_fold2/D2H out");
    }
}

template <typename IntT>
void run_auth_fold_int_bc(std::span<const IntT> src_abc,
                          uint32_t A,
                          uint32_t B,
                          uint32_t C,
                          std::span<const ExtField> eq_b,
                          std::span<const ExtField> eq_c,
                          std::span<ExtField> out_a) {
    if (A == 0U || B == 0U || C == 0U) return;
    const size_t bc = static_cast<size_t>(B) * static_cast<size_t>(C);
    ARCHZKP_CHECK(src_abc.size() == static_cast<size_t>(A) * bc);
    ARCHZKP_CHECK(eq_b.size() == B && eq_c.size() == C && out_a.size() == A);

    DeviceBuf<ExtField> d_eqb(B, "fold_bc/eq_b");
    DeviceBuf<ExtField> d_eqc(C, "fold_bc/eq_c");
    check_cuda(cudaMemcpy(d_eqb.get(), eq_b.data(), static_cast<size_t>(B) * sizeof(ExtField),
                          cudaMemcpyHostToDevice), "fold_bc/H2D eq_b");
    check_cuda(cudaMemcpy(d_eqc.get(), eq_c.data(), static_cast<size_t>(C) * sizeof(ExtField),
                          cudaMemcpyHostToDevice), "fold_bc/H2D eq_c");

    const size_t slice_bytes = bc * sizeof(IntT);
    const uint32_t a_step = std::max<uint32_t>(1U, static_cast<uint32_t>(kMaxChunkBytes / slice_bytes));
    const uint32_t a_alloc = std::min<uint32_t>(A, a_step);
    DeviceBuf<IntT> d_src(static_cast<size_t>(a_alloc) * bc, "fold_bc/src");
    DeviceBuf<ExtField> d_out(a_alloc, "fold_bc/out");

    constexpr unsigned kBlock = 256U;
    for (uint32_t a0 = 0U; a0 < A; a0 += a_alloc) {
        const uint32_t a_cnt = std::min<uint32_t>(a_alloc, A - a0);
        check_cuda(cudaMemcpy(d_src.get(), src_abc.data() + static_cast<size_t>(a0) * bc,
                              static_cast<size_t>(a_cnt) * slice_bytes, cudaMemcpyHostToDevice),
                   "fold_bc/H2D src");
        const unsigned grid = (a_cnt + kBlock - 1U) / kBlock;
        auth_fold_int_bc_kernel<IntT><<<grid, kBlock>>>(d_src.get(), a_cnt, B, C, d_eqb.get(), d_eqc.get(), d_out.get());
        check_cuda(cudaGetLastError(), "fold_bc/launch");
        check_cuda(cudaMemcpy(out_a.data() + a0, d_out.get(),
                              static_cast<size_t>(a_cnt) * sizeof(ExtField), cudaMemcpyDeviceToHost),
                   "fold_bc/D2H out");
    }
}

void cuda_auth_fold_i32_bc(std::span<const int32_t> src_abc,
                           uint32_t A,
                           uint32_t B,
                           uint32_t C,
                           std::span<const ExtField> eq_b,
                           std::span<const ExtField> eq_c,
                           std::span<ExtField> out_a) {
    run_auth_fold_int_bc<int32_t>(src_abc, A, B, C, eq_b, eq_c, out_a);
}

void cuda_auth_fold_i64_bc(std::span<const int64_t> src_abc,
                           uint32_t A,
                           uint32_t B,
                           uint32_t C,
                           std::span<const ExtField> eq_b,
                           std::span<const ExtField> eq_c,
                           std::span<ExtField> out_a) {
    run_auth_fold_int_bc<int64_t>(src_abc, A, B, C, eq_b, eq_c, out_a);
}

void cuda_auth_fold_i32_b(std::span<const int32_t> src_abc,
                          uint32_t A,
                          uint32_t B,
                          uint32_t C,
                          std::span<const ExtField> eq_b,
                          std::span<ExtField> out_ac) {
    if (A == 0U || B == 0U || C == 0U) return;
    const size_t bc = static_cast<size_t>(B) * static_cast<size_t>(C);
    ARCHZKP_CHECK(src_abc.size() == static_cast<size_t>(A) * bc);
    ARCHZKP_CHECK(eq_b.size() == B && out_ac.size() == static_cast<size_t>(A) * C);

    DeviceBuf<ExtField> d_eqb(B, "fold_b/eq_b");
    check_cuda(cudaMemcpy(d_eqb.get(), eq_b.data(), static_cast<size_t>(B) * sizeof(ExtField),
                          cudaMemcpyHostToDevice), "fold_b/H2D eq_b");

    const size_t slice_bytes = bc * sizeof(int32_t);
    const uint32_t a_step = std::max<uint32_t>(1U, static_cast<uint32_t>(kMaxChunkBytes / slice_bytes));
    const uint32_t a_alloc = std::min<uint32_t>(A, a_step);
    DeviceBuf<int32_t> d_src(static_cast<size_t>(a_alloc) * bc, "fold_b/src");
    DeviceBuf<ExtField> d_out(static_cast<size_t>(a_alloc) * C, "fold_b/out");

    constexpr unsigned kBlock = 256U;
    for (uint32_t a0 = 0U; a0 < A; a0 += a_alloc) {
        const uint32_t a_cnt = std::min<uint32_t>(a_alloc, A - a0);
        check_cuda(cudaMemcpy(d_src.get(), src_abc.data() + static_cast<size_t>(a0) * bc,
                              static_cast<size_t>(a_cnt) * slice_bytes, cudaMemcpyHostToDevice),
                   "fold_b/H2D src");
        const size_t total = static_cast<size_t>(a_cnt) * C;
        const unsigned grid = static_cast<unsigned>((total + kBlock - 1ULL) / kBlock);
        auth_fold_i32_b_kernel<<<grid, kBlock>>>(d_src.get(), a_cnt, B, C, d_eqb.get(), d_out.get());
        check_cuda(cudaGetLastError(), "fold_b/launch");
        check_cuda(cudaMemcpy(out_ac.data() + static_cast<size_t>(a0) * C, d_out.get(),
                              total * sizeof(ExtField), cudaMemcpyDeviceToHost),
                   "fold_b/D2H out");
    }
}

void cuda_auth_fold_i32_c(std::span<const int32_t> src_abc,
                          uint32_t A,
                          uint32_t B,
                          uint32_t C,
                          std::span<const ExtField> eq_c,
                          std::span<ExtField> out_ab) {
    if (A == 0U || B == 0U || C == 0U) return;
    const size_t ab_tot = static_cast<size_t>(A) * static_cast<size_t>(B);
    ARCHZKP_CHECK(src_abc.size() == ab_tot * C);
    ARCHZKP_CHECK(eq_c.size() == C && out_ab.size() == ab_tot);

    DeviceBuf<ExtField> d_eqc(C, "fold_c/eq_c");
    check_cuda(cudaMemcpy(d_eqc.get(), eq_c.data(), static_cast<size_t>(C) * sizeof(ExtField),
                          cudaMemcpyHostToDevice), "fold_c/H2D eq_c");

    const size_t row_bytes = static_cast<size_t>(C) * sizeof(int32_t);
    const size_t ab_step = std::max<size_t>(1ULL, kMaxChunkBytes / row_bytes);
    const size_t ab_alloc = std::min<size_t>(ab_tot, ab_step);
    DeviceBuf<int32_t> d_src(ab_alloc * C, "fold_c/src");
    DeviceBuf<ExtField> d_out(ab_alloc, "fold_c/out");

    constexpr unsigned kBlock = 256U;
    for (size_t ab0 = 0ULL; ab0 < ab_tot; ab0 += ab_alloc) {
        const size_t cnt = std::min<size_t>(ab_alloc, ab_tot - ab0);
        check_cuda(cudaMemcpy(d_src.get(), src_abc.data() + ab0 * C, cnt * row_bytes,
                              cudaMemcpyHostToDevice), "fold_c/H2D src");
        const unsigned grid = static_cast<unsigned>((cnt + kBlock - 1ULL) / kBlock);
        auth_fold_i32_c_kernel<<<grid, kBlock>>>(d_src.get(), cnt, C, d_eqc.get(), d_out.get());
        check_cuda(cudaGetLastError(), "fold_c/launch");
        check_cuda(cudaMemcpy(out_ab.data() + ab0, d_out.get(), cnt * sizeof(ExtField),
                              cudaMemcpyDeviceToHost), "fold_c/D2H out");
    }
}

void cuda_auth_fold_ext_b(std::span<const ExtField> src_ab,
                          uint32_t A,
                          uint32_t B,
                          std::span<const ExtField> eq_b,
                          std::span<ExtField> out_a) {
    if (A == 0U || B == 0U) return;
    ARCHZKP_CHECK(src_ab.size() == static_cast<size_t>(A) * B);
    ARCHZKP_CHECK(eq_b.size() == B && out_a.size() == A);

    DeviceBuf<ExtField> d_eqb(B, "fold_ext_b/eq_b");
    check_cuda(cudaMemcpy(d_eqb.get(), eq_b.data(), static_cast<size_t>(B) * sizeof(ExtField),
                          cudaMemcpyHostToDevice), "fold_ext_b/H2D eq_b");

    const size_t row_bytes = static_cast<size_t>(B) * sizeof(ExtField);
    const uint32_t a_step = std::max<uint32_t>(1U, static_cast<uint32_t>(kMaxChunkBytes / row_bytes));
    const uint32_t a_alloc = std::min<uint32_t>(A, a_step);
    DeviceBuf<ExtField> d_src(static_cast<size_t>(a_alloc) * B, "fold_ext_b/src");
    DeviceBuf<ExtField> d_out(a_alloc, "fold_ext_b/out");

    constexpr unsigned kBlock = 256U;
    for (uint32_t a0 = 0U; a0 < A; a0 += a_alloc) {
        const uint32_t a_cnt = std::min<uint32_t>(a_alloc, A - a0);
        check_cuda(cudaMemcpy(d_src.get(), src_ab.data() + static_cast<size_t>(a0) * B,
                              static_cast<size_t>(a_cnt) * row_bytes, cudaMemcpyHostToDevice),
                   "fold_ext_b/H2D src");
        const unsigned grid = (a_cnt + kBlock - 1U) / kBlock;
        auth_fold_ext_b_kernel<<<grid, kBlock>>>(d_src.get(), a_cnt, B, d_eqb.get(), d_out.get());
        check_cuda(cudaGetLastError(), "fold_ext_b/launch");
        check_cuda(cudaMemcpy(out_a.data() + a0, d_out.get(),
                              static_cast<size_t>(a_cnt) * sizeof(ExtField), cudaMemcpyDeviceToHost),
                   "fold_ext_b/D2H out");
    }
}

void cuda_sat_round_shift12_witness(std::span<const int64_t> acc_signed,
                                    std::span<Fp> y_lo_out,
                                    std::span<Fp> y_hi_out,
                                    std::span<Fp> r_out,
                                    std::span<Fp> s_out,
                                    std::span<Fp> d0_out,
                                    std::span<Fp> d1_out,
                                    std::span<Fp> d2_out) {
    const size_t n = acc_signed.size();
    if (n == 0ULL) return;
    ARCHZKP_CHECK(y_lo_out.size() == n && y_hi_out.size() == n && r_out.size() == n &&
                  s_out.size() == n && d0_out.size() == n && d1_out.size() == n && d2_out.size() == n);

    // 8 arrays * 8 bytes/elem = 64 bytes/elem -> cap chunk at 8M elements (~512 MiB)
    const size_t chunk = std::min<size_t>(n, 8ULL * 1024ULL * 1024ULL);
    DeviceBuf<int64_t> d_acc(chunk, "srs12/acc");
    DeviceBuf<Fp> d_ylo(chunk, "srs12/ylo");
    DeviceBuf<Fp> d_yhi(chunk, "srs12/yhi");
    DeviceBuf<Fp> d_r(chunk, "srs12/r");
    DeviceBuf<Fp> d_s(chunk, "srs12/s");
    DeviceBuf<Fp> d_d0(chunk, "srs12/d0");
    DeviceBuf<Fp> d_d1(chunk, "srs12/d1");
    DeviceBuf<Fp> d_d2(chunk, "srs12/d2");

    constexpr unsigned kBlock = 256U;
    for (size_t off = 0ULL; off < n; off += chunk) {
        const size_t cnt = std::min<size_t>(chunk, n - off);
        check_cuda(cudaMemcpy(d_acc.get(), acc_signed.data() + off, cnt * sizeof(int64_t),
                              cudaMemcpyHostToDevice), "srs12/H2D acc");
        const unsigned grid = static_cast<unsigned>((cnt + kBlock - 1ULL) / kBlock);
        sat_round_shift12_witness_kernel<<<grid, kBlock>>>(
            d_acc.get(), cnt, d_ylo.get(), d_yhi.get(), d_r.get(), d_s.get(), d_d0.get(), d_d1.get(), d_d2.get());
        check_cuda(cudaGetLastError(), "srs12/launch");
        check_cuda(cudaMemcpy(y_lo_out.data() + off, d_ylo.get(), cnt * sizeof(Fp), cudaMemcpyDeviceToHost), "srs12/D2H ylo");
        check_cuda(cudaMemcpy(y_hi_out.data() + off, d_yhi.get(), cnt * sizeof(Fp), cudaMemcpyDeviceToHost), "srs12/D2H yhi");
        check_cuda(cudaMemcpy(r_out.data() + off, d_r.get(), cnt * sizeof(Fp), cudaMemcpyDeviceToHost), "srs12/D2H r");
        check_cuda(cudaMemcpy(s_out.data() + off, d_s.get(), cnt * sizeof(Fp), cudaMemcpyDeviceToHost), "srs12/D2H s");
        check_cuda(cudaMemcpy(d0_out.data() + off, d_d0.get(), cnt * sizeof(Fp), cudaMemcpyDeviceToHost), "srs12/D2H d0");
        check_cuda(cudaMemcpy(d1_out.data() + off, d_d1.get(), cnt * sizeof(Fp), cudaMemcpyDeviceToHost), "srs12/D2H d1");
        check_cuda(cudaMemcpy(d2_out.data() + off, d_d2.get(), cnt * sizeof(Fp), cudaMemcpyDeviceToHost), "srs12/D2H d2");
    }
}

void cuda_accumulate_histogram_fp(std::span<const Fp> values,
                                  uint32_t num_bins,
                                  std::span<uint64_t> counts_in_out) {
    const size_t n = values.size();
    if (n == 0ULL) return;
    ARCHZKP_CHECK(num_bins > 0U && counts_in_out.size() == num_bins);

    static_assert(sizeof(unsigned long long) == sizeof(uint64_t), "uint64_t must match unsigned long long");
    DeviceBuf<unsigned long long> d_bins(num_bins, "hist/bins");
    DeviceBuf<uint32_t> d_oob(1, "hist/oob");
    check_cuda(cudaMemset(d_bins.get(), 0, static_cast<size_t>(num_bins) * sizeof(unsigned long long)), "hist/zero bins");
    check_cuda(cudaMemset(d_oob.get(), 0, sizeof(uint32_t)), "hist/zero oob");

    const size_t chunk = std::min<size_t>(n, 32ULL * 1024ULL * 1024ULL);  // 256 MiB
    DeviceBuf<Fp> d_vals(chunk, "hist/vals");

    constexpr unsigned kBlock = 256U;
    for (size_t off = 0ULL; off < n; off += chunk) {
        const size_t cnt = std::min<size_t>(chunk, n - off);
        check_cuda(cudaMemcpy(d_vals.get(), values.data() + off, cnt * sizeof(Fp),
                              cudaMemcpyHostToDevice), "hist/H2D vals");
        const unsigned grid = static_cast<unsigned>(std::min<size_t>((cnt + kBlock - 1ULL) / kBlock, 65535ULL));
        accumulate_histogram_fp_kernel<<<grid, kBlock>>>(
            d_vals.get(), cnt, num_bins, d_bins.get(), d_oob.get());
        check_cuda(cudaGetLastError(), "hist/launch");
    }

    uint32_t oob = 0U;
    check_cuda(cudaMemcpy(&oob, d_oob.get(), sizeof(uint32_t), cudaMemcpyDeviceToHost), "hist/D2H oob");
    if (oob != 0U) {
        throw std::runtime_error("CUDA histogram: witness value >= num_bins");
    }

    std::vector<uint64_t> delta(num_bins, 0ULL);
    check_cuda(cudaMemcpy(delta.data(), d_bins.get(),
                          static_cast<size_t>(num_bins) * sizeof(uint64_t), cudaMemcpyDeviceToHost),
               "hist/D2H bins");
    for (uint32_t b = 0U; b < num_bins; ++b) {
        counts_in_out[b] += delta[b];
    }
}

}  // namespace archzkp::cuda
