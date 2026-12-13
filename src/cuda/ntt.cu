#include "archzkp/ntt/ntt.hpp"

#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>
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

    DeviceBuf() noexcept = default;
    explicit DeviceBuf(size_t count, const char* what) {
        if (count > 0) {
            check_cuda(cudaMalloc(&ptr, count * sizeof(T)), what);
        }
    }
    ~DeviceBuf() noexcept {
        if (ptr != nullptr) {
            (void)cudaFree(ptr);
        }
    }
    DeviceBuf(const DeviceBuf&) = delete;
    DeviceBuf& operator=(const DeviceBuf&) = delete;
    DeviceBuf(DeviceBuf&& o) noexcept : ptr(o.ptr) { o.ptr = nullptr; }
    DeviceBuf& operator=(DeviceBuf&& o) noexcept {
        if (this != &o) {
            if (ptr != nullptr) (void)cudaFree(ptr);
            ptr = o.ptr;
            o.ptr = nullptr;
        }
        return *this;
    }
};

__device__ __forceinline__ Fp dev_mul_pow2_mod192(Fp x, uint32_t exp192) {
    return x.mul_pow2_mod192(exp192);
}

__device__ __forceinline__ ExtField dev_mul_pow2_mod192(const ExtField& x, uint32_t exp192) {
    return ExtField(x.c0.mul_pow2_mod192(exp192),
                    x.c1.mul_pow2_mod192(exp192),
                    x.c2.mul_pow2_mod192(exp192));
}

__device__ __forceinline__ Fp dev_mul_fp(Fp x, Fp s) { return x * s; }
__device__ __forceinline__ ExtField dev_mul_fp(const ExtField& x, Fp s) { return x * s; }

__device__ __forceinline__ uint32_t dev_bitrev(uint32_t x, uint32_t log_n) {
    return (log_n == 0U) ? 0U : (__brev(x) >> (32U - log_n));
}

__device__ __forceinline__ uint32_t dev_shift_exp192(uint32_t stage, uint32_t j, bool inverse) {
    const uint32_t base = inverse ? 153U : 39U;
    const uint32_t stride = 64U >> (stage + 1U);
    return (base * stride * j) % 192U;
}

// Single-block shared-memory fused NTT (1 block per NTT in batch, bit-shift twiddles for bottom 6 stages).
// Dynamic shared memory size must be N * sizeof(T).
template <typename T>
__global__ void smem_ntt_batch_kernel(T* __restrict__ data,
                                      const Fp* __restrict__ stage_twiddles,
                                      size_t batch,
                                      uint32_t n,
                                      uint32_t log_n,
                                      bool inverse,
                                      bool apply_scale,
                                      Fp inv_n) {
    extern __shared__ __align__(16) uint8_t smem_raw[];
    T* smem = reinterpret_cast<T*>(smem_raw);

    const uint32_t half_n = n >> 1U;
    for (size_t b = blockIdx.x; b < batch; b += gridDim.x) {
        T* row = data + b * static_cast<size_t>(n);

        // Coalesced global load into bit-reversed shared memory positions
        for (uint32_t i = threadIdx.x; i < n; i += blockDim.x) {
            smem[dev_bitrev(i, log_n)] = row[i];
        }
        __syncthreads();

        // Bottom 6 stages: shift-only twiddles (zero 64-bit multiplies)
        const uint32_t shift_stages = (log_n < 6U) ? log_n : 6U;
        for (uint32_t stage = 0U; stage < shift_stages; ++stage) {
            const uint32_t half = 1U << stage;
            const uint32_t mask = half - 1U;
            for (uint32_t bf = threadIdx.x; bf < half_n; bf += blockDim.x) {
                const uint32_t group = bf >> stage;
                const uint32_t j = bf & mask;
                const uint32_t idx0 = (group << (stage + 1U)) + j;
                const uint32_t idx1 = idx0 + half;
                const T u = smem[idx0];
                const T v = (stage == 0U)
                                ? smem[idx1]
                                : dev_mul_pow2_mod192(smem[idx1], dev_shift_exp192(stage, j, inverse));
                smem[idx0] = u + v;
                smem[idx1] = u - v;
            }
            __syncthreads();
        }

        // Remaining stages (len >= 128): L1/L2 cached stage twiddles
        for (uint32_t stage = 6U; stage < log_n; ++stage) {
            const uint32_t half = 1U << stage;
            const uint32_t mask = half - 1U;
            const Fp* tw = stage_twiddles + half;
            for (uint32_t bf = threadIdx.x; bf < half_n; bf += blockDim.x) {
                const uint32_t group = bf >> stage;
                const uint32_t j = bf & mask;
                const uint32_t idx0 = (group << (stage + 1U)) + j;
                const uint32_t idx1 = idx0 + half;
                const T u = smem[idx0];
                const T v = dev_mul_fp(smem[idx1], tw[j]);
                smem[idx0] = u + v;
                smem[idx1] = u - v;
            }
            __syncthreads();
        }

        // Coalesced global write back (+ optional 1/N inverse scaling)
        if (apply_scale) {
            for (uint32_t i = threadIdx.x; i < n; i += blockDim.x) {
                row[i] = dev_mul_fp(smem[i], inv_n);
            }
        } else {
            for (uint32_t i = threadIdx.x; i < n; i += blockDim.x) {
                row[i] = smem[i];
            }
        }
        __syncthreads();
    }
}

// Coalesced tiled transpose [batch, rows, cols] -> [batch, cols, rows].
// Optionally multiplies element (r, c) by twiddle omega_N^(r * c) using two L2-cached tables
// (lo_pow[e & 16383] * hi_pow[e >> 14]) or by scalar scale_val.
constexpr uint32_t kTileDim = 32;
constexpr uint32_t kBlockRows = 8;

template <typename T>
__global__ void batched_transpose_kernel(const T* __restrict__ in,
                                         T* __restrict__ out,
                                         size_t batch,
                                         size_t rows,
                                         size_t cols,
                                         bool apply_twiddle,
                                         const Fp* __restrict__ tw_lo,
                                         const Fp* __restrict__ tw_hi,
                                         uint32_t tw_lo_bits,
                                         Fp omega_fallback,
                                         bool apply_scale,
                                         Fp scale_val) {
    __shared__ T tile[kTileDim][kTileDim + 1];

    const size_t tiles_x = (cols + kTileDim - 1) / kTileDim;
    const size_t tiles_y = (rows + kTileDim - 1) / kTileDim;
    const size_t tiles_per_mat = tiles_x * tiles_y;
    const size_t total_tiles = batch * tiles_per_mat;
    const size_t mat_elems = rows * cols;
    const uint64_t lo_mask = (1ULL << tw_lo_bits) - 1ULL;
    const uint64_t max_table_exp = 1ULL << (2U * tw_lo_bits);

    for (size_t blk = blockIdx.x; blk < total_tiles; blk += gridDim.x) {
        const size_t b = blk / tiles_per_mat;
        const size_t rem = blk - b * tiles_per_mat;
        const size_t ty = rem / tiles_x;
        const size_t tx = rem - ty * tiles_x;

        const size_t x_in = tx * kTileDim + threadIdx.x;
        const size_t y_in_base = ty * kTileDim + threadIdx.y;
        const T* src_mat = in + b * mat_elems;
        T* dst_mat = out + b * mat_elems;

        for (uint32_t off = 0; off < kTileDim; off += kBlockRows) {
            const size_t r = y_in_base + off;
            if (r < rows && x_in < cols) {
                T val = src_mat[r * cols + x_in];
                if (apply_twiddle) {
                    const uint64_t e = static_cast<uint64_t>(r) * static_cast<uint64_t>(x_in);
                    Fp w;
                    if (e == 0ULL) {
                        w = Fp::one();
                    } else if (e < max_table_exp) {
                        w = tw_lo[e & lo_mask] * tw_hi[e >> tw_lo_bits];
                    } else {
                        w = omega_fallback.pow(e);
                    }
                    val = dev_mul_fp(val, w);
                }
                if (apply_scale) {
                    val = dev_mul_fp(val, scale_val);
                }
                tile[threadIdx.y + off][threadIdx.x] = val;
            }
        }
        __syncthreads();

        const size_t x_out = ty * kTileDim + threadIdx.x;
        const size_t y_out_base = tx * kTileDim + threadIdx.y;
        for (uint32_t off = 0; off < kTileDim; off += kBlockRows) {
            const size_t c = y_out_base + off;
            if (c < cols && x_out < rows) {
                dst_mat[c * rows + x_out] = tile[threadIdx.x][threadIdx.y + off];
            }
        }
        __syncthreads();
    }
}

// Coset scaling kernel: out[(row * rate_inv + c) * k_msg + i] = in[row * k_msg + i] * omega_{n_code}^(c * i)
template <typename T>
__global__ void coset_scale_kernel(const T* __restrict__ coeffs,
                                   T* __restrict__ out,
                                   const Fp* __restrict__ tw_lo,
                                   const Fp* __restrict__ tw_hi,
                                   uint32_t tw_lo_bits,
                                   Fp omega_n,
                                   size_t num_rows,
                                   size_t k_msg,
                                   uint32_t rate_inv) {
    const size_t total = num_rows * static_cast<size_t>(rate_inv) * k_msg;
    const uint64_t lo_mask = (1ULL << tw_lo_bits) - 1ULL;
    const uint64_t max_table_exp = 1ULL << (2U * tw_lo_bits);

    for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total;
         idx += static_cast<size_t>(gridDim.x) * blockDim.x) {
        const size_t i = idx % k_msg;
        const size_t job = idx / k_msg;
        const uint32_t c = static_cast<uint32_t>(job % rate_inv);
        const size_t row = job / rate_inv;

        T val = coeffs[row * k_msg + i];
        if (c != 0U && i != 0U) {
            const uint64_t e = static_cast<uint64_t>(c) * static_cast<uint64_t>(i);
            const Fp w = (e < max_table_exp)
                             ? (tw_lo[e & lo_mask] * tw_hi[e >> tw_lo_bits])
                             : omega_n.pow(e);
            val = dev_mul_fp(val, w);
        }
        out[idx] = val;
    }
}

// Helper: query device max opt-in shared memory once (C++11 thread-safe static init)
size_t get_max_optin_smem_bytes() {
    static const size_t cached = []() -> size_t {
        int dev = 0;
        if (cudaGetDevice(&dev) == cudaSuccess) {
            int optin = 0;
            if (cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) == cudaSuccess &&
                optin > 0) {
                return static_cast<size_t>(optin);
            }
            int def_smem = 49152;
            cudaDeviceGetAttribute(&def_smem, cudaDevAttrMaxSharedMemoryPerBlock, dev);
            return static_cast<size_t>(def_smem);
        }
        return size_t(49152);
    }();
    return cached;
}

template <typename T>
uint32_t max_smem_log_n() {
    const size_t max_smem = get_max_optin_smem_bytes();
    // Keep headroom so occupancy remains high (up to 128 KiB on H100 -> N=16384 for Fp, N=4096 for ExtField)
    const size_t budget = (max_smem >= 131072) ? 131072 : 49152;
    uint32_t log_n = 0;
    while ((1ULL << (log_n + 1U)) * sizeof(T) <= budget) {
        ++log_n;
    }
    return log_n;
}

// Build flat stage twiddle table of size N: [half .. 2*half-1] = omega_{2*half}^j for j in [0, half).
std::vector<Fp> build_stage_twiddles_host(uint32_t n, bool inverse) {
    std::vector<Fp> tbl(n, Fp::one());
    const uint32_t log_n = log2_exact_u64(n);
    for (uint32_t stage = 0; stage < log_n; ++stage) {
        const uint32_t half = 1U << stage;
        Fp w_step = primitive_root_of_unity(stage + 1U);
        if (inverse) {
            w_step = w_step.inv();
        }
        Fp w = Fp::one();
        for (uint32_t j = 0; j < half; ++j) {
            tbl[half + j] = w;
            w *= w_step;
        }
    }
    return tbl;
}

// Build compact two-table (lo, hi) power decomposition of omega^e for e < 2^(2 * lo_bits).
void build_two_table_pows_device(Fp omega, uint32_t lo_bits, DeviceBuf<Fp>& d_lo, DeviceBuf<Fp>& d_hi) {
    const size_t sz = 1ULL << lo_bits;
    std::vector<Fp> h_lo(sz);
    std::vector<Fp> h_hi(sz);

    Fp cur = Fp::one();
    for (size_t i = 0; i < sz; ++i) {
        h_lo[i] = cur;
        cur *= omega;
    }
    const Fp hi_step = cur;  // omega^(2^lo_bits)
    cur = Fp::one();
    for (size_t i = 0; i < sz; ++i) {
        h_hi[i] = cur;
        cur *= hi_step;
    }

    d_lo = DeviceBuf<Fp>(sz, "cudaMalloc tw_lo");
    d_hi = DeviceBuf<Fp>(sz, "cudaMalloc tw_hi");
    check_cuda(cudaMemcpy(d_lo.ptr, h_lo.data(), sz * sizeof(Fp), cudaMemcpyHostToDevice), "H2D tw_lo");
    check_cuda(cudaMemcpy(d_hi.ptr, h_hi.data(), sz * sizeof(Fp), cudaMemcpyHostToDevice), "H2D tw_hi");
}

template <typename T>
void launch_smem_ntt_batch(T* d_data, size_t batch, uint32_t n, bool inverse, bool apply_scale, Fp inv_n) {
    if (n <= 1U || batch == 0) {
        return;
    }
    const uint32_t log_n = log2_exact_u64(n);
    const size_t smem_bytes = static_cast<size_t>(n) * sizeof(T);

    // Prepare stage twiddles if log_n > 6 (stages 0..5 use register shift-twiddles!)
    DeviceBuf<Fp> d_tw;
    if (log_n > 6U) {
        const auto h_tw = build_stage_twiddles_host(n, inverse);
        d_tw = DeviceBuf<Fp>(h_tw.size(), "cudaMalloc stage_twiddles");
        check_cuda(cudaMemcpy(d_tw.ptr, h_tw.data(), h_tw.size() * sizeof(Fp), cudaMemcpyHostToDevice),
                   "H2D stage_twiddles");
    }

    if (smem_bytes > 49152) {
        check_cuda(cudaFuncSetAttribute(smem_ntt_batch_kernel<T>,
                                        cudaFuncAttributeMaxDynamicSharedMemorySize,
                                        static_cast<int>(smem_bytes)),
                   "cudaFuncSetAttribute smem_ntt_batch_kernel");
    }

    const uint32_t threads = std::min(std::max(n / 2U, 32U), 512U);
    const uint32_t grid = static_cast<uint32_t>(std::min<size_t>(batch, 1ULL << 20));
    smem_ntt_batch_kernel<T><<<grid, threads, smem_bytes>>>(
        d_data, d_tw.ptr, batch, n, log_n, inverse, apply_scale, inv_n);
    check_cuda(cudaGetLastError(), "smem_ntt_batch_kernel launch");

    if (d_tw.ptr != nullptr) {
        check_cuda(cudaDeviceSynchronize(), "sync before free stage_twiddles");
    }
}

template <typename T>
void launch_transpose(const T* d_in, T* d_out, size_t batch, size_t rows, size_t cols,
                      bool apply_twiddle, const Fp* d_tw_lo, const Fp* d_tw_hi,
                      uint32_t tw_lo_bits, Fp omega_fallback,
                      bool apply_scale, Fp scale_val) {
    const size_t tiles_x = (cols + kTileDim - 1) / kTileDim;
    const size_t tiles_y = (rows + kTileDim - 1) / kTileDim;
    const size_t total_tiles = batch * tiles_x * tiles_y;
    const uint32_t grid = static_cast<uint32_t>(std::min<size_t>(total_tiles, 1ULL << 20));
    const dim3 block(kTileDim, kBlockRows);
    batched_transpose_kernel<T><<<grid, block>>>(
        d_in, d_out, batch, rows, cols,
        apply_twiddle, d_tw_lo, d_tw_hi, tw_lo_bits, omega_fallback,
        apply_scale, scale_val);
    check_cuda(cudaGetLastError(), "batched_transpose_kernel launch");
}

// Recursive Four-Step CUDA NTT on device buffers `d_buf` (input/output) and `d_tmp` (scratch).
// Invariant: on return, the transformed result is ALWAYS in `d_buf` (swapping pointers to avoid memcpy).
template <typename T>
void four_step_ntt_device(T*& d_buf, T*& d_tmp, size_t batch, size_t n,
                          bool inverse, bool apply_scale) {
    if (n <= 1 || batch == 0) {
        return;
    }
    const uint32_t log_n = log2_exact_u64(static_cast<uint64_t>(n));
    const uint32_t smem_log = max_smem_log_n<T>();

    if (log_n <= smem_log) {
        const Fp inv_n = apply_scale ? Fp(static_cast<uint64_t>(n)).inv() : Fp::one();
        launch_smem_ntt_batch<T>(d_buf, batch, static_cast<uint32_t>(n), inverse, apply_scale, inv_n);
        return;
    }

    // Choose N1 <= 2^smem_log (favoring balanced sqrt(N) split for single Four-Step pass up to 2^27 on H100)
    const uint32_t log_n1 = std::min(smem_log, log_n / 2U);
    const size_t n1 = 1ULL << log_n1;
    const size_t n2 = n >> log_n1;

    // Step 1: Transpose [batch, N1, N2] -> [batch, N2, N1] (d_buf -> d_tmp)
    launch_transpose<T>(d_buf, d_tmp, batch, n1, n2,
                        false, nullptr, nullptr, 0U, Fp::one(),
                        false, Fp::one());

    // Step 2: Batch of (batch * N2) length-N1 NTTs in shared memory on d_tmp
    launch_smem_ntt_batch<T>(d_tmp, batch * n2, static_cast<uint32_t>(n1), inverse, false, Fp::one());

    // Step 3: Fused twiddle multiplication omega_N^(i2 * j1) + transpose [batch, N2, N1] -> [batch, N1, N2]
    Fp omega_n = primitive_root_of_unity(log_n);
    if (inverse) {
        omega_n = omega_n.inv();
    }
    const uint32_t lo_bits = std::min<uint32_t>((log_n + 1U) / 2U, 14U);
    {
        DeviceBuf<Fp> d_tw_lo, d_tw_hi;
        build_two_table_pows_device(omega_n, lo_bits, d_tw_lo, d_tw_hi);

        launch_transpose<T>(d_tmp, d_buf, batch, n2, n1,
                            true, d_tw_lo.ptr, d_tw_hi.ptr, lo_bits, omega_n,
                            false, Fp::one());
        check_cuda(cudaDeviceSynchronize(), "sync before free Four-Step twiddles");
    }

    // Step 4: Batch of (batch * N1) length-N2 NTTs on d_buf (recursive if N2 > 2^smem_log)
    four_step_ntt_device<T>(d_buf, d_tmp, batch * n1, n2, inverse, /*apply_scale=*/false);

    // Step 5: Final transpose [batch, N1, N2] -> [batch, N2, N1] (+ fused 1/N scale if inverse)
    const Fp inv_n = apply_scale ? Fp(static_cast<uint64_t>(n)).inv() : Fp::one();
    launch_transpose<T>(d_buf, d_tmp, batch, n1, n2,
                        false, nullptr, nullptr, 0U, Fp::one(),
                        apply_scale, inv_n);
    std::swap(d_buf, d_tmp);
}

template <typename T>
void cuda_ntt_impl(std::span<T> data, bool inverse) {
    const size_t n = data.size();
    if (!is_pow2_u64(static_cast<uint64_t>(n))) {
        throw std::invalid_argument("cuda_ntt: length must be a power of 2");
    }
    if (n <= 1) {
        return;
    }
    const uint32_t log_n = log2_exact_u64(static_cast<uint64_t>(n));
    if (log_n > GOLDILOCKS_TWO_ADICITY) {
        throw std::invalid_argument("cuda_ntt: length exceeds 2^32");
    }

    const size_t bytes = n * sizeof(T);
    const bool needs_scratch = (log_n > max_smem_log_n<T>());
    DeviceBuf<T> buf_owner(n, "cudaMalloc d_buf");
    DeviceBuf<T> tmp_owner(needs_scratch ? n : 0, "cudaMalloc d_tmp");
    T* d_buf = buf_owner.ptr;
    T* d_tmp = tmp_owner.ptr;

    check_cuda(cudaMemcpy(d_buf, data.data(), bytes, cudaMemcpyHostToDevice), "H2D ntt input");
    four_step_ntt_device<T>(d_buf, d_tmp, /*batch=*/1, n, inverse, /*apply_scale=*/inverse);
    check_cuda(cudaDeviceSynchronize(), "sync ntt");
    check_cuda(cudaMemcpy(data.data(), d_buf, bytes, cudaMemcpyDeviceToHost), "D2H ntt output");
}

template <typename T>
void cuda_rs_encode_rows_impl(std::span<const T> coeffs_row_major,
                              size_t num_rows,
                              size_t k_msg,
                              uint32_t rate_inv,
                              std::span<T> codewords_row_major_out) {
    if (k_msg == 0 || rate_inv == 0 ||
        !is_pow2_u64(static_cast<uint64_t>(k_msg)) ||
        !is_pow2_u64(static_cast<uint64_t>(rate_inv))) {
        throw std::invalid_argument("cuda_rs_encode_rows: k_msg and rate_inv must be powers of 2");
    }
    constexpr uint64_t kMaxDomain = 1ULL << GOLDILOCKS_TWO_ADICITY;
    const uint64_t k_msg_u64 = static_cast<uint64_t>(k_msg);
    const uint64_t rate_u64 = static_cast<uint64_t>(rate_inv);
    if (k_msg_u64 > kMaxDomain || rate_u64 > (kMaxDomain / k_msg_u64)) {
        throw std::invalid_argument("cuda_rs_encode_rows: k_msg * rate_inv exceeds 2^32");
    }
    const uint64_t n_code_u64 = k_msg_u64 * rate_u64;
    const size_t n_code = static_cast<size_t>(n_code_u64);
    if (coeffs_row_major.size() % k_msg != 0 || coeffs_row_major.size() / k_msg != num_rows) {
        throw std::invalid_argument("cuda_rs_encode_rows: coeffs_row_major size mismatch");
    }
    if (codewords_row_major_out.size() % n_code != 0 || codewords_row_major_out.size() / n_code != num_rows) {
        throw std::invalid_argument("cuda_rs_encode_rows: codewords_row_major_out size mismatch");
    }
    if (num_rows == 0) {
        return;
    }

    if (k_msg == 1) {
        for (size_t r = 0; r < num_rows; ++r) {
            const T c0 = coeffs_row_major[r];
            for (uint32_t c = 0; c < rate_inv; ++c) {
                codewords_row_major_out[r * n_code + c] = c0;
            }
        }
        return;
    }

    // Stream row chunks within a 4 GiB VRAM workspace cap so massive matrices never OOM.
    const size_t bytes_per_row_workspace = n_code * sizeof(T) * 2 + k_msg * sizeof(T);
    constexpr size_t kMaxWorkspaceBytes = 4ULL << 30;
    const size_t max_chunk_rows = std::max<size_t>(1, kMaxWorkspaceBytes / std::max<size_t>(1, bytes_per_row_workspace));
    const size_t chunk_cap = std::min(num_rows, max_chunk_rows);

    const uint32_t log_n_code = log2_exact_u64(n_code_u64);
    const Fp omega_n = primitive_root_of_unity(log_n_code);
    const uint32_t lo_bits = std::min<uint32_t>((log_n_code + 1U) / 2U, 14U);
    DeviceBuf<Fp> d_tw_lo, d_tw_hi;
    build_two_table_pows_device(omega_n, lo_bits, d_tw_lo, d_tw_hi);

    DeviceBuf<T> coeffs_owner(chunk_cap * k_msg, "cudaMalloc d_coeffs");
    DeviceBuf<T> buf_owner(chunk_cap * n_code, "cudaMalloc d_buf");
    DeviceBuf<T> tmp_owner(chunk_cap * n_code, "cudaMalloc d_tmp");

    for (size_t row_off = 0; row_off < num_rows; row_off += chunk_cap) {
        const size_t rows = std::min(chunk_cap, num_rows - row_off);
        const size_t total_elems = rows * n_code;
        T* d_buf = buf_owner.ptr;
        T* d_tmp = tmp_owner.ptr;

        check_cuda(cudaMemcpy(coeffs_owner.ptr,
                              coeffs_row_major.data() + row_off * k_msg,
                              rows * k_msg * sizeof(T),
                              cudaMemcpyHostToDevice),
                   "H2D rs coeffs");

        // 1. Coset-scale coefficients into [rows * rate_inv, k_msg]
        constexpr int kBlock = 256;
        const int grid = static_cast<int>(std::min<size_t>((total_elems + kBlock - 1) / kBlock, 1ULL << 20));
        coset_scale_kernel<T><<<grid, kBlock>>>(
            coeffs_owner.ptr, d_buf, d_tw_lo.ptr, d_tw_hi.ptr, lo_bits, omega_n, rows, k_msg, rate_inv);
        check_cuda(cudaGetLastError(), "coset_scale_kernel launch");

        // 2. Batched compact length-k_msg forward NTTs on d_buf (batch = rows * rate_inv)
        four_step_ntt_device<T>(d_buf, d_tmp, rows * static_cast<size_t>(rate_inv), k_msg,
                                /*inverse=*/false, /*apply_scale=*/false);

        // 3. Interleave cosets into canonical domain order:
        //    d_buf has shape [rows, rate_inv, k_msg] -> transpose each row to [k_msg, rate_inv]
        //    so output[row * n_code + q * rate_inv + c] = Y^(c)[q] = P_row(omega_{n_code}^(q * rate_inv + c)).
        if (rate_inv == 1U) {
            check_cuda(cudaDeviceSynchronize(), "sync rs_encode rate_inv=1");
            check_cuda(cudaMemcpy(codewords_row_major_out.data() + row_off * n_code,
                                  d_buf,
                                  total_elems * sizeof(T),
                                  cudaMemcpyDeviceToHost),
                       "D2H rs codewords rate_inv=1");
        } else {
            launch_transpose<T>(d_buf, d_tmp, rows, static_cast<size_t>(rate_inv), k_msg,
                                false, nullptr, nullptr, 0U, Fp::one(),
                                false, Fp::one());
            check_cuda(cudaDeviceSynchronize(), "sync rs_encode interleave");
            check_cuda(cudaMemcpy(codewords_row_major_out.data() + row_off * n_code,
                                  d_tmp,
                                  total_elems * sizeof(T),
                                  cudaMemcpyDeviceToHost),
                       "D2H rs codewords");
        }
    }
}

}  // namespace

void cuda_ntt_fp(std::span<Fp> data, bool inverse) {
    cuda_ntt_impl<Fp>(data, inverse);
}

void cuda_ntt_ext(std::span<ExtField> data, bool inverse) {
    cuda_ntt_impl<ExtField>(data, inverse);
}

void cuda_rs_encode_rows_fp(std::span<const Fp> coeffs_row_major,
                            size_t num_rows,
                            size_t k_msg,
                            uint32_t rate_inv,
                            std::span<Fp> codewords_row_major_out) {
    cuda_rs_encode_rows_impl<Fp>(coeffs_row_major, num_rows, k_msg, rate_inv, codewords_row_major_out);
}

void cuda_rs_encode_rows_ext(std::span<const ExtField> coeffs_row_major,
                             size_t num_rows,
                             size_t k_msg,
                             uint32_t rate_inv,
                             std::span<ExtField> codewords_row_major_out) {
    cuda_rs_encode_rows_impl<ExtField>(coeffs_row_major, num_rows, k_msg, rate_inv, codewords_row_major_out);
}

}  // namespace archzkp::cuda
