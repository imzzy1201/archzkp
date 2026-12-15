#include "archzkp/ntt/ntt.hpp"

#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <cstdint>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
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

__device__ __forceinline__ Fp dev_mul_fp(Fp x, Fp s) { return x * s; }
__device__ __forceinline__ ExtField dev_mul_fp(const ExtField& x, Fp s) { return x * s; }

__device__ __forceinline__ uint32_t dev_bitrev(uint32_t x, uint32_t log_n) {
    return (log_n == 0U) ? 0U : (__brev(x) >> (32U - log_n));
}

// Bank-conflict-free involutive XOR swizzle on 16-element (128B for Fp, 384B for ExtField) SMEM tiles.
// Guarantees 0 bank conflicts for sequential loads, power-of-2 radix strides, and bit-reversed reads for all log_n <= 15.
__device__ __forceinline__ uint32_t dev_swiz16(uint32_t idx) {
    return idx ^ (((idx >> 4U) ^ (idx >> 8U) ^ (idx >> 12U)) & 15U);
}

// Compile-time constant shift-only Goldilocks primitive 4th & 8th root multiplications (zero 64-bit muls, zero % 192!).
// Exact roots: omega_64 = 2^39 => W_4 = +2^48 (inv: -2^48), W_8^1 = -2^24 (inv: +2^72), W_8^3 = -2^72 (inv: +2^24).
__device__ __forceinline__ Fp dev_mul_2pow24_fp(Fp x) {
    return Fp::from_raw_unchecked(detail::reduce128_raw(x.v << 24U, x.v >> 40U));
}

__device__ __forceinline__ Fp dev_mul_2pow48_fp(Fp x) {
    return Fp::from_raw_unchecked(detail::reduce128_raw(x.v << 48U, x.v >> 16U));
}

__device__ __forceinline__ Fp dev_mul_2pow72_fp(Fp x) {
    return Fp::from_raw_unchecked(detail::reduce160_raw(0ULL, x.v << 8U, static_cast<uint32_t>(x.v >> 56U)));
}

template <bool Inverse>
__device__ __forceinline__ Fp dev_mul_w4(Fp x) {
    const Fp r = dev_mul_2pow48_fp(x);
    return Inverse ? (-r) : r;
}

template <bool Inverse>
__device__ __forceinline__ ExtField dev_mul_w4(const ExtField& x) {
    return ExtField(dev_mul_w4<Inverse>(x.c0), dev_mul_w4<Inverse>(x.c1), dev_mul_w4<Inverse>(x.c2));
}

template <bool Inverse>
__device__ __forceinline__ Fp dev_mul_w8_1(Fp x) {
    if constexpr (Inverse) {
        return dev_mul_2pow72_fp(x);
    } else {
        return -dev_mul_2pow24_fp(x);
    }
}

template <bool Inverse>
__device__ __forceinline__ Fp dev_mul_w8_3(Fp x) {
    if constexpr (Inverse) {
        return dev_mul_2pow24_fp(x);
    } else {
        return -dev_mul_2pow72_fp(x);
    }
}

struct FpCosetNttInput {
    const Fp* transposed;
    const Fp* tw_lo;
    const Fp* tw_hi;
    uint32_t active_len;
    uint32_t active_rows;
    uint32_t log_n2;
    uint32_t tw_lo_bits;
    uint32_t coset_start;
    uint32_t coset_count;
};

__device__ __forceinline__ Fp& dev_ext_limb(ExtField& x, uint32_t limb) {
    return limb == 0U ? x.c0 : (limb == 1U ? x.c1 : x.c2);
}

// Single-block shared-memory XOR-swizzled Radix-8 (Fp) / Radix-4 (ExtField) DIF NTT.
// Zero bank conflicts, zero dynamic % 192 shifts, 3x fewer __syncthreads() & SMEM passes for Fp (2x for ExtField).
// Dynamic shared memory size must be N * sizeof(T).
template <typename T, bool Inverse, typename Input>
__global__ __launch_bounds__(512)
void smem_ntt_batch_kernel(T* __restrict__ data,
                                      const Fp* __restrict__ stage_twiddles,
                                      const Fp* __restrict__ rad8_twiddles,
                                      size_t batch,
                                      uint32_t n,
                                      uint32_t log_n,
                                      bool apply_scale,
                                      Fp inv_n,
                                      Input input) {
    extern __shared__ __align__(16) uint8_t smem_raw[];
    T* smem = reinterpret_cast<T*>(smem_raw);
    constexpr bool kExtLimbs = std::is_same_v<Input, ExtField*>;

    for (size_t b = blockIdx.x; b < batch; b += gridDim.x) {
        T* row = nullptr;
        ExtField* ext_row = nullptr;
        uint32_t limb = 0;
        if constexpr (kExtLimbs) {
            ext_row = input + (b / 3) * n;
            limb = static_cast<uint32_t>(b % 3);
        } else {
            row = data + b * static_cast<size_t>(n);
        }

        if constexpr (std::is_same_v<Input, FpCosetNttInput>) {
            const size_t job = b >> input.log_n2;
            const size_t message = job / input.coset_count;
            const uint32_t c = input.coset_start + static_cast<uint32_t>(job - message * input.coset_count);
            const uint32_t n2_mask = (1U << input.log_n2) - 1U;
            const uint32_t j = static_cast<uint32_t>(b) & n2_mask;
            const uint32_t active = (input.active_len >> input.log_n2) + (j < (input.active_len & n2_mask));
            const Fp* src = input.transposed + (((message << input.log_n2) + j) * input.active_rows);
            const uint32_t lo_mask = (1U << input.tw_lo_bits) - 1U;
            for (uint32_t i = threadIdx.x; i < n; i += blockDim.x) {
                Fp val = Fp::zero();
                if (i < active) {
                    val = src[i];
                    const uint32_t e = c * ((i << input.log_n2) + j);
                    if (e != 0U) {
                        val *= input.tw_lo[e & lo_mask] * input.tw_hi[e >> input.tw_lo_bits];
                    }
                }
                smem[dev_swiz16(i)] = val;
            }
        } else if constexpr (kExtLimbs) {
            for (uint32_t i = threadIdx.x; i < n; i += blockDim.x) {
                smem[dev_swiz16(i)] = dev_ext_limb(ext_row[i], limb);
            }
        } else {
            for (uint32_t i = threadIdx.x; i < n; i += blockDim.x) {
                smem[dev_swiz16(i)] = row[i];
            }
        }
        __syncthreads();

        uint32_t rem = log_n;
        while (rem > 0U) {
            if constexpr (std::is_same_v<T, Fp>) {
                if (rem >= 3U && rem != 4U) {
                    const uint32_t m_bits = rem - 3U;
                    const uint32_t m = 1U << m_bits;
                    const uint32_t m_mask = m - 1U;
                    const uint32_t num_bf = n >> 3U;
                    for (uint32_t bf = threadIdx.x; bf < num_bf; bf += blockDim.x) {
                        const uint32_t group = bf >> m_bits;
                        const uint32_t j = bf & m_mask;
                        const uint32_t base = (group << rem) + j;

                        const Fp a0 = smem[dev_swiz16(base)];
                        const Fp a1 = smem[dev_swiz16(base + m)];
                        const Fp a2 = smem[dev_swiz16(base + 2U * m)];
                        const Fp a3 = smem[dev_swiz16(base + 3U * m)];
                        const Fp a4 = smem[dev_swiz16(base + 4U * m)];
                        const Fp a5 = smem[dev_swiz16(base + 5U * m)];
                        const Fp a6 = smem[dev_swiz16(base + 6U * m)];
                        const Fp a7 = smem[dev_swiz16(base + 7U * m)];

                        const Fp t0 = a0 + a4;
                        const Fp t4 = a0 - a4;
                        const Fp t1 = a1 + a5;
                        const Fp t5 = dev_mul_w8_1<Inverse>(a1 - a5);
                        const Fp t2 = a2 + a6;
                        const Fp t6 = dev_mul_w4<Inverse>(a2 - a6);
                        const Fp t3 = a3 + a7;
                        const Fp t7 = dev_mul_w8_3<Inverse>(a3 - a7);

                        const Fp u0 = t0 + t2;
                        const Fp u2 = t0 - t2;
                        const Fp u1 = t1 + t3;
                        const Fp u3 = dev_mul_w4<Inverse>(t1 - t3);
                        const Fp u4 = t4 + t6;
                        const Fp u6 = t4 - t6;
                        const Fp u5 = t5 + t7;
                        const Fp u7 = dev_mul_w4<Inverse>(t5 - t7);

                        Fp y0 = u0 + u1;
                        Fp y1 = u0 - u1;
                        Fp y2 = u2 + u3;
                        Fp y3 = u2 - u3;
                        Fp y4 = u4 + u5;
                        Fp y5 = u4 - u5;
                        Fp y6 = u6 + u7;
                        Fp y7 = u6 - u7;

                        if (m_bits > 0U) {
                            y1 = y1 * rad8_twiddles[(4U * m) + j];
                            y2 = y2 * rad8_twiddles[(2U * m) + j];
                            y3 = y3 * rad8_twiddles[(6U * m) + j];
                            y4 = y4 * rad8_twiddles[m + j];
                            y5 = y5 * rad8_twiddles[(5U * m) + j];
                            y6 = y6 * rad8_twiddles[(3U * m) + j];
                            y7 = y7 * rad8_twiddles[(7U * m) + j];
                        }

                        smem[dev_swiz16(base)] = y0;
                        smem[dev_swiz16(base + m)] = y1;
                        smem[dev_swiz16(base + 2U * m)] = y2;
                        smem[dev_swiz16(base + 3U * m)] = y3;
                        smem[dev_swiz16(base + 4U * m)] = y4;
                        smem[dev_swiz16(base + 5U * m)] = y5;
                        smem[dev_swiz16(base + 6U * m)] = y6;
                        smem[dev_swiz16(base + 7U * m)] = y7;
                    }
                    __syncthreads();
                    rem -= 3U;
                    continue;
                }
            }
            if (rem >= 2U) {
                const uint32_t m_bits = rem - 2U;
                const uint32_t m = 1U << m_bits;
                const uint32_t m_mask = m - 1U;
                const uint32_t num_bf = n >> 2U;
                for (uint32_t bf = threadIdx.x; bf < num_bf; bf += blockDim.x) {
                    const uint32_t group = bf >> m_bits;
                    const uint32_t j = bf & m_mask;
                    const uint32_t base = (group << rem) + j;

                    const T a0 = smem[dev_swiz16(base)];
                    const T a1 = smem[dev_swiz16(base + m)];
                    const T a2 = smem[dev_swiz16(base + 2U * m)];
                    const T a3 = smem[dev_swiz16(base + 3U * m)];

                    const T s0 = a0 + a2;
                    const T s2 = a0 - a2;
                    const T s1 = a1 + a3;
                    const T s3 = dev_mul_w4<Inverse>(a1 - a3);

                    T y0 = s0 + s1;
                    T y1 = s0 - s1;
                    T y2 = s2 + s3;
                    T y3 = s2 - s3;

                    if (m_bits > 0U) {
                        const Fp w1 = stage_twiddles[(2U * m) + j];
                        const Fp w2 = stage_twiddles[m + j];
                        const Fp w3 = w1 * w2;
                        y1 = dev_mul_fp(y1, w2);
                        y2 = dev_mul_fp(y2, w1);
                        y3 = dev_mul_fp(y3, w3);
                    }

                    smem[dev_swiz16(base)] = y0;
                    smem[dev_swiz16(base + m)] = y1;
                    smem[dev_swiz16(base + 2U * m)] = y2;
                    smem[dev_swiz16(base + 3U * m)] = y3;
                }
                __syncthreads();
                rem -= 2U;
            } else {
                // Final radix-2 pass (m == 1, zero twiddle multiplies!)
                const uint32_t num_bf = n >> 1U;
                for (uint32_t bf = threadIdx.x; bf < num_bf; bf += blockDim.x) {
                    const uint32_t base = bf << 1U;
                    const T a0 = smem[dev_swiz16(base)];
                    const T a1 = smem[dev_swiz16(base + 1U)];
                    smem[dev_swiz16(base)] = a0 + a1;
                    smem[dev_swiz16(base + 1U)] = a0 - a1;
                }
                __syncthreads();
                rem -= 1U;
            }
        }

        // Coalesced global write back reading bank-conflict-free bit-reversed XOR-swizzled SMEM
        if constexpr (kExtLimbs) {
            for (uint32_t i = threadIdx.x; i < n; i += blockDim.x) {
                dev_ext_limb(ext_row[i], limb) = smem[dev_swiz16(dev_bitrev(i, log_n))];
            }
        } else if (apply_scale) {
            for (uint32_t i = threadIdx.x; i < n; i += blockDim.x) {
                row[i] = dev_mul_fp(smem[dev_swiz16(dev_bitrev(i, log_n))], inv_n);
            }
        } else {
            for (uint32_t i = threadIdx.x; i < n; i += blockDim.x) {
                row[i] = smem[dev_swiz16(dev_bitrev(i, log_n))];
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

// Bank-conflict-free shared-memory transpose tile:
// - Fp: 8-byte elements with +1 padding (stride 33 * 8 B -> 0 conflicts per half-warp).
// - ExtField: SoA uint64_t t0/t1/t2[32][33] (0 bank conflicts and contiguous 64-bit SMEM accesses).
template <typename T>
struct SmemTransposeTile {
    T data[kTileDim][kTileDim + 1];

    __device__ __forceinline__ void store(uint32_t y, uint32_t x, const T& val) {
        data[y][x] = val;
    }
    __device__ __forceinline__ T load(uint32_t y, uint32_t x) const {
        return data[y][x];
    }
};

template <>
struct SmemTransposeTile<ExtField> {
    uint64_t t0[kTileDim][kTileDim + 1];
    uint64_t t1[kTileDim][kTileDim + 1];
    uint64_t t2[kTileDim][kTileDim + 1];

    __device__ __forceinline__ void store(uint32_t y, uint32_t x, const ExtField& val) {
        t0[y][x] = val.c0.v;
        t1[y][x] = val.c1.v;
        t2[y][x] = val.c2.v;
    }
    __device__ __forceinline__ ExtField load(uint32_t y, uint32_t x) const {
        return ExtField(Fp::from_raw_unchecked(t0[y][x]),
                        Fp::from_raw_unchecked(t1[y][x]),
                        Fp::from_raw_unchecked(t2[y][x]));
    }
};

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
    __shared__ SmemTransposeTile<T> tile;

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
                tile.store(threadIdx.y + off, threadIdx.x, val);
            }
        }
        __syncthreads();

        const size_t x_out = ty * kTileDim + threadIdx.x;
        const size_t y_out_base = tx * kTileDim + threadIdx.y;
        for (uint32_t off = 0; off < kTileDim; off += kBlockRows) {
            const size_t c = y_out_base + off;
            if (c < cols && x_out < rows) {
                dst_mat[c * rows + x_out] = tile.load(threadIdx.x, threadIdx.y + off);
            }
        }
        __syncthreads();
    }
}

// Trivial k_msg == 1 replicator: out[row * coset_count + gc] = (active_len > 0 ? coeffs[row] : 0).
template <typename T>
__global__ void replicate_k1_kernel(const T* __restrict__ coeffs,
                                    T* __restrict__ out,
                                    size_t num_rows,
                                    size_t active_len,
                                    uint32_t coset_count) {
    const size_t total = num_rows * static_cast<size_t>(coset_count);
    for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total;
         idx += static_cast<size_t>(gridDim.x) * blockDim.x) {
        const size_t row = idx / static_cast<size_t>(coset_count);
        out[idx] = (active_len > 0) ? coeffs[row] : T::zero();
    }
}

// Coset scaling kernel for a slice of cosets [coset_start .. coset_start + coset_count):
//   out[(row * coset_count + gc) * k_msg + i] = (i < active_len)
//       ? coeffs[row * k_msg + i] * omega_{n_code}^((coset_start + gc) * i) : 0
template <typename T>
__global__ void coset_scale_slice_kernel(const T* __restrict__ coeffs,
                                         T* __restrict__ out,
                                         const Fp* __restrict__ tw_lo,
                                         const Fp* __restrict__ tw_hi,
                                         uint32_t tw_lo_bits,
                                         Fp omega_n,
                                         size_t num_rows,
                                         size_t active_len,
                                         uint32_t log_k_msg,
                                         uint32_t coset_start,
                                         uint32_t coset_count) {
    const size_t k_msg = size_t(1) << log_k_msg;
    const size_t k_mask = k_msg - 1ULL;
    const size_t total = num_rows * static_cast<size_t>(coset_count) * k_msg;
    const uint64_t lo_mask = (1ULL << tw_lo_bits) - 1ULL;
    const uint64_t max_table_exp = 1ULL << (2U * tw_lo_bits);

    for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total;
         idx += static_cast<size_t>(gridDim.x) * blockDim.x) {
        const size_t i = idx & k_mask;
        T val = T::zero();
        if (i < active_len) {
            const size_t job = idx >> log_k_msg;
            const size_t row = job / static_cast<size_t>(coset_count);
            const uint32_t gc = static_cast<uint32_t>(job - row * static_cast<size_t>(coset_count));
            const uint32_t c = coset_start + gc;

            val = coeffs[(row << log_k_msg) + i];
            if (c != 0U && i != 0U) {
                const uint64_t e = static_cast<uint64_t>(c) * static_cast<uint64_t>(i);
                const Fp w = (e < max_table_exp)
                                 ? (tw_lo[e & lo_mask] * tw_hi[e >> tw_lo_bits])
                                 : omega_n.pow(e);
                val = dev_mul_fp(val, w);
            }
        }
        out[idx] = val;
    }
}

// Transpose the scaled coset inputs, or pack just the active coefficient rows
// once when the first shared-memory NTT applies scaling during its load.
template <typename T, bool TransposeOnly = false>
__global__ __launch_bounds__(kTileDim * kBlockRows)
void coset_scale_transpose_kernel(const T* __restrict__ coeffs,
                                             T* __restrict__ out,
                                             const Fp* __restrict__ tw_lo,
                                             const Fp* __restrict__ tw_hi,
                                             uint32_t tw_lo_bits,
                                             size_t num_rows,
                                             size_t active_len,
                                             size_t n1,
                                             size_t n2,
                                             uint32_t log_k_msg,
                                             uint32_t coset_start,
                                             uint32_t coset_count) {
    __shared__ SmemTransposeTile<T> tile;

    const size_t tiles_x = (n2 + kTileDim - 1) / kTileDim;
    const size_t tiles_y = (n1 + kTileDim - 1) / kTileDim;
    const size_t tiles_per_mat = tiles_x * tiles_y;
    const size_t batch = TransposeOnly ? num_rows : num_rows * static_cast<size_t>(coset_count);
    const size_t total_tiles = batch * tiles_per_mat;
    const size_t mat_elems = n1 * n2;
    const uint32_t lo_mask = (1U << tw_lo_bits) - 1U;

    for (size_t blk = blockIdx.x; blk < total_tiles; blk += gridDim.x) {
        const size_t b = blk / tiles_per_mat;
        const size_t rem = blk - b * tiles_per_mat;
        const size_t ty = rem / tiles_x;
        const size_t tx = rem - ty * tiles_x;

        const size_t row = TransposeOnly ? b : b / static_cast<size_t>(coset_count);
        const uint32_t gc = static_cast<uint32_t>(b - row * static_cast<size_t>(coset_count));
        const uint32_t c = coset_start + gc;

        T* dst_mat = out + b * mat_elems;
        const size_t x_out = ty * kTileDim + threadIdx.x;
        const size_t y_out_base = tx * kTileDim + threadIdx.y;

        // Fast zero-tail skip: if the first row of this 32x32 tile starts at/beyond active_len,
        // the entire tile is identically zero -> coalesced zero-store with zero reads & zero multiplies!
        if ((ty * kTileDim) * n2 >= active_len) {
            const T z = T::zero();
            for (uint32_t off = 0; off < kTileDim; off += kBlockRows) {
                const size_t col_o = y_out_base + off;
                if (col_o < n2 && x_out < n1) {
                    dst_mat[col_o * n1 + x_out] = z;
                }
            }
            continue;
        }

        const T* src_row = coeffs + (row << log_k_msg);
        const size_t x_in = tx * kTileDim + threadIdx.x;
        const size_t y_in_base = ty * kTileDim + threadIdx.y;

        for (uint32_t off = 0; off < kTileDim; off += kBlockRows) {
            const size_t r = y_in_base + off;
            if (r < n1 && x_in < n2) {
                const size_t i = r * n2 + x_in;
                T val = T::zero();
                if (i < active_len) {
                    val = src_row[i];
                    if constexpr (!TransposeOnly) {
                        if (c != 0U && i != 0U) {
                            const uint32_t e = c * static_cast<uint32_t>(i);
                            val = dev_mul_fp(val, tw_lo[e & lo_mask] * tw_hi[e >> tw_lo_bits]);
                        }
                    }
                }
                tile.store(threadIdx.y + off, threadIdx.x, val);
            }
        }
        __syncthreads();

        for (uint32_t off = 0; off < kTileDim; off += kBlockRows) {
            const size_t col_o = y_out_base + off;
            if (col_o < n2 && x_out < n1) {
                dst_mat[col_o * n1 + x_out] = tile.load(threadIdx.x, threadIdx.y + off);
            }
        }
        __syncthreads();
    }
}

// Coalesced SMEM-tiled coset interleave: [num_rows, rate_inv, k_msg] -> [num_rows, k_msg, rate_inv].
// Requires rate_inv <= kMaxRateInv (power of 2) and k_msg >= 32 (power of 2).
template <typename T, uint32_t kMaxRateInv>
__global__ void interleave_cosets_kernel(const T* __restrict__ in,
                                         T* __restrict__ out,
                                         size_t num_rows,
                                         uint32_t log_k_msg,
                                         uint32_t log_rate_inv) {
    __shared__ T smem[kMaxRateInv][33];

    const size_t k_msg = size_t(1) << log_k_msg;
    const uint32_t rate_inv = 1U << log_rate_inv;
    const uint32_t rate_mask = rate_inv - 1U;
    const size_t n_code = k_msg << log_rate_inv;
    const size_t tiles_per_row = k_msg >> 5U;
    const size_t total_tiles = num_rows * tiles_per_row;
    const uint32_t total_tile_elems = rate_inv << 5U;

    for (size_t blk = blockIdx.x; blk < total_tiles; blk += gridDim.x) {
        const size_t row = blk / tiles_per_row;
        const size_t k_tile = blk - row * tiles_per_row;
        const size_t k_base = k_tile << 5U;
        const T* row_in = in + row * n_code;
        T* row_out = out + row * n_code + (k_base << log_rate_inv);

        for (uint32_t idx = threadIdx.x; idx < total_tile_elems; idx += blockDim.x) {
            const uint32_t c = idx >> 5U;
            const uint32_t kl = idx & 31U;
            smem[c][kl] = row_in[(static_cast<size_t>(c) << log_k_msg) + k_base + kl];
        }
        __syncthreads();

        for (uint32_t idx = threadIdx.x; idx < total_tile_elems; idx += blockDim.x) {
            const uint32_t kl = idx >> log_rate_inv;
            const uint32_t c = idx & rate_mask;
            row_out[idx] = smem[c][kl];
        }
        __syncthreads();
    }
}

// Helper: query device max opt-in shared memory for a given CUDA device
size_t get_max_optin_smem_bytes_for_device(int dev) {
    int optin = 0;
    if (cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) == cudaSuccess &&
        optin > 0) {
        return static_cast<size_t>(optin);
    }
    int def_smem = 49152;
    (void)cudaDeviceGetAttribute(&def_smem, cudaDevAttrMaxSharedMemoryPerBlock, dev);
    return static_cast<size_t>(def_smem);
}

size_t get_max_optin_smem_bytes() {
    static const size_t cached = []() -> size_t {
        int dev = 0;
        if (cudaGetDevice(&dev) == cudaSuccess) {
            return get_max_optin_smem_bytes_for_device(dev);
        }
        return size_t(49152);
    }();
    return cached;
}

template <typename T>
size_t smem_ntt_budget_for_max_smem(size_t max_smem) noexcept {
    // On Hopper (sm_90a, max_smem >= 200 KiB), unlock 192 KiB (196,608 B) SMEM for ExtField
    // -> smem_log = 13 (N = 8192). A limb-wise second stage can use the Fp limit.
    // Fp keeps 128 KiB -> smem_log = 14 (N = 16384), 2-level fused NTT up to k_msg = 2^28.
    size_t budget = 49152;
    if constexpr (std::is_same_v<T, ExtField>) {
        if (max_smem >= 204800) {
            budget = 196608;
        } else if (max_smem >= 131072) {
            budget = 131072;
        }
    } else {
        if (max_smem >= 131072) {
            budget = 131072;
        }
    }
    return budget;
}

template <typename T>
uint32_t max_smem_log_n() {
    const size_t budget = smem_ntt_budget_for_max_smem<T>(get_max_optin_smem_bytes());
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

// Build flat Radix-8 DIF twiddle table of size N for Fp smem_ntt_batch_kernel:
// For each Radix-8 stage with rem >= 5 (m = 1 << (rem - 3) >= 4):
//   tbl[k * m + j] = omega_{8*m}^{k * j}  for k in [1..7], j in [0..m).
// Since m shrinks by 8x each stage, intervals [m, 8*m) are pairwise disjoint inside [0, N).
std::vector<Fp> build_rad8_twiddles_host(uint32_t n, bool inverse) {
    std::vector<Fp> tbl(n, Fp::one());
    uint32_t rem = log2_exact_u64(n);
    while (rem >= 5U) {
        const uint32_t m_bits = rem - 3U;
        const uint32_t m = 1U << m_bits;
        Fp w_step = primitive_root_of_unity(rem);
        if (inverse) {
            w_step = w_step.inv();
        }
        Fp w1 = Fp::one();
        for (uint32_t j = 0U; j < m; ++j) {
            const Fp w2 = w1 * w1;
            const Fp w3 = w1 * w2;
            const Fp w4 = w2 * w2;
            const Fp w5 = w1 * w4;
            const Fp w6 = w2 * w4;
            const Fp w7 = w3 * w4;
            tbl[m + j] = w1;
            tbl[(2U * m) + j] = w2;
            tbl[(3U * m) + j] = w3;
            tbl[(4U * m) + j] = w4;
            tbl[(5U * m) + j] = w5;
            tbl[(6U * m) + j] = w6;
            tbl[(7U * m) + j] = w7;
            w1 *= w_step;
        }
        rem -= 3U;
    }
    return tbl;
}

// Persistent per-device twiddle table cache (< 4 MiB total across all log_n; eliminates
// per-chunk cudaMalloc/H2D/cudaDeviceSynchronize/cudaFree overhead in Four-Step NTT & RS encode).
struct TwoTableDeviceEntry {
    const Fp* d_lo = nullptr;
    const Fp* d_hi = nullptr;
    uint32_t lo_bits = 0;
};

struct NttTwiddleCache {
    std::mutex mu;
    std::unordered_map<uint64_t, const Fp*> stage_tw;
    std::unordered_map<uint64_t, const Fp*> rad8_tw;
    std::unordered_map<uint64_t, TwoTableDeviceEntry> two_tbl;
    // Monotonic high-water mark per (dev, T, inverse) for cudaFuncAttributeMaxDynamicSharedMemorySize.
    std::unordered_map<uint64_t, size_t> max_smem_configured;
};

NttTwiddleCache& ntt_twiddle_cache() {
    // Intentionally immortal (process-lifetime device pointers, never cudaFree'd during static teardown).
    static NttTwiddleCache* inst = new NttTwiddleCache();
    return *inst;
}

int current_cuda_device_id() {
    int dev = 0;
    (void)cudaGetDevice(&dev);
    return dev;
}

const Fp* get_cached_stage_twiddles_device(uint32_t n, uint32_t log_n, bool inverse, cudaStream_t stream) {
    const int dev = current_cuda_device_id();
    const uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(dev)) << 16) |
                         (static_cast<uint64_t>(log_n) << 1) |
                         (inverse ? 1ULL : 0ULL);
    auto& cache = ntt_twiddle_cache();
    {
        std::lock_guard<std::mutex> lk(cache.mu);
        const auto it = cache.stage_tw.find(key);
        if (it != cache.stage_tw.end()) {
            return it->second;
        }
    }
    const auto h_tw = build_stage_twiddles_host(n, inverse);
    DeviceBuf<Fp> d_owner(h_tw.size(), "cudaMalloc cached stage_twiddles");
    check_cuda(cudaMemcpyAsync(d_owner.ptr, h_tw.data(), h_tw.size() * sizeof(Fp),
                               cudaMemcpyHostToDevice, stream),
               "H2D cached stage_twiddles");
    check_cuda(cudaStreamSynchronize(stream), "sync cached stage_twiddles");

    std::lock_guard<std::mutex> lk(cache.mu);
    const auto [it, inserted] = cache.stage_tw.emplace(key, d_owner.ptr);
    if (inserted) {
        d_owner.ptr = nullptr;  // Transferred to immortal per-device cache
    }
    return it->second;
}

const Fp* get_cached_rad8_twiddles_device(uint32_t n, uint32_t log_n, bool inverse, cudaStream_t stream) {
    const int dev = current_cuda_device_id();
    const uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(dev)) << 16) |
                         (static_cast<uint64_t>(log_n) << 1) |
                         (inverse ? 1ULL : 0ULL);
    auto& cache = ntt_twiddle_cache();
    {
        std::lock_guard<std::mutex> lk(cache.mu);
        const auto it = cache.rad8_tw.find(key);
        if (it != cache.rad8_tw.end()) {
            return it->second;
        }
    }
    const auto h_tw = build_rad8_twiddles_host(n, inverse);
    DeviceBuf<Fp> d_owner(h_tw.size(), "cudaMalloc cached rad8_twiddles");
    check_cuda(cudaMemcpyAsync(d_owner.ptr, h_tw.data(), h_tw.size() * sizeof(Fp),
                               cudaMemcpyHostToDevice, stream),
               "H2D cached rad8_twiddles");
    check_cuda(cudaStreamSynchronize(stream), "sync cached rad8_twiddles");

    std::lock_guard<std::mutex> lk(cache.mu);
    const auto [it, inserted] = cache.rad8_tw.emplace(key, d_owner.ptr);
    if (inserted) {
        d_owner.ptr = nullptr;  // Transferred to immortal per-device cache
    }
    return it->second;
}

TwoTableDeviceEntry get_cached_two_table_pows_device(uint32_t log_n, bool inverse, cudaStream_t stream) {
    const int dev = current_cuda_device_id();
    const uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(dev)) << 16) |
                         (static_cast<uint64_t>(log_n) << 1) |
                         (inverse ? 1ULL : 0ULL);
    auto& cache = ntt_twiddle_cache();
    {
        std::lock_guard<std::mutex> lk(cache.mu);
        const auto it = cache.two_tbl.find(key);
        if (it != cache.two_tbl.end()) {
            return it->second;
        }
    }
    Fp omega = primitive_root_of_unity(log_n);
    if (inverse) {
        omega = omega.inv();
    }
    const uint32_t lo_bits = std::min<uint32_t>((log_n + 1U) / 2U, 16U);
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

    DeviceBuf<Fp> d_lo_owner(sz, "cudaMalloc cached tw_lo");
    DeviceBuf<Fp> d_hi_owner(sz, "cudaMalloc cached tw_hi");
    check_cuda(cudaMemcpyAsync(d_lo_owner.ptr, h_lo.data(), sz * sizeof(Fp),
                               cudaMemcpyHostToDevice, stream),
               "H2D cached tw_lo");
    check_cuda(cudaMemcpyAsync(d_hi_owner.ptr, h_hi.data(), sz * sizeof(Fp),
                               cudaMemcpyHostToDevice, stream),
               "H2D cached tw_hi");
    check_cuda(cudaStreamSynchronize(stream), "sync cached two_table_pows");

    const TwoTableDeviceEntry entry{d_lo_owner.ptr, d_hi_owner.ptr, lo_bits};
    std::lock_guard<std::mutex> lk(cache.mu);
    const auto [it, inserted] = cache.two_tbl.emplace(key, entry);
    if (inserted) {
        d_lo_owner.ptr = nullptr;
        d_hi_owner.ptr = nullptr;
    }
    return it->second;
}

template <typename T, bool Inverse, typename Input>
void ensure_smem_ntt_attr_configured(size_t smem_bytes) {
    if (smem_bytes <= 49152) {
        return;
    }
    const int dev = current_cuda_device_id();
    constexpr uint64_t input_kind = std::is_same_v<Input, std::nullptr_t> ? 0ULL :
                                    (std::is_same_v<Input, FpCosetNttInput> ? 1ULL : 2ULL);
    const uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(dev)) << 4) | (input_kind << 2) |
                         (std::is_same_v<T, ExtField> ? 2ULL : 0ULL) |
                         (Inverse ? 1ULL : 0ULL);
    auto& cache = ntt_twiddle_cache();
    std::lock_guard<std::mutex> lk(cache.mu);
    auto& configured = cache.max_smem_configured[key];
    if (configured >= smem_bytes) {
        return;
    }
    const size_t budget = smem_ntt_budget_for_max_smem<T>(get_max_optin_smem_bytes_for_device(dev));
    const size_t target = std::max(smem_bytes, budget);
    check_cuda(cudaFuncSetAttribute(smem_ntt_batch_kernel<T, Inverse, Input>,
                                    cudaFuncAttributeMaxDynamicSharedMemorySize,
                                    static_cast<int>(target)),
               Inverse ? "cudaFuncSetAttribute smem_ntt_batch_kernel<true>"
                       : "cudaFuncSetAttribute smem_ntt_batch_kernel<false>");
    configured = target;
}

template <typename T, typename Input = std::nullptr_t>
void launch_smem_ntt_batch(T* d_data, size_t batch, uint32_t n, bool inverse,
                           bool apply_scale, Fp inv_n, cudaStream_t stream, Input input = nullptr) {
    if (n <= 1U || batch == 0) {
        return;
    }
    const uint32_t log_n = log2_exact_u64(n);
    const size_t smem_bytes = static_cast<size_t>(n) * sizeof(T);

    // Prepare cached stage & Radix-8 twiddles (final radix-8/4/2 stage uses compile-time shift-twiddles!)
    const Fp* d_tw = (log_n > 2U) ? get_cached_stage_twiddles_device(n, log_n, inverse, stream) : nullptr;
    const Fp* d_rad8_tw = (std::is_same_v<T, Fp> && log_n >= 5U)
                              ? get_cached_rad8_twiddles_device(n, log_n, inverse, stream)
                              : nullptr;

    // Radix-8 (Fp) uses n/8 butterflies; Radix-4 (ExtField) uses n/4 butterflies.
    const uint32_t target_threads = std::is_same_v<T, Fp> ? std::max(n / 8U, 32U) : std::max(n / 4U, 32U);
    const uint32_t threads = std::min(target_threads, 512U);
    const uint32_t grid = static_cast<uint32_t>(std::min<size_t>(batch, 1ULL << 20));

    if constexpr (std::is_same_v<Input, std::nullptr_t>) {
        if (inverse) {
            ensure_smem_ntt_attr_configured<T, true, Input>(smem_bytes);
            smem_ntt_batch_kernel<T, true, Input><<<grid, threads, smem_bytes, stream>>>(
                d_data, d_tw, d_rad8_tw, batch, n, log_n, apply_scale, inv_n, input);
            check_cuda(cudaGetLastError(), "smem_ntt_batch_kernel inverse launch");
            return;
        }
    }
    ensure_smem_ntt_attr_configured<T, false, Input>(smem_bytes);
    smem_ntt_batch_kernel<T, false, Input><<<grid, threads, smem_bytes, stream>>>(
        d_data, d_tw, d_rad8_tw, batch, n, log_n, apply_scale, inv_n, input);
    check_cuda(cudaGetLastError(), "smem_ntt_batch_kernel launch");
}

template <typename T>
void launch_transpose(const T* d_in, T* d_out, size_t batch, size_t rows, size_t cols,
                      bool apply_twiddle, const Fp* d_tw_lo, const Fp* d_tw_hi,
                      uint32_t tw_lo_bits, Fp omega_fallback,
                      bool apply_scale, Fp scale_val, cudaStream_t stream) {
    const size_t tiles_x = (cols + kTileDim - 1) / kTileDim;
    const size_t tiles_y = (rows + kTileDim - 1) / kTileDim;
    const size_t total_tiles = batch * tiles_x * tiles_y;
    const uint32_t grid = static_cast<uint32_t>(std::min<size_t>(total_tiles, 1ULL << 20));
    const dim3 block(kTileDim, kBlockRows);
    batched_transpose_kernel<T><<<grid, block, 0, stream>>>(
        d_in, d_out, batch, rows, cols,
        apply_twiddle, d_tw_lo, d_tw_hi, tw_lo_bits, omega_fallback,
        apply_scale, scale_val);
    check_cuda(cudaGetLastError(), "batched_transpose_kernel launch");
}

template <typename T>
void launch_interleave_cosets(const T* d_in, T* d_out, size_t num_rows,
                              size_t k_msg, uint32_t rate_inv, cudaStream_t stream) {
    if (rate_inv <= 8U && k_msg >= 32) {
        const uint32_t log_k = log2_exact_u64(static_cast<uint64_t>(k_msg));
        const uint32_t log_r = log2_exact_u64(static_cast<uint64_t>(rate_inv));
        const size_t total_tiles = num_rows * (k_msg >> 5U);
        const uint32_t grid = static_cast<uint32_t>(std::min<size_t>(total_tiles, 1ULL << 20));
        interleave_cosets_kernel<T, 8U><<<grid, 256, 0, stream>>>(d_in, d_out, num_rows, log_k, log_r);
        check_cuda(cudaGetLastError(), "interleave_cosets_kernel<8> launch");
        return;
    }
    if (rate_inv <= 32U && k_msg >= 32) {
        const uint32_t log_k = log2_exact_u64(static_cast<uint64_t>(k_msg));
        const uint32_t log_r = log2_exact_u64(static_cast<uint64_t>(rate_inv));
        const size_t total_tiles = num_rows * (k_msg >> 5U);
        const uint32_t grid = static_cast<uint32_t>(std::min<size_t>(total_tiles, 1ULL << 20));
        interleave_cosets_kernel<T, 32U><<<grid, 256, 0, stream>>>(d_in, d_out, num_rows, log_k, log_r);
        check_cuda(cudaGetLastError(), "interleave_cosets_kernel<32> launch");
        return;
    }
    launch_transpose<T>(d_in, d_out, num_rows, static_cast<size_t>(rate_inv), k_msg,
                        false, nullptr, nullptr, 0U, Fp::one(),
                        false, Fp::one(), stream);
}

uint32_t count_four_step_swaps(uint32_t log_n, uint32_t smem_log) noexcept {
    uint32_t swaps = 0U;
    while (log_n > smem_log) {
        const uint32_t log_n1 = std::min(smem_log, log_n / 2U);
        log_n -= log_n1;
        ++swaps;
    }
    return swaps;
}

// Recursive Four-Step CUDA NTT on device buffers `d_buf` (input/output) and `d_tmp` (scratch).
// Invariant: on return, the transformed result is ALWAYS in `d_buf` (swapping pointers to avoid memcpy).
template <typename T>
void four_step_ntt_device(T*& d_buf, T*& d_tmp, size_t batch, size_t n,
                          bool inverse, bool apply_scale, cudaStream_t stream) {
    if (n <= 1 || batch == 0) {
        return;
    }
    const uint32_t log_n = log2_exact_u64(static_cast<uint64_t>(n));
    const uint32_t smem_log = max_smem_log_n<T>();

    if (log_n <= smem_log) {
        const Fp inv_n = apply_scale ? Fp(static_cast<uint64_t>(n)).inv() : Fp::one();
        launch_smem_ntt_batch<T>(d_buf, batch, static_cast<uint32_t>(n), inverse, apply_scale, inv_n, stream);
        return;
    }

    // Choose N1 <= 2^smem_log (favoring balanced sqrt(N) split for single Four-Step pass up to 2^27 on H100)
    const uint32_t log_n1 = std::min(smem_log, log_n / 2U);
    const size_t n1 = 1ULL << log_n1;
    const size_t n2 = n >> log_n1;

    // Step 1: Transpose [batch, N1, N2] -> [batch, N2, N1] (d_buf -> d_tmp)
    launch_transpose<T>(d_buf, d_tmp, batch, n1, n2,
                        false, nullptr, nullptr, 0U, Fp::one(),
                        false, Fp::one(), stream);

    // Step 2: Batch of (batch * N2) length-N1 NTTs in shared memory on d_tmp
    launch_smem_ntt_batch<T>(d_tmp, batch * n2, static_cast<uint32_t>(n1), inverse, false, Fp::one(), stream);

    // Step 3: Fused twiddle multiplication omega_N^(i2 * j1) + transpose [batch, N2, N1] -> [batch, N1, N2]
    Fp omega_n = primitive_root_of_unity(log_n);
    if (inverse) {
        omega_n = omega_n.inv();
    }
    const TwoTableDeviceEntry tw = get_cached_two_table_pows_device(log_n, inverse, stream);
    launch_transpose<T>(d_tmp, d_buf, batch, n2, n1,
                        true, tw.d_lo, tw.d_hi, tw.lo_bits, omega_n,
                        false, Fp::one(), stream);

    // Step 4: Batch of (batch * N1) length-N2 NTTs on d_buf (recursive if N2 > 2^smem_log)
    four_step_ntt_device<T>(d_buf, d_tmp, batch * n1, n2, inverse, /*apply_scale=*/false, stream);

    // Step 5: Final transpose [batch, N1, N2] -> [batch, N2, N1] (+ fused 1/N scale if inverse)
    const Fp inv_n = apply_scale ? Fp(static_cast<uint64_t>(n)).inv() : Fp::one();
    launch_transpose<T>(d_buf, d_tmp, batch, n1, n2,
                        false, nullptr, nullptr, 0U, Fp::one(),
                        apply_scale, inv_n, stream);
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
    four_step_ntt_device<T>(d_buf, d_tmp, /*batch=*/1, n, inverse, /*apply_scale=*/inverse, nullptr);
    check_cuda(cudaDeviceSynchronize(), "sync ntt");
    check_cuda(cudaMemcpy(data.data(), d_buf, bytes, cudaMemcpyDeviceToHost), "D2H ntt output");
}

template <typename T>
void cuda_rs_encode_cosets_device_impl(const T* d_coeffs,
                                       size_t num_rows,
                                       size_t k_msg,
                                       uint32_t rate_inv,
                                       uint32_t coset_start,
                                       uint32_t coset_count,
                                       T* d_coset_cw,
                                       T* d_scratch,
                                       cudaStream_t stream,
                                       size_t active_len = SIZE_MAX) {
    if (k_msg == 0 || rate_inv == 0 ||
        !is_pow2_u64(static_cast<uint64_t>(k_msg)) ||
        !is_pow2_u64(static_cast<uint64_t>(rate_inv))) {
        throw std::invalid_argument("cuda_rs_encode_cosets_device: k_msg and rate_inv must be powers of 2");
    }
    if (coset_count == 0U || coset_start > rate_inv || coset_count > (rate_inv - coset_start)) {
        throw std::invalid_argument("cuda_rs_encode_cosets_device: invalid coset slice");
    }
    constexpr uint64_t kMaxDomain = 1ULL << GOLDILOCKS_TWO_ADICITY;
    const uint64_t k_msg_u64 = static_cast<uint64_t>(k_msg);
    const uint64_t rate_u64 = static_cast<uint64_t>(rate_inv);
    if (k_msg_u64 > kMaxDomain || rate_u64 > (kMaxDomain / k_msg_u64)) {
        throw std::invalid_argument("cuda_rs_encode_cosets_device: k_msg * rate_inv exceeds 2^32");
    }
    if (num_rows == 0) {
        return;
    }
    ARCHZKP_CHECK(d_coeffs != nullptr && d_coset_cw != nullptr);

    const size_t eff_active = std::min(active_len, k_msg);
    const size_t total_elems = num_rows * static_cast<size_t>(coset_count) * k_msg;
    if (k_msg == 1) {
        constexpr int kBlock = 256;
        const int grid = static_cast<int>(std::min<size_t>((total_elems + kBlock - 1) / kBlock, 1ULL << 20));
        replicate_k1_kernel<T><<<grid, kBlock, 0, stream>>>(d_coeffs, d_coset_cw, num_rows, eff_active, coset_count);
        check_cuda(cudaGetLastError(), "replicate_k1_kernel launch");
        return;
    }

    const uint32_t log_k = log2_exact_u64(k_msg_u64);
    const uint32_t log_n_code = log2_exact_u64(k_msg_u64 * rate_u64);
    const uint32_t smem_log = max_smem_log_n<T>();
    const uint32_t swaps = count_four_step_swaps(log_k, smem_log);
    const bool needs_scratch = (swaps > 0U);

    DeviceBuf<T> local_scratch;
    T* work_scratch = d_scratch;
    if (needs_scratch && work_scratch == nullptr) {
        local_scratch = DeviceBuf<T>(total_elems, "cudaMalloc local_rs_coset_scratch");
        work_scratch = local_scratch.ptr;
    }

    // Choose starting (d_buf, d_tmp) so that after `swaps` pointer swaps in four_step_ntt_device,
    // the transformed result lands DIRECTLY in d_coset_cw with zero D2D copy!
    T* d_buf = ((swaps & 1U) == 0U) ? d_coset_cw : work_scratch;
    T* d_tmp = ((swaps & 1U) == 0U) ? work_scratch : d_coset_cw;

    const Fp omega_n = primitive_root_of_unity(log_n_code);
    const TwoTableDeviceEntry tw = get_cached_two_table_pows_device(log_n_code, /*inverse=*/false, stream);
    constexpr int kBlock = 256;
    const int grid = static_cast<int>(std::min<size_t>((total_elems + kBlock - 1) / kBlock, 1ULL << 20));
    coset_scale_slice_kernel<T><<<grid, kBlock, 0, stream>>>(
        d_coeffs, d_buf, tw.d_lo, tw.d_hi, tw.lo_bits, omega_n, num_rows, eff_active, log_k, coset_start, coset_count);
    check_cuda(cudaGetLastError(), "coset_scale_slice_kernel launch");

    four_step_ntt_device<T>(d_buf, d_tmp, num_rows * static_cast<size_t>(coset_count), k_msg,
                            /*inverse=*/false, /*apply_scale=*/false, stream);
    ARCHZKP_CHECK(d_buf == d_coset_cw);

    if (local_scratch.ptr != nullptr) {
        check_cuda(cudaStreamSynchronize(stream), "sync before free local_rs_coset_scratch");
    }
}

template <typename T>
void cuda_rs_encode_cosets_device_fused_impl(const T* d_coeffs,
                                             size_t num_rows,
                                             size_t active_len,
                                             size_t k_msg,
                                             uint32_t rate_inv,
                                             uint32_t coset_start,
                                             uint32_t coset_count,
                                             T* d_coset_cw,
                                             T* d_scratch,
                                             bool skip_final_transpose,
                                             uint32_t& out_log_n1,
                                             uint32_t& out_log_n2,
                                             cudaStream_t stream) {
    if (k_msg == 0 || rate_inv == 0 ||
        !is_pow2_u64(static_cast<uint64_t>(k_msg)) ||
        !is_pow2_u64(static_cast<uint64_t>(rate_inv))) {
        throw std::invalid_argument("cuda_rs_encode_cosets_device_fused: k_msg and rate_inv must be powers of 2");
    }
    if (coset_count == 0U || coset_start > rate_inv || coset_count > (rate_inv - coset_start)) {
        throw std::invalid_argument("cuda_rs_encode_cosets_device_fused: invalid coset slice");
    }
    const uint32_t log_k = log2_exact_u64(static_cast<uint64_t>(k_msg));
    out_log_n1 = 0U;
    out_log_n2 = log_k;
    if (num_rows == 0) {
        return;
    }
    // Coset exponents are below the domain size, which the two tables cover.
    constexpr uint64_t kMaxDomain = 1ULL << GOLDILOCKS_TWO_ADICITY;
    if (k_msg > kMaxDomain / rate_inv) {
        throw std::invalid_argument("cuda_rs_encode_cosets_device_fused: k_msg * rate_inv exceeds 2^32");
    }

    const uint32_t smem_log = max_smem_log_n<T>();
    const uint32_t second_smem_log = std::is_same_v<T, ExtField> ? max_smem_log_n<Fp>() : smem_log;
    // The long second stage of ExtField transforms can use one Fp NTT per limb.
    if (d_scratch != nullptr && log_k > smem_log && log_k <= smem_log + second_smem_log) {
        const uint32_t log_n1 = std::min(smem_log, log_k / 2U);
        const uint32_t log_n2 = log_k - log_n1;
        const size_t n1 = size_t(1) << log_n1;
        const size_t n2 = size_t(1) << log_n2;
        const size_t batch = num_rows * static_cast<size_t>(coset_count);
        const size_t eff_active = std::min(active_len, k_msg);

        const uint32_t log_n_code = log_k + log2_exact_u64(rate_inv);
        const TwoTableDeviceEntry tw_n = get_cached_two_table_pows_device(log_n_code, /*inverse=*/false, stream);

        T* d_step1_out = skip_final_transpose ? d_scratch : d_coset_cw;
        T* d_step3_out = skip_final_transpose ? d_coset_cw : d_scratch;

        // For multiple cosets or a substantial zero tail, transpose active Fp
        // coefficients once into the otherwise idle second-stage buffer.
        const bool pack_active = std::is_same_v<T, Fp> &&
                                 (coset_count > 1U || eff_active <= 3 * k_msg / 4);
        const size_t transpose_rows = pack_active ? (eff_active + n2 - 1) / n2 : n1;
        const size_t tiles_x = (n2 + kTileDim - 1) / kTileDim;
        const size_t tiles_y = (transpose_rows + kTileDim - 1) / kTileDim;
        const size_t total_tiles = (pack_active ? num_rows : batch) * tiles_x * tiles_y;
        const uint32_t grid = static_cast<uint32_t>(std::min<size_t>(total_tiles, 1ULL << 20));
        const dim3 block(kTileDim, kBlockRows);

        if constexpr (std::is_same_v<T, Fp>) {
            if (pack_active) {
                if (grid != 0U) {
                    coset_scale_transpose_kernel<Fp, true><<<grid, block, 0, stream>>>(
                        d_coeffs, d_step3_out, nullptr, nullptr, 0U,
                        num_rows, eff_active, transpose_rows, n2, log_k, 0U, 1U);
                    check_cuda(cudaGetLastError(), "active coefficient transpose launch");
                }
                const FpCosetNttInput input{d_step3_out, tw_n.d_lo, tw_n.d_hi, static_cast<uint32_t>(eff_active),
                                            static_cast<uint32_t>(transpose_rows), log_n2, tw_n.lo_bits,
                                            coset_start, coset_count};
                launch_smem_ntt_batch<Fp>(d_step1_out, batch * n2, static_cast<uint32_t>(n1),
                                           false, false, Fp::one(), stream, input);
            }
        }
        if (!pack_active) {
            coset_scale_transpose_kernel<T><<<grid, block, 0, stream>>>(
                d_coeffs, d_step1_out, tw_n.d_lo, tw_n.d_hi, tw_n.lo_bits,
                num_rows, eff_active, n1, n2, log_k, coset_start, coset_count);
            check_cuda(cudaGetLastError(), "coset_scale_transpose_kernel launch");
            launch_smem_ntt_batch<T>(d_step1_out, batch * n2, static_cast<uint32_t>(n1),
                                      false, false, Fp::one(), stream);
        }

        // Twiddle multiply + transpose [N2, N1] -> [N1, N2].
        const Fp omega_k = primitive_root_of_unity(log_k);
        const TwoTableDeviceEntry tw_k = get_cached_two_table_pows_device(log_k, /*inverse=*/false, stream);
        launch_transpose<T>(d_step1_out, d_step3_out, batch, n2, n1,
                            true, tw_k.d_lo, tw_k.d_hi, tw_k.lo_bits, omega_k,
                            false, Fp::one(), stream);

        if (log_n2 <= smem_log) {
            launch_smem_ntt_batch<T>(d_step3_out, batch * n1, static_cast<uint32_t>(n2),
                                      false, false, Fp::one(), stream);
        } else if constexpr (std::is_same_v<T, ExtField>) {
            // Each CTA reads and writes only its own limb of a length-N2 row.
            launch_smem_ntt_batch<Fp>(nullptr, batch * n1 * 3, static_cast<uint32_t>(n2),
                                       false, false, Fp::one(), stream, d_step3_out);
        }

        if (skip_final_transpose) {
            // The leaf hasher maps [k1, k2] to q = (k2 << log_n1) | k1.
            out_log_n1 = log_n1;
            out_log_n2 = log_n2;
            return;
        }

        launch_transpose<T>(d_step3_out, d_coset_cw, batch, n1, n2,
                            false, nullptr, nullptr, 0U, Fp::one(),
                            false, Fp::one(), stream);
        return;
    }

    cuda_rs_encode_cosets_device_impl<T>(
        d_coeffs, num_rows, k_msg, rate_inv, coset_start, coset_count, d_coset_cw, d_scratch, stream, active_len);
}

template <typename T>
void cuda_rs_encode_rows_device_impl(const T* d_coeffs,
                                     size_t num_rows,
                                     size_t k_msg,
                                     uint32_t rate_inv,
                                     T* d_cw,
                                     T* d_scratch,
                                     cudaStream_t stream) {
    if (k_msg == 0 || rate_inv == 0 ||
        !is_pow2_u64(static_cast<uint64_t>(k_msg)) ||
        !is_pow2_u64(static_cast<uint64_t>(rate_inv))) {
        throw std::invalid_argument("cuda_rs_encode_rows_device: k_msg and rate_inv must be powers of 2");
    }
    constexpr uint64_t kMaxDomain = 1ULL << GOLDILOCKS_TWO_ADICITY;
    const uint64_t k_msg_u64 = static_cast<uint64_t>(k_msg);
    const uint64_t rate_u64 = static_cast<uint64_t>(rate_inv);
    if (k_msg_u64 > kMaxDomain || rate_u64 > (kMaxDomain / k_msg_u64)) {
        throw std::invalid_argument("cuda_rs_encode_rows_device: k_msg * rate_inv exceeds 2^32");
    }
    if (num_rows == 0) {
        return;
    }
    ARCHZKP_CHECK(d_coeffs != nullptr && d_cw != nullptr);

    const size_t n_code = static_cast<size_t>(k_msg_u64 * rate_u64);
    const size_t total_elems = num_rows * n_code;

    if (k_msg == 1) {
        constexpr int kBlock = 256;
        const int grid = static_cast<int>(std::min<size_t>((total_elems + kBlock - 1) / kBlock, 1ULL << 20));
        replicate_k1_kernel<T><<<grid, kBlock, 0, stream>>>(d_coeffs, d_cw, num_rows, k_msg, rate_inv);
        check_cuda(cudaGetLastError(), "replicate_k1_kernel launch");
        return;
    }

    if (rate_inv == 1U) {
        cuda_rs_encode_cosets_device_impl<T>(d_coeffs, num_rows, k_msg, 1U, 0U, 1U, d_cw, d_scratch, stream);
        return;
    }

    const uint32_t log_k = log2_exact_u64(k_msg_u64);
    const uint32_t log_n_code = log2_exact_u64(k_msg_u64 * rate_u64);
    const uint32_t smem_log = max_smem_log_n<T>();
    const uint32_t swaps = count_four_step_swaps(log_k, smem_log);

    DeviceBuf<T> local_scratch;
    T* work_scratch = d_scratch;
    if (work_scratch == nullptr) {
        local_scratch = DeviceBuf<T>(total_elems, "cudaMalloc local_rs_rows_scratch");
        work_scratch = local_scratch.ptr;
    }

    // Arrange starting buffers so NTT finishes in work_scratch, then interleave writes DIRECTLY to d_cw!
    T* d_buf = ((swaps & 1U) == 0U) ? work_scratch : d_cw;
    T* d_tmp = ((swaps & 1U) == 0U) ? d_cw : work_scratch;

    const Fp omega_n = primitive_root_of_unity(log_n_code);
    const TwoTableDeviceEntry tw = get_cached_two_table_pows_device(log_n_code, /*inverse=*/false, stream);
    constexpr int kBlock = 256;
    const int grid = static_cast<int>(std::min<size_t>((total_elems + kBlock - 1) / kBlock, 1ULL << 20));
    coset_scale_slice_kernel<T><<<grid, kBlock, 0, stream>>>(
        d_coeffs, d_buf, tw.d_lo, tw.d_hi, tw.lo_bits, omega_n, num_rows, k_msg, log_k, 0U, rate_inv);
    check_cuda(cudaGetLastError(), "coset_scale_slice_kernel launch");

    four_step_ntt_device<T>(d_buf, d_tmp, num_rows * static_cast<size_t>(rate_inv), k_msg,
                            /*inverse=*/false, /*apply_scale=*/false, stream);
    ARCHZKP_CHECK(d_buf == work_scratch);

    launch_interleave_cosets<T>(work_scratch, d_cw, num_rows, k_msg, rate_inv, stream);

    if (local_scratch.ptr != nullptr) {
        check_cuda(cudaStreamSynchronize(stream), "sync before free local_rs_rows_scratch");
    }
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

    DeviceBuf<T> coeffs_owner(chunk_cap * k_msg, "cudaMalloc d_coeffs");
    DeviceBuf<T> cw_owner(chunk_cap * n_code, "cudaMalloc d_cw");
    DeviceBuf<T> scratch_owner(chunk_cap * n_code, "cudaMalloc d_scratch");

    for (size_t row_off = 0; row_off < num_rows; row_off += chunk_cap) {
        const size_t rows = std::min(chunk_cap, num_rows - row_off);
        const size_t total_elems = rows * n_code;

        check_cuda(cudaMemcpy(coeffs_owner.ptr,
                              coeffs_row_major.data() + row_off * k_msg,
                              rows * k_msg * sizeof(T),
                              cudaMemcpyHostToDevice),
                   "H2D rs coeffs");

        cuda_rs_encode_rows_device_impl<T>(
            coeffs_owner.ptr, rows, k_msg, rate_inv, cw_owner.ptr, scratch_owner.ptr, nullptr);

        check_cuda(cudaDeviceSynchronize(), "sync rs_encode chunk");
        check_cuda(cudaMemcpy(codewords_row_major_out.data() + row_off * n_code,
                              cw_owner.ptr,
                              total_elems * sizeof(T),
                              cudaMemcpyDeviceToHost),
                   "D2H rs codewords");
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

void cuda_rs_encode_rows_device_fp(const Fp* d_coeffs,
                                   size_t num_rows,
                                   size_t k_msg,
                                   uint32_t rate_inv,
                                   Fp* d_cw,
                                   Fp* d_scratch,
                                   void* cuda_stream) {
    cuda_rs_encode_rows_device_impl<Fp>(
        d_coeffs, num_rows, k_msg, rate_inv, d_cw, d_scratch, static_cast<cudaStream_t>(cuda_stream));
}

void cuda_rs_encode_rows_device_ext(const ExtField* d_coeffs,
                                    size_t num_rows,
                                    size_t k_msg,
                                    uint32_t rate_inv,
                                    ExtField* d_cw,
                                    ExtField* d_scratch,
                                    void* cuda_stream) {
    cuda_rs_encode_rows_device_impl<ExtField>(
        d_coeffs, num_rows, k_msg, rate_inv, d_cw, d_scratch, static_cast<cudaStream_t>(cuda_stream));
}

void cuda_rs_encode_cosets_device_fp(const Fp* d_coeffs,
                                     size_t num_rows,
                                     size_t k_msg,
                                     uint32_t rate_inv,
                                     uint32_t coset_start,
                                     uint32_t coset_count,
                                     Fp* d_coset_cw,
                                     Fp* d_scratch,
                                     void* cuda_stream) {
    cuda_rs_encode_cosets_device_impl<Fp>(
        d_coeffs, num_rows, k_msg, rate_inv, coset_start, coset_count,
        d_coset_cw, d_scratch, static_cast<cudaStream_t>(cuda_stream));
}

void cuda_rs_encode_cosets_device_ext(const ExtField* d_coeffs,
                                      size_t num_rows,
                                      size_t k_msg,
                                      uint32_t rate_inv,
                                      uint32_t coset_start,
                                      uint32_t coset_count,
                                      ExtField* d_coset_cw,
                                      ExtField* d_scratch,
                                      void* cuda_stream) {
    cuda_rs_encode_cosets_device_impl<ExtField>(
        d_coeffs, num_rows, k_msg, rate_inv, coset_start, coset_count,
        d_coset_cw, d_scratch, static_cast<cudaStream_t>(cuda_stream));
}

void cuda_rs_encode_cosets_device_fused_fp(const Fp* d_coeffs,
                                           size_t num_rows,
                                           size_t active_len,
                                           size_t k_msg,
                                           uint32_t rate_inv,
                                           uint32_t coset_start,
                                           uint32_t coset_count,
                                           Fp* d_coset_cw,
                                           Fp* d_scratch,
                                           bool skip_final_transpose,
                                           uint32_t& out_log_n1,
                                           uint32_t& out_log_n2,
                                           void* cuda_stream) {
    cuda_rs_encode_cosets_device_fused_impl<Fp>(
        d_coeffs, num_rows, active_len, k_msg, rate_inv, coset_start, coset_count,
        d_coset_cw, d_scratch, skip_final_transpose, out_log_n1, out_log_n2,
        static_cast<cudaStream_t>(cuda_stream));
}

void cuda_rs_encode_cosets_device_fused_ext(const ExtField* d_coeffs,
                                            size_t num_rows,
                                            size_t active_len,
                                            size_t k_msg,
                                            uint32_t rate_inv,
                                            uint32_t coset_start,
                                            uint32_t coset_count,
                                            ExtField* d_coset_cw,
                                            ExtField* d_scratch,
                                            bool skip_final_transpose,
                                            uint32_t& out_log_n1,
                                            uint32_t& out_log_n2,
                                            void* cuda_stream) {
    cuda_rs_encode_cosets_device_fused_impl<ExtField>(
        d_coeffs, num_rows, active_len, k_msg, rate_inv, coset_start, coset_count,
        d_coset_cw, d_scratch, skip_final_transpose, out_log_n1, out_log_n2,
        static_cast<cudaStream_t>(cuda_stream));
}

}  // namespace archzkp::cuda
