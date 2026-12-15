#include "archzkp/ntt/ntt.hpp"

#include <algorithm>
#include <array>
#include <mutex>
#include <new>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

#if defined(_OPENMP)
#include <omp.h>
#endif

namespace archzkp {

namespace {

// Default-initializing allocator for scratch NTT buffers (zero single-threaded memset in resize()).
template <typename T>
struct NttDefaultInitAllocator : std::allocator<T> {
    using value_type = T;
    template <typename U>
    struct rebind {
        using other = NttDefaultInitAllocator<U>;
    };
    NttDefaultInitAllocator() noexcept = default;
    template <typename U>
    NttDefaultInitAllocator(const NttDefaultInitAllocator<U>&) noexcept {}

    template <typename U>
    void construct(U* ptr) noexcept(std::is_nothrow_default_constructible_v<U>) {
        ::new (static_cast<void*>(ptr)) U;
    }
    template <typename U, typename... Args>
    void construct(U* ptr, Args&&... args) {
        ::new (static_cast<void*>(ptr)) U(std::forward<Args>(args)...);
    }
    template <typename U>
    bool operator==(const NttDefaultInitAllocator<U>&) const noexcept { return true; }
    template <typename U>
    bool operator!=(const NttDefaultInitAllocator<U>&) const noexcept { return false; }
};

template <typename T>
using NttUninitVector = std::vector<T, NttDefaultInitAllocator<T>>;

// Cached 16-bit bit-reversal LUT (128 KiB, built once): O(1) bit_reverse for any log_n <= 32.
struct BitRev16Table {
    std::array<uint16_t, 65536> rev{};

    BitRev16Table() {
        rev[0] = 0;
        for (uint32_t i = 1; i < 65536U; ++i) {
            rev[i] = static_cast<uint16_t>((rev[i >> 1U] >> 1U) | ((i & 1U) << 15U));
        }
    }
};

const BitRev16Table& bitrev16_table() {
    static const BitRev16Table tbl;
    return tbl;
}

inline size_t bit_reverse_fast(size_t x, uint32_t log_n, const uint16_t* rev16) noexcept {
    if (log_n <= 16U) {
        return static_cast<size_t>(rev16[x] >> (16U - log_n));
    }
    const uint32_t u = static_cast<uint32_t>(x);
    const uint32_t r32 = (static_cast<uint32_t>(rev16[u & 0xFFFFU]) << 16U) |
                         static_cast<uint32_t>(rev16[u >> 16U]);
    return static_cast<size_t>(r32 >> (32U - log_n));
}

// Precomputed table of primitive 2^k-th roots of unity (forward and inverse) for k = 0..32.
struct RootTable {
    std::array<Fp, 33> fwd{};
    std::array<Fp, 33> inv{};

    RootTable() {
        fwd[32] = Fp::from_raw_unchecked(GOLDILOCKS_OMEGA_2_32);
        for (int k = 31; k >= 0; --k) {
            fwd[static_cast<size_t>(k)] = fwd[static_cast<size_t>(k + 1)] * fwd[static_cast<size_t>(k + 1)];
        }
        inv[32] = fwd[32].inv();
        for (int k = 31; k >= 0; --k) {
            inv[static_cast<size_t>(k)] = inv[static_cast<size_t>(k + 1)] * inv[static_cast<size_t>(k + 1)];
        }
    }
};

const RootTable& root_table() {
    static const RootTable tbl;
    return tbl;
}

// Thread-safe lazily-cached twiddle arrays for stages 6..20 (up to N = 2^21; total <= 16 MiB).
constexpr uint32_t kMaxCachedTwiddleStage = 20U;

struct TwiddleCache {
    std::array<std::once_flag, kMaxCachedTwiddleStage + 1U> fwd_once{};
    std::array<std::once_flag, kMaxCachedTwiddleStage + 1U> inv_once{};
    std::array<std::vector<Fp>, kMaxCachedTwiddleStage + 1U> fwd{};
    std::array<std::vector<Fp>, kMaxCachedTwiddleStage + 1U> inv{};

    const std::vector<Fp>& get(uint32_t stage, bool inverse) {
        const auto& roots = root_table();
        auto& flag = inverse ? inv_once[stage] : fwd_once[stage];
        auto& vec = inverse ? inv[stage] : fwd[stage];
        std::call_once(flag, [&]() {
            const size_t half = 1ULL << stage;
            const Fp w_step = inverse ? roots.inv[stage + 1U] : roots.fwd[stage + 1U];
            vec.resize(half);
            Fp w = Fp::one();
            for (size_t j = 0; j < half; ++j) {
                vec[j] = w;
                w *= w_step;
            }
        });
        return vec;
    }
};

TwiddleCache& twiddle_cache() {
    static TwiddleCache cache;
    return cache;
}

inline Fp mul_scalar_pow2_mod192(Fp x, uint32_t exp192) noexcept {
    return x.mul_pow2_mod192(exp192);
}

inline ExtField mul_scalar_pow2_mod192(const ExtField& x, uint32_t exp192) noexcept {
    return ExtField(x.c0.mul_pow2_mod192(exp192),
                    x.c1.mul_pow2_mod192(exp192),
                    x.c2.mul_pow2_mod192(exp192));
}

inline Fp mul_by_fp(Fp x, Fp s) noexcept { return x * s; }
inline ExtField mul_by_fp(const ExtField& x, Fp s) noexcept { return x * s; }

// Compute bit-shift exponent in [0, 191] for bottom-6 stage twiddle omega_{2^(stage+1)}^j.
// Since omega_64 = 2^39 (mod P) and omega_64^{-1} = 2^153 (mod P) with 2^192 == 1 (mod P):
//   omega_{len}^j = 2^((base * (64 / len) * j) mod 192) (mod P).
inline uint32_t shift_twiddle_exp192(uint32_t stage, size_t j, bool inverse) noexcept {
    const uint32_t base = inverse ? 153U : 39U;
    const uint32_t stride = 64U >> (stage + 1U);
    return static_cast<uint32_t>((static_cast<uint64_t>(base) * stride * j) % 192ULL);
}

template <typename T>
void cpu_ntt_impl(std::span<T> data, bool inverse, bool allow_omp) {
    const size_t n = data.size();
    if (!is_pow2_u64(static_cast<uint64_t>(n))) {
        throw std::invalid_argument("ntt: length must be a power of 2");
    }
    if (n <= 1) {
        return;
    }
    const uint32_t log_n = log2_exact_u64(static_cast<uint64_t>(n));
    if (log_n > GOLDILOCKS_TWO_ADICITY) {
        throw std::invalid_argument("ntt: length exceeds 2^32");
    }

    // 1. In-place bit-reversal permutation using O(1) cached 16-bit LUT
    const uint16_t* rev16 = bitrev16_table().rev.data();
    for (size_t i = 0; i < n; ++i) {
        const size_t j = bit_reverse_fast(i, log_n, rev16);
        if (i < j) {
            std::swap(data[i], data[j]);
        }
    }

    const auto& roots = root_table();

    // 2. Bottom 6 stages (len = 2, 4, 8, 16, 32, 64): shift-only twiddles (zero 64-bit multiplies!)
    const uint32_t shift_stages = std::min(log_n, 6U);
    for (uint32_t stage = 0; stage < shift_stages; ++stage) {
        const size_t half = 1ULL << stage;
        const size_t len = half << 1U;
        const size_t num_blocks = n >> (stage + 1U);

        uint32_t exps[32];
        for (size_t j = 0; j < half; ++j) {
            exps[j] = shift_twiddle_exp192(stage, j, inverse);
        }

        if (allow_omp && n >= 32768) {
#if defined(_OPENMP)
            const int nt = (n < 262144ULL) ? std::min(omp_get_max_threads(), 8) : omp_get_max_threads();
#pragma omp parallel for schedule(static) num_threads(nt)
#endif
            for (size_t blk = 0; blk < num_blocks; ++blk) {
                const size_t base = blk * len;
                if (stage == 0U) {
                    const T u = data[base];
                    const T v = data[base + 1];
                    data[base] = u + v;
                    data[base + 1] = u - v;
                } else {
                    for (size_t j = 0; j < half; ++j) {
                        const T u = data[base + j];
                        const T v = mul_scalar_pow2_mod192(data[base + j + half], exps[j]);
                        data[base + j] = u + v;
                        data[base + j + half] = u - v;
                    }
                }
            }
        } else {
            for (size_t blk = 0; blk < num_blocks; ++blk) {
                const size_t base = blk * len;
                if (stage == 0U) {
                    const T u = data[base];
                    const T v = data[base + 1];
                    data[base] = u + v;
                    data[base + 1] = u - v;
                } else {
                    for (size_t j = 0; j < half; ++j) {
                        const T u = data[base + j];
                        const T v = mul_scalar_pow2_mod192(data[base + j + half], exps[j]);
                        data[base + j] = u + v;
                        data[base + j + half] = u - v;
                    }
                }
            }
        }
    }

    // 3. Remaining stages (len >= 128): cached Fp twiddles (up to stage 20) or on-the-fly for huge stages
    std::vector<Fp> dyn_twiddles;
    auto& tcache = twiddle_cache();
    for (uint32_t stage = 6U; stage < log_n; ++stage) {
        const size_t half = 1ULL << stage;
        const size_t len = half << 1U;
        const Fp* tw = nullptr;
        if (stage <= kMaxCachedTwiddleStage) {
            tw = tcache.get(stage, inverse).data();
        } else {
            const Fp w_step = inverse ? roots.inv[stage + 1U] : roots.fwd[stage + 1U];
            dyn_twiddles.resize(half);
            Fp w = Fp::one();
            for (size_t j = 0; j < half; ++j) {
                dyn_twiddles[j] = w;
                w *= w_step;
            }
            tw = dyn_twiddles.data();
        }

        const size_t num_blocks = n >> (stage + 1U);
        if (allow_omp && n >= 32768) {
#if defined(_OPENMP)
            const int nt = (n < 262144ULL) ? std::min(omp_get_max_threads(), 8) : omp_get_max_threads();
#endif
            if (num_blocks >= 8) {
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) num_threads(nt)
#endif
                for (size_t blk = 0; blk < num_blocks; ++blk) {
                    const size_t base = blk * len;
                    for (size_t j = 0; j < half; ++j) {
                        const T u = data[base + j];
                        const T v = mul_by_fp(data[base + j + half], tw[j]);
                        data[base + j] = u + v;
                        data[base + j + half] = u - v;
                    }
                }
            } else {
                for (size_t blk = 0; blk < num_blocks; ++blk) {
                    const size_t base = blk * len;
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) num_threads(nt)
#endif
                    for (size_t j = 0; j < half; ++j) {
                        const T u = data[base + j];
                        const T v = mul_by_fp(data[base + j + half], tw[j]);
                        data[base + j] = u + v;
                        data[base + j + half] = u - v;
                    }
                }
            }
        } else {
            for (size_t blk = 0; blk < num_blocks; ++blk) {
                const size_t base = blk * len;
                for (size_t j = 0; j < half; ++j) {
                    const T u = data[base + j];
                    const T v = mul_by_fp(data[base + j + half], tw[j]);
                    data[base + j] = u + v;
                    data[base + j + half] = u - v;
                }
            }
        }
    }

    // 4. Inverse normalization by 1/N
    if (inverse) {
        const Fp inv_n = Fp(static_cast<uint64_t>(n)).inv();
        if (allow_omp && n >= 32768) {
#if defined(_OPENMP)
            const int nt = (n < 262144ULL) ? std::min(omp_get_max_threads(), 8) : omp_get_max_threads();
#pragma omp parallel for schedule(static) num_threads(nt)
#endif
            for (size_t i = 0; i < n; ++i) {
                data[i] = mul_by_fp(data[i], inv_n);
            }
        } else {
            for (size_t i = 0; i < n; ++i) {
                data[i] = mul_by_fp(data[i], inv_n);
            }
        }
    }
}

template <typename T>
void cpu_rs_encode_rows_impl(std::span<const T> coeffs_row_major,
                             size_t num_rows,
                             size_t k_msg,
                             uint32_t rate_inv,
                             std::span<T> codewords_row_major_out) {
    if (k_msg == 0 || rate_inv == 0 ||
        !is_pow2_u64(static_cast<uint64_t>(k_msg)) ||
        !is_pow2_u64(static_cast<uint64_t>(rate_inv))) {
        throw std::invalid_argument("rs_encode_rows: k_msg and rate_inv must be powers of 2");
    }
    constexpr uint64_t kMaxDomain = 1ULL << GOLDILOCKS_TWO_ADICITY;
    const uint64_t k_msg_u64 = static_cast<uint64_t>(k_msg);
    const uint64_t rate_u64 = static_cast<uint64_t>(rate_inv);
    if (k_msg_u64 > kMaxDomain || rate_u64 > (kMaxDomain / k_msg_u64)) {
        throw std::invalid_argument("rs_encode_rows: k_msg * rate_inv exceeds 2^32");
    }
    const uint64_t n_code_u64 = k_msg_u64 * rate_u64;
    const size_t n_code = static_cast<size_t>(n_code_u64);
    if (coeffs_row_major.size() % k_msg != 0 || coeffs_row_major.size() / k_msg != num_rows) {
        throw std::invalid_argument("rs_encode_rows: coeffs_row_major size mismatch");
    }
    if (codewords_row_major_out.size() % n_code != 0 || codewords_row_major_out.size() / n_code != num_rows) {
        throw std::invalid_argument("rs_encode_rows: codewords_row_major_out size mismatch");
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

    // Precompute coset shifts omega_{n_code}^(c * i) for c in [0, rate_inv), i in [0, k_msg).
    const uint32_t log_n_code = log2_exact_u64(n_code_u64);
    const Fp omega_n = primitive_root_of_unity(log_n_code);
    std::vector<Fp> coset_steps(rate_inv);
    coset_steps[0] = Fp::one();
    for (uint32_t c = 1; c < rate_inv; ++c) {
        coset_steps[c] = coset_steps[c - 1] * omega_n;
    }

    const size_t total_jobs = num_rows * static_cast<size_t>(rate_inv);
    const bool outer_parallel = (total_jobs >= 4);

    if (outer_parallel) {
#if defined(_OPENMP)
        const int max_t = std::max(1, omp_get_max_threads());
        const int n_threads = static_cast<int>(std::min<size_t>(static_cast<size_t>(max_t), total_jobs));
#pragma omp parallel num_threads(n_threads)
#endif
        {
            NttUninitVector<T> work(k_msg);
#if defined(_OPENMP)
#pragma omp for schedule(static)
#endif
            for (size_t job = 0; job < total_jobs; ++job) {
                const size_t row = job / rate_inv;
                const uint32_t c = static_cast<uint32_t>(job % rate_inv);
                const T* src = coeffs_row_major.data() + row * k_msg;
                if (c == 0U) {
                    std::copy(src, src + k_msg, work.begin());
                } else {
                    const Fp step = coset_steps[c];
                    Fp cur = Fp::one();
                    for (size_t i = 0; i < k_msg; ++i) {
                        work[i] = mul_by_fp(src[i], cur);
                        cur *= step;
                    }
                }
                cpu_ntt_impl<T>(std::span<T>(work.data(), work.size()), /*inverse=*/false, /*allow_omp=*/false);
                T* dst = codewords_row_major_out.data() + row * n_code;
                for (size_t q = 0; q < k_msg; ++q) {
                    dst[q * rate_inv + c] = work[q];
                }
            }
        }
    } else {
        NttUninitVector<T> work(k_msg);
        for (size_t row = 0; row < num_rows; ++row) {
            const T* src = coeffs_row_major.data() + row * k_msg;
            T* dst = codewords_row_major_out.data() + row * n_code;
            for (uint32_t c = 0; c < rate_inv; ++c) {
                if (c == 0U) {
                    std::copy(src, src + k_msg, work.begin());
                } else {
                    const Fp step = coset_steps[c];
                    Fp cur = Fp::one();
                    for (size_t i = 0; i < k_msg; ++i) {
                        work[i] = mul_by_fp(src[i], cur);
                        cur *= step;
                    }
                }
                cpu_ntt_impl<T>(std::span<T>(work.data(), work.size()), /*inverse=*/false, /*allow_omp=*/true);
                for (size_t q = 0; q < k_msg; ++q) {
                    dst[q * rate_inv + c] = work[q];
                }
            }
        }
    }
}

}  // namespace

Fp primitive_root_of_unity(uint32_t log2_n) {
    if (log2_n > GOLDILOCKS_TWO_ADICITY) {
        throw std::invalid_argument("primitive_root_of_unity: log2_n must be <= 32");
    }
    return root_table().fwd[log2_n];
}

Fp ntt_domain_point(uint64_t n_code, uint64_t col_idx) {
    if (!is_pow2_u64(n_code) || n_code > (1ULL << GOLDILOCKS_TWO_ADICITY)) {
        throw std::invalid_argument("ntt_domain_point: n_code must be a power of 2 in [1, 2^32]");
    }
    if (n_code == 1ULL) {
        return Fp::one();
    }
    const uint32_t log_n = log2_exact_u64(n_code);
    const Fp omega = primitive_root_of_unity(log_n);
    return omega.pow(col_idx & (n_code - 1ULL));
}

void ntt_forward_fp(std::span<Fp> data, bool prefer_cuda) {
#if defined(ARCHZKP_CUDA_ENABLED)
    if (prefer_cuda && data.size() >= 2 && is_cuda_available()) {
        cuda::cuda_ntt_fp(data, /*inverse=*/false);
        return;
    }
#else
    (void)prefer_cuda;
#endif
    cpu_ntt_impl<Fp>(data, /*inverse=*/false, /*allow_omp=*/true);
}

void ntt_inverse_fp(std::span<Fp> data, bool prefer_cuda) {
#if defined(ARCHZKP_CUDA_ENABLED)
    if (prefer_cuda && data.size() >= 2 && is_cuda_available()) {
        cuda::cuda_ntt_fp(data, /*inverse=*/true);
        return;
    }
#else
    (void)prefer_cuda;
#endif
    cpu_ntt_impl<Fp>(data, /*inverse=*/true, /*allow_omp=*/true);
}

void ntt_forward_ext(std::span<ExtField> data, bool prefer_cuda) {
#if defined(ARCHZKP_CUDA_ENABLED)
    if (prefer_cuda && data.size() >= 2 && is_cuda_available()) {
        cuda::cuda_ntt_ext(data, /*inverse=*/false);
        return;
    }
#else
    (void)prefer_cuda;
#endif
    cpu_ntt_impl<ExtField>(data, /*inverse=*/false, /*allow_omp=*/true);
}

void ntt_inverse_ext(std::span<ExtField> data, bool prefer_cuda) {
#if defined(ARCHZKP_CUDA_ENABLED)
    if (prefer_cuda && data.size() >= 2 && is_cuda_available()) {
        cuda::cuda_ntt_ext(data, /*inverse=*/true);
        return;
    }
#else
    (void)prefer_cuda;
#endif
    cpu_ntt_impl<ExtField>(data, /*inverse=*/true, /*allow_omp=*/true);
}

void rs_encode_rows_fp(std::span<const Fp> coeffs_row_major,
                       size_t num_rows,
                       size_t k_msg,
                       uint32_t rate_inv,
                       std::span<Fp> codewords_row_major_out,
                       bool prefer_cuda) {
#if defined(ARCHZKP_CUDA_ENABLED)
    if (prefer_cuda && num_rows > 0 && is_cuda_available()) {
        cuda::cuda_rs_encode_rows_fp(coeffs_row_major, num_rows, k_msg, rate_inv, codewords_row_major_out);
        return;
    }
#else
    (void)prefer_cuda;
#endif
    cpu_rs_encode_rows_impl<Fp>(coeffs_row_major, num_rows, k_msg, rate_inv, codewords_row_major_out);
}

void rs_encode_rows_ext(std::span<const ExtField> coeffs_row_major,
                        size_t num_rows,
                        size_t k_msg,
                        uint32_t rate_inv,
                        std::span<ExtField> codewords_row_major_out,
                        bool prefer_cuda) {
#if defined(ARCHZKP_CUDA_ENABLED)
    if (prefer_cuda && num_rows > 0 && is_cuda_available()) {
        cuda::cuda_rs_encode_rows_ext(coeffs_row_major, num_rows, k_msg, rate_inv, codewords_row_major_out);
        return;
    }
#else
    (void)prefer_cuda;
#endif
    cpu_rs_encode_rows_impl<ExtField>(coeffs_row_major, num_rows, k_msg, rate_inv, codewords_row_major_out);
}

}  // namespace archzkp
