#pragma once

#include "archzkp/common/tier_config.hpp"
#include "archzkp/common/types.hpp"
#include "archzkp/field/field.hpp"

#include <cstddef>
#include <cstdint>
#include <span>

namespace archzkp {

// Primitive 2^32-th root of unity in Goldilocks F_P: omega_{2^32} = 7^(2^32 - 1) mod P.
inline constexpr uint64_t GOLDILOCKS_OMEGA_2_32 = 0x185629dcda58878cULL;

// Returns primitive (2^log2_n)-th root of unity in F_P for log2_n in [0, 32].
// Throws std::invalid_argument if log2_n > 32.
Fp primitive_root_of_unity(uint32_t log2_n);

// Returns canonical NTT evaluation domain point omega_{n_code}^col_idx.
// Matches eval_univariate(coeffs, ntt_domain_point(n_code, col_idx)) == codeword[col_idx].
// Throws std::invalid_argument if n_code is not a power of 2 in [1, 2^32].
Fp ntt_domain_point(uint64_t n_code, uint64_t col_idx);

// In-place radix-2 / Four-Step NTT (forward and inverse) over Fp and ExtField.
// Length data.size() must be a power of 2 in [1, 2^32].
// Uses H100 CUDA Four-Step / shared-memory kernels when prefer_cuda && CUDA is available.
void ntt_forward_fp(std::span<Fp> data, bool prefer_cuda = true);
void ntt_inverse_fp(std::span<Fp> data, bool prefer_cuda = true);
void ntt_forward_ext(std::span<ExtField> data, bool prefer_cuda = true);
void ntt_inverse_ext(std::span<ExtField> data, bool prefer_cuda = true);

// 8-coset (general power-of-2 rate_inv) Reed-Solomon row encoder over Fp / ExtField.
// Executes `rate_inv` compact length-`k_msg` coset NTTs per row and places evaluations in
// canonical domain order:
//   codewords_row_major_out[row * (k_msg * rate_inv) + j]
//       == eval_univariate(coeffs_row[row], ntt_domain_point(k_msg * rate_inv, j))
// for all row in [0, num_rows) and j in [0, k_msg * rate_inv).
void rs_encode_rows_fp(std::span<const Fp> coeffs_row_major,
                       size_t num_rows,
                       size_t k_msg,
                       uint32_t rate_inv,
                       std::span<Fp> codewords_row_major_out,
                       bool prefer_cuda = true);

void rs_encode_rows_ext(std::span<const ExtField> coeffs_row_major,
                        size_t num_rows,
                        size_t k_msg,
                        uint32_t rate_inv,
                        std::span<ExtField> codewords_row_major_out,
                        bool prefer_cuda = true);

#if defined(ARCHZKP_CUDA_ENABLED)
namespace cuda {
void cuda_ntt_fp(std::span<Fp> data, bool inverse);
void cuda_ntt_ext(std::span<ExtField> data, bool inverse);
void cuda_rs_encode_rows_fp(std::span<const Fp> coeffs_row_major,
                            size_t num_rows,
                            size_t k_msg,
                            uint32_t rate_inv,
                            std::span<Fp> codewords_row_major_out);
void cuda_rs_encode_rows_ext(std::span<const ExtField> coeffs_row_major,
                             size_t num_rows,
                             size_t k_msg,
                             uint32_t rate_inv,
                             std::span<ExtField> codewords_row_major_out);

// Device-pointer Reed-Solomon row encoders (reuses cached device twiddles and optional
// caller-owned scratch buffer of size >= num_rows * k_msg * rate_inv elements).
void cuda_rs_encode_rows_device_fp(const Fp* d_coeffs,
                                   size_t num_rows,
                                   size_t k_msg,
                                   uint32_t rate_inv,
                                   Fp* d_cw,
                                   Fp* d_scratch = nullptr,
                                   void* cuda_stream = nullptr);

void cuda_rs_encode_rows_device_ext(const ExtField* d_coeffs,
                                    size_t num_rows,
                                    size_t k_msg,
                                    uint32_t rate_inv,
                                    ExtField* d_cw,
                                    ExtField* d_scratch = nullptr,
                                    void* cuda_stream = nullptr);

// Device-pointer coset-batched RS encoder for cosets [coset_start .. coset_start + coset_count).
// Output layout in d_coset_cw is [num_rows, coset_count, k_msg] where
//   d_coset_cw[(row * coset_count + gc) * k_msg + q]
//       == eval_univariate(coeffs_row[row], omega_{k_msg * rate_inv}^(q * rate_inv + coset_start + gc)).
// Optional d_scratch must hold at least num_rows * coset_count * k_msg elements when provided.
void cuda_rs_encode_cosets_device_fp(const Fp* d_coeffs,
                                     size_t num_rows,
                                     size_t k_msg,
                                     uint32_t rate_inv,
                                     uint32_t coset_start,
                                     uint32_t coset_count,
                                     Fp* d_coset_cw,
                                     Fp* d_scratch = nullptr,
                                     void* cuda_stream = nullptr);

void cuda_rs_encode_cosets_device_ext(const ExtField* d_coeffs,
                                      size_t num_rows,
                                      size_t k_msg,
                                      uint32_t rate_inv,
                                      uint32_t coset_start,
                                      uint32_t coset_count,
                                      ExtField* d_coset_cw,
                                      ExtField* d_scratch = nullptr,
                                      void* cuda_stream = nullptr);

// Fused device-pointer coset-batched RS encoder for 2-level Four-Step NTTs:
// - Fuses coset-scaling directly into Step 1 transpose while skipping zero tail [active_len..k_msg).
// - When skip_final_transpose == true and k_msg uses a single Four-Step split (N1 * N2 = k_msg),
//   omits Step 5 final transpose and outputs out_log_n1 > 0, out_log_n2 > 0 such that frequency
//   q = (k2 << out_log_n1) | k1 sits at linear slot (k1 << out_log_n2) | k2 in d_coset_cw!
// - Otherwise produces standard linear order with out_log_n1 = 0, out_log_n2 = log2(k_msg).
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
                                           void* cuda_stream = nullptr);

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
                                            void* cuda_stream = nullptr);
}  // namespace cuda
#endif

}  // namespace archzkp
