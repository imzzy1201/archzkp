#pragma once

#include "archzkp/common/types.hpp"
#include "archzkp/field/field.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string_view>
#include <vector>

namespace archzkp {

using Digest512 = std::array<uint8_t, 64>;

// Self-contained RFC 7693 streaming BLAKE2b state (supports out_len in [1..64], key_len in [0..64]).
class Blake2bState {
public:
    Blake2bState() noexcept = default;

    void init(size_t out_len = 32, std::span<const uint8_t> key = {});
    void update(std::span<const uint8_t> data) noexcept;
    void update_u8(uint8_t v) noexcept;
    void update_u32_le(uint32_t v) noexcept;
    void update_u64_le(uint64_t v) noexcept;
    void finalize(std::span<uint8_t> out);

    Digest256 finalize_256();
    Digest512 finalize_512();

private:
    void compress(const uint8_t block[128], bool last) noexcept;

    uint64_t h_[8]{};
    uint64_t t_[2]{};
    uint8_t buf_[128]{};
    size_t buflen_ = 0;
    size_t out_len_ = 32;
    bool initialized_ = false;
};

// RFC 7693 BLAKE2b-256 and BLAKE2b-512 one-shot helpers.
Digest256 blake2b_256(std::span<const uint8_t> data);
Digest512 blake2b_512(std::span<const uint8_t> data);
Digest256 blake2b_256_keyed(std::span<const uint8_t> key, std::span<const uint8_t> data);
Digest512 blake2b_512_keyed(std::span<const uint8_t> key, std::span<const uint8_t> data);

// Self-contained specification-compliant streaming BLAKE3 state
// (7 rounds, 32-bit words, SHA-256 IV, CHUNK_LEN=1024, BLOCK_LEN=64, binary CV stack).
class Blake3State {
public:
    Blake3State() noexcept = default;

    void init() noexcept;
    void init_keyed(std::span<const uint8_t> key);
    void update(std::span<const uint8_t> data) noexcept;
    void update_u8(uint8_t v) noexcept;
    void update_u32_le(uint32_t v) noexcept;
    void update_u64_le(uint64_t v) noexcept;
    void finalize(std::span<uint8_t> out) const;

    Digest256 finalize_256() const;
    Digest512 finalize_512() const;

private:
    void push_stack(const uint32_t cv[8]) noexcept;
    void pop_stack(uint32_t out_cv[8]) noexcept;
    void add_chunk_chaining_value(uint32_t new_cv[8], uint64_t total_chunks) noexcept;
    void chunk_update(const uint8_t* input, size_t input_len) noexcept;

    uint32_t key_words_[8]{};
    uint32_t chunk_cv_[8]{};
    uint64_t chunk_counter_ = 0;
    uint8_t chunk_buf_[64]{};
    uint8_t chunk_buf_len_ = 0;
    uint8_t blocks_compressed_ = 0;
    uint32_t flags_ = 0;
    uint32_t cv_stack_[54][8]{};
    uint8_t cv_stack_len_ = 0;
    bool initialized_ = false;
};

// Official BLAKE3-256 one-shot helpers (standard, 32-byte keyed, and 512-bit XOF).
Digest256 blake3_256(std::span<const uint8_t> data);
Digest256 blake3_256_keyed(std::span<const uint8_t> key, std::span<const uint8_t> data);
Digest512 blake3_xof_512(std::span<const uint8_t> data);
Digest512 blake3_xof_512_keyed(std::span<const uint8_t> key, std::span<const uint8_t> data);

// Domain-separated BLAKE3-256 Merkle tree leaf (prefix 0x00) and internal node (prefix 0x01) hashes.
// Prevents second-preimage / tree-height confusion attacks.
Digest256 blake3_merkle_leaf(std::span<const uint8_t> payload);
Digest256 blake3_merkle_node(const Digest256& left, const Digest256& right);
void blake3_merkle_nodes_batch(const Digest256* left, const Digest256* right, Digest256* out, size_t count) noexcept;

// Unified Protocol V2 Merkle hash aliases (routed to BLAKE3-256).
inline Digest256 merkle_leaf_hash(std::span<const uint8_t> payload) {
    return blake3_merkle_leaf(payload);
}
inline Digest256 merkle_node_hash(const Digest256& left, const Digest256& right) {
    return blake3_merkle_node(left, right);
}

// Legacy caller aliases in archzkp-v2 routed to BLAKE3-256 Merkle hashing.
Digest256 blake2b_merkle_leaf(std::span<const uint8_t> payload);
Digest256 blake2b_merkle_node(const Digest256& left, const Digest256& right);

// Build 1-indexed binary BLAKE3-256 Merkle heap of size 2 * N from power-of-2 N leaves:
//   tree_nodes_out[0]         = zero (unused)
//   tree_nodes_out[1]         = Merkle root
//   tree_nodes_out[N .. 2N-1] = leaves[0 .. N-1]
// Uses H100 CUDA fused kernel when prefer_cuda && CUDA is available; AVX-512/AVX2 + OpenMP CPU otherwise.
void build_merkle_tree_from_leaves(std::span<const Digest256> leaves,
                                   std::vector<Digest256>& tree_nodes_out,
                                   bool prefer_cuda = true);

// Batch-hash n_cols vertical Fp columns from row-major codewords[r * n_cols + j]:
//   leaf[j] = BLAKE3-256(0x00 || [16B salts[j] if non-null] || m_rows * 8B LE Fp)
// Uses x86-64 AVX-512 (16-way) / AVX2 (8-way) SIMD + OpenMP when available, else portable scalar.
void blake3_hash_salted_fp_columns_cpu(const uint64_t* row_major_codewords,
                                       size_t m_rows,
                                       size_t n_cols,
                                       const Salt128* salts_or_null,
                                       Digest256* leaves_out);

void blake3_hash_salted_fp_columns(std::span<const Fp> row_major_codewords,
                                   size_t m_rows,
                                   size_t n_cols,
                                   std::span<const Salt128> salts_or_empty,
                                   std::vector<Digest256>& leaves_out,
                                   bool prefer_cuda = true);

// Rejection-free 512-bit LE integer reduction modulo GOLDILOCKS_P (statistical bias < 2^-448).
Fp reduce_512_mod_p(const Digest512& digest) noexcept;

// Count MSB leading zero bits of a 32-byte digest (0..256).
uint32_t count_leading_zero_bits(const Digest256& digest) noexcept;

// Deterministic 32-byte PRF seed deriver for replica salts & blinding tails.
class PrfDeriver {
public:
    explicit PrfDeriver(const Seed256& seed) noexcept : seed_(seed) {}

    const Seed256& seed() const noexcept { return seed_; }

    Salt128 derive_column_salt(uint32_t tree_id, uint64_t col_idx) const;
    Fp derive_fp_blinder(uint32_t table_id, uint64_t row_idx, uint64_t blinder_idx) const;
    ExtField derive_ext_blinder(uint32_t stream_id, uint64_t idx) const;
    void fill_fp_blinders(uint32_t table_id, uint64_t row_idx, std::span<Fp> out) const;

private:
    Seed256 seed_;
};

// Domain-separated, length-prefixed Fiat-Shamir Transcript over BLAKE3-256 / BLAKE3-XOF-512.
class Transcript {
public:
    explicit Transcript(std::string_view domain_tag);

    void absorb_bytes(std::string_view label, std::span<const uint8_t> data);
    void absorb_u64(std::string_view label, uint64_t value);
    void absorb_digest(std::string_view label, const Digest256& digest);
    void absorb_fp(std::string_view label, Fp value);
    void absorb_ext(std::string_view label, ExtField value);
    void absorb_fp_vec(std::string_view label, std::span<const Fp> values);
    void absorb_ext_vec(std::string_view label, std::span<const ExtField> values);

    // Rejection-free 512-bit BLAKE3-XOF mod P per limb (statistical bias < 2^-448).
    Fp squeeze_fp(std::string_view label);
    ExtField squeeze_ext(std::string_view label);
    std::vector<ExtField> squeeze_ext_vec(std::string_view label, size_t count);

    // Exact zero-bias uniform 64-bit integer from 256-bit domain-separated BLAKE3 output.
    uint64_t squeeze_u64(std::string_view label);

    // Rejection-sampled uniform distinct indices in [0, n_code) without modulo bias.
    std::vector<uint64_t> squeeze_distinct_indices(std::string_view label, uint64_t n_code, uint32_t q);

    // Fiat-Shamir PoW grinding & verification:
    // Binds transcript state + label + pow_bits + 64-bit LE nonce, checks pow_bits MSB leading zeros,
    // and absorbs the winning nonce identically into the transcript.
    uint64_t grind_pow(std::string_view label, uint32_t pow_bits, bool prefer_cuda = true);
    bool verify_pow(std::string_view label, uint32_t pow_bits, uint64_t nonce);

    const Digest256& state() const noexcept { return state_; }

private:
    void absorb_tagged(uint8_t op_tag, std::string_view label, std::span<const uint8_t> payload);
    Digest256 derive_pow_seed(std::string_view label, uint32_t pow_bits) const;
    void absorb_pow_nonce(std::string_view label, uint32_t pow_bits, uint64_t nonce);

    Digest256 state_{};
};

#if defined(ARCHZKP_CUDA_ENABLED)
namespace cuda {
void cuda_build_merkle_tree_from_leaves_tiled(std::span<const Digest256> leaves,
                                              std::vector<Digest256>& tree_nodes_out,
                                              size_t max_sub_leaves);
void cuda_build_merkle_tree_from_leaves(std::span<const Digest256> leaves,
                                        std::vector<Digest256>& tree_nodes_out);
void cuda_blake3_hash_salted_fp_columns(const uint64_t* d_row_major_codewords,
                                        size_t m_rows,
                                        size_t n_cols,
                                        const Salt128* d_salts_or_null,
                                        Digest256* d_leaves_out);
void cuda_blake3_hash_salted_fp_columns_host(std::span<const Fp> row_major_codewords,
                                             size_t m_rows,
                                             size_t n_cols,
                                             std::span<const Salt128> salts_or_empty,
                                             std::vector<Digest256>& leaves_out);
uint64_t cuda_grind_pow(const Digest256& pow_seed, uint32_t pow_bits);
}  // namespace cuda
#endif

}  // namespace archzkp
