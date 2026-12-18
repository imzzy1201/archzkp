#pragma once

#include "archzkp/common/binary_io.hpp"
#include "archzkp/common/tier_config.hpp"
#include "archzkp/common/types.hpp"
#include "archzkp/crypto/crypto.hpp"
#include "archzkp/field/field.hpp"
#include "archzkp/ntt/ntt.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <memory>
#include <mutex>
#include <new>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace archzkp {

// ============================================================================
// THP-Aligned Contiguous Host Buffer (Zero Single-Threaded Page-Fault Storms)
// ============================================================================

template <typename T>
class AlignedBuffer {
    static_assert(std::is_trivially_copyable_v<T>, "AlignedBuffer<T> requires trivially copyable T");

public:
    AlignedBuffer() = default;
    explicit AlignedBuffer(size_t count, bool zero_init_parallel = false);
    AlignedBuffer(const AlignedBuffer&) = delete;
    AlignedBuffer& operator=(const AlignedBuffer&) = delete;
    AlignedBuffer(AlignedBuffer&& other) noexcept : ptr_(other.ptr_), count_(other.count_) {
        other.ptr_ = nullptr;
        other.count_ = 0ULL;
    }
    AlignedBuffer& operator=(AlignedBuffer&& other) noexcept {
        if (this != &other) {
            reset();
            ptr_ = other.ptr_;
            count_ = other.count_;
            other.ptr_ = nullptr;
            other.count_ = 0ULL;
        }
        return *this;
    }
    ~AlignedBuffer() { reset(); }

    void reset() noexcept;
    void zero_parallel() noexcept;

    T* data() noexcept { return ptr_; }
    const T* data() const noexcept { return ptr_; }
    size_t size() const noexcept { return count_; }
    bool empty() const noexcept { return count_ == 0ULL; }
    std::span<T> span() noexcept { return {ptr_, count_}; }
    std::span<const T> span() const noexcept { return {ptr_, count_}; }
    T& operator[](size_t i) noexcept { return ptr_[i]; }
    const T& operator[](size_t i) const noexcept { return ptr_[i]; }

private:
    T* ptr_ = nullptr;
    size_t count_ = 0ULL;
};

using AlignedFpBuffer = AlignedBuffer<Fp>;
using AlignedExtBuffer = AlignedBuffer<ExtField>;
using AlignedDigestBuffer = AlignedBuffer<Digest256>;

// ============================================================================
// Canonical Field & Digest Binary Serialization Helpers
// ============================================================================

inline void write_fp_le(BinaryWriter& w, Fp x) {
    w.write_u64_le(x.v);
}

inline Fp read_fp_canonical(BinaryReader& r) {
    const uint64_t raw = r.read_u64_le();
    if (raw >= GOLDILOCKS_P) {
        throw std::runtime_error("Non-canonical Fp element >= GOLDILOCKS_P in wire stream");
    }
    return Fp::from_raw_unchecked(raw);
}

inline void write_ext_le(BinaryWriter& w, const ExtField& x) {
    w.write_u64_le(x.c0.v);
    w.write_u64_le(x.c1.v);
    w.write_u64_le(x.c2.v);
}

inline ExtField read_ext_canonical(BinaryReader& r) {
    const Fp c0 = read_fp_canonical(r);
    const Fp c1 = read_fp_canonical(r);
    const Fp c2 = read_fp_canonical(r);
    return ExtField(c0, c1, c2);
}

inline void write_digest(BinaryWriter& w, const Digest256& d) {
    w.write_bytes(d);
}

inline Digest256 read_digest(BinaryReader& r) {
    const auto sp = r.read_bytes(32);
    Digest256 d{};
    for (size_t i = 0; i < 32; ++i) {
        d[i] = sp[i];
    }
    return d;
}

inline void write_salt(BinaryWriter& w, const Salt128& s) {
    w.write_bytes(s);
}

inline Salt128 read_salt(BinaryReader& r) {
    const auto sp = r.read_bytes(16);
    Salt128 s{};
    for (size_t i = 0; i < 16; ++i) {
        s[i] = sp[i];
    }
    return s;
}

// ============================================================================
// Joint Flat-Wide Master Matrix Layout (Jagged / Aligned Flat-Slice Packing)
// ============================================================================

struct TableRegistration {
    std::string name;
    std::vector<uint32_t> shape;  // Each dim must be a power of 2; empty means 1-element scalar
    uint64_t num_elems = 1;       // Product of shape dimensions

    static TableRegistration make(std::string name, std::vector<uint32_t> shape);
};

struct PackedTableEntry {
    uint32_t table_id = 0;
    std::string name;
    std::vector<uint32_t> shape;
    uint64_t num_elems = 0;
    uint32_t log2_elems = 0;
    uint64_t row_start = 0;
    uint64_t num_rows = 0;
    uint64_t col_start = 0;  // Aligned multiple of min(num_elems, k_data)
};

// Public-parameter-determined matrix geometry for a Joint Master Tree.
// Every table t with size L_t = 2^l_t maps cleanly to rows [row_start .. row_start + num_rows)
// and aligned columns [col_start .. col_start + min(L_t, k_data)), so any LSB-first MLE evaluation
// eval(table_t, point) reduces identically to q_row^T * A_data * q_col where q_col is a pure
// tensor product eq(full_col_point) over all log2(k_msg) column bits!
struct JointMatrixLayout {
    uint32_t tree_id = 0;
    bool is_ext = false;
    bool has_periodic_mask = false;
    bool has_static_ood_anchor = false;
    bool is_online_rate = false;

    uint64_t m_rows = 0;       // Actual stacked data rows (>= 1)
    uint64_t m_rows_pow2 = 0;  // next_pow2(m_rows)
    uint32_t log2_m_rows = 0;  // log2(m_rows_pow2)

    uint64_t k_data = 0;       // Power-of-2 data columns per row
    uint32_t log2_k_data = 0;
    uint64_t b_tail = 0;       // Deterministic per-row PRF blinding tail length (<= k_msg)
    uint64_t k_msg = 0;        // Power-of-2 RS NTT base length >= max(k_data, next_pow2(b_tail), k_zk)
    uint32_t log2_k_msg = 0;
    uint64_t k_poly = 0;       // Exact row polynomial coeff length = k_msg + b_tail (P_r(X) = A_r(X) + X^{k_msg} R_r(X))

    uint32_t rate_inv = 8;     // Reed-Solomon inverse rate (8 static / 4 online)
    uint64_t n_code = 0;       // rate_inv * k_msg (no +b_tail power-of-2 doubling!)
    uint32_t tree_depth = 0;   // log2(n_code)

    uint64_t k_zk = 0;         // Periodic mask message length (0 if !has_periodic_mask)
    uint64_t n_zk_code = 0;    // rate_inv * k_zk (divides n_code)

    std::vector<PackedTableEntry> tables;

    static JointMatrixLayout build(uint32_t tree_id,
                                   bool is_ext,
                                   std::span<const TableRegistration> regs,
                                   uint64_t target_k_data,
                                   uint64_t b_tail,
                                   const RegimeParams& regime,
                                   bool attach_periodic_mask = false,
                                   uint64_t min_mask_slots = 0,
                                   bool has_static_ood_anchor = false,
                                   bool use_online_rate = false);

    void validate(const RegimeParams& regime) const;
    void absorb_into(Transcript& tr, std::string_view prefix) const;

    // Convert an LSB-first MLE point on table_id into:
    //   - row_weights_out: (row_start, eq_row) of length entry.num_rows
    //   - full_col_point_out: length log2_k_msg tensor point so eq(full_col_point_out)
    //     equals the exact column weight vector on [0 .. k_msg) (0 on blinding tail [k_msg .. k_poly))!
    void table_point_to_tensor_weights(uint32_t table_id,
                                       std::span<const ExtField> point,
                                       uint64_t& row_start_out,
                                       std::vector<ExtField>& eq_row_out,
                                       std::vector<ExtField>& full_col_point_out) const;

    // Usable scalar mask slots in periodic mask row (reserves >= blinding_slots tail slots for perfect ZK).
    uint64_t max_usable_mask_slots(uint32_t blinding_slots) const noexcept {
        if (!has_periodic_mask || k_zk <= blinding_slots) return 0ULL;
        return k_zk - static_cast<uint64_t>(blinding_slots);
    }

    uint64_t max_usable_mask_slots(const RegimeParams& regime) const noexcept {
        return max_usable_mask_slots(regime.per_opening_blinding_slots_for(is_online_rate));
    }
};

// Optional persistent PCS GPU workspace & pinned staging arena (also enabled via ARCHZKP_GPU_ARENA=1).
// Retains reusable device allocations across steady-state proofs (e.g. Batch = B) to eliminate
// repeated cudaMalloc/cudaFree driver synchronization stalls.
void set_gpu_arena_enabled(bool enabled) noexcept;
bool is_gpu_arena_enabled() noexcept;
void release_gpu_arena() noexcept;

// ============================================================================
// Fixed-Depth Cap-Layer Merkle Proofs & Domain-Separated Leaf Hashing
// ============================================================================

// Domain-separated leaf hashing (0x00 leaf prefix strictly disjoint from 0x01 internal nodes).
Digest256 hash_master_leaf_fp(const JointMatrixLayout& layout,
                              uint64_t col_idx,
                              const Salt128& salt,
                              const ExtField* periodic_mask_cell,
                              std::span<const Fp> col_vals);

Digest256 hash_master_leaf_ext(const JointMatrixLayout& layout,
                               uint64_t col_idx,
                               const Salt128& salt,
                               const ExtField* periodic_mask_cell,
                               std::span<const ExtField> col_vals);

// Generic 1-indexed fold-tree / blinding-tree leaf hash (0x00 prefix + "AZKPAX2", BLAKE3-256).
Digest256 hash_aux_tree_leaf_ext(uint32_t tree_tag,
                                 uint32_t num_rows,
                                 uint64_t n_code,
                                 uint64_t col_idx,
                                 const Salt128& salt,
                                 std::span<const ExtField> col_vals);

struct CapMerkleOpening {
    uint32_t tree_depth = 0;
    uint32_t cap_depth = 0;
    std::vector<Digest256> cap_nodes;       // Exactly 2^cap_depth digests at depth cap_depth
    std::vector<Salt128> col_salts;         // q_pcs 16-byte column salts
    std::vector<Digest256> sibling_hashes;  // Flat q_pcs * (tree_depth - cap_depth) sibling digests

    static uint32_t effective_cap_depth(uint32_t tree_depth, uint32_t requested_cap_depth) noexcept {
        return (requested_cap_depth <= tree_depth) ? requested_cap_depth : tree_depth;
    }

    static size_t exact_wire_bytes(uint32_t tree_depth, uint32_t cap_depth, uint32_t q_pcs) noexcept {
        const uint32_t h = effective_cap_depth(tree_depth, cap_depth);
        const size_t cap_bytes = (size_t(1) << h) * 32ULL;
        const size_t salt_bytes = static_cast<size_t>(q_pcs) * 16ULL;
        const size_t path_bytes = static_cast<size_t>(q_pcs) * static_cast<size_t>(tree_depth - h) * 32ULL;
        return cap_bytes + salt_bytes + path_bytes;
    }

    void serialize(BinaryWriter& w) const;
    static CapMerkleOpening deserialize(BinaryReader& r,
                                        uint32_t tree_depth,
                                        uint32_t cap_depth,
                                        uint32_t q_pcs);
};

// Extract a fixed-depth cap-layer opening from a 1-indexed Merkle heap of size 2 * n_code.
CapMerkleOpening extract_cap_merkle_opening(std::span<const Digest256> tree_nodes,
                                            uint64_t n_code,
                                            uint32_t requested_cap_depth,
                                            std::span<const uint64_t> col_indices,
                                            std::span<const Salt128> col_salts);

// Verify that cap_nodes hash upward to expected_root.
bool verify_cap_root(const Digest256& expected_root, std::span<const Digest256> cap_nodes);

// Verify cap_nodes -> expected_root AND all q_pcs leaf paths -> cap_nodes.
bool verify_cap_merkle_opening(const Digest256& expected_root,
                               const CapMerkleOpening& opening,
                               std::span<const uint64_t> col_indices,
                               std::span<const Digest256> leaf_hashes);

// ============================================================================
// Committed Joint Master Tree (Prover Secret State + Verifier Handle)
// ============================================================================

// Deterministically derive commitment-time static OOD point z_static in F_{P^3} \ F_P
// from (layout, root) via Transcript("AZKP_STATIC_OOD_V2").
ExtField derive_static_ood_point(const JointMatrixLayout& layout, const Digest256& root);

struct MasterTreeCommitment {
    JointMatrixLayout layout;
    Digest256 root{};
    std::vector<ExtField> static_ood_evals{};
};

// Sorted, non-overlapping segments in an m_rows x k_data row-major matrix.
// Segments can cross row boundaries. Gaps are implicit zeros. Typed codecs use
// native byte order. Packed int20 uses the model's three-byte signed LE encoding.
class CompactFpRowSource {
public:
    enum class Codec : uint8_t {
        FP64, U8, U16, U32, I32_MOD_P, PACKED_INT20_SIGNED,
        PACKED_INT20_BIAS_LO16, PACKED_INT20_BIAS_HI4, IMPLICIT_ZERO,
    };

    struct Segment {
        size_t offset = 0;
        size_t count = 0;
        Codec codec = Codec::IMPLICIT_ZERO;
        std::span<const uint8_t> bytes;
        // Device backing uses the same codec and starts at this segment's offset.
        // A nonzero segment may omit host bytes if it has an owned device allocation.
        const void* device_bytes = nullptr;
        std::shared_ptr<void> device_owner{};
    };

    // Host backing must outlive the source. Pass owners to retain it here.
    // Host FP64 bytes must view live Fp objects. The optional legacy view
    // exposes only FP64 ranges.
    CompactFpRowSource(size_t m_rows, size_t k_data, std::vector<Segment> segments,
                       std::vector<std::shared_ptr<const void>> owners = {},
                       std::span<const Fp> legacy_fp_view = {});

    size_t m_rows() const noexcept { return m_rows_; }
    size_t k_data() const noexcept { return k_data_; }
    std::span<const Fp> legacy_fp_view() const noexcept { return legacy_fp_view_; }
    static size_t bytes_per_element(Codec codec);

    // Stable metadata view. Device-only backing is immutable and stays owned
    // by the source. Evictable host-backed device pointers use DeviceRead.
    std::span<const Segment> segments_in_range(size_t offset, size_t count) const;
    std::span<const Fp> dense_span(size_t offset, size_t count) const;
    // A bounded read may download the requested slice of a device-only segment.
    void read_fp(size_t offset, std::span<Fp> out) const;

    // Worktree A (src/cpu/pcs.cpp). Returns a view only for a nonempty range
    // wholly contained in one host-backed FP64 segment. Invalid ranges return {}.
    std::span<const Fp> try_dense_fp_range(size_t elem_offset, size_t elem_count) const noexcept;

    // Worktree A (src/cpu/pcs.cpp). True if any segment has device backing.
    bool has_device_segments() const noexcept;
    // Worktree A (src/cpu/pcs.cpp). Evicts device copies of host-backed segments.
    // Device-only segments retain their backing. Serialize eviction and promotion
    // with consumers of the segment metadata and outstanding device reads.
    void release_device_segments() noexcept;
    // Worktree A (src/cuda/pcs.cu, CPU-only fallback in src/cpu/pcs.cpp).
    // Uploads missing codec bytes to the current device, preserving the requested
    // free headroom. Returns true once all nonzero segments are resident.
    // A failed promotion leaves existing residency intact.
    bool try_promote_compact_to_device(size_t min_free_headroom_bytes) const;
    bool try_promote_compact_range_to_device(size_t offset, size_t count, size_t min_free_headroom_bytes) const;

private:
    struct DeviceResidency {
        std::mutex mutex;
        std::vector<Segment> segments;
        std::vector<int> active_devices;
        ~DeviceResidency();
    };

public:
    // Pairs pointers with their owners under the residency lock. CUDA readers
    // register the device before unlocking and retain an owner through stream
    // completion when they cache a pointer beyond the lock scope.
    class DeviceRead {
    public:
        DeviceRead(DeviceRead&&) noexcept = default;
        DeviceRead& operator=(DeviceRead&&) = delete;
        DeviceRead(const DeviceRead&) = delete;
        DeviceRead& operator=(const DeviceRead&) = delete;

        std::span<const Segment> segments() const noexcept { return segments_; }
        void mark_cuda_work(int device);
#if defined(ARCHZKP_CUDA_ENABLED)
        void mark_cuda_work();
#endif

    private:
        friend class CompactFpRowSource;
        DeviceRead(std::shared_ptr<DeviceResidency> residency, size_t first, size_t count);
        std::shared_ptr<DeviceResidency> residency_;
        std::unique_lock<std::mutex> lock_;
        std::span<const Segment> segments_;
    };

    DeviceRead lock_device_segments_in_range(size_t offset, size_t count) const;

private:
    friend class JointMasterTree;
    // Worktree A (src/cpu/pcs.cpp). Shared eviction path for const-owned sources.
    void evict_host_backed_device_segments() const noexcept;

    size_t m_rows_;
    size_t k_data_;
    std::vector<Segment> segments_;
    std::vector<std::shared_ptr<const void>> owners_;
    std::span<const Fp> legacy_fp_view_;
    std::shared_ptr<DeviceResidency> residency_;
};

struct ModelVaultHeader;

namespace detail {

struct HostMerkleTiles {
    static constexpr uint32_t kTileHeight = 15U;
    static constexpr size_t kTileLeaves = size_t(1) << kTileHeight;

    AlignedDigestBuffer leaves;
    std::vector<Digest256> upper_nodes;  // 1-indexed heap with one leaf per tile
};

struct StaticMerkleCache;

}  // namespace detail

class JointMasterTree {
public:
    JointMasterTree() = default;

    // Commit heterogeneous base-field (Fp) tables packed into one Joint Master Matrix.
    // Automatically fills per-row PRF blinding tails [k_data .. k_data + b_tail),
    // optional short periodic extension mask row [0 .. k_zk), RS-encodes at rate_inv=8,
    // hashes all salted columns (CPU OpenMP or H100 CUDA), and builds the binary Merkle tree.
    static JointMasterTree commit_fp(const JointMatrixLayout& layout,
                                     const Seed256& prf_seed,
                                     std::span<const std::span<const Fp>> table_datas,
                                     bool prefer_cuda = true);

    static JointMasterTree commit_fp_compact(const JointMatrixLayout& layout,
                                             const Seed256& prf_seed,
                                             std::shared_ptr<const CompactFpRowSource> source,
                                             bool prefer_cuda = true,
                                             uint64_t merkle_keep_reserve = 0);

    static std::pair<JointMasterTree, JointMasterTree> commit_fp_compact_pair(
        const JointMatrixLayout& layout0, const Seed256& prf_seed0,
        const JointMatrixLayout& layout1, const Seed256& prf_seed1,
        std::shared_ptr<const CompactFpRowSource> source, bool prefer_cuda = true);

    // Optional local cache for static Fp trees. The digest callback is evaluated
    // only when the cache file and its authenticated metadata are usable.
    static std::optional<JointMasterTree> load_static_merkle_cache(
        const std::string& vault_dir, const ModelVaultHeader& vault_header, bool is_replica,
        const JointMatrixLayout& layout, const Digest256& expected_root,
        std::span<const ExtField> expected_ood, std::shared_ptr<const CompactFpRowSource> source,
        const std::function<Digest256()>& model_digest, bool prefer_cuda = true);

    bool save_static_merkle_cache(const std::string& vault_dir, const ModelVaultHeader& vault_header,
                                  bool is_replica, const std::function<Digest256()>& model_digest) const;

    // Zero-copy move-in commit overloads for caller-packed m_rows * k_data matrices
    // (eliminates duplicate 13-17 GiB host buffers and single-threaded memcpy!).
    static JointMasterTree commit_fp_owned(const JointMatrixLayout& layout,
                                           const Seed256& prf_seed,
                                           std::vector<Fp>&& packed_data_fp,
                                           bool prefer_cuda = true);

    static JointMasterTree commit_fp_owned(const JointMatrixLayout& layout,
                                           const Seed256& prf_seed,
                                           AlignedFpBuffer&& packed_data_fp,
                                           bool prefer_cuda = true);

    // Zero-copy shared-buffer commit overload: shares caller's packed Fp buffer and optional
    // HBM3-resident matrix without duplicating 64 GiB Host RAM or re-uploading over PCIe.
    static JointMasterTree commit_fp_shared(const JointMatrixLayout& layout,
                                            const Seed256& prf_seed,
                                            std::shared_ptr<AlignedFpBuffer> shared_data,
                                            std::shared_ptr<void> shared_gpu_data_opt = nullptr,
                                            bool prefer_cuda = true);

    // Fused dual-tree shared-buffer commit for two Fp trees over the exact same packed data
    // (e.g. Replica Link master_tree + replica_tree): uploads packed data ONCE over PCIe instead of TWICE
    // and fuses both static OOD anchor evaluations into one PCIe sweep. Falls back seamlessly to sequential commit.
    static std::pair<JointMasterTree, JointMasterTree> commit_fp_dual_pair(
        const JointMatrixLayout& layout0,
        const Seed256& prf_seed0,
        const JointMatrixLayout& layout1,
        const Seed256& prf_seed1,
        AlignedFpBuffer&& packed_data_fp,
        bool prefer_cuda = true);

    // Commit heterogeneous extension-field (ExtField) tables packed into one Joint Master Matrix.
    static JointMasterTree commit_ext(const JointMatrixLayout& layout,
                                      const Seed256& prf_seed,
                                      std::span<const std::span<const ExtField>> table_datas,
                                      bool prefer_cuda = true);

    static JointMasterTree commit_ext_owned(const JointMatrixLayout& layout,
                                            const Seed256& prf_seed,
                                            std::vector<ExtField>&& packed_data_ext,
                                            bool prefer_cuda = true);

    static JointMasterTree commit_ext_owned(const JointMatrixLayout& layout,
                                            const Seed256& prf_seed,
                                            AlignedExtBuffer&& packed_data_ext,
                                            bool prefer_cuda = true);

    const JointMatrixLayout& layout() const noexcept { return layout_; }
    const Digest256& root() const noexcept { return root_; }
    const Seed256& prf_seed() const noexcept { return prf_seed_; }
    const std::vector<ExtField>& static_ood_evals() const noexcept { return static_ood_evals_; }
    MasterTreeCommitment commitment() const { return MasterTreeCommitment{layout_, root_, static_ood_evals_}; }

    // Deterministically compute commitment-time static OOD row evaluations A_0[r](z_static)
    // (length m_rows iff layout_.has_static_ood_anchor, empty otherwise).
    void compute_static_ood_anchor();

    std::vector<Digest256> cap_layer(uint32_t requested_cap_depth) const;

    bool has_compact_source() const noexcept { return compact_source_ != nullptr; }
    const CompactFpRowSource* compact_source() const noexcept { return compact_source_.get(); }

    // Worktree A (src/cpu/pcs.cpp). Promote the shared compact source, if present.
    bool try_promote_compact_to_device(size_t min_free_headroom_bytes) const;
    // Worktree A (src/cpu/pcs.cpp). Evicts host-backed device copies in the shared source.
    void release_compact_device_cache() noexcept;

    // Dense trees expose the full row-major matrix. On compact trees this is
    // a legacy view for FP64 table slices only, or empty when no view was supplied.
    std::span<const Fp> data_fp() const noexcept {
        if (compact_source_) return compact_source_->legacy_fp_view();
        if (data_fp_aligned_) return data_fp_aligned_->span();
        return data_fp_;
    }
    std::shared_ptr<AlignedFpBuffer> data_fp_shared() const noexcept { return data_fp_aligned_; }
    std::span<const ExtField> data_ext() const noexcept {
        if (data_ext_aligned_) return data_ext_aligned_->span();
        return data_ext_;
    }

#if defined(ARCHZKP_CUDA_ENABLED)
    // Optional HBM3-resident packed data slice (populated once during commit when VRAM headroom allows).
    const Fp* device_data_fp() const noexcept {
        return layout_.is_ext ? nullptr : static_cast<const Fp*>(gpu_data_.get());
    }
    const ExtField* device_data_ext() const noexcept {
        return layout_.is_ext ? static_cast<const ExtField*>(gpu_data_.get()) : nullptr;
    }
    std::shared_ptr<void> gpu_data_shared() const noexcept { return gpu_data_; }
    bool gpu_tree_is_half() const noexcept { return gpu_tree_is_half_; }
    void release_device_data() noexcept { gpu_data_.reset(); }
#else
    std::shared_ptr<void> gpu_data_shared() const noexcept { return {}; }
    bool gpu_tree_is_half() const noexcept { return false; }
#endif

    // Access full polynomial coefficients (row-major: m_rows x k_poly; populated for small/medium trees <= 16M elems).
    std::span<const Fp> coeffs_fp() const noexcept { return coeffs_fp_; }
    std::span<const ExtField> coeffs_ext() const noexcept { return coeffs_ext_; }
    std::span<const ExtField> periodic_mask_coeffs() const noexcept { return periodic_mask_coeffs_; }
    // The full host heap is available only for trees stored in that form.
    std::span<const Digest256> tree_nodes() const noexcept;

    // Materialize a single full row [0..k_poly): [0..k_data) data, [k_data..k_msg) zeros, [k_msg..k_poly) blinders.
    void materialize_row_fp(uint64_t row_idx, std::span<Fp> out_k_poly) const;
    void materialize_row_ext(uint64_t row_idx, std::span<ExtField> out_k_poly) const;

    // Extract raw data slice for a logical table_id (length = tables[table_id].num_elems).
    std::vector<Fp> extract_table_fp(uint32_t table_id) const;
    std::vector<ExtField> extract_table_ext(uint32_t table_id) const;

    // Worktree A (src/cpu/pcs.cpp). Logical row-major range in the data matrix.
    // For compact trees this uses the segment-checked query, bypassing the legacy view.
    std::span<const Fp> try_dense_fp_range(size_t elem_offset, size_t elem_count) const noexcept;
    // Worktree A (src/cpu/pcs.cpp). Decode exactly dst.size() elements from the
    // table-local offset. Rejects extension trees, invalid IDs and out-of-table ranges.
    void read_table_fp_range(uint32_t table_id, size_t local_offset, std::span<Fp> dst) const;

    // Evaluate MLE of logical table_id at LSB-first point.
    ExtField eval_table_mle(uint32_t table_id, std::span<const ExtField> point) const;

    // Compute codeword column values at arbitrary col_indices (uses cached codeword if retained,
    // otherwise streams GPU batched polynomial evaluation or OpenMP CPU Horner fallback).
    void open_columns(std::span<const uint64_t> col_indices,
                      uint32_t requested_cap_depth,
                      CapMerkleOpening& merkle_out,
                      std::vector<Fp>& fp_cols_out,
                      std::vector<ExtField>& ext_cols_out,
                      std::vector<ExtField>& periodic_mask_out,
                      int prefer_cuda_override = -1,
                      const ExtField* d_ext_override = nullptr) const;

    bool has_cached_codeword() const noexcept { return !codeword_fp_.empty() || !codeword_ext_.empty(); }

    // Extract ONLY Merkle cap-layer opening + optional periodic mask cells (used with fused dual-tree column evals).
    void open_merkle_and_periodic_only(std::span<const uint64_t> col_indices,
                                       uint32_t requested_cap_depth,
                                       CapMerkleOpening& merkle_out,
                                       std::vector<ExtField>& periodic_mask_out) const;

    void open_merkle_and_periodic_only(std::span<const uint64_t> col_indices,
                                       uint32_t requested_cap_depth,
                                       CapMerkleOpening& merkle_out,
                                       std::vector<ExtField>& periodic_mask_out,
                                       std::span<const Fp> opened_fp,
                                       std::span<const Digest256> sibling_leaves = {}) const;

    // Compute row-weighted combination u = w_row^T * P (length k_poly = k_msg + b_tail).
    std::vector<ExtField> combine_rows(std::span<const ExtField> w_row, bool prefer_cuda = true) const;

private:
    static std::pair<JointMasterTree, JointMasterTree> commit_fp_dual_impl(
        const JointMatrixLayout& layout0, const Seed256& prf_seed0,
        const JointMatrixLayout& layout1, const Seed256& prf_seed1,
        std::shared_ptr<AlignedFpBuffer> shared_data,
        std::shared_ptr<const CompactFpRowSource> compact_source, bool prefer_cuda);

    void finish_commit_fp(uint64_t merkle_keep_reserve = 0);
    void finish_commit_ext();
    CapMerkleOpening extract_merkle_opening(std::span<const uint64_t> col_indices,
                                           std::span<const Salt128> salts,
                                           uint32_t requested_cap_depth,
                                           std::span<const Digest256> sibling_leaves = {}) const;
    CapMerkleOpening checked_merkle_opening(std::span<const uint64_t> col_indices,
                                           std::span<const Salt128> salts, uint32_t cap_depth,
                                           std::span<const Digest256> computed_leaves,
                                           std::span<const Digest256> sibling_leaves = {}) const;

    JointMatrixLayout layout_{};
    Seed256 prf_seed_{};
    Digest256 root_{};
    std::vector<ExtField> static_ood_evals_;  // Length m_rows iff layout_.has_static_ood_anchor
    bool prefer_cuda_ = true;

    std::shared_ptr<const CompactFpRowSource> compact_source_;
    std::vector<Fp> data_fp_;                          // m_rows * k_data if !is_ext (or empty if data_fp_aligned_ used)
    std::shared_ptr<AlignedFpBuffer> data_fp_aligned_; // THP-aligned zero-copy storage for large Fp trees
    std::vector<ExtField> data_ext_;                   // m_rows * k_data if is_ext (or empty if data_ext_aligned_ used)
    std::shared_ptr<AlignedExtBuffer> data_ext_aligned_;
    std::vector<Fp> coeffs_fp_;               // m_rows * k_poly (cached only for small/medium trees)
    std::vector<ExtField> coeffs_ext_;        // m_rows * k_poly (cached only for small/medium trees)
    std::vector<ExtField> periodic_mask_coeffs_;  // k_zk if has_periodic_mask

    // Cached codewords (optional; kept in memory for small/medium trees, evictable for huge trees)
    std::vector<Fp> codeword_fp_;             // m_rows * n_code (or empty if evicted)
    std::vector<ExtField> codeword_ext_;      // m_rows * n_code (or empty if evicted)
    std::vector<ExtField> periodic_mask_cw_;  // n_zk_code if has_periodic_mask

    std::vector<Digest256> tree_nodes_;                  // 2 * n_code 1-indexed binary Merkle heap
    std::shared_ptr<AlignedDigestBuffer> tree_nodes_aligned_;  // THP-aligned zero-fault storage for huge host heaps
    std::shared_ptr<detail::StaticMerkleCache> static_merkle_cache_;
#if defined(ARCHZKP_CUDA_ENABLED)
    std::shared_ptr<void> gpu_tree_nodes_;    // GPU-resident Merkle heap (2*n_code full, or n_code TreeKeep half!)
    bool gpu_tree_is_half_ = false;           // True iff gpu_tree_nodes_ holds TreeKeep [0..n_code) internal nodes only
    std::shared_ptr<void> gpu_data_;          // Optional m_rows * k_data HBM3-resident packed matrix!
    std::shared_ptr<const detail::HostMerkleTiles> host_merkle_tiles_;
#endif
};

// ============================================================================
// Scalar Mask Bank, Hidden Scalar References & BAT-sigma Linear Claim Ledger
// ============================================================================

// Represents a hidden scalar value masked by periodic_mask[slot]:
//   hidden = shown - factor * mask[slot]
struct HiddenScalarRef {
    uint32_t slot = 0;
    ExtField shown = ExtField::zero();
    ExtField factor = ExtField::one();
};

struct TableEvalClaimTerm {
    uint32_t tree_idx = 0;
    uint32_t table_id = 0;
    std::vector<ExtField> point;  // LSB-first MLE point of length layout.tables[table_id].log2_elems
    ExtField coeff = ExtField::one();
};

struct BilinearClaimTerm {
    uint32_t tree_idx = 0;
    std::vector<ExtField> q_row;  // length m_rows
    std::vector<ExtField> q_col;  // length k_data (must be zero on blinding tail)
    ExtField coeff = ExtField::one();
};

// Affine linear form over committed master trees and the shared periodic mask bank:
//   value = const_term
//         + sum_{(slot, c)} c * mask[slot]
//         + sum_{t} t.coeff * eval(Tree[t.tree_idx].Table[t.table_id], t.point)
//         + sum_{b} b.coeff * (b.q_row^T * A_data[b.tree_idx] * b.q_col)
// A recorded claim asserts `value == 0`.
struct LinearForm {
    ExtField const_term = ExtField::zero();
    std::vector<std::pair<uint32_t, ExtField>> mask_terms;
    std::vector<TableEvalClaimTerm> table_terms;
    std::vector<BilinearClaimTerm> bilinear_terms;

    void add_const(ExtField c) noexcept { const_term += c; }
    void add_mask(uint32_t slot, ExtField coeff);
    void add_hidden(const HiddenScalarRef& h, ExtField coeff);
    void add_table_eval(uint32_t tree_idx,
                        uint32_t table_id,
                        std::span<const ExtField> point,
                        ExtField coeff);
    void add_bilinear(uint32_t tree_idx,
                      std::span<const ExtField> q_row,
                      std::span<const ExtField> q_col,
                      ExtField coeff);
    void add_scaled(const LinearForm& other, ExtField scale);

    // Public part pub(f) = const_term; notice pub(f) - f has zero constant term!
    ExtField public_part() const noexcept { return const_term; }
};

// Canonical domain-separated Fiat-Shamir absorption of a complete LinearForm.
void absorb_linear_form(Transcript& tr, std::string_view prefix, const LinearForm& cl);

// ============================================================================
// Recursive 16x Fold + Code-Switch PCS Proof Messages & Sessions
// ============================================================================

struct RowMergeSumCheckProof {
    bool is_masked = false;
    bool has_row_sum_shown = false;
    ExtField row_sum_shown = ExtField::zero();  // Masked partial tree sum S_t + mask[slot_S_t] (if t < T - 1)
    ExtField hs = ExtField::zero();
    // log2_m_rows plain degree-2 rounds: (h(0), h(2)) with h(1) = cur - h(0) omitted!
    std::vector<std::array<ExtField, 2>> round_evals;

    static size_t exact_wire_bytes(uint32_t log2_m_rows,
                                   bool is_masked,
                                   bool has_row_sum_shown) noexcept {
        size_t bytes = has_row_sum_shown ? 24ULL : 0ULL;
        if (log2_m_rows > 0U) {
            bytes += (is_masked ? 24ULL : 0ULL) + static_cast<size_t>(log2_m_rows) * 48ULL;
        }
        return bytes;
    }

    void serialize(BinaryWriter& w) const;
    static RowMergeSumCheckProof deserialize(BinaryReader& r,
                                             uint32_t log2_m_rows,
                                             bool is_masked,
                                             bool has_row_sum_shown);
};

// One recursive F-way (default F=16) Fold + Code-Switch round from K_cur -> K_next = K_cur / F.
struct CodeSwitchRoundProof {
    uint32_t fold_factor = 16;   // Power of 2 (16 in production)
    uint32_t log2_fold = 4;      // log2(fold_factor)
    uint64_t k_next = 0;         // K_cur / fold_factor
    uint64_t n_next = 0;         // rate_inv * k_next

    Digest256 root{};            // Merkle root of (fold_factor + 1)-row tree [U_0..U_{F-1}, B^(r)]
    // log2_fold plain degree-2 rounds reducing sum_s <U_s, Q_s> -> <w^T U, w^T Q>
    // Each round sends (h(0), h(2)); h(1) = cur - h(0) omitted!
    std::vector<std::array<ExtField, 2>> fold_sc_evals;
    ExtField tau_r = ExtField::zero();  // <B^(r), q^(r+1)>

    CapMerkleOpening merkle;            // Fixed-depth Cap-Layer opening at q_pcs columns
    std::vector<ExtField> opened_cols;  // Flat q_pcs * (fold_factor + 1) ExtField cells

    static size_t exact_wire_bytes(uint32_t fold_factor,
                                   uint64_t n_next,
                                   uint32_t cap_depth,
                                   uint32_t q_pcs) noexcept;
    void serialize(BinaryWriter& w) const;
    static CodeSwitchRoundProof deserialize(BinaryReader& r,
                                            uint32_t fold_factor,
                                            uint64_t k_next,
                                            uint64_t n_next,
                                            uint32_t cap_depth,
                                            uint32_t q_pcs);
};

struct TreeOpeningProof {
    RowMergeSumCheckProof row_merge_sc;
    Digest256 b0_root{};                    // Merkle root of 1-row blinding tree B_0 (+ periodic B_1)
    std::vector<ExtField> b0_static_ood;    // 1 ExtField (+24B) iff layout.has_static_ood_anchor: B_{0,t}(z_static)
    ExtField v0_claim = ExtField::zero();   // Serialized iff has_explicit_v0 (tree_idx < num_trees - 1)
    bool has_explicit_v0 = false;
    std::vector<ExtField> ood_evals;        // O = regime.num_ood_samples masked OOD evals u_t^(0)(z_{ood,t})

    std::vector<CodeSwitchRoundProof> rounds;  // Recursive 16x Fold + Code-Switch rounds
    std::vector<ExtField> base_poly;           // Blinded base polynomial coefficients (len K_base)

    CapMerkleOpening master_merkle;
    std::vector<Fp> master_opened_fp;             // q_pcs * m_rows if !is_ext
    std::vector<ExtField> master_opened_ext;      // q_pcs * m_rows if is_ext
    std::vector<ExtField> master_opened_periodic; // q_pcs if has_periodic_mask

    CapMerkleOpening b0_merkle;
    std::vector<ExtField> b0_opened;              // q_pcs cells of B_0
    std::vector<ExtField> b1_opened;              // q_pcs cells of B_1 (if has_periodic_mask)

    static size_t exact_wire_bytes(const JointMatrixLayout& layout,
                                   const RegimeParams& regime,
                                   bool has_mask_tree_in_session,
                                   bool has_explicit_v0) noexcept;

    void serialize(BinaryWriter& w) const;
    static TreeOpeningProof deserialize(BinaryReader& r,
                                        const JointMatrixLayout& layout,
                                        const RegimeParams& regime,
                                        bool has_mask_tree_in_session,
                                        bool has_explicit_v0);
};

struct BatSigmaPcsProof {
    ExtField tau_init = ExtField::zero();      // sum_t <B_{0,t}, q_t> + <B_1, MC_all>
    std::vector<ExtField> m_blind;             // K_zk coefficients of B_1 + lambda_init * M_short
    uint64_t pow_nonce = 0;                    // Fiat-Shamir PoW nonce (regime.pow_bits zero bits)
    std::vector<TreeOpeningProof> tree_proofs; // One per registered Master Tree

    static size_t exact_wire_bytes(std::span<const JointMatrixLayout> layouts,
                                   const RegimeParams& regime) noexcept;

    void serialize(BinaryWriter& w) const;
    static BatSigmaPcsProof deserialize(BinaryReader& r,
                                        std::span<const JointMatrixLayout> layouts,
                                        const RegimeParams& regime);
};

// Determine exact recursive Code-Switch schedule [(fold_factor, k_cur, k_next, b_cur, b_next, n_cur, n_next), ...]
// deterministically from ONLY public (k_msg, b_tail, rate_inv, regime).
struct CodeSwitchStepShape {
    uint32_t fold_factor = 16;
    uint64_t k_cur = 0;
    uint64_t k_next = 0;
    uint64_t b_cur = 0;
    uint64_t b_next = 0;
    uint64_t n_cur = 0;
    uint64_t n_next = 0;

    uint64_t l_cur() const noexcept { return k_cur + b_cur; }
    uint64_t l_next() const noexcept { return k_next + b_next; }
};

std::vector<CodeSwitchStepShape> compute_code_switch_schedule(uint64_t k_msg,
                                                              uint64_t b_tail,
                                                              uint32_t rate_inv,
                                                              const RegimeParams& regime);

std::vector<CodeSwitchStepShape> compute_code_switch_schedule(const JointMatrixLayout& layout,
                                                              const RegimeParams& regime);

std::vector<CodeSwitchStepShape> compute_code_switch_schedule(uint64_t k_msg,
                                                              const RegimeParams& regime);

// Device workspace across Steps 2–4, excluding master commitments and their data.
uint64_t estimate_pcs_online_late_workspace_bytes(std::span<const JointMatrixLayout* const> layouts,
                                                  const RegimeParams& regime);

namespace detail {

inline constexpr uint64_t kCompactDecodeBytes = 64ULL << 20;
inline constexpr uint64_t kCompactDescriptorBytes = 32;
inline constexpr size_t kInlineCompactSegments = 64;
inline constexpr uint64_t kB0SlicedPreferredBytes = 10ULL << 30;
inline constexpr uint64_t kB0SliceLeaves = 1ULL << 23;
inline constexpr uint64_t kB0Headroom = 1ULL << 30;
inline constexpr uint64_t kB0MinUsableBytes = 256ULL << 20;

struct PcsU0Staging {
    uint64_t rows = 0;
    unsigned slots = 0;
    uint64_t bytes = 0;  // Row slots, weights and compact decode scratch.
};

// If the budget is too small, bytes reports the minimum required.
PcsU0Staging plan_pcs_u0_staging(uint64_t rows, uint64_t row_bytes, bool dense_resident,
                                size_t compact_segments, unsigned weight_rows = 1,
                                uint64_t budget = UINT64_MAX) noexcept;
uint64_t pcs_b0_min_workspace_bytes(const JointMatrixLayout& layout) noexcept;

}  // namespace detail

// ============================================================================
// Prover & Verifier Joint PCS Sessions (BAT-sigma + Periodic Mask Bank)
// ============================================================================

class ProverPcsSession {
public:
    ProverPcsSession(const RegimeParams& regime, const Seed256& session_seed, bool prefer_cuda = true);

    const RegimeParams& regime() const noexcept { return regime_; }
    bool prefer_cuda() const noexcept { return prefer_cuda_; }

    // Register a committed JointMasterTree (must outlive finalize_and_prove).
    // Absorbs layout & root into transcript if tr != nullptr.
    uint32_t register_tree(const JointMasterTree* tree, Transcript* tr = nullptr);

    size_t num_trees() const noexcept { return trees_.size(); }
    const JointMasterTree& tree(uint32_t tree_idx) const;
    bool has_mask_tree() const noexcept { return mask_tree_idx_ != UINT32_MAX; }
    uint32_t mask_tree_idx() const noexcept { return mask_tree_idx_; }

    // Shared periodic scalar mask bank operations:
    uint32_t alloc_mask_slots(size_t count);
    ExtField get_mask_value(uint32_t slot) const;
    uint32_t used_mask_slots() const noexcept { return next_mask_slot_; }
    uint64_t max_mask_slots() const noexcept;

    // Mask a private scalar `value` with fresh slot: shown = value + factor * mask[slot].
    HiddenScalarRef mask_scalar(ExtField value, ExtField factor = ExtField::one());

    // Record a BAT-sigma linear claim asserting `claim == 0`.
    void add_claim(LinearForm claim);
    size_t num_claims() const noexcept { return claims_.size(); }
    const std::vector<LinearForm>& claims() const noexcept { return claims_; }

    // Convenience: OpenPublic claim proving eval(tree_idx, table_id, point) == v_pub.
    void add_open_public_claim(uint32_t tree_idx,
                               uint32_t table_id,
                               std::span<const ExtField> point,
                               ExtField v_pub);

    // Run BAT-sigma batching + Row-Merge ZK Sum-Check + 3-Round 16x Recursive Fold + Code-Switch
    // + Fiat-Shamir PoW + Fixed-Depth Cap-Layer Openings.
    BatSigmaPcsProof finalize_and_prove(Transcript& tr);

private:
    RegimeParams regime_;
    Seed256 session_seed_;
    bool prefer_cuda_ = true;
    bool finalized_ = false;

    std::vector<const JointMasterTree*> trees_;
    uint32_t mask_tree_idx_ = UINT32_MAX;
    uint32_t next_mask_slot_ = 0;
    std::vector<LinearForm> claims_;
};

class VerifierPcsSession {
public:
    explicit VerifierPcsSession(const RegimeParams& regime);

    const RegimeParams& regime() const noexcept { return regime_; }

    uint32_t register_tree(const MasterTreeCommitment& comm, Transcript* tr = nullptr);

    size_t num_trees() const noexcept { return trees_.size(); }
    const MasterTreeCommitment& tree(uint32_t tree_idx) const;
    bool has_mask_tree() const noexcept { return mask_tree_idx_ != UINT32_MAX; }
    uint32_t mask_tree_idx() const noexcept { return mask_tree_idx_; }

    uint32_t alloc_mask_slots(size_t count);
    uint32_t used_mask_slots() const noexcept { return next_mask_slot_; }
    uint64_t max_mask_slots() const noexcept;

    void add_claim(LinearForm claim);
    size_t num_claims() const noexcept { return claims_.size(); }
    const std::vector<LinearForm>& claims() const noexcept { return claims_; }

    void add_open_public_claim(uint32_t tree_idx,
                               uint32_t table_id,
                               std::span<const ExtField> point,
                               ExtField v_pub);

    // Verify complete BAT-sigma + Recursive Fold + Code-Switch + PoW + Cap-Layer PCS proof.
    // Throws std::runtime_error on any algebraic, Merkle, PoW, or canonicality violation.
    void finalize_and_verify(const BatSigmaPcsProof& proof, Transcript& tr);

private:
    RegimeParams regime_;
    bool finalized_ = false;

    std::vector<MasterTreeCommitment> trees_;
    uint32_t mask_tree_idx_ = UINT32_MAX;
    uint32_t next_mask_slot_ = 0;
    std::vector<LinearForm> claims_;
};

// ============================================================================
// 32-Byte PRF Seed ModelVault with Atomic POSIX fsync + 0600 Quota Enforcement
// ============================================================================

class QuotaExhaustedError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

struct ModelVaultHeader {
    Seed256 prf_seed{};
    std::string tier_id;
    SecurityRegime regime = SecurityRegime::CA_D2;
    uint32_t pow_bits = 28;
    uint64_t used_queries = 0;
    uint64_t max_queries = 0;  // 0 => permanently sealed master commitment C_{M,0}
    uint32_t cap_depth = 0;
    Digest256 root{};
    std::vector<Digest256> cap_nodes;  // 2^cap_depth digests verified against root
};

class ModelVault {
public:
    explicit ModelVault(std::string dir_path);

    const std::string& dir_path() const noexcept { return dir_path_; }

    // Create a brand-new vault directory with 0600 permissions + fsync + dir fsync.
    // Throws if the vault already exists (prevents quota reset attacks!).
    void create(const ModelVaultHeader& header) const;

    // Load and integrity-check header + quota state + cap_nodes -> root.
    ModelVaultHeader load() const;

    // Atomically lock, verify (used_queries + 1 <= max_queries), increment & fsync BEFORE proving.
    // Returns the 0-based query index consumed (old used_queries).
    // Throws QuotaExhaustedError if sealed (max_queries == 0) or quota exhausted.
    uint64_t consume_query_quota() const;

    uint64_t used_queries() const;
    uint64_t max_queries() const;
    bool is_sealed() const { return max_queries() == 0ULL; }

private:
    std::string dir_path_;
};

// ============================================================================
// CUDA Acceleration Entrypoints (implemented in src/cuda/pcs.cu)
// ============================================================================

#if defined(ARCHZKP_CUDA_ENABLED)
namespace cuda {

// Lazily enforce optional hardware VRAM envelope env vars (ARCHZKP_RESERVE_H100_80G=1, ARCHZKP_VRAM_CAP_MIB=<mib>).
void cuda_ensure_vram_envelope() noexcept;
size_t cuda_vram_envelope_reserved_bytes() noexcept;

size_t cuda_query_free_vram_bytes_with_reclaim(size_t reclaimable_bytes) noexcept;
size_t cuda_query_free_vram_bytes() noexcept;
void cuda_release_compact_decode_scratch() noexcept;
void cuda_release_idle_compact_decode_scratch() noexcept;
void cuda_release_pcs_gpu_arena() noexcept;

// Smallest supported row chunk and one sliced coset for a compact Fp master commit.
uint64_t estimate_pcs_commit_compact_workspace_bytes(const JointMatrixLayout& layout);

// Worktree A (src/cuda/pcs.cu). Decode the logical range into d_out on cuda_stream
// (nullptr selects the default stream). Device segments use D2D reads, host segments
// use bounded H2D staging, and gaps decode to zero. False indicates that the range
// could not be decoded. Keep src, its backing, and d_out alive through stream completion.
bool cuda_decode_compact_fp_range(const CompactFpRowSource& src,
                                  size_t elem_offset,
                                  size_t elem_count,
                                  Fp* d_out,
                                  void* cuda_stream = nullptr);

void cuda_hash_master_leaves_fp(const JointMatrixLayout& layout,
                                std::span<const Fp> codeword_row_major,
                                std::span<const ExtField> periodic_mask_cw,
                                std::span<const Salt128> salts,
                                std::span<Digest256> leaves_out);

void cuda_hash_master_leaves_ext(const JointMatrixLayout& layout,
                                 std::span<const ExtField> codeword_row_major,
                                 std::span<const ExtField> periodic_mask_cw,
                                 std::span<const Salt128> salts,
                                 std::span<Digest256> leaves_out);

void cuda_hash_aux_tree_leaves_ext(uint32_t tree_tag,
                                   uint32_t num_rows,
                                   uint64_t n_code,
                                   std::span<const ExtField> codeword_row_major,
                                   std::span<const Salt128> salts,
                                   std::span<Digest256> leaves_out);

void cuda_combine_rows_fp(std::span<const Fp> coeffs_row_major,
                          size_t m_rows,
                          size_t k_msg,
                          std::span<const ExtField> w_row,
                          std::span<ExtField> out_row);

void cuda_combine_rows_ext(std::span<const ExtField> coeffs_row_major,
                           size_t m_rows,
                           size_t k_msg,
                           std::span<const ExtField> w_row,
                           std::span<ExtField> out_row);

// GPU keyed BLAKE3 PRF generators (bit-exact with PrfDeriver & derive_ext_row_blinder).
void cuda_fill_column_salts(const Seed256& prf_seed,
                            uint32_t tree_id,
                            uint64_t col_start,
                            std::span<Salt128> salts_out);

void cuda_fill_fp_blinders(const Seed256& prf_seed,
                           uint32_t tree_id,
                           uint64_t row_start,
                           uint64_t num_rows,
                           uint64_t b_tail,
                           uint64_t dst_row_stride,
                           std::span<Fp> out_blinders_strided);

void cuda_fill_ext_blinders(const Seed256& prf_seed,
                            uint32_t tree_id,
                            uint64_t row_start,
                            uint64_t num_rows,
                            uint64_t b_tail,
                            uint64_t dst_row_stride,
                            std::span<ExtField> out_blinders_strided);

void cuda_fill_ext_stream_blinders(const Seed256& prf_seed,
                                   uint32_t stream_id,
                                   uint64_t idx_start,
                                   std::span<ExtField> out);

// Streaming GPU column opening at q evaluation points eval_xs[0..q-1] with on-GPU PRF blinders
// (<= 512 MiB VRAM regardless of matrix height; bit-exact with Horner evaluation).
// tail_offset == 0 defaults to k_data; pass layout.k_msg when k_msg > k_data (P_r(X) = A_r(X) + X^{k_msg} R_r(X)).
void cuda_open_columns_fp(const Seed256& prf_seed,
                          uint32_t tree_id,
                          std::span<const Fp> data_fp_row_major,
                          uint64_t m_rows,
                          uint64_t k_data,
                          uint64_t b_tail,
                          std::span<const Fp> eval_xs,
                          std::span<Fp> fp_cols_out,
                          const Fp* d_data_opt = nullptr,
                          uint64_t tail_offset = 0);

void cuda_open_columns_fp(const Seed256& prf_seed,
                          uint32_t tree_id,
                          std::span<const Fp> data_fp_row_major,
                          uint64_t m_rows,
                          uint64_t k_data,
                          uint64_t b_tail,
                          std::span<const Fp> eval_xs,
                          std::span<Fp> fp_cols_out,
                          const Fp* d_data_opt,
                          const CompactFpRowSource* compact_source,
                          uint64_t tail_offset = 0);

bool cuda_open_columns_ext(const Seed256& prf_seed,
                           uint32_t tree_id,
                           std::span<const ExtField> data_ext_row_major,
                           uint64_t m_rows,
                           uint64_t k_data,
                           uint64_t b_tail,
                           std::span<const Fp> eval_xs,
                           std::span<ExtField> ext_cols_out,
                           const ExtField* d_data_opt = nullptr,
                           uint64_t tail_offset = 0);

// Streaming GPU row evaluation at a single extension-field point z in F_{P^3} (with on-GPU PRF blinders)
// for commitment-time static OOD anchoring: out_evals[r] = A_r(z) + z^{tail_offset} * R_r(z).
void cuda_eval_rows_fp_at_ext(const Seed256& prf_seed,
                              uint32_t tree_id,
                              std::span<const Fp> data_fp_row_major,
                              uint64_t m_rows,
                              uint64_t k_data,
                              uint64_t b_tail,
                              ExtField z,
                              std::span<ExtField> out_evals,
                              const Fp* d_data_opt = nullptr,
                              uint64_t tail_offset = 0);

void cuda_eval_rows_fp_at_ext(const Seed256& prf_seed,
                              uint32_t tree_id,
                              std::span<const Fp> data_fp_row_major,
                              uint64_t m_rows,
                              uint64_t k_data,
                              uint64_t b_tail,
                              ExtField z,
                              std::span<ExtField> out_evals,
                              const Fp* d_data_opt,
                              const CompactFpRowSource* compact_source,
                              uint64_t tail_offset = 0);

void cuda_eval_rows_ext_at_ext(const Seed256& prf_seed,
                               uint32_t tree_id,
                               std::span<const ExtField> data_ext_row_major,
                               uint64_t m_rows,
                               uint64_t k_data,
                               uint64_t b_tail,
                               ExtField z,
                               std::span<ExtField> out_evals,
                               const ExtField* d_data_opt = nullptr,
                               uint64_t tail_offset = 0);

// Streaming GPU combine_rows with generated blinders. Returns false if VRAM cannot fit a row.
bool cuda_combine_rows_with_blinders_fp(const Seed256& prf_seed,
                                        uint32_t tree_id,
                                        std::span<const Fp> data_fp_row_major,
                                        uint64_t m_rows,
                                        uint64_t k_data,
                                        uint64_t b_tail,
                                        uint64_t k_msg,
                                        std::span<const ExtField> w_row,
                                        std::span<ExtField> out_row,
                                        const Fp* d_data_opt = nullptr);

bool cuda_combine_rows_with_blinders_fp(const Seed256& prf_seed,
                                        uint32_t tree_id,
                                        std::span<const Fp> data_fp_row_major,
                                        uint64_t m_rows,
                                        uint64_t k_data,
                                        uint64_t b_tail,
                                        uint64_t k_msg,
                                        std::span<const ExtField> w_row,
                                        std::span<ExtField> out_row,
                                        const Fp* d_data_opt,
                                        const CompactFpRowSource* compact_source);

bool cuda_combine_rows_with_blinders_ext(const Seed256& prf_seed,
                                         uint32_t tree_id,
                                         std::span<const ExtField> data_ext_row_major,
                                         uint64_t m_rows,
                                         uint64_t k_data,
                                         uint64_t b_tail,
                                         uint64_t k_msg,
                                         std::span<const ExtField> w_row,
                                         std::span<ExtField> out_row,
                                         const ExtField* d_data_opt = nullptr);

// Multi-query batched GPU streaming matrix-vector row projections:
//   out_dots[r] = sum_{c=0}^{q_col.size()-1} q_col[c] * data[r * row_stride + col_offset + c].
struct RowDotQuery {
    size_t col_offset = 0;
    std::span<const ExtField> q_col;
    std::span<ExtField> out_dots;
};

void cuda_matrix_row_dots_fp(std::span<const Fp> data_row_major,
                             size_t m_rows,
                             size_t row_stride,
                             size_t col_offset,
                             std::span<const ExtField> q_col,
                             std::span<ExtField> out_dots,
                             const Fp* d_data_opt = nullptr);

void cuda_matrix_row_dots_ext(std::span<const ExtField> data_row_major,
                              size_t m_rows,
                              size_t row_stride,
                              size_t col_offset,
                              std::span<const ExtField> q_col,
                              std::span<ExtField> out_dots,
                              const ExtField* d_data_opt = nullptr);

void cuda_matrix_row_dots_batch_fp(std::span<const Fp> data_row_major,
                                   size_t m_rows,
                                   size_t row_stride,
                                   std::span<const RowDotQuery> queries,
                                   const Fp* d_data_opt = nullptr);

void cuda_matrix_row_dots_batch_fp(std::span<const Fp> data_row_major,
                                   size_t m_rows,
                                   size_t row_stride,
                                   std::span<const RowDotQuery> queries,
                                   const Fp* d_data_opt,
                                   const CompactFpRowSource* compact_source);

void cuda_matrix_row_dots_batch_ext(std::span<const ExtField> data_row_major,
                                    size_t m_rows,
                                    size_t row_stride,
                                    std::span<const RowDotQuery> queries,
                                    const ExtField* d_data_opt = nullptr);

// Row-chunked & column-striped streaming Master Tree BLAKE3-256 leaf hasher (< 2 GiB GPU VRAM even at n_code = 2^31).
class CudaMasterLeafHasher {
public:
    static constexpr uint64_t kMaxColStripe = (1ULL << 23);  // 8,388,608 cols default stripe

    explicit CudaMasterLeafHasher(uint64_t max_col_stripe = kMaxColStripe);
    CudaMasterLeafHasher(const CudaMasterLeafHasher&) = delete;
    CudaMasterLeafHasher& operator=(const CudaMasterLeafHasher&) = delete;
    ~CudaMasterLeafHasher();

    void hash_chunk_fp(const JointMatrixLayout& layout,
                       uint64_t chunk_rows,
                       bool is_first,
                       bool is_last,
                       std::span<const Fp> chunk_cw_row_major,
                       std::span<const ExtField> periodic_mask_cw,
                       std::span<const Salt128> salts,
                       std::span<Digest256> leaves_out);

    void hash_chunk_ext(const JointMatrixLayout& layout,
                        uint64_t chunk_rows,
                        bool is_first,
                        bool is_last,
                        std::span<const ExtField> chunk_cw_row_major,
                        std::span<const ExtField> periodic_mask_cw,
                        std::span<const Salt128> salts,
                        std::span<Digest256> leaves_out);

private:
    uint32_t* d_state_cv_ = nullptr;
    std::vector<uint32_t> host_state_cv_;
    uint64_t max_col_stripe_ = kMaxColStripe;
    uint64_t d_state_cols_ = 0;
    uint32_t state_slots_ = 0;
    bool use_host_state_ = false;
    uint64_t n_code_ = 0;
    uint64_t bytes_hashed_ = 0;
};

// Row-chunked streaming row combiner (keeps <= 1 GiB VRAM even for 1B/8B matrices).
class CudaRowCombiner {
public:
    explicit CudaRowCombiner(size_t k_msg);
    CudaRowCombiner(const CudaRowCombiner&) = delete;
    CudaRowCombiner& operator=(const CudaRowCombiner&) = delete;
    ~CudaRowCombiner();

    void add_chunk_fp(std::span<const Fp> chunk_coeffs_row_major,
                      size_t chunk_rows,
                      std::span<const ExtField> w_chunk);

    void add_chunk_ext(std::span<const ExtField> chunk_coeffs_row_major,
                       size_t chunk_rows,
                       std::span<const ExtField> w_chunk);

    void finalize(std::span<ExtField> out_row);

private:
    ExtField* d_accum_ = nullptr;
    size_t k_msg_ = 0;
};

// ============================================================================
// Wave-2 Zero-Bounce In-VRAM Commit, Factored Kronecker RowDots & GPU CodeSwitch
// ============================================================================

struct GpuCommitResult {
    Digest256 root{};
    std::vector<Digest256> host_tree_nodes;          // Populated iff gpu_tree_nodes == nullptr && host_tree_nodes_aligned empty
    AlignedDigestBuffer host_tree_nodes_aligned;     // THP-aligned storage for large host Merkle heaps (>= 16 MiB)
    std::shared_ptr<void> gpu_tree_nodes;            // Non-null iff Merkle heap (2*n_code full or n_code TreeKeep) kept in VRAM
    bool gpu_tree_is_half = false;                   // True iff gpu_tree_nodes holds TreeKeep [0..n_code) internal nodes only
    std::shared_ptr<void> gpu_data;                  // Non-null iff m_rows*k_data packed matrix kept in HBM3
    std::shared_ptr<detail::HostMerkleTiles> host_merkle_tiles;  // Compact host storage for large master trees
};

std::vector<Digest256> cuda_extract_cap_layer_from_gpu_tree(const void* d_tree_nodes,
                                                            uint64_t n_code,
                                                            uint32_t requested_cap_depth);

void cuda_copy_merkle_nodes(const void* d_tree_nodes, size_t offset, std::span<Digest256> nodes);

CapMerkleOpening cuda_extract_cap_merkle_opening_from_gpu_tree(const void* d_tree_nodes,
                                                               uint64_t n_code,
                                                               uint32_t requested_cap_depth,
                                                               std::span<const uint64_t> col_indices,
                                                               std::span<const Salt128> col_salts);

CapMerkleOpening cuda_extract_cap_merkle_opening_from_gpu_half_tree(const void* d_internal_nodes,
                                                                    uint64_t n_code,
                                                                    uint32_t requested_cap_depth,
                                                                    std::span<const uint64_t> col_indices,
                                                                    std::span<const Salt128> col_salts,
                                                                    std::span<const Digest256> sibling_leaf_hashes);

// 100% in-VRAM zero-bounce Master Tree commit (uploads only compact data_fp/data_ext once via pinned staging,
// fills keyed-BLAKE3 blinders/zeros on GPU, runs coset-batched device RS encode, hashes BLAKE3-256 leaves with
// on-the-fly salts, and builds the fused 5-level BLAKE3 Merkle tree directly in GPU VRAM).
// Returns false if free VRAM is too low or leaf depth exceeds SMEM CV-stack cap (caller falls back cleanly).
bool cuda_commit_master_tree_fp(const JointMatrixLayout& layout,
                                const Seed256& prf_seed,
                                std::span<const Fp> data_fp_row_major,
                                std::span<const ExtField> periodic_mask_cw,
                                std::span<Fp> coeffs_out_optional,
                                std::span<Fp> cw_out_optional,
                                bool allow_gpu_resident_tree,
                                GpuCommitResult& result_out,
                                bool allow_gpu_resident_data = true,
                                const Fp* existing_d_data_opt = nullptr);

bool cuda_commit_master_tree_fp(const JointMatrixLayout& layout,
                                const Seed256& prf_seed,
                                std::span<const Fp> data_fp_row_major,
                                std::span<const ExtField> periodic_mask_cw,
                                std::span<Fp> coeffs_out_optional,
                                std::span<Fp> cw_out_optional,
                                bool allow_gpu_resident_tree,
                                GpuCommitResult& result_out,
                                bool allow_gpu_resident_data,
                                const Fp* existing_d_data_opt,
                                const CompactFpRowSource* compact_source,
                                uint64_t merkle_keep_reserve = 0);

bool cuda_commit_master_tree_ext(const JointMatrixLayout& layout,
                                 const Seed256& prf_seed,
                                 std::span<const ExtField> data_ext_row_major,
                                 std::span<const ExtField> periodic_mask_cw,
                                 std::span<ExtField> coeffs_out_optional,
                                 std::span<ExtField> cw_out_optional,
                                 bool allow_gpu_resident_tree,
                                 GpuCommitResult& result_out,
                                 bool allow_gpu_resident_data = true,
                                 const ExtField* existing_d_data_opt = nullptr);

// Fused dual-tree in-VRAM commit for two Fp trees sharing identical `data_fp_row_major` (uploads data ONCE!).
// Returns false if layouts are incompatible or VRAM cannot fit both state buffers (caller falls back to sequential).
bool cuda_commit_master_tree_dual_fp(const JointMatrixLayout& layout0,
                                     const Seed256& prf_seed0,
                                     const JointMatrixLayout& layout1,
                                     const Seed256& prf_seed1,
                                     std::span<const Fp> data_fp_row_major,
                                     bool allow_gpu_resident_tree,
                                     GpuCommitResult& result0_out,
                                     GpuCommitResult& result1_out,
                                     bool allow_gpu_resident_data = true,
                                     const Fp* existing_d_data_opt = nullptr);

bool cuda_commit_master_tree_dual_fp(const JointMatrixLayout& layout0, const Seed256& prf_seed0,
                                     const JointMatrixLayout& layout1, const Seed256& prf_seed1,
                                     std::span<const Fp> data_fp_row_major, bool allow_gpu_resident_tree,
                                     GpuCommitResult& result0_out, GpuCommitResult& result1_out,
                                     bool allow_gpu_resident_data, const Fp* existing_d_data_opt,
                                     const CompactFpRowSource* compact_source);

// Fused dual-tree static OOD evaluation for two Fp trees sharing identical `data_fp_row_major` (1 PCIe sweep!).
void cuda_eval_rows_fp_at_ext_dual(const Seed256& prf_seed0,
                                   uint32_t tree_id0,
                                   uint64_t b_tail0,
                                   ExtField z0,
                                   std::span<ExtField> out_evals0,
                                   const Seed256& prf_seed1,
                                   uint32_t tree_id1,
                                   uint64_t b_tail1,
                                   ExtField z1,
                                   std::span<ExtField> out_evals1,
                                   std::span<const Fp> data_fp_row_major,
                                   uint64_t m_rows,
                                   uint64_t k_data,
                                   const Fp* d_data_opt = nullptr,
                                   uint64_t tail_offset0 = 0,
                                   uint64_t tail_offset1 = 0);

void cuda_eval_rows_fp_at_ext_dual(const Seed256& prf_seed0, uint32_t tree_id0, uint64_t b_tail0,
                                   ExtField z0, std::span<ExtField> out_evals0,
                                   const Seed256& prf_seed1, uint32_t tree_id1, uint64_t b_tail1,
                                   ExtField z1, std::span<ExtField> out_evals1,
                                   std::span<const Fp> data_fp_row_major, uint64_t m_rows, uint64_t k_data,
                                   const Fp* d_data_opt, const CompactFpRowSource* compact_source,
                                   uint64_t tail_offset0 = 0, uint64_t tail_offset1 = 0);

// Fused dual-tree column opening for two Fp trees sharing identical `data_fp_row_major` (1 PCIe sweep!).
void cuda_open_columns_fp_dual(const Seed256& prf_seed0,
                               uint32_t tree_id0,
                               uint64_t b_tail0,
                               std::span<const Fp> eval_xs0,
                               std::span<Fp> fp_cols_out0,
                               const Seed256& prf_seed1,
                               uint32_t tree_id1,
                               uint64_t b_tail1,
                               std::span<const Fp> eval_xs1,
                               std::span<Fp> fp_cols_out1,
                               std::span<const Fp> data_fp_row_major,
                               uint64_t m_rows,
                               uint64_t k_data,
                               const Fp* d_data_opt = nullptr,
                               uint64_t tail_offset0 = 0,
                               uint64_t tail_offset1 = 0);

void cuda_open_columns_fp_dual(const Seed256& prf_seed0,
                               uint32_t tree_id0,
                               uint64_t b_tail0,
                               std::span<const Fp> eval_xs0,
                               std::span<Fp> fp_cols_out0,
                               const Seed256& prf_seed1,
                               uint32_t tree_id1,
                               uint64_t b_tail1,
                               std::span<const Fp> eval_xs1,
                               std::span<Fp> fp_cols_out1,
                               std::span<const Fp> data_fp_row_major,
                               uint64_t m_rows,
                               uint64_t k_data,
                               const Fp* d_data_opt,
                               const CompactFpRowSource* compact_source,
                               uint64_t tail_offset0 = 0,
                               uint64_t tail_offset1 = 0);

// Zero-bounce in-VRAM AuxExtTree commit with coset-folded tail blinding (accepts host h_coeffs OR device d_coeffs_opt;
// each row has length k_msg + b_tail and is RS-encoded onto domain n_code = rate_inv * k_msg).
bool cuda_commit_aux_tree_ext(uint32_t tree_tag,
                              uint32_t num_rows,
                              uint64_t k_msg,
                              uint64_t b_tail,
                              uint32_t rate_inv,
                              const Seed256& prf_seed,
                              std::span<const ExtField> h_coeffs,
                              const ExtField* d_coeffs_opt,
                              std::span<ExtField> cw_out_optional,
                              bool allow_gpu_resident_tree,
                              GpuCommitResult& result_out,
                              uint64_t keep_reserve = 0);

bool cuda_commit_aux_b0_b1_ext(uint32_t tree_tag,
                               uint64_t k_msg,
                               uint64_t b_tail,
                               uint64_t k_zk,
                               uint32_t rate_inv,
                               const Seed256& prf_seed,
                               std::span<const ExtField> h_b0_coeffs,
                               const ExtField* d_b0_coeffs_opt,
                               std::span<const ExtField> h_b1_cw,
                               std::span<ExtField> cw_out_optional,
                               bool allow_gpu_resident_tree,
                               GpuCommitResult& result_out,
                               uint64_t min_free_after_keep_gpu = (16ULL << 30),
                               bool allow_drop_tree_nodes = false);

// Evaluate device-resident ExtField rows [num_rows, k_len] at q base-field points eval_xs -> cols_out[k*num_rows + r].
void cuda_eval_rows_ext_device(const ExtField* d_coeffs,
                               uint64_t num_rows,
                               uint64_t k_len,
                               std::span<const Fp> eval_xs,
                               std::span<ExtField> cols_out);

// Factored Kronecker equality query: <A[r, col_offset .. col_offset + 2^active_bits), eq(active_pt)>.
// Zero 805 MiB host eq_vals allocation and single-pass PCIe matrix upload!
struct TensorDotQuery {
    size_t col_offset = 0;
    uint32_t active_bits = 0;
    std::span<const ExtField> active_pt;  // length == active_bits
    std::span<ExtField> out_dots;         // length >= m_rows
};

void cuda_matrix_row_dots_tensor_batch_fp(std::span<const Fp> data_row_major,
                                          size_t m_rows,
                                          size_t row_stride,
                                          std::span<const TensorDotQuery> queries,
                                          const Fp* d_data_opt = nullptr);

void cuda_matrix_row_dots_tensor_batch_fp(std::span<const Fp> data_row_major,
                                          size_t m_rows,
                                          size_t row_stride,
                                          std::span<const TensorDotQuery> queries,
                                          const Fp* d_data_opt,
                                          const CompactFpRowSource* compact_source);

void cuda_matrix_row_dots_tensor_batch_ext(std::span<const ExtField> data_row_major,
                                           size_t m_rows,
                                           size_t row_stride,
                                           std::span<const TensorDotQuery> queries,
                                           const ExtField* d_data_opt = nullptr);

// Upload a host ExtField matrix once into temporary VRAM (returns empty shared_ptr if VRAM headroom is insufficient).
std::shared_ptr<void> cuda_upload_temp_ext_buffer(std::span<const ExtField> host_data,
                                                  uint64_t min_free_after_bytes);

struct FoldedTensorTerm {
    size_t col_offset = 0;
    uint32_t active_bits = 0;
    std::span<const ExtField> active_pt;  // length == active_bits
    ExtField eff_scale = ExtField::zero();
};

// GPU-resident recursive Code-Switch, Masked OOD Pinning & B_0 workspace for a single tree
// (eliminates host u_cur/q_cur/mat bounces across all 3 regimes: johnson, ca, d3!).
class CudaCodeSwitchWorkspace {
public:
    CudaCodeSwitchWorkspace() = default;
    ~CudaCodeSwitchWorkspace();
    CudaCodeSwitchWorkspace(const CudaCodeSwitchWorkspace&) = delete;
    CudaCodeSwitchWorkspace& operator=(const CudaCodeSwitchWorkspace&) = delete;
    CudaCodeSwitchWorkspace(CudaCodeSwitchWorkspace&& other) noexcept;
    CudaCodeSwitchWorkspace& operator=(CudaCodeSwitchWorkspace&& other) noexcept;

    bool init_tree_b0_and_q(const JointMatrixLayout& layout,
                            const Seed256& hedged_session_seed,
                            uint32_t b0_stream,
                            uint32_t b0_tree_tag,
                            std::span<const ExtField> b1_cw,
                            std::span<const FoldedTensorTerm> tensor_terms,
                            std::span<const std::pair<ExtField, std::span<const ExtField>>> dense_terms,
                            bool allow_gpu_resident_tree,
                            GpuCommitResult& b0_commit_out,
                            ExtField& b0_dot_q_out,
                            uint64_t min_free_after_keep_gpu = (16ULL << 30),
                            uint64_t min_free_after_state = 0);

    ExtField form_u0_fp(const Seed256& tree_prf_seed,
                        uint32_t tree_id,
                        std::span<const Fp> data_fp_row_major,
                        uint64_t m_rows,
                        uint64_t k_data,
                        uint64_t b_tail,
                        std::span<const ExtField> w_row,
                        ExtField lambda_init,
                        const Fp* d_data_opt = nullptr);

    ExtField form_u0_fp(const Seed256& tree_prf_seed,
                        uint32_t tree_id,
                        std::span<const Fp> data_fp_row_major,
                        uint64_t m_rows,
                        uint64_t k_data,
                        uint64_t b_tail,
                        std::span<const ExtField> w_row,
                        ExtField lambda_init,
                        const Fp* d_data_opt,
                        const CompactFpRowSource* compact_source);

    ExtField form_u0_ext(const Seed256& tree_prf_seed,
                         uint32_t tree_id,
                         std::span<const ExtField> data_ext_row_major,
                         uint64_t m_rows,
                         uint64_t k_data,
                         uint64_t b_tail,
                         std::span<const ExtField> w_row,
                         ExtField lambda_init,
                         const ExtField* d_data_opt = nullptr);

    // Fused dual-tree form_u0_fp for two active GPU workspaces sharing identical packed `data_fp_row_major`
    // (uploads `data_fp_row_major` ONCE over PCIe instead of TWICE!).
    static std::pair<ExtField, ExtField> form_u0_fp_pair(
        CudaCodeSwitchWorkspace& ws0,
        const Seed256& prf_seed0,
        uint32_t tree_id0,
        uint64_t b_tail0,
        std::span<const ExtField> w_row0,
        CudaCodeSwitchWorkspace& ws1,
        const Seed256& prf_seed1,
        uint32_t tree_id1,
        uint64_t b_tail1,
        std::span<const ExtField> w_row1,
        std::span<const Fp> data_fp_row_major,
        uint64_t m_rows,
        uint64_t k_data,
        ExtField lambda_init,
        const Fp* d_data_opt = nullptr);

    static std::pair<ExtField, ExtField> form_u0_fp_pair(
        CudaCodeSwitchWorkspace& ws0,
        const Seed256& prf_seed0,
        uint32_t tree_id0,
        uint64_t b_tail0,
        std::span<const ExtField> w_row0,
        CudaCodeSwitchWorkspace& ws1,
        const Seed256& prf_seed1,
        uint32_t tree_id1,
        uint64_t b_tail1,
        std::span<const ExtField> w_row1,
        std::span<const Fp> data_fp_row_major,
        uint64_t m_rows,
        uint64_t k_data,
        ExtField lambda_init,
        const Fp* d_data_opt,
        const CompactFpRowSource* compact_source);

    // Masked & Static OOD Pinning (II.1, --regime=johnson) directly in HBM3:
    //   eval_b0_ood(z_static): evaluates B_{0,t}(z_static) = sum_c d_b0_[c] * z_static^c on GPU (Step 2).
    //   eval_u0_ood(z_ood): evaluates y_ood = sum_{c=0}^{k_msg-1} d_u_cur_[c] * z_ood^c on GPU.
    //   add_ood_pin(alpha_ood, z_ood): updates d_q_cur_[c] += alpha_ood * z_ood^c for c in [0..k_msg) on GPU.
    ExtField eval_b0_ood(ExtField z_static) const;
    ExtField eval_u0_ood(ExtField z_ood) const;
    void add_ood_pin(ExtField alpha_ood, ExtField z_ood);

    // Download current (d_u_cur_, d_q_cur_) of length l_cur to host for graceful CPU fallback (LOW #2).
    void download_current_state(uint64_t l_cur,
                                std::vector<ExtField>& u_cur_out,
                                std::vector<ExtField>& q_cur_out) const;

    bool begin_fold_round(uint32_t fold_factor,
                          uint64_t l_cur,
                          uint64_t k_next,
                          uint64_t b_next,
                          uint32_t rate_inv,
                          std::span<const ExtField> q_pad_tail,
                          const Seed256& hedged_session_seed,
                          uint32_t br_stream,
                          uint32_t fold_tree_tag,
                          uint64_t keep_reserve,
                          GpuCommitResult& fold_commit_out,
                          std::shared_ptr<void>& gpu_fold_coeffs_out,
                          std::vector<ExtField>& host_fold_coeffs_out);

    void fold_sc_evals(uint32_t cur_rows, uint64_t l_next,
                       ExtField& h0_out, ExtField& h1_out, ExtField& h2_out);

    void fold_sc_step(uint32_t cur_rows, uint64_t l_next, ExtField gb);

    ExtField compute_tau_r(uint32_t fold_factor, uint64_t l_next);

    void finish_fold_round(uint32_t fold_factor, uint64_t l_next, ExtField lam_r);

    void extract_base(uint64_t l_base, std::vector<ExtField>& base_poly_out, std::vector<ExtField>& q_base_out);

    void open_b0_columns(std::span<const Fp> eval_xs, std::span<ExtField> out_evals) const;

    // Copy resident d_b0_ coefficients (length k_poly) to host.
    void download_b0(std::vector<ExtField>& b0_out) const;

    // Recompute B_0 (+ optional B_1) Merkle tree on GPU from resident d_b0_ and extract cap-layer opening
    // when Step 2 dropped the persistent B_0 Merkle heap to preserve VRAM for Step 3 Code-Switch.
    // Releases any remaining Step-3 fold buffers first; returns false if VRAM is still too tight so caller can fall back to CPU.
    bool recompute_and_open_b0_merkle(uint32_t tree_tag,
                                      uint64_t k_zk,
                                      uint32_t rate_inv,
                                      const Seed256& hedged_session_seed,
                                      std::span<const ExtField> b1_cw,
                                      uint32_t cap_depth,
                                      std::span<const uint64_t> col_indices,
                                      std::span<const Salt128> col_salts,
                                      const Digest256& expected_root,
                                      CapMerkleOpening& opening_out);

    void release_fold_buffers() noexcept;
    void release_all() noexcept;

    bool active() const noexcept { return active_; }

private:
    bool active_ = false;
    int device_ = 0;
    uint64_t k_msg_ = 0;
    uint64_t b_tail_ = 0;
    uint64_t k_poly_ = 0;
    uint64_t k_data_ = 0;
    size_t b0_bytes_ = 0;
    size_t u_cur_bytes_ = 0;
    size_t q_cur_bytes_ = 0;
    size_t mat_bytes_ = 0;
    size_t u_alt_bytes_ = 0;
    size_t q_alt_bytes_ = 0;
    ExtField* d_b0_ = nullptr;
    ExtField* d_u_cur_ = nullptr;
    ExtField* d_q_cur_ = nullptr;
    ExtField* d_mat_ = nullptr;
    std::shared_ptr<void> mat_hold_;
    ExtField* d_u_alt_ = nullptr;
    ExtField* d_q_alt_ = nullptr;
    size_t mat_cap_ = 0;
    size_t u_alt_cap_ = 0;
    size_t q_alt_cap_ = 0;
    bool u_in_mat_ = false;
    bool u_in_alt_ = false;
    bool q_in_alt_ = false;
    bool u_deinterleaved_ = false;
    bool q_deinterleaved_ = false;
    uint32_t deinterleaved_f_ = 0;
    uint64_t deinterleaved_l_next_ = 0;
};

}  // namespace cuda
#endif

}  // namespace archzkp
