#include "archzkp/pcs/pcs.hpp"
#include "archzkp/vm/vm.hpp"

#include <algorithm>
#include <atomic>
#include <bit>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>

#if defined(_OPENMP)
#include <omp.h>
#endif

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

#if !defined(_WIN32)
#include <cerrno>
#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>
#if defined(__linux__)
#include <sys/mman.h>
#include <sys/syscall.h>
#endif
#else
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <malloc.h>
#include <windows.h>
#endif

namespace archzkp {

#if defined(ARCHZKP_CUDA_ENABLED)
namespace cuda {
void cuda_read_compact_fp_range(const CompactFpRowSource&, size_t, std::span<Fp>);
void cuda_synchronize_compact_reads(std::span<const int>) noexcept;
bool cuda_export_merkle_cache(const void*, size_t, size_t, bool,
                              const std::function<bool(std::span<const Digest256>)>&);
void cuda_open_b0_cached_codeword(const void*, uint64_t, uint32_t,
                                 std::span<const uint64_t>, std::span<ExtField>);
}  // namespace cuda
#endif

// ============================================================================
// AlignedBuffer<T> Implementation (2 MiB THP + Parallel First-Touch)
// ============================================================================

template <typename T>
AlignedBuffer<T>::AlignedBuffer(size_t count, bool zero_init_parallel) : count_(count) {
    if (count == 0ULL) return;
    const size_t raw_bytes = count * sizeof(T);
    const size_t align = (raw_bytes >= (2ULL << 20)) ? (2ULL << 20) : 64ULL;
    const size_t alloc_bytes = ((raw_bytes + align - 1ULL) / align) * align;
#if defined(_WIN32)
    ptr_ = static_cast<T*>(_aligned_malloc(alloc_bytes, align));
#else
    if (posix_memalign(reinterpret_cast<void**>(&ptr_), align, alloc_bytes) != 0) {
        ptr_ = nullptr;
    }
#if defined(__linux__) && defined(MADV_HUGEPAGE)
    if (ptr_ != nullptr && align == (2ULL << 20)) {
        (void)madvise(ptr_, alloc_bytes, MADV_HUGEPAGE);
    }
#endif
#endif
    if (ptr_ == nullptr) {
        count_ = 0ULL;
        throw std::bad_alloc();
    }
    if (zero_init_parallel) {
        zero_parallel();
    }
}

template <typename T>
void AlignedBuffer<T>::reset() noexcept {
    if (ptr_ != nullptr) {
#if defined(_WIN32)
        _aligned_free(ptr_);
#else
        std::free(ptr_);
#endif
        ptr_ = nullptr;
        count_ = 0ULL;
    }
}

template <typename T>
void AlignedBuffer<T>::zero_parallel() noexcept {
    if (ptr_ == nullptr || count_ == 0ULL) return;
    const size_t bytes = count_ * sizeof(T);
#if defined(_OPENMP)
    if (bytes >= (1ULL << 20)) {
        auto* dst = reinterpret_cast<uint8_t*>(ptr_);
        constexpr size_t kChunk = 2ULL << 20;
        const size_t nchunks = (bytes + kChunk - 1ULL) / kChunk;
#pragma omp parallel for schedule(static)
        for (int64_t ci = 0; ci < static_cast<int64_t>(nchunks); ++ci) {
            const size_t off = static_cast<size_t>(ci) * kChunk;
            const size_t len = std::min(kChunk, bytes - off);
            std::memset(dst + off, 0, len);
        }
        return;
    }
#endif
    std::memset(static_cast<void*>(ptr_), 0, bytes);
}

template class AlignedBuffer<Fp>;
template class AlignedBuffer<ExtField>;
template class AlignedBuffer<Digest256>;

namespace {
static bool archzkp_profile_enabled() noexcept {
    static const bool enabled = []() noexcept {
        const char* env = std::getenv("ARCHZKP_PROFILE");
        return env != nullptr && env[0] != '\0' && std::strcmp(env, "0") != 0;
    }();
    return enabled;
}

std::atomic<bool>& gpu_arena_flag() noexcept {
    static std::atomic<bool> flag = []() noexcept {
        const char* env = std::getenv("ARCHZKP_GPU_ARENA");
        return env != nullptr && env[0] != '\0' && std::strcmp(env, "0") != 0;
    }();
    return flag;
}
}  // namespace

void set_gpu_arena_enabled(bool enabled) noexcept {
    gpu_arena_flag().store(enabled, std::memory_order_relaxed);
    if (!enabled) {
        release_gpu_arena();
    }
}

bool is_gpu_arena_enabled() noexcept {
    return gpu_arena_flag().load(std::memory_order_relaxed);
}

void release_gpu_arena() noexcept {
#if defined(ARCHZKP_CUDA_ENABLED)
    cuda::cuda_release_pcs_gpu_arena();
#endif
}

size_t CompactFpRowSource::bytes_per_element(Codec codec) {
    switch (codec) {
        case Codec::FP64: return sizeof(Fp);
        case Codec::U8: return 1;
        case Codec::U16: return 2;
        case Codec::U32:
        case Codec::I32_MOD_P: return 4;
        case Codec::PACKED_INT20_SIGNED:
        case Codec::PACKED_INT20_BIAS_LO16:
        case Codec::PACKED_INT20_BIAS_HI4: return 3;
        case Codec::IMPLICIT_ZERO: return 0;
    }
    throw std::invalid_argument("Unknown compact Fp codec");
}

CompactFpRowSource::CompactFpRowSource(size_t m_rows, size_t k_data, std::vector<Segment> segments,
                                       std::vector<std::shared_ptr<const void>> owners,
                                       std::span<const Fp> legacy_fp_view)
    : m_rows_(m_rows), k_data_(k_data), segments_(segments), owners_(std::move(owners)),
      legacy_fp_view_(legacy_fp_view), residency_(std::make_shared<DeviceResidency>()) {
    ARCHZKP_CHECK(m_rows_ > 0 && k_data_ <= SIZE_MAX / m_rows_);
    const size_t size = m_rows_ * k_data_;
    ARCHZKP_CHECK(legacy_fp_view_.empty() || legacy_fp_view_.size() == size);
    size_t end = 0;
    for (auto& segment : segments_) {
        ARCHZKP_CHECK(end <= segment.offset && segment.offset <= size &&
                      segment.count > 0 && segment.count <= size - segment.offset);
        const size_t width = bytes_per_element(segment.codec);
        ARCHZKP_CHECK(segment.count <= SIZE_MAX / std::max<size_t>(1, width));
        ARCHZKP_CHECK(segment.bytes.size() == segment.count * width ||
                      (segment.bytes.empty() && segment.device_bytes && segment.device_owner));
        ARCHZKP_CHECK(!segment.device_bytes || (width != 0 && segment.device_owner));
        if (segment.codec == Codec::FP64 && !segment.bytes.empty()) {
            ARCHZKP_CHECK(reinterpret_cast<uintptr_t>(segment.bytes.data()) % alignof(Fp) == 0);
        }
        if (!segment.bytes.empty()) {
            segment.device_bytes = nullptr;
            segment.device_owner.reset();
        }
        end = segment.offset + segment.count;
    }
    residency_->segments = std::move(segments);
}

std::span<const CompactFpRowSource::Segment> CompactFpRowSource::segments_in_range(
        size_t offset, size_t count) const {
    ARCHZKP_CHECK(offset <= m_rows_ * k_data_ && count <= m_rows_ * k_data_ - offset);
    if (count == 0 || segments_.empty()) return {};
    const auto first = std::partition_point(segments_.begin(), segments_.end(), [&](const Segment& s) {
        return s.offset + s.count <= offset;
    });
    const auto last = std::partition_point(first, segments_.end(), [&](const Segment& s) {
        return s.offset < offset + count;
    });
    return {first, last};
}

std::span<const Fp> CompactFpRowSource::dense_span(size_t offset, size_t count) const {
    ARCHZKP_CHECK(offset <= m_rows_ * k_data_ && count <= m_rows_ * k_data_ - offset);
    return try_dense_fp_range(offset, count);
}

std::span<const Fp> CompactFpRowSource::try_dense_fp_range(size_t offset, size_t count) const noexcept {
    const size_t total = m_rows_ * k_data_;
    if (count == 0 || offset >= total || count > total - offset) return {};
    const auto it = std::partition_point(segments_.begin(), segments_.end(), [offset](const Segment& s) {
        return s.offset + s.count <= offset;
    });
    if (it != segments_.end() && it->codec == Codec::FP64 && !it->bytes.empty() &&
        offset >= it->offset && count <= it->offset + it->count - offset) {
        return {reinterpret_cast<const Fp*>(it->bytes.data()) + (offset - it->offset), count};
    }
    return {};
}

CompactFpRowSource::DeviceResidency::~DeviceResidency() {
#if defined(ARCHZKP_CUDA_ENABLED)
    cuda::cuda_synchronize_compact_reads(active_devices);
#endif
}

CompactFpRowSource::DeviceRead::DeviceRead(std::shared_ptr<DeviceResidency> residency, size_t first, size_t count)
    : residency_(std::move(residency)), lock_(residency_->mutex),
      segments_(std::span<const Segment>(residency_->segments).subspan(first, count)) {}

void CompactFpRowSource::DeviceRead::mark_cuda_work(int device) {
    auto& active = residency_->active_devices;
    if (std::find(active.begin(), active.end(), device) == active.end()) active.push_back(device);
}

CompactFpRowSource::DeviceRead CompactFpRowSource::lock_device_segments_in_range(size_t offset, size_t count) const {
    const auto range = segments_in_range(offset, count);
    const size_t first = range.empty() ? 0 : static_cast<size_t>(range.data() - segments_.data());
    return DeviceRead(residency_, first, range.size());
}

bool CompactFpRowSource::has_device_segments() const noexcept {
    std::lock_guard lock(residency_->mutex);
    const auto& segments = residency_->segments;
    return std::any_of(segments.begin(), segments.end(), [](const Segment& segment) {
        return segment.device_bytes != nullptr;
    });
}

void CompactFpRowSource::evict_host_backed_device_segments() const noexcept {
    std::lock_guard lock(residency_->mutex);
    auto& segments = residency_->segments;
    if (std::none_of(segments.begin(), segments.end(), [](const Segment& segment) {
            return !segment.bytes.empty() && segment.device_bytes;
        })) return;
#if defined(ARCHZKP_CUDA_ENABLED)
    cuda::cuda_synchronize_compact_reads(residency_->active_devices);
#endif
    residency_->active_devices.clear();
    for (auto& segment : segments) {
        if (!segment.bytes.empty()) {
            segment.device_bytes = nullptr;
            segment.device_owner.reset();
        }
    }
}

void CompactFpRowSource::release_device_segments() noexcept {
    evict_host_backed_device_segments();
}

#if !defined(ARCHZKP_CUDA_ENABLED)
bool CompactFpRowSource::try_promote_compact_to_device(size_t) const {
    return false;
}

bool CompactFpRowSource::try_promote_compact_range_to_device(size_t, size_t, size_t) const {
    return false;
}
#endif

void CompactFpRowSource::read_fp(size_t offset, std::span<Fp> out) const {
    const auto segments = segments_in_range(offset, out.size());
    size_t filled = 0;
    for (const auto& s : segments) {
        const size_t first = std::max(offset, s.offset);
        const size_t len = std::min(offset + out.size(), s.offset + s.count) - first;
        const size_t dst_offset = first - offset;
        if (filled < dst_offset) std::fill_n(out.data() + filled, dst_offset - filled, Fp::zero());
        auto dst = out.subspan(dst_offset, len);
        const size_t width = bytes_per_element(s.codec);
        if (s.codec == Codec::IMPLICIT_ZERO) {
            std::fill(dst.begin(), dst.end(), Fp::zero());
        } else if (s.bytes.empty()) {
#if defined(ARCHZKP_CUDA_ENABLED)
            cuda::cuda_read_compact_fp_range(*this, first, dst);
#else
            throw std::runtime_error("CompactFpRowSource: device-only range requires CUDA");
#endif
        } else {
            const uint8_t* src = s.bytes.data() + (first - s.offset) * width;
            auto read_int = [&]<typename T>() {
                for (size_t i = 0; i < len; ++i) {
                    T v;
                    std::memcpy(&v, src + i * sizeof(T), sizeof(T));
                    if constexpr (std::is_signed_v<T>) {
                        dst[i] = Fp::from_signed(v);
                    } else {
                        dst[i] = Fp::from_raw_unchecked(v);
                    }
                }
            };
            auto read_weight = [&]<Codec codec>() {
                for (size_t i = 0; i < len; ++i) {
                    const int32_t w = unpack_i24_3bytes(src + i * 3);
                    if constexpr (codec == Codec::PACKED_INT20_SIGNED) {
                        dst[i] = Fp::from_signed(w);
                    } else {
                        const auto bias = static_cast<uint32_t>(w + (1 << 19));
                        if constexpr (codec == Codec::PACKED_INT20_BIAS_LO16) {
                            dst[i] = Fp::from_raw_unchecked(bias & 0xffffU);
                        } else {
                            dst[i] = Fp::from_raw_unchecked(bias >> 16);
                        }
                    }
                }
            };
            switch (s.codec) {
                case Codec::FP64: std::memcpy(dst.data(), src, len * sizeof(Fp)); break;
                case Codec::U8: read_int.template operator()<uint8_t>(); break;
                case Codec::U16: read_int.template operator()<uint16_t>(); break;
                case Codec::U32: read_int.template operator()<uint32_t>(); break;
                case Codec::I32_MOD_P: read_int.template operator()<int32_t>(); break;
                case Codec::PACKED_INT20_SIGNED:
                    read_weight.template operator()<Codec::PACKED_INT20_SIGNED>(); break;
                case Codec::PACKED_INT20_BIAS_LO16:
                    read_weight.template operator()<Codec::PACKED_INT20_BIAS_LO16>(); break;
                case Codec::PACKED_INT20_BIAS_HI4:
                    read_weight.template operator()<Codec::PACKED_INT20_BIAS_HI4>(); break;
                case Codec::IMPLICIT_ZERO: break;
            }
        }
        filled = dst_offset + len;
    }
    if (filled < out.size()) std::fill_n(out.data() + filled, out.size() - filled, Fp::zero());
}

namespace {

constexpr uint64_t kMaxCachedCodewordElems = 1ULL << 25;  // 32M elements
constexpr uint64_t kMaxCachedCoeffsElems = 1ULL << 24;    // 16M elements (128 MiB Fp); larger trees stream PRF tails
constexpr uint64_t kStreamChunkBytes = 1024ULL * 1024ULL * 1024ULL;  // <= 1 GiB CPU / <= 2 GiB H200 RS chunk
constexpr char kVaultHdrMagic[8] = {'A', 'Z', 'K', 'P', 'V', 'L', 'T', '2'};
constexpr char kVaultQuotaMagic[8] = {'A', 'Z', 'K', 'P', 'Q', 'T', 'A', '2'};

// Collision-free, domain-separated extension-field row blinder PRF ("AZKP_PRF_ER2") over keyed BLAKE3-XOF.
// Matches dev_derive_ext_row_blinder in src/cuda/pcs.cu bit-for-bit (192B keyed XOF -> 3 x 512-bit mod P).
ExtField derive_ext_row_blinder(const Seed256& seed,
                                uint32_t tree_id,
                                uint64_t row_idx,
                                uint64_t blinder_idx) {
    static constexpr uint8_t kTag[12] = {'A', 'Z', 'K', 'P', '_', 'P', 'R', 'F', '_', 'E', 'R', '2'};
    Blake3State st;
    st.init_keyed(seed);
    st.update(kTag);
    st.update_u32_le(tree_id);
    st.update_u64_le(row_idx);
    st.update_u64_le(blinder_idx);
    std::array<uint8_t, 192> xof{};
    st.finalize(xof);
    Digest512 d0{}, d1{}, d2{};
    std::memcpy(d0.data(), xof.data() + 0, 64);
    std::memcpy(d1.data(), xof.data() + 64, 64);
    std::memcpy(d2.data(), xof.data() + 128, 64);
    return ExtField(reduce_512_mod_p(d0), reduce_512_mod_p(d1), reduce_512_mod_p(d2));
}

struct StreamChunkSpec {
    uint64_t row_start = 0;
    uint64_t chunk_rows = 0;
    bool is_first = false;
    bool is_last = false;
};

inline uint32_t host_popcount_u64_pcs(uint64_t x) noexcept {
    uint32_t c = 0U;
    while (x != 0ULL) {
        x &= (x - 1ULL);
        ++c;
    }
    return c;
}

inline uint32_t compute_blake3_state_slots_host(uint64_t total_leaf_bytes) noexcept {
    if (total_leaf_bytes <= 1024ULL) return 1U;
    const uint64_t total_chunks = (total_leaf_bytes + 1023ULL) / 1024ULL;
    uint64_t max_completed = total_chunks - 1ULL;
    uint32_t bits = 0U;
    while (max_completed > 0ULL) {
        max_completed >>= 1U;
        ++bits;
    }
    return bits + 1U;
}

// Plan block-aligned streaming row chunks so every non-final chunk lands on an exact 128B (and 64B BLAKE3) boundary.
// Guaranteed: for every non-final chunk, row_start + chunk_rows < m_rows and (bytes_hashed % 64) == 0.
std::vector<StreamChunkSpec> compute_stream_chunks(uint64_t m_rows,
                                                   uint64_t n_code,
                                                   bool is_ext,
                                                   bool has_periodic_mask,
                                                   uint64_t chunk_budget_bytes = kStreamChunkBytes) {
    ARCHZKP_CHECK(m_rows >= 1ULL && n_code >= 1ULL);
    const uint64_t elem_bytes = is_ext ? 24ULL : 8ULL;
    const uint64_t first_align =
        !is_ext ? (has_periodic_mask ? 5ULL : 8ULL) : (has_periodic_mask ? 7ULL : 8ULL);
    const uint64_t row_cw_bytes = n_code * elem_bytes;
    uint64_t max_rows = (row_cw_bytes >= chunk_budget_bytes) ? 16ULL : (chunk_budget_bytes / row_cw_bytes);
    if (max_rows < 16ULL) max_rows = 16ULL;
    max_rows = (max_rows / 16ULL) * 16ULL;

    std::vector<StreamChunkSpec> chunks;
    if (m_rows <= max_rows) {
        chunks.push_back(StreamChunkSpec{0ULL, m_rows, true, true});
        return chunks;
    }

    // Chunk 0: first_align + 16*k <= max_rows and strictly < m_rows
    uint64_t c0 = first_align;
    while (c0 + 16ULL <= max_rows && c0 + 16ULL < m_rows) {
        c0 += 16ULL;
    }
    chunks.push_back(StreamChunkSpec{0ULL, c0, true, false});
    uint64_t r = c0;
    while (r < m_rows) {
        const uint64_t rem = m_rows - r;
        if (rem <= max_rows) {
            chunks.push_back(StreamChunkSpec{r, rem, false, true});
            break;
        }
        chunks.push_back(StreamChunkSpec{r, max_rows, false, false});
        r += max_rows;
    }
    return chunks;
}

// Compact streaming host BLAKE3-256 compressor with planar CV-stack checkpointing matching
// official BLAKE3 & src/cuda/pcs.cu bit-for-bit across arbitrary 64B-aligned chunk boundaries.
struct HostStreamBlake3 {
    static constexpr uint32_t kIv[8] = {
        0x6A09E667U, 0xBB67AE85U, 0x3C6EF372U, 0xA54FF53AU,
        0x510E527FU, 0x9B05688CU, 0x1F83D9ABU, 0x5BE0CD19U,
    };
    static constexpr uint32_t kChunkStart = 1U;
    static constexpr uint32_t kChunkEnd = 2U;
    static constexpr uint32_t kParent = 4U;
    static constexpr uint32_t kRoot = 8U;

    uint32_t cv[8]{};
    uint64_t chunk_counter = 0;
    uint8_t buf[64]{};
    uint32_t buflen = 0;
    uint32_t block_in_chunk = 0;
    uint32_t cv_stack[32][8]{};
    uint32_t cv_stack_len = 0;

    static inline uint32_t rotr32(uint32_t x, uint32_t n) noexcept {
        return (x >> n) | (x << (32U - n));
    }

    static inline void g(uint32_t s[16], int a, int b, int c, int d, uint32_t mx, uint32_t my) noexcept {
        s[a] = s[a] + s[b] + mx;
        s[d] = rotr32(s[d] ^ s[a], 16U);
        s[c] = s[c] + s[d];
        s[b] = rotr32(s[b] ^ s[c], 12U);
        s[a] = s[a] + s[b] + my;
        s[d] = rotr32(s[d] ^ s[a], 8U);
        s[c] = s[c] + s[d];
        s[b] = rotr32(s[b] ^ s[c], 7U);
    }

    static inline void round_fn(uint32_t s[16], const uint32_t m[16]) noexcept {
        g(s, 0, 4, 8, 12, m[0], m[1]);
        g(s, 1, 5, 9, 13, m[2], m[3]);
        g(s, 2, 6, 10, 14, m[4], m[5]);
        g(s, 3, 7, 11, 15, m[6], m[7]);
        g(s, 0, 5, 10, 15, m[8], m[9]);
        g(s, 1, 6, 11, 12, m[10], m[11]);
        g(s, 2, 7, 8, 13, m[12], m[13]);
        g(s, 3, 4, 9, 14, m[14], m[15]);
    }

    static inline void permute_msg(uint32_t m[16]) noexcept {
        static constexpr uint8_t kPerm[16] = {2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8};
        uint32_t t[16];
        for (int i = 0; i < 16; ++i) t[i] = m[kPerm[i]];
        for (int i = 0; i < 16; ++i) m[i] = t[i];
    }

    static inline void compress_in_place(uint32_t cv_io[8],
                                         const uint32_t msg_in[16],
                                         uint64_t counter,
                                         uint32_t block_len,
                                         uint32_t flags) noexcept {
        uint32_t m[16];
        for (int i = 0; i < 16; ++i) m[i] = msg_in[i];
        uint32_t s[16] = {
            cv_io[0], cv_io[1], cv_io[2], cv_io[3],
            cv_io[4], cv_io[5], cv_io[6], cv_io[7],
            kIv[0],   kIv[1],   kIv[2],   kIv[3],
            static_cast<uint32_t>(counter),
            static_cast<uint32_t>(counter >> 32),
            block_len,
            flags,
        };
        round_fn(s, m); permute_msg(m);
        round_fn(s, m); permute_msg(m);
        round_fn(s, m); permute_msg(m);
        round_fn(s, m); permute_msg(m);
        round_fn(s, m); permute_msg(m);
        round_fn(s, m); permute_msg(m);
        round_fn(s, m);
        for (int i = 0; i < 8; ++i) cv_io[i] = s[i] ^ s[i + 8];
    }

    static inline void load_block_u32(const uint8_t blk[64], uint32_t m[16]) noexcept {
        for (int i = 0; i < 16; ++i) {
            const uint8_t* p = blk + 4 * i;
            m[i] = static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
                   (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
        }
    }

    void init() noexcept {
        for (int i = 0; i < 8; ++i) cv[i] = kIv[i];
        chunk_counter = 0ULL;
        buflen = 0U;
        block_in_chunk = 0U;
        cv_stack_len = 0U;
    }

    void init_from_state(const uint32_t* planar_state_cv,
                         uint64_t n_code,
                         uint64_t col,
                         uint64_t prev_bytes) noexcept {
        chunk_counter = prev_bytes >> 10U;
        block_in_chunk = static_cast<uint32_t>((prev_bytes >> 6U) & 15ULL);
        buflen = 0U;
        cv_stack_len = host_popcount_u64_pcs(chunk_counter);
        if (block_in_chunk == 0U) {
            for (int i = 0; i < 8; ++i) cv[i] = kIv[i];
        } else {
            const uint32_t* src = planar_state_cv + col * 8ULL;
            for (int i = 0; i < 8; ++i) cv[i] = src[i];
        }
        for (uint32_t s = 0U; s < cv_stack_len; ++s) {
            const uint32_t* src = planar_state_cv + (static_cast<uint64_t>(s + 1U) * n_code + col) * 8ULL;
            for (int i = 0; i < 8; ++i) cv_stack[s][i] = src[i];
        }
    }

    void compress_nonfinal_block(const uint8_t blk[64]) noexcept {
        uint32_t m[16];
        load_block_u32(blk, m);
        uint32_t flags = (block_in_chunk == 0U) ? kChunkStart : 0U;
        if (block_in_chunk == 15U) flags |= kChunkEnd;
        compress_in_place(cv, m, chunk_counter, 64U, flags);
        if (block_in_chunk == 15U) {
            ++chunk_counter;
            uint64_t total_chunks = chunk_counter;
            while ((total_chunks & 1ULL) == 0ULL) {
                --cv_stack_len;
                uint32_t pm[16];
                for (int w = 0; w < 8; ++w) {
                    pm[w] = cv_stack[cv_stack_len][w];
                    pm[w + 8] = cv[w];
                    cv[w] = kIv[w];
                }
                compress_in_place(cv, pm, 0ULL, 64U, kParent);
                total_chunks >>= 1U;
            }
            for (int w = 0; w < 8; ++w) {
                cv_stack[cv_stack_len][w] = cv[w];
                cv[w] = kIv[w];
            }
            ++cv_stack_len;
            block_in_chunk = 0U;
        } else {
            ++block_in_chunk;
        }
    }

    void update_bytes(const uint8_t* data, size_t len) noexcept {
        for (size_t i = 0; i < len; ++i) {
            if (buflen == 64U) {
                compress_nonfinal_block(buf);
                buflen = 0U;
            }
            buf[buflen++] = data[i];
        }
    }

    void update_u32_le(uint32_t v) noexcept {
        uint8_t b[4] = {static_cast<uint8_t>(v), static_cast<uint8_t>(v >> 8),
                        static_cast<uint8_t>(v >> 16), static_cast<uint8_t>(v >> 24)};
        update_bytes(b, 4);
    }

    void update_u64_le(uint64_t v) noexcept {
        uint8_t b[8] = {static_cast<uint8_t>(v), static_cast<uint8_t>(v >> 8),
                        static_cast<uint8_t>(v >> 16), static_cast<uint8_t>(v >> 24),
                        static_cast<uint8_t>(v >> 32), static_cast<uint8_t>(v >> 40),
                        static_cast<uint8_t>(v >> 48), static_cast<uint8_t>(v >> 56)};
        update_bytes(b, 8);
    }

    void flush_nonfinal(uint32_t* planar_state_cv, uint64_t n_code, uint64_t col) noexcept {
        if (buflen == 64U) {
            compress_nonfinal_block(buf);
            buflen = 0U;
        }
        if (block_in_chunk > 0U) {
            uint32_t* dst = planar_state_cv + col * 8ULL;
            for (int i = 0; i < 8; ++i) dst[i] = cv[i];
        }
        for (uint32_t s = 0U; s < cv_stack_len; ++s) {
            uint32_t* dst = planar_state_cv + (static_cast<uint64_t>(s + 1U) * n_code + col) * 8ULL;
            for (int i = 0; i < 8; ++i) dst[i] = cv_stack[s][i];
        }
    }

    Digest256 finalize_256() noexcept {
        for (uint32_t i = buflen; i < 64U; ++i) buf[i] = 0U;
        uint32_t m[16];
        load_block_u32(buf, m);
        uint32_t flags = ((block_in_chunk == 0U) ? kChunkStart : 0U) | kChunkEnd;
        if (cv_stack_len == 0U) flags |= kRoot;
        compress_in_place(cv, m, chunk_counter, buflen, flags);
        while (cv_stack_len > 0U) {
            --cv_stack_len;
            uint32_t pm[16];
            for (int w = 0; w < 8; ++w) {
                pm[w] = cv_stack[cv_stack_len][w];
                pm[w + 8] = cv[w];
                cv[w] = kIv[w];
            }
            const uint32_t pflags = kParent | ((cv_stack_len == 0U) ? kRoot : 0U);
            compress_in_place(cv, pm, 0ULL, 64U, pflags);
        }
        Digest256 out{};
        for (int i = 0; i < 8; ++i) {
            const uint32_t w = cv[i];
            out[static_cast<size_t>(4 * i + 0)] = static_cast<uint8_t>(w & 0xFFU);
            out[static_cast<size_t>(4 * i + 1)] = static_cast<uint8_t>((w >> 8) & 0xFFU);
            out[static_cast<size_t>(4 * i + 2)] = static_cast<uint8_t>((w >> 16) & 0xFFU);
            out[static_cast<size_t>(4 * i + 3)] = static_cast<uint8_t>((w >> 24) & 0xFFU);
        }
        return out;
    }
};

// Deterministically sample z_ood in E \ D_{0,t} (distinct from prev_z and non-zero).
// Since every element of D_{0,t} = <omega_{n_code}> lies in the base field F_P (c1 == 0 && c2 == 0),
// (!z.c1.is_zero() || !z.c2.is_zero()) already guarantees z not in D_{0,t} in O(1) (retry prob 1/P^2).
inline ExtField squeeze_ext_ood(Transcript& tr,
                                std::string_view label,
                                uint64_t n_code,
                                std::span<const ExtField> prev_z) {
    for (uint64_t attempt = 0;; ++attempt) {
        std::string lbl(label);
        if (attempt > 0ULL) {
            lbl += "#";
            lbl += std::to_string(attempt);
        }
        const ExtField z = tr.squeeze_ext(lbl);
        const bool outside_domain =
            (!z.c1.is_zero() || !z.c2.is_zero()) ||
            (!z.is_zero() && z.pow(n_code) != ExtField::one());
        if (!outside_domain) continue;
        bool dup = false;
        for (const ExtField& pz : prev_z) {
            if (z == pz) {
                dup = true;
                break;
            }
        }
        if (!dup) return z;
    }
}

// Parallel 2-way ILP block Horner evaluation of P in E[X] at an extension-field point z in E.
ExtField eval_univariate_ext_parallel(std::span<const ExtField> coeffs, ExtField z) noexcept {
    const size_t n = coeffs.size();
    if (n == 0) return ExtField::zero();
    if (n < 4096) {
        return eval_univariate_ext(coeffs, z);
    }
    constexpr size_t kBlk = 4096;
    const size_t nb = (n + kBlk - 1) / kBlk;
    const ExtField z2 = z * z;
    std::vector<ExtField> parts(nb, ExtField::zero());
#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
    for (int64_t bi = 0; bi < static_cast<int64_t>(nb); ++bi) {
        const size_t s0 = static_cast<size_t>(bi) * kBlk;
        const size_t len = std::min(kBlk, n - s0);
        const ExtField* ptr = coeffs.data() + s0;
        ExtField ev = ExtField::zero();
        ExtField od = ExtField::zero();
        size_t i = len;
        if (i & 1U) {
            ev = ptr[--i];
        }
        while (i > 0) {
            od = od * z2 + ptr[i - 1];
            ev = ev * z2 + ptr[i - 2];
            i -= 2;
        }
        parts[static_cast<size_t>(bi)] = ev + od * z;
    }
    const ExtField z_step = z.pow(kBlk);
    ExtField acc = parts[nb - 1];
    for (size_t b = nb - 1; b > 0; --b) {
        acc = acc * z_step + parts[b - 1];
    }
    return acc;
}

// 2-way ILP Horner evaluation of P in F_P[X] at an extension-field point z in E.
ExtField eval_univariate_fp_at_ext_ilp2(std::span<const Fp> coeffs, ExtField z) noexcept {
    const size_t n = coeffs.size();
    if (n == 0) return ExtField::zero();
    const ExtField z2 = z * z;
    ExtField ev = ExtField::zero();
    ExtField od = ExtField::zero();
    size_t i = n;
    if (i & 1U) {
        ev.c0 = coeffs[--i];
    }
    while (i > 0) {
        od = od * z2;
        od.c0 += coeffs[i - 1];
        ev = ev * z2;
        ev.c0 += coeffs[i - 2];
        i -= 2;
    }
    return ev + od * z;
}

ExtField eval_univariate_fp_at_ext_parallel(std::span<const Fp> coeffs, ExtField z) noexcept {
    const size_t n = coeffs.size();
    if (n < 4096) {
        return eval_univariate_fp_at_ext_ilp2(coeffs, z);
    }
    constexpr size_t kBlk = 4096;
    const size_t nb = (n + kBlk - 1) / kBlk;
    std::vector<ExtField> parts(nb, ExtField::zero());
#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
    for (int64_t bi = 0; bi < static_cast<int64_t>(nb); ++bi) {
        const size_t s0 = static_cast<size_t>(bi) * kBlk;
        const size_t len = std::min(kBlk, n - s0);
        parts[static_cast<size_t>(bi)] =
            eval_univariate_fp_at_ext_ilp2(std::span<const Fp>(coeffs.data() + s0, len), z);
    }
    const ExtField z_step = z.pow(kBlk);
    ExtField acc = parts[nb - 1];
    for (size_t b = nb - 1; b > 0; --b) {
        acc = acc * z_step + parts[b - 1];
    }
    return acc;
}

// Parallel addition q[c] += alpha * z^c for c = 0 .. q.size() - 1.
void add_scaled_geom_powers_parallel(std::span<ExtField> q, ExtField alpha, ExtField z) noexcept {
    const size_t n = q.size();
    if (n == 0 || alpha.is_zero()) return;
    if (n < 4096) {
        ExtField cur = alpha;
        for (size_t c = 0; c < n; ++c) {
            q[c] += cur;
            cur *= z;
        }
        return;
    }
    constexpr size_t kBlk = 4096;
    const size_t nb = (n + kBlk - 1) / kBlk;
    const ExtField z_step = z.pow(kBlk);
    std::vector<ExtField> starts(nb);
    ExtField cur_start = alpha;
    for (size_t b = 0; b < nb; ++b) {
        starts[b] = cur_start;
        cur_start *= z_step;
    }
    const ExtField z2 = z * z;
#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
    for (int64_t bi = 0; bi < static_cast<int64_t>(nb); ++bi) {
        const size_t s0 = static_cast<size_t>(bi) * kBlk;
        const size_t len = std::min(kBlk, n - s0);
        ExtField p0 = starts[static_cast<size_t>(bi)];
        ExtField p1 = p0 * z;
        size_t j = 0;
        for (; j + 2 <= len; j += 2) {
            q[s0 + j] += p0;
            q[s0 + j + 1] += p1;
            p0 *= z2;
            p1 *= z2;
        }
        if (j < len) {
            q[s0 + j] += p0;
        }
    }
}

inline ExtField squeeze_ext_nonzero(Transcript& tr, std::string_view label) {
    for (uint64_t attempt = 0;; ++attempt) {
        std::string lbl(label);
        if (attempt > 0ULL) {
            lbl += "#";
            lbl += std::to_string(attempt);
        }
        const ExtField e = tr.squeeze_ext(lbl);
        if (!e.is_zero()) {
            return e;
        }
    }
}

// Exact zero-bias uniform integer in [0, bound) where bound is a power of 2.
inline uint64_t squeeze_uniform_pow2(Transcript& tr, std::string_view label, uint64_t bound) {
    if (bound <= 1ULL) return 0ULL;
    ARCHZKP_CHECK(is_pow2_u64(bound));
    return tr.squeeze_u64(label) & (bound - 1ULL);
}

// Evaluate degree-2 polynomial given values at {0, 1, 2} at x in E:
//   p(x) = v0 * (x-1)(x-2)/2 - v1 * x(x-2) + v2 * x(x-1)/2
inline ExtField eval_quad_012(ExtField v0, ExtField v1, ExtField v2, ExtField x) {
    static const Fp kInv2 = Fp::from_raw_unchecked(2ULL).inv();
    const ExtField one = ExtField::one();
    const ExtField two(Fp::from_raw_unchecked(2ULL));
    const ExtField xm1 = x - one;
    const ExtField xm2 = x - two;
    const ExtField l0 = (xm1 * xm2) * kInv2;
    const ExtField l1 = -(x * xm2);
    const ExtField l2 = (x * xm1) * kInv2;
    return v0 * l0 + v1 * l1 + v2 * l2;
}

inline ExtField eq_at_points_local(std::span<const ExtField> a, std::span<const ExtField> b) {
    ARCHZKP_CHECK(a.size() == b.size());
    ExtField acc = ExtField::one();
    const ExtField one = ExtField::one();
    for (size_t i = 0; i < a.size(); ++i) {
        acc *= (a[i] * b[i] + (one - a[i]) * (one - b[i]));
    }
    return acc;
}

// Compute inner product sum_r w[r] * a[r] where a is Fp and w is ExtField.
// Uses 160-bit delayed Goldilocks accumulation (1 reduction instead of 3*n reductions).
inline ExtField dot_ext_fp(std::span<const ExtField> w, std::span<const Fp> a) {
    ARCHZKP_CHECK(w.size() == a.size());
    detail::WideAcc acc0{}, acc1{}, acc2{};
    const size_t n = w.size();
    for (size_t i = 0; i < n; ++i) {
        const uint64_t av = a[i].v;
        acc0.add_mul(w[i].c0.v, av);
        acc1.add_mul(w[i].c1.v, av);
        acc2.add_mul(w[i].c2.v, av);
    }
    return ExtField(
        Fp::from_raw_unchecked(detail::reduce160_raw(acc0.lo, acc0.hi, acc0.carry)),
        Fp::from_raw_unchecked(detail::reduce160_raw(acc1.lo, acc1.hi, acc1.carry)),
        Fp::from_raw_unchecked(detail::reduce160_raw(acc2.lo, acc2.hi, acc2.carry)));
}

// Evaluate P(x) for P in E[X] at a base-field point x in F_P (3x fewer F_P muls than ExtField * ExtField).
inline ExtField eval_univariate_ext_at_fp(std::span<const ExtField> coeffs, Fp x) noexcept {
    ExtField acc = ExtField::zero();
    for (size_t i = coeffs.size(); i > 0; --i) {
        acc = acc * x + coeffs[i - 1];
    }
    return acc;
}

// GPU-VRAM-guarded RS row encoders: if free GPU VRAM cannot hold a 4 GiB monolithic batch on huge n_code >= 2^28,
// dynamically sub-batch row-by-row on GPU or fall back gracefully to OpenMP CPU NTT without OOMing.
void rs_encode_rows_fp_vram_safe(std::span<const Fp> coeffs_row_major,
                                 size_t num_rows,
                                 size_t k_msg,
                                 uint32_t rate_inv,
                                 std::span<Fp> codewords_row_major_out,
                                 bool prefer_cuda) {
#if defined(ARCHZKP_CUDA_ENABLED)
    if (prefer_cuda && num_rows > 0 && k_msg > 1 && is_cuda_available()) {
        const uint64_t n_code = static_cast<uint64_t>(k_msg) * static_cast<uint64_t>(rate_inv);
        const uint64_t row_ws = (2ULL * n_code + static_cast<uint64_t>(k_msg)) * sizeof(Fp);
        constexpr uint64_t kHeadroom = 256ULL * 1024ULL * 1024ULL;
        const uint64_t free_vram = static_cast<uint64_t>(cuda::cuda_query_free_vram_bytes());
        if (free_vram <= kHeadroom || row_ws > free_vram - kHeadroom) {
            rs_encode_rows_fp(coeffs_row_major, num_rows, k_msg, rate_inv, codewords_row_major_out, false);
            return;
        }
        const uint64_t usable = free_vram - kHeadroom;
        if (usable < (4ULL << 30)) {
            const size_t step =
                static_cast<size_t>(std::max<uint64_t>(1ULL, usable / std::max<uint64_t>(1ULL, row_ws)));
            if (step < num_rows) {
                for (size_t r0 = 0; r0 < num_rows; r0 += step) {
                    const size_t cnt = std::min(step, num_rows - r0);
                    rs_encode_rows_fp(
                        coeffs_row_major.subspan(r0 * k_msg, cnt * k_msg),
                        cnt, k_msg, rate_inv,
                        codewords_row_major_out.subspan(r0 * static_cast<size_t>(n_code),
                                                        cnt * static_cast<size_t>(n_code)),
                        true);
                }
                return;
            }
        }
    }
#endif
    rs_encode_rows_fp(coeffs_row_major, num_rows, k_msg, rate_inv, codewords_row_major_out, prefer_cuda);
}

void rs_encode_rows_ext_vram_safe(std::span<const ExtField> coeffs_row_major,
                                  size_t num_rows,
                                  size_t k_msg,
                                  uint32_t rate_inv,
                                  std::span<ExtField> codewords_row_major_out,
                                  bool prefer_cuda) {
#if defined(ARCHZKP_CUDA_ENABLED)
    if (prefer_cuda && num_rows > 0 && k_msg > 1 && is_cuda_available()) {
        const uint64_t n_code = static_cast<uint64_t>(k_msg) * static_cast<uint64_t>(rate_inv);
        const uint64_t row_ws = (2ULL * n_code + static_cast<uint64_t>(k_msg)) * sizeof(ExtField);
        constexpr uint64_t kHeadroom = 256ULL * 1024ULL * 1024ULL;
        const uint64_t free_vram = static_cast<uint64_t>(cuda::cuda_query_free_vram_bytes());
        if (free_vram <= kHeadroom || row_ws > free_vram - kHeadroom) {
            rs_encode_rows_ext(coeffs_row_major, num_rows, k_msg, rate_inv, codewords_row_major_out, false);
            return;
        }
        const uint64_t usable = free_vram - kHeadroom;
        if (usable < (4ULL << 30)) {
            const size_t step =
                static_cast<size_t>(std::max<uint64_t>(1ULL, usable / std::max<uint64_t>(1ULL, row_ws)));
            if (step < num_rows) {
                for (size_t r0 = 0; r0 < num_rows; r0 += step) {
                    const size_t cnt = std::min(step, num_rows - r0);
                    rs_encode_rows_ext(
                        coeffs_row_major.subspan(r0 * k_msg, cnt * k_msg),
                        cnt, k_msg, rate_inv,
                        codewords_row_major_out.subspan(r0 * static_cast<size_t>(n_code),
                                                        cnt * static_cast<size_t>(n_code)),
                        true);
                }
                return;
            }
        }
    }
#endif
    rs_encode_rows_ext(coeffs_row_major, num_rows, k_msg, rate_inv, codewords_row_major_out, prefer_cuda);
}

#if defined(ARCHZKP_CUDA_ENABLED)
uint64_t estimate_cuda_master_hash_vram(const JointMatrixLayout& layout,
                                        std::span<const StreamChunkSpec> chunks,
                                        uint64_t elem_bytes,
                                        uint64_t free_vram) noexcept {
    const uint64_t kMaxCwStripeBytes =
        (free_vram >= (12ULL << 30)) ? (2ULL << 30) : (1ULL << 30);
    constexpr uint64_t kHeadroom = 256ULL * 1024ULL * 1024ULL;
    const uint64_t max_col_stripe = cuda::CudaMasterLeafHasher::kMaxColStripe;
    const uint64_t n_code = layout.n_code;
    const bool multi_chunk = (chunks.size() > 1);
    const bool use_host_state = multi_chunk && (n_code > max_col_stripe);
    const uint64_t total_leaf_bytes =
        (layout.has_periodic_mask ? 88ULL : 64ULL) + layout.m_rows * elem_bytes;
    const uint64_t state_slots = compute_blake3_state_slots_host(total_leaf_bytes);

    uint64_t peak = 0ULL;
    uint64_t max_d_state_cols = 0ULL;
    for (const auto& ch : chunks) {
        const uint64_t row_bytes = std::max<uint64_t>(1ULL, ch.chunk_rows * elem_bytes);
        const uint64_t max_cw_cols = std::max<uint64_t>(1ULL, kMaxCwStripeBytes / row_bytes);
        const uint64_t eff_stripe = std::min<uint64_t>({n_code, max_col_stripe, max_cw_cols});
        if (multi_chunk) {
            const uint64_t st_cols = use_host_state ? eff_stripe : n_code;
            if (st_cols > max_d_state_cols) max_d_state_cols = st_cols;
        }
        uint64_t chunk_ws = max_d_state_cols * state_slots * 32ULL;
        chunk_ws += eff_stripe * (ch.chunk_rows * elem_bytes);
        if (ch.is_first) {
            chunk_ws += eff_stripe * 16ULL;
            if (layout.has_periodic_mask) {
                const uint64_t pm_cols =
                    (layout.n_zk_code > max_col_stripe) ? eff_stripe : layout.n_zk_code;
                chunk_ws += pm_cols * sizeof(ExtField);
            }
        }
        if (ch.is_last) {
            chunk_ws += eff_stripe * 32ULL;
        }
        if (chunk_ws > peak) peak = chunk_ws;
    }
    return peak + kHeadroom;
}

bool can_use_cuda_master_leaf_hash(const JointMatrixLayout& layout,
                                   std::span<const StreamChunkSpec> chunks,
                                   uint64_t elem_bytes) noexcept {
    const uint64_t total_leaf_bytes =
        (layout.has_periodic_mask ? 88ULL : 64ULL) + layout.m_rows * elem_bytes;
    if (compute_blake3_state_slots_host(total_leaf_bytes) > 15U) {
        return false;
    }
    const uint64_t free_vram = static_cast<uint64_t>(cuda::cuda_query_free_vram_bytes());
    const uint64_t req_vram = estimate_cuda_master_hash_vram(layout, chunks, elem_bytes, free_vram);
    return free_vram >= req_vram;
}

bool can_use_cuda_aux_leaf_hash(uint32_t num_rows, uint64_t n_code) noexcept {
    const uint64_t total_leaf_bytes = 48ULL + static_cast<uint64_t>(num_rows) * 24ULL;
    if (compute_blake3_state_slots_host(total_leaf_bytes) > 15U) {
        return false;
    }
    const uint64_t free_vram = static_cast<uint64_t>(cuda::cuda_query_free_vram_bytes());
    const uint64_t kMaxCwStripeBytes =
        (free_vram >= (12ULL << 30)) ? (2ULL << 30) : (1ULL << 30);
    constexpr uint64_t kHeadroom = 256ULL * 1024ULL * 1024ULL;
    const uint64_t row_bytes = std::max<uint64_t>(1ULL, static_cast<uint64_t>(num_rows) * sizeof(ExtField));
    const uint64_t max_cw_cols = std::max<uint64_t>(1ULL, kMaxCwStripeBytes / row_bytes);
    const uint64_t eff_stripe = std::min<uint64_t>({n_code, cuda::CudaMasterLeafHasher::kMaxColStripe, max_cw_cols});
    const uint64_t req_vram =
        eff_stripe * (static_cast<uint64_t>(num_rows) * sizeof(ExtField) + 16ULL + 32ULL) + kHeadroom;
    return free_vram >= req_vram;
}
#endif

void build_merkle_tree_vram_safe(std::span<const Digest256> leaves,
                                 std::vector<Digest256>& tree_nodes_out,
                                 bool prefer_cuda) {
    bool use_cuda_merkle = prefer_cuda;
#if defined(ARCHZKP_CUDA_ENABLED)
    if (use_cuda_merkle && leaves.size() >= 2 && is_cuda_available()) {
        constexpr uint64_t kHeadroom = 256ULL * 1024ULL * 1024ULL;
        const uint64_t free_vram = static_cast<uint64_t>(cuda::cuda_query_free_vram_bytes());
        if (free_vram <= kHeadroom + 4096ULL) {
            use_cuda_merkle = false;
        }
    }
#endif
    build_merkle_tree_from_leaves(leaves, tree_nodes_out, use_cuda_merkle);
}

// 4-way ILP-pipelined batch Horner evaluation of P in F_P[X] at q base-field points xs[0..q-1].
void eval_univariate_fp_batch(std::span<const Fp> coeffs,
                              std::span<const Fp> xs,
                              std::span<Fp> out) noexcept {
    const size_t q = xs.size();
    const size_t k = coeffs.size();
    if (k == 0) {
        std::fill(out.begin(), out.end(), Fp::zero());
        return;
    }
    size_t idx = 0;
    for (; idx + 4 <= q; idx += 4) {
        const Fp x0 = xs[idx + 0];
        const Fp x1 = xs[idx + 1];
        const Fp x2 = xs[idx + 2];
        const Fp x3 = xs[idx + 3];
        const Fp top = coeffs[k - 1];
        Fp a0 = top, a1 = top, a2 = top, a3 = top;
        for (size_t i = k - 1; i > 0; --i) {
            const Fp c = coeffs[i - 1];
            a0 = a0 * x0 + c;
            a1 = a1 * x1 + c;
            a2 = a2 * x2 + c;
            a3 = a3 * x3 + c;
        }
        out[idx + 0] = a0;
        out[idx + 1] = a1;
        out[idx + 2] = a2;
        out[idx + 3] = a3;
    }
    for (; idx < q; ++idx) {
        out[idx] = eval_univariate_fp(coeffs, xs[idx]);
    }
}

// 4-way ILP-pipelined batch Horner evaluation of P in E[X] at q base-field points xs[0..q-1].
// Zero heap allocation, zero OpenMP thread-pool jitter, L2-cache resident on coeffs.
void eval_univariate_ext_at_fp_batch(std::span<const ExtField> coeffs,
                                     std::span<const Fp> xs,
                                     std::span<ExtField> out) noexcept {
    const size_t q = xs.size();
    const size_t k = coeffs.size();
    if (k == 0) {
        std::fill(out.begin(), out.end(), ExtField::zero());
        return;
    }
    size_t idx = 0;
    for (; idx + 4 <= q; idx += 4) {
        const Fp x0 = xs[idx + 0];
        const Fp x1 = xs[idx + 1];
        const Fp x2 = xs[idx + 2];
        const Fp x3 = xs[idx + 3];
        const ExtField top = coeffs[k - 1];
        ExtField a0 = top, a1 = top, a2 = top, a3 = top;
        for (size_t i = k - 1; i > 0; --i) {
            const ExtField c = coeffs[i - 1];
            a0 = a0 * x0 + c;
            a1 = a1 * x1 + c;
            a2 = a2 * x2 + c;
            a3 = a3 * x3 + c;
        }
        out[idx + 0] = a0;
        out[idx + 1] = a1;
        out[idx + 2] = a2;
        out[idx + 3] = a3;
    }
    for (; idx < q; ++idx) {
        out[idx] = eval_univariate_ext_at_fp(coeffs, xs[idx]);
    }
}

// Direct coset-folded RS encoder on CPU for row polynomials P_r(X) = A_r(X) + X^{k_msg} R_r(X)
// of exact length k_poly = k_msg + b_tail (0 <= b_tail <= k_msg) evaluated on D_0 = <omega_{rate_inv * k_msg}>.
// On coset c in [0, rate_inv), x^{k_msg} = omega_{rate_inv}^c, so P_r folds cleanly into length k_msg with 0 doubling!
template <typename T>
void rs_encode_rows_folded_cpu(std::span<const T> coeffs_row_major,
                               size_t num_rows,
                               size_t k_msg,
                               size_t b_tail,
                               uint32_t rate_inv,
                               std::span<T> codewords_row_major_out) {
    ARCHZKP_CHECK(k_msg >= 1 && is_pow2_u64(static_cast<uint64_t>(k_msg)));
    ARCHZKP_CHECK(b_tail <= k_msg);
    ARCHZKP_CHECK(rate_inv >= 2 && is_pow2_u64(static_cast<uint64_t>(rate_inv)));
    const size_t k_poly = k_msg + b_tail;
    const uint64_t n_code_u64 = static_cast<uint64_t>(k_msg) * static_cast<uint64_t>(rate_inv);
    ARCHZKP_CHECK(n_code_u64 <= (1ULL << GOLDILOCKS_TWO_ADICITY));
    const size_t n_code = static_cast<size_t>(n_code_u64);
    ARCHZKP_CHECK(coeffs_row_major.size() == num_rows * k_poly);
    ARCHZKP_CHECK(codewords_row_major_out.size() == num_rows * n_code);
    if (num_rows == 0) return;

    const uint32_t log_r = log2_exact_u64(static_cast<uint64_t>(rate_inv));
    const Fp omega_r = primitive_root_of_unity(log_r);
    std::vector<Fp> tail_shifts(rate_inv, Fp::one());
    for (uint32_t c = 1U; c < rate_inv; ++c) {
        tail_shifts[c] = tail_shifts[c - 1U] * omega_r;
    }

    if (k_msg == 1) {
        for (size_t row = 0; row < num_rows; ++row) {
            const T* src = coeffs_row_major.data() + row * k_poly;
            T* dst = codewords_row_major_out.data() + row * n_code;
            const T a0 = src[0];
            if (b_tail == 0) {
                for (uint32_t c = 0U; c < rate_inv; ++c) dst[c] = a0;
            } else {
                const T t0 = src[1];
                for (uint32_t c = 0U; c < rate_inv; ++c) dst[c] = a0 + t0 * tail_shifts[c];
            }
        }
        return;
    }

    const uint32_t log_n_code = log2_exact_u64(n_code_u64);
    const Fp omega_n = primitive_root_of_unity(log_n_code);
    std::vector<Fp> coset_steps(rate_inv, Fp::one());
    for (uint32_t c = 1U; c < rate_inv; ++c) {
        coset_steps[c] = coset_steps[c - 1U] * omega_n;
    }

    const size_t total_jobs = num_rows * static_cast<size_t>(rate_inv);
    auto run_job = [&](size_t job, std::vector<T>& work) {
        const size_t row = job / rate_inv;
        const uint32_t c = static_cast<uint32_t>(job % rate_inv);
        const T* src = coeffs_row_major.data() + row * k_poly;
        const Fp tshift = tail_shifts[c];
        if (c == 0U) {
            for (size_t i = 0; i < b_tail; ++i) {
                work[i] = src[i] + src[k_msg + i];
            }
            if (b_tail < k_msg) {
                std::memcpy(work.data() + b_tail, src + b_tail, (k_msg - b_tail) * sizeof(T));
            }
        } else {
            const Fp step = coset_steps[c];
            Fp cur = Fp::one();
            for (size_t i = 0; i < b_tail; ++i) {
                work[i] = (src[i] + src[k_msg + i] * tshift) * cur;
                cur *= step;
            }
            for (size_t i = b_tail; i < k_msg; ++i) {
                work[i] = src[i] * cur;
                cur *= step;
            }
        }
        if constexpr (std::is_same_v<T, Fp>) {
            ntt_forward_fp(work, /*prefer_cuda=*/false);
        } else {
            ntt_forward_ext(work, /*prefer_cuda=*/false);
        }
        T* dst = codewords_row_major_out.data() + row * n_code;
        for (size_t q = 0; q < k_msg; ++q) {
            dst[q * rate_inv + c] = work[q];
        }
    };

#if defined(_OPENMP)
    if (total_jobs >= 4) {
        const int max_t = std::max(1, omp_get_max_threads());
        const int n_threads = static_cast<int>(std::min<size_t>(static_cast<size_t>(max_t), total_jobs));
#pragma omp parallel num_threads(n_threads)
        {
            std::vector<T> work(k_msg);
#pragma omp for schedule(static)
            for (int64_t job = 0; job < static_cast<int64_t>(total_jobs); ++job) {
                run_job(static_cast<size_t>(job), work);
            }
        }
        return;
    }
#endif
    std::vector<T> work(k_msg);
    for (size_t job = 0; job < total_jobs; ++job) {
        run_job(job, work);
    }
}

// Direct coset-query evaluation of a degree-< (k_msg + b_tail) E[X] polynomial (0 <= b_tail <= k_msg)
// at q codeword indices positions[k] in [0 .. k_msg * rate_inv):
//   out[k] = P(omega_{n_code}^{positions[k]}).
// Eliminates allocating full n_code = rate_inv * k_msg buffers and 8-way strided false sharing!
void eval_rs_poly_ext_at_positions_folded(std::span<const ExtField> coeffs,
                                          size_t k_msg,
                                          uint32_t rate_inv,
                                          std::span<const uint64_t> positions,
                                          std::span<ExtField> out) {
    const size_t q = positions.size();
    ARCHZKP_CHECK(out.size() == q);
    if (q == 0) return;
    if (coeffs.empty()) {
        std::fill(out.begin(), out.end(), ExtField::zero());
        return;
    }
    ARCHZKP_CHECK(k_msg >= 1 && is_pow2_u64(k_msg) && is_pow2_u64(rate_inv));
    ARCHZKP_CHECK(coeffs.size() >= k_msg && coeffs.size() - k_msg <= k_msg);
    const size_t b_tail = coeffs.size() - k_msg;
    const uint64_t n_code = static_cast<uint64_t>(k_msg) * static_cast<uint64_t>(rate_inv);
    if (k_msg == 1) {
        for (size_t k = 0; k < q; ++k) {
            ARCHZKP_CHECK(positions[k] < n_code);
            if (b_tail == 0) {
                out[k] = coeffs[0];
            } else {
                const Fp x = ntt_domain_point(n_code, positions[k]);
                out[k] = coeffs[0] + coeffs[1] * x;
            }
        }
        return;
    }
    const uint32_t log_k = log2_exact_u64(k_msg);
    const uint32_t log_r = log2_exact_u64(rate_inv);
    const uint64_t r_mask = static_cast<uint64_t>(rate_inv - 1U);

    // Bucket query indices by coset c = pos & (rate_inv - 1).
    std::vector<std::vector<size_t>> coset_qs(rate_inv);
    for (size_t k = 0; k < q; ++k) {
        ARCHZKP_CHECK(positions[k] < n_code);
        coset_qs[static_cast<size_t>(positions[k] & r_mask)].push_back(k);
    }
    std::vector<uint32_t> active_cosets;
    active_cosets.reserve(rate_inv);
    for (uint32_t c = 0U; c < rate_inv; ++c) {
        if (!coset_qs[c].empty()) {
            active_cosets.push_back(c);
        }
    }

    const size_t touched = active_cosets.size();
    const size_t ntt_threshold = (touched * static_cast<size_t>(log_k)) / 2ULL + touched;
    if (k_msg >= 256 && q >= ntt_threshold) {
        const uint32_t log_n_code = log2_exact_u64(n_code);
        const Fp omega_n = primitive_root_of_unity(log_n_code);
        const Fp omega_r = primitive_root_of_unity(log_r);
        std::vector<Fp> coset_steps(rate_inv, Fp::one());
        std::vector<Fp> tail_shifts(rate_inv, Fp::one());
        for (uint32_t c = 1U; c < rate_inv; ++c) {
            coset_steps[c] = coset_steps[c - 1U] * omega_n;
            tail_shifts[c] = tail_shifts[c - 1U] * omega_r;
        }
        const auto run_coset = [&](uint32_t c, std::vector<ExtField>& work) {
            const Fp tshift = tail_shifts[c];
            if (c == 0U) {
                for (size_t i = 0; i < b_tail; ++i) {
                    work[i] = coeffs[i] + coeffs[k_msg + i];
                }
                if (b_tail < k_msg) {
                    std::memcpy(work.data() + b_tail, coeffs.data() + b_tail, (k_msg - b_tail) * sizeof(ExtField));
                }
            } else {
                const Fp step = coset_steps[c];
                Fp cur = Fp::one();
                for (size_t i = 0; i < b_tail; ++i) {
                    work[i] = (coeffs[i] + coeffs[k_msg + i] * tshift) * cur;
                    cur *= step;
                }
                for (size_t i = b_tail; i < k_msg; ++i) {
                    work[i] = coeffs[i] * cur;
                    cur *= step;
                }
            }
            ntt_forward_ext(work, /*prefer_cuda=*/false);
            for (size_t k : coset_qs[c]) {
                out[k] = work[static_cast<size_t>(positions[k] >> log_r)];
            }
        };

#if defined(_OPENMP)
        const int n_thr = static_cast<int>(
            std::min<size_t>({static_cast<size_t>(std::max(1, omp_get_max_threads())), touched, 8ULL}));
        if (n_thr > 1) {
#pragma omp parallel num_threads(n_thr)
            {
                std::vector<ExtField> work(k_msg);
#pragma omp for schedule(static)
                for (int64_t ai = 0; ai < static_cast<int64_t>(touched); ++ai) {
                    run_coset(active_cosets[static_cast<size_t>(ai)], work);
                }
            }
            return;
        }
#endif
        std::vector<ExtField> work(k_msg);
        for (uint32_t c : active_cosets) {
            run_coset(c, work);
        }
        return;
    }

    // Batched 4-way ILP Horner path (parallelized across <= 8 OMP threads when non-trivial).
    std::vector<Fp> pts(q);
    for (size_t k = 0; k < q; ++k) {
        pts[k] = ntt_domain_point(n_code, positions[k]);
    }
#if defined(_OPENMP)
    if (q >= 16 && q * coeffs.size() >= 8192ULL) {
        const int n_thr = static_cast<int>(
            std::min<size_t>({static_cast<size_t>(std::max(1, omp_get_max_threads())), q / 4ULL, 8ULL}));
        if (n_thr > 1) {
            const size_t n_groups = (q + 3ULL) / 4ULL;
#pragma omp parallel for schedule(static) num_threads(n_thr)
            for (int64_t g = 0; g < static_cast<int64_t>(n_groups); ++g) {
                const size_t s0 = static_cast<size_t>(g) * 4ULL;
                const size_t cnt = std::min<size_t>(4ULL, q - s0);
                eval_univariate_ext_at_fp_batch(
                    coeffs,
                    std::span<const Fp>(pts.data() + s0, cnt),
                    std::span<ExtField>(out.data() + s0, cnt));
            }
            return;
        }
    }
#endif
    eval_univariate_ext_at_fp_batch(coeffs, pts, out);
}

void eval_rs_poly_ext_at_positions(std::span<const ExtField> coeffs,
                                   uint32_t rate_inv,
                                   std::span<const uint64_t> positions,
                                   std::span<ExtField> out) {
    eval_rs_poly_ext_at_positions_folded(coeffs, coeffs.size(), rate_inv, positions, out);
}

// Plain-round degree-2 hiding polynomial U(X_0..X_{l-1}) = sum_j u_j(X_j) prod_{i>j} X_i.
// Uses 2*l + 1 consecutive mask slots starting at slot_base:
//   j < l - 1: u_{j,1} = mask[slot_base + 2*j], u_{j,2} = mask[slot_base + 2*j + 1]
//   j = l - 1: u_{l-1,0} = mask[slot_base + 2*(l-1)], u_{l-1,1} = +1, u_{l-1,2} = +2
struct PlainQuadHidingPoly {
    uint32_t num_vars = 0;
    uint32_t slot_base = 0;
    std::vector<ExtField> u;  // 2 * num_vars + 1 mask values (prover only)

    ExtField total_sum() const {
        if (num_vars == 0U) return ExtField::zero();
        ExtField acc = ExtField::zero();
        Fp pow2 = Fp::one();
        const Fp two = Fp::from_raw_unchecked(2ULL);
        for (uint32_t j = 0; j + 1U < num_vars; ++j) {
            acc += (u[2U * j] + u[2U * j + 1U]) * pow2;
            pow2 *= two;
        }
        const size_t last = 2U * (num_vars - 1U);
        const ExtField last_sum = u[last] + u[last] + u[last + 1U] + u[last + 2U];
        acc += last_sum * pow2;
        return acc;
    }

    // Evaluate round r's hiding polynomial at X_r in {0, 1, 2} given prefix_u = sum_{m<r} u_m(g_m) prod_{m<i<r} g_i.
    std::array<ExtField, 3> round_evals(uint32_t r, ExtField prefix_u) const {
        ExtField future_sum = ExtField::zero();
        Fp pow2 = Fp::one();
        const Fp two = Fp::from_raw_unchecked(2ULL);
        for (uint32_t m = r + 1U; m < num_vars; ++m) {
            ExtField um_sum;
            if (m + 1U < num_vars) {
                um_sum = u[2U * m] + u[2U * m + 1U];
            } else {
                const size_t last = 2U * (num_vars - 1U);
                um_sum = u[last] + u[last] + u[last + 1U] + u[last + 2U];
            }
            future_sum += um_sum * pow2;
            pow2 *= two;
        }

        ExtField u0 = ExtField::zero();
        ExtField u1 = ExtField::zero();
        ExtField u2 = ExtField::zero();
        if (r + 1U < num_vars) {
            const ExtField c1 = u[2U * r];
            const ExtField c2 = u[2U * r + 1U];
            u0 = ExtField::zero();
            u1 = c1 + c2;
            u2 = c1 * Fp::from_raw_unchecked(2ULL) + c2 * Fp::from_raw_unchecked(4ULL);
        } else {
            const size_t last = 2U * (num_vars - 1U);
            const ExtField c0 = u[last];
            const ExtField c1 = u[last + 1U];
            const ExtField c2 = u[last + 2U];
            u0 = c0;
            u1 = c0 + c1 + c2;
            u2 = c0 + c1 * Fp::from_raw_unchecked(2ULL) + c2 * Fp::from_raw_unchecked(4ULL);
        }

        const ExtField e0 = u0 + future_sum;
        const ExtField e1 = prefix_u + u1 + future_sum;
        const ExtField e2 = prefix_u + prefix_u + u2 + future_sum;
        return {e0, e1, e2};
    }

    ExtField eval_ur(uint32_t r, ExtField g) const {
        const ExtField g2 = g * g;
        if (r + 1U < num_vars) {
            return u[2U * r] * g + u[2U * r + 1U] * g2;
        }
        const size_t last = 2U * (num_vars - 1U);
        return u[last] + u[last + 1U] * g + u[last + 2U] * g2;
    }

    // Add scale * U(gammas) linear weights onto mc_vec[slot_base .. slot_base + 2*l].
    static void accumulate_mask_weights(uint32_t num_vars,
                                        uint32_t slot_base,
                                        std::span<const ExtField> gammas,
                                        ExtField scale,
                                        std::span<ExtField> mc_vec) {
        if (num_vars == 0U) return;
        ARCHZKP_CHECK(gammas.size() == num_vars);
        std::vector<ExtField> tails(num_vars, ExtField::one());
        for (int j = static_cast<int>(num_vars) - 2; j >= 0; --j) {
            tails[static_cast<size_t>(j)] = tails[static_cast<size_t>(j + 1)] * gammas[static_cast<size_t>(j + 1)];
        }
        for (uint32_t j = 0; j + 1U < num_vars; ++j) {
            const ExtField sc = scale * tails[j];
            const ExtField g = gammas[j];
            mc_vec[slot_base + 2U * j] += sc * g;
            mc_vec[slot_base + 2U * j + 1U] += sc * (g * g);
        }
        const size_t last = slot_base + 2U * (num_vars - 1U);
        const ExtField g = gammas[num_vars - 1U];
        mc_vec[last] += scale;
        mc_vec[last + 1U] += scale * g;
        mc_vec[last + 2U] += scale * (g * g);
    }
};

// Compact representation of one rank-1 matrix weight term on tree t:
//   scale * (q_row[row_start .. row_start + eq_row.size()) outer eq(full_col_point))
struct TensorMatrixTerm {
    uint64_t row_start = 0;
    std::vector<ExtField> eq_row;
    std::vector<ExtField> full_col_point;  // len = log2_k_msg
    ExtField scale = ExtField::one();
};

// Arbitrary non-tensor bilinear term on tree t (fallback for BilinearClaimTerm):
//   scale * (q_row outer q_col)
struct DenseMatrixTerm {
    std::vector<ExtField> q_row;  // len = m_rows
    std::vector<ExtField> q_col;  // len = k_data
    ExtField scale = ExtField::one();
};

#if defined(ARCHZKP_CUDA_ENABLED)
CapMerkleOpening extract_tiled_merkle_opening(std::span<const Digest256> leaves,
                                             std::span<const Digest256> upper,
                                             uint32_t requested_cap_depth,
                                             std::span<const uint64_t> col_indices,
                                             std::span<const Salt128> salts);
#endif

struct OodTensorClaim {
    ExtField eff_scale = ExtField::zero();
    ExtField z_cur = ExtField::zero();
};

void hash_aux_tree_leaves_batch_ext(uint32_t tree_tag,
                                    uint32_t num_rows,
                                    uint64_t n_code,
                                    std::span<const uint64_t> col_indices,
                                    std::span<const Salt128> salts,
                                    std::span<const ExtField> opened_cols,
                                    std::span<Digest256> out_leaves);

void hash_aux_b0_b1_leaves_batch_ext(uint32_t tree_tag,
                                     bool has_b1,
                                     uint64_t n_code,
                                     std::span<const uint64_t> col_indices,
                                     std::span<const Salt128> salts,
                                     std::span<const ExtField> b0_opened,
                                     std::span<const ExtField> b1_opened,
                                     std::span<Digest256> out_leaves);

// Keep only one transformed coset and bounded hash tiles in RAM. The file
// stores leaves in coset order and reads tiles in canonical column order.
class SpooledB0Merkle {
public:
    SpooledB0Merkle(uint32_t tree_tag, std::span<const ExtField> b0, uint64_t k_msg,
                    std::span<const ExtField> b1_cw, uint32_t rate_inv, const PrfDeriver& prf);

    const Digest256& root() const noexcept { return upper_[1]; }
    CapMerkleOpening open(uint32_t cap_depth, std::span<const uint64_t> columns,
                          std::span<const Salt128> salts) const;

private:
    std::span<const Digest256> read_tile(size_t tile, std::span<Digest256> leaves) const;

    std::unique_ptr<std::FILE, decltype(&std::fclose)> file_;
    size_t k_msg_;
    uint32_t rate_inv_;
    size_t tile_leaves_;
    std::vector<Digest256> upper_;
    mutable std::mutex read_mutex_;
    mutable std::vector<Digest256> coset_tile_;
};

// Internal auxiliary Merkle tree over (num_rows) ExtField rows of length k_poly = k_msg + b_tail
// (coset-folded RS-encoded onto domain n_code = rate_inv * k_msg).
// Supports GPU-resident full heap (2*n_code) OR TreeKeep Half-Merkle (n_code internal nodes + fused sibling open).
struct AuxExtTree {
    uint32_t tree_tag = 0;
    uint32_t num_rows = 0;
    uint64_t k_msg = 0;
    uint64_t b_tail = 0;
    uint64_t n_code = 0;
    uint32_t rate_inv = 8;
    bool has_b1 = false;
    uint64_t n_zk_code = 0;
    Seed256 prf_seed{};
    Digest256 root{};
    std::vector<ExtField> codeword;     // num_rows * n_code (cached only for tiny trees <= 4M elems or CPU fallback)
    std::vector<ExtField> coeffs;       // fallback coefficients (num_rows * k_poly) when codeword omitted & gpu_coeffs null
    std::vector<ExtField> b1_cw;        // periodic B_1 codeword (length n_zk_code) when has_b1
    std::vector<Digest256> tree_nodes;  // 2 * n_code (empty when gpu_tree_nodes != nullptr or tree_nodes_aligned used)
    AlignedDigestBuffer tree_nodes_aligned;  // THP-aligned zero-fault storage for large host Merkle heaps
    std::unique_ptr<SpooledB0Merkle> spooled_b0;
#if defined(ARCHZKP_CUDA_ENABLED)
    std::shared_ptr<void> gpu_tree_nodes;
    bool gpu_tree_is_half = false;
    std::shared_ptr<void> gpu_coeffs;
    std::shared_ptr<detail::HostMerkleTiles> host_merkle_tiles;
#endif

    uint64_t k_poly() const noexcept { return k_msg + b_tail; }

    std::span<const Digest256> host_nodes_span() const noexcept {
        return !tree_nodes_aligned.empty() ? tree_nodes_aligned.span() : std::span<const Digest256>(tree_nodes);
    }

    CapMerkleOpening open_merkle(uint32_t cap_depth, std::span<const uint64_t> columns,
                                  std::span<const Salt128> salts,
                                  std::span<const Digest256> sibling_leaves = {}) const {
        if (spooled_b0) return spooled_b0->open(cap_depth, columns, salts);
#if defined(ARCHZKP_CUDA_ENABLED)
        if (gpu_tree_nodes) {
            if (gpu_tree_is_half) {
                const uint32_t depth = log2_exact_u64(n_code);
                ARCHZKP_CHECK(CapMerkleOpening::effective_cap_depth(depth, cap_depth) < depth);
                return cuda::cuda_extract_cap_merkle_opening_from_gpu_half_tree(
                    gpu_tree_nodes.get(), n_code, cap_depth, columns, salts, sibling_leaves);
            }
            return cuda::cuda_extract_cap_merkle_opening_from_gpu_tree(
                gpu_tree_nodes.get(), n_code, cap_depth, columns, salts);
        }
        if (host_merkle_tiles) {
            return extract_tiled_merkle_opening(
                host_merkle_tiles->leaves.span(), host_merkle_tiles->upper_nodes, cap_depth, columns, salts);
        }
#else
        (void)sibling_leaves;
#endif
        return extract_cap_merkle_opening(host_nodes_span(), n_code, cap_depth, columns, salts);
    }

    void release() noexcept {
        codeword.clear();
        codeword.shrink_to_fit();
        coeffs.clear();
        coeffs.shrink_to_fit();
        b1_cw.clear();
        b1_cw.shrink_to_fit();
        tree_nodes.clear();
        tree_nodes.shrink_to_fit();
        tree_nodes_aligned.reset();
        spooled_b0.reset();
#if defined(ARCHZKP_CUDA_ENABLED)
        gpu_tree_nodes.reset();
        gpu_tree_is_half = false;
        gpu_coeffs.reset();
        host_merkle_tiles.reset();
#endif
    }

    static AuxExtTree commit(uint32_t tree_tag,
                             std::span<const ExtField> coeffs_row_major,
                             uint32_t num_rows,
                             uint64_t k_msg,
                             uint64_t b_tail,
                             uint32_t rate_inv,
                             const PrfDeriver& prf,
                             bool prefer_cuda,
                             [[maybe_unused]] uint64_t keep_reserve) {
        AuxExtTree t;
        t.tree_tag = tree_tag;
        t.num_rows = num_rows;
        t.k_msg = k_msg;
        t.b_tail = b_tail;
        t.rate_inv = rate_inv;
        t.n_code = k_msg * static_cast<uint64_t>(rate_inv);
        t.prf_seed = prf.seed();
        const uint64_t k_poly = k_msg + b_tail;
        ARCHZKP_CHECK(b_tail <= k_msg &&
                      coeffs_row_major.size() == static_cast<size_t>(num_rows) * static_cast<size_t>(k_poly));

#if defined(ARCHZKP_CUDA_ENABLED)
        if (prefer_cuda && t.k_msg >= 2ULL && t.n_code >= 16ULL && is_cuda_available()) {
            const bool cache_cw = (static_cast<uint64_t>(num_rows) * t.n_code <= (1ULL << 22));
            if (cache_cw) {
                t.codeword.resize(static_cast<size_t>(num_rows) * static_cast<size_t>(t.n_code));
            }
            cuda::GpuCommitResult gpu_res;
            if (cuda::cuda_commit_aux_tree_ext(
                    tree_tag, num_rows, k_msg, b_tail, rate_inv, prf.seed(), coeffs_row_major, nullptr,
                    cache_cw ? std::span<ExtField>(t.codeword) : std::span<ExtField>{},
                    /*allow_gpu_resident_tree=*/true, gpu_res, keep_reserve)) {
                t.root = gpu_res.root;
                t.tree_nodes = std::move(gpu_res.host_tree_nodes);
                t.tree_nodes_aligned = std::move(gpu_res.host_tree_nodes_aligned);
                t.gpu_tree_nodes = std::move(gpu_res.gpu_tree_nodes);
                t.gpu_tree_is_half = gpu_res.gpu_tree_is_half;
                t.host_merkle_tiles = std::move(gpu_res.host_merkle_tiles);
                if (!cache_cw) {
                    t.coeffs.assign(coeffs_row_major.begin(), coeffs_row_major.end());
                }
                return t;
            }
            t.codeword.clear();
            t.codeword.shrink_to_fit();
        }
#endif

        t.codeword.resize(static_cast<size_t>(num_rows) * static_cast<size_t>(t.n_code));
        if (b_tail == 0ULL) {
            rs_encode_rows_ext_vram_safe(coeffs_row_major, num_rows, static_cast<size_t>(k_msg), rate_inv,
                                         t.codeword, prefer_cuda);
        } else {
            rs_encode_rows_folded_cpu<ExtField>(
                coeffs_row_major, num_rows, static_cast<size_t>(k_msg), static_cast<size_t>(b_tail),
                rate_inv, t.codeword);
        }

        std::vector<Digest256> leaves(static_cast<size_t>(t.n_code));
#if defined(ARCHZKP_CUDA_ENABLED)
        if (prefer_cuda && t.n_code >= 256 && is_cuda_available() && can_use_cuda_aux_leaf_hash(num_rows, t.n_code)) {
            std::vector<Salt128> salts(static_cast<size_t>(t.n_code));
            if (t.n_code >= 4096ULL && cuda::cuda_query_free_vram_bytes() >= (512ULL << 20)) {
                cuda::cuda_fill_column_salts(prf.seed(), tree_tag, 0ULL, salts);
            } else {
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (t.n_code >= 1024)
#endif
                for (int64_t col = 0; col < static_cast<int64_t>(t.n_code); ++col) {
                    salts[static_cast<size_t>(col)] = prf.derive_column_salt(tree_tag, static_cast<uint64_t>(col));
                }
            }
            cuda::cuda_hash_aux_tree_leaves_ext(tree_tag, num_rows, t.n_code, t.codeword, salts, leaves);
        } else
#endif
        {
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (t.n_code >= 512)
#endif
            for (int64_t col = 0; col < static_cast<int64_t>(t.n_code); ++col) {
                const Salt128 salt = prf.derive_column_salt(tree_tag, static_cast<uint64_t>(col));
                std::vector<ExtField> col_vals(num_rows);
                for (uint32_t r = 0; r < num_rows; ++r) {
                    col_vals[r] = t.codeword[static_cast<size_t>(r) * static_cast<size_t>(t.n_code) +
                                             static_cast<size_t>(col)];
                }
                leaves[static_cast<size_t>(col)] = hash_aux_tree_leaf_ext(
                    tree_tag, num_rows, t.n_code, static_cast<uint64_t>(col), salt, col_vals);
            }
        }

        build_merkle_tree_vram_safe(leaves, t.tree_nodes, prefer_cuda);
        t.root = t.tree_nodes[1];
        return t;
    }

    // Specialized commit for B_0 (length k_msg + b_tail -> n_code) + optional periodic B_1 (length k_zk -> n_zk_code).
    static AuxExtTree commit_b0_b1(uint32_t tree_tag,
                                   std::span<const ExtField> b0_coeffs,
                                   std::span<const ExtField> b1_coeffs,  // empty if !has_periodic_mask
                                   uint64_t k_msg,
                                   uint64_t b_tail,
                                   uint64_t k_zk,
                                   uint32_t rate_inv,
                                   const PrfDeriver& prf,
                                   bool prefer_cuda) {
        const bool has_b1 = !b1_coeffs.empty();
        AuxExtTree t;
        t.tree_tag = tree_tag;
        t.num_rows = has_b1 ? 2U : 1U;
        t.k_msg = k_msg;
        t.b_tail = b_tail;
        t.rate_inv = rate_inv;
        t.n_code = k_msg * static_cast<uint64_t>(rate_inv);
        t.has_b1 = has_b1;
        t.n_zk_code = has_b1 ? (k_zk * static_cast<uint64_t>(rate_inv)) : 0ULL;
        t.prf_seed = prf.seed();
        ARCHZKP_CHECK(b_tail <= k_msg && b0_coeffs.size() == static_cast<size_t>(k_msg + b_tail));

        if (has_b1) {
            t.b1_cw.resize(static_cast<size_t>(t.n_zk_code));
            rs_encode_rows_ext_vram_safe(b1_coeffs, 1, static_cast<size_t>(k_zk), rate_inv, t.b1_cw, prefer_cuda);
        }

#if defined(ARCHZKP_CUDA_ENABLED)
        if (prefer_cuda && t.k_msg >= 2ULL && t.n_code >= 256ULL && is_cuda_available()) {
            const bool cache_cw = (static_cast<uint64_t>(t.num_rows) * t.n_code <= (1ULL << 22));
            if (cache_cw) {
                t.codeword.resize(static_cast<size_t>(t.num_rows) * static_cast<size_t>(t.n_code));
            }
            cuda::GpuCommitResult gpu_res;
            if (cuda::cuda_commit_aux_b0_b1_ext(
                    tree_tag, k_msg, b_tail, k_zk, rate_inv, prf.seed(), b0_coeffs, nullptr, t.b1_cw,
                    cache_cw ? std::span<ExtField>(t.codeword) : std::span<ExtField>{},
                    /*allow_gpu_resident_tree=*/true, gpu_res)) {
                t.root = gpu_res.root;
                t.tree_nodes = std::move(gpu_res.host_tree_nodes);
                t.tree_nodes_aligned = std::move(gpu_res.host_tree_nodes_aligned);
                t.gpu_tree_nodes = std::move(gpu_res.gpu_tree_nodes);
                t.gpu_tree_is_half = gpu_res.gpu_tree_is_half;
                t.host_merkle_tiles = std::move(gpu_res.host_merkle_tiles);
                if (!cache_cw) {
                    t.coeffs.assign(b0_coeffs.begin(), b0_coeffs.end());
                }
                return t;
            }
            t.codeword.clear();
            t.codeword.shrink_to_fit();
        }
#endif

        if (t.n_code >= (1ULL << 26)) {
            t.spooled_b0 = std::make_unique<SpooledB0Merkle>(tree_tag, b0_coeffs, k_msg, t.b1_cw, rate_inv, prf);
            t.root = t.spooled_b0->root();
            t.coeffs.assign(b0_coeffs.begin(), b0_coeffs.end());
            return t;
        }
        t.codeword.resize(static_cast<size_t>(t.num_rows) * static_cast<size_t>(t.n_code));
        if (b_tail == 0ULL) {
            rs_encode_rows_ext_vram_safe(b0_coeffs, 1, static_cast<size_t>(k_msg), rate_inv,
                                         std::span<ExtField>(t.codeword.data(), static_cast<size_t>(t.n_code)),
                                         prefer_cuda);
        } else {
            rs_encode_rows_folded_cpu<ExtField>(
                b0_coeffs, 1, static_cast<size_t>(k_msg), static_cast<size_t>(b_tail), rate_inv,
                std::span<ExtField>(t.codeword.data(), static_cast<size_t>(t.n_code)));
        }

        if (has_b1) {
            ExtField* dst = t.codeword.data() + t.n_code;
            const uint64_t mask = t.n_zk_code - 1ULL;
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (t.n_code >= 2048)
#endif
            for (int64_t col = 0; col < static_cast<int64_t>(t.n_code); ++col) {
                dst[static_cast<size_t>(col)] = t.b1_cw[static_cast<size_t>(static_cast<uint64_t>(col) & mask)];
            }
        }

        std::vector<Digest256> leaves(static_cast<size_t>(t.n_code));
#if defined(ARCHZKP_CUDA_ENABLED)
        if (prefer_cuda && t.n_code >= 256 && is_cuda_available() &&
            can_use_cuda_aux_leaf_hash(t.num_rows, t.n_code)) {
            std::vector<Salt128> salts(static_cast<size_t>(t.n_code));
            if (t.n_code >= 4096ULL && cuda::cuda_query_free_vram_bytes() >= (512ULL << 20)) {
                cuda::cuda_fill_column_salts(prf.seed(), tree_tag, 0ULL, salts);
            } else {
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (t.n_code >= 1024)
#endif
                for (int64_t col = 0; col < static_cast<int64_t>(t.n_code); ++col) {
                    salts[static_cast<size_t>(col)] = prf.derive_column_salt(tree_tag, static_cast<uint64_t>(col));
                }
            }
            cuda::cuda_hash_aux_tree_leaves_ext(tree_tag, t.num_rows, t.n_code, t.codeword, salts, leaves);
        } else
#endif
        {
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (t.n_code >= 512)
#endif
            for (int64_t col = 0; col < static_cast<int64_t>(t.n_code); ++col) {
                const Salt128 salt = prf.derive_column_salt(tree_tag, static_cast<uint64_t>(col));
                ExtField col_vals[2];
                col_vals[0] = t.codeword[static_cast<size_t>(col)];
                if (has_b1) {
                    col_vals[1] = t.codeword[static_cast<size_t>(t.n_code) + static_cast<size_t>(col)];
                }
                leaves[static_cast<size_t>(col)] = hash_aux_tree_leaf_ext(
                    tree_tag, t.num_rows, t.n_code, static_cast<uint64_t>(col), salt,
                    std::span<const ExtField>(col_vals, t.num_rows));
            }
        }

        build_merkle_tree_vram_safe(leaves, t.tree_nodes, prefer_cuda);
        t.root = t.tree_nodes[1];
        return t;
    }

    void eval_columns_at(std::span<const uint64_t> query_cols,
                         std::vector<ExtField>& out_vals,
                         bool prefer_cuda) const {
        const size_t q = query_cols.size();
        const uint64_t kp = k_poly();
        out_vals.resize(q * static_cast<size_t>(num_rows));
        if (!codeword.empty()) {
            for (size_t k = 0; k < q; ++k) {
                const uint64_t pos = query_cols[k];
                for (uint32_t r = 0; r < num_rows; ++r) {
                    out_vals[k * static_cast<size_t>(num_rows) + r] =
                        codeword[static_cast<size_t>(r) * static_cast<size_t>(n_code) + static_cast<size_t>(pos)];
                }
            }
            return;
        }

        std::vector<Fp> xs(q);
        for (size_t k = 0; k < q; ++k) {
            xs[k] = ntt_domain_point(n_code, query_cols[k]);
        }

        if (has_b1 && num_rows == 2U && coeffs.size() == static_cast<size_t>(kp)) {
            std::vector<ExtField> b0_evals(q);
#if defined(ARCHZKP_CUDA_ENABLED)
            if (!(prefer_cuda && kp >= 4096ULL && is_cuda_available() &&
                  cuda::cuda_open_columns_ext(Seed256{}, 0U, coeffs, 1ULL, kp, 0ULL, xs, b0_evals)))
#else
            (void)prefer_cuda;
#endif
            {
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (q >= 4 && kp >= 2048)
#endif
                for (int64_t k = 0; k < static_cast<int64_t>(q); ++k) {
                    b0_evals[static_cast<size_t>(k)] = eval_univariate_ext_at_fp(coeffs, xs[static_cast<size_t>(k)]);
                }
            }
            const uint64_t zk_mask = n_zk_code - 1ULL;
            for (size_t k = 0; k < q; ++k) {
                out_vals[2 * k] = b0_evals[k];
                out_vals[2 * k + 1] = b1_cw[static_cast<size_t>(query_cols[k] & zk_mask)];
            }
            return;
        }

#if defined(ARCHZKP_CUDA_ENABLED)
        if (gpu_coeffs != nullptr) {
            cuda::cuda_eval_rows_ext_device(
                static_cast<const ExtField*>(gpu_coeffs.get()), num_rows, kp, xs, out_vals);
            return;
        }
#endif

        ARCHZKP_CHECK(coeffs.size() == static_cast<size_t>(num_rows) * static_cast<size_t>(kp));
#if defined(ARCHZKP_CUDA_ENABLED)
        if (prefer_cuda && static_cast<uint64_t>(num_rows) * kp >= 16384ULL && is_cuda_available() &&
            cuda::cuda_open_columns_ext(Seed256{}, 0U, coeffs, num_rows, kp, 0ULL, xs, out_vals)) {
            return;
        }
#endif
        if (num_rows >= 4U) {
#if defined(_OPENMP)
#pragma omp parallel
#endif
            {
                std::vector<ExtField> row_evals(q);
#if defined(_OPENMP)
#pragma omp for schedule(static)
#endif
                for (int64_t r = 0; r < static_cast<int64_t>(num_rows); ++r) {
                    const auto row_sp = std::span<const ExtField>(
                        coeffs.data() + static_cast<size_t>(r) * static_cast<size_t>(kp),
                        static_cast<size_t>(kp));
                    eval_univariate_ext_at_fp_batch(row_sp, xs, row_evals);
                    for (size_t k = 0; k < q; ++k) {
                        out_vals[k * static_cast<size_t>(num_rows) + static_cast<size_t>(r)] = row_evals[k];
                    }
                }
            }
        } else {
            for (uint32_t r = 0; r < num_rows; ++r) {
                const auto row_sp = std::span<const ExtField>(
                    coeffs.data() + static_cast<size_t>(r) * static_cast<size_t>(kp),
                    static_cast<size_t>(kp));
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (q >= 4 && kp >= 2048)
#endif
                for (int64_t k = 0; k < static_cast<int64_t>(q); ++k) {
                    out_vals[static_cast<size_t>(k) * static_cast<size_t>(num_rows) + r] =
                        eval_univariate_ext_at_fp(row_sp, xs[static_cast<size_t>(k)]);
                }
            }
        }
    }

    void open_columns(std::span<const uint64_t> col_indices,
                      uint32_t cap_depth,
                      CapMerkleOpening& merkle_out,
                      std::vector<ExtField>& cols_out,
                      bool prefer_cuda = false) const {
        const size_t q = col_indices.size();
        const PrfDeriver prf(prf_seed);
        std::vector<Salt128> opened_salts(q);
        for (size_t k = 0; k < q; ++k) {
            const uint64_t pos = col_indices[k];
            ARCHZKP_CHECK(pos < n_code);
            opened_salts[k] = prf.derive_column_salt(tree_tag, pos);
        }

        bool need_sib = false;
#if defined(ARCHZKP_CUDA_ENABLED)
        if (gpu_tree_nodes && gpu_tree_is_half) {
            const uint32_t depth = log2_exact_u64(n_code);
            ARCHZKP_CHECK(CapMerkleOpening::effective_cap_depth(depth, cap_depth) < depth);
            need_sib = (q > 0);
        }
#endif
        if (need_sib && q > 0) {
            std::vector<uint64_t> all_cols(2 * q);
            std::vector<Salt128> sib_salts(q);
            for (size_t k = 0; k < q; ++k) {
                all_cols[k] = col_indices[k];
                const uint64_t sib = col_indices[k] ^ 1ULL;
                all_cols[q + k] = sib;
                sib_salts[k] = prf.derive_column_salt(tree_tag, sib);
            }
            std::vector<ExtField> all_vals;
            eval_columns_at(all_cols, all_vals, prefer_cuda);
            const size_t half_elems = q * static_cast<size_t>(num_rows);
            cols_out.assign(all_vals.begin(), all_vals.begin() + static_cast<ptrdiff_t>(half_elems));
            std::vector<Digest256> sib_leaves(q);
            hash_aux_tree_leaves_batch_ext(
                tree_tag, num_rows, n_code,
                std::span<const uint64_t>(all_cols.data() + q, q),
                sib_salts,
                std::span<const ExtField>(all_vals.data() + half_elems, half_elems),
                sib_leaves);
            merkle_out = open_merkle(cap_depth, col_indices, opened_salts, sib_leaves);
            return;
        }

        eval_columns_at(col_indices, cols_out, prefer_cuda);
        merkle_out = open_merkle(cap_depth, col_indices, opened_salts);
    }
};

// Compact factored eq metadata on [0..k_data): peels exact 0/1 high bits WITHOUT allocating O(k_data) eq_vals!
struct FactoredEqColMeta {
    size_t col_offset = 0;
    uint32_t active_bits = 0;
};

inline FactoredEqColMeta analyze_sparse_eq_col(std::span<const ExtField> full_col_point, uint32_t log2_k_data) {
    uint32_t active_bits = log2_k_data;
    size_t col_offset = 0;
    while (active_bits > 0U) {
        const ExtField& p = full_col_point[active_bits - 1U];
        if (p.is_zero()) {
            --active_bits;
        } else if (p == ExtField::one()) {
            --active_bits;
            col_offset |= (size_t(1) << active_bits);
        } else {
            break;
        }
    }
    return FactoredEqColMeta{col_offset, active_bits};
}

struct CompactClaim {
    std::vector<ExtField> q_row;
    std::vector<ExtField> a_proj;
};

// Deduplicated per-tree claim cache shared across Step 1 (s_t + RowMerge) and Step 2 (materialize_folded_q_col).
// Stores ONLY O(log k_data) coordinate points per TensorGroup (zero O(k_data) eq_vals host RAM!).
struct TreeClaimCache {
    struct TensorGroup {
        std::vector<ExtField> col_pt_data;  // length log2_k_data
        size_t col_offset = 0;
        uint32_t active_bits = 0;
        std::vector<ExtField> q_row_orig;   // length m_pow2
    };
    std::vector<TensorGroup> tensor_groups;
    std::vector<CompactClaim> cclaims;  // tensor_groups followed by dense_terms (populated iff need_a_proj)
};

struct SharedRowDotsCache {
    struct CachedTensorProj {
        const void* data_ptr = nullptr;
        bool is_ext = false;
        uint64_t m_rows = 0;
        uint64_t k_data = 0;
        size_t col_offset = 0;
        uint32_t active_bits = 0;
        std::vector<ExtField> active_pt;
        std::vector<ExtField> a_proj;
    };
    struct CachedDenseProj {
        const void* data_ptr = nullptr;
        bool is_ext = false;
        uint64_t m_rows = 0;
        uint64_t k_data = 0;
        std::vector<ExtField> q_col;
        std::vector<ExtField> a_proj;
    };
    std::vector<CachedTensorProj> tensor_projs;
    std::vector<CachedDenseProj> dense_projs;
};

const void* tree_row_source_identity(const JointMasterTree& tree) noexcept {
    if (const auto* compact = tree.compact_source()) return compact;
    if (tree.layout().is_ext) return tree.data_ext().data();
    return tree.data_fp().data();
}

TreeClaimCache build_tree_claim_cache(const JointMasterTree& tree,
                                      std::span<const TensorMatrixTerm> tensor_terms,
                                      std::span<const DenseMatrixTerm> dense_terms,
                                      bool need_a_proj,
                                      bool prefer_cuda,
                                      SharedRowDotsCache* shared_cache_opt = nullptr,
                                      const ExtField* d_ext_override = nullptr) {
    const auto& layout = tree.layout();
    const size_t m_pow2 = static_cast<size_t>(layout.m_rows_pow2);
    const size_t m_act = static_cast<size_t>(layout.m_rows);
    const size_t k_data = static_cast<size_t>(layout.k_data);
    const uint32_t log2_kd = layout.log2_k_data;

    TreeClaimCache cache;
    cache.tensor_groups.reserve(tensor_terms.size());
    for (const auto& tm : tensor_terms) {
        const auto pt_data = std::span<const ExtField>(tm.full_col_point).first(log2_kd);
        size_t found = cache.tensor_groups.size();
        for (size_t g = 0; g < cache.tensor_groups.size(); ++g) {
            const auto& gp = cache.tensor_groups[g].col_pt_data;
            if (gp.size() == pt_data.size() &&
                (gp.empty() || (gp[0] == pt_data[0] && std::equal(gp.begin(), gp.end(), pt_data.begin())))) {
                found = g;
                break;
            }
        }
        if (found == cache.tensor_groups.size()) {
            const auto meta = analyze_sparse_eq_col(pt_data, log2_kd);
            TreeClaimCache::TensorGroup tg;
            tg.col_pt_data.assign(pt_data.begin(), pt_data.end());
            tg.col_offset = meta.col_offset;
            tg.active_bits = meta.active_bits;
            tg.q_row_orig.assign(m_pow2, ExtField::zero());
            cache.tensor_groups.push_back(std::move(tg));
        }
        auto& qrow = cache.tensor_groups[found].q_row_orig;
        for (size_t r = 0; r < tm.eq_row.size(); ++r) {
            qrow[static_cast<size_t>(tm.row_start) + r] += tm.scale * tm.eq_row[r];
        }
    }

    if (!need_a_proj) {
        return cache;
    }

    const size_t num_tg = cache.tensor_groups.size();
    const size_t num_dm = dense_terms.size();
    cache.cclaims.resize(num_tg + num_dm);
    for (size_t g = 0; g < num_tg; ++g) {
        cache.cclaims[g].q_row = cache.tensor_groups[g].q_row_orig;
        cache.cclaims[g].a_proj.assign(m_pow2, ExtField::zero());
    }
    for (size_t d = 0; d < num_dm; ++d) {
        auto& cc = cache.cclaims[num_tg + d];
        cc.q_row.assign(m_pow2, ExtField::zero());
        for (size_t r = 0; r < dense_terms[d].q_row.size(); ++r) {
            cc.q_row[r] = dense_terms[d].scale * dense_terms[d].q_row[r];
        }
        cc.a_proj.assign(m_pow2, ExtField::zero());
    }

    // Kronecker-factored CPU tensor row dots: O(2^(L/2)) L1-resident RAM instead of O(2^L) 805 MiB eq_vals!
    auto compute_cpu_tensor_row_dots = [&](size_t col_offset,
                                           std::span<const ExtField> active_pt,
                                           std::span<ExtField> out_dots) {
        const uint32_t abits = static_cast<uint32_t>(active_pt.size());
        const uint32_t log_lo = std::min<uint32_t>(abits, 10U);
        const uint32_t log_hi = abits - log_lo;
        const size_t n_lo = size_t(1) << log_lo;
        const size_t n_hi = size_t(1) << log_hi;
        const auto eq_lo = build_eq_table(active_pt.first(log_lo));
        const auto eq_hi = build_eq_table(active_pt.subspan(log_lo, log_hi));

        if (const auto* source = tree.compact_source()) {
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (m_act * n_hi * n_lo >= 16384)
#endif
            for (int64_t ri = 0; ri < static_cast<int64_t>(m_act); ++ri) {
                const size_t r = static_cast<size_t>(ri);
                std::vector<Fp> block(n_lo);
                ExtField acc = ExtField::zero();
                for (size_t hi = 0; hi < n_hi; ++hi) {
                    source->read_fp(r * k_data + col_offset + hi * n_lo, block);
                    acc += eq_hi[hi] * dot_ext_fp(eq_lo, block);
                }
                out_dots[r] = acc;
            }
            return;
        }

        if (!layout.is_ext) {
            const auto dfp = tree.data_fp();
            if (m_act >= 4) {
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (m_act * (n_hi * n_lo) >= 16384)
#endif
                for (int64_t r = 0; r < static_cast<int64_t>(m_act); ++r) {
                    const Fp* row_ptr = dfp.data() + static_cast<size_t>(r) * k_data + col_offset;
                    ExtField acc = ExtField::zero();
                    for (size_t hi = 0; hi < n_hi; ++hi) {
                        const ExtField inner = dot_ext_fp(eq_lo, std::span<const Fp>(row_ptr + (hi << log_lo), n_lo));
                        acc += eq_hi[hi] * inner;
                    }
                    out_dots[static_cast<size_t>(r)] = acc;
                }
            } else {
                for (size_t r = 0; r < m_act; ++r) {
                    const Fp* row_ptr = dfp.data() + r * k_data + col_offset;
                    if (n_hi >= 16) {
                        constexpr size_t kHiBlk = 16;
                        const size_t nb = (n_hi + kHiBlk - 1) / kHiBlk;
                        std::vector<ExtField> parts(nb, ExtField::zero());
#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
                        for (int64_t b = 0; b < static_cast<int64_t>(nb); ++b) {
                            const size_t h0 = static_cast<size_t>(b) * kHiBlk;
                            const size_t h1 = std::min(h0 + kHiBlk, n_hi);
                            ExtField local = ExtField::zero();
                            for (size_t hi = h0; hi < h1; ++hi) {
                                local += eq_hi[hi] *
                                         dot_ext_fp(eq_lo, std::span<const Fp>(row_ptr + (hi << log_lo), n_lo));
                            }
                            parts[static_cast<size_t>(b)] = local;
                        }
                        ExtField acc = ExtField::zero();
                        for (const auto& p : parts) acc += p;
                        out_dots[r] = acc;
                    } else {
                        ExtField acc = ExtField::zero();
                        for (size_t hi = 0; hi < n_hi; ++hi) {
                            acc += eq_hi[hi] * dot_ext_fp(eq_lo, std::span<const Fp>(row_ptr + (hi << log_lo), n_lo));
                        }
                        out_dots[r] = acc;
                    }
                }
            }
        } else {
            const auto dext = tree.data_ext();
            if (m_act >= 4) {
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (m_act * (n_hi * n_lo) >= 16384)
#endif
                for (int64_t r = 0; r < static_cast<int64_t>(m_act); ++r) {
                    const ExtField* row_ptr = dext.data() + static_cast<size_t>(r) * k_data + col_offset;
                    ExtField acc = ExtField::zero();
                    for (size_t hi = 0; hi < n_hi; ++hi) {
                        const ExtField inner =
                            ExtField::dot_n(eq_lo, std::span<const ExtField>(row_ptr + (hi << log_lo), n_lo));
                        acc += eq_hi[hi] * inner;
                    }
                    out_dots[static_cast<size_t>(r)] = acc;
                }
            } else {
                for (size_t r = 0; r < m_act; ++r) {
                    const ExtField* row_ptr = dext.data() + r * k_data + col_offset;
                    if (n_hi >= 16) {
                        constexpr size_t kHiBlk = 16;
                        const size_t nb = (n_hi + kHiBlk - 1) / kHiBlk;
                        std::vector<ExtField> parts(nb, ExtField::zero());
#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
                        for (int64_t b = 0; b < static_cast<int64_t>(nb); ++b) {
                            const size_t h0 = static_cast<size_t>(b) * kHiBlk;
                            const size_t h1 = std::min(h0 + kHiBlk, n_hi);
                            ExtField local = ExtField::zero();
                            for (size_t hi = h0; hi < h1; ++hi) {
                                local += eq_hi[hi] *
                                         ExtField::dot_n(eq_lo, std::span<const ExtField>(row_ptr + (hi << log_lo), n_lo));
                            }
                            parts[static_cast<size_t>(b)] = local;
                        }
                        ExtField acc = ExtField::zero();
                        for (const auto& p : parts) acc += p;
                        out_dots[r] = acc;
                    } else {
                        ExtField acc = ExtField::zero();
                        for (size_t hi = 0; hi < n_hi; ++hi) {
                            acc += eq_hi[hi] *
                                   ExtField::dot_n(eq_lo, std::span<const ExtField>(row_ptr + (hi << log_lo), n_lo));
                        }
                        out_dots[r] = acc;
                    }
                }
            }
        }
    };

    auto compute_cpu_row_dots = [&](size_t col_offset,
                                    std::span<const ExtField> q_vec,
                                    std::span<ExtField> out_dots) {
        const size_t span_len = q_vec.size();
        if (span_len == 0) return;
        if (const auto* source = tree.compact_source()) {
            constexpr size_t kBlock = 16384;
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (m_act * span_len >= 16384)
#endif
            for (int64_t ri = 0; ri < static_cast<int64_t>(m_act); ++ri) {
                const size_t r = static_cast<size_t>(ri);
                std::vector<Fp> block(std::min(kBlock, span_len));
                ExtField acc = ExtField::zero();
                for (size_t c = 0; c < span_len; c += kBlock) {
                    auto vals = std::span<Fp>(block).first(std::min(kBlock, span_len - c));
                    source->read_fp(r * k_data + col_offset + c, vals);
                    acc += dot_ext_fp(q_vec.subspan(c, vals.size()), vals);
                }
                out_dots[r] = acc;
            }
            return;
        }
        if (!layout.is_ext) {
            const auto dfp = tree.data_fp();
            if (m_act >= 4) {
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (m_act * span_len >= 16384)
#endif
                for (int64_t r = 0; r < static_cast<int64_t>(m_act); ++r) {
                    const Fp* row_ptr = dfp.data() + static_cast<size_t>(r) * k_data + col_offset;
                    out_dots[static_cast<size_t>(r)] = dot_ext_fp(q_vec, std::span<const Fp>(row_ptr, span_len));
                }
            } else {
                for (size_t r = 0; r < m_act; ++r) {
                    const Fp* row_ptr = dfp.data() + r * k_data + col_offset;
                    if (span_len >= 16384) {
                        constexpr size_t kBlock = 16384;
                        const size_t nb = (span_len + kBlock - 1) / kBlock;
                        std::vector<ExtField> parts(nb, ExtField::zero());
#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
                        for (int64_t b = 0; b < static_cast<int64_t>(nb); ++b) {
                            const size_t s0 = static_cast<size_t>(b) * kBlock;
                            const size_t sl = std::min(kBlock, span_len - s0);
                            parts[static_cast<size_t>(b)] =
                                dot_ext_fp(q_vec.subspan(s0, sl), std::span<const Fp>(row_ptr + s0, sl));
                        }
                        ExtField acc = ExtField::zero();
                        for (const auto& p : parts) acc += p;
                        out_dots[r] = acc;
                    } else {
                        out_dots[r] = dot_ext_fp(q_vec, std::span<const Fp>(row_ptr, span_len));
                    }
                }
            }
        } else {
            const auto dext = tree.data_ext();
            if (m_act >= 4) {
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (m_act * span_len >= 16384)
#endif
                for (int64_t r = 0; r < static_cast<int64_t>(m_act); ++r) {
                    const ExtField* row_ptr = dext.data() + static_cast<size_t>(r) * k_data + col_offset;
                    out_dots[static_cast<size_t>(r)] =
                        ExtField::dot_n(q_vec, std::span<const ExtField>(row_ptr, span_len));
                }
            } else {
                for (size_t r = 0; r < m_act; ++r) {
                    const ExtField* row_ptr = dext.data() + r * k_data + col_offset;
                    if (span_len >= 16384) {
                        constexpr size_t kBlock = 16384;
                        const size_t nb = (span_len + kBlock - 1) / kBlock;
                        std::vector<ExtField> parts(nb, ExtField::zero());
#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
                        for (int64_t b = 0; b < static_cast<int64_t>(nb); ++b) {
                            const size_t s0 = static_cast<size_t>(b) * kBlock;
                            const size_t sl = std::min(kBlock, span_len - s0);
                            parts[static_cast<size_t>(b)] =
                                ExtField::dot_n(q_vec.subspan(s0, sl), std::span<const ExtField>(row_ptr + s0, sl));
                        }
                        ExtField acc = ExtField::zero();
                        for (const auto& p : parts) acc += p;
                        out_dots[r] = acc;
                    } else {
                        out_dots[r] = ExtField::dot_n(q_vec, std::span<const ExtField>(row_ptr, span_len));
                    }
                }
            }
        }
    };

#if defined(ARCHZKP_CUDA_ENABLED)
    const ExtField* eff_d_ext = (d_ext_override != nullptr) ? d_ext_override : tree.device_data_ext();
    const bool allow_gpu_dots =
        prefer_cuda && is_cuda_available() && (cuda::cuda_query_free_vram_bytes() >= (768ULL << 20));
    const bool resident_input = allow_gpu_dots &&
        ((tree.compact_source() && tree.compact_source()->has_device_segments()) ||
         (layout.is_ext && eff_d_ext != nullptr));
    std::vector<cuda::TensorDotQuery> gpu_tensor_queries;
    std::vector<cuda::RowDotQuery> gpu_dense_queries;
    if (allow_gpu_dots) {
        gpu_tensor_queries.reserve(num_tg);
        gpu_dense_queries.reserve(num_dm);
    }
#else
    (void)prefer_cuda;
    (void)d_ext_override;
#endif

    const void* tree_data_ptr = tree_row_source_identity(tree);
    const bool can_share_cache = (shared_cache_opt != nullptr && tree_data_ptr != nullptr);
    std::vector<size_t> new_tg_indices;
    std::vector<size_t> new_dm_indices;
    if (can_share_cache) {
        new_tg_indices.reserve(num_tg);
        new_dm_indices.reserve(num_dm);
    }

    for (size_t g = 0; g < num_tg; ++g) {
        const auto& tg = cache.tensor_groups[g];
#if defined(ARCHZKP_CUDA_ENABLED)
        const size_t span_len = size_t(1) << tg.active_bits;
#endif
        const auto active_pt = std::span<const ExtField>(tg.col_pt_data).first(tg.active_bits);
        const auto out_sp = std::span<ExtField>(cache.cclaims[g].a_proj.data(), m_act);

        if (can_share_cache) {
            bool hit = false;
            for (const auto& cp : shared_cache_opt->tensor_projs) {
                if (cp.data_ptr == tree_data_ptr && cp.is_ext == layout.is_ext &&
                    cp.m_rows == layout.m_rows && cp.k_data == layout.k_data &&
                    cp.col_offset == tg.col_offset && cp.active_bits == tg.active_bits &&
                    cp.active_pt.size() == active_pt.size() &&
                    std::equal(cp.active_pt.begin(), cp.active_pt.end(), active_pt.begin())) {
                    std::memcpy(out_sp.data(), cp.a_proj.data(), m_act * sizeof(ExtField));
                    hit = true;
                    break;
                }
            }
            if (hit) continue;
            new_tg_indices.push_back(g);
        }

#if defined(ARCHZKP_CUDA_ENABLED)
        if (allow_gpu_dots && (resident_input || m_act * span_len >= 65536ULL)) {
            gpu_tensor_queries.push_back(cuda::TensorDotQuery{tg.col_offset, tg.active_bits, active_pt, out_sp});
            continue;
        }
#endif
        compute_cpu_tensor_row_dots(tg.col_offset, active_pt, out_sp);
    }

    for (size_t d = 0; d < num_dm; ++d) {
        const auto out_sp = std::span<ExtField>(cache.cclaims[num_tg + d].a_proj.data(), m_act);

        if (can_share_cache) {
            bool hit = false;
            for (const auto& cp : shared_cache_opt->dense_projs) {
                if (cp.data_ptr == tree_data_ptr && cp.is_ext == layout.is_ext &&
                    cp.m_rows == layout.m_rows && cp.k_data == layout.k_data &&
                    cp.q_col.size() == dense_terms[d].q_col.size() &&
                    std::equal(cp.q_col.begin(), cp.q_col.end(), dense_terms[d].q_col.begin())) {
                    std::memcpy(out_sp.data(), cp.a_proj.data(), m_act * sizeof(ExtField));
                    hit = true;
                    break;
                }
            }
            if (hit) continue;
            new_dm_indices.push_back(d);
        }

#if defined(ARCHZKP_CUDA_ENABLED)
        if (allow_gpu_dots && (resident_input || m_act * dense_terms[d].q_col.size() >= 65536ULL)) {
            gpu_dense_queries.push_back(cuda::RowDotQuery{0ULL, dense_terms[d].q_col, out_sp});
            continue;
        }
#endif
        compute_cpu_row_dots(0ULL, dense_terms[d].q_col, out_sp);
    }

#if defined(ARCHZKP_CUDA_ENABLED)
    if (!gpu_tensor_queries.empty()) {
        if (!layout.is_ext) {
            cuda::cuda_matrix_row_dots_tensor_batch_fp(
                tree.data_fp(), m_act, k_data, gpu_tensor_queries, tree.device_data_fp(), tree.compact_source());
        } else {
            cuda::cuda_matrix_row_dots_tensor_batch_ext(
                tree.data_ext(), m_act, k_data, gpu_tensor_queries, eff_d_ext);
        }
    }
    if (!gpu_dense_queries.empty()) {
        if (!layout.is_ext) {
            cuda::cuda_matrix_row_dots_batch_fp(
                tree.data_fp(), m_act, k_data, gpu_dense_queries, tree.device_data_fp(), tree.compact_source());
        } else {
            cuda::cuda_matrix_row_dots_batch_ext(
                tree.data_ext(), m_act, k_data, gpu_dense_queries, eff_d_ext);
        }
    }
#endif

    if (can_share_cache) {
        for (size_t g : new_tg_indices) {
            const auto& tg = cache.tensor_groups[g];
            SharedRowDotsCache::CachedTensorProj entry;
            entry.data_ptr = tree_data_ptr;
            entry.is_ext = layout.is_ext;
            entry.m_rows = layout.m_rows;
            entry.k_data = layout.k_data;
            entry.col_offset = tg.col_offset;
            entry.active_bits = tg.active_bits;
            entry.active_pt.assign(tg.col_pt_data.begin(),
                                   tg.col_pt_data.begin() + static_cast<ptrdiff_t>(tg.active_bits));
            entry.a_proj.assign(cache.cclaims[g].a_proj.begin(),
                                cache.cclaims[g].a_proj.begin() + static_cast<ptrdiff_t>(m_act));
            shared_cache_opt->tensor_projs.push_back(std::move(entry));
        }
        for (size_t d : new_dm_indices) {
            SharedRowDotsCache::CachedDenseProj entry;
            entry.data_ptr = tree_data_ptr;
            entry.is_ext = layout.is_ext;
            entry.m_rows = layout.m_rows;
            entry.k_data = layout.k_data;
            entry.q_col = dense_terms[d].q_col;
            entry.a_proj.assign(cache.cclaims[num_tg + d].a_proj.begin(),
                                cache.cclaims[num_tg + d].a_proj.begin() + static_cast<ptrdiff_t>(m_act));
            shared_cache_opt->dense_projs.push_back(std::move(entry));
        }
    }

    return cache;
}

// Materialize full column weight vector q_col (length k_poly = k_msg + b_tail) on Prover from deduplicated TreeClaimCache
// and DenseMatrixTerms given folded row weights w_row (length m_rows) via Kronecker factoring (zero 805 MiB eq_vals!).
std::vector<ExtField> materialize_folded_q_col_from_cache(const JointMatrixLayout& layout,
                                                          const TreeClaimCache& cache,
                                                          std::span<const DenseMatrixTerm> dense_terms,
                                                          std::span<const ExtField> w_row,
                                                          ExtField tree_scale) {
    const size_t m_act = static_cast<size_t>(layout.m_rows);
    std::vector<ExtField> q_col(static_cast<size_t>(layout.k_poly), ExtField::zero());
    for (const auto& tg : cache.tensor_groups) {
        const ExtField row_dot =
            ExtField::dot_n(w_row, std::span<const ExtField>(tg.q_row_orig.data(), m_act));
        const ExtField eff = tree_scale * row_dot;
        if (eff.is_zero()) continue;
        const size_t off = tg.col_offset;
        const uint32_t abits = tg.active_bits;
        const uint32_t log_lo = std::min<uint32_t>(abits, 10U);
        const uint32_t log_hi = abits - log_lo;
        const size_t n_lo = size_t(1) << log_lo;
        const size_t n_hi = size_t(1) << log_hi;
        const auto active_pt = std::span<const ExtField>(tg.col_pt_data).first(abits);
        const auto eq_lo = build_eq_table(active_pt.first(log_lo));
        auto eq_hi = build_eq_table(active_pt.subspan(log_lo, log_hi));
        for (auto& v : eq_hi) v *= eff;
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (n_hi * n_lo >= 16384)
#endif
        for (int64_t hi = 0; hi < static_cast<int64_t>(n_hi); ++hi) {
            const ExtField eh = eq_hi[static_cast<size_t>(hi)];
            ExtField* dst = q_col.data() + off + (static_cast<size_t>(hi) << log_lo);
            for (size_t lo = 0; lo < n_lo; ++lo) {
                dst[lo] += eh * eq_lo[lo];
            }
        }
    }
    for (const auto& dm : dense_terms) {
        const ExtField row_dot = ExtField::dot_n(w_row, dm.q_row);
        const ExtField eff = tree_scale * dm.scale * row_dot;
        if (eff.is_zero()) continue;
        const size_t len = dm.q_col.size();
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (len >= 16384)
#endif
        for (int64_t c = 0; c < static_cast<int64_t>(len); ++c) {
            q_col[static_cast<size_t>(c)] += eff * dm.q_col[static_cast<size_t>(c)];
        }
    }
    return q_col;
}

// Compute sum_{r, c} W[r, c] * A[r, c] and run log2_m_rows plain degree-2 Sum-Check rounds over rows.
// Returns (row_gammas, w_row, cur_end).
struct RowMergeOutcome {
    std::vector<ExtField> gammas;
    std::vector<ExtField> w_row;
    ExtField eps_row = ExtField::one();
    ExtField pp_row = ExtField::one();
    ExtField cur_end = ExtField::zero();
    uint32_t u_slot_base = 0;
};

// Run log2_m_rows Row-Merge Sum-Check rounds directly on precomputed compact (q_row_i, a_proj_i) vectors.
RowMergeOutcome run_prover_row_merge_sumcheck(uint32_t tree_idx,
                                              const JointMatrixLayout& layout,
                                              std::vector<CompactClaim> cclaims,
                                              ExtField pub_c,
                                              ExtField diff_pub_minus_c,
                                              bool is_masked,
                                              uint32_t u_slot_base,
                                              const std::vector<ExtField>& u_mask_vals,
                                              RowMergeSumCheckProof& prf_out,
                                              Transcript& tr) {
    const uint32_t ell = layout.log2_m_rows;
    const size_t m_pow2 = static_cast<size_t>(layout.m_rows_pow2);
    const size_t m_act = static_cast<size_t>(layout.m_rows);

    RowMergeOutcome out;
    out.u_slot_base = u_slot_base;
    prf_out.is_masked = is_masked;
    prf_out.round_evals.clear();

    if (ell == 0U) {
        out.w_row = {ExtField::one()};
        out.eps_row = ExtField::one();
        out.pp_row = ExtField::one();
        out.cur_end = pub_c;
        return out;
    }

    PlainQuadHidingPoly hpoly;
    hpoly.num_vars = ell;
    hpoly.slot_base = u_slot_base;
    if (is_masked) {
        hpoly.u = u_mask_vals;
        prf_out.hs = hpoly.total_sum();
        tr.absorb_ext("pcs/t" + std::to_string(tree_idx) + "/rm_hs", prf_out.hs);
    } else {
        prf_out.hs = ExtField::zero();
    }

    out.eps_row = squeeze_ext_nonzero(tr, "pcs/t" + std::to_string(tree_idx) + "/rm_eps");
    ExtField cur = prf_out.hs + out.eps_row * pub_c;
    ExtField prefix_u = ExtField::zero();
    ExtField prod_gamma = ExtField::one();

    out.gammas.resize(ell);
    prf_out.round_evals.resize(ell);
    size_t cur_len = m_pow2;

    for (uint32_t j = 0; j < ell; ++j) {
        const size_t half = cur_len >> 1;
        ExtField f0 = ExtField::zero();
        ExtField f1 = ExtField::zero();
        ExtField f2 = ExtField::zero();

        for (const auto& cc : cclaims) {
            for (size_t idx = 0; idx < half; ++idx) {
                const ExtField q0 = cc.q_row[2 * idx];
                const ExtField q1 = cc.q_row[2 * idx + 1];
                const ExtField a0 = cc.a_proj[2 * idx];
                const ExtField a1 = cc.a_proj[2 * idx + 1];
                const ExtField q2 = (q1 + q1) - q0;
                const ExtField a2 = (a1 + a1) - a0;
                f0 += q0 * a0;
                f1 += q1 * a1;
                f2 += q2 * a2;
            }
        }

        std::array<ExtField, 3> u_ev = {ExtField::zero(), ExtField::zero(), ExtField::zero()};
        if (is_masked) {
            u_ev = hpoly.round_evals(j, prefix_u);
        }

        // Shift by K * X where K = eps_row * diff_pub_minus_c * prod_{i < j} gamma_i
        const ExtField shift_k = out.eps_row * diff_pub_minus_c * prod_gamma;
        const ExtField h0 = u_ev[0] + out.eps_row * f0;
        const ExtField h1 = u_ev[1] + out.eps_row * f1 + shift_k;
        const ExtField h2 = u_ev[2] + out.eps_row * f2 + (shift_k + shift_k);
        ARCHZKP_CHECK(h0 + h1 == cur);

        prf_out.round_evals[j] = {h0, h2};
        tr.absorb_ext("pcs/t" + std::to_string(tree_idx) + "/rm_r" + std::to_string(j) + "_h0", h0);
        tr.absorb_ext("pcs/t" + std::to_string(tree_idx) + "/rm_r" + std::to_string(j) + "_h2", h2);

        const ExtField gj = tr.squeeze_ext("pcs/t" + std::to_string(tree_idx) + "/rm_g" + std::to_string(j));
        out.gammas[j] = gj;
        cur = eval_quad_012(h0, cur - h0, h2, gj);

        if (is_masked) {
            prefix_u = prefix_u * gj + hpoly.eval_ur(j, gj);
        }
        prod_gamma *= gj;

        // Fold each compact claim's q_row and a_proj along bit j
        for (auto& cc : cclaims) {
            for (size_t idx = 0; idx < half; ++idx) {
                cc.q_row[idx] = cc.q_row[2 * idx] + gj * (cc.q_row[2 * idx + 1] - cc.q_row[2 * idx]);
                cc.a_proj[idx] = cc.a_proj[2 * idx] + gj * (cc.a_proj[2 * idx + 1] - cc.a_proj[2 * idx]);
            }
            cc.q_row.resize(half);
            cc.a_proj.resize(half);
        }
        cur_len = half;
    }

    out.pp_row = prod_gamma;
    out.cur_end = cur;
    const auto w_full = build_eq_table(out.gammas);
    out.w_row.assign(w_full.begin(), w_full.begin() + static_cast<ptrdiff_t>(m_act));
    return out;
}

RowMergeOutcome run_verifier_row_merge_sumcheck(uint32_t tree_idx,
                                                const JointMatrixLayout& layout,
                                                ExtField pub_c,
                                                bool is_masked,
                                                uint32_t u_slot_base,
                                                const RowMergeSumCheckProof& prf,
                                                Transcript& tr) {
    const uint32_t ell = layout.log2_m_rows;
    const size_t m_act = static_cast<size_t>(layout.m_rows);
    RowMergeOutcome out;
    out.u_slot_base = u_slot_base;

    if (ell == 0U) {
        if (!prf.round_evals.empty()) {
            throw std::runtime_error("Expected 0 row-merge rounds for 1-row matrix");
        }
        out.w_row = {ExtField::one()};
        out.eps_row = ExtField::one();
        out.pp_row = ExtField::one();
        out.cur_end = pub_c;
        return out;
    }

    if (prf.round_evals.size() != ell) {
        throw std::runtime_error("Row-merge Sum-Check round count mismatch");
    }
    if (is_masked) {
        tr.absorb_ext("pcs/t" + std::to_string(tree_idx) + "/rm_hs", prf.hs);
    }

    out.eps_row = squeeze_ext_nonzero(tr, "pcs/t" + std::to_string(tree_idx) + "/rm_eps");
    ExtField cur = (is_masked ? prf.hs : ExtField::zero()) + out.eps_row * pub_c;
    ExtField prod_gamma = ExtField::one();
    out.gammas.resize(ell);

    for (uint32_t j = 0; j < ell; ++j) {
        const ExtField h0 = prf.round_evals[j][0];
        const ExtField h2 = prf.round_evals[j][1];
        const ExtField h1 = cur - h0;  // h(1) omitted from wire!
        tr.absorb_ext("pcs/t" + std::to_string(tree_idx) + "/rm_r" + std::to_string(j) + "_h0", h0);
        tr.absorb_ext("pcs/t" + std::to_string(tree_idx) + "/rm_r" + std::to_string(j) + "_h2", h2);
        const ExtField gj = tr.squeeze_ext("pcs/t" + std::to_string(tree_idx) + "/rm_g" + std::to_string(j));
        out.gammas[j] = gj;
        cur = eval_quad_012(h0, h1, h2, gj);
        prod_gamma *= gj;
    }

    out.pp_row = prod_gamma;
    out.cur_end = cur;
    const auto w_full = build_eq_table(out.gammas);
    out.w_row.assign(w_full.begin(), w_full.begin() + static_cast<ptrdiff_t>(m_act));
    return out;
}

// ============================================================================
// POSIX Atomic File Helpers for ModelVault (0600 + fsync + dir fsync + flock)
// ============================================================================

#if !defined(_WIN32)
void fsync_directory(const std::string& dir_path) {
    const int dfd = ::open(dir_path.c_str(), O_RDONLY | O_DIRECTORY);
    if (dfd < 0) {
        throw std::runtime_error("ModelVault: failed to open directory for fsync: " + dir_path);
    }
    const int rc = ::fsync(dfd);
    ::close(dfd);
    if (rc != 0) {
        throw std::runtime_error("ModelVault: dir fsync failed: " + dir_path);
    }
}

void atomic_write_file_0600(const std::string& dir_path,
                            const std::string& filename,
                            std::span<const uint8_t> data) {
    const std::string target = dir_path + "/" + filename;
    const std::string tmp = dir_path + "/." + filename + ".tmp." + std::to_string(::getpid());
    ::unlink(tmp.c_str());

    const int fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600);
    if (fd < 0) {
        throw std::runtime_error("ModelVault: failed to create temp file (0600): " + tmp);
    }
    size_t written = 0;
    while (written < data.size()) {
        const ssize_t n = ::write(fd, data.data() + written, data.size() - written);
        if (n < 0) {
            if (errno == EINTR) continue;
            ::close(fd);
            ::unlink(tmp.c_str());
            throw std::runtime_error("ModelVault: write failed: " + tmp);
        }
        written += static_cast<size_t>(n);
    }
    if (::fsync(fd) != 0) {
        ::close(fd);
        ::unlink(tmp.c_str());
        throw std::runtime_error("ModelVault: fsync failed: " + tmp);
    }
    if (::fchmod(fd, 0600) != 0) {
        ::close(fd);
        ::unlink(tmp.c_str());
        throw std::runtime_error("ModelVault: fchmod 0600 failed: " + tmp);
    }
    ::close(fd);

    if (::rename(tmp.c_str(), target.c_str()) != 0) {
        ::unlink(tmp.c_str());
        throw std::runtime_error("ModelVault: atomic rename failed: " + target);
    }
    fsync_directory(dir_path);
}

std::vector<uint8_t> read_vault_file_strict_0600(const std::string& path,
                                                 size_t max_bytes = 64ULL * 1024ULL * 1024ULL,
                                                 bool exact_size = false) {
    const int fd = ::open(path.c_str(), O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
    if (fd < 0) {
        throw std::runtime_error("ModelVault: failed to securely open file (refusing symlinks): " + path);
    }
    struct stat st {};
    if (::fstat(fd, &st) != 0) {
        ::close(fd);
        throw std::runtime_error("ModelVault: fstat failed: " + path);
    }
    if (!S_ISREG(st.st_mode)) {
        ::close(fd);
        throw std::runtime_error("ModelVault: refusing non-regular file: " + path);
    }
    if ((st.st_mode & 0077) != 0) {
        ::close(fd);
        throw std::runtime_error("ModelVault: refusing insecure file permissions (expected 0600): " + path);
    }
    if (st.st_uid != ::geteuid()) {
        ::close(fd);
        throw std::runtime_error("ModelVault: refusing file not owned by current user: " + path);
    }
    if (st.st_size < 0 || static_cast<uint64_t>(st.st_size) > static_cast<uint64_t>(max_bytes)) {
        ::close(fd);
        throw std::runtime_error("ModelVault: file size out of safe bounds: " + path);
    }
    if (exact_size && static_cast<uint64_t>(st.st_size) != static_cast<uint64_t>(max_bytes)) {
        ::close(fd);
        throw std::runtime_error("ModelVault: unexpected exact file size: " + path);
    }
    std::vector<uint8_t> out(static_cast<size_t>(st.st_size));
    size_t got = 0;
    while (got < out.size()) {
        const ssize_t n = ::read(fd, out.data() + got, out.size() - got);
        if (n < 0) {
            if (errno == EINTR) continue;
            ::close(fd);
            throw std::runtime_error("ModelVault: read failed: " + path);
        }
        if (n == 0) break;
        got += static_cast<size_t>(n);
    }
    ::close(fd);
    if (exact_size && got != max_bytes) {
        throw std::runtime_error("ModelVault: short read on exact-size file: " + path);
    }
    out.resize(got);
    return out;
}

void verify_vault_dir_strict_0700(const std::string& dir_path) {
    struct stat dst {};
    if (::lstat(dir_path.c_str(), &dst) != 0 || S_ISLNK(dst.st_mode) || !S_ISDIR(dst.st_mode)) {
        throw std::runtime_error("ModelVault: invalid or symlinked vault directory: " + dir_path);
    }
    if ((dst.st_mode & 0077) != 0) {
        throw std::runtime_error("ModelVault: refusing vault directory with group/world permissions (expected 0700): " +
                                 dir_path);
    }
    if (dst.st_uid != ::geteuid()) {
        throw std::runtime_error("ModelVault: refusing vault directory not owned by current user: " + dir_path);
    }
}

class ScopedFileLock {
public:
    explicit ScopedFileLock(const std::string& lock_path, bool shared = false) {
        fd_ = ::open(lock_path.c_str(), O_CREAT | O_RDWR | O_NOFOLLOW | O_CLOEXEC, 0600);
        if (fd_ < 0) {
            throw std::runtime_error("ModelVault: failed to securely open lock file: " + lock_path);
        }
        struct stat st {};
        if (::fstat(fd_, &st) != 0 || !S_ISREG(st.st_mode)) {
            ::close(fd_);
            fd_ = -1;
            throw std::runtime_error("ModelVault: lock file is not a regular file: " + lock_path);
        }
        if ((st.st_mode & 0077) != 0) {
            ::close(fd_);
            fd_ = -1;
            throw std::runtime_error("ModelVault: refusing lock file with group/world permissions (expected 0600): " +
                                     lock_path);
        }
        if (st.st_uid != ::geteuid()) {
            ::close(fd_);
            fd_ = -1;
            throw std::runtime_error("ModelVault: refusing lock file not owned by current user: " + lock_path);
        }
        const int op = (shared ? LOCK_SH : LOCK_EX) | LOCK_NB;
        if (::flock(fd_, op) != 0) {
            ::close(fd_);
            fd_ = -1;
            throw std::runtime_error("ModelVault: concurrent vault access locked: " + lock_path);
        }
    }
    ~ScopedFileLock() {
        if (fd_ >= 0) {
            ::flock(fd_, LOCK_UN);
            ::close(fd_);
        }
    }
    ScopedFileLock(const ScopedFileLock&) = delete;
    ScopedFileLock& operator=(const ScopedFileLock&) = delete;

private:
    int fd_ = -1;
};
#else
void verify_vault_dir_strict_0700(const std::string&) {}

void atomic_write_file_0600(const std::string& dir_path,
                            const std::string& filename,
                            std::span<const uint8_t> data) {
    const std::filesystem::path target = std::filesystem::path(dir_path) / filename;
    const std::filesystem::path tmp =
        std::filesystem::path(dir_path) /
        ("." + filename + ".tmp." + std::to_string(::GetCurrentProcessId()) + "." +
         std::to_string(::GetCurrentThreadId()));
    const std::wstring tmp_w = tmp.wstring();
    const std::wstring dst_w = target.wstring();
    (void)::DeleteFileW(tmp_w.c_str());

    HANDLE h = ::CreateFileW(tmp_w.c_str(),
                             GENERIC_WRITE,
                             0,
                             nullptr,
                             CREATE_ALWAYS,
                             FILE_ATTRIBUTE_NORMAL,
                             nullptr);
    if (h == INVALID_HANDLE_VALUE) {
        throw std::runtime_error("ModelVault: Win32 CreateFileW failed for temp file: " + tmp.string());
    }

    size_t written = 0;
    while (written < data.size()) {
        const DWORD chunk = static_cast<DWORD>(std::min<size_t>(data.size() - written, 1ULL << 28));
        DWORD n = 0;
        if (!::WriteFile(h, data.data() + written, chunk, &n, nullptr) || n == 0) {
            (void)::CloseHandle(h);
            (void)::DeleteFileW(tmp_w.c_str());
            throw std::runtime_error("ModelVault: Win32 WriteFile failed: " + tmp.string());
        }
        written += static_cast<size_t>(n);
    }
    if (!::FlushFileBuffers(h)) {
        (void)::CloseHandle(h);
        (void)::DeleteFileW(tmp_w.c_str());
        throw std::runtime_error("ModelVault: Win32 FlushFileBuffers failed: " + tmp.string());
    }
    if (!::CloseHandle(h)) {
        (void)::DeleteFileW(tmp_w.c_str());
        throw std::runtime_error("ModelVault: Win32 CloseHandle failed: " + tmp.string());
    }
    if (!::MoveFileExW(tmp_w.c_str(), dst_w.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
        (void)::DeleteFileW(tmp_w.c_str());
        throw std::runtime_error("ModelVault: Win32 MoveFileExW failed: " + target.string());
    }
}

std::vector<uint8_t> read_vault_file_strict_0600(const std::string& path,
                                                 size_t max_bytes = 64ULL * 1024ULL * 1024ULL,
                                                 bool exact_size = false) {
    if (exact_size) {
        return BinaryReader::load_file_exact(path, max_bytes);
    }
    return BinaryReader::load_file_bounded(path, max_bytes);
}

class ScopedFileLock {
public:
    explicit ScopedFileLock(const std::string& lock_path, bool shared = false) {
        (void)shared;
        const std::wstring wpath = std::filesystem::path(lock_path).wstring();
        h_ = ::CreateFileW(wpath.c_str(),
                           GENERIC_READ | GENERIC_WRITE,
                           FILE_SHARE_READ | FILE_SHARE_WRITE,
                           nullptr,
                           OPEN_ALWAYS,
                           FILE_ATTRIBUTE_NORMAL,
                           nullptr);
        if (h_ == INVALID_HANDLE_VALUE) {
            throw std::runtime_error("ModelVault: failed to open Windows lock file: " + lock_path);
        }
        OVERLAPPED ov{};
        if (!::LockFileEx(h_, LOCKFILE_EXCLUSIVE_LOCK, 0, MAXDWORD, MAXDWORD, &ov)) {
            ::CloseHandle(h_);
            h_ = INVALID_HANDLE_VALUE;
            throw std::runtime_error("ModelVault: failed to acquire Windows file lock: " + lock_path);
        }
    }
    ~ScopedFileLock() {
        if (h_ != INVALID_HANDLE_VALUE) {
            OVERLAPPED ov{};
            (void)::UnlockFileEx(h_, 0, MAXDWORD, MAXDWORD, &ov);
            (void)::CloseHandle(h_);
            h_ = INVALID_HANDLE_VALUE;
        }
    }
    ScopedFileLock(const ScopedFileLock&) = delete;
    ScopedFileLock& operator=(const ScopedFileLock&) = delete;

private:
    HANDLE h_ = INVALID_HANDLE_VALUE;
};
#endif

inline bool ct_eq_32(const Digest256& a, const Digest256& b) noexcept {
    uint8_t diff = 0U;
    for (size_t i = 0; i < 32; ++i) {
        diff |= static_cast<uint8_t>(a[i] ^ b[i]);
    }
    return diff == 0U;
}

Digest256 compute_vault_header_mac(const Seed256& prf_seed, std::span<const uint8_t> body) {
    static constexpr uint8_t kTag[14] = {'A', 'Z', 'K', 'P', '_', 'V', 'L', 'T', '_', 'H', 'M', 'A', 'C', '2'};
    Blake3State st;
    st.init_keyed(prf_seed);
    st.update(kTag);
    st.update(body);
    return st.finalize_256();
}

Digest256 compute_vault_quota_mac(const Seed256& prf_seed, std::span<const uint8_t> body) {
    static constexpr uint8_t kTag[14] = {'A', 'Z', 'K', 'P', '_', 'V', 'L', 'T', '_', 'Q', 'M', 'A', 'C', '2'};
    Blake3State st;
    st.init_keyed(prf_seed);
    st.update(kTag);
    st.update(body);
    return st.finalize_256();
}

std::vector<uint8_t> encode_quota_payload(const Seed256& prf_seed,
                                          uint64_t used_queries,
                                          uint64_t max_queries,
                                          const Digest256& root) {
    BinaryWriter w;
    w.write_fixed_magic(kVaultQuotaMagic);
    w.write_u64_le(used_queries);
    w.write_u64_le(max_queries);
    write_digest(w, root);
    const Digest256 mac = compute_vault_quota_mac(prf_seed, w.data());
    write_digest(w, mac);
    return w.data();
}

void decode_quota_payload(const Seed256& prf_seed,
                          std::span<const uint8_t> raw,
                          uint64_t& used_out,
                          uint64_t& max_out,
                          Digest256& root_out) {
    if (raw.size() != 8 + 8 + 8 + 32 + 32) {
        throw std::runtime_error("ModelVault: corrupted quota_state.bin length");
    }
    const Digest256 expected_mac = compute_vault_quota_mac(prf_seed, raw.first(raw.size() - 32));
    BinaryReader r(raw);
    r.expect_fixed_magic(kVaultQuotaMagic);
    used_out = r.read_u64_le();
    max_out = r.read_u64_le();
    root_out = read_digest(r);
    const Digest256 got_mac = read_digest(r);
    if (!ct_eq_32(got_mac, expected_mac)) {
        throw std::runtime_error("ModelVault: quota_state.bin keyed MAC mismatch");
    }
}

}  // namespace

// ============================================================================
// TableRegistration & JointMatrixLayout
// ============================================================================

TableRegistration TableRegistration::make(std::string name, std::vector<uint32_t> shape) {
    if (name.empty()) {
        throw std::invalid_argument("TableRegistration name must be non-empty");
    }
    uint64_t prod = 1ULL;
    for (uint32_t d : shape) {
        if (d == 0U || !is_pow2_u64(d)) {
            throw std::invalid_argument("TableRegistration dimension must be a power of 2");
        }
        if (prod > (std::numeric_limits<uint64_t>::max() / static_cast<uint64_t>(d))) {
            throw std::overflow_error("TableRegistration shape product overflows uint64_t");
        }
        prod *= static_cast<uint64_t>(d);
    }
    return TableRegistration{std::move(name), std::move(shape), prod};
}

namespace {

double min_discrete_proximity_col_bits(uint64_t k_msg,
                                       uint64_t b_tail,
                                       uint32_t rate_inv,
                                       const RegimeParams& regime) {
    const uint32_t tree_q_pcs = regime.q_pcs_for_rate(rate_inv);
    auto level_bits = [&](uint64_t l_r, uint64_t n_r) -> double {
        if (n_r == 0ULL || l_r >= n_r) {
            return 0.0;
        }
        const double rho_r = static_cast<double>(l_r) / static_cast<double>(n_r);
        if (!(rho_r > 0.0 && rho_r < 1.0)) {
            return 0.0;
        }
        const double delta_cont = RegimeParams::proximity_delta_rho(regime.regime, rho_r);
        const double delta_disc = std::max(0.0, delta_cont - 1.0 / static_cast<double>(n_r));
        if (!(delta_disc > 0.0 && delta_disc < 1.0)) {
            return 0.0;
        }
        return static_cast<double>(tree_q_pcs) * (-std::log2(1.0 - delta_disc));
    };

    // Level 0 (master RS domain)
    double min_bits = level_bits(k_msg + b_tail, k_msg * static_cast<uint64_t>(rate_inv));
    // Every recursive CodeSwitch fold round (including the final/base-case round)
    const auto sched = compute_code_switch_schedule(k_msg, b_tail, rate_inv, regime);
    for (const auto& st : sched) {
        const double round_bits = level_bits(st.l_next(), st.n_next);
        if (round_bits < min_bits) {
            min_bits = round_bits;
        }
    }
    return min_bits;
}

}  // namespace

JointMatrixLayout JointMatrixLayout::build(uint32_t tree_id,
                                           bool is_ext,
                                           std::span<const TableRegistration> regs,
                                           uint64_t target_k_data,
                                           uint64_t b_tail,
                                           const RegimeParams& regime,
                                           bool attach_periodic_mask,
                                           uint64_t min_mask_slots,
                                           bool has_static_ood_anchor,
                                           bool use_online_rate) {
    if (regs.empty()) {
        throw std::invalid_argument("JointMatrixLayout::build requires at least 1 table");
    }
    if (target_k_data == 0ULL || !is_pow2_u64(target_k_data) ||
        target_k_data > (1ULL << GOLDILOCKS_TWO_ADICITY)) {
        throw std::invalid_argument("JointMatrixLayout target_k_data must be a power of 2 <= 2^32");
    }
    if (has_static_ood_anchor && regime.num_ood_samples == 0U) {
        throw std::invalid_argument("JointMatrixLayout: has_static_ood_anchor requires regime.num_ood_samples > 0");
    }
    const uint32_t tree_rate_inv = regime.rate_inv_for(use_online_rate);
    const uint32_t tree_q_pcs = regime.q_pcs_for(use_online_rate);
    const uint64_t blinding_slots = static_cast<uint64_t>(regime.per_opening_blinding_slots_for(use_online_rate));
    const uint64_t min_b_tail =
        blinding_slots + (has_static_ood_anchor ? (3ULL * static_cast<uint64_t>(regime.num_ood_samples)) : 0ULL);
    if (b_tail < min_b_tail || b_tail > (1ULL << GOLDILOCKS_TWO_ADICITY)) {
        throw std::invalid_argument("JointMatrixLayout b_tail out of valid range");
    }
    if (!is_pow2_u64(tree_rate_inv) || tree_rate_inv < 2U || tree_rate_inv > 1024U) {
        throw std::invalid_argument("Invalid rs_rate_inv in RegimeParams");
    }
    if (min_mask_slots > (1ULL << 30)) {
        throw std::invalid_argument("JointMatrixLayout min_mask_slots exceeds 2^30 limit");
    }

    JointMatrixLayout lay;
    lay.tree_id = tree_id;
    lay.is_ext = is_ext;
    lay.has_periodic_mask = attach_periodic_mask;
    lay.has_static_ood_anchor = has_static_ood_anchor;
    lay.is_online_rate = use_online_rate;
    lay.k_data = target_k_data;
    lay.log2_k_data = log2_exact_u64(target_k_data);
    lay.b_tail = b_tail;
    lay.rate_inv = tree_rate_inv;

    if (attach_periodic_mask) {
        const uint64_t min_k_zk = std::max<uint64_t>(
            regime.periodic_mask_n_zk,
            next_pow2_u64(min_mask_slots + blinding_slots + 16ULL));
        lay.k_zk = next_pow2_u64(min_k_zk);
        if (lay.k_zk > (1ULL << GOLDILOCKS_TWO_ADICITY) / static_cast<uint64_t>(lay.rate_inv)) {
            throw std::invalid_argument("JointMatrixLayout n_zk_code exceeds Goldilocks 2^32 NTT limit");
        }
        lay.n_zk_code = lay.k_zk * static_cast<uint64_t>(lay.rate_inv);
    }

    // Coset-folded tail blinding: P_r(X) = A_r(X) + X^{k_msg} R_r(X) of exact length k_poly = k_msg + b_tail.
    // Whenever b_tail <= k_data (and soundness holds at rho_eff = (k_data + b_tail)/(rate_inv * k_data)),
    // k_msg == k_data with ZERO power-of-2 doubling!
    uint64_t min_k_msg = std::max<uint64_t>(lay.k_data, next_pow2_u64(lay.b_tail));
    if (attach_periodic_mask && min_k_msg < lay.k_zk) {
        min_k_msg = lay.k_zk;
    }
    const uint64_t max_k_msg = (1ULL << GOLDILOCKS_TWO_ADICITY) / static_cast<uint64_t>(lay.rate_inv);
    while (min_k_msg <= max_k_msg &&
           min_k_msg * static_cast<uint64_t>(lay.rate_inv) <= static_cast<uint64_t>(tree_q_pcs)) {
        min_k_msg <<= 1U;
    }
    if (regime.target_security_bits > 0U) {
        const double needed_col_bits = static_cast<double>(regime.needed_col_bits());
        while (min_k_msg <= max_k_msg) {
            const double col_bits =
                min_discrete_proximity_col_bits(min_k_msg, lay.b_tail, lay.rate_inv, regime);
            if (col_bits >= needed_col_bits - 1e-9) {
                break;
            }
            if (min_k_msg > (max_k_msg >> 1U)) {
                throw std::invalid_argument(
                    "JointMatrixLayout: cannot satisfy discrete proximity soundness within Goldilocks 2^32 domain");
            }
            min_k_msg <<= 1U;
        }
    }
    if (min_k_msg > max_k_msg) {
        throw std::invalid_argument("JointMatrixLayout n_code exceeds Goldilocks 2^32 NTT limit");
    }
    lay.k_msg = min_k_msg;
    lay.log2_k_msg = log2_exact_u64(lay.k_msg);
    lay.k_poly = lay.k_msg + lay.b_tail;
    lay.n_code = lay.k_msg * static_cast<uint64_t>(lay.rate_inv);
    lay.tree_depth = log2_exact_u64(lay.n_code);

    // Deterministic aligned flat-slice packing into M_rows x k_data:
    // Each table of size L_t = 2^l_t is aligned to min(L_t, k_data), guaranteeing:
    //   - Large tables (L_t >= k_data): span contiguous full rows [row_start .. row_start + L_t/k_data), col_start = 0.
    //   - Small tables (L_t < k_data): live entirely inside 1 row at aligned [col_start .. col_start + L_t).
    uint64_t cursor = 0;
    lay.tables.reserve(regs.size());
    for (size_t i = 0; i < regs.size(); ++i) {
        const auto& reg = regs[i];
        uint64_t prod = 1ULL;
        for (uint32_t d : reg.shape) {
            if (d == 0U || !is_pow2_u64(d)) {
                throw std::invalid_argument("Non-power-of-2 shape dim in table: " + reg.name);
            }
            if (prod > (std::numeric_limits<uint64_t>::max() / static_cast<uint64_t>(d))) {
                throw std::overflow_error("Table shape product overflow in: " + reg.name);
            }
            prod *= static_cast<uint64_t>(d);
        }
        if (prod != reg.num_elems) {
            throw std::invalid_argument("TableRegistration num_elems mismatch in: " + reg.name);
        }
        const uint64_t align = std::min<uint64_t>(prod, lay.k_data);
        if (cursor > std::numeric_limits<uint64_t>::max() - align) {
            throw std::overflow_error("JointMatrixLayout cursor alignment overflow");
        }
        cursor = (cursor + align - 1ULL) & ~(align - 1ULL);
        if (cursor > std::numeric_limits<uint64_t>::max() - prod) {
            throw std::overflow_error("JointMatrixLayout total element count overflow");
        }

        PackedTableEntry entry;
        entry.table_id = static_cast<uint32_t>(i);
        entry.name = reg.name;
        entry.shape = reg.shape;
        entry.num_elems = prod;
        entry.log2_elems = log2_exact_u64(prod);
        entry.row_start = cursor / lay.k_data;
        entry.col_start = cursor % lay.k_data;
        entry.num_rows = (prod <= lay.k_data) ? 1ULL : (prod / lay.k_data);
        lay.tables.push_back(std::move(entry));

        cursor += prod;
    }

    lay.m_rows = (cursor + lay.k_data - 1ULL) / lay.k_data;
    if (lay.m_rows == 0ULL) lay.m_rows = 1ULL;
    lay.m_rows_pow2 = next_pow2_u64(lay.m_rows);
    lay.log2_m_rows = log2_exact_u64(lay.m_rows_pow2);

    lay.validate(regime);
    return lay;
}

void JointMatrixLayout::validate(const RegimeParams& regime) const {
    constexpr uint64_t kMaxDomain = 1ULL << GOLDILOCKS_TWO_ADICITY;
    ARCHZKP_CHECK(m_rows >= 1ULL && m_rows <= (1ULL << 30));
    ARCHZKP_CHECK(m_rows_pow2 == next_pow2_u64(m_rows));
    ARCHZKP_CHECK(log2_m_rows == log2_exact_u64(m_rows_pow2));
    ARCHZKP_CHECK(k_data >= 1ULL && k_data <= kMaxDomain && is_pow2_u64(k_data) &&
                  log2_k_data == log2_exact_u64(k_data));
    const uint32_t expected_rate_inv = regime.rate_inv_for(is_online_rate);
    const uint32_t tree_q_pcs = regime.q_pcs_for(is_online_rate);
    const uint64_t blinding_slots = static_cast<uint64_t>(regime.per_opening_blinding_slots_for(is_online_rate));
    if (has_static_ood_anchor) {
        ARCHZKP_CHECK(regime.num_ood_samples > 0U);
        const uint64_t min_b_tail = blinding_slots + 3ULL * static_cast<uint64_t>(regime.num_ood_samples);
        ARCHZKP_CHECK(b_tail >= min_b_tail && b_tail <= kMaxDomain);
    } else {
        ARCHZKP_CHECK(b_tail >= blinding_slots && b_tail <= kMaxDomain);
    }
    ARCHZKP_CHECK(is_pow2_u64(expected_rate_inv) && expected_rate_inv >= 2U);
    ARCHZKP_CHECK(rate_inv == expected_rate_inv);
    ARCHZKP_CHECK(k_msg >= 1ULL && is_pow2_u64(k_msg) && k_msg >= k_data && k_msg >= b_tail &&
                  log2_k_msg == log2_exact_u64(k_msg));
    ARCHZKP_CHECK(k_msg <= std::numeric_limits<uint64_t>::max() - b_tail);
    ARCHZKP_CHECK(k_poly == k_msg + b_tail);
    ARCHZKP_CHECK(k_msg <= kMaxDomain / static_cast<uint64_t>(rate_inv));
    ARCHZKP_CHECK(n_code == k_msg * static_cast<uint64_t>(rate_inv) && n_code <= kMaxDomain &&
                  n_code > static_cast<uint64_t>(tree_q_pcs));
    ARCHZKP_CHECK(tree_depth <= GOLDILOCKS_TWO_ADICITY && tree_depth == log2_exact_u64(n_code));
    if (has_periodic_mask) {
        ARCHZKP_CHECK(k_zk >= 1ULL && is_pow2_u64(k_zk) && k_zk <= k_msg);
        ARCHZKP_CHECK(k_zk > blinding_slots);
        ARCHZKP_CHECK(k_zk <= kMaxDomain / static_cast<uint64_t>(rate_inv));
        ARCHZKP_CHECK(n_zk_code == k_zk * static_cast<uint64_t>(rate_inv) && n_zk_code <= kMaxDomain);
        ARCHZKP_CHECK((n_code % n_zk_code) == 0ULL);
    } else {
        ARCHZKP_CHECK(k_zk == 0ULL && n_zk_code == 0ULL);
    }
    if (regime.target_security_bits > 0U) {
        const double col_bits = min_discrete_proximity_col_bits(k_msg, b_tail, rate_inv, regime);
        ARCHZKP_CHECK(col_bits >= static_cast<double>(regime.needed_col_bits()) - 1e-9);
    }

    // Validate every PackedTableEntry: exact alignment, bounds inside [m_rows x k_data], and non-overlap!
    ARCHZKP_CHECK(!tables.empty());
    ARCHZKP_CHECK(m_rows <= std::numeric_limits<uint64_t>::max() / k_data);
    const uint64_t total_cells = m_rows * k_data;
    std::vector<std::pair<uint64_t, uint64_t>> intervals;
    intervals.reserve(tables.size());
    for (size_t i = 0; i < tables.size(); ++i) {
        const auto& t = tables[i];
        ARCHZKP_CHECK(t.table_id == static_cast<uint32_t>(i));
        ARCHZKP_CHECK(!t.name.empty());
        uint64_t prod = 1ULL;
        for (uint32_t d : t.shape) {
            ARCHZKP_CHECK(d >= 1U && is_pow2_u64(d));
            ARCHZKP_CHECK(prod <= std::numeric_limits<uint64_t>::max() / static_cast<uint64_t>(d));
            prod *= static_cast<uint64_t>(d);
        }
        ARCHZKP_CHECK(prod == t.num_elems && is_pow2_u64(t.num_elems) &&
                      t.log2_elems == log2_exact_u64(t.num_elems));
        if (t.num_elems <= k_data) {
            ARCHZKP_CHECK(t.num_rows == 1ULL);
            ARCHZKP_CHECK(t.row_start < m_rows);
            ARCHZKP_CHECK(t.col_start < k_data && (t.col_start % t.num_elems) == 0ULL);
            ARCHZKP_CHECK(t.col_start <= k_data - t.num_elems);
        } else {
            ARCHZKP_CHECK(t.col_start == 0ULL);
            ARCHZKP_CHECK((t.num_elems % k_data) == 0ULL && t.num_rows == t.num_elems / k_data);
            ARCHZKP_CHECK(t.row_start < m_rows && t.num_rows <= m_rows - t.row_start);
        }
        const uint64_t start_off = t.row_start * k_data + t.col_start;
        ARCHZKP_CHECK(t.num_elems <= total_cells - start_off);
        intervals.emplace_back(start_off, start_off + t.num_elems);
    }
    std::sort(intervals.begin(), intervals.end());
    for (size_t i = 1; i < intervals.size(); ++i) {
        ARCHZKP_CHECK(intervals[i - 1].second <= intervals[i].first);
    }
}

void JointMatrixLayout::absorb_into(Transcript& tr, std::string_view prefix) const {
    const std::string p(prefix);
    tr.absorb_u64(p + "/tree_id", tree_id);
    tr.absorb_u64(p + "/is_ext", is_ext ? 1ULL : 0ULL);
    tr.absorb_u64(p + "/has_pmask", has_periodic_mask ? 1ULL : 0ULL);
    tr.absorb_u64(p + "/has_static_ood", has_static_ood_anchor ? 1ULL : 0ULL);
    tr.absorb_u64(p + "/is_online_rate", is_online_rate ? 1ULL : 0ULL);
    tr.absorb_u64(p + "/m_rows", m_rows);
    tr.absorb_u64(p + "/k_data", k_data);
    tr.absorb_u64(p + "/b_tail", b_tail);
    tr.absorb_u64(p + "/k_msg", k_msg);
    tr.absorb_u64(p + "/k_poly", k_poly);
    tr.absorb_u64(p + "/rate_inv", rate_inv);
    tr.absorb_u64(p + "/n_code", n_code);
    tr.absorb_u64(p + "/k_zk", k_zk);
    tr.absorb_u64(p + "/num_tables", tables.size());
    for (const auto& t : tables) {
        const std::string tp = p + "/tbl" + std::to_string(t.table_id);
        tr.absorb_bytes(tp + "/name",
                        std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(t.name.data()), t.name.size()));
        tr.absorb_u64(tp + "/num_elems", t.num_elems);
        tr.absorb_u64(tp + "/row_start", t.row_start);
        tr.absorb_u64(tp + "/num_rows", t.num_rows);
        tr.absorb_u64(tp + "/col_start", t.col_start);
    }
}

void JointMatrixLayout::table_point_to_tensor_weights(uint32_t table_id,
                                                      std::span<const ExtField> point,
                                                      uint64_t& row_start_out,
                                                      std::vector<ExtField>& eq_row_out,
                                                      std::vector<ExtField>& full_col_point_out) const {
    if (table_id >= tables.size()) {
        throw std::out_of_range("JointMatrixLayout: table_id out of range");
    }
    const auto& entry = tables[table_id];
    if (point.size() != entry.log2_elems) {
        throw std::invalid_argument("JointMatrixLayout: MLE point length mismatch for table " + entry.name);
    }

    row_start_out = entry.row_start;
    full_col_point_out.assign(log2_k_msg, ExtField::zero());

    if (entry.num_elems >= k_data) {
        // Low log2_k_data bits index columns [0..k_data), high bits index rows [0..num_rows).
        for (uint32_t b = 0; b < log2_k_data; ++b) {
            full_col_point_out[b] = point[b];
        }
        eq_row_out = build_eq_table(point.subspan(log2_k_data));
    } else {
        // Entire table fits inside 1 row at aligned col_start (multiple of entry.num_elems).
        eq_row_out = {ExtField::one()};
        for (uint32_t b = 0; b < entry.log2_elems; ++b) {
            full_col_point_out[b] = point[b];
        }
        for (uint32_t b = entry.log2_elems; b < log2_k_data; ++b) {
            const bool bit_set = ((entry.col_start >> b) & 1ULL) != 0ULL;
            full_col_point_out[b] = bit_set ? ExtField::one() : ExtField::zero();
        }
    }
    // Bits [log2_k_data .. log2_k_msg) stay 0 => eq(0, bit) == 1 iff col < k_data (strictly 0 on blinding tail!).
}

// ============================================================================
// SIMD Batch Equal-Length BLAKE3-256 Leaf Hasher (AVX-512F 16-way / AVX2 8-way)
// Accelerates VerifierPcsSession Merkle leaf verification bit-exact with scalar BLAKE3.
// ============================================================================

namespace {

constexpr uint32_t kPcsB3Iv[8] = {
    0x6A09E667U, 0xBB67AE85U, 0x3C6EF372U, 0xA54FF53AU,
    0x510E527FU, 0x9B05688CU, 0x1F83D9ABU, 0x5BE0CD19U,
};

constexpr uint8_t kPcsB3MsgSchedule[7][16] = {
    {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15},
    {2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8},
    {3, 4, 10, 12, 13, 2, 7, 14, 6, 5, 9, 0, 11, 15, 8, 1},
    {10, 7, 12, 9, 14, 3, 13, 15, 4, 0, 11, 2, 5, 8, 1, 6},
    {12, 13, 9, 11, 15, 10, 14, 8, 7, 2, 5, 3, 0, 1, 6, 4},
    {9, 14, 11, 5, 8, 12, 15, 1, 13, 3, 0, 10, 2, 6, 4, 7},
    {11, 15, 5, 0, 1, 9, 8, 6, 14, 10, 2, 12, 3, 4, 7, 13},
};

constexpr uint32_t kPcsB3FlagChunkStart = 1U << 0;
constexpr uint32_t kPcsB3FlagChunkEnd   = 1U << 1;
constexpr uint32_t kPcsB3FlagParent     = 1U << 2;
constexpr uint32_t kPcsB3FlagRoot       = 1U << 3;

inline int detect_cpu_simd_level_pcs() noexcept {
#if defined(__AVX512F__)
    return 2;
#elif (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
    static const int level = []() noexcept -> int {
        __builtin_cpu_init();
        if (__builtin_cpu_supports("avx512f")) return 2;
        if (__builtin_cpu_supports("avx2")) return 1;
        return 0;
    }();
    return level;
#elif defined(__AVX2__)
    return 1;
#else
    return 0;
#endif
}

inline void assemble_boundary_block(uint8_t dst[64],
                                    const uint8_t* hdr,
                                    size_t hdr_len,
                                    const uint8_t* body,
                                    size_t off,
                                    size_t blk_len) noexcept {
    if (blk_len < 64) {
        std::memset(dst + blk_len, 0, 64 - blk_len);
    }
    size_t written = 0;
    if (off < hdr_len) {
        const size_t from_hdr = std::min(blk_len, hdr_len - off);
        std::memcpy(dst, hdr + off, from_hdr);
        written = from_hdr;
    }
    if (written < blk_len) {
        const size_t body_off = (off + written) - hdr_len;
        std::memcpy(dst + written, body + body_off, blk_len - written);
    }
}

#if defined(__AVX2__) || ((defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__)))
#define ARCHZKP_PCS_HAS_AVX2_IMPL 1
#if defined(__AVX2__)
#define ARCHZKP_PCS_TARGET_AVX2
#else
#define ARCHZKP_PCS_TARGET_AVX2 __attribute__((target("avx2")))
#endif

ARCHZKP_PCS_TARGET_AVX2 inline void pcs_b3_g_avx2(__m256i& a, __m256i& b, __m256i& c, __m256i& d,
                                                  __m256i mx, __m256i my,
                                                  __m256i shuf16, __m256i shuf8) noexcept {
    a = _mm256_add_epi32(_mm256_add_epi32(a, b), mx);
    d = _mm256_shuffle_epi8(_mm256_xor_si256(d, a), shuf16);
    c = _mm256_add_epi32(c, d);
    __m256i t = _mm256_xor_si256(b, c);
    b = _mm256_or_si256(_mm256_srli_epi32(t, 12), _mm256_slli_epi32(t, 20));
    a = _mm256_add_epi32(_mm256_add_epi32(a, b), my);
    d = _mm256_shuffle_epi8(_mm256_xor_si256(d, a), shuf8);
    c = _mm256_add_epi32(c, d);
    t = _mm256_xor_si256(b, c);
    b = _mm256_or_si256(_mm256_srli_epi32(t, 7), _mm256_slli_epi32(t, 25));
}

ARCHZKP_PCS_TARGET_AVX2 inline void pcs_b3_compress_avx2_8x(__m256i cv[8],
                                                            const __m256i m[16],
                                                            uint64_t counter,
                                                            uint32_t block_len,
                                                            uint32_t flags) noexcept {
    const __m256i shuf16 = _mm256_setr_epi8(
        2, 3, 0, 1, 6, 7, 4, 5, 10, 11, 8, 9, 14, 15, 12, 13,
        2, 3, 0, 1, 6, 7, 4, 5, 10, 11, 8, 9, 14, 15, 12, 13);
    const __m256i shuf8 = _mm256_setr_epi8(
        1, 2, 3, 0, 5, 6, 7, 4, 9, 10, 11, 8, 13, 14, 15, 12,
        1, 2, 3, 0, 5, 6, 7, 4, 9, 10, 11, 8, 13, 14, 15, 12);

    __m256i s[16] = {
        cv[0], cv[1], cv[2], cv[3],
        cv[4], cv[5], cv[6], cv[7],
        _mm256_set1_epi32(static_cast<int>(kPcsB3Iv[0])),
        _mm256_set1_epi32(static_cast<int>(kPcsB3Iv[1])),
        _mm256_set1_epi32(static_cast<int>(kPcsB3Iv[2])),
        _mm256_set1_epi32(static_cast<int>(kPcsB3Iv[3])),
        _mm256_set1_epi32(static_cast<int>(static_cast<uint32_t>(counter))),
        _mm256_set1_epi32(static_cast<int>(static_cast<uint32_t>(counter >> 32))),
        _mm256_set1_epi32(static_cast<int>(block_len)),
        _mm256_set1_epi32(static_cast<int>(flags)),
    };

    for (int r = 0; r < 7; ++r) {
        const uint8_t* p = kPcsB3MsgSchedule[r];
        pcs_b3_g_avx2(s[0], s[4], s[8], s[12], m[p[0]], m[p[1]], shuf16, shuf8);
        pcs_b3_g_avx2(s[1], s[5], s[9], s[13], m[p[2]], m[p[3]], shuf16, shuf8);
        pcs_b3_g_avx2(s[2], s[6], s[10], s[14], m[p[4]], m[p[5]], shuf16, shuf8);
        pcs_b3_g_avx2(s[3], s[7], s[11], s[15], m[p[6]], m[p[7]], shuf16, shuf8);
        pcs_b3_g_avx2(s[0], s[5], s[10], s[15], m[p[8]], m[p[9]], shuf16, shuf8);
        pcs_b3_g_avx2(s[1], s[6], s[11], s[12], m[p[10]], m[p[11]], shuf16, shuf8);
        pcs_b3_g_avx2(s[2], s[7], s[8], s[13], m[p[12]], m[p[13]], shuf16, shuf8);
        pcs_b3_g_avx2(s[3], s[4], s[9], s[14], m[p[14]], m[p[15]], shuf16, shuf8);
    }

    for (int i = 0; i < 8; ++i) {
        cv[i] = _mm256_xor_si256(s[i], s[i + 8]);
    }
}

ARCHZKP_PCS_TARGET_AVX2 inline void pcs_avx2_transpose_8x8(const __m256i in[8], __m256i out[8]) noexcept {
    const __m256i t0 = _mm256_unpacklo_epi32(in[0], in[1]);
    const __m256i t1 = _mm256_unpackhi_epi32(in[0], in[1]);
    const __m256i t2 = _mm256_unpacklo_epi32(in[2], in[3]);
    const __m256i t3 = _mm256_unpackhi_epi32(in[2], in[3]);
    const __m256i t4 = _mm256_unpacklo_epi32(in[4], in[5]);
    const __m256i t5 = _mm256_unpackhi_epi32(in[4], in[5]);
    const __m256i t6 = _mm256_unpacklo_epi32(in[6], in[7]);
    const __m256i t7 = _mm256_unpackhi_epi32(in[6], in[7]);

    const __m256i u0 = _mm256_unpacklo_epi64(t0, t2);
    const __m256i u1 = _mm256_unpackhi_epi64(t0, t2);
    const __m256i u2 = _mm256_unpacklo_epi64(t1, t3);
    const __m256i u3 = _mm256_unpackhi_epi64(t1, t3);
    const __m256i u4 = _mm256_unpacklo_epi64(t4, t6);
    const __m256i u5 = _mm256_unpackhi_epi64(t4, t6);
    const __m256i u6 = _mm256_unpacklo_epi64(t5, t7);
    const __m256i u7 = _mm256_unpackhi_epi64(t5, t7);

    out[0] = _mm256_permute2x128_si256(u0, u4, 0x20);
    out[1] = _mm256_permute2x128_si256(u1, u5, 0x20);
    out[2] = _mm256_permute2x128_si256(u2, u6, 0x20);
    out[3] = _mm256_permute2x128_si256(u3, u7, 0x20);
    out[4] = _mm256_permute2x128_si256(u0, u4, 0x31);
    out[5] = _mm256_permute2x128_si256(u1, u5, 0x31);
    out[6] = _mm256_permute2x128_si256(u2, u6, 0x31);
    out[7] = _mm256_permute2x128_si256(u3, u7, 0x31);
}

ARCHZKP_PCS_TARGET_AVX2 void pcs_b3_hash_equal_len_avx2_8x(const uint8_t* const hdr_ptrs[8],
                                                           size_t hdr_len,
                                                           const uint8_t* const body_ptrs[8],
                                                           size_t body_len,
                                                           size_t n_valid,
                                                           Digest256* out) noexcept {
    const size_t total_len = hdr_len + body_len;
    __m256i iv_v[8];
    __m256i cv[8];
    for (int w = 0; w < 8; ++w) {
        iv_v[w] = _mm256_set1_epi32(static_cast<int>(kPcsB3Iv[w]));
        cv[w] = iv_v[w];
    }

    __m256i cv_stack[54][8];
    uint32_t cv_stack_len = 0U;
    uint64_t chunk_counter = 0ULL;
    uint32_t block_in_chunk = 0U;

    for (size_t off = 0; off < total_len; off += 64) {
        const size_t rem = total_len - off;
        const bool is_end = (rem <= 64);
        const uint32_t blk_len = static_cast<uint32_t>(is_end ? rem : 64);

        __m256i lo_in[8], hi_in[8];
        if (off >= hdr_len && blk_len == 64U) {
            const size_t boff = off - hdr_len;
            for (int lane = 0; lane < 8; ++lane) {
                const uint8_t* p = body_ptrs[lane] + boff;
                lo_in[lane] = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
                hi_in[lane] = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 32));
            }
        } else if (off + 64 <= hdr_len) {
            for (int lane = 0; lane < 8; ++lane) {
                const uint8_t* p = hdr_ptrs[lane] + off;
                lo_in[lane] = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
                hi_in[lane] = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 32));
            }
        } else {
            alignas(32) uint8_t blk[8][64];
            for (int lane = 0; lane < 8; ++lane) {
                assemble_boundary_block(blk[lane], hdr_ptrs[lane], hdr_len, body_ptrs[lane], off, blk_len);
                lo_in[lane] = _mm256_load_si256(reinterpret_cast<const __m256i*>(blk[lane]));
                hi_in[lane] = _mm256_load_si256(reinterpret_cast<const __m256i*>(blk[lane] + 32));
            }
        }

        __m256i m[16];
        pcs_avx2_transpose_8x8(lo_in, m);
        pcs_avx2_transpose_8x8(hi_in, m + 8);

        const bool is_chunk_end = is_end || (block_in_chunk == 15U);
        uint32_t flg = (block_in_chunk == 0U) ? kPcsB3FlagChunkStart : 0U;
        if (is_chunk_end) flg |= kPcsB3FlagChunkEnd;
        if (is_end && cv_stack_len == 0U) flg |= kPcsB3FlagRoot;

        pcs_b3_compress_avx2_8x(cv, m, chunk_counter, blk_len, flg);

        if (!is_end) {
            if (block_in_chunk == 15U) {
                ++chunk_counter;
                uint64_t total_chunks = chunk_counter;
                while ((total_chunks & 1ULL) == 0ULL) {
                    --cv_stack_len;
                    __m256i pm[16];
                    for (int w = 0; w < 8; ++w) {
                        pm[w] = cv_stack[cv_stack_len][w];
                        pm[w + 8] = cv[w];
                        cv[w] = iv_v[w];
                    }
                    pcs_b3_compress_avx2_8x(cv, pm, 0ULL, 64U, kPcsB3FlagParent);
                    total_chunks >>= 1ULL;
                }
                for (int w = 0; w < 8; ++w) {
                    cv_stack[cv_stack_len][w] = cv[w];
                    cv[w] = iv_v[w];
                }
                ++cv_stack_len;
                block_in_chunk = 0U;
            } else {
                ++block_in_chunk;
            }
        }
    }

    while (cv_stack_len > 0U) {
        --cv_stack_len;
        __m256i pm[16];
        for (int w = 0; w < 8; ++w) {
            pm[w] = cv_stack[cv_stack_len][w];
            pm[w + 8] = cv[w];
            cv[w] = iv_v[w];
        }
        const uint32_t pflg = kPcsB3FlagParent | ((cv_stack_len == 0U) ? kPcsB3FlagRoot : 0U);
        pcs_b3_compress_avx2_8x(cv, pm, 0ULL, 64U, pflg);
    }

    __m256i out_v[8];
    pcs_avx2_transpose_8x8(cv, out_v);
    for (size_t lane = 0; lane < n_valid; ++lane) {
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out[lane].data()), out_v[lane]);
    }
}
#endif  // ARCHZKP_PCS_HAS_AVX2_IMPL

#if defined(__AVX512F__) || ((defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__)))
#define ARCHZKP_PCS_HAS_AVX512_IMPL 1
#if defined(__AVX512F__)
#define ARCHZKP_PCS_TARGET_AVX512F
#else
#define ARCHZKP_PCS_TARGET_AVX512F __attribute__((target("avx512f")))
#endif

ARCHZKP_PCS_TARGET_AVX512F inline void pcs_b3_g_avx512(__m512i& a, __m512i& b, __m512i& c, __m512i& d,
                                                       __m512i mx, __m512i my) noexcept {
    a = _mm512_add_epi32(_mm512_add_epi32(a, b), mx);
    d = _mm512_ror_epi32(_mm512_xor_si512(d, a), 16);
    c = _mm512_add_epi32(c, d);
    b = _mm512_ror_epi32(_mm512_xor_si512(b, c), 12);
    a = _mm512_add_epi32(_mm512_add_epi32(a, b), my);
    d = _mm512_ror_epi32(_mm512_xor_si512(d, a), 8);
    c = _mm512_add_epi32(c, d);
    b = _mm512_ror_epi32(_mm512_xor_si512(b, c), 7);
}

ARCHZKP_PCS_TARGET_AVX512F inline void pcs_b3_compress_avx512_16x(__m512i cv[8],
                                                                  const __m512i m[16],
                                                                  uint64_t counter,
                                                                  uint32_t block_len,
                                                                  uint32_t flags) noexcept {
    __m512i s[16] = {
        cv[0], cv[1], cv[2], cv[3],
        cv[4], cv[5], cv[6], cv[7],
        _mm512_set1_epi32(static_cast<int>(kPcsB3Iv[0])),
        _mm512_set1_epi32(static_cast<int>(kPcsB3Iv[1])),
        _mm512_set1_epi32(static_cast<int>(kPcsB3Iv[2])),
        _mm512_set1_epi32(static_cast<int>(kPcsB3Iv[3])),
        _mm512_set1_epi32(static_cast<int>(static_cast<uint32_t>(counter))),
        _mm512_set1_epi32(static_cast<int>(static_cast<uint32_t>(counter >> 32))),
        _mm512_set1_epi32(static_cast<int>(block_len)),
        _mm512_set1_epi32(static_cast<int>(flags)),
    };

    for (int r = 0; r < 7; ++r) {
        const uint8_t* p = kPcsB3MsgSchedule[r];
        pcs_b3_g_avx512(s[0], s[4], s[8], s[12], m[p[0]], m[p[1]]);
        pcs_b3_g_avx512(s[1], s[5], s[9], s[13], m[p[2]], m[p[3]]);
        pcs_b3_g_avx512(s[2], s[6], s[10], s[14], m[p[4]], m[p[5]]);
        pcs_b3_g_avx512(s[3], s[7], s[11], s[15], m[p[6]], m[p[7]]);
        pcs_b3_g_avx512(s[0], s[5], s[10], s[15], m[p[8]], m[p[9]]);
        pcs_b3_g_avx512(s[1], s[6], s[11], s[12], m[p[10]], m[p[11]]);
        pcs_b3_g_avx512(s[2], s[7], s[8], s[13], m[p[12]], m[p[13]]);
        pcs_b3_g_avx512(s[3], s[4], s[9], s[14], m[p[14]], m[p[15]]);
    }

    for (int i = 0; i < 8; ++i) {
        cv[i] = _mm512_xor_si512(s[i], s[i + 8]);
    }
}

ARCHZKP_PCS_TARGET_AVX512F inline void pcs_avx512_transpose_16x8_fwd(const __m512i v[8], __m512i out[8]) noexcept {
    const __m512i t0 = _mm512_unpacklo_epi32(v[0], v[1]);
    const __m512i t1 = _mm512_unpackhi_epi32(v[0], v[1]);
    const __m512i t2 = _mm512_unpacklo_epi32(v[2], v[3]);
    const __m512i t3 = _mm512_unpackhi_epi32(v[2], v[3]);
    const __m512i t4 = _mm512_unpacklo_epi32(v[4], v[5]);
    const __m512i t5 = _mm512_unpackhi_epi32(v[4], v[5]);
    const __m512i t6 = _mm512_unpacklo_epi32(v[6], v[7]);
    const __m512i t7 = _mm512_unpackhi_epi32(v[6], v[7]);

    const __m512i u0 = _mm512_unpacklo_epi64(t0, t2);
    const __m512i u1 = _mm512_unpackhi_epi64(t0, t2);
    const __m512i u2 = _mm512_unpacklo_epi64(t1, t3);
    const __m512i u3 = _mm512_unpackhi_epi64(t1, t3);
    const __m512i u4 = _mm512_unpacklo_epi64(t4, t6);
    const __m512i u5 = _mm512_unpackhi_epi64(t4, t6);
    const __m512i u6 = _mm512_unpacklo_epi64(t5, t7);
    const __m512i u7 = _mm512_unpackhi_epi64(t5, t7);

    out[0] = _mm512_shuffle_i32x4(u0, u4, 0x88);
    out[1] = _mm512_shuffle_i32x4(u1, u5, 0x88);
    out[2] = _mm512_shuffle_i32x4(u2, u6, 0x88);
    out[3] = _mm512_shuffle_i32x4(u3, u7, 0x88);
    out[4] = _mm512_shuffle_i32x4(u0, u4, 0xDD);
    out[5] = _mm512_shuffle_i32x4(u1, u5, 0xDD);
    out[6] = _mm512_shuffle_i32x4(u2, u6, 0xDD);
    out[7] = _mm512_shuffle_i32x4(u3, u7, 0xDD);
}

ARCHZKP_PCS_TARGET_AVX512F inline void pcs_avx512_transpose_16x8_inv(const __m512i cv[8], __m512i out[8]) noexcept {
    const __m512i t0 = _mm512_unpacklo_epi32(cv[0], cv[1]);
    const __m512i t1 = _mm512_unpackhi_epi32(cv[0], cv[1]);
    const __m512i t2 = _mm512_unpacklo_epi32(cv[2], cv[3]);
    const __m512i t3 = _mm512_unpackhi_epi32(cv[2], cv[3]);
    const __m512i t4 = _mm512_unpacklo_epi32(cv[4], cv[5]);
    const __m512i t5 = _mm512_unpackhi_epi32(cv[4], cv[5]);
    const __m512i t6 = _mm512_unpacklo_epi32(cv[6], cv[7]);
    const __m512i t7 = _mm512_unpackhi_epi32(cv[6], cv[7]);

    const __m512i u0 = _mm512_unpacklo_epi64(t0, t2);
    const __m512i u1 = _mm512_unpackhi_epi64(t0, t2);
    const __m512i u2 = _mm512_unpacklo_epi64(t1, t3);
    const __m512i u3 = _mm512_unpackhi_epi64(t1, t3);
    const __m512i u4 = _mm512_unpacklo_epi64(t4, t6);
    const __m512i u5 = _mm512_unpackhi_epi64(t4, t6);
    const __m512i u6 = _mm512_unpacklo_epi64(t5, t7);
    const __m512i u7 = _mm512_unpackhi_epi64(t5, t7);

    const __m512i idx_lo = _mm512_setr_epi64(0, 1, 8, 9, 2, 3, 10, 11);
    const __m512i idx_hi = _mm512_setr_epi64(4, 5, 12, 13, 6, 7, 14, 15);
    out[0] = _mm512_permutex2var_epi64(u0, idx_lo, u4);
    out[1] = _mm512_permutex2var_epi64(u1, idx_lo, u5);
    out[2] = _mm512_permutex2var_epi64(u2, idx_lo, u6);
    out[3] = _mm512_permutex2var_epi64(u3, idx_lo, u7);
    out[4] = _mm512_permutex2var_epi64(u0, idx_hi, u4);
    out[5] = _mm512_permutex2var_epi64(u1, idx_hi, u5);
    out[6] = _mm512_permutex2var_epi64(u2, idx_hi, u6);
    out[7] = _mm512_permutex2var_epi64(u3, idx_hi, u7);
}

ARCHZKP_PCS_TARGET_AVX512F inline __m512i pcs_load_pair_256(const uint8_t* p0, const uint8_t* p1) noexcept {
    const __m256i lo = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0));
    const __m256i hi = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p1));
    return _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1);
}

ARCHZKP_PCS_TARGET_AVX512F void pcs_b3_hash_equal_len_avx512_16x(const uint8_t* const hdr_ptrs[16],
                                                                 size_t hdr_len,
                                                                 const uint8_t* const body_ptrs[16],
                                                                 size_t body_len,
                                                                 size_t n_valid,
                                                                 Digest256* out) noexcept {
    const size_t total_len = hdr_len + body_len;
    __m512i iv_v[8];
    __m512i cv[8];
    for (int w = 0; w < 8; ++w) {
        iv_v[w] = _mm512_set1_epi32(static_cast<int>(kPcsB3Iv[w]));
        cv[w] = iv_v[w];
    }

    __m512i cv_stack[54][8];
    uint32_t cv_stack_len = 0U;
    uint64_t chunk_counter = 0ULL;
    uint32_t block_in_chunk = 0U;

    for (size_t off = 0; off < total_len; off += 64) {
        const size_t rem = total_len - off;
        const bool is_end = (rem <= 64);
        const uint32_t blk_len = static_cast<uint32_t>(is_end ? rem : 64);

        __m512i lo_in[8], hi_in[8];
        if (off >= hdr_len && blk_len == 64U) {
            const size_t boff = off - hdr_len;
            for (int k = 0; k < 8; ++k) {
                const uint8_t* p0 = body_ptrs[2 * k] + boff;
                const uint8_t* p1 = body_ptrs[2 * k + 1] + boff;
                lo_in[k] = pcs_load_pair_256(p0, p1);
                hi_in[k] = pcs_load_pair_256(p0 + 32, p1 + 32);
            }
        } else if (off + 64 <= hdr_len) {
            for (int k = 0; k < 8; ++k) {
                const uint8_t* p0 = hdr_ptrs[2 * k] + off;
                const uint8_t* p1 = hdr_ptrs[2 * k + 1] + off;
                lo_in[k] = pcs_load_pair_256(p0, p1);
                hi_in[k] = pcs_load_pair_256(p0 + 32, p1 + 32);
            }
        } else {
            alignas(64) uint8_t blk[16][64];
            for (int lane = 0; lane < 16; ++lane) {
                assemble_boundary_block(blk[lane], hdr_ptrs[lane], hdr_len, body_ptrs[lane], off, blk_len);
            }
            for (int k = 0; k < 8; ++k) {
                lo_in[k] = pcs_load_pair_256(blk[2 * k], blk[2 * k + 1]);
                hi_in[k] = pcs_load_pair_256(blk[2 * k] + 32, blk[2 * k + 1] + 32);
            }
        }

        __m512i m[16];
        pcs_avx512_transpose_16x8_fwd(lo_in, m);
        pcs_avx512_transpose_16x8_fwd(hi_in, m + 8);

        const bool is_chunk_end = is_end || (block_in_chunk == 15U);
        uint32_t flg = (block_in_chunk == 0U) ? kPcsB3FlagChunkStart : 0U;
        if (is_chunk_end) flg |= kPcsB3FlagChunkEnd;
        if (is_end && cv_stack_len == 0U) flg |= kPcsB3FlagRoot;

        pcs_b3_compress_avx512_16x(cv, m, chunk_counter, blk_len, flg);

        if (!is_end) {
            if (block_in_chunk == 15U) {
                ++chunk_counter;
                uint64_t total_chunks = chunk_counter;
                while ((total_chunks & 1ULL) == 0ULL) {
                    --cv_stack_len;
                    __m512i pm[16];
                    for (int w = 0; w < 8; ++w) {
                        pm[w] = cv_stack[cv_stack_len][w];
                        pm[w + 8] = cv[w];
                        cv[w] = iv_v[w];
                    }
                    pcs_b3_compress_avx512_16x(cv, pm, 0ULL, 64U, kPcsB3FlagParent);
                    total_chunks >>= 1ULL;
                }
                for (int w = 0; w < 8; ++w) {
                    cv_stack[cv_stack_len][w] = cv[w];
                    cv[w] = iv_v[w];
                }
                ++cv_stack_len;
                block_in_chunk = 0U;
            } else {
                ++block_in_chunk;
            }
        }
    }

    while (cv_stack_len > 0U) {
        --cv_stack_len;
        __m512i pm[16];
        for (int w = 0; w < 8; ++w) {
            pm[w] = cv_stack[cv_stack_len][w];
            pm[w + 8] = cv[w];
            cv[w] = iv_v[w];
        }
        const uint32_t pflg = kPcsB3FlagParent | ((cv_stack_len == 0U) ? kPcsB3FlagRoot : 0U);
        pcs_b3_compress_avx512_16x(cv, pm, 0ULL, 64U, pflg);
    }

    __m512i out_v[8];
    pcs_avx512_transpose_16x8_inv(cv, out_v);
    for (size_t k = 0; k < 8; ++k) {
        const size_t i0 = 2 * k;
        const size_t i1 = i0 + 1;
        if (i0 < n_valid) {
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(out[i0].data()), _mm512_castsi512_si256(out_v[k]));
        }
        if (i1 < n_valid) {
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(out[i1].data()), _mm512_extracti64x4_epi64(out_v[k], 1));
        }
    }
}
#endif  // ARCHZKP_PCS_HAS_AVX512_IMPL

inline void fill_master_leaf_hdr_le(uint8_t hdr[88],
                                    const JointMatrixLayout& lay,
                                    uint32_t flags,
                                    uint64_t col_idx,
                                    const Salt128& salt,
                                    const ExtField* pmask) noexcept {
    hdr[0] = 0x00;
    static constexpr uint8_t kTag[7] = {'A', 'Z', 'K', 'P', 'L', 'F', '2'};
    std::memcpy(hdr + 1, kTag, 7);
    std::memcpy(hdr + 8, &lay.tree_id, 4);
    std::memcpy(hdr + 12, &flags, 4);
    std::memcpy(hdr + 16, &lay.m_rows, 8);
    std::memcpy(hdr + 24, &lay.k_msg, 8);
    std::memcpy(hdr + 32, &lay.n_code, 8);
    std::memcpy(hdr + 40, &col_idx, 8);
    std::memcpy(hdr + 48, salt.data(), 16);
    if (pmask != nullptr) {
        std::memcpy(hdr + 64, pmask, 24);
    }
}

inline void fill_aux_leaf_hdr_le(uint8_t hdr[48],
                                 uint32_t tree_tag,
                                 uint32_t num_rows,
                                 uint64_t n_code,
                                 uint64_t col_idx,
                                 const Salt128& salt) noexcept {
    hdr[0] = 0x00;
    static constexpr uint8_t kTag[7] = {'A', 'Z', 'K', 'P', 'A', 'X', '2'};
    std::memcpy(hdr + 1, kTag, 7);
    std::memcpy(hdr + 8, &tree_tag, 4);
    std::memcpy(hdr + 12, &num_rows, 4);
    std::memcpy(hdr + 16, &n_code, 8);
    std::memcpy(hdr + 24, &col_idx, 8);
    std::memcpy(hdr + 32, salt.data(), 16);
}

void hash_master_leaves_batch_raw_le(const JointMatrixLayout& lay,
                                     std::span<const uint64_t> col_indices,
                                     std::span<const Salt128> salts,
                                     std::span<const ExtField> pmask_cells,
                                     const uint8_t* body_base,
                                     size_t body_bytes_per_leaf,
                                     std::span<Digest256> out_leaves) {
    const size_t q = col_indices.size();
    const uint32_t flags = (lay.is_ext ? 1U : 0U) | (lay.has_periodic_mask ? 2U : 0U);
    const size_t hdr_len = lay.has_periodic_mask ? 88ULL : 64ULL;
    const size_t total_len = hdr_len + body_bytes_per_leaf;
    const int simd = detect_cpu_simd_level_pcs();
    (void)total_len;

#if defined(ARCHZKP_PCS_HAS_AVX512_IMPL)
    if (simd >= 2) {
        const size_t n_grp = (q + 15ULL) / 16ULL;
#if defined(_OPENMP)
        const int n_thr = static_cast<int>(std::min<size_t>(
            {static_cast<size_t>(std::max(1, omp_get_max_threads())), n_grp, 8ULL}));
#pragma omp parallel for schedule(static) num_threads(n_thr) if (n_grp >= 2 && total_len >= 512)
#endif
        for (int64_t gi = 0; gi < static_cast<int64_t>(n_grp); ++gi) {
            const size_t base = static_cast<size_t>(gi) * 16ULL;
            const size_t n_valid = std::min<size_t>(16ULL, q - base);
            alignas(64) uint8_t hdrs[16][96];
            const uint8_t* hdr_ptrs[16];
            const uint8_t* body_ptrs[16];
            for (size_t lane = 0; lane < 16ULL; ++lane) {
                const size_t idx = base + ((lane < n_valid) ? lane : 0ULL);
                const ExtField* pm = lay.has_periodic_mask ? &pmask_cells[idx] : nullptr;
                fill_master_leaf_hdr_le(hdrs[lane], lay, flags, col_indices[idx], salts[idx], pm);
                hdr_ptrs[lane] = hdrs[lane];
                body_ptrs[lane] = body_base + idx * body_bytes_per_leaf;
            }
            pcs_b3_hash_equal_len_avx512_16x(
                hdr_ptrs, hdr_len, body_ptrs, body_bytes_per_leaf, n_valid, out_leaves.data() + base);
        }
        return;
    }
#endif
#if defined(ARCHZKP_PCS_HAS_AVX2_IMPL)
    if (simd >= 1) {
        const size_t n_grp = (q + 7ULL) / 8ULL;
#if defined(_OPENMP)
        const int n_thr = static_cast<int>(std::min<size_t>(
            {static_cast<size_t>(std::max(1, omp_get_max_threads())), n_grp, 8ULL}));
#pragma omp parallel for schedule(static) num_threads(n_thr) if (n_grp >= 2 && total_len >= 512)
#endif
        for (int64_t gi = 0; gi < static_cast<int64_t>(n_grp); ++gi) {
            const size_t base = static_cast<size_t>(gi) * 8ULL;
            const size_t n_valid = std::min<size_t>(8ULL, q - base);
            alignas(32) uint8_t hdrs[8][96];
            const uint8_t* hdr_ptrs[8];
            const uint8_t* body_ptrs[8];
            for (size_t lane = 0; lane < 8ULL; ++lane) {
                const size_t idx = base + ((lane < n_valid) ? lane : 0ULL);
                const ExtField* pm = lay.has_periodic_mask ? &pmask_cells[idx] : nullptr;
                fill_master_leaf_hdr_le(hdrs[lane], lay, flags, col_indices[idx], salts[idx], pm);
                hdr_ptrs[lane] = hdrs[lane];
                body_ptrs[lane] = body_base + idx * body_bytes_per_leaf;
            }
            pcs_b3_hash_equal_len_avx2_8x(
                hdr_ptrs, hdr_len, body_ptrs, body_bytes_per_leaf, n_valid, out_leaves.data() + base);
        }
        return;
    }
#endif
    (void)simd;
    (void)flags;
    (void)hdr_len;
    (void)body_base;
    (void)body_bytes_per_leaf;
    (void)out_leaves;
    (void)salts;
    (void)pmask_cells;
}

void hash_master_leaves_batch_fp(const JointMatrixLayout& lay,
                                 std::span<const uint64_t> col_indices,
                                 std::span<const Salt128> salts,
                                 std::span<const ExtField> pmask_cells,
                                 std::span<const Fp> opened_fp,
                                 std::span<Digest256> out_leaves) {
    const size_t q = col_indices.size();
    const size_t m_rows = static_cast<size_t>(lay.m_rows);
    if (q == 0) return;
    if constexpr (std::endian::native == std::endian::little) {
        if (detect_cpu_simd_level_pcs() >= 1 && q >= 4) {
            hash_master_leaves_batch_raw_le(
                lay, col_indices, salts, pmask_cells,
                reinterpret_cast<const uint8_t*>(opened_fp.data()),
                m_rows * sizeof(Fp), out_leaves);
            return;
        }
    }
#if defined(_OPENMP)
    const int n_leaf_thr = std::min(std::max(1, omp_get_max_threads()), 8);
#pragma omp parallel for schedule(static) num_threads(n_leaf_thr) if (q >= 16 && m_rows >= 4)
#endif
    for (int64_t ki = 0; ki < static_cast<int64_t>(q); ++ki) {
        const size_t k = static_cast<size_t>(ki);
        const ExtField* pmask = lay.has_periodic_mask ? &pmask_cells[k] : nullptr;
        out_leaves[k] = hash_master_leaf_fp(
            lay, col_indices[k], salts[k], pmask,
            std::span<const Fp>(opened_fp.data() + k * m_rows, m_rows));
    }
}

void hash_master_leaves_batch_ext(const JointMatrixLayout& lay,
                                  std::span<const uint64_t> col_indices,
                                  std::span<const Salt128> salts,
                                  std::span<const ExtField> pmask_cells,
                                  std::span<const ExtField> opened_ext,
                                  std::span<Digest256> out_leaves) {
    const size_t q = col_indices.size();
    const size_t m_rows = static_cast<size_t>(lay.m_rows);
    if (q == 0) return;
    if constexpr (std::endian::native == std::endian::little) {
        if (detect_cpu_simd_level_pcs() >= 1 && q >= 4) {
            hash_master_leaves_batch_raw_le(
                lay, col_indices, salts, pmask_cells,
                reinterpret_cast<const uint8_t*>(opened_ext.data()),
                m_rows * sizeof(ExtField), out_leaves);
            return;
        }
    }
#if defined(_OPENMP)
    const int n_leaf_thr = std::min(std::max(1, omp_get_max_threads()), 8);
#pragma omp parallel for schedule(static) num_threads(n_leaf_thr) if (q >= 16 && m_rows >= 4)
#endif
    for (int64_t ki = 0; ki < static_cast<int64_t>(q); ++ki) {
        const size_t k = static_cast<size_t>(ki);
        const ExtField* pmask = lay.has_periodic_mask ? &pmask_cells[k] : nullptr;
        out_leaves[k] = hash_master_leaf_ext(
            lay, col_indices[k], salts[k], pmask,
            std::span<const ExtField>(opened_ext.data() + k * m_rows, m_rows));
    }
}

void hash_aux_tree_leaves_batch_ext(uint32_t tree_tag,
                                    uint32_t num_rows,
                                    uint64_t n_code,
                                    std::span<const uint64_t> col_indices,
                                    std::span<const Salt128> salts,
                                    std::span<const ExtField> opened_cols,
                                    std::span<Digest256> out_leaves) {
    const size_t q = col_indices.size();
    if (q == 0) return;
    if constexpr (std::endian::native == std::endian::little) {
        const int simd = detect_cpu_simd_level_pcs();
        const size_t body_bytes = static_cast<size_t>(num_rows) * sizeof(ExtField);
        const auto* body_base = reinterpret_cast<const uint8_t*>(opened_cols.data());
#if defined(ARCHZKP_PCS_HAS_AVX512_IMPL)
        if (simd >= 2 && q >= 4) {
            const size_t n_grp = (q + 15ULL) / 16ULL;
#if defined(_OPENMP)
            const int n_thr = static_cast<int>(std::min<size_t>(
                {static_cast<size_t>(std::max(1, omp_get_max_threads())), n_grp, 8ULL}));
#pragma omp parallel for schedule(static) num_threads(n_thr) if (n_grp >= 4)
#endif
            for (int64_t gi = 0; gi < static_cast<int64_t>(n_grp); ++gi) {
                const size_t base = static_cast<size_t>(gi) * 16ULL;
                const size_t n_valid = std::min<size_t>(16ULL, q - base);
                alignas(64) uint8_t hdrs[16][64];
                const uint8_t* hdr_ptrs[16];
                const uint8_t* body_ptrs[16];
                for (size_t lane = 0; lane < 16ULL; ++lane) {
                    const size_t idx = base + ((lane < n_valid) ? lane : 0ULL);
                    fill_aux_leaf_hdr_le(hdrs[lane], tree_tag, num_rows, n_code, col_indices[idx], salts[idx]);
                    hdr_ptrs[lane] = hdrs[lane];
                    body_ptrs[lane] = body_base + idx * body_bytes;
                }
                pcs_b3_hash_equal_len_avx512_16x(
                    hdr_ptrs, 48ULL, body_ptrs, body_bytes, n_valid, out_leaves.data() + base);
            }
            return;
        }
#endif
#if defined(ARCHZKP_PCS_HAS_AVX2_IMPL)
        if (simd >= 1 && q >= 4) {
            const size_t n_grp = (q + 7ULL) / 8ULL;
#if defined(_OPENMP)
            const int n_thr = static_cast<int>(std::min<size_t>(
                {static_cast<size_t>(std::max(1, omp_get_max_threads())), n_grp, 8ULL}));
#pragma omp parallel for schedule(static) num_threads(n_thr) if (n_grp >= 4)
#endif
            for (int64_t gi = 0; gi < static_cast<int64_t>(n_grp); ++gi) {
                const size_t base = static_cast<size_t>(gi) * 8ULL;
                const size_t n_valid = std::min<size_t>(8ULL, q - base);
                alignas(32) uint8_t hdrs[8][64];
                const uint8_t* hdr_ptrs[8];
                const uint8_t* body_ptrs[8];
                for (size_t lane = 0; lane < 8ULL; ++lane) {
                    const size_t idx = base + ((lane < n_valid) ? lane : 0ULL);
                    fill_aux_leaf_hdr_le(hdrs[lane], tree_tag, num_rows, n_code, col_indices[idx], salts[idx]);
                    hdr_ptrs[lane] = hdrs[lane];
                    body_ptrs[lane] = body_base + idx * body_bytes;
                }
                pcs_b3_hash_equal_len_avx2_8x(
                    hdr_ptrs, 48ULL, body_ptrs, body_bytes, n_valid, out_leaves.data() + base);
            }
            return;
        }
#endif
        (void)simd;
        (void)body_bytes;
        (void)body_base;
    }
#if defined(_OPENMP)
    const int n_fold_thr = std::min(std::max(1, omp_get_max_threads()), 8);
#pragma omp parallel for schedule(static) num_threads(n_fold_thr) if (q >= 32)
#endif
    for (int64_t ki = 0; ki < static_cast<int64_t>(q); ++ki) {
        const size_t k = static_cast<size_t>(ki);
        out_leaves[k] = hash_aux_tree_leaf_ext(
            tree_tag, num_rows, n_code, col_indices[k], salts[k],
            std::span<const ExtField>(opened_cols.data() + k * num_rows, num_rows));
    }
}

void hash_aux_b0_b1_leaves_batch_ext(uint32_t tree_tag,
                                     bool has_b1,
                                     uint64_t n_code,
                                     std::span<const uint64_t> col_indices,
                                     std::span<const Salt128> salts,
                                     std::span<const ExtField> b0_opened,
                                     std::span<const ExtField> b1_opened,
                                     std::span<Digest256> out_leaves) {
    const size_t q = col_indices.size();
    const uint32_t b0_rows = has_b1 ? 2U : 1U;
    if (q == 0) return;
    if (!has_b1) {
        hash_aux_tree_leaves_batch_ext(tree_tag, 1U, n_code, col_indices, salts, b0_opened, out_leaves);
        return;
    }
    if constexpr (std::endian::native == std::endian::little) {
        const int simd = detect_cpu_simd_level_pcs();
#if defined(ARCHZKP_PCS_HAS_AVX512_IMPL)
        if (simd >= 2 && q >= 4) {
            const size_t n_grp = (q + 15ULL) / 16ULL;
#if defined(_OPENMP)
            const int n_thr = static_cast<int>(std::min<size_t>(
                {static_cast<size_t>(std::max(1, omp_get_max_threads())), n_grp, 8ULL}));
#pragma omp parallel for schedule(static) num_threads(n_thr) if (n_grp >= 4)
#endif
            for (int64_t gi = 0; gi < static_cast<int64_t>(n_grp); ++gi) {
                const size_t base = static_cast<size_t>(gi) * 16ULL;
                const size_t n_valid = std::min<size_t>(16ULL, q - base);
                alignas(64) uint8_t hdrs[16][64];
                alignas(64) ExtField bodies[16][2];
                const uint8_t* hdr_ptrs[16];
                const uint8_t* body_ptrs[16];
                for (size_t lane = 0; lane < 16ULL; ++lane) {
                    const size_t idx = base + ((lane < n_valid) ? lane : 0ULL);
                    fill_aux_leaf_hdr_le(hdrs[lane], tree_tag, b0_rows, n_code, col_indices[idx], salts[idx]);
                    bodies[lane][0] = b0_opened[idx];
                    bodies[lane][1] = b1_opened[idx];
                    hdr_ptrs[lane] = hdrs[lane];
                    body_ptrs[lane] = reinterpret_cast<const uint8_t*>(bodies[lane]);
                }
                pcs_b3_hash_equal_len_avx512_16x(
                    hdr_ptrs, 48ULL, body_ptrs, 2ULL * sizeof(ExtField), n_valid, out_leaves.data() + base);
            }
            return;
        }
#endif
#if defined(ARCHZKP_PCS_HAS_AVX2_IMPL)
        if (simd >= 1 && q >= 4) {
            const size_t n_grp = (q + 7ULL) / 8ULL;
#if defined(_OPENMP)
            const int n_thr = static_cast<int>(std::min<size_t>(
                {static_cast<size_t>(std::max(1, omp_get_max_threads())), n_grp, 8ULL}));
#pragma omp parallel for schedule(static) num_threads(n_thr) if (n_grp >= 4)
#endif
            for (int64_t gi = 0; gi < static_cast<int64_t>(n_grp); ++gi) {
                const size_t base = static_cast<size_t>(gi) * 8ULL;
                const size_t n_valid = std::min<size_t>(8ULL, q - base);
                alignas(32) uint8_t hdrs[8][64];
                alignas(32) ExtField bodies[8][2];
                const uint8_t* hdr_ptrs[8];
                const uint8_t* body_ptrs[8];
                for (size_t lane = 0; lane < 8ULL; ++lane) {
                    const size_t idx = base + ((lane < n_valid) ? lane : 0ULL);
                    fill_aux_leaf_hdr_le(hdrs[lane], tree_tag, b0_rows, n_code, col_indices[idx], salts[idx]);
                    bodies[lane][0] = b0_opened[idx];
                    bodies[lane][1] = b1_opened[idx];
                    hdr_ptrs[lane] = hdrs[lane];
                    body_ptrs[lane] = reinterpret_cast<const uint8_t*>(bodies[lane]);
                }
                pcs_b3_hash_equal_len_avx2_8x(
                    hdr_ptrs, 48ULL, body_ptrs, 2ULL * sizeof(ExtField), n_valid, out_leaves.data() + base);
            }
            return;
        }
#endif
        (void)simd;
    }
#if defined(_OPENMP)
    const int n_b0_thr = std::min(std::max(1, omp_get_max_threads()), 8);
#pragma omp parallel for schedule(static) num_threads(n_b0_thr) if (q >= 64)
#endif
    for (int64_t ki = 0; ki < static_cast<int64_t>(q); ++ki) {
        const size_t k = static_cast<size_t>(ki);
        const ExtField vals[2] = {b0_opened[k], b1_opened[k]};
        out_leaves[k] = hash_aux_tree_leaf_ext(
            tree_tag, b0_rows, n_code, col_indices[k], salts[k], std::span<const ExtField>(vals, 2));
    }
}

}  // namespace

// ============================================================================
// Domain-Separated Leaf Hashing & Fixed-Depth Cap-Layer Merkle Proofs
// ============================================================================

Digest256 hash_master_leaf_fp(const JointMatrixLayout& layout,
                              uint64_t col_idx,
                              const Salt128& salt,
                              const ExtField* periodic_mask_cell,
                              std::span<const Fp> col_vals) {
    ARCHZKP_CHECK(!layout.is_ext);
    ARCHZKP_CHECK(col_vals.size() == layout.m_rows);
    ARCHZKP_CHECK(layout.has_periodic_mask == (periodic_mask_cell != nullptr));
    static_assert(sizeof(Fp) == 8 && alignof(Fp) == 8);
    static_assert(sizeof(ExtField) == 24 && offsetof(ExtField, c0) == 0 &&
                  offsetof(ExtField, c1) == 8 && offsetof(ExtField, c2) == 16);

    Blake3State st;
    st.init();
    const uint32_t flags = (layout.is_ext ? 1U : 0U) | (layout.has_periodic_mask ? 2U : 0U);
    if constexpr (std::endian::native == std::endian::little) {
        uint8_t hdr[88];
        hdr[0] = 0x00;  // Strictly disjoint from internal node prefix 0x01
        static constexpr uint8_t kTag[7] = {'A', 'Z', 'K', 'P', 'L', 'F', '2'};
        std::memcpy(hdr + 1, kTag, 7);
        std::memcpy(hdr + 8, &layout.tree_id, 4);
        std::memcpy(hdr + 12, &flags, 4);
        std::memcpy(hdr + 16, &layout.m_rows, 8);
        std::memcpy(hdr + 24, &layout.k_msg, 8);
        std::memcpy(hdr + 32, &layout.n_code, 8);
        std::memcpy(hdr + 40, &col_idx, 8);
        std::memcpy(hdr + 48, salt.data(), 16);
        size_t hdr_len = 64;
        if (periodic_mask_cell != nullptr) {
            std::memcpy(hdr + 64, periodic_mask_cell, 24);
            hdr_len = 88;
        }
        st.update(std::span<const uint8_t>(hdr, hdr_len));
        if (!col_vals.empty()) {
            st.update(std::span<const uint8_t>(
                reinterpret_cast<const uint8_t*>(col_vals.data()), col_vals.size() * sizeof(Fp)));
        }
    } else {
        st.update_u8(0x00);
        static constexpr uint8_t kTag[7] = {'A', 'Z', 'K', 'P', 'L', 'F', '2'};
        st.update(kTag);
        st.update_u32_le(layout.tree_id);
        st.update_u32_le(flags);
        st.update_u64_le(layout.m_rows);
        st.update_u64_le(layout.k_msg);
        st.update_u64_le(layout.n_code);
        st.update_u64_le(col_idx);
        st.update(salt);
        if (periodic_mask_cell != nullptr) {
            st.update_u64_le(periodic_mask_cell->c0.v);
            st.update_u64_le(periodic_mask_cell->c1.v);
            st.update_u64_le(periodic_mask_cell->c2.v);
        }
        for (const Fp& x : col_vals) {
            st.update_u64_le(x.v);
        }
    }
    return st.finalize_256();
}

Digest256 hash_master_leaf_ext(const JointMatrixLayout& layout,
                               uint64_t col_idx,
                               const Salt128& salt,
                               const ExtField* periodic_mask_cell,
                               std::span<const ExtField> col_vals) {
    ARCHZKP_CHECK(layout.is_ext);
    ARCHZKP_CHECK(col_vals.size() == layout.m_rows);
    ARCHZKP_CHECK(layout.has_periodic_mask == (periodic_mask_cell != nullptr));
    static_assert(sizeof(ExtField) == 24 && offsetof(ExtField, c0) == 0 &&
                  offsetof(ExtField, c1) == 8 && offsetof(ExtField, c2) == 16);

    Blake3State st;
    st.init();
    const uint32_t flags = (layout.is_ext ? 1U : 0U) | (layout.has_periodic_mask ? 2U : 0U);
    if constexpr (std::endian::native == std::endian::little) {
        uint8_t hdr[88];
        hdr[0] = 0x00;
        static constexpr uint8_t kTag[7] = {'A', 'Z', 'K', 'P', 'L', 'F', '2'};
        std::memcpy(hdr + 1, kTag, 7);
        std::memcpy(hdr + 8, &layout.tree_id, 4);
        std::memcpy(hdr + 12, &flags, 4);
        std::memcpy(hdr + 16, &layout.m_rows, 8);
        std::memcpy(hdr + 24, &layout.k_msg, 8);
        std::memcpy(hdr + 32, &layout.n_code, 8);
        std::memcpy(hdr + 40, &col_idx, 8);
        std::memcpy(hdr + 48, salt.data(), 16);
        size_t hdr_len = 64;
        if (periodic_mask_cell != nullptr) {
            std::memcpy(hdr + 64, periodic_mask_cell, 24);
            hdr_len = 88;
        }
        st.update(std::span<const uint8_t>(hdr, hdr_len));
        if (!col_vals.empty()) {
            st.update(std::span<const uint8_t>(
                reinterpret_cast<const uint8_t*>(col_vals.data()), col_vals.size() * sizeof(ExtField)));
        }
    } else {
        st.update_u8(0x00);
        static constexpr uint8_t kTag[7] = {'A', 'Z', 'K', 'P', 'L', 'F', '2'};
        st.update(kTag);
        st.update_u32_le(layout.tree_id);
        st.update_u32_le(flags);
        st.update_u64_le(layout.m_rows);
        st.update_u64_le(layout.k_msg);
        st.update_u64_le(layout.n_code);
        st.update_u64_le(col_idx);
        st.update(salt);
        if (periodic_mask_cell != nullptr) {
            st.update_u64_le(periodic_mask_cell->c0.v);
            st.update_u64_le(periodic_mask_cell->c1.v);
            st.update_u64_le(periodic_mask_cell->c2.v);
        }
        for (const ExtField& e : col_vals) {
            st.update_u64_le(e.c0.v);
            st.update_u64_le(e.c1.v);
            st.update_u64_le(e.c2.v);
        }
    }
    return st.finalize_256();
}

Digest256 hash_aux_tree_leaf_ext(uint32_t tree_tag,
                                 uint32_t num_rows,
                                 uint64_t n_code,
                                 uint64_t col_idx,
                                 const Salt128& salt,
                                 std::span<const ExtField> col_vals) {
    ARCHZKP_CHECK(col_vals.size() == num_rows);
    static_assert(sizeof(ExtField) == 24 && offsetof(ExtField, c0) == 0 &&
                  offsetof(ExtField, c1) == 8 && offsetof(ExtField, c2) == 16);

    Blake3State st;
    st.init();
    if constexpr (std::endian::native == std::endian::little) {
        uint8_t hdr[48];
        hdr[0] = 0x00;
        static constexpr uint8_t kTag[7] = {'A', 'Z', 'K', 'P', 'A', 'X', '2'};
        std::memcpy(hdr + 1, kTag, 7);
        std::memcpy(hdr + 8, &tree_tag, 4);
        std::memcpy(hdr + 12, &num_rows, 4);
        std::memcpy(hdr + 16, &n_code, 8);
        std::memcpy(hdr + 24, &col_idx, 8);
        std::memcpy(hdr + 32, salt.data(), 16);
        st.update(std::span<const uint8_t>(hdr, 48));
        if (!col_vals.empty()) {
            st.update(std::span<const uint8_t>(
                reinterpret_cast<const uint8_t*>(col_vals.data()), col_vals.size() * sizeof(ExtField)));
        }
    } else {
        st.update_u8(0x00);
        static constexpr uint8_t kTag[7] = {'A', 'Z', 'K', 'P', 'A', 'X', '2'};
        st.update(kTag);
        st.update_u32_le(tree_tag);
        st.update_u32_le(num_rows);
        st.update_u64_le(n_code);
        st.update_u64_le(col_idx);
        st.update(salt);
        for (const ExtField& e : col_vals) {
            st.update_u64_le(e.c0.v);
            st.update_u64_le(e.c1.v);
            st.update_u64_le(e.c2.v);
        }
    }
    return st.finalize_256();
}

void CapMerkleOpening::serialize(BinaryWriter& w) const {
    const uint32_t h = effective_cap_depth(tree_depth, cap_depth);
    ARCHZKP_CHECK(cap_nodes.size() == (size_t(1) << h));
    const size_t q = col_salts.size();
    const size_t steps = static_cast<size_t>(tree_depth - h);
    ARCHZKP_CHECK(sibling_hashes.size() == q * steps);
    for (const auto& d : cap_nodes) write_digest(w, d);
    for (const auto& s : col_salts) write_salt(w, s);
    for (const auto& d : sibling_hashes) write_digest(w, d);
}

CapMerkleOpening CapMerkleOpening::deserialize(BinaryReader& r,
                                               uint32_t tree_depth,
                                               uint32_t cap_depth,
                                               uint32_t q_pcs) {
    if (tree_depth > GOLDILOCKS_TWO_ADICITY) {
        throw std::invalid_argument("CapMerkleOpening::deserialize tree_depth > 32");
    }
    const uint32_t h = effective_cap_depth(tree_depth, cap_depth);
    if (h > 20U) {
        throw std::invalid_argument("CapMerkleOpening::deserialize cap_depth > 20");
    }
    CapMerkleOpening out;
    out.tree_depth = tree_depth;
    out.cap_depth = h;
    out.cap_nodes.resize(size_t(1) << h);
    for (auto& d : out.cap_nodes) d = read_digest(r);
    out.col_salts.resize(q_pcs);
    for (auto& s : out.col_salts) s = read_salt(r);
    const size_t steps = static_cast<size_t>(tree_depth - h);
    out.sibling_hashes.resize(static_cast<size_t>(q_pcs) * steps);
    for (auto& d : out.sibling_hashes) d = read_digest(r);
    return out;
}

CapMerkleOpening extract_cap_merkle_opening(std::span<const Digest256> tree_nodes,
                                            uint64_t n_code,
                                            uint32_t requested_cap_depth,
                                            std::span<const uint64_t> col_indices,
                                            std::span<const Salt128> col_salts) {
    ARCHZKP_CHECK(is_pow2_u64(n_code) && tree_nodes.size() == 2ULL * n_code);
    ARCHZKP_CHECK(col_indices.size() == col_salts.size());
    const uint32_t depth = log2_exact_u64(n_code);
    const uint32_t h = CapMerkleOpening::effective_cap_depth(depth, requested_cap_depth);
    const size_t cap_start = size_t(1) << h;
    const size_t steps = static_cast<size_t>(depth - h);

    CapMerkleOpening op;
    op.tree_depth = depth;
    op.cap_depth = h;
    op.cap_nodes.assign(tree_nodes.begin() + static_cast<ptrdiff_t>(cap_start),
                        tree_nodes.begin() + static_cast<ptrdiff_t>(2 * cap_start));
    op.col_salts.assign(col_salts.begin(), col_salts.end());
    op.sibling_hashes.reserve(col_indices.size() * steps);

    for (uint64_t pos : col_indices) {
        ARCHZKP_CHECK(pos < n_code);
        uint64_t idx = n_code + pos;
        for (size_t s = 0; s < steps; ++s) {
            op.sibling_hashes.push_back(tree_nodes[static_cast<size_t>(idx ^ 1ULL)]);
            idx >>= 1U;
        }
    }
    return op;
}

bool verify_cap_root(const Digest256& expected_root, std::span<const Digest256> cap_nodes) {
    if (cap_nodes.empty() || !is_pow2_u64(cap_nodes.size())) return false;
    if (cap_nodes.size() == 1) {
        return cap_nodes[0] == expected_root;
    }
    std::vector<Digest256> cur(cap_nodes.begin(), cap_nodes.end());
    std::vector<Digest256> left_buf;
    std::vector<Digest256> right_buf;
    std::vector<Digest256> next;
    while (cur.size() > 1) {
        const size_t half = cur.size() >> 1;
        left_buf.resize(half);
        right_buf.resize(half);
        next.resize(half);
        for (size_t i = 0; i < half; ++i) {
            left_buf[i] = cur[2 * i];
            right_buf[i] = cur[2 * i + 1];
        }
        blake3_merkle_nodes_batch(left_buf.data(), right_buf.data(), next.data(), half);
        cur.swap(next);
    }
    return cur[0] == expected_root;
}

bool verify_cap_merkle_opening(const Digest256& expected_root,
                               const CapMerkleOpening& opening,
                               std::span<const uint64_t> col_indices,
                               std::span<const Digest256> leaf_hashes) {
    if (col_indices.size() != leaf_hashes.size() || col_indices.size() != opening.col_salts.size()) {
        return false;
    }
    if (opening.tree_depth > GOLDILOCKS_TWO_ADICITY || opening.cap_depth > 20U ||
        opening.cap_depth > opening.tree_depth) {
        return false;
    }
    const size_t cap_size = size_t(1) << opening.cap_depth;
    if (opening.cap_nodes.size() != cap_size) return false;
    if (!verify_cap_root(expected_root, opening.cap_nodes)) return false;

    const uint64_t n_code = 1ULL << opening.tree_depth;
    const size_t steps = static_cast<size_t>(opening.tree_depth - opening.cap_depth);
    const size_t q = col_indices.size();
    if (opening.sibling_hashes.size() != q * steps) return false;
    if (q == 0) return true;

    std::vector<Digest256> cur(leaf_hashes.begin(), leaf_hashes.end());
    std::vector<uint64_t> idxs(q);
    for (size_t k = 0; k < q; ++k) {
        if (col_indices[k] >= n_code) return false;
        idxs[k] = n_code + col_indices[k];
    }

    if (steps > 0) {
        std::vector<Digest256> left_buf(q);
        std::vector<Digest256> right_buf(q);
        std::vector<Digest256> next_cur(q);
        for (size_t s = 0; s < steps; ++s) {
            for (size_t k = 0; k < q; ++k) {
                const Digest256& sib = opening.sibling_hashes[k * steps + s];
                if (idxs[k] & 1ULL) {
                    left_buf[k] = sib;
                    right_buf[k] = cur[k];
                } else {
                    left_buf[k] = cur[k];
                    right_buf[k] = sib;
                }
                idxs[k] >>= 1U;
            }
            blake3_merkle_nodes_batch(left_buf.data(), right_buf.data(), next_cur.data(), q);
            cur.swap(next_cur);
        }
    }

    for (size_t k = 0; k < q; ++k) {
        const size_t cap_idx = static_cast<size_t>(idxs[k] - cap_size);
        if (cap_idx >= cap_size || cur[k] != opening.cap_nodes[cap_idx]) {
            return false;
        }
    }
    return true;
}

// ============================================================================
// JointMasterTree & Commitment-Time Static OOD Anchor
// ============================================================================

ExtField derive_static_ood_point(const JointMatrixLayout& layout, const Digest256& root) {
    Transcript tr("AZKP_STATIC_OOD_V2");
    layout.absorb_into(tr, "sood/layout");
    tr.absorb_digest("sood/root", root);
    for (uint64_t attempt = 0;; ++attempt) {
        const ExtField z = tr.squeeze_ext("sood/z#" + std::to_string(attempt));
        if (!z.c1.is_zero() || !z.c2.is_zero()) {
            return z;
        }
    }
}

void JointMasterTree::compute_static_ood_anchor() {
    if (!layout_.has_static_ood_anchor) {
        static_ood_evals_.clear();
        return;
    }
    const size_t m_rows = static_cast<size_t>(layout_.m_rows);
    const size_t k_data = static_cast<size_t>(layout_.k_data);
    const size_t b_tail = static_cast<size_t>(layout_.b_tail);
    const ExtField z = derive_static_ood_point(layout_, root_);
    static_ood_evals_.resize(m_rows);

#if defined(ARCHZKP_CUDA_ENABLED)
    const bool resident_input = compact_source_ && compact_source_->has_device_segments();
    if (prefer_cuda_ && (resident_input || static_cast<uint64_t>(m_rows) * (k_data + b_tail) >= 16384ULL) &&
        is_cuda_available() && cuda::cuda_query_free_vram_bytes() >= (512ULL << 20)) {
        if (!layout_.is_ext) {
            cuda::cuda_eval_rows_fp_at_ext(
                prf_seed_, layout_.tree_id, data_fp(),
                layout_.m_rows, layout_.k_data, layout_.b_tail, z, static_ood_evals_, device_data_fp(),
                compact_source(), layout_.k_msg);
        } else {
            cuda::cuda_eval_rows_ext_at_ext(
                prf_seed_, layout_.tree_id, data_ext(),
                layout_.m_rows, layout_.k_data, layout_.b_tail, z, static_ood_evals_, device_data_ext(),
                layout_.k_msg);
        }
        return;
    }
#endif

    const PrfDeriver prf(prf_seed_);
    const ExtField z_k_msg = z.pow(layout_.k_msg);
    if (compact_source_) {
        constexpr size_t kBlock = 16384;
        const ExtField z_block = z.pow(kBlock);
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (m_rows >= 4)
#endif
        for (int64_t ri = 0; ri < static_cast<int64_t>(m_rows); ++ri) {
            const size_t r = static_cast<size_t>(ri);
            std::vector<Fp> block(std::min(kBlock, k_data));
            ExtField value = ExtField::zero();
            for (size_t end = k_data; end > 0;) {
                const size_t c = ((end - 1) / kBlock) * kBlock;
                auto vals = std::span<Fp>(block).first(end - c);
                compact_source_->read_fp(r * k_data + c, vals);
                value = value * z_block + eval_univariate_fp_at_ext_ilp2(vals, z);
                end = c;
            }
            if (b_tail != 0) {
                std::vector<Fp> blinders(b_tail);
                prf.fill_fp_blinders(layout_.tree_id, r, blinders);
                value += z_k_msg * eval_univariate_fp_at_ext_ilp2(blinders, z);
            }
            static_ood_evals_[r] = value;
        }
    } else if (!layout_.is_ext) {
        const auto dfp = data_fp();
        if (m_rows >= 4) {
#if defined(_OPENMP)
#pragma omp parallel
#endif
            {
                std::vector<Fp> blinder_buf(b_tail);
#if defined(_OPENMP)
#pragma omp for schedule(static)
#endif
                for (int64_t r = 0; r < static_cast<int64_t>(m_rows); ++r) {
                    const std::span<const Fp> row_data(dfp.data() + static_cast<size_t>(r) * k_data, k_data);
                    ExtField val = eval_univariate_fp_at_ext_ilp2(row_data, z);
                    if (b_tail > 0) {
                        for (size_t j = 0; j < b_tail; ++j) {
                            blinder_buf[j] = prf.derive_fp_blinder(
                                layout_.tree_id, static_cast<uint64_t>(r), static_cast<uint64_t>(j));
                        }
                        val += z_k_msg * eval_univariate_fp_at_ext_ilp2(blinder_buf, z);
                    }
                    static_ood_evals_[static_cast<size_t>(r)] = val;
                }
            }
        } else {
            std::vector<Fp> blinder_buf(b_tail);
            for (size_t r = 0; r < m_rows; ++r) {
                const std::span<const Fp> row_data(dfp.data() + r * k_data, k_data);
                ExtField val = eval_univariate_fp_at_ext_parallel(row_data, z);
                if (b_tail > 0) {
                    prf.fill_fp_blinders(layout_.tree_id, static_cast<uint64_t>(r), blinder_buf);
                    val += z_k_msg * eval_univariate_fp_at_ext_parallel(blinder_buf, z);
                }
                static_ood_evals_[r] = val;
            }
        }
    } else {
        const auto dext = data_ext();
        if (m_rows >= 4) {
#if defined(_OPENMP)
#pragma omp parallel
#endif
            {
                std::vector<ExtField> blinder_buf(b_tail);
#if defined(_OPENMP)
#pragma omp for schedule(static)
#endif
                for (int64_t r = 0; r < static_cast<int64_t>(m_rows); ++r) {
                    const std::span<const ExtField> row_data(
                        dext.data() + static_cast<size_t>(r) * k_data, k_data);
                    ExtField val = eval_univariate_ext(row_data, z);
                    if (b_tail > 0) {
                        for (size_t j = 0; j < b_tail; ++j) {
                            blinder_buf[j] = derive_ext_row_blinder(
                                prf_seed_, layout_.tree_id, static_cast<uint64_t>(r), static_cast<uint64_t>(j));
                        }
                        val += z_k_msg * eval_univariate_ext(blinder_buf, z);
                    }
                    static_ood_evals_[static_cast<size_t>(r)] = val;
                }
            }
        } else {
            std::vector<ExtField> blinder_buf(b_tail);
            for (size_t r = 0; r < m_rows; ++r) {
                const std::span<const ExtField> row_data(dext.data() + r * k_data, k_data);
                ExtField val = eval_univariate_ext_parallel(row_data, z);
                if (b_tail > 0) {
                    for (size_t j = 0; j < b_tail; ++j) {
                        blinder_buf[j] = derive_ext_row_blinder(
                            prf_seed_, layout_.tree_id, static_cast<uint64_t>(r), static_cast<uint64_t>(j));
                    }
                    val += z_k_msg * eval_univariate_ext_parallel(blinder_buf, z);
                }
                static_ood_evals_[r] = val;
            }
        }
    }
}

void JointMasterTree::materialize_row_fp(uint64_t row_idx, std::span<Fp> out_k_poly) const {
    ARCHZKP_CHECK(!layout_.is_ext && row_idx < layout_.m_rows && out_k_poly.size() == layout_.k_poly);
    const size_t k_data = static_cast<size_t>(layout_.k_data);
    const size_t b_tail = static_cast<size_t>(layout_.b_tail);
    const size_t k_msg = static_cast<size_t>(layout_.k_msg);
    const size_t offset = static_cast<size_t>(row_idx) * k_data;
    if (compact_source_) {
        compact_source_->read_fp(offset, out_k_poly.first(k_data));
    } else {
        std::memcpy(out_k_poly.data(), data_fp().data() + offset, k_data * sizeof(Fp));
    }
    if (k_data < k_msg) {
        std::fill(out_k_poly.begin() + static_cast<ptrdiff_t>(k_data),
                  out_k_poly.begin() + static_cast<ptrdiff_t>(k_msg), Fp::zero());
    }
    const PrfDeriver prf(prf_seed_);
    prf.fill_fp_blinders(layout_.tree_id, row_idx, out_k_poly.subspan(k_msg, b_tail));
}

void JointMasterTree::materialize_row_ext(uint64_t row_idx, std::span<ExtField> out_k_poly) const {
    ARCHZKP_CHECK(layout_.is_ext && row_idx < layout_.m_rows && out_k_poly.size() == layout_.k_poly);
    const size_t k_data = static_cast<size_t>(layout_.k_data);
    const size_t b_tail = static_cast<size_t>(layout_.b_tail);
    const size_t k_msg = static_cast<size_t>(layout_.k_msg);
    const auto dext = data_ext();
    std::memcpy(out_k_poly.data(), dext.data() + static_cast<size_t>(row_idx) * k_data, k_data * sizeof(ExtField));
    if (k_data < k_msg) {
        std::fill(out_k_poly.begin() + static_cast<ptrdiff_t>(k_data),
                  out_k_poly.begin() + static_cast<ptrdiff_t>(k_msg), ExtField::zero());
    }
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (b_tail >= 512)
#endif
    for (int64_t j = 0; j < static_cast<int64_t>(b_tail); ++j) {
        out_k_poly[k_msg + static_cast<size_t>(j)] =
            derive_ext_row_blinder(prf_seed_, layout_.tree_id, row_idx, static_cast<uint64_t>(j));
    }
}

void JointMasterTree::finish_commit_fp([[maybe_unused]] uint64_t merkle_keep_reserve) {
    const bool prof_on = archzkp_profile_enabled();
    std::chrono::steady_clock::time_point prof_t0{}, prof_t_pm1{}, prof_t_core1{};
    if (prof_on) prof_t0 = std::chrono::steady_clock::now();
    const auto& layout = layout_;
    const auto& prf_seed = prf_seed_;
    const bool prefer_cuda = prefer_cuda_;
    const PrfDeriver prf(prf_seed);

    const size_t m_rows = static_cast<size_t>(layout.m_rows);
    const size_t k_msg = static_cast<size_t>(layout.k_msg);
    const size_t k_data = static_cast<size_t>(layout.k_data);
    const size_t b_tail = static_cast<size_t>(layout.b_tail);
    const size_t k_poly = static_cast<size_t>(layout.k_poly);
    const size_t n_code = static_cast<size_t>(layout.n_code);
    const auto dfp = data_fp();
    ARCHZKP_CHECK(compact_source_ || dfp.size() == m_rows * k_data);

    // Optional short periodic extension mask row (x mod n_zk_code)
    if (layout.has_periodic_mask) {
        const size_t k_zk = static_cast<size_t>(layout.k_zk);
        const size_t n_zk = static_cast<size_t>(layout.n_zk_code);
        periodic_mask_coeffs_.resize(k_zk);
        const uint32_t stream_id = 0x80000000U | layout.tree_id;
#if defined(ARCHZKP_CUDA_ENABLED)
        if (prefer_cuda && k_zk >= 4096 && is_cuda_available() &&
            cuda::cuda_query_free_vram_bytes() >= (512ULL << 20)) {
            cuda::cuda_fill_ext_stream_blinders(prf_seed, stream_id, 0ULL, periodic_mask_coeffs_);
        } else
#endif
        {
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (k_zk >= 256)
#endif
            for (int64_t i = 0; i < static_cast<int64_t>(k_zk); ++i) {
                periodic_mask_coeffs_[static_cast<size_t>(i)] =
                    prf.derive_ext_blinder(stream_id, static_cast<uint64_t>(i));
            }
        }
        periodic_mask_cw_.resize(n_zk);
        rs_encode_rows_ext_vram_safe(periodic_mask_coeffs_, 1, k_zk, layout.rate_inv,
                                     periodic_mask_cw_, prefer_cuda);
    }
    if (prof_on) prof_t_pm1 = std::chrono::steady_clock::now();

    // Cache full coeffs_fp_ / codeword_fp_ on host ONLY for small unit-test trees (<= 2^18 coeffs)
    // or when executing the CPU path; GPU-resident trees open directly from gpu_data_ without host copies!
    bool will_try_gpu = false;
    bool resident_input = false;
#if defined(ARCHZKP_CUDA_ENABLED)
    will_try_gpu = prefer_cuda && n_code >= 256 && k_msg >= 2 && is_cuda_available();
    resident_input = will_try_gpu && compact_source_ && compact_source_->has_device_segments();
#endif
    const uint64_t total_msg_elems = static_cast<uint64_t>(m_rows) * static_cast<uint64_t>(k_poly);
    const bool cache_coeffs =
        (!will_try_gpu || (!resident_input && total_msg_elems <= (1ULL << 18))) &&
        (total_msg_elems <= kMaxCachedCoeffsElems);
    if (cache_coeffs) {
        coeffs_fp_.resize(m_rows * k_poly);
    }
    const bool cache_cw =
        !will_try_gpu && (static_cast<uint64_t>(m_rows) * static_cast<uint64_t>(n_code) <= kMaxCachedCodewordElems);
    if (cache_cw) {
        codeword_fp_.resize(m_rows * n_code);
    }

    // Wave-4 100% in-VRAM zero-bounce GPU BLAKE3 commit + HBM3-resident data/Merkle fast path
#if defined(ARCHZKP_CUDA_ENABLED)
    if (prefer_cuda && n_code >= 256 && k_msg >= 2 && is_cuda_available()) {
        const Fp* existing_d_data = static_cast<const Fp*>(gpu_data_.get());
        auto try_gpu_commit = [&](cuda::GpuCommitResult& out) {
            return cuda::cuda_commit_master_tree_fp(
                layout, prf_seed, dfp, periodic_mask_cw_,
                cache_coeffs ? std::span<Fp>(coeffs_fp_) : std::span<Fp>{},
                cache_cw ? std::span<Fp>(codeword_fp_) : std::span<Fp>{},
                /*allow_gpu_resident_tree=*/true, out,
                /*allow_gpu_resident_data=*/(!compact_source_ && existing_d_data == nullptr),
                existing_d_data, compact_source(), merkle_keep_reserve);
        };
        cuda::GpuCommitResult gpu_res;
        bool committed_gpu = try_gpu_commit(gpu_res);
        if (!committed_gpu && compact_source_ != nullptr) {
            cuda::cuda_release_idle_compact_decode_scratch();
            release_compact_device_cache();
            release_gpu_arena();
            gpu_res = cuda::GpuCommitResult{};
            committed_gpu = try_gpu_commit(gpu_res);
        }
        if (committed_gpu) {
            root_ = gpu_res.root;
            tree_nodes_ = std::move(gpu_res.host_tree_nodes);
            if (!gpu_res.host_tree_nodes_aligned.empty()) {
                tree_nodes_aligned_ = std::make_shared<AlignedDigestBuffer>(std::move(gpu_res.host_tree_nodes_aligned));
            }
            gpu_tree_nodes_ = std::move(gpu_res.gpu_tree_nodes);
            gpu_tree_is_half_ = gpu_res.gpu_tree_is_half;
            host_merkle_tiles_ = std::move(gpu_res.host_merkle_tiles);
            if (existing_d_data == nullptr) {
                gpu_data_ = std::move(gpu_res.gpu_data);
            }
            if (prof_on) prof_t_core1 = std::chrono::steady_clock::now();
            if (layout.has_static_ood_anchor) {
                compute_static_ood_anchor();
            }
            if (prof_on) {
                const auto prof_t_end = std::chrono::steady_clock::now();
                const double periodic_ms = std::chrono::duration<double, std::milli>(prof_t_pm1 - prof_t0).count();
                const double core_ms = std::chrono::duration<double, std::milli>(prof_t_core1 - prof_t_pm1).count();
                const double ood_ms = std::chrono::duration<double, std::milli>(prof_t_end - prof_t_core1).count();
                const double total_ms = std::chrono::duration<double, std::milli>(prof_t_end - prof_t0).count();
                std::fprintf(stderr,
                             "[ARCHZKP_PROFILE] commit_tree type=fp path=gpu tree_id=%u m_rows=%zu k_data=%zu "
                             "n_code=%zu rate_inv=%u compact=%d periodic_ms=%.3f core_ms=%.3f "
                             "static_ood_ms=%.3f ntt_merkle_total=%.3f\n",
                             layout.tree_id, m_rows, k_data, n_code, layout.rate_inv,
                             compact_source_ ? 1 : 0, periodic_ms, core_ms, ood_ms, total_ms);
            }
            return;
        }
    }
#endif

    // Derive column salts (CPU / fallback path)
    std::vector<Salt128> salts(n_code);
#if defined(ARCHZKP_CUDA_ENABLED)
    if (prefer_cuda && n_code >= 4096 && is_cuda_available() &&
        cuda::cuda_query_free_vram_bytes() >= (512ULL << 20)) {
        cuda::cuda_fill_column_salts(prf_seed, layout.tree_id, 0ULL, salts);
    } else
#endif
    {
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (n_code >= 1024)
#endif
        for (int64_t col = 0; col < static_cast<int64_t>(n_code); ++col) {
            salts[static_cast<size_t>(col)] = prf.derive_column_salt(layout.tree_id, static_cast<uint64_t>(col));
        }
    }

    // Row-chunked streaming RS-encode + per-column BLAKE3-256 hashing (<= 1-2 GiB transient chunk buffer!)
    uint64_t chunk_budget = kStreamChunkBytes;
#if defined(ARCHZKP_CUDA_ENABLED)
    if (prefer_cuda && is_cuda_available() &&
        static_cast<uint64_t>(cuda::cuda_query_free_vram_bytes()) >= (16ULL << 30)) {
        chunk_budget = 2ULL << 30;
    }
#endif
    const auto chunks =
        compute_stream_chunks(layout.m_rows, layout.n_code, /*is_ext=*/false, layout.has_periodic_mask, chunk_budget);
    std::vector<Digest256> leaves(n_code);
    const bool use_cuda_hash =
#if defined(ARCHZKP_CUDA_ENABLED)
        (prefer_cuda && n_code >= 256 && is_cuda_available() &&
         can_use_cuda_master_leaf_hash(layout, chunks, sizeof(Fp)));
#else
        false;
#endif

#if defined(ARCHZKP_CUDA_ENABLED)
    cuda::CudaMasterLeafHasher cuda_hasher;
#endif
    std::vector<uint32_t> cpu_state_cv;
    uint64_t cpu_bytes_hashed = 0ULL;
    if (!use_cuda_hash && chunks.size() > 1) {
        const uint64_t total_leaf_bytes = (layout.has_periodic_mask ? 88ULL : 64ULL) + layout.m_rows * 8ULL;
        const uint32_t state_slots = compute_blake3_state_slots_host(total_leaf_bytes);
        cpu_state_cv.resize(static_cast<size_t>(state_slots) * n_code * 8ULL);
    }

    const uint32_t flags = (layout.is_ext ? 1U : 0U) | (layout.has_periodic_mask ? 2U : 0U);
    const uint64_t zk_mask = layout.has_periodic_mask ? (layout.n_zk_code - 1ULL) : 0ULL;

    size_t max_cr_fp = 0;
    for (const auto& ch : chunks) {
        if (static_cast<size_t>(ch.chunk_rows) > max_cr_fp) max_cr_fp = static_cast<size_t>(ch.chunk_rows);
    }
    std::vector<Fp> chunk_coeffs_buf(max_cr_fp * k_poly);
    std::vector<Fp> chunk_cw_buf(max_cr_fp * n_code);

    for (const auto& ch : chunks) {
        const size_t cr = static_cast<size_t>(ch.chunk_rows);
        std::span<Fp> chunk_coeffs(chunk_coeffs_buf.data(), cr * k_poly);

        // Copy packed data [0..k_data) and zero pad [k_data..k_msg) in parallel
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (cr >= 4)
#endif
        for (int64_t i = 0; i < static_cast<int64_t>(cr); ++i) {
            const uint64_t r = ch.row_start + static_cast<uint64_t>(i);
            Fp* dst_row = chunk_coeffs.data() + static_cast<size_t>(i) * k_poly;
            const size_t offset = static_cast<size_t>(r) * k_data;
            if (compact_source_) {
                compact_source_->read_fp(offset, {dst_row, k_data});
            } else {
                std::memcpy(dst_row, dfp.data() + offset, k_data * sizeof(Fp));
            }
            if (k_data < k_msg) {
                std::fill(dst_row + k_data, dst_row + k_msg, Fp::zero());
            }
        }

        // Fill per-row PRF blinding tails [k_msg .. k_msg + b_tail): GPU BLAKE3 or flattened OpenMP CPU!
        if (b_tail > 0) {
#if defined(ARCHZKP_CUDA_ENABLED)
            if (prefer_cuda && static_cast<uint64_t>(cr) * static_cast<uint64_t>(b_tail) >= 4096ULL &&
                is_cuda_available() && cuda::cuda_query_free_vram_bytes() >= (512ULL << 20)) {
                cuda::cuda_fill_fp_blinders(
                    prf_seed, layout.tree_id, ch.row_start, ch.chunk_rows, layout.b_tail, layout.k_poly,
                    std::span<Fp>(chunk_coeffs.data() + k_msg, chunk_coeffs.size() - k_msg));
            } else
#endif
            {
                const uint64_t total_bl = static_cast<uint64_t>(cr) * static_cast<uint64_t>(b_tail);
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (total_bl >= 1024ULL)
#endif
                for (int64_t idx = 0; idx < static_cast<int64_t>(total_bl); ++idx) {
                    const uint64_t i = static_cast<uint64_t>(idx) / static_cast<uint64_t>(b_tail);
                    const uint64_t j = static_cast<uint64_t>(idx) - i * static_cast<uint64_t>(b_tail);
                    chunk_coeffs[static_cast<size_t>(i) * k_poly + k_msg + static_cast<size_t>(j)] =
                        prf.derive_fp_blinder(layout.tree_id, ch.row_start + i, j);
                }
            }
        }

        if (cache_coeffs) {
            std::memcpy(coeffs_fp_.data() + static_cast<size_t>(ch.row_start) * k_poly,
                        chunk_coeffs.data(), chunk_coeffs.size() * sizeof(Fp));
        }

        std::span<Fp> chunk_cw(chunk_cw_buf.data(), cr * n_code);
        if (b_tail == 0) {
            rs_encode_rows_fp_vram_safe(chunk_coeffs, cr, k_msg, layout.rate_inv, chunk_cw, prefer_cuda);
        } else {
            rs_encode_rows_folded_cpu<Fp>(chunk_coeffs, cr, k_msg, b_tail, layout.rate_inv, chunk_cw);
        }
        if (cache_cw) {
            std::memcpy(codeword_fp_.data() + static_cast<size_t>(ch.row_start) * n_code,
                        chunk_cw.data(), chunk_cw.size() * sizeof(Fp));
        }

#if defined(ARCHZKP_CUDA_ENABLED)
        if (use_cuda_hash) {
            cuda_hasher.hash_chunk_fp(layout, ch.chunk_rows, ch.is_first, ch.is_last,
                                      chunk_cw, periodic_mask_cw_, salts, leaves);
        } else
#endif
        {
            const uint64_t chunk_bytes =
                (ch.is_first ? (layout.has_periodic_mask ? 88ULL : 64ULL) : 0ULL) + ch.chunk_rows * 8ULL;
            static constexpr uint8_t kHdr[8] = {0x00, 'A', 'Z', 'K', 'P', 'L', 'F', '2'};
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (n_code >= 512)
#endif
            for (int64_t col = 0; col < static_cast<int64_t>(n_code); ++col) {
                const size_t ucol = static_cast<size_t>(col);
                HostStreamBlake3 st;
                if (ch.is_first) {
                    st.init();
                    st.update_bytes(kHdr, 8);
                    st.update_u32_le(layout.tree_id);
                    st.update_u32_le(flags);
                    st.update_u64_le(layout.m_rows);
                    st.update_u64_le(layout.k_msg);
                    st.update_u64_le(layout.n_code);
                    st.update_u64_le(static_cast<uint64_t>(col));
                    st.update_bytes(salts[ucol].data(), 16);
                    if (layout.has_periodic_mask) {
                        const ExtField& pm = periodic_mask_cw_[static_cast<size_t>(static_cast<uint64_t>(col) & zk_mask)];
                        st.update_u64_le(pm.c0.v);
                        st.update_u64_le(pm.c1.v);
                        st.update_u64_le(pm.c2.v);
                    }
                } else {
                    st.init_from_state(cpu_state_cv.data(), layout.n_code, static_cast<uint64_t>(col), cpu_bytes_hashed);
                }
                for (size_t i = 0; i < cr; ++i) {
                    st.update_u64_le(chunk_cw[i * n_code + ucol].v);
                }
                if (ch.is_last) {
                    leaves[ucol] = st.finalize_256();
                } else {
                    st.flush_nonfinal(cpu_state_cv.data(), layout.n_code, static_cast<uint64_t>(col));
                }
            }
            cpu_bytes_hashed += chunk_bytes;
        }
    }

    build_merkle_tree_vram_safe(leaves, tree_nodes_, prefer_cuda);
    root_ = tree_nodes_[1];
    if (prof_on) prof_t_core1 = std::chrono::steady_clock::now();
    if (layout.has_static_ood_anchor) {
        compute_static_ood_anchor();
    }
    if (prof_on) {
        const auto prof_t_end = std::chrono::steady_clock::now();
        const double periodic_ms = std::chrono::duration<double, std::milli>(prof_t_pm1 - prof_t0).count();
        const double core_ms = std::chrono::duration<double, std::milli>(prof_t_core1 - prof_t_pm1).count();
        const double ood_ms = std::chrono::duration<double, std::milli>(prof_t_end - prof_t_core1).count();
        const double total_ms = std::chrono::duration<double, std::milli>(prof_t_end - prof_t0).count();
        std::fprintf(stderr,
                     "[ARCHZKP_PROFILE] commit_tree type=fp path=cpu tree_id=%u m_rows=%zu k_data=%zu "
                     "n_code=%zu rate_inv=%u compact=%d periodic_ms=%.3f core_ms=%.3f "
                     "static_ood_ms=%.3f ntt_merkle_total=%.3f\n",
                     layout.tree_id, m_rows, k_data, n_code, layout.rate_inv,
                     compact_source_ ? 1 : 0, periodic_ms, core_ms, ood_ms, total_ms);
    }
}

JointMasterTree JointMasterTree::commit_fp_compact(const JointMatrixLayout& layout,
                                                  const Seed256& prf_seed,
                                                  std::shared_ptr<const CompactFpRowSource> source,
                                                  bool prefer_cuda,
                                                  uint64_t merkle_keep_reserve) {
    ARCHZKP_CHECK(!layout.is_ext && source && source->m_rows() == layout.m_rows &&
                  source->k_data() == layout.k_data);
    JointMasterTree tree;
    tree.layout_ = layout;
    tree.prf_seed_ = prf_seed;
    tree.prefer_cuda_ = prefer_cuda;
    tree.compact_source_ = std::move(source);
    tree.finish_commit_fp(merkle_keep_reserve);
    return tree;
}

JointMasterTree JointMasterTree::commit_fp_owned(const JointMatrixLayout& layout,
                                                 const Seed256& prf_seed,
                                                 std::vector<Fp>&& packed_data_fp,
                                                 bool prefer_cuda) {
    ARCHZKP_CHECK(!layout.is_ext);
    const size_t expected = static_cast<size_t>(layout.m_rows) * static_cast<size_t>(layout.k_data);
    ARCHZKP_CHECK(packed_data_fp.size() == expected);

    JointMasterTree tree;
    tree.layout_ = layout;
    tree.prf_seed_ = prf_seed;
    tree.prefer_cuda_ = prefer_cuda;
    tree.data_fp_ = std::move(packed_data_fp);
    tree.finish_commit_fp();
    return tree;
}

JointMasterTree JointMasterTree::commit_fp_owned(const JointMatrixLayout& layout,
                                                 const Seed256& prf_seed,
                                                 AlignedFpBuffer&& packed_data_fp,
                                                 bool prefer_cuda) {
    ARCHZKP_CHECK(!layout.is_ext);
    const size_t expected = static_cast<size_t>(layout.m_rows) * static_cast<size_t>(layout.k_data);
    ARCHZKP_CHECK(packed_data_fp.size() == expected);

    JointMasterTree tree;
    tree.layout_ = layout;
    tree.prf_seed_ = prf_seed;
    tree.prefer_cuda_ = prefer_cuda;
    tree.data_fp_aligned_ = std::make_shared<AlignedFpBuffer>(std::move(packed_data_fp));
    tree.finish_commit_fp();
    return tree;
}

JointMasterTree JointMasterTree::commit_fp_shared(const JointMatrixLayout& layout,
                                                  const Seed256& prf_seed,
                                                  std::shared_ptr<AlignedFpBuffer> shared_data,
                                                  std::shared_ptr<void> shared_gpu_data_opt,
                                                  bool prefer_cuda) {
    ARCHZKP_CHECK(!layout.is_ext);
    ARCHZKP_CHECK(shared_data != nullptr);
    const size_t expected = static_cast<size_t>(layout.m_rows) * static_cast<size_t>(layout.k_data);
    ARCHZKP_CHECK(shared_data->size() == expected);

    JointMasterTree tree;
    tree.layout_ = layout;
    tree.prf_seed_ = prf_seed;
    tree.prefer_cuda_ = prefer_cuda;
    tree.data_fp_aligned_ = std::move(shared_data);
#if defined(ARCHZKP_CUDA_ENABLED)
    tree.gpu_data_ = std::move(shared_gpu_data_opt);
#else
    (void)shared_gpu_data_opt;
#endif
    tree.finish_commit_fp();
    return tree;
}

std::pair<JointMasterTree, JointMasterTree> JointMasterTree::commit_fp_dual_pair(
    const JointMatrixLayout& layout0,
    const Seed256& prf_seed0,
    const JointMatrixLayout& layout1,
    const Seed256& prf_seed1,
    AlignedFpBuffer&& packed_data_fp,
    bool prefer_cuda) {
    ARCHZKP_CHECK(!layout0.is_ext && !layout1.is_ext);
    ARCHZKP_CHECK(packed_data_fp.size() == layout0.m_rows * layout0.k_data &&
                  packed_data_fp.size() == layout1.m_rows * layout1.k_data);
    return commit_fp_dual_impl(layout0, prf_seed0, layout1, prf_seed1,
                               std::make_shared<AlignedFpBuffer>(std::move(packed_data_fp)), {}, prefer_cuda);
}

std::pair<JointMasterTree, JointMasterTree> JointMasterTree::commit_fp_compact_pair(
    const JointMatrixLayout& layout0, const Seed256& prf_seed0,
    const JointMatrixLayout& layout1, const Seed256& prf_seed1,
    std::shared_ptr<const CompactFpRowSource> source, bool prefer_cuda) {
    ARCHZKP_CHECK(!layout0.is_ext && !layout1.is_ext && source);
    ARCHZKP_CHECK(layout0.m_rows == source->m_rows() && layout0.k_data == source->k_data() &&
                  layout1.m_rows == source->m_rows() && layout1.k_data == source->k_data());
    return commit_fp_dual_impl(layout0, prf_seed0, layout1, prf_seed1, {}, std::move(source), prefer_cuda);
}

std::pair<JointMasterTree, JointMasterTree> JointMasterTree::commit_fp_dual_impl(
    const JointMatrixLayout& layout0, const Seed256& prf_seed0,
    const JointMatrixLayout& layout1, const Seed256& prf_seed1,
    std::shared_ptr<AlignedFpBuffer> shared_data,
    std::shared_ptr<const CompactFpRowSource> compact_source, bool prefer_cuda) {
#if defined(ARCHZKP_CUDA_ENABLED)
    const bool same_shape =
        !layout0.has_periodic_mask && !layout1.has_periodic_mask &&
        layout0.m_rows == layout1.m_rows && layout0.k_data == layout1.k_data &&
        layout0.k_msg == layout1.k_msg && layout0.rate_inv == layout1.rate_inv &&
        layout0.n_code == layout1.n_code &&
        layout0.n_code >= 256ULL && layout0.k_msg >= 2ULL && layout0.k_data > 0ULL;
    const uint64_t total_msg_elems = layout0.m_rows * layout0.k_msg;
    const bool resident_input = compact_source && compact_source->has_device_segments();
    if (prefer_cuda && same_shape && (resident_input || total_msg_elems > (1ULL << 18)) && is_cuda_available()) {
        const auto data = shared_data ? std::span<const Fp>(shared_data->span()) : std::span<const Fp>{};
        cuda::GpuCommitResult res0, res1;
        if (cuda::cuda_commit_master_tree_dual_fp(
                layout0, prf_seed0, layout1, prf_seed1, data,
                /*allow_gpu_resident_tree=*/true, res0, res1,
                /*allow_gpu_resident_data=*/!compact_source, nullptr, compact_source.get())) {
            auto adopt_tree = [&](const JointMatrixLayout& layout, const Seed256& seed, cuda::GpuCommitResult& res) {
                JointMasterTree tree;
                tree.layout_ = layout;
                tree.prf_seed_ = seed;
                tree.prefer_cuda_ = prefer_cuda;
                tree.data_fp_aligned_ = shared_data;
                tree.compact_source_ = compact_source;
                tree.root_ = res.root;
                tree.tree_nodes_ = std::move(res.host_tree_nodes);
                if (!res.host_tree_nodes_aligned.empty()) {
                    tree.tree_nodes_aligned_ =
                        std::make_shared<AlignedDigestBuffer>(std::move(res.host_tree_nodes_aligned));
                }
                tree.gpu_tree_nodes_ = std::move(res.gpu_tree_nodes);
                tree.gpu_tree_is_half_ = res.gpu_tree_is_half;
                tree.host_merkle_tiles_ = std::move(res.host_merkle_tiles);
                tree.gpu_data_ = std::move(res.gpu_data);
                return tree;
            };
            auto t0 = adopt_tree(layout0, prf_seed0, res0);
            auto t1 = adopt_tree(layout1, prf_seed1, res1);

            if (layout0.has_static_ood_anchor && layout1.has_static_ood_anchor) {
                const uint64_t active_max = layout0.k_data + std::max(layout0.b_tail, layout1.b_tail);
                if ((resident_input || layout0.m_rows * active_max >= 16384ULL) &&
                    cuda::cuda_query_free_vram_bytes() >= (512ULL << 20)) {
                    const ExtField z0 = derive_static_ood_point(layout0, t0.root_);
                    const ExtField z1 = derive_static_ood_point(layout1, t1.root_);
                    t0.static_ood_evals_.resize(static_cast<size_t>(layout0.m_rows));
                    t1.static_ood_evals_.resize(static_cast<size_t>(layout1.m_rows));
                    cuda::cuda_eval_rows_fp_at_ext_dual(
                        t0.prf_seed_, layout0.tree_id, layout0.b_tail, z0, t0.static_ood_evals_,
                        t1.prf_seed_, layout1.tree_id, layout1.b_tail, z1, t1.static_ood_evals_,
                        data, layout0.m_rows, layout0.k_data, t0.device_data_fp(), compact_source.get(),
                        layout0.k_msg, layout1.k_msg);
                } else {
                    t0.compute_static_ood_anchor();
                    t1.compute_static_ood_anchor();
                }
            } else {
                if (layout0.has_static_ood_anchor) t0.compute_static_ood_anchor();
                if (layout1.has_static_ood_anchor) t1.compute_static_ood_anchor();
            }
            return {std::move(t0), std::move(t1)};
        }
    }
#endif

    if (compact_source) {
        auto t0 = commit_fp_compact(layout0, prf_seed0, compact_source, prefer_cuda);
        auto t1 = commit_fp_compact(layout1, prf_seed1, std::move(compact_source), prefer_cuda);
        return {std::move(t0), std::move(t1)};
    }
    JointMasterTree t0 = commit_fp_shared(layout0, prf_seed0, shared_data, nullptr, prefer_cuda);
    JointMasterTree t1 = commit_fp_shared(layout1, prf_seed1, shared_data, t0.gpu_data_shared(), prefer_cuda);
    return {std::move(t0), std::move(t1)};
}

JointMasterTree JointMasterTree::commit_fp(const JointMatrixLayout& layout,
                                           const Seed256& prf_seed,
                                           std::span<const std::span<const Fp>> table_datas,
                                           bool prefer_cuda) {
    ARCHZKP_CHECK(!layout.is_ext);
    ARCHZKP_CHECK(table_datas.size() == layout.tables.size());

    const size_t m_rows = static_cast<size_t>(layout.m_rows);
    const size_t k_data = static_cast<size_t>(layout.k_data);
    const size_t total_elems = m_rows * k_data;

    auto pack_into = [&](Fp* dst_base) {
        for (size_t i = 0; i < layout.tables.size(); ++i) {
            const auto& e = layout.tables[i];
            ARCHZKP_CHECK(table_datas[i].size() == e.num_elems);
            if (e.num_elems <= layout.k_data) {
                Fp* dst = dst_base + static_cast<size_t>(e.row_start) * k_data +
                          static_cast<size_t>(e.col_start);
                std::memcpy(dst, table_datas[i].data(), static_cast<size_t>(e.num_elems) * sizeof(Fp));
            } else {
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (e.num_rows >= 4)
#endif
                for (int64_t r = 0; r < static_cast<int64_t>(e.num_rows); ++r) {
                    Fp* dst = dst_base + static_cast<size_t>(e.row_start + static_cast<uint64_t>(r)) * k_data;
                    const Fp* src = table_datas[i].data() + static_cast<size_t>(static_cast<uint64_t>(r) * layout.k_data);
                    std::memcpy(dst, src, k_data * sizeof(Fp));
                }
            }
        }
    };

    if (total_elems * sizeof(Fp) >= (1ULL << 20)) {
        AlignedFpBuffer buf(total_elems, /*zero_init_parallel=*/true);
        pack_into(buf.data());
        return commit_fp_owned(layout, prf_seed, std::move(buf), prefer_cuda);
    }

    std::vector<Fp> vec(total_elems, Fp::zero());
    pack_into(vec.data());
    return commit_fp_owned(layout, prf_seed, std::move(vec), prefer_cuda);
}

void JointMasterTree::finish_commit_ext() {
    const bool prof_on = archzkp_profile_enabled();
    std::chrono::steady_clock::time_point prof_t0{}, prof_t_pm1{}, prof_t_core1{};
    if (prof_on) prof_t0 = std::chrono::steady_clock::now();
    const auto& layout = layout_;
    const auto& prf_seed = prf_seed_;
    const bool prefer_cuda = prefer_cuda_;
    const PrfDeriver prf(prf_seed);

    const size_t m_rows = static_cast<size_t>(layout.m_rows);
    const size_t k_msg = static_cast<size_t>(layout.k_msg);
    const size_t k_data = static_cast<size_t>(layout.k_data);
    const size_t b_tail = static_cast<size_t>(layout.b_tail);
    const size_t k_poly = static_cast<size_t>(layout.k_poly);
    const size_t n_code = static_cast<size_t>(layout.n_code);
    const auto dext = data_ext();
    ARCHZKP_CHECK(dext.size() == m_rows * k_data);

    if (layout.has_periodic_mask) {
        const size_t k_zk = static_cast<size_t>(layout.k_zk);
        const size_t n_zk = static_cast<size_t>(layout.n_zk_code);
        periodic_mask_coeffs_.resize(k_zk);
        const uint32_t stream_id = 0x80000000U | layout.tree_id;
#if defined(ARCHZKP_CUDA_ENABLED)
        if (prefer_cuda && k_zk >= 4096 && is_cuda_available() &&
            cuda::cuda_query_free_vram_bytes() >= (512ULL << 20)) {
            cuda::cuda_fill_ext_stream_blinders(prf_seed, stream_id, 0ULL, periodic_mask_coeffs_);
        } else
#endif
        {
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (k_zk >= 256)
#endif
            for (int64_t i = 0; i < static_cast<int64_t>(k_zk); ++i) {
                periodic_mask_coeffs_[static_cast<size_t>(i)] =
                    prf.derive_ext_blinder(stream_id, static_cast<uint64_t>(i));
            }
        }
        periodic_mask_cw_.resize(n_zk);
        rs_encode_rows_ext_vram_safe(periodic_mask_coeffs_, 1, k_zk, layout.rate_inv,
                                     periodic_mask_cw_, prefer_cuda);
    }
    if (prof_on) prof_t_pm1 = std::chrono::steady_clock::now();

    bool will_try_gpu = false;
#if defined(ARCHZKP_CUDA_ENABLED)
    will_try_gpu = prefer_cuda && n_code >= 256 && k_msg >= 2 && is_cuda_available();
#endif
    const uint64_t total_msg_elems = static_cast<uint64_t>(m_rows) * static_cast<uint64_t>(k_poly);
    const bool cache_coeffs =
        (!will_try_gpu || total_msg_elems <= (1ULL << 18)) && (total_msg_elems * 3ULL <= kMaxCachedCoeffsElems);
    if (cache_coeffs) {
        coeffs_ext_.resize(m_rows * k_poly);
    }
    const bool cache_cw =
        !will_try_gpu && (static_cast<uint64_t>(m_rows) * static_cast<uint64_t>(n_code) * 3ULL <= kMaxCachedCodewordElems);
    if (cache_cw) {
        codeword_ext_.resize(m_rows * n_code);
    }

    // Wave-4 100% in-VRAM zero-bounce GPU BLAKE3 commit + HBM3-resident data/Merkle fast path
#if defined(ARCHZKP_CUDA_ENABLED)
    if (prefer_cuda && n_code >= 256 && k_msg >= 2 && is_cuda_available()) {
        cuda::GpuCommitResult gpu_res;
        if (cuda::cuda_commit_master_tree_ext(
                layout, prf_seed, dext, periodic_mask_cw_,
                cache_coeffs ? std::span<ExtField>(coeffs_ext_) : std::span<ExtField>{},
                cache_cw ? std::span<ExtField>(codeword_ext_) : std::span<ExtField>{},
                /*allow_gpu_resident_tree=*/true, gpu_res, /*allow_gpu_resident_data=*/true)) {
            root_ = gpu_res.root;
            tree_nodes_ = std::move(gpu_res.host_tree_nodes);
            if (!gpu_res.host_tree_nodes_aligned.empty()) {
                tree_nodes_aligned_ = std::make_shared<AlignedDigestBuffer>(std::move(gpu_res.host_tree_nodes_aligned));
            }
            gpu_tree_nodes_ = std::move(gpu_res.gpu_tree_nodes);
            gpu_tree_is_half_ = gpu_res.gpu_tree_is_half;
            host_merkle_tiles_ = std::move(gpu_res.host_merkle_tiles);
            gpu_data_ = std::move(gpu_res.gpu_data);
            if (prof_on) prof_t_core1 = std::chrono::steady_clock::now();
            if (layout.has_static_ood_anchor) {
                compute_static_ood_anchor();
            }
            if (prof_on) {
                const auto prof_t_end = std::chrono::steady_clock::now();
                const double periodic_ms = std::chrono::duration<double, std::milli>(prof_t_pm1 - prof_t0).count();
                const double core_ms = std::chrono::duration<double, std::milli>(prof_t_core1 - prof_t_pm1).count();
                const double ood_ms = std::chrono::duration<double, std::milli>(prof_t_end - prof_t_core1).count();
                const double total_ms = std::chrono::duration<double, std::milli>(prof_t_end - prof_t0).count();
                std::fprintf(stderr,
                             "[ARCHZKP_PROFILE] commit_tree type=ext path=gpu tree_id=%u m_rows=%zu k_data=%zu "
                             "n_code=%zu rate_inv=%u compact=0 periodic_ms=%.3f core_ms=%.3f "
                             "static_ood_ms=%.3f ntt_merkle_total=%.3f\n",
                             layout.tree_id, m_rows, k_data, n_code, layout.rate_inv,
                             periodic_ms, core_ms, ood_ms, total_ms);
            }
            return;
        }
    }
#endif

    std::vector<Salt128> salts(n_code);
#if defined(ARCHZKP_CUDA_ENABLED)
    if (prefer_cuda && n_code >= 4096 && is_cuda_available() &&
        cuda::cuda_query_free_vram_bytes() >= (512ULL << 20)) {
        cuda::cuda_fill_column_salts(prf_seed, layout.tree_id, 0ULL, salts);
    } else
#endif
    {
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (n_code >= 1024)
#endif
        for (int64_t col = 0; col < static_cast<int64_t>(n_code); ++col) {
            salts[static_cast<size_t>(col)] = prf.derive_column_salt(layout.tree_id, static_cast<uint64_t>(col));
        }
    }

    uint64_t chunk_budget = kStreamChunkBytes;
#if defined(ARCHZKP_CUDA_ENABLED)
    if (prefer_cuda && is_cuda_available() &&
        static_cast<uint64_t>(cuda::cuda_query_free_vram_bytes()) >= (16ULL << 30)) {
        chunk_budget = 2ULL << 30;
    }
#endif
    const auto chunks =
        compute_stream_chunks(layout.m_rows, layout.n_code, /*is_ext=*/true, layout.has_periodic_mask, chunk_budget);
    std::vector<Digest256> leaves(n_code);
    const bool use_cuda_hash =
#if defined(ARCHZKP_CUDA_ENABLED)
        (prefer_cuda && n_code >= 256 && is_cuda_available() &&
         can_use_cuda_master_leaf_hash(layout, chunks, sizeof(ExtField)));
#else
        false;
#endif

#if defined(ARCHZKP_CUDA_ENABLED)
    cuda::CudaMasterLeafHasher cuda_hasher;
#endif
    std::vector<uint32_t> cpu_state_cv;
    uint64_t cpu_bytes_hashed = 0ULL;
    if (!use_cuda_hash && chunks.size() > 1) {
        const uint64_t total_leaf_bytes = (layout.has_periodic_mask ? 88ULL : 64ULL) + layout.m_rows * 24ULL;
        const uint32_t state_slots = compute_blake3_state_slots_host(total_leaf_bytes);
        cpu_state_cv.resize(static_cast<size_t>(state_slots) * n_code * 8ULL);
    }

    const uint32_t flags = (layout.is_ext ? 1U : 0U) | (layout.has_periodic_mask ? 2U : 0U);
    const uint64_t zk_mask = layout.has_periodic_mask ? (layout.n_zk_code - 1ULL) : 0ULL;

    size_t max_cr_ext = 0;
    for (const auto& ch : chunks) {
        if (static_cast<size_t>(ch.chunk_rows) > max_cr_ext) max_cr_ext = static_cast<size_t>(ch.chunk_rows);
    }
    std::vector<ExtField> chunk_coeffs_buf(max_cr_ext * k_poly);
    std::vector<ExtField> chunk_cw_buf(max_cr_ext * n_code);

    for (const auto& ch : chunks) {
        const size_t cr = static_cast<size_t>(ch.chunk_rows);
        std::span<ExtField> chunk_coeffs(chunk_coeffs_buf.data(), cr * k_poly);
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (cr >= 4)
#endif
        for (int64_t i = 0; i < static_cast<int64_t>(cr); ++i) {
            const uint64_t r = ch.row_start + static_cast<uint64_t>(i);
            ExtField* dst_row = chunk_coeffs.data() + static_cast<size_t>(i) * k_poly;
            std::memcpy(dst_row, dext.data() + static_cast<size_t>(r) * k_data, k_data * sizeof(ExtField));
            if (k_data < k_msg) {
                std::fill(dst_row + k_data, dst_row + k_msg, ExtField::zero());
            }
        }

        if (b_tail > 0) {
#if defined(ARCHZKP_CUDA_ENABLED)
            if (prefer_cuda && static_cast<uint64_t>(cr) * static_cast<uint64_t>(b_tail) >= 2048ULL &&
                is_cuda_available() && cuda::cuda_query_free_vram_bytes() >= (512ULL << 20)) {
                cuda::cuda_fill_ext_blinders(
                    prf_seed, layout.tree_id, ch.row_start, ch.chunk_rows, layout.b_tail, layout.k_poly,
                    std::span<ExtField>(chunk_coeffs.data() + k_msg, chunk_coeffs.size() - k_msg));
            } else
#endif
            {
                const uint64_t total_bl = static_cast<uint64_t>(cr) * static_cast<uint64_t>(b_tail);
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (total_bl >= 512ULL)
#endif
                for (int64_t idx = 0; idx < static_cast<int64_t>(total_bl); ++idx) {
                    const uint64_t i = static_cast<uint64_t>(idx) / static_cast<uint64_t>(b_tail);
                    const uint64_t j = static_cast<uint64_t>(idx) - i * static_cast<uint64_t>(b_tail);
                    chunk_coeffs[static_cast<size_t>(i) * k_poly + k_msg + static_cast<size_t>(j)] =
                        derive_ext_row_blinder(prf_seed, layout.tree_id, ch.row_start + i, j);
                }
            }
        }

        if (cache_coeffs) {
            std::memcpy(coeffs_ext_.data() + static_cast<size_t>(ch.row_start) * k_poly,
                        chunk_coeffs.data(), chunk_coeffs.size() * sizeof(ExtField));
        }

        std::span<ExtField> chunk_cw(chunk_cw_buf.data(), cr * n_code);
        if (b_tail == 0) {
            rs_encode_rows_ext_vram_safe(chunk_coeffs, cr, k_msg, layout.rate_inv, chunk_cw, prefer_cuda);
        } else {
            rs_encode_rows_folded_cpu<ExtField>(chunk_coeffs, cr, k_msg, b_tail, layout.rate_inv, chunk_cw);
        }
        if (cache_cw) {
            std::memcpy(codeword_ext_.data() + static_cast<size_t>(ch.row_start) * n_code,
                        chunk_cw.data(), chunk_cw.size() * sizeof(ExtField));
        }

#if defined(ARCHZKP_CUDA_ENABLED)
        if (use_cuda_hash) {
            cuda_hasher.hash_chunk_ext(layout, ch.chunk_rows, ch.is_first, ch.is_last,
                                       chunk_cw, periodic_mask_cw_, salts, leaves);
        } else
#endif
        {
            const uint64_t chunk_bytes =
                (ch.is_first ? (layout.has_periodic_mask ? 88ULL : 64ULL) : 0ULL) + ch.chunk_rows * 24ULL;
            static constexpr uint8_t kHdr[8] = {0x00, 'A', 'Z', 'K', 'P', 'L', 'F', '2'};
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (n_code >= 512)
#endif
            for (int64_t col = 0; col < static_cast<int64_t>(n_code); ++col) {
                const size_t ucol = static_cast<size_t>(col);
                HostStreamBlake3 st;
                if (ch.is_first) {
                    st.init();
                    st.update_bytes(kHdr, 8);
                    st.update_u32_le(layout.tree_id);
                    st.update_u32_le(flags);
                    st.update_u64_le(layout.m_rows);
                    st.update_u64_le(layout.k_msg);
                    st.update_u64_le(layout.n_code);
                    st.update_u64_le(static_cast<uint64_t>(col));
                    st.update_bytes(salts[ucol].data(), 16);
                    if (layout.has_periodic_mask) {
                        const ExtField& pm = periodic_mask_cw_[static_cast<size_t>(static_cast<uint64_t>(col) & zk_mask)];
                        st.update_u64_le(pm.c0.v);
                        st.update_u64_le(pm.c1.v);
                        st.update_u64_le(pm.c2.v);
                    }
                } else {
                    st.init_from_state(cpu_state_cv.data(), layout.n_code, static_cast<uint64_t>(col), cpu_bytes_hashed);
                }
                for (size_t i = 0; i < cr; ++i) {
                    const ExtField& e = chunk_cw[i * n_code + ucol];
                    st.update_u64_le(e.c0.v);
                    st.update_u64_le(e.c1.v);
                    st.update_u64_le(e.c2.v);
                }
                if (ch.is_last) {
                    leaves[ucol] = st.finalize_256();
                } else {
                    st.flush_nonfinal(cpu_state_cv.data(), layout.n_code, static_cast<uint64_t>(col));
                }
            }
            cpu_bytes_hashed += chunk_bytes;
        }
    }

    build_merkle_tree_vram_safe(leaves, tree_nodes_, prefer_cuda);
    root_ = tree_nodes_[1];
    if (prof_on) prof_t_core1 = std::chrono::steady_clock::now();
    if (layout.has_static_ood_anchor) {
        compute_static_ood_anchor();
    }
    if (prof_on) {
        const auto prof_t_end = std::chrono::steady_clock::now();
        const double periodic_ms = std::chrono::duration<double, std::milli>(prof_t_pm1 - prof_t0).count();
        const double core_ms = std::chrono::duration<double, std::milli>(prof_t_core1 - prof_t_pm1).count();
        const double ood_ms = std::chrono::duration<double, std::milli>(prof_t_end - prof_t_core1).count();
        const double total_ms = std::chrono::duration<double, std::milli>(prof_t_end - prof_t0).count();
        std::fprintf(stderr,
                     "[ARCHZKP_PROFILE] commit_tree type=ext path=cpu tree_id=%u m_rows=%zu k_data=%zu "
                     "n_code=%zu rate_inv=%u compact=0 periodic_ms=%.3f core_ms=%.3f "
                     "static_ood_ms=%.3f ntt_merkle_total=%.3f\n",
                     layout.tree_id, m_rows, k_data, n_code, layout.rate_inv,
                     periodic_ms, core_ms, ood_ms, total_ms);
    }
}

JointMasterTree JointMasterTree::commit_ext_owned(const JointMatrixLayout& layout,
                                                  const Seed256& prf_seed,
                                                  std::vector<ExtField>&& packed_data_ext,
                                                  bool prefer_cuda) {
    ARCHZKP_CHECK(layout.is_ext);
    const size_t expected = static_cast<size_t>(layout.m_rows) * static_cast<size_t>(layout.k_data);
    ARCHZKP_CHECK(packed_data_ext.size() == expected);

    JointMasterTree tree;
    tree.layout_ = layout;
    tree.prf_seed_ = prf_seed;
    tree.prefer_cuda_ = prefer_cuda;
    tree.data_ext_ = std::move(packed_data_ext);
    tree.finish_commit_ext();
    return tree;
}

JointMasterTree JointMasterTree::commit_ext_owned(const JointMatrixLayout& layout,
                                                  const Seed256& prf_seed,
                                                  AlignedExtBuffer&& packed_data_ext,
                                                  bool prefer_cuda) {
    ARCHZKP_CHECK(layout.is_ext);
    const size_t expected = static_cast<size_t>(layout.m_rows) * static_cast<size_t>(layout.k_data);
    ARCHZKP_CHECK(packed_data_ext.size() == expected);

    JointMasterTree tree;
    tree.layout_ = layout;
    tree.prf_seed_ = prf_seed;
    tree.prefer_cuda_ = prefer_cuda;
    tree.data_ext_aligned_ = std::make_shared<AlignedExtBuffer>(std::move(packed_data_ext));
    tree.finish_commit_ext();
    return tree;
}

JointMasterTree JointMasterTree::commit_ext(const JointMatrixLayout& layout,
                                            const Seed256& prf_seed,
                                            std::span<const std::span<const ExtField>> table_datas,
                                            bool prefer_cuda) {
    ARCHZKP_CHECK(layout.is_ext);
    ARCHZKP_CHECK(table_datas.size() == layout.tables.size());

    const size_t m_rows = static_cast<size_t>(layout.m_rows);
    const size_t k_data = static_cast<size_t>(layout.k_data);
    const size_t total_elems = m_rows * k_data;

    auto pack_into = [&](ExtField* dst_base) {
        for (size_t i = 0; i < layout.tables.size(); ++i) {
            const auto& e = layout.tables[i];
            ARCHZKP_CHECK(table_datas[i].size() == e.num_elems);
            if (e.num_elems <= layout.k_data) {
                ExtField* dst = dst_base + static_cast<size_t>(e.row_start) * k_data +
                                static_cast<size_t>(e.col_start);
                std::memcpy(dst, table_datas[i].data(), static_cast<size_t>(e.num_elems) * sizeof(ExtField));
            } else {
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (e.num_rows >= 4)
#endif
                for (int64_t r = 0; r < static_cast<int64_t>(e.num_rows); ++r) {
                    ExtField* dst = dst_base + static_cast<size_t>(e.row_start + static_cast<uint64_t>(r)) * k_data;
                    const ExtField* src =
                        table_datas[i].data() + static_cast<size_t>(static_cast<uint64_t>(r) * layout.k_data);
                    std::memcpy(dst, src, k_data * sizeof(ExtField));
                }
            }
        }
    };

    if (total_elems * sizeof(ExtField) >= (1ULL << 20)) {
        AlignedExtBuffer buf(total_elems, /*zero_init_parallel=*/true);
        pack_into(buf.data());
        return commit_ext_owned(layout, prf_seed, std::move(buf), prefer_cuda);
    }

    std::vector<ExtField> vec(total_elems, ExtField::zero());
    pack_into(vec.data());
    return commit_ext_owned(layout, prf_seed, std::move(vec), prefer_cuda);
}

namespace {

using detail::HostMerkleTiles;

// Hash one tile with the same parent function as the full heap. Small SIMD batches
// let the caller parallelize over tiles without spawning teams for each level.
void build_merkle_tile(std::span<const Digest256> leaves, size_t stop_level,
                       std::vector<Digest256>& nodes) {
    constexpr size_t kBatch = 256;
    std::array<Digest256, kBatch> left, right;
    const size_t bottom = leaves.size() / 2;
    for (size_t level = bottom; level >= stop_level; level >>= 1U) {
        const Digest256* children = level == bottom ? leaves.data() : nodes.data() + 2 * level;
        for (size_t i = 0; i < level; i += kBatch) {
            const size_t count = std::min(kBatch, level - i);
            for (size_t j = 0; j < count; ++j) {
                left[j] = children[2 * (i + j)];
                right[j] = children[2 * (i + j) + 1];
            }
            blake3_merkle_nodes_batch(left.data(), right.data(), nodes.data() + level + i, count);
        }
    }
}

#if defined(ARCHZKP_CUDA_ENABLED)
std::vector<Digest256> tiled_merkle_cap(std::span<const Digest256> leaves,
                                       std::span<const Digest256> upper, uint32_t cap_depth) {
    constexpr size_t kTileLeaves = HostMerkleTiles::kTileLeaves;
    const size_t cap_size = size_t(1) << cap_depth;
    const size_t tile_count = leaves.size() / kTileLeaves;
    if (cap_size <= tile_count) {
        const auto* cap = upper.data() + cap_size;
        return std::vector<Digest256>(cap, cap + cap_size);
    }
    if (cap_size == leaves.size()) {
        return std::vector<Digest256>(leaves.begin(), leaves.end());
    }

    const size_t cap_per_tile = cap_size / tile_count;
    std::vector<Digest256> cap(cap_size);
#if defined(_OPENMP)
#pragma omp parallel
#endif
    {
        std::vector<Digest256> nodes(kTileLeaves);
#if defined(_OPENMP)
#pragma omp for schedule(static)
#endif
        for (int64_t t = 0; t < static_cast<int64_t>(tile_count); ++t) {
            const size_t tile = static_cast<size_t>(t);
            build_merkle_tile(leaves.subspan(tile * kTileLeaves, kTileLeaves), cap_per_tile, nodes);
            std::copy_n(nodes.data() + cap_per_tile, cap_per_tile, cap.data() + tile * cap_per_tile);
        }
    }
    return cap;
}

#endif

template <typename ReadTile>
std::optional<CapMerkleOpening> read_tiled_merkle_opening(
    size_t leaf_count, size_t tile_leaves, std::span<const Digest256> upper,
    uint32_t requested_cap_depth, std::span<const uint64_t> col_indices, std::span<const Salt128> salts,
    std::span<Digest256> queried_leaves, bool needs_read_buffer, ReadTile&& read_tile) {
    CapMerkleOpening op;
    op.tree_depth = log2_exact_u64(leaf_count);
    op.cap_depth = CapMerkleOpening::effective_cap_depth(op.tree_depth, requested_cap_depth);
    op.col_salts.assign(salts.begin(), salts.end());
    const size_t cap_size = size_t{1} << op.cap_depth;
    const size_t steps = op.tree_depth - op.cap_depth;
    const size_t lower_steps = std::min<size_t>(steps, log2_exact_u64(tile_leaves));
    const bool cap_from_tiles = cap_size > upper.size() / 2;
    if (cap_from_tiles) {
        op.cap_nodes.resize(cap_size);
    } else {
        const auto cap = upper.subspan(cap_size, cap_size);
        op.cap_nodes.assign(cap.begin(), cap.end());
        if (steps == 0) {
            for (size_t i = 0; i < queried_leaves.size(); ++i) queried_leaves[i] = cap[col_indices[i]];
            return op;
        }
    }
    op.sibling_hashes.resize(col_indices.size() * steps);

    // Group queries by tile while preserving their order in the serialized paths.
    std::vector<std::pair<size_t, size_t>> queries;
    queries.reserve(col_indices.size());
    for (size_t i = 0; i < col_indices.size(); ++i) {
        const size_t pos = static_cast<size_t>(col_indices[i]);
        queries.emplace_back(pos / tile_leaves, i);
        size_t idx = (leaf_count + pos) >> lower_steps;
        for (size_t step = lower_steps; step < steps; ++step) {
            op.sibling_hashes[i * steps + step] = upper[idx ^ 1U];
            idx >>= 1U;
        }
    }
    std::sort(queries.begin(), queries.end());
    struct TileQueries {
        size_t tile;
        size_t first;
        size_t end;
    };
    const size_t tile_count = leaf_count / tile_leaves;
    std::vector<TileQueries> groups;
    if (cap_from_tiles) {
        groups.resize(tile_count);
        for (size_t tile = 0; tile < tile_count; ++tile) groups[tile] = {tile, 0, 0};
    }
    for (size_t first = 0; first < queries.size();) {
        const size_t tile = queries[first].first;
        size_t end = first + 1;
        while (end < queries.size() && queries[end].first == tile) ++end;
        if (cap_from_tiles) groups[tile] = {tile, first, end};
        else groups.push_back({tile, first, end});
        first = end;
    }
    if (groups.empty()) return op;

    const size_t cap_per_tile = cap_from_tiles ? cap_size / tile_count : tile_leaves;
    const size_t stop_level = std::min(cap_per_tile,
                                       lower_steps > 1 ? tile_leaves >> (lower_steps - 1) : tile_leaves);
    bool read_ok = true;
#if defined(_OPENMP)
    const int workers = static_cast<int>(std::min<size_t>(groups.size(), omp_get_max_threads()));
#pragma omp parallel num_threads(workers) reduction(&& : read_ok)
#endif
    {
        std::vector<Digest256> buffer(needs_read_buffer ? tile_leaves : 0);
        std::vector<Digest256> nodes(stop_level < tile_leaves ? tile_leaves : 0);
#if defined(_OPENMP)
#pragma omp for schedule(static)
#endif
        for (int64_t g = 0; g < static_cast<int64_t>(groups.size()); ++g) {
            const auto [tile, first, end] = groups[static_cast<size_t>(g)];
            const auto leaves = read_tile(tile, std::span<Digest256>(buffer));
            if (leaves.empty()) {
                read_ok = false;
                continue;
            }
            if (stop_level < tile_leaves) build_merkle_tile(leaves, stop_level, nodes);
            if (cap_from_tiles) {
                const Digest256* cap = cap_per_tile == tile_leaves ? leaves.data() : nodes.data() + cap_per_tile;
                std::copy_n(cap, cap_per_tile, op.cap_nodes.data() + tile * cap_per_tile);
            }
            for (size_t j = first; j < end; ++j) {
                const size_t i = queries[j].second;
                const size_t pos = static_cast<size_t>(col_indices[i]) % tile_leaves;
                if (!queried_leaves.empty()) queried_leaves[i] = leaves[pos];
                if (lower_steps == 0) continue;
                op.sibling_hashes[i * steps] = leaves[pos ^ 1U];
                size_t idx = (tile_leaves + pos) >> 1U;
                for (size_t step = 1; step < lower_steps; ++step) {
                    op.sibling_hashes[i * steps + step] = nodes[idx ^ 1U];
                    idx >>= 1U;
                }
            }
        }
    }
    if (!read_ok) return std::nullopt;
    return op;
}

std::FILE* open_b0_spool() {
#if defined(__linux__)
    if (const char* dir = std::getenv("TMPDIR"); dir != nullptr && *dir != '\0') {
        std::string path = std::string(dir) + "/archzkp-b0-XXXXXX";
        const int fd = mkstemp(path.data());
        if (fd < 0) return nullptr;
        if (unlink(path.c_str()) != 0) {
            close(fd);
            return nullptr;
        }
        auto* file = fdopen(fd, "w+b");
        if (!file) close(fd);
        return file;
    }
#endif
    return std::tmpfile();
}

SpooledB0Merkle::SpooledB0Merkle(uint32_t tree_tag, std::span<const ExtField> b0, uint64_t k_msg,
                                 std::span<const ExtField> b1_cw, uint32_t rate_inv, const PrfDeriver& prf)
    : file_(open_b0_spool(), std::fclose), k_msg_(static_cast<size_t>(k_msg)), rate_inv_(rate_inv),
      tile_leaves_(std::min(k_msg_ * rate_inv_, std::max<size_t>(HostMerkleTiles::kTileLeaves, rate_inv_))),
      coset_tile_(tile_leaves_ / rate_inv_) {
    ARCHZKP_CHECK(is_pow2_u64(k_msg) && b0.size() >= k_msg_ && b0.size() - k_msg_ <= k_msg_);
    if (!file_) throw std::runtime_error("Cannot open temporary file for host b0 Merkle leaves");
    const size_t b_tail = b0.size() - k_msg_;
    const size_t n_code = k_msg_ * rate_inv_;
    const uint32_t num_rows = b1_cw.empty() ? 1U : 2U;
    const Fp omega_r = primitive_root_of_unity(log2_exact_u64(rate_inv_));
    {
        std::vector<ExtField> row(k_msg_);
        std::vector<Digest256> hashes(std::min<size_t>(k_msg_, 1ULL << 19));
        Fp tail_shift = Fp::one();
        for (uint32_t c = 0; c < rate_inv_; ++c) {
            const Fp step = ntt_domain_point(n_code, c);
            if (c == 0) {
                for (size_t i = 0; i < b_tail; ++i) {
                    row[i] = b0[i] + b0[k_msg_ + i];
                }
                if (b_tail < k_msg_) {
                    std::copy(b0.begin() + static_cast<ptrdiff_t>(b_tail),
                              b0.begin() + static_cast<ptrdiff_t>(k_msg_),
                              row.begin() + static_cast<ptrdiff_t>(b_tail));
                }
            } else {
                const size_t blocks = (k_msg_ + hashes.size() - 1) / hashes.size();
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (blocks > 1)
#endif
                for (int64_t j = 0; j < static_cast<int64_t>(blocks); ++j) {
                    const size_t start = static_cast<size_t>(j) * hashes.size();
                    const size_t end = std::min(k_msg_, start + hashes.size());
                    Fp power = step.pow(start);
                    for (size_t i = start; i < end; ++i) {
                        const ExtField coeff = (i < b_tail) ? (b0[i] + b0[k_msg_ + i] * tail_shift) : b0[i];
                        row[i] = coeff * power;
                        power *= step;
                    }
                }
            }
            tail_shift *= omega_r;
            ntt_forward_ext(row, /*prefer_cuda=*/false);
            for (size_t start = 0; start < k_msg_; start += hashes.size()) {
                const size_t count = std::min(k_msg_ - start, hashes.size());
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (count >= 512)
#endif
                for (int64_t i = 0; i < static_cast<int64_t>(count); ++i) {
                    const size_t q = start + static_cast<size_t>(i);
                    const uint64_t col = q * rate_inv_ + c;
                    std::array<ExtField, 2> values{row[q], ExtField::zero()};
                    if (!b1_cw.empty()) values[1] = b1_cw[col & (b1_cw.size() - 1)];
                    hashes[static_cast<size_t>(i)] = hash_aux_tree_leaf_ext(
                        tree_tag, num_rows, n_code, col, prf.derive_column_salt(tree_tag, col),
                        std::span(values).first(num_rows));
                }
                if (std::fwrite(hashes.data(), sizeof(Digest256), count, file_.get()) != count) {
                    throw std::runtime_error("Cannot write host b0 Merkle leaves");
                }
            }
        }
    }

    std::vector<Digest256> roots(n_code / tile_leaves_);
    std::vector<Digest256> leaves(tile_leaves_), nodes(tile_leaves_);
    for (size_t tile = 0; tile < roots.size(); ++tile) {
        if (read_tile(tile, leaves).empty()) throw std::runtime_error("Cannot read host b0 Merkle leaves");
        build_merkle_tile(leaves, 1, nodes);
        roots[tile] = nodes[1];
    }
    build_merkle_tree_vram_safe(roots, upper_, /*prefer_cuda=*/false);
}

std::span<const Digest256> SpooledB0Merkle::read_tile(size_t tile, std::span<Digest256> leaves) const {
    std::lock_guard lock(read_mutex_);
    for (uint32_t c = 0; c < rate_inv_; ++c) {
        const uint64_t offset = (c * k_msg_ + tile * coset_tile_.size()) * sizeof(Digest256);
#if defined(_WIN32)
        const int rc = _fseeki64(file_.get(), static_cast<int64_t>(offset), SEEK_SET);
#else
        const int rc = fseeko(file_.get(), static_cast<off_t>(offset), SEEK_SET);
#endif
        if (rc != 0 || std::fread(coset_tile_.data(), sizeof(Digest256), coset_tile_.size(), file_.get()) != coset_tile_.size()) {
            return {};
        }
        for (size_t q = 0; q < coset_tile_.size(); ++q) leaves[q * rate_inv_ + c] = coset_tile_[q];
    }
    return leaves;
}

CapMerkleOpening SpooledB0Merkle::open(uint32_t cap_depth, std::span<const uint64_t> columns,
                                       std::span<const Salt128> salts) const {
    auto opening = read_tiled_merkle_opening(k_msg_ * rate_inv_, tile_leaves_, upper_, cap_depth, columns, salts,
        {}, true, [this](size_t tile, std::span<Digest256> buffer) { return read_tile(tile, buffer); });
    if (!opening) throw std::runtime_error("Cannot open host b0 Merkle leaves");
    return std::move(*opening);
}

#if defined(ARCHZKP_CUDA_ENABLED)
CapMerkleOpening extract_tiled_merkle_opening(std::span<const Digest256> leaves,
                                             std::span<const Digest256> upper,
                                             uint32_t requested_cap_depth,
                                             std::span<const uint64_t> col_indices,
                                             std::span<const Salt128> salts) {
    constexpr size_t kTileLeaves = HostMerkleTiles::kTileLeaves;
    auto tile = [&](size_t index, std::span<Digest256>) {
        return leaves.subspan(index * kTileLeaves, kTileLeaves);
    };
    return read_tiled_merkle_opening(leaves.size(), kTileLeaves, upper, requested_cap_depth,
                                     col_indices, salts, {}, false, tile).value();
}
#endif

constexpr char kStaticMerkleCacheName[] = "static_merkle.cache";
constexpr size_t kStaticCachePage = 64ULL << 10;
constexpr size_t kStaticCacheIOChunk = 16ULL << 20;

struct StaticCacheShape {
    size_t leaves;
    size_t upper;
    size_t heap;

    size_t payload_bytes() const noexcept { return (leaves + upper + heap) * sizeof(Digest256); }
};

StaticCacheShape static_cache_shape(const JointMatrixLayout& layout, bool tiled) {
    ARCHZKP_CHECK(is_pow2_u64(layout.n_code) && layout.n_code <= SIZE_MAX / (2 * sizeof(Digest256)));
    const size_t n = static_cast<size_t>(layout.n_code);
    if (!tiled) return {0, 0, 2 * n};
    const size_t tiles = n / HostMerkleTiles::kTileLeaves;
    ARCHZKP_CHECK(tiles != 0);
    return {n, 2 * tiles, 0};
}

// Exact expected encoding comes from the public commitment and validated vault.
// No dimensions or offsets are taken from the cache file.
BinaryWriter static_cache_header(const JointMatrixLayout& layout, const ModelVaultHeader& vhdr,
                                 bool is_replica, std::span<const ExtField> ood, StaticCacheShape shape) {
    BinaryWriter w;
    w.write_fixed_magic("AZKPMRKL");
    w.write_u32_le(2U);
    w.write_u8(is_replica);
    w.write_u8(shape.leaves != 0);
    w.write_u64_le(shape.heap);
    w.write_u64_le(shape.leaves);
    w.write_u64_le(shape.upper);
    w.write_string(vhdr.tier_id);
    w.write_u8(static_cast<uint8_t>(vhdr.regime));
    w.write_u32_le(vhdr.pow_bits);
    w.write_u64_le(vhdr.max_queries + 1ULL);  // The setup/link opening also contributes to the tail.
    w.write_bytes(vhdr.root);
    w.write_u32_le(vhdr.cap_depth);
    w.write_u64_le(vhdr.cap_nodes.size());
    for (const auto& node : vhdr.cap_nodes) w.write_bytes(node);
    w.write_u64_le(ood.size());
    for (const auto& value : ood) write_ext_le(w, value);
    w.write_u32_le(layout.tree_id);
    w.write_u8(layout.is_ext);
    w.write_u8(layout.has_periodic_mask);
    w.write_u8(layout.has_static_ood_anchor);
    w.write_u8(layout.is_online_rate);
    w.write_u64_le(layout.m_rows);
    w.write_u64_le(layout.m_rows_pow2);
    w.write_u32_le(layout.log2_m_rows);
    w.write_u64_le(layout.k_data);
    w.write_u32_le(layout.log2_k_data);
    w.write_u64_le(layout.b_tail);
    w.write_u64_le(layout.k_msg);
    w.write_u32_le(layout.log2_k_msg);
    w.write_u64_le(layout.k_poly);
    w.write_u32_le(layout.rate_inv);
    w.write_u64_le(layout.n_code);
    w.write_u32_le(layout.tree_depth);
    w.write_u64_le(layout.k_zk);
    w.write_u64_le(layout.n_zk_code);
    w.write_u64_le(layout.tables.size());
    for (const auto& table : layout.tables) {
        w.write_u32_le(table.table_id);
        w.write_string(table.name);
        w.write_u64_le(table.shape.size());
        for (uint32_t dim : table.shape) w.write_u32_le(dim);
        w.write_u64_le(table.num_elems);
        w.write_u32_le(table.log2_elems);
        w.write_u64_le(table.row_start);
        w.write_u64_le(table.num_rows);
        w.write_u64_le(table.col_start);
    }
    return w;
}

Digest256 static_cache_mac(const Seed256& seed, std::span<const uint8_t> body) {
    constexpr std::string_view tag = "AZKP_STATIC_MERKLE_CACHE_V1";
    const auto key = blake3_256_keyed(seed, {reinterpret_cast<const uint8_t*>(tag.data()), tag.size()});
    return blake3_256_keyed(key, body);
}

size_t static_cache_data_offset(size_t header_bytes) {
    ARCHZKP_CHECK(header_bytes <= SIZE_MAX - (kStaticCachePage - 1));
    return (header_bytes + kStaticCachePage - 1) & ~(kStaticCachePage - 1);
}

std::span<const uint8_t> digest_bytes(std::span<const Digest256> nodes) {
    static_assert(sizeof(Digest256) == 32);
    return {reinterpret_cast<const uint8_t*>(nodes.data()), nodes.size_bytes()};
}

class StaticCacheInput {
public:
    explicit StaticCacheInput(const std::string& path) {
#if defined(_WIN32)
        const std::filesystem::path native_path(path);
        file_ = ::CreateFileW(native_path.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                              nullptr, OPEN_EXISTING, FILE_FLAG_OVERLAPPED | FILE_FLAG_OPEN_REPARSE_POINT, nullptr);
        BY_HANDLE_FILE_INFORMATION info{};
        LARGE_INTEGER size{};
        if (file_ != INVALID_HANDLE_VALUE && ::GetFileType(file_) == FILE_TYPE_DISK &&
            ::GetFileInformationByHandle(file_, &info) &&
            (info.dwFileAttributes & (FILE_ATTRIBUTE_DIRECTORY | FILE_ATTRIBUTE_REPARSE_POINT)) == 0 &&
            ::GetFileSizeEx(file_, &size) && size.QuadPart > 0) {
            size_ = static_cast<uint64_t>(size.QuadPart);
        }
#else
        fd_ = ::open(path.c_str(), O_RDONLY | O_NOFOLLOW | O_CLOEXEC | O_NONBLOCK);
        struct stat st{};
        if (fd_ >= 0 && ::fstat(fd_, &st) == 0 && S_ISREG(st.st_mode) &&
            st.st_uid == ::geteuid() && (st.st_mode & 0077) == 0 && st.st_size > 0) {
            size_ = static_cast<uint64_t>(st.st_size);
        }
#endif
    }

    ~StaticCacheInput() {
#if defined(_WIN32)
        if (file_ != INVALID_HANDLE_VALUE) ::CloseHandle(file_);
#else
        if (fd_ >= 0) ::close(fd_);
#endif
    }

    StaticCacheInput(const StaticCacheInput&) = delete;
    StaticCacheInput& operator=(const StaticCacheInput&) = delete;

    uint64_t size() const noexcept { return size_; }

    bool read(uint64_t offset, std::span<uint8_t> bytes) const noexcept {
        if (offset > size_ || bytes.size() > size_ - offset) return false;
#if defined(_WIN32)
        struct ReadEvent {
            HANDLE handle = ::CreateEventW(nullptr, TRUE, FALSE, nullptr);
            ~ReadEvent() { if (handle) ::CloseHandle(handle); }
        } event;
        if (!event.handle) return false;
#endif
        while (!bytes.empty()) {
            const size_t count = std::min(kStaticCacheIOChunk, bytes.size());
#if defined(_WIN32)
            OVERLAPPED request{};
            request.Offset = static_cast<DWORD>(offset);
            request.OffsetHigh = static_cast<DWORD>(offset >> 32);
            request.hEvent = event.handle;
            DWORD n = 0;
            if (!::ReadFile(file_, bytes.data(), static_cast<DWORD>(count), nullptr, &request) &&
                ::GetLastError() != ERROR_IO_PENDING) {
                return false;
            }
            if (!::GetOverlappedResult(file_, &request, &n, TRUE)) return false;
#else
            const ssize_t n = ::pread(fd_, bytes.data(), count, static_cast<off_t>(offset));
            if (n < 0 && errno == EINTR) continue;
#endif
            if (n <= 0) return false;
            bytes = bytes.subspan(static_cast<size_t>(n));
            offset += static_cast<size_t>(n);
        }
        return true;
    }

    bool read_nodes(uint64_t offset, std::span<Digest256> nodes) const noexcept {
        return read(offset, {reinterpret_cast<uint8_t*>(nodes.data()), nodes.size_bytes()});
    }

private:
#if defined(_WIN32)
    HANDLE file_ = INVALID_HANDLE_VALUE;
#else
    int fd_ = -1;
#endif
    uint64_t size_ = 0;
};

}  // namespace

namespace detail {

struct StaticMerkleCache {
    std::shared_ptr<const StaticCacheInput> file;
    std::vector<Digest256> upper;
    size_t leaves_offset = 0;
    std::mutex repair_mutex;
    std::shared_ptr<const JointMasterTree> repaired;
    std::exception_ptr repair_error;
};

}  // namespace detail

namespace {

std::optional<CapMerkleOpening> read_cached_merkle_opening(
    const detail::StaticMerkleCache& cache, size_t n, const Digest256& root, uint32_t depth,
    std::span<const uint64_t> cols = {}, std::span<const Salt128> salts = {},
    std::span<Digest256> leaves = {}) {
    const size_t tile_leaves = std::min(n, HostMerkleTiles::kTileLeaves);
    auto read_tile = [&](size_t tile, std::span<Digest256> buffer) -> std::span<const Digest256> {
        const size_t offset = cache.leaves_offset + tile * tile_leaves * sizeof(Digest256);
        if (!cache.file->read_nodes(offset, buffer)) return {};
        return buffer;
    };
    auto opening = read_tiled_merkle_opening(n, tile_leaves, cache.upper, depth, cols, salts, leaves, true, read_tile);
    if (opening && verify_cap_merkle_opening(root, *opening, cols, leaves)) return opening;
    return std::nullopt;
}

std::shared_ptr<const JointMasterTree> repair_static_merkle_cache(
    detail::StaticMerkleCache& cache, const JointMasterTree& tree,
    const std::shared_ptr<const CompactFpRowSource>& source, bool prefer_cuda) {
    std::lock_guard lock(cache.repair_mutex);
    if (cache.repair_error) std::rethrow_exception(cache.repair_error);
    if (!cache.repaired) {
        try {
            auto rebuilt = std::make_shared<const JointMasterTree>(
                JointMasterTree::commit_fp_compact(tree.layout(), tree.prf_seed(), source, prefer_cuda,
                                                   /*merkle_keep_reserve=*/UINT64_MAX));
            if (rebuilt->root() != tree.root() || rebuilt->static_ood_evals() != tree.static_ood_evals()) {
                throw std::runtime_error("JointMasterTree: rebuilt static commitment differs from the vault");
            }
            cache.repaired = std::move(rebuilt);
        } catch (...) {
            cache.repair_error = std::current_exception();
            throw;
        }
    }
    return cache.repaired;
}

class StaticCacheOutput {
public:
    explicit StaticCacheOutput(const std::string& dir)
        : target_(dir + "/" + kStaticMerkleCacheName) {
        auto tmp = target_;
#if defined(_WIN32)
        tmp += ".tmp." + std::to_string(::GetCurrentProcessId()) + "." + std::to_string(::GetCurrentThreadId());
        file_ = ::CreateFileW(tmp.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_NEW,
                              FILE_ATTRIBUTE_NORMAL, nullptr);
        if (file_ != INVALID_HANDLE_VALUE) temporary_ = std::move(tmp);
#else
#if defined(__linux__)
        const auto tid = ::syscall(SYS_gettid);
#else
        const auto tid = std::hash<std::thread::id>{}(std::this_thread::get_id());
#endif
        tmp += ".tmp." + std::to_string(::getpid()) + "." + std::to_string(tid);
        fd_ = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC | O_NOFOLLOW, 0600);
        if (fd_ >= 0) temporary_ = std::move(tmp);
#endif
    }

    ~StaticCacheOutput() {
#if defined(_WIN32)
        if (file_ != INVALID_HANDLE_VALUE) ::CloseHandle(file_);
#else
        if (fd_ >= 0) ::close(fd_);
#endif
        if (!temporary_.empty()) {
            std::error_code ignored;
            std::filesystem::remove(temporary_, ignored);
        }
    }

    StaticCacheOutput(const StaticCacheOutput&) = delete;
    StaticCacheOutput& operator=(const StaticCacheOutput&) = delete;

    bool write(std::span<const uint8_t> bytes) {
        while (!bytes.empty()) {
            const size_t count = std::min(kStaticCacheIOChunk, bytes.size());
#if defined(_WIN32)
            DWORD n = 0;
            if (!::WriteFile(file_, bytes.data(), static_cast<DWORD>(count), &n, nullptr) || n == 0) {
                return false;
            }
#else
            const ssize_t n = ::write(fd_, bytes.data(), count);
            if (n < 0 && errno == EINTR) continue;
            if (n <= 0) return false;
#endif
            bytes = bytes.subspan(static_cast<size_t>(n));
        }
        return true;
    }

    bool sync_and_close() {
#if defined(_WIN32)
        if (file_ == INVALID_HANDLE_VALUE || !::FlushFileBuffers(file_)) return false;
        const bool closed = ::CloseHandle(file_) != 0;
        file_ = INVALID_HANDLE_VALUE;
        return closed;
#else
        if (fd_ < 0) return false;
        int rc;
        do {
            rc = ::fsync(fd_);
        } while (rc < 0 && errno == EINTR);
        if (rc != 0) return false;
        const int closed = ::close(fd_);
        fd_ = -1;
        return closed == 0;
#endif
    }

    bool publish() {
        if (temporary_.empty()) return false;
#if defined(_WIN32)
        if (!::MoveFileExW(temporary_.c_str(), target_.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
            return false;
        }
#else
        if (::rename(temporary_.c_str(), target_.c_str()) != 0) return false;
#endif
        temporary_.clear();
#if !defined(_WIN32)
        fsync_directory(target_.parent_path().string());
#endif
        return true;
    }

private:
    std::filesystem::path target_;
    std::filesystem::path temporary_;
#if defined(_WIN32)
    HANDLE file_ = INVALID_HANDLE_VALUE;
#else
    int fd_ = -1;
#endif
};

// The background thread invokes the same private-tree serializer as the
// synchronous API, handing its synced file back to the caller for publication.
thread_local std::unique_ptr<StaticCacheOutput>* deferred_cache_output = nullptr;

}  // namespace

std::optional<JointMasterTree> JointMasterTree::load_static_merkle_cache(
    const std::string& vault_dir, const ModelVaultHeader& vault_header, bool is_replica,
    const JointMatrixLayout& layout, const Digest256& expected_root,
    std::span<const ExtField> expected_ood, std::shared_ptr<const CompactFpRowSource> source,
    const std::function<Digest256()>& model_digest, bool prefer_cuda) {
    if (vault_dir.empty() || !source || layout.is_ext || layout.has_periodic_mask ||
        source->m_rows() != layout.m_rows || source->k_data() != layout.k_data ||
        layout.tree_id != 0U || vault_header.root != expected_root ||
        vault_header.max_queries == UINT64_MAX ||
        expected_ood.size() != (layout.has_static_ood_anchor ? layout.m_rows : 0ULL)) {
        return std::nullopt;
    }
    try {
        auto file = std::make_shared<StaticCacheInput>(vault_dir + "/" + kStaticMerkleCacheName);
        if (file->size() == 0) return std::nullopt;
        const size_t cap_size = vault_header.cap_nodes.size();
        if (vault_header.cap_depth > std::min(20U, layout.tree_depth) ||
            cap_size != (size_t(1) << vault_header.cap_depth)) {
            return std::nullopt;
        }
        const size_t n = static_cast<size_t>(layout.n_code);
        for (bool tiled : {false, true}) {
            const size_t tile_count = n / HostMerkleTiles::kTileLeaves;
            if (tiled && tile_count < cap_size) continue;
            const auto shape = static_cache_shape(layout, tiled);
            const auto header = static_cache_header(layout, vault_header, is_replica, expected_ood, shape);
            const size_t header_size = header.size() + 2 * sizeof(Digest256);
            const size_t data_offset = static_cache_data_offset(header_size);
            if (shape.payload_bytes() > SIZE_MAX - data_offset ||
                file->size() != data_offset + shape.payload_bytes()) continue;

            std::vector<uint8_t> bytes(header_size);
            if (!file->read(0, bytes) || !std::equal(header.data().begin(), header.data().end(), bytes.begin())) {
                return std::nullopt;
            }
            Digest256 stored_digest, stored_mac;
            std::memcpy(stored_digest.data(), bytes.data() + header.size(), stored_digest.size());
            std::memcpy(stored_mac.data(), bytes.data() + header.size() + stored_digest.size(), stored_mac.size());
            if (!ct_eq_32(stored_mac, static_cache_mac(vault_header.prf_seed,
                                                       std::span<const uint8_t>(bytes).first(header_size - stored_mac.size())))) {
                return std::nullopt;
            }

            auto cache = std::make_shared<detail::StaticMerkleCache>();
            const size_t bottom = std::max(cap_size, tile_count);
            cache->upper.resize(2 * bottom);
            const size_t upper_offset = data_offset + (tiled ? n * sizeof(Digest256) : 0);
            if (!file->read_nodes(upper_offset, cache->upper)) return std::nullopt;
            const auto top = std::span<const Digest256>(cache->upper);
            const auto cap = top.subspan(cap_size, cap_size);
            if (top[1] != expected_root || !std::equal(cap.begin(), cap.end(), vault_header.cap_nodes.begin())) {
                return std::nullopt;
            }
            if (bottom > 1) {
                std::vector<Digest256> parents(bottom);
                build_merkle_tile(top.last(bottom), 1, parents);
                if (!std::equal(parents.begin() + 1, parents.end(), top.begin() + 1)) return std::nullopt;
            }
            if (!ct_eq_32(stored_digest, model_digest())) return std::nullopt;

            cache->file = std::move(file);
            cache->leaves_offset = data_offset + (tiled ? 0 : n * sizeof(Digest256));

            JointMasterTree tree;
            tree.layout_ = layout;
            tree.prf_seed_ = vault_header.prf_seed;
            tree.root_ = expected_root;
            tree.static_ood_evals_.assign(expected_ood.begin(), expected_ood.end());
            tree.prefer_cuda_ = prefer_cuda;
            tree.compact_source_ = std::move(source);
            tree.static_merkle_cache_ = std::move(cache);
            return tree;
        }
    } catch (const std::exception&) {
        // A local cache failure must not affect commitment reconstruction or quota.
    }
    return std::nullopt;
}

bool JointMasterTree::save_static_merkle_cache(const std::string& vault_dir, const ModelVaultHeader& vault_header,
                                              bool is_replica, const std::function<Digest256()>& model_digest) const {
    if (vault_dir.empty() || layout_.tree_id != 0U || layout_.is_ext || layout_.has_periodic_mask ||
        static_merkle_cache_ || vault_header.prf_seed != prf_seed_ || vault_header.root != root_ ||
        vault_header.max_queries == UINT64_MAX) return false;
#if defined(ARCHZKP_CUDA_ENABLED)
    if (gpu_tree_is_half_) return false;
#endif
    try {
        const auto heap = tree_nodes();
        const size_t n = static_cast<size_t>(layout_.n_code);
        const size_t tile_count = n / HostMerkleTiles::kTileLeaves;
        bool tiled = n >= (1ULL << 20) && vault_header.cap_nodes.size() <= tile_count;
#if defined(ARCHZKP_CUDA_ENABLED)
        if (host_merkle_tiles_) {
            if (vault_header.cap_nodes.size() > tile_count) return false;
            tiled = true;
        }
#endif
        const auto shape = static_cache_shape(layout_, tiled);
        auto header = static_cache_header(layout_, vault_header, is_replica, static_ood_evals_, shape);
        header.write_bytes(model_digest());
        header.write_bytes(static_cache_mac(vault_header.prf_seed, header.data()));
        const std::vector<uint8_t> padding(static_cache_data_offset(header.size()) - header.size(), 0U);
        auto file = std::make_unique<StaticCacheOutput>(vault_dir);
        if (!file->write(header.data()) || !file->write(padding)) return false;

        const Digest256 zero{};
        auto write_heap = [&](std::span<const Digest256> nodes) {
            return file->write(zero) && file->write(digest_bytes(nodes.subspan(1)));
        };
        if (!heap.empty()) {
            if (tiled && !file->write(digest_bytes(heap.subspan(n, n)))) return false;
            if (!write_heap(tiled ? heap.first(shape.upper) : heap)) return false;
        }
#if defined(ARCHZKP_CUDA_ENABLED)
        else if (host_merkle_tiles_) {
            if (!file->write(digest_bytes(host_merkle_tiles_->leaves.span())) ||
                !write_heap(host_merkle_tiles_->upper_nodes)) return false;
        } else if (gpu_tree_nodes_) {
            if (!cuda::cuda_export_merkle_cache(gpu_tree_nodes_.get(), n, tiled ? shape.upper : shape.heap,
                                                tiled, [&](std::span<const Digest256> nodes) {
                                                    return file->write(digest_bytes(nodes));
                                                })) return false;
        }
#endif
        else {
            return false;
        }
        if (!file->sync_and_close()) return false;
        if (deferred_cache_output) {
            *deferred_cache_output = std::move(file);
            return true;
        }
        return file->publish();
    } catch (const std::exception&) {
        return false;
    }
}

namespace detail {

std::function<bool()> start_static_merkle_cache_export(
    const JointMasterTree& tree, std::string vault_dir, ModelVaultHeader header,
    bool is_replica, std::function<Digest256()> model_digest) {
    struct Export {
        std::unique_ptr<StaticCacheOutput> output;
        std::jthread worker;  // Joins before output is destroyed on exception paths.
    };
    try {
        auto task = std::make_shared<Export>();
        task->worker = std::jthread(
            [state = task.get(), &tree, dir = std::move(vault_dir), header = std::move(header),
             is_replica, digest = std::move(model_digest)] {
                deferred_cache_output = &state->output;
                (void)tree.save_static_merkle_cache(dir, header, is_replica, digest);
                deferred_cache_output = nullptr;
            });
        return [task] {
            if (task->worker.joinable()) task->worker.join();
            auto output = std::move(task->output);
            try {
                return output && output->publish();
            } catch (const std::exception&) {
                return false;
            }
        };
    } catch (const std::exception&) {
        return {};
    }
}

}  // namespace detail

std::span<const Digest256> JointMasterTree::tree_nodes() const noexcept {
    if (tree_nodes_aligned_) return tree_nodes_aligned_->span();
    return tree_nodes_;
}

std::vector<Digest256> JointMasterTree::cap_layer(uint32_t requested_cap_depth) const {
    const uint32_t h = CapMerkleOpening::effective_cap_depth(layout_.tree_depth, requested_cap_depth);
    if (static_merkle_cache_) {
        auto& cache = *static_merkle_cache_;
        {
            std::lock_guard lock(cache.repair_mutex);
            if (cache.repaired) return cache.repaired->cap_layer(h);
            if (cache.repair_error) std::rethrow_exception(cache.repair_error);
        }
        if (auto opening = read_cached_merkle_opening(cache, layout_.n_code, root_, h)) {
            return std::move(opening->cap_nodes);
        }
        return repair_static_merkle_cache(cache, *this, compact_source_, prefer_cuda_)->cap_layer(h);
    }
#if defined(ARCHZKP_CUDA_ENABLED)
    if (gpu_tree_nodes_ != nullptr) {
        ARCHZKP_CHECK(!gpu_tree_is_half_ || h < layout_.tree_depth);
        return cuda::cuda_extract_cap_layer_from_gpu_tree(
            gpu_tree_nodes_.get(), layout_.n_code, requested_cap_depth);
    }
    if (host_merkle_tiles_) {
        return tiled_merkle_cap(host_merkle_tiles_->leaves.span(), host_merkle_tiles_->upper_nodes, h);
    }
#endif
    const size_t cap_start = size_t(1) << h;
    const auto tn = tree_nodes();
    return std::vector<Digest256>(tn.begin() + static_cast<ptrdiff_t>(cap_start),
                                  tn.begin() + static_cast<ptrdiff_t>(2 * cap_start));
}

CapMerkleOpening JointMasterTree::extract_merkle_opening(std::span<const uint64_t> col_indices,
                                                        std::span<const Salt128> salts,
                                                        uint32_t requested_cap_depth,
                                                        std::span<const Digest256> sibling_leaves) const {
#if defined(ARCHZKP_CUDA_ENABLED)
    if (gpu_tree_nodes_ != nullptr) {
        if (gpu_tree_is_half_) {
            ARCHZKP_CHECK(CapMerkleOpening::effective_cap_depth(layout_.tree_depth, requested_cap_depth) <
                          layout_.tree_depth);
            return cuda::cuda_extract_cap_merkle_opening_from_gpu_half_tree(
                gpu_tree_nodes_.get(), layout_.n_code, requested_cap_depth, col_indices, salts, sibling_leaves);
        }
        return cuda::cuda_extract_cap_merkle_opening_from_gpu_tree(
            gpu_tree_nodes_.get(), layout_.n_code, requested_cap_depth, col_indices, salts);
    }
    if (host_merkle_tiles_) {
        return extract_tiled_merkle_opening(host_merkle_tiles_->leaves.span(), host_merkle_tiles_->upper_nodes,
                                            requested_cap_depth, col_indices, salts);
    }
#else
    (void)sibling_leaves;
#endif
    return extract_cap_merkle_opening(tree_nodes(), layout_.n_code, requested_cap_depth, col_indices, salts);
}

CapMerkleOpening JointMasterTree::checked_merkle_opening(std::span<const uint64_t> col_indices,
                                                        std::span<const Salt128> salts, uint32_t cap_depth,
                                                        std::span<const Digest256> computed_leaves,
                                                        std::span<const Digest256> sibling_leaves) const {
    auto checked = [&](const JointMasterTree& tree) -> std::optional<CapMerkleOpening> {
#if defined(ARCHZKP_CUDA_ENABLED)
        if (tree.gpu_tree_nodes_ != nullptr && tree.gpu_tree_is_half_) {
            const uint32_t eff_h = CapMerkleOpening::effective_cap_depth(layout_.tree_depth, cap_depth);
            ARCHZKP_CHECK(eff_h < layout_.tree_depth);
            if (!col_indices.empty() && (sibling_leaves.empty() || computed_leaves.empty())) {
                CapMerkleOpening recomputed;
                std::vector<Fp> dummy_fp;
                std::vector<ExtField> dummy_ext;
                std::vector<ExtField> dummy_pm;
                tree.open_columns(col_indices, cap_depth, recomputed, dummy_fp, dummy_ext, dummy_pm);
                if (!computed_leaves.empty() &&
                    !verify_cap_merkle_opening(root_, recomputed, col_indices, computed_leaves)) {
                    return std::nullopt;
                }
                return recomputed;
            }
        }
#endif
        auto opening = tree.extract_merkle_opening(col_indices, salts, cap_depth, sibling_leaves);
        if (computed_leaves.empty()) {
            const auto heap = tree.tree_nodes();
            std::span<const Digest256> leaves;
            if (!heap.empty()) {
                leaves = heap.subspan(static_cast<size_t>(layout_.n_code));
            }
#if defined(ARCHZKP_CUDA_ENABLED)
            else if (tree.host_merkle_tiles_) {
                leaves = tree.host_merkle_tiles_->leaves.span();
            }
#endif
            std::vector<Digest256> queried(col_indices.size());
            for (size_t i = 0; i < col_indices.size(); ++i) {
                const size_t col = static_cast<size_t>(col_indices[i]);
                if (!leaves.empty()) {
                    queried[i] = leaves[col];
                }
#if defined(ARCHZKP_CUDA_ENABLED)
                else {
                    ARCHZKP_CHECK(tree.gpu_tree_nodes_ && !tree.gpu_tree_is_half_);
                    cuda::cuda_copy_merkle_nodes(tree.gpu_tree_nodes_.get(), layout_.n_code + col,
                                                 std::span<Digest256>(queried).subspan(i, 1));
                }
#endif
            }
            if (!verify_cap_merkle_opening(root_, opening, col_indices, queried)) return std::nullopt;
        } else if (!verify_cap_merkle_opening(root_, opening, col_indices, computed_leaves)) {
            return std::nullopt;
        }
        return opening;
    };

    if (static_merkle_cache_) {
        auto& cache = *static_merkle_cache_;
        std::shared_ptr<const JointMasterTree> repaired;
        {
            std::lock_guard lock(cache.repair_mutex);
            repaired = cache.repaired;
            if (cache.repair_error) std::rethrow_exception(cache.repair_error);
        }
        if (!repaired) {
            std::vector<Digest256> cached_leaves(col_indices.size());
            auto opening = read_cached_merkle_opening(cache, layout_.n_code, root_, cap_depth,
                                                       col_indices, salts, cached_leaves);
            if (opening && (computed_leaves.empty() ||
                            std::equal(computed_leaves.begin(), computed_leaves.end(),
                                       cached_leaves.begin(), cached_leaves.end()))) {
                return std::move(*opening);
            }
            repaired = repair_static_merkle_cache(cache, *this, compact_source_, prefer_cuda_);
        }
        if (auto opening = checked(*repaired)) return std::move(*opening);
    } else if (auto opening = checked(*this)) {
        return std::move(*opening);
    }
    throw std::runtime_error("JointMasterTree: invalid Merkle opening");
}

std::span<const Fp> JointMasterTree::try_dense_fp_range(size_t offset, size_t count) const noexcept {
    if (layout_.is_ext) return {};
    if (compact_source_) return compact_source_->try_dense_fp_range(offset, count);
    const auto dense = data_fp();
    if (count == 0 || offset >= dense.size() || count > dense.size() - offset) return {};
    return dense.subspan(offset, count);
}

bool JointMasterTree::try_promote_compact_to_device(size_t min_free_headroom_bytes) const {
    return compact_source_ && compact_source_->try_promote_compact_to_device(min_free_headroom_bytes);
}

void JointMasterTree::release_compact_device_cache() noexcept {
    if (compact_source_) compact_source_->evict_host_backed_device_segments();
}

void JointMasterTree::read_table_fp_range(uint32_t table_id, size_t local_offset, std::span<Fp> dst) const {
    ARCHZKP_CHECK(!layout_.is_ext && table_id < layout_.tables.size());
    const auto& e = layout_.tables[table_id];
    ARCHZKP_CHECK(local_offset <= e.num_elems && dst.size() <= e.num_elems - local_offset);
    if (dst.empty()) return;
    // Large tables fill consecutive rows. Short tables stay within one row.
    const size_t offset = static_cast<size_t>(e.row_start * layout_.k_data + e.col_start) + local_offset;
    if (compact_source_) {
        compact_source_->read_fp(offset, dst);
    } else {
        const auto dense = try_dense_fp_range(offset, dst.size());
        ARCHZKP_CHECK(!dense.empty());
        std::memcpy(dst.data(), dense.data(), dst.size_bytes());
    }
}

std::vector<Fp> JointMasterTree::extract_table_fp(uint32_t table_id) const {
    ARCHZKP_CHECK(!layout_.is_ext && table_id < layout_.tables.size());
    std::vector<Fp> out(static_cast<size_t>(layout_.tables[table_id].num_elems));
    read_table_fp_range(table_id, 0, out);
    return out;
}

std::vector<ExtField> JointMasterTree::extract_table_ext(uint32_t table_id) const {
    ARCHZKP_CHECK(layout_.is_ext && table_id < layout_.tables.size());
    const auto& e = layout_.tables[table_id];
    const size_t k_data = static_cast<size_t>(layout_.k_data);
    const auto dext = data_ext();
    std::vector<ExtField> out(static_cast<size_t>(e.num_elems));
    if (e.num_elems <= layout_.k_data) {
        const ExtField* src = dext.data() + static_cast<size_t>(e.row_start) * k_data +
                              static_cast<size_t>(e.col_start);
        std::memcpy(out.data(), src, out.size() * sizeof(ExtField));
    } else {
        for (uint64_t r = 0; r < e.num_rows; ++r) {
            const ExtField* src = dext.data() + static_cast<size_t>(e.row_start + r) * k_data;
            std::memcpy(out.data() + static_cast<size_t>(r * layout_.k_data), src, k_data * sizeof(ExtField));
        }
    }
    return out;
}

ExtField JointMasterTree::eval_table_mle(uint32_t table_id, std::span<const ExtField> point) const {
    ARCHZKP_CHECK(table_id < layout_.tables.size());
    const auto& e = layout_.tables[table_id];
    const size_t off = static_cast<size_t>(e.row_start) * static_cast<size_t>(layout_.k_data) +
                       static_cast<size_t>(e.col_start);
    if (!layout_.is_ext) {
        const size_t count = static_cast<size_t>(e.num_elems);
        if (!compact_source_) return mle_eval_fp(data_fp().subspan(off, count), point);
        const auto dense = compact_source_->dense_span(off, count);
        if (!dense.empty()) return mle_eval_fp(dense, point);

        ARCHZKP_CHECK(point.size() == e.log2_elems);
        const size_t low_bits = std::min<size_t>(point.size() / 2, 10);
        const size_t mid_bits = std::min<size_t>(point.size() - low_bits, 12);
        const auto eq_lo = build_eq_table(point.first(low_bits));
        const auto eq_mid = build_eq_table(point.subspan(low_bits, mid_bits));
        const auto eq_hi = build_eq_table(point.subspan(low_bits + mid_bits));
        std::vector<ExtField> sums(eq_hi.size(), ExtField::zero());
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (count >= 65536 && eq_hi.size() > 1)
#endif
        for (int64_t hi = 0; hi < static_cast<int64_t>(eq_hi.size()); ++hi) {
            std::vector<Fp> block(eq_lo.size());
            ExtField sum = ExtField::zero();
            for (size_t mid = 0; mid < eq_mid.size(); ++mid) {
                const size_t first = (static_cast<size_t>(hi) * eq_mid.size() + mid) * block.size();
                compact_source_->read_fp(off + first, block);
                sum += eq_mid[mid] * dot_ext_fp(eq_lo, block);
            }
            sums[static_cast<size_t>(hi)] = sum;
        }
        return ExtField::dot_n(eq_hi, sums);
    }
    const auto dext = data_ext();
    return mle_eval_ext(std::span<const ExtField>(dext.data() + off, static_cast<size_t>(e.num_elems)), point);
}

void JointMasterTree::open_columns(std::span<const uint64_t> col_indices,
                                   uint32_t requested_cap_depth,
                                   CapMerkleOpening& merkle_out,
                                   std::vector<Fp>& fp_cols_out,
                                   std::vector<ExtField>& ext_cols_out,
                                   std::vector<ExtField>& periodic_mask_out,
                                   int prefer_cuda_override,
                                   const ExtField* d_ext_override) const {
    const size_t q = col_indices.size();
    const size_t m_rows = static_cast<size_t>(layout_.m_rows);
    const size_t k_data = static_cast<size_t>(layout_.k_data);
    const size_t b_tail = static_cast<size_t>(layout_.b_tail);
    const size_t active_len = k_data + b_tail;
    const size_t n_code = static_cast<size_t>(layout_.n_code);
    const bool use_cuda = (prefer_cuda_override < 0) ? prefer_cuda_ : (prefer_cuda_override != 0);
    const PrfDeriver prf(prf_seed_);

    std::vector<Salt128> salts(q);
    for (size_t k = 0; k < q; ++k) {
        ARCHZKP_CHECK(col_indices[k] < layout_.n_code);
        salts[k] = prf.derive_column_salt(layout_.tree_id, col_indices[k]);
    }
    fp_cols_out.clear();
    ext_cols_out.clear();
    periodic_mask_out.clear();

    // When backed by GPU TreeKeep Half-Merkle, fuse {col_k, col_k ^ 1} into ONE single sweep!
    bool need_sib = false;
#if defined(ARCHZKP_CUDA_ENABLED)
    if (gpu_tree_nodes_ != nullptr && gpu_tree_is_half_) {
        const uint32_t eff_h = CapMerkleOpening::effective_cap_depth(layout_.tree_depth, requested_cap_depth);
        ARCHZKP_CHECK(eff_h < layout_.tree_depth);
        need_sib = (q > 0);
    }
#endif
    std::vector<uint64_t> eval_cols_buf;
    std::span<const uint64_t> eval_cols = col_indices;
    if (need_sib) {
        eval_cols_buf.resize(2 * q);
        for (size_t k = 0; k < q; ++k) {
            eval_cols_buf[k] = col_indices[k];
            eval_cols_buf[q + k] = col_indices[k] ^ 1ULL;
        }
        eval_cols = eval_cols_buf;
    }
    const size_t q_eval = eval_cols.size();

    auto eval_fp_at_cols = [&](std::span<const uint64_t> cols, std::vector<Fp>& dst) {
        const size_t nq = cols.size();
        dst.resize(nq * m_rows);
        if (!codeword_fp_.empty()) {
            for (size_t k = 0; k < nq; ++k) {
                const size_t pos = static_cast<size_t>(cols[k]);
                for (size_t r = 0; r < m_rows; ++r) {
                    dst[k * m_rows + r] = codeword_fp_[r * n_code + pos];
                }
            }
            return;
        }
        std::vector<Fp> xs(nq);
        for (size_t k = 0; k < nq; ++k) {
            xs[k] = ntt_domain_point(layout_.n_code, cols[k]);
        }
        const auto dfp = data_fp();
        auto read_row_data = [&](size_t r, std::span<Fp> out) {
            if (compact_source_) {
                compact_source_->read_fp(r * k_data, out.first(k_data));
            } else {
                std::memcpy(out.data(), dfp.data() + r * k_data, k_data * sizeof(Fp));
            }
        };
#if defined(ARCHZKP_CUDA_ENABLED)
        const bool resident_input = compact_source_ && compact_source_->has_device_segments();
        if (use_cuda && nq > 0 && (resident_input || static_cast<uint64_t>(m_rows) * active_len >= 16384ULL) &&
            is_cuda_available() && cuda::cuda_query_free_vram_bytes() >= (768ULL << 20)) {
            cuda::cuda_open_columns_fp(prf_seed_, layout_.tree_id, dfp,
                                       layout_.m_rows, layout_.k_data, layout_.b_tail,
                                       xs, dst, device_data_fp(), compact_source(), layout_.k_msg);
            return;
        }
#else
        (void)use_cuda;
        (void)active_len;
#endif
        std::vector<Fp> x_k_msg(nq);
        for (size_t k = 0; k < nq; ++k) {
            x_k_msg[k] = xs[k].pow(layout_.k_msg);
        }
        if (m_rows >= 4) {
#if defined(_OPENMP)
#pragma omp parallel
#endif
            {
                std::vector<Fp> row_buf(k_data);
                std::vector<Fp> blinder_buf(b_tail);
                std::vector<Fp> data_evals(nq);
                std::vector<Fp> tail_evals(nq);
#if defined(_OPENMP)
#pragma omp for schedule(static)
#endif
                for (int64_t r = 0; r < static_cast<int64_t>(m_rows); ++r) {
                    read_row_data(static_cast<size_t>(r), row_buf);
                    eval_univariate_fp_batch(row_buf, xs, data_evals);
                    if (b_tail > 0) {
                        for (size_t j = 0; j < b_tail; ++j) {
                            blinder_buf[j] = prf.derive_fp_blinder(
                                layout_.tree_id, static_cast<uint64_t>(r), static_cast<uint64_t>(j));
                        }
                        eval_univariate_fp_batch(blinder_buf, xs, tail_evals);
                        for (size_t k = 0; k < nq; ++k) {
                            dst[k * m_rows + static_cast<size_t>(r)] = data_evals[k] + x_k_msg[k] * tail_evals[k];
                        }
                    } else {
                        for (size_t k = 0; k < nq; ++k) {
                            dst[k * m_rows + static_cast<size_t>(r)] = data_evals[k];
                        }
                    }
                }
            }
        } else {
            std::vector<Fp> row_buf(k_data);
            std::vector<Fp> blinder_buf(b_tail);
            for (size_t r = 0; r < m_rows; ++r) {
                read_row_data(r, row_buf);
                if (b_tail > 0) {
                    prf.fill_fp_blinders(layout_.tree_id, static_cast<uint64_t>(r), blinder_buf);
                }
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (nq >= 4 && active_len >= 4096)
#endif
                for (int64_t k = 0; k < static_cast<int64_t>(nq); ++k) {
                    const size_t uk = static_cast<size_t>(k);
                    Fp val = eval_univariate_fp(row_buf, xs[uk]);
                    if (b_tail > 0) {
                        val += x_k_msg[uk] * eval_univariate_fp(blinder_buf, xs[uk]);
                    }
                    dst[uk * m_rows + r] = val;
                }
            }
        }
    };

    auto eval_ext_at_cols = [&](std::span<const uint64_t> cols, std::vector<ExtField>& dst) {
        const size_t nq = cols.size();
        dst.resize(nq * m_rows);
        if (!codeword_ext_.empty()) {
            for (size_t k = 0; k < nq; ++k) {
                const size_t pos = static_cast<size_t>(cols[k]);
                for (size_t r = 0; r < m_rows; ++r) {
                    dst[k * m_rows + r] = codeword_ext_[r * n_code + pos];
                }
            }
            return;
        }
        std::vector<Fp> xs(nq);
        for (size_t k = 0; k < nq; ++k) {
            xs[k] = ntt_domain_point(layout_.n_code, cols[k]);
        }
        const auto dext = data_ext();
#if defined(ARCHZKP_CUDA_ENABLED)
        const ExtField* eff_d_ext = (d_ext_override != nullptr) ? d_ext_override : device_data_ext();
        if (use_cuda && nq > 0 && static_cast<uint64_t>(m_rows) * static_cast<uint64_t>(active_len) >= 16384ULL &&
            is_cuda_available() && cuda::cuda_query_free_vram_bytes() >= (768ULL << 20) &&
            cuda::cuda_open_columns_ext(prf_seed_, layout_.tree_id, dext,
                                        layout_.m_rows, layout_.k_data, layout_.b_tail,
                                        xs, dst, eff_d_ext, layout_.k_msg)) {
            return;
        }
#else
        (void)d_ext_override;
#endif
        std::vector<Fp> x_k_msg(nq);
        for (size_t k = 0; k < nq; ++k) {
            x_k_msg[k] = xs[k].pow(layout_.k_msg);
        }
        if (m_rows >= 4) {
#if defined(_OPENMP)
#pragma omp parallel
#endif
            {
                std::vector<ExtField> blinder_buf(b_tail);
                std::vector<ExtField> data_evals(nq);
                std::vector<ExtField> tail_evals(nq);
#if defined(_OPENMP)
#pragma omp for schedule(static)
#endif
                for (int64_t r = 0; r < static_cast<int64_t>(m_rows); ++r) {
                    const auto row_data = std::span<const ExtField>(
                        dext.data() + static_cast<size_t>(r) * k_data, k_data);
                    eval_univariate_ext_at_fp_batch(row_data, xs, data_evals);
                    if (b_tail > 0) {
                        for (size_t j = 0; j < b_tail; ++j) {
                            blinder_buf[j] = derive_ext_row_blinder(
                                prf_seed_, layout_.tree_id, static_cast<uint64_t>(r), static_cast<uint64_t>(j));
                        }
                        eval_univariate_ext_at_fp_batch(blinder_buf, xs, tail_evals);
                        for (size_t k = 0; k < nq; ++k) {
                            dst[k * m_rows + static_cast<size_t>(r)] = data_evals[k] + tail_evals[k] * x_k_msg[k];
                        }
                    } else {
                        for (size_t k = 0; k < nq; ++k) {
                            dst[k * m_rows + static_cast<size_t>(r)] = data_evals[k];
                        }
                    }
                }
            }
        } else {
            std::vector<ExtField> blinder_buf(b_tail);
            for (size_t r = 0; r < m_rows; ++r) {
                const auto row_data = std::span<const ExtField>(dext.data() + r * k_data, k_data);
                if (b_tail > 0) {
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (b_tail >= 512)
#endif
                    for (int64_t j = 0; j < static_cast<int64_t>(b_tail); ++j) {
                        blinder_buf[static_cast<size_t>(j)] = derive_ext_row_blinder(
                            prf_seed_, layout_.tree_id, static_cast<uint64_t>(r), static_cast<uint64_t>(j));
                    }
                }
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (nq >= 4 && active_len >= 2048)
#endif
                for (int64_t k = 0; k < static_cast<int64_t>(nq); ++k) {
                    const size_t uk = static_cast<size_t>(k);
                    ExtField val = eval_univariate_ext_at_fp(row_data, xs[uk]);
                    if (b_tail > 0) {
                        val += eval_univariate_ext_at_fp(blinder_buf, xs[uk]) * x_k_msg[uk];
                    }
                    dst[uk * m_rows + r] = val;
                }
            }
        }
    };

    std::vector<Fp> sib_fp_cols;
    std::vector<ExtField> sib_ext_cols;
    if (!layout_.is_ext) {
        if (!need_sib) {
            eval_fp_at_cols(eval_cols, fp_cols_out);
        } else {
            std::vector<Fp> all_fp;
            eval_fp_at_cols(eval_cols, all_fp);
            const size_t half = q * m_rows;
            fp_cols_out.assign(all_fp.begin(), all_fp.begin() + static_cast<ptrdiff_t>(half));
            sib_fp_cols.assign(all_fp.begin() + static_cast<ptrdiff_t>(half), all_fp.end());
        }
    } else {
        if (!need_sib) {
            eval_ext_at_cols(eval_cols, ext_cols_out);
        } else {
            std::vector<ExtField> all_ext;
            eval_ext_at_cols(eval_cols, all_ext);
            const size_t half = q * m_rows;
            ext_cols_out.assign(all_ext.begin(), all_ext.begin() + static_cast<ptrdiff_t>(half));
            sib_ext_cols.assign(all_ext.begin() + static_cast<ptrdiff_t>(half), all_ext.end());
        }
    }
    (void)q_eval;

    std::vector<ExtField> sib_periodic;
    if (layout_.has_periodic_mask) {
        periodic_mask_out.resize(q);
        const uint64_t zk_mask = layout_.n_zk_code - 1ULL;
        for (size_t k = 0; k < q; ++k) {
            periodic_mask_out[k] = periodic_mask_cw_[static_cast<size_t>(col_indices[k] & zk_mask)];
        }
        if (need_sib) {
            sib_periodic.resize(q);
            for (size_t k = 0; k < q; ++k) {
                sib_periodic[k] = periodic_mask_cw_[static_cast<size_t>((col_indices[k] ^ 1ULL) & zk_mask)];
            }
        }
    }
    std::vector<Digest256> leaves(q);
    if (layout_.is_ext) {
        hash_master_leaves_batch_ext(layout_, col_indices, salts, periodic_mask_out, ext_cols_out, leaves);
    } else {
        hash_master_leaves_batch_fp(layout_, col_indices, salts, periodic_mask_out, fp_cols_out, leaves);
    }

    std::vector<Digest256> sib_leaves;
    if (need_sib) {
        const auto sib_cols = std::span<const uint64_t>(eval_cols_buf.data() + q, q);
        std::vector<Salt128> sib_salts(q);
        for (size_t k = 0; k < q; ++k) {
            sib_salts[k] = prf.derive_column_salt(layout_.tree_id, sib_cols[k]);
        }
        sib_leaves.resize(q);
        if (layout_.is_ext) {
            hash_master_leaves_batch_ext(layout_, sib_cols, sib_salts, sib_periodic, sib_ext_cols, sib_leaves);
        } else {
            hash_master_leaves_batch_fp(layout_, sib_cols, sib_salts, sib_periodic, sib_fp_cols, sib_leaves);
        }
    }
    merkle_out = checked_merkle_opening(col_indices, salts, requested_cap_depth, leaves, sib_leaves);
}

void JointMasterTree::open_merkle_and_periodic_only(std::span<const uint64_t> col_indices,
                                                    uint32_t requested_cap_depth,
                                                    CapMerkleOpening& merkle_out,
                                                    std::vector<ExtField>& periodic_mask_out) const {
    open_merkle_and_periodic_only(col_indices, requested_cap_depth, merkle_out, periodic_mask_out, {}, {});
}

void JointMasterTree::open_merkle_and_periodic_only(std::span<const uint64_t> col_indices,
                                                    uint32_t requested_cap_depth,
                                                    CapMerkleOpening& merkle_out,
                                                    std::vector<ExtField>& periodic_mask_out,
                                                    std::span<const Fp> opened_fp,
                                                    std::span<const Digest256> sibling_leaves) const {
    const size_t q = col_indices.size();
    const PrfDeriver prf(prf_seed_);
    std::vector<Salt128> salts(q);
    for (size_t k = 0; k < q; ++k) {
        ARCHZKP_CHECK(col_indices[k] < layout_.n_code);
        salts[k] = prf.derive_column_salt(layout_.tree_id, col_indices[k]);
    }
    periodic_mask_out.clear();
    if (layout_.has_periodic_mask) {
        periodic_mask_out.resize(q);
        const uint64_t zk_mask = layout_.n_zk_code - 1ULL;
        for (size_t k = 0; k < q; ++k) {
            periodic_mask_out[k] = periodic_mask_cw_[static_cast<size_t>(col_indices[k] & zk_mask)];
        }
    }
#if defined(ARCHZKP_CUDA_ENABLED)
    if (gpu_tree_nodes_ != nullptr && gpu_tree_is_half_ &&
        (sibling_leaves.empty() || opened_fp.empty())) {
        std::vector<Fp> dummy_fp;
        std::vector<ExtField> dummy_ext;
        open_columns(col_indices, requested_cap_depth, merkle_out, dummy_fp, dummy_ext, periodic_mask_out);
        return;
    }
#endif
    std::vector<Digest256> leaves;
    if (!opened_fp.empty()) {
        ARCHZKP_CHECK(!layout_.is_ext && opened_fp.size() == q * layout_.m_rows);
        leaves.resize(q);
        hash_master_leaves_batch_fp(layout_, col_indices, salts, periodic_mask_out, opened_fp, leaves);
    }
    merkle_out = checked_merkle_opening(col_indices, salts, requested_cap_depth, leaves, sibling_leaves);
}

std::vector<ExtField> JointMasterTree::combine_rows(std::span<const ExtField> w_row, bool prefer_cuda) const {
    const size_t m_rows = static_cast<size_t>(layout_.m_rows);
    const size_t k_msg = static_cast<size_t>(layout_.k_msg);
    const size_t k_data = static_cast<size_t>(layout_.k_data);
    const size_t b_tail = static_cast<size_t>(layout_.b_tail);
    const size_t k_poly = static_cast<size_t>(layout_.k_poly);
    ARCHZKP_CHECK(w_row.size() == m_rows);
    std::vector<ExtField> out(k_poly, ExtField::zero());

#if defined(ARCHZKP_CUDA_ENABLED)
    const bool resident_input = compact_source_ && compact_source_->has_device_segments();
    if (prefer_cuda && (resident_input || m_rows * k_poly >= 4096) && is_cuda_available()) {
        const bool combined = layout_.is_ext
            ? cuda::cuda_combine_rows_with_blinders_ext(
                prf_seed_, layout_.tree_id, data_ext(), m_rows, k_data, b_tail, k_msg, w_row, out, device_data_ext())
            : cuda::cuda_combine_rows_with_blinders_fp(
                prf_seed_, layout_.tree_id, data_fp(), m_rows, k_data, b_tail, k_msg, w_row, out,
                device_data_fp(), compact_source());
        if (combined) return out;
    }
#else
    (void)prefer_cuda;
#endif

    const PrfDeriver prf(prf_seed_);
    if (!layout_.is_ext) {
        const auto dfp = data_fp();
        if (compact_source_) {
            constexpr size_t kBlock = 16384;
            const size_t n_blocks = (k_data + kBlock - 1) / kBlock;
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (n_blocks > 1)
#endif
            for (int64_t bi = 0; bi < static_cast<int64_t>(n_blocks); ++bi) {
                const size_t first = static_cast<size_t>(bi) * kBlock;
                const size_t count = std::min(kBlock, k_data - first);
                std::vector<Fp> vals(count);
                for (size_t r = 0; r < m_rows; ++r) {
                    if (w_row[r].is_zero()) continue;
                    compact_source_->read_fp(r * k_data + first, vals);
                    for (size_t c = 0; c < count; ++c) {
                        out[first + c] += w_row[r] * vals[c];
                    }
                }
            }
        } else {
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (k_data >= 1024)
#endif
            for (int64_t c = 0; c < static_cast<int64_t>(k_data); ++c) {
                ExtField acc = ExtField::zero();
                for (size_t r = 0; r < m_rows; ++r) {
                    acc += w_row[r] * dfp[r * k_data + static_cast<size_t>(c)];
                }
                out[static_cast<size_t>(c)] = acc;
            }
        }
        // Regenerate & combine deterministic PRF tail [k_msg..k_msg+b_tail) in parallel across j!
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (b_tail >= 512)
#endif
        for (int64_t j = 0; j < static_cast<int64_t>(b_tail); ++j) {
            ExtField acc = ExtField::zero();
            for (size_t r = 0; r < m_rows; ++r) {
                if (w_row[r].is_zero()) continue;
                acc += w_row[r] * prf.derive_fp_blinder(
                    layout_.tree_id, static_cast<uint64_t>(r), static_cast<uint64_t>(j));
            }
            out[k_msg + static_cast<size_t>(j)] = acc;
        }
    } else {
        const auto dext = data_ext();
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (k_data >= 1024)
#endif
        for (int64_t c = 0; c < static_cast<int64_t>(k_data); ++c) {
            ExtField acc = ExtField::zero();
            for (size_t r = 0; r < m_rows; ++r) {
                acc += w_row[r] * dext[r * k_data + static_cast<size_t>(c)];
            }
            out[static_cast<size_t>(c)] = acc;
        }
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (b_tail >= 256)
#endif
        for (int64_t j = 0; j < static_cast<int64_t>(b_tail); ++j) {
            ExtField acc = ExtField::zero();
            for (size_t r = 0; r < m_rows; ++r) {
                if (w_row[r].is_zero()) continue;
                acc += w_row[r] * derive_ext_row_blinder(
                    prf_seed_, layout_.tree_id, static_cast<uint64_t>(r), static_cast<uint64_t>(j));
            }
            out[k_msg + static_cast<size_t>(j)] = acc;
        }
    }
    return out;
}

// ============================================================================
// LinearForm
// ============================================================================

void LinearForm::add_mask(uint32_t slot, ExtField coeff) {
    if (!coeff.is_zero()) {
        mask_terms.emplace_back(slot, coeff);
    }
}

void absorb_linear_form(Transcript& tr, std::string_view prefix, const LinearForm& cl) {
    char stack_buf[96];
    std::string heap_buf;
    const size_t p_len = prefix.size();
    char* base = stack_buf;
    if (p_len <= 64ULL) {
        if (p_len > 0) std::memcpy(stack_buf, prefix.data(), p_len);
    } else {
        heap_buf.resize(p_len + 32ULL);
        std::memcpy(heap_buf.data(), prefix.data(), p_len);
        base = heap_buf.data();
    }

    auto make_lbl = [&](std::string_view suffix) noexcept -> std::string_view {
        std::memcpy(base + p_len, suffix.data(), suffix.size());
        return std::string_view(base, p_len + suffix.size());
    };
    auto make_idx_prefix = [&](char tag_c, size_t idx) noexcept -> size_t {
        base[p_len] = '/';
        base[p_len + 1] = tag_c;
        auto [ptr, ec] = std::to_chars(base + p_len + 2, base + p_len + 24, idx);
        (void)ec;
        return static_cast<size_t>(ptr - base);
    };
    auto make_sub = [&](size_t sub_len, std::string_view suffix) noexcept -> std::string_view {
        std::memcpy(base + sub_len, suffix.data(), suffix.size());
        return std::string_view(base, sub_len + suffix.size());
    };

    tr.absorb_ext(make_lbl("/c"), cl.const_term);
    tr.absorb_u64(make_lbl("/nm"), cl.mask_terms.size());
    for (size_t i = 0; i < cl.mask_terms.size(); ++i) {
        const size_t sub = make_idx_prefix('m', i);
        tr.absorb_u64(make_sub(sub, "/s"), cl.mask_terms[i].first);
        tr.absorb_ext(make_sub(sub, "/k"), cl.mask_terms[i].second);
    }
    tr.absorb_u64(make_lbl("/nt"), cl.table_terms.size());
    for (size_t i = 0; i < cl.table_terms.size(); ++i) {
        const auto& tm = cl.table_terms[i];
        const size_t sub = make_idx_prefix('t', i);
        tr.absorb_u64(make_sub(sub, "/tr"), tm.tree_idx);
        tr.absorb_u64(make_sub(sub, "/tb"), tm.table_id);
        tr.absorb_u64(make_sub(sub, "/pl"), tm.point.size());
        tr.absorb_ext_vec(make_sub(sub, "/pt"), tm.point);
        tr.absorb_ext(make_sub(sub, "/k"), tm.coeff);
    }
    tr.absorb_u64(make_lbl("/nb"), cl.bilinear_terms.size());
    for (size_t i = 0; i < cl.bilinear_terms.size(); ++i) {
        const auto& bm = cl.bilinear_terms[i];
        const size_t sub = make_idx_prefix('b', i);
        tr.absorb_u64(make_sub(sub, "/tr"), bm.tree_idx);
        tr.absorb_u64(make_sub(sub, "/rl"), bm.q_row.size());
        tr.absorb_ext_vec(make_sub(sub, "/qr"), bm.q_row);
        tr.absorb_u64(make_sub(sub, "/cl"), bm.q_col.size());
        tr.absorb_ext_vec(make_sub(sub, "/qc"), bm.q_col);
        tr.absorb_ext(make_sub(sub, "/k"), bm.coeff);
    }
}

void LinearForm::add_hidden(const HiddenScalarRef& h, ExtField coeff) {
    if (coeff.is_zero()) return;
    // hidden = shown - factor * mask[slot]
    const_term += coeff * h.shown;
    mask_terms.emplace_back(h.slot, -(coeff * h.factor));
}

void LinearForm::add_table_eval(uint32_t tree_idx,
                                uint32_t table_id,
                                std::span<const ExtField> point,
                                ExtField coeff) {
    if (coeff.is_zero()) return;
    table_terms.push_back(TableEvalClaimTerm{
        tree_idx, table_id, std::vector<ExtField>(point.begin(), point.end()), coeff});
}

void LinearForm::add_bilinear(uint32_t tree_idx,
                              std::span<const ExtField> q_row,
                              std::span<const ExtField> q_col,
                              ExtField coeff) {
    if (coeff.is_zero()) return;
    bilinear_terms.push_back(BilinearClaimTerm{
        tree_idx,
        std::vector<ExtField>(q_row.begin(), q_row.end()),
        std::vector<ExtField>(q_col.begin(), q_col.end()),
        coeff});
}

void LinearForm::add_scaled(const LinearForm& other, ExtField scale) {
    if (scale.is_zero()) return;
    const_term += scale * other.const_term;
    for (const auto& [slot, c] : other.mask_terms) {
        add_mask(slot, scale * c);
    }
    for (const auto& t : other.table_terms) {
        add_table_eval(t.tree_idx, t.table_id, t.point, scale * t.coeff);
    }
    for (const auto& b : other.bilinear_terms) {
        add_bilinear(b.tree_idx, b.q_row, b.q_col, scale * b.coeff);
    }
}

// ============================================================================
// Code-Switch Schedule & Proof Wire Serialization
// ============================================================================

std::vector<CodeSwitchStepShape> compute_code_switch_schedule(uint64_t k_msg,
                                                              uint64_t b_tail,
                                                              uint32_t rate_inv,
                                                              const RegimeParams& regime) {
    ARCHZKP_CHECK(is_pow2_u64(k_msg));
    ARCHZKP_CHECK(b_tail <= k_msg);
    ARCHZKP_CHECK(is_pow2_u64(rate_inv) && rate_inv >= 2U);
    const uint32_t fold = regime.code_switch_fold;
    ARCHZKP_CHECK(is_pow2_u64(fold) && fold >= 2U);

    const uint32_t tree_q_pcs = regime.q_pcs_for_rate(rate_inv);
    std::vector<CodeSwitchStepShape> sched;
    uint64_t k_cur = k_msg;
    uint64_t b_cur = b_tail;
    // Stop recursion when k_cur <= code_switch_base_limit OR k_next < zk_min_next
    // (preserving Vandermonde ZK rank, and enforcing n_next >= 4096 across all production fold rounds).
    const uint64_t prod_min_k_next =
        (regime.target_security_bits > 0U)
            ? ((4096ULL + static_cast<uint64_t>(rate_inv) - 1ULL) / static_cast<uint64_t>(rate_inv))
            : 0ULL;
    const uint64_t zk_min_next = std::max<uint64_t>(static_cast<uint64_t>(tree_q_pcs) + 2ULL, prod_min_k_next);
    while (k_cur > static_cast<uint64_t>(regime.code_switch_base_limit)) {
        if (k_cur < static_cast<uint64_t>(fold)) break;
        const uint64_t k_next = k_cur / static_cast<uint64_t>(fold);
        if (k_next < zk_min_next) break;
        const uint64_t b_next = (b_cur + static_cast<uint64_t>(fold) - 1ULL) / static_cast<uint64_t>(fold);
        CodeSwitchStepShape step;
        step.fold_factor = fold;
        step.k_cur = k_cur;
        step.k_next = k_next;
        step.b_cur = b_cur;
        step.b_next = b_next;
        step.n_cur = k_cur * static_cast<uint64_t>(rate_inv);
        step.n_next = k_next * static_cast<uint64_t>(rate_inv);
        sched.push_back(step);
        k_cur = k_next;
        b_cur = b_next;
    }
    return sched;
}

std::vector<CodeSwitchStepShape> compute_code_switch_schedule(const JointMatrixLayout& layout,
                                                              const RegimeParams& regime) {
    return compute_code_switch_schedule(layout.k_msg, layout.b_tail, layout.rate_inv, regime);
}

std::vector<CodeSwitchStepShape> compute_code_switch_schedule(uint64_t k_msg,
                                                              const RegimeParams& regime) {
    return compute_code_switch_schedule(k_msg, 0ULL, regime.rs_rate_inv, regime);
}

detail::PcsU0Staging detail::plan_pcs_u0_staging(uint64_t rows, uint64_t row_bytes, bool dense_resident,
                                                size_t compact_segments, unsigned weight_rows,
                                                uint64_t budget) noexcept {
    PcsU0Staging staging;
    staging.bytes = weight_rows * rows * sizeof(ExtField);
    if (dense_resident || rows == 0 || row_bytes == 0) return staging;

    if (compact_segments != 0) {
        // Direct narrow-codec combiner reads resident compact segments in place (zero 64-bit Fp staging!)
        // and streams any host-backed segments through at most 64 MiB compact staging + per-row descriptors.
        staging.bytes += std::min<uint64_t>(kCompactDecodeBytes, rows * row_bytes);
        staging.bytes += rows * 64ULL;
        const uint64_t descriptors = 2 * compact_segments + 1;
        if (descriptors > kInlineCompactSegments) staging.bytes += descriptors * kCompactDescriptorBytes;
        return staging;
    }
    constexpr uint64_t kTarget = 2ULL << 30;
    const uint64_t slot_budget = budget > staging.bytes ? budget - staging.bytes : 0;
    const uint64_t rows_in_budget = std::min(kTarget, slot_budget) / row_bytes;
    if (rows <= rows_in_budget) {
        staging.rows = rows;
        staging.slots = 1;
    } else if (rows_in_budget >= 2) {
        staging.rows = rows_in_budget / 2;
        staging.slots = 2;
    } else {
        staging.rows = 1;
        staging.slots = 1;
    }
    staging.bytes += staging.slots * staging.rows * row_bytes;
    return staging;
}

namespace {

uint64_t pcs_b0_rows_bytes(const JointMatrixLayout& layout) noexcept {
    const uint64_t b0_rows = (layout.b_tail > 0ULL) ? (layout.k_poly + 3ULL * layout.k_msg) : (3ULL * layout.k_msg);
    return (b0_rows + (layout.has_periodic_mask ? layout.n_zk_code : 0ULL)) * sizeof(ExtField);
}

uint64_t pcs_fold_workspace_bytes(const CodeSwitchStepShape& step) noexcept {
    const uint64_t l_cur = step.l_cur();
    const uint64_t l_next = step.l_next();
    const uint64_t f_next = static_cast<uint64_t>(step.fold_factor) * l_next;
    const uint64_t mat = (static_cast<uint64_t>(step.fold_factor) + 1ULL) * l_next * sizeof(ExtField);
    const uint64_t coeffs_kmsg = (static_cast<uint64_t>(step.fold_factor) + 1ULL) * step.k_next * sizeof(ExtField);
    // Split u/q deinterleave frees d_u_cur_ & d_q_cur_ before aux commit and avoids full-size d_u_alt_.
    const uint64_t deint_delta = mat + (f_next - l_cur) * sizeof(ExtField) + (256ULL << 20);
    const uint64_t aux_ws = ((step.b_next > 0ULL) ? 3ULL : 2ULL) * coeffs_kmsg +
                            step.n_next * sizeof(Digest256) + (512ULL << 20);
    const uint64_t post_deint_delta = (2ULL * f_next + l_next - 2ULL * l_cur) * sizeof(ExtField);
    return std::max(deint_delta, post_deint_delta + aux_ws);
}

}  // namespace

uint64_t detail::pcs_b0_min_workspace_bytes(const JointMatrixLayout& layout) noexcept {
    // The CUDA committer checks its free-memory floor after b0 is allocated.
    const uint64_t b0 = layout.k_poly * sizeof(ExtField);
    return kB0Headroom + std::max<uint64_t>(pcs_b0_rows_bytes(layout) + sizeof(Digest256),
                                          b0 + kB0MinUsableBytes + 1);
}

uint64_t estimate_pcs_online_late_workspace_bytes(std::span<const JointMatrixLayout* const> layouts,
                                                  const RegimeParams& regime) {
    uint64_t live_state = 0;
    uint64_t peak = 0;
    const auto sliced_b0 = [](const JointMatrixLayout& layout) {
        const uint64_t sliced = detail::kB0Headroom + pcs_b0_rows_bytes(layout) +
            std::min(layout.n_code, detail::kB0SliceLeaves) * sizeof(Digest256);
        return std::max(sliced, detail::pcs_b0_min_workspace_bytes(layout));
    };
    // Step 2 retains b0 and q for each completed tree. Reserve a full leaf slice
    // for the current tree. Larger GPU heaps and codewords are opportunistic.
    for (const auto* layout : layouts) {
        if (layout->k_msg < 2048) continue;
        peak = std::max(peak, live_state + sliced_b0(*layout));
        live_state += 2 * layout->k_poly * sizeof(ExtField);
    }

    // Step 3 retains b0. Fold heaps and coefficient snapshots may stay on device
    // only if they leave the reserved workspace for the remaining folds.
    for (const auto* layout : layouts) {
        if (layout->k_msg < 2048) continue;
        const uint64_t row_bytes = layout->k_data * (layout->is_ext ? sizeof(ExtField) : sizeof(Fp));
        const auto staging = detail::plan_pcs_u0_staging(layout->m_rows, row_bytes, false,
                                                         layout->is_ext ? 0 : layout->tables.size());
        const uint64_t vec = layout->k_poly * sizeof(ExtField);
        peak = std::max(peak, live_state + vec + staging.bytes);
        const auto schedule = compute_code_switch_schedule(*layout, regime);
        if (!schedule.empty()) {
            peak = std::max(peak, live_state + vec + pcs_fold_workspace_bytes(schedule.front()));
        }
        live_state -= vec;
    }

    // Step 4 can rebuild a dropped b0 tree with the same sliced workspace.
    for (const auto* layout : layouts) {
        if (layout->k_msg < 2048) continue;
        const uint64_t vec = layout->k_poly * sizeof(ExtField);
        peak = std::max(peak, live_state - vec + sliced_b0(*layout));
        live_state -= vec;
    }
    return peak;
}

void RowMergeSumCheckProof::serialize(BinaryWriter& w) const {
    if (has_row_sum_shown) {
        write_ext_le(w, row_sum_shown);
    }
    if (!round_evals.empty()) {
        if (is_masked) {
            write_ext_le(w, hs);
        }
        for (const auto& r : round_evals) {
            write_ext_le(w, r[0]);
            write_ext_le(w, r[1]);
        }
    }
}

RowMergeSumCheckProof RowMergeSumCheckProof::deserialize(BinaryReader& r,
                                                         uint32_t log2_m_rows,
                                                         bool is_masked,
                                                         bool has_row_sum_shown) {
    RowMergeSumCheckProof p;
    p.is_masked = is_masked;
    p.has_row_sum_shown = has_row_sum_shown;
    if (has_row_sum_shown) {
        p.row_sum_shown = read_ext_canonical(r);
    }
    if (log2_m_rows > 0U) {
        if (is_masked) {
            p.hs = read_ext_canonical(r);
        }
        p.round_evals.resize(log2_m_rows);
        for (uint32_t j = 0; j < log2_m_rows; ++j) {
            p.round_evals[j][0] = read_ext_canonical(r);
            p.round_evals[j][1] = read_ext_canonical(r);
        }
    }
    return p;
}

size_t CodeSwitchRoundProof::exact_wire_bytes(uint32_t fold_factor,
                                              uint64_t n_next,
                                              uint32_t cap_depth,
                                              uint32_t q_pcs) noexcept {
    const uint32_t logf = log2_exact_u64(fold_factor);
    const uint32_t depth = log2_exact_u64(n_next);
    const size_t fixed_hdr = 32ULL + static_cast<size_t>(logf) * 48ULL + 24ULL;
    const size_t merkle_bytes = CapMerkleOpening::exact_wire_bytes(depth, cap_depth, q_pcs);
    const size_t cells_bytes = static_cast<size_t>(q_pcs) * static_cast<size_t>(fold_factor + 1U) * 24ULL;
    return fixed_hdr + merkle_bytes + cells_bytes;
}

void CodeSwitchRoundProof::serialize(BinaryWriter& w) const {
    ARCHZKP_CHECK(fold_sc_evals.size() == log2_fold);
    write_digest(w, root);
    for (const auto& r : fold_sc_evals) {
        write_ext_le(w, r[0]);
        write_ext_le(w, r[1]);
    }
    write_ext_le(w, tau_r);
    merkle.serialize(w);
    for (const auto& e : opened_cols) {
        write_ext_le(w, e);
    }
}

CodeSwitchRoundProof CodeSwitchRoundProof::deserialize(BinaryReader& r,
                                                       uint32_t fold_factor,
                                                       uint64_t k_next,
                                                       uint64_t n_next,
                                                       uint32_t cap_depth,
                                                       uint32_t q_pcs) {
    CodeSwitchRoundProof p;
    p.fold_factor = fold_factor;
    p.log2_fold = log2_exact_u64(fold_factor);
    p.k_next = k_next;
    p.n_next = n_next;
    p.root = read_digest(r);
    p.fold_sc_evals.resize(p.log2_fold);
    for (uint32_t b = 0; b < p.log2_fold; ++b) {
        p.fold_sc_evals[b][0] = read_ext_canonical(r);
        p.fold_sc_evals[b][1] = read_ext_canonical(r);
    }
    p.tau_r = read_ext_canonical(r);
    p.merkle = CapMerkleOpening::deserialize(r, log2_exact_u64(n_next), cap_depth, q_pcs);
    p.opened_cols.resize(static_cast<size_t>(q_pcs) * static_cast<size_t>(fold_factor + 1U));
    for (auto& e : p.opened_cols) {
        e = read_ext_canonical(r);
    }
    return p;
}

size_t TreeOpeningProof::exact_wire_bytes(const JointMatrixLayout& layout,
                                          const RegimeParams& regime,
                                          bool has_mask_tree_in_session,
                                          bool has_explicit_v0) noexcept {
    const uint32_t q_t = regime.q_pcs_for_rate(layout.rate_inv);
    const uint32_t cap_t = regime.cap_depth_for_rate(layout.rate_inv);
    size_t total = 0;
    total += RowMergeSumCheckProof::exact_wire_bytes(
        layout.log2_m_rows, has_mask_tree_in_session, has_explicit_v0);
    total += 32ULL;  // b0_root
    if (layout.has_static_ood_anchor) total += 24ULL;  // b0_static_ood (B_{0,t}(z_static))
    if (has_explicit_v0) total += 24ULL;  // v0_claim
    total += static_cast<size_t>(regime.num_ood_samples) * 24ULL;  // ood_evals (II.1)

    const auto sched = compute_code_switch_schedule(layout, regime);
    uint64_t l_base = layout.k_poly;
    for (const auto& st : sched) {
        total += CodeSwitchRoundProof::exact_wire_bytes(st.fold_factor, st.n_next, cap_t, q_t);
        l_base = st.l_next();
    }
    total += static_cast<size_t>(l_base) * 24ULL;  // base_poly

    total += CapMerkleOpening::exact_wire_bytes(layout.tree_depth, cap_t, q_t);
    total += static_cast<size_t>(q_t) * static_cast<size_t>(layout.m_rows) * (layout.is_ext ? 24ULL : 8ULL);
    if (layout.has_periodic_mask) {
        total += static_cast<size_t>(q_t) * 24ULL;  // master_opened_periodic
    }

    total += CapMerkleOpening::exact_wire_bytes(layout.tree_depth, cap_t, q_t);
    total += static_cast<size_t>(q_t) * 24ULL;  // b0_opened
    if (layout.has_periodic_mask) {
        total += static_cast<size_t>(q_t) * 24ULL;  // b1_opened
    }
    return total;
}

void TreeOpeningProof::serialize(BinaryWriter& w) const {
    row_merge_sc.serialize(w);
    write_digest(w, b0_root);
    for (const auto& e : b0_static_ood) {
        write_ext_le(w, e);
    }
    if (has_explicit_v0) {
        write_ext_le(w, v0_claim);
    }
    for (const auto& e : ood_evals) {
        write_ext_le(w, e);
    }
    for (const auto& rd : rounds) {
        rd.serialize(w);
    }
    for (const auto& e : base_poly) {
        write_ext_le(w, e);
    }
    master_merkle.serialize(w);
    for (const auto& x : master_opened_fp) write_fp_le(w, x);
    for (const auto& e : master_opened_ext) write_ext_le(w, e);
    for (const auto& e : master_opened_periodic) write_ext_le(w, e);
    b0_merkle.serialize(w);
    for (const auto& e : b0_opened) write_ext_le(w, e);
    for (const auto& e : b1_opened) write_ext_le(w, e);
}

TreeOpeningProof TreeOpeningProof::deserialize(BinaryReader& r,
                                               const JointMatrixLayout& layout,
                                               const RegimeParams& regime,
                                               bool has_mask_tree_in_session,
                                               bool has_explicit_v0) {
    const uint32_t q_t = regime.q_pcs_for_rate(layout.rate_inv);
    const uint32_t cap_t = regime.cap_depth_for_rate(layout.rate_inv);
    TreeOpeningProof p;
    p.has_explicit_v0 = has_explicit_v0;
    p.row_merge_sc = RowMergeSumCheckProof::deserialize(
        r, layout.log2_m_rows, has_mask_tree_in_session, has_explicit_v0);
    p.b0_root = read_digest(r);
    if (layout.has_static_ood_anchor) {
        p.b0_static_ood.resize(1);
        p.b0_static_ood[0] = read_ext_canonical(r);
    }
    if (has_explicit_v0) {
        p.v0_claim = read_ext_canonical(r);
    }
    p.ood_evals.resize(regime.num_ood_samples);
    for (auto& e : p.ood_evals) {
        e = read_ext_canonical(r);
    }
    const auto sched = compute_code_switch_schedule(layout, regime);
    uint64_t l_base = layout.k_poly;
    p.rounds.reserve(sched.size());
    for (const auto& st : sched) {
        p.rounds.push_back(CodeSwitchRoundProof::deserialize(
            r, st.fold_factor, st.k_next, st.n_next, cap_t, q_t));
        l_base = st.l_next();
    }
    p.base_poly.resize(static_cast<size_t>(l_base));
    for (auto& e : p.base_poly) e = read_ext_canonical(r);

    p.master_merkle = CapMerkleOpening::deserialize(r, layout.tree_depth, cap_t, q_t);
    if (!layout.is_ext) {
        p.master_opened_fp.resize(static_cast<size_t>(q_t) * static_cast<size_t>(layout.m_rows));
        for (auto& x : p.master_opened_fp) x = read_fp_canonical(r);
    } else {
        p.master_opened_ext.resize(static_cast<size_t>(q_t) * static_cast<size_t>(layout.m_rows));
        for (auto& e : p.master_opened_ext) e = read_ext_canonical(r);
    }
    if (layout.has_periodic_mask) {
        p.master_opened_periodic.resize(q_t);
        for (auto& e : p.master_opened_periodic) e = read_ext_canonical(r);
    }
    p.b0_merkle = CapMerkleOpening::deserialize(r, layout.tree_depth, cap_t, q_t);
    p.b0_opened.resize(q_t);
    for (auto& e : p.b0_opened) e = read_ext_canonical(r);
    if (layout.has_periodic_mask) {
        p.b1_opened.resize(q_t);
        for (auto& e : p.b1_opened) e = read_ext_canonical(r);
    }
    return p;
}

size_t BatSigmaPcsProof::exact_wire_bytes(std::span<const JointMatrixLayout> layouts,
                                          const RegimeParams& regime) noexcept {
    size_t total = 24ULL + 8ULL;  // tau_init + pow_nonce
    bool has_mask_tree = false;
    uint64_t k_zk = 0;
    for (const auto& lay : layouts) {
        if (lay.has_periodic_mask) {
            has_mask_tree = true;
            k_zk = lay.k_zk;
        }
    }
    total += static_cast<size_t>(k_zk) * 24ULL;  // m_blind
    for (size_t t = 0; t < layouts.size(); ++t) {
        const bool has_v0 = (t + 1 < layouts.size());
        total += TreeOpeningProof::exact_wire_bytes(layouts[t], regime, has_mask_tree, has_v0);
    }
    return total;
}

void BatSigmaPcsProof::serialize(BinaryWriter& w) const {
    write_ext_le(w, tau_init);
    for (const auto& e : m_blind) write_ext_le(w, e);
    w.write_u64_le(pow_nonce);
    for (const auto& tp : tree_proofs) tp.serialize(w);
}

BatSigmaPcsProof BatSigmaPcsProof::deserialize(BinaryReader& r,
                                               std::span<const JointMatrixLayout> layouts,
                                               const RegimeParams& regime) {
    BatSigmaPcsProof p;
    p.tau_init = read_ext_canonical(r);
    bool has_mask_tree = false;
    uint64_t k_zk = 0;
    for (const auto& lay : layouts) {
        if (lay.has_periodic_mask) {
            has_mask_tree = true;
            k_zk = lay.k_zk;
        }
    }
    p.m_blind.resize(static_cast<size_t>(k_zk));
    for (auto& e : p.m_blind) e = read_ext_canonical(r);
    p.pow_nonce = r.read_u64_le();
    p.tree_proofs.reserve(layouts.size());
    for (size_t t = 0; t < layouts.size(); ++t) {
        const bool has_v0 = (t + 1 < layouts.size());
        p.tree_proofs.push_back(TreeOpeningProof::deserialize(r, layouts[t], regime, has_mask_tree, has_v0));
    }
    return p;
}

// ============================================================================
// ProverPcsSession
// ============================================================================

ProverPcsSession::ProverPcsSession(const RegimeParams& regime, const Seed256& session_seed, bool prefer_cuda)
    : regime_(regime), session_seed_(session_seed), prefer_cuda_(prefer_cuda) {}

uint32_t ProverPcsSession::register_tree(const JointMasterTree* tree, Transcript* tr) {
    ARCHZKP_CHECK(!finalized_);
    ARCHZKP_CHECK(tree != nullptr);
    tree->layout().validate(regime_);
    if (tree->layout().has_static_ood_anchor) {
        ARCHZKP_CHECK(tree->static_ood_evals().size() == static_cast<size_t>(tree->layout().m_rows));
    } else {
        ARCHZKP_CHECK(tree->static_ood_evals().empty());
    }
    const uint32_t idx = static_cast<uint32_t>(trees_.size());
    if (tree->layout().has_periodic_mask) {
        if (mask_tree_idx_ != UINT32_MAX) {
            throw std::invalid_argument("ProverPcsSession supports at most 1 periodic mask-bearing tree");
        }
        mask_tree_idx_ = idx;
    }
    trees_.push_back(tree);
    if (tr != nullptr) {
        tree->layout().absorb_into(*tr, "pcs_reg/t" + std::to_string(idx));
        tr->absorb_digest("pcs_reg/t" + std::to_string(idx) + "/root", tree->root());
        if (tree->layout().has_static_ood_anchor) {
            tr->absorb_ext_vec("pcs_reg/t" + std::to_string(idx) + "/static_ood_evals", tree->static_ood_evals());
        }
    }
    return idx;
}

const JointMasterTree& ProverPcsSession::tree(uint32_t tree_idx) const {
    if (tree_idx >= trees_.size()) {
        throw std::out_of_range("ProverPcsSession::tree: index out of range");
    }
    return *trees_[tree_idx];
}

uint64_t ProverPcsSession::max_mask_slots() const noexcept {
    if (mask_tree_idx_ == UINT32_MAX) return 0ULL;
    return trees_[mask_tree_idx_]->layout().max_usable_mask_slots(regime_);
}

uint32_t ProverPcsSession::alloc_mask_slots(size_t count) {
    ARCHZKP_CHECK(!finalized_);
    if (count == 0) return next_mask_slot_;
    if (mask_tree_idx_ == UINT32_MAX) {
        throw std::runtime_error("Cannot allocate scalar mask slots without a periodic-mask tree");
    }
    const uint64_t cap = max_mask_slots();
    if (static_cast<uint64_t>(next_mask_slot_) > cap ||
        static_cast<uint64_t>(count) > cap - static_cast<uint64_t>(next_mask_slot_)) {
        throw std::runtime_error("Periodic scalar mask bank capacity exceeded (need larger periodic_mask_n_zk)");
    }
    const uint32_t base = next_mask_slot_;
    next_mask_slot_ += static_cast<uint32_t>(count);
    return base;
}

ExtField ProverPcsSession::get_mask_value(uint32_t slot) const {
    if (mask_tree_idx_ == UINT32_MAX || slot >= next_mask_slot_) {
        throw std::out_of_range("ProverPcsSession::get_mask_value: invalid slot");
    }
    return trees_[mask_tree_idx_]->periodic_mask_coeffs()[slot];
}

HiddenScalarRef ProverPcsSession::mask_scalar(ExtField value, ExtField factor) {
    const uint32_t slot = alloc_mask_slots(1);
    const ExtField m = get_mask_value(slot);
    return HiddenScalarRef{slot, value + factor * m, factor};
}

void ProverPcsSession::add_claim(LinearForm claim) {
    ARCHZKP_CHECK(!finalized_);
    claims_.push_back(std::move(claim));
}

void ProverPcsSession::add_open_public_claim(uint32_t tree_idx,
                                             uint32_t table_id,
                                             std::span<const ExtField> point,
                                             ExtField v_pub) {
    LinearForm f;
    f.add_table_eval(tree_idx, table_id, point, ExtField::one());
    f.add_const(-v_pub);
    add_claim(std::move(f));
}

BatSigmaPcsProof ProverPcsSession::finalize_and_prove(Transcript& tr) {
    ARCHZKP_CHECK(!finalized_);
    ARCHZKP_CHECK(!trees_.empty());

    const bool prof_on = archzkp_profile_enabled();
    std::chrono::steady_clock::time_point prof_t_start{}, prof_t_s1_0{}, prof_t_s2_0{}, prof_t_s3_0{},
        prof_t_s4_0{}, prof_t_pow1{}, prof_t_mopen1{}, prof_t_fopen1{};
    double prof_step1_rowmerge_ms = 0.0;
    double prof_step2_b0_ms = 0.0;
    double prof_step3_cs_ms = 0.0;
    double prof_step4_pow_ms = 0.0;
    double prof_step4_mopen_ms = 0.0;
    double prof_step4_fopen_ms = 0.0;
    double prof_step4_b0open_ms = 0.0;
    std::vector<double> prof_rm_t, prof_b0_t, prof_cs_t, prof_mopen_t;
    if (prof_on) {
        prof_t_start = std::chrono::steady_clock::now();
        prof_rm_t.assign(trees_.size(), 0.0);
        prof_b0_t.assign(trees_.size(), 0.0);
        prof_cs_t.assign(trees_.size(), 0.0);
        prof_mopen_t.assign(trees_.size(), 0.0);
    }

    const size_t num_trees = trees_.size();
    const bool has_mask = has_mask_tree();
    const size_t k_zk = has_mask ? static_cast<size_t>(trees_[mask_tree_idx_]->layout().k_zk) : 0ULL;

    // Capture user mask slot boundary BEFORE allocating internal RowMergeSumCheck slots (M-5)!
    const uint32_t user_mask_slots = next_mask_slot_;

    // Reserve mask slots needed by RowMergeSumCheck BEFORE setting finalized_ = true!
    std::vector<uint32_t> tree_sum_slots(num_trees, UINT32_MAX);
    std::vector<uint32_t> tree_u_slots(num_trees, UINT32_MAX);
    if (has_mask) {
        for (size_t t = 0; t < num_trees; ++t) {
            if (t + 1 < num_trees) {
                tree_sum_slots[t] = alloc_mask_slots(1);
            }
            const uint32_t ell_r = trees_[t]->layout().log2_m_rows;
            if (ell_r > 0U) {
                tree_u_slots[t] = alloc_mask_slots(static_cast<size_t>(2U * ell_r + 1U));
            }
        }
    }
    finalized_ = true;

    // Step 0: Bind session metadata, roots, AND complete LinearForm claims before squeezing chi (C-1)!
    tr.absorb_u64("pcs/num_trees", num_trees);
    tr.absorb_u64("pcs/regime", static_cast<uint64_t>(regime_.regime));
    tr.absorb_u64("pcs/q_pcs", regime_.q_pcs);
    tr.absorb_u64("pcs/online_rs_rate_inv", regime_.online_rs_rate_inv);
    tr.absorb_u64("pcs/online_q_pcs", regime_.online_q_pcs);
    tr.absorb_u64("pcs/pow_bits", regime_.pow_bits);
    tr.absorb_u64("pcs/num_ood", regime_.num_ood_samples);
    tr.absorb_u64("pcs/num_claims", claims_.size());
    for (size_t t = 0; t < num_trees; ++t) {
        trees_[t]->layout().absorb_into(tr, "pcs/t" + std::to_string(t));
        tr.absorb_digest("pcs/t" + std::to_string(t) + "/root", trees_[t]->root());
        if (trees_[t]->layout().has_static_ood_anchor) {
            tr.absorb_ext_vec("pcs/t" + std::to_string(t) + "/static_ood_evals", trees_[t]->static_ood_evals());
        }
    }
    for (size_t ci = 0; ci < claims_.size(); ++ci) {
        absorb_linear_form(tr, "pcs/cl" + std::to_string(ci), claims_[ci]);
    }

    const ExtField chi = tr.squeeze_ext("pcs/bat_sigma_chi");

    // Accumulate all claims weighted by chi^i
    ExtField c0 = ExtField::zero();
    std::vector<ExtField> mc_base(k_zk, ExtField::zero());
    std::vector<std::vector<TensorMatrixTerm>> tree_tensors(num_trees);
    std::vector<std::vector<DenseMatrixTerm>> tree_denses(num_trees);

    ExtField chi_pow = ExtField::one();
    for (const auto& cl : claims_) {
        c0 += chi_pow * cl.const_term;
        for (const auto& [slot, coeff] : cl.mask_terms) {
            ARCHZKP_CHECK(has_mask && slot < user_mask_slots);
            mc_base[slot] += chi_pow * coeff;
        }
        for (const auto& tm : cl.table_terms) {
            ARCHZKP_CHECK(tm.tree_idx < num_trees);
            TensorMatrixTerm tt;
            trees_[tm.tree_idx]->layout().table_point_to_tensor_weights(
                tm.table_id, tm.point, tt.row_start, tt.eq_row, tt.full_col_point);
            tt.scale = chi_pow * tm.coeff;
            tree_tensors[tm.tree_idx].push_back(std::move(tt));
        }
        for (const auto& dm : cl.bilinear_terms) {
            ARCHZKP_CHECK(dm.tree_idx < num_trees);
            const auto& lay = trees_[dm.tree_idx]->layout();
            ARCHZKP_CHECK(dm.q_row.size() == lay.m_rows && dm.q_col.size() == lay.k_data);
            tree_denses[dm.tree_idx].push_back(DenseMatrixTerm{dm.q_row, dm.q_col, chi_pow * dm.coeff});
        }
        chi_pow *= chi;
    }

    const ExtField tg_all = -c0;  // sum_t <W_t, A_t> + <mc_base, M_short> == tg_all

    // Compute exact partial matrix sum S_t = <W_t, A_t> for each tree t < num_trees - 1
    BatSigmaPcsProof proof;
    proof.tree_proofs.resize(num_trees);

    ExtField sum_s_shown_prev = ExtField::zero();
    std::vector<RowMergeOutcome> rm_outcomes(num_trees);
    std::vector<ExtField> tg_tree(num_trees, ExtField::zero());
    std::vector<std::vector<ExtField>> mc_tree(num_trees, std::vector<ExtField>(k_zk, ExtField::zero()));

    // Step 1: Per-tree Row-Merge ZK Sum-Check (single-pass deduplicated GPU/OpenMP row projections!)
    if (prof_on) prof_t_s1_0 = std::chrono::steady_clock::now();
#if defined(ARCHZKP_CUDA_ENABLED)
    // Re-promote evicted compact master trees (e.g., Tree 0 ST_W = 25.8 GiB in Batch Stage B or after
    // IOPs finish) and upload host-backed ExtField trees (e.g., Tree 2, 5.23 GiB) ONCE before Step 1
    // RowMerge so RowMerge, CodeSwitch::form_u0, and Step-4 open_columns share 1 PCIe sweep instead of 3!
    // Auto-evicted via evict_compact_if_needed if downstream Step-2/3 PCS workspace ever tightens.
    std::vector<std::shared_ptr<void>> temp_ext_gpu(num_trees);
    if (prefer_cuda_ && is_cuda_available()) {
        cuda::cuda_release_compact_decode_scratch();
        for (size_t t = 0; t < num_trees; ++t) {
            const auto& lay = trees_[t]->layout();
            if (lay.is_ext) continue;
            const auto* cs = trees_[t]->compact_source();
            if (cs == nullptr) continue;
            const size_t total_elems = static_cast<size_t>(lay.m_rows * lay.k_data);
            if (total_elems == 0) continue;
            size_t host_bytes = 0;
            {
                const auto read = cs->lock_device_segments_in_range(0, total_elems);
                for (const auto& seg : read.segments()) {
                    if (seg.codec != CompactFpRowSource::Codec::IMPLICIT_ZERO &&
                        seg.device_bytes == nullptr && !seg.bytes.empty()) {
                        host_bytes += seg.bytes.size();
                    }
                }
            }
            if (host_bytes < (16ULL << 20)) continue;
            // try_promote_compact_range_to_device coalesces overlapping host segments and atomically
            // checks >= 16 GiB post-upload VRAM headroom before allocating a single byte.
            (void)cs->try_promote_compact_range_to_device(0, total_elems, 16ULL << 30);
        }
        for (size_t t = 0; t < num_trees; ++t) {
            const auto& lay = trees_[t]->layout();
            if (!lay.is_ext || trees_[t]->device_data_ext() != nullptr) continue;
            const auto dext = trees_[t]->data_ext();
            if (dext.size() * sizeof(ExtField) < (1ULL << 20)) continue;
            temp_ext_gpu[t] = cuda::cuda_upload_temp_ext_buffer(dext, 12ULL << 30);
        }
    }
    const auto eff_d_ext_for = [&](size_t t) noexcept -> const ExtField* {
        if (const ExtField* d = trees_[t]->device_data_ext()) return d;
        return static_cast<const ExtField*>(temp_ext_gpu[t].get());
    };
#endif
    // Detect shared backing data matrices (e.g. Replica Link master + replica) to deduplicate a_proj RowDots!
    bool has_shared_backing_trees = false;
    for (size_t t1 = 0; t1 < num_trees && !has_shared_backing_trees; ++t1) {
        const auto& l1 = trees_[t1]->layout();
        const void* p1 = tree_row_source_identity(*trees_[t1]);
        if (p1 == nullptr) continue;
        for (size_t t2 = t1 + 1; t2 < num_trees; ++t2) {
            const auto& l2 = trees_[t2]->layout();
            const void* p2 = tree_row_source_identity(*trees_[t2]);
            if (p1 == p2 && l1.is_ext == l2.is_ext && l1.m_rows == l2.m_rows && l1.k_data == l2.k_data) {
                has_shared_backing_trees = true;
                break;
            }
        }
    }
    SharedRowDotsCache shared_dots_cache;

    std::vector<TreeClaimCache> tree_caches(num_trees);
    for (size_t t = 0; t < num_trees; ++t) {
        std::chrono::steady_clock::time_point trm0{};
        if (prof_on) trm0 = std::chrono::steady_clock::now();
        const auto& lay = trees_[t]->layout();
        auto& tp = proof.tree_proofs[t];
        const bool is_non_last = (t + 1 < num_trees);
        tp.has_explicit_v0 = is_non_last;
        tp.row_merge_sc.has_row_sum_shown = is_non_last;

        const bool need_a_proj = is_non_last || (lay.log2_m_rows > 0U);
        tree_caches[t] = build_tree_claim_cache(
            *trees_[t], tree_tensors[t], tree_denses[t], need_a_proj, prefer_cuda_,
            has_shared_backing_trees ? &shared_dots_cache : nullptr
#if defined(ARCHZKP_CUDA_ENABLED)
            , eff_d_ext_for(t)
#endif
        );

        ExtField pub_c_t = ExtField::zero();
        ExtField diff_pub_minus_c_t = ExtField::zero();

        if (is_non_last) {
            // Exact S_t = sum_{cc} <q_row, a_proj> directly from precomputed projections (zero matrix rescan!)
            ExtField s_t = ExtField::zero();
            const size_t m_act = static_cast<size_t>(lay.m_rows);
            for (const auto& cc : tree_caches[t].cclaims) {
                s_t += ExtField::dot_n(std::span<const ExtField>(cc.q_row.data(), m_act),
                                       std::span<const ExtField>(cc.a_proj.data(), m_act));
            }

            if (has_mask) {
                const ExtField m_s = trees_[mask_tree_idx_]->periodic_mask_coeffs()[tree_sum_slots[t]];
                tp.row_merge_sc.row_sum_shown = s_t + m_s;
                diff_pub_minus_c_t = m_s;
            } else {
                tp.row_merge_sc.row_sum_shown = s_t;
                diff_pub_minus_c_t = ExtField::zero();
            }
            pub_c_t = tp.row_merge_sc.row_sum_shown;
            sum_s_shown_prev += tp.row_merge_sc.row_sum_shown;
            tr.absorb_ext("pcs/t" + std::to_string(t) + "/row_sum_shown", tp.row_merge_sc.row_sum_shown);
        } else {
            // Last tree absorbs remainder: C_{T-1} = tg_all - sum_{k < T-1} S_k - <mc_base, M_short>
            pub_c_t = tg_all - sum_s_shown_prev;
            if (has_mask) {
                const auto m_coeffs = trees_[mask_tree_idx_]->periodic_mask_coeffs();
                ExtField diff = ExtField::dot_n(mc_base, m_coeffs);
                for (size_t k = 0; k + 1 < num_trees; ++k) {
                    diff -= m_coeffs[tree_sum_slots[k]];
                }
                diff_pub_minus_c_t = diff;
            }
        }

        std::vector<ExtField> u_vals;
        if (has_mask && lay.log2_m_rows > 0U) {
            const size_t cnt = static_cast<size_t>(2U * lay.log2_m_rows + 1U);
            const auto m_coeffs = trees_[mask_tree_idx_]->periodic_mask_coeffs();
            u_vals.assign(m_coeffs.begin() + tree_u_slots[t], m_coeffs.begin() + tree_u_slots[t] + static_cast<ptrdiff_t>(cnt));
        }

        rm_outcomes[t] = run_prover_row_merge_sumcheck(
            static_cast<uint32_t>(t), lay, std::move(tree_caches[t].cclaims),
            pub_c_t, diff_pub_minus_c_t, has_mask, tree_u_slots[t], u_vals, tp.row_merge_sc, tr);
        tree_caches[t].cclaims.clear();
        tree_caches[t].cclaims.shrink_to_fit();

        const ExtField inv_eps = rm_outcomes[t].eps_row.inv();
        tg_tree[t] = inv_eps * rm_outcomes[t].cur_end;

        if (has_mask) {
            if (lay.log2_m_rows > 0U) {
                PlainQuadHidingPoly::accumulate_mask_weights(
                    lay.log2_m_rows, tree_u_slots[t], rm_outcomes[t].gammas, inv_eps, mc_tree[t]);
            }
            if (is_non_last) {
                mc_tree[t][tree_sum_slots[t]] += rm_outcomes[t].pp_row;
            } else {
                for (size_t s = 0; s < k_zk; ++s) {
                    mc_tree[t][s] += rm_outcomes[t].pp_row * mc_base[s];
                }
                for (size_t k = 0; k + 1 < num_trees; ++k) {
                    mc_tree[t][tree_sum_slots[k]] -= rm_outcomes[t].pp_row;
                }
            }
        }
        if (prof_on) {
            prof_rm_t[t] = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - trm0).count();
        }
    }

    // Combine all trees' post-row-merge equations with powers of random rho_merge (prevents cross-tree cancellation!)
    const ExtField rho_merge = (num_trees > 1) ? squeeze_ext_nonzero(tr, "pcs/rho_merge") : ExtField::one();
    std::vector<ExtField> tree_scales(num_trees, ExtField::one());
    for (size_t t = 1; t < num_trees; ++t) {
        tree_scales[t] = tree_scales[t - 1] * rho_merge;
    }

    ExtField tg_final = ExtField::zero();
    std::vector<ExtField> mc_final(k_zk, ExtField::zero());
    for (size_t t = 0; t < num_trees; ++t) {
        tg_final += tree_scales[t] * tg_tree[t];
        for (size_t s = 0; s < k_zk; ++s) {
            mc_final[s] += tree_scales[t] * mc_tree[t][s];
        }
    }

    // Step 2: Sample & commit blinding polynomials B_{0, t} (and B_1 on mask tree)
    if (prof_on) {
        prof_t_s2_0 = std::chrono::steady_clock::now();
        prof_step1_rowmerge_ms = std::chrono::duration<double, std::milli>(prof_t_s2_0 - prof_t_s1_0).count();
    }
    // Hedge session_seed_ with current post-Step-1 transcript state to eliminate two-time-pad reuse of B_{0,t} / B_1.
    Seed256 hedged_session_seed{};
    {
        static constexpr char kPcsHedgeTag[] = "AZKP_PCS_SESS_HEDGE_V2";
        constexpr size_t kTagLen = sizeof(kPcsHedgeTag) - 1ULL;
        std::array<uint8_t, kTagLen + 32ULL> hedge_payload{};
        std::memcpy(hedge_payload.data(), kPcsHedgeTag, kTagLen);
        std::memcpy(hedge_payload.data() + kTagLen, tr.state().data(), 32ULL);
        hedged_session_seed = blake3_256_keyed(session_seed_, hedge_payload);
    }
    const PrfDeriver sess_prf(hedged_session_seed);
    std::vector<std::vector<ExtField>> b0_polys(num_trees);
    std::vector<ExtField> b1_poly;
    std::vector<AuxExtTree> b0_trees(num_trees);
    std::vector<std::vector<ExtField>> q_col_trees(num_trees);
    std::vector<std::vector<CodeSwitchStepShape>> all_sched(num_trees);
    for (size_t t = 0; t < num_trees; ++t) {
        all_sched[t] = compute_code_switch_schedule(trees_[t]->layout(), regime_);
    }
#if defined(ARCHZKP_CUDA_ENABLED)
    std::vector<cuda::CudaCodeSwitchWorkspace> cs_ws(num_trees);
    std::vector<std::shared_ptr<void>> b0_codewords(num_trees);
    const bool cuda_available = prefer_cuda_ && is_cuda_available();
    if (cuda_available) cuda::cuda_release_compact_decode_scratch();
    const auto evict_compact_if_needed = [&](uint64_t need) {
        if (cuda::cuda_query_free_vram_bytes() >= need) return;
        for (auto& te : temp_ext_gpu) {
            if (te) {
                te.reset();
                if (cuda::cuda_query_free_vram_bytes() >= need) return;
            }
        }
        for (const auto* tree : trees_) {
            if (tree->compact_source()) {
                // This releases only mutable device caches, including on const trees.
                const_cast<JointMasterTree*>(tree)->release_compact_device_cache();
                if (cuda::cuda_query_free_vram_bytes() >= need) return;
            }
        }
    };
    uint64_t fold_headroom = 0;
    uint64_t form_u0_bytes = 0;
    uint64_t active_u0_bytes = 0;
    uint64_t active_u0_staging = 0;
    uint64_t max_u0_staging = 0;
    std::vector<uint64_t> u0_staging(num_trees, 0);
    std::vector<uint64_t> pending_b0(num_trees + 1, 0);
    std::vector<uint64_t> pending_b0_state(num_trees + 1, 0);
    if (cuda_available) {
        for (size_t t = num_trees; t-- > 0;) {
            const auto& lay = trees_[t]->layout();
            pending_b0[t] = pending_b0[t + 1];
            pending_b0_state[t] = pending_b0_state[t + 1];
            if (lay.k_msg < 2048) continue;
            const uint64_t vec = lay.k_poly * sizeof(ExtField);
            pending_b0[t] = std::max(detail::pcs_b0_min_workspace_bytes(lay), 2 * vec + pending_b0[t]);
            pending_b0_state[t] += 2 * vec;  // Coefficients and q survive until Step 3.
            form_u0_bytes += vec;
            const auto& tree = *trees_[t];
            const auto* compact = tree.compact_source();
            const size_t segments = compact ? compact->segments_in_range(0, lay.m_rows * lay.k_data).size() : 0;
            const bool dense_resident = lay.is_ext ? tree.device_data_ext() != nullptr : tree.device_data_fp() != nullptr;
            const size_t row_bytes = lay.k_data * (lay.is_ext ? sizeof(ExtField) : sizeof(Fp));
            u0_staging[t] = detail::plan_pcs_u0_staging(lay.m_rows, row_bytes, dense_resident, segments).bytes;
            max_u0_staging = std::max(max_u0_staging, u0_staging[t]);
            const auto& sched = all_sched[t];
            if (!sched.empty()) fold_headroom = std::max(fold_headroom, pcs_fold_workspace_bytes(sched.front()));
        }
    }
#endif

    std::vector<ExtField> static_ood_zs(num_trees, ExtField::zero());
    proof.tau_init = ExtField::zero();
    for (size_t t = 0; t < num_trees; ++t) {
        std::chrono::steady_clock::time_point tb0{};
        if (prof_on) tb0 = std::chrono::steady_clock::now();
        const auto& lay = trees_[t]->layout();
        const size_t k_poly = static_cast<size_t>(lay.k_poly);
#if defined(ARCHZKP_CUDA_ENABLED)
        const size_t m_act = static_cast<size_t>(lay.m_rows);
#endif
        const uint32_t b0_stream = 0x10000000U | static_cast<uint32_t>(t);
        const uint32_t b0_tree_tag = 0x20000000U | static_cast<uint32_t>(t);

        std::span<const ExtField> b1_span;
        if (lay.has_periodic_mask) {
            b1_poly.resize(k_zk);
            const uint32_t b1_stream = 0x11000000U | static_cast<uint32_t>(t);
#if defined(ARCHZKP_CUDA_ENABLED)
            if (prefer_cuda_ && k_zk >= 4096 && is_cuda_available() &&
                cuda::cuda_query_free_vram_bytes() >= (512ULL << 20)) {
                cuda::cuda_fill_ext_stream_blinders(hedged_session_seed, b1_stream, 0ULL, b1_poly);
            } else
#endif
            {
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (k_zk >= 512)
#endif
                for (int64_t i = 0; i < static_cast<int64_t>(k_zk); ++i) {
                    b1_poly[static_cast<size_t>(i)] = sess_prf.derive_ext_blinder(b1_stream, static_cast<uint64_t>(i));
                }
            }
            b1_span = b1_poly;
        }

#if defined(ARCHZKP_CUDA_ENABLED)
        if (cuda_available && lay.k_msg >= 2048ULL) {
            const uint64_t vec = lay.k_poly * sizeof(ExtField);
            const uint64_t staging = std::max(active_u0_staging, u0_staging[t]);
            // Keep enough for all admitted u0 outputs, including outputs precomputed in pairs.
            const uint64_t min_free_after_state = active_u0_bytes + vec + staging + (8ULL << 20);
            evict_compact_if_needed(std::max(detail::pcs_b0_min_workspace_bytes(lay), 2 * vec + min_free_after_state));
            std::vector<ExtField> b1_cw;
            if (lay.has_periodic_mask) {
                b1_cw.resize(static_cast<size_t>(lay.n_zk_code));
                rs_encode_rows_ext_vram_safe(b1_poly, 1, k_zk, lay.rate_inv, b1_cw, true);
            }
            std::vector<cuda::FoldedTensorTerm> ft_terms;
            ft_terms.reserve(tree_caches[t].tensor_groups.size());
            for (const auto& tg : tree_caches[t].tensor_groups) {
                const ExtField row_dot =
                    ExtField::dot_n(rm_outcomes[t].w_row, std::span<const ExtField>(tg.q_row_orig.data(), m_act));
                const ExtField eff = tree_scales[t] * row_dot;
                if (!eff.is_zero()) {
                    ft_terms.push_back(cuda::FoldedTensorTerm{
                        tg.col_offset, tg.active_bits,
                        std::span<const ExtField>(tg.col_pt_data).first(tg.active_bits), eff});
                }
            }
            std::vector<std::pair<ExtField, std::span<const ExtField>>> fd_terms;
            fd_terms.reserve(tree_denses[t].size());
            for (const auto& dm : tree_denses[t]) {
                const ExtField row_dot = ExtField::dot_n(rm_outcomes[t].w_row, dm.q_row);
                const ExtField eff = tree_scales[t] * dm.scale * row_dot;
                if (!eff.is_zero()) {
                    fd_terms.emplace_back(eff, std::span<const ExtField>(dm.q_col));
                }
            }
            cuda::GpuCommitResult b0_res;
            ExtField b0_dot_q = ExtField::zero();
            const uint64_t min_free_for_step3 = std::max(
                pending_b0[t + 1], pending_b0_state[t + 1] + form_u0_bytes +
                                      std::max(fold_headroom, max_u0_staging));
            if (cs_ws[t].init_tree_b0_and_q(
                    lay, hedged_session_seed, b0_stream, b0_tree_tag, b1_cw,
                    ft_terms, fd_terms, /*allow_gpu_resident_tree=*/true, b0_res, b0_dot_q,
                    min_free_for_step3, min_free_after_state)) {
                active_u0_bytes += vec;
                active_u0_staging = staging;
                auto& bt = b0_trees[t];
                bt.tree_tag = b0_tree_tag;
                bt.num_rows = lay.has_periodic_mask ? 2U : 1U;
                bt.k_msg = lay.k_msg;
                bt.b_tail = lay.b_tail;
                bt.rate_inv = lay.rate_inv;
                bt.n_code = lay.n_code;
                bt.has_b1 = lay.has_periodic_mask;
                bt.n_zk_code = lay.has_periodic_mask ? lay.n_zk_code : 0ULL;
                bt.prf_seed = hedged_session_seed;
                bt.root = b0_res.root;
                bt.b1_cw = std::move(b1_cw);
                bt.tree_nodes = std::move(b0_res.host_tree_nodes);
                bt.tree_nodes_aligned = std::move(b0_res.host_tree_nodes_aligned);
                bt.gpu_tree_nodes = std::move(b0_res.gpu_tree_nodes);
                bt.gpu_tree_is_half = b0_res.gpu_tree_is_half;
                bt.host_merkle_tiles = std::move(b0_res.host_merkle_tiles);
                b0_codewords[t] = std::move(b0_res.gpu_data);
                proof.tree_proofs[t].b0_root = bt.root;
                tr.absorb_digest("pcs/t" + std::to_string(t) + "/b0_root", bt.root);
                if (lay.has_static_ood_anchor) {
                    const ExtField z_static = derive_static_ood_point(lay, trees_[t]->root());
                    static_ood_zs[t] = z_static;
                    const ExtField b0_static = cs_ws[t].eval_b0_ood(z_static);
                    proof.tree_proofs[t].b0_static_ood = {b0_static};
                    tr.absorb_ext("pcs/t" + std::to_string(t) + "/b0_static_ood", b0_static);
                } else {
                    proof.tree_proofs[t].b0_static_ood.clear();
                }
                tree_caches[t].tensor_groups.clear();
                tree_caches[t].tensor_groups.shrink_to_fit();
                proof.tau_init += b0_dot_q;
                if (prof_on) {
                    prof_b0_t[t] = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - tb0).count();
                }
                continue;
            }
        }
#endif

        b0_polys[t].resize(k_poly);
#if defined(ARCHZKP_CUDA_ENABLED)
        if (prefer_cuda_ && k_poly >= 4096 && is_cuda_available() &&
            cuda::cuda_query_free_vram_bytes() >= (512ULL << 20)) {
            cuda::cuda_fill_ext_stream_blinders(hedged_session_seed, b0_stream, 0ULL, b0_polys[t]);
        } else
#endif
        {
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (k_poly >= 512)
#endif
            for (int64_t i = 0; i < static_cast<int64_t>(k_poly); ++i) {
                b0_polys[t][static_cast<size_t>(i)] = sess_prf.derive_ext_blinder(b0_stream, static_cast<uint64_t>(i));
            }
        }

        b0_trees[t] = AuxExtTree::commit_b0_b1(
            b0_tree_tag, b0_polys[t], b1_span, lay.k_msg, lay.b_tail, lay.k_zk, lay.rate_inv, sess_prf, prefer_cuda_);
        proof.tree_proofs[t].b0_root = b0_trees[t].root;
        tr.absorb_digest("pcs/t" + std::to_string(t) + "/b0_root", b0_trees[t].root);
        if (lay.has_static_ood_anchor) {
            const ExtField z_static = derive_static_ood_point(lay, trees_[t]->root());
            static_ood_zs[t] = z_static;
            const ExtField b0_static = eval_univariate_ext_parallel(b0_polys[t], z_static);
            proof.tree_proofs[t].b0_static_ood = {b0_static};
            tr.absorb_ext("pcs/t" + std::to_string(t) + "/b0_static_ood", b0_static);
        } else {
            proof.tree_proofs[t].b0_static_ood.clear();
        }

        q_col_trees[t] = materialize_folded_q_col_from_cache(
            lay, tree_caches[t], tree_denses[t], rm_outcomes[t].w_row, tree_scales[t]);
        tree_caches[t].tensor_groups.clear();
        tree_caches[t].tensor_groups.shrink_to_fit();
        proof.tau_init += ExtField::dot_n(b0_polys[t], q_col_trees[t]);
        if (prof_on) {
            prof_b0_t[t] = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - tb0).count();
        }
    }
    if (has_mask) {
        proof.tau_init += ExtField::dot_n(b1_poly, mc_final);
    }

    tr.absorb_ext("pcs/tau_init", proof.tau_init);
    const ExtField lambda_init = squeeze_ext_nonzero(tr, "pcs/lambda_init");

    ExtField m_blind_dot_mc = ExtField::zero();
    if (has_mask) {
        const auto m_coeffs = trees_[mask_tree_idx_]->periodic_mask_coeffs();
        proof.m_blind.resize(k_zk);
        for (size_t i = 0; i < k_zk; ++i) {
            proof.m_blind[i] = b1_poly[i] + lambda_init * m_coeffs[i];
        }
        tr.absorb_ext_vec("pcs/m_blind", proof.m_blind);
        m_blind_dot_mc = ExtField::dot_n(proof.m_blind, mc_final);
    }

    // Step 3: Recursive 16x Fold + Code-Switch Commit & Fold Rounds (Pass 1)
    if (prof_on) {
        prof_t_s3_0 = std::chrono::steady_clock::now();
        prof_step2_b0_ms = std::chrono::duration<double, std::milli>(prof_t_s3_0 - prof_t_s2_0).count();
    }
    std::vector<std::vector<AuxExtTree>> fold_trees(num_trees);
    ExtField v0_sum_prev = ExtField::zero();

#if defined(ARCHZKP_CUDA_ENABLED)
    // Fuse Step-3 form_u0_fp sweeps for any two active GPU Fp trees sharing the exact same packed data_fp
    // (e.g. Replica Link master + replica: uploads 64 GiB data_fp ONCE over PCIe instead of TWICE!).
    std::vector<ExtField> precomputed_v0(num_trees, ExtField::zero());
    std::vector<bool> has_precomputed_v0(num_trees, false);
    if (cuda_available && num_trees >= 2) {
        for (size_t t0 = 0; t0 < num_trees; ++t0) {
            if (has_precomputed_v0[t0] || !cs_ws[t0].active()) continue;
            const auto& l0 = trees_[t0]->layout();
            const void* row_source = tree_row_source_identity(*trees_[t0]);
            if (l0.is_ext || l0.k_data == 0ULL || row_source == nullptr) continue;
            for (size_t t1 = t0 + 1; t1 < num_trees; ++t1) {
                if (has_precomputed_v0[t1] || !cs_ws[t1].active()) continue;
                const auto& l1 = trees_[t1]->layout();
                if (l1.is_ext || l1.m_rows != l0.m_rows || l1.k_data != l0.k_data) continue;
                if (tree_row_source_identity(*trees_[t1]) != row_source) continue;
                if (trees_[t1]->device_data_fp() != trees_[t0]->device_data_fp()) continue;
                const auto* compact = trees_[t0]->compact_source();
                const size_t segments = compact ? compact->segments_in_range(0, l0.m_rows * l0.k_data).size() : 0;
                const auto staging = detail::plan_pcs_u0_staging(
                    l0.m_rows, l0.k_data * sizeof(Fp), trees_[t0]->device_data_fp() != nullptr, segments, 2);
                const uint64_t need_vram = (l0.k_poly + l1.k_poly) * sizeof(ExtField) + staging.bytes + (8ULL << 20);
                if (static_cast<uint64_t>(cuda::cuda_query_free_vram_bytes()) < need_vram) continue;
                const auto [v0_a, v0_b] = cuda::CudaCodeSwitchWorkspace::form_u0_fp_pair(
                    cs_ws[t0], trees_[t0]->prf_seed(), l0.tree_id, l0.b_tail, rm_outcomes[t0].w_row,
                    cs_ws[t1], trees_[t1]->prf_seed(), l1.tree_id, l1.b_tail, rm_outcomes[t1].w_row,
                    trees_[t0]->data_fp(), l0.m_rows, l0.k_data, lambda_init, trees_[t0]->device_data_fp(),
                    compact);
                precomputed_v0[t0] = v0_a;
                precomputed_v0[t1] = v0_b;
                has_precomputed_v0[t0] = true;
                has_precomputed_v0[t1] = true;
                break;
            }
        }
    }

    // Earlier fold outputs share VRAM with each later tree's u0 staging and
    // first fold. b0 and q for those trees are already allocated.
    std::vector<uint64_t> pending_fold_workspace(num_trees + 1, 0);
    for (size_t t = num_trees; t-- > 0;) {
        pending_fold_workspace[t] = pending_fold_workspace[t + 1];
        if (!cs_ws[t].active()) continue;
        const auto& sched = all_sched[t];
        const uint64_t fold = sched.empty() ? 0 : pcs_fold_workspace_bytes(sched.front());
        const uint64_t form = has_precomputed_v0[t] ? 0 : u0_staging[t] + (8ULL << 20);
        const uint64_t u0 = has_precomputed_v0[t] ? 0 : trees_[t]->layout().k_poly * sizeof(ExtField);
        pending_fold_workspace[t] = std::max(pending_fold_workspace[t], u0 + std::max(form, fold));
    }
#endif

    for (size_t t = 0; t < num_trees; ++t) {
        std::chrono::steady_clock::time_point tcs0{};
        if (prof_on) tcs0 = std::chrono::steady_clock::now();
        const auto& lay = trees_[t]->layout();
        auto& tp = proof.tree_proofs[t];
        const auto& sched = all_sched[t];
        tp.rounds.resize(sched.size());
        fold_trees[t].resize(sched.size());
        const auto fold_keep_reserve = [&](size_t r) {
            const uint64_t next_round = r + 1 < sched.size() ? pcs_fold_workspace_bytes(sched[r + 1]) : 0;
#if defined(ARCHZKP_CUDA_ENABLED)
            return std::max(next_round, pending_fold_workspace[t + 1]);
#else
            return next_round;
#endif
        };

        auto compute_q_pad_tail = [](std::span<const OodTensorClaim> ood_claims,
                                     uint64_t l_cur,
                                     size_t pad_cnt) -> std::vector<ExtField> {
            std::vector<ExtField> q_pad(pad_cnt, ExtField::zero());
            if (pad_cnt == 0) return q_pad;
            for (const auto& oc : ood_claims) {
                if (oc.eff_scale.is_zero()) continue;
                ExtField term = oc.eff_scale * oc.z_cur.pow(l_cur);
                for (size_t i = 0; i < pad_cnt; ++i) {
                    q_pad[i] += term;
                    term *= oc.z_cur;
                }
            }
            return q_pad;
        };

        auto fold_ood_claims = [](std::vector<OodTensorClaim>& ood_claims,
                                  std::span<const ExtField> g_vec) {
            for (auto& oc : ood_claims) {
                ExtField z_pow = oc.z_cur;
                for (const ExtField& gb : g_vec) {
                    oc.eff_scale *= (ExtField::one() + gb * (z_pow - ExtField::one()));
                    z_pow = z_pow * z_pow;
                }
                oc.z_cur = z_pow;
            }
        };

        const auto run_cpu_cs_from = [&](size_t r_start,
                                         std::vector<ExtField>& u_cur,
                                         std::vector<ExtField>& q_cur,
                                         ExtField v_cur,
                                         std::vector<OodTensorClaim>& prover_ood_claims) {
            for (size_t r = r_start; r < sched.size(); ++r) {
                const uint32_t F = sched[r].fold_factor;
                const uint32_t logF = log2_exact_u64(F);
                const uint64_t l_cur = sched[r].l_cur();
                const uint64_t k_next = sched[r].k_next;
                const uint64_t b_next = sched[r].b_next;
                const size_t l_next = static_cast<size_t>(sched[r].l_next());
                const size_t pad_cnt = static_cast<size_t>(static_cast<uint64_t>(F) * sched[r].l_next() - l_cur);
                const auto q_pad = compute_q_pad_tail(prover_ood_claims, l_cur, pad_cnt);

                auto& rp = tp.rounds[r];
                rp.fold_factor = F;
                rp.log2_fold = logF;
                rp.k_next = k_next;
                rp.n_next = sched[r].n_next;

                // Reshape u_cur (zero-padded from l_cur to F*l_next) into F rows U_0..U_{F-1} + 1 blinding row B^(r)
                std::vector<ExtField> mat((static_cast<size_t>(F) + 1ULL) * l_next);
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (l_next >= 8192)
#endif
                for (int64_t c = 0; c < static_cast<int64_t>(l_next); ++c) {
                    const size_t uc = static_cast<size_t>(c);
                    for (uint32_t s = 0; s < F; ++s) {
                        const size_t idx = uc * F + s;
                        mat[static_cast<size_t>(s) * l_next + uc] =
                            (idx < static_cast<size_t>(l_cur)) ? u_cur[idx] : ExtField::zero();
                    }
                }
                const uint32_t br_stream = 0x30000000U | (static_cast<uint32_t>(t) << 8) | static_cast<uint32_t>(r);
                const auto br_dst = std::span<ExtField>(mat.data() + static_cast<size_t>(F) * l_next, l_next);
#if defined(ARCHZKP_CUDA_ENABLED)
                if (prefer_cuda_ && l_next >= 4096 && is_cuda_available() &&
                    cuda::cuda_query_free_vram_bytes() >= (512ULL << 20)) {
                    cuda::cuda_fill_ext_stream_blinders(hedged_session_seed, br_stream, 0ULL, br_dst);
                } else
#endif
                {
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (l_next >= 512)
#endif
                    for (int64_t c = 0; c < static_cast<int64_t>(l_next); ++c) {
                        br_dst[static_cast<size_t>(c)] = sess_prf.derive_ext_blinder(br_stream, static_cast<uint64_t>(c));
                    }
                }

                const uint32_t fold_tree_tag = 0x50000000U | (static_cast<uint32_t>(t) << 8) | static_cast<uint32_t>(r);
                fold_trees[t][r] = AuxExtTree::commit(
                    fold_tree_tag, mat, F + 1U, k_next, b_next, lay.rate_inv, sess_prf, prefer_cuda_,
                    fold_keep_reserve(r));
                rp.root = fold_trees[t][r].root;
                const std::string rpref = "pcs/t" + std::to_string(t) + "/cs" + std::to_string(r);
                tr.absorb_digest(rpref + "/root", rp.root);

                // Reshape q_cur (extended by <= 15 exact geometric OOD terms q_pad) into F rows Q_0..Q_{F-1}
                std::vector<std::vector<ExtField>> u_rows(F, std::vector<ExtField>(l_next));
                std::vector<std::vector<ExtField>> q_rows(F, std::vector<ExtField>(l_next));
                for (uint32_t s = 0; s < F; ++s) {
                    std::memcpy(u_rows[s].data(), mat.data() + static_cast<size_t>(s) * l_next, l_next * sizeof(ExtField));
                }
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (l_next >= 8192)
#endif
                for (int64_t c = 0; c < static_cast<int64_t>(l_next); ++c) {
                    const size_t uc = static_cast<size_t>(c);
                    for (uint32_t s = 0; s < F; ++s) {
                        const size_t idx = uc * F + s;
                        q_rows[s][uc] = (idx < static_cast<size_t>(l_cur))
                                            ? q_cur[idx]
                                            : q_pad[idx - static_cast<size_t>(l_cur)];
                    }
                }

                rp.fold_sc_evals.resize(logF);
                std::vector<ExtField> g_vec(logF);
                ExtField cur_sc = v_cur;
                size_t cur_rows = F;
                for (uint32_t b = 0; b < logF; ++b) {
                    const size_t half = cur_rows >> 1;
                    ExtField h0 = ExtField::zero();
                    ExtField h1 = ExtField::zero();
                    ExtField h2 = ExtField::zero();
                    for (size_t idx = 0; idx < half; ++idx) {
                        const auto& u0 = u_rows[2 * idx];
                        const auto& u1 = u_rows[2 * idx + 1];
                        const auto& q0 = q_rows[2 * idx];
                        const auto& q1 = q_rows[2 * idx + 1];
                        if (l_next >= 16384) {
                            constexpr size_t kBlk = 16384;
                            const size_t nb = (l_next + kBlk - 1) / kBlk;
                            std::vector<std::array<ExtField, 3>> parts(nb);
#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
                            for (int64_t bi = 0; bi < static_cast<int64_t>(nb); ++bi) {
                                const size_t s0 = static_cast<size_t>(bi) * kBlk;
                                const size_t sl = std::min(kBlk, l_next - s0);
                                const ExtField p0 = ExtField::dot_n(std::span<const ExtField>(u0.data() + s0, sl),
                                                                    std::span<const ExtField>(q0.data() + s0, sl));
                                const ExtField p1 = ExtField::dot_n(std::span<const ExtField>(u1.data() + s0, sl),
                                                                    std::span<const ExtField>(q1.data() + s0, sl));
                                ExtField p2 = ExtField::zero();
                                for (size_t c = s0; c < s0 + sl; ++c) {
                                    const ExtField u2c = (u1[c] + u1[c]) - u0[c];
                                    const ExtField q2c = (q1[c] + q1[c]) - q0[c];
                                    p2 += u2c * q2c;
                                }
                                parts[static_cast<size_t>(bi)] = {p0, p1, p2};
                            }
                            for (const auto& pt : parts) {
                                h0 += pt[0];
                                h1 += pt[1];
                                h2 += pt[2];
                            }
                        } else {
                            h0 += ExtField::dot_n(u0, q0);
                            h1 += ExtField::dot_n(u1, q1);
                            ExtField acc2 = ExtField::zero();
                            for (size_t c = 0; c < l_next; ++c) {
                                const ExtField u2c = (u1[c] + u1[c]) - u0[c];
                                const ExtField q2c = (q1[c] + q1[c]) - q0[c];
                                acc2 += u2c * q2c;
                            }
                            h2 += acc2;
                        }
                    }
                    ARCHZKP_CHECK(h0 + h1 == cur_sc);
                    rp.fold_sc_evals[b] = {h0, h2};
                    tr.absorb_ext(rpref + "/sc" + std::to_string(b) + "_h0", h0);
                    tr.absorb_ext(rpref + "/sc" + std::to_string(b) + "_h2", h2);
                    const ExtField gb = tr.squeeze_ext(rpref + "/sc" + std::to_string(b) + "_g");
                    g_vec[b] = gb;
                    cur_sc = eval_quad_012(h0, cur_sc - h0, h2, gb);

                    for (size_t idx = 0; idx < half; ++idx) {
                        auto& u_dst = u_rows[idx];
                        const auto& u0 = u_rows[2 * idx];
                        const auto& u1 = u_rows[2 * idx + 1];
                        auto& q_dst = q_rows[idx];
                        const auto& q0 = q_rows[2 * idx];
                        const auto& q1 = q_rows[2 * idx + 1];
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (l_next >= 8192)
#endif
                        for (int64_t c = 0; c < static_cast<int64_t>(l_next); ++c) {
                            const size_t uc = static_cast<size_t>(c);
                            u_dst[uc] = u0[uc] + gb * (u1[uc] - u0[uc]);
                            q_dst[uc] = q0[uc] + gb * (q1[uc] - q0[uc]);
                        }
                    }
                    cur_rows = half;
                }
                fold_ood_claims(prover_ood_claims, g_vec);

                // Fold in blinding row B^(r)
                const std::span<const ExtField> b_r(mat.data() + static_cast<size_t>(F) * l_next, l_next);
                rp.tau_r = ExtField::dot_n(b_r, q_rows[0]);
                tr.absorb_ext(rpref + "/tau_r", rp.tau_r);
                const ExtField lam_r = squeeze_ext_nonzero(tr, rpref + "/lam_r");

                u_cur.resize(l_next);
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (l_next >= 8192)
#endif
                for (int64_t c = 0; c < static_cast<int64_t>(l_next); ++c) {
                    const size_t uc = static_cast<size_t>(c);
                    u_cur[uc] = b_r[uc] + lam_r * u_rows[0][uc];
                }
                q_cur = std::move(q_rows[0]);
                v_cur = rp.tau_r + lam_r * cur_sc;
            }

            // Base case polynomial (exact length l_base = k_base + b_base)
            tp.base_poly = std::move(u_cur);
            ARCHZKP_CHECK(ExtField::dot_n(tp.base_poly, q_cur) == v_cur);
            tr.absorb_ext_vec("pcs/t" + std::to_string(t) + "/base_poly", tp.base_poly);
        };

#if defined(ARCHZKP_CUDA_ENABLED)
        if (cs_ws[t].active()) {
            ExtField v_cur = ExtField::zero();
            if (has_precomputed_v0[t]) {
                v_cur = precomputed_v0[t];
            } else if (!lay.is_ext) {
                v_cur = cs_ws[t].form_u0_fp(
                    trees_[t]->prf_seed(), lay.tree_id, trees_[t]->data_fp(),
                    lay.m_rows, lay.k_data, lay.b_tail, rm_outcomes[t].w_row, lambda_init,
                    trees_[t]->device_data_fp(), trees_[t]->compact_source());
            } else {
                v_cur = cs_ws[t].form_u0_ext(
                    trees_[t]->prf_seed(), lay.tree_id, trees_[t]->data_ext(),
                    lay.m_rows, lay.k_data, lay.b_tail, rm_outcomes[t].w_row, lambda_init,
                    eff_d_ext_for(t));
            }
            if (tp.has_explicit_v0) {
                tp.v0_claim = v_cur;
                v0_sum_prev += v_cur;
                tr.absorb_ext("pcs/t" + std::to_string(t) + "/v0_claim", v_cur);
            } else {
                const ExtField v_expected = proof.tau_init + lambda_init * tg_final - m_blind_dot_mc - v0_sum_prev;
                ARCHZKP_CHECK(v_cur == v_expected);
            }

            std::vector<OodTensorClaim> prover_ood_claims;
            prover_ood_claims.reserve(regime_.num_ood_samples + (lay.has_static_ood_anchor ? 1U : 0U));

            // Commitment-time Static OOD Anchor Pinning (binds reusable static tree to unique codeword in Johnson ball!)
            if (lay.has_static_ood_anchor) {
                const ExtField y_static = ExtField::dot_n(rm_outcomes[t].w_row, trees_[t]->static_ood_evals());
                const ExtField u_req = tp.b0_static_ood[0] + lambda_init * y_static;
                const ExtField alpha_static =
                    squeeze_ext_nonzero(tr, "pcs/t" + std::to_string(t) + "/alpha_static_ood");
                cs_ws[t].add_ood_pin(alpha_static, static_ood_zs[t]);
                v_cur += alpha_static * u_req;
                prover_ood_claims.push_back(OodTensorClaim{alpha_static, static_ood_zs[t]});
            }

            // Masked Out-Of-Domain (OOD) Pinning ([BCHKS25], --regime=johnson) directly in HBM3:
            tp.ood_evals.clear();
            if (regime_.num_ood_samples > 0U) {
                tp.ood_evals.reserve(regime_.num_ood_samples);
                std::vector<ExtField> ood_zs;
                ood_zs.reserve(regime_.num_ood_samples + (lay.has_static_ood_anchor ? 1U : 0U));
                if (lay.has_static_ood_anchor) {
                    ood_zs.push_back(static_ood_zs[t]);
                }
                for (uint32_t o = 0; o < regime_.num_ood_samples; ++o) {
                    const std::string opref = "pcs/t" + std::to_string(t) + "/ood" + std::to_string(o);
                    const ExtField z_ood = squeeze_ext_ood(tr, opref + "/z", lay.n_code, ood_zs);
                    ood_zs.push_back(z_ood);
                    const ExtField y_ood = cs_ws[t].eval_u0_ood(z_ood);
                    tp.ood_evals.push_back(y_ood);
                    tr.absorb_ext(opref + "/y", y_ood);
                    const ExtField alpha_ood = squeeze_ext_nonzero(tr, opref + "/alpha");
                    cs_ws[t].add_ood_pin(alpha_ood, z_ood);
                    v_cur += alpha_ood * y_ood;
                    prover_ood_claims.push_back(OodTensorClaim{alpha_ood, z_ood});
                }
            }

            bool fell_back_to_cpu = false;
            for (size_t r = 0; r < sched.size(); ++r) {
                const uint32_t F = sched[r].fold_factor;
                const uint32_t logF = log2_exact_u64(F);
                const uint64_t l_cur = sched[r].l_cur();
                const uint64_t k_next = sched[r].k_next;
                const uint64_t b_next = sched[r].b_next;
                const uint64_t l_next = sched[r].l_next();
                const size_t pad_cnt = static_cast<size_t>(static_cast<uint64_t>(F) * l_next - l_cur);
                const auto q_pad = compute_q_pad_tail(prover_ood_claims, l_cur, pad_cnt);

                auto& rp = tp.rounds[r];
                rp.fold_factor = F;
                rp.log2_fold = logF;
                rp.k_next = k_next;
                rp.n_next = sched[r].n_next;

                const uint32_t br_stream = 0x30000000U | (static_cast<uint32_t>(t) << 8) | static_cast<uint32_t>(r);
                const uint32_t fold_tree_tag = 0x50000000U | (static_cast<uint32_t>(t) << 8) | static_cast<uint32_t>(r);
                cuda::GpuCommitResult fold_res;
                std::shared_ptr<void> gpu_fold_coeffs;
                std::vector<ExtField> host_fold_coeffs;
                const auto begin_fold = [&] {
                    return cs_ws[t].begin_fold_round(
                        F, l_cur, k_next, b_next, lay.rate_inv, q_pad, hedged_session_seed, br_stream,
                        fold_tree_tag, fold_keep_reserve(r), fold_res, gpu_fold_coeffs, host_fold_coeffs);
                };
                bool ok = begin_fold();
                if (!ok) {
                    fold_res = cuda::GpuCommitResult{};
                    gpu_fold_coeffs.reset();
                    host_fold_coeffs.clear();
                    for (auto& cw : b0_codewords) cw.reset();
                    evict_compact_if_needed(pcs_fold_workspace_bytes(sched[r]));
                    ok = begin_fold();
                }
                if (!ok) {
                    // Graceful CPU fallback if VRAM tightened mid-session (LOW #2; keeps d_b0_ alive for Step 4!)
                    fold_res = cuda::GpuCommitResult{};
                    gpu_fold_coeffs.reset();
                    host_fold_coeffs.clear();
                    std::vector<ExtField> u_fb;
                    std::vector<ExtField> q_fb;
                    cs_ws[t].download_current_state(l_cur, u_fb, q_fb);
                    cs_ws[t].release_fold_buffers();
                    run_cpu_cs_from(r, u_fb, q_fb, v_cur, prover_ood_claims);
                    fell_back_to_cpu = true;
                    break;
                }

                auto& ft = fold_trees[t][r];
                ft.tree_tag = fold_tree_tag;
                ft.num_rows = F + 1U;
                ft.k_msg = k_next;
                ft.b_tail = b_next;
                ft.rate_inv = lay.rate_inv;
                ft.n_code = sched[r].n_next;
                ft.prf_seed = hedged_session_seed;
                ft.root = fold_res.root;
                ft.tree_nodes = std::move(fold_res.host_tree_nodes);
                ft.tree_nodes_aligned = std::move(fold_res.host_tree_nodes_aligned);
                ft.gpu_tree_nodes = std::move(fold_res.gpu_tree_nodes);
                ft.gpu_tree_is_half = fold_res.gpu_tree_is_half;
                ft.gpu_coeffs = std::move(gpu_fold_coeffs);
                ft.coeffs = std::move(host_fold_coeffs);

                rp.root = ft.root;
                const std::string rpref = "pcs/t" + std::to_string(t) + "/cs" + std::to_string(r);
                tr.absorb_digest(rpref + "/root", rp.root);

                rp.fold_sc_evals.resize(logF);
                std::vector<ExtField> g_vec(logF);
                ExtField cur_sc = v_cur;
                uint32_t cur_rows = F;
                for (uint32_t b = 0; b < logF; ++b) {
                    ExtField h0 = ExtField::zero(), h1 = ExtField::zero(), h2 = ExtField::zero();
                    cs_ws[t].fold_sc_evals(cur_rows, l_next, h0, h1, h2);
                    ARCHZKP_CHECK(h0 + h1 == cur_sc);
                    rp.fold_sc_evals[b] = {h0, h2};
                    tr.absorb_ext(rpref + "/sc" + std::to_string(b) + "_h0", h0);
                    tr.absorb_ext(rpref + "/sc" + std::to_string(b) + "_h2", h2);
                    const ExtField gb = tr.squeeze_ext(rpref + "/sc" + std::to_string(b) + "_g");
                    g_vec[b] = gb;
                    cur_sc = eval_quad_012(h0, cur_sc - h0, h2, gb);
                    cs_ws[t].fold_sc_step(cur_rows, l_next, gb);
                    cur_rows >>= 1U;
                }
                fold_ood_claims(prover_ood_claims, g_vec);

                rp.tau_r = cs_ws[t].compute_tau_r(F, l_next);
                tr.absorb_ext(rpref + "/tau_r", rp.tau_r);
                const ExtField lam_r = squeeze_ext_nonzero(tr, rpref + "/lam_r");
                cs_ws[t].finish_fold_round(F, l_next, lam_r);
                v_cur = rp.tau_r + lam_r * cur_sc;
            }

            if (!fell_back_to_cpu) {
                const uint64_t l_base = sched.empty() ? lay.k_poly : sched.back().l_next();
                std::vector<ExtField> q_base;
                cs_ws[t].extract_base(l_base, tp.base_poly, q_base);
                ARCHZKP_CHECK(ExtField::dot_n(tp.base_poly, q_base) == v_cur);
                tr.absorb_ext_vec("pcs/t" + std::to_string(t) + "/base_poly", tp.base_poly);
                cs_ws[t].release_fold_buffers();
            }
            if (prof_on) {
                prof_cs_t[t] = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - tcs0).count();
            }
            continue;
        }
#endif

        // Form u^(0) = B_{0, t} + lambda_init * (w_R^T * P_t) of exact length k_poly = k_msg + b_tail
        const auto row_comb = trees_[t]->combine_rows(rm_outcomes[t].w_row, prefer_cuda_);
        std::vector<ExtField> u_cur(static_cast<size_t>(lay.k_poly));
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (u_cur.size() >= 16384)
#endif
        for (int64_t i = 0; i < static_cast<int64_t>(u_cur.size()); ++i) {
            const size_t ui = static_cast<size_t>(i);
            u_cur[ui] = b0_polys[t][ui] + lambda_init * row_comb[ui];
        }
        b0_polys[t].clear();
        b0_polys[t].shrink_to_fit();
        std::vector<ExtField> q_cur = std::move(q_col_trees[t]);

        ExtField v_cur = ExtField::dot_n(u_cur, q_cur);
        if (tp.has_explicit_v0) {
            tp.v0_claim = v_cur;
            v0_sum_prev += v_cur;
            tr.absorb_ext("pcs/t" + std::to_string(t) + "/v0_claim", v_cur);
        } else {
            const ExtField v_expected = proof.tau_init + lambda_init * tg_final - m_blind_dot_mc - v0_sum_prev;
            ARCHZKP_CHECK(v_cur == v_expected);
        }

        std::vector<OodTensorClaim> prover_ood_claims;
        prover_ood_claims.reserve(regime_.num_ood_samples + (lay.has_static_ood_anchor ? 1U : 0U));

        // Commitment-time Static OOD Anchor Pinning (binds reusable static tree to unique codeword in Johnson ball!)
        if (lay.has_static_ood_anchor) {
            const ExtField y_static = ExtField::dot_n(rm_outcomes[t].w_row, trees_[t]->static_ood_evals());
            const ExtField u_req = tp.b0_static_ood[0] + lambda_init * y_static;
            const ExtField alpha_static =
                squeeze_ext_nonzero(tr, "pcs/t" + std::to_string(t) + "/alpha_static_ood");
            add_scaled_geom_powers_parallel(q_cur, alpha_static, static_ood_zs[t]);
            v_cur += alpha_static * u_req;
            prover_ood_claims.push_back(OodTensorClaim{alpha_static, static_ood_zs[t]});
        }

        // Masked Out-Of-Domain (OOD) Pinning ([BCHKS25], --regime=johnson):
        // Pin u_t^(0) at O = regime_.num_ood_samples random points z_{ood,t,o} in E \ D_{0,t},
        // absorb y_{ood,t,o} = u_t^(0)(z_{ood,t,o}), and fold into (q_cur, v_cur) before CodeSwitch.
        tp.ood_evals.clear();
        if (regime_.num_ood_samples > 0U) {
            tp.ood_evals.reserve(regime_.num_ood_samples);
            std::vector<ExtField> ood_zs;
            ood_zs.reserve(regime_.num_ood_samples + (lay.has_static_ood_anchor ? 1U : 0U));
            if (lay.has_static_ood_anchor) {
                ood_zs.push_back(static_ood_zs[t]);
            }
            for (uint32_t o = 0; o < regime_.num_ood_samples; ++o) {
                const std::string opref = "pcs/t" + std::to_string(t) + "/ood" + std::to_string(o);
                const ExtField z_ood = squeeze_ext_ood(tr, opref + "/z", lay.n_code, ood_zs);
                ood_zs.push_back(z_ood);
                const ExtField y_ood = eval_univariate_ext_parallel(u_cur, z_ood);
                tp.ood_evals.push_back(y_ood);
                tr.absorb_ext(opref + "/y", y_ood);
                const ExtField alpha_ood = squeeze_ext_nonzero(tr, opref + "/alpha");
                add_scaled_geom_powers_parallel(q_cur, alpha_ood, z_ood);
                v_cur += alpha_ood * y_ood;
                prover_ood_claims.push_back(OodTensorClaim{alpha_ood, z_ood});
            }
        }

        run_cpu_cs_from(0ULL, u_cur, q_cur, v_cur, prover_ood_claims);
        if (prof_on) {
            prof_cs_t[t] = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - tcs0).count();
        }
    }

    // Step 4: Fiat-Shamir PoW Grinding + Lifted Collision-Free Coset Column Openings (Pass 2)
    if (prof_on) {
        prof_t_s4_0 = std::chrono::steady_clock::now();
        prof_step3_cs_ms = std::chrono::duration<double, std::milli>(prof_t_s4_0 - prof_t_s3_0).count();
    }
    // For tiny test difficulties (1..14 bits), a deterministic sequential scan via verify_pow takes <0.05 ms
    // and always returns the exact minimum valid nonce regardless of OpenMP/CUDA thread scheduling;
    // production difficulties (>= 15 bits) use the full parallel CPU/CUDA grinder.
    if (regime_.pow_bits > 0U && regime_.pow_bits <= 14U) {
        uint64_t nonce = 0ULL;
        while (!tr.verify_pow("pcs/open_pow", regime_.pow_bits, nonce)) {
            ++nonce;
        }
        proof.pow_nonce = nonce;
    } else {
        proof.pow_nonce = tr.grind_pow("pcs/open_pow", regime_.pow_bits, prefer_cuda_);
    }
    if (prof_on) {
        prof_t_pow1 = std::chrono::steady_clock::now();
        prof_step4_pow_ms = std::chrono::duration<double, std::milli>(prof_t_pow1 - prof_t_s4_0).count();
    }

    // Pre-squeeze column indices in exact tree order 0..num_trees-1 using each tree's layered q_t & cap_t.
    std::vector<uint32_t> tree_q(num_trees);
    std::vector<uint32_t> tree_cap(num_trees);
    std::vector<std::vector<uint64_t>> all_col0(num_trees);
    for (size_t t = 0; t < num_trees; ++t) {
        const auto& lay = trees_[t]->layout();
        const uint32_t q_t = regime_.q_pcs_for_rate(lay.rate_inv);
        const uint32_t cap_t = regime_.cap_depth_for_rate(lay.rate_inv);
        tree_q[t] = q_t;
        tree_cap[t] = cap_t;
        const uint64_t n_base = all_sched[t].empty() ? lay.n_code : all_sched[t].back().n_next;
        const uint64_t n_min = lay.has_periodic_mask ? std::min<uint64_t>(n_base, lay.n_zk_code) : n_base;
        const uint64_t lift_ratio = lay.n_code / n_min;

        const auto base_cols = tr.squeeze_distinct_indices(
            "pcs/t" + std::to_string(t) + "/base_cols", n_min, q_t);
        all_col0[t].resize(q_t);
        for (uint32_t k = 0; k < q_t; ++k) {
            const uint64_t shift = squeeze_uniform_pow2(
                tr, "pcs/t" + std::to_string(t) + "/lift_" + std::to_string(k), lift_ratio);
            all_col0[t][k] = base_cols[k] + shift * n_min;
        }
    }

    std::vector<bool> master_opened(num_trees, false);
#if defined(ARCHZKP_CUDA_ENABLED)
    if (cuda_available) {
        evict_compact_if_needed(768ULL << 20);
    }
    if (cuda_available && num_trees >= 2 &&
        cuda::cuda_query_free_vram_bytes() >= (768ULL << 20)) {
        for (size_t t0 = 0; t0 < num_trees; ++t0) {
            if (master_opened[t0] || trees_[t0]->has_cached_codeword() || tree_q[t0] == 0U) continue;
            const auto& l0 = trees_[t0]->layout();
            const void* row_source = tree_row_source_identity(*trees_[t0]);
            if (l0.is_ext || l0.k_data == 0ULL || row_source == nullptr) continue;
            for (size_t t1 = t0 + 1; t1 < num_trees; ++t1) {
                if (master_opened[t1] || trees_[t1]->has_cached_codeword()) continue;
                const auto& l1 = trees_[t1]->layout();
                if (l1.is_ext || l1.m_rows != l0.m_rows || l1.k_data != l0.k_data ||
                    tree_q[t1] != tree_q[t0]) continue;
                if (tree_row_source_identity(*trees_[t1]) != row_source) continue;
                if (trees_[t1]->device_data_fp() != trees_[t0]->device_data_fp()) continue;
                const uint64_t active_max = l0.k_data + std::max(l0.b_tail, l1.b_tail);
                const auto* compact = trees_[t0]->compact_source();
                if (l0.m_rows * active_max < 16384ULL && !(compact && compact->has_device_segments())) continue;

                const size_t q = tree_q[t0];
                const bool half0 = trees_[t0]->gpu_tree_is_half();
                const bool half1 = trees_[t1]->gpu_tree_is_half();
                if (half0) {
                    ARCHZKP_CHECK(CapMerkleOpening::effective_cap_depth(l0.tree_depth, tree_cap[t0]) < l0.tree_depth);
                }
                if (half1) {
                    ARCHZKP_CHECK(CapMerkleOpening::effective_cap_depth(l1.tree_depth, tree_cap[t1]) < l1.tree_depth);
                }
                const bool any_half = half0 || half1;
                const size_t q_eval = any_half ? (2 * q) : q;
                const size_t m_rows = static_cast<size_t>(l0.m_rows);
                std::vector<Fp> xs0(q_eval), xs1(q_eval);
                for (size_t k = 0; k < q; ++k) {
                    xs0[k] = ntt_domain_point(l0.n_code, all_col0[t0][k]);
                    xs1[k] = ntt_domain_point(l1.n_code, all_col0[t1][k]);
                    if (any_half) {
                        xs0[q + k] = ntt_domain_point(l0.n_code, all_col0[t0][k] ^ 1ULL);
                        xs1[q + k] = ntt_domain_point(l1.n_code, all_col0[t1][k] ^ 1ULL);
                    }
                }
                auto& tp0 = proof.tree_proofs[t0];
                auto& tp1 = proof.tree_proofs[t1];
                tp0.master_opened_ext.clear();
                tp1.master_opened_ext.clear();

                std::vector<Digest256> sib_leaves0, sib_leaves1;
                if (!any_half) {
                    tp0.master_opened_fp.resize(q * m_rows);
                    tp1.master_opened_fp.resize(q * m_rows);
                    cuda::cuda_open_columns_fp_dual(
                        trees_[t0]->prf_seed(), l0.tree_id, l0.b_tail, xs0, tp0.master_opened_fp,
                        trees_[t1]->prf_seed(), l1.tree_id, l1.b_tail, xs1, tp1.master_opened_fp,
                        trees_[t0]->data_fp(), l0.m_rows, l0.k_data, trees_[t0]->device_data_fp(), compact,
                        l0.k_msg, l1.k_msg);
                } else {
                    std::vector<Fp> all_fp0(q_eval * m_rows), all_fp1(q_eval * m_rows);
                    cuda::cuda_open_columns_fp_dual(
                        trees_[t0]->prf_seed(), l0.tree_id, l0.b_tail, xs0, all_fp0,
                        trees_[t1]->prf_seed(), l1.tree_id, l1.b_tail, xs1, all_fp1,
                        trees_[t0]->data_fp(), l0.m_rows, l0.k_data, trees_[t0]->device_data_fp(), compact,
                        l0.k_msg, l1.k_msg);
                    const size_t half_elems = q * m_rows;
                    tp0.master_opened_fp.assign(all_fp0.begin(), all_fp0.begin() + static_cast<ptrdiff_t>(half_elems));
                    tp1.master_opened_fp.assign(all_fp1.begin(), all_fp1.begin() + static_cast<ptrdiff_t>(half_elems));
                    auto hash_sib = [&](size_t ti, const JointMatrixLayout& lay_i,
                                        std::span<const Fp> sib_fp, std::vector<Digest256>& out_sib) {
                        const PrfDeriver prf_i(trees_[ti]->prf_seed());
                        std::vector<uint64_t> sib_cols(q);
                        std::vector<Salt128> sib_salts(q);
                        for (size_t k = 0; k < q; ++k) {
                            sib_cols[k] = all_col0[ti][k] ^ 1ULL;
                            sib_salts[k] = prf_i.derive_column_salt(lay_i.tree_id, sib_cols[k]);
                        }
                        std::vector<ExtField> sib_pm;
                        if (lay_i.has_periodic_mask) {
                            sib_pm.resize(q);
                            const uint64_t zk_mask = lay_i.n_zk_code - 1ULL;
                            std::vector<uint64_t> zk_pos(q);
                            for (size_t k = 0; k < q; ++k) zk_pos[k] = sib_cols[k] & zk_mask;
                            eval_rs_poly_ext_at_positions(
                                trees_[ti]->periodic_mask_coeffs(), lay_i.rate_inv, zk_pos, sib_pm);
                        }
                        out_sib.resize(q);
                        hash_master_leaves_batch_fp(lay_i, sib_cols, sib_salts, sib_pm, sib_fp, out_sib);
                    };
                    if (half0) {
                        hash_sib(t0, l0, std::span<const Fp>(all_fp0.data() + half_elems, half_elems), sib_leaves0);
                    }
                    if (half1) {
                        hash_sib(t1, l1, std::span<const Fp>(all_fp1.data() + half_elems, half_elems), sib_leaves1);
                    }
                }
                trees_[t0]->open_merkle_and_periodic_only(
                    all_col0[t0], tree_cap[t0], tp0.master_merkle, tp0.master_opened_periodic,
                    tp0.master_opened_fp, sib_leaves0);
                trees_[t1]->open_merkle_and_periodic_only(
                    all_col0[t1], tree_cap[t1], tp1.master_merkle, tp1.master_opened_periodic,
                    tp1.master_opened_fp, sib_leaves1);
                master_opened[t0] = true;
                master_opened[t1] = true;
                break;
            }
        }
    }
#endif

    for (size_t t = 0; t < num_trees; ++t) {
        auto& tp = proof.tree_proofs[t];
        if (!master_opened[t]) {
            std::chrono::steady_clock::time_point tm0{};
            if (prof_on) tm0 = std::chrono::steady_clock::now();
            trees_[t]->open_columns(all_col0[t], tree_cap[t], tp.master_merkle,
                                    tp.master_opened_fp, tp.master_opened_ext, tp.master_opened_periodic,
                                    prefer_cuda_ ? 1 : 0
#if defined(ARCHZKP_CUDA_ENABLED)
                                    , eff_d_ext_for(t)
#endif
            );
#if defined(ARCHZKP_CUDA_ENABLED)
            temp_ext_gpu[t].reset();
#endif
            if (prof_on) {
                prof_mopen_t[t] = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - tm0).count();
            }
        }
    }
    if (prof_on) {
        prof_t_mopen1 = std::chrono::steady_clock::now();
        prof_step4_mopen_ms = std::chrono::duration<double, std::milli>(prof_t_mopen1 - prof_t_pow1).count();
    }

    for (size_t t = 0; t < num_trees; ++t) {
        auto& tp = proof.tree_proofs[t];
        const auto& sched = all_sched[t];
        const auto& col0 = all_col0[t];
        const uint32_t q_t = tree_q[t];
        const uint32_t cap_t = tree_cap[t];
        for (size_t r = 0; r < sched.size(); ++r) {
            const uint64_t n_next = sched[r].n_next;
            std::vector<uint64_t> col_r(q_t);
            for (uint32_t k = 0; k < q_t; ++k) {
                col_r[k] = col0[k] & (n_next - 1ULL);
            }
            fold_trees[t][r].open_columns(
                col_r, cap_t, tp.rounds[r].merkle, tp.rounds[r].opened_cols, prefer_cuda_);
            fold_trees[t][r].release();
        }
    }
    if (prof_on) {
        prof_t_fopen1 = std::chrono::steady_clock::now();
        prof_step4_fopen_ms = std::chrono::duration<double, std::milli>(prof_t_fopen1 - prof_t_mopen1).count();
    }

    for (size_t t = 0; t < num_trees; ++t) {
        const auto& lay = trees_[t]->layout();
        auto& tp = proof.tree_proofs[t];
        const auto& col0 = all_col0[t];
        const uint32_t q_t = tree_q[t];
        const uint32_t cap_t = tree_cap[t];

#if defined(ARCHZKP_CUDA_ENABLED)
        if (cs_ws[t].active()) {
            const auto& bt = b0_trees[t];
            std::vector<Salt128> opened_salts(q_t);
            for (uint32_t k = 0; k < q_t; ++k) {
                opened_salts[k] = sess_prf.derive_column_salt(bt.tree_tag, col0[k]);
            }
            if (bt.gpu_tree_nodes && bt.gpu_tree_is_half) {
                ARCHZKP_CHECK(CapMerkleOpening::effective_cap_depth(lay.tree_depth, cap_t) < lay.tree_depth);
            }
            const bool b0_half = bt.gpu_tree_nodes && bt.gpu_tree_is_half && q_t > 0U;
            if (b0_half) {
                std::vector<uint64_t> all_cols(2ULL * q_t);
                std::vector<Salt128> sib_salts(q_t);
                for (uint32_t k = 0; k < q_t; ++k) {
                    all_cols[k] = col0[k];
                    const uint64_t sib = col0[k] ^ 1ULL;
                    all_cols[q_t + k] = sib;
                    sib_salts[k] = sess_prf.derive_column_salt(bt.tree_tag, sib);
                }
                std::vector<ExtField> all_b0(2ULL * q_t);
                if (b0_codewords[t]) {
                    cuda::cuda_open_b0_cached_codeword(b0_codewords[t].get(), lay.k_msg, lay.rate_inv, all_cols, all_b0);
                    b0_codewords[t].reset();
                } else {
                    std::vector<Fp> xs(2ULL * q_t);
                    for (size_t k = 0; k < 2ULL * q_t; ++k) xs[k] = ntt_domain_point(lay.n_code, all_cols[k]);
                    cs_ws[t].open_b0_columns(xs, all_b0);
                }
                tp.b0_opened.assign(all_b0.begin(), all_b0.begin() + static_cast<ptrdiff_t>(q_t));
                const auto sib_b0 = std::span<const ExtField>(all_b0.data() + q_t, q_t);
                std::vector<ExtField> sib_b1;
                if (lay.has_periodic_mask) {
                    tp.b1_opened.resize(q_t);
                    sib_b1.resize(q_t);
                    const uint64_t zk_mask = lay.n_zk_code - 1ULL;
                    for (uint32_t k = 0; k < q_t; ++k) {
                        tp.b1_opened[k] = bt.b1_cw[static_cast<size_t>(col0[k] & zk_mask)];
                        sib_b1[k] = bt.b1_cw[static_cast<size_t>((col0[k] ^ 1ULL) & zk_mask)];
                    }
                }
                std::vector<Digest256> sib_leaves(q_t);
                hash_aux_b0_b1_leaves_batch_ext(
                    bt.tree_tag, lay.has_periodic_mask, lay.n_code,
                    std::span<const uint64_t>(all_cols.data() + q_t, q_t),
                    sib_salts, sib_b0, sib_b1, sib_leaves);
                tp.b0_merkle = bt.open_merkle(cap_t, col0, opened_salts, sib_leaves);
            } else {
                if (bt.gpu_tree_nodes || bt.host_merkle_tiles || !bt.host_nodes_span().empty()) {
                    tp.b0_merkle = bt.open_merkle(cap_t, col0, opened_salts);
                } else {
                    evict_compact_if_needed(detail::pcs_b0_min_workspace_bytes(lay) - lay.k_poly * sizeof(ExtField));
                    if (!cs_ws[t].recompute_and_open_b0_merkle(
                            bt.tree_tag, lay.k_zk, lay.rate_inv, hedged_session_seed, bt.b1_cw,
                            cap_t, col0, opened_salts, bt.root, tp.b0_merkle)) {
                        std::vector<ExtField> b0_host;
                        cs_ws[t].download_b0(b0_host);
                        const SpooledB0Merkle fallback(bt.tree_tag, b0_host, lay.k_msg, bt.b1_cw, lay.rate_inv, sess_prf);
                        ARCHZKP_CHECK(fallback.root() == bt.root);
                        tp.b0_merkle = fallback.open(cap_t, col0, opened_salts);
                    }
                }
                tp.b0_opened.resize(q_t);
                if (b0_codewords[t]) {
                    cuda::cuda_open_b0_cached_codeword(b0_codewords[t].get(), lay.k_msg, lay.rate_inv, col0, tp.b0_opened);
                    b0_codewords[t].reset();
                } else {
                    std::vector<Fp> xs(q_t);
                    for (uint32_t k = 0; k < q_t; ++k) xs[k] = ntt_domain_point(lay.n_code, col0[k]);
                    cs_ws[t].open_b0_columns(xs, tp.b0_opened);
                }
                if (lay.has_periodic_mask) {
                    tp.b1_opened.resize(q_t);
                    const uint64_t zk_mask = lay.n_zk_code - 1ULL;
                    for (uint32_t k = 0; k < q_t; ++k) {
                        tp.b1_opened[k] = bt.b1_cw[static_cast<size_t>(col0[k] & zk_mask)];
                    }
                }
            }
            cs_ws[t].release_all();
        } else
#endif
        {
            std::vector<ExtField> b0_all_cols;
            b0_trees[t].open_columns(col0, cap_t, tp.b0_merkle, b0_all_cols, prefer_cuda_);
            tp.b0_opened.resize(q_t);
            if (lay.has_periodic_mask) {
                tp.b1_opened.resize(q_t);
                for (uint32_t k = 0; k < q_t; ++k) {
                    tp.b0_opened[k] = b0_all_cols[2 * k];
                    tp.b1_opened[k] = b0_all_cols[2 * k + 1];
                }
            } else {
                tp.b0_opened = std::move(b0_all_cols);
            }
        }
        b0_trees[t].release();
    }

    if (prof_on) {
        const auto prof_t_end = std::chrono::steady_clock::now();
        prof_step4_b0open_ms = std::chrono::duration<double, std::milli>(prof_t_end - prof_t_fopen1).count();
        const double step2_b0_cs_ms = prof_step2_b0_ms + prof_step3_cs_ms;
        const double step4_eval_ms = std::chrono::duration<double, std::milli>(prof_t_end - prof_t_s4_0).count();
        const double total_pcs_ms = std::chrono::duration<double, std::milli>(prof_t_end - prof_t_start).count();
        std::fprintf(stderr,
                     "[ARCHZKP_PROFILE] pcs_finalize trees=%zu claims=%zu "
                     "pcs_step1_rowmerge=%.3f pcs_step2_b0_cs=%.3f (b0=%.3f cs=%.3f) "
                     "pcs_step4_eval=%.3f (pow=%.3f master_open=%.3f fold_open=%.3f b0_open=%.3f) "
                     "total_pcs_ms=%.3f\n",
                     num_trees, claims_.size(),
                     prof_step1_rowmerge_ms, step2_b0_cs_ms, prof_step2_b0_ms, prof_step3_cs_ms,
                     step4_eval_ms, prof_step4_pow_ms, prof_step4_mopen_ms, prof_step4_fopen_ms,
                     prof_step4_b0open_ms, total_pcs_ms);
        std::fprintf(stderr, "[ARCHZKP_PROFILE] pcs_trees");
        for (size_t t = 0; t < num_trees; ++t) {
            const auto& lay = trees_[t]->layout();
            std::fprintf(stderr, " t%zu(id=%u,m=%llu,k=%llu,rm=%.2f,b0=%.2f,cs=%.2f,mo=%.2f)",
                         t, lay.tree_id, static_cast<unsigned long long>(lay.m_rows),
                         static_cast<unsigned long long>(lay.k_data),
                         prof_rm_t[t], prof_b0_t[t], prof_cs_t[t], prof_mopen_t[t]);
        }
        std::fprintf(stderr, "\n");
    }

    return proof;
}

// ============================================================================
// VerifierPcsSession
// ============================================================================

VerifierPcsSession::VerifierPcsSession(const RegimeParams& regime) : regime_(regime) {}

uint32_t VerifierPcsSession::register_tree(const MasterTreeCommitment& comm, Transcript* tr) {
    ARCHZKP_CHECK(!finalized_);
    comm.layout.validate(regime_);
    if (comm.layout.has_static_ood_anchor) {
        if (comm.static_ood_evals.size() != static_cast<size_t>(comm.layout.m_rows)) {
            throw std::runtime_error("Verifier: MasterTreeCommitment static_ood_evals length mismatch");
        }
    } else if (!comm.static_ood_evals.empty()) {
        throw std::runtime_error("Verifier: unexpected static_ood_evals on non-anchored tree");
    }
    const uint32_t idx = static_cast<uint32_t>(trees_.size());
    if (comm.layout.has_periodic_mask) {
        if (mask_tree_idx_ != UINT32_MAX) {
            throw std::invalid_argument("VerifierPcsSession supports at most 1 periodic mask-bearing tree");
        }
        mask_tree_idx_ = idx;
    }
    trees_.push_back(comm);
    if (tr != nullptr) {
        comm.layout.absorb_into(*tr, "pcs_reg/t" + std::to_string(idx));
        tr->absorb_digest("pcs_reg/t" + std::to_string(idx) + "/root", comm.root);
        if (comm.layout.has_static_ood_anchor) {
            tr->absorb_ext_vec("pcs_reg/t" + std::to_string(idx) + "/static_ood_evals", comm.static_ood_evals);
        }
    }
    return idx;
}

const MasterTreeCommitment& VerifierPcsSession::tree(uint32_t tree_idx) const {
    if (tree_idx >= trees_.size()) {
        throw std::out_of_range("VerifierPcsSession::tree: index out of range");
    }
    return trees_[tree_idx];
}

uint64_t VerifierPcsSession::max_mask_slots() const noexcept {
    if (mask_tree_idx_ == UINT32_MAX) return 0ULL;
    return trees_[mask_tree_idx_].layout.max_usable_mask_slots(regime_);
}

uint32_t VerifierPcsSession::alloc_mask_slots(size_t count) {
    ARCHZKP_CHECK(!finalized_);
    if (count == 0) return next_mask_slot_;
    if (mask_tree_idx_ == UINT32_MAX) {
        throw std::runtime_error("Verifier: cannot allocate scalar mask slots without periodic-mask tree");
    }
    const uint64_t cap = max_mask_slots();
    if (static_cast<uint64_t>(next_mask_slot_) > cap ||
        static_cast<uint64_t>(count) > cap - static_cast<uint64_t>(next_mask_slot_)) {
        throw std::runtime_error("Verifier: periodic scalar mask bank capacity exceeded");
    }
    const uint32_t base = next_mask_slot_;
    next_mask_slot_ += static_cast<uint32_t>(count);
    return base;
}

void VerifierPcsSession::add_claim(LinearForm claim) {
    ARCHZKP_CHECK(!finalized_);
    claims_.push_back(std::move(claim));
}

void VerifierPcsSession::add_open_public_claim(uint32_t tree_idx,
                                               uint32_t table_id,
                                               std::span<const ExtField> point,
                                               ExtField v_pub) {
    LinearForm f;
    f.add_table_eval(tree_idx, table_id, point, ExtField::one());
    f.add_const(-v_pub);
    add_claim(std::move(f));
}

void VerifierPcsSession::finalize_and_verify(const BatSigmaPcsProof& proof, Transcript& tr) {
    ARCHZKP_CHECK(!finalized_);
    ARCHZKP_CHECK(!trees_.empty());
    if (proof.tree_proofs.size() != trees_.size()) {
        throw std::runtime_error("BatSigmaPcsProof tree count mismatch");
    }

    const size_t num_trees = trees_.size();
    const bool has_mask = has_mask_tree();
    const size_t k_zk = has_mask ? static_cast<size_t>(trees_[mask_tree_idx_].layout.k_zk) : 0ULL;

    if (proof.m_blind.size() != k_zk) {
        throw std::runtime_error("BatSigmaPcsProof m_blind length mismatch");
    }

    const uint32_t user_mask_slots = next_mask_slot_;

    std::vector<uint32_t> tree_sum_slots(num_trees, UINT32_MAX);
    std::vector<uint32_t> tree_u_slots(num_trees, UINT32_MAX);
    if (has_mask) {
        for (size_t t = 0; t < num_trees; ++t) {
            if (t + 1 < num_trees) {
                tree_sum_slots[t] = alloc_mask_slots(1);
            }
            const uint32_t ell_r = trees_[t].layout.log2_m_rows;
            if (ell_r > 0U) {
                tree_u_slots[t] = alloc_mask_slots(static_cast<size_t>(2U * ell_r + 1U));
            }
        }
    }
    finalized_ = true;

    // Step 0: Bind session metadata, roots, AND complete LinearForm claims before squeezing chi (C-1)!
    tr.absorb_u64("pcs/num_trees", num_trees);
    tr.absorb_u64("pcs/regime", static_cast<uint64_t>(regime_.regime));
    tr.absorb_u64("pcs/q_pcs", regime_.q_pcs);
    tr.absorb_u64("pcs/online_rs_rate_inv", regime_.online_rs_rate_inv);
    tr.absorb_u64("pcs/online_q_pcs", regime_.online_q_pcs);
    tr.absorb_u64("pcs/pow_bits", regime_.pow_bits);
    tr.absorb_u64("pcs/num_ood", regime_.num_ood_samples);
    tr.absorb_u64("pcs/num_claims", claims_.size());
    for (size_t t = 0; t < num_trees; ++t) {
        trees_[t].layout.absorb_into(tr, "pcs/t" + std::to_string(t));
        tr.absorb_digest("pcs/t" + std::to_string(t) + "/root", trees_[t].root);
        if (trees_[t].layout.has_static_ood_anchor) {
            tr.absorb_ext_vec("pcs/t" + std::to_string(t) + "/static_ood_evals", trees_[t].static_ood_evals);
        }
    }
    for (size_t ci = 0; ci < claims_.size(); ++ci) {
        absorb_linear_form(tr, "pcs/cl" + std::to_string(ci), claims_[ci]);
    }

    const ExtField chi = tr.squeeze_ext("pcs/bat_sigma_chi");

    ExtField c0 = ExtField::zero();
    std::vector<ExtField> mc_base(k_zk, ExtField::zero());
    std::vector<std::vector<TensorMatrixTerm>> tree_tensors(num_trees);
    std::vector<std::vector<DenseMatrixTerm>> tree_denses(num_trees);

    ExtField chi_pow = ExtField::one();
    for (const auto& cl : claims_) {
        c0 += chi_pow * cl.const_term;
        for (const auto& [slot, coeff] : cl.mask_terms) {
            if (!has_mask || slot >= user_mask_slots) {
                throw std::runtime_error("Verifier: invalid or reserved mask slot in claim");
            }
            mc_base[slot] += chi_pow * coeff;
        }
        for (const auto& tm : cl.table_terms) {
            if (tm.tree_idx >= num_trees) {
                throw std::runtime_error("Verifier: invalid tree_idx in table claim");
            }
            TensorMatrixTerm tt;
            trees_[tm.tree_idx].layout.table_point_to_tensor_weights(
                tm.table_id, tm.point, tt.row_start, tt.eq_row, tt.full_col_point);
            tt.scale = chi_pow * tm.coeff;
            tree_tensors[tm.tree_idx].push_back(std::move(tt));
        }
        for (const auto& dm : cl.bilinear_terms) {
            if (dm.tree_idx >= num_trees) {
                throw std::runtime_error("Verifier: invalid tree_idx in bilinear claim");
            }
            const auto& lay = trees_[dm.tree_idx].layout;
            ARCHZKP_CHECK(dm.q_row.size() == lay.m_rows && dm.q_col.size() == lay.k_data);
            tree_denses[dm.tree_idx].push_back(DenseMatrixTerm{dm.q_row, dm.q_col, chi_pow * dm.coeff});
        }
        chi_pow *= chi;
    }

    const ExtField tg_all = -c0;

    // Step 1: Verify Per-Tree Row-Merge Sum-Checks
    ExtField sum_s_shown_prev = ExtField::zero();
    std::vector<RowMergeOutcome> rm_outcomes(num_trees);
    std::vector<ExtField> tg_tree(num_trees, ExtField::zero());
    std::vector<std::vector<ExtField>> mc_tree(num_trees, std::vector<ExtField>(k_zk, ExtField::zero()));

    for (size_t t = 0; t < num_trees; ++t) {
        const auto& lay = trees_[t].layout;
        const auto& tp = proof.tree_proofs[t];
        const bool is_non_last = (t + 1 < num_trees);

        ExtField pub_c_t = ExtField::zero();
        if (is_non_last) {
            pub_c_t = tp.row_merge_sc.row_sum_shown;
            sum_s_shown_prev += pub_c_t;
            tr.absorb_ext("pcs/t" + std::to_string(t) + "/row_sum_shown", pub_c_t);
        } else {
            pub_c_t = tg_all - sum_s_shown_prev;
        }

        rm_outcomes[t] = run_verifier_row_merge_sumcheck(
            static_cast<uint32_t>(t), lay, pub_c_t, has_mask, tree_u_slots[t], tp.row_merge_sc, tr);

        const ExtField inv_eps = rm_outcomes[t].eps_row.inv();
        tg_tree[t] = inv_eps * rm_outcomes[t].cur_end;

        if (has_mask) {
            if (lay.log2_m_rows > 0U) {
                PlainQuadHidingPoly::accumulate_mask_weights(
                    lay.log2_m_rows, tree_u_slots[t], rm_outcomes[t].gammas, inv_eps, mc_tree[t]);
            }
            if (is_non_last) {
                mc_tree[t][tree_sum_slots[t]] += rm_outcomes[t].pp_row;
            } else {
                for (size_t s = 0; s < k_zk; ++s) {
                    mc_tree[t][s] += rm_outcomes[t].pp_row * mc_base[s];
                }
                for (size_t k = 0; k + 1 < num_trees; ++k) {
                    mc_tree[t][tree_sum_slots[k]] -= rm_outcomes[t].pp_row;
                }
            }
        }
    }

    const ExtField rho_merge = (num_trees > 1) ? squeeze_ext_nonzero(tr, "pcs/rho_merge") : ExtField::one();
    std::vector<ExtField> tree_scales(num_trees, ExtField::one());
    for (size_t t = 1; t < num_trees; ++t) {
        tree_scales[t] = tree_scales[t - 1] * rho_merge;
    }

    ExtField tg_final = ExtField::zero();
    std::vector<ExtField> mc_final(k_zk, ExtField::zero());
    for (size_t t = 0; t < num_trees; ++t) {
        tg_final += tree_scales[t] * tg_tree[t];
        for (size_t s = 0; s < k_zk; ++s) {
            mc_final[s] += tree_scales[t] * mc_tree[t][s];
        }
    }

    // Step 2: Absorb B_0 roots (+ pre-lambda_init b0_static_ood for anchored trees), tau_init, squeeze lambda_init
    std::vector<ExtField> static_ood_zs(num_trees, ExtField::zero());
    for (size_t t = 0; t < num_trees; ++t) {
        const auto& lay = trees_[t].layout;
        const auto& tp = proof.tree_proofs[t];
        tr.absorb_digest("pcs/t" + std::to_string(t) + "/b0_root", tp.b0_root);
        if (lay.has_static_ood_anchor) {
            if (tp.b0_static_ood.size() != 1U) {
                throw std::runtime_error("Verifier: missing b0_static_ood on anchored tree " + std::to_string(t));
            }
            static_ood_zs[t] = derive_static_ood_point(lay, trees_[t].root);
            tr.absorb_ext("pcs/t" + std::to_string(t) + "/b0_static_ood", tp.b0_static_ood[0]);
        } else if (!tp.b0_static_ood.empty()) {
            throw std::runtime_error("Verifier: unexpected b0_static_ood on non-anchored tree " + std::to_string(t));
        }
    }
    tr.absorb_ext("pcs/tau_init", proof.tau_init);
    const ExtField lambda_init = squeeze_ext_nonzero(tr, "pcs/lambda_init");

    ExtField m_blind_dot_mc = ExtField::zero();
    if (has_mask) {
        tr.absorb_ext_vec("pcs/m_blind", proof.m_blind);
        m_blind_dot_mc = ExtField::dot_n(proof.m_blind, mc_final);
    }

    // Step 3: Verify Recursive Fold + Code-Switch Commit & Fold Rounds (O(C log K + K_base) fast verifier!)
    struct RoundChallengeState {
        std::vector<ExtField> w_r;
        ExtField lam_r = ExtField::one();
    };
    std::vector<std::vector<RoundChallengeState>> all_round_chals(num_trees);
    ExtField v0_sum_prev = ExtField::zero();

    for (size_t t = 0; t < num_trees; ++t) {
        const auto& lay = trees_[t].layout;
        const auto& tp = proof.tree_proofs[t];
        const bool is_non_last = (t + 1 < num_trees);

        ExtField v_cur;
        if (is_non_last) {
            v_cur = tp.v0_claim;
            v0_sum_prev += v_cur;
            tr.absorb_ext("pcs/t" + std::to_string(t) + "/v0_claim", v_cur);
        } else {
            v_cur = proof.tau_init + lambda_init * tg_final - m_blind_dot_mc - v0_sum_prev;
        }

        // Replay Commitment-Time Static OOD Anchor + Online Masked OOD Pinning as rank-1 tensor claims!
        if (tp.ood_evals.size() != regime_.num_ood_samples) {
            throw std::runtime_error("Verifier: ood_evals count mismatch on tree " + std::to_string(t));
        }
        std::vector<OodTensorClaim> ood_claims;
        ood_claims.reserve(regime_.num_ood_samples + (lay.has_static_ood_anchor ? 1U : 0U));
        if (lay.has_static_ood_anchor) {
            const ExtField y_static = ExtField::dot_n(rm_outcomes[t].w_row, trees_[t].static_ood_evals);
            const ExtField u_req = tp.b0_static_ood[0] + lambda_init * y_static;
            const ExtField alpha_static =
                squeeze_ext_nonzero(tr, "pcs/t" + std::to_string(t) + "/alpha_static_ood");
            v_cur += alpha_static * u_req;
            ood_claims.push_back(OodTensorClaim{alpha_static, static_ood_zs[t]});
        }
        if (regime_.num_ood_samples > 0U) {
            std::vector<ExtField> ood_zs;
            ood_zs.reserve(regime_.num_ood_samples + (lay.has_static_ood_anchor ? 1U : 0U));
            if (lay.has_static_ood_anchor) {
                ood_zs.push_back(static_ood_zs[t]);
            }
            for (uint32_t o = 0; o < regime_.num_ood_samples; ++o) {
                const std::string opref = "pcs/t" + std::to_string(t) + "/ood" + std::to_string(o);
                const ExtField z_ood = squeeze_ext_ood(tr, opref + "/z", lay.n_code, ood_zs);
                ood_zs.push_back(z_ood);
                const ExtField y_ood = tp.ood_evals[o];
                tr.absorb_ext(opref + "/y", y_ood);
                const ExtField alpha_ood = squeeze_ext_nonzero(tr, opref + "/alpha");
                v_cur += alpha_ood * y_ood;
                ood_claims.push_back(OodTensorClaim{alpha_ood, z_ood});
            }
        }

        // Collapse each TensorMatrixTerm's row weight once: eff_scale_k = tree_scale * scale_k * <w_R, eq_row_k>
        struct FoldedTensorClaim {
            ExtField eff_scale;
            std::vector<ExtField> col_point;  // len = log2_k_msg
        };
        std::vector<FoldedTensorClaim> ft_claims;
        ft_claims.reserve(tree_tensors[t].size());
        for (const auto& tm : tree_tensors[t]) {
            ExtField row_dot = ExtField::zero();
            for (size_t r = 0; r < tm.eq_row.size(); ++r) {
                row_dot += rm_outcomes[t].w_row[static_cast<size_t>(tm.row_start) + r] * tm.eq_row[r];
            }
            const ExtField eff = tree_scales[t] * tm.scale * row_dot;
            if (!eff.is_zero()) {
                ft_claims.push_back(FoldedTensorClaim{eff, tm.full_col_point});
            }
        }

        // Optional dense fallback (only allocated if bilinear_terms were explicitly added)
        std::vector<ExtField> dense_q_cur;
        const bool has_dense = !tree_denses[t].empty();
        if (has_dense) {
            dense_q_cur.assign(static_cast<size_t>(lay.k_msg), ExtField::zero());
            for (const auto& dm : tree_denses[t]) {
                const ExtField eff = tree_scales[t] * dm.scale * ExtField::dot_n(rm_outcomes[t].w_row, dm.q_row);
                for (size_t c = 0; c < dm.q_col.size(); ++c) {
                    dense_q_cur[c] += eff * dm.q_col[c];
                }
            }
        }

        const auto sched = compute_code_switch_schedule(lay, regime_);
        if (tp.rounds.size() != sched.size()) {
            throw std::runtime_error("Verifier: Code-Switch round count mismatch");
        }
        all_round_chals[t].resize(sched.size());

        uint32_t bit_offset = 0;
        for (size_t r = 0; r < sched.size(); ++r) {
            const uint32_t F = sched[r].fold_factor;
            const uint32_t logF = log2_exact_u64(F);
            const auto& rp = tp.rounds[r];
            if (rp.fold_factor != F || rp.k_next != sched[r].k_next || rp.n_next != sched[r].n_next ||
                rp.fold_sc_evals.size() != logF) {
                throw std::runtime_error("Verifier: malformed CodeSwitchRoundProof metadata");
            }

            const std::string rpref = "pcs/t" + std::to_string(t) + "/cs" + std::to_string(r);
            tr.absorb_digest(rpref + "/root", rp.root);

            ExtField cur_sc = v_cur;
            std::vector<ExtField> g_vec(logF);
            for (uint32_t b = 0; b < logF; ++b) {
                const ExtField h0 = rp.fold_sc_evals[b][0];
                const ExtField h2 = rp.fold_sc_evals[b][1];
                const ExtField h1 = cur_sc - h0;  // h(1) omitted!
                tr.absorb_ext(rpref + "/sc" + std::to_string(b) + "_h0", h0);
                tr.absorb_ext(rpref + "/sc" + std::to_string(b) + "_h2", h2);
                const ExtField gb = tr.squeeze_ext(rpref + "/sc" + std::to_string(b) + "_g");
                g_vec[b] = gb;
                cur_sc = eval_quad_012(h0, h1, h2, gb);
            }

            all_round_chals[t][r].w_r = build_eq_table(g_vec);
            tr.absorb_ext(rpref + "/tau_r", rp.tau_r);
            all_round_chals[t][r].lam_r = squeeze_ext_nonzero(tr, rpref + "/lam_r");
            v_cur = rp.tau_r + all_round_chals[t][r].lam_r * cur_sc;

            // Fold tensor column claims in O(logF) per claim (NO length-K_cur allocation!)
            for (auto& ft : ft_claims) {
                const auto sub_pt = std::span<const ExtField>(ft.col_point).subspan(bit_offset, logF);
                ft.eff_scale *= eq_at_points_local(g_vec, sub_pt);
            }
            // Fold rank-1 geometric OOD claims (1, z, z^2, ...) in O(logF) per sample!
            for (auto& oc : ood_claims) {
                ExtField z_pow = oc.z_cur;
                for (uint32_t b = 0; b < logF; ++b) {
                    oc.eff_scale *= (ExtField::one() + g_vec[b] * (z_pow - ExtField::one()));
                    z_pow = z_pow * z_pow;
                }
                oc.z_cur = z_pow;
            }
            if (has_dense) {
                const size_t k_next = static_cast<size_t>(sched[r].k_next);
                std::vector<ExtField> next_dense(k_next, ExtField::zero());
                for (size_t c = 0; c < k_next; ++c) {
                    ExtField acc = ExtField::zero();
                    for (uint32_t s = 0; s < F; ++s) {
                        acc += all_round_chals[t][r].w_r[s] * dense_q_cur[c * F + s];
                    }
                    next_dense[c] = acc;
                }
                dense_q_cur = std::move(next_dense);
            }
            bit_offset += logF;
        }

        // Verify base polynomial degree bound & exact inner product <base_poly, q_base> == v_cur!
        const uint64_t k_base = sched.empty() ? lay.k_msg : sched.back().k_next;
        const uint64_t l_base = sched.empty() ? lay.k_poly : sched.back().l_next();
        if (tp.base_poly.size() != l_base) {
            throw std::runtime_error("Verifier: base_poly degree/length violation");
        }
        tr.absorb_ext_vec("pcs/t" + std::to_string(t) + "/base_poly", tp.base_poly);

        std::vector<ExtField> q_base(static_cast<size_t>(l_base), ExtField::zero());
        if (has_dense) {
            ARCHZKP_CHECK(dense_q_cur.size() == k_base);
            std::copy(dense_q_cur.begin(), dense_q_cur.end(), q_base.begin());
        }
        const uint32_t rem_bits = lay.log2_k_msg - bit_offset;
        ARCHZKP_CHECK((1ULL << rem_bits) == k_base);
        // Deduplicate identical rem_bits coordinate suffixes & accumulate via Split-Eq (0 per-claim k_base allocs!).
        struct DedupBaseTail {
            std::span<const ExtField> sub_pt;
            ExtField scale = ExtField::zero();
        };
        std::vector<DedupBaseTail> dedup_tails;
        dedup_tails.reserve(ft_claims.size());
        for (const auto& ft : ft_claims) {
            if (ft.eff_scale.is_zero()) continue;
            const auto sp = std::span<const ExtField>(ft.col_point).subspan(bit_offset, rem_bits);
            bool merged = false;
            for (auto& dt : dedup_tails) {
                if (sp.empty() || (dt.sub_pt[0] == sp[0] && std::equal(dt.sub_pt.begin(), dt.sub_pt.end(), sp.begin()))) {
                    dt.scale += ft.eff_scale;
                    merged = true;
                    break;
                }
            }
            if (!merged) {
                dedup_tails.push_back(DedupBaseTail{sp, ft.eff_scale});
            }
        }
        // Filter out any cancelled zero scales and fold sparse single-point tails in O(1).
        std::vector<DedupBaseTail> active_tails;
        active_tails.reserve(dedup_tails.size());
        for (const auto& dt : dedup_tails) {
            if (dt.scale.is_zero()) continue;
            const auto meta = analyze_sparse_eq_col(dt.sub_pt, rem_bits);
            if (meta.active_bits == 0U) {
                q_base[meta.col_offset] += dt.scale;
            } else {
                active_tails.push_back(dt);
            }
        }
        auto accum_tail_split_eq = [&](const DedupBaseTail& dt, std::span<ExtField> dst) {
            const auto meta = analyze_sparse_eq_col(dt.sub_pt, rem_bits);
            const uint32_t abits = meta.active_bits;
            const size_t off = meta.col_offset;
            const auto apt = dt.sub_pt.first(abits);
            const uint32_t log_lo = std::min<uint32_t>(abits, 8U);
            const uint32_t log_hi = abits - log_lo;
            const size_t n_lo = size_t(1) << log_lo;
            const size_t n_hi = size_t(1) << log_hi;
            const auto eq_lo = build_eq_table(apt.first(log_lo));
            const auto eq_hi = build_eq_table(apt.subspan(log_lo, log_hi));
            for (size_t hi = 0; hi < n_hi; ++hi) {
                const ExtField eh = dt.scale * eq_hi[hi];
                ExtField* dptr = dst.data() + off + (hi << log_lo);
                for (size_t lo = 0; lo < n_lo; ++lo) {
                    dptr[lo] += eh * eq_lo[lo];
                }
            }
        };
        if (!active_tails.empty()) {
#if defined(_OPENMP)
            if (active_tails.size() >= 4 && k_base >= 256ULL) {
                const int n_thr = static_cast<int>(std::min<size_t>(
                    {static_cast<size_t>(std::max(1, omp_get_max_threads())), active_tails.size(), 8ULL}));
                if (n_thr > 1) {
#pragma omp parallel num_threads(n_thr)
                    {
                        std::vector<ExtField> local_q(static_cast<size_t>(k_base), ExtField::zero());
#pragma omp for schedule(static)
                        for (int64_t ti = 0; ti < static_cast<int64_t>(active_tails.size()); ++ti) {
                            accum_tail_split_eq(active_tails[static_cast<size_t>(ti)], local_q);
                        }
#pragma omp critical
                        {
                            for (size_t c = 0; c < local_q.size(); ++c) {
                                q_base[c] += local_q[c];
                            }
                        }
                    }
                    active_tails.clear();
                }
            }
#endif
            for (const auto& dt : active_tails) {
                accum_tail_split_eq(dt, q_base);
            }
        }
        for (const auto& oc : ood_claims) {
            if (oc.eff_scale.is_zero()) continue;
            ExtField term = oc.eff_scale;
            for (size_t c = 0; c < q_base.size(); ++c) {
                q_base[c] += term;
                term *= oc.z_cur;
            }
        }
        if (ExtField::dot_n(tp.base_poly, q_base) != v_cur) {
            throw std::runtime_error("Verifier: base_poly inner product check failed on tree " + std::to_string(t));
        }
    }

    // Step 4: Verify Fiat-Shamir PoW & ALL Cap-Layer Merkle Proofs & Fold/Code-Switch Consistency!
    if (!tr.verify_pow("pcs/open_pow", regime_.pow_bits, proof.pow_nonce)) {
        throw std::runtime_error("Verifier: Fiat-Shamir PoW verification failed");
    }

    for (size_t t = 0; t < num_trees; ++t) {
        const auto& lay = trees_[t].layout;
        const auto& tp = proof.tree_proofs[t];
        const auto sched = compute_code_switch_schedule(lay, regime_);
        const uint64_t k_base = sched.empty() ? lay.k_msg : sched.back().k_next;
        const uint64_t n_base = sched.empty() ? lay.n_code : sched.back().n_next;
        const uint64_t n_min = lay.has_periodic_mask ? std::min<uint64_t>(n_base, lay.n_zk_code) : n_base;
        const uint64_t lift_ratio = lay.n_code / n_min;
        const uint32_t q_t = regime_.q_pcs_for_rate(lay.rate_inv);
        const uint32_t cap_t = regime_.cap_depth_for_rate(lay.rate_inv);
        const size_t q = q_t;
        const size_t m_rows = static_cast<size_t>(lay.m_rows);

        const auto base_cols = tr.squeeze_distinct_indices(
            "pcs/t" + std::to_string(t) + "/base_cols", n_min, q_t);
        std::vector<uint64_t> col0(q);
        for (size_t k = 0; k < q; ++k) {
            const uint64_t shift = squeeze_uniform_pow2(
                tr, "pcs/t" + std::to_string(t) + "/lift_" + std::to_string(k), lift_ratio);
            col0[k] = base_cols[k] + shift * n_min;
        }

        // 4.1 Verify Master Tree Cap-Layer Merkle Opening (validate sizes & depths BEFORE indexing!)
        const uint32_t exp_master_cap = CapMerkleOpening::effective_cap_depth(lay.tree_depth, cap_t);
        if (tp.master_merkle.tree_depth != lay.tree_depth ||
            tp.master_merkle.cap_depth != exp_master_cap ||
            tp.master_merkle.col_salts.size() != q) {
            throw std::runtime_error("Verifier: master_merkle metadata/col_salts mismatch");
        }
        if (lay.has_periodic_mask && tp.master_opened_periodic.size() != q) {
            throw std::runtime_error("Verifier: master_opened_periodic size mismatch");
        }
        std::vector<Digest256> master_leaves(q);
        if (!lay.is_ext) {
            if (tp.master_opened_fp.size() != q * m_rows) {
                throw std::runtime_error("Verifier: master_opened_fp size mismatch");
            }
            hash_master_leaves_batch_fp(
                lay, col0, tp.master_merkle.col_salts, tp.master_opened_periodic,
                tp.master_opened_fp, master_leaves);
        } else {
            if (tp.master_opened_ext.size() != q * m_rows) {
                throw std::runtime_error("Verifier: master_opened_ext size mismatch");
            }
            hash_master_leaves_batch_ext(
                lay, col0, tp.master_merkle.col_salts, tp.master_opened_periodic,
                tp.master_opened_ext, master_leaves);
        }
        if (!verify_cap_merkle_opening(trees_[t].root, tp.master_merkle, col0, master_leaves)) {
            throw std::runtime_error("Verifier: Master Tree Cap-Layer Merkle verification failed");
        }

        // 4.2 Verify B_0 (+ B_1) Tree Cap-Layer Merkle Opening
        if (tp.b0_merkle.tree_depth != lay.tree_depth ||
            tp.b0_merkle.cap_depth != exp_master_cap ||
            tp.b0_merkle.col_salts.size() != q) {
            throw std::runtime_error("Verifier: b0_merkle metadata/col_salts mismatch");
        }
        if (tp.b0_opened.size() != q || (lay.has_periodic_mask && tp.b1_opened.size() != q)) {
            throw std::runtime_error("Verifier: B_0/B_1 opened columns size mismatch");
        }
        const uint32_t b0_tree_tag = 0x20000000U | static_cast<uint32_t>(t);
        std::vector<Digest256> b0_leaves(q);
        hash_aux_b0_b1_leaves_batch_ext(
            b0_tree_tag, lay.has_periodic_mask, lay.n_code, col0, tp.b0_merkle.col_salts,
            tp.b0_opened, tp.b1_opened, b0_leaves);
        if (!verify_cap_merkle_opening(tp.b0_root, tp.b0_merkle, col0, b0_leaves)) {
            throw std::runtime_error("Verifier: B_0 Tree Cap-Layer Merkle verification failed");
        }

        // 4.3 Verify Periodic Mask Row consistency: B_1(y) + lambda_init * M_short(y) == m_blind(y)
        if (lay.has_periodic_mask) {
            const uint64_t zk_mask = lay.n_zk_code - 1ULL;
            std::vector<uint64_t> zk_pos(q);
            for (size_t k = 0; k < q; ++k) {
                zk_pos[k] = col0[k] & zk_mask;
            }
            std::vector<ExtField> m_blind_evals(q);
            eval_rs_poly_ext_at_positions(proof.m_blind, lay.rate_inv, zk_pos, m_blind_evals);
            for (size_t k = 0; k < q; ++k) {
                const ExtField lhs = tp.b1_opened[k] + lambda_init * tp.master_opened_periodic[k];
                if (lhs != m_blind_evals[k]) {
                    throw std::runtime_error("Verifier: Periodic mask row opening consistency check failed");
                }
            }
        }

        // 4.4 Verify all Recursive Code-Switch Trees' Cap-Layer Merkle Openings
        for (size_t r = 0; r < sched.size(); ++r) {
            const uint32_t F = sched[r].fold_factor;
            const uint64_t n_next = sched[r].n_next;
            const uint32_t exp_r_depth = log2_exact_u64(n_next);
            const uint32_t exp_r_cap = CapMerkleOpening::effective_cap_depth(exp_r_depth, cap_t);
            const auto& rp = tp.rounds[r];
            if (rp.merkle.tree_depth != exp_r_depth ||
                rp.merkle.cap_depth != exp_r_cap ||
                rp.merkle.col_salts.size() != q) {
                throw std::runtime_error("Verifier: Code-Switch Round merkle metadata/col_salts mismatch");
            }
            if (rp.opened_cols.size() != q * static_cast<size_t>(F + 1U)) {
                throw std::runtime_error("Verifier: Code-Switch opened_cols size mismatch");
            }
            const uint32_t fold_tree_tag = 0x50000000U | (static_cast<uint32_t>(t) << 8) | static_cast<uint32_t>(r);
            std::vector<uint64_t> col_r(q);
            for (size_t k = 0; k < q; ++k) {
                col_r[k] = col0[k] & (n_next - 1ULL);
            }
            std::vector<Digest256> leaves_r(q);
            hash_aux_tree_leaves_batch_ext(
                fold_tree_tag, F + 1U, n_next, col_r, rp.merkle.col_salts, rp.opened_cols, leaves_r);
            if (!verify_cap_merkle_opening(rp.root, rp.merkle, col_r, leaves_r)) {
                throw std::runtime_error("Verifier: Code-Switch Round " + std::to_string(r) +
                                         " Cap-Layer Merkle verification failed");
            }
        }

        // 4.5 Verify EXACT algebraic Fold + Code-Switch chain across all q_t columns!
        std::vector<uint64_t> base_pos(q);
        for (size_t k = 0; k < q; ++k) {
            base_pos[k] = sched.empty() ? col0[k] : (col0[k] & (n_base - 1ULL));
        }
        std::vector<ExtField> base_evals(q);
        eval_rs_poly_ext_at_positions_folded(
            tp.base_poly, static_cast<size_t>(k_base), lay.rate_inv, base_pos, base_evals);

        for (size_t k = 0; k < q; ++k) {
            ExtField row_dot = ExtField::zero();
            if (!lay.is_ext) {
                row_dot = dot_ext_fp(rm_outcomes[t].w_row,
                                     std::span<const Fp>(tp.master_opened_fp.data() + k * m_rows, m_rows));
            } else {
                row_dot = ExtField::dot_n(rm_outcomes[t].w_row,
                                          std::span<const ExtField>(tp.master_opened_ext.data() + k * m_rows, m_rows));
            }
            ExtField lhs = tp.b0_opened[k] + lambda_init * row_dot;

            if (sched.empty()) {
                if (lhs != base_evals[k]) {
                    throw std::runtime_error("Verifier: Pass-0 base-case polynomial opening mismatch");
                }
            } else {
                // Level 0 -> Round 0: u^(0)(x_0) == sum_{s=0}^{F-1} x_0^s * U_s^(0)(x_0^F)
                for (size_t r = 0; r < sched.size(); ++r) {
                    const uint32_t F = sched[r].fold_factor;
                    const uint64_t n_cur = sched[r].n_cur;
                    const uint64_t pos_cur = col0[k] & (n_cur - 1ULL);
                    const Fp x_cur = ntt_domain_point(n_cur, pos_cur);
                    const auto& rp = tp.rounds[r];
                    const ExtField* col_ptr = rp.opened_cols.data() + k * (F + 1U);

                    // Horner evaluation of sum_{s=0}^{F-1} x_cur^s * U_s(x_cur^F)
                    ExtField rhs = ExtField::zero();
                    for (int s = static_cast<int>(F) - 1; s >= 0; --s) {
                        rhs = rhs * x_cur + col_ptr[static_cast<size_t>(s)];
                    }
                    if (lhs != rhs) {
                        throw std::runtime_error("Verifier: Code-Switch coset consistency failed at round " +
                                                 std::to_string(r));
                    }

                    // Fold 16 rows + blinding row B^(r) for next level!
                    const auto& ch = all_round_chals[t][r];
                    ExtField folded_u = ExtField::zero();
                    for (uint32_t s = 0; s < F; ++s) {
                        folded_u += ch.w_r[s] * col_ptr[s];
                    }
                    lhs = col_ptr[F] + ch.lam_r * folded_u;
                }

                // Final level: folded Round R-1 == base_poly(omega_{n_base}^{col_base})
                if (lhs != base_evals[k]) {
                    throw std::runtime_error("Verifier: Final base-case Code-Switch opening mismatch");
                }
            }
        }
    }
}

// ============================================================================
// 32-Byte PRF Seed ModelVault (Atomic POSIX fsync + 0600 + Quota Enforcement)
// ============================================================================

ModelVault::ModelVault(std::string dir_path) : dir_path_(std::move(dir_path)) {
    if (dir_path_.empty()) {
        throw std::invalid_argument("ModelVault dir_path must be non-empty");
    }
}

void ModelVault::create(const ModelVaultHeader& header) const {
    if (header.tier_id.empty()) {
        throw std::invalid_argument("ModelVaultHeader tier_id must be non-empty");
    }
    if (header.pow_bits > 32U) {
        throw std::invalid_argument("ModelVaultHeader pow_bits > 32");
    }
    if (header.cap_depth > 20U) {
        throw std::invalid_argument("ModelVaultHeader cap_depth > 20");
    }
    if (header.used_queries > header.max_queries) {
        throw std::invalid_argument("ModelVaultHeader used_queries > max_queries");
    }
    if (header.cap_nodes.size() != (size_t(1) << header.cap_depth)) {
        throw std::invalid_argument("ModelVaultHeader cap_nodes size != 2^cap_depth");
    }
    if (!verify_cap_root(header.root, header.cap_nodes)) {
        throw std::invalid_argument("ModelVaultHeader cap_nodes do not hash to root");
    }

    const std::filesystem::path dir(dir_path_);
    const std::filesystem::path hdr_path = dir / "vault_header.bin";
    const std::filesystem::path quota_path = dir / "quota_state.bin";

#if !defined(_WIN32)
    // Check lstat on vault_dir BEFORE touching any child path (blocks symlink traversal on pre-existing dir_path_)
    struct stat dst {};
    if (::lstat(dir_path_.c_str(), &dst) == 0) {
        if (S_ISLNK(dst.st_mode) || !S_ISDIR(dst.st_mode)) {
            throw std::runtime_error("ModelVault: refusing symlink or non-directory vault path: " + dir_path_);
        }
        if (dst.st_uid != ::geteuid()) {
            throw std::runtime_error("ModelVault: refusing vault directory not owned by current user: " + dir_path_);
        }
        if (::chmod(dir_path_.c_str(), 0700) != 0) {
            throw std::runtime_error("ModelVault: chmod 0700 failed: " + dir_path_);
        }
    } else {
        if (::mkdir(dir_path_.c_str(), 0700) != 0 && errno != EEXIST) {
            throw std::runtime_error("ModelVault: mkdir 0700 failed: " + dir_path_);
        }
        verify_vault_dir_strict_0700(dir_path_);
    }
    struct stat fst {};
    if (::lstat(hdr_path.c_str(), &fst) == 0 || ::lstat(quota_path.c_str(), &fst) == 0) {
        throw std::runtime_error("ModelVault already initialized at " + dir_path_ +
                                 "; refusing to overwrite or reset query quota");
    }
#else
    if (std::filesystem::exists(hdr_path) || std::filesystem::exists(quota_path)) {
        throw std::runtime_error("ModelVault already initialized at " + dir_path_ +
                                 "; refusing to overwrite or reset query quota");
    }
    std::filesystem::create_directories(dir);
#endif

    ScopedFileLock lock(dir_path_ + "/.vault.lock");
#if !defined(_WIN32)
    if (::lstat(hdr_path.c_str(), &fst) == 0 || ::lstat(quota_path.c_str(), &fst) == 0) {
        throw std::runtime_error("ModelVault already initialized (under lock): " + dir_path_);
    }
#else
    if (std::filesystem::exists(hdr_path) || std::filesystem::exists(quota_path)) {
        throw std::runtime_error("ModelVault already initialized (under lock): " + dir_path_);
    }
#endif

    BinaryWriter hw;
    hw.write_fixed_magic(kVaultHdrMagic);
    hw.write_bytes(header.prf_seed);
    hw.write_string(header.tier_id);
    hw.write_u8(static_cast<uint8_t>(header.regime));
    hw.write_u32_le(header.pow_bits);
    hw.write_u64_le(header.max_queries);
    hw.write_u32_le(header.cap_depth);
    write_digest(hw, header.root);
    for (const auto& d : header.cap_nodes) {
        write_digest(hw, d);
    }
    const Digest256 hdr_mac = compute_vault_header_mac(header.prf_seed, hw.data());
    write_digest(hw, hdr_mac);

    const auto q_payload = encode_quota_payload(header.prf_seed, header.used_queries, header.max_queries, header.root);
    atomic_write_file_0600(dir_path_, "vault_header.bin", hw.data());
    atomic_write_file_0600(dir_path_, "quota_state.bin", q_payload);
}

namespace {

ModelVaultHeader load_vault_unlocked(const std::string& dir_path) {
    verify_vault_dir_strict_0700(dir_path);
    const auto h_raw = read_vault_file_strict_0600(dir_path + "/vault_header.bin", 34ULL * 1024ULL * 1024ULL, false);
    if (h_raw.size() < 40) {
        throw std::runtime_error("ModelVault: truncated vault_header.bin");
    }

    BinaryReader r(h_raw);
    r.expect_fixed_magic(kVaultHdrMagic);
    ModelVaultHeader hdr;
    const auto seed_sp = r.read_bytes(32);
    std::memcpy(hdr.prf_seed.data(), seed_sp.data(), 32);
    const Digest256 expected_mac = compute_vault_header_mac(
        hdr.prf_seed, std::span<const uint8_t>(h_raw.data(), h_raw.size() - 32));
    hdr.tier_id = r.read_string(64);
    const uint8_t reg_u8 = r.read_u8();
    if (reg_u8 > 2U) throw std::runtime_error("ModelVault: invalid SecurityRegime byte");
    hdr.regime = static_cast<SecurityRegime>(reg_u8);
    hdr.pow_bits = r.read_u32_le();
    if (hdr.pow_bits > 32U) throw std::runtime_error("ModelVault: invalid pow_bits");
    hdr.max_queries = r.read_u64_le();
    hdr.cap_depth = r.read_u32_le();
    if (hdr.cap_depth > 20U) throw std::runtime_error("ModelVault: invalid cap_depth");
    hdr.root = read_digest(r);
    const size_t cap_count = size_t(1) << hdr.cap_depth;
    if (r.remaining() != 32ULL * static_cast<uint64_t>(cap_count) + 32ULL) {
        throw std::runtime_error("ModelVault: vault_header.bin length mismatch for cap_depth");
    }
    hdr.cap_nodes.resize(cap_count);
    for (auto& d : hdr.cap_nodes) d = read_digest(r);
    const Digest256 got_mac = read_digest(r);
    if (!r.eof() || !ct_eq_32(got_mac, expected_mac)) {
        throw std::runtime_error("ModelVault: vault_header.bin keyed MAC mismatch");
    }
    if (!verify_cap_root(hdr.root, hdr.cap_nodes)) {
        throw std::runtime_error("ModelVault: stored cap_nodes do not match root");
    }

    const auto q_raw = read_vault_file_strict_0600(dir_path + "/quota_state.bin", 88ULL, /*exact_size=*/true);
    uint64_t q_used = 0, q_max = 0;
    Digest256 q_root{};
    decode_quota_payload(hdr.prf_seed, q_raw, q_used, q_max, q_root);
    if (q_max != hdr.max_queries || !ct_eq_32(q_root, hdr.root) || q_used > hdr.max_queries) {
        throw std::runtime_error("ModelVault: quota_state.bin does not match vault_header.bin");
    }
    hdr.used_queries = q_used;
    return hdr;
}

}  // namespace

ModelVaultHeader ModelVault::load() const {
    verify_vault_dir_strict_0700(dir_path_);
    ScopedFileLock lock(dir_path_ + "/.vault.lock", /*shared=*/true);
    return load_vault_unlocked(dir_path_);
}

uint64_t ModelVault::consume_query_quota() const {
    verify_vault_dir_strict_0700(dir_path_);
    ScopedFileLock lock(dir_path_ + "/.vault.lock", /*shared=*/false);
    const ModelVaultHeader hdr = load_vault_unlocked(dir_path_);
    if (hdr.max_queries == 0ULL) {
        throw QuotaExhaustedError("ModelVault is permanently sealed (max_queries == 0; C_{M,0} cannot serve online queries)");
    }
    if (hdr.used_queries >= hdr.max_queries) {
        throw QuotaExhaustedError("ModelVault query quota exhausted: " + std::to_string(hdr.used_queries) +
                                  " / " + std::to_string(hdr.max_queries));
    }
    const uint64_t consumed_idx = hdr.used_queries;
    const uint64_t new_used = consumed_idx + 1ULL;
    const auto q_payload = encode_quota_payload(hdr.prf_seed, new_used, hdr.max_queries, hdr.root);
    atomic_write_file_0600(dir_path_, "quota_state.bin", q_payload);
    return consumed_idx;
}

uint64_t ModelVault::used_queries() const {
    return load().used_queries;
}

uint64_t ModelVault::max_queries() const {
    return load().max_queries;
}

namespace cuda {

void parallel_scatter_leaf_slice_omp(Digest256* host_leaves_base,
                                     const Digest256* src_slice,
                                     uint64_t q_base,
                                     uint64_t q_cnt,
                                     uint32_t rate_inv,
                                     uint32_t c0,
                                     uint32_t gc_cnt) noexcept {
    if (q_cnt == 0ULL || gc_cnt == 0U || host_leaves_base == nullptr || src_slice == nullptr) {
        return;
    }
    if (gc_cnt == rate_inv && c0 == 0U) {
        constexpr uint64_t kChunkLeaves = 16384ULL;  // 512 KiB per OpenMP chunk
        const uint64_t total_leaves = q_cnt * static_cast<uint64_t>(gc_cnt);
        Digest256* dst_base = host_leaves_base + static_cast<size_t>(q_base * static_cast<uint64_t>(rate_inv));
        const int64_t n_chunks = static_cast<int64_t>((total_leaves + kChunkLeaves - 1ULL) / kChunkLeaves);
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (n_chunks >= 4)
#endif
        for (int64_t ci = 0; ci < n_chunks; ++ci) {
            const uint64_t off = static_cast<uint64_t>(ci) * kChunkLeaves;
            const uint64_t cnt = std::min<uint64_t>(kChunkLeaves, total_leaves - off);
            std::memcpy(dst_base + static_cast<size_t>(off),
                        src_slice + static_cast<size_t>(off),
                        static_cast<size_t>(cnt) * sizeof(Digest256));
        }
        return;
    }
    const size_t copy_bytes = static_cast<size_t>(gc_cnt) * sizeof(Digest256);
    const uint64_t r_inv = static_cast<uint64_t>(rate_inv);
    const uint64_t c0_u64 = static_cast<uint64_t>(c0);
    const uint64_t gc_u64 = static_cast<uint64_t>(gc_cnt);
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (q_cnt >= 4096ULL)
#endif
    for (int64_t qi = 0; qi < static_cast<int64_t>(q_cnt); ++qi) {
        const uint64_t qu = static_cast<uint64_t>(qi);
        std::memcpy(host_leaves_base + static_cast<size_t>((q_base + qu) * r_inv + c0_u64),
                    src_slice + static_cast<size_t>(qu * gc_u64),
                    copy_bytes);
    }
}

}  // namespace cuda

}  // namespace archzkp
