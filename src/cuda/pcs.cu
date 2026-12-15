#include "archzkp/pcs/pcs.hpp"

#include <algorithm>
#include <cstdlib>
#include <cuda_runtime.h>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#if defined(_OPENMP)
#include <omp.h>
#endif

namespace archzkp::cuda {

// Multi-threaded OpenMP host memcpy compiled with -fopenmp in src/cpu/iop.cpp (saturates PCIe Gen5 H2D/D2H!).
void parallel_host_memcpy_omp(void* dst, const void* src, size_t bytes) noexcept;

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
    DeviceBuf(DeviceBuf&& o) noexcept : ptr(o.ptr) { o.ptr = nullptr; }
    DeviceBuf& operator=(DeviceBuf&& o) noexcept {
        if (this != &o) {
            if (ptr != nullptr) (void)cudaFree(ptr);
            ptr = o.ptr;
            o.ptr = nullptr;
        }
        return *this;
    }
    ~DeviceBuf() {
        if (ptr != nullptr) {
            (void)cudaFree(ptr);
        }
    }
    T* get() const noexcept { return ptr; }
    T* release() noexcept {
        T* p = ptr;
        ptr = nullptr;
        return p;
    }
    void reset() noexcept {
        if (ptr != nullptr) {
            (void)cudaFree(ptr);
            ptr = nullptr;
        }
    }
};

std::shared_ptr<void> make_gpu_buf_shared(void* raw_dev_ptr) {
    return std::shared_ptr<void>(raw_dev_ptr, [](void* p) noexcept {
        if (p != nullptr) {
            (void)cudaFree(p);
        }
    });
}

// Reusable 2 x 64 MiB double-buffered pinned host staging pool for peak PCIe Gen5 H2D/D2H bandwidth
// with <= 128 MiB host RAM overhead and zero per-call cudaHostAlloc latency.
struct PinnedStagingPool {
    static constexpr size_t kSlotBytes = 64ULL * 1024ULL * 1024ULL;
    std::mutex mu;
    bool initialized = false;
    uint8_t* slots[2] = {nullptr, nullptr};
    cudaStream_t stream = nullptr;
    cudaEvent_t events[2] = {nullptr, nullptr};

    void ensure_init() {
        if (initialized) return;
        for (int i = 0; i < 2; ++i) {
            check_cuda(cudaHostAlloc(&slots[i], kSlotBytes, cudaHostAllocDefault), "cudaHostAlloc pinned stage");
            check_cuda(cudaEventCreateWithFlags(&events[i], cudaEventDisableTiming), "cudaEventCreate stage");
        }
        // Use cudaStreamDefault (blocking with legacy stream 0) so H2D/D2H transfers are
        // strictly ordered with all stream-0 kernels while overlapping host memcpy with PCIe DMA.
        check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamDefault), "cudaStreamCreate stage");
        initialized = true;
    }
};

PinnedStagingPool& pinned_stage_pool() {
    static PinnedStagingPool* inst = new PinnedStagingPool();
    return *inst;
}

inline void parallel_host_memcpy(void* dst, const void* src, size_t bytes) noexcept {
    parallel_host_memcpy_omp(dst, src, bytes);
}

void h2d_fast_stream(void* d_dst, const void* h_src, size_t bytes, cudaStream_t stream, const char* what) {
    if (bytes == 0) return;
    if (bytes <= (4ULL << 20)) {
        if (stream != nullptr) {
            check_cuda(cudaMemcpyAsync(d_dst, h_src, bytes, cudaMemcpyHostToDevice, stream), what);
            check_cuda(cudaStreamSynchronize(stream), what);
        } else {
            check_cuda(cudaMemcpy(d_dst, h_src, bytes, cudaMemcpyHostToDevice), what);
        }
        return;
    }
    auto& pool = pinned_stage_pool();
    std::lock_guard<std::mutex> lk(pool.mu);
    pool.ensure_init();
    cudaStream_t eff_stream = (stream != nullptr) ? stream : pool.stream;
    auto* dst_b = static_cast<uint8_t*>(d_dst);
    const auto* src_b = static_cast<const uint8_t*>(h_src);
    bool slot_pending[2] = {false, false};
    int cur = 0;
    for (size_t off = 0; off < bytes; off += PinnedStagingPool::kSlotBytes) {
        const size_t chunk = std::min(PinnedStagingPool::kSlotBytes, bytes - off);
        if (slot_pending[cur]) {
            check_cuda(cudaEventSynchronize(pool.events[cur]), what);
            slot_pending[cur] = false;
        }
        parallel_host_memcpy(pool.slots[cur], src_b + off, chunk);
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

void h2d_fast(void* d_dst, const void* h_src, size_t bytes, const char* what) {
    h2d_fast_stream(d_dst, h_src, bytes, nullptr, what);
}

void d2h_fast(void* h_dst, const void* d_src, size_t bytes, const char* what) {
    if (bytes == 0) return;
    if (bytes <= (4ULL << 20)) {
        check_cuda(cudaMemcpy(h_dst, d_src, bytes, cudaMemcpyDeviceToHost), what);
        return;
    }
    auto& pool = pinned_stage_pool();
    std::lock_guard<std::mutex> lk(pool.mu);
    pool.ensure_init();
    auto* dst_b = static_cast<uint8_t*>(h_dst);
    const auto* src_b = static_cast<const uint8_t*>(d_src);

    size_t pending_off[2] = {0, 0};
    size_t pending_len[2] = {0, 0};
    bool slot_pending[2] = {false, false};
    int cur = 0;
    for (size_t off = 0; off < bytes; off += PinnedStagingPool::kSlotBytes) {
        const size_t chunk = std::min(PinnedStagingPool::kSlotBytes, bytes - off);
        if (slot_pending[cur]) {
            check_cuda(cudaEventSynchronize(pool.events[cur]), what);
            parallel_host_memcpy(dst_b + pending_off[cur], pool.slots[cur], pending_len[cur]);
            slot_pending[cur] = false;
        }
        check_cuda(cudaMemcpyAsync(pool.slots[cur], src_b + off, chunk, cudaMemcpyDeviceToHost, pool.stream), what);
        check_cuda(cudaEventRecord(pool.events[cur], pool.stream), what);
        pending_off[cur] = off;
        pending_len[cur] = chunk;
        slot_pending[cur] = true;
        cur ^= 1;
    }
    for (int i = 0; i < 2; ++i) {
        const int s = cur ^ i;
        if (slot_pending[s]) {
            check_cuda(cudaEventSynchronize(pool.events[s]), what);
            parallel_host_memcpy(dst_b + pending_off[s], pool.slots[s], pending_len[s]);
        }
    }
}

bool device_supports_imma_sm80() noexcept {
    static const bool supported = []() -> bool {
        int dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess) return false;
        int major = 0;
        if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) return false;
        return major >= 8;
    }();
    return supported;
}

// ============================================================================
// Hopper (sm_90a) 7-Round 32-bit BLAKE3-256 Device Primitives (0 B Spills)
// ============================================================================

__device__ __constant__ uint32_t kPcsBlake3Iv[8] = {
    0x6A09E667U, 0xBB67AE85U, 0x3C6EF372U, 0xA54FF53AU,
    0x510E527FU, 0x9B05688CU, 0x1F83D9ABU, 0x5BE0CD19U,
};

constexpr uint32_t kB3FlagChunkStart = 1U << 0;
constexpr uint32_t kB3FlagChunkEnd   = 1U << 1;
constexpr uint32_t kB3FlagParent     = 1U << 2;
constexpr uint32_t kB3FlagRoot       = 1U << 3;
constexpr uint32_t kB3FlagKeyed      = 1U << 4;
constexpr uint32_t kB3FlagKeyedRoot  = kB3FlagKeyed | kB3FlagChunkStart | kB3FlagChunkEnd | kB3FlagRoot;

constexpr uint32_t kMaxB3StackDepth = 14U;  // Supports up to 2^14 = 16,384 chunks (16 MiB / leaf)

__device__ __forceinline__ uint32_t dev_rotr32(uint32_t x, uint32_t n) {
    return __funnelshift_r(x, x, n);
}

__device__ __forceinline__ void dev_b3_g(uint32_t& a, uint32_t& b, uint32_t& c, uint32_t& d,
                                         uint32_t mx, uint32_t my) {
    a = a + b + mx;
    d = dev_rotr32(d ^ a, 16U);
    c = c + d;
    b = dev_rotr32(b ^ c, 12U);
    a = a + b + my;
    d = dev_rotr32(d ^ a, 8U);
    c = c + d;
    b = dev_rotr32(b ^ c, 7U);
}

#define PCS_B3_ROUND(s, m, i0, i1, i2, i3, i4, i5, i6, i7, i8, i9, i10, i11, i12, i13, i14, i15) \
    do {                                                                                           \
        dev_b3_g(s[0], s[4], s[8],  s[12], m[i0],  m[i1]);                                         \
        dev_b3_g(s[1], s[5], s[9],  s[13], m[i2],  m[i3]);                                         \
        dev_b3_g(s[2], s[6], s[10], s[14], m[i4],  m[i5]);                                         \
        dev_b3_g(s[3], s[7], s[11], s[15], m[i6],  m[i7]);                                         \
        dev_b3_g(s[0], s[5], s[10], s[15], m[i8],  m[i9]);                                         \
        dev_b3_g(s[1], s[6], s[11], s[12], m[i10], m[i11]);                                        \
        dev_b3_g(s[2], s[7], s[8],  s[13], m[i12], m[i13]);                                        \
        dev_b3_g(s[3], s[4], s[9],  s[14], m[i14], m[i15]);                                        \
    } while (0)

__device__ __forceinline__ void dev_blake3_compress_in_place(uint32_t cv[8],
                                                             const uint32_t m[16],
                                                             uint64_t counter,
                                                             uint32_t block_len,
                                                             uint32_t flags) {
    uint32_t s[16];
    s[0] = cv[0];
    s[1] = cv[1];
    s[2] = cv[2];
    s[3] = cv[3];
    s[4] = cv[4];
    s[5] = cv[5];
    s[6] = cv[6];
    s[7] = cv[7];
    s[8] = kPcsBlake3Iv[0];
    s[9] = kPcsBlake3Iv[1];
    s[10] = kPcsBlake3Iv[2];
    s[11] = kPcsBlake3Iv[3];
    s[12] = static_cast<uint32_t>(counter);
    s[13] = static_cast<uint32_t>(counter >> 32);
    s[14] = block_len;
    s[15] = flags;

    PCS_B3_ROUND(s, m, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
    PCS_B3_ROUND(s, m, 2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8);
    PCS_B3_ROUND(s, m, 3, 4, 10, 12, 13, 2, 7, 14, 6, 5, 9, 0, 11, 15, 8, 1);
    PCS_B3_ROUND(s, m, 10, 7, 12, 9, 14, 3, 13, 15, 4, 0, 11, 2, 5, 8, 1, 6);
    PCS_B3_ROUND(s, m, 12, 13, 9, 11, 15, 10, 14, 8, 7, 2, 5, 3, 0, 1, 6, 4);
    PCS_B3_ROUND(s, m, 9, 14, 11, 5, 8, 12, 15, 1, 13, 3, 0, 10, 2, 6, 4, 7);
    PCS_B3_ROUND(s, m, 11, 15, 5, 0, 1, 9, 8, 6, 14, 10, 2, 12, 3, 4, 7, 13);

    cv[0] = s[0] ^ s[8];
    cv[1] = s[1] ^ s[9];
    cv[2] = s[2] ^ s[10];
    cv[3] = s[3] ^ s[11];
    cv[4] = s[4] ^ s[12];
    cv[5] = s[5] ^ s[13];
    cv[6] = s[6] ^ s[14];
    cv[7] = s[7] ^ s[15];
}

__device__ __forceinline__ void dev_blake3_compress_xof(const uint32_t cv[8],
                                                        const uint32_t m[16],
                                                        uint64_t counter,
                                                        uint32_t block_len,
                                                        uint32_t flags,
                                                        uint32_t out[16]) {
    uint32_t s[16];
    s[0] = cv[0];
    s[1] = cv[1];
    s[2] = cv[2];
    s[3] = cv[3];
    s[4] = cv[4];
    s[5] = cv[5];
    s[6] = cv[6];
    s[7] = cv[7];
    s[8] = kPcsBlake3Iv[0];
    s[9] = kPcsBlake3Iv[1];
    s[10] = kPcsBlake3Iv[2];
    s[11] = kPcsBlake3Iv[3];
    s[12] = static_cast<uint32_t>(counter);
    s[13] = static_cast<uint32_t>(counter >> 32);
    s[14] = block_len;
    s[15] = flags;

    PCS_B3_ROUND(s, m, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
    PCS_B3_ROUND(s, m, 2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8);
    PCS_B3_ROUND(s, m, 3, 4, 10, 12, 13, 2, 7, 14, 6, 5, 9, 0, 11, 15, 8, 1);
    PCS_B3_ROUND(s, m, 10, 7, 12, 9, 14, 3, 13, 15, 4, 0, 11, 2, 5, 8, 1, 6);
    PCS_B3_ROUND(s, m, 12, 13, 9, 11, 15, 10, 14, 8, 7, 2, 5, 3, 0, 1, 6, 4);
    PCS_B3_ROUND(s, m, 9, 14, 11, 5, 8, 12, 15, 1, 13, 3, 0, 10, 2, 6, 4, 7);
    PCS_B3_ROUND(s, m, 11, 15, 5, 0, 1, 9, 8, 6, 14, 10, 2, 12, 3, 4, 7, 13);

    out[0]  = s[0] ^ s[8];
    out[1]  = s[1] ^ s[9];
    out[2]  = s[2] ^ s[10];
    out[3]  = s[3] ^ s[11];
    out[4]  = s[4] ^ s[12];
    out[5]  = s[5] ^ s[13];
    out[6]  = s[6] ^ s[14];
    out[7]  = s[7] ^ s[15];
    out[8]  = s[8] ^ cv[0];
    out[9]  = s[9] ^ cv[1];
    out[10] = s[10] ^ cv[2];
    out[11] = s[11] ^ cv[3];
    out[12] = s[12] ^ cv[4];
    out[13] = s[13] ^ cv[5];
    out[14] = s[14] ^ cv[6];
    out[15] = s[15] ^ cv[7];
}

#undef PCS_B3_ROUND

__device__ __forceinline__ void dev_init_b3_cv(uint32_t cv[8]) {
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        cv[i] = kPcsBlake3Iv[i];
    }
}

__device__ __forceinline__ void dev_load_cv_u32(const uint32_t* ptr, uint32_t dst[8]) {
    const uint4* v = reinterpret_cast<const uint4*>(ptr);
    const uint4 a = v[0];
    const uint4 b = v[1];
    dst[0] = a.x; dst[1] = a.y; dst[2] = a.z; dst[3] = a.w;
    dst[4] = b.x; dst[5] = b.y; dst[6] = b.z; dst[7] = b.w;
}

__device__ __forceinline__ void dev_store_cv_u32(uint32_t* ptr, const uint32_t src[8]) {
    uint4* v = reinterpret_cast<uint4*>(ptr);
    v[0] = make_uint4(src[0], src[1], src[2], src[3]);
    v[1] = make_uint4(src[4], src[5], src[6], src[7]);
}

inline uint32_t host_popcount_u64(uint64_t x) noexcept {
    uint32_t cnt = 0U;
    while (x != 0ULL) {
        x &= (x - 1ULL);
        ++cnt;
    }
    return cnt;
}

inline uint32_t compute_blake3_state_slots(uint64_t total_leaf_bytes) noexcept {
    if (total_leaf_bytes <= 1024ULL) return 1U;
    const uint64_t total_chunks = (total_leaf_bytes + 1023ULL) >> 10U;
    uint32_t depth = 0U;
    uint64_t tmp = total_chunks - 1ULL;
    while (tmp > 0ULL) {
        ++depth;
        tmp >>= 1U;
    }
    return depth + 1U;  // slot 0: in-progress chunk CV, slots 1..depth: CV stack
}

inline uint64_t dynamic_gpu_chunk_bytes(uint64_t base_bytes,
                                        uint64_t large_bytes,
                                        uint64_t min_free_for_large) noexcept {
    const size_t free_vram = cuda_query_free_vram_bytes();
    return (free_vram >= min_free_for_large) ? large_bytes : base_bytes;
}

// Auxiliary tree leaf hashing ("AZKPAX2", BLAKE3-256).
// kMultiChunkLeaf == false handles num_rows <= 40 (<= 1008 B, 1 chunk, 0 B SMEM, 0 B spills — covers 100% of B0/B1 & 16x Code-Switch).
// kMultiChunkLeaf == true handles arbitrary num_rows up to 699k via conflict-free SMEM CV stack (0 B spills).
template <bool kMultiChunkLeaf>
__global__ void hash_aux_tree_leaves_ext_kernel(uint32_t tree_tag,
                                                uint32_t num_rows,
                                                uint64_t full_n_code,
                                                uint64_t col_off,
                                                uint64_t col_cnt,
                                                uint64_t cw_row_stride,
                                                const ExtField* __restrict__ cw,
                                                const uint8_t* __restrict__ salts_stripe,
                                                uint8_t* __restrict__ leaves_stripe_out) {
    constexpr int kStackCap = kMultiChunkLeaf ? static_cast<int>(kMaxB3StackDepth) : 1;
    constexpr int kSmemThr  = kMultiChunkLeaf ? 64 : 1;
    __shared__ uint32_t s_cv_stack[kStackCap][8][kSmemThr];

    const uint64_t local_col = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (local_col >= col_cnt) return;
    const uint64_t global_col = col_off + local_col;

    const uint64_t* salt_w = reinterpret_cast<const uint64_t*>(salts_stripe + local_col * 16ULL);
    const uint64_t w0 = 0x325841504B5A4100ULL;  // 0x00 || "AZKPAX2" LE64
    const uint64_t w1 = static_cast<uint64_t>(tree_tag) | (static_cast<uint64_t>(num_rows) << 32);
    const uint64_t w2 = full_n_code;
    const uint64_t w3 = global_col;
    const uint64_t w4 = salt_w[0];
    const uint64_t w5 = salt_w[1];

    const uint64_t total_words = 6ULL + 3ULL * static_cast<uint64_t>(num_rows);
    auto load_aux_word = [&](uint64_t wi) -> uint64_t {
        if (wi >= total_words) return 0ULL;
        if (wi == 0ULL) return w0;
        if (wi == 1ULL) return w1;
        if (wi == 2ULL) return w2;
        if (wi == 3ULL) return w3;
        if (wi == 4ULL) return w4;
        if (wi == 5ULL) return w5;
        const uint64_t rel = wi - 6ULL;
        const uint64_t r = rel / 3ULL;
        const uint32_t c = static_cast<uint32_t>(rel - r * 3ULL);
        const ExtField e = cw[r * cw_row_stride + local_col];
        return (c == 0U) ? e.c0.v : ((c == 1U) ? e.c1.v : e.c2.v);
    };

    uint32_t cv[8];
    dev_init_b3_cv(cv);
    uint64_t chunk_counter = 0ULL;
    uint32_t block_in_chunk = 0U;
    uint32_t cv_stack_len = 0U;

    for (uint64_t base = 0ULL; base < total_words; base += 8ULL) {
        uint32_t m[16];
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const uint64_t x = load_aux_word(base + static_cast<uint64_t>(k));
            m[2 * k]     = static_cast<uint32_t>(x);
            m[2 * k + 1] = static_cast<uint32_t>(x >> 32);
        }
        const bool is_final = (base + 8ULL >= total_words);
        const uint32_t blk_bytes = static_cast<uint32_t>((is_final ? (total_words - base) : 8ULL) * 8ULL);
        const bool is_chunk_end = is_final || (block_in_chunk == 15U);
        uint32_t bflags = (block_in_chunk == 0U) ? kB3FlagChunkStart : 0U;
        if (is_chunk_end) bflags |= kB3FlagChunkEnd;
        if (is_final && cv_stack_len == 0U) bflags |= kB3FlagRoot;

        dev_blake3_compress_in_place(cv, m, chunk_counter, blk_bytes, bflags);

        if (!is_final) {
            if (block_in_chunk == 15U) {
                if constexpr (kMultiChunkLeaf) {
                    ++chunk_counter;
                    uint64_t total_chunks = chunk_counter;
                    while ((total_chunks & 1ULL) == 0ULL) {
                        --cv_stack_len;
                        uint32_t pm[16];
                        #pragma unroll
                        for (int w = 0; w < 8; ++w) {
                            pm[w]     = s_cv_stack[cv_stack_len][w][threadIdx.x];
                            pm[w + 8] = cv[w];
                            cv[w]     = kPcsBlake3Iv[w];
                        }
                        dev_blake3_compress_in_place(cv, pm, 0ULL, 64U, kB3FlagParent);
                        total_chunks >>= 1ULL;
                    }
                    #pragma unroll
                    for (int w = 0; w < 8; ++w) {
                        s_cv_stack[cv_stack_len][w][threadIdx.x] = cv[w];
                        cv[w] = kPcsBlake3Iv[w];
                    }
                    ++cv_stack_len;
                    block_in_chunk = 0U;
                }
            } else {
                ++block_in_chunk;
            }
        }
    }

    if constexpr (kMultiChunkLeaf) {
        while (cv_stack_len > 0U) {
            --cv_stack_len;
            uint32_t pm[16];
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                pm[w]     = s_cv_stack[cv_stack_len][w][threadIdx.x];
                pm[w + 8] = cv[w];
                cv[w]     = kPcsBlake3Iv[w];
            }
            const uint32_t pflags = kB3FlagParent | ((cv_stack_len == 0U) ? kB3FlagRoot : 0U);
            dev_blake3_compress_in_place(cv, pm, 0ULL, 64U, pflags);
        }
    }

    dev_store_cv_u32(reinterpret_cast<uint32_t*>(leaves_stripe_out + local_col * 32ULL), cv);
}

// Streaming Master Tree Fp leaf hashing ("AZKPLF2", exact BLAKE3-256 binary chunk-CV tree, 0 B spills).
template <bool kMultiChunkLeaf>
__global__ void hash_master_leaves_chunk_fp_kernel(uint32_t tree_id,
                                                   uint32_t flags,
                                                   uint64_t m_rows,
                                                   uint64_t k_msg,
                                                   uint64_t full_n_code,
                                                   uint64_t col_off,
                                                   uint64_t col_cnt,
                                                   uint64_t cw_row_stride,
                                                   bool state_uses_local_col,
                                                   uint64_t state_stride_cols,
                                                   bool pmask_is_striped,
                                                   uint64_t zk_mask,
                                                   bool has_pmask,
                                                   uint64_t chunk_rows,
                                                   bool is_first,
                                                   bool is_last,
                                                   uint64_t prev_bytes,
                                                   const Fp* __restrict__ chunk_cw,
                                                   const ExtField* __restrict__ pmask_cw,
                                                   const uint8_t* __restrict__ salts_stripe,
                                                   uint32_t* __restrict__ state_cv,
                                                   uint8_t* __restrict__ leaves_stripe_out) {
    constexpr int kStackCap = kMultiChunkLeaf ? static_cast<int>(kMaxB3StackDepth) : 1;
    constexpr int kSmemThr  = kMultiChunkLeaf ? 64 : 1;
    __shared__ uint32_t s_cv_stack[kStackCap][8][kSmemThr];

    const uint64_t local_col = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (local_col >= col_cnt) return;
    const uint64_t global_col = col_off + local_col;
    const uint64_t state_col = state_uses_local_col ? local_col : global_col;

    uint32_t cv[8];
    uint64_t chunk_counter = 0ULL;
    uint32_t block_in_chunk = 0U;
    uint32_t cv_stack_len = 0U;
    uint64_t hdr_words = 0ULL;

    if (is_first) {
        dev_init_b3_cv(cv);
        hdr_words = has_pmask ? 11ULL : 8ULL;
    } else {
        chunk_counter = prev_bytes >> 10U;
        block_in_chunk = static_cast<uint32_t>((prev_bytes >> 6U) & 15ULL);
        cv_stack_len = static_cast<uint32_t>(__popcll(chunk_counter));
        if (block_in_chunk > 0U) {
            dev_load_cv_u32(state_cv + state_col * 8ULL, cv);
        } else {
            dev_init_b3_cv(cv);
        }
        if constexpr (kMultiChunkLeaf) {
            for (uint32_t s = 0U; s < cv_stack_len; ++s) {
                uint32_t tmp[8];
                dev_load_cv_u32(state_cv + (static_cast<uint64_t>(s + 1U) * state_stride_cols + state_col) * 8ULL, tmp);
                #pragma unroll
                for (int w = 0; w < 8; ++w) {
                    s_cv_stack[s][w][threadIdx.x] = tmp[w];
                }
            }
        }
    }

    const uint64_t total_words = hdr_words + chunk_rows;
    for (uint64_t base = 0ULL; base < total_words; base += 8ULL) {
        uint64_t w64[8];
        const bool is_end = (base + 8ULL >= total_words);
        const uint64_t blk_words = is_end ? (total_words - base) : 8ULL;

        if (is_first && base == 0ULL) {
            const uint64_t* salt_w = reinterpret_cast<const uint64_t*>(salts_stripe + local_col * 16ULL);
            w64[0] = 0x32464C504B5A4100ULL;  // 0x00 || "AZKPLF2" LE64
            w64[1] = static_cast<uint64_t>(tree_id) | (static_cast<uint64_t>(flags) << 32);
            w64[2] = m_rows;
            w64[3] = k_msg;
            w64[4] = full_n_code;
            w64[5] = global_col;
            w64[6] = salt_w[0];
            w64[7] = salt_w[1];
        } else if (is_first && has_pmask && base == 8ULL) {
            const ExtField pm = pmask_is_striped ? pmask_cw[local_col] : pmask_cw[global_col & zk_mask];
            w64[0] = pm.c0.v;
            w64[1] = pm.c1.v;
            w64[2] = pm.c2.v;
            #pragma unroll
            for (int k = 0; k < 5; ++k) {
                const uint64_t r = static_cast<uint64_t>(k);
                w64[3 + k] = (r < chunk_rows) ? chunk_cw[r * cw_row_stride + local_col].v : 0ULL;
            }
        } else {
            const uint64_t r_base = base - hdr_words;
            if (!is_end || blk_words == 8ULL) {
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    w64[k] = chunk_cw[(r_base + static_cast<uint64_t>(k)) * cw_row_stride + local_col].v;
                }
            } else {
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const uint64_t ku = static_cast<uint64_t>(k);
                    w64[k] = (ku < blk_words)
                                 ? chunk_cw[(r_base + ku) * cw_row_stride + local_col].v
                                 : 0ULL;
                }
            }
        }

        uint32_t m[16];
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            m[2 * k]     = static_cast<uint32_t>(w64[k]);
            m[2 * k + 1] = static_cast<uint32_t>(w64[k] >> 32);
        }

        const bool is_final_leaf_block = is_last && is_end;
        const bool is_chunk_end = is_final_leaf_block || (block_in_chunk == 15U);
        uint32_t bflags = (block_in_chunk == 0U) ? kB3FlagChunkStart : 0U;
        if (is_chunk_end) bflags |= kB3FlagChunkEnd;
        if (is_final_leaf_block && cv_stack_len == 0U) bflags |= kB3FlagRoot;

        dev_blake3_compress_in_place(cv, m, chunk_counter, static_cast<uint32_t>(blk_words * 8ULL), bflags);

        if (!is_final_leaf_block) {
            if (block_in_chunk == 15U) {
                if constexpr (kMultiChunkLeaf) {
                    ++chunk_counter;
                    uint64_t total_chunks = chunk_counter;
                    while ((total_chunks & 1ULL) == 0ULL) {
                        --cv_stack_len;
                        uint32_t pm[16];
                        #pragma unroll
                        for (int w = 0; w < 8; ++w) {
                            pm[w]     = s_cv_stack[cv_stack_len][w][threadIdx.x];
                            pm[w + 8] = cv[w];
                            cv[w]     = kPcsBlake3Iv[w];
                        }
                        dev_blake3_compress_in_place(cv, pm, 0ULL, 64U, kB3FlagParent);
                        total_chunks >>= 1ULL;
                    }
                    #pragma unroll
                    for (int w = 0; w < 8; ++w) {
                        s_cv_stack[cv_stack_len][w][threadIdx.x] = cv[w];
                        cv[w] = kPcsBlake3Iv[w];
                    }
                    ++cv_stack_len;
                    block_in_chunk = 0U;
                }
            } else {
                ++block_in_chunk;
            }
        }
    }

    if (is_last) {
        if constexpr (kMultiChunkLeaf) {
            while (cv_stack_len > 0U) {
                --cv_stack_len;
                uint32_t pm[16];
                #pragma unroll
                for (int w = 0; w < 8; ++w) {
                    pm[w]     = s_cv_stack[cv_stack_len][w][threadIdx.x];
                    pm[w + 8] = cv[w];
                    cv[w]     = kPcsBlake3Iv[w];
                }
                const uint32_t pflags = kB3FlagParent | ((cv_stack_len == 0U) ? kB3FlagRoot : 0U);
                dev_blake3_compress_in_place(cv, pm, 0ULL, 64U, pflags);
            }
        }
        dev_store_cv_u32(reinterpret_cast<uint32_t*>(leaves_stripe_out + local_col * 32ULL), cv);
    } else {
        if (block_in_chunk > 0U) {
            dev_store_cv_u32(state_cv + state_col * 8ULL, cv);
        }
        if constexpr (kMultiChunkLeaf) {
            for (uint32_t s = 0U; s < cv_stack_len; ++s) {
                uint32_t tmp[8];
                #pragma unroll
                for (int w = 0; w < 8; ++w) {
                    tmp[w] = s_cv_stack[s][w][threadIdx.x];
                }
                dev_store_cv_u32(state_cv + (static_cast<uint64_t>(s + 1U) * state_stride_cols + state_col) * 8ULL, tmp);
            }
        }
    }
}

// Streaming Master Tree ExtField leaf hashing ("AZKPLF2", exact BLAKE3-256 binary chunk-CV tree, 0 B spills).
template <bool kMultiChunkLeaf>
__global__ void hash_master_leaves_chunk_ext_kernel(uint32_t tree_id,
                                                    uint32_t flags,
                                                    uint64_t m_rows,
                                                    uint64_t k_msg,
                                                    uint64_t full_n_code,
                                                    uint64_t col_off,
                                                    uint64_t col_cnt,
                                                    uint64_t cw_row_stride,
                                                    bool state_uses_local_col,
                                                    uint64_t state_stride_cols,
                                                    bool pmask_is_striped,
                                                    uint64_t zk_mask,
                                                    bool has_pmask,
                                                    uint64_t chunk_rows,
                                                    bool is_first,
                                                    bool is_last,
                                                    uint64_t prev_bytes,
                                                    const ExtField* __restrict__ chunk_cw,
                                                    const ExtField* __restrict__ pmask_cw,
                                                    const uint8_t* __restrict__ salts_stripe,
                                                    uint32_t* __restrict__ state_cv,
                                                    uint8_t* __restrict__ leaves_stripe_out) {
    constexpr int kStackCap = kMultiChunkLeaf ? static_cast<int>(kMaxB3StackDepth) : 1;
    constexpr int kSmemThr  = kMultiChunkLeaf ? 64 : 1;
    __shared__ uint32_t s_cv_stack[kStackCap][8][kSmemThr];

    const uint64_t local_col = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (local_col >= col_cnt) return;
    const uint64_t global_col = col_off + local_col;
    const uint64_t state_col = state_uses_local_col ? local_col : global_col;

    uint32_t cv[8];
    uint64_t chunk_counter = 0ULL;
    uint32_t block_in_chunk = 0U;
    uint32_t cv_stack_len = 0U;
    uint64_t hdr_words = 0ULL;
    uint64_t salt_lo = 0ULL, salt_hi = 0ULL;
    uint64_t pm_c0 = 0ULL, pm_c1 = 0ULL, pm_c2 = 0ULL;

    if (is_first) {
        dev_init_b3_cv(cv);
        hdr_words = has_pmask ? 11ULL : 8ULL;
        const uint64_t* salt_w = reinterpret_cast<const uint64_t*>(salts_stripe + local_col * 16ULL);
        salt_lo = salt_w[0];
        salt_hi = salt_w[1];
        if (has_pmask) {
            const ExtField pm = pmask_is_striped ? pmask_cw[local_col] : pmask_cw[global_col & zk_mask];
            pm_c0 = pm.c0.v;
            pm_c1 = pm.c1.v;
            pm_c2 = pm.c2.v;
        }
    } else {
        chunk_counter = prev_bytes >> 10U;
        block_in_chunk = static_cast<uint32_t>((prev_bytes >> 6U) & 15ULL);
        cv_stack_len = static_cast<uint32_t>(__popcll(chunk_counter));
        if (block_in_chunk > 0U) {
            dev_load_cv_u32(state_cv + state_col * 8ULL, cv);
        } else {
            dev_init_b3_cv(cv);
        }
        if constexpr (kMultiChunkLeaf) {
            for (uint32_t s = 0U; s < cv_stack_len; ++s) {
                uint32_t tmp[8];
                dev_load_cv_u32(state_cv + (static_cast<uint64_t>(s + 1U) * state_stride_cols + state_col) * 8ULL, tmp);
                #pragma unroll
                for (int w = 0; w < 8; ++w) {
                    s_cv_stack[s][w][threadIdx.x] = tmp[w];
                }
            }
        }
    }

    const uint64_t total_words = hdr_words + 3ULL * chunk_rows;
    auto load_ext_word = [&](uint64_t wi) -> uint64_t {
        if (wi >= total_words) return 0ULL;
        if (is_first && wi < hdr_words) {
            if (wi == 0ULL) return 0x32464C504B5A4100ULL;  // 0x00 || "AZKPLF2" LE64
            if (wi == 1ULL) return static_cast<uint64_t>(tree_id) | (static_cast<uint64_t>(flags) << 32);
            if (wi == 2ULL) return m_rows;
            if (wi == 3ULL) return k_msg;
            if (wi == 4ULL) return full_n_code;
            if (wi == 5ULL) return global_col;
            if (wi == 6ULL) return salt_lo;
            if (wi == 7ULL) return salt_hi;
            if (wi == 8ULL) return pm_c0;
            if (wi == 9ULL) return pm_c1;
            return pm_c2;
        }
        const uint64_t rel = wi - hdr_words;
        const uint64_t r = rel / 3ULL;
        const uint32_t c = static_cast<uint32_t>(rel - r * 3ULL);
        const ExtField e = chunk_cw[r * cw_row_stride + local_col];
        return (c == 0U) ? e.c0.v : ((c == 1U) ? e.c1.v : e.c2.v);
    };

    for (uint64_t base = 0ULL; base < total_words; base += 8ULL) {
        uint32_t m[16];
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const uint64_t x = load_ext_word(base + static_cast<uint64_t>(k));
            m[2 * k]     = static_cast<uint32_t>(x);
            m[2 * k + 1] = static_cast<uint32_t>(x >> 32);
        }

        const bool is_end = (base + 8ULL >= total_words);
        const uint64_t blk_words = is_end ? (total_words - base) : 8ULL;
        const bool is_final_leaf_block = is_last && is_end;
        const bool is_chunk_end = is_final_leaf_block || (block_in_chunk == 15U);
        uint32_t bflags = (block_in_chunk == 0U) ? kB3FlagChunkStart : 0U;
        if (is_chunk_end) bflags |= kB3FlagChunkEnd;
        if (is_final_leaf_block && cv_stack_len == 0U) bflags |= kB3FlagRoot;

        dev_blake3_compress_in_place(cv, m, chunk_counter, static_cast<uint32_t>(blk_words * 8ULL), bflags);

        if (!is_final_leaf_block) {
            if (block_in_chunk == 15U) {
                if constexpr (kMultiChunkLeaf) {
                    ++chunk_counter;
                    uint64_t total_chunks = chunk_counter;
                    while ((total_chunks & 1ULL) == 0ULL) {
                        --cv_stack_len;
                        uint32_t pm[16];
                        #pragma unroll
                        for (int w = 0; w < 8; ++w) {
                            pm[w]     = s_cv_stack[cv_stack_len][w][threadIdx.x];
                            pm[w + 8] = cv[w];
                            cv[w]     = kPcsBlake3Iv[w];
                        }
                        dev_blake3_compress_in_place(cv, pm, 0ULL, 64U, kB3FlagParent);
                        total_chunks >>= 1ULL;
                    }
                    #pragma unroll
                    for (int w = 0; w < 8; ++w) {
                        s_cv_stack[cv_stack_len][w][threadIdx.x] = cv[w];
                        cv[w] = kPcsBlake3Iv[w];
                    }
                    ++cv_stack_len;
                    block_in_chunk = 0U;
                }
            } else {
                ++block_in_chunk;
            }
        }
    }

    if (is_last) {
        if constexpr (kMultiChunkLeaf) {
            while (cv_stack_len > 0U) {
                --cv_stack_len;
                uint32_t pm[16];
                #pragma unroll
                for (int w = 0; w < 8; ++w) {
                    pm[w]     = s_cv_stack[cv_stack_len][w][threadIdx.x];
                    pm[w + 8] = cv[w];
                    cv[w]     = kPcsBlake3Iv[w];
                }
                const uint32_t pflags = kB3FlagParent | ((cv_stack_len == 0U) ? kB3FlagRoot : 0U);
                dev_blake3_compress_in_place(cv, pm, 0ULL, 64U, pflags);
            }
        }
        dev_store_cv_u32(reinterpret_cast<uint32_t*>(leaves_stripe_out + local_col * 32ULL), cv);
    } else {
        if (block_in_chunk > 0U) {
            dev_store_cv_u32(state_cv + state_col * 8ULL, cv);
        }
        if constexpr (kMultiChunkLeaf) {
            for (uint32_t s = 0U; s < cv_stack_len; ++s) {
                uint32_t tmp[8];
                #pragma unroll
                for (int w = 0; w < 8; ++w) {
                    tmp[w] = s_cv_stack[s][w][threadIdx.x];
                }
                dev_store_cv_u32(state_cv + (static_cast<uint64_t>(s + 1U) * state_stride_cols + state_col) * 8ULL, tmp);
            }
        }
    }
}

__global__ void combine_rows_accum_fp_kernel(const Fp* __restrict__ coeffs,
                                             size_t chunk_rows,
                                             size_t k_msg,
                                             const ExtField* __restrict__ w_chunk,
                                             ExtField* __restrict__ accum_out) {
    const size_t c = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (c >= k_msg) return;
    detail::WideAcc a0{}, a1{}, a2{};
    for (size_t r = 0; r < chunk_rows; ++r) {
        const uint64_t v = coeffs[r * k_msg + c].v;
        const ExtField w = w_chunk[r];
        a0.add_mul(w.c0.v, v);
        a1.add_mul(w.c1.v, v);
        a2.add_mul(w.c2.v, v);
    }
    ExtField acc = accum_out[c];
    acc.c0 += Fp::from_raw_unchecked(a0.reduce_raw());
    acc.c1 += Fp::from_raw_unchecked(a1.reduce_raw());
    acc.c2 += Fp::from_raw_unchecked(a2.reduce_raw());
    accum_out[c] = acc;
}

__global__ void combine_rows_accum_ext_kernel(const ExtField* __restrict__ coeffs,
                                              size_t chunk_rows,
                                              size_t k_msg,
                                              const ExtField* __restrict__ w_chunk,
                                              ExtField* __restrict__ accum_out) {
    const size_t c = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (c >= k_msg) return;
    ExtField acc = accum_out[c];
    for (size_t r = 0; r < chunk_rows; ++r) {
        acc += w_chunk[r] * coeffs[r * k_msg + c];
    }
    accum_out[c] = acc;
}

// ============================================================================
// Keyed BLAKE3-256 / BLAKE3-XOF-512 PRF Helpers & Kernels (0 B register spills!)
// ============================================================================

struct KeyedBlake3Init {
    uint32_t k[8];
};

inline KeyedBlake3Init make_keyed_blake3_init(const Seed256& seed) noexcept {
    KeyedBlake3Init out{};
    for (int i = 0; i < 8; ++i) {
        const uint8_t* p = seed.data() + 4 * i;
        out.k[i] = static_cast<uint32_t>(p[0]) |
                   (static_cast<uint32_t>(p[1]) << 8) |
                   (static_cast<uint32_t>(p[2]) << 16) |
                   (static_cast<uint32_t>(p[3]) << 24);
    }
    return out;
}

__device__ __forceinline__ Fp dev_reduce_512_u32_mod_p(const uint32_t w[16]) {
    constexpr Fp eps = Fp::from_raw_unchecked(GOLDILOCKS_EPS);
    auto w64 = [&](int k) -> uint64_t {
        return static_cast<uint64_t>(w[2 * k]) | (static_cast<uint64_t>(w[2 * k + 1]) << 32);
    };
    Fp acc = Fp(w64(7));
    acc = acc * eps + Fp(w64(6));
    acc = acc * eps + Fp(w64(5));
    acc = acc * eps + Fp(w64(4));
    acc = acc * eps + Fp(w64(3));
    acc = acc * eps + Fp(w64(2));
    acc = acc * eps + Fp(w64(1));
    acc = acc * eps + Fp(w64(0));
    return acc;
}

__device__ __forceinline__ Fp dev_derive_fp_blinder(const KeyedBlake3Init& ks,
                                                    uint32_t tree_id,
                                                    uint64_t row_idx,
                                                    uint64_t blinder_idx) {
    const uint32_t m[16] = {
        0x504B5A41U,  // "AZKP"
        0x4652505FU,  // "_PRF"
        0x3250465FU,  // "_FP2"
        tree_id,
        static_cast<uint32_t>(row_idx),
        static_cast<uint32_t>(row_idx >> 32),
        static_cast<uint32_t>(blinder_idx),
        static_cast<uint32_t>(blinder_idx >> 32),
        0U, 0U, 0U, 0U, 0U, 0U, 0U, 0U,
    };
    uint32_t out[16];
    dev_blake3_compress_xof(ks.k, m, 0ULL, 32U, kB3FlagKeyedRoot, out);
    return dev_reduce_512_u32_mod_p(out);
}

__device__ __forceinline__ ExtField dev_derive_ext_row_blinder(const KeyedBlake3Init& ks,
                                                               uint32_t tree_id,
                                                               uint64_t row_idx,
                                                               uint64_t blinder_idx) {
    const uint32_t m[16] = {
        0x504B5A41U,  // "AZKP"
        0x4652505FU,  // "_PRF"
        0x3252455FU,  // "_ER2"
        tree_id,
        static_cast<uint32_t>(row_idx),
        static_cast<uint32_t>(row_idx >> 32),
        static_cast<uint32_t>(blinder_idx),
        static_cast<uint32_t>(blinder_idx >> 32),
        0U, 0U, 0U, 0U, 0U, 0U, 0U, 0U,
    };
    uint32_t out[16];
    dev_blake3_compress_xof(ks.k, m, 0ULL, 32U, kB3FlagKeyedRoot, out);
    const Fp c0 = dev_reduce_512_u32_mod_p(out);
    dev_blake3_compress_xof(ks.k, m, 1ULL, 32U, kB3FlagKeyedRoot, out);
    const Fp c1 = dev_reduce_512_u32_mod_p(out);
    dev_blake3_compress_xof(ks.k, m, 2ULL, 32U, kB3FlagKeyedRoot, out);
    const Fp c2 = dev_reduce_512_u32_mod_p(out);
    return ExtField(c0, c1, c2);
}

__device__ __forceinline__ ExtField dev_derive_ext_stream_blinder(const KeyedBlake3Init& ks,
                                                                  uint32_t stream_id,
                                                                  uint64_t idx) {
    const uint32_t m[16] = {
        0x504B5A41U,  // "AZKP"
        0x4652505FU,  // "_PRF"
        0x3258455FU,  // "_EX2"
        stream_id,
        static_cast<uint32_t>(idx),
        static_cast<uint32_t>(idx >> 32),
        0U, 0U, 0U, 0U, 0U, 0U, 0U, 0U, 0U, 0U,
    };
    uint32_t out[16];
    dev_blake3_compress_xof(ks.k, m, 0ULL, 24U, kB3FlagKeyedRoot, out);
    const Fp c0 = dev_reduce_512_u32_mod_p(out);
    dev_blake3_compress_xof(ks.k, m, 1ULL, 24U, kB3FlagKeyedRoot, out);
    const Fp c1 = dev_reduce_512_u32_mod_p(out);
    dev_blake3_compress_xof(ks.k, m, 2ULL, 24U, kB3FlagKeyedRoot, out);
    const Fp c2 = dev_reduce_512_u32_mod_p(out);
    return ExtField(c0, c1, c2);
}

__global__ void fill_column_salts_kernel(KeyedBlake3Init ks,
                                         uint32_t tree_id,
                                         uint64_t col_start,
                                         uint64_t count,
                                         uint8_t* __restrict__ salts_out) {
    const uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t i = tid; i < count; i += stride) {
        const uint64_t col_idx = col_start + i;
        uint32_t cv[8];
        #pragma unroll
        for (int w = 0; w < 8; ++w) cv[w] = ks.k[w];
        const uint32_t m[16] = {
            0x504B5A41U,  // "AZKP"
            0x4652505FU,  // "_PRF"
            0x324C535FU,  // "_SL2"
            tree_id,
            static_cast<uint32_t>(col_idx),
            static_cast<uint32_t>(col_idx >> 32),
            0U, 0U, 0U, 0U, 0U, 0U, 0U, 0U, 0U, 0U,
        };
        dev_blake3_compress_in_place(cv, m, 0ULL, 24U, kB3FlagKeyedRoot);
        uint4* dst = reinterpret_cast<uint4*>(salts_out + i * 16ULL);
        *dst = make_uint4(cv[0], cv[1], cv[2], cv[3]);
    }
}

__global__ void fill_fp_blinders_kernel(KeyedBlake3Init ks,
                                        uint32_t tree_id,
                                        uint64_t row_start,
                                        uint64_t num_rows,
                                        uint64_t b_tail,
                                        Fp* __restrict__ out_dense) {
    const uint64_t total = num_rows * b_tail;
    const uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t idx = tid; idx < total; idx += stride) {
        const uint64_t r = idx / b_tail;
        const uint64_t j = idx - r * b_tail;
        out_dense[idx] = dev_derive_fp_blinder(ks, tree_id, row_start + r, j);
    }
}

__global__ void fill_ext_blinders_kernel(KeyedBlake3Init ks,
                                         uint32_t tree_id,
                                         uint64_t row_start,
                                         uint64_t num_rows,
                                         uint64_t b_tail,
                                         ExtField* __restrict__ out_dense) {
    const uint64_t total = num_rows * b_tail;
    const uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t idx = tid; idx < total; idx += stride) {
        const uint64_t r = idx / b_tail;
        const uint64_t j = idx - r * b_tail;
        out_dense[idx] = dev_derive_ext_row_blinder(ks, tree_id, row_start + r, j);
    }
}

__global__ void fill_ext_stream_blinders_kernel(KeyedBlake3Init ks,
                                                uint32_t stream_id,
                                                uint64_t idx_start,
                                                uint64_t count,
                                                ExtField* __restrict__ out) {
    const uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t i = tid; i < count; i += stride) {
        out[i] = dev_derive_ext_stream_blinder(ks, stream_id, idx_start + i);
    }
}

// ============================================================================
// Fused GPU Blinder Row Combiner Kernels (0 H2D for blinding tail!)
// ============================================================================

__global__ void combine_rows_blinders_fp_kernel(KeyedBlake3Init ks,
                                                uint32_t tree_id,
                                                uint64_t m_rows,
                                                uint64_t b_tail,
                                                const ExtField* __restrict__ w_row,
                                                ExtField* __restrict__ out_tail) {
    const uint64_t j = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (j >= b_tail) return;
    ExtField acc = ExtField::zero();
    for (uint64_t r = 0; r < m_rows; ++r) {
        const ExtField wr = w_row[r];
        if (!wr.is_zero()) {
            const Fp b = dev_derive_fp_blinder(ks, tree_id, r, j);
            acc += wr * b;
        }
    }
    out_tail[j] = acc;
}

__global__ void combine_rows_blinders_ext_kernel(KeyedBlake3Init ks,
                                                 uint32_t tree_id,
                                                 uint64_t m_rows,
                                                 uint64_t b_tail,
                                                 const ExtField* __restrict__ w_row,
                                                 ExtField* __restrict__ out_tail) {
    const uint64_t j = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (j >= b_tail) return;
    ExtField acc = ExtField::zero();
    for (uint64_t r = 0; r < m_rows; ++r) {
        const ExtField wr = w_row[r];
        if (!wr.is_zero()) {
            const ExtField b = dev_derive_ext_row_blinder(ks, tree_id, r, j);
            acc += wr * b;
        }
    }
    out_tail[j] = acc;
}

// ============================================================================
// GPU Tiled Shared-Memory 4-Way-ILP Horner Column Opening Kernels
// ============================================================================

constexpr uint32_t kHornerTileElemsFp = 4096U;
constexpr uint32_t kHornerSubChunkFp = 256U;
constexpr uint32_t kHornerTileElemsExt = 2048U;
constexpr uint32_t kHornerSubChunkExt = 128U;

__global__ void horner_tiles_fp_kernel(const Fp* __restrict__ coeffs,
                                       uint64_t len,
                                       uint64_t base_exp,
                                       const Fp* __restrict__ xs,
                                       uint32_t q,
                                       uint32_t num_tiles,
                                       Fp* __restrict__ partials_out) {
    __shared__ Fp s_c[kHornerSubChunkFp];

    const uint32_t tile = blockIdx.x;
    const uint32_t r = blockIdx.y;
    const uint32_t k = blockIdx.z * blockDim.x + threadIdx.x;
    const uint64_t tile_start = static_cast<uint64_t>(tile) * kHornerTileElemsFp;
    const uint64_t tile_end = (tile_start + kHornerTileElemsFp < len) ? (tile_start + kHornerTileElemsFp) : len;
    const uint64_t tile_len = tile_end - tile_start;
    const uint32_t num_sub = static_cast<uint32_t>((tile_len + kHornerSubChunkFp - 1ULL) / kHornerSubChunkFp);

    const Fp x = (k < q) ? xs[k] : Fp::one();
    const Fp x2 = x * x;
    const Fp x4 = x2 * x2;
    Fp a0 = Fp::zero(), a1 = Fp::zero(), a2 = Fp::zero(), a3 = Fp::zero();

    const Fp* row_ptr = coeffs + static_cast<uint64_t>(r) * len;
    for (int sc = static_cast<int>(num_sub) - 1; sc >= 0; --sc) {
        const uint64_t sc_global = tile_start + static_cast<uint64_t>(sc) * kHornerSubChunkFp;
        for (uint32_t j = threadIdx.x; j < kHornerSubChunkFp; j += blockDim.x) {
            const uint64_t idx = sc_global + j;
            s_c[j] = (idx < tile_end) ? row_ptr[idx] : Fp::zero();
        }
        __syncthreads();
        if (k < q) {
            #pragma unroll 4
            for (int j = static_cast<int>(kHornerSubChunkFp) - 4; j >= 0; j -= 4) {
                a0 = a0 * x4 + s_c[j + 0];
                a1 = a1 * x4 + s_c[j + 1];
                a2 = a2 * x4 + s_c[j + 2];
                a3 = a3 * x4 + s_c[j + 3];
            }
        }
        __syncthreads();
    }

    if (k < q) {
        Fp val = ((a3 * x + a2) * x + a1) * x + a0;
        const uint64_t exp_pow = base_exp + tile_start;
        if (exp_pow > 0ULL) {
            val *= x.pow(exp_pow);
        }
        partials_out[(static_cast<uint64_t>(r) * num_tiles + tile) * q + k] = val;
    }
}

__global__ void sum_horner_partials_fp_kernel(const Fp* __restrict__ partials,
                                              uint32_t num_tiles,
                                              uint32_t q,
                                              uint32_t chunk_rows,
                                              bool accumulate,
                                              Fp* __restrict__ out_chunk) {
    // 1 block per (k, r) pair? Better: 1 warp per (k, r) or 1 thread per (k, r) when num_tiles <= 2048!
    // Wait: chunk_rows * q <= 16 * 214 = 3424 pairs; with 64 threads per block reducing num_tiles, 3424 blocks saturate 132 SMs!
    const uint32_t pair_idx = blockIdx.x;
    const uint32_t r = pair_idx / q;
    const uint32_t k = pair_idx - r * q;
    if (r >= chunk_rows) return;

    Fp acc = Fp::zero();
    for (uint32_t t = threadIdx.x; t < num_tiles; t += blockDim.x) {
        acc += partials[(static_cast<uint64_t>(r) * num_tiles + t) * q + k];
    }
    for (int off = 16; off > 0; off >>= 1) {
        acc += Fp::from_raw_unchecked(__shfl_down_sync(0xFFFFFFFFU, acc.v, off));
    }
    __shared__ uint64_t s_warp[8];
    const uint32_t lane = threadIdx.x & 31U;
    const uint32_t warp = threadIdx.x >> 5U;
    if (lane == 0U) s_warp[warp] = acc.v;
    __syncthreads();
    if (warp == 0U) {
        const uint32_t nwarps = blockDim.x >> 5U;
        Fp v = (lane < nwarps) ? Fp::from_raw_unchecked(s_warp[lane]) : Fp::zero();
        for (int off = 4; off > 0; off >>= 1) {
            v += Fp::from_raw_unchecked(__shfl_down_sync(0xFFFFFFFFU, v.v, off));
        }
        if (lane == 0U) {
            const uint64_t out_idx = static_cast<uint64_t>(k) * chunk_rows + r;
            out_chunk[out_idx] = accumulate ? (out_chunk[out_idx] + v) : v;
        }
    }
}

__global__ void horner_tiles_ext_kernel(const ExtField* __restrict__ coeffs,
                                        uint64_t len,
                                        uint64_t base_exp,
                                        const Fp* __restrict__ xs,
                                        uint32_t q,
                                        uint32_t num_tiles,
                                        ExtField* __restrict__ partials_out) {
    __shared__ ExtField s_c[kHornerSubChunkExt];

    const uint32_t tile = blockIdx.x;
    const uint32_t r = blockIdx.y;
    const uint32_t k = blockIdx.z * blockDim.x + threadIdx.x;
    const uint64_t tile_start = static_cast<uint64_t>(tile) * kHornerTileElemsExt;
    const uint64_t tile_end = (tile_start + kHornerTileElemsExt < len) ? (tile_start + kHornerTileElemsExt) : len;
    const uint64_t tile_len = tile_end - tile_start;
    const uint32_t num_sub = static_cast<uint32_t>((tile_len + kHornerSubChunkExt - 1ULL) / kHornerSubChunkExt);

    const Fp x = (k < q) ? xs[k] : Fp::one();
    const Fp x2 = x * x;
    ExtField a0 = ExtField::zero(), a1 = ExtField::zero();

    const ExtField* row_ptr = coeffs + static_cast<uint64_t>(r) * len;
    for (int sc = static_cast<int>(num_sub) - 1; sc >= 0; --sc) {
        const uint64_t sc_global = tile_start + static_cast<uint64_t>(sc) * kHornerSubChunkExt;
        for (uint32_t j = threadIdx.x; j < kHornerSubChunkExt; j += blockDim.x) {
            const uint64_t idx = sc_global + j;
            s_c[j] = (idx < tile_end) ? row_ptr[idx] : ExtField::zero();
        }
        __syncthreads();
        if (k < q) {
            #pragma unroll 2
            for (int j = static_cast<int>(kHornerSubChunkExt) - 2; j >= 0; j -= 2) {
                a0 = a0 * x2 + s_c[j + 0];
                a1 = a1 * x2 + s_c[j + 1];
            }
        }
        __syncthreads();
    }

    if (k < q) {
        ExtField val = a1 * x + a0;
        const uint64_t exp_pow = base_exp + tile_start;
        if (exp_pow > 0ULL) {
            val *= x.pow(exp_pow);
        }
        partials_out[(static_cast<uint64_t>(r) * num_tiles + tile) * q + k] = val;
    }
}

__device__ __forceinline__ ExtField dev_warp_reduce_ext(ExtField v) {
    for (int off = 16; off > 0; off >>= 1) {
        v.c0 += Fp::from_raw_unchecked(__shfl_down_sync(0xFFFFFFFFU, v.c0.v, off));
        v.c1 += Fp::from_raw_unchecked(__shfl_down_sync(0xFFFFFFFFU, v.c1.v, off));
        v.c2 += Fp::from_raw_unchecked(__shfl_down_sync(0xFFFFFFFFU, v.c2.v, off));
    }
    return v;
}

__global__ void sum_horner_partials_ext_kernel(const ExtField* __restrict__ partials,
                                               uint32_t num_tiles,
                                               uint32_t q,
                                               uint32_t chunk_rows,
                                               bool accumulate,
                                               ExtField* __restrict__ out_chunk) {
    const uint32_t pair_idx = blockIdx.x;
    const uint32_t r = pair_idx / q;
    const uint32_t k = pair_idx - r * q;
    if (r >= chunk_rows) return;

    ExtField acc = ExtField::zero();
    for (uint32_t t = threadIdx.x; t < num_tiles; t += blockDim.x) {
        acc += partials[(static_cast<uint64_t>(r) * num_tiles + t) * q + k];
    }
    acc = dev_warp_reduce_ext(acc);
    __shared__ uint64_t s_warp[8 * 3];
    const uint32_t lane = threadIdx.x & 31U;
    const uint32_t warp = threadIdx.x >> 5U;
    if (lane == 0U) {
        s_warp[3U * warp + 0U] = acc.c0.v;
        s_warp[3U * warp + 1U] = acc.c1.v;
        s_warp[3U * warp + 2U] = acc.c2.v;
    }
    __syncthreads();
    if (warp == 0U) {
        const uint32_t nwarps = blockDim.x >> 5U;
        ExtField v = (lane < nwarps)
                         ? ExtField(Fp::from_raw_unchecked(s_warp[3U * lane + 0U]),
                                    Fp::from_raw_unchecked(s_warp[3U * lane + 1U]),
                                    Fp::from_raw_unchecked(s_warp[3U * lane + 2U]))
                         : ExtField::zero();
        for (int off = 4; off > 0; off >>= 1) {
            v.c0 += Fp::from_raw_unchecked(__shfl_down_sync(0xFFFFFFFFU, v.c0.v, off));
            v.c1 += Fp::from_raw_unchecked(__shfl_down_sync(0xFFFFFFFFU, v.c1.v, off));
            v.c2 += Fp::from_raw_unchecked(__shfl_down_sync(0xFFFFFFFFU, v.c2.v, off));
        }
        if (lane == 0U) {
            const uint64_t out_idx = static_cast<uint64_t>(k) * chunk_rows + r;
            out_chunk[out_idx] = accumulate ? (out_chunk[out_idx] + v) : v;
        }
    }
}

// ============================================================================
// Streaming GPU Matrix Row-Dot-Product Kernels (RowMerge & bilinear_terms)
// ============================================================================

__global__ void matrix_row_dots_fp_kernel(const Fp* __restrict__ data,
                                          size_t row_stride,
                                          size_t col_offset,
                                          size_t span_len,
                                          const ExtField* __restrict__ q_col,
                                          uint32_t tiles_per_row,
                                          ExtField* __restrict__ block_partials) {
    const uint32_t tile = blockIdx.x;
    const uint32_t r = blockIdx.y;
    const Fp* row_ptr = data + static_cast<size_t>(r) * row_stride + col_offset;
    const size_t stride = static_cast<size_t>(tiles_per_row) * blockDim.x;

    detail::WideAcc a0{}, a1{}, a2{};
    for (size_t c = static_cast<size_t>(tile) * blockDim.x + threadIdx.x; c < span_len; c += stride) {
        const uint64_t v = row_ptr[c].v;
        const ExtField q = q_col[c];
        a0.add_mul(q.c0.v, v);
        a1.add_mul(q.c1.v, v);
        a2.add_mul(q.c2.v, v);
    }

    ExtField local(Fp::from_raw_unchecked(a0.reduce_raw()),
                   Fp::from_raw_unchecked(a1.reduce_raw()),
                   Fp::from_raw_unchecked(a2.reduce_raw()));
    local = dev_warp_reduce_ext(local);

    __shared__ uint64_t s_warp[8 * 3];
    const uint32_t lane = threadIdx.x & 31U;
    const uint32_t warp = threadIdx.x >> 5U;
    if (lane == 0U) {
        s_warp[3U * warp + 0U] = local.c0.v;
        s_warp[3U * warp + 1U] = local.c1.v;
        s_warp[3U * warp + 2U] = local.c2.v;
    }
    __syncthreads();
    if (warp == 0U) {
        const uint32_t nwarps = blockDim.x >> 5U;
        ExtField v = (lane < nwarps)
                         ? ExtField(Fp::from_raw_unchecked(s_warp[3U * lane + 0U]),
                                    Fp::from_raw_unchecked(s_warp[3U * lane + 1U]),
                                    Fp::from_raw_unchecked(s_warp[3U * lane + 2U]))
                         : ExtField::zero();
        for (int off = 4; off > 0; off >>= 1) {
            v.c0 += Fp::from_raw_unchecked(__shfl_down_sync(0xFFFFFFFFU, v.c0.v, off));
            v.c1 += Fp::from_raw_unchecked(__shfl_down_sync(0xFFFFFFFFU, v.c1.v, off));
            v.c2 += Fp::from_raw_unchecked(__shfl_down_sync(0xFFFFFFFFU, v.c2.v, off));
        }
        if (lane == 0U) {
            block_partials[static_cast<size_t>(r) * tiles_per_row + tile] = v;
        }
    }
}

__global__ void matrix_row_dots_ext_kernel(const ExtField* __restrict__ data,
                                           size_t row_stride,
                                           size_t col_offset,
                                           size_t span_len,
                                           const ExtField* __restrict__ q_col,
                                           uint32_t tiles_per_row,
                                           ExtField* __restrict__ block_partials) {
    const uint32_t tile = blockIdx.x;
    const uint32_t r = blockIdx.y;
    const ExtField* row_ptr = data + static_cast<size_t>(r) * row_stride + col_offset;
    const size_t stride = static_cast<size_t>(tiles_per_row) * blockDim.x;

    ExtField local = ExtField::zero();
    for (size_t c = static_cast<size_t>(tile) * blockDim.x + threadIdx.x; c < span_len; c += stride) {
        local += q_col[c] * row_ptr[c];
    }
    local = dev_warp_reduce_ext(local);

    __shared__ uint64_t s_warp[8 * 3];
    const uint32_t lane = threadIdx.x & 31U;
    const uint32_t warp = threadIdx.x >> 5U;
    if (lane == 0U) {
        s_warp[3U * warp + 0U] = local.c0.v;
        s_warp[3U * warp + 1U] = local.c1.v;
        s_warp[3U * warp + 2U] = local.c2.v;
    }
    __syncthreads();
    if (warp == 0U) {
        const uint32_t nwarps = blockDim.x >> 5U;
        ExtField v = (lane < nwarps)
                         ? ExtField(Fp::from_raw_unchecked(s_warp[3U * lane + 0U]),
                                    Fp::from_raw_unchecked(s_warp[3U * lane + 1U]),
                                    Fp::from_raw_unchecked(s_warp[3U * lane + 2U]))
                         : ExtField::zero();
        for (int off = 4; off > 0; off >>= 1) {
            v.c0 += Fp::from_raw_unchecked(__shfl_down_sync(0xFFFFFFFFU, v.c0.v, off));
            v.c1 += Fp::from_raw_unchecked(__shfl_down_sync(0xFFFFFFFFU, v.c1.v, off));
            v.c2 += Fp::from_raw_unchecked(__shfl_down_sync(0xFFFFFFFFU, v.c2.v, off));
        }
        if (lane == 0U) {
            block_partials[static_cast<size_t>(r) * tiles_per_row + tile] = v;
        }
    }
}

__global__ void sum_row_dot_partials_kernel(const ExtField* __restrict__ block_partials,
                                            uint32_t tiles_per_row,
                                            uint32_t chunk_rows,
                                            ExtField* __restrict__ dots_out) {
    const uint32_t r = blockIdx.x;
    if (r >= chunk_rows) return;

    ExtField acc = ExtField::zero();
    for (uint32_t t = threadIdx.x; t < tiles_per_row; t += blockDim.x) {
        acc += block_partials[static_cast<size_t>(r) * tiles_per_row + t];
    }
    acc = dev_warp_reduce_ext(acc);
    __shared__ uint64_t s_warp[8 * 3];
    const uint32_t lane = threadIdx.x & 31U;
    const uint32_t warp = threadIdx.x >> 5U;
    if (lane == 0U) {
        s_warp[3U * warp + 0U] = acc.c0.v;
        s_warp[3U * warp + 1U] = acc.c1.v;
        s_warp[3U * warp + 2U] = acc.c2.v;
    }
    __syncthreads();
    if (warp == 0U) {
        const uint32_t nwarps = blockDim.x >> 5U;
        ExtField v = (lane < nwarps)
                         ? ExtField(Fp::from_raw_unchecked(s_warp[3U * lane + 0U]),
                                    Fp::from_raw_unchecked(s_warp[3U * lane + 1U]),
                                    Fp::from_raw_unchecked(s_warp[3U * lane + 2U]))
                         : ExtField::zero();
        for (int off = 4; off > 0; off >>= 1) {
            v.c0 += Fp::from_raw_unchecked(__shfl_down_sync(0xFFFFFFFFU, v.c0.v, off));
            v.c1 += Fp::from_raw_unchecked(__shfl_down_sync(0xFFFFFFFFU, v.c1.v, off));
            v.c2 += Fp::from_raw_unchecked(__shfl_down_sync(0xFFFFFFFFU, v.c2.v, off));
        }
        if (lane == 0U) {
            dots_out[r] = v;
        }
    }
}

// ============================================================================
// Wave-2 In-VRAM Zero-Bounce BLAKE3 Commit, Fused 5-Level Merkle, IMMA.16832,
// Factored Kronecker RowDots, Masked OOD Pinning & CodeSwitch Kernels
// ============================================================================

__device__ __forceinline__ void dev_derive_column_salt_words(const KeyedBlake3Init& ks,
                                                             uint32_t tree_id,
                                                             uint64_t col_idx,
                                                             uint64_t& salt_lo,
                                                             uint64_t& salt_hi) {
    uint32_t cv[8];
    #pragma unroll
    for (int w = 0; w < 8; ++w) cv[w] = ks.k[w];
    const uint32_t m[16] = {
        0x504B5A41U,  // "AZKP"
        0x4652505FU,  // "_PRF"
        0x324C535FU,  // "_SL2"
        tree_id,
        static_cast<uint32_t>(col_idx),
        static_cast<uint32_t>(col_idx >> 32),
        0U, 0U, 0U, 0U, 0U, 0U, 0U, 0U, 0U, 0U,
    };
    dev_blake3_compress_in_place(cv, m, 0ULL, 24U, kB3FlagKeyedRoot);
    salt_lo = static_cast<uint64_t>(cv[0]) | (static_cast<uint64_t>(cv[1]) << 32);
    salt_hi = static_cast<uint64_t>(cv[2]) | (static_cast<uint64_t>(cv[3]) << 32);
}

template <typename T>
__global__ void unpack_data_and_zero_pad_kernel(const T* __restrict__ d_data_packed,
                                                T* __restrict__ d_coeffs,
                                                uint64_t chunk_rows,
                                                uint64_t k_data,
                                                uint64_t b_tail,
                                                uint64_t k_msg) {
    const uint64_t total = chunk_rows * k_msg;
    const uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    const uint64_t pad_start = k_data + b_tail;
    for (uint64_t idx = tid; idx < total; idx += stride) {
        const uint64_t r = idx / k_msg;
        const uint64_t c = idx - r * k_msg;
        if (c < k_data) {
            d_coeffs[idx] = d_data_packed[r * k_data + c];
        } else if (c >= pad_start) {
            d_coeffs[idx] = T::zero();
        }
    }
}

__global__ void fill_strided_fp_blinders_kernel(KeyedBlake3Init ks,
                                                uint32_t tree_id,
                                                uint64_t row_start,
                                                uint64_t num_rows,
                                                uint64_t k_data,
                                                uint64_t b_tail,
                                                uint64_t k_msg,
                                                Fp* __restrict__ d_coeffs) {
    const uint64_t total = num_rows * b_tail;
    const uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t idx = tid; idx < total; idx += stride) {
        const uint64_t r = idx / b_tail;
        const uint64_t j = idx - r * b_tail;
        d_coeffs[r * k_msg + k_data + j] = dev_derive_fp_blinder(ks, tree_id, row_start + r, j);
    }
}

__global__ void fill_strided_ext_blinders_kernel(KeyedBlake3Init ks,
                                                 uint32_t tree_id,
                                                 uint64_t row_start,
                                                 uint64_t num_rows,
                                                 uint64_t k_data,
                                                 uint64_t b_tail,
                                                 uint64_t k_msg,
                                                 ExtField* __restrict__ d_coeffs) {
    const uint64_t total = num_rows * b_tail;
    const uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t idx = tid; idx < total; idx += stride) {
        const uint64_t r = idx / b_tail;
        const uint64_t j = idx - r * b_tail;
        d_coeffs[r * k_msg + k_data + j] = dev_derive_ext_row_blinder(ks, tree_id, row_start + r, j);
    }
}

// Coset-major Master Tree BLAKE3-256 leaf hasher (Fp, "AZKPLF2", binary chunk-CV stack, 0 B spills):
// - Zero host codeword bounce, zero interleave transpose, on-the-fly keyed-BLAKE3 salts, coalesced SoA state_cv!
template <int kStackCap, int kBlkThreads>
__global__ void hash_master_cosets_chunk_fp_kernel(uint32_t tree_id,
                                                   uint32_t flags,
                                                   uint64_t m_rows,
                                                   uint64_t k_msg,
                                                   uint32_t log_k_msg,
                                                   uint32_t log_n1,
                                                   uint32_t log_n2,
                                                   uint32_t log_rate_inv,
                                                   uint64_t full_n_code,
                                                   uint32_t coset_start,
                                                   uint32_t coset_count,
                                                   uint64_t state_stride,
                                                   bool state_uses_local,
                                                   uint64_t zk_mask,
                                                   bool has_pmask,
                                                   uint64_t chunk_rows,
                                                   bool is_first,
                                                   bool is_last,
                                                   uint64_t prev_bytes,
                                                   KeyedBlake3Init ks,
                                                   const Fp* __restrict__ d_coset_cw,
                                                   const ExtField* __restrict__ d_pmask_cw,
                                                   uint32_t* __restrict__ d_state_cv_soa,
                                                   uint8_t* __restrict__ d_leaves_out) {
    constexpr int kSmemStack = (kStackCap > 0) ? kStackCap : 1;
    constexpr int kSmemThr   = (kStackCap > 0) ? kBlkThreads : 1;
    __shared__ uint32_t s_cv_stack[kSmemStack][8][kSmemThr];

    const uint64_t total_cols = static_cast<uint64_t>(coset_count) << log_k_msg;
    const uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid >= total_cols) return;

    const uint64_t k_mask = k_msg - 1ULL;
    const uint64_t local_slot = tid & k_mask;
    const uint64_t n2_mask = (1ULL << log_n2) - 1ULL;
    const uint64_t k2 = local_slot & n2_mask;
    const uint64_t k1 = local_slot >> log_n2;
    const uint64_t q = (k2 << log_n1) | k1;
    const uint32_t gc = static_cast<uint32_t>(tid >> log_k_msg);
    const uint32_t c = coset_start + gc;
    const uint64_t global_col = (q << log_rate_inv) + static_cast<uint64_t>(c);
    const uint64_t state_col = state_uses_local ? tid : ((static_cast<uint64_t>(c) << log_k_msg) + local_slot);

    uint32_t cv[8];
    uint64_t chunk_counter = 0ULL;
    uint32_t block_in_chunk = 0U;
    uint32_t cv_stack_len = 0U;
    uint64_t hdr_words = 0ULL;
    uint64_t salt_lo = 0ULL, salt_hi = 0ULL;

    if (is_first) {
        dev_init_b3_cv(cv);
        hdr_words = has_pmask ? 11ULL : 8ULL;
        dev_derive_column_salt_words(ks, tree_id, global_col, salt_lo, salt_hi);
    } else {
        chunk_counter = prev_bytes >> 10U;
        block_in_chunk = static_cast<uint32_t>((prev_bytes >> 6U) & 15ULL);
        if (block_in_chunk > 0U) {
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                cv[w] = d_state_cv_soa[static_cast<uint64_t>(w) * state_stride + state_col];
            }
        } else {
            dev_init_b3_cv(cv);
        }
        if constexpr (kStackCap > 0) {
            cv_stack_len = static_cast<uint32_t>(__popcll(chunk_counter));
            for (uint32_t s = 0U; s < cv_stack_len; ++s) {
                const uint64_t slot_base = static_cast<uint64_t>(s + 1U) * 8ULL;
                #pragma unroll
                for (int w = 0; w < 8; ++w) {
                    s_cv_stack[s][w][threadIdx.x] =
                        d_state_cv_soa[(slot_base + static_cast<uint64_t>(w)) * state_stride + state_col];
                }
            }
        }
    }

    const uint64_t row_stride = static_cast<uint64_t>(coset_count) << log_k_msg;
    const uint64_t cw_col_off = (static_cast<uint64_t>(gc) << log_k_msg) + local_slot;
    const uint64_t total_words = hdr_words + chunk_rows;

    for (uint64_t base = 0ULL; base < total_words; base += 8ULL) {
        uint64_t w64[8];
        const bool is_end = (base + 8ULL >= total_words);
        const uint64_t blk_words = is_end ? (total_words - base) : 8ULL;

        if (is_first && base == 0ULL) {
            w64[0] = 0x32464C504B5A4100ULL;  // 0x00 || "AZKPLF2" LE64
            w64[1] = static_cast<uint64_t>(tree_id) | (static_cast<uint64_t>(flags) << 32);
            w64[2] = m_rows;
            w64[3] = k_msg;
            w64[4] = full_n_code;
            w64[5] = global_col;
            w64[6] = salt_lo;
            w64[7] = salt_hi;
        } else if (is_first && has_pmask && base == 8ULL) {
            const ExtField pm = d_pmask_cw[global_col & zk_mask];
            w64[0] = pm.c0.v;
            w64[1] = pm.c1.v;
            w64[2] = pm.c2.v;
            #pragma unroll
            for (int k = 0; k < 5; ++k) {
                const uint64_t r = static_cast<uint64_t>(k);
                w64[3 + k] = (r < chunk_rows) ? d_coset_cw[r * row_stride + cw_col_off].v : 0ULL;
            }
        } else {
            const uint64_t r_base = base - hdr_words;
            if (!is_end || blk_words == 8ULL) {
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    w64[k] = d_coset_cw[(r_base + static_cast<uint64_t>(k)) * row_stride + cw_col_off].v;
                }
            } else {
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const uint64_t ku = static_cast<uint64_t>(k);
                    w64[k] = (ku < blk_words)
                                 ? d_coset_cw[(r_base + ku) * row_stride + cw_col_off].v
                                 : 0ULL;
                }
            }
        }

        uint32_t m[16];
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            m[2 * k]     = static_cast<uint32_t>(w64[k]);
            m[2 * k + 1] = static_cast<uint32_t>(w64[k] >> 32);
        }

        const bool is_final_leaf_block = is_last && is_end;
        const bool is_chunk_end = is_final_leaf_block || (block_in_chunk == 15U);
        uint32_t bflags = (block_in_chunk == 0U) ? kB3FlagChunkStart : 0U;
        if (is_chunk_end) bflags |= kB3FlagChunkEnd;
        if (is_final_leaf_block && cv_stack_len == 0U) bflags |= kB3FlagRoot;

        dev_blake3_compress_in_place(cv, m, chunk_counter, static_cast<uint32_t>(blk_words * 8ULL), bflags);

        if (!is_final_leaf_block) {
            if (block_in_chunk == 15U) {
                if constexpr (kStackCap > 0) {
                    ++chunk_counter;
                    uint64_t total_chunks = chunk_counter;
                    while ((total_chunks & 1ULL) == 0ULL) {
                        --cv_stack_len;
                        uint32_t pm[16];
                        #pragma unroll
                        for (int w = 0; w < 8; ++w) {
                            pm[w]     = s_cv_stack[cv_stack_len][w][threadIdx.x];
                            pm[w + 8] = cv[w];
                            cv[w]     = kPcsBlake3Iv[w];
                        }
                        dev_blake3_compress_in_place(cv, pm, 0ULL, 64U, kB3FlagParent);
                        total_chunks >>= 1ULL;
                    }
                    #pragma unroll
                    for (int w = 0; w < 8; ++w) {
                        s_cv_stack[cv_stack_len][w][threadIdx.x] = cv[w];
                        cv[w] = kPcsBlake3Iv[w];
                    }
                    ++cv_stack_len;
                    block_in_chunk = 0U;
                }
            } else {
                ++block_in_chunk;
            }
        }
    }

    if (is_last) {
        if constexpr (kStackCap > 0) {
            while (cv_stack_len > 0U) {
                --cv_stack_len;
                uint32_t pm[16];
                #pragma unroll
                for (int w = 0; w < 8; ++w) {
                    pm[w]     = s_cv_stack[cv_stack_len][w][threadIdx.x];
                    pm[w + 8] = cv[w];
                    cv[w]     = kPcsBlake3Iv[w];
                }
                const uint32_t pflags = kB3FlagParent | ((cv_stack_len == 0U) ? kB3FlagRoot : 0U);
                dev_blake3_compress_in_place(cv, pm, 0ULL, 64U, pflags);
            }
        }
        dev_store_cv_u32(reinterpret_cast<uint32_t*>(d_leaves_out + global_col * 32ULL), cv);
    } else {
        if (block_in_chunk > 0U) {
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                d_state_cv_soa[static_cast<uint64_t>(w) * state_stride + state_col] = cv[w];
            }
        }
        if constexpr (kStackCap > 0) {
            for (uint32_t s = 0U; s < cv_stack_len; ++s) {
                const uint64_t slot_base = static_cast<uint64_t>(s + 1U) * 8ULL;
                #pragma unroll
                for (int w = 0; w < 8; ++w) {
                    d_state_cv_soa[(slot_base + static_cast<uint64_t>(w)) * state_stride + state_col] =
                        s_cv_stack[s][w][threadIdx.x];
                }
            }
        }
    }
}

// Coset-major Master Tree BLAKE3-256 leaf hasher (ExtField, "AZKPLF2", binary chunk-CV stack, 0 B spills):
template <int kStackCap, int kBlkThreads>
__global__ void hash_master_cosets_chunk_ext_kernel(uint32_t tree_id,
                                                    uint32_t flags,
                                                    uint64_t m_rows,
                                                    uint64_t k_msg,
                                                    uint32_t log_k_msg,
                                                    uint32_t log_n1,
                                                    uint32_t log_n2,
                                                    uint32_t log_rate_inv,
                                                    uint64_t full_n_code,
                                                    uint32_t coset_start,
                                                    uint32_t coset_count,
                                                    uint64_t state_stride,
                                                    bool state_uses_local,
                                                    uint64_t zk_mask,
                                                    bool has_pmask,
                                                    uint64_t chunk_rows,
                                                    bool is_first,
                                                    bool is_last,
                                                    uint64_t prev_bytes,
                                                    KeyedBlake3Init ks,
                                                    const ExtField* __restrict__ d_coset_cw,
                                                    const ExtField* __restrict__ d_pmask_cw,
                                                    uint32_t* __restrict__ d_state_cv_soa,
                                                    uint8_t* __restrict__ d_leaves_out) {
    constexpr int kSmemStack = (kStackCap > 0) ? kStackCap : 1;
    constexpr int kSmemThr   = (kStackCap > 0) ? kBlkThreads : 1;
    __shared__ uint32_t s_cv_stack[kSmemStack][8][kSmemThr];

    const uint64_t total_cols = static_cast<uint64_t>(coset_count) << log_k_msg;
    const uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid >= total_cols) return;

    const uint64_t k_mask = k_msg - 1ULL;
    const uint64_t local_slot = tid & k_mask;
    const uint64_t n2_mask = (1ULL << log_n2) - 1ULL;
    const uint64_t k2 = local_slot & n2_mask;
    const uint64_t k1 = local_slot >> log_n2;
    const uint64_t q = (k2 << log_n1) | k1;
    const uint32_t gc = static_cast<uint32_t>(tid >> log_k_msg);
    const uint32_t c = coset_start + gc;
    const uint64_t global_col = (q << log_rate_inv) + static_cast<uint64_t>(c);
    const uint64_t state_col = state_uses_local ? tid : ((static_cast<uint64_t>(c) << log_k_msg) + local_slot);

    uint32_t cv[8];
    uint64_t chunk_counter = 0ULL;
    uint32_t block_in_chunk = 0U;
    uint32_t cv_stack_len = 0U;
    uint64_t hdr_words = 0ULL;
    uint64_t salt_lo = 0ULL, salt_hi = 0ULL;
    uint64_t pm_c0 = 0ULL, pm_c1 = 0ULL, pm_c2 = 0ULL;

    if (is_first) {
        dev_init_b3_cv(cv);
        hdr_words = has_pmask ? 11ULL : 8ULL;
        dev_derive_column_salt_words(ks, tree_id, global_col, salt_lo, salt_hi);
        if (has_pmask) {
            const ExtField pm = d_pmask_cw[global_col & zk_mask];
            pm_c0 = pm.c0.v;
            pm_c1 = pm.c1.v;
            pm_c2 = pm.c2.v;
        }
    } else {
        chunk_counter = prev_bytes >> 10U;
        block_in_chunk = static_cast<uint32_t>((prev_bytes >> 6U) & 15ULL);
        if (block_in_chunk > 0U) {
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                cv[w] = d_state_cv_soa[static_cast<uint64_t>(w) * state_stride + state_col];
            }
        } else {
            dev_init_b3_cv(cv);
        }
        if constexpr (kStackCap > 0) {
            cv_stack_len = static_cast<uint32_t>(__popcll(chunk_counter));
            for (uint32_t s = 0U; s < cv_stack_len; ++s) {
                const uint64_t slot_base = static_cast<uint64_t>(s + 1U) * 8ULL;
                #pragma unroll
                for (int w = 0; w < 8; ++w) {
                    s_cv_stack[s][w][threadIdx.x] =
                        d_state_cv_soa[(slot_base + static_cast<uint64_t>(w)) * state_stride + state_col];
                }
            }
        }
    }

    const uint64_t row_stride = static_cast<uint64_t>(coset_count) << log_k_msg;
    const uint64_t cw_col_off = (static_cast<uint64_t>(gc) << log_k_msg) + local_slot;
    const uint64_t total_words = hdr_words + 3ULL * chunk_rows;

    auto load_ext_word = [&](uint64_t wi) -> uint64_t {
        if (wi >= total_words) return 0ULL;
        if (is_first && wi < hdr_words) {
            if (wi == 0ULL) return 0x32464C504B5A4100ULL;  // 0x00 || "AZKPLF2" LE64
            if (wi == 1ULL) return static_cast<uint64_t>(tree_id) | (static_cast<uint64_t>(flags) << 32);
            if (wi == 2ULL) return m_rows;
            if (wi == 3ULL) return k_msg;
            if (wi == 4ULL) return full_n_code;
            if (wi == 5ULL) return global_col;
            if (wi == 6ULL) return salt_lo;
            if (wi == 7ULL) return salt_hi;
            if (wi == 8ULL) return pm_c0;
            if (wi == 9ULL) return pm_c1;
            return pm_c2;
        }
        const uint64_t rel = wi - hdr_words;
        const uint64_t r = rel / 3ULL;
        const uint32_t limb = static_cast<uint32_t>(rel - r * 3ULL);
        const ExtField e = d_coset_cw[r * row_stride + cw_col_off];
        return (limb == 0U) ? e.c0.v : ((limb == 1U) ? e.c1.v : e.c2.v);
    };

    for (uint64_t base = 0ULL; base < total_words; base += 8ULL) {
        uint32_t m[16];
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const uint64_t x = load_ext_word(base + static_cast<uint64_t>(k));
            m[2 * k]     = static_cast<uint32_t>(x);
            m[2 * k + 1] = static_cast<uint32_t>(x >> 32);
        }

        const bool is_end = (base + 8ULL >= total_words);
        const uint64_t blk_words = is_end ? (total_words - base) : 8ULL;
        const bool is_final_leaf_block = is_last && is_end;
        const bool is_chunk_end = is_final_leaf_block || (block_in_chunk == 15U);
        uint32_t bflags = (block_in_chunk == 0U) ? kB3FlagChunkStart : 0U;
        if (is_chunk_end) bflags |= kB3FlagChunkEnd;
        if (is_final_leaf_block && cv_stack_len == 0U) bflags |= kB3FlagRoot;

        dev_blake3_compress_in_place(cv, m, chunk_counter, static_cast<uint32_t>(blk_words * 8ULL), bflags);

        if (!is_final_leaf_block) {
            if (block_in_chunk == 15U) {
                if constexpr (kStackCap > 0) {
                    ++chunk_counter;
                    uint64_t total_chunks = chunk_counter;
                    while ((total_chunks & 1ULL) == 0ULL) {
                        --cv_stack_len;
                        uint32_t pm[16];
                        #pragma unroll
                        for (int w = 0; w < 8; ++w) {
                            pm[w]     = s_cv_stack[cv_stack_len][w][threadIdx.x];
                            pm[w + 8] = cv[w];
                            cv[w]     = kPcsBlake3Iv[w];
                        }
                        dev_blake3_compress_in_place(cv, pm, 0ULL, 64U, kB3FlagParent);
                        total_chunks >>= 1ULL;
                    }
                    #pragma unroll
                    for (int w = 0; w < 8; ++w) {
                        s_cv_stack[cv_stack_len][w][threadIdx.x] = cv[w];
                        cv[w] = kPcsBlake3Iv[w];
                    }
                    ++cv_stack_len;
                    block_in_chunk = 0U;
                }
            } else {
                ++block_in_chunk;
            }
        }
    }

    if (is_last) {
        if constexpr (kStackCap > 0) {
            while (cv_stack_len > 0U) {
                --cv_stack_len;
                uint32_t pm[16];
                #pragma unroll
                for (int w = 0; w < 8; ++w) {
                    pm[w]     = s_cv_stack[cv_stack_len][w][threadIdx.x];
                    pm[w + 8] = cv[w];
                    cv[w]     = kPcsBlake3Iv[w];
                }
                const uint32_t pflags = kB3FlagParent | ((cv_stack_len == 0U) ? kB3FlagRoot : 0U);
                dev_blake3_compress_in_place(cv, pm, 0ULL, 64U, pflags);
            }
        }
        dev_store_cv_u32(reinterpret_cast<uint32_t*>(d_leaves_out + global_col * 32ULL), cv);
    } else {
        if (block_in_chunk > 0U) {
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                d_state_cv_soa[static_cast<uint64_t>(w) * state_stride + state_col] = cv[w];
            }
        }
        if constexpr (kStackCap > 0) {
            for (uint32_t s = 0U; s < cv_stack_len; ++s) {
                const uint64_t slot_base = static_cast<uint64_t>(s + 1U) * 8ULL;
                #pragma unroll
                for (int w = 0; w < 8; ++w) {
                    d_state_cv_soa[(slot_base + static_cast<uint64_t>(w)) * state_stride + state_col] =
                        s_cv_stack[s][w][threadIdx.x];
                }
            }
        }
    }
}

// Coset-major AuxExtTree BLAKE3-256 leaf hasher ("AZKPAX2", all num_rows resident in d_coset_cw, on-the-fly salts!).
template <int kStackCap, int kBlkThreads>
__global__ void hash_aux_cosets_ext_kernel(uint32_t tree_tag,
                                           uint32_t num_rows,
                                           uint64_t k_msg,
                                           uint32_t log_k_msg,
                                           uint32_t log_n1,
                                           uint32_t log_n2,
                                           uint32_t log_rate_inv,
                                           uint64_t full_n_code,
                                           uint32_t coset_start,
                                           uint32_t coset_count,
                                           KeyedBlake3Init ks,
                                           const ExtField* __restrict__ d_coset_cw,
                                           uint8_t* __restrict__ d_leaves_out) {
    constexpr int kSmemStack = (kStackCap > 0) ? kStackCap : 1;
    constexpr int kSmemThr   = (kStackCap > 0) ? kBlkThreads : 1;
    __shared__ uint32_t s_cv_stack[kSmemStack][8][kSmemThr];

    const uint64_t total_cols = static_cast<uint64_t>(coset_count) << log_k_msg;
    const uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid >= total_cols) return;

    const uint64_t local_slot = tid & (k_msg - 1ULL);
    const uint64_t n2_mask = (1ULL << log_n2) - 1ULL;
    const uint64_t k2 = local_slot & n2_mask;
    const uint64_t k1 = local_slot >> log_n2;
    const uint64_t q = (k2 << log_n1) | k1;
    const uint32_t gc = static_cast<uint32_t>(tid >> log_k_msg);
    const uint32_t c = coset_start + gc;
    const uint64_t global_col = (q << log_rate_inv) + static_cast<uint64_t>(c);

    uint64_t salt_lo = 0ULL, salt_hi = 0ULL;
    dev_derive_column_salt_words(ks, tree_tag, global_col, salt_lo, salt_hi);

    const uint64_t w0 = 0x325841504B5A4100ULL;  // 0x00 || "AZKPAX2" LE64
    const uint64_t w1 = static_cast<uint64_t>(tree_tag) | (static_cast<uint64_t>(num_rows) << 32);
    const uint64_t w2 = full_n_code;
    const uint64_t w3 = global_col;

    const uint64_t row_stride = static_cast<uint64_t>(coset_count) << log_k_msg;
    const uint64_t cw_col_off = (static_cast<uint64_t>(gc) << log_k_msg) + local_slot;
    const uint64_t total_words = 6ULL + 3ULL * static_cast<uint64_t>(num_rows);

    auto load_aux_word = [&](uint64_t wi) -> uint64_t {
        if (wi >= total_words) return 0ULL;
        if (wi == 0ULL) return w0;
        if (wi == 1ULL) return w1;
        if (wi == 2ULL) return w2;
        if (wi == 3ULL) return w3;
        if (wi == 4ULL) return salt_lo;
        if (wi == 5ULL) return salt_hi;
        const uint64_t rel = wi - 6ULL;
        const uint64_t r = rel / 3ULL;
        const uint32_t limb = static_cast<uint32_t>(rel - r * 3ULL);
        const ExtField e = d_coset_cw[r * row_stride + cw_col_off];
        return (limb == 0U) ? e.c0.v : ((limb == 1U) ? e.c1.v : e.c2.v);
    };

    uint32_t cv[8];
    dev_init_b3_cv(cv);
    uint64_t chunk_counter = 0ULL;
    uint32_t block_in_chunk = 0U;
    uint32_t cv_stack_len = 0U;

    for (uint64_t base = 0ULL; base < total_words; base += 8ULL) {
        uint32_t m[16];
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const uint64_t x = load_aux_word(base + static_cast<uint64_t>(k));
            m[2 * k]     = static_cast<uint32_t>(x);
            m[2 * k + 1] = static_cast<uint32_t>(x >> 32);
        }
        const bool is_final = (base + 8ULL >= total_words);
        const uint32_t blk_bytes = static_cast<uint32_t>((is_final ? (total_words - base) : 8ULL) * 8ULL);
        const bool is_chunk_end = is_final || (block_in_chunk == 15U);
        uint32_t bflags = (block_in_chunk == 0U) ? kB3FlagChunkStart : 0U;
        if (is_chunk_end) bflags |= kB3FlagChunkEnd;
        if (is_final && cv_stack_len == 0U) bflags |= kB3FlagRoot;

        dev_blake3_compress_in_place(cv, m, chunk_counter, blk_bytes, bflags);

        if (!is_final) {
            if (block_in_chunk == 15U) {
                if constexpr (kStackCap > 0) {
                    ++chunk_counter;
                    uint64_t total_chunks = chunk_counter;
                    while ((total_chunks & 1ULL) == 0ULL) {
                        --cv_stack_len;
                        uint32_t pm[16];
                        #pragma unroll
                        for (int w = 0; w < 8; ++w) {
                            pm[w]     = s_cv_stack[cv_stack_len][w][threadIdx.x];
                            pm[w + 8] = cv[w];
                            cv[w]     = kPcsBlake3Iv[w];
                        }
                        dev_blake3_compress_in_place(cv, pm, 0ULL, 64U, kB3FlagParent);
                        total_chunks >>= 1ULL;
                    }
                    #pragma unroll
                    for (int w = 0; w < 8; ++w) {
                        s_cv_stack[cv_stack_len][w][threadIdx.x] = cv[w];
                        cv[w] = kPcsBlake3Iv[w];
                    }
                    ++cv_stack_len;
                    block_in_chunk = 0U;
                }
            } else {
                ++block_in_chunk;
            }
        }
    }

    if constexpr (kStackCap > 0) {
        while (cv_stack_len > 0U) {
            --cv_stack_len;
            uint32_t pm[16];
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                pm[w]     = s_cv_stack[cv_stack_len][w][threadIdx.x];
                pm[w + 8] = cv[w];
                cv[w]     = kPcsBlake3Iv[w];
            }
            const uint32_t pflags = kB3FlagParent | ((cv_stack_len == 0U) ? kB3FlagRoot : 0U);
            dev_blake3_compress_in_place(cv, pm, 0ULL, 64U, pflags);
        }
    }

    dev_store_cv_u32(reinterpret_cast<uint32_t*>(d_leaves_out + global_col * 32ULL), cv);
}

// Specialized 2-block BLAKE3-256 coset-major leaf hasher for B_0 (+ optional periodic B_1 without replication!).
__global__ void hash_aux_b0_b1_cosets_ext_kernel(uint32_t tree_tag,
                                                 bool has_b1,
                                                 uint64_t zk_mask,
                                                 uint64_t k_msg,
                                                 uint32_t log_k_msg,
                                                 uint32_t log_n1,
                                                 uint32_t log_n2,
                                                 uint32_t log_rate_inv,
                                                 uint64_t full_n_code,
                                                 uint32_t coset_start,
                                                 uint32_t coset_count,
                                                 KeyedBlake3Init ks,
                                                 const ExtField* __restrict__ d_b0_coset_cw,
                                                 const ExtField* __restrict__ d_b1_cw,
                                                 uint8_t* __restrict__ d_leaves_out) {
    const uint64_t total_cols = static_cast<uint64_t>(coset_count) << log_k_msg;
    const uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid >= total_cols) return;

    const uint64_t local_slot = tid & (k_msg - 1ULL);
    const uint64_t n2_mask = (1ULL << log_n2) - 1ULL;
    const uint64_t k2 = local_slot & n2_mask;
    const uint64_t k1 = local_slot >> log_n2;
    const uint64_t q = (k2 << log_n1) | k1;
    const uint32_t gc = static_cast<uint32_t>(tid >> log_k_msg);
    const uint32_t c = coset_start + gc;
    const uint64_t global_col = (q << log_rate_inv) + static_cast<uint64_t>(c);

    uint64_t salt_lo = 0ULL, salt_hi = 0ULL;
    dev_derive_column_salt_words(ks, tree_tag, global_col, salt_lo, salt_hi);

    const uint32_t num_rows = has_b1 ? 2U : 1U;
    const ExtField e0 = d_b0_coset_cw[(static_cast<uint64_t>(gc) << log_k_msg) + local_slot];

    // Block 0 (64 bytes): 0x00 || "AZKPAX2" | tree_tag | num_rows | n_code | global_col | salt(16B) | e0.c0 | e0.c1
    const uint64_t b0[8] = {
        0x325841504B5A4100ULL,
        static_cast<uint64_t>(tree_tag) | (static_cast<uint64_t>(num_rows) << 32),
        full_n_code,
        global_col,
        salt_lo,
        salt_hi,
        e0.c0.v,
        e0.c1.v,
    };
    uint32_t m0[16];
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        m0[2 * k]     = static_cast<uint32_t>(b0[k]);
        m0[2 * k + 1] = static_cast<uint32_t>(b0[k] >> 32);
    }

    uint32_t cv[8];
    dev_init_b3_cv(cv);
    dev_blake3_compress_in_place(cv, m0, 0ULL, 64U, kB3FlagChunkStart);

    // Block 1 (8 bytes if 1 row, 32 bytes if 2 rows): e0.c2 [| e1.c0 | e1.c1 | e1.c2]
    uint64_t b1[4] = {e0.c2.v, 0ULL, 0ULL, 0ULL};
    if (has_b1) {
        const ExtField e1 = d_b1_cw[global_col & zk_mask];
        b1[1] = e1.c0.v;
        b1[2] = e1.c1.v;
        b1[3] = e1.c2.v;
    }
    uint32_t m1[16];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        m1[2 * k]     = static_cast<uint32_t>(b1[k]);
        m1[2 * k + 1] = static_cast<uint32_t>(b1[k] >> 32);
    }
    #pragma unroll
    for (int k = 8; k < 16; ++k) {
        m1[k] = 0U;
    }
    const uint32_t blk1_bytes = has_b1 ? 32U : 8U;
    dev_blake3_compress_in_place(cv, m1, 0ULL, blk1_bytes, kB3FlagChunkEnd | kB3FlagRoot);

    dev_store_cv_u32(reinterpret_cast<uint32_t*>(d_leaves_out + global_col * 32ULL), cv);
}

// ============================================================================
// Fused 5-Level In-VRAM BLAKE3-256 Binary Merkle Tree Kernels (0 B spills!)
// ============================================================================

__device__ __forceinline__ void dev_blake3_merkle_node_pcs(const uint32_t L[8],
                                                           const uint32_t R[8],
                                                           uint32_t out[8]) {
    uint32_t m0[16];
    m0[0]  = 0x01U | (L[0] << 8);
    m0[1]  = (L[0] >> 24) | (L[1] << 8);
    m0[2]  = (L[1] >> 24) | (L[2] << 8);
    m0[3]  = (L[2] >> 24) | (L[3] << 8);
    m0[4]  = (L[3] >> 24) | (L[4] << 8);
    m0[5]  = (L[4] >> 24) | (L[5] << 8);
    m0[6]  = (L[5] >> 24) | (L[6] << 8);
    m0[7]  = (L[6] >> 24) | (L[7] << 8);
    m0[8]  = (L[7] >> 24) | (R[0] << 8);
    m0[9]  = (R[0] >> 24) | (R[1] << 8);
    m0[10] = (R[1] >> 24) | (R[2] << 8);
    m0[11] = (R[2] >> 24) | (R[3] << 8);
    m0[12] = (R[3] >> 24) | (R[4] << 8);
    m0[13] = (R[4] >> 24) | (R[5] << 8);
    m0[14] = (R[5] >> 24) | (R[6] << 8);
    m0[15] = (R[6] >> 24) | (R[7] << 8);

    dev_init_b3_cv(out);
    dev_blake3_compress_in_place(out, m0, 0ULL, 64U, kB3FlagChunkStart);

    uint32_t m1[16];
    m1[0] = R[7] >> 24;
    #pragma unroll
    for (int i = 1; i < 16; ++i) {
        m1[i] = 0U;
    }
    dev_blake3_compress_in_place(out, m1, 0ULL, 1U, kB3FlagChunkEnd | kB3FlagRoot);
}

// Fused 5-level BLAKE3-256 Merkle kernel: 256 threads/block read 512 nodes once from HBM3
// and compute 5 levels (256 -> 128 -> 64 -> 32 -> 16 nodes) in shared memory.
__global__ void merkle_fused5_pcs_kernel(uint32_t* tree_words, size_t start_level) {
    __shared__ uint32_t smem_a[256][8];
    __shared__ uint32_t smem_b[128][8];

    const uint32_t t = threadIdx.x;
    const size_t base = static_cast<size_t>(blockIdx.x) * 256ULL;

    {
        const size_t idx = start_level + base + t;
        uint32_t L[8], R[8], out[8];
        dev_load_cv_u32(tree_words + (2ULL * idx) * 8ULL, L);
        dev_load_cv_u32(tree_words + (2ULL * idx + 1ULL) * 8ULL, R);
        dev_blake3_merkle_node_pcs(L, R, out);
        dev_store_cv_u32(tree_words + idx * 8ULL, out);
        #pragma unroll
        for (int w = 0; w < 8; ++w) smem_a[t][w] = out[w];
    }
    __syncthreads();

    if (t < 128U) {
        const size_t idx = (start_level >> 1U) + (base >> 1U) + t;
        uint32_t L[8], R[8], out[8];
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            L[w] = smem_a[2U * t][w];
            R[w] = smem_a[2U * t + 1U][w];
        }
        dev_blake3_merkle_node_pcs(L, R, out);
        dev_store_cv_u32(tree_words + idx * 8ULL, out);
        #pragma unroll
        for (int w = 0; w < 8; ++w) smem_b[t][w] = out[w];
    }
    __syncthreads();

    if (t < 64U) {
        const size_t idx = (start_level >> 2U) + (base >> 2U) + t;
        uint32_t L[8], R[8], out[8];
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            L[w] = smem_b[2U * t][w];
            R[w] = smem_b[2U * t + 1U][w];
        }
        dev_blake3_merkle_node_pcs(L, R, out);
        dev_store_cv_u32(tree_words + idx * 8ULL, out);
        #pragma unroll
        for (int w = 0; w < 8; ++w) smem_a[t][w] = out[w];
    }
    __syncthreads();

    if (t < 32U) {
        const size_t idx = (start_level >> 3U) + (base >> 3U) + t;
        uint32_t L[8], R[8], out[8];
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            L[w] = smem_a[2U * t][w];
            R[w] = smem_a[2U * t + 1U][w];
        }
        dev_blake3_merkle_node_pcs(L, R, out);
        dev_store_cv_u32(tree_words + idx * 8ULL, out);
        #pragma unroll
        for (int w = 0; w < 8; ++w) smem_b[t][w] = out[w];
    }
    __syncthreads();

    if (t < 16U) {
        const size_t idx = (start_level >> 4U) + (base >> 4U) + t;
        uint32_t L[8], R[8], out[8];
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            L[w] = smem_b[2U * t][w];
            R[w] = smem_b[2U * t + 1U][w];
        }
        dev_blake3_merkle_node_pcs(L, R, out);
        dev_store_cv_u32(tree_words + idx * 8ULL, out);
    }
}

__global__ void merkle_top_fused_pcs_kernel(uint32_t* tree_words, size_t start_level) {
    __shared__ uint32_t smem_a[256][8];
    __shared__ uint32_t smem_b[128][8];

    const uint32_t t = threadIdx.x;
    if (t < start_level) {
        const size_t idx = start_level + t;
        uint32_t L[8], R[8], out[8];
        dev_load_cv_u32(tree_words + (2ULL * idx) * 8ULL, L);
        dev_load_cv_u32(tree_words + (2ULL * idx + 1ULL) * 8ULL, R);
        dev_blake3_merkle_node_pcs(L, R, out);
        dev_store_cv_u32(tree_words + idx * 8ULL, out);
        #pragma unroll
        for (int w = 0; w < 8; ++w) smem_a[t][w] = out[w];
    }
    __syncthreads();

    bool read_a = true;
    for (size_t cur = start_level >> 1U; cur >= 1ULL; cur >>= 1U) {
        if (t < cur) {
            const size_t idx = cur + t;
            uint32_t L[8], R[8], out[8];
            if (read_a) {
                #pragma unroll
                for (int w = 0; w < 8; ++w) {
                    L[w] = smem_a[2U * t][w];
                    R[w] = smem_a[2U * t + 1U][w];
                }
            } else {
                #pragma unroll
                for (int w = 0; w < 8; ++w) {
                    L[w] = smem_b[2U * t][w];
                    R[w] = smem_b[2U * t + 1U][w];
                }
            }
            dev_blake3_merkle_node_pcs(L, R, out);
            dev_store_cv_u32(tree_words + idx * 8ULL, out);
            if (cur > 1ULL) {
                if (read_a) {
                    #pragma unroll
                    for (int w = 0; w < 8; ++w) smem_b[t][w] = out[w];
                } else {
                    #pragma unroll
                    for (int w = 0; w < 8; ++w) smem_a[t][w] = out[w];
                }
            }
        }
        __syncthreads();
        read_a = !read_a;
        if (cur == 1ULL) break;
    }
}

__global__ void gather_merkle_nodes_kernel(const uint8_t* __restrict__ tree_bytes,
                                           const uint64_t* __restrict__ node_indices,
                                           uint32_t count,
                                           uint8_t* __restrict__ out_bytes) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const uint64_t idx = node_indices[i];
    *reinterpret_cast<ulonglong4*>(out_bytes + static_cast<uint64_t>(i) * 32ULL) =
        *reinterpret_cast<const ulonglong4*>(tree_bytes + idx * 32ULL);
}

// ============================================================================
// Hopper IMMA.16832 INT8 Limb-Sliced Vandermonde GEMM Kernels (0 B spills!)
// ============================================================================

constexpr uint32_t kImmaTileK = 4096U;
constexpr uint32_t kImmaNumKt = kImmaTileK / 32U;  // 128

// Exact centered signed-byte decomposition: returns 8 signed bytes d_0..d_7 in [-128, 127]
// such that sum_{b=0}^{7} d_b * 2^(8*b) == x (mod P) for every canonical x in [0, P).
__device__ __forceinline__ uint64_t fp_to_signed_bytes(uint64_t x) {
    constexpr uint64_t kMost = 0x7F7F7F7F7F7F7F7FULL;
    constexpr uint64_t kHalf = 0x8080808080808080ULL;
    const uint64_t w = (x > kMost) ? (x + GOLDILOCKS_EPS) : x;
    return (w + kHalf) ^ kHalf;
}

__device__ __forceinline__ void pack_4u64_to_8planes(uint64_t s0, uint64_t s1, uint64_t s2, uint64_t s3,
                                                     uint32_t& p0, uint32_t& p1, uint32_t& p2, uint32_t& p3,
                                                     uint32_t& p4, uint32_t& p5, uint32_t& p6, uint32_t& p7) {
    const uint32_t l0 = static_cast<uint32_t>(s0);
    const uint32_t l1 = static_cast<uint32_t>(s1);
    const uint32_t l2 = static_cast<uint32_t>(s2);
    const uint32_t l3 = static_cast<uint32_t>(s3);
    const uint32_t t01_01 = __byte_perm(l0, l1, 0x5140U);
    const uint32_t t23_01 = __byte_perm(l2, l3, 0x5140U);
    p0 = __byte_perm(t01_01, t23_01, 0x5410U);
    p1 = __byte_perm(t01_01, t23_01, 0x7632U);
    const uint32_t t01_23 = __byte_perm(l0, l1, 0x7362U);
    const uint32_t t23_23 = __byte_perm(l2, l3, 0x7362U);
    p2 = __byte_perm(t01_23, t23_23, 0x5410U);
    p3 = __byte_perm(t01_23, t23_23, 0x7632U);

    const uint32_t h0 = static_cast<uint32_t>(s0 >> 32);
    const uint32_t h1 = static_cast<uint32_t>(s1 >> 32);
    const uint32_t h2 = static_cast<uint32_t>(s2 >> 32);
    const uint32_t h3 = static_cast<uint32_t>(s3 >> 32);
    const uint32_t u01_01 = __byte_perm(h0, h1, 0x5140U);
    const uint32_t u23_01 = __byte_perm(h2, h3, 0x5140U);
    p4 = __byte_perm(u01_01, u23_01, 0x5410U);
    p5 = __byte_perm(u01_01, u23_01, 0x7632U);
    const uint32_t u01_23 = __byte_perm(h0, h1, 0x7362U);
    const uint32_t u23_23 = __byte_perm(h2, h3, 0x7362U);
    p6 = __byte_perm(u01_23, u23_23, 0x5410U);
    p7 = __byte_perm(u01_23, u23_23, 0x7632U);
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
__device__ __forceinline__ void mma_acc_m16n8k32_s8_s8_pcs(
    int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
#endif

__device__ __forceinline__ Fp dev_signed64_to_fp(int64_t v) {
    if (v >= 0) {
        return Fp::from_raw_unchecked(static_cast<uint64_t>(v));
    }
    return Fp::from_raw_unchecked(GOLDILOCKS_P - static_cast<uint64_t>(-v));
}

__device__ __forceinline__ Fp recombine_15diags_mod_p(
    int32_t d0, int32_t d1, int32_t d2, int32_t d3,
    int32_t d4, int32_t d5, int32_t d6, int32_t d7,
    int32_t d8, int32_t d9, int32_t d10, int32_t d11,
    int32_t d12, int32_t d13, int32_t d14) {
    const int64_t w0 = static_cast<int64_t>(d0) +
                       static_cast<int64_t>(d1) * 256LL +
                       static_cast<int64_t>(d2) * 65536LL +
                       static_cast<int64_t>(d3) * 16777216LL;
    const int64_t w1 = static_cast<int64_t>(d4) +
                       static_cast<int64_t>(d5) * 256LL +
                       static_cast<int64_t>(d6) * 65536LL +
                       static_cast<int64_t>(d7) * 16777216LL;
    const int64_t w2 = static_cast<int64_t>(d8) +
                       static_cast<int64_t>(d9) * 256LL +
                       static_cast<int64_t>(d10) * 65536LL +
                       static_cast<int64_t>(d11) * 16777216LL;
    const int64_t w3 = static_cast<int64_t>(d12) +
                       static_cast<int64_t>(d13) * 256LL +
                       static_cast<int64_t>(d14) * 65536LL;
    const int64_t part_a = w0 - w2 - w3;
    const int64_t part_b = w1 + w2;
    return dev_signed64_to_fp(part_a) + dev_signed64_to_fp(part_b).mul_pow2_mod192(32U);
}

// Precompute L2-resident 8-plane signed-byte Vandermonde matrix V0[kImmaTileK, q_pad] in IMMA B-layout:
//   d_V_planes[(((kt * n_blks + n_blk) * 8 + plane) * 8 + g) * 8 + kg]
__global__ void build_vandermonde_planes_kernel(const Fp* __restrict__ d_xs,
                                                uint32_t q,
                                                uint32_t n_blks,
                                                uint32_t* __restrict__ d_V_planes) {
    const uint32_t q_pad = n_blks * 8U;
    const uint32_t total = kImmaNumKt * q_pad;
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    const uint32_t kt = idx / q_pad;
    const uint32_t col = idx - kt * q_pad;
    const uint32_t n_blk = col >> 3U;
    const uint32_t g = col & 7U;
    const size_t base = (static_cast<size_t>(kt) * n_blks + n_blk) * 512ULL + static_cast<size_t>(g) * 8ULL;

    if (col >= q) {
        #pragma unroll
        for (uint32_t p = 0U; p < 8U; ++p) {
            #pragma unroll
            for (uint32_t kg = 0U; kg < 8U; ++kg) {
                d_V_planes[base + static_cast<size_t>(p) * 64ULL + kg] = 0U;
            }
        }
        return;
    }

    const Fp x = d_xs[col];
    Fp cur = x.pow(static_cast<uint64_t>(kt) * 32ULL);
    for (uint32_t kg = 0U; kg < 8U; ++kg) {
        const uint64_t s0 = fp_to_signed_bytes(cur.v); cur *= x;
        const uint64_t s1 = fp_to_signed_bytes(cur.v); cur *= x;
        const uint64_t s2 = fp_to_signed_bytes(cur.v); cur *= x;
        const uint64_t s3 = fp_to_signed_bytes(cur.v); cur *= x;
        uint32_t p0, p1, p2, p3, p4, p5, p6, p7;
        pack_4u64_to_8planes(s0, s1, s2, s3, p0, p1, p2, p3, p4, p5, p6, p7);
        d_V_planes[base + 0ULL * 64ULL + kg] = p0;
        d_V_planes[base + 1ULL * 64ULL + kg] = p1;
        d_V_planes[base + 2ULL * 64ULL + kg] = p2;
        d_V_planes[base + 3ULL * 64ULL + kg] = p3;
        d_V_planes[base + 4ULL * 64ULL + kg] = p4;
        d_V_planes[base + 5ULL * 64ULL + kg] = p5;
        d_V_planes[base + 6ULL * 64ULL + kg] = p6;
        d_V_planes[base + 7ULL * 64ULL + kg] = p7;
    }
}

// Hopper IMMA.16832 8x8 INT8 limb-sliced Vandermonde tile evaluator (16x32 output tile per 128-thread block).
// Uses 15-diagonal int32 accumulation (max |D_7| <= 4096 * 8 * 128^2 = 2^29 < INT32_MAX) and 1 Goldilocks reduction.
__global__ void imma_vandermonde_tiles_fp_kernel(const Fp* __restrict__ coeffs,
                                                 uint32_t cnt,
                                                 uint64_t len,
                                                 uint64_t base_exp,
                                                 const Fp* __restrict__ d_xs,
                                                 const uint32_t* __restrict__ d_V_planes,
                                                 uint32_t q,
                                                 uint32_t n_blks,
                                                 uint32_t num_tiles,
                                                 Fp* __restrict__ partials_out) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    __shared__ uint32_t sA[8][16][9];

    const uint32_t tile = blockIdx.x;
    const uint32_t m_base = blockIdx.y * 16U;
    const uint32_t n_blk_base = blockIdx.z * 4U;

    const uint32_t tid = threadIdx.x;  // 0..127
    const uint32_t warp_id = tid >> 5U;
    const uint32_t lane = tid & 31U;
    const uint32_t g_id = lane >> 2U;
    const uint32_t t_grp = lane & 3U;

    const uint32_t load_r = tid >> 3U;   // 0..15
    const uint32_t load_kg = tid & 7U;   // 0..7
    const uint32_t gr = m_base + load_r;

    const uint32_t n_blk = n_blk_base + warp_id;
    const uint64_t tile_start = static_cast<uint64_t>(tile) * kImmaTileK;
    const bool len_aligned4 = ((len & 3ULL) == 0ULL);

    int32_t d0[4] = {0, 0, 0, 0};
    int32_t d1[4] = {0, 0, 0, 0};
    int32_t d2[4] = {0, 0, 0, 0};
    int32_t d3[4] = {0, 0, 0, 0};
    int32_t d4[4] = {0, 0, 0, 0};
    int32_t d5[4] = {0, 0, 0, 0};
    int32_t d6[4] = {0, 0, 0, 0};
    int32_t d7[4] = {0, 0, 0, 0};
    int32_t d8[4] = {0, 0, 0, 0};
    int32_t d9[4] = {0, 0, 0, 0};
    int32_t d10[4] = {0, 0, 0, 0};
    int32_t d11[4] = {0, 0, 0, 0};
    int32_t d12[4] = {0, 0, 0, 0};
    int32_t d13[4] = {0, 0, 0, 0};
    int32_t d14[4] = {0, 0, 0, 0};

    for (uint32_t kt = 0U; kt < kImmaNumKt; ++kt) {
        const uint64_t k0 = tile_start + static_cast<uint64_t>(kt) * 32ULL;
        if (k0 >= len) break;

        uint64_t f0 = 0ULL, f1 = 0ULL, f2 = 0ULL, f3 = 0ULL;
        const uint64_t gk = k0 + static_cast<uint64_t>(load_kg) * 4ULL;
        if (gr < cnt && gk < len) {
            const Fp* row_ptr = coeffs + static_cast<uint64_t>(gr) * len + gk;
            if (len_aligned4 && gk + 4ULL <= len) {
                const ulonglong2 v01 = *reinterpret_cast<const ulonglong2*>(row_ptr);
                const ulonglong2 v23 = *reinterpret_cast<const ulonglong2*>(row_ptr + 2);
                f0 = v01.x; f1 = v01.y; f2 = v23.x; f3 = v23.y;
            } else {
                const uint64_t rem = len - gk;
                f0 = row_ptr[0].v;
                if (rem > 1ULL) f1 = row_ptr[1].v;
                if (rem > 2ULL) f2 = row_ptr[2].v;
                if (rem > 3ULL) f3 = row_ptr[3].v;
            }
        }
        uint32_t p0, p1, p2, p3, p4, p5, p6, p7;
        pack_4u64_to_8planes(fp_to_signed_bytes(f0), fp_to_signed_bytes(f1),
                             fp_to_signed_bytes(f2), fp_to_signed_bytes(f3),
                             p0, p1, p2, p3, p4, p5, p6, p7);
        sA[0][load_r][load_kg] = p0;
        sA[1][load_r][load_kg] = p1;
        sA[2][load_r][load_kg] = p2;
        sA[3][load_r][load_kg] = p3;
        sA[4][load_r][load_kg] = p4;
        sA[5][load_r][load_kg] = p5;
        sA[6][load_r][load_kg] = p6;
        sA[7][load_r][load_kg] = p7;
        __syncthreads();

        if (n_blk < n_blks) {
            const size_t v_base = (static_cast<size_t>(kt) * n_blks + n_blk) * 512ULL +
                                  static_cast<size_t>(g_id) * 8ULL;
            const uint32_t b0_0 = d_V_planes[v_base + 0ULL * 64ULL + t_grp];
            const uint32_t b1_0 = d_V_planes[v_base + 0ULL * 64ULL + 4U + t_grp];
            const uint32_t b0_1 = d_V_planes[v_base + 1ULL * 64ULL + t_grp];
            const uint32_t b1_1 = d_V_planes[v_base + 1ULL * 64ULL + 4U + t_grp];
            const uint32_t b0_2 = d_V_planes[v_base + 2ULL * 64ULL + t_grp];
            const uint32_t b1_2 = d_V_planes[v_base + 2ULL * 64ULL + 4U + t_grp];
            const uint32_t b0_3 = d_V_planes[v_base + 3ULL * 64ULL + t_grp];
            const uint32_t b1_3 = d_V_planes[v_base + 3ULL * 64ULL + 4U + t_grp];
            const uint32_t b0_4 = d_V_planes[v_base + 4ULL * 64ULL + t_grp];
            const uint32_t b1_4 = d_V_planes[v_base + 4ULL * 64ULL + 4U + t_grp];
            const uint32_t b0_5 = d_V_planes[v_base + 5ULL * 64ULL + t_grp];
            const uint32_t b1_5 = d_V_planes[v_base + 5ULL * 64ULL + 4U + t_grp];
            const uint32_t b0_6 = d_V_planes[v_base + 6ULL * 64ULL + t_grp];
            const uint32_t b1_6 = d_V_planes[v_base + 6ULL * 64ULL + 4U + t_grp];
            const uint32_t b0_7 = d_V_planes[v_base + 7ULL * 64ULL + t_grp];
            const uint32_t b1_7 = d_V_planes[v_base + 7ULL * 64ULL + 4U + t_grp];

            #define PCS_IMMA_ROW(I, D0, D1, D2, D3, D4, D5, D6, D7) do {                     \
                const uint32_t a0 = sA[(I)][g_id][t_grp];                                    \
                const uint32_t a1 = sA[(I)][g_id + 8U][t_grp];                               \
                const uint32_t a2 = sA[(I)][g_id][4U + t_grp];                               \
                const uint32_t a3 = sA[(I)][g_id + 8U][4U + t_grp];                          \
                mma_acc_m16n8k32_s8_s8_pcs((D0)[0], (D0)[1], (D0)[2], (D0)[3], a0, a1, a2, a3, b0_0, b1_0); \
                mma_acc_m16n8k32_s8_s8_pcs((D1)[0], (D1)[1], (D1)[2], (D1)[3], a0, a1, a2, a3, b0_1, b1_1); \
                mma_acc_m16n8k32_s8_s8_pcs((D2)[0], (D2)[1], (D2)[2], (D2)[3], a0, a1, a2, a3, b0_2, b1_2); \
                mma_acc_m16n8k32_s8_s8_pcs((D3)[0], (D3)[1], (D3)[2], (D3)[3], a0, a1, a2, a3, b0_3, b1_3); \
                mma_acc_m16n8k32_s8_s8_pcs((D4)[0], (D4)[1], (D4)[2], (D4)[3], a0, a1, a2, a3, b0_4, b1_4); \
                mma_acc_m16n8k32_s8_s8_pcs((D5)[0], (D5)[1], (D5)[2], (D5)[3], a0, a1, a2, a3, b0_5, b1_5); \
                mma_acc_m16n8k32_s8_s8_pcs((D6)[0], (D6)[1], (D6)[2], (D6)[3], a0, a1, a2, a3, b0_6, b1_6); \
                mma_acc_m16n8k32_s8_s8_pcs((D7)[0], (D7)[1], (D7)[2], (D7)[3], a0, a1, a2, a3, b0_7, b1_7); \
            } while (0)

            PCS_IMMA_ROW(0, d0, d1, d2, d3, d4, d5, d6, d7);
            PCS_IMMA_ROW(1, d1, d2, d3, d4, d5, d6, d7, d8);
            PCS_IMMA_ROW(2, d2, d3, d4, d5, d6, d7, d8, d9);
            PCS_IMMA_ROW(3, d3, d4, d5, d6, d7, d8, d9, d10);
            PCS_IMMA_ROW(4, d4, d5, d6, d7, d8, d9, d10, d11);
            PCS_IMMA_ROW(5, d5, d6, d7, d8, d9, d10, d11, d12);
            PCS_IMMA_ROW(6, d6, d7, d8, d9, d10, d11, d12, d13);
            PCS_IMMA_ROW(7, d7, d8, d9, d10, d11, d12, d13, d14);
            #undef PCS_IMMA_ROW
        }
        __syncthreads();
    }

    if (n_blk < n_blks) {
        const uint32_t c0 = n_blk * 8U + t_grp * 2U;
        const uint32_t c1 = c0 + 1U;
        const uint32_t r0 = m_base + g_id;
        const uint32_t r1 = r0 + 8U;
        const uint64_t exp_pow = base_exp + tile_start;
        const Fp sc0 = (c0 < q && exp_pow > 0ULL) ? d_xs[c0].pow(exp_pow) : Fp::one();
        const Fp sc1 = (c1 < q && exp_pow > 0ULL) ? d_xs[c1].pow(exp_pow) : Fp::one();

        if (r0 < cnt && c0 < q) {
            const Fp v0 = recombine_15diags_mod_p(
                d0[0], d1[0], d2[0], d3[0], d4[0], d5[0], d6[0], d7[0],
                d8[0], d9[0], d10[0], d11[0], d12[0], d13[0], d14[0]);
            partials_out[(static_cast<uint64_t>(r0) * num_tiles + tile) * q + c0] = v0 * sc0;
        }
        if (r0 < cnt && c1 < q) {
            const Fp v1 = recombine_15diags_mod_p(
                d0[1], d1[1], d2[1], d3[1], d4[1], d5[1], d6[1], d7[1],
                d8[1], d9[1], d10[1], d11[1], d12[1], d13[1], d14[1]);
            partials_out[(static_cast<uint64_t>(r0) * num_tiles + tile) * q + c1] = v1 * sc1;
        }
        if (r1 < cnt && c0 < q) {
            const Fp v2 = recombine_15diags_mod_p(
                d0[2], d1[2], d2[2], d3[2], d4[2], d5[2], d6[2], d7[2],
                d8[2], d9[2], d10[2], d11[2], d12[2], d13[2], d14[2]);
            partials_out[(static_cast<uint64_t>(r1) * num_tiles + tile) * q + c0] = v2 * sc0;
        }
        if (r1 < cnt && c1 < q) {
            const Fp v3 = recombine_15diags_mod_p(
                d0[3], d1[3], d2[3], d3[3], d4[3], d5[3], d6[3], d7[3],
                d8[3], d9[3], d10[3], d11[3], d12[3], d13[3], d14[3]);
            partials_out[(static_cast<uint64_t>(r1) * num_tiles + tile) * q + c1] = v3 * sc1;
        }
    }
#else
    (void)coeffs; (void)cnt; (void)len; (void)base_exp; (void)d_xs;
    (void)d_V_planes; (void)q; (void)n_blks; (void)num_tiles; (void)partials_out;
#endif
}

// ============================================================================
// Factored On-GPU Kronecker Equality RowDots & q_col Materialization Kernels
// ============================================================================

__global__ void tensor_row_dots_fp_kernel(const Fp* __restrict__ data,
                                          size_t row_stride,
                                          size_t col_offset,
                                          uint32_t log_lo,
                                          size_t n_hi,
                                          const ExtField* __restrict__ eq_lo,
                                          const ExtField* __restrict__ eq_hi,
                                          uint32_t tiles_per_row,
                                          ExtField* __restrict__ out_buf) {
    const uint32_t tile = blockIdx.x;
    const uint32_t r = blockIdx.y;
    const uint32_t n_lo = 1U << log_lo;
    const Fp* row_ptr = data + static_cast<size_t>(r) * row_stride + col_offset;

    ExtField local = ExtField::zero();
    if (threadIdx.x < n_lo) {
        detail::WideAcc a0{}, a1{}, a2{};
        for (size_t hi = tile; hi < n_hi; hi += tiles_per_row) {
            const uint64_t v = row_ptr[(hi << log_lo) + threadIdx.x].v;
            const ExtField eh = eq_hi[hi];
            a0.add_mul(eh.c0.v, v);
            a1.add_mul(eh.c1.v, v);
            a2.add_mul(eh.c2.v, v);
        }
        local = ExtField(Fp::from_raw_unchecked(a0.reduce_raw()),
                         Fp::from_raw_unchecked(a1.reduce_raw()),
                         Fp::from_raw_unchecked(a2.reduce_raw())) * eq_lo[threadIdx.x];
    }

    local = dev_warp_reduce_ext(local);
    __shared__ uint64_t s_warp[8 * 3];
    const uint32_t lane = threadIdx.x & 31U;
    const uint32_t warp = threadIdx.x >> 5U;
    if (lane == 0U) {
        s_warp[3U * warp + 0U] = local.c0.v;
        s_warp[3U * warp + 1U] = local.c1.v;
        s_warp[3U * warp + 2U] = local.c2.v;
    }
    __syncthreads();
    if (warp == 0U) {
        const uint32_t nwarps = blockDim.x >> 5U;
        ExtField v = (lane < nwarps)
                         ? ExtField(Fp::from_raw_unchecked(s_warp[3U * lane + 0U]),
                                    Fp::from_raw_unchecked(s_warp[3U * lane + 1U]),
                                    Fp::from_raw_unchecked(s_warp[3U * lane + 2U]))
                         : ExtField::zero();
        for (int off = 4; off > 0; off >>= 1) {
            v.c0 += Fp::from_raw_unchecked(__shfl_down_sync(0xFFFFFFFFU, v.c0.v, off));
            v.c1 += Fp::from_raw_unchecked(__shfl_down_sync(0xFFFFFFFFU, v.c1.v, off));
            v.c2 += Fp::from_raw_unchecked(__shfl_down_sync(0xFFFFFFFFU, v.c2.v, off));
        }
        if (lane == 0U) {
            out_buf[static_cast<size_t>(r) * tiles_per_row + tile] = v;
        }
    }
}

template <int kBatch>
struct BatchedEqPtrs {
    const ExtField* eq_lo[kBatch];
    const ExtField* eq_hi[kBatch];
    ExtField* out_buf[kBatch];
};

// Multi-query batched Kronecker RowDots kernel (Fp): loads each Fp element ONCE from HBM3 and
// contracts against kBatch queries sharing (col_offset, log_lo, n_hi) simultaneously (4x less HBM3 read BW!).
template <int kBatch>
__global__ void tensor_row_dots_fp_batched_kernel(const Fp* __restrict__ data,
                                                  size_t row_stride,
                                                  size_t col_offset,
                                                  uint32_t log_lo,
                                                  size_t n_hi,
                                                  BatchedEqPtrs<kBatch> ptrs,
                                                  uint32_t tiles_per_row) {
    const uint32_t tile = blockIdx.x;
    const uint32_t r = blockIdx.y;
    const uint32_t n_lo = 1U << log_lo;
    const Fp* row_ptr = data + static_cast<size_t>(r) * row_stride + col_offset;

    detail::WideAcc a0[kBatch]{};
    detail::WideAcc a1[kBatch]{};
    detail::WideAcc a2[kBatch]{};
    if (threadIdx.x < n_lo) {
        for (size_t hi = tile; hi < n_hi; hi += tiles_per_row) {
            const uint64_t v = row_ptr[(hi << log_lo) + threadIdx.x].v;
            #pragma unroll
            for (int b = 0; b < kBatch; ++b) {
                const ExtField eh = ptrs.eq_hi[b][hi];
                a0[b].add_mul(eh.c0.v, v);
                a1[b].add_mul(eh.c1.v, v);
                a2[b].add_mul(eh.c2.v, v);
            }
        }
    }

    __shared__ uint64_t s_warp[8 * 3];
    const uint32_t lane = threadIdx.x & 31U;
    const uint32_t warp = threadIdx.x >> 5U;
    const uint32_t nwarps = blockDim.x >> 5U;

    #pragma unroll
    for (int b = 0; b < kBatch; ++b) {
        ExtField local = ExtField::zero();
        if (threadIdx.x < n_lo) {
            local = ExtField(Fp::from_raw_unchecked(a0[b].reduce_raw()),
                             Fp::from_raw_unchecked(a1[b].reduce_raw()),
                             Fp::from_raw_unchecked(a2[b].reduce_raw())) * ptrs.eq_lo[b][threadIdx.x];
        }
        local = dev_warp_reduce_ext(local);
        if (lane == 0U) {
            s_warp[3U * warp + 0U] = local.c0.v;
            s_warp[3U * warp + 1U] = local.c1.v;
            s_warp[3U * warp + 2U] = local.c2.v;
        }
        __syncthreads();
        if (warp == 0U) {
            ExtField v = (lane < nwarps)
                             ? ExtField(Fp::from_raw_unchecked(s_warp[3U * lane + 0U]),
                                        Fp::from_raw_unchecked(s_warp[3U * lane + 1U]),
                                        Fp::from_raw_unchecked(s_warp[3U * lane + 2U]))
                             : ExtField::zero();
            for (int off = 4; off > 0; off >>= 1) {
                v.c0 += Fp::from_raw_unchecked(__shfl_down_sync(0xFFFFFFFFU, v.c0.v, off));
                v.c1 += Fp::from_raw_unchecked(__shfl_down_sync(0xFFFFFFFFU, v.c1.v, off));
                v.c2 += Fp::from_raw_unchecked(__shfl_down_sync(0xFFFFFFFFU, v.c2.v, off));
            }
            if (lane == 0U) {
                ptrs.out_buf[b][static_cast<size_t>(r) * tiles_per_row + tile] = v;
            }
        }
        __syncthreads();
    }
}

__global__ void tensor_row_dots_ext_kernel(const ExtField* __restrict__ data,
                                           size_t row_stride,
                                           size_t col_offset,
                                           uint32_t log_lo,
                                           size_t n_hi,
                                           const ExtField* __restrict__ eq_lo,
                                           const ExtField* __restrict__ eq_hi,
                                           uint32_t tiles_per_row,
                                           ExtField* __restrict__ out_buf) {
    const uint32_t tile = blockIdx.x;
    const uint32_t r = blockIdx.y;
    const uint32_t n_lo = 1U << log_lo;
    const ExtField* row_ptr = data + static_cast<size_t>(r) * row_stride + col_offset;

    ExtField local = ExtField::zero();
    if (threadIdx.x < n_lo) {
        for (size_t hi = tile; hi < n_hi; hi += tiles_per_row) {
            local += eq_hi[hi] * row_ptr[(hi << log_lo) + threadIdx.x];
        }
        local *= eq_lo[threadIdx.x];
    }

    local = dev_warp_reduce_ext(local);
    __shared__ uint64_t s_warp[8 * 3];
    const uint32_t lane = threadIdx.x & 31U;
    const uint32_t warp = threadIdx.x >> 5U;
    if (lane == 0U) {
        s_warp[3U * warp + 0U] = local.c0.v;
        s_warp[3U * warp + 1U] = local.c1.v;
        s_warp[3U * warp + 2U] = local.c2.v;
    }
    __syncthreads();
    if (warp == 0U) {
        const uint32_t nwarps = blockDim.x >> 5U;
        ExtField v = (lane < nwarps)
                         ? ExtField(Fp::from_raw_unchecked(s_warp[3U * lane + 0U]),
                                    Fp::from_raw_unchecked(s_warp[3U * lane + 1U]),
                                    Fp::from_raw_unchecked(s_warp[3U * lane + 2U]))
                         : ExtField::zero();
        for (int off = 4; off > 0; off >>= 1) {
            v.c0 += Fp::from_raw_unchecked(__shfl_down_sync(0xFFFFFFFFU, v.c0.v, off));
            v.c1 += Fp::from_raw_unchecked(__shfl_down_sync(0xFFFFFFFFU, v.c1.v, off));
            v.c2 += Fp::from_raw_unchecked(__shfl_down_sync(0xFFFFFFFFU, v.c2.v, off));
        }
        if (lane == 0U) {
            out_buf[static_cast<size_t>(r) * tiles_per_row + tile] = v;
        }
    }
}

__global__ void accum_folded_tensor_q_col_kernel(ExtField* __restrict__ d_q_col,
                                                 size_t col_offset,
                                                 uint32_t log_lo,
                                                 size_t total_len,
                                                 const ExtField* __restrict__ eq_lo,
                                                 const ExtField* __restrict__ eq_hi_scaled) {
    __shared__ ExtField s_eq_lo[1024];
    const uint32_t n_lo = 1U << log_lo;
    const uint32_t lo_mask = n_lo - 1U;
    for (uint32_t i = threadIdx.x; i < n_lo; i += blockDim.x) {
        s_eq_lo[i] = eq_lo[i];
    }
    __syncthreads();

    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t c = tid; c < total_len; c += stride) {
        const size_t hi = c >> log_lo;
        const uint32_t lo = static_cast<uint32_t>(c) & lo_mask;
        d_q_col[col_offset + c] += eq_hi_scaled[hi] * s_eq_lo[lo];
    }
}

__global__ void accum_dense_q_col_kernel(ExtField* __restrict__ d_q_col,
                                         const ExtField* __restrict__ d_src,
                                         size_t len,
                                         ExtField scale) {
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t c = tid; c < len; c += stride) {
        d_q_col[c] += scale * d_src[c];
    }
}

// ============================================================================
// GPU Code-Switch SumCheck, Masked OOD Pinning, Dot Product, AXPY & 16x Fold
// ============================================================================

__global__ void dot_ext_stage1_kernel(const ExtField* __restrict__ a,
                                      const ExtField* __restrict__ b,
                                      size_t len,
                                      ExtField* __restrict__ block_partials) {
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    ExtField local = ExtField::zero();
    for (size_t i = tid; i < len; i += stride) {
        local += a[i] * b[i];
    }
    local = dev_warp_reduce_ext(local);
    __shared__ uint64_t s_warp[8 * 3];
    const uint32_t lane = threadIdx.x & 31U;
    const uint32_t warp = threadIdx.x >> 5U;
    if (lane == 0U) {
        s_warp[3U * warp + 0U] = local.c0.v;
        s_warp[3U * warp + 1U] = local.c1.v;
        s_warp[3U * warp + 2U] = local.c2.v;
    }
    __syncthreads();
    if (warp == 0U) {
        const uint32_t nwarps = blockDim.x >> 5U;
        ExtField v = (lane < nwarps)
                         ? ExtField(Fp::from_raw_unchecked(s_warp[3U * lane + 0U]),
                                    Fp::from_raw_unchecked(s_warp[3U * lane + 1U]),
                                    Fp::from_raw_unchecked(s_warp[3U * lane + 2U]))
                         : ExtField::zero();
        for (int off = 4; off > 0; off >>= 1) {
            v.c0 += Fp::from_raw_unchecked(__shfl_down_sync(0xFFFFFFFFU, v.c0.v, off));
            v.c1 += Fp::from_raw_unchecked(__shfl_down_sync(0xFFFFFFFFU, v.c1.v, off));
            v.c2 += Fp::from_raw_unchecked(__shfl_down_sync(0xFFFFFFFFU, v.c2.v, off));
        }
        if (lane == 0U) {
            block_partials[blockIdx.x] = v;
        }
    }
}

__global__ void axpy_ext_kernel(const ExtField* __restrict__ b,
                                const ExtField* __restrict__ a,
                                ExtField lam,
                                size_t len,
                                ExtField* __restrict__ out) {
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = tid; i < len; i += stride) {
        out[i] = b[i] + lam * a[i];
    }
}

__global__ void axpy_inplace_ext_kernel(const ExtField* __restrict__ b,
                                        ExtField lam,
                                        size_t len,
                                        ExtField* __restrict__ a_inout) {
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = tid; i < len; i += stride) {
        a_inout[i] = b[i] + lam * a_inout[i];
    }
}

// Coalesced strided-Horner GPU multi-row evaluation of d_rows[0..cnt-1, 0..row_len-1] at z in E (0 B spills!).
template <typename T>
__global__ void eval_rows_at_ext_stage1_kernel(const T* __restrict__ d_rows,
                                               uint64_t row_len,
                                               uint64_t slice_len,
                                               uint64_t steps_per_block,
                                               uint32_t tiles_per_row,
                                               ExtField z256,
                                               const ExtField* __restrict__ d_z_pows_256,
                                               ExtField* __restrict__ block_partials) {
    const uint32_t tile = blockIdx.x;
    const uint32_t r = blockIdx.y;
    const uint64_t s0 = static_cast<uint64_t>(tile) * slice_len;
    const uint64_t s1 = (s0 + slice_len < row_len) ? (s0 + slice_len) : row_len;
    const uint32_t t = threadIdx.x;  // 0..255
    const T* row_ptr = d_rows + static_cast<size_t>(r) * static_cast<size_t>(row_len);

    ExtField acc = ExtField::zero();
    for (int64_t step = static_cast<int64_t>(steps_per_block) - 1; step >= 0; --step) {
        const uint64_t idx = s0 + (static_cast<uint64_t>(step) << 8U) + static_cast<uint64_t>(t);
        if constexpr (std::is_same_v<T, Fp>) {
            const Fp val = (idx < s1) ? row_ptr[idx] : Fp::zero();
            acc = acc * z256;
            acc.c0 += val;
        } else {
            const ExtField val = (idx < s1) ? row_ptr[idx] : ExtField::zero();
            acc = acc * z256 + val;
        }
    }
    ExtField local = acc * d_z_pows_256[t];
    local = dev_warp_reduce_ext(local);

    __shared__ uint64_t s_warp[8 * 3];
    const uint32_t lane = t & 31U;
    const uint32_t warp = t >> 5U;
    if (lane == 0U) {
        s_warp[3U * warp + 0U] = local.c0.v;
        s_warp[3U * warp + 1U] = local.c1.v;
        s_warp[3U * warp + 2U] = local.c2.v;
    }
    __syncthreads();
    if (warp == 0U) {
        ExtField v = (lane < 8U)
                         ? ExtField(Fp::from_raw_unchecked(s_warp[3U * lane + 0U]),
                                    Fp::from_raw_unchecked(s_warp[3U * lane + 1U]),
                                    Fp::from_raw_unchecked(s_warp[3U * lane + 2U]))
                         : ExtField::zero();
        for (int off = 4; off > 0; off >>= 1) {
            v.c0 += Fp::from_raw_unchecked(__shfl_down_sync(0xFFFFFFFFU, v.c0.v, off));
            v.c1 += Fp::from_raw_unchecked(__shfl_down_sync(0xFFFFFFFFU, v.c1.v, off));
            v.c2 += Fp::from_raw_unchecked(__shfl_down_sync(0xFFFFFFFFU, v.c2.v, off));
        }
        if (lane == 0U) {
            block_partials[static_cast<size_t>(r) * tiles_per_row + tile] = v;
        }
    }
}

// Coalesced strided-Horner GPU univariate evaluation of d_u[0..len-1] at z_ood in E (0 B spills!).
__global__ void eval_univariate_ext_stage1_kernel(const ExtField* __restrict__ d_u,
                                                  uint64_t len,
                                                  uint64_t slice_len,
                                                  uint64_t steps_per_block,
                                                  ExtField z256,
                                                  const ExtField* __restrict__ d_z_pows_256,
                                                  ExtField* __restrict__ block_partials) {
    const uint64_t s0 = static_cast<uint64_t>(blockIdx.x) * slice_len;
    const uint64_t s1 = (s0 + slice_len < len) ? (s0 + slice_len) : len;
    const uint32_t t = threadIdx.x;  // 0..255

    ExtField acc = ExtField::zero();
    for (int64_t step = static_cast<int64_t>(steps_per_block) - 1; step >= 0; --step) {
        const uint64_t idx = s0 + (static_cast<uint64_t>(step) << 8U) + static_cast<uint64_t>(t);
        const ExtField u_val = (idx < s1) ? d_u[idx] : ExtField::zero();
        acc = acc * z256 + u_val;
    }
    ExtField local = acc * d_z_pows_256[t];
    local = dev_warp_reduce_ext(local);

    __shared__ uint64_t s_warp[8 * 3];
    const uint32_t lane = t & 31U;
    const uint32_t warp = t >> 5U;
    if (lane == 0U) {
        s_warp[3U * warp + 0U] = local.c0.v;
        s_warp[3U * warp + 1U] = local.c1.v;
        s_warp[3U * warp + 2U] = local.c2.v;
    }
    __syncthreads();
    if (warp == 0U) {
        ExtField v = (lane < 8U)
                         ? ExtField(Fp::from_raw_unchecked(s_warp[3U * lane + 0U]),
                                    Fp::from_raw_unchecked(s_warp[3U * lane + 1U]),
                                    Fp::from_raw_unchecked(s_warp[3U * lane + 2U]))
                         : ExtField::zero();
        for (int off = 4; off > 0; off >>= 1) {
            v.c0 += Fp::from_raw_unchecked(__shfl_down_sync(0xFFFFFFFFU, v.c0.v, off));
            v.c1 += Fp::from_raw_unchecked(__shfl_down_sync(0xFFFFFFFFU, v.c1.v, off));
            v.c2 += Fp::from_raw_unchecked(__shfl_down_sync(0xFFFFFFFFU, v.c2.v, off));
        }
        if (lane == 0U) {
            block_partials[blockIdx.x] = v;
        }
    }
}

// In-place geometric OOD folding: d_q[c] += d_z_hi[c >> 10] * s_z_lo[c & 1023] (0 B spills!).
__global__ void add_geom_powers_ext_kernel(ExtField* __restrict__ d_q,
                                           uint64_t len,
                                           const ExtField* __restrict__ d_z_lo,
                                           const ExtField* __restrict__ d_z_hi) {
    __shared__ ExtField s_z_lo[1024];
    for (uint32_t i = threadIdx.x; i < 1024U; i += blockDim.x) {
        s_z_lo[i] = d_z_lo[i];
    }
    __syncthreads();

    const uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t c = tid; c < len; c += stride) {
        d_q[c] += d_z_hi[c >> 10U] * s_z_lo[static_cast<uint32_t>(c) & 1023U];
    }
}

// Coalesced SMEM-tiled stride-F deinterleave for (u_cur, q_cur):
//   u_mat[s * k_next + c] = u_cur[c * F + s], q_rows[s * k_next + c] = q_cur[c * F + s]
__global__ void cs_deinterleave_uq_tiled16_kernel(const ExtField* __restrict__ u_cur,
                                                  const ExtField* __restrict__ q_cur,
                                                  size_t k_next,
                                                  uint32_t log_f,
                                                  ExtField* __restrict__ u_mat,
                                                  ExtField* __restrict__ q_rows) {
    __shared__ ExtField s_tile[16][17];
    const uint32_t F = 1U << log_f;
    const uint32_t f_mask = F - 1U;
    const uint32_t tile_elems = 16U * F;
    const size_t num_tiles = k_next >> 4U;

    for (size_t tile = blockIdx.x; tile < num_tiles; tile += gridDim.x) {
        const size_t c_base = tile << 4U;
        const size_t in_base = c_base << log_f;

        if (threadIdx.x < tile_elems) {
            const uint32_t c_loc = threadIdx.x >> log_f;
            const uint32_t s = threadIdx.x & f_mask;
            s_tile[c_loc][s] = u_cur[in_base + threadIdx.x];
        }
        __syncthreads();
        if (threadIdx.x < tile_elems) {
            const uint32_t s = threadIdx.x >> 4U;
            const uint32_t c_loc = threadIdx.x & 15U;
            u_mat[static_cast<size_t>(s) * k_next + c_base + c_loc] = s_tile[c_loc][s];
        }
        __syncthreads();

        if (threadIdx.x < tile_elems) {
            const uint32_t c_loc = threadIdx.x >> log_f;
            const uint32_t s = threadIdx.x & f_mask;
            s_tile[c_loc][s] = q_cur[in_base + threadIdx.x];
        }
        __syncthreads();
        if (threadIdx.x < tile_elems) {
            const uint32_t s = threadIdx.x >> 4U;
            const uint32_t c_loc = threadIdx.x & 15U;
            q_rows[static_cast<size_t>(s) * k_next + c_base + c_loc] = s_tile[c_loc][s];
        }
        __syncthreads();
    }
}

__global__ void cs_deinterleave_uq_generic_kernel(const ExtField* __restrict__ u_cur,
                                                  const ExtField* __restrict__ q_cur,
                                                  size_t k_next,
                                                  uint32_t F,
                                                  ExtField* __restrict__ u_mat,
                                                  ExtField* __restrict__ q_rows) {
    const size_t total = static_cast<size_t>(F) * k_next;
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t idx = tid; idx < total; idx += stride) {
        const size_t s = idx / k_next;
        const size_t c = idx - s * k_next;
        const size_t src = c * F + s;
        u_mat[idx] = u_cur[src];
        q_rows[idx] = q_cur[src];
    }
}

__global__ void cs_fold_sc_evals_kernel(const ExtField* __restrict__ u_rows,
                                        const ExtField* __restrict__ q_rows,
                                        uint32_t half_rows,
                                        size_t k_next,
                                        ExtField* __restrict__ partials_h012) {
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;

    ExtField h0 = ExtField::zero();
    ExtField h1 = ExtField::zero();
    ExtField h2 = ExtField::zero();
    for (size_t c = tid; c < k_next; c += stride) {
        for (uint32_t idx = 0U; idx < half_rows; ++idx) {
            const size_t o0 = static_cast<size_t>(2U * idx) * k_next + c;
            const size_t o1 = static_cast<size_t>(2U * idx + 1U) * k_next + c;
            const ExtField u0 = u_rows[o0];
            const ExtField u1 = u_rows[o1];
            const ExtField q0 = q_rows[o0];
            const ExtField q1 = q_rows[o1];
            h0 += u0 * q0;
            h1 += u1 * q1;
            const ExtField u2 = (u1 + u1) - u0;
            const ExtField q2 = (q1 + q1) - q0;
            h2 += u2 * q2;
        }
    }

    h0 = dev_warp_reduce_ext(h0);
    h1 = dev_warp_reduce_ext(h1);
    h2 = dev_warp_reduce_ext(h2);

    __shared__ uint64_t s_warp[8 * 9];
    const uint32_t lane = threadIdx.x & 31U;
    const uint32_t warp = threadIdx.x >> 5U;
    if (lane == 0U) {
        s_warp[9U * warp + 0U] = h0.c0.v; s_warp[9U * warp + 1U] = h0.c1.v; s_warp[9U * warp + 2U] = h0.c2.v;
        s_warp[9U * warp + 3U] = h1.c0.v; s_warp[9U * warp + 4U] = h1.c1.v; s_warp[9U * warp + 5U] = h1.c2.v;
        s_warp[9U * warp + 6U] = h2.c0.v; s_warp[9U * warp + 7U] = h2.c1.v; s_warp[9U * warp + 8U] = h2.c2.v;
    }
    __syncthreads();
    if (warp == 0U) {
        const uint32_t nwarps = blockDim.x >> 5U;
        ExtField v0 = (lane < nwarps)
                          ? ExtField(Fp::from_raw_unchecked(s_warp[9U * lane + 0U]),
                                     Fp::from_raw_unchecked(s_warp[9U * lane + 1U]),
                                     Fp::from_raw_unchecked(s_warp[9U * lane + 2U]))
                          : ExtField::zero();
        ExtField v1 = (lane < nwarps)
                          ? ExtField(Fp::from_raw_unchecked(s_warp[9U * lane + 3U]),
                                     Fp::from_raw_unchecked(s_warp[9U * lane + 4U]),
                                     Fp::from_raw_unchecked(s_warp[9U * lane + 5U]))
                          : ExtField::zero();
        ExtField v2 = (lane < nwarps)
                          ? ExtField(Fp::from_raw_unchecked(s_warp[9U * lane + 6U]),
                                     Fp::from_raw_unchecked(s_warp[9U * lane + 7U]),
                                     Fp::from_raw_unchecked(s_warp[9U * lane + 8U]))
                          : ExtField::zero();
        for (int off = 4; off > 0; off >>= 1) {
            v0.c0 += Fp::from_raw_unchecked(__shfl_down_sync(0xFFFFFFFFU, v0.c0.v, off));
            v0.c1 += Fp::from_raw_unchecked(__shfl_down_sync(0xFFFFFFFFU, v0.c1.v, off));
            v0.c2 += Fp::from_raw_unchecked(__shfl_down_sync(0xFFFFFFFFU, v0.c2.v, off));
            v1.c0 += Fp::from_raw_unchecked(__shfl_down_sync(0xFFFFFFFFU, v1.c0.v, off));
            v1.c1 += Fp::from_raw_unchecked(__shfl_down_sync(0xFFFFFFFFU, v1.c1.v, off));
            v1.c2 += Fp::from_raw_unchecked(__shfl_down_sync(0xFFFFFFFFU, v1.c2.v, off));
            v2.c0 += Fp::from_raw_unchecked(__shfl_down_sync(0xFFFFFFFFU, v2.c0.v, off));
            v2.c1 += Fp::from_raw_unchecked(__shfl_down_sync(0xFFFFFFFFU, v2.c1.v, off));
            v2.c2 += Fp::from_raw_unchecked(__shfl_down_sync(0xFFFFFFFFU, v2.c2.v, off));
        }
        if (lane == 0U) {
            partials_h012[static_cast<size_t>(blockIdx.x) * 3ULL + 0ULL] = v0;
            partials_h012[static_cast<size_t>(blockIdx.x) * 3ULL + 1ULL] = v1;
            partials_h012[static_cast<size_t>(blockIdx.x) * 3ULL + 2ULL] = v2;
        }
    }
}

__global__ void cs_fold_rows_kernel(const ExtField* __restrict__ u_src,
                                    const ExtField* __restrict__ q_src,
                                    uint32_t half_rows,
                                    size_t k_next,
                                    ExtField gb,
                                    ExtField* __restrict__ u_dst,
                                    ExtField* __restrict__ q_dst) {
    const size_t total = static_cast<size_t>(half_rows) * k_next;
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t flat = tid; flat < total; flat += stride) {
        const size_t idx = flat / k_next;
        const size_t c = flat - idx * k_next;
        const size_t o0 = (2ULL * idx) * k_next + c;
        const size_t o1 = (2ULL * idx + 1ULL) * k_next + c;
        const ExtField u0 = u_src[o0];
        const ExtField u1 = u_src[o1];
        const ExtField q0 = q_src[o0];
        const ExtField q1 = q_src[o1];
        u_dst[flat] = u0 + gb * (u1 - u0);
        q_dst[flat] = q0 + gb * (q1 - q0);
    }
}

ExtField dev_dot_ext(const ExtField* d_a, const ExtField* d_b, size_t len) {
    if (len == 0) return ExtField::zero();
    const uint32_t grid = static_cast<uint32_t>(std::min<size_t>((len + 255ULL) / 256ULL, 1024ULL));
    DeviceBuf<ExtField> d_part(grid, "malloc dev_dot_ext partials");
    dot_ext_stage1_kernel<<<grid, 256>>>(d_a, d_b, len, d_part.get());
    check_cuda(cudaGetLastError(), "dot_ext_stage1_kernel");
    std::vector<ExtField> h_part(grid);
    check_cuda(cudaMemcpy(h_part.data(), d_part.get(), grid * sizeof(ExtField), cudaMemcpyDeviceToHost),
               "D2H dev_dot_ext partials");
    ExtField acc = ExtField::zero();
    for (const auto& p : h_part) acc += p;
    return acc;
}

void launch_blake3_merkle_levels_pcs(uint32_t* d_tree_words, uint64_t n_code) {
    size_t level = static_cast<size_t>(n_code >> 1U);
    while (level >= 256ULL) {
        const int grid = static_cast<int>(level / 256ULL);
        merkle_fused5_pcs_kernel<<<grid, 256>>>(d_tree_words, level);
        check_cuda(cudaGetLastError(), "merkle_fused5_pcs_kernel launch");
        level >>= 5U;
    }
    if (level >= 1ULL) {
        merkle_top_fused_pcs_kernel<<<1, static_cast<int>(level)>>>(d_tree_words, level);
        check_cuda(cudaGetLastError(), "merkle_top_fused_pcs_kernel launch");
    }
}

// Build binary BLAKE3-256 Merkle tree in-place on device `d_tree` of size 2 * n_code * 32 bytes
// where leaves [0..n_code-1] are already written at `d_tree + n_code * 32`.
Digest256 build_merkle_inplace_device(uint8_t* d_tree, uint64_t n_code) {
    ARCHZKP_CHECK(n_code >= 1ULL && is_pow2_u64(n_code));
    check_cuda(cudaMemset(d_tree, 0, 32ULL), "memset merkle node 0");
    if (n_code > 1ULL) {
        launch_blake3_merkle_levels_pcs(reinterpret_cast<uint32_t*>(d_tree), n_code);
        check_cuda(cudaDeviceSynchronize(), "sync build_merkle_inplace_device");
    }
    Digest256 root{};
    check_cuda(cudaMemcpy(root.data(), d_tree + 32ULL, 32ULL, cudaMemcpyDeviceToHost), "D2H merkle root");
    return root;
}

// Tiled fused-5-level GPU BLAKE3 Merkle builder when leaves are already stored in `tree_nodes_out[n_code .. 2*n_code)`.
Digest256 build_merkle_tiled_in_host_heap(std::span<Digest256> tree_nodes_out, uint64_t n_code) {
    ARCHZKP_CHECK(n_code >= 1ULL && is_pow2_u64(n_code));
    ARCHZKP_CHECK(tree_nodes_out.size() == 2ULL * n_code);
    tree_nodes_out[0] = Digest256{};
    if (n_code == 1ULL) {
        return tree_nodes_out[1];
    }

    size_t eff_max_sub = static_cast<size_t>(std::min<uint64_t>(n_code, 1ULL << 25));
    const size_t free_vram = cuda_query_free_vram_bytes();
    while (eff_max_sub > 2 && (2ULL * eff_max_sub * 32ULL) > (free_vram / 2ULL)) {
        eff_max_sub >>= 1U;
    }

    DeviceBuf<uint8_t> d_sub(2ULL * eff_max_sub * 32ULL, "malloc tiled merkle d_sub");
    std::vector<Digest256> h_sub_internal;
    if (n_code > eff_max_sub) {
        h_sub_internal.resize(eff_max_sub);
    }

    uint64_t cur_n = n_code;
    while (cur_n > 1ULL) {
        if (cur_n <= eff_max_sub) {
            h2d_fast(d_sub.get() + cur_n * 32ULL, tree_nodes_out.data() + cur_n,
                     static_cast<size_t>(cur_n) * 32ULL, "H2D merkle top");
            launch_blake3_merkle_levels_pcs(reinterpret_cast<uint32_t*>(d_sub.get()), cur_n);
            check_cuda(cudaDeviceSynchronize(), "sync merkle top");
            d2h_fast(tree_nodes_out.data() + 1, d_sub.get() + 32ULL,
                     static_cast<size_t>(cur_n - 1ULL) * 32ULL, "D2H merkle top");
            break;
        }
        const uint64_t num_subs = cur_n / static_cast<uint64_t>(eff_max_sub);
        for (uint64_t s = 0ULL; s < num_subs; ++s) {
            h2d_fast(d_sub.get() + static_cast<uint64_t>(eff_max_sub) * 32ULL,
                     tree_nodes_out.data() + static_cast<size_t>(cur_n + s * eff_max_sub),
                     eff_max_sub * 32ULL, "H2D merkle sub");
            launch_blake3_merkle_levels_pcs(reinterpret_cast<uint32_t*>(d_sub.get()), eff_max_sub);
            check_cuda(cudaDeviceSynchronize(), "sync merkle sub");
            d2h_fast(h_sub_internal.data() + 1, d_sub.get() + 32ULL,
                     (eff_max_sub - 1ULL) * 32ULL, "D2H merkle sub");
            uint64_t sub_lv = static_cast<uint64_t>(eff_max_sub) >> 1U;
            uint64_t out_lv = cur_n >> 1U;
            while (sub_lv >= 1ULL) {
                std::memcpy(tree_nodes_out.data() + static_cast<size_t>(out_lv + s * sub_lv),
                            h_sub_internal.data() + static_cast<size_t>(sub_lv),
                            static_cast<size_t>(sub_lv) * 32ULL);
                if (sub_lv == 1ULL) break;
                sub_lv >>= 1U;
                out_lv >>= 1U;
            }
        }
        cur_n = num_subs;
    }
    return tree_nodes_out[1];
}

struct CommitChunkPlan {
    uint64_t row_start = 0;
    uint64_t chunk_rows = 0;
    bool is_first = false;
    bool is_last = false;
};

std::vector<CommitChunkPlan> plan_commit_chunks(uint64_t m_rows,
                                                uint64_t max_rows,
                                                bool is_ext,
                                                bool has_periodic_mask) {
    ARCHZKP_CHECK(m_rows >= 1ULL && max_rows >= 8ULL && (max_rows % 8ULL) == 0ULL);
    const uint64_t first_align =
        !is_ext ? (has_periodic_mask ? 5ULL : 8ULL) : (has_periodic_mask ? 7ULL : 8ULL);
    std::vector<CommitChunkPlan> chunks;
    if (m_rows <= max_rows) {
        chunks.push_back(CommitChunkPlan{0ULL, m_rows, true, true});
        return chunks;
    }
    uint64_t c0 = first_align;
    while (c0 + 8ULL <= max_rows && c0 + 8ULL < m_rows) {
        c0 += 8ULL;
    }
    chunks.push_back(CommitChunkPlan{0ULL, c0, true, false});
    uint64_t r = c0;
    while (r < m_rows) {
        const uint64_t rem = m_rows - r;
        if (rem <= max_rows) {
            chunks.push_back(CommitChunkPlan{r, rem, false, true});
            break;
        }
        chunks.push_back(CommitChunkPlan{r, max_rows, false, false});
        r += max_rows;
    }
    return chunks;
}

// Process-lifetime singleton enforcing optional single-H100 (79.0 GiB) physical reservation
// and/or soft ARCHZKP_VRAM_CAP_MIB ceiling across all CUDA subsystems.
struct VramEnvelopeState {
    std::once_flag init_once;
    void* reserve_ptr = nullptr;      // Intentionally process-lifetime leaked (no cudaFree at exit)
    size_t reserved_bytes = 0ULL;
    uint64_t cap_bytes = 0ULL;        // Optional ARCHZKP_VRAM_CAP_MIB << 20
    size_t baseline_free_bytes = 0ULL;
};

VramEnvelopeState& vram_envelope() {
    static VramEnvelopeState* g_env = new VramEnvelopeState();
    return *g_env;
}

}  // namespace

void cuda_ensure_vram_envelope() noexcept {
    auto& env = vram_envelope();
    std::call_once(env.init_once, [&]() noexcept {
        size_t free_b = 0;
        size_t total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
            (void)cudaGetLastError();
            return;
        }
        if (const char* res_env = std::getenv("ARCHZKP_RESERVE_H100_80G");
            res_env != nullptr && res_env[0] != '\0' && res_env[0] != '0') {
            constexpr uint64_t kLargeGpuThresh = 85ULL << 30;
            constexpr uint64_t kH100Ceiling = 79ULL << 30;
            if (static_cast<uint64_t>(total_b) > kLargeGpuThresh) {
                const size_t reserve_bytes = static_cast<size_t>(static_cast<uint64_t>(total_b) - kH100Ceiling);
                if (free_b > reserve_bytes + (256ULL << 20)) {
                    void* p = nullptr;
                    if (cudaMalloc(&p, reserve_bytes) == cudaSuccess) {
                        env.reserve_ptr = p;
                        env.reserved_bytes = reserve_bytes;
                    } else {
                        (void)cudaGetLastError();
                    }
                }
            }
        }
        if (const char* cap_env = std::getenv("ARCHZKP_VRAM_CAP_MIB");
            cap_env != nullptr && cap_env[0] != '\0') {
            char* endp = nullptr;
            const unsigned long long mib = std::strtoull(cap_env, &endp, 10);
            if (endp != cap_env && mib > 0ULL && mib <= (1ULL << 30)) {
                env.cap_bytes = static_cast<uint64_t>(mib) << 20;
            }
        }
        size_t post_free = 0;
        size_t post_total = 0;
        if (cudaMemGetInfo(&post_free, &post_total) == cudaSuccess) {
            env.baseline_free_bytes = post_free;
        } else {
            (void)cudaGetLastError();
            env.baseline_free_bytes = free_b;
        }
    });
}

size_t cuda_query_free_vram_bytes_with_reclaim(size_t reclaimable_bytes) noexcept {
    cuda_ensure_vram_envelope();
    size_t free_bytes = 0;
    size_t total_bytes = 0;
    if (cudaMemGetInfo(&free_bytes, &total_bytes) != cudaSuccess) {
        (void)cudaGetLastError();
        return 0;
    }
    const uint64_t eff_phys_free =
        static_cast<uint64_t>(free_bytes) + static_cast<uint64_t>(reclaimable_bytes);
    const auto& env = vram_envelope();
    if (env.cap_bytes > 0ULL) {
        const uint64_t used_since_init =
            (env.baseline_free_bytes > free_bytes)
                ? static_cast<uint64_t>(env.baseline_free_bytes - free_bytes)
                : 0ULL;
        const uint64_t adj_used =
            (used_since_init > static_cast<uint64_t>(reclaimable_bytes))
                ? (used_since_init - static_cast<uint64_t>(reclaimable_bytes))
                : 0ULL;
        const uint64_t capped_free = (env.cap_bytes > adj_used) ? (env.cap_bytes - adj_used) : 0ULL;
        return static_cast<size_t>(std::min<uint64_t>(eff_phys_free, capped_free));
    }
    return static_cast<size_t>(eff_phys_free);
}

size_t cuda_query_free_vram_bytes() noexcept {
    return cuda_query_free_vram_bytes_with_reclaim(0ULL);
}

CudaMasterLeafHasher::CudaMasterLeafHasher(uint64_t max_col_stripe)
    : max_col_stripe_(max_col_stripe > 0ULL ? max_col_stripe : kMaxColStripe) {}

CudaMasterLeafHasher::~CudaMasterLeafHasher() {
    if (d_state_cv_ != nullptr) {
        (void)cudaFree(d_state_cv_);
        d_state_cv_ = nullptr;
    }
}

void CudaMasterLeafHasher::hash_chunk_fp(const JointMatrixLayout& layout,
                                         uint64_t chunk_rows,
                                         bool is_first,
                                         bool is_last,
                                         std::span<const Fp> chunk_cw_row_major,
                                         std::span<const ExtField> periodic_mask_cw,
                                         std::span<const Salt128> salts,
                                         std::span<Digest256> leaves_out) {
    const uint64_t n_code = layout.n_code;
    if (n_code == 0ULL) return;
    ARCHZKP_CHECK(chunk_rows > 0ULL && chunk_rows <= layout.m_rows);
    ARCHZKP_CHECK(chunk_cw_row_major.size() == static_cast<size_t>(chunk_rows) * static_cast<size_t>(n_code));

    const uint64_t total_leaf_bytes =
        (layout.has_periodic_mask ? 88ULL : 64ULL) + layout.m_rows * 8ULL;
    const bool multi_chunk_leaf = (total_leaf_bytes > 1024ULL);
    const uint32_t req_slots = compute_blake3_state_slots(total_leaf_bytes);
    ARCHZKP_CHECK(req_slots <= kMaxB3StackDepth + 1U);

    const uint64_t max_cw_stripe_bytes =
        dynamic_gpu_chunk_bytes(1ULL << 30, 2ULL << 30, 12ULL << 30);
    const uint64_t max_cw_cols = std::max<uint64_t>(1ULL, max_cw_stripe_bytes / (chunk_rows * sizeof(Fp)));
    const uint64_t eff_stripe = std::min<uint64_t>({n_code, max_col_stripe_, max_cw_cols});

    if (is_first) {
        ARCHZKP_CHECK(salts.size() == n_code);
        if (layout.has_periodic_mask) {
            ARCHZKP_CHECK(periodic_mask_cw.size() == layout.n_zk_code);
        }
        bytes_hashed_ = 0ULL;
        n_code_ = n_code;
        state_slots_ = req_slots;
        const bool caller_capped_stripe = (max_col_stripe_ < kMaxColStripe);
        const size_t free_vram = cuda_query_free_vram_bytes();
        const uint64_t full_state_bytes = n_code * static_cast<uint64_t>(state_slots_) * 32ULL;
        const bool fit_state_on_gpu =
            !caller_capped_stripe &&
            (free_vram > (4ULL << 30)) &&
            (full_state_bytes <= static_cast<uint64_t>(free_vram) - (4ULL << 30));
        use_host_state_ = (!is_last) && (n_code > max_col_stripe_) && !fit_state_on_gpu;
        if (d_state_cv_ != nullptr) {
            (void)cudaFree(d_state_cv_);
            d_state_cv_ = nullptr;
            d_state_cols_ = 0;
        }
        host_state_cv_.clear();
        if (!is_last) {
            if (use_host_state_) {
                host_state_cv_.resize(static_cast<size_t>(state_slots_) * static_cast<size_t>(n_code) * 8ULL);
                d_state_cols_ = eff_stripe;
            } else {
                d_state_cols_ = n_code;
            }
            check_cuda(cudaMalloc(&d_state_cv_,
                                  static_cast<size_t>(state_slots_) * static_cast<size_t>(d_state_cols_) * 8ULL * sizeof(uint32_t)),
                       "malloc d_state_cv_fp");
        }
    } else {
        ARCHZKP_CHECK(n_code_ == n_code && state_slots_ == req_slots);
        if (use_host_state_) {
            ARCHZKP_CHECK(host_state_cv_.size() == static_cast<size_t>(state_slots_) * static_cast<size_t>(n_code) * 8ULL);
            if (d_state_cols_ < eff_stripe) {
                if (d_state_cv_ != nullptr) {
                    (void)cudaFree(d_state_cv_);
                    d_state_cv_ = nullptr;
                }
                d_state_cols_ = eff_stripe;
                check_cuda(cudaMalloc(&d_state_cv_,
                                      static_cast<size_t>(state_slots_) * static_cast<size_t>(d_state_cols_) * 8ULL * sizeof(uint32_t)),
                           "realloc d_state_cv_fp");
            }
        } else {
            ARCHZKP_CHECK(d_state_cv_ != nullptr && d_state_cols_ == n_code);
        }
    }
    if (is_last) {
        ARCHZKP_CHECK(leaves_out.size() == n_code);
    }
    const uint64_t chunk_bytes =
        (is_first ? (layout.has_periodic_mask ? 88ULL : 64ULL) : 0ULL) + chunk_rows * 8ULL;
    if (!is_last) {
        ARCHZKP_CHECK(((bytes_hashed_ + chunk_bytes) % 64ULL) == 0ULL);
    }

    const uint32_t in_block_in_chunk = is_first ? 0U : static_cast<uint32_t>((bytes_hashed_ >> 6U) & 15ULL);
    const uint32_t in_stack_len = is_first ? 0U : host_popcount_u64(bytes_hashed_ >> 10U);
    const uint64_t next_bytes = bytes_hashed_ + chunk_bytes;
    const uint32_t out_block_in_chunk = static_cast<uint32_t>((next_bytes >> 6U) & 15ULL);
    const uint32_t out_stack_len = host_popcount_u64(next_bytes >> 10U);

    const bool pmask_is_striped = is_first && layout.has_periodic_mask && (layout.n_zk_code > max_col_stripe_);
    DeviceBuf<Fp> d_cw(static_cast<size_t>(chunk_rows) * static_cast<size_t>(eff_stripe), "malloc stripe d_cw_fp");
    DeviceBuf<ExtField> d_pm(
        (is_first && layout.has_periodic_mask)
            ? static_cast<size_t>(pmask_is_striped ? eff_stripe : layout.n_zk_code)
            : 0,
        "malloc stripe d_pm_fp");
    if (is_first && layout.has_periodic_mask && !pmask_is_striped) {
        check_cuda(cudaMemcpy(d_pm.get(), periodic_mask_cw.data(),
                              periodic_mask_cw.size() * sizeof(ExtField), cudaMemcpyHostToDevice),
                   "memcpy d_pm_fp");
    }
    DeviceBuf<uint8_t> d_salts(is_first ? static_cast<size_t>(eff_stripe) * 16ULL : 0, "malloc stripe d_salts_fp");
    DeviceBuf<uint8_t> d_leaves(is_last ? static_cast<size_t>(eff_stripe) * 32ULL : 0, "malloc stripe d_leaves_fp");

    std::vector<ExtField> h_pm_stripe;
    if (pmask_is_striped) {
        h_pm_stripe.resize(static_cast<size_t>(eff_stripe));
    }

    const uint32_t flags = (layout.is_ext ? 1U : 0U) | (layout.has_periodic_mask ? 2U : 0U);
    const uint64_t zk_mask = layout.has_periodic_mask ? (layout.n_zk_code - 1ULL) : 0ULL;
    const uint32_t blk_threads = multi_chunk_leaf ? 64U : 256U;
    const dim3 block(blk_threads);

    for (uint64_t col_off = 0ULL; col_off < n_code; col_off += eff_stripe) {
        const uint64_t col_cnt = std::min<uint64_t>(eff_stripe, n_code - col_off);
        if (col_cnt == n_code) {
            check_cuda(cudaMemcpy(d_cw.get(), chunk_cw_row_major.data(),
                                  static_cast<size_t>(chunk_rows) * static_cast<size_t>(col_cnt) * sizeof(Fp),
                                  cudaMemcpyHostToDevice),
                       "memcpy stripe d_cw_fp");
        } else {
            check_cuda(cudaMemcpy2D(d_cw.get(),
                                    static_cast<size_t>(col_cnt) * sizeof(Fp),
                                    chunk_cw_row_major.data() + static_cast<size_t>(col_off),
                                    static_cast<size_t>(n_code) * sizeof(Fp),
                                    static_cast<size_t>(col_cnt) * sizeof(Fp),
                                    static_cast<size_t>(chunk_rows),
                                    cudaMemcpyHostToDevice),
                       "memcpy2d stripe d_cw_fp");
        }

        if (is_first) {
            check_cuda(cudaMemcpy(d_salts.get(), salts.data() + static_cast<size_t>(col_off),
                                  static_cast<size_t>(col_cnt) * 16ULL, cudaMemcpyHostToDevice),
                       "memcpy stripe d_salts_fp");
            if (pmask_is_striped) {
                for (uint64_t c = 0; c < col_cnt; ++c) {
                    h_pm_stripe[static_cast<size_t>(c)] =
                        periodic_mask_cw[static_cast<size_t>((col_off + c) & zk_mask)];
                }
                check_cuda(cudaMemcpy(d_pm.get(), h_pm_stripe.data(),
                                      static_cast<size_t>(col_cnt) * sizeof(ExtField), cudaMemcpyHostToDevice),
                           "memcpy stripe d_pm_fp");
            }
        } else if (use_host_state_) {
            if (in_block_in_chunk > 0U) {
                check_cuda(cudaMemcpy(d_state_cv_,
                                      host_state_cv_.data() + static_cast<size_t>(col_off) * 8ULL,
                                      static_cast<size_t>(col_cnt) * 8ULL * sizeof(uint32_t),
                                      cudaMemcpyHostToDevice),
                           "memcpy stripe state_cv slot0 H2D fp");
            }
            for (uint32_t s = 0U; s < in_stack_len; ++s) {
                const uint64_t slot = static_cast<uint64_t>(s + 1U);
                check_cuda(cudaMemcpy(d_state_cv_ + (slot * d_state_cols_) * 8ULL,
                                      host_state_cv_.data() + (slot * n_code + col_off) * 8ULL,
                                      static_cast<size_t>(col_cnt) * 8ULL * sizeof(uint32_t),
                                      cudaMemcpyHostToDevice),
                           "memcpy stripe state_cv stack H2D fp");
            }
        }

        const dim3 grid(static_cast<unsigned>((col_cnt + blk_threads - 1ULL) / blk_threads));
        if (multi_chunk_leaf) {
            hash_master_leaves_chunk_fp_kernel<true><<<grid, block>>>(
                layout.tree_id, flags, layout.m_rows, layout.k_msg, n_code,
                col_off, col_cnt, col_cnt, use_host_state_, d_state_cols_, pmask_is_striped,
                zk_mask, layout.has_periodic_mask, chunk_rows, is_first, is_last, bytes_hashed_,
                d_cw.get(), d_pm.get(), d_salts.get(), d_state_cv_, d_leaves.get());
        } else {
            hash_master_leaves_chunk_fp_kernel<false><<<grid, block>>>(
                layout.tree_id, flags, layout.m_rows, layout.k_msg, n_code,
                col_off, col_cnt, col_cnt, use_host_state_, d_state_cols_, pmask_is_striped,
                zk_mask, layout.has_periodic_mask, chunk_rows, is_first, is_last, bytes_hashed_,
                d_cw.get(), d_pm.get(), d_salts.get(), d_state_cv_, d_leaves.get());
        }
        check_cuda(cudaGetLastError(), "hash_master_leaves_chunk_fp_kernel");
        check_cuda(cudaDeviceSynchronize(), "sync hash_master_leaves_chunk_fp");

        if (is_last) {
            check_cuda(cudaMemcpy(leaves_out.data() + static_cast<size_t>(col_off), d_leaves.get(),
                                  static_cast<size_t>(col_cnt) * 32ULL, cudaMemcpyDeviceToHost),
                       "memcpy stripe leaves_out fp");
        } else if (use_host_state_) {
            if (out_block_in_chunk > 0U) {
                check_cuda(cudaMemcpy(host_state_cv_.data() + static_cast<size_t>(col_off) * 8ULL,
                                      d_state_cv_,
                                      static_cast<size_t>(col_cnt) * 8ULL * sizeof(uint32_t),
                                      cudaMemcpyDeviceToHost),
                           "memcpy stripe state_cv slot0 D2H fp");
            }
            for (uint32_t s = 0U; s < out_stack_len; ++s) {
                const uint64_t slot = static_cast<uint64_t>(s + 1U);
                check_cuda(cudaMemcpy(host_state_cv_.data() + (slot * n_code + col_off) * 8ULL,
                                      d_state_cv_ + (slot * d_state_cols_) * 8ULL,
                                      static_cast<size_t>(col_cnt) * 8ULL * sizeof(uint32_t),
                                      cudaMemcpyDeviceToHost),
                           "memcpy stripe state_cv stack D2H fp");
            }
        }
    }

    bytes_hashed_ += chunk_bytes;
    if (is_last) {
        if (d_state_cv_ != nullptr) {
            (void)cudaFree(d_state_cv_);
            d_state_cv_ = nullptr;
            d_state_cols_ = 0;
        }
        state_slots_ = 0U;
        host_state_cv_.clear();
        host_state_cv_.shrink_to_fit();
    }
}

void CudaMasterLeafHasher::hash_chunk_ext(const JointMatrixLayout& layout,
                                          uint64_t chunk_rows,
                                          bool is_first,
                                          bool is_last,
                                          std::span<const ExtField> chunk_cw_row_major,
                                          std::span<const ExtField> periodic_mask_cw,
                                          std::span<const Salt128> salts,
                                          std::span<Digest256> leaves_out) {
    const uint64_t n_code = layout.n_code;
    if (n_code == 0ULL) return;
    ARCHZKP_CHECK(chunk_rows > 0ULL && chunk_rows <= layout.m_rows);
    ARCHZKP_CHECK(chunk_cw_row_major.size() == static_cast<size_t>(chunk_rows) * static_cast<size_t>(n_code));

    const uint64_t total_leaf_bytes =
        (layout.has_periodic_mask ? 88ULL : 64ULL) + layout.m_rows * 24ULL;
    const bool multi_chunk_leaf = (total_leaf_bytes > 1024ULL);
    const uint32_t req_slots = compute_blake3_state_slots(total_leaf_bytes);
    ARCHZKP_CHECK(req_slots <= kMaxB3StackDepth + 1U);

    const uint64_t max_cw_stripe_bytes =
        dynamic_gpu_chunk_bytes(1ULL << 30, 2ULL << 30, 12ULL << 30);
    const uint64_t max_cw_cols = std::max<uint64_t>(1ULL, max_cw_stripe_bytes / (chunk_rows * sizeof(ExtField)));
    const uint64_t eff_stripe = std::min<uint64_t>({n_code, max_col_stripe_, max_cw_cols});

    if (is_first) {
        ARCHZKP_CHECK(salts.size() == n_code);
        if (layout.has_periodic_mask) {
            ARCHZKP_CHECK(periodic_mask_cw.size() == layout.n_zk_code);
        }
        bytes_hashed_ = 0ULL;
        n_code_ = n_code;
        state_slots_ = req_slots;
        const bool caller_capped_stripe = (max_col_stripe_ < kMaxColStripe);
        const size_t free_vram = cuda_query_free_vram_bytes();
        const uint64_t full_state_bytes = n_code * static_cast<uint64_t>(state_slots_) * 32ULL;
        const bool fit_state_on_gpu =
            !caller_capped_stripe &&
            (free_vram > (4ULL << 30)) &&
            (full_state_bytes <= static_cast<uint64_t>(free_vram) - (4ULL << 30));
        use_host_state_ = (!is_last) && (n_code > max_col_stripe_) && !fit_state_on_gpu;
        if (d_state_cv_ != nullptr) {
            (void)cudaFree(d_state_cv_);
            d_state_cv_ = nullptr;
            d_state_cols_ = 0;
        }
        host_state_cv_.clear();
        if (!is_last) {
            if (use_host_state_) {
                host_state_cv_.resize(static_cast<size_t>(state_slots_) * static_cast<size_t>(n_code) * 8ULL);
                d_state_cols_ = eff_stripe;
            } else {
                d_state_cols_ = n_code;
            }
            check_cuda(cudaMalloc(&d_state_cv_,
                                  static_cast<size_t>(state_slots_) * static_cast<size_t>(d_state_cols_) * 8ULL * sizeof(uint32_t)),
                       "malloc d_state_cv_ext");
        }
    } else {
        ARCHZKP_CHECK(n_code_ == n_code && state_slots_ == req_slots);
        if (use_host_state_) {
            ARCHZKP_CHECK(host_state_cv_.size() == static_cast<size_t>(state_slots_) * static_cast<size_t>(n_code) * 8ULL);
            if (d_state_cols_ < eff_stripe) {
                if (d_state_cv_ != nullptr) {
                    (void)cudaFree(d_state_cv_);
                    d_state_cv_ = nullptr;
                }
                d_state_cols_ = eff_stripe;
                check_cuda(cudaMalloc(&d_state_cv_,
                                      static_cast<size_t>(state_slots_) * static_cast<size_t>(d_state_cols_) * 8ULL * sizeof(uint32_t)),
                           "realloc d_state_cv_ext");
            }
        } else {
            ARCHZKP_CHECK(d_state_cv_ != nullptr && d_state_cols_ == n_code);
        }
    }
    if (is_last) {
        ARCHZKP_CHECK(leaves_out.size() == n_code);
    }
    const uint64_t chunk_bytes =
        (is_first ? (layout.has_periodic_mask ? 88ULL : 64ULL) : 0ULL) + chunk_rows * 24ULL;
    if (!is_last) {
        ARCHZKP_CHECK(((bytes_hashed_ + chunk_bytes) % 64ULL) == 0ULL);
    }

    const uint32_t in_block_in_chunk = is_first ? 0U : static_cast<uint32_t>((bytes_hashed_ >> 6U) & 15ULL);
    const uint32_t in_stack_len = is_first ? 0U : host_popcount_u64(bytes_hashed_ >> 10U);
    const uint64_t next_bytes = bytes_hashed_ + chunk_bytes;
    const uint32_t out_block_in_chunk = static_cast<uint32_t>((next_bytes >> 6U) & 15ULL);
    const uint32_t out_stack_len = host_popcount_u64(next_bytes >> 10U);

    const bool pmask_is_striped = is_first && layout.has_periodic_mask && (layout.n_zk_code > max_col_stripe_);
    DeviceBuf<ExtField> d_cw(static_cast<size_t>(chunk_rows) * static_cast<size_t>(eff_stripe), "malloc stripe d_cw_ext");
    DeviceBuf<ExtField> d_pm(
        (is_first && layout.has_periodic_mask)
            ? static_cast<size_t>(pmask_is_striped ? eff_stripe : layout.n_zk_code)
            : 0,
        "malloc stripe d_pm_ext");
    if (is_first && layout.has_periodic_mask && !pmask_is_striped) {
        check_cuda(cudaMemcpy(d_pm.get(), periodic_mask_cw.data(),
                              periodic_mask_cw.size() * sizeof(ExtField), cudaMemcpyHostToDevice),
                   "memcpy d_pm_ext");
    }
    DeviceBuf<uint8_t> d_salts(is_first ? static_cast<size_t>(eff_stripe) * 16ULL : 0, "malloc stripe d_salts_ext");
    DeviceBuf<uint8_t> d_leaves(is_last ? static_cast<size_t>(eff_stripe) * 32ULL : 0, "malloc stripe d_leaves_ext");

    std::vector<ExtField> h_pm_stripe;
    if (pmask_is_striped) {
        h_pm_stripe.resize(static_cast<size_t>(eff_stripe));
    }

    const uint32_t flags = (layout.is_ext ? 1U : 0U) | (layout.has_periodic_mask ? 2U : 0U);
    const uint64_t zk_mask = layout.has_periodic_mask ? (layout.n_zk_code - 1ULL) : 0ULL;
    const uint32_t blk_threads = multi_chunk_leaf ? 64U : 256U;
    const dim3 block(blk_threads);

    for (uint64_t col_off = 0ULL; col_off < n_code; col_off += eff_stripe) {
        const uint64_t col_cnt = std::min<uint64_t>(eff_stripe, n_code - col_off);
        if (col_cnt == n_code) {
            check_cuda(cudaMemcpy(d_cw.get(), chunk_cw_row_major.data(),
                                  static_cast<size_t>(chunk_rows) * static_cast<size_t>(col_cnt) * sizeof(ExtField),
                                  cudaMemcpyHostToDevice),
                       "memcpy stripe d_cw_ext");
        } else {
            check_cuda(cudaMemcpy2D(d_cw.get(),
                                    static_cast<size_t>(col_cnt) * sizeof(ExtField),
                                    chunk_cw_row_major.data() + static_cast<size_t>(col_off),
                                    static_cast<size_t>(n_code) * sizeof(ExtField),
                                    static_cast<size_t>(col_cnt) * sizeof(ExtField),
                                    static_cast<size_t>(chunk_rows),
                                    cudaMemcpyHostToDevice),
                       "memcpy2d stripe d_cw_ext");
        }

        if (is_first) {
            check_cuda(cudaMemcpy(d_salts.get(), salts.data() + static_cast<size_t>(col_off),
                                  static_cast<size_t>(col_cnt) * 16ULL, cudaMemcpyHostToDevice),
                       "memcpy stripe d_salts_ext");
            if (pmask_is_striped) {
                for (uint64_t c = 0; c < col_cnt; ++c) {
                    h_pm_stripe[static_cast<size_t>(c)] =
                        periodic_mask_cw[static_cast<size_t>((col_off + c) & zk_mask)];
                }
                check_cuda(cudaMemcpy(d_pm.get(), h_pm_stripe.data(),
                                      static_cast<size_t>(col_cnt) * sizeof(ExtField), cudaMemcpyHostToDevice),
                           "memcpy stripe d_pm_ext");
            }
        } else if (use_host_state_) {
            if (in_block_in_chunk > 0U) {
                check_cuda(cudaMemcpy(d_state_cv_,
                                      host_state_cv_.data() + static_cast<size_t>(col_off) * 8ULL,
                                      static_cast<size_t>(col_cnt) * 8ULL * sizeof(uint32_t),
                                      cudaMemcpyHostToDevice),
                           "memcpy stripe state_cv slot0 H2D ext");
            }
            for (uint32_t s = 0U; s < in_stack_len; ++s) {
                const uint64_t slot = static_cast<uint64_t>(s + 1U);
                check_cuda(cudaMemcpy(d_state_cv_ + (slot * d_state_cols_) * 8ULL,
                                      host_state_cv_.data() + (slot * n_code + col_off) * 8ULL,
                                      static_cast<size_t>(col_cnt) * 8ULL * sizeof(uint32_t),
                                      cudaMemcpyHostToDevice),
                           "memcpy stripe state_cv stack H2D ext");
            }
        }

        const dim3 grid(static_cast<unsigned>((col_cnt + blk_threads - 1ULL) / blk_threads));
        if (multi_chunk_leaf) {
            hash_master_leaves_chunk_ext_kernel<true><<<grid, block>>>(
                layout.tree_id, flags, layout.m_rows, layout.k_msg, n_code,
                col_off, col_cnt, col_cnt, use_host_state_, d_state_cols_, pmask_is_striped,
                zk_mask, layout.has_periodic_mask, chunk_rows, is_first, is_last, bytes_hashed_,
                d_cw.get(), d_pm.get(), d_salts.get(), d_state_cv_, d_leaves.get());
        } else {
            hash_master_leaves_chunk_ext_kernel<false><<<grid, block>>>(
                layout.tree_id, flags, layout.m_rows, layout.k_msg, n_code,
                col_off, col_cnt, col_cnt, use_host_state_, d_state_cols_, pmask_is_striped,
                zk_mask, layout.has_periodic_mask, chunk_rows, is_first, is_last, bytes_hashed_,
                d_cw.get(), d_pm.get(), d_salts.get(), d_state_cv_, d_leaves.get());
        }
        check_cuda(cudaGetLastError(), "hash_master_leaves_chunk_ext_kernel");
        check_cuda(cudaDeviceSynchronize(), "sync hash_master_leaves_chunk_ext");

        if (is_last) {
            check_cuda(cudaMemcpy(leaves_out.data() + static_cast<size_t>(col_off), d_leaves.get(),
                                  static_cast<size_t>(col_cnt) * 32ULL, cudaMemcpyDeviceToHost),
                       "memcpy stripe leaves_out ext");
        } else if (use_host_state_) {
            if (out_block_in_chunk > 0U) {
                check_cuda(cudaMemcpy(host_state_cv_.data() + static_cast<size_t>(col_off) * 8ULL,
                                      d_state_cv_,
                                      static_cast<size_t>(col_cnt) * 8ULL * sizeof(uint32_t),
                                      cudaMemcpyDeviceToHost),
                           "memcpy stripe state_cv slot0 D2H ext");
            }
            for (uint32_t s = 0U; s < out_stack_len; ++s) {
                const uint64_t slot = static_cast<uint64_t>(s + 1U);
                check_cuda(cudaMemcpy(host_state_cv_.data() + (slot * n_code + col_off) * 8ULL,
                                      d_state_cv_ + (slot * d_state_cols_) * 8ULL,
                                      static_cast<size_t>(col_cnt) * 8ULL * sizeof(uint32_t),
                                      cudaMemcpyDeviceToHost),
                           "memcpy stripe state_cv stack D2H ext");
            }
        }
    }

    bytes_hashed_ += chunk_bytes;
    if (is_last) {
        if (d_state_cv_ != nullptr) {
            (void)cudaFree(d_state_cv_);
            d_state_cv_ = nullptr;
            d_state_cols_ = 0;
        }
        state_slots_ = 0U;
        host_state_cv_.clear();
        host_state_cv_.shrink_to_fit();
    }
}

CudaRowCombiner::CudaRowCombiner(size_t k_msg) : k_msg_(k_msg) {
    if (k_msg_ > 0) {
        check_cuda(cudaMalloc(&d_accum_, k_msg_ * sizeof(ExtField)), "malloc CudaRowCombiner d_accum");
        check_cuda(cudaMemset(d_accum_, 0, k_msg_ * sizeof(ExtField)), "memset CudaRowCombiner d_accum");
    }
}

CudaRowCombiner::~CudaRowCombiner() {
    if (d_accum_ != nullptr) {
        (void)cudaFree(d_accum_);
        d_accum_ = nullptr;
    }
}

void CudaRowCombiner::add_chunk_fp(std::span<const Fp> chunk_coeffs_row_major,
                                   size_t chunk_rows,
                                   std::span<const ExtField> w_chunk) {
    if (k_msg_ == 0 || chunk_rows == 0) return;
    ARCHZKP_CHECK(chunk_coeffs_row_major.size() == chunk_rows * k_msg_ && w_chunk.size() == chunk_rows);
    DeviceBuf<Fp> d_coeffs(chunk_coeffs_row_major.size(), "malloc combiner d_coeffs_fp");
    DeviceBuf<ExtField> d_w(chunk_rows, "malloc combiner d_w");
    check_cuda(cudaMemcpy(d_coeffs.get(), chunk_coeffs_row_major.data(),
                          chunk_coeffs_row_major.size() * sizeof(Fp), cudaMemcpyHostToDevice),
               "memcpy combiner d_coeffs_fp");
    check_cuda(cudaMemcpy(d_w.get(), w_chunk.data(), chunk_rows * sizeof(ExtField), cudaMemcpyHostToDevice),
               "memcpy combiner d_w");

    const dim3 block(256);
    const dim3 grid(static_cast<unsigned>((k_msg_ + 255ULL) / 256ULL));
    combine_rows_accum_fp_kernel<<<grid, block>>>(d_coeffs.get(), chunk_rows, k_msg_, d_w.get(), d_accum_);
    check_cuda(cudaGetLastError(), "combine_rows_accum_fp_kernel");
    check_cuda(cudaDeviceSynchronize(), "sync combine_rows_accum_fp");
}

void CudaRowCombiner::add_chunk_ext(std::span<const ExtField> chunk_coeffs_row_major,
                                    size_t chunk_rows,
                                    std::span<const ExtField> w_chunk) {
    if (k_msg_ == 0 || chunk_rows == 0) return;
    ARCHZKP_CHECK(chunk_coeffs_row_major.size() == chunk_rows * k_msg_ && w_chunk.size() == chunk_rows);
    DeviceBuf<ExtField> d_coeffs(chunk_coeffs_row_major.size(), "malloc combiner d_coeffs_ext");
    DeviceBuf<ExtField> d_w(chunk_rows, "malloc combiner d_w");
    check_cuda(cudaMemcpy(d_coeffs.get(), chunk_coeffs_row_major.data(),
                          chunk_coeffs_row_major.size() * sizeof(ExtField), cudaMemcpyHostToDevice),
               "memcpy combiner d_coeffs_ext");
    check_cuda(cudaMemcpy(d_w.get(), w_chunk.data(), chunk_rows * sizeof(ExtField), cudaMemcpyHostToDevice),
               "memcpy combiner d_w");

    const dim3 block(256);
    const dim3 grid(static_cast<unsigned>((k_msg_ + 255ULL) / 256ULL));
    combine_rows_accum_ext_kernel<<<grid, block>>>(d_coeffs.get(), chunk_rows, k_msg_, d_w.get(), d_accum_);
    check_cuda(cudaGetLastError(), "combine_rows_accum_ext_kernel");
    check_cuda(cudaDeviceSynchronize(), "sync combine_rows_accum_ext");
}

void CudaRowCombiner::finalize(std::span<ExtField> out_row) {
    ARCHZKP_CHECK(out_row.size() == k_msg_);
    if (k_msg_ == 0) return;
    check_cuda(cudaMemcpy(out_row.data(), d_accum_, k_msg_ * sizeof(ExtField), cudaMemcpyDeviceToHost),
               "memcpy CudaRowCombiner out_row");
}

void cuda_hash_master_leaves_fp(const JointMatrixLayout& layout,
                                std::span<const Fp> codeword_row_major,
                                std::span<const ExtField> periodic_mask_cw,
                                std::span<const Salt128> salts,
                                std::span<Digest256> leaves_out) {
    const size_t n_code = static_cast<size_t>(layout.n_code);
    if (n_code == 0) return;
    ARCHZKP_CHECK(layout.m_rows > 0ULL);
    ARCHZKP_CHECK(codeword_row_major.size() == static_cast<size_t>(layout.m_rows) * n_code);
    ARCHZKP_CHECK(salts.size() == n_code && leaves_out.size() == n_code);
    if (layout.has_periodic_mask) {
        ARCHZKP_CHECK(periodic_mask_cw.size() == layout.n_zk_code);
    }

    CudaMasterLeafHasher hasher;
    hasher.hash_chunk_fp(layout, layout.m_rows, true, true, codeword_row_major, periodic_mask_cw, salts, leaves_out);
}

void cuda_hash_master_leaves_ext(const JointMatrixLayout& layout,
                                 std::span<const ExtField> codeword_row_major,
                                 std::span<const ExtField> periodic_mask_cw,
                                 std::span<const Salt128> salts,
                                 std::span<Digest256> leaves_out) {
    const size_t n_code = static_cast<size_t>(layout.n_code);
    if (n_code == 0) return;
    ARCHZKP_CHECK(layout.m_rows > 0ULL);
    ARCHZKP_CHECK(codeword_row_major.size() == static_cast<size_t>(layout.m_rows) * n_code);
    ARCHZKP_CHECK(salts.size() == n_code && leaves_out.size() == n_code);
    if (layout.has_periodic_mask) {
        ARCHZKP_CHECK(periodic_mask_cw.size() == layout.n_zk_code);
    }

    CudaMasterLeafHasher hasher;
    hasher.hash_chunk_ext(layout, layout.m_rows, true, true, codeword_row_major, periodic_mask_cw, salts, leaves_out);
}

void cuda_hash_aux_tree_leaves_ext(uint32_t tree_tag,
                                   uint32_t num_rows,
                                   uint64_t n_code,
                                   std::span<const ExtField> codeword_row_major,
                                   std::span<const Salt128> salts,
                                   std::span<Digest256> leaves_out) {
    if (n_code == 0ULL) return;
    ARCHZKP_CHECK(num_rows > 0U);
    ARCHZKP_CHECK(codeword_row_major.size() == static_cast<size_t>(num_rows) * static_cast<size_t>(n_code));
    ARCHZKP_CHECK(salts.size() == n_code && leaves_out.size() == n_code);

    const uint64_t total_leaf_bytes = 48ULL + static_cast<uint64_t>(num_rows) * 24ULL;
    const bool multi_chunk_leaf = (total_leaf_bytes > 1024ULL);
    ARCHZKP_CHECK(compute_blake3_state_slots(total_leaf_bytes) <= kMaxB3StackDepth + 1U);

    const uint64_t max_cw_stripe_bytes =
        dynamic_gpu_chunk_bytes(1ULL << 30, 2ULL << 30, 12ULL << 30);
    const uint64_t max_cw_cols =
        std::max<uint64_t>(1ULL, max_cw_stripe_bytes / (static_cast<uint64_t>(num_rows) * sizeof(ExtField)));
    const uint64_t eff_stripe = std::min<uint64_t>({n_code, CudaMasterLeafHasher::kMaxColStripe, max_cw_cols});

    DeviceBuf<ExtField> d_cw(static_cast<size_t>(num_rows) * static_cast<size_t>(eff_stripe), "malloc aux d_cw");
    DeviceBuf<uint8_t> d_salts(static_cast<size_t>(eff_stripe) * 16ULL, "malloc aux d_salts");
    DeviceBuf<uint8_t> d_leaves(static_cast<size_t>(eff_stripe) * 32ULL, "malloc aux d_leaves");

    const uint32_t blk_threads = multi_chunk_leaf ? 64U : 256U;
    const dim3 block(blk_threads);
    for (uint64_t col_off = 0ULL; col_off < n_code; col_off += eff_stripe) {
        const uint64_t col_cnt = std::min<uint64_t>(eff_stripe, n_code - col_off);
        if (col_cnt == n_code) {
            check_cuda(cudaMemcpy(d_cw.get(), codeword_row_major.data(),
                                  static_cast<size_t>(num_rows) * static_cast<size_t>(col_cnt) * sizeof(ExtField),
                                  cudaMemcpyHostToDevice),
                       "memcpy aux stripe d_cw");
        } else {
            check_cuda(cudaMemcpy2D(d_cw.get(),
                                    static_cast<size_t>(col_cnt) * sizeof(ExtField),
                                    codeword_row_major.data() + static_cast<size_t>(col_off),
                                    static_cast<size_t>(n_code) * sizeof(ExtField),
                                    static_cast<size_t>(col_cnt) * sizeof(ExtField),
                                    static_cast<size_t>(num_rows),
                                    cudaMemcpyHostToDevice),
                       "memcpy2d aux stripe d_cw");
        }
        check_cuda(cudaMemcpy(d_salts.get(), salts.data() + static_cast<size_t>(col_off),
                              static_cast<size_t>(col_cnt) * 16ULL, cudaMemcpyHostToDevice),
                   "memcpy aux stripe d_salts");

        const dim3 grid(static_cast<unsigned>((col_cnt + blk_threads - 1ULL) / blk_threads));
        if (multi_chunk_leaf) {
            hash_aux_tree_leaves_ext_kernel<true><<<grid, block>>>(
                tree_tag, num_rows, n_code, col_off, col_cnt, col_cnt, d_cw.get(), d_salts.get(), d_leaves.get());
        } else {
            hash_aux_tree_leaves_ext_kernel<false><<<grid, block>>>(
                tree_tag, num_rows, n_code, col_off, col_cnt, col_cnt, d_cw.get(), d_salts.get(), d_leaves.get());
        }
        check_cuda(cudaGetLastError(), "hash_aux_tree_leaves_ext_kernel");
        check_cuda(cudaDeviceSynchronize(), "sync hash_aux_tree_leaves_ext");
        check_cuda(cudaMemcpy(leaves_out.data() + static_cast<size_t>(col_off), d_leaves.get(),
                              static_cast<size_t>(col_cnt) * 32ULL, cudaMemcpyDeviceToHost),
                   "memcpy aux stripe leaves_out");
    }
}

void cuda_combine_rows_fp(std::span<const Fp> coeffs_row_major,
                          size_t m_rows,
                          size_t k_msg,
                          std::span<const ExtField> w_row,
                          std::span<ExtField> out_row) {
    if (k_msg == 0) return;
    ARCHZKP_CHECK(coeffs_row_major.size() == m_rows * k_msg && w_row.size() == m_rows && out_row.size() == k_msg);
    if (m_rows == 0) {
        std::fill(out_row.begin(), out_row.end(), ExtField::zero());
        return;
    }
    const size_t max_chunk_bytes =
        static_cast<size_t>(dynamic_gpu_chunk_bytes(512ULL << 20, 1ULL << 30, 8ULL << 30));
    const size_t row_bytes = k_msg * sizeof(Fp);
    const size_t chunk_rows = std::max<size_t>(1, max_chunk_bytes / std::max<size_t>(row_bytes, 1));
    CudaRowCombiner comb(k_msg);
    for (size_t r = 0; r < m_rows; r += chunk_rows) {
        const size_t cnt = std::min<size_t>(chunk_rows, m_rows - r);
        comb.add_chunk_fp(coeffs_row_major.subspan(r * k_msg, cnt * k_msg), cnt, w_row.subspan(r, cnt));
    }
    comb.finalize(out_row);
}

void cuda_combine_rows_ext(std::span<const ExtField> coeffs_row_major,
                           size_t m_rows,
                           size_t k_msg,
                           std::span<const ExtField> w_row,
                           std::span<ExtField> out_row) {
    if (k_msg == 0) return;
    ARCHZKP_CHECK(coeffs_row_major.size() == m_rows * k_msg && w_row.size() == m_rows && out_row.size() == k_msg);
    if (m_rows == 0) {
        std::fill(out_row.begin(), out_row.end(), ExtField::zero());
        return;
    }
    const size_t max_chunk_bytes =
        static_cast<size_t>(dynamic_gpu_chunk_bytes(512ULL << 20, 1ULL << 30, 8ULL << 30));
    const size_t row_bytes = k_msg * sizeof(ExtField);
    const size_t chunk_rows = std::max<size_t>(1, max_chunk_bytes / std::max<size_t>(row_bytes, 1));
    CudaRowCombiner comb(k_msg);
    for (size_t r = 0; r < m_rows; r += chunk_rows) {
        const size_t cnt = std::min<size_t>(chunk_rows, m_rows - r);
        comb.add_chunk_ext(coeffs_row_major.subspan(r * k_msg, cnt * k_msg), cnt, w_row.subspan(r, cnt));
    }
    comb.finalize(out_row);
}

void cuda_fill_column_salts(const Seed256& prf_seed,
                            uint32_t tree_id,
                            uint64_t col_start,
                            std::span<Salt128> salts_out) {
    const uint64_t n = static_cast<uint64_t>(salts_out.size());
    if (n == 0ULL) return;
    const KeyedBlake3Init ks = make_keyed_blake3_init(prf_seed);
    constexpr uint64_t kMaxChunk = 1ULL << 24;  // 16M salts = 256 MiB VRAM
    const uint64_t cap = std::min<uint64_t>(n, kMaxChunk);
    DeviceBuf<uint8_t> d_out(static_cast<size_t>(cap) * 16ULL, "malloc d_salts_prf");
    for (uint64_t off = 0ULL; off < n; off += cap) {
        const uint64_t cnt = std::min<uint64_t>(cap, n - off);
        const unsigned blocks = static_cast<unsigned>(std::min<uint64_t>((cnt + 255ULL) / 256ULL, 65535ULL));
        fill_column_salts_kernel<<<blocks, 256>>>(ks, tree_id, col_start + off, cnt, d_out.get());
        check_cuda(cudaGetLastError(), "fill_column_salts_kernel");
        check_cuda(cudaMemcpy(salts_out.data() + static_cast<size_t>(off), d_out.get(),
                              static_cast<size_t>(cnt) * 16ULL, cudaMemcpyDeviceToHost),
                   "D2H fill_column_salts");
    }
}

void cuda_fill_fp_blinders(const Seed256& prf_seed,
                           uint32_t tree_id,
                           uint64_t row_start,
                           uint64_t num_rows,
                           uint64_t b_tail,
                           uint64_t dst_row_stride,
                           std::span<Fp> out_blinders_strided) {
    if (num_rows == 0ULL || b_tail == 0ULL) return;
    ARCHZKP_CHECK(dst_row_stride >= b_tail);
    ARCHZKP_CHECK(out_blinders_strided.size() >= (num_rows - 1ULL) * dst_row_stride + b_tail);

    const KeyedBlake3Init ks = make_keyed_blake3_init(prf_seed);
    constexpr uint64_t kMaxChunkElems = 32ULL * 1024ULL * 1024ULL;  // 256 MiB Fp
    const uint64_t rows_per_chunk = std::max<uint64_t>(1ULL, kMaxChunkElems / b_tail);
    const uint64_t cap_rows = std::min<uint64_t>(num_rows, rows_per_chunk);
    const bool dense_dst = (dst_row_stride == b_tail);

    DeviceBuf<Fp> d_out(static_cast<size_t>(cap_rows * b_tail), "malloc d_fp_blinders");
    std::vector<Fp> h_tmp;
    if (!dense_dst) {
        h_tmp.resize(static_cast<size_t>(cap_rows * b_tail));
    }

    for (uint64_t r0 = 0ULL; r0 < num_rows; r0 += cap_rows) {
        const uint64_t cnt = std::min<uint64_t>(cap_rows, num_rows - r0);
        const uint64_t total = cnt * b_tail;
        const unsigned blocks = static_cast<unsigned>(std::min<uint64_t>((total + 255ULL) / 256ULL, 65535ULL));
        fill_fp_blinders_kernel<<<blocks, 256>>>(ks, tree_id, row_start + r0, cnt, b_tail, d_out.get());
        check_cuda(cudaGetLastError(), "fill_fp_blinders_kernel");
        if (dense_dst) {
            check_cuda(cudaMemcpy(out_blinders_strided.data() + static_cast<size_t>(r0 * b_tail), d_out.get(),
                                  static_cast<size_t>(total) * sizeof(Fp), cudaMemcpyDeviceToHost),
                       "D2H fp_blinders dense");
        } else {
            check_cuda(cudaMemcpy(h_tmp.data(), d_out.get(),
                                  static_cast<size_t>(total) * sizeof(Fp), cudaMemcpyDeviceToHost),
                       "D2H fp_blinders strided");
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (cnt >= 4 && b_tail >= 4096)
#endif
            for (int64_t i = 0; i < static_cast<int64_t>(cnt); ++i) {
                std::memcpy(out_blinders_strided.data() + static_cast<size_t>((r0 + static_cast<uint64_t>(i)) * dst_row_stride),
                            h_tmp.data() + static_cast<size_t>(i) * static_cast<size_t>(b_tail),
                            static_cast<size_t>(b_tail) * sizeof(Fp));
            }
        }
    }
}

void cuda_fill_ext_blinders(const Seed256& prf_seed,
                            uint32_t tree_id,
                            uint64_t row_start,
                            uint64_t num_rows,
                            uint64_t b_tail,
                            uint64_t dst_row_stride,
                            std::span<ExtField> out_blinders_strided) {
    if (num_rows == 0ULL || b_tail == 0ULL) return;
    ARCHZKP_CHECK(dst_row_stride >= b_tail);
    ARCHZKP_CHECK(out_blinders_strided.size() >= (num_rows - 1ULL) * dst_row_stride + b_tail);

    const KeyedBlake3Init ks = make_keyed_blake3_init(prf_seed);
    constexpr uint64_t kMaxChunkElems = 10ULL * 1024ULL * 1024ULL;  // ~240 MiB ExtField
    const uint64_t rows_per_chunk = std::max<uint64_t>(1ULL, kMaxChunkElems / b_tail);
    const uint64_t cap_rows = std::min<uint64_t>(num_rows, rows_per_chunk);
    const bool dense_dst = (dst_row_stride == b_tail);

    DeviceBuf<ExtField> d_out(static_cast<size_t>(cap_rows * b_tail), "malloc d_ext_blinders");
    std::vector<ExtField> h_tmp;
    if (!dense_dst) {
        h_tmp.resize(static_cast<size_t>(cap_rows * b_tail));
    }

    for (uint64_t r0 = 0ULL; r0 < num_rows; r0 += cap_rows) {
        const uint64_t cnt = std::min<uint64_t>(cap_rows, num_rows - r0);
        const uint64_t total = cnt * b_tail;
        const unsigned blocks = static_cast<unsigned>(std::min<uint64_t>((total + 255ULL) / 256ULL, 65535ULL));
        fill_ext_blinders_kernel<<<blocks, 256>>>(ks, tree_id, row_start + r0, cnt, b_tail, d_out.get());
        check_cuda(cudaGetLastError(), "fill_ext_blinders_kernel");
        if (dense_dst) {
            check_cuda(cudaMemcpy(out_blinders_strided.data() + static_cast<size_t>(r0 * b_tail), d_out.get(),
                                  static_cast<size_t>(total) * sizeof(ExtField), cudaMemcpyDeviceToHost),
                       "D2H ext_blinders dense");
        } else {
            check_cuda(cudaMemcpy(h_tmp.data(), d_out.get(),
                                  static_cast<size_t>(total) * sizeof(ExtField), cudaMemcpyDeviceToHost),
                       "D2H ext_blinders strided");
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (cnt >= 4 && b_tail >= 4096)
#endif
            for (int64_t i = 0; i < static_cast<int64_t>(cnt); ++i) {
                std::memcpy(out_blinders_strided.data() + static_cast<size_t>((r0 + static_cast<uint64_t>(i)) * dst_row_stride),
                            h_tmp.data() + static_cast<size_t>(i) * static_cast<size_t>(b_tail),
                            static_cast<size_t>(b_tail) * sizeof(ExtField));
            }
        }
    }
}

void cuda_fill_ext_stream_blinders(const Seed256& prf_seed,
                                   uint32_t stream_id,
                                   uint64_t idx_start,
                                   std::span<ExtField> out) {
    const uint64_t n = static_cast<uint64_t>(out.size());
    if (n == 0ULL) return;
    const KeyedBlake3Init ks = make_keyed_blake3_init(prf_seed);
    constexpr uint64_t kMaxChunk = 10ULL * 1024ULL * 1024ULL;
    const uint64_t cap = std::min<uint64_t>(n, kMaxChunk);
    DeviceBuf<ExtField> d_out(static_cast<size_t>(cap), "malloc d_ext_stream_blinders");
    for (uint64_t off = 0ULL; off < n; off += cap) {
        const uint64_t cnt = std::min<uint64_t>(cap, n - off);
        const unsigned blocks = static_cast<unsigned>(std::min<uint64_t>((cnt + 255ULL) / 256ULL, 65535ULL));
        fill_ext_stream_blinders_kernel<<<blocks, 256>>>(ks, stream_id, idx_start + off, cnt, d_out.get());
        check_cuda(cudaGetLastError(), "fill_ext_stream_blinders_kernel");
        check_cuda(cudaMemcpy(out.data() + static_cast<size_t>(off), d_out.get(),
                              static_cast<size_t>(cnt) * sizeof(ExtField), cudaMemcpyDeviceToHost),
                   "D2H ext_stream_blinders");
    }
}

void cuda_open_columns_fp(const Seed256& prf_seed,
                          uint32_t tree_id,
                          std::span<const Fp> data_fp_row_major,
                          uint64_t m_rows,
                          uint64_t k_data,
                          uint64_t b_tail,
                          std::span<const Fp> eval_xs,
                          std::span<Fp> fp_cols_out,
                          const Fp* d_data_opt) {
    const uint32_t q = static_cast<uint32_t>(eval_xs.size());
    if (m_rows == 0ULL || q == 0U) return;
    ARCHZKP_CHECK(data_fp_row_major.size() == static_cast<size_t>(m_rows * k_data));
    ARCHZKP_CHECK(fp_cols_out.size() == static_cast<size_t>(q) * static_cast<size_t>(m_rows));

    const KeyedBlake3Init ks = make_keyed_blake3_init(prf_seed);
    const bool can_imma = device_supports_imma_sm80() && (m_rows >= 8ULL);
    const bool use_imma_data = can_imma && (k_data >= 256ULL);
    const bool use_imma_tail = can_imma && (b_tail >= 256ULL);

    const uint32_t tile_k_data = use_imma_data ? kImmaTileK : kHornerTileElemsFp;
    const uint32_t tile_k_tail = use_imma_tail ? kImmaTileK : kHornerTileElemsFp;
    const uint32_t num_tiles_data =
        (k_data > 0ULL) ? static_cast<uint32_t>((k_data + tile_k_data - 1ULL) / tile_k_data) : 0U;
    const uint32_t num_tiles_tail =
        (b_tail > 0ULL) ? static_cast<uint32_t>((b_tail + tile_k_tail - 1ULL) / tile_k_tail) : 0U;
    const uint32_t max_tiles = std::max(num_tiles_data, num_tiles_tail);

    const bool has_res_data = (d_data_opt != nullptr);
    const size_t free_vram = cuda_query_free_vram_bytes();
    const uint64_t max_chunk_bytes =
        std::min<uint64_t>(std::max<uint64_t>(256ULL << 20, free_vram / 6ULL), 2ULL << 30);
    const uint64_t per_row_bytes =
        std::max<uint64_t>(1ULL, ((has_res_data ? 0ULL : k_data) + b_tail + static_cast<uint64_t>(max_tiles) * q) * sizeof(Fp));
    uint64_t chunk_cap = std::min<uint64_t>(
        m_rows, std::min<uint64_t>(32768ULL, std::max<uint64_t>(1ULL, max_chunk_bytes / per_row_bytes)));
    if (can_imma && chunk_cap > 16ULL && chunk_cap < m_rows) {
        chunk_cap = (chunk_cap / 16ULL) * 16ULL;
    }

    DeviceBuf<Fp> d_xs(q, "malloc open_fp d_xs");
    check_cuda(cudaMemcpy(d_xs.get(), eval_xs.data(), q * sizeof(Fp), cudaMemcpyHostToDevice), "H2D open_fp d_xs");

    const uint32_t n_blks = (q + 7U) / 8U;
    DeviceBuf<uint32_t> d_V_planes;
    if (use_imma_data || use_imma_tail) {
        d_V_planes = DeviceBuf<uint32_t>(static_cast<size_t>(kImmaNumKt) * n_blks * 512ULL,
                                         "malloc open_fp d_V_planes");
        const uint32_t total_v = kImmaNumKt * n_blks * 8U;
        const unsigned vblocks = (total_v + 255U) / 256U;
        build_vandermonde_planes_kernel<<<vblocks, 256>>>(d_xs.get(), q, n_blks, d_V_planes.get());
        check_cuda(cudaGetLastError(), "build_vandermonde_planes_kernel");
    }

    DeviceBuf<Fp> d_data(has_res_data ? 0ULL : static_cast<size_t>(chunk_cap * k_data), "malloc open_fp d_data");
    DeviceBuf<Fp> d_tail(static_cast<size_t>(chunk_cap * b_tail), "malloc open_fp d_tail");
    DeviceBuf<Fp> d_partials(static_cast<size_t>(chunk_cap) * max_tiles * q, "malloc open_fp d_partials");
    DeviceBuf<Fp> d_out_chunk(static_cast<size_t>(q) * static_cast<size_t>(chunk_cap), "malloc open_fp d_out");
    std::vector<Fp> h_out_chunk(static_cast<size_t>(q) * static_cast<size_t>(chunk_cap));

    const uint32_t block_x = (q <= 128U) ? 128U : 256U;
    const uint32_t grid_z = (q + block_x - 1U) / block_x;
    const uint32_t imma_grid_z = (n_blks + 3U) / 4U;

    for (uint64_t r0 = 0ULL; r0 < m_rows; r0 += chunk_cap) {
        const uint32_t cnt = static_cast<uint32_t>(std::min<uint64_t>(chunk_cap, m_rows - r0));
        bool have_val = false;

        if (k_data > 0ULL) {
            const Fp* chunk_d_ptr = has_res_data ? (d_data_opt + static_cast<size_t>(r0 * k_data)) : d_data.get();
            if (!has_res_data) {
                h2d_fast(d_data.get(), data_fp_row_major.data() + static_cast<size_t>(r0 * k_data),
                         static_cast<size_t>(cnt * k_data) * sizeof(Fp), "H2D open_fp data");
            }
            if (use_imma_data) {
                const dim3 grid(num_tiles_data, (cnt + 15U) / 16U, imma_grid_z);
                imma_vandermonde_tiles_fp_kernel<<<grid, 128>>>(
                    chunk_d_ptr, cnt, k_data, 0ULL, d_xs.get(), d_V_planes.get(),
                    q, n_blks, num_tiles_data, d_partials.get());
                check_cuda(cudaGetLastError(), "imma_vandermonde_tiles_fp_kernel data");
            } else {
                const dim3 grid(num_tiles_data, cnt, grid_z);
                horner_tiles_fp_kernel<<<grid, block_x>>>(
                    chunk_d_ptr, k_data, 0ULL, d_xs.get(), q, num_tiles_data, d_partials.get());
                check_cuda(cudaGetLastError(), "horner_tiles_fp_kernel data");
            }
            sum_horner_partials_fp_kernel<<<cnt * q, 128>>>(
                d_partials.get(), num_tiles_data, q, cnt, false, d_out_chunk.get());
            check_cuda(cudaGetLastError(), "sum_horner_partials_fp_kernel data");
            have_val = true;
        }

        if (b_tail > 0ULL) {
            const uint64_t total_tail = static_cast<uint64_t>(cnt) * b_tail;
            const unsigned fblocks = static_cast<unsigned>(std::min<uint64_t>((total_tail + 255ULL) / 256ULL, 65535ULL));
            fill_fp_blinders_kernel<<<fblocks, 256>>>(ks, tree_id, r0, cnt, b_tail, d_tail.get());
            check_cuda(cudaGetLastError(), "fill_fp_blinders_kernel open");
            if (use_imma_tail) {
                const dim3 grid(num_tiles_tail, (cnt + 15U) / 16U, imma_grid_z);
                imma_vandermonde_tiles_fp_kernel<<<grid, 128>>>(
                    d_tail.get(), cnt, b_tail, k_data, d_xs.get(), d_V_planes.get(),
                    q, n_blks, num_tiles_tail, d_partials.get());
                check_cuda(cudaGetLastError(), "imma_vandermonde_tiles_fp_kernel tail");
            } else {
                const dim3 grid(num_tiles_tail, cnt, grid_z);
                horner_tiles_fp_kernel<<<grid, block_x>>>(
                    d_tail.get(), b_tail, k_data, d_xs.get(), q, num_tiles_tail, d_partials.get());
                check_cuda(cudaGetLastError(), "horner_tiles_fp_kernel tail");
            }
            sum_horner_partials_fp_kernel<<<cnt * q, 128>>>(
                d_partials.get(), num_tiles_tail, q, cnt, have_val, d_out_chunk.get());
            check_cuda(cudaGetLastError(), "sum_horner_partials_fp_kernel tail");
            have_val = true;
        }

        if (have_val) {
            check_cuda(cudaMemcpy(h_out_chunk.data(), d_out_chunk.get(),
                                  static_cast<size_t>(q) * cnt * sizeof(Fp), cudaMemcpyDeviceToHost),
                       "D2H open_fp out");
            for (uint32_t k = 0; k < q; ++k) {
                std::memcpy(fp_cols_out.data() + static_cast<size_t>(k) * static_cast<size_t>(m_rows) +
                                static_cast<size_t>(r0),
                            h_out_chunk.data() + static_cast<size_t>(k) * cnt,
                            cnt * sizeof(Fp));
            }
        } else {
            for (uint32_t k = 0; k < q; ++k) {
                std::fill_n(fp_cols_out.data() + static_cast<size_t>(k) * static_cast<size_t>(m_rows) +
                                static_cast<size_t>(r0),
                            cnt, Fp::zero());
            }
        }
    }
}

void cuda_eval_rows_ext_device(const ExtField* d_coeffs,
                               uint64_t num_rows,
                               uint64_t k_len,
                               std::span<const Fp> eval_xs,
                               std::span<ExtField> cols_out) {
    const uint32_t q = static_cast<uint32_t>(eval_xs.size());
    if (num_rows == 0ULL || q == 0U) return;
    ARCHZKP_CHECK(cols_out.size() == static_cast<size_t>(q) * static_cast<size_t>(num_rows));
    if (k_len == 0ULL) {
        std::fill(cols_out.begin(), cols_out.end(), ExtField::zero());
        return;
    }

    const uint32_t num_tiles = static_cast<uint32_t>((k_len + kHornerTileElemsExt - 1ULL) / kHornerTileElemsExt);
    const size_t free_vram = cuda_query_free_vram_bytes();
    const uint64_t partials_budget = std::min<uint64_t>(std::max<uint64_t>(128ULL << 20, free_vram / 8ULL), 1ULL << 30);
    const uint64_t per_row_part = std::max<uint64_t>(1ULL, static_cast<uint64_t>(num_tiles) * q * sizeof(ExtField));
    const uint64_t chunk_cap = std::min<uint64_t>(
        num_rows, std::min<uint64_t>(32768ULL, std::max<uint64_t>(1ULL, partials_budget / per_row_part)));

    DeviceBuf<Fp> d_xs(q, "malloc eval_ext_dev d_xs");
    check_cuda(cudaMemcpy(d_xs.get(), eval_xs.data(), q * sizeof(Fp), cudaMemcpyHostToDevice), "H2D eval_ext_dev d_xs");
    DeviceBuf<ExtField> d_partials(static_cast<size_t>(chunk_cap) * num_tiles * q, "malloc eval_ext_dev d_partials");
    DeviceBuf<ExtField> d_out_chunk(static_cast<size_t>(q) * static_cast<size_t>(chunk_cap), "malloc eval_ext_dev d_out");
    std::vector<ExtField> h_out_chunk(static_cast<size_t>(q) * static_cast<size_t>(chunk_cap));

    const uint32_t block_x = (q <= 128U) ? 128U : 256U;
    const uint32_t grid_z = (q + block_x - 1U) / block_x;

    for (uint64_t r0 = 0ULL; r0 < num_rows; r0 += chunk_cap) {
        const uint32_t cnt = static_cast<uint32_t>(std::min<uint64_t>(chunk_cap, num_rows - r0));
        const dim3 grid(num_tiles, cnt, grid_z);
        horner_tiles_ext_kernel<<<grid, block_x>>>(
            d_coeffs + static_cast<size_t>(r0 * k_len), k_len, 0ULL, d_xs.get(), q, num_tiles, d_partials.get());
        check_cuda(cudaGetLastError(), "horner_tiles_ext_kernel device");
        sum_horner_partials_ext_kernel<<<cnt * q, 128>>>(
            d_partials.get(), num_tiles, q, cnt, false, d_out_chunk.get());
        check_cuda(cudaGetLastError(), "sum_horner_partials_ext_kernel device");
        check_cuda(cudaMemcpy(h_out_chunk.data(), d_out_chunk.get(),
                              static_cast<size_t>(q) * cnt * sizeof(ExtField), cudaMemcpyDeviceToHost),
                   "D2H eval_ext_dev out");
        for (uint32_t k = 0; k < q; ++k) {
            std::memcpy(cols_out.data() + static_cast<size_t>(k) * static_cast<size_t>(num_rows) +
                            static_cast<size_t>(r0),
                        h_out_chunk.data() + static_cast<size_t>(k) * cnt,
                        cnt * sizeof(ExtField));
        }
    }
}

void cuda_open_columns_ext(const Seed256& prf_seed,
                           uint32_t tree_id,
                           std::span<const ExtField> data_ext_row_major,
                           uint64_t m_rows,
                           uint64_t k_data,
                           uint64_t b_tail,
                           std::span<const Fp> eval_xs,
                           std::span<ExtField> ext_cols_out,
                           const ExtField* d_data_opt) {
    const uint32_t q = static_cast<uint32_t>(eval_xs.size());
    if (m_rows == 0ULL || q == 0U) return;
    ARCHZKP_CHECK(data_ext_row_major.size() == static_cast<size_t>(m_rows * k_data));
    ARCHZKP_CHECK(ext_cols_out.size() == static_cast<size_t>(q) * static_cast<size_t>(m_rows));

    const KeyedBlake3Init ks = make_keyed_blake3_init(prf_seed);
    const uint32_t num_tiles_data =
        (k_data > 0ULL) ? static_cast<uint32_t>((k_data + kHornerTileElemsExt - 1ULL) / kHornerTileElemsExt) : 0U;
    const uint32_t num_tiles_tail =
        (b_tail > 0ULL) ? static_cast<uint32_t>((b_tail + kHornerTileElemsExt - 1ULL) / kHornerTileElemsExt) : 0U;
    const uint32_t max_tiles = std::max(num_tiles_data, num_tiles_tail);

    const bool has_res_data = (d_data_opt != nullptr);
    const size_t free_vram = cuda_query_free_vram_bytes();
    const uint64_t max_chunk_bytes =
        std::min<uint64_t>(std::max<uint64_t>(256ULL << 20, free_vram / 6ULL), 2ULL << 30);
    const uint64_t row_bytes =
        std::max<uint64_t>(1ULL, ((has_res_data ? 0ULL : k_data) + b_tail + static_cast<uint64_t>(max_tiles) * q) * sizeof(ExtField));
    const uint64_t chunk_cap = std::min<uint64_t>(
        m_rows, std::min<uint64_t>(32768ULL, std::max<uint64_t>(1ULL, max_chunk_bytes / row_bytes)));

    DeviceBuf<Fp> d_xs(q, "malloc open_ext d_xs");
    check_cuda(cudaMemcpy(d_xs.get(), eval_xs.data(), q * sizeof(Fp), cudaMemcpyHostToDevice), "H2D open_ext d_xs");
    DeviceBuf<ExtField> d_data(has_res_data ? 0ULL : static_cast<size_t>(chunk_cap * k_data), "malloc open_ext d_data");
    DeviceBuf<ExtField> d_tail(static_cast<size_t>(chunk_cap * b_tail), "malloc open_ext d_tail");
    DeviceBuf<ExtField> d_partials(static_cast<size_t>(chunk_cap) * max_tiles * q, "malloc open_ext d_partials");
    DeviceBuf<ExtField> d_out_chunk(static_cast<size_t>(q) * static_cast<size_t>(chunk_cap), "malloc open_ext d_out");
    std::vector<ExtField> h_out_chunk(static_cast<size_t>(q) * static_cast<size_t>(chunk_cap));

    const uint32_t block_x = (q <= 128U) ? 128U : 256U;
    const uint32_t grid_z = (q + block_x - 1U) / block_x;

    for (uint64_t r0 = 0ULL; r0 < m_rows; r0 += chunk_cap) {
        const uint32_t cnt = static_cast<uint32_t>(std::min<uint64_t>(chunk_cap, m_rows - r0));
        bool have_val = false;

        if (k_data > 0ULL) {
            const ExtField* chunk_d_ptr = has_res_data ? (d_data_opt + static_cast<size_t>(r0 * k_data)) : d_data.get();
            if (!has_res_data) {
                h2d_fast(d_data.get(), data_ext_row_major.data() + static_cast<size_t>(r0 * k_data),
                         static_cast<size_t>(cnt * k_data) * sizeof(ExtField), "H2D open_ext data");
            }
            const dim3 grid(num_tiles_data, cnt, grid_z);
            horner_tiles_ext_kernel<<<grid, block_x>>>(
                chunk_d_ptr, k_data, 0ULL, d_xs.get(), q, num_tiles_data, d_partials.get());
            check_cuda(cudaGetLastError(), "horner_tiles_ext_kernel data");
            sum_horner_partials_ext_kernel<<<cnt * q, 128>>>(
                d_partials.get(), num_tiles_data, q, cnt, false, d_out_chunk.get());
            check_cuda(cudaGetLastError(), "sum_horner_partials_ext_kernel data");
            have_val = true;
        }

        if (b_tail > 0ULL) {
            const uint64_t total_tail = static_cast<uint64_t>(cnt) * b_tail;
            const unsigned fblocks = static_cast<unsigned>(std::min<uint64_t>((total_tail + 255ULL) / 256ULL, 65535ULL));
            fill_ext_blinders_kernel<<<fblocks, 256>>>(ks, tree_id, r0, cnt, b_tail, d_tail.get());
            check_cuda(cudaGetLastError(), "fill_ext_blinders_kernel open");
            const dim3 grid(num_tiles_tail, cnt, grid_z);
            horner_tiles_ext_kernel<<<grid, block_x>>>(
                d_tail.get(), b_tail, k_data, d_xs.get(), q, num_tiles_tail, d_partials.get());
            check_cuda(cudaGetLastError(), "horner_tiles_ext_kernel tail");
            sum_horner_partials_ext_kernel<<<cnt * q, 128>>>(
                d_partials.get(), num_tiles_tail, q, cnt, have_val, d_out_chunk.get());
            check_cuda(cudaGetLastError(), "sum_horner_partials_ext_kernel tail");
            have_val = true;
        }

        if (have_val) {
            check_cuda(cudaMemcpy(h_out_chunk.data(), d_out_chunk.get(),
                                  static_cast<size_t>(q) * cnt * sizeof(ExtField), cudaMemcpyDeviceToHost),
                       "D2H open_ext out");
            for (uint32_t k = 0; k < q; ++k) {
                std::memcpy(ext_cols_out.data() + static_cast<size_t>(k) * static_cast<size_t>(m_rows) +
                                static_cast<size_t>(r0),
                            h_out_chunk.data() + static_cast<size_t>(k) * cnt,
                            cnt * sizeof(ExtField));
            }
        } else {
            for (uint32_t k = 0; k < q; ++k) {
                std::fill_n(ext_cols_out.data() + static_cast<size_t>(k) * static_cast<size_t>(m_rows) +
                                static_cast<size_t>(r0),
                            cnt, ExtField::zero());
            }
        }
    }
}

namespace {

template <typename T>
void cuda_eval_rows_at_ext_impl(const Seed256& prf_seed,
                                uint32_t tree_id,
                                std::span<const T> data_row_major,
                                uint64_t m_rows,
                                uint64_t k_data,
                                uint64_t b_tail,
                                ExtField z,
                                std::span<ExtField> out_evals,
                                const T* d_data_opt) {
    constexpr bool kIsExt = std::is_same_v<T, ExtField>;
    if (m_rows == 0ULL) return;
    ARCHZKP_CHECK(data_row_major.size() == static_cast<size_t>(m_rows * k_data));
    ARCHZKP_CHECK(out_evals.size() == static_cast<size_t>(m_rows));
    if (k_data == 0ULL && b_tail == 0ULL) {
        std::fill(out_evals.begin(), out_evals.end(), ExtField::zero());
        return;
    }

    std::vector<ExtField> h_z_pows(256);
    ExtField zp = ExtField::one();
    for (size_t i = 0; i < 256; ++i) {
        h_z_pows[i] = zp;
        zp *= z;
    }
    const ExtField z256 = zp;
    const ExtField z_k_data = z.pow(k_data);

    constexpr uint32_t kMaxTilesPerRow = 64U;
    auto plan_tiles = [&](uint64_t len, uint64_t& steps_out, uint64_t& slice_out, uint32_t& tiles_out) {
        if (len == 0ULL) {
            steps_out = 0ULL;
            slice_out = 0ULL;
            tiles_out = 0U;
            return;
        }
        const uint64_t total_groups = (len + 255ULL) / 256ULL;
        steps_out = (total_groups + static_cast<uint64_t>(kMaxTilesPerRow) - 1ULL) /
                    static_cast<uint64_t>(kMaxTilesPerRow);
        slice_out = steps_out * 256ULL;
        tiles_out = static_cast<uint32_t>((len + slice_out - 1ULL) / slice_out);
    };

    uint64_t steps_data = 0, slice_data = 0;
    uint32_t tiles_data = 0;
    plan_tiles(k_data, steps_data, slice_data, tiles_data);

    uint64_t steps_tail = 0, slice_tail = 0;
    uint32_t tiles_tail = 0;
    plan_tiles(b_tail, steps_tail, slice_tail, tiles_tail);

    const uint32_t max_tiles = std::max(tiles_data, tiles_tail);
    const ExtField z_slice_data = (tiles_data > 0U) ? z256.pow(steps_data) : ExtField::one();
    const ExtField z_slice_tail = (tiles_tail > 0U) ? z256.pow(steps_tail) : ExtField::one();

    const bool has_res_data = (d_data_opt != nullptr);
    const size_t free_vram = cuda_query_free_vram_bytes();
    const uint64_t max_chunk_bytes =
        std::min<uint64_t>(std::max<uint64_t>(256ULL << 20, free_vram / 6ULL), 2ULL << 30);
    const uint64_t per_row_bytes =
        std::max<uint64_t>(1ULL, ((has_res_data ? 0ULL : k_data) + b_tail) * sizeof(T) +
                                     static_cast<uint64_t>(max_tiles) * sizeof(ExtField));
    const uint64_t chunk_cap = std::min<uint64_t>(
        m_rows, std::min<uint64_t>(32768ULL, std::max<uint64_t>(1ULL, max_chunk_bytes / per_row_bytes)));

    DeviceBuf<ExtField> d_z_pows(256, "malloc eval_ext_z d_z_pows");
    check_cuda(cudaMemcpy(d_z_pows.get(), h_z_pows.data(), 256ULL * sizeof(ExtField), cudaMemcpyHostToDevice),
               "H2D eval_ext_z d_z_pows");
    DeviceBuf<T> d_data(has_res_data ? 0ULL : static_cast<size_t>(chunk_cap * k_data), "malloc eval_ext_z d_data");
    DeviceBuf<T> d_tail(static_cast<size_t>(chunk_cap * b_tail), "malloc eval_ext_z d_tail");
    DeviceBuf<ExtField> d_partials(static_cast<size_t>(chunk_cap) * max_tiles, "malloc eval_ext_z d_partials");
    std::vector<ExtField> h_partials(static_cast<size_t>(chunk_cap) * max_tiles);

    const KeyedBlake3Init ks = make_keyed_blake3_init(prf_seed);

    for (uint64_t r0 = 0ULL; r0 < m_rows; r0 += chunk_cap) {
        const uint32_t cnt = static_cast<uint32_t>(std::min<uint64_t>(chunk_cap, m_rows - r0));
        for (uint32_t r = 0; r < cnt; ++r) {
            out_evals[static_cast<size_t>(r0 + r)] = ExtField::zero();
        }

        if (k_data > 0ULL) {
            const T* chunk_d_ptr = has_res_data ? (d_data_opt + static_cast<size_t>(r0 * k_data)) : d_data.get();
            if (!has_res_data) {
                h2d_fast(d_data.get(), data_row_major.data() + static_cast<size_t>(r0 * k_data),
                         static_cast<size_t>(cnt * k_data) * sizeof(T), "H2D eval_ext_z data");
            }
            const dim3 grid(tiles_data, cnt);
            eval_rows_at_ext_stage1_kernel<T><<<grid, 256>>>(
                chunk_d_ptr, k_data, slice_data, steps_data, tiles_data,
                z256, d_z_pows.get(), d_partials.get());
            check_cuda(cudaGetLastError(), "eval_rows_at_ext_stage1_kernel data");
            check_cuda(cudaMemcpy(h_partials.data(), d_partials.get(),
                                  static_cast<size_t>(cnt) * tiles_data * sizeof(ExtField),
                                  cudaMemcpyDeviceToHost),
                       "D2H eval_ext_z data partials");
            for (uint32_t r = 0; r < cnt; ++r) {
                ExtField acc = ExtField::zero();
                const ExtField* rp = h_partials.data() + static_cast<size_t>(r) * tiles_data;
                for (int64_t ti = static_cast<int64_t>(tiles_data) - 1; ti >= 0; --ti) {
                    acc = acc * z_slice_data + rp[static_cast<size_t>(ti)];
                }
                out_evals[static_cast<size_t>(r0 + r)] = acc;
            }
        }

        if (b_tail > 0ULL) {
            const uint64_t total_tail = static_cast<uint64_t>(cnt) * b_tail;
            const unsigned fblocks = static_cast<unsigned>(std::min<uint64_t>((total_tail + 255ULL) / 256ULL, 65535ULL));
            if constexpr (!kIsExt) {
                fill_fp_blinders_kernel<<<fblocks, 256>>>(ks, tree_id, r0, cnt, b_tail, d_tail.get());
                check_cuda(cudaGetLastError(), "fill_fp_blinders_kernel eval_ext_z");
            } else {
                fill_ext_blinders_kernel<<<fblocks, 256>>>(ks, tree_id, r0, cnt, b_tail, d_tail.get());
                check_cuda(cudaGetLastError(), "fill_ext_blinders_kernel eval_ext_z");
            }
            const dim3 grid(tiles_tail, cnt);
            eval_rows_at_ext_stage1_kernel<T><<<grid, 256>>>(
                d_tail.get(), b_tail, slice_tail, steps_tail, tiles_tail,
                z256, d_z_pows.get(), d_partials.get());
            check_cuda(cudaGetLastError(), "eval_rows_at_ext_stage1_kernel tail");
            check_cuda(cudaMemcpy(h_partials.data(), d_partials.get(),
                                  static_cast<size_t>(cnt) * tiles_tail * sizeof(ExtField),
                                  cudaMemcpyDeviceToHost),
                       "D2H eval_ext_z tail partials");
            for (uint32_t r = 0; r < cnt; ++r) {
                ExtField acc = ExtField::zero();
                const ExtField* rp = h_partials.data() + static_cast<size_t>(r) * tiles_tail;
                for (int64_t ti = static_cast<int64_t>(tiles_tail) - 1; ti >= 0; --ti) {
                    acc = acc * z_slice_tail + rp[static_cast<size_t>(ti)];
                }
                out_evals[static_cast<size_t>(r0 + r)] += z_k_data * acc;
            }
        }
    }
}

}  // namespace

void cuda_eval_rows_fp_at_ext(const Seed256& prf_seed,
                              uint32_t tree_id,
                              std::span<const Fp> data_fp_row_major,
                              uint64_t m_rows,
                              uint64_t k_data,
                              uint64_t b_tail,
                              ExtField z,
                              std::span<ExtField> out_evals,
                              const Fp* d_data_opt) {
    cuda_eval_rows_at_ext_impl<Fp>(
        prf_seed, tree_id, data_fp_row_major, m_rows, k_data, b_tail, z, out_evals, d_data_opt);
}

void cuda_eval_rows_ext_at_ext(const Seed256& prf_seed,
                               uint32_t tree_id,
                               std::span<const ExtField> data_ext_row_major,
                               uint64_t m_rows,
                               uint64_t k_data,
                               uint64_t b_tail,
                               ExtField z,
                               std::span<ExtField> out_evals,
                               const ExtField* d_data_opt) {
    cuda_eval_rows_at_ext_impl<ExtField>(
        prf_seed, tree_id, data_ext_row_major, m_rows, k_data, b_tail, z, out_evals, d_data_opt);
}

namespace {

void combine_rows_with_blinders_to_device_fp(const Seed256& prf_seed,
                                             uint32_t tree_id,
                                             std::span<const Fp> data_fp_row_major,
                                             uint64_t m_rows,
                                             uint64_t k_data,
                                             uint64_t b_tail,
                                             uint64_t k_msg,
                                             std::span<const ExtField> w_row,
                                             ExtField* d_out_k_msg,
                                             const Fp* d_data_opt = nullptr) {
    const size_t active_len = static_cast<size_t>(k_data + b_tail);
    check_cuda(cudaMemset(d_out_k_msg, 0, static_cast<size_t>(k_msg) * sizeof(ExtField)),
               "memset comb_blinders d_out_fp");
    if (m_rows == 0ULL || active_len == 0) return;

    DeviceBuf<ExtField> d_w(static_cast<size_t>(m_rows), "malloc comb_blinders d_w");
    check_cuda(cudaMemcpy(d_w.get(), w_row.data(), static_cast<size_t>(m_rows) * sizeof(ExtField),
                          cudaMemcpyHostToDevice),
               "H2D comb_blinders d_w");

    if (k_data > 0ULL) {
        const unsigned grid = static_cast<unsigned>((k_data + 255ULL) / 256ULL);
        if (d_data_opt != nullptr) {
            combine_rows_accum_fp_kernel<<<grid, 256>>>(
                d_data_opt, static_cast<size_t>(m_rows), static_cast<size_t>(k_data), d_w.get(), d_out_k_msg);
            check_cuda(cudaGetLastError(), "combine_rows_accum_fp_kernel resident");
        } else {
            const size_t free_vram = cuda_query_free_vram_bytes();
            const uint64_t chunk_budget = std::min<uint64_t>(std::max<uint64_t>(256ULL << 20, free_vram / 4ULL), 2ULL << 30);
            const uint64_t chunk_rows =
                std::min<uint64_t>(m_rows, std::max<uint64_t>(1ULL, chunk_budget / (k_data * sizeof(Fp))));
            DeviceBuf<Fp> d_data(static_cast<size_t>(chunk_rows * k_data), "malloc comb_blinders d_data_fp");
            for (uint64_t r0 = 0ULL; r0 < m_rows; r0 += chunk_rows) {
                const size_t cnt = static_cast<size_t>(std::min<uint64_t>(chunk_rows, m_rows - r0));
                h2d_fast(d_data.get(), data_fp_row_major.data() + static_cast<size_t>(r0 * k_data),
                         cnt * static_cast<size_t>(k_data) * sizeof(Fp), "H2D comb_blinders data_fp");
                combine_rows_accum_fp_kernel<<<grid, 256>>>(
                    d_data.get(), cnt, static_cast<size_t>(k_data), d_w.get() + r0, d_out_k_msg);
                check_cuda(cudaGetLastError(), "combine_rows_accum_fp_kernel");
            }
        }
    }

    if (b_tail > 0ULL) {
        const KeyedBlake3Init ks = make_keyed_blake3_init(prf_seed);
        const unsigned grid = static_cast<unsigned>((b_tail + 255ULL) / 256ULL);
        combine_rows_blinders_fp_kernel<<<grid, 256>>>(
            ks, tree_id, m_rows, b_tail, d_w.get(), d_out_k_msg + k_data);
        check_cuda(cudaGetLastError(), "combine_rows_blinders_fp_kernel");
    }
    check_cuda(cudaDeviceSynchronize(), "sync combine_rows_with_blinders_to_device_fp");
}

void combine_rows_with_blinders_to_device_ext(const Seed256& prf_seed,
                                              uint32_t tree_id,
                                              std::span<const ExtField> data_ext_row_major,
                                              uint64_t m_rows,
                                              uint64_t k_data,
                                              uint64_t b_tail,
                                              uint64_t k_msg,
                                              std::span<const ExtField> w_row,
                                              ExtField* d_out_k_msg,
                                              const ExtField* d_data_opt = nullptr) {
    const size_t active_len = static_cast<size_t>(k_data + b_tail);
    check_cuda(cudaMemset(d_out_k_msg, 0, static_cast<size_t>(k_msg) * sizeof(ExtField)),
               "memset comb_blinders d_out_ext");
    if (m_rows == 0ULL || active_len == 0) return;

    DeviceBuf<ExtField> d_w(static_cast<size_t>(m_rows), "malloc comb_blinders d_w_ext");
    check_cuda(cudaMemcpy(d_w.get(), w_row.data(), static_cast<size_t>(m_rows) * sizeof(ExtField),
                          cudaMemcpyHostToDevice),
               "H2D comb_blinders d_w_ext");

    if (k_data > 0ULL) {
        const unsigned grid = static_cast<unsigned>((k_data + 255ULL) / 256ULL);
        if (d_data_opt != nullptr) {
            combine_rows_accum_ext_kernel<<<grid, 256>>>(
                d_data_opt, static_cast<size_t>(m_rows), static_cast<size_t>(k_data), d_w.get(), d_out_k_msg);
            check_cuda(cudaGetLastError(), "combine_rows_accum_ext_kernel resident");
        } else {
            const size_t free_vram = cuda_query_free_vram_bytes();
            const uint64_t chunk_budget = std::min<uint64_t>(std::max<uint64_t>(256ULL << 20, free_vram / 4ULL), 2ULL << 30);
            const uint64_t chunk_rows =
                std::min<uint64_t>(m_rows, std::max<uint64_t>(1ULL, chunk_budget / (k_data * sizeof(ExtField))));
            DeviceBuf<ExtField> d_data(static_cast<size_t>(chunk_rows * k_data), "malloc comb_blinders d_data_ext");
            for (uint64_t r0 = 0ULL; r0 < m_rows; r0 += chunk_rows) {
                const size_t cnt = static_cast<size_t>(std::min<uint64_t>(chunk_rows, m_rows - r0));
                h2d_fast(d_data.get(), data_ext_row_major.data() + static_cast<size_t>(r0 * k_data),
                         cnt * static_cast<size_t>(k_data) * sizeof(ExtField), "H2D comb_blinders data_ext");
                combine_rows_accum_ext_kernel<<<grid, 256>>>(
                    d_data.get(), cnt, static_cast<size_t>(k_data), d_w.get() + r0, d_out_k_msg);
                check_cuda(cudaGetLastError(), "combine_rows_accum_ext_kernel");
            }
        }
    }

    if (b_tail > 0ULL) {
        const KeyedBlake3Init ks = make_keyed_blake3_init(prf_seed);
        const unsigned grid = static_cast<unsigned>((b_tail + 255ULL) / 256ULL);
        combine_rows_blinders_ext_kernel<<<grid, 256>>>(
            ks, tree_id, m_rows, b_tail, d_w.get(), d_out_k_msg + k_data);
        check_cuda(cudaGetLastError(), "combine_rows_blinders_ext_kernel");
    }
    check_cuda(cudaDeviceSynchronize(), "sync combine_rows_with_blinders_to_device_ext");
}

}  // namespace

void cuda_combine_rows_with_blinders_fp(const Seed256& prf_seed,
                                        uint32_t tree_id,
                                        std::span<const Fp> data_fp_row_major,
                                        uint64_t m_rows,
                                        uint64_t k_data,
                                        uint64_t b_tail,
                                        uint64_t k_msg,
                                        std::span<const ExtField> w_row,
                                        std::span<ExtField> out_row,
                                        const Fp* d_data_opt) {
    ARCHZKP_CHECK(data_fp_row_major.size() == static_cast<size_t>(m_rows * k_data));
    ARCHZKP_CHECK(w_row.size() == static_cast<size_t>(m_rows) && out_row.size() == static_cast<size_t>(k_msg));
    ARCHZKP_CHECK(k_data + b_tail <= k_msg);
    if (k_msg == 0ULL) return;
    if (m_rows == 0ULL) {
        std::fill(out_row.begin(), out_row.end(), ExtField::zero());
        return;
    }

    const size_t active_len = static_cast<size_t>(k_data + b_tail);
    DeviceBuf<ExtField> d_accum(active_len, "malloc comb_blinders d_accum");
    combine_rows_with_blinders_to_device_fp(
        prf_seed, tree_id, data_fp_row_major, m_rows, k_data, b_tail, active_len, w_row, d_accum.get(), d_data_opt);
    d2h_fast(out_row.data(), d_accum.get(), active_len * sizeof(ExtField), "D2H comb_blinders fp");
    if (active_len < static_cast<size_t>(k_msg)) {
        std::fill(out_row.begin() + static_cast<ptrdiff_t>(active_len), out_row.end(), ExtField::zero());
    }
}

void cuda_combine_rows_with_blinders_ext(const Seed256& prf_seed,
                                         uint32_t tree_id,
                                         std::span<const ExtField> data_ext_row_major,
                                         uint64_t m_rows,
                                         uint64_t k_data,
                                         uint64_t b_tail,
                                         uint64_t k_msg,
                                         std::span<const ExtField> w_row,
                                         std::span<ExtField> out_row,
                                         const ExtField* d_data_opt) {
    ARCHZKP_CHECK(data_ext_row_major.size() == static_cast<size_t>(m_rows * k_data));
    ARCHZKP_CHECK(w_row.size() == static_cast<size_t>(m_rows) && out_row.size() == static_cast<size_t>(k_msg));
    ARCHZKP_CHECK(k_data + b_tail <= k_msg);
    if (k_msg == 0ULL) return;
    if (m_rows == 0ULL) {
        std::fill(out_row.begin(), out_row.end(), ExtField::zero());
        return;
    }

    const size_t active_len = static_cast<size_t>(k_data + b_tail);
    DeviceBuf<ExtField> d_accum(active_len, "malloc comb_blinders d_accum_ext");
    combine_rows_with_blinders_to_device_ext(
        prf_seed, tree_id, data_ext_row_major, m_rows, k_data, b_tail, active_len, w_row, d_accum.get(), d_data_opt);
    d2h_fast(out_row.data(), d_accum.get(), active_len * sizeof(ExtField), "D2H comb_blinders ext");
    if (active_len < static_cast<size_t>(k_msg)) {
        std::fill(out_row.begin() + static_cast<ptrdiff_t>(active_len), out_row.end(), ExtField::zero());
    }
}

void cuda_matrix_row_dots_batch_fp(std::span<const Fp> data_row_major,
                                   size_t m_rows,
                                   size_t row_stride,
                                   std::span<const RowDotQuery> queries,
                                   const Fp* d_data_opt) {
    if (m_rows == 0 || queries.empty()) return;
    ARCHZKP_CHECK(data_row_major.size() == m_rows * row_stride);

    const bool has_res_data = (d_data_opt != nullptr);
    const size_t free_vram = cuda_query_free_vram_bytes();
    const size_t data_budget = std::min<size_t>(std::max<size_t>(256ULL << 20, free_vram / 4ULL), 2ULL << 30);
    const size_t q_budget = std::min<size_t>(std::max<size_t>(256ULL << 20, free_vram / 4ULL), 2ULL << 30);
    const size_t chunk_rows = has_res_data
                                  ? std::min<size_t>(m_rows, 32768ULL)
                                  : std::min<size_t>(
                                        m_rows, std::min<size_t>(32768ULL, std::max<size_t>(1, data_budget / std::max<size_t>(row_stride * sizeof(Fp), 1))));
    constexpr uint32_t kMaxTilesPerRow = 128U;

    DeviceBuf<Fp> d_data(has_res_data ? 0ULL : (chunk_rows * row_stride), "malloc row_dots d_data_fp");
    DeviceBuf<ExtField> d_partials(chunk_rows * kMaxTilesPerRow, "malloc row_dots d_partials_fp");

    size_t q_begin = 0;
    while (q_begin < queries.size()) {
        size_t q_end = q_begin;
        size_t pack_elems = 0;
        std::vector<size_t> q_offs;
        while (q_end < queries.size()) {
            const auto& qr = queries[q_end];
            ARCHZKP_CHECK(qr.col_offset <= row_stride && qr.q_col.size() <= row_stride - qr.col_offset);
            ARCHZKP_CHECK(qr.out_dots.size() >= m_rows);
            const size_t add_bytes = qr.q_col.size() * sizeof(ExtField);
            if (q_end > q_begin && (pack_elems * sizeof(ExtField) + add_bytes) > q_budget) {
                break;
            }
            q_offs.push_back(pack_elems);
            pack_elems += qr.q_col.size();
            ++q_end;
        }
        const size_t q_cnt = q_end - q_begin;

        DeviceBuf<ExtField> d_q_pack(pack_elems, "malloc row_dots d_q_pack_fp");
        for (size_t qi = q_begin; qi < q_end; ++qi) {
            if (!queries[qi].q_col.empty()) {
                h2d_fast(d_q_pack.get() + q_offs[qi - q_begin], queries[qi].q_col.data(),
                         queries[qi].q_col.size() * sizeof(ExtField), "H2D row_dots q_col fp");
            }
        }
        DeviceBuf<ExtField> d_all_dots(q_cnt * m_rows, "malloc row_dots d_all_dots_fp");
        check_cuda(cudaMemset(d_all_dots.get(), 0, q_cnt * m_rows * sizeof(ExtField)), "memset d_all_dots_fp");

        for (size_t r0 = 0; r0 < m_rows; r0 += chunk_rows) {
            const size_t cnt = std::min<size_t>(chunk_rows, m_rows - r0);
            const Fp* chunk_d_ptr = has_res_data ? (d_data_opt + r0 * row_stride) : d_data.get();
            if (!has_res_data) {
                h2d_fast(d_data.get(), data_row_major.data() + r0 * row_stride,
                         cnt * row_stride * sizeof(Fp), "H2D row_dots data_fp");
            }
            for (size_t qi = q_begin; qi < q_end; ++qi) {
                const auto& qr = queries[qi];
                const size_t span_len = qr.q_col.size();
                if (span_len == 0) continue;
                const uint32_t tiles = static_cast<uint32_t>(
                    std::min<size_t>(kMaxTilesPerRow, (span_len + 255ULL) / 256ULL));
                const dim3 grid(tiles, static_cast<unsigned>(cnt));
                matrix_row_dots_fp_kernel<<<grid, 256>>>(
                    chunk_d_ptr, row_stride, qr.col_offset, span_len,
                    d_q_pack.get() + q_offs[qi - q_begin], tiles, d_partials.get());
                check_cuda(cudaGetLastError(), "matrix_row_dots_fp_kernel");
                sum_row_dot_partials_kernel<<<static_cast<unsigned>(cnt), 128>>>(
                    d_partials.get(), tiles, static_cast<uint32_t>(cnt),
                    d_all_dots.get() + (qi - q_begin) * m_rows + r0);
                check_cuda(cudaGetLastError(), "sum_row_dot_partials_kernel fp");
            }
        }
        std::vector<ExtField> h_all_dots(q_cnt * m_rows);
        check_cuda(cudaMemcpy(h_all_dots.data(), d_all_dots.get(),
                              q_cnt * m_rows * sizeof(ExtField), cudaMemcpyDeviceToHost),
                   "D2H row_dots all_dots fp");
        for (size_t qi = q_begin; qi < q_end; ++qi) {
            std::memcpy(queries[qi].out_dots.data(),
                        h_all_dots.data() + (qi - q_begin) * m_rows,
                        m_rows * sizeof(ExtField));
        }
        q_begin = q_end;
    }
}

void cuda_matrix_row_dots_batch_ext(std::span<const ExtField> data_row_major,
                                    size_t m_rows,
                                    size_t row_stride,
                                    std::span<const RowDotQuery> queries,
                                    const ExtField* d_data_opt) {
    if (m_rows == 0 || queries.empty()) return;
    ARCHZKP_CHECK(data_row_major.size() == m_rows * row_stride);

    const bool has_res_data = (d_data_opt != nullptr);
    const size_t free_vram = cuda_query_free_vram_bytes();
    const size_t data_budget = std::min<size_t>(std::max<size_t>(256ULL << 20, free_vram / 4ULL), 2ULL << 30);
    const size_t q_budget = std::min<size_t>(std::max<size_t>(256ULL << 20, free_vram / 4ULL), 2ULL << 30);
    const size_t chunk_rows = has_res_data
                                  ? std::min<size_t>(m_rows, 32768ULL)
                                  : std::min<size_t>(
                                        m_rows, std::min<size_t>(32768ULL, std::max<size_t>(1, data_budget / std::max<size_t>(row_stride * sizeof(ExtField), 1))));
    constexpr uint32_t kMaxTilesPerRow = 128U;

    DeviceBuf<ExtField> d_data(has_res_data ? 0ULL : (chunk_rows * row_stride), "malloc row_dots d_data_ext");
    DeviceBuf<ExtField> d_partials(chunk_rows * kMaxTilesPerRow, "malloc row_dots d_partials_ext");

    size_t q_begin = 0;
    while (q_begin < queries.size()) {
        size_t q_end = q_begin;
        size_t pack_elems = 0;
        std::vector<size_t> q_offs;
        while (q_end < queries.size()) {
            const auto& qr = queries[q_end];
            ARCHZKP_CHECK(qr.col_offset <= row_stride && qr.q_col.size() <= row_stride - qr.col_offset);
            ARCHZKP_CHECK(qr.out_dots.size() >= m_rows);
            const size_t add_bytes = qr.q_col.size() * sizeof(ExtField);
            if (q_end > q_begin && (pack_elems * sizeof(ExtField) + add_bytes) > q_budget) {
                break;
            }
            q_offs.push_back(pack_elems);
            pack_elems += qr.q_col.size();
            ++q_end;
        }
        const size_t q_cnt = q_end - q_begin;

        DeviceBuf<ExtField> d_q_pack(pack_elems, "malloc row_dots d_q_pack_ext");
        for (size_t qi = q_begin; qi < q_end; ++qi) {
            if (!queries[qi].q_col.empty()) {
                h2d_fast(d_q_pack.get() + q_offs[qi - q_begin], queries[qi].q_col.data(),
                         queries[qi].q_col.size() * sizeof(ExtField), "H2D row_dots q_col ext");
            }
        }
        DeviceBuf<ExtField> d_all_dots(q_cnt * m_rows, "malloc row_dots d_all_dots_ext");
        check_cuda(cudaMemset(d_all_dots.get(), 0, q_cnt * m_rows * sizeof(ExtField)), "memset d_all_dots_ext");

        for (size_t r0 = 0; r0 < m_rows; r0 += chunk_rows) {
            const size_t cnt = std::min<size_t>(chunk_rows, m_rows - r0);
            const ExtField* chunk_d_ptr = has_res_data ? (d_data_opt + r0 * row_stride) : d_data.get();
            if (!has_res_data) {
                h2d_fast(d_data.get(), data_row_major.data() + r0 * row_stride,
                         cnt * row_stride * sizeof(ExtField), "H2D row_dots data_ext");
            }
            for (size_t qi = q_begin; qi < q_end; ++qi) {
                const auto& qr = queries[qi];
                const size_t span_len = qr.q_col.size();
                if (span_len == 0) continue;
                const uint32_t tiles = static_cast<uint32_t>(
                    std::min<size_t>(kMaxTilesPerRow, (span_len + 255ULL) / 256ULL));
                const dim3 grid(tiles, static_cast<unsigned>(cnt));
                matrix_row_dots_ext_kernel<<<grid, 256>>>(
                    chunk_d_ptr, row_stride, qr.col_offset, span_len,
                    d_q_pack.get() + q_offs[qi - q_begin], tiles, d_partials.get());
                check_cuda(cudaGetLastError(), "matrix_row_dots_ext_kernel");
                sum_row_dot_partials_kernel<<<static_cast<unsigned>(cnt), 128>>>(
                    d_partials.get(), tiles, static_cast<uint32_t>(cnt),
                    d_all_dots.get() + (qi - q_begin) * m_rows + r0);
                check_cuda(cudaGetLastError(), "sum_row_dot_partials_kernel ext");
            }
        }
        std::vector<ExtField> h_all_dots(q_cnt * m_rows);
        check_cuda(cudaMemcpy(h_all_dots.data(), d_all_dots.get(),
                              q_cnt * m_rows * sizeof(ExtField), cudaMemcpyDeviceToHost),
                   "D2H row_dots all_dots ext");
        for (size_t qi = q_begin; qi < q_end; ++qi) {
            std::memcpy(queries[qi].out_dots.data(),
                        h_all_dots.data() + (qi - q_begin) * m_rows,
                        m_rows * sizeof(ExtField));
        }
        q_begin = q_end;
    }
}

void cuda_matrix_row_dots_fp(std::span<const Fp> data_row_major,
                             size_t m_rows,
                             size_t row_stride,
                             size_t col_offset,
                             std::span<const ExtField> q_col,
                             std::span<ExtField> out_dots,
                             const Fp* d_data_opt) {
    const RowDotQuery q{col_offset, q_col, out_dots};
    cuda_matrix_row_dots_batch_fp(data_row_major, m_rows, row_stride, std::span<const RowDotQuery>(&q, 1), d_data_opt);
}

void cuda_matrix_row_dots_ext(std::span<const ExtField> data_row_major,
                              size_t m_rows,
                              size_t row_stride,
                              size_t col_offset,
                              std::span<const ExtField> q_col,
                              std::span<ExtField> out_dots,
                              const ExtField* d_data_opt) {
    const RowDotQuery q{col_offset, q_col, out_dots};
    cuda_matrix_row_dots_batch_ext(data_row_major, m_rows, row_stride, std::span<const RowDotQuery>(&q, 1), d_data_opt);
}

// ============================================================================
// Wave-2 GPU Merkle Extractors, Zero-Bounce BLAKE3 Commits, Factored Tensor RowDots & GPU CodeSwitch
// ============================================================================

std::vector<Digest256> cuda_extract_cap_layer_from_gpu_tree(const void* d_tree_nodes,
                                                            uint64_t n_code,
                                                            uint32_t requested_cap_depth) {
    ARCHZKP_CHECK(d_tree_nodes != nullptr && is_pow2_u64(n_code));
    const uint32_t depth = log2_exact_u64(n_code);
    const uint32_t h = CapMerkleOpening::effective_cap_depth(depth, requested_cap_depth);
    const size_t cap_start = size_t(1) << h;
    std::vector<Digest256> out(cap_start);
    const auto* d_bytes = static_cast<const uint8_t*>(d_tree_nodes);
    check_cuda(cudaMemcpy(out.data(), d_bytes + cap_start * 32ULL, cap_start * 32ULL, cudaMemcpyDeviceToHost),
               "D2H gpu_tree cap_layer");
    return out;
}

CapMerkleOpening cuda_extract_cap_merkle_opening_from_gpu_tree(const void* d_tree_nodes,
                                                               uint64_t n_code,
                                                               uint32_t requested_cap_depth,
                                                               std::span<const uint64_t> col_indices,
                                                               std::span<const Salt128> col_salts) {
    ARCHZKP_CHECK(d_tree_nodes != nullptr && is_pow2_u64(n_code));
    ARCHZKP_CHECK(col_indices.size() == col_salts.size());
    const uint32_t depth = log2_exact_u64(n_code);
    const uint32_t h = CapMerkleOpening::effective_cap_depth(depth, requested_cap_depth);
    const size_t cap_start = size_t(1) << h;
    const size_t steps = static_cast<size_t>(depth - h);

    CapMerkleOpening op;
    op.tree_depth = depth;
    op.cap_depth = h;
    op.cap_nodes.resize(cap_start);
    const auto* d_bytes = static_cast<const uint8_t*>(d_tree_nodes);
    check_cuda(cudaMemcpy(op.cap_nodes.data(), d_bytes + cap_start * 32ULL,
                          cap_start * 32ULL, cudaMemcpyDeviceToHost),
               "D2H gpu_tree cap_nodes");
    op.col_salts.assign(col_salts.begin(), col_salts.end());

    const size_t total_sibs = col_indices.size() * steps;
    op.sibling_hashes.resize(total_sibs);
    if (total_sibs > 0) {
        std::vector<uint64_t> sib_indices;
        sib_indices.reserve(total_sibs);
        for (uint64_t pos : col_indices) {
            ARCHZKP_CHECK(pos < n_code);
            uint64_t idx = n_code + pos;
            for (size_t s = 0; s < steps; ++s) {
                sib_indices.push_back(idx ^ 1ULL);
                idx >>= 1U;
            }
        }
        DeviceBuf<uint64_t> d_idx(total_sibs, "malloc gather_merkle d_idx");
        DeviceBuf<uint8_t> d_out(total_sibs * 32ULL, "malloc gather_merkle d_out");
        check_cuda(cudaMemcpy(d_idx.get(), sib_indices.data(), total_sibs * sizeof(uint64_t), cudaMemcpyHostToDevice),
                   "H2D gather_merkle d_idx");
        const unsigned grid = static_cast<unsigned>((total_sibs + 255ULL) / 256ULL);
        gather_merkle_nodes_kernel<<<grid, 256>>>(d_bytes, d_idx.get(), static_cast<uint32_t>(total_sibs), d_out.get());
        check_cuda(cudaGetLastError(), "gather_merkle_nodes_kernel");
        check_cuda(cudaMemcpy(op.sibling_hashes.data(), d_out.get(), total_sibs * 32ULL, cudaMemcpyDeviceToHost),
                   "D2H gather_merkle d_out");
    }
    return op;
}

namespace {

struct ScopedCudaStream {
    cudaStream_t stream = nullptr;
    explicit ScopedCudaStream(unsigned int flags = cudaStreamNonBlocking) {
        check_cuda(cudaStreamCreateWithFlags(&stream, flags), "cudaStreamCreateWithFlags");
    }
    ScopedCudaStream(const ScopedCudaStream&) = delete;
    ScopedCudaStream& operator=(const ScopedCudaStream&) = delete;
    ~ScopedCudaStream() {
        if (stream != nullptr) {
            (void)cudaStreamDestroy(stream);
        }
    }
    cudaStream_t get() const noexcept { return stream; }
};

template <typename T>
bool cuda_commit_master_tree_impl(const JointMatrixLayout& layout,
                                  const Seed256& prf_seed,
                                  std::span<const T> data_row_major,
                                  std::span<const ExtField> periodic_mask_cw,
                                  std::span<T> coeffs_out_optional,
                                  std::span<T> cw_out_optional,
                                  bool allow_gpu_resident_tree,
                                  GpuCommitResult& result_out,
                                  bool allow_gpu_resident_data) {
    constexpr bool kIsExt = std::is_same_v<T, ExtField>;
    const uint64_t m_rows = layout.m_rows;
    const uint64_t k_data = layout.k_data;
    const uint64_t b_tail = layout.b_tail;
    const uint64_t k_msg = layout.k_msg;
    const uint32_t rate_inv = layout.rate_inv;
    const uint64_t n_code = layout.n_code;

    if (m_rows == 0ULL || k_msg < 2ULL || n_code < 256ULL) {
        return false;
    }
    ARCHZKP_CHECK(data_row_major.size() == static_cast<size_t>(m_rows * k_data));
    if (layout.has_periodic_mask) {
        ARCHZKP_CHECK(periodic_mask_cw.size() == layout.n_zk_code);
    }

    const uint64_t total_leaf_bytes =
        (layout.has_periodic_mask ? 88ULL : 64ULL) + m_rows * sizeof(T);
    const uint32_t req_slots = compute_blake3_state_slots(total_leaf_bytes);
    if (req_slots > kMaxB3StackDepth + 1U) {
        return false;
    }

    const uint64_t free_vram = static_cast<uint64_t>(cuda_query_free_vram_bytes());
    constexpr uint64_t kHeadroom = 2ULL << 30;
    if (free_vram <= kHeadroom + (512ULL << 20)) {
        return false;
    }

    const uint64_t data_bytes = m_rows * k_data * sizeof(T);
    const uint64_t row_k_bytes = k_msg * sizeof(T);
    const uint64_t pm_bytes = layout.has_periodic_mask ? (layout.n_zk_code * sizeof(ExtField)) : 0ULL;
    const uint64_t per_col_state_bytes = static_cast<uint64_t>(req_slots) * 32ULL;
    const uint64_t full_state_bytes = n_code * per_col_state_bytes;
    const uint64_t full_tree_bytes = 2ULL * n_code * 32ULL;
    const uint64_t leaves_only_bytes = n_code * 32ULL;

    // Never pin huge (>= 32..40 GiB) data matrices on an 80 GiB H100 (leave >= 54 GiB for >= 32 GiB
    // matrices and >= 36 GiB for smaller matrices) so downstream IOPs & Merkle heaps fit cleanly!
    const uint64_t data_keep_floor = (data_bytes >= (32ULL << 30)) ? (54ULL << 30) : (36ULL << 30);
    bool keep_gpu_data =
        allow_gpu_resident_data && (data_bytes >= (1ULL << 16)) &&
        (data_bytes + data_keep_floor <= free_vram);

    uint64_t usable_vram = free_vram - kHeadroom - (keep_gpu_data ? data_bytes : 0ULL);

    // Choose 64B-aligned max_chunk_rows (multiple of 8): shrink down to 8 rows when row_k_bytes is huge
    // (e.g. 8B Setup Aux k_msg = 2^25 -> 256 MiB/row) so full_state + full_tree stay in 80 GiB H100 VRAM!
    uint64_t max_rows = 16ULL;
    if (row_k_bytes <= (64ULL << 20)) {
        max_rows = 32ULL;
    }
    if (row_k_bytes <= (16ULL << 20)) {
        max_rows = 64ULL;
    }
    while (max_rows > 8ULL && max_rows * 3ULL * row_k_bytes > (usable_vram / 3ULL)) {
        max_rows -= 8ULL;
    }
    auto chunks = plan_commit_chunks(m_rows, max_rows, kIsExt, layout.has_periodic_mask);
    uint64_t max_cr = 0ULL;
    for (const auto& ch : chunks) {
        if (ch.chunk_rows > max_cr) max_cr = ch.chunk_rows;
    }
    bool multi_chunk = (chunks.size() > 1);

    // Determine GPU state & tree placement with guaranteed zero-OOM budget.
    uint64_t min_chunk_ws = max_cr * 3ULL * row_k_bytes + pm_bytes;
    if (max_rows > 8ULL &&
        (min_chunk_ws + (multi_chunk ? full_state_bytes : 0ULL) + full_tree_bytes > usable_vram)) {
        max_rows = 8ULL;
        chunks = plan_commit_chunks(m_rows, max_rows, kIsExt, layout.has_periodic_mask);
        max_cr = 0ULL;
        for (const auto& ch : chunks) {
            if (ch.chunk_rows > max_cr) max_cr = ch.chunk_rows;
        }
        multi_chunk = (chunks.size() > 1);
        min_chunk_ws = max_cr * 3ULL * row_k_bytes + pm_bytes;
    }
    if (keep_gpu_data && (min_chunk_ws + full_tree_bytes + (multi_chunk ? full_state_bytes : 0ULL) > usable_vram)) {
        keep_gpu_data = false;
        usable_vram = free_vram - kHeadroom;
    }
    if (min_chunk_ws + leaves_only_bytes > usable_vram) {
        return false;
    }

    const bool gpu_full_state =
        !multi_chunk || (min_chunk_ws + full_state_bytes + leaves_only_bytes <= usable_vram);
    const uint64_t active_state_bytes =
        multi_chunk ? (gpu_full_state ? full_state_bytes : (k_msg * per_col_state_bytes)) : 0ULL;

    // Can we hold the full 2*n_code Merkle heap in VRAM during the final chunk (zero extra leaves buffer)?
    bool gpu_full_tree =
        (min_chunk_ws + active_state_bytes + full_tree_bytes <= usable_vram);
    const uint64_t leaves_stage_bytes = gpu_full_tree ? full_tree_bytes : leaves_only_bytes;
    if (min_chunk_ws + active_state_bytes + leaves_stage_bytes > usable_vram) {
        return false;
    }

    // Pick largest power-of-2 coset batch G in [1 .. rate_inv] that fits cleanly in remaining VRAM!
    const uint64_t avail_for_chunk = usable_vram - active_state_bytes - leaves_stage_bytes - pm_bytes;
    const uint64_t chunk_cap_bytes = std::min<uint64_t>(avail_for_chunk, 40ULL << 30);
    uint32_t coset_batch = rate_inv;
    while (coset_batch > 1U) {
        const uint64_t ws = max_cr * (1ULL + 2ULL * static_cast<uint64_t>(coset_batch)) * row_k_bytes;
        const uint64_t st_b =
            (!gpu_full_state && multi_chunk)
                ? (static_cast<uint64_t>(coset_batch) * k_msg * per_col_state_bytes)
                : 0ULL;
        if (ws + st_b <= chunk_cap_bytes) {
            break;
        }
        coset_batch >>= 1U;
    }

    const KeyedBlake3Init ks = make_keyed_blake3_init(prf_seed);
    const uint32_t log_k_msg = log2_exact_u64(k_msg);
    const uint32_t log_rate_inv = log2_exact_u64(rate_inv);
    const uint32_t flags = (layout.is_ext ? 1U : 0U) | (layout.has_periodic_mask ? 2U : 0U);
    const uint64_t zk_mask = layout.has_periodic_mask ? (layout.n_zk_code - 1ULL) : 0ULL;
    const size_t active_len = static_cast<size_t>(std::min<uint64_t>(k_data + b_tail, k_msg));
    const bool skip_final_transpose = cw_out_optional.empty();

    ScopedCudaStream compute_stream(cudaStreamNonBlocking);
    ScopedCudaStream copy_stream(cudaStreamNonBlocking);

    DeviceBuf<T> d_full_data;
    if (keep_gpu_data) {
        d_full_data = DeviceBuf<T>(static_cast<size_t>(m_rows * k_data), "malloc commit d_full_data");
    }

    DeviceBuf<ExtField> d_pm;
    if (layout.has_periodic_mask) {
        d_pm = DeviceBuf<ExtField>(periodic_mask_cw.size(), "malloc commit d_pm");
        h2d_fast_stream(d_pm.get(), periodic_mask_cw.data(), periodic_mask_cw.size() * sizeof(ExtField),
                        copy_stream.get(), "H2D commit d_pm");
    }

    DeviceBuf<T> d_coeffs(static_cast<size_t>(max_cr * k_msg), "malloc commit d_coeffs");
    DeviceBuf<T> d_coset_cw(static_cast<size_t>(max_cr * coset_batch * k_msg), "malloc commit d_coset_cw");
    DeviceBuf<T> d_rs_scratch(static_cast<size_t>(max_cr * coset_batch * k_msg), "malloc commit d_rs_scratch");

    DeviceBuf<uint32_t> d_state_cv;
    std::vector<uint32_t> host_state_cv;
    const uint64_t state_stride = gpu_full_state ? n_code : (static_cast<uint64_t>(coset_batch) * k_msg);
    if (multi_chunk) {
        d_state_cv = DeviceBuf<uint32_t>(
            static_cast<size_t>(req_slots) * 8ULL * static_cast<size_t>(state_stride),
            "malloc commit d_state_cv");
        if (!gpu_full_state) {
            host_state_cv.resize(static_cast<size_t>(req_slots) * 8ULL * static_cast<size_t>(n_code));
        }
    }

    DeviceBuf<uint8_t> d_tree_buf;
    DeviceBuf<uint8_t> d_leaves_only;
    std::vector<T> h_cw_tmp;
    if (!cw_out_optional.empty()) {
        h_cw_tmp.resize(static_cast<size_t>(max_cr * coset_batch * k_msg));
    }

    // Pre-stage chunk 0 into d_full_data when keeping data resident (subsequent chunks overlap with GPU compute!).
    if (keep_gpu_data && !chunks.empty()) {
        const auto& ch0 = chunks[0];
        h2d_fast_stream(d_full_data.get() + static_cast<size_t>(ch0.row_start * k_data),
                        data_row_major.data() + static_cast<size_t>(ch0.row_start * k_data),
                        static_cast<size_t>(ch0.chunk_rows * k_data) * sizeof(T),
                        copy_stream.get(), "H2D commit data chunk0");
    }

    uint64_t bytes_hashed = 0ULL;
    for (size_t ci = 0; ci < chunks.size(); ++ci) {
        const auto& ch = chunks[ci];
        const uint64_t cr = ch.chunk_rows;
        const uint64_t chunk_bytes =
            (ch.is_first ? (layout.has_periodic_mask ? 88ULL : 64ULL) : 0ULL) + cr * sizeof(T);
        if (!ch.is_last) {
            ARCHZKP_CHECK(((bytes_hashed + chunk_bytes) % 64ULL) == 0ULL);
        }

        const uint32_t in_block_in_chunk =
            ch.is_first ? 0U : static_cast<uint32_t>((bytes_hashed >> 6U) & 15ULL);
        const uint32_t in_stack_len =
            ch.is_first ? 0U : host_popcount_u64(bytes_hashed >> 10U);
        const uint64_t next_bytes = bytes_hashed + chunk_bytes;
        const uint32_t out_block_in_chunk = static_cast<uint32_t>((next_bytes >> 6U) & 15ULL);
        const uint32_t out_stack_len = host_popcount_u64(next_bytes >> 10U);

        // Allocate leaves destination just in time for the final chunk
        uint8_t* d_leaves_dst = nullptr;
        if (ch.is_last) {
            if (gpu_full_tree) {
                d_tree_buf = DeviceBuf<uint8_t>(static_cast<size_t>(full_tree_bytes), "malloc commit d_tree");
                d_leaves_dst = d_tree_buf.get() + static_cast<size_t>(n_code) * 32ULL;
            } else {
                d_leaves_only = DeviceBuf<uint8_t>(static_cast<size_t>(leaves_only_bytes), "malloc commit d_leaves");
                d_leaves_dst = d_leaves_only.get();
            }
        }

        // 1. Acquire device pointer to compact [0..k_data) for chunk ci
        const T* d_chunk_in = nullptr;
        if (keep_gpu_data) {
            d_chunk_in = d_full_data.get() + static_cast<size_t>(ch.row_start * k_data);
        } else {
            if (ci > 0) {
                check_cuda(cudaStreamSynchronize(compute_stream.get()), "sync before reuse d_rs_scratch");
            }
            h2d_fast_stream(d_rs_scratch.get(), data_row_major.data() + static_cast<size_t>(ch.row_start * k_data),
                            static_cast<size_t>(cr * k_data) * sizeof(T), copy_stream.get(), "H2D commit data chunk");
            d_chunk_in = d_rs_scratch.get();
        }

        // 2. Unpack [0..k_data) and zero-pad [k_data+b_tail..k_msg) in d_coeffs on compute_stream
        {
            const uint64_t total_c = cr * k_msg;
            const unsigned grid = static_cast<unsigned>(std::min<uint64_t>((total_c + 255ULL) / 256ULL, 65535ULL));
            unpack_data_and_zero_pad_kernel<T><<<grid, 256, 0, compute_stream.get()>>>(
                d_chunk_in, d_coeffs.get(), cr, k_data, b_tail, k_msg);
            check_cuda(cudaGetLastError(), "unpack_data_and_zero_pad_kernel");
        }

        // 3. Fill deterministic keyed-BLAKE3 blinding tails [k_data .. k_data + b_tail) directly in-place on GPU!
        if (b_tail > 0ULL) {
            const uint64_t total_bl = cr * b_tail;
            const unsigned grid = static_cast<unsigned>(std::min<uint64_t>((total_bl + 255ULL) / 256ULL, 65535ULL));
            if constexpr (!kIsExt) {
                fill_strided_fp_blinders_kernel<<<grid, 256, 0, compute_stream.get()>>>(
                    ks, layout.tree_id, ch.row_start, cr, k_data, b_tail, k_msg, d_coeffs.get());
                check_cuda(cudaGetLastError(), "fill_strided_fp_blinders_kernel");
            } else {
                fill_strided_ext_blinders_kernel<<<grid, 256, 0, compute_stream.get()>>>(
                    ks, layout.tree_id, ch.row_start, cr, k_data, b_tail, k_msg, d_coeffs.get());
                check_cuda(cudaGetLastError(), "fill_strided_ext_blinders_kernel");
            }
        }

        if (!coeffs_out_optional.empty()) {
            check_cuda(cudaStreamSynchronize(compute_stream.get()), "sync before D2H coeffs");
            d2h_fast(coeffs_out_optional.data() + static_cast<size_t>(ch.row_start * k_msg),
                     d_coeffs.get(), static_cast<size_t>(cr * k_msg) * sizeof(T), "D2H commit cache coeffs");
        }

        // 4. Coset-batched fused in-VRAM RS encode + coalesced BLAKE3-256 leaf hashing on compute_stream!
        for (uint32_t c0 = 0U; c0 < rate_inv; c0 += coset_batch) {
            const uint32_t gc_cnt = std::min<uint32_t>(coset_batch, rate_inv - c0);
            uint32_t out_log_n1 = 0U;
            uint32_t out_log_n2 = log_k_msg;
            if constexpr (!kIsExt) {
                cuda_rs_encode_cosets_device_fused_fp(
                    d_coeffs.get(), static_cast<size_t>(cr), active_len, static_cast<size_t>(k_msg),
                    rate_inv, c0, gc_cnt, d_coset_cw.get(), d_rs_scratch.get(),
                    skip_final_transpose, out_log_n1, out_log_n2, compute_stream.get());
            } else {
                cuda_rs_encode_cosets_device_fused_ext(
                    d_coeffs.get(), static_cast<size_t>(cr), active_len, static_cast<size_t>(k_msg),
                    rate_inv, c0, gc_cnt, d_coset_cw.get(), d_rs_scratch.get(),
                    skip_final_transpose, out_log_n1, out_log_n2, compute_stream.get());
            }

            if (!cw_out_optional.empty()) {
                check_cuda(cudaStreamSynchronize(compute_stream.get()), "sync before D2H cw");
                const size_t n_elems = static_cast<size_t>(cr) * static_cast<size_t>(gc_cnt) * static_cast<size_t>(k_msg);
                check_cuda(cudaMemcpy(h_cw_tmp.data(), d_coset_cw.get(), n_elems * sizeof(T), cudaMemcpyDeviceToHost),
                           "D2H commit cache cw");
                for (uint64_t r = 0; r < cr; ++r) {
                    T* dst_row = cw_out_optional.data() + static_cast<size_t>((ch.row_start + r) * n_code);
                    for (uint32_t gc = 0; gc < gc_cnt; ++gc) {
                        const T* src = h_cw_tmp.data() + static_cast<size_t>((r * gc_cnt + gc) * k_msg);
                        const uint32_t c = c0 + gc;
                        for (uint64_t q = 0; q < k_msg; ++q) {
                            dst_row[static_cast<size_t>(q * rate_inv + c)] = src[static_cast<size_t>(q)];
                        }
                    }
                }
            }

            if (multi_chunk && !gpu_full_state && !ch.is_first) {
                check_cuda(cudaStreamSynchronize(compute_stream.get()), "sync before H2D state");
                const size_t slice_cols = static_cast<size_t>(gc_cnt) * static_cast<size_t>(k_msg);
                const size_t host_off = static_cast<size_t>(c0) * static_cast<size_t>(k_msg);
                if (in_block_in_chunk > 0U) {
                    for (int w = 0; w < 8; ++w) {
                        h2d_fast_stream(d_state_cv.get() + static_cast<size_t>(w) * static_cast<size_t>(state_stride),
                                        host_state_cv.data() + static_cast<size_t>(w) * static_cast<size_t>(n_code) + host_off,
                                        slice_cols * sizeof(uint32_t), compute_stream.get(), "H2D commit state_cv slot0");
                    }
                }
                for (uint32_t s = 0U; s < in_stack_len; ++s) {
                    const size_t slot_base = static_cast<size_t>(s + 1U) * 8ULL;
                    for (int w = 0; w < 8; ++w) {
                        h2d_fast_stream(d_state_cv.get() + (slot_base + static_cast<size_t>(w)) * static_cast<size_t>(state_stride),
                                        host_state_cv.data() + (slot_base + static_cast<size_t>(w)) * static_cast<size_t>(n_code) + host_off,
                                        slice_cols * sizeof(uint32_t), compute_stream.get(), "H2D commit state_cv stack");
                    }
                }
            }

            const uint64_t total_cols = static_cast<uint64_t>(gc_cnt) * k_msg;
            if constexpr (!kIsExt) {
                if (req_slots <= 1U) {
                    const unsigned hgrid = static_cast<unsigned>((total_cols + 255ULL) / 256ULL);
                    hash_master_cosets_chunk_fp_kernel<0, 256><<<hgrid, 256, 0, compute_stream.get()>>>(
                        layout.tree_id, flags, m_rows, k_msg, log_k_msg, out_log_n1, out_log_n2, log_rate_inv, n_code,
                        c0, gc_cnt, state_stride, !gpu_full_state, zk_mask, layout.has_periodic_mask,
                        cr, ch.is_first, ch.is_last, bytes_hashed, ks,
                        d_coset_cw.get(), d_pm.get(), d_state_cv.get(), d_leaves_dst);
                } else if (req_slots <= 7U) {
                    const unsigned hgrid = static_cast<unsigned>((total_cols + 127ULL) / 128ULL);
                    hash_master_cosets_chunk_fp_kernel<6, 128><<<hgrid, 128, 0, compute_stream.get()>>>(
                        layout.tree_id, flags, m_rows, k_msg, log_k_msg, out_log_n1, out_log_n2, log_rate_inv, n_code,
                        c0, gc_cnt, state_stride, !gpu_full_state, zk_mask, layout.has_periodic_mask,
                        cr, ch.is_first, ch.is_last, bytes_hashed, ks,
                        d_coset_cw.get(), d_pm.get(), d_state_cv.get(), d_leaves_dst);
                } else {
                    const unsigned hgrid = static_cast<unsigned>((total_cols + 63ULL) / 64ULL);
                    hash_master_cosets_chunk_fp_kernel<14, 64><<<hgrid, 64, 0, compute_stream.get()>>>(
                        layout.tree_id, flags, m_rows, k_msg, log_k_msg, out_log_n1, out_log_n2, log_rate_inv, n_code,
                        c0, gc_cnt, state_stride, !gpu_full_state, zk_mask, layout.has_periodic_mask,
                        cr, ch.is_first, ch.is_last, bytes_hashed, ks,
                        d_coset_cw.get(), d_pm.get(), d_state_cv.get(), d_leaves_dst);
                }
                check_cuda(cudaGetLastError(), "hash_master_cosets_chunk_fp_kernel");
            } else {
                if (req_slots <= 1U) {
                    const unsigned hgrid = static_cast<unsigned>((total_cols + 255ULL) / 256ULL);
                    hash_master_cosets_chunk_ext_kernel<0, 256><<<hgrid, 256, 0, compute_stream.get()>>>(
                        layout.tree_id, flags, m_rows, k_msg, log_k_msg, out_log_n1, out_log_n2, log_rate_inv, n_code,
                        c0, gc_cnt, state_stride, !gpu_full_state, zk_mask, layout.has_periodic_mask,
                        cr, ch.is_first, ch.is_last, bytes_hashed, ks,
                        d_coset_cw.get(), d_pm.get(), d_state_cv.get(), d_leaves_dst);
                } else if (req_slots <= 7U) {
                    const unsigned hgrid = static_cast<unsigned>((total_cols + 127ULL) / 128ULL);
                    hash_master_cosets_chunk_ext_kernel<6, 128><<<hgrid, 128, 0, compute_stream.get()>>>(
                        layout.tree_id, flags, m_rows, k_msg, log_k_msg, out_log_n1, out_log_n2, log_rate_inv, n_code,
                        c0, gc_cnt, state_stride, !gpu_full_state, zk_mask, layout.has_periodic_mask,
                        cr, ch.is_first, ch.is_last, bytes_hashed, ks,
                        d_coset_cw.get(), d_pm.get(), d_state_cv.get(), d_leaves_dst);
                } else {
                    const unsigned hgrid = static_cast<unsigned>((total_cols + 63ULL) / 64ULL);
                    hash_master_cosets_chunk_ext_kernel<14, 64><<<hgrid, 64, 0, compute_stream.get()>>>(
                        layout.tree_id, flags, m_rows, k_msg, log_k_msg, out_log_n1, out_log_n2, log_rate_inv, n_code,
                        c0, gc_cnt, state_stride, !gpu_full_state, zk_mask, layout.has_periodic_mask,
                        cr, ch.is_first, ch.is_last, bytes_hashed, ks,
                        d_coset_cw.get(), d_pm.get(), d_state_cv.get(), d_leaves_dst);
                }
                check_cuda(cudaGetLastError(), "hash_master_cosets_chunk_ext_kernel");
            }

            if (multi_chunk && !gpu_full_state && !ch.is_last) {
                check_cuda(cudaStreamSynchronize(compute_stream.get()), "sync hash before state D2H");
                const size_t slice_cols = static_cast<size_t>(gc_cnt) * static_cast<size_t>(k_msg);
                const size_t host_off = static_cast<size_t>(c0) * static_cast<size_t>(k_msg);
                if (out_block_in_chunk > 0U) {
                    for (int w = 0; w < 8; ++w) {
                        d2h_fast(host_state_cv.data() + static_cast<size_t>(w) * static_cast<size_t>(n_code) + host_off,
                                 d_state_cv.get() + static_cast<size_t>(w) * static_cast<size_t>(state_stride),
                                 slice_cols * sizeof(uint32_t), "D2H commit state_cv slot0");
                    }
                }
                for (uint32_t s = 0U; s < out_stack_len; ++s) {
                    const size_t slot_base = static_cast<size_t>(s + 1U) * 8ULL;
                    for (int w = 0; w < 8; ++w) {
                        d2h_fast(host_state_cv.data() + (slot_base + static_cast<size_t>(w)) * static_cast<size_t>(n_code) + host_off,
                                 d_state_cv.get() + (slot_base + static_cast<size_t>(w)) * static_cast<size_t>(state_stride),
                                 slice_cols * sizeof(uint32_t), "D2H commit state_cv stack");
                    }
                }
            }
        }

        // Overlap next chunk's pinned H2D on copy_stream while GPU executes chunk ci on compute_stream!
        if (keep_gpu_data && (ci + 1 < chunks.size())) {
            const auto& ch_next = chunks[ci + 1];
            h2d_fast_stream(d_full_data.get() + static_cast<size_t>(ch_next.row_start * k_data),
                            data_row_major.data() + static_cast<size_t>(ch_next.row_start * k_data),
                            static_cast<size_t>(ch_next.chunk_rows * k_data) * sizeof(T),
                            copy_stream.get(), "H2D commit data next chunk");
        }

        bytes_hashed = next_bytes;
    }

    // Free all chunk working buffers BEFORE building the Merkle tree!
    check_cuda(cudaStreamSynchronize(compute_stream.get()), "sync commit leaf hash");
    d_state_cv.reset();
    d_coeffs.reset();
    d_coset_cw.reset();
    d_rs_scratch.reset();
    d_pm.reset();
    host_state_cv.clear();
    host_state_cv.shrink_to_fit();

    result_out.host_tree_nodes.clear();
    result_out.host_tree_nodes_aligned.reset();
    result_out.gpu_tree_nodes.reset();
    result_out.gpu_data.reset();
    if (keep_gpu_data) {
        result_out.gpu_data = make_gpu_buf_shared(d_full_data.release());
    }

    // Now that chunk buffers & BLAKE3 state are freed, promote leaves-only into full in-VRAM Merkle heap if VRAM allows!
    if (!gpu_full_tree && static_cast<uint64_t>(cuda_query_free_vram_bytes()) >= full_tree_bytes + (1ULL << 30)) {
        d_tree_buf = DeviceBuf<uint8_t>(static_cast<size_t>(full_tree_bytes), "malloc commit promote d_tree");
        check_cuda(cudaMemcpy(d_tree_buf.get() + static_cast<size_t>(n_code) * 32ULL,
                              d_leaves_only.get(), static_cast<size_t>(leaves_only_bytes),
                              cudaMemcpyDeviceToDevice),
                   "D2D commit promote leaves");
        d_leaves_only.reset();
        gpu_full_tree = true;
    }

    if (gpu_full_tree) {
        result_out.root = build_merkle_inplace_device(d_tree_buf.get(), n_code);
        const uint64_t free_now = static_cast<uint64_t>(cuda_query_free_vram_bytes());
        // Preserve >= 36 GiB free VRAM when keeping large (>= 16 GiB) Merkle heaps (e.g. 1B T>=128 n_code=2^29)
        // since dynamic rebuilt=1..4 GPU LogUp-GKR & streaming JaggedReduction fit cleanly in <= 32 GiB!
        const uint64_t tree_keep_floor = (full_tree_bytes >= (16ULL << 30)) ? (36ULL << 30) : (24ULL << 30);
        const bool keep_gpu =
            allow_gpu_resident_tree && (n_code >= (1ULL << 20)) && (free_now >= tree_keep_floor);
        if (keep_gpu) {
            result_out.gpu_tree_nodes = make_gpu_buf_shared(d_tree_buf.release());
        } else if (full_tree_bytes >= (16ULL << 20)) {
            result_out.host_tree_nodes_aligned = AlignedDigestBuffer(static_cast<size_t>(2ULL * n_code), false);
            result_out.host_tree_nodes_aligned[0] = Digest256{};
            d2h_fast(result_out.host_tree_nodes_aligned.data() + 1, d_tree_buf.get() + 32ULL,
                     static_cast<size_t>(2ULL * n_code - 1ULL) * 32ULL, "D2H commit tree_nodes");
        } else {
            result_out.host_tree_nodes.resize(static_cast<size_t>(2ULL * n_code));
            result_out.host_tree_nodes[0] = Digest256{};
            d2h_fast(result_out.host_tree_nodes.data() + 1, d_tree_buf.get() + 32ULL,
                     static_cast<size_t>(2ULL * n_code - 1ULL) * 32ULL, "D2H commit tree_nodes");
        }
    } else if (full_tree_bytes >= (16ULL << 20)) {
        result_out.host_tree_nodes_aligned = AlignedDigestBuffer(static_cast<size_t>(2ULL * n_code), false);
        d2h_fast(result_out.host_tree_nodes_aligned.data() + static_cast<size_t>(n_code), d_leaves_only.get(),
                 static_cast<size_t>(n_code) * 32ULL, "D2H commit leaves");
        d_leaves_only.reset();
        result_out.root = build_merkle_tiled_in_host_heap(result_out.host_tree_nodes_aligned.span(), n_code);
    } else {
        // Copy d_leaves_only directly into host_tree_nodes[n_code .. 2*n_code) (zero duplicate leaves vector!)
        result_out.host_tree_nodes.resize(static_cast<size_t>(2ULL * n_code));
        d2h_fast(result_out.host_tree_nodes.data() + static_cast<size_t>(n_code), d_leaves_only.get(),
                 static_cast<size_t>(n_code) * 32ULL, "D2H commit leaves");
        d_leaves_only.reset();
        result_out.root = build_merkle_tiled_in_host_heap(result_out.host_tree_nodes, n_code);
    }
    return true;
}

}  // namespace

bool cuda_commit_master_tree_fp(const JointMatrixLayout& layout,
                                const Seed256& prf_seed,
                                std::span<const Fp> data_fp_row_major,
                                std::span<const ExtField> periodic_mask_cw,
                                std::span<Fp> coeffs_out_optional,
                                std::span<Fp> cw_out_optional,
                                bool allow_gpu_resident_tree,
                                GpuCommitResult& result_out,
                                bool allow_gpu_resident_data) {
    return cuda_commit_master_tree_impl<Fp>(
        layout, prf_seed, data_fp_row_major, periodic_mask_cw,
        coeffs_out_optional, cw_out_optional, allow_gpu_resident_tree, result_out, allow_gpu_resident_data);
}

bool cuda_commit_master_tree_ext(const JointMatrixLayout& layout,
                                 const Seed256& prf_seed,
                                 std::span<const ExtField> data_ext_row_major,
                                 std::span<const ExtField> periodic_mask_cw,
                                 std::span<ExtField> coeffs_out_optional,
                                 std::span<ExtField> cw_out_optional,
                                 bool allow_gpu_resident_tree,
                                 GpuCommitResult& result_out,
                                 bool allow_gpu_resident_data) {
    return cuda_commit_master_tree_impl<ExtField>(
        layout, prf_seed, data_ext_row_major, periodic_mask_cw,
        coeffs_out_optional, cw_out_optional, allow_gpu_resident_tree, result_out, allow_gpu_resident_data);
}

bool cuda_commit_aux_tree_ext(uint32_t tree_tag,
                              uint32_t num_rows,
                              uint64_t k_msg,
                              uint32_t rate_inv,
                              const Seed256& prf_seed,
                              std::span<const ExtField> h_coeffs,
                              const ExtField* d_coeffs_opt,
                              std::span<ExtField> cw_out_optional,
                              bool allow_gpu_resident_tree,
                              GpuCommitResult& result_out) {
    const uint64_t n_code = k_msg * static_cast<uint64_t>(rate_inv);
    if (num_rows == 0U || k_msg < 2ULL || n_code < 16ULL) {
        return false;
    }
    const uint64_t total_leaf_bytes = 48ULL + static_cast<uint64_t>(num_rows) * 24ULL;
    const uint32_t req_slots = compute_blake3_state_slots(total_leaf_bytes);
    if (req_slots > kMaxB3StackDepth + 1U) {
        return false;
    }

    const uint64_t free_vram = static_cast<uint64_t>(cuda_query_free_vram_bytes());
    constexpr uint64_t kHeadroom = 1ULL << 30;
    if (free_vram <= kHeadroom + (256ULL << 20)) return false;
    const uint64_t usable = free_vram - kHeadroom;

    const uint64_t coeffs_bytes = static_cast<uint64_t>(num_rows) * k_msg * sizeof(ExtField);
    const uint64_t own_coeffs_bytes = (d_coeffs_opt != nullptr) ? 0ULL : coeffs_bytes;
    const uint64_t full_tree_bytes = 2ULL * n_code * 32ULL;
    const uint64_t leaves_only_bytes = n_code * 32ULL;
    const uint64_t min_ws = own_coeffs_bytes + 2ULL * coeffs_bytes;
    if (min_ws + leaves_only_bytes > usable) return false;

    const bool gpu_full_tree = (min_ws + full_tree_bytes <= usable);
    const uint64_t tree_stage_bytes = gpu_full_tree ? full_tree_bytes : leaves_only_bytes;
    const uint64_t avail_for_cw = usable - own_coeffs_bytes - tree_stage_bytes;
    uint32_t coset_batch = rate_inv;
    while (coset_batch > 1U && 2ULL * static_cast<uint64_t>(coset_batch) * coeffs_bytes > std::min<uint64_t>(avail_for_cw, 8ULL << 30)) {
        coset_batch >>= 1U;
    }

    DeviceBuf<ExtField> d_coeffs_owner;
    const ExtField* d_coeffs = d_coeffs_opt;
    if (d_coeffs == nullptr) {
        ARCHZKP_CHECK(h_coeffs.size() == static_cast<size_t>(num_rows) * static_cast<size_t>(k_msg));
        d_coeffs_owner = DeviceBuf<ExtField>(h_coeffs.size(), "malloc aux d_coeffs");
        h2d_fast(d_coeffs_owner.get(), h_coeffs.data(), h_coeffs.size() * sizeof(ExtField), "H2D aux d_coeffs");
        d_coeffs = d_coeffs_owner.get();
    }

    DeviceBuf<ExtField> d_coset_cw(static_cast<size_t>(num_rows) * coset_batch * static_cast<size_t>(k_msg),
                                   "malloc aux d_coset_cw");
    DeviceBuf<ExtField> d_rs_scratch(static_cast<size_t>(num_rows) * coset_batch * static_cast<size_t>(k_msg),
                                     "malloc aux d_rs_scratch");

    DeviceBuf<uint8_t> d_tree_buf;
    DeviceBuf<uint8_t> d_leaves_only;
    uint8_t* d_leaves_dst = nullptr;
    if (gpu_full_tree) {
        d_tree_buf = DeviceBuf<uint8_t>(static_cast<size_t>(full_tree_bytes), "malloc aux d_tree");
        d_leaves_dst = d_tree_buf.get() + static_cast<size_t>(n_code) * 32ULL;
    } else {
        d_leaves_only = DeviceBuf<uint8_t>(static_cast<size_t>(leaves_only_bytes), "malloc aux d_leaves");
        d_leaves_dst = d_leaves_only.get();
    }

    std::vector<ExtField> h_cw_tmp;
    if (!cw_out_optional.empty()) {
        h_cw_tmp.resize(static_cast<size_t>(num_rows) * coset_batch * static_cast<size_t>(k_msg));
    }

    const KeyedBlake3Init ks = make_keyed_blake3_init(prf_seed);
    const uint32_t log_k_msg = log2_exact_u64(k_msg);
    const uint32_t log_rate_inv = log2_exact_u64(rate_inv);

    const bool skip_final_transpose = cw_out_optional.empty();
    for (uint32_t c0 = 0U; c0 < rate_inv; c0 += coset_batch) {
        const uint32_t gc_cnt = std::min<uint32_t>(coset_batch, rate_inv - c0);
        uint32_t out_log_n1 = 0U;
        uint32_t out_log_n2 = log_k_msg;
        cuda_rs_encode_cosets_device_fused_ext(
            d_coeffs, num_rows, static_cast<size_t>(k_msg), static_cast<size_t>(k_msg), rate_inv,
            c0, gc_cnt, d_coset_cw.get(), d_rs_scratch.get(), skip_final_transpose,
            out_log_n1, out_log_n2, nullptr);

        if (!cw_out_optional.empty()) {
            const size_t n_elems = static_cast<size_t>(num_rows) * gc_cnt * static_cast<size_t>(k_msg);
            check_cuda(cudaMemcpy(h_cw_tmp.data(), d_coset_cw.get(), n_elems * sizeof(ExtField), cudaMemcpyDeviceToHost),
                       "D2H aux cache cw");
            for (uint32_t r = 0; r < num_rows; ++r) {
                ExtField* dst_row = cw_out_optional.data() + static_cast<size_t>(r) * static_cast<size_t>(n_code);
                for (uint32_t gc = 0; gc < gc_cnt; ++gc) {
                    const ExtField* src = h_cw_tmp.data() + static_cast<size_t>((static_cast<uint64_t>(r) * gc_cnt + gc) * k_msg);
                    const uint32_t c = c0 + gc;
                    for (uint64_t q = 0; q < k_msg; ++q) {
                        dst_row[static_cast<size_t>(q * rate_inv + c)] = src[static_cast<size_t>(q)];
                    }
                }
            }
        }

        const uint64_t total_cols = static_cast<uint64_t>(gc_cnt) * k_msg;
        if (req_slots <= 1U) {
            const unsigned hgrid = static_cast<unsigned>((total_cols + 255ULL) / 256ULL);
            hash_aux_cosets_ext_kernel<0, 256><<<hgrid, 256>>>(
                tree_tag, num_rows, k_msg, log_k_msg, out_log_n1, out_log_n2, log_rate_inv, n_code,
                c0, gc_cnt, ks, d_coset_cw.get(), d_leaves_dst);
        } else if (req_slots <= 7U) {
            const unsigned hgrid = static_cast<unsigned>((total_cols + 127ULL) / 128ULL);
            hash_aux_cosets_ext_kernel<6, 128><<<hgrid, 128>>>(
                tree_tag, num_rows, k_msg, log_k_msg, out_log_n1, out_log_n2, log_rate_inv, n_code,
                c0, gc_cnt, ks, d_coset_cw.get(), d_leaves_dst);
        } else {
            const unsigned hgrid = static_cast<unsigned>((total_cols + 63ULL) / 64ULL);
            hash_aux_cosets_ext_kernel<14, 64><<<hgrid, 64>>>(
                tree_tag, num_rows, k_msg, log_k_msg, out_log_n1, out_log_n2, log_rate_inv, n_code,
                c0, gc_cnt, ks, d_coset_cw.get(), d_leaves_dst);
        }
        check_cuda(cudaGetLastError(), "hash_aux_cosets_ext_kernel");
    }

    check_cuda(cudaDeviceSynchronize(), "sync aux leaf hash");
    d_coset_cw.reset();
    d_rs_scratch.reset();
    d_coeffs_owner.reset();

    result_out.host_tree_nodes.clear();
    result_out.host_tree_nodes_aligned.reset();
    result_out.gpu_tree_nodes.reset();

    bool aux_gpu_full_tree = gpu_full_tree;
    if (!aux_gpu_full_tree && static_cast<uint64_t>(cuda_query_free_vram_bytes()) >= full_tree_bytes + (1ULL << 30)) {
        d_tree_buf = DeviceBuf<uint8_t>(static_cast<size_t>(full_tree_bytes), "malloc aux promote d_tree");
        check_cuda(cudaMemcpy(d_tree_buf.get() + static_cast<size_t>(n_code) * 32ULL,
                              d_leaves_only.get(), static_cast<size_t>(leaves_only_bytes),
                              cudaMemcpyDeviceToDevice),
                   "D2D aux promote leaves");
        d_leaves_only.reset();
        aux_gpu_full_tree = true;
    }

    if (aux_gpu_full_tree) {
        result_out.root = build_merkle_inplace_device(d_tree_buf.get(), n_code);
        const uint64_t free_now = static_cast<uint64_t>(cuda_query_free_vram_bytes());
        const bool keep_gpu =
            allow_gpu_resident_tree && (n_code >= (1ULL << 20)) && (free_now >= (16ULL << 30));
        if (keep_gpu) {
            result_out.gpu_tree_nodes = make_gpu_buf_shared(d_tree_buf.release());
        } else if (full_tree_bytes >= (16ULL << 20)) {
            result_out.host_tree_nodes_aligned = AlignedDigestBuffer(static_cast<size_t>(2ULL * n_code), false);
            result_out.host_tree_nodes_aligned[0] = Digest256{};
            d2h_fast(result_out.host_tree_nodes_aligned.data() + 1, d_tree_buf.get() + 32ULL,
                     static_cast<size_t>(2ULL * n_code - 1ULL) * 32ULL, "D2H aux tree_nodes");
        } else {
            result_out.host_tree_nodes.resize(static_cast<size_t>(2ULL * n_code));
            result_out.host_tree_nodes[0] = Digest256{};
            d2h_fast(result_out.host_tree_nodes.data() + 1, d_tree_buf.get() + 32ULL,
                     static_cast<size_t>(2ULL * n_code - 1ULL) * 32ULL, "D2H aux tree_nodes");
        }
    } else if (full_tree_bytes >= (16ULL << 20)) {
        result_out.host_tree_nodes_aligned = AlignedDigestBuffer(static_cast<size_t>(2ULL * n_code), false);
        d2h_fast(result_out.host_tree_nodes_aligned.data() + static_cast<size_t>(n_code), d_leaves_only.get(),
                 static_cast<size_t>(n_code) * 32ULL, "D2H aux leaves");
        d_leaves_only.reset();
        result_out.root = build_merkle_tiled_in_host_heap(result_out.host_tree_nodes_aligned.span(), n_code);
    } else {
        result_out.host_tree_nodes.resize(static_cast<size_t>(2ULL * n_code));
        d2h_fast(result_out.host_tree_nodes.data() + static_cast<size_t>(n_code), d_leaves_only.get(),
                 static_cast<size_t>(n_code) * 32ULL, "D2H aux leaves");
        d_leaves_only.reset();
        result_out.root = build_merkle_tiled_in_host_heap(result_out.host_tree_nodes, n_code);
    }
    return true;
}

bool cuda_commit_aux_b0_b1_ext(uint32_t tree_tag,
                               uint64_t k_msg,
                               uint64_t k_zk,
                               uint32_t rate_inv,
                               const Seed256& prf_seed,
                               std::span<const ExtField> h_b0_coeffs,
                               const ExtField* d_b0_coeffs_opt,
                               std::span<const ExtField> h_b1_cw,
                               std::span<ExtField> cw_out_optional,
                               bool allow_gpu_resident_tree,
                               GpuCommitResult& result_out,
                               uint64_t min_free_after_keep_gpu,
                               bool allow_drop_tree_nodes) {
    const uint64_t n_code = k_msg * static_cast<uint64_t>(rate_inv);
    if (k_msg < 2ULL || n_code < 256ULL) {
        return false;
    }
    const bool has_b1 = !h_b1_cw.empty();
    const uint64_t n_zk_code = has_b1 ? (k_zk * static_cast<uint64_t>(rate_inv)) : 0ULL;
    if (has_b1) {
        ARCHZKP_CHECK(h_b1_cw.size() == static_cast<size_t>(n_zk_code));
    }

    const uint64_t free_vram = static_cast<uint64_t>(cuda_query_free_vram_bytes());
    constexpr uint64_t kHeadroom = 1ULL << 30;
    if (free_vram <= kHeadroom + (256ULL << 20)) return false;
    const uint64_t usable = free_vram - kHeadroom;

    const uint64_t row_bytes = k_msg * sizeof(ExtField);
    const uint64_t own_b0_bytes = (d_b0_coeffs_opt != nullptr) ? 0ULL : row_bytes;
    const uint64_t b1_bytes = has_b1 ? (n_zk_code * sizeof(ExtField)) : 0ULL;
    const uint64_t full_tree_bytes = 2ULL * n_code * 32ULL;
    const uint64_t leaves_only_bytes = n_code * 32ULL;
    const uint64_t min_ws = own_b0_bytes + b1_bytes + 2ULL * row_bytes;
    if (min_ws + leaves_only_bytes > usable) return false;

    const bool gpu_full_tree = (min_ws + full_tree_bytes <= usable);
    const uint64_t tree_stage_bytes = gpu_full_tree ? full_tree_bytes : leaves_only_bytes;
    const uint64_t avail_for_cw = usable - own_b0_bytes - b1_bytes - tree_stage_bytes;
    uint32_t coset_batch = rate_inv;
    while (coset_batch > 1U && 2ULL * static_cast<uint64_t>(coset_batch) * row_bytes > std::min<uint64_t>(avail_for_cw, 8ULL << 30)) {
        coset_batch >>= 1U;
    }

    DeviceBuf<ExtField> d_b0_owner;
    const ExtField* d_b0 = d_b0_coeffs_opt;
    if (d_b0 == nullptr) {
        ARCHZKP_CHECK(h_b0_coeffs.size() == static_cast<size_t>(k_msg));
        d_b0_owner = DeviceBuf<ExtField>(static_cast<size_t>(k_msg), "malloc b0 d_coeffs");
        h2d_fast(d_b0_owner.get(), h_b0_coeffs.data(), static_cast<size_t>(k_msg) * sizeof(ExtField), "H2D b0 d_coeffs");
        d_b0 = d_b0_owner.get();
    }

    DeviceBuf<ExtField> d_b1_cw;
    if (has_b1) {
        d_b1_cw = DeviceBuf<ExtField>(h_b1_cw.size(), "malloc b1 d_cw");
        h2d_fast(d_b1_cw.get(), h_b1_cw.data(), h_b1_cw.size() * sizeof(ExtField), "H2D b1 d_cw");
    }

    DeviceBuf<ExtField> d_coset_cw(static_cast<size_t>(coset_batch) * static_cast<size_t>(k_msg), "malloc b0 d_coset_cw");
    DeviceBuf<ExtField> d_rs_scratch(static_cast<size_t>(coset_batch) * static_cast<size_t>(k_msg), "malloc b0 d_rs_scratch");

    DeviceBuf<uint8_t> d_tree_buf;
    DeviceBuf<uint8_t> d_leaves_only;
    uint8_t* d_leaves_dst = nullptr;
    if (gpu_full_tree) {
        d_tree_buf = DeviceBuf<uint8_t>(static_cast<size_t>(full_tree_bytes), "malloc b0 d_tree");
        d_leaves_dst = d_tree_buf.get() + static_cast<size_t>(n_code) * 32ULL;
    } else {
        d_leaves_only = DeviceBuf<uint8_t>(static_cast<size_t>(leaves_only_bytes), "malloc b0 d_leaves");
        d_leaves_dst = d_leaves_only.get();
    }

    std::vector<ExtField> h_cw_tmp;
    if (!cw_out_optional.empty()) {
        h_cw_tmp.resize(static_cast<size_t>(coset_batch) * static_cast<size_t>(k_msg));
    }

    const KeyedBlake3Init ks = make_keyed_blake3_init(prf_seed);
    const uint32_t log_k_msg = log2_exact_u64(k_msg);
    const uint32_t log_rate_inv = log2_exact_u64(rate_inv);
    const uint64_t zk_mask = has_b1 ? (n_zk_code - 1ULL) : 0ULL;

    const bool skip_final_transpose = cw_out_optional.empty();
    for (uint32_t c0 = 0U; c0 < rate_inv; c0 += coset_batch) {
        const uint32_t gc_cnt = std::min<uint32_t>(coset_batch, rate_inv - c0);
        uint32_t out_log_n1 = 0U;
        uint32_t out_log_n2 = log_k_msg;
        cuda_rs_encode_cosets_device_fused_ext(
            d_b0, 1, static_cast<size_t>(k_msg), static_cast<size_t>(k_msg), rate_inv,
            c0, gc_cnt, d_coset_cw.get(), d_rs_scratch.get(), skip_final_transpose,
            out_log_n1, out_log_n2, nullptr);

        if (!cw_out_optional.empty()) {
            const size_t n_elems = static_cast<size_t>(gc_cnt) * static_cast<size_t>(k_msg);
            check_cuda(cudaMemcpy(h_cw_tmp.data(), d_coset_cw.get(), n_elems * sizeof(ExtField), cudaMemcpyDeviceToHost),
                       "D2H b0 cache cw");
            for (uint32_t gc = 0; gc < gc_cnt; ++gc) {
                const ExtField* src = h_cw_tmp.data() + static_cast<size_t>(gc) * static_cast<size_t>(k_msg);
                const uint32_t c = c0 + gc;
                for (uint64_t q = 0; q < k_msg; ++q) {
                    cw_out_optional[static_cast<size_t>(q * rate_inv + c)] = src[static_cast<size_t>(q)];
                }
            }
        }

        const uint64_t total_cols = static_cast<uint64_t>(gc_cnt) * k_msg;
        const unsigned hgrid = static_cast<unsigned>((total_cols + 255ULL) / 256ULL);
        hash_aux_b0_b1_cosets_ext_kernel<<<hgrid, 256>>>(
            tree_tag, has_b1, zk_mask, k_msg, log_k_msg, out_log_n1, out_log_n2, log_rate_inv, n_code,
            c0, gc_cnt, ks, d_coset_cw.get(), d_b1_cw.get(), d_leaves_dst);
        check_cuda(cudaGetLastError(), "hash_aux_b0_b1_cosets_ext_kernel");
    }

    if (!cw_out_optional.empty() && has_b1) {
        ExtField* dst_b1 = cw_out_optional.data() + static_cast<size_t>(n_code);
        for (uint64_t col = 0; col < n_code; ++col) {
            dst_b1[static_cast<size_t>(col)] = h_b1_cw[static_cast<size_t>(col & zk_mask)];
        }
    }

    check_cuda(cudaDeviceSynchronize(), "sync b0_b1 leaf hash");
    d_coset_cw.reset();
    d_rs_scratch.reset();
    d_b1_cw.reset();
    d_b0_owner.reset();

    result_out.host_tree_nodes.clear();
    result_out.host_tree_nodes_aligned.reset();
    result_out.gpu_tree_nodes.reset();

    bool b0_gpu_full_tree = gpu_full_tree;
    if (!b0_gpu_full_tree && static_cast<uint64_t>(cuda_query_free_vram_bytes()) >= full_tree_bytes + (1ULL << 30)) {
        d_tree_buf = DeviceBuf<uint8_t>(static_cast<size_t>(full_tree_bytes), "malloc b0 promote d_tree");
        check_cuda(cudaMemcpy(d_tree_buf.get() + static_cast<size_t>(n_code) * 32ULL,
                              d_leaves_only.get(), static_cast<size_t>(leaves_only_bytes),
                              cudaMemcpyDeviceToDevice),
                   "D2D b0 promote leaves");
        d_leaves_only.reset();
        b0_gpu_full_tree = true;
    }

    if (b0_gpu_full_tree) {
        result_out.root = build_merkle_inplace_device(d_tree_buf.get(), n_code);
        const uint64_t free_now = static_cast<uint64_t>(cuda_query_free_vram_bytes());
        const bool keep_gpu =
            allow_gpu_resident_tree && (n_code >= (1ULL << 20)) && (free_now >= min_free_after_keep_gpu);
        if (keep_gpu) {
            result_out.gpu_tree_nodes = make_gpu_buf_shared(d_tree_buf.release());
        } else if (!allow_drop_tree_nodes) {
            if (full_tree_bytes >= (16ULL << 20)) {
                result_out.host_tree_nodes_aligned = AlignedDigestBuffer(static_cast<size_t>(2ULL * n_code), false);
                result_out.host_tree_nodes_aligned[0] = Digest256{};
                d2h_fast(result_out.host_tree_nodes_aligned.data() + 1, d_tree_buf.get() + 32ULL,
                         static_cast<size_t>(2ULL * n_code - 1ULL) * 32ULL, "D2H b0 tree_nodes");
            } else {
                result_out.host_tree_nodes.resize(static_cast<size_t>(2ULL * n_code));
                result_out.host_tree_nodes[0] = Digest256{};
                d2h_fast(result_out.host_tree_nodes.data() + 1, d_tree_buf.get() + 32ULL,
                         static_cast<size_t>(2ULL * n_code - 1ULL) * 32ULL, "D2H b0 tree_nodes");
            }
        }
    } else if (full_tree_bytes >= (16ULL << 20)) {
        AlignedDigestBuffer tmp_heap(static_cast<size_t>(2ULL * n_code), false);
        d2h_fast(tmp_heap.data() + static_cast<size_t>(n_code), d_leaves_only.get(),
                 static_cast<size_t>(n_code) * 32ULL, "D2H b0 leaves");
        d_leaves_only.reset();
        result_out.root = build_merkle_tiled_in_host_heap(tmp_heap.span(), n_code);
        if (!allow_drop_tree_nodes) {
            result_out.host_tree_nodes_aligned = std::move(tmp_heap);
        }
    } else {
        std::vector<Digest256> tmp_heap(static_cast<size_t>(2ULL * n_code));
        d2h_fast(tmp_heap.data() + static_cast<size_t>(n_code), d_leaves_only.get(),
                 static_cast<size_t>(n_code) * 32ULL, "D2H b0 leaves");
        d_leaves_only.reset();
        result_out.root = build_merkle_tiled_in_host_heap(tmp_heap, n_code);
        if (!allow_drop_tree_nodes) {
            result_out.host_tree_nodes = std::move(tmp_heap);
        }
    }
    return true;
}

namespace {

template <typename T>
void cuda_matrix_row_dots_tensor_batch_impl(std::span<const T> data_row_major,
                                            size_t m_rows,
                                            size_t row_stride,
                                            std::span<const TensorDotQuery> queries,
                                            const T* d_data_opt) {
    constexpr bool kIsExt = std::is_same_v<T, ExtField>;
    if (m_rows == 0 || queries.empty()) return;
    ARCHZKP_CHECK(data_row_major.size() == m_rows * row_stride);

    const size_t num_q = queries.size();
    struct PackedTensorMeta {
        size_t orig_qi = 0;
        size_t col_offset = 0;
        uint32_t active_bits = 0;
        uint32_t log_lo = 0;
        size_t n_hi = 1;
        size_t lo_off = 0;
        size_t hi_off = 0;
    };

    std::vector<PackedTensorMeta> metas(num_q);
    std::vector<ExtField> h_eq_lo;
    std::vector<ExtField> h_eq_hi;
    for (size_t qi = 0; qi < num_q; ++qi) {
        const auto& qr = queries[qi];
        ARCHZKP_CHECK(qr.active_pt.size() == qr.active_bits);
        ARCHZKP_CHECK(qr.out_dots.size() >= m_rows);
        const size_t span_len = size_t(1) << qr.active_bits;
        ARCHZKP_CHECK(qr.col_offset <= row_stride && span_len <= row_stride - qr.col_offset);

        const uint32_t log_lo = std::min<uint32_t>(qr.active_bits, 8U);
        const uint32_t log_hi = qr.active_bits - log_lo;
        const auto eq_lo = build_eq_table(qr.active_pt.first(log_lo));
        const auto eq_hi = build_eq_table(qr.active_pt.subspan(log_lo, log_hi));

        metas[qi].orig_qi = qi;
        metas[qi].col_offset = qr.col_offset;
        metas[qi].active_bits = qr.active_bits;
        metas[qi].log_lo = log_lo;
        metas[qi].n_hi = eq_hi.size();
        metas[qi].lo_off = h_eq_lo.size();
        metas[qi].hi_off = h_eq_hi.size();
        h_eq_lo.insert(h_eq_lo.end(), eq_lo.begin(), eq_lo.end());
        h_eq_hi.insert(h_eq_hi.end(), eq_hi.begin(), eq_hi.end());
    }

    // Group queries sharing identical (col_offset, active_bits) for 4-way single-sweep HBM3 batching!
    std::sort(metas.begin(), metas.end(), [](const PackedTensorMeta& a, const PackedTensorMeta& b) {
        if (a.col_offset != b.col_offset) return a.col_offset < b.col_offset;
        if (a.active_bits != b.active_bits) return a.active_bits < b.active_bits;
        return a.orig_qi < b.orig_qi;
    });

    DeviceBuf<ExtField> d_eq_lo(h_eq_lo.size(), "malloc tensor_dots d_eq_lo");
    DeviceBuf<ExtField> d_eq_hi(h_eq_hi.size(), "malloc tensor_dots d_eq_hi");
    h2d_fast(d_eq_lo.get(), h_eq_lo.data(), h_eq_lo.size() * sizeof(ExtField), "H2D tensor_dots d_eq_lo");
    h2d_fast(d_eq_hi.get(), h_eq_hi.data(), h_eq_hi.size() * sizeof(ExtField), "H2D tensor_dots d_eq_hi");

    const bool has_res_data = (d_data_opt != nullptr);
    const size_t free_vram = cuda_query_free_vram_bytes();
    const size_t data_budget = std::min<size_t>(std::max<size_t>(256ULL << 20, free_vram / 4ULL), 2ULL << 30);
    const size_t chunk_rows = has_res_data
                                  ? std::min<size_t>(m_rows, 32768ULL)
                                  : std::min<size_t>(
                                        m_rows, std::min<size_t>(32768ULL, std::max<size_t>(1, data_budget / std::max<size_t>(row_stride * sizeof(T), 1))));
    constexpr uint32_t kMaxTilesPerRow = 128U;
    constexpr size_t kMaxBatch = kIsExt ? 1ULL : 4ULL;

    DeviceBuf<T> d_data(has_res_data ? 0ULL : (chunk_rows * row_stride), "malloc tensor_dots d_data");
    DeviceBuf<ExtField> d_partials(kMaxBatch * chunk_rows * kMaxTilesPerRow, "malloc tensor_dots d_partials");
    DeviceBuf<ExtField> d_all_dots(num_q * m_rows, "malloc tensor_dots d_all_dots");
    check_cuda(cudaMemset(d_all_dots.get(), 0, num_q * m_rows * sizeof(ExtField)), "memset tensor_dots d_all_dots");

    // Single-pass outer sweep over row chunks (0 H2D when d_data_opt != nullptr!)
    for (size_t r0 = 0; r0 < m_rows; r0 += chunk_rows) {
        const size_t cnt = std::min<size_t>(chunk_rows, m_rows - r0);
        const T* chunk_d_ptr = has_res_data ? (d_data_opt + r0 * row_stride) : d_data.get();
        if (!has_res_data) {
            h2d_fast(d_data.get(), data_row_major.data() + r0 * row_stride,
                     cnt * row_stride * sizeof(T), "H2D tensor_dots data");
        }
        size_t idx = 0;
        while (idx < num_q) {
            const auto& mt0 = metas[idx];
            const uint32_t tiles = static_cast<uint32_t>(std::min<size_t>(kMaxTilesPerRow, mt0.n_hi));
            const dim3 grid(tiles, static_cast<unsigned>(cnt));

            if constexpr (!kIsExt) {
                size_t run_end = idx + 1;
                while (run_end < num_q && (run_end - idx) < 4ULL &&
                       metas[run_end].col_offset == mt0.col_offset &&
                       metas[run_end].active_bits == mt0.active_bits) {
                    ++run_end;
                }
                const size_t batch_cnt = run_end - idx;
                if (batch_cnt == 4ULL) {
                    BatchedEqPtrs<4> ptrs{};
                    for (int b = 0; b < 4; ++b) {
                        const auto& mb = metas[idx + static_cast<size_t>(b)];
                        ptrs.eq_lo[b] = d_eq_lo.get() + mb.lo_off;
                        ptrs.eq_hi[b] = d_eq_hi.get() + mb.hi_off;
                        ExtField* out_ptr = d_all_dots.get() + mb.orig_qi * m_rows + r0;
                        ptrs.out_buf[b] =
                            (tiles == 1U) ? out_ptr : (d_partials.get() + static_cast<size_t>(b) * cnt * tiles);
                    }
                    tensor_row_dots_fp_batched_kernel<4><<<grid, 256>>>(
                        chunk_d_ptr, row_stride, mt0.col_offset, mt0.log_lo, mt0.n_hi, ptrs, tiles);
                    check_cuda(cudaGetLastError(), "tensor_row_dots_fp_batched_kernel<4>");
                    if (tiles > 1U) {
                        for (int b = 0; b < 4; ++b) {
                            const auto& mb = metas[idx + static_cast<size_t>(b)];
                            ExtField* out_ptr = d_all_dots.get() + mb.orig_qi * m_rows + r0;
                            sum_row_dot_partials_kernel<<<static_cast<unsigned>(cnt), 128>>>(
                                d_partials.get() + static_cast<size_t>(b) * cnt * tiles,
                                tiles, static_cast<uint32_t>(cnt), out_ptr);
                            check_cuda(cudaGetLastError(), "sum_row_dot_partials_kernel batched4");
                        }
                    }
                    idx = run_end;
                    continue;
                }
                if (batch_cnt >= 2ULL) {
                    BatchedEqPtrs<2> ptrs{};
                    for (int b = 0; b < 2; ++b) {
                        const auto& mb = metas[idx + static_cast<size_t>(b)];
                        ptrs.eq_lo[b] = d_eq_lo.get() + mb.lo_off;
                        ptrs.eq_hi[b] = d_eq_hi.get() + mb.hi_off;
                        ExtField* out_ptr = d_all_dots.get() + mb.orig_qi * m_rows + r0;
                        ptrs.out_buf[b] =
                            (tiles == 1U) ? out_ptr : (d_partials.get() + static_cast<size_t>(b) * cnt * tiles);
                    }
                    tensor_row_dots_fp_batched_kernel<2><<<grid, 256>>>(
                        chunk_d_ptr, row_stride, mt0.col_offset, mt0.log_lo, mt0.n_hi, ptrs, tiles);
                    check_cuda(cudaGetLastError(), "tensor_row_dots_fp_batched_kernel<2>");
                    if (tiles > 1U) {
                        for (int b = 0; b < 2; ++b) {
                            const auto& mb = metas[idx + static_cast<size_t>(b)];
                            ExtField* out_ptr = d_all_dots.get() + mb.orig_qi * m_rows + r0;
                            sum_row_dot_partials_kernel<<<static_cast<unsigned>(cnt), 128>>>(
                                d_partials.get() + static_cast<size_t>(b) * cnt * tiles,
                                tiles, static_cast<uint32_t>(cnt), out_ptr);
                            check_cuda(cudaGetLastError(), "sum_row_dot_partials_kernel batched2");
                        }
                    }
                    idx += 2ULL;
                    continue;
                }
            }

            ExtField* out_ptr = d_all_dots.get() + mt0.orig_qi * m_rows + r0;
            ExtField* stage1_out = (tiles == 1U) ? out_ptr : d_partials.get();
            if constexpr (!kIsExt) {
                tensor_row_dots_fp_kernel<<<grid, 256>>>(
                    chunk_d_ptr, row_stride, mt0.col_offset, mt0.log_lo, mt0.n_hi,
                    d_eq_lo.get() + mt0.lo_off, d_eq_hi.get() + mt0.hi_off, tiles, stage1_out);
                check_cuda(cudaGetLastError(), "tensor_row_dots_fp_kernel");
            } else {
                tensor_row_dots_ext_kernel<<<grid, 256>>>(
                    chunk_d_ptr, row_stride, mt0.col_offset, mt0.log_lo, mt0.n_hi,
                    d_eq_lo.get() + mt0.lo_off, d_eq_hi.get() + mt0.hi_off, tiles, stage1_out);
                check_cuda(cudaGetLastError(), "tensor_row_dots_ext_kernel");
            }
            if (tiles > 1U) {
                sum_row_dot_partials_kernel<<<static_cast<unsigned>(cnt), 128>>>(
                    d_partials.get(), tiles, static_cast<uint32_t>(cnt), out_ptr);
                check_cuda(cudaGetLastError(), "sum_row_dot_partials_kernel tensor");
            }
            ++idx;
        }
    }

    // ONE single D2H copy for all (query, row) dot products!
    std::vector<ExtField> h_all_dots(num_q * m_rows);
    check_cuda(cudaMemcpy(h_all_dots.data(), d_all_dots.get(),
                          num_q * m_rows * sizeof(ExtField), cudaMemcpyDeviceToHost),
               "D2H tensor_dots all_dots");
    for (size_t qi = 0; qi < num_q; ++qi) {
        std::memcpy(queries[qi].out_dots.data(),
                    h_all_dots.data() + qi * m_rows,
                    m_rows * sizeof(ExtField));
    }
}

void materialize_folded_q_col_to_device(size_t k_msg,
                                        size_t k_data,
                                        std::span<const FoldedTensorTerm> tensor_terms,
                                        std::span<const std::pair<ExtField, std::span<const ExtField>>> dense_terms,
                                        ExtField* d_q_col) {
    check_cuda(cudaMemset(d_q_col, 0, k_msg * sizeof(ExtField)), "memset d_q_col");

    if (!tensor_terms.empty()) {
        struct TermMeta {
            size_t col_offset = 0;
            uint32_t log_lo = 0;
            size_t total_len = 1;
            size_t lo_off = 0;
            size_t hi_off = 0;
        };
        std::vector<TermMeta> metas;
        metas.reserve(tensor_terms.size());
        std::vector<ExtField> h_lo;
        std::vector<ExtField> h_hi;
        for (const auto& tm : tensor_terms) {
            if (tm.eff_scale.is_zero()) continue;
            ARCHZKP_CHECK(tm.active_pt.size() == tm.active_bits);
            const size_t len = size_t(1) << tm.active_bits;
            ARCHZKP_CHECK(tm.col_offset <= k_data && len <= k_data - tm.col_offset);
            const uint32_t log_lo = std::min<uint32_t>(tm.active_bits, 10U);
            const uint32_t log_hi = tm.active_bits - log_lo;
            const auto eq_lo = build_eq_table(tm.active_pt.first(log_lo));
            auto eq_hi = build_eq_table(tm.active_pt.subspan(log_lo, log_hi));
            for (auto& v : eq_hi) v *= tm.eff_scale;

            TermMeta m;
            m.col_offset = tm.col_offset;
            m.log_lo = log_lo;
            m.total_len = len;
            m.lo_off = h_lo.size();
            m.hi_off = h_hi.size();
            metas.push_back(m);
            h_lo.insert(h_lo.end(), eq_lo.begin(), eq_lo.end());
            h_hi.insert(h_hi.end(), eq_hi.begin(), eq_hi.end());
        }
        if (!metas.empty()) {
            DeviceBuf<ExtField> d_lo(h_lo.size(), "malloc qcol d_lo");
            DeviceBuf<ExtField> d_hi(h_hi.size(), "malloc qcol d_hi");
            h2d_fast(d_lo.get(), h_lo.data(), h_lo.size() * sizeof(ExtField), "H2D qcol d_lo");
            h2d_fast(d_hi.get(), h_hi.data(), h_hi.size() * sizeof(ExtField), "H2D qcol d_hi");
            for (const auto& m : metas) {
                const unsigned grid = static_cast<unsigned>(std::min<size_t>((m.total_len + 255ULL) / 256ULL, 65535ULL));
                accum_folded_tensor_q_col_kernel<<<grid, 256>>>(
                    d_q_col, m.col_offset, m.log_lo, m.total_len,
                    d_lo.get() + m.lo_off, d_hi.get() + m.hi_off);
                check_cuda(cudaGetLastError(), "accum_folded_tensor_q_col_kernel");
            }
            check_cuda(cudaDeviceSynchronize(), "sync accum_folded_tensor_q_col_kernel");
        }
    }

    if (!dense_terms.empty()) {
        size_t max_len = 0;
        for (const auto& [sc, sp] : dense_terms) {
            if (!sc.is_zero() && sp.size() > max_len) max_len = sp.size();
        }
        if (max_len > 0) {
            DeviceBuf<ExtField> d_src(max_len, "malloc qcol d_dense");
            for (const auto& [sc, sp] : dense_terms) {
                if (sc.is_zero() || sp.empty()) continue;
                ARCHZKP_CHECK(sp.size() <= k_msg);
                h2d_fast(d_src.get(), sp.data(), sp.size() * sizeof(ExtField), "H2D qcol d_dense");
                const unsigned grid = static_cast<unsigned>(std::min<size_t>((sp.size() + 255ULL) / 256ULL, 65535ULL));
                accum_dense_q_col_kernel<<<grid, 256>>>(d_q_col, d_src.get(), sp.size(), sc);
                check_cuda(cudaGetLastError(), "accum_dense_q_col_kernel");
            }
            check_cuda(cudaDeviceSynchronize(), "sync accum_dense_q_col_kernel");
        }
    }
}

}  // namespace

void cuda_matrix_row_dots_tensor_batch_fp(std::span<const Fp> data_row_major,
                                          size_t m_rows,
                                          size_t row_stride,
                                          std::span<const TensorDotQuery> queries,
                                          const Fp* d_data_opt) {
    cuda_matrix_row_dots_tensor_batch_impl<Fp>(data_row_major, m_rows, row_stride, queries, d_data_opt);
}

void cuda_matrix_row_dots_tensor_batch_ext(std::span<const ExtField> data_row_major,
                                           size_t m_rows,
                                           size_t row_stride,
                                           std::span<const TensorDotQuery> queries,
                                           const ExtField* d_data_opt) {
    cuda_matrix_row_dots_tensor_batch_impl<ExtField>(data_row_major, m_rows, row_stride, queries, d_data_opt);
}

// ============================================================================
// CudaCodeSwitchWorkspace Implementation (with GPU Masked OOD Pinning)
// ============================================================================

CudaCodeSwitchWorkspace::~CudaCodeSwitchWorkspace() {
    release_all();
}

CudaCodeSwitchWorkspace::CudaCodeSwitchWorkspace(CudaCodeSwitchWorkspace&& other) noexcept
    : active_(other.active_),
      k_msg_(other.k_msg_),
      k_data_(other.k_data_),
      d_b0_(other.d_b0_),
      d_u_cur_(other.d_u_cur_),
      d_q_cur_(other.d_q_cur_),
      d_mat_(other.d_mat_),
      d_u_alt_(other.d_u_alt_),
      d_q_alt_(other.d_q_alt_),
      mat_cap_(other.mat_cap_),
      alt_cap_(other.alt_cap_),
      u_in_alt_(other.u_in_alt_),
      q_in_alt_(other.q_in_alt_) {
    other.active_ = false;
    other.d_b0_ = nullptr;
    other.d_u_cur_ = nullptr;
    other.d_q_cur_ = nullptr;
    other.d_mat_ = nullptr;
    other.d_u_alt_ = nullptr;
    other.d_q_alt_ = nullptr;
    other.mat_cap_ = 0;
    other.alt_cap_ = 0;
}

CudaCodeSwitchWorkspace& CudaCodeSwitchWorkspace::operator=(CudaCodeSwitchWorkspace&& other) noexcept {
    if (this != &other) {
        release_all();
        active_ = other.active_;
        k_msg_ = other.k_msg_;
        k_data_ = other.k_data_;
        d_b0_ = other.d_b0_;
        d_u_cur_ = other.d_u_cur_;
        d_q_cur_ = other.d_q_cur_;
        d_mat_ = other.d_mat_;
        d_u_alt_ = other.d_u_alt_;
        d_q_alt_ = other.d_q_alt_;
        mat_cap_ = other.mat_cap_;
        alt_cap_ = other.alt_cap_;
        u_in_alt_ = other.u_in_alt_;
        q_in_alt_ = other.q_in_alt_;
        other.active_ = false;
        other.d_b0_ = nullptr;
        other.d_u_cur_ = nullptr;
        other.d_q_cur_ = nullptr;
        other.d_mat_ = nullptr;
        other.d_u_alt_ = nullptr;
        other.d_q_alt_ = nullptr;
        other.mat_cap_ = 0;
        other.alt_cap_ = 0;
    }
    return *this;
}

void CudaCodeSwitchWorkspace::release_fold_buffers() noexcept {
    if (d_u_cur_ != nullptr) { (void)cudaFree(d_u_cur_); d_u_cur_ = nullptr; }
    if (d_q_cur_ != nullptr) { (void)cudaFree(d_q_cur_); d_q_cur_ = nullptr; }
    if (d_mat_ != nullptr) { (void)cudaFree(d_mat_); d_mat_ = nullptr; mat_cap_ = 0; }
    if (d_u_alt_ != nullptr) { (void)cudaFree(d_u_alt_); d_u_alt_ = nullptr; alt_cap_ = 0; }
    if (d_q_alt_ != nullptr) { (void)cudaFree(d_q_alt_); d_q_alt_ = nullptr; }
}

void CudaCodeSwitchWorkspace::release_all() noexcept {
    release_fold_buffers();
    if (d_b0_ != nullptr) { (void)cudaFree(d_b0_); d_b0_ = nullptr; }
    active_ = false;
}

bool CudaCodeSwitchWorkspace::init_tree_b0_and_q(
    const JointMatrixLayout& layout,
    const Seed256& hedged_session_seed,
    uint32_t b0_stream,
    uint32_t b0_tree_tag,
    std::span<const ExtField> b1_cw,
    std::span<const FoldedTensorTerm> tensor_terms,
    std::span<const std::pair<ExtField, std::span<const ExtField>>> dense_terms,
    bool allow_gpu_resident_tree,
    GpuCommitResult& b0_commit_out,
    ExtField& b0_dot_q_out,
    uint64_t min_free_after_keep_gpu) {
    release_all();
    const uint64_t k_msg = layout.k_msg;
    const uint64_t n_code = layout.n_code;
    if (k_msg < 2048ULL || n_code < 256ULL) {
        return false;
    }

    const uint64_t vec_bytes = k_msg * sizeof(ExtField);
    const uint64_t free_vram = static_cast<uint64_t>(cuda_query_free_vram_bytes());
    // Need room for d_b0 + d_q_cur + b0 commit + round-0 fold workspace + headroom
    if (free_vram < 8ULL * vec_bytes + (2ULL << 30)) {
        return false;
    }

    k_msg_ = k_msg;
    k_data_ = layout.k_data;
    check_cuda(cudaMalloc(&d_b0_, static_cast<size_t>(vec_bytes)), "malloc cs d_b0");
    check_cuda(cudaMalloc(&d_q_cur_, static_cast<size_t>(vec_bytes)), "malloc cs d_q_cur");

    // 1. Generate B_0 directly on GPU via keyed BLAKE3 (0 H2D!)
    const KeyedBlake3Init ks = make_keyed_blake3_init(hedged_session_seed);
    const unsigned bblocks = static_cast<unsigned>(std::min<uint64_t>((k_msg + 255ULL) / 256ULL, 65535ULL));
    fill_ext_stream_blinders_kernel<<<bblocks, 256>>>(ks, b0_stream, 0ULL, k_msg, d_b0_);
    check_cuda(cudaGetLastError(), "fill_ext_stream_blinders_kernel cs b0");

    // 2. Commit B_0 (+ optional B_1) tree directly from d_b0_ in-VRAM!
    if (!cuda_commit_aux_b0_b1_ext(b0_tree_tag, k_msg, layout.k_zk, layout.rate_inv,
                                   hedged_session_seed, {}, d_b0_, b1_cw, {},
                                   allow_gpu_resident_tree, b0_commit_out,
                                   min_free_after_keep_gpu, /*allow_drop_tree_nodes=*/true)) {
        release_all();
        return false;
    }

    // 3. Materialize folded q_col directly into d_q_cur_ on GPU!
    materialize_folded_q_col_to_device(
        static_cast<size_t>(k_msg), static_cast<size_t>(k_data_), tensor_terms, dense_terms, d_q_cur_);

    // 4. Compute <B_0, q_col> on GPU! (Note q_col[k_data..k_msg) is identically zero before OOD!)
    b0_dot_q_out = dev_dot_ext(d_b0_, d_q_cur_, static_cast<size_t>(k_data_));
    active_ = true;
    return true;
}

ExtField CudaCodeSwitchWorkspace::form_u0_fp(const Seed256& tree_prf_seed,
                                             uint32_t tree_id,
                                             std::span<const Fp> data_fp_row_major,
                                             uint64_t m_rows,
                                             uint64_t k_data,
                                             uint64_t b_tail,
                                             std::span<const ExtField> w_row,
                                             ExtField lambda_init,
                                             const Fp* d_data_opt) {
    ARCHZKP_CHECK(active_ && d_b0_ != nullptr && d_q_cur_ != nullptr);
    if (d_u_cur_ == nullptr) {
        check_cuda(cudaMalloc(&d_u_cur_, static_cast<size_t>(k_msg_) * sizeof(ExtField)), "malloc cs d_u_cur");
    }
    combine_rows_with_blinders_to_device_fp(
        tree_prf_seed, tree_id, data_fp_row_major, m_rows, k_data, b_tail, k_msg_, w_row, d_u_cur_, d_data_opt);
    const unsigned grid = static_cast<unsigned>(std::min<uint64_t>((k_msg_ + 255ULL) / 256ULL, 65535ULL));
    axpy_inplace_ext_kernel<<<grid, 256>>>(d_b0_, lambda_init, static_cast<size_t>(k_msg_), d_u_cur_);
    check_cuda(cudaGetLastError(), "axpy_inplace_ext_kernel u0 fp");
    return dev_dot_ext(d_u_cur_, d_q_cur_, static_cast<size_t>(k_data_));
}

ExtField CudaCodeSwitchWorkspace::form_u0_ext(const Seed256& tree_prf_seed,
                                              uint32_t tree_id,
                                              std::span<const ExtField> data_ext_row_major,
                                              uint64_t m_rows,
                                              uint64_t k_data,
                                              uint64_t b_tail,
                                              std::span<const ExtField> w_row,
                                              ExtField lambda_init,
                                              const ExtField* d_data_opt) {
    ARCHZKP_CHECK(active_ && d_b0_ != nullptr && d_q_cur_ != nullptr);
    if (d_u_cur_ == nullptr) {
        check_cuda(cudaMalloc(&d_u_cur_, static_cast<size_t>(k_msg_) * sizeof(ExtField)), "malloc cs d_u_cur");
    }
    combine_rows_with_blinders_to_device_ext(
        tree_prf_seed, tree_id, data_ext_row_major, m_rows, k_data, b_tail, k_msg_, w_row, d_u_cur_, d_data_opt);
    const unsigned grid = static_cast<unsigned>(std::min<uint64_t>((k_msg_ + 255ULL) / 256ULL, 65535ULL));
    axpy_inplace_ext_kernel<<<grid, 256>>>(d_b0_, lambda_init, static_cast<size_t>(k_msg_), d_u_cur_);
    check_cuda(cudaGetLastError(), "axpy_inplace_ext_kernel u0 ext");
    return dev_dot_ext(d_u_cur_, d_q_cur_, static_cast<size_t>(k_data_));
}

namespace {

ExtField eval_device_poly_at_ext(const ExtField* d_poly, uint64_t len, ExtField z_ood) {
    if (len == 0ULL) return ExtField::zero();

    std::vector<ExtField> h_z_pows(256);
    ExtField zp = ExtField::one();
    for (size_t i = 0; i < 256; ++i) {
        h_z_pows[i] = zp;
        zp *= z_ood;
    }
    const ExtField z256 = zp;

    const uint64_t total_groups = (len + 255ULL) / 256ULL;
    const uint64_t steps_per_block = (total_groups + 1023ULL) / 1024ULL;
    const uint64_t slice_len = steps_per_block * 256ULL;
    const uint32_t grid = static_cast<uint32_t>((len + slice_len - 1ULL) / slice_len);

    DeviceBuf<ExtField> d_z_pows(256, "malloc ood d_z_pows");
    DeviceBuf<ExtField> d_part(grid, "malloc ood d_part");
    check_cuda(cudaMemcpy(d_z_pows.get(), h_z_pows.data(), 256ULL * sizeof(ExtField), cudaMemcpyHostToDevice),
               "H2D ood d_z_pows");
    eval_univariate_ext_stage1_kernel<<<grid, 256>>>(
        d_poly, len, slice_len, steps_per_block, z256, d_z_pows.get(), d_part.get());
    check_cuda(cudaGetLastError(), "eval_univariate_ext_stage1_kernel");

    std::vector<ExtField> h_part(grid);
    check_cuda(cudaMemcpy(h_part.data(), d_part.get(), static_cast<size_t>(grid) * sizeof(ExtField),
                          cudaMemcpyDeviceToHost),
               "D2H ood partials");
    const ExtField z_slice = z256.pow(steps_per_block);
    ExtField acc = ExtField::zero();
    for (int64_t b = static_cast<int64_t>(grid) - 1; b >= 0; --b) {
        acc = acc * z_slice + h_part[static_cast<size_t>(b)];
    }
    return acc;
}

}  // namespace

ExtField CudaCodeSwitchWorkspace::eval_b0_ood(ExtField z_static) const {
    ARCHZKP_CHECK(active_ && d_b0_ != nullptr);
    return eval_device_poly_at_ext(d_b0_, k_msg_, z_static);
}

ExtField CudaCodeSwitchWorkspace::eval_u0_ood(ExtField z_ood) const {
    ARCHZKP_CHECK(active_ && d_u_cur_ != nullptr);
    return eval_device_poly_at_ext(d_u_cur_, k_msg_, z_ood);
}

void CudaCodeSwitchWorkspace::download_current_state(uint64_t k_cur,
                                                     std::vector<ExtField>& u_cur_out,
                                                     std::vector<ExtField>& q_cur_out) const {
    ARCHZKP_CHECK(active_ && d_u_cur_ != nullptr && d_q_cur_ != nullptr);
    u_cur_out.resize(static_cast<size_t>(k_cur));
    q_cur_out.resize(static_cast<size_t>(k_cur));
    check_cuda(cudaMemcpy(u_cur_out.data(), d_u_cur_, static_cast<size_t>(k_cur) * sizeof(ExtField),
                          cudaMemcpyDeviceToHost),
               "D2H cs fallback u_cur");
    check_cuda(cudaMemcpy(q_cur_out.data(), d_q_cur_, static_cast<size_t>(k_cur) * sizeof(ExtField),
                          cudaMemcpyDeviceToHost),
               "D2H cs fallback q_cur");
}

void CudaCodeSwitchWorkspace::add_ood_pin(ExtField alpha_ood, ExtField z_ood) {
    ARCHZKP_CHECK(active_ && d_q_cur_ != nullptr);
    if (k_msg_ == 0ULL || alpha_ood.is_zero()) return;

    std::vector<ExtField> h_z_lo(1024);
    ExtField zp = ExtField::one();
    for (size_t i = 0; i < 1024; ++i) {
        h_z_lo[i] = zp;
        zp *= z_ood;
    }
    const ExtField z_step = zp;  // z_ood^1024

    const size_t n_hi = static_cast<size_t>((k_msg_ + 1023ULL) >> 10U);
    std::vector<ExtField> h_z_hi(n_hi);
    if (n_hi < 4096) {
        ExtField cur = alpha_ood;
        for (size_t hi = 0; hi < n_hi; ++hi) {
            h_z_hi[hi] = cur;
            cur *= z_step;
        }
    } else {
        constexpr size_t kChunk = 1024;
        const size_t nchunks = (n_hi + kChunk - 1) / kChunk;
#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
        for (int64_t ci = 0; ci < static_cast<int64_t>(nchunks); ++ci) {
            const size_t lo = static_cast<size_t>(ci) * kChunk;
            const size_t hi_end = std::min(lo + kChunk, n_hi);
            ExtField cur = alpha_ood * z_step.pow(static_cast<uint64_t>(lo));
            for (size_t hi = lo; hi < hi_end; ++hi) {
                h_z_hi[hi] = cur;
                cur *= z_step;
            }
        }
    }

    DeviceBuf<ExtField> d_z_lo(1024, "malloc ood d_z_lo");
    DeviceBuf<ExtField> d_z_hi(n_hi, "malloc ood d_z_hi");
    check_cuda(cudaMemcpy(d_z_lo.get(), h_z_lo.data(), 1024ULL * sizeof(ExtField), cudaMemcpyHostToDevice),
               "H2D ood d_z_lo");
    h2d_fast(d_z_hi.get(), h_z_hi.data(), n_hi * sizeof(ExtField), "H2D ood d_z_hi");

    const unsigned grid = static_cast<unsigned>(std::min<uint64_t>((k_msg_ + 255ULL) / 256ULL, 65535ULL));
    add_geom_powers_ext_kernel<<<grid, 256>>>(d_q_cur_, k_msg_, d_z_lo.get(), d_z_hi.get());
    check_cuda(cudaGetLastError(), "add_geom_powers_ext_kernel");
    check_cuda(cudaDeviceSynchronize(), "sync add_ood_pin");
}

bool CudaCodeSwitchWorkspace::begin_fold_round(uint32_t fold_factor,
                                               uint64_t k_next,
                                               uint32_t rate_inv,
                                               const Seed256& hedged_session_seed,
                                               uint32_t br_stream,
                                               uint32_t fold_tree_tag,
                                               bool allow_gpu_resident_tree,
                                               GpuCommitResult& fold_commit_out,
                                               std::shared_ptr<void>& gpu_fold_coeffs_out,
                                               std::vector<ExtField>& host_fold_coeffs_out) {
    ARCHZKP_CHECK(active_ && d_u_cur_ != nullptr && d_q_cur_ != nullptr);
    const size_t f_elems = static_cast<size_t>(fold_factor) * static_cast<size_t>(k_next);
    const size_t mat_elems = (static_cast<size_t>(fold_factor) + 1ULL) * static_cast<size_t>(k_next);

    if (mat_cap_ < mat_elems || alt_cap_ < f_elems) {
        const size_t need_mat = (mat_cap_ < mat_elems) ? mat_elems * sizeof(ExtField) : 0ULL;
        const size_t need_alt = (alt_cap_ < f_elems) ? 2ULL * f_elems * sizeof(ExtField) : 0ULL;
        const size_t free_vram = cuda_query_free_vram_bytes();
        if (free_vram < need_mat + need_alt + (512ULL << 20)) {
            return false;
        }
    }
    if (mat_cap_ < mat_elems) {
        if (d_mat_ != nullptr) { (void)cudaFree(d_mat_); d_mat_ = nullptr; mat_cap_ = 0; }
        if (cudaMalloc(&d_mat_, mat_elems * sizeof(ExtField)) != cudaSuccess) {
            d_mat_ = nullptr;
            mat_cap_ = 0;
            return false;
        }
        mat_cap_ = mat_elems;
    }
    if (alt_cap_ < f_elems) {
        if (d_u_alt_ != nullptr) { (void)cudaFree(d_u_alt_); d_u_alt_ = nullptr; }
        if (d_q_alt_ != nullptr) { (void)cudaFree(d_q_alt_); d_q_alt_ = nullptr; }
        alt_cap_ = 0;
        if (cudaMalloc(&d_u_alt_, f_elems * sizeof(ExtField)) != cudaSuccess) {
            d_u_alt_ = nullptr;
            return false;
        }
        if (cudaMalloc(&d_q_alt_, f_elems * sizeof(ExtField)) != cudaSuccess) {
            (void)cudaFree(d_u_alt_);
            d_u_alt_ = nullptr;
            d_q_alt_ = nullptr;
            return false;
        }
        alt_cap_ = f_elems;
    }

    // 1. Deinterleave d_u_cur_ -> d_mat_[0..F-1] and d_q_cur_ -> d_q_alt_[0..F-1] in HBM3!
    if (fold_factor <= 16U && (k_next >= 16ULL) && ((k_next & 15ULL) == 0ULL)) {
        const uint32_t log_f = log2_exact_u64(fold_factor);
        const size_t num_tiles = static_cast<size_t>(k_next >> 4U);
        const unsigned grid = static_cast<unsigned>(std::min<size_t>(num_tiles, 65535ULL));
        cs_deinterleave_uq_tiled16_kernel<<<grid, 256>>>(
            d_u_cur_, d_q_cur_, static_cast<size_t>(k_next), log_f, d_mat_, d_q_alt_);
        check_cuda(cudaGetLastError(), "cs_deinterleave_uq_tiled16_kernel");
    } else {
        const unsigned grid = static_cast<unsigned>(std::min<size_t>((f_elems + 255ULL) / 256ULL, 65535ULL));
        cs_deinterleave_uq_generic_kernel<<<grid, 256>>>(
            d_u_cur_, d_q_cur_, static_cast<size_t>(k_next), fold_factor, d_mat_, d_q_alt_);
        check_cuda(cudaGetLastError(), "cs_deinterleave_uq_generic_kernel");
    }

    // 2. Fill blinding row B^(r) at d_mat_[F * k_next .. (F+1) * k_next) via keyed BLAKE3!
    const KeyedBlake3Init ks = make_keyed_blake3_init(hedged_session_seed);
    const unsigned bgrid = static_cast<unsigned>(std::min<uint64_t>((k_next + 255ULL) / 256ULL, 65535ULL));
    fill_ext_stream_blinders_kernel<<<bgrid, 256>>>(
        ks, br_stream, 0ULL, k_next, d_mat_ + f_elems);
    check_cuda(cudaGetLastError(), "fill_ext_stream_blinders_kernel cs B_r");

    // 3. Commit fold tree DIRECTLY from d_mat_ in-VRAM (0 D2H / 0 H2D!)
    if (!cuda_commit_aux_tree_ext(fold_tree_tag, fold_factor + 1U, k_next, rate_inv,
                                  hedged_session_seed, {}, d_mat_, {},
                                  allow_gpu_resident_tree, fold_commit_out)) {
        return false;
    }

    // 4. Save d_mat_ snapshot for Step 4 open_columns (keep in VRAM if headroom permits, else host!)
    gpu_fold_coeffs_out.reset();
    host_fold_coeffs_out.clear();
    const uint64_t mat_bytes = mat_elems * sizeof(ExtField);
    const uint64_t free_now = static_cast<uint64_t>(cuda_query_free_vram_bytes());
    if (allow_gpu_resident_tree && free_now >= mat_bytes + (16ULL << 30)) {
        DeviceBuf<ExtField> d_saved(mat_elems, "malloc cs saved fold_coeffs");
        check_cuda(cudaMemcpy(d_saved.get(), d_mat_, mat_bytes, cudaMemcpyDeviceToDevice), "D2D cs saved fold_coeffs");
        gpu_fold_coeffs_out = make_gpu_buf_shared(d_saved.release());
    } else {
        host_fold_coeffs_out.resize(mat_elems);
        d2h_fast(host_fold_coeffs_out.data(), d_mat_, mat_bytes, "D2H cs saved fold_coeffs");
    }

    // 5. Copy d_mat_[0..F-1] -> d_u_alt_ so d_mat_[F] (B^(r)) stays intact during ping-pong folding!
    check_cuda(cudaMemcpy(d_u_alt_, d_mat_, f_elems * sizeof(ExtField), cudaMemcpyDeviceToDevice),
               "D2D cs d_mat -> d_u_alt");
    u_in_alt_ = true;
    q_in_alt_ = true;
    return true;
}

void CudaCodeSwitchWorkspace::fold_sc_evals(uint32_t cur_rows,
                                            uint64_t k_next,
                                            ExtField& h0_out,
                                            ExtField& h1_out,
                                            ExtField& h2_out) {
    const uint32_t half = cur_rows >> 1U;
    const ExtField* u_src = u_in_alt_ ? d_u_alt_ : d_u_cur_;
    const ExtField* q_src = q_in_alt_ ? d_q_alt_ : d_q_cur_;
    const uint32_t grid = static_cast<uint32_t>(std::min<uint64_t>((k_next + 255ULL) / 256ULL, 512ULL));
    DeviceBuf<ExtField> d_part(static_cast<size_t>(grid) * 3ULL, "malloc cs sc partials");
    cs_fold_sc_evals_kernel<<<grid, 256>>>(u_src, q_src, half, static_cast<size_t>(k_next), d_part.get());
    check_cuda(cudaGetLastError(), "cs_fold_sc_evals_kernel");
    std::vector<ExtField> h_part(static_cast<size_t>(grid) * 3ULL);
    check_cuda(cudaMemcpy(h_part.data(), d_part.get(), h_part.size() * sizeof(ExtField), cudaMemcpyDeviceToHost),
               "D2H cs sc partials");
    ExtField h0 = ExtField::zero(), h1 = ExtField::zero(), h2 = ExtField::zero();
    for (uint32_t i = 0; i < grid; ++i) {
        h0 += h_part[static_cast<size_t>(i) * 3ULL + 0ULL];
        h1 += h_part[static_cast<size_t>(i) * 3ULL + 1ULL];
        h2 += h_part[static_cast<size_t>(i) * 3ULL + 2ULL];
    }
    h0_out = h0;
    h1_out = h1;
    h2_out = h2;
}

void CudaCodeSwitchWorkspace::fold_sc_step(uint32_t cur_rows, uint64_t k_next, ExtField gb) {
    const uint32_t half = cur_rows >> 1U;
    const ExtField* u_src = u_in_alt_ ? d_u_alt_ : d_u_cur_;
    const ExtField* q_src = q_in_alt_ ? d_q_alt_ : d_q_cur_;
    ExtField* u_dst = u_in_alt_ ? d_u_cur_ : d_u_alt_;
    ExtField* q_dst = q_in_alt_ ? d_q_cur_ : d_q_alt_;
    const size_t total = static_cast<size_t>(half) * static_cast<size_t>(k_next);
    const unsigned grid = static_cast<unsigned>(std::min<size_t>((total + 255ULL) / 256ULL, 65535ULL));
    cs_fold_rows_kernel<<<grid, 256>>>(u_src, q_src, half, static_cast<size_t>(k_next), gb, u_dst, q_dst);
    check_cuda(cudaGetLastError(), "cs_fold_rows_kernel");
    u_in_alt_ = !u_in_alt_;
    q_in_alt_ = !q_in_alt_;
}

ExtField CudaCodeSwitchWorkspace::compute_tau_r(uint32_t fold_factor, uint64_t k_next) {
    const ExtField* b_r = d_mat_ + static_cast<size_t>(fold_factor) * static_cast<size_t>(k_next);
    const ExtField* q_row0 = q_in_alt_ ? d_q_alt_ : d_q_cur_;
    return dev_dot_ext(b_r, q_row0, static_cast<size_t>(k_next));
}

void CudaCodeSwitchWorkspace::finish_fold_round(uint32_t fold_factor, uint64_t k_next, ExtField lam_r) {
    const ExtField* b_r = d_mat_ + static_cast<size_t>(fold_factor) * static_cast<size_t>(k_next);
    const ExtField* u_row0 = u_in_alt_ ? d_u_alt_ : d_u_cur_;
    const ExtField* q_row0 = q_in_alt_ ? d_q_alt_ : d_q_cur_;
    const unsigned grid = static_cast<unsigned>(std::min<uint64_t>((k_next + 255ULL) / 256ULL, 65535ULL));
    if (u_row0 == d_u_cur_) {
        axpy_inplace_ext_kernel<<<grid, 256>>>(b_r, lam_r, static_cast<size_t>(k_next), d_u_cur_);
        check_cuda(cudaGetLastError(), "axpy_inplace_ext_kernel finish_fold_round");
    } else {
        axpy_ext_kernel<<<grid, 256>>>(b_r, u_row0, lam_r, static_cast<size_t>(k_next), d_u_cur_);
        check_cuda(cudaGetLastError(), "axpy_ext_kernel finish_fold_round");
    }
    if (q_row0 != d_q_cur_) {
        check_cuda(cudaMemcpy(d_q_cur_, q_row0, static_cast<size_t>(k_next) * sizeof(ExtField), cudaMemcpyDeviceToDevice),
                   "D2D cs q_row0 -> d_q_cur");
    }
}

void CudaCodeSwitchWorkspace::extract_base(uint64_t k_base,
                                           std::vector<ExtField>& base_poly_out,
                                           std::vector<ExtField>& q_base_out) {
    base_poly_out.resize(static_cast<size_t>(k_base));
    q_base_out.resize(static_cast<size_t>(k_base));
    check_cuda(cudaMemcpy(base_poly_out.data(), d_u_cur_, static_cast<size_t>(k_base) * sizeof(ExtField),
                          cudaMemcpyDeviceToHost),
               "D2H cs base_poly");
    check_cuda(cudaMemcpy(q_base_out.data(), d_q_cur_, static_cast<size_t>(k_base) * sizeof(ExtField),
                          cudaMemcpyDeviceToHost),
               "D2H cs q_base");
}

void CudaCodeSwitchWorkspace::open_b0_columns(std::span<const Fp> eval_xs, std::span<ExtField> out_evals) const {
    ARCHZKP_CHECK(active_ && d_b0_ != nullptr);
    cuda_eval_rows_ext_device(d_b0_, 1ULL, k_msg_, eval_xs, out_evals);
}

void CudaCodeSwitchWorkspace::download_b0(std::vector<ExtField>& b0_out) const {
    ARCHZKP_CHECK(active_ && d_b0_ != nullptr);
    b0_out.resize(static_cast<size_t>(k_msg_));
    d2h_fast(b0_out.data(), d_b0_, static_cast<size_t>(k_msg_) * sizeof(ExtField), "D2H cs d_b0 fallback");
}

bool CudaCodeSwitchWorkspace::recompute_and_open_b0_merkle(uint32_t tree_tag,
                                                           uint64_t k_zk,
                                                           uint32_t rate_inv,
                                                           const Seed256& hedged_session_seed,
                                                           std::span<const ExtField> b1_cw,
                                                           uint32_t cap_depth,
                                                           std::span<const uint64_t> col_indices,
                                                           std::span<const Salt128> col_salts,
                                                           const Digest256& expected_root,
                                                           CapMerkleOpening& opening_out) {
    ARCHZKP_CHECK(active_ && d_b0_ != nullptr);
    // Release any remaining Step-3 non-d_b0_ scratch buffers before rebuilding B_0 Merkle tree.
    release_fold_buffers();
    GpuCommitResult res;
    const bool ok = cuda_commit_aux_b0_b1_ext(
        tree_tag, k_msg_, k_zk, rate_inv, hedged_session_seed,
        {}, d_b0_, b1_cw, {}, /*allow_gpu_resident_tree=*/true, res,
        /*min_free_after_keep_gpu=*/0ULL, /*allow_drop_tree_nodes=*/false);
    if (!ok) {
        return false;
    }
    ARCHZKP_CHECK(res.root == expected_root);
    const uint64_t n_code = k_msg_ * static_cast<uint64_t>(rate_inv);
    if (res.gpu_tree_nodes != nullptr) {
        opening_out = cuda_extract_cap_merkle_opening_from_gpu_tree(
            res.gpu_tree_nodes.get(), n_code, cap_depth, col_indices, col_salts);
    } else if (!res.host_tree_nodes_aligned.empty()) {
        opening_out = extract_cap_merkle_opening(
            res.host_tree_nodes_aligned.span(), n_code, cap_depth, col_indices, col_salts);
    } else {
        opening_out = extract_cap_merkle_opening(res.host_tree_nodes, n_code, cap_depth, col_indices, col_salts);
    }
    return true;
}

}  // namespace archzkp::cuda
