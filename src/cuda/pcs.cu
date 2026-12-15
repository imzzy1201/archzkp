#include "archzkp/pcs/pcs.hpp"

#include <algorithm>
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
    if (bytes == 0) return;
#if defined(_OPENMP)
    if (bytes >= (4ULL << 20)) {
        auto* d = static_cast<uint8_t*>(dst);
        const auto* s = static_cast<const uint8_t*>(src);
        const int nthreads = std::min<int>(omp_get_max_threads(), 16);
#pragma omp parallel num_threads(nthreads)
        {
            const int tid = omp_get_thread_num();
            const int nt = omp_get_num_threads();
            const size_t begin = ((bytes * static_cast<size_t>(tid)) / static_cast<size_t>(nt)) & ~size_t(63);
            const size_t end = (tid + 1 == nt)
                                   ? bytes
                                   : (((bytes * static_cast<size_t>(tid + 1)) / static_cast<size_t>(nt)) & ~size_t(63));
            if (end > begin) {
                std::memcpy(d + begin, s + begin, end - begin);
            }
        }
        return;
    }
#endif
    std::memcpy(dst, src, bytes);
}

void h2d_fast_on_stream(void* d_dst, const void* h_src, size_t bytes, cudaStream_t stream, const char* what) {
    if (bytes == 0) return;
    auto& pool = pinned_stage_pool();
    std::lock_guard<std::mutex> lk(pool.mu);
    pool.ensure_init();
    cudaStream_t use_stream = (stream != nullptr) ? stream : pool.stream;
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
        check_cuda(cudaMemcpyAsync(dst_b + off, pool.slots[cur], chunk, cudaMemcpyHostToDevice, use_stream), what);
        check_cuda(cudaEventRecord(pool.events[cur], use_stream), what);
        slot_pending[cur] = true;
        cur ^= 1;
    }
    check_cuda(cudaStreamSynchronize(use_stream), what);
}

void h2d_fast(void* d_dst, const void* h_src, size_t bytes, const char* what) {
    if (bytes == 0) return;
    if (bytes <= (4ULL << 20)) {
        check_cuda(cudaMemcpy(d_dst, h_src, bytes, cudaMemcpyHostToDevice), what);
        return;
    }
    h2d_fast_on_stream(d_dst, h_src, bytes, nullptr, what);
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

__device__ __constant__ uint64_t kPcsBlake2bIv[8] = {
    0x6a09e667f3bcc908ULL, 0xbb67ae8584caa73bULL,
    0x3c6ef372fe94f82bULL, 0xa54ff53a5f1d36f1ULL,
    0x510e527fade682d1ULL, 0x9b05688c2b3e6c1fULL,
    0x1f83d9abfb41bd6bULL, 0x5be0cd19137e2179ULL,
};

__device__ __constant__ uint8_t kPcsBlake2bSigma[12][16] = {
    {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15},
    {14, 10, 4, 8, 9, 15, 13, 6, 1, 12, 0, 2, 11, 7, 5, 3},
    {11, 8, 12, 0, 5, 2, 15, 13, 10, 14, 3, 6, 7, 1, 9, 4},
    {7, 9, 3, 1, 13, 12, 11, 14, 2, 6, 5, 10, 4, 0, 15, 8},
    {9, 0, 5, 7, 2, 4, 10, 15, 14, 1, 11, 12, 6, 8, 3, 13},
    {2, 12, 6, 10, 0, 11, 8, 3, 4, 13, 7, 5, 15, 14, 1, 9},
    {12, 5, 1, 15, 14, 13, 4, 10, 0, 7, 6, 3, 9, 2, 8, 11},
    {13, 11, 7, 14, 12, 1, 3, 9, 5, 0, 15, 4, 8, 6, 2, 10},
    {6, 15, 14, 9, 11, 3, 0, 8, 12, 2, 13, 7, 1, 4, 10, 5},
    {10, 2, 8, 4, 7, 6, 1, 5, 15, 11, 9, 14, 3, 12, 13, 0},
    {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15},
    {14, 10, 4, 8, 9, 15, 13, 6, 1, 12, 0, 2, 11, 7, 5, 3},
};

template <uint32_t N>
__device__ __forceinline__ uint64_t dev_rotr64_const(uint64_t x) {
    const uint32_t lo = static_cast<uint32_t>(x);
    const uint32_t hi = static_cast<uint32_t>(x >> 32);
    if constexpr (N == 32U) {
        return (static_cast<uint64_t>(lo) << 32) | static_cast<uint64_t>(hi);
    } else if constexpr (N == 24U) {
        const uint32_t nlo = __byte_perm(lo, hi, 0x6543U);
        const uint32_t nhi = __byte_perm(hi, lo, 0x6543U);
        return (static_cast<uint64_t>(nhi) << 32) | static_cast<uint64_t>(nlo);
    } else if constexpr (N == 16U) {
        const uint32_t nlo = __byte_perm(lo, hi, 0x5432U);
        const uint32_t nhi = __byte_perm(hi, lo, 0x5432U);
        return (static_cast<uint64_t>(nhi) << 32) | static_cast<uint64_t>(nlo);
    } else if constexpr (N == 63U) {
        const uint32_t nlo = __funnelshift_l(hi, lo, 1U);
        const uint32_t nhi = __funnelshift_l(lo, hi, 1U);
        return (static_cast<uint64_t>(nhi) << 32) | static_cast<uint64_t>(nlo);
    } else {
        return (x >> N) | (x << (64U - N));
    }
}

__device__ __forceinline__ void dev_g(uint64_t& a, uint64_t& b, uint64_t& c, uint64_t& d,
                                      uint64_t x, uint64_t y) {
    a = a + b + x;
    d = dev_rotr64_const<32U>(d ^ a);
    c = c + d;
    b = dev_rotr64_const<24U>(b ^ c);
    a = a + b + y;
    d = dev_rotr64_const<16U>(d ^ a);
    c = c + d;
    b = dev_rotr64_const<63U>(b ^ c);
}

// Pure-register 16-word RFC 7693 BLAKE2b-256 compression (0 B stack frame, 0 B spills on sm_90a).
__device__ __forceinline__ void dev_blake2b_compress_words(uint64_t h[8],
                                                           const uint64_t m[16],
                                                           uint64_t t0,
                                                           uint64_t t1,
                                                           bool last) {
    uint64_t v0 = h[0], v1 = h[1], v2 = h[2], v3 = h[3];
    uint64_t v4 = h[4], v5 = h[5], v6 = h[6], v7 = h[7];
    uint64_t v8 = kPcsBlake2bIv[0], v9 = kPcsBlake2bIv[1], v10 = kPcsBlake2bIv[2], v11 = kPcsBlake2bIv[3];
    uint64_t v12 = kPcsBlake2bIv[4] ^ t0;
    uint64_t v13 = kPcsBlake2bIv[5] ^ t1;
    uint64_t v14 = last ? ~kPcsBlake2bIv[6] : kPcsBlake2bIv[6];
    uint64_t v15 = kPcsBlake2bIv[7];

#define PCS_B2B_ROUND(s0, s1, s2, s3, s4, s5, s6, s7, s8, s9, s10, s11, s12, s13, s14, s15) \
    do {                                                                                     \
        dev_g(v0, v4, v8,  v12, m[s0],  m[s1]);                                              \
        dev_g(v1, v5, v9,  v13, m[s2],  m[s3]);                                              \
        dev_g(v2, v6, v10, v14, m[s4],  m[s5]);                                              \
        dev_g(v3, v7, v11, v15, m[s6],  m[s7]);                                              \
        dev_g(v0, v5, v10, v15, m[s8],  m[s9]);                                              \
        dev_g(v1, v6, v11, v12, m[s10], m[s11]);                                             \
        dev_g(v2, v7, v8,  v13, m[s12], m[s13]);                                             \
        dev_g(v3, v4, v9,  v14, m[s14], m[s15]);                                             \
    } while (0)

    PCS_B2B_ROUND( 0,  1,  2,  3,  4,  5,  6,  7,  8,  9, 10, 11, 12, 13, 14, 15);
    PCS_B2B_ROUND(14, 10,  4,  8,  9, 15, 13,  6,  1, 12,  0,  2, 11,  7,  5,  3);
    PCS_B2B_ROUND(11,  8, 12,  0,  5,  2, 15, 13, 10, 14,  3,  6,  7,  1,  9,  4);
    PCS_B2B_ROUND( 7,  9,  3,  1, 13, 12, 11, 14,  2,  6,  5, 10,  4,  0, 15,  8);
    PCS_B2B_ROUND( 9,  0,  5,  7,  2,  4, 10, 15, 14,  1, 11, 12,  6,  8,  3, 13);
    PCS_B2B_ROUND( 2, 12,  6, 10,  0, 11,  8,  3,  4, 13,  7,  5, 15, 14,  1,  9);
    PCS_B2B_ROUND(12,  5,  1, 15, 14, 13,  4, 10,  0,  7,  6,  3,  9,  2,  8, 11);
    PCS_B2B_ROUND(13, 11,  7, 14, 12,  1,  3,  9,  5,  0, 15,  4,  8,  6,  2, 10);
    PCS_B2B_ROUND( 6, 15, 14,  9, 11,  3,  0,  8, 12,  2, 13,  7,  1,  4, 10,  5);
    PCS_B2B_ROUND(10,  2,  8,  4,  7,  6,  1,  5, 15, 11,  9, 14,  3, 12, 13,  0);
    PCS_B2B_ROUND( 0,  1,  2,  3,  4,  5,  6,  7,  8,  9, 10, 11, 12, 13, 14, 15);
    PCS_B2B_ROUND(14, 10,  4,  8,  9, 15, 13,  6,  1, 12,  0,  2, 11,  7,  5,  3);
#undef PCS_B2B_ROUND

    h[0] ^= v0 ^ v8;
    h[1] ^= v1 ^ v9;
    h[2] ^= v2 ^ v10;
    h[3] ^= v3 ^ v11;
    h[4] ^= v4 ^ v12;
    h[5] ^= v5 ^ v13;
    h[6] ^= v6 ^ v14;
    h[7] ^= v7 ^ v15;
}

__device__ __forceinline__ void dev_init_b2b256(uint64_t h[8]) {
    h[0] = kPcsBlake2bIv[0] ^ 0x01010020ULL;  // fanout=1, depth=1, key_len=0, out_len=32
    h[1] = kPcsBlake2bIv[1];
    h[2] = kPcsBlake2bIv[2];
    h[3] = kPcsBlake2bIv[3];
    h[4] = kPcsBlake2bIv[4];
    h[5] = kPcsBlake2bIv[5];
    h[6] = kPcsBlake2bIv[6];
    h[7] = kPcsBlake2bIv[7];
}

__global__ void hash_aux_tree_leaves_ext_kernel(uint32_t tree_tag,
                                                uint32_t num_rows,
                                                uint64_t full_n_code,
                                                uint64_t col_off,
                                                uint64_t col_cnt,
                                                uint64_t cw_row_stride,
                                                const ExtField* __restrict__ cw,
                                                const uint8_t* __restrict__ salts_stripe,
                                                uint8_t* __restrict__ leaves_stripe_out) {
    const uint64_t local_col = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (local_col >= col_cnt) return;
    const uint64_t global_col = col_off + local_col;

    uint64_t h[8];
    dev_init_b2b256(h);

    const uint64_t* salt_w = reinterpret_cast<const uint64_t*>(salts_stripe + local_col * 16ULL);
    const uint64_t w0 = 0x315841504B5A4100ULL;  // 0x00 || "AZKPAX1" LE64
    const uint64_t w1 = static_cast<uint64_t>(tree_tag) | (static_cast<uint64_t>(num_rows) << 32);
    const uint64_t w2 = full_n_code;
    const uint64_t w3 = global_col;
    const uint64_t w4 = salt_w[0];
    const uint64_t w5 = salt_w[1];

    const uint64_t total_words = 6ULL + 3ULL * static_cast<uint64_t>(num_rows);
    uint64_t t0 = 0ULL;
    uint64_t t1 = 0ULL;

    if (num_rows <= 3U) {
        uint64_t m[16] = {w0, w1, w2, w3, w4, w5, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL};
        const ExtField e0 = cw[local_col];
        m[6] = e0.c0.v;
        m[7] = e0.c1.v;
        m[8] = e0.c2.v;
        if (num_rows >= 2U) {
            const ExtField e1 = cw[cw_row_stride + local_col];
            m[9] = e1.c0.v;
            m[10] = e1.c1.v;
            m[11] = e1.c2.v;
        }
        if (num_rows >= 3U) {
            const ExtField e2 = cw[2ULL * cw_row_stride + local_col];
            m[12] = e2.c0.v;
            m[13] = e2.c1.v;
            m[14] = e2.c2.v;
        }
        dev_blake2b_compress_words(h, m, total_words * 8ULL, 0ULL, true);
    } else {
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
        for (uint64_t base = 0ULL; base < total_words; base += 16ULL) {
            uint64_t m[16];
            #pragma unroll
            for (int k = 0; k < 16; ++k) {
                m[k] = load_aux_word(base + static_cast<uint64_t>(k));
            }
            const bool is_final = (base + 16ULL >= total_words);
            const uint64_t blk_words = is_final ? (total_words - base) : 16ULL;
            const uint64_t inc = blk_words * 8ULL;
            t0 += inc;
            if (t0 < inc) t1 += 1ULL;
            dev_blake2b_compress_words(h, m, t0, t1, is_final);
        }
    }

    uint64_t* dst = reinterpret_cast<uint64_t*>(leaves_stripe_out + local_col * 32ULL);
    dst[0] = h[0];
    dst[1] = h[1];
    dst[2] = h[2];
    dst[3] = h[3];
}

__global__ void hash_master_leaves_chunk_fp_kernel(uint32_t tree_id,
                                                   uint32_t flags,
                                                   uint64_t m_rows,
                                                   uint64_t k_msg,
                                                   uint64_t full_n_code,
                                                   uint64_t col_off,
                                                   uint64_t col_cnt,
                                                   uint64_t cw_row_stride,
                                                   bool state_uses_local_col,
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
                                                   uint64_t* __restrict__ state_h,
                                                   uint8_t* __restrict__ leaves_stripe_out) {
    const uint64_t local_col = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (local_col >= col_cnt) return;
    const uint64_t global_col = col_off + local_col;
    const uint64_t state_col = state_uses_local_col ? local_col : global_col;

    uint64_t h[8];
    uint64_t t0 = 0ULL;
    uint64_t t1 = 0ULL;
    uint64_t hdr_words = 0ULL;
    if (is_first) {
        dev_init_b2b256(h);
        hdr_words = has_pmask ? 11ULL : 8ULL;
    } else {
        const uint64_t* src_h = state_h + state_col * 8ULL;
        #pragma unroll
        for (int i = 0; i < 8; ++i) h[i] = src_h[i];
        t0 = prev_bytes;
    }

    const uint64_t total_words = hdr_words + chunk_rows;
    for (uint64_t base = 0ULL; base < total_words; base += 16ULL) {
        uint64_t m[16];
        const bool is_end = (base + 16ULL >= total_words);
        const uint64_t blk_words = is_end ? (total_words - base) : 16ULL;

        if (is_first && base == 0ULL) {
            const uint64_t* salt_w = reinterpret_cast<const uint64_t*>(salts_stripe + local_col * 16ULL);
            m[0] = 0x31464C504B5A4100ULL;  // 0x00 || "AZKPLF1" LE64
            m[1] = static_cast<uint64_t>(tree_id) | (static_cast<uint64_t>(flags) << 32);
            m[2] = m_rows;
            m[3] = k_msg;
            m[4] = full_n_code;
            m[5] = global_col;
            m[6] = salt_w[0];
            m[7] = salt_w[1];
            if (has_pmask) {
                const ExtField pm = pmask_is_striped ? pmask_cw[local_col] : pmask_cw[global_col & zk_mask];
                m[8] = pm.c0.v;
                m[9] = pm.c1.v;
                m[10] = pm.c2.v;
                #pragma unroll
                for (int k = 0; k < 5; ++k) {
                    const uint64_t r = static_cast<uint64_t>(k);
                    m[11 + k] = (r < chunk_rows) ? chunk_cw[r * cw_row_stride + local_col].v : 0ULL;
                }
            } else {
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const uint64_t r = static_cast<uint64_t>(k);
                    m[8 + k] = (r < chunk_rows) ? chunk_cw[r * cw_row_stride + local_col].v : 0ULL;
                }
            }
        } else {
            const uint64_t r_base = base - hdr_words;
            if (!is_end || blk_words == 16ULL) {
                #pragma unroll
                for (int k = 0; k < 16; ++k) {
                    m[k] = chunk_cw[(r_base + static_cast<uint64_t>(k)) * cw_row_stride + local_col].v;
                }
            } else {
                #pragma unroll
                for (int k = 0; k < 16; ++k) {
                    const uint64_t ku = static_cast<uint64_t>(k);
                    m[k] = (ku < blk_words)
                               ? chunk_cw[(r_base + ku) * cw_row_stride + local_col].v
                               : 0ULL;
                }
            }
        }

        const uint64_t inc = blk_words * 8ULL;
        t0 += inc;
        if (t0 < inc) t1 += 1ULL;
        dev_blake2b_compress_words(h, m, t0, t1, is_last && is_end);
    }

    if (is_last) {
        uint64_t* dst = reinterpret_cast<uint64_t*>(leaves_stripe_out + local_col * 32ULL);
        dst[0] = h[0];
        dst[1] = h[1];
        dst[2] = h[2];
        dst[3] = h[3];
    } else {
        uint64_t* dst_h = state_h + state_col * 8ULL;
        #pragma unroll
        for (int i = 0; i < 8; ++i) dst_h[i] = h[i];
    }
}

__global__ void hash_master_leaves_chunk_ext_kernel(uint32_t tree_id,
                                                    uint32_t flags,
                                                    uint64_t m_rows,
                                                    uint64_t k_msg,
                                                    uint64_t full_n_code,
                                                    uint64_t col_off,
                                                    uint64_t col_cnt,
                                                    uint64_t cw_row_stride,
                                                    bool state_uses_local_col,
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
                                                    uint64_t* __restrict__ state_h,
                                                    uint8_t* __restrict__ leaves_stripe_out) {
    const uint64_t local_col = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (local_col >= col_cnt) return;
    const uint64_t global_col = col_off + local_col;
    const uint64_t state_col = state_uses_local_col ? local_col : global_col;

    uint64_t h[8];
    uint64_t t0 = 0ULL;
    uint64_t t1 = 0ULL;
    uint64_t hdr_words = 0ULL;
    uint64_t salt_lo = 0ULL, salt_hi = 0ULL;
    uint64_t pm_c0 = 0ULL, pm_c1 = 0ULL, pm_c2 = 0ULL;

    if (is_first) {
        dev_init_b2b256(h);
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
        const uint64_t* src_h = state_h + state_col * 8ULL;
        #pragma unroll
        for (int i = 0; i < 8; ++i) h[i] = src_h[i];
        t0 = prev_bytes;
    }

    const uint64_t total_words = hdr_words + 3ULL * chunk_rows;
    auto load_ext_word = [&](uint64_t wi) -> uint64_t {
        if (wi >= total_words) return 0ULL;
        if (is_first && wi < hdr_words) {
            if (wi == 0ULL) return 0x31464C504B5A4100ULL;  // 0x00 || "AZKPLF1" LE64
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

    for (uint64_t base = 0ULL; base < total_words; base += 16ULL) {
        uint64_t m[16];
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            m[k] = load_ext_word(base + static_cast<uint64_t>(k));
        }
        const bool is_end = (base + 16ULL >= total_words);
        const uint64_t blk_words = is_end ? (total_words - base) : 16ULL;
        const uint64_t inc = blk_words * 8ULL;
        t0 += inc;
        if (t0 < inc) t1 += 1ULL;
        dev_blake2b_compress_words(h, m, t0, t1, is_last && is_end);
    }

    if (is_last) {
        uint64_t* dst = reinterpret_cast<uint64_t*>(leaves_stripe_out + local_col * 32ULL);
        dst[0] = h[0];
        dst[1] = h[1];
        dst[2] = h[2];
        dst[3] = h[3];
    } else {
        uint64_t* dst_h = state_h + state_col * 8ULL;
        #pragma unroll
        for (int i = 0; i < 8; ++i) dst_h[i] = h[i];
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
// Precomputed Keyed BLAKE2b PRF Helpers & Kernels (0 B register spills!)
// ============================================================================

struct KeyedBlake2bInit {
    uint64_t h[8];
};

inline uint64_t host_rotr64(uint64_t x, uint32_t n) noexcept {
    return (x >> n) | (x << (64U - n));
}

KeyedBlake2bInit precompute_keyed_blake2b_state(const Seed256& seed, uint32_t out_len) noexcept {
    static constexpr uint64_t kIv[8] = {
        0x6a09e667f3bcc908ULL, 0xbb67ae8584caa73bULL,
        0x3c6ef372fe94f82bULL, 0xa54ff53a5f1d36f1ULL,
        0x510e527fade682d1ULL, 0x9b05688c2b3e6c1fULL,
        0x1f83d9abfb41bd6bULL, 0x5be0cd19137e2179ULL,
    };
    static constexpr uint8_t kSig[12][16] = {
        {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15},
        {14, 10, 4, 8, 9, 15, 13, 6, 1, 12, 0, 2, 11, 7, 5, 3},
        {11, 8, 12, 0, 5, 2, 15, 13, 10, 14, 3, 6, 7, 1, 9, 4},
        {7, 9, 3, 1, 13, 12, 11, 14, 2, 6, 5, 10, 4, 0, 15, 8},
        {9, 0, 5, 7, 2, 4, 10, 15, 14, 1, 11, 12, 6, 8, 3, 13},
        {2, 12, 6, 10, 0, 11, 8, 3, 4, 13, 7, 5, 15, 14, 1, 9},
        {12, 5, 1, 15, 14, 13, 4, 10, 0, 7, 6, 3, 9, 2, 8, 11},
        {13, 11, 7, 14, 12, 1, 3, 9, 5, 0, 15, 4, 8, 6, 2, 10},
        {6, 15, 14, 9, 11, 3, 0, 8, 12, 2, 13, 7, 1, 4, 10, 5},
        {10, 2, 8, 4, 7, 6, 1, 5, 15, 11, 9, 14, 3, 12, 13, 0},
        {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15},
        {14, 10, 4, 8, 9, 15, 13, 6, 1, 12, 0, 2, 11, 7, 5, 3},
    };
    uint64_t h[8];
    for (int i = 0; i < 8; ++i) h[i] = kIv[i];
    h[0] ^= 0x01010000ULL ^ (32ULL << 8) ^ static_cast<uint64_t>(out_len);

    uint64_t m[16]{};
    for (int i = 0; i < 4; ++i) {
        const uint8_t* p = seed.data() + 8 * i;
        m[i] = static_cast<uint64_t>(p[0]) | (static_cast<uint64_t>(p[1]) << 8) |
               (static_cast<uint64_t>(p[2]) << 16) | (static_cast<uint64_t>(p[3]) << 24) |
               (static_cast<uint64_t>(p[4]) << 32) | (static_cast<uint64_t>(p[5]) << 40) |
               (static_cast<uint64_t>(p[6]) << 48) | (static_cast<uint64_t>(p[7]) << 56);
    }

    uint64_t v[16];
    for (int i = 0; i < 8; ++i) {
        v[i] = h[i];
        v[i + 8] = kIv[i];
    }
    v[12] ^= 128ULL;
    auto g = [&](int a, int b, int c, int d, uint64_t x, uint64_t y) {
        v[a] = v[a] + v[b] + x;
        v[d] = host_rotr64(v[d] ^ v[a], 32);
        v[c] = v[c] + v[d];
        v[b] = host_rotr64(v[b] ^ v[c], 24);
        v[a] = v[a] + v[b] + y;
        v[d] = host_rotr64(v[d] ^ v[a], 16);
        v[c] = v[c] + v[d];
        v[b] = host_rotr64(v[b] ^ v[c], 63);
    };
    for (int r = 0; r < 12; ++r) {
        const uint8_t* s = kSig[r];
        g(0, 4, 8, 12, m[s[0]], m[s[1]]);
        g(1, 5, 9, 13, m[s[2]], m[s[3]]);
        g(2, 6, 10, 14, m[s[4]], m[s[5]]);
        g(3, 7, 11, 15, m[s[6]], m[s[7]]);
        g(0, 5, 10, 15, m[s[8]], m[s[9]]);
        g(1, 6, 11, 12, m[s[10]], m[s[11]]);
        g(2, 7, 8, 13, m[s[12]], m[s[13]]);
        g(3, 4, 9, 14, m[s[14]], m[s[15]]);
    }
    KeyedBlake2bInit out{};
    for (int i = 0; i < 8; ++i) out.h[i] = h[i] ^ v[i] ^ v[i + 8];
    return out;
}

__device__ __forceinline__ uint64_t dev_sel_m5(uint8_t idx,
                                               uint64_t m0, uint64_t m1,
                                               uint64_t m2, uint64_t m3, uint64_t m4) {
    if (idx == 0U) return m0;
    if (idx == 1U) return m1;
    if (idx == 2U) return m2;
    if (idx == 3U) return m3;
    if (idx == 4U) return m4;
    return 0ULL;
}

__device__ __forceinline__ void dev_blake2b_final_5words(const KeyedBlake2bInit& ks,
                                                         uint64_t total_bytes,
                                                         uint64_t m0, uint64_t m1,
                                                         uint64_t m2, uint64_t m3, uint64_t m4,
                                                         uint64_t& h0, uint64_t& h1,
                                                         uint64_t& h2, uint64_t& h3,
                                                         uint64_t& h4, uint64_t& h5,
                                                         uint64_t& h6, uint64_t& h7) {
    uint64_t v0 = ks.h[0], v1 = ks.h[1], v2 = ks.h[2], v3 = ks.h[3];
    uint64_t v4 = ks.h[4], v5 = ks.h[5], v6 = ks.h[6], v7 = ks.h[7];
    uint64_t v8 = kPcsBlake2bIv[0], v9 = kPcsBlake2bIv[1], v10 = kPcsBlake2bIv[2], v11 = kPcsBlake2bIv[3];
    uint64_t v12 = kPcsBlake2bIv[4] ^ total_bytes;
    uint64_t v13 = kPcsBlake2bIv[5];
    uint64_t v14 = ~kPcsBlake2bIv[6];
    uint64_t v15 = kPcsBlake2bIv[7];

    #pragma unroll 1
    for (int r = 0; r < 12; ++r) {
        const uint8_t* s = kPcsBlake2bSigma[r];
        dev_g(v0, v4, v8,  v12, dev_sel_m5(s[0],  m0, m1, m2, m3, m4), dev_sel_m5(s[1],  m0, m1, m2, m3, m4));
        dev_g(v1, v5, v9,  v13, dev_sel_m5(s[2],  m0, m1, m2, m3, m4), dev_sel_m5(s[3],  m0, m1, m2, m3, m4));
        dev_g(v2, v6, v10, v14, dev_sel_m5(s[4],  m0, m1, m2, m3, m4), dev_sel_m5(s[5],  m0, m1, m2, m3, m4));
        dev_g(v3, v7, v11, v15, dev_sel_m5(s[6],  m0, m1, m2, m3, m4), dev_sel_m5(s[7],  m0, m1, m2, m3, m4));
        dev_g(v0, v5, v10, v15, dev_sel_m5(s[8],  m0, m1, m2, m3, m4), dev_sel_m5(s[9],  m0, m1, m2, m3, m4));
        dev_g(v1, v6, v11, v12, dev_sel_m5(s[10], m0, m1, m2, m3, m4), dev_sel_m5(s[11], m0, m1, m2, m3, m4));
        dev_g(v2, v7, v8,  v13, dev_sel_m5(s[12], m0, m1, m2, m3, m4), dev_sel_m5(s[13], m0, m1, m2, m3, m4));
        dev_g(v3, v4, v9,  v14, dev_sel_m5(s[14], m0, m1, m2, m3, m4), dev_sel_m5(s[15], m0, m1, m2, m3, m4));
    }
    h0 = ks.h[0] ^ v0 ^ v8;
    h1 = ks.h[1] ^ v1 ^ v9;
    h2 = ks.h[2] ^ v2 ^ v10;
    h3 = ks.h[3] ^ v3 ^ v11;
    h4 = ks.h[4] ^ v4 ^ v12;
    h5 = ks.h[5] ^ v5 ^ v13;
    h6 = ks.h[6] ^ v6 ^ v14;
    h7 = ks.h[7] ^ v7 ^ v15;
}

__device__ __forceinline__ Fp dev_reduce_512_words_mod_p(uint64_t h0, uint64_t h1, uint64_t h2, uint64_t h3,
                                                         uint64_t h4, uint64_t h5, uint64_t h6, uint64_t h7) {
    constexpr Fp eps = Fp::from_raw_unchecked(GOLDILOCKS_EPS);
    Fp acc = Fp(h7);
    acc = acc * eps + Fp(h6);
    acc = acc * eps + Fp(h5);
    acc = acc * eps + Fp(h4);
    acc = acc * eps + Fp(h3);
    acc = acc * eps + Fp(h2);
    acc = acc * eps + Fp(h1);
    acc = acc * eps + Fp(h0);
    return acc;
}

__device__ __forceinline__ Fp dev_derive_fp_blinder(const KeyedBlake2bInit& ks512,
                                                    uint32_t tree_id,
                                                    uint64_t row_idx,
                                                    uint64_t blinder_idx) {
    const uint64_t m0 = 0x4652505F504B5A41ULL;  // "AZKP_PRF"
    const uint64_t m1 = 0x3150465FULL | (static_cast<uint64_t>(tree_id) << 32);  // "_FP1" || tree_id
    uint64_t h0, h1, h2, h3, h4, h5, h6, h7;
    dev_blake2b_final_5words(ks512, 160ULL, m0, m1, row_idx, blinder_idx, 0ULL,
                             h0, h1, h2, h3, h4, h5, h6, h7);
    return dev_reduce_512_words_mod_p(h0, h1, h2, h3, h4, h5, h6, h7);
}

__device__ __forceinline__ ExtField dev_derive_ext_row_blinder(const KeyedBlake2bInit& ks512,
                                                               uint32_t tree_id,
                                                               uint64_t row_idx,
                                                               uint64_t blinder_idx) {
    const uint64_t m0 = 0x4652505F504B5A41ULL;  // "AZKP_PRF"
    const uint64_t m1 = 0x3152455FULL | (static_cast<uint64_t>(tree_id) << 32);  // "_ER1" || tree_id
    uint64_t h0, h1, h2, h3, h4, h5, h6, h7;
    dev_blake2b_final_5words(ks512, 161ULL, m0, m1, row_idx, blinder_idx, 0ULL,
                             h0, h1, h2, h3, h4, h5, h6, h7);
    const Fp c0 = dev_reduce_512_words_mod_p(h0, h1, h2, h3, h4, h5, h6, h7);
    dev_blake2b_final_5words(ks512, 161ULL, m0, m1, row_idx, blinder_idx, 1ULL,
                             h0, h1, h2, h3, h4, h5, h6, h7);
    const Fp c1 = dev_reduce_512_words_mod_p(h0, h1, h2, h3, h4, h5, h6, h7);
    dev_blake2b_final_5words(ks512, 161ULL, m0, m1, row_idx, blinder_idx, 2ULL,
                             h0, h1, h2, h3, h4, h5, h6, h7);
    const Fp c2 = dev_reduce_512_words_mod_p(h0, h1, h2, h3, h4, h5, h6, h7);
    return ExtField(c0, c1, c2);
}

__device__ __forceinline__ ExtField dev_derive_ext_stream_blinder(const KeyedBlake2bInit& ks512,
                                                                  uint32_t stream_id,
                                                                  uint64_t idx) {
    const uint64_t m0 = 0x4652505F504B5A41ULL;  // "AZKP_PRF"
    const uint64_t m1 = 0x3158455FULL | (static_cast<uint64_t>(stream_id) << 32);  // "_EX1" || stream_id
    uint64_t h0, h1, h2, h3, h4, h5, h6, h7;
    dev_blake2b_final_5words(ks512, 153ULL, m0, m1, idx, 0ULL, 0ULL,
                             h0, h1, h2, h3, h4, h5, h6, h7);
    const Fp c0 = dev_reduce_512_words_mod_p(h0, h1, h2, h3, h4, h5, h6, h7);
    dev_blake2b_final_5words(ks512, 153ULL, m0, m1, idx, 1ULL, 0ULL,
                             h0, h1, h2, h3, h4, h5, h6, h7);
    const Fp c1 = dev_reduce_512_words_mod_p(h0, h1, h2, h3, h4, h5, h6, h7);
    dev_blake2b_final_5words(ks512, 153ULL, m0, m1, idx, 2ULL, 0ULL,
                             h0, h1, h2, h3, h4, h5, h6, h7);
    const Fp c2 = dev_reduce_512_words_mod_p(h0, h1, h2, h3, h4, h5, h6, h7);
    return ExtField(c0, c1, c2);
}

// Fully unrolled 3-word keyed BLAKE2b final block (m[3..15] == 0 compile-time constants -> 0 sigma loads, 0 branches).
__device__ __forceinline__ void dev_blake2b_final_3words_h01(const KeyedBlake2bInit& ks,
                                                             uint64_t total_bytes,
                                                             uint64_t m0,
                                                             uint64_t m1,
                                                             uint64_t m2,
                                                             uint64_t& h0_out,
                                                             uint64_t& h1_out) {
    uint64_t v0 = ks.h[0], v1 = ks.h[1], v2 = ks.h[2], v3 = ks.h[3];
    uint64_t v4 = ks.h[4], v5 = ks.h[5], v6 = ks.h[6], v7 = ks.h[7];
    uint64_t v8 = kPcsBlake2bIv[0], v9 = kPcsBlake2bIv[1], v10 = kPcsBlake2bIv[2], v11 = kPcsBlake2bIv[3];
    uint64_t v12 = kPcsBlake2bIv[4] ^ total_bytes;
    uint64_t v13 = kPcsBlake2bIv[5];
    uint64_t v14 = ~kPcsBlake2bIv[6];
    uint64_t v15 = kPcsBlake2bIv[7];

    auto mw = [&](int idx) -> uint64_t {
        if (idx == 0) return m0;
        if (idx == 1) return m1;
        if (idx == 2) return m2;
        return 0ULL;
    };

#define PCS_B2B3_ROUND(s0, s1, s2, s3, s4, s5, s6, s7, s8, s9, s10, s11, s12, s13, s14, s15) \
    do {                                                                                      \
        dev_g(v0, v4, v8,  v12, mw(s0),  mw(s1));                                             \
        dev_g(v1, v5, v9,  v13, mw(s2),  mw(s3));                                             \
        dev_g(v2, v6, v10, v14, mw(s4),  mw(s5));                                             \
        dev_g(v3, v7, v11, v15, mw(s6),  mw(s7));                                             \
        dev_g(v0, v5, v10, v15, mw(s8),  mw(s9));                                             \
        dev_g(v1, v6, v11, v12, mw(s10), mw(s11));                                            \
        dev_g(v2, v7, v8,  v13, mw(s12), mw(s13));                                            \
        dev_g(v3, v4, v9,  v14, mw(s14), mw(s15));                                            \
    } while (0)

    PCS_B2B3_ROUND( 0,  1,  2,  3,  4,  5,  6,  7,  8,  9, 10, 11, 12, 13, 14, 15);
    PCS_B2B3_ROUND(14, 10,  4,  8,  9, 15, 13,  6,  1, 12,  0,  2, 11,  7,  5,  3);
    PCS_B2B3_ROUND(11,  8, 12,  0,  5,  2, 15, 13, 10, 14,  3,  6,  7,  1,  9,  4);
    PCS_B2B3_ROUND( 7,  9,  3,  1, 13, 12, 11, 14,  2,  6,  5, 10,  4,  0, 15,  8);
    PCS_B2B3_ROUND( 9,  0,  5,  7,  2,  4, 10, 15, 14,  1, 11, 12,  6,  8,  3, 13);
    PCS_B2B3_ROUND( 2, 12,  6, 10,  0, 11,  8,  3,  4, 13,  7,  5, 15, 14,  1,  9);
    PCS_B2B3_ROUND(12,  5,  1, 15, 14, 13,  4, 10,  0,  7,  6,  3,  9,  2,  8, 11);
    PCS_B2B3_ROUND(13, 11,  7, 14, 12,  1,  3,  9,  5,  0, 15,  4,  8,  6,  2, 10);
    PCS_B2B3_ROUND( 6, 15, 14,  9, 11,  3,  0,  8, 12,  2, 13,  7,  1,  4, 10,  5);
    PCS_B2B3_ROUND(10,  2,  8,  4,  7,  6,  1,  5, 15, 11,  9, 14,  3, 12, 13,  0);
    PCS_B2B3_ROUND( 0,  1,  2,  3,  4,  5,  6,  7,  8,  9, 10, 11, 12, 13, 14, 15);
    PCS_B2B3_ROUND(14, 10,  4,  8,  9, 15, 13,  6,  1, 12,  0,  2, 11,  7,  5,  3);
#undef PCS_B2B3_ROUND

    h0_out = ks.h[0] ^ v0 ^ v8;
    h1_out = ks.h[1] ^ v1 ^ v9;
}

__global__ void fill_column_salts_kernel(KeyedBlake2bInit ks256,
                                         uint32_t tree_id,
                                         uint64_t col_start,
                                         uint64_t count,
                                         uint8_t* __restrict__ salts_out) {
    const uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    const uint64_t m0 = 0x4652505F504B5A41ULL;  // "AZKP_PRF"
    const uint64_t m1 = 0x314C535FULL | (static_cast<uint64_t>(tree_id) << 32);  // "_SL1" || tree_id
    for (uint64_t i = tid; i < count; i += stride) {
        uint64_t h0 = 0ULL, h1 = 0ULL;
        dev_blake2b_final_3words_h01(ks256, 152ULL, m0, m1, col_start + i, h0, h1);
        uint8_t* p = salts_out + i * 16ULL;
        p[0] = static_cast<uint8_t>(h0 & 0xFFULL);
        p[1] = static_cast<uint8_t>((h0 >> 8) & 0xFFULL);
        p[2] = static_cast<uint8_t>((h0 >> 16) & 0xFFULL);
        p[3] = static_cast<uint8_t>((h0 >> 24) & 0xFFULL);
        p[4] = static_cast<uint8_t>((h0 >> 32) & 0xFFULL);
        p[5] = static_cast<uint8_t>((h0 >> 40) & 0xFFULL);
        p[6] = static_cast<uint8_t>((h0 >> 48) & 0xFFULL);
        p[7] = static_cast<uint8_t>((h0 >> 56) & 0xFFULL);
        p[8] = static_cast<uint8_t>(h1 & 0xFFULL);
        p[9] = static_cast<uint8_t>((h1 >> 8) & 0xFFULL);
        p[10] = static_cast<uint8_t>((h1 >> 16) & 0xFFULL);
        p[11] = static_cast<uint8_t>((h1 >> 24) & 0xFFULL);
        p[12] = static_cast<uint8_t>((h1 >> 32) & 0xFFULL);
        p[13] = static_cast<uint8_t>((h1 >> 40) & 0xFFULL);
        p[14] = static_cast<uint8_t>((h1 >> 48) & 0xFFULL);
        p[15] = static_cast<uint8_t>((h1 >> 56) & 0xFFULL);
    }
}

__global__ void fill_fp_blinders_kernel(KeyedBlake2bInit ks512,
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
        out_dense[idx] = dev_derive_fp_blinder(ks512, tree_id, row_start + r, j);
    }
}

__global__ void fill_ext_blinders_kernel(KeyedBlake2bInit ks512,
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
        out_dense[idx] = dev_derive_ext_row_blinder(ks512, tree_id, row_start + r, j);
    }
}

__global__ void fill_ext_stream_blinders_kernel(KeyedBlake2bInit ks512,
                                                uint32_t stream_id,
                                                uint64_t idx_start,
                                                uint64_t count,
                                                ExtField* __restrict__ out) {
    const uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t i = tid; i < count; i += stride) {
        out[i] = dev_derive_ext_stream_blinder(ks512, stream_id, idx_start + i);
    }
}

// ============================================================================
// Fused GPU Blinder Row Combiner Kernels (0 H2D for blinding tail!)
// ============================================================================

__global__ void combine_rows_blinders_fp_kernel(KeyedBlake2bInit ks512,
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
            const Fp b = dev_derive_fp_blinder(ks512, tree_id, r, j);
            acc += wr * b;
        }
    }
    out_tail[j] = acc;
}

__global__ void combine_rows_blinders_ext_kernel(KeyedBlake2bInit ks512,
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
            const ExtField b = dev_derive_ext_row_blinder(ks512, tree_id, r, j);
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
// Wave-2 In-VRAM Zero-Bounce Commit, Merkle, IMMA.16832, Factored RowDots & CodeSwitch Kernels
// ============================================================================

__device__ __forceinline__ void dev_derive_column_salt_words(const KeyedBlake2bInit& ks256,
                                                             uint32_t tree_id,
                                                             uint64_t col_idx,
                                                             uint64_t& salt_lo,
                                                             uint64_t& salt_hi) {
    const uint64_t m0 = 0x4652505F504B5A41ULL;  // "AZKP_PRF"
    const uint64_t m1 = 0x314C535FULL | (static_cast<uint64_t>(tree_id) << 32);  // "_SL1" || tree_id
    dev_blake2b_final_3words_h01(ks256, 152ULL, m0, m1, col_idx, salt_lo, salt_hi);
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

__global__ void fill_strided_fp_blinders_kernel(KeyedBlake2bInit ks512,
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
        d_coeffs[r * k_msg + k_data + j] = dev_derive_fp_blinder(ks512, tree_id, row_start + r, j);
    }
}

__global__ void fill_strided_ext_blinders_kernel(KeyedBlake2bInit ks512,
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
        d_coeffs[r * k_msg + k_data + j] = dev_derive_ext_row_blinder(ks512, tree_id, row_start + r, j);
    }
}

// Coset-major Master Tree BLAKE2b-256 leaf hasher (Fp):
// - Zero host codeword bounce, zero interleave transpose, skip-T3 NTT index mapping, on-the-fly salts, coalesced SoA state_h!
__global__ void hash_master_cosets_chunk_fp_kernel(uint32_t tree_id,
                                                   uint32_t flags,
                                                   uint64_t m_rows,
                                                   uint64_t k_msg,
                                                   uint32_t log_k_msg,
                                                   uint32_t log_rate_inv,
                                                   uint32_t t3_log_n1,
                                                   uint32_t t3_log_n2,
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
                                                   KeyedBlake2bInit ks256,
                                                   const Fp* __restrict__ d_coset_cw,
                                                   const ExtField* __restrict__ d_pmask_cw,
                                                   uint64_t* __restrict__ d_state_h_soa,
                                                   uint8_t* __restrict__ d_leaves_out) {
    const uint64_t total_cols = static_cast<uint64_t>(coset_count) << log_k_msg;
    const uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid >= total_cols) return;

    const uint64_t k_mask = k_msg - 1ULL;
    const uint64_t local_k = tid & k_mask;
    const uint64_t q = (t3_log_n1 > 0U)
                           ? (((local_k & ((1ULL << t3_log_n2) - 1ULL)) << t3_log_n1) | (local_k >> t3_log_n2))
                           : local_k;
    const uint32_t gc = static_cast<uint32_t>(tid >> log_k_msg);
    const uint32_t c = coset_start + gc;
    const uint64_t global_col = (q << log_rate_inv) + static_cast<uint64_t>(c);
    const uint64_t state_col = state_uses_local ? tid : ((static_cast<uint64_t>(c) << log_k_msg) + local_k);

    uint64_t h[8];
    uint64_t t0 = 0ULL;
    uint64_t t1 = 0ULL;
    uint64_t hdr_words = 0ULL;
    uint64_t salt_lo = 0ULL, salt_hi = 0ULL;
    if (is_first) {
        dev_init_b2b256(h);
        hdr_words = has_pmask ? 11ULL : 8ULL;
        dev_derive_column_salt_words(ks256, tree_id, global_col, salt_lo, salt_hi);
    } else {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            h[i] = d_state_h_soa[static_cast<uint64_t>(i) * state_stride + state_col];
        }
        t0 = prev_bytes;
    }

    const uint64_t row_stride = static_cast<uint64_t>(coset_count) << log_k_msg;
    const uint64_t cw_col_off = (static_cast<uint64_t>(gc) << log_k_msg) + local_k;
    const uint64_t total_words = hdr_words + chunk_rows;

    for (uint64_t base = 0ULL; base < total_words; base += 16ULL) {
        uint64_t m[16];
        const bool is_end = (base + 16ULL >= total_words);
        const uint64_t blk_words = is_end ? (total_words - base) : 16ULL;

        if (is_first && base == 0ULL) {
            m[0] = 0x31464C504B5A4100ULL;  // 0x00 || "AZKPLF1" LE64
            m[1] = static_cast<uint64_t>(tree_id) | (static_cast<uint64_t>(flags) << 32);
            m[2] = m_rows;
            m[3] = k_msg;
            m[4] = full_n_code;
            m[5] = global_col;
            m[6] = salt_lo;
            m[7] = salt_hi;
            if (has_pmask) {
                const ExtField pm = d_pmask_cw[global_col & zk_mask];
                m[8] = pm.c0.v;
                m[9] = pm.c1.v;
                m[10] = pm.c2.v;
                #pragma unroll
                for (int k = 0; k < 5; ++k) {
                    const uint64_t r = static_cast<uint64_t>(k);
                    m[11 + k] = (r < chunk_rows) ? d_coset_cw[r * row_stride + cw_col_off].v : 0ULL;
                }
            } else {
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const uint64_t r = static_cast<uint64_t>(k);
                    m[8 + k] = (r < chunk_rows) ? d_coset_cw[r * row_stride + cw_col_off].v : 0ULL;
                }
            }
        } else {
            const uint64_t r_base = base - hdr_words;
            if (!is_end || blk_words == 16ULL) {
                #pragma unroll
                for (int k = 0; k < 16; ++k) {
                    m[k] = d_coset_cw[(r_base + static_cast<uint64_t>(k)) * row_stride + cw_col_off].v;
                }
            } else {
                #pragma unroll
                for (int k = 0; k < 16; ++k) {
                    const uint64_t ku = static_cast<uint64_t>(k);
                    m[k] = (ku < blk_words)
                               ? d_coset_cw[(r_base + ku) * row_stride + cw_col_off].v
                               : 0ULL;
                }
            }
        }

        const uint64_t inc = blk_words * 8ULL;
        t0 += inc;
        if (t0 < inc) t1 += 1ULL;
        dev_blake2b_compress_words(h, m, t0, t1, is_last && is_end);
    }

    if (is_last) {
        ulonglong4* dst = reinterpret_cast<ulonglong4*>(d_leaves_out + global_col * 32ULL);
        *dst = make_ulonglong4(h[0], h[1], h[2], h[3]);
    } else {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            d_state_h_soa[static_cast<uint64_t>(i) * state_stride + state_col] = h[i];
        }
    }
}

// Coset-major Master Tree BLAKE2b-256 leaf hasher (ExtField):
__global__ void hash_master_cosets_chunk_ext_kernel(uint32_t tree_id,
                                                    uint32_t flags,
                                                    uint64_t m_rows,
                                                    uint64_t k_msg,
                                                    uint32_t log_k_msg,
                                                    uint32_t log_rate_inv,
                                                    uint32_t t3_log_n1,
                                                    uint32_t t3_log_n2,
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
                                                    KeyedBlake2bInit ks256,
                                                    const ExtField* __restrict__ d_coset_cw,
                                                    const ExtField* __restrict__ d_pmask_cw,
                                                    uint64_t* __restrict__ d_state_h_soa,
                                                    uint8_t* __restrict__ d_leaves_out) {
    const uint64_t total_cols = static_cast<uint64_t>(coset_count) << log_k_msg;
    const uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid >= total_cols) return;

    const uint64_t k_mask = k_msg - 1ULL;
    const uint64_t local_k = tid & k_mask;
    const uint64_t q = (t3_log_n1 > 0U)
                           ? (((local_k & ((1ULL << t3_log_n2) - 1ULL)) << t3_log_n1) | (local_k >> t3_log_n2))
                           : local_k;
    const uint32_t gc = static_cast<uint32_t>(tid >> log_k_msg);
    const uint32_t c = coset_start + gc;
    const uint64_t global_col = (q << log_rate_inv) + static_cast<uint64_t>(c);
    const uint64_t state_col = state_uses_local ? tid : ((static_cast<uint64_t>(c) << log_k_msg) + local_k);

    uint64_t h[8];
    uint64_t t0 = 0ULL;
    uint64_t t1 = 0ULL;
    uint64_t hdr_words = 0ULL;
    uint64_t salt_lo = 0ULL, salt_hi = 0ULL;
    uint64_t pm_c0 = 0ULL, pm_c1 = 0ULL, pm_c2 = 0ULL;
    if (is_first) {
        dev_init_b2b256(h);
        hdr_words = has_pmask ? 11ULL : 8ULL;
        dev_derive_column_salt_words(ks256, tree_id, global_col, salt_lo, salt_hi);
        if (has_pmask) {
            const ExtField pm = d_pmask_cw[global_col & zk_mask];
            pm_c0 = pm.c0.v;
            pm_c1 = pm.c1.v;
            pm_c2 = pm.c2.v;
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            h[i] = d_state_h_soa[static_cast<uint64_t>(i) * state_stride + state_col];
        }
        t0 = prev_bytes;
    }

    const uint64_t row_stride = static_cast<uint64_t>(coset_count) << log_k_msg;
    const uint64_t cw_col_off = (static_cast<uint64_t>(gc) << log_k_msg) + local_k;
    const uint64_t total_words = hdr_words + 3ULL * chunk_rows;

    auto load_ext_word = [&](uint64_t wi) -> uint64_t {
        if (wi >= total_words) return 0ULL;
        if (is_first && wi < hdr_words) {
            if (wi == 0ULL) return 0x31464C504B5A4100ULL;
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

    for (uint64_t base = 0ULL; base < total_words; base += 16ULL) {
        uint64_t m[16];
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            m[k] = load_ext_word(base + static_cast<uint64_t>(k));
        }
        const bool is_end = (base + 16ULL >= total_words);
        const uint64_t blk_words = is_end ? (total_words - base) : 16ULL;
        const uint64_t inc = blk_words * 8ULL;
        t0 += inc;
        if (t0 < inc) t1 += 1ULL;
        dev_blake2b_compress_words(h, m, t0, t1, is_last && is_end);
    }

    if (is_last) {
        ulonglong4* dst = reinterpret_cast<ulonglong4*>(d_leaves_out + global_col * 32ULL);
        *dst = make_ulonglong4(h[0], h[1], h[2], h[3]);
    } else {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            d_state_h_soa[static_cast<uint64_t>(i) * state_stride + state_col] = h[i];
        }
    }
}

// Coset-major AuxExtTree BLAKE2b-256 leaf hasher (all num_rows resident in d_coset_cw, on-the-fly salts!).
__global__ void hash_aux_cosets_ext_kernel(uint32_t tree_tag,
                                           uint32_t num_rows,
                                           uint64_t k_msg,
                                           uint32_t log_k_msg,
                                           uint32_t log_rate_inv,
                                           uint32_t t3_log_n1,
                                           uint32_t t3_log_n2,
                                           uint64_t full_n_code,
                                           uint32_t coset_start,
                                           uint32_t coset_count,
                                           KeyedBlake2bInit ks256,
                                           const ExtField* __restrict__ d_coset_cw,
                                           uint8_t* __restrict__ d_leaves_out) {
    const uint64_t total_cols = static_cast<uint64_t>(coset_count) << log_k_msg;
    const uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid >= total_cols) return;

    const uint64_t local_k = tid & (k_msg - 1ULL);
    const uint64_t q = (t3_log_n1 > 0U)
                           ? (((local_k & ((1ULL << t3_log_n2) - 1ULL)) << t3_log_n1) | (local_k >> t3_log_n2))
                           : local_k;
    const uint32_t gc = static_cast<uint32_t>(tid >> log_k_msg);
    const uint32_t c = coset_start + gc;
    const uint64_t global_col = (q << log_rate_inv) + static_cast<uint64_t>(c);

    uint64_t salt_lo = 0ULL, salt_hi = 0ULL;
    dev_derive_column_salt_words(ks256, tree_tag, global_col, salt_lo, salt_hi);

    uint64_t h[8];
    dev_init_b2b256(h);

    const uint64_t w0 = 0x315841504B5A4100ULL;  // 0x00 || "AZKPAX1" LE64
    const uint64_t w1 = static_cast<uint64_t>(tree_tag) | (static_cast<uint64_t>(num_rows) << 32);
    const uint64_t w2 = full_n_code;
    const uint64_t w3 = global_col;

    const uint64_t row_stride = static_cast<uint64_t>(coset_count) << log_k_msg;
    const uint64_t cw_col_off = (static_cast<uint64_t>(gc) << log_k_msg) + local_k;
    const uint64_t total_words = 6ULL + 3ULL * static_cast<uint64_t>(num_rows);
    uint64_t t0 = 0ULL;
    uint64_t t1 = 0ULL;

    if (num_rows <= 3U) {
        uint64_t m[16] = {w0, w1, w2, w3, salt_lo, salt_hi, 0ULL, 0ULL,
                          0ULL, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL};
        const ExtField e0 = d_coset_cw[cw_col_off];
        m[6] = e0.c0.v;
        m[7] = e0.c1.v;
        m[8] = e0.c2.v;
        if (num_rows >= 2U) {
            const ExtField e1 = d_coset_cw[row_stride + cw_col_off];
            m[9] = e1.c0.v;
            m[10] = e1.c1.v;
            m[11] = e1.c2.v;
        }
        if (num_rows >= 3U) {
            const ExtField e2 = d_coset_cw[2ULL * row_stride + cw_col_off];
            m[12] = e2.c0.v;
            m[13] = e2.c1.v;
            m[14] = e2.c2.v;
        }
        dev_blake2b_compress_words(h, m, total_words * 8ULL, 0ULL, true);
    } else {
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
        for (uint64_t base = 0ULL; base < total_words; base += 16ULL) {
            uint64_t m[16];
            #pragma unroll
            for (int k = 0; k < 16; ++k) {
                m[k] = load_aux_word(base + static_cast<uint64_t>(k));
            }
            const bool is_final = (base + 16ULL >= total_words);
            const uint64_t blk_words = is_final ? (total_words - base) : 16ULL;
            const uint64_t inc = blk_words * 8ULL;
            t0 += inc;
            if (t0 < inc) t1 += 1ULL;
            dev_blake2b_compress_words(h, m, t0, t1, is_final);
        }
    }

    ulonglong4* dst = reinterpret_cast<ulonglong4*>(d_leaves_out + global_col * 32ULL);
    *dst = make_ulonglong4(h[0], h[1], h[2], h[3]);
}

// Specialized 1-block coset-major leaf hasher for B_0 (+ optional periodic B_1 without 12 GiB replication!).
__global__ void hash_aux_b0_b1_cosets_ext_kernel(uint32_t tree_tag,
                                                 bool has_b1,
                                                 uint64_t zk_mask,
                                                 uint64_t k_msg,
                                                 uint32_t log_k_msg,
                                                 uint32_t log_rate_inv,
                                                 uint32_t t3_log_n1,
                                                 uint32_t t3_log_n2,
                                                 uint64_t full_n_code,
                                                 uint32_t coset_start,
                                                 uint32_t coset_count,
                                                 KeyedBlake2bInit ks256,
                                                 const ExtField* __restrict__ d_b0_coset_cw,
                                                 const ExtField* __restrict__ d_b1_cw,
                                                 uint8_t* __restrict__ d_leaves_out) {
    const uint64_t total_cols = static_cast<uint64_t>(coset_count) << log_k_msg;
    const uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid >= total_cols) return;

    const uint64_t local_k = tid & (k_msg - 1ULL);
    const uint64_t q = (t3_log_n1 > 0U)
                           ? (((local_k & ((1ULL << t3_log_n2) - 1ULL)) << t3_log_n1) | (local_k >> t3_log_n2))
                           : local_k;
    const uint32_t gc = static_cast<uint32_t>(tid >> log_k_msg);
    const uint32_t c = coset_start + gc;
    const uint64_t global_col = (q << log_rate_inv) + static_cast<uint64_t>(c);

    uint64_t salt_lo = 0ULL, salt_hi = 0ULL;
    dev_derive_column_salt_words(ks256, tree_tag, global_col, salt_lo, salt_hi);

    uint64_t h[8];
    dev_init_b2b256(h);

    const uint32_t num_rows = has_b1 ? 2U : 1U;
    const ExtField e0 = d_b0_coset_cw[(static_cast<uint64_t>(gc) << log_k_msg) + local_k];
    uint64_t m[16] = {
        0x315841504B5A4100ULL,
        static_cast<uint64_t>(tree_tag) | (static_cast<uint64_t>(num_rows) << 32),
        full_n_code,
        global_col,
        salt_lo,
        salt_hi,
        e0.c0.v,
        e0.c1.v,
        e0.c2.v,
        0ULL, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL
    };
    if (has_b1) {
        const ExtField e1 = d_b1_cw[global_col & zk_mask];
        m[9] = e1.c0.v;
        m[10] = e1.c1.v;
        m[11] = e1.c2.v;
    }
    const uint64_t msg_bytes = (6ULL + 3ULL * static_cast<uint64_t>(num_rows)) * 8ULL;
    dev_blake2b_compress_words(h, m, msg_bytes, 0ULL, true);

    ulonglong4* dst = reinterpret_cast<ulonglong4*>(d_leaves_out + global_col * 32ULL);
    *dst = make_ulonglong4(h[0], h[1], h[2], h[3]);
}

__device__ __forceinline__ ulonglong4 dev_merkle_hash_pair(ulonglong4 lv, ulonglong4 rv) {
    uint64_t m[16];
    m[0] = 0x01ULL | (lv.x << 8);
    m[1] = (lv.x >> 56) | (lv.y << 8);
    m[2] = (lv.y >> 56) | (lv.z << 8);
    m[3] = (lv.z >> 56) | (lv.w << 8);
    m[4] = (lv.w >> 56) | (rv.x << 8);
    m[5] = (rv.x >> 56) | (rv.y << 8);
    m[6] = (rv.y >> 56) | (rv.z << 8);
    m[7] = (rv.z >> 56) | (rv.w << 8);
    m[8] = (rv.w >> 56);
    m[9] = 0ULL;
    m[10] = 0ULL;
    m[11] = 0ULL;
    m[12] = 0ULL;
    m[13] = 0ULL;
    m[14] = 0ULL;
    m[15] = 0ULL;

    uint64_t h[8];
    dev_init_b2b256(h);
    dev_blake2b_compress_words(h, m, 65ULL, 0ULL, true);
    return make_ulonglong4(h[0], h[1], h[2], h[3]);
}

// Coalesced in-VRAM binary Merkle tree internal node kernel (0x01 || L || R, bit-exact with crypto.cu).
__global__ void merkle_level_pcs_kernel(uint8_t* __restrict__ tree_bytes, uint64_t level_start) {
    const uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= level_start) return;

    const uint64_t idx = level_start + i;
    const ulonglong4 lv = *reinterpret_cast<const ulonglong4*>(tree_bytes + (2ULL * idx) * 32ULL);
    const ulonglong4 rv = *reinterpret_cast<const ulonglong4*>(tree_bytes + (2ULL * idx + 1ULL) * 32ULL);
    *reinterpret_cast<ulonglong4*>(tree_bytes + idx * 32ULL) = dev_merkle_hash_pair(lv, rv);
}

// Fused 4-level SMEM Merkle builder: processes 512 children -> 256 + 128 + 64 + 32 internal nodes in ONE launch,
// cutting HBM3 Merkle reads nearly in half and kernel launches by 4x (0 B spills!).
__global__ void merkle_fused4_pcs_kernel(uint8_t* __restrict__ tree_bytes, uint64_t cur_n) {
    __shared__ ulonglong4 s_a[256];
    __shared__ ulonglong4 s_b[128];
    const uint64_t b = static_cast<uint64_t>(blockIdx.x);
    const uint32_t t = threadIdx.x;

    #pragma unroll 1
    for (uint32_t step = 0U; step < 4U; ++step) {
        const uint32_t active = 256U >> step;
        if (t < active) {
            const uint64_t level_start = cur_n >> (step + 1U);
            const uint64_t idx = level_start + b * static_cast<uint64_t>(active) + static_cast<uint64_t>(t);
            ulonglong4 lv, rv;
            if (step == 0U) {
                lv = *reinterpret_cast<const ulonglong4*>(tree_bytes + (2ULL * idx) * 32ULL);
                rv = *reinterpret_cast<const ulonglong4*>(tree_bytes + (2ULL * idx + 1ULL) * 32ULL);
            } else if ((step & 1U) == 1U) {
                lv = s_a[2U * t];
                rv = s_a[2U * t + 1U];
            } else {
                lv = s_b[2U * t];
                rv = s_b[2U * t + 1U];
            }
            const ulonglong4 h = dev_merkle_hash_pair(lv, rv);
            *reinterpret_cast<ulonglong4*>(tree_bytes + idx * 32ULL) = h;
            if (step < 3U) {
                if ((step & 1U) == 0U) {
                    s_a[t] = h;
                } else {
                    s_b[t] = h;
                }
            }
        }
        if (step < 3U) {
            __syncthreads();
        }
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

__device__ __forceinline__ void dev_block_reduce_write_ext(ExtField local,
                                                           uint64_t* s_warp,
                                                           ExtField* out_ptr,
                                                           bool sync_after) {
    local = dev_warp_reduce_ext(local);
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
            *out_ptr = v;
        }
    }
    if (sync_after) {
        __syncthreads();
    }
}

template <int K>
struct TensorBatchArgs {
    const ExtField* eq_lo[K];
    const ExtField* eq_hi[K];
    ExtField* out[K];
};

// Multi-query batched Kronecker RowDots (Fp): reads data ONCE from HBM3 across K queries sharing (col_offset, active_bits)!
template <int K>
__global__ void tensor_row_dots_batch_fp_kernel(const Fp* __restrict__ data,
                                                size_t row_stride,
                                                size_t col_offset,
                                                uint32_t log_lo,
                                                size_t n_hi,
                                                TensorBatchArgs<K> args,
                                                uint32_t tiles_per_row) {
    const uint32_t tile = blockIdx.x;
    const uint32_t r = blockIdx.y;
    const uint32_t n_lo = 1U << log_lo;
    const Fp* row_ptr = data + static_cast<size_t>(r) * row_stride + col_offset;

    detail::WideAcc a0[K];
    detail::WideAcc a1[K];
    detail::WideAcc a2[K];
    #pragma unroll
    for (int q = 0; q < K; ++q) {
        a0[q] = detail::WideAcc{};
        a1[q] = detail::WideAcc{};
        a2[q] = detail::WideAcc{};
    }

    if (threadIdx.x < n_lo) {
        for (size_t hi = tile; hi < n_hi; hi += tiles_per_row) {
            const uint64_t v = row_ptr[(hi << log_lo) + threadIdx.x].v;
            #pragma unroll
            for (int q = 0; q < K; ++q) {
                const ExtField eh = args.eq_hi[q][hi];
                a0[q].add_mul(eh.c0.v, v);
                a1[q].add_mul(eh.c1.v, v);
                a2[q].add_mul(eh.c2.v, v);
            }
        }
    }

    __shared__ uint64_t s_warp[8 * 3];
    const size_t out_off = static_cast<size_t>(r) * tiles_per_row + tile;
    #pragma unroll
    for (int q = 0; q < K; ++q) {
        ExtField local = ExtField::zero();
        if (threadIdx.x < n_lo) {
            local = ExtField(Fp::from_raw_unchecked(a0[q].reduce_raw()),
                             Fp::from_raw_unchecked(a1[q].reduce_raw()),
                             Fp::from_raw_unchecked(a2[q].reduce_raw())) * args.eq_lo[q][threadIdx.x];
        }
        dev_block_reduce_write_ext(local, s_warp, args.out[q] + out_off, (q + 1 < K));
    }
}

template <int K>
__global__ void tensor_row_dots_batch_ext_kernel(const ExtField* __restrict__ data,
                                                 size_t row_stride,
                                                 size_t col_offset,
                                                 uint32_t log_lo,
                                                 size_t n_hi,
                                                 TensorBatchArgs<K> args,
                                                 uint32_t tiles_per_row) {
    const uint32_t tile = blockIdx.x;
    const uint32_t r = blockIdx.y;
    const uint32_t n_lo = 1U << log_lo;
    const ExtField* row_ptr = data + static_cast<size_t>(r) * row_stride + col_offset;

    ExtField acc[K];
    #pragma unroll
    for (int q = 0; q < K; ++q) {
        acc[q] = ExtField::zero();
    }

    if (threadIdx.x < n_lo) {
        for (size_t hi = tile; hi < n_hi; hi += tiles_per_row) {
            const ExtField v = row_ptr[(hi << log_lo) + threadIdx.x];
            #pragma unroll
            for (int q = 0; q < K; ++q) {
                acc[q] += args.eq_hi[q][hi] * v;
            }
        }
        #pragma unroll
        for (int q = 0; q < K; ++q) {
            acc[q] *= args.eq_lo[q][threadIdx.x];
        }
    }

    __shared__ uint64_t s_warp[8 * 3];
    const size_t out_off = static_cast<size_t>(r) * tiles_per_row + tile;
    #pragma unroll
    for (int q = 0; q < K; ++q) {
        dev_block_reduce_write_ext(acc[q], s_warp, args.out[q] + out_off, (q + 1 < K));
    }
}

// Evaluates sum_{hi < n_hi} eq_hi[hi] * (sum_{lo < n_lo} A[r, off + (hi<<log_lo) + lo] * eq_lo[lo])
// using inverted (lo-outer, hi-inner) accumulation: ZERO eq_vals HBM traffic & 1 ExtField*ExtField per thread!
// Requires n_lo = 1 << log_lo <= 256 (blockDim.x == 256).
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

    __shared__ uint64_t s_warp[8 * 3];
    dev_block_reduce_write_ext(local, s_warp, out_buf + static_cast<size_t>(r) * tiles_per_row + tile, false);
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

    __shared__ uint64_t s_warp[8 * 3];
    dev_block_reduce_write_ext(local, s_warp, out_buf + static_cast<size_t>(r) * tiles_per_row + tile, false);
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
// GPU Code-Switch SumCheck, Dot Product, AXPY & 16x Fold Kernels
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

// Single-pass Code-Switch SumCheck round evaluation: computes (h0, h1, h2) over cur_rows rows of length k_next.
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

// Helper: compute exact dot product <d_a, d_b> of two device ExtField arrays of length `len`.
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

// Helper: launch fused 4-level SMEM Merkle + remaining top levels on `d_tree` of size 2 * cur_n * 32 bytes.
void launch_merkle_levels_device(uint8_t* d_tree, uint64_t n_leaves) {
    constexpr uint64_t kBlock = 256ULL;
    uint64_t cur = n_leaves;
    while (cur >= 512ULL) {
        const unsigned grid = static_cast<unsigned>(cur >> 9U);
        merkle_fused4_pcs_kernel<<<grid, static_cast<unsigned>(kBlock)>>>(d_tree, cur);
        check_cuda(cudaGetLastError(), "merkle_fused4_pcs_kernel");
        cur >>= 4U;
    }
    for (uint64_t level = cur >> 1U; level >= 1ULL; level >>= 1U) {
        const unsigned grid = static_cast<unsigned>((level + kBlock - 1ULL) / kBlock);
        merkle_level_pcs_kernel<<<grid, static_cast<unsigned>(kBlock)>>>(d_tree, level);
        check_cuda(cudaGetLastError(), "merkle_level_pcs_kernel");
        if (level == 1ULL) break;
    }
}

// Helper: build binary Merkle tree in-place on device `d_tree` of size 2 * n_code * 32 bytes
// where leaves [0..n_code-1] are already written at `d_tree + n_code * 32`.
Digest256 build_merkle_inplace_device(uint8_t* d_tree, uint64_t n_code) {
    ARCHZKP_CHECK(n_code >= 1ULL && is_pow2_u64(n_code));
    check_cuda(cudaMemset(d_tree, 0, 32ULL), "memset merkle node 0");
    if (n_code > 1ULL) {
        launch_merkle_levels_device(d_tree, n_code);
        check_cuda(cudaDeviceSynchronize(), "sync build_merkle_inplace_device");
    }
    Digest256 root{};
    check_cuda(cudaMemcpy(root.data(), d_tree + 32ULL, 32ULL, cudaMemcpyDeviceToHost), "D2H merkle root");
    return root;
}

// Helper: tiled GPU Merkle builder when leaves are already stored in `tree_nodes_out[n_code .. 2*n_code)`
// (eliminates duplicate `std::vector<Digest256> leaves` allocation on host!).
Digest256 build_merkle_tiled_in_host_heap(std::vector<Digest256>& tree_nodes_out, uint64_t n_code) {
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
            launch_merkle_levels_device(d_sub.get(), cur_n);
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
            launch_merkle_levels_device(d_sub.get(), static_cast<uint64_t>(eff_max_sub));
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
    ARCHZKP_CHECK(m_rows >= 1ULL && max_rows >= 16ULL && (max_rows % 16ULL) == 0ULL);
    const uint64_t first_align =
        !is_ext ? (has_periodic_mask ? 5ULL : 8ULL) : (has_periodic_mask ? 7ULL : 8ULL);
    std::vector<CommitChunkPlan> chunks;
    if (m_rows <= max_rows) {
        chunks.push_back(CommitChunkPlan{0ULL, m_rows, true, true});
        return chunks;
    }
    uint64_t c0 = first_align;
    while (c0 + 16ULL <= max_rows && c0 + 16ULL < m_rows) {
        c0 += 16ULL;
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

}  // namespace

size_t cuda_query_free_vram_bytes() noexcept {
    size_t free_bytes = 0;
    size_t total_bytes = 0;
    if (cudaMemGetInfo(&free_bytes, &total_bytes) != cudaSuccess) {
        return 0;
    }
    return free_bytes;
}

CudaMasterLeafHasher::CudaMasterLeafHasher(uint64_t max_col_stripe)
    : max_col_stripe_(max_col_stripe > 0ULL ? max_col_stripe : kMaxColStripe) {}

CudaMasterLeafHasher::~CudaMasterLeafHasher() {
    if (d_state_h_ != nullptr) {
        (void)cudaFree(d_state_h_);
        d_state_h_ = nullptr;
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

    constexpr uint64_t kMaxCwStripeBytes = 1024ULL * 1024ULL * 1024ULL;  // <= 1 GiB d_cw stripe
    const uint64_t max_cw_cols = std::max<uint64_t>(1ULL, kMaxCwStripeBytes / (chunk_rows * sizeof(Fp)));
    const uint64_t eff_stripe = std::min<uint64_t>({n_code, max_col_stripe_, max_cw_cols});

    if (is_first) {
        ARCHZKP_CHECK(salts.size() == n_code);
        if (layout.has_periodic_mask) {
            ARCHZKP_CHECK(periodic_mask_cw.size() == layout.n_zk_code);
        }
        bytes_hashed_ = 0ULL;
        n_code_ = n_code;
        const bool caller_capped_stripe = (max_col_stripe_ < kMaxColStripe);
        const size_t free_vram = cuda_query_free_vram_bytes();
        const uint64_t full_state_bytes = n_code * 64ULL;
        const bool fit_state_on_gpu =
            !caller_capped_stripe &&
            (free_vram > (4ULL << 30)) &&
            (full_state_bytes <= static_cast<uint64_t>(free_vram) - (4ULL << 30));
        use_host_state_ = (!is_last) && (n_code > max_col_stripe_) && !fit_state_on_gpu;
        if (d_state_h_ != nullptr) {
            (void)cudaFree(d_state_h_);
            d_state_h_ = nullptr;
            d_state_cols_ = 0;
        }
        host_state_h_.clear();
        if (!is_last) {
            if (use_host_state_) {
                host_state_h_.resize(static_cast<size_t>(n_code) * 8ULL);
                d_state_cols_ = eff_stripe;
            } else {
                d_state_cols_ = n_code;
            }
            check_cuda(cudaMalloc(&d_state_h_, static_cast<size_t>(d_state_cols_) * 8ULL * sizeof(uint64_t)),
                       "malloc d_state_h_fp");
        }
    } else {
        ARCHZKP_CHECK(n_code_ == n_code);
        if (use_host_state_) {
            ARCHZKP_CHECK(host_state_h_.size() == static_cast<size_t>(n_code) * 8ULL);
            if (d_state_cols_ < eff_stripe) {
                if (d_state_h_ != nullptr) {
                    (void)cudaFree(d_state_h_);
                    d_state_h_ = nullptr;
                }
                d_state_cols_ = eff_stripe;
                check_cuda(cudaMalloc(&d_state_h_, static_cast<size_t>(d_state_cols_) * 8ULL * sizeof(uint64_t)),
                           "realloc d_state_h_fp");
            }
        } else {
            ARCHZKP_CHECK(d_state_h_ != nullptr && d_state_cols_ == n_code);
        }
    }
    if (is_last) {
        ARCHZKP_CHECK(leaves_out.size() == n_code);
    }
    const uint64_t chunk_bytes =
        (is_first ? (layout.has_periodic_mask ? 88ULL : 64ULL) : 0ULL) + chunk_rows * 8ULL;
    if (!is_last) {
        ARCHZKP_CHECK(((bytes_hashed_ + chunk_bytes) % 128ULL) == 0ULL);
    }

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
    const dim3 block(256);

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
            check_cuda(cudaMemcpy(d_state_h_, host_state_h_.data() + static_cast<size_t>(col_off) * 8ULL,
                                  static_cast<size_t>(col_cnt) * 8ULL * sizeof(uint64_t), cudaMemcpyHostToDevice),
                       "memcpy stripe state_h H2D fp");
        }

        const dim3 grid(static_cast<unsigned>((col_cnt + 255ULL) / 256ULL));
        hash_master_leaves_chunk_fp_kernel<<<grid, block>>>(
            layout.tree_id, flags, layout.m_rows, layout.k_msg, n_code,
            col_off, col_cnt, col_cnt, use_host_state_, pmask_is_striped,
            zk_mask, layout.has_periodic_mask, chunk_rows, is_first, is_last, bytes_hashed_,
            d_cw.get(), d_pm.get(), d_salts.get(), d_state_h_, d_leaves.get());
        check_cuda(cudaGetLastError(), "hash_master_leaves_chunk_fp_kernel");
        check_cuda(cudaDeviceSynchronize(), "sync hash_master_leaves_chunk_fp");

        if (is_last) {
            check_cuda(cudaMemcpy(leaves_out.data() + static_cast<size_t>(col_off), d_leaves.get(),
                                  static_cast<size_t>(col_cnt) * 32ULL, cudaMemcpyDeviceToHost),
                       "memcpy stripe leaves_out fp");
        } else if (use_host_state_) {
            check_cuda(cudaMemcpy(host_state_h_.data() + static_cast<size_t>(col_off) * 8ULL, d_state_h_,
                                  static_cast<size_t>(col_cnt) * 8ULL * sizeof(uint64_t), cudaMemcpyDeviceToHost),
                       "memcpy stripe state_h D2H fp");
        }
    }

    bytes_hashed_ += chunk_bytes;
    if (is_last) {
        if (d_state_h_ != nullptr) {
            (void)cudaFree(d_state_h_);
            d_state_h_ = nullptr;
            d_state_cols_ = 0;
        }
        host_state_h_.clear();
        host_state_h_.shrink_to_fit();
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

    constexpr uint64_t kMaxCwStripeBytes = 1024ULL * 1024ULL * 1024ULL;  // <= 1 GiB d_cw stripe
    const uint64_t max_cw_cols = std::max<uint64_t>(1ULL, kMaxCwStripeBytes / (chunk_rows * sizeof(ExtField)));
    const uint64_t eff_stripe = std::min<uint64_t>({n_code, max_col_stripe_, max_cw_cols});

    if (is_first) {
        ARCHZKP_CHECK(salts.size() == n_code);
        if (layout.has_periodic_mask) {
            ARCHZKP_CHECK(periodic_mask_cw.size() == layout.n_zk_code);
        }
        bytes_hashed_ = 0ULL;
        n_code_ = n_code;
        const bool caller_capped_stripe = (max_col_stripe_ < kMaxColStripe);
        const size_t free_vram = cuda_query_free_vram_bytes();
        const uint64_t full_state_bytes = n_code * 64ULL;
        const bool fit_state_on_gpu =
            !caller_capped_stripe &&
            (free_vram > (4ULL << 30)) &&
            (full_state_bytes <= static_cast<uint64_t>(free_vram) - (4ULL << 30));
        use_host_state_ = (!is_last) && (n_code > max_col_stripe_) && !fit_state_on_gpu;
        if (d_state_h_ != nullptr) {
            (void)cudaFree(d_state_h_);
            d_state_h_ = nullptr;
            d_state_cols_ = 0;
        }
        host_state_h_.clear();
        if (!is_last) {
            if (use_host_state_) {
                host_state_h_.resize(static_cast<size_t>(n_code) * 8ULL);
                d_state_cols_ = eff_stripe;
            } else {
                d_state_cols_ = n_code;
            }
            check_cuda(cudaMalloc(&d_state_h_, static_cast<size_t>(d_state_cols_) * 8ULL * sizeof(uint64_t)),
                       "malloc d_state_h_ext");
        }
    } else {
        ARCHZKP_CHECK(n_code_ == n_code);
        if (use_host_state_) {
            ARCHZKP_CHECK(host_state_h_.size() == static_cast<size_t>(n_code) * 8ULL);
            if (d_state_cols_ < eff_stripe) {
                if (d_state_h_ != nullptr) {
                    (void)cudaFree(d_state_h_);
                    d_state_h_ = nullptr;
                }
                d_state_cols_ = eff_stripe;
                check_cuda(cudaMalloc(&d_state_h_, static_cast<size_t>(d_state_cols_) * 8ULL * sizeof(uint64_t)),
                           "realloc d_state_h_ext");
            }
        } else {
            ARCHZKP_CHECK(d_state_h_ != nullptr && d_state_cols_ == n_code);
        }
    }
    if (is_last) {
        ARCHZKP_CHECK(leaves_out.size() == n_code);
    }
    const uint64_t chunk_bytes =
        (is_first ? (layout.has_periodic_mask ? 88ULL : 64ULL) : 0ULL) + chunk_rows * 24ULL;
    if (!is_last) {
        ARCHZKP_CHECK(((bytes_hashed_ + chunk_bytes) % 128ULL) == 0ULL);
    }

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
    const dim3 block(256);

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
            check_cuda(cudaMemcpy(d_state_h_, host_state_h_.data() + static_cast<size_t>(col_off) * 8ULL,
                                  static_cast<size_t>(col_cnt) * 8ULL * sizeof(uint64_t), cudaMemcpyHostToDevice),
                       "memcpy stripe state_h H2D ext");
        }

        const dim3 grid(static_cast<unsigned>((col_cnt + 255ULL) / 256ULL));
        hash_master_leaves_chunk_ext_kernel<<<grid, block>>>(
            layout.tree_id, flags, layout.m_rows, layout.k_msg, n_code,
            col_off, col_cnt, col_cnt, use_host_state_, pmask_is_striped,
            zk_mask, layout.has_periodic_mask, chunk_rows, is_first, is_last, bytes_hashed_,
            d_cw.get(), d_pm.get(), d_salts.get(), d_state_h_, d_leaves.get());
        check_cuda(cudaGetLastError(), "hash_master_leaves_chunk_ext_kernel");
        check_cuda(cudaDeviceSynchronize(), "sync hash_master_leaves_chunk_ext");

        if (is_last) {
            check_cuda(cudaMemcpy(leaves_out.data() + static_cast<size_t>(col_off), d_leaves.get(),
                                  static_cast<size_t>(col_cnt) * 32ULL, cudaMemcpyDeviceToHost),
                       "memcpy stripe leaves_out ext");
        } else if (use_host_state_) {
            check_cuda(cudaMemcpy(host_state_h_.data() + static_cast<size_t>(col_off) * 8ULL, d_state_h_,
                                  static_cast<size_t>(col_cnt) * 8ULL * sizeof(uint64_t), cudaMemcpyDeviceToHost),
                       "memcpy stripe state_h D2H ext");
        }
    }

    bytes_hashed_ += chunk_bytes;
    if (is_last) {
        if (d_state_h_ != nullptr) {
            (void)cudaFree(d_state_h_);
            d_state_h_ = nullptr;
            d_state_cols_ = 0;
        }
        host_state_h_.clear();
        host_state_h_.shrink_to_fit();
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

    constexpr uint64_t kMaxCwStripeBytes = 1024ULL * 1024ULL * 1024ULL;  // <= 1 GiB d_cw stripe
    const uint64_t max_cw_cols =
        std::max<uint64_t>(1ULL, kMaxCwStripeBytes / (static_cast<uint64_t>(num_rows) * sizeof(ExtField)));
    const uint64_t eff_stripe = std::min<uint64_t>({n_code, CudaMasterLeafHasher::kMaxColStripe, max_cw_cols});

    DeviceBuf<ExtField> d_cw(static_cast<size_t>(num_rows) * static_cast<size_t>(eff_stripe), "malloc aux d_cw");
    DeviceBuf<uint8_t> d_salts(static_cast<size_t>(eff_stripe) * 16ULL, "malloc aux d_salts");
    DeviceBuf<uint8_t> d_leaves(static_cast<size_t>(eff_stripe) * 32ULL, "malloc aux d_leaves");

    const dim3 block(256);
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

        const dim3 grid(static_cast<unsigned>((col_cnt + 255ULL) / 256ULL));
        hash_aux_tree_leaves_ext_kernel<<<grid, block>>>(
            tree_tag, num_rows, n_code, col_off, col_cnt, col_cnt, d_cw.get(), d_salts.get(), d_leaves.get());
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
    constexpr size_t kMaxChunkBytes = 512ULL * 1024ULL * 1024ULL;
    const size_t row_bytes = k_msg * sizeof(Fp);
    const size_t chunk_rows = std::max<size_t>(1, kMaxChunkBytes / std::max<size_t>(row_bytes, 1));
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
    constexpr size_t kMaxChunkBytes = 512ULL * 1024ULL * 1024ULL;
    const size_t row_bytes = k_msg * sizeof(ExtField);
    const size_t chunk_rows = std::max<size_t>(1, kMaxChunkBytes / std::max<size_t>(row_bytes, 1));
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
    const KeyedBlake2bInit ks256 = precompute_keyed_blake2b_state(prf_seed, 32U);
    constexpr uint64_t kMaxChunk = 1ULL << 24;  // 16M salts = 256 MiB VRAM
    const uint64_t cap = std::min<uint64_t>(n, kMaxChunk);
    DeviceBuf<uint8_t> d_out(static_cast<size_t>(cap) * 16ULL, "malloc d_salts_prf");
    for (uint64_t off = 0ULL; off < n; off += cap) {
        const uint64_t cnt = std::min<uint64_t>(cap, n - off);
        const unsigned blocks = static_cast<unsigned>(std::min<uint64_t>((cnt + 255ULL) / 256ULL, 65535ULL));
        fill_column_salts_kernel<<<blocks, 256>>>(ks256, tree_id, col_start + off, cnt, d_out.get());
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

    const KeyedBlake2bInit ks512 = precompute_keyed_blake2b_state(prf_seed, 64U);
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
        fill_fp_blinders_kernel<<<blocks, 256>>>(ks512, tree_id, row_start + r0, cnt, b_tail, d_out.get());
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

    const KeyedBlake2bInit ks512 = precompute_keyed_blake2b_state(prf_seed, 64U);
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
        fill_ext_blinders_kernel<<<blocks, 256>>>(ks512, tree_id, row_start + r0, cnt, b_tail, d_out.get());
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
    const KeyedBlake2bInit ks512 = precompute_keyed_blake2b_state(prf_seed, 64U);
    constexpr uint64_t kMaxChunk = 10ULL * 1024ULL * 1024ULL;
    const uint64_t cap = std::min<uint64_t>(n, kMaxChunk);
    DeviceBuf<ExtField> d_out(static_cast<size_t>(cap), "malloc d_ext_stream_blinders");
    for (uint64_t off = 0ULL; off < n; off += cap) {
        const uint64_t cnt = std::min<uint64_t>(cap, n - off);
        const unsigned blocks = static_cast<unsigned>(std::min<uint64_t>((cnt + 255ULL) / 256ULL, 65535ULL));
        fill_ext_stream_blinders_kernel<<<blocks, 256>>>(ks512, stream_id, idx_start + off, cnt, d_out.get());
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
    ARCHZKP_CHECK(d_data_opt != nullptr || data_fp_row_major.size() == static_cast<size_t>(m_rows * k_data));
    ARCHZKP_CHECK(fp_cols_out.size() == static_cast<size_t>(q) * static_cast<size_t>(m_rows));

    const KeyedBlake2bInit ks512 = precompute_keyed_blake2b_state(prf_seed, 64U);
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

    const size_t free_vram = cuda_query_free_vram_bytes();
    const uint64_t max_chunk_bytes =
        std::min<uint64_t>(std::max<uint64_t>(256ULL << 20, free_vram / 6ULL), 2ULL << 30);
    const uint64_t alloc_k_data = (d_data_opt != nullptr) ? 0ULL : k_data;
    const uint64_t per_row_bytes =
        std::max<uint64_t>(1ULL, (alloc_k_data + b_tail + static_cast<uint64_t>(max_tiles) * q) * sizeof(Fp));
    uint64_t chunk_cap = std::min<uint64_t>(
        {m_rows, 65535ULL, std::max<uint64_t>(1ULL, max_chunk_bytes / per_row_bytes)});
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

    DeviceBuf<Fp> d_data;
    if (d_data_opt == nullptr && k_data > 0ULL) {
        d_data = DeviceBuf<Fp>(static_cast<size_t>(chunk_cap * k_data), "malloc open_fp d_data");
    }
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
            const Fp* d_data_chunk = nullptr;
            if (d_data_opt != nullptr) {
                d_data_chunk = d_data_opt + static_cast<size_t>(r0 * k_data);
            } else {
                h2d_fast(d_data.get(), data_fp_row_major.data() + static_cast<size_t>(r0 * k_data),
                         static_cast<size_t>(cnt * k_data) * sizeof(Fp), "H2D open_fp data");
                d_data_chunk = d_data.get();
            }
            if (use_imma_data) {
                const dim3 grid(num_tiles_data, (cnt + 15U) / 16U, imma_grid_z);
                imma_vandermonde_tiles_fp_kernel<<<grid, 128>>>(
                    d_data_chunk, cnt, k_data, 0ULL, d_xs.get(), d_V_planes.get(),
                    q, n_blks, num_tiles_data, d_partials.get());
                check_cuda(cudaGetLastError(), "imma_vandermonde_tiles_fp_kernel data");
            } else {
                const dim3 grid(num_tiles_data, cnt, grid_z);
                horner_tiles_fp_kernel<<<grid, block_x>>>(
                    d_data_chunk, k_data, 0ULL, d_xs.get(), q, num_tiles_data, d_partials.get());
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
            fill_fp_blinders_kernel<<<fblocks, 256>>>(ks512, tree_id, r0, cnt, b_tail, d_tail.get());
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
        {num_rows, 65535ULL, std::max<uint64_t>(1ULL, partials_budget / per_row_part)});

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
    ARCHZKP_CHECK(d_data_opt != nullptr || data_ext_row_major.size() == static_cast<size_t>(m_rows * k_data));
    ARCHZKP_CHECK(ext_cols_out.size() == static_cast<size_t>(q) * static_cast<size_t>(m_rows));

    const KeyedBlake2bInit ks512 = precompute_keyed_blake2b_state(prf_seed, 64U);
    const uint32_t num_tiles_data =
        (k_data > 0ULL) ? static_cast<uint32_t>((k_data + kHornerTileElemsExt - 1ULL) / kHornerTileElemsExt) : 0U;
    const uint32_t num_tiles_tail =
        (b_tail > 0ULL) ? static_cast<uint32_t>((b_tail + kHornerTileElemsExt - 1ULL) / kHornerTileElemsExt) : 0U;
    const uint32_t max_tiles = std::max(num_tiles_data, num_tiles_tail);

    const size_t free_vram = cuda_query_free_vram_bytes();
    const uint64_t max_chunk_bytes =
        std::min<uint64_t>(std::max<uint64_t>(256ULL << 20, free_vram / 6ULL), 2ULL << 30);
    const uint64_t alloc_k_data = (d_data_opt != nullptr) ? 0ULL : k_data;
    const uint64_t row_bytes =
        std::max<uint64_t>(1ULL, (alloc_k_data + b_tail + static_cast<uint64_t>(max_tiles) * q) * sizeof(ExtField));
    const uint64_t chunk_cap = std::min<uint64_t>(
        {m_rows, 65535ULL, std::max<uint64_t>(1ULL, max_chunk_bytes / row_bytes)});

    DeviceBuf<Fp> d_xs(q, "malloc open_ext d_xs");
    check_cuda(cudaMemcpy(d_xs.get(), eval_xs.data(), q * sizeof(Fp), cudaMemcpyHostToDevice), "H2D open_ext d_xs");
    DeviceBuf<ExtField> d_data;
    if (d_data_opt == nullptr && k_data > 0ULL) {
        d_data = DeviceBuf<ExtField>(static_cast<size_t>(chunk_cap * k_data), "malloc open_ext d_data");
    }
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
            const ExtField* d_data_chunk = nullptr;
            if (d_data_opt != nullptr) {
                d_data_chunk = d_data_opt + static_cast<size_t>(r0 * k_data);
            } else {
                h2d_fast(d_data.get(), data_ext_row_major.data() + static_cast<size_t>(r0 * k_data),
                         static_cast<size_t>(cnt * k_data) * sizeof(ExtField), "H2D open_ext data");
                d_data_chunk = d_data.get();
            }
            const dim3 grid(num_tiles_data, cnt, grid_z);
            horner_tiles_ext_kernel<<<grid, block_x>>>(
                d_data_chunk, k_data, 0ULL, d_xs.get(), q, num_tiles_data, d_partials.get());
            check_cuda(cudaGetLastError(), "horner_tiles_ext_kernel data");
            sum_horner_partials_ext_kernel<<<cnt * q, 128>>>(
                d_partials.get(), num_tiles_data, q, cnt, false, d_out_chunk.get());
            check_cuda(cudaGetLastError(), "sum_horner_partials_ext_kernel data");
            have_val = true;
        }

        if (b_tail > 0ULL) {
            const uint64_t total_tail = static_cast<uint64_t>(cnt) * b_tail;
            const unsigned fblocks = static_cast<unsigned>(std::min<uint64_t>((total_tail + 255ULL) / 256ULL, 65535ULL));
            fill_ext_blinders_kernel<<<fblocks, 256>>>(ks512, tree_id, r0, cnt, b_tail, d_tail.get());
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
            check_cuda(cudaGetLastError(), "combine_rows_accum_fp_kernel hbm");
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
        const KeyedBlake2bInit ks512 = precompute_keyed_blake2b_state(prf_seed, 64U);
        const unsigned grid = static_cast<unsigned>((b_tail + 255ULL) / 256ULL);
        combine_rows_blinders_fp_kernel<<<grid, 256>>>(
            ks512, tree_id, m_rows, b_tail, d_w.get(), d_out_k_msg + k_data);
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
            check_cuda(cudaGetLastError(), "combine_rows_accum_ext_kernel hbm");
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
        const KeyedBlake2bInit ks512 = precompute_keyed_blake2b_state(prf_seed, 64U);
        const unsigned grid = static_cast<unsigned>((b_tail + 255ULL) / 256ULL);
        combine_rows_blinders_ext_kernel<<<grid, 256>>>(
            ks512, tree_id, m_rows, b_tail, d_w.get(), d_out_k_msg + k_data);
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
    ARCHZKP_CHECK(d_data_opt != nullptr || data_fp_row_major.size() == static_cast<size_t>(m_rows * k_data));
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
    ARCHZKP_CHECK(d_data_opt != nullptr || data_ext_row_major.size() == static_cast<size_t>(m_rows * k_data));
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
    ARCHZKP_CHECK(d_data_opt != nullptr || data_row_major.size() == m_rows * row_stride);

    const size_t free_vram = cuda_query_free_vram_bytes();
    const size_t data_budget = std::min<size_t>(std::max<size_t>(256ULL << 20, free_vram / 4ULL), 2ULL << 30);
    const size_t q_budget = std::min<size_t>(std::max<size_t>(256ULL << 20, free_vram / 4ULL), 2ULL << 30);
    const size_t chunk_rows = (d_data_opt != nullptr)
                                  ? std::min<size_t>(m_rows, size_t(4096))
                                  : std::min<size_t>({m_rows, size_t(65535),
                                                      std::max<size_t>(1, data_budget / std::max<size_t>(row_stride * sizeof(Fp), 1))});
    constexpr uint32_t kMaxTilesPerRow = 128U;

    DeviceBuf<Fp> d_data;
    if (d_data_opt == nullptr) {
        d_data = DeviceBuf<Fp>(chunk_rows * row_stride, "malloc row_dots d_data_fp");
    }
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
            const Fp* d_data_chunk = nullptr;
            if (d_data_opt != nullptr) {
                d_data_chunk = d_data_opt + r0 * row_stride;
            } else {
                h2d_fast(d_data.get(), data_row_major.data() + r0 * row_stride,
                         cnt * row_stride * sizeof(Fp), "H2D row_dots data_fp");
                d_data_chunk = d_data.get();
            }
            for (size_t qi = q_begin; qi < q_end; ++qi) {
                const auto& qr = queries[qi];
                const size_t span_len = qr.q_col.size();
                if (span_len == 0) continue;
                const uint32_t tiles = static_cast<uint32_t>(
                    std::min<size_t>(kMaxTilesPerRow, (span_len + 255ULL) / 256ULL));
                const dim3 grid(tiles, static_cast<unsigned>(cnt));
                matrix_row_dots_fp_kernel<<<grid, 256>>>(
                    d_data_chunk, row_stride, qr.col_offset, span_len,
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
    ARCHZKP_CHECK(d_data_opt != nullptr || data_row_major.size() == m_rows * row_stride);

    const size_t free_vram = cuda_query_free_vram_bytes();
    const size_t data_budget = std::min<size_t>(std::max<size_t>(256ULL << 20, free_vram / 4ULL), 2ULL << 30);
    const size_t q_budget = std::min<size_t>(std::max<size_t>(256ULL << 20, free_vram / 4ULL), 2ULL << 30);
    const size_t chunk_rows = (d_data_opt != nullptr)
                                  ? std::min<size_t>(m_rows, size_t(4096))
                                  : std::min<size_t>({m_rows, size_t(65535),
                                                      std::max<size_t>(1, data_budget / std::max<size_t>(row_stride * sizeof(ExtField), 1))});
    constexpr uint32_t kMaxTilesPerRow = 128U;

    DeviceBuf<ExtField> d_data;
    if (d_data_opt == nullptr) {
        d_data = DeviceBuf<ExtField>(chunk_rows * row_stride, "malloc row_dots d_data_ext");
    }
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
            const ExtField* d_data_chunk = nullptr;
            if (d_data_opt != nullptr) {
                d_data_chunk = d_data_opt + r0 * row_stride;
            } else {
                h2d_fast(d_data.get(), data_row_major.data() + r0 * row_stride,
                         cnt * row_stride * sizeof(ExtField), "H2D row_dots data_ext");
                d_data_chunk = d_data.get();
            }
            for (size_t qi = q_begin; qi < q_end; ++qi) {
                const auto& qr = queries[qi];
                const size_t span_len = qr.q_col.size();
                if (span_len == 0) continue;
                const uint32_t tiles = static_cast<uint32_t>(
                    std::min<size_t>(kMaxTilesPerRow, (span_len + 255ULL) / 256ULL));
                const dim3 grid(tiles, static_cast<unsigned>(cnt));
                matrix_row_dots_ext_kernel<<<grid, 256>>>(
                    d_data_chunk, row_stride, qr.col_offset, span_len,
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
                             std::span<ExtField> out_dots) {
    const RowDotQuery q{col_offset, q_col, out_dots};
    cuda_matrix_row_dots_batch_fp(data_row_major, m_rows, row_stride, std::span<const RowDotQuery>(&q, 1));
}

void cuda_matrix_row_dots_ext(std::span<const ExtField> data_row_major,
                              size_t m_rows,
                              size_t row_stride,
                              size_t col_offset,
                              std::span<const ExtField> q_col,
                              std::span<ExtField> out_dots) {
    const RowDotQuery q{col_offset, q_col, out_dots};
    cuda_matrix_row_dots_batch_ext(data_row_major, m_rows, row_stride, std::span<const RowDotQuery>(&q, 1));
}

// ============================================================================
// Wave-2 GPU Merkle Extractors, Zero-Bounce Commits, Factored Tensor RowDots & GPU CodeSwitch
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

struct ScopedNonBlockingStream {
    cudaStream_t s = nullptr;
    ScopedNonBlockingStream() = default;
    void create(const char* what) {
        check_cuda(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking), what);
    }
    ~ScopedNonBlockingStream() {
        if (s != nullptr) (void)cudaStreamDestroy(s);
    }
    ScopedNonBlockingStream(const ScopedNonBlockingStream&) = delete;
    ScopedNonBlockingStream& operator=(const ScopedNonBlockingStream&) = delete;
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

    const uint64_t free_vram = static_cast<uint64_t>(cuda_query_free_vram_bytes());
    constexpr uint64_t kHeadroom = 2ULL << 30;
    if (free_vram <= kHeadroom + (512ULL << 20)) {
        return false;
    }
    const uint64_t total_usable_vram = free_vram - kHeadroom;
    const uint64_t row_k_bytes = k_msg * sizeof(T);
    const uint64_t pm_bytes = layout.has_periodic_mask ? (layout.n_zk_code * sizeof(ExtField)) : 0ULL;
    const uint64_t full_state_bytes = n_code * 64ULL;
    const uint64_t full_tree_bytes = 2ULL * n_code * 32ULL;
    const uint64_t leaves_only_bytes = n_code * 32ULL;
    const uint64_t data_bytes = m_rows * k_data * sizeof(T);

    // Choose BLAKE2b-aligned max_chunk_rows (multiple of 16): larger when row_k_bytes is modest to cut state_h R/W!
    uint64_t max_rows = 16ULL;
    if (row_k_bytes <= (64ULL << 20)) {
        max_rows = 32ULL;
    }
    if (row_k_bytes <= (16ULL << 20)) {
        max_rows = 64ULL;
    }
    while (max_rows > 16ULL && max_rows * 3ULL * row_k_bytes > (total_usable_vram / 3ULL)) {
        max_rows -= 16ULL;
    }
    const auto chunks = plan_commit_chunks(m_rows, max_rows, kIsExt, layout.has_periodic_mask);
    uint64_t max_cr = 0ULL;
    for (const auto& ch : chunks) {
        if (ch.chunk_rows > max_cr) max_cr = ch.chunk_rows;
    }
    const bool multi_chunk = (chunks.size() > 1);

    // Determine GPU state & HBM3-resident data placement with guaranteed zero-OOM budget.
    const uint64_t min_chunk_ws = max_cr * 3ULL * row_k_bytes + pm_bytes;
    if (min_chunk_ws + leaves_only_bytes > total_usable_vram) {
        return false;
    }

    const bool can_full_state_without_data =
        !multi_chunk || (min_chunk_ws + full_state_bytes + leaves_only_bytes <= total_usable_vram);

    // Keep packed [m_rows * k_data] permanently resident in HBM3 whenever ample VRAM headroom remains
    // and keeping it does NOT force gpu_full_state from true to false!
    const uint64_t min_post_data_headroom = (data_bytes <= (64ULL << 20)) ? (2ULL << 30) : (24ULL << 30);
    bool keep_gpu_data = allow_gpu_resident_data && (data_bytes > 0ULL) &&
                         (free_vram >= data_bytes + min_post_data_headroom);
    if (keep_gpu_data) {
        const uint64_t rem_usable = (total_usable_vram > data_bytes) ? (total_usable_vram - data_bytes) : 0ULL;
        const uint64_t min_state_if_needed =
            multi_chunk ? (can_full_state_without_data ? full_state_bytes : (k_msg * 64ULL)) : 0ULL;
        if (min_chunk_ws + min_state_if_needed + leaves_only_bytes > rem_usable) {
            keep_gpu_data = false;
        }
    }

    const uint64_t usable_vram = keep_gpu_data ? (total_usable_vram - data_bytes) : total_usable_vram;
    const bool gpu_full_state =
        !multi_chunk || (min_chunk_ws + full_state_bytes + leaves_only_bytes <= usable_vram);
    const uint64_t active_state_bytes =
        multi_chunk ? (gpu_full_state ? full_state_bytes : (k_msg * 64ULL)) : 0ULL;

    // Can we hold the full 2*n_code Merkle heap in VRAM during the final chunk (zero extra leaves buffer)?
    bool gpu_full_tree =
        (min_chunk_ws + active_state_bytes + full_tree_bytes <= usable_vram);
    const uint64_t leaves_stage_bytes = gpu_full_tree ? full_tree_bytes : leaves_only_bytes;
    if (min_chunk_ws + active_state_bytes + leaves_stage_bytes > usable_vram) {
        return false;
    }

    // Pick largest power-of-2 coset batch G in [1 .. rate_inv] that fits cleanly in remaining VRAM!
    const uint64_t avail_for_chunk = usable_vram - active_state_bytes - leaves_stage_bytes - pm_bytes;
    const uint64_t chunk_cap_bytes = std::min<uint64_t>(avail_for_chunk, 24ULL << 30);
    uint32_t coset_batch = rate_inv;
    while (coset_batch > 1U) {
        const uint64_t ws = max_cr * (1ULL + 2ULL * static_cast<uint64_t>(coset_batch)) * row_k_bytes;
        const uint64_t st_b = (!gpu_full_state && multi_chunk) ? (static_cast<uint64_t>(coset_batch) * k_msg * 64ULL) : 0ULL;
        if (ws + st_b <= chunk_cap_bytes) {
            break;
        }
        coset_batch >>= 1U;
    }

    const KeyedBlake2bInit ks256 = precompute_keyed_blake2b_state(prf_seed, 32U);
    const KeyedBlake2bInit ks512 = precompute_keyed_blake2b_state(prf_seed, 64U);
    const uint32_t log_k_msg = log2_exact_u64(k_msg);
    const uint32_t log_rate_inv = log2_exact_u64(rate_inv);
    const uint32_t flags = (layout.is_ext ? 1U : 0U) | (layout.has_periodic_mask ? 2U : 0U);
    const uint64_t zk_mask = layout.has_periodic_mask ? (layout.n_zk_code - 1ULL) : 0ULL;
    const size_t active_coeffs_len = static_cast<size_t>(k_data + b_tail);
    const bool allow_skip_t3 = cw_out_optional.empty();

    DeviceBuf<T> d_data_full;
    if (keep_gpu_data) {
        d_data_full = DeviceBuf<T>(static_cast<size_t>(m_rows * k_data), "malloc commit d_data_full");
    }

    DeviceBuf<ExtField> d_pm;
    if (layout.has_periodic_mask) {
        d_pm = DeviceBuf<ExtField>(periodic_mask_cw.size(), "malloc commit d_pm");
        h2d_fast(d_pm.get(), periodic_mask_cw.data(), periodic_mask_cw.size() * sizeof(ExtField), "H2D commit d_pm");
    }

    DeviceBuf<T> d_coeffs(static_cast<size_t>(max_cr * k_msg), "malloc commit d_coeffs");
    DeviceBuf<T> d_coset_cw(static_cast<size_t>(max_cr * coset_batch * k_msg), "malloc commit d_coset_cw");
    DeviceBuf<T> d_rs_scratch(static_cast<size_t>(max_cr * coset_batch * k_msg), "malloc commit d_rs_scratch");

    DeviceBuf<uint64_t> d_state_h;
    std::vector<uint64_t> host_state_h;
    const uint64_t state_stride = gpu_full_state ? n_code : (static_cast<uint64_t>(coset_batch) * k_msg);
    if (multi_chunk) {
        d_state_h = DeviceBuf<uint64_t>(static_cast<size_t>(state_stride) * 8ULL, "malloc commit d_state_h");
        if (!gpu_full_state) {
            host_state_h.resize(static_cast<size_t>(n_code) * 8ULL);
        }
    }

    // Allocate leaves destination upfront so zero mid-loop cudaMalloc stalls async streams!
    DeviceBuf<uint8_t> d_tree_buf;
    DeviceBuf<uint8_t> d_leaves_only;
    uint8_t* d_leaves_dst = nullptr;
    if (gpu_full_tree) {
        d_tree_buf = DeviceBuf<uint8_t>(static_cast<size_t>(full_tree_bytes), "malloc commit d_tree");
        d_leaves_dst = d_tree_buf.get() + static_cast<size_t>(n_code) * 32ULL;
    } else {
        d_leaves_only = DeviceBuf<uint8_t>(static_cast<size_t>(leaves_only_bytes), "malloc commit d_leaves");
        d_leaves_dst = d_leaves_only.get();
    }

    std::vector<T> h_cw_tmp;
    if (!cw_out_optional.empty()) {
        h_cw_tmp.resize(static_cast<size_t>(max_cr * coset_batch * k_msg));
    }

    // Overlap chunk[ci+1] H2D into disjoint d_data_full slice with chunk[ci] GPU NTT+BLAKE2b!
    const bool use_async_overlap = keep_gpu_data && multi_chunk && gpu_full_state &&
                                   coeffs_out_optional.empty() && cw_out_optional.empty();
    ScopedNonBlockingStream compute_stream_guard;
    ScopedNonBlockingStream copy_stream_guard;
    cudaStream_t compute_stream = nullptr;
    if (use_async_overlap) {
        compute_stream_guard.create("create commit compute_stream");
        copy_stream_guard.create("create commit copy_stream");
        compute_stream = compute_stream_guard.s;
        h2d_fast_on_stream(d_data_full.get() + static_cast<size_t>(chunks[0].row_start * k_data),
                           data_row_major.data() + static_cast<size_t>(chunks[0].row_start * k_data),
                           static_cast<size_t>(chunks[0].chunk_rows * k_data) * sizeof(T),
                           copy_stream_guard.s, "H2D commit data chunk 0 async");
    }

    uint64_t bytes_hashed = 0ULL;
    for (size_t ci = 0; ci < chunks.size(); ++ci) {
        const auto& ch = chunks[ci];
        const uint64_t cr = ch.chunk_rows;

        // 1. Obtain device pointer for compact [0..k_data) chunk (already pre-uploaded if use_async_overlap!)
        const T* d_chunk_data_src = nullptr;
        if (keep_gpu_data) {
            T* d_slot = d_data_full.get() + static_cast<size_t>(ch.row_start * k_data);
            if (!use_async_overlap) {
                h2d_fast(d_slot, data_row_major.data() + static_cast<size_t>(ch.row_start * k_data),
                         static_cast<size_t>(cr * k_data) * sizeof(T), "H2D commit data chunk full");
            }
            d_chunk_data_src = d_slot;
        } else {
            h2d_fast(d_rs_scratch.get(), data_row_major.data() + static_cast<size_t>(ch.row_start * k_data),
                     static_cast<size_t>(cr * k_data) * sizeof(T), "H2D commit data chunk");
            d_chunk_data_src = d_rs_scratch.get();
        }

        // 2. Unpack [0..k_data) and zero-pad [k_data+b_tail..k_msg) in d_coeffs
        {
            const uint64_t total_c = cr * k_msg;
            const unsigned grid = static_cast<unsigned>(std::min<uint64_t>((total_c + 255ULL) / 256ULL, 65535ULL));
            unpack_data_and_zero_pad_kernel<T><<<grid, 256, 0, compute_stream>>>(
                d_chunk_data_src, d_coeffs.get(), cr, k_data, b_tail, k_msg);
            check_cuda(cudaGetLastError(), "unpack_data_and_zero_pad_kernel");
        }

        // 3. Fill deterministic PRF blinding tails [k_data .. k_data + b_tail) directly in-place on GPU!
        if (b_tail > 0ULL) {
            const uint64_t total_bl = cr * b_tail;
            const unsigned grid = static_cast<unsigned>(std::min<uint64_t>((total_bl + 255ULL) / 256ULL, 65535ULL));
            if constexpr (!kIsExt) {
                fill_strided_fp_blinders_kernel<<<grid, 256, 0, compute_stream>>>(
                    ks512, layout.tree_id, ch.row_start, cr, k_data, b_tail, k_msg, d_coeffs.get());
                check_cuda(cudaGetLastError(), "fill_strided_fp_blinders_kernel");
            } else {
                fill_strided_ext_blinders_kernel<<<grid, 256, 0, compute_stream>>>(
                    ks512, layout.tree_id, ch.row_start, cr, k_data, b_tail, k_msg, d_coeffs.get());
                check_cuda(cudaGetLastError(), "fill_strided_ext_blinders_kernel");
            }
        }

        if (!coeffs_out_optional.empty()) {
            d2h_fast(coeffs_out_optional.data() + static_cast<size_t>(ch.row_start * k_msg),
                     d_coeffs.get(), static_cast<size_t>(cr * k_msg) * sizeof(T), "D2H commit cache coeffs");
        }

        // 4. Coset-batched in-VRAM RS encode (fused coset+T1, skip-T3!) + coalesced leaf hashing
        for (uint32_t c0 = 0U; c0 < rate_inv; c0 += coset_batch) {
            const uint32_t gc_cnt = std::min<uint32_t>(coset_batch, rate_inv - c0);
            uint32_t t3_log_n1 = 0U;
            uint32_t t3_log_n2 = 0U;
            if constexpr (!kIsExt) {
                cuda_rs_encode_cosets_device_fp(
                    d_coeffs.get(), static_cast<size_t>(cr), static_cast<size_t>(k_msg),
                    rate_inv, c0, gc_cnt, d_coset_cw.get(), d_rs_scratch.get(), compute_stream,
                    active_coeffs_len, allow_skip_t3, &t3_log_n1, &t3_log_n2);
            } else {
                cuda_rs_encode_cosets_device_ext(
                    d_coeffs.get(), static_cast<size_t>(cr), static_cast<size_t>(k_msg),
                    rate_inv, c0, gc_cnt, d_coset_cw.get(), d_rs_scratch.get(), compute_stream,
                    active_coeffs_len, allow_skip_t3, &t3_log_n1, &t3_log_n2);
            }

            if (!cw_out_optional.empty()) {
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
                const size_t slice_cols = static_cast<size_t>(gc_cnt) * static_cast<size_t>(k_msg);
                const size_t host_off = static_cast<size_t>(c0) * static_cast<size_t>(k_msg);
                for (int w = 0; w < 8; ++w) {
                    h2d_fast(d_state_h.get() + static_cast<size_t>(w) * state_stride,
                             host_state_h.data() + static_cast<size_t>(w) * static_cast<size_t>(n_code) + host_off,
                             slice_cols * sizeof(uint64_t), "H2D commit state_h");
                }
            }

            const uint64_t total_cols = static_cast<uint64_t>(gc_cnt) * k_msg;
            const unsigned hgrid = static_cast<unsigned>((total_cols + 255ULL) / 256ULL);
            uint8_t* leaf_ptr = ch.is_last ? d_leaves_dst : nullptr;
            if constexpr (!kIsExt) {
                hash_master_cosets_chunk_fp_kernel<<<hgrid, 256, 0, compute_stream>>>(
                    layout.tree_id, flags, m_rows, k_msg, log_k_msg, log_rate_inv,
                    t3_log_n1, t3_log_n2, n_code,
                    c0, gc_cnt, state_stride, !gpu_full_state, zk_mask, layout.has_periodic_mask,
                    cr, ch.is_first, ch.is_last, bytes_hashed, ks256,
                    d_coset_cw.get(), d_pm.get(), d_state_h.get(), leaf_ptr);
                check_cuda(cudaGetLastError(), "hash_master_cosets_chunk_fp_kernel");
            } else {
                hash_master_cosets_chunk_ext_kernel<<<hgrid, 256, 0, compute_stream>>>(
                    layout.tree_id, flags, m_rows, k_msg, log_k_msg, log_rate_inv,
                    t3_log_n1, t3_log_n2, n_code,
                    c0, gc_cnt, state_stride, !gpu_full_state, zk_mask, layout.has_periodic_mask,
                    cr, ch.is_first, ch.is_last, bytes_hashed, ks256,
                    d_coset_cw.get(), d_pm.get(), d_state_h.get(), leaf_ptr);
                check_cuda(cudaGetLastError(), "hash_master_cosets_chunk_ext_kernel");
            }

            if (multi_chunk && !gpu_full_state && !ch.is_last) {
                check_cuda(cudaDeviceSynchronize(), "sync hash before state D2H");
                const size_t slice_cols = static_cast<size_t>(gc_cnt) * static_cast<size_t>(k_msg);
                const size_t host_off = static_cast<size_t>(c0) * static_cast<size_t>(k_msg);
                for (int w = 0; w < 8; ++w) {
                    d2h_fast(host_state_h.data() + static_cast<size_t>(w) * static_cast<size_t>(n_code) + host_off,
                             d_state_h.get() + static_cast<size_t>(w) * state_stride,
                             slice_cols * sizeof(uint64_t), "D2H commit state_h");
                }
            }
        }

        // Immediately start async H2D of next chunk while compute_stream executes current chunk!
        if (use_async_overlap && (ci + 1 < chunks.size())) {
            const auto& next_ch = chunks[ci + 1];
            h2d_fast_on_stream(d_data_full.get() + static_cast<size_t>(next_ch.row_start * k_data),
                               data_row_major.data() + static_cast<size_t>(next_ch.row_start * k_data),
                               static_cast<size_t>(next_ch.chunk_rows * k_data) * sizeof(T),
                               copy_stream_guard.s, "H2D commit data chunk next async");
        }

        const uint64_t chunk_bytes =
            (ch.is_first ? (layout.has_periodic_mask ? 88ULL : 64ULL) : 0ULL) + cr * sizeof(T);
        bytes_hashed += chunk_bytes;
    }

    // Free all chunk working buffers BEFORE building the Merkle tree!
    if (use_async_overlap) {
        check_cuda(cudaStreamSynchronize(compute_stream), "sync commit leaf hash async");
    } else {
        check_cuda(cudaDeviceSynchronize(), "sync commit leaf hash");
    }
    d_state_h.reset();
    d_coeffs.reset();
    d_coset_cw.reset();
    d_rs_scratch.reset();
    d_pm.reset();
    host_state_h.clear();
    host_state_h.shrink_to_fit();

    // If working buffers forced d_leaves_only during chunking, promote in-VRAM now that workspace is freed!
    if (!gpu_full_tree && d_leaves_only.get() != nullptr) {
        const uint64_t free_after_ws = static_cast<uint64_t>(cuda_query_free_vram_bytes());
        if (free_after_ws >= full_tree_bytes + (2ULL << 30)) {
            d_tree_buf = DeviceBuf<uint8_t>(static_cast<size_t>(full_tree_bytes), "malloc commit promote d_tree");
            check_cuda(cudaMemcpy(d_tree_buf.get() + static_cast<size_t>(n_code) * 32ULL,
                                  d_leaves_only.get(),
                                  static_cast<size_t>(leaves_only_bytes),
                                  cudaMemcpyDeviceToDevice),
                       "D2D promote commit leaves -> d_tree");
            d_leaves_only.reset();
            gpu_full_tree = true;
        }
    }

    result_out.host_tree_nodes.clear();
    result_out.gpu_tree_nodes.reset();
    result_out.gpu_data.reset();

    if (gpu_full_tree) {
        result_out.root = build_merkle_inplace_device(d_tree_buf.get(), n_code);
        const uint64_t free_now = static_cast<uint64_t>(cuda_query_free_vram_bytes());
        const bool keep_gpu =
            allow_gpu_resident_tree && (n_code >= (1ULL << 20)) && (free_now >= (24ULL << 30));
        if (keep_gpu) {
            result_out.gpu_tree_nodes = make_gpu_buf_shared(d_tree_buf.release());
        } else {
            result_out.host_tree_nodes.resize(static_cast<size_t>(2ULL * n_code));
            result_out.host_tree_nodes[0] = Digest256{};
            d2h_fast(result_out.host_tree_nodes.data() + 1, d_tree_buf.get() + 32ULL,
                     static_cast<size_t>(2ULL * n_code - 1ULL) * 32ULL, "D2H commit tree_nodes");
        }
    } else {
        // Copy d_leaves_only directly into host_tree_nodes[n_code .. 2*n_code) (zero duplicate leaves vector!)
        result_out.host_tree_nodes.resize(static_cast<size_t>(2ULL * n_code));
        d2h_fast(result_out.host_tree_nodes.data() + static_cast<size_t>(n_code), d_leaves_only.get(),
                 static_cast<size_t>(n_code) * 32ULL, "D2H commit leaves");
        d_leaves_only.reset();
        result_out.root = build_merkle_tiled_in_host_heap(result_out.host_tree_nodes, n_code);
    }

    if (keep_gpu_data) {
        result_out.gpu_data = make_gpu_buf_shared(d_data_full.release());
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

    const KeyedBlake2bInit ks256 = precompute_keyed_blake2b_state(prf_seed, 32U);
    const uint32_t log_k_msg = log2_exact_u64(k_msg);
    const uint32_t log_rate_inv = log2_exact_u64(rate_inv);
    const bool allow_skip_t3 = cw_out_optional.empty();

    for (uint32_t c0 = 0U; c0 < rate_inv; c0 += coset_batch) {
        const uint32_t gc_cnt = std::min<uint32_t>(coset_batch, rate_inv - c0);
        uint32_t t3_log_n1 = 0U;
        uint32_t t3_log_n2 = 0U;
        cuda_rs_encode_cosets_device_ext(
            d_coeffs, num_rows, static_cast<size_t>(k_msg), rate_inv,
            c0, gc_cnt, d_coset_cw.get(), d_rs_scratch.get(), nullptr,
            0, allow_skip_t3, &t3_log_n1, &t3_log_n2);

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
        const unsigned hgrid = static_cast<unsigned>((total_cols + 255ULL) / 256ULL);
        hash_aux_cosets_ext_kernel<<<hgrid, 256>>>(
            tree_tag, num_rows, k_msg, log_k_msg, log_rate_inv, t3_log_n1, t3_log_n2, n_code,
            c0, gc_cnt, ks256, d_coset_cw.get(), d_leaves_dst);
        check_cuda(cudaGetLastError(), "hash_aux_cosets_ext_kernel");
    }

    check_cuda(cudaDeviceSynchronize(), "sync aux leaf hash");
    d_coset_cw.reset();
    d_rs_scratch.reset();
    d_coeffs_owner.reset();

    result_out.host_tree_nodes.clear();
    result_out.gpu_tree_nodes.reset();

    if (gpu_full_tree) {
        result_out.root = build_merkle_inplace_device(d_tree_buf.get(), n_code);
        const uint64_t free_now = static_cast<uint64_t>(cuda_query_free_vram_bytes());
        const bool keep_gpu =
            allow_gpu_resident_tree && (n_code >= (1ULL << 20)) && (free_now >= (4ULL << 30));
        if (keep_gpu) {
            result_out.gpu_tree_nodes = make_gpu_buf_shared(d_tree_buf.release());
        } else {
            result_out.host_tree_nodes.resize(static_cast<size_t>(2ULL * n_code));
            result_out.host_tree_nodes[0] = Digest256{};
            d2h_fast(result_out.host_tree_nodes.data() + 1, d_tree_buf.get() + 32ULL,
                     static_cast<size_t>(2ULL * n_code - 1ULL) * 32ULL, "D2H aux tree_nodes");
        }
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

    const KeyedBlake2bInit ks256 = precompute_keyed_blake2b_state(prf_seed, 32U);
    const uint32_t log_k_msg = log2_exact_u64(k_msg);
    const uint32_t log_rate_inv = log2_exact_u64(rate_inv);
    const uint64_t zk_mask = has_b1 ? (n_zk_code - 1ULL) : 0ULL;
    const bool allow_skip_t3 = cw_out_optional.empty();

    for (uint32_t c0 = 0U; c0 < rate_inv; c0 += coset_batch) {
        const uint32_t gc_cnt = std::min<uint32_t>(coset_batch, rate_inv - c0);
        uint32_t t3_log_n1 = 0U;
        uint32_t t3_log_n2 = 0U;
        cuda_rs_encode_cosets_device_ext(
            d_b0, 1, static_cast<size_t>(k_msg), rate_inv,
            c0, gc_cnt, d_coset_cw.get(), d_rs_scratch.get(), nullptr,
            0, allow_skip_t3, &t3_log_n1, &t3_log_n2);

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
            tree_tag, has_b1, zk_mask, k_msg, log_k_msg, log_rate_inv, t3_log_n1, t3_log_n2, n_code,
            c0, gc_cnt, ks256, d_coset_cw.get(), d_b1_cw.get(), d_leaves_dst);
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
    result_out.gpu_tree_nodes.reset();

    if (gpu_full_tree) {
        result_out.root = build_merkle_inplace_device(d_tree_buf.get(), n_code);
        const uint64_t free_now = static_cast<uint64_t>(cuda_query_free_vram_bytes());
        const bool keep_gpu =
            allow_gpu_resident_tree && (n_code >= (1ULL << 20)) && (free_now >= min_free_after_keep_gpu);
        if (keep_gpu) {
            result_out.gpu_tree_nodes = make_gpu_buf_shared(d_tree_buf.release());
        } else if (!allow_drop_tree_nodes) {
            result_out.host_tree_nodes.resize(static_cast<size_t>(2ULL * n_code));
            result_out.host_tree_nodes[0] = Digest256{};
            d2h_fast(result_out.host_tree_nodes.data() + 1, d_tree_buf.get() + 32ULL,
                     static_cast<size_t>(2ULL * n_code - 1ULL) * 32ULL, "D2H b0 tree_nodes");
        }
    } else {
        result_out.host_tree_nodes.resize(static_cast<size_t>(2ULL * n_code));
        d2h_fast(result_out.host_tree_nodes.data() + static_cast<size_t>(n_code), d_leaves_only.get(),
                 static_cast<size_t>(n_code) * 32ULL, "D2H b0 leaves");
        d_leaves_only.reset();
        result_out.root = build_merkle_tiled_in_host_heap(result_out.host_tree_nodes, n_code);
    }
    return true;
}

namespace {

template <typename T, int K>
void launch_tensor_batch_k(const T* d_data_chunk,
                           size_t row_stride,
                           size_t col_offset,
                           uint32_t log_lo,
                           size_t n_hi,
                           uint32_t tiles,
                           size_t cnt,
                           size_t m_rows,
                           size_t r0,
                           size_t chunk_rows,
                           uint32_t max_tiles_per_row,
                           const ExtField* d_eq_lo,
                           const ExtField* d_eq_hi,
                           ExtField* d_partials,
                           ExtField* d_all_dots,
                           const size_t* q_ids,
                           const size_t* lo_offs,
                           const size_t* hi_offs) {
    constexpr bool kIsExt = std::is_same_v<T, ExtField>;
    TensorBatchArgs<K> args{};
    for (int j = 0; j < K; ++j) {
        args.eq_lo[j] = d_eq_lo + lo_offs[j];
        args.eq_hi[j] = d_eq_hi + hi_offs[j];
        args.out[j] = (tiles == 1U)
                          ? (d_all_dots + q_ids[j] * m_rows + r0)
                          : (d_partials + static_cast<size_t>(j) * chunk_rows * static_cast<size_t>(max_tiles_per_row));
    }
    const dim3 grid(tiles, static_cast<unsigned>(cnt));
    if constexpr (!kIsExt) {
        tensor_row_dots_batch_fp_kernel<K><<<grid, 256>>>(
            d_data_chunk, row_stride, col_offset, log_lo, n_hi, args, tiles);
        check_cuda(cudaGetLastError(), "tensor_row_dots_batch_fp_kernel");
    } else {
        tensor_row_dots_batch_ext_kernel<K><<<grid, 256>>>(
            d_data_chunk, row_stride, col_offset, log_lo, n_hi, args, tiles);
        check_cuda(cudaGetLastError(), "tensor_row_dots_batch_ext_kernel");
    }
    if (tiles > 1U) {
        for (int j = 0; j < K; ++j) {
            sum_row_dot_partials_kernel<<<static_cast<unsigned>(cnt), 128>>>(
                args.out[j], tiles, static_cast<uint32_t>(cnt), d_all_dots + q_ids[j] * m_rows + r0);
            check_cuda(cudaGetLastError(), "sum_row_dot_partials_kernel tensor batch");
        }
    }
}

template <typename T>
void cuda_matrix_row_dots_tensor_batch_impl(std::span<const T> data_row_major,
                                            size_t m_rows,
                                            size_t row_stride,
                                            std::span<const TensorDotQuery> queries,
                                            const T* d_data_opt) {
    constexpr bool kIsExt = std::is_same_v<T, ExtField>;
    if (m_rows == 0 || queries.empty()) return;
    ARCHZKP_CHECK(d_data_opt != nullptr || data_row_major.size() == m_rows * row_stride);

    const size_t num_q = queries.size();
    struct PackedTensorMeta {
        size_t col_offset = 0;
        uint32_t log_lo = 0;
        uint32_t log_hi = 0;
        size_t n_lo = 1;
        size_t n_hi = 1;
        size_t lo_off = 0;
        size_t hi_off = 0;
    };

    std::vector<PackedTensorMeta> metas(num_q);
    size_t total_lo = 0;
    size_t total_hi = 0;
    for (size_t qi = 0; qi < num_q; ++qi) {
        const auto& qr = queries[qi];
        ARCHZKP_CHECK(qr.active_pt.size() == qr.active_bits);
        ARCHZKP_CHECK(qr.out_dots.size() >= m_rows);
        const size_t span_len = size_t(1) << qr.active_bits;
        ARCHZKP_CHECK(qr.col_offset <= row_stride && span_len <= row_stride - qr.col_offset);

        const uint32_t log_lo = std::min<uint32_t>(qr.active_bits, 8U);
        const uint32_t log_hi = qr.active_bits - log_lo;
        metas[qi].col_offset = qr.col_offset;
        metas[qi].log_lo = log_lo;
        metas[qi].log_hi = log_hi;
        metas[qi].n_lo = size_t(1) << log_lo;
        metas[qi].n_hi = size_t(1) << log_hi;
        metas[qi].lo_off = total_lo;
        metas[qi].hi_off = total_hi;
        total_lo += metas[qi].n_lo;
        total_hi += metas[qi].n_hi;
    }

    std::vector<ExtField> h_eq_lo(total_lo);
    std::vector<ExtField> h_eq_hi(total_hi);
#if defined(_OPENMP)
#pragma omp parallel for schedule(dynamic) if (num_q >= 2)
#endif
    for (int64_t qi_s = 0; qi_s < static_cast<int64_t>(num_q); ++qi_s) {
        const size_t qi = static_cast<size_t>(qi_s);
        const auto& qr = queries[qi];
        const auto& mt = metas[qi];
        const auto eq_lo = build_eq_table(qr.active_pt.first(mt.log_lo));
        const auto eq_hi = build_eq_table(qr.active_pt.subspan(mt.log_lo, mt.log_hi));
        std::memcpy(h_eq_lo.data() + mt.lo_off, eq_lo.data(), eq_lo.size() * sizeof(ExtField));
        std::memcpy(h_eq_hi.data() + mt.hi_off, eq_hi.data(), eq_hi.size() * sizeof(ExtField));
    }

    // Group query indices by (col_offset, log_lo, n_hi) so queries over the same slice share ONE HBM3 sweep!
    std::vector<size_t> order(num_q);
    for (size_t i = 0; i < num_q; ++i) order[i] = i;
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        if (metas[a].col_offset != metas[b].col_offset) return metas[a].col_offset < metas[b].col_offset;
        if (metas[a].log_lo != metas[b].log_lo) return metas[a].log_lo < metas[b].log_lo;
        return metas[a].n_hi < metas[b].n_hi;
    });

    DeviceBuf<ExtField> d_eq_lo(h_eq_lo.size(), "malloc tensor_dots d_eq_lo");
    DeviceBuf<ExtField> d_eq_hi(h_eq_hi.size(), "malloc tensor_dots d_eq_hi");
    h2d_fast(d_eq_lo.get(), h_eq_lo.data(), h_eq_lo.size() * sizeof(ExtField), "H2D tensor_dots d_eq_lo");
    h2d_fast(d_eq_hi.get(), h_eq_hi.data(), h_eq_hi.size() * sizeof(ExtField), "H2D tensor_dots d_eq_hi");

    const size_t free_vram = cuda_query_free_vram_bytes();
    const size_t data_budget = std::min<size_t>(std::max<size_t>(256ULL << 20, free_vram / 4ULL), 2ULL << 30);
    constexpr uint32_t kMaxTilesPerRow = 128U;
    constexpr size_t kMaxBatchK = kIsExt ? 4ULL : 8ULL;
    const size_t chunk_rows = (d_data_opt != nullptr)
                                  ? std::min<size_t>(m_rows, size_t(4096))
                                  : std::min<size_t>({m_rows, size_t(4096),
                                                      std::max<size_t>(1, data_budget / std::max<size_t>(row_stride * sizeof(T), 1))});

    DeviceBuf<T> d_data;
    if (d_data_opt == nullptr) {
        d_data = DeviceBuf<T>(chunk_rows * row_stride, "malloc tensor_dots d_data");
    }
    DeviceBuf<ExtField> d_partials(kMaxBatchK * chunk_rows * kMaxTilesPerRow, "malloc tensor_dots d_partials");
    DeviceBuf<ExtField> d_all_dots(num_q * m_rows, "malloc tensor_dots d_all_dots");
    check_cuda(cudaMemset(d_all_dots.get(), 0, num_q * m_rows * sizeof(ExtField)), "memset tensor_dots d_all_dots");

    for (size_t r0 = 0; r0 < m_rows; r0 += chunk_rows) {
        const size_t cnt = std::min<size_t>(chunk_rows, m_rows - r0);
        const T* d_data_chunk = nullptr;
        if (d_data_opt != nullptr) {
            d_data_chunk = d_data_opt + r0 * row_stride;
        } else {
            h2d_fast(d_data.get(), data_row_major.data() + r0 * row_stride,
                     cnt * row_stride * sizeof(T), "H2D tensor_dots data");
            d_data_chunk = d_data.get();
        }

        size_t pos = 0;
        while (pos < num_q) {
            const auto& mt0 = metas[order[pos]];
            size_t g_end = pos + 1;
            while (g_end < num_q) {
                const auto& mtk = metas[order[g_end]];
                if (mtk.col_offset != mt0.col_offset || mtk.log_lo != mt0.log_lo || mtk.n_hi != mt0.n_hi) {
                    break;
                }
                ++g_end;
            }
            const uint32_t tiles = static_cast<uint32_t>(std::min<size_t>(kMaxTilesPerRow, mt0.n_hi));

            while (pos < g_end) {
                const size_t rem = g_end - pos;
                if constexpr (!kIsExt) {
                    if (rem >= 8) {
                        size_t qids[8], los[8], his[8];
                        for (int j = 0; j < 8; ++j) {
                            qids[j] = order[pos + j];
                            los[j] = metas[qids[j]].lo_off;
                            his[j] = metas[qids[j]].hi_off;
                        }
                        launch_tensor_batch_k<T, 8>(
                            d_data_chunk, row_stride, mt0.col_offset, mt0.log_lo, mt0.n_hi, tiles,
                            cnt, m_rows, r0, chunk_rows, kMaxTilesPerRow,
                            d_eq_lo.get(), d_eq_hi.get(), d_partials.get(), d_all_dots.get(),
                            qids, los, his);
                        pos += 8;
                        continue;
                    }
                }
                if (rem >= 4) {
                    size_t qids[4], los[4], his[4];
                    for (int j = 0; j < 4; ++j) {
                        qids[j] = order[pos + j];
                        los[j] = metas[qids[j]].lo_off;
                        his[j] = metas[qids[j]].hi_off;
                    }
                    launch_tensor_batch_k<T, 4>(
                        d_data_chunk, row_stride, mt0.col_offset, mt0.log_lo, mt0.n_hi, tiles,
                        cnt, m_rows, r0, chunk_rows, kMaxTilesPerRow,
                        d_eq_lo.get(), d_eq_hi.get(), d_partials.get(), d_all_dots.get(),
                        qids, los, his);
                    pos += 4;
                    continue;
                }
                if (rem >= 2) {
                    size_t qids[2], los[2], his[2];
                    for (int j = 0; j < 2; ++j) {
                        qids[j] = order[pos + j];
                        los[j] = metas[qids[j]].lo_off;
                        his[j] = metas[qids[j]].hi_off;
                    }
                    launch_tensor_batch_k<T, 2>(
                        d_data_chunk, row_stride, mt0.col_offset, mt0.log_lo, mt0.n_hi, tiles,
                        cnt, m_rows, r0, chunk_rows, kMaxTilesPerRow,
                        d_eq_lo.get(), d_eq_hi.get(), d_partials.get(), d_all_dots.get(),
                        qids, los, his);
                    pos += 2;
                    continue;
                }
                const size_t qi = order[pos];
                const auto& mt = metas[qi];
                const dim3 grid(tiles, static_cast<unsigned>(cnt));
                ExtField* out_ptr = d_all_dots.get() + qi * m_rows + r0;
                ExtField* stage1_out = (tiles == 1U) ? out_ptr : d_partials.get();
                if constexpr (!kIsExt) {
                    tensor_row_dots_fp_kernel<<<grid, 256>>>(
                        d_data_chunk, row_stride, mt.col_offset, mt.log_lo, mt.n_hi,
                        d_eq_lo.get() + mt.lo_off, d_eq_hi.get() + mt.hi_off, tiles, stage1_out);
                    check_cuda(cudaGetLastError(), "tensor_row_dots_fp_kernel");
                } else {
                    tensor_row_dots_ext_kernel<<<grid, 256>>>(
                        d_data_chunk, row_stride, mt.col_offset, mt.log_lo, mt.n_hi,
                        d_eq_lo.get() + mt.lo_off, d_eq_hi.get() + mt.hi_off, tiles, stage1_out);
                    check_cuda(cudaGetLastError(), "tensor_row_dots_ext_kernel");
                }
                if (tiles > 1U) {
                    sum_row_dot_partials_kernel<<<static_cast<unsigned>(cnt), 128>>>(
                        d_partials.get(), tiles, static_cast<uint32_t>(cnt), out_ptr);
                    check_cuda(cudaGetLastError(), "sum_row_dot_partials_kernel tensor");
                }
                ++pos;
            }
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
            size_t term_idx = 0;
            size_t col_offset = 0;
            uint32_t log_lo = 0;
            uint32_t log_hi = 0;
            size_t total_len = 1;
            size_t lo_off = 0;
            size_t hi_off = 0;
        };
        std::vector<TermMeta> metas;
        metas.reserve(tensor_terms.size());
        size_t total_lo = 0;
        size_t total_hi = 0;
        for (size_t ti = 0; ti < tensor_terms.size(); ++ti) {
            const auto& tm = tensor_terms[ti];
            if (tm.eff_scale.is_zero()) continue;
            ARCHZKP_CHECK(tm.active_pt.size() == tm.active_bits);
            const size_t len = size_t(1) << tm.active_bits;
            ARCHZKP_CHECK(tm.col_offset <= k_data && len <= k_data - tm.col_offset);
            const uint32_t log_lo = std::min<uint32_t>(tm.active_bits, 10U);
            const uint32_t log_hi = tm.active_bits - log_lo;

            TermMeta m;
            m.term_idx = ti;
            m.col_offset = tm.col_offset;
            m.log_lo = log_lo;
            m.log_hi = log_hi;
            m.total_len = len;
            m.lo_off = total_lo;
            m.hi_off = total_hi;
            total_lo += size_t(1) << log_lo;
            total_hi += size_t(1) << log_hi;
            metas.push_back(m);
        }
        if (!metas.empty()) {
            std::vector<ExtField> h_lo(total_lo);
            std::vector<ExtField> h_hi(total_hi);
#if defined(_OPENMP)
#pragma omp parallel for schedule(dynamic) if (metas.size() >= 2)
#endif
            for (int64_t mi_s = 0; mi_s < static_cast<int64_t>(metas.size()); ++mi_s) {
                const auto& m = metas[static_cast<size_t>(mi_s)];
                const auto& tm = tensor_terms[m.term_idx];
                const auto eq_lo = build_eq_table(tm.active_pt.first(m.log_lo));
                auto eq_hi = build_eq_table(tm.active_pt.subspan(m.log_lo, m.log_hi));
                for (auto& v : eq_hi) v *= tm.eff_scale;
                std::memcpy(h_lo.data() + m.lo_off, eq_lo.data(), eq_lo.size() * sizeof(ExtField));
                std::memcpy(h_hi.data() + m.hi_off, eq_hi.data(), eq_hi.size() * sizeof(ExtField));
            }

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
// CudaCodeSwitchWorkspace Implementation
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

    // 1. Generate B_0 directly on GPU (0 H2D!)
    const KeyedBlake2bInit ks512 = precompute_keyed_blake2b_state(hedged_session_seed, 64U);
    const unsigned bblocks = static_cast<unsigned>(std::min<uint64_t>((k_msg + 255ULL) / 256ULL, 65535ULL));
    fill_ext_stream_blinders_kernel<<<bblocks, 256>>>(ks512, b0_stream, 0ULL, k_msg, d_b0_);
    check_cuda(cudaGetLastError(), "fill_ext_stream_blinders_kernel cs b0");

    // 2. Commit B_0 (+ optional B_1) tree directly from d_b0_ in-VRAM!
    //    Allow dropping large b0_tree nodes when keeping them would starve Step-3 CodeSwitch fold VRAM!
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

    // 4. Compute <B_0, q_col> on GPU! (Note q_col[k_data..k_msg) is identically zero!)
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

    if (mat_cap_ < mat_elems) {
        if (d_mat_ != nullptr) { (void)cudaFree(d_mat_); d_mat_ = nullptr; mat_cap_ = 0; }
        if (cudaMalloc(&d_mat_, mat_elems * sizeof(ExtField)) != cudaSuccess) {
            d_mat_ = nullptr;
            (void)cudaGetLastError();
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
            (void)cudaGetLastError();
            return false;
        }
        if (cudaMalloc(&d_q_alt_, f_elems * sizeof(ExtField)) != cudaSuccess) {
            (void)cudaFree(d_u_alt_);
            d_u_alt_ = nullptr;
            d_q_alt_ = nullptr;
            (void)cudaGetLastError();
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

    // 2. Fill blinding row B^(r) at d_mat_[F * k_next .. (F+1) * k_next)
    const KeyedBlake2bInit ks512 = precompute_keyed_blake2b_state(hedged_session_seed, 64U);
    const unsigned bgrid = static_cast<unsigned>(std::min<uint64_t>((k_next + 255ULL) / 256ULL, 65535ULL));
    fill_ext_stream_blinders_kernel<<<bgrid, 256>>>(
        ks512, br_stream, 0ULL, k_next, d_mat_ + f_elems);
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
    if (allow_gpu_resident_tree && free_now >= mat_bytes + (4ULL << 30)) {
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

CapMerkleOpening CudaCodeSwitchWorkspace::recompute_and_open_b0_merkle(uint32_t tree_tag,
                                                                       uint64_t k_zk,
                                                                       uint32_t rate_inv,
                                                                       const Seed256& hedged_session_seed,
                                                                       std::span<const ExtField> b1_cw,
                                                                       uint32_t cap_depth,
                                                                       std::span<const uint64_t> col_indices,
                                                                       std::span<const Salt128> col_salts,
                                                                       const Digest256& expected_root) const {
    ARCHZKP_CHECK(active_ && d_b0_ != nullptr);
    GpuCommitResult res;
    const bool ok = cuda_commit_aux_b0_b1_ext(
        tree_tag, k_msg_, k_zk, rate_inv, hedged_session_seed,
        {}, d_b0_, b1_cw, {}, /*allow_gpu_resident_tree=*/true, res,
        /*min_free_after_keep_gpu=*/0ULL, /*allow_drop_tree_nodes=*/false);
    ARCHZKP_CHECK(ok && res.root == expected_root);
    const uint64_t n_code = k_msg_ * static_cast<uint64_t>(rate_inv);
    if (res.gpu_tree_nodes != nullptr) {
        return cuda_extract_cap_merkle_opening_from_gpu_tree(
            res.gpu_tree_nodes.get(), n_code, cap_depth, col_indices, col_salts);
    }
    return extract_cap_merkle_opening(res.host_tree_nodes, n_code, cap_depth, col_indices, col_salts);
}

}  // namespace archzkp::cuda
