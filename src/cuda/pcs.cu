#include "archzkp/pcs/pcs.hpp"

#include <algorithm>
#include <cuda_runtime.h>
#include <cstring>
#include <stdexcept>
#include <string>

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

__device__ __forceinline__ uint64_t dev_rotr64(uint64_t x, uint32_t n) {
    return (x >> n) | (x << (64U - n));
}

__device__ __forceinline__ void dev_g(uint64_t& a, uint64_t& b, uint64_t& c, uint64_t& d,
                                      uint64_t x, uint64_t y) {
    a = a + b + x;
    d = dev_rotr64(d ^ a, 32);
    c = c + d;
    b = dev_rotr64(b ^ c, 24);
    a = a + b + y;
    d = dev_rotr64(d ^ a, 16);
    c = c + d;
    b = dev_rotr64(b ^ c, 63);
}

// Device streaming RFC 7693 BLAKE2b-256 matching host Blake2bState bit-for-bit.
struct DevBlake2b256 {
    uint64_t h[8];
    uint64_t t0;
    uint64_t t1;
    uint8_t buf[128];
    uint32_t buflen;

    __device__ __forceinline__ void init() {
        for (int i = 0; i < 8; ++i) h[i] = kPcsBlake2bIv[i];
        h[0] ^= 0x01010020ULL;  // fanout=1, depth=1, key_len=0, out_len=32
        t0 = 0ULL;
        t1 = 0ULL;
        buflen = 0U;
    }

    __device__ void compress(const uint8_t block[128], bool last) {
        uint64_t m[16];
        for (int i = 0; i < 16; ++i) {
            const uint8_t* p = block + 8 * i;
            m[i] = static_cast<uint64_t>(p[0]) |
                   (static_cast<uint64_t>(p[1]) << 8) |
                   (static_cast<uint64_t>(p[2]) << 16) |
                   (static_cast<uint64_t>(p[3]) << 24) |
                   (static_cast<uint64_t>(p[4]) << 32) |
                   (static_cast<uint64_t>(p[5]) << 40) |
                   (static_cast<uint64_t>(p[6]) << 48) |
                   (static_cast<uint64_t>(p[7]) << 56);
        }
        uint64_t v[16];
        for (int i = 0; i < 8; ++i) {
            v[i] = h[i];
            v[i + 8] = kPcsBlake2bIv[i];
        }
        v[12] ^= t0;
        v[13] ^= t1;
        if (last) v[14] = ~v[14];

        #pragma unroll 1
        for (int r = 0; r < 12; ++r) {
            const uint8_t* s = kPcsBlake2bSigma[r];
            dev_g(v[0], v[4], v[8], v[12], m[s[0]], m[s[1]]);
            dev_g(v[1], v[5], v[9], v[13], m[s[2]], m[s[3]]);
            dev_g(v[2], v[6], v[10], v[14], m[s[4]], m[s[5]]);
            dev_g(v[3], v[7], v[11], v[15], m[s[6]], m[s[7]]);
            dev_g(v[0], v[5], v[10], v[15], m[s[8]], m[s[9]]);
            dev_g(v[1], v[6], v[11], v[12], m[s[10]], m[s[11]]);
            dev_g(v[2], v[7], v[8], v[13], m[s[12]], m[s[13]]);
            dev_g(v[3], v[4], v[9], v[14], m[s[14]], m[s[15]]);
        }
        for (int i = 0; i < 8; ++i) {
            h[i] ^= v[i] ^ v[i + 8];
        }
    }

    __device__ __forceinline__ void add_t(uint64_t inc) {
        t0 += inc;
        if (t0 < inc) t1 += 1ULL;
    }

    __device__ __forceinline__ void update_bytes(const uint8_t* data, uint32_t len) {
        for (uint32_t i = 0; i < len; ++i) {
            if (buflen == 128U) {
                add_t(128ULL);
                compress(buf, false);
                buflen = 0U;
            }
            buf[buflen++] = data[i];
        }
    }

    __device__ __forceinline__ void update_u32_le(uint32_t v) {
        uint8_t b[4];
        b[0] = static_cast<uint8_t>(v & 0xFFU);
        b[1] = static_cast<uint8_t>((v >> 8) & 0xFFU);
        b[2] = static_cast<uint8_t>((v >> 16) & 0xFFU);
        b[3] = static_cast<uint8_t>((v >> 24) & 0xFFU);
        update_bytes(b, 4U);
    }

    __device__ __forceinline__ void update_u64_le(uint64_t v) {
        uint8_t b[8];
        b[0] = static_cast<uint8_t>(v & 0xFFULL);
        b[1] = static_cast<uint8_t>((v >> 8) & 0xFFULL);
        b[2] = static_cast<uint8_t>((v >> 16) & 0xFFULL);
        b[3] = static_cast<uint8_t>((v >> 24) & 0xFFULL);
        b[4] = static_cast<uint8_t>((v >> 32) & 0xFFULL);
        b[5] = static_cast<uint8_t>((v >> 40) & 0xFFULL);
        b[6] = static_cast<uint8_t>((v >> 48) & 0xFFULL);
        b[7] = static_cast<uint8_t>((v >> 56) & 0xFFULL);
        update_bytes(b, 8U);
    }

    __device__ __forceinline__ void init_from_state(const uint64_t in_h[8], uint64_t prev_bytes) {
        for (int i = 0; i < 8; ++i) h[i] = in_h[i];
        t0 = prev_bytes;
        t1 = 0ULL;
        buflen = 0U;
    }

    __device__ __forceinline__ void flush_nonfinal_block(uint64_t out_h[8]) {
        if (buflen == 128U) {
            add_t(128ULL);
            compress(buf, false);
            buflen = 0U;
        }
        for (int i = 0; i < 8; ++i) out_h[i] = h[i];
    }

    __device__ void finalize_256(uint8_t out[32]) {
        add_t(buflen);
        for (uint32_t i = buflen; i < 128U; ++i) buf[i] = 0U;
        compress(buf, true);
        for (int i = 0; i < 4; ++i) {
            const uint64_t w = h[i];
            uint8_t* p = out + 8 * i;
            p[0] = static_cast<uint8_t>(w & 0xFFULL);
            p[1] = static_cast<uint8_t>((w >> 8) & 0xFFULL);
            p[2] = static_cast<uint8_t>((w >> 16) & 0xFFULL);
            p[3] = static_cast<uint8_t>((w >> 24) & 0xFFULL);
            p[4] = static_cast<uint8_t>((w >> 32) & 0xFFULL);
            p[5] = static_cast<uint8_t>((w >> 40) & 0xFFULL);
            p[6] = static_cast<uint8_t>((w >> 48) & 0xFFULL);
            p[7] = static_cast<uint8_t>((w >> 56) & 0xFFULL);
        }
    }
};

__global__ void hash_aux_tree_leaves_ext_kernel(uint32_t tree_tag,
                                                uint32_t num_rows,
                                                uint64_t n_code,
                                                const ExtField* cw,
                                                const uint8_t* salts,
                                                uint8_t* leaves_out) {
    const uint64_t col = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (col >= n_code) return;

    DevBlake2b256 st;
    st.init();
    const uint8_t hdr[8] = {0x00, 'A', 'Z', 'K', 'P', 'A', 'X', '1'};
    st.update_bytes(hdr, 8U);
    st.update_u32_le(tree_tag);
    st.update_u32_le(num_rows);
    st.update_u64_le(n_code);
    st.update_u64_le(col);
    st.update_bytes(salts + col * 16ULL, 16U);
    #pragma unroll 1
    for (uint32_t r = 0; r < num_rows; ++r) {
        const ExtField e = cw[static_cast<uint64_t>(r) * n_code + col];
        st.update_u64_le(e.c0.v);
        st.update_u64_le(e.c1.v);
        st.update_u64_le(e.c2.v);
    }
    st.finalize_256(leaves_out + col * 32ULL);
}

__global__ void hash_master_leaves_chunk_fp_kernel(uint32_t tree_id,
                                                   uint32_t flags,
                                                   uint64_t m_rows,
                                                   uint64_t k_msg,
                                                   uint64_t n_code,
                                                   uint64_t zk_mask,
                                                   bool has_pmask,
                                                   uint64_t chunk_rows,
                                                   bool is_first,
                                                   bool is_last,
                                                   uint64_t prev_bytes,
                                                   const Fp* chunk_cw,
                                                   const ExtField* pmask_cw,
                                                   const uint8_t* salts,
                                                   uint64_t* state_h,
                                                   uint8_t* leaves_out) {
    const uint64_t col = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (col >= n_code) return;

    DevBlake2b256 st;
    if (is_first) {
        st.init();
        const uint8_t hdr[8] = {0x00, 'A', 'Z', 'K', 'P', 'L', 'F', '1'};
        st.update_bytes(hdr, 8U);
        st.update_u32_le(tree_id);
        st.update_u32_le(flags);
        st.update_u64_le(m_rows);
        st.update_u64_le(k_msg);
        st.update_u64_le(n_code);
        st.update_u64_le(col);
        st.update_bytes(salts + col * 16ULL, 16U);
        if (has_pmask) {
            const ExtField pm = pmask_cw[col & zk_mask];
            st.update_u64_le(pm.c0.v);
            st.update_u64_le(pm.c1.v);
            st.update_u64_le(pm.c2.v);
        }
    } else {
        st.init_from_state(state_h + col * 8ULL, prev_bytes);
    }

    for (uint64_t r = 0; r < chunk_rows; ++r) {
        st.update_u64_le(chunk_cw[r * n_code + col].v);
    }

    if (is_last) {
        st.finalize_256(leaves_out + col * 32ULL);
    } else {
        st.flush_nonfinal_block(state_h + col * 8ULL);
    }
}

__global__ void hash_master_leaves_chunk_ext_kernel(uint32_t tree_id,
                                                    uint32_t flags,
                                                    uint64_t m_rows,
                                                    uint64_t k_msg,
                                                    uint64_t n_code,
                                                    uint64_t zk_mask,
                                                    bool has_pmask,
                                                    uint64_t chunk_rows,
                                                    bool is_first,
                                                    bool is_last,
                                                    uint64_t prev_bytes,
                                                    const ExtField* chunk_cw,
                                                    const ExtField* pmask_cw,
                                                    const uint8_t* salts,
                                                    uint64_t* state_h,
                                                    uint8_t* leaves_out) {
    const uint64_t col = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (col >= n_code) return;

    DevBlake2b256 st;
    if (is_first) {
        st.init();
        const uint8_t hdr[8] = {0x00, 'A', 'Z', 'K', 'P', 'L', 'F', '1'};
        st.update_bytes(hdr, 8U);
        st.update_u32_le(tree_id);
        st.update_u32_le(flags);
        st.update_u64_le(m_rows);
        st.update_u64_le(k_msg);
        st.update_u64_le(n_code);
        st.update_u64_le(col);
        st.update_bytes(salts + col * 16ULL, 16U);
        if (has_pmask) {
            const ExtField pm = pmask_cw[col & zk_mask];
            st.update_u64_le(pm.c0.v);
            st.update_u64_le(pm.c1.v);
            st.update_u64_le(pm.c2.v);
        }
    } else {
        st.init_from_state(state_h + col * 8ULL, prev_bytes);
    }

    for (uint64_t r = 0; r < chunk_rows; ++r) {
        const ExtField e = chunk_cw[r * n_code + col];
        st.update_u64_le(e.c0.v);
        st.update_u64_le(e.c1.v);
        st.update_u64_le(e.c2.v);
    }

    if (is_last) {
        st.finalize_256(leaves_out + col * 32ULL);
    } else {
        st.flush_nonfinal_block(state_h + col * 8ULL);
    }
}

__global__ void combine_rows_accum_fp_kernel(const Fp* coeffs,
                                             size_t chunk_rows,
                                             size_t k_msg,
                                             const ExtField* w_chunk,
                                             ExtField* accum_out) {
    const size_t c = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (c >= k_msg) return;
    ExtField acc = accum_out[c];
    for (size_t r = 0; r < chunk_rows; ++r) {
        acc += w_chunk[r] * coeffs[r * k_msg + c];
    }
    accum_out[c] = acc;
}

__global__ void combine_rows_accum_ext_kernel(const ExtField* coeffs,
                                              size_t chunk_rows,
                                              size_t k_msg,
                                              const ExtField* w_chunk,
                                              ExtField* accum_out) {
    const size_t c = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (c >= k_msg) return;
    ExtField acc = accum_out[c];
    for (size_t r = 0; r < chunk_rows; ++r) {
        acc += w_chunk[r] * coeffs[r * k_msg + c];
    }
    accum_out[c] = acc;
}

}  // namespace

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
    if (is_first) {
        ARCHZKP_CHECK(salts.size() == n_code);
        if (layout.has_periodic_mask) {
            ARCHZKP_CHECK(periodic_mask_cw.size() == layout.n_zk_code);
        }
        bytes_hashed_ = 0ULL;
        n_code_ = n_code;
        if (!is_last) {
            if (d_state_h_ != nullptr) {
                (void)cudaFree(d_state_h_);
                d_state_h_ = nullptr;
            }
            check_cuda(cudaMalloc(&d_state_h_, static_cast<size_t>(n_code) * 8ULL * sizeof(uint64_t)),
                       "malloc d_state_h");
        }
    } else {
        ARCHZKP_CHECK(d_state_h_ != nullptr && n_code_ == n_code);
    }
    if (is_last) {
        ARCHZKP_CHECK(leaves_out.size() == n_code);
    }
    const uint64_t chunk_bytes =
        (is_first ? (layout.has_periodic_mask ? 88ULL : 64ULL) : 0ULL) + chunk_rows * 8ULL;
    if (!is_last) {
        ARCHZKP_CHECK(((bytes_hashed_ + chunk_bytes) % 128ULL) == 0ULL);
    }

    DeviceBuf<Fp> d_cw(chunk_cw_row_major.size(), "malloc chunk d_cw_fp");
    check_cuda(cudaMemcpy(d_cw.get(), chunk_cw_row_major.data(),
                          chunk_cw_row_major.size() * sizeof(Fp), cudaMemcpyHostToDevice),
               "memcpy chunk d_cw_fp");
    DeviceBuf<ExtField> d_pm((is_first && layout.has_periodic_mask) ? periodic_mask_cw.size() : 0, "malloc chunk d_pm");
    if (is_first && layout.has_periodic_mask) {
        check_cuda(cudaMemcpy(d_pm.get(), periodic_mask_cw.data(),
                              periodic_mask_cw.size() * sizeof(ExtField), cudaMemcpyHostToDevice),
                   "memcpy chunk d_pm");
    }
    DeviceBuf<uint8_t> d_salts(is_first ? static_cast<size_t>(n_code) * 16ULL : 0, "malloc chunk d_salts");
    if (is_first) {
        check_cuda(cudaMemcpy(d_salts.get(), salts.data(),
                              static_cast<size_t>(n_code) * 16ULL, cudaMemcpyHostToDevice),
                   "memcpy chunk d_salts");
    }
    DeviceBuf<uint8_t> d_leaves(is_last ? static_cast<size_t>(n_code) * 32ULL : 0, "malloc chunk d_leaves");

    const uint32_t flags = (layout.is_ext ? 1U : 0U) | (layout.has_periodic_mask ? 2U : 0U);
    const uint64_t zk_mask = layout.has_periodic_mask ? (layout.n_zk_code - 1ULL) : 0ULL;
    const dim3 block(256);
    const dim3 grid(static_cast<unsigned>((n_code + 255ULL) / 256ULL));
    hash_master_leaves_chunk_fp_kernel<<<grid, block>>>(
        layout.tree_id, flags, layout.m_rows, layout.k_msg, n_code, zk_mask, layout.has_periodic_mask,
        chunk_rows, is_first, is_last, bytes_hashed_,
        d_cw.get(), d_pm.get(), d_salts.get(), d_state_h_, d_leaves.get());
    check_cuda(cudaGetLastError(), "hash_master_leaves_chunk_fp_kernel");
    check_cuda(cudaDeviceSynchronize(), "sync hash_master_leaves_chunk_fp");

    bytes_hashed_ += chunk_bytes;
    if (is_last) {
        check_cuda(cudaMemcpy(leaves_out.data(), d_leaves.get(),
                              static_cast<size_t>(n_code) * 32ULL, cudaMemcpyDeviceToHost),
                   "memcpy chunk leaves_out");
        if (d_state_h_ != nullptr) {
            (void)cudaFree(d_state_h_);
            d_state_h_ = nullptr;
        }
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
    if (is_first) {
        ARCHZKP_CHECK(salts.size() == n_code);
        if (layout.has_periodic_mask) {
            ARCHZKP_CHECK(periodic_mask_cw.size() == layout.n_zk_code);
        }
        bytes_hashed_ = 0ULL;
        n_code_ = n_code;
        if (!is_last) {
            if (d_state_h_ != nullptr) {
                (void)cudaFree(d_state_h_);
                d_state_h_ = nullptr;
            }
            check_cuda(cudaMalloc(&d_state_h_, static_cast<size_t>(n_code) * 8ULL * sizeof(uint64_t)),
                       "malloc d_state_h_ext");
        }
    } else {
        ARCHZKP_CHECK(d_state_h_ != nullptr && n_code_ == n_code);
    }
    if (is_last) {
        ARCHZKP_CHECK(leaves_out.size() == n_code);
    }
    const uint64_t chunk_bytes =
        (is_first ? (layout.has_periodic_mask ? 88ULL : 64ULL) : 0ULL) + chunk_rows * 24ULL;
    if (!is_last) {
        ARCHZKP_CHECK(((bytes_hashed_ + chunk_bytes) % 128ULL) == 0ULL);
    }

    DeviceBuf<ExtField> d_cw(chunk_cw_row_major.size(), "malloc chunk d_cw_ext");
    check_cuda(cudaMemcpy(d_cw.get(), chunk_cw_row_major.data(),
                          chunk_cw_row_major.size() * sizeof(ExtField), cudaMemcpyHostToDevice),
               "memcpy chunk d_cw_ext");
    DeviceBuf<ExtField> d_pm((is_first && layout.has_periodic_mask) ? periodic_mask_cw.size() : 0, "malloc chunk d_pm");
    if (is_first && layout.has_periodic_mask) {
        check_cuda(cudaMemcpy(d_pm.get(), periodic_mask_cw.data(),
                              periodic_mask_cw.size() * sizeof(ExtField), cudaMemcpyHostToDevice),
                   "memcpy chunk d_pm");
    }
    DeviceBuf<uint8_t> d_salts(is_first ? static_cast<size_t>(n_code) * 16ULL : 0, "malloc chunk d_salts");
    if (is_first) {
        check_cuda(cudaMemcpy(d_salts.get(), salts.data(),
                              static_cast<size_t>(n_code) * 16ULL, cudaMemcpyHostToDevice),
                   "memcpy chunk d_salts");
    }
    DeviceBuf<uint8_t> d_leaves(is_last ? static_cast<size_t>(n_code) * 32ULL : 0, "malloc chunk d_leaves");

    const uint32_t flags = (layout.is_ext ? 1U : 0U) | (layout.has_periodic_mask ? 2U : 0U);
    const uint64_t zk_mask = layout.has_periodic_mask ? (layout.n_zk_code - 1ULL) : 0ULL;
    const dim3 block(256);
    const dim3 grid(static_cast<unsigned>((n_code + 255ULL) / 256ULL));
    hash_master_leaves_chunk_ext_kernel<<<grid, block>>>(
        layout.tree_id, flags, layout.m_rows, layout.k_msg, n_code, zk_mask, layout.has_periodic_mask,
        chunk_rows, is_first, is_last, bytes_hashed_,
        d_cw.get(), d_pm.get(), d_salts.get(), d_state_h_, d_leaves.get());
    check_cuda(cudaGetLastError(), "hash_master_leaves_chunk_ext_kernel");
    check_cuda(cudaDeviceSynchronize(), "sync hash_master_leaves_chunk_ext");

    bytes_hashed_ += chunk_bytes;
    if (is_last) {
        check_cuda(cudaMemcpy(leaves_out.data(), d_leaves.get(),
                              static_cast<size_t>(n_code) * 32ULL, cudaMemcpyDeviceToHost),
                   "memcpy chunk leaves_out");
        if (d_state_h_ != nullptr) {
            (void)cudaFree(d_state_h_);
            d_state_h_ = nullptr;
        }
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
    ARCHZKP_CHECK(codeword_row_major.size() == static_cast<size_t>(num_rows) * static_cast<size_t>(n_code));
    ARCHZKP_CHECK(salts.size() == n_code && leaves_out.size() == n_code);

    DeviceBuf<ExtField> d_cw(codeword_row_major.size(), "malloc aux d_cw");
    check_cuda(cudaMemcpy(d_cw.get(), codeword_row_major.data(), codeword_row_major.size() * sizeof(ExtField),
                          cudaMemcpyHostToDevice),
               "memcpy aux d_cw");
    DeviceBuf<uint8_t> d_salts(static_cast<size_t>(n_code) * 16ULL, "malloc aux d_salts");
    check_cuda(cudaMemcpy(d_salts.get(), salts.data(), static_cast<size_t>(n_code) * 16ULL, cudaMemcpyHostToDevice),
               "memcpy aux d_salts");
    DeviceBuf<uint8_t> d_leaves(static_cast<size_t>(n_code) * 32ULL, "malloc aux d_leaves");

    const dim3 block(256);
    const dim3 grid(static_cast<unsigned>((n_code + 255ULL) / 256ULL));
    hash_aux_tree_leaves_ext_kernel<<<grid, block>>>(tree_tag, num_rows, n_code, d_cw.get(), d_salts.get(), d_leaves.get());
    check_cuda(cudaGetLastError(), "hash_aux_tree_leaves_ext_kernel");
    check_cuda(cudaDeviceSynchronize(), "sync hash_aux_tree_leaves_ext");
    check_cuda(cudaMemcpy(leaves_out.data(), d_leaves.get(), static_cast<size_t>(n_code) * 32ULL, cudaMemcpyDeviceToHost),
               "memcpy aux leaves_out");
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

}  // namespace archzkp::cuda
