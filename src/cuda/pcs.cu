#include "archzkp/pcs/pcs.hpp"
#include "archzkp/vm/vm.hpp"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
#include <cstring>
#include <functional>
#include <limits>
#include <map>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

#if defined(__linux__)
#include <unistd.h>
#endif

#if defined(_OPENMP)
#include <omp.h>
#endif

namespace archzkp::cuda {

size_t cuda_fp_rs_packed_stride(size_t active_len, size_t k_msg);
void cuda_pack_fp_rs_coefficients(const Fp* d_data, const Fp* d_tail, Fp* d_packed,
                                 size_t rows, size_t data_len, size_t active_len, size_t k_msg,
                                 cudaStream_t stream);
void cuda_rs_encode_cosets_pretransposed_fp(const Fp* d_coeffs, size_t rows, size_t active_len,
                                           size_t k_msg, uint32_t rate_inv, uint32_t coset_start,
                                           uint32_t coset_count, Fp* d_cw, Fp* d_scratch,
                                           bool skip_final_transpose, uint32_t& log_n1, uint32_t& log_n2,
                                           cudaStream_t stream);

// Multi-threaded OpenMP host memcpy compiled with -fopenmp in src/cpu/iop.cpp (saturates PCIe Gen5 H2D/D2H!).
void parallel_host_memcpy_omp(void* dst, const void* src, size_t bytes) noexcept;

// Cross-arena idle VRAM reclaim helpers implemented in src/cuda/iop.cu and src/cuda/pools_stream.cu.
void cuda_iop_release_device_scratch() noexcept;
void cuda_pools_release_device_scratch() noexcept;

// Multi-threaded OpenMP leaf slice scatter compiled with -fopenmp in src/cpu/pcs.cpp.
void parallel_scatter_leaf_slice_omp(Digest256* host_leaves_base,
                                     const Digest256* src_slice,
                                     uint64_t q_base,
                                     uint64_t q_cnt,
                                     uint32_t rate_inv,
                                     uint32_t c0,
                                     uint32_t gc_cnt) noexcept;

namespace {

inline void check_cuda(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string("CUDA error in ") + what + ": " + cudaGetErrorString(err));
    }
}

struct PcsGpuArenaBlock {
    void* ptr = nullptr;
    size_t bytes = 0;
};

struct PcsGpuArenaDevice {
    std::mutex mu;
    std::vector<PcsGpuArenaBlock> free_blocks;
    size_t cached_bytes = 0;
};

struct PcsGpuArenaManager {
    std::mutex map_mu;
    std::map<int, PcsGpuArenaDevice> devices;

    PcsGpuArenaDevice& for_device(int dev) {
        std::lock_guard<std::mutex> lk(map_mu);
        return devices[dev];
    }
};

PcsGpuArenaManager& pcs_gpu_arena() {
    static auto* g = new PcsGpuArenaManager();
    return *g;
}

int current_cuda_device_nothrow() noexcept {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void)cudaGetLastError();
        return 0;
    }
    return dev;
}

size_t pcs_gpu_arena_cached_bytes(int dev) noexcept {
    auto& mgr = pcs_gpu_arena();
    PcsGpuArenaDevice* dptr = nullptr;
    {
        std::lock_guard<std::mutex> lk(mgr.map_mu);
        auto it = mgr.devices.find(dev);
        if (it == mgr.devices.end()) return 0;
        dptr = &it->second;
    }
    std::lock_guard<std::mutex> dlk(dptr->mu);
    return dptr->cached_bytes;
}

void pcs_gpu_arena_flush_device(int dev) noexcept {
    auto& mgr = pcs_gpu_arena();
    PcsGpuArenaDevice* dptr = nullptr;
    {
        std::lock_guard<std::mutex> lk(mgr.map_mu);
        auto it = mgr.devices.find(dev);
        if (it == mgr.devices.end()) return;
        dptr = &it->second;
    }
    std::vector<PcsGpuArenaBlock> to_free;
    {
        std::lock_guard<std::mutex> dlk(dptr->mu);
        to_free.swap(dptr->free_blocks);
        dptr->cached_bytes = 0;
    }
    if (to_free.empty()) return;
    int prev = 0;
    const bool got_prev = (cudaGetDevice(&prev) == cudaSuccess);
    const bool switched = (!got_prev || prev != dev);
    if (switched && cudaSetDevice(dev) != cudaSuccess) {
        (void)cudaGetLastError();
        return;
    }
    for (const auto& blk : to_free) {
        if (blk.ptr != nullptr) {
            (void)cudaFree(blk.ptr);
        }
    }
    if (switched && got_prev) {
        (void)cudaSetDevice(prev);
    }
}

cudaError_t pcs_gpu_arena_alloc(void** out_ptr, size_t req_bytes, size_t& alloc_bytes_out, int& dev_out) noexcept {
    *out_ptr = nullptr;
    alloc_bytes_out = 0;
    dev_out = current_cuda_device_nothrow();
    if (req_bytes == 0) return cudaSuccess;
    const size_t aligned = (req_bytes + 255ULL) & ~size_t(255);
    if (is_gpu_arena_enabled()) {
        auto& dev_arena = pcs_gpu_arena().for_device(dev_out);
        std::lock_guard<std::mutex> lk(dev_arena.mu);
        const size_t max_slack = aligned + (aligned >> 2U) + (4ULL << 20);
        size_t best_idx = dev_arena.free_blocks.size();
        size_t best_bytes = SIZE_MAX;
        for (size_t i = 0; i < dev_arena.free_blocks.size(); ++i) {
            const size_t b = dev_arena.free_blocks[i].bytes;
            if (b >= aligned && b <= max_slack && b < best_bytes) {
                best_bytes = b;
                best_idx = i;
            }
        }
        if (best_idx < dev_arena.free_blocks.size()) {
            const auto blk = dev_arena.free_blocks[best_idx];
            dev_arena.free_blocks[best_idx] = dev_arena.free_blocks.back();
            dev_arena.free_blocks.pop_back();
            dev_arena.cached_bytes -= blk.bytes;
            *out_ptr = blk.ptr;
            alloc_bytes_out = blk.bytes;
            return cudaSuccess;
        }
    }
    cudaError_t err = cudaMalloc(out_ptr, aligned);
    if (err == cudaErrorMemoryAllocation) {
        (void)cudaGetLastError();
        pcs_gpu_arena_flush_device(dev_out);
        err = cudaMalloc(out_ptr, aligned);
        if (err == cudaErrorMemoryAllocation) {
            (void)cudaGetLastError();
            cuda_iop_release_device_scratch();
            cuda_pools_release_device_scratch();
            pcs_gpu_arena_flush_device(dev_out);
            err = cudaMalloc(out_ptr, aligned);
        }
    }
    if (err == cudaSuccess) {
        alloc_bytes_out = aligned;
    } else {
        (void)cudaGetLastError();
    }
    return err;
}

void pcs_gpu_arena_free(void* ptr, size_t alloc_bytes, int dev) noexcept {
    if (ptr == nullptr) return;
    if (is_gpu_arena_enabled() && alloc_bytes > 0) {
        auto& dev_arena = pcs_gpu_arena().for_device(dev);
        std::lock_guard<std::mutex> lk(dev_arena.mu);
        if (dev_arena.free_blocks.size() < 64) {
            dev_arena.free_blocks.push_back(PcsGpuArenaBlock{ptr, alloc_bytes});
            dev_arena.cached_bytes += alloc_bytes;
            return;
        }
    }
    int prev = 0;
    const bool got_prev = (cudaGetDevice(&prev) == cudaSuccess);
    const bool switched = (!got_prev || prev != dev);
    if (switched && cudaSetDevice(dev) != cudaSuccess) {
        (void)cudaGetLastError();
        (void)cudaFree(ptr);
        return;
    }
    (void)cudaFree(ptr);
    if (switched && got_prev) {
        (void)cudaSetDevice(prev);
    }
}

std::shared_ptr<void> make_gpu_buf_shared(void* raw_dev_ptr, size_t alloc_bytes, int dev) {
    return std::shared_ptr<void>(raw_dev_ptr, [alloc_bytes, dev](void* p) noexcept {
        if (p != nullptr) {
            pcs_gpu_arena_free(p, alloc_bytes, dev);
        }
    });
}

template <typename T>
struct DeviceBuf {
    T* ptr = nullptr;
    size_t alloc_bytes = 0;
    int device = 0;
    DeviceBuf() = default;
    explicit DeviceBuf(size_t count, const char* what) {
        if (count > 0) {
            void* raw = nullptr;
            check_cuda(pcs_gpu_arena_alloc(&raw, count * sizeof(T), alloc_bytes, device), what);
            ptr = static_cast<T*>(raw);
        }
    }
    DeviceBuf(const DeviceBuf&) = delete;
    DeviceBuf& operator=(const DeviceBuf&) = delete;
    DeviceBuf(DeviceBuf&& o) noexcept : ptr(o.ptr), alloc_bytes(o.alloc_bytes), device(o.device) {
        o.ptr = nullptr;
        o.alloc_bytes = 0;
    }
    DeviceBuf& operator=(DeviceBuf&& o) noexcept {
        if (this != &o) {
            reset();
            ptr = o.ptr;
            alloc_bytes = o.alloc_bytes;
            device = o.device;
            o.ptr = nullptr;
            o.alloc_bytes = 0;
        }
        return *this;
    }
    ~DeviceBuf() {
        reset();
    }
    T* get() const noexcept { return ptr; }
    T* release() noexcept {
        T* p = ptr;
        ptr = nullptr;
        alloc_bytes = 0;
        return p;
    }
    std::shared_ptr<void> release_shared() {
        T* p = ptr;
        const size_t b = alloc_bytes;
        const int d = device;
        ptr = nullptr;
        alloc_bytes = 0;
        return make_gpu_buf_shared(p, b, d);
    }
    void reset() noexcept {
        if (ptr != nullptr) {
            pcs_gpu_arena_free(ptr, alloc_bytes, device);
            ptr = nullptr;
            alloc_bytes = 0;
        }
    }
};

// Reusable 2 x 64 MiB double-buffered pinned host staging pool for peak PCIe Gen5 H2D/D2H bandwidth
// with <= 128 MiB host RAM overhead and zero per-call cudaHostAlloc latency.
bool same_cuda_stream(cudaStream_t a, cudaStream_t b, std::thread::id a_thread) noexcept {
    return a == b && ((a != nullptr && a != cudaStreamPerThread) || a_thread == std::this_thread::get_id());
}

struct PinnedStagingPool {
    static constexpr size_t kSlotBytes = detail::kCompactDecodeBytes;
    std::mutex mu;
    bool initialized = false;
    uint8_t* slots[2] = {nullptr, nullptr};
    cudaStream_t stream = nullptr;
    cudaEvent_t events[2] = {nullptr, nullptr};
    bool upload_pending[2] = {false, false};
    int upload_slot = 0;
    size_t upload_end = 0;
    cudaStream_t upload_stream = nullptr;
    std::thread::id upload_thread;

    void ensure_init() {
        if (initialized) return;
        try {
            for (int i = 0; i < 2; ++i) {
                check_cuda(cudaHostAlloc(&slots[i], kSlotBytes, cudaHostAllocDefault), "cudaHostAlloc pinned stage");
                check_cuda(cudaEventCreateWithFlags(&events[i], cudaEventDisableTiming), "cudaEventCreate stage");
            }
            // Preserve implicit ordering with legacy stream-0 kernels.
            check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamDefault), "cudaStreamCreate stage");
        } catch (...) {
            for (int i = 0; i < 2; ++i) {
                if (events[i]) (void)cudaEventDestroy(std::exchange(events[i], nullptr));
                if (slots[i]) (void)cudaFreeHost(std::exchange(slots[i], nullptr));
            }
            throw;
        }
        initialized = true;
    }

    void finish_upload(int slot, const char* what) {
        if (upload_pending[slot]) {
            const auto status = cudaEventQuery(events[slot]);
            check_cuda(status == cudaErrorNotReady ? cudaEventSynchronize(events[slot]) : status, what);
            upload_pending[slot] = false;
        }
        if (slot == upload_slot) upload_end = 0;
    }

    uint8_t* reserve_upload(size_t bytes, cudaStream_t target, const char* what) {
        // Consecutive small copies on one stream can share a slot. The last
        // event in that stream covers all the disjoint regions in the slot.
        if (upload_end != 0 && (bytes > kSlotBytes - upload_end ||
                               !same_cuda_stream(upload_stream, target, upload_thread))) {
            upload_slot ^= 1;
            upload_end = 0;
        }
        if (upload_end == 0) finish_upload(upload_slot, what);
        auto* ptr = slots[upload_slot] + upload_end;
        upload_end += bytes;
        upload_stream = target;
        upload_thread = std::this_thread::get_id();
        return ptr;
    }
};

PinnedStagingPool& pinned_stage_pool() {
    static auto* pools = new std::map<int, PinnedStagingPool>();
    static std::mutex mutex;
    int device = 0;
    check_cuda(cudaGetDevice(&device), "get staging device");
    std::lock_guard lock(mutex);
    return pools->try_emplace(device).first->second;
}

inline void parallel_host_memcpy(void* dst, const void* src, size_t bytes) noexcept {
    parallel_host_memcpy_omp(dst, src, bytes);
}

void h2d_fast_stream(void* d_dst, const void* h_src, size_t bytes, cudaStream_t stream, const char* what,
                     bool compact_staging = false) {
    if (bytes == 0) return;
    if (!compact_staging && bytes <= (4ULL << 20)) {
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
    const cudaStream_t eff_stream = (stream != nullptr || compact_staging) ? stream : pool.stream;
    try {
        auto* dst_b = static_cast<uint8_t*>(d_dst);
        const auto* src_b = static_cast<const uint8_t*>(h_src);
        unsigned used_slots = 0;
        for (size_t off = 0; off < bytes; off += PinnedStagingPool::kSlotBytes) {
            const size_t chunk = std::min(PinnedStagingPool::kSlotBytes, bytes - off);
            auto* pin = pool.reserve_upload(chunk, eff_stream, what);
            const int slot = pool.upload_slot;
            parallel_host_memcpy(pin, src_b + off, chunk);
            check_cuda(cudaMemcpyAsync(dst_b + off, pin, chunk, cudaMemcpyHostToDevice, eff_stream), what);
            check_cuda(cudaEventRecord(pool.events[slot], eff_stream), what);
            pool.upload_pending[slot] = true;
            used_slots |= 1U << slot;
        }
        if (!compact_staging) {
            for (int i = 0; i < 2; ++i) {
                if ((used_slots & (1U << i)) != 0) pool.finish_upload(i, what);
            }
        }
    } catch (...) {
        // A failed event or copy must not leave the shared pinned slots in flight.
        (void)cudaStreamSynchronize(eff_stream);
        throw;
    }
}

void h2d_fast(void* d_dst, const void* h_src, size_t bytes, const char* what) {
    h2d_fast_stream(d_dst, h_src, bytes, nullptr, what);
}

using FpCodec = CompactFpRowSource::Codec;

__device__ __forceinline__ uint64_t compact_i32_to_fp(int32_t value) {
    const int64_t wide = value;
    return wide < 0 ? GOLDILOCKS_P - static_cast<uint64_t>(-wide) : static_cast<uint64_t>(wide);
}

template <typename T, bool aligned>
__device__ __forceinline__ T load_compact_integer(const uint8_t* bytes, size_t i) {
    if constexpr (aligned) {
        return reinterpret_cast<const T*>(bytes)[i];
    } else {
        const uint8_t* p = bytes + static_cast<size_t>(i) * sizeof(T);
        uint32_t value = static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8);
        if constexpr (sizeof(T) == 4) {
            value |= (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
        }
        return static_cast<T>(value);
    }
}

template <FpCodec codec, bool aligned>
__global__ void unpack_compact_fp_kernel(const uint8_t* bytes, uint32_t count, Fp* out) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    if constexpr (codec == FpCodec::U8) {
        out[i].v = bytes[i];
    } else if constexpr (codec == FpCodec::U16) {
        out[i].v = load_compact_integer<uint16_t, aligned>(bytes, i);
    } else if constexpr (codec == FpCodec::U32) {
        out[i].v = load_compact_integer<uint32_t, aligned>(bytes, i);
    } else if constexpr (codec == FpCodec::I32_MOD_P) {
        out[i].v = compact_i32_to_fp(load_compact_integer<int32_t, aligned>(bytes, i));
    } else {
        const int32_t w = unpack_i24_3bytes(bytes + 3ULL * i);
        if constexpr (codec == FpCodec::PACKED_INT20_SIGNED) {
            out[i].v = compact_i32_to_fp(w);
        } else {
            const auto bias = static_cast<uint32_t>(w + (1 << 19));
            if constexpr (codec == FpCodec::PACKED_INT20_BIAS_LO16) {
                out[i].v = bias & 0xffffU;
            } else {
                out[i].v = bias >> 16;
            }
        }
    }
}

template <FpCodec codec, size_t alignment = 1>
void launch_unpack_compact_fp(const uint8_t* bytes, uint32_t count, Fp* out, cudaStream_t stream) {
    const unsigned blocks = (count + 255U) / 256U;
    if constexpr (alignment > 1) {
        if (reinterpret_cast<uintptr_t>(bytes) % alignment != 0) {
            unpack_compact_fp_kernel<codec, false><<<blocks, 256, 0, stream>>>(bytes, count, out);
            return;
        }
    }
    unpack_compact_fp_kernel<codec, true><<<blocks, 256, 0, stream>>>(bytes, count, out);
}

void launch_compact_decode(const uint8_t* bytes, uint32_t count, Fp* out,
                           FpCodec codec, cudaStream_t stream) {
    switch (codec) {
        case FpCodec::U8: launch_unpack_compact_fp<FpCodec::U8>(bytes, count, out, stream); break;
        case FpCodec::U16: launch_unpack_compact_fp<FpCodec::U16, 2>(bytes, count, out, stream); break;
        case FpCodec::U32: launch_unpack_compact_fp<FpCodec::U32, 4>(bytes, count, out, stream); break;
        case FpCodec::I32_MOD_P: launch_unpack_compact_fp<FpCodec::I32_MOD_P, 4>(bytes, count, out, stream); break;
        case FpCodec::PACKED_INT20_SIGNED:
            launch_unpack_compact_fp<FpCodec::PACKED_INT20_SIGNED>(bytes, count, out, stream); break;
        case FpCodec::PACKED_INT20_BIAS_LO16:
            launch_unpack_compact_fp<FpCodec::PACKED_INT20_BIAS_LO16>(bytes, count, out, stream); break;
        case FpCodec::PACKED_INT20_BIAS_HI4:
            launch_unpack_compact_fp<FpCodec::PACKED_INT20_BIAS_HI4>(bytes, count, out, stream); break;
        case FpCodec::FP64:
        case FpCodec::IMPLICIT_ZERO: throw std::logic_error("Invalid compact CUDA decode codec");
    }
    check_cuda(cudaGetLastError(), "unpack_compact_fp_kernel");
}

struct CompactSegmentDesc {
    const uint8_t* bytes;
    size_t offset;
    size_t count;
    uint32_t end_block;
    FpCodec codec;
};

static_assert(sizeof(CompactSegmentDesc) == detail::kCompactDescriptorBytes);
constexpr size_t kInlineCompactSegments = detail::kInlineCompactSegments;
struct InlineCompactSegments {
    CompactSegmentDesc segments[kInlineCompactSegments];
};

__device__ __forceinline__ uint64_t decode_compact_value(
        const uint8_t* bytes, size_t i, FpCodec codec) {
    const auto aligned = reinterpret_cast<uintptr_t>(bytes);
    switch (codec) {
        case FpCodec::FP64:
            if ((aligned & 7U) == 0) return reinterpret_cast<const Fp*>(bytes)[i].v;
            return static_cast<uint64_t>(load_compact_integer<uint32_t, false>(bytes, 2 * i)) |
                   (static_cast<uint64_t>(load_compact_integer<uint32_t, false>(bytes, 2 * i + 1)) << 32);
        case FpCodec::U8: return bytes[i];
        case FpCodec::U16:
            return (aligned & 1U) == 0 ? load_compact_integer<uint16_t, true>(bytes, i)
                                       : load_compact_integer<uint16_t, false>(bytes, i);
        case FpCodec::U32:
        case FpCodec::I32_MOD_P: {
            const uint32_t v = (aligned & 3U) == 0 ? load_compact_integer<uint32_t, true>(bytes, i)
                                                  : load_compact_integer<uint32_t, false>(bytes, i);
            return codec == FpCodec::U32 ? v : compact_i32_to_fp(static_cast<int32_t>(v));
        }
        case FpCodec::PACKED_INT20_SIGNED:
        case FpCodec::PACKED_INT20_BIAS_LO16:
        case FpCodec::PACKED_INT20_BIAS_HI4: {
            const int32_t w = unpack_i24_3bytes(bytes + 3 * i);
            if (codec == FpCodec::PACKED_INT20_SIGNED) return compact_i32_to_fp(w);
            const auto bias = static_cast<uint32_t>(w + (1 << 19));
            return codec == FpCodec::PACKED_INT20_BIAS_LO16 ? bias & 0xffffU : bias >> 16;
        }
        case FpCodec::IMPLICIT_ZERO: return 0;
    }
    return 0;
}

__device__ __forceinline__ void decode_compact_segments(
        const CompactSegmentDesc* segments, uint32_t num_segments, Fp* out) {
    // All lanes in a block use the same descriptor, including at zero gaps.
    uint32_t lo = 0, hi = num_segments;
    while (lo < hi) {
        const uint32_t mid = lo + (hi - lo) / 2U;
        if (blockIdx.x < segments[mid].end_block) hi = mid;
        else lo = mid + 1U;
    }
    const auto& seg = segments[lo];
    const uint32_t first_block = lo == 0 ? 0 : segments[lo - 1].end_block;
    const size_t i = static_cast<size_t>(blockIdx.x - first_block) * blockDim.x + threadIdx.x;
    if (i < seg.count) out[seg.offset + i].v = decode_compact_value(seg.bytes, i, seg.codec);
}

__global__ void unpack_inline_compact_segments_kernel(
        const __grid_constant__ InlineCompactSegments segments, uint32_t num_segments, Fp* out) {
    decode_compact_segments(segments.segments, num_segments, out);
}

__global__ void unpack_compact_segments_kernel(
        const CompactSegmentDesc* segments, uint32_t num_segments, Fp* out) {
    decode_compact_segments(segments, num_segments, out);
}

class CompactFpUpload {
public:
    explicit CompactFpUpload(bool reusable = false) : reusable_(reusable) {}

    void copy(const CompactFpRowSource& compact, Fp* dst, size_t first, size_t count,
              cudaStream_t stream, const char* what) {
        if (count == 0) return;
        auto read = compact.lock_device_segments_in_range(first, count);
        copy(read, compact.m_rows() * compact.k_data(), dst, first, count, stream, what);
    }

    void copy(CompactFpRowSource::DeviceRead& read, size_t total, Fp* dst, size_t first, size_t count,
              cudaStream_t stream, const char* what) {
        try {
            copy_segments(read, total, dst, first, count, stream, what);
            if (scratch_used_) {
                check_cuda(cudaEventRecord(scratch_done_, stream), "record compact scratch use");
                last_stream_ = stream;
                last_thread_ = std::this_thread::get_id();
                in_flight_ = true;
            }
        } catch (...) {
            if (in_flight_) {
                (void)cudaEventSynchronize(scratch_done_);
                in_flight_ = false;
            }
            (void)cudaStreamSynchronize(stream);
            scratch_used_ = false;
            throw;
        }
        scratch_used_ = false;
    }

    void release_scratch(bool idle_only = false) noexcept {
        if (in_flight_) {
            if (idle_only && cudaEventQuery(scratch_done_) != cudaSuccess) return;
            if (!idle_only) (void)cudaEventSynchronize(scratch_done_);
            in_flight_ = false;
        }
        encoded_.reset();
        encoded_bytes_ = 0;
        descriptors_.reset();
        descriptor_capacity_ = 0;
    }

private:
    void sync_scratch_for_replace(cudaStream_t stream) {
        if (in_flight_) {
            check_cuda(cudaEventSynchronize(scratch_done_), "sync compact scratch event before replace");
            in_flight_ = false;
        }
        check_cuda(cudaStreamSynchronize(stream), "sync compact stream before replace");
    }

    void use_scratch(cudaStream_t stream) {
        if (!reusable_ || scratch_used_) return;
        if (scratch_done_ == nullptr) {
            check_cuda(cudaEventCreateWithFlags(&scratch_done_, cudaEventDisableTiming), "create compact scratch event");
        }
        if (in_flight_ && !same_cuda_stream(last_stream_, stream, last_thread_)) {
            check_cuda(cudaStreamWaitEvent(stream, scratch_done_, 0), "wait for compact scratch");
        }
        scratch_used_ = true;
    }

    void copy_segments(CompactFpRowSource::DeviceRead& read, size_t total, Fp* dst, size_t first, size_t count,
                       cudaStream_t stream, const char* what) {
        const auto segments = read.segments();
        if (std::any_of(segments.begin(), segments.end(), [](const auto& seg) { return seg.device_bytes; })) {
            read.mark_cuda_work();
        }
        const bool spans_segments = segments.size() > 1 ||
            (!segments.empty() && (segments.front().offset > first ||
                                   segments.front().offset + segments.front().count < first + count));
        if (spans_segments && std::all_of(segments.begin(), segments.end(), [](const auto& seg) {
                return seg.device_bytes || seg.codec == FpCodec::IMPLICIT_ZERO;
            }) && copy_resident_segments(segments, dst, first, count, stream)) return;

        auto zero = [&](size_t off, size_t len) {
            if (len != 0) check_cuda(cudaMemsetAsync(dst + off, 0, len * sizeof(Fp), stream), what);
        };
        size_t filled = 0;
        for (const auto& segment : segments) {
            const size_t offset = std::max(first, segment.offset);
            const size_t len = std::min(first + count, segment.offset + segment.count) - offset;
            const size_t dst_off = offset - first;
            zero(filled, dst_off - filled);
            if (segment.codec == FpCodec::IMPLICIT_ZERO) {
                zero(dst_off, len);
            } else {
                const size_t width = CompactFpRowSource::bytes_per_element(segment.codec);
                const auto* device = static_cast<const uint8_t*>(segment.device_bytes);
                const auto* src = (device ? device : segment.bytes.data()) + (offset - segment.offset) * width;
                Fp* out = dst + dst_off;
                if (segment.codec == FpCodec::FP64) {
                    if (!device) {
                        h2d_fast_stream(out, src, len * sizeof(Fp), stream, what, true);
                    } else if (static_cast<const void*>(out) != src) {
                        check_cuda(cudaMemcpyAsync(out, src, len * sizeof(Fp), cudaMemcpyDeviceToDevice, stream), what);
                    }
                } else {
                    if (!device) {
                        use_scratch(stream);
                        const size_t bytes = std::min(PinnedStagingPool::kSlotBytes / 4, total) * 4;
                        if (encoded_bytes_ < bytes) {
                            if (encoded_.get() != nullptr) {
                                sync_scratch_for_replace(stream);
                                encoded_.reset();
                                encoded_bytes_ = 0;
                            }
                            encoded_ = DeviceBuf<uint8_t>(bytes, "malloc compact Fp staging");
                            encoded_bytes_ = bytes;
                        }
                    }
                    const size_t step = device ? (size_t{1} << 30) : encoded_bytes_ / width;
                    for (size_t off = 0; off < len; off += step) {
                        const auto n = static_cast<uint32_t>(std::min(step, len - off));
                        const auto* bytes = src + off * width;
                        if (!device) {
                            h2d_fast_stream(encoded_.get(), bytes, n * width, stream, what, true);
                            bytes = encoded_.get();
                        }
                        launch_compact_decode(bytes, n, out + off, segment.codec, stream);
                    }
                }
            }
            filled = dst_off + len;
        }
        zero(filled, count - filled);
    }

    bool copy_resident_segments(std::span<const CompactFpRowSource::Segment> segments, Fp* dst,
                                size_t first, size_t count, cudaStream_t stream) {
        // Keep small descriptors in per-launch parameter memory. Oversized
        // tables use the uploader's device scratch on the same stream.
        constexpr size_t kBlock = 256;
        if (count / kBlock + 2 * segments.size() + 2 > INT32_MAX) return false;
        host_descriptors_.clear();
        uint32_t blocks = 0;
        auto append = [&](const uint8_t* bytes, size_t off, size_t len, FpCodec codec) {
            if (len == 0) return;
            blocks += static_cast<uint32_t>((len + kBlock - 1) / kBlock);
            host_descriptors_.push_back({bytes, off, len, blocks, codec});
        };
        size_t filled = 0;
        for (const auto& seg : segments) {
            const size_t offset = std::max(first, seg.offset);
            const size_t len = std::min(first + count, seg.offset + seg.count) - offset;
            const size_t dst_off = offset - first;
            append(nullptr, filled, dst_off - filled, FpCodec::IMPLICIT_ZERO);
            const auto* bytes = static_cast<const uint8_t*>(seg.device_bytes);
            if (bytes) bytes += (offset - seg.offset) * CompactFpRowSource::bytes_per_element(seg.codec);
            append(bytes, dst_off, len, seg.codec);
            filled = dst_off + len;
        }
        append(nullptr, filled, count - filled, FpCodec::IMPLICIT_ZERO);
        const auto n = static_cast<uint32_t>(host_descriptors_.size());
        if (n <= kInlineCompactSegments) {
            InlineCompactSegments params{};
            std::copy(host_descriptors_.begin(), host_descriptors_.end(), params.segments);
            unpack_inline_compact_segments_kernel<<<blocks, kBlock, 0, stream>>>(params, n, dst);
        } else {
            use_scratch(stream);
            if (n > descriptor_capacity_) {
                if (descriptors_.get() != nullptr) {
                    sync_scratch_for_replace(stream);
                    descriptors_.reset();
                    descriptor_capacity_ = 0;
                }
                descriptors_ = DeviceBuf<CompactSegmentDesc>(n, "malloc compact segment descriptors");
                descriptor_capacity_ = n;
            }
            h2d_fast_stream(descriptors_.get(), host_descriptors_.data(), n * sizeof(CompactSegmentDesc), stream,
                            "upload compact segment descriptors", true);
            unpack_compact_segments_kernel<<<blocks, kBlock, 0, stream>>>(descriptors_.get(), n, dst);
        }
        check_cuda(cudaGetLastError(), "unpack compact segments");
        return true;
    }

    DeviceBuf<uint8_t> encoded_;
    size_t encoded_bytes_ = 0;
    std::vector<CompactSegmentDesc> host_descriptors_;
    DeviceBuf<CompactSegmentDesc> descriptors_;
    size_t descriptor_capacity_ = 0;
    bool reusable_;
    bool scratch_used_ = false;
    bool in_flight_ = false;
    cudaEvent_t scratch_done_ = nullptr;
    cudaStream_t last_stream_ = nullptr;
    std::thread::id last_thread_;
};

struct CompactDecodeCache {
    std::mutex mutex;
    std::map<int, CompactFpUpload> uploads;
};

CompactDecodeCache& compact_decode_cache() {
    static auto* cache = new CompactDecodeCache();
    return *cache;
}

thread_local uint32_t g_compact_decode_lock_depth = 0U;

struct ScopedCompactDecodeLockDepth {
    ScopedCompactDecodeLockDepth() noexcept { ++g_compact_decode_lock_depth; }
    ~ScopedCompactDecodeLockDepth() noexcept { --g_compact_decode_lock_depth; }
    ScopedCompactDecodeLockDepth(const ScopedCompactDecodeLockDepth&) = delete;
    ScopedCompactDecodeLockDepth& operator=(const ScopedCompactDecodeLockDepth&) = delete;
};

void release_compact_decode_scratch(bool idle_only) noexcept {
    if (g_compact_decode_lock_depth > 0U) return;
    int device = 0;
    if (cudaGetDevice(&device) != cudaSuccess) return;
    auto& cache = compact_decode_cache();
    std::unique_lock<std::mutex> lock(cache.mutex, std::defer_lock);
    if (idle_only) {
        if (!lock.try_lock()) return;
    } else {
        lock.lock();
    }
    ScopedCompactDecodeLockDepth lock_depth_guard;
    const auto entry = cache.uploads.find(device);
    if (entry != cache.uploads.end()) entry->second.release_scratch(idle_only);
}

// The caller orders copies and consumers with its existing stream events.
// Each instance uses a single stream for encoded staging throughout a sweep.
template <typename T>
class RowTileUpload {
public:
    RowTileUpload(std::span<const T> dense, size_t rows, size_t stride,
                  const CompactFpRowSource* compact)
        : dense_(dense), stride_(stride), compact_(compact) {
        if (compact_) {
            ARCHZKP_CHECK((std::is_same_v<T, Fp>) && compact_->m_rows() == rows &&
                          compact_->k_data() == stride);
        } else {
            ARCHZKP_CHECK(dense_.size() == rows * stride);
        }
    }

    void copy(T* dst, size_t first_row, size_t rows, cudaStream_t stream, const char* what) {
        const size_t first = first_row * stride_;
        const size_t count = rows * stride_;
        if (count == 0) return;
        if constexpr (std::is_same_v<T, Fp>) {
            if (compact_) {
                compact_upload_.copy(*compact_, dst, first, count, stream, what);
                return;
            }
        }
        h2d_fast_stream(dst, dense_.data() + first, count * sizeof(T), stream, what);
    }

    void release_scratch() noexcept { compact_upload_.release_scratch(); }

private:
    std::span<const T> dense_;
    size_t stride_;
    const CompactFpRowSource* compact_;
    CompactFpUpload compact_upload_;
};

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
        pool.finish_upload(cur, what);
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

// Double-buffered pinned D2H + OpenMP scatter of a coset-slice leaf buffer (`k_msg * gc_cnt` digests)
// directly into `host_leaves_base[q * rate_inv + c0 + gc]` with zero extra host allocation.
void d2h_scatter_leaf_slice_fast(Digest256* host_leaves_base,
                                 const uint8_t* d_leaf_slice,
                                 uint64_t k_msg,
                                 uint32_t rate_inv,
                                 uint32_t c0,
                                 uint32_t gc_cnt,
                                 const char* what) {
    if (k_msg == 0ULL || gc_cnt == 0U) return;
    const uint64_t total_leaves = k_msg * static_cast<uint64_t>(gc_cnt);
    const size_t total_bytes = static_cast<size_t>(total_leaves) * sizeof(Digest256);
    if (total_bytes <= (4ULL << 20)) {
        std::vector<Digest256> h_tmp(static_cast<size_t>(total_leaves));
        check_cuda(cudaMemcpy(h_tmp.data(), d_leaf_slice, total_bytes, cudaMemcpyDeviceToHost), what);
        parallel_scatter_leaf_slice_omp(host_leaves_base, h_tmp.data(), 0ULL, k_msg, rate_inv, c0, gc_cnt);
        return;
    }
    auto& pool = pinned_stage_pool();
    std::lock_guard<std::mutex> lk(pool.mu);
    pool.ensure_init();
    constexpr uint64_t kSlotLeaves = PinnedStagingPool::kSlotBytes / sizeof(Digest256);
    const uint64_t q_per_slot = std::max<uint64_t>(1ULL, kSlotLeaves / static_cast<uint64_t>(gc_cnt));
    ARCHZKP_CHECK(q_per_slot * static_cast<uint64_t>(gc_cnt) * sizeof(Digest256) <= PinnedStagingPool::kSlotBytes);

    uint64_t pending_q0[2] = {0ULL, 0ULL};
    uint64_t pending_qcnt[2] = {0ULL, 0ULL};
    bool slot_pending[2] = {false, false};
    int cur = 0;
    for (uint64_t q0 = 0ULL; q0 < k_msg; q0 += q_per_slot) {
        const uint64_t q_cnt = std::min<uint64_t>(q_per_slot, k_msg - q0);
        const size_t chunk_bytes = static_cast<size_t>(q_cnt * static_cast<uint64_t>(gc_cnt)) * sizeof(Digest256);
        const size_t src_off = static_cast<size_t>(q0 * static_cast<uint64_t>(gc_cnt)) * sizeof(Digest256);
        if (slot_pending[cur]) {
            check_cuda(cudaEventSynchronize(pool.events[cur]), what);
            parallel_scatter_leaf_slice_omp(
                host_leaves_base, reinterpret_cast<const Digest256*>(pool.slots[cur]),
                pending_q0[cur], pending_qcnt[cur], rate_inv, c0, gc_cnt);
            slot_pending[cur] = false;
        }
        pool.finish_upload(cur, what);
        check_cuda(cudaMemcpyAsync(pool.slots[cur], d_leaf_slice + src_off, chunk_bytes,
                                   cudaMemcpyDeviceToHost, pool.stream),
                   what);
        check_cuda(cudaEventRecord(pool.events[cur], pool.stream), what);
        pending_q0[cur] = q0;
        pending_qcnt[cur] = q_cnt;
        slot_pending[cur] = true;
        cur ^= 1;
    }
    for (int i = 0; i < 2; ++i) {
        const int s = cur ^ i;
        if (slot_pending[s]) {
            check_cuda(cudaEventSynchronize(pool.events[s]), what);
            parallel_scatter_leaf_slice_omp(
                host_leaves_base, reinterpret_cast<const Digest256*>(pool.slots[s]),
                pending_q0[s], pending_qcnt[s], rate_inv, c0, gc_cnt);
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

struct CompactCombineRowDesc {
    const uint8_t* bytes;
    ExtField w;
    FpCodec codec;
};

struct CompactCombineDualRowDesc {
    const uint8_t* bytes;
    ExtField w0;
    ExtField w1;
    FpCodec codec;
};

template <bool kOverwrite>
__global__ __launch_bounds__(256)
void combine_compact_full_rows_fp_kernel(const CompactCombineRowDesc* __restrict__ d_rows,
                                         uint32_t num_rows,
                                         size_t k_data,
                                         ExtField* __restrict__ accum_out) {
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t c = tid; c < k_data; c += stride) {
        detail::WideAcc a0{}, a1{}, a2{};
        for (uint32_t i = 0U; i < num_rows; ++i) {
            const CompactCombineRowDesc rd = d_rows[i];
            const uint64_t v = decode_compact_value(rd.bytes, c, rd.codec);
            a0.add_mul(rd.w.c0.v, v);
            a1.add_mul(rd.w.c1.v, v);
            a2.add_mul(rd.w.c2.v, v);
        }
        const ExtField sum(Fp::from_raw_unchecked(a0.reduce_raw()),
                           Fp::from_raw_unchecked(a1.reduce_raw()),
                           Fp::from_raw_unchecked(a2.reduce_raw()));
        if constexpr (kOverwrite) {
            accum_out[c] = sum;
        } else {
            accum_out[c] += sum;
        }
    }
}

template <bool kOverwrite>
__global__ __launch_bounds__(256)
void combine_compact_full_rows_fp_dual_kernel(const CompactCombineDualRowDesc* __restrict__ d_rows,
                                              uint32_t num_rows,
                                              size_t k_data,
                                              ExtField* __restrict__ accum_out0,
                                              ExtField* __restrict__ accum_out1) {
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t c = tid; c < k_data; c += stride) {
        detail::WideAcc a0{}, a1{}, a2{};
        detail::WideAcc b0{}, b1{}, b2{};
        for (uint32_t i = 0U; i < num_rows; ++i) {
            const CompactCombineDualRowDesc rd = d_rows[i];
            const uint64_t v = decode_compact_value(rd.bytes, c, rd.codec);
            a0.add_mul(rd.w0.c0.v, v);
            a1.add_mul(rd.w0.c1.v, v);
            a2.add_mul(rd.w0.c2.v, v);
            b0.add_mul(rd.w1.c0.v, v);
            b1.add_mul(rd.w1.c1.v, v);
            b2.add_mul(rd.w1.c2.v, v);
        }
        const ExtField s0(Fp::from_raw_unchecked(a0.reduce_raw()),
                          Fp::from_raw_unchecked(a1.reduce_raw()),
                          Fp::from_raw_unchecked(a2.reduce_raw()));
        const ExtField s1(Fp::from_raw_unchecked(b0.reduce_raw()),
                          Fp::from_raw_unchecked(b1.reduce_raw()),
                          Fp::from_raw_unchecked(b2.reduce_raw()));
        if constexpr (kOverwrite) {
            accum_out0[c] = s0;
            accum_out1[c] = s1;
        } else {
            accum_out0[c] += s0;
            accum_out1[c] += s1;
        }
    }
}

__global__ __launch_bounds__(256)
void combine_compact_slice_fp_kernel(const uint8_t* __restrict__ bytes,
                                     size_t col_start,
                                     size_t col_len,
                                     ExtField w,
                                     FpCodec codec,
                                     ExtField* __restrict__ accum_out) {
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = tid; i < col_len; i += stride) {
        const uint64_t v = decode_compact_value(bytes, i, codec);
        const Fp fv = Fp::from_raw_unchecked(v);
        accum_out[col_start + i] += w * fv;
    }
}

__global__ __launch_bounds__(256)
void combine_compact_slice_fp_dual_kernel(const uint8_t* __restrict__ bytes,
                                          size_t col_start,
                                          size_t col_len,
                                          ExtField w0,
                                          ExtField w1,
                                          FpCodec codec,
                                          ExtField* __restrict__ accum_out0,
                                          ExtField* __restrict__ accum_out1) {
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = tid; i < col_len; i += stride) {
        const uint64_t v = decode_compact_value(bytes, i, codec);
        const Fp fv = Fp::from_raw_unchecked(v);
        accum_out0[col_start + i] += w0 * fv;
        accum_out1[col_start + i] += w1 * fv;
    }
}

__global__ __launch_bounds__(256)
void combine_compact_strided_rows_fp_kernel(const uint8_t* __restrict__ bytes,
                                            size_t num_rows,
                                            size_t k_data,
                                            size_t elem_width,
                                            const ExtField* __restrict__ w_chunk,
                                            FpCodec codec,
                                            ExtField* __restrict__ accum_out) {
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    const size_t row_bytes = k_data * elem_width;
    for (size_t c = tid; c < k_data; c += stride) {
        detail::WideAcc a0{}, a1{}, a2{};
        for (size_t r = 0; r < num_rows; ++r) {
            const uint64_t v = decode_compact_value(bytes + r * row_bytes, c, codec);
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
}

__global__ __launch_bounds__(256)
void combine_compact_strided_rows_fp_dual_kernel(const uint8_t* __restrict__ bytes,
                                                 size_t num_rows,
                                                 size_t k_data,
                                                 size_t elem_width,
                                                 const ExtField* __restrict__ w0_chunk,
                                                 const ExtField* __restrict__ w1_chunk,
                                                 FpCodec codec,
                                                 ExtField* __restrict__ accum_out0,
                                                 ExtField* __restrict__ accum_out1) {
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    const size_t row_bytes = k_data * elem_width;
    for (size_t c = tid; c < k_data; c += stride) {
        detail::WideAcc a0{}, a1{}, a2{};
        detail::WideAcc b0{}, b1{}, b2{};
        for (size_t r = 0; r < num_rows; ++r) {
            const uint64_t v = decode_compact_value(bytes + r * row_bytes, c, codec);
            const ExtField w0 = w0_chunk[r];
            const ExtField w1 = w1_chunk[r];
            a0.add_mul(w0.c0.v, v);
            a1.add_mul(w0.c1.v, v);
            a2.add_mul(w0.c2.v, v);
            b0.add_mul(w1.c0.v, v);
            b1.add_mul(w1.c1.v, v);
            b2.add_mul(w1.c2.v, v);
        }
        ExtField acc0 = accum_out0[c];
        acc0.c0 += Fp::from_raw_unchecked(a0.reduce_raw());
        acc0.c1 += Fp::from_raw_unchecked(a1.reduce_raw());
        acc0.c2 += Fp::from_raw_unchecked(a2.reduce_raw());
        accum_out0[c] = acc0;
        ExtField acc1 = accum_out1[c];
        acc1.c0 += Fp::from_raw_unchecked(b0.reduce_raw());
        acc1.c1 += Fp::from_raw_unchecked(b1.reduce_raw());
        acc1.c2 += Fp::from_raw_unchecked(b2.reduce_raw());
        accum_out1[c] = acc1;
    }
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
                                              Fp* __restrict__ out_chunk,
                                              uint32_t q_src,
                                              const uint32_t* src_columns) {
    // 1 block per (k, r) pair? Better: 1 warp per (k, r) or 1 thread per (k, r) when num_tiles <= 2048!
    // Wait: chunk_rows * q <= 16 * 214 = 3424 pairs; with 64 threads per block reducing num_tiles, 3424 blocks saturate 132 SMs!
    const uint32_t pair_idx = blockIdx.x;
    const uint32_t r = pair_idx / q;
    const uint32_t k = pair_idx - r * q;
    if (r >= chunk_rows) return;
    const uint32_t k_src = src_columns ? src_columns[k] : k;
    const uint32_t stride = src_columns ? q_src : q;

    Fp acc = Fp::zero();
    for (uint32_t t = threadIdx.x; t < num_tiles; t += blockDim.x) {
        acc += partials[(static_cast<uint64_t>(r) * num_tiles + t) * stride + k_src];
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

// Called by exactly 256 threads. Only thread 0 uses the block sum.
__device__ __forceinline__ ExtField setup_block_sum(ExtField value, uint64_t* warp_sums) {
    const unsigned lane = threadIdx.x & 31U;
    const unsigned warp = threadIdx.x >> 5;
    value = dev_warp_reduce_ext(value);
    if (lane == 0) {
        warp_sums[3 * warp] = value.c0.v;
        warp_sums[3 * warp + 1] = value.c1.v;
        warp_sums[3 * warp + 2] = value.c2.v;
    }
    __syncthreads();
    if (warp == 0) {
        value = lane < 8 ? ExtField(Fp::from_raw_unchecked(warp_sums[3 * lane]),
                                    Fp::from_raw_unchecked(warp_sums[3 * lane + 1]),
                                    Fp::from_raw_unchecked(warp_sums[3 * lane + 2])) : ExtField::zero();
        value = dev_warp_reduce_ext(value);
    }
    return value;
}

__global__ void setup_weight_limbs_kernel(const uint8_t* packed, size_t start, uint32_t count,
                                          const ExtField* eq_lo, uint32_t log_lo,
                                          const ExtField* eq_mid, uint32_t log_mid,
                                          const ExtField* eq_hi, ExtField* partials, unsigned* invalid) {
    const uint32_t tile = blockIdx.x * 256U;
    const uint32_t i = tile + threadIdx.x;
    const size_t idx = start + i;
    const int32_t w = i < count ? unpack_i24_3bytes(packed + 3ULL * static_cast<size_t>(i)) : 0;
    // The three codecs view the same immutable bytes.
    const uint32_t biased = static_cast<uint32_t>(w + (1 << 19));
    const uint32_t lo = biased & 0xffffU;
    const uint32_t hi = biased >> 16U;
    const bool bad = i < count && (hi >= 16U || biased != lo + 65536U * hi);
    if (__syncthreads_or(bad) && threadIdx.x == 0) atomicOr(invalid, 1U);

    const ExtField eq = i < count ? eq_lo[idx & ((1U << log_lo) - 1U)] : ExtField::zero();
    __shared__ uint64_t w_sums[24], lo_sums[24], hi_sums[24];
    const ExtField w_sum = setup_block_sum(eq * Fp::from_raw_unchecked(compact_i32_to_fp(w)), w_sums);
    const ExtField lo_sum = setup_block_sum(eq * Fp::from_raw_unchecked(lo), lo_sums);
    const ExtField hi_sum = setup_block_sum(eq * Fp::from_raw_unchecked(hi), hi_sums);
    if (threadIdx.x == 0) {
        const size_t high = (start + tile) >> log_lo;
        const ExtField factor = eq_mid[high & ((1U << log_mid) - 1U)] * eq_hi[high >> log_mid];
        partials[3 * blockIdx.x] = factor * w_sum;
        partials[3 * blockIdx.x + 1] = factor * lo_sum;
        partials[3 * blockIdx.x + 2] = factor * hi_sum;
    }
}

__global__ void setup_weight_limbs_reduce_kernel(const ExtField* partials, uint32_t count, ExtField* evals) {
    ExtField sum = ExtField::zero();
    for (uint32_t i = threadIdx.x; i < count; i += blockDim.x) {
        sum += partials[3ULL * static_cast<size_t>(i) + blockIdx.x];
    }
    __shared__ uint64_t warp_sums[24];
    sum = setup_block_sum(sum, warp_sums);
    if (threadIdx.x == 0) evals[blockIdx.x] += sum;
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

template <typename T, bool kZeroPadTail = true>
__global__ void unpack_data_and_zero_pad_kernel(const T* __restrict__ d_data_packed,
                                                T* __restrict__ d_coeffs,
                                                uint64_t chunk_rows,
                                                uint64_t k_data,
                                                uint64_t b_tail,
                                                uint64_t k_msg) {
    const uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    if constexpr (!kZeroPadTail) {
        const uint64_t total = chunk_rows * k_data;
        for (uint64_t idx = tid; idx < total; idx += stride) {
            const uint64_t r = idx / k_data;
            const uint64_t c = idx - r * k_data;
            d_coeffs[r * k_msg + c] = d_data_packed[idx];
        }
    } else {
        const uint64_t total = chunk_rows * k_msg;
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
}

// Protocol V3 Coset-Folded Tail Blinding helpers:
// Save unmodified data prefix A_r[0..b_tail) (zero-filled for j >= k_data) so coset c
// folds P_r(X) = A_r(X) + X^{k_msg} R_r(X) via coeff[j] = A_r[j] + omega_{rate_inv}^c * R_r[j].
template <typename T>
__global__ void save_base_prefix_kernel(const T* __restrict__ d_data_packed,
                                        T* __restrict__ d_base_prefix,
                                        uint64_t num_rows,
                                        uint64_t k_data,
                                        uint64_t b_tail) {
    const uint64_t total = num_rows * b_tail;
    const uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t idx = tid; idx < total; idx += stride) {
        const uint64_t r = idx / b_tail;
        const uint64_t j = idx - r * b_tail;
        d_base_prefix[idx] = (j < k_data) ? d_data_packed[r * k_data + j] : T::zero();
    }
}

template <typename T>
__global__ void fold_tail_into_coeffs_kernel(const T* __restrict__ d_base_prefix,
                                             const T* __restrict__ d_tail,
                                             T* __restrict__ d_coeffs,
                                             uint64_t num_rows,
                                             uint64_t b_tail,
                                             uint64_t k_msg,
                                             Fp coset_shift) {
    const uint64_t total = num_rows * b_tail;
    const uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t idx = tid; idx < total; idx += stride) {
        const uint64_t r = idx / b_tail;
        const uint64_t j = idx - r * b_tail;
        d_coeffs[r * k_msg + j] = d_base_prefix[idx] + d_tail[idx] * coset_shift;
    }
}

__global__ __launch_bounds__(256) void fold_tail_into_pretransposed_coeffs_kernel(
    const Fp* __restrict__ d_base_prefix,
    const Fp* __restrict__ d_tail,
    Fp* __restrict__ d_coeffs_packed,
    uint64_t num_rows,
    uint64_t b_tail,
    uint64_t packed_stride,
    uint64_t active_rows,
    uint32_t log_n2,
    Fp coset_shift) {
    const uint64_t total = num_rows * b_tail;
    const uint64_t n2_mask = (1ULL << log_n2) - 1ULL;
    const uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t idx = tid; idx < total; idx += stride) {
        const uint64_t r = idx / b_tail;
        const uint64_t j = idx - r * b_tail;
        const uint64_t col = j & n2_mask;
        const uint64_t row_in_n1 = j >> log_n2;
        d_coeffs_packed[r * packed_stride + col * active_rows + row_in_n1] =
            d_base_prefix[idx] + d_tail[idx] * coset_shift;
    }
}

// Fused 32x32 SMEM-tiled direct decode + pretranspose from device-resident CompactFpRowSource segments
// into ntt.cu pretransposed layout d_packed[r * packed_stride + col * active_rows + row_in_n1],
// simultaneously saving [0..b_tail) into d_base_prefix (eliminates d_in_stage + 139 GiB HBM3 traffic!).
__global__ __launch_bounds__(256) void pack_resident_compact_fp_rs_kernel(
    const CompactSegmentDesc* __restrict__ segs,
    uint32_t num_segs,
    uint64_t row_start,
    uint64_t cr,
    uint64_t k_data,
    uint64_t b_tail,
    uint64_t packed_stride,
    uint64_t active_rows,
    uint32_t log_n2,
    Fp* __restrict__ d_packed,
    Fp* __restrict__ d_base_prefix) {
    __shared__ Fp s_tile[32][33];

    const uint64_t n2 = 1ULL << log_n2;
    const uint64_t tiles_x = (n2 + 31ULL) >> 5U;
    const uint64_t tiles_y = (active_rows + 31ULL) >> 5U;
    const uint64_t tiles_per_row = tiles_x * tiles_y;
    const uint64_t total_tiles = cr * tiles_per_row;

    auto find_seg = [&](uint64_t pos) -> uint32_t {
        uint32_t lo = 0U;
        uint32_t hi = num_segs;
        while (lo + 1U < hi) {
            const uint32_t mid = lo + ((hi - lo) >> 1U);
            if (static_cast<uint64_t>(segs[mid].offset) <= pos) lo = mid;
            else hi = mid;
        }
        return lo;
    };

    for (uint64_t tile = static_cast<uint64_t>(blockIdx.x); tile < total_tiles; tile += gridDim.x) {
        const uint64_t r = tile / tiles_per_row;
        const uint64_t rem = tile - r * tiles_per_row;
        const uint64_t ty = rem / tiles_x;
        const uint64_t tx = rem - ty * tiles_x;
        const uint64_t row_base_g = (row_start + r) * k_data;
        const uint64_t x_in = (tx << 5U) + threadIdx.x;
        const uint64_t y_in_base = (ty << 5U) + threadIdx.y;

        #pragma unroll
        for (uint32_t off = 0U; off < 32U; off += 8U) {
            const uint64_t y = y_in_base + off;
            const uint64_t j_base = (y << log_n2) + (tx << 5U);
            // Warp-uniform check (blockDim.x == 32 -> all 32 lanes share threadIdx.y, ty, tx).
            const bool strip_valid = (y < active_rows) && (j_base < k_data);
            uint32_t seg_idx = 0U;
            if (strip_valid) {
                if (threadIdx.x == 0U) {
                    seg_idx = find_seg(row_base_g + j_base);
                }
                seg_idx = __shfl_sync(0xFFFFFFFFU, seg_idx, 0);
            }
            Fp val = Fp::zero();
            if (strip_valid && x_in < n2) {
                const uint64_t j = j_base + threadIdx.x;
                if (j < k_data) {
                    const uint64_t gpos = row_base_g + j;
                    uint32_t s = seg_idx;
                    if (gpos >= static_cast<uint64_t>(segs[s].offset) + static_cast<uint64_t>(segs[s].count)) {
                        s = find_seg(gpos);
                    }
                    const CompactSegmentDesc seg = segs[s];
                    val.v = decode_compact_value(seg.bytes, static_cast<size_t>(gpos - seg.offset), seg.codec);
                    if (d_base_prefix != nullptr && j < b_tail) {
                        d_base_prefix[r * b_tail + j] = val;
                    }
                }
            }
            s_tile[threadIdx.y + off][threadIdx.x] = val;
        }
        __syncthreads();

        const uint64_t x_out = (ty << 5U) + threadIdx.x;
        const uint64_t y_out_base = (tx << 5U) + threadIdx.y;
        Fp* dst_mat = d_packed + r * packed_stride;
        #pragma unroll
        for (uint32_t off = 0U; off < 32U; off += 8U) {
            const uint64_t col_o = y_out_base + off;
            if (col_o < n2 && x_out < active_rows) {
                dst_mat[col_o * active_rows + x_out] = s_tile[threadIdx.x][threadIdx.y + off];
            }
        }
        __syncthreads();
    }
}

__global__ __launch_bounds__(256) void copy_strided_ext_prefix_kernel(
    const ExtField* __restrict__ d_src_kpoly,
    ExtField* __restrict__ d_dst_kmsg,
    uint32_t num_rows,
    uint64_t k_msg,
    uint32_t log_k_msg,
    uint64_t b_tail) {
    const uint64_t k_poly = k_msg + b_tail;
    const uint64_t k_mask = k_msg - 1ULL;
    const uint64_t total = static_cast<uint64_t>(num_rows) << log_k_msg;
    const uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t idx = tid; idx < total; idx += stride) {
        const uint64_t r = idx >> log_k_msg;
        const uint64_t j = idx & k_mask;
        d_dst_kmsg[idx] = d_src_kpoly[r * k_poly + j];
    }
}

__global__ __launch_bounds__(256) void fold_strided_ext_tail_only_kernel(
    const ExtField* __restrict__ d_src_kpoly,
    ExtField* __restrict__ d_dst_kmsg,
    uint32_t num_rows,
    uint64_t k_msg,
    uint32_t log_k_msg,
    uint64_t b_tail,
    Fp coset_shift) {
    const uint64_t k_poly = k_msg + b_tail;
    const uint64_t total = static_cast<uint64_t>(num_rows) * b_tail;
    const uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t idx = tid; idx < total; idx += stride) {
        const uint64_t r = idx / b_tail;
        const uint64_t j = idx - r * b_tail;
        const uint64_t src_row = r * k_poly;
        d_dst_kmsg[(r << log_k_msg) + j] = d_src_kpoly[src_row + j] + d_src_kpoly[src_row + k_msg + j] * coset_shift;
    }
}

// Shared-memory container for coset leaf hashers:
// - When kStackCap == 0 && !kCoalescedOut: 0 B SMEM (unused dummy optimized away by ptxas).
// - When kStackCap > 0 && kCoalescedOut: union reuses cv_stack SMEM for coalesced leaf tile output (0 extra SMEM!).
template <int kStackCap, int kBlkThreads, bool kCoalescedOut>
struct LeafHashSmem {
    union {
        uint32_t cv_stack[kStackCap][8][kBlkThreads];
        uint4 leaf[kBlkThreads][2];
    };
};

template <int kStackCap, int kBlkThreads>
struct LeafHashSmem<kStackCap, kBlkThreads, false> {
    uint32_t cv_stack[kStackCap][8][kBlkThreads];
};

template <int kBlkThreads>
struct LeafHashSmem<0, kBlkThreads, true> {
    uint4 leaf[kBlkThreads][2];
};

template <int kBlkThreads>
struct LeafHashSmem<0, kBlkThreads, false> {
    uint8_t dummy;
};

// Coalesced SMEM-tiled 128-bit leaf store: transposes [tile_k2, tile_k1, tile_gc] in SMEM with
// XOR bank-conflict swizzle and emits contiguous STG.128 transactions into d_leaves_out.
template <int kBlkThreads>
__device__ __forceinline__ void dev_store_coalesced_leaf_tile(uint4 s_leaf[kBlkThreads][2],
                                                              const uint32_t cv[8],
                                                              uint32_t log_n1,
                                                              uint32_t log_n2,
                                                              uint32_t leaf_log_stride,
                                                              uint32_t leaf_c_off,
                                                              uint32_t log_tk2,
                                                              uint32_t log_tk1,
                                                              uint32_t log_tgc,
                                                              uint8_t* __restrict__ d_leaves_out) {
    const uint32_t t = threadIdx.x;
    const uint32_t log_row = log_tk1 + log_tgc;
    const uint32_t row_mask = (1U << log_row) - 1U;
    const uint32_t k2_loc = t & ((1U << log_tk2) - 1U);
    const uint32_t k1_loc = (t >> log_tk2) & ((1U << log_tk1) - 1U);
    const uint32_t gc_loc = t >> (log_tk2 + log_tk1);
    const uint32_t leaf_col = (k1_loc << log_tgc) | gc_loc;
    const uint32_t swiz_col = leaf_col ^ (k2_loc & row_mask);
    const uint32_t smem_idx = (k2_loc << log_row) | swiz_col;

    s_leaf[smem_idx][0] = make_uint4(cv[0], cv[1], cv[2], cv[3]);
    s_leaf[smem_idx][1] = make_uint4(cv[4], cv[5], cv[6], cv[7]);
    __syncthreads();

    // Recompute block tile bases from blockIdx.x (keeps zero extra live regs across BLAKE3 compression!).
    const uint64_t blk = static_cast<uint64_t>(blockIdx.x);
    const uint32_t shift_n2 = log_n2 - log_tk2;
    const uint32_t shift_n1 = log_n1 - log_tk1;
    const uint64_t k2_base = (blk & ((1ULL << shift_n2) - 1ULL)) << log_tk2;
    const uint64_t k1_base = ((blk >> shift_n2) & ((1ULL << shift_n1) - 1ULL)) << log_tk1;
    const uint32_t gc_base = static_cast<uint32_t>((blk >> (shift_n2 + shift_n1)) << log_tgc);
    const uint32_t tgc_mask = (1U << log_tgc) - 1U;

    #pragma unroll
    for (uint32_t pass = 0U; pass < 2U; ++pass) {
        const uint32_t u = t + pass * static_cast<uint32_t>(kBlkThreads);
        const uint32_t leaf_ord = u >> 1U;
        const uint32_t half = u & 1U;
        const uint32_t out_k2_loc = leaf_ord >> log_row;
        const uint32_t out_col = leaf_ord & row_mask;
        const uint32_t out_k1_loc = out_col >> log_tgc;
        const uint32_t out_gc_loc = out_col & tgc_mask;
        const uint32_t out_swiz = out_col ^ (out_k2_loc & row_mask);
        const uint32_t out_smem_idx = (out_k2_loc << log_row) | out_swiz;

        const uint64_t out_k2 = k2_base | static_cast<uint64_t>(out_k2_loc);
        const uint64_t out_k1 = k1_base | static_cast<uint64_t>(out_k1_loc);
        const uint32_t out_c_rel = leaf_c_off + (gc_base | out_gc_loc);
        const uint64_t out_q = (out_k2 << log_n1) | out_k1;
        const uint64_t out_leaf_idx = (out_q << leaf_log_stride) + static_cast<uint64_t>(out_c_rel);
        *reinterpret_cast<uint4*>(d_leaves_out + out_leaf_idx * 32ULL + static_cast<uint64_t>(half) * 16ULL) =
            s_leaf[out_smem_idx][half];
    }
}

// Coset-major Master Tree BLAKE3-256 leaf hasher (Fp, "AZKPLF2", binary chunk-CV stack, 0 B spills):
// - Zero host codeword bounce, zero interleave transpose, on-the-fly keyed-BLAKE3 salts, coalesced SoA state_cv!
// - kTouchesCvStack == false: 0 B SMEM, 256 threads/block, loads/stores ONLY slot 0 (32 B/col)!
// - kCoalescedOut == true: SMEM-transposed STG.128 writes to d_leaves_out (zero strided scatter!).
template <int kStackCap, int kBlkThreads, bool kTouchesCvStack, bool kCoalescedOut>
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
                                                   uint32_t log_tk2,
                                                   uint32_t log_tk1,
                                                   uint32_t log_tgc,
                                                   uint64_t state_stride,
                                                   uint32_t state_c_off,
                                                   uint32_t leaf_log_stride,
                                                   uint32_t leaf_c_off,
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
                                                   uint8_t* __restrict__ d_leaves_out,
                                                   bool coset_outer_cw) {
    constexpr int kEffStack = kTouchesCvStack ? kStackCap : 0;
    __shared__ LeafHashSmem<kEffStack, kBlkThreads, kCoalescedOut> s_mem;
    (void)s_mem;

    uint64_t k1, k2, local_slot;
    uint32_t gc;
    if constexpr (kCoalescedOut) {
        const uint64_t blk = static_cast<uint64_t>(blockIdx.x);
        const uint32_t shift_n2 = log_n2 - log_tk2;
        const uint32_t shift_n1 = log_n1 - log_tk1;
        const uint64_t k2_base = (blk & ((1ULL << shift_n2) - 1ULL)) << log_tk2;
        const uint64_t k1_base = ((blk >> shift_n2) & ((1ULL << shift_n1) - 1ULL)) << log_tk1;
        const uint32_t gc_base = static_cast<uint32_t>((blk >> (shift_n2 + shift_n1)) << log_tgc);
        const uint32_t t = threadIdx.x;
        const uint32_t k2_loc = t & ((1U << log_tk2) - 1U);
        const uint32_t k1_loc = (t >> log_tk2) & ((1U << log_tk1) - 1U);
        const uint32_t gc_loc = t >> (log_tk2 + log_tk1);
        k2 = k2_base | static_cast<uint64_t>(k2_loc);
        k1 = k1_base | static_cast<uint64_t>(k1_loc);
        gc = gc_base | gc_loc;
        local_slot = (k1 << log_n2) | k2;
    } else {
        (void)log_tk2;
        (void)log_tk1;
        (void)log_tgc;
        const uint64_t total_cols = static_cast<uint64_t>(coset_count) << log_k_msg;
        const uint64_t tid_linear = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        if (tid_linear >= total_cols) return;
        const uint64_t k_mask = k_msg - 1ULL;
        local_slot = tid_linear & k_mask;
        const uint64_t n2_mask = (1ULL << log_n2) - 1ULL;
        k2 = local_slot & n2_mask;
        k1 = local_slot >> log_n2;
        gc = static_cast<uint32_t>(tid_linear >> log_k_msg);
    }

    const uint64_t q = (k2 << log_n1) | k1;
    const uint32_t c = coset_start + gc;
    const uint64_t global_col = (q << log_rate_inv) + static_cast<uint64_t>(c);
    const uint64_t state_col = (static_cast<uint64_t>(state_c_off + gc) << log_k_msg) | local_slot;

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
        if constexpr (kEffStack > 0) {
            cv_stack_len = static_cast<uint32_t>(__popcll(chunk_counter));
            for (uint32_t s = 0U; s < cv_stack_len; ++s) {
                const uint64_t slot_base = static_cast<uint64_t>(s + 1U) * 8ULL;
                #pragma unroll
                for (int w = 0; w < 8; ++w) {
                    s_mem.cv_stack[s][w][threadIdx.x] =
                        d_state_cv_soa[(slot_base + static_cast<uint64_t>(w)) * state_stride + state_col];
                }
            }
        }
    }

    const uint64_t row_stride = coset_outer_cw ? k_msg : (static_cast<uint64_t>(coset_count) << log_k_msg);
    const uint64_t cw_col_off =
        (coset_outer_cw ? ((static_cast<uint64_t>(gc) * chunk_rows) << log_k_msg)
                        : (static_cast<uint64_t>(gc) << log_k_msg)) +
        local_slot;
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
                if constexpr (kEffStack > 0) {
                    ++chunk_counter;
                    uint64_t total_chunks = chunk_counter;
                    while ((total_chunks & 1ULL) == 0ULL) {
                        --cv_stack_len;
                        uint32_t pm[16];
                        #pragma unroll
                        for (int w = 0; w < 8; ++w) {
                            pm[w]     = s_mem.cv_stack[cv_stack_len][w][threadIdx.x];
                            pm[w + 8] = cv[w];
                            cv[w]     = kPcsBlake3Iv[w];
                        }
                        dev_blake3_compress_in_place(cv, pm, 0ULL, 64U, kB3FlagParent);
                        total_chunks >>= 1ULL;
                    }
                    #pragma unroll
                    for (int w = 0; w < 8; ++w) {
                        s_mem.cv_stack[cv_stack_len][w][threadIdx.x] = cv[w];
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
        if constexpr (kEffStack > 0) {
            while (cv_stack_len > 0U) {
                --cv_stack_len;
                uint32_t pm[16];
                #pragma unroll
                for (int w = 0; w < 8; ++w) {
                    pm[w]     = s_mem.cv_stack[cv_stack_len][w][threadIdx.x];
                    pm[w + 8] = cv[w];
                    cv[w]     = kPcsBlake3Iv[w];
                }
                const uint32_t pflags = kB3FlagParent | ((cv_stack_len == 0U) ? kB3FlagRoot : 0U);
                dev_blake3_compress_in_place(cv, pm, 0ULL, 64U, pflags);
            }
        }
        if constexpr (kCoalescedOut) {
            if constexpr (kEffStack > 0) {
                __syncthreads();
            }
            dev_store_coalesced_leaf_tile<kBlkThreads>(
                s_mem.leaf, cv, log_n1, log_n2, leaf_log_stride, leaf_c_off,
                log_tk2, log_tk1, log_tgc, d_leaves_out);
        } else {
            const uint64_t out_leaf_idx = (q << leaf_log_stride) + static_cast<uint64_t>(leaf_c_off + gc);
            dev_store_cv_u32(reinterpret_cast<uint32_t*>(d_leaves_out + out_leaf_idx * 32ULL), cv);
        }
    } else {
        if (block_in_chunk > 0U) {
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                d_state_cv_soa[static_cast<uint64_t>(w) * state_stride + state_col] = cv[w];
            }
        }
        if constexpr (kEffStack > 0) {
            for (uint32_t s = 0U; s < cv_stack_len; ++s) {
                const uint64_t slot_base = static_cast<uint64_t>(s + 1U) * 8ULL;
                #pragma unroll
                for (int w = 0; w < 8; ++w) {
                    d_state_cv_soa[(slot_base + static_cast<uint64_t>(w)) * state_stride + state_col] =
                        s_mem.cv_stack[s][w][threadIdx.x];
                }
            }
        }
    }
}

// Exact 2-chunk (1024 < total_leaf_bytes <= 2048) in-place single-slot BLAKE3-256 Fp leaf hasher
// (0 B SMEM, 256 threads/block, 0 B spills):
// - Phase 1 (prev_bytes < 1024): hashes Chunk 0 (chunk_counter = 0) and writes CV_0 to d_cv0_soa (1 slot!).
// - Phase 2 (prev_bytes >= 1024): hashes Chunk 1 (chunk_counter = 1); non-last chunks spill partial CV_1
//   to d_cv_suf_soa (unallocated when single suffix chunk!); on is_last, merges parent(CV_0, CV_1) with
//   kB3FlagParent | kB3FlagRoot and stores the final 32-byte leaf digest IN-PLACE back into d_cv0_soa!
__global__ void hash_master_cosets_chunk_fp_2chunk_kernel(uint32_t tree_id,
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
                                                          uint64_t suf_stride,
                                                          uint32_t suf_c_off,
                                                          uint64_t zk_mask,
                                                          bool has_pmask,
                                                          uint64_t chunk_rows,
                                                          bool is_first,
                                                          bool is_last,
                                                          uint64_t prev_bytes,
                                                          KeyedBlake3Init ks,
                                                          const Fp* __restrict__ d_coset_cw,
                                                          const ExtField* __restrict__ d_pmask_cw,
                                                          uint32_t* __restrict__ d_cv0_soa,
                                                          uint32_t* __restrict__ d_cv_suf_soa,
                                                          bool coset_outer_cw) {
    const uint64_t total_cols = static_cast<uint64_t>(coset_count) << log_k_msg;
    const uint64_t tid_linear = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid_linear >= total_cols) return;

    const uint64_t local_slot = tid_linear & (k_msg - 1ULL);
    const uint64_t k2 = local_slot & ((1ULL << log_n2) - 1ULL);
    const uint64_t k1 = local_slot >> log_n2;
    const uint32_t gc = static_cast<uint32_t>(tid_linear >> log_k_msg);
    const uint64_t q = (k2 << log_n1) | k1;
    const uint32_t c = coset_start + gc;
    const uint64_t global_col = (q << log_rate_inv) + static_cast<uint64_t>(c);
    const uint64_t full_state_col = (static_cast<uint64_t>(c) << log_k_msg) | local_slot;

    const uint64_t row_stride = coset_outer_cw ? k_msg : (static_cast<uint64_t>(coset_count) << log_k_msg);
    const uint64_t cw_col_off =
        (coset_outer_cw ? ((static_cast<uint64_t>(gc) * chunk_rows) << log_k_msg)
                        : (static_cast<uint64_t>(gc) << log_k_msg)) +
        local_slot;

    uint32_t cv[8];
    if (prev_bytes < 1024ULL) {
        // Phase 1: Chunk 0 (exact 1024 bytes = 16 full 64-byte blocks; never is_last).
        uint32_t block_in_chunk = 0U;
        uint64_t hdr_words = 0ULL;
        uint64_t salt_lo = 0ULL;
        uint64_t salt_hi = 0ULL;
        if (is_first) {
            dev_init_b3_cv(cv);
            hdr_words = has_pmask ? 11ULL : 8ULL;
            dev_derive_column_salt_words(ks, tree_id, global_col, salt_lo, salt_hi);
        } else {
            block_in_chunk = static_cast<uint32_t>((prev_bytes >> 6U) & 15ULL);
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                cv[w] = d_cv0_soa[static_cast<uint64_t>(w) * full_n_code + full_state_col];
            }
        }
        const uint64_t total_words = hdr_words + chunk_rows;
        for (uint64_t base = 0ULL; base < total_words; base += 8ULL) {
            uint64_t w64[8];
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
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    w64[k] = d_coset_cw[(r_base + static_cast<uint64_t>(k)) * row_stride + cw_col_off].v;
                }
            }
            uint32_t m[16];
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                m[2 * k]     = static_cast<uint32_t>(w64[k]);
                m[2 * k + 1] = static_cast<uint32_t>(w64[k] >> 32);
            }
            uint32_t bflags = (block_in_chunk == 0U) ? kB3FlagChunkStart : 0U;
            if (block_in_chunk == 15U) bflags |= kB3FlagChunkEnd;
            dev_blake3_compress_in_place(cv, m, 0ULL, 64U, bflags);
            ++block_in_chunk;
        }
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            d_cv0_soa[static_cast<uint64_t>(w) * full_n_code + full_state_col] = cv[w];
        }
    } else {
        // Phase 2: Chunk 1 (chunk_counter = 1ULL, bytes in [1024, 2048]).
        uint32_t block_in_chunk = static_cast<uint32_t>(((prev_bytes - 1024ULL) >> 6U) & 15ULL);
        const uint64_t suf_state_col = (static_cast<uint64_t>(suf_c_off + gc) << log_k_msg) | local_slot;
        if (block_in_chunk == 0U) {
            dev_init_b3_cv(cv);
        } else {
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                cv[w] = d_cv_suf_soa[static_cast<uint64_t>(w) * suf_stride + suf_state_col];
            }
        }
        for (uint64_t base = 0ULL; base < chunk_rows; base += 8ULL) {
            uint64_t w64[8];
            const bool is_end = (base + 8ULL >= chunk_rows);
            const uint64_t blk_words = is_end ? (chunk_rows - base) : 8ULL;
            if (!is_end || blk_words == 8ULL) {
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    w64[k] = d_coset_cw[(base + static_cast<uint64_t>(k)) * row_stride + cw_col_off].v;
                }
            } else {
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const uint64_t ku = static_cast<uint64_t>(k);
                    w64[k] = (ku < blk_words)
                                 ? d_coset_cw[(base + ku) * row_stride + cw_col_off].v
                                 : 0ULL;
                }
            }
            uint32_t m[16];
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                m[2 * k]     = static_cast<uint32_t>(w64[k]);
                m[2 * k + 1] = static_cast<uint32_t>(w64[k] >> 32);
            }
            const bool is_final_leaf_block = is_last && is_end;
            uint32_t bflags = (block_in_chunk == 0U) ? kB3FlagChunkStart : 0U;
            if (is_final_leaf_block) bflags |= kB3FlagChunkEnd;
            dev_blake3_compress_in_place(cv, m, 1ULL, static_cast<uint32_t>(blk_words * 8ULL), bflags);
            ++block_in_chunk;
        }
        if (is_last) {
            uint32_t pm[16];
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                pm[w]     = d_cv0_soa[static_cast<uint64_t>(w) * full_n_code + full_state_col];
                pm[w + 8] = cv[w];
                cv[w]     = kPcsBlake3Iv[w];
            }
            dev_blake3_compress_in_place(cv, pm, 0ULL, 64U, kB3FlagParent | kB3FlagRoot);
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                d_cv0_soa[static_cast<uint64_t>(w) * full_n_code + full_state_col] = cv[w];
            }
        } else {
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                d_cv_suf_soa[static_cast<uint64_t>(w) * suf_stride + suf_state_col] = cv[w];
            }
        }
    }
}

// Phase-3 SMEM-coalesced transpose from coset-major SoA CV buffer d_cv0_soa[w * full_n_code + (c << log_k_msg | local_slot)]
// into canonical interleaved 32-byte Merkle leaf array d_leaves_out[((q << log_rate_inv) + c) * 32].
template <bool kCoalescedOut>
__global__ __launch_bounds__(256) void transpose_soa_cv_to_canonical_leaves_kernel(
    uint64_t k_msg,
    uint32_t log_k_msg,
    uint32_t log_n1,
    uint32_t log_n2,
    uint32_t log_rate_inv,
    uint64_t full_n_code,
    uint32_t log_tk2,
    uint32_t log_tk1,
    uint32_t log_tgc,
    const uint32_t* __restrict__ d_cv0_soa,
    uint8_t* __restrict__ d_leaves_out) {
    __shared__ LeafHashSmem<0, 256, kCoalescedOut> s_mem;
    (void)s_mem;

    if constexpr (kCoalescedOut) {
        const uint64_t blk = static_cast<uint64_t>(blockIdx.x);
        const uint32_t shift_n2 = log_n2 - log_tk2;
        const uint32_t shift_n1 = log_n1 - log_tk1;
        const uint64_t k2_base = (blk & ((1ULL << shift_n2) - 1ULL)) << log_tk2;
        const uint64_t k1_base = ((blk >> shift_n2) & ((1ULL << shift_n1) - 1ULL)) << log_tk1;
        const uint32_t gc_base = static_cast<uint32_t>((blk >> (shift_n2 + shift_n1)) << log_tgc);
        const uint32_t t = threadIdx.x;
        const uint32_t k2_loc = t & ((1U << log_tk2) - 1U);
        const uint32_t k1_loc = (t >> log_tk2) & ((1U << log_tk1) - 1U);
        const uint32_t gc_loc = t >> (log_tk2 + log_tk1);
        const uint64_t k2 = k2_base | static_cast<uint64_t>(k2_loc);
        const uint64_t k1 = k1_base | static_cast<uint64_t>(k1_loc);
        const uint32_t c = gc_base | gc_loc;
        const uint64_t local_slot = (k1 << log_n2) | k2;
        const uint64_t full_state_col = (static_cast<uint64_t>(c) << log_k_msg) | local_slot;
        uint32_t cv[8];
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            cv[w] = d_cv0_soa[static_cast<uint64_t>(w) * full_n_code + full_state_col];
        }
        dev_store_coalesced_leaf_tile<256>(
            s_mem.leaf, cv, log_n1, log_n2, log_rate_inv, 0U,
            log_tk2, log_tk1, log_tgc, d_leaves_out);
    } else {
        (void)log_tk2;
        (void)log_tk1;
        (void)log_tgc;
        const uint64_t tid_linear = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        if (tid_linear >= full_n_code) return;
        const uint64_t local_slot = tid_linear & (k_msg - 1ULL);
        const uint32_t c = static_cast<uint32_t>(tid_linear >> log_k_msg);
        const uint64_t k2 = local_slot & ((1ULL << log_n2) - 1ULL);
        const uint64_t k1 = local_slot >> log_n2;
        const uint64_t q = (k2 << log_n1) | k1;
        const uint64_t out_leaf_idx = (q << log_rate_inv) + static_cast<uint64_t>(c);
        uint32_t cv[8];
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            cv[w] = d_cv0_soa[static_cast<uint64_t>(w) * full_n_code + tid_linear];
        }
        dev_store_cv_u32(reinterpret_cast<uint32_t*>(d_leaves_out + out_leaf_idx * 32ULL), cv);
    }
}

// Coset-major Master Tree BLAKE3-256 leaf hasher (ExtField, "AZKPLF2", binary chunk-CV stack, 0 B spills):
template <int kStackCap, int kBlkThreads, bool kTouchesCvStack, bool kCoalescedOut>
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
                                                    uint32_t log_tk2,
                                                    uint32_t log_tk1,
                                                    uint32_t log_tgc,
                                                    uint64_t state_stride,
                                                    uint32_t state_c_off,
                                                    uint32_t leaf_log_stride,
                                                    uint32_t leaf_c_off,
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
                                                    uint8_t* __restrict__ d_leaves_out,
                                                    bool coset_outer_cw) {
    constexpr int kEffStack = kTouchesCvStack ? kStackCap : 0;
    __shared__ LeafHashSmem<kEffStack, kBlkThreads, kCoalescedOut> s_mem;
    (void)s_mem;

    uint64_t k1, k2, local_slot;
    uint32_t gc;
    if constexpr (kCoalescedOut) {
        const uint64_t blk = static_cast<uint64_t>(blockIdx.x);
        const uint32_t shift_n2 = log_n2 - log_tk2;
        const uint32_t shift_n1 = log_n1 - log_tk1;
        const uint64_t k2_base = (blk & ((1ULL << shift_n2) - 1ULL)) << log_tk2;
        const uint64_t k1_base = ((blk >> shift_n2) & ((1ULL << shift_n1) - 1ULL)) << log_tk1;
        const uint32_t gc_base = static_cast<uint32_t>((blk >> (shift_n2 + shift_n1)) << log_tgc);
        const uint32_t t = threadIdx.x;
        const uint32_t k2_loc = t & ((1U << log_tk2) - 1U);
        const uint32_t k1_loc = (t >> log_tk2) & ((1U << log_tk1) - 1U);
        const uint32_t gc_loc = t >> (log_tk2 + log_tk1);
        k2 = k2_base | static_cast<uint64_t>(k2_loc);
        k1 = k1_base | static_cast<uint64_t>(k1_loc);
        gc = gc_base | gc_loc;
        local_slot = (k1 << log_n2) | k2;
    } else {
        (void)log_tk2;
        (void)log_tk1;
        (void)log_tgc;
        const uint64_t total_cols = static_cast<uint64_t>(coset_count) << log_k_msg;
        const uint64_t tid_linear = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        if (tid_linear >= total_cols) return;
        const uint64_t k_mask = k_msg - 1ULL;
        local_slot = tid_linear & k_mask;
        const uint64_t n2_mask = (1ULL << log_n2) - 1ULL;
        k2 = local_slot & n2_mask;
        k1 = local_slot >> log_n2;
        gc = static_cast<uint32_t>(tid_linear >> log_k_msg);
    }

    const uint64_t q = (k2 << log_n1) | k1;
    const uint32_t c = coset_start + gc;
    const uint64_t global_col = (q << log_rate_inv) + static_cast<uint64_t>(c);
    const uint64_t state_col = (static_cast<uint64_t>(state_c_off + gc) << log_k_msg) | local_slot;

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
        if constexpr (kEffStack > 0) {
            cv_stack_len = static_cast<uint32_t>(__popcll(chunk_counter));
            for (uint32_t s = 0U; s < cv_stack_len; ++s) {
                const uint64_t slot_base = static_cast<uint64_t>(s + 1U) * 8ULL;
                #pragma unroll
                for (int w = 0; w < 8; ++w) {
                    s_mem.cv_stack[s][w][threadIdx.x] =
                        d_state_cv_soa[(slot_base + static_cast<uint64_t>(w)) * state_stride + state_col];
                }
            }
        }
    }

    const uint64_t row_stride = coset_outer_cw ? k_msg : (static_cast<uint64_t>(coset_count) << log_k_msg);
    const uint64_t cw_col_off =
        (coset_outer_cw ? ((static_cast<uint64_t>(gc) * chunk_rows) << log_k_msg)
                        : (static_cast<uint64_t>(gc) << log_k_msg)) +
        local_slot;
    const uint64_t total_words = hdr_words + 3ULL * chunk_rows;

    uint64_t cur_row = 0ULL;
    uint64_t cur_off = cw_col_off;
    uint32_t cur_limb = 0U;
    uint64_t buf_c1 = 0ULL, buf_c2 = 0ULL;
    auto next_ext_word = [&]() -> uint64_t {
        if (cur_limb == 0U) {
            if (cur_row >= chunk_rows) return 0ULL;
            const ExtField e = d_coset_cw[cur_off];
            cur_off += row_stride;
            ++cur_row;
            buf_c1 = e.c1.v;
            buf_c2 = e.c2.v;
            cur_limb = 1U;
            return e.c0.v;
        }
        if (cur_limb == 1U) {
            cur_limb = 2U;
            return buf_c1;
        }
        cur_limb = 0U;
        return buf_c2;
    };

    for (uint64_t base = 0ULL; base < total_words; base += 8ULL) {
        uint64_t w64[8];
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
            for (int k = 3; k < 8; ++k) {
                w64[k] = next_ext_word();
            }
        } else {
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                w64[k] = next_ext_word();
            }
        }
        uint32_t m[16];
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            m[2 * k]     = static_cast<uint32_t>(w64[k]);
            m[2 * k + 1] = static_cast<uint32_t>(w64[k] >> 32);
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
                if constexpr (kEffStack > 0) {
                    ++chunk_counter;
                    uint64_t total_chunks = chunk_counter;
                    while ((total_chunks & 1ULL) == 0ULL) {
                        --cv_stack_len;
                        uint32_t pm[16];
                        #pragma unroll
                        for (int w = 0; w < 8; ++w) {
                            pm[w]     = s_mem.cv_stack[cv_stack_len][w][threadIdx.x];
                            pm[w + 8] = cv[w];
                            cv[w]     = kPcsBlake3Iv[w];
                        }
                        dev_blake3_compress_in_place(cv, pm, 0ULL, 64U, kB3FlagParent);
                        total_chunks >>= 1ULL;
                    }
                    #pragma unroll
                    for (int w = 0; w < 8; ++w) {
                        s_mem.cv_stack[cv_stack_len][w][threadIdx.x] = cv[w];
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
        if constexpr (kEffStack > 0) {
            while (cv_stack_len > 0U) {
                --cv_stack_len;
                uint32_t pm[16];
                #pragma unroll
                for (int w = 0; w < 8; ++w) {
                    pm[w]     = s_mem.cv_stack[cv_stack_len][w][threadIdx.x];
                    pm[w + 8] = cv[w];
                    cv[w]     = kPcsBlake3Iv[w];
                }
                const uint32_t pflags = kB3FlagParent | ((cv_stack_len == 0U) ? kB3FlagRoot : 0U);
                dev_blake3_compress_in_place(cv, pm, 0ULL, 64U, pflags);
            }
        }
        if constexpr (kCoalescedOut) {
            if constexpr (kEffStack > 0) {
                __syncthreads();
            }
            dev_store_coalesced_leaf_tile<kBlkThreads>(
                s_mem.leaf, cv, log_n1, log_n2, leaf_log_stride, leaf_c_off,
                log_tk2, log_tk1, log_tgc, d_leaves_out);
        } else {
            const uint64_t out_leaf_idx = (q << leaf_log_stride) + static_cast<uint64_t>(leaf_c_off + gc);
            dev_store_cv_u32(reinterpret_cast<uint32_t*>(d_leaves_out + out_leaf_idx * 32ULL), cv);
        }
    } else {
        if (block_in_chunk > 0U) {
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                d_state_cv_soa[static_cast<uint64_t>(w) * state_stride + state_col] = cv[w];
            }
        }
        if constexpr (kEffStack > 0) {
            for (uint32_t s = 0U; s < cv_stack_len; ++s) {
                const uint64_t slot_base = static_cast<uint64_t>(s + 1U) * 8ULL;
                #pragma unroll
                for (int w = 0; w < 8; ++w) {
                    d_state_cv_soa[(slot_base + static_cast<uint64_t>(w)) * state_stride + state_col] =
                        s_mem.cv_stack[s][w][threadIdx.x];
                }
            }
        }
    }
}

// Coset-major AuxExtTree BLAKE3-256 leaf hasher ("AZKPAX2", all num_rows resident in d_coset_cw, on-the-fly salts!).
template <int kStackCap, int kBlkThreads, bool kCoalescedOut>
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
                                           uint32_t log_tk2,
                                           uint32_t log_tk1,
                                           uint32_t log_tgc,
                                           KeyedBlake3Init ks,
                                           const ExtField* __restrict__ d_coset_cw,
                                           uint8_t* __restrict__ d_leaves_out,
                                           bool coset_outer_cw) {
    __shared__ LeafHashSmem<kStackCap, kBlkThreads, kCoalescedOut> s_mem;
    (void)s_mem;

    uint64_t k1, k2, local_slot;
    uint32_t gc;
    if constexpr (kCoalescedOut) {
        const uint64_t blk = static_cast<uint64_t>(blockIdx.x);
        const uint32_t shift_n2 = log_n2 - log_tk2;
        const uint32_t shift_n1 = log_n1 - log_tk1;
        const uint64_t k2_base = (blk & ((1ULL << shift_n2) - 1ULL)) << log_tk2;
        const uint64_t k1_base = ((blk >> shift_n2) & ((1ULL << shift_n1) - 1ULL)) << log_tk1;
        const uint32_t gc_base = static_cast<uint32_t>((blk >> (shift_n2 + shift_n1)) << log_tgc);
        const uint32_t t = threadIdx.x;
        const uint32_t k2_loc = t & ((1U << log_tk2) - 1U);
        const uint32_t k1_loc = (t >> log_tk2) & ((1U << log_tk1) - 1U);
        const uint32_t gc_loc = t >> (log_tk2 + log_tk1);
        k2 = k2_base | static_cast<uint64_t>(k2_loc);
        k1 = k1_base | static_cast<uint64_t>(k1_loc);
        gc = gc_base | gc_loc;
        local_slot = (k1 << log_n2) | k2;
    } else {
        (void)log_tk2;
        (void)log_tk1;
        (void)log_tgc;
        const uint64_t total_cols = static_cast<uint64_t>(coset_count) << log_k_msg;
        const uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        if (tid >= total_cols) return;
        local_slot = tid & (k_msg - 1ULL);
        const uint64_t n2_mask = (1ULL << log_n2) - 1ULL;
        k2 = local_slot & n2_mask;
        k1 = local_slot >> log_n2;
        gc = static_cast<uint32_t>(tid >> log_k_msg);
    }

    const uint64_t q = (k2 << log_n1) | k1;
    const uint32_t c = coset_start + gc;
    const uint64_t global_col = (q << log_rate_inv) + static_cast<uint64_t>(c);

    uint64_t salt_lo = 0ULL, salt_hi = 0ULL;
    dev_derive_column_salt_words(ks, tree_tag, global_col, salt_lo, salt_hi);

    const uint64_t row_stride = coset_outer_cw ? k_msg : (static_cast<uint64_t>(coset_count) << log_k_msg);
    const uint64_t cw_col_off =
        (coset_outer_cw ? ((static_cast<uint64_t>(gc) * static_cast<uint64_t>(num_rows)) << log_k_msg)
                        : (static_cast<uint64_t>(gc) << log_k_msg)) +
        local_slot;
    const uint64_t total_words = 6ULL + 3ULL * static_cast<uint64_t>(num_rows);

    uint32_t cur_row = 0U;
    uint64_t cur_off = cw_col_off;
    uint32_t cur_limb = 0U;
    uint64_t buf_c1 = 0ULL, buf_c2 = 0ULL;
    auto next_ext_word = [&]() -> uint64_t {
        if (cur_limb == 0U) {
            if (cur_row >= num_rows) return 0ULL;
            const ExtField e = d_coset_cw[cur_off];
            cur_off += row_stride;
            ++cur_row;
            buf_c1 = e.c1.v;
            buf_c2 = e.c2.v;
            cur_limb = 1U;
            return e.c0.v;
        }
        if (cur_limb == 1U) {
            cur_limb = 2U;
            return buf_c1;
        }
        cur_limb = 0U;
        return buf_c2;
    };

    uint32_t cv[8];
    dev_init_b3_cv(cv);
    uint64_t chunk_counter = 0ULL;
    uint32_t block_in_chunk = 0U;
    uint32_t cv_stack_len = 0U;

    for (uint64_t base = 0ULL; base < total_words; base += 8ULL) {
        uint64_t w64[8];
        if (base == 0ULL) {
            w64[0] = 0x325841504B5A4100ULL;  // 0x00 || "AZKPAX2" LE64
            w64[1] = static_cast<uint64_t>(tree_tag) | (static_cast<uint64_t>(num_rows) << 32);
            w64[2] = full_n_code;
            w64[3] = global_col;
            w64[4] = salt_lo;
            w64[5] = salt_hi;
            w64[6] = next_ext_word();
            w64[7] = next_ext_word();
        } else {
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                w64[k] = next_ext_word();
            }
        }
        uint32_t m[16];
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            m[2 * k]     = static_cast<uint32_t>(w64[k]);
            m[2 * k + 1] = static_cast<uint32_t>(w64[k] >> 32);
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
                            pm[w]     = s_mem.cv_stack[cv_stack_len][w][threadIdx.x];
                            pm[w + 8] = cv[w];
                            cv[w]     = kPcsBlake3Iv[w];
                        }
                        dev_blake3_compress_in_place(cv, pm, 0ULL, 64U, kB3FlagParent);
                        total_chunks >>= 1ULL;
                    }
                    #pragma unroll
                    for (int w = 0; w < 8; ++w) {
                        s_mem.cv_stack[cv_stack_len][w][threadIdx.x] = cv[w];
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
                pm[w]     = s_mem.cv_stack[cv_stack_len][w][threadIdx.x];
                pm[w + 8] = cv[w];
                cv[w]     = kPcsBlake3Iv[w];
            }
            const uint32_t pflags = kB3FlagParent | ((cv_stack_len == 0U) ? kB3FlagRoot : 0U);
            dev_blake3_compress_in_place(cv, pm, 0ULL, 64U, pflags);
        }
    }

    if constexpr (kCoalescedOut) {
        if constexpr (kStackCap > 0) {
            __syncthreads();
        }
        dev_store_coalesced_leaf_tile<kBlkThreads>(
            s_mem.leaf, cv, log_n1, log_n2, log_rate_inv, coset_start,
            log_tk2, log_tk1, log_tgc, d_leaves_out);
    } else {
        dev_store_cv_u32(reinterpret_cast<uint32_t*>(d_leaves_out + global_col * 32ULL), cv);
    }
}

// Specialized 2-block BLAKE3-256 coset-major leaf hasher for B_0 (+ optional periodic B_1 without replication!).
template <bool kCoalescedOut, bool kSliced = false>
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
                                                 uint32_t log_tk2,
                                                 uint32_t log_tk1,
                                                 uint32_t log_tgc,
                                                 KeyedBlake3Init ks,
                                                 const ExtField* __restrict__ d_b0_coset_cw,
                                                 const ExtField* __restrict__ d_b1_cw,
                                                 uint8_t* __restrict__ d_leaves_out,
                                                 uint64_t q_base, uint32_t log_q_count) {
    __shared__ LeafHashSmem<0, 256, kCoalescedOut> s_mem;
    (void)s_mem;

    const uint32_t tile_log_n1 = kSliced && log_q_count < log_n1 ? log_q_count : log_n1;
    const uint32_t tile_log_n2 = kSliced ? log_q_count - tile_log_n1 : log_n2;
    uint64_t q, local_slot;
    uint32_t gc;
    if constexpr (kCoalescedOut) {
        const uint64_t blk = static_cast<uint64_t>(blockIdx.x);
        const uint32_t shift_n2 = tile_log_n2 - log_tk2;
        const uint32_t shift_n1 = tile_log_n1 - log_tk1;
        const uint64_t k2_base = (blk & ((1ULL << shift_n2) - 1ULL)) << log_tk2;
        const uint64_t k1_base = ((blk >> shift_n2) & ((1ULL << shift_n1) - 1ULL)) << log_tk1;
        const uint32_t gc_base = static_cast<uint32_t>((blk >> (shift_n2 + shift_n1)) << log_tgc);
        const uint32_t t = threadIdx.x;
        const uint32_t k2_loc = t & ((1U << log_tk2) - 1U);
        const uint32_t k1_loc = (t >> log_tk2) & ((1U << log_tk1) - 1U);
        const uint32_t gc_loc = t >> (log_tk2 + log_tk1);
        const uint64_t k2 = k2_base | k2_loc;
        const uint64_t k1 = k1_base | k1_loc;
        gc = gc_base | gc_loc;
        q = (k2 << tile_log_n1) | k1;
    } else if constexpr (kSliced) {
        const uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        gc = static_cast<uint32_t>(tid >> log_q_count);
        if (gc >= coset_count) return;
        q = tid & ((1ULL << log_q_count) - 1ULL);
    } else {
        (void)log_tk2;
        (void)log_tk1;
        (void)log_tgc;
        const uint64_t total_cols = static_cast<uint64_t>(coset_count) << log_k_msg;
        const uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        if (tid >= total_cols) return;
        local_slot = tid & (k_msg - 1ULL);
        const uint64_t n2_mask = (1ULL << log_n2) - 1ULL;
        q = ((local_slot & n2_mask) << log_n1) | (local_slot >> log_n2);
        gc = static_cast<uint32_t>(tid >> log_k_msg);
    }

    if constexpr (kSliced) q += q_base;
    if constexpr (kCoalescedOut || kSliced) {
        local_slot = ((q & ((1ULL << log_n1) - 1ULL)) << log_n2) | (q >> log_n1);
    }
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

    if constexpr (kCoalescedOut) {
        dev_store_coalesced_leaf_tile<256>(
            s_mem.leaf, cv, tile_log_n1, tile_log_n2,
            kSliced ? __ffs(coset_count) - 1U : log_rate_inv, kSliced ? 0U : coset_start,
            log_tk2, log_tk1, log_tgc, d_leaves_out);
    } else if constexpr (kSliced) {
        const uint64_t dst = (q - q_base) * coset_count + gc;
        dev_store_cv_u32(reinterpret_cast<uint32_t*>(d_leaves_out + dst * 32ULL), cv);
    } else {
        dev_store_cv_u32(reinterpret_cast<uint32_t*>(d_leaves_out + global_col * 32ULL), cv);
    }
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

// Undo the coset-batch and rolling CV plane layout before reducing canonical tiles.
__global__ __launch_bounds__(256)
void gather_master_leaf_tiles_kernel(const uint4* __restrict__ slices,
                                     uint4* __restrict__ leaves,
                                     size_t first_col,
                                     uint32_t log_k_msg,
                                     uint32_t log_rate_inv,
                                     uint32_t log_outer_step,
                                     uint32_t log_coset_batch,
                                     uint32_t planes_per_lane) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t col = first_col + i;
    const size_t q = col >> log_rate_inv;
    const uint32_t c = static_cast<uint32_t>(col) & ((1U << log_rate_inv) - 1U);
    const uint32_t group = c >> log_outer_step;
    const uint32_t lane = (c & ((1U << log_outer_step) - 1U)) >> log_coset_batch;
    const uint32_t local_c = c & ((1U << log_coset_batch) - 1U);
    const size_t plane = static_cast<size_t>(lane) * planes_per_lane + group;
    const size_t src = (plane << (log_k_msg + log_coset_batch)) + (q << log_coset_batch) + local_c;
    leaves[2 * i] = slices[2 * src];
    leaves[2 * i + 1] = slices[2 * src + 1];
}

__global__ void merkle_reduce_leaf_pair_pcs_kernel(const uint32_t* __restrict__ src_leaf_words,
                                                   uint64_t pair_count,
                                                   uint32_t* __restrict__ dst_parent_words) {
    const uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= pair_count) return;
    uint32_t L[8], R[8], out[8];
    dev_load_cv_u32(src_leaf_words + (2ULL * i) * 8ULL, L);
    dev_load_cv_u32(src_leaf_words + (2ULL * i + 1ULL) * 8ULL, R);
    dev_blake3_merkle_node_pcs(L, R, out);
    dev_store_cv_u32(dst_parent_words + i * 8ULL, out);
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
constexpr uint32_t kImmaQueryWarps = 4U;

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

// ============================================================================
// Narrow-Codec 16-Tile-Per-Block Hopper INT8 IMMA Engine (0 B spills!)
//   - Direct u8.s8 / s8.s8 IMMA over CompactFpRowSource (U8=1x8, U16/INT20_BIAS=2x8,
//     PACKED_INT20_SIGNED=3x8, U32/I32_MOD_P=4x8, FP64=8x8) with ZERO 64-bit inflation.
//   - 16-tile grouping achieves 100% Tensor Core utilization even for m_rows == 1.
//   - Warp-level uniform-row reduction + multi-group register accumulation + commutative
//     Goldilocks atomic_add_fp eliminates d_partials completely (0 B partial buffer!).
//   - ExtField IMMA evaluates 3 Fp limbs directly into d_out.{c0,c1,c2}.
//   - Kronecker TensorDot IMMA contracts 2 ExtField queries per n_blk directly over compact bytes.
// ============================================================================

static_assert(static_cast<int64_t>(kImmaTileK) * 128LL * 255LL <= INT32_MAX,
              "U8 IMMA diagonal accumulator fits in int32");
static_assert(static_cast<int64_t>(kImmaTileK) * 128LL * (2LL * 255LL) <= INT32_MAX,
              "U16/INT20_BIAS IMMA diagonal accumulator fits in int32");
static_assert(static_cast<int64_t>(kImmaTileK) * 128LL * (2LL * 255LL + 128LL) <= INT32_MAX,
              "PACKED_INT20_SIGNED IMMA diagonal accumulator fits in int32");
static_assert(static_cast<int64_t>(kImmaTileK) * 128LL * (3LL * 255LL + 128LL) <= INT32_MAX,
              "I32_MOD_P IMMA diagonal accumulator fits in int32");
static_assert(static_cast<int64_t>(kImmaTileK) * 128LL * (4LL * 255LL) <= INT32_MAX,
              "U32 IMMA diagonal accumulator fits in int32");
static_assert(static_cast<int64_t>(kImmaTileK) * 128LL * (8LL * 128LL) <= INT32_MAX,
              "FP64 IMMA diagonal accumulator fits in int32");
constexpr int64_t kImmaMaxDiagAbs = static_cast<int64_t>(kImmaTileK) * 128LL * (8LL * 128LL);
constexpr int64_t kImmaMaxWordAbs = kImmaMaxDiagAbs * (1LL + 256LL + 65536LL + 16777216LL);
static_assert(3LL * kImmaMaxWordAbs < INT64_MAX,
              "Goldilocks recombination part_a = w0 - w2 - w3 fits in int64");
static_assert(2LL * kImmaMaxWordAbs < INT64_MAX,
              "Goldilocks recombination part_b = w1 + w2 fits in int64");
static_assert(static_cast<uint64_t>(3LL * kImmaMaxWordAbs) < GOLDILOCKS_P,
              "Goldilocks recombination |part_a| < P");
static_assert(sizeof(ExtField) == 3ULL * sizeof(Fp), "ExtField must be 3 packed Fp limbs");
static_assert(offsetof(ExtField, c0) == 0ULL &&
              offsetof(ExtField, c1) == sizeof(Fp) &&
              offsetof(ExtField, c2) == 2ULL * sizeof(Fp),
              "ExtField limb layout must be contiguous [c0, c1, c2]");

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
__device__ __forceinline__ void mma_acc_m16n8k32_u8_s8_pcs(
    int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
#endif

__device__ __forceinline__ void atomic_add_fp(Fp* addr, Fp delta) {
    if (delta.v == 0ULL) return;
    unsigned long long* uaddr = reinterpret_cast<unsigned long long*>(addr);
    unsigned long long old_val = *uaddr;
    for (;;) {
        const Fp sum = Fp::from_raw_unchecked(old_val) + delta;
        const unsigned long long prev = atomicCAS(uaddr, old_val, sum.v);
        if (prev == old_val) break;
        old_val = prev;
    }
}

// Factored radix-256 power table [4][256][q]: slice s holds (x_c^(256^s))^b for b in [0, 256).
// Covers arbitrary exponents < 2^32 with 1-3 L2 reads (zero per-tile x.pow() inside IMMA kernels).
__global__ void build_imma_pow_rad256_kernel(const Fp* __restrict__ d_xs,
                                             uint32_t q,
                                             Fp* __restrict__ d_pow_tbl) {
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= q) return;
    Fp base = d_xs[c];
    for (uint32_t s = 0U; s < 4U; ++s) {
        Fp cur = Fp::one();
        const size_t slice_off = static_cast<size_t>(s) * 256ULL * q;
        for (uint32_t b = 0U; b < 256U; ++b) {
            d_pow_tbl[slice_off + static_cast<size_t>(b) * q + c] = cur;
            cur *= base;
        }
        base = cur;  // base^256
    }
}

__device__ __forceinline__ Fp dev_imma_pow_rad256(const Fp* __restrict__ d_pow_tbl,
                                                  const Fp* __restrict__ d_xs,
                                                  uint32_t q,
                                                  uint32_t c,
                                                  uint64_t exp) {
    if (exp == 0ULL) return Fp::one();
    const uint32_t b0 = static_cast<uint32_t>(exp) & 255U;
    const uint32_t b1 = static_cast<uint32_t>(exp >> 8U) & 255U;
    const uint32_t b2 = static_cast<uint32_t>(exp >> 16U) & 255U;
    const uint32_t b3 = static_cast<uint32_t>(exp >> 24U) & 255U;
    Fp res = (b0 != 0U) ? d_pow_tbl[static_cast<size_t>(b0) * q + c] : Fp::one();
    if (b1 != 0U) res *= d_pow_tbl[static_cast<size_t>(256U + b1) * q + c];
    if (b2 != 0U) res *= d_pow_tbl[static_cast<size_t>(512U + b2) * q + c];
    if (b3 != 0U) res *= d_pow_tbl[static_cast<size_t>(768U + b3) * q + c];
    if ((exp >> 32U) != 0ULL) res *= d_xs[c].pow(exp & ~0xFFFFFFFFULL);
    return res;
}

struct ImmaCodecRun {
    const uint8_t* base_ptr;
    uint64_t row_stride_elems;
    uint64_t row_len_elems;
    uint64_t exp_base;
    uint32_t start_row;
    uint32_t tiles_per_row;
    uint64_t end_tile;
};

constexpr uint32_t codec_imma_planes(FpCodec codec) noexcept {
    switch (codec) {
        case FpCodec::U8: return 1U;
        case FpCodec::U16:
        case FpCodec::PACKED_INT20_BIAS_LO16:
        case FpCodec::PACKED_INT20_BIAS_HI4: return 2U;
        case FpCodec::PACKED_INT20_SIGNED: return 3U;
        case FpCodec::U32:
        case FpCodec::I32_MOD_P: return 4U;
        case FpCodec::FP64: return 8U;
        case FpCodec::IMPLICIT_ZERO: return 0U;
    }
    return 0U;
}

constexpr size_t codec_imma_elem_width(FpCodec codec) noexcept {
    switch (codec) {
        case FpCodec::U8: return 1ULL;
        case FpCodec::U16: return 2ULL;
        case FpCodec::PACKED_INT20_SIGNED:
        case FpCodec::PACKED_INT20_BIAS_LO16:
        case FpCodec::PACKED_INT20_BIAS_HI4: return 3ULL;
        case FpCodec::U32:
        case FpCodec::I32_MOD_P: return 4ULL;
        case FpCodec::FP64: return 8ULL;
        case FpCodec::IMPLICIT_ZERO: return 0ULL;
    }
    return 0ULL;
}

constexpr bool codec_imma_plane_is_signed(FpCodec codec, uint32_t plane) noexcept {
    switch (codec) {
        case FpCodec::FP64: return true;
        case FpCodec::PACKED_INT20_SIGNED: return plane == 2U;
        case FpCodec::I32_MOD_P: return plane == 3U;
        default: return false;
    }
}

template <FpCodec kCodec, uint32_t kPlanes>
__device__ __forceinline__ void imma_load_4_compact_to_sA(
    const uint8_t* ptr, uint32_t gk, uint32_t tile_len,
    uint32_t (&sA)[kPlanes][16][9], uint32_t load_r, uint32_t load_kg) {
    if (gk >= tile_len || ptr == nullptr) {
        #pragma unroll
        for (uint32_t p = 0U; p < kPlanes; ++p) {
            sA[p][load_r][load_kg] = 0U;
        }
        return;
    }
    const uint32_t rem = tile_len - gk;
    if constexpr (kCodec == FpCodec::U8) {
        const uint8_t* src = ptr + gk;
        uint32_t p0 = 0U;
        if (rem >= 4U && ((reinterpret_cast<uintptr_t>(src) & 3U) == 0U)) {
            p0 = *reinterpret_cast<const uint32_t*>(src);
        } else {
            p0 = static_cast<uint32_t>(src[0]);
            if (rem > 1U) p0 |= static_cast<uint32_t>(src[1]) << 8;
            if (rem > 2U) p0 |= static_cast<uint32_t>(src[2]) << 16;
            if (rem > 3U) p0 |= static_cast<uint32_t>(src[3]) << 24;
        }
        sA[0][load_r][load_kg] = p0;
    } else if constexpr (kCodec == FpCodec::U16) {
        const uint8_t* src = ptr + static_cast<size_t>(gk) * 2ULL;
        uint32_t p0 = 0U, p1 = 0U;
        if (rem >= 4U && ((reinterpret_cast<uintptr_t>(src) & 3U) == 0U)) {
            const uint32_t w01 = *reinterpret_cast<const uint32_t*>(src);
            const uint32_t w23 = *reinterpret_cast<const uint32_t*>(src + 4);
            p0 = __byte_perm(w01, w23, 0x6420U);
            p1 = __byte_perm(w01, w23, 0x7531U);
        } else {
            p0 = static_cast<uint32_t>(src[0]);
            p1 = static_cast<uint32_t>(src[1]);
            if (rem > 1U) {
                p0 |= static_cast<uint32_t>(src[2]) << 8;
                p1 |= static_cast<uint32_t>(src[3]) << 8;
            }
            if (rem > 2U) {
                p0 |= static_cast<uint32_t>(src[4]) << 16;
                p1 |= static_cast<uint32_t>(src[5]) << 16;
            }
            if (rem > 3U) {
                p0 |= static_cast<uint32_t>(src[6]) << 24;
                p1 |= static_cast<uint32_t>(src[7]) << 24;
            }
        }
        sA[0][load_r][load_kg] = p0;
        sA[1][load_r][load_kg] = p1;
    } else if constexpr (kCodec == FpCodec::PACKED_INT20_BIAS_LO16) {
        const uint8_t* src = ptr + static_cast<size_t>(gk) * 3ULL;
        uint32_t p0 = 0U, p1 = 0U;
        if (rem >= 4U && ((reinterpret_cast<uintptr_t>(src) & 3U) == 0U)) {
            const uint32_t u0 = *reinterpret_cast<const uint32_t*>(src);
            const uint32_t u1 = *reinterpret_cast<const uint32_t*>(src + 4);
            const uint32_t u2 = *reinterpret_cast<const uint32_t*>(src + 8);
            const uint32_t a = __byte_perm(u0, u1, 0x0630U);
            p0 = __byte_perm(a, u2, 0x5210U);
            const uint32_t b = __byte_perm(u0, u1, 0x0741U);
            p1 = __byte_perm(b, u2, 0x6210U);
        } else {
            p0 = static_cast<uint32_t>(src[0]);
            p1 = static_cast<uint32_t>(src[1]);
            if (rem > 1U) {
                p0 |= static_cast<uint32_t>(src[3]) << 8;
                p1 |= static_cast<uint32_t>(src[4]) << 8;
            }
            if (rem > 2U) {
                p0 |= static_cast<uint32_t>(src[6]) << 16;
                p1 |= static_cast<uint32_t>(src[7]) << 16;
            }
            if (rem > 3U) {
                p0 |= static_cast<uint32_t>(src[9]) << 24;
                p1 |= static_cast<uint32_t>(src[10]) << 24;
            }
        }
        sA[0][load_r][load_kg] = p0;
        sA[1][load_r][load_kg] = p1;
    } else if constexpr (kCodec == FpCodec::PACKED_INT20_BIAS_HI4) {
        const uint8_t* src = ptr + static_cast<size_t>(gk) * 3ULL;
        uint32_t p0 = 0U, p1 = 0U;
        const uint32_t n = (rem < 4U) ? rem : 4U;
        #pragma unroll
        for (uint32_t j = 0U; j < 4U; ++j) {
            if (j < n) {
                const uint16_t v = static_cast<uint16_t>(
                    static_cast<int32_t>(static_cast<int8_t>(src[3U * j + 2U])) + 8);
                p0 |= static_cast<uint32_t>(v & 0xFFU) << (8U * j);
                p1 |= static_cast<uint32_t>(v >> 8U) << (8U * j);
            }
        }
        sA[0][load_r][load_kg] = p0;
        sA[1][load_r][load_kg] = p1;
    } else if constexpr (kCodec == FpCodec::PACKED_INT20_SIGNED) {
        const uint8_t* src = ptr + static_cast<size_t>(gk) * 3ULL;
        uint32_t p0 = 0U, p1 = 0U, p2 = 0U;
        if (rem >= 4U && ((reinterpret_cast<uintptr_t>(src) & 3U) == 0U)) {
            const uint32_t u0 = *reinterpret_cast<const uint32_t*>(src);
            const uint32_t u1 = *reinterpret_cast<const uint32_t*>(src + 4);
            const uint32_t u2 = *reinterpret_cast<const uint32_t*>(src + 8);
            const uint32_t a = __byte_perm(u0, u1, 0x0630U);
            p0 = __byte_perm(a, u2, 0x5210U);
            const uint32_t b = __byte_perm(u0, u1, 0x0741U);
            p1 = __byte_perm(b, u2, 0x6210U);
            const uint32_t c = __byte_perm(u0, u1, 0x0052U);
            p2 = __byte_perm(c, u2, 0x7410U);
        } else {
            p0 = static_cast<uint32_t>(src[0]);
            p1 = static_cast<uint32_t>(src[1]);
            p2 = static_cast<uint32_t>(src[2]);
            if (rem > 1U) {
                p0 |= static_cast<uint32_t>(src[3]) << 8;
                p1 |= static_cast<uint32_t>(src[4]) << 8;
                p2 |= static_cast<uint32_t>(src[5]) << 8;
            }
            if (rem > 2U) {
                p0 |= static_cast<uint32_t>(src[6]) << 16;
                p1 |= static_cast<uint32_t>(src[7]) << 16;
                p2 |= static_cast<uint32_t>(src[8]) << 16;
            }
            if (rem > 3U) {
                p0 |= static_cast<uint32_t>(src[9]) << 24;
                p1 |= static_cast<uint32_t>(src[10]) << 24;
                p2 |= static_cast<uint32_t>(src[11]) << 24;
            }
        }
        sA[0][load_r][load_kg] = p0;
        sA[1][load_r][load_kg] = p1;
        sA[2][load_r][load_kg] = p2;
    } else if constexpr (kCodec == FpCodec::U32 || kCodec == FpCodec::I32_MOD_P) {
        const uint8_t* src = ptr + static_cast<size_t>(gk) * 4ULL;
        uint32_t l0 = 0U, l1 = 0U, l2 = 0U, l3 = 0U;
        const uintptr_t addr = reinterpret_cast<uintptr_t>(src);
        if (rem >= 4U && ((addr & 15U) == 0U)) {
            const uint4 v = *reinterpret_cast<const uint4*>(src);
            l0 = v.x; l1 = v.y; l2 = v.z; l3 = v.w;
        } else if (rem >= 4U && ((addr & 3U) == 0U)) {
            const uint32_t* w = reinterpret_cast<const uint32_t*>(src);
            l0 = w[0]; l1 = w[1]; l2 = w[2]; l3 = w[3];
        } else {
            l0 = load_compact_integer<uint32_t, false>(src, 0U);
            if (rem > 1U) l1 = load_compact_integer<uint32_t, false>(src, 1U);
            if (rem > 2U) l2 = load_compact_integer<uint32_t, false>(src, 2U);
            if (rem > 3U) l3 = load_compact_integer<uint32_t, false>(src, 3U);
        }
        const uint32_t t01_01 = __byte_perm(l0, l1, 0x5140U);
        const uint32_t t23_01 = __byte_perm(l2, l3, 0x5140U);
        sA[0][load_r][load_kg] = __byte_perm(t01_01, t23_01, 0x5410U);
        sA[1][load_r][load_kg] = __byte_perm(t01_01, t23_01, 0x7632U);
        const uint32_t t01_23 = __byte_perm(l0, l1, 0x7362U);
        const uint32_t t23_23 = __byte_perm(l2, l3, 0x7362U);
        sA[2][load_r][load_kg] = __byte_perm(t01_23, t23_23, 0x5410U);
        sA[3][load_r][load_kg] = __byte_perm(t01_23, t23_23, 0x7632U);
    } else if constexpr (kCodec == FpCodec::FP64) {
        const uint8_t* src = ptr + static_cast<size_t>(gk) * 8ULL;
        uint64_t f0 = 0ULL, f1 = 0ULL, f2 = 0ULL, f3 = 0ULL;
        const uintptr_t addr = reinterpret_cast<uintptr_t>(src);
        if (rem >= 4U && ((addr & 15U) == 0U)) {
            const ulonglong2 v01 = *reinterpret_cast<const ulonglong2*>(src);
            const ulonglong2 v23 = *reinterpret_cast<const ulonglong2*>(src + 16);
            f0 = v01.x; f1 = v01.y; f2 = v23.x; f3 = v23.y;
        } else if (rem >= 4U && ((addr & 7U) == 0U)) {
            const uint64_t* w = reinterpret_cast<const uint64_t*>(src);
            f0 = w[0]; f1 = w[1]; f2 = w[2]; f3 = w[3];
        } else {
            f0 = decode_compact_value(src, 0U, FpCodec::FP64);
            if (rem > 1U) f1 = decode_compact_value(src, 1U, FpCodec::FP64);
            if (rem > 2U) f2 = decode_compact_value(src, 2U, FpCodec::FP64);
            if (rem > 3U) f3 = decode_compact_value(src, 3U, FpCodec::FP64);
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
    }
}

template <FpCodec kCodec>
__global__ __launch_bounds__(128, 2)
void imma_compact_tiles_fp_kernel(const ImmaCodecRun* __restrict__ d_runs,
                                  uint32_t num_runs,
                                  uint64_t total_tiles,
                                  uint32_t groups_per_block,
                                  const Fp* __restrict__ d_pow_tbl,
                                  const Fp* __restrict__ d_xs,
                                  const uint32_t* __restrict__ d_V_planes,
                                  uint32_t q,
                                  uint32_t n_blks,
                                  uint64_t m_rows,
                                  Fp* __restrict__ d_out) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr uint32_t kPlanes = codec_imma_planes(kCodec);
    constexpr size_t kWidth = codec_imma_elem_width(kCodec);
    __shared__ uint32_t sA[kPlanes][16][9];
    __shared__ const uint8_t* s_tile_ptr[16];
    __shared__ uint32_t s_tile_row[16];
    __shared__ uint32_t s_tile_len[16];
    __shared__ uint64_t s_tile_exp[16];
    __shared__ uint32_t s_max_len;
    __shared__ uint32_t s_uniform_row;

    const uint64_t total_groups = (total_tiles + 15ULL) >> 4U;
    const uint64_t group_begin = static_cast<uint64_t>(blockIdx.x) * static_cast<uint64_t>(groups_per_block);
    if (group_begin >= total_groups) return;
    const uint64_t group_end = (group_begin + static_cast<uint64_t>(groups_per_block) < total_groups)
                                   ? (group_begin + static_cast<uint64_t>(groups_per_block))
                                   : total_groups;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp_id = tid >> 5U;
    const uint32_t lane = tid & 31U;
    const uint32_t g_id = lane >> 2U;
    const uint32_t t_grp = lane & 3U;
    const uint32_t n_blk = blockIdx.y * kImmaQueryWarps + warp_id;
    const uint32_t c0 = n_blk * 8U + t_grp * 2U;
    const uint32_t c1 = c0 + 1U;

    uint32_t pending_row = UINT32_MAX;
    Fp acc0 = Fp::zero();
    Fp acc1 = Fp::zero();

    for (uint64_t grp = group_begin; grp < group_end; ++grp) {
        if (tid < 16U) {
            const uint64_t global_t = (grp << 4U) + static_cast<uint64_t>(tid);
            uint32_t my_len = 0U;
            uint32_t my_row = 0U;
            if (global_t < total_tiles) {
                uint32_t lo = 0U, hi = num_runs;
                while (lo < hi) {
                    const uint32_t mid = lo + ((hi - lo) >> 1U);
                    if (global_t < d_runs[mid].end_tile) hi = mid;
                    else lo = mid + 1U;
                }
                const ImmaCodecRun run = d_runs[lo];
                const uint64_t prev_end = (lo == 0U) ? 0ULL : d_runs[lo - 1U].end_tile;
                const uint64_t local_t = global_t - prev_end;
                const uint64_t dr = local_t / static_cast<uint64_t>(run.tiles_per_row);
                const uint64_t dt = local_t - dr * static_cast<uint64_t>(run.tiles_per_row);
                const uint64_t col_in_run = dt * static_cast<uint64_t>(kImmaTileK);
                const uint64_t rem_in_row = run.row_len_elems - col_in_run;
                my_len = (rem_in_row < static_cast<uint64_t>(kImmaTileK))
                             ? static_cast<uint32_t>(rem_in_row)
                             : kImmaTileK;
                my_row = run.start_row + static_cast<uint32_t>(dr);
                s_tile_ptr[tid] = run.base_ptr + (dr * run.row_stride_elems + col_in_run) * kWidth;
                s_tile_row[tid] = my_row;
                s_tile_len[tid] = my_len;
                s_tile_exp[tid] = run.exp_base + col_in_run;
            } else {
                s_tile_ptr[tid] = nullptr;
                s_tile_row[tid] = 0U;
                s_tile_len[tid] = 0U;
                s_tile_exp[tid] = 0ULL;
            }
            uint32_t max_l = my_len;
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                const uint32_t ol = __shfl_down_sync(0xFFFFU, max_l, off, 16);
                if (ol > max_l) max_l = ol;
            }
            const uint32_t r0_bcast = __shfl_sync(0xFFFFU, my_row, 0, 16);
            const bool match = (my_len == 0U) || (my_row == r0_bcast);
            const uint32_t mask = __ballot_sync(0xFFFFU, match);
            if (tid == 0U) {
                s_max_len = max_l;
                s_uniform_row = ((mask & 0xFFFFU) == 0xFFFFU && my_len > 0U) ? r0_bcast : UINT32_MAX;
            }
        }
        __syncthreads();

        const uint32_t max_len = s_max_len;
        const uint32_t num_kt = (max_len + 31U) >> 5U;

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

        for (uint32_t kt = 0U; kt < num_kt; ++kt) {
            const uint32_t load_r = tid >> 3U;
            const uint32_t load_kg = tid & 7U;
            const uint32_t gk = (kt << 5U) + (load_kg << 2U);
            imma_load_4_compact_to_sA<kCodec, kPlanes>(
                s_tile_ptr[load_r], gk, s_tile_len[load_r], sA, load_r, load_kg);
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

                #define PCS_COMPACT_IMMA_ROW(I, D0, D1, D2, D3, D4, D5, D6, D7) do {                         \
                    const uint32_t a0 = sA[(I)][g_id][t_grp];                                                \
                    const uint32_t a1 = sA[(I)][g_id + 8U][t_grp];                                           \
                    const uint32_t a2 = sA[(I)][g_id][4U + t_grp];                                           \
                    const uint32_t a3 = sA[(I)][g_id + 8U][4U + t_grp];                                      \
                    if constexpr (codec_imma_plane_is_signed(kCodec, (I))) {                                 \
                        mma_acc_m16n8k32_s8_s8_pcs((D0)[0], (D0)[1], (D0)[2], (D0)[3], a0, a1, a2, a3, b0_0, b1_0); \
                        mma_acc_m16n8k32_s8_s8_pcs((D1)[0], (D1)[1], (D1)[2], (D1)[3], a0, a1, a2, a3, b0_1, b1_1); \
                        mma_acc_m16n8k32_s8_s8_pcs((D2)[0], (D2)[1], (D2)[2], (D2)[3], a0, a1, a2, a3, b0_2, b1_2); \
                        mma_acc_m16n8k32_s8_s8_pcs((D3)[0], (D3)[1], (D3)[2], (D3)[3], a0, a1, a2, a3, b0_3, b1_3); \
                        mma_acc_m16n8k32_s8_s8_pcs((D4)[0], (D4)[1], (D4)[2], (D4)[3], a0, a1, a2, a3, b0_4, b1_4); \
                        mma_acc_m16n8k32_s8_s8_pcs((D5)[0], (D5)[1], (D5)[2], (D5)[3], a0, a1, a2, a3, b0_5, b1_5); \
                        mma_acc_m16n8k32_s8_s8_pcs((D6)[0], (D6)[1], (D6)[2], (D6)[3], a0, a1, a2, a3, b0_6, b1_6); \
                        mma_acc_m16n8k32_s8_s8_pcs((D7)[0], (D7)[1], (D7)[2], (D7)[3], a0, a1, a2, a3, b0_7, b1_7); \
                    } else {                                                                                 \
                        mma_acc_m16n8k32_u8_s8_pcs((D0)[0], (D0)[1], (D0)[2], (D0)[3], a0, a1, a2, a3, b0_0, b1_0); \
                        mma_acc_m16n8k32_u8_s8_pcs((D1)[0], (D1)[1], (D1)[2], (D1)[3], a0, a1, a2, a3, b0_1, b1_1); \
                        mma_acc_m16n8k32_u8_s8_pcs((D2)[0], (D2)[1], (D2)[2], (D2)[3], a0, a1, a2, a3, b0_2, b1_2); \
                        mma_acc_m16n8k32_u8_s8_pcs((D3)[0], (D3)[1], (D3)[2], (D3)[3], a0, a1, a2, a3, b0_3, b1_3); \
                        mma_acc_m16n8k32_u8_s8_pcs((D4)[0], (D4)[1], (D4)[2], (D4)[3], a0, a1, a2, a3, b0_4, b1_4); \
                        mma_acc_m16n8k32_u8_s8_pcs((D5)[0], (D5)[1], (D5)[2], (D5)[3], a0, a1, a2, a3, b0_5, b1_5); \
                        mma_acc_m16n8k32_u8_s8_pcs((D6)[0], (D6)[1], (D6)[2], (D6)[3], a0, a1, a2, a3, b0_6, b1_6); \
                        mma_acc_m16n8k32_u8_s8_pcs((D7)[0], (D7)[1], (D7)[2], (D7)[3], a0, a1, a2, a3, b0_7, b1_7); \
                    }                                                                                        \
                } while (0)

                if constexpr (kPlanes >= 1U) PCS_COMPACT_IMMA_ROW(0, d0, d1, d2, d3, d4, d5, d6, d7);
                if constexpr (kPlanes >= 2U) PCS_COMPACT_IMMA_ROW(1, d1, d2, d3, d4, d5, d6, d7, d8);
                if constexpr (kPlanes >= 3U) PCS_COMPACT_IMMA_ROW(2, d2, d3, d4, d5, d6, d7, d8, d9);
                if constexpr (kPlanes >= 4U) PCS_COMPACT_IMMA_ROW(3, d3, d4, d5, d6, d7, d8, d9, d10);
                if constexpr (kPlanes >= 5U) PCS_COMPACT_IMMA_ROW(4, d4, d5, d6, d7, d8, d9, d10, d11);
                if constexpr (kPlanes >= 6U) PCS_COMPACT_IMMA_ROW(5, d5, d6, d7, d8, d9, d10, d11, d12);
                if constexpr (kPlanes >= 7U) PCS_COMPACT_IMMA_ROW(6, d6, d7, d8, d9, d10, d11, d12, d13);
                if constexpr (kPlanes >= 8U) PCS_COMPACT_IMMA_ROW(7, d7, d8, d9, d10, d11, d12, d13, d14);
                #undef PCS_COMPACT_IMMA_ROW
            }
            __syncthreads();
        }

        if (n_blk < n_blks) {
            const uint32_t len_a = s_tile_len[g_id];
            const uint32_t len_b = s_tile_len[g_id + 8U];
            const uint64_t exp_a = s_tile_exp[g_id];
            const uint64_t exp_b = s_tile_exp[g_id + 8U];

            Fp v0 = Fp::zero(), v1 = Fp::zero(), v2 = Fp::zero(), v3 = Fp::zero();
            if (len_a > 0U && c0 < q) {
                v0 = recombine_15diags_mod_p(
                         d0[0], d1[0], d2[0], d3[0], d4[0], d5[0], d6[0], d7[0],
                         (kPlanes >= 2U) ? d8[0] : 0, (kPlanes >= 3U) ? d9[0] : 0,
                         (kPlanes >= 4U) ? d10[0] : 0, (kPlanes >= 5U) ? d11[0] : 0,
                         (kPlanes >= 6U) ? d12[0] : 0, (kPlanes >= 7U) ? d13[0] : 0,
                         (kPlanes >= 8U) ? d14[0] : 0) *
                     dev_imma_pow_rad256(d_pow_tbl, d_xs, q, c0, exp_a);
            }
            if (len_a > 0U && c1 < q) {
                v1 = recombine_15diags_mod_p(
                         d0[1], d1[1], d2[1], d3[1], d4[1], d5[1], d6[1], d7[1],
                         (kPlanes >= 2U) ? d8[1] : 0, (kPlanes >= 3U) ? d9[1] : 0,
                         (kPlanes >= 4U) ? d10[1] : 0, (kPlanes >= 5U) ? d11[1] : 0,
                         (kPlanes >= 6U) ? d12[1] : 0, (kPlanes >= 7U) ? d13[1] : 0,
                         (kPlanes >= 8U) ? d14[1] : 0) *
                     dev_imma_pow_rad256(d_pow_tbl, d_xs, q, c1, exp_a);
            }
            if (len_b > 0U && c0 < q) {
                v2 = recombine_15diags_mod_p(
                         d0[2], d1[2], d2[2], d3[2], d4[2], d5[2], d6[2], d7[2],
                         (kPlanes >= 2U) ? d8[2] : 0, (kPlanes >= 3U) ? d9[2] : 0,
                         (kPlanes >= 4U) ? d10[2] : 0, (kPlanes >= 5U) ? d11[2] : 0,
                         (kPlanes >= 6U) ? d12[2] : 0, (kPlanes >= 7U) ? d13[2] : 0,
                         (kPlanes >= 8U) ? d14[2] : 0) *
                     dev_imma_pow_rad256(d_pow_tbl, d_xs, q, c0, exp_b);
            }
            if (len_b > 0U && c1 < q) {
                v3 = recombine_15diags_mod_p(
                         d0[3], d1[3], d2[3], d3[3], d4[3], d5[3], d6[3], d7[3],
                         (kPlanes >= 2U) ? d8[3] : 0, (kPlanes >= 3U) ? d9[3] : 0,
                         (kPlanes >= 4U) ? d10[3] : 0, (kPlanes >= 5U) ? d11[3] : 0,
                         (kPlanes >= 6U) ? d12[3] : 0, (kPlanes >= 7U) ? d13[3] : 0,
                         (kPlanes >= 8U) ? d14[3] : 0) *
                     dev_imma_pow_rad256(d_pow_tbl, d_xs, q, c1, exp_b);
            }

            const uint32_t urow = s_uniform_row;
            if (urow != UINT32_MAX) {
                Fp sum0 = v0 + v2;
                Fp sum1 = v1 + v3;
                sum0 += Fp::from_raw_unchecked(__shfl_down_sync(0xFFFFFFFFU, sum0.v, 16));
                sum1 += Fp::from_raw_unchecked(__shfl_down_sync(0xFFFFFFFFU, sum1.v, 16));
                sum0 += Fp::from_raw_unchecked(__shfl_down_sync(0xFFFFFFFFU, sum0.v, 8));
                sum1 += Fp::from_raw_unchecked(__shfl_down_sync(0xFFFFFFFFU, sum1.v, 8));
                sum0 += Fp::from_raw_unchecked(__shfl_down_sync(0xFFFFFFFFU, sum0.v, 4));
                sum1 += Fp::from_raw_unchecked(__shfl_down_sync(0xFFFFFFFFU, sum1.v, 4));
                if (g_id == 0U) {
                    if (pending_row == urow) {
                        acc0 += sum0;
                        acc1 += sum1;
                    } else {
                        if (pending_row != UINT32_MAX) {
                            if (c0 < q) atomic_add_fp(d_out + static_cast<size_t>(c0) * m_rows + pending_row, acc0);
                            if (c1 < q) atomic_add_fp(d_out + static_cast<size_t>(c1) * m_rows + pending_row, acc1);
                        }
                        pending_row = urow;
                        acc0 = sum0;
                        acc1 = sum1;
                    }
                }
            } else {
                if (g_id == 0U && pending_row != UINT32_MAX) {
                    if (c0 < q) atomic_add_fp(d_out + static_cast<size_t>(c0) * m_rows + pending_row, acc0);
                    if (c1 < q) atomic_add_fp(d_out + static_cast<size_t>(c1) * m_rows + pending_row, acc1);
                    pending_row = UINT32_MAX;
                    acc0 = Fp::zero();
                    acc1 = Fp::zero();
                }
                if (len_a > 0U) {
                    const uint32_t r0 = s_tile_row[g_id];
                    if (c0 < q) atomic_add_fp(d_out + static_cast<size_t>(c0) * m_rows + r0, v0);
                    if (c1 < q) atomic_add_fp(d_out + static_cast<size_t>(c1) * m_rows + r0, v1);
                }
                if (len_b > 0U) {
                    const uint32_t r1 = s_tile_row[g_id + 8U];
                    if (c0 < q) atomic_add_fp(d_out + static_cast<size_t>(c0) * m_rows + r1, v2);
                    if (c1 < q) atomic_add_fp(d_out + static_cast<size_t>(c1) * m_rows + r1, v3);
                }
            }
        }
        __syncthreads();
    }

    if (n_blk < n_blks && g_id == 0U && pending_row != UINT32_MAX) {
        if (c0 < q) atomic_add_fp(d_out + static_cast<size_t>(c0) * m_rows + pending_row, acc0);
        if (c1 < q) atomic_add_fp(d_out + static_cast<size_t>(c1) * m_rows + pending_row, acc1);
    }
#else
    (void)d_runs; (void)num_runs; (void)total_tiles; (void)groups_per_block;
    (void)d_pow_tbl; (void)d_xs; (void)d_V_planes; (void)q; (void)n_blks;
    (void)m_rows; (void)d_out;
#endif
}

// Coalesced LDG.128 5-ExtField-tile (15 limb-row) SMEM loader for Hopper IMMA kernels:
// Eliminates stride-3 uncoalesced HBM3 fetches (3x less bandwidth!) and packs 15 active rows
// (row 3*ti + limb, row 15 = 0) into sA[8][16][9].
__device__ __forceinline__ void imma_load_5ext_tiles_to_sA(const ExtField* const s_ext_ptr[5],
                                                           const uint32_t s_ext_len[5],
                                                           uint32_t gk,
                                                           uint64_t s_ext[5][96],
                                                           uint32_t (&sA)[8][16][9],
                                                           uint32_t tid) {
    #pragma unroll
    for (uint32_t pass = 0U; pass < 2U; ++pass) {
        const uint32_t u = tid + (pass << 7U);
        if (u < 240U) {
            const uint32_t ti = u / 48U;
            const uint32_t p = u - ti * 48U;
            const uint32_t tlen = s_ext_len[ti];
            const ExtField* tptr = s_ext_ptr[ti];
            uint64_t w0 = 0ULL;
            uint64_t w1 = 0ULL;
            if (gk < tlen && tptr != nullptr) {
                const uint32_t rem_elems = tlen - gk;
                const uint64_t* base_u64 = reinterpret_cast<const uint64_t*>(tptr + gk);
                const uint32_t off = p << 1U;
                if (rem_elems >= 32U && ((reinterpret_cast<uintptr_t>(base_u64) & 15U) == 0U)) {
                    const ulonglong2 v = *reinterpret_cast<const ulonglong2*>(base_u64 + off);
                    w0 = v.x;
                    w1 = v.y;
                } else if (rem_elems >= 32U) {
                    w0 = base_u64[off];
                    w1 = base_u64[off + 1U];
                } else {
                    const uint32_t rem_u64 = rem_elems * 3U;
                    if (off < rem_u64) w0 = base_u64[off];
                    if (off + 1U < rem_u64) w1 = base_u64[off + 1U];
                }
            }
            s_ext[ti][p << 1U] = w0;
            s_ext[ti][(p << 1U) + 1U] = w1;
        }
    }
    __syncthreads();

    const uint32_t load_r = tid >> 3U;
    const uint32_t load_kg = tid & 7U;
    if (load_r < 15U) {
        const uint32_t ti = load_r / 3U;
        const uint32_t limb = load_r - ti * 3U;
        const uint32_t k0 = (load_kg << 2U) * 3U + limb;
        const uint64_t f0 = s_ext[ti][k0 + 0U];
        const uint64_t f1 = s_ext[ti][k0 + 3U];
        const uint64_t f2 = s_ext[ti][k0 + 6U];
        const uint64_t f3 = s_ext[ti][k0 + 9U];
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
    } else {
        #pragma unroll
        for (uint32_t p = 0U; p < 8U; ++p) {
            sA[p][15][load_kg] = 0U;
        }
    }
    __syncthreads();
}

// Multiply (v0 + v1*X + v2*X^2) by X^limb in E = F_P[X] / (X^3 - 2) (zero 64-bit multiplies!).
__device__ __forceinline__ ExtField dev_rot_ext_by_limb(Fp v0, Fp v1, Fp v2, uint32_t limb) {
    if (limb == 0U) return ExtField(v0, v1, v2);
    if (limb == 1U) return ExtField(v2 + v2, v0, v1);
    return ExtField(v1 + v1, v2 + v2, v0);
}

// Coalesced 5-ExtField-Tile (15 limb-row) Hopper IMMA kernel: evaluates 3 Fp limbs with LDG.128 (3x less HBM3 BW!).
// Zero d_partials, 93.75% Tensor Core utilization even for 1-row polynomials (e.g. b0_open!).
__global__ __launch_bounds__(128, 2)
void imma_ext_tiles_kernel(const ExtField* __restrict__ d_ext_rows,
                           uint32_t cnt,
                           uint64_t row_len,
                           uint64_t base_exp,
                           uint32_t row_out_offset,
                           uint64_t m_rows_total,
                           uint32_t tiles_per_row,
                           uint32_t groups_per_block,
                           const Fp* __restrict__ d_pow_tbl,
                           const Fp* __restrict__ d_xs,
                           const uint32_t* __restrict__ d_V_planes,
                           uint32_t q,
                           uint32_t n_blks,
                           ExtField* __restrict__ d_out) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    __shared__ uint64_t s_ext[5][96];
    __shared__ uint32_t sA[8][16][9];
    __shared__ const ExtField* s_ext_ptr[5];
    __shared__ uint32_t s_ext_row[5];
    __shared__ uint32_t s_ext_len[5];
    __shared__ uint64_t s_ext_exp[5];
    __shared__ uint32_t s_max_len;

    const uint64_t total_ext_tiles = static_cast<uint64_t>(cnt) * static_cast<uint64_t>(tiles_per_row);
    const uint64_t total_groups = (total_ext_tiles + 4ULL) / 5ULL;
    const uint64_t group_begin = static_cast<uint64_t>(blockIdx.x) * static_cast<uint64_t>(groups_per_block);
    if (group_begin >= total_groups) return;
    const uint64_t group_end = (group_begin + static_cast<uint64_t>(groups_per_block) < total_groups)
                                   ? (group_begin + static_cast<uint64_t>(groups_per_block))
                                   : total_groups;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp_id = tid >> 5U;
    const uint32_t lane = tid & 31U;
    const uint32_t g_id = lane >> 2U;
    const uint32_t t_grp = lane & 3U;
    const uint32_t n_blk = blockIdx.y * kImmaQueryWarps + warp_id;
    const uint32_t c0 = n_blk * 8U + t_grp * 2U;
    const uint32_t c1 = c0 + 1U;
    const uint64_t out_col_stride = 3ULL * m_rows_total;
    Fp* const d_out_limbs = reinterpret_cast<Fp*>(d_out);

    const uint32_t ti_a = g_id / 3U;
    const uint32_t limb_a = g_id - ti_a * 3U;
    const bool valid_b = (g_id < 7U);
    const uint32_t ti_b = valid_b ? ((g_id + 8U) / 3U) : 0U;
    const uint32_t limb_b = valid_b ? ((g_id + 8U) - ti_b * 3U) : 0U;

    for (uint64_t grp = group_begin; grp < group_end; ++grp) {
        if (tid < 5U) {
            const uint64_t global_et = grp * 5ULL + static_cast<uint64_t>(tid);
            if (global_et < total_ext_tiles) {
                const uint64_t r_loc = global_et / static_cast<uint64_t>(tiles_per_row);
                const uint64_t dt = global_et - r_loc * static_cast<uint64_t>(tiles_per_row);
                const uint64_t col = dt * static_cast<uint64_t>(kImmaTileK);
                const uint64_t rem = row_len - col;
                const uint32_t my_len = (rem < static_cast<uint64_t>(kImmaTileK))
                                            ? static_cast<uint32_t>(rem)
                                            : kImmaTileK;
                s_ext_ptr[tid] = d_ext_rows + r_loc * row_len + col;
                s_ext_row[tid] = row_out_offset + static_cast<uint32_t>(r_loc);
                s_ext_len[tid] = my_len;
                s_ext_exp[tid] = base_exp + col;
            } else {
                s_ext_ptr[tid] = nullptr;
                s_ext_row[tid] = 0U;
                s_ext_len[tid] = 0U;
                s_ext_exp[tid] = 0ULL;
            }
        }
        __syncthreads();
        if (tid == 0U) {
            uint32_t mx = 0U;
            #pragma unroll
            for (uint32_t i = 0U; i < 5U; ++i) {
                if (s_ext_len[i] > mx) mx = s_ext_len[i];
            }
            s_max_len = mx;
        }
        __syncthreads();

        const uint32_t max_len = s_max_len;
        const uint32_t num_kt = (max_len + 31U) >> 5U;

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

        for (uint32_t kt = 0U; kt < num_kt; ++kt) {
            imma_load_5ext_tiles_to_sA(s_ext_ptr, s_ext_len, kt << 5U, s_ext, sA, tid);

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

                #define PCS_EXT_IMMA_ROW(I, D0, D1, D2, D3, D4, D5, D6, D7) do {                         \
                    const uint32_t a0 = sA[(I)][g_id][t_grp];                                            \
                    const uint32_t a1 = sA[(I)][g_id + 8U][t_grp];                                       \
                    const uint32_t a2 = sA[(I)][g_id][4U + t_grp];                                       \
                    const uint32_t a3 = sA[(I)][g_id + 8U][4U + t_grp];                                  \
                    mma_acc_m16n8k32_s8_s8_pcs((D0)[0], (D0)[1], (D0)[2], (D0)[3], a0, a1, a2, a3, b0_0, b1_0); \
                    mma_acc_m16n8k32_s8_s8_pcs((D1)[0], (D1)[1], (D1)[2], (D1)[3], a0, a1, a2, a3, b0_1, b1_1); \
                    mma_acc_m16n8k32_s8_s8_pcs((D2)[0], (D2)[1], (D2)[2], (D2)[3], a0, a1, a2, a3, b0_2, b1_2); \
                    mma_acc_m16n8k32_s8_s8_pcs((D3)[0], (D3)[1], (D3)[2], (D3)[3], a0, a1, a2, a3, b0_3, b1_3); \
                    mma_acc_m16n8k32_s8_s8_pcs((D4)[0], (D4)[1], (D4)[2], (D4)[3], a0, a1, a2, a3, b0_4, b1_4); \
                    mma_acc_m16n8k32_s8_s8_pcs((D5)[0], (D5)[1], (D5)[2], (D5)[3], a0, a1, a2, a3, b0_5, b1_5); \
                    mma_acc_m16n8k32_s8_s8_pcs((D6)[0], (D6)[1], (D6)[2], (D6)[3], a0, a1, a2, a3, b0_6, b1_6); \
                    mma_acc_m16n8k32_s8_s8_pcs((D7)[0], (D7)[1], (D7)[2], (D7)[3], a0, a1, a2, a3, b0_7, b1_7); \
                } while (0)

                PCS_EXT_IMMA_ROW(0, d0, d1, d2, d3, d4, d5, d6, d7);
                PCS_EXT_IMMA_ROW(1, d1, d2, d3, d4, d5, d6, d7, d8);
                PCS_EXT_IMMA_ROW(2, d2, d3, d4, d5, d6, d7, d8, d9);
                PCS_EXT_IMMA_ROW(3, d3, d4, d5, d6, d7, d8, d9, d10);
                PCS_EXT_IMMA_ROW(4, d4, d5, d6, d7, d8, d9, d10, d11);
                PCS_EXT_IMMA_ROW(5, d5, d6, d7, d8, d9, d10, d11, d12);
                PCS_EXT_IMMA_ROW(6, d6, d7, d8, d9, d10, d11, d12, d13);
                PCS_EXT_IMMA_ROW(7, d7, d8, d9, d10, d11, d12, d13, d14);
                #undef PCS_EXT_IMMA_ROW
            }
            __syncthreads();
        }

        if (n_blk < n_blks) {
            const uint32_t len_a = s_ext_len[ti_a];
            if (len_a > 0U) {
                const uint64_t exp_a = s_ext_exp[ti_a];
                const uint32_t lr0 = s_ext_row[ti_a] * 3U + limb_a;
                if (c0 < q) {
                    const Fp v0 = recombine_15diags_mod_p(
                                      d0[0], d1[0], d2[0], d3[0], d4[0], d5[0], d6[0], d7[0],
                                      d8[0], d9[0], d10[0], d11[0], d12[0], d13[0], d14[0]) *
                                  dev_imma_pow_rad256(d_pow_tbl, d_xs, q, c0, exp_a);
                    atomic_add_fp(d_out_limbs + static_cast<size_t>(c0) * out_col_stride + lr0, v0);
                }
                if (c1 < q) {
                    const Fp v1 = recombine_15diags_mod_p(
                                      d0[1], d1[1], d2[1], d3[1], d4[1], d5[1], d6[1], d7[1],
                                      d8[1], d9[1], d10[1], d11[1], d12[1], d13[1], d14[1]) *
                                  dev_imma_pow_rad256(d_pow_tbl, d_xs, q, c1, exp_a);
                    atomic_add_fp(d_out_limbs + static_cast<size_t>(c1) * out_col_stride + lr0, v1);
                }
            }
            if (valid_b) {
                const uint32_t len_b = s_ext_len[ti_b];
                if (len_b > 0U) {
                    const uint64_t exp_b = s_ext_exp[ti_b];
                    const uint32_t lr1 = s_ext_row[ti_b] * 3U + limb_b;
                    if (c0 < q) {
                        const Fp v2 = recombine_15diags_mod_p(
                                          d0[2], d1[2], d2[2], d3[2], d4[2], d5[2], d6[2], d7[2],
                                          d8[2], d9[2], d10[2], d11[2], d12[2], d13[2], d14[2]) *
                                      dev_imma_pow_rad256(d_pow_tbl, d_xs, q, c0, exp_b);
                        atomic_add_fp(d_out_limbs + static_cast<size_t>(c0) * out_col_stride + lr1, v2);
                    }
                    if (c1 < q) {
                        const Fp v3 = recombine_15diags_mod_p(
                                          d0[3], d1[3], d2[3], d3[3], d4[3], d5[3], d6[3], d7[3],
                                          d8[3], d9[3], d10[3], d11[3], d12[3], d13[3], d14[3]) *
                                      dev_imma_pow_rad256(d_pow_tbl, d_xs, q, c1, exp_b);
                        atomic_add_fp(d_out_limbs + static_cast<size_t>(c1) * out_col_stride + lr1, v3);
                    }
                }
            }
        }
        __syncthreads();
    }
#else
    (void)d_ext_rows; (void)cnt; (void)row_len; (void)base_exp; (void)row_out_offset;
    (void)m_rows_total; (void)tiles_per_row; (void)groups_per_block;
    (void)d_pow_tbl; (void)d_xs; (void)d_V_planes; (void)q; (void)n_blks; (void)d_out;
#endif
}

// Precompute L2-resident 8-plane signed-byte B-matrix for Kronecker TensorDot IMMA:
// Packs 2 ExtField queries per n_blk (8 Fp cols: [q0.c0, q0.c1, q0.c2, 0, q1.c0, q1.c1, q1.c2, 0]).
// d_eq_lo12 has shape [batch_q, 4096] (eq_lo for low 12 bits of active_pt).
__global__ void build_tensor_eq_planes_kernel(const ExtField* __restrict__ d_eq_lo12,
                                              uint32_t batch_q,
                                              uint32_t n_blks,
                                              uint32_t* __restrict__ d_B_planes) {
    const uint32_t q_pad = n_blks * 8U;
    const uint32_t total = kImmaNumKt * q_pad;
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    const uint32_t kt = idx / q_pad;
    const uint32_t col = idx - kt * q_pad;
    const uint32_t n_blk = col >> 3U;
    const uint32_t g = col & 7U;
    const uint32_t qb = (n_blk << 1U) + (g >> 2U);
    const uint32_t limb = g & 3U;
    const size_t base = (static_cast<size_t>(kt) * n_blks + n_blk) * 512ULL + static_cast<size_t>(g) * 8ULL;

    if (qb >= batch_q || limb == 3U) {
        #pragma unroll
        for (uint32_t p = 0U; p < 8U; ++p) {
            #pragma unroll
            for (uint32_t kg = 0U; kg < 8U; ++kg) {
                d_B_planes[base + static_cast<size_t>(p) * 64ULL + kg] = 0U;
            }
        }
        return;
    }

    const uint64_t* src_u64 = reinterpret_cast<const uint64_t*>(
        d_eq_lo12 + static_cast<size_t>(qb) * kImmaTileK + static_cast<size_t>(kt) * 32ULL) + limb;
    for (uint32_t kg = 0U; kg < 8U; ++kg) {
        const size_t k_off = static_cast<size_t>(kg) * 12ULL;
        const uint64_t s0 = fp_to_signed_bytes(src_u64[k_off + 0ULL]);
        const uint64_t s1 = fp_to_signed_bytes(src_u64[k_off + 3ULL]);
        const uint64_t s2 = fp_to_signed_bytes(src_u64[k_off + 6ULL]);
        const uint64_t s3 = fp_to_signed_bytes(src_u64[k_off + 9ULL]);
        uint32_t p0, p1, p2, p3, p4, p5, p6, p7;
        pack_4u64_to_8planes(s0, s1, s2, s3, p0, p1, p2, p3, p4, p5, p6, p7);
        d_B_planes[base + 0ULL * 64ULL + kg] = p0;
        d_B_planes[base + 1ULL * 64ULL + kg] = p1;
        d_B_planes[base + 2ULL * 64ULL + kg] = p2;
        d_B_planes[base + 3ULL * 64ULL + kg] = p3;
        d_B_planes[base + 4ULL * 64ULL + kg] = p4;
        d_B_planes[base + 5ULL * 64ULL + kg] = p5;
        d_B_planes[base + 6ULL * 64ULL + kg] = p6;
        d_B_planes[base + 7ULL * 64ULL + kg] = p7;
    }
}

// Narrow-Codec 16-Tile-Per-Block Kronecker TensorDot IMMA kernel (active_bits >= 12):
// Contracts 4096-aligned compact tiles directly against 2*n_blks ExtField queries in ONE HBM3 pass!
// ImmaCodecRun.exp_base holds starting tile_hi index (in [0, n_hi12)), incremented by +1 per 4096-tile.
template <FpCodec kCodec>
__global__ __launch_bounds__(128, 2)
void imma_tensor_dots_compact_kernel(const ImmaCodecRun* __restrict__ d_runs,
                                     uint32_t num_runs,
                                     uint64_t total_tiles,
                                     uint32_t groups_per_block,
                                     const uint32_t* __restrict__ d_B_planes,
                                     const ExtField* __restrict__ d_eq_hi12,
                                     uint64_t n_hi12,
                                     const uint32_t* __restrict__ d_orig_qis,
                                     uint32_t batch_q,
                                     uint32_t n_blks,
                                     uint64_t m_rows,
                                     ExtField* __restrict__ d_all_dots) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr uint32_t kPlanes = codec_imma_planes(kCodec);
    constexpr size_t kWidth = codec_imma_elem_width(kCodec);
    __shared__ uint32_t sA[kPlanes][16][9];
    __shared__ const uint8_t* s_tile_ptr[16];
    __shared__ uint32_t s_tile_row[16];
    __shared__ uint32_t s_tile_len[16];
    __shared__ uint64_t s_tile_hi[16];
    __shared__ uint32_t s_uniform_row;

    const uint64_t total_groups = (total_tiles + 15ULL) >> 4U;
    const uint64_t group_begin = static_cast<uint64_t>(blockIdx.x) * static_cast<uint64_t>(groups_per_block);
    if (group_begin >= total_groups) return;
    const uint64_t group_end = (group_begin + static_cast<uint64_t>(groups_per_block) < total_groups)
                                   ? (group_begin + static_cast<uint64_t>(groups_per_block))
                                   : total_groups;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp_id = tid >> 5U;
    const uint32_t lane = tid & 31U;
    const uint32_t g_id = lane >> 2U;
    const uint32_t t_grp = lane & 3U;
    const uint32_t n_blk = blockIdx.y * kImmaQueryWarps + warp_id;
    const uint32_t qb = (n_blk << 1U) + (t_grp >> 1U);
    const bool is_even_t = ((t_grp & 1U) == 0U);
    const uint32_t orig_qi = (n_blk < n_blks && is_even_t && qb < batch_q) ? d_orig_qis[qb] : 0U;

    uint32_t pending_row = UINT32_MAX;
    ExtField acc_e = ExtField::zero();

    for (uint64_t grp = group_begin; grp < group_end; ++grp) {
        if (tid < 16U) {
            const uint64_t global_t = (grp << 4U) + static_cast<uint64_t>(tid);
            uint32_t my_len = 0U;
            uint32_t my_row = 0U;
            if (global_t < total_tiles) {
                uint32_t lo = 0U, hi = num_runs;
                while (lo < hi) {
                    const uint32_t mid = lo + ((hi - lo) >> 1U);
                    if (global_t < d_runs[mid].end_tile) hi = mid;
                    else lo = mid + 1U;
                }
                const ImmaCodecRun run = d_runs[lo];
                const uint64_t prev_end = (lo == 0U) ? 0ULL : d_runs[lo - 1U].end_tile;
                const uint64_t local_t = global_t - prev_end;
                const uint64_t dr = local_t / static_cast<uint64_t>(run.tiles_per_row);
                const uint64_t dt = local_t - dr * static_cast<uint64_t>(run.tiles_per_row);
                const uint64_t col_in_run = dt * static_cast<uint64_t>(kImmaTileK);
                my_len = kImmaTileK;
                my_row = run.start_row + static_cast<uint32_t>(dr);
                s_tile_ptr[tid] = run.base_ptr + (dr * run.row_stride_elems + col_in_run) * kWidth;
                s_tile_row[tid] = my_row;
                s_tile_len[tid] = my_len;
                s_tile_hi[tid] = run.exp_base + dt;
            } else {
                s_tile_ptr[tid] = nullptr;
                s_tile_row[tid] = 0U;
                s_tile_len[tid] = 0U;
                s_tile_hi[tid] = 0ULL;
            }
            const uint32_t r0_bcast = __shfl_sync(0xFFFFU, my_row, 0, 16);
            const bool match = (my_len == 0U) || (my_row == r0_bcast);
            const uint32_t mask = __ballot_sync(0xFFFFU, match);
            if (tid == 0U) {
                s_uniform_row = ((mask & 0xFFFFU) == 0xFFFFU && my_len > 0U) ? r0_bcast : UINT32_MAX;
            }
        }
        __syncthreads();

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
            const uint32_t load_r = tid >> 3U;
            const uint32_t load_kg = tid & 7U;
            const uint32_t gk = (kt << 5U) + (load_kg << 2U);
            imma_load_4_compact_to_sA<kCodec, kPlanes>(
                s_tile_ptr[load_r], gk, s_tile_len[load_r], sA, load_r, load_kg);
            __syncthreads();

            if (n_blk < n_blks) {
                const size_t v_base = (static_cast<size_t>(kt) * n_blks + n_blk) * 512ULL +
                                      static_cast<size_t>(g_id) * 8ULL;
                const uint32_t b0_0 = d_B_planes[v_base + 0ULL * 64ULL + t_grp];
                const uint32_t b1_0 = d_B_planes[v_base + 0ULL * 64ULL + 4U + t_grp];
                const uint32_t b0_1 = d_B_planes[v_base + 1ULL * 64ULL + t_grp];
                const uint32_t b1_1 = d_B_planes[v_base + 1ULL * 64ULL + 4U + t_grp];
                const uint32_t b0_2 = d_B_planes[v_base + 2ULL * 64ULL + t_grp];
                const uint32_t b1_2 = d_B_planes[v_base + 2ULL * 64ULL + 4U + t_grp];
                const uint32_t b0_3 = d_B_planes[v_base + 3ULL * 64ULL + t_grp];
                const uint32_t b1_3 = d_B_planes[v_base + 3ULL * 64ULL + 4U + t_grp];
                const uint32_t b0_4 = d_B_planes[v_base + 4ULL * 64ULL + t_grp];
                const uint32_t b1_4 = d_B_planes[v_base + 4ULL * 64ULL + 4U + t_grp];
                const uint32_t b0_5 = d_B_planes[v_base + 5ULL * 64ULL + t_grp];
                const uint32_t b1_5 = d_B_planes[v_base + 5ULL * 64ULL + 4U + t_grp];
                const uint32_t b0_6 = d_B_planes[v_base + 6ULL * 64ULL + t_grp];
                const uint32_t b1_6 = d_B_planes[v_base + 6ULL * 64ULL + 4U + t_grp];
                const uint32_t b0_7 = d_B_planes[v_base + 7ULL * 64ULL + t_grp];
                const uint32_t b1_7 = d_B_planes[v_base + 7ULL * 64ULL + 4U + t_grp];

                #define PCS_TDOT_IMMA_ROW(I, D0, D1, D2, D3, D4, D5, D6, D7) do {                           \
                    const uint32_t a0 = sA[(I)][g_id][t_grp];                                                \
                    const uint32_t a1 = sA[(I)][g_id + 8U][t_grp];                                           \
                    const uint32_t a2 = sA[(I)][g_id][4U + t_grp];                                           \
                    const uint32_t a3 = sA[(I)][g_id + 8U][4U + t_grp];                                      \
                    if constexpr (codec_imma_plane_is_signed(kCodec, (I))) {                                 \
                        mma_acc_m16n8k32_s8_s8_pcs((D0)[0], (D0)[1], (D0)[2], (D0)[3], a0, a1, a2, a3, b0_0, b1_0); \
                        mma_acc_m16n8k32_s8_s8_pcs((D1)[0], (D1)[1], (D1)[2], (D1)[3], a0, a1, a2, a3, b0_1, b1_1); \
                        mma_acc_m16n8k32_s8_s8_pcs((D2)[0], (D2)[1], (D2)[2], (D2)[3], a0, a1, a2, a3, b0_2, b1_2); \
                        mma_acc_m16n8k32_s8_s8_pcs((D3)[0], (D3)[1], (D3)[2], (D3)[3], a0, a1, a2, a3, b0_3, b1_3); \
                        mma_acc_m16n8k32_s8_s8_pcs((D4)[0], (D4)[1], (D4)[2], (D4)[3], a0, a1, a2, a3, b0_4, b1_4); \
                        mma_acc_m16n8k32_s8_s8_pcs((D5)[0], (D5)[1], (D5)[2], (D5)[3], a0, a1, a2, a3, b0_5, b1_5); \
                        mma_acc_m16n8k32_s8_s8_pcs((D6)[0], (D6)[1], (D6)[2], (D6)[3], a0, a1, a2, a3, b0_6, b1_6); \
                        mma_acc_m16n8k32_s8_s8_pcs((D7)[0], (D7)[1], (D7)[2], (D7)[3], a0, a1, a2, a3, b0_7, b1_7); \
                    } else {                                                                                 \
                        mma_acc_m16n8k32_u8_s8_pcs((D0)[0], (D0)[1], (D0)[2], (D0)[3], a0, a1, a2, a3, b0_0, b1_0); \
                        mma_acc_m16n8k32_u8_s8_pcs((D1)[0], (D1)[1], (D1)[2], (D1)[3], a0, a1, a2, a3, b0_1, b1_1); \
                        mma_acc_m16n8k32_u8_s8_pcs((D2)[0], (D2)[1], (D2)[2], (D2)[3], a0, a1, a2, a3, b0_2, b1_2); \
                        mma_acc_m16n8k32_u8_s8_pcs((D3)[0], (D3)[1], (D3)[2], (D3)[3], a0, a1, a2, a3, b0_3, b1_3); \
                        mma_acc_m16n8k32_u8_s8_pcs((D4)[0], (D4)[1], (D4)[2], (D4)[3], a0, a1, a2, a3, b0_4, b1_4); \
                        mma_acc_m16n8k32_u8_s8_pcs((D5)[0], (D5)[1], (D5)[2], (D5)[3], a0, a1, a2, a3, b0_5, b1_5); \
                        mma_acc_m16n8k32_u8_s8_pcs((D6)[0], (D6)[1], (D6)[2], (D6)[3], a0, a1, a2, a3, b0_6, b1_6); \
                        mma_acc_m16n8k32_u8_s8_pcs((D7)[0], (D7)[1], (D7)[2], (D7)[3], a0, a1, a2, a3, b0_7, b1_7); \
                    }                                                                                        \
                } while (0)

                if constexpr (kPlanes >= 1U) PCS_TDOT_IMMA_ROW(0, d0, d1, d2, d3, d4, d5, d6, d7);
                if constexpr (kPlanes >= 2U) PCS_TDOT_IMMA_ROW(1, d1, d2, d3, d4, d5, d6, d7, d8);
                if constexpr (kPlanes >= 3U) PCS_TDOT_IMMA_ROW(2, d2, d3, d4, d5, d6, d7, d8, d9);
                if constexpr (kPlanes >= 4U) PCS_TDOT_IMMA_ROW(3, d3, d4, d5, d6, d7, d8, d9, d10);
                if constexpr (kPlanes >= 5U) PCS_TDOT_IMMA_ROW(4, d4, d5, d6, d7, d8, d9, d10, d11);
                if constexpr (kPlanes >= 6U) PCS_TDOT_IMMA_ROW(5, d5, d6, d7, d8, d9, d10, d11, d12);
                if constexpr (kPlanes >= 7U) PCS_TDOT_IMMA_ROW(6, d6, d7, d8, d9, d10, d11, d12, d13);
                if constexpr (kPlanes >= 8U) PCS_TDOT_IMMA_ROW(7, d7, d8, d9, d10, d11, d12, d13, d14);
                #undef PCS_TDOT_IMMA_ROW
            }
            __syncthreads();
        }

        if (n_blk < n_blks) {
            const uint32_t len_a = s_tile_len[g_id];
            const uint32_t len_b = s_tile_len[g_id + 8U];

            Fp v0 = Fp::zero(), v1 = Fp::zero(), v2 = Fp::zero(), v3 = Fp::zero();
            if (len_a > 0U && qb < batch_q) {
                v0 = recombine_15diags_mod_p(
                    d0[0], d1[0], d2[0], d3[0], d4[0], d5[0], d6[0], d7[0],
                    (kPlanes >= 2U) ? d8[0] : 0, (kPlanes >= 3U) ? d9[0] : 0,
                    (kPlanes >= 4U) ? d10[0] : 0, (kPlanes >= 5U) ? d11[0] : 0,
                    (kPlanes >= 6U) ? d12[0] : 0, (kPlanes >= 7U) ? d13[0] : 0,
                    (kPlanes >= 8U) ? d14[0] : 0);
                if (is_even_t) {
                    v1 = recombine_15diags_mod_p(
                        d0[1], d1[1], d2[1], d3[1], d4[1], d5[1], d6[1], d7[1],
                        (kPlanes >= 2U) ? d8[1] : 0, (kPlanes >= 3U) ? d9[1] : 0,
                        (kPlanes >= 4U) ? d10[1] : 0, (kPlanes >= 5U) ? d11[1] : 0,
                        (kPlanes >= 6U) ? d12[1] : 0, (kPlanes >= 7U) ? d13[1] : 0,
                        (kPlanes >= 8U) ? d14[1] : 0);
                }
            }
            if (len_b > 0U && qb < batch_q) {
                v2 = recombine_15diags_mod_p(
                    d0[2], d1[2], d2[2], d3[2], d4[2], d5[2], d6[2], d7[2],
                    (kPlanes >= 2U) ? d8[2] : 0, (kPlanes >= 3U) ? d9[2] : 0,
                    (kPlanes >= 4U) ? d10[2] : 0, (kPlanes >= 5U) ? d11[2] : 0,
                    (kPlanes >= 6U) ? d12[2] : 0, (kPlanes >= 7U) ? d13[2] : 0,
                    (kPlanes >= 8U) ? d14[2] : 0);
                if (is_even_t) {
                    v3 = recombine_15diags_mod_p(
                        d0[3], d1[3], d2[3], d3[3], d4[3], d5[3], d6[3], d7[3],
                        (kPlanes >= 2U) ? d8[3] : 0, (kPlanes >= 3U) ? d9[3] : 0,
                        (kPlanes >= 4U) ? d10[3] : 0, (kPlanes >= 5U) ? d11[3] : 0,
                        (kPlanes >= 6U) ? d12[3] : 0, (kPlanes >= 7U) ? d13[3] : 0,
                        (kPlanes >= 8U) ? d14[3] : 0);
                }
            }

            // Exchange c2 limb from odd t_grp (1 -> 0, 3 -> 2) within identical g_id.
            const uint64_t u2_a_raw = __shfl_xor_sync(0xFFFFFFFFU, v0.v, 1);
            const uint64_t u2_b_raw = __shfl_xor_sync(0xFFFFFFFFU, v2.v, 1);

            ExtField e_a = ExtField::zero();
            ExtField e_b = ExtField::zero();
            if (is_even_t && qb < batch_q) {
                if (len_a > 0U) {
                    const ExtField eh = d_eq_hi12[static_cast<size_t>(qb) * n_hi12 + s_tile_hi[g_id]];
                    e_a = ExtField(v0, v1, Fp::from_raw_unchecked(u2_a_raw)) * eh;
                }
                if (len_b > 0U) {
                    const ExtField eh = d_eq_hi12[static_cast<size_t>(qb) * n_hi12 + s_tile_hi[g_id + 8U]];
                    e_b = ExtField(v2, v3, Fp::from_raw_unchecked(u2_b_raw)) * eh;
                }
            }

            const uint32_t urow = s_uniform_row;
            if (urow != UINT32_MAX) {
                ExtField esum = e_a + e_b;
                esum.c0 += Fp::from_raw_unchecked(__shfl_down_sync(0xFFFFFFFFU, esum.c0.v, 16));
                esum.c1 += Fp::from_raw_unchecked(__shfl_down_sync(0xFFFFFFFFU, esum.c1.v, 16));
                esum.c2 += Fp::from_raw_unchecked(__shfl_down_sync(0xFFFFFFFFU, esum.c2.v, 16));
                esum.c0 += Fp::from_raw_unchecked(__shfl_down_sync(0xFFFFFFFFU, esum.c0.v, 8));
                esum.c1 += Fp::from_raw_unchecked(__shfl_down_sync(0xFFFFFFFFU, esum.c1.v, 8));
                esum.c2 += Fp::from_raw_unchecked(__shfl_down_sync(0xFFFFFFFFU, esum.c2.v, 8));
                esum.c0 += Fp::from_raw_unchecked(__shfl_down_sync(0xFFFFFFFFU, esum.c0.v, 4));
                esum.c1 += Fp::from_raw_unchecked(__shfl_down_sync(0xFFFFFFFFU, esum.c1.v, 4));
                esum.c2 += Fp::from_raw_unchecked(__shfl_down_sync(0xFFFFFFFFU, esum.c2.v, 4));
                if (g_id == 0U && is_even_t && qb < batch_q) {
                    if (pending_row == urow) {
                        acc_e += esum;
                    } else {
                        if (pending_row != UINT32_MAX) {
                            ExtField* dst = d_all_dots + static_cast<size_t>(orig_qi) * m_rows + pending_row;
                            atomic_add_fp(&dst->c0, acc_e.c0);
                            atomic_add_fp(&dst->c1, acc_e.c1);
                            atomic_add_fp(&dst->c2, acc_e.c2);
                        }
                        pending_row = urow;
                        acc_e = esum;
                    }
                }
            } else {
                if (g_id == 0U && is_even_t && qb < batch_q && pending_row != UINT32_MAX) {
                    ExtField* dst = d_all_dots + static_cast<size_t>(orig_qi) * m_rows + pending_row;
                    atomic_add_fp(&dst->c0, acc_e.c0);
                    atomic_add_fp(&dst->c1, acc_e.c1);
                    atomic_add_fp(&dst->c2, acc_e.c2);
                    pending_row = UINT32_MAX;
                    acc_e = ExtField::zero();
                }
                if (is_even_t && qb < batch_q) {
                    if (len_a > 0U) {
                        ExtField* dst = d_all_dots + static_cast<size_t>(orig_qi) * m_rows + s_tile_row[g_id];
                        atomic_add_fp(&dst->c0, e_a.c0);
                        atomic_add_fp(&dst->c1, e_a.c1);
                        atomic_add_fp(&dst->c2, e_a.c2);
                    }
                    if (len_b > 0U) {
                        ExtField* dst = d_all_dots + static_cast<size_t>(orig_qi) * m_rows + s_tile_row[g_id + 8U];
                        atomic_add_fp(&dst->c0, e_b.c0);
                        atomic_add_fp(&dst->c1, e_b.c1);
                        atomic_add_fp(&dst->c2, e_b.c2);
                    }
                }
            }
        }
        __syncthreads();
    }

    if (n_blk < n_blks && g_id == 0U && is_even_t && qb < batch_q && pending_row != UINT32_MAX) {
        ExtField* dst = d_all_dots + static_cast<size_t>(orig_qi) * m_rows + pending_row;
        atomic_add_fp(&dst->c0, acc_e.c0);
        atomic_add_fp(&dst->c1, acc_e.c1);
        atomic_add_fp(&dst->c2, acc_e.c2);
    }
#else
    (void)d_runs; (void)num_runs; (void)total_tiles; (void)groups_per_block;
    (void)d_B_planes; (void)d_eq_hi12; (void)n_hi12; (void)d_orig_qis;
    (void)batch_q; (void)n_blks; (void)m_rows; (void)d_all_dots;
#endif
}

// Scalar exact fallback for partial/boundary compact slices in IMMA TensorDot (zero alignment assumptions).
struct TensorDotPartialSpan {
    const uint8_t* ptr;
    uint32_t row;
    uint32_t tile_hi;
    uint32_t lo_start;
    uint32_t len;
    FpCodec codec;
};

__global__ __launch_bounds__(256)
void tensor_dot_partial_spans_kernel(const TensorDotPartialSpan* __restrict__ d_spans,
                                                uint32_t num_spans,
                                                const ExtField* __restrict__ d_eq_lo12,
                                                const ExtField* __restrict__ d_eq_hi12,
                                                uint64_t n_hi12,
                                                const uint32_t* __restrict__ d_orig_qis,
                                                uint32_t batch_q,
                                                uint64_t m_rows,
                                                ExtField* __restrict__ d_all_dots) {
    const uint32_t si = blockIdx.x;
    const uint32_t qb = blockIdx.y;
    if (si >= num_spans || qb >= batch_q) return;
    const TensorDotPartialSpan sp = d_spans[si];
    const ExtField* eq_lo = d_eq_lo12 + static_cast<size_t>(qb) * kImmaTileK + sp.lo_start;
    detail::WideAcc a0{}, a1{}, a2{};
    for (uint32_t j = threadIdx.x; j < sp.len; j += blockDim.x) {
        const uint64_t v = decode_compact_value(sp.ptr, j, sp.codec);
        const ExtField el = eq_lo[j];
        a0.add_mul(el.c0.v, v);
        a1.add_mul(el.c1.v, v);
        a2.add_mul(el.c2.v, v);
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
            const ExtField contrib = v * d_eq_hi12[static_cast<size_t>(qb) * n_hi12 + sp.tile_hi];
            ExtField* dst = d_all_dots + static_cast<size_t>(d_orig_qis[qb]) * m_rows + sp.row;
            atomic_add_fp(&dst->c0, contrib.c0);
            atomic_add_fp(&dst->c1, contrib.c1);
            atomic_add_fp(&dst->c2, contrib.c2);
        }
    }
}

// Coalesced 5-ExtField-Tile (15 limb-row) Hopper INT8 IMMA Kronecker TensorDot kernel (active_bits >= 12):
// Contracts up to 64 ExtField queries simultaneously in ONE HBM3 sweep with LDG.128 & exact X^u (X^3=2) rotation!
__global__ __launch_bounds__(128, 2)
void imma_tensor_dots_ext_kernel(const ExtField* __restrict__ d_ext_base,
                                 uint64_t row_stride_elems,
                                 uint32_t start_row,
                                 uint32_t cnt_rows,
                                 uint64_t tile_hi_base,
                                 uint64_t tiles_per_row,
                                 uint32_t groups_per_block,
                                 const uint32_t* __restrict__ d_B_planes,
                                 const ExtField* __restrict__ d_eq_hi12,
                                 uint64_t n_hi12,
                                 const uint32_t* __restrict__ d_orig_qis,
                                 uint32_t batch_q,
                                 uint32_t n_blks,
                                 uint64_t m_rows,
                                 ExtField* __restrict__ d_all_dots) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    __shared__ uint64_t s_ext[5][96];
    __shared__ uint32_t sA[8][16][9];
    __shared__ const ExtField* s_ext_ptr[5];
    __shared__ uint32_t s_ext_row[5];
    __shared__ uint32_t s_ext_len[5];
    __shared__ uint64_t s_ext_hi[5];
    __shared__ uint32_t s_uniform_row;

    const uint64_t total_ext_tiles = static_cast<uint64_t>(cnt_rows) * tiles_per_row;
    const uint64_t total_groups = (total_ext_tiles + 4ULL) / 5ULL;
    const uint64_t group_begin = static_cast<uint64_t>(blockIdx.x) * static_cast<uint64_t>(groups_per_block);
    if (group_begin >= total_groups) return;
    const uint64_t group_end = (group_begin + static_cast<uint64_t>(groups_per_block) < total_groups)
                                   ? (group_begin + static_cast<uint64_t>(groups_per_block))
                                   : total_groups;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp_id = tid >> 5U;
    const uint32_t lane = tid & 31U;
    const uint32_t g_id = lane >> 2U;
    const uint32_t t_grp = lane & 3U;
    const uint32_t n_blk = blockIdx.y * kImmaQueryWarps + warp_id;
    const uint32_t qb = (n_blk << 1U) + (t_grp >> 1U);
    const bool is_even_t = ((t_grp & 1U) == 0U);
    const uint32_t orig_qi = (n_blk < n_blks && is_even_t && qb < batch_q) ? d_orig_qis[qb] : 0U;

    const uint32_t ti_a = g_id / 3U;
    const uint32_t limb_a = g_id - ti_a * 3U;
    const bool valid_b = (g_id < 7U);
    const uint32_t ti_b = valid_b ? ((g_id + 8U) / 3U) : 0U;
    const uint32_t limb_b = valid_b ? ((g_id + 8U) - ti_b * 3U) : 0U;

    uint32_t pending_row = UINT32_MAX;
    ExtField acc_e = ExtField::zero();

    for (uint64_t grp = group_begin; grp < group_end; ++grp) {
        if (tid < 5U) {
            const uint64_t global_et = grp * 5ULL + static_cast<uint64_t>(tid);
            if (global_et < total_ext_tiles) {
                const uint64_t dr = global_et / tiles_per_row;
                const uint64_t dt = global_et - dr * tiles_per_row;
                s_ext_ptr[tid] = d_ext_base + dr * row_stride_elems + dt * static_cast<uint64_t>(kImmaTileK);
                s_ext_row[tid] = start_row + static_cast<uint32_t>(dr);
                s_ext_len[tid] = kImmaTileK;
                s_ext_hi[tid] = tile_hi_base + dt;
            } else {
                s_ext_ptr[tid] = nullptr;
                s_ext_row[tid] = 0U;
                s_ext_len[tid] = 0U;
                s_ext_hi[tid] = 0ULL;
            }
        }
        __syncthreads();
        if (tid == 0U) {
            uint32_t urow = (s_ext_len[0] > 0U) ? s_ext_row[0] : UINT32_MAX;
            #pragma unroll
            for (uint32_t i = 1U; i < 5U; ++i) {
                if (s_ext_len[i] > 0U && s_ext_row[i] != urow) urow = UINT32_MAX;
            }
            s_uniform_row = urow;
        }
        __syncthreads();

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
            imma_load_5ext_tiles_to_sA(s_ext_ptr, s_ext_len, kt << 5U, s_ext, sA, tid);

            if (n_blk < n_blks) {
                const size_t v_base = (static_cast<size_t>(kt) * n_blks + n_blk) * 512ULL +
                                      static_cast<size_t>(g_id) * 8ULL;
                const uint32_t b0_0 = d_B_planes[v_base + 0ULL * 64ULL + t_grp];
                const uint32_t b1_0 = d_B_planes[v_base + 0ULL * 64ULL + 4U + t_grp];
                const uint32_t b0_1 = d_B_planes[v_base + 1ULL * 64ULL + t_grp];
                const uint32_t b1_1 = d_B_planes[v_base + 1ULL * 64ULL + 4U + t_grp];
                const uint32_t b0_2 = d_B_planes[v_base + 2ULL * 64ULL + t_grp];
                const uint32_t b1_2 = d_B_planes[v_base + 2ULL * 64ULL + 4U + t_grp];
                const uint32_t b0_3 = d_B_planes[v_base + 3ULL * 64ULL + t_grp];
                const uint32_t b1_3 = d_B_planes[v_base + 3ULL * 64ULL + 4U + t_grp];
                const uint32_t b0_4 = d_B_planes[v_base + 4ULL * 64ULL + t_grp];
                const uint32_t b1_4 = d_B_planes[v_base + 4ULL * 64ULL + 4U + t_grp];
                const uint32_t b0_5 = d_B_planes[v_base + 5ULL * 64ULL + t_grp];
                const uint32_t b1_5 = d_B_planes[v_base + 5ULL * 64ULL + 4U + t_grp];
                const uint32_t b0_6 = d_B_planes[v_base + 6ULL * 64ULL + t_grp];
                const uint32_t b1_6 = d_B_planes[v_base + 6ULL * 64ULL + 4U + t_grp];
                const uint32_t b0_7 = d_B_planes[v_base + 7ULL * 64ULL + t_grp];
                const uint32_t b1_7 = d_B_planes[v_base + 7ULL * 64ULL + 4U + t_grp];

                #define PCS_TDOT_EXT_IMMA_ROW(I, D0, D1, D2, D3, D4, D5, D6, D7) do {                    \
                    const uint32_t a0 = sA[(I)][g_id][t_grp];                                            \
                    const uint32_t a1 = sA[(I)][g_id + 8U][t_grp];                                       \
                    const uint32_t a2 = sA[(I)][g_id][4U + t_grp];                                       \
                    const uint32_t a3 = sA[(I)][g_id + 8U][4U + t_grp];                                  \
                    mma_acc_m16n8k32_s8_s8_pcs((D0)[0], (D0)[1], (D0)[2], (D0)[3], a0, a1, a2, a3, b0_0, b1_0); \
                    mma_acc_m16n8k32_s8_s8_pcs((D1)[0], (D1)[1], (D1)[2], (D1)[3], a0, a1, a2, a3, b0_1, b1_1); \
                    mma_acc_m16n8k32_s8_s8_pcs((D2)[0], (D2)[1], (D2)[2], (D2)[3], a0, a1, a2, a3, b0_2, b1_2); \
                    mma_acc_m16n8k32_s8_s8_pcs((D3)[0], (D3)[1], (D3)[2], (D3)[3], a0, a1, a2, a3, b0_3, b1_3); \
                    mma_acc_m16n8k32_s8_s8_pcs((D4)[0], (D4)[1], (D4)[2], (D4)[3], a0, a1, a2, a3, b0_4, b1_4); \
                    mma_acc_m16n8k32_s8_s8_pcs((D5)[0], (D5)[1], (D5)[2], (D5)[3], a0, a1, a2, a3, b0_5, b1_5); \
                    mma_acc_m16n8k32_s8_s8_pcs((D6)[0], (D6)[1], (D6)[2], (D6)[3], a0, a1, a2, a3, b0_6, b1_6); \
                    mma_acc_m16n8k32_s8_s8_pcs((D7)[0], (D7)[1], (D7)[2], (D7)[3], a0, a1, a2, a3, b0_7, b1_7); \
                } while (0)

                PCS_TDOT_EXT_IMMA_ROW(0, d0, d1, d2, d3, d4, d5, d6, d7);
                PCS_TDOT_EXT_IMMA_ROW(1, d1, d2, d3, d4, d5, d6, d7, d8);
                PCS_TDOT_EXT_IMMA_ROW(2, d2, d3, d4, d5, d6, d7, d8, d9);
                PCS_TDOT_EXT_IMMA_ROW(3, d3, d4, d5, d6, d7, d8, d9, d10);
                PCS_TDOT_EXT_IMMA_ROW(4, d4, d5, d6, d7, d8, d9, d10, d11);
                PCS_TDOT_EXT_IMMA_ROW(5, d5, d6, d7, d8, d9, d10, d11, d12);
                PCS_TDOT_EXT_IMMA_ROW(6, d6, d7, d8, d9, d10, d11, d12, d13);
                PCS_TDOT_EXT_IMMA_ROW(7, d7, d8, d9, d10, d11, d12, d13, d14);
                #undef PCS_TDOT_EXT_IMMA_ROW
            }
            __syncthreads();
        }

        if (n_blk < n_blks) {
            const uint32_t len_a = s_ext_len[ti_a];
            const uint32_t len_b = valid_b ? s_ext_len[ti_b] : 0U;

            Fp v0 = Fp::zero(), v1 = Fp::zero(), v2 = Fp::zero(), v3 = Fp::zero();
            if (len_a > 0U && qb < batch_q) {
                v0 = recombine_15diags_mod_p(
                    d0[0], d1[0], d2[0], d3[0], d4[0], d5[0], d6[0], d7[0],
                    d8[0], d9[0], d10[0], d11[0], d12[0], d13[0], d14[0]);
                if (is_even_t) {
                    v1 = recombine_15diags_mod_p(
                        d0[1], d1[1], d2[1], d3[1], d4[1], d5[1], d6[1], d7[1],
                        d8[1], d9[1], d10[1], d11[1], d12[1], d13[1], d14[1]);
                }
            }
            if (len_b > 0U && qb < batch_q) {
                v2 = recombine_15diags_mod_p(
                    d0[2], d1[2], d2[2], d3[2], d4[2], d5[2], d6[2], d7[2],
                    d8[2], d9[2], d10[2], d11[2], d12[2], d13[2], d14[2]);
                if (is_even_t) {
                    v3 = recombine_15diags_mod_p(
                        d0[3], d1[3], d2[3], d3[3], d4[3], d5[3], d6[3], d7[3],
                        d8[3], d9[3], d10[3], d11[3], d12[3], d13[3], d14[3]);
                }
            }

            const uint64_t u2_a_raw = __shfl_xor_sync(0xFFFFFFFFU, v0.v, 1);
            const uint64_t u2_b_raw = __shfl_xor_sync(0xFFFFFFFFU, v2.v, 1);

            ExtField e_a = ExtField::zero();
            ExtField e_b = ExtField::zero();
            if (is_even_t && qb < batch_q) {
                if (len_a > 0U) {
                    const ExtField eh = d_eq_hi12[static_cast<size_t>(qb) * n_hi12 + s_ext_hi[ti_a]];
                    e_a = dev_rot_ext_by_limb(v0, v1, Fp::from_raw_unchecked(u2_a_raw), limb_a) * eh;
                }
                if (len_b > 0U) {
                    const ExtField eh = d_eq_hi12[static_cast<size_t>(qb) * n_hi12 + s_ext_hi[ti_b]];
                    e_b = dev_rot_ext_by_limb(v2, v3, Fp::from_raw_unchecked(u2_b_raw), limb_b) * eh;
                }
            }

            const uint32_t urow = s_uniform_row;
            if (urow != UINT32_MAX) {
                ExtField esum = e_a + e_b;
                esum.c0 += Fp::from_raw_unchecked(__shfl_down_sync(0xFFFFFFFFU, esum.c0.v, 16));
                esum.c1 += Fp::from_raw_unchecked(__shfl_down_sync(0xFFFFFFFFU, esum.c1.v, 16));
                esum.c2 += Fp::from_raw_unchecked(__shfl_down_sync(0xFFFFFFFFU, esum.c2.v, 16));
                esum.c0 += Fp::from_raw_unchecked(__shfl_down_sync(0xFFFFFFFFU, esum.c0.v, 8));
                esum.c1 += Fp::from_raw_unchecked(__shfl_down_sync(0xFFFFFFFFU, esum.c1.v, 8));
                esum.c2 += Fp::from_raw_unchecked(__shfl_down_sync(0xFFFFFFFFU, esum.c2.v, 8));
                esum.c0 += Fp::from_raw_unchecked(__shfl_down_sync(0xFFFFFFFFU, esum.c0.v, 4));
                esum.c1 += Fp::from_raw_unchecked(__shfl_down_sync(0xFFFFFFFFU, esum.c1.v, 4));
                esum.c2 += Fp::from_raw_unchecked(__shfl_down_sync(0xFFFFFFFFU, esum.c2.v, 4));
                if (g_id == 0U && is_even_t && qb < batch_q) {
                    if (pending_row == urow) {
                        acc_e += esum;
                    } else {
                        if (pending_row != UINT32_MAX) {
                            ExtField* dst = d_all_dots + static_cast<size_t>(orig_qi) * m_rows + pending_row;
                            atomic_add_fp(&dst->c0, acc_e.c0);
                            atomic_add_fp(&dst->c1, acc_e.c1);
                            atomic_add_fp(&dst->c2, acc_e.c2);
                        }
                        pending_row = urow;
                        acc_e = esum;
                    }
                }
            } else {
                if (g_id == 0U && is_even_t && qb < batch_q && pending_row != UINT32_MAX) {
                    ExtField* dst = d_all_dots + static_cast<size_t>(orig_qi) * m_rows + pending_row;
                    atomic_add_fp(&dst->c0, acc_e.c0);
                    atomic_add_fp(&dst->c1, acc_e.c1);
                    atomic_add_fp(&dst->c2, acc_e.c2);
                    pending_row = UINT32_MAX;
                    acc_e = ExtField::zero();
                }
                if (is_even_t && qb < batch_q) {
                    if (len_a > 0U) {
                        ExtField* dst = d_all_dots + static_cast<size_t>(orig_qi) * m_rows + s_ext_row[ti_a];
                        atomic_add_fp(&dst->c0, e_a.c0);
                        atomic_add_fp(&dst->c1, e_a.c1);
                        atomic_add_fp(&dst->c2, e_a.c2);
                    }
                    if (len_b > 0U) {
                        ExtField* dst = d_all_dots + static_cast<size_t>(orig_qi) * m_rows + s_ext_row[ti_b];
                        atomic_add_fp(&dst->c0, e_b.c0);
                        atomic_add_fp(&dst->c1, e_b.c1);
                        atomic_add_fp(&dst->c2, e_b.c2);
                    }
                }
            }
        }
        __syncthreads();
    }

    if (n_blk < n_blks && g_id == 0U && is_even_t && qb < batch_q && pending_row != UINT32_MAX) {
        ExtField* dst = d_all_dots + static_cast<size_t>(orig_qi) * m_rows + pending_row;
        atomic_add_fp(&dst->c0, acc_e.c0);
        atomic_add_fp(&dst->c1, acc_e.c1);
        atomic_add_fp(&dst->c2, acc_e.c2);
    }
#else
    (void)d_ext_base; (void)row_stride_elems; (void)start_row; (void)cnt_rows;
    (void)tile_hi_base; (void)tiles_per_row; (void)groups_per_block;
    (void)d_B_planes; (void)d_eq_hi12; (void)n_hi12; (void)d_orig_qis;
    (void)batch_q; (void)n_blks; (void)m_rows; (void)d_all_dots;
#endif
}

// Exact ExtField TensorDot kernel for small spans (active_bits < 12 -> span_len <= 2048).
__global__ __launch_bounds__(256)
void tensor_dot_small_ext_kernel(const ExtField* __restrict__ d_ext_base,
                                 uint64_t row_stride_elems,
                                 uint32_t start_row,
                                 uint32_t cnt_rows,
                                 uint32_t span_len,
                                 const ExtField* __restrict__ d_eq_lo12,
                                 const uint32_t* __restrict__ d_orig_qis,
                                 uint32_t batch_q,
                                 uint64_t m_rows,
                                 ExtField* __restrict__ d_all_dots) {
    const uint32_t r_loc = blockIdx.x;
    const uint32_t qb = blockIdx.y;
    if (r_loc >= cnt_rows || qb >= batch_q) return;
    const ExtField* row_ptr = d_ext_base + static_cast<size_t>(r_loc) * row_stride_elems;
    const ExtField* eq_lo = d_eq_lo12 + static_cast<size_t>(qb) * kImmaTileK;
    ExtField local = ExtField::zero();
    for (uint32_t j = threadIdx.x; j < span_len; j += blockDim.x) {
        local += row_ptr[j] * eq_lo[j];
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
            d_all_dots[static_cast<size_t>(d_orig_qis[qb]) * m_rows + (start_row + r_loc)] = v;
        }
    }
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

// Multi-query batched Kronecker RowDots kernel (ExtField): loads each 24-byte ExtField ONCE from HBM3
// and contracts against kBatch (2 or 4) queries sharing (col_offset, log_lo, n_hi) simultaneously.
template <int kBatch>
__global__ void tensor_row_dots_ext_batched_kernel(const ExtField* __restrict__ data,
                                                   size_t row_stride,
                                                   size_t col_offset,
                                                   uint32_t log_lo,
                                                   size_t n_hi,
                                                   BatchedEqPtrs<kBatch> ptrs,
                                                   uint32_t tiles_per_row) {
    const uint32_t tile = blockIdx.x;
    const uint32_t r = blockIdx.y;
    const uint32_t n_lo = 1U << log_lo;
    const ExtField* row_ptr = data + static_cast<size_t>(r) * row_stride + col_offset;

    ExtField acc[kBatch];
    #pragma unroll
    for (int b = 0; b < kBatch; ++b) {
        acc[b] = ExtField::zero();
    }
    if (threadIdx.x < n_lo) {
        for (size_t hi = tile; hi < n_hi; hi += tiles_per_row) {
            const ExtField val = row_ptr[(hi << log_lo) + threadIdx.x];
            #pragma unroll
            for (int b = 0; b < kBatch; ++b) {
                acc[b] += ptrs.eq_hi[b][hi] * val;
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
            local = acc[b] * ptrs.eq_lo[b][threadIdx.x];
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

template <int kBatch>
struct QColBatchPtrs {
    const ExtField* eq_lo[kBatch];
    const ExtField* eq_hi[kBatch];
};

// Batched L1-cached Kronecker q_col accumulator (up to 8x less d_q_col HBM3 traffic, 0 B SMEM, 0 B spills):
// Caller rounds gridDim.x to a multiple of 4 (<= 65532) whenever total_len > 256, so stride = gridDim.x * 256
// is a multiple of 1024 >= (1U << log_lo) and lo = (tid & lo_mask) is 100% loop-invariant per thread.
template <int kBatch, bool kOverwrite>
__global__ __launch_bounds__(256)
void accum_folded_tensor_q_col_batched_kernel(ExtField* __restrict__ d_q_col,
                                              size_t col_offset,
                                              uint32_t log_lo,
                                              size_t total_len,
                                              QColBatchPtrs<kBatch> ptrs) {
    const size_t tid = static_cast<size_t>(blockIdx.x) * 256ULL + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * 256ULL;
    const uint32_t lo_mask = (1U << log_lo) - 1U;
    const uint32_t lo = static_cast<uint32_t>(tid) & lo_mask;

    for (size_t c = tid; c < total_len; c += stride) {
        const size_t hi = c >> log_lo;
        ExtField acc = ExtField::zero();
        #pragma unroll
        for (int b = 0; b < kBatch; ++b) {
            acc += ptrs.eq_hi[b][hi] * ptrs.eq_lo[b][lo];
        }
        if constexpr (kOverwrite) {
            d_q_col[col_offset + c] = acc;
        } else {
            d_q_col[col_offset + c] += acc;
        }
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

// Coalesced SMEM-tiled stride-F deinterleave for a single vector (u_cur OR q_cur):
//   dst[s * l_next + c] = src[c * F + s], handles arbitrary l_next >= 1 (including l_next % 16 != 0!).
__global__ __launch_bounds__(256) void cs_deinterleave_single_tiled16_kernel(
    const ExtField* __restrict__ src,
    size_t l_next,
    uint32_t log_f,
    ExtField* __restrict__ dst) {
    __shared__ ExtField s_tile[16][17];
    const uint32_t F = 1U << log_f;
    const uint32_t f_mask = F - 1U;
    const uint32_t tile_elems = 16U * F;
    const size_t num_tiles = (l_next + 15ULL) >> 4U;

    for (size_t tile = blockIdx.x; tile < num_tiles; tile += gridDim.x) {
        const size_t c_base = tile << 4U;
        const size_t in_base = c_base << log_f;
        const uint32_t c_cnt = static_cast<uint32_t>(
            (l_next - c_base < 16ULL) ? (l_next - c_base) : 16ULL);
        const uint32_t valid_elems = c_cnt << log_f;

        if (threadIdx.x < valid_elems) {
            const uint32_t c_loc = threadIdx.x >> log_f;
            const uint32_t s = threadIdx.x & f_mask;
            s_tile[c_loc][s] = src[in_base + threadIdx.x];
        }
        __syncthreads();
        if (threadIdx.x < tile_elems) {
            const uint32_t s = threadIdx.x >> 4U;
            const uint32_t c_loc = threadIdx.x & 15U;
            if (c_loc < c_cnt) {
                dst[static_cast<size_t>(s) * l_next + c_base + c_loc] = s_tile[c_loc][s];
            }
        }
        __syncthreads();
    }
}

__global__ __launch_bounds__(256) void cs_deinterleave_single_generic_kernel(
    const ExtField* __restrict__ src,
    size_t l_next,
    uint32_t F,
    ExtField* __restrict__ dst) {
    const size_t total = static_cast<size_t>(F) * l_next;
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t idx = tid; idx < total; idx += stride) {
        const size_t s = idx / l_next;
        const size_t c = idx - s * l_next;
        dst[idx] = src[c * F + s];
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

__global__ __launch_bounds__(256) void cs_fold_rows_kernel(const ExtField* __restrict__ u_src,
                                                           const ExtField* __restrict__ q_src,
                                                           uint32_t half_rows,
                                                           size_t k_next,
                                                           ExtField gb,
                                                           ExtField* __restrict__ u_dst,
                                                           ExtField* __restrict__ q_dst) {
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t c = tid; c < k_next; c += stride) {
        for (uint32_t idx = 0U; idx < half_rows; ++idx) {
            const size_t o0 = static_cast<size_t>(2U * idx) * k_next + c;
            const size_t o1 = static_cast<size_t>(2U * idx + 1U) * k_next + c;
            const size_t dst = static_cast<size_t>(idx) * k_next + c;
            const ExtField u0 = u_src[o0];
            const ExtField u1 = u_src[o1];
            const ExtField q0 = q_src[o0];
            const ExtField q1 = q_src[o1];
            u_dst[dst] = u0 + gb * (u1 - u0);
            q_dst[dst] = q0 + gb * (q1 - q0);
        }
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

// GPU TreeKeep Half-Merkle in-place reducer:
// Input: d_buf (size n_code * 32B) holds n_code leaf digests [0..n_code-1].
// Output: d_buf[1..n_code-1] holds the exact upper half of the 1-indexed binary Merkle heap
// (d_buf[n_code/2 + i] = hash(leaf[2*i], leaf[2*i+1]), ..., d_buf[1] = root, d_buf[0] = 0).
Digest256 build_merkle_half_inplace_device(uint8_t* d_buf, uint64_t n_code) {
    ARCHZKP_CHECK(n_code >= 2ULL && is_pow2_u64(n_code));
    const uint64_t half = n_code >> 1U;
    // Seed only the final <= 32 MiB chunk through d_tmp; all earlier batches have
    // 2 * i_done <= half + (i_done - cnt) <=> cnt <= done, so source [2*i0, 2*i_done)
    // and destination [half+i0, half+i_done) are strictly disjoint for direct writes!
    uint64_t seed = std::min<uint64_t>(half, 1ULL << 20);  // <= 32 MiB tmp
    const uint64_t free_vram = static_cast<uint64_t>(cuda_query_free_vram_bytes());
    while (seed > (1ULL << 14) && (seed * 32ULL + (64ULL << 20)) > free_vram) {
        seed >>= 1U;
    }
    {
        DeviceBuf<uint8_t> d_tmp(static_cast<size_t>(seed) * 32ULL, "malloc treekeep half tmp");
        const uint64_t i0 = half - seed;
        const unsigned grid = static_cast<unsigned>((seed + 255ULL) / 256ULL);
        merkle_reduce_leaf_pair_pcs_kernel<<<grid, 256>>>(
            reinterpret_cast<const uint32_t*>(d_buf + (2ULL * i0) * 32ULL),
            seed,
            reinterpret_cast<uint32_t*>(d_tmp.get()));
        check_cuda(cudaGetLastError(), "merkle_reduce_leaf_pair_pcs_kernel seed");
        check_cuda(cudaMemcpyAsync(d_buf + (half + i0) * 32ULL, d_tmp.get(),
                                   static_cast<size_t>(seed) * 32ULL, cudaMemcpyDeviceToDevice, 0),
                   "D2D treekeep half seed");
        check_cuda(cudaStreamSynchronize(0), "sync treekeep half seed");
    }
    uint64_t done = seed;
    while (done < half) {
        const uint64_t i_done = half - done;
        const uint64_t cnt = std::min<uint64_t>(done, i_done);
        const uint64_t i0 = i_done - cnt;
        const unsigned grid = static_cast<unsigned>((cnt + 255ULL) / 256ULL);
        merkle_reduce_leaf_pair_pcs_kernel<<<grid, 256>>>(
            reinterpret_cast<const uint32_t*>(d_buf + (2ULL * i0) * 32ULL),
            cnt,
            reinterpret_cast<uint32_t*>(d_buf + (half + i0) * 32ULL));
        check_cuda(cudaGetLastError(), "merkle_reduce_leaf_pair_pcs_kernel direct");
        done += cnt;
    }
    return build_merkle_inplace_device(d_buf, half);
}

using detail::HostMerkleTiles;
constexpr size_t kHostMerkleBatchLeaves = size_t(1) << 23U;

std::shared_ptr<HostMerkleTiles> allocate_host_merkle_tiles(size_t n_code) {
    auto tiles = std::make_shared<HostMerkleTiles>();
    tiles->leaves = AlignedDigestBuffer(n_code, false);
    return tiles;
}

// Build just the tile roots on GPU. Each batch reuses a small Merkle heap, and
// only its canonical leaves and tile roots are kept on the host.
void build_host_merkle_tiles(GpuCommitResult& result, size_t n_code,
                             const uint8_t* d_leaves = nullptr,
                             uint32_t rate_inv = 1U, uint32_t outer_step = 1U,
                             uint32_t coset_batch = 0U) {
    if (!result.host_merkle_tiles) {
        result.host_merkle_tiles = allocate_host_merkle_tiles(n_code);
    }
    auto& tiles = *result.host_merkle_tiles;
    constexpr size_t kTileLeaves = HostMerkleTiles::kTileLeaves;
    static_assert(HostMerkleTiles::kTileHeight % 5U == 0U);
    const size_t batch_leaves = std::min(n_code, kHostMerkleBatchLeaves);
    const size_t batch_roots = batch_leaves / kTileLeaves;
    const size_t batch_bytes = batch_leaves * sizeof(Digest256);
    std::vector<Digest256> roots(n_code / kTileLeaves);
    DeviceBuf<uint32_t> d_batch(2 * batch_leaves * 8, "malloc compact merkle heap");
    uint32_t* const d_batch_leaves = d_batch.get() + batch_leaves * 8;

    for (size_t col = 0; col < n_code; col += batch_leaves) {
        if (d_leaves == nullptr) {
            h2d_fast(d_batch_leaves, tiles.leaves.data() + col, batch_bytes, "H2D compact merkle leaves");
        } else if (coset_batch == 0U) {
            check_cuda(cudaMemcpyAsync(d_batch_leaves, d_leaves + col * sizeof(Digest256),
                                       batch_bytes, cudaMemcpyDeviceToDevice), "D2D compact merkle leaves");
        } else {
            const unsigned grid = static_cast<unsigned>(batch_leaves / 256);
            gather_master_leaf_tiles_kernel<<<grid, 256>>>(
                reinterpret_cast<const uint4*>(d_leaves), reinterpret_cast<uint4*>(d_batch_leaves),
                col, log2_exact_u64(n_code / rate_inv), log2_exact_u64(rate_inv),
                log2_exact_u64(outer_step), log2_exact_u64(coset_batch), rate_inv / outer_step + 1U);
            check_cuda(cudaGetLastError(), "gather_master_leaf_tiles_kernel launch");
        }
        if (batch_roots < 16) {
            launch_blake3_merkle_levels_pcs(d_batch.get(), batch_leaves);
        } else {
            size_t level = batch_leaves / 2;
            for (uint32_t reduced = 0; reduced < HostMerkleTiles::kTileHeight; reduced += 5U) {
                merkle_fused5_pcs_kernel<<<static_cast<unsigned>(level / 256), 256>>>(d_batch.get(), level);
                check_cuda(cudaGetLastError(), "merkle_fused5_pcs_kernel compact launch");
                level >>= 5U;
            }
        }
        check_cuda(cudaMemcpy(roots.data() + col / kTileLeaves, d_batch.get() + batch_roots * 8,
                              batch_roots * sizeof(Digest256), cudaMemcpyDeviceToHost),
                   "D2H compact merkle tile roots");
        if (d_leaves != nullptr) {
            d2h_fast(tiles.leaves.data() + col, d_batch_leaves, batch_bytes, "D2H compact merkle leaves");
        }
    }
    build_merkle_tree_from_leaves(roots, tiles.upper_nodes, /*prefer_cuda=*/false);
    result.root = tiles.upper_nodes[1];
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

// Build the subtrees in a reusable GPU heap and keep only their roots and queried nodes.
template <typename LoadLeaves>
CapMerkleOpening extract_cap_merkle_opening_streamed(uint64_t n_code,
                                                      uint32_t requested_cap_depth,
                                                      std::span<const uint64_t> col_indices,
                                                      std::span<const Salt128> col_salts,
                                                      Digest256& root_out,
                                                      LoadLeaves&& load_leaves) {
    ARCHZKP_CHECK(n_code >= 1ULL && is_pow2_u64(n_code));
    ARCHZKP_CHECK(col_indices.size() == col_salts.size());

    const uint32_t depth = log2_exact_u64(n_code);
    const uint32_t h = CapMerkleOpening::effective_cap_depth(depth, requested_cap_depth);
    const uint64_t cap_size = 1ULL << h;
    const size_t steps = static_cast<size_t>(depth - h);

    CapMerkleOpening op;
    op.tree_depth = depth;
    op.cap_depth = h;
    op.cap_nodes.resize(static_cast<size_t>(cap_size));
    op.col_salts.assign(col_salts.begin(), col_salts.end());
    op.sibling_hashes.resize(col_indices.size() * steps);

    uint64_t sub_n = std::min<uint64_t>(n_code, kHostMerkleBatchLeaves);
    const uint64_t free_vram = static_cast<uint64_t>(cuda_query_free_vram_bytes());
    const uint64_t sub_cap = std::min<uint64_t>(2ULL << 30, std::max<uint64_t>(64ULL << 20, free_vram / 2ULL));
    while (sub_n > 2ULL && (2ULL * sub_n * 32ULL) > sub_cap) {
        sub_n >>= 1U;
    }

    const uint32_t log_sub = log2_exact_u64(sub_n);
    const uint64_t num_subs = n_code >> log_sub;
    const uint32_t log_num_subs = depth - log_sub;
    const size_t local_steps = (h <= log_num_subs) ? static_cast<size_t>(log_sub) : steps;
    const size_t upper_steps = steps - local_steps;

    std::vector<std::vector<size_t>> queries_by_sub(static_cast<size_t>(num_subs));
    for (size_t k = 0; k < col_indices.size(); ++k) {
        ARCHZKP_CHECK(col_indices[k] < n_code);
        queries_by_sub[static_cast<size_t>(col_indices[k] >> log_sub)].push_back(k);
    }

    DeviceBuf<uint8_t> d_sub(static_cast<size_t>(2ULL * sub_n * 32ULL), "malloc streamed open d_sub");
    const size_t max_local_sibs = col_indices.size() * local_steps;
    DeviceBuf<uint64_t> d_sib_idx(max_local_sibs, "malloc streamed open d_sib_idx");
    DeviceBuf<uint8_t> d_sib_out(max_local_sibs * 32ULL, "malloc streamed open d_sib_out");
    std::vector<uint64_t> h_sib_idx;
    std::vector<Digest256> h_sib_out;
    h_sib_idx.reserve(max_local_sibs);
    h_sib_out.reserve(max_local_sibs);

    std::vector<Digest256> sub_roots(static_cast<size_t>(num_subs));
    for (uint64_t s = 0ULL; s < num_subs; ++s) {
        load_leaves(s * sub_n, sub_n, d_sub.get() + sub_n * sizeof(Digest256));
        if (sub_n > 1ULL) {
            launch_blake3_merkle_levels_pcs(reinterpret_cast<uint32_t*>(d_sub.get()), sub_n);
            check_cuda(cudaDeviceSynchronize(), "sync streamed open sub");
        }
        check_cuda(cudaMemcpy(sub_roots[static_cast<size_t>(s)].data(), d_sub.get() + 32ULL,
                              32ULL, cudaMemcpyDeviceToHost),
                   "D2H streamed open sub root");

        if (h > log_num_subs) {
            const uint64_t cap_per_sub = cap_size >> log_num_subs;
            check_cuda(cudaMemcpy(op.cap_nodes.data() + static_cast<size_t>(s * cap_per_sub),
                                  d_sub.get() + static_cast<size_t>(cap_per_sub) * 32ULL,
                                  static_cast<size_t>(cap_per_sub) * 32ULL,
                                  cudaMemcpyDeviceToHost),
                       "D2H streamed open sub cap_nodes");
        }

        const auto& sub_qs = queries_by_sub[static_cast<size_t>(s)];
        if (!sub_qs.empty() && local_steps > 0) {
            h_sib_idx.clear();
            for (size_t k : sub_qs) {
                uint64_t local_idx = sub_n + (col_indices[k] & (sub_n - 1ULL));
                for (size_t step = 0; step < local_steps; ++step) {
                    h_sib_idx.push_back(local_idx ^ 1ULL);
                    local_idx >>= 1U;
                }
            }
            const size_t cnt = h_sib_idx.size();
            check_cuda(cudaMemcpy(d_sib_idx.get(), h_sib_idx.data(), cnt * sizeof(uint64_t), cudaMemcpyHostToDevice),
                       "H2D streamed open sib_idx");
            const unsigned grid = static_cast<unsigned>((cnt + 255ULL) / 256ULL);
            gather_merkle_nodes_kernel<<<grid, 256>>>(
                d_sub.get(), d_sib_idx.get(), static_cast<uint32_t>(cnt), d_sib_out.get());
            check_cuda(cudaGetLastError(), "gather_merkle_nodes_kernel streamed");
            h_sib_out.resize(cnt);
            check_cuda(cudaMemcpy(h_sib_out.data(), d_sib_out.get(), cnt * 32ULL, cudaMemcpyDeviceToHost),
                       "D2H streamed open sib_out");
            size_t off = 0;
            for (size_t k : sub_qs) {
                for (size_t step = 0; step < local_steps; ++step) {
                    op.sibling_hashes[k * steps + step] = h_sib_out[off++];
                }
            }
        }
    }

    d_sib_out.reset();
    d_sib_idx.reset();
    d_sub.reset();

    std::vector<Digest256> upper(static_cast<size_t>(2ULL * num_subs));
    std::memcpy(upper.data() + static_cast<size_t>(num_subs), sub_roots.data(),
                static_cast<size_t>(num_subs) * sizeof(Digest256));
    for (uint64_t i = num_subs - 1ULL; i >= 1ULL; --i) {
        upper[static_cast<size_t>(i)] =
            blake3_merkle_node(upper[static_cast<size_t>(2ULL * i)], upper[static_cast<size_t>(2ULL * i + 1ULL)]);
    }
    root_out = upper[1];

    if (h <= log_num_subs) {
        std::memcpy(op.cap_nodes.data(), upper.data() + static_cast<size_t>(cap_size),
                    static_cast<size_t>(cap_size) * sizeof(Digest256));
        if (upper_steps > 0) {
            for (size_t k = 0; k < col_indices.size(); ++k) {
                uint64_t uidx = num_subs + (col_indices[k] >> log_sub);
                for (size_t u = 0; u < upper_steps; ++u) {
                    op.sibling_hashes[k * steps + local_steps + u] = upper[static_cast<size_t>(uidx ^ 1ULL)];
                    uidx >>= 1U;
                }
            }
        }
    }
    return op;
}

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

struct ScopedCudaDevice {
    int previous = 0;
    bool changed = false;
    explicit ScopedCudaDevice(const void* device_ptr) {
        cudaPointerAttributes attrs{};
        check_cuda(cudaPointerGetAttributes(&attrs, device_ptr), "query CUDA backing device");
        check_cuda(cudaGetDevice(&previous), "get CUDA device");
        changed = attrs.device != previous;
        if (changed) check_cuda(cudaSetDevice(attrs.device), "select CUDA backing device");
    }
    ScopedCudaDevice(const ScopedCudaDevice&) = delete;
    ScopedCudaDevice& operator=(const ScopedCudaDevice&) = delete;
    ~ScopedCudaDevice() {
        if (changed) (void)cudaSetDevice(previous);
    }
};

struct ScopedCudaEvent {
    cudaEvent_t ev = nullptr;
    explicit ScopedCudaEvent(unsigned int flags = cudaEventDisableTiming) {
        check_cuda(cudaEventCreateWithFlags(&ev, flags), "cudaEventCreateWithFlags");
    }
    ScopedCudaEvent(const ScopedCudaEvent&) = delete;
    ScopedCudaEvent& operator=(const ScopedCudaEvent&) = delete;
    ~ScopedCudaEvent() {
        if (ev != nullptr) {
            (void)cudaEventDestroy(ev);
        }
    }
    cudaEvent_t get() const noexcept { return ev; }
};

struct StreamPairSyncGuard {
    cudaStream_t s0 = nullptr;
    cudaStream_t s1 = nullptr;
    ~StreamPairSyncGuard() noexcept {
        if (s0 != nullptr) (void)cudaStreamSynchronize(s0);
        if (s1 != nullptr) (void)cudaStreamSynchronize(s1);
    }
    void release() noexcept {
        s0 = nullptr;
        s1 = nullptr;
    }
};

struct StreamTripleSyncGuard {
    cudaStream_t s0 = nullptr;
    cudaStream_t s1 = nullptr;
    cudaStream_t s2 = nullptr;
    ~StreamTripleSyncGuard() noexcept {
        if (s0 != nullptr) (void)cudaStreamSynchronize(s0);
        if (s1 != nullptr) (void)cudaStreamSynchronize(s1);
        if (s2 != nullptr) (void)cudaStreamSynchronize(s2);
    }
    void release() noexcept {
        s0 = nullptr;
        s1 = nullptr;
        s2 = nullptr;
    }
};

struct ScopedCudaEventVec {
    std::vector<cudaEvent_t> evs;
    explicit ScopedCudaEventVec(size_t n, unsigned int flags = cudaEventDisableTiming) {
        evs.reserve(n);
        for (size_t i = 0; i < n; ++i) {
            cudaEvent_t e = nullptr;
            check_cuda(cudaEventCreateWithFlags(&e, flags), "cudaEventCreateWithFlags vec");
            evs.push_back(e);
        }
    }
    ScopedCudaEventVec(const ScopedCudaEventVec&) = delete;
    ScopedCudaEventVec& operator=(const ScopedCudaEventVec&) = delete;
    ~ScopedCudaEventVec() noexcept {
        for (cudaEvent_t e : evs) {
            if (e != nullptr) (void)cudaEventDestroy(e);
        }
    }
    cudaEvent_t operator[](size_t i) const noexcept { return evs[i]; }
};

bool archzkp_profile_enabled_cuda() noexcept {
    static const bool enabled = []() noexcept {
        const char* v = std::getenv("ARCHZKP_PROFILE");
        return (v != nullptr && v[0] != '\0' && v[0] != '0');
    }();
    return enabled;
}

struct GpuEventTimerBucket {
    bool enabled = false;
    std::vector<std::pair<cudaEvent_t, cudaEvent_t>> pairs;

    explicit GpuEventTimerBucket(bool en = false) noexcept : enabled(en) {}
    GpuEventTimerBucket(const GpuEventTimerBucket&) = delete;
    GpuEventTimerBucket& operator=(const GpuEventTimerBucket&) = delete;
    ~GpuEventTimerBucket() noexcept {
        for (const auto& p : pairs) {
            if (p.first != nullptr) (void)cudaEventDestroy(p.first);
            if (p.second != nullptr) (void)cudaEventDestroy(p.second);
        }
    }
    void begin(cudaStream_t stream) {
        if (!enabled) return;
        cudaEvent_t s = nullptr;
        cudaEvent_t e = nullptr;
        check_cuda(cudaEventCreateWithFlags(&s, 0U), "profile timer create start");
        if (cudaEventCreateWithFlags(&e, 0U) != cudaSuccess) {
            (void)cudaEventDestroy(s);
            throw std::runtime_error("profile timer create stop failed");
        }
        pairs.emplace_back(s, e);
        check_cuda(cudaEventRecord(s, stream), "profile timer record start");
    }
    void end(cudaStream_t stream) {
        if (!enabled || pairs.empty()) return;
        check_cuda(cudaEventRecord(pairs.back().second, stream), "profile timer record stop");
    }
    double sum_ms() const {
        if (!enabled) return 0.0;
        double total = 0.0;
        for (const auto& p : pairs) {
            float ms = 0.0F;
            if (cudaEventElapsedTime(&ms, p.first, p.second) == cudaSuccess) {
                total += static_cast<double>(ms);
            }
        }
        return total;
    }
};

struct DefaultStreamSyncGuard {
    bool active = true;
    ~DefaultStreamSyncGuard() noexcept {
        if (active) (void)cudaStreamSynchronize(nullptr);
    }
    void release() noexcept { active = false; }
};

struct LeafTilePlan {
    bool can_coalesce = false;
    uint32_t log_tk2 = 0U;
    uint32_t log_tk1 = 0U;
    uint32_t log_tgc = 0U;
};

LeafTilePlan plan_coalesced_leaf_tile(uint32_t blk_threads,
                                      uint32_t log_n1,
                                      uint32_t log_n2,
                                      uint32_t coset_count) noexcept {
    LeafTilePlan plan{};
    if (coset_count == 0U || !is_pow2_u64(coset_count) || !is_pow2_u64(blk_threads)) {
        return plan;
    }
    const uint32_t log_blk = log2_exact_u64(blk_threads);
    const uint32_t log_cc = log2_exact_u64(coset_count);
    if (log_n1 + log_n2 + log_cc < log_blk) {
        return plan;
    }
    const uint32_t log_tgc = std::min<uint32_t>(log_cc, std::min<uint32_t>(3U, log_blk));
    const uint32_t rem = log_blk - log_tgc;
    const uint32_t want_tk2 = (rem >= 5U) ? 4U : ((rem >= 3U) ? 3U : rem);
    uint32_t log_tk2 = std::min<uint32_t>(log_n2, want_tk2);
    uint32_t log_tk1 = std::min<uint32_t>(log_n1, rem - log_tk2);
    if (log_tk1 + log_tk2 < rem) {
        log_tk2 = std::min<uint32_t>(log_n2, rem - log_tk1);
    }
    if (log_tk1 + log_tk2 + log_tgc == log_blk) {
        plan.can_coalesce = true;
        plan.log_tk2 = log_tk2;
        plan.log_tk1 = log_tk1;
        plan.log_tgc = log_tgc;
    }
    return plan;
}

struct CommitChunkPlan {
    uint64_t row_start = 0;
    uint64_t chunk_rows = 0;
    bool is_first = false;
    bool is_last = false;
};

constexpr uint64_t kMasterCommitHeadroom = 2ULL << 30;

size_t master_fp_packed_stride(const JointMatrixLayout& layout) {
    // Supports V3 Coset-Folded Tail Blinding whenever b_tail <= k_data (in-place update of [0..b_tail) in pretransposed layout!).
    if (layout.k_data == 0 || layout.b_tail > layout.k_data) return 0;
    const uint64_t active = std::min(layout.k_data, layout.k_msg);
    if (layout.rate_inv <= 1 && active > 3 * layout.k_msg / 4) return 0;
    return cuda_fp_rs_packed_stride(active, layout.k_msg);
}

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

size_t cuda_vram_envelope_reserved_bytes() noexcept {
    cuda_ensure_vram_envelope();
    return vram_envelope().reserved_bytes;
}

namespace {

size_t query_free_vram_bytes(size_t reclaimable_bytes) noexcept {
    cuda_ensure_vram_envelope();
    size_t free_bytes = 0;
    size_t total_bytes = 0;
    if (cudaMemGetInfo(&free_bytes, &total_bytes) != cudaSuccess) {
        (void)cudaGetLastError();
        return 0;
    }
    const uint64_t arena_reclaim = static_cast<uint64_t>(pcs_gpu_arena_cached_bytes(current_cuda_device_nothrow()));
    const uint64_t total_reclaim = static_cast<uint64_t>(reclaimable_bytes) + arena_reclaim;
    const uint64_t eff_phys_free = static_cast<uint64_t>(free_bytes) + total_reclaim;
    const auto& env = vram_envelope();
    if (env.cap_bytes > 0ULL) {
        const uint64_t used_since_init =
            (env.baseline_free_bytes > free_bytes)
                ? static_cast<uint64_t>(env.baseline_free_bytes - free_bytes)
                : 0ULL;
        const uint64_t adj_used =
            (used_since_init > total_reclaim) ? (used_since_init - total_reclaim) : 0ULL;
        const uint64_t capped_free = (env.cap_bytes > adj_used) ? (env.cap_bytes - adj_used) : 0ULL;
        return static_cast<size_t>(std::min<uint64_t>(eff_phys_free, capped_free));
    }
    return static_cast<size_t>(eff_phys_free);
}

}  // namespace

size_t cuda_query_free_vram_bytes_with_reclaim(size_t reclaimable_bytes) noexcept {
    release_compact_decode_scratch(/*idle_only=*/true);
    return query_free_vram_bytes(reclaimable_bytes);
}

size_t cuda_query_free_vram_bytes() noexcept {
    return query_free_vram_bytes(0);
}

// Tracks live device-promoted CompactFpRowSource caches (e.g., Tree 0 ST_W = 25.8 GiB on 8B)
// so Tree 1's GPU TreeKeep Half-Merkle admission accounts for reclaimable static weight caches
// that pools.cpp evicts immediately after auth_fold_w before post-fold IOP/PCS workspaces run.
struct PromotedCompactCacheRegistry {
    std::mutex mu;
    std::map<const void*, std::pair<const void*, uint64_t>> live;  // raw_dev_ptr -> {source_tag, bytes}
};

PromotedCompactCacheRegistry& promoted_compact_registry() {
    static PromotedCompactCacheRegistry* g_reg = new PromotedCompactCacheRegistry();
    return *g_reg;
}

uint64_t query_reclaimable_other_compact_bytes(const CompactFpRowSource* exclude_source) noexcept {
    auto& reg = promoted_compact_registry();
    std::lock_guard<std::mutex> lk(reg.mu);
    uint64_t total = 0ULL;
    const void* excl = static_cast<const void*>(exclude_source);
    for (const auto& [ptr, info] : reg.live) {
        (void)ptr;
        if (info.first != excl) {
            total += info.second;
        }
    }
    return total;
}

void cuda_release_compact_decode_scratch() noexcept {
    release_compact_decode_scratch(/*idle_only=*/false);
}

void cuda_release_idle_compact_decode_scratch() noexcept {
    release_compact_decode_scratch(/*idle_only=*/true);
}

void cuda_release_pcs_gpu_arena() noexcept {
    auto& mgr = pcs_gpu_arena();
    std::vector<int> devs;
    {
        std::lock_guard<std::mutex> lk(mgr.map_mu);
        devs.reserve(mgr.devices.size());
        for (const auto& [dev, _] : mgr.devices) {
            devs.push_back(dev);
        }
    }
    for (int dev : devs) {
        pcs_gpu_arena_flush_device(dev);
    }
}

uint64_t estimate_pcs_commit_compact_workspace_bytes(const JointMatrixLayout& layout) {
    const auto chunks = plan_commit_chunks(layout.m_rows, 8, /*is_ext=*/false, layout.has_periodic_mask);
    uint64_t rows = 0;
    for (const auto& chunk : chunks) rows = std::max(rows, chunk.chunk_rows);
    const uint64_t header = layout.has_periodic_mask ? 88 : 64;
    const uint64_t cv_slots = chunks.size() > 1 ? compute_blake3_state_slots(header + layout.m_rows * sizeof(Fp)) : 0;
    const uint64_t stride = master_fp_packed_stride(layout);
    const uint64_t coeffs = stride == 0 ? layout.k_msg : stride;
    const uint64_t fold_extra = (layout.b_tail > 0ULL) ? (2ULL * rows * layout.b_tail * sizeof(Fp)) : 0ULL;
    const uint64_t periodic = layout.has_periodic_mask ? layout.n_zk_code * sizeof(ExtField) : 0;
    const uint64_t workspace = rows * (coeffs + 2 * layout.k_msg) * sizeof(Fp) + fold_extra + periodic +
        (1 + cv_slots) * layout.k_msg * sizeof(Digest256);
    // Cover CUDA 2 MiB VMM rounding across compact segments + kCompactDecodeBytes (64 MiB) + NTT twiddle tables.
    constexpr uint64_t kCompactCommitSafetyMargin = 768ULL << 20;
    return kMasterCommitHeadroom + kCompactCommitSafetyMargin + std::max<uint64_t>((512ULL << 20) + 1, workspace);
}

void cuda_synchronize_compact_reads(std::span<const int> devices) noexcept {
    if (devices.empty()) return;
    int previous = 0;
    if (cudaGetDevice(&previous) != cudaSuccess) return;
    for (int device : devices) {
        if (cudaSetDevice(device) == cudaSuccess) (void)cudaDeviceSynchronize();
    }
    (void)cudaSetDevice(previous);
}

bool cuda_decode_compact_fp_range(const CompactFpRowSource& src, size_t elem_offset, size_t elem_count,
                                  Fp* d_out, void* cuda_stream) {
    const size_t total = src.m_rows() * src.k_data();
    if (elem_offset > total || elem_count > total - elem_offset ||
        elem_count > SIZE_MAX / sizeof(Fp) || (elem_count != 0 && d_out == nullptr)) return false;
    if (elem_count == 0) return true;
    try {
        int device = 0;
        check_cuda(cudaGetDevice(&device), "get compact decode device");
        auto read = src.lock_device_segments_in_range(elem_offset, elem_count);
        auto& cache = compact_decode_cache();
        std::lock_guard<std::mutex> lock(cache.mutex);
        ScopedCompactDecodeLockDepth lock_depth_guard;
        auto& upload = cache.uploads.try_emplace(device, /*reusable=*/true).first->second;
        upload.copy(read, total, d_out, elem_offset, elem_count, static_cast<cudaStream_t>(cuda_stream),
                    "decode compact Fp range");
        return true;
    } catch (const std::exception&) {
        return false;
    }
}

void cuda_read_compact_fp_range(const CompactFpRowSource& src, size_t offset, std::span<Fp> out) {
    if (out.empty()) return;
    const auto segment = [&] {
        const auto read = src.lock_device_segments_in_range(offset, out.size());
        const auto segments = read.segments();
        ARCHZKP_CHECK(segments.size() == 1 && segments.front().device_bytes && segments.front().bytes.empty());
        return segments.front();
    }();
    ScopedCudaDevice device(segment.device_bytes);
    const size_t stripe = std::min(out.size(), size_t{1} << 20);
    if (segment.codec == FpCodec::FP64) {
        const auto* bytes = static_cast<const uint8_t*>(segment.device_bytes) + (offset - segment.offset) * sizeof(Fp);
        for (size_t i = 0; i < out.size(); i += stripe) {
            const auto dst = out.subspan(i, std::min(stripe, out.size() - i));
            check_cuda(cudaMemcpy(dst.data(), bytes + i * sizeof(Fp), dst.size_bytes(), cudaMemcpyDeviceToHost),
                       "read resident Fp range");
        }
        return;
    }
    DeviceBuf<Fp> decoded(stripe, "malloc compact range readback");
    DefaultStreamSyncGuard sync_guard;
    for (size_t i = 0; i < out.size(); i += stripe) {
        const auto dst = out.subspan(i, std::min(stripe, out.size() - i));
        if (!cuda_decode_compact_fp_range(src, offset + i, dst.size(), decoded.get())) {
            throw std::runtime_error("CUDA compact Fp range read failed");
        }
        check_cuda(cudaMemcpy(dst.data(), decoded.get(), dst.size_bytes(), cudaMemcpyDeviceToHost),
                   "read decoded compact Fp range");
    }
    sync_guard.release();
}

bool cuda_eval_setup_weight_limbs(std::span<const uint8_t> packed, const void* resident,
                                 std::span<const ExtField> eq_lo, std::span<const ExtField> eq_mid,
                                 std::span<const ExtField> eq_hi, std::array<ExtField, 3>& evals) {
    const size_t count = packed.size() / 3;
    ARCHZKP_CHECK(packed.size() == count * 3 && count == eq_lo.size() * eq_mid.size() * eq_hi.size());
    if (count == 0 || cuda_query_free_vram_bytes() < (128ULL << 20)) return false;
    try {
        constexpr size_t kStripeElems = 1ULL << 24;
        const size_t stripe = std::min(count, kStripeElems);
        std::array<ExtField, 3> result{};
        unsigned invalid = 0;
        DeviceBuf<uint8_t> staged(resident ? 0 : 3 * stripe, "malloc Setup weights");
        DeviceBuf<ExtField> lo(eq_lo.size(), "malloc Setup weight eq_lo");
        DeviceBuf<ExtField> mid(eq_mid.size(), "malloc Setup weight eq_mid");
        DeviceBuf<ExtField> hi(eq_hi.size(), "malloc Setup weight eq_hi");
        DeviceBuf<ExtField> partials(3 * ((stripe + 255) / 256), "malloc Setup weight MLE partials");
        DeviceBuf<ExtField> d_evals(evals.size(), "malloc Setup weight MLE endpoints");
        DeviceBuf<unsigned> d_invalid(1, "malloc Setup weight validation");
        ScopedCudaStream stream;
        StreamPairSyncGuard sync_guard{stream.get(), nullptr};
        h2d_fast_stream(lo.get(), eq_lo.data(), eq_lo.size_bytes(), stream.get(), "copy Setup weight eq_lo");
        h2d_fast_stream(mid.get(), eq_mid.data(), eq_mid.size_bytes(), stream.get(), "copy Setup weight eq_mid");
        h2d_fast_stream(hi.get(), eq_hi.data(), eq_hi.size_bytes(), stream.get(), "copy Setup weight eq_hi");
        check_cuda(cudaMemsetAsync(d_evals.get(), 0, sizeof(evals), stream.get()), "zero Setup weight endpoints");
        check_cuda(cudaMemsetAsync(d_invalid.get(), 0, sizeof(unsigned), stream.get()), "zero Setup weight validation");
        const uint32_t log_lo = log2_exact_u64(eq_lo.size());
        const uint32_t log_mid = log2_exact_u64(eq_mid.size());
        for (size_t start = 0; start < count; start += stripe) {
            const auto n = static_cast<uint32_t>(std::min(stripe, count - start));
            const uint8_t* weights = staged.get();
            if (resident) {
                weights = static_cast<const uint8_t*>(resident) + 3 * start;
            } else {
                h2d_fast_stream(staged.get(), packed.data() + 3 * start, 3 * n, stream.get(),
                                "copy Setup packed weight stripe", true);
            }
            const uint32_t blocks = (n + 255U) / 256U;
            setup_weight_limbs_kernel<<<blocks, 256, 0, stream.get()>>>(
                weights, start, n, lo.get(), log_lo, mid.get(), log_mid, hi.get(), partials.get(), d_invalid.get());
            check_cuda(cudaGetLastError(), "Setup weight limb check and MLE");
            setup_weight_limbs_reduce_kernel<<<3, 256, 0, stream.get()>>>(partials.get(), blocks, d_evals.get());
            check_cuda(cudaGetLastError(), "reduce Setup weight MLE");
        }
        check_cuda(cudaMemcpyAsync(result.data(), d_evals.get(), sizeof(result), cudaMemcpyDeviceToHost, stream.get()),
                   "read Setup weight MLE endpoints");
        check_cuda(cudaMemcpyAsync(&invalid, d_invalid.get(), sizeof(invalid), cudaMemcpyDeviceToHost, stream.get()),
                   "read Setup weight validation");
        check_cuda(cudaStreamSynchronize(stream.get()), "complete Setup weight MLE");
        sync_guard.release();
        if (invalid != 0) return false;
        evals = result;
        return true;
    } catch (const std::exception&) {
        return false;
    }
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

namespace {

__global__ void gather_dual_open_data_kernel(const Fp* __restrict__ d_src,
                                             const uint32_t* __restrict__ d_col_map,
                                             uint32_t q_dst,
                                             uint64_t m_rows,
                                             Fp* __restrict__ d_dst) {
    const uint64_t total = static_cast<uint64_t>(q_dst) * m_rows;
    const uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t idx = tid; idx < total; idx += stride) {
        const uint64_t k = idx / m_rows;
        const uint64_t r = idx - k * m_rows;
        const uint32_t src_col = d_col_map[k];
        d_dst[idx] = d_src[static_cast<uint64_t>(src_col) * m_rows + r];
    }
}

void append_imma_flat_range_runs(std::vector<ImmaCodecRun>& runs,
                                 const uint8_t* dev_ptr,
                                 uint64_t elem_offset,
                                 uint64_t elem_count,
                                 uint64_t k_data,
                                 size_t elem_width) {
    if (elem_count == 0ULL || k_data == 0ULL) return;
    uint64_t cur = elem_offset;
    const uint64_t end = elem_offset + elem_count;
    uint64_t total_tiles = runs.empty() ? 0ULL : runs.back().end_tile;
    const uint8_t* cur_ptr = dev_ptr;

    // 1. Optional partial first row
    const uint64_t first_col = cur % k_data;
    if (first_col != 0ULL) {
        const uint64_t take = std::min<uint64_t>(end - cur, k_data - first_col);
        const uint32_t tpr = static_cast<uint32_t>((take + kImmaTileK - 1ULL) / kImmaTileK);
        total_tiles += tpr;
        runs.push_back(ImmaCodecRun{
            cur_ptr, take, take, first_col, static_cast<uint32_t>(cur / k_data), tpr, total_tiles});
        cur += take;
        cur_ptr += static_cast<size_t>(take) * elem_width;
    }

    // 2. Full middle rows (one run covers all consecutive full rows!)
    if (cur < end && (end - cur) >= k_data) {
        const uint64_t full_rows = (end - cur) / k_data;
        const uint32_t tpr = static_cast<uint32_t>((k_data + kImmaTileK - 1ULL) / kImmaTileK);
        total_tiles += full_rows * static_cast<uint64_t>(tpr);
        runs.push_back(ImmaCodecRun{
            cur_ptr, k_data, k_data, 0ULL, static_cast<uint32_t>(cur / k_data), tpr, total_tiles});
        const uint64_t taken = full_rows * k_data;
        cur += taken;
        cur_ptr += static_cast<size_t>(taken) * elem_width;
    }

    // 3. Optional partial last row
    if (cur < end) {
        const uint64_t take = end - cur;
        const uint32_t tpr = static_cast<uint32_t>((take + kImmaTileK - 1ULL) / kImmaTileK);
        total_tiles += tpr;
        runs.push_back(ImmaCodecRun{
            cur_ptr, take, take, 0ULL, static_cast<uint32_t>(cur / k_data), tpr, total_tiles});
    }
}

uint32_t choose_imma_groups_per_block(uint64_t total_groups) noexcept {
    if (total_groups <= 256ULL) return 1U;
    if (total_groups <= 2048ULL) return 4U;
    return 8U;
}

void launch_imma_compact_codec(FpCodec codec,
                               const ImmaCodecRun* d_runs,
                               uint32_t num_runs,
                               uint64_t total_tiles,
                               const Fp* d_pow_tbl,
                               const Fp* d_xs,
                               const uint32_t* d_V_planes,
                               uint32_t q,
                               uint32_t n_blks,
                               uint64_t m_rows,
                               Fp* d_out,
                               cudaStream_t stream) {
    if (num_runs == 0U || total_tiles == 0ULL || q == 0U || m_rows == 0ULL) return;
    const uint64_t total_groups = (total_tiles + 15ULL) >> 4U;
    const uint32_t gpb = choose_imma_groups_per_block(total_groups);
    const uint64_t blocks_x = (total_groups + gpb - 1ULL) / gpb;
    const uint32_t blocks_y = (n_blks + kImmaQueryWarps - 1U) / kImmaQueryWarps;
    const dim3 grid(static_cast<unsigned>(blocks_x), blocks_y);
    const unsigned threads = 32U * kImmaQueryWarps;
    switch (codec) {
        case FpCodec::U8:
            imma_compact_tiles_fp_kernel<FpCodec::U8><<<grid, threads, 0, stream>>>(
                d_runs, num_runs, total_tiles, gpb, d_pow_tbl, d_xs, d_V_planes, q, n_blks, m_rows, d_out);
            break;
        case FpCodec::U16:
            imma_compact_tiles_fp_kernel<FpCodec::U16><<<grid, threads, 0, stream>>>(
                d_runs, num_runs, total_tiles, gpb, d_pow_tbl, d_xs, d_V_planes, q, n_blks, m_rows, d_out);
            break;
        case FpCodec::U32:
            imma_compact_tiles_fp_kernel<FpCodec::U32><<<grid, threads, 0, stream>>>(
                d_runs, num_runs, total_tiles, gpb, d_pow_tbl, d_xs, d_V_planes, q, n_blks, m_rows, d_out);
            break;
        case FpCodec::I32_MOD_P:
            imma_compact_tiles_fp_kernel<FpCodec::I32_MOD_P><<<grid, threads, 0, stream>>>(
                d_runs, num_runs, total_tiles, gpb, d_pow_tbl, d_xs, d_V_planes, q, n_blks, m_rows, d_out);
            break;
        case FpCodec::PACKED_INT20_SIGNED:
            imma_compact_tiles_fp_kernel<FpCodec::PACKED_INT20_SIGNED><<<grid, threads, 0, stream>>>(
                d_runs, num_runs, total_tiles, gpb, d_pow_tbl, d_xs, d_V_planes, q, n_blks, m_rows, d_out);
            break;
        case FpCodec::PACKED_INT20_BIAS_LO16:
            imma_compact_tiles_fp_kernel<FpCodec::PACKED_INT20_BIAS_LO16><<<grid, threads, 0, stream>>>(
                d_runs, num_runs, total_tiles, gpb, d_pow_tbl, d_xs, d_V_planes, q, n_blks, m_rows, d_out);
            break;
        case FpCodec::PACKED_INT20_BIAS_HI4:
            imma_compact_tiles_fp_kernel<FpCodec::PACKED_INT20_BIAS_HI4><<<grid, threads, 0, stream>>>(
                d_runs, num_runs, total_tiles, gpb, d_pow_tbl, d_xs, d_V_planes, q, n_blks, m_rows, d_out);
            break;
        case FpCodec::FP64:
            imma_compact_tiles_fp_kernel<FpCodec::FP64><<<grid, threads, 0, stream>>>(
                d_runs, num_runs, total_tiles, gpb, d_pow_tbl, d_xs, d_V_planes, q, n_blks, m_rows, d_out);
            break;
        case FpCodec::IMPLICIT_ZERO:
            return;
    }
    check_cuda(cudaGetLastError(), "imma_compact_tiles_fp_kernel");
}

void eval_fp_matrix_imma_to_device(std::span<const Fp> data_fp_row_major,
                                   uint64_t m_rows,
                                   uint64_t k_data,
                                   const Fp* d_data_opt,
                                   const CompactFpRowSource* compact_source,
                                   const Fp* d_pow_tbl,
                                   const Fp* d_xs,
                                   const uint32_t* d_V_planes,
                                   uint32_t q,
                                   uint32_t n_blks,
                                   Fp* d_out,
                                   cudaStream_t compute_stream,
                                   cudaStream_t copy_stream) {
    if (m_rows == 0ULL || k_data == 0ULL || q == 0U) return;

    struct HostSegJob {
        const uint8_t* bytes;
        uint64_t elem_offset;
        uint64_t elem_count;
        FpCodec codec;
    };

    std::vector<HostSegJob> host_jobs;
    if (d_data_opt != nullptr) {
        std::vector<ImmaCodecRun> runs;
        append_imma_flat_range_runs(
            runs, reinterpret_cast<const uint8_t*>(d_data_opt), 0ULL, m_rows * k_data, k_data, sizeof(Fp));
        DeviceBuf<ImmaCodecRun> d_runs(runs.size(), "malloc imma_open d_runs_dense");
        check_cuda(cudaMemcpyAsync(d_runs.get(), runs.data(), runs.size() * sizeof(ImmaCodecRun),
                                   cudaMemcpyHostToDevice, compute_stream),
                   "H2D imma_open d_runs_dense");
        launch_imma_compact_codec(
            FpCodec::FP64, d_runs.get(), static_cast<uint32_t>(runs.size()), runs.back().end_tile,
            d_pow_tbl, d_xs, d_V_planes, q, n_blks, m_rows, d_out, compute_stream);
        check_cuda(cudaStreamSynchronize(compute_stream), "sync imma_open dense");
        return;
    }

    if (compact_source != nullptr) {
        const size_t total_elems = static_cast<size_t>(m_rows * k_data);
        auto read = compact_source->lock_device_segments_in_range(0, total_elems);
        StreamPairSyncGuard read_sync_guard{compute_stream, nullptr};
        const auto segs = read.segments();
        bool any_dev = false;
        std::vector<ImmaCodecRun> res_runs[8];
        for (const auto& seg : segs) {
            if (seg.codec == FpCodec::IMPLICIT_ZERO || seg.count == 0) continue;
            const size_t width = CompactFpRowSource::bytes_per_element(seg.codec);
            const size_t start = std::min(seg.offset, total_elems);
            const size_t stop = std::min(seg.offset + seg.count, total_elems);
            if (stop <= start) continue;
            const size_t len = stop - start;
            if (seg.device_bytes != nullptr) {
                any_dev = true;
                const uint8_t* ptr = static_cast<const uint8_t*>(seg.device_bytes) + (start - seg.offset) * width;
                append_imma_flat_range_runs(
                    res_runs[static_cast<uint8_t>(seg.codec)], ptr, start, len, k_data, width);
            } else {
                const uint8_t* ptr = seg.bytes.data() + (start - seg.offset) * width;
                host_jobs.push_back(HostSegJob{ptr, start, len, seg.codec});
            }
        }
        if (any_dev) {
            read.mark_cuda_work();
            std::vector<ImmaCodecRun> flat_runs;
            uint32_t codec_off[8] = {};
            uint32_t codec_cnt[8] = {};
            uint64_t codec_tiles[8] = {};
            for (int ci = 0; ci < 8; ++ci) {
                codec_off[ci] = static_cast<uint32_t>(flat_runs.size());
                codec_cnt[ci] = static_cast<uint32_t>(res_runs[ci].size());
                if (!res_runs[ci].empty()) {
                    codec_tiles[ci] = res_runs[ci].back().end_tile;
                    flat_runs.insert(flat_runs.end(), res_runs[ci].begin(), res_runs[ci].end());
                }
            }
            DeviceBuf<ImmaCodecRun> d_runs_all(flat_runs.size(), "malloc imma_open d_runs_res");
            check_cuda(cudaMemcpyAsync(d_runs_all.get(), flat_runs.data(),
                                       flat_runs.size() * sizeof(ImmaCodecRun),
                                       cudaMemcpyHostToDevice, compute_stream),
                       "H2D imma_open d_runs_res");
            for (int ci = 0; ci < 8; ++ci) {
                if (codec_cnt[ci] == 0U) continue;
                launch_imma_compact_codec(
                    static_cast<FpCodec>(ci), d_runs_all.get() + codec_off[ci], codec_cnt[ci],
                    codec_tiles[ci], d_pow_tbl, d_xs, d_V_planes, q, n_blks, m_rows, d_out, compute_stream);
            }
            check_cuda(cudaStreamSynchronize(compute_stream), "sync imma_open resident compact");
        }
        read_sync_guard.release();
    } else {
        host_jobs.push_back(HostSegJob{
            reinterpret_cast<const uint8_t*>(data_fp_row_major.data()),
            0ULL, m_rows * k_data, FpCodec::FP64});
    }

    if (host_jobs.empty()) return;

    size_t max_job_bytes = 0;
    size_t total_host_bytes = 0;
    for (const auto& j : host_jobs) {
        const size_t b = static_cast<size_t>(j.elem_count) * CompactFpRowSource::bytes_per_element(j.codec);
        max_job_bytes = std::max(max_job_bytes, b);
        total_host_bytes += b;
    }
    const size_t free_vram = cuda_query_free_vram_bytes();
    // Keep slot_bytes <= (64 MiB - 4 KiB) so data + ImmaCodecRun descriptors share ONE pinned pool slot
    // and stream asynchronously without per-chunk cudaEventSynchronize stalls!
    constexpr size_t kAsyncSlotCap = PinnedStagingPool::kSlotBytes - 4096ULL;
    const size_t max_slot = std::min<size_t>(kAsyncSlotCap, std::max<size_t>(1ULL << 20, free_vram / 8ULL));
    const size_t slot_bytes = std::max<size_t>(kImmaTileK * 8ULL, std::min(max_slot, max_job_bytes));
    const bool use_dbuf = (total_host_bytes > slot_bytes) && (2ULL * slot_bytes + (64ULL << 20) <= free_vram);

    DeviceBuf<uint8_t> d_stage[2];
    DeviceBuf<ImmaCodecRun> d_stage_runs[2];
    d_stage[0] = DeviceBuf<uint8_t>(slot_bytes, "malloc imma_open compact stage0");
    d_stage_runs[0] = DeviceBuf<ImmaCodecRun>(3, "malloc imma_open runs stage0");
    if (use_dbuf) {
        d_stage[1] = DeviceBuf<uint8_t>(slot_bytes, "malloc imma_open compact stage1");
        d_stage_runs[1] = DeviceBuf<ImmaCodecRun>(3, "malloc imma_open runs stage1");
    }
    ScopedCudaEvent h2d_done[2];
    ScopedCudaEvent compute_done[2];
    bool slot_used[2] = {false, false};
    std::vector<ImmaCodecRun> h_runs_slot[2];
    h_runs_slot[0].reserve(3);
    h_runs_slot[1].reserve(3);

    int cur_slot = 0;
    for (const auto& job : host_jobs) {
        const size_t width = CompactFpRowSource::bytes_per_element(job.codec);
        const uint64_t step_elems = std::max<uint64_t>(1ULL, static_cast<uint64_t>(slot_bytes / width));
        for (uint64_t off = 0ULL; off < job.elem_count; off += step_elems) {
            const uint64_t take = std::min<uint64_t>(step_elems, job.elem_count - off);
            const size_t copy_bytes = static_cast<size_t>(take) * width;
            const int s = use_dbuf ? cur_slot : 0;
            if (slot_used[s]) {
                check_cuda(cudaStreamWaitEvent(copy_stream, compute_done[s].get(), 0),
                           "wait imma_open compact compute_done");
            }
            h2d_fast_stream(d_stage[s].get(), job.bytes + static_cast<size_t>(off) * width,
                            copy_bytes, copy_stream, "H2D imma_open compact chunk", true);
            h_runs_slot[s].clear();
            append_imma_flat_range_runs(
                h_runs_slot[s], d_stage[s].get(), job.elem_offset + off, take, k_data, width);
            h2d_fast_stream(d_stage_runs[s].get(), h_runs_slot[s].data(),
                            h_runs_slot[s].size() * sizeof(ImmaCodecRun),
                            copy_stream, "H2D imma_open stage runs", true);
            check_cuda(cudaEventRecord(h2d_done[s].get(), copy_stream), "record imma_open compact h2d");
            check_cuda(cudaStreamWaitEvent(compute_stream, h2d_done[s].get(), 0), "wait imma_open compact h2d");
            launch_imma_compact_codec(
                job.codec, d_stage_runs[s].get(), static_cast<uint32_t>(h_runs_slot[s].size()),
                h_runs_slot[s].back().end_tile, d_pow_tbl, d_xs, d_V_planes,
                q, n_blks, m_rows, d_out, compute_stream);
            check_cuda(cudaEventRecord(compute_done[s].get(), compute_stream), "record imma_open compact compute");
            slot_used[s] = true;
            cur_slot ^= 1;
        }
    }
    check_cuda(cudaStreamSynchronize(copy_stream), "sync imma_open host copy");
    check_cuda(cudaStreamSynchronize(compute_stream), "sync imma_open host compute");
}

void eval_fp_blinders_imma_to_device(const KeyedBlake3Init& ks,
                                     uint32_t tree_id,
                                     uint64_t m_rows,
                                     uint64_t b_tail,
                                     uint64_t eff_tail_off,
                                     const Fp* d_pow_tbl,
                                     const Fp* d_xs,
                                     const uint32_t* d_V_planes,
                                     uint32_t q,
                                     uint32_t n_blks,
                                     Fp* d_out,
                                     cudaStream_t stream) {
    if (m_rows == 0ULL || b_tail == 0ULL || q == 0U) return;
    const uint64_t max_tail_elems = 16ULL << 20;  // <= 128 MiB
    const uint64_t chunk_rows = std::min<uint64_t>(m_rows, std::max<uint64_t>(1ULL, max_tail_elems / b_tail));
    DeviceBuf<Fp> d_tail(static_cast<size_t>(chunk_rows * b_tail), "malloc imma_open d_tail");
    DeviceBuf<ImmaCodecRun> d_run(1, "malloc imma_open d_tail_run");
    const uint32_t tpr = static_cast<uint32_t>((b_tail + kImmaTileK - 1ULL) / kImmaTileK);

    ImmaCodecRun h_run{};
    for (uint64_t r0 = 0ULL; r0 < m_rows; r0 += chunk_rows) {
        const uint64_t cnt = std::min<uint64_t>(chunk_rows, m_rows - r0);
        const uint64_t total_tail = cnt * b_tail;
        const unsigned fblocks = static_cast<unsigned>(std::min<uint64_t>((total_tail + 255ULL) / 256ULL, 65535ULL));
        fill_fp_blinders_kernel<<<fblocks, 256, 0, stream>>>(ks, tree_id, r0, cnt, b_tail, d_tail.get());
        check_cuda(cudaGetLastError(), "fill_fp_blinders_kernel imma");
        h_run = ImmaCodecRun{
            reinterpret_cast<const uint8_t*>(d_tail.get()),
            b_tail, b_tail, eff_tail_off, static_cast<uint32_t>(r0), tpr, cnt * static_cast<uint64_t>(tpr)};
        check_cuda(cudaMemcpyAsync(d_run.get(), &h_run, sizeof(ImmaCodecRun), cudaMemcpyHostToDevice, stream),
                   "H2D imma_open tail run");
        launch_imma_compact_codec(
            FpCodec::FP64, d_run.get(), 1U, h_run.end_tile,
            d_pow_tbl, d_xs, d_V_planes, q, n_blks, m_rows, d_out, stream);
        check_cuda(cudaStreamSynchronize(stream), "sync imma_open tail chunk");
    }
}

void launch_imma_ext_rows(const ExtField* d_ext_rows,
                          uint32_t cnt,
                          uint64_t row_len,
                          uint64_t base_exp,
                          uint32_t row_out_offset,
                          uint64_t m_rows_total,
                          const Fp* d_pow_tbl,
                          const Fp* d_xs,
                          const uint32_t* d_V_planes,
                          uint32_t q,
                          uint32_t n_blks,
                          ExtField* d_out,
                          cudaStream_t stream) {
    if (cnt == 0U || row_len == 0ULL || q == 0U) return;
    const uint32_t tpr = static_cast<uint32_t>((row_len + kImmaTileK - 1ULL) / kImmaTileK);
    const uint64_t total_ext_tiles = static_cast<uint64_t>(cnt) * static_cast<uint64_t>(tpr);
    const uint64_t total_groups = (total_ext_tiles + 4ULL) / 5ULL;
    const uint32_t gpb = choose_imma_groups_per_block(total_groups);
    const uint64_t blocks_x = (total_groups + gpb - 1ULL) / gpb;
    const uint32_t blocks_y = (n_blks + kImmaQueryWarps - 1U) / kImmaQueryWarps;
    const dim3 grid(static_cast<unsigned>(blocks_x), blocks_y);
    imma_ext_tiles_kernel<<<grid, 32U * kImmaQueryWarps, 0, stream>>>(
        d_ext_rows, cnt, row_len, base_exp, row_out_offset, m_rows_total, tpr, gpb,
        d_pow_tbl, d_xs, d_V_planes, q, n_blks, d_out);
    check_cuda(cudaGetLastError(), "imma_ext_tiles_kernel");
}

}  // namespace

void cuda_open_columns_fp(const Seed256& prf_seed,
                          uint32_t tree_id,
                          std::span<const Fp> data_fp_row_major,
                          uint64_t m_rows,
                          uint64_t k_data,
                          uint64_t b_tail,
                          std::span<const Fp> eval_xs,
                          std::span<Fp> fp_cols_out,
                          const Fp* d_data_opt,
                          uint64_t tail_offset) {
    cuda_open_columns_fp(
        prf_seed, tree_id, data_fp_row_major, m_rows, k_data,
        b_tail, eval_xs, fp_cols_out, d_data_opt, nullptr, tail_offset);
}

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
                          uint64_t tail_offset) {
    const uint32_t q = static_cast<uint32_t>(eval_xs.size());
    if (m_rows == 0ULL || q == 0U) return;
    const uint64_t eff_tail_off = (tail_offset == 0ULL) ? k_data : tail_offset;
    RowTileUpload<Fp> row_upload(data_fp_row_major, m_rows, k_data, compact_source);
    ARCHZKP_CHECK(fp_cols_out.size() == static_cast<size_t>(q) * static_cast<size_t>(m_rows));

    const KeyedBlake3Init ks = make_keyed_blake3_init(prf_seed);

    // Narrow-codec 16-tile-per-block INT8 IMMA fast path (sm_80+ / Hopper H100):
    // Zero 64-bit Fp inflation, zero d_partials, 100% Tensor Core utilization even for m_rows == 1!
    if (device_supports_imma_sm80()) {
        if (k_data == 0ULL && b_tail == 0ULL) {
            std::fill(fp_cols_out.begin(), fp_cols_out.end(), Fp::zero());
            return;
        }
        ScopedCudaStream compute_stream(cudaStreamNonBlocking);
        ScopedCudaStream copy_stream(cudaStreamNonBlocking);
        const uint32_t n_blks = (q + 7U) / 8U;
        DeviceBuf<Fp> d_xs(q, "malloc imma_open d_xs");
        DeviceBuf<uint32_t> d_V_planes(static_cast<size_t>(kImmaNumKt) * n_blks * 512ULL,
                                       "malloc imma_open d_V_planes");
        DeviceBuf<Fp> d_pow_tbl(static_cast<size_t>(1024ULL) * q, "malloc imma_open d_pow_tbl");
        DeviceBuf<Fp> d_out(static_cast<size_t>(q) * static_cast<size_t>(m_rows), "malloc imma_open d_out");
        StreamPairSyncGuard sync_guard{compute_stream.get(), copy_stream.get()};

        check_cuda(cudaMemsetAsync(d_out.get(), 0, static_cast<size_t>(q) * static_cast<size_t>(m_rows) * sizeof(Fp),
                                   compute_stream.get()),
                   "memset imma_open d_out");
        check_cuda(cudaMemcpyAsync(d_xs.get(), eval_xs.data(), q * sizeof(Fp),
                                   cudaMemcpyHostToDevice, compute_stream.get()),
                   "H2D imma_open d_xs");
        const unsigned vblocks = (kImmaNumKt * n_blks * 8U + 255U) / 256U;
        build_vandermonde_planes_kernel<<<vblocks, 256, 0, compute_stream.get()>>>(
            d_xs.get(), q, n_blks, d_V_planes.get());
        check_cuda(cudaGetLastError(), "build_vandermonde_planes_kernel imma_open");
        build_imma_pow_rad256_kernel<<<(q + 255U) / 256U, 256, 0, compute_stream.get()>>>(
            d_xs.get(), q, d_pow_tbl.get());
        check_cuda(cudaGetLastError(), "build_imma_pow_rad256_kernel imma_open");

        if (k_data > 0ULL) {
            eval_fp_matrix_imma_to_device(
                data_fp_row_major, m_rows, k_data, d_data_opt, compact_source,
                d_pow_tbl.get(), d_xs.get(), d_V_planes.get(), q, n_blks,
                d_out.get(), compute_stream.get(), copy_stream.get());
        }
        if (b_tail > 0ULL) {
            eval_fp_blinders_imma_to_device(
                ks, tree_id, m_rows, b_tail, eff_tail_off,
                d_pow_tbl.get(), d_xs.get(), d_V_planes.get(), q, n_blks,
                d_out.get(), compute_stream.get());
        }
        check_cuda(cudaMemcpyAsync(fp_cols_out.data(), d_out.get(),
                                   static_cast<size_t>(q) * static_cast<size_t>(m_rows) * sizeof(Fp),
                                   cudaMemcpyDeviceToHost, compute_stream.get()),
                   "D2H imma_open d_out");
        check_cuda(cudaStreamSynchronize(compute_stream.get()), "sync imma_open final");
        check_cuda(cudaStreamSynchronize(copy_stream.get()), "sync imma_open copy final");
        sync_guard.release();
        return;
    }

    // Scalar Horner fallback for pre-Ampere GPUs (sm < 80).
    const uint32_t tile_k_data = kHornerTileElemsFp;
    const uint32_t tile_k_tail = kHornerTileElemsFp;
    const uint32_t num_tiles_data =
        (k_data > 0ULL) ? static_cast<uint32_t>((k_data + tile_k_data - 1ULL) / tile_k_data) : 0U;
    const uint32_t num_tiles_tail =
        (b_tail > 0ULL) ? static_cast<uint32_t>((b_tail + tile_k_tail - 1ULL) / tile_k_tail) : 0U;
    const uint32_t max_tiles = std::max(num_tiles_data, num_tiles_tail);

    const bool has_res_data = (d_data_opt != nullptr);
    const size_t free_vram = cuda_query_free_vram_bytes();
    const uint64_t max_chunk_bytes =
        std::min<uint64_t>(std::max<uint64_t>(256ULL << 20, free_vram / 6ULL), 2ULL << 30);
    const uint64_t per_row_bytes_1 =
        std::max<uint64_t>(1ULL, ((has_res_data ? 0ULL : k_data) + b_tail + static_cast<uint64_t>(max_tiles) * q) * sizeof(Fp));
    uint64_t chunk_cap = std::min<uint64_t>(
        m_rows, std::min<uint64_t>(32768ULL, std::max<uint64_t>(1ULL, max_chunk_bytes / per_row_bytes_1)));
    const bool use_double_buf =
        (!has_res_data && k_data > 0ULL && chunk_cap < m_rows && (2ULL * k_data * sizeof(Fp) <= max_chunk_bytes));
    if (use_double_buf) {
        const uint64_t per_row_bytes_2 =
            std::max<uint64_t>(1ULL, (2ULL * k_data + b_tail + static_cast<uint64_t>(max_tiles) * q) * sizeof(Fp));
        chunk_cap = std::min<uint64_t>(
            m_rows, std::min<uint64_t>(32768ULL, std::max<uint64_t>(1ULL, max_chunk_bytes / per_row_bytes_2)));
    }

    ScopedCudaStream compute_stream(cudaStreamNonBlocking);
    ScopedCudaStream copy_stream(cudaStreamNonBlocking);
    ScopedCudaEvent h2d_done[2];
    ScopedCudaEvent compute_done[2];

    DeviceBuf<Fp> d_xs(q, "malloc open_fp d_xs");
    DeviceBuf<Fp> d_data_slots[2];
    if (!has_res_data && k_data > 0ULL) {
        d_data_slots[0] = DeviceBuf<Fp>(static_cast<size_t>(chunk_cap * k_data), "malloc open_fp d_data0");
        if (use_double_buf) {
            d_data_slots[1] = DeviceBuf<Fp>(static_cast<size_t>(chunk_cap * k_data), "malloc open_fp d_data1");
        }
    }
    DeviceBuf<Fp> d_tail(static_cast<size_t>(chunk_cap * b_tail), "malloc open_fp d_tail");
    DeviceBuf<Fp> d_partials(static_cast<size_t>(chunk_cap) * max_tiles * q, "malloc open_fp d_partials");
    DeviceBuf<Fp> d_out_chunk(static_cast<size_t>(q) * static_cast<size_t>(chunk_cap), "malloc open_fp d_out");
    std::vector<Fp> h_out_chunk(static_cast<size_t>(q) * static_cast<size_t>(chunk_cap));
    StreamPairSyncGuard sync_guard{compute_stream.get(), copy_stream.get()};

    check_cuda(cudaMemcpyAsync(d_xs.get(), eval_xs.data(), q * sizeof(Fp),
                               cudaMemcpyHostToDevice, compute_stream.get()),
               "H2D open_fp d_xs");

    const uint32_t block_x = (q <= 128U) ? 128U : 256U;
    const uint32_t grid_z = (q + block_x - 1U) / block_x;

    if (use_double_buf) {
        const uint32_t cnt0 = static_cast<uint32_t>(std::min<uint64_t>(chunk_cap, m_rows));
        row_upload.copy(d_data_slots[0].get(), 0, cnt0, copy_stream.get(), "H2D open_fp data0");
        check_cuda(cudaEventRecord(h2d_done[0].get(), copy_stream.get()), "record open_fp h2d0");
    }

    bool slot_used[2] = {false, false};
    size_t chunk_idx = 0;
    for (uint64_t r0 = 0ULL; r0 < m_rows; r0 += chunk_cap, ++chunk_idx) {
        const uint32_t cnt = static_cast<uint32_t>(std::min<uint64_t>(chunk_cap, m_rows - r0));
        const int cur = use_double_buf ? static_cast<int>(chunk_idx & 1U) : 0;
        const int next = cur ^ 1;
        bool have_val = false;

        if (k_data > 0ULL) {
            const Fp* chunk_d_ptr = has_res_data ? (d_data_opt + static_cast<size_t>(r0 * k_data)) : d_data_slots[cur].get();
            if (!has_res_data) {
                if (use_double_buf) {
                    check_cuda(cudaStreamWaitEvent(compute_stream.get(), h2d_done[cur].get(), 0),
                               "wait open_fp h2d_done");
                } else {
                    row_upload.copy(d_data_slots[0].get(), r0, cnt, compute_stream.get(), "H2D open_fp data");
                }
            }
            const dim3 grid(num_tiles_data, cnt, grid_z);
            horner_tiles_fp_kernel<<<grid, block_x, 0, compute_stream.get()>>>(
                chunk_d_ptr, k_data, 0ULL, d_xs.get(), q, num_tiles_data, d_partials.get());
            check_cuda(cudaGetLastError(), "horner_tiles_fp_kernel data");
            if (use_double_buf) {
                check_cuda(cudaEventRecord(compute_done[cur].get(), compute_stream.get()),
                           "record open_fp compute_done");
                slot_used[cur] = true;
            }
            sum_horner_partials_fp_kernel<<<cnt * q, 128, 0, compute_stream.get()>>>(
                d_partials.get(), num_tiles_data, q, cnt, false, d_out_chunk.get(), 0U, nullptr);
            check_cuda(cudaGetLastError(), "sum_horner_partials_fp_kernel data");
            have_val = true;
        }

        if (b_tail > 0ULL) {
            const uint64_t total_tail = static_cast<uint64_t>(cnt) * b_tail;
            const unsigned fblocks = static_cast<unsigned>(std::min<uint64_t>((total_tail + 255ULL) / 256ULL, 65535ULL));
            fill_fp_blinders_kernel<<<fblocks, 256, 0, compute_stream.get()>>>(
                ks, tree_id, r0, cnt, b_tail, d_tail.get());
            check_cuda(cudaGetLastError(), "fill_fp_blinders_kernel open");
            const dim3 grid(num_tiles_tail, cnt, grid_z);
            horner_tiles_fp_kernel<<<grid, block_x, 0, compute_stream.get()>>>(
                d_tail.get(), b_tail, eff_tail_off, d_xs.get(), q, num_tiles_tail, d_partials.get());
            check_cuda(cudaGetLastError(), "horner_tiles_fp_kernel tail");
            sum_horner_partials_fp_kernel<<<cnt * q, 128, 0, compute_stream.get()>>>(
                d_partials.get(), num_tiles_tail, q, cnt, have_val, d_out_chunk.get(), 0U, nullptr);
            check_cuda(cudaGetLastError(), "sum_horner_partials_fp_kernel tail");
            have_val = true;
        }

        if (have_val) {
            check_cuda(cudaMemcpyAsync(h_out_chunk.data(), d_out_chunk.get(),
                                       static_cast<size_t>(q) * cnt * sizeof(Fp),
                                       cudaMemcpyDeviceToHost, compute_stream.get()),
                       "D2H open_fp out");
        }

        if (use_double_buf && (r0 + chunk_cap < m_rows)) {
            const uint64_t r_next = r0 + chunk_cap;
            const uint32_t cnt_next = static_cast<uint32_t>(std::min<uint64_t>(chunk_cap, m_rows - r_next));
            if (slot_used[next]) {
                check_cuda(cudaStreamWaitEvent(copy_stream.get(), compute_done[next].get(), 0),
                           "wait open_fp compute_done");
            }
            row_upload.copy(d_data_slots[next].get(), r_next, cnt_next, copy_stream.get(), "H2D open_fp data next");
            check_cuda(cudaEventRecord(h2d_done[next].get(), copy_stream.get()), "record open_fp h2d_next");
        }

        if (have_val) {
            check_cuda(cudaStreamSynchronize(compute_stream.get()), "sync open_fp chunk");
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
    check_cuda(cudaStreamSynchronize(compute_stream.get()), "sync open_fp final");
    check_cuda(cudaStreamSynchronize(copy_stream.get()), "sync open_fp copy final");
    sync_guard.release();
}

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
                               uint64_t tail_offset0,
                               uint64_t tail_offset1) {
    cuda_open_columns_fp_dual(
        prf_seed0, tree_id0, b_tail0, eval_xs0, fp_cols_out0,
        prf_seed1, tree_id1, b_tail1, eval_xs1, fp_cols_out1,
        data_fp_row_major, m_rows, k_data, d_data_opt, nullptr, tail_offset0, tail_offset1);
}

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
                               uint64_t tail_offset0,
                               uint64_t tail_offset1) {
    const uint32_t q[2] = {
        static_cast<uint32_t>(eval_xs0.size()),
        static_cast<uint32_t>(eval_xs1.size()),
    };
    if (m_rows == 0ULL || (q[0] == 0U && q[1] == 0U)) return;
    if (q[0] == 0U) {
        cuda_open_columns_fp(prf_seed1, tree_id1, data_fp_row_major, m_rows, k_data, b_tail1,
                             eval_xs1, fp_cols_out1, d_data_opt, compact_source, tail_offset1);
        return;
    }
    if (q[1] == 0U) {
        cuda_open_columns_fp(prf_seed0, tree_id0, data_fp_row_major, m_rows, k_data, b_tail0,
                             eval_xs0, fp_cols_out0, d_data_opt, compact_source, tail_offset0);
        return;
    }
    const uint64_t eff_tail_off[2] = {
        (tail_offset0 == 0ULL) ? k_data : tail_offset0,
        (tail_offset1 == 0ULL) ? k_data : tail_offset1,
    };
    RowTileUpload<Fp> row_upload(data_fp_row_major, m_rows, k_data, compact_source);
    ARCHZKP_CHECK(fp_cols_out0.size() == static_cast<size_t>(q[0]) * static_cast<size_t>(m_rows));
    ARCHZKP_CHECK(fp_cols_out1.size() == static_cast<size_t>(q[1]) * static_cast<size_t>(m_rows));

    const KeyedBlake3Init ks[2] = {make_keyed_blake3_init(prf_seed0), make_keyed_blake3_init(prf_seed1)};
    const uint32_t tree_ids[2] = {tree_id0, tree_id1};
    const uint64_t b_tails[2] = {b_tail0, b_tail1};
    const std::span<const Fp> xs_spans[2] = {eval_xs0, eval_xs1};
    const std::span<Fp> out_spans[2] = {fp_cols_out0, fp_cols_out1};

    // Narrow-codec 16-tile-per-block INT8 IMMA dual fast path: single compact sweep over deduplicated xs!
    if (device_supports_imma_sm80()) {
        std::vector<Fp> data_xs;
        std::vector<uint32_t> data_columns[2];
        for (int t = 0; t < 2; ++t) {
            data_columns[t].reserve(q[t]);
            for (Fp x : xs_spans[t]) {
                const auto it = std::find(data_xs.begin(), data_xs.end(), x);
                const size_t col = static_cast<size_t>(it - data_xs.begin());
                if (it == data_xs.end()) data_xs.push_back(x);
                data_columns[t].push_back(static_cast<uint32_t>(col));
            }
        }
        const uint32_t q_data = static_cast<uint32_t>(data_xs.size());
        const uint32_t data_n_blks = (q_data + 7U) / 8U;

        ScopedCudaStream compute_stream(cudaStreamNonBlocking);
        ScopedCudaStream copy_stream(cudaStreamNonBlocking);
        StreamPairSyncGuard sync_guard{compute_stream.get(), copy_stream.get()};

        DeviceBuf<Fp> d_out[2];
        for (int t = 0; t < 2; ++t) {
            d_out[t] = DeviceBuf<Fp>(static_cast<size_t>(q[t]) * static_cast<size_t>(m_rows), "malloc imma_dual d_out");
        }

        if (k_data > 0ULL) {
            DeviceBuf<Fp> d_data_xs(q_data, "malloc imma_dual d_data_xs");
            DeviceBuf<uint32_t> d_data_planes(static_cast<size_t>(kImmaNumKt) * data_n_blks * 512ULL,
                                              "malloc imma_dual d_data_planes");
            DeviceBuf<Fp> d_data_pow(static_cast<size_t>(1024ULL) * q_data, "malloc imma_dual d_data_pow");
            DeviceBuf<Fp> d_data_out(static_cast<size_t>(q_data) * static_cast<size_t>(m_rows),
                                     "malloc imma_dual d_data_out");
            check_cuda(cudaMemsetAsync(d_data_out.get(), 0,
                                       static_cast<size_t>(q_data) * static_cast<size_t>(m_rows) * sizeof(Fp),
                                       compute_stream.get()),
                       "memset imma_dual d_data_out");
            check_cuda(cudaMemcpyAsync(d_data_xs.get(), data_xs.data(), q_data * sizeof(Fp),
                                       cudaMemcpyHostToDevice, compute_stream.get()),
                       "H2D imma_dual d_data_xs");
            const unsigned vblocks = (kImmaNumKt * data_n_blks * 8U + 255U) / 256U;
            build_vandermonde_planes_kernel<<<vblocks, 256, 0, compute_stream.get()>>>(
                d_data_xs.get(), q_data, data_n_blks, d_data_planes.get());
            check_cuda(cudaGetLastError(), "build_vandermonde_planes_kernel imma_dual");
            build_imma_pow_rad256_kernel<<<(q_data + 255U) / 256U, 256, 0, compute_stream.get()>>>(
                d_data_xs.get(), q_data, d_data_pow.get());
            check_cuda(cudaGetLastError(), "build_imma_pow_rad256_kernel imma_dual");

            eval_fp_matrix_imma_to_device(
                data_fp_row_major, m_rows, k_data, d_data_opt, compact_source,
                d_data_pow.get(), d_data_xs.get(), d_data_planes.get(), q_data, data_n_blks,
                d_data_out.get(), compute_stream.get(), copy_stream.get());

            for (int t = 0; t < 2; ++t) {
                DeviceBuf<uint32_t> d_map(q[t], "malloc imma_dual d_map");
                check_cuda(cudaMemcpyAsync(d_map.get(), data_columns[t].data(), q[t] * sizeof(uint32_t),
                                           cudaMemcpyHostToDevice, compute_stream.get()),
                           "H2D imma_dual d_map");
                const uint64_t total_elems = static_cast<uint64_t>(q[t]) * m_rows;
                const unsigned ggrid = static_cast<unsigned>(std::min<uint64_t>((total_elems + 255ULL) / 256ULL, 65535ULL));
                gather_dual_open_data_kernel<<<ggrid, 256, 0, compute_stream.get()>>>(
                    d_data_out.get(), d_map.get(), q[t], m_rows, d_out[t].get());
                check_cuda(cudaGetLastError(), "gather_dual_open_data_kernel");
                check_cuda(cudaStreamSynchronize(compute_stream.get()), "sync imma_dual gather");
            }
        } else {
            for (int t = 0; t < 2; ++t) {
                check_cuda(cudaMemsetAsync(d_out[t].get(), 0,
                                           static_cast<size_t>(q[t]) * static_cast<size_t>(m_rows) * sizeof(Fp),
                                           compute_stream.get()),
                           "memset imma_dual d_out");
            }
        }

        for (int t = 0; t < 2; ++t) {
            if (b_tails[t] > 0ULL) {
                const uint32_t nt_blks = (q[t] + 7U) / 8U;
                DeviceBuf<Fp> d_xs_t(q[t], "malloc imma_dual tail d_xs");
                DeviceBuf<uint32_t> d_V_t(static_cast<size_t>(kImmaNumKt) * nt_blks * 512ULL,
                                          "malloc imma_dual tail d_V");
                DeviceBuf<Fp> d_pow_t(static_cast<size_t>(1024ULL) * q[t], "malloc imma_dual tail d_pow");
                check_cuda(cudaMemcpyAsync(d_xs_t.get(), xs_spans[t].data(), q[t] * sizeof(Fp),
                                           cudaMemcpyHostToDevice, compute_stream.get()),
                           "H2D imma_dual tail d_xs");
                const unsigned vblocks = (kImmaNumKt * nt_blks * 8U + 255U) / 256U;
                build_vandermonde_planes_kernel<<<vblocks, 256, 0, compute_stream.get()>>>(
                    d_xs_t.get(), q[t], nt_blks, d_V_t.get());
                check_cuda(cudaGetLastError(), "build_vandermonde_planes_kernel imma_dual tail");
                build_imma_pow_rad256_kernel<<<(q[t] + 255U) / 256U, 256, 0, compute_stream.get()>>>(
                    d_xs_t.get(), q[t], d_pow_t.get());
                check_cuda(cudaGetLastError(), "build_imma_pow_rad256_kernel imma_dual tail");
                eval_fp_blinders_imma_to_device(
                    ks[t], tree_ids[t], m_rows, b_tails[t], eff_tail_off[t],
                    d_pow_t.get(), d_xs_t.get(), d_V_t.get(), q[t], nt_blks,
                    d_out[t].get(), compute_stream.get());
            }
            check_cuda(cudaMemcpyAsync(out_spans[t].data(), d_out[t].get(),
                                       static_cast<size_t>(q[t]) * static_cast<size_t>(m_rows) * sizeof(Fp),
                                       cudaMemcpyDeviceToHost, compute_stream.get()),
                       "D2H imma_dual d_out");
        }
        check_cuda(cudaStreamSynchronize(compute_stream.get()), "sync imma_dual final");
        check_cuda(cudaStreamSynchronize(copy_stream.get()), "sync imma_dual copy final");
        sync_guard.release();
        return;
    }

    // Scalar Horner fallback for pre-Ampere GPUs (sm < 80).
    const uint32_t tile_k_data = kHornerTileElemsFp;
    const uint32_t num_tiles_data =
        (k_data > 0ULL) ? static_cast<uint32_t>((k_data + tile_k_data - 1ULL) / tile_k_data) : 0U;
    std::vector<Fp> data_xs;
    std::vector<uint32_t> data_columns[2];
    if (num_tiles_data != 0) {
        for (int t = 0; t < 2; ++t) {
            data_columns[t].reserve(q[t]);
            for (Fp x : xs_spans[t]) {
                const auto it = std::find(data_xs.begin(), data_xs.end(), x);
                const size_t column = static_cast<size_t>(it - data_xs.begin());
                if (it == data_xs.end()) data_xs.push_back(x);
                data_columns[t].push_back(static_cast<uint32_t>(column));
            }
        }
    }
    const auto q_data = static_cast<uint32_t>(data_xs.size());
    uint32_t num_tiles_tail[2] = {0U, 0U};
    uint64_t max_part_per_row = static_cast<uint64_t>(num_tiles_data) * q_data;
    for (int t = 0; t < 2; ++t) {
        const uint32_t tk = kHornerTileElemsFp;
        num_tiles_tail[t] = (b_tails[t] > 0ULL) ? static_cast<uint32_t>((b_tails[t] + tk - 1ULL) / tk) : 0U;
        max_part_per_row = std::max(max_part_per_row, static_cast<uint64_t>(num_tiles_tail[t]) * q[t]);
    }
    const uint64_t max_b_tail = std::max(b_tail0, b_tail1);

    const bool has_res_data = (d_data_opt != nullptr);
    const size_t free_vram = cuda_query_free_vram_bytes();
    const uint64_t max_chunk_bytes =
        std::min<uint64_t>(std::max<uint64_t>(256ULL << 20, free_vram / 6ULL), 2ULL << 30);
    const uint64_t per_row_bytes_1 =
        std::max<uint64_t>(1ULL, ((has_res_data ? 0ULL : k_data) + max_b_tail + max_part_per_row) * sizeof(Fp));
    uint64_t chunk_cap = std::min<uint64_t>(
        m_rows, std::min<uint64_t>(32768ULL, std::max<uint64_t>(1ULL, max_chunk_bytes / per_row_bytes_1)));
    const bool use_double_buf =
        (!has_res_data && k_data > 0ULL && chunk_cap < m_rows && (2ULL * k_data * sizeof(Fp) <= max_chunk_bytes));
    if (use_double_buf) {
        const uint64_t per_row_bytes_2 =
            std::max<uint64_t>(1ULL, (2ULL * k_data + max_b_tail + max_part_per_row) * sizeof(Fp));
        chunk_cap = std::min<uint64_t>(
            m_rows, std::min<uint64_t>(32768ULL, std::max<uint64_t>(1ULL, max_chunk_bytes / per_row_bytes_2)));
    }

    ScopedCudaStream compute_stream(cudaStreamNonBlocking);
    ScopedCudaStream copy_stream(cudaStreamNonBlocking);
    ScopedCudaEvent h2d_done[2];
    ScopedCudaEvent compute_done[2];

    DeviceBuf<Fp> d_data_xs(q_data, "malloc shared opening points");
    DeviceBuf<uint32_t> d_data_columns[2];
    DeviceBuf<Fp> d_xs[2];
    uint32_t block_x[2] = {128U, 128U};
    uint32_t grid_z[2] = {1U, 1U};

    for (int t = 0; t < 2; ++t) {
        d_xs[t] = DeviceBuf<Fp>(q[t], "malloc open_fp_dual d_xs");
        block_x[t] = (q[t] <= 128U) ? 128U : 256U;
        grid_z[t] = (q[t] + block_x[t] - 1U) / block_x[t];
        d_data_columns[t] = DeviceBuf<uint32_t>(data_columns[t].size(), "malloc shared opening column map");
    }

    DeviceBuf<Fp> d_data_slots[2];
    if (!has_res_data && k_data > 0ULL) {
        d_data_slots[0] = DeviceBuf<Fp>(static_cast<size_t>(chunk_cap * k_data), "malloc open_fp_dual d_data0");
        if (use_double_buf) {
            d_data_slots[1] = DeviceBuf<Fp>(static_cast<size_t>(chunk_cap * k_data), "malloc open_fp_dual d_data1");
        }
    }
    DeviceBuf<Fp> d_tail(static_cast<size_t>(chunk_cap * max_b_tail), "malloc open_fp_dual d_tail");
    DeviceBuf<Fp> d_partials(static_cast<size_t>(chunk_cap * max_part_per_row), "malloc open_fp_dual d_partials");
    DeviceBuf<Fp> d_out_chunk[2];
    std::vector<Fp> h_out_chunk[2];
    for (int t = 0; t < 2; ++t) {
        d_out_chunk[t] = DeviceBuf<Fp>(static_cast<size_t>(q[t]) * static_cast<size_t>(chunk_cap), "malloc open_fp_dual d_out");
        h_out_chunk[t].resize(static_cast<size_t>(q[t]) * static_cast<size_t>(chunk_cap));
    }
    StreamPairSyncGuard sync_guard{compute_stream.get(), copy_stream.get()};

    if (q_data != 0) {
        check_cuda(cudaMemcpyAsync(d_data_xs.get(), data_xs.data(), q_data * sizeof(Fp),
                                   cudaMemcpyHostToDevice, compute_stream.get()), "H2D shared opening points");
        for (int t = 0; t < 2; ++t) {
            check_cuda(cudaMemcpyAsync(d_data_columns[t].get(), data_columns[t].data(),
                                       q[t] * sizeof(uint32_t), cudaMemcpyHostToDevice, compute_stream.get()),
                       "H2D shared opening column map");
        }
    }

    for (int t = 0; t < 2; ++t) {
        check_cuda(cudaMemcpyAsync(d_xs[t].get(), xs_spans[t].data(), q[t] * sizeof(Fp),
                                   cudaMemcpyHostToDevice, compute_stream.get()),
                   "H2D open_fp_dual d_xs");
    }

    if (use_double_buf) {
        const uint32_t cnt0 = static_cast<uint32_t>(std::min<uint64_t>(chunk_cap, m_rows));
        row_upload.copy(d_data_slots[0].get(), 0, cnt0, copy_stream.get(), "H2D open_fp_dual data0");
        check_cuda(cudaEventRecord(h2d_done[0].get(), copy_stream.get()), "record open_fp_dual h2d0");
    }

    bool slot_used[2] = {false, false};
    size_t chunk_idx = 0;
    for (uint64_t r0 = 0ULL; r0 < m_rows; r0 += chunk_cap, ++chunk_idx) {
        const uint32_t cnt = static_cast<uint32_t>(std::min<uint64_t>(chunk_cap, m_rows - r0));
        const int cur = use_double_buf ? static_cast<int>(chunk_idx & 1U) : 0;
        const int next = cur ^ 1;
        bool have_val[2] = {false, false};

        if (k_data > 0ULL) {
            const Fp* chunk_d_ptr = has_res_data ? (d_data_opt + static_cast<size_t>(r0 * k_data)) : d_data_slots[cur].get();
            if (!has_res_data) {
                if (use_double_buf) {
                    check_cuda(cudaStreamWaitEvent(compute_stream.get(), h2d_done[cur].get(), 0),
                               "wait open_fp_dual h2d_done");
                } else {
                    row_upload.copy(d_data_slots[0].get(), r0, cnt, compute_stream.get(), "H2D open_fp_dual data");
                }
            }
            const unsigned threads = q_data <= 128U ? 128U : 256U;
            const dim3 grid(num_tiles_data, cnt, (q_data + threads - 1) / threads);
            horner_tiles_fp_kernel<<<grid, threads, 0, compute_stream.get()>>>(
                chunk_d_ptr, k_data, 0ULL, d_data_xs.get(), q_data, num_tiles_data, d_partials.get());
            check_cuda(cudaGetLastError(), "horner_tiles_fp_kernel shared data");
            for (int t = 0; t < 2; ++t) {
                sum_horner_partials_fp_kernel<<<cnt * q[t], 128, 0, compute_stream.get()>>>(
                    d_partials.get(), num_tiles_data, q[t], cnt, false, d_out_chunk[t].get(),
                    q_data, d_data_columns[t].get());
                check_cuda(cudaGetLastError(), "sum_horner_partials_fp_kernel shared data");
                have_val[t] = true;
            }
            if (use_double_buf) {
                check_cuda(cudaEventRecord(compute_done[cur].get(), compute_stream.get()),
                           "record open_fp_dual compute_done");
                slot_used[cur] = true;
            }
        }

        for (int t = 0; t < 2; ++t) {
            if (b_tails[t] > 0ULL) {
                const uint64_t total_tail = static_cast<uint64_t>(cnt) * b_tails[t];
                const unsigned fblocks = static_cast<unsigned>(std::min<uint64_t>((total_tail + 255ULL) / 256ULL, 65535ULL));
                fill_fp_blinders_kernel<<<fblocks, 256, 0, compute_stream.get()>>>(
                    ks[t], tree_ids[t], r0, cnt, b_tails[t], d_tail.get());
                check_cuda(cudaGetLastError(), "fill_fp_blinders_kernel open_dual");
                const dim3 grid(num_tiles_tail[t], cnt, grid_z[t]);
                horner_tiles_fp_kernel<<<grid, block_x[t], 0, compute_stream.get()>>>(
                    d_tail.get(), b_tails[t], eff_tail_off[t], d_xs[t].get(), q[t], num_tiles_tail[t], d_partials.get());
                check_cuda(cudaGetLastError(), "horner_tiles_fp_kernel dual tail");
                sum_horner_partials_fp_kernel<<<cnt * q[t], 128, 0, compute_stream.get()>>>(
                    d_partials.get(), num_tiles_tail[t], q[t], cnt, have_val[t], d_out_chunk[t].get(), 0U, nullptr);
                check_cuda(cudaGetLastError(), "sum_horner_partials_fp_kernel dual tail");
                have_val[t] = true;
            }
            if (have_val[t]) {
                check_cuda(cudaMemcpyAsync(h_out_chunk[t].data(), d_out_chunk[t].get(),
                                           static_cast<size_t>(q[t]) * cnt * sizeof(Fp),
                                           cudaMemcpyDeviceToHost, compute_stream.get()),
                           "D2H open_fp_dual out");
            }
        }

        if (use_double_buf && (r0 + chunk_cap < m_rows)) {
            const uint64_t r_next = r0 + chunk_cap;
            const uint32_t cnt_next = static_cast<uint32_t>(std::min<uint64_t>(chunk_cap, m_rows - r_next));
            if (slot_used[next]) {
                check_cuda(cudaStreamWaitEvent(copy_stream.get(), compute_done[next].get(), 0),
                           "wait open_fp_dual compute_done");
            }
            row_upload.copy(d_data_slots[next].get(), r_next, cnt_next, copy_stream.get(), "H2D open_fp_dual data next");
            check_cuda(cudaEventRecord(h2d_done[next].get(), copy_stream.get()), "record open_fp_dual h2d_next");
        }

        if (have_val[0] || have_val[1]) {
            check_cuda(cudaStreamSynchronize(compute_stream.get()), "sync open_fp_dual chunk");
        }
        for (int t = 0; t < 2; ++t) {
            if (have_val[t]) {
                for (uint32_t k = 0; k < q[t]; ++k) {
                    std::memcpy(out_spans[t].data() + static_cast<size_t>(k) * static_cast<size_t>(m_rows) +
                                    static_cast<size_t>(r0),
                                h_out_chunk[t].data() + static_cast<size_t>(k) * cnt,
                                cnt * sizeof(Fp));
                }
            } else {
                for (uint32_t k = 0; k < q[t]; ++k) {
                    std::fill_n(out_spans[t].data() + static_cast<size_t>(k) * static_cast<size_t>(m_rows) +
                                    static_cast<size_t>(r0),
                                cnt, Fp::zero());
                }
            }
        }
    }
    check_cuda(cudaStreamSynchronize(compute_stream.get()), "sync open_fp_dual final");
    check_cuda(cudaStreamSynchronize(copy_stream.get()), "sync open_fp_dual copy final");
    sync_guard.release();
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

    if (device_supports_imma_sm80()) {
        ScopedCudaStream stream(cudaStreamNonBlocking);
        StreamPairSyncGuard sync_guard{stream.get(), nullptr};
        const uint32_t n_blks = (q + 7U) / 8U;
        DeviceBuf<Fp> d_xs(q, "malloc imma_eval_ext d_xs");
        DeviceBuf<uint32_t> d_V_planes(static_cast<size_t>(kImmaNumKt) * n_blks * 512ULL,
                                       "malloc imma_eval_ext d_V_planes");
        DeviceBuf<Fp> d_pow_tbl(static_cast<size_t>(1024ULL) * q, "malloc imma_eval_ext d_pow_tbl");
        DeviceBuf<ExtField> d_out(static_cast<size_t>(q) * static_cast<size_t>(num_rows), "malloc imma_eval_ext d_out");

        check_cuda(cudaMemsetAsync(d_out.get(), 0,
                                   static_cast<size_t>(q) * static_cast<size_t>(num_rows) * sizeof(ExtField),
                                   stream.get()),
                   "memset imma_eval_ext d_out");
        check_cuda(cudaMemcpyAsync(d_xs.get(), eval_xs.data(), q * sizeof(Fp),
                                   cudaMemcpyHostToDevice, stream.get()),
                   "H2D imma_eval_ext d_xs");
        const unsigned vblocks = (kImmaNumKt * n_blks * 8U + 255U) / 256U;
        build_vandermonde_planes_kernel<<<vblocks, 256, 0, stream.get()>>>(
            d_xs.get(), q, n_blks, d_V_planes.get());
        check_cuda(cudaGetLastError(), "build_vandermonde_planes_kernel imma_eval_ext");
        build_imma_pow_rad256_kernel<<<(q + 255U) / 256U, 256, 0, stream.get()>>>(
            d_xs.get(), q, d_pow_tbl.get());
        check_cuda(cudaGetLastError(), "build_imma_pow_rad256_kernel imma_eval_ext");

        launch_imma_ext_rows(
            d_coeffs, static_cast<uint32_t>(num_rows), k_len, 0ULL, 0U, num_rows,
            d_pow_tbl.get(), d_xs.get(), d_V_planes.get(), q, n_blks, d_out.get(), stream.get());

        check_cuda(cudaMemcpyAsync(cols_out.data(), d_out.get(),
                                   static_cast<size_t>(q) * static_cast<size_t>(num_rows) * sizeof(ExtField),
                                   cudaMemcpyDeviceToHost, stream.get()),
                   "D2H imma_eval_ext d_out");
        check_cuda(cudaStreamSynchronize(stream.get()), "sync imma_eval_ext");
        sync_guard.release();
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

bool cuda_open_columns_ext(const Seed256& prf_seed,
                           uint32_t tree_id,
                           std::span<const ExtField> data_ext_row_major,
                           uint64_t m_rows,
                           uint64_t k_data,
                           uint64_t b_tail,
                           std::span<const Fp> eval_xs,
                           std::span<ExtField> ext_cols_out,
                           const ExtField* d_data_opt,
                           uint64_t tail_offset) {
    const uint32_t q = static_cast<uint32_t>(eval_xs.size());
    if (m_rows == 0ULL || q == 0U) return true;
    const uint64_t eff_tail_off = (tail_offset == 0ULL) ? k_data : tail_offset;
    ARCHZKP_CHECK(data_ext_row_major.size() == static_cast<size_t>(m_rows * k_data));
    ARCHZKP_CHECK(ext_cols_out.size() == static_cast<size_t>(q) * static_cast<size_t>(m_rows));

    const KeyedBlake3Init ks = make_keyed_blake3_init(prf_seed);

    if (device_supports_imma_sm80()) {
        if (k_data == 0ULL && b_tail == 0ULL) {
            std::fill(ext_cols_out.begin(), ext_cols_out.end(), ExtField::zero());
            return true;
        }
        const bool has_res_data = (d_data_opt != nullptr);
        const uint32_t n_blks = (q + 7U) / 8U;
        const uint64_t free_vram = cuda_query_free_vram_bytes();
        const uint64_t v_bytes = static_cast<uint64_t>(kImmaNumKt) * n_blks * 512ULL * sizeof(uint32_t);
        const uint64_t pow_bytes = 1024ULL * q * sizeof(Fp);
        const uint64_t out_bytes = static_cast<uint64_t>(q) * m_rows * sizeof(ExtField);
        const uint64_t min_stage = (!has_res_data && k_data > 0ULL) ? (static_cast<uint64_t>(kImmaTileK) * sizeof(ExtField)) : 0ULL;
        const uint64_t min_tail = (b_tail > 0ULL) ? (b_tail * sizeof(ExtField)) : 0ULL;
        const uint64_t fixed_need = q * sizeof(Fp) + v_bytes + pow_bytes + out_bytes + min_stage + min_tail;
        if (free_vram < fixed_need + (192ULL << 20)) return false;

        ScopedCudaStream compute_stream(cudaStreamNonBlocking);
        ScopedCudaStream copy_stream(cudaStreamNonBlocking);
        StreamPairSyncGuard sync_guard{compute_stream.get(), copy_stream.get()};

        DeviceBuf<Fp> d_xs(q, "malloc imma_open_ext d_xs");
        DeviceBuf<uint32_t> d_V_planes(static_cast<size_t>(kImmaNumKt) * n_blks * 512ULL,
                                       "malloc imma_open_ext d_V_planes");
        DeviceBuf<Fp> d_pow_tbl(static_cast<size_t>(1024ULL) * q, "malloc imma_open_ext d_pow_tbl");
        DeviceBuf<ExtField> d_out(static_cast<size_t>(q) * static_cast<size_t>(m_rows), "malloc imma_open_ext d_out");

        check_cuda(cudaMemsetAsync(d_out.get(), 0, static_cast<size_t>(out_bytes), compute_stream.get()),
                   "memset imma_open_ext d_out");
        check_cuda(cudaMemcpyAsync(d_xs.get(), eval_xs.data(), q * sizeof(Fp),
                                   cudaMemcpyHostToDevice, compute_stream.get()),
                   "H2D imma_open_ext d_xs");
        const unsigned vblocks = (kImmaNumKt * n_blks * 8U + 255U) / 256U;
        build_vandermonde_planes_kernel<<<vblocks, 256, 0, compute_stream.get()>>>(
            d_xs.get(), q, n_blks, d_V_planes.get());
        check_cuda(cudaGetLastError(), "build_vandermonde_planes_kernel imma_open_ext");
        build_imma_pow_rad256_kernel<<<(q + 255U) / 256U, 256, 0, compute_stream.get()>>>(
            d_xs.get(), q, d_pow_tbl.get());
        check_cuda(cudaGetLastError(), "build_imma_pow_rad256_kernel imma_open_ext");

        if (k_data > 0ULL) {
            if (has_res_data) {
                launch_imma_ext_rows(
                    d_data_opt, static_cast<uint32_t>(m_rows), k_data, 0ULL, 0U, m_rows,
                    d_pow_tbl.get(), d_xs.get(), d_V_planes.get(), q, n_blks,
                    d_out.get(), compute_stream.get());
            } else {
                const uint64_t avail = cuda_query_free_vram_bytes();
                const uint64_t target_slot_bytes = std::min<uint64_t>(256ULL << 20, std::max<uint64_t>(4ULL << 20, avail / 6ULL));
                const uint64_t max_slot_elems = std::max<uint64_t>(kImmaTileK, target_slot_bytes / sizeof(ExtField));
                const bool whole_rows = (k_data <= max_slot_elems);
                const uint64_t slot_elems = whole_rows
                                                ? (std::min<uint64_t>(m_rows, max_slot_elems / k_data) * k_data)
                                                : ((max_slot_elems / kImmaTileK) * kImmaTileK);
                const uint64_t total_data_elems = m_rows * k_data;
                const bool use_dbuf = (total_data_elems > slot_elems) &&
                                      (2ULL * slot_elems * sizeof(ExtField) + (128ULL << 20) <= avail);
                DeviceBuf<ExtField> d_stage[2];
                d_stage[0] = DeviceBuf<ExtField>(static_cast<size_t>(slot_elems), "malloc imma_open_ext stage0");
                if (use_dbuf) {
                    d_stage[1] = DeviceBuf<ExtField>(static_cast<size_t>(slot_elems), "malloc imma_open_ext stage1");
                }
                ScopedCudaEvent h2d_done[2];
                ScopedCudaEvent compute_done[2];
                bool slot_used[2] = {false, false};
                int cur_slot = 0;

                if (whole_rows) {
                    const uint64_t chunk_rows = slot_elems / k_data;
                    for (uint64_t r0 = 0ULL; r0 < m_rows; r0 += chunk_rows) {
                        const uint32_t cnt = static_cast<uint32_t>(std::min<uint64_t>(chunk_rows, m_rows - r0));
                        const int s = use_dbuf ? cur_slot : 0;
                        if (slot_used[s]) {
                            check_cuda(cudaStreamWaitEvent(copy_stream.get(), compute_done[s].get(), 0),
                                       "wait imma_open_ext compute_done");
                        }
                        h2d_fast_stream(d_stage[s].get(),
                                        data_ext_row_major.data() + static_cast<size_t>(r0 * k_data),
                                        static_cast<size_t>(cnt * k_data) * sizeof(ExtField),
                                        copy_stream.get(), "H2D imma_open_ext rows", true);
                        check_cuda(cudaEventRecord(h2d_done[s].get(), copy_stream.get()), "record imma_open_ext h2d");
                        check_cuda(cudaStreamWaitEvent(compute_stream.get(), h2d_done[s].get(), 0),
                                   "wait imma_open_ext h2d");
                        launch_imma_ext_rows(
                            d_stage[s].get(), cnt, k_data, 0ULL, static_cast<uint32_t>(r0), m_rows,
                            d_pow_tbl.get(), d_xs.get(), d_V_planes.get(), q, n_blks,
                            d_out.get(), compute_stream.get());
                        check_cuda(cudaEventRecord(compute_done[s].get(), compute_stream.get()),
                                   "record imma_open_ext compute");
                        slot_used[s] = true;
                        cur_slot ^= 1;
                    }
                } else {
                    for (uint64_t r = 0ULL; r < m_rows; ++r) {
                        for (uint64_t col = 0ULL; col < k_data; col += slot_elems) {
                            const uint64_t take = std::min<uint64_t>(slot_elems, k_data - col);
                            const int s = use_dbuf ? cur_slot : 0;
                            if (slot_used[s]) {
                                check_cuda(cudaStreamWaitEvent(copy_stream.get(), compute_done[s].get(), 0),
                                           "wait imma_open_ext slice compute_done");
                            }
                            h2d_fast_stream(d_stage[s].get(),
                                            data_ext_row_major.data() + static_cast<size_t>(r * k_data + col),
                                            static_cast<size_t>(take) * sizeof(ExtField),
                                            copy_stream.get(), "H2D imma_open_ext slice", true);
                            check_cuda(cudaEventRecord(h2d_done[s].get(), copy_stream.get()),
                                       "record imma_open_ext slice h2d");
                            check_cuda(cudaStreamWaitEvent(compute_stream.get(), h2d_done[s].get(), 0),
                                       "wait imma_open_ext slice h2d");
                            launch_imma_ext_rows(
                                d_stage[s].get(), 1U, take, col, static_cast<uint32_t>(r), m_rows,
                                d_pow_tbl.get(), d_xs.get(), d_V_planes.get(), q, n_blks,
                                d_out.get(), compute_stream.get());
                            check_cuda(cudaEventRecord(compute_done[s].get(), compute_stream.get()),
                                       "record imma_open_ext slice compute");
                            slot_used[s] = true;
                            cur_slot ^= 1;
                        }
                    }
                }
                check_cuda(cudaStreamSynchronize(copy_stream.get()), "sync imma_open_ext copy");
                check_cuda(cudaStreamSynchronize(compute_stream.get()), "sync imma_open_ext compute");
            }
        }

        if (b_tail > 0ULL) {
            const uint64_t max_tail_elems = (64ULL << 20) / sizeof(ExtField);
            const uint64_t chunk_rows = std::min<uint64_t>(m_rows, std::max<uint64_t>(1ULL, max_tail_elems / b_tail));
            DeviceBuf<ExtField> d_tail(static_cast<size_t>(chunk_rows * b_tail), "malloc imma_open_ext d_tail");
            for (uint64_t r0 = 0ULL; r0 < m_rows; r0 += chunk_rows) {
                const uint32_t cnt = static_cast<uint32_t>(std::min<uint64_t>(chunk_rows, m_rows - r0));
                const uint64_t total_tail = static_cast<uint64_t>(cnt) * b_tail;
                const unsigned fblocks = static_cast<unsigned>(std::min<uint64_t>((total_tail + 255ULL) / 256ULL, 65535ULL));
                fill_ext_blinders_kernel<<<fblocks, 256, 0, compute_stream.get()>>>(
                    ks, tree_id, r0, cnt, b_tail, d_tail.get());
                check_cuda(cudaGetLastError(), "fill_ext_blinders_kernel imma");
                launch_imma_ext_rows(
                    d_tail.get(), cnt, b_tail, eff_tail_off, static_cast<uint32_t>(r0), m_rows,
                    d_pow_tbl.get(), d_xs.get(), d_V_planes.get(), q, n_blks,
                    d_out.get(), compute_stream.get());
                check_cuda(cudaStreamSynchronize(compute_stream.get()), "sync imma_open_ext tail chunk");
            }
        }

        check_cuda(cudaMemcpyAsync(ext_cols_out.data(), d_out.get(), static_cast<size_t>(out_bytes),
                                   cudaMemcpyDeviceToHost, compute_stream.get()),
                   "D2H imma_open_ext d_out");
        check_cuda(cudaStreamSynchronize(compute_stream.get()), "sync imma_open_ext final");
        check_cuda(cudaStreamSynchronize(copy_stream.get()), "sync imma_open_ext copy final");
        sync_guard.release();
        return true;
    }

    const uint32_t num_tiles_data =
        (k_data > 0ULL) ? static_cast<uint32_t>((k_data + kHornerTileElemsExt - 1ULL) / kHornerTileElemsExt) : 0U;
    const uint32_t num_tiles_tail =
        (b_tail > 0ULL) ? static_cast<uint32_t>((b_tail + kHornerTileElemsExt - 1ULL) / kHornerTileElemsExt) : 0U;
    const uint32_t max_tiles = std::max(num_tiles_data, num_tiles_tail);

    const bool has_res_data = (d_data_opt != nullptr);
    const uint64_t free_vram = cuda_query_free_vram_bytes();
    constexpr uint64_t kReserve = 256ULL << 20;
    const uint64_t fixed_bytes = kReserve + q * sizeof(Fp);
    const uint64_t row_bytes = ((has_res_data ? 0ULL : k_data) + b_tail +
                                (static_cast<uint64_t>(max_tiles) + 1) * q) * sizeof(ExtField);
    if (free_vram < (512ULL << 20) || free_vram < fixed_bytes + row_bytes) return false;
    const uint64_t max_chunk_bytes =
        std::min<uint64_t>(std::max<uint64_t>(256ULL << 20, free_vram / 6ULL), 2ULL << 30);
    const uint64_t row_budget = std::min(max_chunk_bytes, free_vram - fixed_bytes);
    const uint64_t chunk_cap = std::min<uint64_t>(
        m_rows, std::clamp<uint64_t>(row_budget / row_bytes, 1, 32768));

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
                d_tail.get(), b_tail, eff_tail_off, d_xs.get(), q, num_tiles_tail, d_partials.get());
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
    return true;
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
                                const T* d_data_opt,
                                const CompactFpRowSource* compact_source = nullptr,
                                uint64_t tail_offset = 0) {
    constexpr bool kIsExt = std::is_same_v<T, ExtField>;
    if (m_rows == 0ULL) return;
    const uint64_t eff_tail_off = (tail_offset == 0ULL) ? k_data : tail_offset;
    RowTileUpload<T> row_upload(data_row_major, m_rows, k_data, compact_source);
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
    const ExtField z_k_data = z.pow(eff_tail_off);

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

    const ExtField z_slice_data = (tiles_data > 0U) ? z256.pow(steps_data) : ExtField::one();
    const ExtField z_slice_tail = (tiles_tail > 0U) ? z256.pow(steps_tail) : ExtField::one();

    const bool has_res_data = (d_data_opt != nullptr);
    const size_t free_vram = cuda_query_free_vram_bytes();
    const uint64_t max_chunk_bytes =
        std::min<uint64_t>(std::max<uint64_t>(256ULL << 20, free_vram / 6ULL), 2ULL << 30);
    const uint64_t per_row_bytes_1 =
        std::max<uint64_t>(1ULL, ((has_res_data ? 0ULL : k_data) + b_tail) * sizeof(T) +
                                     static_cast<uint64_t>(tiles_data + tiles_tail) * sizeof(ExtField));
    uint64_t chunk_cap = std::min<uint64_t>(
        m_rows, std::min<uint64_t>(32768ULL, std::max<uint64_t>(1ULL, max_chunk_bytes / per_row_bytes_1)));
    const bool use_double_buf =
        (!has_res_data && k_data > 0ULL && chunk_cap < m_rows && (2ULL * k_data * sizeof(T) <= max_chunk_bytes));
    if (use_double_buf) {
        const uint64_t per_row_bytes_2 =
            std::max<uint64_t>(1ULL, (2ULL * k_data + b_tail) * sizeof(T) +
                                         static_cast<uint64_t>(tiles_data + tiles_tail) * sizeof(ExtField));
        chunk_cap = std::min<uint64_t>(
            m_rows, std::min<uint64_t>(32768ULL, std::max<uint64_t>(1ULL, max_chunk_bytes / per_row_bytes_2)));
    }

    ScopedCudaStream compute_stream(cudaStreamNonBlocking);
    ScopedCudaStream copy_stream(cudaStreamNonBlocking);
    ScopedCudaEvent h2d_done[2];
    ScopedCudaEvent compute_done[2];

    DeviceBuf<ExtField> d_z_pows(256, "malloc eval_ext_z d_z_pows");
    DeviceBuf<T> d_data_slots[2];
    if (!has_res_data && k_data > 0ULL) {
        d_data_slots[0] = DeviceBuf<T>(static_cast<size_t>(chunk_cap * k_data), "malloc eval_ext_z d_data0");
        if (use_double_buf) {
            d_data_slots[1] = DeviceBuf<T>(static_cast<size_t>(chunk_cap * k_data), "malloc eval_ext_z d_data1");
        }
    }
    DeviceBuf<T> d_tail(static_cast<size_t>(chunk_cap * b_tail), "malloc eval_ext_z d_tail");
    DeviceBuf<ExtField> d_partials_data(static_cast<size_t>(chunk_cap) * tiles_data, "malloc eval_ext_z d_partials_data");
    DeviceBuf<ExtField> d_partials_tail(static_cast<size_t>(chunk_cap) * tiles_tail, "malloc eval_ext_z d_partials_tail");
    std::vector<ExtField> h_partials_data(static_cast<size_t>(chunk_cap) * tiles_data);
    std::vector<ExtField> h_partials_tail(static_cast<size_t>(chunk_cap) * tiles_tail);
    StreamPairSyncGuard sync_guard{compute_stream.get(), copy_stream.get()};

    check_cuda(cudaMemcpyAsync(d_z_pows.get(), h_z_pows.data(), 256ULL * sizeof(ExtField),
                               cudaMemcpyHostToDevice, compute_stream.get()),
               "H2D eval_ext_z d_z_pows");

    const KeyedBlake3Init ks = make_keyed_blake3_init(prf_seed);

    if (use_double_buf) {
        const uint32_t cnt0 = static_cast<uint32_t>(std::min<uint64_t>(chunk_cap, m_rows));
        row_upload.copy(d_data_slots[0].get(), 0, cnt0, copy_stream.get(), "H2D eval_ext_z data0");
        check_cuda(cudaEventRecord(h2d_done[0].get(), copy_stream.get()), "record eval_ext_z h2d0");
    }

    bool slot_used[2] = {false, false};
    size_t chunk_idx = 0;
    for (uint64_t r0 = 0ULL; r0 < m_rows; r0 += chunk_cap, ++chunk_idx) {
        const uint32_t cnt = static_cast<uint32_t>(std::min<uint64_t>(chunk_cap, m_rows - r0));
        const int cur = use_double_buf ? static_cast<int>(chunk_idx & 1U) : 0;
        const int next = cur ^ 1;
        for (uint32_t r = 0; r < cnt; ++r) {
            out_evals[static_cast<size_t>(r0 + r)] = ExtField::zero();
        }

        if (k_data > 0ULL) {
            const T* chunk_d_ptr = has_res_data ? (d_data_opt + static_cast<size_t>(r0 * k_data)) : d_data_slots[cur].get();
            if (!has_res_data) {
                if (use_double_buf) {
                    check_cuda(cudaStreamWaitEvent(compute_stream.get(), h2d_done[cur].get(), 0),
                               "wait eval_ext_z h2d_done");
                } else {
                    row_upload.copy(d_data_slots[0].get(), r0, cnt, compute_stream.get(), "H2D eval_ext_z data");
                }
            }
            const dim3 grid(tiles_data, cnt);
            eval_rows_at_ext_stage1_kernel<T><<<grid, 256, 0, compute_stream.get()>>>(
                chunk_d_ptr, k_data, slice_data, steps_data, tiles_data,
                z256, d_z_pows.get(), d_partials_data.get());
            check_cuda(cudaGetLastError(), "eval_rows_at_ext_stage1_kernel data");
            if (use_double_buf) {
                check_cuda(cudaEventRecord(compute_done[cur].get(), compute_stream.get()),
                           "record eval_ext_z compute_done");
                slot_used[cur] = true;
            }
            check_cuda(cudaMemcpyAsync(h_partials_data.data(), d_partials_data.get(),
                                       static_cast<size_t>(cnt) * tiles_data * sizeof(ExtField),
                                       cudaMemcpyDeviceToHost, compute_stream.get()),
                       "D2H eval_ext_z data partials");
        }

        if (b_tail > 0ULL) {
            const uint64_t total_tail = static_cast<uint64_t>(cnt) * b_tail;
            const unsigned fblocks = static_cast<unsigned>(std::min<uint64_t>((total_tail + 255ULL) / 256ULL, 65535ULL));
            if constexpr (!kIsExt) {
                fill_fp_blinders_kernel<<<fblocks, 256, 0, compute_stream.get()>>>(
                    ks, tree_id, r0, cnt, b_tail, d_tail.get());
                check_cuda(cudaGetLastError(), "fill_fp_blinders_kernel eval_ext_z");
            } else {
                fill_ext_blinders_kernel<<<fblocks, 256, 0, compute_stream.get()>>>(
                    ks, tree_id, r0, cnt, b_tail, d_tail.get());
                check_cuda(cudaGetLastError(), "fill_ext_blinders_kernel eval_ext_z");
            }
            const dim3 grid(tiles_tail, cnt);
            eval_rows_at_ext_stage1_kernel<T><<<grid, 256, 0, compute_stream.get()>>>(
                d_tail.get(), b_tail, slice_tail, steps_tail, tiles_tail,
                z256, d_z_pows.get(), d_partials_tail.get());
            check_cuda(cudaGetLastError(), "eval_rows_at_ext_stage1_kernel tail");
            check_cuda(cudaMemcpyAsync(h_partials_tail.data(), d_partials_tail.get(),
                                       static_cast<size_t>(cnt) * tiles_tail * sizeof(ExtField),
                                       cudaMemcpyDeviceToHost, compute_stream.get()),
                       "D2H eval_ext_z tail partials");
        }

        // Overlap next chunk's H2D on copy_stream while compute_stream evaluates current chunk + tail!
        if (use_double_buf && (r0 + chunk_cap < m_rows)) {
            const uint64_t r_next = r0 + chunk_cap;
            const uint32_t cnt_next = static_cast<uint32_t>(std::min<uint64_t>(chunk_cap, m_rows - r_next));
            if (slot_used[next]) {
                check_cuda(cudaStreamWaitEvent(copy_stream.get(), compute_done[next].get(), 0),
                           "wait eval_ext_z compute_done");
            }
            row_upload.copy(d_data_slots[next].get(), r_next, cnt_next, copy_stream.get(), "H2D eval_ext_z data next");
            check_cuda(cudaEventRecord(h2d_done[next].get(), copy_stream.get()), "record eval_ext_z h2d_next");
        }

        check_cuda(cudaStreamSynchronize(compute_stream.get()), "sync eval_ext_z chunk");

        if (k_data > 0ULL) {
            for (uint32_t r = 0; r < cnt; ++r) {
                ExtField acc = ExtField::zero();
                const ExtField* rp = h_partials_data.data() + static_cast<size_t>(r) * tiles_data;
                for (int64_t ti = static_cast<int64_t>(tiles_data) - 1; ti >= 0; --ti) {
                    acc = acc * z_slice_data + rp[static_cast<size_t>(ti)];
                }
                out_evals[static_cast<size_t>(r0 + r)] = acc;
            }
        }
        if (b_tail > 0ULL) {
            for (uint32_t r = 0; r < cnt; ++r) {
                ExtField acc = ExtField::zero();
                const ExtField* rp = h_partials_tail.data() + static_cast<size_t>(r) * tiles_tail;
                for (int64_t ti = static_cast<int64_t>(tiles_tail) - 1; ti >= 0; --ti) {
                    acc = acc * z_slice_tail + rp[static_cast<size_t>(ti)];
                }
                out_evals[static_cast<size_t>(r0 + r)] += z_k_data * acc;
            }
        }
    }
    check_cuda(cudaStreamSynchronize(copy_stream.get()), "sync eval_ext_z copy final");
    check_cuda(cudaStreamSynchronize(compute_stream.get()), "sync eval_ext_z compute final");
    sync_guard.release();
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
                              const Fp* d_data_opt,
                              uint64_t tail_offset) {
    cuda_eval_rows_fp_at_ext(
        prf_seed, tree_id, data_fp_row_major, m_rows, k_data,
        b_tail, z, out_evals, d_data_opt, nullptr, tail_offset);
}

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
                              uint64_t tail_offset) {
    cuda_eval_rows_at_ext_impl<Fp>(
        prf_seed, tree_id, data_fp_row_major, m_rows, k_data, b_tail, z, out_evals,
        d_data_opt, compact_source, tail_offset);
}

void cuda_eval_rows_ext_at_ext(const Seed256& prf_seed,
                               uint32_t tree_id,
                               std::span<const ExtField> data_ext_row_major,
                               uint64_t m_rows,
                               uint64_t k_data,
                               uint64_t b_tail,
                               ExtField z,
                               std::span<ExtField> out_evals,
                               const ExtField* d_data_opt,
                               uint64_t tail_offset) {
    cuda_eval_rows_at_ext_impl<ExtField>(
        prf_seed, tree_id, data_ext_row_major, m_rows, k_data, b_tail, z, out_evals,
        d_data_opt, nullptr, tail_offset);
}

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
                                   const Fp* d_data_opt,
                                   uint64_t tail_offset0,
                                   uint64_t tail_offset1) {
    cuda_eval_rows_fp_at_ext_dual(prf_seed0, tree_id0, b_tail0, z0, out_evals0,
                                  prf_seed1, tree_id1, b_tail1, z1, out_evals1,
                                  data_fp_row_major, m_rows, k_data, d_data_opt, nullptr,
                                  tail_offset0, tail_offset1);
}

void cuda_eval_rows_fp_at_ext_dual(const Seed256& prf_seed0, uint32_t tree_id0, uint64_t b_tail0,
                                   ExtField z0, std::span<ExtField> out_evals0,
                                   const Seed256& prf_seed1, uint32_t tree_id1, uint64_t b_tail1,
                                   ExtField z1, std::span<ExtField> out_evals1,
                                   std::span<const Fp> data_fp_row_major, uint64_t m_rows, uint64_t k_data,
                                   const Fp* d_data_opt, const CompactFpRowSource* compact_source,
                                   uint64_t tail_offset0, uint64_t tail_offset1) {
    if (m_rows == 0ULL) return;
    const uint64_t eff_tail_off[2] = {
        (tail_offset0 == 0ULL) ? k_data : tail_offset0,
        (tail_offset1 == 0ULL) ? k_data : tail_offset1,
    };
    RowTileUpload<Fp> row_upload(data_fp_row_major, m_rows, k_data, compact_source);
    ARCHZKP_CHECK(out_evals0.size() == static_cast<size_t>(m_rows));
    ARCHZKP_CHECK(out_evals1.size() == static_cast<size_t>(m_rows));
    if (k_data == 0ULL && b_tail0 == 0ULL && b_tail1 == 0ULL) {
        std::fill(out_evals0.begin(), out_evals0.end(), ExtField::zero());
        std::fill(out_evals1.begin(), out_evals1.end(), ExtField::zero());
        return;
    }

    const ExtField zs[2] = {z0, z1};
    const uint32_t tree_ids[2] = {tree_id0, tree_id1};
    const uint64_t b_tails[2] = {b_tail0, b_tail1};
    const std::span<ExtField> out_spans[2] = {out_evals0, out_evals1};
    const KeyedBlake3Init ks[2] = {make_keyed_blake3_init(prf_seed0), make_keyed_blake3_init(prf_seed1)};

    std::vector<ExtField> h_z_pows[2];
    ExtField z256[2] = {ExtField::one(), ExtField::one()};
    ExtField z_k_data[2] = {ExtField::one(), ExtField::one()};
    for (int t = 0; t < 2; ++t) {
        h_z_pows[t].resize(256);
        ExtField zp = ExtField::one();
        for (size_t i = 0; i < 256; ++i) {
            h_z_pows[t][i] = zp;
            zp *= zs[t];
        }
        z256[t] = zp;
        z_k_data[t] = zs[t].pow(eff_tail_off[t]);
    }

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

    uint64_t steps_data = 0ULL, slice_data = 0ULL;
    uint32_t tiles_data = 0U;
    plan_tiles(k_data, steps_data, slice_data, tiles_data);

    uint64_t steps_tail[2] = {0ULL, 0ULL}, slice_tail[2] = {0ULL, 0ULL};
    uint32_t tiles_tail[2] = {0U, 0U};
    ExtField z_slice_data[2] = {ExtField::one(), ExtField::one()};
    ExtField z_slice_tail[2] = {ExtField::one(), ExtField::one()};
    for (int t = 0; t < 2; ++t) {
        plan_tiles(b_tails[t], steps_tail[t], slice_tail[t], tiles_tail[t]);
        z_slice_data[t] = (tiles_data > 0U) ? z256[t].pow(steps_data) : ExtField::one();
        z_slice_tail[t] = (tiles_tail[t] > 0U) ? z256[t].pow(steps_tail[t]) : ExtField::one();
    }

    const uint64_t max_b_tail = std::max(b_tail0, b_tail1);
    const bool has_res_data = (d_data_opt != nullptr);
    const size_t free_vram = cuda_query_free_vram_bytes();
    const uint64_t max_chunk_bytes =
        std::min<uint64_t>(std::max<uint64_t>(256ULL << 20, free_vram / 6ULL), 2ULL << 30);
    const uint64_t per_row_parts =
        static_cast<uint64_t>(2U * tiles_data + tiles_tail[0] + tiles_tail[1]) * sizeof(ExtField);
    const uint64_t per_row_bytes_1 =
        std::max<uint64_t>(1ULL, ((has_res_data ? 0ULL : k_data) + max_b_tail) * sizeof(Fp) + per_row_parts);
    uint64_t chunk_cap = std::min<uint64_t>(
        m_rows, std::min<uint64_t>(32768ULL, std::max<uint64_t>(1ULL, max_chunk_bytes / per_row_bytes_1)));
    const bool use_double_buf =
        (!has_res_data && k_data > 0ULL && chunk_cap < m_rows && (2ULL * k_data * sizeof(Fp) <= max_chunk_bytes));
    if (use_double_buf) {
        const uint64_t per_row_bytes_2 =
            std::max<uint64_t>(1ULL, (2ULL * k_data + max_b_tail) * sizeof(Fp) + per_row_parts);
        chunk_cap = std::min<uint64_t>(
            m_rows, std::min<uint64_t>(32768ULL, std::max<uint64_t>(1ULL, max_chunk_bytes / per_row_bytes_2)));
    }

    ScopedCudaStream compute_stream(cudaStreamNonBlocking);
    ScopedCudaStream copy_stream(cudaStreamNonBlocking);
    ScopedCudaEvent h2d_done[2];
    ScopedCudaEvent compute_done[2];

    DeviceBuf<ExtField> d_z_pows[2];
    DeviceBuf<ExtField> d_partials_data[2];
    DeviceBuf<ExtField> d_partials_tail[2];
    std::vector<ExtField> h_partials_data[2];
    std::vector<ExtField> h_partials_tail[2];
    for (int t = 0; t < 2; ++t) {
        d_z_pows[t] = DeviceBuf<ExtField>(256, "malloc eval_ext_z_dual d_z_pows");
        d_partials_data[t] = DeviceBuf<ExtField>(static_cast<size_t>(chunk_cap) * tiles_data,
                                                 "malloc eval_ext_z_dual d_partials_data");
        d_partials_tail[t] = DeviceBuf<ExtField>(static_cast<size_t>(chunk_cap) * tiles_tail[t],
                                                 "malloc eval_ext_z_dual d_partials_tail");
        h_partials_data[t].resize(static_cast<size_t>(chunk_cap) * tiles_data);
        h_partials_tail[t].resize(static_cast<size_t>(chunk_cap) * tiles_tail[t]);
    }

    DeviceBuf<Fp> d_data_slots[2];
    if (!has_res_data && k_data > 0ULL) {
        d_data_slots[0] = DeviceBuf<Fp>(static_cast<size_t>(chunk_cap * k_data), "malloc eval_ext_z_dual d_data0");
        if (use_double_buf) {
            d_data_slots[1] = DeviceBuf<Fp>(static_cast<size_t>(chunk_cap * k_data), "malloc eval_ext_z_dual d_data1");
        }
    }
    DeviceBuf<Fp> d_tail(static_cast<size_t>(chunk_cap * max_b_tail), "malloc eval_ext_z_dual d_tail");
    StreamPairSyncGuard sync_guard{compute_stream.get(), copy_stream.get()};

    for (int t = 0; t < 2; ++t) {
        check_cuda(cudaMemcpyAsync(d_z_pows[t].get(), h_z_pows[t].data(), 256ULL * sizeof(ExtField),
                                   cudaMemcpyHostToDevice, compute_stream.get()),
                   "H2D eval_ext_z_dual d_z_pows");
    }

    if (use_double_buf) {
        const uint32_t cnt0 = static_cast<uint32_t>(std::min<uint64_t>(chunk_cap, m_rows));
        row_upload.copy(d_data_slots[0].get(), 0, cnt0, copy_stream.get(), "H2D eval_ext_z_dual data0");
        check_cuda(cudaEventRecord(h2d_done[0].get(), copy_stream.get()), "record eval_ext_z_dual h2d0");
    }

    bool slot_used[2] = {false, false};
    size_t chunk_idx = 0;
    for (uint64_t r0 = 0ULL; r0 < m_rows; r0 += chunk_cap, ++chunk_idx) {
        const uint32_t cnt = static_cast<uint32_t>(std::min<uint64_t>(chunk_cap, m_rows - r0));
        const int cur = use_double_buf ? static_cast<int>(chunk_idx & 1U) : 0;
        const int next = cur ^ 1;
        for (int t = 0; t < 2; ++t) {
            for (uint32_t r = 0; r < cnt; ++r) {
                out_spans[t][static_cast<size_t>(r0 + r)] = ExtField::zero();
            }
        }

        if (k_data > 0ULL) {
            const Fp* chunk_d_ptr = has_res_data ? (d_data_opt + static_cast<size_t>(r0 * k_data)) : d_data_slots[cur].get();
            if (!has_res_data) {
                if (use_double_buf) {
                    check_cuda(cudaStreamWaitEvent(compute_stream.get(), h2d_done[cur].get(), 0),
                               "wait eval_ext_z_dual h2d_done");
                } else {
                    row_upload.copy(d_data_slots[0].get(), r0, cnt, compute_stream.get(), "H2D eval_ext_z_dual data");
                }
            }
            const dim3 grid(tiles_data, cnt);
            for (int t = 0; t < 2; ++t) {
                eval_rows_at_ext_stage1_kernel<Fp><<<grid, 256, 0, compute_stream.get()>>>(
                    chunk_d_ptr, k_data, slice_data, steps_data, tiles_data,
                    z256[t], d_z_pows[t].get(), d_partials_data[t].get());
                check_cuda(cudaGetLastError(), "eval_rows_at_ext_stage1_kernel dual data");
            }
            if (use_double_buf) {
                check_cuda(cudaEventRecord(compute_done[cur].get(), compute_stream.get()),
                           "record eval_ext_z_dual compute_done");
                slot_used[cur] = true;
            }
            for (int t = 0; t < 2; ++t) {
                check_cuda(cudaMemcpyAsync(h_partials_data[t].data(), d_partials_data[t].get(),
                                           static_cast<size_t>(cnt) * tiles_data * sizeof(ExtField),
                                           cudaMemcpyDeviceToHost, compute_stream.get()),
                           "D2H eval_ext_z_dual data partials");
            }
        }

        for (int t = 0; t < 2; ++t) {
            if (b_tails[t] > 0ULL) {
                const uint64_t total_tail = static_cast<uint64_t>(cnt) * b_tails[t];
                const unsigned fblocks = static_cast<unsigned>(std::min<uint64_t>((total_tail + 255ULL) / 256ULL, 65535ULL));
                fill_fp_blinders_kernel<<<fblocks, 256, 0, compute_stream.get()>>>(
                    ks[t], tree_ids[t], r0, cnt, b_tails[t], d_tail.get());
                check_cuda(cudaGetLastError(), "fill_fp_blinders_kernel eval_ext_z_dual");
                const dim3 grid(tiles_tail[t], cnt);
                eval_rows_at_ext_stage1_kernel<Fp><<<grid, 256, 0, compute_stream.get()>>>(
                    d_tail.get(), b_tails[t], slice_tail[t], steps_tail[t], tiles_tail[t],
                    z256[t], d_z_pows[t].get(), d_partials_tail[t].get());
                check_cuda(cudaGetLastError(), "eval_rows_at_ext_stage1_kernel dual tail");
                check_cuda(cudaMemcpyAsync(h_partials_tail[t].data(), d_partials_tail[t].get(),
                                           static_cast<size_t>(cnt) * tiles_tail[t] * sizeof(ExtField),
                                           cudaMemcpyDeviceToHost, compute_stream.get()),
                           "D2H eval_ext_z_dual tail partials");
            }
        }

        if (use_double_buf && (r0 + chunk_cap < m_rows)) {
            const uint64_t r_next = r0 + chunk_cap;
            const uint32_t cnt_next = static_cast<uint32_t>(std::min<uint64_t>(chunk_cap, m_rows - r_next));
            if (slot_used[next]) {
                check_cuda(cudaStreamWaitEvent(copy_stream.get(), compute_done[next].get(), 0),
                           "wait eval_ext_z_dual compute_done");
            }
            row_upload.copy(d_data_slots[next].get(), r_next, cnt_next, copy_stream.get(), "H2D eval_ext_z_dual data next");
            check_cuda(cudaEventRecord(h2d_done[next].get(), copy_stream.get()), "record eval_ext_z_dual h2d_next");
        }

        check_cuda(cudaStreamSynchronize(compute_stream.get()), "sync eval_ext_z_dual chunk");
        for (int t = 0; t < 2; ++t) {
            if (k_data > 0ULL) {
                for (uint32_t r = 0; r < cnt; ++r) {
                    ExtField acc = ExtField::zero();
                    const ExtField* rp = h_partials_data[t].data() + static_cast<size_t>(r) * tiles_data;
                    for (int64_t ti = static_cast<int64_t>(tiles_data) - 1; ti >= 0; --ti) {
                        acc = acc * z_slice_data[t] + rp[static_cast<size_t>(ti)];
                    }
                    out_spans[t][static_cast<size_t>(r0 + r)] = acc;
                }
            }
            if (b_tails[t] > 0ULL) {
                for (uint32_t r = 0; r < cnt; ++r) {
                    ExtField acc = ExtField::zero();
                    const ExtField* rp = h_partials_tail[t].data() + static_cast<size_t>(r) * tiles_tail[t];
                    for (int64_t ti = static_cast<int64_t>(tiles_tail[t]) - 1; ti >= 0; --ti) {
                        acc = acc * z_slice_tail[t] + rp[static_cast<size_t>(ti)];
                    }
                    out_spans[t][static_cast<size_t>(r0 + r)] += z_k_data[t] * acc;
                }
            }
        }
    }
    check_cuda(cudaStreamSynchronize(copy_stream.get()), "sync eval_ext_z_dual copy final");
    check_cuda(cudaStreamSynchronize(compute_stream.get()), "sync eval_ext_z_dual compute final");
    sync_guard.release();
}

namespace {

constexpr uint64_t kCombineRowsReserve = 8ULL << 20;

bool combine_rows_with_blinders_to_device_fp(const Seed256& prf_seed,
                                             uint32_t tree_id,
                                             std::span<const Fp> data_fp_row_major,
                                             uint64_t m_rows,
                                             uint64_t k_data,
                                             uint64_t b_tail,
                                             uint64_t k_msg,
                                             std::span<const ExtField> w_row,
                                             ExtField* d_out_k_poly,
                                             const Fp* d_data_opt,
                                             const CompactFpRowSource* compact_source,
                                             uint64_t staging_budget = UINT64_MAX) {
    RowTileUpload<Fp> row_upload(data_fp_row_major, m_rows, k_data, compact_source);
    const size_t k_poly = static_cast<size_t>(k_msg + b_tail);
    const size_t segments = compact_source ? compact_source->segments_in_range(0, m_rows * k_data).size() : 0;
    const auto staging = detail::plan_pcs_u0_staging(
        m_rows, k_data * sizeof(Fp), d_data_opt != nullptr, segments, 1, staging_budget);
    if (k_poly != 0 && staging.bytes > staging_budget) return false;
    ScopedCudaStream compute_stream(cudaStreamNonBlocking);
    ScopedCudaStream copy_stream(cudaStreamNonBlocking);
    ScopedCudaEvent h2d_done[2];
    ScopedCudaEvent compute_done[2];
    if (m_rows == 0ULL || (k_data == 0ULL && b_tail == 0ULL)) {
        StreamPairSyncGuard empty_guard{compute_stream.get(), nullptr};
        if (k_poly > 0) {
            check_cuda(cudaMemsetAsync(d_out_k_poly, 0, k_poly * sizeof(ExtField), compute_stream.get()),
                       "memset comb_blinders d_out_fp");
        }
        check_cuda(cudaStreamSynchronize(compute_stream.get()), "sync comb_blinders_fp empty");
        empty_guard.release();
        return true;
    }

    DeviceBuf<ExtField> d_w(static_cast<size_t>(m_rows), "malloc comb_blinders d_w");
    StreamPairSyncGuard sync_guard{compute_stream.get(), copy_stream.get()};
    check_cuda(cudaMemcpyAsync(d_w.get(), w_row.data(), static_cast<size_t>(m_rows) * sizeof(ExtField),
                               cudaMemcpyHostToDevice, compute_stream.get()),
               "H2D comb_blinders d_w");

    // Direct narrow-codec compact combiner: zero 64-bit Fp inflation, writes d_out_k_poly ONCE!
    if (compact_source != nullptr && d_data_opt == nullptr && k_data > 0ULL) {
        const size_t total_elems = static_cast<size_t>(m_rows * k_data);
        auto read = compact_source->lock_device_segments_in_range(0, total_elems);
        StreamPairSyncGuard read_sync_guard{compute_stream.get(), copy_stream.get()};
        const auto segs = read.segments();

        struct DevSlice {
            const uint8_t* ptr;
            size_t col_start;
            size_t col_len;
            ExtField w;
            FpCodec codec;
        };
        struct HostJob {
            const uint8_t* bytes;
            uint64_t elem_offset;
            uint64_t elem_count;
            FpCodec codec;
        };

        std::vector<CompactCombineRowDesc> full_descs;
        std::vector<DevSlice> dev_slices;
        std::vector<HostJob> host_jobs;
        bool any_dev = false;

        for (const auto& seg : segs) {
            if (seg.codec == FpCodec::IMPLICIT_ZERO || seg.count == 0) continue;
            const size_t width = CompactFpRowSource::bytes_per_element(seg.codec);
            const size_t start = std::min(seg.offset, total_elems);
            const size_t stop = std::min(seg.offset + seg.count, total_elems);
            if (stop <= start) continue;
            const size_t len = stop - start;
            if (seg.device_bytes != nullptr) {
                any_dev = true;
                const uint8_t* base = static_cast<const uint8_t*>(seg.device_bytes) + (start - seg.offset) * width;
                uint64_t cur = start;
                const uint64_t end = stop;
                const uint8_t* ptr = base;
                const uint64_t first_col = cur % k_data;
                if (first_col != 0ULL) {
                    const uint64_t take = std::min<uint64_t>(end - cur, k_data - first_col);
                    const uint64_t r = cur / k_data;
                    if (!w_row[static_cast<size_t>(r)].is_zero()) {
                        dev_slices.push_back(DevSlice{ptr, static_cast<size_t>(first_col), static_cast<size_t>(take),
                                                      w_row[static_cast<size_t>(r)], seg.codec});
                    }
                    cur += take;
                    ptr += static_cast<size_t>(take) * width;
                }
                while (cur + k_data <= end) {
                    const uint64_t r = cur / k_data;
                    if (!w_row[static_cast<size_t>(r)].is_zero()) {
                        full_descs.push_back(CompactCombineRowDesc{ptr, w_row[static_cast<size_t>(r)], seg.codec});
                    }
                    cur += k_data;
                    ptr += static_cast<size_t>(k_data) * width;
                }
                if (cur < end) {
                    const uint64_t take = end - cur;
                    const uint64_t r = cur / k_data;
                    if (!w_row[static_cast<size_t>(r)].is_zero()) {
                        dev_slices.push_back(DevSlice{ptr, 0ULL, static_cast<size_t>(take),
                                                      w_row[static_cast<size_t>(r)], seg.codec});
                    }
                }
            } else {
                const uint8_t* ptr = seg.bytes.data() + (start - seg.offset) * width;
                host_jobs.push_back(HostJob{ptr, start, len, seg.codec});
            }
        }

        if (any_dev) read.mark_cuda_work();

        const unsigned grid_k = static_cast<unsigned>(std::min<uint64_t>((k_data + 255ULL) / 256ULL, 65535ULL));
        if (!full_descs.empty()) {
            if (k_poly > static_cast<size_t>(k_data)) {
                check_cuda(cudaMemsetAsync(d_out_k_poly + static_cast<size_t>(k_data), 0,
                                           (k_poly - static_cast<size_t>(k_data)) * sizeof(ExtField),
                                           compute_stream.get()),
                           "memset comb_compact tail");
            }
            DeviceBuf<CompactCombineRowDesc> d_descs(full_descs.size(), "malloc comb_compact d_descs");
            check_cuda(cudaMemcpyAsync(d_descs.get(), full_descs.data(),
                                       full_descs.size() * sizeof(CompactCombineRowDesc),
                                       cudaMemcpyHostToDevice, compute_stream.get()),
                       "H2D comb_compact d_descs");
            combine_compact_full_rows_fp_kernel<true><<<grid_k, 256, 0, compute_stream.get()>>>(
                d_descs.get(), static_cast<uint32_t>(full_descs.size()), static_cast<size_t>(k_data), d_out_k_poly);
            check_cuda(cudaGetLastError(), "combine_compact_full_rows_fp_kernel");
            check_cuda(cudaStreamSynchronize(compute_stream.get()), "sync comb_compact full_descs");
        } else {
            check_cuda(cudaMemsetAsync(d_out_k_poly, 0, k_poly * sizeof(ExtField), compute_stream.get()),
                       "memset comb_compact d_out");
        }

        for (const auto& sl : dev_slices) {
            const unsigned sgrid = static_cast<unsigned>(std::min<size_t>((sl.col_len + 255ULL) / 256ULL, 65535ULL));
            combine_compact_slice_fp_kernel<<<sgrid, 256, 0, compute_stream.get()>>>(
                sl.ptr, sl.col_start, sl.col_len, sl.w, sl.codec, d_out_k_poly);
            check_cuda(cudaGetLastError(), "combine_compact_slice_fp_kernel dev");
        }

        if (!host_jobs.empty()) {
            size_t max_job_bytes = 0;
            size_t total_host_bytes = 0;
            for (const auto& j : host_jobs) {
                const size_t b = static_cast<size_t>(j.elem_count) * CompactFpRowSource::bytes_per_element(j.codec);
                max_job_bytes = std::max(max_job_bytes, b);
                total_host_bytes += b;
            }
            const size_t cap = std::min<size_t>(32ULL << 20, max_job_bytes);
            const size_t slot_bytes = std::max<size_t>(4096ULL * 8ULL, cap);
            const bool use_dbuf = (total_host_bytes > slot_bytes) &&
                                  (2ULL * slot_bytes <= std::max<size_t>(staging.bytes, 64ULL << 20));
            DeviceBuf<uint8_t> d_stage[2];
            d_stage[0] = DeviceBuf<uint8_t>(slot_bytes, "malloc comb_compact stage0");
            if (use_dbuf) d_stage[1] = DeviceBuf<uint8_t>(slot_bytes, "malloc comb_compact stage1");
            bool slot_used[2] = {false, false};
            int cur_slot = 0;

            for (const auto& job : host_jobs) {
                const size_t width = CompactFpRowSource::bytes_per_element(job.codec);
                const uint64_t step_elems = std::max<uint64_t>(1ULL, static_cast<uint64_t>(slot_bytes / width));
                for (uint64_t off = 0ULL; off < job.elem_count; off += step_elems) {
                    const uint64_t take = std::min<uint64_t>(step_elems, job.elem_count - off);
                    const int s = use_dbuf ? cur_slot : 0;
                    if (slot_used[s]) {
                        check_cuda(cudaStreamWaitEvent(copy_stream.get(), compute_done[s].get(), 0),
                                   "wait comb_compact compute_done");
                    }
                    h2d_fast_stream(d_stage[s].get(), job.bytes + static_cast<size_t>(off) * width,
                                    static_cast<size_t>(take) * width, copy_stream.get(), "H2D comb_compact chunk", true);
                    check_cuda(cudaEventRecord(h2d_done[s].get(), copy_stream.get()), "record comb_compact h2d");
                    check_cuda(cudaStreamWaitEvent(compute_stream.get(), h2d_done[s].get(), 0), "wait comb_compact h2d");

                    uint64_t cur = job.elem_offset + off;
                    const uint64_t end = cur + take;
                    const uint8_t* ptr = d_stage[s].get();
                    const uint64_t first_col = cur % k_data;
                    if (first_col != 0ULL) {
                        const uint64_t sl = std::min<uint64_t>(end - cur, k_data - first_col);
                        const uint64_t r = cur / k_data;
                        if (!w_row[static_cast<size_t>(r)].is_zero()) {
                            const unsigned sg = static_cast<unsigned>(std::min<uint64_t>((sl + 255ULL) / 256ULL, 65535ULL));
                            combine_compact_slice_fp_kernel<<<sg, 256, 0, compute_stream.get()>>>(
                                ptr, static_cast<size_t>(first_col), static_cast<size_t>(sl),
                                w_row[static_cast<size_t>(r)], job.codec, d_out_k_poly);
                            check_cuda(cudaGetLastError(), "combine_compact_slice_fp_kernel host0");
                        }
                        cur += sl;
                        ptr += static_cast<size_t>(sl) * width;
                    }
                    if (cur < end && (end - cur) >= k_data) {
                        const uint64_t full_rows = (end - cur) / k_data;
                        const uint64_t r0 = cur / k_data;
                        combine_compact_strided_rows_fp_kernel<<<grid_k, 256, 0, compute_stream.get()>>>(
                            ptr, static_cast<size_t>(full_rows), static_cast<size_t>(k_data), width,
                            d_w.get() + r0, job.codec, d_out_k_poly);
                        check_cuda(cudaGetLastError(), "combine_compact_strided_rows_fp_kernel host");
                        cur += full_rows * k_data;
                        ptr += static_cast<size_t>(full_rows * k_data) * width;
                    }
                    if (cur < end) {
                        const uint64_t sl = end - cur;
                        const uint64_t r = cur / k_data;
                        if (!w_row[static_cast<size_t>(r)].is_zero()) {
                            const unsigned sg = static_cast<unsigned>(std::min<uint64_t>((sl + 255ULL) / 256ULL, 65535ULL));
                            combine_compact_slice_fp_kernel<<<sg, 256, 0, compute_stream.get()>>>(
                                ptr, 0ULL, static_cast<size_t>(sl),
                                w_row[static_cast<size_t>(r)], job.codec, d_out_k_poly);
                            check_cuda(cudaGetLastError(), "combine_compact_slice_fp_kernel host1");
                        }
                    }
                    check_cuda(cudaEventRecord(compute_done[s].get(), compute_stream.get()),
                               "record comb_compact compute_done");
                    slot_used[s] = true;
                    cur_slot ^= 1;
                }
            }
            check_cuda(cudaStreamSynchronize(copy_stream.get()), "sync comb_compact host copy");
            check_cuda(cudaStreamSynchronize(compute_stream.get()), "sync comb_compact host compute");
        }

        if (b_tail > 0ULL) {
            const KeyedBlake3Init ks = make_keyed_blake3_init(prf_seed);
            const unsigned grid = static_cast<unsigned>((b_tail + 255ULL) / 256ULL);
            combine_rows_blinders_fp_kernel<<<grid, 256, 0, compute_stream.get()>>>(
                ks, tree_id, m_rows, b_tail, d_w.get(), d_out_k_poly + k_msg);
            check_cuda(cudaGetLastError(), "combine_rows_blinders_fp_kernel");
        }
        check_cuda(cudaStreamSynchronize(copy_stream.get()), "sync comb_compact copy");
        check_cuda(cudaStreamSynchronize(compute_stream.get()), "sync comb_compact compute");
        read_sync_guard.release();
        sync_guard.release();
        return true;
    }

    DeviceBuf<Fp> d_data_slots[2];
    const uint64_t chunk_rows = staging.rows;
    const bool use_double_buf = staging.slots == 2;
    if (staging.slots != 0) {
        d_data_slots[0] = DeviceBuf<Fp>(static_cast<size_t>(chunk_rows * k_data), "malloc comb_blinders d_data_fp0");
        if (use_double_buf) {
            d_data_slots[1] = DeviceBuf<Fp>(static_cast<size_t>(chunk_rows * k_data), "malloc comb_blinders d_data_fp1");
        }
    }
    check_cuda(cudaMemsetAsync(d_out_k_poly, 0, k_poly * sizeof(ExtField), compute_stream.get()),
               "memset comb_blinders d_out_fp");

    if (k_data > 0ULL) {
        const unsigned grid = static_cast<unsigned>((k_data + 255ULL) / 256ULL);
        if (d_data_opt != nullptr) {
            combine_rows_accum_fp_kernel<<<grid, 256, 0, compute_stream.get()>>>(
                d_data_opt, static_cast<size_t>(m_rows), static_cast<size_t>(k_data), d_w.get(), d_out_k_poly);
            check_cuda(cudaGetLastError(), "combine_rows_accum_fp_kernel resident");
        } else {
            if (use_double_buf) {
                const size_t cnt0 = static_cast<size_t>(std::min<uint64_t>(chunk_rows, m_rows));
                row_upload.copy(d_data_slots[0].get(), 0, cnt0, copy_stream.get(), "H2D comb_blinders data_fp0");
                check_cuda(cudaEventRecord(h2d_done[0].get(), copy_stream.get()), "record comb_fp h2d0");

                bool slot_used[2] = {false, false};
                size_t chunk_idx = 0;
                for (uint64_t r0 = 0ULL; r0 < m_rows; r0 += chunk_rows, ++chunk_idx) {
                    const size_t cnt = static_cast<size_t>(std::min<uint64_t>(chunk_rows, m_rows - r0));
                    const int cur = static_cast<int>(chunk_idx & 1U);
                    const int next = cur ^ 1;
                    check_cuda(cudaStreamWaitEvent(compute_stream.get(), h2d_done[cur].get(), 0),
                               "wait comb_fp h2d_done");
                    combine_rows_accum_fp_kernel<<<grid, 256, 0, compute_stream.get()>>>(
                        d_data_slots[cur].get(), cnt, static_cast<size_t>(k_data), d_w.get() + r0, d_out_k_poly);
                    check_cuda(cudaGetLastError(), "combine_rows_accum_fp_kernel");
                    check_cuda(cudaEventRecord(compute_done[cur].get(), compute_stream.get()),
                               "record comb_fp compute_done");
                    slot_used[cur] = true;

                    if (r0 + chunk_rows < m_rows) {
                        const uint64_t r_next = r0 + chunk_rows;
                        const size_t cnt_next = static_cast<size_t>(std::min<uint64_t>(chunk_rows, m_rows - r_next));
                        if (slot_used[next]) {
                            check_cuda(cudaStreamWaitEvent(copy_stream.get(), compute_done[next].get(), 0),
                                       "wait comb_fp compute_done");
                        }
                        row_upload.copy(d_data_slots[next].get(), r_next, cnt_next, copy_stream.get(), "H2D comb_blinders data_fp next");
                        check_cuda(cudaEventRecord(h2d_done[next].get(), copy_stream.get()),
                                   "record comb_fp h2d_next");
                    }
                }
            } else {
                for (uint64_t r0 = 0; r0 < m_rows; r0 += chunk_rows) {
                    const size_t cnt = static_cast<size_t>(std::min<uint64_t>(chunk_rows, m_rows - r0));
                    row_upload.copy(d_data_slots[0].get(), r0, cnt, compute_stream.get(), "H2D comb_blinders data_fp");
                    combine_rows_accum_fp_kernel<<<grid, 256, 0, compute_stream.get()>>>(
                        d_data_slots[0].get(), cnt, static_cast<size_t>(k_data), d_w.get() + r0, d_out_k_poly);
                    check_cuda(cudaGetLastError(), "combine_rows_accum_fp_kernel");
                }
            }
        }
    }

    if (b_tail > 0ULL) {
        const KeyedBlake3Init ks = make_keyed_blake3_init(prf_seed);
        const unsigned grid = static_cast<unsigned>((b_tail + 255ULL) / 256ULL);
        combine_rows_blinders_fp_kernel<<<grid, 256, 0, compute_stream.get()>>>(
            ks, tree_id, m_rows, b_tail, d_w.get(), d_out_k_poly + k_msg);
        check_cuda(cudaGetLastError(), "combine_rows_blinders_fp_kernel");
    }
    check_cuda(cudaStreamSynchronize(copy_stream.get()), "sync comb_fp copy");
    check_cuda(cudaStreamSynchronize(compute_stream.get()), "sync combine_rows_with_blinders_to_device_fp");
    sync_guard.release();
    return true;
}

bool combine_rows_with_blinders_to_device_ext(const Seed256& prf_seed,
                                              uint32_t tree_id,
                                              std::span<const ExtField> data_ext_row_major,
                                              uint64_t m_rows,
                                              uint64_t k_data,
                                              uint64_t b_tail,
                                              uint64_t k_msg,
                                              std::span<const ExtField> w_row,
                                              ExtField* d_out_k_poly,
                                              const ExtField* d_data_opt,
                                              uint64_t staging_budget = UINT64_MAX) {
    const size_t k_poly = static_cast<size_t>(k_msg + b_tail);
    const auto staging = detail::plan_pcs_u0_staging(
        m_rows, k_data * sizeof(ExtField), d_data_opt != nullptr, 0, 1, staging_budget);
    if (k_poly != 0 && staging.bytes > staging_budget) return false;
    ScopedCudaStream compute_stream(cudaStreamNonBlocking);
    ScopedCudaStream copy_stream(cudaStreamNonBlocking);
    ScopedCudaEvent h2d_done[2];
    ScopedCudaEvent compute_done[2];
    if (m_rows == 0ULL || (k_data == 0ULL && b_tail == 0ULL)) {
        StreamPairSyncGuard empty_guard{compute_stream.get(), nullptr};
        if (k_poly > 0) {
            check_cuda(cudaMemsetAsync(d_out_k_poly, 0, k_poly * sizeof(ExtField), compute_stream.get()),
                       "memset comb_blinders d_out_ext");
        }
        check_cuda(cudaStreamSynchronize(compute_stream.get()), "sync comb_blinders_ext empty");
        empty_guard.release();
        return true;
    }

    DeviceBuf<ExtField> d_w(static_cast<size_t>(m_rows), "malloc comb_blinders d_w_ext");
    DeviceBuf<ExtField> d_data_slots[2];
    const uint64_t chunk_rows = staging.rows;
    const bool use_double_buf = staging.slots == 2;
    if (staging.slots != 0) {
        d_data_slots[0] = DeviceBuf<ExtField>(static_cast<size_t>(chunk_rows * k_data), "malloc comb_blinders d_data_ext0");
        if (use_double_buf) {
            d_data_slots[1] = DeviceBuf<ExtField>(static_cast<size_t>(chunk_rows * k_data), "malloc comb_blinders d_data_ext1");
        }
    }
    StreamPairSyncGuard sync_guard{compute_stream.get(), copy_stream.get()};
    check_cuda(cudaMemsetAsync(d_out_k_poly, 0, k_poly * sizeof(ExtField), compute_stream.get()),
               "memset comb_blinders d_out_ext");
    check_cuda(cudaMemcpyAsync(d_w.get(), w_row.data(), static_cast<size_t>(m_rows) * sizeof(ExtField),
                               cudaMemcpyHostToDevice, compute_stream.get()),
               "H2D comb_blinders d_w_ext");

    if (k_data > 0ULL) {
        const unsigned grid = static_cast<unsigned>((k_data + 255ULL) / 256ULL);
        if (d_data_opt != nullptr) {
            combine_rows_accum_ext_kernel<<<grid, 256, 0, compute_stream.get()>>>(
                d_data_opt, static_cast<size_t>(m_rows), static_cast<size_t>(k_data), d_w.get(), d_out_k_poly);
            check_cuda(cudaGetLastError(), "combine_rows_accum_ext_kernel resident");
        } else {
            if (use_double_buf) {
                const size_t cnt0 = static_cast<size_t>(std::min<uint64_t>(chunk_rows, m_rows));
                h2d_fast_stream(d_data_slots[0].get(), data_ext_row_major.data(),
                                cnt0 * static_cast<size_t>(k_data) * sizeof(ExtField),
                                copy_stream.get(), "H2D comb_blinders data_ext0");
                check_cuda(cudaEventRecord(h2d_done[0].get(), copy_stream.get()), "record comb_ext h2d0");

                bool slot_used[2] = {false, false};
                size_t chunk_idx = 0;
                for (uint64_t r0 = 0ULL; r0 < m_rows; r0 += chunk_rows, ++chunk_idx) {
                    const size_t cnt = static_cast<size_t>(std::min<uint64_t>(chunk_rows, m_rows - r0));
                    const int cur = static_cast<int>(chunk_idx & 1U);
                    const int next = cur ^ 1;
                    check_cuda(cudaStreamWaitEvent(compute_stream.get(), h2d_done[cur].get(), 0),
                               "wait comb_ext h2d_done");
                    combine_rows_accum_ext_kernel<<<grid, 256, 0, compute_stream.get()>>>(
                        d_data_slots[cur].get(), cnt, static_cast<size_t>(k_data), d_w.get() + r0, d_out_k_poly);
                    check_cuda(cudaGetLastError(), "combine_rows_accum_ext_kernel");
                    check_cuda(cudaEventRecord(compute_done[cur].get(), compute_stream.get()),
                               "record comb_ext compute_done");
                    slot_used[cur] = true;

                    if (r0 + chunk_rows < m_rows) {
                        const uint64_t r_next = r0 + chunk_rows;
                        const size_t cnt_next = static_cast<size_t>(std::min<uint64_t>(chunk_rows, m_rows - r_next));
                        if (slot_used[next]) {
                            check_cuda(cudaStreamWaitEvent(copy_stream.get(), compute_done[next].get(), 0),
                                       "wait comb_ext compute_done");
                        }
                        h2d_fast_stream(d_data_slots[next].get(),
                                        data_ext_row_major.data() + static_cast<size_t>(r_next * k_data),
                                        cnt_next * static_cast<size_t>(k_data) * sizeof(ExtField),
                                        copy_stream.get(), "H2D comb_blinders data_ext next");
                        check_cuda(cudaEventRecord(h2d_done[next].get(), copy_stream.get()),
                                   "record comb_ext h2d_next");
                    }
                }
            } else {
                for (uint64_t r0 = 0; r0 < m_rows; r0 += chunk_rows) {
                    const size_t cnt = static_cast<size_t>(std::min<uint64_t>(chunk_rows, m_rows - r0));
                    h2d_fast_stream(d_data_slots[0].get(), data_ext_row_major.data() + static_cast<size_t>(r0 * k_data),
                                    cnt * static_cast<size_t>(k_data) * sizeof(ExtField),
                                    compute_stream.get(), "H2D comb_blinders data_ext");
                    combine_rows_accum_ext_kernel<<<grid, 256, 0, compute_stream.get()>>>(
                        d_data_slots[0].get(), cnt, static_cast<size_t>(k_data), d_w.get() + r0, d_out_k_poly);
                    check_cuda(cudaGetLastError(), "combine_rows_accum_ext_kernel");
                }
            }
        }
    }

    if (b_tail > 0ULL) {
        const KeyedBlake3Init ks = make_keyed_blake3_init(prf_seed);
        const unsigned grid = static_cast<unsigned>((b_tail + 255ULL) / 256ULL);
        combine_rows_blinders_ext_kernel<<<grid, 256, 0, compute_stream.get()>>>(
            ks, tree_id, m_rows, b_tail, d_w.get(), d_out_k_poly + k_msg);
        check_cuda(cudaGetLastError(), "combine_rows_blinders_ext_kernel");
    }
    check_cuda(cudaStreamSynchronize(copy_stream.get()), "sync comb_ext copy");
    check_cuda(cudaStreamSynchronize(compute_stream.get()), "sync combine_rows_with_blinders_to_device_ext");
    sync_guard.release();
    return true;
}

void combine_rows_with_blinders_to_device_fp_dual(const Seed256& prf_seed0,
                                                  uint32_t tree_id0,
                                                  uint64_t b_tail0,
                                                  uint64_t k_msg0,
                                                  std::span<const ExtField> w_row0,
                                                  ExtField* d_out0,
                                                  const Seed256& prf_seed1,
                                                  uint32_t tree_id1,
                                                  uint64_t b_tail1,
                                                  uint64_t k_msg1,
                                                  std::span<const ExtField> w_row1,
                                                  ExtField* d_out1,
                                                  std::span<const Fp> data_fp_row_major,
                                                  uint64_t m_rows,
                                                  uint64_t k_data,
                                                  const Fp* d_data_opt = nullptr,
                                                  const CompactFpRowSource* compact_source = nullptr) {
    RowTileUpload<Fp> row_upload(data_fp_row_major, m_rows, k_data, compact_source);
    const size_t k_poly0 = static_cast<size_t>(k_msg0 + b_tail0);
    const size_t k_poly1 = static_cast<size_t>(k_msg1 + b_tail1);
    ScopedCudaStream compute_stream(cudaStreamNonBlocking);
    ScopedCudaStream copy_stream(cudaStreamNonBlocking);
    ScopedCudaEvent h2d_done[2];
    ScopedCudaEvent compute_done[2];
    if (m_rows == 0ULL || (k_data == 0ULL && b_tail0 == 0ULL && b_tail1 == 0ULL)) {
        StreamPairSyncGuard empty_guard{compute_stream.get(), nullptr};
        if (k_poly0 > 0) {
            check_cuda(cudaMemsetAsync(d_out0, 0, k_poly0 * sizeof(ExtField), compute_stream.get()),
                       "memset comb_blinders_dual d_out0");
        }
        if (k_poly1 > 0) {
            check_cuda(cudaMemsetAsync(d_out1, 0, k_poly1 * sizeof(ExtField), compute_stream.get()),
                       "memset comb_blinders_dual d_out1");
        }
        check_cuda(cudaStreamSynchronize(compute_stream.get()), "sync comb_blinders_dual empty");
        empty_guard.release();
        return;
    }

    DeviceBuf<ExtField> d_w0(static_cast<size_t>(m_rows), "malloc comb_blinders_dual d_w0");
    DeviceBuf<ExtField> d_w1(static_cast<size_t>(m_rows), "malloc comb_blinders_dual d_w1");
    StreamPairSyncGuard sync_guard{compute_stream.get(), copy_stream.get()};
    check_cuda(cudaMemcpyAsync(d_w0.get(), w_row0.data(), static_cast<size_t>(m_rows) * sizeof(ExtField),
                               cudaMemcpyHostToDevice, compute_stream.get()),
               "H2D comb_blinders_dual d_w0");
    check_cuda(cudaMemcpyAsync(d_w1.get(), w_row1.data(), static_cast<size_t>(m_rows) * sizeof(ExtField),
                               cudaMemcpyHostToDevice, compute_stream.get()),
               "H2D comb_blinders_dual d_w1");

    // Direct narrow-codec dual compact combiner: reads compact bytes ONCE for BOTH trees!
    if (compact_source != nullptr && d_data_opt == nullptr && k_data > 0ULL) {
        const size_t total_elems = static_cast<size_t>(m_rows * k_data);
        auto read = compact_source->lock_device_segments_in_range(0, total_elems);
        StreamPairSyncGuard read_sync_guard{compute_stream.get(), copy_stream.get()};
        const auto segs = read.segments();

        struct DevSlice {
            const uint8_t* ptr;
            size_t col_start;
            size_t col_len;
            ExtField w0;
            ExtField w1;
            FpCodec codec;
        };
        struct HostJob {
            const uint8_t* bytes;
            uint64_t elem_offset;
            uint64_t elem_count;
            FpCodec codec;
        };

        std::vector<CompactCombineDualRowDesc> full_descs;
        std::vector<DevSlice> dev_slices;
        std::vector<HostJob> host_jobs;
        bool any_dev = false;

        for (const auto& seg : segs) {
            if (seg.codec == FpCodec::IMPLICIT_ZERO || seg.count == 0) continue;
            const size_t width = CompactFpRowSource::bytes_per_element(seg.codec);
            const size_t start = std::min(seg.offset, total_elems);
            const size_t stop = std::min(seg.offset + seg.count, total_elems);
            if (stop <= start) continue;
            const size_t len = stop - start;
            if (seg.device_bytes != nullptr) {
                any_dev = true;
                const uint8_t* base = static_cast<const uint8_t*>(seg.device_bytes) + (start - seg.offset) * width;
                uint64_t cur = start;
                const uint64_t end = stop;
                const uint8_t* ptr = base;
                const uint64_t first_col = cur % k_data;
                if (first_col != 0ULL) {
                    const uint64_t take = std::min<uint64_t>(end - cur, k_data - first_col);
                    const uint64_t r = cur / k_data;
                    const ExtField a = w_row0[static_cast<size_t>(r)];
                    const ExtField b = w_row1[static_cast<size_t>(r)];
                    if (!a.is_zero() || !b.is_zero()) {
                        dev_slices.push_back(DevSlice{ptr, static_cast<size_t>(first_col), static_cast<size_t>(take),
                                                      a, b, seg.codec});
                    }
                    cur += take;
                    ptr += static_cast<size_t>(take) * width;
                }
                while (cur + k_data <= end) {
                    const uint64_t r = cur / k_data;
                    const ExtField a = w_row0[static_cast<size_t>(r)];
                    const ExtField b = w_row1[static_cast<size_t>(r)];
                    if (!a.is_zero() || !b.is_zero()) {
                        full_descs.push_back(CompactCombineDualRowDesc{ptr, a, b, seg.codec});
                    }
                    cur += k_data;
                    ptr += static_cast<size_t>(k_data) * width;
                }
                if (cur < end) {
                    const uint64_t take = end - cur;
                    const uint64_t r = cur / k_data;
                    const ExtField a = w_row0[static_cast<size_t>(r)];
                    const ExtField b = w_row1[static_cast<size_t>(r)];
                    if (!a.is_zero() || !b.is_zero()) {
                        dev_slices.push_back(DevSlice{ptr, 0ULL, static_cast<size_t>(take), a, b, seg.codec});
                    }
                }
            } else {
                const uint8_t* ptr = seg.bytes.data() + (start - seg.offset) * width;
                host_jobs.push_back(HostJob{ptr, start, len, seg.codec});
            }
        }

        if (any_dev) read.mark_cuda_work();

        const unsigned grid_k = static_cast<unsigned>(std::min<uint64_t>((k_data + 255ULL) / 256ULL, 65535ULL));
        if (!full_descs.empty()) {
            if (k_poly0 > static_cast<size_t>(k_data)) {
                check_cuda(cudaMemsetAsync(d_out0 + static_cast<size_t>(k_data), 0,
                                           (k_poly0 - static_cast<size_t>(k_data)) * sizeof(ExtField),
                                           compute_stream.get()),
                           "memset comb_compact_dual tail0");
            }
            if (k_poly1 > static_cast<size_t>(k_data)) {
                check_cuda(cudaMemsetAsync(d_out1 + static_cast<size_t>(k_data), 0,
                                           (k_poly1 - static_cast<size_t>(k_data)) * sizeof(ExtField),
                                           compute_stream.get()),
                           "memset comb_compact_dual tail1");
            }
            DeviceBuf<CompactCombineDualRowDesc> d_descs(full_descs.size(), "malloc comb_compact_dual d_descs");
            check_cuda(cudaMemcpyAsync(d_descs.get(), full_descs.data(),
                                       full_descs.size() * sizeof(CompactCombineDualRowDesc),
                                       cudaMemcpyHostToDevice, compute_stream.get()),
                       "H2D comb_compact_dual d_descs");
            combine_compact_full_rows_fp_dual_kernel<true><<<grid_k, 256, 0, compute_stream.get()>>>(
                d_descs.get(), static_cast<uint32_t>(full_descs.size()), static_cast<size_t>(k_data), d_out0, d_out1);
            check_cuda(cudaGetLastError(), "combine_compact_full_rows_fp_dual_kernel");
            check_cuda(cudaStreamSynchronize(compute_stream.get()), "sync comb_compact_dual full_descs");
        } else {
            check_cuda(cudaMemsetAsync(d_out0, 0, k_poly0 * sizeof(ExtField), compute_stream.get()),
                       "memset comb_compact_dual d_out0");
            check_cuda(cudaMemsetAsync(d_out1, 0, k_poly1 * sizeof(ExtField), compute_stream.get()),
                       "memset comb_compact_dual d_out1");
        }

        for (const auto& sl : dev_slices) {
            const unsigned sgrid = static_cast<unsigned>(std::min<size_t>((sl.col_len + 255ULL) / 256ULL, 65535ULL));
            combine_compact_slice_fp_dual_kernel<<<sgrid, 256, 0, compute_stream.get()>>>(
                sl.ptr, sl.col_start, sl.col_len, sl.w0, sl.w1, sl.codec, d_out0, d_out1);
            check_cuda(cudaGetLastError(), "combine_compact_slice_fp_dual_kernel dev");
        }

        if (!host_jobs.empty()) {
            size_t max_job_bytes = 0;
            size_t total_host_bytes = 0;
            for (const auto& j : host_jobs) {
                const size_t b = static_cast<size_t>(j.elem_count) * CompactFpRowSource::bytes_per_element(j.codec);
                max_job_bytes = std::max(max_job_bytes, b);
                total_host_bytes += b;
            }
            const size_t slot_bytes = std::max<size_t>(4096ULL * 8ULL, std::min<size_t>(32ULL << 20, max_job_bytes));
            const bool use_dbuf = (total_host_bytes > slot_bytes);
            DeviceBuf<uint8_t> d_stage[2];
            d_stage[0] = DeviceBuf<uint8_t>(slot_bytes, "malloc comb_compact_dual stage0");
            if (use_dbuf) d_stage[1] = DeviceBuf<uint8_t>(slot_bytes, "malloc comb_compact_dual stage1");
            bool slot_used[2] = {false, false};
            int cur_slot = 0;

            for (const auto& job : host_jobs) {
                const size_t width = CompactFpRowSource::bytes_per_element(job.codec);
                const uint64_t step_elems = std::max<uint64_t>(1ULL, static_cast<uint64_t>(slot_bytes / width));
                for (uint64_t off = 0ULL; off < job.elem_count; off += step_elems) {
                    const uint64_t take = std::min<uint64_t>(step_elems, job.elem_count - off);
                    const int s = use_dbuf ? cur_slot : 0;
                    if (slot_used[s]) {
                        check_cuda(cudaStreamWaitEvent(copy_stream.get(), compute_done[s].get(), 0),
                                   "wait comb_compact_dual compute_done");
                    }
                    h2d_fast_stream(d_stage[s].get(), job.bytes + static_cast<size_t>(off) * width,
                                    static_cast<size_t>(take) * width, copy_stream.get(), "H2D comb_compact_dual chunk", true);
                    check_cuda(cudaEventRecord(h2d_done[s].get(), copy_stream.get()), "record comb_compact_dual h2d");
                    check_cuda(cudaStreamWaitEvent(compute_stream.get(), h2d_done[s].get(), 0),
                               "wait comb_compact_dual h2d");

                    uint64_t cur = job.elem_offset + off;
                    const uint64_t end = cur + take;
                    const uint8_t* ptr = d_stage[s].get();
                    const uint64_t first_col = cur % k_data;
                    if (first_col != 0ULL) {
                        const uint64_t sl = std::min<uint64_t>(end - cur, k_data - first_col);
                        const uint64_t r = cur / k_data;
                        const ExtField a = w_row0[static_cast<size_t>(r)];
                        const ExtField b = w_row1[static_cast<size_t>(r)];
                        if (!a.is_zero() || !b.is_zero()) {
                            const unsigned sg = static_cast<unsigned>(std::min<uint64_t>((sl + 255ULL) / 256ULL, 65535ULL));
                            combine_compact_slice_fp_dual_kernel<<<sg, 256, 0, compute_stream.get()>>>(
                                ptr, static_cast<size_t>(first_col), static_cast<size_t>(sl), a, b, job.codec, d_out0, d_out1);
                            check_cuda(cudaGetLastError(), "combine_compact_slice_fp_dual_kernel host0");
                        }
                        cur += sl;
                        ptr += static_cast<size_t>(sl) * width;
                    }
                    if (cur < end && (end - cur) >= k_data) {
                        const uint64_t full_rows = (end - cur) / k_data;
                        const uint64_t r0 = cur / k_data;
                        combine_compact_strided_rows_fp_dual_kernel<<<grid_k, 256, 0, compute_stream.get()>>>(
                            ptr, static_cast<size_t>(full_rows), static_cast<size_t>(k_data), width,
                            d_w0.get() + r0, d_w1.get() + r0, job.codec, d_out0, d_out1);
                        check_cuda(cudaGetLastError(), "combine_compact_strided_rows_fp_dual_kernel host");
                        cur += full_rows * k_data;
                        ptr += static_cast<size_t>(full_rows * k_data) * width;
                    }
                    if (cur < end) {
                        const uint64_t sl = end - cur;
                        const uint64_t r = cur / k_data;
                        const ExtField a = w_row0[static_cast<size_t>(r)];
                        const ExtField b = w_row1[static_cast<size_t>(r)];
                        if (!a.is_zero() || !b.is_zero()) {
                            const unsigned sg = static_cast<unsigned>(std::min<uint64_t>((sl + 255ULL) / 256ULL, 65535ULL));
                            combine_compact_slice_fp_dual_kernel<<<sg, 256, 0, compute_stream.get()>>>(
                                ptr, 0ULL, static_cast<size_t>(sl), a, b, job.codec, d_out0, d_out1);
                            check_cuda(cudaGetLastError(), "combine_compact_slice_fp_dual_kernel host1");
                        }
                    }
                    check_cuda(cudaEventRecord(compute_done[s].get(), compute_stream.get()),
                               "record comb_compact_dual compute_done");
                    slot_used[s] = true;
                    cur_slot ^= 1;
                }
            }
            check_cuda(cudaStreamSynchronize(copy_stream.get()), "sync comb_compact_dual host copy");
            check_cuda(cudaStreamSynchronize(compute_stream.get()), "sync comb_compact_dual host compute");
        }

        if (b_tail0 > 0ULL) {
            const KeyedBlake3Init ks0 = make_keyed_blake3_init(prf_seed0);
            const unsigned grid = static_cast<unsigned>((b_tail0 + 255ULL) / 256ULL);
            combine_rows_blinders_fp_kernel<<<grid, 256, 0, compute_stream.get()>>>(
                ks0, tree_id0, m_rows, b_tail0, d_w0.get(), d_out0 + k_msg0);
            check_cuda(cudaGetLastError(), "combine_rows_blinders_fp_kernel dual0");
        }
        if (b_tail1 > 0ULL) {
            const KeyedBlake3Init ks1 = make_keyed_blake3_init(prf_seed1);
            const unsigned grid = static_cast<unsigned>((b_tail1 + 255ULL) / 256ULL);
            combine_rows_blinders_fp_kernel<<<grid, 256, 0, compute_stream.get()>>>(
                ks1, tree_id1, m_rows, b_tail1, d_w1.get(), d_out1 + k_msg1);
            check_cuda(cudaGetLastError(), "combine_rows_blinders_fp_kernel dual1");
        }
        check_cuda(cudaStreamSynchronize(copy_stream.get()), "sync comb_compact_dual copy");
        check_cuda(cudaStreamSynchronize(compute_stream.get()), "sync comb_compact_dual compute");
        read_sync_guard.release();
        sync_guard.release();
        return;
    }

    DeviceBuf<Fp> d_data_slots[2];
    const size_t segments = compact_source ? compact_source->segments_in_range(0, m_rows * k_data).size() : 0;
    const auto staging = detail::plan_pcs_u0_staging(m_rows, k_data * sizeof(Fp), d_data_opt != nullptr, segments, 2);
    const uint64_t chunk_rows = staging.rows;
    const bool use_double_buf = staging.slots == 2;
    if (staging.slots != 0) {
        d_data_slots[0] = DeviceBuf<Fp>(static_cast<size_t>(chunk_rows * k_data), "malloc comb_blinders_dual d_data0");
        if (use_double_buf) {
            d_data_slots[1] = DeviceBuf<Fp>(static_cast<size_t>(chunk_rows * k_data), "malloc comb_blinders_dual d_data1");
        }
    }

    check_cuda(cudaMemsetAsync(d_out0, 0, k_poly0 * sizeof(ExtField), compute_stream.get()),
               "memset comb_blinders_dual d_out0");
    check_cuda(cudaMemsetAsync(d_out1, 0, k_poly1 * sizeof(ExtField), compute_stream.get()),
               "memset comb_blinders_dual d_out1");

    if (k_data > 0ULL) {
        const unsigned grid = static_cast<unsigned>((k_data + 255ULL) / 256ULL);
        if (d_data_opt != nullptr) {
            combine_rows_accum_fp_kernel<<<grid, 256, 0, compute_stream.get()>>>(
                d_data_opt, static_cast<size_t>(m_rows), static_cast<size_t>(k_data), d_w0.get(), d_out0);
            check_cuda(cudaGetLastError(), "combine_rows_accum_fp_kernel dual0 resident");
            combine_rows_accum_fp_kernel<<<grid, 256, 0, compute_stream.get()>>>(
                d_data_opt, static_cast<size_t>(m_rows), static_cast<size_t>(k_data), d_w1.get(), d_out1);
            check_cuda(cudaGetLastError(), "combine_rows_accum_fp_kernel dual1 resident");
        } else {
            if (use_double_buf) {
                const size_t cnt0 = static_cast<size_t>(std::min<uint64_t>(chunk_rows, m_rows));
                row_upload.copy(d_data_slots[0].get(), 0, cnt0, copy_stream.get(), "H2D comb_blinders_dual data0");
                check_cuda(cudaEventRecord(h2d_done[0].get(), copy_stream.get()), "record comb_dual h2d0");

                bool slot_used[2] = {false, false};
                size_t chunk_idx = 0;
                for (uint64_t r0 = 0ULL; r0 < m_rows; r0 += chunk_rows, ++chunk_idx) {
                    const size_t cnt = static_cast<size_t>(std::min<uint64_t>(chunk_rows, m_rows - r0));
                    const int cur = static_cast<int>(chunk_idx & 1U);
                    const int next = cur ^ 1;
                    check_cuda(cudaStreamWaitEvent(compute_stream.get(), h2d_done[cur].get(), 0),
                               "wait comb_dual h2d_done");
                    combine_rows_accum_fp_kernel<<<grid, 256, 0, compute_stream.get()>>>(
                        d_data_slots[cur].get(), cnt, static_cast<size_t>(k_data), d_w0.get() + r0, d_out0);
                    check_cuda(cudaGetLastError(), "combine_rows_accum_fp_kernel dual0");
                    combine_rows_accum_fp_kernel<<<grid, 256, 0, compute_stream.get()>>>(
                        d_data_slots[cur].get(), cnt, static_cast<size_t>(k_data), d_w1.get() + r0, d_out1);
                    check_cuda(cudaGetLastError(), "combine_rows_accum_fp_kernel dual1");
                    check_cuda(cudaEventRecord(compute_done[cur].get(), compute_stream.get()),
                               "record comb_dual compute_done");
                    slot_used[cur] = true;

                    if (r0 + chunk_rows < m_rows) {
                        const uint64_t r_next = r0 + chunk_rows;
                        const size_t cnt_next = static_cast<size_t>(std::min<uint64_t>(chunk_rows, m_rows - r_next));
                        if (slot_used[next]) {
                            check_cuda(cudaStreamWaitEvent(copy_stream.get(), compute_done[next].get(), 0),
                                       "wait comb_dual compute_done");
                        }
                        row_upload.copy(d_data_slots[next].get(), r_next, cnt_next, copy_stream.get(), "H2D comb_blinders_dual data next");
                        check_cuda(cudaEventRecord(h2d_done[next].get(), copy_stream.get()),
                                   "record comb_dual h2d_next");
                    }
                }
            } else {
                for (uint64_t r0 = 0; r0 < m_rows; r0 += chunk_rows) {
                    const size_t cnt = static_cast<size_t>(std::min<uint64_t>(chunk_rows, m_rows - r0));
                    row_upload.copy(d_data_slots[0].get(), r0, cnt, compute_stream.get(), "H2D comb_blinders_dual data");
                    combine_rows_accum_fp_kernel<<<grid, 256, 0, compute_stream.get()>>>(
                        d_data_slots[0].get(), cnt, static_cast<size_t>(k_data), d_w0.get() + r0, d_out0);
                    check_cuda(cudaGetLastError(), "combine_rows_accum_fp_kernel dual0 single");
                    combine_rows_accum_fp_kernel<<<grid, 256, 0, compute_stream.get()>>>(
                        d_data_slots[0].get(), cnt, static_cast<size_t>(k_data), d_w1.get() + r0, d_out1);
                    check_cuda(cudaGetLastError(), "combine_rows_accum_fp_kernel dual1 single");
                }
            }
        }
    }

    if (b_tail0 > 0ULL) {
        const KeyedBlake3Init ks0 = make_keyed_blake3_init(prf_seed0);
        const unsigned grid = static_cast<unsigned>((b_tail0 + 255ULL) / 256ULL);
        combine_rows_blinders_fp_kernel<<<grid, 256, 0, compute_stream.get()>>>(
            ks0, tree_id0, m_rows, b_tail0, d_w0.get(), d_out0 + k_msg0);
        check_cuda(cudaGetLastError(), "combine_rows_blinders_fp_kernel dual0");
    }
    if (b_tail1 > 0ULL) {
        const KeyedBlake3Init ks1 = make_keyed_blake3_init(prf_seed1);
        const unsigned grid = static_cast<unsigned>((b_tail1 + 255ULL) / 256ULL);
        combine_rows_blinders_fp_kernel<<<grid, 256, 0, compute_stream.get()>>>(
            ks1, tree_id1, m_rows, b_tail1, d_w1.get(), d_out1 + k_msg1);
        check_cuda(cudaGetLastError(), "combine_rows_blinders_fp_kernel dual1");
    }
    check_cuda(cudaStreamSynchronize(copy_stream.get()), "sync comb_dual copy");
    check_cuda(cudaStreamSynchronize(compute_stream.get()), "sync combine_rows_with_blinders_to_device_fp_dual");
    sync_guard.release();
}

}  // namespace

bool cuda_combine_rows_with_blinders_fp(const Seed256& prf_seed,
                                        uint32_t tree_id,
                                        std::span<const Fp> data_fp_row_major,
                                        uint64_t m_rows,
                                        uint64_t k_data,
                                        uint64_t b_tail,
                                        uint64_t k_msg,
                                        std::span<const ExtField> w_row,
                                        std::span<ExtField> out_row,
                                        const Fp* d_data_opt) {
    return cuda_combine_rows_with_blinders_fp(
        prf_seed, tree_id, data_fp_row_major, m_rows, k_data,
        b_tail, k_msg, w_row, out_row, d_data_opt, nullptr);
}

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
                                        const CompactFpRowSource* compact_source) {
    const size_t k_poly = static_cast<size_t>(k_msg + b_tail);
    ARCHZKP_CHECK(w_row.size() == static_cast<size_t>(m_rows) && out_row.size() == k_poly);
    ARCHZKP_CHECK(k_data <= k_msg);
    if (m_rows == 0ULL || (k_data == 0ULL && b_tail == 0ULL)) {
        std::fill(out_row.begin(), out_row.end(), ExtField::zero());
        return true;
    }

    const uint64_t fixed_bytes = k_poly * sizeof(ExtField) + kCombineRowsReserve;
    const uint64_t free_vram = cuda_query_free_vram_bytes();
    if (free_vram < fixed_bytes) return false;
    DeviceBuf<ExtField> d_accum(k_poly, "malloc comb_blinders d_accum");
    if (!combine_rows_with_blinders_to_device_fp(
            prf_seed, tree_id, data_fp_row_major, m_rows, k_data, b_tail, k_msg,
            w_row, d_accum.get(), d_data_opt, compact_source, free_vram - fixed_bytes)) return false;
    d2h_fast(out_row.data(), d_accum.get(), k_poly * sizeof(ExtField), "D2H comb_blinders fp");
    return true;
}

bool cuda_combine_rows_with_blinders_ext(const Seed256& prf_seed,
                                         uint32_t tree_id,
                                         std::span<const ExtField> data_ext_row_major,
                                         uint64_t m_rows,
                                         uint64_t k_data,
                                         uint64_t b_tail,
                                         uint64_t k_msg,
                                         std::span<const ExtField> w_row,
                                         std::span<ExtField> out_row,
                                         const ExtField* d_data_opt) {
    const size_t k_poly = static_cast<size_t>(k_msg + b_tail);
    ARCHZKP_CHECK(data_ext_row_major.size() == static_cast<size_t>(m_rows * k_data));
    ARCHZKP_CHECK(w_row.size() == static_cast<size_t>(m_rows) && out_row.size() == k_poly);
    ARCHZKP_CHECK(k_data <= k_msg);
    if (m_rows == 0ULL || (k_data == 0ULL && b_tail == 0ULL)) {
        std::fill(out_row.begin(), out_row.end(), ExtField::zero());
        return true;
    }

    const uint64_t fixed_bytes = k_poly * sizeof(ExtField) + kCombineRowsReserve;
    const uint64_t free_vram = cuda_query_free_vram_bytes();
    if (free_vram < fixed_bytes) return false;
    DeviceBuf<ExtField> d_accum(k_poly, "malloc comb_blinders d_accum_ext");
    if (!combine_rows_with_blinders_to_device_ext(
            prf_seed, tree_id, data_ext_row_major, m_rows, k_data, b_tail, k_msg,
            w_row, d_accum.get(), d_data_opt, free_vram - fixed_bytes)) return false;
    d2h_fast(out_row.data(), d_accum.get(), k_poly * sizeof(ExtField), "D2H comb_blinders ext");
    return true;
}

void cuda_matrix_row_dots_batch_fp(std::span<const Fp> data_row_major,
                                   size_t m_rows,
                                   size_t row_stride,
                                   std::span<const RowDotQuery> queries,
                                   const Fp* d_data_opt) {
    cuda_matrix_row_dots_batch_fp(
        data_row_major, m_rows, row_stride, queries, d_data_opt, nullptr);
}

void cuda_matrix_row_dots_batch_fp(std::span<const Fp> data_row_major,
                                   size_t m_rows,
                                   size_t row_stride,
                                   std::span<const RowDotQuery> queries,
                                   const Fp* d_data_opt,
                                   const CompactFpRowSource* compact_source) {
    if (m_rows == 0 || queries.empty()) return;
    RowTileUpload<Fp> row_upload(data_row_major, m_rows, row_stride, compact_source);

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
        DefaultStreamSyncGuard sync_guard;
        check_cuda(cudaMemset(d_all_dots.get(), 0, q_cnt * m_rows * sizeof(ExtField)), "memset d_all_dots_fp");

        for (size_t r0 = 0; r0 < m_rows; r0 += chunk_rows) {
            const size_t cnt = std::min<size_t>(chunk_rows, m_rows - r0);
            const Fp* chunk_d_ptr = has_res_data ? (d_data_opt + r0 * row_stride) : d_data.get();
            if (!has_res_data) {
                row_upload.copy(d_data.get(), r0, cnt, nullptr, "H2D row_dots data_fp");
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
        sync_guard.release();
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

void cuda_copy_merkle_nodes(const void* d_tree_nodes, size_t offset, std::span<Digest256> nodes) {
    const auto* src = static_cast<const uint8_t*>(d_tree_nodes) + offset * sizeof(Digest256);
    d2h_fast(nodes.data(), src, nodes.size_bytes(), "D2H gpu_tree nodes");
}

bool cuda_export_merkle_cache(const void* d_tree_nodes, size_t leaves, size_t heap_count, bool tiled,
                              const std::function<bool(std::span<const Digest256>)>& write_nodes) {
    ScopedCudaDevice device(d_tree_nodes);
    ScopedCudaStream stream(cudaStreamNonBlocking);
    constexpr size_t kStripeNodes = (16ULL << 20) / sizeof(Digest256);
    const size_t stripe = std::min(kStripeNodes, std::max(heap_count - 1, tiled ? leaves : 0));
    Digest256* storage = nullptr;
    check_cuda(cudaMallocHost(reinterpret_cast<void**>(&storage), 2 * stripe * sizeof(Digest256)),
               "allocate Merkle cache pinned buffers");
    const auto release = [](Digest256* p) { (void)cudaFreeHost(p); };
    const std::unique_ptr<Digest256, decltype(release)> pinned(storage, release);
    StreamPairSyncGuard sync{stream.get(), nullptr};
    const auto* tree = static_cast<const Digest256*>(d_tree_nodes);

    auto write_range = [&](size_t offset, size_t count) {
        auto stage = [&](size_t pos, Digest256* dst) {
            const size_t size = std::min(stripe, count - pos);
            check_cuda(cudaMemcpyAsync(dst, tree + offset + pos, size * sizeof(Digest256),
                                       cudaMemcpyDeviceToHost, stream.get()), "stage Merkle cache nodes");
            return size;
        };
        if (count == 0) return true;
        auto* ready = pinned.get();
        auto* next = ready + stripe;
        size_t size = stage(0, ready);
        for (size_t pos = 0; pos < count;) {
            check_cuda(cudaStreamSynchronize(stream.get()), "synchronize Merkle cache stripe");
            pos += size;
            const size_t next_size = (pos < count) ? stage(pos, next) : 0;
            if (!write_nodes({ready, size})) return false;
            std::swap(ready, next);
            size = next_size;
        }
        return true;
    };

    if (tiled && !write_range(leaves, leaves)) return false;
    const Digest256 zero{};
    return write_nodes({&zero, 1}) && write_range(1, heap_count - 1);
}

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

CapMerkleOpening cuda_extract_cap_merkle_opening_from_gpu_half_tree(const void* d_internal_nodes,
                                                                    uint64_t n_code,
                                                                    uint32_t requested_cap_depth,
                                                                    std::span<const uint64_t> col_indices,
                                                                    std::span<const Salt128> col_salts,
                                                                    std::span<const Digest256> sibling_leaf_hashes) {
    ARCHZKP_CHECK(d_internal_nodes != nullptr && is_pow2_u64(n_code) && n_code >= 2ULL);
    ARCHZKP_CHECK(col_indices.size() == col_salts.size());
    ARCHZKP_CHECK(sibling_leaf_hashes.size() == col_indices.size());
    const uint32_t depth = log2_exact_u64(n_code);
    const uint32_t h = CapMerkleOpening::effective_cap_depth(depth, requested_cap_depth);
    ARCHZKP_CHECK(h < depth);
    const size_t cap_start = size_t(1) << h;
    const size_t steps = static_cast<size_t>(depth - h);

    CapMerkleOpening op;
    op.tree_depth = depth;
    op.cap_depth = h;
    op.cap_nodes.resize(cap_start);
    const auto* d_bytes = static_cast<const uint8_t*>(d_internal_nodes);
    check_cuda(cudaMemcpy(op.cap_nodes.data(), d_bytes + cap_start * 32ULL,
                          cap_start * 32ULL, cudaMemcpyDeviceToHost),
               "D2H gpu_half_tree cap_nodes");
    op.col_salts.assign(col_salts.begin(), col_salts.end());

    const size_t q = col_indices.size();
    op.sibling_hashes.resize(q * steps);
    for (size_t k = 0; k < q; ++k) {
        ARCHZKP_CHECK(col_indices[k] < n_code);
        op.sibling_hashes[k * steps] = sibling_leaf_hashes[k];
    }

    const size_t upper_steps = steps - 1;
    const size_t total_upper = q * upper_steps;
    if (total_upper > 0) {
        std::vector<uint64_t> sib_indices;
        sib_indices.reserve(total_upper);
        for (size_t k = 0; k < q; ++k) {
            uint64_t idx = (n_code + col_indices[k]) >> 1U;
            for (size_t s = 1; s < steps; ++s) {
                sib_indices.push_back(idx ^ 1ULL);
                idx >>= 1U;
            }
        }
        DeviceBuf<uint64_t> d_idx(total_upper, "malloc gather_half_merkle d_idx");
        DeviceBuf<uint8_t> d_out(total_upper * 32ULL, "malloc gather_half_merkle d_out");
        check_cuda(cudaMemcpy(d_idx.get(), sib_indices.data(), total_upper * sizeof(uint64_t), cudaMemcpyHostToDevice),
                   "H2D gather_half_merkle d_idx");
        const unsigned grid = static_cast<unsigned>((total_upper + 255ULL) / 256ULL);
        gather_merkle_nodes_kernel<<<grid, 256>>>(d_bytes, d_idx.get(), static_cast<uint32_t>(total_upper), d_out.get());
        check_cuda(cudaGetLastError(), "gather_merkle_nodes_kernel half");
        std::vector<Digest256> h_upper(total_upper);
        check_cuda(cudaMemcpy(h_upper.data(), d_out.get(), total_upper * 32ULL, cudaMemcpyDeviceToHost),
                   "D2H gather_half_merkle d_out");
        for (size_t k = 0; k < q; ++k) {
            std::memcpy(op.sibling_hashes.data() + k * steps + 1,
                        h_upper.data() + k * upper_steps,
                        upper_steps * sizeof(Digest256));
        }
    }
    return op;
}

namespace {

template <typename T>
bool cuda_commit_master_tree_impl(const JointMatrixLayout& layout,
                                  const Seed256& prf_seed,
                                  std::span<const T> data_row_major,
                                  std::span<const ExtField> periodic_mask_cw,
                                  std::span<T> coeffs_out_optional,
                                  std::span<T> cw_out_optional,
                                  bool allow_gpu_resident_tree,
                                  GpuCommitResult& result_out,
                                  bool allow_gpu_resident_data,
                                  const T* existing_d_data_opt = nullptr,
                                  const CompactFpRowSource* compact_source = nullptr,
                                  uint64_t merkle_keep_reserve = 0) {
    constexpr bool kIsExt = std::is_same_v<T, ExtField>;
    const bool prof_on = archzkp_profile_enabled_cuda();
    const auto t_wall_start = prof_on ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    const uint64_t m_rows = layout.m_rows;
    const uint64_t k_data = layout.k_data;
    const uint64_t b_tail = layout.b_tail;
    const uint64_t k_msg = layout.k_msg;
    const uint64_t k_poly = layout.k_poly;
    const uint32_t rate_inv = layout.rate_inv;
    const uint64_t n_code = layout.n_code;

    if (m_rows == 0ULL || k_msg < 2ULL || n_code < 256ULL) {
        return false;
    }
    ARCHZKP_CHECK(k_poly == k_msg + b_tail && k_data <= k_msg && b_tail <= k_msg);
    RowTileUpload<T> row_upload(data_row_major, m_rows, k_data, compact_source);
    if (layout.has_periodic_mask) {
        ARCHZKP_CHECK(periodic_mask_cw.size() == layout.n_zk_code);
    }

    const uint64_t header_bytes = layout.has_periodic_mask ? 88ULL : 64ULL;
    const uint64_t total_leaf_bytes = header_bytes + m_rows * sizeof(T);
    const uint32_t req_slots = compute_blake3_state_slots(total_leaf_bytes);
    if (req_slots > kMaxB3StackDepth + 1U) {
        return false;
    }

    const uint64_t free_vram = static_cast<uint64_t>(cuda_query_free_vram_bytes());
    constexpr uint64_t kHeadroom = kMasterCommitHeadroom;
    if (free_vram <= kHeadroom + (512ULL << 20)) {
        return false;
    }

    const bool coset_fold_tail = (b_tail > 0ULL);
    const size_t active_len = static_cast<size_t>(std::max<uint64_t>(k_data, b_tail));
    size_t packed_stride = 0;
    if constexpr (!kIsExt) {
        if (coeffs_out_optional.empty()) packed_stride = master_fp_packed_stride(layout);
    }
    const uint64_t coeff_stride = packed_stride != 0 ? packed_stride : k_msg;
    const uint64_t data_bytes = m_rows * k_data * sizeof(T);
    const uint64_t row_k_bytes = k_msg * sizeof(T);
    const uint64_t row_coeff_bytes = coeff_stride * sizeof(T);
    const uint64_t row_fold_extra_bytes = coset_fold_tail ? (2ULL * b_tail * sizeof(T)) : 0ULL;
    const uint64_t min_ws_per_row = row_coeff_bytes + 2ULL * row_k_bytes + row_fold_extra_bytes;
    const uint64_t pm_bytes = layout.has_periodic_mask ? (layout.n_zk_code * sizeof(ExtField)) : 0ULL;
    const uint64_t per_col_state_bytes = static_cast<uint64_t>(req_slots) * 32ULL;
    const uint64_t full_state_bytes = n_code * per_col_state_bytes;
    const uint64_t full_tree_bytes = 2ULL * n_code * 32ULL;
    const uint64_t leaves_only_bytes = n_code * 32ULL;

    const bool has_existing_d_data = (existing_d_data_opt != nullptr);
    // Never pin huge (>= 32..40 GiB) data matrices on an 80 GiB H100 (leave >= 54 GiB for >= 32 GiB
    // matrices and >= 36 GiB for smaller matrices) so downstream IOPs & Merkle heaps fit cleanly!
    const uint64_t data_keep_floor = (data_bytes >= (32ULL << 30)) ? (54ULL << 30) : (36ULL << 30);
    bool keep_gpu_data =
        !compact_source && !has_existing_d_data && allow_gpu_resident_data && (data_bytes >= (1ULL << 16)) &&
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
    while (max_rows > 8ULL && max_rows * min_ws_per_row > (usable_vram / 3ULL)) {
        max_rows -= 8ULL;
    }
    auto chunks = plan_commit_chunks(m_rows, max_rows, kIsExt, layout.has_periodic_mask);
    uint64_t max_cr = 0ULL;
    for (const auto& ch : chunks) {
        if (ch.chunk_rows > max_cr) max_cr = ch.chunk_rows;
    }
    bool multi_chunk = (chunks.size() > 1);

    // Determine GPU state & tree placement with guaranteed zero-OOM budget.
    // Supports three leaf placement modes:
    //   1. FullTree         : full 2*n_code Merkle heap resident in VRAM during final chunk.
    //   2. LeavesOnly       : monolithic n_code leaves in VRAM + post-chunk promote/tiled build.
    //   3. SlicedHostLeaves : only a per-batch leaf slice (`cb * k_msg * 32 B`) has to fit
    //                         alongside the working buffers. Its leaves can stream to the host
    //                         or occupy finished CV planes until canonical tiles are assembled.
    uint64_t min_chunk_ws = max_cr * min_ws_per_row + pm_bytes;
    if (max_rows > 8ULL &&
        (min_chunk_ws + (multi_chunk ? full_state_bytes : 0ULL) + full_tree_bytes > usable_vram)) {
        max_rows = 8ULL;
        chunks = plan_commit_chunks(m_rows, max_rows, kIsExt, layout.has_periodic_mask);
        max_cr = 0ULL;
        for (const auto& ch : chunks) {
            if (ch.chunk_rows > max_cr) max_cr = ch.chunk_rows;
        }
        multi_chunk = (chunks.size() > 1);
        min_chunk_ws = max_cr * min_ws_per_row + pm_bytes;
    }
    if (keep_gpu_data && (min_chunk_ws + full_tree_bytes + (multi_chunk ? full_state_bytes : 0ULL) > usable_vram)) {
        keep_gpu_data = false;
        usable_vram = free_vram - kHeadroom;
    }

    enum class CommitLeafMode { FullTree, LeavesOnly, SlicedHostLeaves };
    struct CommitVramPlan {
        bool valid = false;
        CommitLeafMode leaf_mode = CommitLeafMode::FullTree;
        uint32_t outer_coset_step = 1U;
        uint32_t coset_batch = 1U;
        uint32_t outer_passes = 1U;
        uint64_t leaf_stage_bytes = 0ULL;
    };

    uint64_t stage_slot_bytes = static_cast<uint64_t>(max_cr) * k_data * sizeof(T);
    const uint64_t one_coset_leaf_bytes = k_msg * 32ULL;

    auto eval_plan = [&](CommitLeafMode mode, bool split_cv_prefix = false) -> CommitVramPlan {
        CommitVramPlan plan{};
        plan.leaf_mode = mode;
        const uint64_t min_leaf_b =
            (mode == CommitLeafMode::FullTree)
                ? full_tree_bytes
                : ((mode == CommitLeafMode::LeavesOnly) ? leaves_only_bytes : one_coset_leaf_bytes);
        if (min_chunk_ws + min_leaf_b > usable_vram) {
            return plan;
        }
        const auto state_bytes = [&](uint32_t ocs) {
            if (split_cv_prefix) {
                // One plane for every coset, plus an active-CV plane for the first suffix group.
                return leaves_only_bytes + static_cast<uint64_t>(ocs) * one_coset_leaf_bytes;
            }
            return multi_chunk ? static_cast<uint64_t>(ocs) * k_msg * per_col_state_bytes : uint64_t(0);
        };
        // 1. Maximize outer_coset_step (minimize outer_passes = PCIe sweeps of data_row_major!).
        uint32_t best_ocs = 0U;
        if (!multi_chunk) {
            best_ocs = rate_inv;
        } else {
            for (uint32_t ocs = rate_inv; ocs >= 1U; ocs >>= 1U) {
                const uint64_t st_b = state_bytes(ocs);
                if (min_chunk_ws + st_b + min_leaf_b <= usable_vram) {
                    best_ocs = ocs;
                    break;
                }
                if (ocs == 1U) break;
            }
        }
        if (best_ocs == 0U) {
            return plan;
        }
        const uint64_t st_b = state_bytes(best_ocs);
        const uint64_t reserve_stage =
            (mode == CommitLeafMode::SlicedHostLeaves && !keep_gpu_data && !has_existing_d_data && multi_chunk)
                ? stage_slot_bytes
                : 0ULL;

        // 2. For winning outer_coset_step, maximize coset_batch <= best_ocs within usable_vram & 40 GiB ws cap.
        uint32_t best_cb = 1U;
        for (uint32_t cb = best_ocs; cb > 1U; cb >>= 1U) {
            const uint64_t cw_scratch_mult = coset_fold_tail ? (static_cast<uint64_t>(cb) + 1ULL)
                                                             : (2ULL * static_cast<uint64_t>(cb));
            const uint64_t ws_core = max_cr * (row_coeff_bytes + cw_scratch_mult * row_k_bytes + row_fold_extra_bytes);
            const uint64_t leaf_b =
                (mode == CommitLeafMode::SlicedHostLeaves) ? (static_cast<uint64_t>(cb) * one_coset_leaf_bytes)
                                                           : min_leaf_b;
            if (ws_core <= (40ULL << 30) &&
                ws_core + pm_bytes + st_b + leaf_b + reserve_stage <= usable_vram) {
                best_cb = cb;
                break;
            }
        }
        plan.valid = true;
        plan.outer_coset_step = best_ocs;
        plan.coset_batch = best_cb;
        plan.outer_passes = rate_inv / best_ocs;
        plan.leaf_stage_bytes =
            (mode == CommitLeafMode::SlicedHostLeaves) ? (static_cast<uint64_t>(best_cb) * one_coset_leaf_bytes)
                                                       : min_leaf_b;
        return plan;
    };

    const CommitVramPlan plan_full = eval_plan(CommitLeafMode::FullTree);
    const CommitVramPlan plan_leaves = eval_plan(CommitLeafMode::LeavesOnly);
    const CommitVramPlan plan_sliced = eval_plan(CommitLeafMode::SlicedHostLeaves);

    // Choose best monolithic plan (preferring LeavesOnly + post-chunk promote if it strictly reduces outer_passes
    // or strictly increases coset_batch while post-chunk promote still fits cleanly in free VRAM).
    const uint64_t post_free_est = free_vram - (keep_gpu_data ? data_bytes : 0ULL);
    const bool can_post_promote = (full_tree_bytes + leaves_only_bytes + (1ULL << 30) <= post_free_est);

    CommitVramPlan chosen{};
    if (plan_full.valid) {
        chosen = plan_full;
        if (plan_leaves.valid &&
            (plan_leaves.outer_passes < chosen.outer_passes ||
             (plan_leaves.outer_passes == chosen.outer_passes &&
              plan_leaves.coset_batch > chosen.coset_batch && can_post_promote))) {
            chosen = plan_leaves;
        }
    } else if (plan_leaves.valid) {
        chosen = plan_leaves;
    }

    // Upgrade to SlicedHostLeaves whenever monolithic plans fail OR SlicedHostLeaves strictly reduces outer_passes
    // (eliminating the outer_passes = 8 PCIe cliff on 8B T=128 and 1.5B T=256!).
    if (plan_sliced.valid && (!chosen.valid || plan_sliced.outer_passes < chosen.outer_passes)) {
        chosen = plan_sliced;
    }

    constexpr uint64_t kBlake3ChunkBytes = 1024ULL;
    bool use_two_chunk_inplace = false;
    size_t prefix_chunk_count = 0;
    uint32_t two_chunk_ocs_suf = rate_inv;
    uint32_t two_chunk_cb = 1U;
    uint64_t two_chunk_max_rows = max_rows;
    bool two_chunk_need_suf_buf = false;

    // Exact 2-chunk in-place single-slot CV mode (1024 < total_leaf_bytes <= 2048, e.g., Tree 1 m_rows=130):
    // - Keeps only ONE SoA CV buffer (d_state_cv = n_code * 32 B = 8 GiB on 8B, 4 GiB on 3B) across ALL cosets,
    //   eliminates 8 GiB host leaf malloc + 8 GiB PCIe D2H (SlicedHostLeaves), unlocks larger max_rows (16..32)
    //   and cb=2 dual-stream NTT+BLAKE3 overlap, and flows straight into GPU Half-Merkle after a ~6 ms transpose!
    if constexpr (!kIsExt) {
        const bool two_chunk_eligible =
            !keep_gpu_data && cw_out_optional.empty() && coeffs_out_optional.empty() &&
            (total_leaf_bytes > kBlake3ChunkBytes) && (total_leaf_bytes <= 2ULL * kBlake3ChunkBytes) &&
            (m_rows > 8ULL) && (k_msg >= 2ULL) &&
            (2ULL * leaves_only_bytes + (512ULL << 20) <= free_vram);
        if (two_chunk_eligible) {
            const uint64_t prefix_rows = (kBlake3ChunkBytes - header_bytes) / sizeof(T);
            const uint64_t suffix_rows = m_rows - prefix_rows;
            const uint64_t first_align = layout.has_periodic_mask ? 5ULL : 8ULL;

            struct TwoChunkCand {
                bool valid = false;
                uint64_t mr = 8ULL;
                uint64_t cand_max_cr = 8ULL;
                uint32_t cb = 1U;
                uint32_t ocs_suf = 1U;
                bool need_suf_buf = false;
                size_t pref_count = 0;
                std::vector<CommitChunkPlan> schedule;
            };

            auto eval_two_chunk = [&](uint64_t mr, uint32_t want_cb, bool single_suffix_only) -> TwoChunkCand {
                TwoChunkCand c{};
                if (want_cb == 0U || want_cb > rate_inv) return c;
                if (single_suffix_only && suffix_rows > mr) return c;

                std::vector<CommitChunkPlan> sched;
                uint64_t c0 = first_align;
                while (c0 + 8ULL <= mr && c0 + 8ULL <= prefix_rows) {
                    c0 += 8ULL;
                }
                sched.push_back(CommitChunkPlan{0ULL, c0, true, false});
                uint64_t r = c0;
                while (r < prefix_rows) {
                    const uint64_t rem = prefix_rows - r;
                    const uint64_t take = std::min<uint64_t>(rem, mr);
                    sched.push_back(CommitChunkPlan{r, take, false, false});
                    r += take;
                }
                const size_t pref_cnt = sched.size();
                r = prefix_rows;
                while (r < m_rows) {
                    const uint64_t rem = m_rows - r;
                    if (rem <= mr) {
                        sched.push_back(CommitChunkPlan{r, rem, false, true});
                        break;
                    }
                    sched.push_back(CommitChunkPlan{r, mr, false, false});
                    r += mr;
                }
                const bool need_suf = (sched.size() - pref_cnt) > 1;
                if (single_suffix_only && need_suf) return c;

                uint64_t mcr = 0ULL;
                for (const auto& ch : sched) {
                    if (ch.chunk_rows > mcr) mcr = ch.chunk_rows;
                }
                const uint64_t cw_scratch_mult = coset_fold_tail ? (static_cast<uint64_t>(want_cb) + 1ULL)
                                                                 : (2ULL * static_cast<uint64_t>(want_cb));
                const uint64_t ws_core =
                    mcr * (row_coeff_bytes + cw_scratch_mult * row_k_bytes + row_fold_extra_bytes);
                if (ws_core + pm_bytes + leaves_only_bytes > usable_vram) {
                    return c;
                }

                uint32_t best_ocs = 0U;
                if (!need_suf) {
                    best_ocs = rate_inv;
                } else {
                    for (uint32_t ocs = rate_inv; ocs >= want_cb; ocs >>= 1U) {
                        const uint64_t suf_b = static_cast<uint64_t>(ocs) * one_coset_leaf_bytes;
                        if (ws_core + pm_bytes + leaves_only_bytes + suf_b <= usable_vram) {
                            best_ocs = ocs;
                            break;
                        }
                        if (ocs == want_cb || ocs == 1U) break;
                    }
                }
                if (best_ocs == 0U) return c;

                c.valid = true;
                c.mr = mr;
                c.cand_max_cr = mcr;
                c.cb = want_cb;
                c.ocs_suf = best_ocs;
                c.need_suf_buf = need_suf;
                c.pref_count = pref_cnt;
                c.schedule = std::move(sched);
                return c;
            };

            TwoChunkCand best_tc{};
            const uint32_t dual_cb = std::min<uint32_t>(2U, rate_inv);
            // Priority: (1) cb=2 + single suffix chunk (0 B d_cv_suf), (2) cb=2 + multi suffix,
            //           (3) cb=1 + single suffix chunk, (4) cb=1 + multi suffix.
            const uint64_t kMrAll[] = {32ULL, 24ULL, 16ULL, 8ULL};
            auto try_tier = [&](uint32_t cb_try, bool single_suf) {
                if (best_tc.valid) return;
                for (uint64_t mr : kMrAll) {
                    if (single_suf && mr < suffix_rows) continue;
                    TwoChunkCand c = eval_two_chunk(mr, cb_try, single_suf);
                    if (c.valid) {
                        best_tc = std::move(c);
                        return;
                    }
                }
            };
            if (dual_cb > 1U) {
                try_tier(dual_cb, true);
                try_tier(dual_cb, false);
            }
            try_tier(1U, true);
            try_tier(1U, false);

            if (best_tc.valid) {
                const bool chosen_is_fast_full =
                    chosen.valid &&
                    (chosen.leaf_mode == CommitLeafMode::FullTree) &&
                    (chosen.outer_passes == 1U) &&
                    (max_rows >= 16ULL) &&
                    (chosen.coset_batch >= std::min<uint32_t>(2U, rate_inv));
                const bool beats_chosen =
                    !chosen_is_fast_full &&
                    (!chosen.valid ||
                     (chosen.leaf_mode == CommitLeafMode::SlicedHostLeaves) ||
                     (chosen.outer_passes > 1U) ||
                     (best_tc.mr > max_rows) ||
                     (best_tc.mr == max_rows && best_tc.cb > chosen.coset_batch) ||
                     (chosen.leaf_mode == CommitLeafMode::LeavesOnly && best_tc.cb >= chosen.coset_batch));
                if (beats_chosen) {
                    use_two_chunk_inplace = true;
                    two_chunk_max_rows = best_tc.mr;
                    two_chunk_cb = best_tc.cb;
                    two_chunk_ocs_suf = best_tc.ocs_suf;
                    two_chunk_need_suf_buf = best_tc.need_suf_buf;
                    prefix_chunk_count = best_tc.pref_count;
                    chunks = std::move(best_tc.schedule);
                    max_rows = two_chunk_max_rows;
                    max_cr = best_tc.cand_max_cr;
                    multi_chunk = true;
                    stage_slot_bytes = static_cast<uint64_t>(max_cr) * k_data * sizeof(T);
                    chosen.valid = true;
                    chosen.leaf_mode = CommitLeafMode::LeavesOnly;
                    chosen.outer_coset_step = two_chunk_ocs_suf;
                    chosen.coset_batch = two_chunk_cb;
                    chosen.outer_passes = rate_inv / two_chunk_ocs_suf;
                    chosen.leaf_stage_bytes = 0ULL;
                }
            }
        }
    }

    if (!chosen.valid) {
        return false;
    }

    if (!use_two_chunk_inplace && req_slots == 2U && multi_chunk && chosen.outer_coset_step < rate_inv &&
        k_data != 0ULL && !keep_gpu_data && !has_existing_d_data) {
        const uint64_t prefix_rows = (kBlake3ChunkBytes - header_bytes) / sizeof(T);
        const auto split = eval_plan(CommitLeafMode::SlicedHostLeaves, true);
        const uint64_t suffix_rows = m_rows - prefix_rows;
        if (split.valid && prefix_rows + suffix_rows * split.outer_passes < m_rows * chosen.outer_passes) {
            chosen = split;
            auto boundary = std::find_if(chunks.begin(), chunks.end(), [&](const CommitChunkPlan& ch) {
                return ch.row_start + ch.chunk_rows > prefix_rows;
            });
            if (boundary->row_start < prefix_rows) {
                const uint64_t rows = prefix_rows - boundary->row_start;
                const CommitChunkPlan prefix{boundary->row_start, rows, boundary->is_first, false};
                boundary->row_start += rows;
                boundary->chunk_rows -= rows;
                boundary->is_first = false;
                boundary = chunks.insert(boundary, prefix) + 1;
            }
            prefix_chunk_count = static_cast<size_t>(boundary - chunks.begin());
        }
    }

    const bool split_cv_prefix = (!use_two_chunk_inplace) && (prefix_chunk_count != 0);
    bool gpu_full_tree = (!use_two_chunk_inplace) && (chosen.leaf_mode == CommitLeafMode::FullTree);
    const bool sliced_host_leaves = (!use_two_chunk_inplace) && (chosen.leaf_mode == CommitLeafMode::SlicedHostLeaves);
    const uint32_t outer_coset_step = chosen.outer_coset_step;
    const uint32_t coset_batch = chosen.coset_batch;
    const uint64_t leaves_stage_bytes = chosen.leaf_stage_bytes;
    const bool compact_merkle = n_code >= kHostMerkleBatchLeaves;
    const bool retain_leaf_slices = compact_merkle && split_cv_prefix;

    const KeyedBlake3Init ks = make_keyed_blake3_init(prf_seed);
    const uint32_t log_k_msg = log2_exact_u64(k_msg);
    const uint32_t log_rate_inv = log2_exact_u64(rate_inv);
    const uint32_t flags = (layout.is_ext ? 1U : 0U) | (layout.has_periodic_mask ? 2U : 0U);
    const uint64_t zk_mask = layout.has_periodic_mask ? (layout.n_zk_code - 1ULL) : 0ULL;
    const bool skip_final_transpose = cw_out_optional.empty();

    ScopedCudaStream compute_stream(cudaStreamNonBlocking);
    ScopedCudaStream copy_stream(cudaStreamNonBlocking);
    ScopedCudaStream hash_stream(cudaStreamNonBlocking);

    GpuEventTimerBucket t_pack(prof_on);
    GpuEventTimerBucket t_blind(prof_on);
    GpuEventTimerBucket t_ntt(prof_on);
    GpuEventTimerBucket t_hash(prof_on);
    GpuEventTimerBucket t_xpose(prof_on);

    DeviceBuf<T> d_full_data;
    if (keep_gpu_data) {
        d_full_data = DeviceBuf<T>(static_cast<size_t>(m_rows * k_data), "malloc commit d_full_data");
    }

    DeviceBuf<ExtField> d_pm;
    std::optional<ScopedCudaEvent> pm_ready;
    if (layout.has_periodic_mask) {
        d_pm = DeviceBuf<ExtField>(periodic_mask_cw.size(), "malloc commit d_pm");
        h2d_fast_stream(d_pm.get(), periodic_mask_cw.data(), periodic_mask_cw.size() * sizeof(ExtField),
                        copy_stream.get(), "H2D commit d_pm");
        pm_ready.emplace();
        check_cuda(cudaEventRecord(pm_ready->get(), copy_stream.get()), "record commit pm_ready");
        check_cuda(cudaStreamWaitEvent(compute_stream.get(), pm_ready->get(), 0), "wait commit pm_ready compute");
        check_cuda(cudaStreamWaitEvent(hash_stream.get(), pm_ready->get(), 0), "wait commit pm_ready hash");
    }

    DeviceBuf<T> d_coeffs(static_cast<size_t>(max_cr * coeff_stride), "malloc commit d_coeffs");
    DeviceBuf<T> d_base_prefix;
    DeviceBuf<T> d_tail;
    if (coset_fold_tail) {
        d_base_prefix = DeviceBuf<T>(static_cast<size_t>(max_cr * b_tail), "malloc commit d_base_prefix");
        d_tail = DeviceBuf<T>(static_cast<size_t>(max_cr * b_tail), "malloc commit d_tail");
    }
    DeviceBuf<T> d_coset_cw(static_cast<size_t>(max_cr * coset_batch * k_msg), "malloc commit d_coset_cw");
    DeviceBuf<T> d_rs_scratch(static_cast<size_t>(max_cr * (coset_fold_tail ? 1ULL : coset_batch) * k_msg),
                              "malloc commit d_rs_scratch");

    DeviceBuf<uint32_t> d_state_cv;
    DeviceBuf<uint32_t> d_cv_suf;
    const uint64_t suf_stride = static_cast<uint64_t>(outer_coset_step) * k_msg;
    const uint64_t state_stride = static_cast<uint64_t>(split_cv_prefix ? coset_batch : outer_coset_step) * k_msg;
    if (use_two_chunk_inplace) {
        d_state_cv = DeviceBuf<uint32_t>(static_cast<size_t>(8ULL * n_code), "malloc commit 2chunk d_cv0");
        if (two_chunk_need_suf_buf) {
            d_cv_suf = DeviceBuf<uint32_t>(static_cast<size_t>(8ULL * suf_stride), "malloc commit 2chunk d_cv_suf");
        }
    } else if (multi_chunk) {
        const uint64_t planes = split_cv_prefix ? (static_cast<uint64_t>(rate_inv) + outer_coset_step) / coset_batch
                                               : req_slots;
        d_state_cv = DeviceBuf<uint32_t>(
            static_cast<size_t>(planes * 8ULL * state_stride), "malloc commit d_state_cv");
    }

    // Fused direct decode + pretranspose for CompactFpRowSource (both all-resident AND mixed host+GPU!):
    // Eliminates d_in_stage[0..1] (up to 8.58 GiB VRAM) and 139+ GiB of intermediate Fp HBM3 traffic!
    std::optional<CompactFpRowSource::DeviceRead> full_compact_read;
    DeviceBuf<CompactSegmentDesc> d_all_compact_descs;
    DeviceBuf<CompactSegmentDesc> d_chunk_compact_descs;
    DeviceBuf<uint8_t> d_compact_host_stage;
    std::optional<ScopedCudaEvent> compact_h2d_done;
    std::optional<ScopedCudaEvent> compact_pack_done;
    bool compact_stage_in_use = false;
    uint32_t num_all_compact_descs = 0U;
    bool direct_compact_pack = false;
    bool direct_compact_staged = false;
    const uint64_t free_after_core_ws = static_cast<uint64_t>(cuda_query_free_vram_bytes());
    if constexpr (!kIsExt) {
        if (compact_source != nullptr && packed_stride != 0 && k_data > 0ULL &&
            !has_existing_d_data && !keep_gpu_data) {
            auto read = compact_source->lock_device_segments_in_range(0, static_cast<size_t>(m_rows * k_data));
            const auto segs = read.segments();
            const size_t total_el = static_cast<size_t>(m_rows * k_data);
            const bool any_dev = std::any_of(segs.begin(), segs.end(), [](const auto& seg) {
                return seg.device_bytes != nullptr;
            });
            const bool all_res = std::all_of(segs.begin(), segs.end(), [&](const auto& seg) {
                const size_t off = std::min(seg.offset, total_el);
                const size_t end = std::min(seg.offset + seg.count, total_el);
                return end <= off || seg.device_bytes != nullptr || seg.codec == FpCodec::IMPLICIT_ZERO;
            });
            if (all_res) {
                std::vector<CompactSegmentDesc> h_descs;
                h_descs.reserve(2 * segs.size() + 2);
                size_t filled = 0;
                for (const auto& seg : segs) {
                    const size_t off = std::min(seg.offset, total_el);
                    const size_t end = std::min(seg.offset + seg.count, total_el);
                    if (off > filled) {
                        h_descs.push_back({nullptr, filled, off - filled, 0U, FpCodec::IMPLICIT_ZERO});
                    }
                    if (end > off) {
                        const uint8_t* ptr = static_cast<const uint8_t*>(seg.device_bytes);
                        if (ptr != nullptr && off > seg.offset) {
                            ptr += (off - seg.offset) * CompactFpRowSource::bytes_per_element(seg.codec);
                        }
                        h_descs.push_back({ptr, off, end - off, 0U, seg.codec});
                    }
                    filled = std::max(filled, end);
                }
                if (filled < total_el) {
                    h_descs.push_back({nullptr, filled, total_el - filled, 0U, FpCodec::IMPLICIT_ZERO});
                }
                if (!h_descs.empty() && h_descs.size() <= static_cast<size_t>(UINT32_MAX)) {
                    d_all_compact_descs = DeviceBuf<CompactSegmentDesc>(h_descs.size(), "malloc direct compact pack descs");
                    check_cuda(cudaMemcpy(d_all_compact_descs.get(), h_descs.data(),
                                          h_descs.size() * sizeof(CompactSegmentDesc), cudaMemcpyHostToDevice),
                               "H2D direct compact pack descs");
                    num_all_compact_descs = static_cast<uint32_t>(h_descs.size());
                    if (any_dev) read.mark_cuda_work();
                    full_compact_read.emplace(std::move(read));
                    direct_compact_pack = true;
                }
            } else {
                // Mixed GPU + host compact segments: compute exact per-chunk compact host staging budget.
                uint64_t max_chunk_host_bytes = 0ULL;
                size_t max_chunk_descs = 0;
                for (const auto& ch : chunks) {
                    const size_t ch_first = static_cast<size_t>(ch.row_start * k_data);
                    const size_t ch_end = static_cast<size_t>((ch.row_start + ch.chunk_rows) * k_data);
                    uint64_t host_b = 0ULL;
                    size_t descs = 0;
                    size_t filled = ch_first;
                    for (const auto& seg : segs) {
                        const size_t off = std::max(seg.offset, ch_first);
                        const size_t end = std::min(seg.offset + seg.count, ch_end);
                        if (end <= off) continue;
                        if (off > filled) ++descs;
                        ++descs;
                        if (seg.device_bytes == nullptr && seg.codec != FpCodec::IMPLICIT_ZERO) {
                            const uint64_t len_b =
                                static_cast<uint64_t>(end - off) * CompactFpRowSource::bytes_per_element(seg.codec);
                            host_b += (len_b + 7ULL) & ~7ULL;
                        }
                        filled = std::max(filled, end);
                    }
                    if (filled < ch_end) ++descs;
                    if (host_b > max_chunk_host_bytes) max_chunk_host_bytes = host_b;
                    if (descs > max_chunk_descs) max_chunk_descs = descs;
                }
                const uint64_t stage_need =
                    max_chunk_host_bytes + static_cast<uint64_t>(max_chunk_descs) * sizeof(CompactSegmentDesc);
                if (max_chunk_host_bytes > 0ULL && max_chunk_descs > 0 &&
                    max_chunk_descs <= static_cast<size_t>(UINT32_MAX) &&
                    stage_need + leaves_stage_bytes + (512ULL << 20) <= free_after_core_ws &&
                    stage_need <= free_after_core_ws / 2ULL) {
                    d_compact_host_stage = DeviceBuf<uint8_t>(
                        static_cast<size_t>(max_chunk_host_bytes), "malloc commit compact host stage");
                    d_chunk_compact_descs = DeviceBuf<CompactSegmentDesc>(
                        max_chunk_descs, "malloc commit compact chunk descs");
                    compact_h2d_done.emplace();
                    compact_pack_done.emplace();
                    if (any_dev) read.mark_cuda_work();
                    full_compact_read.emplace(std::move(read));
                    direct_compact_pack = true;
                    direct_compact_staged = true;
                }
            }
        }
    }

    // 1- or 2-slot device staging for async H2D/compute overlap when !keep_gpu_data && !has_existing_d_data!
    // Even 1 staging slot unlocks full H2D/compute overlap because unpack (~1 ms) frees d_in_stage[0]
    // immediately while compute_stream spends hundreds of ms on RS encode + BLAKE3 leaf hashing.
    const uint64_t free_after_ws = static_cast<uint64_t>(cuda_query_free_vram_bytes());
    const bool want_stage =
        (!direct_compact_pack && !keep_gpu_data && !has_existing_d_data && k_data > 0ULL &&
         (chunks.size() > 1 || outer_coset_step < rate_inv));
    const auto count_stage_slots = [&](uint64_t leaf_bytes) {
        if (want_stage) {
            if (2ULL * stage_slot_bytes + leaf_bytes + (1ULL << 30) <= free_after_ws) {
                return 2;
            }
            if (stage_slot_bytes + leaf_bytes + (1536ULL << 20) <= free_after_ws) {
                return 1;
            }
        }
        return 0;
    };
    const int suffix_stage_slots = count_stage_slots(leaves_stage_bytes);
    int stage_slots = split_cv_prefix ? count_stage_slots(0) : suffix_stage_slots;
    DeviceBuf<T> d_in_stage[2];
    ScopedCudaEvent stage_h2d_done[2];
    ScopedCudaEvent stage_unpack_done[2];
    bool stage_slot_used[2] = {false, false};
    for (int s = 0; s < stage_slots; ++s) {
        d_in_stage[s] = DeviceBuf<T>(static_cast<size_t>(max_cr * k_data),
                                     (s == 0) ? "malloc commit d_in_stage0" : "malloc commit d_in_stage1");
    }

    ScopedCudaEventVec ntt_done(coset_batch);
    ScopedCudaEventVec hash_done(coset_batch);
    std::vector<bool> hash_slot_busy(coset_batch, false);
    const bool overlap_blinders =
        coset_fold_tail && direct_compact_pack && !direct_compact_staged &&
        !keep_gpu_data && !has_existing_d_data && coeffs_out_optional.empty();
    ScopedCudaEvent blind_done;
    ScopedCudaEvent tail_done;
    bool tail_used = false;
    auto wait_all_hash_on_compute = [&]() {
        for (uint32_t s = 0U; s < coset_batch; ++s) {
            if (hash_slot_busy[s]) {
                check_cuda(cudaStreamWaitEvent(compute_stream.get(), hash_done[s], 0),
                           "wait commit hash_done on compute");
                hash_slot_busy[s] = false;
            }
        }
    };

    DeviceBuf<uint8_t> d_tree_buf;
    DeviceBuf<uint8_t> d_leaves_only;
    DeviceBuf<uint8_t> d_leaf_slice;
    StreamTripleSyncGuard sync_guard{compute_stream.get(), copy_stream.get(), hash_stream.get()};

    result_out.host_tree_nodes.clear();
    result_out.host_tree_nodes_aligned.reset();
    result_out.gpu_tree_nodes.reset();
    result_out.gpu_tree_is_half = false;
    result_out.gpu_data.reset();
    result_out.host_merkle_tiles.reset();
    Digest256* host_leaves_base = nullptr;

    std::vector<T> h_cw_tmp;
    if (!cw_out_optional.empty()) {
        h_cw_tmp.resize(static_cast<size_t>(max_cr * coset_batch * k_msg));
    }
    std::vector<T> h_coeffs_tmp;
    std::vector<T> h_tail_tmp;
    if (!coeffs_out_optional.empty()) {
        ARCHZKP_CHECK(coeffs_out_optional.size() == static_cast<size_t>(m_rows * k_poly));
        if (coset_fold_tail) {
            h_coeffs_tmp.resize(static_cast<size_t>(max_cr * k_msg));
            h_tail_tmp.resize(static_cast<size_t>(max_cr * b_tail));
        }
    }
    const Fp omega_r = (log_rate_inv > 0U) ? primitive_root_of_unity(log_rate_inv) : Fp::one();
    uint32_t saved_log_n1 = 0U;
    uint32_t saved_log_n2 = log_k_msg;

    // Pre-stage chunk 0 into d_full_data when keeping data resident (subsequent chunks overlap with GPU compute!).
    if (keep_gpu_data && !chunks.empty()) {
        const auto& ch0 = chunks[0];
        row_upload.copy(d_full_data.get() + static_cast<size_t>(ch0.row_start * k_data),
                        ch0.row_start, ch0.chunk_rows, copy_stream.get(), "H2D commit data chunk0");
    }

    const bool need_zero_pad_tail = !coeffs_out_optional.empty();
    std::vector<CompactSegmentDesc> h_chunk_descs;

    auto commit_chunks = [&](uint32_t outer_c0, uint32_t inner_c_end, size_t chunk_begin,
                             size_t chunk_end, uint64_t bytes_hashed, bool prefix_sweep) {
        ARCHZKP_CHECK(!keep_gpu_data || chunk_begin == 0);
        if (stage_slots > 0) {
            const auto& ch0 = chunks[chunk_begin];
            if (stage_slot_used[0]) {
                check_cuda(cudaStreamWaitEvent(copy_stream.get(), stage_unpack_done[0].get(), 0),
                           "wait commit stage_unpack0");
            }
            row_upload.copy(d_in_stage[0].get(), ch0.row_start, ch0.chunk_rows, copy_stream.get(), "H2D commit stage chunk0");
            check_cuda(cudaEventRecord(stage_h2d_done[0].get(), copy_stream.get()), "record commit stage_h2d0");
        }

        for (size_t ci = chunk_begin; ci < chunk_end; ++ci) {
            const auto& ch = chunks[ci];
            const uint64_t cr = ch.chunk_rows;
            const uint64_t chunk_bytes =
                (ch.is_first ? header_bytes : 0ULL) + cr * sizeof(T);
            if (!ch.is_last) {
                ARCHZKP_CHECK(((bytes_hashed + chunk_bytes) % 64ULL) == 0ULL);
            }
            const uint64_t next_bytes = bytes_hashed + chunk_bytes;
            const int cur_slot = (stage_slots == 2) ? static_cast<int>((ci - chunk_begin) & 1U) : 0;
            const int next_slot = (stage_slots == 2) ? (cur_slot ^ 1) : 0;

            // Allocate leaves destination once just in time for the final chunk of the first outer coset pass.
            uint8_t* d_leaves_dst = nullptr;
            if (!use_two_chunk_inplace && ch.is_last) {
                if (gpu_full_tree) {
                    if (outer_c0 == 0U) {
                        d_tree_buf = DeviceBuf<uint8_t>(static_cast<size_t>(full_tree_bytes), "malloc commit d_tree");
                    }
                    d_leaves_dst = d_tree_buf.get() + static_cast<size_t>(n_code) * 32ULL;
                } else if (sliced_host_leaves) {
                    if (outer_c0 == 0U) {
                        d_leaf_slice = DeviceBuf<uint8_t>(static_cast<size_t>(leaves_stage_bytes),
                                                          "malloc commit d_leaf_slice");
                        if (!retain_leaf_slices) {
                            if (compact_merkle) {
                                result_out.host_merkle_tiles = allocate_host_merkle_tiles(n_code);
                                host_leaves_base = result_out.host_merkle_tiles->leaves.data();
                            } else if (full_tree_bytes >= (16ULL << 20)) {
                                result_out.host_tree_nodes_aligned =
                                    AlignedDigestBuffer(static_cast<size_t>(2ULL * n_code), false);
                                host_leaves_base = result_out.host_tree_nodes_aligned.data() + n_code;
                            } else {
                                result_out.host_tree_nodes.resize(static_cast<size_t>(2ULL * n_code));
                                host_leaves_base = result_out.host_tree_nodes.data() + n_code;
                            }
                        }
                    }
                    d_leaves_dst = d_leaf_slice.get();
                } else {
                    if (outer_c0 == 0U) {
                        d_leaves_only = DeviceBuf<uint8_t>(static_cast<size_t>(leaves_only_bytes), "malloc commit d_leaves");
                    }
                    d_leaves_dst = d_leaves_only.get();
                }
            }

            // 1. Acquire device pointer to compact [0..k_data) for chunk ci (or fuse decode + pretranspose directly!)
            if constexpr (!kIsExt) {
                if (direct_compact_pack) {
                    const CompactSegmentDesc* d_use_descs = d_all_compact_descs.get();
                    uint32_t num_use_descs = num_all_compact_descs;
                    if (direct_compact_staged) {
                        if (compact_stage_in_use) {
                            check_cuda(cudaStreamWaitEvent(copy_stream.get(), compact_pack_done->get(), 0),
                                       "wait commit compact_pack_done");
                        }
                        const size_t ch_first = static_cast<size_t>(ch.row_start * k_data);
                        const size_t ch_end = static_cast<size_t>((ch.row_start + cr) * k_data);
                        h_chunk_descs.clear();
                        const auto segs = full_compact_read->segments();
                        size_t filled = ch_first;
                        uint64_t stage_off = 0ULL;
                        for (const auto& seg : segs) {
                            const size_t off = std::max(seg.offset, ch_first);
                            const size_t end = std::min(seg.offset + seg.count, ch_end);
                            if (end <= off) continue;
                            if (off > filled) {
                                h_chunk_descs.push_back({nullptr, filled, off - filled, 0U, FpCodec::IMPLICIT_ZERO});
                            }
                            const size_t len = end - off;
                            if (seg.codec == FpCodec::IMPLICIT_ZERO) {
                                h_chunk_descs.push_back({nullptr, off, len, 0U, FpCodec::IMPLICIT_ZERO});
                            } else if (seg.device_bytes != nullptr) {
                                const size_t width = CompactFpRowSource::bytes_per_element(seg.codec);
                                const uint8_t* dev_ptr =
                                    static_cast<const uint8_t*>(seg.device_bytes) + (off - seg.offset) * width;
                                h_chunk_descs.push_back({dev_ptr, off, len, 0U, seg.codec});
                            } else {
                                const size_t width = CompactFpRowSource::bytes_per_element(seg.codec);
                                const size_t copy_bytes = len * width;
                                const uint8_t* src_ptr = seg.bytes.data() + (off - seg.offset) * width;
                                uint8_t* dst_ptr = d_compact_host_stage.get() + stage_off;
                                h2d_fast_stream(dst_ptr, src_ptr, copy_bytes, copy_stream.get(),
                                                "H2D commit compact host seg", true);
                                h_chunk_descs.push_back({dst_ptr, off, len, 0U, seg.codec});
                                stage_off += (static_cast<uint64_t>(copy_bytes) + 7ULL) & ~7ULL;
                            }
                            filled = std::max(filled, end);
                        }
                        if (filled < ch_end) {
                            h_chunk_descs.push_back({nullptr, filled, ch_end - filled, 0U, FpCodec::IMPLICIT_ZERO});
                        }
                        h2d_fast_stream(d_chunk_compact_descs.get(), h_chunk_descs.data(),
                                        h_chunk_descs.size() * sizeof(CompactSegmentDesc), copy_stream.get(),
                                        "H2D commit compact chunk descs", true);
                        check_cuda(cudaEventRecord(compact_h2d_done->get(), copy_stream.get()),
                                   "record commit compact_h2d_done");
                        check_cuda(cudaStreamWaitEvent(compute_stream.get(), compact_h2d_done->get(), 0),
                                   "wait commit compact_h2d_done");
                        d_use_descs = d_chunk_compact_descs.get();
                        num_use_descs = static_cast<uint32_t>(h_chunk_descs.size());
                    }

                    const uint32_t log_n2_p = log_k_msg - (log_k_msg / 2U);
                    const uint64_t n2_p = 1ULL << log_n2_p;
                    const uint64_t active_rows_p = packed_stride >> log_n2_p;
                    const uint64_t tx = (n2_p + 31ULL) >> 5U;
                    const uint64_t ty = (active_rows_p + 31ULL) >> 5U;
                    const uint64_t total_tiles = cr * tx * ty;
                    const unsigned grid = static_cast<unsigned>(std::min<uint64_t>(total_tiles, 1ULL << 20));
                    t_pack.begin(compute_stream.get());
                    if (grid > 0U) {
                        pack_resident_compact_fp_rs_kernel<<<grid, dim3(32, 8), 0, compute_stream.get()>>>(
                            d_use_descs, num_use_descs,
                            ch.row_start, cr, k_data, b_tail,
                            packed_stride, active_rows_p, log_n2_p,
                            d_coeffs.get(), coset_fold_tail ? d_base_prefix.get() : nullptr);
                        check_cuda(cudaGetLastError(), "pack_resident_compact_fp_rs_kernel");
                    }
                    t_pack.end(compute_stream.get());
                    if (direct_compact_staged) {
                        check_cuda(cudaEventRecord(compact_pack_done->get(), compute_stream.get()),
                                   "record commit compact_pack_done");
                        compact_stage_in_use = true;
                    }
                }
            }
            if (!direct_compact_pack) {
                const T* d_chunk_in = nullptr;
                if (has_existing_d_data) {
                    d_chunk_in = existing_d_data_opt + static_cast<size_t>(ch.row_start * k_data);
                } else if (keep_gpu_data) {
                    d_chunk_in = d_full_data.get() + static_cast<size_t>(ch.row_start * k_data);
                } else if (stage_slots > 0) {
                    check_cuda(cudaStreamWaitEvent(compute_stream.get(), stage_h2d_done[cur_slot].get(), 0),
                               "wait commit stage_h2d");
                    d_chunk_in = d_in_stage[cur_slot].get();
                } else {
                    if (ci > 0 || outer_c0 > 0U) {
                        check_cuda(cudaStreamSynchronize(compute_stream.get()), "sync before reuse d_rs_scratch");
                    }
                    row_upload.copy(d_rs_scratch.get(), ch.row_start, cr, copy_stream.get(), "H2D commit data chunk");
                    if (compact_source != nullptr) {
                        check_cuda(cudaStreamSynchronize(copy_stream.get()), "sync compact commit input");
                    }
                    d_chunk_in = d_rs_scratch.get();
                }

                // Prepare active coefficients once per chunk. The first NTT stage supplies the zero tail.
                t_pack.begin(compute_stream.get());
                if constexpr (!kIsExt) {
                    if (packed_stride != 0) {
                        // cuda_pack_fp_rs_coefficients uses d_coset_cw as scratch -> wait pending hash_stream reads!
                        wait_all_hash_on_compute();
                        cuda_pack_fp_rs_coefficients(d_chunk_in, d_coset_cw.get(), d_coeffs.get(),
                                                      cr, k_data, active_len, k_msg, compute_stream.get());
                    }
                }
                if (need_zero_pad_tail) {
                    const uint64_t total_c = cr * k_msg;
                    const unsigned grid = static_cast<unsigned>(std::min<uint64_t>((total_c + 255ULL) / 256ULL, 65535ULL));
                    unpack_data_and_zero_pad_kernel<T, true><<<grid, 256, 0, compute_stream.get()>>>(
                        d_chunk_in, d_coeffs.get(), cr, k_data, 0ULL, k_msg);
                    check_cuda(cudaGetLastError(), "unpack_data_and_zero_pad_kernel<true>");
                } else if (packed_stride == 0 && k_data > 0ULL) {
                    const uint64_t total_c = cr * k_data;
                    const unsigned grid = static_cast<unsigned>(std::min<uint64_t>((total_c + 255ULL) / 256ULL, 65535ULL));
                    unpack_data_and_zero_pad_kernel<T, false><<<grid, 256, 0, compute_stream.get()>>>(
                        d_chunk_in, d_coeffs.get(), cr, k_data, 0ULL, k_msg);
                    check_cuda(cudaGetLastError(), "unpack_data_and_zero_pad_kernel<false>");
                }
                if (coset_fold_tail) {
                    const uint64_t total_bl = cr * b_tail;
                    const unsigned grid = static_cast<unsigned>(std::min<uint64_t>((total_bl + 255ULL) / 256ULL, 65535ULL));
                    save_base_prefix_kernel<T><<<grid, 256, 0, compute_stream.get()>>>(
                        d_chunk_in, d_base_prefix.get(), cr, k_data, b_tail);
                    check_cuda(cudaGetLastError(), "save_base_prefix_kernel");
                }
                t_pack.end(compute_stream.get());
                if (stage_slots > 0) {
                    check_cuda(cudaEventRecord(stage_unpack_done[cur_slot].get(), compute_stream.get()),
                               "record commit stage_unpack_done");
                    stage_slot_used[cur_slot] = true;
                }
            }

            // 3. Fill deterministic keyed-BLAKE3 blinding tails R_r[0..b_tail) directly on GPU!
            // When direct_compact_pack (all-resident) leaves copy_stream idle, run blinders concurrently on
            // copy_stream (pure ALU) while compute_stream runs previous NTT tail + compact pack (pure HBM3)!
            if (coset_fold_tail) {
                const uint64_t total_bl = cr * b_tail;
                const unsigned grid = static_cast<unsigned>(std::min<uint64_t>((total_bl + 255ULL) / 256ULL, 65535ULL));
                const cudaStream_t blind_stream = overlap_blinders ? copy_stream.get() : compute_stream.get();
                if (overlap_blinders && tail_used) {
                    check_cuda(cudaStreamWaitEvent(copy_stream.get(), tail_done.get(), 0),
                               "wait commit tail_done for blinders");
                }
                t_blind.begin(blind_stream);
                if constexpr (!kIsExt) {
                    fill_fp_blinders_kernel<<<grid, 256, 0, blind_stream>>>(
                        ks, layout.tree_id, ch.row_start, cr, b_tail, d_tail.get());
                    check_cuda(cudaGetLastError(), "fill_fp_blinders_kernel commit");
                } else {
                    fill_ext_blinders_kernel<<<grid, 256, 0, blind_stream>>>(
                        ks, layout.tree_id, ch.row_start, cr, b_tail, d_tail.get());
                    check_cuda(cudaGetLastError(), "fill_ext_blinders_kernel commit");
                }
                t_blind.end(blind_stream);
                if (overlap_blinders) {
                    check_cuda(cudaEventRecord(blind_done.get(), copy_stream.get()), "record commit blind_done");
                    check_cuda(cudaStreamWaitEvent(compute_stream.get(), blind_done.get(), 0),
                               "wait commit blind_done on compute");
                }
            }

            if (outer_c0 == 0U && !coeffs_out_optional.empty()) {
                check_cuda(cudaStreamSynchronize(compute_stream.get()), "sync before D2H coeffs");
                if (!coset_fold_tail) {
                    d2h_fast(coeffs_out_optional.data() + static_cast<size_t>(ch.row_start * k_poly),
                             d_coeffs.get(), static_cast<size_t>(cr * k_msg) * sizeof(T), "D2H commit cache coeffs");
                } else {
                    d2h_fast(h_coeffs_tmp.data(), d_coeffs.get(),
                             static_cast<size_t>(cr * k_msg) * sizeof(T), "D2H commit cache coeffs data");
                    d2h_fast(h_tail_tmp.data(), d_tail.get(),
                             static_cast<size_t>(cr * b_tail) * sizeof(T), "D2H commit cache coeffs tail");
                    for (uint64_t r = 0; r < cr; ++r) {
                        T* dst_row = coeffs_out_optional.data() + static_cast<size_t>((ch.row_start + r) * k_poly);
                        std::memcpy(dst_row, h_coeffs_tmp.data() + static_cast<size_t>(r * k_msg),
                                    static_cast<size_t>(k_msg) * sizeof(T));
                        std::memcpy(dst_row + static_cast<size_t>(k_msg),
                                    h_tail_tmp.data() + static_cast<size_t>(r * b_tail),
                                    static_cast<size_t>(b_tail) * sizeof(T));
                    }
                }
            }

            // 4. Coset-batched RS encode + BLAKE3-256 leaf hashing (dual-stream NTT/BLAKE3 overlapped!).
            const bool touches_cv_stack =
                !use_two_chunk_inplace && !prefix_sweep && (req_slots > 1U) &&
                (ch.is_last || ((next_bytes >> 10U) > (bytes_hashed >> 10U)));
            const bool overlap_coset_hash =
                coset_fold_tail && cw_out_optional.empty() && (use_two_chunk_inplace || !ch.is_last);
            const size_t coset_slot_elems = static_cast<size_t>(max_cr * k_msg);

            for (uint32_t c0 = outer_c0; c0 < inner_c_end; c0 += coset_batch) {
                const uint32_t gc_cnt = std::min<uint32_t>(coset_batch, inner_c_end - c0);
                uint32_t out_log_n1 = 0U;
                uint32_t out_log_n2 = log_k_msg;

                if (overlap_coset_hash) {
                    // Overlap 1-coset fold+NTT on compute_stream with 1-coset BLAKE3 leaf hashing on hash_stream!
                    // Fixed max_cr*k_msg slot spacing keeps slots 100% disjoint even across variable-cr chunks!
                    const uint64_t total_bl = cr * b_tail;
                    const unsigned fgrid = static_cast<unsigned>(std::min<uint64_t>((total_bl + 255ULL) / 256ULL, 65535ULL));
                    uint32_t base_state_c_off = c0 - outer_c0;
                    uint32_t* d_batch_state = d_state_cv.get();
                    if (split_cv_prefix) {
                        const uint32_t group = c0 / outer_coset_step;
                        const uint32_t lane = (c0 % outer_coset_step) / coset_batch;
                        const uint32_t planes_per_lane = chosen.outer_passes + 1U;
                        const uint64_t plane = static_cast<uint64_t>(lane) * planes_per_lane + group +
                                               (prefix_sweep ? 1U : 0U);
                        d_batch_state += plane * state_stride * 8ULL;
                        base_state_c_off = 0U;
                    }

                    for (uint32_t gc = 0U; gc < gc_cnt; ++gc) {
                        if (hash_slot_busy[gc]) {
                            check_cuda(cudaStreamWaitEvent(compute_stream.get(), hash_done[gc], 0),
                                       "wait commit hash_done slot");
                            hash_slot_busy[gc] = false;
                        }
                        const uint32_t cur_c = c0 + gc;
                        const Fp shift = omega_r.pow(cur_c);
                        T* d_cw_slice = d_coset_cw.get() + static_cast<size_t>(gc) * coset_slot_elems;

                        t_ntt.begin(compute_stream.get());
                        const bool is_last_coset_of_chunk = (cur_c + 1U == inner_c_end);
                        if constexpr (!kIsExt) {
                            if (packed_stride != 0) {
                                const uint32_t log_n2_p = log_k_msg - (log_k_msg / 2U);
                                const uint64_t active_rows_p = packed_stride >> log_n2_p;
                                fold_tail_into_pretransposed_coeffs_kernel<<<fgrid, 256, 0, compute_stream.get()>>>(
                                    d_base_prefix.get(), d_tail.get(), d_coeffs.get(),
                                    cr, b_tail, packed_stride, active_rows_p, log_n2_p, shift);
                                check_cuda(cudaGetLastError(), "fold_tail_into_pretransposed_coeffs_kernel master");
                                if (overlap_blinders && is_last_coset_of_chunk) {
                                    check_cuda(cudaEventRecord(tail_done.get(), compute_stream.get()), "record commit tail_done");
                                    tail_used = true;
                                }
                                cuda_rs_encode_cosets_pretransposed_fp(
                                    d_coeffs.get(), cr, active_len, k_msg, rate_inv, cur_c, 1U, d_cw_slice,
                                    d_rs_scratch.get(), skip_final_transpose, out_log_n1, out_log_n2, compute_stream.get());
                            } else {
                                fold_tail_into_coeffs_kernel<Fp><<<fgrid, 256, 0, compute_stream.get()>>>(
                                    d_base_prefix.get(), d_tail.get(), d_coeffs.get(), cr, b_tail, k_msg, shift);
                                check_cuda(cudaGetLastError(), "fold_tail_into_coeffs_kernel master");
                                if (overlap_blinders && is_last_coset_of_chunk) {
                                    check_cuda(cudaEventRecord(tail_done.get(), compute_stream.get()), "record commit tail_done");
                                    tail_used = true;
                                }
                                cuda_rs_encode_cosets_device_fused_fp(
                                    d_coeffs.get(), cr, active_len, k_msg, rate_inv, cur_c, 1U, d_cw_slice,
                                    d_rs_scratch.get(), skip_final_transpose, out_log_n1, out_log_n2, compute_stream.get());
                            }
                        } else {
                            fold_tail_into_coeffs_kernel<ExtField><<<fgrid, 256, 0, compute_stream.get()>>>(
                                d_base_prefix.get(), d_tail.get(), d_coeffs.get(), cr, b_tail, k_msg, shift);
                            check_cuda(cudaGetLastError(), "fold_tail_into_coeffs_kernel master");
                            if (overlap_blinders && is_last_coset_of_chunk) {
                                check_cuda(cudaEventRecord(tail_done.get(), compute_stream.get()), "record commit tail_done");
                                tail_used = true;
                            }
                            cuda_rs_encode_cosets_device_fused_ext(
                                d_coeffs.get(), static_cast<size_t>(cr), active_len, static_cast<size_t>(k_msg),
                                rate_inv, cur_c, 1U, d_cw_slice, d_rs_scratch.get(),
                                skip_final_transpose, out_log_n1, out_log_n2, compute_stream.get());
                        }
                        t_ntt.end(compute_stream.get());
                        saved_log_n1 = out_log_n1;
                        saved_log_n2 = out_log_n2;

                        check_cuda(cudaEventRecord(ntt_done[gc], compute_stream.get()), "record commit ntt_done");
                        check_cuda(cudaStreamWaitEvent(hash_stream.get(), ntt_done[gc], 0), "wait commit ntt_done");

                        t_hash.begin(hash_stream.get());
                        if (use_two_chunk_inplace) {
                            if constexpr (!kIsExt) {
                                const unsigned hgrid_1c = static_cast<unsigned>((k_msg + 255ULL) / 256ULL);
                                hash_master_cosets_chunk_fp_2chunk_kernel<<<hgrid_1c, 256, 0, hash_stream.get()>>>(
                                    layout.tree_id, flags, m_rows, k_msg, log_k_msg, out_log_n1, out_log_n2,
                                    log_rate_inv, n_code, cur_c, 1U, suf_stride, (cur_c - outer_c0),
                                    zk_mask, layout.has_periodic_mask, cr, ch.is_first, ch.is_last,
                                    bytes_hashed, ks, d_cw_slice, d_pm.get(),
                                    d_state_cv.get(), d_cv_suf.get(), true);
                                check_cuda(cudaGetLastError(), "hash_master_cosets_chunk_fp_2chunk_kernel");
                            }
                        } else {
                            const uint32_t eff_state_c_off = base_state_c_off + gc;
                            const uint32_t leaf_log_stride = sliced_host_leaves ? log2_exact_u64(gc_cnt) : log_rate_inv;
                            const uint32_t leaf_c_off = sliced_host_leaves ? 0U : cur_c;
                            #define ARCHZKP_LAUNCH_MASTER_HASH_1C(SCAP, BTHR, TOUCH)                                     \
                                do {                                                                             \
                                    const unsigned hgrid_1c = static_cast<unsigned>(                             \
                                        (k_msg + static_cast<uint64_t>(BTHR) - 1ULL) / static_cast<uint64_t>(BTHR)); \
                                    if constexpr (!kIsExt) {                                                     \
                                        hash_master_cosets_chunk_fp_kernel<(SCAP), (BTHR), (TOUCH), false>       \
                                            <<<hgrid_1c, (BTHR), 0, hash_stream.get()>>>(                        \
                                                layout.tree_id, flags, m_rows, k_msg, log_k_msg, out_log_n1,     \
                                                out_log_n2, log_rate_inv, n_code, cur_c, 1U, 0U, 0U, 0U,         \
                                                state_stride, eff_state_c_off, leaf_log_stride, leaf_c_off,      \
                                                zk_mask, layout.has_periodic_mask, cr, ch.is_first, false,       \
                                                bytes_hashed, ks, d_cw_slice, d_pm.get(), d_batch_state,         \
                                                nullptr, true);                                                  \
                                        check_cuda(cudaGetLastError(), "hash_master_cosets_chunk_fp_kernel 1c"); \
                                    } else {                                                                     \
                                        hash_master_cosets_chunk_ext_kernel<(SCAP), (BTHR), (TOUCH), false>      \
                                            <<<hgrid_1c, (BTHR), 0, hash_stream.get()>>>(                        \
                                                layout.tree_id, flags, m_rows, k_msg, log_k_msg, out_log_n1,     \
                                                out_log_n2, log_rate_inv, n_code, cur_c, 1U, 0U, 0U, 0U,         \
                                                state_stride, eff_state_c_off, leaf_log_stride, leaf_c_off,      \
                                                zk_mask, layout.has_periodic_mask, cr, ch.is_first, false,       \
                                                bytes_hashed, ks, d_cw_slice, d_pm.get(), d_batch_state,         \
                                                nullptr, true);                                                  \
                                        check_cuda(cudaGetLastError(), "hash_master_cosets_chunk_ext_kernel 1c");\
                                    }                                                                            \
                                } while (0)
                            if (!touches_cv_stack) {
                                ARCHZKP_LAUNCH_MASTER_HASH_1C(0, 256, false);
                            } else if (req_slots <= 7U) {
                                ARCHZKP_LAUNCH_MASTER_HASH_1C(6, 128, true);
                            } else {
                                ARCHZKP_LAUNCH_MASTER_HASH_1C(14, 64, true);
                            }
                            #undef ARCHZKP_LAUNCH_MASTER_HASH_1C
                        }
                        t_hash.end(hash_stream.get());
                        check_cuda(cudaEventRecord(hash_done[gc], hash_stream.get()), "record commit hash_done");
                        hash_slot_busy[gc] = true;
                    }
                    continue;
                }

                // Non-overlapped path (ch.is_last on non-2chunk, cw_out_optional, or !coset_fold_tail).
                wait_all_hash_on_compute();
                t_ntt.begin(compute_stream.get());
                if (coset_fold_tail) {
                    const uint64_t total_bl = cr * b_tail;
                    const unsigned fgrid = static_cast<unsigned>(std::min<uint64_t>((total_bl + 255ULL) / 256ULL, 65535ULL));
                    for (uint32_t gc = 0U; gc < gc_cnt; ++gc) {
                        const uint32_t cur_c = c0 + gc;
                        const bool is_last_coset_of_chunk = (cur_c + 1U == inner_c_end);
                        const Fp shift = omega_r.pow(cur_c);
                        T* d_cw_slice = d_coset_cw.get() + static_cast<size_t>(gc) * static_cast<size_t>(cr * k_msg);
                        if constexpr (!kIsExt) {
                            if (packed_stride != 0) {
                                const uint32_t log_n2_p = log_k_msg - (log_k_msg / 2U);
                                const uint64_t active_rows_p = packed_stride >> log_n2_p;
                                fold_tail_into_pretransposed_coeffs_kernel<<<fgrid, 256, 0, compute_stream.get()>>>(
                                    d_base_prefix.get(), d_tail.get(), d_coeffs.get(),
                                    cr, b_tail, packed_stride, active_rows_p, log_n2_p, shift);
                                check_cuda(cudaGetLastError(), "fold_tail_into_pretransposed_coeffs_kernel master");
                                if (overlap_blinders && is_last_coset_of_chunk) {
                                    check_cuda(cudaEventRecord(tail_done.get(), compute_stream.get()), "record commit tail_done");
                                    tail_used = true;
                                }
                                cuda_rs_encode_cosets_pretransposed_fp(
                                    d_coeffs.get(), cr, active_len, k_msg, rate_inv, cur_c, 1U, d_cw_slice,
                                    d_rs_scratch.get(), skip_final_transpose, out_log_n1, out_log_n2, compute_stream.get());
                            } else {
                                fold_tail_into_coeffs_kernel<Fp><<<fgrid, 256, 0, compute_stream.get()>>>(
                                    d_base_prefix.get(), d_tail.get(), d_coeffs.get(), cr, b_tail, k_msg, shift);
                                check_cuda(cudaGetLastError(), "fold_tail_into_coeffs_kernel master");
                                if (overlap_blinders && is_last_coset_of_chunk) {
                                    check_cuda(cudaEventRecord(tail_done.get(), compute_stream.get()), "record commit tail_done");
                                    tail_used = true;
                                }
                                cuda_rs_encode_cosets_device_fused_fp(
                                    d_coeffs.get(), cr, active_len, k_msg, rate_inv, cur_c, 1U, d_cw_slice,
                                    d_rs_scratch.get(), skip_final_transpose, out_log_n1, out_log_n2, compute_stream.get());
                            }
                        } else {
                            fold_tail_into_coeffs_kernel<ExtField><<<fgrid, 256, 0, compute_stream.get()>>>(
                                d_base_prefix.get(), d_tail.get(), d_coeffs.get(), cr, b_tail, k_msg, shift);
                            check_cuda(cudaGetLastError(), "fold_tail_into_coeffs_kernel master");
                            if (overlap_blinders && is_last_coset_of_chunk) {
                                check_cuda(cudaEventRecord(tail_done.get(), compute_stream.get()), "record commit tail_done");
                                tail_used = true;
                            }
                            cuda_rs_encode_cosets_device_fused_ext(
                                d_coeffs.get(), static_cast<size_t>(cr), active_len, static_cast<size_t>(k_msg),
                                rate_inv, cur_c, 1U, d_cw_slice, d_rs_scratch.get(),
                                skip_final_transpose, out_log_n1, out_log_n2, compute_stream.get());
                        }
                    }
                } else if constexpr (!kIsExt) {
                    if (packed_stride != 0) {
                        cuda_rs_encode_cosets_pretransposed_fp(
                            d_coeffs.get(), cr, active_len, k_msg, rate_inv, c0, gc_cnt, d_coset_cw.get(),
                            d_rs_scratch.get(), skip_final_transpose, out_log_n1, out_log_n2, compute_stream.get());
                    } else {
                        cuda_rs_encode_cosets_device_fused_fp(
                            d_coeffs.get(), cr, active_len, k_msg, rate_inv, c0, gc_cnt, d_coset_cw.get(),
                            d_rs_scratch.get(), skip_final_transpose, out_log_n1, out_log_n2, compute_stream.get());
                    }
                } else {
                    cuda_rs_encode_cosets_device_fused_ext(
                        d_coeffs.get(), static_cast<size_t>(cr), active_len, static_cast<size_t>(k_msg),
                        rate_inv, c0, gc_cnt, d_coset_cw.get(), d_rs_scratch.get(),
                        skip_final_transpose, out_log_n1, out_log_n2, compute_stream.get());
                }
                t_ntt.end(compute_stream.get());
                saved_log_n1 = out_log_n1;
                saved_log_n2 = out_log_n2;

                if (!cw_out_optional.empty()) {
                    check_cuda(cudaStreamSynchronize(compute_stream.get()), "sync before D2H cw");
                    const size_t n_elems = static_cast<size_t>(cr) * static_cast<size_t>(gc_cnt) * static_cast<size_t>(k_msg);
                    check_cuda(cudaMemcpy(h_cw_tmp.data(), d_coset_cw.get(), n_elems * sizeof(T), cudaMemcpyDeviceToHost),
                               "D2H commit cache cw");
                    for (uint64_t r = 0; r < cr; ++r) {
                        T* dst_row = cw_out_optional.data() + static_cast<size_t>((ch.row_start + r) * n_code);
                        for (uint32_t gc = 0; gc < gc_cnt; ++gc) {
                            const size_t src_off = coset_fold_tail
                                                       ? static_cast<size_t>((static_cast<uint64_t>(gc) * cr + r) * k_msg)
                                                       : static_cast<size_t>((r * gc_cnt + gc) * k_msg);
                            const T* src = h_cw_tmp.data() + src_off;
                            const uint32_t c = c0 + gc;
                            for (uint64_t q = 0; q < k_msg; ++q) {
                                dst_row[static_cast<size_t>(q * rate_inv + c)] = src[static_cast<size_t>(q)];
                            }
                        }
                    }
                }

                const uint64_t total_cols = static_cast<uint64_t>(gc_cnt) * k_msg;
                uint32_t* d_batch_state = d_state_cv.get();
                t_hash.begin(compute_stream.get());
                if (use_two_chunk_inplace) {
                    if constexpr (!kIsExt) {
                        const unsigned hgrid = static_cast<unsigned>((total_cols + 255ULL) / 256ULL);
                        hash_master_cosets_chunk_fp_2chunk_kernel<<<hgrid, 256, 0, compute_stream.get()>>>(
                            layout.tree_id, flags, m_rows, k_msg, log_k_msg, out_log_n1, out_log_n2,
                            log_rate_inv, n_code, c0, gc_cnt, suf_stride, (c0 - outer_c0),
                            zk_mask, layout.has_periodic_mask, cr, ch.is_first, ch.is_last,
                            bytes_hashed, ks, d_coset_cw.get(), d_pm.get(),
                            d_state_cv.get(), d_cv_suf.get(), coset_fold_tail);
                        check_cuda(cudaGetLastError(), "hash_master_cosets_chunk_fp_2chunk_kernel batch");
                    }
                } else {
                    uint32_t state_c_off = c0 - outer_c0;
                    if (split_cv_prefix) {
                        const uint32_t group = c0 / outer_coset_step;
                        const uint32_t lane = (c0 % outer_coset_step) / coset_batch;
                        const uint32_t planes_per_lane = chosen.outer_passes + 1U;
                        // Each lane has [spare, prefix CV 0, prefix CV 1, ...].
                        // The no-stack kernel stores a completed chunk in slot 0 at 1024 B.
                        // During the suffix that same plane is slot 1 of the current pair.
                        const uint64_t plane = static_cast<uint64_t>(lane) * planes_per_lane + group +
                                               (prefix_sweep ? 1U : 0U);
                        d_batch_state += plane * state_stride * 8ULL;
                        state_c_off = 0U;
                    }
                    const uint32_t leaf_log_stride = sliced_host_leaves ? log2_exact_u64(gc_cnt) : log_rate_inv;
                    const uint32_t leaf_c_off = sliced_host_leaves ? 0U : c0;
                    #define ARCHZKP_LAUNCH_MASTER_HASH(SCAP, BTHR, TOUCH, COAL, TP)                                           \
                        do {                                                                                                  \
                            const unsigned hgrid = static_cast<unsigned>(                                                     \
                                (total_cols + static_cast<uint64_t>(BTHR) - 1ULL) / static_cast<uint64_t>(BTHR));             \
                            if constexpr (!kIsExt) {                                                                          \
                                hash_master_cosets_chunk_fp_kernel<(SCAP), (BTHR), (TOUCH), (COAL)>                           \
                                    <<<hgrid, (BTHR), 0, compute_stream.get()>>>(                                             \
                                        layout.tree_id, flags, m_rows, k_msg, log_k_msg, out_log_n1, out_log_n2,              \
                                        log_rate_inv, n_code, c0, gc_cnt, (TP).log_tk2, (TP).log_tk1, (TP).log_tgc,           \
                                        state_stride, state_c_off, leaf_log_stride, leaf_c_off,                               \
                                        zk_mask, layout.has_periodic_mask, cr, ch.is_first,                                   \
                                        ch.is_last, bytes_hashed, ks, d_coset_cw.get(), d_pm.get(), d_batch_state,            \
                                        d_leaves_dst, coset_fold_tail);                                                       \
                                check_cuda(cudaGetLastError(), "hash_master_cosets_chunk_fp_kernel");                         \
                            } else {                                                                                          \
                                hash_master_cosets_chunk_ext_kernel<(SCAP), (BTHR), (TOUCH), (COAL)>                          \
                                    <<<hgrid, (BTHR), 0, compute_stream.get()>>>(                                             \
                                        layout.tree_id, flags, m_rows, k_msg, log_k_msg, out_log_n1, out_log_n2,              \
                                        log_rate_inv, n_code, c0, gc_cnt, (TP).log_tk2, (TP).log_tk1, (TP).log_tgc,           \
                                        state_stride, state_c_off, leaf_log_stride, leaf_c_off,                               \
                                        zk_mask, layout.has_periodic_mask, cr, ch.is_first,                                   \
                                        ch.is_last, bytes_hashed, ks, d_coset_cw.get(), d_pm.get(), d_batch_state,            \
                                        d_leaves_dst, coset_fold_tail);                                                       \
                                check_cuda(cudaGetLastError(), "hash_master_cosets_chunk_ext_kernel");                        \
                            }                                                                                                 \
                        } while (0)

                    if (!touches_cv_stack) {
                        const LeafTilePlan tp = ch.is_last
                                                    ? plan_coalesced_leaf_tile(256U, out_log_n1, out_log_n2, gc_cnt)
                                                    : LeafTilePlan{};
                        if (ch.is_last && tp.can_coalesce) {
                            ARCHZKP_LAUNCH_MASTER_HASH(0, 256, false, true, tp);
                        } else {
                            ARCHZKP_LAUNCH_MASTER_HASH(0, 256, false, false, tp);
                        }
                    } else if (req_slots <= 7U) {
                        const LeafTilePlan tp = ch.is_last
                                                    ? plan_coalesced_leaf_tile(128U, out_log_n1, out_log_n2, gc_cnt)
                                                    : LeafTilePlan{};
                        if (ch.is_last && tp.can_coalesce) {
                            ARCHZKP_LAUNCH_MASTER_HASH(6, 128, true, true, tp);
                        } else {
                            ARCHZKP_LAUNCH_MASTER_HASH(6, 128, true, false, tp);
                        }
                    } else {
                        const LeafTilePlan tp = ch.is_last
                                                    ? plan_coalesced_leaf_tile(64U, out_log_n1, out_log_n2, gc_cnt)
                                                    : LeafTilePlan{};
                        if (ch.is_last && tp.can_coalesce) {
                            ARCHZKP_LAUNCH_MASTER_HASH(14, 64, true, true, tp);
                        } else {
                            ARCHZKP_LAUNCH_MASTER_HASH(14, 64, true, false, tp);
                        }
                    }
                    #undef ARCHZKP_LAUNCH_MASTER_HASH
                }
                t_hash.end(compute_stream.get());

                if (sliced_host_leaves && ch.is_last) {
                    if (retain_leaf_slices) {
                        // Only the next group's active/stack pair stays live. Preserve these
                        // leaves in the plane just consumed by this batch on the same stream.
                        check_cuda(cudaMemcpyAsync(d_batch_state, d_leaf_slice.get(),
                                                   static_cast<size_t>(total_cols) * sizeof(Digest256),
                                                   cudaMemcpyDeviceToDevice, compute_stream.get()),
                                   "D2D commit leaf slice to retired CV plane");
                    } else {
                        check_cuda(cudaStreamSynchronize(compute_stream.get()), "sync before D2H leaf slice");
                        d2h_scatter_leaf_slice_fast(host_leaves_base, d_leaf_slice.get(),
                                                    k_msg, rate_inv, c0, gc_cnt, "D2H commit leaf slice");
                    }
                }
            }

            // Overlap next chunk's pinned H2D on copy_stream while GPU executes chunk ci on compute_stream!
            if (ci + 1 < chunk_end) {
                const auto& ch_next = chunks[ci + 1];
                if (keep_gpu_data && outer_c0 == 0U) {
                    row_upload.copy(d_full_data.get() + static_cast<size_t>(ch_next.row_start * k_data),
                                    ch_next.row_start, ch_next.chunk_rows,
                                    copy_stream.get(), "H2D commit data next chunk");
                } else if (stage_slots > 0) {
                    if (stage_slot_used[next_slot]) {
                        check_cuda(cudaStreamWaitEvent(copy_stream.get(), stage_unpack_done[next_slot].get(), 0),
                                   "wait commit stage_unpack_next");
                    }
                    row_upload.copy(d_in_stage[next_slot].get(), ch_next.row_start, ch_next.chunk_rows,
                                    copy_stream.get(), "H2D commit stage next chunk");
                    check_cuda(cudaEventRecord(stage_h2d_done[next_slot].get(), copy_stream.get()),
                               "record commit stage_h2d_next");
                }
            }

            bytes_hashed = next_bytes;
        }
    };

    if (use_two_chunk_inplace) {
        commit_chunks(0U, rate_inv, 0, prefix_chunk_count, 0ULL, true);
        for (uint32_t outer_c0 = 0U; outer_c0 < rate_inv; outer_c0 += outer_coset_step) {
            commit_chunks(outer_c0, outer_c0 + outer_coset_step, prefix_chunk_count, chunks.size(),
                          kBlake3ChunkBytes, false);
        }
    } else {
        if (split_cv_prefix) {
            commit_chunks(0U, rate_inv, 0, prefix_chunk_count, 0ULL, true);
            if (stage_slots > suffix_stage_slots) {
                check_cuda(cudaStreamSynchronize(compute_stream.get()), "sync commit prefix compute");
                check_cuda(cudaStreamSynchronize(copy_stream.get()), "sync commit prefix copies");
                check_cuda(cudaStreamSynchronize(hash_stream.get()), "sync commit prefix hash");
                for (int s = suffix_stage_slots; s < stage_slots; ++s) {
                    d_in_stage[s].reset();
                }
                stage_slots = suffix_stage_slots;
            }
        }
        for (uint32_t outer_c0 = 0U; outer_c0 < rate_inv; outer_c0 += outer_coset_step) {
            commit_chunks(outer_c0, outer_c0 + outer_coset_step, prefix_chunk_count, chunks.size(),
                          split_cv_prefix ? kBlake3ChunkBytes : 0ULL, false);
        }
    }

    // Free all chunk working buffers BEFORE Phase-3 transpose / Merkle build!
    check_cuda(cudaStreamSynchronize(compute_stream.get()), "sync commit leaf hash");
    check_cuda(cudaStreamSynchronize(copy_stream.get()), "sync commit copy stream");
    check_cuda(cudaStreamSynchronize(hash_stream.get()), "sync commit hash stream");
    sync_guard.release();
    const auto t_chunks_done = prof_on ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};

    full_compact_read.reset();
    d_all_compact_descs.reset();
    d_chunk_compact_descs.reset();
    d_compact_host_stage.reset();
    row_upload.release_scratch();
    d_leaf_slice.reset();
    d_in_stage[0].reset();
    d_in_stage[1].reset();
    d_cv_suf.reset();
    if (!retain_leaf_slices && !use_two_chunk_inplace) {
        d_state_cv.reset();
    }
    d_coeffs.reset();
    d_base_prefix.reset();
    d_tail.reset();
    d_coset_cw.reset();
    d_rs_scratch.reset();
    d_pm.reset();

    if (keep_gpu_data) {
        result_out.gpu_data = d_full_data.release_shared();
    }

    // Phase 3 for InPlaceOneSlotCv: SMEM-coalesced transpose from SoA d_state_cv -> canonical d_leaves_only (~6 ms),
    // then immediately free d_state_cv before GPU Half-Merkle / Full-Merkle decision!
    if (use_two_chunk_inplace) {
        d_leaves_only = DeviceBuf<uint8_t>(static_cast<size_t>(leaves_only_bytes), "malloc commit 2chunk d_leaves");
        const LeafTilePlan xtp = plan_coalesced_leaf_tile(256U, saved_log_n1, saved_log_n2, rate_inv);
        const unsigned xgrid = static_cast<unsigned>((n_code + 255ULL) / 256ULL);
        t_xpose.begin(compute_stream.get());
        if (xtp.can_coalesce) {
            transpose_soa_cv_to_canonical_leaves_kernel<true><<<xgrid, 256, 0, compute_stream.get()>>>(
                k_msg, log_k_msg, saved_log_n1, saved_log_n2, log_rate_inv, n_code,
                xtp.log_tk2, xtp.log_tk1, xtp.log_tgc, d_state_cv.get(), d_leaves_only.get());
            check_cuda(cudaGetLastError(), "transpose_soa_cv_to_canonical_leaves_kernel<true>");
        } else {
            transpose_soa_cv_to_canonical_leaves_kernel<false><<<xgrid, 256, 0, compute_stream.get()>>>(
                k_msg, log_k_msg, saved_log_n1, saved_log_n2, log_rate_inv, n_code,
                0U, 0U, 0U, d_state_cv.get(), d_leaves_only.get());
            check_cuda(cudaGetLastError(), "transpose_soa_cv_to_canonical_leaves_kernel<false>");
        }
        t_xpose.end(compute_stream.get());
        check_cuda(cudaStreamSynchronize(compute_stream.get()), "sync commit 2chunk transpose");
        d_state_cv.reset();
    }
    const auto t_xpose_done = prof_on ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};

    const uint64_t reclaimable_other_compact =
        (merkle_keep_reserve == UINT64_MAX) ? 0ULL : query_reclaimable_other_compact_bytes(compact_source);
    uint64_t prof_free_after_merkle_check = 0ULL;
    auto emit_commit_profile = [&]() {
        if (!prof_on) return;
        const auto t_end = std::chrono::steady_clock::now();
        const double wall_ms = std::chrono::duration<double, std::milli>(t_end - t_wall_start).count();
        const double chunks_wall_ms = std::chrono::duration<double, std::milli>(t_chunks_done - t_wall_start).count();
        const double xpose_wall_ms = std::chrono::duration<double, std::milli>(t_xpose_done - t_chunks_done).count();
        const double merkle_wall_ms = std::chrono::duration<double, std::milli>(t_end - t_xpose_done).count();
        const char* mode_str = use_two_chunk_inplace
                                   ? "2chunk"
                                   : (gpu_full_tree ? "full" : (sliced_host_leaves ? "sliced" : "leaves"));
        const char* dir_str = direct_compact_pack ? (direct_compact_staged ? "staged" : "all") : "off";
        const double resv_gib = (merkle_keep_reserve == UINT64_MAX)
                                    ? -1.0
                                    : static_cast<double>(merkle_keep_reserve) / static_cast<double>(1ULL << 30);
        std::fprintf(stderr,
                     "[ARCHZKP_PROFILE] commit_master tree=%u ext=%d m=%llu k=%llu r=%u mode=%s direct=%s "
                     "mr=%llu cb=%u ocs=%u chunks=%zu free_gib=%.1f post_gib=%.1f recl_gib=%.1f resv_gib=%.1f | "
                     "wall=%.1f chunks=%.1f (pack=%.1f blind=%.1f ntt=%.1f hash=%.1f) xpose=%.1f(gpu=%.1f) "
                     "merkle=%.1f gpu_tree=%d half=%d\n",
                     layout.tree_id, kIsExt ? 1 : 0,
                     static_cast<unsigned long long>(m_rows), static_cast<unsigned long long>(k_msg),
                     rate_inv, mode_str, dir_str,
                     static_cast<unsigned long long>(max_rows), coset_batch, outer_coset_step,
                     chunks.size(), static_cast<double>(free_vram) / static_cast<double>(1ULL << 30),
                     static_cast<double>(prof_free_after_merkle_check) / static_cast<double>(1ULL << 30),
                     static_cast<double>(reclaimable_other_compact) / static_cast<double>(1ULL << 30),
                     resv_gib,
                     wall_ms, chunks_wall_ms,
                     t_pack.sum_ms(), t_blind.sum_ms(), t_ntt.sum_ms(), t_hash.sum_ms(),
                     xpose_wall_ms, t_xpose.sum_ms(), merkle_wall_ms,
                     result_out.gpu_tree_nodes ? 1 : 0, result_out.gpu_tree_is_half ? 1 : 0);
    };

    if (sliced_host_leaves) {
        if (retain_leaf_slices) {
            build_host_merkle_tiles(result_out, n_code, reinterpret_cast<const uint8_t*>(d_state_cv.get()),
                                    rate_inv, outer_coset_step, coset_batch);
        } else if (compact_merkle) {
            build_host_merkle_tiles(result_out, n_code);
        } else if (full_tree_bytes >= (16ULL << 20)) {
            result_out.root = build_merkle_tiled_in_host_heap(result_out.host_tree_nodes_aligned.span(), n_code);
        } else {
            result_out.root = build_merkle_tiled_in_host_heap(result_out.host_tree_nodes, n_code);
        }
        emit_commit_profile();
        return true;
    }

    // Promote leaves-only when the full heap fits, and for large trees only if
    // it can stay resident after releasing the leaf plane. Otherwise use GPU TreeKeep
    // Half-Merkle (keeps n_code*32B internal nodes on GPU, zero host Merkle RAM!).
    // Note: merkle_keep_reserve is the post-fold IOP/PCS workspace reserve; when static weight caches
    // (e.g., Tree 0 ST_W = 25.8 GiB) are still resident and will be evicted right after auth_fold_w,
    // half-tree admission requires >= 16 GiB immediately (for auth_fold_w) AND post-reclaim >= half_keep_floor!
    const uint64_t base_tree_floor = (full_tree_bytes >= (16ULL << 30)) ? (48ULL << 30) : (24ULL << 30);
    const uint64_t base_half_floor = (leaves_only_bytes >= (8ULL << 30)) ? (24ULL << 30) : (16ULL << 30);
    const uint64_t tree_keep_floor = std::max<uint64_t>(merkle_keep_reserve, base_tree_floor);
    const uint64_t half_keep_floor = std::max<uint64_t>(merkle_keep_reserve, base_half_floor);
    const uint64_t immediate_half_floor = (reclaimable_other_compact > 0ULL) ? (16ULL << 30) : base_half_floor;
    const auto half_fits_reserve = [&](uint64_t avail_free) noexcept -> bool {
        if (merkle_keep_reserve == UINT64_MAX) return false;
        if (avail_free < immediate_half_floor) return false;
        return (reclaimable_other_compact >= half_keep_floor) ||
               (avail_free >= half_keep_floor - reclaimable_other_compact);
    };
    if (!gpu_full_tree) {
        const uint64_t free_after_chunks = cuda_query_free_vram_bytes();
        prof_free_after_merkle_check = free_after_chunks;
        const bool can_keep_full = allow_gpu_resident_tree &&
                                   (free_after_chunks >= leaves_only_bytes) &&
                                   ((free_after_chunks - leaves_only_bytes) >= tree_keep_floor);
        const bool can_keep_half = allow_gpu_resident_tree && !layout.has_static_ood_anchor &&
                                   (n_code >= (1ULL << 22)) && half_fits_reserve(free_after_chunks);
        if (free_after_chunks >= full_tree_bytes + (1ULL << 30) && (!compact_merkle || can_keep_full)) {
            d_tree_buf = DeviceBuf<uint8_t>(static_cast<size_t>(full_tree_bytes), "malloc commit promote d_tree");
            check_cuda(cudaMemcpy(d_tree_buf.get() + static_cast<size_t>(n_code) * 32ULL,
                                  d_leaves_only.get(), static_cast<size_t>(leaves_only_bytes),
                                  cudaMemcpyDeviceToDevice),
                       "D2D commit promote leaves");
            check_cuda(cudaStreamSynchronize(0), "sync commit promote leaves D2D");
            d_leaves_only.reset();
            gpu_full_tree = true;
        } else if (can_keep_half) {
            result_out.root = build_merkle_half_inplace_device(d_leaves_only.get(), n_code);
            result_out.gpu_tree_nodes = d_leaves_only.release_shared();
            result_out.gpu_tree_is_half = true;
            emit_commit_profile();
            return true;
        }
    }

    if (gpu_full_tree) {
        result_out.root = build_merkle_inplace_device(d_tree_buf.get(), n_code);
        const uint64_t free_now = static_cast<uint64_t>(cuda_query_free_vram_bytes());
        prof_free_after_merkle_check = free_now;
        // Persistent heaps must leave the downstream workspace available.
        const bool keep_gpu =
            allow_gpu_resident_tree && (n_code >= (1ULL << 20)) && (free_now >= tree_keep_floor);
        if (keep_gpu) {
            result_out.gpu_tree_nodes = d_tree_buf.release_shared();
            result_out.gpu_tree_is_half = false;
        } else if (allow_gpu_resident_tree && !layout.has_static_ood_anchor && (n_code >= (1ULL << 22)) &&
                   half_fits_reserve(free_now + leaves_only_bytes) &&
                   (free_now >= leaves_only_bytes + (256ULL << 20))) {
            DeviceBuf<uint8_t> d_half(static_cast<size_t>(leaves_only_bytes), "malloc commit treekeep d_half");
            check_cuda(cudaMemcpy(d_half.get(), d_tree_buf.get(), static_cast<size_t>(leaves_only_bytes),
                                  cudaMemcpyDeviceToDevice),
                       "D2D commit treekeep half");
            check_cuda(cudaStreamSynchronize(0), "sync commit treekeep half D2D");
            d_tree_buf.reset();
            result_out.gpu_tree_nodes = d_half.release_shared();
            result_out.gpu_tree_is_half = true;
        } else if (compact_merkle) {
            auto tiles = allocate_host_merkle_tiles(n_code);
            tiles->upper_nodes.resize(2 * n_code / HostMerkleTiles::kTileLeaves);
            d2h_fast(tiles->upper_nodes.data() + 1, d_tree_buf.get() + sizeof(Digest256),
                     (tiles->upper_nodes.size() - 1) * sizeof(Digest256), "D2H commit upper nodes");
            d2h_fast(tiles->leaves.data(), d_tree_buf.get() + leaves_only_bytes,
                     static_cast<size_t>(leaves_only_bytes), "D2H commit leaves");
            result_out.host_merkle_tiles = std::move(tiles);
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
    } else if (compact_merkle) {
        build_host_merkle_tiles(result_out, n_code, d_leaves_only.get());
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
    emit_commit_profile();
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
                                bool allow_gpu_resident_data,
                                const Fp* existing_d_data_opt) {
    return cuda_commit_master_tree_fp(
        layout, prf_seed, data_fp_row_major, periodic_mask_cw, coeffs_out_optional,
        cw_out_optional, allow_gpu_resident_tree, result_out, allow_gpu_resident_data, existing_d_data_opt, nullptr);
}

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
                                uint64_t merkle_keep_reserve) {
    return cuda_commit_master_tree_impl<Fp>(
        layout, prf_seed, data_fp_row_major, periodic_mask_cw,
        coeffs_out_optional, cw_out_optional, allow_gpu_resident_tree, result_out,
        allow_gpu_resident_data, existing_d_data_opt, compact_source, merkle_keep_reserve);
}

bool cuda_commit_master_tree_ext(const JointMatrixLayout& layout,
                                 const Seed256& prf_seed,
                                 std::span<const ExtField> data_ext_row_major,
                                 std::span<const ExtField> periodic_mask_cw,
                                 std::span<ExtField> coeffs_out_optional,
                                 std::span<ExtField> cw_out_optional,
                                 bool allow_gpu_resident_tree,
                                 GpuCommitResult& result_out,
                                 bool allow_gpu_resident_data,
                                 const ExtField* existing_d_data_opt) {
    return cuda_commit_master_tree_impl<ExtField>(
        layout, prf_seed, data_ext_row_major, periodic_mask_cw,
        coeffs_out_optional, cw_out_optional, allow_gpu_resident_tree, result_out,
        allow_gpu_resident_data, existing_d_data_opt);
}

bool cuda_commit_master_tree_dual_fp(const JointMatrixLayout& layout0,
                                     const Seed256& prf_seed0,
                                     const JointMatrixLayout& layout1,
                                     const Seed256& prf_seed1,
                                     std::span<const Fp> data_fp_row_major,
                                     bool allow_gpu_resident_tree,
                                     GpuCommitResult& result0_out,
                                     GpuCommitResult& result1_out,
                                     bool allow_gpu_resident_data,
                                     const Fp* existing_d_data_opt) {
    return cuda_commit_master_tree_dual_fp(layout0, prf_seed0, layout1, prf_seed1,
                                           data_fp_row_major, allow_gpu_resident_tree, result0_out, result1_out,
                                           allow_gpu_resident_data, existing_d_data_opt, nullptr);
}

bool cuda_commit_master_tree_dual_fp(const JointMatrixLayout& layout0, const Seed256& prf_seed0,
                                     const JointMatrixLayout& layout1, const Seed256& prf_seed1,
                                     std::span<const Fp> data_fp_row_major, bool allow_gpu_resident_tree,
                                     GpuCommitResult& result0_out, GpuCommitResult& result1_out,
                                     bool allow_gpu_resident_data, const Fp* existing_d_data_opt,
                                     const CompactFpRowSource* compact_source) {
    if (layout0.is_ext || layout1.is_ext ||
        layout0.has_periodic_mask || layout1.has_periodic_mask) {
        return false;
    }
    const uint64_t m_rows = layout0.m_rows;
    const uint64_t k_data = layout0.k_data;
    const uint64_t k_msg = layout0.k_msg;
    const uint32_t rate_inv = layout0.rate_inv;
    const uint64_t n_code = layout0.n_code;
    if (m_rows == 0ULL || k_data == 0ULL || k_msg < 2ULL || n_code < 256ULL ||
        layout1.m_rows != m_rows || layout1.k_data != k_data ||
        layout1.k_msg != k_msg || layout1.rate_inv != rate_inv || layout1.n_code != n_code) {
        return false;
    }
    RowTileUpload<Fp> row_upload(data_fp_row_major, m_rows, k_data, compact_source);

    const uint64_t total_leaf_bytes = 64ULL + m_rows * sizeof(Fp);
    const uint32_t req_slots = compute_blake3_state_slots(total_leaf_bytes);
    if (req_slots > kMaxB3StackDepth + 1U) {
        return false;
    }

    const uint64_t free_vram = static_cast<uint64_t>(cuda_query_free_vram_bytes());
    constexpr uint64_t kHeadroom = 2ULL << 30;
    if (free_vram <= kHeadroom + (512ULL << 20)) {
        return false;
    }

    const uint64_t b_tails[2] = {layout0.b_tail, layout1.b_tail};
    const uint64_t max_b_tail = std::max(b_tails[0], b_tails[1]);
    ARCHZKP_CHECK(k_data <= k_msg && max_b_tail <= k_msg);
    const size_t active_lens[2] = {
        static_cast<size_t>(std::max<uint64_t>(k_data, b_tails[0])),
        static_cast<size_t>(std::max<uint64_t>(k_data, b_tails[1])),
    };
    const bool any_fold_tail = (max_b_tail > 0ULL);
    size_t packed_strides[2] = {};
    uint64_t coeff_stride = 0;
    for (size_t t = 0; t < 2; ++t) {
        if (b_tails[t] <= k_data && (rate_inv > 1 || active_lens[t] <= 3 * k_msg / 4)) {
            packed_strides[t] = cuda_fp_rs_packed_stride(active_lens[t], k_msg);
        }
        coeff_stride = std::max<uint64_t>(coeff_stride, packed_strides[t] == 0 ? k_msg : packed_strides[t]);
    }
    const uint64_t data_bytes = m_rows * k_data * sizeof(Fp);
    const uint64_t row_k_bytes = k_msg * sizeof(Fp);
    const uint64_t row_coeff_bytes = coeff_stride * sizeof(Fp);
    const uint64_t row_fold_extra_bytes = any_fold_tail ? (2ULL * max_b_tail * sizeof(Fp)) : 0ULL;
    const uint64_t min_ws_per_row = row_coeff_bytes + 2ULL * row_k_bytes + row_fold_extra_bytes;
    const uint64_t per_col_state_bytes = static_cast<uint64_t>(req_slots) * 32ULL;
    const uint64_t full_state_bytes = n_code * per_col_state_bytes;
    const uint64_t full_tree_bytes = 2ULL * n_code * 32ULL;
    const uint64_t leaves_only_bytes = n_code * 32ULL;

    const bool has_existing_d_data = (existing_d_data_opt != nullptr);
    const uint64_t data_keep_floor = (data_bytes >= (32ULL << 30)) ? (54ULL << 30) : (36ULL << 30);
    bool keep_gpu_data =
        !compact_source && !has_existing_d_data && allow_gpu_resident_data && (data_bytes >= (1ULL << 16)) &&
        (data_bytes + data_keep_floor <= free_vram);

    uint64_t usable_vram = free_vram - kHeadroom - (keep_gpu_data ? data_bytes : 0ULL);

    uint64_t max_rows = 16ULL;
    if (row_k_bytes <= (64ULL << 20)) {
        max_rows = 32ULL;
    }
    if (row_k_bytes <= (16ULL << 20)) {
        max_rows = 64ULL;
    }
    while (max_rows > 8ULL && max_rows * min_ws_per_row > (usable_vram / 3ULL)) {
        max_rows -= 8ULL;
    }
    auto chunks = plan_commit_chunks(m_rows, max_rows, /*is_ext=*/false, /*has_periodic_mask=*/false);
    uint64_t max_cr = 0ULL;
    for (const auto& ch : chunks) {
        if (ch.chunk_rows > max_cr) max_cr = ch.chunk_rows;
    }
    bool multi_chunk = (chunks.size() > 1);

    // Dual-tree commit requires BOTH trees' full_state + leaves_only + at least 1 staging slot (when streaming)
    // so data_fp is uploaded strictly ONCE over PCIe! Fall back cleanly to sequential commit if VRAM is too tight.
    const auto compute_min_req = [&](uint64_t cr, bool mc, bool keep_d) -> uint64_t {
        const uint64_t min_ws = cr * min_ws_per_row;
        const uint64_t stage_req = (!has_existing_d_data && !keep_d) ? (cr * k_data * sizeof(Fp)) : 0ULL;
        const uint64_t dual_state = mc ? (2ULL * full_state_bytes) : 0ULL;
        const uint64_t dual_leaves = 2ULL * leaves_only_bytes;
        return min_ws + stage_req + dual_state + dual_leaves;
    };

    if (max_rows > 8ULL && compute_min_req(max_cr, multi_chunk, keep_gpu_data) > usable_vram) {
        max_rows = 8ULL;
        chunks = plan_commit_chunks(m_rows, max_rows, /*is_ext=*/false, /*has_periodic_mask=*/false);
        max_cr = 0ULL;
        for (const auto& ch : chunks) {
            if (ch.chunk_rows > max_cr) max_cr = ch.chunk_rows;
        }
        multi_chunk = (chunks.size() > 1);
    }
    if (keep_gpu_data && compute_min_req(max_cr, multi_chunk, true) > usable_vram) {
        keep_gpu_data = false;
        usable_vram = free_vram - kHeadroom;
    }
    if (compute_min_req(max_cr, multi_chunk, keep_gpu_data) > usable_vram) {
        return false;
    }

    const uint64_t dual_state_bytes = multi_chunk ? (2ULL * full_state_bytes) : 0ULL;
    const uint64_t dual_leaves_bytes = 2ULL * leaves_only_bytes;
    const uint64_t stage_slot_bytes = static_cast<uint64_t>(max_cr) * k_data * sizeof(Fp);
    const uint64_t reserve_stage =
        (!has_existing_d_data && !keep_gpu_data) ? ((chunks.size() > 1 ? 2ULL : 1ULL) * stage_slot_bytes) : 0ULL;

    const bool both_fold_tail = (b_tails[0] > 0ULL && b_tails[1] > 0ULL);
    uint32_t coset_batch = 1U;
    for (uint32_t cb = rate_inv; cb > 1U; cb >>= 1U) {
        const uint64_t cw_scratch_mult = both_fold_tail ? (static_cast<uint64_t>(cb) + 1ULL)
                                                        : (2ULL * static_cast<uint64_t>(cb));
        const uint64_t ws_core = max_cr * (row_coeff_bytes + cw_scratch_mult * row_k_bytes + row_fold_extra_bytes);
        if (ws_core <= (40ULL << 30) &&
            ws_core + dual_state_bytes + dual_leaves_bytes + reserve_stage <= usable_vram) {
            coset_batch = cb;
            break;
        }
    }

    const KeyedBlake3Init ks[2] = {make_keyed_blake3_init(prf_seed0), make_keyed_blake3_init(prf_seed1)};
    const uint32_t tree_ids[2] = {layout0.tree_id, layout1.tree_id};
    const uint32_t log_k_msg = log2_exact_u64(k_msg);
    const uint32_t log_rate_inv = log2_exact_u64(rate_inv);
    const Fp omega_r = (log_rate_inv > 0U) ? primitive_root_of_unity(log_rate_inv) : Fp::one();
    constexpr uint32_t kFlagsFpNoPmask = 0U;

    ScopedCudaStream compute_stream(cudaStreamNonBlocking);
    ScopedCudaStream copy_stream(cudaStreamNonBlocking);

    DeviceBuf<Fp> d_full_data;
    if (keep_gpu_data) {
        d_full_data = DeviceBuf<Fp>(static_cast<size_t>(m_rows * k_data), "malloc commit_dual d_full_data");
    }

    DeviceBuf<Fp> d_coeffs(static_cast<size_t>(max_cr * coeff_stride), "malloc commit_dual d_coeffs");
    DeviceBuf<Fp> d_base_prefix;
    DeviceBuf<Fp> d_tail;
    if (any_fold_tail) {
        d_base_prefix = DeviceBuf<Fp>(static_cast<size_t>(max_cr * max_b_tail), "malloc commit_dual d_base_prefix");
        d_tail = DeviceBuf<Fp>(static_cast<size_t>(max_cr * max_b_tail), "malloc commit_dual d_tail");
    }
    DeviceBuf<Fp> d_coset_cw(static_cast<size_t>(max_cr * coset_batch * k_msg), "malloc commit_dual d_coset_cw");
    DeviceBuf<Fp> d_rs_scratch(static_cast<size_t>(max_cr * (both_fold_tail ? 1ULL : coset_batch) * k_msg),
                               "malloc commit_dual d_rs_scratch");

    DeviceBuf<uint32_t> d_state_cv[2];
    if (multi_chunk) {
        const size_t state_words = static_cast<size_t>(req_slots) * 8ULL * static_cast<size_t>(n_code);
        d_state_cv[0] = DeviceBuf<uint32_t>(state_words, "malloc commit_dual d_state_cv0");
        d_state_cv[1] = DeviceBuf<uint32_t>(state_words, "malloc commit_dual d_state_cv1");
    }

    int stage_slots = 0;
    if (!keep_gpu_data && !has_existing_d_data) {
        const uint64_t free_after_ws = static_cast<uint64_t>(cuda_query_free_vram_bytes());
        if (chunks.size() > 1 &&
            2ULL * stage_slot_bytes + dual_leaves_bytes + (1ULL << 30) <= free_after_ws) {
            stage_slots = 2;
        } else {
            stage_slots = 1;
        }
    }
    DeviceBuf<Fp> d_in_stage[2];
    ScopedCudaEvent stage_h2d_done[2];
    ScopedCudaEvent stage_unpack_done[2];
    bool stage_slot_used[2] = {false, false};
    for (int s = 0; s < stage_slots; ++s) {
        d_in_stage[s] = DeviceBuf<Fp>(static_cast<size_t>(max_cr * k_data),
                                      (s == 0) ? "malloc commit_dual d_in_stage0" : "malloc commit_dual d_in_stage1");
    }

    DeviceBuf<uint8_t> d_leaves[2];
    StreamPairSyncGuard sync_guard{compute_stream.get(), copy_stream.get()};

    if (keep_gpu_data && !chunks.empty()) {
        const auto& ch0 = chunks[0];
        row_upload.copy(d_full_data.get() + static_cast<size_t>(ch0.row_start * k_data),
                        ch0.row_start, ch0.chunk_rows, copy_stream.get(), "H2D commit_dual data chunk0");
    } else if (stage_slots > 0 && !chunks.empty()) {
        const auto& ch0 = chunks[0];
        row_upload.copy(d_in_stage[0].get(), ch0.row_start, ch0.chunk_rows,
                        copy_stream.get(), "H2D commit_dual stage chunk0");
        check_cuda(cudaEventRecord(stage_h2d_done[0].get(), copy_stream.get()), "record commit_dual stage_h2d0");
    }

    uint64_t bytes_hashed = 0ULL;
    for (size_t ci = 0; ci < chunks.size(); ++ci) {
        const auto& ch = chunks[ci];
        const uint64_t cr = ch.chunk_rows;
        const uint64_t chunk_bytes = (ch.is_first ? 64ULL : 0ULL) + cr * sizeof(Fp);
        if (!ch.is_last) {
            ARCHZKP_CHECK(((bytes_hashed + chunk_bytes) % 64ULL) == 0ULL);
        }
        const uint64_t next_bytes = bytes_hashed + chunk_bytes;
        const int cur_slot = (stage_slots == 2) ? static_cast<int>(ci & 1U) : 0;
        const int next_slot = (stage_slots == 2) ? (cur_slot ^ 1) : 0;

        if (ch.is_last) {
            d_leaves[0] = DeviceBuf<uint8_t>(static_cast<size_t>(leaves_only_bytes), "malloc commit_dual d_leaves0");
            d_leaves[1] = DeviceBuf<uint8_t>(static_cast<size_t>(leaves_only_bytes), "malloc commit_dual d_leaves1");
        }

        const Fp* d_chunk_in = nullptr;
        if (has_existing_d_data) {
            d_chunk_in = existing_d_data_opt + static_cast<size_t>(ch.row_start * k_data);
        } else if (keep_gpu_data) {
            d_chunk_in = d_full_data.get() + static_cast<size_t>(ch.row_start * k_data);
        } else {
            check_cuda(cudaStreamWaitEvent(compute_stream.get(), stage_h2d_done[cur_slot].get(), 0),
                       "wait commit_dual stage_h2d");
            d_chunk_in = d_in_stage[cur_slot].get();
        }

        const bool touches_cv_stack =
            (req_slots > 1U) && (ch.is_last || ((next_bytes >> 10U) > (bytes_hashed >> 10U)));

        for (int t = 0; t < 2; ++t) {
            const bool fold_t = (b_tails[t] > 0ULL);
            if (packed_strides[t] != 0) {
                cuda_pack_fp_rs_coefficients(d_chunk_in, d_coset_cw.get(), d_coeffs.get(),
                                              cr, k_data, active_lens[t], k_msg, compute_stream.get());
            } else if (k_data != 0) {
                const unsigned grid = static_cast<unsigned>(std::min<uint64_t>((cr * k_data + 255) / 256, 65535));
                unpack_data_and_zero_pad_kernel<Fp, false><<<grid, 256, 0, compute_stream.get()>>>(
                    d_chunk_in, d_coeffs.get(), cr, k_data, 0ULL, k_msg);
                check_cuda(cudaGetLastError(), "unpack_data_and_zero_pad_kernel<false> dual");
            }
            if (fold_t) {
                const uint64_t total_bl = cr * b_tails[t];
                const unsigned bgrid = static_cast<unsigned>(std::min<uint64_t>((total_bl + 255ULL) / 256ULL, 65535ULL));
                save_base_prefix_kernel<Fp><<<bgrid, 256, 0, compute_stream.get()>>>(
                    d_chunk_in, d_base_prefix.get(), cr, k_data, b_tails[t]);
                check_cuda(cudaGetLastError(), "save_base_prefix_kernel dual");
            }

            // Both trees use d_chunk_in before the copy stream can refill this slot.
            if (t == 1 && stage_slots > 0) {
                check_cuda(cudaEventRecord(stage_unpack_done[cur_slot].get(), compute_stream.get()),
                           "record commit_dual stage_unpack_done");
                stage_slot_used[cur_slot] = true;
            }

            if (fold_t) {
                const uint64_t total_bl = cr * b_tails[t];
                const unsigned bgrid = static_cast<unsigned>(std::min<uint64_t>((total_bl + 255ULL) / 256ULL, 65535ULL));
                fill_fp_blinders_kernel<<<bgrid, 256, 0, compute_stream.get()>>>(
                    ks[t], tree_ids[t], ch.row_start, cr, b_tails[t], d_tail.get());
                check_cuda(cudaGetLastError(), "fill_fp_blinders_kernel dual");
            }

            uint8_t* d_leaves_dst = ch.is_last ? d_leaves[t].get() : nullptr;
            for (uint32_t c0 = 0U; c0 < rate_inv; c0 += coset_batch) {
                const uint32_t gc_cnt = std::min<uint32_t>(coset_batch, rate_inv - c0);
                uint32_t out_log_n1 = 0U;
                uint32_t out_log_n2 = log_k_msg;
                if (fold_t) {
                    const uint64_t total_bl = cr * b_tails[t];
                    const unsigned fgrid = static_cast<unsigned>(std::min<uint64_t>((total_bl + 255ULL) / 256ULL, 65535ULL));
                    for (uint32_t gc = 0U; gc < gc_cnt; ++gc) {
                        const Fp shift = omega_r.pow(c0 + gc);
                        Fp* d_cw_slice = d_coset_cw.get() + static_cast<size_t>(gc) * static_cast<size_t>(cr * k_msg);
                        if (packed_strides[t] != 0) {
                            const uint32_t log_n2_p = log_k_msg - (log_k_msg / 2U);
                            const uint64_t active_rows_p = packed_strides[t] >> log_n2_p;
                            fold_tail_into_pretransposed_coeffs_kernel<<<fgrid, 256, 0, compute_stream.get()>>>(
                                d_base_prefix.get(), d_tail.get(), d_coeffs.get(),
                                cr, b_tails[t], packed_strides[t], active_rows_p, log_n2_p, shift);
                            check_cuda(cudaGetLastError(), "fold_tail_into_pretransposed_coeffs_kernel dual");
                            cuda_rs_encode_cosets_pretransposed_fp(
                                d_coeffs.get(), cr, active_lens[t], k_msg, rate_inv, c0 + gc, 1U, d_cw_slice,
                                d_rs_scratch.get(), true, out_log_n1, out_log_n2, compute_stream.get());
                        } else {
                            fold_tail_into_coeffs_kernel<Fp><<<fgrid, 256, 0, compute_stream.get()>>>(
                                d_base_prefix.get(), d_tail.get(), d_coeffs.get(), cr, b_tails[t], k_msg, shift);
                            check_cuda(cudaGetLastError(), "fold_tail_into_coeffs_kernel dual");
                            cuda_rs_encode_cosets_device_fused_fp(
                                d_coeffs.get(), cr, active_lens[t], k_msg, rate_inv, c0 + gc, 1U, d_cw_slice,
                                d_rs_scratch.get(), true, out_log_n1, out_log_n2, compute_stream.get());
                        }
                    }
                } else if (packed_strides[t] != 0) {
                    cuda_rs_encode_cosets_pretransposed_fp(
                        d_coeffs.get(), cr, active_lens[t], k_msg, rate_inv, c0, gc_cnt, d_coset_cw.get(),
                        d_rs_scratch.get(), true, out_log_n1, out_log_n2, compute_stream.get());
                } else {
                    cuda_rs_encode_cosets_device_fused_fp(
                        d_coeffs.get(), cr, active_lens[t], k_msg, rate_inv, c0, gc_cnt, d_coset_cw.get(),
                        d_rs_scratch.get(), true, out_log_n1, out_log_n2, compute_stream.get());
                }

                const uint64_t total_cols = static_cast<uint64_t>(gc_cnt) * k_msg;
                #define ARCHZKP_LAUNCH_DUAL_HASH(SCAP, BTHR, TOUCH, COAL, TP)                                             \
                    do {                                                                                                  \
                        const unsigned hgrid = static_cast<unsigned>(                                                     \
                            (total_cols + static_cast<uint64_t>(BTHR) - 1ULL) / static_cast<uint64_t>(BTHR));             \
                        hash_master_cosets_chunk_fp_kernel<(SCAP), (BTHR), (TOUCH), (COAL)>                               \
                            <<<hgrid, (BTHR), 0, compute_stream.get()>>>(                                                 \
                                tree_ids[t], kFlagsFpNoPmask, m_rows, k_msg, log_k_msg, out_log_n1, out_log_n2,           \
                                log_rate_inv, n_code, c0, gc_cnt, (TP).log_tk2, (TP).log_tk1, (TP).log_tgc,               \
                                n_code, c0, log_rate_inv, c0,                                                             \
                                0ULL, false, cr, ch.is_first,                                                             \
                                ch.is_last, bytes_hashed, ks[t], d_coset_cw.get(), nullptr, d_state_cv[t].get(),          \
                                d_leaves_dst, fold_t);                                                                    \
                        check_cuda(cudaGetLastError(), "hash_master_cosets_chunk_fp_kernel dual");                        \
                    } while (0)

                if (!touches_cv_stack) {
                    const LeafTilePlan tp = ch.is_last
                                                ? plan_coalesced_leaf_tile(256U, out_log_n1, out_log_n2, gc_cnt)
                                                : LeafTilePlan{};
                    if (ch.is_last && tp.can_coalesce) {
                        ARCHZKP_LAUNCH_DUAL_HASH(0, 256, false, true, tp);
                    } else {
                        ARCHZKP_LAUNCH_DUAL_HASH(0, 256, false, false, tp);
                    }
                } else if (req_slots <= 7U) {
                    const LeafTilePlan tp = ch.is_last
                                                ? plan_coalesced_leaf_tile(128U, out_log_n1, out_log_n2, gc_cnt)
                                                : LeafTilePlan{};
                    if (ch.is_last && tp.can_coalesce) {
                        ARCHZKP_LAUNCH_DUAL_HASH(6, 128, true, true, tp);
                    } else {
                        ARCHZKP_LAUNCH_DUAL_HASH(6, 128, true, false, tp);
                    }
                } else {
                    const LeafTilePlan tp = ch.is_last
                                                ? plan_coalesced_leaf_tile(64U, out_log_n1, out_log_n2, gc_cnt)
                                                : LeafTilePlan{};
                    if (ch.is_last && tp.can_coalesce) {
                        ARCHZKP_LAUNCH_DUAL_HASH(14, 64, true, true, tp);
                    } else {
                        ARCHZKP_LAUNCH_DUAL_HASH(14, 64, true, false, tp);
                    }
                }
                #undef ARCHZKP_LAUNCH_DUAL_HASH
            }
        }

        if (ci + 1 < chunks.size()) {
            const auto& ch_next = chunks[ci + 1];
            if (keep_gpu_data) {
                row_upload.copy(d_full_data.get() + static_cast<size_t>(ch_next.row_start * k_data),
                                ch_next.row_start, ch_next.chunk_rows, copy_stream.get(), "H2D commit_dual data next chunk");
            } else if (stage_slots > 0) {
                if (stage_slot_used[next_slot]) {
                    check_cuda(cudaStreamWaitEvent(copy_stream.get(), stage_unpack_done[next_slot].get(), 0),
                               "wait commit_dual stage_unpack_next");
                }
                row_upload.copy(d_in_stage[next_slot].get(), ch_next.row_start, ch_next.chunk_rows,
                                copy_stream.get(), "H2D commit_dual stage next chunk");
                check_cuda(cudaEventRecord(stage_h2d_done[next_slot].get(), copy_stream.get()),
                           "record commit_dual stage_h2d_next");
            }
        }

        bytes_hashed = next_bytes;
    }

    check_cuda(cudaStreamSynchronize(compute_stream.get()), "sync commit_dual leaf hash");
    check_cuda(cudaStreamSynchronize(copy_stream.get()), "sync commit_dual copy stream");
    sync_guard.release();
    row_upload.release_scratch();
    d_in_stage[0].reset();
    d_in_stage[1].reset();
    d_state_cv[0].reset();
    d_state_cv[1].reset();
    d_coeffs.reset();
    d_base_prefix.reset();
    d_tail.reset();
    d_coset_cw.reset();
    d_rs_scratch.reset();

    std::shared_ptr<void> shared_gpu_data;
    if (keep_gpu_data) {
        shared_gpu_data = d_full_data.release_shared();
    }

    auto finalize_one = [&](DeviceBuf<uint8_t>& d_lv, bool has_static_ood_anchor, GpuCommitResult& res_out) {
        res_out.host_tree_nodes.clear();
        res_out.host_tree_nodes_aligned.reset();
        res_out.host_merkle_tiles.reset();
        res_out.gpu_tree_nodes.reset();
        res_out.gpu_tree_is_half = false;
        res_out.gpu_data = shared_gpu_data;

        const uint64_t free_before = static_cast<uint64_t>(cuda_query_free_vram_bytes());
        const uint64_t tree_keep_floor = (full_tree_bytes >= (16ULL << 30)) ? (48ULL << 30) : (24ULL << 30);
        const uint64_t half_keep_floor = (leaves_only_bytes >= (8ULL << 30)) ? (24ULL << 30) : (16ULL << 30);
        const bool can_keep_full = allow_gpu_resident_tree && (n_code >= (1ULL << 20)) &&
                                   (free_before >= leaves_only_bytes) &&
                                   ((free_before - leaves_only_bytes) >= tree_keep_floor);
        const bool can_keep_half = allow_gpu_resident_tree && !has_static_ood_anchor &&
                                   (n_code >= (1ULL << 22)) &&
                                   (free_before >= half_keep_floor);

        if (free_before >= full_tree_bytes + (1ULL << 30) && (can_keep_full || !can_keep_half)) {
            DeviceBuf<uint8_t> d_tree(static_cast<size_t>(full_tree_bytes), "malloc commit_dual d_tree");
            check_cuda(cudaMemcpy(d_tree.get() + static_cast<size_t>(n_code) * 32ULL,
                                  d_lv.get(), static_cast<size_t>(leaves_only_bytes),
                                  cudaMemcpyDeviceToDevice),
                       "D2D commit_dual promote leaves");
            check_cuda(cudaStreamSynchronize(0), "sync commit_dual promote leaves D2D");
            d_lv.reset();
            res_out.root = build_merkle_inplace_device(d_tree.get(), n_code);
            const uint64_t free_now = static_cast<uint64_t>(cuda_query_free_vram_bytes());
            const bool keep_gpu =
                allow_gpu_resident_tree && (n_code >= (1ULL << 20)) && (free_now >= tree_keep_floor);
            if (keep_gpu) {
                res_out.gpu_tree_nodes = d_tree.release_shared();
                res_out.gpu_tree_is_half = false;
            } else if (full_tree_bytes >= (16ULL << 20)) {
                res_out.host_tree_nodes_aligned = AlignedDigestBuffer(static_cast<size_t>(2ULL * n_code), false);
                res_out.host_tree_nodes_aligned[0] = Digest256{};
                d2h_fast(res_out.host_tree_nodes_aligned.data() + 1, d_tree.get() + 32ULL,
                         static_cast<size_t>(2ULL * n_code - 1ULL) * 32ULL, "D2H commit_dual tree_nodes");
            } else {
                res_out.host_tree_nodes.resize(static_cast<size_t>(2ULL * n_code));
                res_out.host_tree_nodes[0] = Digest256{};
                d2h_fast(res_out.host_tree_nodes.data() + 1, d_tree.get() + 32ULL,
                         static_cast<size_t>(2ULL * n_code - 1ULL) * 32ULL, "D2H commit_dual tree_nodes");
            }
        } else if (can_keep_half) {
            res_out.root = build_merkle_half_inplace_device(d_lv.get(), n_code);
            res_out.gpu_tree_nodes = d_lv.release_shared();
            res_out.gpu_tree_is_half = true;
        } else if (full_tree_bytes >= (16ULL << 20)) {
            res_out.host_tree_nodes_aligned = AlignedDigestBuffer(static_cast<size_t>(2ULL * n_code), false);
            d2h_fast(res_out.host_tree_nodes_aligned.data() + static_cast<size_t>(n_code), d_lv.get(),
                     static_cast<size_t>(n_code) * 32ULL, "D2H commit_dual leaves");
            d_lv.reset();
            res_out.root = build_merkle_tiled_in_host_heap(res_out.host_tree_nodes_aligned.span(), n_code);
        } else {
            res_out.host_tree_nodes.resize(static_cast<size_t>(2ULL * n_code));
            d2h_fast(res_out.host_tree_nodes.data() + static_cast<size_t>(n_code), d_lv.get(),
                     static_cast<size_t>(n_code) * 32ULL, "D2H commit_dual leaves");
            d_lv.reset();
            res_out.root = build_merkle_tiled_in_host_heap(res_out.host_tree_nodes, n_code);
        }
    };

    finalize_one(d_leaves[0], layout0.has_static_ood_anchor, result0_out);
    finalize_one(d_leaves[1], layout1.has_static_ood_anchor, result1_out);
    return true;
}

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
                              uint64_t keep_reserve) {
    const uint64_t n_code = k_msg * static_cast<uint64_t>(rate_inv);
    if (num_rows == 0U || k_msg < 2ULL || n_code < 16ULL) {
        return false;
    }
    ARCHZKP_CHECK(b_tail <= k_msg);
    const uint64_t k_poly = k_msg + b_tail;
    const bool coset_fold_tail = (b_tail > 0ULL);
    const uint64_t total_leaf_bytes = 48ULL + static_cast<uint64_t>(num_rows) * 24ULL;
    const uint32_t req_slots = compute_blake3_state_slots(total_leaf_bytes);
    if (req_slots > kMaxB3StackDepth + 1U) {
        return false;
    }

    const uint64_t free_vram = static_cast<uint64_t>(cuda_query_free_vram_bytes());
    constexpr uint64_t kHeadroom = 512ULL << 20;
    if (free_vram <= kHeadroom) return false;
    const uint64_t usable = free_vram - kHeadroom;

    const uint64_t coeffs_kmsg_bytes = static_cast<uint64_t>(num_rows) * k_msg * sizeof(ExtField);
    const uint64_t coeffs_kpoly_bytes = static_cast<uint64_t>(num_rows) * k_poly * sizeof(ExtField);
    const uint64_t own_coeffs_bytes = (d_coeffs_opt != nullptr) ? 0ULL : coeffs_kpoly_bytes;
    const uint64_t fold_buf_bytes = coset_fold_tail ? coeffs_kmsg_bytes : 0ULL;
    const uint64_t full_tree_bytes = 2ULL * n_code * 32ULL;
    const uint64_t leaves_only_bytes = n_code * 32ULL;
    const uint64_t min_ws = own_coeffs_bytes + fold_buf_bytes + 2ULL * coeffs_kmsg_bytes;
    if (min_ws + leaves_only_bytes > usable) return false;

    const bool gpu_full_tree = (min_ws + full_tree_bytes <= usable);
    const uint64_t tree_stage_bytes = gpu_full_tree ? full_tree_bytes : leaves_only_bytes;
    const uint64_t avail_for_cw = usable - own_coeffs_bytes - fold_buf_bytes - tree_stage_bytes;
    uint32_t coset_batch = rate_inv;
    while (coset_batch > 1U) {
        const uint64_t cw_bytes = coset_fold_tail
                                      ? ((static_cast<uint64_t>(coset_batch) + 1ULL) * coeffs_kmsg_bytes)
                                      : (2ULL * static_cast<uint64_t>(coset_batch) * coeffs_kmsg_bytes);
        if (cw_bytes <= std::min<uint64_t>(avail_for_cw, 8ULL << 30)) break;
        coset_batch >>= 1U;
    }

    DeviceBuf<ExtField> d_coeffs_owner;
    const ExtField* d_coeffs = d_coeffs_opt;
    if (d_coeffs == nullptr) {
        ARCHZKP_CHECK(h_coeffs.size() == static_cast<size_t>(num_rows) * static_cast<size_t>(k_poly));
        d_coeffs_owner = DeviceBuf<ExtField>(h_coeffs.size(), "malloc aux d_coeffs");
        h2d_fast(d_coeffs_owner.get(), h_coeffs.data(), h_coeffs.size() * sizeof(ExtField), "H2D aux d_coeffs");
        d_coeffs = d_coeffs_owner.get();
    }

    DeviceBuf<ExtField> d_fold_coeffs;
    if (coset_fold_tail) {
        d_fold_coeffs = DeviceBuf<ExtField>(static_cast<size_t>(num_rows) * static_cast<size_t>(k_msg),
                                            "malloc aux d_fold_coeffs");
    }
    DeviceBuf<ExtField> d_coset_cw(static_cast<size_t>(num_rows) * coset_batch * static_cast<size_t>(k_msg),
                                   "malloc aux d_coset_cw");
    DeviceBuf<ExtField> d_rs_scratch(
        static_cast<size_t>(num_rows) * (coset_fold_tail ? 1ULL : coset_batch) * static_cast<size_t>(k_msg),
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
    const Fp omega_r = (log_rate_inv > 0U) ? primitive_root_of_unity(log_rate_inv) : Fp::one();

    const bool skip_final_transpose = cw_out_optional.empty();
    if (coset_fold_tail) {
        const uint64_t total_f = static_cast<uint64_t>(num_rows) * k_msg;
        const unsigned pgrid = static_cast<unsigned>(std::min<uint64_t>((total_f + 255ULL) / 256ULL, 65535ULL));
        copy_strided_ext_prefix_kernel<<<pgrid, 256>>>(
            d_coeffs, d_fold_coeffs.get(), num_rows, k_msg, log_k_msg, b_tail);
        check_cuda(cudaGetLastError(), "copy_strided_ext_prefix_kernel aux");
    }
    for (uint32_t c0 = 0U; c0 < rate_inv; c0 += coset_batch) {
        const uint32_t gc_cnt = std::min<uint32_t>(coset_batch, rate_inv - c0);
        uint32_t out_log_n1 = 0U;
        uint32_t out_log_n2 = log_k_msg;
        if (coset_fold_tail) {
            const uint64_t total_t = static_cast<uint64_t>(num_rows) * b_tail;
            const unsigned tgrid = static_cast<unsigned>(std::min<uint64_t>((total_t + 255ULL) / 256ULL, 65535ULL));
            for (uint32_t gc = 0U; gc < gc_cnt; ++gc) {
                const Fp shift = omega_r.pow(c0 + gc);
                fold_strided_ext_tail_only_kernel<<<tgrid, 256>>>(
                    d_coeffs, d_fold_coeffs.get(), num_rows, k_msg, log_k_msg, b_tail, shift);
                check_cuda(cudaGetLastError(), "fold_strided_ext_tail_only_kernel aux");
                ExtField* d_cw_slice =
                    d_coset_cw.get() + static_cast<size_t>(gc) * static_cast<size_t>(num_rows) * static_cast<size_t>(k_msg);
                cuda_rs_encode_cosets_device_fused_ext(
                    d_fold_coeffs.get(), num_rows, static_cast<size_t>(k_msg), static_cast<size_t>(k_msg), rate_inv,
                    c0 + gc, 1U, d_cw_slice, d_rs_scratch.get(), skip_final_transpose,
                    out_log_n1, out_log_n2, nullptr);
            }
        } else {
            cuda_rs_encode_cosets_device_fused_ext(
                d_coeffs, num_rows, static_cast<size_t>(k_msg), static_cast<size_t>(k_msg), rate_inv,
                c0, gc_cnt, d_coset_cw.get(), d_rs_scratch.get(), skip_final_transpose,
                out_log_n1, out_log_n2, nullptr);
        }

        if (!cw_out_optional.empty()) {
            const size_t n_elems = static_cast<size_t>(num_rows) * gc_cnt * static_cast<size_t>(k_msg);
            check_cuda(cudaMemcpy(h_cw_tmp.data(), d_coset_cw.get(), n_elems * sizeof(ExtField), cudaMemcpyDeviceToHost),
                       "D2H aux cache cw");
            for (uint32_t r = 0; r < num_rows; ++r) {
                ExtField* dst_row = cw_out_optional.data() + static_cast<size_t>(r) * static_cast<size_t>(n_code);
                for (uint32_t gc = 0; gc < gc_cnt; ++gc) {
                    const size_t src_off =
                        coset_fold_tail
                            ? static_cast<size_t>((static_cast<uint64_t>(gc) * num_rows + r) * k_msg)
                            : static_cast<size_t>((static_cast<uint64_t>(r) * gc_cnt + gc) * k_msg);
                    const ExtField* src = h_cw_tmp.data() + src_off;
                    const uint32_t c = c0 + gc;
                    for (uint64_t q = 0; q < k_msg; ++q) {
                        dst_row[static_cast<size_t>(q * rate_inv + c)] = src[static_cast<size_t>(q)];
                    }
                }
            }
        }

        const uint64_t total_cols = static_cast<uint64_t>(gc_cnt) * k_msg;
        if (req_slots <= 1U) {
            const LeafTilePlan tp = plan_coalesced_leaf_tile(256U, out_log_n1, out_log_n2, gc_cnt);
            const unsigned hgrid = static_cast<unsigned>((total_cols + 255ULL) / 256ULL);
            if (tp.can_coalesce) {
                hash_aux_cosets_ext_kernel<0, 256, true><<<hgrid, 256>>>(
                    tree_tag, num_rows, k_msg, log_k_msg, out_log_n1, out_log_n2, log_rate_inv, n_code,
                    c0, gc_cnt, tp.log_tk2, tp.log_tk1, tp.log_tgc, ks, d_coset_cw.get(), d_leaves_dst,
                    coset_fold_tail);
            } else {
                hash_aux_cosets_ext_kernel<0, 256, false><<<hgrid, 256>>>(
                    tree_tag, num_rows, k_msg, log_k_msg, out_log_n1, out_log_n2, log_rate_inv, n_code,
                    c0, gc_cnt, 0U, 0U, 0U, ks, d_coset_cw.get(), d_leaves_dst, coset_fold_tail);
            }
        } else if (req_slots <= 7U) {
            const LeafTilePlan tp = plan_coalesced_leaf_tile(128U, out_log_n1, out_log_n2, gc_cnt);
            const unsigned hgrid = static_cast<unsigned>((total_cols + 127ULL) / 128ULL);
            if (tp.can_coalesce) {
                hash_aux_cosets_ext_kernel<6, 128, true><<<hgrid, 128>>>(
                    tree_tag, num_rows, k_msg, log_k_msg, out_log_n1, out_log_n2, log_rate_inv, n_code,
                    c0, gc_cnt, tp.log_tk2, tp.log_tk1, tp.log_tgc, ks, d_coset_cw.get(), d_leaves_dst,
                    coset_fold_tail);
            } else {
                hash_aux_cosets_ext_kernel<6, 128, false><<<hgrid, 128>>>(
                    tree_tag, num_rows, k_msg, log_k_msg, out_log_n1, out_log_n2, log_rate_inv, n_code,
                    c0, gc_cnt, 0U, 0U, 0U, ks, d_coset_cw.get(), d_leaves_dst, coset_fold_tail);
            }
        } else {
            const LeafTilePlan tp = plan_coalesced_leaf_tile(64U, out_log_n1, out_log_n2, gc_cnt);
            const unsigned hgrid = static_cast<unsigned>((total_cols + 63ULL) / 64ULL);
            if (tp.can_coalesce) {
                hash_aux_cosets_ext_kernel<14, 64, true><<<hgrid, 64>>>(
                    tree_tag, num_rows, k_msg, log_k_msg, out_log_n1, out_log_n2, log_rate_inv, n_code,
                    c0, gc_cnt, tp.log_tk2, tp.log_tk1, tp.log_tgc, ks, d_coset_cw.get(), d_leaves_dst,
                    coset_fold_tail);
            } else {
                hash_aux_cosets_ext_kernel<14, 64, false><<<hgrid, 64>>>(
                    tree_tag, num_rows, k_msg, log_k_msg, out_log_n1, out_log_n2, log_rate_inv, n_code,
                    c0, gc_cnt, 0U, 0U, 0U, ks, d_coset_cw.get(), d_leaves_dst, coset_fold_tail);
            }
        }
        check_cuda(cudaGetLastError(), "hash_aux_cosets_ext_kernel");
    }

    check_cuda(cudaDeviceSynchronize(), "sync aux leaf hash");
    d_coset_cw.reset();
    d_rs_scratch.reset();
    d_fold_coeffs.reset();
    d_coeffs_owner.reset();

    result_out.host_tree_nodes.clear();
    result_out.host_tree_nodes_aligned.reset();
    result_out.host_merkle_tiles.reset();
    result_out.gpu_tree_nodes.reset();
    result_out.gpu_tree_is_half = false;

    const uint64_t aux_full_floor = std::max<uint64_t>(6ULL << 30, keep_reserve);
    const uint64_t aux_half_floor = std::max<uint64_t>(4ULL << 30, keep_reserve);
    bool aux_gpu_full_tree = gpu_full_tree;
    if (!aux_gpu_full_tree) {
        const uint64_t free_after = static_cast<uint64_t>(cuda_query_free_vram_bytes());
        const bool can_keep_full = allow_gpu_resident_tree && (n_code >= (1ULL << 20)) &&
                                   (free_after >= leaves_only_bytes) &&
                                   ((free_after - leaves_only_bytes) >= aux_full_floor);
        const bool can_keep_half = allow_gpu_resident_tree && (n_code >= (1ULL << 22)) &&
                                   (free_after >= aux_half_floor);
        if (free_after >= full_tree_bytes + (512ULL << 20) && (can_keep_full || !can_keep_half)) {
            d_tree_buf = DeviceBuf<uint8_t>(static_cast<size_t>(full_tree_bytes), "malloc aux promote d_tree");
            check_cuda(cudaMemcpy(d_tree_buf.get() + static_cast<size_t>(n_code) * 32ULL,
                                  d_leaves_only.get(), static_cast<size_t>(leaves_only_bytes),
                                  cudaMemcpyDeviceToDevice),
                       "D2D aux promote leaves");
            check_cuda(cudaStreamSynchronize(0), "sync aux promote leaves D2D");
            d_leaves_only.reset();
            aux_gpu_full_tree = true;
        } else if (can_keep_half) {
            result_out.root = build_merkle_half_inplace_device(d_leaves_only.get(), n_code);
            result_out.gpu_tree_nodes = d_leaves_only.release_shared();
            result_out.gpu_tree_is_half = true;
            return true;
        }
    }

    if (aux_gpu_full_tree) {
        result_out.root = build_merkle_inplace_device(d_tree_buf.get(), n_code);
        const uint64_t free_now = static_cast<uint64_t>(cuda_query_free_vram_bytes());
        const bool keep_gpu = allow_gpu_resident_tree && n_code >= (1ULL << 20) && free_now >= aux_full_floor;
        if (keep_gpu) {
            result_out.gpu_tree_nodes = d_tree_buf.release_shared();
            result_out.gpu_tree_is_half = false;
        } else if (allow_gpu_resident_tree && n_code >= (1ULL << 22) &&
                   (free_now + leaves_only_bytes >= aux_half_floor) &&
                   (free_now >= leaves_only_bytes + (256ULL << 20))) {
            DeviceBuf<uint8_t> d_half(static_cast<size_t>(leaves_only_bytes), "malloc aux treekeep d_half");
            check_cuda(cudaMemcpy(d_half.get(), d_tree_buf.get(), static_cast<size_t>(leaves_only_bytes),
                                  cudaMemcpyDeviceToDevice),
                       "D2D aux treekeep half");
            check_cuda(cudaStreamSynchronize(0), "sync aux treekeep half D2D");
            d_tree_buf.reset();
            result_out.gpu_tree_nodes = d_half.release_shared();
            result_out.gpu_tree_is_half = true;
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

namespace {

struct StreamedB0OpenSpec {
    uint32_t cap_depth = 0;
    std::span<const uint64_t> col_indices;
    std::span<const Salt128> col_salts;
    CapMerkleOpening* opening_out = nullptr;
};

struct ResidentB0Codeword {
    DeviceBuf<ExtField> cosets;
    uint32_t log_n1;
    uint32_t log_n2;
};

bool can_retain_b0_leaves(uint64_t leaf_bytes) {
    if (const char* limit = std::getenv("ARCHZKP_PCS_B0_HOST_MIB")) {
        char* end = nullptr;
        const unsigned long long mib = std::strtoull(limit, &end, 10);
        if (end != limit && *end == '\0') return ((leaf_bytes + (1ULL << 20) - 1) >> 20) <= mib;
    }
#if defined(__linux__)
    constexpr uint64_t headroom = 1ULL << 30;
    if (auto* meminfo = std::fopen("/proc/meminfo", "r")) {
        char line[256];
        unsigned long long available_kib = 0;
        while (std::fgets(line, sizeof(line), meminfo)) {
            if (std::sscanf(line, "MemAvailable: %llu kB", &available_kib) == 1) break;
        }
        std::fclose(meminfo);
        if (available_kib != 0 && available_kib < (leaf_bytes + headroom) / 1024) return false;
    }
    if (auto* cgroups = std::fopen("/proc/self/cgroup", "r")) {
        char line[4096];
        while (std::fgets(line, sizeof(line), cgroups)) {
            if (std::strncmp(line, "0::/", 4) != 0) continue;
            std::string path(line + 3, std::strcspn(line + 3, "\n"));
            for (;;) {
                const std::string dir = "/sys/fs/cgroup" + path;
                unsigned long long limit = 0, used = 0;
                int read_limit = 0, read_used = 0;
                if (auto* max_file = std::fopen((dir + "/memory.max").c_str(), "r")) {
                    read_limit = std::fscanf(max_file, "%llu", &limit);
                    std::fclose(max_file);
                }
                if (read_limit == 1) {
                    if (auto* usage_file = std::fopen((dir + "/memory.current").c_str(), "r")) {
                        read_used = std::fscanf(usage_file, "%llu", &used);
                        std::fclose(usage_file);
                    }
                    if (read_used == 1 && (used >= limit || limit - used < leaf_bytes + headroom)) {
                        std::fclose(cgroups);
                        return false;
                    }
                }
                if (path.empty()) break;
                path.resize(path.rfind('/'));
            }
            break;
        }
        std::fclose(cgroups);
    }
#endif
    return true;
}

// Without room for canonical host leaves, spool each coset batch sequentially.
// A bounded readback buffer interleaves the cosets in canonical Merkle order.
class B0LeafSpool {
public:
    B0LeafSpool(uint64_t k_msg, uint32_t rate, uint32_t coset_batch)
        : file_(open(), std::fclose), k_msg_(k_msg), rate_(rate), coset_batch_(coset_batch) {
        if (!file_) throw std::runtime_error("Cannot open temporary file for sliced b0 Merkle leaves");
    }

    void append(const uint8_t* d_slice, size_t count) {
        slice_.resize(count);
        d2h_fast(slice_.data(), d_slice, count * sizeof(Digest256), "D2H sliced b0 Merkle leaves");
        if (std::fwrite(slice_.data(), sizeof(Digest256), count, file_.get()) != count) {
            throw std::runtime_error("Cannot write sliced b0 Merkle leaves");
        }
    }

    void load(uint64_t col, uint64_t count, uint8_t* d_dst) {
        ARCHZKP_CHECK(col % rate_ == 0 && count % rate_ == 0);
        const uint64_t q = col / rate_;
        const uint64_t q_count = count / rate_;
        canonical_.resize(static_cast<size_t>(count));
        if (coset_batch_ == rate_) {
            read(col, canonical_);
        } else {
            slice_.resize(static_cast<size_t>(q_count) * coset_batch_);
            for (uint32_t c = 0; c < rate_; c += coset_batch_) {
                read(c * k_msg_ + q * coset_batch_, slice_);
                parallel_scatter_leaf_slice_omp(canonical_.data(), slice_.data(), 0, q_count, rate_, c, coset_batch_);
            }
        }
        h2d_fast(d_dst, canonical_.data(), count * sizeof(Digest256), "H2D streamed b0 Merkle leaves");
    }

private:
    static std::FILE* open() {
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

    void read(uint64_t leaf, std::span<Digest256> dst) {
        const auto offset = static_cast<int64_t>(leaf * sizeof(Digest256));
#if defined(_WIN32)
        const int rc = _fseeki64(file_.get(), offset, SEEK_SET);
#else
        const int rc = fseeko(file_.get(), offset, SEEK_SET);
#endif
        if (rc != 0 || std::fread(dst.data(), sizeof(Digest256), dst.size(), file_.get()) != dst.size()) {
            throw std::runtime_error("Cannot read sliced b0 Merkle leaves");
        }
    }

    std::unique_ptr<std::FILE, decltype(&std::fclose)> file_;
    uint64_t k_msg_;
    uint32_t rate_;
    uint32_t coset_batch_;
    std::vector<Digest256> slice_;
    std::vector<Digest256> canonical_;
};

bool cuda_commit_aux_b0_b1_ext_internal(uint32_t tree_tag,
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
                                        uint64_t min_free_after_keep_gpu,
                                        bool allow_drop_tree_nodes,
                                        const StreamedB0OpenSpec* open_spec_opt) {
    const uint64_t n_code = k_msg * static_cast<uint64_t>(rate_inv);
    if (k_msg < 2ULL || n_code < 256ULL) {
        return false;
    }
    ARCHZKP_CHECK(b_tail <= k_msg);
    const uint64_t k_poly = k_msg + b_tail;
    const bool coset_fold_tail = (b_tail > 0ULL);
    const bool has_b1 = !h_b1_cw.empty();
    const uint64_t n_zk_code = has_b1 ? (k_zk * static_cast<uint64_t>(rate_inv)) : 0ULL;
    if (has_b1) {
        ARCHZKP_CHECK(h_b1_cw.size() == static_cast<size_t>(n_zk_code));
    }

    const uint64_t free_vram = static_cast<uint64_t>(cuda_query_free_vram_bytes());
    if (free_vram <= detail::kB0Headroom + detail::kB0MinUsableBytes) return false;
    const uint64_t usable = free_vram - detail::kB0Headroom;

    const uint64_t row_bytes = k_msg * sizeof(ExtField);
    const uint64_t poly_bytes = k_poly * sizeof(ExtField);
    const uint64_t own_b0_bytes = (d_b0_coeffs_opt != nullptr) ? 0ULL : poly_bytes;
    const uint64_t fold_buf_bytes = coset_fold_tail ? row_bytes : 0ULL;
    const uint64_t b1_bytes = has_b1 ? (n_zk_code * sizeof(ExtField)) : 0ULL;
    const uint64_t full_tree_bytes = 2ULL * n_code * 32ULL;
    const uint64_t leaves_only_bytes = n_code * 32ULL;
    const uint64_t min_ws = own_b0_bytes + b1_bytes + fold_buf_bytes + 2ULL * row_bytes;
    if (min_ws >= usable) return false;

    const bool keep_gpu_full = open_spec_opt == nullptr && allow_gpu_resident_tree &&
        (allow_drop_tree_nodes || n_code >= (1ULL << 20)) && min_ws + full_tree_bytes <= usable &&
        free_vram >= full_tree_bytes && (free_vram - full_tree_bytes) >= min_free_after_keep_gpu;
    const bool keep_gpu_half = !keep_gpu_full && open_spec_opt == nullptr && allow_gpu_resident_tree &&
        (n_code >= (1ULL << 22)) && min_ws + leaves_only_bytes <= usable &&
        free_vram >= leaves_only_bytes && (free_vram - leaves_only_bytes) >= min_free_after_keep_gpu;
    const bool use_full_tree = keep_gpu_full || (open_spec_opt == nullptr && n_code < HostMerkleTiles::kTileLeaves &&
                                                 min_ws + full_tree_bytes <= usable);
    const bool sliced = open_spec_opt != nullptr || (!use_full_tree && !keep_gpu_half && min_ws + leaves_only_bytes > usable);
    uint64_t tree_stage_bytes = use_full_tree ? full_tree_bytes : leaves_only_bytes;
    uint64_t slice_leaves = 0;
    uint64_t budget = usable;
    if (sliced) {
        // The preferred budget includes the already resident row. Large rows
        // can exceed it as long as one coset and its leaf slice fit.
        const uint64_t live_row = poly_bytes - own_b0_bytes;
        const uint64_t preferred = detail::kB0SlicedPreferredBytes - std::min(detail::kB0SlicedPreferredBytes, live_row);
        const uint64_t slice_target = std::min(n_code, detail::kB0SliceLeaves);
        budget = std::min(usable, std::max(preferred, min_ws + slice_target * sizeof(Digest256)));
        slice_leaves = std::bit_floor(std::min<uint64_t>(slice_target,
                                                        (budget - min_ws) / sizeof(Digest256)));
        if (slice_leaves == 0) return false;
        tree_stage_bytes = slice_leaves * sizeof(Digest256);
    }
    const uint64_t avail_for_cw = budget - own_b0_bytes - b1_bytes - fold_buf_bytes - tree_stage_bytes;
    const uint64_t full_cw_bytes = n_code * sizeof(ExtField);
    const uint64_t full_cw_need = coset_fold_tail ? (full_cw_bytes + row_bytes) : (2ULL * full_cw_bytes);
    const bool can_keep_full_batch = allow_drop_tree_nodes && keep_gpu_full && cw_out_optional.empty() &&
        full_cw_need <= avail_for_cw && free_vram - full_tree_bytes >= full_cw_bytes &&
        free_vram - full_tree_bytes - full_cw_bytes >= min_free_after_keep_gpu;
    const uint64_t batch_budget = can_keep_full_batch ? avail_for_cw : std::min<uint64_t>(avail_for_cw, 8ULL << 30);
    uint32_t coset_batch = rate_inv;
    while (coset_batch > 1U) {
        const uint64_t cw_need = coset_fold_tail
                                     ? ((static_cast<uint64_t>(coset_batch) + 1ULL) * row_bytes)
                                     : (2ULL * static_cast<uint64_t>(coset_batch) * row_bytes);
        if (cw_need <= batch_budget && (!sliced || coset_batch <= slice_leaves)) break;
        coset_batch >>= 1U;
    }

    result_out = GpuCommitResult{};
    if (!use_full_tree && !keep_gpu_half && n_code >= HostMerkleTiles::kTileLeaves &&
        (!allow_drop_tree_nodes || can_retain_b0_leaves(leaves_only_bytes))) {
        try {
            result_out.host_merkle_tiles = allocate_host_merkle_tiles(static_cast<size_t>(n_code));
        } catch (const std::bad_alloc&) {
            if (!allow_drop_tree_nodes) return false;
        }
    }
    std::optional<B0LeafSpool> spool;
    if (sliced && !result_out.host_merkle_tiles) spool.emplace(k_msg, rate_inv, coset_batch);

    DeviceBuf<ExtField> d_b0_owner;
    const ExtField* d_b0 = d_b0_coeffs_opt;
    if (d_b0 == nullptr) {
        ARCHZKP_CHECK(h_b0_coeffs.size() == static_cast<size_t>(k_poly));
        d_b0_owner = DeviceBuf<ExtField>(static_cast<size_t>(k_poly), "malloc b0 d_coeffs");
        h2d_fast(d_b0_owner.get(), h_b0_coeffs.data(), static_cast<size_t>(k_poly) * sizeof(ExtField), "H2D b0 d_coeffs");
        d_b0 = d_b0_owner.get();
    }

    DeviceBuf<ExtField> d_b0_folded;
    if (coset_fold_tail) {
        d_b0_folded = DeviceBuf<ExtField>(static_cast<size_t>(k_msg), "malloc b0 d_folded");
    }

    DeviceBuf<ExtField> d_b1_cw;
    if (has_b1) {
        d_b1_cw = DeviceBuf<ExtField>(h_b1_cw.size(), "malloc b1 d_cw");
        h2d_fast(d_b1_cw.get(), h_b1_cw.data(), h_b1_cw.size() * sizeof(ExtField), "H2D b1 d_cw");
    }

    DeviceBuf<ExtField> d_coset_cw(static_cast<size_t>(coset_batch) * static_cast<size_t>(k_msg), "malloc b0 d_coset_cw");
    DeviceBuf<ExtField> d_rs_scratch(static_cast<size_t>(coset_fold_tail ? 1ULL : coset_batch) * static_cast<size_t>(k_msg),
                                     "malloc b0 d_rs_scratch");

    DeviceBuf<uint8_t> d_tree_buf;
    DeviceBuf<uint8_t> d_leaves_only;
    uint8_t* d_leaves_dst = nullptr;
    if (use_full_tree) {
        d_tree_buf = DeviceBuf<uint8_t>(static_cast<size_t>(full_tree_bytes), "malloc b0 d_tree");
        d_leaves_dst = d_tree_buf.get() + static_cast<size_t>(n_code) * 32ULL;
    } else {
        d_leaves_only = DeviceBuf<uint8_t>(static_cast<size_t>(tree_stage_bytes), "malloc b0 d_leaves");
        d_leaves_dst = d_leaves_only.get();
    }

    std::vector<ExtField> h_cw_tmp;
    if (!cw_out_optional.empty()) {
        h_cw_tmp.resize(static_cast<size_t>(coset_batch) * static_cast<size_t>(k_msg));
    }

    const KeyedBlake3Init ks = make_keyed_blake3_init(prf_seed);
    const uint32_t log_k_msg = log2_exact_u64(k_msg);
    const uint32_t log_rate_inv = log2_exact_u64(rate_inv);
    const Fp omega_r = (log_rate_inv > 0U) ? primitive_root_of_unity(log_rate_inv) : Fp::one();
    const uint64_t zk_mask = has_b1 ? (n_zk_code - 1ULL) : 0ULL;

    const bool skip_final_transpose = cw_out_optional.empty();
    uint32_t cw_log_n1 = 0;
    uint32_t cw_log_n2 = log_k_msg;
    if (coset_fold_tail) {
        check_cuda(cudaMemcpyAsync(d_b0_folded.get(), d_b0, static_cast<size_t>(k_msg) * sizeof(ExtField),
                                   cudaMemcpyDeviceToDevice),
                   "D2D b0 prefix");
    }
    for (uint32_t c0 = 0U; c0 < rate_inv; c0 += coset_batch) {
        const uint32_t gc_cnt = std::min<uint32_t>(coset_batch, rate_inv - c0);
        uint32_t out_log_n1 = 0U;
        uint32_t out_log_n2 = log_k_msg;
        if (coset_fold_tail) {
            const unsigned tgrid = static_cast<unsigned>(std::min<uint64_t>((b_tail + 255ULL) / 256ULL, 65535ULL));
            for (uint32_t gc = 0U; gc < gc_cnt; ++gc) {
                const Fp shift = omega_r.pow(c0 + gc);
                fold_strided_ext_tail_only_kernel<<<tgrid, 256>>>(
                    d_b0, d_b0_folded.get(), 1U, k_msg, log_k_msg, b_tail, shift);
                check_cuda(cudaGetLastError(), "fold_strided_ext_tail_only_kernel b0");
                ExtField* d_cw_slice = d_coset_cw.get() + static_cast<size_t>(gc) * static_cast<size_t>(k_msg);
                cuda_rs_encode_cosets_device_fused_ext(
                    d_b0_folded.get(), 1, static_cast<size_t>(k_msg), static_cast<size_t>(k_msg), rate_inv,
                    c0 + gc, 1U, d_cw_slice, d_rs_scratch.get(), skip_final_transpose,
                    out_log_n1, out_log_n2, nullptr);
            }
        } else {
            cuda_rs_encode_cosets_device_fused_ext(
                d_b0, 1, static_cast<size_t>(k_msg), static_cast<size_t>(k_msg), rate_inv,
                c0, gc_cnt, d_coset_cw.get(), d_rs_scratch.get(), skip_final_transpose,
                out_log_n1, out_log_n2, nullptr);
        }
        cw_log_n1 = out_log_n1;
        cw_log_n2 = out_log_n2;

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

        if (sliced) {
            const uint64_t q_chunk = std::min(k_msg, slice_leaves / gc_cnt);
            const uint32_t log_q_chunk = log2_exact_u64(q_chunk);
            const uint32_t log_q_n1 = std::min(out_log_n1, log_q_chunk);
            const LeafTilePlan slice_plan = plan_coalesced_leaf_tile(256U, log_q_n1, log_q_chunk - log_q_n1, gc_cnt);
            const unsigned grid = static_cast<unsigned>((q_chunk * gc_cnt + 255) / 256);
            for (uint64_t q = 0; q < k_msg; q += q_chunk) {
                if (slice_plan.can_coalesce) {
                    hash_aux_b0_b1_cosets_ext_kernel<true, true><<<grid, 256>>>(
                        tree_tag, has_b1, zk_mask, k_msg, log_k_msg, out_log_n1, out_log_n2, log_rate_inv, n_code,
                        c0, gc_cnt, slice_plan.log_tk2, slice_plan.log_tk1, slice_plan.log_tgc,
                        ks, d_coset_cw.get(), d_b1_cw.get(), d_leaves_dst, q, log_q_chunk);
                } else {
                    hash_aux_b0_b1_cosets_ext_kernel<false, true><<<grid, 256>>>(
                        tree_tag, has_b1, zk_mask, k_msg, log_k_msg, out_log_n1, out_log_n2, log_rate_inv, n_code,
                        c0, gc_cnt, 0U, 0U, 0U, ks, d_coset_cw.get(), d_b1_cw.get(), d_leaves_dst, q, log_q_chunk);
                }
                check_cuda(cudaGetLastError(), "hash sliced b0 Merkle leaves");
                check_cuda(cudaStreamSynchronize(nullptr), "sync sliced b0 Merkle leaves");
                if (result_out.host_merkle_tiles) {
                    d2h_scatter_leaf_slice_fast(result_out.host_merkle_tiles->leaves.data() + q * rate_inv,
                                               d_leaves_dst, q_chunk, rate_inv, c0, gc_cnt, "D2H tiled b0 leaves");
                } else {
                    spool->append(d_leaves_dst, static_cast<size_t>(q_chunk * gc_cnt));
                }
            }
            continue;
        }

        const uint64_t total_cols = static_cast<uint64_t>(gc_cnt) * k_msg;
        const LeafTilePlan tp = plan_coalesced_leaf_tile(256U, out_log_n1, out_log_n2, gc_cnt);
        const unsigned hgrid = static_cast<unsigned>((total_cols + 255ULL) / 256ULL);
        if (tp.can_coalesce) {
            hash_aux_b0_b1_cosets_ext_kernel<true><<<hgrid, 256>>>(
                tree_tag, has_b1, zk_mask, k_msg, log_k_msg, out_log_n1, out_log_n2, log_rate_inv, n_code,
                c0, gc_cnt, tp.log_tk2, tp.log_tk1, tp.log_tgc, ks, d_coset_cw.get(), d_b1_cw.get(), d_leaves_dst,
                0ULL, 0U);
        } else {
            hash_aux_b0_b1_cosets_ext_kernel<false><<<hgrid, 256>>>(
                tree_tag, has_b1, zk_mask, k_msg, log_k_msg, out_log_n1, out_log_n2, log_rate_inv, n_code,
                c0, gc_cnt, 0U, 0U, 0U, ks, d_coset_cw.get(), d_b1_cw.get(), d_leaves_dst, 0ULL, 0U);
        }
        check_cuda(cudaGetLastError(), "hash_aux_b0_b1_cosets_ext_kernel");
    }

    if (!cw_out_optional.empty() && has_b1) {
        ExtField* dst_b1 = cw_out_optional.data() + static_cast<size_t>(n_code);
        for (uint64_t col = 0; col < n_code; ++col) {
            dst_b1[static_cast<size_t>(col)] = h_b1_cw[static_cast<size_t>(col & zk_mask)];
        }
    }

    check_cuda(cudaDeviceSynchronize(), "sync b0_b1 leaf hash");
    d_rs_scratch.reset();
    d_b0_folded.reset();
    d_b1_cw.reset();
    d_b0_owner.reset();

    // Retain the full codeword in its native NTT layout only when the heap
    // and codeword both leave room for the pending fold workspaces.
    const bool keep_codeword = can_keep_full_batch && cuda_query_free_vram_bytes() >= min_free_after_keep_gpu;
    if (!keep_codeword) d_coset_cw.reset();

    if (use_full_tree) {
        result_out.root = build_merkle_inplace_device(d_tree_buf.get(), n_code);
        if (keep_gpu_full) {
            result_out.gpu_tree_nodes = d_tree_buf.release_shared();
            result_out.gpu_tree_is_half = false;
            if (keep_codeword) {
                result_out.gpu_data = std::make_shared<ResidentB0Codeword>(
                    ResidentB0Codeword{std::move(d_coset_cw), cw_log_n1, cw_log_n2});
            }
        } else {
            result_out.host_tree_nodes.resize(static_cast<size_t>(2 * n_code));
            d2h_fast(result_out.host_tree_nodes.data(), d_tree_buf.get(),
                     static_cast<size_t>(full_tree_bytes), "D2H b0 small tree");
        }
        return true;
    }

    if (keep_gpu_half) {
        result_out.root = build_merkle_half_inplace_device(d_leaves_only.get(), n_code);
        result_out.gpu_tree_nodes = d_leaves_only.release_shared();
        result_out.gpu_tree_is_half = true;
        return true;
    }

    if (result_out.host_merkle_tiles && open_spec_opt == nullptr) {
        if (sliced) d_leaves_only.reset();
        build_host_merkle_tiles(result_out, static_cast<size_t>(n_code), d_leaves_only.get());
        return true;
    }

    if (sliced) d_leaves_only.reset();
    const auto load_leaves = [&](uint64_t col, uint64_t count, uint8_t* dst) {
        if (result_out.host_merkle_tiles) {
            h2d_fast(dst, result_out.host_merkle_tiles->leaves.data() + col,
                     count * sizeof(Digest256), "H2D rebuilt b0 Merkle leaves");
        } else if (spool) {
            spool->load(col, count, dst);
        } else {
            check_cuda(cudaMemcpy(dst, d_leaves_only.get() + col * sizeof(Digest256),
                                  count * sizeof(Digest256), cudaMemcpyDeviceToDevice), "D2D streamed b0 leaves");
        }
    };
    if (open_spec_opt != nullptr) {
        *open_spec_opt->opening_out = extract_cap_merkle_opening_streamed(
            n_code, open_spec_opt->cap_depth, open_spec_opt->col_indices, open_spec_opt->col_salts,
            result_out.root, load_leaves);
    } else if (allow_drop_tree_nodes) {
        (void)extract_cap_merkle_opening_streamed(n_code, 0, {}, {}, result_out.root, load_leaves);
    } else {
        // Only sub-tile commitments use a regular host heap.
        ARCHZKP_CHECK(!sliced && n_code < HostMerkleTiles::kTileLeaves);
        auto& nodes = result_out.host_tree_nodes;
        nodes.resize(static_cast<size_t>(2 * n_code));
        d2h_fast(nodes.data() + n_code, d_leaves_only.get(),
                 static_cast<size_t>(leaves_only_bytes), "D2H b0 small leaves");
        d_leaves_only.reset();
        result_out.root = build_merkle_tiled_in_host_heap(nodes, n_code);
    }
    return true;
}

}  // namespace

namespace {

__global__ void gather_b0_codeword_kernel(const ExtField* cw, uint64_t k_msg, uint32_t log_rate,
                                         uint32_t log_n1, uint32_t log_n2, const uint64_t* cols,
                                         size_t count, ExtField* out) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const uint64_t q = cols[i] >> log_rate;
    const uint64_t c = cols[i] & ((1ULL << log_rate) - 1ULL);
    const uint64_t local_slot = ((q & ((1ULL << log_n1) - 1ULL)) << log_n2) | (q >> log_n1);
    out[i] = cw[c * k_msg + local_slot];
}

}  // namespace

void cuda_open_b0_cached_codeword(const void* codeword, uint64_t k_msg, uint32_t rate_inv,
                                 std::span<const uint64_t> cols, std::span<ExtField> out) {
    ARCHZKP_CHECK(codeword != nullptr && cols.size() == out.size());
    if (cols.empty()) return;
    const auto& resident = *static_cast<const ResidentB0Codeword*>(codeword);
    DeviceBuf<uint64_t> d_cols(cols.size(), "malloc resident b0 columns");
    DeviceBuf<ExtField> d_out(out.size(), "malloc resident b0 evaluations");
    h2d_fast(d_cols.get(), cols.data(), cols.size_bytes(), "upload resident b0 columns");
    gather_b0_codeword_kernel<<<static_cast<unsigned>((cols.size() + 127) / 128), 128>>>(
        resident.cosets.get(), k_msg, log2_exact_u64(rate_inv), resident.log_n1, resident.log_n2,
        d_cols.get(), cols.size(), d_out.get());
    check_cuda(cudaGetLastError(), "gather_b0_codeword_kernel");
    d2h_fast(out.data(), d_out.get(), out.size_bytes(), "download resident b0 evaluations");
}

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
                               uint64_t min_free_after_keep_gpu,
                               bool allow_drop_tree_nodes) {
    return cuda_commit_aux_b0_b1_ext_internal(
        tree_tag, k_msg, b_tail, k_zk, rate_inv, prf_seed, h_b0_coeffs, d_b0_coeffs_opt,
        h_b1_cw, cw_out_optional, allow_gpu_resident_tree, result_out,
        min_free_after_keep_gpu, allow_drop_tree_nodes, nullptr);
}

namespace {

void launch_imma_tensor_dots_codec(FpCodec codec,
                                   const ImmaCodecRun* d_runs,
                                   uint32_t num_runs,
                                   uint64_t total_tiles,
                                   const uint32_t* d_B_planes,
                                   const ExtField* d_eq_hi12,
                                   uint64_t n_hi12,
                                   const uint32_t* d_orig_qis,
                                   uint32_t batch_q,
                                   uint32_t n_blks,
                                   uint64_t m_rows,
                                   ExtField* d_all_dots,
                                   cudaStream_t stream) {
    if (num_runs == 0U || total_tiles == 0ULL || batch_q == 0U || m_rows == 0ULL) return;
    const uint64_t total_groups = (total_tiles + 15ULL) >> 4U;
    const uint32_t gpb = choose_imma_groups_per_block(total_groups);
    const uint64_t blocks_x = (total_groups + gpb - 1ULL) / gpb;
    const uint32_t blocks_y = (n_blks + kImmaQueryWarps - 1U) / kImmaQueryWarps;
    const dim3 grid(static_cast<unsigned>(blocks_x), blocks_y);
    const unsigned threads = 32U * kImmaQueryWarps;
    switch (codec) {
        case FpCodec::U8:
            imma_tensor_dots_compact_kernel<FpCodec::U8><<<grid, threads, 0, stream>>>(
                d_runs, num_runs, total_tiles, gpb, d_B_planes, d_eq_hi12, n_hi12,
                d_orig_qis, batch_q, n_blks, m_rows, d_all_dots);
            break;
        case FpCodec::U16:
            imma_tensor_dots_compact_kernel<FpCodec::U16><<<grid, threads, 0, stream>>>(
                d_runs, num_runs, total_tiles, gpb, d_B_planes, d_eq_hi12, n_hi12,
                d_orig_qis, batch_q, n_blks, m_rows, d_all_dots);
            break;
        case FpCodec::U32:
            imma_tensor_dots_compact_kernel<FpCodec::U32><<<grid, threads, 0, stream>>>(
                d_runs, num_runs, total_tiles, gpb, d_B_planes, d_eq_hi12, n_hi12,
                d_orig_qis, batch_q, n_blks, m_rows, d_all_dots);
            break;
        case FpCodec::I32_MOD_P:
            imma_tensor_dots_compact_kernel<FpCodec::I32_MOD_P><<<grid, threads, 0, stream>>>(
                d_runs, num_runs, total_tiles, gpb, d_B_planes, d_eq_hi12, n_hi12,
                d_orig_qis, batch_q, n_blks, m_rows, d_all_dots);
            break;
        case FpCodec::PACKED_INT20_SIGNED:
            imma_tensor_dots_compact_kernel<FpCodec::PACKED_INT20_SIGNED><<<grid, threads, 0, stream>>>(
                d_runs, num_runs, total_tiles, gpb, d_B_planes, d_eq_hi12, n_hi12,
                d_orig_qis, batch_q, n_blks, m_rows, d_all_dots);
            break;
        case FpCodec::PACKED_INT20_BIAS_LO16:
            imma_tensor_dots_compact_kernel<FpCodec::PACKED_INT20_BIAS_LO16><<<grid, threads, 0, stream>>>(
                d_runs, num_runs, total_tiles, gpb, d_B_planes, d_eq_hi12, n_hi12,
                d_orig_qis, batch_q, n_blks, m_rows, d_all_dots);
            break;
        case FpCodec::PACKED_INT20_BIAS_HI4:
            imma_tensor_dots_compact_kernel<FpCodec::PACKED_INT20_BIAS_HI4><<<grid, threads, 0, stream>>>(
                d_runs, num_runs, total_tiles, gpb, d_B_planes, d_eq_hi12, n_hi12,
                d_orig_qis, batch_q, n_blks, m_rows, d_all_dots);
            break;
        case FpCodec::FP64:
            imma_tensor_dots_compact_kernel<FpCodec::FP64><<<grid, threads, 0, stream>>>(
                d_runs, num_runs, total_tiles, gpb, d_B_planes, d_eq_hi12, n_hi12,
                d_orig_qis, batch_q, n_blks, m_rows, d_all_dots);
            break;
        case FpCodec::IMPLICIT_ZERO:
            return;
    }
    check_cuda(cudaGetLastError(), "imma_tensor_dots_compact_kernel");
}

void cuda_matrix_row_dots_tensor_batch_fp_imma(std::span<const Fp> data_row_major,
                                               size_t m_rows,
                                               size_t row_stride,
                                               std::span<const TensorDotQuery> queries,
                                               const Fp* d_data_opt,
                                               const CompactFpRowSource* compact_source) {
    const size_t num_q = queries.size();
    if (d_data_opt == nullptr && compact_source == nullptr) {
        ARCHZKP_CHECK(data_row_major.size() == m_rows * row_stride);
    }
    struct GroupItem {
        size_t orig_qi = 0;
        size_t col_offset = 0;
        uint32_t active_bits = 0;
    };
    std::vector<GroupItem> items(num_q);
    for (size_t qi = 0; qi < num_q; ++qi) {
        const auto& qr = queries[qi];
        ARCHZKP_CHECK(qr.active_pt.size() == qr.active_bits);
        ARCHZKP_CHECK(qr.out_dots.size() >= m_rows);
        const size_t span_len = size_t(1) << qr.active_bits;
        ARCHZKP_CHECK(qr.col_offset <= row_stride && span_len <= row_stride - qr.col_offset);
        items[qi] = GroupItem{qi, qr.col_offset, qr.active_bits};
    }
    std::sort(items.begin(), items.end(), [](const GroupItem& a, const GroupItem& b) {
        if (a.col_offset != b.col_offset) return a.col_offset < b.col_offset;
        if (a.active_bits != b.active_bits) return a.active_bits < b.active_bits;
        return a.orig_qi < b.orig_qi;
    });

    std::optional<CompactFpRowSource::DeviceRead> compact_read;
    if (compact_source != nullptr && d_data_opt == nullptr) {
        compact_read.emplace(compact_source->lock_device_segments_in_range(0, m_rows * row_stride));
        const auto segs = compact_read->segments();
        if (std::any_of(segs.begin(), segs.end(), [](const auto& s) { return s.device_bytes != nullptr; })) {
            compact_read->mark_cuda_work();
        }
    }

    ScopedCudaStream compute_stream(cudaStreamNonBlocking);
    ScopedCudaStream copy_stream(cudaStreamNonBlocking);
    StreamPairSyncGuard sync_guard{compute_stream.get(), copy_stream.get()};

    DeviceBuf<ExtField> d_all_dots(num_q * m_rows, "malloc imma_tdot d_all_dots");
    check_cuda(cudaMemsetAsync(d_all_dots.get(), 0, num_q * m_rows * sizeof(ExtField), compute_stream.get()),
               "memset imma_tdot d_all_dots");

    constexpr size_t kImmaMaxTensorBatch = 64ULL;
    size_t idx = 0;
    while (idx < num_q) {
        const size_t col_offset = items[idx].col_offset;
        const uint32_t active_bits = items[idx].active_bits;
        const size_t span_len = size_t(1) << active_bits;
        const bool use_imma = (active_bits >= 12U);
        const uint32_t log_lo = use_imma ? 12U : active_bits;
        const uint32_t log_hi = active_bits - log_lo;
        const uint64_t n_hi12 = 1ULL << log_hi;

        size_t run_end = idx + 1;
        while (run_end < num_q && (run_end - idx) < kImmaMaxTensorBatch &&
               items[run_end].col_offset == col_offset &&
               items[run_end].active_bits == active_bits) {
            ++run_end;
        }
        const uint32_t batch_q = static_cast<uint32_t>(run_end - idx);
        const uint32_t n_blks = (batch_q + 1U) / 2U;

        std::vector<ExtField> h_eq_lo12(static_cast<size_t>(batch_q) * kImmaTileK, ExtField::zero());
        std::vector<ExtField> h_eq_hi12(static_cast<size_t>(batch_q) * static_cast<size_t>(n_hi12), ExtField::one());
        std::vector<uint32_t> h_orig_qis(batch_q);
        for (uint32_t b = 0U; b < batch_q; ++b) {
            const size_t oqi = items[idx + b].orig_qi;
            h_orig_qis[b] = static_cast<uint32_t>(oqi);
            const auto& qr = queries[oqi];
            const auto eq_lo = build_eq_table(qr.active_pt.first(log_lo));
            std::memcpy(h_eq_lo12.data() + static_cast<size_t>(b) * kImmaTileK,
                        eq_lo.data(), eq_lo.size() * sizeof(ExtField));
            if (log_hi > 0U) {
                const auto eq_hi = build_eq_table(qr.active_pt.subspan(log_lo, log_hi));
                std::memcpy(h_eq_hi12.data() + static_cast<size_t>(b) * static_cast<size_t>(n_hi12),
                            eq_hi.data(), eq_hi.size() * sizeof(ExtField));
            }
        }

        DeviceBuf<ExtField> d_eq_lo12(h_eq_lo12.size(), "malloc imma_tdot d_eq_lo12");
        DeviceBuf<ExtField> d_eq_hi12(h_eq_hi12.size(), "malloc imma_tdot d_eq_hi12");
        DeviceBuf<uint32_t> d_orig_qis(batch_q, "malloc imma_tdot d_orig_qis");
        h2d_fast_stream(d_eq_lo12.get(), h_eq_lo12.data(), h_eq_lo12.size() * sizeof(ExtField),
                        compute_stream.get(), "H2D imma_tdot d_eq_lo12");
        h2d_fast_stream(d_eq_hi12.get(), h_eq_hi12.data(), h_eq_hi12.size() * sizeof(ExtField),
                        compute_stream.get(), "H2D imma_tdot d_eq_hi12");
        check_cuda(cudaMemcpyAsync(d_orig_qis.get(), h_orig_qis.data(), batch_q * sizeof(uint32_t),
                                   cudaMemcpyHostToDevice, compute_stream.get()),
                   "H2D imma_tdot d_orig_qis");

        DeviceBuf<uint32_t> d_B_planes;
        if (use_imma) {
            d_B_planes = DeviceBuf<uint32_t>(static_cast<size_t>(kImmaNumKt) * n_blks * 512ULL,
                                             "malloc imma_tdot d_B_planes");
            const unsigned vblocks = (kImmaNumKt * n_blks * 8U + 255U) / 256U;
            build_tensor_eq_planes_kernel<<<vblocks, 256, 0, compute_stream.get()>>>(
                d_eq_lo12.get(), batch_q, n_blks, d_B_planes.get());
            check_cuda(cudaGetLastError(), "build_tensor_eq_planes_kernel");
        }

        // Partition active window [r * row_stride + col_offset .. + span_len) across all rows r in [0, m_rows):
        std::vector<ImmaCodecRun> res_runs[8];
        std::vector<TensorDotPartialSpan> dev_partials;

        struct HostFullRowJob {
            const uint8_t* base_bytes;
            size_t start_row;
            size_t num_rows;
            size_t src_row_stride_elems;
            FpCodec codec;
        };
        struct HostAlignedTileJob {
            const uint8_t* h_ptr;
            uint32_t row;
            uint32_t tile_hi_start;
            uint32_t num_tiles;
            FpCodec codec;
        };
        struct HostPartialJob {
            const uint8_t* h_ptr;
            uint32_t row;
            uint32_t tile_hi;
            uint32_t lo_start;
            uint32_t len;
            FpCodec codec;
        };
        std::vector<HostFullRowJob> host_full_jobs;
        std::vector<HostAlignedTileJob> host_tile_jobs;
        std::vector<HostPartialJob> host_partial_jobs;

        auto classify_row_slice = [&](uint32_t r, size_t rel_lo, size_t rel_hi,
                                      const uint8_t* ptr, bool is_dev, FpCodec codec, size_t width) {
            if (rel_hi <= rel_lo) return;
            if (!use_imma) {
                if (is_dev) {
                    dev_partials.push_back(TensorDotPartialSpan{
                        ptr, r, 0U, static_cast<uint32_t>(rel_lo), static_cast<uint32_t>(rel_hi - rel_lo), codec});
                } else {
                    host_partial_jobs.push_back(HostPartialJob{
                        ptr, r, 0U, static_cast<uint32_t>(rel_lo), static_cast<uint32_t>(rel_hi - rel_lo), codec});
                }
                return;
            }
            size_t cur = rel_lo;
            const uint8_t* cur_ptr = ptr;
            if ((cur & (kImmaTileK - 1U)) != 0U) {
                const uint32_t tile_hi = static_cast<uint32_t>(cur >> 12U);
                const uint32_t lo_start = static_cast<uint32_t>(cur & (kImmaTileK - 1U));
                const size_t take = std::min<size_t>(rel_hi - cur, kImmaTileK - lo_start);
                if (is_dev) {
                    dev_partials.push_back(TensorDotPartialSpan{
                        cur_ptr, r, tile_hi, lo_start, static_cast<uint32_t>(take), codec});
                } else {
                    host_partial_jobs.push_back(HostPartialJob{
                        cur_ptr, r, tile_hi, lo_start, static_cast<uint32_t>(take), codec});
                }
                cur += take;
                cur_ptr += take * width;
            }
            const size_t full_tiles = (rel_hi - cur) >> 12U;
            if (full_tiles > 0) {
                const uint32_t tile_hi_start = static_cast<uint32_t>(cur >> 12U);
                if (is_dev) {
                    auto& vec = res_runs[static_cast<uint8_t>(codec)];
                    const uint64_t prev_end = vec.empty() ? 0ULL : vec.back().end_tile;
                    vec.push_back(ImmaCodecRun{
                        cur_ptr, full_tiles * kImmaTileK, full_tiles * kImmaTileK,
                        tile_hi_start, r, static_cast<uint32_t>(full_tiles), prev_end + full_tiles});
                } else {
                    host_tile_jobs.push_back(HostAlignedTileJob{
                        cur_ptr, r, tile_hi_start, static_cast<uint32_t>(full_tiles), codec});
                }
                cur += full_tiles * kImmaTileK;
                cur_ptr += full_tiles * kImmaTileK * width;
            }
            if (cur < rel_hi) {
                const uint32_t tile_hi = static_cast<uint32_t>(cur >> 12U);
                const size_t take = rel_hi - cur;
                if (is_dev) {
                    dev_partials.push_back(TensorDotPartialSpan{
                        cur_ptr, r, tile_hi, 0U, static_cast<uint32_t>(take), codec});
                } else {
                    host_partial_jobs.push_back(HostPartialJob{
                        cur_ptr, r, tile_hi, 0U, static_cast<uint32_t>(take), codec});
                }
            }
        };

        if (d_data_opt != nullptr) {
            const uint8_t* base = reinterpret_cast<const uint8_t*>(d_data_opt + col_offset);
            if (use_imma) {
                res_runs[static_cast<uint8_t>(FpCodec::FP64)].push_back(ImmaCodecRun{
                    base, row_stride, span_len, 0ULL, 0U,
                    static_cast<uint32_t>(n_hi12), static_cast<uint64_t>(m_rows) * n_hi12});
            } else {
                dev_partials.reserve(m_rows);
                for (size_t r = 0; r < m_rows; ++r) {
                    dev_partials.push_back(TensorDotPartialSpan{
                        base + r * row_stride * sizeof(Fp), static_cast<uint32_t>(r), 0U, 0U,
                        static_cast<uint32_t>(span_len), FpCodec::FP64});
                }
            }
        } else if (compact_read.has_value()) {
            const size_t total_elems = m_rows * row_stride;
            for (const auto& seg : compact_read->segments()) {
                if (seg.codec == FpCodec::IMPLICIT_ZERO || seg.count == 0) continue;
                const size_t width = CompactFpRowSource::bytes_per_element(seg.codec);
                const size_t s_begin = std::min(seg.offset, total_elems);
                const size_t s_end = std::min(seg.offset + seg.count, total_elems);
                if (s_end <= s_begin) continue;
                const bool is_dev = (seg.device_bytes != nullptr);
                const uint8_t* seg_base =
                    (is_dev ? static_cast<const uint8_t*>(seg.device_bytes) : seg.bytes.data()) +
                    (s_begin - seg.offset) * width;

                const size_t r_first = s_begin / row_stride;
                const size_t r_last = (s_end - 1) / row_stride;
                const size_t first_col = s_begin - r_first * row_stride;
                const size_t last_end_col = s_end - r_last * row_stride;

                if (r_first == r_last) {
                    const size_t row_s = std::max(first_col, col_offset);
                    const size_t row_e = std::min(last_end_col, col_offset + span_len);
                    if (row_e > row_s) {
                        const uint8_t* ptr = seg_base + (row_s - first_col) * width;
                        classify_row_slice(static_cast<uint32_t>(r_first), row_s - col_offset, row_e - col_offset,
                                           ptr, is_dev, seg.codec, width);
                    }
                } else {
                    const size_t r_full_a = (first_col <= col_offset) ? r_first : (r_first + 1);
                    const size_t r_full_b = (last_end_col >= col_offset + span_len) ? (r_last + 1) : r_last;

                    if (r_first < r_full_a) {
                        const size_t row_s = first_col;
                        const size_t row_e = col_offset + span_len;
                        if (row_e > row_s) {
                            classify_row_slice(static_cast<uint32_t>(r_first), row_s - col_offset, row_e - col_offset,
                                               seg_base, is_dev, seg.codec, width);
                        }
                    }
                    if (r_full_a < r_full_b) {
                        const size_t full_cnt = r_full_b - r_full_a;
                        const uint8_t* ptr = seg_base + (r_full_a * row_stride + col_offset - s_begin) * width;
                        if (use_imma) {
                            if (is_dev) {
                                auto& vec = res_runs[static_cast<uint8_t>(seg.codec)];
                                const uint64_t prev_end = vec.empty() ? 0ULL : vec.back().end_tile;
                                vec.push_back(ImmaCodecRun{
                                    ptr, row_stride, span_len, 0ULL, static_cast<uint32_t>(r_full_a),
                                    static_cast<uint32_t>(n_hi12),
                                    prev_end + static_cast<uint64_t>(full_cnt) * n_hi12});
                            } else {
                                host_full_jobs.push_back(
                                    HostFullRowJob{ptr, r_full_a, full_cnt, row_stride, seg.codec});
                            }
                        } else {
                            for (size_t dr = 0; dr < full_cnt; ++dr) {
                                const uint8_t* rptr = ptr + dr * row_stride * width;
                                if (is_dev) {
                                    dev_partials.push_back(TensorDotPartialSpan{
                                        rptr, static_cast<uint32_t>(r_full_a + dr), 0U, 0U,
                                        static_cast<uint32_t>(span_len), seg.codec});
                                } else {
                                    host_partial_jobs.push_back(HostPartialJob{
                                        rptr, static_cast<uint32_t>(r_full_a + dr), 0U, 0U,
                                        static_cast<uint32_t>(span_len), seg.codec});
                                }
                            }
                        }
                    }
                    if (r_last >= r_full_b) {
                        const size_t row_s = col_offset;
                        const size_t row_e = std::min(last_end_col, col_offset + span_len);
                        if (row_e > row_s) {
                            const uint8_t* ptr = seg_base + (r_last * row_stride + row_s - s_begin) * width;
                            classify_row_slice(static_cast<uint32_t>(r_last), row_s - col_offset, row_e - col_offset,
                                               ptr, is_dev, seg.codec, width);
                        }
                    }
                }
            }
        } else {
            const uint8_t* base = reinterpret_cast<const uint8_t*>(data_row_major.data() + col_offset);
            if (use_imma) {
                host_full_jobs.push_back(HostFullRowJob{base, 0, m_rows, row_stride, FpCodec::FP64});
            } else {
                host_partial_jobs.reserve(m_rows);
                for (size_t r = 0; r < m_rows; ++r) {
                    host_partial_jobs.push_back(HostPartialJob{
                        base + r * row_stride * sizeof(Fp), static_cast<uint32_t>(r), 0U, 0U,
                        static_cast<uint32_t>(span_len), FpCodec::FP64});
                }
            }
        }

        // Execute Pass 1: Device-resident IMMA runs
        if (use_imma) {
            std::vector<ImmaCodecRun> flat_runs;
            uint32_t codec_off[8] = {};
            uint32_t codec_cnt[8] = {};
            uint64_t codec_tiles[8] = {};
            for (int ci = 0; ci < 8; ++ci) {
                codec_off[ci] = static_cast<uint32_t>(flat_runs.size());
                codec_cnt[ci] = static_cast<uint32_t>(res_runs[ci].size());
                if (!res_runs[ci].empty()) {
                    codec_tiles[ci] = res_runs[ci].back().end_tile;
                    flat_runs.insert(flat_runs.end(), res_runs[ci].begin(), res_runs[ci].end());
                }
            }
            if (!flat_runs.empty()) {
                DeviceBuf<ImmaCodecRun> d_runs_all(flat_runs.size(), "malloc imma_tdot d_runs_res");
                check_cuda(cudaMemcpyAsync(d_runs_all.get(), flat_runs.data(),
                                           flat_runs.size() * sizeof(ImmaCodecRun),
                                           cudaMemcpyHostToDevice, compute_stream.get()),
                           "H2D imma_tdot d_runs_res");
                for (int ci = 0; ci < 8; ++ci) {
                    if (codec_cnt[ci] == 0U) continue;
                    launch_imma_tensor_dots_codec(
                        static_cast<FpCodec>(ci), d_runs_all.get() + codec_off[ci], codec_cnt[ci],
                        codec_tiles[ci], d_B_planes.get(), d_eq_hi12.get(), n_hi12,
                        d_orig_qis.get(), batch_q, n_blks, m_rows, d_all_dots.get(), compute_stream.get());
                }
                check_cuda(cudaStreamSynchronize(compute_stream.get()), "sync imma_tdot resident runs");
            }
        }

        // Execute Pass 2: Device-resident partial/small spans
        if (!dev_partials.empty()) {
            DeviceBuf<TensorDotPartialSpan> d_sp(dev_partials.size(), "malloc imma_tdot d_dev_partials");
            check_cuda(cudaMemcpyAsync(d_sp.get(), dev_partials.data(),
                                       dev_partials.size() * sizeof(TensorDotPartialSpan),
                                       cudaMemcpyHostToDevice, compute_stream.get()),
                       "H2D imma_tdot dev_partials");
            const dim3 grid(static_cast<unsigned>(dev_partials.size()), batch_q);
            tensor_dot_partial_spans_kernel<<<grid, 256, 0, compute_stream.get()>>>(
                d_sp.get(), static_cast<uint32_t>(dev_partials.size()),
                d_eq_lo12.get(), d_eq_hi12.get(), n_hi12,
                d_orig_qis.get(), batch_q, m_rows, d_all_dots.get());
            check_cuda(cudaGetLastError(), "tensor_dot_partial_spans_kernel dev");
            check_cuda(cudaStreamSynchronize(compute_stream.get()), "sync imma_tdot dev_partials");
        }

        // Execute Pass 3: Host-backed IMMA full-row & aligned-tile jobs (async double-buffered compact staging!)
        if (use_imma && (!host_full_jobs.empty() || !host_tile_jobs.empty())) {
            const size_t free_vram = cuda_query_free_vram_bytes();
            constexpr size_t kAsyncSlotCap = PinnedStagingPool::kSlotBytes - 4096ULL;
            const size_t slot_bytes = std::min<size_t>(kAsyncSlotCap, std::max<size_t>(4ULL << 20, free_vram / 8ULL));
            const bool use_dbuf = (2ULL * slot_bytes + (64ULL << 20) <= free_vram);
            DeviceBuf<uint8_t> d_stage[2];
            DeviceBuf<ImmaCodecRun> d_stage_run[2];
            d_stage[0] = DeviceBuf<uint8_t>(slot_bytes, "malloc imma_tdot stage0");
            d_stage_run[0] = DeviceBuf<ImmaCodecRun>(1, "malloc imma_tdot stage_run0");
            if (use_dbuf) {
                d_stage[1] = DeviceBuf<uint8_t>(slot_bytes, "malloc imma_tdot stage1");
                d_stage_run[1] = DeviceBuf<ImmaCodecRun>(1, "malloc imma_tdot stage_run1");
            }
            ScopedCudaEvent h2d_done[2];
            ScopedCudaEvent compute_done[2];
            bool slot_used[2] = {false, false};
            int cur_slot = 0;
            ImmaCodecRun h_stage_run[2] = {};
            std::vector<uint8_t> pack_buf;

            auto dispatch_staged_run = [&](const uint8_t* h_src, size_t bytes, const ImmaCodecRun& run_tmpl, FpCodec codec) {
                const int s = use_dbuf ? cur_slot : 0;
                if (slot_used[s]) {
                    check_cuda(cudaStreamWaitEvent(copy_stream.get(), compute_done[s].get(), 0),
                               "wait imma_tdot compute_done");
                }
                h2d_fast_stream(d_stage[s].get(), h_src, bytes, copy_stream.get(), "H2D imma_tdot stage", true);
                h_stage_run[s] = run_tmpl;
                h_stage_run[s].base_ptr = d_stage[s].get();
                h2d_fast_stream(d_stage_run[s].get(), &h_stage_run[s], sizeof(ImmaCodecRun),
                                copy_stream.get(), "H2D imma_tdot stage_run", true);
                check_cuda(cudaEventRecord(h2d_done[s].get(), copy_stream.get()), "record imma_tdot h2d");
                check_cuda(cudaStreamWaitEvent(compute_stream.get(), h2d_done[s].get(), 0), "wait imma_tdot h2d");
                launch_imma_tensor_dots_codec(
                    codec, d_stage_run[s].get(), 1U, h_stage_run[s].end_tile,
                    d_B_planes.get(), d_eq_hi12.get(), n_hi12,
                    d_orig_qis.get(), batch_q, n_blks, m_rows, d_all_dots.get(), compute_stream.get());
                check_cuda(cudaEventRecord(compute_done[s].get(), compute_stream.get()), "record imma_tdot compute");
                slot_used[s] = true;
                cur_slot ^= 1;
            };

            for (const auto& job : host_full_jobs) {
                const size_t width = CompactFpRowSource::bytes_per_element(job.codec);
                const size_t row_bytes = span_len * width;
                if (job.src_row_stride_elems == span_len && row_bytes <= slot_bytes) {
                    const size_t rows_per_chunk = std::max<size_t>(1, slot_bytes / row_bytes);
                    for (size_t dr = 0; dr < job.num_rows; dr += rows_per_chunk) {
                        const size_t cnt = std::min(rows_per_chunk, job.num_rows - dr);
                        const ImmaCodecRun r{
                            nullptr, span_len, span_len, 0ULL,
                            static_cast<uint32_t>(job.start_row + dr), static_cast<uint32_t>(n_hi12),
                            static_cast<uint64_t>(cnt) * n_hi12};
                        dispatch_staged_run(job.base_bytes + dr * row_bytes, cnt * row_bytes, r, job.codec);
                    }
                } else if (row_bytes <= slot_bytes) {
                    const size_t rows_per_chunk = std::max<size_t>(1, slot_bytes / row_bytes);
                    for (size_t dr = 0; dr < job.num_rows; dr += rows_per_chunk) {
                        const size_t cnt = std::min(rows_per_chunk, job.num_rows - dr);
                        pack_buf.resize(cnt * row_bytes);
                        for (size_t i = 0; i < cnt; ++i) {
                            std::memcpy(pack_buf.data() + i * row_bytes,
                                        job.base_bytes + (dr + i) * job.src_row_stride_elems * width,
                                        row_bytes);
                        }
                        const ImmaCodecRun r{
                            nullptr, span_len, span_len, 0ULL,
                            static_cast<uint32_t>(job.start_row + dr), static_cast<uint32_t>(n_hi12),
                            static_cast<uint64_t>(cnt) * n_hi12};
                        dispatch_staged_run(pack_buf.data(), cnt * row_bytes, r, job.codec);
                    }
                } else {
                    const size_t tiles_per_chunk = std::max<size_t>(1, slot_bytes / (kImmaTileK * width));
                    for (size_t dr = 0; dr < job.num_rows; ++dr) {
                        const uint8_t* rptr = job.base_bytes + dr * job.src_row_stride_elems * width;
                        for (uint64_t t0 = 0; t0 < n_hi12; t0 += tiles_per_chunk) {
                            const uint64_t nt = std::min<uint64_t>(tiles_per_chunk, n_hi12 - t0);
                            const ImmaCodecRun r{
                                nullptr, nt * kImmaTileK, nt * kImmaTileK, t0,
                                static_cast<uint32_t>(job.start_row + dr), static_cast<uint32_t>(nt), nt};
                            dispatch_staged_run(rptr + static_cast<size_t>(t0 * kImmaTileK) * width,
                                                static_cast<size_t>(nt * kImmaTileK) * width, r, job.codec);
                        }
                    }
                }
            }
            for (const auto& tj : host_tile_jobs) {
                const size_t width = CompactFpRowSource::bytes_per_element(tj.codec);
                const size_t tiles_per_chunk = std::max<size_t>(1, slot_bytes / (kImmaTileK * width));
                for (uint32_t dt = 0; dt < tj.num_tiles; dt += static_cast<uint32_t>(tiles_per_chunk)) {
                    const uint32_t nt = static_cast<uint32_t>(std::min<size_t>(tiles_per_chunk, tj.num_tiles - dt));
                    const ImmaCodecRun r{
                        nullptr, static_cast<uint64_t>(nt) * kImmaTileK, static_cast<uint64_t>(nt) * kImmaTileK,
                        static_cast<uint64_t>(tj.tile_hi_start + dt), tj.row, nt, nt};
                    dispatch_staged_run(tj.h_ptr + static_cast<size_t>(dt) * kImmaTileK * width,
                                        static_cast<size_t>(nt) * kImmaTileK * width, r, tj.codec);
                }
            }
            check_cuda(cudaStreamSynchronize(copy_stream.get()), "sync imma_tdot host copy");
            check_cuda(cudaStreamSynchronize(compute_stream.get()), "sync imma_tdot host compute");
        }

        // Execute Pass 4: Host-backed partial/small spans (pack only active bytes <= 32 MiB/batch!)
        if (!host_partial_jobs.empty()) {
            constexpr size_t kMaxBatchBytes = 32ULL << 20;
            std::vector<uint8_t> h_bytes;
            std::vector<TensorDotPartialSpan> h_spans;
            size_t ji = 0;
            while (ji < host_partial_jobs.size()) {
                h_bytes.clear();
                h_spans.clear();
                while (ji < host_partial_jobs.size()) {
                    const auto& hp = host_partial_jobs[ji];
                    const size_t width = CompactFpRowSource::bytes_per_element(hp.codec);
                    const size_t b = static_cast<size_t>(hp.len) * width;
                    const size_t off = (h_bytes.size() + 7ULL) & ~size_t(7);
                    if (!h_spans.empty() && off + b > kMaxBatchBytes) break;
                    h_bytes.resize(off + b, 0U);
                    std::memcpy(h_bytes.data() + off, hp.h_ptr, b);
                    h_spans.push_back(TensorDotPartialSpan{
                        reinterpret_cast<const uint8_t*>(off), hp.row, hp.tile_hi, hp.lo_start, hp.len, hp.codec});
                    ++ji;
                }
                DeviceBuf<uint8_t> d_pb(h_bytes.size(), "malloc imma_tdot host_partial_bytes");
                DeviceBuf<TensorDotPartialSpan> d_sp(h_spans.size(), "malloc imma_tdot host_partial_spans");
                for (auto& sp : h_spans) {
                    sp.ptr = d_pb.get() + reinterpret_cast<uintptr_t>(sp.ptr);
                }
                h2d_fast_stream(d_pb.get(), h_bytes.data(), h_bytes.size(), compute_stream.get(),
                                "H2D imma_tdot host_partial_bytes");
                check_cuda(cudaMemcpyAsync(d_sp.get(), h_spans.data(),
                                           h_spans.size() * sizeof(TensorDotPartialSpan),
                                           cudaMemcpyHostToDevice, compute_stream.get()),
                           "H2D imma_tdot host_partial_spans");
                const dim3 grid(static_cast<unsigned>(h_spans.size()), batch_q);
                tensor_dot_partial_spans_kernel<<<grid, 256, 0, compute_stream.get()>>>(
                    d_sp.get(), static_cast<uint32_t>(h_spans.size()),
                    d_eq_lo12.get(), d_eq_hi12.get(), n_hi12,
                    d_orig_qis.get(), batch_q, m_rows, d_all_dots.get());
                check_cuda(cudaGetLastError(), "tensor_dot_partial_spans_kernel host");
                check_cuda(cudaStreamSynchronize(compute_stream.get()), "sync imma_tdot host_partials");
            }
        }

        // Always sync compute_stream before group-local d_eq_lo12/d_eq_hi12/d_B_planes/d_orig_qis destruct
        // (essential when all spans are IMPLICIT_ZERO so Passes 1..4 did not sync!).
        check_cuda(cudaStreamSynchronize(compute_stream.get()), "sync imma_tdot group");
        idx = run_end;
    }

    std::vector<ExtField> h_all_dots(num_q * m_rows);
    check_cuda(cudaStreamSynchronize(compute_stream.get()), "sync imma_tdot final compute");
    check_cuda(cudaStreamSynchronize(copy_stream.get()), "sync imma_tdot final copy");
    sync_guard.release();
    compact_read.reset();
    check_cuda(cudaMemcpy(h_all_dots.data(), d_all_dots.get(),
                          num_q * m_rows * sizeof(ExtField), cudaMemcpyDeviceToHost),
               "D2H imma_tdot all_dots");
    for (size_t qi = 0; qi < num_q; ++qi) {
        std::memcpy(queries[qi].out_dots.data(),
                    h_all_dots.data() + qi * m_rows,
                    m_rows * sizeof(ExtField));
    }
}

void launch_imma_tensor_dots_ext(const ExtField* d_ext_base,
                                 uint64_t row_stride_elems,
                                 uint32_t start_row,
                                 uint32_t cnt_rows,
                                 uint64_t tile_hi_base,
                                 uint64_t tiles_per_row,
                                 const uint32_t* d_B_planes,
                                 const ExtField* d_eq_hi12,
                                 uint64_t n_hi12,
                                 const uint32_t* d_orig_qis,
                                 uint32_t batch_q,
                                 uint32_t n_blks,
                                 uint64_t m_rows,
                                 ExtField* d_all_dots,
                                 cudaStream_t stream) {
    if (cnt_rows == 0U || tiles_per_row == 0ULL || batch_q == 0U || m_rows == 0ULL) return;
    const uint64_t total_ext_tiles = static_cast<uint64_t>(cnt_rows) * tiles_per_row;
    const uint64_t total_groups = (total_ext_tiles + 4ULL) / 5ULL;
    const uint32_t gpb = choose_imma_groups_per_block(total_groups);
    const uint64_t blocks_x = (total_groups + gpb - 1ULL) / gpb;
    const uint32_t blocks_y = (n_blks + kImmaQueryWarps - 1U) / kImmaQueryWarps;
    const dim3 grid(static_cast<unsigned>(blocks_x), blocks_y);
    imma_tensor_dots_ext_kernel<<<grid, 32U * kImmaQueryWarps, 0, stream>>>(
        d_ext_base, row_stride_elems, start_row, cnt_rows, tile_hi_base, tiles_per_row, gpb,
        d_B_planes, d_eq_hi12, n_hi12, d_orig_qis, batch_q, n_blks, m_rows, d_all_dots);
    check_cuda(cudaGetLastError(), "imma_tensor_dots_ext_kernel");
}

void cuda_matrix_row_dots_tensor_batch_ext_imma(std::span<const ExtField> data_row_major,
                                                size_t m_rows,
                                                size_t row_stride,
                                                std::span<const TensorDotQuery> queries,
                                                const ExtField* d_data_opt) {
    const size_t num_q = queries.size();
    if (d_data_opt == nullptr) {
        ARCHZKP_CHECK(data_row_major.size() == m_rows * row_stride);
    }
    struct GroupItem {
        size_t orig_qi = 0;
        size_t col_offset = 0;
        uint32_t active_bits = 0;
    };
    std::vector<GroupItem> items(num_q);
    for (size_t qi = 0; qi < num_q; ++qi) {
        const auto& qr = queries[qi];
        ARCHZKP_CHECK(qr.active_pt.size() == qr.active_bits);
        ARCHZKP_CHECK(qr.out_dots.size() >= m_rows);
        const size_t span_len = size_t(1) << qr.active_bits;
        ARCHZKP_CHECK(qr.col_offset <= row_stride && span_len <= row_stride - qr.col_offset);
        items[qi] = GroupItem{qi, qr.col_offset, qr.active_bits};
    }
    std::sort(items.begin(), items.end(), [](const GroupItem& a, const GroupItem& b) {
        if (a.col_offset != b.col_offset) return a.col_offset < b.col_offset;
        if (a.active_bits != b.active_bits) return a.active_bits < b.active_bits;
        return a.orig_qi < b.orig_qi;
    });

    ScopedCudaStream compute_stream(cudaStreamNonBlocking);
    ScopedCudaStream copy_stream(cudaStreamNonBlocking);
    StreamPairSyncGuard sync_guard{compute_stream.get(), copy_stream.get()};

    DeviceBuf<ExtField> d_all_dots(num_q * m_rows, "malloc imma_tdot_ext d_all_dots");
    check_cuda(cudaMemsetAsync(d_all_dots.get(), 0, num_q * m_rows * sizeof(ExtField), compute_stream.get()),
               "memset imma_tdot_ext d_all_dots");

    constexpr size_t kImmaMaxTensorBatch = 64ULL;
    size_t idx = 0;
    while (idx < num_q) {
        const size_t col_offset = items[idx].col_offset;
        const uint32_t active_bits = items[idx].active_bits;
        const size_t span_len = size_t(1) << active_bits;
        const bool use_imma = (active_bits >= 12U);
        const uint32_t log_lo = use_imma ? 12U : active_bits;
        const uint32_t log_hi = active_bits - log_lo;
        const uint64_t n_hi12 = 1ULL << log_hi;

        size_t run_end = idx + 1;
        while (run_end < num_q && (run_end - idx) < kImmaMaxTensorBatch &&
               items[run_end].col_offset == col_offset &&
               items[run_end].active_bits == active_bits) {
            ++run_end;
        }
        const uint32_t batch_q = static_cast<uint32_t>(run_end - idx);
        const uint32_t n_blks = (batch_q + 1U) / 2U;

        std::vector<ExtField> h_eq_lo12(static_cast<size_t>(batch_q) * kImmaTileK, ExtField::zero());
        std::vector<ExtField> h_eq_hi12(static_cast<size_t>(batch_q) * static_cast<size_t>(n_hi12), ExtField::one());
        std::vector<uint32_t> h_orig_qis(batch_q);
        for (uint32_t b = 0U; b < batch_q; ++b) {
            const size_t oqi = items[idx + b].orig_qi;
            h_orig_qis[b] = static_cast<uint32_t>(oqi);
            const auto& qr = queries[oqi];
            const auto eq_lo = build_eq_table(qr.active_pt.first(log_lo));
            std::memcpy(h_eq_lo12.data() + static_cast<size_t>(b) * kImmaTileK,
                        eq_lo.data(), eq_lo.size() * sizeof(ExtField));
            if (log_hi > 0U) {
                const auto eq_hi = build_eq_table(qr.active_pt.subspan(log_lo, log_hi));
                std::memcpy(h_eq_hi12.data() + static_cast<size_t>(b) * static_cast<size_t>(n_hi12),
                            eq_hi.data(), eq_hi.size() * sizeof(ExtField));
            }
        }

        DeviceBuf<ExtField> d_eq_lo12(h_eq_lo12.size(), "malloc imma_tdot_ext d_eq_lo12");
        DeviceBuf<ExtField> d_eq_hi12(h_eq_hi12.size(), "malloc imma_tdot_ext d_eq_hi12");
        DeviceBuf<uint32_t> d_orig_qis(batch_q, "malloc imma_tdot_ext d_orig_qis");
        h2d_fast_stream(d_eq_lo12.get(), h_eq_lo12.data(), h_eq_lo12.size() * sizeof(ExtField),
                        compute_stream.get(), "H2D imma_tdot_ext d_eq_lo12");
        h2d_fast_stream(d_eq_hi12.get(), h_eq_hi12.data(), h_eq_hi12.size() * sizeof(ExtField),
                        compute_stream.get(), "H2D imma_tdot_ext d_eq_hi12");
        check_cuda(cudaMemcpyAsync(d_orig_qis.get(), h_orig_qis.data(), batch_q * sizeof(uint32_t),
                                   cudaMemcpyHostToDevice, compute_stream.get()),
                   "H2D imma_tdot_ext d_orig_qis");

        DeviceBuf<uint32_t> d_B_planes;
        if (use_imma) {
            d_B_planes = DeviceBuf<uint32_t>(static_cast<size_t>(kImmaNumKt) * n_blks * 512ULL,
                                             "malloc imma_tdot_ext d_B_planes");
            const unsigned vblocks = (kImmaNumKt * n_blks * 8U + 255U) / 256U;
            build_tensor_eq_planes_kernel<<<vblocks, 256, 0, compute_stream.get()>>>(
                d_eq_lo12.get(), batch_q, n_blks, d_B_planes.get());
            check_cuda(cudaGetLastError(), "build_tensor_eq_planes_kernel ext");
        }

        if (d_data_opt != nullptr) {
            if (use_imma) {
                launch_imma_tensor_dots_ext(
                    d_data_opt + col_offset, row_stride, 0U, static_cast<uint32_t>(m_rows),
                    0ULL, n_hi12, d_B_planes.get(), d_eq_hi12.get(), n_hi12,
                    d_orig_qis.get(), batch_q, n_blks, m_rows, d_all_dots.get(), compute_stream.get());
            } else {
                const dim3 grid(static_cast<unsigned>(m_rows), batch_q);
                tensor_dot_small_ext_kernel<<<grid, 256, 0, compute_stream.get()>>>(
                    d_data_opt + col_offset, row_stride, 0U, static_cast<uint32_t>(m_rows),
                    static_cast<uint32_t>(span_len), d_eq_lo12.get(), d_orig_qis.get(),
                    batch_q, m_rows, d_all_dots.get());
                check_cuda(cudaGetLastError(), "tensor_dot_small_ext_kernel resident");
            }
        } else {
            const size_t free_vram = cuda_query_free_vram_bytes();
            const size_t slot_bytes = std::min<size_t>(256ULL << 20, std::max<size_t>(4ULL << 20, free_vram / 8ULL));
            const size_t slot_elems = std::max<size_t>(kImmaTileK, slot_bytes / sizeof(ExtField));
            const size_t row_elems = span_len;
            const bool whole_rows = (row_elems <= slot_elems);
            const size_t eff_slot_elems = whole_rows
                                              ? (std::min<size_t>(m_rows, slot_elems / row_elems) * row_elems)
                                              : ((slot_elems / kImmaTileK) * kImmaTileK);
            const bool use_dbuf = (m_rows * row_elems > eff_slot_elems) &&
                                  (2ULL * eff_slot_elems * sizeof(ExtField) + (128ULL << 20) <= free_vram);
            DeviceBuf<ExtField> d_stage[2];
            d_stage[0] = DeviceBuf<ExtField>(eff_slot_elems, "malloc imma_tdot_ext stage0");
            if (use_dbuf) d_stage[1] = DeviceBuf<ExtField>(eff_slot_elems, "malloc imma_tdot_ext stage1");
            ScopedCudaEvent h2d_done[2];
            ScopedCudaEvent compute_done[2];
            bool slot_used[2] = {false, false};
            int cur_slot = 0;
            std::vector<ExtField> pack_buf;

            if (whole_rows) {
                const size_t rows_per_chunk = eff_slot_elems / row_elems;
                for (size_t r0 = 0; r0 < m_rows; r0 += rows_per_chunk) {
                    const size_t cnt = std::min(rows_per_chunk, m_rows - r0);
                    const int s = use_dbuf ? cur_slot : 0;
                    if (slot_used[s]) {
                        check_cuda(cudaStreamWaitEvent(copy_stream.get(), compute_done[s].get(), 0),
                                   "wait imma_tdot_ext compute_done");
                    }
                    if (row_stride == span_len && col_offset == 0) {
                        h2d_fast_stream(d_stage[s].get(), data_row_major.data() + r0 * row_stride,
                                        cnt * span_len * sizeof(ExtField), copy_stream.get(),
                                        "H2D imma_tdot_ext rows", true);
                    } else {
                        pack_buf.resize(cnt * span_len);
                        for (size_t i = 0; i < cnt; ++i) {
                            std::memcpy(pack_buf.data() + i * span_len,
                                        data_row_major.data() + (r0 + i) * row_stride + col_offset,
                                        span_len * sizeof(ExtField));
                        }
                        h2d_fast_stream(d_stage[s].get(), pack_buf.data(),
                                        cnt * span_len * sizeof(ExtField), copy_stream.get(),
                                        "H2D imma_tdot_ext packed rows", true);
                    }
                    check_cuda(cudaEventRecord(h2d_done[s].get(), copy_stream.get()), "record imma_tdot_ext h2d");
                    check_cuda(cudaStreamWaitEvent(compute_stream.get(), h2d_done[s].get(), 0), "wait imma_tdot_ext h2d");
                    if (use_imma) {
                        launch_imma_tensor_dots_ext(
                            d_stage[s].get(), span_len, static_cast<uint32_t>(r0), static_cast<uint32_t>(cnt),
                            0ULL, n_hi12, d_B_planes.get(), d_eq_hi12.get(), n_hi12,
                            d_orig_qis.get(), batch_q, n_blks, m_rows, d_all_dots.get(), compute_stream.get());
                    } else {
                        const dim3 grid(static_cast<unsigned>(cnt), batch_q);
                        tensor_dot_small_ext_kernel<<<grid, 256, 0, compute_stream.get()>>>(
                            d_stage[s].get(), span_len, static_cast<uint32_t>(r0), static_cast<uint32_t>(cnt),
                            static_cast<uint32_t>(span_len), d_eq_lo12.get(), d_orig_qis.get(),
                            batch_q, m_rows, d_all_dots.get());
                        check_cuda(cudaGetLastError(), "tensor_dot_small_ext_kernel host");
                    }
                    check_cuda(cudaEventRecord(compute_done[s].get(), compute_stream.get()), "record imma_tdot_ext compute");
                    slot_used[s] = true;
                    cur_slot ^= 1;
                }
            } else {
                const uint64_t tiles_per_chunk = eff_slot_elems / kImmaTileK;
                for (size_t r = 0; r < m_rows; ++r) {
                    const ExtField* rptr = data_row_major.data() + r * row_stride + col_offset;
                    for (uint64_t t0 = 0ULL; t0 < n_hi12; t0 += tiles_per_chunk) {
                        const uint64_t nt = std::min<uint64_t>(tiles_per_chunk, n_hi12 - t0);
                        const int s = use_dbuf ? cur_slot : 0;
                        if (slot_used[s]) {
                            check_cuda(cudaStreamWaitEvent(copy_stream.get(), compute_done[s].get(), 0),
                                       "wait imma_tdot_ext slice compute_done");
                        }
                        h2d_fast_stream(d_stage[s].get(), rptr + static_cast<size_t>(t0 * kImmaTileK),
                                        static_cast<size_t>(nt * kImmaTileK) * sizeof(ExtField), copy_stream.get(),
                                        "H2D imma_tdot_ext slice", true);
                        check_cuda(cudaEventRecord(h2d_done[s].get(), copy_stream.get()), "record imma_tdot_ext slice h2d");
                        check_cuda(cudaStreamWaitEvent(compute_stream.get(), h2d_done[s].get(), 0),
                                   "wait imma_tdot_ext slice h2d");
                        launch_imma_tensor_dots_ext(
                            d_stage[s].get(), nt * kImmaTileK, static_cast<uint32_t>(r), 1U,
                            t0, nt, d_B_planes.get(), d_eq_hi12.get(), n_hi12,
                            d_orig_qis.get(), batch_q, n_blks, m_rows, d_all_dots.get(), compute_stream.get());
                        check_cuda(cudaEventRecord(compute_done[s].get(), compute_stream.get()),
                                   "record imma_tdot_ext slice compute");
                        slot_used[s] = true;
                        cur_slot ^= 1;
                    }
                }
            }
            check_cuda(cudaStreamSynchronize(copy_stream.get()), "sync imma_tdot_ext host copy");
            check_cuda(cudaStreamSynchronize(compute_stream.get()), "sync imma_tdot_ext host compute");
        }

        check_cuda(cudaStreamSynchronize(compute_stream.get()), "sync imma_tdot_ext group");
        idx = run_end;
    }

    std::vector<ExtField> h_all_dots(num_q * m_rows);
    check_cuda(cudaStreamSynchronize(compute_stream.get()), "sync imma_tdot_ext final compute");
    check_cuda(cudaStreamSynchronize(copy_stream.get()), "sync imma_tdot_ext final copy");
    sync_guard.release();
    check_cuda(cudaMemcpy(h_all_dots.data(), d_all_dots.get(),
                          num_q * m_rows * sizeof(ExtField), cudaMemcpyDeviceToHost),
               "D2H imma_tdot_ext all_dots");
    for (size_t qi = 0; qi < num_q; ++qi) {
        std::memcpy(queries[qi].out_dots.data(),
                    h_all_dots.data() + qi * m_rows,
                    m_rows * sizeof(ExtField));
    }
}

template <typename T>
void cuda_matrix_row_dots_tensor_batch_impl(std::span<const T> data_row_major,
                                            size_t m_rows,
                                            size_t row_stride,
                                            std::span<const TensorDotQuery> queries,
                                            const T* d_data_opt,
                                            const CompactFpRowSource* compact_source = nullptr) {
    constexpr bool kIsExt = std::is_same_v<T, ExtField>;
    if (m_rows == 0 || queries.empty()) return;
    if (device_supports_imma_sm80()) {
        if constexpr (!kIsExt) {
            cuda_matrix_row_dots_tensor_batch_fp_imma(
                data_row_major, m_rows, row_stride, queries, d_data_opt, compact_source);
            return;
        } else {
            cuda_matrix_row_dots_tensor_batch_ext_imma(
                data_row_major, m_rows, row_stride, queries, d_data_opt);
            return;
        }
    }
    RowTileUpload<T> row_upload(data_row_major, m_rows, row_stride, compact_source);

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

    ScopedCudaStream compute_stream(cudaStreamNonBlocking);
    ScopedCudaStream copy_stream(cudaStreamNonBlocking);
    ScopedCudaEvent h2d_done[2];
    ScopedCudaEvent compute_done[2];

    const bool has_res_data = (d_data_opt != nullptr);
    const size_t free_vram = cuda_query_free_vram_bytes();
    const size_t data_budget = std::min<size_t>(std::max<size_t>(256ULL << 20, free_vram / 4ULL), 2ULL << 30);
    size_t chunk_rows = has_res_data
                            ? std::min<size_t>(m_rows, 32768ULL)
                            : std::min<size_t>(
                                  m_rows, std::min<size_t>(32768ULL, std::max<size_t>(1, data_budget / std::max<size_t>(row_stride * sizeof(T), 1))));
    const bool use_double_buf =
        (!has_res_data && chunk_rows < m_rows && (2ULL * row_stride * sizeof(T) <= data_budget));
    if (use_double_buf) {
        chunk_rows = std::min<size_t>(
            m_rows, std::min<size_t>(32768ULL, std::max<size_t>(1, data_budget / std::max<size_t>(2ULL * row_stride * sizeof(T), 1))));
    }
    constexpr uint32_t kMaxTilesPerRow = 128U;
    constexpr size_t kMaxBatch = kIsExt ? 4ULL : 8ULL;

    DeviceBuf<ExtField> d_eq_lo(h_eq_lo.size(), "malloc tensor_dots d_eq_lo");
    DeviceBuf<ExtField> d_eq_hi(h_eq_hi.size(), "malloc tensor_dots d_eq_hi");
    DeviceBuf<T> d_data_slots[2];
    if (!has_res_data) {
        d_data_slots[0] = DeviceBuf<T>(chunk_rows * row_stride, "malloc tensor_dots d_data0");
        if (use_double_buf) {
            d_data_slots[1] = DeviceBuf<T>(chunk_rows * row_stride, "malloc tensor_dots d_data1");
        }
    }
    DeviceBuf<ExtField> d_partials(kMaxBatch * chunk_rows * kMaxTilesPerRow, "malloc tensor_dots d_partials");
    DeviceBuf<ExtField> d_all_dots(num_q * m_rows, "malloc tensor_dots d_all_dots");
    std::vector<ExtField> h_all_dots(num_q * m_rows);
    StreamPairSyncGuard sync_guard{compute_stream.get(), copy_stream.get()};

    h2d_fast_stream(d_eq_lo.get(), h_eq_lo.data(), h_eq_lo.size() * sizeof(ExtField),
                    compute_stream.get(), "H2D tensor_dots d_eq_lo");
    h2d_fast_stream(d_eq_hi.get(), h_eq_hi.data(), h_eq_hi.size() * sizeof(ExtField),
                    compute_stream.get(), "H2D tensor_dots d_eq_hi");
    check_cuda(cudaMemsetAsync(d_all_dots.get(), 0, num_q * m_rows * sizeof(ExtField), compute_stream.get()),
               "memset tensor_dots d_all_dots");

    if (use_double_buf) {
        const size_t cnt0 = std::min<size_t>(chunk_rows, m_rows);
        row_upload.copy(d_data_slots[0].get(), 0, cnt0, copy_stream.get(), "H2D tensor_dots data0");
        check_cuda(cudaEventRecord(h2d_done[0].get(), copy_stream.get()), "record tensor_dots h2d0");
    }

    bool slot_used[2] = {false, false};
    size_t chunk_idx = 0;
    // Single-pass outer sweep over row chunks (0 H2D when d_data_opt != nullptr, double-buffered async H2D otherwise!)
    for (size_t r0 = 0; r0 < m_rows; r0 += chunk_rows, ++chunk_idx) {
        const size_t cnt = std::min<size_t>(chunk_rows, m_rows - r0);
        const int cur = use_double_buf ? static_cast<int>(chunk_idx & 1U) : 0;
        const int next = cur ^ 1;
        const T* chunk_d_ptr = has_res_data ? (d_data_opt + r0 * row_stride) : d_data_slots[cur].get();
        if (!has_res_data) {
            if (use_double_buf) {
                check_cuda(cudaStreamWaitEvent(compute_stream.get(), h2d_done[cur].get(), 0),
                           "wait tensor_dots h2d_done");
            } else {
                row_upload.copy(d_data_slots[0].get(), r0, cnt, compute_stream.get(), "H2D tensor_dots data");
            }
        }

        #define ARCHZKP_LAUNCH_TENSOR_BATCH(KB, START_IDX, TILES, GRID)                                      \
            do {                                                                                             \
                BatchedEqPtrs<(KB)> ptrs{};                                                                  \
                for (int b = 0; b < (KB); ++b) {                                                             \
                    const auto& mb = metas[(START_IDX) + static_cast<size_t>(b)];                            \
                    ptrs.eq_lo[b] = d_eq_lo.get() + mb.lo_off;                                               \
                    ptrs.eq_hi[b] = d_eq_hi.get() + mb.hi_off;                                               \
                    ExtField* out_ptr = d_all_dots.get() + mb.orig_qi * m_rows + r0;                         \
                    ptrs.out_buf[b] =                                                                        \
                        ((TILES) == 1U) ? out_ptr : (d_partials.get() + static_cast<size_t>(b) * cnt * (TILES)); \
                }                                                                                            \
                if constexpr (!kIsExt) {                                                                     \
                    tensor_row_dots_fp_batched_kernel<(KB)><<<(GRID), 256, 0, compute_stream.get()>>>(       \
                        chunk_d_ptr, row_stride, metas[(START_IDX)].col_offset,                              \
                        metas[(START_IDX)].log_lo, metas[(START_IDX)].n_hi, ptrs, (TILES));                  \
                    check_cuda(cudaGetLastError(), "tensor_row_dots_fp_batched_kernel");                     \
                } else {                                                                                     \
                    tensor_row_dots_ext_batched_kernel<(KB)><<<(GRID), 256, 0, compute_stream.get()>>>(      \
                        chunk_d_ptr, row_stride, metas[(START_IDX)].col_offset,                              \
                        metas[(START_IDX)].log_lo, metas[(START_IDX)].n_hi, ptrs, (TILES));                  \
                    check_cuda(cudaGetLastError(), "tensor_row_dots_ext_batched_kernel");                    \
                }                                                                                            \
                if ((TILES) > 1U) {                                                                          \
                    for (int b = 0; b < (KB); ++b) {                                                         \
                        const auto& mb = metas[(START_IDX) + static_cast<size_t>(b)];                        \
                        ExtField* out_ptr = d_all_dots.get() + mb.orig_qi * m_rows + r0;                     \
                        sum_row_dot_partials_kernel<<<static_cast<unsigned>(cnt), 128, 0, compute_stream.get()>>>( \
                            d_partials.get() + static_cast<size_t>(b) * cnt * (TILES),                       \
                            (TILES), static_cast<uint32_t>(cnt), out_ptr);                                   \
                        check_cuda(cudaGetLastError(), "sum_row_dot_partials_kernel batched");               \
                    }                                                                                        \
                }                                                                                            \
            } while (0)

        size_t idx = 0;
        while (idx < num_q) {
            const auto& mt0 = metas[idx];
            const uint32_t tiles = static_cast<uint32_t>(std::min<size_t>(kMaxTilesPerRow, mt0.n_hi));
            const dim3 grid(tiles, static_cast<unsigned>(cnt));

            size_t run_end = idx + 1;
            while (run_end < num_q && (run_end - idx) < kMaxBatch &&
                   metas[run_end].col_offset == mt0.col_offset &&
                   metas[run_end].active_bits == mt0.active_bits) {
                ++run_end;
            }
            const size_t batch_cnt = run_end - idx;

            if constexpr (!kIsExt) {
                if (batch_cnt == 8ULL) {
                    ARCHZKP_LAUNCH_TENSOR_BATCH(8, idx, tiles, grid);
                    idx += 8ULL;
                    continue;
                }
                if (batch_cnt >= 4ULL) {
                    ARCHZKP_LAUNCH_TENSOR_BATCH(4, idx, tiles, grid);
                    idx += 4ULL;
                    continue;
                }
                if (batch_cnt >= 2ULL) {
                    ARCHZKP_LAUNCH_TENSOR_BATCH(2, idx, tiles, grid);
                    idx += 2ULL;
                    continue;
                }
            } else {
                if (batch_cnt == 4ULL) {
                    ARCHZKP_LAUNCH_TENSOR_BATCH(4, idx, tiles, grid);
                    idx += 4ULL;
                    continue;
                }
                if (batch_cnt >= 2ULL) {
                    ARCHZKP_LAUNCH_TENSOR_BATCH(2, idx, tiles, grid);
                    idx += 2ULL;
                    continue;
                }
            }

            ExtField* out_ptr = d_all_dots.get() + mt0.orig_qi * m_rows + r0;
            ExtField* stage1_out = (tiles == 1U) ? out_ptr : d_partials.get();
            if constexpr (!kIsExt) {
                tensor_row_dots_fp_kernel<<<grid, 256, 0, compute_stream.get()>>>(
                    chunk_d_ptr, row_stride, mt0.col_offset, mt0.log_lo, mt0.n_hi,
                    d_eq_lo.get() + mt0.lo_off, d_eq_hi.get() + mt0.hi_off, tiles, stage1_out);
                check_cuda(cudaGetLastError(), "tensor_row_dots_fp_kernel");
            } else {
                tensor_row_dots_ext_kernel<<<grid, 256, 0, compute_stream.get()>>>(
                    chunk_d_ptr, row_stride, mt0.col_offset, mt0.log_lo, mt0.n_hi,
                    d_eq_lo.get() + mt0.lo_off, d_eq_hi.get() + mt0.hi_off, tiles, stage1_out);
                check_cuda(cudaGetLastError(), "tensor_row_dots_ext_kernel");
            }
            if (tiles > 1U) {
                sum_row_dot_partials_kernel<<<static_cast<unsigned>(cnt), 128, 0, compute_stream.get()>>>(
                    d_partials.get(), tiles, static_cast<uint32_t>(cnt), out_ptr);
                check_cuda(cudaGetLastError(), "sum_row_dot_partials_kernel tensor");
            }
            ++idx;
        }
        #undef ARCHZKP_LAUNCH_TENSOR_BATCH

        if (use_double_buf) {
            check_cuda(cudaEventRecord(compute_done[cur].get(), compute_stream.get()),
                       "record tensor_dots compute_done");
            slot_used[cur] = true;
            if (r0 + chunk_rows < m_rows) {
                const size_t r_next = r0 + chunk_rows;
                const size_t cnt_next = std::min<size_t>(chunk_rows, m_rows - r_next);
                if (slot_used[next]) {
                    check_cuda(cudaStreamWaitEvent(copy_stream.get(), compute_done[next].get(), 0),
                               "wait tensor_dots compute_done");
                }
                row_upload.copy(d_data_slots[next].get(), r_next, cnt_next, copy_stream.get(), "H2D tensor_dots data next");
                check_cuda(cudaEventRecord(h2d_done[next].get(), copy_stream.get()),
                           "record tensor_dots h2d_next");
            }
        }
    }

    // ONE single D2H copy for all (query, row) dot products!
    check_cuda(cudaStreamSynchronize(compute_stream.get()), "sync tensor_dots compute");
    check_cuda(cudaStreamSynchronize(copy_stream.get()), "sync tensor_dots copy");
    sync_guard.release();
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
    bool zeroed_prefix = false;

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
            // Group terms with identical (col_offset, total_len, log_lo), putting full [0, k_data) first for overwrite!
            std::sort(metas.begin(), metas.end(), [](const TermMeta& a, const TermMeta& b) {
                if (a.col_offset != b.col_offset) return a.col_offset < b.col_offset;
                if (a.total_len != b.total_len) return a.total_len > b.total_len;
                return a.log_lo < b.log_lo;
            });

            const bool first_covers_full = (metas[0].col_offset == 0 && metas[0].total_len == k_data);
            if (first_covers_full) {
                if (k_msg > k_data) {
                    check_cuda(cudaMemset(d_q_col + k_data, 0, (k_msg - k_data) * sizeof(ExtField)),
                               "memset d_q_col tail");
                }
                zeroed_prefix = true;
            } else {
                check_cuda(cudaMemset(d_q_col, 0, k_msg * sizeof(ExtField)), "memset d_q_col");
                zeroed_prefix = true;
            }

            DeviceBuf<ExtField> d_lo(h_lo.size(), "malloc qcol d_lo");
            DeviceBuf<ExtField> d_hi(h_hi.size(), "malloc qcol d_hi");
            h2d_fast(d_lo.get(), h_lo.data(), h_lo.size() * sizeof(ExtField), "H2D qcol d_lo");
            h2d_fast(d_hi.get(), h_hi.data(), h_hi.size() * sizeof(ExtField), "H2D qcol d_hi");

            auto launch_batch = [&](size_t start_i, size_t cnt, bool overwrite) {
                const auto& m0 = metas[start_i];
                const size_t raw_grid = (m0.total_len + 255ULL) / 256ULL;
                const unsigned grid = (m0.total_len <= 256ULL)
                                          ? 1U
                                          : static_cast<unsigned>(std::min<size_t>(((raw_grid + 3ULL) & ~size_t(3)), 65532ULL));
                #define ARCHZKP_LAUNCH_QCOL_BATCH(KB)                                                          \
                    do {                                                                                       \
                        QColBatchPtrs<(KB)> ptrs{};                                                            \
                        for (int b = 0; b < (KB); ++b) {                                                       \
                            ptrs.eq_lo[b] = d_lo.get() + metas[start_i + static_cast<size_t>(b)].lo_off;       \
                            ptrs.eq_hi[b] = d_hi.get() + metas[start_i + static_cast<size_t>(b)].hi_off;       \
                        }                                                                                      \
                        if (overwrite) {                                                                       \
                            accum_folded_tensor_q_col_batched_kernel<(KB), true><<<grid, 256>>>(               \
                                d_q_col, m0.col_offset, m0.log_lo, m0.total_len, ptrs);                        \
                        } else {                                                                               \
                            accum_folded_tensor_q_col_batched_kernel<(KB), false><<<grid, 256>>>(              \
                                d_q_col, m0.col_offset, m0.log_lo, m0.total_len, ptrs);                        \
                        }                                                                                      \
                        check_cuda(cudaGetLastError(), "accum_folded_tensor_q_col_batched_kernel");            \
                    } while (0)
                if (cnt == 8ULL) {
                    ARCHZKP_LAUNCH_QCOL_BATCH(8);
                } else if (cnt == 4ULL) {
                    ARCHZKP_LAUNCH_QCOL_BATCH(4);
                } else if (cnt == 2ULL) {
                    ARCHZKP_LAUNCH_QCOL_BATCH(2);
                } else {
                    ARCHZKP_LAUNCH_QCOL_BATCH(1);
                }
                #undef ARCHZKP_LAUNCH_QCOL_BATCH
            };

            size_t idx = 0;
            bool first_overwrite = first_covers_full;
            while (idx < metas.size()) {
                const auto& m0 = metas[idx];
                size_t run_end = idx + 1;
                while (run_end < metas.size() &&
                       metas[run_end].col_offset == m0.col_offset &&
                       metas[run_end].total_len == m0.total_len &&
                       metas[run_end].log_lo == m0.log_lo) {
                    ++run_end;
                }
                size_t cur = idx;
                while (cur < run_end) {
                    const size_t rem = run_end - cur;
                    const size_t step = (rem >= 8ULL) ? 8ULL : ((rem >= 4ULL) ? 4ULL : ((rem >= 2ULL) ? 2ULL : 1ULL));
                    launch_batch(cur, step, first_overwrite);
                    first_overwrite = false;
                    cur += step;
                }
                idx = run_end;
            }
            check_cuda(cudaDeviceSynchronize(), "sync accum_folded_tensor_q_col_batched_kernel");
        }
    }
    if (!zeroed_prefix) {
        check_cuda(cudaMemset(d_q_col, 0, k_msg * sizeof(ExtField)), "memset d_q_col");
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
    cuda_matrix_row_dots_tensor_batch_fp(
        data_row_major, m_rows, row_stride, queries, d_data_opt, nullptr);
}

void cuda_matrix_row_dots_tensor_batch_fp(std::span<const Fp> data_row_major,
                                          size_t m_rows,
                                          size_t row_stride,
                                          std::span<const TensorDotQuery> queries,
                                          const Fp* d_data_opt,
                                          const CompactFpRowSource* compact_source) {
    cuda_matrix_row_dots_tensor_batch_impl<Fp>(data_row_major, m_rows, row_stride, queries, d_data_opt, compact_source);
}

void cuda_matrix_row_dots_tensor_batch_ext(std::span<const ExtField> data_row_major,
                                           size_t m_rows,
                                           size_t row_stride,
                                           std::span<const TensorDotQuery> queries,
                                           const ExtField* d_data_opt) {
    cuda_matrix_row_dots_tensor_batch_impl<ExtField>(data_row_major, m_rows, row_stride, queries, d_data_opt);
}

std::shared_ptr<void> cuda_upload_temp_ext_buffer(std::span<const ExtField> host_data,
                                                  uint64_t min_free_after_bytes) {
    if (host_data.empty()) return {};
    const uint64_t bytes = static_cast<uint64_t>(host_data.size()) * sizeof(ExtField);
    const uint64_t free_vram = static_cast<uint64_t>(cuda_query_free_vram_bytes());
    if (free_vram < bytes || (free_vram - bytes) < min_free_after_bytes) {
        return {};
    }
    try {
        DeviceBuf<ExtField> buf(host_data.size(), "malloc temp_ext_gpu");
        h2d_fast(buf.get(), host_data.data(), static_cast<size_t>(bytes), "H2D temp_ext_gpu");
        return buf.release_shared();
    } catch (...) {
        return {};
    }
}

// ============================================================================
// CudaCodeSwitchWorkspace Implementation (with GPU Masked OOD Pinning)
// ============================================================================

CudaCodeSwitchWorkspace::~CudaCodeSwitchWorkspace() {
    release_all();
}

CudaCodeSwitchWorkspace::CudaCodeSwitchWorkspace(CudaCodeSwitchWorkspace&& other) noexcept
    : active_(other.active_),
      device_(other.device_),
      k_msg_(other.k_msg_),
      b_tail_(other.b_tail_),
      k_poly_(other.k_poly_),
      k_data_(other.k_data_),
      b0_bytes_(other.b0_bytes_),
      u_cur_bytes_(other.u_cur_bytes_),
      q_cur_bytes_(other.q_cur_bytes_),
      mat_bytes_(other.mat_bytes_),
      u_alt_bytes_(other.u_alt_bytes_),
      q_alt_bytes_(other.q_alt_bytes_),
      d_b0_(other.d_b0_),
      d_u_cur_(other.d_u_cur_),
      d_q_cur_(other.d_q_cur_),
      d_mat_(other.d_mat_),
      mat_hold_(std::move(other.mat_hold_)),
      d_u_alt_(other.d_u_alt_),
      d_q_alt_(other.d_q_alt_),
      mat_cap_(other.mat_cap_),
      u_alt_cap_(other.u_alt_cap_),
      q_alt_cap_(other.q_alt_cap_),
      u_in_mat_(other.u_in_mat_),
      u_in_alt_(other.u_in_alt_),
      q_in_alt_(other.q_in_alt_),
      u_deinterleaved_(other.u_deinterleaved_),
      q_deinterleaved_(other.q_deinterleaved_),
      deinterleaved_f_(other.deinterleaved_f_),
      deinterleaved_l_next_(other.deinterleaved_l_next_) {
    other.active_ = false;
    other.b0_bytes_ = 0;
    other.u_cur_bytes_ = 0;
    other.q_cur_bytes_ = 0;
    other.mat_bytes_ = 0;
    other.u_alt_bytes_ = 0;
    other.q_alt_bytes_ = 0;
    other.d_b0_ = nullptr;
    other.d_u_cur_ = nullptr;
    other.d_q_cur_ = nullptr;
    other.d_mat_ = nullptr;
    other.d_u_alt_ = nullptr;
    other.d_q_alt_ = nullptr;
    other.mat_cap_ = 0;
    other.u_alt_cap_ = 0;
    other.q_alt_cap_ = 0;
    other.u_in_mat_ = false;
    other.u_in_alt_ = false;
    other.q_in_alt_ = false;
    other.u_deinterleaved_ = false;
    other.q_deinterleaved_ = false;
    other.deinterleaved_f_ = 0;
    other.deinterleaved_l_next_ = 0;
}

CudaCodeSwitchWorkspace& CudaCodeSwitchWorkspace::operator=(CudaCodeSwitchWorkspace&& other) noexcept {
    if (this != &other) {
        release_all();
        active_ = other.active_;
        device_ = other.device_;
        k_msg_ = other.k_msg_;
        b_tail_ = other.b_tail_;
        k_poly_ = other.k_poly_;
        k_data_ = other.k_data_;
        b0_bytes_ = other.b0_bytes_;
        u_cur_bytes_ = other.u_cur_bytes_;
        q_cur_bytes_ = other.q_cur_bytes_;
        mat_bytes_ = other.mat_bytes_;
        u_alt_bytes_ = other.u_alt_bytes_;
        q_alt_bytes_ = other.q_alt_bytes_;
        d_b0_ = other.d_b0_;
        d_u_cur_ = other.d_u_cur_;
        d_q_cur_ = other.d_q_cur_;
        d_mat_ = other.d_mat_;
        mat_hold_ = std::move(other.mat_hold_);
        d_u_alt_ = other.d_u_alt_;
        d_q_alt_ = other.d_q_alt_;
        mat_cap_ = other.mat_cap_;
        u_alt_cap_ = other.u_alt_cap_;
        q_alt_cap_ = other.q_alt_cap_;
        u_in_mat_ = other.u_in_mat_;
        u_in_alt_ = other.u_in_alt_;
        q_in_alt_ = other.q_in_alt_;
        u_deinterleaved_ = other.u_deinterleaved_;
        q_deinterleaved_ = other.q_deinterleaved_;
        deinterleaved_f_ = other.deinterleaved_f_;
        deinterleaved_l_next_ = other.deinterleaved_l_next_;
        other.active_ = false;
        other.b0_bytes_ = 0;
        other.u_cur_bytes_ = 0;
        other.q_cur_bytes_ = 0;
        other.mat_bytes_ = 0;
        other.u_alt_bytes_ = 0;
        other.q_alt_bytes_ = 0;
        other.d_b0_ = nullptr;
        other.d_u_cur_ = nullptr;
        other.d_q_cur_ = nullptr;
        other.d_mat_ = nullptr;
        other.d_u_alt_ = nullptr;
        other.d_q_alt_ = nullptr;
        other.mat_cap_ = 0;
        other.u_alt_cap_ = 0;
        other.q_alt_cap_ = 0;
        other.u_in_mat_ = false;
        other.u_in_alt_ = false;
        other.q_in_alt_ = false;
        other.u_deinterleaved_ = false;
        other.q_deinterleaved_ = false;
        other.deinterleaved_f_ = 0;
        other.deinterleaved_l_next_ = 0;
    }
    return *this;
}

void CudaCodeSwitchWorkspace::release_fold_buffers() noexcept {
    if (d_u_cur_ != nullptr || d_q_cur_ != nullptr || mat_hold_ != nullptr ||
        d_u_alt_ != nullptr || d_q_alt_ != nullptr) {
        (void)cudaStreamSynchronize(0);
    }
    if (d_u_cur_ != nullptr) { pcs_gpu_arena_free(d_u_cur_, u_cur_bytes_, device_); d_u_cur_ = nullptr; u_cur_bytes_ = 0; }
    if (d_q_cur_ != nullptr) { pcs_gpu_arena_free(d_q_cur_, q_cur_bytes_, device_); d_q_cur_ = nullptr; q_cur_bytes_ = 0; }
    mat_hold_.reset();
    d_mat_ = nullptr;
    mat_cap_ = 0;
    mat_bytes_ = 0;
    if (d_u_alt_ != nullptr) { pcs_gpu_arena_free(d_u_alt_, u_alt_bytes_, device_); d_u_alt_ = nullptr; u_alt_bytes_ = 0; }
    if (d_q_alt_ != nullptr) { pcs_gpu_arena_free(d_q_alt_, q_alt_bytes_, device_); d_q_alt_ = nullptr; q_alt_bytes_ = 0; }
    u_alt_cap_ = 0;
    q_alt_cap_ = 0;
    u_in_mat_ = false;
    u_in_alt_ = false;
    q_in_alt_ = false;
    u_deinterleaved_ = false;
    q_deinterleaved_ = false;
    deinterleaved_f_ = 0;
    deinterleaved_l_next_ = 0;
}

void CudaCodeSwitchWorkspace::release_all() noexcept {
    release_fold_buffers();
    if (d_b0_ != nullptr) {
        (void)cudaStreamSynchronize(0);
        pcs_gpu_arena_free(d_b0_, b0_bytes_, device_);
        d_b0_ = nullptr;
        b0_bytes_ = 0;
    }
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
    uint64_t min_free_after_keep_gpu,
    uint64_t min_free_after_state) {
    release_all();
    const uint64_t k_msg = layout.k_msg;
    const uint64_t b_tail = layout.b_tail;
    const uint64_t k_poly = layout.k_poly;
    const uint64_t n_code = layout.n_code;
    if (k_msg < 2048ULL || n_code < 256ULL) {
        return false;
    }
    ARCHZKP_CHECK(k_poly == k_msg + b_tail && b_tail <= k_msg);

    const uint64_t poly_bytes = k_poly * sizeof(ExtField);
    const uint64_t vec_bytes = (k_poly + 16ULL) * sizeof(ExtField);
    const uint64_t free_vram = static_cast<uint64_t>(cuda_query_free_vram_bytes());
    if (min_free_after_state == 0) {
        const size_t row_bytes = layout.k_data * (layout.is_ext ? sizeof(ExtField) : sizeof(Fp));
        min_free_after_state = vec_bytes + detail::plan_pcs_u0_staging(layout.m_rows, row_bytes, false, 0).bytes;
    }
    if (free_vram < std::max(detail::pcs_b0_min_workspace_bytes(layout), poly_bytes + vec_bytes + min_free_after_state)) {
        return false;
    }

    k_msg_ = k_msg;
    b_tail_ = b_tail;
    k_poly_ = k_poly;
    k_data_ = layout.k_data;
    {
        void* raw = nullptr;
        check_cuda(pcs_gpu_arena_alloc(&raw, static_cast<size_t>(poly_bytes), b0_bytes_, device_), "malloc cs d_b0");
        d_b0_ = static_cast<ExtField*>(raw);
    }

    // 1. Generate B_0 (length k_poly = k_msg + b_tail) directly on GPU via keyed BLAKE3 (0 H2D!)
    const KeyedBlake3Init ks = make_keyed_blake3_init(hedged_session_seed);
    const unsigned bblocks = static_cast<unsigned>(std::min<uint64_t>((k_poly + 255ULL) / 256ULL, 65535ULL));
    fill_ext_stream_blinders_kernel<<<bblocks, 256>>>(ks, b0_stream, 0ULL, k_poly, d_b0_);
    check_cuda(cudaGetLastError(), "fill_ext_stream_blinders_kernel cs b0");

    // 2. Commit B_0 (+ optional B_1) tree directly from d_b0_ in-VRAM (with coset-folded tail + TreeKeep)!
    // Count the deferred q buffer when deciding whether the heap can remain resident.
    min_free_after_keep_gpu = std::max(min_free_after_keep_gpu, min_free_after_state);
    const uint64_t keep_floor = min_free_after_keep_gpu +
        std::min(vec_bytes, UINT64_MAX - min_free_after_keep_gpu);
    if (!cuda_commit_aux_b0_b1_ext(b0_tree_tag, k_msg, b_tail, layout.k_zk, layout.rate_inv,
                                   hedged_session_seed, {}, d_b0_, b1_cw, {},
                                   allow_gpu_resident_tree, b0_commit_out,
                                   keep_floor, /*allow_drop_tree_nodes=*/true)) {
        release_all();
        return false;
    }

    // 3. Materialize folded q_col (length k_poly, capacity k_poly + 16 for virtual pad) directly into d_q_cur_!
    {
        void* raw = nullptr;
        int dev = device_;
        check_cuda(pcs_gpu_arena_alloc(&raw, static_cast<size_t>(vec_bytes), q_cur_bytes_, dev), "malloc cs d_q_cur");
        if (dev != device_) {
            pcs_gpu_arena_free(raw, q_cur_bytes_, dev);
            q_cur_bytes_ = 0;
            throw std::runtime_error("CudaCodeSwitchWorkspace: CUDA device mismatch on d_q_cur");
        }
        d_q_cur_ = static_cast<ExtField*>(raw);
    }
    materialize_folded_q_col_to_device(
        static_cast<size_t>(k_poly), static_cast<size_t>(k_data_), tensor_terms, dense_terms, d_q_cur_);

    // 4. Compute <B_0, q_col> on GPU! (Note q_col[k_data..k_poly) is identically zero before OOD!)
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
    return form_u0_fp(
        tree_prf_seed, tree_id, data_fp_row_major, m_rows, k_data,
        b_tail, w_row, lambda_init, d_data_opt, nullptr);
}

ExtField CudaCodeSwitchWorkspace::form_u0_fp(const Seed256& tree_prf_seed,
                                             uint32_t tree_id,
                                             std::span<const Fp> data_fp_row_major,
                                             uint64_t m_rows,
                                             uint64_t k_data,
                                             uint64_t b_tail,
                                             std::span<const ExtField> w_row,
                                             ExtField lambda_init,
                                             const Fp* d_data_opt,
                                             const CompactFpRowSource* compact_source) {
    ARCHZKP_CHECK(active_ && d_b0_ != nullptr && d_q_cur_ != nullptr);
    if (d_u_cur_ == nullptr) {
        void* raw = nullptr;
        int dev = device_;
        check_cuda(pcs_gpu_arena_alloc(&raw, static_cast<size_t>(k_poly_ + 16ULL) * sizeof(ExtField), u_cur_bytes_, dev),
                   "malloc cs d_u_cur");
        if (dev != device_) {
            pcs_gpu_arena_free(raw, u_cur_bytes_, dev);
            u_cur_bytes_ = 0;
            throw std::runtime_error("CudaCodeSwitchWorkspace: CUDA device mismatch on d_u_cur");
        }
        d_u_cur_ = static_cast<ExtField*>(raw);
    }
    ARCHZKP_CHECK(combine_rows_with_blinders_to_device_fp(
        tree_prf_seed, tree_id, data_fp_row_major, m_rows, k_data, b_tail, k_msg_, w_row, d_u_cur_, d_data_opt,
        compact_source));
    const unsigned grid = static_cast<unsigned>(std::min<uint64_t>((k_poly_ + 255ULL) / 256ULL, 65535ULL));
    axpy_inplace_ext_kernel<<<grid, 256>>>(d_b0_, lambda_init, static_cast<size_t>(k_poly_), d_u_cur_);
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
        void* raw = nullptr;
        int dev = device_;
        check_cuda(pcs_gpu_arena_alloc(&raw, static_cast<size_t>(k_poly_ + 16ULL) * sizeof(ExtField), u_cur_bytes_, dev),
                   "malloc cs d_u_cur");
        if (dev != device_) {
            pcs_gpu_arena_free(raw, u_cur_bytes_, dev);
            u_cur_bytes_ = 0;
            throw std::runtime_error("CudaCodeSwitchWorkspace: CUDA device mismatch on d_u_cur");
        }
        d_u_cur_ = static_cast<ExtField*>(raw);
    }
    ARCHZKP_CHECK(combine_rows_with_blinders_to_device_ext(
        tree_prf_seed, tree_id, data_ext_row_major, m_rows, k_data, b_tail, k_msg_, w_row, d_u_cur_, d_data_opt));
    const unsigned grid = static_cast<unsigned>(std::min<uint64_t>((k_poly_ + 255ULL) / 256ULL, 65535ULL));
    axpy_inplace_ext_kernel<<<grid, 256>>>(d_b0_, lambda_init, static_cast<size_t>(k_poly_), d_u_cur_);
    check_cuda(cudaGetLastError(), "axpy_inplace_ext_kernel u0 ext");
    return dev_dot_ext(d_u_cur_, d_q_cur_, static_cast<size_t>(k_data_));
}

std::pair<ExtField, ExtField> CudaCodeSwitchWorkspace::form_u0_fp_pair(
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
    const Fp* d_data_opt) {
    return form_u0_fp_pair(
        ws0, prf_seed0, tree_id0, b_tail0, w_row0,
        ws1, prf_seed1, tree_id1, b_tail1, w_row1,
        data_fp_row_major, m_rows, k_data, lambda_init, d_data_opt, nullptr);
}

std::pair<ExtField, ExtField> CudaCodeSwitchWorkspace::form_u0_fp_pair(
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
    const CompactFpRowSource* compact_source) {
    ARCHZKP_CHECK(ws0.active_ && ws0.d_b0_ != nullptr && ws0.d_q_cur_ != nullptr);
    ARCHZKP_CHECK(ws1.active_ && ws1.d_b0_ != nullptr && ws1.d_q_cur_ != nullptr);
    if (ws0.d_u_cur_ == nullptr) {
        void* raw = nullptr;
        int dev = ws0.device_;
        check_cuda(pcs_gpu_arena_alloc(&raw, static_cast<size_t>(ws0.k_poly_ + 16ULL) * sizeof(ExtField),
                                       ws0.u_cur_bytes_, dev),
                   "malloc cs d_u_cur0");
        if (dev != ws0.device_) {
            pcs_gpu_arena_free(raw, ws0.u_cur_bytes_, dev);
            ws0.u_cur_bytes_ = 0;
            throw std::runtime_error("CudaCodeSwitchWorkspace: CUDA device mismatch on d_u_cur0");
        }
        ws0.d_u_cur_ = static_cast<ExtField*>(raw);
    }
    if (ws1.d_u_cur_ == nullptr) {
        void* raw = nullptr;
        int dev = ws1.device_;
        check_cuda(pcs_gpu_arena_alloc(&raw, static_cast<size_t>(ws1.k_poly_ + 16ULL) * sizeof(ExtField),
                                       ws1.u_cur_bytes_, dev),
                   "malloc cs d_u_cur1");
        if (dev != ws1.device_) {
            pcs_gpu_arena_free(raw, ws1.u_cur_bytes_, dev);
            ws1.u_cur_bytes_ = 0;
            throw std::runtime_error("CudaCodeSwitchWorkspace: CUDA device mismatch on d_u_cur1");
        }
        ws1.d_u_cur_ = static_cast<ExtField*>(raw);
    }
    combine_rows_with_blinders_to_device_fp_dual(
        prf_seed0, tree_id0, b_tail0, ws0.k_msg_, w_row0, ws0.d_u_cur_,
        prf_seed1, tree_id1, b_tail1, ws1.k_msg_, w_row1, ws1.d_u_cur_,
        data_fp_row_major, m_rows, k_data, d_data_opt, compact_source);
    const unsigned grid0 = static_cast<unsigned>(std::min<uint64_t>((ws0.k_poly_ + 255ULL) / 256ULL, 65535ULL));
    axpy_inplace_ext_kernel<<<grid0, 256>>>(ws0.d_b0_, lambda_init, static_cast<size_t>(ws0.k_poly_), ws0.d_u_cur_);
    check_cuda(cudaGetLastError(), "axpy_inplace_ext_kernel u0 fp dual0");
    const unsigned grid1 = static_cast<unsigned>(std::min<uint64_t>((ws1.k_poly_ + 255ULL) / 256ULL, 65535ULL));
    axpy_inplace_ext_kernel<<<grid1, 256>>>(ws1.d_b0_, lambda_init, static_cast<size_t>(ws1.k_poly_), ws1.d_u_cur_);
    check_cuda(cudaGetLastError(), "axpy_inplace_ext_kernel u0 fp dual1");
    const ExtField v0 = dev_dot_ext(ws0.d_u_cur_, ws0.d_q_cur_, static_cast<size_t>(ws0.k_data_));
    const ExtField v1 = dev_dot_ext(ws1.d_u_cur_, ws1.d_q_cur_, static_cast<size_t>(ws1.k_data_));
    return {v0, v1};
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
    return eval_device_poly_at_ext(d_b0_, k_poly_, z_static);
}

ExtField CudaCodeSwitchWorkspace::eval_u0_ood(ExtField z_ood) const {
    ARCHZKP_CHECK(active_ && d_u_cur_ != nullptr);
    return eval_device_poly_at_ext(d_u_cur_, k_poly_, z_ood);
}

void CudaCodeSwitchWorkspace::download_current_state(uint64_t l_cur,
                                                     std::vector<ExtField>& u_cur_out,
                                                     std::vector<ExtField>& q_cur_out) const {
    ARCHZKP_CHECK(active_);
    u_cur_out.resize(static_cast<size_t>(l_cur));
    q_cur_out.resize(static_cast<size_t>(l_cur));
    if (u_deinterleaved_) {
        ARCHZKP_CHECK(d_mat_ != nullptr && deinterleaved_f_ > 0U);
        const size_t F = static_cast<size_t>(deinterleaved_f_);
        const size_t ln = static_cast<size_t>(deinterleaved_l_next_);
        std::vector<ExtField> tmp(F * ln);
        d2h_fast(tmp.data(), d_mat_, tmp.size() * sizeof(ExtField), "D2H cs fallback u_deint");
        for (size_t c = 0; c < ln; ++c) {
            for (size_t s = 0; s < F; ++s) {
                const size_t idx = c * F + s;
                if (idx < static_cast<size_t>(l_cur)) {
                    u_cur_out[idx] = tmp[s * ln + c];
                }
            }
        }
    } else {
        ARCHZKP_CHECK(d_u_cur_ != nullptr);
        d2h_fast(u_cur_out.data(), d_u_cur_, static_cast<size_t>(l_cur) * sizeof(ExtField),
                 "D2H cs fallback u_cur");
    }
    if (q_deinterleaved_) {
        ARCHZKP_CHECK(d_q_alt_ != nullptr && deinterleaved_f_ > 0U);
        const size_t F = static_cast<size_t>(deinterleaved_f_);
        const size_t ln = static_cast<size_t>(deinterleaved_l_next_);
        std::vector<ExtField> tmp(F * ln);
        d2h_fast(tmp.data(), d_q_alt_, tmp.size() * sizeof(ExtField), "D2H cs fallback q_deint");
        for (size_t c = 0; c < ln; ++c) {
            for (size_t s = 0; s < F; ++s) {
                const size_t idx = c * F + s;
                if (idx < static_cast<size_t>(l_cur)) {
                    q_cur_out[idx] = tmp[s * ln + c];
                }
            }
        }
    } else {
        ARCHZKP_CHECK(d_q_cur_ != nullptr);
        d2h_fast(q_cur_out.data(), d_q_cur_, static_cast<size_t>(l_cur) * sizeof(ExtField),
                 "D2H cs fallback q_cur");
    }
}

void CudaCodeSwitchWorkspace::add_ood_pin(ExtField alpha_ood, ExtField z_ood) {
    ARCHZKP_CHECK(active_ && d_q_cur_ != nullptr);
    if (k_poly_ == 0ULL || alpha_ood.is_zero()) return;

    std::vector<ExtField> h_z_lo(1024);
    ExtField zp = ExtField::one();
    for (size_t i = 0; i < 1024; ++i) {
        h_z_lo[i] = zp;
        zp *= z_ood;
    }
    const ExtField z_step = zp;  // z_ood^1024

    const size_t n_hi = static_cast<size_t>((k_poly_ + 1023ULL) >> 10U);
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

    const unsigned grid = static_cast<unsigned>(std::min<uint64_t>((k_poly_ + 255ULL) / 256ULL, 65535ULL));
    add_geom_powers_ext_kernel<<<grid, 256>>>(d_q_cur_, k_poly_, d_z_lo.get(), d_z_hi.get());
    check_cuda(cudaGetLastError(), "add_geom_powers_ext_kernel");
    check_cuda(cudaDeviceSynchronize(), "sync add_ood_pin");
}

bool CudaCodeSwitchWorkspace::begin_fold_round(uint32_t fold_factor,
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
                                               std::vector<ExtField>& host_fold_coeffs_out) {
    ARCHZKP_CHECK(active_);
    const uint64_t l_next = k_next + b_next;
    const size_t f_elems = static_cast<size_t>(fold_factor) * static_cast<size_t>(l_next);
    const size_t mat_elems = (static_cast<size_t>(fold_factor) + 1ULL) * static_cast<size_t>(l_next);
    ARCHZKP_CHECK(f_elems >= static_cast<size_t>(l_cur));
    const size_t pad_cnt = f_elems - static_cast<size_t>(l_cur);
    ARCHZKP_CHECK(pad_cnt <= 16ULL && q_pad_tail.size() == pad_cnt);

    auto launch_deinterleave = [&](const ExtField* src, ExtField* dst) {
        if (fold_factor <= 16U && is_pow2_u64(fold_factor)) {
            const uint32_t log_f = log2_exact_u64(fold_factor);
            const size_t num_tiles = static_cast<size_t>((l_next + 15ULL) >> 4U);
            const unsigned grid = static_cast<unsigned>(std::min<size_t>(num_tiles, 65535ULL));
            cs_deinterleave_single_tiled16_kernel<<<grid, 256>>>(
                src, static_cast<size_t>(l_next), log_f, dst);
            check_cuda(cudaGetLastError(), "cs_deinterleave_single_tiled16_kernel");
        } else {
            const unsigned grid = static_cast<unsigned>(std::min<size_t>((f_elems + 255ULL) / 256ULL, 65535ULL));
            cs_deinterleave_single_generic_kernel<<<grid, 256>>>(
                src, static_cast<size_t>(l_next), fold_factor, dst);
            check_cuda(cudaGetLastError(), "cs_deinterleave_single_generic_kernel");
        }
    };

    // 1. Deinterleave u_cur -> d_mat_[0..F-1], generate B^(r) at d_mat_[F], and IMMEDIATELY free d_u_cur_.
    //    (Idempotent on retry if a prior call returned false after deinterleaving!)
    if (!u_deinterleaved_) {
        ARCHZKP_CHECK(d_u_cur_ != nullptr);
        ARCHZKP_CHECK((static_cast<size_t>(l_cur) + pad_cnt) * sizeof(ExtField) <= u_cur_bytes_);
        if (mat_hold_ != nullptr) {
            (void)cudaStreamSynchronize(0);
            mat_hold_.reset();
            d_mat_ = nullptr;
            mat_cap_ = 0;
            mat_bytes_ = 0;
        }
        const size_t need_mat = mat_elems * sizeof(ExtField);
        if (cuda_query_free_vram_bytes() < need_mat + (256ULL << 20)) {
            return false;
        }
        void* raw = nullptr;
        int dev = device_;
        size_t alloc_b = 0;
        if (pcs_gpu_arena_alloc(&raw, need_mat, alloc_b, dev) != cudaSuccess || dev != device_) {
            if (raw != nullptr) pcs_gpu_arena_free(raw, alloc_b, dev);
            return false;
        }
        mat_hold_ = make_gpu_buf_shared(raw, alloc_b, dev);
        d_mat_ = static_cast<ExtField*>(raw);
        mat_cap_ = mat_elems;
        mat_bytes_ = alloc_b;

        if (pad_cnt > 0) {
            check_cuda(cudaMemset(d_u_cur_ + static_cast<size_t>(l_cur), 0, pad_cnt * sizeof(ExtField)),
                       "memset cs u_cur pad");
        }
        launch_deinterleave(d_u_cur_, d_mat_);
        const KeyedBlake3Init ks = make_keyed_blake3_init(hedged_session_seed);
        const unsigned bgrid = static_cast<unsigned>(std::min<uint64_t>((l_next + 255ULL) / 256ULL, 65535ULL));
        fill_ext_stream_blinders_kernel<<<bgrid, 256>>>(
            ks, br_stream, 0ULL, l_next, d_mat_ + f_elems);
        check_cuda(cudaGetLastError(), "fill_ext_stream_blinders_kernel cs B_r");

        check_cuda(cudaStreamSynchronize(0), "sync cs u deinterleave");
        pcs_gpu_arena_free(d_u_cur_, u_cur_bytes_, device_);
        d_u_cur_ = nullptr;
        u_cur_bytes_ = 0;
        u_deinterleaved_ = true;
        deinterleaved_f_ = fold_factor;
        deinterleaved_l_next_ = l_next;
    } else {
        ARCHZKP_CHECK(d_mat_ != nullptr && deinterleaved_f_ == fold_factor && deinterleaved_l_next_ == l_next);
    }

    // 2. Deinterleave q_cur -> d_q_alt_[0..F-1] and IMMEDIATELY free d_q_cur_.
    //    Reclaims both d_u_cur_ and d_q_cur_ (3.22 GiB on Tree 1) before aux tree commit!
    if (!q_deinterleaved_) {
        ARCHZKP_CHECK(d_q_cur_ != nullptr);
        ARCHZKP_CHECK((static_cast<size_t>(l_cur) + pad_cnt) * sizeof(ExtField) <= q_cur_bytes_);
        if (q_alt_cap_ < f_elems) {
            if (d_q_alt_ != nullptr) {
                (void)cudaStreamSynchronize(0);
                pcs_gpu_arena_free(d_q_alt_, q_alt_bytes_, device_);
                d_q_alt_ = nullptr;
                q_alt_cap_ = 0;
                q_alt_bytes_ = 0;
            }
            const size_t need_q = f_elems * sizeof(ExtField);
            if (cuda_query_free_vram_bytes() < need_q + (256ULL << 20)) {
                return false;
            }
            void* raw_q = nullptr;
            int dev_q = device_;
            if (pcs_gpu_arena_alloc(&raw_q, need_q, q_alt_bytes_, dev_q) != cudaSuccess || dev_q != device_) {
                if (raw_q != nullptr) pcs_gpu_arena_free(raw_q, q_alt_bytes_, dev_q);
                d_q_alt_ = nullptr;
                q_alt_bytes_ = 0;
                return false;
            }
            d_q_alt_ = static_cast<ExtField*>(raw_q);
            q_alt_cap_ = f_elems;
        }
        if (pad_cnt > 0) {
            check_cuda(cudaMemcpy(d_q_cur_ + static_cast<size_t>(l_cur), q_pad_tail.data(),
                                  pad_cnt * sizeof(ExtField), cudaMemcpyHostToDevice),
                       "H2D cs q_pad_tail");
        }
        launch_deinterleave(d_q_cur_, d_q_alt_);
        check_cuda(cudaStreamSynchronize(0), "sync cs q deinterleave");
        pcs_gpu_arena_free(d_q_cur_, q_cur_bytes_, device_);
        d_q_cur_ = nullptr;
        q_cur_bytes_ = 0;
        q_deinterleaved_ = true;
    } else {
        ARCHZKP_CHECK(d_q_alt_ != nullptr && deinterleaved_f_ == fold_factor && deinterleaved_l_next_ == l_next);
    }

    if (d_u_alt_ != nullptr) {
        pcs_gpu_arena_free(d_u_alt_, u_alt_bytes_, device_);
        d_u_alt_ = nullptr;
        u_alt_cap_ = 0;
        u_alt_bytes_ = 0;
    }

    // 3. Commit fold tree DIRECTLY from d_mat_ in-VRAM with coset-folded tail (k_next, b_next)!
    fold_commit_out = GpuCommitResult{};
    if (!cuda_commit_aux_tree_ext(fold_tree_tag, fold_factor + 1U, k_next, b_next, rate_inv,
                                  hedged_session_seed, {}, d_mat_, {},
                                  /*allow_gpu_resident_tree=*/true, fold_commit_out, keep_reserve)) {
        fold_commit_out = GpuCommitResult{};
        return false;
    }

    // 4. Allocate slim ping-pong buffers AFTER aux commit frees its 3*mat scratch!
    //    Step b=0 reads directly from d_mat_[0..F-1] (zero 1.61 GiB D2D copy!) and writes F/2 rows to d_u_cur_/d_q_cur_.
    const size_t cur_cap = std::max<size_t>(
        static_cast<size_t>(l_next) + 16ULL,
        static_cast<size_t>(fold_factor >> 1U) * static_cast<size_t>(l_next));
    const size_t u_alt_need = (fold_factor >= 4U)
        ? (static_cast<size_t>(fold_factor >> 2U) * static_cast<size_t>(l_next))
        : 0ULL;
    {
        void* raw_u = nullptr;
        int dev_u = device_;
        if (pcs_gpu_arena_alloc(&raw_u, cur_cap * sizeof(ExtField), u_cur_bytes_, dev_u) != cudaSuccess || dev_u != device_) {
            if (raw_u != nullptr) pcs_gpu_arena_free(raw_u, u_cur_bytes_, dev_u);
            u_cur_bytes_ = 0;
            fold_commit_out = GpuCommitResult{};
            return false;
        }
        d_u_cur_ = static_cast<ExtField*>(raw_u);
    }
    {
        void* raw_q = nullptr;
        int dev_q = device_;
        if (pcs_gpu_arena_alloc(&raw_q, cur_cap * sizeof(ExtField), q_cur_bytes_, dev_q) != cudaSuccess || dev_q != device_) {
            if (raw_q != nullptr) pcs_gpu_arena_free(raw_q, q_cur_bytes_, dev_q);
            q_cur_bytes_ = 0;
            pcs_gpu_arena_free(d_u_cur_, u_cur_bytes_, device_);
            d_u_cur_ = nullptr;
            u_cur_bytes_ = 0;
            fold_commit_out = GpuCommitResult{};
            return false;
        }
        d_q_cur_ = static_cast<ExtField*>(raw_q);
    }
    if (u_alt_need > 0ULL) {
        void* raw_ua = nullptr;
        int dev_ua = device_;
        if (pcs_gpu_arena_alloc(&raw_ua, u_alt_need * sizeof(ExtField), u_alt_bytes_, dev_ua) != cudaSuccess || dev_ua != device_) {
            if (raw_ua != nullptr) pcs_gpu_arena_free(raw_ua, u_alt_bytes_, dev_ua);
            u_alt_bytes_ = 0;
            pcs_gpu_arena_free(d_u_cur_, u_cur_bytes_, device_);
            d_u_cur_ = nullptr;
            u_cur_bytes_ = 0;
            pcs_gpu_arena_free(d_q_cur_, q_cur_bytes_, device_);
            d_q_cur_ = nullptr;
            q_cur_bytes_ = 0;
            fold_commit_out = GpuCommitResult{};
            return false;
        }
        d_u_alt_ = static_cast<ExtField*>(raw_ua);
        u_alt_cap_ = u_alt_need;
    }

    // 5. Save d_mat_ snapshot for Step 4 open_columns (zero-copy shared ownership when VRAM permits, else D2H!).
    gpu_fold_coeffs_out.reset();
    host_fold_coeffs_out.clear();
    const uint64_t mat_bytes = mat_elems * sizeof(ExtField);
    const uint64_t free_after_round = static_cast<uint64_t>(cuda_query_free_vram_bytes()) +
                                      static_cast<uint64_t>(u_alt_bytes_) +
                                      static_cast<uint64_t>(q_alt_bytes_);
    if (free_after_round >= std::max<uint64_t>(4ULL << 30, keep_reserve)) {
        gpu_fold_coeffs_out = mat_hold_;
    } else {
        host_fold_coeffs_out.resize(mat_elems);
        d2h_fast(host_fold_coeffs_out.data(), d_mat_, mat_bytes, "D2H cs saved fold_coeffs");
    }

    u_deinterleaved_ = false;
    q_deinterleaved_ = false;
    u_in_mat_ = true;
    u_in_alt_ = false;
    q_in_alt_ = true;
    return true;
}

void CudaCodeSwitchWorkspace::fold_sc_evals(uint32_t cur_rows,
                                            uint64_t l_next,
                                            ExtField& h0_out,
                                            ExtField& h1_out,
                                            ExtField& h2_out) {
    const uint32_t half = cur_rows >> 1U;
    const ExtField* u_src = u_in_mat_ ? d_mat_ : (u_in_alt_ ? d_u_alt_ : d_u_cur_);
    const ExtField* q_src = q_in_alt_ ? d_q_alt_ : d_q_cur_;
    const uint32_t grid = static_cast<uint32_t>(std::min<uint64_t>((l_next + 255ULL) / 256ULL, 512ULL));
    DeviceBuf<ExtField> d_part(static_cast<size_t>(grid) * 3ULL, "malloc cs sc partials");
    cs_fold_sc_evals_kernel<<<grid, 256>>>(u_src, q_src, half, static_cast<size_t>(l_next), d_part.get());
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

void CudaCodeSwitchWorkspace::fold_sc_step(uint32_t cur_rows, uint64_t l_next, ExtField gb) {
    const uint32_t half = cur_rows >> 1U;
    const ExtField* u_src = u_in_mat_ ? d_mat_ : (u_in_alt_ ? d_u_alt_ : d_u_cur_);
    const ExtField* q_src = q_in_alt_ ? d_q_alt_ : d_q_cur_;
    ExtField* u_dst = (u_in_mat_ || u_in_alt_) ? d_u_cur_ : d_u_alt_;
    ExtField* q_dst = q_in_alt_ ? d_q_cur_ : d_q_alt_;
    const unsigned grid = static_cast<unsigned>(std::min<uint64_t>((l_next + 255ULL) / 256ULL, 65535ULL));
    cs_fold_rows_kernel<<<grid, 256>>>(u_src, q_src, half, static_cast<size_t>(l_next), gb, u_dst, q_dst);
    check_cuda(cudaGetLastError(), "cs_fold_rows_kernel");
    if (u_in_mat_) {
        u_in_mat_ = false;
        u_in_alt_ = false;
    } else {
        u_in_alt_ = !u_in_alt_;
    }
    q_in_alt_ = !q_in_alt_;
}

ExtField CudaCodeSwitchWorkspace::compute_tau_r(uint32_t fold_factor, uint64_t l_next) {
    const ExtField* b_r = d_mat_ + static_cast<size_t>(fold_factor) * static_cast<size_t>(l_next);
    const ExtField* q_row0 = q_in_alt_ ? d_q_alt_ : d_q_cur_;
    return dev_dot_ext(b_r, q_row0, static_cast<size_t>(l_next));
}

void CudaCodeSwitchWorkspace::finish_fold_round(uint32_t fold_factor, uint64_t l_next, ExtField lam_r) {
    const ExtField* b_r = d_mat_ + static_cast<size_t>(fold_factor) * static_cast<size_t>(l_next);
    const ExtField* u_row0 = u_in_mat_ ? d_mat_ : (u_in_alt_ ? d_u_alt_ : d_u_cur_);
    const ExtField* q_row0 = q_in_alt_ ? d_q_alt_ : d_q_cur_;
    const unsigned grid = static_cast<unsigned>(std::min<uint64_t>((l_next + 255ULL) / 256ULL, 65535ULL));
    if (u_row0 == d_u_cur_) {
        axpy_inplace_ext_kernel<<<grid, 256>>>(b_r, lam_r, static_cast<size_t>(l_next), d_u_cur_);
        check_cuda(cudaGetLastError(), "axpy_inplace_ext_kernel finish_fold_round");
    } else {
        axpy_ext_kernel<<<grid, 256>>>(b_r, u_row0, lam_r, static_cast<size_t>(l_next), d_u_cur_);
        check_cuda(cudaGetLastError(), "axpy_ext_kernel finish_fold_round");
    }
    if (q_row0 != d_q_cur_) {
        check_cuda(cudaMemcpy(d_q_cur_, q_row0, static_cast<size_t>(l_next) * sizeof(ExtField), cudaMemcpyDeviceToDevice),
                   "D2D cs q_row0 -> d_q_cur");
    }
    check_cuda(cudaStreamSynchronize(0), "sync finish_fold_round");
    mat_hold_.reset();
    d_mat_ = nullptr;
    mat_cap_ = 0;
    mat_bytes_ = 0;
    if (d_u_alt_ != nullptr) {
        pcs_gpu_arena_free(d_u_alt_, u_alt_bytes_, device_);
        d_u_alt_ = nullptr;
        u_alt_cap_ = 0;
        u_alt_bytes_ = 0;
    }
    if (d_q_alt_ != nullptr) {
        pcs_gpu_arena_free(d_q_alt_, q_alt_bytes_, device_);
        d_q_alt_ = nullptr;
        q_alt_cap_ = 0;
        q_alt_bytes_ = 0;
    }
    u_in_mat_ = false;
    u_in_alt_ = false;
    q_in_alt_ = false;
}

void CudaCodeSwitchWorkspace::extract_base(uint64_t l_base,
                                           std::vector<ExtField>& base_poly_out,
                                           std::vector<ExtField>& q_base_out) {
    base_poly_out.resize(static_cast<size_t>(l_base));
    q_base_out.resize(static_cast<size_t>(l_base));
    check_cuda(cudaMemcpy(base_poly_out.data(), d_u_cur_, static_cast<size_t>(l_base) * sizeof(ExtField),
                          cudaMemcpyDeviceToHost),
               "D2H cs base_poly");
    check_cuda(cudaMemcpy(q_base_out.data(), d_q_cur_, static_cast<size_t>(l_base) * sizeof(ExtField),
                          cudaMemcpyDeviceToHost),
               "D2H cs q_base");
}

void CudaCodeSwitchWorkspace::open_b0_columns(std::span<const Fp> eval_xs, std::span<ExtField> out_evals) const {
    ARCHZKP_CHECK(active_ && d_b0_ != nullptr);
    cuda_eval_rows_ext_device(d_b0_, 1ULL, k_poly_, eval_xs, out_evals);
}

void CudaCodeSwitchWorkspace::download_b0(std::vector<ExtField>& b0_out) const {
    ARCHZKP_CHECK(active_ && d_b0_ != nullptr);
    b0_out.resize(static_cast<size_t>(k_poly_));
    d2h_fast(b0_out.data(), d_b0_, static_cast<size_t>(k_poly_) * sizeof(ExtField), "D2H cs d_b0 fallback");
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
    const StreamedB0OpenSpec spec{cap_depth, col_indices, col_salts, &opening_out};
    const bool ok = cuda_commit_aux_b0_b1_ext_internal(
        tree_tag, k_msg_, b_tail_, k_zk, rate_inv, hedged_session_seed,
        {}, d_b0_, b1_cw, {}, /*allow_gpu_resident_tree=*/false, res,
        /*min_free_after_keep_gpu=*/0ULL, /*allow_drop_tree_nodes=*/true, &spec);
    if (!ok) {
        return false;
    }
    ARCHZKP_CHECK(res.root == expected_root);
    return true;
}

}  // namespace archzkp::cuda

namespace archzkp {

void CompactFpRowSource::DeviceRead::mark_cuda_work() {
    int device = 0;
    cuda::check_cuda(cudaGetDevice(&device), "get compact read device");
    mark_cuda_work(device);
}

bool CompactFpRowSource::try_promote_compact_to_device(size_t min_free_headroom_bytes) const {
    return try_promote_compact_range_to_device(0, m_rows_ * k_data_, min_free_headroom_bytes);
}

bool CompactFpRowSource::try_promote_compact_range_to_device(
        size_t offset, size_t count, size_t min_free_headroom_bytes) const {
    struct PendingSegment {
        Segment* segment;
        uintptr_t begin;
        uintptr_t end;
        const void* device_bytes = nullptr;
        std::shared_ptr<void> owner;
        size_t upload_index = 0;
    };
    struct Upload {
        uintptr_t begin;
        uintptr_t end;
        std::shared_ptr<void> owner;
    };

    try {
        const auto range = segments_in_range(offset, count);
        if (range.empty()) return true;
        std::lock_guard lock(residency_->mutex);
        auto& resident_segments = residency_->segments;
        const size_t first = static_cast<size_t>(range.data() - segments_.data());
        std::vector<PendingSegment> pending;
        for (auto& segment : std::span<Segment>(resident_segments).subspan(first, range.size())) {
            if (segment.codec == Codec::IMPLICIT_ZERO || segment.device_bytes) continue;
            const auto begin = reinterpret_cast<uintptr_t>(segment.bytes.data());
            pending.push_back({&segment, begin, begin + segment.bytes.size(), nullptr, {}, 0});
        }
        if (pending.empty()) return true;
        std::sort(pending.begin(), pending.end(), [](const auto& a, const auto& b) {
            return a.begin < b.begin;
        });

        std::vector<Upload> uploads;
        for (auto& item : pending) {
            // In particular, Setup's two packed limbs can share the signed weight allocation.
            for (const auto& resident : resident_segments) {
                if (!resident.device_bytes || resident.bytes.empty()) continue;
                const auto begin = reinterpret_cast<uintptr_t>(resident.bytes.data());
                if (item.begin >= begin && item.end - begin <= resident.bytes.size()) {
                    item.device_bytes = static_cast<const uint8_t*>(resident.device_bytes) + (item.begin - begin);
                    item.owner = resident.device_owner;
                    break;
                }
            }
            if (item.device_bytes) continue;

            // Coalesce overlapping host intervals even when the codecs or logical offsets differ.
            if (uploads.empty() || item.begin >= uploads.back().end) {
                uploads.push_back({item.begin, item.end, {}});
            } else {
                uploads.back().end = std::max(uploads.back().end, item.end);
            }
            item.upload_index = uploads.size() - 1;
        }

        const size_t free = cuda::cuda_query_free_vram_bytes_with_reclaim(0);
        if (free < min_free_headroom_bytes) return false;
        size_t available = free - min_free_headroom_bytes;
        for (const auto& upload : uploads) {
            const size_t bytes = upload.end - upload.begin;
            if (bytes > available) return false;
            available -= bytes;
        }
        if (!uploads.empty()) {
            cuda::ScopedCudaStream stream;
            cuda::StreamPairSyncGuard sync_guard{stream.get(), nullptr};
            for (auto& upload : uploads) {
                const size_t bytes = upload.end - upload.begin;
                cuda::DeviceBuf<uint8_t> device(bytes, "malloc compact device cache");
                cuda::StreamPairSyncGuard item_sync{stream.get(), nullptr};
                cuda::h2d_fast_stream(device.get(), reinterpret_cast<const void*>(upload.begin), bytes,
                                      stream.get(), "upload compact device cache");
                std::shared_ptr<void> inner = device.release_shared();
                void* const raw_ptr = inner.get();
                const void* src_tag = static_cast<const void*>(this);
                {
                    auto& reg = cuda::promoted_compact_registry();
                    std::lock_guard<std::mutex> lk(reg.mu);
                    reg.live[raw_ptr] = {src_tag, static_cast<uint64_t>(bytes)};
                }
                upload.owner = std::shared_ptr<void>(
                    raw_ptr, [inner = std::move(inner), raw_ptr](void*) mutable noexcept {
                        {
                            auto& reg = cuda::promoted_compact_registry();
                            std::lock_guard<std::mutex> lk(reg.mu);
                            reg.live.erase(raw_ptr);
                        }
                        inner.reset();
                    });
                item_sync.release();
            }
            cuda::check_cuda(cudaStreamSynchronize(stream.get()), "complete compact device promotion");
            sync_guard.release();
        }

        // Every transfer has completed. Publish the immutable backing as one metadata update.
        for (auto& item : pending) {
            if (!item.device_bytes) {
                const auto& upload = uploads[item.upload_index];
                item.device_bytes = static_cast<const uint8_t*>(upload.owner.get()) + (item.begin - upload.begin);
                item.owner = upload.owner;
            }
            item.segment->device_owner = std::move(item.owner);
            item.segment->device_bytes = item.device_bytes;
        }
        return true;
    } catch (const std::exception&) {
        return false;
    }
}

}  // namespace archzkp
