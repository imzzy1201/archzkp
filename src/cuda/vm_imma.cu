#include "archzkp/vm/vm.hpp"
#include "archzkp/pcs/pcs.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <vector>

#if defined(__linux__)
#include <sys/mman.h>
#endif

#if defined(__AVX512F__) || defined(__AVX2__) || defined(__SSE2__)
#include <immintrin.h>
#endif

namespace archzkp {

namespace {

inline void cuda_check(cudaError_t err, const char* expr, const char* file, int line) {
    if (err != cudaSuccess) {
        (void)cudaGetLastError();
        std::ostringstream oss;
        oss << "CUDA error (" << cudaGetErrorString(err) << ") at " << file << ":" << line << " in " << expr;
        throw std::runtime_error(oss.str());
    }
}

#define AZKP_CUDA_CHECK(call) cuda_check((call), #call, __FILE__, __LINE__)

inline constexpr uint32_t NORM_GRP_SINK_BUCKETS = 256U;
inline constexpr uint32_t IDLE_SINK_BUCKETS = 8192U;
inline constexpr size_t   ACC_LIN_GPU_BUDGET_BYTES = 512ULL << 20;     // Min guaranteed budget for resident d_Acc_lin
inline constexpr size_t   ACC_LIN_GPU_MAX_BYTES = 4096ULL << 20;       // Max dynamic resident d_Acc_lin when ample VRAM is free
inline constexpr size_t   STAGE_SLOT_CAP_BYTES = 128ULL << 20;         // 128 MiB per double-buffer slot (256 MiB total)
inline constexpr uint32_t DECODE_ATTN_SPLIT_J = 8U;

// V3.1 default: skip idle container slots in run_batch_witness (preserving bit-exact canonical idle values).
// Set ARCHZKP_STRICT_G8_TIMING=1 to force full constant-work G8 idle complement execution; read live per call
// so unit tests can toggle ARCHZKP_STRICT_G8_TIMING in-process for bit-exact parity checks.
inline bool strict_g8_timing_enabled() noexcept {
    const char* env = std::getenv("ARCHZKP_STRICT_G8_TIMING");
    return env != nullptr && std::strcmp(env, "1") == 0;
}

inline bool vm_profile_enabled() noexcept {
    static const bool enabled = []() noexcept {
        const char* env = std::getenv("ARCHZKP_PROFILE");
        return env != nullptr && env[0] != '\0' && std::strcmp(env, "0") != 0;
    }();
    return enabled;
}

inline size_t align_up_256(size_t n) noexcept {
    return (n + 255ULL) & ~255ULL;
}

template <typename T>
struct DeviceBuf {
    T* ptr = nullptr;
    size_t count = 0;

    DeviceBuf() = default;
    ~DeviceBuf() { free(); }
    DeviceBuf(const DeviceBuf&) = delete;
    DeviceBuf& operator=(const DeviceBuf&) = delete;
    DeviceBuf(DeviceBuf&& other) noexcept : ptr(other.ptr), count(other.count) {
        other.ptr = nullptr;
        other.count = 0;
    }
    DeviceBuf& operator=(DeviceBuf&& other) noexcept {
        if (this != &other) {
            free();
            ptr = other.ptr;
            count = other.count;
            other.ptr = nullptr;
            other.count = 0;
        }
        return *this;
    }

    void alloc(size_t n) {
        free();
        if (n == 0) return;
        AZKP_CUDA_CHECK(cudaMalloc(&ptr, n * sizeof(T)));
        count = n;
    }

    void ensure(size_t n) {
        if (n > count) {
            alloc(n);
        }
    }

    void upload(const std::vector<T>& host) {
        if (host.empty()) {
            free();
            return;
        }
        if (count != host.size()) {
            alloc(host.size());
        }
        AZKP_CUDA_CHECK(cudaMemcpy(ptr, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice));
    }

    void upload_raw(const T* host_ptr, size_t n) {
        if (n == 0) {
            free();
            return;
        }
        if (count != n) {
            alloc(n);
        }
        AZKP_CUDA_CHECK(cudaMemcpy(ptr, host_ptr, n * sizeof(T), cudaMemcpyHostToDevice));
    }

    void zero() {
        if (ptr && count > 0) {
            AZKP_CUDA_CHECK(cudaMemset(ptr, 0, count * sizeof(T)));
        }
    }

    void free() {
        if (ptr) {
            cudaFree(ptr);
            ptr = nullptr;
            count = 0;
        }
    }
};

template <typename T>
struct PinnedBuf {
    T* ptr = nullptr;
    size_t count = 0;

    PinnedBuf() = default;
    ~PinnedBuf() { free(); }
    PinnedBuf(const PinnedBuf&) = delete;
    PinnedBuf& operator=(const PinnedBuf&) = delete;

    void ensure(size_t n) {
        if (n <= count) return;
        free();
        if (n == 0) return;
        AZKP_CUDA_CHECK(cudaHostAlloc(&ptr, n * sizeof(T), cudaHostAllocDefault));
        count = n;
    }

    void free() {
        if (ptr) {
            cudaFreeHost(ptr);
            ptr = nullptr;
            count = 0;
        }
    }
};

// Lightweight persistent host worker pool for overlapping parallel vector::resize(),
// parallel pinned-to-pageable memory copies, and host witness expansions with GPU execution.
class HostThreadPool {
public:
    static uint32_t detect_effective_cpus() {
        uint32_t hw = std::thread::hardware_concurrency();
        if (hw == 0U) hw = 4U;
#if defined(__linux__)
        // Respect Linux cgroup v2 cpu.max or cgroup v1 cfs_quota_us so worker threads
        // never trigger CFS throttling stalls inside containerized hosts.
        uint32_t quota_cpus = hw;
        if (FILE* f = std::fopen("/sys/fs/cgroup/cpu.max", "r")) {
            char qbuf[64] = {};
            long long period = 0;
            if (std::fscanf(f, "%63s %lld", qbuf, &period) == 2 && period > 0 && std::strcmp(qbuf, "max") != 0) {
                const long long quota = std::atoll(qbuf);
                if (quota > 0) {
                    const uint32_t qc = static_cast<uint32_t>(quota / period);
                    if (qc >= 1U && qc < quota_cpus) quota_cpus = qc;
                }
            }
            std::fclose(f);
        } else if (FILE* fq = std::fopen("/sys/fs/cgroup/cpu/cpu.cfs_quota_us", "r")) {
            long long quota = -1;
            long long period = 100000;
            if (std::fscanf(fq, "%lld", &quota) == 1 && quota > 0) {
                if (FILE* fp = std::fopen("/sys/fs/cgroup/cpu/cpu.cfs_period_us", "r")) {
                    if (std::fscanf(fp, "%lld", &period) != 1) {
                        period = 100000;
                    }
                    std::fclose(fp);
                }
                if (period > 0) {
                    const uint32_t qc = static_cast<uint32_t>(quota / period);
                    if (qc >= 1U && qc < quota_cpus) quota_cpus = qc;
                }
            }
            std::fclose(fq);
        }
        if (quota_cpus >= 16U) {
            return std::min<uint32_t>(quota_cpus - 4U, 48U);
        }
        return std::min<uint32_t>(quota_cpus, 48U);
#else
        return std::min<uint32_t>(hw, 48U);
#endif
    }

    explicit HostThreadPool(uint32_t num_threads = 0U) {
        if (num_threads == 0U) {
            num_threads = detect_effective_cpus();
        }
        if (num_threads < 1U) num_threads = 1U;
        n_threads_ = num_threads;
        if (n_threads_ > 1U) {
            workers_.reserve(n_threads_ - 1U);
            for (uint32_t t = 1U; t < n_threads_; ++t) {
                workers_.emplace_back([this, t]() { worker_loop(t); });
            }
        }
    }

    ~HostThreadPool() {
        if (!workers_.empty()) {
            stop_.store(true, std::memory_order_release);
            gen_.fetch_add(1U, std::memory_order_seq_cst);
            gen_.notify_all();
            for (auto& w : workers_) {
                if (w.joinable()) w.join();
            }
        }
    }

    HostThreadPool(const HostThreadPool&) = delete;
    HostThreadPool& operator=(const HostThreadPool&) = delete;

    // Synchronous parallel_for over [0, count) with optional thread cap
    template <typename Fn>
    void parallel_for_capped(size_t count, uint32_t max_threads, Fn&& fn) {
        if (count == 0) return;
        const uint32_t cap = std::min<uint32_t>(n_threads_, std::max<uint32_t>(1U, max_threads));
        if (cap <= 1U || count == 1U) {
            fn(0U, count);
            return;
        }
        const uint32_t active = static_cast<uint32_t>(std::min<size_t>(cap, count));
        auto task = [&](uint32_t tid) {
            const size_t begin = (count * tid) / active;
            const size_t end = (count * (tid + 1U)) / active;
            if (begin < end) fn(begin, end);
        };
        run_sync(task, active);
    }

    // Synchronous parallel_for over [0, count)
    template <typename Fn>
    void parallel_for(size_t count, Fn&& fn) {
        parallel_for_capped(count, n_threads_, std::forward<Fn>(fn));
    }

    // Launch up to max_threads indexed workers calling fn(tid, active) in a single persistent dispatch
    template <typename Fn>
    void run_indexed(uint32_t max_threads, Fn&& fn) {
        const uint32_t active = std::min<uint32_t>(n_threads_, std::max<uint32_t>(1U, max_threads));
        if (active <= 1U) {
            fn(0U, 1U);
            return;
        }
        auto task = [&](uint32_t tid) { fn(tid, active); };
        run_sync(task, active);
    }

    // Execute a list of independent void() tasks in parallel (dynamic atomic work-stealing)
    void run_tasks(const std::vector<std::function<void()>>& tasks, uint32_t max_threads = 0U) {
        if (tasks.empty()) return;
        const uint32_t cap = (max_threads == 0U) ? n_threads_ : std::min<uint32_t>(n_threads_, max_threads);
        if (cap <= 1U || tasks.size() == 1U) {
            for (const auto& f : tasks) f();
            return;
        }
        const uint32_t active = static_cast<uint32_t>(std::min<size_t>(cap, tasks.size()));
        std::atomic<size_t> next_idx{0};
        const size_t n = tasks.size();
        auto worker = [&](uint32_t) {
            for (;;) {
                const size_t i = next_idx.fetch_add(1, std::memory_order_relaxed);
                if (i >= n) break;
                tasks[i]();
            }
        };
        run_sync(worker, active);
    }

private:
    static inline void cpu_pause() noexcept {
#if defined(__SSE2__)
        _mm_pause();
#endif
    }

    // Zero-mutex C++20 atomic Dekker spin-then-futex barrier (< 5 us wakeup vs ~1.5 ms mutex+cv!)
    void run_sync(const std::function<void(uint32_t)>& fn, uint32_t active) {
        if (workers_.empty() || active <= 1U) {
            fn(0U);
            return;
        }
        cur_fn_ = &fn;
        worker_ex_ = nullptr;
        active_limit_.store(active, std::memory_order_relaxed);
        remaining_.store(static_cast<uint32_t>(workers_.size()), std::memory_order_release);
        gen_.fetch_add(1U, std::memory_order_seq_cst);
        if (parked_.load(std::memory_order_seq_cst) > 0U) {
            gen_.notify_all();
        }

        std::exception_ptr main_ex = nullptr;
        try {
            fn(0U);
        } catch (...) {
            main_ex = std::current_exception();
        }

        uint32_t rem = remaining_.load(std::memory_order_acquire);
        for (int s = 0; rem != 0U && s < 4000; ++s) {
            cpu_pause();
            rem = remaining_.load(std::memory_order_acquire);
        }
        while (rem != 0U) {
            remaining_.wait(rem, std::memory_order_acquire);
            rem = remaining_.load(std::memory_order_acquire);
        }
        cur_fn_ = nullptr;
        std::exception_ptr w_ex = worker_ex_;
        if (main_ex) std::rethrow_exception(main_ex);
        if (w_ex) std::rethrow_exception(w_ex);
    }

    void worker_loop(uint32_t tid) {
        uint32_t seen_gen = 0U;
        for (;;) {
            uint32_t cur_gen = gen_.load(std::memory_order_acquire);
            for (int s = 0; cur_gen == seen_gen && s < 4000; ++s) {
                cpu_pause();
                cur_gen = gen_.load(std::memory_order_acquire);
            }
            if (cur_gen == seen_gen) {
                parked_.fetch_add(1U, std::memory_order_seq_cst);
                cur_gen = gen_.load(std::memory_order_seq_cst);
                while (cur_gen == seen_gen) {
                    gen_.wait(seen_gen, std::memory_order_acquire);
                    cur_gen = gen_.load(std::memory_order_acquire);
                }
                parked_.fetch_sub(1U, std::memory_order_release);
            }
            seen_gen = cur_gen;
            if (stop_.load(std::memory_order_acquire)) return;

            if (tid < active_limit_.load(std::memory_order_relaxed)) {
                const auto* fn = cur_fn_;
                try {
                    if (fn) (*fn)(tid);
                } catch (...) {
                    std::lock_guard<std::mutex> lk(ex_mu_);
                    if (!worker_ex_) worker_ex_ = std::current_exception();
                }
            }
            if (remaining_.fetch_sub(1U, std::memory_order_acq_rel) == 1U) {
                remaining_.notify_one();
            }
        }
    }

    uint32_t n_threads_ = 1U;
    std::vector<std::thread> workers_;
    std::mutex ex_mu_;
    const std::function<void(uint32_t)>* cur_fn_ = nullptr;
    std::exception_ptr worker_ex_ = nullptr;
    alignas(64) std::atomic<uint32_t> gen_{0U};
    alignas(64) std::atomic<uint32_t> remaining_{0U};
    alignas(64) std::atomic<uint32_t> parked_{0U};
    std::atomic<uint32_t> active_limit_{1U};
    std::atomic<bool> stop_{false};
};

// Persistent 1-thread asynchronous task slot (overlaps strict std::vector::resize with GPU D2H!)
class PersistentAsyncSlot {
public:
    PersistentAsyncSlot() : worker_([this]() { loop(); }) {}
    ~PersistentAsyncSlot() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
        }
        cv_.notify_one();
        if (worker_.joinable()) worker_.join();
    }
    PersistentAsyncSlot(const PersistentAsyncSlot&) = delete;
    PersistentAsyncSlot& operator=(const PersistentAsyncSlot&) = delete;

    void launch(std::function<void()> fn) {
        {
            std::unique_lock<std::mutex> lk(mu_);
            cv_done_.wait(lk, [this]() { return !busy_; });
            fn_ = std::move(fn);
            ex_ = nullptr;
            busy_ = true;
        }
        cv_.notify_one();
    }

    void wait() {
        std::exception_ptr ex = nullptr;
        {
            std::unique_lock<std::mutex> lk(mu_);
            cv_done_.wait(lk, [this]() { return !busy_; });
            ex = ex_;
            ex_ = nullptr;
        }
        if (ex) std::rethrow_exception(ex);
    }

private:
    void loop() {
        for (;;) {
            std::function<void()> fn;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [this]() { return stop_ || busy_; });
                if (stop_ && !busy_) return;
                fn = std::move(fn_);
            }
            std::exception_ptr ex = nullptr;
            try {
                if (fn) fn();
            } catch (...) {
                ex = std::current_exception();
            }
            {
                std::lock_guard<std::mutex> lk(mu_);
                ex_ = ex;
                busy_ = false;
            }
            cv_done_.notify_one();
        }
    }

    std::mutex mu_;
    std::condition_variable cv_;
    std::condition_variable cv_done_;
    std::function<void()> fn_;
    std::exception_ptr ex_ = nullptr;
    bool busy_ = false;
    bool stop_ = false;
    std::thread worker_;
};

inline void madvise_hugepage(void* ptr, size_t nbytes) noexcept {
#if defined(__linux__) && defined(MADV_HUGEPAGE)
    if (nbytes >= (2ULL << 20) && ptr != nullptr) {
        const uintptr_t p = reinterpret_cast<uintptr_t>(ptr);
        const uintptr_t p_aligned = p & ~static_cast<uintptr_t>(4095ULL);
        const size_t len_aligned = (static_cast<size_t>(p - p_aligned) + nbytes + 4095ULL) & ~4095ULL;
        (void)::madvise(reinterpret_cast<void*>(p_aligned), len_aligned, MADV_HUGEPAGE);
    }
#else
    (void)ptr;
    (void)nbytes;
#endif
}

// Aligned non-temporal streaming store helpers (eliminates RFO DRAM reads on large write-only
// witness buffers -> 260+ GB/s on Sapphire Rapids; safely falls back to SSE2 / memcpy if unaligned/non-x86).
inline void nt_store_i32_row(int32_t* __restrict__ dst, const int32_t* __restrict__ src, size_t n) noexcept {
#if defined(__AVX512F__)
    if ((reinterpret_cast<uintptr_t>(dst) & 63ULL) == 0ULL && n >= 16ULL) {
        size_t i = 0;
        for (; i + 16ULL <= n; i += 16ULL) {
            const __m512i v = _mm512_loadu_si512(reinterpret_cast<const void*>(src + i));
            _mm512_stream_si512(reinterpret_cast<__m512i*>(dst + i), v);
        }
        for (; i < n; ++i) dst[i] = src[i];
        return;
    }
#endif
#if defined(__SSE2__)
    if ((reinterpret_cast<uintptr_t>(dst) & 15ULL) == 0ULL) {
        size_t i = 0;
        for (; i + 4ULL <= n; i += 4ULL) {
            const __m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i));
            _mm_stream_si128(reinterpret_cast<__m128i*>(dst + i), v);
        }
        for (; i < n; ++i) dst[i] = src[i];
        return;
    }
#endif
    std::memcpy(dst, src, n * sizeof(int32_t));
}

inline void nt_store_u32_row(uint32_t* __restrict__ dst, const uint32_t* __restrict__ src, size_t n) noexcept {
    nt_store_i32_row(reinterpret_cast<int32_t*>(dst), reinterpret_cast<const int32_t*>(src), n);
}

inline void nt_store_i64_row(int64_t* __restrict__ dst, const int64_t* __restrict__ src, size_t n) noexcept {
#if defined(__AVX512F__)
    if ((reinterpret_cast<uintptr_t>(dst) & 63ULL) == 0ULL && n >= 8ULL) {
        size_t i = 0;
        for (; i + 8ULL <= n; i += 8ULL) {
            const __m512i v = _mm512_loadu_si512(reinterpret_cast<const void*>(src + i));
            _mm512_stream_si512(reinterpret_cast<__m512i*>(dst + i), v);
        }
        for (; i < n; ++i) dst[i] = src[i];
        return;
    }
#endif
#if defined(__SSE2__)
    if ((reinterpret_cast<uintptr_t>(dst) & 15ULL) == 0ULL) {
        size_t i = 0;
        for (; i + 2ULL <= n; i += 2ULL) {
            const __m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i));
            _mm_stream_si128(reinterpret_cast<__m128i*>(dst + i), v);
        }
        for (; i < n; ++i) dst[i] = src[i];
        return;
    }
#endif
    std::memcpy(dst, src, n * sizeof(int64_t));
}

inline void nt_store_u64_row(uint64_t* __restrict__ dst, const uint64_t* __restrict__ src, size_t n) noexcept {
    nt_store_i64_row(reinterpret_cast<int64_t*>(dst), reinterpret_cast<const int64_t*>(src), n);
}

inline void nt_sfence() noexcept {
#if defined(__SSE2__)
    _mm_sfence();
#endif
}

// Single-stream aligned non-temporal bulk zero/fill/copy helpers (1 WCB stream -> 260 GB/s DDR5, 0 RFO reads).
inline void nt_zero_bytes(void* dst_raw, size_t nbytes) noexcept {
    if (nbytes == 0) return;
    auto* p = static_cast<uint8_t*>(dst_raw);
#if defined(__AVX512F__)
    if (nbytes >= 128ULL) {
        const uintptr_t addr = reinterpret_cast<uintptr_t>(p);
        const size_t head = (64ULL - (addr & 63ULL)) & 63ULL;
        if (head > 0) {
            std::memset(p, 0, head);
            p += head;
            nbytes -= head;
        }
        const __m512i z = _mm512_setzero_si512();
        while (nbytes >= 256ULL) {
            _mm512_stream_si512(reinterpret_cast<__m512i*>(p +   0ULL), z);
            _mm512_stream_si512(reinterpret_cast<__m512i*>(p +  64ULL), z);
            _mm512_stream_si512(reinterpret_cast<__m512i*>(p + 128ULL), z);
            _mm512_stream_si512(reinterpret_cast<__m512i*>(p + 192ULL), z);
            p += 256ULL;
            nbytes -= 256ULL;
        }
        while (nbytes >= 64ULL) {
            _mm512_stream_si512(reinterpret_cast<__m512i*>(p), z);
            p += 64ULL;
            nbytes -= 64ULL;
        }
        if (nbytes > 0) std::memset(p, 0, nbytes);
        return;
    }
#elif defined(__SSE2__)
    if (nbytes >= 64ULL) {
        const uintptr_t addr = reinterpret_cast<uintptr_t>(p);
        const size_t head = (16ULL - (addr & 15ULL)) & 15ULL;
        if (head > 0) {
            std::memset(p, 0, head);
            p += head;
            nbytes -= head;
        }
        const __m128i z = _mm_setzero_si128();
        while (nbytes >= 64ULL) {
            _mm_stream_si128(reinterpret_cast<__m128i*>(p +  0ULL), z);
            _mm_stream_si128(reinterpret_cast<__m128i*>(p + 16ULL), z);
            _mm_stream_si128(reinterpret_cast<__m128i*>(p + 32ULL), z);
            _mm_stream_si128(reinterpret_cast<__m128i*>(p + 48ULL), z);
            p += 64ULL;
            nbytes -= 64ULL;
        }
        while (nbytes >= 16ULL) {
            _mm_stream_si128(reinterpret_cast<__m128i*>(p), z);
            p += 16ULL;
            nbytes -= 16ULL;
        }
        if (nbytes > 0) std::memset(p, 0, nbytes);
        return;
    }
#endif
    std::memset(p, 0, nbytes);
}

inline void nt_fill_u32_const(uint32_t* dst, size_t count, uint32_t val) noexcept {
    if (count == 0) return;
    if (val == 0U) {
        nt_zero_bytes(dst, count * sizeof(uint32_t));
        return;
    }
    size_t i = 0;
#if defined(__AVX512F__)
    if (count >= 32ULL) {
        while (i < count && (reinterpret_cast<uintptr_t>(dst + i) & 63ULL) != 0ULL) {
            dst[i++] = val;
        }
        const __m512i v = _mm512_set1_epi32(static_cast<int>(val));
        for (; i + 64ULL <= count; i += 64ULL) {
            _mm512_stream_si512(reinterpret_cast<__m512i*>(dst + i +  0ULL), v);
            _mm512_stream_si512(reinterpret_cast<__m512i*>(dst + i + 16ULL), v);
            _mm512_stream_si512(reinterpret_cast<__m512i*>(dst + i + 32ULL), v);
            _mm512_stream_si512(reinterpret_cast<__m512i*>(dst + i + 48ULL), v);
        }
        for (; i + 16ULL <= count; i += 16ULL) {
            _mm512_stream_si512(reinterpret_cast<__m512i*>(dst + i), v);
        }
    }
#elif defined(__SSE2__)
    if (count >= 16ULL) {
        while (i < count && (reinterpret_cast<uintptr_t>(dst + i) & 15ULL) != 0ULL) {
            dst[i++] = val;
        }
        const __m128i v = _mm_set1_epi32(static_cast<int>(val));
        for (; i + 16ULL <= count; i += 16ULL) {
            _mm_stream_si128(reinterpret_cast<__m128i*>(dst + i +  0ULL), v);
            _mm_stream_si128(reinterpret_cast<__m128i*>(dst + i +  4ULL), v);
            _mm_stream_si128(reinterpret_cast<__m128i*>(dst + i +  8ULL), v);
            _mm_stream_si128(reinterpret_cast<__m128i*>(dst + i + 12ULL), v);
        }
        for (; i + 4ULL <= count; i += 4ULL) {
            _mm_stream_si128(reinterpret_cast<__m128i*>(dst + i), v);
        }
    }
#endif
    for (; i < count; ++i) dst[i] = val;
}

inline void nt_fill_i64_const(int64_t* dst, size_t count, int64_t val) noexcept {
    if (count == 0) return;
    if (val == 0LL) {
        nt_zero_bytes(dst, count * sizeof(int64_t));
        return;
    }
    size_t i = 0;
#if defined(__AVX512F__)
    if (count >= 16ULL) {
        while (i < count && (reinterpret_cast<uintptr_t>(dst + i) & 63ULL) != 0ULL) {
            dst[i++] = val;
        }
        const __m512i v = _mm512_set1_epi64(val);
        for (; i + 32ULL <= count; i += 32ULL) {
            _mm512_stream_si512(reinterpret_cast<__m512i*>(dst + i +  0ULL), v);
            _mm512_stream_si512(reinterpret_cast<__m512i*>(dst + i +  8ULL), v);
            _mm512_stream_si512(reinterpret_cast<__m512i*>(dst + i + 16ULL), v);
            _mm512_stream_si512(reinterpret_cast<__m512i*>(dst + i + 24ULL), v);
        }
        for (; i + 8ULL <= count; i += 8ULL) {
            _mm512_stream_si512(reinterpret_cast<__m512i*>(dst + i), v);
        }
    }
#elif defined(__SSE2__)
    if (count >= 8ULL) {
        while (i < count && (reinterpret_cast<uintptr_t>(dst + i) & 15ULL) != 0ULL) {
            dst[i++] = val;
        }
        const __m128i v = _mm_set1_epi64x(val);
        for (; i + 8ULL <= count; i += 8ULL) {
            _mm_stream_si128(reinterpret_cast<__m128i*>(dst + i + 0ULL), v);
            _mm_stream_si128(reinterpret_cast<__m128i*>(dst + i + 2ULL), v);
            _mm_stream_si128(reinterpret_cast<__m128i*>(dst + i + 4ULL), v);
            _mm_stream_si128(reinterpret_cast<__m128i*>(dst + i + 6ULL), v);
        }
        for (; i + 2ULL <= count; i += 2ULL) {
            _mm_stream_si128(reinterpret_cast<__m128i*>(dst + i), v);
        }
    }
#endif
    for (; i < count; ++i) dst[i] = val;
}

inline void nt_copy_bytes(void* __restrict__ dst_raw, const void* __restrict__ src_raw, size_t nbytes) noexcept {
    if (nbytes == 0) return;
    auto* d = static_cast<uint8_t*>(dst_raw);
    const auto* s = static_cast<const uint8_t*>(src_raw);
#if defined(__AVX512F__)
    if (nbytes >= 128ULL) {
        const uintptr_t addr = reinterpret_cast<uintptr_t>(d);
        const size_t head = (64ULL - (addr & 63ULL)) & 63ULL;
        if (head > 0) {
            std::memcpy(d, s, head);
            d += head;
            s += head;
            nbytes -= head;
        }
        while (nbytes >= 256ULL) {
            const __m512i v0 = _mm512_loadu_si512(reinterpret_cast<const void*>(s +   0ULL));
            const __m512i v1 = _mm512_loadu_si512(reinterpret_cast<const void*>(s +  64ULL));
            const __m512i v2 = _mm512_loadu_si512(reinterpret_cast<const void*>(s + 128ULL));
            const __m512i v3 = _mm512_loadu_si512(reinterpret_cast<const void*>(s + 192ULL));
            _mm512_stream_si512(reinterpret_cast<__m512i*>(d +   0ULL), v0);
            _mm512_stream_si512(reinterpret_cast<__m512i*>(d +  64ULL), v1);
            _mm512_stream_si512(reinterpret_cast<__m512i*>(d + 128ULL), v2);
            _mm512_stream_si512(reinterpret_cast<__m512i*>(d + 192ULL), v3);
            d += 256ULL;
            s += 256ULL;
            nbytes -= 256ULL;
        }
        while (nbytes >= 64ULL) {
            const __m512i v0 = _mm512_loadu_si512(reinterpret_cast<const void*>(s));
            _mm512_stream_si512(reinterpret_cast<__m512i*>(d), v0);
            d += 64ULL;
            s += 64ULL;
            nbytes -= 64ULL;
        }
        if (nbytes > 0) std::memcpy(d, s, nbytes);
        return;
    }
#elif defined(__SSE2__)
    if (nbytes >= 64ULL) {
        const uintptr_t addr = reinterpret_cast<uintptr_t>(d);
        const size_t head = (16ULL - (addr & 15ULL)) & 15ULL;
        if (head > 0) {
            std::memcpy(d, s, head);
            d += head;
            s += head;
            nbytes -= head;
        }
        while (nbytes >= 64ULL) {
            const __m128i v0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s +  0ULL));
            const __m128i v1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s + 16ULL));
            const __m128i v2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s + 32ULL));
            const __m128i v3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s + 48ULL));
            _mm_stream_si128(reinterpret_cast<__m128i*>(d +  0ULL), v0);
            _mm_stream_si128(reinterpret_cast<__m128i*>(d + 16ULL), v1);
            _mm_stream_si128(reinterpret_cast<__m128i*>(d + 32ULL), v2);
            _mm_stream_si128(reinterpret_cast<__m128i*>(d + 48ULL), v3);
            d += 64ULL;
            s += 64ULL;
            nbytes -= 64ULL;
        }
        while (nbytes >= 16ULL) {
            const __m128i v0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s));
            _mm_stream_si128(reinterpret_cast<__m128i*>(d), v0);
            d += 16ULL;
            s += 16ULL;
            nbytes -= 16ULL;
        }
        if (nbytes > 0) std::memcpy(d, s, nbytes);
        return;
    }
#endif
    std::memcpy(d, s, nbytes);
}

inline void partition_active_idle_runs(
    const std::vector<uint32_t>& flags,
    uint32_t coalesce_gap,
    std::vector<std::pair<uint32_t, uint32_t>>& active_out,
    std::vector<std::pair<uint32_t, uint32_t>>& idle_out) {
    active_out.clear();
    idle_out.clear();
    const uint32_t n = static_cast<uint32_t>(flags.size());
    uint32_t u = 0U;
    while (u < n) {
        if (flags[u] == 0U) {
            ++u;
            continue;
        }
        const uint32_t beg = u;
        while (u < n && flags[u] != 0U) {
            ++u;
        }
        if (coalesce_gap > 0U && !active_out.empty() && (beg - active_out.back().second) < coalesce_gap) {
            active_out.back().second = u;
        } else {
            active_out.emplace_back(beg, u);
        }
    }
    uint32_t cur = 0U;
    for (const auto& r : active_out) {
        if (cur < r.first) {
            idle_out.emplace_back(cur, r.first);
        }
        cur = r.second;
    }
    if (cur < n) {
        idle_out.emplace_back(cur, n);
    }
}

template <typename T>
inline void reserve_vec_thp(std::vector<T>& vec, size_t n) {
    vec.reserve(n);
    madvise_hugepage(vec.data(), n * sizeof(T));
}

template <typename T>
inline void resize_uninit_thp(UninitVector<T>& vec, size_t n) {
    // DefaultInitAllocator allocates 2 MiB-aligned THP memory on Linux with zero single-threaded memset!
    vec.resize(n);
}

// Fault a list of buffers in ONE 64-thread 2 MiB-aligned sweep (1 barrier, ~153 GB/s)
inline void prefault_ranges_thp(HostThreadPool& pool, const std::vector<std::pair<void*, size_t>>& ranges) {
    std::vector<uintptr_t> pages;
    pages.reserve(4096);
    for (const auto& r : ranges) {
        if (r.first == nullptr || r.second < (2ULL << 20)) continue;
        const uintptr_t base = reinterpret_cast<uintptr_t>(r.first);
        const uintptr_t end = base + r.second;
        const uintptr_t first_2m = (base + (2ULL << 20) - 1ULL) & ~static_cast<uintptr_t>((2ULL << 20) - 1ULL);
        const uintptr_t last_2m  = end & ~static_cast<uintptr_t>((2ULL << 20) - 1ULL);
        for (uintptr_t a = base; a < std::min(end, first_2m); a += 4096ULL) {
            *reinterpret_cast<volatile uint8_t*>(a) = 0U;
        }
        for (uintptr_t a = first_2m; a < last_2m; a += (2ULL << 20)) {
            pages.push_back(a);
        }
        if (last_2m >= first_2m) {
            for (uintptr_t a = last_2m; a < end; a += 4096ULL) {
                *reinterpret_cast<volatile uint8_t*>(a) = 0U;
            }
        }
    }
    if (!pages.empty()) {
        const uintptr_t* pp = pages.data();
        pool.parallel_for(pages.size(), [pp](size_t b, size_t e) {
            for (size_t i = b; i < e; ++i) {
                *reinterpret_cast<volatile uint8_t*>(pp[i]) = 0U;
            }
        });
    }
}

// ============================================================================
// 1. Device-Side Public LUT & Vectorized Byte-Plane Unpack Helpers
// ============================================================================

__device__ __forceinline__ int32_t dev_lookup_silu(const int32_t* __restrict__ silu_lut, int32_t x) {
    if (x < -65536) return 0;
    if (x > 65535) return x;
    return silu_lut[x + 65536];
}

__device__ __forceinline__ int32_t dev_lookup_exp18(const int32_t* __restrict__ exp18_lut, int64_t u_diff) {
    const uint32_t b_big = (u_diff >= 65536LL) ? 1U : 0U;
    const uint32_t u_idx = b_big ? 0U : static_cast<uint32_t>(u_diff);
    const int32_t raw = exp18_lut[u_idx];
    return b_big ? 0 : raw;
}

// Pack 4 consecutive int32_t (int24) values loaded via uint4 into 3 byte-plane uint32_t words
__device__ __forceinline__ void pack_4i32_to_3planes(
    uint4 v,
    uint32_t& p0,
    uint32_t& p1,
    uint32_t& p2) {
    const uint32_t lo01 = __byte_perm(v.x, v.y, 0x5410U);
    const uint32_t lo23 = __byte_perm(v.z, v.w, 0x5410U);
    p0 = __byte_perm(lo01, lo23, 0x6420U);
    p1 = __byte_perm(lo01, lo23, 0x7531U);
    const uint32_t hi01 = __byte_perm(v.x, v.y, 0x0062U);
    const uint32_t hi23 = __byte_perm(v.z, v.w, 0x0062U);
    p2 = __byte_perm(hi01, hi23, 0x5410U);
}

// Unpack 4 consecutive packed 3-byte signed int24 weights from 3 aligned uint32_t words (12 bytes)
// using PTX prmt sign-extension (selector bit 3 = 0x8 replicates sign bit of byte 0..7).
__device__ __forceinline__ void unpack_4_i24_from_3u32(
    uint32_t u0,
    uint32_t u1,
    uint32_t u2,
    int32_t& w0,
    int32_t& w1,
    int32_t& w2,
    int32_t& w3) {
    w0 = static_cast<int32_t>(__byte_perm(u0, 0U, 0xA210U));
    w1 = static_cast<int32_t>(__byte_perm(u0, u1, 0xD543U));
    w2 = static_cast<int32_t>(__byte_perm(u1, u2, 0xC432U));
    w3 = static_cast<int32_t>(__byte_perm(u2, 0U, 0xB321U));
}

// Branchless unpack of a single signed int24 weight at column c from an aligned uint32_t row buffer
__device__ __forceinline__ int32_t unpack_i24_from_row_u32_signed(const uint32_t* row_u32, uint32_t c) {
    const uint32_t off = c * 3U;
    const uint32_t w0 = off >> 2U;
    const uint32_t w1 = (off + 2U) >> 2U;
    const uint32_t u0 = row_u32[w0];
    const uint32_t u1 = row_u32[w1];
    const uint32_t r = c & 3U;
    uint32_t perm = 0xA210U;
    if (r == 1U) perm = 0xD543U;
    else if (r == 2U) perm = 0xC432U;
    else if (r == 3U) perm = 0xB321U;
    return static_cast<int32_t>(__byte_perm(u0, u1, perm));
}

// Extract raw 3 bytes (b0, b1, b2 in bits 0..23) of column c from aligned uint32_t row buffer
__device__ __forceinline__ uint32_t extract_raw_3b_from_row_u32(
    const uint32_t* row_u32,
    uint32_t w0,
    uint32_t w1,
    uint32_t perm) {
    return __byte_perm(row_u32[w0], row_u32[w1], perm);
}

__device__ __forceinline__ uint32_t col_extract_perm_raw(uint32_t c) {
    const uint32_t r = c & 3U;
    if (r == 0U) return 0x0210U;
    if (r == 1U) return 0x0543U;
    if (r == 2U) return 0x0432U;
    return 0x0321U;
}

// Safe coalesced uint32_t global load of 3 packed bytes at arbitrary byte offset (for unaligned N in test GEMM)
__device__ __forceinline__ uint32_t load_raw_3b_aligned_u32(
    const uint8_t* __restrict__ base,
    size_t byte_off,
    size_t total_bytes) {
    const size_t aligned_off = byte_off & ~3ULL;
    const uint32_t rem = static_cast<uint32_t>(byte_off & 3ULL);
    const uint32_t u0 = (aligned_off + 4ULL <= total_bytes)
                            ? *reinterpret_cast<const uint32_t*>(base + aligned_off)
                            : (static_cast<uint32_t>(base[aligned_off]) |
                               ((aligned_off + 1ULL < total_bytes) ? (static_cast<uint32_t>(base[aligned_off + 1ULL]) << 8U) : 0U) |
                               ((aligned_off + 2ULL < total_bytes) ? (static_cast<uint32_t>(base[aligned_off + 2ULL]) << 16U) : 0U));
    if (rem == 0U) return u0;
    if (rem == 1U) return u0 >> 8U;
    const size_t next_off = aligned_off + 4ULL;
    const uint32_t u1 = (next_off + 4ULL <= total_bytes)
                            ? *reinterpret_cast<const uint32_t*>(base + next_off)
                            : ((next_off < total_bytes ? static_cast<uint32_t>(base[next_off]) : 0U) |
                               ((next_off + 1ULL < total_bytes) ? (static_cast<uint32_t>(base[next_off + 1ULL]) << 8U) : 0U) |
                               ((next_off + 2ULL < total_bytes) ? (static_cast<uint32_t>(base[next_off + 2ULL]) << 16U) : 0U));
    return (rem == 2U) ? __byte_perm(u0, u1, 0x0432U) : __byte_perm(u0, u1, 0x0543U);
}

// ============================================================================
// 2. H100 sm_90a (and sm_80+) cp.async & 5-Diagonal 3x3 PTX IMMA Primitives
// ============================================================================

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)

__device__ __forceinline__ void cp_async_cg_16(void* smem_ptr, const void* gmem_ptr) {
    const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16;\n"
        :
        : "r"(smem_addr), "l"(gmem_ptr)
        : "memory");
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void cp_async_wait_group() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}

__device__ __forceinline__ void mma_acc_m16n8k32_u8_u8(
    int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.u8.u8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma_acc_m16n8k32_u8_s8(
    int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma_acc_m16n8k32_s8_u8(
    int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.u8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma_acc_m16n8k32_s8_s8(
    int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// 5-Diagonal int32 accumulator for exact 3x3 (u8, u8, s8) x (u8, u8, s8) IMMA.
// Safe for up to 256 consecutive k=32 tiles (K=8192) before flushing to int64_t:
//   max |s8|, |s16| <= 256 * 4,161,600 = 1,065,369,600 < INT32_MAX (2,147,483,647).
struct ImmaDiagAcc {
    int32_t s0[4], s8[4], s16[4], s24[4], s32[4];

    __device__ __forceinline__ void zero() {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            s0[i] = 0;
            s8[i] = 0;
            s16[i] = 0;
            s24[i] = 0;
            s32[i] = 0;
        }
    }

    __device__ __forceinline__ void mma_3x3(
        uint32_t a0_0, uint32_t a0_1, uint32_t a0_2, uint32_t a0_3,
        uint32_t a1_0, uint32_t a1_1, uint32_t a1_2, uint32_t a1_3,
        uint32_t a2_0, uint32_t a2_1, uint32_t a2_2, uint32_t a2_3,
        uint32_t b0_0, uint32_t b0_1,
        uint32_t b1_0, uint32_t b1_1,
        uint32_t b2_0, uint32_t b2_1) {
        mma_acc_m16n8k32_u8_u8(s0[0],  s0[1],  s0[2],  s0[3],  a0_0, a0_1, a0_2, a0_3, b0_0, b0_1);
        mma_acc_m16n8k32_u8_u8(s8[0],  s8[1],  s8[2],  s8[3],  a0_0, a0_1, a0_2, a0_3, b1_0, b1_1);
        mma_acc_m16n8k32_u8_s8(s16[0], s16[1], s16[2], s16[3], a0_0, a0_1, a0_2, a0_3, b2_0, b2_1);

        mma_acc_m16n8k32_u8_u8(s8[0],  s8[1],  s8[2],  s8[3],  a1_0, a1_1, a1_2, a1_3, b0_0, b0_1);
        mma_acc_m16n8k32_u8_u8(s16[0], s16[1], s16[2], s16[3], a1_0, a1_1, a1_2, a1_3, b1_0, b1_1);
        mma_acc_m16n8k32_u8_s8(s24[0], s24[1], s24[2], s24[3], a1_0, a1_1, a1_2, a1_3, b2_0, b2_1);

        mma_acc_m16n8k32_s8_u8(s16[0], s16[1], s16[2], s16[3], a2_0, a2_1, a2_2, a2_3, b0_0, b0_1);
        mma_acc_m16n8k32_s8_u8(s24[0], s24[1], s24[2], s24[3], a2_0, a2_1, a2_2, a2_3, b1_0, b1_1);
        mma_acc_m16n8k32_s8_s8(s32[0], s32[1], s32[2], s32[3], a2_0, a2_1, a2_2, a2_3, b2_0, b2_1);
    }

    __device__ __forceinline__ void flush_to(int64_t acc64[4]) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            acc64[i] += static_cast<int64_t>(s0[i])
                      + (static_cast<int64_t>(s8[i])  << 8)
                      + (static_cast<int64_t>(s16[i]) << 16)
                      + (static_cast<int64_t>(s24[i]) << 24)
                      + (static_cast<int64_t>(s32[i]) << 32);
        }
        zero();
    }
};

// Bank-conflict-free swizzle index for sW[16][8] (uint32_t words covering k=0..31)
__device__ __forceinline__ uint32_t sw_swizzle(uint32_t c, uint32_t kg) {
    return kg ^ ((c & 4U) | ((c & 8U) >> 2U));
}

#endif  // __CUDA_ARCH__ >= 800

// Standalone 3x3 mixed u8/s8 PTX IMMA GEMM kernel for arbitrary (M, N, K):
// C_i64[M, N] = A_int24[M, K] * B_int20_packed3[K, N] (exact int64 accumulation).
// Fast path (aligned N % 16 == 0): 4-warp M_tile=64, N_tile=16 with cp.async double-buffered sRaw
// and 5-diagonal int32 IMMA accumulation.
__global__ void kernel_imma_gemm_3x3_aligned(
    const int32_t* __restrict__ A,         // (M, K)
    const uint8_t* __restrict__ B_packed,  // (K, N, 3), N % 16 == 0
    int64_t* __restrict__ C_out,           // (M, N)
    uint32_t M,
    uint32_t N,
    uint32_t K) {
    const uint32_t tile_n = blockIdx.x * 16U;
    if (tile_n >= N) return;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const uint32_t tid = threadIdx.x;    // 0..127
    const uint32_t warp_id = tid >> 5U;  // 0..3
    const uint32_t lane = tid & 31U;
    const uint32_t g_id = lane >> 2U;    // 0..7
    const uint32_t t_grp = lane & 3U;    // 0..3

    const uint32_t unpack_c = tid & 15U;
    const uint32_t unpack_kg = tid >> 4U;
    const uint32_t unpack_w0 = (unpack_c * 3U) >> 2U;
    const uint32_t unpack_w1 = (unpack_c * 3U + 2U) >> 2U;
    const uint32_t unpack_perm = col_extract_perm_raw(unpack_c);
    const uint32_t unpack_swiz = sw_swizzle(unpack_c, unpack_kg);

    const uint32_t cp_kr = tid / 3U;
    const uint32_t cp_vec = tid - cp_kr * 3U;
    const size_t row_stride_b = static_cast<size_t>(N) * 3ULL;
    const uint8_t* b_col_base = B_packed + static_cast<size_t>(tile_n) * 3ULL;

    alignas(16) __shared__ uint8_t  sRaw[2][32][48];
    alignas(16) __shared__ uint32_t sW0[16][8];
    alignas(16) __shared__ uint32_t sW1[16][8];
    alignas(16) __shared__ uint32_t sW2[16][8];

    const uint32_t num_kt = (K + 31U) >> 5U;
    const bool k_aligned4 = ((K & 3U) == 0U);

    for (uint32_t tile_m = blockIdx.y * 64U; tile_m < M; tile_m += gridDim.y * 64U) {
        int64_t acc64[2][4] = {{0LL, 0LL, 0LL, 0LL}, {0LL, 0LL, 0LL, 0LL}};
        ImmaDiagAcc diag[2];
        diag[0].zero();
        diag[1].zero();

        const uint32_t r0 = tile_m + warp_id * 16U + g_id;
        const uint32_t r1 = r0 + 8U;

        auto issue_b = [&](uint32_t kt, uint32_t stage) {
            const uint32_t gk = kt * 32U + cp_kr;
            if (tid < 96U) {
                if (gk < K) {
                    cp_async_cg_16(
                        &sRaw[stage][cp_kr][cp_vec * 16U],
                        b_col_base + static_cast<size_t>(gk) * row_stride_b + cp_vec * 16U);
                } else {
                    *reinterpret_cast<uint4*>(&sRaw[stage][cp_kr][cp_vec * 16U]) = make_uint4(0U, 0U, 0U, 0U);
                }
            }
            cp_async_commit();
        };

        if (num_kt > 0U) {
            issue_b(0U, 0U);
        }

        uint32_t since_flush = 0U;
        for (uint32_t kt = 0U; kt < num_kt; ++kt) {
            const uint32_t st = kt & 1U;
            const uint32_t nst = st ^ 1U;
            const uint32_t k0 = kt * 32U;

            if (kt + 1U < num_kt) {
                issue_b(kt + 1U, nst);
                cp_async_wait_group<1>();
            } else {
                cp_async_wait_group<0>();
            }
            __syncthreads();

            // Unpack B tile from sRaw[st] into conflict-free sW0/sW1/sW2
            {
                const uint32_t kr0 = unpack_kg * 4U;
                const uint32_t v0 = extract_raw_3b_from_row_u32(
                    reinterpret_cast<const uint32_t*>(&sRaw[st][kr0 + 0U][0]), unpack_w0, unpack_w1, unpack_perm);
                const uint32_t v1 = extract_raw_3b_from_row_u32(
                    reinterpret_cast<const uint32_t*>(&sRaw[st][kr0 + 1U][0]), unpack_w0, unpack_w1, unpack_perm);
                const uint32_t v2 = extract_raw_3b_from_row_u32(
                    reinterpret_cast<const uint32_t*>(&sRaw[st][kr0 + 2U][0]), unpack_w0, unpack_w1, unpack_perm);
                const uint32_t v3 = extract_raw_3b_from_row_u32(
                    reinterpret_cast<const uint32_t*>(&sRaw[st][kr0 + 3U][0]), unpack_w0, unpack_w1, unpack_perm);
                uint32_t wp0, wp1, wp2;
                pack_4i32_to_3planes(make_uint4(v0, v1, v2, v3), wp0, wp1, wp2);
                sW0[unpack_c][unpack_swiz] = wp0;
                sW1[unpack_c][unpack_swiz] = wp1;
                sW2[unpack_c][unpack_swiz] = wp2;
            }

            // Load A directly into registers via uint4 (or bounds-checked when K tail)
            auto load_a4 = [&](uint32_t gr, uint32_t gk) -> uint4 {
                if (gr >= M || gk >= K) return make_uint4(0U, 0U, 0U, 0U);
                if (k_aligned4 && gk + 4U <= K) {
                    return *reinterpret_cast<const uint4*>(&A[static_cast<size_t>(gr) * K + gk]);
                }
                const int32_t* rowp = A + static_cast<size_t>(gr) * K + gk;
                const uint32_t rem = K - gk;
                return make_uint4(
                    static_cast<uint32_t>(rowp[0]),
                    (rem > 1U) ? static_cast<uint32_t>(rowp[1]) : 0U,
                    (rem > 2U) ? static_cast<uint32_t>(rowp[2]) : 0U,
                    (rem > 3U) ? static_cast<uint32_t>(rowp[3]) : 0U);
            };
            uint32_t a0_0, a0_1, a0_2, a0_3;
            uint32_t a1_0, a1_1, a1_2, a1_3;
            uint32_t a2_0, a2_1, a2_2, a2_3;
            pack_4i32_to_3planes(load_a4(r0, k0 + t_grp * 4U), a0_0, a1_0, a2_0);
            pack_4i32_to_3planes(load_a4(r1, k0 + t_grp * 4U), a0_1, a1_1, a2_1);
            pack_4i32_to_3planes(load_a4(r0, k0 + 16U + t_grp * 4U), a0_2, a1_2, a2_2);
            pack_4i32_to_3planes(load_a4(r1, k0 + 16U + t_grp * 4U), a0_3, a1_3, a2_3);

            __syncthreads();

            #pragma unroll
            for (uint32_t sl = 0U; sl < 2U; ++sl) {
                const uint32_t cb = sl * 8U + g_id;
                const uint32_t sw0 = sw_swizzle(cb, t_grp);
                const uint32_t sw1 = sw_swizzle(cb, 4U + t_grp);
                diag[sl].mma_3x3(
                    a0_0, a0_1, a0_2, a0_3,
                    a1_0, a1_1, a1_2, a1_3,
                    a2_0, a2_1, a2_2, a2_3,
                    sW0[cb][sw0], sW0[cb][sw1],
                    sW1[cb][sw0], sW1[cb][sw1],
                    sW2[cb][sw0], sW2[cb][sw1]);
            }

            if (++since_flush == 256U) {
                diag[0].flush_to(acc64[0]);
                diag[1].flush_to(acc64[1]);
                since_flush = 0U;
            }
        }

        if (since_flush > 0U) {
            diag[0].flush_to(acc64[0]);
            diag[1].flush_to(acc64[1]);
        }

        #pragma unroll
        for (uint32_t sl = 0U; sl < 2U; ++sl) {
            const uint32_t c0 = tile_n + sl * 8U + t_grp * 2U;
            if (r0 < M) {
                *reinterpret_cast<longlong2*>(&C_out[static_cast<size_t>(r0) * N + c0]) =
                    make_longlong2(acc64[sl][0], acc64[sl][1]);
            }
            if (r1 < M) {
                *reinterpret_cast<longlong2*>(&C_out[static_cast<size_t>(r1) * N + c0]) =
                    make_longlong2(acc64[sl][2], acc64[sl][3]);
            }
        }
        __syncthreads();
    }
#else
    const uint32_t tid = threadIdx.x;
    for (uint32_t tile_m = blockIdx.y * 64U; tile_m < M; tile_m += gridDim.y * 64U) {
        for (uint32_t idx = tid; idx < 64U * 16U; idx += blockDim.x) {
            const uint32_t r = tile_m + (idx >> 4U);
            const uint32_t c = tile_n + (idx & 15U);
            if (r < M && c < N) {
                int64_t acc = 0LL;
                for (uint32_t k = 0U; k < K; ++k) {
                    acc += static_cast<int64_t>(A[static_cast<size_t>(r) * K + k]) *
                           static_cast<int64_t>(unpack_i24_3bytes(
                               B_packed + (static_cast<size_t>(k) * N + c) * 3ULL));
                }
                C_out[static_cast<size_t>(r) * N + c] = acc;
            }
        }
    }
#endif
}

// Arbitrary (M, N, K) fallback for unaligned N (e.g. N=43) using vectorized uint32_t loads + 5-diagonal IMMA.
__global__ void kernel_imma_gemm_3x3_general(
    const int32_t* __restrict__ A,         // (M, K)
    const uint8_t* __restrict__ B_packed,  // (K, N, 3)
    int64_t* __restrict__ C_out,           // (M, N)
    uint32_t M,
    uint32_t N,
    uint32_t K) {
    const uint32_t tile_n = blockIdx.x * 8U;
    if (tile_n >= N) return;
    const uint32_t lane = threadIdx.x;
    const uint32_t g_id = lane >> 2U;    // 0..7
    const uint32_t t_grp = lane & 3U;    // 0..3

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    alignas(16) __shared__ uint32_t sB0[8][8];
    alignas(16) __shared__ uint32_t sB1[8][8];
    alignas(16) __shared__ uint32_t sB2[8][8];
    const size_t total_b_bytes = static_cast<size_t>(K) * N * 3ULL;

    for (uint32_t tile_m = blockIdx.y * 16U; tile_m < M; tile_m += gridDim.y * 16U) {
        int64_t acc64[4] = {0LL, 0LL, 0LL, 0LL};
        ImmaDiagAcc diag;
        diag.zero();
        uint32_t since_flush = 0U;

        const uint32_t r0 = tile_m + g_id;
        const uint32_t r1 = tile_m + g_id + 8U;

        for (uint32_t k0 = 0U; k0 < K; k0 += 32U) {
            // Load B (8 cols x 32 k) -> 64 (col, kg) words, 2 per lane using aligned uint32_t loads
            #pragma unroll
            for (uint32_t it = 0U; it < 2U; ++it) {
                const uint32_t idx = lane + it * 32U;  // 0..63
                const uint32_t n = idx & 7U;
                const uint32_t kg = idx >> 3U;         // 0..7
                const uint32_t gn = tile_n + n;
                uint32_t v0 = 0U, v1 = 0U, v2 = 0U, v3 = 0U;
                if (gn < N) {
                    const uint32_t gk0 = k0 + kg * 4U;
                    if (gk0 + 0U < K) v0 = load_raw_3b_aligned_u32(B_packed, (static_cast<size_t>(gk0 + 0U) * N + gn) * 3ULL, total_b_bytes);
                    if (gk0 + 1U < K) v1 = load_raw_3b_aligned_u32(B_packed, (static_cast<size_t>(gk0 + 1U) * N + gn) * 3ULL, total_b_bytes);
                    if (gk0 + 2U < K) v2 = load_raw_3b_aligned_u32(B_packed, (static_cast<size_t>(gk0 + 2U) * N + gn) * 3ULL, total_b_bytes);
                    if (gk0 + 3U < K) v3 = load_raw_3b_aligned_u32(B_packed, (static_cast<size_t>(gk0 + 3U) * N + gn) * 3ULL, total_b_bytes);
                }
                uint32_t wp0, wp1, wp2;
                pack_4i32_to_3planes(make_uint4(v0, v1, v2, v3), wp0, wp1, wp2);
                const uint32_t sw = sw_swizzle(n, kg);
                sB0[n][sw] = wp0;
                sB1[n][sw] = wp1;
                sB2[n][sw] = wp2;
            }
            __syncwarp();

            auto load_a4 = [&](uint32_t gr, uint32_t gk) -> uint4 {
                if (gr >= M || gk >= K) return make_uint4(0U, 0U, 0U, 0U);
                const int32_t* rowp = A + static_cast<size_t>(gr) * K + gk;
                const uint32_t rem = K - gk;
                return make_uint4(
                    static_cast<uint32_t>(rowp[0]),
                    (rem > 1U) ? static_cast<uint32_t>(rowp[1]) : 0U,
                    (rem > 2U) ? static_cast<uint32_t>(rowp[2]) : 0U,
                    (rem > 3U) ? static_cast<uint32_t>(rowp[3]) : 0U);
            };
            uint32_t a0_0, a0_1, a0_2, a0_3;
            uint32_t a1_0, a1_1, a1_2, a1_3;
            uint32_t a2_0, a2_1, a2_2, a2_3;
            pack_4i32_to_3planes(load_a4(r0, k0 + t_grp * 4U), a0_0, a1_0, a2_0);
            pack_4i32_to_3planes(load_a4(r1, k0 + t_grp * 4U), a0_1, a1_1, a2_1);
            pack_4i32_to_3planes(load_a4(r0, k0 + 16U + t_grp * 4U), a0_2, a1_2, a2_2);
            pack_4i32_to_3planes(load_a4(r1, k0 + 16U + t_grp * 4U), a0_3, a1_3, a2_3);

            const uint32_t sw0 = sw_swizzle(g_id, t_grp);
            const uint32_t sw1 = sw_swizzle(g_id, 4U + t_grp);
            diag.mma_3x3(
                a0_0, a0_1, a0_2, a0_3,
                a1_0, a1_1, a1_2, a1_3,
                a2_0, a2_1, a2_2, a2_3,
                sB0[g_id][sw0], sB0[g_id][sw1],
                sB1[g_id][sw0], sB1[g_id][sw1],
                sB2[g_id][sw0], sB2[g_id][sw1]);

            if (++since_flush == 256U) {
                diag.flush_to(acc64);
                since_flush = 0U;
            }
            __syncwarp();
        }
        if (since_flush > 0U) {
            diag.flush_to(acc64);
        }

        const uint32_t c0 = tile_n + t_grp * 2U;
        const uint32_t c1 = c0 + 1U;
        if (r0 < M && c0 < N) C_out[static_cast<size_t>(r0) * N + c0] = acc64[0];
        if (r0 < M && c1 < N) C_out[static_cast<size_t>(r0) * N + c1] = acc64[1];
        if (r1 < M && c0 < N) C_out[static_cast<size_t>(r1) * N + c0] = acc64[2];
        if (r1 < M && c1 < N) C_out[static_cast<size_t>(r1) * N + c1] = acc64[3];
    }
#else
    for (uint32_t tile_m = blockIdx.y * 16U; tile_m < M; tile_m += gridDim.y * 16U) {
        for (uint32_t idx = lane; idx < 16U * 8U; idx += 32U) {
            const uint32_t r = tile_m + (idx >> 3U);
            const uint32_t c = tile_n + (idx & 7U);
            if (r < M && c < N) {
                int64_t acc = 0LL;
                for (uint32_t k = 0U; k < K; ++k) {
                    acc += static_cast<int64_t>(A[static_cast<size_t>(r) * K + k]) *
                           static_cast<int64_t>(unpack_i24_3bytes(
                               B_packed + (static_cast<size_t>(k) * N + c) * 3ULL));
                }
                C_out[static_cast<size_t>(r) * N + c] = acc;
            }
        }
    }
#endif
}

// ============================================================================
// 3. Wave Execution Kernels (Hopper sm_90a Optimized + Fused Acc_lin Capture)
// ============================================================================

__global__ void kernel_wave_embed(
    const uint32_t* __restrict__ slots,
    uint32_t num_slots,
    const uint32_t* __restrict__ dst_emb,
    const uint32_t* __restrict__ emb_base,
    const uint8_t*  __restrict__ W_packed,
    const uint32_t* __restrict__ tok_ids,
    uint32_t t_start,
    uint32_t t_count,
    uint32_t stride_T,
    uint32_t D,
    int32_t* __restrict__ X,
    const uint32_t* __restrict__ d_t_ptr = nullptr) {
    const uint32_t t_rel = blockIdx.x;
    const uint32_t s_idx = blockIdx.y;
    const uint32_t c = threadIdx.x;
    if (s_idx >= num_slots || t_rel >= t_count || c >= D) return;

    __shared__ uint32_t s_row[96];  // Max D=128 -> 384 bytes = 96 uint32_t words
    const uint32_t u = slots[s_idx];
    const uint32_t t = (d_t_ptr != nullptr ? *d_t_ptr : t_start) + t_rel;
    const uint32_t tid_val = tok_ids[t];
    const uint32_t q_tok = tid_val / D;
    const uint32_t r_tok = tid_val - q_tok * D;
    const uint32_t wid_e = emb_base[u] + q_tok;
    const uint32_t n_words = (D * 3U) >> 2U;
    const uint32_t* row_ptr = reinterpret_cast<const uint32_t*>(
        W_packed + (static_cast<size_t>(wid_e) * D * D + static_cast<size_t>(r_tok) * D) * 3ULL);
    if (c < n_words) {
        s_row[c] = row_ptr[c];
    }
    __syncthreads();
    X[(static_cast<size_t>(dst_emb[u]) * stride_T + t) * D + c] = unpack_i24_from_row_u32_signed(s_row, c);
}

// Coalesced 128-bit (uint4 / cp.async.cg.16) 3-Stage Pipelined Split-K Decode GEMV for D=128 (t_count == 1):
// - 3-stage cp.async ring buffer cuts SMEM barriers in half (1 __syncthreads() per 16-row kt chunk!).
// - Fused Split-K epilogue via coherent L2 partial buffer + self-resetting atomic arrival counter
//   eliminates separate epilogue kernel launches (~100 fewer launches/tok, 100% bit-exact int64 sum!).
// Grid: (num_slots, num_splits), Block: 128 threads (1 thread per output column c = 0..127).
__launch_bounds__(128, 8)
__global__ void kernel_wave_linear_gemv_u4_128(
    const uint32_t* __restrict__ slots,
    uint32_t num_slots,
    const uint32_t* __restrict__ lin_mm_offsets,
    const uint32_t* __restrict__ lin_mm_src_x,
    const uint32_t* __restrict__ lin_mm_wid,
    const uint32_t* __restrict__ dst_lin,
    const uint32_t* __restrict__ res_en,
    const uint32_t* __restrict__ src_res,
    const int32_t*  __restrict__ beta,
    const uint8_t*  __restrict__ W_packed,
    uint32_t t_val,
    uint32_t stride_T,
    int32_t* __restrict__ X,
    int64_t* __restrict__ partial_acc_opt,
    uint32_t* __restrict__ arrive_cnt_opt,
    const uint32_t* __restrict__ d_t_ptr) {
    const uint32_t s_idx = blockIdx.x;
    const uint32_t split_id = blockIdx.y;
    const uint32_t num_splits = gridDim.y;
    if (s_idx >= num_slots) return;

    const uint32_t tid = threadIdx.x;  // 0..127 -> output column c = tid
    const uint32_t u = slots[s_idx];
    const uint32_t t = (d_t_ptr != nullptr) ? *d_t_ptr : t_val;
    const uint32_t p0 = lin_mm_offsets[u];
    const uint32_t p1 = lin_mm_offsets[u + 1U];
    const uint32_t total_kt = (p1 - p0) * 8U;  // 8 chunks of 16 rows per 128-row weight tile
    const uint32_t kt_begin = (total_kt * split_id) / num_splits;
    const uint32_t kt_end   = (total_kt * (split_id + 1U)) / num_splits;

    int64_t acc = 0LL;

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    alignas(16) __shared__ uint8_t sRaw[3][6144];
    alignas(16) __shared__ int32_t sX[3][16];

    const uint32_t w0 = (tid * 3U) >> 2U;
    const uint32_t w1 = (tid * 3U + 2U) >> 2U;
    const uint32_t r = tid & 3U;
    const uint32_t perm = (r == 0U) ? 0xA210U : ((r == 1U) ? 0xD543U : ((r == 2U) ? 0xC432U : 0xB321U));

    auto issue_kt = [&](uint32_t kt, uint32_t st) {
        const uint32_t p = p0 + (kt >> 3U);
        const uint32_t k0 = (kt & 7U) * 16U;
        const uint8_t* w_base =
            W_packed + static_cast<size_t>(lin_mm_wid[p]) * 49152ULL + static_cast<size_t>(k0) * 384ULL;
        cp_async_cg_16(&sRaw[st][tid * 16U],               w_base + tid * 16U);
        cp_async_cg_16(&sRaw[st][(tid + 128U) * 16U],      w_base + (tid + 128U) * 16U);
        cp_async_cg_16(&sRaw[st][(tid + 256U) * 16U],      w_base + (tid + 256U) * 16U);
        cp_async_commit();
        if (tid < 16U) {
            const uint32_t sx = lin_mm_src_x[p];
            sX[st][tid] = __ldg(&X[(static_cast<size_t>(sx) * stride_T + t) * 128ULL + k0 + tid]);
        }
    };

    const uint32_t n_kt = kt_end - kt_begin;
    if (n_kt > 0U) {
        issue_kt(kt_begin, 0U);
        if (n_kt > 1U) {
            issue_kt(kt_begin + 1U, 1U);
        }
    }

    uint32_t st = 0U;
    uint32_t issue_st = 2U;
    for (uint32_t it = 0U; it < n_kt; ++it) {
        if (it + 1U < n_kt) {
            cp_async_wait_group<1>();
        } else {
            cp_async_wait_group<0>();
        }
        __syncthreads();  // 1 barrier/iter: guarantees stage `st` is ready AND stage `issue_st` was consumed!

        if (it + 2U < n_kt) {
            issue_kt(kt_begin + it + 2U, issue_st);
        }

        const uint32_t* srow = reinterpret_cast<const uint32_t*>(&sRaw[st][0]);
        #pragma unroll
        for (uint32_t kr = 0U; kr < 16U; ++kr) {
            const uint32_t* rp = srow + kr * 96U;
            const int32_t wv = static_cast<int32_t>(__byte_perm(rp[w0], rp[w1], perm));
            acc += static_cast<int64_t>(sX[st][kr]) * static_cast<int64_t>(wv);
        }

        st = (st == 2U) ? 0U : (st + 1U);
        issue_st = (issue_st == 2U) ? 0U : (issue_st + 1U);
    }
#else
    for (uint32_t kt = kt_begin; kt < kt_end; ++kt) {
        const uint32_t p = p0 + (kt >> 3U);
        const uint32_t k0 = (kt & 7U) * 16U;
        const uint32_t sx = lin_mm_src_x[p];
        const uint8_t* w_tile = W_packed + static_cast<size_t>(lin_mm_wid[p]) * 49152ULL;
        for (uint32_t kr = 0U; kr < 16U; ++kr) {
            const int32_t xv = X[(static_cast<size_t>(sx) * stride_T + t) * 128ULL + k0 + kr];
            const int32_t wv = unpack_i24_3bytes(w_tile + (static_cast<size_t>(k0 + kr) * 128ULL + tid) * 3ULL);
            acc += static_cast<int64_t>(xv) * static_cast<int64_t>(wv);
        }
    }
#endif

    if (num_splits == 1U) {
        const int32_t q = sat_round_shift12(acc);
        const int32_t bv = beta[static_cast<size_t>(u) * 128ULL + tid];
        const int32_t rv = X[(static_cast<size_t>(src_res[u]) * stride_T + t) * 128ULL + tid];
        const int64_t z = static_cast<int64_t>(q) + static_cast<int64_t>(bv) +
                          static_cast<int64_t>(res_en[u]) * static_cast<int64_t>(rv);
        X[(static_cast<size_t>(dst_lin[u]) * stride_T + t) * 128ULL + tid] = static_cast<int32_t>(clamp_int24(z));
    } else {
        partial_acc_opt[(static_cast<size_t>(s_idx) * num_splits + split_id) * 128ULL + tid] = acc;
        __threadfence();
        __syncthreads();
        __shared__ uint32_t s_is_last;
        if (tid == 0U) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
            uint32_t prev = 0U;
            asm volatile(
                "atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;\n"
                : "=r"(prev)
                : "l"(&arrive_cnt_opt[s_idx])
                : "memory");
#else
            const uint32_t prev = atomicAdd(&arrive_cnt_opt[s_idx], 1U);
            __threadfence();
#endif
            if (prev + 1U == num_splits) {
                atomicExch(&arrive_cnt_opt[s_idx], 0U);
                s_is_last = 1U;
            } else {
                s_is_last = 0U;
            }
        }
        __syncthreads();
        if (s_is_last != 0U) {
            int64_t total_acc = 0LL;
            const size_t base = static_cast<size_t>(s_idx) * num_splits * 128ULL + tid;
            for (uint32_t s = 0U; s < num_splits; ++s) {
                total_acc += __ldcg(&partial_acc_opt[base + static_cast<size_t>(s) * 128ULL]);
            }
            const int32_t q = sat_round_shift12(total_acc);
            const int32_t bv = beta[static_cast<size_t>(u) * 128ULL + tid];
            const int32_t rv = X[(static_cast<size_t>(src_res[u]) * stride_T + t) * 128ULL + tid];
            const int64_t z = static_cast<int64_t>(q) + static_cast<int64_t>(bv) +
                              static_cast<int64_t>(res_en[u]) * static_cast<int64_t>(rv);
            X[(static_cast<size_t>(dst_lin[u]) * stride_T + t) * 128ULL + tid] = static_cast<int32_t>(clamp_int24(z));
        }
    }
}

// Coalesced Vectorized Decode GEMV Kernel (t_count == 1, used for D=16):
// Direct __ldg uint32 weight loads + double-buffered sX[2][D] + 4x __byte_perm sign-extend unpack.
template <uint32_t D_CONST>
__global__ void kernel_wave_linear_gemv_vec(
    const uint32_t* __restrict__ slots,
    uint32_t num_slots,
    const uint32_t* __restrict__ lin_mm_offsets,
    const uint32_t* __restrict__ lin_mm_src_x,
    const uint32_t* __restrict__ lin_mm_wid,
    const uint32_t* __restrict__ dst_lin,
    const uint32_t* __restrict__ res_en,
    const uint32_t* __restrict__ src_res,
    const int32_t*  __restrict__ beta,
    const uint8_t*  __restrict__ W_packed,
    uint32_t t_val,
    uint32_t stride_T,
    int32_t* __restrict__ X,
    const uint32_t* __restrict__ d_t_ptr = nullptr) {
    constexpr uint32_t COL_TILES = (D_CONST == 128U) ? 16U : 1U;
    constexpr uint32_t COLS_PER_BLK = D_CONST / COL_TILES;  // 8 (D=128) or 16 (D=16)

    const uint32_t s_idx = blockIdx.x / COL_TILES;
    const uint32_t col_tile = blockIdx.x - s_idx * COL_TILES;
    if (s_idx >= num_slots) return;

    const uint32_t t = (d_t_ptr != nullptr) ? *d_t_ptr : t_val;

    const uint32_t tid = threadIdx.x;  // 0..127 (D=128) or 0..63 (D=16)
    const uint32_t u = slots[s_idx];
    const uint32_t c_base = col_tile * COLS_PER_BLK;
    const uint32_t p0 = lin_mm_offsets[u];
    const uint32_t p1 = lin_mm_offsets[u + 1U];

    alignas(16) __shared__ int32_t sX[2][D_CONST];
    alignas(16) __shared__ int64_t sRed[4][COLS_PER_BLK];

    int64_t acc0 = 0LL, acc1 = 0LL, acc2 = 0LL, acc3 = 0LL;

    if (p0 < p1 && tid < D_CONST) {
        const uint32_t sx0 = lin_mm_src_x[p0];
        sX[0][tid] = __ldg(&X[(static_cast<size_t>(sx0) * stride_T + t) * D_CONST + tid]);
    }
    __syncthreads();

    if constexpr (D_CONST == 128U) {
        const uint32_t kr0 = tid >> 1U;   // 0..63 -> rows kr0 and kr0 + 64
        const uint32_t cq = tid & 1U;     // 0..1  -> cols c_base + cq*4 + {0..3}
        const uint32_t col_byte_off = (c_base + cq * 4U) * 3U;  // multiple of 12 -> 4-byte aligned

        for (uint32_t p = p0; p < p1; ++p) {
            const uint32_t st = (p - p0) & 1U;
            const uint32_t nst = st ^ 1U;
            if (p + 1U < p1) {
                const uint32_t sx_next = lin_mm_src_x[p + 1U];
                sX[nst][tid] = __ldg(&X[(static_cast<size_t>(sx_next) * stride_T + t) * 128ULL + tid]);
            }

            const uint8_t* w_tile = W_packed + static_cast<size_t>(lin_mm_wid[p]) * 128ULL * 128ULL * 3ULL;
            const uint32_t* wp0 = reinterpret_cast<const uint32_t*>(
                w_tile + static_cast<size_t>(kr0) * 384ULL + col_byte_off);
            const uint32_t* wp1 = reinterpret_cast<const uint32_t*>(
                w_tile + static_cast<size_t>(kr0 + 64U) * 384ULL + col_byte_off);

            // Issue all 6 32-bit loads together for maximum HBM3 memory-level parallelism
            const uint32_t a0 = __ldg(wp0 + 0U);
            const uint32_t a1 = __ldg(wp0 + 1U);
            const uint32_t a2 = __ldg(wp0 + 2U);
            const uint32_t b0 = __ldg(wp1 + 0U);
            const uint32_t b1 = __ldg(wp1 + 1U);
            const uint32_t b2 = __ldg(wp1 + 2U);

            int32_t w0, w1, w2, w3;
            unpack_4_i24_from_3u32(a0, a1, a2, w0, w1, w2, w3);
            const int64_t xk0 = static_cast<int64_t>(sX[st][kr0]);
            acc0 += xk0 * static_cast<int64_t>(w0);
            acc1 += xk0 * static_cast<int64_t>(w1);
            acc2 += xk0 * static_cast<int64_t>(w2);
            acc3 += xk0 * static_cast<int64_t>(w3);

            unpack_4_i24_from_3u32(b0, b1, b2, w0, w1, w2, w3);
            const int64_t xk1 = static_cast<int64_t>(sX[st][kr0 + 64U]);
            acc0 += xk1 * static_cast<int64_t>(w0);
            acc1 += xk1 * static_cast<int64_t>(w1);
            acc2 += xk1 * static_cast<int64_t>(w2);
            acc3 += xk1 * static_cast<int64_t>(w3);

            __syncthreads();
        }

        // Reduce across 16 kr lanes per warp sharing the same cq (offsets 16, 8, 4, 2)
        #pragma unroll
        for (int off = 16; off >= 2; off >>= 1) {
            acc0 += __shfl_down_sync(0xffffffffu, acc0, off);
            acc1 += __shfl_down_sync(0xffffffffu, acc1, off);
            acc2 += __shfl_down_sync(0xffffffffu, acc2, off);
            acc3 += __shfl_down_sync(0xffffffffu, acc3, off);
        }

        const uint32_t warp_id = tid >> 5U;
        const uint32_t lane = tid & 31U;
        if (lane < 2U) {
            sRed[warp_id][lane * 4U + 0U] = acc0;
            sRed[warp_id][lane * 4U + 1U] = acc1;
            sRed[warp_id][lane * 4U + 2U] = acc2;
            sRed[warp_id][lane * 4U + 3U] = acc3;
        }
        __syncthreads();

        if (tid < 8U) {
            const int64_t total_acc = sRed[0][tid] + sRed[1][tid] + sRed[2][tid] + sRed[3][tid];
            const uint32_t cc = c_base + tid;
            const int32_t q = sat_round_shift12(total_acc);
            const int32_t bv = beta[static_cast<size_t>(u) * 128ULL + cc];
            const int32_t rv = X[(static_cast<size_t>(src_res[u]) * stride_T + t) * 128ULL + cc];
            const int64_t z = static_cast<int64_t>(q) + static_cast<int64_t>(bv) +
                              static_cast<int64_t>(res_en[u]) * static_cast<int64_t>(rv);
            X[(static_cast<size_t>(dst_lin[u]) * stride_T + t) * 128ULL + cc] = static_cast<int32_t>(clamp_int24(z));
        }
    } else {
        const uint32_t kr = tid >> 2U;  // 0..15
        const uint32_t cq = tid & 3U;   // 0..3 -> cols cq*4 + {0..3}
        const uint32_t col_byte_off = cq * 12U;

        for (uint32_t p = p0; p < p1; ++p) {
            const uint32_t st = (p - p0) & 1U;
            const uint32_t nst = st ^ 1U;
            if (p + 1U < p1 && tid < 16U) {
                const uint32_t sx_next = lin_mm_src_x[p + 1U];
                sX[nst][tid] = __ldg(&X[(static_cast<size_t>(sx_next) * stride_T + t) * 16ULL + tid]);
            }

            const uint8_t* w_tile = W_packed + static_cast<size_t>(lin_mm_wid[p]) * 16ULL * 16ULL * 3ULL;
            const uint32_t* wp = reinterpret_cast<const uint32_t*>(
                w_tile + static_cast<size_t>(kr) * 48ULL + col_byte_off);
            const uint32_t a0 = __ldg(wp + 0U);
            const uint32_t a1 = __ldg(wp + 1U);
            const uint32_t a2 = __ldg(wp + 2U);
            int32_t w0, w1, w2, w3;
            unpack_4_i24_from_3u32(a0, a1, a2, w0, w1, w2, w3);
            const int64_t xk = static_cast<int64_t>(sX[st][kr]);
            acc0 += xk * static_cast<int64_t>(w0);
            acc1 += xk * static_cast<int64_t>(w1);
            acc2 += xk * static_cast<int64_t>(w2);
            acc3 += xk * static_cast<int64_t>(w3);

            __syncthreads();
        }

        #pragma unroll
        for (int off = 16; off >= 4; off >>= 1) {
            acc0 += __shfl_down_sync(0xffffffffu, acc0, off);
            acc1 += __shfl_down_sync(0xffffffffu, acc1, off);
            acc2 += __shfl_down_sync(0xffffffffu, acc2, off);
            acc3 += __shfl_down_sync(0xffffffffu, acc3, off);
        }

        const uint32_t warp_id = tid >> 5U;
        const uint32_t lane = tid & 31U;
        if (lane < 4U) {
            sRed[warp_id][lane * 4U + 0U] = acc0;
            sRed[warp_id][lane * 4U + 1U] = acc1;
            sRed[warp_id][lane * 4U + 2U] = acc2;
            sRed[warp_id][lane * 4U + 3U] = acc3;
        }
        __syncthreads();

        if (tid < 16U) {
            const int64_t total_acc = sRed[0][tid] + sRed[1][tid];
            const int32_t q = sat_round_shift12(total_acc);
            const int32_t bv = beta[static_cast<size_t>(u) * 16ULL + tid];
            const int32_t rv = X[(static_cast<size_t>(src_res[u]) * stride_T + t) * 16ULL + tid];
            const int64_t z = static_cast<int64_t>(q) + static_cast<int64_t>(bv) +
                              static_cast<int64_t>(res_en[u]) * static_cast<int64_t>(rv);
            X[(static_cast<size_t>(dst_lin[u]) * stride_T + t) * 16ULL + tid] = static_cast<int32_t>(clamp_int24(z));
        }
    }
}

// Upgraded Wave Linear Scalar Kernel: M_tile = 32 tokens per block (4 tokens/thread -> 4x weight reuse!)
// with cp.async uint4 weight staging + __byte_perm int24 unpack + bank-conflict-free sX + fused Acc_lin capture.
// Grid: (num_slots * col_tiles, ceil(t_count / 32)), Block: 128 threads (8 r-lanes x 16 c-lanes).
template <uint32_t D_CONST>
__global__ void kernel_wave_linear_scalar_tiled(
    const uint32_t* __restrict__ slots,
    uint32_t num_slots,
    const uint32_t* __restrict__ lin_mm_offsets,
    const uint32_t* __restrict__ lin_mm_src_x,
    const uint32_t* __restrict__ lin_mm_wid,
    const uint32_t* __restrict__ dst_lin,
    const uint32_t* __restrict__ res_en,
    const uint32_t* __restrict__ src_res,
    const int32_t*  __restrict__ beta,
    const uint8_t*  __restrict__ W_packed,
    uint32_t t_start,
    uint32_t t_count,
    uint32_t stride_T,
    int32_t* __restrict__ X,
    unsigned int* __restrict__ idle_sink_opt,
    int64_t* __restrict__ acc_out_opt,
    uint32_t acc_index_by_u) {
    constexpr uint32_t M_TILE = 32U;
    constexpr uint32_t COL_TILES = (D_CONST == 128U) ? 8U : 1U;
    constexpr uint32_t K_TILE = (D_CONST == 128U) ? 32U : 16U;
    constexpr uint32_t K_SUBS = D_CONST / K_TILE;
    constexpr uint32_t N_CP_VECS = K_TILE * 3U;

    const uint32_t s_idx = blockIdx.x / COL_TILES;
    const uint32_t col_tile = blockIdx.x - s_idx * COL_TILES;
    const uint32_t t_tile = blockIdx.y * M_TILE;
    if (s_idx >= num_slots || t_tile >= t_count) return;

    const uint32_t tid = threadIdx.x;  // 128 threads: 8 r-lanes (r_loc=tid>>4) x 16 c-lanes (c_loc=tid&15)
    const uint32_t r_loc = tid >> 4U;  // 0..7 -> owns rows r_loc + {0, 8, 16, 24}
    const uint32_t c_loc = tid & 15U;  // 0..15
    const uint32_t u = slots[s_idx];
    const uint32_t c_base = col_tile * 16U;
    const uint32_t rows_active = (t_count - t_tile < M_TILE) ? (t_count - t_tile) : M_TILE;
    const uint32_t p0 = lin_mm_offsets[u];
    const uint32_t p1 = lin_mm_offsets[u + 1U];
    const uint32_t total_kt = (p1 - p0) * K_SUBS;

    alignas(16) __shared__ uint8_t sRaw[2][K_TILE][48];
    alignas(16) __shared__ int32_t sX[M_TILE][K_TILE + 1U];  // +1 pad eliminates 8-way SMEM bank conflicts

    const uint32_t cp_r = tid / 3U;
    const uint32_t cp_v = tid - cp_r * 3U;

    int64_t acc0 = 0LL, acc1 = 0LL, acc2 = 0LL, acc3 = 0LL;

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    auto issue_w = [&](uint32_t kt, uint32_t stage) {
        if (tid < N_CP_VECS) {
            const uint32_t p = p0 + ((K_SUBS == 4U) ? (kt >> 2U) : kt);
            const uint32_t k0 = (K_SUBS == 4U) ? ((kt & 3U) * 32U) : 0U;
            const uint8_t* w_tile = W_packed + static_cast<size_t>(lin_mm_wid[p]) * D_CONST * D_CONST * 3ULL;
            cp_async_cg_16(
                &sRaw[stage][cp_r][cp_v * 16U],
                w_tile + (static_cast<size_t>(k0 + cp_r) * D_CONST + c_base) * 3ULL + cp_v * 16U);
        }
        cp_async_commit();
    };

    if (total_kt > 0U) {
        issue_w(0U, 0U);
    }

    for (uint32_t kt = 0U; kt < total_kt; ++kt) {
        const uint32_t st = kt & 1U;
        const uint32_t nst = st ^ 1U;
        const uint32_t p = p0 + ((K_SUBS == 4U) ? (kt >> 2U) : kt);
        const uint32_t k0 = (K_SUBS == 4U) ? ((kt & 3U) * 32U) : 0U;
        const uint32_t sx = lin_mm_src_x[p];
        const int32_t* x_sx_base = X + static_cast<size_t>(sx) * stride_T * D_CONST + k0;

        // Cooperatively load sX[32][K_TILE] across 128 threads
        #pragma unroll
        for (uint32_t m = 0U; m < 4U; ++m) {
            const uint32_t r = r_loc + m * 8U;
            const uint32_t t_glob = t_start + t_tile + r;
            if constexpr (K_TILE == 32U) {
                if (r < rows_active) {
                    const int32_t* xrow = x_sx_base + static_cast<size_t>(t_glob) * D_CONST;
                    sX[r][c_loc] = xrow[c_loc];
                    sX[r][c_loc + 16U] = xrow[c_loc + 16U];
                } else {
                    sX[r][c_loc] = 0;
                    sX[r][c_loc + 16U] = 0;
                }
            } else {
                sX[r][c_loc] = (r < rows_active)
                                   ? x_sx_base[static_cast<size_t>(t_glob) * D_CONST + c_loc]
                                   : 0;
            }
        }

        if (kt + 1U < total_kt) {
            issue_w(kt + 1U, nst);
            cp_async_wait_group<1>();
        } else {
            cp_async_wait_group<0>();
        }
        __syncthreads();

        #pragma unroll
        for (uint32_t kr = 0U; kr < K_TILE; ++kr) {
            const int64_t wv = static_cast<int64_t>(unpack_i24_from_row_u32_signed(
                reinterpret_cast<const uint32_t*>(&sRaw[st][kr][0]), c_loc));
            acc0 += static_cast<int64_t>(sX[r_loc +  0U][kr]) * wv;
            acc1 += static_cast<int64_t>(sX[r_loc +  8U][kr]) * wv;
            acc2 += static_cast<int64_t>(sX[r_loc + 16U][kr]) * wv;
            acc3 += static_cast<int64_t>(sX[r_loc + 24U][kr]) * wv;
        }
        __syncthreads();
    }
#else
    for (uint32_t p = p0; p < p1; ++p) {
        const uint32_t sx = lin_mm_src_x[p];
        const uint8_t* w_tile = W_packed + static_cast<size_t>(lin_mm_wid[p]) * D_CONST * D_CONST * 3ULL;
        for (uint32_t k = 0U; k < D_CONST; ++k) {
            const int64_t wv = static_cast<int64_t>(
                unpack_i24_3bytes(w_tile + (static_cast<size_t>(k) * D_CONST + c_base + c_loc) * 3ULL));
            if (r_loc +  0U < rows_active) acc0 += static_cast<int64_t>(X[(static_cast<size_t>(sx) * stride_T + t_start + t_tile + r_loc +  0U) * D_CONST + k]) * wv;
            if (r_loc +  8U < rows_active) acc1 += static_cast<int64_t>(X[(static_cast<size_t>(sx) * stride_T + t_start + t_tile + r_loc +  8U) * D_CONST + k]) * wv;
            if (r_loc + 16U < rows_active) acc2 += static_cast<int64_t>(X[(static_cast<size_t>(sx) * stride_T + t_start + t_tile + r_loc + 16U) * D_CONST + k]) * wv;
            if (r_loc + 24U < rows_active) acc3 += static_cast<int64_t>(X[(static_cast<size_t>(sx) * stride_T + t_start + t_tile + r_loc + 24U) * D_CONST + k]) * wv;
        }
    }
#endif

    const uint32_t cc = c_base + c_loc;
    const int32_t bv = beta[static_cast<size_t>(u) * D_CONST + cc];
    const int64_t r_en = static_cast<int64_t>(res_en[u]);
    const uint32_t s_res = src_res[u];
    const uint32_t d_drawer = dst_lin[u];
    const uint32_t out_slot = acc_index_by_u ? u : s_idx;

    auto store_row = [&](uint32_t r, int64_t acc) {
        if (r >= rows_active) return;
        const uint32_t t = t_start + t_tile + r;
        const int32_t q = sat_round_shift12(acc);
        const int32_t rv = X[(static_cast<size_t>(s_res) * stride_T + t) * D_CONST + cc];
        const int64_t z = static_cast<int64_t>(q) + static_cast<int64_t>(bv) + r_en * static_cast<int64_t>(rv);
        const int32_t out_val = static_cast<int32_t>(clamp_int24(z));
        if (idle_sink_opt != nullptr) {
            const uint32_t bucket = (u + r) & (IDLE_SINK_BUCKETS - 1U);
            atomicAdd(&idle_sink_opt[static_cast<size_t>(bucket) * D_CONST + cc], static_cast<unsigned int>(out_val));
        } else {
            X[(static_cast<size_t>(d_drawer) * stride_T + t) * D_CONST + cc] = out_val;
            if (acc_out_opt != nullptr) {
                acc_out_opt[(static_cast<size_t>(out_slot) * stride_T + t) * D_CONST + cc] = acc;
            }
        }
    };
    store_row(r_loc +  0U, acc0);
    store_row(r_loc +  8U, acc1);
    store_row(r_loc + 16U, acc2);
    store_row(r_loc + 24U, acc3);
}

// Hopper sm_90a 3x3 PTX IMMA Kernel — Batch/Prefill Path (t_count > 16):
// 2D warp tiling (M_WARPS x N_WARPS): each warp computes 16x16 (~90 regs/thread -> 0 B spills!).
//   D=128, M_WARPS=4, N_WARPS=2 -> M_tile=64,  N_tile=32 (256 threads, 2 blocks/SM, COL_TILES=4)
//   D=128, M_WARPS=8, N_WARPS=2 -> M_tile=128, N_tile=32 (512 threads, 1 block/SM,  COL_TILES=4, 8x W reuse)
//   D=16,  M_WARPS=4/8, N_WARPS=1 -> M_tile=64/128, N_tile=16 (COL_TILES=1)
// Zero sX SMEM (direct uint4 register load + __byte_perm), cp.async.cg double-buffered sRaw,
// conflict-free swizzled sW0/sW1/sW2, 5-diagonal int32 IMMA accumulation, zero sRed, fused Acc_lin capture!
template <uint32_t D_CONST, uint32_t M_WARPS, uint32_t N_WARPS>
__launch_bounds__(M_WARPS * N_WARPS * 32U, (M_WARPS * N_WARPS >= 16U) ? 1U : ((M_WARPS * N_WARPS >= 8U) ? 2U : 4U))
__global__ void kernel_wave_linear_imma_batch(
    const uint32_t* __restrict__ slots,
    uint32_t num_slots,
    const uint32_t* __restrict__ lin_mm_offsets,
    const uint32_t* __restrict__ lin_mm_src_x,
    const uint32_t* __restrict__ lin_mm_wid,
    const uint32_t* __restrict__ dst_lin,
    const uint32_t* __restrict__ res_en,
    const uint32_t* __restrict__ src_res,
    const int32_t*  __restrict__ beta,
    const uint8_t*  __restrict__ W_packed,
    uint32_t t_start,
    uint32_t t_count,
    uint32_t stride_T,
    int32_t* __restrict__ X,
    unsigned int* __restrict__ idle_sink_opt,
    int64_t* __restrict__ acc_out_opt,
    uint32_t acc_index_by_u) {
    constexpr uint32_t M_TILE = M_WARPS * 16U;
    constexpr uint32_t N_TILE = N_WARPS * 16U;        // 32 for D=128, 16 for D=16
    constexpr uint32_t COL_TILES = D_CONST / N_TILE;  // 4 for D=128, 1 for D=16
    constexpr uint32_t K_TILE = (D_CONST == 128U) ? 32U : 16U;
    constexpr uint32_t K_SUBS = D_CONST / K_TILE;     // 4 for D=128, 1 for D=16
    constexpr uint32_t ROW_BYTES = N_TILE * 3U;       // 96 for N_TILE=32, 48 for N_TILE=16
    constexpr uint32_t VECS_PER_ROW = ROW_BYTES / 16U;
    constexpr uint32_t N_CP_VECS = K_TILE * VECS_PER_ROW;  // 192 for D=128/N32, 48 for D=16/N16
    constexpr uint32_t UNPACK_TOTAL = N_TILE * 8U;    // 256 for N_TILE=32, 128 for N_TILE=16

    const uint32_t s_idx = blockIdx.x / COL_TILES;
    const uint32_t col_tile = blockIdx.x - s_idx * COL_TILES;
    const uint32_t t_tile = blockIdx.y * M_TILE;
    if (s_idx >= num_slots || t_tile >= t_count) return;

    const uint32_t u = slots[s_idx];
    const uint32_t c_base = col_tile * N_TILE;
    const uint32_t p0 = lin_mm_offsets[u];
    const uint32_t p1 = lin_mm_offsets[u + 1U];
    const uint32_t rows_active = (t_count - t_tile < M_TILE) ? (t_count - t_tile) : M_TILE;

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const uint32_t tid = threadIdx.x;    // 0..(M_WARPS * N_WARPS * 32 - 1)
    const uint32_t warp_id = tid >> 5U;
    const uint32_t warp_m = (N_WARPS == 2U) ? (warp_id >> 1U) : warp_id;
    const uint32_t warp_n = (N_WARPS == 2U) ? (warp_id & 1U) : 0U;
    const uint32_t lane = tid & 31U;
    const uint32_t g_id = lane >> 2U;    // 0..7
    const uint32_t t_grp = lane & 3U;    // 0..3

    alignas(16) __shared__ uint8_t  sRaw[2][K_TILE][ROW_BYTES];
    alignas(16) __shared__ uint32_t sW0[N_TILE][8];
    alignas(16) __shared__ uint32_t sW1[N_TILE][8];
    alignas(16) __shared__ uint32_t sW2[N_TILE][8];

    int64_t acc64[2][4] = {{0LL, 0LL, 0LL, 0LL}, {0LL, 0LL, 0LL, 0LL}};
    ImmaDiagAcc diag[2];
    diag[0].zero();
    diag[1].zero();

    const uint32_t total_kt = (p1 - p0) * K_SUBS;
    const uint32_t r0 = warp_m * 16U + g_id;
    const bool r0_valid = (r0 < rows_active);
    const bool r1_valid = (r0 + 8U < rows_active);
    const uint32_t t0_glob = t_start + t_tile + r0;

    auto issue_w = [&](uint32_t kt, uint32_t stage) {
        if (tid < N_CP_VECS) {
            const uint32_t cp_kr = tid / VECS_PER_ROW;
            const uint32_t cp_vec = tid - cp_kr * VECS_PER_ROW;
            const uint32_t p = p0 + ((K_SUBS == 4U) ? (kt >> 2U) : kt);
            const uint32_t k0 = (K_SUBS == 4U) ? ((kt & 3U) * 32U) : 0U;
            const uint8_t* w_tile = W_packed + static_cast<size_t>(lin_mm_wid[p]) * D_CONST * D_CONST * 3ULL;
            cp_async_cg_16(
                &sRaw[stage][cp_kr][cp_vec * 16U],
                w_tile + (static_cast<size_t>(k0 + cp_kr) * D_CONST + c_base) * 3ULL + cp_vec * 16U);
        }
        cp_async_commit();
    };

    if (total_kt > 0U) {
        issue_w(0U, 0U);
    }

    uint32_t since_flush = 0U;
    for (uint32_t kt = 0U; kt < total_kt; ++kt) {
        const uint32_t st = kt & 1U;
        const uint32_t nst = st ^ 1U;
        const uint32_t p = p0 + ((K_SUBS == 4U) ? (kt >> 2U) : kt);
        const uint32_t k0 = (K_SUBS == 4U) ? ((kt & 3U) * 32U) : 0U;
        const uint32_t sx = lin_mm_src_x[p];

        if (kt + 1U < total_kt) {
            issue_w(kt + 1U, nst);
            cp_async_wait_group<1>();
        } else {
            cp_async_wait_group<0>();
        }
        __syncthreads();

        // Unpack W from sRaw[st] into conflict-free sW0/sW1/sW2 (1 entry per thread for tid < UNPACK_TOTAL!)
        if (tid < UNPACK_TOTAL) {
            const uint32_t unpack_c = tid & (N_TILE - 1U);
            const uint32_t unpack_kg = tid >> ((N_WARPS == 2U) ? 5U : 4U);  // 0..7
            const uint32_t unpack_w0 = (unpack_c * 3U) >> 2U;
            const uint32_t unpack_w1 = (unpack_c * 3U + 2U) >> 2U;
            const uint32_t unpack_perm = col_extract_perm_raw(unpack_c);
            const uint32_t unpack_swiz = sw_swizzle(unpack_c, unpack_kg);
            if constexpr (D_CONST == 128U) {
                const uint32_t kr0 = unpack_kg * 4U;
                const uint32_t v0 = extract_raw_3b_from_row_u32(
                    reinterpret_cast<const uint32_t*>(&sRaw[st][kr0 + 0U][0]), unpack_w0, unpack_w1, unpack_perm);
                const uint32_t v1 = extract_raw_3b_from_row_u32(
                    reinterpret_cast<const uint32_t*>(&sRaw[st][kr0 + 1U][0]), unpack_w0, unpack_w1, unpack_perm);
                const uint32_t v2 = extract_raw_3b_from_row_u32(
                    reinterpret_cast<const uint32_t*>(&sRaw[st][kr0 + 2U][0]), unpack_w0, unpack_w1, unpack_perm);
                const uint32_t v3 = extract_raw_3b_from_row_u32(
                    reinterpret_cast<const uint32_t*>(&sRaw[st][kr0 + 3U][0]), unpack_w0, unpack_w1, unpack_perm);
                uint32_t wp0, wp1, wp2;
                pack_4i32_to_3planes(make_uint4(v0, v1, v2, v3), wp0, wp1, wp2);
                sW0[unpack_c][unpack_swiz] = wp0;
                sW1[unpack_c][unpack_swiz] = wp1;
                sW2[unpack_c][unpack_swiz] = wp2;
            } else {
                if (unpack_kg < 4U) {
                    const uint32_t kr0 = unpack_kg * 4U;
                    const uint32_t v0 = extract_raw_3b_from_row_u32(
                        reinterpret_cast<const uint32_t*>(&sRaw[st][kr0 + 0U][0]), unpack_w0, unpack_w1, unpack_perm);
                    const uint32_t v1 = extract_raw_3b_from_row_u32(
                        reinterpret_cast<const uint32_t*>(&sRaw[st][kr0 + 1U][0]), unpack_w0, unpack_w1, unpack_perm);
                    const uint32_t v2 = extract_raw_3b_from_row_u32(
                        reinterpret_cast<const uint32_t*>(&sRaw[st][kr0 + 2U][0]), unpack_w0, unpack_w1, unpack_perm);
                    const uint32_t v3 = extract_raw_3b_from_row_u32(
                        reinterpret_cast<const uint32_t*>(&sRaw[st][kr0 + 3U][0]), unpack_w0, unpack_w1, unpack_perm);
                    uint32_t wp0, wp1, wp2;
                    pack_4i32_to_3planes(make_uint4(v0, v1, v2, v3), wp0, wp1, wp2);
                    sW0[unpack_c][unpack_swiz] = wp0;
                    sW1[unpack_c][unpack_swiz] = wp1;
                    sW2[unpack_c][unpack_swiz] = wp2;
                } else {
                    sW0[unpack_c][unpack_swiz] = 0U;
                    sW1[unpack_c][unpack_swiz] = 0U;
                    sW2[unpack_c][unpack_swiz] = 0U;
                }
            }
        }

        // Load X directly into registers via 16-byte aligned uint4 loads (0 SMEM for X!)
        const int32_t* x_sx_base = X + static_cast<size_t>(sx) * stride_T * D_CONST;
        uint32_t a0_0, a0_1, a0_2, a0_3;
        uint32_t a1_0, a1_1, a1_2, a1_3;
        uint32_t a2_0, a2_1, a2_2, a2_3;
        const uint4 vx0 = r0_valid
                              ? *reinterpret_cast<const uint4*>(&x_sx_base[static_cast<size_t>(t0_glob) * D_CONST + k0 + t_grp * 4U])
                              : make_uint4(0U, 0U, 0U, 0U);
        const uint4 vx1 = r1_valid
                              ? *reinterpret_cast<const uint4*>(&x_sx_base[static_cast<size_t>(t0_glob + 8U) * D_CONST + k0 + t_grp * 4U])
                              : make_uint4(0U, 0U, 0U, 0U);
        pack_4i32_to_3planes(vx0, a0_0, a1_0, a2_0);
        pack_4i32_to_3planes(vx1, a0_1, a1_1, a2_1);
        if constexpr (D_CONST == 128U) {
            const uint4 vx2 = r0_valid
                                  ? *reinterpret_cast<const uint4*>(&x_sx_base[static_cast<size_t>(t0_glob) * D_CONST + k0 + 16U + t_grp * 4U])
                                  : make_uint4(0U, 0U, 0U, 0U);
            const uint4 vx3 = r1_valid
                                  ? *reinterpret_cast<const uint4*>(&x_sx_base[static_cast<size_t>(t0_glob + 8U) * D_CONST + k0 + 16U + t_grp * 4U])
                                  : make_uint4(0U, 0U, 0U, 0U);
            pack_4i32_to_3planes(vx2, a0_2, a1_2, a2_2);
            pack_4i32_to_3planes(vx3, a0_3, a1_3, a2_3);
        } else {
            a0_2 = 0U; a1_2 = 0U; a2_2 = 0U;
            a0_3 = 0U; a1_3 = 0U; a2_3 = 0U;
        }

        __syncthreads();

        const uint32_t wn_c0 = warp_n * 16U;
        #pragma unroll
        for (uint32_t sl = 0U; sl < 2U; ++sl) {
            const uint32_t cb = wn_c0 + sl * 8U + g_id;
            const uint32_t sw0 = sw_swizzle(cb, t_grp);
            const uint32_t sw1 = sw_swizzle(cb, 4U + t_grp);
            diag[sl].mma_3x3(
                a0_0, a0_1, a0_2, a0_3,
                a1_0, a1_1, a1_2, a1_3,
                a2_0, a2_1, a2_2, a2_3,
                sW0[cb][sw0], sW0[cb][sw1],
                sW1[cb][sw0], sW1[cb][sw1],
                sW2[cb][sw0], sW2[cb][sw1]);
        }

        if (++since_flush == 256U) {
            diag[0].flush_to(acc64[0]);
            diag[1].flush_to(acc64[1]);
            since_flush = 0U;
        }
    }

    if (since_flush > 0U) {
        diag[0].flush_to(acc64[0]);
        diag[1].flush_to(acc64[1]);
    }

    // Direct register epilogue (zero sRed SMEM, vectorized int2 / longlong2 stores!)
    const uint32_t d_drawer = dst_lin[u];
    const int64_t r_en = static_cast<int64_t>(res_en[u]);
    const uint32_t s_res = src_res[u];
    const int32_t* beta_u = beta + static_cast<size_t>(u) * D_CONST;
    const uint32_t out_slot = acc_index_by_u ? u : s_idx;

    auto store_pair = [&](bool valid, uint32_t r_local, uint32_t t_g, uint32_t cc0, int64_t a0, int64_t a1) {
        if (!valid) return;
        const int2 bv = *reinterpret_cast<const int2*>(&beta_u[cc0]);
        const int2 rv = *reinterpret_cast<const int2*>(&X[(static_cast<size_t>(s_res) * stride_T + t_g) * D_CONST + cc0]);
        const int32_t q0 = sat_round_shift12(a0);
        const int32_t q1 = sat_round_shift12(a1);
        const int32_t o0 = static_cast<int32_t>(clamp_int24(static_cast<int64_t>(q0) + static_cast<int64_t>(bv.x) + r_en * static_cast<int64_t>(rv.x)));
        const int32_t o1 = static_cast<int32_t>(clamp_int24(static_cast<int64_t>(q1) + static_cast<int64_t>(bv.y) + r_en * static_cast<int64_t>(rv.y)));
        if (idle_sink_opt != nullptr) {
            const uint32_t bucket = (u + r_local) & (IDLE_SINK_BUCKETS - 1U);
            atomicAdd(&idle_sink_opt[static_cast<size_t>(bucket) * D_CONST + cc0], static_cast<unsigned int>(o0));
            atomicAdd(&idle_sink_opt[static_cast<size_t>(bucket) * D_CONST + cc0 + 1U], static_cast<unsigned int>(o1));
        } else {
            *reinterpret_cast<int2*>(&X[(static_cast<size_t>(d_drawer) * stride_T + t_g) * D_CONST + cc0]) = make_int2(o0, o1);
            if (acc_out_opt != nullptr) {
                *reinterpret_cast<longlong2*>(&acc_out_opt[(static_cast<size_t>(out_slot) * stride_T + t_g) * D_CONST + cc0]) =
                    make_longlong2(a0, a1);
            }
        }
    };

    #pragma unroll
    for (uint32_t sl = 0U; sl < 2U; ++sl) {
        const uint32_t cc0 = c_base + warp_n * 16U + sl * 8U + t_grp * 2U;
        store_pair(r0_valid, r0, t0_glob, cc0, acc64[sl][0], acc64[sl][1]);
        store_pair(r1_valid, r0 + 8U, t0_glob + 8U, cc0, acc64[sl][2], acc64[sl][3]);
    }
#else
    for (uint32_t r = 0U; r < rows_active; ++r) {
        const uint32_t t = t_start + t_tile + r;
        const uint32_t c_loc = threadIdx.x;
        if (c_loc < N_TILE) {
            const uint32_t cc = c_base + c_loc;
            int64_t acc = 0LL;
            for (uint32_t p = p0; p < p1; ++p) {
                const uint32_t sx = lin_mm_src_x[p];
                const uint8_t* w_tile = W_packed + static_cast<size_t>(lin_mm_wid[p]) * D_CONST * D_CONST * 3ULL;
                for (uint32_t k = 0U; k < D_CONST; ++k) {
                    acc += static_cast<int64_t>(X[(static_cast<size_t>(sx) * stride_T + t) * D_CONST + k]) *
                           static_cast<int64_t>(unpack_i24_3bytes(w_tile + (static_cast<size_t>(k) * D_CONST + cc) * 3ULL));
                }
            }
            const int32_t q = sat_round_shift12(acc);
            const int32_t bv = beta[static_cast<size_t>(u) * D_CONST + cc];
            const int32_t rv = X[(static_cast<size_t>(src_res[u]) * stride_T + t) * D_CONST + cc];
            const int32_t out_val = static_cast<int32_t>(clamp_int24(
                static_cast<int64_t>(q) + static_cast<int64_t>(bv) + static_cast<int64_t>(res_en[u]) * static_cast<int64_t>(rv)));
            if (idle_sink_opt != nullptr) {
                const uint32_t bucket = (u + r) & (IDLE_SINK_BUCKETS - 1U);
                atomicAdd(&idle_sink_opt[static_cast<size_t>(bucket) * D_CONST + cc], static_cast<unsigned int>(out_val));
            } else {
                X[(static_cast<size_t>(dst_lin[u]) * stride_T + t) * D_CONST + cc] = out_val;
                if (acc_out_opt != nullptr) {
                    const uint32_t out_slot = acc_index_by_u ? u : s_idx;
                    acc_out_opt[(static_cast<size_t>(out_slot) * stride_T + t) * D_CONST + cc] = acc;
                }
            }
        }
    }
#endif
}

// Hopper sm_90a 3x3 PTX IMMA Kernel — Small-Batch Path (2 <= t_count <= 16):
// M_tile = 16, N_tile = 16, Split-K across 4 warps (k0 = warp_id * 32), cp.async double-buffered sRaw,
// direct uint4 X register load (0 sX SMEM), 5-diagonal int32 IMMA accumulation, fused Acc_lin capture!
template <uint32_t D_CONST>
__global__ void kernel_wave_linear_imma_m16(
    const uint32_t* __restrict__ slots,
    uint32_t num_slots,
    const uint32_t* __restrict__ lin_mm_offsets,
    const uint32_t* __restrict__ lin_mm_src_x,
    const uint32_t* __restrict__ lin_mm_wid,
    const uint32_t* __restrict__ dst_lin,
    const uint32_t* __restrict__ res_en,
    const uint32_t* __restrict__ src_res,
    const int32_t*  __restrict__ beta,
    const uint8_t*  __restrict__ W_packed,
    uint32_t t_start,
    uint32_t t_count,
    uint32_t stride_T,
    int32_t* __restrict__ X,
    unsigned int* __restrict__ idle_sink_opt,
    int64_t* __restrict__ acc_out_opt,
    uint32_t acc_index_by_u) {
    constexpr uint32_t COL_TILES = (D_CONST == 128U) ? 8U : 1U;
    constexpr uint32_t K_TILE = (D_CONST == 128U) ? 32U : 16U;

    const uint32_t s_idx = blockIdx.x / COL_TILES;
    const uint32_t col_tile = blockIdx.x - s_idx * COL_TILES;
    const uint32_t t_tile = blockIdx.y * 16U;
    if (s_idx >= num_slots || t_tile >= t_count) return;

    const uint32_t u = slots[s_idx];
    const uint32_t c_base = col_tile * 16U;
    const uint32_t p0 = lin_mm_offsets[u];
    const uint32_t p1 = lin_mm_offsets[u + 1U];
    const uint32_t rows_active = (t_count - t_tile < 16U) ? (t_count - t_tile) : 16U;

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const uint32_t tid = threadIdx.x;    // 0..127
    const uint32_t warp_id = tid >> 5U;  // 0..3 -> owns k0 = warp_id * 32
    const uint32_t lane = tid & 31U;
    const uint32_t g_id = lane >> 2U;    // 0..7
    const uint32_t t_grp = lane & 3U;    // 0..3
    const uint32_t k0 = warp_id * 32U;

    alignas(16) __shared__ uint8_t  sRaw[2][4][K_TILE][48];
    alignas(16) __shared__ uint32_t sW0[4][16][8];
    alignas(16) __shared__ uint32_t sW1[4][16][8];
    alignas(16) __shared__ uint32_t sW2[4][16][8];
    alignas(16) __shared__ int64_t  sRed[4][16][16];

    int64_t acc64[2][4] = {{0LL, 0LL, 0LL, 0LL}, {0LL, 0LL, 0LL, 0LL}};

    if (k0 < D_CONST) {
        ImmaDiagAcc diag[2];
        diag[0].zero();
        diag[1].zero();

        const bool r0_valid = (g_id < rows_active);
        const bool r1_valid = ((g_id + 8U) < rows_active);
        const uint32_t t0_glob = t_start + t_tile + g_id;
        const uint32_t t1_glob = t_start + t_tile + g_id + 8U;
        const uint32_t n_p = p1 - p0;

        auto issue_w_warp = [&](uint32_t p, uint32_t stage) {
            const uint8_t* w_tile = W_packed + static_cast<size_t>(lin_mm_wid[p]) * D_CONST * D_CONST * 3ULL;
            constexpr uint32_t N_VECS = K_TILE * 3U;
            #pragma unroll
            for (uint32_t vi = lane; vi < N_VECS; vi += 32U) {
                const uint32_t kr = vi / 3U;
                const uint32_t vc = vi - kr * 3U;
                cp_async_cg_16(
                    &sRaw[stage][warp_id][kr][vc * 16U],
                    w_tile + (static_cast<size_t>(k0 + kr) * D_CONST + c_base) * 3ULL + vc * 16U);
            }
            cp_async_commit();
        };

        if (n_p > 0U) {
            issue_w_warp(p0, 0U);
        }

        uint32_t since_flush = 0U;
        for (uint32_t pi = 0U; pi < n_p; ++pi) {
            const uint32_t p = p0 + pi;
            const uint32_t st = pi & 1U;
            const uint32_t nst = st ^ 1U;
            const uint32_t sx = lin_mm_src_x[p];

            if (pi + 1U < n_p) {
                issue_w_warp(p + 1U, nst);
                cp_async_wait_group<1>();
            } else {
                cp_async_wait_group<0>();
            }
            __syncwarp();

            // Unpack 128 (c, kg) entries across 32 lanes (4 iters/lane)
            #pragma unroll
            for (uint32_t it = 0U; it < 4U; ++it) {
                const uint32_t idx = lane + it * 32U;
                const uint32_t c = idx & 15U;
                const uint32_t kg = idx >> 4U;
                const uint32_t sw = sw_swizzle(c, kg);
                if constexpr (D_CONST == 128U) {
                    const uint32_t w0 = (c * 3U) >> 2U;
                    const uint32_t w1 = (c * 3U + 2U) >> 2U;
                    const uint32_t perm = col_extract_perm_raw(c);
                    const uint32_t kr0 = kg * 4U;
                    const uint32_t v0 = extract_raw_3b_from_row_u32(
                        reinterpret_cast<const uint32_t*>(&sRaw[st][warp_id][kr0 + 0U][0]), w0, w1, perm);
                    const uint32_t v1 = extract_raw_3b_from_row_u32(
                        reinterpret_cast<const uint32_t*>(&sRaw[st][warp_id][kr0 + 1U][0]), w0, w1, perm);
                    const uint32_t v2 = extract_raw_3b_from_row_u32(
                        reinterpret_cast<const uint32_t*>(&sRaw[st][warp_id][kr0 + 2U][0]), w0, w1, perm);
                    const uint32_t v3 = extract_raw_3b_from_row_u32(
                        reinterpret_cast<const uint32_t*>(&sRaw[st][warp_id][kr0 + 3U][0]), w0, w1, perm);
                    uint32_t wp0, wp1, wp2;
                    pack_4i32_to_3planes(make_uint4(v0, v1, v2, v3), wp0, wp1, wp2);
                    sW0[warp_id][c][sw] = wp0;
                    sW1[warp_id][c][sw] = wp1;
                    sW2[warp_id][c][sw] = wp2;
                } else {
                    if (kg < 4U) {
                        const uint32_t w0 = (c * 3U) >> 2U;
                        const uint32_t w1 = (c * 3U + 2U) >> 2U;
                        const uint32_t perm = col_extract_perm_raw(c);
                        const uint32_t kr0 = kg * 4U;
                        const uint32_t v0 = extract_raw_3b_from_row_u32(
                            reinterpret_cast<const uint32_t*>(&sRaw[st][warp_id][kr0 + 0U][0]), w0, w1, perm);
                        const uint32_t v1 = extract_raw_3b_from_row_u32(
                            reinterpret_cast<const uint32_t*>(&sRaw[st][warp_id][kr0 + 1U][0]), w0, w1, perm);
                        const uint32_t v2 = extract_raw_3b_from_row_u32(
                            reinterpret_cast<const uint32_t*>(&sRaw[st][warp_id][kr0 + 2U][0]), w0, w1, perm);
                        const uint32_t v3 = extract_raw_3b_from_row_u32(
                            reinterpret_cast<const uint32_t*>(&sRaw[st][warp_id][kr0 + 3U][0]), w0, w1, perm);
                        uint32_t wp0, wp1, wp2;
                        pack_4i32_to_3planes(make_uint4(v0, v1, v2, v3), wp0, wp1, wp2);
                        sW0[warp_id][c][sw] = wp0;
                        sW1[warp_id][c][sw] = wp1;
                        sW2[warp_id][c][sw] = wp2;
                    } else {
                        sW0[warp_id][c][sw] = 0U;
                        sW1[warp_id][c][sw] = 0U;
                        sW2[warp_id][c][sw] = 0U;
                    }
                }
            }
            __syncwarp();

            const int32_t* x_sx_base = X + static_cast<size_t>(sx) * stride_T * D_CONST;
            uint32_t a0_0, a0_1, a0_2, a0_3;
            uint32_t a1_0, a1_1, a1_2, a1_3;
            uint32_t a2_0, a2_1, a2_2, a2_3;
            const uint4 vx0 = r0_valid
                                  ? *reinterpret_cast<const uint4*>(&x_sx_base[static_cast<size_t>(t0_glob) * D_CONST + k0 + t_grp * 4U])
                                  : make_uint4(0U, 0U, 0U, 0U);
            const uint4 vx1 = r1_valid
                                  ? *reinterpret_cast<const uint4*>(&x_sx_base[static_cast<size_t>(t1_glob) * D_CONST + k0 + t_grp * 4U])
                                  : make_uint4(0U, 0U, 0U, 0U);
            pack_4i32_to_3planes(vx0, a0_0, a1_0, a2_0);
            pack_4i32_to_3planes(vx1, a0_1, a1_1, a2_1);
            if constexpr (D_CONST == 128U) {
                const uint4 vx2 = r0_valid
                                      ? *reinterpret_cast<const uint4*>(&x_sx_base[static_cast<size_t>(t0_glob) * D_CONST + k0 + 16U + t_grp * 4U])
                                      : make_uint4(0U, 0U, 0U, 0U);
                const uint4 vx3 = r1_valid
                                      ? *reinterpret_cast<const uint4*>(&x_sx_base[static_cast<size_t>(t1_glob) * D_CONST + k0 + 16U + t_grp * 4U])
                                      : make_uint4(0U, 0U, 0U, 0U);
                pack_4i32_to_3planes(vx2, a0_2, a1_2, a2_2);
                pack_4i32_to_3planes(vx3, a0_3, a1_3, a2_3);
            } else {
                a0_2 = 0U; a1_2 = 0U; a2_2 = 0U;
                a0_3 = 0U; a1_3 = 0U; a2_3 = 0U;
            }

            #pragma unroll
            for (uint32_t sl = 0U; sl < 2U; ++sl) {
                const uint32_t cb = sl * 8U + g_id;
                const uint32_t sw0 = sw_swizzle(cb, t_grp);
                const uint32_t sw1 = sw_swizzle(cb, 4U + t_grp);
                diag[sl].mma_3x3(
                    a0_0, a0_1, a0_2, a0_3,
                    a1_0, a1_1, a1_2, a1_3,
                    a2_0, a2_1, a2_2, a2_3,
                    sW0[warp_id][cb][sw0], sW0[warp_id][cb][sw1],
                    sW1[warp_id][cb][sw0], sW1[warp_id][cb][sw1],
                    sW2[warp_id][cb][sw0], sW2[warp_id][cb][sw1]);
            }

            if (++since_flush == 256U) {
                diag[0].flush_to(acc64[0]);
                diag[1].flush_to(acc64[1]);
                since_flush = 0U;
            }
            __syncwarp();
        }
        if (since_flush > 0U) {
            diag[0].flush_to(acc64[0]);
            diag[1].flush_to(acc64[1]);
        }
    }

    #pragma unroll
    for (uint32_t sl = 0U; sl < 2U; ++sl) {
        const uint32_t c0 = sl * 8U + t_grp * 2U;
        sRed[warp_id][g_id][c0]           = acc64[sl][0];
        sRed[warp_id][g_id][c0 + 1U]      = acc64[sl][1];
        sRed[warp_id][g_id + 8U][c0]      = acc64[sl][2];
        sRed[warp_id][g_id + 8U][c0 + 1U] = acc64[sl][3];
    }
    __syncthreads();

    const uint32_t d_drawer = dst_lin[u];
    const int64_t r_en = static_cast<int64_t>(res_en[u]);
    const uint32_t s_res = src_res[u];
    const int32_t* beta_u = beta + static_cast<size_t>(u) * D_CONST;
    const uint32_t out_slot = acc_index_by_u ? u : s_idx;

    const uint32_t total_out = rows_active * 16U;
    for (uint32_t idx = tid; idx < total_out; idx += 128U) {
        const uint32_t r = idx >> 4U;
        const uint32_t c_loc = idx & 15U;
        const uint32_t cc = c_base + c_loc;
        const uint32_t t = t_start + t_tile + r;
        const int64_t total_acc = sRed[0][r][c_loc] + sRed[1][r][c_loc] + sRed[2][r][c_loc] + sRed[3][r][c_loc];
        const int32_t q = sat_round_shift12(total_acc);
        const int32_t bv = beta_u[cc];
        const int32_t rv = X[(static_cast<size_t>(s_res) * stride_T + t) * D_CONST + cc];
        const int32_t out_val = static_cast<int32_t>(clamp_int24(
            static_cast<int64_t>(q) + static_cast<int64_t>(bv) + r_en * static_cast<int64_t>(rv)));
        if (idle_sink_opt != nullptr) {
            const uint32_t bucket = (u + r) & (IDLE_SINK_BUCKETS - 1U);
            atomicAdd(&idle_sink_opt[static_cast<size_t>(bucket) * D_CONST + cc], static_cast<unsigned int>(out_val));
        } else {
            X[(static_cast<size_t>(d_drawer) * stride_T + t) * D_CONST + cc] = out_val;
            if (acc_out_opt != nullptr) {
                acc_out_opt[(static_cast<size_t>(out_slot) * stride_T + t) * D_CONST + cc] = total_acc;
            }
        }
    }
#else
    for (uint32_t r = 0U; r < rows_active; ++r) {
        const uint32_t t = t_start + t_tile + r;
        const uint32_t c_loc = threadIdx.x;
        if (c_loc < 16U) {
            const uint32_t cc = c_base + c_loc;
            int64_t acc = 0LL;
            for (uint32_t p = p0; p < p1; ++p) {
                const uint32_t sx = lin_mm_src_x[p];
                const uint8_t* w_tile = W_packed + static_cast<size_t>(lin_mm_wid[p]) * D_CONST * D_CONST * 3ULL;
                for (uint32_t k = 0U; k < D_CONST; ++k) {
                    acc += static_cast<int64_t>(X[(static_cast<size_t>(sx) * stride_T + t) * D_CONST + k]) *
                           static_cast<int64_t>(unpack_i24_3bytes(w_tile + (static_cast<size_t>(k) * D_CONST + cc) * 3ULL));
                }
            }
            const int32_t q = sat_round_shift12(acc);
            const int32_t bv = beta[static_cast<size_t>(u) * D_CONST + cc];
            const int32_t rv = X[(static_cast<size_t>(src_res[u]) * stride_T + t) * D_CONST + cc];
            const int32_t out_val = static_cast<int32_t>(clamp_int24(
                static_cast<int64_t>(q) + static_cast<int64_t>(bv) + static_cast<int64_t>(res_en[u]) * static_cast<int64_t>(rv)));
            if (idle_sink_opt != nullptr) {
                const uint32_t bucket = (u + r) & (IDLE_SINK_BUCKETS - 1U);
                atomicAdd(&idle_sink_opt[static_cast<size_t>(bucket) * D_CONST + cc], static_cast<unsigned int>(out_val));
            } else {
                X[(static_cast<size_t>(dst_lin[u]) * stride_T + t) * D_CONST + cc] = out_val;
                if (acc_out_opt != nullptr) {
                    const uint32_t out_slot = acc_index_by_u ? u : s_idx;
                    acc_out_opt[(static_cast<size_t>(out_slot) * stride_T + t) * D_CONST + cc] = acc;
                }
            }
        }
    }
#endif
}

// Upgraded Wave RMSNorm using warp-shuffle reduction + zero-spill u_eff caching (halves HBM3 reads!)
__global__ void kernel_wave_rmsnorm(
    const uint32_t* __restrict__ norm_groups,
    uint32_t num_groups,
    const uint32_t* __restrict__ norm_grp_offsets,
    const uint32_t* __restrict__ norm_grp_slots,
    const uint32_t* __restrict__ src_norm,
    const uint32_t* __restrict__ dst_norm,
    const uint32_t* __restrict__ valid_norm_col,
    const int32_t*  __restrict__ gamma,
    const uint64_t* __restrict__ eps_scaled,
    const uint64_t* __restrict__ num_scale,
    uint32_t t_start,
    uint32_t t_count,
    uint32_t stride_T,
    uint32_t D,
    int32_t* __restrict__ X,
    const uint32_t* __restrict__ d_t_ptr = nullptr) {
    const uint32_t t_rel = blockIdx.x;
    const uint32_t g_idx = blockIdx.y;
    const uint32_t c = threadIdx.x;
    if (g_idx >= num_groups || t_rel >= t_count || c >= D) return;

    __shared__ uint64_t s_warp[4];
    __shared__ uint64_t s_rinv;
    // Bank-conflict-free SMEM cache for up to 32 slots (covers 0.5B..8B d_model=4096 with 0 B local spills!)
    __shared__ int32_t s_ueff[32][128];

    const uint32_t g = norm_groups[g_idx];
    const uint32_t t = (d_t_ptr != nullptr ? *d_t_ptr : t_start) + t_rel;
    const uint32_t p0 = norm_grp_offsets[g];
    const uint32_t p1 = norm_grp_offsets[g + 1U];
    const uint32_t n_slots = p1 - p0;

    int32_t reg_u0 = 0;
    uint64_t local_sq = 0ULL;
    if (n_slots == 1U) {
        const uint32_t su = norm_grp_slots[p0];
        const uint32_t vc = valid_norm_col[static_cast<size_t>(su) * D + c];
        const int32_t v32 = vc ? X[(static_cast<size_t>(src_norm[su]) * stride_T + t) * D + c] : 0;
        reg_u0 = v32;
        const int64_t v = static_cast<int64_t>(v32);
        local_sq = static_cast<uint64_t>(v * v);
    } else {
        for (uint32_t k = 0U; k < n_slots; ++k) {
            const uint32_t su = norm_grp_slots[p0 + k];
            const uint32_t vc = valid_norm_col[static_cast<size_t>(su) * D + c];
            const int32_t v32 = vc ? X[(static_cast<size_t>(src_norm[su]) * stride_T + t) * D + c] : 0;
            if (k < 32U) {
                s_ueff[k][c] = v32;
            }
            const int64_t v = static_cast<int64_t>(v32);
            local_sq += static_cast<uint64_t>(v * v);
        }
    }

    if (D == 128U) {
        const uint32_t wid = c >> 5U;
        const uint32_t lane = c & 31U;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            local_sq += __shfl_down_sync(0xffffffffu, local_sq, off);
        }
        if (lane == 0U) s_warp[wid] = local_sq;
        __syncthreads();
        if (c == 0U) {
            const uint64_t sq_total = eps_scaled[g] + s_warp[0] + s_warp[1] + s_warp[2] + s_warp[3];
            const uint64_t sigma = isqrt_u64(sq_total);
            s_rinv = (num_scale[g] + (sigma >> 1ULL)) / sigma;
        }
    } else {
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            local_sq += __shfl_down_sync(0x0000ffffu, local_sq, off, 16);
        }
        if (c == 0U) {
            const uint64_t sq_total = eps_scaled[g] + local_sq;
            const uint64_t sigma = isqrt_u64(sq_total);
            s_rinv = (num_scale[g] + (sigma >> 1ULL)) / sigma;
        }
    }
    __syncthreads();

    const int64_t r_inv_g = static_cast<int64_t>(s_rinv);
    if (n_slots == 1U) {
        const uint32_t su = norm_grp_slots[p0];
        const int32_t n_mid = sat_round_shift12(static_cast<int64_t>(reg_u0) * r_inv_g);
        const int32_t y_out = sat_round_shift12(static_cast<int64_t>(n_mid) * static_cast<int64_t>(gamma[static_cast<size_t>(su) * D + c]));
        X[(static_cast<size_t>(dst_norm[su]) * stride_T + t) * D + c] = y_out;
    } else {
        for (uint32_t k = 0U; k < n_slots; ++k) {
            const uint32_t su = norm_grp_slots[p0 + k];
            int64_t u_eff = 0LL;
            if (k < 32U) {
                u_eff = static_cast<int64_t>(s_ueff[k][c]);
            } else {
                const uint32_t vc = valid_norm_col[static_cast<size_t>(su) * D + c];
                u_eff = vc ? static_cast<int64_t>(X[(static_cast<size_t>(src_norm[su]) * stride_T + t) * D + c]) : 0LL;
            }
            const int32_t n_mid = sat_round_shift12(u_eff * r_inv_g);
            const int32_t y_out = sat_round_shift12(static_cast<int64_t>(n_mid) * static_cast<int64_t>(gamma[static_cast<size_t>(su) * D + c]));
            X[(static_cast<size_t>(dst_norm[su]) * stride_T + t) * D + c] = y_out;
        }
    }
}

__global__ void kernel_wave_rope(
    const uint32_t* __restrict__ slots,
    uint32_t num_slots,
    const uint32_t* __restrict__ src_rope,
    const uint32_t* __restrict__ dst_rope,
    const uint32_t* __restrict__ rope_amp,
    const uint32_t* __restrict__ Omega,
    const int32_t*  __restrict__ cos_lut,
    const int32_t*  __restrict__ sin_lut,
    uint32_t t_start,
    uint32_t t_count,
    uint32_t stride_T,
    uint32_t D,
    int32_t* __restrict__ X,
    const uint32_t* __restrict__ d_t_ptr = nullptr) {
    const uint32_t t_rel = blockIdx.x;
    const uint32_t s_idx = blockIdx.y;
    const uint32_t m_i = threadIdx.x;
    const uint32_t half = D >> 1U;
    if (s_idx >= num_slots || t_rel >= t_count || m_i >= half) return;

    const uint32_t u = slots[s_idx];
    const uint32_t t = (d_t_ptr != nullptr ? *d_t_ptr : t_start) + t_rel;
    const uint64_t phase = static_cast<uint64_t>(t) * static_cast<uint64_t>(Omega[static_cast<size_t>(u) * half + m_i]);
    const uint32_t phi = static_cast<uint32_t>((phase >> 16ULL) & 0xFFFFULL);
    const int64_t amp = static_cast<int64_t>(rope_amp[u]);
    const int32_t c_rot = sat_round_shift12(static_cast<int64_t>(cos_lut[phi]) * amp);
    const int32_t s_rot = sat_round_shift12(static_cast<int64_t>(sin_lut[phi]) * amp);

    const size_t src_off = (static_cast<size_t>(src_rope[u]) * stride_T + t) * D + 2U * m_i;
    const size_t dst_off = (static_cast<size_t>(dst_rope[u]) * stride_T + t) * D + 2U * m_i;
    const int2 uv = *reinterpret_cast<const int2*>(&X[src_off]);
    const int64_t ue = static_cast<int64_t>(uv.x);
    const int64_t uo = static_cast<int64_t>(uv.y);
    *reinterpret_cast<int2*>(&X[dst_off]) = make_int2(
        sat_round_shift12(ue * c_rot - uo * s_rot),
        sat_round_shift12(ue * s_rot + uo * c_rot));
}

__global__ void kernel_wave_swiglu(
    const uint32_t* __restrict__ slots,
    uint32_t num_slots,
    const uint32_t* __restrict__ src_gate,
    const uint32_t* __restrict__ src_up,
    const uint32_t* __restrict__ dst_swiglu,
    const int32_t*  __restrict__ silu_lut,
    uint32_t t_start,
    uint32_t t_count,
    uint32_t stride_T,
    uint32_t D,
    int32_t* __restrict__ X,
    const uint32_t* __restrict__ d_t_ptr = nullptr) {
    const uint32_t t_rel = blockIdx.x;
    const uint32_t s_idx = blockIdx.y;
    const uint32_t c = threadIdx.x;
    if (s_idx >= num_slots || t_rel >= t_count || c >= D) return;

    const uint32_t u = slots[s_idx];
    const uint32_t t = (d_t_ptr != nullptr ? *d_t_ptr : t_start) + t_rel;
    const int32_t ug = X[(static_cast<size_t>(src_gate[u]) * stride_T + t) * D + c];
    const int32_t vu = X[(static_cast<size_t>(src_up[u]) * stride_T + t) * D + c];
    const int32_t ss = dev_lookup_silu(silu_lut, ug);
    X[(static_cast<size_t>(dst_swiglu[u]) * stride_T + t) * D + c] =
        sat_round_shift12(static_cast<int64_t>(ss) * static_cast<int64_t>(vu));
}

// Multi-Warp Parallel Wave Attention (ZERO __syncthreads() inside the j loop!):
// - D=128: 8 warps (256 threads), each warp handles distinct j in parallel with int4 coalesced K/V loads
//          and 5-step __shfl_down_sync reduction. Caches s_scores[1024] when t < 1024 to skip Pass 2 Q*K!
// - D=16:  8 sub-warps of 16 threads (128 threads), 4-step half-warp __shfl_down_sync reduction.
// Strictly preserves G8 oblivious full-causal [0..t] scan independent of private W_swa[h].
template <uint32_t D_CONST>
__global__ void kernel_wave_attn_fast(
    const uint32_t* __restrict__ slots,
    uint32_t num_slots,
    const uint32_t* __restrict__ src_Q,
    const uint32_t* __restrict__ src_K,
    const uint32_t* __restrict__ src_V,
    const uint32_t* __restrict__ dst_O,
    const uint32_t* __restrict__ q_scale,
    const uint32_t* __restrict__ W_swa,
    const int32_t*  __restrict__ exp18_lut,
    uint32_t t_start,
    uint32_t t_count,
    uint32_t stride_T,
    int32_t* __restrict__ X,
    const uint32_t* __restrict__ d_t_ptr = nullptr) {
    constexpr uint32_t NW = 8U;  // 8 warps (D=128 -> 256 threads) or 8 sub-warps (D=16 -> 128 threads)
    const uint32_t t_rel = blockIdx.x;
    const uint32_t s_idx = blockIdx.y;
    if (s_idx >= num_slots || t_rel >= t_count) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t h = slots[s_idx];
    const uint32_t t = (d_t_ptr != nullptr ? *d_t_ptr : t_start) + t_rel;

    alignas(16) __shared__ int32_t s_qhat[D_CONST];
    alignas(16) __shared__ int64_t s_scores[1024];
    alignas(16) __shared__ int64_t s_acc[NW][D_CONST];
    __shared__ int64_t s_wmax[NW];
    __shared__ int64_t s_wzsum[NW];
    __shared__ int64_t s_mmax;
    __shared__ int64_t s_ztotal;

    if (tid < D_CONST) {
        const int32_t qv = X[(static_cast<size_t>(src_Q[h]) * stride_T + t) * D_CONST + tid];
        s_qhat[tid] = sat_round_shift12(static_cast<int64_t>(qv) * static_cast<int64_t>(q_scale[h]));
    }
    __syncthreads();

    const uint32_t w_swa = W_swa[h];
    const uint32_t j_win_start = (t + 1U > w_swa) ? (t + 1U - w_swa) : 0U;
    const int32_t* k_base = X + static_cast<size_t>(src_K[h]) * stride_T * D_CONST;
    const int32_t* v_base = X + static_cast<size_t>(src_V[h]) * stride_T * D_CONST;
    const bool cache_scores = (t < 1024U);

    if constexpr (D_CONST == 128U) {
        const uint32_t wid = tid >> 5U;    // 0..7
        const uint32_t lane = tid & 31U;   // 0..31
        const int4 qh = *reinterpret_cast<const int4*>(&s_qhat[lane * 4U]);

        int64_t w_max = INT64_MIN;
        for (uint32_t j = wid; j <= t; j += NW) {
            const int4 kj = *reinterpret_cast<const int4*>(&k_base[static_cast<size_t>(j) * 128ULL + lane * 4U]);
            int64_t dot = static_cast<int64_t>(qh.x) * static_cast<int64_t>(kj.x)
                        + static_cast<int64_t>(qh.y) * static_cast<int64_t>(kj.y)
                        + static_cast<int64_t>(qh.z) * static_cast<int64_t>(kj.z)
                        + static_cast<int64_t>(qh.w) * static_cast<int64_t>(kj.w);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                dot += __shfl_down_sync(0xffffffffu, dot, off);
            }
            if (lane == 0U) {
                const int64_t sc = (dot + Q12_HALF) >> Q12_SHIFT;
                if (cache_scores) s_scores[j] = sc;
                const bool in_win = (j >= j_win_start);
                if (in_win && sc > w_max) w_max = sc;
            }
        }
        if (lane == 0U) s_wmax[wid] = w_max;
        __syncthreads();

        if (tid == 0U) {
            int64_t mm = s_wmax[0];
            #pragma unroll
            for (uint32_t w = 1U; w < NW; ++w) {
                if (s_wmax[w] > mm) mm = s_wmax[w];
            }
            s_mmax = mm;
        }
        __syncthreads();
        const int64_t m_max = s_mmax;

        int64_t z_part = 0LL;
        int64_t a0 = 0LL, a1 = 0LL, a2 = 0LL, a3 = 0LL;
        for (uint32_t j = wid; j <= t; j += NW) {
            int64_t sc = 0LL;
            if (cache_scores) {
                sc = s_scores[j];
            } else {
                const int4 kj = *reinterpret_cast<const int4*>(&k_base[static_cast<size_t>(j) * 128ULL + lane * 4U]);
                int64_t dot = static_cast<int64_t>(qh.x) * static_cast<int64_t>(kj.x)
                            + static_cast<int64_t>(qh.y) * static_cast<int64_t>(kj.y)
                            + static_cast<int64_t>(qh.z) * static_cast<int64_t>(kj.z)
                            + static_cast<int64_t>(qh.w) * static_cast<int64_t>(kj.w);
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    dot += __shfl_down_sync(0xffffffffu, dot, off);
                }
                dot = __shfl_sync(0xffffffffu, dot, 0);
                sc = (dot + Q12_HALF) >> Q12_SHIFT;
            }
            const int64_t in_win = (j >= j_win_start) ? 1LL : 0LL;
            const int64_t u_diff = in_win * (m_max - sc);
            const int64_t ew = in_win * static_cast<int64_t>(dev_lookup_exp18(exp18_lut, u_diff));
            if (lane == 0U) z_part += ew;
            const int4 vj = *reinterpret_cast<const int4*>(&v_base[static_cast<size_t>(j) * 128ULL + lane * 4U]);
            a0 += ew * static_cast<int64_t>(vj.x);
            a1 += ew * static_cast<int64_t>(vj.y);
            a2 += ew * static_cast<int64_t>(vj.z);
            a3 += ew * static_cast<int64_t>(vj.w);
        }
        if (lane == 0U) s_wzsum[wid] = z_part;
        s_acc[wid][lane * 4U + 0U] = a0;
        s_acc[wid][lane * 4U + 1U] = a1;
        s_acc[wid][lane * 4U + 2U] = a2;
        s_acc[wid][lane * 4U + 3U] = a3;
        __syncthreads();

        if (tid == 0U) {
            int64_t zt = 0LL;
            #pragma unroll
            for (uint32_t w = 0U; w < NW; ++w) zt += s_wzsum[w];
            s_ztotal = zt;
        }
        __syncthreads();

        if (tid < 128U) {
            int64_t acc_c = 0LL;
            #pragma unroll
            for (uint32_t w = 0U; w < NW; ++w) acc_c += s_acc[w][tid];
            const int64_t z_sum = s_ztotal;
            const uint64_t denom = static_cast<uint64_t>(2LL * z_sum);
            const uint64_t num = static_cast<uint64_t>(2LL * acc_c + ((1LL << 24) + 1LL) * z_sum);
            const uint64_t o_tilde = num / denom;
            X[(static_cast<size_t>(dst_O[h]) * stride_T + t) * 128ULL + tid] =
                static_cast<int32_t>(static_cast<int64_t>(o_tilde) - (1LL << 23));
        }
    } else {
        // D_CONST == 16: 8 sub-warps of 16 threads (128 threads total)
        const uint32_t sw = tid >> 4U;     // 0..7
        const uint32_t c = tid & 15U;      // 0..15
        const unsigned hmask = (sw & 1U) ? 0xffff0000u : 0x0000ffffu;
        const int64_t qh = static_cast<int64_t>(s_qhat[c]);

        int64_t w_max = INT64_MIN;
        for (uint32_t j = sw; j <= t; j += NW) {
            int64_t dot = qh * static_cast<int64_t>(k_base[static_cast<size_t>(j) * 16ULL + c]);
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                dot += __shfl_down_sync(hmask, dot, off, 16);
            }
            if (c == 0U) {
                const int64_t sc = (dot + Q12_HALF) >> Q12_SHIFT;
                if (cache_scores) s_scores[j] = sc;
                const bool in_win = (j >= j_win_start);
                if (in_win && sc > w_max) w_max = sc;
            }
        }
        if (c == 0U) s_wmax[sw] = w_max;
        __syncthreads();

        if (tid == 0U) {
            int64_t mm = s_wmax[0];
            #pragma unroll
            for (uint32_t w = 1U; w < NW; ++w) {
                if (s_wmax[w] > mm) mm = s_wmax[w];
            }
            s_mmax = mm;
        }
        __syncthreads();
        const int64_t m_max = s_mmax;

        int64_t z_part = 0LL;
        int64_t acc_c = 0LL;
        for (uint32_t j = sw; j <= t; j += NW) {
            int64_t sc = 0LL;
            if (cache_scores) {
                sc = s_scores[j];
            } else {
                int64_t dot = qh * static_cast<int64_t>(k_base[static_cast<size_t>(j) * 16ULL + c]);
                #pragma unroll
                for (int off = 8; off > 0; off >>= 1) {
                    dot += __shfl_down_sync(hmask, dot, off, 16);
                }
                dot = __shfl_sync(hmask, dot, 0, 16);
                sc = (dot + Q12_HALF) >> Q12_SHIFT;
            }
            const int64_t in_win = (j >= j_win_start) ? 1LL : 0LL;
            const int64_t u_diff = in_win * (m_max - sc);
            const int64_t ew = in_win * static_cast<int64_t>(dev_lookup_exp18(exp18_lut, u_diff));
            if (c == 0U) z_part += ew;
            acc_c += ew * static_cast<int64_t>(v_base[static_cast<size_t>(j) * 16ULL + c]);
        }
        if (c == 0U) s_wzsum[sw] = z_part;
        s_acc[sw][c] = acc_c;
        __syncthreads();

        if (tid == 0U) {
            int64_t zt = 0LL;
            #pragma unroll
            for (uint32_t w = 0U; w < NW; ++w) zt += s_wzsum[w];
            s_ztotal = zt;
        }
        __syncthreads();

        if (tid < 16U) {
            int64_t acc_tot = 0LL;
            #pragma unroll
            for (uint32_t w = 0U; w < NW; ++w) acc_tot += s_acc[w][tid];
            const int64_t z_sum = s_ztotal;
            const uint64_t denom = static_cast<uint64_t>(2LL * z_sum);
            const uint64_t num = static_cast<uint64_t>(2LL * acc_tot + ((1LL << 24) + 1LL) * z_sum);
            const uint64_t o_tilde = num / denom;
            X[(static_cast<size_t>(dst_O[h]) * stride_T + t) * 16ULL + tid] =
                static_cast<int32_t>(static_cast<int64_t>(o_tilde) - (1LL << 23));
        }
    }
}

// Bit-Exact Split-KV Decode Attention for D=128 (t_count == 1):
// Splits causal [0..t] scan across DECODE_ATTN_SPLIT_J=8 blocks per head (32 warps/head -> 128 blocks
// across H200's 132 SMs for 16-head waves!). Strictly oblivious full-causal [0..t] scan (G8-safe).
__global__ void kernel_wave_attn_decode_p1_128(
    const uint32_t* __restrict__ slots,
    uint32_t num_slots,
    const uint32_t* __restrict__ src_Q,
    const uint32_t* __restrict__ src_K,
    const uint32_t* __restrict__ q_scale,
    const uint32_t* __restrict__ W_swa,
    uint32_t t_val,
    uint32_t stride_T,
    const int32_t* __restrict__ X,
    int64_t* __restrict__ scores_out,
    int64_t* __restrict__ split_max_out,
    const uint32_t* __restrict__ d_t_ptr) {
    const uint32_t sj = blockIdx.x;
    const uint32_t s_idx = blockIdx.y;
    if (s_idx >= num_slots || sj >= DECODE_ATTN_SPLIT_J) return;

    const uint32_t tid = threadIdx.x;  // 0..127 (4 warps)
    const uint32_t wid = tid >> 5U;    // 0..3
    const uint32_t lane = tid & 31U;   // 0..31
    const uint32_t h = slots[s_idx];
    const uint32_t t = (d_t_ptr != nullptr) ? *d_t_ptr : t_val;

    alignas(16) __shared__ int32_t s_qhat[128];
    __shared__ int64_t s_wmax[4];

    const int32_t qv = X[(static_cast<size_t>(src_Q[h]) * stride_T + t) * 128ULL + tid];
    s_qhat[tid] = sat_round_shift12(static_cast<int64_t>(qv) * static_cast<int64_t>(q_scale[h]));
    __syncthreads();

    const uint32_t w_swa = W_swa[h];
    const uint32_t j_win_start = (t + 1U > w_swa) ? (t + 1U - w_swa) : 0U;
    const int32_t* k_base = X + static_cast<size_t>(src_K[h]) * stride_T * 128ULL;
    int64_t* sc_row = scores_out + static_cast<size_t>(s_idx) * stride_T;
    const int4 qh = *reinterpret_cast<const int4*>(&s_qhat[lane * 4U]);

    int64_t w_max = INT64_MIN;
    constexpr uint32_t J_STRIDE = DECODE_ATTN_SPLIT_J * 4U;  // 32
    for (uint32_t j = sj * 4U + wid; j <= t; j += J_STRIDE) {
        const int4 kj = *reinterpret_cast<const int4*>(&k_base[static_cast<size_t>(j) * 128ULL + lane * 4U]);
        int64_t dot = static_cast<int64_t>(qh.x) * static_cast<int64_t>(kj.x)
                    + static_cast<int64_t>(qh.y) * static_cast<int64_t>(kj.y)
                    + static_cast<int64_t>(qh.z) * static_cast<int64_t>(kj.z)
                    + static_cast<int64_t>(qh.w) * static_cast<int64_t>(kj.w);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            dot += __shfl_down_sync(0xffffffffu, dot, off);
        }
        if (lane == 0U) {
            const int64_t sc = (dot + Q12_HALF) >> Q12_SHIFT;
            sc_row[j] = sc;
            if (j >= j_win_start && sc > w_max) w_max = sc;
        }
    }
    if (lane == 0U) s_wmax[wid] = w_max;
    __syncthreads();

    if (tid == 0U) {
        int64_t bm = s_wmax[0];
        if (s_wmax[1] > bm) bm = s_wmax[1];
        if (s_wmax[2] > bm) bm = s_wmax[2];
        if (s_wmax[3] > bm) bm = s_wmax[3];
        split_max_out[static_cast<size_t>(s_idx) * DECODE_ATTN_SPLIT_J + sj] = bm;
    }
}

__global__ void kernel_wave_attn_decode_p2_128(
    const uint32_t* __restrict__ slots,
    uint32_t num_slots,
    const uint32_t* __restrict__ src_V,
    const uint32_t* __restrict__ W_swa,
    const int32_t*  __restrict__ exp18_lut,
    uint32_t t_val,
    uint32_t stride_T,
    const int32_t* __restrict__ X,
    const int64_t* __restrict__ scores_in,
    const int64_t* __restrict__ split_max_in,
    int64_t* __restrict__ split_z_out,
    int64_t* __restrict__ split_acc_out,
    const uint32_t* __restrict__ d_t_ptr) {
    const uint32_t sj = blockIdx.x;
    const uint32_t s_idx = blockIdx.y;
    if (s_idx >= num_slots || sj >= DECODE_ATTN_SPLIT_J) return;

    const uint32_t tid = threadIdx.x;  // 0..127 (4 warps)
    const uint32_t wid = tid >> 5U;    // 0..3
    const uint32_t lane = tid & 31U;   // 0..31
    const uint32_t h = slots[s_idx];
    const uint32_t t = (d_t_ptr != nullptr) ? *d_t_ptr : t_val;

    const int64_t* sm_row = split_max_in + static_cast<size_t>(s_idx) * DECODE_ATTN_SPLIT_J;
    int64_t m_max = sm_row[0];
    #pragma unroll
    for (uint32_t s = 1U; s < DECODE_ATTN_SPLIT_J; ++s) {
        const int64_t v = sm_row[s];
        if (v > m_max) m_max = v;
    }

    const uint32_t w_swa = W_swa[h];
    const uint32_t j_win_start = (t + 1U > w_swa) ? (t + 1U - w_swa) : 0U;
    const int32_t* v_base = X + static_cast<size_t>(src_V[h]) * stride_T * 128ULL;
    const int64_t* sc_row = scores_in + static_cast<size_t>(s_idx) * stride_T;

    int64_t z_part = 0LL;
    int64_t a0 = 0LL, a1 = 0LL, a2 = 0LL, a3 = 0LL;
    constexpr uint32_t J_STRIDE = DECODE_ATTN_SPLIT_J * 4U;  // 32
    for (uint32_t j = sj * 4U + wid; j <= t; j += J_STRIDE) {
        const int64_t sc = sc_row[j];
        const int64_t in_win = (j >= j_win_start) ? 1LL : 0LL;
        const int64_t u_diff = in_win * (m_max - sc);
        const int64_t ew = in_win * static_cast<int64_t>(dev_lookup_exp18(exp18_lut, u_diff));
        if (lane == 0U) z_part += ew;
        const int4 vj = *reinterpret_cast<const int4*>(&v_base[static_cast<size_t>(j) * 128ULL + lane * 4U]);
        a0 += ew * static_cast<int64_t>(vj.x);
        a1 += ew * static_cast<int64_t>(vj.y);
        a2 += ew * static_cast<int64_t>(vj.z);
        a3 += ew * static_cast<int64_t>(vj.w);
    }

    alignas(16) __shared__ int64_t s_acc[4][128];
    __shared__ int64_t s_wz[4];
    if (lane == 0U) s_wz[wid] = z_part;
    s_acc[wid][lane * 4U + 0U] = a0;
    s_acc[wid][lane * 4U + 1U] = a1;
    s_acc[wid][lane * 4U + 2U] = a2;
    s_acc[wid][lane * 4U + 3U] = a3;
    __syncthreads();

    const size_t split_slot = static_cast<size_t>(s_idx) * DECODE_ATTN_SPLIT_J + sj;
    if (tid == 0U) {
        split_z_out[split_slot] = s_wz[0] + s_wz[1] + s_wz[2] + s_wz[3];
    }
    split_acc_out[split_slot * 128ULL + tid] = s_acc[0][tid] + s_acc[1][tid] + s_acc[2][tid] + s_acc[3][tid];
}

__global__ void kernel_wave_attn_decode_reduce_128(
    const uint32_t* __restrict__ slots,
    uint32_t num_slots,
    const uint32_t* __restrict__ dst_O,
    uint32_t t_val,
    uint32_t stride_T,
    const int64_t* __restrict__ split_z_in,
    const int64_t* __restrict__ split_acc_in,
    int32_t* __restrict__ X,
    const uint32_t* __restrict__ d_t_ptr) {
    const uint32_t s_idx = blockIdx.y;
    const uint32_t c = threadIdx.x;
    if (s_idx >= num_slots || c >= 128U) return;

    const uint32_t h = slots[s_idx];
    const uint32_t t = (d_t_ptr != nullptr) ? *d_t_ptr : t_val;
    const size_t base = static_cast<size_t>(s_idx) * DECODE_ATTN_SPLIT_J;
    int64_t z_sum = 0LL;
    int64_t acc_c = 0LL;
    #pragma unroll
    for (uint32_t s = 0U; s < DECODE_ATTN_SPLIT_J; ++s) {
        z_sum += split_z_in[base + s];
        acc_c += split_acc_in[(base + s) * 128ULL + c];
    }
    const uint64_t denom = static_cast<uint64_t>(2LL * z_sum);
    const uint64_t num = static_cast<uint64_t>(2LL * acc_c + ((1LL << 24) + 1LL) * z_sum);
    const uint64_t o_tilde = num / denom;
    X[(static_cast<size_t>(dst_O[h]) * stride_T + t) * 128ULL + c] =
        static_cast<int32_t>(static_cast<int64_t>(o_tilde) - (1LL << 23));
}

// Constant-work idle Attention complement matching kernel_wave_attn_fast work per head (G8 closure).
template <uint32_t D_CONST>
__global__ void kernel_idle_attn_complement_fast(
    uint32_t num_idle_heads,
    uint32_t T,
    const int32_t* __restrict__ exp18_lut,
    const int32_t* __restrict__ X,
    unsigned int* __restrict__ idle_sink) {
    constexpr uint32_t NW = 8U;
    const uint32_t t = blockIdx.x;
    const uint32_t h_idx = blockIdx.y;
    if (h_idx >= num_idle_heads || t >= T) return;

    const uint32_t tid = threadIdx.x;

    alignas(16) __shared__ int32_t s_qhat[D_CONST];
    alignas(16) __shared__ int64_t s_scores[1024];
    alignas(16) __shared__ int64_t s_acc[NW][D_CONST];
    __shared__ int64_t s_wmax[NW];
    __shared__ int64_t s_wzsum[NW];
    __shared__ int64_t s_mmax;
    __shared__ int64_t s_ztotal;

    if (tid < D_CONST) {
        s_qhat[tid] = X[static_cast<size_t>(t) * D_CONST + tid];
    }
    __syncthreads();

    const int32_t* k_base = X;  // drawer 0 (all zeros)
    const int32_t* v_base = X;
    const bool cache_scores = (t < 1024U);

    if constexpr (D_CONST == 128U) {
        const uint32_t wid = tid >> 5U;
        const uint32_t lane = tid & 31U;
        const int4 qh = *reinterpret_cast<const int4*>(&s_qhat[lane * 4U]);

        int64_t w_max = INT64_MIN;
        for (uint32_t j = wid; j <= t; j += NW) {
            const int4 kj = *reinterpret_cast<const int4*>(&k_base[static_cast<size_t>(j) * 128ULL + lane * 4U]);
            int64_t dot = static_cast<int64_t>(qh.x) * static_cast<int64_t>(kj.x)
                        + static_cast<int64_t>(qh.y) * static_cast<int64_t>(kj.y)
                        + static_cast<int64_t>(qh.z) * static_cast<int64_t>(kj.z)
                        + static_cast<int64_t>(qh.w) * static_cast<int64_t>(kj.w);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                dot += __shfl_down_sync(0xffffffffu, dot, off);
            }
            if (lane == 0U) {
                const int64_t sc = (dot + Q12_HALF) >> Q12_SHIFT;
                if (cache_scores) s_scores[j] = sc;
                if (sc > w_max) w_max = sc;
            }
        }
        if (lane == 0U) s_wmax[wid] = w_max;
        __syncthreads();

        if (tid == 0U) {
            int64_t mm = s_wmax[0];
            #pragma unroll
            for (uint32_t w = 1U; w < NW; ++w) {
                if (s_wmax[w] > mm) mm = s_wmax[w];
            }
            s_mmax = mm;
        }
        __syncthreads();
        const int64_t m_max = s_mmax;

        int64_t z_part = 0LL;
        int64_t a0 = 0LL, a1 = 0LL, a2 = 0LL, a3 = 0LL;
        for (uint32_t j = wid; j <= t; j += NW) {
            int64_t sc = 0LL;
            if (cache_scores) {
                sc = s_scores[j];
            } else {
                const int4 kj = *reinterpret_cast<const int4*>(&k_base[static_cast<size_t>(j) * 128ULL + lane * 4U]);
                int64_t dot = static_cast<int64_t>(qh.x) * static_cast<int64_t>(kj.x)
                            + static_cast<int64_t>(qh.y) * static_cast<int64_t>(kj.y)
                            + static_cast<int64_t>(qh.z) * static_cast<int64_t>(kj.z)
                            + static_cast<int64_t>(qh.w) * static_cast<int64_t>(kj.w);
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    dot += __shfl_down_sync(0xffffffffu, dot, off);
                }
                dot = __shfl_sync(0xffffffffu, dot, 0);
                sc = (dot + Q12_HALF) >> Q12_SHIFT;
            }
            const int64_t ew = static_cast<int64_t>(dev_lookup_exp18(exp18_lut, m_max - sc));
            if (lane == 0U) z_part += ew;
            const int4 vj = *reinterpret_cast<const int4*>(&v_base[static_cast<size_t>(j) * 128ULL + lane * 4U]);
            a0 += ew * static_cast<int64_t>(vj.x);
            a1 += ew * static_cast<int64_t>(vj.y);
            a2 += ew * static_cast<int64_t>(vj.z);
            a3 += ew * static_cast<int64_t>(vj.w);
        }
        if (lane == 0U) s_wzsum[wid] = z_part;
        s_acc[wid][lane * 4U + 0U] = a0;
        s_acc[wid][lane * 4U + 1U] = a1;
        s_acc[wid][lane * 4U + 2U] = a2;
        s_acc[wid][lane * 4U + 3U] = a3;
        __syncthreads();

        if (tid == 0U) {
            int64_t zt = 0LL;
            #pragma unroll
            for (uint32_t w = 0U; w < NW; ++w) zt += s_wzsum[w];
            s_ztotal = zt;
        }
        __syncthreads();

        if (tid < 128U) {
            int64_t acc_c = 0LL;
            #pragma unroll
            for (uint32_t w = 0U; w < NW; ++w) acc_c += s_acc[w][tid];
            const int64_t z_sum = s_ztotal;
            const uint64_t denom = static_cast<uint64_t>(2LL * z_sum);
            const uint64_t num = static_cast<uint64_t>(2LL * acc_c + ((1LL << 24) + 1LL) * z_sum);
            const uint64_t o_tilde = num / denom;
            const int32_t out_val = static_cast<int32_t>(static_cast<int64_t>(o_tilde) - (1LL << 23));
            const uint32_t bucket = (blockIdx.x + blockIdx.y * gridDim.x) & (IDLE_SINK_BUCKETS - 1U);
            atomicAdd(&idle_sink[static_cast<size_t>(bucket) * 128ULL + tid], static_cast<unsigned int>(out_val));
        }
    } else {
        const uint32_t sw = tid >> 4U;
        const uint32_t c = tid & 15U;
        const unsigned hmask = (sw & 1U) ? 0xffff0000u : 0x0000ffffu;
        const int64_t qh = static_cast<int64_t>(s_qhat[c]);

        int64_t w_max = INT64_MIN;
        for (uint32_t j = sw; j <= t; j += NW) {
            int64_t dot = qh * static_cast<int64_t>(k_base[static_cast<size_t>(j) * 16ULL + c]);
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                dot += __shfl_down_sync(hmask, dot, off, 16);
            }
            if (c == 0U) {
                const int64_t sc = (dot + Q12_HALF) >> Q12_SHIFT;
                if (cache_scores) s_scores[j] = sc;
                if (sc > w_max) w_max = sc;
            }
        }
        if (c == 0U) s_wmax[sw] = w_max;
        __syncthreads();

        if (tid == 0U) {
            int64_t mm = s_wmax[0];
            #pragma unroll
            for (uint32_t w = 1U; w < NW; ++w) {
                if (s_wmax[w] > mm) mm = s_wmax[w];
            }
            s_mmax = mm;
        }
        __syncthreads();
        const int64_t m_max = s_mmax;

        int64_t z_part = 0LL;
        int64_t acc_c = 0LL;
        for (uint32_t j = sw; j <= t; j += NW) {
            int64_t sc = 0LL;
            if (cache_scores) {
                sc = s_scores[j];
            } else {
                int64_t dot = qh * static_cast<int64_t>(k_base[static_cast<size_t>(j) * 16ULL + c]);
                #pragma unroll
                for (int off = 8; off > 0; off >>= 1) {
                    dot += __shfl_down_sync(hmask, dot, off, 16);
                }
                dot = __shfl_sync(hmask, dot, 0, 16);
                sc = (dot + Q12_HALF) >> Q12_SHIFT;
            }
            const int64_t ew = static_cast<int64_t>(dev_lookup_exp18(exp18_lut, m_max - sc));
            if (c == 0U) z_part += ew;
            acc_c += ew * static_cast<int64_t>(v_base[static_cast<size_t>(j) * 16ULL + c]);
        }
        if (c == 0U) s_wzsum[sw] = z_part;
        s_acc[sw][c] = acc_c;
        __syncthreads();

        if (tid == 0U) {
            int64_t zt = 0LL;
            #pragma unroll
            for (uint32_t w = 0U; w < NW; ++w) zt += s_wzsum[w];
            s_ztotal = zt;
        }
        __syncthreads();

        if (tid < 16U) {
            int64_t acc_tot = 0LL;
            #pragma unroll
            for (uint32_t w = 0U; w < NW; ++w) acc_tot += s_acc[w][tid];
            const int64_t z_sum = s_ztotal;
            const uint64_t denom = static_cast<uint64_t>(2LL * z_sum);
            const uint64_t num = static_cast<uint64_t>(2LL * acc_tot + ((1LL << 24) + 1LL) * z_sum);
            const uint64_t o_tilde = num / denom;
            const int32_t out_val = static_cast<int32_t>(static_cast<int64_t>(o_tilde) - (1LL << 23));
            const uint32_t bucket = (blockIdx.x + blockIdx.y * gridDim.x) & (IDLE_SINK_BUCKETS - 1U);
            atomicAdd(&idle_sink[static_cast<size_t>(bucket) * 16ULL + tid], static_cast<unsigned int>(out_val));
        }
    }
}

// Fused single-pass logits gather + per-block greedy argmax (Stage 1 of 2-stage parallel argmax)
__global__ void kernel_gather_logits_and_block_argmax(
    const int32_t* __restrict__ X,
    const uint8_t* __restrict__ valid_vocab,
    uint32_t s_logit_base,
    uint32_t B_V,
    uint32_t t_val,
    uint32_t stride_T,
    uint32_t D,
    uint32_t V_pad,
    int32_t*  __restrict__ out_logits,
    int64_t*  __restrict__ block_best_val,
    uint32_t* __restrict__ block_best_id,
    const uint32_t* __restrict__ d_t_ptr = nullptr) {
    const uint32_t b = blockIdx.x;
    const uint32_t c = threadIdx.x;
    if (b >= B_V || c >= D) return;

    const uint32_t t = (d_t_ptr != nullptr) ? *d_t_ptr : t_val;

    const uint32_t v = b * D + c;
    const int32_t val = X[(static_cast<size_t>(s_logit_base + b) * stride_T + t) * D + c];
    if (out_logits != nullptr) {
        out_logits[v] = val;
    }

    int64_t bv = (valid_vocab[v] == 1U) ? static_cast<int64_t>(val) : INT64_MIN;
    uint32_t bi = (valid_vocab[v] == 1U) ? v : V_pad;

    __shared__ int64_t  s_val[4];
    __shared__ uint32_t s_id[4];

    if (D == 128U) {
        const uint32_t wid = c >> 5U;
        const uint32_t lane = c & 31U;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const int64_t ov = __shfl_down_sync(0xffffffffu, bv, off);
            const uint32_t oi = __shfl_down_sync(0xffffffffu, bi, off);
            if (oi < V_pad && (bi == V_pad || ov > bv || (ov == bv && oi < bi))) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0U) {
            s_val[wid] = bv;
            s_id[wid] = bi;
        }
        __syncthreads();
        if (c == 0U) {
            int64_t rv = s_val[0];
            uint32_t ri = s_id[0];
            #pragma unroll
            for (uint32_t w = 1U; w < 4U; ++w) {
                const uint32_t oi = s_id[w];
                const int64_t ov = s_val[w];
                if (oi < V_pad && (ri == V_pad || ov > rv || (ov == rv && oi < ri))) {
                    rv = ov;
                    ri = oi;
                }
            }
            block_best_val[b] = rv;
            block_best_id[b] = ri;
        }
    } else {
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            const int64_t ov = __shfl_down_sync(0x0000ffffu, bv, off, 16);
            const uint32_t oi = __shfl_down_sync(0x0000ffffu, bi, off, 16);
            if (oi < V_pad && (bi == V_pad || ov > bv || (ov == bv && oi < bi))) {
                bv = ov;
                bi = oi;
            }
        }
        if (c == 0U) {
            block_best_val[b] = bv;
            block_best_id[b] = bi;
        }
    }
}

// Stage 2: Finalize greedy argmax across B_V block winners, write d_tok_ids[next_t],
// and optionally increment *d_t_ptr_inc in-place for zero-update CUDA Graph decode replay.
__global__ void kernel_reduce_block_argmax(
    const int64_t*  __restrict__ block_best_val,
    const uint32_t* __restrict__ block_best_id,
    uint32_t B_V,
    uint32_t V_pad,
    uint32_t* __restrict__ out_win_id,
    uint32_t* __restrict__ tok_ids_opt,
    uint32_t next_t,
    uint32_t max_seq_len,
    uint32_t* __restrict__ d_t_ptr_inc = nullptr) {
    const uint32_t tid = threadIdx.x;
    int64_t best_v = INT64_MIN;
    uint32_t best_i = V_pad;
    for (uint32_t b = tid; b < B_V; b += 256U) {
        const uint32_t oi = block_best_id[b];
        const int64_t ov = block_best_val[b];
        if (oi < V_pad && (best_i == V_pad || ov > best_v || (ov == best_v && oi < best_i))) {
            best_v = ov;
            best_i = oi;
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const int64_t ov = __shfl_down_sync(0xffffffffu, best_v, off);
        const uint32_t oi = __shfl_down_sync(0xffffffffu, best_i, off);
        if (oi < V_pad && (best_i == V_pad || ov > best_v || (ov == best_v && oi < best_i))) {
            best_v = ov;
            best_i = oi;
        }
    }
    __shared__ int64_t s_val[8];
    __shared__ uint32_t s_id[8];
    if ((tid & 31U) == 0U) {
        s_val[tid >> 5U] = best_v;
        s_id[tid >> 5U] = best_i;
    }
    __syncthreads();
    if (tid == 0U) {
        int64_t rv = s_val[0];
        uint32_t ri = s_id[0];
        #pragma unroll
        for (uint32_t w = 1U; w < 8U; ++w) {
            const uint32_t oi = s_id[w];
            const int64_t ov = s_val[w];
            if (oi < V_pad && (ri == V_pad || ov > rv || (ov == rv && oi < ri))) {
                rv = ov;
                ri = oi;
            }
        }
        out_win_id[0] = ri;
        uint32_t nt = next_t;
        if (d_t_ptr_inc != nullptr) {
            nt = *d_t_ptr_inc + 1U;
            *d_t_ptr_inc = nt;
        }
        if (tok_ids_opt != nullptr && nt < max_seq_len) {
            tok_ids_opt[nt] = ri;
        }
    }
}

// ============================================================================
// 4. Branchless Full-Container Constant-Work Compact GPU Witness Kernels (G8 Closure)
// ============================================================================
// Minimal-PCIe architecture: GPU computes all heavy reductions & matmuls across full
// public tier capacities (G8 constant-work) and streams ONLY compact non-redundant
// tensors over PCIe Gen5 x16, while the 32-thread host pool expands derived columns
// directly in L2/L3 cache overlapped with double-buffered pinned D2H DMA.

// Branchless full-container RMSNorm group init (active groups + G8 idle sink buckets)
__global__ void kernel_dense_norm_init_grp(
    uint32_t G_norm,
    uint32_t T,
    const uint64_t* __restrict__ eps_scaled,
    uint64_t* __restrict__ Sigma_grp_ext) {
    const uint64_t total = static_cast<uint64_t>(G_norm + NORM_GRP_SINK_BUCKETS) * T;
    const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const uint32_t g = static_cast<uint32_t>(idx / T);
    Sigma_grp_ext[idx] = (g < G_norm) ? eps_scaled[g] : 1ULL;
}

// Compact branchless full-container RMSNorm slot reduction (warp-shuffle, 0 U_norm/U_eff writes!)
__global__ void kernel_dense_norm_slot_part_compact(
    uint32_t u_offset,
    uint32_t u_count,
    uint32_t B_norm,
    uint32_t G_norm,
    uint32_t T,
    uint32_t D,
    const uint32_t* __restrict__ is_real_norm,
    const uint32_t* __restrict__ src_norm,
    const uint32_t* __restrict__ grp_id,
    const uint32_t* __restrict__ valid_norm_col,
    const int32_t*  __restrict__ X,
    uint64_t* __restrict__ sigma_part,
    uint64_t* __restrict__ Sigma_grp_ext,
    uint32_t skip_idle = 0U) {
    const uint32_t t = blockIdx.x;
    const uint32_t u_loc = blockIdx.y;
    const uint32_t u = u_offset + u_loc;
    const uint32_t c = threadIdx.x;
    if (u_loc >= u_count || u >= B_norm || t >= T || c >= D) return;
    if (skip_idle != 0U && is_real_norm[u] == 0U) {
        if (c == 0U) {
            sigma_part[static_cast<size_t>(u_loc) * T + t] = 0ULL;
        }
        return;
    }

    __shared__ uint64_t s_warp[4];
    const int32_t un = X[(static_cast<size_t>(src_norm[u]) * T + t) * D + c];
    const int32_t ue = static_cast<int32_t>(valid_norm_col[static_cast<size_t>(u) * D + c]) * un;
    uint64_t sq = static_cast<uint64_t>(static_cast<int64_t>(ue) * static_cast<int64_t>(ue));

    uint64_t sp = 0ULL;
    if (D == 128U) {
        const uint32_t wid = c >> 5U;
        const uint32_t lane = c & 31U;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            sq += __shfl_down_sync(0xffffffffu, sq, off);
        }
        if (lane == 0U) s_warp[wid] = sq;
        __syncthreads();
        if (c == 0U) {
            sp = s_warp[0] + s_warp[1] + s_warp[2] + s_warp[3];
        }
    } else {
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            sq += __shfl_down_sync(0x0000ffffu, sq, off, 16);
        }
        if (c == 0U) {
            sp = sq;
        }
    }
    if (c == 0U) {
        sigma_part[static_cast<size_t>(u_loc) * T + t] = sp;
        const uint32_t g_dst = is_real_norm[u] ? grp_id[u] : (G_norm + (u & (NORM_GRP_SINK_BUCKETS - 1U)));
        const size_t gi = static_cast<size_t>(g_dst) * T + t;
        atomicAdd(reinterpret_cast<unsigned long long*>(&Sigma_grp_ext[gi]), static_cast<unsigned long long>(sp));
    }
}

__global__ void kernel_dense_norm_grp_inv(
    uint32_t g_offset,
    uint32_t g_count,
    uint32_t G_norm,
    uint32_t T,
    const uint64_t* __restrict__ num_scale,
    const uint64_t* __restrict__ Sigma_grp_ext,
    uint64_t* __restrict__ sigma_grp,
    uint64_t* __restrict__ h_half,
    uint64_t* __restrict__ b_odd,
    uint64_t* __restrict__ r_inv_full,
    uint64_t* __restrict__ rem_inv) {
    const uint64_t loc_idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (loc_idx >= static_cast<uint64_t>(g_count) * T) return;
    const uint32_t g_loc = static_cast<uint32_t>(loc_idx / T);
    const uint32_t t = static_cast<uint32_t>(loc_idx - static_cast<uint64_t>(g_loc) * T);
    const uint32_t g = g_offset + g_loc;
    if (g >= G_norm) return;
    const uint64_t glob_idx = static_cast<uint64_t>(g) * T + t;
    const uint64_t sig = isqrt_u64(Sigma_grp_ext[glob_idx]);
    const uint64_t hh = sig >> 1ULL;
    const uint64_t bo = sig & 1ULL;
    const uint64_t num = num_scale[g] + hh;
    const uint64_t ri = num / sig;
    sigma_grp[loc_idx] = sig;
    h_half[loc_idx] = hh;
    b_odd[loc_idx] = bo;
    r_inv_full[glob_idx] = ri;
    rem_inv[loc_idx] = num - ri * sig;
}

// Compact Multi-Warp Branchless Head-Tiled AttentionPool Witness (7.28x less PCIe D2H!):
// Computes exact Q_hat * K^T -> dot_qk[h, t, j], deterministic min-j (m_max, j_peak), Z_attn,
// and exact E_attn * V -> Acc_attn[h, t, c] across full [0..B_attn) x [0..T) x [0..T) (G8-safe).
// From dot_qk (int64, |dot| <= 2^53), host recovers exact S_qk and r_qk in 2 instructions and
// expands all 23 AttentionPool arrays directly from L2/L3-hot pinned staging!
template <uint32_t D_CONST>
__global__ void kernel_dense_attn_compact(
    uint32_t h_offset,
    uint32_t h_count,
    uint32_t B_attn,
    uint32_t T,
    const uint32_t* __restrict__ src_Q,
    const uint32_t* __restrict__ src_K,
    const uint32_t* __restrict__ src_V,
    const uint32_t* __restrict__ q_scale,
    const uint32_t* __restrict__ W_swa,
    const int32_t*  __restrict__ exp18_lut,
    const int32_t*  __restrict__ X,
    int64_t*  __restrict__ dot_qk,
    int64_t*  __restrict__ m_max,
    uint32_t* __restrict__ j_peak,
    int64_t*  __restrict__ Z_attn,
    int64_t*  __restrict__ Acc_attn,
    const uint32_t* __restrict__ head_indices_opt = nullptr) {
    constexpr uint32_t NW = 8U;
    constexpr uint32_t BLK_THREADS = (D_CONST == 128U) ? 256U : 128U;
    const uint32_t t = blockIdx.x;
    const uint32_t h_loc = blockIdx.y;
    if (h_loc >= h_count || t >= T) return;
    const uint32_t h = (head_indices_opt != nullptr) ? head_indices_opt[h_offset + h_loc] : (h_offset + h_loc);
    if (h >= B_attn) return;

    const uint32_t tid = threadIdx.x;
    const size_t ht = static_cast<size_t>(h_loc) * T + t;
    const size_t tt_base = ht * T;

    alignas(16) __shared__ int32_t  s_qhat[D_CONST];
    alignas(16) __shared__ uint32_t s_ea[1024];
    alignas(16) __shared__ int64_t  s_acc[NW][D_CONST];
    __shared__ int64_t  s_best_sc[NW];
    __shared__ uint32_t s_best_j[NW];
    __shared__ int64_t  s_wzsum[NW];
    __shared__ int64_t  s_mmax;

    if (tid < D_CONST) {
        const int32_t qv = X[(static_cast<size_t>(src_Q[h]) * T + t) * D_CONST + tid];
        s_qhat[tid] = sat_round_shift12(static_cast<int64_t>(qv) * static_cast<int64_t>(q_scale[h]));
    }
    __syncthreads();  // Barrier 1

    const int64_t w_swa = static_cast<int64_t>(W_swa[h]);
    const int32_t* k_base = X + static_cast<size_t>(src_K[h]) * T * D_CONST;
    const int32_t* v_base = X + static_cast<size_t>(src_V[h]) * T * D_CONST;

    // Pass 1: Parallel Q_hat * K across 8 warps / sub-warps (ZERO barriers inside loop!)
    if constexpr (D_CONST == 128U) {
        const uint32_t wid = tid >> 5U;
        const uint32_t lane = tid & 31U;
        const int4 qh = *reinterpret_cast<const int4*>(&s_qhat[lane * 4U]);
        int64_t best_sc = INT64_MIN;
        uint32_t best_j = 0xFFFFFFFFU;

        for (uint32_t j = wid; j < T; j += NW) {
            const int4 kj = *reinterpret_cast<const int4*>(&k_base[static_cast<size_t>(j) * 128ULL + lane * 4U]);
            int64_t dot = static_cast<int64_t>(qh.x) * static_cast<int64_t>(kj.x)
                        + static_cast<int64_t>(qh.y) * static_cast<int64_t>(kj.y)
                        + static_cast<int64_t>(qh.z) * static_cast<int64_t>(kj.z)
                        + static_cast<int64_t>(qh.w) * static_cast<int64_t>(kj.w);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                dot += __shfl_down_sync(0xffffffffu, dot, off);
            }
            if (lane == 0U) {
                dot_qk[tt_base + j] = dot;
                const int64_t diff = static_cast<int64_t>(t) - static_cast<int64_t>(j);
                const uint32_t mw = (diff >= 0LL && diff < w_swa) ? 1U : 0U;
                const int64_t sqk = (dot + Q12_HALF) >> Q12_SHIFT;
                if (mw == 1U && (sqk > best_sc || (sqk == best_sc && j < best_j))) {
                    best_sc = sqk;
                    best_j = j;
                }
            }
        }
        if (lane == 0U) {
            s_best_sc[wid] = best_sc;
            s_best_j[wid] = best_j;
        }
    } else {
        const uint32_t sw = tid >> 4U;
        const uint32_t c = tid & 15U;
        const unsigned hmask = (sw & 1U) ? 0xffff0000u : 0x0000ffffu;
        const int64_t qh = static_cast<int64_t>(s_qhat[c]);
        int64_t best_sc = INT64_MIN;
        uint32_t best_j = 0xFFFFFFFFU;

        for (uint32_t j = sw; j < T; j += NW) {
            int64_t dot = qh * static_cast<int64_t>(k_base[static_cast<size_t>(j) * 16ULL + c]);
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                dot += __shfl_down_sync(hmask, dot, off, 16);
            }
            if (c == 0U) {
                dot_qk[tt_base + j] = dot;
                const int64_t diff = static_cast<int64_t>(t) - static_cast<int64_t>(j);
                const uint32_t mw = (diff >= 0LL && diff < w_swa) ? 1U : 0U;
                const int64_t sqk = (dot + Q12_HALF) >> Q12_SHIFT;
                if (mw == 1U && (sqk > best_sc || (sqk == best_sc && j < best_j))) {
                    best_sc = sqk;
                    best_j = j;
                }
            }
        }
        if (c == 0U) {
            s_best_sc[sw] = best_sc;
            s_best_j[sw] = best_j;
        }
    }
    __syncthreads();  // Barrier 2

    if (tid == 0U) {
        int64_t best_sc = INT64_MIN;
        uint32_t best_j = 0xFFFFFFFFU;
        #pragma unroll
        for (uint32_t w = 0U; w < NW; ++w) {
            const int64_t sc = s_best_sc[w];
            const uint32_t j = s_best_j[w];
            if (j < T && (best_j == 0xFFFFFFFFU || sc > best_sc || (sc == best_sc && j < best_j))) {
                best_sc = sc;
                best_j = j;
            }
        }
        m_max[ht] = best_sc;
        j_peak[ht] = best_j;
        s_mmax = best_sc;
    }
    __syncthreads();  // Barrier 3

    const int64_t mm = s_mmax;
    const bool cache_ea = (T <= 1024U);

    // Pass 2A: Compute E_attn (cached in s_ea when T <= 1024) and reduce Z_attn
    int64_t t_zsum = 0LL;
    for (uint32_t j = tid; j < T; j += BLK_THREADS) {
        const int64_t diff = static_cast<int64_t>(t) - static_cast<int64_t>(j);
        const uint32_t mw = (diff >= 0LL && diff < w_swa) ? 1U : 0U;
        const int64_t sqk = (dot_qk[tt_base + j] + Q12_HALF) >> Q12_SHIFT;
        const int64_t ud = mw ? (mm - sqk) : 0LL;
        const uint32_t ea = mw ? static_cast<uint32_t>(dev_lookup_exp18(exp18_lut, ud)) : 0U;
        if (cache_ea) s_ea[j] = ea;
        t_zsum += static_cast<int64_t>(ea);
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        t_zsum += __shfl_down_sync(0xffffffffu, t_zsum, off);
    }
    if ((tid & 31U) == 0U) {
        s_wzsum[tid >> 5U] = t_zsum;
    }
    __syncthreads();  // Barrier 4

    constexpr uint32_t PHYS_WARPS = BLK_THREADS >> 5U;  // 8 (D=128) or 4 (D=16)
    if (tid == 0U) {
        int64_t zt = 0LL;
        #pragma unroll
        for (uint32_t w = 0U; w < PHYS_WARPS; ++w) zt += s_wzsum[w];
        Z_attn[ht] = zt;
    }

    auto load_ea_j = [&](uint32_t j) -> int64_t {
        if (cache_ea) return static_cast<int64_t>(s_ea[j]);
        const int64_t diff = static_cast<int64_t>(t) - static_cast<int64_t>(j);
        const uint32_t mw = (diff >= 0LL && diff < w_swa) ? 1U : 0U;
        const int64_t sqk = (dot_qk[tt_base + j] + Q12_HALF) >> Q12_SHIFT;
        const int64_t ud = mw ? (mm - sqk) : 0LL;
        return mw ? static_cast<int64_t>(dev_lookup_exp18(exp18_lut, ud)) : 0LL;
    };

    // Pass 2B: Parallel E_attn * V across 8 warps / sub-warps with int4 coalesced V loads
    if constexpr (D_CONST == 128U) {
        const uint32_t wid = tid >> 5U;
        const uint32_t lane = tid & 31U;
        int64_t a0 = 0LL, a1 = 0LL, a2 = 0LL, a3 = 0LL;
        for (uint32_t j = wid; j < T; j += NW) {
            const int64_t ea = load_ea_j(j);
            const int4 vj = *reinterpret_cast<const int4*>(&v_base[static_cast<size_t>(j) * 128ULL + lane * 4U]);
            a0 += ea * static_cast<int64_t>(vj.x);
            a1 += ea * static_cast<int64_t>(vj.y);
            a2 += ea * static_cast<int64_t>(vj.z);
            a3 += ea * static_cast<int64_t>(vj.w);
        }
        s_acc[wid][lane * 4U + 0U] = a0;
        s_acc[wid][lane * 4U + 1U] = a1;
        s_acc[wid][lane * 4U + 2U] = a2;
        s_acc[wid][lane * 4U + 3U] = a3;
    } else {
        const uint32_t sw = tid >> 4U;
        const uint32_t c = tid & 15U;
        int64_t acc_c = 0LL;
        for (uint32_t j = sw; j < T; j += NW) {
            const int64_t ea = load_ea_j(j);
            acc_c += ea * static_cast<int64_t>(v_base[static_cast<size_t>(j) * 16ULL + c]);
        }
        s_acc[sw][c] = acc_c;
    }
    __syncthreads();  // Barrier 5 (total 5 barriers independent of T!)

    if (tid < D_CONST) {
        int64_t acc_c = 0LL;
        #pragma unroll
        for (uint32_t w = 0U; w < NW; ++w) acc_c += s_acc[w][tid];
        Acc_attn[ht * D_CONST + tid] = acc_c;
    }
}

// Fast inline host LUT helpers (bit-identical to PublicLuts::lookup_silu / lookup_exp18)
inline int32_t host_lookup_silu_fast(const int32_t* __restrict__ silu_lut, int32_t x) noexcept {
    if (x < -65536) return 0;
    if (x > 65535) return x;
    return silu_lut[x + 65536];
}

}  // namespace

// ============================================================================
// 5. CudaVmEngine Implementation (Pipelined Streams + Reusable Pinned Staging)
// ============================================================================

bool cuda_vm_available() {
    int count = 0;
    const cudaError_t err = cudaGetDeviceCount(&count);
    return (err == cudaSuccess && count > 0);
}

struct DeviceWave {
    DeviceBuf<uint32_t> emb_slots;
    DeviceBuf<uint32_t> lin_slots;
    DeviceBuf<uint32_t> norm_groups;
    DeviceBuf<uint32_t> rope_slots;
    DeviceBuf<uint32_t> swiglu_slots;
    DeviceBuf<uint32_t> attn_slots;
    uint32_t gemv_num_splits = 1U;
};

struct CudaVmEngine::Impl {
    const StaticModelBundle& model;
    const TokenizerSpec& tok;
    CompiledSchedule sched;
    uint32_t max_seq_len = 0;

    // Persistent cgroup-aware host worker pool + async resize slot for remaining strict std::vector (O_attn)
    HostThreadPool host_pool;
    PersistentAsyncSlot bg_resize[1];

    // Streams & events for overlapping GPU compute and pinned async H2D/D2H DMA
    cudaStream_t compute_stream = nullptr;
    cudaStream_t d2h_stream = nullptr;
    cudaEvent_t  ev_comp_done[2] = {nullptr, nullptr};
    cudaEvent_t  ev_d2h_done[2] = {nullptr, nullptr};

    // Host & Device LUTs (copied directly from PublicLuts::instance())
    std::vector<int32_t> h_silu_lut;
    std::vector<int32_t> h_exp18_lut;
    std::vector<int32_t> h_cos_lut;
    std::vector<int32_t> h_sin_lut;
    DeviceBuf<int32_t> d_silu_lut;
    DeviceBuf<int32_t> d_exp18_lut;
    DeviceBuf<int32_t> d_cos_lut;
    DeviceBuf<int32_t> d_sin_lut;

    // Device tokenizer bitmaps
    DeviceBuf<uint8_t> d_valid_vocab;

    // Device static model tables
    DeviceBuf<uint8_t>  d_W_packed;
    DeviceBuf<uint32_t> d_dst_emb, d_emb_base;
    DeviceBuf<uint32_t> d_lin_mm_offsets, d_lin_mm_src_x, d_lin_mm_wid;
    DeviceBuf<uint32_t> d_dst_lin, d_res_en, d_src_res;
    DeviceBuf<int32_t>  d_beta;
    DeviceBuf<uint32_t> d_norm_grp_offsets, d_norm_grp_slots;
    DeviceBuf<uint32_t> d_is_real_norm, d_src_norm, d_dst_norm, d_grp_id, d_valid_norm_col;
    DeviceBuf<int32_t>  d_gamma;
    DeviceBuf<uint64_t> d_eps_scaled, d_num_scale;
    DeviceBuf<uint32_t> d_src_rope, d_dst_rope, d_rope_amp, d_Omega;
    DeviceBuf<uint32_t> d_src_gate, d_src_up, d_dst_swiglu;
    DeviceBuf<uint32_t> d_src_Q, d_src_K, d_src_V, d_dst_O, d_q_scale, d_W_swa;

    // Device topological waves
    std::vector<DeviceWave> d_waves;

    // Constant-work idle complement descriptors (lazily uploaded iff ARCHZKP_STRICT_G8_TIMING=1)
    uint32_t active_lin_count = 0;
    uint32_t idle_mm_count = 0;
    uint32_t idle_lin_slots_count = 0;
    uint32_t idle_attn_count = 0;
    bool idle_complement_ready = false;
    DeviceBuf<uint32_t> d_idle_lin_slots;
    DeviceBuf<uint32_t> d_idle_mm_offsets;
    DeviceBuf<uint32_t> d_idle_mm_src_x;
    DeviceBuf<uint32_t> d_idle_mm_wid;
    DeviceBuf<uint32_t> d_idle_dst_lin;
    DeviceBuf<uint32_t> d_idle_res_en;
    DeviceBuf<uint32_t> d_idle_src_res;
    DeviceBuf<int32_t>  d_idle_beta;
    DeviceBuf<unsigned int> d_idle_sink;

    // Precomputed active/idle partition metadata for !strict_g8 idle-slot skipping
    std::vector<uint32_t> h_active_attn_heads;
    std::vector<uint32_t> h_idle_attn_heads;
    DeviceBuf<uint32_t>   d_active_attn_heads;
    std::vector<std::pair<uint32_t, uint32_t>> active_x_d2h_ranges;
    std::vector<std::pair<uint32_t, uint32_t>> idle_x_d2h_ranges;
    std::vector<std::pair<uint32_t, uint32_t>> active_lin_d2h_ranges;
    std::vector<std::pair<uint32_t, uint32_t>> idle_lin_d2h_ranges;
    std::vector<std::pair<uint32_t, uint32_t>> active_lin_runs;
    std::vector<std::pair<uint32_t, uint32_t>> idle_lin_runs;
    std::vector<std::pair<uint32_t, uint32_t>> active_norm_runs;
    std::vector<std::pair<uint32_t, uint32_t>> idle_norm_runs;
    std::vector<std::pair<uint32_t, uint32_t>> active_rope_runs;
    std::vector<std::pair<uint32_t, uint32_t>> idle_rope_runs;
    std::vector<std::pair<uint32_t, uint32_t>> active_swi_runs;
    std::vector<std::pair<uint32_t, uint32_t>> idle_swi_runs;
    std::vector<std::pair<uint32_t, uint32_t>> active_attn_runs;
    std::vector<std::pair<uint32_t, uint32_t>> idle_attn_runs;

    // Device activation bus X[S_cap, max_seq_len, D] & lazily-allocated online decode scratch
    DeviceBuf<int32_t>  d_X;
    DeviceBuf<uint32_t> d_tok_ids;
    DeviceBuf<int32_t>  d_logits_row[2];
    DeviceBuf<int64_t>  d_blk_val;
    DeviceBuf<uint32_t> d_blk_id;
    DeviceBuf<uint32_t> d_win_id;
    DeviceBuf<uint32_t> d_decode_t;
    DeviceBuf<int64_t>  d_gemv_partial;
    DeviceBuf<uint32_t> d_gemv_arrive;
    DeviceBuf<int64_t>  d_attn_dec_scores;
    DeviceBuf<int64_t>  d_attn_dec_wmax;
    DeviceBuf<int64_t>  d_attn_dec_z;
    DeviceBuf<int64_t>  d_attn_dec_acc;
    PinnedBuf<uint32_t> h_pinned_win_id;
    PinnedBuf<uint32_t> h_pinned_decode_t;
    PinnedBuf<int32_t>  h_pinned_logits[2];

    size_t max_gemv_partials_req = 0;
    size_t max_lin_wave_slots = 0;
    size_t max_attn_wave_slots_req = 0;
    bool decode_bufs_ready = false;
    bool decode_long_attn_ready = false;

    // Lazily-captured zero-update CUDA Graph executables:
    //   short (t < 1024): single-kernel fused decode attention
    //   long  (t >= 1024): 3-kernel split-J decode attention
    cudaGraphExec_t decode_graph_short[2] = {nullptr, nullptr};
    cudaGraphExec_t decode_graph_long[2]  = {nullptr, nullptr};
    bool decode_graph_short_ready = false;
    bool decode_graph_short_tried = false;
    bool decode_graph_long_ready  = false;
    bool decode_graph_long_tried  = false;

    // Lazily-allocated double-buffered contiguous GPU & pinned host staging pools (allocated on first run_batch_witness)
    size_t stage_cap_bytes = STAGE_SLOT_CAP_BYTES;
    bool witness_staging_ready = false;
    DeviceBuf<uint8_t> d_stage[2];
    PinnedBuf<uint8_t> h_stage[2];

    // Lazily-allocated resident Acc_lin & compact Norm scratch
    DeviceBuf<int64_t>  d_acc_lin_cache;
    DeviceBuf<uint64_t> d_sg_ext_cache;
    DeviceBuf<uint64_t> d_ri_cache;

    void upload_large_pinned(const uint8_t* host_src, size_t total_bytes, DeviceBuf<uint8_t>& dst) {
        if (total_bytes == 0) {
            dst.free();
            return;
        }
        dst.alloc(total_bytes);
        if (total_bytes < (8ULL << 20)) {
            AZKP_CUDA_CHECK(cudaMemcpy(dst.ptr, host_src, total_bytes, cudaMemcpyHostToDevice));
            return;
        }
        const size_t chunk_cap = std::min<size_t>(total_bytes, 64ULL << 20);
        PinnedBuf<uint8_t> tmp_h[2];
        // Declared AFTER tmp_h so reverse-order RAII unwind ALWAYS syncs d2h_stream BEFORE cudaFreeHost!
        struct StreamSyncGuard {
            cudaStream_t s;
            ~StreamSyncGuard() noexcept {
                if (s != nullptr) {
                    (void)cudaStreamSynchronize(s);
                }
            }
        } d2h_sync_guard{d2h_stream};
        tmp_h[0].ensure(chunk_cap);
        tmp_h[1].ensure(chunk_cap);
        const size_t n_chunks = (total_bytes + chunk_cap - 1ULL) / chunk_cap;
        constexpr size_t kSubBytes = 2ULL << 20;
        for (size_t ch = 0; ch < n_chunks; ++ch) {
            const size_t slot = ch & 1ULL;
            const size_t off = ch * chunk_cap;
            const size_t len = std::min<size_t>(chunk_cap, total_bytes - off);
            if (ch >= 2ULL) {
                AZKP_CUDA_CHECK(cudaEventSynchronize(ev_d2h_done[slot]));
            }
            const size_t n_sub = (len + kSubBytes - 1ULL) / kSubBytes;
            uint8_t* dst_pinned = tmp_h[slot].ptr;
            const uint8_t* src_base = host_src + off;
            host_pool.parallel_for_capped(n_sub, 16U, [&](size_t b, size_t e) {
                const size_t byte_b = b * kSubBytes;
                const size_t byte_e = std::min<size_t>(len, e * kSubBytes);
                std::memcpy(dst_pinned + byte_b, src_base + byte_b, byte_e - byte_b);
            });
            AZKP_CUDA_CHECK(cudaMemcpyAsync(
                dst.ptr + off, dst_pinned, len, cudaMemcpyHostToDevice, d2h_stream));
            AZKP_CUDA_CHECK(cudaEventRecord(ev_d2h_done[slot], d2h_stream));
        }
        AZKP_CUDA_CHECK(cudaStreamSynchronize(d2h_stream));
        d2h_sync_guard.s = nullptr;
    }

    Impl(const StaticModelBundle& m, const TokenizerSpec& t, uint32_t max_seq)
        : model(m), tok(t), sched(CompiledSchedule::build(m)),
          max_seq_len(std::min<uint32_t>(max_seq, m.tier.T_max)) {
        if (max_seq_len < 2U) max_seq_len = 2U;
        if (!cuda_vm_available()) {
            throw std::runtime_error("No CUDA GPU device available");
        }

        AZKP_CUDA_CHECK(cudaStreamCreateWithFlags(&compute_stream, cudaStreamNonBlocking));
        AZKP_CUDA_CHECK(cudaStreamCreateWithFlags(&d2h_stream, cudaStreamNonBlocking));
        for (int i = 0; i < 2; ++i) {
            AZKP_CUDA_CHECK(cudaEventCreateWithFlags(&ev_comp_done[i], cudaEventDisableTiming));
            AZKP_CUDA_CHECK(cudaEventCreateWithFlags(&ev_d2h_done[i], cudaEventDisableTiming));
        }

        const auto& luts = PublicLuts::instance();
        h_silu_lut.resize(T_FN_SILU_SIZE);
        for (uint32_t i = 0; i < T_FN_SILU_SIZE; ++i) {
            h_silu_lut[i] = luts.lookup_silu(static_cast<int32_t>(i) - 65536);
        }
        h_exp18_lut.resize(T_FN_EXP18_SIZE);
        h_cos_lut.resize(T_FN_COS_SIZE);
        h_sin_lut.resize(T_FN_SIN_SIZE);
        for (uint32_t i = 0; i < 65536U; ++i) {
            h_exp18_lut[i] = luts.lookup_exp18(static_cast<int32_t>(i));
            h_cos_lut[i] = luts.lookup_cos(i);
            h_sin_lut[i] = luts.lookup_sin(i);
        }
        d_silu_lut.upload(h_silu_lut);
        d_exp18_lut.upload(h_exp18_lut);
        d_cos_lut.upload(h_cos_lut);
        d_sin_lut.upload(h_sin_lut);

        d_valid_vocab.upload(tok.valid_vocab);

        const auto w_sp = model.w_packed_span();
        upload_large_pinned(w_sp.data(), w_sp.size(), d_W_packed);
        d_dst_emb.upload(model.dst_emb);
        d_emb_base.upload(model.emb_base);
        d_lin_mm_offsets.upload(sched.lin_mm_offsets);
        d_lin_mm_src_x.upload(sched.lin_mm_src_x);
        d_lin_mm_wid.upload(sched.lin_mm_wid);
        d_dst_lin.upload(model.dst_lin);
        d_res_en.upload(model.res_en);
        d_src_res.upload(model.src_res);
        d_beta.upload(model.beta);
        d_norm_grp_offsets.upload(sched.norm_grp_offsets);
        d_norm_grp_slots.upload(sched.norm_grp_slots);
        d_is_real_norm.upload(model.is_real_norm);
        d_src_norm.upload(model.src_norm);
        d_dst_norm.upload(model.dst_norm);
        d_grp_id.upload(model.grp_id);
        d_valid_norm_col.upload(model.valid_norm_col);
        d_gamma.upload(model.gamma);
        d_eps_scaled.upload(model.eps_scaled);
        d_num_scale.upload(model.num_scale);
        d_src_rope.upload(model.src_rope);
        d_dst_rope.upload(model.dst_rope);
        d_rope_amp.upload(model.rope_amp);
        d_Omega.upload(model.Omega);
        d_src_gate.upload(model.src_gate);
        d_src_up.upload(model.src_up);
        d_dst_swiglu.upload(model.dst_swiglu);
        d_src_Q.upload(model.src_Q);
        d_src_K.upload(model.src_K);
        d_src_V.upload(model.src_V);
        d_dst_O.upload(model.dst_O);
        d_q_scale.upload(model.q_scale);
        d_W_swa.upload(model.W_swa);

        d_waves.resize(sched.waves.size());
        for (size_t w = 0; w < sched.waves.size(); ++w) {
            d_waves[w].emb_slots.upload(sched.waves[w].emb_slots);
            d_waves[w].lin_slots.upload(sched.waves[w].lin_slots);
            d_waves[w].norm_groups.upload(sched.waves[w].norm_groups);
            d_waves[w].rope_slots.upload(sched.waves[w].rope_slots);
            d_waves[w].swiglu_slots.upload(sched.waves[w].swiglu_slots);
            d_waves[w].attn_slots.upload(sched.waves[w].attn_slots);
            const uint32_t ns = static_cast<uint32_t>(sched.waves[w].lin_slots.size());
            active_lin_count += ns;
            if (model.tier.D == 128U && ns > 0U) {
                uint32_t max_kt = 0U;
                for (uint32_t u : sched.waves[w].lin_slots) {
                    const uint32_t kt_u = (sched.lin_mm_offsets[u + 1U] - sched.lin_mm_offsets[u]) * 8U;
                    if (kt_u > max_kt) max_kt = kt_u;
                }
                if (max_kt >= 2U) {
                    const uint32_t need = (528U + ns - 1U) / ns;
                    const uint32_t cap = std::min<uint32_t>(32U, max_kt / 2U);
                    const uint32_t sp = std::clamp<uint32_t>(need, 1U, std::max<uint32_t>(1U, cap));
                    d_waves[w].gemv_num_splits = sp;
                    if (sp > 1U) {
                        max_gemv_partials_req = std::max<size_t>(
                            max_gemv_partials_req, static_cast<size_t>(ns) * sp);
                        max_lin_wave_slots = std::max<size_t>(max_lin_wave_slots, ns);
                    }
                }
            }
            max_attn_wave_slots_req = std::max<size_t>(max_attn_wave_slots_req, sched.waves[w].attn_slots.size());
        }

        // Precompute active/idle partitions for fast idle-skipping (G8 idle complement buffers uploaded lazily)
        const uint32_t active_mm = static_cast<uint32_t>(sched.lin_mm_wid.size());
        idle_mm_count = (model.tier.I_mm > active_mm) ? (model.tier.I_mm - active_mm) : 0U;

        partition_active_idle_runs(model.active_drawer, 16U, active_x_d2h_ranges, idle_x_d2h_ranges);
        partition_active_idle_runs(model.is_real_lin, 16U, active_lin_d2h_ranges, idle_lin_d2h_ranges);
        partition_active_idle_runs(model.is_real_lin, 0U, active_lin_runs, idle_lin_runs);
        partition_active_idle_runs(model.is_real_norm, 0U, active_norm_runs, idle_norm_runs);
        partition_active_idle_runs(model.is_real_rope, 0U, active_rope_runs, idle_rope_runs);
        partition_active_idle_runs(model.is_real_swiglu, 0U, active_swi_runs, idle_swi_runs);
        partition_active_idle_runs(model.is_real_attn, 0U, active_attn_runs, idle_attn_runs);

        h_active_attn_heads.reserve(model.tier.B_attn);
        h_idle_attn_heads.reserve(model.tier.B_attn);
        for (uint32_t h = 0; h < model.tier.B_attn; ++h) {
            if (model.is_real_attn[h] == 1U) {
                h_active_attn_heads.push_back(h);
            } else {
                h_idle_attn_heads.push_back(h);
            }
        }
        idle_attn_count = static_cast<uint32_t>(h_idle_attn_heads.size());
        if (!h_active_attn_heads.empty()) {
            d_active_attn_heads.upload(h_active_attn_heads);
        }

        const size_t x_elems = static_cast<size_t>(model.tier.S_cap) * max_seq_len * model.tier.D;
        d_X.alloc(x_elems);
        d_X.zero();
        d_tok_ids.alloc(max_seq_len);

        // Witness staging/caches and decode scratch/graphs are allocated lazily on first use,
        // saving ~0.5..4.3 GiB VRAM for pure serve workloads and avoiding unused graph captures!
        stage_cap_bytes = (model.tier.D == 128U) ? STAGE_SLOT_CAP_BYTES : (16ULL << 20);
    }

    ~Impl() {
        if (compute_stream) cudaStreamSynchronize(compute_stream);
        if (d2h_stream) cudaStreamSynchronize(d2h_stream);
        for (int i = 0; i < 2; ++i) {
            if (decode_graph_short[i]) cudaGraphExecDestroy(decode_graph_short[i]);
            if (decode_graph_long[i]) cudaGraphExecDestroy(decode_graph_long[i]);
            if (ev_comp_done[i]) cudaEventDestroy(ev_comp_done[i]);
            if (ev_d2h_done[i]) cudaEventDestroy(ev_d2h_done[i]);
        }
        if (compute_stream) cudaStreamDestroy(compute_stream);
        if (d2h_stream) cudaStreamDestroy(d2h_stream);
    }

    void ensure_decode_buffers(bool need_long_attn, bool need_logits_host) {
        if (!decode_bufs_ready) {
            d_logits_row[0].alloc(tok.V_pad);
            d_logits_row[1].alloc(tok.V_pad);
            d_blk_val.alloc(tok.B_V);
            d_blk_id.alloc(tok.B_V);
            d_win_id.alloc(1);
            d_decode_t.alloc(1);
            d_decode_t.zero();
            if (max_gemv_partials_req > 0) {
                d_gemv_partial.alloc(max_gemv_partials_req * 128ULL);
                d_gemv_arrive.alloc(max_lin_wave_slots);
                d_gemv_arrive.zero();
            }
            h_pinned_win_id.ensure(1);
            h_pinned_decode_t.ensure(1);
            decode_bufs_ready = true;
        }
        if (need_logits_host) {
            h_pinned_logits[0].ensure(tok.V_pad);
            h_pinned_logits[1].ensure(tok.V_pad);
        }
        if (need_long_attn && !decode_long_attn_ready &&
            model.tier.D == 128U && max_attn_wave_slots_req > 0) {
            d_attn_dec_scores.alloc(max_attn_wave_slots_req * max_seq_len);
            d_attn_dec_wmax.alloc(max_attn_wave_slots_req * DECODE_ATTN_SPLIT_J);
            d_attn_dec_z.alloc(max_attn_wave_slots_req * DECODE_ATTN_SPLIT_J);
            d_attn_dec_acc.alloc(max_attn_wave_slots_req * DECODE_ATTN_SPLIT_J * 128ULL);
            decode_long_attn_ready = true;
        }
    }

    void ensure_witness_staging() {
        if (!witness_staging_ready) {
            d_stage[0].ensure(stage_cap_bytes);
            d_stage[1].ensure(stage_cap_bytes);
            h_stage[0].ensure(stage_cap_bytes);
            h_stage[1].ensure(stage_cap_bytes);
            d_sg_ext_cache.ensure(static_cast<size_t>(model.tier.G_norm + NORM_GRP_SINK_BUCKETS) * max_seq_len);
            d_ri_cache.ensure(static_cast<size_t>(model.tier.G_norm) * max_seq_len);
            witness_staging_ready = true;
        }
    }

    void capture_decode_graphs(bool long_attn) {
        cudaGraphExec_t* dst_exec = long_attn ? decode_graph_long : decode_graph_short;
        bool& ready_flag = long_attn ? decode_graph_long_ready : decode_graph_short_ready;
        bool& tried_flag = long_attn ? decode_graph_long_tried : decode_graph_short_tried;
        tried_flag = true;
        const uint32_t D = model.tier.D;
        const uint32_t s_logit_base = model.tier.S_cap - tok.B_V;
        AZKP_CUDA_CHECK(cudaStreamSynchronize(compute_stream));
        for (int slot = 0; slot < 2; ++slot) {
            cudaGraph_t graph = nullptr;
            const cudaError_t beg = cudaStreamBeginCapture(compute_stream, cudaStreamCaptureModeThreadLocal);
            if (beg != cudaSuccess) {
                for (int j = 0; j < slot; ++j) {
                    if (dst_exec[j]) {
                        cudaGraphExecDestroy(dst_exec[j]);
                        dst_exec[j] = nullptr;
                    }
                }
                ready_flag = false;
                return;
            }
            run_waves_range(
                0U, 1U, max_seq_len, CudaLinearKernelMode::PTX_IMMA_3X3,
                nullptr, nullptr, d_decode_t.ptr, long_attn);
            kernel_gather_logits_and_block_argmax<<<tok.B_V, D, 0, compute_stream>>>(
                d_X.ptr, d_valid_vocab.ptr, s_logit_base, tok.B_V, 0U,
                max_seq_len, D, tok.V_pad,
                d_logits_row[slot].ptr, d_blk_val.ptr, d_blk_id.ptr, d_decode_t.ptr);
            kernel_reduce_block_argmax<<<1, 256, 0, compute_stream>>>(
                d_blk_val.ptr, d_blk_id.ptr, tok.B_V, tok.V_pad,
                d_win_id.ptr, d_tok_ids.ptr, 0U, max_seq_len, d_decode_t.ptr);
            const cudaError_t end = cudaStreamEndCapture(compute_stream, &graph);
            if (end != cudaSuccess || graph == nullptr) {
                if (graph) cudaGraphDestroy(graph);
                for (int j = 0; j < slot; ++j) {
                    if (dst_exec[j]) {
                        cudaGraphExecDestroy(dst_exec[j]);
                        dst_exec[j] = nullptr;
                    }
                }
                ready_flag = false;
                return;
            }
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12000)
            const cudaError_t inst = cudaGraphInstantiate(&dst_exec[slot], graph, 0ULL);
#else
            const cudaError_t inst = cudaGraphInstantiate(&dst_exec[slot], graph, nullptr, nullptr, 0ULL);
#endif
            cudaGraphDestroy(graph);
            if (inst != cudaSuccess) {
                for (int j = 0; j <= slot; ++j) {
                    if (dst_exec[j]) {
                        cudaGraphExecDestroy(dst_exec[j]);
                        dst_exec[j] = nullptr;
                    }
                }
                ready_flag = false;
                return;
            }
        }
        ready_flag = true;
    }

    void ensure_stage(size_t bytes_per_slot) {
        const size_t aligned = align_up_256(bytes_per_slot);
        if (aligned == 0) return;
        if (aligned > d_stage[0].count || aligned > h_stage[0].count) {
            AZKP_CUDA_CHECK(cudaStreamSynchronize(compute_stream));
            AZKP_CUDA_CHECK(cudaStreamSynchronize(d2h_stream));
            d_stage[0].ensure(aligned);
            d_stage[1].ensure(aligned);
            h_stage[0].ensure(aligned);
            h_stage[1].ensure(aligned);
        }
    }

    // Stream one or more contiguous device byte ranges [off, off + len) to matching host offsets using
    // double-buffered pinned staging + non-temporal AVX-512 stores (0 RFO reads, saturates PCIe Gen5 x16!).
    void download_ranges_pinned(
        const void* dev_base,
        void* host_base,
        const std::vector<std::pair<size_t, size_t>>& byte_ranges,
        cudaEvent_t wait_ev = nullptr) {
        size_t total_bytes = 0;
        for (const auto& r : byte_ranges) {
            total_bytes += r.second;
        }
        if (total_bytes == 0) return;

        const size_t target_chunk = (total_bytes <= (256ULL << 20)) ? (32ULL << 20) : (64ULL << 20);
        const size_t max_chunk = std::min<size_t>(stage_cap_bytes, target_chunk);
        const size_t chunk_cap = std::min<size_t>(total_bytes, max_chunk);
        if (chunk_cap > h_stage[0].count) {
            AZKP_CUDA_CHECK(cudaStreamSynchronize(d2h_stream));
            h_stage[0].ensure(chunk_cap);
            h_stage[1].ensure(chunk_cap);
        }
        if (wait_ev != nullptr) {
            AZKP_CUDA_CHECK(cudaStreamWaitEvent(d2h_stream, wait_ev, 0));
        }

        const auto* d_bytes = static_cast<const uint8_t*>(dev_base);
        auto* h_bytes = static_cast<uint8_t*>(host_base);

        std::vector<std::pair<size_t, size_t>> chunks;
        chunks.reserve(byte_ranges.size() + total_bytes / std::max<size_t>(chunk_cap, 1ULL) + 1ULL);
        for (const auto& r : byte_ranges) {
            size_t pos = r.first;
            size_t rem = r.second;
            while (rem > 0) {
                const size_t step = std::min<size_t>(rem, chunk_cap);
                chunks.emplace_back(pos, step);
                pos += step;
                rem -= step;
            }
        }
        if (chunks.empty()) return;

        if (total_bytes < (4ULL << 20) && chunks.size() == 1ULL) {
            const size_t off = chunks[0].first;
            const size_t len = chunks[0].second;
            AZKP_CUDA_CHECK(cudaMemcpyAsync(
                h_stage[0].ptr, d_bytes + off, len, cudaMemcpyDeviceToHost, d2h_stream));
            AZKP_CUDA_CHECK(cudaStreamSynchronize(d2h_stream));
            nt_copy_bytes(h_bytes + off, h_stage[0].ptr, len);
            nt_sfence();
            return;
        }

        const size_t n_chunks = chunks.size();
        constexpr size_t kTaskBytes = 2ULL << 20;
        struct alignas(64) PcieChunkSync {
            std::atomic<uint32_t> next_task{0U};
            std::atomic<uint32_t> tasks_done{0U};
            uint32_t n_tasks = 0U;
        };
        auto cstates = std::make_unique<PcieChunkSync[]>(n_chunks);
        for (size_t ch = 0; ch < n_chunks; ++ch) {
            const size_t len = chunks[ch].second;
            cstates[ch].n_tasks = static_cast<uint32_t>((len + kTaskBytes - 1ULL) / kTaskBytes);
        }
        alignas(64) std::atomic<size_t> ready_chunk{0};

        host_pool.run_indexed(24U, [&](uint32_t tid, uint32_t /*active*/) {
            auto drain_chunk_tasks = [&](size_t ch) {
                const size_t off = chunks[ch].first;
                const size_t len = chunks[ch].second;
                const uint32_t nt = cstates[ch].n_tasks;
                const uint8_t* src_base = h_stage[ch & 1ULL].ptr;
                uint8_t* dst_base = h_bytes + off;
                bool did_any = false;
                while (true) {
                    const uint32_t tk = cstates[ch].next_task.fetch_add(1U, std::memory_order_relaxed);
                    if (tk >= nt) break;
                    did_any = true;
                    const size_t o0 = static_cast<size_t>(tk) * kTaskBytes;
                    const size_t o1 = std::min<size_t>(len, o0 + kTaskBytes);
                    nt_copy_bytes(dst_base + o0, src_base + o0, o1 - o0);
                    cstates[ch].tasks_done.fetch_add(1U, std::memory_order_release);
                }
                if (did_any) nt_sfence();
            };

            if (tid == 0U) {
                try {
                    for (size_t ch = 0; ch < n_chunks; ++ch) {
                        const size_t off = chunks[ch].first;
                        const size_t len = chunks[ch].second;
                        const size_t slot = ch & 1ULL;
                        AZKP_CUDA_CHECK(cudaMemcpyAsync(
                            h_stage[slot].ptr, d_bytes + off, len, cudaMemcpyDeviceToHost, d2h_stream));
                        AZKP_CUDA_CHECK(cudaEventRecord(ev_d2h_done[slot], d2h_stream));
                        if (ch > 0) {
                            const size_t prev = ch - 1ULL;
                            AZKP_CUDA_CHECK(cudaEventSynchronize(ev_d2h_done[prev & 1ULL]));
                            ready_chunk.store(ch, std::memory_order_release);
                            drain_chunk_tasks(prev);
                            const uint32_t nt = cstates[prev].n_tasks;
                            while (cstates[prev].tasks_done.load(std::memory_order_acquire) < nt) {
#if defined(__SSE2__)
                                _mm_pause();
#endif
                            }
                        }
                    }
                    const size_t last = n_chunks - 1ULL;
                    AZKP_CUDA_CHECK(cudaEventSynchronize(ev_d2h_done[last & 1ULL]));
                    ready_chunk.store(n_chunks, std::memory_order_release);
                    drain_chunk_tasks(last);
                    const uint32_t nt = cstates[last].n_tasks;
                    while (cstates[last].tasks_done.load(std::memory_order_acquire) < nt) {
#if defined(__SSE2__)
                        _mm_pause();
#endif
                    }
                    ready_chunk.store(n_chunks + 1ULL, std::memory_order_release);
                } catch (...) {
                    ready_chunk.store(n_chunks + 1ULL, std::memory_order_release);
                    throw;
                }
            } else {
                size_t cur_ch = 0;
                while (true) {
                    const size_t rc = ready_chunk.load(std::memory_order_acquire);
                    if (rc > n_chunks) break;
                    if (cur_ch < rc) {
                        cur_ch = rc - 1ULL;
                        drain_chunk_tasks(cur_ch);
                        ++cur_ch;
                    } else {
#if defined(__SSE2__)
                        _mm_pause();
#endif
                    }
                }
            }
        });
    }

    // Stream a large contiguous device array to host vector using double-buffered pinned staging.
    void download_large_pinned(
        const void* dev_src,
        void* host_dst,
        size_t total_bytes,
        cudaEvent_t wait_ev = nullptr) {
        if (total_bytes == 0) return;
        const std::vector<std::pair<size_t, size_t>> single_range{{0ULL, total_bytes}};
        download_ranges_pinned(dev_src, host_dst, single_range, wait_ev);
    }

    void launch_linear_wave(
        const uint32_t* slots_ptr,
        uint32_t num_slots,
        const uint32_t* mm_offsets_ptr,
        const uint32_t* mm_src_x_ptr,
        const uint32_t* mm_wid_ptr,
        const uint32_t* dst_lin_ptr,
        const uint32_t* res_en_ptr,
        const uint32_t* src_res_ptr,
        const int32_t*  beta_ptr,
        uint32_t t_start,
        uint32_t t_count,
        uint32_t stride_T,
        CudaLinearKernelMode mode,
        unsigned int* idle_sink_opt,
        int64_t* acc_out_opt,
        uint32_t acc_index_by_u,
        const uint32_t* d_t_ptr = nullptr,
        uint32_t gemv_splits_override = 1U) {
        const uint32_t D = model.tier.D;
        const uint32_t col_tiles = (D == 128U) ? 8U : 1U;

        // Decode fast path (t_count == 1, non-witness): 3-stage cp.async uint4 Split-K GEMV with fused epilogue
        if (t_count == 1U && idle_sink_opt == nullptr && acc_out_opt == nullptr) {
            if (D == 128U) {
                uint32_t num_splits = std::max<uint32_t>(1U, gemv_splits_override);
                if (num_splits > 1U &&
                    (d_gemv_partial.count < static_cast<size_t>(num_slots) * num_splits * 128ULL ||
                     d_gemv_arrive.count < static_cast<size_t>(num_slots))) {
                    num_splits = 1U;
                }
                dim3 grid(num_slots, num_splits);
                kernel_wave_linear_gemv_u4_128<<<grid, 128, 0, compute_stream>>>(
                    slots_ptr, num_slots, mm_offsets_ptr, mm_src_x_ptr, mm_wid_ptr,
                    dst_lin_ptr, res_en_ptr, src_res_ptr, beta_ptr, d_W_packed.ptr,
                    t_start, stride_T, d_X.ptr,
                    (num_splits > 1U) ? d_gemv_partial.ptr : nullptr,
                    (num_splits > 1U) ? d_gemv_arrive.ptr : nullptr,
                    d_t_ptr);
            } else {
                kernel_wave_linear_gemv_vec<16U><<<num_slots, 64, 0, compute_stream>>>(
                    slots_ptr, num_slots, mm_offsets_ptr, mm_src_x_ptr, mm_wid_ptr,
                    dst_lin_ptr, res_en_ptr, src_res_ptr, beta_ptr, d_W_packed.ptr,
                    t_start, stride_T, d_X.ptr, d_t_ptr);
            }
            AZKP_CUDA_CHECK(cudaGetLastError());
            return;
        }

        if (mode == CudaLinearKernelMode::PTX_IMMA_3X3) {
            if (t_count > 64U) {
                if (D == 128U) {
                    dim3 grid(num_slots * 4U, (t_count + 127U) / 128U);
                    kernel_wave_linear_imma_batch<128U, 8U, 2U><<<grid, 512, 0, compute_stream>>>(
                        slots_ptr, num_slots, mm_offsets_ptr, mm_src_x_ptr, mm_wid_ptr,
                        dst_lin_ptr, res_en_ptr, src_res_ptr, beta_ptr, d_W_packed.ptr,
                        t_start, t_count, stride_T, d_X.ptr, idle_sink_opt, acc_out_opt, acc_index_by_u);
                } else {
                    dim3 grid(num_slots, (t_count + 127U) / 128U);
                    kernel_wave_linear_imma_batch<16U, 8U, 1U><<<grid, 256, 0, compute_stream>>>(
                        slots_ptr, num_slots, mm_offsets_ptr, mm_src_x_ptr, mm_wid_ptr,
                        dst_lin_ptr, res_en_ptr, src_res_ptr, beta_ptr, d_W_packed.ptr,
                        t_start, t_count, stride_T, d_X.ptr, idle_sink_opt, acc_out_opt, acc_index_by_u);
                }
            } else if (t_count > 16U) {
                if (D == 128U) {
                    dim3 grid(num_slots * 4U, (t_count + 63U) / 64U);
                    kernel_wave_linear_imma_batch<128U, 4U, 2U><<<grid, 256, 0, compute_stream>>>(
                        slots_ptr, num_slots, mm_offsets_ptr, mm_src_x_ptr, mm_wid_ptr,
                        dst_lin_ptr, res_en_ptr, src_res_ptr, beta_ptr, d_W_packed.ptr,
                        t_start, t_count, stride_T, d_X.ptr, idle_sink_opt, acc_out_opt, acc_index_by_u);
                } else {
                    dim3 grid(num_slots, (t_count + 63U) / 64U);
                    kernel_wave_linear_imma_batch<16U, 4U, 1U><<<grid, 128, 0, compute_stream>>>(
                        slots_ptr, num_slots, mm_offsets_ptr, mm_src_x_ptr, mm_wid_ptr,
                        dst_lin_ptr, res_en_ptr, src_res_ptr, beta_ptr, d_W_packed.ptr,
                        t_start, t_count, stride_T, d_X.ptr, idle_sink_opt, acc_out_opt, acc_index_by_u);
                }
            } else {
                dim3 grid(num_slots * col_tiles, (t_count + 15U) / 16U);
                if (D == 128U) {
                    kernel_wave_linear_imma_m16<128U><<<grid, 128, 0, compute_stream>>>(
                        slots_ptr, num_slots, mm_offsets_ptr, mm_src_x_ptr, mm_wid_ptr,
                        dst_lin_ptr, res_en_ptr, src_res_ptr, beta_ptr, d_W_packed.ptr,
                        t_start, t_count, stride_T, d_X.ptr, idle_sink_opt, acc_out_opt, acc_index_by_u);
                } else {
                    kernel_wave_linear_imma_m16<16U><<<grid, 128, 0, compute_stream>>>(
                        slots_ptr, num_slots, mm_offsets_ptr, mm_src_x_ptr, mm_wid_ptr,
                        dst_lin_ptr, res_en_ptr, src_res_ptr, beta_ptr, d_W_packed.ptr,
                        t_start, t_count, stride_T, d_X.ptr, idle_sink_opt, acc_out_opt, acc_index_by_u);
                }
            }
        } else {
            dim3 grid(num_slots * col_tiles, (t_count + 31U) / 32U);
            if (D == 128U) {
                kernel_wave_linear_scalar_tiled<128U><<<grid, 128, 0, compute_stream>>>(
                    slots_ptr, num_slots, mm_offsets_ptr, mm_src_x_ptr, mm_wid_ptr,
                    dst_lin_ptr, res_en_ptr, src_res_ptr, beta_ptr, d_W_packed.ptr,
                    t_start, t_count, stride_T, d_X.ptr, idle_sink_opt, acc_out_opt, acc_index_by_u);
            } else {
                kernel_wave_linear_scalar_tiled<16U><<<grid, 128, 0, compute_stream>>>(
                    slots_ptr, num_slots, mm_offsets_ptr, mm_src_x_ptr, mm_wid_ptr,
                    dst_lin_ptr, res_en_ptr, src_res_ptr, beta_ptr, d_W_packed.ptr,
                    t_start, t_count, stride_T, d_X.ptr, idle_sink_opt, acc_out_opt, acc_index_by_u);
            }
        }
        AZKP_CUDA_CHECK(cudaGetLastError());
    }

    void run_waves_range(
        uint32_t t_start,
        uint32_t t_count,
        uint32_t stride_T,
        CudaLinearKernelMode mode,
        int64_t* resident_acc_lin_opt = nullptr,
        UninitVector<int64_t>* host_stream_acc_lin_opt = nullptr,
        const uint32_t* d_t_ptr = nullptr,
        bool decode_use_split_attn = false) {
        const uint32_t D = model.tier.D;
        const size_t slot_acc_bytes = static_cast<size_t>(stride_T) * D * sizeof(int64_t);
        uint32_t stream_s_batch = 0U;
        if (host_stream_acc_lin_opt != nullptr) {
            stream_s_batch = static_cast<uint32_t>(std::max<size_t>(1ULL, stage_cap_bytes / std::max<size_t>(slot_acc_bytes, 1ULL)));
            ensure_stage(static_cast<size_t>(stream_s_batch) * slot_acc_bytes);
        }

        int stream_prev_slot = -1;
        size_t stream_prev_w = 0;
        uint32_t stream_prev_off = 0U, stream_prev_cnt = 0U;
        int stream_cur_slot = 0;

        auto drain_prev_acc = [&]() {
            if (stream_prev_slot < 0) return;
            AZKP_CUDA_CHECK(cudaEventSynchronize(ev_d2h_done[stream_prev_slot]));
            const auto& h_slots = sched.waves[stream_prev_w].lin_slots;
            const auto* src_base = reinterpret_cast<const int64_t*>(h_stage[stream_prev_slot].ptr);
            const size_t row_elems = static_cast<size_t>(stride_T) * D;
            int64_t* dst_acc = host_stream_acc_lin_opt->data();
            const uint32_t off0 = stream_prev_off;
            host_pool.parallel_for(stream_prev_cnt, [&](size_t b, size_t e) {
                for (size_t sl = b; sl < e; ++sl) {
                    const uint32_t u = h_slots[off0 + sl];
                    nt_copy_bytes(
                        dst_acc + static_cast<size_t>(u) * row_elems,
                        src_base + sl * row_elems,
                        row_elems * sizeof(int64_t));
                }
                nt_sfence();
            });
            stream_prev_slot = -1;
        };

        for (size_t w = 0; w < d_waves.size(); ++w) {
            const auto& dw = d_waves[w];
            if (dw.emb_slots.count > 0) {
                dim3 grid(t_count, static_cast<uint32_t>(dw.emb_slots.count));
                kernel_wave_embed<<<grid, D, 0, compute_stream>>>(
                    dw.emb_slots.ptr, static_cast<uint32_t>(dw.emb_slots.count),
                    d_dst_emb.ptr, d_emb_base.ptr, d_W_packed.ptr, d_tok_ids.ptr,
                    t_start, t_count, stride_T, D, d_X.ptr, d_t_ptr);
                AZKP_CUDA_CHECK(cudaGetLastError());
            }
            if (dw.lin_slots.count > 0) {
                if (host_stream_acc_lin_opt != nullptr) {
                    const uint32_t total_s = static_cast<uint32_t>(dw.lin_slots.count);
                    for (uint32_t s_off = 0U; s_off < total_s; s_off += stream_s_batch) {
                        const uint32_t s_cnt = std::min<uint32_t>(stream_s_batch, total_s - s_off);
                        if (stream_prev_slot == stream_cur_slot) {
                            drain_prev_acc();
                        }
                        AZKP_CUDA_CHECK(cudaStreamWaitEvent(compute_stream, ev_d2h_done[stream_cur_slot], 0));
                        launch_linear_wave(
                            dw.lin_slots.ptr + s_off, s_cnt,
                            d_lin_mm_offsets.ptr, d_lin_mm_src_x.ptr, d_lin_mm_wid.ptr,
                            d_dst_lin.ptr, d_res_en.ptr, d_src_res.ptr, d_beta.ptr,
                            t_start, t_count, stride_T, mode, nullptr,
                            reinterpret_cast<int64_t*>(d_stage[stream_cur_slot].ptr), /*acc_index_by_u=*/0U, d_t_ptr);
                        AZKP_CUDA_CHECK(cudaEventRecord(ev_comp_done[stream_cur_slot], compute_stream));
                        AZKP_CUDA_CHECK(cudaStreamWaitEvent(d2h_stream, ev_comp_done[stream_cur_slot], 0));
                        AZKP_CUDA_CHECK(cudaMemcpyAsync(
                            h_stage[stream_cur_slot].ptr,
                            d_stage[stream_cur_slot].ptr,
                            static_cast<size_t>(s_cnt) * slot_acc_bytes,
                            cudaMemcpyDeviceToHost,
                            d2h_stream));
                        AZKP_CUDA_CHECK(cudaEventRecord(ev_d2h_done[stream_cur_slot], d2h_stream));

                        drain_prev_acc();
                        stream_prev_slot = stream_cur_slot;
                        stream_prev_w = w;
                        stream_prev_off = s_off;
                        stream_prev_cnt = s_cnt;
                        stream_cur_slot ^= 1;
                    }
                } else {
                    launch_linear_wave(
                        dw.lin_slots.ptr, static_cast<uint32_t>(dw.lin_slots.count),
                        d_lin_mm_offsets.ptr, d_lin_mm_src_x.ptr, d_lin_mm_wid.ptr,
                        d_dst_lin.ptr, d_res_en.ptr, d_src_res.ptr, d_beta.ptr,
                        t_start, t_count, stride_T, mode, nullptr,
                        resident_acc_lin_opt, /*acc_index_by_u=*/1U, d_t_ptr,
                        dw.gemv_num_splits);
                }
            }
            if (dw.norm_groups.count > 0) {
                dim3 grid(t_count, static_cast<uint32_t>(dw.norm_groups.count));
                kernel_wave_rmsnorm<<<grid, D, 0, compute_stream>>>(
                    dw.norm_groups.ptr, static_cast<uint32_t>(dw.norm_groups.count),
                    d_norm_grp_offsets.ptr, d_norm_grp_slots.ptr,
                    d_src_norm.ptr, d_dst_norm.ptr, d_valid_norm_col.ptr, d_gamma.ptr,
                    d_eps_scaled.ptr, d_num_scale.ptr,
                    t_start, t_count, stride_T, D, d_X.ptr, d_t_ptr);
                AZKP_CUDA_CHECK(cudaGetLastError());
            }
            if (dw.rope_slots.count > 0) {
                dim3 grid(t_count, static_cast<uint32_t>(dw.rope_slots.count));
                kernel_wave_rope<<<grid, D / 2U, 0, compute_stream>>>(
                    dw.rope_slots.ptr, static_cast<uint32_t>(dw.rope_slots.count),
                    d_src_rope.ptr, d_dst_rope.ptr, d_rope_amp.ptr, d_Omega.ptr,
                    d_cos_lut.ptr, d_sin_lut.ptr,
                    t_start, t_count, stride_T, D, d_X.ptr, d_t_ptr);
                AZKP_CUDA_CHECK(cudaGetLastError());
            }
            if (dw.swiglu_slots.count > 0) {
                dim3 grid(t_count, static_cast<uint32_t>(dw.swiglu_slots.count));
                kernel_wave_swiglu<<<grid, D, 0, compute_stream>>>(
                    dw.swiglu_slots.ptr, static_cast<uint32_t>(dw.swiglu_slots.count),
                    d_src_gate.ptr, d_src_up.ptr, d_dst_swiglu.ptr, d_silu_lut.ptr,
                    t_start, t_count, stride_T, D, d_X.ptr, d_t_ptr);
                AZKP_CUDA_CHECK(cudaGetLastError());
            }
            if (dw.attn_slots.count > 0) {
                const uint32_t na = static_cast<uint32_t>(dw.attn_slots.count);
                if (decode_use_split_attn && t_count == 1U && D == 128U &&
                    d_attn_dec_scores.count >= static_cast<size_t>(na) * stride_T) {
                    dim3 g_split(DECODE_ATTN_SPLIT_J, na);
                    kernel_wave_attn_decode_p1_128<<<g_split, 128, 0, compute_stream>>>(
                        dw.attn_slots.ptr, na, d_src_Q.ptr, d_src_K.ptr, d_q_scale.ptr, d_W_swa.ptr,
                        t_start, stride_T, d_X.ptr, d_attn_dec_scores.ptr, d_attn_dec_wmax.ptr, d_t_ptr);
                    kernel_wave_attn_decode_p2_128<<<g_split, 128, 0, compute_stream>>>(
                        dw.attn_slots.ptr, na, d_src_V.ptr, d_W_swa.ptr, d_exp18_lut.ptr,
                        t_start, stride_T, d_X.ptr, d_attn_dec_scores.ptr, d_attn_dec_wmax.ptr,
                        d_attn_dec_z.ptr, d_attn_dec_acc.ptr, d_t_ptr);
                    kernel_wave_attn_decode_reduce_128<<<dim3(1U, na), 128, 0, compute_stream>>>(
                        dw.attn_slots.ptr, na, d_dst_O.ptr, t_start, stride_T,
                        d_attn_dec_z.ptr, d_attn_dec_acc.ptr, d_X.ptr, d_t_ptr);
                } else {
                    dim3 grid(t_count, na);
                    if (D == 128U) {
                        kernel_wave_attn_fast<128U><<<grid, 256, 0, compute_stream>>>(
                            dw.attn_slots.ptr, na,
                            d_src_Q.ptr, d_src_K.ptr, d_src_V.ptr, d_dst_O.ptr,
                            d_q_scale.ptr, d_W_swa.ptr, d_exp18_lut.ptr,
                            t_start, t_count, stride_T, d_X.ptr, d_t_ptr);
                    } else {
                        kernel_wave_attn_fast<16U><<<grid, 128, 0, compute_stream>>>(
                            dw.attn_slots.ptr, na,
                            d_src_Q.ptr, d_src_K.ptr, d_src_V.ptr, d_dst_O.ptr,
                            d_q_scale.ptr, d_W_swa.ptr, d_exp18_lut.ptr,
                            t_start, t_count, stride_T, d_X.ptr, d_t_ptr);
                    }
                }
                AZKP_CUDA_CHECK(cudaGetLastError());
            }
        }
        drain_prev_acc();
    }

    void ensure_idle_complement_buffers() {
        if (idle_complement_ready) return;
        if (idle_mm_count > 0U) {
            const uint32_t fanin_chunk = 16U;
            idle_lin_slots_count = (idle_mm_count + fanin_chunk - 1U) / fanin_chunk;
            std::vector<uint32_t> h_slots(idle_lin_slots_count);
            std::vector<uint32_t> h_off(idle_lin_slots_count + 1U, 0U);
            const uint32_t sx_span = std::min<uint32_t>(fanin_chunk, model.tier.S_cap);
            std::vector<uint32_t> h_sx(idle_mm_count);
            for (uint32_t k_sx = 0U; k_sx < idle_mm_count; ++k_sx) {
                h_sx[k_sx] = k_sx % sx_span;
            }
            std::vector<uint32_t> h_wid(idle_mm_count);
            std::vector<uint32_t> h_dst(idle_lin_slots_count, 0U);
            std::vector<uint32_t> h_ren(idle_lin_slots_count, 0U);
            std::vector<uint32_t> h_sres(idle_lin_slots_count, 0U);
            std::vector<int32_t>  h_beta(static_cast<size_t>(idle_lin_slots_count) * model.tier.D, 0);
            for (uint32_t s = 0; s < idle_lin_slots_count; ++s) {
                h_slots[s] = s;
                h_off[s + 1U] = std::min<uint32_t>((s + 1U) * fanin_chunk, idle_mm_count);
            }
            uint32_t k = 0U;
            for (uint32_t i = 0; i < model.tier.I_mm && k < idle_mm_count; ++i) {
                if (model.is_real_mm[i] == 0U) {
                    h_wid[k++] = i % model.tier.R_cap;
                }
            }
            d_idle_lin_slots.upload(h_slots);
            d_idle_mm_offsets.upload(h_off);
            d_idle_mm_src_x.upload(h_sx);
            d_idle_mm_wid.upload(h_wid);
            d_idle_dst_lin.upload(h_dst);
            d_idle_res_en.upload(h_ren);
            d_idle_src_res.upload(h_sres);
            d_idle_beta.upload(h_beta);
        }
        if (idle_mm_count > 0U || idle_attn_count > 0U) {
            d_idle_sink.alloc(static_cast<size_t>(IDLE_SINK_BUCKETS) * model.tier.D);
            d_idle_sink.zero();
        }
        idle_complement_ready = true;
    }

    // Complementary constant-work idle execution so total forward work == exact container capacity (G8 closure)
    void run_idle_complement(uint32_t T, CudaLinearKernelMode mode, bool pad_stream_d2h_for_g8 = false) {
        ensure_idle_complement_buffers();
        const uint32_t D = model.tier.D;
        if (idle_lin_slots_count > 0U) {
            const uint32_t idle_wave_slots = (D == 128U) ? 256U : 128U;
            for (uint32_t s_off = 0U; s_off < idle_lin_slots_count; s_off += idle_wave_slots) {
                const uint32_t s_cnt = std::min<uint32_t>(idle_wave_slots, idle_lin_slots_count - s_off);
                launch_linear_wave(
                    d_idle_lin_slots.ptr + s_off, s_cnt,
                    d_idle_mm_offsets.ptr, d_idle_mm_src_x.ptr, d_idle_mm_wid.ptr,
                    d_idle_dst_lin.ptr, d_idle_res_en.ptr, d_idle_src_res.ptr, d_idle_beta.ptr,
                    0U, T, T, mode, d_idle_sink.ptr, nullptr, 0U);
            }
        }
        if (idle_attn_count > 0U) {
            dim3 grid(T, idle_attn_count);
            if (D == 128U) {
                kernel_idle_attn_complement_fast<128U><<<grid, 256, 0, compute_stream>>>(
                    idle_attn_count, T, d_exp18_lut.ptr, d_X.ptr, d_idle_sink.ptr);
            } else {
                kernel_idle_attn_complement_fast<16U><<<grid, 128, 0, compute_stream>>>(
                    idle_attn_count, T, d_exp18_lut.ptr, d_X.ptr, d_idle_sink.ptr);
            }
            AZKP_CUDA_CHECK(cudaGetLastError());
        }
        // In Case 2 streaming Acc_lin mode, equalize total PCIe D2H volume to N_lin * T * D * 8
        if (pad_stream_d2h_for_g8 && model.tier.N_lin > active_lin_count) {
            const size_t idle_acc_bytes =
                static_cast<size_t>(model.tier.N_lin - active_lin_count) * T * D * sizeof(int64_t);
            const size_t chunk = std::min<size_t>(idle_acc_bytes, stage_cap_bytes);
            ensure_stage(chunk);
            size_t rem = idle_acc_bytes;
            while (rem > 0) {
                const size_t step = std::min<size_t>(rem, chunk);
                AZKP_CUDA_CHECK(cudaMemcpyAsync(
                    h_stage[0].ptr, d_stage[0].ptr, step, cudaMemcpyDeviceToHost, d2h_stream));
                rem -= step;
            }
            AZKP_CUDA_CHECK(cudaEventRecord(ev_d2h_done[0], d2h_stream));
        }
    }
};

CudaVmEngine::CudaVmEngine(const StaticModelBundle& model, const TokenizerSpec& tok, uint32_t max_seq_len)
    : impl_(std::make_unique<Impl>(model, tok, max_seq_len)) {}

CudaVmEngine::~CudaVmEngine() = default;

GenerationResult CudaVmEngine::generate_greedy(
    const std::vector<uint32_t>& prompt,
    uint32_t max_new_tokens,
    CudaLinearKernelMode mode,
    bool return_checked_logits) {
    auto& imp = *impl_;
    const auto& tier = imp.model.tier;
    imp.tok.validate_for_tier(tier);
    if (prompt.empty()) {
        throw std::invalid_argument("Prompt must be non-empty");
    }
    if (max_new_tokens < 1U) {
        throw std::invalid_argument("max_new_tokens must be >= 1");
    }
    const uint64_t p_len64 = static_cast<uint64_t>(prompt.size());
    if (p_len64 >= static_cast<uint64_t>(tier.T_max)) {
        throw std::invalid_argument("Prompt leaves zero generation budget under T_max");
    }
    const uint64_t required_total = std::min<uint64_t>(
        p_len64 + static_cast<uint64_t>(max_new_tokens), static_cast<uint64_t>(tier.T_max));
    if (required_total > static_cast<uint64_t>(imp.max_seq_len)) {
        throw std::invalid_argument("prompt_len + max_new_tokens exceeds CudaVmEngine max_seq_len");
    }
    const uint32_t p_len = static_cast<uint32_t>(p_len64);
    for (uint32_t tid : prompt) {
        if (tid >= imp.tok.V_tok || imp.tok.valid_vocab[tid] != 1U) {
            throw std::invalid_argument("Invalid prompt token ID");
        }
    }
    const uint32_t eff_budget = static_cast<uint32_t>(required_total - p_len64);
    const uint32_t D = tier.D;
    const uint32_t s_logit_base = tier.S_cap - imp.tok.B_V;

    // Lazily allocate decode scratch and capture only the needed decode graph regime(s) before timing!
    const bool need_long_attn = (required_total > 1024ULL);
    imp.ensure_decode_buffers(need_long_attn, return_checked_logits);
    if (eff_budget > 1U) {
        if ((p_len < 1024U || !imp.decode_long_attn_ready) && !imp.decode_graph_short_tried) {
            imp.capture_decode_graphs(/*long_attn=*/false);
        }
        if (need_long_attn && imp.decode_long_attn_ready && !imp.decode_graph_long_tried) {
            imp.capture_decode_graphs(/*long_attn=*/true);
        }
    }

    // Only drawer 0 must be zero (all active drawers are SSA-written before read)
    AZKP_CUDA_CHECK(cudaMemsetAsync(
        imp.d_X.ptr, 0, static_cast<size_t>(imp.max_seq_len) * D * sizeof(int32_t), imp.compute_stream));
    AZKP_CUDA_CHECK(cudaMemcpyAsync(
        imp.d_tok_ids.ptr, prompt.data(), p_len * sizeof(uint32_t), cudaMemcpyHostToDevice, imp.compute_stream));
    imp.h_pinned_decode_t.ptr[0] = p_len;
    AZKP_CUDA_CHECK(cudaMemcpyAsync(
        imp.d_decode_t.ptr, imp.h_pinned_decode_t.ptr, sizeof(uint32_t),
        cudaMemcpyHostToDevice, imp.compute_stream));

    GenerationResult res;
    res.response_tokens.reserve(eff_budget);
    if (return_checked_logits) {
        res.checked_logits.resize(static_cast<size_t>(eff_budget) * imp.tok.V_pad);
    }

    AZKP_CUDA_CHECK(cudaStreamSynchronize(imp.compute_stream));
    const auto t_start = std::chrono::steady_clock::now();

    imp.run_waves_range(0U, p_len, imp.max_seq_len, mode);
    AZKP_CUDA_CHECK(cudaStreamSynchronize(imp.compute_stream));
    const auto t_prefill = std::chrono::steady_clock::now();

    int prev_lslot = -1;
    uint32_t prev_step = 0U;
    int cur_lslot = 0;

    auto drain_prev_logits = [&]() {
        if (!return_checked_logits || prev_lslot < 0) return;
        AZKP_CUDA_CHECK(cudaEventSynchronize(imp.ev_d2h_done[prev_lslot]));
        std::memcpy(
            res.checked_logits.data() + static_cast<size_t>(prev_step) * imp.tok.V_pad,
            imp.h_pinned_logits[prev_lslot].ptr,
            imp.tok.V_pad * sizeof(int32_t));
        prev_lslot = -1;
    };

    // Step 0: gather logits + greedy argmax for final prefill token (cur_t = p_len - 1)
    {
        const uint32_t cur_t = p_len - 1U;
        const bool has_next = (eff_budget > 1U);
        kernel_gather_logits_and_block_argmax<<<imp.tok.B_V, D, 0, imp.compute_stream>>>(
            imp.d_X.ptr, imp.d_valid_vocab.ptr, s_logit_base, imp.tok.B_V, cur_t,
            imp.max_seq_len, D, imp.tok.V_pad,
            return_checked_logits ? imp.d_logits_row[0].ptr : nullptr,
            imp.d_blk_val.ptr, imp.d_blk_id.ptr);
        AZKP_CUDA_CHECK(cudaGetLastError());
        kernel_reduce_block_argmax<<<1, 256, 0, imp.compute_stream>>>(
            imp.d_blk_val.ptr, imp.d_blk_id.ptr, imp.tok.B_V, imp.tok.V_pad,
            imp.d_win_id.ptr, has_next ? imp.d_tok_ids.ptr : nullptr, cur_t + 1U, imp.max_seq_len);
        AZKP_CUDA_CHECK(cudaGetLastError());

        if (return_checked_logits) {
            AZKP_CUDA_CHECK(cudaEventRecord(imp.ev_comp_done[0], imp.compute_stream));
            AZKP_CUDA_CHECK(cudaStreamWaitEvent(imp.d2h_stream, imp.ev_comp_done[0], 0));
            AZKP_CUDA_CHECK(cudaMemcpyAsync(
                imp.h_pinned_logits[0].ptr, imp.d_logits_row[0].ptr,
                imp.tok.V_pad * sizeof(int32_t), cudaMemcpyDeviceToHost, imp.d2h_stream));
            AZKP_CUDA_CHECK(cudaEventRecord(imp.ev_d2h_done[0], imp.d2h_stream));
            prev_lslot = 0;
            prev_step = 0U;
            cur_lslot = 1;
        }

        AZKP_CUDA_CHECK(cudaMemcpyAsync(
            imp.h_pinned_win_id.ptr, imp.d_win_id.ptr, sizeof(uint32_t),
            cudaMemcpyDeviceToHost, imp.compute_stream));
        AZKP_CUDA_CHECK(cudaStreamSynchronize(imp.compute_stream));

        const uint32_t win_id = imp.h_pinned_win_id.ptr[0];
        res.response_tokens.push_back(win_id);

        if (!(imp.tok.is_eos[win_id] == 1U || !has_next)) {
            bool prev_used_graph = true;
            for (uint32_t step = 1U; step < eff_budget; ++step) {
                const uint32_t cur_t_step = p_len - 1U + step;
                const bool use_long = (cur_t_step >= 1024U) && imp.decode_long_attn_ready;
                const bool graph_ready = use_long ? imp.decode_graph_long_ready : imp.decode_graph_short_ready;
                if (return_checked_logits) {
                    AZKP_CUDA_CHECK(cudaStreamWaitEvent(imp.compute_stream, imp.ev_d2h_done[cur_lslot], 0));
                }
                if (graph_ready) {
                    if (!prev_used_graph) {
                        imp.h_pinned_decode_t.ptr[0] = cur_t_step;
                        AZKP_CUDA_CHECK(cudaMemcpyAsync(
                            imp.d_decode_t.ptr, imp.h_pinned_decode_t.ptr, sizeof(uint32_t),
                            cudaMemcpyHostToDevice, imp.compute_stream));
                    }
                    cudaGraphExec_t exec = use_long ? imp.decode_graph_long[cur_lslot] : imp.decode_graph_short[cur_lslot];
                    AZKP_CUDA_CHECK(cudaGraphLaunch(exec, imp.compute_stream));
                    prev_used_graph = true;
                } else {
                    const bool step_has_next = (step + 1U) < eff_budget;
                    imp.run_waves_range(cur_t_step, 1U, imp.max_seq_len, mode, nullptr, nullptr, nullptr, use_long);
                    kernel_gather_logits_and_block_argmax<<<imp.tok.B_V, D, 0, imp.compute_stream>>>(
                        imp.d_X.ptr, imp.d_valid_vocab.ptr, s_logit_base, imp.tok.B_V, cur_t_step,
                        imp.max_seq_len, D, imp.tok.V_pad,
                        return_checked_logits ? imp.d_logits_row[cur_lslot].ptr : nullptr,
                        imp.d_blk_val.ptr, imp.d_blk_id.ptr);
                    kernel_reduce_block_argmax<<<1, 256, 0, imp.compute_stream>>>(
                        imp.d_blk_val.ptr, imp.d_blk_id.ptr, imp.tok.B_V, imp.tok.V_pad,
                        imp.d_win_id.ptr, step_has_next ? imp.d_tok_ids.ptr : nullptr,
                        cur_t_step + 1U, imp.max_seq_len);
                    AZKP_CUDA_CHECK(cudaGetLastError());
                    prev_used_graph = false;
                }

                if (return_checked_logits) {
                    AZKP_CUDA_CHECK(cudaEventRecord(imp.ev_comp_done[cur_lslot], imp.compute_stream));
                    AZKP_CUDA_CHECK(cudaStreamWaitEvent(imp.d2h_stream, imp.ev_comp_done[cur_lslot], 0));
                    AZKP_CUDA_CHECK(cudaMemcpyAsync(
                        imp.h_pinned_logits[cur_lslot].ptr, imp.d_logits_row[cur_lslot].ptr,
                        imp.tok.V_pad * sizeof(int32_t), cudaMemcpyDeviceToHost, imp.d2h_stream));
                    AZKP_CUDA_CHECK(cudaEventRecord(imp.ev_d2h_done[cur_lslot], imp.d2h_stream));
                }

                AZKP_CUDA_CHECK(cudaMemcpyAsync(
                    imp.h_pinned_win_id.ptr, imp.d_win_id.ptr, sizeof(uint32_t),
                    cudaMemcpyDeviceToHost, imp.compute_stream));

                // Drain previous step's logits on CPU while GPU executes this decode step!
                drain_prev_logits();

                AZKP_CUDA_CHECK(cudaStreamSynchronize(imp.compute_stream));
                const uint32_t step_win = imp.h_pinned_win_id.ptr[0];
                res.response_tokens.push_back(step_win);
                if (return_checked_logits) {
                    prev_lslot = cur_lslot;
                    prev_step = step;
                    cur_lslot ^= 1;
                }

                if (imp.tok.is_eos[step_win] == 1U) {
                    break;
                }
            }
        }
    }

    drain_prev_logits();
    if (return_checked_logits) {
        res.checked_logits.resize(res.response_tokens.size() * imp.tok.V_pad);
    }

    AZKP_CUDA_CHECK(cudaStreamSynchronize(imp.compute_stream));
    if (return_checked_logits) {
        AZKP_CUDA_CHECK(cudaStreamSynchronize(imp.d2h_stream));
    }
    const auto t_end = std::chrono::steady_clock::now();

    // Prompt and tokenizer spec were already validated above; verify response bounds/EOS directly
    // without recomputing the full TokenizerSpec BLAKE2b digest a second time.
    if (res.response_tokens.empty() || res.response_tokens.size() > eff_budget) {
        throw std::runtime_error("Internal error: generated response length out of bounds");
    }
    for (size_t i = 0; i < res.response_tokens.size(); ++i) {
        const uint32_t tid = res.response_tokens[i];
        if (tid >= imp.tok.V_tok || imp.tok.valid_vocab[tid] != 1U) {
            throw std::runtime_error("Internal error: generated invalid token ID");
        }
        if (i + 1U < res.response_tokens.size() && imp.tok.is_eos[tid] == 1U) {
            throw std::runtime_error("Internal error: EOS appeared before final generated token");
        }
    }
    if (res.response_tokens.size() < eff_budget) {
        ARCHZKP_CHECK(imp.tok.is_eos[res.response_tokens.back()] == 1U);
    }
    res.prefill_ms = std::chrono::duration<double, std::milli>(t_prefill - t_start).count();
    res.decode_ms = std::chrono::duration<double, std::milli>(t_end - t_prefill).count();
    res.total_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
    res.tokens_per_sec = (res.total_ms > 0.0)
                             ? (static_cast<double>(res.response_tokens.size()) * 1000.0 / res.total_ms)
                             : 0.0;
    return res;
}

BatchWitnessBus CudaVmEngine::run_batch_witness(
    const std::vector<uint32_t>& prompt,
    const std::vector<uint32_t>& response,
    uint32_t max_new_tokens,
    CudaLinearKernelMode mode,
    bool materialize_aux_tables,
    bool minimal_online_bus) {
    auto& imp = *impl_;
    const auto& m = imp.model;
    const auto& tier = m.tier;
    const auto& tok = imp.tok;
    tok.validate_online_io(prompt, response, max_new_tokens, tier);

    const uint32_t D = tier.D;
    const auto sdims = SessionDims::compute(
        static_cast<uint32_t>(prompt.size()), static_cast<uint32_t>(response.size()), tier.T_max);
    const uint32_t T = sdims.T;
    if (T > imp.max_seq_len) {
        throw std::invalid_argument("Padded T exceeds CudaVmEngine max_seq_len");
    }
    const bool strict_g8 = strict_g8_timing_enabled();
    const bool prof_vm = vm_profile_enabled();
    using SteadyClock = std::chrono::steady_clock;
    const auto t_vm_start = prof_vm ? SteadyClock::now() : SteadyClock::time_point{};
    auto elapsed_ms_since = [](SteadyClock::time_point a, SteadyClock::time_point b) noexcept -> double {
        return std::chrono::duration<double, std::milli>(b - a).count();
    };
    double prof_prep_ms = 0.0;
    double prof_acc_d2h_ms = 0.0;
    double prof_norm_d2h_ms = 0.0;
    double prof_attn_gpu_ms = 0.0;
    double prof_x_d2h_ms = 0.0;
    double prof_tail_ms = 0.0;
    auto emit_vm_profile = [&]() {
        if (!prof_vm) return;
        const double total_vm_run_ms = elapsed_ms_since(t_vm_start, SteadyClock::now());
        std::fprintf(stderr,
            "[ARCHZKP_PROFILE] vm_witness tier=%s T=%u aux=%d min=%d g8=%d "
            "prep_ms=%.2f acc_d2h_ms=%.2f norm_d2h_ms=%.2f attn_gpu_ms=%.2f "
            "x_d2h_ms=%.2f tail_ms=%.2f total_vm_run_ms=%.2f\n",
            tier.tier_id.c_str(), T, materialize_aux_tables ? 1 : 0,
            minimal_online_bus ? 1 : 0, strict_g8 ? 1 : 0,
            prof_prep_ms, prof_acc_d2h_ms, prof_norm_d2h_ms, prof_attn_gpu_ms,
            prof_x_d2h_ms, prof_tail_ms, total_vm_run_ms);
        std::fflush(stderr);
    };

    // Ensure compute_stream and d2h_stream are drained and sticky CUDA error cleared if an exception unwinds,
    // keeping this CudaVmEngine safe for destruction or subsequent requests.
    struct StreamCleanupGuard {
        cudaStream_t s_comp = nullptr;
        cudaStream_t s_d2h = nullptr;
        bool active = true;
        ~StreamCleanupGuard() noexcept {
            if (active) {
                if (s_comp != nullptr) (void)cudaStreamSynchronize(s_comp);
                if (s_d2h != nullptr) (void)cudaStreamSynchronize(s_d2h);
                (void)cudaGetLastError();
            }
        }
    } stream_guard{imp.compute_stream, imp.d2h_stream, true};

    BatchWitnessBus bus;
    bus.T = T;
    bus.K_pad = sdims.K_pad;
    bus.P_len = sdims.prompt_len;
    bus.R_len = sdims.response_len;
    bus.has_aux_tables = materialize_aux_tables;
    bus.derive_linear_from_acc_and_x = materialize_aux_tables && minimal_online_bus;

    const uint32_t x0 = prompt[0];
    bus.tok.assign(T, x0);
    for (uint32_t i = 0; i < sdims.prompt_len; ++i) bus.tok[i] = prompt[i];
    for (uint32_t i = 0; i + 1U < sdims.response_len; ++i) bus.tok[sdims.prompt_len + i] = response[i];

    bus.q_tok.resize(T);
    bus.r_tok.resize(T);
    for (uint32_t t = 0; t < T; ++t) {
        bus.q_tok[t] = bus.tok[t] / D;
        bus.r_tok[t] = bus.tok[t] % D;
    }
    bus.mu_chk.assign(T, 0U);
    bus.win.assign(T, x0);
    for (uint32_t i = 0; i < sdims.response_len; ++i) {
        const uint32_t pos = sdims.prompt_len - 1U + i;
        bus.mu_chk[pos] = 1U;
        bus.win[pos] = response[i];
    }

    const size_t x_elems = static_cast<size_t>(tier.S_cap) * T * D;
    const size_t lin_elems = static_cast<size_t>(tier.N_lin) * T * D;
    const size_t acc_total_bytes = lin_elems * sizeof(int64_t);

    if (materialize_aux_tables) {
        imp.ensure_witness_staging();
    }

    // Dynamic resident Acc_lin policy (respects ARCHZKP_RESERVE_H100_80G via cuda_query_free_vram_bytes, 100% G8-safe!)
    bool use_resident_acc = false;
    if (materialize_aux_tables) {
        if (acc_total_bytes <= ACC_LIN_GPU_BUDGET_BYTES) {
            use_resident_acc = true;
        } else if (acc_total_bytes <= ACC_LIN_GPU_MAX_BYTES) {
            const size_t already_alloc = imp.d_acc_lin_cache.count * sizeof(int64_t);
            if (already_alloc >= acc_total_bytes) {
                use_resident_acc = true;
            } else {
                const size_t free_b = cuda::cuda_query_free_vram_bytes();
                if (free_b + already_alloc > acc_total_bytes + (4096ULL << 20)) {
                    use_resident_acc = true;
                }
            }
        }
    }
    const bool use_stream_acc = materialize_aux_tables && !use_resident_acc;

    const size_t norm_td = static_cast<size_t>(tier.B_norm) * T * D;
    const size_t norm_t  = static_cast<size_t>(tier.B_norm) * T;
    const size_t grp_t   = static_cast<size_t>(tier.G_norm) * T;
    const size_t grp_ext = static_cast<size_t>(tier.G_norm + NORM_GRP_SINK_BUCKETS) * T;
    const size_t rope_td = static_cast<size_t>(tier.B_rope) * T * D;
    const size_t rope_h  = static_cast<size_t>(tier.B_rope) * T * (D / 2U);
    const size_t swi_td  = static_cast<size_t>(tier.B_swiglu) * T * D;
    const size_t attn_td = static_cast<size_t>(tier.B_attn) * T * D;
    const size_t attn_tt = static_cast<size_t>(tier.B_attn) * T * T;
    const size_t attn_t  = static_cast<size_t>(tier.B_attn) * T;

    // Compact GPU Norm single-stage layout check (all 7 2D Norm arrays packed in d_stage[0])
    const size_t norm_sp_b = align_up_256(norm_t * sizeof(uint64_t));
    const size_t norm_gt_b = align_up_256(grp_t * sizeof(uint64_t));
    const size_t norm_pack_bytes = norm_sp_b + norm_gt_b * 6ULL;
    const bool norm_single_stage = use_resident_acc && (norm_pack_bytes <= imp.d_stage[0].count);

    const bool use_bg_resize = (x_elems * sizeof(int32_t) >= (32ULL << 20));

    // Helper: O(1) mmap allocation of all UninitVectors + async background resize of O_attn + GPU-overlapped THP prefault.
    struct BgResizeGuard {
        PersistentAsyncSlot* slots = nullptr;
        bool launched[1] = {false};
        void wait_slot(int idx) {
            if (launched[idx]) {
                launched[idx] = false;
                slots[idx].wait();
            }
        }
        ~BgResizeGuard() {
            if (launched[0]) {
                try { slots[0].wait(); } catch (...) {}
            }
        }
    } bg_guard{imp.bg_resize};

    // Launch O_attn/m_max/j_peak/Z_attn background resize IMMEDIATELY before GPU launch so it finishes
    // well before the first Pool 4A drain_attn_compact() even when !strict_g8 skips idle complement!
    if (materialize_aux_tables && use_bg_resize) {
        reserve_vec_thp(bus.O_attn, attn_td);
        reserve_vec_thp(bus.m_max, attn_t);
        reserve_vec_thp(bus.j_peak, attn_t);
        reserve_vec_thp(bus.Z_attn, attn_t);
        imp.bg_resize[0].launch([&bus, attn_td, attn_t]() {
            bus.O_attn.resize(attn_td);
            bus.m_max.resize(attn_t);
            bus.j_peak.resize(attn_t);
            bus.Z_attn.resize(attn_t);
        });
        bg_guard.launched[0] = true;
    }

    // Zero active [S_cap, T, D] region of d_X and upload tiny O(T) token IDs
    AZKP_CUDA_CHECK(cudaMemsetAsync(imp.d_X.ptr, 0, x_elems * sizeof(int32_t), imp.compute_stream));
    AZKP_CUDA_CHECK(cudaMemcpyAsync(
        imp.d_tok_ids.ptr, bus.tok.data(), T * sizeof(uint32_t), cudaMemcpyHostToDevice, imp.compute_stream));

    auto prepare_host_buffers_and_embed = [&](bool skip_acc_lin) {
        const auto t_prep0 = prof_vm ? SteadyClock::now() : SteadyClock::time_point{};
        // 1. O(1) DefaultInitAllocator allocations from the coalescing 2 MiB THP arena (~0.05 ms!).
        resize_uninit_thp(bus.X, x_elems);
        const size_t y_emb_n = static_cast<size_t>(tier.B_emb_max) * T * D;
        resize_uninit_thp(bus.Y_emb, y_emb_n);
        if (materialize_aux_tables) {
            if (!skip_acc_lin) {
                resize_uninit_thp(bus.Acc_lin, lin_elems);
            }
            if (!minimal_online_bus) {
                resize_uninit_thp(bus.Q_lin, lin_elems);
                resize_uninit_thp(bus.Res_lin, lin_elems);
                resize_uninit_thp(bus.Z_lin, lin_elems);
                resize_uninit_thp(bus.Y_lin, lin_elems);
            }
        }
        resize_uninit_thp(bus.Z_logit, static_cast<size_t>(T) * tok.V_pad);
        resize_uninit_thp(bus.delta_greedy, static_cast<size_t>(T) * tok.V_pad);
        if (materialize_aux_tables) {
            resize_uninit_thp(bus.U_norm, norm_td);
            resize_uninit_thp(bus.U_eff, norm_td);
            resize_uninit_thp(bus.N_mid, norm_td);
            resize_uninit_thp(bus.Y_norm, norm_td);
            resize_uninit_thp(bus.U_gate, swi_td);
            resize_uninit_thp(bus.V_up, swi_td);
            resize_uninit_thp(bus.S_silu, swi_td);
            resize_uninit_thp(bus.Y_swiglu, swi_td);
            resize_uninit_thp(bus.U_rope, rope_td);
            resize_uninit_thp(bus.q_rot, rope_h);
            resize_uninit_thp(bus.phi_rot, rope_h);
            resize_uninit_thp(bus.lo_rot, rope_h);
            resize_uninit_thp(bus.c_raw, rope_h);
            resize_uninit_thp(bus.s_raw, rope_h);
            resize_uninit_thp(bus.c_rot, rope_h);
            resize_uninit_thp(bus.s_rot, rope_h);
            resize_uninit_thp(bus.Y_rope, rope_td);
            resize_uninit_thp(bus.Q_attn, attn_td);
            resize_uninit_thp(bus.K_attn, attn_td);
            resize_uninit_thp(bus.V_attn, attn_td);
            resize_uninit_thp(bus.Acc_attn, attn_td);
            resize_uninit_thp(bus.Q_hat, attn_td);
            resize_uninit_thp(bus.rem_attn, attn_td);
            resize_uninit_thp(bus.M_win, attn_tt);
            if (!minimal_online_bus) {
                resize_uninit_thp(bus.b_out, attn_tt);
            }
            resize_uninit_thp(bus.d_in, attn_tt);
            resize_uninit_thp(bus.d_out, attn_tt);
            resize_uninit_thp(bus.S_qk, attn_tt);
            resize_uninit_thp(bus.r_qk, attn_tt);
            resize_uninit_thp(bus.u_diff, attn_tt);
            resize_uninit_thp(bus.b_big, attn_tt);
            resize_uninit_thp(bus.u_idx, attn_tt);
            resize_uninit_thp(bus.d_big, attn_tt);
            resize_uninit_thp(bus.raw_exp, attn_tt);
            if (!minimal_online_bus) {
                resize_uninit_thp(bus.m_keep, attn_tt);
            }
            resize_uninit_thp(bus.E_attn, attn_tt);
        }

        bus.wid_emb.resize(static_cast<size_t>(tier.B_emb_max) * T);
        bus.z_star.resize(T);
        if (materialize_aux_tables) {
            if (use_bg_resize) {
                std::vector<std::function<void()>> small_rt;
                small_rt.reserve(8);
                reserve_vec_thp(bus.sigma_part, norm_t);
                reserve_vec_thp(bus.Sigma_grp, grp_t);
                reserve_vec_thp(bus.sigma_grp, grp_t);
                reserve_vec_thp(bus.h_half, grp_t);
                reserve_vec_thp(bus.b_odd, grp_t);
                reserve_vec_thp(bus.r_inv, grp_t);
                reserve_vec_thp(bus.rem_inv, grp_t);
                reserve_vec_thp(bus.r_slot, norm_t);
                small_rt.emplace_back([&bus, norm_t]() { bus.sigma_part.resize(norm_t); });
                small_rt.emplace_back([&bus, grp_t]() { bus.Sigma_grp.resize(grp_t); });
                small_rt.emplace_back([&bus, grp_t]() { bus.sigma_grp.resize(grp_t); });
                small_rt.emplace_back([&bus, grp_t]() { bus.h_half.resize(grp_t); });
                small_rt.emplace_back([&bus, grp_t]() { bus.b_odd.resize(grp_t); });
                small_rt.emplace_back([&bus, grp_t]() { bus.r_inv.resize(grp_t); });
                small_rt.emplace_back([&bus, grp_t]() { bus.rem_inv.resize(grp_t); });
                small_rt.emplace_back([&bus, norm_t]() { bus.r_slot.resize(norm_t); });
                imp.host_pool.run_tasks(small_rt, 8U);
            } else {
                bus.sigma_part.resize(norm_t);
                bus.Sigma_grp.resize(grp_t);
                bus.sigma_grp.resize(grp_t);
                bus.h_half.resize(grp_t);
                bus.b_odd.resize(grp_t);
                bus.r_inv.resize(grp_t);
                bus.rem_inv.resize(grp_t);
                bus.r_slot.resize(norm_t);
                bus.m_max.resize(attn_t);
                bus.j_peak.resize(attn_t);
                bus.Z_attn.resize(attn_t);
                bus.O_attn.resize(attn_td);
            }
        }

        // 5. Pool 1A (EmbedPool): branchless full-container CPU unpack directly from model.w_packed_span()
        const auto w_sp = m.w_packed_span();
        imp.host_pool.parallel_for(tier.B_emb_max, [&](size_t u_b, size_t u_e) {
            for (size_t u = u_b; u < u_e; ++u) {
                const uint32_t eb = m.emb_base[u];
                const uint32_t is_r = m.is_real_emb[u];
                uint32_t* __restrict__ wid_u = bus.wid_emb.data() + u * T;
                int32_t*  __restrict__ y_u   = bus.Y_emb.data() + u * T * D;
                if (!strict_g8 && is_r == 0U) {
                    std::memset(wid_u, 0, static_cast<size_t>(T) * sizeof(uint32_t));
                    std::memset(y_u, 0, static_cast<size_t>(T) * D * sizeof(int32_t));
                    continue;
                }
                for (uint32_t t = 0U; t < T; ++t) {
                    const uint32_t w_e = eb + is_r * bus.q_tok[t];
                    wid_u[t] = w_e;
                    const size_t w_off = (static_cast<size_t>(w_e) * D * D + static_cast<size_t>(bus.r_tok[t]) * D) * 3ULL;
                    const uint8_t* __restrict__ wp = w_sp.data() + w_off;
                    int32_t* __restrict__ y_row = y_u + static_cast<size_t>(t) * D;
                    for (uint32_t c = 0U; c < D; ++c) {
                        y_row[c] = unpack_i24_3bytes(wp + c * 3ULL);
                    }
                }
            }
        });

        // 6. Prefault ONLY genuinely cold (unfaulted) arena pages overlapped with the GPU forward pass.
        //    When !strict_g8, prefault in 16 MiB slices stopping immediately once ev_comp_done[0] completes
        //    so Acc_lin / d_X PCIe D2H starts with zero host stall!
        if (use_bg_resize) {
            std::vector<std::pair<void*, size_t>> cold_ranges;
            cold_ranges.reserve(44);
            size_t pf_budget = strict_g8
                                   ? ((T <= 128U) ? (256ULL << 20)
                                                  : ((T <= 256U) ? (768ULL << 20) : (1024ULL << 20)))
                                   : (1024ULL << 20);
            auto add_cold = [&](void* p, size_t nb) {
                if (pf_budget == 0 || p == nullptr || nb < (2ULL << 20)) return;
#if defined(__linux__)
                auto tail = detail::HugepageExtentPool::instance().cold_tail(p, nb);
#else
                std::pair<void*, size_t> tail{p, nb};
#endif
                if (tail.first == nullptr || tail.second == 0) return;
                const size_t take = std::min<size_t>(tail.second, pf_budget);
                cold_ranges.emplace_back(tail.first, take);
                pf_budget -= take;
            };
            add_cold(bus.X.data(), x_elems * sizeof(int32_t));
            if (materialize_aux_tables) {
                if (!skip_acc_lin) add_cold(bus.Acc_lin.data(), acc_total_bytes);
                if (!minimal_online_bus) {
                    add_cold(bus.Q_lin.data(), lin_elems * sizeof(int32_t));
                    add_cold(bus.Res_lin.data(), lin_elems * sizeof(int32_t));
                    add_cold(bus.Z_lin.data(), lin_elems * sizeof(int64_t));
                    add_cold(bus.Y_lin.data(), lin_elems * sizeof(int32_t));
                }
                add_cold(bus.Z_logit.data(), static_cast<size_t>(T) * tok.V_pad * sizeof(int32_t));
                add_cold(bus.delta_greedy.data(), static_cast<size_t>(T) * tok.V_pad * sizeof(int64_t));
                add_cold(bus.U_norm.data(), norm_td * sizeof(int32_t));
                add_cold(bus.U_eff.data(), norm_td * sizeof(int32_t));
                add_cold(bus.N_mid.data(), norm_td * sizeof(int32_t));
                add_cold(bus.Y_norm.data(), norm_td * sizeof(int32_t));
                add_cold(bus.U_gate.data(), swi_td * sizeof(int32_t));
                add_cold(bus.V_up.data(), swi_td * sizeof(int32_t));
                add_cold(bus.S_silu.data(), swi_td * sizeof(int32_t));
                add_cold(bus.Y_swiglu.data(), swi_td * sizeof(int32_t));
                add_cold(bus.Acc_attn.data(), attn_td * sizeof(int64_t));
                add_cold(bus.Q_attn.data(), attn_td * sizeof(int32_t));
                add_cold(bus.K_attn.data(), attn_td * sizeof(int32_t));
                add_cold(bus.V_attn.data(), attn_td * sizeof(int32_t));
                add_cold(bus.Q_hat.data(), attn_td * sizeof(int32_t));
                add_cold(bus.rem_attn.data(), attn_td * sizeof(uint64_t));
                add_cold(bus.S_qk.data(), attn_tt * sizeof(int64_t));
                add_cold(bus.r_qk.data(), attn_tt * sizeof(int64_t));
                add_cold(bus.u_diff.data(), attn_tt * sizeof(int64_t));
                add_cold(bus.d_big.data(), attn_tt * sizeof(int64_t));
            } else {
                add_cold(bus.Z_logit.data(), static_cast<size_t>(T) * tok.V_pad * sizeof(int32_t));
                add_cold(bus.delta_greedy.data(), static_cast<size_t>(T) * tok.V_pad * sizeof(int64_t));
            }
            if (!cold_ranges.empty()) {
                if (strict_g8) {
                    prefault_ranges_thp(imp.host_pool, cold_ranges);
                } else {
                    constexpr size_t kStepBytes = 16ULL << 20;
                    std::vector<std::pair<void*, size_t>> slice;
                    slice.reserve(8);
                    size_t r_idx = 0;
                    size_t r_off = 0;
                    while (r_idx < cold_ranges.size()) {
                        const cudaError_t q = cudaEventQuery(imp.ev_comp_done[0]);
                        if (q != cudaErrorNotReady) {
                            if (q != cudaSuccess) AZKP_CUDA_CHECK(q);
                            break;
                        }
                        slice.clear();
                        size_t rem_step = kStepBytes;
                        while (r_idx < cold_ranges.size() && rem_step > 0) {
                            auto* base = static_cast<uint8_t*>(cold_ranges[r_idx].first);
                            const size_t avail = cold_ranges[r_idx].second - r_off;
                            const size_t take = std::min<size_t>(avail, rem_step);
                            slice.emplace_back(base + r_off, take);
                            r_off += take;
                            rem_step -= take;
                            if (r_off >= cold_ranges[r_idx].second) {
                                ++r_idx;
                                r_off = 0;
                            }
                        }
                        prefault_ranges_thp(imp.host_pool, slice);
                    }
                }
            }
        }
        if (prof_vm) {
            prof_prep_ms = elapsed_ms_since(t_prep0, SteadyClock::now());
        }
    };

    // Single-pass fused forward + Acc_lin capture (idle complement executed iff ARCHZKP_STRICT_G8_TIMING=1)
    if (use_resident_acc) {
        imp.d_acc_lin_cache.ensure(lin_elems);
        AZKP_CUDA_CHECK(cudaMemsetAsync(imp.d_acc_lin_cache.ptr, 0, acc_total_bytes, imp.compute_stream));
        imp.run_waves_range(0U, T, T, mode, imp.d_acc_lin_cache.ptr, nullptr);
        if (strict_g8) {
            imp.run_idle_complement(T, mode, false);
        }
        AZKP_CUDA_CHECK(cudaEventRecord(imp.ev_comp_done[0], imp.compute_stream));

        // Queue compact GPU Norm kernels right behind ev_comp_done[0] on compute_stream (overlaps Acc_lin + d_X D2H!)
        if (norm_single_stage) {
            imp.d_sg_ext_cache.ensure(grp_ext);
            imp.d_ri_cache.ensure(grp_t);
            uint8_t* const dp = imp.d_stage[0].ptr;
            auto* const d_sp   = reinterpret_cast<uint64_t*>(dp);
            auto* const d_sg   = reinterpret_cast<uint64_t*>(dp + norm_sp_b + norm_gt_b * 0ULL);
            auto* const d_hh   = reinterpret_cast<uint64_t*>(dp + norm_sp_b + norm_gt_b * 1ULL);
            auto* const d_bo   = reinterpret_cast<uint64_t*>(dp + norm_sp_b + norm_gt_b * 2ULL);
            auto* const d_remi = reinterpret_cast<uint64_t*>(dp + norm_sp_b + norm_gt_b * 3ULL);
            auto* const d_Sg_p = reinterpret_cast<uint64_t*>(dp + norm_sp_b + norm_gt_b * 4ULL);
            auto* const d_ri_p = reinterpret_cast<uint64_t*>(dp + norm_sp_b + norm_gt_b * 5ULL);

            const uint32_t grp_ext_blocks = static_cast<uint32_t>((grp_ext + 255ULL) / 256ULL);
            kernel_dense_norm_init_grp<<<grp_ext_blocks, 256, 0, imp.compute_stream>>>(
                tier.G_norm, T, imp.d_eps_scaled.ptr, imp.d_sg_ext_cache.ptr);
            kernel_dense_norm_slot_part_compact<<<dim3(T, tier.B_norm), D, 0, imp.compute_stream>>>(
                0U, tier.B_norm, tier.B_norm, tier.G_norm, T, D,
                imp.d_is_real_norm.ptr, imp.d_src_norm.ptr, imp.d_grp_id.ptr, imp.d_valid_norm_col.ptr,
                imp.d_X.ptr, d_sp, imp.d_sg_ext_cache.ptr, strict_g8 ? 0U : 1U);
            const uint32_t grp_blocks = static_cast<uint32_t>((grp_t + 255ULL) / 256ULL);
            kernel_dense_norm_grp_inv<<<grp_blocks, 256, 0, imp.compute_stream>>>(
                0U, tier.G_norm, tier.G_norm, T, imp.d_num_scale.ptr, imp.d_sg_ext_cache.ptr,
                d_sg, d_hh, d_bo, imp.d_ri_cache.ptr, d_remi);
            AZKP_CUDA_CHECK(cudaGetLastError());
            AZKP_CUDA_CHECK(cudaMemcpyAsync(
                d_Sg_p, imp.d_sg_ext_cache.ptr, grp_t * sizeof(uint64_t), cudaMemcpyDeviceToDevice, imp.compute_stream));
            AZKP_CUDA_CHECK(cudaMemcpyAsync(
                d_ri_p, imp.d_ri_cache.ptr, grp_t * sizeof(uint64_t), cudaMemcpyDeviceToDevice, imp.compute_stream));
            AZKP_CUDA_CHECK(cudaEventRecord(imp.ev_comp_done[1], imp.compute_stream));
        }

        // Overlap ALL host buffer allocations + EmbedPool + idle Acc_lin zeroing + prefault with GPU forward pass!
        prepare_host_buffers_and_embed(/*skip_acc_lin=*/false);
    } else if (use_stream_acc) {
        // Streaming Acc_lin fallback (when acc_total_bytes > dynamic VRAM budget)
        imp.d_acc_lin_cache.free();
        resize_uninit_thp(bus.Acc_lin, lin_elems);
        if (strict_g8) {
            // Zero ALL N_lin slots in parallel (G8 constant-work + guarantees idle slots == 0 in UninitVector!)
            imp.host_pool.parallel_for(tier.N_lin, [&](size_t u_b, size_t u_e) {
                const size_t row_bytes = static_cast<size_t>(T) * D * sizeof(int64_t);
                nt_zero_bytes(bus.Acc_lin.data() + u_b * T * D, (u_e - u_b) * row_bytes);
                nt_sfence();
            });
        } else if (!imp.idle_lin_runs.empty()) {
            // Active slots are fully overwritten by drain_prev_acc; only zero idle runs to canonical 0
            const size_t row_bytes = static_cast<size_t>(T) * D * sizeof(int64_t);
            std::vector<std::function<void()>> ztasks;
            for (const auto& r : imp.idle_lin_runs) {
                auto* dst = reinterpret_cast<uint8_t*>(bus.Acc_lin.data()) + static_cast<size_t>(r.first) * row_bytes;
                const size_t total = static_cast<size_t>(r.second - r.first) * row_bytes;
                constexpr size_t kChunk = 8ULL << 20;
                for (size_t off = 0; off < total; off += kChunk) {
                    const size_t len = std::min<size_t>(kChunk, total - off);
                    ztasks.emplace_back([dst, off, len]() {
                        nt_zero_bytes(dst + off, len);
                        nt_sfence();
                    });
                }
            }
            imp.host_pool.run_tasks(ztasks);
        }
        imp.run_waves_range(0U, T, T, mode, nullptr, &bus.Acc_lin);
        if (strict_g8) {
            imp.run_idle_complement(T, mode, /*pad_stream_d2h_for_g8=*/true);
        }
        AZKP_CUDA_CHECK(cudaEventRecord(imp.ev_comp_done[0], imp.compute_stream));
        prepare_host_buffers_and_embed(/*skip_acc_lin=*/true);
    } else {
        imp.run_waves_range(0U, T, T, mode, nullptr, nullptr);
        if (strict_g8) {
            imp.run_idle_complement(T, mode, false);
        }
        AZKP_CUDA_CHECK(cudaEventRecord(imp.ev_comp_done[0], imp.compute_stream));
        prepare_host_buffers_and_embed(/*skip_acc_lin=*/false);
    }

    // In resident mode, stream d_acc_lin_cache FIRST inside ONE persistent lock-free work-stealing pipeline
    // (2 MiB hugepage-disjoint tasks, ZERO straggler wait on preempted workers -> saturates PCIe Gen5!).
    // When !strict_g8, only active_lin_d2h_ranges are transferred over PCIe; idle ranges are zeroed in tail_tasks.
    if (use_resident_acc) {
        const auto t_acc0 = prof_vm ? SteadyClock::now() : SteadyClock::time_point{};
        const size_t slot_acc_bytes = static_cast<size_t>(T) * D * sizeof(int64_t);
        const size_t target_acc_chunk = (acc_total_bytes <= (256ULL << 20)) ? (32ULL << 20) : (64ULL << 20);
        const size_t max_acc_chunk = std::min<size_t>(imp.stage_cap_bytes, target_acc_chunk);
        const uint32_t u_batch = static_cast<uint32_t>(std::clamp<size_t>(
            max_acc_chunk / std::max<size_t>(slot_acc_bytes, 1ULL),
            1ULL,
            static_cast<size_t>(tier.N_lin)));

        std::vector<std::pair<uint32_t, uint32_t>> acc_chunks;
        if (strict_g8) {
            acc_chunks.reserve((static_cast<size_t>(tier.N_lin) + u_batch - 1ULL) / u_batch);
            for (uint32_t off = 0U; off < tier.N_lin; off += u_batch) {
                acc_chunks.emplace_back(off, std::min<uint32_t>(u_batch, tier.N_lin - off));
            }
        } else {
            for (const auto& r : imp.active_lin_d2h_ranges) {
                for (uint32_t off = r.first; off < r.second; off += u_batch) {
                    acc_chunks.emplace_back(off, std::min<uint32_t>(u_batch, r.second - off));
                }
            }
        }

        if (!acc_chunks.empty()) {
            const size_t chunk_bytes = static_cast<size_t>(u_batch) * slot_acc_bytes;
            if (chunk_bytes > imp.h_stage[0].count) {
                AZKP_CUDA_CHECK(cudaStreamSynchronize(imp.d2h_stream));
                imp.h_stage[0].ensure(chunk_bytes);
                imp.h_stage[1].ensure(chunk_bytes);
            }
            AZKP_CUDA_CHECK(cudaStreamWaitEvent(imp.d2h_stream, imp.ev_comp_done[0], 0));

            const size_t n_chunks = acc_chunks.size();
            const size_t td_n = static_cast<size_t>(T) * D;
            const uint32_t step_q_2m = static_cast<uint32_t>(std::max<size_t>(
                1ULL, (2ULL << 20) / std::max<size_t>(td_n * sizeof(int32_t), 1ULL)));
            const uint32_t step_slots = std::min<uint32_t>(step_q_2m, std::max<uint32_t>(1U, u_batch / 16U));
            struct alignas(64) AccChunkSync {
                std::atomic<uint32_t> next_task{0U};
                std::atomic<uint32_t> tasks_done{0U};
                uint32_t n_tasks = 0U;
            };
            auto cstates = std::make_unique<AccChunkSync[]>(n_chunks);
            for (size_t ch = 0; ch < n_chunks; ++ch) {
                const uint32_t cnt0 = acc_chunks[ch].second;
                cstates[ch].n_tasks = (cnt0 + step_slots - 1U) / step_slots;
            }
            alignas(64) std::atomic<size_t> ready_chunk{0};

            imp.host_pool.run_indexed(24U, [&](uint32_t tid, uint32_t /*active*/) {
                alignas(64) int32_t tmp_q[128];
                auto drain_chunk_tasks = [&](size_t ch) {
                    const uint32_t off0 = acc_chunks[ch].first;
                    const uint32_t cnt0 = acc_chunks[ch].second;
                    const uint32_t nt = cstates[ch].n_tasks;
                    const auto* stage_acc = reinterpret_cast<const int64_t*>(imp.h_stage[ch & 1ULL].ptr);
                    bool did_any = false;
                    while (true) {
                        const uint32_t tk = cstates[ch].next_task.fetch_add(1U, std::memory_order_relaxed);
                        if (tk >= nt) break;
                        did_any = true;
                        const size_t sl_b = static_cast<size_t>(tk) * step_slots;
                        const size_t sl_e = std::min<size_t>(cnt0, sl_b + step_slots);
                        if (minimal_online_bus) {
                            nt_copy_bytes(
                                bus.Acc_lin.data() + (static_cast<size_t>(off0) + sl_b) * td_n,
                                stage_acc + sl_b * td_n,
                                (sl_e - sl_b) * td_n * sizeof(int64_t));
                        } else {
                            for (size_t sl = sl_b; sl < sl_e; ++sl) {
                                const size_t u = static_cast<size_t>(off0) + sl;
                                const int64_t* __restrict__ src_u = stage_acc + sl * td_n;
                                int64_t* __restrict__ acc_u = bus.Acc_lin.data() + u * td_n;
                                int32_t* __restrict__ q_u = bus.Q_lin.data() + u * td_n;
                                for (uint32_t t = 0U; t < T; ++t) {
                                    const size_t td = static_cast<size_t>(t) * D;
                                    const int64_t* __restrict__ src_row = src_u + td;
                                    for (uint32_t c = 0U; c < D; ++c) {
                                        tmp_q[c] = sat_round_shift12(src_row[c]);
                                    }
                                    nt_store_i64_row(acc_u + td, src_row, D);
                                    nt_store_i32_row(q_u   + td, tmp_q,   D);
                                }
                            }
                        }
                        cstates[ch].tasks_done.fetch_add(1U, std::memory_order_release);
                    }
                    if (did_any) nt_sfence();
                };

                if (tid == 0U) {
                    try {
                        for (size_t ch = 0; ch < n_chunks; ++ch) {
                            const uint32_t u_off = acc_chunks[ch].first;
                            const uint32_t u_cnt = acc_chunks[ch].second;
                            const size_t slot = ch & 1ULL;
                            AZKP_CUDA_CHECK(cudaMemcpyAsync(
                                imp.h_stage[slot].ptr,
                                imp.d_acc_lin_cache.ptr + static_cast<size_t>(u_off) * T * D,
                                static_cast<size_t>(u_cnt) * slot_acc_bytes,
                                cudaMemcpyDeviceToHost,
                                imp.d2h_stream));
                            AZKP_CUDA_CHECK(cudaEventRecord(imp.ev_d2h_done[slot], imp.d2h_stream));
                            if (ch > 0) {
                                const size_t prev = ch - 1ULL;
                                AZKP_CUDA_CHECK(cudaEventSynchronize(imp.ev_d2h_done[prev & 1ULL]));
                                ready_chunk.store(ch, std::memory_order_release);
                                drain_chunk_tasks(prev);
                                const uint32_t nt = cstates[prev].n_tasks;
                                while (cstates[prev].tasks_done.load(std::memory_order_acquire) < nt) {
#if defined(__SSE2__)
                                    _mm_pause();
#endif
                                }
                            }
                        }
                        const size_t last = n_chunks - 1ULL;
                        AZKP_CUDA_CHECK(cudaEventSynchronize(imp.ev_d2h_done[last & 1ULL]));
                        ready_chunk.store(n_chunks, std::memory_order_release);
                        drain_chunk_tasks(last);
                        const uint32_t nt = cstates[last].n_tasks;
                        while (cstates[last].tasks_done.load(std::memory_order_acquire) < nt) {
#if defined(__SSE2__)
                            _mm_pause();
#endif
                        }
                        ready_chunk.store(n_chunks + 1ULL, std::memory_order_release);
                    } catch (...) {
                        ready_chunk.store(n_chunks + 1ULL, std::memory_order_release);
                        throw;
                    }
                } else {
                    size_t cur_ch = 0;
                    while (true) {
                        const size_t rc = ready_chunk.load(std::memory_order_acquire);
                        if (rc > n_chunks) break;
                        if (cur_ch < rc) {
                            cur_ch = rc - 1ULL;
                            drain_chunk_tasks(cur_ch);
                            ++cur_ch;
                        } else {
#if defined(__SSE2__)
                            _mm_pause();
#endif
                        }
                    }
                }
            });
        }
        if (prof_vm) {
            prof_acc_d2h_ms = elapsed_ms_since(t_acc0, SteadyClock::now());
        }
    }

    const size_t x_drawer_bytes = static_cast<size_t>(T) * D * sizeof(int32_t);
    auto build_byte_ranges = [](const std::vector<std::pair<uint32_t, uint32_t>>& slot_ranges,
                                size_t slot_bytes) {
        std::vector<std::pair<size_t, size_t>> out;
        out.reserve(slot_ranges.size());
        for (const auto& r : slot_ranges) {
            out.emplace_back(static_cast<size_t>(r.first) * slot_bytes,
                             static_cast<size_t>(r.second - r.first) * slot_bytes);
        }
        return out;
    };

    if (!materialize_aux_tables) {
        // bus.X is an UninitVector (already allocated in O(1)); download d_X via pinned staging
        const auto t_xd0 = prof_vm ? SteadyClock::now() : SteadyClock::time_point{};
        if (strict_g8) {
            imp.download_large_pinned(
                imp.d_X.ptr, bus.X.data(), x_elems * sizeof(int32_t), imp.ev_comp_done[0]);
        } else {
            imp.download_ranges_pinned(
                imp.d_X.ptr, bus.X.data(),
                build_byte_ranges(imp.active_x_d2h_ranges, x_drawer_bytes),
                imp.ev_comp_done[0]);
        }
        if (prof_vm) {
            prof_x_d2h_ms = elapsed_ms_since(t_xd0, SteadyClock::now());
        }

        const auto t_tl0 = prof_vm ? SteadyClock::now() : SteadyClock::time_point{};
        const uint32_t s_logit_base = tier.S_cap - tok.B_V;
        const uint8_t* __restrict__ valid_v = tok.valid_vocab.data();
        std::atomic<uint32_t> greedy_err{0U};
        std::vector<std::function<void()>> noaux_tasks;
        const size_t grd_step = std::max<size_t>(1ULL, (static_cast<size_t>(T) + 15ULL) / 16ULL);
        for (size_t tb = 0; tb < T; tb += grd_step) {
            const size_t te = std::min<size_t>(T, tb + grd_step);
            noaux_tasks.emplace_back([&, tb, te]() {
                alignas(64) int64_t tmp_dg[128];
                alignas(64) int64_t zero_dg[128] = {};
                for (size_t t_i = tb; t_i < te; ++t_i) {
                    const uint32_t t = static_cast<uint32_t>(t_i);
                    const uint32_t wt = bus.win[t];
                    const uint32_t wb = wt / D;
                    const uint32_t wc = wt - wb * D;
                    const int32_t zs = bus.X[(static_cast<size_t>(s_logit_base + wb) * T + t) * D + wc];
                    bus.z_star[t] = zs;
                    const int64_t zs64 = static_cast<int64_t>(zs);
                    const uint32_t mu_u = bus.mu_chk[t];  // Public SessionDims mask (0 on prompt/pad, 1 on checked positions)
                    int32_t* __restrict__ zl_row = bus.Z_logit.data() + t_i * tok.V_pad;
                    int64_t* __restrict__ dg_row = bus.delta_greedy.data() + t_i * tok.V_pad;
                    if (mu_u == 0U) {
                        for (uint32_t b = 0U; b < tok.B_V; ++b) {
                            const uint32_t v0 = b * D;
                            const int32_t* __restrict__ src = bus.X.data() + (static_cast<size_t>(s_logit_base + b) * T + t) * D;
                            nt_store_i32_row(zl_row + v0, src,     D);
                            nt_store_i64_row(dg_row + v0, zero_dg, D);
                        }
                    } else {
                        uint32_t local_err = 0U;
                        for (uint32_t b = 0U; b < tok.B_V; ++b) {
                            const uint32_t v0 = b * D;
                            const int32_t* __restrict__ src = bus.X.data() + (static_cast<size_t>(s_logit_base + b) * T + t) * D;
                            for (uint32_t c = 0U; c < D; ++c) {
                                const uint32_t v = v0 + c;
                                const int64_t m_chk = static_cast<int64_t>(valid_v[v]);
                                const int64_t i_tie = (v < wt) ? 1LL : 0LL;
                                const int64_t dg = m_chk * (zs64 - static_cast<int64_t>(src[c]) - i_tie);
                                if (dg < 0LL) local_err = 1U;
                                tmp_dg[c] = dg;
                            }
                            nt_store_i32_row(zl_row + v0, src,    D);
                            nt_store_i64_row(dg_row + v0, tmp_dg, D);
                        }
                        if (local_err != 0U) {
                            greedy_err.store(1U, std::memory_order_relaxed);
                        }
                    }
                }
                nt_sfence();
            });
        }
        if (!strict_g8 && !imp.idle_x_d2h_ranges.empty()) {
            constexpr size_t kChunk = 8ULL << 20;
            constexpr size_t kAlign = 2ULL << 20;
            auto* x_bytes = reinterpret_cast<uint8_t*>(bus.X.data());
            for (const auto& r : imp.idle_x_d2h_ranges) {
                uint8_t* p0 = x_bytes + static_cast<size_t>(r.first) * x_drawer_bytes;
                const size_t total = static_cast<size_t>(r.second - r.first) * x_drawer_bytes;
                size_t pos = 0;
                while (pos < total) {
                    size_t next = std::min<size_t>(total, pos + kChunk);
                    if (next < total) {
                        const uintptr_t p0_addr = reinterpret_cast<uintptr_t>(p0);
                        const uintptr_t aligned_addr = (p0_addr + next) & ~(kAlign - 1ULL);
                        if (aligned_addr > p0_addr + pos) {
                            next = static_cast<size_t>(aligned_addr - p0_addr);
                        }
                    }
                    uint8_t* dst = p0 + pos;
                    const size_t len = next - pos;
                    noaux_tasks.emplace_back([dst, len]() {
                        nt_zero_bytes(dst, len);
                        nt_sfence();
                    });
                    pos = next;
                }
            }
        }
        imp.host_pool.run_tasks(noaux_tasks);
        if (prof_vm) {
            prof_tail_ms = elapsed_ms_since(t_tl0, SteadyClock::now());
        }
        if (greedy_err.load(std::memory_order_relaxed) != 0U) {
            throw std::runtime_error("Response violates greedy argmax/tie-break in CUDA batch witness");
        }
        AZKP_CUDA_CHECK(cudaStreamSynchronize(imp.compute_stream));
        AZKP_CUDA_CHECK(cudaStreamSynchronize(imp.d2h_stream));
        stream_guard.active = false;
        emit_vm_profile();
        return bus;
    }

    // Pool 3A (Compact GPU RMSNorm 2D download): runs BEFORE dlX so bg_resize[0/1] stay hidden!
    {
        const auto t_nrm0 = prof_vm ? SteadyClock::now() : SteadyClock::time_point{};
        if (norm_single_stage) {
            AZKP_CUDA_CHECK(cudaStreamWaitEvent(imp.d2h_stream, imp.ev_comp_done[1], 0));
            AZKP_CUDA_CHECK(cudaMemcpyAsync(
                imp.h_stage[0].ptr, imp.d_stage[0].ptr, norm_pack_bytes, cudaMemcpyDeviceToHost, imp.d2h_stream));
            AZKP_CUDA_CHECK(cudaStreamSynchronize(imp.d2h_stream));
            const uint8_t* hp = imp.h_stage[0].ptr;
            std::memcpy(bus.sigma_part.data(), hp,                               norm_t * sizeof(uint64_t));
            std::memcpy(bus.sigma_grp.data(),  hp + norm_sp_b + norm_gt_b * 0ULL, grp_t * sizeof(uint64_t));
            std::memcpy(bus.h_half.data(),     hp + norm_sp_b + norm_gt_b * 1ULL, grp_t * sizeof(uint64_t));
            std::memcpy(bus.b_odd.data(),      hp + norm_sp_b + norm_gt_b * 2ULL, grp_t * sizeof(uint64_t));
            std::memcpy(bus.rem_inv.data(),    hp + norm_sp_b + norm_gt_b * 3ULL, grp_t * sizeof(uint64_t));
            std::memcpy(bus.Sigma_grp.data(),  hp + norm_sp_b + norm_gt_b * 4ULL, grp_t * sizeof(uint64_t));
            std::memcpy(bus.r_inv.data(),      hp + norm_sp_b + norm_gt_b * 5ULL, grp_t * sizeof(uint64_t));
        } else {
            imp.d_sg_ext_cache.ensure(grp_ext);
            imp.d_ri_cache.ensure(grp_t);
            const uint32_t grp_ext_blocks = static_cast<uint32_t>((grp_ext + 255ULL) / 256ULL);
            kernel_dense_norm_init_grp<<<grp_ext_blocks, 256, 0, imp.compute_stream>>>(
                tier.G_norm, T, imp.d_eps_scaled.ptr, imp.d_sg_ext_cache.ptr);
            AZKP_CUDA_CHECK(cudaGetLastError());

            const uint32_t u_batch = static_cast<uint32_t>(std::clamp<size_t>(
                (imp.stage_cap_bytes - 512ULL) / std::max<size_t>(static_cast<size_t>(T) * sizeof(uint64_t), 1ULL),
                1ULL, static_cast<size_t>(tier.B_norm)));
            imp.ensure_stage(static_cast<size_t>(u_batch) * T * sizeof(uint64_t));
            // Wait for any in-flight G8 idle-complement D2H reads of d_stage[0] before overwriting it.
            AZKP_CUDA_CHECK(cudaStreamWaitEvent(imp.compute_stream, imp.ev_d2h_done[0], 0));
            for (uint32_t u_off = 0U; u_off < tier.B_norm; u_off += u_batch) {
                const uint32_t u_cnt = std::min<uint32_t>(u_batch, tier.B_norm - u_off);
                kernel_dense_norm_slot_part_compact<<<dim3(T, u_cnt), D, 0, imp.compute_stream>>>(
                    u_off, u_cnt, tier.B_norm, tier.G_norm, T, D,
                    imp.d_is_real_norm.ptr, imp.d_src_norm.ptr, imp.d_grp_id.ptr, imp.d_valid_norm_col.ptr,
                    imp.d_X.ptr, reinterpret_cast<uint64_t*>(imp.d_stage[0].ptr), imp.d_sg_ext_cache.ptr,
                    strict_g8 ? 0U : 1U);
                AZKP_CUDA_CHECK(cudaGetLastError());
                AZKP_CUDA_CHECK(cudaMemcpyAsync(
                    bus.sigma_part.data() + static_cast<size_t>(u_off) * T, imp.d_stage[0].ptr,
                    static_cast<size_t>(u_cnt) * T * sizeof(uint64_t), cudaMemcpyDeviceToHost, imp.compute_stream));
                AZKP_CUDA_CHECK(cudaStreamSynchronize(imp.compute_stream));
            }
            AZKP_CUDA_CHECK(cudaEventRecord(imp.ev_comp_done[0], imp.compute_stream));
            imp.download_large_pinned(imp.d_sg_ext_cache.ptr, bus.Sigma_grp.data(), grp_t * sizeof(uint64_t), imp.ev_comp_done[0]);

            const uint32_t g_batch = static_cast<uint32_t>(std::clamp<size_t>(
                (imp.stage_cap_bytes - 1024ULL) / std::max<size_t>(static_cast<size_t>(T) * 32ULL, 1ULL),
                1ULL, static_cast<size_t>(tier.G_norm)));
            const size_t gt_b = align_up_256(static_cast<size_t>(g_batch) * T * sizeof(uint64_t));
            imp.ensure_stage(gt_b * 4ULL);
            for (uint32_t g_off = 0U; g_off < tier.G_norm; g_off += g_batch) {
                const uint32_t g_cnt = std::min<uint32_t>(g_batch, tier.G_norm - g_off);
                uint8_t* dp = imp.d_stage[0].ptr;
                const size_t cnt_gt = static_cast<size_t>(g_cnt) * T;
                const uint32_t grp_blocks = static_cast<uint32_t>((cnt_gt + 255ULL) / 256ULL);
                kernel_dense_norm_grp_inv<<<grp_blocks, 256, 0, imp.compute_stream>>>(
                    g_off, g_cnt, tier.G_norm, T, imp.d_num_scale.ptr, imp.d_sg_ext_cache.ptr,
                    reinterpret_cast<uint64_t*>(dp),
                    reinterpret_cast<uint64_t*>(dp + gt_b),
                    reinterpret_cast<uint64_t*>(dp + gt_b * 2ULL),
                    imp.d_ri_cache.ptr,
                    reinterpret_cast<uint64_t*>(dp + gt_b * 3ULL));
                AZKP_CUDA_CHECK(cudaGetLastError());
                AZKP_CUDA_CHECK(cudaMemcpyAsync(
                    imp.h_stage[0].ptr, dp, gt_b * 3ULL + cnt_gt * sizeof(uint64_t),
                    cudaMemcpyDeviceToHost, imp.compute_stream));
                AZKP_CUDA_CHECK(cudaStreamSynchronize(imp.compute_stream));
                const size_t off_gt = static_cast<size_t>(g_off) * T;
                std::memcpy(bus.sigma_grp.data() + off_gt, imp.h_stage[0].ptr, cnt_gt * sizeof(uint64_t));
                std::memcpy(bus.h_half.data()    + off_gt, imp.h_stage[0].ptr + gt_b, cnt_gt * sizeof(uint64_t));
                std::memcpy(bus.b_odd.data()     + off_gt, imp.h_stage[0].ptr + gt_b * 2ULL, cnt_gt * sizeof(uint64_t));
                std::memcpy(bus.rem_inv.data()   + off_gt, imp.h_stage[0].ptr + gt_b * 3ULL, cnt_gt * sizeof(uint64_t));
            }
            AZKP_CUDA_CHECK(cudaEventRecord(imp.ev_comp_done[0], imp.compute_stream));
            imp.download_large_pinned(imp.d_ri_cache.ptr, bus.r_inv.data(), grp_t * sizeof(uint64_t), imp.ev_comp_done[0]);
        }
        if (prof_vm) {
            prof_norm_d2h_ms = elapsed_ms_since(t_nrm0, SteadyClock::now());
        }
    }

    // Pool 4A (Compact GPU Attention + 19 GPU-derived arrays) runs BEFORE dlX!
    // Reads d_X directly on GPU while the host prepares witness buffers.
    // When !strict_g8, only active attention heads execute on GPU & transfer over PCIe;
    // idle heads are materialized with bit-exact canonical constants in the host tail pass.
    // (Q_attn, K_attn, V_attn, Q_hat are expanded right after dlX in the unified host-X work-stealing pass.)
    {
        const auto t_at0 = prof_vm ? SteadyClock::now() : SteadyClock::time_point{};
        const uint32_t attn_gpu_total =
            strict_g8 ? tier.B_attn : static_cast<uint32_t>(imp.h_active_attn_heads.size());
        const uint32_t* d_attn_indices = strict_g8 ? nullptr : imp.d_active_attn_heads.ptr;
        if (attn_gpu_total > 0U) {
        const size_t bytes_per_head =
            static_cast<size_t>(T) * T * 8ULL +
            static_cast<size_t>(T) * D * 8ULL +
            static_cast<size_t>(T) * 20ULL;
        size_t target_batch_bytes = imp.stage_cap_bytes - 2048ULL;
        if (!strict_g8 && bytes_per_head * 64ULL <= (32ULL << 20)) {
            target_batch_bytes = std::min<size_t>(target_batch_bytes, 32ULL << 20);
        }
        const uint32_t h_batch = static_cast<uint32_t>(std::clamp<size_t>(
            target_batch_bytes / std::max<size_t>(bytes_per_head, 1ULL),
            1ULL,
            static_cast<size_t>(attn_gpu_total)));

        struct AttnStageLayout {
            size_t acc, max, sum, peak, bytes;
        };
        auto attn_stage_layout = [&](uint32_t heads) -> AttnStageLayout {
            const size_t rows = static_cast<size_t>(heads) * T;
            const size_t acc = align_up_256(rows * T * sizeof(int64_t));
            const size_t max = acc + align_up_256(rows * D * sizeof(int64_t));
            const size_t t8 = align_up_256(rows * sizeof(int64_t));
            const size_t peak = max + 2ULL * t8;
            return {acc, max, max + t8, peak, peak + align_up_256(rows * sizeof(uint32_t))};
        };
        imp.ensure_stage(attn_stage_layout(h_batch).bytes);

        const int32_t* __restrict__ exp18_lut = imp.h_exp18_lut.data();
        int prev_slot = -1;
        uint32_t prev_off = 0U, prev_cnt = 0U;
        int cur_slot = 0;

        auto drain_attn_compact = [&]() {
            if (prev_slot < 0) return;
            bg_guard.wait_slot(0);
            AZKP_CUDA_CHECK(cudaEventSynchronize(imp.ev_d2h_done[prev_slot]));
            const uint8_t* hp = imp.h_stage[prev_slot].ptr;
            const auto layout = attn_stage_layout(prev_cnt);
            const auto* s_dot  = reinterpret_cast<const int64_t*>(hp);
            const auto* s_Acca = reinterpret_cast<const int64_t*>(hp + layout.acc);
            const auto* s_mm   = reinterpret_cast<const int64_t*>(hp + layout.max);
            const auto* s_Za   = reinterpret_cast<const int64_t*>(hp + layout.sum);
            const auto* s_jp   = reinterpret_cast<const uint32_t*>(hp + layout.peak);
            const uint32_t off0 = prev_off;
            const uint32_t cnt0 = prev_cnt;
            const size_t td_n = static_cast<size_t>(T) * D;
            const size_t tt_n = static_cast<size_t>(T) * T;

            auto run_out_heads = [&](uint32_t hl_b, uint32_t hl_e) {
                alignas(64) int32_t  b_oa[128];
                alignas(64) uint64_t b_rem[128];
                for (uint32_t hl = hl_b; hl < hl_e; ++hl) {
                    const size_t h = strict_g8
                                         ? (static_cast<size_t>(off0) + hl)
                                         : static_cast<size_t>(imp.h_active_attn_heads[off0 + hl]);
                    const size_t td_h = h * td_n;
                    const int64_t* __restrict__ acc_h = s_Acca + static_cast<size_t>(hl) * td_n;
                    for (uint32_t t = 0U; t < T; ++t) {
                        const size_t td_t = static_cast<size_t>(t) * D;
                        const size_t ht_loc = static_cast<size_t>(hl) * T + t;
                        const size_t ht_glob = h * T + t;

                        const int64_t z_sum = s_Za[ht_loc];
                        bus.m_max[ht_glob]  = s_mm[ht_loc];
                        bus.Z_attn[ht_glob] = z_sum;
                        bus.j_peak[ht_glob] = s_jp[ht_loc];

                        const uint64_t denom = static_cast<uint64_t>(2LL * z_sum);
                        const int64_t bias_z = ((1LL << 24) + 1LL) * z_sum;
                        const int64_t* __restrict__ acc_src = acc_h + td_t;
#if defined(__SIZEOF_INT128__)
                        if (denom >= 2ULL) {
                            const uint64_t q_inv = (~uint64_t{0}) / denom;
                            for (uint32_t c = 0U; c < D; ++c) {
                                const uint64_t num = static_cast<uint64_t>(2LL * acc_src[c] + bias_z);
                                uint64_t ot = static_cast<uint64_t>(
                                    (static_cast<unsigned __int128>(num) * static_cast<unsigned __int128>(q_inv)) >> 64U);
                                uint64_t rem = num - ot * denom;
                                if (rem >= denom) {
                                    ++ot;
                                    rem -= denom;
                                }
                                b_rem[c] = rem;
                                b_oa[c] = static_cast<int32_t>(static_cast<int64_t>(ot) - (1LL << 23));
                            }
                        } else
#endif
                        {
                            for (uint32_t c = 0U; c < D; ++c) {
                                const uint64_t num = static_cast<uint64_t>(2LL * acc_src[c] + bias_z);
                                const uint64_t ot = num / denom;
                                b_rem[c] = num - denom * ot;
                                b_oa[c] = static_cast<int32_t>(static_cast<int64_t>(ot) - (1LL << 23));
                            }
                        }
                        nt_store_i64_row(bus.Acc_attn.data() + td_h + td_t, acc_src, D);
                        nt_store_i32_row(bus.O_attn.data()   + td_h + td_t, b_oa,    D);
                        nt_store_u64_row(bus.rem_attn.data() + td_h + td_t, b_rem,   D);
                    }
                }
                nt_sfence();
            };

            auto run_tt_geom_heads = [&](uint32_t hl_b, uint32_t hl_e) {
                constexpr uint32_t JB = 64U;
                alignas(64) uint32_t b_mw[JB], b_bo[JB], b_di[JB], b_do[JB];
                for (uint32_t hl = hl_b; hl < hl_e; ++hl) {
                    const size_t h = strict_g8
                                         ? (static_cast<size_t>(off0) + hl)
                                         : static_cast<size_t>(imp.h_active_attn_heads[off0 + hl]);
                    const int64_t w_swa = static_cast<int64_t>(m.W_swa[h]);
                    for (uint32_t t = 0U; t < T; ++t) {
                        const size_t tt_glob = (h * T + t) * T;
                        for (uint32_t j0 = 0U; j0 < T; j0 += JB) {
                            const uint32_t jn = std::min<uint32_t>(JB, T - j0);
                            for (uint32_t k = 0U; k < jn; ++k) {
                                const int64_t diff = static_cast<int64_t>(t) - static_cast<int64_t>(j0 + k);
                                const uint32_t i_causal = (diff >= 0LL) ? 1U : 0U;
                                const uint32_t m_win = (diff >= 0LL && diff < w_swa) ? 1U : 0U;
                                const uint32_t b_out_v = i_causal - m_win;
                                b_mw[k] = m_win;
                                b_bo[k] = b_out_v;
                                b_di[k] = m_win ? static_cast<uint32_t>(w_swa - 1LL - diff) : 0U;
                                b_do[k] = b_out_v ? static_cast<uint32_t>(diff - w_swa) : 0U;
                            }
                            const size_t go = tt_glob + j0;
                            nt_store_u32_row(bus.M_win.data() + go, b_mw, jn);
                            if (!minimal_online_bus) {
                                nt_store_u32_row(bus.b_out.data() + go, b_bo, jn);
                            }
                            nt_store_u32_row(bus.d_in.data()  + go, b_di, jn);
                            nt_store_u32_row(bus.d_out.data() + go, b_do, jn);
                        }
                    }
                }
                nt_sfence();
            };

            auto run_tt_exp_heads = [&](uint32_t hl_b, uint32_t hl_e) {
                constexpr uint32_t JB = 64U;
                alignas(64) uint32_t b_bb[JB], b_ui[JB], b_re[JB], b_mk[JB], b_ea[JB];
                alignas(64) int64_t  b_sqk[JB], b_rqk[JB], b_ud[JB], b_db[JB];
                for (uint32_t hl = hl_b; hl < hl_e; ++hl) {
                    const size_t h = strict_g8
                                         ? (static_cast<size_t>(off0) + hl)
                                         : static_cast<size_t>(imp.h_active_attn_heads[off0 + hl]);
                    const int64_t w_swa = static_cast<int64_t>(m.W_swa[h]);
                    const int64_t* __restrict__ dot_h = s_dot + static_cast<size_t>(hl) * tt_n;
                    for (uint32_t t = 0U; t < T; ++t) {
                        const int64_t mm = s_mm[static_cast<size_t>(hl) * T + t];
                        const size_t tt_glob = (h * T + t) * T;
                        const int64_t* __restrict__ dot_row = dot_h + static_cast<size_t>(t) * T;
                        for (uint32_t j0 = 0U; j0 < T; j0 += JB) {
                            const uint32_t jn = std::min<uint32_t>(JB, T - j0);
                            for (uint32_t k = 0U; k < jn; ++k) {
                                const uint32_t j = j0 + k;
                                const int64_t diff = static_cast<int64_t>(t) - static_cast<int64_t>(j);
                                const uint32_t m_win = (diff >= 0LL && diff < w_swa) ? 1U : 0U;
                                const int64_t dot = dot_row[j];
                                const int64_t s_qk = (dot + Q12_HALF) >> Q12_SHIFT;
                                const int64_t r_qk = (dot + Q12_HALF) - (s_qk << Q12_SHIFT);
                                const int64_t ud = m_win ? (mm - s_qk) : 0LL;
                                const uint32_t bb = (ud >= 65536LL) ? 1U : 0U;
                                const uint32_t ui = bb ? 0U : static_cast<uint32_t>(ud);
                                const int64_t db = bb ? (ud - 65536LL) : 0LL;
                                const uint32_t rexp = static_cast<uint32_t>(exp18_lut[ui]);
                                const uint32_t mk = m_win * (1U - bb);
                                b_sqk[k] = s_qk;
                                b_rqk[k] = r_qk;
                                b_ud[k]  = ud;
                                b_bb[k]  = bb;
                                b_ui[k]  = ui;
                                b_db[k]  = db;
                                b_re[k]  = rexp;
                                b_mk[k]  = mk;
                                b_ea[k]  = mk * rexp;
                            }
                            const size_t go = tt_glob + j0;
                            nt_store_i64_row(bus.S_qk.data()    + go, b_sqk, jn);
                            nt_store_i64_row(bus.r_qk.data()    + go, b_rqk, jn);
                            nt_store_i64_row(bus.u_diff.data()  + go, b_ud,  jn);
                            nt_store_u32_row(bus.b_big.data()   + go, b_bb,  jn);
                            nt_store_u32_row(bus.u_idx.data()   + go, b_ui,  jn);
                            nt_store_i64_row(bus.d_big.data()   + go, b_db,  jn);
                            nt_store_u32_row(bus.raw_exp.data() + go, b_re,  jn);
                            if (!minimal_online_bus) {
                                nt_store_u32_row(bus.m_keep.data() + go, b_mk, jn);
                            }
                            nt_store_u32_row(bus.E_attn.data()  + go, b_ea,  jn);
                        }
                    }
                }
                nt_sfence();
            };

            if (cnt0 >= 16U) {
                const uint32_t ch_td_hp = static_cast<uint32_t>(std::max<size_t>(
                    1ULL, (2ULL << 20) / std::max<size_t>(td_n * sizeof(int32_t), 1ULL)));
                const uint32_t ch_tt_u32_hp = static_cast<uint32_t>(std::max<size_t>(
                    1ULL, (2ULL << 20) / std::max<size_t>(tt_n * sizeof(uint32_t), 1ULL)));
                const uint32_t ch_tt_i64_hp = static_cast<uint32_t>(std::max<size_t>(
                    1ULL, (2ULL << 20) / std::max<size_t>(tt_n * sizeof(int64_t), 1ULL)));
                // Ensure >= 48 tasks across all 3 groups on T=64 & SMALL while preserving exact 2 MiB
                // hugepage boundaries on T>=256 (where ch_tt_i64_hp <= cnt0 / 24 naturally!).
                const uint32_t ch_tt_i64 = std::min<uint32_t>(ch_tt_i64_hp, std::max<uint32_t>(1U, cnt0 / 24U));
                const uint32_t ch_tt_u32 = std::min<uint32_t>(ch_tt_u32_hp, std::max<uint32_t>(1U, cnt0 / 16U));
                const uint32_t ch_td     = std::min<uint32_t>(ch_td_hp,     std::max<uint32_t>(1U, cnt0 / 16U));

                std::vector<std::function<void()>> tasks;
                tasks.reserve(96);
                for (uint32_t hb = 0U; hb < cnt0; hb += ch_tt_i64) {
                    const uint32_t he = std::min<uint32_t>(cnt0, hb + ch_tt_i64);
                    tasks.emplace_back([&, hb, he]() { run_tt_exp_heads(hb, he); });
                }
                for (uint32_t hb = 0U; hb < cnt0; hb += ch_tt_u32) {
                    const uint32_t he = std::min<uint32_t>(cnt0, hb + ch_tt_u32);
                    tasks.emplace_back([&, hb, he]() { run_tt_geom_heads(hb, he); });
                }
                for (uint32_t hb = 0U; hb < cnt0; hb += ch_td) {
                    const uint32_t he = std::min<uint32_t>(cnt0, hb + ch_td);
                    tasks.emplace_back([&, hb, he]() { run_out_heads(hb, he); });
                }
                imp.host_pool.run_tasks(tasks);
            } else {
                const size_t total_ht = static_cast<size_t>(cnt0) * T;
                imp.host_pool.parallel_for(total_ht, [&](size_t ib, size_t ie) {
                    constexpr uint32_t JB = 64U;
                    alignas(64) int32_t  b_oa[128];
                    alignas(64) uint64_t b_rem[128];
                    alignas(64) uint32_t b_mw[JB], b_bo[JB], b_di[JB], b_do[JB];
                    alignas(64) uint32_t b_bb[JB], b_ui[JB], b_re[JB], b_mk[JB], b_ea[JB];
                    alignas(64) int64_t  b_sqk[JB], b_rqk[JB], b_ud[JB], b_db[JB];

                    for (size_t idx = ib; idx < ie; ++idx) {
                        const size_t hl = idx / T;
                        const uint32_t t = static_cast<uint32_t>(idx - hl * T);
                        const size_t h = strict_g8
                                             ? (static_cast<size_t>(off0) + hl)
                                             : static_cast<size_t>(imp.h_active_attn_heads[off0 + hl]);
                        const int64_t w_swa = static_cast<int64_t>(m.W_swa[h]);
                        const size_t td_h = h * td_n;
                        const size_t td_t = static_cast<size_t>(t) * D;
                        const size_t ht_loc = hl * T + t;
                        const size_t ht_glob = h * T + t;

                        const int64_t mm = s_mm[ht_loc];
                        const int64_t z_sum = s_Za[ht_loc];
                        bus.m_max[ht_glob]  = mm;
                        bus.Z_attn[ht_glob] = z_sum;
                        bus.j_peak[ht_glob] = s_jp[ht_loc];

                        const uint64_t denom = static_cast<uint64_t>(2LL * z_sum);
                        const int64_t bias_z = ((1LL << 24) + 1LL) * z_sum;
                        const int64_t* __restrict__ acc_src = s_Acca + hl * td_n + td_t;
                        for (uint32_t c = 0U; c < D; ++c) {
                            const uint64_t num = static_cast<uint64_t>(2LL * acc_src[c] + bias_z);
                            const uint64_t ot = num / denom;
                            b_rem[c] = num - denom * ot;
                            b_oa[c] = static_cast<int32_t>(static_cast<int64_t>(ot) - (1LL << 23));
                        }
                        nt_store_i64_row(bus.Acc_attn.data() + td_h + td_t, acc_src, D);
                        nt_store_i32_row(bus.O_attn.data()   + td_h + td_t, b_oa,    D);
                        nt_store_u64_row(bus.rem_attn.data() + td_h + td_t, b_rem,   D);

                        const size_t tt_glob = ht_glob * T;
                        const int64_t* __restrict__ dot_row = s_dot + hl * tt_n + static_cast<size_t>(t) * T;
                        for (uint32_t j0 = 0U; j0 < T; j0 += JB) {
                            const uint32_t jn = std::min<uint32_t>(JB, T - j0);
                            for (uint32_t k = 0U; k < jn; ++k) {
                                const uint32_t j = j0 + k;
                                const int64_t diff = static_cast<int64_t>(t) - static_cast<int64_t>(j);
                                const uint32_t i_causal = (diff >= 0LL) ? 1U : 0U;
                                const uint32_t m_win = (diff >= 0LL && diff < w_swa) ? 1U : 0U;
                                const uint32_t b_out_v = i_causal - m_win;
                                const int64_t dot = dot_row[j];
                                const int64_t s_qk = (dot + Q12_HALF) >> Q12_SHIFT;
                                const int64_t r_qk = (dot + Q12_HALF) - (s_qk << Q12_SHIFT);
                                const int64_t ud = m_win ? (mm - s_qk) : 0LL;
                                const uint32_t bb = (ud >= 65536LL) ? 1U : 0U;
                                const uint32_t ui = bb ? 0U : static_cast<uint32_t>(ud);
                                const int64_t db = bb ? (ud - 65536LL) : 0LL;
                                const uint32_t rexp = static_cast<uint32_t>(exp18_lut[ui]);
                                const uint32_t mk = m_win * (1U - bb);
                                b_mw[k]  = m_win;
                                b_bo[k]  = b_out_v;
                                b_di[k]  = m_win ? static_cast<uint32_t>(w_swa - 1LL - diff) : 0U;
                                b_do[k]  = b_out_v ? static_cast<uint32_t>(diff - w_swa) : 0U;
                                b_sqk[k] = s_qk;
                                b_rqk[k] = r_qk;
                                b_ud[k]  = ud;
                                b_bb[k]  = bb;
                                b_ui[k]  = ui;
                                b_db[k]  = db;
                                b_re[k]  = rexp;
                                b_mk[k]  = mk;
                                b_ea[k]  = mk * rexp;
                            }
                            const size_t go = tt_glob + j0;
                            nt_store_u32_row(bus.M_win.data()   + go, b_mw,  jn);
                            if (!minimal_online_bus) {
                                nt_store_u32_row(bus.b_out.data() + go, b_bo, jn);
                            }
                            nt_store_u32_row(bus.d_in.data()    + go, b_di,  jn);
                            nt_store_u32_row(bus.d_out.data()   + go, b_do,  jn);
                            nt_store_i64_row(bus.S_qk.data()    + go, b_sqk, jn);
                            nt_store_i64_row(bus.r_qk.data()    + go, b_rqk, jn);
                            nt_store_i64_row(bus.u_diff.data()  + go, b_ud,  jn);
                            nt_store_u32_row(bus.b_big.data()   + go, b_bb,  jn);
                            nt_store_u32_row(bus.u_idx.data()   + go, b_ui,  jn);
                            nt_store_i64_row(bus.d_big.data()   + go, b_db,  jn);
                            nt_store_u32_row(bus.raw_exp.data() + go, b_re,  jn);
                            if (!minimal_online_bus) {
                                nt_store_u32_row(bus.m_keep.data() + go, b_mk, jn);
                            }
                            nt_store_u32_row(bus.E_attn.data()  + go, b_ea,  jn);
                        }
                    }
                    nt_sfence();
                });
            }
            prev_slot = -1;
        };

        for (uint32_t h_off = 0U; h_off < attn_gpu_total; h_off += h_batch) {
            const uint32_t h_cnt = std::min<uint32_t>(h_batch, attn_gpu_total - h_off);
            const auto layout = attn_stage_layout(h_cnt);
            if (prev_slot == cur_slot) drain_attn_compact();
            AZKP_CUDA_CHECK(cudaStreamWaitEvent(imp.compute_stream, imp.ev_d2h_done[cur_slot], 0));
            uint8_t* dp = imp.d_stage[cur_slot].ptr;

            if (D == 128U) {
                kernel_dense_attn_compact<128U><<<dim3(T, h_cnt), 256, 0, imp.compute_stream>>>(
                    h_off, h_cnt, tier.B_attn, T, imp.d_src_Q.ptr, imp.d_src_K.ptr, imp.d_src_V.ptr,
                    imp.d_q_scale.ptr, imp.d_W_swa.ptr, imp.d_exp18_lut.ptr, imp.d_X.ptr,
                    reinterpret_cast<int64_t*>(dp),
                    reinterpret_cast<int64_t*>(dp + layout.max),
                    reinterpret_cast<uint32_t*>(dp + layout.peak),
                    reinterpret_cast<int64_t*>(dp + layout.sum),
                    reinterpret_cast<int64_t*>(dp + layout.acc),
                    d_attn_indices);
            } else {
                kernel_dense_attn_compact<16U><<<dim3(T, h_cnt), 128, 0, imp.compute_stream>>>(
                    h_off, h_cnt, tier.B_attn, T, imp.d_src_Q.ptr, imp.d_src_K.ptr, imp.d_src_V.ptr,
                    imp.d_q_scale.ptr, imp.d_W_swa.ptr, imp.d_exp18_lut.ptr, imp.d_X.ptr,
                    reinterpret_cast<int64_t*>(dp),
                    reinterpret_cast<int64_t*>(dp + layout.max),
                    reinterpret_cast<uint32_t*>(dp + layout.peak),
                    reinterpret_cast<int64_t*>(dp + layout.sum),
                    reinterpret_cast<int64_t*>(dp + layout.acc),
                    d_attn_indices);
            }
            AZKP_CUDA_CHECK(cudaGetLastError());

            AZKP_CUDA_CHECK(cudaEventRecord(imp.ev_comp_done[cur_slot], imp.compute_stream));
            AZKP_CUDA_CHECK(cudaStreamWaitEvent(imp.d2h_stream, imp.ev_comp_done[cur_slot], 0));
            AZKP_CUDA_CHECK(cudaMemcpyAsync(
                imp.h_stage[cur_slot].ptr, dp, layout.bytes, cudaMemcpyDeviceToHost, imp.d2h_stream));
            AZKP_CUDA_CHECK(cudaEventRecord(imp.ev_d2h_done[cur_slot], imp.d2h_stream));

            drain_attn_compact();
            prev_slot = cur_slot;
            prev_off = h_off;
            prev_cnt = h_cnt;
            cur_slot ^= 1;
        }
        drain_attn_compact();
        }
        if (prof_vm) {
            prof_attn_gpu_ms = elapsed_ms_since(t_at0, SteadyClock::now());
        }
    }

    // bus.X is an UninitVector (allocated in O(1)); download d_X (active ranges only when !strict_g8)!
    {
        const auto t_xd0 = prof_vm ? SteadyClock::now() : SteadyClock::time_point{};
        if (strict_g8) {
            imp.download_large_pinned(imp.d_X.ptr, bus.X.data(), x_elems * sizeof(int32_t), nullptr);
        } else {
            imp.download_ranges_pinned(
                imp.d_X.ptr, bus.X.data(),
                build_byte_ranges(imp.active_x_d2h_ranges, x_drawer_bytes),
                nullptr);
        }
        if (prof_vm) {
            prof_x_d2h_ms = elapsed_ms_since(t_xd0, SteadyClock::now());
        }
    }

    // Unified Hugepage-Aligned Dynamic Work-Stealing Dispatch over ALL bus.X-dependent host pools:
    //   1. LinearPool Stage 2 (full witness bus)
    //   2. Pool 1B Greedy (Z_logit, delta_greedy, z_star)
    //   3. Pool 3C SwiGLU (U_gate, V_up, S_silu, Y_swiglu)
    //   4. Pool 3A RMSNorm 3D (U_norm, U_eff, N_mid, Y_norm, r_slot)
    //   5. Pool 3B RoPE (U_rope, Y_rope, q_rot..s_rot)
    //   6. Pool 4B Attention Q/K/V/Q_hat
    //   7. When !strict_g8: 2 MiB-aligned single-stream bulk zero/fill/template-copy tasks for all idle runs!
    // ONE single barrier, 0 cross-VMA hugepage collisions, 0 WCB thrashing, 100% branchless G8-safe when strict_g8!
    bg_guard.wait_slot(0);
    {
        const auto t_tl0 = prof_vm ? SteadyClock::now() : SteadyClock::time_point{};
        const size_t td_n = static_cast<size_t>(T) * D;
        const size_t tt_n = static_cast<size_t>(T) * T;
        const uint32_t half = D >> 1U;
        const size_t th_n = static_cast<size_t>(T) * half;
        const uint32_t s_logit_base = tier.S_cap - tok.B_V;
        const uint8_t* __restrict__ valid_v = tok.valid_vocab.data();
        const int32_t* __restrict__ cos_lut = imp.h_cos_lut.data();
        const int32_t* __restrict__ sin_lut = imp.h_sin_lut.data();
        const int32_t* __restrict__ silu_lut = imp.h_silu_lut.data();
        std::atomic<uint32_t> greedy_err{0U};

        auto run_lin2_slice = [&](size_t u_begin, size_t u_end) {
            if (use_resident_acc) {
                alignas(64) int64_t tmp_z[128];
                alignas(64) int32_t tmp_y[128];
                for (size_t u = u_begin; u < u_end; ++u) {
                    const size_t u_base = u * td_n;
                    int32_t* __restrict__ res_u = bus.Res_lin.data() + u_base;
                    int64_t* __restrict__ z_u   = bus.Z_lin.data()   + u_base;
                    int32_t* __restrict__ y_u   = bus.Y_lin.data()   + u_base;
                    const int64_t re = static_cast<int64_t>(m.res_en[u]);
                    const int32_t* __restrict__ beta_u = m.beta.data() + u * D;
                    const int32_t* __restrict__ res_slot_base = bus.X.data() + static_cast<size_t>(m.src_res[u]) * td_n;
                    const int32_t* __restrict__ q_u = bus.Q_lin.data() + u_base;
                    for (uint32_t t = 0U; t < T; ++t) {
                        const size_t td = static_cast<size_t>(t) * D;
                        const int32_t* __restrict__ rsrc  = res_slot_base + td;
                        const int32_t* __restrict__ q_row = q_u + td;
                        for (uint32_t c = 0U; c < D; ++c) {
                            const int64_t z = static_cast<int64_t>(q_row[c]) + static_cast<int64_t>(beta_u[c]) +
                                              re * static_cast<int64_t>(rsrc[c]);
                            tmp_z[c] = z;
                            tmp_y[c] = static_cast<int32_t>(clamp_int24(z));
                        }
                        nt_store_i32_row(res_u + td, rsrc,  D);
                        nt_store_i64_row(z_u   + td, tmp_z, D);
                        nt_store_i32_row(y_u   + td, tmp_y, D);
                    }
                }
            } else {
                alignas(64) int32_t tmp_q[128];
                alignas(64) int64_t tmp_z[128];
                alignas(64) int32_t tmp_y[128];
                for (size_t u = u_begin; u < u_end; ++u) {
                    const size_t u_base = u * td_n;
                    int32_t* __restrict__ q_u   = bus.Q_lin.data()   + u_base;
                    int32_t* __restrict__ res_u = bus.Res_lin.data() + u_base;
                    int64_t* __restrict__ z_u   = bus.Z_lin.data()   + u_base;
                    int32_t* __restrict__ y_u   = bus.Y_lin.data()   + u_base;
                    const int64_t re = static_cast<int64_t>(m.res_en[u]);
                    const int32_t* __restrict__ beta_u = m.beta.data() + u * D;
                    const int32_t* __restrict__ res_slot_base = bus.X.data() + static_cast<size_t>(m.src_res[u]) * td_n;
                    const int64_t* __restrict__ acc_u = bus.Acc_lin.data() + u_base;
                    for (uint32_t t = 0U; t < T; ++t) {
                        const size_t td = static_cast<size_t>(t) * D;
                        const int32_t* __restrict__ rsrc    = res_slot_base + td;
                        const int64_t* __restrict__ acc_row = acc_u + td;
                        for (uint32_t c = 0U; c < D; ++c) {
                            const int32_t q = sat_round_shift12(acc_row[c]);
                            const int64_t z = static_cast<int64_t>(q) + static_cast<int64_t>(beta_u[c]) +
                                              re * static_cast<int64_t>(rsrc[c]);
                            tmp_q[c] = q;
                            tmp_z[c] = z;
                            tmp_y[c] = static_cast<int32_t>(clamp_int24(z));
                        }
                        nt_store_i32_row(q_u   + td, tmp_q, D);
                        nt_store_i32_row(res_u + td, rsrc,  D);
                        nt_store_i64_row(z_u   + td, tmp_z, D);
                        nt_store_i32_row(y_u   + td, tmp_y, D);
                    }
                }
            }
            nt_sfence();
        };

        auto run_attn_qkv_slice = [&](size_t h_b, size_t h_e) {
            alignas(64) int32_t b_qh[128];
            for (size_t h = h_b; h < h_e; ++h) {
                const size_t td_h = h * td_n;
                int32_t* __restrict__ qa_h = bus.Q_attn.data() + td_h;
                int32_t* __restrict__ ka_h = bus.K_attn.data() + td_h;
                int32_t* __restrict__ va_h = bus.V_attn.data() + td_h;
                int32_t* __restrict__ qh_h = bus.Q_hat.data()  + td_h;
                const int64_t qs = static_cast<int64_t>(m.q_scale[h]);
                const int32_t* __restrict__ x_q = bus.X.data() + static_cast<size_t>(m.src_Q[h]) * td_n;
                const int32_t* __restrict__ x_k = bus.X.data() + static_cast<size_t>(m.src_K[h]) * td_n;
                const int32_t* __restrict__ x_v = bus.X.data() + static_cast<size_t>(m.src_V[h]) * td_n;
                for (uint32_t t = 0U; t < T; ++t) {
                    const size_t td_t = static_cast<size_t>(t) * D;
                    const int32_t* __restrict__ q_row = x_q + td_t;
                    const int32_t* __restrict__ k_row = x_k + td_t;
                    const int32_t* __restrict__ v_row = x_v + td_t;
                    for (uint32_t c = 0U; c < D; ++c) {
                        b_qh[c] = sat_round_shift12(static_cast<int64_t>(q_row[c]) * qs);
                    }
                    nt_store_i32_row(qa_h + td_t, q_row, D);
                    nt_store_i32_row(ka_h + td_t, k_row, D);
                    nt_store_i32_row(va_h + td_t, v_row, D);
                    nt_store_i32_row(qh_h + td_t, b_qh,  D);
                }
            }
            nt_sfence();
        };

        auto run_norm_slice = [&](size_t u_b, size_t u_e) {
            alignas(64) int32_t b_ue[128], b_nm[128], b_yn[128];
            for (size_t u = u_b; u < u_e; ++u) {
                const uint32_t g = m.grp_id[u];
                const uint64_t* __restrict__ rinv_g  = bus.r_inv.data() + static_cast<size_t>(g) * T;
                uint64_t* __restrict__ rslot_u = bus.r_slot.data() + u * T;
                int32_t*  __restrict__ un_u    = bus.U_norm.data() + u * td_n;
                int32_t*  __restrict__ ue_u    = bus.U_eff.data()  + u * td_n;
                int32_t*  __restrict__ nm_u    = bus.N_mid.data()  + u * td_n;
                int32_t*  __restrict__ yn_u    = bus.Y_norm.data() + u * td_n;
                const uint32_t* __restrict__ vcol = m.valid_norm_col.data() + u * D;
                const int32_t*  __restrict__ gam  = m.gamma.data() + u * D;
                const int32_t*  __restrict__ x_src_u = bus.X.data() + static_cast<size_t>(m.src_norm[u]) * td_n;
                for (uint32_t t = 0U; t < T; ++t) {
                    const uint64_t ri = rinv_g[t];
                    const int64_t ri_s = static_cast<int64_t>(ri);
                    rslot_u[t] = ri;
                    const size_t td = static_cast<size_t>(t) * D;
                    const int32_t* __restrict__ src = x_src_u + td;
                    for (uint32_t c = 0U; c < D; ++c) {
                        const int32_t ue = static_cast<int32_t>(vcol[c]) * src[c];
                        const int32_t nm = sat_round_shift12(static_cast<int64_t>(ue) * ri_s);
                        const int32_t yn = sat_round_shift12(static_cast<int64_t>(nm) * static_cast<int64_t>(gam[c]));
                        b_ue[c] = ue;
                        b_nm[c] = nm;
                        b_yn[c] = yn;
                    }
                    nt_store_i32_row(un_u + td, src,  D);
                    nt_store_i32_row(ue_u + td, b_ue, D);
                    nt_store_i32_row(nm_u + td, b_nm, D);
                    nt_store_i32_row(yn_u + td, b_yn, D);
                }
            }
            nt_sfence();
        };

        auto run_greedy_slice = [&](size_t t_b, size_t t_e) {
            alignas(64) int64_t tmp_dg[128];
            alignas(64) int64_t zero_dg[128] = {};
            uint32_t local_err = 0U;
            // Clean 1-token sequential 2-stream NT-store; fast-path public mu_chk[t]==0 (SessionDims prompt/pad)
            for (size_t t_i = t_b; t_i < t_e; ++t_i) {
                const uint32_t t = static_cast<uint32_t>(t_i);
                const uint32_t wt = bus.win[t];
                const uint32_t wb = wt / D;
                const uint32_t wc = wt - wb * D;
                const int32_t zs = bus.X[(static_cast<size_t>(s_logit_base + wb) * T + t) * D + wc];
                bus.z_star[t] = zs;
                const int64_t zs64 = static_cast<int64_t>(zs);
                const uint32_t mu_u = bus.mu_chk[t];
                int32_t* __restrict__ zl_row = bus.Z_logit.data() + t_i * tok.V_pad;
                int64_t* __restrict__ dg_row = bus.delta_greedy.data() + t_i * tok.V_pad;
                if (mu_u == 0U) {
                    for (uint32_t b = 0U; b < tok.B_V; ++b) {
                        const uint32_t v0 = b * D;
                        const int32_t* __restrict__ src = bus.X.data() + (static_cast<size_t>(s_logit_base + b) * T + t) * D;
                        nt_store_i32_row(zl_row + v0, src,     D);
                        nt_store_i64_row(dg_row + v0, zero_dg, D);
                    }
                } else {
                    for (uint32_t b = 0U; b < tok.B_V; ++b) {
                        const uint32_t v0 = b * D;
                        const int32_t* __restrict__ src = bus.X.data() + (static_cast<size_t>(s_logit_base + b) * T + t) * D;
                        for (uint32_t c = 0U; c < D; ++c) {
                            const uint32_t v = v0 + c;
                            const int64_t m_chk = static_cast<int64_t>(valid_v[v]);
                            const int64_t i_tie = (v < wt) ? 1LL : 0LL;
                            const int64_t dg = m_chk * (zs64 - static_cast<int64_t>(src[c]) - i_tie);
                            if (dg < 0LL) local_err = 1U;
                            tmp_dg[c] = dg;
                        }
                        nt_store_i32_row(zl_row + v0, src,    D);
                        nt_store_i64_row(dg_row + v0, tmp_dg, D);
                    }
                }
            }
            if (local_err != 0U) {
                greedy_err.store(1U, std::memory_order_relaxed);
            }
            nt_sfence();
        };

        auto run_rope_slice = [&](size_t u_b, size_t u_e) {
            alignas(64) uint32_t b_qr[64], b_pr[64], b_lr[64];
            alignas(64) int32_t  b_crw[64], b_srw[64], b_crt[64], b_srt[64];
            alignas(64) int32_t  b_yr[128];
            for (size_t u = u_b; u < u_e; ++u) {
                int32_t*  __restrict__ ur_u  = bus.U_rope.data()  + u * td_n;
                int32_t*  __restrict__ yr_u  = bus.Y_rope.data()  + u * td_n;
                uint32_t* __restrict__ qr_u  = bus.q_rot.data()   + u * th_n;
                uint32_t* __restrict__ pr_u  = bus.phi_rot.data() + u * th_n;
                uint32_t* __restrict__ lr_u  = bus.lo_rot.data()  + u * th_n;
                int32_t*  __restrict__ crw_u = bus.c_raw.data()   + u * th_n;
                int32_t*  __restrict__ srw_u = bus.s_raw.data()   + u * th_n;
                int32_t*  __restrict__ crt_u = bus.c_rot.data()   + u * th_n;
                int32_t*  __restrict__ srt_u = bus.s_rot.data()   + u * th_n;
                const uint32_t* __restrict__ om = m.Omega.data() + u * half;
                const int64_t amp = static_cast<int64_t>(m.rope_amp[u]);
                const int32_t* __restrict__ x_src_u = bus.X.data() + static_cast<size_t>(m.src_rope[u]) * td_n;
                for (uint32_t t = 0U; t < T; ++t) {
                    const size_t td = static_cast<size_t>(t) * D;
                    const size_t bh = static_cast<size_t>(t) * half;
                    const int32_t* __restrict__ src = x_src_u + td;
                    for (uint32_t mi = 0U; mi < half; ++mi) {
                        const uint64_t ph = static_cast<uint64_t>(t) * static_cast<uint64_t>(om[mi]);
                        const uint32_t qr = static_cast<uint32_t>(ph >> 32ULL);
                        const uint32_t pr = static_cast<uint32_t>((ph >> 16ULL) & 0xFFFFULL);
                        const uint32_t lr = static_cast<uint32_t>(ph & 0xFFFFULL);
                        const int32_t cr_raw = cos_lut[pr];
                        const int32_t sr_raw = sin_lut[pr];
                        const int32_t cr = sat_round_shift12(static_cast<int64_t>(cr_raw) * amp);
                        const int32_t sr = sat_round_shift12(static_cast<int64_t>(sr_raw) * amp);
                        b_qr[mi]  = qr;
                        b_pr[mi]  = pr;
                        b_lr[mi]  = lr;
                        b_crw[mi] = cr_raw;
                        b_srw[mi] = sr_raw;
                        b_crt[mi] = cr;
                        b_srt[mi] = sr;
                        const int64_t ue = static_cast<int64_t>(src[2U * mi]);
                        const int64_t uo = static_cast<int64_t>(src[2U * mi + 1U]);
                        b_yr[2U * mi]      = sat_round_shift12(ue * cr - uo * sr);
                        b_yr[2U * mi + 1U] = sat_round_shift12(ue * sr + uo * cr);
                    }
                    nt_store_i32_row(ur_u  + td, src,   D);
                    nt_store_i32_row(yr_u  + td, b_yr,  D);
                    nt_store_u32_row(qr_u  + bh, b_qr,  half);
                    nt_store_u32_row(pr_u  + bh, b_pr,  half);
                    nt_store_u32_row(lr_u  + bh, b_lr,  half);
                    nt_store_i32_row(crw_u + bh, b_crw, half);
                    nt_store_i32_row(srw_u + bh, b_srw, half);
                    nt_store_i32_row(crt_u + bh, b_crt, half);
                    nt_store_i32_row(srt_u + bh, b_srt, half);
                }
            }
            nt_sfence();
        };

        auto run_swi_slice = [&](size_t u_b, size_t u_e) {
            alignas(64) int32_t b_ss[128], b_ys[128];
            for (size_t u = u_b; u < u_e; ++u) {
                const size_t base = u * td_n;
                int32_t* __restrict__ ug_u = bus.U_gate.data()   + base;
                int32_t* __restrict__ vu_u = bus.V_up.data()     + base;
                int32_t* __restrict__ ss_u = bus.S_silu.data()   + base;
                int32_t* __restrict__ ys_u = bus.Y_swiglu.data() + base;
                const int32_t* __restrict__ sg_u = bus.X.data() + static_cast<size_t>(m.src_gate[u]) * td_n;
                const int32_t* __restrict__ su_u = bus.X.data() + static_cast<size_t>(m.src_up[u]) * td_n;
                for (uint32_t t = 0U; t < T; ++t) {
                    const size_t td = static_cast<size_t>(t) * D;
                    const int32_t* __restrict__ sg = sg_u + td;
                    const int32_t* __restrict__ su = su_u + td;
                    for (uint32_t c = 0U; c < D; ++c) {
                        const int32_t ss = host_lookup_silu_fast(silu_lut, sg[c]);
                        b_ss[c] = ss;
                        b_ys[c] = sat_round_shift12(static_cast<int64_t>(ss) * static_cast<int64_t>(su[c]));
                    }
                    nt_store_i32_row(ug_u + td, sg,   D);
                    nt_store_i32_row(vu_u + td, su,   D);
                    nt_store_i32_row(ss_u + td, b_ss, D);
                    nt_store_i32_row(ys_u + td, b_ys, D);
                }
            }
            nt_sfence();
        };

        // L2-hot T x T idle attention templates (kept alive across imp.host_pool.run_tasks(tail_tasks)!)
        std::vector<uint32_t> tpl_mwin;
        std::vector<uint32_t> tpl_dout;
        std::vector<uint32_t> tpl_eattn;
        std::vector<uint32_t> tpl_bout;

        std::vector<std::function<void()>> tail_tasks;
        tail_tasks.reserve(512);
        const size_t slot_b_i32 = td_n * sizeof(int32_t);
        const size_t hp_slots = std::max<size_t>(1ULL, (2ULL << 20) / std::max<size_t>(slot_b_i32, 1ULL));
        auto round_up_mult = [](size_t v, size_t m_val) -> size_t {
            return ((std::max<size_t>(v, 1ULL) + m_val - 1ULL) / m_val) * m_val;
        };

        // Greedy (always full [0, T), exact 2 MiB-aligned token chunks)
        const size_t tok_b_i32 = static_cast<size_t>(tok.V_pad) * sizeof(int32_t);
        const size_t hp_toks = std::max<size_t>(1ULL, (2ULL << 20) / std::max<size_t>(tok_b_i32, 1ULL));
        const size_t grd_step = (T >= hp_toks * 8ULL)
                                    ? round_up_mult((static_cast<size_t>(T) + 15ULL) / 16ULL, hp_toks)
                                    : std::max<size_t>(1ULL, (static_cast<size_t>(T) + 7ULL) / 8ULL);
        for (size_t tb = 0; tb < T; tb += grd_step) {
            const size_t te = std::min<size_t>(T, tb + grd_step);
            tail_tasks.emplace_back([&, tb, te]() { run_greedy_slice(tb, te); });
        }

        if (strict_g8) {
            // Strict G8 constant-work: branchless full-container [0, N) tasks
            if (!minimal_online_bus) {
                const size_t lin_step = (tier.N_lin >= hp_slots * 16ULL)
                                            ? round_up_mult((static_cast<size_t>(tier.N_lin) + 63ULL) / 64ULL, hp_slots)
                                            : std::max<size_t>(1ULL, (static_cast<size_t>(tier.N_lin) + 15ULL) / 16ULL);
                for (size_t ub = 0; ub < tier.N_lin; ub += lin_step) {
                    const size_t ue = std::min<size_t>(tier.N_lin, ub + lin_step);
                    tail_tasks.emplace_back([&, ub, ue]() { run_lin2_slice(ub, ue); });
                }
            }
            const size_t swi_step = (tier.B_swiglu >= hp_slots * 8ULL)
                                        ? round_up_mult((static_cast<size_t>(tier.B_swiglu) + 15ULL) / 16ULL, hp_slots)
                                        : std::max<size_t>(1ULL, (static_cast<size_t>(tier.B_swiglu) + 7ULL) / 8ULL);
            for (size_t ub = 0; ub < tier.B_swiglu; ub += swi_step) {
                const size_t ue = std::min<size_t>(tier.B_swiglu, ub + swi_step);
                tail_tasks.emplace_back([&, ub, ue]() { run_swi_slice(ub, ue); });
            }
            const size_t nrm_step = (tier.B_norm >= hp_slots * 8ULL)
                                        ? round_up_mult((static_cast<size_t>(tier.B_norm) + 15ULL) / 16ULL, hp_slots)
                                        : std::max<size_t>(1ULL, (static_cast<size_t>(tier.B_norm) + 7ULL) / 8ULL);
            for (size_t ub = 0; ub < tier.B_norm; ub += nrm_step) {
                const size_t ue = std::min<size_t>(tier.B_norm, ub + nrm_step);
                tail_tasks.emplace_back([&, ub, ue]() { run_norm_slice(ub, ue); });
            }
            const size_t rop_step = (tier.B_rope >= hp_slots * 8ULL)
                                        ? round_up_mult((static_cast<size_t>(tier.B_rope) + 15ULL) / 16ULL, hp_slots)
                                        : std::max<size_t>(1ULL, (static_cast<size_t>(tier.B_rope) + 7ULL) / 8ULL);
            for (size_t ub = 0; ub < tier.B_rope; ub += rop_step) {
                const size_t ue = std::min<size_t>(tier.B_rope, ub + rop_step);
                tail_tasks.emplace_back([&, ub, ue]() { run_rope_slice(ub, ue); });
            }
            const size_t qkv_step = (tier.B_attn >= hp_slots * 4ULL)
                                        ? round_up_mult((static_cast<size_t>(tier.B_attn) + 7ULL) / 8ULL, hp_slots)
                                        : std::max<size_t>(1ULL, (static_cast<size_t>(tier.B_attn) + 7ULL) / 8ULL);
            for (size_t hb = 0; hb < tier.B_attn; hb += qkv_step) {
                const size_t he = std::min<size_t>(tier.B_attn, hb + qkv_step);
                tail_tasks.emplace_back([&, hb, he]() { run_attn_qkv_slice(hb, he); });
            }
        } else {
            // Fast !strict_g8 path:
            // (A) Active runs only for compute kernels (zero idle checks, 2 MiB-aligned chunks)
            auto push_active_runs = [&](const std::vector<std::pair<uint32_t, uint32_t>>& runs,
                                        size_t target_div,
                                        auto&& fn) {
                size_t total_act = 0;
                for (const auto& r : runs) total_act += (r.second - r.first);
                if (total_act == 0) return;
                const bool use_hp = (total_act >= hp_slots * 4ULL);
                const size_t step = use_hp
                                        ? round_up_mult((total_act + target_div - 1ULL) / target_div, hp_slots)
                                        : std::max<size_t>(1ULL, (total_act + 7ULL) / 8ULL);
                for (const auto& r : runs) {
                    size_t ub = r.first;
                    const size_t r_end = r.second;
                    while (ub < r_end) {
                        size_t ue = use_hp ? (((ub / step) + 1ULL) * step) : (ub + step);
                        if (ue <= ub) ue = ub + step;
                        ue = std::min<size_t>(r_end, ue);
                        tail_tasks.emplace_back([&fn, ub, ue]() { fn(ub, ue); });
                        ub = ue;
                    }
                }
            };

            if (!minimal_online_bus) {
                push_active_runs(imp.active_lin_runs, 64ULL, run_lin2_slice);
            }
            push_active_runs(imp.active_swi_runs, 16ULL, run_swi_slice);
            push_active_runs(imp.active_norm_runs, 16ULL, run_norm_slice);
            push_active_runs(imp.active_rope_runs, 16ULL, run_rope_slice);
            push_active_runs(imp.active_attn_runs, 8ULL, run_attn_qkv_slice);

            // (B) 2 MiB-aligned single-stream bulk zero / fill / template-copy helpers for all idle runs
            //     (1 WCB stream/core -> ~260 GB/s DDR5, 0 THP page-fault lock collisions!)
            constexpr size_t kBulkChunk = 8ULL << 20;
            constexpr size_t kBulkAlign = 2ULL << 20;

            auto push_zero_runs = [&](void* base_ptr,
                                      size_t slot_bytes,
                                      const std::vector<std::pair<uint32_t, uint32_t>>& runs) {
                if (base_ptr == nullptr || slot_bytes == 0) return;
                auto* base = static_cast<uint8_t*>(base_ptr);
                for (const auto& r : runs) {
                    uint8_t* p0 = base + static_cast<size_t>(r.first) * slot_bytes;
                    const size_t total = static_cast<size_t>(r.second - r.first) * slot_bytes;
                    size_t pos = 0;
                    while (pos < total) {
                        size_t next = std::min<size_t>(total, pos + kBulkChunk);
                        if (next < total) {
                            const uintptr_t p0_addr = reinterpret_cast<uintptr_t>(p0);
                            const uintptr_t aligned_addr = (p0_addr + next) & ~(kBulkAlign - 1ULL);
                            if (aligned_addr > p0_addr + pos) {
                                next = static_cast<size_t>(aligned_addr - p0_addr);
                            }
                        }
                        uint8_t* dst = p0 + pos;
                        const size_t len = next - pos;
                        tail_tasks.emplace_back([dst, len]() {
                            nt_zero_bytes(dst, len);
                            nt_sfence();
                        });
                        pos = next;
                    }
                }
            };

            auto push_fill_u32_runs = [&](uint32_t* base_ptr,
                                          size_t slot_elems,
                                          uint32_t val,
                                          const std::vector<std::pair<uint32_t, uint32_t>>& runs) {
                if (base_ptr == nullptr || slot_elems == 0) return;
                if (val == 0U) {
                    push_zero_runs(base_ptr, slot_elems * sizeof(uint32_t), runs);
                    return;
                }
                constexpr size_t kChunkElems = kBulkChunk / sizeof(uint32_t);
                for (const auto& r : runs) {
                    uint32_t* p0 = base_ptr + static_cast<size_t>(r.first) * slot_elems;
                    const size_t total = static_cast<size_t>(r.second - r.first) * slot_elems;
                    size_t pos = 0;
                    while (pos < total) {
                        size_t next = std::min<size_t>(total, pos + kChunkElems);
                        if (next < total) {
                            const uintptr_t p0_addr = reinterpret_cast<uintptr_t>(p0);
                            const uintptr_t cur_addr = p0_addr + pos * sizeof(uint32_t);
                            const uintptr_t aligned_addr = (p0_addr + next * sizeof(uint32_t)) & ~(kBulkAlign - 1ULL);
                            if (aligned_addr > cur_addr) {
                                next = static_cast<size_t>(aligned_addr - p0_addr) / sizeof(uint32_t);
                            }
                        }
                        uint32_t* dst = p0 + pos;
                        const size_t cnt = next - pos;
                        tail_tasks.emplace_back([dst, cnt, val]() {
                            nt_fill_u32_const(dst, cnt, val);
                            nt_sfence();
                        });
                        pos = next;
                    }
                }
            };

            auto push_fill_i64_runs = [&](int64_t* base_ptr,
                                          size_t slot_elems,
                                          int64_t val,
                                          const std::vector<std::pair<uint32_t, uint32_t>>& runs) {
                if (base_ptr == nullptr || slot_elems == 0) return;
                if (val == 0LL) {
                    push_zero_runs(base_ptr, slot_elems * sizeof(int64_t), runs);
                    return;
                }
                constexpr size_t kChunkElems = kBulkChunk / sizeof(int64_t);
                for (const auto& r : runs) {
                    int64_t* p0 = base_ptr + static_cast<size_t>(r.first) * slot_elems;
                    const size_t total = static_cast<size_t>(r.second - r.first) * slot_elems;
                    size_t pos = 0;
                    while (pos < total) {
                        size_t next = std::min<size_t>(total, pos + kChunkElems);
                        if (next < total) {
                            const uintptr_t p0_addr = reinterpret_cast<uintptr_t>(p0);
                            const uintptr_t cur_addr = p0_addr + pos * sizeof(int64_t);
                            const uintptr_t aligned_addr = (p0_addr + next * sizeof(int64_t)) & ~(kBulkAlign - 1ULL);
                            if (aligned_addr > cur_addr) {
                                next = static_cast<size_t>(aligned_addr - p0_addr) / sizeof(int64_t);
                            }
                        }
                        int64_t* dst = p0 + pos;
                        const size_t cnt = next - pos;
                        tail_tasks.emplace_back([dst, cnt, val]() {
                            nt_fill_i64_const(dst, cnt, val);
                            nt_sfence();
                        });
                        pos = next;
                    }
                }
            };

            // 1. Idle X drawers -> canonical 0
            push_zero_runs(bus.X.data(), x_drawer_bytes, imp.idle_x_d2h_ranges);

            // 2. Idle LinearPool slots -> canonical 0
            if (use_resident_acc) {
                push_zero_runs(bus.Acc_lin.data(), td_n * sizeof(int64_t), imp.idle_lin_d2h_ranges);
                if (!minimal_online_bus) {
                    push_zero_runs(bus.Q_lin.data(), td_n * sizeof(int32_t), imp.idle_lin_d2h_ranges);
                }
            }
            if (!minimal_online_bus) {
                if (!use_resident_acc) {
                    push_zero_runs(bus.Q_lin.data(), td_n * sizeof(int32_t), imp.idle_lin_runs);
                }
                push_zero_runs(bus.Res_lin.data(), td_n * sizeof(int32_t), imp.idle_lin_runs);
                push_zero_runs(bus.Z_lin.data(), td_n * sizeof(int64_t), imp.idle_lin_runs);
                push_zero_runs(bus.Y_lin.data(), td_n * sizeof(int32_t), imp.idle_lin_runs);
            }

            // 3. Idle RMSNorm slots -> U_norm/U_eff/N_mid/Y_norm = 0, r_slot[u,t] = r_inv[grp_id[u], t]
            if (!imp.idle_norm_runs.empty()) {
                push_zero_runs(bus.U_norm.data(), td_n * sizeof(int32_t), imp.idle_norm_runs);
                push_zero_runs(bus.U_eff.data(), td_n * sizeof(int32_t), imp.idle_norm_runs);
                push_zero_runs(bus.N_mid.data(), td_n * sizeof(int32_t), imp.idle_norm_runs);
                push_zero_runs(bus.Y_norm.data(), td_n * sizeof(int32_t), imp.idle_norm_runs);
                for (const auto& r : imp.idle_norm_runs) {
                    const uint32_t rb = r.first;
                    const uint32_t re = r.second;
                    const uint32_t step_u = std::max<uint32_t>(1U, (re - rb + 7U) / 8U);
                    for (uint32_t ub = rb; ub < re; ub += step_u) {
                        const uint32_t ue = std::min<uint32_t>(re, ub + step_u);
                        tail_tasks.emplace_back([&, ub, ue]() {
                            for (uint32_t u = ub; u < ue; ++u) {
                                const uint32_t g = m.grp_id[u];
                                std::memcpy(
                                    bus.r_slot.data() + static_cast<size_t>(u) * T,
                                    bus.r_inv.data() + static_cast<size_t>(g) * T,
                                    static_cast<size_t>(T) * sizeof(uint64_t));
                            }
                        });
                    }
                }
            }

            // 4. Idle RoPE slots -> U_rope/Y_rope/q_rot/phi_rot/lo_rot/c_rot/s_rot = 0, c_raw = cos[0], s_raw = sin[0]
            if (!imp.idle_rope_runs.empty()) {
                push_zero_runs(bus.U_rope.data(), td_n * sizeof(int32_t), imp.idle_rope_runs);
                push_zero_runs(bus.Y_rope.data(), td_n * sizeof(int32_t), imp.idle_rope_runs);
                push_zero_runs(bus.q_rot.data(), th_n * sizeof(uint32_t), imp.idle_rope_runs);
                push_zero_runs(bus.phi_rot.data(), th_n * sizeof(uint32_t), imp.idle_rope_runs);
                push_zero_runs(bus.lo_rot.data(), th_n * sizeof(uint32_t), imp.idle_rope_runs);
                push_fill_u32_runs(
                    reinterpret_cast<uint32_t*>(bus.c_raw.data()), th_n,
                    static_cast<uint32_t>(cos_lut[0]), imp.idle_rope_runs);
                push_fill_u32_runs(
                    reinterpret_cast<uint32_t*>(bus.s_raw.data()), th_n,
                    static_cast<uint32_t>(sin_lut[0]), imp.idle_rope_runs);
                push_zero_runs(bus.c_rot.data(), th_n * sizeof(int32_t), imp.idle_rope_runs);
                push_zero_runs(bus.s_rot.data(), th_n * sizeof(int32_t), imp.idle_rope_runs);
            }

            // 5. Idle SwiGLU slots -> U_gate/V_up/Y_swiglu = 0, S_silu = silu_lut(0)
            if (!imp.idle_swi_runs.empty()) {
                const uint32_t silu0_u32 = static_cast<uint32_t>(host_lookup_silu_fast(silu_lut, 0));
                push_zero_runs(bus.U_gate.data(), td_n * sizeof(int32_t), imp.idle_swi_runs);
                push_zero_runs(bus.V_up.data(), td_n * sizeof(int32_t), imp.idle_swi_runs);
                push_fill_u32_runs(
                    reinterpret_cast<uint32_t*>(bus.S_silu.data()), td_n, silu0_u32, imp.idle_swi_runs);
                push_zero_runs(bus.Y_swiglu.data(), td_n * sizeof(int32_t), imp.idle_swi_runs);
            }

            // 6. Idle Attention heads -> 1-array-at-a-time 2 MiB-aligned single-stream bulk tasks!
            //    (O_attn and m_max are std::vector already zero-initialized by resize() -> 0 writes needed!)
            if (!imp.idle_attn_runs.empty()) {
                const uint32_t exp0 = static_cast<uint32_t>(imp.h_exp18_lut[0]);
                const int64_t exp0_i64 = static_cast<int64_t>(exp0);

                // 6a. 11 zero UninitVectors
                push_zero_runs(bus.Q_attn.data(),   td_n * sizeof(int32_t), imp.idle_attn_runs);
                push_zero_runs(bus.K_attn.data(),   td_n * sizeof(int32_t), imp.idle_attn_runs);
                push_zero_runs(bus.V_attn.data(),   td_n * sizeof(int32_t), imp.idle_attn_runs);
                push_zero_runs(bus.Q_hat.data(),    td_n * sizeof(int32_t), imp.idle_attn_runs);
                push_zero_runs(bus.Acc_attn.data(), td_n * sizeof(int64_t), imp.idle_attn_runs);
                push_zero_runs(bus.d_in.data(),     tt_n * sizeof(uint32_t), imp.idle_attn_runs);
                push_zero_runs(bus.S_qk.data(),     tt_n * sizeof(int64_t),  imp.idle_attn_runs);
                push_zero_runs(bus.u_diff.data(),   tt_n * sizeof(int64_t),  imp.idle_attn_runs);
                push_zero_runs(bus.b_big.data(),    tt_n * sizeof(uint32_t), imp.idle_attn_runs);
                push_zero_runs(bus.u_idx.data(),    tt_n * sizeof(uint32_t), imp.idle_attn_runs);
                push_zero_runs(bus.d_big.data(),    tt_n * sizeof(int64_t),  imp.idle_attn_runs);

                // 6b. 3 constant non-zero UninitVectors
                push_fill_i64_runs(
                    reinterpret_cast<int64_t*>(bus.rem_attn.data()), td_n, exp0_i64, imp.idle_attn_runs);
                push_fill_i64_runs(bus.r_qk.data(), tt_n, Q12_HALF, imp.idle_attn_runs);
                push_fill_u32_runs(bus.raw_exp.data(), tt_n, exp0, imp.idle_attn_runs);

                // 6c. 1D std::vectors: j_peak[h,t] = t, Z_attn[h,t] = exp0
                for (const auto& r : imp.idle_attn_runs) {
                    const uint32_t rb = r.first;
                    const uint32_t re = r.second;
                    const uint32_t step_h = std::max<uint32_t>(1U, (re - rb + 7U) / 8U);
                    for (uint32_t hb = rb; hb < re; hb += step_h) {
                        const uint32_t he = std::min<uint32_t>(re, hb + step_h);
                        tail_tasks.emplace_back([&, hb, he, exp0_i64]() {
                            for (uint32_t h = hb; h < he; ++h) {
                                uint32_t* jp = bus.j_peak.data() + static_cast<size_t>(h) * T;
                                int64_t*  za = bus.Z_attn.data() + static_cast<size_t>(h) * T;
                                for (uint32_t t = 0U; t < T; ++t) {
                                    jp[t] = t;
                                    za[t] = exp0_i64;
                                }
                            }
                        });
                    }
                }

                // 6d. Patterned T x T UninitVectors (M_win, d_out, E_attn; plus b_out, m_keep if !minimal_online_bus)
                const size_t tt_bytes = tt_n * sizeof(uint32_t);
                const size_t hp_tt_heads = std::max<size_t>(1ULL, kBulkAlign / std::max<size_t>(tt_bytes, 1ULL));
                const size_t chunk_tt_heads = round_up_mult(
                    std::max<size_t>(1ULL, kBulkChunk / std::max<size_t>(tt_bytes, 1ULL)), hp_tt_heads);
                if (T <= 1024U) {
                    tpl_mwin.assign(tt_n, 0U);
                    tpl_dout.assign(tt_n, 0U);
                    tpl_eattn.assign(tt_n, 0U);
                    if (!minimal_online_bus) {
                        tpl_bout.assign(tt_n, 0U);
                    }
                    for (uint32_t t = 0U; t < T; ++t) {
                        const size_t row = static_cast<size_t>(t) * T;
                        tpl_mwin[row + t] = 1U;
                        tpl_eattn[row + t] = exp0;
                        for (uint32_t j = 0U; j < t; ++j) {
                            tpl_dout[row + j] = t - j - 1U;
                            if (!minimal_online_bus) {
                                tpl_bout[row + j] = 1U;
                            }
                        }
                    }
                    auto push_tpl_copy_runs = [&](uint32_t* dst_base, const uint32_t* tpl_ptr) {
                        for (const auto& r : imp.idle_attn_runs) {
                            size_t hb = r.first;
                            const size_t r_end = r.second;
                            while (hb < r_end) {
                                size_t he = ((hb / chunk_tt_heads) + 1ULL) * chunk_tt_heads;
                                if (he <= hb) he = hb + chunk_tt_heads;
                                he = std::min<size_t>(r_end, he);
                                tail_tasks.emplace_back([dst_base, tpl_ptr, hb, he, tt_n, tt_bytes]() {
                                    for (size_t h = hb; h < he; ++h) {
                                        nt_copy_bytes(dst_base + h * tt_n, tpl_ptr, tt_bytes);
                                    }
                                    nt_sfence();
                                });
                                hb = he;
                            }
                        }
                    };
                    push_tpl_copy_runs(bus.M_win.data(), tpl_mwin.data());
                    push_tpl_copy_runs(bus.d_out.data(), tpl_dout.data());
                    push_tpl_copy_runs(bus.E_attn.data(), tpl_eattn.data());
                    if (!minimal_online_bus) {
                        push_tpl_copy_runs(bus.b_out.data(), tpl_bout.data());
                        push_tpl_copy_runs(bus.m_keep.data(), tpl_mwin.data());
                    }
                } else {
                    // T > 1024 fallback: 1-array-at-a-time streaming without large host templates
                    auto push_diag_runs = [&](uint32_t* dst_base, uint32_t diag_val) {
                        for (const auto& r : imp.idle_attn_runs) {
                            for (uint32_t h = r.first; h < r.second; ++h) {
                                uint32_t* dst_h = dst_base + static_cast<size_t>(h) * tt_n;
                                tail_tasks.emplace_back([dst_h, tt_bytes, T, diag_val]() {
                                    nt_zero_bytes(dst_h, tt_bytes);
                                    nt_sfence();
                                    for (uint32_t t = 0U; t < T; ++t) {
                                        dst_h[static_cast<size_t>(t) * T + t] = diag_val;
                                    }
                                });
                            }
                        }
                    };
                    push_diag_runs(bus.M_win.data(), 1U);
                    push_diag_runs(bus.E_attn.data(), exp0);
                    if (!minimal_online_bus) {
                        push_diag_runs(bus.m_keep.data(), 1U);
                    }
                    for (const auto& r : imp.idle_attn_runs) {
                        for (uint32_t h = r.first; h < r.second; ++h) {
                            uint32_t* dst_do = bus.d_out.data() + static_cast<size_t>(h) * tt_n;
                            tail_tasks.emplace_back([dst_do, T]() {
                                constexpr uint32_t JB = 64U;
                                alignas(64) uint32_t buf[JB];
                                for (uint32_t t = 0U; t < T; ++t) {
                                    uint32_t* row = dst_do + static_cast<size_t>(t) * T;
                                    for (uint32_t j0 = 0U; j0 < T; j0 += JB) {
                                        const uint32_t jn = std::min<uint32_t>(JB, T - j0);
                                        for (uint32_t k = 0U; k < jn; ++k) {
                                            const uint32_t j = j0 + k;
                                            buf[k] = (j < t) ? (t - j - 1U) : 0U;
                                        }
                                        nt_store_u32_row(row + j0, buf, jn);
                                    }
                                }
                                nt_sfence();
                            });
                            if (!minimal_online_bus) {
                                uint32_t* dst_bo = bus.b_out.data() + static_cast<size_t>(h) * tt_n;
                                tail_tasks.emplace_back([dst_bo, T]() {
                                    constexpr uint32_t JB = 64U;
                                    alignas(64) uint32_t buf[JB];
                                    for (uint32_t t = 0U; t < T; ++t) {
                                        uint32_t* row = dst_bo + static_cast<size_t>(t) * T;
                                        for (uint32_t j0 = 0U; j0 < T; j0 += JB) {
                                            const uint32_t jn = std::min<uint32_t>(JB, T - j0);
                                            for (uint32_t k = 0U; k < jn; ++k) {
                                                buf[k] = (j0 + k < t) ? 1U : 0U;
                                            }
                                            nt_store_u32_row(row + j0, buf, jn);
                                        }
                                    }
                                    nt_sfence();
                                });
                            }
                        }
                    }
                }
            }
        }
        imp.host_pool.run_tasks(tail_tasks);
        if (prof_vm) {
            prof_tail_ms = elapsed_ms_since(t_tl0, SteadyClock::now());
        }

        if (greedy_err.load(std::memory_order_relaxed) != 0U) {
            throw std::runtime_error("Response violates greedy argmax/tie-break in CUDA batch witness");
        }
    }

    AZKP_CUDA_CHECK(cudaStreamSynchronize(imp.compute_stream));
    AZKP_CUDA_CHECK(cudaStreamSynchronize(imp.d2h_stream));
    stream_guard.active = false;
    emit_vm_profile();
    return bus;
}

void CudaVmEngine::test_imma_gemm_exact(
    const int32_t* A_int24_row_major,
    const uint8_t* B_int20_packed3_rm,
    int64_t* C_out_i64,
    uint32_t M,
    uint32_t N,
    uint32_t K) {
    if (M == 0U || N == 0U) {
        return;
    }
    if (K == 0U) {
        std::memset(C_out_i64, 0, static_cast<size_t>(M) * N * sizeof(int64_t));
        return;
    }
    if (!cuda_vm_available()) {
        throw std::runtime_error("No CUDA device available for test_imma_gemm_exact");
    }
    DeviceBuf<int32_t> dA;
    DeviceBuf<uint8_t> dB;
    DeviceBuf<int64_t> dC;
    dA.upload_raw(A_int24_row_major, static_cast<size_t>(M) * K);
    dB.upload_raw(B_int20_packed3_rm, static_cast<size_t>(K) * N * 3ULL);
    dC.alloc(static_cast<size_t>(M) * N);
    dC.zero();

    if ((N & 15U) == 0U) {
        const uint32_t gx = N / 16U;
        const uint32_t gy = std::min<uint32_t>((M + 63U) / 64U, 65535U);
        kernel_imma_gemm_3x3_aligned<<<dim3(gx, gy), 128>>>(dA.ptr, dB.ptr, dC.ptr, M, N, K);
    } else {
        const uint32_t gx = (N + 7U) / 8U;
        const uint32_t gy = std::min<uint32_t>((M + 15U) / 16U, 65535U);
        kernel_imma_gemm_3x3_general<<<dim3(gx, gy), 32>>>(dA.ptr, dB.ptr, dC.ptr, M, N, K);
    }
    AZKP_CUDA_CHECK(cudaGetLastError());
    AZKP_CUDA_CHECK(cudaDeviceSynchronize());
    AZKP_CUDA_CHECK(cudaMemcpy(C_out_i64, dC.ptr, static_cast<size_t>(M) * N * sizeof(int64_t), cudaMemcpyDeviceToHost));
}

}  // namespace archzkp
