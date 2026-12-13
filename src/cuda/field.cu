#include "archzkp/field/field.hpp"

#include <cuda_runtime.h>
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

    DeviceBuf() noexcept = default;
    explicit DeviceBuf(size_t count, const char* what) {
        if (count > 0) {
            check_cuda(cudaMalloc(&ptr, count * sizeof(T)), what);
        }
    }
    ~DeviceBuf() noexcept {
        if (ptr != nullptr) {
            (void)cudaFree(ptr);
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
};

__global__ void field_fp_parity_kernel(const Fp* a, const Fp* b,
                                       Fp* out_add, Fp* out_sub,
                                       Fp* out_mul, Fp* out_inv,
                                       size_t n) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    const Fp x = a[idx];
    const Fp y = b[idx];
    out_add[idx] = x + y;
    out_sub[idx] = x - y;
    out_mul[idx] = x * y;
    out_inv[idx] = x.is_zero() ? Fp::zero() : x.inv();
}

__global__ void field_ext_parity_kernel(const ExtField* a, const ExtField* b,
                                        ExtField* out_mul, ExtField* out_inv,
                                        ExtField* out_dot3,
                                        size_t n, size_t n_dot3) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) {
        const ExtField x = a[idx];
        const ExtField y = b[idx];
        out_mul[idx] = x * y;
        out_inv[idx] = x.is_zero() ? ExtField::zero() : x.inv();
    }
    if (idx < n_dot3) {
        out_dot3[idx] = ExtField::dot3(a + 3 * idx, b + 3 * idx);
    }
}

// Regression kernel for C-1: intentionally passes aliased SSA operands (w.lo, w.hi, w.carry)
// into all 4 PTX WideAcc methods (add_mul, add_u128, add_u160, sub_u128).
__global__ void wide_acc_aliasing_kernel(const uint64_t* in_lo,
                                         const uint64_t* in_hi,
                                         const uint32_t* in_cy,
                                         uint64_t* out_add_mul_lo,
                                         uint64_t* out_add_mul_hi,
                                         uint32_t* out_add_mul_cy,
                                         uint64_t* out_add128_lo,
                                         uint64_t* out_add128_hi,
                                         uint32_t* out_add128_cy,
                                         uint64_t* out_add160_lo,
                                         uint64_t* out_add160_hi,
                                         uint32_t* out_add160_cy,
                                         uint64_t* out_sub128_lo,
                                         uint64_t* out_sub128_hi,
                                         uint32_t* out_sub128_cy,
                                         size_t n) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    const uint64_t lo0 = in_lo[idx];
    const uint64_t hi0 = in_hi[idx];
    const uint32_t cy0 = in_cy[idx];

    // 1. add_mul with aliased operands (w.lo, w.hi) and (w.hi, w.lo)
    {
        detail::WideAcc w{lo0, hi0, cy0};
        w.add_mul(w.lo, w.hi);
        w.add_mul(w.hi, w.lo);
        out_add_mul_lo[idx] = w.lo;
        out_add_mul_hi[idx] = w.hi;
        out_add_mul_cy[idx] = w.carry;
    }

    // 2. add_u128 with aliased (w.hi, w.lo)
    {
        detail::WideAcc w{lo0, hi0, cy0};
        w.add_u128(w.hi, w.lo);
        out_add128_lo[idx] = w.lo;
        out_add128_hi[idx] = w.hi;
        out_add128_cy[idx] = w.carry;
    }

    // 3. add_u160 with aliased (w.hi, w.lo, w.carry)
    {
        detail::WideAcc w{lo0, hi0, cy0};
        w.add_u160(w.hi, w.lo, w.carry);
        out_add160_lo[idx] = w.lo;
        out_add160_hi[idx] = w.hi;
        out_add160_cy[idx] = w.carry;
    }

    // 4. sub_u128 with aliased (w.hi, w.lo) after ensuring carry >= 2 to prevent underflow
    {
        detail::WideAcc w{lo0, hi0, cy0 + 2U};
        w.sub_u128(w.hi, w.lo);
        out_sub128_lo[idx] = w.lo;
        out_sub128_hi[idx] = w.hi;
        out_sub128_cy[idx] = w.carry;
    }
}

}  // namespace

bool cuda_device_available_impl() noexcept {
    static const bool available = []() noexcept {
        int count = 0;
        const cudaError_t err = cudaGetDeviceCount(&count);
        if (err != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        return count > 0;
    }();
    return available;
}

void cuda_field_ops_parity(std::span<const Fp> a_fp, std::span<const Fp> b_fp,
                           std::span<Fp> out_add, std::span<Fp> out_sub,
                           std::span<Fp> out_mul, std::span<Fp> out_inv,
                           std::span<const ExtField> a_ext, std::span<const ExtField> b_ext,
                           std::span<ExtField> out_ext_mul, std::span<ExtField> out_ext_inv,
                           std::span<ExtField> out_dot3) {
    const size_t n_fp = a_fp.size();
    const size_t n_ext = a_ext.size();
    const size_t n_dot3 = out_dot3.size();
    if (b_fp.size() != n_fp || out_add.size() != n_fp || out_sub.size() != n_fp ||
        out_mul.size() != n_fp || out_inv.size() != n_fp) {
        throw std::invalid_argument("cuda_field_ops_parity: Fp span size mismatch");
    }
    if (b_ext.size() != n_ext || out_ext_mul.size() != n_ext || out_ext_inv.size() != n_ext ||
        n_dot3 > n_ext / 3) {
        throw std::invalid_argument("cuda_field_ops_parity: ExtField span size mismatch");
    }

    if (n_fp > 0) {
        const size_t bytes = n_fp * sizeof(Fp);
        DeviceBuf<Fp> d_a(n_fp, "malloc d_a");
        DeviceBuf<Fp> d_b(n_fp, "malloc d_b");
        DeviceBuf<Fp> d_add(n_fp, "malloc d_add");
        DeviceBuf<Fp> d_sub(n_fp, "malloc d_sub");
        DeviceBuf<Fp> d_mul(n_fp, "malloc d_mul");
        DeviceBuf<Fp> d_inv(n_fp, "malloc d_inv");

        check_cuda(cudaMemcpy(d_a.ptr, a_fp.data(), bytes, cudaMemcpyHostToDevice), "H2D a_fp");
        check_cuda(cudaMemcpy(d_b.ptr, b_fp.data(), bytes, cudaMemcpyHostToDevice), "H2D b_fp");

        const int block = 256;
        const int grid = static_cast<int>((n_fp + block - 1) / block);
        field_fp_parity_kernel<<<grid, block>>>(
            d_a.ptr, d_b.ptr, d_add.ptr, d_sub.ptr, d_mul.ptr, d_inv.ptr, n_fp);
        check_cuda(cudaGetLastError(), "launch field_fp_parity_kernel");
        check_cuda(cudaDeviceSynchronize(), "sync field_fp_parity_kernel");

        check_cuda(cudaMemcpy(out_add.data(), d_add.ptr, bytes, cudaMemcpyDeviceToHost), "D2H out_add");
        check_cuda(cudaMemcpy(out_sub.data(), d_sub.ptr, bytes, cudaMemcpyDeviceToHost), "D2H out_sub");
        check_cuda(cudaMemcpy(out_mul.data(), d_mul.ptr, bytes, cudaMemcpyDeviceToHost), "D2H out_mul");
        check_cuda(cudaMemcpy(out_inv.data(), d_inv.ptr, bytes, cudaMemcpyDeviceToHost), "D2H out_inv");
    }

    if (n_ext > 0) {
        const size_t bytes = n_ext * sizeof(ExtField);
        DeviceBuf<ExtField> d_a(n_ext, "malloc d_a_ext");
        DeviceBuf<ExtField> d_b(n_ext, "malloc d_b_ext");
        DeviceBuf<ExtField> d_mul(n_ext, "malloc d_mul_ext");
        DeviceBuf<ExtField> d_inv(n_ext, "malloc d_inv_ext");
        DeviceBuf<ExtField> d_dot3(n_dot3 > 0 ? n_dot3 : 1, "malloc d_dot3");

        check_cuda(cudaMemcpy(d_a.ptr, a_ext.data(), bytes, cudaMemcpyHostToDevice), "H2D a_ext");
        check_cuda(cudaMemcpy(d_b.ptr, b_ext.data(), bytes, cudaMemcpyHostToDevice), "H2D b_ext");

        const int block = 256;
        const int grid = static_cast<int>((n_ext + block - 1) / block);
        field_ext_parity_kernel<<<grid, block>>>(
            d_a.ptr, d_b.ptr, d_mul.ptr, d_inv.ptr, d_dot3.ptr, n_ext, n_dot3);
        check_cuda(cudaGetLastError(), "launch field_ext_parity_kernel");
        check_cuda(cudaDeviceSynchronize(), "sync field_ext_parity_kernel");

        check_cuda(cudaMemcpy(out_ext_mul.data(), d_mul.ptr, bytes, cudaMemcpyDeviceToHost), "D2H out_ext_mul");
        check_cuda(cudaMemcpy(out_ext_inv.data(), d_inv.ptr, bytes, cudaMemcpyDeviceToHost), "D2H out_ext_inv");
        if (n_dot3 > 0) {
            check_cuda(cudaMemcpy(out_dot3.data(), d_dot3.ptr, n_dot3 * sizeof(ExtField), cudaMemcpyDeviceToHost),
                       "D2H out_dot3");
        }
    }
}

void cuda_wide_acc_aliasing_parity(std::span<const uint64_t> in_lo,
                                   std::span<const uint64_t> in_hi,
                                   std::span<const uint32_t> in_cy,
                                   std::span<uint64_t> out_add_mul_lo,
                                   std::span<uint64_t> out_add_mul_hi,
                                   std::span<uint32_t> out_add_mul_cy,
                                   std::span<uint64_t> out_add128_lo,
                                   std::span<uint64_t> out_add128_hi,
                                   std::span<uint32_t> out_add128_cy,
                                   std::span<uint64_t> out_add160_lo,
                                   std::span<uint64_t> out_add160_hi,
                                   std::span<uint32_t> out_add160_cy,
                                   std::span<uint64_t> out_sub128_lo,
                                   std::span<uint64_t> out_sub128_hi,
                                   std::span<uint32_t> out_sub128_cy) {
    const size_t n = in_lo.size();
    if (in_hi.size() != n || in_cy.size() != n ||
        out_add_mul_lo.size() != n || out_add_mul_hi.size() != n || out_add_mul_cy.size() != n ||
        out_add128_lo.size() != n || out_add128_hi.size() != n || out_add128_cy.size() != n ||
        out_add160_lo.size() != n || out_add160_hi.size() != n || out_add160_cy.size() != n ||
        out_sub128_lo.size() != n || out_sub128_hi.size() != n || out_sub128_cy.size() != n) {
        throw std::invalid_argument("cuda_wide_acc_aliasing_parity: span size mismatch");
    }
    if (n == 0) return;

    DeviceBuf<uint64_t> d_in_lo(n, "in_lo"), d_in_hi(n, "in_hi");
    DeviceBuf<uint32_t> d_in_cy(n, "in_cy");
    DeviceBuf<uint64_t> d_am_lo(n, "am_lo"), d_am_hi(n, "am_hi");
    DeviceBuf<uint32_t> d_am_cy(n, "am_cy");
    DeviceBuf<uint64_t> d_a128_lo(n, "a128_lo"), d_a128_hi(n, "a128_hi");
    DeviceBuf<uint32_t> d_a128_cy(n, "a128_cy");
    DeviceBuf<uint64_t> d_a160_lo(n, "a160_lo"), d_a160_hi(n, "a160_hi");
    DeviceBuf<uint32_t> d_a160_cy(n, "a160_cy");
    DeviceBuf<uint64_t> d_s128_lo(n, "s128_lo"), d_s128_hi(n, "s128_hi");
    DeviceBuf<uint32_t> d_s128_cy(n, "s128_cy");

    check_cuda(cudaMemcpy(d_in_lo.ptr, in_lo.data(), n * sizeof(uint64_t), cudaMemcpyHostToDevice), "H2D lo");
    check_cuda(cudaMemcpy(d_in_hi.ptr, in_hi.data(), n * sizeof(uint64_t), cudaMemcpyHostToDevice), "H2D hi");
    check_cuda(cudaMemcpy(d_in_cy.ptr, in_cy.data(), n * sizeof(uint32_t), cudaMemcpyHostToDevice), "H2D cy");

    const int block = 256;
    const int grid = static_cast<int>((n + block - 1) / block);
    wide_acc_aliasing_kernel<<<grid, block>>>(
        d_in_lo.ptr, d_in_hi.ptr, d_in_cy.ptr,
        d_am_lo.ptr, d_am_hi.ptr, d_am_cy.ptr,
        d_a128_lo.ptr, d_a128_hi.ptr, d_a128_cy.ptr,
        d_a160_lo.ptr, d_a160_hi.ptr, d_a160_cy.ptr,
        d_s128_lo.ptr, d_s128_hi.ptr, d_s128_cy.ptr,
        n);
    check_cuda(cudaGetLastError(), "launch wide_acc_aliasing_kernel");
    check_cuda(cudaDeviceSynchronize(), "sync wide_acc_aliasing_kernel");

    check_cuda(cudaMemcpy(out_add_mul_lo.data(), d_am_lo.ptr, n * sizeof(uint64_t), cudaMemcpyDeviceToHost), "D2H");
    check_cuda(cudaMemcpy(out_add_mul_hi.data(), d_am_hi.ptr, n * sizeof(uint64_t), cudaMemcpyDeviceToHost), "D2H");
    check_cuda(cudaMemcpy(out_add_mul_cy.data(), d_am_cy.ptr, n * sizeof(uint32_t), cudaMemcpyDeviceToHost), "D2H");
    check_cuda(cudaMemcpy(out_add128_lo.data(), d_a128_lo.ptr, n * sizeof(uint64_t), cudaMemcpyDeviceToHost), "D2H");
    check_cuda(cudaMemcpy(out_add128_hi.data(), d_a128_hi.ptr, n * sizeof(uint64_t), cudaMemcpyDeviceToHost), "D2H");
    check_cuda(cudaMemcpy(out_add128_cy.data(), d_a128_cy.ptr, n * sizeof(uint32_t), cudaMemcpyDeviceToHost), "D2H");
    check_cuda(cudaMemcpy(out_add160_lo.data(), d_a160_lo.ptr, n * sizeof(uint64_t), cudaMemcpyDeviceToHost), "D2H");
    check_cuda(cudaMemcpy(out_add160_hi.data(), d_a160_hi.ptr, n * sizeof(uint64_t), cudaMemcpyDeviceToHost), "D2H");
    check_cuda(cudaMemcpy(out_add160_cy.data(), d_a160_cy.ptr, n * sizeof(uint32_t), cudaMemcpyDeviceToHost), "D2H");
    check_cuda(cudaMemcpy(out_sub128_lo.data(), d_s128_lo.ptr, n * sizeof(uint64_t), cudaMemcpyDeviceToHost), "D2H");
    check_cuda(cudaMemcpy(out_sub128_hi.data(), d_s128_hi.ptr, n * sizeof(uint64_t), cudaMemcpyDeviceToHost), "D2H");
    check_cuda(cudaMemcpy(out_sub128_cy.data(), d_s128_cy.ptr, n * sizeof(uint32_t), cudaMemcpyDeviceToHost), "D2H");
}

}  // namespace archzkp::cuda
