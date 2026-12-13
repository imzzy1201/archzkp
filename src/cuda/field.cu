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

}  // namespace

bool cuda_device_available_impl() noexcept {
    static int cached = -1;
    if (cached < 0) {
        int count = 0;
        const cudaError_t err = cudaGetDeviceCount(&count);
        cached = (err == cudaSuccess && count > 0) ? 1 : 0;
        if (err != cudaSuccess) {
            (void)cudaGetLastError();
        }
    }
    return cached == 1;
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
        n_dot3 * 3 > n_ext) {
        throw std::invalid_argument("cuda_field_ops_parity: ExtField span size mismatch");
    }

    if (n_fp > 0) {
        Fp *d_a = nullptr, *d_b = nullptr;
        Fp *d_add = nullptr, *d_sub = nullptr, *d_mul = nullptr, *d_inv = nullptr;
        const size_t bytes = n_fp * sizeof(Fp);
        check_cuda(cudaMalloc(&d_a, bytes), "malloc d_a");
        check_cuda(cudaMalloc(&d_b, bytes), "malloc d_b");
        check_cuda(cudaMalloc(&d_add, bytes), "malloc d_add");
        check_cuda(cudaMalloc(&d_sub, bytes), "malloc d_sub");
        check_cuda(cudaMalloc(&d_mul, bytes), "malloc d_mul");
        check_cuda(cudaMalloc(&d_inv, bytes), "malloc d_inv");

        check_cuda(cudaMemcpy(d_a, a_fp.data(), bytes, cudaMemcpyHostToDevice), "H2D a_fp");
        check_cuda(cudaMemcpy(d_b, b_fp.data(), bytes, cudaMemcpyHostToDevice), "H2D b_fp");

        const int block = 256;
        const int grid = static_cast<int>((n_fp + block - 1) / block);
        field_fp_parity_kernel<<<grid, block>>>(d_a, d_b, d_add, d_sub, d_mul, d_inv, n_fp);
        check_cuda(cudaGetLastError(), "launch field_fp_parity_kernel");
        check_cuda(cudaDeviceSynchronize(), "sync field_fp_parity_kernel");

        check_cuda(cudaMemcpy(out_add.data(), d_add, bytes, cudaMemcpyDeviceToHost), "D2H out_add");
        check_cuda(cudaMemcpy(out_sub.data(), d_sub, bytes, cudaMemcpyDeviceToHost), "D2H out_sub");
        check_cuda(cudaMemcpy(out_mul.data(), d_mul, bytes, cudaMemcpyDeviceToHost), "D2H out_mul");
        check_cuda(cudaMemcpy(out_inv.data(), d_inv, bytes, cudaMemcpyDeviceToHost), "D2H out_inv");

        cudaFree(d_a);
        cudaFree(d_b);
        cudaFree(d_add);
        cudaFree(d_sub);
        cudaFree(d_mul);
        cudaFree(d_inv);
    }

    if (n_ext > 0) {
        ExtField *d_a = nullptr, *d_b = nullptr;
        ExtField *d_mul = nullptr, *d_inv = nullptr, *d_dot3 = nullptr;
        const size_t bytes = n_ext * sizeof(ExtField);
        const size_t dot3_bytes = (n_dot3 > 0 ? n_dot3 : 1) * sizeof(ExtField);
        check_cuda(cudaMalloc(&d_a, bytes), "malloc d_a_ext");
        check_cuda(cudaMalloc(&d_b, bytes), "malloc d_b_ext");
        check_cuda(cudaMalloc(&d_mul, bytes), "malloc d_mul_ext");
        check_cuda(cudaMalloc(&d_inv, bytes), "malloc d_inv_ext");
        check_cuda(cudaMalloc(&d_dot3, dot3_bytes), "malloc d_dot3");

        check_cuda(cudaMemcpy(d_a, a_ext.data(), bytes, cudaMemcpyHostToDevice), "H2D a_ext");
        check_cuda(cudaMemcpy(d_b, b_ext.data(), bytes, cudaMemcpyHostToDevice), "H2D b_ext");

        const int block = 256;
        const int grid = static_cast<int>((n_ext + block - 1) / block);
        field_ext_parity_kernel<<<grid, block>>>(d_a, d_b, d_mul, d_inv, d_dot3, n_ext, n_dot3);
        check_cuda(cudaGetLastError(), "launch field_ext_parity_kernel");
        check_cuda(cudaDeviceSynchronize(), "sync field_ext_parity_kernel");

        check_cuda(cudaMemcpy(out_ext_mul.data(), d_mul, bytes, cudaMemcpyDeviceToHost), "D2H out_ext_mul");
        check_cuda(cudaMemcpy(out_ext_inv.data(), d_inv, bytes, cudaMemcpyDeviceToHost), "D2H out_ext_inv");
        if (n_dot3 > 0) {
            check_cuda(cudaMemcpy(out_dot3.data(), d_dot3, n_dot3 * sizeof(ExtField), cudaMemcpyDeviceToHost),
                       "D2H out_dot3");
        }

        cudaFree(d_a);
        cudaFree(d_b);
        cudaFree(d_mul);
        cudaFree(d_inv);
        cudaFree(d_dot3);
    }
}

}  // namespace archzkp::cuda
