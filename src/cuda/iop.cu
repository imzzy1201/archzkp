#include "archzkp/iop/iop.hpp"

#include <algorithm>
#include <cuda_runtime.h>
#include <stdexcept>
#include <string>
#include <vector>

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

__global__ void fold_mle_ext_kernel(const ExtField* in_vals,
                                    size_t half,
                                    ExtField challenge,
                                    ExtField* out_vals) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = idx; i < half; i += stride) {
        const ExtField v0 = in_vals[2 * i];
        const ExtField v1 = in_vals[2 * i + 1];
        out_vals[i] = v0 + challenge * (v1 - v0);
    }
}

__global__ void lift_fold_mle_fp_kernel(const Fp* in_vals,
                                        size_t half,
                                        ExtField challenge,
                                        ExtField* out_vals) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = idx; i < half; i += stride) {
        const Fp v0 = in_vals[2 * i];
        const Fp v1 = in_vals[2 * i + 1];
        out_vals[i] = ExtField(v0) + challenge * (v1 - v0);
    }
}

__global__ void logup_gkr_reduce_layer_kernel(const ExtField* p_in,
                                              const ExtField* q_in,
                                              size_t half,
                                              ExtField* p_out,
                                              ExtField* q_out) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t x = idx; x < half; x += stride) {
        const ExtField p0 = p_in[x];
        const ExtField q0 = q_in[x];
        const ExtField p1 = p_in[x + half];
        const ExtField q1 = q_in[x + half];
        p_out[x] = p0 * q1 + p1 * q0;
        q_out[x] = q0 * q1;
    }
}

__global__ void logup_gkr_round_evals_kernel(const ExtField* p0,
                                             const ExtField* q0,
                                             const ExtField* p1,
                                             const ExtField* q1,
                                             const ExtField* eq_lo,
                                             const ExtField* eq_hi,
                                             size_t n_lo,
                                             size_t half,
                                             ExtField lambda_k,
                                             ExtField* block_out) {
    __shared__ uint64_t s_f0[256 * 3];
    __shared__ uint64_t s_f1[256 * 3];
    __shared__ uint64_t s_f2[256 * 3];

    const unsigned tid = threadIdx.x;
    const size_t gid = static_cast<size_t>(blockIdx.x) * blockDim.x + tid;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;

    ExtField acc0 = ExtField::zero();
    ExtField acc1 = ExtField::zero();
    ExtField acc2 = ExtField::zero();

    for (size_t idx = gid; idx < half; idx += stride) {
        const size_t lo = idx & (n_lo - 1ULL);
        const size_t hi = idx / n_lo;
        const ExtField w = eq_lo[lo] * eq_hi[hi];

        const size_t i0 = 2 * idx;
        const size_t i1 = 2 * idx + 1;

        const ExtField p0_0 = p0[i0], p0_1 = p0[i1];
        const ExtField q0_0 = q0[i0], q0_1 = q0[i1];
        const ExtField p1_0 = p1[i0], p1_1 = p1[i1];
        const ExtField q1_0 = q1[i0], q1_1 = q1[i1];

        const ExtField v0 = (p0_0 * q1_0 + p1_0 * q0_0) + lambda_k * (q0_0 * q1_0);
        const ExtField v1 = (p0_1 * q1_1 + p1_1 * q0_1) + lambda_k * (q0_1 * q1_1);

        const ExtField p0_2 = (p0_1 + p0_1) - p0_0;
        const ExtField q0_2 = (q0_1 + q0_1) - q0_0;
        const ExtField p1_2 = (p1_1 + p1_1) - p1_0;
        const ExtField q1_2 = (q1_1 + q1_1) - q1_0;
        const ExtField v2 = (p0_2 * q1_2 + p1_2 * q0_2) + lambda_k * (q0_2 * q1_2);

        acc0 += w * v0;
        acc1 += w * v1;
        acc2 += w * v2;
    }

    auto store_s = [](uint64_t* arr, unsigned t, const ExtField& e) {
        arr[3U * t + 0U] = e.c0.v;
        arr[3U * t + 1U] = e.c1.v;
        arr[3U * t + 2U] = e.c2.v;
    };
    auto load_s = [](const uint64_t* arr, unsigned t) -> ExtField {
        return ExtField(Fp::from_raw_unchecked(arr[3U * t + 0U]),
                        Fp::from_raw_unchecked(arr[3U * t + 1U]),
                        Fp::from_raw_unchecked(arr[3U * t + 2U]));
    };

    store_s(s_f0, tid, acc0);
    store_s(s_f1, tid, acc1);
    store_s(s_f2, tid, acc2);
    __syncthreads();

    for (unsigned s = 128U; s > 0U; s >>= 1U) {
        if (tid < s) {
            store_s(s_f0, tid, load_s(s_f0, tid) + load_s(s_f0, tid + s));
            store_s(s_f1, tid, load_s(s_f1, tid) + load_s(s_f1, tid + s));
            store_s(s_f2, tid, load_s(s_f2, tid) + load_s(s_f2, tid + s));
        }
        __syncthreads();
    }

    if (tid == 0U) {
        block_out[3 * blockIdx.x + 0] = load_s(s_f0, 0U);
        block_out[3 * blockIdx.x + 1] = load_s(s_f1, 0U);
        block_out[3 * blockIdx.x + 2] = load_s(s_f2, 0U);
    }
}

}  // namespace

void cuda_fold_mle_ext(std::span<const ExtField> in_vals,
                       ExtField challenge,
                       std::span<ExtField> out_vals) {
    const size_t half = out_vals.size();
    ARCHZKP_CHECK(in_vals.size() == 2 * half);
    if (half == 0) return;
    DeviceBuf<ExtField> d_in(in_vals.size(), "malloc fold_ext in");
    DeviceBuf<ExtField> d_out(half, "malloc fold_ext out");
    check_cuda(cudaMemcpy(d_in.get(), in_vals.data(), in_vals.size() * sizeof(ExtField), cudaMemcpyHostToDevice),
               "memcpy fold_ext in");

    const dim3 block(256);
    const unsigned blocks = static_cast<unsigned>(std::min<size_t>((half + 255ULL) / 256ULL, 65535ULL));
    const dim3 grid(blocks);
    fold_mle_ext_kernel<<<grid, block>>>(d_in.get(), half, challenge, d_out.get());
    check_cuda(cudaGetLastError(), "fold_mle_ext_kernel");
    check_cuda(cudaDeviceSynchronize(), "sync fold_mle_ext");
    check_cuda(cudaMemcpy(out_vals.data(), d_out.get(), half * sizeof(ExtField), cudaMemcpyDeviceToHost),
               "memcpy fold_ext out");
}

void cuda_lift_fold_mle_fp(std::span<const Fp> in_vals,
                           ExtField challenge,
                           std::span<ExtField> out_vals) {
    const size_t half = out_vals.size();
    ARCHZKP_CHECK(in_vals.size() == 2 * half);
    if (half == 0) return;
    DeviceBuf<Fp> d_in(in_vals.size(), "malloc lift_fold in");
    DeviceBuf<ExtField> d_out(half, "malloc lift_fold out");
    check_cuda(cudaMemcpy(d_in.get(), in_vals.data(), in_vals.size() * sizeof(Fp), cudaMemcpyHostToDevice),
               "memcpy lift_fold in");

    const dim3 block(256);
    const unsigned blocks = static_cast<unsigned>(std::min<size_t>((half + 255ULL) / 256ULL, 65535ULL));
    const dim3 grid(blocks);
    lift_fold_mle_fp_kernel<<<grid, block>>>(d_in.get(), half, challenge, d_out.get());
    check_cuda(cudaGetLastError(), "lift_fold_mle_fp_kernel");
    check_cuda(cudaDeviceSynchronize(), "sync lift_fold_mle_fp");
    check_cuda(cudaMemcpy(out_vals.data(), d_out.get(), half * sizeof(ExtField), cudaMemcpyDeviceToHost),
               "memcpy lift_fold out");
}

void cuda_logup_gkr_reduce_layer(std::span<const ExtField> p_in,
                                 std::span<const ExtField> q_in,
                                 std::span<ExtField> p_out,
                                 std::span<ExtField> q_out) {
    const size_t half = p_out.size();
    ARCHZKP_CHECK(p_in.size() == 2 * half && q_in.size() == 2 * half && q_out.size() == half);
    if (half == 0) return;
    DeviceBuf<ExtField> d_pi(2 * half, "malloc gkr d_pi");
    DeviceBuf<ExtField> d_qi(2 * half, "malloc gkr d_qi");
    DeviceBuf<ExtField> d_po(half, "malloc gkr d_po");
    DeviceBuf<ExtField> d_qo(half, "malloc gkr d_qo");

    check_cuda(cudaMemcpy(d_pi.get(), p_in.data(), 2 * half * sizeof(ExtField), cudaMemcpyHostToDevice), "memcpy d_pi");
    check_cuda(cudaMemcpy(d_qi.get(), q_in.data(), 2 * half * sizeof(ExtField), cudaMemcpyHostToDevice), "memcpy d_qi");

    const dim3 block(256);
    const unsigned blocks = static_cast<unsigned>(std::min<size_t>((half + 255ULL) / 256ULL, 65535ULL));
    const dim3 grid(blocks);
    logup_gkr_reduce_layer_kernel<<<grid, block>>>(d_pi.get(), d_qi.get(), half, d_po.get(), d_qo.get());
    check_cuda(cudaGetLastError(), "logup_gkr_reduce_layer_kernel");
    check_cuda(cudaDeviceSynchronize(), "sync logup_gkr_reduce_layer");

    check_cuda(cudaMemcpy(p_out.data(), d_po.get(), half * sizeof(ExtField), cudaMemcpyDeviceToHost), "memcpy p_out");
    check_cuda(cudaMemcpy(q_out.data(), d_qo.get(), half * sizeof(ExtField), cudaMemcpyDeviceToHost), "memcpy q_out");
}

void cuda_logup_gkr_round_evals(std::span<const ExtField> p0,
                                std::span<const ExtField> q0,
                                std::span<const ExtField> p1,
                                std::span<const ExtField> q1,
                                std::span<const ExtField> eq_lo,
                                std::span<const ExtField> eq_hi,
                                ExtField lambda_k,
                                std::array<ExtField, 3>& evals_out) {
    const size_t n = p0.size();
    const size_t half = n >> 1;
    ARCHZKP_CHECK(n >= 2 && (n & 1U) == 0U);
    ARCHZKP_CHECK(q0.size() == n && p1.size() == n && q1.size() == n);
    ARCHZKP_CHECK(is_pow2_u64(eq_lo.size()) && is_pow2_u64(eq_hi.size()));
    ARCHZKP_CHECK(half == eq_lo.size() * eq_hi.size());

    const unsigned num_blocks = static_cast<unsigned>(
        std::min<size_t>(256ULL, (half + 255ULL) / 256ULL));

    DeviceBuf<ExtField> d_p0(n, "malloc d_p0");
    DeviceBuf<ExtField> d_q0(n, "malloc d_q0");
    DeviceBuf<ExtField> d_p1(n, "malloc d_p1");
    DeviceBuf<ExtField> d_q1(n, "malloc d_q1");
    DeviceBuf<ExtField> d_elo(eq_lo.size(), "malloc d_elo");
    DeviceBuf<ExtField> d_ehi(eq_hi.size(), "malloc d_ehi");
    DeviceBuf<ExtField> d_bout(3ULL * num_blocks, "malloc d_bout");

    check_cuda(cudaMemcpy(d_p0.get(), p0.data(), n * sizeof(ExtField), cudaMemcpyHostToDevice), "memcpy d_p0");
    check_cuda(cudaMemcpy(d_q0.get(), q0.data(), n * sizeof(ExtField), cudaMemcpyHostToDevice), "memcpy d_q0");
    check_cuda(cudaMemcpy(d_p1.get(), p1.data(), n * sizeof(ExtField), cudaMemcpyHostToDevice), "memcpy d_p1");
    check_cuda(cudaMemcpy(d_q1.get(), q1.data(), n * sizeof(ExtField), cudaMemcpyHostToDevice), "memcpy d_q1");
    check_cuda(cudaMemcpy(d_elo.get(), eq_lo.data(), eq_lo.size() * sizeof(ExtField), cudaMemcpyHostToDevice), "memcpy d_elo");
    check_cuda(cudaMemcpy(d_ehi.get(), eq_hi.data(), eq_hi.size() * sizeof(ExtField), cudaMemcpyHostToDevice), "memcpy d_ehi");

    logup_gkr_round_evals_kernel<<<num_blocks, 256>>>(
        d_p0.get(), d_q0.get(), d_p1.get(), d_q1.get(), d_elo.get(), d_ehi.get(), eq_lo.size(), half, lambda_k, d_bout.get());
    check_cuda(cudaGetLastError(), "logup_gkr_round_evals_kernel");
    check_cuda(cudaDeviceSynchronize(), "sync logup_gkr_round_evals");

    std::vector<ExtField> h_bout(3ULL * num_blocks);
    check_cuda(cudaMemcpy(h_bout.data(), d_bout.get(), h_bout.size() * sizeof(ExtField), cudaMemcpyDeviceToHost),
               "memcpy h_bout");

    evals_out = {ExtField::zero(), ExtField::zero(), ExtField::zero()};
    for (unsigned b = 0; b < num_blocks; ++b) {
        evals_out[0] += h_bout[3U * b + 0U];
        evals_out[1] += h_bout[3U * b + 1U];
        evals_out[2] += h_bout[3U * b + 2U];
    }
}

}  // namespace archzkp::cuda
