#include "archzkp/field/field.hpp"

#include <algorithm>
#include <stdexcept>
#include <vector>

#if defined(_OPENMP)
#include <omp.h>
#endif

namespace archzkp {

namespace {

// Build LSB-first eq table directly into caller-provided buffer (length 2^point.size()).
inline void fill_eq_table_small(std::span<const ExtField> point, ExtField* out) noexcept {
    out[0] = ExtField::one();
    const size_t m = point.size();
    for (size_t k = 0; k < m; ++k) {
        const size_t half = 1ULL << k;
        const ExtField rk = point[k];
        const ExtField one_minus_rk = ExtField::one() - rk;
        for (size_t j = 0; j < half; ++j) {
            const ExtField v = out[j];
            out[j] = v * one_minus_rk;
            out[j + half] = v * rk;
        }
    }
}

#if defined(_OPENMP)
inline int capped_omp_threads(size_t work_items, size_t small_cap_threshold = 262144ULL) noexcept {
    const int max_t = omp_get_max_threads();
    if (max_t <= 1) return 1;
    if (work_items < small_cap_threshold) {
        return std::min(max_t, 8);
    }
    return max_t;
}
#endif

}  // namespace

bool is_cuda_available() noexcept {
#if defined(ARCHZKP_CUDA_ENABLED)
    return cuda::cuda_device_available_impl();
#else
    return false;
#endif
}

ExtField ExtField::dot_n(std::span<const ExtField> a, std::span<const ExtField> b) {
    if (a.size() != b.size()) {
        throw std::invalid_argument("ExtField::dot_n: mismatched span sizes");
    }
    const size_t n = a.size();
    if (n == 0) {
        return ExtField::zero();
    }

    // Each term increases carry by at most 7, so chunks of up to 2^26 terms stay well below 2^32.
    constexpr size_t CHUNK = 1ULL << 26;
    ExtField total = ExtField::zero();

    for (size_t base = 0; base < n; base += CHUNK) {
        const size_t end = (base + CHUNK < n) ? (base + CHUNK) : n;
        detail::WideAcc acc0{};
        detail::WideAcc acc1{};
        detail::WideAcc acc2{};

        for (size_t k = base; k < end; ++k) {
            const uint64_t a0 = a[k].c0.v, a1 = a[k].c1.v, a2 = a[k].c2.v;
            const uint64_t b0 = b[k].c0.v, b1 = b[k].c1.v, b2 = b[k].c2.v;

            const uint64_t a01 = detail::add_fp_raw(a0, a1);
            const uint64_t b01 = detail::add_fp_raw(b0, b1);
            const uint64_t a02 = detail::add_fp_raw(a0, a2);
            const uint64_t b02 = detail::add_fp_raw(b0, b2);
            const uint64_t a12 = detail::add_fp_raw(a1, a2);
            const uint64_t b12 = detail::add_fp_raw(b1, b2);

            uint64_t d0_lo = 0, d0_hi = 0, d1_lo = 0, d1_hi = 0, d2_lo = 0, d2_hi = 0;
            uint64_t s01_lo = 0, s01_hi = 0, s02_lo = 0, s02_hi = 0, s12_lo = 0, s12_hi = 0;
            detail::mul64_wide(a0, b0, d0_lo, d0_hi);
            detail::mul64_wide(a1, b1, d1_lo, d1_hi);
            detail::mul64_wide(a2, b2, d2_lo, d2_hi);
            detail::mul64_wide(a01, b01, s01_lo, s01_hi);
            detail::mul64_wide(a02, b02, s02_lo, s02_hi);
            detail::mul64_wide(a12, b12, s12_lo, s12_hi);

            detail::WideAcc t12{s12_lo, s12_hi, 0U};
            t12.add_2P_shl64();
            t12.sub_u128(d1_lo, d1_hi);
            t12.sub_u128(d2_lo, d2_hi);
            t12.double_in_place();
            acc0.add_u160(t12.lo, t12.hi, t12.carry);
            acc0.add_u128(d0_lo, d0_hi);

            acc1.add_2P_shl64();
            acc1.add_u128(s01_lo, s01_hi);
            acc1.sub_u128(d0_lo, d0_hi);
            acc1.sub_u128(d1_lo, d1_hi);
            acc1.add_u128_x2(d2_lo, d2_hi);

            acc2.add_2P_shl64();
            acc2.add_u128(s02_lo, s02_hi);
            acc2.sub_u128(d0_lo, d0_hi);
            acc2.sub_u128(d2_lo, d2_hi);
            acc2.add_u128(d1_lo, d1_hi);
        }

        const ExtField chunk_res(
            Fp::from_raw_unchecked(acc0.reduce_raw()),
            Fp::from_raw_unchecked(acc1.reduce_raw()),
            Fp::from_raw_unchecked(acc2.reduce_raw()));
        total += chunk_res;
    }

    return total;
}

void batch_invert_fp(std::span<Fp> values) {
    const size_t n = values.size();
    if (n == 0) {
        return;
    }
    if (n == 1) {
        values[0] = values[0].inv();
        return;
    }

    std::vector<Fp> prefix(n);
    prefix[0] = values[0];
    if (prefix[0].is_zero()) {
        throw std::domain_error("batch_invert_fp: zero element at index 0");
    }
    for (size_t i = 1; i < n; ++i) {
        if (values[i].is_zero()) {
            throw std::domain_error("batch_invert_fp: zero element encountered");
        }
        prefix[i] = prefix[i - 1] * values[i];
    }

    Fp inv_acc = prefix[n - 1].inv();
    for (size_t i = n - 1; i > 0; --i) {
        const Fp orig = values[i];
        values[i] = inv_acc * prefix[i - 1];
        inv_acc *= orig;
    }
    values[0] = inv_acc;
}

void batch_invert_ext(std::span<ExtField> values) {
    const size_t n = values.size();
    if (n == 0) {
        return;
    }
    if (n == 1) {
        values[0] = values[0].inv();
        return;
    }

    std::vector<ExtField> prefix(n);
    prefix[0] = values[0];
    if (prefix[0].is_zero()) {
        throw std::domain_error("batch_invert_ext: zero element at index 0");
    }
    for (size_t i = 1; i < n; ++i) {
        if (values[i].is_zero()) {
            throw std::domain_error("batch_invert_ext: zero element encountered");
        }
        prefix[i] = prefix[i - 1] * values[i];
    }

    ExtField inv_acc = prefix[n - 1].inv();
    for (size_t i = n - 1; i > 0; --i) {
        const ExtField orig = values[i];
        values[i] = inv_acc * prefix[i - 1];
        inv_acc *= orig;
    }
    values[0] = inv_acc;
}

std::vector<ExtField> build_eq_table(std::span<const ExtField> point) {
    const size_t m = point.size();
    if (m >= 32) {
        throw std::invalid_argument("build_eq_table: point dimension too large");
    }
    const size_t n = 1ULL << m;
    std::vector<ExtField> table(n);
    table[0] = ExtField::one();

    for (size_t k = 0; k < m; ++k) {
        const size_t half = 1ULL << k;
        const ExtField rk = point[k];
        const ExtField one_minus_rk = ExtField::one() - rk;
        if (half >= 32768) {
#if defined(_OPENMP)
            const int nt = capped_omp_threads(half);
#pragma omp parallel for schedule(static) num_threads(nt)
#endif
            for (size_t j = 0; j < half; ++j) {
                const ExtField v = table[j];
                table[j] = v * one_minus_rk;
                table[j + half] = v * rk;
            }
        } else {
            for (size_t j = 0; j < half; ++j) {
                const ExtField v = table[j];
                table[j] = v * one_minus_rk;
                table[j + half] = v * rk;
            }
        }
    }
    return table;
}

ExtField mle_eval_fp(std::span<const Fp> evals, std::span<const ExtField> point) {
    const size_t m = point.size();
    if (m >= 63 || evals.size() != (1ULL << m)) {
        throw std::invalid_argument("mle_eval_fp: evals.size() != 2^point.size()");
    }
    if (m == 0) {
        return ExtField(evals[0]);
    }

    // 1-pass L1-resident Split-Eq evaluation:
    //   evals[(hi << m_lo) | lo] weighted by eq_lo[lo] * eq_hi[hi]
    // Zero ExtField heap allocations for m <= 20, 3x fewer multiplications (Fp * ExtField
    // with 160-bit delayed reduction across the entire n_lo inner loop!).
    const size_t m_lo = std::min<size_t>(m / 2, 10ULL);
    const size_t m_hi = m - m_lo;
    const size_t n_lo = 1ULL << m_lo;  // <= 1024 (24 KiB -> L1-resident)
    const size_t n_hi = 1ULL << m_hi;

    ExtField eq_lo[1024];
    fill_eq_table_small(point.subspan(0, m_lo), eq_lo);

    ExtField eq_hi_stack[1024];
    std::vector<ExtField> eq_hi_heap;
    const ExtField* eq_hi_ptr = eq_hi_stack;
    if (m_hi <= 10) {
        fill_eq_table_small(point.subspan(m_lo, m_hi), eq_hi_stack);
    } else {
        eq_hi_heap = build_eq_table(point.subspan(m_lo, m_hi));
        eq_hi_ptr = eq_hi_heap.data();
    }

    const Fp* __restrict__ ev_ptr = evals.data();
    auto eval_row_slice = [&](size_t hi_begin, size_t hi_end) noexcept -> ExtField {
        ExtField sum = ExtField::zero();
        for (size_t hi = hi_begin; hi < hi_end; ++hi) {
            const Fp* __restrict__ row = ev_ptr + (hi << m_lo);
            detail::WideAcc a0{}, a1{}, a2{};
            for (size_t j = 0; j < n_lo; ++j) {
                const uint64_t ev = row[j].v;
                a0.add_mul(ev, eq_lo[j].c0.v);
                a1.add_mul(ev, eq_lo[j].c1.v);
                a2.add_mul(ev, eq_lo[j].c2.v);
            }
            const ExtField row_val(
                Fp::from_raw_unchecked(a0.reduce_raw()),
                Fp::from_raw_unchecked(a1.reduce_raw()),
                Fp::from_raw_unchecked(a2.reduce_raw()));
            sum += row_val * eq_hi_ptr[hi];
        }
        return sum;
    };

    const size_t n = evals.size();
#if defined(_OPENMP)
    if (n >= 65536ULL && n_hi >= 16ULL) {
        const int nt = std::min<int>(capped_omp_threads(n, 1ULL << 20), static_cast<int>(n_hi));
        if (nt > 1) {
            std::vector<ExtField> partials(static_cast<size_t>(nt), ExtField::zero());
#pragma omp parallel num_threads(nt)
            {
                const int tid = omp_get_thread_num();
                const int nthreads = omp_get_num_threads();
                const size_t b = (n_hi * static_cast<size_t>(tid)) / static_cast<size_t>(nthreads);
                const size_t e = (n_hi * static_cast<size_t>(tid + 1)) / static_cast<size_t>(nthreads);
                partials[static_cast<size_t>(tid)] = eval_row_slice(b, e);
            }
            ExtField total = ExtField::zero();
            for (const ExtField& p : partials) {
                total += p;
            }
            return total;
        }
    }
#endif
    (void)n;
    return eval_row_slice(0, n_hi);
}

ExtField mle_eval_ext(std::span<const ExtField> evals, std::span<const ExtField> point) {
    const size_t m = point.size();
    if (m >= 63 || evals.size() != (1ULL << m)) {
        throw std::invalid_argument("mle_eval_ext: evals.size() != 2^point.size()");
    }
    if (m == 0) {
        return evals[0];
    }

    size_t half = evals.size() >> 1;
    std::vector<ExtField> cur(half);
    const ExtField r0 = point[0];
    if (half >= 32768) {
#if defined(_OPENMP)
        const int nt = capped_omp_threads(half);
#pragma omp parallel for schedule(static) num_threads(nt)
#endif
        for (size_t j = 0; j < half; ++j) {
            const ExtField e0 = evals[2 * j];
            cur[j] = e0 + r0 * (evals[2 * j + 1] - e0);
        }
    } else {
        for (size_t j = 0; j < half; ++j) {
            const ExtField e0 = evals[2 * j];
            cur[j] = e0 + r0 * (evals[2 * j + 1] - e0);
        }
    }

    for (size_t k = 1; k < m; ++k) {
        const size_t next_half = half >> 1;
        const ExtField rk = point[k];
        if (next_half >= 32768) {
            std::vector<ExtField> nxt(next_half);
#if defined(_OPENMP)
            const int nt = capped_omp_threads(next_half);
#pragma omp parallel for schedule(static) num_threads(nt)
#endif
            for (size_t j = 0; j < next_half; ++j) {
                const ExtField e0 = cur[2 * j];
                nxt[j] = e0 + rk * (cur[2 * j + 1] - e0);
            }
            cur.swap(nxt);
        } else {
            for (size_t j = 0; j < next_half; ++j) {
                const ExtField e0 = cur[2 * j];
                cur[j] = e0 + rk * (cur[2 * j + 1] - e0);
            }
        }
        half = next_half;
    }
    return cur[0];
}

Fp eval_univariate_fp(std::span<const Fp> coeffs, Fp x) {
    Fp acc = Fp::zero();
    for (size_t i = coeffs.size(); i > 0; --i) {
        acc = acc * x + coeffs[i - 1];
    }
    return acc;
}

ExtField eval_univariate_ext(std::span<const ExtField> coeffs, ExtField x) {
    ExtField acc = ExtField::zero();
    for (size_t i = coeffs.size(); i > 0; --i) {
        acc = acc * x + coeffs[i - 1];
    }
    return acc;
}

ExtField eval_univariate_fp_at_ext(std::span<const Fp> coeffs, ExtField x) {
    ExtField acc = ExtField::zero();
    for (size_t i = coeffs.size(); i > 0; --i) {
        acc = acc * x + ExtField(coeffs[i - 1]);
    }
    return acc;
}

}  // namespace archzkp
