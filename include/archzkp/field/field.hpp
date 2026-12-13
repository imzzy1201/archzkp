#pragma once

#include "archzkp/common/tier_config.hpp"
#include "archzkp/common/types.hpp"

#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <vector>

namespace archzkp {

namespace detail {

// Canonical reduction of any uint64_t x into [0, GOLDILOCKS_P).
// Since GOLDILOCKS_P = 2^64 - 2^32 + 1 > 2^63, every uint64_t satisfies x < 2 * P.
ARCHZKP_HOST_DEV ARCHZKP_FORCE_INLINE constexpr uint64_t reduce64_raw(uint64_t x) noexcept {
    return (x >= GOLDILOCKS_P) ? (x - GOLDILOCKS_P) : x;
}

// Branchless addition modulo GOLDILOCKS_P for canonical a, b in [0, P).
ARCHZKP_HOST_DEV ARCHZKP_FORCE_INLINE constexpr uint64_t add_fp_raw(uint64_t a, uint64_t b) noexcept {
    uint64_t sum = a + b;
    const uint64_t carry = (sum < a) ? 1ULL : 0ULL;
    // If carry == 1: sum = a + b - 2^64 <= 2*(P-1) - 2^64 = 2^64 - 2^33,
    // so sum + EPS <= 2^64 - 2^32 - 1 = P - 2 < P (cannot overflow again).
    sum += carry * GOLDILOCKS_EPS;
    return (sum >= GOLDILOCKS_P) ? (sum - GOLDILOCKS_P) : sum;
}

// Branchless subtraction modulo GOLDILOCKS_P for canonical a, b in [0, P).
ARCHZKP_HOST_DEV ARCHZKP_FORCE_INLINE constexpr uint64_t sub_fp_raw(uint64_t a, uint64_t b) noexcept {
    const uint64_t borrow = (a < b) ? 1ULL : 0ULL;
    const uint64_t diff = a - b;
    // If borrow == 1: diff = 2^64 + a - b >= 2^64 - (P - 1) = 2^32 > EPS,
    // so diff - EPS never underflows and diff - EPS <= 2^64 - 2^32 = P - 1 < P.
    return diff - borrow * GOLDILOCKS_EPS;
}

// Branchless negation modulo GOLDILOCKS_P for canonical a in [0, P).
ARCHZKP_HOST_DEV ARCHZKP_FORCE_INLINE constexpr uint64_t neg_fp_raw(uint64_t a) noexcept {
    return (a == 0ULL) ? 0ULL : (GOLDILOCKS_P - a);
}

// 64x64 -> 128-bit unsigned multiplication (CPU __uint128_t / CUDA __umul64hi).
ARCHZKP_HOST_DEV ARCHZKP_FORCE_INLINE void mul64_wide(uint64_t a, uint64_t b,
                                                      uint64_t& lo, uint64_t& hi) noexcept {
#if defined(__CUDA_ARCH__)
    lo = a * b;
    hi = __umul64hi(a, b);
#elif defined(__SIZEOF_INT128__)
    const unsigned __int128 p = static_cast<unsigned __int128>(a) * static_cast<unsigned __int128>(b);
    lo = static_cast<uint64_t>(p);
    hi = static_cast<uint64_t>(p >> 64);
#else
    // Portable fallback (e.g., MSVC without __uint128_t)
    const uint64_t a_lo = a & 0xFFFFFFFFULL;
    const uint64_t a_hi = a >> 32;
    const uint64_t b_lo = b & 0xFFFFFFFFULL;
    const uint64_t b_hi = b >> 32;
    const uint64_t p00 = a_lo * b_lo;
    const uint64_t p01 = a_lo * b_hi;
    const uint64_t p10 = a_hi * b_lo;
    const uint64_t p11 = a_hi * b_hi;
    const uint64_t mid = (p00 >> 32) + (p01 & 0xFFFFFFFFULL) + (p10 & 0xFFFFFFFFULL);
    lo = (p00 & 0xFFFFFFFFULL) | (mid << 32);
    hi = p11 + (p01 >> 32) + (p10 >> 32) + (mid >> 32);
#endif
}

// Branchless Goldilocks reduction of 128-bit unsigned integer (lo + 2^64 * hi) mod P.
// Uses 2^64 == EPS (2^32 - 1) and 2^96 == -1 (mod P):
//   lo + 2^64 * (hi_lo + 2^32 * hi_hi) == (lo - hi_hi) + EPS * hi_lo (mod P).
ARCHZKP_HOST_DEV ARCHZKP_FORCE_INLINE constexpr uint64_t reduce128_raw(uint64_t lo, uint64_t hi) noexcept {
    const uint64_t hi_lo = hi & 0xFFFFFFFFULL;
    const uint64_t hi_hi = hi >> 32;

    const uint64_t borrow = (lo < hi_hi) ? 1ULL : 0ULL;
    const uint64_t t1 = (lo - hi_hi) - borrow * GOLDILOCKS_EPS;

    // hi_lo <= 2^32 - 1 => t2 <= (2^32 - 1)^2 = 2^64 - 2^33 + 1 < P
    const uint64_t t2 = hi_lo * GOLDILOCKS_EPS;

    uint64_t sum = t1 + t2;
    const uint64_t carry = (sum < t1) ? 1ULL : 0ULL;
    // If carry == 1: sum <= (2^64 - 1) + (2^64 - 2^33 + 1) - 2^64 = 2^64 - 2^33,
    // so sum + EPS <= 2^64 - 2^32 - 1 = P - 2 < P.
    sum += carry * GOLDILOCKS_EPS;
    return (sum >= GOLDILOCKS_P) ? (sum - GOLDILOCKS_P) : sum;
}

// Branchless reduction of 160-bit unsigned integer (lo + 2^64 * hi + 2^128 * carry) mod P.
// Uses 2^128 == -2^32 (mod P). For any uint32_t carry, (carry << 32) <= 2^64 - 2^32 = P - 1 < P.
// Invokes reduce128_raw exactly ONCE.
ARCHZKP_HOST_DEV ARCHZKP_FORCE_INLINE constexpr uint64_t reduce160_raw(uint64_t lo, uint64_t hi,
                                                                       uint32_t carry) noexcept {
    const uint64_t r = reduce128_raw(lo, hi);
    const uint64_t c_sub = static_cast<uint64_t>(carry) << 32;
    return sub_fp_raw(r, c_sub);
}

// Multiplication modulo P for canonical a, b in [0, P).
ARCHZKP_HOST_DEV ARCHZKP_FORCE_INLINE uint64_t mul_fp_raw(uint64_t a, uint64_t b) noexcept {
    uint64_t lo = 0, hi = 0;
    mul64_wide(a, b, lo, hi);
    return reduce128_raw(lo, hi);
}

// Shift-only multiplication by 2^s (mod P) for s in [0, 95] (zero 64-bit multiplies).
ARCHZKP_HOST_DEV ARCHZKP_FORCE_INLINE constexpr uint64_t mul_pow2_raw(uint64_t a, uint32_t s) noexcept {
    if (s == 0U) {
        return a;
    }
    if (s < 64U) {
        const uint64_t lo = a << s;
        const uint64_t hi = a >> (64U - s);
        return reduce128_raw(lo, hi);
    }
    // 64 <= s < 96: a * 2^(64 + k) = (a << k) * 2^64 + (a >> (64 - k)) * 2^128
    const uint32_t k = s - 64U;
    if (k == 0U) {
        return reduce128_raw(0ULL, a);
    }
    const uint64_t hi = a << k;
    const uint32_t cy = static_cast<uint32_t>(a >> (64U - k));
    return reduce160_raw(0ULL, hi, cy);
}

// 160-bit (130+ bit) delayed-reduction accumulator: value = lo + 2^64 * hi + 2^128 * carry.
struct WideAcc {
    uint64_t lo = 0ULL;
    uint64_t hi = 0ULL;
    uint32_t carry = 0U;

    ARCHZKP_HOST_DEV ARCHZKP_FORCE_INLINE void add_u128(uint64_t p_lo, uint64_t p_hi) noexcept {
#if defined(__CUDA_ARCH__)
        asm("add.cc.u64 %0, %0, %3;\n\t"
            "addc.cc.u64 %1, %1, %4;\n\t"
            "addc.u32 %2, %2, 0;\n\t"
            : "+&l"(lo), "+&l"(hi), "+r"(carry)
            : "l"(p_lo), "l"(p_hi));
#else
        const uint64_t nlo = lo + p_lo;
        const uint64_t c1 = (nlo < lo) ? 1ULL : 0ULL;
        const uint64_t nhi = hi + p_hi + c1;
        const uint32_t c2 = (nhi < hi || (c1 != 0ULL && nhi == hi)) ? 1U : 0U;
        lo = nlo;
        hi = nhi;
        carry += c2;
#endif
    }

    ARCHZKP_HOST_DEV ARCHZKP_FORCE_INLINE void add_u160(uint64_t p_lo, uint64_t p_hi, uint32_t p_cy) noexcept {
#if defined(__CUDA_ARCH__)
        asm("add.cc.u64 %0, %0, %3;\n\t"
            "addc.cc.u64 %1, %1, %4;\n\t"
            "addc.u32 %2, %2, %5;\n\t"
            : "+&l"(lo), "+&l"(hi), "+r"(carry)
            : "l"(p_lo), "l"(p_hi), "r"(p_cy));
#else
        const uint64_t nlo = lo + p_lo;
        const uint64_t c1 = (nlo < lo) ? 1ULL : 0ULL;
        const uint64_t nhi = hi + p_hi + c1;
        const uint32_t c2 = (nhi < hi || (c1 != 0ULL && nhi == hi)) ? 1U : 0U;
        lo = nlo;
        hi = nhi;
        carry += p_cy + c2;
#endif
    }

    ARCHZKP_HOST_DEV ARCHZKP_FORCE_INLINE void add_u128_x2(uint64_t p_lo, uint64_t p_hi) noexcept {
        const uint64_t d_lo = p_lo << 1;
        const uint64_t d_hi = (p_hi << 1) | (p_lo >> 63);
        const uint32_t d_cy = static_cast<uint32_t>(p_hi >> 63);
        add_u160(d_lo, d_hi, d_cy);
    }

    ARCHZKP_HOST_DEV ARCHZKP_FORCE_INLINE void add_mul(uint64_t a, uint64_t b) noexcept {
#if defined(__CUDA_ARCH__)
        asm("mad.lo.cc.u64 %0, %3, %4, %0;\n\t"
            "madc.hi.cc.u64 %1, %3, %4, %1;\n\t"
            "addc.u32 %2, %2, 0;\n\t"
            : "+&l"(lo), "+&l"(hi), "+r"(carry)
            : "l"(a), "l"(b));
#else
        uint64_t p_lo = 0, p_hi = 0;
        mul64_wide(a, b, p_lo, p_hi);
        add_u128(p_lo, p_hi);
#endif
    }

    ARCHZKP_HOST_DEV ARCHZKP_FORCE_INLINE void sub_u128(uint64_t p_lo, uint64_t p_hi) noexcept {
#if defined(__CUDA_ARCH__)
        asm("sub.cc.u64 %0, %0, %3;\n\t"
            "subc.cc.u64 %1, %1, %4;\n\t"
            "subc.u32 %2, %2, 0;\n\t"
            : "+&l"(lo), "+&l"(hi), "+r"(carry)
            : "l"(p_lo), "l"(p_hi));
#else
        const uint64_t b1 = (lo < p_lo) ? 1ULL : 0ULL;
        const uint64_t nlo = lo - p_lo;
        const uint64_t sub_hi = p_hi + b1;
        const uint32_t b2 = (hi < sub_hi || (b1 != 0ULL && sub_hi == 0ULL)) ? 1U : 0U;
        lo = nlo;
        hi -= sub_hi;
        carry -= b2;
#endif
    }

    // Adds 2 * P * 2^64 == 0 (mod P) so Karatsuba differences (s - d_i - d_j) remain strictly positive.
    // 2 * P = 2 * 0xFFFFFFFF00000001 = 0x1FFFFFFFE00000002 -> lo=0, hi=0xFFFFFFFE00000002, carry=1.
    ARCHZKP_HOST_DEV ARCHZKP_FORCE_INLINE void add_2P_shl64() noexcept {
        add_u160(0ULL, 0xFFFFFFFE00000002ULL, 1U);
    }

    ARCHZKP_HOST_DEV ARCHZKP_FORCE_INLINE void double_in_place() noexcept {
        carry = (carry << 1) | static_cast<uint32_t>(hi >> 63);
        hi = (hi << 1) | (lo >> 63);
        lo <<= 1;
    }

    ARCHZKP_HOST_DEV ARCHZKP_FORCE_INLINE uint64_t reduce_raw() const noexcept {
        return reduce160_raw(lo, hi, carry);
    }
};

}  // namespace detail

// Goldilocks prime field F_P with P = 2^64 - 2^32 + 1.
// Invariant: v is ALWAYS canonical in [0, GOLDILOCKS_P).
struct Fp {
    uint64_t v;

    ARCHZKP_HOST_DEV constexpr Fp() noexcept : v(0ULL) {}
    ARCHZKP_HOST_DEV explicit constexpr Fp(uint64_t raw) noexcept : v(detail::reduce64_raw(raw)) {}

    ARCHZKP_HOST_DEV static constexpr Fp from_raw_unchecked(uint64_t canonical) noexcept {
        Fp r;
        r.v = canonical;
        return r;
    }

    ARCHZKP_HOST_DEV static Fp from_signed(int64_t x) noexcept {
        return from_raw_unchecked(signed_to_fp_raw(x));
    }

    ARCHZKP_HOST_DEV static constexpr Fp zero() noexcept { return Fp(); }
    ARCHZKP_HOST_DEV static constexpr Fp one() noexcept { return from_raw_unchecked(1ULL); }

    ARCHZKP_HOST_DEV constexpr bool is_zero() const noexcept { return v == 0ULL; }

    ARCHZKP_HOST_DEV constexpr Fp operator+(Fp o) const noexcept {
        return from_raw_unchecked(detail::add_fp_raw(v, o.v));
    }
    ARCHZKP_HOST_DEV constexpr Fp operator-(Fp o) const noexcept {
        return from_raw_unchecked(detail::sub_fp_raw(v, o.v));
    }
    ARCHZKP_HOST_DEV constexpr Fp operator-() const noexcept {
        return from_raw_unchecked(detail::neg_fp_raw(v));
    }
    ARCHZKP_HOST_DEV Fp operator*(Fp o) const noexcept {
        return from_raw_unchecked(detail::mul_fp_raw(v, o.v));
    }

    ARCHZKP_HOST_DEV constexpr Fp& operator+=(Fp o) noexcept {
        v = detail::add_fp_raw(v, o.v);
        return *this;
    }
    ARCHZKP_HOST_DEV constexpr Fp& operator-=(Fp o) noexcept {
        v = detail::sub_fp_raw(v, o.v);
        return *this;
    }
    ARCHZKP_HOST_DEV Fp& operator*=(Fp o) noexcept {
        v = detail::mul_fp_raw(v, o.v);
        return *this;
    }

    ARCHZKP_HOST_DEV constexpr bool operator==(Fp o) const noexcept { return v == o.v; }
    ARCHZKP_HOST_DEV constexpr bool operator!=(Fp o) const noexcept { return v != o.v; }

    // Multiply by 2^s (mod P) for any uint32_t s without 64-bit multiplication (2^192 == 1 mod P).
    ARCHZKP_HOST_DEV constexpr Fp mul_pow2(uint32_t s) const noexcept {
        return mul_pow2_mod192(s);
    }

    // Multiply by 2^e (mod P) for any uint32_t e using 2^96 == -1 and 2^192 == 1 (mod P).
    ARCHZKP_HOST_DEV constexpr Fp mul_pow2_mod192(uint32_t e) const noexcept {
        e %= 192U;
        if (e < 96U) {
            return from_raw_unchecked(detail::mul_pow2_raw(v, e));
        }
        return from_raw_unchecked(detail::neg_fp_raw(detail::mul_pow2_raw(v, e - 96U)));
    }

    ARCHZKP_HOST_DEV Fp pow(uint64_t exp) const noexcept {
        Fp base = *this;
        Fp res = one();
        while (exp > 0ULL) {
            if (exp & 1ULL) {
                res *= base;
            }
            base *= base;
            exp >>= 1U;
        }
        return res;
    }

    // Multiplicative inverse via Fermat's Little Theorem: a^(P - 2) mod P.
    // Throws std::domain_error on 0 on host; traps fail-closed on device.
    ARCHZKP_HOST_DEV Fp inv() const {
        if (v == 0ULL) {
#if defined(__CUDA_ARCH__)
            __trap();
            return zero();
#else
            throw std::domain_error("Fp::inv(): division by zero");
#endif
        }
        // Addition-chain exponentiation for P - 2 = 2^64 - 2^32 - 1
        // = (2^32 - 1) * 2^32 + (2^32 - 2) - 1 = 0xFFFFFFFEFFFFFFFFULL
        // Let t_k = a^(2^k - 1):
        //   t2  = a^3,   t3  = a^7,   t6  = a^63,  t12 = a^(2^12 - 1),
        //   t24 = a^(2^24 - 1), t30 = a^(2^30 - 1), t31 = a^(2^31 - 1), t32 = a^(2^32 - 1).
        // P - 2 = (t31 << 33) + t32  -> wait:
        //   0xFFFFFFFEFFFFFFFF = (0x7FFFFFFF << 33) | 0xFFFFFFFF = (2^31 - 1)*2^33 + (2^32 - 1)!
        // Check: (2^31 - 1)*2^33 + 2^32 - 1 = 2^64 - 2^33 + 2^32 - 1 = 2^64 - 2^32 - 1 = P - 2!
        auto sq_n = [](Fp x, uint32_t n) noexcept -> Fp {
            for (uint32_t i = 0; i < n; ++i) x *= x;
            return x;
        };
        const Fp a = *this;
        const Fp t2 = (a * a) * a;                    // 2^2 - 1
        const Fp t3 = (t2 * t2) * a;                  // 2^3 - 1
        const Fp t6 = sq_n(t3, 3) * t3;               // 2^6 - 1
        const Fp t12 = sq_n(t6, 6) * t6;              // 2^12 - 1
        const Fp t24 = sq_n(t12, 12) * t12;           // 2^24 - 1
        const Fp t30 = sq_n(t24, 6) * t6;             // 2^30 - 1
        const Fp t31 = (t30 * t30) * a;               // 2^31 - 1
        const Fp t32 = (t31 * t31) * a;               // 2^32 - 1
        return sq_n(t31, 33) * t32;
    }
};

// Cubic extension field E = F_P[v] / (v^3 - 2) (~192-bit field, 24 bytes).
// Irreducible because 3 | (P - 1) and ((P - 1) / 3) mod 192 == 64, so 2^((P - 1) / 3) == 2^64 == 2^32 - 1 != 1 (mod P).
struct ExtField {
    Fp c0;
    Fp c1;
    Fp c2;

    ARCHZKP_HOST_DEV constexpr ExtField() noexcept : c0(), c1(), c2() {}
    ARCHZKP_HOST_DEV constexpr ExtField(Fp a0, Fp a1 = Fp::zero(), Fp a2 = Fp::zero()) noexcept
        : c0(a0), c1(a1), c2(a2) {}

    ARCHZKP_HOST_DEV static constexpr ExtField zero() noexcept { return ExtField(); }
    ARCHZKP_HOST_DEV static constexpr ExtField one() noexcept { return ExtField(Fp::one()); }

    ARCHZKP_HOST_DEV constexpr bool is_zero() const noexcept {
        return c0.is_zero() && c1.is_zero() && c2.is_zero();
    }

    ARCHZKP_HOST_DEV constexpr ExtField operator+(const ExtField& o) const noexcept {
        return ExtField(c0 + o.c0, c1 + o.c1, c2 + o.c2);
    }
    ARCHZKP_HOST_DEV constexpr ExtField operator-(const ExtField& o) const noexcept {
        return ExtField(c0 - o.c0, c1 - o.c1, c2 - o.c2);
    }
    ARCHZKP_HOST_DEV constexpr ExtField operator-() const noexcept {
        return ExtField(-c0, -c1, -c2);
    }
    ARCHZKP_HOST_DEV ExtField operator*(Fp s) const noexcept {
        return ExtField(c0 * s, c1 * s, c2 * s);
    }

    // 6-mul Karatsuba + 130-bit (lo, hi, carry) delayed reduction (3 reduce128 calls total).
    ARCHZKP_HOST_DEV ExtField operator*(const ExtField& o) const noexcept {
        const uint64_t a0 = c0.v, a1 = c1.v, a2 = c2.v;
        const uint64_t b0 = o.c0.v, b1 = o.c1.v, b2 = o.c2.v;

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

        // t12 = s12 + 2*P*2^64 - d1 - d2 == a1*b2 + a2*b1 (mod P), strictly > 0
        detail::WideAcc t12{s12_lo, s12_hi, 0U};
        t12.add_2P_shl64();
        t12.sub_u128(d1_lo, d1_hi);
        t12.sub_u128(d2_lo, d2_hi);

        // c0 = d0 + 2 * t12
        detail::WideAcc acc0 = t12;
        acc0.double_in_place();
        acc0.add_u128(d0_lo, d0_hi);

        // c1 = (s01 - d0 - d1) + 2 * d2
        detail::WideAcc acc1{s01_lo, s01_hi, 0U};
        acc1.add_2P_shl64();
        acc1.sub_u128(d0_lo, d0_hi);
        acc1.sub_u128(d1_lo, d1_hi);
        acc1.add_u128_x2(d2_lo, d2_hi);

        // c2 = (s02 - d0 - d2) + d1
        detail::WideAcc acc2{s02_lo, s02_hi, 0U};
        acc2.add_2P_shl64();
        acc2.sub_u128(d0_lo, d0_hi);
        acc2.sub_u128(d2_lo, d2_hi);
        acc2.add_u128(d1_lo, d1_hi);

        return ExtField(
            Fp::from_raw_unchecked(acc0.reduce_raw()),
            Fp::from_raw_unchecked(acc1.reduce_raw()),
            Fp::from_raw_unchecked(acc2.reduce_raw()));
    }

    ARCHZKP_HOST_DEV constexpr ExtField& operator+=(const ExtField& o) noexcept {
        c0 += o.c0;
        c1 += o.c1;
        c2 += o.c2;
        return *this;
    }
    ARCHZKP_HOST_DEV constexpr ExtField& operator-=(const ExtField& o) noexcept {
        c0 -= o.c0;
        c1 -= o.c1;
        c2 -= o.c2;
        return *this;
    }
    ARCHZKP_HOST_DEV ExtField& operator*=(const ExtField& o) noexcept {
        *this = (*this) * o;
        return *this;
    }
    ARCHZKP_HOST_DEV ExtField& operator*=(Fp s) noexcept {
        c0 *= s;
        c1 *= s;
        c2 *= s;
        return *this;
    }

    ARCHZKP_HOST_DEV constexpr bool operator==(const ExtField& o) const noexcept {
        return c0 == o.c0 && c1 == o.c1 && c2 == o.c2;
    }
    ARCHZKP_HOST_DEV constexpr bool operator!=(const ExtField& o) const noexcept {
        return !(*this == o);
    }

    ARCHZKP_HOST_DEV ExtField pow(uint64_t exp) const noexcept {
        ExtField base = *this;
        ExtField res = one();
        while (exp > 0ULL) {
            if (exp & 1ULL) {
                res *= base;
            }
            base *= base;
            exp >>= 1U;
        }
        return res;
    }

    // Exact inverse in F_P[v] / (v^3 - 2).
    // Throws std::domain_error on 0 on host; traps fail-closed on device.
    ARCHZKP_HOST_DEV ExtField inv() const {
        if (is_zero()) {
#if defined(__CUDA_ARCH__)
            __trap();
            return zero();
#else
            throw std::domain_error("ExtField::inv(): division by zero");
#endif
        }
        const Fp a0 = c0, a1 = c1, a2 = c2;
        const Fp a1_a2 = a1 * a2;
        const Fp a2_sq = a2 * a2;
        const Fp t0 = (a0 * a0) - (a1_a2 + a1_a2);
        const Fp t1 = (a2_sq + a2_sq) - (a0 * a1);
        const Fp t2 = (a1 * a1) - (a0 * a2);
        const Fp cross = (a2 * t1) + (a1 * t2);
        const Fp norm = (a0 * t0) + (cross + cross);
        const Fp norm_inv = norm.inv();
        return ExtField(t0 * norm_inv, t1 * norm_inv, t2 * norm_inv);
    }

    // 3-term inner product sum_{k=0}^{2} a[k] * b[k] using 130-bit delayed reduction
    // (exactly 3 reduce128 calls total across all 3 terms!).
    ARCHZKP_HOST_DEV static ExtField dot3(const ExtField* a, const ExtField* b) noexcept {
        detail::WideAcc acc0{};
        detail::WideAcc acc1{};
        detail::WideAcc acc2{};
        for (int k = 0; k < 3; ++k) {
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
        return ExtField(
            Fp::from_raw_unchecked(acc0.reduce_raw()),
            Fp::from_raw_unchecked(acc1.reduce_raw()),
            Fp::from_raw_unchecked(acc2.reduce_raw()));
    }

    // N-term inner product sum_{k=0}^{n-1} a[k] * b[k] using 130-bit delayed reduction
    // (3 reduce128 calls total for n <= 2^26, chunked safely for larger n).
    static ExtField dot_n(std::span<const ExtField> a, std::span<const ExtField> b);
};

ARCHZKP_HOST_DEV ARCHZKP_FORCE_INLINE ExtField operator*(Fp s, const ExtField& e) noexcept {
    return e * s;
}

static_assert(sizeof(Fp) == 8, "Fp must be 8 bytes");
static_assert(sizeof(ExtField) == 24, "ExtField must be 24 bytes");

// Runtime check whether CUDA compilation and >= 1 GPU device are available.
bool is_cuda_available() noexcept;

// Montgomery batch inversion (in-place). Throws std::domain_error if any element is zero.
void batch_invert_fp(std::span<Fp> values);
void batch_invert_ext(std::span<ExtField> values);

// Build LSB-first multilinear equality table of length 2^(point.size()):
//   eq[idx] = prod_{k=0}^{m-1} ((bit_k == 0) ? (1 - point[k]) : point[k])
// where bit_k = (idx >> k) & 1 (so point[0] is bit 0).
std::vector<ExtField> build_eq_table(std::span<const ExtField> point);

// LSB-first multilinear extension evaluation at `point` (evals.size() == 2^point.size()).
ExtField mle_eval_fp(std::span<const Fp> evals, std::span<const ExtField> point);
ExtField mle_eval_ext(std::span<const ExtField> evals, std::span<const ExtField> point);

// Univariate polynomial evaluation sum_{i=0}^{n-1} coeffs[i] * x^i via Horner's rule.
Fp eval_univariate_fp(std::span<const Fp> coeffs, Fp x);
ExtField eval_univariate_ext(std::span<const ExtField> coeffs, ExtField x);
ExtField eval_univariate_fp_at_ext(std::span<const Fp> coeffs, ExtField x);

#if defined(ARCHZKP_CUDA_ENABLED)
namespace cuda {
// Internal CUDA parity & availability entrypoints (implemented in src/cuda/field.cu).
bool cuda_device_available_impl() noexcept;
void cuda_field_ops_parity(std::span<const Fp> a_fp, std::span<const Fp> b_fp,
                           std::span<Fp> out_add, std::span<Fp> out_sub,
                           std::span<Fp> out_mul, std::span<Fp> out_inv,
                           std::span<const ExtField> a_ext, std::span<const ExtField> b_ext,
                           std::span<ExtField> out_ext_mul, std::span<ExtField> out_ext_inv,
                           std::span<ExtField> out_dot3);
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
                                   std::span<uint32_t> out_sub128_cy);
}  // namespace cuda
#endif

}  // namespace archzkp
