#include "archzkp/common/types.hpp"
#include "archzkp/crypto/crypto.hpp"
#include "archzkp/field/field.hpp"
#include "archzkp/ntt/ntt.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

namespace {

using namespace archzkp;

std::string to_hex(std::span<const uint8_t> bytes) {
    std::ostringstream oss;
    oss << std::hex << std::setfill('0');
    for (uint8_t b : bytes) {
        oss << std::setw(2) << static_cast<unsigned>(b);
    }
    return oss.str();
}

// Reference schoolbook ExtField multiplication in F_P[v]/(v^3 - 2) for differential testing
ExtField ext_mul_schoolbook(const ExtField& a, const ExtField& b) {
    const Fp two = Fp::from_raw_unchecked(2ULL);
    const Fp c0 = a.c0 * b.c0 + two * (a.c1 * b.c2 + a.c2 * b.c1);
    const Fp c1 = a.c0 * b.c1 + a.c1 * b.c0 + two * (a.c2 * b.c2);
    const Fp c2 = a.c0 * b.c2 + a.c1 * b.c1 + a.c2 * b.c0;
    return ExtField(c0, c1, c2);
}

Fp rand_fp(std::mt19937_64& rng) {
    return Fp(rng());
}

ExtField rand_ext(std::mt19937_64& rng) {
    return ExtField(rand_fp(rng), rand_fp(rng), rand_fp(rng));
}

void test_fp_and_ext_algebra() {
    // 1. Canonical Goldilocks Fp boundaries
    ARCHZKP_CHECK(Fp().v == 0ULL);
    ARCHZKP_CHECK(Fp(0ULL).v == 0ULL);
    ARCHZKP_CHECK(Fp(GOLDILOCKS_P).v == 0ULL);
    ARCHZKP_CHECK(Fp(GOLDILOCKS_P + 1ULL).v == 1ULL);
    ARCHZKP_CHECK(Fp(UINT64_MAX).v == GOLDILOCKS_EPS - 1ULL);
    ARCHZKP_CHECK(Fp::from_signed(0) == Fp::zero());
    ARCHZKP_CHECK(Fp::from_signed(-1) == Fp(GOLDILOCKS_P - 1ULL));
    ARCHZKP_CHECK(Fp::from_signed(INT64_MIN) + Fp::from_signed(INT64_MAX) + Fp::one() == Fp::zero());

    // Zero inverse must throw
    bool threw_fp = false;
    try {
        (void)Fp::zero().inv();
    } catch (const std::domain_error&) {
        threw_fp = true;
    }
    ARCHZKP_CHECK(threw_fp);

    // Exhaustive corner combinations
    const std::vector<uint64_t> corners = {
        0ULL, 1ULL, 2ULL, 7ULL, 0xFFFFFFFFULL, 0x100000000ULL,
        0x7FFFFFFFFFFFFFFFULL, 0x8000000000000000ULL,
        GOLDILOCKS_P - 2ULL, GOLDILOCKS_P - 1ULL,
    };
    for (uint64_t ra : corners) {
        const Fp a = Fp::from_raw_unchecked(ra);
        ARCHZKP_CHECK((-a) + a == Fp::zero());
        for (uint64_t rb : corners) {
            const Fp b = Fp::from_raw_unchecked(rb);
            const Fp sum = a + b;
            const Fp diff = a - b;
            const Fp prod = a * b;
            ARCHZKP_CHECK(sum.v < GOLDILOCKS_P);
            ARCHZKP_CHECK(diff.v < GOLDILOCKS_P);
            ARCHZKP_CHECK(prod.v < GOLDILOCKS_P);
            ARCHZKP_CHECK((sum - b) == a);
            ARCHZKP_CHECK((diff + b) == a);
            // Reference 128-bit mod P check
            const unsigned __int128 ref_sum = (static_cast<unsigned __int128>(ra) + rb) % GOLDILOCKS_P;
            const unsigned __int128 ref_prod = (static_cast<unsigned __int128>(ra) * rb) % GOLDILOCKS_P;
            ARCHZKP_CHECK(sum.v == static_cast<uint64_t>(ref_sum));
            ARCHZKP_CHECK(prod.v == static_cast<uint64_t>(ref_prod));
        }
    }

    // Shift-only mul_pow2 and mul_pow2_mod192 exactness (including L-4 out-of-range reduction mod 192)
    std::mt19937_64 rng(0x20260901ULL);
    for (int t = 0; t < 64; ++t) {
        const Fp x = (t < static_cast<int>(corners.size())) ? Fp::from_raw_unchecked(corners[t]) : rand_fp(rng);
        Fp p2 = Fp::one();
        for (uint32_t e = 0; e < 192U; ++e) {
            ARCHZKP_CHECK(x.mul_pow2(e) == x * p2);
            ARCHZKP_CHECK(x.mul_pow2_mod192(e) == x * p2);
            p2 = p2 + p2;
        }
        ARCHZKP_CHECK(p2 == Fp::one());  // 2^192 == 1 (mod P)
        for (uint32_t big_e : {96U, 97U, 192U, 193U, 384U, 1000U, 0xFFFFFFFFU}) {
            ARCHZKP_CHECK(x.mul_pow2(big_e) == x * Fp(2ULL).pow(big_e));
            ARCHZKP_CHECK(x.mul_pow2_mod192(big_e) == x * Fp(2ULL).pow(big_e));
        }
    }

    // Randomized Fp axioms & Fermat inverse
    for (int i = 0; i < 4000; ++i) {
        const Fp a = rand_fp(rng);
        const Fp b = rand_fp(rng);
        const Fp c = rand_fp(rng);
        ARCHZKP_CHECK((a + b) * c == a * c + b * c);
        if (!a.is_zero()) {
            const Fp ai = a.inv();
            ARCHZKP_CHECK(a * ai == Fp::one());
            if (i < 64) {
                ARCHZKP_CHECK(a.pow(GOLDILOCKS_P - 2ULL) == ai);
                ARCHZKP_CHECK(a.pow(GOLDILOCKS_P - 1ULL) == Fp::one());
            }
        }
    }

    // 2. ExtField over F_P[v]/(v^3 - 2)
    ARCHZKP_CHECK(Fp(2ULL).pow((GOLDILOCKS_P - 1ULL) / 3ULL) == Fp(GOLDILOCKS_EPS));
    ARCHZKP_CHECK(Fp(2ULL).pow((GOLDILOCKS_P - 1ULL) / 3ULL) != Fp::one());
    const ExtField v(Fp::zero(), Fp::one(), Fp::zero());
    ARCHZKP_CHECK(v * v * v == ExtField(Fp(2ULL)));

    bool threw_ext = false;
    try {
        (void)ExtField::zero().inv();
    } catch (const std::domain_error&) {
        threw_ext = true;
    }
    ARCHZKP_CHECK(threw_ext);

    // 6-mul Karatsuba + 130-bit delayed reduction vs schoolbook across corners + random
    std::vector<ExtField> ext_samples;
    for (uint64_t r : corners) {
        ext_samples.emplace_back(Fp::from_raw_unchecked(r),
                                 Fp::from_raw_unchecked(GOLDILOCKS_P - 1ULL - r),
                                 Fp::from_raw_unchecked(r));
    }
    for (int i = 0; i < 200; ++i) {
        ext_samples.push_back(rand_ext(rng));
    }
    for (size_t i = 0; i < ext_samples.size(); ++i) {
        const ExtField& a = ext_samples[i];
        if (!a.is_zero()) {
            ARCHZKP_CHECK(a * a.inv() == ExtField::one());
        }
        for (size_t j = 0; j < std::min<size_t>(ext_samples.size(), 32); ++j) {
            const ExtField& b = ext_samples[j];
            ARCHZKP_CHECK(a * b == ext_mul_schoolbook(a, b));
            ARCHZKP_CHECK(a * b == b * a);
        }
    }

    // dot3 and dot_n vs naive loop
    for (size_t n : {size_t(0), size_t(1), size_t(3), size_t(17), size_t(5000)}) {
        std::vector<ExtField> va(n), vb(n);
        ExtField naive = ExtField::zero();
        for (size_t i = 0; i < n; ++i) {
            va[i] = (i == 0) ? ExtField(Fp(GOLDILOCKS_P - 1), Fp(GOLDILOCKS_P - 1), Fp(GOLDILOCKS_P - 1))
                             : rand_ext(rng);
            vb[i] = (i == 0) ? ExtField(Fp(GOLDILOCKS_P - 1), Fp(GOLDILOCKS_P - 1), Fp(GOLDILOCKS_P - 1))
                             : rand_ext(rng);
            naive += ext_mul_schoolbook(va[i], vb[i]);
        }
        ARCHZKP_CHECK(ExtField::dot_n(va, vb) == naive);
        if (n == 3) {
            ARCHZKP_CHECK(ExtField::dot3(va.data(), vb.data()) == naive);
        }
    }

    // batch_invert_fp and batch_invert_ext
    for (size_t n : {size_t(0), size_t(1), size_t(2), size_t(19), size_t(512)}) {
        std::vector<Fp> vf(n);
        std::vector<ExtField> ve(n);
        for (size_t i = 0; i < n; ++i) {
            do { vf[i] = rand_fp(rng); } while (vf[i].is_zero());
            do { ve[i] = rand_ext(rng); } while (ve[i].is_zero());
        }
        auto vf_orig = vf;
        auto ve_orig = ve;
        batch_invert_fp(vf);
        batch_invert_ext(ve);
        for (size_t i = 0; i < n; ++i) {
            ARCHZKP_CHECK(vf[i] * vf_orig[i] == Fp::one());
            ARCHZKP_CHECK(ve[i] * ve_orig[i] == ExtField::one());
        }
    }

    // 3. LSB-first build_eq_table, mle_eval_fp, mle_eval_ext, eval_univariate
    for (size_t m : {size_t(0), size_t(1), size_t(2), size_t(5), size_t(10), size_t(13)}) {
        std::vector<ExtField> pt(m);
        for (size_t k = 0; k < m; ++k) pt[k] = rand_ext(rng);

        const auto eq = build_eq_table(pt);
        ARCHZKP_CHECK(eq.size() == (1ULL << m));

        ExtField eq_sum = ExtField::zero();
        for (size_t idx = 0; idx < eq.size(); ++idx) {
            eq_sum += eq[idx];
            if (m <= 6 || idx < 32) {
                ExtField expected = ExtField::one();
                for (size_t k = 0; k < m; ++k) {
                    const bool bit = ((idx >> k) & 1ULL) != 0ULL;
                    expected *= bit ? pt[k] : (ExtField::one() - pt[k]);
                }
                ARCHZKP_CHECK(eq[idx] == expected);
            }
        }
        ARCHZKP_CHECK(eq_sum == ExtField::one());

        std::vector<Fp> evals_fp(1ULL << m);
        std::vector<ExtField> evals_ext(1ULL << m);
        ExtField dot_fp = ExtField::zero();
        ExtField dot_ext = ExtField::zero();
        for (size_t i = 0; i < evals_fp.size(); ++i) {
            evals_fp[i] = rand_fp(rng);
            evals_ext[i] = rand_ext(rng);
            dot_fp += eq[i] * evals_fp[i];
            dot_ext += eq[i] * evals_ext[i];
        }
        ARCHZKP_CHECK(mle_eval_fp(evals_fp, pt) == dot_fp);
        ARCHZKP_CHECK(mle_eval_ext(evals_ext, pt) == dot_ext);
    }

    // Univariate eval vs direct power sum
    {
        std::vector<Fp> cf(64);
        std::vector<ExtField> ce(64);
        for (size_t i = 0; i < 64; ++i) {
            cf[i] = rand_fp(rng);
            ce[i] = rand_ext(rng);
        }
        const Fp xf = rand_fp(rng);
        const ExtField xe = rand_ext(rng);
        Fp ref_f = Fp::zero(), xp_f = Fp::one();
        ExtField ref_e = ExtField::zero(), xp_e = ExtField::one();
        for (size_t i = 0; i < 64; ++i) {
            ref_f += cf[i] * xp_f;
            xp_f *= xf;
            ref_e += ce[i] * xp_e;
            xp_e *= xe;
        }
        ARCHZKP_CHECK(eval_univariate_fp(cf, xf) == ref_f);
        ARCHZKP_CHECK(eval_univariate_ext(ce, xe) == ref_e);
    }

    std::cout << "[PASS] Fp, ExtField (v^3 - 2, Karatsuba + 130b dot3/dot_n), batch_invert, LSB-first MLE\n";
}

void test_crypto_blake2b_merkle_prf_transcript() {
    // 1. Official RFC 7693 BLAKE2b test vectors
    const auto empty_span = std::span<const uint8_t>{};
    const uint8_t abc[3] = {'a', 'b', 'c'};

    ARCHZKP_CHECK(to_hex(blake2b_512(empty_span)) ==
                  "786a02f742015903c6c6fd852552d272912f4740e15847618a86e217f71f5419"
                  "d25e1031afee585313896444934eb04b903a685b1448b755d56f701afe9be2ce");
    ARCHZKP_CHECK(to_hex(blake2b_512(abc)) ==
                  "ba80a53f981c4d0d6a2797b69f12f6e94c212f14685ac4b74b12bb6fdbffa2d1"
                  "7d87c5392aab792dc252d5de4533cc9518d38aa8dbf1925ab92386edd4009923");
    ARCHZKP_CHECK(to_hex(blake2b_256(empty_span)) ==
                  "0e5751c026e543b2e8ab2eb06099daa1d1e5df47778f7787faab45cdf12fe3a8");
    ARCHZKP_CHECK(to_hex(blake2b_256(abc)) ==
                  "bddd813c634239723171ef3fee98579b94964e3bb1cb3e427262c8c068d52319");

    std::array<uint8_t, 64> key64{};
    for (size_t i = 0; i < 64; ++i) key64[i] = static_cast<uint8_t>(i);
    ARCHZKP_CHECK(to_hex(blake2b_512_keyed(key64, empty_span)) ==
                  "10ebb67700b1868efb4417987acf4690ae9d972fb7a590c2f02871799aaa4786"
                  "b5e996e8f0f4eb981fc214b005f42d2ff4233499391653df7aefcbc13fc51568");
    ARCHZKP_CHECK(to_hex(blake2b_256_keyed(std::span<const uint8_t>(key64.data(), 32), abc)) ==
                  "d63a32d3e44738d7907f964316c241adaba0abfeabc32349677578a15a203f7f");

    std::array<uint8_t, 256> seq256{};
    for (size_t i = 0; i < 256; ++i) seq256[i] = static_cast<uint8_t>(i);
    ARCHZKP_CHECK(to_hex(blake2b_256(seq256)) ==
                  "39a7eb9fedc19aabc83425c6755dd90e6f9d0c804964a1f4aaeea3b9fb599835");

    // Streaming chunked update == one-shot
    {
        Blake2bState st;
        st.init(32);
        st.update(std::span<const uint8_t>(seq256.data(), 17));
        st.update(std::span<const uint8_t>(seq256.data() + 17, 111));
        st.update(std::span<const uint8_t>(seq256.data() + 128, 128));
        ARCHZKP_CHECK(st.finalize_256() == blake2b_256(seq256));
    }

    // 2. Official BLAKE3-256 test vectors (input[i] = i % 251), keyed hash, XOF-512, streaming == one-shot
    {
        const std::vector<std::pair<size_t, std::string>> b3_vectors = {
            {0, "af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262"},
            {1, "2d3adedff11b61f14c886e35afa036736dcd87a74d27b5c1510225d0f592e213"},
            {3, "e1be4d7a8ab5560aa4199eea339849ba8e293d55ca0a81006726d184519e647f"},
            {63, "e9bc37a594daad83be9470df7f7b3798297c3d834ce80ba85d6e207627b7db7b"},
            {64, "4eed7141ea4a5cd4b788606bd23f46e212af9cacebacdc7d1f4c6dc7f2511b98"},
            {65, "de1e5fa0be70df6d2be8fffd0e99ceaa8eb6e8c93a63f2d8d1c30ecb6b263dee"},
            {128, "f17e570564b26578c33bb7f44643f539624b05df1a76c81f30acd548c44b45ef"},
            {1023, "10108970eeda3eb932baac1428c7a2163b0e924c9a9e25b35bba72b28f70bd11"},
            {1024, "42214739f095a406f3fc83deb889744ac00df831c10daa55189b5d121c855af7"},
            {1025, "d00278ae47eb27b34faecf67b4fe263f82d5412916c1ffd97c8cb7fb814b8444"},
            {2048, "e776b6028c7cd22a4d0ba182a8bf62205d2ef576467e838ed6f2529b85fba24a"},
            {4097, "9b4052b38f1c5fc8b1f9ff7ac7b27cd242487b3d890d15c96a1c25b8aa0fb995"},
        };
        for (const auto& [len, expected_hex] : b3_vectors) {
            std::vector<uint8_t> inp(len);
            for (size_t i = 0; i < len; ++i) {
                inp[i] = static_cast<uint8_t>(i % 251);
            }
            const Digest256 d = blake3_256(inp);
            ARCHZKP_CHECK(to_hex(d) == expected_hex);

            // Chunked streaming update must match one-shot bit-for-bit
            Blake3State st;
            st.init();
            size_t pos = 0;
            size_t step = 13;
            while (pos < len) {
                const size_t take = std::min(step, len - pos);
                st.update(std::span<const uint8_t>(inp.data() + pos, take));
                pos += take;
                step = (step * 3 + 7) % 311 + 1;
            }
            ARCHZKP_CHECK(st.finalize_256() == d);
        }

        // Official keyed BLAKE3-256 & 512-bit XOF vectors
        static constexpr char kTestKey[33] = "whats the Elvish word for friend";
        const std::span<const uint8_t> b3_key(reinterpret_cast<const uint8_t*>(kTestKey), 32);
        ARCHZKP_CHECK(to_hex(blake3_256_keyed(b3_key, empty_span)) ==
                      "92b2b75604ed3c761f9d6f62392c8a9227ad0ea3f09573e783f1498a4ed60d26");
        std::vector<uint8_t> inp1025(1025);
        for (size_t i = 0; i < 1025; ++i) inp1025[i] = static_cast<uint8_t>(i % 251);
        ARCHZKP_CHECK(to_hex(blake3_256_keyed(b3_key, inp1025)) ==
                      "357dc55de0c7e382c900fd6e320acc04146be01db6a8ce7210b7189bd664ea69");
        std::vector<uint8_t> inp3 = {0, 1, 2};
        ARCHZKP_CHECK(to_hex(blake3_xof_512(inp3)) ==
                      "e1be4d7a8ab5560aa4199eea339849ba8e293d55ca0a81006726d184519e647f"
                      "5b49b82f805a538c68915c1ae8035c900fd1d4b13902920fd05e1450822f36de");
    }

    // 3. Domain-separated BLAKE3-256 Merkle tree (0x00 leaf vs 0x01 node) & SIMD batching
    const Digest256 dL = blake3_256(abc);
    const Digest256 dR = blake3_256(seq256);
    std::array<uint8_t, 64> concatLR{};
    std::copy(dL.begin(), dL.end(), concatLR.begin());
    std::copy(dR.begin(), dR.end(), concatLR.begin() + 32);
    std::array<uint8_t, 65> node_msg{};
    node_msg[0] = 0x01U;
    std::copy(dL.begin(), dL.end(), node_msg.begin() + 1);
    std::copy(dR.begin(), dR.end(), node_msg.begin() + 33);
    ARCHZKP_CHECK(blake3_merkle_node(dL, dR) == blake3_256(node_msg));
    ARCHZKP_CHECK(merkle_node_hash(dL, dR) == blake3_merkle_node(dL, dR));
    ARCHZKP_CHECK(blake2b_merkle_node(dL, dR) == blake3_merkle_node(dL, dR));
    ARCHZKP_CHECK(merkle_leaf_hash(concatLR) == blake3_merkle_leaf(concatLR));
    ARCHZKP_CHECK(blake2b_merkle_leaf(concatLR) == blake3_merkle_leaf(concatLR));
    ARCHZKP_CHECK(blake3_merkle_leaf(concatLR) != blake3_merkle_node(dL, dR));

    // CPU Merkle tree build check (exercises AVX-512 / AVX2 + scalar fallback)
    for (size_t n : {size_t(1), size_t(2), size_t(16), size_t(1024)}) {
        std::vector<Digest256> leaves(n);
        for (size_t i = 0; i < n; ++i) {
            uint8_t tmp[8];
            for (int b = 0; b < 8; ++b) tmp[b] = static_cast<uint8_t>((i >> (8 * b)) & 0xFF);
            leaves[i] = blake3_merkle_leaf(tmp);
        }
        std::vector<Digest256> tree;
        build_merkle_tree_from_leaves(leaves, tree, /*prefer_cuda=*/false);
        ARCHZKP_CHECK(tree.size() == 2 * n);
        for (size_t i = 0; i < n; ++i) {
            ARCHZKP_CHECK(tree[n + i] == leaves[i]);
        }
        for (size_t idx = n - 1; idx >= 1; --idx) {
            ARCHZKP_CHECK(tree[idx] == blake3_merkle_node(tree[2 * idx], tree[2 * idx + 1]));
            if (idx == 1) break;
        }
    }

    // CPU salted & unsalted Fp column-leaf batch hashing vs reference streaming Blake3State
    {
        std::mt19937_64 col_rng(0xB1A3E301ULL);
        for (size_t m_rows : {size_t(0), size_t(1), size_t(7), size_t(8), size_t(9),
                              size_t(127), size_t(128), size_t(129), size_t(257)}) {
            for (size_t n_cols : {size_t(1), size_t(7), size_t(8), size_t(17), size_t(65)}) {
                std::vector<Fp> cw(m_rows * n_cols);
                for (size_t i = 0; i < cw.size(); ++i) cw[i] = rand_fp(col_rng);
                std::vector<Salt128> salts(n_cols);
                for (size_t j = 0; j < n_cols; ++j) {
                    for (size_t b = 0; b < 16; ++b) {
                        salts[j][b] = static_cast<uint8_t>((col_rng() >> (8 * (b % 8))) & 0xFFULL);
                    }
                }

                for (bool with_salt : {false, true}) {
                    std::vector<Digest256> batch_leaves;
                    blake3_hash_salted_fp_columns(
                        cw, m_rows, n_cols,
                        with_salt ? std::span<const Salt128>(salts) : std::span<const Salt128>{},
                        batch_leaves, /*prefer_cuda=*/false);
                    ARCHZKP_CHECK(batch_leaves.size() == n_cols);

                    for (size_t j = 0; j < n_cols; ++j) {
                        Blake3State ref_st;
                        ref_st.init();
                        ref_st.update_u8(0x00U);
                        if (with_salt) {
                            ref_st.update(salts[j]);
                        }
                        for (size_t r = 0; r < m_rows; ++r) {
                            ref_st.update_u64_le(cw[r * n_cols + j].v);
                        }
                        ARCHZKP_CHECK(batch_leaves[j] == ref_st.finalize_256());
                    }
                }
            }
        }
    }

    // 3. PrfDeriver determinism & domain separation
    Seed256 seed1{}, seed2{};
    for (size_t i = 0; i < 32; ++i) {
        seed1[i] = static_cast<uint8_t>(i + 1);
        seed2[i] = static_cast<uint8_t>(i + 2);
    }
    PrfDeriver prf1(seed1), prf2(seed2);
    ARCHZKP_CHECK(prf1.derive_column_salt(0, 7) != prf1.derive_column_salt(0, 8));
    ARCHZKP_CHECK(prf1.derive_column_salt(0, 7) != prf1.derive_column_salt(1, 7));
    ARCHZKP_CHECK(prf1.derive_column_salt(0, 7) != prf2.derive_column_salt(0, 7));
    ARCHZKP_CHECK(prf1.derive_ext_blinder(0, 5) != prf1.derive_ext_blinder(0, 6));

    std::vector<Fp> blinders(2048);
    prf1.fill_fp_blinders(3, 9, blinders);
    for (size_t i = 0; i < 2048; ++i) {
        ARCHZKP_CHECK(blinders[i].v < GOLDILOCKS_P);
        ARCHZKP_CHECK(blinders[i] == prf1.derive_fp_blinder(3, 9, i));
    }

    // Verify PrfDeriver keyed BLAKE3-256 / BLAKE3-XOF-512 bit-exactness against Blake3State::init_keyed
    {
        Blake3State ks;
        ks.init_keyed(seed1);
        static constexpr uint8_t kSlTag[12] = {'A', 'Z', 'K', 'P', '_', 'P', 'R', 'F', '_', 'S', 'L', '2'};
        ks.update(kSlTag);
        ks.update_u32_le(5U);
        ks.update_u64_le(12345ULL);
        const Digest256 ref_sl = ks.finalize_256();
        const Salt128 got_sl = prf1.derive_column_salt(5U, 12345ULL);
        for (size_t b = 0; b < 16; ++b) ARCHZKP_CHECK(got_sl[b] == ref_sl[b]);

        std::array<uint8_t, 32> fp_msg{};
        static constexpr uint8_t kFpTag[12] = {'A', 'Z', 'K', 'P', '_', 'P', 'R', 'F', '_', 'F', 'P', '2'};
        std::copy(std::begin(kFpTag), std::end(kFpTag), fp_msg.begin());
        const uint32_t tid = 3U;
        const uint64_t ridx = 9ULL;
        const uint64_t bidx = 77ULL;
        for (int b = 0; b < 4; ++b) fp_msg[12 + b] = static_cast<uint8_t>((tid >> (8 * b)) & 0xFFU);
        for (int b = 0; b < 8; ++b) fp_msg[16 + b] = static_cast<uint8_t>((ridx >> (8 * b)) & 0xFFULL);
        for (int b = 0; b < 8; ++b) fp_msg[24 + b] = static_cast<uint8_t>((bidx >> (8 * b)) & 0xFFULL);
        ARCHZKP_CHECK(reduce_512_mod_p(blake3_xof_512_keyed(seed1, fp_msg)) == prf1.derive_fp_blinder(tid, ridx, bidx));

        Blake3State ex_st;
        ex_st.init_keyed(seed1);
        static constexpr uint8_t kExTag[12] = {'A', 'Z', 'K', 'P', '_', 'P', 'R', 'F', '_', 'E', 'X', '2'};
        ex_st.update(kExTag);
        ex_st.update_u32_le(11U);
        ex_st.update_u64_le(42ULL);
        std::array<uint8_t, 192> xof192{};
        ex_st.finalize(xof192);
        Digest512 d0{}, d1{}, d2{};
        std::copy(xof192.begin() + 0, xof192.begin() + 64, d0.begin());
        std::copy(xof192.begin() + 64, xof192.begin() + 128, d1.begin());
        std::copy(xof192.begin() + 128, xof192.begin() + 192, d2.begin());
        const ExtField ref_ex(reduce_512_mod_p(d0), reduce_512_mod_p(d1), reduce_512_mod_p(d2));
        ARCHZKP_CHECK(prf1.derive_ext_blinder(11U, 42ULL) == ref_ex);
    }

    // 4. Transcript determinism, domain separation, distinct indices, CPU PoW
    Transcript tr_a(DOMAIN_INFER_TRANSCRIPT);
    Transcript tr_b(DOMAIN_INFER_TRANSCRIPT);
    Transcript tr_c(DOMAIN_SETUP_TRANSCRIPT);
    ARCHZKP_CHECK(tr_a.state() == tr_b.state());
    ARCHZKP_CHECK(tr_a.state() != tr_c.state());

    tr_a.absorb_bytes("msg", abc);
    tr_b.absorb_bytes("msg", abc);
    tr_a.absorb_u64("len", 42);
    tr_b.absorb_u64("len", 42);
    tr_a.absorb_digest("root", dL);
    tr_b.absorb_digest("root", dL);
    tr_a.absorb_fp("fp", Fp(123456789ULL));
    tr_b.absorb_fp("fp", Fp(123456789ULL));
    tr_a.absorb_ext("ext", ExtField(Fp(1), Fp(2), Fp(3)));
    tr_b.absorb_ext("ext", ExtField(Fp(1), Fp(2), Fp(3)));
    ARCHZKP_CHECK(tr_a.state() == tr_b.state());

    const Fp sf1 = tr_a.squeeze_fp("r");
    const Fp sf2 = tr_a.squeeze_fp("r");
    ARCHZKP_CHECK(sf1 != sf2);  // State ratcheting
    ARCHZKP_CHECK(sf1 == tr_b.squeeze_fp("r"));
    ARCHZKP_CHECK(sf2 == tr_b.squeeze_fp("r"));

    const auto sv_a = tr_a.squeeze_ext_vec("vec", 8);
    const auto sv_b = tr_b.squeeze_ext_vec("vec", 8);
    ARCHZKP_CHECK(sv_a == sv_b);

    // Exact zero-bias squeeze_u64 determinism & state ratcheting
    const uint64_t su1 = tr_a.squeeze_u64("lift_u64");
    const uint64_t su2 = tr_a.squeeze_u64("lift_u64");
    ARCHZKP_CHECK(su1 != su2);
    ARCHZKP_CHECK(su1 == tr_b.squeeze_u64("lift_u64"));
    ARCHZKP_CHECK(su2 == tr_b.squeeze_u64("lift_u64"));
    ARCHZKP_CHECK(tr_a.state() == tr_b.state());

    // Disjoint 0x02 leading byte check on BLAKE3 Transcript init vs unprefixed & legacy V1 init
    {
        Transcript tr_dom("DOM_CHECK");
        static constexpr const char kInitTagV2[16] = "AZKP_FS_INIT_V2";
        Blake3State unprefixed;
        unprefixed.init();
        unprefixed.update(std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(kInitTagV2), 15));
        unprefixed.update_u64_le(9ULL);
        unprefixed.update(std::span<const uint8_t>(reinterpret_cast<const uint8_t*>("DOM_CHECK"), 9));
        ARCHZKP_CHECK(tr_dom.state() != unprefixed.finalize_256());

        Blake3State prefixed;
        prefixed.init();
        prefixed.update_u8(0x02U);
        prefixed.update(std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(kInitTagV2), 15));
        prefixed.update_u64_le(9ULL);
        prefixed.update(std::span<const uint8_t>(reinterpret_cast<const uint8_t*>("DOM_CHECK"), 9));
        ARCHZKP_CHECK(tr_dom.state() == prefixed.finalize_256());
    }

    // Distinct uniform indices (power-of-2, non-power-of-2, and full saturation)
    for (auto [n_code, q] : std::vector<std::pair<uint64_t, uint32_t>>{
             {1024ULL, 125U}, {1000ULL, 208U}, {32ULL, 32U}}) {
        const auto idx_a = tr_a.squeeze_distinct_indices("cols", n_code, q);
        const auto idx_b = tr_b.squeeze_distinct_indices("cols", n_code, q);
        ARCHZKP_CHECK(idx_a == idx_b);
        ARCHZKP_CHECK(idx_a.size() == q);
        std::unordered_set<uint64_t> uniq(idx_a.begin(), idx_a.end());
        ARCHZKP_CHECK(uniq.size() == q);
        for (uint64_t x : idx_a) {
            ARCHZKP_CHECK(x < n_code);
        }
    }

    // PoW grind + verify (CPU path) + 0x03 41-byte PoW domain separation verification
    for (uint32_t bits : {0U, 8U, 14U}) {
        Transcript tr_p = tr_a;
        Transcript tr_v = tr_a;
        const uint64_t nonce = tr_p.grind_pow("pcs_pow", bits, /*prefer_cuda=*/false);
        ARCHZKP_CHECK(tr_v.verify_pow("pcs_pow", bits, nonce));
        ARCHZKP_CHECK(tr_p.state() == tr_v.state());

        if (bits == 8U) {
            // Recompute 0x02-prefixed BLAKE3 pow_seed and verify winning nonce hashes under 0x03 || pow_seed || LE64(nonce)
            Blake3State ps_st;
            ps_st.init();
            ps_st.update_u8(0x02U);
            ps_st.update(tr_a.state());
            ps_st.update_u8(0x20U);  // OP_POW_SEED
            ps_st.update_u64_le(7ULL);
            ps_st.update(std::span<const uint8_t>(reinterpret_cast<const uint8_t*>("pcs_pow"), 7));
            ps_st.update_u32_le(bits);
            const Digest256 pow_seed = ps_st.finalize_256();

            std::array<uint8_t, 41> msg41{};
            msg41[0] = 0x03U;
            std::copy(pow_seed.begin(), pow_seed.end(), msg41.begin() + 1);
            for (int b = 0; b < 8; ++b) {
                msg41[33 + b] = static_cast<uint8_t>((nonce >> (8 * b)) & 0xFFULL);
            }
            ARCHZKP_CHECK(count_leading_zero_bits(blake3_256(msg41)) >= bits);
        }

        if (bits == 0U) {
            // L-3: pow_bits == 0 must reject non-zero nonce
            ARCHZKP_CHECK(nonce == 0ULL);
            Transcript tr_nonzero = tr_a;
            ARCHZKP_CHECK(!tr_nonzero.verify_pow("pcs_pow", 0U, 0xDEADBEEFULL));
        }
        if (bits >= 8U) {
            // Find a bad nonce that fails verify_pow
            Transcript tr_bad = tr_a;
            bool rejected = false;
            for (uint64_t delta = 1; delta <= 64; ++delta) {
                Transcript tmp = tr_bad;
                if (!tmp.verify_pow("pcs_pow", bits, nonce + delta)) {
                    rejected = true;
                    break;
                }
            }
            ARCHZKP_CHECK(rejected);
        }
    }

    // L-1: pow_bits > 32 must be rejected cleanly
    {
        Transcript tr_over = tr_a;
        bool threw_pow = false;
        try {
            (void)tr_over.grind_pow("pcs_pow", 33U, /*prefer_cuda=*/false);
        } catch (const std::invalid_argument&) {
            threw_pow = true;
        }
        ARCHZKP_CHECK(threw_pow);
        ARCHZKP_CHECK(!tr_over.verify_pow("pcs_pow", 33U, 0ULL));
    }

    std::cout << "[PASS] RFC 7693 BLAKE2b, BLAKE3-256 vectors/SIMD Merkle/columns, PrfDeriver, Transcript & CPU PoW\n";
}

void test_cpu_ntt_and_rs_encode() {
    // 1. Primitive roots of unity for all log2_n = 0..32
    ARCHZKP_CHECK(primitive_root_of_unity(0) == Fp::one());
    ARCHZKP_CHECK(primitive_root_of_unity(6) == Fp(2ULL).pow(39ULL));  // shift-twiddle identity!
    for (uint32_t k = 1; k <= 32U; ++k) {
        const Fp w = primitive_root_of_unity(k);
        const Fp half_pow = w.pow(1ULL << (k - 1U));
        ARCHZKP_CHECK(half_pow == -Fp::one());
        ARCHZKP_CHECK(half_pow * half_pow == Fp::one());
    }

    // 2. Forward + Inverse NTT round-trip + direct evaluation agreement
    std::mt19937_64 rng(0x20260902ULL);
    for (uint32_t log_n : {0U, 1U, 2U, 3U, 5U, 6U, 7U, 10U, 14U}) {
        const size_t n = 1ULL << log_n;
        std::vector<Fp> orig_fp(n);
        std::vector<ExtField> orig_ext(n);
        for (size_t i = 0; i < n; ++i) {
            orig_fp[i] = rand_fp(rng);
            orig_ext[i] = rand_ext(rng);
        }

        auto work_fp = orig_fp;
        auto work_ext = orig_ext;
        ntt_forward_fp(work_fp, /*prefer_cuda=*/false);
        ntt_forward_ext(work_ext, /*prefer_cuda=*/false);

        // Verify natural domain evaluation order
        const size_t checks = std::min<size_t>(n, 64);
        for (size_t j = 0; j < checks; ++j) {
            const size_t idx = (n <= 64) ? j : ((j * 997) % n);
            const Fp pt = ntt_domain_point(n, idx);
            ARCHZKP_CHECK(work_fp[idx] == eval_univariate_fp(orig_fp, pt));
            ARCHZKP_CHECK(work_ext[idx] == eval_univariate_ext(orig_ext, ExtField(pt)));
        }

        ntt_inverse_fp(work_fp, /*prefer_cuda=*/false);
        ntt_inverse_ext(work_ext, /*prefer_cuda=*/false);
        ARCHZKP_CHECK(work_fp == orig_fp);
        ARCHZKP_CHECK(work_ext == orig_ext);
    }

    // 3. 8-coset RS row encoding canonical domain evaluation check
    for (auto [num_rows, k_msg, rate_inv] : std::vector<std::tuple<size_t, size_t, uint32_t>>{
             {3, 1, 8U}, {5, 16, 8U}, {4, 64, 8U}, {3, 256, 8U}, {2, 128, 4U}, {2, 64, 1U}}) {
        const size_t n_code = k_msg * rate_inv;
        std::vector<Fp> coeffs_fp(num_rows * k_msg);
        std::vector<ExtField> coeffs_ext(num_rows * k_msg);
        for (size_t i = 0; i < num_rows * k_msg; ++i) {
            coeffs_fp[i] = rand_fp(rng);
            coeffs_ext[i] = rand_ext(rng);
        }

        std::vector<Fp> cw_fp(num_rows * n_code);
        std::vector<ExtField> cw_ext(num_rows * n_code);
        rs_encode_rows_fp(coeffs_fp, num_rows, k_msg, rate_inv, cw_fp, /*prefer_cuda=*/false);
        rs_encode_rows_ext(coeffs_ext, num_rows, k_msg, rate_inv, cw_ext, /*prefer_cuda=*/false);

        for (size_t r = 0; r < num_rows; ++r) {
            const std::span<const Fp> row_f(coeffs_fp.data() + r * k_msg, k_msg);
            const std::span<const ExtField> row_e(coeffs_ext.data() + r * k_msg, k_msg);
            const size_t stride = std::max<size_t>(1, n_code / 64);
            for (size_t j = 0; j < n_code; j += stride) {
                const Fp x = ntt_domain_point(n_code, j);
                ARCHZKP_CHECK(cw_fp[r * n_code + j] == eval_univariate_fp(row_f, x));
                ARCHZKP_CHECK(cw_ext[r * n_code + j] == eval_univariate_ext(row_e, ExtField(x)));
            }
        }
    }

    // H-2 regression: rs_encode_rows overflow / wraparound inputs must throw std::invalid_argument
    {
        auto expect_rs_throw = [](size_t num_rows, size_t k_msg, uint32_t rate_inv, bool prefer_cuda) {
            std::vector<Fp> empty_f;
            std::vector<ExtField> empty_e;
            bool threw_f = false;
            try {
                rs_encode_rows_fp(empty_f, num_rows, k_msg, rate_inv, empty_f, prefer_cuda);
            } catch (const std::invalid_argument&) {
                threw_f = true;
            }
            ARCHZKP_CHECK(threw_f);

            bool threw_e = false;
            try {
                rs_encode_rows_ext(empty_e, num_rows, k_msg, rate_inv, empty_e, prefer_cuda);
            } catch (const std::invalid_argument&) {
                threw_e = true;
            }
            ARCHZKP_CHECK(threw_e);
        };
        // k_msg * rate_inv wraps 64-bit to 0
        expect_rs_throw(1, size_t(1ULL << 62), 8U, false);
        // k_msg * rate_inv exceeds 2^32 without wrapping 64-bit
        expect_rs_throw(1, size_t(1ULL << 32), 2U, false);
        // num_rows * k_msg and num_rows * n_code wrap 64-bit to 0 with empty spans
        expect_rs_throw(size_t(1ULL << 54), 1024, 8U, false);
        // num_rows == 0 with non-empty span
        {
            std::vector<Fp> one_f(16, Fp::one());
            std::vector<Fp> out_f(128, Fp::zero());
            bool threw_nz = false;
            try {
                rs_encode_rows_fp(one_f, 0, 16, 8U, out_f, false);
            } catch (const std::invalid_argument&) {
                threw_nz = true;
            }
            ARCHZKP_CHECK(threw_nz);
        }
    }

    std::cout << "[PASS] CPU shift-twiddle NTT & 8-coset RS row encoding canonical order (+ H-2 overflow checks)\n";
}

void test_cuda_parity_and_benchmarks() {
#if defined(ARCHZKP_CUDA_ENABLED)
    if (!is_cuda_available()) {
        std::cout << "[SKIP] CUDA compiled in, but no GPU visible in this Slurm allocation\n";
        return;
    }

    std::cout << "[INFO] CUDA GPU detected — running bit-exact CPU == CUDA parity & H100 benchmarks...\n";
    std::mt19937_64 rng(0x20260903ULL);

    // 1. Field & ExtField PTX parity
    {
        constexpr size_t N = 8192;
        std::vector<Fp> af(N), bf(N), g_add(N), g_sub(N), g_mul(N), g_inv(N);
        std::vector<ExtField> ae(N), be(N), g_emul(N), g_einv(N), g_dot3(N / 3);
        const std::array<uint64_t, 6> edge = {
            0ULL, 1ULL, GOLDILOCKS_EPS, 0x100000000ULL, GOLDILOCKS_P - 2ULL, GOLDILOCKS_P - 1ULL};
        for (size_t i = 0; i < N; ++i) {
            af[i] = (i < 6) ? Fp::from_raw_unchecked(edge[i]) : rand_fp(rng);
            bf[i] = (i < 6) ? Fp::from_raw_unchecked(edge[5 - i]) : rand_fp(rng);
            ae[i] = (i < 6) ? ExtField(af[i], bf[i], af[i]) : rand_ext(rng);
            be[i] = (i < 6) ? ExtField(bf[i], af[i], bf[i]) : rand_ext(rng);
        }

        cuda::cuda_field_ops_parity(af, bf, g_add, g_sub, g_mul, g_inv,
                                    ae, be, g_emul, g_einv, g_dot3);
        for (size_t i = 0; i < N; ++i) {
            ARCHZKP_CHECK(g_add[i] == af[i] + bf[i]);
            ARCHZKP_CHECK(g_sub[i] == af[i] - bf[i]);
            ARCHZKP_CHECK(g_mul[i] == af[i] * bf[i]);
            ARCHZKP_CHECK(g_inv[i] == (af[i].is_zero() ? Fp::zero() : af[i].inv()));
            ARCHZKP_CHECK(g_emul[i] == ae[i] * be[i]);
            ARCHZKP_CHECK(g_einv[i] == (ae[i].is_zero() ? ExtField::zero() : ae[i].inv()));
        }
        for (size_t i = 0; i < N / 3; ++i) {
            ARCHZKP_CHECK(g_dot3[i] == ExtField::dot3(ae.data() + 3 * i, be.data() + 3 * i));
        }

        // C-1 regression: explicit PTX WideAcc aliasing parity (add_mul, add_u128, add_u160, sub_u128)
        constexpr size_t M = 4096;
        std::vector<uint64_t> in_lo(M), in_hi(M);
        std::vector<uint32_t> in_cy(M);
        const std::array<uint64_t, 6> u64_edges = {
            0ULL, 1ULL, 0xFFFFFFFFULL, 0x8000000000000000ULL, GOLDILOCKS_P - 1ULL, UINT64_MAX};
        for (size_t i = 0; i < M; ++i) {
            in_lo[i] = (i < 36) ? u64_edges[i / 6] : rng();
            in_hi[i] = (i < 36) ? u64_edges[i % 6] : rng();
            in_cy[i] = static_cast<uint32_t>(i < 36 ? i : (rng() & 0xFFFFU));
        }
        std::vector<uint64_t> am_lo(M), am_hi(M), a128_lo(M), a128_hi(M), a160_lo(M), a160_hi(M), s128_lo(M), s128_hi(M);
        std::vector<uint32_t> am_cy(M), a128_cy(M), a160_cy(M), s128_cy(M);
        cuda::cuda_wide_acc_aliasing_parity(
            in_lo, in_hi, in_cy,
            am_lo, am_hi, am_cy,
            a128_lo, a128_hi, a128_cy,
            a160_lo, a160_hi, a160_cy,
            s128_lo, s128_hi, s128_cy);
        for (size_t i = 0; i < M; ++i) {
            {
                detail::WideAcc w{in_lo[i], in_hi[i], in_cy[i]};
                w.add_mul(w.lo, w.hi);
                w.add_mul(w.hi, w.lo);
                ARCHZKP_CHECK(am_lo[i] == w.lo && am_hi[i] == w.hi && am_cy[i] == w.carry);
            }
            {
                detail::WideAcc w{in_lo[i], in_hi[i], in_cy[i]};
                w.add_u128(w.hi, w.lo);
                ARCHZKP_CHECK(a128_lo[i] == w.lo && a128_hi[i] == w.hi && a128_cy[i] == w.carry);
            }
            {
                detail::WideAcc w{in_lo[i], in_hi[i], in_cy[i]};
                w.add_u160(w.hi, w.lo, w.carry);
                ARCHZKP_CHECK(a160_lo[i] == w.lo && a160_hi[i] == w.hi && a160_cy[i] == w.carry);
            }
            {
                detail::WideAcc w{in_lo[i], in_hi[i], in_cy[i] + 2U};
                w.sub_u128(w.hi, w.lo);
                ARCHZKP_CHECK(s128_lo[i] == w.lo && s128_hi[i] == w.hi && s128_cy[i] == w.carry);
            }
        }
        std::cout << "[PASS] CUDA == CPU bit-exact Field, ExtField & PTX WideAcc aliasing (C-1) parity\n";
    }

    // 2. Merkle tree CPU == CUDA parity + M-5 direct entrypoint validation (n=0, 1, 3)
    {
        std::vector<Digest256> out;
        bool threw0 = false;
        try {
            cuda::cuda_build_merkle_tree_from_leaves(std::span<const Digest256>{}, out);
        } catch (const std::invalid_argument&) {
            threw0 = true;
        }
        ARCHZKP_CHECK(threw0);

        std::vector<Digest256> three(3);
        bool threw3 = false;
        try {
            cuda::cuda_build_merkle_tree_from_leaves(three, out);
        } catch (const std::invalid_argument&) {
            threw3 = true;
        }
        ARCHZKP_CHECK(threw3);

        std::vector<Digest256> one(1);
        one[0] = blake2b_merkle_leaf(std::span<const uint8_t>{});
        std::vector<Digest256> cpu1, gpu1;
        build_merkle_tree_from_leaves(one, cpu1, /*prefer_cuda=*/false);
        cuda::cuda_build_merkle_tree_from_leaves(one, gpu1);
        ARCHZKP_CHECK(cpu1 == gpu1);
    }
    for (size_t n : {size_t(2), size_t(64), size_t(4096), size_t(65536)}) {
        std::vector<Digest256> leaves(n);
        for (size_t i = 0; i < n; ++i) {
            uint8_t buf[16];
            const uint64_t r0 = rng(), r1 = rng();
            for (int b = 0; b < 8; ++b) {
                buf[b] = static_cast<uint8_t>((r0 >> (8 * b)) & 0xFF);
                buf[8 + b] = static_cast<uint8_t>((r1 >> (8 * b)) & 0xFF);
            }
            leaves[i] = blake2b_merkle_leaf(buf);
        }
        std::vector<Digest256> cpu_tree, gpu_tree;
        build_merkle_tree_from_leaves(leaves, cpu_tree, /*prefer_cuda=*/false);
        build_merkle_tree_from_leaves(leaves, gpu_tree, /*prefer_cuda=*/true);
        ARCHZKP_CHECK(cpu_tree == gpu_tree);

        // Subtree-tiled GPU Merkle parity across multiple passes (max_sub_leaves < n)
        if (n == 4096 || n == 65536) {
            for (size_t max_sub : {size_t(16), size_t(256)}) {
                std::vector<Digest256> gpu_tiled;
                cuda::cuda_build_merkle_tree_from_leaves_tiled(leaves, gpu_tiled, max_sub);
                ARCHZKP_CHECK(gpu_tiled == cpu_tree);
            }
        }
    }
    std::cout << "[PASS] CUDA == CPU bit-exact BLAKE3-256 Merkle tree parity (fused 5-level & multi-pass subtree-tiled)\n";

    // 2b. BLAKE3-256 salted & unsalted column-leaf hashing CPU == CUDA bit-exact parity (multi-chunk CV stack)
    {
        for (size_t m_rows : {size_t(0), size_t(1), size_t(7), size_t(8), size_t(31),
                              size_t(32), size_t(33), size_t(127), size_t(128), size_t(129),
                              size_t(256), size_t(513), size_t(1025)}) {
            for (size_t n_cols : {size_t(1), size_t(31), size_t(32), size_t(33), size_t(129)}) {
                std::vector<Fp> cw(m_rows * n_cols);
                for (size_t i = 0; i < cw.size(); ++i) cw[i] = rand_fp(rng);
                std::vector<Salt128> salts(n_cols);
                for (size_t j = 0; j < n_cols; ++j) {
                    const uint64_t r0 = rng(), r1 = rng();
                    for (int b = 0; b < 8; ++b) {
                        salts[j][b] = static_cast<uint8_t>((r0 >> (8 * b)) & 0xFFULL);
                        salts[j][8 + b] = static_cast<uint8_t>((r1 >> (8 * b)) & 0xFFULL);
                    }
                }
                for (bool with_salt : {false, true}) {
                    const std::span<const Salt128> salt_span =
                        with_salt ? std::span<const Salt128>(salts) : std::span<const Salt128>{};
                    std::vector<Digest256> cpu_leaves, gpu_leaves;
                    blake3_hash_salted_fp_columns(cw, m_rows, n_cols, salt_span, cpu_leaves, /*prefer_cuda=*/false);
                    blake3_hash_salted_fp_columns(cw, m_rows, n_cols, salt_span, gpu_leaves, /*prefer_cuda=*/true);
                    ARCHZKP_CHECK(cpu_leaves == gpu_leaves);
                }
            }
        }
        std::cout << "[PASS] CUDA == CPU bit-exact BLAKE3-256 multi-chunk salted/unsalted column-leaf parity\n";
    }

    // 2c. H100 BLAKE3-256 Merkle & Salted Column-Leaf throughput benchmarks
    {
        constexpr size_t kBenchLeaves = 1ULL << 20;  // 1,048,576 leaves -> 1,048,575 internal nodes
        std::vector<Digest256> leaves(kBenchLeaves);
        for (size_t i = 0; i < kBenchLeaves; ++i) {
            const uint64_t x = (i * 0x9E3779B97F4A7C15ULL) ^ 0xA5A5A5A55A5A5A5AULL;
            for (int b = 0; b < 8; ++b) {
                leaves[i][b] = static_cast<uint8_t>((x >> (8 * b)) & 0xFFULL);
                leaves[i][8 + b] = static_cast<uint8_t>(((x ^ 0xFFULL) >> (8 * b)) & 0xFFULL);
                leaves[i][16 + b] = static_cast<uint8_t>(((x + i) >> (8 * b)) & 0xFFULL);
                leaves[i][24 + b] = static_cast<uint8_t>(((x >> 1) >> (8 * b)) & 0xFFULL);
            }
        }
        std::vector<Digest256> tree;
        // Warmup
        cuda::cuda_build_merkle_tree_from_leaves(leaves, tree);
        const auto mt0 = std::chrono::steady_clock::now();
        cuda::cuda_build_merkle_tree_from_leaves(leaves, tree);
        const auto mt1 = std::chrono::steady_clock::now();
        const double merkle_ms = std::chrono::duration<double, std::milli>(mt1 - mt0).count();
        const double m_nodes_per_s = (static_cast<double>(kBenchLeaves - 1ULL) / 1e6) / (merkle_ms / 1e3);
        std::cout << "[BENCH] H100 BLAKE3-256 2^20-leaf fused Merkle tree (incl. H2D+D2H): "
                  << std::fixed << std::setprecision(2) << merkle_ms << " ms ("
                  << m_nodes_per_s << " M nodes/s)\n";

        constexpr size_t kBenchRows = 256;
        constexpr size_t kBenchCols = 65536;  // 256 * 65536 * 8B = 128 MiB + 1 MiB salts
        std::vector<Fp> cw(kBenchRows * kBenchCols);
        for (size_t i = 0; i < cw.size(); ++i) {
            cw[i] = Fp::from_raw_unchecked((i * 0x9E3779B97F4A7C15ULL) % GOLDILOCKS_P);
        }
        std::vector<Salt128> salts(kBenchCols);
        for (size_t j = 0; j < kBenchCols; ++j) {
            salts[j][0] = static_cast<uint8_t>(j & 0xFFU);
            salts[j][1] = static_cast<uint8_t>((j >> 8) & 0xFFU);
        }
        std::vector<Digest256> col_leaves;
        // Warmup
        cuda::cuda_blake3_hash_salted_fp_columns_host(cw, kBenchRows, kBenchCols, salts, col_leaves);
        const auto ct0 = std::chrono::steady_clock::now();
        cuda::cuda_blake3_hash_salted_fp_columns_host(cw, kBenchRows, kBenchCols, salts, col_leaves);
        const auto ct1 = std::chrono::steady_clock::now();
        const double col_ms = std::chrono::duration<double, std::milli>(ct1 - ct0).count();
        const double total_gib =
            static_cast<double>(kBenchCols * (1ULL + 16ULL + kBenchRows * 8ULL)) / (1024.0 * 1024.0 * 1024.0);
        const double gib_per_s = total_gib / (col_ms / 1e3);
        std::cout << "[BENCH] H100 BLAKE3-256 salted column-leaf (256x65536, incl. H2D+D2H): "
                  << std::fixed << std::setprecision(2) << col_ms << " ms ("
                  << gib_per_s << " GiB/s)\n";
    }

    // 3. NTT CPU == CUDA bit-exact parity up to 2^22+
    for (uint32_t log_n : {1U, 4U, 6U, 8U, 12U, 14U, 16U, 20U, 22U}) {
        const size_t n = 1ULL << log_n;
        std::vector<Fp> cpu_fp(n);
        for (size_t i = 0; i < n; ++i) cpu_fp[i] = rand_fp(rng);
        auto gpu_fp = cpu_fp;
        auto orig_fp = cpu_fp;

        ntt_forward_fp(cpu_fp, /*prefer_cuda=*/false);
        ntt_forward_fp(gpu_fp, /*prefer_cuda=*/true);
        ARCHZKP_CHECK(cpu_fp == gpu_fp);

        ntt_inverse_fp(gpu_fp, /*prefer_cuda=*/true);
        ARCHZKP_CHECK(gpu_fp == orig_fp);
    }

    for (uint32_t log_n : {1U, 4U, 6U, 10U, 13U, 16U, 20U, 22U}) {
        const size_t n = 1ULL << log_n;
        std::vector<ExtField> cpu_ext(n);
        for (size_t i = 0; i < n; ++i) cpu_ext[i] = rand_ext(rng);
        auto gpu_ext = cpu_ext;
        auto orig_ext = cpu_ext;

        ntt_forward_ext(cpu_ext, /*prefer_cuda=*/false);
        ntt_forward_ext(gpu_ext, /*prefer_cuda=*/true);
        ARCHZKP_CHECK(cpu_ext == gpu_ext);

        ntt_inverse_ext(gpu_ext, /*prefer_cuda=*/true);
        ARCHZKP_CHECK(gpu_ext == orig_ext);
    }
    std::cout << "[PASS] CUDA == CPU bit-exact NTT parity (Fp & ExtField, 2^1 .. 2^22)\n";

    // 4. 8-Coset RS row encoding CPU == CUDA parity
    for (auto [num_rows, k_msg, rate_inv] : std::vector<std::tuple<size_t, size_t, uint32_t>>{
             {8, 256, 8U}, {16, 4096, 8U}, {4, 65536, 8U}}) {
        const size_t n_code = k_msg * rate_inv;
        std::vector<Fp> coeffs_fp(num_rows * k_msg);
        for (size_t i = 0; i < coeffs_fp.size(); ++i) coeffs_fp[i] = rand_fp(rng);
        std::vector<Fp> cpu_cw(num_rows * n_code), gpu_cw(num_rows * n_code);

        rs_encode_rows_fp(coeffs_fp, num_rows, k_msg, rate_inv, cpu_cw, /*prefer_cuda=*/false);
        rs_encode_rows_fp(coeffs_fp, num_rows, k_msg, rate_inv, gpu_cw, /*prefer_cuda=*/true);
        ARCHZKP_CHECK(cpu_cw == gpu_cw);

        // Also check ExtField 8-coset RS parity on moderate sizes
        if (num_rows * n_code <= (1ULL << 20)) {
            std::vector<ExtField> coeffs_ext(num_rows * k_msg);
            for (size_t i = 0; i < coeffs_ext.size(); ++i) coeffs_ext[i] = rand_ext(rng);
            std::vector<ExtField> cpu_cwe(num_rows * n_code), gpu_cwe(num_rows * n_code);
            rs_encode_rows_ext(coeffs_ext, num_rows, k_msg, rate_inv, cpu_cwe, /*prefer_cuda=*/false);
            rs_encode_rows_ext(coeffs_ext, num_rows, k_msg, rate_inv, gpu_cwe, /*prefer_cuda=*/true);
            ARCHZKP_CHECK(cpu_cwe == gpu_cwe);
        }
    }
    // H-2 CUDA regression: rs_encode_rows overflow / wraparound inputs on GPU path
    {
        std::vector<Fp> empty_f;
        std::vector<ExtField> empty_e;
        for (auto [nr, km, ri] : std::vector<std::tuple<size_t, size_t, uint32_t>>{
                 {1, size_t(1ULL << 62), 8U},
                 {1, size_t(1ULL << 32), 2U},
                 {size_t(1ULL << 54), 1024, 8U}}) {
            bool threw_f = false, threw_e = false;
            try {
                rs_encode_rows_fp(empty_f, nr, km, ri, empty_f, /*prefer_cuda=*/true);
            } catch (const std::invalid_argument&) {
                threw_f = true;
            }
            try {
                rs_encode_rows_ext(empty_e, nr, km, ri, empty_e, /*prefer_cuda=*/true);
            } catch (const std::invalid_argument&) {
                threw_e = true;
            }
            ARCHZKP_CHECK(threw_f && threw_e);
        }
    }
    std::cout << "[PASS] CUDA == CPU bit-exact 8-coset RS row encoding parity (+ H-2 overflow checks)\n";

    // 5. CPU == CUDA 41-byte (0x03 || pow_seed || LE64(nonce)) exact PoW equivalence + H100 28-bit PoW benchmark
    {
        uint32_t legacy_40b_accidental_hits = 0U;
        for (int s_idx = 0; s_idx < 8; ++s_idx) {
            Digest256 pseed{};
            for (size_t i = 0; i < 32; ++i) {
                pseed[i] = static_cast<uint8_t>((rng() & 0xFFULL) ^ (0x80U + s_idx));
            }
            const uint64_t gpu_nonce = cuda::cuda_grind_pow(pseed, 12U);

            // Verify GPU winning nonce hashes to >= 12 leading zero bits under CPU 41-byte BLAKE3(0x03 || pseed || LE64(nonce))
            std::array<uint8_t, 41> msg41{};
            msg41[0] = 0x03U;
            std::copy(pseed.begin(), pseed.end(), msg41.begin() + 1);
            for (int b = 0; b < 8; ++b) {
                msg41[33 + b] = static_cast<uint8_t>((gpu_nonce >> (8 * b)) & 0xFFULL);
            }
            ARCHZKP_CHECK(count_leading_zero_bits(blake3_256(msg41)) >= 12U);

            // Confirm disjointness from legacy 40-byte unprefixed pseed || LE64(nonce) (chance all 8 hit = 2^-96)
            std::array<uint8_t, 40> legacy40{};
            std::copy(pseed.begin(), pseed.end(), legacy40.begin());
            for (int b = 0; b < 8; ++b) {
                legacy40[32 + b] = static_cast<uint8_t>((gpu_nonce >> (8 * b)) & 0xFFULL);
            }
            if (count_leading_zero_bits(blake3_256(legacy40)) >= 12U) {
                ++legacy_40b_accidental_hits;
            }
        }
        ARCHZKP_CHECK(legacy_40b_accidental_hits < 8U);
        std::cout << "[PASS] CUDA == CPU bit-exact 41-byte (0x03-prefixed) PoW hash equivalence\n";

        // Warm up CUDA PoW kernel
        Transcript warm(DOMAIN_INFER_TRANSCRIPT);
        const uint64_t w_nonce = warm.grind_pow("warmup", 12, /*prefer_cuda=*/true);
        Transcript warm_v(DOMAIN_INFER_TRANSCRIPT);
        ARCHZKP_CHECK(warm_v.verify_pow("warmup", 12, w_nonce));
        ARCHZKP_CHECK(warm.state() == warm_v.state());

        std::vector<double> times_ms;
        for (int trial = 0; trial < 5; ++trial) {
            Transcript tr_p(DOMAIN_INFER_TRANSCRIPT);
            tr_p.absorb_u64("trial", static_cast<uint64_t>(trial));
            Transcript tr_v = tr_p;

            const auto t0 = std::chrono::steady_clock::now();
            const uint64_t nonce = tr_p.grind_pow("h100_pow28", 28, /*prefer_cuda=*/true);
            const auto t1 = std::chrono::steady_clock::now();
            const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            times_ms.push_back(ms);

            ARCHZKP_CHECK(tr_v.verify_pow("h100_pow28", 28, nonce));
            ARCHZKP_CHECK(tr_p.state() == tr_v.state());
            std::cout << "[BENCH] H100 28-bit PoW trial " << trial
                      << ": nonce=" << nonce << ", time=" << std::fixed << std::setprecision(2)
                      << ms << " ms" << std::endl;
        }
        std::sort(times_ms.begin(), times_ms.end());
        const double median_ms = times_ms[times_ms.size() / 2];
        std::cout << "[BENCH] H100 28-bit PoW median: " << median_ms << " ms" << std::endl;
        ARCHZKP_CHECK(median_ms < 15.0);
    }

    // 6. H100 2^26-point Goldilocks Fp Four-Step NTT round-trip benchmark
    {
        constexpr size_t N26 = 1ULL << 26;
        std::vector<Fp> data(N26);
        for (size_t i = 0; i < N26; ++i) {
            data[i] = Fp((i * 0x9E3779B97F4A7C15ULL) ^ 0x123456789ABCDEFULL);
        }
        const Fp orig0 = data[0];
        const Fp orig_mid = data[N26 / 3];
        const Fp orig_last = data[N26 - 1];

        const auto t0 = std::chrono::steady_clock::now();
        ntt_forward_fp(data, /*prefer_cuda=*/true);
        const auto t1 = std::chrono::steady_clock::now();
        ntt_inverse_fp(data, /*prefer_cuda=*/true);
        const auto t2 = std::chrono::steady_clock::now();

        ARCHZKP_CHECK(data[0] == orig0);
        ARCHZKP_CHECK(data[N26 / 3] == orig_mid);
        ARCHZKP_CHECK(data[N26 - 1] == orig_last);
        // Spot-check 1024 stride samples for complete round-trip integrity
        for (size_t i = 0; i < N26; i += (N26 / 1024)) {
            ARCHZKP_CHECK(data[i] == Fp((i * 0x9E3779B97F4A7C15ULL) ^ 0x123456789ABCDEFULL));
        }

        const double fwd_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        const double inv_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
        std::cout << "[BENCH] H100 2^26-pt Fp Four-Step NTT (incl. H2D+D2H): fwd="
                  << std::fixed << std::setprecision(2) << fwd_ms
                  << " ms, inv=" << inv_ms << " ms\n";
    }
#else
    std::cout << "[INFO] Pure CPU build (ARCHZKP_CUDA_ENABLED not defined)\n";
#endif
}

}  // namespace

int main() {
    test_fp_and_ext_algebra();
    test_crypto_blake2b_merkle_prf_transcript();
    test_cpu_ntt_and_rs_encode();
    test_cuda_parity_and_benchmarks();
    std::cout << "[PASS] test_m0_field_crypto_ntt ALL CHECKS PASSED\n";
    return 0;
}
