#include "archzkp/pools/setup_link.hpp"

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#if defined(__GLIBC__)
#include <malloc.h>
#endif

#if defined(_OPENMP)
#include <omp.h>
#endif

#if defined(__AVX512F__)
#include <immintrin.h>
#endif

#if !defined(_WIN32)
#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>
#else
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

namespace archzkp {

namespace {

// ============================================================================
// RFC 7693 Personalized BLAKE2b-256 (for exact "ARCHZKP_TOK_V1" Tokenizer Digest)
// ============================================================================

constexpr uint64_t kBlake2bIV[8] = {
    0x6a09e667f3bcc908ULL, 0xbb67ae8584caa73bULL,
    0x3c6ef372fe94f82bULL, 0xa54ff53a5f1d36f1ULL,
    0x510e527fade682d1ULL, 0x9b05688c2b3e6c1fULL,
    0x1f83d9abfb41bd6bULL, 0x5be0cd19137e2179ULL,
};

constexpr uint8_t kBlake2bSigma[12][16] = {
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

inline uint64_t rotr64_local(uint64_t x, uint32_t n) noexcept {
    return (x >> n) | (x << (64U - n));
}

inline uint64_t load_u64_le_local(const uint8_t* p) noexcept {
    return static_cast<uint64_t>(p[0]) |
           (static_cast<uint64_t>(p[1]) << 8) |
           (static_cast<uint64_t>(p[2]) << 16) |
           (static_cast<uint64_t>(p[3]) << 24) |
           (static_cast<uint64_t>(p[4]) << 32) |
           (static_cast<uint64_t>(p[5]) << 40) |
           (static_cast<uint64_t>(p[6]) << 48) |
           (static_cast<uint64_t>(p[7]) << 56);
}

inline void store_u64_le_local(uint8_t* p, uint64_t v) noexcept {
    for (int i = 0; i < 8; ++i) {
        p[i] = static_cast<uint8_t>((v >> (8 * i)) & 0xFFULL);
    }
}

inline void blake2b_g_local(uint64_t& a, uint64_t& b, uint64_t& c, uint64_t& d,
                            uint64_t x, uint64_t y) noexcept {
    a = a + b + x;
    d = rotr64_local(d ^ a, 32);
    c = c + d;
    b = rotr64_local(b ^ c, 24);
    a = a + b + y;
    d = rotr64_local(d ^ a, 16);
    c = c + d;
    b = rotr64_local(b ^ c, 63);
}

Digest256 blake2b_256_personalized(std::string_view person, std::span<const uint8_t> data) {
    ARCHZKP_CHECK(person.size() <= 16);
    uint8_t pblock[16]{};
    if (!person.empty()) {
        std::memcpy(pblock, person.data(), person.size());
    }

    uint64_t h[8];
    for (int i = 0; i < 8; ++i) h[i] = kBlake2bIV[i];
    h[0] ^= 0x01010020ULL;  // fanout=1, depth=1, key_len=0, out_len=32
    h[6] ^= load_u64_le_local(pblock);
    h[7] ^= load_u64_le_local(pblock + 8);

    uint64_t t0 = 0ULL;
    uint64_t t1 = 0ULL;

    auto compress = [&](const uint8_t blk[128], bool last) {
        uint64_t m[16];
        for (int i = 0; i < 16; ++i) m[i] = load_u64_le_local(blk + 8 * i);
        uint64_t v[16];
        for (int i = 0; i < 8; ++i) {
            v[i] = h[i];
            v[i + 8] = kBlake2bIV[i];
        }
        v[12] ^= t0;
        v[13] ^= t1;
        if (last) v[14] = ~v[14];
        for (int r = 0; r < 12; ++r) {
            const uint8_t* s = kBlake2bSigma[r];
            blake2b_g_local(v[0], v[4], v[8], v[12], m[s[0]], m[s[1]]);
            blake2b_g_local(v[1], v[5], v[9], v[13], m[s[2]], m[s[3]]);
            blake2b_g_local(v[2], v[6], v[10], v[14], m[s[4]], m[s[5]]);
            blake2b_g_local(v[3], v[7], v[11], v[15], m[s[6]], m[s[7]]);
            blake2b_g_local(v[0], v[5], v[10], v[15], m[s[8]], m[s[9]]);
            blake2b_g_local(v[1], v[6], v[11], v[12], m[s[10]], m[s[11]]);
            blake2b_g_local(v[2], v[7], v[8], v[13], m[s[12]], m[s[13]]);
            blake2b_g_local(v[3], v[4], v[9], v[14], m[s[14]], m[s[15]]);
        }
        for (int i = 0; i < 8; ++i) h[i] ^= v[i] ^ v[i + 8];
    };

    size_t pos = 0;
    while (data.size() - pos > 128) {
        t0 += 128ULL;
        if (t0 < 128ULL) ++t1;
        compress(data.data() + pos, false);
        pos += 128;
    }
    uint8_t tail[128]{};
    const size_t rem = data.size() - pos;
    if (rem > 0) {
        std::memcpy(tail, data.data() + pos, rem);
    }
    t0 += static_cast<uint64_t>(rem);
    if (t0 < static_cast<uint64_t>(rem)) ++t1;
    compress(tail, true);

    Digest256 out{};
    for (int i = 0; i < 4; ++i) {
        store_u64_le_local(out.data() + 8 * i, h[i]);
    }
    return out;
}

inline bool ct_eq_32_sl(const Digest256& a, const Digest256& b) noexcept {
    uint8_t diff = 0U;
    for (size_t i = 0; i < 32; ++i) {
        diff |= static_cast<uint8_t>(a[i] ^ b[i]);
    }
    return diff == 0U;
}

inline bool is_zero_digest(const Digest256& d) noexcept {
    uint8_t acc = 0;
    for (uint8_t b : d) acc |= b;
    return acc == 0;
}

inline Seed256 derive_sub_seed(const Seed256& base, std::string_view tag) {
    return blake3_256_keyed(
        base, std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(tag.data()), tag.size()));
}

inline void trim_host_heap() noexcept {
#if defined(__GLIBC__)
    (void)::malloc_trim(0);
#endif
}

void zero_fp_range(Fp* base_ptr, size_t from, size_t to) {
    if (to <= from) return;
    const size_t bytes = (to - from) * sizeof(Fp);
    auto* dst = reinterpret_cast<uint8_t*>(base_ptr + from);
#if defined(_OPENMP)
    if (bytes >= (1ULL << 20)) {
        constexpr size_t kChunk = 2ULL << 20;
        const size_t nchunks = (bytes + kChunk - 1ULL) / kChunk;
#pragma omp parallel for schedule(static)
        for (int64_t ci = 0; ci < static_cast<int64_t>(nchunks); ++ci) {
            const size_t off = static_cast<size_t>(ci) * kChunk;
            const size_t len = std::min(kChunk, bytes - off);
            std::memset(dst + off, 0, len);
        }
        return;
    }
#endif
    std::memset(dst, 0, bytes);
}

void copy_fp_parallel(Fp* dst_ptr, const Fp* src_ptr, size_t count) {
    if (count == 0ULL) return;
    const size_t bytes = count * sizeof(Fp);
    auto* dst = reinterpret_cast<uint8_t*>(dst_ptr);
    const auto* src = reinterpret_cast<const uint8_t*>(src_ptr);
#if defined(_OPENMP)
    if (bytes >= (1ULL << 20)) {
        constexpr size_t kChunk = 2ULL << 20;
        const size_t nchunks = (bytes + kChunk - 1ULL) / kChunk;
#pragma omp parallel for schedule(static)
        for (int64_t ci = 0; ci < static_cast<int64_t>(nchunks); ++ci) {
            const size_t off = static_cast<size_t>(ci) * kChunk;
            const size_t len = std::min(kChunk, bytes - off);
            std::memcpy(dst + off, src + off, len);
        }
        return;
    }
#endif
    std::memcpy(dst, src, bytes);
}

// ============================================================================
// Setup Auxiliary Tree (Tree 1) Schema & Indexing (41 Base-Field Tables)
// ============================================================================

enum AuxTableIdx : uint32_t {
    AUX_D_MM = 0,
    AUX_P_NORM = 1,
    AUX_B_GRP_SEL = 2,

    AUX_W_LO = 3,
    AUX_W_HI = 4,
    AUX_GAMMA_LO = 5,
    AUX_GAMMA_HI = 6,
    AUX_BETA_LO = 7,
    AUX_BETA_HI = 8,
    AUX_OMEGA_LO = 9,
    AUX_OMEGA_HI = 10,

    AUX_WID_LO_0 = 11,
    AUX_WID_LO_1 = 12,
    AUX_WID_HI_0 = 13,
    AUX_WID_HI_1 = 14,
    AUX_EMBB_LO_0 = 15,
    AUX_EMBB_LO_1 = 16,
    AUX_EMBB_HI_0 = 17,
    AUX_EMBB_HI_1 = 18,
    AUX_WSWA_LO_0 = 19,
    AUX_WSWA_LO_1 = 20,
    AUX_WSWA_HI_0 = 21,
    AUX_WSWA_HI_1 = 22,
    AUX_EPS_0 = 23,
    AUX_EPS_1 = 24,
    AUX_EPS_2 = 25,

    AUX_DIFF_MM = 26,
    AUX_DIFF_RES = 27,
    AUX_DIFF_NORM1 = 28,
    AUX_DIFF_NORM2 = 29,
    AUX_DIFF_ROPE = 30,
    AUX_DIFF_SWIG = 31,
    AUX_DIFF_SWIU = 32,
    AUX_DIFF_ATTQ = 33,
    AUX_DIFF_ATTK = 34,
    AUX_DIFF_ATTV = 35,

    AUX_MULT_U16 = 36,
    AUX_MULT_NORM_SCALE = 37,
    AUX_MULT_D_MM = 38,
    AUX_MULT_P_NORM = 39,
    AUX_MULT_ACTIVE_READS = 40,

    NUM_SETUP_AUX_TABLES = 41,
};

inline void check_tier_setup_bounds(const TierConfig& t) {
    ARCHZKP_CHECK(is_pow2_u64(t.S_cap) && t.S_cap <= T_U16_SIZE);
    ARCHZKP_CHECK(is_pow2_u64(t.D) && t.D >= 2U);
    ARCHZKP_CHECK(is_pow2_u64(t.R_cap) && t.R_cap < (1U << 24));
    ARCHZKP_CHECK(is_pow2_u64(t.I_mm));
    ARCHZKP_CHECK(is_pow2_u64(t.N_lin) && t.N_lin <= T_U16_SIZE);
    ARCHZKP_CHECK(is_pow2_u64(t.B_norm));
    ARCHZKP_CHECK(is_pow2_u64(t.G_norm) && t.G_norm <= T_U16_SIZE);
    ARCHZKP_CHECK(is_pow2_u64(t.B_swiglu));
    ARCHZKP_CHECK(is_pow2_u64(t.B_rope));
    ARCHZKP_CHECK(is_pow2_u64(t.B_attn));
    ARCHZKP_CHECK(is_pow2_u64(t.B_emb_max));
    ARCHZKP_CHECK(t.T_max >= 1U && t.T_max < (1U << 24));
    ARCHZKP_CHECK(t.F_max() < T_U16_SIZE);
    ARCHZKP_CHECK(t.C_norm_max() < T_U16_SIZE);
}

std::vector<TableRegistration> build_setup_aux_table_regs(const TierConfig& t) {
    const uint32_t D = t.D;
    std::vector<TableRegistration> regs;
    regs.reserve(NUM_SETUP_AUX_TABLES);
    auto add = [&](const char* name, std::vector<uint32_t> shp) {
        regs.push_back(TableRegistration::make(name, std::move(shp)));
    };

    add("su/d_mm", {t.I_mm});
    add("su/p_norm", {t.B_norm});
    add("su/b_grp_sel", {t.B_norm});

    add("su/W_lo", {t.R_cap, D, D});
    add("su/W_hi", {t.R_cap, D, D});
    add("su/gamma_lo", {t.B_norm, D});
    add("su/gamma_hi", {t.B_norm, D});
    add("su/beta_lo", {t.N_lin, D});
    add("su/beta_hi", {t.N_lin, D});
    add("su/omega_lo", {t.B_rope, D / 2U});
    add("su/omega_hi", {t.B_rope, D / 2U});

    add("su/wid_lo_0", {t.I_mm});
    add("su/wid_lo_1", {t.I_mm});
    add("su/wid_hi_0", {t.I_mm});
    add("su/wid_hi_1", {t.I_mm});
    add("su/embb_lo_0", {t.B_emb_max});
    add("su/embb_lo_1", {t.B_emb_max});
    add("su/embb_hi_0", {t.B_emb_max});
    add("su/embb_hi_1", {t.B_emb_max});
    add("su/wswa_lo_0", {t.B_attn});
    add("su/wswa_lo_1", {t.B_attn});
    add("su/wswa_hi_0", {t.B_attn});
    add("su/wswa_hi_1", {t.B_attn});
    add("su/eps_0", {t.G_norm});
    add("su/eps_1", {t.G_norm});
    add("su/eps_2", {t.G_norm});

    add("su/diff_mm", {t.I_mm});
    add("su/diff_res", {t.N_lin});
    add("su/diff_norm1", {t.B_norm});
    add("su/diff_norm2", {t.B_norm});
    add("su/diff_rope", {t.B_rope});
    add("su/diff_swig", {t.B_swiglu});
    add("su/diff_swiu", {t.B_swiglu});
    add("su/diff_attq", {t.B_attn});
    add("su/diff_attk", {t.B_attn});
    add("su/diff_attv", {t.B_attn});

    add("su/mult_u16", {T_U16_SIZE});
    add("su/mult_norm_scale", {T_NORM_SCALE_MAX_DIM});
    add("su/mult_d_mm", {t.N_lin});
    add("su/mult_p_norm", {t.G_norm});
    add("su/mult_active_reads", {t.S_cap});

    ARCHZKP_CHECK(regs.size() == NUM_SETUP_AUX_TABLES);
    return regs;
}

inline PcsColRef mk_stat_ref(const char* lbl,
                             StaticTableIdx tid,
                             std::vector<uint32_t> full_shape,
                             std::vector<uint32_t> kept_axes = {}) {
    PcsColRef r;
    r.label = lbl;
    r.tree_idx = 0;
    r.table_id = static_cast<uint32_t>(tid);
    r.full_shape = std::move(full_shape);
    r.kept_axes = std::move(kept_axes);
    return r;
}

inline PcsColRef mk_aux_ref(const char* lbl,
                            AuxTableIdx tid,
                            std::vector<uint32_t> full_shape,
                            std::vector<uint32_t> kept_axes = {}) {
    PcsColRef r;
    r.label = lbl;
    r.tree_idx = 1;
    r.table_id = static_cast<uint32_t>(tid);
    r.full_shape = std::move(full_shape);
    r.kept_axes = std::move(kept_axes);
    return r;
}

// ============================================================================
// Setup Wire Shape Metadata (Depends ONLY on TierConfig + RegimeParams)
// ============================================================================

struct PwGroupMeta {
    uint32_t num_vars = 0;
    uint32_t degree = 2;
    uint32_t priv_degree = 2;
    uint32_t num_end_values = 0;
};

std::array<PwGroupMeta, NUM_SETUP_PW_GROUPS> get_setup_pw_meta(const TierConfig& t) {
    const uint32_t l_d = log2_exact_u64(t.D);
    const uint32_t l_d2 = log2_exact_u64(t.D / 2U);
    return {{
        {log2_exact_u64(t.S_cap),                           2U, 2U, 2U},   // 0: S_cap
        {log2_exact_u64(t.R_cap) + 2U * l_d,                1U, 1U, 3U},   // 1: W
        {log2_exact_u64(t.B_emb_max),                       2U, 2U, 7U},   // 2: emb
        {log2_exact_u64(t.I_mm),                            2U, 2U, 10U},  // 3: mm
        {log2_exact_u64(t.N_lin),                           2U, 2U, 6U},   // 4: lin
        {log2_exact_u64(t.N_lin) + l_d,                     2U, 2U, 4U},   // 5: beta
        {log2_exact_u64(t.B_norm),                          2U, 2U, 7U},   // 6: norm
        {log2_exact_u64(t.B_norm) + l_d,                    2U, 2U, 5U},   // 7: gamma
        {log2_exact_u64(t.G_norm),                          2U, 2U, 9U},   // 8: g_norm
        {log2_exact_u64(t.B_rope),                          2U, 2U, 5U},   // 9: rope
        {log2_exact_u64(t.B_rope) + l_d2,                   2U, 2U, 4U},   // 10: omega
        {log2_exact_u64(t.B_swiglu),                        2U, 2U, 6U},   // 11: swiglu
        {log2_exact_u64(t.B_attn),                          2U, 2U, 14U},  // 12: attn
    }};
}

std::vector<uint32_t> get_setup_u16_query_log2s(const TierConfig& t) {
    const uint32_t l_d = log2_exact_u64(t.D);
    const uint32_t l_d2 = log2_exact_u64(t.D / 2U);
    const uint32_t l_w = log2_exact_u64(t.R_cap) + 2U * l_d;
    const uint32_t l_gam = log2_exact_u64(t.B_norm) + l_d;
    const uint32_t l_bet = log2_exact_u64(t.N_lin) + l_d;
    const uint32_t l_om = log2_exact_u64(t.B_rope) + l_d2;
    const uint32_t l_mm = log2_exact_u64(t.I_mm);
    const uint32_t l_emb = log2_exact_u64(t.B_emb_max);
    const uint32_t l_lin = log2_exact_u64(t.N_lin);
    const uint32_t l_nrm = log2_exact_u64(t.B_norm);
    const uint32_t l_gn = log2_exact_u64(t.G_norm);
    const uint32_t l_rp = log2_exact_u64(t.B_rope);
    const uint32_t l_sw = log2_exact_u64(t.B_swiglu);
    const uint32_t l_at = log2_exact_u64(t.B_attn);

    return {
        // 1. Limb lookups (33 segments)
        l_w, l_w, l_w,                   // W_lo, W_hi, 4096*W_hi
        l_gam, l_gam, l_gam,             // gamma_lo, gamma_hi, 4096*gamma_hi
        l_bet, l_bet, l_bet,             // beta_lo, beta_hi, 256*beta_hi
        l_om, l_om,                      // omega_lo, omega_hi
        l_mm, l_mm, l_mm,                // wid_lo_0, wid_lo_1, 256*wid_lo_1
        l_mm, l_mm, l_mm,                // wid_hi_0, wid_hi_1, 256*wid_hi_1
        l_emb, l_emb, l_emb,             // embb_lo_0, embb_lo_1, 256*embb_lo_1
        l_emb, l_emb, l_emb,             // embb_hi_0, embb_hi_1, 256*embb_hi_1
        l_at, l_at, l_at,                // wswa_lo_0, wswa_lo_1, 256*wswa_lo_1
        l_at, l_at, l_at,                // wswa_hi_0, wswa_hi_1, 256*wswa_hi_1
        l_gn, l_gn, l_gn, l_gn,          // eps_0, eps_1, eps_2, 4096*eps_2
        // 2. Direct u16 scalar & index bounds (24 segments)
        l_at, l_rp,                      // q_scale, rope_amp
        l_lin, l_lin,                    // fanin_lin, F_max - fanin_lin
        l_gn, l_gn,                      // count_norm, C_norm_max - count_norm
        l_gn, l_gn,                      // pivot_norm - 1, (S_cap - 1) - pivot_norm
        l_emb, l_emb,                    // dst_emb - 1, (S_cap - 1) - dst_emb
        l_mm,                            // src_X
        l_lin, l_lin,                    // src_res, (S_cap - 1) - dst_lin
        l_nrm, l_nrm,                    // src_norm, (S_cap - 1) - dst_norm
        l_rp, l_rp,                      // src_rope, (S_cap - 1) - dst_rope
        l_sw, l_sw, l_sw,                // src_gate, src_up, (S_cap - 1) - dst_swiglu
        l_at, l_at, l_at, l_at,          // src_Q, src_K, src_V, (S_cap - 1) - dst_O
        // 3. Topological difference columns (10 segments)
        l_mm, l_lin, l_nrm, l_nrm, l_rp, l_sw, l_sw, l_at, l_at, l_at,
    };
}

struct StructuralLogUpMeta {
    std::vector<uint32_t> query_log2s;
    uint32_t table_log2 = 0;
};

std::array<StructuralLogUpMeta, NUM_SETUP_STRUCTURAL_LOGUPS> get_setup_structural_meta(const TierConfig& t) {
    const uint32_t l_d = log2_exact_u64(t.D);
    const uint32_t l_s = log2_exact_u64(t.S_cap);
    const uint32_t l_mm = log2_exact_u64(t.I_mm);
    const uint32_t l_lin = log2_exact_u64(t.N_lin);
    const uint32_t l_nrm = log2_exact_u64(t.B_norm);
    const uint32_t l_gn = log2_exact_u64(t.G_norm);
    const uint32_t l_rp = log2_exact_u64(t.B_rope);
    const uint32_t l_sw = log2_exact_u64(t.B_swiglu);
    const uint32_t l_at = log2_exact_u64(t.B_attn);
    const uint32_t l_emb = log2_exact_u64(t.B_emb_max);

    return {{
        {{l_mm}, l_lin},                                                           // 0: fanin_lin
        {{l_nrm}, l_gn},                                                           // 1: count_norm
        {{l_nrm + l_d}, l_gn},                                                     // 2: m_dim
        {{l_gn}, log2_exact_u64(T_NORM_SCALE_MAX_DIM)},                            // 3: norm_scale
        {{l_mm}, l_lin},                                                           // 4: d_mm
        {{l_nrm}, l_gn},                                                           // 5: p_norm + b_grp_sel
        {{l_mm, l_lin, l_nrm, l_rp, l_sw, l_sw, l_at, l_at, l_at}, l_s},           // 6: active_reads
        {{0U, l_emb, l_lin, l_nrm, l_rp, l_sw, l_at}, l_s},                        // 7: ssa_writes
    }};
}

uint64_t compute_setup_required_mask_slots(const TierConfig& t) {
    uint64_t total = 0;
    for (const auto& pm : get_setup_pw_meta(t)) {
        total += static_cast<uint64_t>(pm.num_vars) * pm.degree + pm.priv_degree + 1ULL + pm.num_end_values;
    }
    auto add_logup = [&](const std::vector<uint32_t>& qlogs, uint32_t tlog) {
        // Root zero gate + (K - 1) root merge gates: 7 slots each (ell=0, deg=2, pdeg=2, n_end=4)
        total += static_cast<uint64_t>(qlogs.size()) * 7ULL;
        // H-1(b) pre-beta-pinned degree-3 nonzero gate: 1 s_rm slot + (0*3 + 3 + 1 + 3 = 7) = 8 slots
        total += 8ULL;
        for (uint32_t L : qlogs) {
            total += static_cast<uint64_t>(L) * L + 6ULL * L;
        }
        total += static_cast<uint64_t>(tlog) * tlog + 6ULL * tlog;
    };
    add_logup(get_setup_u16_query_log2s(t), log2_exact_u64(T_U16_SIZE));
    for (const auto& sm : get_setup_structural_meta(t)) {
        add_logup(sm.query_log2s, sm.table_log2);
    }
    // Exact upper bound for PCS Row-Merge Sum-Check across Trees 0 & 1:
    //   1 (tree_sum_slots[0]) + (2 * log2_m_rows_0 + 1) + (2 * log2_m_rows_1 + 1) <= 1 + 25 + 27 = 53
    total += 64ULL;
    return total;
}

JointMatrixLayout build_setup_aux_layout(const TierConfig& tier, const RegimeParams& regime) {
    check_tier_setup_bounds(tier);
    const auto regs = build_setup_aux_table_regs(tier);
    uint64_t total_elems = 0;
    for (const auto& r : regs) total_elems += r.num_elems;

    uint64_t target_k_data = 0;
    if (total_elems <= (1ULL << 23)) {
        // TINY / SMALL (~1.1M elems) -> k_data = 16384 (~74 rows), k_msg = 32768
        target_k_data = 1ULL << 14;
    } else if (total_elems <= (1ULL << 31) + (1ULL << 29)) {
        // 0.5B (~2.15B elems) -> k_data = 2^22 (~516 rows), k_msg = 2^23, n_code = 2^26
        target_k_data = 1ULL << 22;
    } else {
        // 1.5B (~4.3B, ~516 rows) / 3B (~8.6B, ~1028 rows) / 8B (~17.2B, ~2052 rows) -> k_data = 2^23, k_msg = 2^24
        target_k_data = 1ULL << 23;
    }

    const uint64_t min_mask_slots = compute_setup_required_mask_slots(tier);
    const uint64_t b_tail = static_cast<uint64_t>(regime.per_opening_blinding_slots());
    auto lay = JointMatrixLayout::build(
        /*tree_id=*/1U,
        /*is_ext=*/false,
        regs,
        target_k_data,
        b_tail,
        regime,
        /*attach_periodic_mask=*/true,
        min_mask_slots);
    ARCHZKP_CHECK(min_mask_slots <= lay.max_usable_mask_slots(regime.per_opening_blinding_slots()));
    return lay;
}

JointMatrixLayout build_link_mask_layout(const RegimeParams& regime) {
    const std::array<TableRegistration, 1> regs = {
        TableRegistration::make("link/zero_anchor", {1U}),
    };
    return JointMatrixLayout::build(
        /*tree_id=*/2U,
        /*is_ext=*/false,
        regs,
        /*target_k_data=*/1ULL,
        /*b_tail=*/static_cast<uint64_t>(regime.per_opening_blinding_slots()),
        regime,
        /*attach_periodic_mask=*/true,
        /*min_mask_slots=*/256ULL);
}

// ============================================================================
// Shared Prover/Verifier Setup Constraint Builders
// ============================================================================

struct SetupPwGroupSpec {
    std::string stmt_id;
    std::vector<uint32_t> full_shape;
    std::vector<PcsColRef> priv_cols;
    std::vector<PublicCol> pub_cols;
    uint32_t degree = 2;
    uint32_t priv_degree = 2;
    uint32_t num_rels = 1;
};

// Horner-accumulate batched relations with powers of eta: r[0] + eta * r[1] + ... + eta^(k-1) * r[k-1]
template <size_t N>
inline ExtField horner_batch_fp(const std::array<Fp, N>& rels, ExtField eta) noexcept {
    ExtField acc(rels[N - 1]);
    for (int i = static_cast<int>(N) - 2; i >= 0; --i) {
        acc = acc * eta + ExtField(rels[static_cast<size_t>(i)]);
    }
    return acc;
}

template <size_t N>
inline ExtField horner_batch_ext(const std::array<ExtField, N>& rels, ExtField eta) noexcept {
    ExtField acc = rels[N - 1];
    for (int i = static_cast<int>(N) - 2; i >= 0; --i) {
        acc = acc * eta + rels[static_cast<size_t>(i)];
    }
    return acc;
}

SetupPwGroupSpec make_pw_group_spec(size_t g_idx, const TierConfig& t, const TokenizerSpec& tok) {
    const uint32_t D = t.D;
    SetupPwGroupSpec s;
    switch (g_idx) {
        case 0: {
            s.stmt_id = "su/pw_s_cap";
            s.full_shape = {t.S_cap};
            s.priv_cols = {
                mk_stat_ref("active_drawer", ST_ACTIVE_DRAWER, {t.S_cap}),
                mk_aux_ref("mult_active_reads", AUX_MULT_ACTIVE_READS, {t.S_cap}),
            };
            std::vector<Fp> fixed_mask(t.S_cap, Fp::zero());
            fixed_mask[0] = Fp::one();
            for (uint32_t b = 0; b < tok.B_V; ++b) {
                fixed_mask[t.S_cap - tok.B_V + b] = Fp::one();
            }
            s.pub_cols = {PublicCol::explicit_fp("fixed_active_mask", {t.S_cap}, std::move(fixed_mask))};
            s.degree = 2U;
            s.priv_degree = 2U;
            s.num_rels = 3U;
            break;
        }
        case 1: {
            s.stmt_id = "su/pw_W";
            s.full_shape = {t.R_cap, D, D};
            s.priv_cols = {
                mk_stat_ref("W", ST_W, {t.R_cap, D, D}),
                mk_aux_ref("W_lo", AUX_W_LO, {t.R_cap, D, D}),
                mk_aux_ref("W_hi", AUX_W_HI, {t.R_cap, D, D}),
            };
            s.degree = 1U;
            s.priv_degree = 1U;
            s.num_rels = 1U;
            break;
        }
        case 2: {
            s.stmt_id = "su/pw_emb";
            s.full_shape = {t.B_emb_max};
            s.priv_cols = {
                mk_stat_ref("is_real_emb", ST_IS_REAL_EMB, {t.B_emb_max}),
                mk_stat_ref("dst_emb", ST_DST_EMB, {t.B_emb_max}),
                mk_stat_ref("emb_base", ST_EMB_BASE, {t.B_emb_max}),
                mk_aux_ref("embb_lo_0", AUX_EMBB_LO_0, {t.B_emb_max}),
                mk_aux_ref("embb_lo_1", AUX_EMBB_LO_1, {t.B_emb_max}),
                mk_aux_ref("embb_hi_0", AUX_EMBB_HI_0, {t.B_emb_max}),
                mk_aux_ref("embb_hi_1", AUX_EMBB_HI_1, {t.B_emb_max}),
            };
            s.degree = 2U;
            s.priv_degree = 2U;
            s.num_rels = 5U;
            break;
        }
        case 3: {
            s.stmt_id = "su/pw_mm";
            s.full_shape = {t.I_mm};
            s.priv_cols = {
                mk_stat_ref("is_real_mm", ST_IS_REAL_MM, {t.I_mm}),
                mk_stat_ref("src_X", ST_SRC_X, {t.I_mm}),
                mk_stat_ref("acc_slot", ST_ACC_SLOT, {t.I_mm}),
                mk_stat_ref("wid", ST_WID, {t.I_mm}),
                mk_aux_ref("d_mm", AUX_D_MM, {t.I_mm}),
                mk_aux_ref("wid_lo_0", AUX_WID_LO_0, {t.I_mm}),
                mk_aux_ref("wid_lo_1", AUX_WID_LO_1, {t.I_mm}),
                mk_aux_ref("wid_hi_0", AUX_WID_HI_0, {t.I_mm}),
                mk_aux_ref("wid_hi_1", AUX_WID_HI_1, {t.I_mm}),
                mk_aux_ref("diff_mm", AUX_DIFF_MM, {t.I_mm}),
            };
            s.degree = 2U;
            s.priv_degree = 2U;
            s.num_rels = 7U;
            break;
        }
        case 4: {
            s.stmt_id = "su/pw_lin";
            s.full_shape = {t.N_lin};
            s.priv_cols = {
                mk_stat_ref("is_real_lin", ST_IS_REAL_LIN, {t.N_lin}),
                mk_stat_ref("dst_lin", ST_DST_LIN, {t.N_lin}),
                mk_stat_ref("res_en", ST_RES_EN, {t.N_lin}),
                mk_stat_ref("src_res", ST_SRC_RES, {t.N_lin}),
                mk_stat_ref("fanin_lin", ST_FANIN_LIN, {t.N_lin}),
                mk_aux_ref("diff_res", AUX_DIFF_RES, {t.N_lin}),
            };
            s.degree = 2U;
            s.priv_degree = 2U;
            s.num_rels = 7U;
            break;
        }
        case 5: {
            s.stmt_id = "su/pw_beta";
            s.full_shape = {t.N_lin, D};
            s.priv_cols = {
                mk_stat_ref("is_real_lin_2d", ST_IS_REAL_LIN, {t.N_lin, D}, {0U}),
                mk_stat_ref("beta", ST_BETA, {t.N_lin, D}),
                mk_aux_ref("beta_lo", AUX_BETA_LO, {t.N_lin, D}),
                mk_aux_ref("beta_hi", AUX_BETA_HI, {t.N_lin, D}),
            };
            s.degree = 2U;
            s.priv_degree = 2U;
            s.num_rels = 2U;
            break;
        }
        case 6: {
            s.stmt_id = "su/pw_norm";
            s.full_shape = {t.B_norm};
            s.priv_cols = {
                mk_stat_ref("is_real_norm", ST_IS_REAL_NORM, {t.B_norm}),
                mk_stat_ref("src_norm", ST_SRC_NORM, {t.B_norm}),
                mk_stat_ref("dst_norm", ST_DST_NORM, {t.B_norm}),
                mk_aux_ref("p_norm", AUX_P_NORM, {t.B_norm}),
                mk_aux_ref("b_grp_sel", AUX_B_GRP_SEL, {t.B_norm}),
                mk_aux_ref("diff_norm1", AUX_DIFF_NORM1, {t.B_norm}),
                mk_aux_ref("diff_norm2", AUX_DIFF_NORM2, {t.B_norm}),
            };
            s.degree = 2U;
            s.priv_degree = 2U;
            s.num_rels = 6U;
            break;
        }
        case 7: {
            s.stmt_id = "su/pw_gamma";
            s.full_shape = {t.B_norm, D};
            s.priv_cols = {
                mk_stat_ref("is_real_norm_2d", ST_IS_REAL_NORM, {t.B_norm, D}, {0U}),
                mk_stat_ref("valid_norm_col", ST_VALID_NORM_COL, {t.B_norm, D}),
                mk_stat_ref("gamma", ST_GAMMA, {t.B_norm, D}),
                mk_aux_ref("gamma_lo", AUX_GAMMA_LO, {t.B_norm, D}),
                mk_aux_ref("gamma_hi", AUX_GAMMA_HI, {t.B_norm, D}),
            };
            s.degree = 2U;
            s.priv_degree = 2U;
            s.num_rels = 4U;
            break;
        }
        case 8: {
            s.stmt_id = "su/pw_g_norm";
            s.full_shape = {t.G_norm};
            s.priv_cols = {
                mk_stat_ref("b_grp", ST_B_GRP, {t.G_norm}),
                mk_stat_ref("pivot_norm", ST_PIVOT_NORM, {t.G_norm}),
                mk_stat_ref("count_norm", ST_COUNT_NORM, {t.G_norm}),
                mk_stat_ref("eff_dim", ST_EFF_DIM, {t.G_norm}),
                mk_stat_ref("m_dim", ST_M_DIM, {t.G_norm}),
                mk_stat_ref("eps_scaled", ST_EPS_SCALED, {t.G_norm}),
                mk_aux_ref("eps_0", AUX_EPS_0, {t.G_norm}),
                mk_aux_ref("eps_1", AUX_EPS_1, {t.G_norm}),
                mk_aux_ref("eps_2", AUX_EPS_2, {t.G_norm}),
            };
            s.degree = 2U;
            s.priv_degree = 2U;
            s.num_rels = 7U;
            break;
        }
        case 9: {
            s.stmt_id = "su/pw_rope";
            s.full_shape = {t.B_rope};
            s.priv_cols = {
                mk_stat_ref("is_real_rope", ST_IS_REAL_ROPE, {t.B_rope}),
                mk_stat_ref("src_rope", ST_SRC_ROPE, {t.B_rope}),
                mk_stat_ref("dst_rope", ST_DST_ROPE, {t.B_rope}),
                mk_stat_ref("rope_amp", ST_ROPE_AMP, {t.B_rope}),
                mk_aux_ref("diff_rope", AUX_DIFF_ROPE, {t.B_rope}),
            };
            s.degree = 2U;
            s.priv_degree = 2U;
            s.num_rels = 5U;
            break;
        }
        case 10: {
            s.stmt_id = "su/pw_omega";
            s.full_shape = {t.B_rope, D / 2U};
            s.priv_cols = {
                mk_stat_ref("is_real_rope_2d", ST_IS_REAL_ROPE, {t.B_rope, D / 2U}, {0U}),
                mk_stat_ref("Omega", ST_OMEGA, {t.B_rope, D / 2U}),
                mk_aux_ref("omega_lo", AUX_OMEGA_LO, {t.B_rope, D / 2U}),
                mk_aux_ref("omega_hi", AUX_OMEGA_HI, {t.B_rope, D / 2U}),
            };
            s.degree = 2U;
            s.priv_degree = 2U;
            s.num_rels = 2U;
            break;
        }
        case 11: {
            s.stmt_id = "su/pw_swiglu";
            s.full_shape = {t.B_swiglu};
            s.priv_cols = {
                mk_stat_ref("is_real_swiglu", ST_IS_REAL_SWIGLU, {t.B_swiglu}),
                mk_stat_ref("src_gate", ST_SRC_GATE, {t.B_swiglu}),
                mk_stat_ref("src_up", ST_SRC_UP, {t.B_swiglu}),
                mk_stat_ref("dst_swiglu", ST_DST_SWIGLU, {t.B_swiglu}),
                mk_aux_ref("diff_swig", AUX_DIFF_SWIG, {t.B_swiglu}),
                mk_aux_ref("diff_swiu", AUX_DIFF_SWIU, {t.B_swiglu}),
            };
            s.degree = 2U;
            s.priv_degree = 2U;
            s.num_rels = 6U;
            break;
        }
        case 12: {
            s.stmt_id = "su/pw_attn";
            s.full_shape = {t.B_attn};
            s.priv_cols = {
                mk_stat_ref("is_real_attn", ST_IS_REAL_ATTN, {t.B_attn}),
                mk_stat_ref("src_Q", ST_SRC_Q, {t.B_attn}),
                mk_stat_ref("src_K", ST_SRC_K, {t.B_attn}),
                mk_stat_ref("src_V", ST_SRC_V, {t.B_attn}),
                mk_stat_ref("dst_O", ST_DST_O, {t.B_attn}),
                mk_stat_ref("q_scale", ST_Q_SCALE, {t.B_attn}),
                mk_stat_ref("W_swa", ST_W_SWA, {t.B_attn}),
                mk_aux_ref("wswa_lo_0", AUX_WSWA_LO_0, {t.B_attn}),
                mk_aux_ref("wswa_lo_1", AUX_WSWA_LO_1, {t.B_attn}),
                mk_aux_ref("wswa_hi_0", AUX_WSWA_HI_0, {t.B_attn}),
                mk_aux_ref("wswa_hi_1", AUX_WSWA_HI_1, {t.B_attn}),
                mk_aux_ref("diff_attq", AUX_DIFF_ATTQ, {t.B_attn}),
                mk_aux_ref("diff_attk", AUX_DIFF_ATTK, {t.B_attn}),
                mk_aux_ref("diff_attv", AUX_DIFF_ATTV, {t.B_attn}),
            };
            s.degree = 2U;
            s.priv_degree = 2U;
            s.num_rels = 12U;
            break;
        }
        default:
            throw std::out_of_range("Invalid Setup PwGroup index");
    }
    return s;
}

PointwisePolyCallback make_pw_group_poly(size_t g_idx, const TierConfig& t, const TokenizerSpec& tok, ExtField eta) {
    static const Fp k1 = Fp::one();
    static const Fp kNeg1 = -Fp::one();
    static const Fp k2_16 = Fp::from_raw_unchecked(1ULL << 16);
    static const Fp k2_19 = Fp::from_raw_unchecked(1ULL << 19);
    static const Fp k2_23 = Fp::from_raw_unchecked(1ULL << 23);
    static const Fp k2_32 = Fp::from_raw_unchecked(1ULL << 32);

    static const ExtField e1 = ExtField::one();
    static const ExtField e2_16(k2_16);
    static const ExtField e2_19(k2_19);
    static const ExtField e2_23(k2_23);
    static const ExtField e2_32(k2_32);

    PointwisePolyCallback cb;
    cb.degree = (g_idx == 1) ? 1U : 2U;
    cb.priv_degree = (g_idx == 1) ? 1U : 2U;

    switch (g_idx) {
        case 0: {
            cb.eval_fp_to_ext = [eta](const Fp* p, const Fp* b) -> ExtField {
                const Fp om_a = k1 - p[0];
                const std::array<Fp, 3> r = {
                    b[0] * (p[0] - k1),
                    p[0] * (p[0] - k1),
                    om_a * p[1],
                };
                return horner_batch_fp(r, eta);
            };
            cb.eval_ext = [eta](const ExtField* p, const ExtField* b) -> ExtField {
                const ExtField om_a = e1 - p[0];
                const std::array<ExtField, 3> r = {
                    b[0] * (p[0] - e1),
                    p[0] * (p[0] - e1),
                    om_a * p[1],
                };
                return horner_batch_ext(r, eta);
            };
            GpuPolyBuilder gb;
            gb.load_priv(0U).one_minus().store_tmp(0U);
            gb.load_tmp(0U).load_priv(1U).mul();
            gb.load_priv(0U).dup().add_fp(kNeg1).mul().horner_step(eta);
            gb.load_pub(0U).load_priv(0U).add_fp(kNeg1).mul().horner_step(eta);
            cb.gpu_prog = std::move(gb).build();
            break;
        }
        case 1: {
            cb.eval_fp = [](const Fp* p, const Fp*) -> Fp {
                return (p[0] + k2_19) - p[1] - k2_16 * p[2];
            };
            cb.eval_ext = [](const ExtField* p, const ExtField*) -> ExtField {
                return (p[0] + e2_19) - p[1] - e2_16 * p[2];
            };
            GpuPolyBuilder gb;
            gb.load_priv(0U).add_fp(k2_19)
                .load_priv(1U).sub()
                .load_priv(2U).scale_fp(k2_16).sub();
            cb.gpu_prog = std::move(gb).build();
            break;
        }
        case 2: {
            const Fp c_max = Fp::from_raw_unchecked(static_cast<uint64_t>(t.R_cap - tok.B_tok));
            const ExtField ec_max(c_max);
            cb.eval_fp_to_ext = [eta, c_max](const Fp* p, const Fp*) -> ExtField {
                const Fp om = k1 - p[0];
                const std::array<Fp, 5> r = {
                    p[0] * (p[0] - k1),
                    om * (p[1] - k1),
                    om * p[2],
                    p[2] - p[3] - k2_16 * p[4],
                    (c_max - p[2]) - p[5] - k2_16 * p[6],
                };
                return horner_batch_fp(r, eta);
            };
            cb.eval_ext = [eta, ec_max](const ExtField* p, const ExtField*) -> ExtField {
                const ExtField om = e1 - p[0];
                const std::array<ExtField, 5> r = {
                    p[0] * (p[0] - e1),
                    om * (p[1] - e1),
                    om * p[2],
                    p[2] - p[3] - e2_16 * p[4],
                    (ec_max - p[2]) - p[5] - e2_16 * p[6],
                };
                return horner_batch_ext(r, eta);
            };
            GpuPolyBuilder gb;
            gb.load_priv(0U).one_minus().store_tmp(0U);
            gb.const_fp(c_max).load_priv(2U).sub()
                .load_priv(5U).sub()
                .load_priv(6U).scale_fp(k2_16).sub();
            gb.load_priv(2U).load_priv(3U).sub()
                .load_priv(4U).scale_fp(k2_16).sub().horner_step(eta);
            gb.load_tmp(0U).load_priv(2U).mul().horner_step(eta);
            gb.load_tmp(0U).load_priv(1U).add_fp(kNeg1).mul().horner_step(eta);
            gb.load_priv(0U).dup().add_fp(kNeg1).mul().horner_step(eta);
            cb.gpu_prog = std::move(gb).build();
            break;
        }
        case 3: {
            const Fp c_max = Fp::from_raw_unchecked(static_cast<uint64_t>(t.R_cap - 1U));
            const ExtField ec_max(c_max);
            cb.eval_fp_to_ext = [eta, c_max](const Fp* p, const Fp*) -> ExtField {
                const Fp om = k1 - p[0];
                const std::array<Fp, 7> r = {
                    p[0] * (p[0] - k1),
                    om * p[1],
                    om * p[2],
                    om * p[3],
                    p[3] - p[5] - k2_16 * p[6],
                    (c_max - p[3]) - p[7] - k2_16 * p[8],
                    p[9] - (p[4] - p[1] - k1),
                };
                return horner_batch_fp(r, eta);
            };
            cb.eval_ext = [eta, ec_max](const ExtField* p, const ExtField*) -> ExtField {
                const ExtField om = e1 - p[0];
                const std::array<ExtField, 7> r = {
                    p[0] * (p[0] - e1),
                    om * p[1],
                    om * p[2],
                    om * p[3],
                    p[3] - p[5] - e2_16 * p[6],
                    (ec_max - p[3]) - p[7] - e2_16 * p[8],
                    p[9] - (p[4] - p[1] - e1),
                };
                return horner_batch_ext(r, eta);
            };
            GpuPolyBuilder gb;
            gb.load_priv(0U).one_minus().store_tmp(0U);
            gb.load_priv(9U).load_priv(4U).load_priv(1U).sub().add_fp(kNeg1).sub();
            gb.const_fp(c_max).load_priv(3U).sub()
                .load_priv(7U).sub()
                .load_priv(8U).scale_fp(k2_16).sub().horner_step(eta);
            gb.load_priv(3U).load_priv(5U).sub()
                .load_priv(6U).scale_fp(k2_16).sub().horner_step(eta);
            gb.load_tmp(0U).load_priv(3U).mul().horner_step(eta);
            gb.load_tmp(0U).load_priv(2U).mul().horner_step(eta);
            gb.load_tmp(0U).load_priv(1U).mul().horner_step(eta);
            gb.load_priv(0U).dup().add_fp(kNeg1).mul().horner_step(eta);
            cb.gpu_prog = std::move(gb).build();
            break;
        }
        case 4: {
            cb.eval_fp_to_ext = [eta](const Fp* p, const Fp*) -> ExtField {
                const Fp om_lin = k1 - p[0];
                const Fp om_res = k1 - p[2];
                const std::array<Fp, 7> r = {
                    p[0] * (p[0] - k1),
                    p[2] * (p[2] - k1),
                    om_lin * (p[1] - k1),
                    om_lin * p[2],
                    om_res * p[3],
                    om_lin * p[4],
                    p[5] - (p[1] - p[3] - k1),
                };
                return horner_batch_fp(r, eta);
            };
            cb.eval_ext = [eta](const ExtField* p, const ExtField*) -> ExtField {
                const ExtField om_lin = e1 - p[0];
                const ExtField om_res = e1 - p[2];
                const std::array<ExtField, 7> r = {
                    p[0] * (p[0] - e1),
                    p[2] * (p[2] - e1),
                    om_lin * (p[1] - e1),
                    om_lin * p[2],
                    om_res * p[3],
                    om_lin * p[4],
                    p[5] - (p[1] - p[3] - e1),
                };
                return horner_batch_ext(r, eta);
            };
            GpuPolyBuilder gb;
            gb.load_priv(0U).one_minus().store_tmp(0U);
            gb.load_priv(2U).one_minus().store_tmp(1U);
            gb.load_priv(5U).load_priv(1U).load_priv(3U).sub().add_fp(kNeg1).sub();
            gb.load_tmp(0U).load_priv(4U).mul().horner_step(eta);
            gb.load_tmp(1U).load_priv(3U).mul().horner_step(eta);
            gb.load_tmp(0U).load_priv(2U).mul().horner_step(eta);
            gb.load_tmp(0U).load_priv(1U).add_fp(kNeg1).mul().horner_step(eta);
            gb.load_priv(2U).dup().add_fp(kNeg1).mul().horner_step(eta);
            gb.load_priv(0U).dup().add_fp(kNeg1).mul().horner_step(eta);
            cb.gpu_prog = std::move(gb).build();
            break;
        }
        case 5: {
            cb.eval_fp_to_ext = [eta](const Fp* p, const Fp*) -> ExtField {
                const std::array<Fp, 2> r = {
                    (k1 - p[0]) * p[1],
                    (p[1] + k2_23) - p[2] - k2_16 * p[3],
                };
                return horner_batch_fp(r, eta);
            };
            cb.eval_ext = [eta](const ExtField* p, const ExtField*) -> ExtField {
                const std::array<ExtField, 2> r = {
                    (e1 - p[0]) * p[1],
                    (p[1] + e2_23) - p[2] - e2_16 * p[3],
                };
                return horner_batch_ext(r, eta);
            };
            GpuPolyBuilder gb;
            gb.load_priv(1U).add_fp(k2_23)
                .load_priv(2U).sub()
                .load_priv(3U).scale_fp(k2_16).sub();
            gb.load_priv(0U).one_minus().load_priv(1U).mul().horner_step(eta);
            cb.gpu_prog = std::move(gb).build();
            break;
        }
        case 6: {
            cb.eval_fp_to_ext = [eta](const Fp* p, const Fp*) -> ExtField {
                const Fp om = k1 - p[0];
                const std::array<Fp, 6> r = {
                    p[0] * (p[0] - k1),
                    om * p[1],
                    om * (p[2] - k1),
                    om * p[4],
                    p[5] - (p[3] - p[1] - k1),
                    p[6] - (p[2] - p[3]),
                };
                return horner_batch_fp(r, eta);
            };
            cb.eval_ext = [eta](const ExtField* p, const ExtField*) -> ExtField {
                const ExtField om = e1 - p[0];
                const std::array<ExtField, 6> r = {
                    p[0] * (p[0] - e1),
                    om * p[1],
                    om * (p[2] - e1),
                    om * p[4],
                    p[5] - (p[3] - p[1] - e1),
                    p[6] - (p[2] - p[3]),
                };
                return horner_batch_ext(r, eta);
            };
            GpuPolyBuilder gb;
            gb.load_priv(0U).one_minus().store_tmp(0U);
            gb.load_priv(6U).load_priv(2U).load_priv(3U).sub().sub();
            gb.load_priv(5U).load_priv(3U).load_priv(1U).sub().add_fp(kNeg1).sub().horner_step(eta);
            gb.load_tmp(0U).load_priv(4U).mul().horner_step(eta);
            gb.load_tmp(0U).load_priv(2U).add_fp(kNeg1).mul().horner_step(eta);
            gb.load_tmp(0U).load_priv(1U).mul().horner_step(eta);
            gb.load_priv(0U).dup().add_fp(kNeg1).mul().horner_step(eta);
            cb.gpu_prog = std::move(gb).build();
            break;
        }
        case 7: {
            cb.eval_fp_to_ext = [eta](const Fp* p, const Fp*) -> ExtField {
                const std::array<Fp, 4> r = {
                    p[1] * (p[1] - k1),
                    (k1 - p[0]) * p[1],
                    (k1 - p[1]) * p[2],
                    (p[2] + k2_19) - p[3] - k2_16 * p[4],
                };
                return horner_batch_fp(r, eta);
            };
            cb.eval_ext = [eta](const ExtField* p, const ExtField*) -> ExtField {
                const std::array<ExtField, 4> r = {
                    p[1] * (p[1] - e1),
                    (e1 - p[0]) * p[1],
                    (e1 - p[1]) * p[2],
                    (p[2] + e2_19) - p[3] - e2_16 * p[4],
                };
                return horner_batch_ext(r, eta);
            };
            GpuPolyBuilder gb;
            gb.load_priv(2U).add_fp(k2_19)
                .load_priv(3U).sub()
                .load_priv(4U).scale_fp(k2_16).sub();
            gb.load_priv(1U).one_minus().load_priv(2U).mul().horner_step(eta);
            gb.load_priv(0U).one_minus().load_priv(1U).mul().horner_step(eta);
            gb.load_priv(1U).dup().add_fp(kNeg1).mul().horner_step(eta);
            cb.gpu_prog = std::move(gb).build();
            break;
        }
        case 8: {
            cb.eval_fp_to_ext = [eta](const Fp* p, const Fp*) -> ExtField {
                const Fp om = k1 - p[0];
                const std::array<Fp, 7> r = {
                    p[0] * (p[0] - k1),
                    om * p[2],
                    om * (p[3] - k1),
                    om * (p[1] - k1),
                    om * (p[5] - k1),
                    p[4] - p[0] * p[3],
                    (p[5] - k1) - p[6] - k2_16 * p[7] - k2_32 * p[8],
                };
                return horner_batch_fp(r, eta);
            };
            cb.eval_ext = [eta](const ExtField* p, const ExtField*) -> ExtField {
                const ExtField om = e1 - p[0];
                const std::array<ExtField, 7> r = {
                    p[0] * (p[0] - e1),
                    om * p[2],
                    om * (p[3] - e1),
                    om * (p[1] - e1),
                    om * (p[5] - e1),
                    p[4] - p[0] * p[3],
                    (p[5] - e1) - p[6] - e2_16 * p[7] - e2_32 * p[8],
                };
                return horner_batch_ext(r, eta);
            };
            GpuPolyBuilder gb;
            gb.load_priv(0U).one_minus().store_tmp(0U);
            gb.load_priv(5U).add_fp(kNeg1)
                .load_priv(6U).sub()
                .load_priv(7U).scale_fp(k2_16).sub()
                .load_priv(8U).scale_fp(k2_32).sub();
            gb.load_priv(4U).load_priv(0U).load_priv(3U).mul().sub().horner_step(eta);
            gb.load_tmp(0U).load_priv(5U).add_fp(kNeg1).mul().horner_step(eta);
            gb.load_tmp(0U).load_priv(1U).add_fp(kNeg1).mul().horner_step(eta);
            gb.load_tmp(0U).load_priv(3U).add_fp(kNeg1).mul().horner_step(eta);
            gb.load_tmp(0U).load_priv(2U).mul().horner_step(eta);
            gb.load_priv(0U).dup().add_fp(kNeg1).mul().horner_step(eta);
            cb.gpu_prog = std::move(gb).build();
            break;
        }
        case 9: {
            cb.eval_fp_to_ext = [eta](const Fp* p, const Fp*) -> ExtField {
                const Fp om = k1 - p[0];
                const std::array<Fp, 5> r = {
                    p[0] * (p[0] - k1),
                    om * p[1],
                    om * (p[2] - k1),
                    om * p[3],
                    p[4] - (p[2] - p[1] - k1),
                };
                return horner_batch_fp(r, eta);
            };
            cb.eval_ext = [eta](const ExtField* p, const ExtField*) -> ExtField {
                const ExtField om = e1 - p[0];
                const std::array<ExtField, 5> r = {
                    p[0] * (p[0] - e1),
                    om * p[1],
                    om * (p[2] - e1),
                    om * p[3],
                    p[4] - (p[2] - p[1] - e1),
                };
                return horner_batch_ext(r, eta);
            };
            GpuPolyBuilder gb;
            gb.load_priv(0U).one_minus().store_tmp(0U);
            gb.load_priv(4U).load_priv(2U).load_priv(1U).sub().add_fp(kNeg1).sub();
            gb.load_tmp(0U).load_priv(3U).mul().horner_step(eta);
            gb.load_tmp(0U).load_priv(2U).add_fp(kNeg1).mul().horner_step(eta);
            gb.load_tmp(0U).load_priv(1U).mul().horner_step(eta);
            gb.load_priv(0U).dup().add_fp(kNeg1).mul().horner_step(eta);
            cb.gpu_prog = std::move(gb).build();
            break;
        }
        case 10: {
            cb.eval_fp_to_ext = [eta](const Fp* p, const Fp*) -> ExtField {
                const std::array<Fp, 2> r = {
                    (k1 - p[0]) * p[1],
                    p[1] - p[2] - k2_16 * p[3],
                };
                return horner_batch_fp(r, eta);
            };
            cb.eval_ext = [eta](const ExtField* p, const ExtField*) -> ExtField {
                const std::array<ExtField, 2> r = {
                    (e1 - p[0]) * p[1],
                    p[1] - p[2] - e2_16 * p[3],
                };
                return horner_batch_ext(r, eta);
            };
            GpuPolyBuilder gb;
            gb.load_priv(1U).load_priv(2U).sub()
                .load_priv(3U).scale_fp(k2_16).sub();
            gb.load_priv(0U).one_minus().load_priv(1U).mul().horner_step(eta);
            cb.gpu_prog = std::move(gb).build();
            break;
        }
        case 11: {
            cb.eval_fp_to_ext = [eta](const Fp* p, const Fp*) -> ExtField {
                const Fp om = k1 - p[0];
                const std::array<Fp, 6> r = {
                    p[0] * (p[0] - k1),
                    om * p[1],
                    om * p[2],
                    om * (p[3] - k1),
                    p[4] - (p[3] - p[1] - k1),
                    p[5] - (p[3] - p[2] - k1),
                };
                return horner_batch_fp(r, eta);
            };
            cb.eval_ext = [eta](const ExtField* p, const ExtField*) -> ExtField {
                const ExtField om = e1 - p[0];
                const std::array<ExtField, 6> r = {
                    p[0] * (p[0] - e1),
                    om * p[1],
                    om * p[2],
                    om * (p[3] - e1),
                    p[4] - (p[3] - p[1] - e1),
                    p[5] - (p[3] - p[2] - e1),
                };
                return horner_batch_ext(r, eta);
            };
            GpuPolyBuilder gb;
            gb.load_priv(0U).one_minus().store_tmp(0U);
            gb.load_priv(5U).load_priv(3U).load_priv(2U).sub().add_fp(kNeg1).sub();
            gb.load_priv(4U).load_priv(3U).load_priv(1U).sub().add_fp(kNeg1).sub().horner_step(eta);
            gb.load_tmp(0U).load_priv(3U).add_fp(kNeg1).mul().horner_step(eta);
            gb.load_tmp(0U).load_priv(2U).mul().horner_step(eta);
            gb.load_tmp(0U).load_priv(1U).mul().horner_step(eta);
            gb.load_priv(0U).dup().add_fp(kNeg1).mul().horner_step(eta);
            cb.gpu_prog = std::move(gb).build();
            break;
        }
        case 12: {
            const Fp c_tmax = Fp::from_raw_unchecked(static_cast<uint64_t>(t.T_max));
            const ExtField ec_tmax(c_tmax);
            cb.eval_fp_to_ext = [eta, c_tmax](const Fp* p, const Fp*) -> ExtField {
                const Fp om = k1 - p[0];
                const std::array<Fp, 12> r = {
                    p[0] * (p[0] - k1),
                    om * p[1],
                    om * p[2],
                    om * p[3],
                    om * (p[4] - k1),
                    om * p[5],
                    om * (p[6] - k1),
                    (p[6] - k1) - p[7] - k2_16 * p[8],
                    (c_tmax - p[6]) - p[9] - k2_16 * p[10],
                    p[11] - (p[4] - p[1] - k1),
                    p[12] - (p[4] - p[2] - k1),
                    p[13] - (p[4] - p[3] - k1),
                };
                return horner_batch_fp(r, eta);
            };
            cb.eval_ext = [eta, ec_tmax](const ExtField* p, const ExtField*) -> ExtField {
                const ExtField om = e1 - p[0];
                const std::array<ExtField, 12> r = {
                    p[0] * (p[0] - e1),
                    om * p[1],
                    om * p[2],
                    om * p[3],
                    om * (p[4] - e1),
                    om * p[5],
                    om * (p[6] - e1),
                    (p[6] - e1) - p[7] - e2_16 * p[8],
                    (ec_tmax - p[6]) - p[9] - e2_16 * p[10],
                    p[11] - (p[4] - p[1] - e1),
                    p[12] - (p[4] - p[2] - e1),
                    p[13] - (p[4] - p[3] - e1),
                };
                return horner_batch_ext(r, eta);
            };
            GpuPolyBuilder gb;
            gb.load_priv(0U).one_minus().store_tmp(0U);
            gb.load_priv(13U).load_priv(4U).load_priv(3U).sub().add_fp(kNeg1).sub();
            gb.load_priv(12U).load_priv(4U).load_priv(2U).sub().add_fp(kNeg1).sub().horner_step(eta);
            gb.load_priv(11U).load_priv(4U).load_priv(1U).sub().add_fp(kNeg1).sub().horner_step(eta);
            gb.const_fp(c_tmax).load_priv(6U).sub()
                .load_priv(9U).sub()
                .load_priv(10U).scale_fp(k2_16).sub().horner_step(eta);
            gb.load_priv(6U).add_fp(kNeg1)
                .load_priv(7U).sub()
                .load_priv(8U).scale_fp(k2_16).sub().horner_step(eta);
            gb.load_tmp(0U).load_priv(6U).add_fp(kNeg1).mul().horner_step(eta);
            gb.load_tmp(0U).load_priv(5U).mul().horner_step(eta);
            gb.load_tmp(0U).load_priv(4U).add_fp(kNeg1).mul().horner_step(eta);
            gb.load_tmp(0U).load_priv(3U).mul().horner_step(eta);
            gb.load_tmp(0U).load_priv(2U).mul().horner_step(eta);
            gb.load_tmp(0U).load_priv(1U).mul().horner_step(eta);
            gb.load_priv(0U).dup().add_fp(kNeg1).mul().horner_step(eta);
            cb.gpu_prog = std::move(gb).build();
            break;
        }
        default:
            throw std::out_of_range("Invalid Setup PwGroup index");
    }
    static constexpr std::array<size_t, NUM_SETUP_PW_GROUPS> kPwPrivCounts = {
        2U, 3U, 7U, 10U, 6U, 4U, 7U, 5U, 9U, 5U, 4U, 6U, 14U};
    static constexpr std::array<size_t, NUM_SETUP_PW_GROUPS> kPwPubCounts = {
        1U, 0U, 0U, 0U, 0U, 0U, 0U, 0U, 0U, 0U, 0U, 0U, 0U};
    ARCHZKP_CHECK(validate_gpu_poly_prog(cb.gpu_prog, kPwPrivCounts[g_idx], kPwPubCounts[g_idx]));
    return cb;
}

std::pair<std::vector<LogUpQuerySpec>, LogUpTableSpec> build_setup_u16_lookup(const TierConfig& t) {
    const uint32_t D = t.D;
    const Fp kNeg1 = -Fp::one();
    const Fp k256 = Fp::from_raw_unchecked(256ULL);
    const Fp k4096 = Fp::from_raw_unchecked(4096ULL);
    const Fp kSmax = Fp::from_raw_unchecked(static_cast<uint64_t>(t.S_cap - 1U));
    const Fp kFmax = Fp::from_raw_unchecked(static_cast<uint64_t>(t.F_max()));
    const Fp kCmax = Fp::from_raw_unchecked(static_cast<uint64_t>(t.C_norm_max()));

    std::vector<LogUpQuerySpec> q;
    q.reserve(67);

    auto add_q = [&](const char* lbl, PcsColRef col, Fp scale = Fp::one(), Fp shift = Fp::zero()) {
        LogUpQuerySpec s;
        s.label = lbl;
        s.full_shape = col.full_shape;
        s.cols = {LookupAffineCol::from_priv(std::move(col), scale, shift)};
        s.mu_is_public = true;
        s.mu_pub = PublicCol::const_one(s.full_shape);
        q.push_back(std::move(s));
    };

    // 1. Limb lookups (33 segments)
    add_q("u16/W_lo", mk_aux_ref("W_lo", AUX_W_LO, {t.R_cap, D, D}));
    add_q("u16/W_hi", mk_aux_ref("W_hi", AUX_W_HI, {t.R_cap, D, D}));
    add_q("u16/W_hi4k", mk_aux_ref("W_hi", AUX_W_HI, {t.R_cap, D, D}), k4096);

    add_q("u16/gam_lo", mk_aux_ref("gamma_lo", AUX_GAMMA_LO, {t.B_norm, D}));
    add_q("u16/gam_hi", mk_aux_ref("gamma_hi", AUX_GAMMA_HI, {t.B_norm, D}));
    add_q("u16/gam_hi4k", mk_aux_ref("gamma_hi", AUX_GAMMA_HI, {t.B_norm, D}), k4096);

    add_q("u16/bet_lo", mk_aux_ref("beta_lo", AUX_BETA_LO, {t.N_lin, D}));
    add_q("u16/bet_hi", mk_aux_ref("beta_hi", AUX_BETA_HI, {t.N_lin, D}));
    add_q("u16/bet_hi256", mk_aux_ref("beta_hi", AUX_BETA_HI, {t.N_lin, D}), k256);

    add_q("u16/om_lo", mk_aux_ref("omega_lo", AUX_OMEGA_LO, {t.B_rope, D / 2U}));
    add_q("u16/om_hi", mk_aux_ref("omega_hi", AUX_OMEGA_HI, {t.B_rope, D / 2U}));

    add_q("u16/wid_l0", mk_aux_ref("wid_lo_0", AUX_WID_LO_0, {t.I_mm}));
    add_q("u16/wid_l1", mk_aux_ref("wid_lo_1", AUX_WID_LO_1, {t.I_mm}));
    add_q("u16/wid_l1s", mk_aux_ref("wid_lo_1", AUX_WID_LO_1, {t.I_mm}), k256);

    add_q("u16/wid_h0", mk_aux_ref("wid_hi_0", AUX_WID_HI_0, {t.I_mm}));
    add_q("u16/wid_h1", mk_aux_ref("wid_hi_1", AUX_WID_HI_1, {t.I_mm}));
    add_q("u16/wid_h1s", mk_aux_ref("wid_hi_1", AUX_WID_HI_1, {t.I_mm}), k256);

    add_q("u16/emb_l0", mk_aux_ref("embb_lo_0", AUX_EMBB_LO_0, {t.B_emb_max}));
    add_q("u16/emb_l1", mk_aux_ref("embb_lo_1", AUX_EMBB_LO_1, {t.B_emb_max}));
    add_q("u16/emb_l1s", mk_aux_ref("embb_lo_1", AUX_EMBB_LO_1, {t.B_emb_max}), k256);

    add_q("u16/emb_h0", mk_aux_ref("embb_hi_0", AUX_EMBB_HI_0, {t.B_emb_max}));
    add_q("u16/emb_h1", mk_aux_ref("embb_hi_1", AUX_EMBB_HI_1, {t.B_emb_max}));
    add_q("u16/emb_h1s", mk_aux_ref("embb_hi_1", AUX_EMBB_HI_1, {t.B_emb_max}), k256);

    add_q("u16/swa_l0", mk_aux_ref("wswa_lo_0", AUX_WSWA_LO_0, {t.B_attn}));
    add_q("u16/swa_l1", mk_aux_ref("wswa_lo_1", AUX_WSWA_LO_1, {t.B_attn}));
    add_q("u16/swa_l1s", mk_aux_ref("wswa_lo_1", AUX_WSWA_LO_1, {t.B_attn}), k256);

    add_q("u16/swa_h0", mk_aux_ref("wswa_hi_0", AUX_WSWA_HI_0, {t.B_attn}));
    add_q("u16/swa_h1", mk_aux_ref("wswa_hi_1", AUX_WSWA_HI_1, {t.B_attn}));
    add_q("u16/swa_h1s", mk_aux_ref("wswa_hi_1", AUX_WSWA_HI_1, {t.B_attn}), k256);

    add_q("u16/eps_0", mk_aux_ref("eps_0", AUX_EPS_0, {t.G_norm}));
    add_q("u16/eps_1", mk_aux_ref("eps_1", AUX_EPS_1, {t.G_norm}));
    add_q("u16/eps_2", mk_aux_ref("eps_2", AUX_EPS_2, {t.G_norm}));
    add_q("u16/eps_2s", mk_aux_ref("eps_2", AUX_EPS_2, {t.G_norm}), k4096);

    // 2. Direct u16 scalar & index bounds (24 segments)
    add_q("u16/q_scale", mk_stat_ref("q_scale", ST_Q_SCALE, {t.B_attn}));
    add_q("u16/rope_amp", mk_stat_ref("rope_amp", ST_ROPE_AMP, {t.B_rope}));

    add_q("u16/fanin_lo", mk_stat_ref("fanin_lin", ST_FANIN_LIN, {t.N_lin}));
    add_q("u16/fanin_hi", mk_stat_ref("fanin_lin", ST_FANIN_LIN, {t.N_lin}), kNeg1, kFmax);

    add_q("u16/cnorm_lo", mk_stat_ref("count_norm", ST_COUNT_NORM, {t.G_norm}));
    add_q("u16/cnorm_hi", mk_stat_ref("count_norm", ST_COUNT_NORM, {t.G_norm}), kNeg1, kCmax);

    add_q("u16/piv_lo", mk_stat_ref("pivot_norm", ST_PIVOT_NORM, {t.G_norm}), Fp::one(), kNeg1);
    add_q("u16/piv_hi", mk_stat_ref("pivot_norm", ST_PIVOT_NORM, {t.G_norm}), kNeg1, kSmax);

    add_q("u16/demb_lo", mk_stat_ref("dst_emb", ST_DST_EMB, {t.B_emb_max}), Fp::one(), kNeg1);
    add_q("u16/demb_hi", mk_stat_ref("dst_emb", ST_DST_EMB, {t.B_emb_max}), kNeg1, kSmax);

    add_q("u16/srcX_lo", mk_stat_ref("src_X", ST_SRC_X, {t.I_mm}));

    add_q("u16/sres_lo", mk_stat_ref("src_res", ST_SRC_RES, {t.N_lin}));
    add_q("u16/dlin_hi", mk_stat_ref("dst_lin", ST_DST_LIN, {t.N_lin}), kNeg1, kSmax);

    add_q("u16/snrm_lo", mk_stat_ref("src_norm", ST_SRC_NORM, {t.B_norm}));
    add_q("u16/dnrm_hi", mk_stat_ref("dst_norm", ST_DST_NORM, {t.B_norm}), kNeg1, kSmax);

    add_q("u16/srp_lo", mk_stat_ref("src_rope", ST_SRC_ROPE, {t.B_rope}));
    add_q("u16/drp_hi", mk_stat_ref("dst_rope", ST_DST_ROPE, {t.B_rope}), kNeg1, kSmax);

    add_q("u16/sgat_lo", mk_stat_ref("src_gate", ST_SRC_GATE, {t.B_swiglu}));
    add_q("u16/sup_lo", mk_stat_ref("src_up", ST_SRC_UP, {t.B_swiglu}));
    add_q("u16/dswi_hi", mk_stat_ref("dst_swiglu", ST_DST_SWIGLU, {t.B_swiglu}), kNeg1, kSmax);

    add_q("u16/sQ_lo", mk_stat_ref("src_Q", ST_SRC_Q, {t.B_attn}));
    add_q("u16/sK_lo", mk_stat_ref("src_K", ST_SRC_K, {t.B_attn}));
    add_q("u16/sV_lo", mk_stat_ref("src_V", ST_SRC_V, {t.B_attn}));
    add_q("u16/dO_hi", mk_stat_ref("dst_O", ST_DST_O, {t.B_attn}), kNeg1, kSmax);

    // 3. Topological difference columns (10 segments)
    add_q("u16/diff_mm", mk_aux_ref("diff_mm", AUX_DIFF_MM, {t.I_mm}));
    add_q("u16/diff_res", mk_aux_ref("diff_res", AUX_DIFF_RES, {t.N_lin}));
    add_q("u16/diff_n1", mk_aux_ref("diff_norm1", AUX_DIFF_NORM1, {t.B_norm}));
    add_q("u16/diff_n2", mk_aux_ref("diff_norm2", AUX_DIFF_NORM2, {t.B_norm}));
    add_q("u16/diff_rp", mk_aux_ref("diff_rope", AUX_DIFF_ROPE, {t.B_rope}));
    add_q("u16/diff_sg", mk_aux_ref("diff_swig", AUX_DIFF_SWIG, {t.B_swiglu}));
    add_q("u16/diff_su", mk_aux_ref("diff_swiu", AUX_DIFF_SWIU, {t.B_swiglu}));
    add_q("u16/diff_aq", mk_aux_ref("diff_attq", AUX_DIFF_ATTQ, {t.B_attn}));
    add_q("u16/diff_ak", mk_aux_ref("diff_attk", AUX_DIFF_ATTK, {t.B_attn}));
    add_q("u16/diff_av", mk_aux_ref("diff_attv", AUX_DIFF_ATTV, {t.B_attn}));

    ARCHZKP_CHECK(q.size() == 67);

    LogUpTableSpec tbl;
    tbl.label = "T_u16";
    tbl.full_shape = {T_U16_SIZE};
    tbl.cols = {LookupAffineCol::from_pub(PublicCol::lut_u16())};
    tbl.mult_is_public = false;
    tbl.mult_priv = mk_aux_ref("mult_u16", AUX_MULT_U16, {T_U16_SIZE});

    return {std::move(q), std::move(tbl)};
}

struct StructuralLogUpSpec {
    std::string stmt_id;
    std::vector<LogUpQuerySpec> queries;
    LogUpTableSpec table;
};

std::vector<StructuralLogUpSpec> build_setup_structural_logups(const TierConfig& t) {
    const uint32_t D = t.D;
    std::vector<StructuralLogUpSpec> out;
    out.reserve(NUM_SETUP_STRUCTURAL_LOGUPS);

    auto mk_q_priv_mu = [](const char* lbl, std::vector<uint32_t> shp,
                           std::vector<LookupAffineCol> cols, PcsColRef mu) {
        LogUpQuerySpec s;
        s.label = lbl;
        s.full_shape = std::move(shp);
        s.cols = std::move(cols);
        s.mu_is_public = false;
        s.mu_priv = std::move(mu);
        return s;
    };

    auto mk_q_pub_one = [](const char* lbl, std::vector<uint32_t> shp,
                           std::vector<LookupAffineCol> cols) {
        LogUpQuerySpec s;
        s.label = lbl;
        s.full_shape = shp;
        s.cols = std::move(cols);
        s.mu_is_public = true;
        s.mu_pub = PublicCol::const_one(std::move(shp));
        return s;
    };

    // 0. Exact fanin_lin per linear slot
    {
        StructuralLogUpSpec lu;
        lu.stmt_id = "su/lu_fanin_lin";
        lu.queries = {mk_q_priv_mu(
            "mm_acc", {t.I_mm},
            {LookupAffineCol::from_priv(mk_stat_ref("acc_slot", ST_ACC_SLOT, {t.I_mm}))},
            mk_stat_ref("is_real_mm", ST_IS_REAL_MM, {t.I_mm}))};
        lu.table.label = "lin_slots";
        lu.table.full_shape = {t.N_lin};
        lu.table.cols = {LookupAffineCol::from_pub(PublicCol::physical_index({t.N_lin}, {}, "u_lin"))};
        lu.table.mult_is_public = false;
        lu.table.mult_priv = mk_stat_ref("fanin_lin", ST_FANIN_LIN, {t.N_lin});
        out.push_back(std::move(lu));
    }

    // 1. Exact count_norm per RMSNorm group
    {
        StructuralLogUpSpec lu;
        lu.stmt_id = "su/lu_count_norm";
        lu.queries = {mk_q_priv_mu(
            "norm_grp", {t.B_norm},
            {LookupAffineCol::from_priv(mk_stat_ref("grp_id", ST_GRP_ID, {t.B_norm}))},
            mk_stat_ref("is_real_norm", ST_IS_REAL_NORM, {t.B_norm}))};
        lu.table.label = "norm_groups";
        lu.table.full_shape = {t.G_norm};
        lu.table.cols = {LookupAffineCol::from_pub(PublicCol::physical_index({t.G_norm}, {}, "g_norm"))};
        lu.table.mult_is_public = false;
        lu.table.mult_priv = mk_stat_ref("count_norm", ST_COUNT_NORM, {t.G_norm});
        out.push_back(std::move(lu));
    }

    // 2. Exact m_dim (active valid columns) per RMSNorm group
    {
        StructuralLogUpSpec lu;
        lu.stmt_id = "su/lu_m_dim";
        lu.queries = {mk_q_priv_mu(
            "norm_cols", {t.B_norm, D},
            {LookupAffineCol::from_priv(mk_stat_ref("grp_id_2d", ST_GRP_ID, {t.B_norm, D}, {0U}))},
            mk_stat_ref("valid_norm_col", ST_VALID_NORM_COL, {t.B_norm, D}))};
        lu.table.label = "norm_groups_mdim";
        lu.table.full_shape = {t.G_norm};
        lu.table.cols = {LookupAffineCol::from_pub(PublicCol::physical_index({t.G_norm}, {}, "g_norm"))};
        lu.table.mult_is_public = false;
        lu.table.mult_priv = mk_stat_ref("m_dim", ST_M_DIM, {t.G_norm});
        out.push_back(std::move(lu));
    }

    // 3. Authoritative T_norm_scale binding: (eff_dim[g], num_scale[g]) in T_norm_scale
    {
        StructuralLogUpSpec lu;
        lu.stmt_id = "su/lu_norm_scale";
        lu.queries = {mk_q_pub_one(
            "grp_scale", {t.G_norm},
            {
                LookupAffineCol::from_priv(mk_stat_ref("eff_dim", ST_EFF_DIM, {t.G_norm})),
                LookupAffineCol::from_priv(mk_stat_ref("num_scale", ST_NUM_SCALE, {t.G_norm})),
            })};
        lu.table.label = "T_norm_scale";
        lu.table.full_shape = {T_NORM_SCALE_MAX_DIM};
        lu.table.cols = {
            LookupAffineCol::from_pub(PublicCol::lut_norm_dim()),
            LookupAffineCol::from_pub(PublicCol::lut_norm_scale()),
        };
        lu.table.mult_is_public = false;
        lu.table.mult_priv = mk_aux_ref("mult_norm_scale", AUX_MULT_NORM_SCALE, {T_NORM_SCALE_MAX_DIM});
        out.push_back(std::move(lu));
    }

    // 4. Key lookup d_mm[i] == dst_lin[acc_slot[i]] (also proves acc_slot[i] < N_lin!)
    {
        StructuralLogUpSpec lu;
        lu.stmt_id = "su/lu_d_mm";
        lu.queries = {mk_q_pub_one(
            "mm_dst_q", {t.I_mm},
            {
                LookupAffineCol::from_priv(mk_stat_ref("acc_slot", ST_ACC_SLOT, {t.I_mm})),
                LookupAffineCol::from_priv(mk_aux_ref("d_mm", AUX_D_MM, {t.I_mm})),
            })};
        lu.table.label = "lin_dst_t";
        lu.table.full_shape = {t.N_lin};
        lu.table.cols = {
            LookupAffineCol::from_pub(PublicCol::physical_index({t.N_lin}, {}, "u_lin")),
            LookupAffineCol::from_priv(mk_stat_ref("dst_lin", ST_DST_LIN, {t.N_lin})),
        };
        lu.table.mult_is_public = false;
        lu.table.mult_priv = mk_aux_ref("mult_d_mm", AUX_MULT_D_MM, {t.N_lin});
        out.push_back(std::move(lu));
    }

    // 5. Key lookup (p_norm[u], b_grp_sel[u]) == (pivot_norm[grp_id[u]], b_grp[grp_id[u]]) (also proves grp_id < G_norm!)
    {
        StructuralLogUpSpec lu;
        lu.stmt_id = "su/lu_p_norm";
        lu.queries = {mk_q_pub_one(
            "norm_piv_q", {t.B_norm},
            {
                LookupAffineCol::from_priv(mk_stat_ref("grp_id", ST_GRP_ID, {t.B_norm})),
                LookupAffineCol::from_priv(mk_aux_ref("p_norm", AUX_P_NORM, {t.B_norm})),
                LookupAffineCol::from_priv(mk_aux_ref("b_grp_sel", AUX_B_GRP_SEL, {t.B_norm})),
            })};
        lu.table.label = "norm_piv_t";
        lu.table.full_shape = {t.G_norm};
        lu.table.cols = {
            LookupAffineCol::from_pub(PublicCol::physical_index({t.G_norm}, {}, "g_norm")),
            LookupAffineCol::from_priv(mk_stat_ref("pivot_norm", ST_PIVOT_NORM, {t.G_norm})),
            LookupAffineCol::from_priv(mk_stat_ref("b_grp", ST_B_GRP, {t.G_norm})),
        };
        lu.table.mult_is_public = false;
        lu.table.mult_priv = mk_aux_ref("mult_p_norm", AUX_MULT_P_NORM, {t.G_norm});
        out.push_back(std::move(lu));
    }

    // 6. Active read ports only read active drawers (combined with (1 - active_drawer) * mult_active_reads == 0)
    {
        StructuralLogUpSpec lu;
        lu.stmt_id = "su/lu_active_reads";
        lu.queries = {
            mk_q_priv_mu("rd_mm", {t.I_mm}, {LookupAffineCol::from_priv(mk_stat_ref("src_X", ST_SRC_X, {t.I_mm}))},
                         mk_stat_ref("is_real_mm", ST_IS_REAL_MM, {t.I_mm})),
            mk_q_priv_mu("rd_res", {t.N_lin}, {LookupAffineCol::from_priv(mk_stat_ref("src_res", ST_SRC_RES, {t.N_lin}))},
                         mk_stat_ref("res_en", ST_RES_EN, {t.N_lin})),
            mk_q_priv_mu("rd_norm", {t.B_norm}, {LookupAffineCol::from_priv(mk_stat_ref("src_norm", ST_SRC_NORM, {t.B_norm}))},
                         mk_stat_ref("is_real_norm", ST_IS_REAL_NORM, {t.B_norm})),
            mk_q_priv_mu("rd_rope", {t.B_rope}, {LookupAffineCol::from_priv(mk_stat_ref("src_rope", ST_SRC_ROPE, {t.B_rope}))},
                         mk_stat_ref("is_real_rope", ST_IS_REAL_ROPE, {t.B_rope})),
            mk_q_priv_mu("rd_gate", {t.B_swiglu}, {LookupAffineCol::from_priv(mk_stat_ref("src_gate", ST_SRC_GATE, {t.B_swiglu}))},
                         mk_stat_ref("is_real_swiglu", ST_IS_REAL_SWIGLU, {t.B_swiglu})),
            mk_q_priv_mu("rd_up", {t.B_swiglu}, {LookupAffineCol::from_priv(mk_stat_ref("src_up", ST_SRC_UP, {t.B_swiglu}))},
                         mk_stat_ref("is_real_swiglu", ST_IS_REAL_SWIGLU, {t.B_swiglu})),
            mk_q_priv_mu("rd_Q", {t.B_attn}, {LookupAffineCol::from_priv(mk_stat_ref("src_Q", ST_SRC_Q, {t.B_attn}))},
                         mk_stat_ref("is_real_attn", ST_IS_REAL_ATTN, {t.B_attn})),
            mk_q_priv_mu("rd_K", {t.B_attn}, {LookupAffineCol::from_priv(mk_stat_ref("src_K", ST_SRC_K, {t.B_attn}))},
                         mk_stat_ref("is_real_attn", ST_IS_REAL_ATTN, {t.B_attn})),
            mk_q_priv_mu("rd_V", {t.B_attn}, {LookupAffineCol::from_priv(mk_stat_ref("src_V", ST_SRC_V, {t.B_attn}))},
                         mk_stat_ref("is_real_attn", ST_IS_REAL_ATTN, {t.B_attn})),
        };
        lu.table.label = "active_drawers_rd";
        lu.table.full_shape = {t.S_cap};
        lu.table.cols = {LookupAffineCol::from_pub(PublicCol::physical_index({t.S_cap}, {}, "s_id"))};
        lu.table.mult_is_public = false;
        lu.table.mult_priv = mk_aux_ref("mult_active_reads", AUX_MULT_ACTIVE_READS, {t.S_cap});
        out.push_back(std::move(lu));
    }

    // 7. Single Static Assignment (SSA): [0] + all active write ports hit each active drawer with exact mult 1
    {
        StructuralLogUpSpec lu;
        lu.stmt_id = "su/lu_ssa_writes";
        lu.queries = {
            mk_q_pub_one("wr_zero", {1U}, {LookupAffineCol::from_pub(PublicCol::const_fp({1U}, Fp::zero(), "zero_drawer"))}),
            mk_q_priv_mu("wr_emb", {t.B_emb_max}, {LookupAffineCol::from_priv(mk_stat_ref("dst_emb", ST_DST_EMB, {t.B_emb_max}))},
                         mk_stat_ref("is_real_emb", ST_IS_REAL_EMB, {t.B_emb_max})),
            mk_q_priv_mu("wr_lin", {t.N_lin}, {LookupAffineCol::from_priv(mk_stat_ref("dst_lin", ST_DST_LIN, {t.N_lin}))},
                         mk_stat_ref("is_real_lin", ST_IS_REAL_LIN, {t.N_lin})),
            mk_q_priv_mu("wr_norm", {t.B_norm}, {LookupAffineCol::from_priv(mk_stat_ref("dst_norm", ST_DST_NORM, {t.B_norm}))},
                         mk_stat_ref("is_real_norm", ST_IS_REAL_NORM, {t.B_norm})),
            mk_q_priv_mu("wr_rope", {t.B_rope}, {LookupAffineCol::from_priv(mk_stat_ref("dst_rope", ST_DST_ROPE, {t.B_rope}))},
                         mk_stat_ref("is_real_rope", ST_IS_REAL_ROPE, {t.B_rope})),
            mk_q_priv_mu("wr_swi", {t.B_swiglu}, {LookupAffineCol::from_priv(mk_stat_ref("dst_swiglu", ST_DST_SWIGLU, {t.B_swiglu}))},
                         mk_stat_ref("is_real_swiglu", ST_IS_REAL_SWIGLU, {t.B_swiglu})),
            mk_q_priv_mu("wr_attn", {t.B_attn}, {LookupAffineCol::from_priv(mk_stat_ref("dst_O", ST_DST_O, {t.B_attn}))},
                         mk_stat_ref("is_real_attn", ST_IS_REAL_ATTN, {t.B_attn})),
        };
        lu.table.label = "active_drawers_wr";
        lu.table.full_shape = {t.S_cap};
        lu.table.cols = {LookupAffineCol::from_pub(PublicCol::physical_index({t.S_cap}, {}, "s_id"))};
        lu.table.mult_is_public = false;
        lu.table.mult_priv = mk_stat_ref("active_drawer", ST_ACTIVE_DRAWER, {t.S_cap});
        out.push_back(std::move(lu));
    }

    ARCHZKP_CHECK(out.size() == NUM_SETUP_STRUCTURAL_LOGUPS);
    return out;
}

// ============================================================================
// Prover-Side Direct Packed Matrix Builders (Zero Duplicate Buffers!)
// ============================================================================

AlignedFpBuffer pack_static_master_buffer(const StaticModelBundle& model,
                                          const JointMatrixLayout& layout) {
    const auto schema = build_static_table_schema(model.tier);
    ARCHZKP_CHECK(schema.size() == NUM_STATIC_TABLES);
    ARCHZKP_CHECK(!layout.is_ext);
    ARCHZKP_CHECK(layout.tables.size() == NUM_STATIC_TABLES);

    const size_t k_data = static_cast<size_t>(layout.k_data);
    const size_t total_elems = static_cast<size_t>(layout.m_rows) * k_data;
    AlignedFpBuffer packed_fp(total_elems, /*zero_init_parallel=*/false);
    Fp* base_ptr = packed_fp.data();

    // Zero all regions outside ST_W in parallel (avoids touching the 64 GiB ST_W region twice!).
    const auto& ew = layout.tables[ST_W];
    const size_t w_begin = static_cast<size_t>(ew.row_start) * k_data + static_cast<size_t>(ew.col_start);
    const size_t w_end = w_begin + static_cast<size_t>(ew.num_elems);
    ARCHZKP_CHECK(w_end <= total_elems);
    zero_fp_range(base_ptr, 0ULL, w_begin);
    zero_fp_range(base_ptr, w_end, total_elems);

    auto table_dst = [&](StaticTableIdx idx) -> Fp* {
        const auto& e = layout.tables[idx];
        ARCHZKP_CHECK(e.num_elems == schema[idx].num_elems);
        const size_t off = static_cast<size_t>(e.row_start) * k_data + static_cast<size_t>(e.col_start);
        ARCHZKP_CHECK(off + static_cast<size_t>(e.num_elems) <= total_elems);
        return base_ptr + off;
    };

    auto copy_u32 = [&](StaticTableIdx idx, const std::vector<uint32_t>& src) {
        ARCHZKP_CHECK(src.size() == schema[idx].num_elems);
        Fp* dst = table_dst(idx);
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (src.size() >= 16384)
#endif
        for (int64_t i = 0; i < static_cast<int64_t>(src.size()); ++i) {
            dst[static_cast<size_t>(i)] = Fp::from_raw_unchecked(static_cast<uint64_t>(src[static_cast<size_t>(i)]));
        }
    };
    auto copy_i32 = [&](StaticTableIdx idx, const std::vector<int32_t>& src) {
        ARCHZKP_CHECK(src.size() == schema[idx].num_elems);
        Fp* dst = table_dst(idx);
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (src.size() >= 16384)
#endif
        for (int64_t i = 0; i < static_cast<int64_t>(src.size()); ++i) {
            dst[static_cast<size_t>(i)] = Fp::from_signed(static_cast<int64_t>(src[static_cast<size_t>(i)]));
        }
    };
    auto copy_u64 = [&](StaticTableIdx idx, const std::vector<uint64_t>& src) {
        ARCHZKP_CHECK(src.size() == schema[idx].num_elems);
        Fp* dst = table_dst(idx);
        bool u64_ok = true;
#if defined(_OPENMP)
#pragma omp parallel for reduction(&& : u64_ok) schedule(static) if (src.size() >= 16384)
#endif
        for (int64_t i = 0; i < static_cast<int64_t>(src.size()); ++i) {
            const uint64_t v = src[static_cast<size_t>(i)];
            if (v >= GOLDILOCKS_P) {
                u64_ok = false;
            } else {
                dst[static_cast<size_t>(i)] = Fp::from_raw_unchecked(v);
            }
        }
        ARCHZKP_CHECK(u64_ok);
    };

    copy_u32(ST_ACTIVE_DRAWER, model.active_drawer);

    // Table 1: W [R_cap, D, D] unpacked from 3-byte signed LE directly into packed_fp (zero intermediate buffer!)
    {
        const uint64_t n_w = schema[ST_W].num_elems;
        const auto w_packed = model.w_packed_span();
        ARCHZKP_CHECK(w_packed.size() == static_cast<size_t>(n_w) * 3ULL);
        Fp* dst = base_ptr + w_begin;
        const uint8_t* src = w_packed.data();
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (n_w >= 8192)
#endif
        for (int64_t i = 0; i < static_cast<int64_t>(n_w); ++i) {
            const int32_t wv = unpack_i24_3bytes(src + static_cast<size_t>(i) * 3ULL);
            dst[static_cast<size_t>(i)] = Fp::from_signed(static_cast<int64_t>(wv));
        }
    }

    copy_u32(ST_IS_REAL_EMB, model.is_real_emb);
    copy_u32(ST_DST_EMB, model.dst_emb);
    copy_u32(ST_EMB_BASE, model.emb_base);

    copy_u32(ST_IS_REAL_MM, model.is_real_mm);
    copy_u32(ST_SRC_X, model.src_X);
    copy_u32(ST_ACC_SLOT, model.acc_slot);
    copy_u32(ST_WID, model.wid);

    copy_u32(ST_IS_REAL_LIN, model.is_real_lin);
    copy_u32(ST_DST_LIN, model.dst_lin);
    copy_u32(ST_RES_EN, model.res_en);
    copy_u32(ST_SRC_RES, model.src_res);
    copy_u32(ST_FANIN_LIN, model.fanin_lin);
    copy_i32(ST_BETA, model.beta);

    copy_u32(ST_IS_REAL_NORM, model.is_real_norm);
    copy_u32(ST_SRC_NORM, model.src_norm);
    copy_u32(ST_DST_NORM, model.dst_norm);
    copy_u32(ST_GRP_ID, model.grp_id);
    copy_u32(ST_VALID_NORM_COL, model.valid_norm_col);
    copy_i32(ST_GAMMA, model.gamma);

    copy_u32(ST_B_GRP, model.b_grp);
    copy_u32(ST_PIVOT_NORM, model.pivot_norm);
    copy_u32(ST_COUNT_NORM, model.count_norm);
    copy_u32(ST_EFF_DIM, model.eff_dim);
    copy_u32(ST_M_DIM, model.m_dim);
    copy_u64(ST_EPS_SCALED, model.eps_scaled);
    copy_u64(ST_NUM_SCALE, model.num_scale);

    copy_u32(ST_IS_REAL_ROPE, model.is_real_rope);
    copy_u32(ST_SRC_ROPE, model.src_rope);
    copy_u32(ST_DST_ROPE, model.dst_rope);
    copy_u32(ST_ROPE_AMP, model.rope_amp);
    copy_u32(ST_OMEGA, model.Omega);

    copy_u32(ST_IS_REAL_SWIGLU, model.is_real_swiglu);
    copy_u32(ST_SRC_GATE, model.src_gate);
    copy_u32(ST_SRC_UP, model.src_up);
    copy_u32(ST_DST_SWIGLU, model.dst_swiglu);

    copy_u32(ST_IS_REAL_ATTN, model.is_real_attn);
    copy_u32(ST_SRC_Q, model.src_Q);
    copy_u32(ST_SRC_K, model.src_K);
    copy_u32(ST_SRC_V, model.src_V);
    copy_u32(ST_DST_O, model.dst_O);
    copy_u32(ST_Q_SCALE, model.q_scale);
    copy_u32(ST_W_SWA, model.W_swa);

    return packed_fp;
}

// Pack all 41 Setup Auxiliary Witness tables directly into a single THP-aligned
// AlignedFpBuffer (eliminating the duplicate 128 GiB aux_tables allocation on 8B)
// with fused OpenMP thread-local T_u16 histogram accumulation during W unpacking.
// If `w_fp_override` is non-empty, reads ST_W Fp elements from it (used by
// prove_setup_consuming after model.W_packed has already been released!).
AlignedFpBuffer pack_setup_aux_buffer(const StaticModelBundle& m,
                                      const TokenizerSpec& tok,
                                      const JointMatrixLayout& aux_layout,
                                      std::span<const Fp> w_fp_override = {}) {
    const auto& t = m.tier;
    const uint32_t D = t.D;
    ARCHZKP_CHECK(!aux_layout.is_ext);
    ARCHZKP_CHECK(aux_layout.tables.size() == NUM_SETUP_AUX_TABLES);

    const size_t k_data = static_cast<size_t>(aux_layout.k_data);
    const size_t total_elems = static_cast<size_t>(aux_layout.m_rows) * k_data;
    AlignedFpBuffer packed_aux(total_elems, /*zero_init_parallel=*/false);
    Fp* base_ptr = packed_aux.data();

    // Zero ONLY padding/small-table regions outside AUX_W_LO and AUX_W_HI (avoids touching 128 GiB twice!).
    const auto& e_wlo = aux_layout.tables[AUX_W_LO];
    const auto& e_whi = aux_layout.tables[AUX_W_HI];
    const size_t wlo_begin = static_cast<size_t>(e_wlo.row_start) * k_data + static_cast<size_t>(e_wlo.col_start);
    const size_t wlo_end = wlo_begin + static_cast<size_t>(e_wlo.num_elems);
    const size_t whi_begin = static_cast<size_t>(e_whi.row_start) * k_data + static_cast<size_t>(e_whi.col_start);
    const size_t whi_end = whi_begin + static_cast<size_t>(e_whi.num_elems);
    ARCHZKP_CHECK(wlo_begin < wlo_end && wlo_end <= whi_begin && whi_begin < whi_end && whi_end <= total_elems);

    zero_fp_range(base_ptr, 0ULL, wlo_begin);
    zero_fp_range(base_ptr, wlo_end, whi_begin);
    zero_fp_range(base_ptr, whi_end, total_elems);

    auto aux_dst = [&](AuxTableIdx idx, size_t expected_elems) -> std::span<Fp> {
        const auto& e = aux_layout.tables[idx];
        ARCHZKP_CHECK(e.num_elems == expected_elems);
        const size_t off = static_cast<size_t>(e.row_start) * k_data + static_cast<size_t>(e.col_start);
        ARCHZKP_CHECK(off + expected_elems <= total_elems);
        return std::span<Fp>(base_ptr + off, expected_elems);
    };

    // Helper: split unsigned u64 value < 2^B (B in {20, 24, 32}) into (lo16, hi)
    auto split_2limb = [](uint64_t val, uint64_t max_excl, Fp& lo_out, Fp& hi_out, const char* what) {
        if (val >= max_excl) {
            throw std::runtime_error(std::string("Setup range violation in ") + what);
        }
        lo_out = Fp::from_raw_unchecked(val & 0xFFFFULL);
        hi_out = Fp::from_raw_unchecked(val >> 16U);
    };

    // Key lookups: d_mm, p_norm, b_grp_sel
    auto d_mm = aux_dst(AUX_D_MM, t.I_mm);
    std::vector<uint64_t> cnt_d_mm(t.N_lin, 0ULL);
    for (uint32_t i = 0; i < t.I_mm; ++i) {
        ARCHZKP_CHECK(m.acc_slot[i] < t.N_lin);
        const uint32_t d = m.dst_lin[m.acc_slot[i]];
        d_mm[i] = Fp::from_raw_unchecked(d);
        cnt_d_mm[m.acc_slot[i]] += 1ULL;
    }

    auto p_norm = aux_dst(AUX_P_NORM, t.B_norm);
    auto b_grp_sel = aux_dst(AUX_B_GRP_SEL, t.B_norm);
    std::vector<uint64_t> cnt_p_norm(t.G_norm, 0ULL);
    for (uint32_t u = 0; u < t.B_norm; ++u) {
        ARCHZKP_CHECK(m.grp_id[u] < t.G_norm);
        const uint32_t g = m.grp_id[u];
        p_norm[u] = Fp::from_raw_unchecked(m.pivot_norm[g]);
        b_grp_sel[u] = Fp::from_raw_unchecked(m.b_grp[g]);
        cnt_p_norm[g] += 1ULL;
    }

    // Multiplicity vector for batched T_u16 lookup (all 67 query segments)
    std::vector<uint64_t> u16_counts(T_U16_SIZE, 0ULL);

    // W int20 limbs: W + 2^19 in [0, 2^20), written directly into packed_aux with fused OpenMP u16 histogram!
    const size_t n_w = static_cast<size_t>(t.R_cap) * D * D;
    auto w_lo = aux_dst(AUX_W_LO, n_w);
    auto w_hi = aux_dst(AUX_W_HI, n_w);
    const bool use_fp_src = !w_fp_override.empty();
    const auto w_packed = use_fp_src ? std::span<const uint8_t>{} : m.w_packed_span();
    if (use_fp_src) {
        ARCHZKP_CHECK(w_fp_override.size() == n_w);
    } else {
        ARCHZKP_CHECK(w_packed.size() == n_w * 3ULL);
    }

    Fp* w_lo_ptr = w_lo.data();
    Fp* w_hi_ptr = w_hi.data();
    const Fp* w_fp_ptr = use_fp_src ? w_fp_override.data() : nullptr;
    const uint8_t* w_pack_ptr = use_fp_src ? nullptr : w_packed.data();
    const Fp kShift19 = Fp::from_raw_unchecked(1ULL << 19);
    bool w_range_ok = true;
    bool w_hist_fused = false;

#if defined(_OPENMP)
    const bool fuse_w_hist = (n_w >= (1ULL << 18));
    if (fuse_w_hist) {
        w_hist_fused = true;
        static constexpr size_t kHistFlushInterval = (1ULL << 28);
#if defined(__AVX512F__)
        static_assert(sizeof(Fp) == 8 && alignof(Fp) == 8 && std::is_trivially_copyable_v<Fp>,
                      "Fp layout mismatch for AVX-512 streaming stores");
        const bool can_nt_both =
            ((reinterpret_cast<uintptr_t>(w_lo_ptr) & 63ULL) == (reinterpret_cast<uintptr_t>(w_hi_ptr) & 63ULL)) &&
            ((reinterpret_cast<uintptr_t>(w_lo_ptr) & 7ULL) == 0ULL);
#endif
#pragma omp parallel
        {
            const int tid = omp_get_thread_num();
            const int nth = omp_get_num_threads();
            const size_t base_chunk = n_w / static_cast<size_t>(nth);
            const size_t rem = n_w % static_cast<size_t>(nth);
            const size_t t_begin =
                static_cast<size_t>(tid) * base_chunk + std::min<size_t>(static_cast<size_t>(tid), rem);
            const size_t t_end = t_begin + base_chunk + (static_cast<size_t>(tid) < rem ? 1ULL : 0ULL);

            // L2-resident 256 KiB uint32_t histogram per thread, flushed periodically to uint64_t (overflow-free!)
            std::vector<uint32_t> local_lo32(T_U16_SIZE, 0U);
            std::vector<uint64_t> local_lo64;
            std::array<uint64_t, 16> local_hi{};
            size_t since_flush = 0ULL;
            bool local_ok = true;
            auto flush_lo32 = [&]() {
                if (local_lo64.empty()) {
                    local_lo64.assign(T_U16_SIZE, 0ULL);
                }
                for (size_t b = 0; b < T_U16_SIZE; ++b) {
                    local_lo64[b] += static_cast<uint64_t>(local_lo32[b]);
                    local_lo32[b] = 0U;
                }
                since_flush = 0ULL;
            };
            auto step_scalar = [&](size_t ui) {
                uint64_t u = 0ULL;
                if (use_fp_src) {
                    u = (w_fp_ptr[ui] + kShift19).v;
                    if (u >= (1ULL << 20)) {
                        local_ok = false;
                        return;
                    }
                } else {
                    const int32_t wv = unpack_i24_3bytes(w_pack_ptr + ui * 3ULL);
                    const int64_t shifted = static_cast<int64_t>(wv) + (1LL << 19);
                    if (shifted < 0 || shifted >= (1LL << 20)) {
                        local_ok = false;
                        return;
                    }
                    u = static_cast<uint64_t>(shifted);
                }
                const uint64_t lo = u & 0xFFFFULL;
                const uint64_t hi = u >> 16U;
                w_lo_ptr[ui] = Fp::from_raw_unchecked(lo);
                w_hi_ptr[ui] = Fp::from_raw_unchecked(hi);
                local_lo32[static_cast<size_t>(lo)] += 1U;
                local_hi[static_cast<size_t>(hi)] += 1ULL;
                ++since_flush;
                if (since_flush >= kHistFlushInterval) {
                    flush_lo32();
                }
            };

            size_t ui = t_begin;
#if defined(__AVX512F__)
            if (can_nt_both && (t_end - t_begin) >= 16ULL) {
                while (ui < t_end && (reinterpret_cast<uintptr_t>(w_lo_ptr + ui) & 63ULL) != 0ULL) {
                    step_scalar(ui);
                    ++ui;
                }
                alignas(64) Fp lo_blk[8];
                alignas(64) Fp hi_blk[8];
                if (use_fp_src) {
                    for (; ui + 8ULL <= t_end; ui += 8ULL) {
                        for (size_t k = 0; k < 8ULL; ++k) {
                            const uint64_t u = (w_fp_ptr[ui + k] + kShift19).v;
                            if (u >= (1ULL << 20)) {
                                local_ok = false;
                                lo_blk[k] = Fp::zero();
                                hi_blk[k] = Fp::zero();
                            } else {
                                const uint64_t lo = u & 0xFFFFULL;
                                const uint64_t hi = u >> 16U;
                                lo_blk[k] = Fp::from_raw_unchecked(lo);
                                hi_blk[k] = Fp::from_raw_unchecked(hi);
                                local_lo32[static_cast<size_t>(lo)] += 1U;
                                local_hi[static_cast<size_t>(hi)] += 1ULL;
                            }
                        }
                        const __m512i v_lo = _mm512_load_si512(reinterpret_cast<const __m512i*>(lo_blk));
                        const __m512i v_hi = _mm512_load_si512(reinterpret_cast<const __m512i*>(hi_blk));
                        _mm512_stream_si512(reinterpret_cast<__m512i*>(w_lo_ptr + ui), v_lo);
                        _mm512_stream_si512(reinterpret_cast<__m512i*>(w_hi_ptr + ui), v_hi);
                        since_flush += 8ULL;
                        if (since_flush >= kHistFlushInterval) {
                            flush_lo32();
                        }
                    }
                } else {
                    for (; ui + 8ULL <= t_end; ui += 8ULL) {
                        for (size_t k = 0; k < 8ULL; ++k) {
                            const int32_t wv = unpack_i24_3bytes(w_pack_ptr + (ui + k) * 3ULL);
                            const int64_t shifted = static_cast<int64_t>(wv) + (1LL << 19);
                            if (shifted < 0 || shifted >= (1LL << 20)) {
                                local_ok = false;
                                lo_blk[k] = Fp::zero();
                                hi_blk[k] = Fp::zero();
                            } else {
                                const uint64_t u = static_cast<uint64_t>(shifted);
                                const uint64_t lo = u & 0xFFFFULL;
                                const uint64_t hi = u >> 16U;
                                lo_blk[k] = Fp::from_raw_unchecked(lo);
                                hi_blk[k] = Fp::from_raw_unchecked(hi);
                                local_lo32[static_cast<size_t>(lo)] += 1U;
                                local_hi[static_cast<size_t>(hi)] += 1ULL;
                            }
                        }
                        const __m512i v_lo = _mm512_load_si512(reinterpret_cast<const __m512i*>(lo_blk));
                        const __m512i v_hi = _mm512_load_si512(reinterpret_cast<const __m512i*>(hi_blk));
                        _mm512_stream_si512(reinterpret_cast<__m512i*>(w_lo_ptr + ui), v_lo);
                        _mm512_stream_si512(reinterpret_cast<__m512i*>(w_hi_ptr + ui), v_hi);
                        since_flush += 8ULL;
                        if (since_flush >= kHistFlushInterval) {
                            flush_lo32();
                        }
                    }
                }
                while (ui < t_end) {
                    step_scalar(ui);
                    ++ui;
                }
                _mm_sfence();
            } else
#endif
            {
                for (; ui < t_end; ++ui) {
                    step_scalar(ui);
                }
            }
#pragma omp critical
            {
                if (!local_ok) w_range_ok = false;
                if (local_lo64.empty()) {
                    for (size_t b = 0; b < T_U16_SIZE; ++b) {
                        u16_counts[b] += static_cast<uint64_t>(local_lo32[b]);
                    }
                } else {
                    for (size_t b = 0; b < T_U16_SIZE; ++b) {
                        u16_counts[b] += local_lo64[b] + static_cast<uint64_t>(local_lo32[b]);
                    }
                }
                for (size_t h = 0; h < 16U; ++h) {
                    u16_counts[h] += local_hi[h];
                    u16_counts[h * 4096U] += local_hi[h];
                }
            }
        }
    } else {
        if (use_fp_src) {
#pragma omp parallel for reduction(&& : w_range_ok) schedule(static) if (n_w >= 8192)
            for (int64_t i = 0; i < static_cast<int64_t>(n_w); ++i) {
                const size_t ui = static_cast<size_t>(i);
                const uint64_t u = (w_fp_ptr[ui] + kShift19).v;
                if (u >= (1ULL << 20)) {
                    w_range_ok = false;
                } else {
                    w_lo_ptr[ui] = Fp::from_raw_unchecked(u & 0xFFFFULL);
                    w_hi_ptr[ui] = Fp::from_raw_unchecked(u >> 16U);
                }
            }
        } else {
#pragma omp parallel for reduction(&& : w_range_ok) schedule(static) if (n_w >= 8192)
            for (int64_t i = 0; i < static_cast<int64_t>(n_w); ++i) {
                const size_t ui = static_cast<size_t>(i);
                const int32_t wv = unpack_i24_3bytes(w_pack_ptr + ui * 3ULL);
                const int64_t shifted = static_cast<int64_t>(wv) + (1LL << 19);
                if (shifted < 0 || shifted >= (1LL << 20)) {
                    w_range_ok = false;
                } else {
                    const uint64_t u = static_cast<uint64_t>(shifted);
                    w_lo_ptr[ui] = Fp::from_raw_unchecked(u & 0xFFFFULL);
                    w_hi_ptr[ui] = Fp::from_raw_unchecked(u >> 16U);
                }
            }
        }
    }
#else
    w_hist_fused = true;
    if (use_fp_src) {
        for (size_t ui = 0; ui < n_w; ++ui) {
            const uint64_t u = (w_fp_ptr[ui] + kShift19).v;
            if (u >= (1ULL << 20)) {
                w_range_ok = false;
            } else {
                const uint64_t lo = u & 0xFFFFULL;
                const uint64_t hi = u >> 16U;
                w_lo_ptr[ui] = Fp::from_raw_unchecked(lo);
                w_hi_ptr[ui] = Fp::from_raw_unchecked(hi);
                u16_counts[static_cast<size_t>(lo)] += 1ULL;
                u16_counts[static_cast<size_t>(hi)] += 1ULL;
                u16_counts[static_cast<size_t>(hi * 4096ULL)] += 1ULL;
            }
        }
    } else {
        for (size_t ui = 0; ui < n_w; ++ui) {
            const int32_t wv = unpack_i24_3bytes(w_pack_ptr + ui * 3ULL);
            const int64_t shifted = static_cast<int64_t>(wv) + (1LL << 19);
            if (shifted < 0 || shifted >= (1LL << 20)) {
                w_range_ok = false;
            } else {
                const uint64_t u = static_cast<uint64_t>(shifted);
                const uint64_t lo = u & 0xFFFFULL;
                const uint64_t hi = u >> 16U;
                w_lo_ptr[ui] = Fp::from_raw_unchecked(lo);
                w_hi_ptr[ui] = Fp::from_raw_unchecked(hi);
                u16_counts[static_cast<size_t>(lo)] += 1ULL;
                u16_counts[static_cast<size_t>(hi)] += 1ULL;
                u16_counts[static_cast<size_t>(hi * 4096ULL)] += 1ULL;
            }
        }
    }
#endif
    ARCHZKP_CHECK(w_range_ok);

    // gamma int20 limbs
    const size_t n_gam = static_cast<size_t>(t.B_norm) * D;
    auto gamma_lo = aux_dst(AUX_GAMMA_LO, n_gam);
    auto gamma_hi = aux_dst(AUX_GAMMA_HI, n_gam);
    bool gam_range_ok = true;
#if defined(_OPENMP)
#pragma omp parallel for reduction(&& : gam_range_ok) schedule(static) if (n_gam >= 16384)
#endif
    for (int64_t i = 0; i < static_cast<int64_t>(n_gam); ++i) {
        const size_t ui = static_cast<size_t>(i);
        const int64_t sh = static_cast<int64_t>(m.gamma[ui]) + (1LL << 19);
        if (sh < 0 || sh >= (1LL << 20)) {
            gam_range_ok = false;
        } else {
            const uint64_t u = static_cast<uint64_t>(sh);
            gamma_lo[ui] = Fp::from_raw_unchecked(u & 0xFFFFULL);
            gamma_hi[ui] = Fp::from_raw_unchecked(u >> 16U);
        }
    }
    ARCHZKP_CHECK(gam_range_ok);

    // beta int24 limbs
    const size_t n_bet = static_cast<size_t>(t.N_lin) * D;
    auto beta_lo = aux_dst(AUX_BETA_LO, n_bet);
    auto beta_hi = aux_dst(AUX_BETA_HI, n_bet);
    bool bet_range_ok = true;
#if defined(_OPENMP)
#pragma omp parallel for reduction(&& : bet_range_ok) schedule(static) if (n_bet >= 16384)
#endif
    for (int64_t i = 0; i < static_cast<int64_t>(n_bet); ++i) {
        const size_t ui = static_cast<size_t>(i);
        const int64_t sh = static_cast<int64_t>(m.beta[ui]) + (1LL << 23);
        if (sh < 0 || sh >= (1LL << 24)) {
            bet_range_ok = false;
        } else {
            const uint64_t u = static_cast<uint64_t>(sh);
            beta_lo[ui] = Fp::from_raw_unchecked(u & 0xFFFFULL);
            beta_hi[ui] = Fp::from_raw_unchecked(u >> 16U);
        }
    }
    ARCHZKP_CHECK(bet_range_ok);

    // Omega u32 limbs
    const size_t n_om = static_cast<size_t>(t.B_rope) * (D / 2U);
    auto omega_lo = aux_dst(AUX_OMEGA_LO, n_om);
    auto omega_hi = aux_dst(AUX_OMEGA_HI, n_om);
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (n_om >= 16384)
#endif
    for (int64_t i = 0; i < static_cast<int64_t>(n_om); ++i) {
        const size_t ui = static_cast<size_t>(i);
        const uint64_t u = static_cast<uint64_t>(m.Omega[ui]);
        omega_lo[ui] = Fp::from_raw_unchecked(u & 0xFFFFULL);
        omega_hi[ui] = Fp::from_raw_unchecked(u >> 16U);
    }

    // wid in [0, R_cap - 1]
    auto wid_lo_0 = aux_dst(AUX_WID_LO_0, t.I_mm);
    auto wid_lo_1 = aux_dst(AUX_WID_LO_1, t.I_mm);
    auto wid_hi_0 = aux_dst(AUX_WID_HI_0, t.I_mm);
    auto wid_hi_1 = aux_dst(AUX_WID_HI_1, t.I_mm);
    bool wid_range_ok = true;
#if defined(_OPENMP)
#pragma omp parallel for reduction(&& : wid_range_ok) schedule(static) if (t.I_mm >= 16384U)
#endif
    for (int64_t i = 0; i < static_cast<int64_t>(t.I_mm); ++i) {
        const size_t ui = static_cast<size_t>(i);
        const uint64_t wv = static_cast<uint64_t>(m.wid[ui]);
        if (wv >= t.R_cap || wv >= (1ULL << 24)) {
            wid_range_ok = false;
        } else {
            const uint64_t hi_v = static_cast<uint64_t>(t.R_cap - 1U) - wv;
            wid_lo_0[ui] = Fp::from_raw_unchecked(wv & 0xFFFFULL);
            wid_lo_1[ui] = Fp::from_raw_unchecked(wv >> 16U);
            wid_hi_0[ui] = Fp::from_raw_unchecked(hi_v & 0xFFFFULL);
            wid_hi_1[ui] = Fp::from_raw_unchecked(hi_v >> 16U);
        }
    }
    ARCHZKP_CHECK(wid_range_ok);

    // emb_base in [0, R_cap - B_tok]
    auto embb_lo_0 = aux_dst(AUX_EMBB_LO_0, t.B_emb_max);
    auto embb_lo_1 = aux_dst(AUX_EMBB_LO_1, t.B_emb_max);
    auto embb_hi_0 = aux_dst(AUX_EMBB_HI_0, t.B_emb_max);
    auto embb_hi_1 = aux_dst(AUX_EMBB_HI_1, t.B_emb_max);
    const uint32_t embb_max = t.R_cap - tok.B_tok;
    for (uint32_t u = 0; u < t.B_emb_max; ++u) {
        ARCHZKP_CHECK(m.emb_base[u] <= embb_max);
        split_2limb(m.emb_base[u], 1ULL << 24, embb_lo_0[u], embb_lo_1[u], "embb_lo");
        split_2limb(embb_max - m.emb_base[u], 1ULL << 24, embb_hi_0[u], embb_hi_1[u], "embb_hi");
    }

    // W_swa in [1, T_max]
    auto wswa_lo_0 = aux_dst(AUX_WSWA_LO_0, t.B_attn);
    auto wswa_lo_1 = aux_dst(AUX_WSWA_LO_1, t.B_attn);
    auto wswa_hi_0 = aux_dst(AUX_WSWA_HI_0, t.B_attn);
    auto wswa_hi_1 = aux_dst(AUX_WSWA_HI_1, t.B_attn);
    for (uint32_t h = 0; h < t.B_attn; ++h) {
        ARCHZKP_CHECK(m.W_swa[h] >= 1U && m.W_swa[h] <= t.T_max);
        split_2limb(m.W_swa[h] - 1U, 1ULL << 24, wswa_lo_0[h], wswa_lo_1[h], "wswa_lo");
        split_2limb(t.T_max - m.W_swa[h], 1ULL << 24, wswa_hi_0[h], wswa_hi_1[h], "wswa_hi");
    }

    // eps_scaled - 1 in [0, 2^36)
    auto eps_0 = aux_dst(AUX_EPS_0, t.G_norm);
    auto eps_1 = aux_dst(AUX_EPS_1, t.G_norm);
    auto eps_2 = aux_dst(AUX_EPS_2, t.G_norm);
    for (uint32_t g = 0; g < t.G_norm; ++g) {
        ARCHZKP_CHECK(m.eps_scaled[g] >= 1ULL && m.eps_scaled[g] <= (1ULL << 36));
        const uint64_t u = m.eps_scaled[g] - 1ULL;
        eps_0[g] = Fp::from_raw_unchecked(u & 0xFFFFULL);
        eps_1[g] = Fp::from_raw_unchecked((u >> 16U) & 0xFFFFULL);
        eps_2[g] = Fp::from_raw_unchecked(u >> 32U);
    }

    // 10 topological difference columns
    auto diff_mm = aux_dst(AUX_DIFF_MM, t.I_mm);
    bool diff_mm_ok = true;
#if defined(_OPENMP)
#pragma omp parallel for reduction(&& : diff_mm_ok) schedule(static) if (t.I_mm >= 16384U)
#endif
    for (int64_t i = 0; i < static_cast<int64_t>(t.I_mm); ++i) {
        const size_t ui = static_cast<size_t>(i);
        const uint32_t d = m.dst_lin[m.acc_slot[ui]];
        if (d <= m.src_X[ui]) {
            diff_mm_ok = false;
        } else {
            diff_mm[ui] = Fp::from_raw_unchecked(d - m.src_X[ui] - 1U);
        }
    }
    ARCHZKP_CHECK(diff_mm_ok);

    auto diff_res = aux_dst(AUX_DIFF_RES, t.N_lin);
    bool diff_res_ok = true;
#if defined(_OPENMP)
#pragma omp parallel for reduction(&& : diff_res_ok) schedule(static) if (t.N_lin >= 16384U)
#endif
    for (int64_t u = 0; u < static_cast<int64_t>(t.N_lin); ++u) {
        const size_t uu = static_cast<size_t>(u);
        if (m.dst_lin[uu] <= m.src_res[uu]) {
            diff_res_ok = false;
        } else {
            diff_res[uu] = Fp::from_raw_unchecked(m.dst_lin[uu] - m.src_res[uu] - 1U);
        }
    }
    ARCHZKP_CHECK(diff_res_ok);

    auto diff_norm1 = aux_dst(AUX_DIFF_NORM1, t.B_norm);
    auto diff_norm2 = aux_dst(AUX_DIFF_NORM2, t.B_norm);
    for (uint32_t u = 0; u < t.B_norm; ++u) {
        const uint32_t p = m.pivot_norm[m.grp_id[u]];
        ARCHZKP_CHECK(p > m.src_norm[u] && m.dst_norm[u] >= p);
        diff_norm1[u] = Fp::from_raw_unchecked(p - m.src_norm[u] - 1U);
        diff_norm2[u] = Fp::from_raw_unchecked(m.dst_norm[u] - p);
    }

    auto diff_rope = aux_dst(AUX_DIFF_ROPE, t.B_rope);
    for (uint32_t u = 0; u < t.B_rope; ++u) {
        ARCHZKP_CHECK(m.dst_rope[u] > m.src_rope[u]);
        diff_rope[u] = Fp::from_raw_unchecked(m.dst_rope[u] - m.src_rope[u] - 1U);
    }

    auto diff_swig = aux_dst(AUX_DIFF_SWIG, t.B_swiglu);
    auto diff_swiu = aux_dst(AUX_DIFF_SWIU, t.B_swiglu);
    for (uint32_t u = 0; u < t.B_swiglu; ++u) {
        ARCHZKP_CHECK(m.dst_swiglu[u] > m.src_gate[u] && m.dst_swiglu[u] > m.src_up[u]);
        diff_swig[u] = Fp::from_raw_unchecked(m.dst_swiglu[u] - m.src_gate[u] - 1U);
        diff_swiu[u] = Fp::from_raw_unchecked(m.dst_swiglu[u] - m.src_up[u] - 1U);
    }

    auto diff_attq = aux_dst(AUX_DIFF_ATTQ, t.B_attn);
    auto diff_attk = aux_dst(AUX_DIFF_ATTK, t.B_attn);
    auto diff_attv = aux_dst(AUX_DIFF_ATTV, t.B_attn);
    for (uint32_t h = 0; h < t.B_attn; ++h) {
        ARCHZKP_CHECK(m.dst_O[h] > m.src_Q[h] && m.dst_O[h] > m.src_K[h] && m.dst_O[h] > m.src_V[h]);
        diff_attq[h] = Fp::from_raw_unchecked(m.dst_O[h] - m.src_Q[h] - 1U);
        diff_attk[h] = Fp::from_raw_unchecked(m.dst_O[h] - m.src_K[h] - 1U);
        diff_attv[h] = Fp::from_raw_unchecked(m.dst_O[h] - m.src_V[h] - 1U);
    }

    // Multiplicity accumulation for remaining batched T_u16 segments
    auto accum_fp = [&](std::span<const Fp> vec, uint64_t scale = 1ULL) {
        const size_t n = vec.size();
#if defined(_OPENMP)
        if (n >= (1ULL << 19)) {
            bool ok = true;
#pragma omp parallel
            {
                std::vector<uint64_t> local(T_U16_SIZE, 0ULL);
                bool local_ok = true;
#pragma omp for schedule(static)
                for (int64_t i = 0; i < static_cast<int64_t>(n); ++i) {
                    const uint64_t v = vec[static_cast<size_t>(i)].v * scale;
                    if (v >= T_U16_SIZE) {
                        local_ok = false;
                    } else {
                        local[static_cast<size_t>(v)] += 1ULL;
                    }
                }
#pragma omp critical
                {
                    if (!local_ok) ok = false;
                    for (size_t b = 0; b < T_U16_SIZE; ++b) {
                        u16_counts[b] += local[b];
                    }
                }
            }
            if (!ok) {
                throw std::runtime_error("Setup T_u16 multiplicity value >= 65536");
            }
            return;
        }
#endif
        for (const Fp& x : vec) {
            const uint64_t v = x.v * scale;
            if (v >= T_U16_SIZE) {
                throw std::runtime_error("Setup T_u16 multiplicity value >= 65536");
            }
            u16_counts[static_cast<size_t>(v)] += 1ULL;
        }
    };
    auto accum_u32_affine = [&](const std::vector<uint32_t>& vec, int64_t scale, int64_t shift) {
        const size_t n = vec.size();
#if defined(_OPENMP)
        if (n >= (1ULL << 19)) {
            bool ok = true;
#pragma omp parallel
            {
                std::vector<uint64_t> local(T_U16_SIZE, 0ULL);
                bool local_ok = true;
#pragma omp for schedule(static)
                for (int64_t i = 0; i < static_cast<int64_t>(n); ++i) {
                    const int64_t v = scale * static_cast<int64_t>(vec[static_cast<size_t>(i)]) + shift;
                    if (v < 0 || v >= static_cast<int64_t>(T_U16_SIZE)) {
                        local_ok = false;
                    } else {
                        local[static_cast<size_t>(v)] += 1ULL;
                    }
                }
#pragma omp critical
                {
                    if (!local_ok) ok = false;
                    for (size_t b = 0; b < T_U16_SIZE; ++b) {
                        u16_counts[b] += local[b];
                    }
                }
            }
            if (!ok) {
                throw std::runtime_error("Setup T_u16 affine query out of [0, 65536)");
            }
            return;
        }
#endif
        for (uint32_t x : vec) {
            const int64_t v = scale * static_cast<int64_t>(x) + shift;
            if (v < 0 || v >= static_cast<int64_t>(T_U16_SIZE)) {
                throw std::runtime_error("Setup T_u16 affine query out of [0, 65536)");
            }
            u16_counts[static_cast<size_t>(v)] += 1ULL;
        }
    };

    // 33 limb segments (W_lo / W_hi / 4096*W_hi already fused when w_hist_fused == true)
    if (!w_hist_fused) {
        accum_fp(w_lo);
        accum_fp(w_hi);
        accum_fp(w_hi, 4096ULL);
    }
    accum_fp(gamma_lo);
    accum_fp(gamma_hi);
    accum_fp(gamma_hi, 4096ULL);
    accum_fp(beta_lo);
    accum_fp(beta_hi);
    accum_fp(beta_hi, 256ULL);
    accum_fp(omega_lo);
    accum_fp(omega_hi);
    accum_fp(wid_lo_0);
    accum_fp(wid_lo_1);
    accum_fp(wid_lo_1, 256ULL);
    accum_fp(wid_hi_0);
    accum_fp(wid_hi_1);
    accum_fp(wid_hi_1, 256ULL);
    accum_fp(embb_lo_0);
    accum_fp(embb_lo_1);
    accum_fp(embb_lo_1, 256ULL);
    accum_fp(embb_hi_0);
    accum_fp(embb_hi_1);
    accum_fp(embb_hi_1, 256ULL);
    accum_fp(wswa_lo_0);
    accum_fp(wswa_lo_1);
    accum_fp(wswa_lo_1, 256ULL);
    accum_fp(wswa_hi_0);
    accum_fp(wswa_hi_1);
    accum_fp(wswa_hi_1, 256ULL);
    accum_fp(eps_0);
    accum_fp(eps_1);
    accum_fp(eps_2);
    accum_fp(eps_2, 4096ULL);

    // 24 direct u16 segments
    const int64_t smax = static_cast<int64_t>(t.S_cap - 1U);
    accum_u32_affine(m.q_scale, 1, 0);
    accum_u32_affine(m.rope_amp, 1, 0);
    accum_u32_affine(m.fanin_lin, 1, 0);
    accum_u32_affine(m.fanin_lin, -1, static_cast<int64_t>(t.F_max()));
    accum_u32_affine(m.count_norm, 1, 0);
    accum_u32_affine(m.count_norm, -1, static_cast<int64_t>(t.C_norm_max()));
    accum_u32_affine(m.pivot_norm, 1, -1);
    accum_u32_affine(m.pivot_norm, -1, smax);
    accum_u32_affine(m.dst_emb, 1, -1);
    accum_u32_affine(m.dst_emb, -1, smax);
    accum_u32_affine(m.src_X, 1, 0);
    accum_u32_affine(m.src_res, 1, 0);
    accum_u32_affine(m.dst_lin, -1, smax);
    accum_u32_affine(m.src_norm, 1, 0);
    accum_u32_affine(m.dst_norm, -1, smax);
    accum_u32_affine(m.src_rope, 1, 0);
    accum_u32_affine(m.dst_rope, -1, smax);
    accum_u32_affine(m.src_gate, 1, 0);
    accum_u32_affine(m.src_up, 1, 0);
    accum_u32_affine(m.dst_swiglu, -1, smax);
    accum_u32_affine(m.src_Q, 1, 0);
    accum_u32_affine(m.src_K, 1, 0);
    accum_u32_affine(m.src_V, 1, 0);
    accum_u32_affine(m.dst_O, -1, smax);

    // 10 topological diffs
    accum_fp(diff_mm);
    accum_fp(diff_res);
    accum_fp(diff_norm1);
    accum_fp(diff_norm2);
    accum_fp(diff_rope);
    accum_fp(diff_swig);
    accum_fp(diff_swiu);
    accum_fp(diff_attq);
    accum_fp(diff_attk);
    accum_fp(diff_attv);

    auto mult_u16 = aux_dst(AUX_MULT_U16, T_U16_SIZE);
#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
    for (int64_t i = 0; i < static_cast<int64_t>(T_U16_SIZE); ++i) {
        mult_u16[static_cast<size_t>(i)] = Fp(u16_counts[static_cast<size_t>(i)]);
    }

    // mult_norm_scale: index d - 1 for d = eff_dim[g] in [1..32768]
    const auto& luts = PublicLuts::instance();
    std::vector<uint64_t> ns_counts(T_NORM_SCALE_MAX_DIM, 0ULL);
    for (uint32_t g = 0; g < t.G_norm; ++g) {
        ARCHZKP_CHECK(m.eff_dim[g] >= 1U && m.eff_dim[g] <= T_NORM_SCALE_MAX_DIM);
        ARCHZKP_CHECK(m.num_scale[g] == luts.lookup_norm_scale(m.eff_dim[g]));
        ns_counts[m.eff_dim[g] - 1U] += 1ULL;
    }
    auto mult_norm_scale = aux_dst(AUX_MULT_NORM_SCALE, T_NORM_SCALE_MAX_DIM);
#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
    for (int64_t i = 0; i < static_cast<int64_t>(T_NORM_SCALE_MAX_DIM); ++i) {
        mult_norm_scale[static_cast<size_t>(i)] = Fp(ns_counts[static_cast<size_t>(i)]);
    }

    // mult_d_mm & mult_p_norm
    auto mult_d_mm = aux_dst(AUX_MULT_D_MM, t.N_lin);
    for (uint32_t u = 0; u < t.N_lin; ++u) mult_d_mm[u] = Fp(cnt_d_mm[u]);

    auto mult_p_norm = aux_dst(AUX_MULT_P_NORM, t.G_norm);
    for (uint32_t g = 0; g < t.G_norm; ++g) mult_p_norm[g] = Fp(cnt_p_norm[g]);

    // mult_active_reads across all 9 read ports
    std::vector<uint64_t> rd_counts(t.S_cap, 0ULL);
    auto accum_reads = [&](const std::vector<uint32_t>& src, const std::vector<uint32_t>& mask) {
        ARCHZKP_CHECK(src.size() == mask.size());
        for (size_t i = 0; i < src.size(); ++i) {
            if (mask[i] == 1U) {
                ARCHZKP_CHECK(src[i] < t.S_cap && m.active_drawer[src[i]] == 1U);
                rd_counts[src[i]] += 1ULL;
            }
        }
    };
    accum_reads(m.src_X, m.is_real_mm);
    accum_reads(m.src_res, m.res_en);
    accum_reads(m.src_norm, m.is_real_norm);
    accum_reads(m.src_rope, m.is_real_rope);
    accum_reads(m.src_gate, m.is_real_swiglu);
    accum_reads(m.src_up, m.is_real_swiglu);
    accum_reads(m.src_Q, m.is_real_attn);
    accum_reads(m.src_K, m.is_real_attn);
    accum_reads(m.src_V, m.is_real_attn);

    auto mult_active_reads = aux_dst(AUX_MULT_ACTIVE_READS, t.S_cap);
    for (uint32_t s = 0; s < t.S_cap; ++s) {
        mult_active_reads[s] = Fp(rd_counts[s]);
    }

    return packed_aux;
}

JointMasterTree pack_and_commit_setup_aux_tree(const StaticModelBundle& m,
                                               const TokenizerSpec& tok,
                                               const JointMatrixLayout& aux_layout,
                                               const Seed256& aux_prf_seed,
                                               bool prefer_cuda,
                                               std::span<const Fp> w_fp_override = {}) {
    AlignedFpBuffer packed_aux = pack_setup_aux_buffer(m, tok, aux_layout, w_fp_override);
    return JointMasterTree::commit_fp_owned(aux_layout, aux_prf_seed, std::move(packed_aux), prefer_cuda);
}

bool vault_files_exist_sl(const std::filesystem::path& dir) {
#if !defined(_WIN32)
    struct stat st {};
    for (const char* fname : {"vault_header.bin", "quota_state.bin", "vault.bin", "counter.bin"}) {
        const std::string fp = (dir / fname).string();
        if (::lstat(fp.c_str(), &st) == 0) {
            return true;
        }
    }
    return false;
#else
    return std::filesystem::exists(dir / "vault_header.bin") ||
           std::filesystem::exists(dir / "quota_state.bin") ||
           std::filesystem::exists(dir / "vault.bin") ||
           std::filesystem::exists(dir / "counter.bin");
#endif
}

void ensure_vault_dir_0700_sl(const std::string& dir_path) {
    const std::filesystem::path dir(dir_path);
#if !defined(_WIN32)
    struct stat dst {};
    if (::lstat(dir_path.c_str(), &dst) == 0) {
        if (S_ISLNK(dst.st_mode) || !S_ISDIR(dst.st_mode)) {
            throw std::runtime_error("prove_replica_link: refusing symlink or non-directory vault path: " + dir_path);
        }
        if (dst.st_uid != ::geteuid()) {
            throw std::runtime_error("prove_replica_link: refusing vault directory not owned by current user: " + dir_path);
        }
        if (::chmod(dir_path.c_str(), 0700) != 0) {
            throw std::runtime_error("prove_replica_link: chmod 0700 failed: " + dir_path);
        }
    } else {
        const std::filesystem::path parent = dir.parent_path();
        if (!parent.empty() && !std::filesystem::exists(parent)) {
            std::filesystem::create_directories(parent);
        }
        if (::mkdir(dir_path.c_str(), 0700) != 0 && errno != EEXIST) {
            throw std::runtime_error("prove_replica_link: mkdir 0700 failed: " + dir_path);
        }
        if (::lstat(dir_path.c_str(), &dst) != 0 || S_ISLNK(dst.st_mode) || !S_ISDIR(dst.st_mode)) {
            throw std::runtime_error("prove_replica_link: invalid or symlinked vault directory: " + dir_path);
        }
        if (dst.st_uid != ::geteuid() || (dst.st_mode & 0077) != 0) {
            throw std::runtime_error("prove_replica_link: insecure vault directory permissions or ownership: " + dir_path);
        }
    }
#else
    if (std::filesystem::exists(dir) && !std::filesystem::is_directory(dir)) {
        throw std::runtime_error("prove_replica_link: vault path exists and is not a directory: " + dir_path);
    }
    std::filesystem::create_directories(dir);
#endif
}

class ScopedVaultInitLock {
public:
    explicit ScopedVaultInitLock(const std::string& lock_path) {
#if !defined(_WIN32)
        fd_ = ::open(lock_path.c_str(), O_CREAT | O_RDWR | O_NOFOLLOW | O_CLOEXEC, 0600);
        if (fd_ < 0) {
            throw std::runtime_error("prove_replica_link: failed to open reservation lock file: " + lock_path);
        }
        struct stat st {};
        if (::fstat(fd_, &st) != 0 || !S_ISREG(st.st_mode)) {
            ::close(fd_);
            fd_ = -1;
            throw std::runtime_error("prove_replica_link: reservation lock is not a regular file: " + lock_path);
        }
        if ((st.st_mode & 0077) != 0 || st.st_uid != ::geteuid()) {
            ::close(fd_);
            fd_ = -1;
            throw std::runtime_error("prove_replica_link: insecure reservation lock permissions or owner: " + lock_path);
        }
        while (::flock(fd_, LOCK_EX) != 0) {
            if (errno == EINTR) continue;
            ::close(fd_);
            fd_ = -1;
            throw std::runtime_error("prove_replica_link: failed to acquire reservation lock: " + lock_path);
        }
#else
        const std::wstring wpath = std::filesystem::path(lock_path).wstring();
        h_ = ::CreateFileW(wpath.c_str(),
                           GENERIC_READ | GENERIC_WRITE,
                           FILE_SHARE_READ | FILE_SHARE_WRITE,
                           nullptr,
                           OPEN_ALWAYS,
                           FILE_ATTRIBUTE_NORMAL,
                           nullptr);
        if (h_ == INVALID_HANDLE_VALUE) {
            throw std::runtime_error("prove_replica_link: failed to open Windows reservation lock: " + lock_path);
        }
        OVERLAPPED ov{};
        if (!::LockFileEx(h_, LOCKFILE_EXCLUSIVE_LOCK, 0, MAXDWORD, MAXDWORD, &ov)) {
            ::CloseHandle(h_);
            h_ = INVALID_HANDLE_VALUE;
            throw std::runtime_error("prove_replica_link: failed to acquire Windows reservation lock: " + lock_path);
        }
#endif
    }

    ~ScopedVaultInitLock() {
#if !defined(_WIN32)
        if (fd_ >= 0) {
            ::flock(fd_, LOCK_UN);
            ::close(fd_);
            fd_ = -1;
        }
#else
        if (h_ != INVALID_HANDLE_VALUE) {
            OVERLAPPED ov{};
            (void)::UnlockFileEx(h_, 0, MAXDWORD, MAXDWORD, &ov);
            (void)::CloseHandle(h_);
            h_ = INVALID_HANDLE_VALUE;
        }
#endif
    }

    ScopedVaultInitLock(const ScopedVaultInitLock&) = delete;
    ScopedVaultInitLock& operator=(const ScopedVaultInitLock&) = delete;

private:
#if !defined(_WIN32)
    int fd_ = -1;
#else
    HANDLE h_ = INVALID_HANDLE_VALUE;
#endif
};

}  // namespace

// ============================================================================
// 1. CSPRNG Seed & Tokenizer Digest Authentication
// ============================================================================

Seed256 generate_csprng_seed() {
    Seed256 seed{};
#if !defined(_WIN32)
    const int fd = ::open("/dev/urandom", O_RDONLY);
    if (fd < 0) {
        throw std::runtime_error("generate_csprng_seed: failed to open /dev/urandom");
    }
    size_t got = 0;
    while (got < seed.size()) {
        const ssize_t n = ::read(fd, seed.data() + got, seed.size() - got);
        if (n < 0) {
            if (errno == EINTR) continue;
            ::close(fd);
            throw std::runtime_error("generate_csprng_seed: read(/dev/urandom) failed");
        }
        if (n == 0) {
            ::close(fd);
            throw std::runtime_error("generate_csprng_seed: unexpected EOF from /dev/urandom");
        }
        got += static_cast<size_t>(n);
    }
    ::close(fd);
#else
    using BCryptGenRandomFn = long(WINAPI*)(void*, unsigned char*, unsigned long, unsigned long);
    constexpr unsigned long kBcryptUseSystemPreferredRng = 0x00000002UL;
    HMODULE hmod = ::LoadLibraryW(L"bcrypt.dll");
    if (hmod == nullptr) {
        throw std::runtime_error("generate_csprng_seed: LoadLibraryW(bcrypt.dll) failed");
    }
    struct ModuleGuard {
        HMODULE h;
        ~ModuleGuard() {
            if (h != nullptr) {
                (void)::FreeLibrary(h);
            }
        }
    } guard{hmod};

    const FARPROC raw_proc = ::GetProcAddress(hmod, "BCryptGenRandom");
    if (raw_proc == nullptr) {
        throw std::runtime_error("generate_csprng_seed: GetProcAddress(BCryptGenRandom) failed");
    }
    BCryptGenRandomFn fn = nullptr;
    static_assert(sizeof(fn) == sizeof(raw_proc));
    std::memcpy(&fn, &raw_proc, sizeof(fn));

    const long status = fn(nullptr, seed.data(), static_cast<unsigned long>(seed.size()), kBcryptUseSystemPreferredRng);
    if (status != 0L) {
        throw std::runtime_error("generate_csprng_seed: BCryptGenRandom failed");
    }
#endif
    return seed;
}

Digest256 compute_tokenizer_digest(const TokenizerSpec& tok) {
    const auto dims = TokenizerDims::from_v_tok(tok.V_tok, tok.D);
    if (tok.V_tok < 2U || tok.B_tok != dims.B_tok || tok.B_V != dims.B_V || tok.V_pad != dims.V_pad) {
        throw std::invalid_argument("compute_tokenizer_digest: inconsistent TokenizerSpec dimensions");
    }
    if (tok.valid_vocab.size() != tok.V_pad || tok.is_eos.size() != tok.V_pad) {
        throw std::invalid_argument("compute_tokenizer_digest: bitmap size mismatch");
    }

    const size_t packed_bytes = (static_cast<size_t>(tok.V_pad) + 7ULL) / 8ULL;
    std::vector<uint8_t> payload;
    payload.reserve(5ULL * 8ULL + 2ULL * packed_bytes);

    auto push_u64 = [&](uint64_t v) {
        for (int i = 0; i < 8; ++i) payload.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xFFULL));
    };
    push_u64(tok.V_tok);
    push_u64(tok.D);
    push_u64(tok.B_tok);
    push_u64(tok.B_V);
    push_u64(tok.V_pad);

    auto push_packbits_le = [&](const std::vector<uint8_t>& bits) {
        const size_t base = payload.size();
        payload.resize(base + packed_bytes, 0U);
        for (size_t i = 0; i < bits.size(); ++i) {
            if (bits[i] != 0U && bits[i] != 1U) {
                throw std::invalid_argument("compute_tokenizer_digest: non-boolean bitmap entry");
            }
            if (bits[i] == 1U) {
                payload[base + (i >> 3U)] |= static_cast<uint8_t>(1U << (i & 7U));
            }
        }
    };
    push_packbits_le(tok.valid_vocab);
    push_packbits_le(tok.is_eos);

    return blake2b_256_personalized("ARCHZKP_TOK_V1", payload);
}

void authenticate_tokenizer_spec(const TokenizerSpec& tok, const TierConfig& tier) {
    tok.validate_for_tier(tier);
    const auto dims = TokenizerDims::from_v_tok(tok.V_tok, tok.D);
    if (tok.V_tok < 2U || tok.B_tok != dims.B_tok || tok.B_V != dims.B_V || tok.V_pad != dims.V_pad) {
        throw std::runtime_error("TokenizerSpec dimensions inconsistent");
    }
    if (tok.valid_vocab.size() != tok.V_pad || tok.is_eos.size() != tok.V_pad) {
        throw std::runtime_error("TokenizerSpec bitmap sizes inconsistent");
    }
    uint32_t n_valid = 0;
    uint32_t n_eos = 0;
    for (uint32_t i = 0; i < tok.V_pad; ++i) {
        const uint8_t vv = tok.valid_vocab[i];
        const uint8_t ee = tok.is_eos[i];
        if ((vv != 0U && vv != 1U) || (ee != 0U && ee != 1U)) {
            throw std::runtime_error("TokenizerSpec contains non-boolean bitmap entry");
        }
        if (i >= tok.V_tok && (vv != 0U || ee != 0U)) {
            throw std::runtime_error("TokenizerSpec padding bitmap must be zero");
        }
        if (ee == 1U && vv != 1U) {
            throw std::runtime_error("TokenizerSpec marks EOS token invalid");
        }
        n_valid += vv;
        n_eos += ee;
    }
    if (n_eos == 0U || n_valid <= n_eos) {
        throw std::runtime_error("TokenizerSpec requires >= 1 EOS and >= 1 non-EOS valid token");
    }
    const Digest256 recomputed = compute_tokenizer_digest(tok);
    if (!ct_eq_32_sl(recomputed, tok.tokenizer_digest)) {
        throw std::runtime_error("TokenizerSpec digest mismatch against recomputed BLAKE2b-256");
    }
}

// ============================================================================
// 2. Static Master Tree Layout, Commitment & PublicStaticCommitment
// ============================================================================

// Single source of truth for Tree 0 static master k_data geometry across all tiers:
//   - TINY / SMALL (<= 2^22 elems):        k_data = 2^14 -> m_rows = 34..36 <= 128
//   - 0.5B         (~2^30 elems):          k_data = 2^21 -> m_rows ~ 513, k_msg = 2^22, n_code = 2^25
//   - 1.5B         (~2^31 elems):          k_data = 2^22 -> m_rows ~ 513, k_msg = 2^23, n_code = 2^26
//   - 3B / 8B      (~2^32..2^33 elems):    k_data = 2^23 -> m_rows ~ 513..1025, k_msg = 2^24, n_code = 2^27
inline uint64_t static_master_target_k_data(uint64_t total_elems) noexcept {
    if (total_elems <= (1ULL << 22)) {
        return 1ULL << 14;
    }
    if (total_elems <= (1ULL << 30) + (1ULL << 28)) {
        return 1ULL << 21;
    }
    if (total_elems <= (1ULL << 32)) {
        return 1ULL << 22;
    }
    return 1ULL << 23;
}

uint64_t static_master_m_rows(const TierConfig& tier) {
    check_tier_setup_bounds(tier);
    const auto schema = build_static_table_schema(tier);
    ARCHZKP_CHECK(schema.size() == NUM_STATIC_TABLES);

    uint64_t total_elems = 0;
    for (const auto& desc : schema) {
        total_elems += desc.num_elems;
    }
    const uint64_t k_data = static_master_target_k_data(total_elems);

    uint64_t cursor = 0;
    for (const auto& desc : schema) {
        const uint64_t align = std::min<uint64_t>(desc.num_elems, k_data);
        cursor = (cursor + align - 1ULL) & ~(align - 1ULL);
        cursor += desc.num_elems;
    }
    const uint64_t m_rows = (cursor + k_data - 1ULL) / k_data;
    return (m_rows == 0ULL) ? 1ULL : m_rows;
}

JointMatrixLayout build_static_master_layout(const TierConfig& tier,
                                             uint64_t max_openings,
                                             const RegimeParams& regime) {
    check_tier_setup_bounds(tier);
    if (max_openings == 0ULL) {
        throw std::invalid_argument("build_static_master_layout: max_openings must be >= 1");
    }
    const uint64_t per_open = static_cast<uint64_t>(regime.per_opening_blinding_slots());
    const uint64_t anchor_slots = 3ULL * static_cast<uint64_t>(regime.num_ood_samples);
    if (per_open == 0ULL ||
        max_openings > ((std::numeric_limits<uint64_t>::max() - anchor_slots) / per_open)) {
        throw std::overflow_error("build_static_master_layout: b_tail overflow");
    }
    const uint64_t b_tail = regime.static_blinding_tail_for_openings(max_openings);

    const auto schema = build_static_table_schema(tier);
    ARCHZKP_CHECK(schema.size() == NUM_STATIC_TABLES);

    std::vector<TableRegistration> regs;
    regs.reserve(NUM_STATIC_TABLES);
    uint64_t total_elems = 0;
    for (const auto& desc : schema) {
        regs.push_back(TableRegistration::make(desc.name, desc.shape));
        total_elems += desc.num_elems;
    }

    const uint64_t target_k_data = static_master_target_k_data(total_elems);

    return JointMatrixLayout::build(
        /*tree_id=*/0U,
        /*is_ext=*/false,
        regs,
        target_k_data,
        b_tail,
        regime,
        /*attach_periodic_mask=*/false,
        /*min_mask_slots=*/0ULL,
        /*has_static_ood_anchor=*/(regime.num_ood_samples > 0U));
}

JointMasterTree commit_static_master_tree(const StaticModelBundle& model,
                                          const Seed256& prf_seed,
                                          uint64_t max_openings,
                                          const RegimeParams& regime,
                                          bool prefer_cuda) {
    const auto layout = build_static_master_layout(model.tier, max_openings, regime);
    AlignedFpBuffer packed_fp = pack_static_master_buffer(model, layout);
    return JointMasterTree::commit_fp_owned(layout, prf_seed, std::move(packed_fp), prefer_cuda);
}

size_t PublicStaticCommitment::exact_wire_bytes(const TierConfig& tier, SecurityRegime regime) {
    const size_t sood_bytes =
        (regime == SecurityRegime::JOHNSON_OOD)
            ? (static_cast<size_t>(static_master_m_rows(tier)) * 24ULL)
            : 0ULL;
    return 8ULL                                  // AZKPCM01
           + 4ULL + std::strlen(PROTOCOL_VERSION) // protocol_version
           + 4ULL + tier.tier_id.size()          // tier_id
           + 1ULL                                // regime
           + 4ULL                                // pow_bits
           + 1ULL                                // is_replica
           + 8ULL                                // max_openings
           + 32ULL + 32ULL + 32ULL               // tokenizer_digest, static_master_root, linked_master_digest
           + sood_bytes;                         // static_ood_evals (m_rows * 24B iff JOHNSON_OOD)
}

void PublicStaticCommitment::validate() const {
    if (protocol_version != PROTOCOL_VERSION) {
        throw std::runtime_error("PublicStaticCommitment: unsupported protocol_version: " + protocol_version);
    }
    const auto tier = TierConfig::get(tier_id);
    if (regime != SecurityRegime::CA_D2 && regime != SecurityRegime::STRICT_D3 &&
        regime != SecurityRegime::JOHNSON_OOD) {
        throw std::runtime_error("PublicStaticCommitment: invalid SecurityRegime");
    }
    if (pow_bits > 32U) {
        throw std::runtime_error("PublicStaticCommitment: pow_bits > 32");
    }
    if (max_openings == 0ULL) {
        throw std::runtime_error("PublicStaticCommitment: max_openings must be >= 1");
    }
    if (!is_replica) {
        if (!is_zero_digest(linked_master_digest)) {
            throw std::runtime_error("PublicStaticCommitment: master C_{M,0} must have all-zero linked_master_digest");
        }
    } else {
        if (max_openings < 2ULL) {
            throw std::runtime_error("PublicStaticCommitment: replica C_{M,j} must have max_openings >= 2");
        }
        if (is_zero_digest(linked_master_digest)) {
            throw std::runtime_error("PublicStaticCommitment: replica C_{M,j} must have non-zero linked_master_digest");
        }
    }
    const size_t expected_sood =
        (regime == SecurityRegime::JOHNSON_OOD) ? static_cast<size_t>(static_master_m_rows(tier)) : 0ULL;
    if (static_ood_evals.size() != expected_sood) {
        throw std::runtime_error("PublicStaticCommitment: static_ood_evals length mismatch for tier/regime");
    }
    for (const auto& e : static_ood_evals) {
        if (e.c0.v >= GOLDILOCKS_P || e.c1.v >= GOLDILOCKS_P || e.c2.v >= GOLDILOCKS_P) {
            throw std::runtime_error("PublicStaticCommitment: non-canonical ExtField limb in static_ood_evals");
        }
    }
}

Digest256 PublicStaticCommitment::commitment_digest() const {
    validate();
    Blake3State st;
    st.init();
    // Leading byte 0x41 ('A') strictly disjoint from 0x00 (leaf), 0x01 (node), 0x02 (Transcript), 0x03 (PoW)
    const std::string_view dom(DOMAIN_CM_DIGEST);  // "AZKP_PROD_CMDIG2"
    st.update(std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(dom.data()), dom.size()));
    st.update_u64_le(dom.size());

    st.update_u64_le(protocol_version.size());
    st.update(std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(protocol_version.data()), protocol_version.size()));

    st.update_u64_le(tier_id.size());
    st.update(std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(tier_id.data()), tier_id.size()));

    st.update_u8(static_cast<uint8_t>(regime));
    st.update_u32_le(pow_bits);
    st.update_u8(is_replica ? 1U : 0U);
    st.update_u64_le(max_openings);
    st.update(tokenizer_digest);
    st.update(static_master_root);
    st.update(linked_master_digest);
    st.update_u64_le(static_ood_evals.size());
    for (const auto& e : static_ood_evals) {
        st.update_u64_le(e.c0.v);
        st.update_u64_le(e.c1.v);
        st.update_u64_le(e.c2.v);
    }
    return st.finalize_256();
}

void PublicStaticCommitment::absorb_into(Transcript& tr, std::string_view prefix) const {
    validate();
    const std::string p(prefix);
    tr.absorb_bytes(p + "/ver",
                    std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(protocol_version.data()),
                                             protocol_version.size()));
    tr.absorb_bytes(p + "/tier",
                    std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(tier_id.data()), tier_id.size()));
    tr.absorb_u64(p + "/regime", static_cast<uint64_t>(regime));
    tr.absorb_u64(p + "/pow_bits", pow_bits);
    tr.absorb_u64(p + "/is_replica", is_replica ? 1ULL : 0ULL);
    tr.absorb_u64(p + "/max_openings", max_openings);
    tr.absorb_digest(p + "/tok_digest", tokenizer_digest);
    tr.absorb_digest(p + "/root", static_master_root);
    tr.absorb_digest(p + "/linked_master", linked_master_digest);
    tr.absorb_u64(p + "/num_static_ood", static_ood_evals.size());
    if (!static_ood_evals.empty()) {
        tr.absorb_ext_vec(p + "/static_ood_evals", static_ood_evals);
    }
    tr.absorb_digest(p + "/cm_digest", commitment_digest());
}

MasterTreeCommitment PublicStaticCommitment::to_master_tree_commitment(const RegimeParams& regime_params) const {
    validate();
    if (regime_params.regime != regime || regime_params.pow_bits != pow_bits) {
        throw std::invalid_argument("PublicStaticCommitment regime/pow_bits mismatch with RegimeParams");
    }
    const auto tier = TierConfig::get(tier_id);
    return MasterTreeCommitment{
        build_static_master_layout(tier, max_openings, regime_params),
        static_master_root,
        static_ood_evals,
    };
}

void PublicStaticCommitment::serialize(BinaryWriter& w) const {
    validate();
    w.write_fixed_magic(AZKP_CM_MAGIC);
    w.write_string(protocol_version);
    w.write_string(tier_id);
    w.write_u8(static_cast<uint8_t>(regime));
    w.write_u32_le(pow_bits);
    w.write_u8(is_replica ? 1U : 0U);
    w.write_u64_le(max_openings);
    write_digest(w, tokenizer_digest);
    write_digest(w, static_master_root);
    write_digest(w, linked_master_digest);
    for (const auto& e : static_ood_evals) {
        write_ext_le(w, e);
    }
}

PublicStaticCommitment PublicStaticCommitment::deserialize(BinaryReader& r) {
    r.expect_fixed_magic(AZKP_CM_MAGIC);
    PublicStaticCommitment cm;
    cm.protocol_version = r.read_string(256);
    cm.tier_id = r.read_string(64);
    const uint8_t reg_u8 = r.read_u8();
    if (reg_u8 > 2U) {
        throw std::runtime_error("PublicStaticCommitment::deserialize: invalid regime byte");
    }
    cm.regime = static_cast<SecurityRegime>(reg_u8);
    cm.pow_bits = r.read_u32_le();
    const uint8_t rep_u8 = r.read_u8();
    if (rep_u8 > 1U) {
        throw std::runtime_error("PublicStaticCommitment::deserialize: invalid is_replica byte");
    }
    cm.is_replica = (rep_u8 == 1U);
    cm.max_openings = r.read_u64_le();
    cm.tokenizer_digest = read_digest(r);
    cm.static_master_root = read_digest(r);
    cm.linked_master_digest = read_digest(r);
    if (cm.regime == SecurityRegime::JOHNSON_OOD) {
        const auto tier = TierConfig::get(cm.tier_id);
        const size_t n_sood = static_cast<size_t>(static_master_m_rows(tier));
        cm.static_ood_evals.resize(n_sood);
        for (auto& e : cm.static_ood_evals) {
            e = read_ext_canonical(r);
        }
    }
    cm.validate();
    return cm;
}

void PublicStaticCommitment::save_to_file(const std::string& path) const {
    BinaryWriter w;
    serialize(w);
    w.save_to_file(path);
}

PublicStaticCommitment PublicStaticCommitment::load_from_file(const std::string& path) {
    // Peek tiny fixed header on stack (0 heap allocation) to compute exact symbolic byte length for load_file_exact
    size_t exact_cm_bytes = 0;
    {
        std::ifstream ifs(path, std::ios::binary);
        if (!ifs) {
            throw std::runtime_error("Failed to open file for reading: " + path);
        }
        uint8_t hdr[48]{};
        ifs.read(reinterpret_cast<char*>(hdr), sizeof(hdr));
        const auto got = ifs.gcount();
        const size_t ver_len = std::strlen(PROTOCOL_VERSION);
        if (got >= static_cast<std::streamsize>(8ULL + 4ULL + ver_len + 4ULL) &&
            std::memcmp(hdr, AZKP_CM_MAGIC, 8) == 0) {
            const uint32_t vlen = static_cast<uint32_t>(hdr[8]) |
                                  (static_cast<uint32_t>(hdr[9]) << 8) |
                                  (static_cast<uint32_t>(hdr[10]) << 16) |
                                  (static_cast<uint32_t>(hdr[11]) << 24);
            if (vlen == ver_len && std::memcmp(hdr + 12, PROTOCOL_VERSION, ver_len) == 0) {
                const size_t toff = 12ULL + ver_len;
                const uint32_t tlen = static_cast<uint32_t>(hdr[toff]) |
                                      (static_cast<uint32_t>(hdr[toff + 1]) << 8) |
                                      (static_cast<uint32_t>(hdr[toff + 2]) << 16) |
                                      (static_cast<uint32_t>(hdr[toff + 3]) << 24);
                if (tlen <= 8U && static_cast<size_t>(got) >= toff + 4ULL + tlen + 1ULL) {
                    const std::string tid(reinterpret_cast<const char*>(hdr + toff + 4ULL), tlen);
                    const uint8_t reg_u8 = hdr[toff + 4ULL + tlen];
                    if (reg_u8 <= 2U) {
                        try {
                            const auto tier = TierConfig::get(tid);
                            exact_cm_bytes = exact_wire_bytes(tier, static_cast<SecurityRegime>(reg_u8));
                        } catch (const std::exception&) {
                            exact_cm_bytes = 0;
                        }
                    }
                }
            }
        }
    }
    const auto raw = (exact_cm_bytes > 0) ? BinaryReader::load_file_exact(path, exact_cm_bytes)
                                          : BinaryReader::load_file_bounded(path, 65536ULL);
    BinaryReader r(raw);
    auto cm = deserialize(r);
    if (!r.eof()) {
        throw std::runtime_error("Trailing bytes in PublicStaticCommitment file: " + path);
    }
    return cm;
}

// ============================================================================
// 3. SetupProof Wire Format & Phase-1 Offline Setup Prover / Verifier
// ============================================================================

size_t SetupProof::exact_wire_bytes(const TierConfig& tier,
                                    uint64_t max_openings,
                                    const RegimeParams& regime) {
    size_t bytes = 8ULL + 32ULL;  // AZKPSU01 magic + aux_tree_root
    for (const auto& pm : get_setup_pw_meta(tier)) {
        bytes += ZeroCheckProof::exact_wire_bytes(pm.num_vars, pm.degree, pm.priv_degree, pm.num_end_values);
    }
    const auto u16_qlogs = get_setup_u16_query_log2s(tier);
    bytes += LogUpGkrProof::exact_wire_bytes(u16_qlogs, log2_exact_u64(T_U16_SIZE));
    for (const auto& sm : get_setup_structural_meta(tier)) {
        bytes += LogUpGkrProof::exact_wire_bytes(sm.query_log2s, sm.table_log2);
    }
    const std::array<JointMatrixLayout, 2> layouts = {
        build_static_master_layout(tier, max_openings, regime),
        build_setup_aux_layout(tier, regime),
    };
    bytes += BatSigmaPcsProof::exact_wire_bytes(layouts, regime);
    return bytes;
}

void SetupProof::serialize(BinaryWriter& w) const {
    ARCHZKP_CHECK(pw_proofs.size() == NUM_SETUP_PW_GROUPS);
    ARCHZKP_CHECK(structural_logup_proofs.size() == NUM_SETUP_STRUCTURAL_LOGUPS);
    w.write_fixed_magic(AZKP_SU_MAGIC);
    write_digest(w, aux_tree_root);
    for (const auto& zp : pw_proofs) {
        zp.serialize(w);
    }
    u16_logup_proof.serialize(w);
    for (const auto& lp : structural_logup_proofs) {
        lp.serialize(w);
    }
    pcs_proof.serialize(w);
}

SetupProof SetupProof::deserialize(BinaryReader& r,
                                   const TierConfig& tier,
                                   uint64_t max_openings,
                                   const RegimeParams& regime) {
    r.expect_fixed_magic(AZKP_SU_MAGIC);
    SetupProof p;
    p.aux_tree_root = read_digest(r);

    const auto pw_meta = get_setup_pw_meta(tier);
    p.pw_proofs.resize(NUM_SETUP_PW_GROUPS);
    for (size_t g = 0; g < NUM_SETUP_PW_GROUPS; ++g) {
        p.pw_proofs[g] = ZeroCheckProof::deserialize(
            r, ZeroCheckMode::POINTWISE,
            pw_meta[g].num_vars, pw_meta[g].degree, pw_meta[g].priv_degree, pw_meta[g].num_end_values);
    }

    const auto u16_qlogs = get_setup_u16_query_log2s(tier);
    p.u16_logup_proof = LogUpGkrProof::deserialize(r, u16_qlogs, log2_exact_u64(T_U16_SIZE));

    const auto struct_meta = get_setup_structural_meta(tier);
    p.structural_logup_proofs.resize(NUM_SETUP_STRUCTURAL_LOGUPS);
    for (size_t i = 0; i < NUM_SETUP_STRUCTURAL_LOGUPS; ++i) {
        p.structural_logup_proofs[i] = LogUpGkrProof::deserialize(
            r, struct_meta[i].query_log2s, struct_meta[i].table_log2);
    }

    const std::array<JointMatrixLayout, 2> layouts = {
        build_static_master_layout(tier, max_openings, regime),
        build_setup_aux_layout(tier, regime),
    };
    p.pcs_proof = BatSigmaPcsProof::deserialize(r, layouts, regime);
    return p;
}

void SetupProof::save_to_file(const std::string& path) const {
    BinaryWriter w;
    serialize(w);
    w.save_to_file(path);
}

SetupProof SetupProof::load_from_file(const std::string& path,
                                      const TierConfig& tier,
                                      uint64_t max_openings,
                                      const RegimeParams& regime) {
    const size_t expected_bytes = exact_wire_bytes(tier, max_openings, regime);
    const auto raw = BinaryReader::load_file_exact(path, expected_bytes);
    BinaryReader r(raw);
    auto p = deserialize(r, tier, max_openings, regime);
    if (!r.eof()) {
        throw std::runtime_error("Trailing bytes in SetupProof file: " + path);
    }
    return p;
}

namespace {

inline ExtField squeeze_ext_nonzero_sl(Transcript& tr, std::string_view label) {
    for (uint64_t attempt = 0;; ++attempt) {
        std::string lbl(label);
        if (attempt > 0ULL) {
            lbl += "#";
            lbl += std::to_string(attempt);
        }
        const ExtField e = tr.squeeze_ext(lbl);
        if (!e.is_zero()) {
            return e;
        }
    }
}

// Fast 1-pass exact vanishing check + endpoint MLE evaluation for degree-1 linear identity
// `su/pw_W`: (W + 2^19) - W_lo - 2^16 * W_hi == 0 over [R_cap, D, D].
// Produces BIT-EXACT ZeroCheckProof, Transcript state, mask allocations, and PCS LinearForms
// matching prove_gruen_zerocheck. If ANY element fails the vanishing check (e.g. tampered negative test)
// or any precondition is unmet, leaves `tr` and `pcs` completely untouched and returns false so the
// caller transparently falls back to prove_gruen_zerocheck.
bool try_prove_setup_pw_W_fast(const TierConfig& tier,
                               const SetupPwGroupSpec& spec,
                               ProverPcsSession& pcs,
                               Transcript& tr,
                               ZeroCheckProof& prf_out) {
    if (spec.stmt_id != "su/pw_W" || spec.degree != 1U || spec.priv_degree != 1U ||
        spec.num_rels != 1U || spec.priv_cols.size() != 3U || !spec.pub_cols.empty()) {
        return false;
    }
    if (!pcs.has_mask_tree()) {
        return false;
    }
    const uint64_t n = static_cast<uint64_t>(tier.R_cap) * static_cast<uint64_t>(tier.D) * static_cast<uint64_t>(tier.D);
    if (n == 0ULL || !is_pow2_u64(n)) {
        return false;
    }
    const uint32_t ell = log2_exact_u64(n);
    if (ell == 0U || ell > 56U) {
        return false;
    }

    std::array<std::span<const Fp>, 3> col_spans{};
    for (size_t c = 0; c < 3ULL; ++c) {
        const auto& col = spec.priv_cols[c];
        if (col.is_virtual || col.is_single_elem || col.tree_idx >= pcs.num_trees()) {
            return false;
        }
        if (!col.kept_axes.empty()) {
            if (col.kept_axes.size() != spec.full_shape.size()) {
                return false;
            }
            for (size_t a = 0; a < col.kept_axes.size(); ++a) {
                if (col.kept_axes[a] != static_cast<uint32_t>(a)) {
                    return false;
                }
            }
        }
        const auto& tree = pcs.tree(col.tree_idx);
        const auto& lay = tree.layout();
        if (lay.is_ext || col.table_id >= lay.tables.size()) {
            return false;
        }
        const auto& tb = lay.tables[col.table_id];
        if (tb.num_elems != n) {
            return false;
        }
        const size_t off = static_cast<size_t>(tb.row_start) * static_cast<size_t>(lay.k_data) +
                           static_cast<size_t>(tb.col_start);
        const auto dfp = tree.data_fp();
        if (off + static_cast<size_t>(n) > dfp.size()) {
            return false;
        }
        col_spans[c] = dfp.subspan(off, static_cast<size_t>(n));
    }

    const size_t u_slots_cnt = static_cast<size_t>(ell) + 2ULL;  // ZkHidingPoly::total_slots(ell, 1, 1)
    const uint32_t u_slot_base = pcs.used_mask_slots();
    const uint32_t end_slot_base = u_slot_base + static_cast<uint32_t>(u_slots_cnt);
    if (static_cast<uint64_t>(end_slot_base) + 3ULL > pcs.max_mask_slots()) {
        return false;
    }
    const auto mask_coeffs = pcs.tree(pcs.mask_tree_idx()).periodic_mask_coeffs();
    if (static_cast<size_t>(end_slot_base) + 3ULL > mask_coeffs.size()) {
        return false;
    }

    // Work on a local copy of Transcript so a vanishing-check failure rolls back with zero side effects!
    Transcript tr_tmp = tr;
    tr_tmp.absorb_bytes("zc/stmt", std::span<const uint8_t>(
        reinterpret_cast<const uint8_t*>(spec.stmt_id.data()), spec.stmt_id.size()));
    tr_tmp.absorb_u64("zc/mode", static_cast<uint64_t>(ZeroCheckMode::POINTWISE));
    tr_tmp.absorb_u64("zc/ell", ell);
    tr_tmp.absorb_u64("zc/deg", 1ULL);
    tr_tmp.absorb_u64("zc/pdeg", 1ULL);
    tr_tmp.absorb_u64("zc/npriv", 3ULL);
    for (size_t i = 0; i < 3ULL; ++i) {
        spec.priv_cols[i].absorb_into(tr_tmp, "zc/p" + std::to_string(i));
    }
    tr_tmp.absorb_u64("zc/npub", 0ULL);
    {
        std::vector<uint32_t> tids = {
            spec.priv_cols[0].tree_idx,
            spec.priv_cols[1].tree_idx,
            spec.priv_cols[2].tree_idx,
            pcs.mask_tree_idx(),
        };
        std::sort(tids.begin(), tids.end());
        tids.erase(std::unique(tids.begin(), tids.end()), tids.end());
        tr_tmp.absorb_u64("zc/comm/nroots", tids.size());
        for (size_t i = 0; i < tids.size(); ++i) {
            const uint32_t tidx = tids[i];
            tr_tmp.absorb_u64("zc/comm/rt_id_" + std::to_string(i), tidx);
            tr_tmp.absorb_digest("zc/comm/rt_" + std::to_string(i), pcs.tree(tidx).root());
        }
        tr_tmp.absorb_u64("zc/has_start", 0ULL);
    }

    const auto tau = tr_tmp.squeeze_ext_vec("zc/tau", ell);

    // ZkHidingPoly (is_eq_mode=true, deg=1, priv_deg=1):
    //   u_spatial(r, 1) = m[r] for r in [0..ell), u_y(0) = m[ell], u_y(1) = m[ell+1].
    ExtField hs = mask_coeffs[static_cast<size_t>(u_slot_base) + ell];
    for (uint32_t r = 0; r < ell; ++r) {
        hs += tau[r] * mask_coeffs[static_cast<size_t>(u_slot_base) + r];
    }

    ZeroCheckProof prf;
    prf.mode = ZeroCheckMode::POINTWISE;
    prf.num_vars = ell;
    prf.degree = 1U;
    prf.priv_degree = 1U;
    prf.num_end_values = 3U;
    prf.hs = hs;
    prf.round_scalars.resize(ell);

    tr_tmp.absorb_ext("zc/hs", prf.hs);
    const ExtField eps = squeeze_ext_nonzero_sl(tr_tmp, "zc/eps");
    ExtField cur = prf.hs;

    std::vector<ExtField> gammas(ell);
    for (uint32_t r = 0; r < ell; ++r) {
        const ExtField gk = mask_coeffs[static_cast<size_t>(u_slot_base) + r];
        prf.round_scalars[r] = gk;
        tr_tmp.absorb_ext("zc/r" + std::to_string(r) + "_g1", gk);
        const ExtField g0 = cur - tau[r] * gk;
        const ExtField gamma_r = tr_tmp.squeeze_ext("zc/g" + std::to_string(r));
        gammas[r] = gamma_r;
        cur = gk * gamma_r + g0;
    }

    // 1-pass exact vanishing check + 3-way Split-Eq endpoint MLE evaluation (<= 168 KiB eq tables even at 8B!)
    const uint32_t ell_lo = std::min<uint32_t>(ell, 10U);
    const uint32_t ell_mid = std::min<uint32_t>(ell - ell_lo, 12U);
    const uint32_t ell_hi = ell - ell_lo - ell_mid;
    const size_t n_lo = 1ULL << ell_lo;
    const size_t n_mid = 1ULL << ell_mid;
    const size_t mid_mask = n_mid - 1ULL;
    const size_t n_blocks = static_cast<size_t>(n) >> ell_lo;

    const auto eq_lo = build_eq_table(std::span<const ExtField>(gammas.data(), ell_lo));
    const auto eq_mid = build_eq_table(std::span<const ExtField>(gammas.data() + ell_lo, ell_mid));
    const auto eq_hi = build_eq_table(std::span<const ExtField>(gammas.data() + ell_lo + ell_mid, ell_hi));

    const Fp* w_ptr = col_spans[0].data();
    const Fp* wlo_ptr = col_spans[1].data();
    const Fp* whi_ptr = col_spans[2].data();
    const Fp k2_19 = Fp::from_raw_unchecked(1ULL << 19);
    const Fp k2_16 = Fp::from_raw_unchecked(1ULL << 16);

    bool all_zero = true;
    ExtField eval_wlo = ExtField::zero();
    ExtField eval_whi = ExtField::zero();

#if defined(_OPENMP)
#pragma omp parallel if (n >= 16384ULL)
#endif
    {
        bool local_all_zero = true;
        ExtField local_wlo = ExtField::zero();
        ExtField local_whi = ExtField::zero();
#if defined(_OPENMP)
#pragma omp for schedule(static)
#endif
        for (int64_t bi = 0; bi < static_cast<int64_t>(n_blocks); ++bi) {
            if (!local_all_zero) {
                continue;
            }
            const size_t block = static_cast<size_t>(bi);
            const size_t base = block << ell_lo;
            const ExtField w_blk = eq_hi[block >> ell_mid] * eq_mid[block & mid_mask];
            detail::WideAcc lo0{}, lo1{}, lo2{};
            detail::WideAcc hi0{}, hi1{}, hi2{};
            for (size_t lo = 0; lo < n_lo; ++lo) {
                const size_t idx = base + lo;
                const Fp wv = w_ptr[idx];
                const Fp lov = wlo_ptr[idx];
                const Fp hiv = whi_ptr[idx];
                if (((wv + k2_19) - lov - k2_16 * hiv).v != 0ULL) {
                    local_all_zero = false;
                    break;
                }
                const ExtField& e = eq_lo[lo];
                lo0.add_mul(lov.v, e.c0.v);
                lo1.add_mul(lov.v, e.c1.v);
                lo2.add_mul(lov.v, e.c2.v);
                hi0.add_mul(hiv.v, e.c0.v);
                hi1.add_mul(hiv.v, e.c1.v);
                hi2.add_mul(hiv.v, e.c2.v);
            }
            if (local_all_zero) {
                const ExtField b_lo(Fp::from_raw_unchecked(lo0.reduce_raw()),
                                    Fp::from_raw_unchecked(lo1.reduce_raw()),
                                    Fp::from_raw_unchecked(lo2.reduce_raw()));
                const ExtField b_hi(Fp::from_raw_unchecked(hi0.reduce_raw()),
                                    Fp::from_raw_unchecked(hi1.reduce_raw()),
                                    Fp::from_raw_unchecked(hi2.reduce_raw()));
                local_wlo += w_blk * b_lo;
                local_whi += w_blk * b_hi;
            }
        }
#if defined(_OPENMP)
#pragma omp critical
#endif
        {
            if (!local_all_zero) {
                all_zero = false;
            }
            eval_wlo += local_wlo;
            eval_whi += local_whi;
        }
    }

    if (!all_zero) {
        return false;  // Transparently fall back to prove_gruen_zerocheck!
    }

    // Because (W[i] + 2^19) - W_lo[i] - 2^16 * W_hi[i] == 0 at EVERY i in {0,1}^ell and sum_i eq(i, gammas) == 1:
    //   W(gammas) == W_lo(gammas) + 2^16 * W_hi(gammas) - 2^19 identically in ExtField!
    const ExtField e2_19(k2_19);
    const ExtField e2_16(k2_16);
    const ExtField eval_w = eval_wlo + e2_16 * eval_whi - e2_19;
    const std::array<ExtField, 3> end_priv_vals = {eval_w, eval_wlo, eval_whi};

    // Now commit exact mask allocations, Y-round hiding, claims, and transcript!
    ARCHZKP_CHECK(pcs.alloc_mask_slots(u_slots_cnt) == u_slot_base);
    ARCHZKP_CHECK(pcs.alloc_mask_slots(3ULL) == end_slot_base);

    const std::array<ExtField, 3> deltas = {
        mask_coeffs[static_cast<size_t>(end_slot_base) + 0ULL],
        mask_coeffs[static_cast<size_t>(end_slot_base) + 1ULL],
        mask_coeffs[static_cast<size_t>(end_slot_base) + 2ULL],
    };
    const ExtField py_eval0 = (end_priv_vals[0] + e2_19) - end_priv_vals[1] - e2_16 * end_priv_vals[2];
    const ExtField py_eval1 = ((end_priv_vals[0] + deltas[0]) + e2_19) - (end_priv_vals[1] + deltas[1]) -
                              e2_16 * (end_priv_vals[2] + deltas[2]);
    const ExtField py_mono1 = py_eval1 - py_eval0;

    prf.y_coeffs.resize(1U);
    prf.y_coeffs[0] = mask_coeffs[static_cast<size_t>(u_slot_base) + ell + 1ULL] + eps * py_mono1;
    tr_tmp.absorb_ext("zc/yq1", prf.y_coeffs[0]);

    const ExtField beta = squeeze_ext_nonzero_sl(tr_tmp, "zc/beta");
    cur += prf.y_coeffs[0] * beta;

    prf.end_values.resize(3U);
    for (size_t c = 0; c < 3ULL; ++c) {
        const ExtField v_hat = end_priv_vals[c] + beta * deltas[c];
        prf.end_values[c] = v_hat;
        tr_tmp.absorb_ext("zc/vhat" + std::to_string(c), v_hat);
    }
    const ExtField s0_eval = (prf.end_values[0] + e2_19) - prf.end_values[1] - e2_16 * prf.end_values[2];

    LinearForm claim0;
    for (uint32_t r = 0; r < ell; ++r) {
        claim0.add_mask(u_slot_base + r, gammas[r]);
    }
    const uint32_t y_base = u_slot_base + ell;
    claim0.add_mask(y_base, ExtField::one());
    claim0.add_mask(y_base + 1U, beta);
    claim0.add_const(eps * s0_eval - cur);
    pcs.add_claim(std::move(claim0));

    for (size_t c = 0; c < 3ULL; ++c) {
        LinearForm leaf_cl;
        leaf_cl.add_table_eval(spec.priv_cols[c].tree_idx, spec.priv_cols[c].table_id, gammas, ExtField::one());
        leaf_cl.add_mask(end_slot_base + static_cast<uint32_t>(c), beta);
        leaf_cl.add_const(-prf.end_values[c]);
        pcs.add_claim(std::move(leaf_cl));
    }

    tr = std::move(tr_tmp);
    prf_out = std::move(prf);
    return true;
}

SetupResult prove_setup_impl(StaticModelBundle* mutable_model_opt,
                             const StaticModelBundle& model,
                             const TokenizerSpec& tok,
                             const std::string& master_vault_dir,
                             uint64_t max_replica_links,
                             const RegimeParams& regime,
                             const Seed256& master_prf_seed,
                             const Seed256& session_seed,
                             bool prefer_cuda) {
    if (master_vault_dir.empty()) {
        throw std::invalid_argument("prove_setup: master_vault_dir must be non-empty");
    }
    if (max_replica_links == std::numeric_limits<uint64_t>::max()) {
        throw std::overflow_error("prove_setup: max_replica_links overflow");
    }
    // Prevent overwriting an existing vault before spending proving work
    {
        const std::filesystem::path dir(master_vault_dir);
        if (std::filesystem::exists(dir / "vault_header.bin") ||
            std::filesystem::exists(dir / "quota_state.bin") ||
            std::filesystem::exists(dir / "vault.bin") ||
            std::filesystem::exists(dir / "counter.bin")) {
            throw std::runtime_error("prove_setup: master vault already exists at " + master_vault_dir);
        }
    }

    const TierConfig tier = model.tier;
    const Digest256 model_tok_digest = model.tokenizer_digest;
    check_tier_setup_bounds(tier);
    authenticate_tokenizer_spec(tok, tier);
    model.validate(tok);

    // Master C_{M,0} budget: 1 setup opening + max_replica_links future link openings (0 online queries ever!)
    const uint64_t master_max_openings = max_replica_links + 1ULL;

    // Hedge caller-supplied master_prf_seed with fresh OS CSPRNG entropy so two setup runs with
    // identical caller seeds never share a static_master_root or static blinding tails!
    Seed256 eff_master_seed{};
    {
        static constexpr std::string_view kMasterHedgeTag = "AZKP_MASTER_SEED_HEDGE_V2";
        const Seed256 os_entropy = generate_csprng_seed();
        BinaryWriter hw;
        hw.reserve(kMasterHedgeTag.size() + 32ULL + 32ULL + 8ULL);
        hw.write_bytes(std::span<const uint8_t>(
            reinterpret_cast<const uint8_t*>(kMasterHedgeTag.data()), kMasterHedgeTag.size()));
        hw.write_bytes(os_entropy);
        hw.write_bytes(model_tok_digest);
        hw.write_u64_le(master_max_openings);
        eff_master_seed = blake3_256_keyed(master_prf_seed, hw.data());
    }

    const auto master_layout = build_static_master_layout(tier, master_max_openings, regime);
    AlignedFpBuffer packed_master = pack_static_master_buffer(model, master_layout);
    if (mutable_model_opt != nullptr) {
        // Immediately release 24 GiB W_packed (8B) BEFORE committing master_tree and BEFORE allocating
        // the 128.1 GiB aux_tree buffer, keeping 8B Setup Peak Host RAM at 64 + 128 = 192 GiB < 200 GiB!
        const size_t w_bytes = mutable_model_opt->w_packed_bytes();
        mutable_model_opt->release_w_packed();
        if (w_bytes >= (1ULL << 24)) {
            trim_host_heap();
        }
    }
    const JointMasterTree master_tree = JointMasterTree::commit_fp_owned(
        master_layout, eff_master_seed, std::move(packed_master), prefer_cuda);

    PublicStaticCommitment master_cm;
    master_cm.protocol_version = PROTOCOL_VERSION;
    master_cm.tier_id = tier.tier_id;
    master_cm.regime = regime.regime;
    master_cm.pow_bits = regime.pow_bits;
    master_cm.is_replica = false;
    master_cm.max_openings = master_max_openings;
    master_cm.tokenizer_digest = tok.tokenizer_digest;
    master_cm.static_master_root = master_tree.root();
    master_cm.linked_master_digest = Digest256{};
    master_cm.static_ood_evals = master_tree.static_ood_evals();
    master_cm.validate();

    // Generate & commit all 41 Setup Auxiliary Witness tables directly into ONE THP-aligned AlignedFpBuffer
    // (Tree 1, with shared periodic mask row) — zero duplicate 128 GiB aux_tables copy!
    const auto aux_layout = build_setup_aux_layout(tier, regime);
    Seed256 eff_setup_session_seed{};
    {
        static constexpr std::string_view kSetupHedgeTag = "AZKP_SETUP_SESS_HEDGE_V2";
        BinaryWriter hw;
        hw.reserve(kSetupHedgeTag.size() + 32ULL + 32ULL + 8ULL);
        hw.write_bytes(std::span<const uint8_t>(
            reinterpret_cast<const uint8_t*>(kSetupHedgeTag.data()), kSetupHedgeTag.size()));
        hw.write_bytes(eff_master_seed);
        hw.write_bytes(master_cm.static_master_root);
        hw.write_u64_le(max_replica_links);
        eff_setup_session_seed = blake3_256_keyed(session_seed, hw.data());
    }
    const Seed256 aux_prf_seed = derive_sub_seed(eff_setup_session_seed, "AZKP_SETUP_AUX_TREE");

    JointMasterTree aux_tree;
    if (mutable_model_opt != nullptr) {
        // Unpack AUX_W_LO / AUX_W_HI directly from master_tree.data_fp() (ST_W) since W_packed is already 0 B!
        const auto& ew = master_tree.layout().tables[ST_W];
        const size_t w_off = static_cast<size_t>(ew.row_start) * static_cast<size_t>(master_tree.layout().k_data) +
                             static_cast<size_t>(ew.col_start);
        const std::span<const Fp> master_w_span =
            master_tree.data_fp().subspan(w_off, static_cast<size_t>(ew.num_elems));
        AlignedFpBuffer packed_aux = pack_setup_aux_buffer(model, tok, aux_layout, master_w_span);
        // Release remaining static metadata vectors before aux_tree commit & IOP/PCS.
        *mutable_model_opt = StaticModelBundle{};
        aux_tree = JointMasterTree::commit_fp_owned(aux_layout, aux_prf_seed, std::move(packed_aux), prefer_cuda);
    } else {
        aux_tree = pack_and_commit_setup_aux_tree(model, tok, aux_layout, aux_prf_seed, prefer_cuda);
    }

    // Transcript & Joint BAT-sigma PCS Session across [master_tree (0), aux_tree (1)]
    Transcript tr(DOMAIN_SETUP_TRANSCRIPT);
    master_cm.absorb_into(tr, "su/master_cm");

    ProverPcsSession pcs(regime, derive_sub_seed(eff_setup_session_seed, "AZKP_SETUP_PCS"), prefer_cuda);
    const uint32_t t0 = pcs.register_tree(&master_tree, &tr);
    const uint32_t t1 = pcs.register_tree(&aux_tree, &tr);
    ARCHZKP_CHECK(t0 == 0U && t1 == 1U);

#if defined(ARCHZKP_CUDA_ENABLED)
    struct SetupGpuScratchGuard {
        bool active = false;
        ~SetupGpuScratchGuard() {
            if (active) {
                cuda::cuda_iop_release_scratch();
            }
        }
    } setup_gpu_scratch_guard;
    cuda::ScopedGpuTreeDataCache gpu_tree_cache;
    if (prefer_cuda && is_cuda_available()) {
        setup_gpu_scratch_guard.active = true;
        if (master_tree.device_data_fp() != nullptr) {
            gpu_tree_cache.register_external_fp(master_tree.data_fp(), master_tree.device_data_fp());
        }
        if (aux_tree.device_data_fp() != nullptr) {
            gpu_tree_cache.register_external_fp(aux_tree.data_fp(), aux_tree.device_data_fp());
        }
    }
#endif

    // Rule 1A: W[0, :, :] == 0 via random multilinear point OpenPublic claim (0 wire bytes!)
    {
        const uint32_t l_d = log2_exact_u64(tier.D);
        const uint32_t l_r = log2_exact_u64(tier.R_cap);
        const auto alpha_wk = tr.squeeze_ext_vec("su/alpha_wk", l_d);
        const auto alpha_wc = tr.squeeze_ext_vec("su/alpha_wc", l_d);
        const std::vector<ExtField> zeros_r(l_r, ExtField::zero());
        const std::array<std::vector<ExtField>, 3> axes = {zeros_r, alpha_wk, alpha_wc};
        const auto pt_w0 = join_axis_points(axes);
        pcs.add_open_public_claim(0U, ST_W, pt_w0, ExtField::zero());
    }

    SetupProof proof;
    proof.aux_tree_root = aux_tree.root();

    // All 13 shape-batched Delayed-Extension Gruen ZeroChecks
    proof.pw_proofs.resize(NUM_SETUP_PW_GROUPS);
    for (size_t g = 0; g < NUM_SETUP_PW_GROUPS; ++g) {
        const auto spec = make_pw_group_spec(g, tier, tok);
        const ExtField eta = (spec.num_rels > 1U)
                                 ? tr.squeeze_ext("su/pw_eta_" + std::to_string(g))
                                 : ExtField::one();
        if (g == 1ULL && try_prove_setup_pw_W_fast(tier, spec, pcs, tr, proof.pw_proofs[g])) {
            continue;
        }
        const auto poly = make_pw_group_poly(g, tier, tok, eta);
        auto [zp, zout] = prove_gruen_zerocheck(
            spec.stmt_id, ZeroCheckMode::POINTWISE,
            spec.full_shape, spec.priv_cols, spec.pub_cols, poly, pcs, tr);
        (void)zout;
        proof.pw_proofs[g] = std::move(zp);
    }

    // Batched T_u16 range & topological inequality LogUp-GKR proof
    {
        auto [u16_queries, u16_table] = build_setup_u16_lookup(tier);
        proof.u16_logup_proof = prove_logup_gkr("su/lu_u16", u16_queries, u16_table, pcs, tr);
    }

    // All 8 structural LogUp-GKR proofs (fanin, count_norm, m_dim, T_norm_scale, d_mm, p_norm, active_reads, SSA)
    {
        const auto struct_lus = build_setup_structural_logups(tier);
        proof.structural_logup_proofs.resize(NUM_SETUP_STRUCTURAL_LOGUPS);
        for (size_t i = 0; i < NUM_SETUP_STRUCTURAL_LOGUPS; ++i) {
            proof.structural_logup_proofs[i] = prove_logup_gkr(
                struct_lus[i].stmt_id, struct_lus[i].queries, struct_lus[i].table, pcs, tr);
        }
    }

#if defined(ARCHZKP_CUDA_ENABLED)
    // Release external cache refs & reusable IOP GPU scratch arena BEFORE PCS finalize!
    gpu_tree_cache.release();
    if (setup_gpu_scratch_guard.active) {
        cuda::cuda_iop_release_scratch();
        setup_gpu_scratch_guard.active = false;
    }
#endif

    // Finalize single BAT-sigma + Recursive Code-Switch PCS proof
    proof.pcs_proof = pcs.finalize_and_prove(tr);

    // Persist hedged 32-byte PRF seed ModelVault for sealed master C_{M,0} with max_queries = max_replica_links
    const uint32_t cap_depth = CapMerkleOpening::effective_cap_depth(master_tree.layout().tree_depth, regime.cap_depth);
    ModelVaultHeader vhdr;
    vhdr.prf_seed = eff_master_seed;
    vhdr.tier_id = tier.tier_id;
    vhdr.regime = regime.regime;
    vhdr.pow_bits = regime.pow_bits;
    vhdr.used_queries = 0ULL;
    vhdr.max_queries = max_replica_links;
    vhdr.cap_depth = cap_depth;
    vhdr.root = master_tree.root();
    vhdr.cap_nodes = master_tree.cap_layer(cap_depth);
    ModelVault(master_vault_dir).create(vhdr);

    SetupResult res;
    res.master_digest = master_cm.commitment_digest();
    res.master_cm = std::move(master_cm);
    res.proof = std::move(proof);
    return res;
}

}  // namespace

SetupResult prove_setup(const StaticModelBundle& model,
                        const TokenizerSpec& tok,
                        const std::string& master_vault_dir,
                        uint64_t max_replica_links,
                        const RegimeParams& regime,
                        const Seed256& master_prf_seed,
                        const Seed256& session_seed,
                        bool prefer_cuda) {
    return prove_setup_impl(nullptr, model, tok, master_vault_dir, max_replica_links,
                            regime, master_prf_seed, session_seed, prefer_cuda);
}

SetupResult prove_setup_consuming(StaticModelBundle&& model,
                                  const TokenizerSpec& tok,
                                  const std::string& master_vault_dir,
                                  uint64_t max_replica_links,
                                  const RegimeParams& regime,
                                  const Seed256& master_prf_seed,
                                  const Seed256& session_seed,
                                  bool prefer_cuda) {
    return prove_setup_impl(&model, model, tok, master_vault_dir, max_replica_links,
                            regime, master_prf_seed, session_seed, prefer_cuda);
}

Digest256 verify_setup(const PublicStaticCommitment& master_cm,
                       const TokenizerSpec& tok,
                       const SetupProof& proof,
                       const RegimeParams& regime) {
    master_cm.validate();
    if (master_cm.is_replica) {
        throw std::runtime_error("verify_setup: commitment must be sealed master C_{M,0} (is_replica == false)");
    }
    if (master_cm.regime != regime.regime || master_cm.pow_bits != regime.pow_bits) {
        throw std::runtime_error("verify_setup: master_cm regime/pow_bits mismatch with RegimeParams");
    }
    if (proof.pw_proofs.size() != NUM_SETUP_PW_GROUPS) {
        throw std::runtime_error("verify_setup: invalid pw_proofs count");
    }
    if (proof.structural_logup_proofs.size() != NUM_SETUP_STRUCTURAL_LOGUPS) {
        throw std::runtime_error("verify_setup: invalid structural_logup_proofs count");
    }

    const auto tier = TierConfig::get(master_cm.tier_id);
    check_tier_setup_bounds(tier);
    authenticate_tokenizer_spec(tok, tier);
    if (!ct_eq_32_sl(tok.tokenizer_digest, master_cm.tokenizer_digest)) {
        throw std::runtime_error("verify_setup: TokenizerSpec digest does not match master_cm.tokenizer_digest");
    }

    Transcript tr(DOMAIN_SETUP_TRANSCRIPT);
    master_cm.absorb_into(tr, "su/master_cm");

    VerifierPcsSession pcs(regime);
    const MasterTreeCommitment c0 = master_cm.to_master_tree_commitment(regime);
    const MasterTreeCommitment c1{build_setup_aux_layout(tier, regime), proof.aux_tree_root};
    const uint32_t t0 = pcs.register_tree(c0, &tr);
    const uint32_t t1 = pcs.register_tree(c1, &tr);
    ARCHZKP_CHECK(t0 == 0U && t1 == 1U);

    // Rule 1A: W[0, :, :] == 0 OpenPublic claim
    {
        const uint32_t l_d = log2_exact_u64(tier.D);
        const uint32_t l_r = log2_exact_u64(tier.R_cap);
        const auto alpha_wk = tr.squeeze_ext_vec("su/alpha_wk", l_d);
        const auto alpha_wc = tr.squeeze_ext_vec("su/alpha_wc", l_d);
        const std::vector<ExtField> zeros_r(l_r, ExtField::zero());
        const std::array<std::vector<ExtField>, 3> axes = {zeros_r, alpha_wk, alpha_wc};
        const auto pt_w0 = join_axis_points(axes);
        pcs.add_open_public_claim(0U, ST_W, pt_w0, ExtField::zero());
    }

    // Verify all 13 shape-batched Gruen ZeroChecks
    for (size_t g = 0; g < NUM_SETUP_PW_GROUPS; ++g) {
        const auto spec = make_pw_group_spec(g, tier, tok);
        const ExtField eta = (spec.num_rels > 1U)
                                 ? tr.squeeze_ext("su/pw_eta_" + std::to_string(g))
                                 : ExtField::one();
        const auto poly = make_pw_group_poly(g, tier, tok, eta);
        (void)verify_gruen_zerocheck(
            spec.stmt_id, ZeroCheckMode::POINTWISE,
            spec.full_shape, spec.priv_cols, spec.pub_cols, poly, proof.pw_proofs[g], pcs, tr);
    }

    // Verify batched T_u16 LogUp-GKR
    {
        auto [u16_queries, u16_table] = build_setup_u16_lookup(tier);
        verify_logup_gkr("su/lu_u16", u16_queries, u16_table, proof.u16_logup_proof, pcs, tr);
    }

    // Verify all 8 structural LogUp-GKR proofs
    {
        const auto struct_lus = build_setup_structural_logups(tier);
        for (size_t i = 0; i < NUM_SETUP_STRUCTURAL_LOGUPS; ++i) {
            verify_logup_gkr(
                struct_lus[i].stmt_id, struct_lus[i].queries, struct_lus[i].table,
                proof.structural_logup_proofs[i], pcs, tr);
        }
    }

    // Finalize and verify BAT-sigma + Recursive Code-Switch PCS proof
    pcs.finalize_and_verify(proof.pcs_proof, tr);
    return master_cm.commitment_digest();
}

// ============================================================================
// 4. ReplicaLinkProof Wire Format & Zero-Knowledge Link Prover / Verifier
// ============================================================================

size_t ReplicaLinkProof::exact_wire_bytes(const TierConfig& tier,
                                          uint64_t master_max_openings,
                                          uint64_t replica_max_openings,
                                          const RegimeParams& regime) {
    const std::array<JointMatrixLayout, 3> layouts = {
        build_static_master_layout(tier, master_max_openings, regime),
        build_static_master_layout(tier, replica_max_openings, regime),
        build_link_mask_layout(regime),
    };
    return 8ULL + 32ULL + BatSigmaPcsProof::exact_wire_bytes(layouts, regime);
}

void ReplicaLinkProof::serialize(BinaryWriter& w) const {
    w.write_fixed_magic(AZKP_LINK_MAGIC);
    write_digest(w, link_mask_root);
    pcs_proof.serialize(w);
}

ReplicaLinkProof ReplicaLinkProof::deserialize(BinaryReader& r,
                                               const TierConfig& tier,
                                               uint64_t master_max_openings,
                                               uint64_t replica_max_openings,
                                               const RegimeParams& regime) {
    r.expect_fixed_magic(AZKP_LINK_MAGIC);
    ReplicaLinkProof p;
    p.link_mask_root = read_digest(r);
    const std::array<JointMatrixLayout, 3> layouts = {
        build_static_master_layout(tier, master_max_openings, regime),
        build_static_master_layout(tier, replica_max_openings, regime),
        build_link_mask_layout(regime),
    };
    p.pcs_proof = BatSigmaPcsProof::deserialize(r, layouts, regime);
    return p;
}

void ReplicaLinkProof::save_to_file(const std::string& path) const {
    BinaryWriter w;
    serialize(w);
    w.save_to_file(path);
}

ReplicaLinkProof ReplicaLinkProof::load_from_file(const std::string& path,
                                                  const TierConfig& tier,
                                                  uint64_t master_max_openings,
                                                  uint64_t replica_max_openings,
                                                  const RegimeParams& regime) {
    const size_t expected_bytes = exact_wire_bytes(tier, master_max_openings, replica_max_openings, regime);
    const auto raw = BinaryReader::load_file_exact(path, expected_bytes);
    BinaryReader r(raw);
    auto p = deserialize(r, tier, master_max_openings, replica_max_openings, regime);
    if (!r.eof()) {
        throw std::runtime_error("Trailing bytes in ReplicaLinkProof file: " + path);
    }
    return p;
}

namespace {

ReplicaLinkResult prove_replica_link_impl(StaticModelBundle* mutable_model_opt,
                                          const StaticModelBundle& model,
                                          const PublicStaticCommitment& master_cm,
                                          const std::string& master_vault_dir,
                                          const std::string& replica_vault_dir,
                                          uint64_t replica_max_queries,
                                          const RegimeParams& regime,
                                          const Seed256& replica_prf_seed,
                                          const Seed256& session_seed,
                                          bool prefer_cuda) {
    master_cm.validate();
    if (master_cm.is_replica) {
        throw std::invalid_argument("prove_replica_link: source commitment must be sealed master C_{M,0}");
    }
    if (master_cm.max_openings < 2ULL) {
        throw QuotaExhaustedError("prove_replica_link: master_cm is permanently sealed (max_openings < 2)");
    }
    if (master_cm.tier_id != model.tier.tier_id) {
        throw std::invalid_argument("prove_replica_link: model tier_id does not match master_cm");
    }
    if (master_cm.regime != regime.regime || master_cm.pow_bits != regime.pow_bits) {
        throw std::invalid_argument("prove_replica_link: master_cm regime/pow_bits mismatch with RegimeParams");
    }
    if (master_cm.tokenizer_digest != model.tokenizer_digest) {
        throw std::invalid_argument("prove_replica_link: model tokenizer_digest does not match master_cm");
    }
    if (replica_max_queries == 0ULL || replica_max_queries == std::numeric_limits<uint64_t>::max()) {
        throw std::invalid_argument("prove_replica_link: replica_max_queries must be in [1, UINT64_MAX - 1]");
    }
    if (master_vault_dir.empty() || replica_vault_dir.empty()) {
        throw std::invalid_argument("prove_replica_link: vault directories must be non-empty");
    }

    const TierConfig tier = model.tier;

    // Validate replica static master layout BEFORE touching vaults or consuming any master quota
    // so overflowing replica_max_queries / b_tail / n_code never burns a master link!
    const uint64_t replica_max_openings = replica_max_queries + 1ULL;
    const auto rep_layout = build_static_master_layout(tier, replica_max_openings, regime);

    const ModelVault master_vault(master_vault_dir);
    const ModelVaultHeader master_hdr = master_vault.load();
    if (master_hdr.max_queries == std::numeric_limits<uint64_t>::max()) {
        throw std::runtime_error("prove_replica_link: master_vault max_queries overflow");
    }
    if (master_hdr.tier_id != master_cm.tier_id ||
        master_hdr.regime != master_cm.regime ||
        master_hdr.pow_bits != master_cm.pow_bits ||
        !ct_eq_32_sl(master_hdr.root, master_cm.static_master_root) ||
        master_cm.max_openings != master_hdr.max_queries + 1ULL) {
        throw std::runtime_error("prove_replica_link: master_vault does not match master_cm");
    }
    // Pre-flight quota check (fast-fail before heavy work; authoritative atomic consume happens right before proving)
    if (master_hdr.max_queries == 0ULL || master_hdr.used_queries >= master_hdr.max_queries) {
        throw QuotaExhaustedError("prove_replica_link: master_vault link quota exhausted (" +
                                  std::to_string(master_hdr.used_queries) + " / " +
                                  std::to_string(master_hdr.max_queries) + ")");
    }
    // H-2: Enforce fresh independent replica PRF seed BEFORE burning any master quota
    if (ct_eq_32_sl(replica_prf_seed, master_hdr.prf_seed)) {
        throw std::invalid_argument(
            "prove_replica_link: replica_prf_seed must differ from master prf_seed for independent re-blinding");
    }

    // M-1: Check replica_vault_dir distinctness & non-existence BEFORE burning any master quota
    const std::filesystem::path mpath(master_vault_dir);
    const std::filesystem::path rpath(replica_vault_dir);
    {
        if (rpath == mpath ||
            std::filesystem::weakly_canonical(rpath) == std::filesystem::weakly_canonical(mpath)) {
            throw std::invalid_argument("prove_replica_link: replica_vault_dir must differ from master_vault_dir");
        }
        if (std::filesystem::exists(rpath) && std::filesystem::exists(mpath)) {
            std::error_code ec;
            if (std::filesystem::equivalent(rpath, mpath, ec) && !ec) {
                throw std::invalid_argument(
                    "prove_replica_link: replica_vault_dir refers to same directory as master_vault_dir");
            }
        }
        if (vault_files_exist_sl(rpath)) {
            throw std::runtime_error("prove_replica_link: replica vault already exists at " + replica_vault_dir);
        }
    }

    // M-1: Reconstruct sealed master tree & verify exact Merkle root match BEFORE burning any master quota.
    // On matching (m_rows, k_data, k_msg, rate_inv) layouts, speculatively fuse master_tree + replica_tree
    // commit over the single packed_master buffer (1 PCIe upload instead of 2 on 8B Link!) using
    // tentative_link_index = master_hdr.used_queries, and re-commit ONLY replica_tree if a concurrent
    // writer advanced master_link_index before consume_query_quota().
    const auto master_layout_req = build_static_master_layout(tier, master_cm.max_openings, regime);
    AlignedFpBuffer packed_master = pack_static_master_buffer(model, master_layout_req);
    if (mutable_model_opt != nullptr) {
        // Immediately release 24 GiB W_packed (8B) & metadata right after unpacking master_tree;
        // replica_tree shares master_tree's AlignedFpBuffer (and HBM3 gpu_data_ when resident)!
        const size_t w_bytes = mutable_model_opt->w_packed_bytes();
        mutable_model_opt->release_w_packed();
        *mutable_model_opt = StaticModelBundle{};
        if (w_bytes >= (1ULL << 24)) {
            trim_host_heap();
        }
    }

    const Seed256 os_entropy = generate_csprng_seed();
    const auto derive_eff_replica_seed = [&](uint64_t link_idx) -> Seed256 {
        static constexpr std::string_view kRepHedgeTag = "AZKP_REPLICA_SEED_HEDGE_V2";
        BinaryWriter hw;
        hw.reserve(kRepHedgeTag.size() + 32ULL + 32ULL + 32ULL + 8ULL + 8ULL);
        hw.write_bytes(std::span<const uint8_t>(
            reinterpret_cast<const uint8_t*>(kRepHedgeTag.data()), kRepHedgeTag.size()));
        hw.write_bytes(os_entropy);
        hw.write_bytes(master_hdr.prf_seed);
        hw.write_bytes(master_cm.static_master_root);
        hw.write_u64_le(link_idx);
        hw.write_u64_le(replica_max_queries);
        return blake3_256_keyed(replica_prf_seed, hw.data());
    };

    const uint64_t tentative_link_index = master_hdr.used_queries;
    const Seed256 tentative_replica_seed = derive_eff_replica_seed(tentative_link_index);
    const bool can_dual_commit =
        !master_layout_req.is_ext && !rep_layout.is_ext &&
        !master_layout_req.has_periodic_mask && !rep_layout.has_periodic_mask &&
        master_layout_req.m_rows == rep_layout.m_rows &&
        master_layout_req.k_data == rep_layout.k_data &&
        master_layout_req.k_msg == rep_layout.k_msg &&
        master_layout_req.rate_inv == rep_layout.rate_inv &&
        master_layout_req.n_code == rep_layout.n_code &&
        !ct_eq_32_sl(tentative_replica_seed, master_hdr.prf_seed);

    JointMasterTree master_tree;
    JointMasterTree replica_tree;
    bool has_speculative_replica = false;
    if (can_dual_commit) {
        auto pair_trees = JointMasterTree::commit_fp_dual_pair(
            master_layout_req, master_hdr.prf_seed,
            rep_layout, tentative_replica_seed,
            std::move(packed_master), prefer_cuda);
        master_tree = std::move(pair_trees.first);
        replica_tree = std::move(pair_trees.second);
        has_speculative_replica = true;
    } else {
        master_tree = JointMasterTree::commit_fp_owned(
            master_layout_req, master_hdr.prf_seed, std::move(packed_master), prefer_cuda);
    }

    if (!ct_eq_32_sl(master_tree.root(), master_cm.static_master_root)) {
        throw std::runtime_error(
            "prove_replica_link: reconstructed master tree root does not match sealed master C_{M,0} root "
            "(model bundle mismatch or regime/q_pcs mismatch, e.g. missing or extra --fast-test)");
    }
    if (master_tree.static_ood_evals() != master_cm.static_ood_evals) {
        throw std::runtime_error(
            "prove_replica_link: reconstructed master tree static_ood_evals mismatch with master_cm");
    }

    // Exclusively reserve replica_vault_dir via a dedicated .vault_init.lock (separate from .vault.lock
    // so ModelVault::create never self-deadlocks on Win32 LockFileEx) BEFORE consuming master quota!
    ensure_vault_dir_0700_sl(replica_vault_dir);
    {
        std::error_code ec;
        if (std::filesystem::equivalent(rpath, mpath, ec) && !ec) {
            throw std::invalid_argument(
                "prove_replica_link: replica_vault_dir refers to same directory as master_vault_dir");
        }
    }
    ScopedVaultInitLock replica_init_lock((rpath / ".vault_init.lock").string());
    if (vault_files_exist_sl(rpath)) {
        throw std::runtime_error("prove_replica_link: replica vault already exists (under init lock) at " +
                                 replica_vault_dir);
    }

    // Atomically reserve 1 master link quota slot BEFORE finalizing hedged replica seed so every linked replica
    // gets a strictly unique master_link_index and can NEVER collide on C_{M,j} even if replica_prf_seed repeats!
    const uint64_t master_link_index = master_vault.consume_query_quota();
    const Seed256 eff_replica_seed =
        (master_link_index == tentative_link_index)
            ? tentative_replica_seed
            : derive_eff_replica_seed(master_link_index);
    if (ct_eq_32_sl(eff_replica_seed, master_hdr.prf_seed)) {
        throw std::runtime_error(
            "prove_replica_link: hedged eff_replica_seed collided with master prf_seed");
    }

    // Commit fresh re-blinded replica C_{M,j} with max_openings = replica_max_queries + 1
    // (1 link opening + replica_max_queries online inferences) by sharing master_tree's THP-aligned
    // AlignedFpBuffer (and HBM3 gpu_data_ when resident) — 0 B duplicate host RSS & 0 B extra H2D!
    const auto& master_layout = master_tree.layout();
    const auto master_data = master_tree.data_fp();
    const size_t rep_total_elems = static_cast<size_t>(rep_layout.m_rows) * static_cast<size_t>(rep_layout.k_data);
    ARCHZKP_CHECK(master_layout.m_rows == rep_layout.m_rows &&
                  master_layout.k_data == rep_layout.k_data &&
                  master_layout.tables.size() == NUM_STATIC_TABLES &&
                  rep_layout.tables.size() == NUM_STATIC_TABLES &&
                  master_data.size() == rep_total_elems);
    for (size_t ti = 0; ti < NUM_STATIC_TABLES; ++ti) {
        ARCHZKP_CHECK(master_layout.tables[ti].row_start == rep_layout.tables[ti].row_start &&
                      master_layout.tables[ti].col_start == rep_layout.tables[ti].col_start &&
                      master_layout.tables[ti].num_elems == rep_layout.tables[ti].num_elems);
    }
    if (!has_speculative_replica || master_link_index != tentative_link_index) {
        // Release any stale speculative replica Merkle heap before allocating the fresh one.
        replica_tree = JointMasterTree{};
        replica_tree =
            (master_tree.data_fp_shared() != nullptr)
                ? JointMasterTree::commit_fp_shared(
                      rep_layout, eff_replica_seed, master_tree.data_fp_shared(),
                      master_tree.gpu_data_shared(), prefer_cuda)
                : [&]() {
                      AlignedFpBuffer rep_buf(rep_total_elems, /*zero_init_parallel=*/false);
                      copy_fp_parallel(rep_buf.data(), master_data.data(), rep_total_elems);
                      return JointMasterTree::commit_fp_owned(rep_layout, eff_replica_seed, std::move(rep_buf), prefer_cuda);
                  }();
    }
    if (ct_eq_32_sl(replica_tree.root(), master_cm.static_master_root)) {
        throw std::runtime_error(
            "prove_replica_link: replica static_master_root must differ from sealed master C_{M,0} root");
    }

    const Digest256 master_digest = master_cm.commitment_digest();
    PublicStaticCommitment replica_cm;
    replica_cm.protocol_version = PROTOCOL_VERSION;
    replica_cm.tier_id = tier.tier_id;
    replica_cm.regime = regime.regime;
    replica_cm.pow_bits = regime.pow_bits;
    replica_cm.is_replica = true;
    replica_cm.max_openings = replica_max_openings;
    replica_cm.tokenizer_digest = master_cm.tokenizer_digest;
    replica_cm.static_master_root = replica_tree.root();
    replica_cm.linked_master_digest = master_digest;
    replica_cm.static_ood_evals = replica_tree.static_ood_evals();
    replica_cm.validate();

    // Hedge link session_seed against (eff_replica_seed, replica_root, master_link_index)
    Seed256 eff_link_session_seed{};
    {
        static constexpr std::string_view kLinkSessTag = "AZKP_LINK_SESS_HEDGE_V2";
        BinaryWriter hw;
        hw.reserve(kLinkSessTag.size() + 32ULL + 32ULL + 8ULL);
        hw.write_bytes(std::span<const uint8_t>(
            reinterpret_cast<const uint8_t*>(kLinkSessTag.data()), kLinkSessTag.size()));
        hw.write_bytes(eff_replica_seed);
        hw.write_bytes(replica_cm.static_master_root);
        hw.write_u64_le(master_link_index);
        eff_link_session_seed = blake3_256_keyed(session_seed, hw.data());
    }

    // Commit tiny periodic-mask carrier tree (Tree 2) so all Row-Merge sums & Sum-Checks are 100% zero-knowledge!
    const auto mask_layout = build_link_mask_layout(regime);
    const std::array<Fp, 1> zero_anchor = {Fp::zero()};
    const std::array<std::span<const Fp>, 1> mask_spans = {zero_anchor};
    const JointMasterTree link_mask_tree = JointMasterTree::commit_fp(
        mask_layout, derive_sub_seed(eff_link_session_seed, "AZKP_LINK_MASK_TREE"), mask_spans, prefer_cuda);

    Transcript tr(DOMAIN_LINK_TRANSCRIPT);
    master_cm.absorb_into(tr, "link/master_cm");
    replica_cm.absorb_into(tr, "link/replica_cm");

    ProverPcsSession pcs(regime, derive_sub_seed(eff_link_session_seed, "AZKP_LINK_PCS"), prefer_cuda);
    const uint32_t t0 = pcs.register_tree(&master_tree, &tr);
    const uint32_t t1 = pcs.register_tree(&replica_tree, &tr);
    const uint32_t t2 = pcs.register_tree(&link_mask_tree, &tr);
    ARCHZKP_CHECK(t0 == 0U && t1 == 1U && t2 == 2U);

    // Prove eval(master_tree, t, r_t) - eval(replica_tree, t, r_t) == 0 for ALL 44 static tables t in [0..43]
    for (uint32_t tbl = 0; tbl < NUM_STATIC_TABLES; ++tbl) {
        const auto r_t = tr.squeeze_ext_vec("link/r_" + std::to_string(tbl), master_layout.tables[tbl].log2_elems);
        LinearForm eq_claim;
        eq_claim.add_table_eval(0U, tbl, r_t, ExtField::one());
        eq_claim.add_table_eval(1U, tbl, r_t, -ExtField::one());
        pcs.add_claim(std::move(eq_claim));
    }

    ReplicaLinkProof proof;
    proof.link_mask_root = link_mask_tree.root();
    proof.pcs_proof = pcs.finalize_and_prove(tr);

    // Persist fresh replica ModelVault with max_queries = replica_max_queries and hedged eff_replica_seed
    const uint32_t cap_depth = CapMerkleOpening::effective_cap_depth(replica_tree.layout().tree_depth, regime.cap_depth);
    ModelVaultHeader rvhdr;
    rvhdr.prf_seed = eff_replica_seed;
    rvhdr.tier_id = tier.tier_id;
    rvhdr.regime = regime.regime;
    rvhdr.pow_bits = regime.pow_bits;
    rvhdr.used_queries = 0ULL;
    rvhdr.max_queries = replica_max_queries;
    rvhdr.cap_depth = cap_depth;
    rvhdr.root = replica_tree.root();
    rvhdr.cap_nodes = replica_tree.cap_layer(cap_depth);
    ModelVault(replica_vault_dir).create(rvhdr);

    ReplicaLinkResult res;
    res.replica_digest = replica_cm.commitment_digest();
    res.replica_cm = std::move(replica_cm);
    res.proof = std::move(proof);
    res.master_link_index = master_link_index;
    return res;
}

}  // namespace

ReplicaLinkResult prove_replica_link(const StaticModelBundle& model,
                                     const PublicStaticCommitment& master_cm,
                                     const std::string& master_vault_dir,
                                     const std::string& replica_vault_dir,
                                     uint64_t replica_max_queries,
                                     const RegimeParams& regime,
                                     const Seed256& replica_prf_seed,
                                     const Seed256& session_seed,
                                     bool prefer_cuda) {
    return prove_replica_link_impl(nullptr, model, master_cm, master_vault_dir, replica_vault_dir,
                                   replica_max_queries, regime, replica_prf_seed, session_seed, prefer_cuda);
}

ReplicaLinkResult prove_replica_link_consuming(StaticModelBundle&& model,
                                               const PublicStaticCommitment& master_cm,
                                               const std::string& master_vault_dir,
                                               const std::string& replica_vault_dir,
                                               uint64_t replica_max_queries,
                                               const RegimeParams& regime,
                                               const Seed256& replica_prf_seed,
                                               const Seed256& session_seed,
                                               bool prefer_cuda) {
    return prove_replica_link_impl(&model, model, master_cm, master_vault_dir, replica_vault_dir,
                                   replica_max_queries, regime, replica_prf_seed, session_seed, prefer_cuda);
}

Digest256 verify_replica_link(const Digest256& verified_master_digest,
                              const PublicStaticCommitment& master_cm,
                              const PublicStaticCommitment& replica_cm,
                              const ReplicaLinkProof& proof,
                              const RegimeParams& regime) {
    master_cm.validate();
    replica_cm.validate();
    if (master_cm.is_replica) {
        throw std::runtime_error("verify_replica_link: master_cm must have is_replica == false");
    }
    if (!replica_cm.is_replica) {
        throw std::runtime_error("verify_replica_link: replica_cm must have is_replica == true");
    }
    const Digest256 actual_master_digest = master_cm.commitment_digest();
    if (!ct_eq_32_sl(actual_master_digest, verified_master_digest)) {
        throw std::runtime_error("verify_replica_link: master_cm digest does not match verified_master_digest");
    }
    if (!ct_eq_32_sl(replica_cm.linked_master_digest, verified_master_digest)) {
        throw std::runtime_error("verify_replica_link: replica_cm.linked_master_digest mismatch");
    }
    if (replica_cm.tier_id != master_cm.tier_id) {
        throw std::runtime_error("verify_replica_link: tier_id mismatch between master_cm and replica_cm");
    }
    if (!ct_eq_32_sl(replica_cm.tokenizer_digest, master_cm.tokenizer_digest)) {
        throw std::runtime_error("verify_replica_link: tokenizer_digest mismatch between master_cm and replica_cm");
    }
    if (master_cm.regime != regime.regime || replica_cm.regime != regime.regime ||
        master_cm.pow_bits != regime.pow_bits || replica_cm.pow_bits != regime.pow_bits) {
        throw std::runtime_error("verify_replica_link: regime/pow_bits mismatch with RegimeParams");
    }
    if (master_cm.max_openings < 2ULL) {
        throw std::runtime_error("verify_replica_link: master_cm is permanently sealed (max_openings < 2)");
    }
    if (replica_cm.max_openings < 2ULL) {
        throw std::runtime_error("verify_replica_link: replica_cm.max_openings must be >= 2");
    }
    if (ct_eq_32_sl(replica_cm.static_master_root, master_cm.static_master_root)) {
        throw std::runtime_error(
            "verify_replica_link: self-link rejected (replica static_master_root equals master static_master_root)");
    }

    const auto tier = TierConfig::get(master_cm.tier_id);
    check_tier_setup_bounds(tier);

    Transcript tr(DOMAIN_LINK_TRANSCRIPT);
    master_cm.absorb_into(tr, "link/master_cm");
    replica_cm.absorb_into(tr, "link/replica_cm");

    VerifierPcsSession pcs(regime);
    const MasterTreeCommitment c0 = master_cm.to_master_tree_commitment(regime);
    const MasterTreeCommitment c1 = replica_cm.to_master_tree_commitment(regime);
    const MasterTreeCommitment c2{build_link_mask_layout(regime), proof.link_mask_root};
    const uint32_t t0 = pcs.register_tree(c0, &tr);
    const uint32_t t1 = pcs.register_tree(c1, &tr);
    const uint32_t t2 = pcs.register_tree(c2, &tr);
    ARCHZKP_CHECK(t0 == 0U && t1 == 1U && t2 == 2U);

    ARCHZKP_CHECK(c0.layout.tables.size() == NUM_STATIC_TABLES);
    for (uint32_t tbl = 0; tbl < NUM_STATIC_TABLES; ++tbl) {
        const auto r_t = tr.squeeze_ext_vec("link/r_" + std::to_string(tbl), c0.layout.tables[tbl].log2_elems);
        LinearForm eq_claim;
        eq_claim.add_table_eval(0U, tbl, r_t, ExtField::one());
        eq_claim.add_table_eval(1U, tbl, r_t, -ExtField::one());
        pcs.add_claim(std::move(eq_claim));
    }

    pcs.finalize_and_verify(proof.pcs_proof, tr);
    return replica_cm.commitment_digest();
}

}  // namespace archzkp
