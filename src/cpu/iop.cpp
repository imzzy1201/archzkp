#include "archzkp/iop/iop.hpp"

#include <algorithm>
#include <atomic>
#include <bit>
#include <charconv>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>

#if defined(_OPENMP)
#include <omp.h>
#endif

#if defined(__AVX512F__)
#include <immintrin.h>
#endif

namespace archzkp {

#if defined(ARCHZKP_CUDA_ENABLED)
namespace cuda {
bool cuda_compact_fp_row_dots(const CompactFpRowSource& source, size_t offset, size_t row_stride,
                              std::span<const ExtField> weights, std::span<ExtField> row_dots);
uint64_t cuda_iop_effective_free_vram_bytes_with_reclaim(size_t reclaimable_bytes) noexcept;
uint64_t cuda_logup_gkr_estimate_compacted_vram_bytes(const GpuLogUpSegmentSource& src, uint32_t rebuilt,
                                                      std::span<const Fp> compacted) noexcept;
}
#endif

namespace {

struct StackLabel {
    char buf[128];
    size_t len = 0;

    void clear() noexcept { len = 0; }

    void append(std::string_view sv) noexcept {
        const size_t n = std::min(sv.size(), sizeof(buf) - len);
        if (n > 0) {
            std::memcpy(buf + len, sv.data(), n);
            len += n;
        }
    }

    void append_u64(uint64_t v) noexcept {
        auto [ptr, ec] = std::to_chars(buf + len, buf + sizeof(buf), v);
        if (ec == std::errc{}) {
            len = static_cast<size_t>(ptr - buf);
        }
    }

    std::string_view view() const noexcept { return std::string_view(buf, len); }
};

inline ExtField squeeze_ext_nonzero(Transcript& tr, std::string_view label) {
    const ExtField first = tr.squeeze_ext(label);
    if (!first.is_zero()) {
        return first;
    }
    for (uint64_t attempt = 1;; ++attempt) {
        if (label.size() <= 96ULL) {
            StackLabel sl;
            sl.append(label);
            sl.append("#");
            sl.append_u64(attempt);
            const ExtField e = tr.squeeze_ext(sl.view());
            if (!e.is_zero()) return e;
        } else {
            std::string lbl(label);
            lbl += "#";
            lbl += std::to_string(attempt);
            const ExtField e = tr.squeeze_ext(lbl);
            if (!e.is_zero()) return e;
        }
    }
}

inline uint64_t product_shape(std::span<const uint32_t> shape) {
    uint64_t prod = 1ULL;
    for (uint32_t d : shape) {
        if (d == 0U || !is_pow2_u64(d)) {
            throw std::invalid_argument("Shape dimension must be a power of 2");
        }
        if (prod > (1ULL << 56) / static_cast<uint64_t>(d)) {
            throw std::invalid_argument("Shape product exceeds 2^56 limit");
        }
        prod *= static_cast<uint64_t>(d);
    }
    return prod;
}

inline std::vector<uint32_t> gkr_layer_shape(uint32_t k) {
    ARCHZKP_CHECK(k <= 56U);
    if (k <= 30U) {
        return {1U << k};
    }
    if (k <= 46U) {
        return {1U << 23U, 1U << (k - 23U)};
    }
    return {1U << 20U, 1U << 20U, 1U << (k - 40U)};
}

inline bool spans_equal_u32(std::span<const uint32_t> a, std::span<const uint32_t> b) noexcept {
    return a.size() == b.size() && std::equal(a.begin(), a.end(), b.begin());
}

inline void validate_col_shape_against_stmt(std::span<const uint32_t> stmt_shape,
                                            std::span<const uint32_t> col_shape,
                                            std::span<const uint32_t> kept_axes,
                                            bool allow_const_1 = false) {
    (void)product_shape(col_shape);
    for (size_t i = 0; i < kept_axes.size(); ++i) {
        ARCHZKP_CHECK(kept_axes[i] < col_shape.size());
        if (i > 0U) {
            ARCHZKP_CHECK(kept_axes[i - 1U] < kept_axes[i]);
        }
    }
    if (allow_const_1 && kept_axes.empty() &&
        (col_shape.empty() || (col_shape.size() == 1U && col_shape[0] == 1U))) {
        return;
    }
    ARCHZKP_CHECK(spans_equal_u32(col_shape, stmt_shape));
}

inline void validate_priv_col_against_stmt(std::span<const uint32_t> stmt_shape,
                                           const PcsColRef& col) {
    ARCHZKP_CHECK(!col.is_single_elem || col.kept_axes.empty());
    validate_col_shape_against_stmt(stmt_shape, col.full_shape, col.kept_axes, false);
}

inline void validate_pub_col_against_stmt(std::span<const uint32_t> stmt_shape,
                                          const PublicCol& col) {
    ARCHZKP_CHECK(col.kind != PublicColKind::UNINITIALIZED);
    const bool is_const =
        (col.kind == PublicColKind::CONST_FP || col.kind == PublicColKind::CONST_EXT);
    if (is_const) {
        ARCHZKP_CHECK(col.kept_axes.empty());
    }
    validate_col_shape_against_stmt(stmt_shape, col.full_shape, col.kept_axes, is_const);
    switch (col.kind) {
        case PublicColKind::CONST_FP:
        case PublicColKind::CONST_EXT:
        case PublicColKind::PHYSICAL_INDEX:
        case PublicColKind::FIRST_ROW:
            break;
        case PublicColKind::EQ_POINT:
        case PublicColKind::SCALED_EQ_POINT:
            ARCHZKP_CHECK(col.target_point.size() == log2_exact_u64(col.sub_size()));
            break;
        case PublicColKind::SCALED_EQ_POINT_MSB_PAIR:
            ARCHZKP_CHECK(!col.full_shape.empty() && col.full_shape[0] == 2U);
            ARCHZKP_CHECK(col.kept_axes.size() == col.full_shape.size() - 1U);
            for (size_t i = 0; i < col.kept_axes.size(); ++i) {
                ARCHZKP_CHECK(col.kept_axes[i] == static_cast<uint32_t>(i + 1U));
            }
            ARCHZKP_CHECK(col.target_point.size() == log2_exact_u64(col.sub_size()));
            break;
        case PublicColKind::CAUSAL_GE:
            ARCHZKP_CHECK((log2_exact_u64(col.sub_size()) % 2U) == 0U);
            break;
        case PublicColKind::LUT_U16:
            ARCHZKP_CHECK(col.sub_size() == T_U16_SIZE);
            break;
        case PublicColKind::LUT_FN_VAL:
            ARCHZKP_CHECK(col.sub_size() == T_FN_TOTAL_SIZE);
            break;
        case PublicColKind::LUT_NORM_DIM:
        case PublicColKind::LUT_NORM_SCALE:
            ARCHZKP_CHECK(col.sub_size() == T_NORM_SCALE_MAX_DIM);
            break;
        case PublicColKind::EXPLICIT_FP:
            ARCHZKP_CHECK(col.explicit_fp_data.size() == col.sub_size());
            break;
        default:
            throw std::invalid_argument("Unsupported PublicColKind");
    }
}

void validate_zerocheck_inputs(ZeroCheckMode mode,
                               std::span<const uint32_t> full_shape,
                               std::span<const PcsColRef> priv_cols,
                               std::span<const PublicCol> pub_cols,
                               const PointwisePolyCallback& poly,
                               const LinearForm* start_form_opt,
                               std::span<const ExtField> tau_given,
                               uint32_t& ell_out) {
    ARCHZKP_CHECK(mode == ZeroCheckMode::POINTWISE ||
                  mode == ZeroCheckMode::SUM ||
                  mode == ZeroCheckMode::EQ_EVAL);
    ARCHZKP_CHECK(poly.degree >= 1U && poly.degree <= 3U);
    ARCHZKP_CHECK(poly.priv_degree <= 3U);
    ARCHZKP_CHECK(priv_cols.size() <= 1024U);
    if (!priv_cols.empty()) {
        ARCHZKP_CHECK(poly.priv_degree >= 1U);
    }
    ARCHZKP_CHECK(static_cast<bool>(poly.eval_ext));

    const uint64_t dom_sz = product_shape(full_shape);
    const uint32_t ell = log2_exact_u64(dom_sz);
    if (mode == ZeroCheckMode::POINTWISE) {
        ARCHZKP_CHECK(start_form_opt == nullptr && tau_given.empty());
    } else if (mode == ZeroCheckMode::SUM) {
        ARCHZKP_CHECK(tau_given.empty());
    } else {
        ARCHZKP_CHECK(tau_given.size() == ell);
    }

    for (const auto& c : priv_cols) {
        validate_priv_col_against_stmt(full_shape, c);
    }
    for (const auto& b : pub_cols) {
        validate_pub_col_against_stmt(full_shape, b);
    }
    ell_out = ell;
}

// Compact bit extraction: given `x` and `mask`, pack the bits of `x` at positions where `mask` is 1.
inline uint64_t compact_bits(uint64_t x, uint64_t mask) noexcept {
    uint64_t res = 0ULL;
    uint32_t out_bit = 0U;
    while (mask != 0ULL) {
        const uint32_t bit = static_cast<uint32_t>(std::countr_zero(mask));
        res |= ((x >> bit) & 1ULL) << out_bit;
        ++out_bit;
        mask &= (mask - 1ULL);
    }
    return res;
}

// Inverse of compact_bits: scatter bits of `val` into positions where `mask` is 1.
inline uint64_t scatter_bits(uint64_t val, uint64_t mask) noexcept {
    uint64_t res = 0ULL;
    uint32_t in_bit = 0U;
    while (mask != 0ULL) {
        const uint32_t bit = static_cast<uint32_t>(std::countr_zero(mask));
        res |= ((val >> in_bit) & 1ULL) << bit;
        ++in_bit;
        mask &= (mask - 1ULL);
    }
    return res;
}

CompactFpRange table_range_fp(const JointMasterTree& tree, uint32_t table_id) {
    const auto& lay = tree.layout();
    ARCHZKP_CHECK(!lay.is_ext && table_id < lay.tables.size());
    const auto& tb = lay.tables[table_id];
    const size_t offset = static_cast<size_t>(tb.row_start * lay.k_data + tb.col_start);
    return {tree.compact_source(), offset, static_cast<size_t>(tb.num_elems)};
}

std::span<const Fp> table_span_fp(const JointMasterTree& tree, uint32_t table_id) {
    const auto range = table_range_fp(tree, table_id);
    return tree.try_dense_fp_range(range.elem_offset, range.elem_count);
}

void read_padded_compact_fp(const CompactFpRange& range, std::span<Fp> out) {
    ARCHZKP_CHECK(range.source != nullptr && range.elem_count <= out.size());
    std::fill(out.begin(), out.end(), Fp::zero());
    if (range.row_stride == 0ULL) {
        range.source->read_fp(range.elem_offset, out.first(range.elem_count));
        return;
    }
    ARCHZKP_CHECK(range.row_elems > 0 && range.row_elems <= range.row_stride &&
                  range.elem_count % range.row_elems == 0);
    const size_t rows = range.elem_count / range.row_elems;
    ARCHZKP_CHECK(rows <= out.size() / range.row_stride);
    for (size_t r = 0; r < rows; ++r) {
        range.source->read_fp(range.elem_offset + r * range.row_elems,
                              out.subspan(r * range.row_stride, range.row_elems));
    }
}

#if defined(ARCHZKP_CUDA_ENABLED)
CompactFpRange col_compact_range(const PcsColRef& ref, uint32_t sub_bits,
                                 const ProverPcsSession& pcs, const JaggedTreeClaimSink* sink) {
    if (sink != nullptr && ref.tree_idx == sink->tree_idx) return sink->compact_slice_fp(ref.table_id, sub_bits);
    return table_range_fp(pcs.tree(ref.tree_idx), ref.table_id);
}
#endif

std::span<const Fp> lookup_private_fp(const PcsColRef& ref, uint32_t sub_bits,
                                     const ProverPcsSession& pcs, const JaggedTreeClaimSink* sink,
                                     std::vector<Fp>& owned) {
    if (sink != nullptr && ref.tree_idx == sink->tree_idx) {
        const auto raw = sink->raw_slice_fp(ref.table_id);
        const auto& entry = sink->logical_tables[ref.table_id];
        const size_t stride = entry.num_rows_2d > 0 ? size_t(1) << entry.log2_col_2d : 0;
        if (!raw.empty() && (sub_bits != entry.log2_domain_2d || stride == entry.row_len_2d)) return raw;
        owned = sink->materialize_padded_fp(ref.table_id, sub_bits);
    } else {
        const auto& tree = pcs.tree(ref.tree_idx);
        const auto raw = table_span_fp(tree, ref.table_id);
        if (!raw.empty()) return raw;
        owned.resize(size_t(1) << sub_bits);
        tree.read_table_fp_range(ref.table_id, 0, owned);
    }
    return owned;
}

inline std::span<const ExtField> table_span_ext(const JointMasterTree& tree, uint32_t table_id) {
    const auto& lay = tree.layout();
    ARCHZKP_CHECK(lay.is_ext && table_id < lay.tables.size());
    const auto& tb = lay.tables[table_id];
    const size_t offset = static_cast<size_t>(tb.row_start * lay.k_data + tb.col_start);
    return tree.data_ext().subspan(offset, static_cast<size_t>(tb.num_elems));
}

#if defined(ARCHZKP_CUDA_ENABLED)
// Deterministic high-entropy pseudo-random ExtField generator for Schwartz-Zippel RPN verification.
inline uint64_t sz_splitmix64(uint64_t& state) noexcept {
    uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

inline ExtField sz_rand_ext(uint64_t& state) noexcept {
    const Fp c0(sz_splitmix64(state));
    const Fp c1(sz_splitmix64(state));
    const Fp c2(sz_splitmix64(state));
    return ExtField(c0, c1, c2);
}

inline bool verify_gpu_prog_matches_callback(std::span<const GpuPolyInst> prog,
                                             const PointwisePolyCallback& poly,
                                             size_t n_priv,
                                             size_t n_pub,
                                             int num_trials) {
    if (!validate_gpu_poly_prog(prog, n_priv, n_pub)) return false;
    uint64_t rng = 0x51A7F00D12345678ULL ^ (static_cast<uint64_t>(n_priv) * 0x100000001B3ULL) ^
                   (static_cast<uint64_t>(n_pub) * 0x9E3779B97F4A7C15ULL) ^ static_cast<uint64_t>(poly.degree);
    std::vector<ExtField> pv(n_priv), bv(n_pub);
    for (int t = 0; t < num_trials; ++t) {
        for (size_t i = 0; i < n_priv; ++i) pv[i] = sz_rand_ext(rng);
        for (size_t i = 0; i < n_pub; ++i) bv[i] = sz_rand_ext(rng);
        const ExtField expected = poly.eval_ext(pv.data(), bv.data());
        const ExtField got = eval_gpu_poly_prog_ext(prog, pv.data(), bv.data());
        if (expected != got) return false;
    }
    return true;
}

inline void emit_load_var(GpuPolyBuilder& b, size_t idx, size_t n_priv) {
    if (idx < n_priv) {
        b.load_priv(static_cast<uint32_t>(idx));
    } else {
        b.load_pub(static_cast<uint32_t>(idx - n_priv));
    }
}

inline void emit_scale_coeff(GpuPolyBuilder& b, const ExtField& c) {
    if (c == ExtField::one()) return;
    if (c == -ExtField::one()) {
        b.neg();
        return;
    }
    if (c.c1.v == 0ULL && c.c2.v == 0ULL) {
        b.scale_fp(c.c0);
    } else {
        b.const_ext(c).mul();
    }
}

inline void emit_add_term_with_coeff(GpuPolyBuilder& b, const ExtField& c, bool& has_acc) {
    if (!has_acc) {
        emit_scale_coeff(b, c);
        has_acc = true;
        return;
    }
    if (c == ExtField::one()) {
        b.add();
    } else if (c == -ExtField::one()) {
        b.sub();
    } else {
        emit_scale_coeff(b, c);
        b.add();
    }
}

// Safely auto-detect compact GPU RPN bytecode for callers that did not populate poly.gpu_prog.
// Every candidate is verified against poly.eval_ext on 4 independent high-entropy ExtField points
// (Schwartz-Zippel false-positive probability <= (3 / P^3)^4 < 2^-760 for degree <= 3).
std::vector<GpuPolyInst> try_build_auto_gpu_prog(const PointwisePolyCallback& poly,
                                                 size_t n_priv,
                                                 size_t n_pub) {
    const size_t total_vars = n_priv + n_pub;
    if (total_vars == 0 || total_vars > 64) return {};

    auto check_candidate = [&](std::vector<GpuPolyInst> cand) -> std::vector<GpuPolyInst> {
        if (!cand.empty() && verify_gpu_prog_matches_callback(cand, poly, n_priv, n_pub, 4)) {
            return cand;
        }
        return {};
    };

    // 1. General Degree-1 affine extractor: F(x) = c0 + sum_i a_i * x_i
    if (poly.degree == 1U) {
        std::vector<ExtField> pv(n_priv, ExtField::zero());
        std::vector<ExtField> bv(n_pub, ExtField::zero());
        const ExtField c0 = poly.eval_ext(pv.data(), bv.data());

        GpuPolyBuilder b;
        bool has_acc = false;
        if (!c0.is_zero()) {
            if (c0.c1.v == 0ULL && c0.c2.v == 0ULL) b.const_fp(c0.c0);
            else b.const_ext(c0);
            has_acc = true;
        }
        for (size_t i = 0; i < total_vars; ++i) {
            if (i < n_priv) pv[i] = ExtField::one();
            else bv[i - n_priv] = ExtField::one();
            const ExtField ai = poly.eval_ext(pv.data(), bv.data()) - c0;
            if (i < n_priv) pv[i] = ExtField::zero();
            else bv[i - n_priv] = ExtField::zero();
            if (!ai.is_zero()) {
                emit_load_var(b, i, n_priv);
                emit_add_term_with_coeff(b, ai, has_acc);
            }
        }
        if (!has_acc) b.const_fp(Fp::zero());
        if (auto ok = check_candidate(std::move(b).build()); !ok.empty()) return ok;
    }

    // 2. General Degree-2 quadratic extractor for <= 12 total variables
    if (poly.degree == 2U && total_vars <= 12U) {
        static const Fp kInv2 = Fp::from_raw_unchecked(2ULL).inv();
        const ExtField two(Fp::from_raw_unchecked(2ULL));
        std::vector<ExtField> pv(n_priv, ExtField::zero());
        std::vector<ExtField> bv(n_pub, ExtField::zero());
        auto set_v = [&](size_t idx, ExtField val) {
            if (idx < n_priv) pv[idx] = val;
            else bv[idx - n_priv] = val;
        };

        const ExtField c0 = poly.eval_ext(pv.data(), bv.data());
        std::vector<ExtField> f1(total_vars);
        std::vector<ExtField> lin(total_vars);
        std::vector<ExtField> sq(total_vars);
        for (size_t i = 0; i < total_vars; ++i) {
            set_v(i, ExtField::one());
            f1[i] = poly.eval_ext(pv.data(), bv.data());
            set_v(i, two);
            const ExtField f2 = poly.eval_ext(pv.data(), bv.data());
            set_v(i, ExtField::zero());
            sq[i] = (f2 - (f1[i] + f1[i]) + c0) * kInv2;
            lin[i] = f1[i] - c0 - sq[i];
        }

        GpuPolyBuilder b;
        bool has_acc = false;
        if (!c0.is_zero()) {
            if (c0.c1.v == 0ULL && c0.c2.v == 0ULL) b.const_fp(c0.c0);
            else b.const_ext(c0);
            has_acc = true;
        }
        for (size_t i = 0; i < total_vars; ++i) {
            if (!lin[i].is_zero()) {
                emit_load_var(b, i, n_priv);
                emit_add_term_with_coeff(b, lin[i], has_acc);
            }
            if (!sq[i].is_zero()) {
                emit_load_var(b, i, n_priv);
                b.square();
                emit_add_term_with_coeff(b, sq[i], has_acc);
            }
        }
        for (size_t i = 0; i < total_vars; ++i) {
            set_v(i, ExtField::one());
            for (size_t j = i + 1; j < total_vars; ++j) {
                set_v(j, ExtField::one());
                const ExtField fij = poly.eval_ext(pv.data(), bv.data());
                set_v(j, ExtField::zero());
                const ExtField qij = fij - f1[i] - f1[j] + c0;
                if (!qij.is_zero()) {
                    emit_load_var(b, i, n_priv);
                    emit_load_var(b, j, n_priv);
                    b.mul();
                    emit_add_term_with_coeff(b, qij, has_acc);
                }
            }
            set_v(i, ExtField::zero());
        }
        if (!has_acc) b.const_fp(Fp::zero());
        if (b.prog().size() <= 256U) {
            if (auto ok = check_candidate(std::move(b).build()); !ok.empty()) return ok;
        }
    }

    // 3. Common Degree-3 ArchZKP patterns (ZC[18], ZC[20], ZC[22], ZC[23], bilinear/trilinear gates)
    if (poly.degree == 3U) {
        // ZC[18]: b[0] * (p[0] * p[1] * p[3] + (1 - p[0]) * p[2] * p[4])
        if (n_priv == 5U && n_pub == 1U) {
            GpuPolyBuilder b;
            b.load_pub(0)
                .load_priv(0).dup().store_tmp(0)
                .load_priv(1).mul().load_priv(3).mul()
                .load_tmp(0).one_minus()
                .load_priv(2).mul().load_priv(4).mul()
                .add().mul();
            if (auto ok = check_candidate(std::move(b).build()); !ok.empty()) return ok;
        }
        // b[0] * p[0] * p[1] (ZC[20], ZC[22], weighted bilinear SUM)
        if (n_priv == 2U && n_pub == 1U) {
            {
                GpuPolyBuilder b;
                b.load_pub(0).load_priv(0).mul().load_priv(1).mul();
                if (auto ok = check_candidate(std::move(b).build()); !ok.empty()) return ok;
            }
            // b[0] * (p[0]^2 - p[1])
            {
                GpuPolyBuilder b;
                b.load_pub(0).load_priv(0).square().load_priv(1).sub().mul();
                if (auto ok = check_candidate(std::move(b).build()); !ok.empty()) return ok;
            }
            // b[0] * p[0] * (1 - p[1])
            {
                GpuPolyBuilder b;
                b.load_pub(0).load_priv(0).mul().load_priv(1).one_minus().mul();
                if (auto ok = check_candidate(std::move(b).build()); !ok.empty()) return ok;
            }
        }
        // b[0] * p[0]^2 (weighted square SUM)
        if (n_priv == 1U && n_pub == 1U) {
            GpuPolyBuilder b;
            b.load_pub(0).load_priv(0).square().mul();
            if (auto ok = check_candidate(std::move(b).build()); !ok.empty()) return ok;
        }
        // b[0] * (p[0] * p[1] - p[2]) or b[0] * (p[0] - p[1] * p[2])
        if (n_priv == 3U && n_pub == 1U) {
            {
                GpuPolyBuilder b;
                b.load_pub(0).load_priv(0).load_priv(1).mul().load_priv(2).sub().mul();
                if (auto ok = check_candidate(std::move(b).build()); !ok.empty()) return ok;
            }
            {
                GpuPolyBuilder b;
                b.load_pub(0).load_priv(0).load_priv(1).load_priv(2).mul().sub().mul();
                if (auto ok = check_candidate(std::move(b).build()); !ok.empty()) return ok;
            }
        }
        // p[0] * p[1] * p[2] - p[3] (and p[0] - p[1] * p[2] * p[3])
        if (n_priv == 4U && n_pub == 0U) {
            {
                GpuPolyBuilder b;
                b.load_priv(0).load_priv(1).mul().load_priv(2).mul().load_priv(3).sub();
                if (auto ok = check_candidate(std::move(b).build()); !ok.empty()) return ok;
            }
            {
                GpuPolyBuilder b;
                b.load_priv(0).load_priv(1).load_priv(2).mul().load_priv(3).mul().sub();
                if (auto ok = check_candidate(std::move(b).build()); !ok.empty()) return ok;
            }
        }
        // p[0] * p[1] * p[2] + c0
        if (n_priv == 3U && n_pub == 0U) {
            std::array<ExtField, 3> z = {ExtField::zero(), ExtField::zero(), ExtField::zero()};
            const ExtField c0 = poly.eval_ext(z.data(), nullptr);
            GpuPolyBuilder b;
            b.load_priv(0).load_priv(1).mul().load_priv(2).mul();
            if (!c0.is_zero()) {
                if (c0.c1.v == 0ULL && c0.c2.v == 0ULL) b.add_fp(c0.c0);
                else b.const_ext(c0).add();
            }
            if (auto ok = check_candidate(std::move(b).build()); !ok.empty()) return ok;
        }
        // 3-input degree-3 cubic (e.g. p[0]*(1-p[0])*p[1])
        if (n_priv == 2U && n_pub == 0U) {
            GpuPolyBuilder b;
            b.load_priv(0).dup().one_minus().mul().load_priv(1).mul();
            if (auto ok = check_candidate(std::move(b).build()); !ok.empty()) return ok;
        }
    }

    return {};
}
#endif  // defined(ARCHZKP_CUDA_ENABLED)

// Unified ZK hiding polynomial for Gruen equality rounds (POINTWISE / EQ_EVAL) and plain rounds (SUM).
// Layout of mask slots starting at `slot_base`:
//   - If priv_degree > 0 (has Y variable):
//       r in [0..ell-1], k in [1..degree]: slot_base + r * degree + (k - 1)
//       Y constant u_{Y,0}:                slot_base + ell * degree
//       Y degrees k in [1..priv_degree]:   slot_base + ell * degree + k
//       Total slots = ell * degree + priv_degree + 1.
//   - If priv_degree == 0 (no Y variable):
//       If ell == 0: 1 slot for u_0 (constant).
//       If ell > 0:
//         r in [0..ell-2], k in [1..degree]: slot_base + r * degree + (k - 1)
//         r = ell - 1, k in [0..degree]:     slot_base + (ell - 1) * degree + k
//       Total slots = ell * degree + 1.
struct ZkHidingPoly {
    bool is_eq_mode = true;
    uint32_t num_vars = 0;
    uint32_t degree = 1;
    uint32_t priv_degree = 0;
    uint32_t slot_base = 0;
    std::vector<ExtField> m;  // Prover-side mask values of length total_slots()

    static size_t total_slots(uint32_t num_vars, uint32_t degree, uint32_t priv_degree) noexcept {
        return static_cast<size_t>(num_vars) * static_cast<size_t>(degree) +
               static_cast<size_t>(priv_degree) + 1ULL;
    }

    ExtField u_spatial(uint32_t r, uint32_t deg) const noexcept {
        if (priv_degree > 0U) {
            return (deg == 0U) ? ExtField::zero() : m[static_cast<size_t>(r) * degree + (deg - 1U)];
        }
        if (r + 1U < num_vars) {
            return (deg == 0U) ? ExtField::zero() : m[static_cast<size_t>(r) * degree + (deg - 1U)];
        }
        return m[static_cast<size_t>(num_vars - 1U) * degree + deg];
    }

    ExtField u_y(uint32_t deg) const noexcept {
        if (priv_degree == 0U) return ExtField::zero();
        return m[static_cast<size_t>(num_vars) * degree + deg];
    }

    ExtField eval_u_spatial_at(uint32_t r, ExtField x) const noexcept {
        ExtField acc = u_spatial(r, 0U);
        ExtField xpow = x;
        for (uint32_t k = 1U; k <= degree; ++k) {
            acc += u_spatial(r, k) * xpow;
            xpow *= x;
        }
        return acc;
    }

    ExtField sum_u_spatial_01(uint32_t r) const noexcept {
        // u_r(0) + u_r(1) = 2*u_{r,0} + sum_{k=1}^d u_{r,k}
        ExtField s = u_spatial(r, 0U);
        s += s;
        for (uint32_t k = 1U; k <= degree; ++k) {
            s += u_spatial(r, k);
        }
        return s;
    }

    // Total hiding sum hs = phi_0 ... phi_{ell-1} phi_Y(U)
    ExtField compute_hs(std::span<const ExtField> tau) const noexcept {
        if (is_eq_mode) {
            ExtField acc = (priv_degree > 0U) ? u_y(0U)
                                              : ((num_vars > 0U) ? u_spatial(num_vars - 1U, 0U) : m[0]);
            for (uint32_t r = 0; r < num_vars; ++r) {
                ExtField s = ExtField::zero();
                for (uint32_t k = 1U; k <= degree; ++k) {
                    s += u_spatial(r, k);
                }
                acc += tau[r] * s;
            }
            return acc;
        } else {
            // Plain SUM mode:
            //   U = sum_{r=0}^{ell-1} u_r(X_r) prod_{i>r} X_i + u_Y(Y)
            //   hs = sum_{r=0}^{ell-1} 2^r * (u_r(0) + u_r(1)) + 2^ell * u_{Y,0}
            ExtField acc = ExtField::zero();
            Fp pow2 = Fp::one();
            const Fp two = Fp::from_raw_unchecked(2ULL);
            for (uint32_t r = 0; r < num_vars; ++r) {
                acc += sum_u_spatial_01(r) * pow2;
                pow2 *= two;
            }
            if (priv_degree > 0U) {
                acc += u_y(0U) * pow2;
            } else if (num_vars == 0U) {
                acc += m[0];
            }
            return acc;
        }
    }

    // For plain SUM mode: evaluate round r's hiding polynomial at X_r in {0..degree}
    void plain_round_evals(uint32_t r, ExtField prefix_u, std::span<ExtField> out_0_to_d) const noexcept {
        ExtField future_sum = ExtField::zero();
        Fp pow2 = Fp::one();
        const Fp two = Fp::from_raw_unchecked(2ULL);
        for (uint32_t m_idx = r + 1U; m_idx < num_vars; ++m_idx) {
            future_sum += sum_u_spatial_01(m_idx) * pow2;
            pow2 *= two;
        }
        if (priv_degree > 0U) {
            future_sum += u_y(0U) * pow2;
        }
        for (uint32_t x_val = 0U; x_val <= degree; ++x_val) {
            const Fp xf = Fp::from_raw_unchecked(x_val);
            const ExtField ux = eval_u_spatial_at(r, ExtField(xf));
            out_0_to_d[x_val] = prefix_u * xf + ux + future_sum;
        }
    }

    // Record exact linear form of U(gamma_0..gamma_{ell-1}, beta) onto `claim`.
    static void add_eval_to_claim(bool is_eq_mode,
                                  uint32_t num_vars,
                                  uint32_t degree,
                                  uint32_t priv_degree,
                                  uint32_t slot_base,
                                  std::span<const ExtField> gammas,
                                  ExtField beta,
                                  LinearForm& claim) {
        std::vector<ExtField> tails(num_vars, ExtField::one());
        if (!is_eq_mode && num_vars >= 2U) {
            for (int r = static_cast<int>(num_vars) - 2; r >= 0; --r) {
                tails[static_cast<size_t>(r)] = tails[static_cast<size_t>(r + 1)] * gammas[static_cast<size_t>(r + 1)];
            }
        }
        if (priv_degree > 0U) {
            for (uint32_t r = 0; r < num_vars; ++r) {
                ExtField gpow = gammas[r];
                for (uint32_t k = 1U; k <= degree; ++k) {
                    claim.add_mask(slot_base + r * degree + (k - 1U), tails[r] * gpow);
                    gpow *= gammas[r];
                }
            }
            const uint32_t y_base = slot_base + num_vars * degree;
            ExtField bpow = ExtField::one();
            for (uint32_t k = 0U; k <= priv_degree; ++k) {
                claim.add_mask(y_base + k, bpow);
                bpow *= beta;
            }
        } else if (num_vars == 0U) {
            claim.add_mask(slot_base, ExtField::one());
        } else {
            for (uint32_t r = 0; r + 1U < num_vars; ++r) {
                ExtField gpow = gammas[r];
                for (uint32_t k = 1U; k <= degree; ++k) {
                    claim.add_mask(slot_base + r * degree + (k - 1U), tails[r] * gpow);
                    gpow *= gammas[r];
                }
            }
            const uint32_t last_base = slot_base + (num_vars - 1U) * degree;
            ExtField gpow = ExtField::one();
            for (uint32_t k = 0U; k <= degree; ++k) {
                claim.add_mask(last_base + k, gpow);
                gpow *= gammas[num_vars - 1U];
            }
        }
    }
};

// Helper: deterministically absorb unique sorted commitment roots of referenced trees + mask tree (H-1a).
template <typename SessionT>
void absorb_tree_roots_sorted(Transcript& tr,
                              std::string_view prefix,
                              const SessionT& pcs,
                              std::vector<uint32_t> tree_indices) {
    if (pcs.has_mask_tree()) {
        tree_indices.push_back(pcs.mask_tree_idx());
    }
    std::sort(tree_indices.begin(), tree_indices.end());
    tree_indices.erase(std::unique(tree_indices.begin(), tree_indices.end()), tree_indices.end());
    const std::string p(prefix);
    tr.absorb_u64(p + "/nroots", tree_indices.size());
    for (size_t i = 0; i < tree_indices.size(); ++i) {
        const uint32_t tidx = tree_indices[i];
        tr.absorb_u64(p + "/rt_id_" + std::to_string(i), tidx);
        if constexpr (std::is_same_v<SessionT, ProverPcsSession>) {
            tr.absorb_digest(p + "/rt_" + std::to_string(i), pcs.tree(tidx).root());
        } else {
            tr.absorb_digest(p + "/rt_" + std::to_string(i), pcs.tree(tidx).root);
        }
    }
}

template <typename SessionT>
void absorb_zc_roots_and_start_form(Transcript& tr,
                                    const SessionT& pcs,
                                    std::span<const PcsColRef> priv_cols,
                                    const LinearForm* start_form_opt) {
    std::vector<uint32_t> tids;
    tids.reserve(priv_cols.size() + 4);
    for (const auto& c : priv_cols) {
        if (!c.is_virtual) tids.push_back(c.tree_idx);
    }
    if (start_form_opt != nullptr) {
        for (const auto& tm : start_form_opt->table_terms) tids.push_back(tm.tree_idx);
        for (const auto& bm : start_form_opt->bilinear_terms) tids.push_back(bm.tree_idx);
    }
    absorb_tree_roots_sorted(tr, "zc/comm", pcs, std::move(tids));
    tr.absorb_u64("zc/has_start", start_form_opt != nullptr ? 1ULL : 0ULL);
    if (start_form_opt != nullptr) {
        absorb_linear_form(tr, "zc/start", *start_form_opt);
    }
}

inline ExtField dot_ext_fp_local(std::span<const ExtField> w, std::span<const Fp> a) {
    ARCHZKP_CHECK(w.size() == a.size());
    ExtField acc = ExtField::zero();
    for (size_t i = 0; i < w.size(); ++i) acc += w[i] * a[i];
    return acc;
}

ExtField eval_bilinear_start(const JointMasterTree& tree, const BilinearClaimTerm& term, bool prefer_cuda) {
    const auto& lay = tree.layout();
    ARCHZKP_CHECK(term.q_row.size() == lay.m_rows && term.q_col.size() == lay.k_data);
    const size_t rows = static_cast<size_t>(lay.m_rows);
    const size_t cols = static_cast<size_t>(lay.k_data);
    ExtField out = ExtField::zero();
    if (const auto* source = tree.compact_source()) {
        // The row weights are public challenge/selector values. A table start
        // form often occupies only a few rows of a much larger static tree.
        const size_t stripe_rows = std::max<size_t>(1, (4ULL << 20) / (cols * sizeof(Fp)));
        std::vector<Fp> decoded;
        std::vector<ExtField> projections;
        for (size_t begin = 0; begin < rows;) {
            if (term.q_row[begin].is_zero()) {
                ++begin;
                continue;
            }
            size_t end = begin + 1;
            while (end < rows && end - begin < stripe_rows && !term.q_row[end].is_zero()) ++end;
            const size_t take = end - begin;
            projections.resize(take);
            bool on_device = false;
#if defined(ARCHZKP_CUDA_ENABLED)
            if (prefer_cuda && take * cols >= 4096 && is_cuda_available()) {
                on_device = cuda::cuda_compact_fp_row_dots(*source, begin * cols, cols, term.q_col, projections);
            }
#else
            (void)prefer_cuda;
#endif
            if (!on_device) {
                decoded.resize(take * cols);
                source->read_fp(begin * cols, decoded);
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (take >= 4 && take * cols >= 16384)
#endif
                for (int64_t r = 0; r < static_cast<int64_t>(take); ++r) {
                    projections[r] = dot_ext_fp_local(term.q_col, std::span<const Fp>(decoded).subspan(r * cols, cols));
                }
            }
            out += ExtField::dot_n(std::span<const ExtField>(term.q_row).subspan(begin, take), projections);
            begin = end;
        }
        return out;
    }

    const auto fp = lay.is_ext ? std::span<const Fp>{} : tree.try_dense_fp_range(0, rows * cols);
    const auto ext = lay.is_ext ? tree.data_ext() : std::span<const ExtField>{};
    ARCHZKP_CHECK(lay.is_ext ? ext.size() == rows * cols : fp.size() == rows * cols);
    std::vector<ExtField> projections(rows, ExtField::zero());
#if defined(ARCHZKP_CUDA_ENABLED)
    if (prefer_cuda && rows * cols >= 65536 && is_cuda_available() &&
        cuda::cuda_query_free_vram_bytes() >= (768ULL << 20)) {
        if (lay.is_ext) {
            cuda::cuda_matrix_row_dots_ext(ext, rows, cols, 0, term.q_col, projections, tree.device_data_ext());
        } else {
            cuda::cuda_matrix_row_dots_fp(fp, rows, cols, 0, term.q_col, projections, tree.device_data_fp());
        }
        return ExtField::dot_n(term.q_row, projections);
    }
#endif
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (rows >= 4 && rows * cols >= 16384)
#endif
    for (int64_t r = 0; r < static_cast<int64_t>(rows); ++r) {
        if (term.q_row[r].is_zero()) continue;
        projections[r] = lay.is_ext ? ExtField::dot_n(term.q_col, ext.subspan(r * cols, cols))
                                    : dot_ext_fp_local(term.q_col, fp.subspan(r * cols, cols));
    }
    return ExtField::dot_n(term.q_row, projections);
}

// Route a LinearForm to `jagged_sink` if it references `jagged_sink->tree_idx`, else directly to `pcs`.
template <typename SessionT>
inline void add_claim_routed(SessionT& pcs, JaggedTreeClaimSink* jagged_sink, LinearForm&& cl) {
    if (jagged_sink != nullptr && jagged_sink->try_intercept_claim(cl)) {
        return;
    }
    pcs.add_claim(std::move(cl));
}

// Materialize affine column (scale * col + [scale2 * col2] + shift) over Fp (or ExtField if col is Ext).
std::vector<ExtField> materialize_lookup_col_ext(const LookupAffineCol& lc,
                                                 uint64_t n,
                                                 const ProverPcsSession& pcs,
                                                 const JaggedTreeClaimSink* jagged_sink = nullptr) {
    std::vector<ExtField> out(static_cast<size_t>(n));
    const ExtField shift_e(lc.shift);

    auto add_priv_term = [&](const PcsColRef& ref, Fp sc, bool overwrite_with_shift) {
        ARCHZKP_CHECK(ref.domain_size() == n);
        const uint64_t mask = ref.bit_dep_mask();
        const uint64_t expected_sub_sz = 1ULL << static_cast<uint32_t>(std::popcount(mask));
        if (!ref.is_ext) {
            std::vector<Fp> owned;
            const auto sub = lookup_private_fp(ref, static_cast<uint32_t>(std::popcount(mask)), pcs, jagged_sink, owned);
            ARCHZKP_CHECK(sub.size() <= expected_sub_sz);
            const bool is_full_dom = (expected_sub_sz == n);
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (n >= 4096)
#endif
            for (int64_t ii = 0; ii < static_cast<int64_t>(n); ++ii) {
                const uint64_t i = static_cast<uint64_t>(ii);
                const size_t cidx = static_cast<size_t>(is_full_dom ? i : compact_bits(i, mask));
                const Fp v = (cidx < sub.size()) ? sub[cidx] : Fp::zero();
                if (overwrite_with_shift) {
                    out[static_cast<size_t>(i)] = ExtField(v * sc + lc.shift);
                } else {
                    out[static_cast<size_t>(i)].c0 += v * sc;
                }
            }
        } else {
            ARCHZKP_CHECK(jagged_sink == nullptr || ref.tree_idx != jagged_sink->tree_idx);
            const auto sub = table_span_ext(pcs.tree(ref.tree_idx), ref.table_id);
            ARCHZKP_CHECK(sub.size() == expected_sub_sz);
            const bool is_full = (sub.size() == n);
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (n >= 4096)
#endif
            for (int64_t ii = 0; ii < static_cast<int64_t>(n); ++ii) {
                const uint64_t i = static_cast<uint64_t>(ii);
                const ExtField v = is_full ? sub[static_cast<size_t>(i)] : sub[static_cast<size_t>(compact_bits(i, mask))];
                if (overwrite_with_shift) {
                    out[static_cast<size_t>(i)] = v * sc + shift_e;
                } else {
                    out[static_cast<size_t>(i)] += v * sc;
                }
            }
        }
    };

    if (lc.is_public) {
        const uint64_t mask = lc.pub_col.bit_dep_mask();
        const uint64_t expected_sub_sz = 1ULL << static_cast<uint32_t>(std::popcount(mask));
        const auto sub = lc.pub_col.materialize_sub_ext();
        ARCHZKP_CHECK(sub.size() == expected_sub_sz);
        if (lc.pub_col.kind == PublicColKind::SCALED_EQ_POINT_MSB_PAIR) {
            ARCHZKP_CHECK(n >= 2ULL && (n & 1ULL) == 0ULL && expected_sub_sz == (n >> 1));
            const uint64_t half = n >> 1;
            const ExtField s0 = lc.pub_col.const_ext_val * lc.scale;
            const ExtField s1 = lc.pub_col.pair_ext_val * lc.scale;
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (half >= 4096)
#endif
            for (int64_t ii = 0; ii < static_cast<int64_t>(half); ++ii) {
                const size_t j = static_cast<size_t>(ii);
                const ExtField e = sub[j];
                out[j] = e * s0 + shift_e;
                out[j + static_cast<size_t>(half)] = e * s1 + shift_e;
            }
        } else {
            const bool is_full = (sub.size() == n);
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (n >= 4096)
#endif
            for (int64_t ii = 0; ii < static_cast<int64_t>(n); ++ii) {
                const uint64_t i = static_cast<uint64_t>(ii);
                const ExtField v = is_full ? sub[static_cast<size_t>(i)] : sub[static_cast<size_t>(compact_bits(i, mask))];
                out[static_cast<size_t>(i)] = v * lc.scale + shift_e;
            }
        }
    } else if (lc.has_msb_pair) {
        ARCHZKP_CHECK(!lc.has_second_priv && !lc.priv_col.is_ext && n >= 2ULL && (n & 1ULL) == 0ULL);
        const uint64_t half = n >> 1;
        const uint64_t mask = lc.priv_col.bit_dep_mask();
        ARCHZKP_CHECK(mask == (half - 1ULL));
        std::vector<Fp> owned;
        const auto sub = lookup_private_fp(lc.priv_col, log2_exact_u64(half), pcs, jagged_sink, owned);
        ARCHZKP_CHECK(sub.size() <= half);
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (half >= 4096)
#endif
        for (int64_t ii = 0; ii < static_cast<int64_t>(half); ++ii) {
            const size_t j = static_cast<size_t>(ii);
            const Fp v = (j < sub.size()) ? sub[j] : Fp::zero();
            out[j] = ExtField(v * lc.scale + lc.shift);
            out[j + static_cast<size_t>(half)] = ExtField(v * lc.pair_scale + lc.pair_shift);
        }
    } else {
        add_priv_term(lc.priv_col, lc.scale, true);
        if (lc.has_second_priv) {
            add_priv_term(lc.priv_col2, lc.scale2, false);
        }
    }
    return out;
}

void add_lookup_col_eval_to_claim(const LookupAffineCol& lc,
                                  std::span<const ExtField> point,
                                  ExtField weight,
                                  LinearForm& claim) {
    // Adds weight * (scale * col(point) + [scale2 * col2(point)] + shift) onto claim
    if (lc.has_msb_pair) {
        ARCHZKP_CHECK(!lc.is_public && !lc.has_second_priv && !point.empty());
        const ExtField r_msb = point.back();
        const ExtField om = ExtField::one() - r_msb;
        const ExtField eff_shift = om * ExtField(lc.shift) + r_msb * ExtField(lc.pair_shift);
        const ExtField eff_scale = om * ExtField(lc.scale) + r_msb * ExtField(lc.pair_scale);
        claim.add_const(weight * eff_shift);
        const auto sub_pt = lc.priv_col.endpoint_sub_point(point);
        claim.add_table_eval(lc.priv_col.tree_idx, lc.priv_col.table_id, sub_pt, weight * eff_scale);
        return;
    }
    claim.add_const(weight * ExtField(lc.shift));
    const ExtField eff = weight * lc.scale;
    if (lc.is_public) {
        claim.add_const(eff * lc.pub_col.eval_at_point(point));
    } else {
        const auto sub_pt = lc.priv_col.endpoint_sub_point(point);
        claim.add_table_eval(lc.priv_col.tree_idx, lc.priv_col.table_id, sub_pt, eff);
        if (lc.has_second_priv) {
            const auto sub_pt2 = lc.priv_col2.endpoint_sub_point(point);
            claim.add_table_eval(lc.priv_col2.tree_idx, lc.priv_col2.table_id, sub_pt2, weight * lc.scale2);
        }
    }
}

// Fast specialized Gruen round polynomial evaluator for LogUp-GKR layer (CPU or CUDA):
//   F(x) = (p0(x)*q1(x) + p1(x)*q0(x)) + lambda_k * (q0(x)*q1(x))
void compute_logup_gkr_layer_round_evals(std::span<const ExtField> p0,
                                         std::span<const ExtField> q0,
                                         std::span<const ExtField> p1,
                                         std::span<const ExtField> q1,
                                         std::span<const ExtField> eq_lo,
                                         std::span<const ExtField> eq_hi,
                                         ExtField lambda_k,
                                         bool prefer_cuda,
                                         std::array<ExtField, 3>& evals_out) {
    const size_t half = p0.size() >> 1;
    ARCHZKP_CHECK(half == eq_lo.size() * eq_hi.size());
#if defined(ARCHZKP_CUDA_ENABLED)
    // Chunked GPU strip kernel caps VRAM <= 768 MiB whenever eq_lo.size() <= 2^22;
    // require >= 1 GiB free VRAM so constrained GPUs fall back cleanly to CPU.
    if (prefer_cuda && half >= 4096 && eq_lo.size() <= (1ULL << 22) && is_cuda_available() &&
        cuda::cuda_query_free_vram_bytes() >= (1024ULL << 20)) {
        cuda::cuda_logup_gkr_round_evals(p0, q0, p1, q1, eq_lo, eq_hi, lambda_k, evals_out);
        return;
    }
#else
    (void)prefer_cuda;
#endif

    const size_t n_lo = eq_lo.size();
    const size_t n_hi = eq_hi.size();
    std::vector<std::array<ExtField, 3>> hi_partials(n_hi);

#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (half >= 4096 && n_hi >= 4)
#endif
    for (int64_t hi_i = 0; hi_i < static_cast<int64_t>(n_hi); ++hi_i) {
        const size_t hi = static_cast<size_t>(hi_i);
        ExtField in0 = ExtField::zero();
        ExtField in1 = ExtField::zero();
        ExtField in2 = ExtField::zero();
        const size_t base = hi * n_lo;
        for (size_t lo = 0; lo < n_lo; ++lo) {
            const size_t idx = base + lo;
            const size_t i0 = 2 * idx;
            const size_t i1 = 2 * idx + 1;
            const ExtField w = eq_lo[lo];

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

            in0 += w * v0;
            in1 += w * v1;
            in2 += w * v2;
        }
        const ExtField wh = eq_hi[hi];
        hi_partials[hi][0] = wh * in0;
        hi_partials[hi][1] = wh * in1;
        hi_partials[hi][2] = wh * in2;
    }

    ExtField f0 = ExtField::zero();
    ExtField f1 = ExtField::zero();
    ExtField f2 = ExtField::zero();
    for (size_t hi = 0; hi < n_hi; ++hi) {
        f0 += hi_partials[hi][0];
        f1 += hi_partials[hi][1];
        f2 += hi_partials[hi][2];
    }
    evals_out = {f0, f1, f2};
}

}  // namespace

// ============================================================================
// LSB-First Multilinear Algebra & Univariate Interpolation
// ============================================================================

ExtField eq_at_points(std::span<const ExtField> a, std::span<const ExtField> b) {
    ARCHZKP_CHECK(a.size() == b.size());
    ExtField acc = ExtField::one();
    const ExtField one = ExtField::one();
    for (size_t i = 0; i < a.size(); ++i) {
        acc *= (a[i] * b[i] + (one - a[i]) * (one - b[i]));
    }
    return acc;
}

ExtField eq_at_index(std::span<const ExtField> pt, uint64_t idx) {
    ExtField acc = ExtField::one();
    const ExtField one = ExtField::one();
    for (size_t r = 0; r < pt.size(); ++r) {
        acc *= (((idx >> r) & 1ULL) != 0ULL) ? pt[r] : (one - pt[r]);
    }
    return acc;
}

ExtField linear_index_mle(std::span<const ExtField> pt) {
    ExtField acc = ExtField::zero();
    Fp pow2 = Fp::one();
    const Fp two = Fp::from_raw_unchecked(2ULL);
    for (size_t r = 0; r < pt.size(); ++r) {
        acc += pt[r] * pow2;
        pow2 *= two;
    }
    return acc;
}

ExtField first_row_indicator_mle(std::span<const ExtField> pt) {
    ExtField acc = ExtField::one();
    const ExtField one = ExtField::one();
    for (const auto& e : pt) {
        acc *= (one - e);
    }
    return acc;
}

ExtField causal_ge_mle(std::span<const ExtField> pt_t, std::span<const ExtField> pt_j) {
    ARCHZKP_CHECK(pt_t.size() == pt_j.size());
    ExtField ge = ExtField::one();
    const ExtField one = ExtField::one();
    for (size_t r = 0; r < pt_t.size(); ++r) {
        const ExtField x = pt_t[r];
        const ExtField y = pt_j[r];
        const ExtField gt_bit = x * (one - y);
        const ExtField eq_bit = x * y + (one - x) * (one - y);
        ge = gt_bit + eq_bit * ge;
    }
    return ge;
}

std::vector<std::vector<ExtField>> split_axis_points(std::span<const ExtField> point,
                                                     std::span<const uint32_t> shape) {
    std::vector<uint32_t> bits(shape.size());
    uint32_t total = 0;
    for (size_t i = 0; i < shape.size(); ++i) {
        ARCHZKP_CHECK(is_pow2_u64(shape[i]));
        bits[i] = log2_exact_u64(shape[i]);
        total += bits[i];
    }
    ARCHZKP_CHECK(point.size() == total);
    std::vector<std::vector<ExtField>> out(shape.size());
    size_t cursor = 0;
    // LSB-first: innermost axis (last) occupies lowest bits
    for (int ax = static_cast<int>(shape.size()) - 1; ax >= 0; --ax) {
        const size_t b = bits[static_cast<size_t>(ax)];
        out[static_cast<size_t>(ax)].assign(point.begin() + static_cast<ptrdiff_t>(cursor),
                                            point.begin() + static_cast<ptrdiff_t>(cursor + b));
        cursor += b;
    }
    return out;
}

std::vector<ExtField> join_axis_points(std::span<const std::vector<ExtField>> axis_points) {
    std::vector<ExtField> out;
    for (int ax = static_cast<int>(axis_points.size()) - 1; ax >= 0; --ax) {
        const auto& p = axis_points[static_cast<size_t>(ax)];
        out.insert(out.end(), p.begin(), p.end());
    }
    return out;
}

std::vector<ExtField> slice_broadcast_point(std::span<const ExtField> full_point,
                                            std::span<const uint32_t> full_shape,
                                            std::span<const uint32_t> kept_axes) {
    const auto per_axis = split_axis_points(full_point, full_shape);
    std::vector<std::vector<ExtField>> sub;
    sub.reserve(kept_axes.size());
    for (size_t i = 0; i < kept_axes.size(); ++i) {
        ARCHZKP_CHECK(kept_axes[i] < full_shape.size());
        if (i > 0) ARCHZKP_CHECK(kept_axes[i - 1] < kept_axes[i]);
        sub.push_back(per_axis[kept_axes[i]]);
    }
    return join_axis_points(sub);
}

uint64_t compute_bit_dependency_mask(std::span<const uint32_t> full_shape,
                                     std::span<const uint32_t> kept_axes,
                                     bool is_const) {
    if (is_const) return 0ULL;
    uint32_t total_bits = 0;
    for (uint32_t d : full_shape) {
        ARCHZKP_CHECK(is_pow2_u64(d));
        total_bits += log2_exact_u64(d);
    }
    ARCHZKP_CHECK(total_bits <= 64U);
    if (kept_axes.empty()) {
        return (total_bits == 64U) ? ~0ULL : ((1ULL << total_bits) - 1ULL);
    }
    uint64_t mask = 0ULL;
    uint32_t bit_pos = 0U;
    for (int ax = static_cast<int>(full_shape.size()) - 1; ax >= 0; --ax) {
        const uint32_t b = log2_exact_u64(full_shape[static_cast<size_t>(ax)]);
        bool kept = false;
        for (uint32_t k : kept_axes) {
            if (k == static_cast<uint32_t>(ax)) {
                kept = true;
                break;
            }
        }
        if (kept) {
            for (uint32_t j = 0; j < b; ++j) {
                mask |= (1ULL << (bit_pos + j));
            }
        }
        bit_pos += b;
    }
    return mask;
}

ExtField eval_univariate_from_evals(std::span<const ExtField> evals_0_to_d, ExtField x) {
    const size_t n = evals_0_to_d.size();
    ARCHZKP_CHECK(n >= 2 && n <= 4);
    const ExtField one = ExtField::one();
    if (n == 2) {
        return evals_0_to_d[0] + x * (evals_0_to_d[1] - evals_0_to_d[0]);
    }
    static const Fp kInv2 = Fp::from_raw_unchecked(2ULL).inv();
    static const Fp kInv6 = Fp::from_raw_unchecked(6ULL).inv();
    const ExtField two(Fp::from_raw_unchecked(2ULL));
    const ExtField xm1 = x - one;
    const ExtField xm2 = x - two;
    if (n == 3) {
        const ExtField l0 = (xm1 * xm2) * kInv2;
        const ExtField l1 = -(x * xm2);
        const ExtField l2 = (x * xm1) * kInv2;
        return evals_0_to_d[0] * l0 + evals_0_to_d[1] * l1 + evals_0_to_d[2] * l2;
    }
    // n == 4 (cubic Lagrange over {0, 1, 2, 3})
    const ExtField three(Fp::from_raw_unchecked(3ULL));
    const ExtField xm3 = x - three;
    const ExtField xm12 = xm1 * xm2;
    const ExtField xm03 = x * xm3;
    const ExtField l0 = -(xm12 * xm3) * kInv6;
    const ExtField l1 = (xm03 * xm2) * kInv2;
    const ExtField l2 = -(xm03 * xm1) * kInv2;
    const ExtField l3 = (x * xm12) * kInv6;
    return evals_0_to_d[0] * l0 + evals_0_to_d[1] * l1 + evals_0_to_d[2] * l2 + evals_0_to_d[3] * l3;
}

void evals_to_monomial_coeffs(std::span<const ExtField> evals_0_to_d, std::span<ExtField> coeffs_out) {
    const size_t n = evals_0_to_d.size();
    ARCHZKP_CHECK(n >= 2 && n <= 4 && coeffs_out.size() == n);
    static const Fp kInv2 = Fp::from_raw_unchecked(2ULL).inv();
    static const Fp kInv3 = Fp::from_raw_unchecked(3ULL).inv();
    static const Fp kInv6 = Fp::from_raw_unchecked(6ULL).inv();

    const ExtField v0 = evals_0_to_d[0];
    const ExtField d1 = evals_0_to_d[1] - v0;
    if (n == 2) {
        coeffs_out[0] = v0;
        coeffs_out[1] = d1;
        return;
    }
    const ExtField d1_1 = evals_0_to_d[2] - evals_0_to_d[1];
    const ExtField d2 = d1_1 - d1;
    if (n == 3) {
        coeffs_out[0] = v0;
        coeffs_out[2] = d2 * kInv2;
        coeffs_out[1] = d1 - coeffs_out[2];
        return;
    }
    // n == 4: Newton forward differences -> monomial basis
    const ExtField d1_2 = evals_0_to_d[3] - evals_0_to_d[2];
    const ExtField d2_1 = d1_2 - d1_1;
    const ExtField d3 = d2_1 - d2;
    coeffs_out[0] = v0;
    coeffs_out[3] = d3 * kInv6;
    coeffs_out[2] = (d2 - d3) * kInv2;
    coeffs_out[1] = d1 - d2 * kInv2 + d3 * kInv3;
}

// ============================================================================
// PcsColRef & PublicCol
// ============================================================================

uint64_t PcsColRef::domain_size() const {
    return product_shape(full_shape);
}

uint32_t PcsColRef::num_vars() const {
    return log2_exact_u64(domain_size());
}

uint64_t PcsColRef::bit_dep_mask() const {
    return compute_bit_dependency_mask(full_shape, kept_axes, is_single_elem);
}

std::vector<ExtField> PcsColRef::endpoint_sub_point(std::span<const ExtField> full_pt) const {
    if (is_single_elem) return {};
    if (kept_axes.empty()) {
        return std::vector<ExtField>(full_pt.begin(), full_pt.end());
    }
    return slice_broadcast_point(full_pt, full_shape, kept_axes);
}

void PcsColRef::absorb_into(Transcript& tr, std::string_view prefix) const {
    const uint64_t flags = (is_single_elem ? 1ULL : 0ULL) | (is_ext ? 2ULL : 0ULL) | (is_virtual ? 4ULL : 0ULL);
    const auto lbl_bytes = std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(label.data()), label.size());
    if (prefix.size() <= 96ULL) {
        StackLabel sl;
        auto mk = [&](std::string_view suf) -> std::string_view {
            sl.clear();
            sl.append(prefix);
            sl.append(suf);
            return sl.view();
        };
        auto mk_idx = [&](std::string_view suf, size_t idx) -> std::string_view {
            sl.clear();
            sl.append(prefix);
            sl.append(suf);
            sl.append_u64(idx);
            return sl.view();
        };
        tr.absorb_bytes(mk("/lbl"), lbl_bytes);
        tr.absorb_u64(mk("/tree"), tree_idx);
        tr.absorb_u64(mk("/tbl"), table_id);
        tr.absorb_u64(mk("/flags"), flags);
        tr.absorb_u64(mk("/ndim"), full_shape.size());
        for (size_t i = 0; i < full_shape.size(); ++i) tr.absorb_u64(mk_idx("/d", i), full_shape[i]);
        tr.absorb_u64(mk("/nkept"), kept_axes.size());
        for (size_t i = 0; i < kept_axes.size(); ++i) tr.absorb_u64(mk_idx("/k", i), kept_axes[i]);
        return;
    }
    const std::string p(prefix);
    tr.absorb_bytes(p + "/lbl", lbl_bytes);
    tr.absorb_u64(p + "/tree", tree_idx);
    tr.absorb_u64(p + "/tbl", table_id);
    tr.absorb_u64(p + "/flags", flags);
    tr.absorb_u64(p + "/ndim", full_shape.size());
    for (size_t i = 0; i < full_shape.size(); ++i) tr.absorb_u64(p + "/d" + std::to_string(i), full_shape[i]);
    tr.absorb_u64(p + "/nkept", kept_axes.size());
    for (size_t i = 0; i < kept_axes.size(); ++i) tr.absorb_u64(p + "/k" + std::to_string(i), kept_axes[i]);
}

PublicCol PublicCol::const_one(std::vector<uint32_t> full_shape, std::string label) {
    return const_fp(std::move(full_shape), Fp::one(), std::move(label));
}

PublicCol PublicCol::const_fp(std::vector<uint32_t> full_shape, Fp val, std::string label) {
    PublicCol c;
    c.kind = PublicColKind::CONST_FP;
    c.label = std::move(label);
    c.full_shape = std::move(full_shape);
    c.const_fp_val = val;
    c.const_ext_val = ExtField(val);
    return c;
}

PublicCol PublicCol::const_ext(std::vector<uint32_t> full_shape, ExtField val, std::string label) {
    PublicCol c;
    c.kind = PublicColKind::CONST_EXT;
    c.label = std::move(label);
    c.full_shape = std::move(full_shape);
    c.const_ext_val = val;
    return c;
}

PublicCol PublicCol::physical_index(std::vector<uint32_t> full_shape,
                                    std::vector<uint32_t> kept_axes,
                                    std::string label) {
    PublicCol c;
    c.kind = PublicColKind::PHYSICAL_INDEX;
    c.label = std::move(label);
    c.full_shape = std::move(full_shape);
    c.kept_axes = std::move(kept_axes);
    return c;
}

PublicCol PublicCol::first_row(std::vector<uint32_t> full_shape,
                               std::vector<uint32_t> kept_axes,
                               std::string label) {
    PublicCol c;
    c.kind = PublicColKind::FIRST_ROW;
    c.label = std::move(label);
    c.full_shape = std::move(full_shape);
    c.kept_axes = std::move(kept_axes);
    return c;
}

PublicCol PublicCol::eq_point(std::vector<uint32_t> full_shape,
                              std::vector<ExtField> target_pt,
                              std::vector<uint32_t> kept_axes,
                              std::string label) {
    PublicCol c;
    c.kind = PublicColKind::EQ_POINT;
    c.label = std::move(label);
    c.full_shape = std::move(full_shape);
    c.kept_axes = std::move(kept_axes);
    c.target_point = std::move(target_pt);
    ARCHZKP_CHECK(c.target_point.size() == log2_exact_u64(c.sub_size()));
    return c;
}

PublicCol PublicCol::scaled_eq_point(std::vector<uint32_t> full_shape,
                                     std::vector<ExtField> target_pt,
                                     ExtField scale,
                                     std::vector<uint32_t> kept_axes,
                                     std::string label) {
    PublicCol c;
    c.kind = PublicColKind::SCALED_EQ_POINT;
    c.label = std::move(label);
    c.full_shape = std::move(full_shape);
    c.kept_axes = std::move(kept_axes);
    c.target_point = std::move(target_pt);
    c.const_ext_val = scale;
    ARCHZKP_CHECK(c.target_point.size() == log2_exact_u64(c.sub_size()));
    return c;
}

PublicCol PublicCol::scaled_eq_point_msb_pair(std::vector<uint32_t> full_shape,
                                              std::vector<ExtField> target_pt,
                                              ExtField scale0,
                                              ExtField scale1,
                                              std::string label) {
    ARCHZKP_CHECK(!full_shape.empty() && full_shape[0] == 2U);
    PublicCol c;
    c.kind = PublicColKind::SCALED_EQ_POINT_MSB_PAIR;
    c.label = std::move(label);
    c.kept_axes.reserve(full_shape.size() - 1U);
    for (size_t i = 1; i < full_shape.size(); ++i) {
        c.kept_axes.push_back(static_cast<uint32_t>(i));
    }
    c.full_shape = std::move(full_shape);
    c.target_point = std::move(target_pt);
    c.const_ext_val = scale0;
    c.pair_ext_val = scale1;
    ARCHZKP_CHECK(c.target_point.size() == log2_exact_u64(c.sub_size()));
    return c;
}

PublicCol PublicCol::lut_u16() {
    PublicCol c;
    c.kind = PublicColKind::LUT_U16;
    c.label = "T_u16";
    c.full_shape = {T_U16_SIZE};
    return c;
}

PublicCol PublicCol::lut_fn_val() {
    PublicCol c;
    c.kind = PublicColKind::LUT_FN_VAL;
    c.label = "T_fn.val";
    c.full_shape = {T_FN_TOTAL_SIZE};
    return c;
}

PublicCol PublicCol::lut_norm_dim() {
    PublicCol c;
    c.kind = PublicColKind::LUT_NORM_DIM;
    c.label = "T_norm_scale.dim";
    c.full_shape = {T_NORM_SCALE_MAX_DIM};
    return c;
}

PublicCol PublicCol::lut_norm_scale() {
    PublicCol c;
    c.kind = PublicColKind::LUT_NORM_SCALE;
    c.label = "T_norm_scale.scale";
    c.full_shape = {T_NORM_SCALE_MAX_DIM};
    return c;
}

PublicCol PublicCol::explicit_fp(std::string label,
                                 std::vector<uint32_t> full_shape,
                                 std::vector<Fp> data,
                                 std::vector<uint32_t> kept_axes) {
    PublicCol c;
    c.kind = PublicColKind::EXPLICIT_FP;
    c.label = std::move(label);
    c.full_shape = std::move(full_shape);
    c.kept_axes = std::move(kept_axes);
    c.explicit_fp_data = std::move(data);
    ARCHZKP_CHECK(c.explicit_fp_data.size() == c.sub_size());
    return c;
}

uint64_t PublicCol::sub_size() const {
    ARCHZKP_CHECK(kind != PublicColKind::UNINITIALIZED);
    if (kind == PublicColKind::CONST_FP || kind == PublicColKind::CONST_EXT) return 1ULL;
    if (kept_axes.empty()) return product_shape(full_shape);
    uint64_t prod = 1ULL;
    for (uint32_t ax : kept_axes) {
        ARCHZKP_CHECK(ax < full_shape.size());
        prod *= static_cast<uint64_t>(full_shape[ax]);
    }
    return prod;
}

uint64_t PublicCol::bit_dep_mask() const {
    ARCHZKP_CHECK(kind != PublicColKind::UNINITIALIZED);
    const bool is_const = (kind == PublicColKind::CONST_FP || kind == PublicColKind::CONST_EXT);
    return compute_bit_dependency_mask(full_shape, kept_axes, is_const);
}

namespace {

inline const std::vector<Fp>& cached_lut_fn_val_fp() {
    static const std::vector<Fp> tbl = []() {
        const auto& luts = PublicLuts::instance();
        std::vector<Fp> vals(luts.t_fn_out.size());
        for (size_t i = 0; i < vals.size(); ++i) {
            vals[i] = Fp::from_signed(luts.t_fn_out[i]);
        }
        return vals;
    }();
    return tbl;
}

inline const std::vector<Fp>& cached_lut_norm_scale_fp() {
    static const std::vector<Fp> tbl = []() {
        const auto& luts = PublicLuts::instance();
        std::vector<Fp> vals(T_NORM_SCALE_MAX_DIM);
        for (uint32_t i = 0; i < T_NORM_SCALE_MAX_DIM; ++i) {
            vals[i] = Fp(luts.t_norm_scale[i + 1U]);
        }
        return vals;
    }();
    return tbl;
}

}  // namespace

ExtField PublicCol::eval_at_point(std::span<const ExtField> full_pt) const {
    ARCHZKP_CHECK(kind != PublicColKind::UNINITIALIZED);
    if (kind == PublicColKind::CONST_FP) return ExtField(const_fp_val);
    if (kind == PublicColKind::CONST_EXT) return const_ext_val;

    const auto sub_pt = kept_axes.empty() ? std::vector<ExtField>(full_pt.begin(), full_pt.end())
                                          : slice_broadcast_point(full_pt, full_shape, kept_axes);
    switch (kind) {
        case PublicColKind::PHYSICAL_INDEX:
        case PublicColKind::LUT_U16:
            return linear_index_mle(sub_pt);
        case PublicColKind::FIRST_ROW:
            return first_row_indicator_mle(sub_pt);
        case PublicColKind::EQ_POINT:
            return eq_at_points(target_point, sub_pt);
        case PublicColKind::SCALED_EQ_POINT:
            return const_ext_val * eq_at_points(target_point, sub_pt);
        case PublicColKind::SCALED_EQ_POINT_MSB_PAIR: {
            ARCHZKP_CHECK(!full_pt.empty());
            const ExtField r_msb = full_pt.back();
            const ExtField w_msb = (ExtField::one() - r_msb) * const_ext_val + r_msb * pair_ext_val;
            return w_msb * eq_at_points(target_point, sub_pt);
        }
        case PublicColKind::CAUSAL_GE: {
            ARCHZKP_CHECK(sub_pt.size() % 2 == 0);
            const size_t half = sub_pt.size() / 2;
            const std::span<const ExtField> pt_j(sub_pt.data(), half);
            const std::span<const ExtField> pt_t(sub_pt.data() + half, half);
            return causal_ge_mle(pt_t, pt_j);
        }
        case PublicColKind::LUT_FN_VAL:
            return mle_eval_fp(cached_lut_fn_val_fp(), sub_pt);
        case PublicColKind::LUT_NORM_DIM:
            return linear_index_mle(sub_pt) + ExtField::one();
        case PublicColKind::LUT_NORM_SCALE:
            return mle_eval_fp(cached_lut_norm_scale_fp(), sub_pt);
        case PublicColKind::EXPLICIT_FP:
            return mle_eval_fp(explicit_fp_data, sub_pt);
        default:
            throw std::invalid_argument("Unsupported PublicColKind");
    }
}

std::vector<Fp> PublicCol::materialize_sub_fp() const {
    ARCHZKP_CHECK(is_base_field());
    const size_t sz = static_cast<size_t>(sub_size());
    switch (kind) {
        case PublicColKind::CONST_FP:
            return {const_fp_val};
        case PublicColKind::PHYSICAL_INDEX:
        case PublicColKind::LUT_U16: {
            std::vector<Fp> out(sz);
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (sz >= 16384)
#endif
            for (int64_t i = 0; i < static_cast<int64_t>(sz); ++i) {
                out[static_cast<size_t>(i)] = Fp::from_raw_unchecked(static_cast<uint64_t>(i));
            }
            return out;
        }
        case PublicColKind::FIRST_ROW: {
            std::vector<Fp> out(sz, Fp::zero());
            if (!out.empty()) out[0] = Fp::one();
            return out;
        }
        case PublicColKind::CAUSAL_GE: {
            const size_t t_dim = 1ULL << (log2_exact_u64(sz) / 2U);
            std::vector<Fp> out(sz, Fp::zero());
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (sz >= 16384)
#endif
            for (int64_t ti = 0; ti < static_cast<int64_t>(t_dim); ++ti) {
                const size_t t = static_cast<size_t>(ti);
                for (size_t j = 0; j <= t; ++j) out[t * t_dim + j] = Fp::one();
            }
            return out;
        }
        case PublicColKind::LUT_FN_VAL:
            return cached_lut_fn_val_fp();
        case PublicColKind::LUT_NORM_DIM: {
            std::vector<Fp> out(T_NORM_SCALE_MAX_DIM);
            for (uint32_t i = 0; i < T_NORM_SCALE_MAX_DIM; ++i) out[i] = Fp::from_raw_unchecked(i + 1ULL);
            return out;
        }
        case PublicColKind::LUT_NORM_SCALE:
            return cached_lut_norm_scale_fp();
        case PublicColKind::EXPLICIT_FP:
            return explicit_fp_data;
        default:
            throw std::invalid_argument("PublicCol::materialize_sub_fp invalid kind");
    }
}

std::vector<ExtField> PublicCol::materialize_sub_ext() const {
    ARCHZKP_CHECK(kind != PublicColKind::UNINITIALIZED);
    if (kind == PublicColKind::CONST_EXT) return {const_ext_val};
    if (kind == PublicColKind::EQ_POINT || kind == PublicColKind::SCALED_EQ_POINT_MSB_PAIR) {
        return build_eq_table(target_point);
    }
    if (kind == PublicColKind::SCALED_EQ_POINT) {
        auto out = build_eq_table(target_point);
        if (const_ext_val != ExtField::one()) {
            const ExtField sc = const_ext_val;
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (out.size() >= 16384)
#endif
            for (int64_t i = 0; i < static_cast<int64_t>(out.size()); ++i) {
                out[static_cast<size_t>(i)] *= sc;
            }
        }
        return out;
    }
    const auto fp_vec = materialize_sub_fp();
    std::vector<ExtField> out(fp_vec.size());
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (fp_vec.size() >= 16384)
#endif
    for (int64_t i = 0; i < static_cast<int64_t>(fp_vec.size()); ++i) {
        out[static_cast<size_t>(i)] = ExtField(fp_vec[static_cast<size_t>(i)]);
    }
    return out;
}

void PublicCol::absorb_into(Transcript& tr, std::string_view prefix) const {
    ARCHZKP_CHECK(kind != PublicColKind::UNINITIALIZED);
    const auto lbl_bytes = std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(label.data()), label.size());
    if (prefix.size() <= 96ULL) {
        StackLabel sl;
        auto mk = [&](std::string_view suf) -> std::string_view {
            sl.clear();
            sl.append(prefix);
            sl.append(suf);
            return sl.view();
        };
        auto mk_idx = [&](std::string_view suf, size_t idx) -> std::string_view {
            sl.clear();
            sl.append(prefix);
            sl.append(suf);
            sl.append_u64(idx);
            return sl.view();
        };
        tr.absorb_u64(mk("/kind"), static_cast<uint64_t>(kind));
        tr.absorb_bytes(mk("/lbl"), lbl_bytes);
        tr.absorb_u64(mk("/ndim"), full_shape.size());
        for (size_t i = 0; i < full_shape.size(); ++i) tr.absorb_u64(mk_idx("/d", i), full_shape[i]);
        tr.absorb_u64(mk("/nkept"), kept_axes.size());
        for (size_t i = 0; i < kept_axes.size(); ++i) tr.absorb_u64(mk_idx("/k", i), kept_axes[i]);
        if (kind == PublicColKind::CONST_FP) {
            tr.absorb_fp(mk("/cfp"), const_fp_val);
        } else if (kind == PublicColKind::CONST_EXT) {
            tr.absorb_ext(mk("/cext"), const_ext_val);
        } else if (kind == PublicColKind::EQ_POINT) {
            tr.absorb_ext_vec(mk("/tpt"), target_point);
        } else if (kind == PublicColKind::SCALED_EQ_POINT) {
            tr.absorb_ext_vec(mk("/tpt"), target_point);
            tr.absorb_ext(mk("/scale"), const_ext_val);
        } else if (kind == PublicColKind::SCALED_EQ_POINT_MSB_PAIR) {
            tr.absorb_ext_vec(mk("/tpt"), target_point);
            tr.absorb_ext(mk("/scale0"), const_ext_val);
            tr.absorb_ext(mk("/scale1"), pair_ext_val);
        } else if (kind == PublicColKind::EXPLICIT_FP) {
            tr.absorb_fp_vec(mk("/exp"), explicit_fp_data);
        }
        return;
    }
    const std::string p(prefix);
    tr.absorb_u64(p + "/kind", static_cast<uint64_t>(kind));
    tr.absorb_bytes(p + "/lbl", lbl_bytes);
    tr.absorb_u64(p + "/ndim", full_shape.size());
    for (size_t i = 0; i < full_shape.size(); ++i) tr.absorb_u64(p + "/d" + std::to_string(i), full_shape[i]);
    tr.absorb_u64(p + "/nkept", kept_axes.size());
    for (size_t i = 0; i < kept_axes.size(); ++i) tr.absorb_u64(p + "/k" + std::to_string(i), kept_axes[i]);
    if (kind == PublicColKind::CONST_FP) {
        tr.absorb_fp(p + "/cfp", const_fp_val);
    } else if (kind == PublicColKind::CONST_EXT) {
        tr.absorb_ext(p + "/cext", const_ext_val);
    } else if (kind == PublicColKind::EQ_POINT) {
        tr.absorb_ext_vec(p + "/tpt", target_point);
    } else if (kind == PublicColKind::SCALED_EQ_POINT) {
        tr.absorb_ext_vec(p + "/tpt", target_point);
        tr.absorb_ext(p + "/scale", const_ext_val);
    } else if (kind == PublicColKind::SCALED_EQ_POINT_MSB_PAIR) {
        tr.absorb_ext_vec(p + "/tpt", target_point);
        tr.absorb_ext(p + "/scale0", const_ext_val);
        tr.absorb_ext(p + "/scale1", pair_ext_val);
    } else if (kind == PublicColKind::EXPLICIT_FP) {
        tr.absorb_fp_vec(p + "/exp", explicit_fp_data);
    }
}

// ============================================================================
// GPU RPN ZeroCheck Bytecode Validator & Host Reference Evaluator
// ============================================================================

bool validate_gpu_poly_prog(std::span<const GpuPolyInst> prog,
                            size_t n_priv,
                            size_t n_pub,
                            uint32_t* max_stack_out) noexcept {
    if (prog.empty() || prog.size() > 256U) return false;
    uint32_t sp = 0U;
    uint32_t max_sp = 0U;
    uint32_t tmp_written = 0U;

    for (const auto& inst : prog) {
        switch (inst.op) {
            case GpuPolyOp::LOAD_PRIV:
                if (inst.arg >= n_priv || sp >= 8U) return false;
                ++sp;
                break;
            case GpuPolyOp::LOAD_PUB:
                if (inst.arg >= n_pub || sp >= 8U) return false;
                ++sp;
                break;
            case GpuPolyOp::CONST_EXT:
            case GpuPolyOp::CONST_FP:
                if (sp >= 8U) return false;
                ++sp;
                break;
            case GpuPolyOp::ADD:
            case GpuPolyOp::SUB:
            case GpuPolyOp::MUL:
            case GpuPolyOp::HORNER_STEP:
                if (sp < 2U) return false;
                --sp;
                break;
            case GpuPolyOp::NEG:
            case GpuPolyOp::SQUARE:
            case GpuPolyOp::ONE_MINUS:
            case GpuPolyOp::SCALE_FP:
            case GpuPolyOp::ADD_FP:
                if (sp < 1U) return false;
                break;
            case GpuPolyOp::DUP:
                if (sp < 1U || sp >= 8U) return false;
                ++sp;
                break;
            case GpuPolyOp::SWAP:
                if (sp < 2U) return false;
                break;
            case GpuPolyOp::STORE_TMP:
                if (sp < 1U || inst.arg >= 4U) return false;
                --sp;
                tmp_written |= (1U << inst.arg);
                break;
            case GpuPolyOp::LOAD_TMP:
                if (inst.arg >= 4U || ((tmp_written & (1U << inst.arg)) == 0U) || sp >= 8U) return false;
                ++sp;
                break;
            default:
                return false;
        }
        if (sp > max_sp) max_sp = sp;
    }
    if (sp != 1U) return false;
    if (max_stack_out != nullptr) *max_stack_out = max_sp;
    return true;
}

ExtField eval_gpu_poly_prog_ext(std::span<const GpuPolyInst> prog,
                                const ExtField* priv,
                                const ExtField* pub) {
    std::array<ExtField, 8> st{};
    std::array<ExtField, 4> tmps{};
    uint32_t sp = 0U;

    for (const auto& inst : prog) {
        switch (inst.op) {
            case GpuPolyOp::LOAD_PRIV:
                st[sp++] = priv[inst.arg];
                break;
            case GpuPolyOp::LOAD_PUB:
                st[sp++] = pub[inst.arg];
                break;
            case GpuPolyOp::CONST_EXT:
                st[sp++] = inst.imm;
                break;
            case GpuPolyOp::CONST_FP:
                st[sp++] = ExtField(inst.imm.c0);
                break;
            case GpuPolyOp::ADD: {
                const ExtField b = st[--sp];
                st[sp - 1U] += b;
                break;
            }
            case GpuPolyOp::SUB: {
                const ExtField b = st[--sp];
                st[sp - 1U] -= b;
                break;
            }
            case GpuPolyOp::MUL: {
                const ExtField b = st[--sp];
                st[sp - 1U] *= b;
                break;
            }
            case GpuPolyOp::NEG:
                st[sp - 1U] = -st[sp - 1U];
                break;
            case GpuPolyOp::DUP:
                st[sp] = st[sp - 1U];
                ++sp;
                break;
            case GpuPolyOp::SWAP:
                std::swap(st[sp - 1U], st[sp - 2U]);
                break;
            case GpuPolyOp::SQUARE:
                st[sp - 1U] = st[sp - 1U] * st[sp - 1U];
                break;
            case GpuPolyOp::ONE_MINUS:
                st[sp - 1U] = ExtField::one() - st[sp - 1U];
                break;
            case GpuPolyOp::SCALE_FP:
                st[sp - 1U] = st[sp - 1U] * inst.imm.c0;
                break;
            case GpuPolyOp::ADD_FP:
                st[sp - 1U].c0 += inst.imm.c0;
                break;
            case GpuPolyOp::HORNER_STEP: {
                const ExtField rel = st[--sp];
                st[sp - 1U] = st[sp - 1U] * inst.imm + rel;
                break;
            }
            case GpuPolyOp::STORE_TMP:
                tmps[inst.arg] = st[--sp];
                break;
            case GpuPolyOp::LOAD_TMP:
                st[sp++] = tmps[inst.arg];
                break;
        }
    }
    ARCHZKP_CHECK(sp == 1U);
    return st[0];
}

// ============================================================================
// ZeroCheckProof Serialization
// ============================================================================

void ZeroCheckProof::serialize(BinaryWriter& w) const {
    ARCHZKP_CHECK(round_scalars.size() == static_cast<size_t>(num_vars) * static_cast<size_t>(degree));
    ARCHZKP_CHECK(y_coeffs.size() == static_cast<size_t>(priv_degree));
    ARCHZKP_CHECK(end_values.size() == static_cast<size_t>(num_end_values));
    write_ext_le(w, hs);
    for (const auto& e : round_scalars) write_ext_le(w, e);
    for (const auto& e : y_coeffs) write_ext_le(w, e);
    for (const auto& e : end_values) write_ext_le(w, e);
}

ZeroCheckProof ZeroCheckProof::deserialize(BinaryReader& r,
                                           ZeroCheckMode mode,
                                           uint32_t num_vars,
                                           uint32_t degree,
                                           uint32_t priv_degree,
                                           uint32_t num_end_values) {
    if (num_vars > 56U || degree < 1U || degree > 3U || priv_degree > 3U || num_end_values > 1024U) {
        throw std::invalid_argument("ZeroCheckProof::deserialize parameter out of bounds");
    }
    ZeroCheckProof p;
    p.mode = mode;
    p.num_vars = num_vars;
    p.degree = degree;
    p.priv_degree = priv_degree;
    p.num_end_values = num_end_values;
    p.hs = read_ext_canonical(r);
    p.round_scalars.resize(static_cast<size_t>(num_vars) * static_cast<size_t>(degree));
    for (auto& e : p.round_scalars) e = read_ext_canonical(r);
    p.y_coeffs.resize(priv_degree);
    for (auto& e : p.y_coeffs) e = read_ext_canonical(r);
    p.end_values.resize(num_end_values);
    for (auto& e : p.end_values) e = read_ext_canonical(r);
    return p;
}

// ============================================================================
// Delayed-Extension Gruen ZeroCheck (Prover & Verifier)
// ============================================================================

std::pair<ZeroCheckProof, ZeroCheckOutput> prove_gruen_zerocheck(
    std::string_view stmt_id,
    ZeroCheckMode mode,
    std::span<const uint32_t> full_shape,
    std::span<const PcsColRef> priv_cols,
    std::span<const PublicCol> pub_cols,
    const PointwisePolyCallback& poly,
    ProverPcsSession& pcs,
    Transcript& tr,
    const LinearForm* start_form_opt,
    std::span<const ExtField> tau_given,
    std::span<const VirtualExtColData> virtual_cols,
    JaggedTreeClaimSink* jagged_sink) {
    uint32_t ell = 0U;
    validate_zerocheck_inputs(mode, full_shape, priv_cols, pub_cols, poly, start_form_opt, tau_given, ell);
    const bool is_eq_mode = (mode == ZeroCheckMode::POINTWISE || mode == ZeroCheckMode::EQ_EVAL);
    const uint32_t d = poly.degree;
    const uint32_t d_y = poly.priv_degree;
    const uint32_t n_end = (d_y > 0U) ? static_cast<uint32_t>(priv_cols.size()) : 0U;

    // Bind statement metadata into Transcript
    const std::string sid(stmt_id);
    tr.absorb_bytes("zc/stmt", std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(sid.data()), sid.size()));
    tr.absorb_u64("zc/mode", static_cast<uint64_t>(mode));
    tr.absorb_u64("zc/ell", ell);
    tr.absorb_u64("zc/deg", d);
    tr.absorb_u64("zc/pdeg", d_y);
    tr.absorb_u64("zc/npriv", priv_cols.size());
    for (size_t i = 0; i < priv_cols.size(); ++i) priv_cols[i].absorb_into(tr, "zc/p" + std::to_string(i));
    tr.absorb_u64("zc/npub", pub_cols.size());
    for (size_t i = 0; i < pub_cols.size(); ++i) pub_cols[i].absorb_into(tr, "zc/b" + std::to_string(i));
    absorb_zc_roots_and_start_form(tr, pcs, priv_cols, start_form_opt);

    std::vector<ExtField> tau;
    if (mode == ZeroCheckMode::POINTWISE) {
        tau = tr.squeeze_ext_vec("zc/tau", ell);
    } else if (mode == ZeroCheckMode::EQ_EVAL) {
        ARCHZKP_CHECK(tau_given.size() == ell);
        tau.assign(tau_given.begin(), tau_given.end());
        tr.absorb_ext_vec("zc/tau_given", tau);
    }

    // Allocate shared periodic mask slots for U(X_0..X_{l-1}, Y) and for masked end values
    const size_t u_slots_cnt = ZkHidingPoly::total_slots(ell, d, d_y);
    const uint32_t u_slot_base = pcs.alloc_mask_slots(u_slots_cnt);
    const uint32_t end_slot_base = (n_end > 0U) ? pcs.alloc_mask_slots(n_end) : 0U;

    ZkHidingPoly hpoly;
    hpoly.is_eq_mode = is_eq_mode;
    hpoly.num_vars = ell;
    hpoly.degree = d;
    hpoly.priv_degree = d_y;
    hpoly.slot_base = u_slot_base;
    hpoly.m.resize(u_slots_cnt);
    for (size_t i = 0; i < u_slots_cnt; ++i) {
        hpoly.m[i] = pcs.get_mask_value(u_slot_base + static_cast<uint32_t>(i));
    }

    // Compute pub(C) and diff_c = pub(C) - C (pure linear form in mask slots / tables / bilinear terms)
    ExtField pub_c = ExtField::zero();
    ExtField diff_pub_minus_c = ExtField::zero();
    if (start_form_opt != nullptr) {
        pub_c = start_form_opt->public_part();
        // pub(C) - C = -sum(mask_terms) - sum(table_terms) - sum(bilinear_terms)
        for (const auto& [slot, coeff] : start_form_opt->mask_terms) {
            diff_pub_minus_c -= coeff * pcs.get_mask_value(slot);
        }
        for (const auto& tm : start_form_opt->table_terms) {
            if (jagged_sink != nullptr && tm.tree_idx == jagged_sink->tree_idx) {
                diff_pub_minus_c -= tm.coeff * jagged_sink->eval_logical_mle(tm.table_id, tm.point);
            } else {
                diff_pub_minus_c -= tm.coeff * pcs.tree(tm.tree_idx).eval_table_mle(tm.table_id, tm.point);
            }
        }
        for (const auto& bm : start_form_opt->bilinear_terms) {
            diff_pub_minus_c -= bm.coeff * eval_bilinear_start(pcs.tree(bm.tree_idx), bm, pcs.prefer_cuda());
        }
    }

    ZeroCheckProof prf;
    prf.mode = mode;
    prf.num_vars = ell;
    prf.degree = d;
    prf.priv_degree = d_y;
    prf.num_end_values = n_end;
    prf.hs = hpoly.compute_hs(tau);
    prf.round_scalars.resize(static_cast<size_t>(ell) * static_cast<size_t>(d));

    tr.absorb_ext("zc/hs", prf.hs);
    const ExtField eps = squeeze_ext_nonzero(tr, "zc/eps");
    ExtField cur = prf.hs + eps * pub_c;

    // Prepare compact (lazy-broadcast!) column masks & resolve optional GPU RPN bytecode
    const size_t n_priv = priv_cols.size();
    const size_t n_pub = pub_cols.size();
    std::vector<uint64_t> priv_masks(n_priv);
    std::vector<uint64_t> pub_masks(n_pub);
    for (size_t i = 0; i < n_priv; ++i) priv_masks[i] = priv_cols[i].bit_dep_mask();
    for (size_t i = 0; i < n_pub; ++i) pub_masks[i] = pub_cols[i].bit_dep_mask();

    std::vector<ExtField> gammas(ell);
    ExtField prefix_u = ExtField::zero();
    ExtField prod_gamma = ExtField::one();
    std::vector<ExtField> end_priv_vals(n_priv);
    std::vector<ExtField> end_pub_vals(n_pub);

    auto finish_round_transcript = [&](uint32_t r, const std::array<ExtField, 4>& f_ev) -> ExtField {
        ExtField gamma_r = ExtField::zero();
        if (is_eq_mode) {
            if (r == 0U) {
                const ExtField actual_claim = (ExtField::one() - tau[0]) * f_ev[0] + tau[0] * f_ev[1];
                const ExtField expected_claim = pub_c - diff_pub_minus_c;
                if (actual_claim != expected_claim) {
                    throw std::runtime_error("Honest prover Gruen ZeroCheck witness violation in " + sid);
                }
            }
            std::array<ExtField, 4> c_mono{};
            evals_to_monomial_coeffs(std::span<const ExtField>(f_ev.data(), d + 1U),
                                     std::span<ExtField>(c_mono.data(), d + 1U));
            ExtField sum_g = ExtField::zero();
            for (uint32_t k = 1U; k <= d; ++k) {
                const ExtField gk = hpoly.u_spatial(r, k) + eps * c_mono[k];
                prf.round_scalars[static_cast<size_t>(r) * d + (k - 1U)] = gk;
                sum_g += gk;
                tr.absorb_ext("zc/r" + std::to_string(r) + "_g" + std::to_string(k), gk);
            }
            const ExtField g0 = cur - tau[r] * sum_g;
            gamma_r = tr.squeeze_ext("zc/g" + std::to_string(r));
            gammas[r] = gamma_r;

            ExtField next_cur = prf.round_scalars[static_cast<size_t>(r) * d + (d - 1U)];
            for (int k = static_cast<int>(d) - 2; k >= 0; --k) {
                next_cur = next_cur * gamma_r + prf.round_scalars[static_cast<size_t>(r) * d + static_cast<size_t>(k)];
            }
            cur = next_cur * gamma_r + g0;
        } else {
            std::array<ExtField, 4> u_ev{};
            hpoly.plain_round_evals(r, prefix_u, std::span<ExtField>(u_ev.data(), d + 1U));
            const ExtField shift_k = eps * diff_pub_minus_c * prod_gamma;
            std::array<ExtField, 4> h_ev{};
            for (uint32_t k = 0U; k <= d; ++k) {
                h_ev[k] = u_ev[k] + eps * f_ev[k] + shift_k * Fp::from_raw_unchecked(k);
            }
            ARCHZKP_CHECK(h_ev[0] + h_ev[1] == cur);

            prf.round_scalars[static_cast<size_t>(r) * d + 0U] = h_ev[0];
            tr.absorb_ext("zc/r" + std::to_string(r) + "_h0", h_ev[0]);
            for (uint32_t k = 2U; k <= d; ++k) {
                prf.round_scalars[static_cast<size_t>(r) * d + (k - 1U)] = h_ev[k];
                tr.absorb_ext("zc/r" + std::to_string(r) + "_h" + std::to_string(k), h_ev[k]);
            }

            gamma_r = tr.squeeze_ext("zc/g" + std::to_string(r));
            gammas[r] = gamma_r;
            cur = eval_univariate_from_evals(std::span<const ExtField>(h_ev.data(), d + 1U), gamma_r);
            prefix_u = prefix_u * gamma_r + hpoly.eval_u_spatial_at(r, gamma_r);
            prod_gamma *= gamma_r;
        }
        return gamma_r;
    };

    bool ran_gpu_session = false;
#if defined(ARCHZKP_CUDA_ENABLED)
    if (ell >= 10U && pcs.prefer_cuda() &&
        n_priv <= cuda::CudaZeroCheckSession::kMaxPrivCols &&
        n_pub <= cuda::CudaZeroCheckSession::kMaxPubCols &&
        is_cuda_available()) {
        std::vector<GpuPolyInst> auto_prog;
        std::span<const GpuPolyInst> eff_prog;
        if (!poly.gpu_prog.empty()) {
            if (verify_gpu_prog_matches_callback(poly.gpu_prog, poly, n_priv, n_pub, 2)) {
                eff_prog = poly.gpu_prog;
            }
        } else {
            auto_prog = try_build_auto_gpu_prog(poly, n_priv, n_pub);
            eff_prog = auto_prog;
        }

        if (!eff_prog.empty()) {
            std::vector<cuda::GpuZeroCheckColInput> gpu_priv(n_priv);
            std::vector<cuda::GpuZeroCheckColInput> gpu_pub(n_pub);
            std::vector<AlignedFpBuffer> jagged_priv_owned(n_priv);
            std::vector<std::vector<Fp>> pub_fp_owned(n_pub);
            std::vector<std::vector<ExtField>> pub_ext_owned(n_pub);

            size_t virt_cursor = 0;
            for (size_t i = 0; i < n_priv; ++i) {
                gpu_priv[i].bit_dep_mask = priv_masks[i];
                const uint32_t sub_bits = static_cast<uint32_t>(std::popcount(priv_masks[i]));
                const uint64_t expected_sub_sz = 1ULL << sub_bits;
                if (priv_cols[i].is_virtual) {
                    ARCHZKP_CHECK(virt_cursor < virtual_cols.size());
                    const auto& vc = virtual_cols[virt_cursor++];
                    if (vc.compact_fp.source != nullptr) {
                        ARCHZKP_CHECK(vc.data.empty() && vc.fp_data.empty() && vc.device_fp_data.empty());
                        gpu_priv[i].is_fp = true;
                        gpu_priv[i].compact_fp = vc.compact_fp;
                    } else if (!vc.device_fp_data.empty()) {
                        ARCHZKP_CHECK(vc.data.empty() && vc.fp_data.empty() && vc.device_fp_data.size() == expected_sub_sz);
                        gpu_priv[i].is_fp = true;
                        gpu_priv[i].device_fp_data = vc.device_fp_data;
                    } else if (!vc.fp_data.empty()) {
                        ARCHZKP_CHECK(vc.data.empty() && vc.fp_data.size() == expected_sub_sz);
                        gpu_priv[i].is_fp = true;
                        gpu_priv[i].fp_data = vc.fp_data;
                    } else {
                        ARCHZKP_CHECK(vc.data.size() == expected_sub_sz);
                        gpu_priv[i].is_fp = false;
                        gpu_priv[i].ext_data = vc.data;
                    }
                } else if (!priv_cols[i].is_ext) {
                    const auto& ref = priv_cols[i];
                    const bool jagged = jagged_sink != nullptr && ref.tree_idx == jagged_sink->tree_idx;
                    gpu_priv[i].is_fp = true;
                    const auto compact = col_compact_range(ref, sub_bits, pcs, jagged_sink);
                    if (compact.source != nullptr) {
                        gpu_priv[i].compact_fp = compact;
                    } else if (jagged) {
                        const auto raw = jagged_sink->raw_slice_fp(ref.table_id);
                        const auto& entry = jagged_sink->logical_tables[ref.table_id];
                        const bool strided = entry.num_rows_2d > 0 && sub_bits == entry.log2_domain_2d &&
                            entry.row_len_2d != (1ULL << entry.log2_col_2d);
                        if (raw.size() == expected_sub_sz && !strided) {
                            gpu_priv[i].fp_data = raw;
                        } else {
                            jagged_priv_owned[i] = jagged_sink->materialize_padded_fp_aligned(ref.table_id, sub_bits);
                            gpu_priv[i].fp_data = jagged_priv_owned[i].span();
                        }
                    } else {
                        const auto sp = table_span_fp(pcs.tree(ref.tree_idx), ref.table_id);
                        ARCHZKP_CHECK(sp.size() == expected_sub_sz);
                        gpu_priv[i].fp_data = sp;
                    }
                } else {
                    const auto sp = table_span_ext(pcs.tree(priv_cols[i].tree_idx), priv_cols[i].table_id);
                    ARCHZKP_CHECK(sp.size() == expected_sub_sz);
                    gpu_priv[i].is_fp = false;
                    gpu_priv[i].ext_data = sp;
                }
            }
            ARCHZKP_CHECK(virt_cursor == virtual_cols.size());

            for (size_t i = 0; i < n_pub; ++i) {
                gpu_pub[i].bit_dep_mask = pub_masks[i];
                const uint64_t expected_sub_sz = 1ULL << static_cast<uint32_t>(std::popcount(pub_masks[i]));
                if (pub_cols[i].kind == PublicColKind::EQ_POINT) {
                    gpu_pub[i].is_gpu_eq_point = true;
                    gpu_pub[i].eq_target_point = pub_cols[i].target_point;
                    gpu_pub[i].is_fp = false;
                } else if (pub_cols[i].is_base_field()) {
                    pub_fp_owned[i] = pub_cols[i].materialize_sub_fp();
                    ARCHZKP_CHECK(pub_fp_owned[i].size() == expected_sub_sz);
                    gpu_pub[i].is_fp = true;
                    gpu_pub[i].fp_data = pub_fp_owned[i];
                } else {
                    pub_ext_owned[i] = pub_cols[i].materialize_sub_ext();
                    ARCHZKP_CHECK(pub_ext_owned[i].size() == expected_sub_sz);
                    gpu_pub[i].is_fp = false;
                    gpu_pub[i].ext_data = pub_ext_owned[i];
                }
            }

            const uint32_t zc_sr = cuda::CudaZeroCheckSession::select_stream_rounds(
                ell, gpu_priv, gpu_pub, cuda::cuda_iop_effective_free_vram_bytes());
            if (zc_sr != UINT32_MAX) {
                std::vector<std::vector<ExtField>> tail_priv_ext, tail_pub_ext;
                uint32_t r_handoff = ell;
                {
                    cuda::CudaZeroCheckSession gpu_sess(ell, d, is_eq_mode, gpu_priv, gpu_pub, eff_prog, tau, zc_sr);
                    const uint32_t eff_sr = gpu_sess.stream_rounds();
                    r_handoff = (ell > 10U) ? std::max<uint32_t>(ell - 10U, eff_sr) : ell;
                    if (eff_sr == 0U) {
                        // Release temporary host public vectors immediately when fully GPU-resident
                        pub_fp_owned.clear();
                        pub_ext_owned.clear();
                    }

                    for (uint32_t r = 0; r < r_handoff; ++r) {
                        std::array<ExtField, 4> f_ev{};
                        gpu_sess.eval_round_gpu_eq(r, f_ev);
                        const ExtField gamma_r = finish_round_transcript(r, f_ev);
                        gpu_sess.fold_round(r, gamma_r);
                        if (eff_sr > 0U && r + 1U == eff_sr) {
                            pub_fp_owned.clear();
                            pub_ext_owned.clear();
                        }
                    }
                    if (r_handoff == ell) {
                        gpu_sess.fetch_endpoints(end_priv_vals, end_pub_vals);
                    } else {
                        gpu_sess.download_state(tail_priv_ext, tail_pub_ext);
                    }
                }
                if (r_handoff < ell) {
                    std::vector<ExtField> pv_buf(n_priv), pv_step(n_priv);
                    std::vector<ExtField> bv_buf(n_pub), bv_step(n_pub);
                    for (uint32_t r = r_handoff; r < ell; ++r) {
                        const uint32_t rem = ell - 1U - r;
                        const size_t half_dom = size_t(1) << rem;
                        const uint64_t full_rem_mask = (rem == 64U) ? ~0ULL : ((1ULL << rem) - 1ULL);
                        std::vector<ExtField> eq_tbl;
                        if (is_eq_mode) {
                            eq_tbl = build_eq_table(std::span<const ExtField>(tau).subspan(r + 1U, rem));
                        }
                        std::array<ExtField, 4> f_ev = {
                            ExtField::zero(), ExtField::zero(), ExtField::zero(), ExtField::zero()};
                        for (size_t xi = 0; xi < half_dom; ++xi) {
                            const uint64_t x = static_cast<uint64_t>(xi);
                            const ExtField w = is_eq_mode ? eq_tbl[xi] : ExtField::one();
                            for (size_t c = 0; c < n_priv; ++c) {
                                const uint64_t m_cur = priv_masks[c] >> r;
                                const uint64_t m_shift = m_cur >> 1U;
                                const uint64_t cidx = (m_shift == full_rem_mask) ? x
                                                      : ((m_shift == 0ULL) ? 0ULL : compact_bits(x, m_shift));
                                if ((m_cur & 1ULL) != 0ULL) {
                                    const ExtField v0 = tail_priv_ext[c][static_cast<size_t>(2ULL * cidx)];
                                    const ExtField v1 = tail_priv_ext[c][static_cast<size_t>(2ULL * cidx + 1ULL)];
                                    pv_buf[c] = v0;
                                    pv_step[c] = v1 - v0;
                                } else {
                                    pv_buf[c] = tail_priv_ext[c][static_cast<size_t>(cidx)];
                                    pv_step[c] = ExtField::zero();
                                }
                            }
                            for (size_t c = 0; c < n_pub; ++c) {
                                const uint64_t m_cur = pub_masks[c] >> r;
                                const uint64_t m_shift = m_cur >> 1U;
                                const uint64_t cidx = (m_shift == full_rem_mask) ? x
                                                      : ((m_shift == 0ULL) ? 0ULL : compact_bits(x, m_shift));
                                if ((m_cur & 1ULL) != 0ULL) {
                                    const ExtField v0 = tail_pub_ext[c][static_cast<size_t>(2ULL * cidx)];
                                    const ExtField v1 = tail_pub_ext[c][static_cast<size_t>(2ULL * cidx + 1ULL)];
                                    bv_buf[c] = v0;
                                    bv_step[c] = v1 - v0;
                                } else {
                                    bv_buf[c] = tail_pub_ext[c][static_cast<size_t>(cidx)];
                                    bv_step[c] = ExtField::zero();
                                }
                            }
                            for (uint32_t k = 0U; k <= d; ++k) {
                                const ExtField val = poly.eval_ext(pv_buf.data(), bv_buf.data());
                                f_ev[k] += is_eq_mode ? (w * val) : val;
                                if (k < d) {
                                    for (size_t c = 0; c < n_priv; ++c) pv_buf[c] += pv_step[c];
                                    for (size_t c = 0; c < n_pub; ++c) bv_buf[c] += bv_step[c];
                                }
                            }
                        }
                        const ExtField gamma_r = finish_round_transcript(r, f_ev);
                        for (size_t c = 0; c < n_priv; ++c) {
                            if (((priv_masks[c] >> r) & 1ULL) != 0ULL) {
                                const size_t nh = tail_priv_ext[c].size() >> 1;
                                for (size_t i = 0; i < nh; ++i) {
                                    tail_priv_ext[c][i] =
                                        tail_priv_ext[c][2 * i] +
                                        gamma_r * (tail_priv_ext[c][2 * i + 1] - tail_priv_ext[c][2 * i]);
                                }
                                tail_priv_ext[c].resize(nh);
                            }
                        }
                        for (size_t c = 0; c < n_pub; ++c) {
                            if (((pub_masks[c] >> r) & 1ULL) != 0ULL) {
                                const size_t nh = tail_pub_ext[c].size() >> 1;
                                for (size_t i = 0; i < nh; ++i) {
                                    tail_pub_ext[c][i] =
                                        tail_pub_ext[c][2 * i] +
                                        gamma_r * (tail_pub_ext[c][2 * i + 1] - tail_pub_ext[c][2 * i]);
                                }
                                tail_pub_ext[c].resize(nh);
                            }
                        }
                    }
                    for (size_t c = 0; c < n_priv; ++c) {
                        ARCHZKP_CHECK(tail_priv_ext[c].size() == 1);
                        end_priv_vals[c] = tail_priv_ext[c][0];
                    }
                    for (size_t c = 0; c < n_pub; ++c) {
                        ARCHZKP_CHECK(tail_pub_ext[c].size() == 1);
                        end_pub_vals[c] = tail_pub_ext[c][0];
                    }
                }
                ran_gpu_session = true;
            }
        }
    }
#endif

    if (!ran_gpu_session) {
        bool all_cols_fp = (poly.eval_fp || poly.eval_fp_to_ext);
        std::vector<std::vector<Fp>> priv_fp(n_priv);
        std::vector<std::vector<ExtField>> priv_ext(n_priv);
        std::vector<std::vector<Fp>> pub_fp(n_pub);
        std::vector<std::vector<ExtField>> pub_ext(n_pub);

        size_t virt_cursor = 0;
        for (size_t i = 0; i < n_priv; ++i) {
            const uint64_t expected_sub_sz = 1ULL << static_cast<uint32_t>(std::popcount(priv_masks[i]));
            if (priv_cols[i].is_virtual) {
                ARCHZKP_CHECK(virt_cursor < virtual_cols.size());
                const auto& vc = virtual_cols[virt_cursor++];
#if defined(ARCHZKP_CUDA_ENABLED)
                if (!vc.device_fp_data.empty()) {
                    ARCHZKP_CHECK(vc.data.empty() && vc.fp_data.empty() && vc.device_fp_data.size() == expected_sub_sz);
                    priv_fp[i].resize(static_cast<size_t>(expected_sub_sz));
                    cuda::cuda_download_zerocheck_fp(vc.device_fp_data, priv_fp[i]);
                    continue;
                }
#endif
                if (vc.compact_fp.source != nullptr) {
                    ARCHZKP_CHECK(vc.data.empty() && vc.fp_data.empty());
                    priv_fp[i].resize(static_cast<size_t>(expected_sub_sz));
                    read_padded_compact_fp(vc.compact_fp, priv_fp[i]);
                } else if (!vc.fp_data.empty()) {
                    ARCHZKP_CHECK(vc.data.empty() && vc.fp_data.size() == expected_sub_sz);
                    priv_fp[i].assign(vc.fp_data.begin(), vc.fp_data.end());
                } else {
                    all_cols_fp = false;
                    ARCHZKP_CHECK(vc.data.size() == expected_sub_sz);
                    priv_ext[i].assign(vc.data.begin(), vc.data.end());
                }
            } else if (!priv_cols[i].is_ext) {
                if (jagged_sink != nullptr && priv_cols[i].tree_idx == jagged_sink->tree_idx) {
                    const uint32_t sub_bits = static_cast<uint32_t>(std::popcount(priv_masks[i]));
                    priv_fp[i] = jagged_sink->materialize_padded_fp(priv_cols[i].table_id, sub_bits);
                } else {
                    priv_fp[i].resize(static_cast<size_t>(expected_sub_sz));
                    pcs.tree(priv_cols[i].tree_idx).read_table_fp_range(priv_cols[i].table_id, 0, priv_fp[i]);
                }
            } else {
                all_cols_fp = false;
                const auto sp = table_span_ext(pcs.tree(priv_cols[i].tree_idx), priv_cols[i].table_id);
                ARCHZKP_CHECK(sp.size() == expected_sub_sz);
                priv_ext[i].assign(sp.begin(), sp.end());
            }
        }
        ARCHZKP_CHECK(virt_cursor == virtual_cols.size());

        for (size_t i = 0; i < n_pub; ++i) {
            const uint64_t expected_sub_sz = 1ULL << static_cast<uint32_t>(std::popcount(pub_masks[i]));
            if (pub_cols[i].is_base_field()) {
                pub_fp[i] = pub_cols[i].materialize_sub_fp();
                ARCHZKP_CHECK(pub_fp[i].size() == expected_sub_sz);
            } else {
                all_cols_fp = false;
                pub_ext[i] = pub_cols[i].materialize_sub_ext();
                ARCHZKP_CHECK(pub_ext[i].size() == expected_sub_sz);
            }
        }

        auto lift_remaining_fp_to_ext = [&]() {
            for (size_t i = 0; i < n_priv; ++i) {
                if (!priv_fp[i].empty() && priv_ext[i].empty()) {
                    const size_t sz = priv_fp[i].size();
                    priv_ext[i].resize(sz);
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (sz >= 16384)
#endif
                    for (int64_t k = 0; k < static_cast<int64_t>(sz); ++k) {
                        priv_ext[i][static_cast<size_t>(k)] = ExtField(priv_fp[i][static_cast<size_t>(k)]);
                    }
                    std::vector<Fp>{}.swap(priv_fp[i]);
                }
            }
            for (size_t i = 0; i < n_pub; ++i) {
                if (!pub_fp[i].empty() && pub_ext[i].empty()) {
                    const size_t sz = pub_fp[i].size();
                    pub_ext[i].resize(sz);
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (sz >= 16384)
#endif
                    for (int64_t k = 0; k < static_cast<int64_t>(sz); ++k) {
                        pub_ext[i][static_cast<size_t>(k)] = ExtField(pub_fp[i][static_cast<size_t>(k)]);
                    }
                    std::vector<Fp>{}.swap(pub_fp[i]);
                }
            }
        };

        if (!all_cols_fp || ell == 0U) {
            lift_remaining_fp_to_ext();
        }

        for (uint32_t r = 0; r < ell; ++r) {
            const uint32_t rem = ell - 1U - r;
            const size_t half_dom = size_t(1) << rem;
            const uint64_t full_rem_mask = (rem == 64U) ? ~0ULL : ((1ULL << rem) - 1ULL);

            // Gruen split-eq tables (ONLY O(sqrt(L)) memory, NEVER O(L)!)
            // Also split SUM mode across (n_hi, n_lo) so OpenMP engages all CPU cores!
            std::vector<ExtField> eq_lo, eq_hi;
            size_t n_lo = half_dom;
            size_t n_hi = 1;
            if (is_eq_mode) {
                const uint32_t m_lo = rem / 2U;
                const uint32_t m_hi = rem - m_lo;
                eq_lo = build_eq_table(std::span<const ExtField>(tau).subspan(r + 1U, m_lo));
                eq_hi = build_eq_table(std::span<const ExtField>(tau).subspan(r + 1U + m_lo, m_hi));
                n_lo = eq_lo.size();
                n_hi = eq_hi.size();
            } else if (half_dom >= 256) {
                const uint32_t m_lo = rem / 2U;
                n_lo = size_t(1) << m_lo;
                n_hi = half_dom >> m_lo;
            }

            std::array<ExtField, 4> f_ev = {ExtField::zero(), ExtField::zero(), ExtField::zero(), ExtField::zero()};

            if (r == 0U && all_cols_fp) {
                // Delayed-Extension Round 0: evaluate directly over base-field Fp columns (OpenMP on large domains!)
                std::vector<std::array<ExtField, 4>> hi_partials(n_hi);
#if defined(_OPENMP)
#pragma omp parallel if (half_dom >= 4096 && n_hi >= 4)
#endif
                {
                    std::vector<Fp> pv_buf(n_priv);
                    std::vector<Fp> bv_buf(n_pub);
                    std::vector<Fp> pv_step(n_priv);
                    std::vector<Fp> bv_step(n_pub);
#if defined(_OPENMP)
#pragma omp for schedule(static)
#endif
                    for (int64_t hi_i = 0; hi_i < static_cast<int64_t>(n_hi); ++hi_i) {
                        const size_t hi = static_cast<size_t>(hi_i);
                        std::array<ExtField, 4> inner = {ExtField::zero(), ExtField::zero(), ExtField::zero(), ExtField::zero()};
                        const size_t base = hi * n_lo;

                        for (size_t lo = 0; lo < n_lo; ++lo) {
                            const uint64_t x = static_cast<uint64_t>(base + lo);
                            const ExtField w_lo = is_eq_mode ? eq_lo[lo] : ExtField::one();

                            for (size_t c = 0; c < n_priv; ++c) {
                                const uint64_t m_shift = priv_masks[c] >> 1U;
                                const uint64_t cidx = (m_shift == full_rem_mask) ? x
                                                      : ((m_shift == 0ULL) ? 0ULL : compact_bits(x, m_shift));
                                if ((priv_masks[c] & 1ULL) != 0ULL) {
                                    const Fp v0 = priv_fp[c][static_cast<size_t>(2ULL * cidx)];
                                    const Fp v1 = priv_fp[c][static_cast<size_t>(2ULL * cidx + 1ULL)];
                                    pv_buf[c] = v0;
                                    pv_step[c] = v1 - v0;
                                } else {
                                    pv_buf[c] = priv_fp[c][static_cast<size_t>(cidx)];
                                    pv_step[c] = Fp::zero();
                                }
                            }
                            for (size_t c = 0; c < n_pub; ++c) {
                                const uint64_t m_shift = pub_masks[c] >> 1U;
                                const uint64_t cidx = (m_shift == full_rem_mask) ? x
                                                      : ((m_shift == 0ULL) ? 0ULL : compact_bits(x, m_shift));
                                if ((pub_masks[c] & 1ULL) != 0ULL) {
                                    const Fp v0 = pub_fp[c][static_cast<size_t>(2ULL * cidx)];
                                    const Fp v1 = pub_fp[c][static_cast<size_t>(2ULL * cidx + 1ULL)];
                                    bv_buf[c] = v0;
                                    bv_step[c] = v1 - v0;
                                } else {
                                    bv_buf[c] = pub_fp[c][static_cast<size_t>(cidx)];
                                    bv_step[c] = Fp::zero();
                                }
                            }

                            for (uint32_t k = 0U; k <= d; ++k) {
                                if (poly.eval_fp) {
                                    const Fp val = poly.eval_fp(pv_buf.data(), bv_buf.data());
                                    if (is_eq_mode) inner[k] += w_lo * val;
                                    else inner[k].c0 += val;
                                } else {
                                    const ExtField val = poly.eval_fp_to_ext(pv_buf.data(), bv_buf.data());
                                    if (is_eq_mode) inner[k] += w_lo * val;
                                    else inner[k] += val;
                                }
                                if (k < d) {
                                    for (size_t c = 0; c < n_priv; ++c) pv_buf[c] += pv_step[c];
                                    for (size_t c = 0; c < n_pub; ++c) bv_buf[c] += bv_step[c];
                                }
                            }
                        }
                        if (is_eq_mode) {
                            const ExtField w_hi = eq_hi[hi];
                            for (uint32_t k = 0U; k <= d; ++k) hi_partials[hi][k] = w_hi * inner[k];
                        } else {
                            for (uint32_t k = 0U; k <= d; ++k) hi_partials[hi][k] = inner[k];
                        }
                    }
                }
                for (size_t hi = 0; hi < n_hi; ++hi) {
                    for (uint32_t k = 0U; k <= d; ++k) f_ev[k] += hi_partials[hi][k];
                }
            } else {
                // ExtField rounds with lazy broadcast (OpenMP across all cores for BOTH EQ and SUM modes!)
                std::vector<std::array<ExtField, 4>> hi_partials(n_hi);
#if defined(_OPENMP)
#pragma omp parallel if (half_dom >= 4096 && n_hi >= 4)
#endif
                {
                    std::vector<ExtField> pv_buf(n_priv);
                    std::vector<ExtField> bv_buf(n_pub);
                    std::vector<ExtField> pv_step(n_priv);
                    std::vector<ExtField> bv_step(n_pub);
#if defined(_OPENMP)
#pragma omp for schedule(static)
#endif
                    for (int64_t hi_i = 0; hi_i < static_cast<int64_t>(n_hi); ++hi_i) {
                        const size_t hi = static_cast<size_t>(hi_i);
                        std::array<ExtField, 4> inner = {ExtField::zero(), ExtField::zero(), ExtField::zero(), ExtField::zero()};
                        const size_t base = hi * n_lo;

                        for (size_t lo = 0; lo < n_lo; ++lo) {
                            const uint64_t x = static_cast<uint64_t>(base + lo);
                            const ExtField w_lo = is_eq_mode ? eq_lo[lo] : ExtField::one();

                            for (size_t c = 0; c < n_priv; ++c) {
                                const uint64_t m_cur = priv_masks[c] >> r;
                                const uint64_t m_shift = m_cur >> 1U;
                                const uint64_t cidx = (m_shift == full_rem_mask) ? x
                                                      : ((m_shift == 0ULL) ? 0ULL : compact_bits(x, m_shift));
                                if ((m_cur & 1ULL) != 0ULL) {
                                    const ExtField v0 = priv_ext[c][static_cast<size_t>(2ULL * cidx)];
                                    const ExtField v1 = priv_ext[c][static_cast<size_t>(2ULL * cidx + 1ULL)];
                                    pv_buf[c] = v0;
                                    pv_step[c] = v1 - v0;
                                } else {
                                    pv_buf[c] = priv_ext[c][static_cast<size_t>(cidx)];
                                    pv_step[c] = ExtField::zero();
                                }
                            }
                            for (size_t c = 0; c < n_pub; ++c) {
                                const uint64_t m_cur = pub_masks[c] >> r;
                                const uint64_t m_shift = m_cur >> 1U;
                                const uint64_t cidx = (m_shift == full_rem_mask) ? x
                                                      : ((m_shift == 0ULL) ? 0ULL : compact_bits(x, m_shift));
                                if ((m_cur & 1ULL) != 0ULL) {
                                    const ExtField v0 = pub_ext[c][static_cast<size_t>(2ULL * cidx)];
                                    const ExtField v1 = pub_ext[c][static_cast<size_t>(2ULL * cidx + 1ULL)];
                                    bv_buf[c] = v0;
                                    bv_step[c] = v1 - v0;
                                } else {
                                    bv_buf[c] = pub_ext[c][static_cast<size_t>(cidx)];
                                    bv_step[c] = ExtField::zero();
                                }
                            }

                            for (uint32_t k = 0U; k <= d; ++k) {
                                const ExtField val = poly.eval_ext(pv_buf.data(), bv_buf.data());
                                if (is_eq_mode) inner[k] += w_lo * val;
                                else inner[k] += val;
                                if (k < d) {
                                    for (size_t c = 0; c < n_priv; ++c) pv_buf[c] += pv_step[c];
                                    for (size_t c = 0; c < n_pub; ++c) bv_buf[c] += bv_step[c];
                                }
                            }
                        }
                        if (is_eq_mode) {
                            const ExtField w_hi = eq_hi[hi];
                            for (uint32_t k = 0U; k <= d; ++k) hi_partials[hi][k] = w_hi * inner[k];
                        } else {
                            for (uint32_t k = 0U; k <= d; ++k) hi_partials[hi][k] = inner[k];
                        }
                    }
                }
                for (size_t hi = 0; hi < n_hi; ++hi) {
                    for (uint32_t k = 0U; k <= d; ++k) f_ev[k] += hi_partials[hi][k];
                }
            }

            const ExtField gamma_r = finish_round_transcript(r, f_ev);

            // Fold active columns (delayed-extension lift on round 0; lazy broadcast skips inactive columns!)
            if (r == 0U && all_cols_fp) {
                for (size_t c = 0; c < n_priv; ++c) {
                    if ((priv_masks[c] & 1ULL) != 0ULL) {
                        const size_t nh = priv_fp[c].size() >> 1;
                        priv_ext[c].resize(nh);
#if defined(ARCHZKP_CUDA_ENABLED)
                        if (pcs.prefer_cuda() && nh >= 4096 && is_cuda_available()) {
                            cuda::cuda_lift_fold_mle_fp(priv_fp[c], gamma_r, priv_ext[c]);
                        } else
#endif
                        {
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (nh >= 4096)
#endif
                            for (int64_t ii = 0; ii < static_cast<int64_t>(nh); ++ii) {
                                const size_t i = static_cast<size_t>(ii);
                                const Fp v0 = priv_fp[c][2 * i];
                                const Fp v1 = priv_fp[c][2 * i + 1];
                                priv_ext[c][i] = ExtField(v0) + gamma_r * (v1 - v0);
                            }
                        }
                        std::vector<Fp>{}.swap(priv_fp[c]);
                    } else {
                        const size_t sz = priv_fp[c].size();
                        priv_ext[c].resize(sz);
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (sz >= 16384)
#endif
                        for (int64_t ii = 0; ii < static_cast<int64_t>(sz); ++ii) {
                            const size_t i = static_cast<size_t>(ii);
                            priv_ext[c][i] = ExtField(priv_fp[c][i]);
                        }
                        std::vector<Fp>{}.swap(priv_fp[c]);
                    }
                }
                for (size_t c = 0; c < n_pub; ++c) {
                    if ((pub_masks[c] & 1ULL) != 0ULL) {
                        const size_t nh = pub_fp[c].size() >> 1;
                        pub_ext[c].resize(nh);
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (nh >= 4096)
#endif
                        for (int64_t ii = 0; ii < static_cast<int64_t>(nh); ++ii) {
                            const size_t i = static_cast<size_t>(ii);
                            const Fp v0 = pub_fp[c][2 * i];
                            const Fp v1 = pub_fp[c][2 * i + 1];
                            pub_ext[c][i] = ExtField(v0) + gamma_r * (v1 - v0);
                        }
                        std::vector<Fp>{}.swap(pub_fp[c]);
                    } else {
                        const size_t sz = pub_fp[c].size();
                        pub_ext[c].resize(sz);
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (sz >= 16384)
#endif
                        for (int64_t ii = 0; ii < static_cast<int64_t>(sz); ++ii) {
                            const size_t i = static_cast<size_t>(ii);
                            pub_ext[c][i] = ExtField(pub_fp[c][i]);
                        }
                        std::vector<Fp>{}.swap(pub_fp[c]);
                    }
                }
                all_cols_fp = false;
            } else {
                for (size_t c = 0; c < n_priv; ++c) {
                    if (((priv_masks[c] >> r) & 1ULL) != 0ULL) {
                        const size_t nh = priv_ext[c].size() >> 1;
                        std::vector<ExtField> next_v(nh);
#if defined(ARCHZKP_CUDA_ENABLED)
                        if (pcs.prefer_cuda() && nh >= 4096 && is_cuda_available()) {
                            cuda::cuda_fold_mle_ext(priv_ext[c], gamma_r, next_v);
                        } else
#endif
                        {
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (nh >= 4096)
#endif
                            for (int64_t ii = 0; ii < static_cast<int64_t>(nh); ++ii) {
                                const size_t i = static_cast<size_t>(ii);
                                next_v[i] = priv_ext[c][2 * i] + gamma_r * (priv_ext[c][2 * i + 1] - priv_ext[c][2 * i]);
                            }
                        }
                        priv_ext[c] = std::move(next_v);
                    }
                }
                for (size_t c = 0; c < n_pub; ++c) {
                    if (((pub_masks[c] >> r) & 1ULL) != 0ULL) {
                        const size_t nh = pub_ext[c].size() >> 1;
                        std::vector<ExtField> next_v(nh);
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (nh >= 4096)
#endif
                        for (int64_t ii = 0; ii < static_cast<int64_t>(nh); ++ii) {
                            const size_t i = static_cast<size_t>(ii);
                            next_v[i] = pub_ext[c][2 * i] + gamma_r * (pub_ext[c][2 * i + 1] - pub_ext[c][2 * i]);
                        }
                        pub_ext[c] = std::move(next_v);
                    }
                }
            }
        }

        for (size_t c = 0; c < n_priv; ++c) {
            ARCHZKP_CHECK(priv_ext[c].size() == 1);
            end_priv_vals[c] = priv_ext[c][0];
        }
        for (size_t c = 0; c < n_pub; ++c) {
            ARCHZKP_CHECK(pub_ext[c].size() == 1);
            end_pub_vals[c] = pub_ext[c][0];
        }
    }

    ZeroCheckOutput out;
    out.endpoint = gammas;
    ExtField beta = ExtField::one();
    ExtField s0_eval = ExtField::zero();

    if (d_y > 0U) {
        std::vector<ExtField> deltas(n_priv);
        for (size_t c = 0; c < n_priv; ++c) {
            deltas[c] = pcs.get_mask_value(end_slot_base + static_cast<uint32_t>(c));
        }

        // Interpolate P_Y(Y) = F(pub(gamma), v + Y * delta) at Y = 0..d_y
        std::array<ExtField, 4> py_evals{};
        std::vector<ExtField> shifted(n_priv);
        for (uint32_t y_val = 0U; y_val <= d_y; ++y_val) {
            const Fp yf = Fp::from_raw_unchecked(y_val);
            for (size_t c = 0; c < n_priv; ++c) {
                shifted[c] = end_priv_vals[c] + deltas[c] * yf;
            }
            py_evals[y_val] = poly.eval_ext(shifted.data(), end_pub_vals.data());
        }
        std::array<ExtField, 4> py_mono{};
        evals_to_monomial_coeffs(std::span<const ExtField>(py_evals.data(), d_y + 1U),
                                 std::span<ExtField>(py_mono.data(), d_y + 1U));

        prf.y_coeffs.resize(d_y);
        for (uint32_t k = 1U; k <= d_y; ++k) {
            prf.y_coeffs[k - 1U] = hpoly.u_y(k) + eps * py_mono[k];
            tr.absorb_ext("zc/yq" + std::to_string(k), prf.y_coeffs[k - 1U]);
        }

        beta = squeeze_ext_nonzero(tr, "zc/beta");
        ExtField bpow = beta;
        for (uint32_t k = 1U; k <= d_y; ++k) {
            cur += prf.y_coeffs[k - 1U] * bpow;
            bpow *= beta;
        }

        prf.end_values.resize(n_end);
        out.end_refs.resize(n_end);
        for (size_t c = 0; c < n_priv; ++c) {
            const ExtField v_hat = end_priv_vals[c] + beta * deltas[c];
            prf.end_values[c] = v_hat;
            out.end_refs[c] = HiddenScalarRef{end_slot_base + static_cast<uint32_t>(c), v_hat, beta};
            tr.absorb_ext("zc/vhat" + std::to_string(c), v_hat);
        }
        s0_eval = poly.eval_ext(prf.end_values.data(), end_pub_vals.data());
    } else {
        s0_eval = poly.eval_ext(end_priv_vals.data(), end_pub_vals.data());
    }

    // Record Claim 0: U(gamma, beta) + eps * PP * (pub(C) - C) + eps * S0 - cur == 0
    const ExtField pp = is_eq_mode ? ExtField::one() : prod_gamma;
    LinearForm claim0;
    ZkHidingPoly::add_eval_to_claim(is_eq_mode, ell, d, d_y, u_slot_base, gammas, beta, claim0);
    if (start_form_opt != nullptr) {
        // pub(C) - C has zero constant term, -mask_terms, -table_terms, -bilinear_terms!
        const ExtField scale = -(eps * pp);
        for (const auto& [slot, coeff] : start_form_opt->mask_terms) {
            claim0.add_mask(slot, scale * coeff);
        }
        for (const auto& tm : start_form_opt->table_terms) {
            claim0.add_table_eval(tm.tree_idx, tm.table_id, tm.point, scale * tm.coeff);
        }
        for (const auto& bm : start_form_opt->bilinear_terms) {
            claim0.add_bilinear(bm.tree_idx, bm.q_row, bm.q_col, scale * bm.coeff);
        }
    }
    claim0.add_const(eps * s0_eval - cur);
    add_claim_routed(pcs, jagged_sink, std::move(claim0));

    // Record Claims 1..n_end for PCS-backed private columns:
    //   eval(C_a, sub_pt_a) + beta * mask[end_slot_a] - v_hat_a == 0
    if (d_y > 0U) {
        for (size_t c = 0; c < n_priv; ++c) {
            if (!priv_cols[c].is_virtual) {
                LinearForm leaf_cl;
                const auto sub_pt = priv_cols[c].endpoint_sub_point(gammas);
                leaf_cl.add_table_eval(priv_cols[c].tree_idx, priv_cols[c].table_id, sub_pt, ExtField::one());
                leaf_cl.add_mask(end_slot_base + static_cast<uint32_t>(c), beta);
                leaf_cl.add_const(-prf.end_values[c]);
                add_claim_routed(pcs, jagged_sink, std::move(leaf_cl));
            }
        }
    }

    return {std::move(prf), std::move(out)};
}

ZeroCheckOutput verify_gruen_zerocheck(
    std::string_view stmt_id,
    ZeroCheckMode mode,
    std::span<const uint32_t> full_shape,
    std::span<const PcsColRef> priv_cols,
    std::span<const PublicCol> pub_cols,
    const PointwisePolyCallback& poly,
    const ZeroCheckProof& proof,
    VerifierPcsSession& pcs,
    Transcript& tr,
    const LinearForm* start_form_opt,
    std::span<const ExtField> tau_given,
    JaggedTreeClaimSink* jagged_sink) {
    uint32_t ell = 0U;
    validate_zerocheck_inputs(mode, full_shape, priv_cols, pub_cols, poly, start_form_opt, tau_given, ell);
    const bool is_eq_mode = (mode == ZeroCheckMode::POINTWISE || mode == ZeroCheckMode::EQ_EVAL);
    const uint32_t d = poly.degree;
    const uint32_t d_y = poly.priv_degree;
    const uint32_t n_end = (d_y > 0U) ? static_cast<uint32_t>(priv_cols.size()) : 0U;

    if (proof.mode != mode || proof.num_vars != ell || proof.degree != d ||
        proof.priv_degree != d_y || proof.num_end_values != n_end) {
        throw std::runtime_error("Verifier ZeroCheckProof header mismatch");
    }
    if (proof.round_scalars.size() != static_cast<size_t>(ell) * static_cast<size_t>(d) ||
        proof.y_coeffs.size() != d_y || proof.end_values.size() != n_end) {
        throw std::runtime_error("Verifier ZeroCheckProof vector length mismatch");
    }

    StackLabel lbl;
    tr.absorb_bytes("zc/stmt",
                    std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(stmt_id.data()), stmt_id.size()));
    tr.absorb_u64("zc/mode", static_cast<uint64_t>(mode));
    tr.absorb_u64("zc/ell", ell);
    tr.absorb_u64("zc/deg", d);
    tr.absorb_u64("zc/pdeg", d_y);
    tr.absorb_u64("zc/npriv", priv_cols.size());
    for (size_t i = 0; i < priv_cols.size(); ++i) {
        lbl.clear();
        lbl.append("zc/p");
        lbl.append_u64(i);
        priv_cols[i].absorb_into(tr, lbl.view());
    }
    tr.absorb_u64("zc/npub", pub_cols.size());
    for (size_t i = 0; i < pub_cols.size(); ++i) {
        lbl.clear();
        lbl.append("zc/b");
        lbl.append_u64(i);
        pub_cols[i].absorb_into(tr, lbl.view());
    }
    absorb_zc_roots_and_start_form(tr, pcs, priv_cols, start_form_opt);

    std::vector<ExtField> tau;
    if (mode == ZeroCheckMode::POINTWISE) {
        tau = tr.squeeze_ext_vec("zc/tau", ell);
    } else if (mode == ZeroCheckMode::EQ_EVAL) {
        ARCHZKP_CHECK(tau_given.size() == ell);
        tau.assign(tau_given.begin(), tau_given.end());
        tr.absorb_ext_vec("zc/tau_given", tau);
    }

    const size_t u_slots_cnt = ZkHidingPoly::total_slots(ell, d, d_y);
    const uint32_t u_slot_base = pcs.alloc_mask_slots(u_slots_cnt);
    const uint32_t end_slot_base = (n_end > 0U) ? pcs.alloc_mask_slots(n_end) : 0U;

    const ExtField pub_c = (start_form_opt != nullptr) ? start_form_opt->public_part() : ExtField::zero();
    tr.absorb_ext("zc/hs", proof.hs);
    const ExtField eps = squeeze_ext_nonzero(tr, "zc/eps");
    ExtField cur = proof.hs + eps * pub_c;

    std::vector<ExtField> gammas(ell);
    ExtField prod_gamma = ExtField::one();

    for (uint32_t r = 0; r < ell; ++r) {
        if (is_eq_mode) {
            ExtField sum_g = ExtField::zero();
            for (uint32_t k = 1U; k <= d; ++k) {
                const ExtField gk = proof.round_scalars[static_cast<size_t>(r) * d + (k - 1U)];
                sum_g += gk;
                lbl.clear();
                lbl.append("zc/r");
                lbl.append_u64(r);
                lbl.append("_g");
                lbl.append_u64(k);
                tr.absorb_ext(lbl.view(), gk);
            }
            const ExtField g0 = cur - tau[r] * sum_g;
            lbl.clear();
            lbl.append("zc/g");
            lbl.append_u64(r);
            const ExtField gr = tr.squeeze_ext(lbl.view());
            gammas[r] = gr;
            ExtField next_cur = proof.round_scalars[static_cast<size_t>(r) * d + (d - 1U)];
            for (int k = static_cast<int>(d) - 2; k >= 0; --k) {
                next_cur = next_cur * gr + proof.round_scalars[static_cast<size_t>(r) * d + static_cast<size_t>(k)];
            }
            cur = next_cur * gr + g0;
        } else {
            std::array<ExtField, 4> h_ev{};
            h_ev[0] = proof.round_scalars[static_cast<size_t>(r) * d + 0U];
            h_ev[1] = cur - h_ev[0];  // Reconstruct omitted h(1)!
            lbl.clear();
            lbl.append("zc/r");
            lbl.append_u64(r);
            lbl.append("_h0");
            tr.absorb_ext(lbl.view(), h_ev[0]);
            for (uint32_t k = 2U; k <= d; ++k) {
                h_ev[k] = proof.round_scalars[static_cast<size_t>(r) * d + (k - 1U)];
                lbl.clear();
                lbl.append("zc/r");
                lbl.append_u64(r);
                lbl.append("_h");
                lbl.append_u64(k);
                tr.absorb_ext(lbl.view(), h_ev[k]);
            }
            lbl.clear();
            lbl.append("zc/g");
            lbl.append_u64(r);
            const ExtField gr = tr.squeeze_ext(lbl.view());
            gammas[r] = gr;
            cur = eval_univariate_from_evals(std::span<const ExtField>(h_ev.data(), d + 1U), gr);
            prod_gamma *= gr;
        }
    }

    std::vector<ExtField> end_pub_vals(pub_cols.size());
    for (size_t c = 0; c < pub_cols.size(); ++c) {
        end_pub_vals[c] = pub_cols[c].eval_at_point(gammas);
    }

    ZeroCheckOutput out;
    out.endpoint = gammas;
    ExtField beta = ExtField::one();
    ExtField s0_eval = ExtField::zero();

    if (d_y > 0U) {
        for (uint32_t k = 1U; k <= d_y; ++k) {
            lbl.clear();
            lbl.append("zc/yq");
            lbl.append_u64(k);
            tr.absorb_ext(lbl.view(), proof.y_coeffs[k - 1U]);
        }
        beta = squeeze_ext_nonzero(tr, "zc/beta");
        ExtField bpow = beta;
        for (uint32_t k = 1U; k <= d_y; ++k) {
            cur += proof.y_coeffs[k - 1U] * bpow;
            bpow *= beta;
        }
        out.end_refs.resize(n_end);
        for (size_t c = 0; c < priv_cols.size(); ++c) {
            const ExtField v_hat = proof.end_values[c];
            out.end_refs[c] = HiddenScalarRef{end_slot_base + static_cast<uint32_t>(c), v_hat, beta};
            lbl.clear();
            lbl.append("zc/vhat");
            lbl.append_u64(c);
            tr.absorb_ext(lbl.view(), v_hat);
        }
        s0_eval = poly.eval_ext(proof.end_values.data(), end_pub_vals.data());
    } else {
        s0_eval = poly.eval_ext(nullptr, end_pub_vals.data());
    }

    const ExtField pp = is_eq_mode ? ExtField::one() : prod_gamma;
    LinearForm claim0;
    ZkHidingPoly::add_eval_to_claim(is_eq_mode, ell, d, d_y, u_slot_base, gammas, beta, claim0);
    if (start_form_opt != nullptr) {
        const ExtField scale = -(eps * pp);
        for (const auto& [slot, coeff] : start_form_opt->mask_terms) {
            claim0.add_mask(slot, scale * coeff);
        }
        for (const auto& tm : start_form_opt->table_terms) {
            claim0.add_table_eval(tm.tree_idx, tm.table_id, tm.point, scale * tm.coeff);
        }
        for (const auto& bm : start_form_opt->bilinear_terms) {
            claim0.add_bilinear(bm.tree_idx, bm.q_row, bm.q_col, scale * bm.coeff);
        }
    }
    claim0.add_const(eps * s0_eval - cur);
    add_claim_routed(pcs, jagged_sink, std::move(claim0));

    if (d_y > 0U) {
        for (size_t c = 0; c < priv_cols.size(); ++c) {
            if (!priv_cols[c].is_virtual) {
                LinearForm leaf_cl;
                const auto sub_pt = priv_cols[c].endpoint_sub_point(gammas);
                leaf_cl.add_table_eval(priv_cols[c].tree_idx, priv_cols[c].table_id, sub_pt, ExtField::one());
                leaf_cl.add_mask(end_slot_base + static_cast<uint32_t>(c), beta);
                leaf_cl.add_const(-proof.end_values[c]);
                add_claim_routed(pcs, jagged_sink, std::move(leaf_cl));
            }
        }
    }

    return out;
}

// ============================================================================
// ZK-Masked LogUp-GKR + LogUp* Batched Small-Table Lookups
// ============================================================================

LookupAffineCol LookupAffineCol::from_priv(PcsColRef col, Fp scale, Fp shift) {
    return LookupAffineCol{false, std::move(col), PublicCol{}, scale, shift, false, PcsColRef{}, Fp::zero(),
                           false, Fp::zero(), Fp::zero()};
}

LookupAffineCol LookupAffineCol::from_priv2(PcsColRef col1, Fp scale1, PcsColRef col2, Fp scale2, Fp shift) {
    return LookupAffineCol{false, std::move(col1), PublicCol{}, scale1, shift, true, std::move(col2), scale2,
                           false, Fp::zero(), Fp::zero()};
}

LookupAffineCol LookupAffineCol::from_priv_msb_pair(PcsColRef col, Fp scale0, Fp shift0, Fp scale1, Fp shift1) {
    return LookupAffineCol{false, std::move(col), PublicCol{}, scale0, shift0, false, PcsColRef{}, Fp::zero(),
                           true, scale1, shift1};
}

LookupAffineCol LookupAffineCol::from_pub(PublicCol col, Fp scale, Fp shift) {
    ARCHZKP_CHECK(col.kind != PublicColKind::UNINITIALIZED);
    return LookupAffineCol{true, PcsColRef{}, std::move(col), scale, shift, false, PcsColRef{}, Fp::zero(),
                           false, Fp::zero(), Fp::zero()};
}

void LookupAffineCol::absorb_into(Transcript& tr, std::string_view prefix) const {
    const std::string p(prefix);
    tr.absorb_u64(p + "/is_pub", is_public ? 1ULL : 0ULL);
    if (is_public) {
        pub_col.absorb_into(tr, p + "/pub");
    } else {
        priv_col.absorb_into(tr, p + "/priv");
        if (has_second_priv) {
            tr.absorb_u64(p + "/has2", 1ULL);
            priv_col2.absorb_into(tr, p + "/priv2");
            tr.absorb_fp(p + "/scale2", scale2);
        }
        if (has_msb_pair) {
            tr.absorb_u64(p + "/has_pair", 1ULL);
            tr.absorb_fp(p + "/pscale", pair_scale);
            tr.absorb_fp(p + "/pshift", pair_shift);
        }
    }
    tr.absorb_fp(p + "/scale", scale);
    tr.absorb_fp(p + "/shift", shift);
}

uint64_t LogUpQuerySpec::num_rows() const {
    return product_shape(full_shape);
}

uint32_t LogUpQuerySpec::log2_rows() const {
    return log2_exact_u64(num_rows());
}

void LogUpQuerySpec::absorb_into(Transcript& tr, std::string_view prefix) const {
    const std::string p(prefix);
    tr.absorb_bytes(p + "/lbl",
                    std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(label.data()), label.size()));
    tr.absorb_u64(p + "/ndim", full_shape.size());
    for (size_t i = 0; i < full_shape.size(); ++i) tr.absorb_u64(p + "/d" + std::to_string(i), full_shape[i]);
    tr.absorb_u64(p + "/ncols", cols.size());
    for (size_t i = 0; i < cols.size(); ++i) cols[i].absorb_into(tr, p + "/c" + std::to_string(i));
    tr.absorb_u64(p + "/mu_pub", mu_is_public ? 1ULL : 0ULL);
    if (mu_is_public) mu_pub.absorb_into(tr, p + "/mu");
    else mu_priv.absorb_into(tr, p + "/mu");
}

uint64_t LogUpTableSpec::num_rows() const {
    return product_shape(full_shape);
}

uint32_t LogUpTableSpec::log2_rows() const {
    return log2_exact_u64(num_rows());
}

void LogUpTableSpec::absorb_into(Transcript& tr, std::string_view prefix) const {
    const std::string p(prefix);
    tr.absorb_bytes(p + "/lbl",
                    std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(label.data()), label.size()));
    tr.absorb_u64(p + "/ndim", full_shape.size());
    for (size_t i = 0; i < full_shape.size(); ++i) tr.absorb_u64(p + "/d" + std::to_string(i), full_shape[i]);
    tr.absorb_u64(p + "/ncols", cols.size());
    for (size_t i = 0; i < cols.size(); ++i) cols[i].absorb_into(tr, p + "/c" + std::to_string(i));
    tr.absorb_u64(p + "/m_pub", mult_is_public ? 1ULL : 0ULL);
    if (mult_is_public) mult_pub.absorb_into(tr, p + "/mult");
    else mult_priv.absorb_into(tr, p + "/mult");
}

size_t GkrTreeProof::exact_wire_bytes(uint32_t log2_size) noexcept {
    size_t total = 0;
    for (uint32_t k = 0; k < log2_size; ++k) {
        total += ZeroCheckProof::exact_wire_bytes(k, 2U, 2U, 4U);
    }
    return total;
}

void GkrTreeProof::serialize(BinaryWriter& w) const {
    ARCHZKP_CHECK(layer_proofs.size() == log2_size);
    for (const auto& lp : layer_proofs) lp.serialize(w);
}

GkrTreeProof GkrTreeProof::deserialize(BinaryReader& r, uint32_t log2_size) {
    if (log2_size > 57U) {
        throw std::invalid_argument("GkrTreeProof::deserialize log2_size out of bounds");
    }
    GkrTreeProof p;
    p.log2_size = log2_size;
    p.layer_proofs.reserve(log2_size);
    for (uint32_t k = 0; k < log2_size; ++k) {
        p.layer_proofs.push_back(ZeroCheckProof::deserialize(r, ZeroCheckMode::EQ_EVAL, k, 2U, 2U, 4U));
    }
    return p;
}

size_t LogUpGkrProof::exact_wire_bytes(std::span<const uint32_t> query_log2_sizes,
                                       uint32_t table_log2_size) noexcept {
    const size_t K = query_log2_sizes.size();
    size_t total = 0;
    if (K > 1) {
        total += (K - 1) * ZeroCheckProof::exact_wire_bytes(0U, 2U, 2U, 4U);
    }
    total += ZeroCheckProof::exact_wire_bytes(0U, 2U, 2U, 4U);  // root_zero_gate
    total += 24ULL;                                             // z_nz (24B ExtField)
    total += ZeroCheckProof::exact_wire_bytes(0U, 3U, 3U, 3U);  // root_nonzero_gate (168B)
    for (uint32_t k : query_log2_sizes) {
        total += GkrTreeProof::exact_wire_bytes(k);
    }
    total += GkrTreeProof::exact_wire_bytes(table_log2_size);
    return total;
}

void LogUpGkrProof::serialize(BinaryWriter& w) const {
    for (const auto& mg : root_merge_gates) mg.serialize(w);
    root_zero_gate.serialize(w);
    write_ext_le(w, z_nz);
    root_nonzero_gate.serialize(w);
    for (const auto& qt : query_trees) qt.serialize(w);
    table_tree.serialize(w);
}

LogUpGkrProof LogUpGkrProof::deserialize(BinaryReader& r,
                                         std::span<const uint32_t> query_log2_sizes,
                                         uint32_t table_log2_size) {
    const size_t K = query_log2_sizes.size();
    ARCHZKP_CHECK(K >= 1);
    LogUpGkrProof p;
    if (K > 1) {
        p.root_merge_gates.reserve(K - 1);
        for (size_t s = 0; s + 1 < K; ++s) {
            p.root_merge_gates.push_back(ZeroCheckProof::deserialize(r, ZeroCheckMode::EQ_EVAL, 0U, 2U, 2U, 4U));
        }
    }
    p.root_zero_gate = ZeroCheckProof::deserialize(r, ZeroCheckMode::EQ_EVAL, 0U, 2U, 2U, 4U);
    p.z_nz = read_ext_canonical(r);
    p.root_nonzero_gate = ZeroCheckProof::deserialize(r, ZeroCheckMode::EQ_EVAL, 0U, 3U, 3U, 3U);
    p.query_trees.reserve(K);
    for (uint32_t k : query_log2_sizes) {
        p.query_trees.push_back(GkrTreeProof::deserialize(r, k));
    }
    p.table_tree = GkrTreeProof::deserialize(r, table_log2_size);
    return p;
}

std::vector<Fp> compute_u16_multiplicities(std::span<const std::span<const Fp>> query_values,
                                           std::span<const std::span<const Fp>> query_masks) {
    std::vector<Fp> out(T_U16_SIZE, Fp::zero());
    const bool has_masks = !query_masks.empty();
    if (has_masks) {
        ARCHZKP_CHECK(query_masks.size() == query_values.size());
    }
    for (size_t s = 0; s < query_values.size(); ++s) {
        const auto vals = query_values[s];
        if (has_masks) ARCHZKP_CHECK(query_masks[s].size() == vals.size());
        for (size_t i = 0; i < vals.size(); ++i) {
            const uint64_t mult = has_masks ? query_masks[s][i].v : 1ULL;
            if (mult == 0ULL) continue;
            if (vals[i].v >= T_U16_SIZE) {
                throw std::invalid_argument("compute_u16_multiplicities: query value >= 65536");
            }
            out[vals[i].v] += Fp(mult);
        }
    }
    return out;
}

namespace {

// Streaming Pass-1 helper: reduce (p_leaf, q_leaf) to root (A_root, B_root) discarding layers immediately!
std::pair<ExtField, ExtField> reduce_gkr_root_only(std::vector<ExtField> p_cur,
                                                   std::vector<ExtField> q_cur,
                                                   bool prefer_cuda) {
    const uint64_t n = p_cur.size();
    ARCHZKP_CHECK(is_pow2_u64(n) && q_cur.size() == n);
    size_t cur_len = static_cast<size_t>(n);
    while (cur_len > 1) {
        const size_t half = cur_len >> 1;
        std::vector<ExtField> p_next(half), q_next(half);
#if defined(ARCHZKP_CUDA_ENABLED)
        if (prefer_cuda && half >= 4096 && is_cuda_available()) {
            cuda::cuda_logup_gkr_reduce_layer(p_cur, q_cur, p_next, q_next);
        } else
#else
        (void)prefer_cuda;
#endif
        {
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (half >= 1024)
#endif
            for (int64_t x = 0; x < static_cast<int64_t>(half); ++x) {
                const size_t ux = static_cast<size_t>(x);
                const ExtField p0 = p_cur[ux];
                const ExtField q0 = q_cur[ux];
                const ExtField p1 = p_cur[ux + half];
                const ExtField q1 = q_cur[ux + half];
                p_next[ux] = p0 * q1 + p1 * q0;
                q_next[ux] = q0 * q1;
            }
        }
        p_cur = std::move(p_next);
        q_cur = std::move(q_next);
        cur_len = half;
    }
    return {p_cur[0], q_cur[0]};
}

template <typename SessionT>
void absorb_logup_roots(Transcript& tr,
                        const SessionT& pcs,
                        std::span<const LogUpQuerySpec> queries,
                        const LogUpTableSpec& table) {
    std::vector<uint32_t> tids;
    for (const auto& q : queries) {
        for (const auto& col : q.cols) {
            if (!col.is_public && !col.priv_col.is_virtual) tids.push_back(col.priv_col.tree_idx);
            if (!col.is_public && col.has_second_priv && !col.priv_col2.is_virtual) tids.push_back(col.priv_col2.tree_idx);
        }
        if (!q.mu_is_public && !q.mu_priv.is_virtual) tids.push_back(q.mu_priv.tree_idx);
    }
    for (const auto& col : table.cols) {
        if (!col.is_public && !col.priv_col.is_virtual) tids.push_back(col.priv_col.tree_idx);
        if (!col.is_public && col.has_second_priv && !col.priv_col2.is_virtual) tids.push_back(col.priv_col2.tree_idx);
    }
    if (!table.mult_is_public && !table.mult_priv.is_virtual) tids.push_back(table.mult_priv.tree_idx);
    absorb_tree_roots_sorted(tr, "lu/comm", pcs, std::move(tids));
}

void materialize_logup_query_leaves(const LogUpQuerySpec& qspec,
                                    std::span<const ExtField> alphas,
                                    ExtField gamma,
                                    const ProverPcsSession& pcs,
                                    std::string_view sid,
                                    std::vector<ExtField>& p_leaf_out,
                                    std::vector<ExtField>& q_leaf_out,
                                    const JaggedTreeClaimSink* jagged_sink = nullptr) {
    const uint64_t n_q64 = qspec.num_rows();
    const size_t n_q = static_cast<size_t>(n_q64);
    const size_t d_col = qspec.cols.size();
    std::vector<ExtField> q_packed = materialize_lookup_col_ext(qspec.cols[0], n_q64, pcs, jagged_sink);
    ARCHZKP_CHECK(q_packed.size() == n_q);
    for (size_t c = 1; c < d_col; ++c) {
        const auto col_c = materialize_lookup_col_ext(qspec.cols[c], n_q64, pcs, jagged_sink);
        ARCHZKP_CHECK(col_c.size() == n_q);
        const ExtField al = alphas[c - 1];
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (n_q >= 4096)
#endif
        for (int64_t ii = 0; ii < static_cast<int64_t>(n_q); ++ii) {
            const size_t i = static_cast<size_t>(ii);
            q_packed[i] += al * col_c[i];
        }
    }

    if (qspec.mu_is_public) {
        p_leaf_out = materialize_lookup_col_ext(LookupAffineCol::from_pub(qspec.mu_pub), n_q64, pcs, jagged_sink);
    } else {
        p_leaf_out = materialize_lookup_col_ext(LookupAffineCol::from_priv(qspec.mu_priv), n_q64, pcs, jagged_sink);
    }
    ARCHZKP_CHECK(p_leaf_out.size() == n_q);

    q_leaf_out.resize(n_q);
    std::atomic<bool> pole_hit{false};
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (n_q >= 4096)
#endif
    for (int64_t ii = 0; ii < static_cast<int64_t>(n_q); ++ii) {
        const size_t i = static_cast<size_t>(ii);
        const ExtField qv = gamma - q_packed[i];
        q_leaf_out[i] = qv;
        if (qv.is_zero()) {
            pole_hit.store(true, std::memory_order_relaxed);
        }
    }
    if (pole_hit.load(std::memory_order_relaxed)) {
        throw LogUpPoleAbortError("LogUp-GKR query denominator pole (gamma == Q*_i) in " + std::string(sid));
    }
}

void materialize_logup_table_leaves(const LogUpTableSpec& table,
                                    std::span<const ExtField> alphas,
                                    ExtField gamma,
                                    const ProverPcsSession& pcs,
                                    std::string_view sid,
                                    std::vector<ExtField>& p_leaf_out,
                                    std::vector<ExtField>& q_leaf_out,
                                    const JaggedTreeClaimSink* jagged_sink = nullptr) {
    const uint64_t n_t64 = table.num_rows();
    const size_t n_t = static_cast<size_t>(n_t64);
    const size_t d_col = table.cols.size();
    std::vector<ExtField> t_packed = materialize_lookup_col_ext(table.cols[0], n_t64, pcs, jagged_sink);
    ARCHZKP_CHECK(t_packed.size() == n_t);
    for (size_t c = 1; c < d_col; ++c) {
        const auto col_c = materialize_lookup_col_ext(table.cols[c], n_t64, pcs, jagged_sink);
        ARCHZKP_CHECK(col_c.size() == n_t);
        const ExtField al = alphas[c - 1];
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (n_t >= 4096)
#endif
        for (int64_t jj = 0; jj < static_cast<int64_t>(n_t); ++jj) {
            const size_t j = static_cast<size_t>(jj);
            t_packed[j] += al * col_c[j];
        }
    }
    std::vector<ExtField> m_leaf;
    if (table.mult_is_public) {
        m_leaf = materialize_lookup_col_ext(LookupAffineCol::from_pub(table.mult_pub), n_t64, pcs, jagged_sink);
    } else {
        m_leaf = materialize_lookup_col_ext(LookupAffineCol::from_priv(table.mult_priv), n_t64, pcs, jagged_sink);
    }
    ARCHZKP_CHECK(m_leaf.size() == n_t);

    p_leaf_out.resize(n_t);
    q_leaf_out.resize(n_t);
    std::atomic<bool> pole_hit{false};
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (n_t >= 4096)
#endif
    for (int64_t jj = 0; jj < static_cast<int64_t>(n_t); ++jj) {
        const size_t j = static_cast<size_t>(jj);
        p_leaf_out[j] = -m_leaf[j];
        const ExtField qv = gamma - t_packed[j];
        q_leaf_out[j] = qv;
        if (qv.is_zero()) {
            pole_hit.store(true, std::memory_order_relaxed);
        }
    }
    if (pole_hit.load(std::memory_order_relaxed)) {
        throw LogUpPoleAbortError("LogUp-GKR table denominator pole (gamma == T*_j) in " + std::string(sid));
    }
}

#if defined(ARCHZKP_CUDA_ENABLED)
struct OwnedGpuLogUpSegment {
    std::vector<std::vector<Fp>> owned_fp;
    std::vector<std::vector<ExtField>> owned_ext;
    std::vector<ExtField> owned_alphas;
    cuda::GpuLogUpSegmentSource src{};
};

cuda::GpuLogUpColSource bind_gpu_priv_col(const PcsColRef& ref,
                                          Fp scale,
                                          Fp shift,
                                          uint64_t n,
                                          const ProverPcsSession& pcs,
                                          std::vector<std::vector<Fp>>& owned_fp,
                                          const JaggedTreeClaimSink* jagged_sink) {
    cuda::GpuLogUpColSource out{};
    out.scale = scale;
    out.shift = shift;
    ARCHZKP_CHECK(ref.domain_size() == n);
    out.bit_dep_mask = ref.bit_dep_mask();
    const uint64_t expected_sub_sz = 1ULL << static_cast<uint32_t>(std::popcount(out.bit_dep_mask));
    if (!ref.is_ext) {
        out.is_fp = true;
        out.compact_fp = col_compact_range(ref, log2_exact_u64(expected_sub_sz), pcs, jagged_sink);
        if (out.compact_fp.source == nullptr) {
            if (jagged_sink != nullptr && ref.tree_idx == jagged_sink->tree_idx) {
                const auto& entry = jagged_sink->logical_tables[ref.table_id];
                if (entry.num_rows_2d != 0 && entry.log2_domain_2d == log2_exact_u64(expected_sub_sz) &&
                    entry.row_len_2d != (1ULL << entry.log2_col_2d)) {
                    owned_fp.push_back(jagged_sink->materialize_padded_fp(ref.table_id, entry.log2_domain_2d));
                    out.fp_data = owned_fp.back();
                } else {
                    out.fp_data = jagged_sink->raw_slice_fp(ref.table_id);
                    ARCHZKP_CHECK(out.fp_data.size() <= expected_sub_sz);
                }
            } else {
                out.fp_data = table_span_fp(pcs.tree(ref.tree_idx), ref.table_id);
                ARCHZKP_CHECK(out.fp_data.size() == expected_sub_sz);
            }
        }
    } else {
        ARCHZKP_CHECK(jagged_sink == nullptr || ref.tree_idx != jagged_sink->tree_idx);
        out.is_fp = false;
        out.ext_data = table_span_ext(pcs.tree(ref.tree_idx), ref.table_id);
        ARCHZKP_CHECK(out.ext_data.size() == expected_sub_sz);
    }
    return out;
}

cuda::GpuLogUpColSource bind_gpu_lookup_col(const LookupAffineCol& lc,
                                            uint64_t n,
                                            const ProverPcsSession& pcs,
                                            std::vector<std::vector<Fp>>& owned_fp,
                                            std::vector<std::vector<ExtField>>& owned_ext,
                                            const JaggedTreeClaimSink* jagged_sink = nullptr) {
    if (lc.is_public) {
        cuda::GpuLogUpColSource out{};
        out.scale = lc.scale;
        out.shift = lc.shift;
        out.bit_dep_mask = lc.pub_col.bit_dep_mask();
        const uint64_t expected_sub_sz = 1ULL << static_cast<uint32_t>(std::popcount(out.bit_dep_mask));
        if (lc.pub_col.kind == PublicColKind::PHYSICAL_INDEX || lc.pub_col.kind == PublicColKind::LUT_U16) {
            out.is_fp = true;
            out.col_mode = 2U;
            return out;
        }
        if (lc.pub_col.kind == PublicColKind::EQ_POINT || lc.pub_col.kind == PublicColKind::SCALED_EQ_POINT ||
            lc.pub_col.kind == PublicColKind::SCALED_EQ_POINT_MSB_PAIR) {
            const uint32_t sub_ell = static_cast<uint32_t>(lc.pub_col.target_point.size());
            const uint32_t m_lo = sub_ell / 2U;
            const uint32_t m_hi = sub_ell - m_lo;
            const auto pt_sp = std::span<const ExtField>(lc.pub_col.target_point);
            auto eq_lo = build_eq_table(pt_sp.first(m_lo));
            auto eq_hi = build_eq_table(pt_sp.subspan(m_lo, m_hi));
            if (lc.pub_col.kind == PublicColKind::EQ_POINT) {
                if (lc.scale != Fp::one()) {
                    for (auto& e : eq_hi) e *= lc.scale;
                }
            } else if (lc.pub_col.kind == PublicColKind::SCALED_EQ_POINT) {
                const ExtField eff = lc.pub_col.const_ext_val * lc.scale;
                if (eff != ExtField::one()) {
                    for (auto& e : eq_hi) e *= eff;
                }
            } else {
                out.has_msb_pair = 2U;
                out.pair_ext_scale0 = lc.pub_col.const_ext_val * lc.scale;
                out.pair_ext_scale1 = lc.pub_col.pair_ext_val * lc.scale;
            }
            out.is_fp = false;
            out.col_mode = 1U;
            out.kron_m_lo = m_lo;
            owned_ext.push_back(std::move(eq_lo));
            out.kron_eq_lo = owned_ext.back();
            owned_ext.push_back(std::move(eq_hi));
            out.kron_eq_hi = owned_ext.back();
            return out;
        }
        if (lc.pub_col.is_base_field()) {
            out.is_fp = true;
            owned_fp.push_back(lc.pub_col.materialize_sub_fp());
            ARCHZKP_CHECK(owned_fp.back().size() == expected_sub_sz);
            out.fp_data = owned_fp.back();
        } else {
            out.is_fp = false;
            owned_ext.push_back(lc.pub_col.materialize_sub_ext());
            ARCHZKP_CHECK(owned_ext.back().size() == expected_sub_sz);
            out.ext_data = owned_ext.back();
        }
        return out;
    }
    auto out = bind_gpu_priv_col(lc.priv_col, lc.scale, lc.shift, n, pcs, owned_fp, jagged_sink);
    if (lc.has_msb_pair) {
        out.has_msb_pair = 1U;
        out.pair_scale = lc.pair_scale;
        out.pair_shift = lc.pair_shift;
    }
    return out;
}

OwnedGpuLogUpSegment build_gpu_query_segment(const LogUpQuerySpec& qspec,
                                             std::span<const ExtField> alphas,
                                             ExtField gamma,
                                             const ProverPcsSession& pcs,
                                             const JaggedTreeClaimSink* jagged_sink = nullptr) {
    OwnedGpuLogUpSegment seg;
    const size_t d_col = qspec.cols.size();
    seg.owned_fp.reserve(2 * d_col + 2);
    seg.owned_ext.reserve(4 * d_col + 4);
    seg.owned_alphas.reserve(2 * d_col);
    seg.src.num_rows = qspec.num_rows();
    seg.src.negate_p = false;
    seg.src.gamma = gamma;
    seg.src.val_cols.reserve(2 * d_col);
    for (size_t c = 0; c < d_col; ++c) {
        const ExtField al = (c == 0) ? ExtField::one() : alphas[c - 1];
        if (!seg.src.val_cols.empty()) seg.owned_alphas.push_back(al);
        seg.src.val_cols.push_back(
            bind_gpu_lookup_col(qspec.cols[c], seg.src.num_rows, pcs, seg.owned_fp, seg.owned_ext, jagged_sink));
        if (!qspec.cols[c].is_public && qspec.cols[c].has_second_priv) {
            seg.owned_alphas.push_back(al);
            seg.src.val_cols.push_back(bind_gpu_priv_col(
                qspec.cols[c].priv_col2, qspec.cols[c].scale2, Fp::zero(), seg.src.num_rows, pcs, seg.owned_fp, jagged_sink));
        }
    }
    seg.src.alphas = seg.owned_alphas;
    if (qspec.mu_is_public && qspec.mu_pub.kind == PublicColKind::CONST_FP &&
        qspec.mu_pub.const_fp_val == Fp::one()) {
        seg.src.p_is_const_one = true;
    } else {
        seg.src.p_is_const_one = false;
        const LookupAffineCol mu_lc = qspec.mu_is_public ? LookupAffineCol::from_pub(qspec.mu_pub)
                                                         : LookupAffineCol::from_priv(qspec.mu_priv);
        seg.src.p_col = bind_gpu_lookup_col(mu_lc, seg.src.num_rows, pcs, seg.owned_fp, seg.owned_ext, jagged_sink);
    }
    return seg;
}

OwnedGpuLogUpSegment build_gpu_table_segment(const LogUpTableSpec& table,
                                             std::span<const ExtField> alphas,
                                             ExtField gamma,
                                             const ProverPcsSession& pcs,
                                             const JaggedTreeClaimSink* jagged_sink = nullptr) {
    OwnedGpuLogUpSegment seg;
    const size_t d_col = table.cols.size();
    seg.owned_fp.reserve(2 * d_col + 2);
    seg.owned_ext.reserve(4 * d_col + 4);
    seg.owned_alphas.reserve(2 * d_col);
    seg.src.num_rows = table.num_rows();
    seg.src.negate_p = true;
    seg.src.p_is_const_one = false;
    seg.src.gamma = gamma;
    seg.src.val_cols.reserve(2 * d_col);
    for (size_t c = 0; c < d_col; ++c) {
        const ExtField al = (c == 0) ? ExtField::one() : alphas[c - 1];
        if (!seg.src.val_cols.empty()) seg.owned_alphas.push_back(al);
        seg.src.val_cols.push_back(
            bind_gpu_lookup_col(table.cols[c], seg.src.num_rows, pcs, seg.owned_fp, seg.owned_ext, jagged_sink));
        if (!table.cols[c].is_public && table.cols[c].has_second_priv) {
            seg.owned_alphas.push_back(al);
            seg.src.val_cols.push_back(bind_gpu_priv_col(
                table.cols[c].priv_col2, table.cols[c].scale2, Fp::zero(), seg.src.num_rows, pcs, seg.owned_fp, jagged_sink));
        }
    }
    seg.src.alphas = seg.owned_alphas;
    const LookupAffineCol m_lc = table.mult_is_public ? LookupAffineCol::from_pub(table.mult_pub)
                                                      : LookupAffineCol::from_priv(table.mult_priv);
    seg.src.p_col = bind_gpu_lookup_col(m_lc, seg.src.num_rows, pcs, seg.owned_fp, seg.owned_ext, jagged_sink);
    return seg;
}

// Persistent-HBM3 GPU GKR tree prover (0 host ExtField layers, bit-exact transcript with prove_single_gkr_tree!).
GkrTreeProof prove_single_gkr_tree_gpu(std::string_view prefix,
                                       cuda::CudaLogUpGkrTree& gpu_tree,
                                       LinearForm c_p_cur,
                                       LinearForm c_q_cur,
                                       ProverPcsSession& pcs,
                                       Transcript& tr,
                                       std::vector<ExtField>& leaf_point_out,
                                       LinearForm& leaf_cp_out,
                                       LinearForm& leaf_cq_out) {
    const uint32_t ell = gpu_tree.ell();

    GkrTreeProof tp;
    tp.log2_size = ell;
    tp.layer_proofs.resize(ell);

    std::vector<ExtField> r_cur;
    for (uint32_t k = 0; k < ell; ++k) {
        const std::string lpref = std::string(prefix) + "/L" + std::to_string(k);
        const ExtField lam_k = tr.squeeze_ext(lpref + "/lam");

        LinearForm start_k = c_p_cur;
        start_k.add_scaled(c_q_cur, lam_k);

        ARCHZKP_CHECK(k <= 56U && k + 1U < sizeof(size_t) * 8U);
        const auto shp = gkr_layer_shape(k);
        std::array<PcsColRef, 4> vcols;
        for (int c = 0; c < 4; ++c) {
            vcols[c].label = "gkr_v" + std::to_string(c);
            vcols[c].full_shape = shp;
            vcols[c].is_ext = true;
            vcols[c].is_virtual = true;
        }

        PointwisePolyCallback poly;
        poly.degree = 2U;
        poly.priv_degree = 2U;
        poly.eval_ext = [lam_k](const ExtField* v, const ExtField*) -> ExtField {
            return (v[0] * v[3] + v[2] * v[1]) + lam_k * (v[1] * v[3]);
        };

        // Small upper layers (k < 12 and stored inside d_slab): copy tiny layer <= 4096 elems to host.
        if (k < 12U && (k + 1U) <= gpu_tree.slab_max_layer()) {
            const size_t half = size_t(1) << k;
            std::vector<ExtField> pc_s, qc_s;
            gpu_tree.copy_layer_to_host(k + 1U, pc_s, qc_s);
            const std::array<VirtualExtColData, 4> vdata = {
                VirtualExtColData{std::span<const ExtField>(pc_s.data(), half)},
                VirtualExtColData{std::span<const ExtField>(qc_s.data(), half)},
                VirtualExtColData{std::span<const ExtField>(pc_s.data() + half, half)},
                VirtualExtColData{std::span<const ExtField>(qc_s.data() + half, half)},
            };
            auto [zp, zout] = prove_gruen_zerocheck(
                lpref, ZeroCheckMode::EQ_EVAL, shp, vcols, {}, poly, pcs, tr, &start_k, r_cur, vdata);
            tp.layer_proofs[k] = std::move(zp);

            const ExtField xi = tr.squeeze_ext(lpref + "/xi");
            r_cur = std::move(zout.endpoint);
            r_cur.push_back(xi);
            const ExtField om_xi = ExtField::one() - xi;
            c_p_cur = LinearForm{};
            c_p_cur.add_hidden(zout.end_refs[0], om_xi);
            c_p_cur.add_hidden(zout.end_refs[2], xi);
            c_q_cur = LinearForm{};
            c_q_cur.add_hidden(zout.end_refs[1], om_xi);
            c_q_cur.add_hidden(zout.end_refs[3], xi);
            continue;
        }

        // GPU-resident Gruen EQ_EVAL matching prove_gruen_zerocheck transcript bit-for-bit!
        tr.absorb_bytes("zc/stmt", std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(lpref.data()), lpref.size()));
        tr.absorb_u64("zc/mode", static_cast<uint64_t>(ZeroCheckMode::EQ_EVAL));
        tr.absorb_u64("zc/ell", k);
        tr.absorb_u64("zc/deg", 2ULL);
        tr.absorb_u64("zc/pdeg", 2ULL);
        tr.absorb_u64("zc/npriv", 4ULL);
        for (size_t i = 0; i < 4; ++i) vcols[i].absorb_into(tr, "zc/p" + std::to_string(i));
        tr.absorb_u64("zc/npub", 0ULL);
        absorb_zc_roots_and_start_form(tr, pcs, vcols, &start_k);
        tr.absorb_ext_vec("zc/tau_given", r_cur);

        const size_t u_cnt = ZkHidingPoly::total_slots(k, 2U, 2U);
        const uint32_t u_base = pcs.alloc_mask_slots(u_cnt);
        const uint32_t end_base = pcs.alloc_mask_slots(4);
        ZkHidingPoly hpoly{true, k, 2U, 2U, u_base, std::vector<ExtField>(u_cnt)};
        for (size_t i = 0; i < u_cnt; ++i) hpoly.m[i] = pcs.get_mask_value(u_base + static_cast<uint32_t>(i));

        ZeroCheckProof zp;
        zp.mode = ZeroCheckMode::EQ_EVAL;
        zp.num_vars = k;
        zp.degree = 2U;
        zp.priv_degree = 2U;
        zp.num_end_values = 4U;
        zp.hs = hpoly.compute_hs(r_cur);
        zp.round_scalars.resize(static_cast<size_t>(k) * 2ULL);
        tr.absorb_ext("zc/hs", zp.hs);
        const ExtField eps = squeeze_ext_nonzero(tr, "zc/eps");
        ExtField cur = zp.hs + eps * start_k.public_part();

        gpu_tree.begin_layer_with_tau(k, r_cur);
        std::vector<ExtField> gammas(k);
        const uint32_t min_gpu_rounds = gpu_tree.active_stream_rounds();
        constexpr uint32_t kCpuTailBits = 10U;
        const uint32_t r_handoff = std::max(k > kCpuTailBits ? k - kCpuTailBits : 0U, std::min(k, min_gpu_rounds));
        for (uint32_t r = 0; r < r_handoff; ++r) {
            std::array<ExtField, 3> f_ev{};
            gpu_tree.eval_layer_round_gpu_eq(r, lam_k, f_ev);
            std::array<ExtField, 3> c_mono{};
            evals_to_monomial_coeffs(f_ev, c_mono);
            const ExtField g1 = hpoly.u_spatial(r, 1U) + eps * c_mono[1];
            const ExtField g2 = hpoly.u_spatial(r, 2U) + eps * c_mono[2];
            zp.round_scalars[2U * r] = g1;
            zp.round_scalars[2U * r + 1U] = g2;
            tr.absorb_ext("zc/r" + std::to_string(r) + "_g1", g1);
            tr.absorb_ext("zc/r" + std::to_string(r) + "_g2", g2);
            const ExtField g0 = cur - r_cur[r] * (g1 + g2);
            const ExtField gr = tr.squeeze_ext("zc/g" + std::to_string(r));
            gammas[r] = gr;
            cur = (g2 * gr + g1) * gr + g0;
            gpu_tree.fold_layer_round(r, gr);
        }

        std::array<ExtField, 4> ev{};
        if (r_handoff == k) {
            ev = gpu_tree.finish_layer();
        } else {
            std::vector<ExtField> tp0, tq0, tp1, tq1;
            gpu_tree.download_active_layer(tp0, tq0, tp1, tq1);
            for (uint32_t r = r_handoff; r < k; ++r) {
                const uint32_t rem = k - 1U - r;
                const size_t half = size_t(1) << rem;
                const auto eq_tbl = build_eq_table(std::span<const ExtField>(r_cur).subspan(r + 1U, rem));
                ExtField f0 = ExtField::zero();
                ExtField f1 = ExtField::zero();
                ExtField f2 = ExtField::zero();
                for (size_t idx = 0; idx < half; ++idx) {
                    const ExtField w = eq_tbl[idx];
                    const size_t i0 = 2 * idx;
                    const size_t i1 = i0 + 1;
                    const ExtField p0_0 = tp0[i0], p0_1 = tp0[i1];
                    const ExtField q0_0 = tq0[i0], q0_1 = tq0[i1];
                    const ExtField p1_0 = tp1[i0], p1_1 = tp1[i1];
                    const ExtField q1_0 = tq1[i0], q1_1 = tq1[i1];
                    const ExtField t0 = p0_0 + lam_k * q0_0;
                    const ExtField t1 = p0_1 + lam_k * q0_1;
                    const ExtField t2 = (t1 + t1) - t0;
                    const ExtField q0_2 = (q0_1 + q0_1) - q0_0;
                    const ExtField q1_2 = (q1_1 + q1_1) - q1_0;
                    const ExtField p1_2 = (p1_1 + p1_1) - p1_0;
                    f0 += w * (t0 * q1_0 + p1_0 * q0_0);
                    f1 += w * (t1 * q1_1 + p1_1 * q0_1);
                    f2 += w * (t2 * q1_2 + p1_2 * q0_2);
                }
                const std::array<ExtField, 3> f_ev = {f0, f1, f2};
                std::array<ExtField, 3> c_mono{};
                evals_to_monomial_coeffs(f_ev, c_mono);
                const ExtField g1 = hpoly.u_spatial(r, 1U) + eps * c_mono[1];
                const ExtField g2 = hpoly.u_spatial(r, 2U) + eps * c_mono[2];
                zp.round_scalars[2U * r] = g1;
                zp.round_scalars[2U * r + 1U] = g2;
                tr.absorb_ext("zc/r" + std::to_string(r) + "_g1", g1);
                tr.absorb_ext("zc/r" + std::to_string(r) + "_g2", g2);
                const ExtField g0 = cur - r_cur[r] * (g1 + g2);
                const ExtField gr = tr.squeeze_ext("zc/g" + std::to_string(r));
                gammas[r] = gr;
                cur = (g2 * gr + g1) * gr + g0;
                for (size_t i = 0; i < half; ++i) {
                    tp0[i] = tp0[2 * i] + gr * (tp0[2 * i + 1] - tp0[2 * i]);
                    tq0[i] = tq0[2 * i] + gr * (tq0[2 * i + 1] - tq0[2 * i]);
                    tp1[i] = tp1[2 * i] + gr * (tp1[2 * i + 1] - tp1[2 * i]);
                    tq1[i] = tq1[2 * i] + gr * (tq1[2 * i + 1] - tq1[2 * i]);
                }
            }
            ev = {tp0[0], tq0[0], tp1[0], tq1[0]};
        }
        std::array<ExtField, 4> dl{};
        for (int c = 0; c < 4; ++c) dl[c] = pcs.get_mask_value(end_base + static_cast<uint32_t>(c));
        std::array<ExtField, 3> py_ev{};
        for (uint32_t yv = 0; yv <= 2U; ++yv) {
            const Fp yf = Fp::from_raw_unchecked(yv);
            ExtField sv[4];
            for (int c = 0; c < 4; ++c) sv[c] = ev[c] + dl[c] * yf;
            py_ev[yv] = poly.eval_ext(sv, nullptr);
        }
        std::array<ExtField, 3> py_m{};
        evals_to_monomial_coeffs(py_ev, py_m);
        zp.y_coeffs = {hpoly.u_y(1U) + eps * py_m[1], hpoly.u_y(2U) + eps * py_m[2]};
        tr.absorb_ext("zc/yq1", zp.y_coeffs[0]);
        tr.absorb_ext("zc/yq2", zp.y_coeffs[1]);
        const ExtField beta = squeeze_ext_nonzero(tr, "zc/beta");
        cur += zp.y_coeffs[0] * beta + zp.y_coeffs[1] * (beta * beta);
        zp.end_values.resize(4);
        std::array<HiddenScalarRef, 4> refs{};
        for (int c = 0; c < 4; ++c) {
            zp.end_values[c] = ev[c] + beta * dl[c];
            refs[c] = HiddenScalarRef{end_base + static_cast<uint32_t>(c), zp.end_values[c], beta};
            tr.absorb_ext("zc/vhat" + std::to_string(c), zp.end_values[c]);
        }
        const ExtField s0 = poly.eval_ext(zp.end_values.data(), nullptr);
        LinearForm cl0;
        ZkHidingPoly::add_eval_to_claim(true, k, 2U, 2U, u_base, gammas, beta, cl0);
        for (const auto& [slot, coeff] : start_k.mask_terms) cl0.add_mask(slot, -(eps * coeff));
        for (const auto& tm : start_k.table_terms) cl0.add_table_eval(tm.tree_idx, tm.table_id, tm.point, -(eps * tm.coeff));
        for (const auto& bm : start_k.bilinear_terms) cl0.add_bilinear(bm.tree_idx, bm.q_row, bm.q_col, -(eps * bm.coeff));
        cl0.add_const(eps * s0 - cur);
        pcs.add_claim(std::move(cl0));

        tp.layer_proofs[k] = std::move(zp);
        const ExtField xi = tr.squeeze_ext(lpref + "/xi");
        r_cur = gammas;
        r_cur.push_back(xi);
        const ExtField om_xi = ExtField::one() - xi;
        c_p_cur = LinearForm{};
        c_p_cur.add_hidden(refs[0], om_xi);
        c_p_cur.add_hidden(refs[2], xi);
        c_q_cur = LinearForm{};
        c_q_cur.add_hidden(refs[1], om_xi);
        c_q_cur.add_hidden(refs[3], xi);
    }

    leaf_point_out = std::move(r_cur);
    leaf_cp_out = std::move(c_p_cur);
    leaf_cq_out = std::move(c_q_cur);
    return tp;
}
#endif

// Build binary fraction-addition GKR layers from leaf vectors (p_leaf, q_leaf) of size 2^ell.
// layers_p[k], layers_q[k] have size 2^k for k = 0 .. ell (root at [0][0], leaves at [ell]).
void build_gkr_fraction_layers(std::vector<ExtField> p_leaf,
                               std::vector<ExtField> q_leaf,
                               bool prefer_cuda,
                               std::vector<std::vector<ExtField>>& layers_p,
                               std::vector<std::vector<ExtField>>& layers_q) {
    const uint64_t n = p_leaf.size();
    ARCHZKP_CHECK(is_pow2_u64(n) && q_leaf.size() == n);
    const uint32_t ell = log2_exact_u64(n);
    layers_p.resize(ell + 1U);
    layers_q.resize(ell + 1U);
    layers_p[ell] = std::move(p_leaf);
    layers_q[ell] = std::move(q_leaf);

    for (int k = static_cast<int>(ell) - 1; k >= 0; --k) {
        const size_t half = size_t(1) << static_cast<uint32_t>(k);
        const auto& pc = layers_p[static_cast<size_t>(k + 1)];
        const auto& qc = layers_q[static_cast<size_t>(k + 1)];
        auto& pn = layers_p[static_cast<size_t>(k)];
        auto& qn = layers_q[static_cast<size_t>(k)];
        pn.resize(half);
        qn.resize(half);
#if defined(ARCHZKP_CUDA_ENABLED)
        if (prefer_cuda && half >= 4096 && is_cuda_available()) {
            cuda::cuda_logup_gkr_reduce_layer(pc, qc, pn, qn);
            continue;
        }
#else
        (void)prefer_cuda;
#endif
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (half >= 1024)
#endif
        for (int64_t x = 0; x < static_cast<int64_t>(half); ++x) {
            const size_t ux = static_cast<size_t>(x);
            const ExtField p0 = pc[ux];
            const ExtField q0 = qc[ux];
            const ExtField p1 = pc[ux + half];
            const ExtField q1 = qc[ux + half];
            pn[ux] = p0 * q1 + p1 * q0;
            qn[ux] = q0 * q1;
        }
    }
}

// Prove one GKR fraction-addition tree from root hidden forms (c_p_root, c_q_root) down to leaf point & claims.
// Consumes and immediately frees each layer_p[k+1]/layer_q[k+1] after r = 0 (zero-copy spans on r = 0),
// cutting 8B peak host RAM inside prove_single_gkr_tree from 168 GiB down to 72 GiB!
GkrTreeProof prove_single_gkr_tree(std::string_view prefix,
                                   std::vector<std::vector<ExtField>>& layers_p,
                                   std::vector<std::vector<ExtField>>& layers_q,
                                   LinearForm c_p_cur,
                                   LinearForm c_q_cur,
                                   bool prefer_layer_cuda,
                                   ProverPcsSession& pcs,
                                   Transcript& tr,
                                   std::vector<ExtField>& leaf_point_out,
                                   LinearForm& leaf_cp_out,
                                   LinearForm& leaf_cq_out) {
    const uint32_t ell = static_cast<uint32_t>(layers_p.size() - 1U);
    GkrTreeProof tp;
    tp.log2_size = ell;
    tp.layer_proofs.resize(ell);

    if (!layers_p.empty()) {
        std::vector<ExtField>{}.swap(layers_p[0]);
        std::vector<ExtField>{}.swap(layers_q[0]);
    }

    std::vector<ExtField> r_cur;
    for (uint32_t k = 0; k < ell; ++k) {
        const std::string lpref = std::string(prefix) + "/L" + std::to_string(k);
        const ExtField lam_k = tr.squeeze_ext(lpref + "/lam");

        LinearForm start_k = c_p_cur;
        start_k.add_scaled(c_q_cur, lam_k);

        ARCHZKP_CHECK(k <= 56U && k + 1U < sizeof(size_t) * 8U);
        const size_t half = size_t(1) << k;
        auto& pc = layers_p[k + 1U];
        auto& qc = layers_q[k + 1U];
        ARCHZKP_CHECK(pc.size() == 2 * half && qc.size() == 2 * half);

        const auto shp = gkr_layer_shape(k);
        std::array<PcsColRef, 4> vcols;
        for (int c = 0; c < 4; ++c) {
            vcols[c].label = "gkr_v" + std::to_string(c);
            vcols[c].full_shape = shp;
            vcols[c].is_ext = true;
            vcols[c].is_virtual = true;
        }

        PointwisePolyCallback poly;
        poly.degree = 2U;
        poly.priv_degree = 2U;
        poly.eval_ext = [lam_k](const ExtField* v, const ExtField*) -> ExtField {
            return (v[0] * v[3] + v[2] * v[1]) + lam_k * (v[1] * v[3]);
        };

        // Fast path for large GKR layers when CUDA is available: zero-copy spans on r = 0 + immediate layer free!
        if (k >= 12U && pcs.prefer_cuda() && is_cuda_available()) {
            // Specialized GPU-accelerated Gruen EQ_EVAL matching prove_gruen_zerocheck transcript bit-for-bit!
            tr.absorb_bytes("zc/stmt", std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(lpref.data()), lpref.size()));
            tr.absorb_u64("zc/mode", static_cast<uint64_t>(ZeroCheckMode::EQ_EVAL));
            tr.absorb_u64("zc/ell", k);
            tr.absorb_u64("zc/deg", 2ULL);
            tr.absorb_u64("zc/pdeg", 2ULL);
            tr.absorb_u64("zc/npriv", 4ULL);
            for (size_t i = 0; i < 4; ++i) vcols[i].absorb_into(tr, "zc/p" + std::to_string(i));
            tr.absorb_u64("zc/npub", 0ULL);
            absorb_zc_roots_and_start_form(tr, pcs, vcols, &start_k);
            tr.absorb_ext_vec("zc/tau_given", r_cur);

            const size_t u_cnt = ZkHidingPoly::total_slots(k, 2U, 2U);
            const uint32_t u_base = pcs.alloc_mask_slots(u_cnt);
            const uint32_t end_base = pcs.alloc_mask_slots(4);
            ZkHidingPoly hpoly{true, k, 2U, 2U, u_base, std::vector<ExtField>(u_cnt)};
            for (size_t i = 0; i < u_cnt; ++i) hpoly.m[i] = pcs.get_mask_value(u_base + static_cast<uint32_t>(i));

            ZeroCheckProof zp;
            zp.mode = ZeroCheckMode::EQ_EVAL;
            zp.num_vars = k;
            zp.degree = 2U;
            zp.priv_degree = 2U;
            zp.num_end_values = 4U;
            zp.hs = hpoly.compute_hs(r_cur);
            zp.round_scalars.resize(static_cast<size_t>(k) * 2ULL);
            tr.absorb_ext("zc/hs", zp.hs);
            const ExtField eps = squeeze_ext_nonzero(tr, "zc/eps");
            ExtField cur = zp.hs + eps * start_k.public_part();

            std::array<ExtField, 4> ev{};
            std::vector<ExtField> gammas(k);

            bool used_resident_layer = false;
#if defined(ARCHZKP_CUDA_ENABLED)
            const uint64_t need_layer_vram = 6ULL * static_cast<uint64_t>(half) * sizeof(ExtField) + (1024ULL << 20);
            if (prefer_layer_cuda && cuda::cuda_query_free_vram_bytes() >= need_layer_vram) {
                cuda::CudaLogUpGkrLayerSession layer_sess(
                    std::span<const ExtField>(pc.data(), half),
                    std::span<const ExtField>(qc.data(), half),
                    std::span<const ExtField>(pc.data() + half, half),
                    std::span<const ExtField>(qc.data() + half, half));
                std::vector<ExtField>{}.swap(pc);
                std::vector<ExtField>{}.swap(qc);

                for (uint32_t r = 0; r < k; ++r) {
                    const uint32_t rem = k - 1U - r;
                    const uint32_t m_lo = rem / 2U;
                    const uint32_t m_hi = rem - m_lo;
                    const auto eq_lo = build_eq_table(std::span<const ExtField>(r_cur).subspan(r + 1U, m_lo));
                    const auto eq_hi = build_eq_table(std::span<const ExtField>(r_cur).subspan(r + 1U + m_lo, m_hi));

                    std::array<ExtField, 3> f_ev{};
                    layer_sess.eval_round(eq_lo, eq_hi, lam_k, f_ev);
                    std::array<ExtField, 3> c_mono{};
                    evals_to_monomial_coeffs(f_ev, c_mono);
                    const ExtField g1 = hpoly.u_spatial(r, 1U) + eps * c_mono[1];
                    const ExtField g2 = hpoly.u_spatial(r, 2U) + eps * c_mono[2];
                    zp.round_scalars[2U * r] = g1;
                    zp.round_scalars[2U * r + 1U] = g2;
                    tr.absorb_ext("zc/r" + std::to_string(r) + "_g1", g1);
                    tr.absorb_ext("zc/r" + std::to_string(r) + "_g2", g2);
                    const ExtField g0 = cur - r_cur[r] * (g1 + g2);
                    const ExtField gr = tr.squeeze_ext("zc/g" + std::to_string(r));
                    gammas[r] = gr;
                    cur = (g2 * gr + g1) * gr + g0;
                    layer_sess.fold_round(gr);
                }
                ev = layer_sess.fetch_endpoints();
                used_resident_layer = true;
            }
#else
            (void)prefer_layer_cuda;
#endif
            if (!used_resident_layer) {
                std::vector<ExtField> cur_p0, cur_q0, cur_p1, cur_q1;

                for (uint32_t r = 0; r < k; ++r) {
                    const uint32_t rem = k - 1U - r;
                    const uint32_t m_lo = rem / 2U;
                    const uint32_t m_hi = rem - m_lo;
                    const auto eq_lo = build_eq_table(std::span<const ExtField>(r_cur).subspan(r + 1U, m_lo));
                    const auto eq_hi = build_eq_table(std::span<const ExtField>(r_cur).subspan(r + 1U + m_lo, m_hi));

                    const std::span<const ExtField> s_p0 =
                        (r == 0U) ? std::span<const ExtField>(pc.data(), half) : std::span<const ExtField>(cur_p0);
                    const std::span<const ExtField> s_q0 =
                        (r == 0U) ? std::span<const ExtField>(qc.data(), half) : std::span<const ExtField>(cur_q0);
                    const std::span<const ExtField> s_p1 =
                        (r == 0U) ? std::span<const ExtField>(pc.data() + half, half) : std::span<const ExtField>(cur_p1);
                    const std::span<const ExtField> s_q1 =
                        (r == 0U) ? std::span<const ExtField>(qc.data() + half, half) : std::span<const ExtField>(cur_q1);

                    std::array<ExtField, 3> f_ev{};
                    compute_logup_gkr_layer_round_evals(s_p0, s_q0, s_p1, s_q1, eq_lo, eq_hi,
                                                       lam_k, prefer_layer_cuda, f_ev);
                    std::array<ExtField, 3> c_mono{};
                    evals_to_monomial_coeffs(f_ev, c_mono);
                    const ExtField g1 = hpoly.u_spatial(r, 1U) + eps * c_mono[1];
                    const ExtField g2 = hpoly.u_spatial(r, 2U) + eps * c_mono[2];
                    zp.round_scalars[2U * r] = g1;
                    zp.round_scalars[2U * r + 1U] = g2;
                    tr.absorb_ext("zc/r" + std::to_string(r) + "_g1", g1);
                    tr.absorb_ext("zc/r" + std::to_string(r) + "_g2", g2);
                    const ExtField g0 = cur - r_cur[r] * (g1 + g2);
                    const ExtField gr = tr.squeeze_ext("zc/g" + std::to_string(r));
                    gammas[r] = gr;
                    cur = (g2 * gr + g1) * gr + g0;

                    const size_t nh = s_p0.size() >> 1;
                    auto fold_one = [&](std::span<const ExtField> src, std::vector<ExtField>& dst) {
                        dst.resize(nh);
#if defined(ARCHZKP_CUDA_ENABLED)
                        const size_t fold_bytes = 3 * sizeof(ExtField) * std::min(nh, size_t(1) << 22);
                        if (prefer_layer_cuda && nh >= 4096 &&
                            cuda::cuda_query_free_vram_bytes() >= fold_bytes + (256ULL << 20)) {
                            cuda::cuda_fold_mle_ext(src, gr, dst);
                            return;
                        }
#endif
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (nh >= 4096)
#endif
                        for (int64_t ii = 0; ii < static_cast<int64_t>(nh); ++ii) {
                            const size_t i = static_cast<size_t>(ii);
                            dst[i] = src[2 * i] + gr * (src[2 * i + 1] - src[2 * i]);
                        }
                    };
                    std::vector<ExtField> np0, np1, nq0, nq1;
                    fold_one(s_p0, np0);
                    fold_one(s_p1, np1);
                    if (r == 0U) {
                        // Release full-width layers_p[k+1] BEFORE allocating nq0/nq1 (-12 GiB extra peak RAM on 8B!)
                        std::vector<ExtField>{}.swap(pc);
                    }
                    fold_one(s_q0, nq0);
                    fold_one(s_q1, nq1);
                    if (r == 0U) {
                        std::vector<ExtField>{}.swap(qc);
                    }
                    cur_p0 = std::move(np0);
                    cur_q0 = std::move(nq0);
                    cur_p1 = std::move(np1);
                    cur_q1 = std::move(nq1);
                }
                ev = {cur_p0[0], cur_q0[0], cur_p1[0], cur_q1[0]};
            }
            std::array<ExtField, 4> dl{};
            for (int c = 0; c < 4; ++c) dl[c] = pcs.get_mask_value(end_base + static_cast<uint32_t>(c));
            std::array<ExtField, 3> py_ev{};
            for (uint32_t yv = 0; yv <= 2U; ++yv) {
                const Fp yf = Fp::from_raw_unchecked(yv);
                ExtField sv[4];
                for (int c = 0; c < 4; ++c) sv[c] = ev[c] + dl[c] * yf;
                py_ev[yv] = poly.eval_ext(sv, nullptr);
            }
            std::array<ExtField, 3> py_m{};
            evals_to_monomial_coeffs(py_ev, py_m);
            zp.y_coeffs = {hpoly.u_y(1U) + eps * py_m[1], hpoly.u_y(2U) + eps * py_m[2]};
            tr.absorb_ext("zc/yq1", zp.y_coeffs[0]);
            tr.absorb_ext("zc/yq2", zp.y_coeffs[1]);
            const ExtField beta = squeeze_ext_nonzero(tr, "zc/beta");
            cur += zp.y_coeffs[0] * beta + zp.y_coeffs[1] * (beta * beta);
            zp.end_values.resize(4);
            std::array<HiddenScalarRef, 4> refs{};
            for (int c = 0; c < 4; ++c) {
                zp.end_values[c] = ev[c] + beta * dl[c];
                refs[c] = HiddenScalarRef{end_base + static_cast<uint32_t>(c), zp.end_values[c], beta};
                tr.absorb_ext("zc/vhat" + std::to_string(c), zp.end_values[c]);
            }
            const ExtField s0 = poly.eval_ext(zp.end_values.data(), nullptr);
            LinearForm cl0;
            ZkHidingPoly::add_eval_to_claim(true, k, 2U, 2U, u_base, gammas, beta, cl0);
            for (const auto& [slot, coeff] : start_k.mask_terms) cl0.add_mask(slot, -(eps * coeff));
            for (const auto& tm : start_k.table_terms) cl0.add_table_eval(tm.tree_idx, tm.table_id, tm.point, -(eps * tm.coeff));
            cl0.add_const(eps * s0 - cur);
            pcs.add_claim(std::move(cl0));

            tp.layer_proofs[k] = std::move(zp);
            const ExtField xi = tr.squeeze_ext(lpref + "/xi");
            r_cur = gammas;
            r_cur.push_back(xi);
            const ExtField om_xi = ExtField::one() - xi;
            c_p_cur = LinearForm{};
            c_p_cur.add_hidden(refs[0], om_xi);
            c_p_cur.add_hidden(refs[2], xi);
            c_q_cur = LinearForm{};
            c_q_cur.add_hidden(refs[1], om_xi);
            c_q_cur.add_hidden(refs[3], xi);
            continue;
        }

        const std::array<VirtualExtColData, 4> vdata = {
            VirtualExtColData{std::span<const ExtField>(pc.data(), half)},
            VirtualExtColData{std::span<const ExtField>(qc.data(), half)},
            VirtualExtColData{std::span<const ExtField>(pc.data() + half, half)},
            VirtualExtColData{std::span<const ExtField>(qc.data() + half, half)},
        };
        auto [zp, zout] = prove_gruen_zerocheck(
            lpref, ZeroCheckMode::EQ_EVAL, shp, vcols, {}, poly, pcs, tr, &start_k, r_cur, vdata);
        std::vector<ExtField>{}.swap(pc);
        std::vector<ExtField>{}.swap(qc);
        tp.layer_proofs[k] = std::move(zp);

        const ExtField xi = tr.squeeze_ext(lpref + "/xi");
        r_cur = std::move(zout.endpoint);
        r_cur.push_back(xi);

        const ExtField om_xi = ExtField::one() - xi;
        c_p_cur = LinearForm{};
        c_p_cur.add_hidden(zout.end_refs[0], om_xi);
        c_p_cur.add_hidden(zout.end_refs[2], xi);

        c_q_cur = LinearForm{};
        c_q_cur.add_hidden(zout.end_refs[1], om_xi);
        c_q_cur.add_hidden(zout.end_refs[3], xi);
    }

    leaf_point_out = std::move(r_cur);
    leaf_cp_out = std::move(c_p_cur);
    leaf_cq_out = std::move(c_q_cur);
    return tp;
}

void verify_single_gkr_tree(std::string_view prefix,
                            const GkrTreeProof& tp,
                            LinearForm c_p_cur,
                            LinearForm c_q_cur,
                            VerifierPcsSession& pcs,
                            Transcript& tr,
                            std::vector<ExtField>& leaf_point_out,
                            LinearForm& leaf_cp_out,
                            LinearForm& leaf_cq_out) {
    const uint32_t ell = tp.log2_size;
    if (tp.layer_proofs.size() != ell) {
        throw std::runtime_error("Verifier: GkrTreeProof layer count mismatch");
    }

    std::vector<ExtField> r_cur;
    for (uint32_t k = 0; k < ell; ++k) {
        const std::string lpref = std::string(prefix) + "/L" + std::to_string(k);
        const ExtField lam_k = tr.squeeze_ext(lpref + "/lam");

        LinearForm start_k = c_p_cur;
        start_k.add_scaled(c_q_cur, lam_k);

        ARCHZKP_CHECK(k <= 56U);
        const auto shp = gkr_layer_shape(k);
        std::array<PcsColRef, 4> vcols;
        for (int c = 0; c < 4; ++c) {
            vcols[c].label = "gkr_v" + std::to_string(c);
            vcols[c].full_shape = shp;
            vcols[c].is_ext = true;
            vcols[c].is_virtual = true;
        }

        PointwisePolyCallback poly;
        poly.degree = 2U;
        poly.priv_degree = 2U;
        poly.eval_ext = [lam_k](const ExtField* v, const ExtField*) -> ExtField {
            return (v[0] * v[3] + v[2] * v[1]) + lam_k * (v[1] * v[3]);
        };

        const auto zout = verify_gruen_zerocheck(
            lpref, ZeroCheckMode::EQ_EVAL, shp, vcols, {}, poly, tp.layer_proofs[k], pcs, tr, &start_k, r_cur);

        const ExtField xi = tr.squeeze_ext(lpref + "/xi");
        r_cur = zout.endpoint;
        r_cur.push_back(xi);

        const ExtField om_xi = ExtField::one() - xi;
        c_p_cur = LinearForm{};
        c_p_cur.add_hidden(zout.end_refs[0], om_xi);
        c_p_cur.add_hidden(zout.end_refs[2], xi);

        c_q_cur = LinearForm{};
        c_q_cur.add_hidden(zout.end_refs[1], om_xi);
        c_q_cur.add_hidden(zout.end_refs[3], xi);
    }

    leaf_point_out = std::move(r_cur);
    leaf_cp_out = std::move(c_p_cur);
    leaf_cq_out = std::move(c_q_cur);
}

void validate_logup_specs(std::span<const LogUpQuerySpec> queries,
                          const LogUpTableSpec& table) {
    ARCHZKP_CHECK(!queries.empty());
    const size_t d_col = table.cols.size();
    ARCHZKP_CHECK(d_col >= 1U);

    constexpr uint64_t kMaxLogUpTotalRows = 1ULL << 57;
    const uint64_t tbl_rows = table.num_rows();
    ARCHZKP_CHECK(tbl_rows <= kMaxLogUpTotalRows);

    uint64_t sum_query_rows = 0ULL;
    for (const auto& q : queries) {
        const uint64_t q_rows = q.num_rows();
        ARCHZKP_CHECK(q_rows <= kMaxLogUpTotalRows - sum_query_rows);
        sum_query_rows += q_rows;

        ARCHZKP_CHECK(q.cols.size() == d_col);
        for (const auto& col : q.cols) {
            if (col.is_public) {
                validate_pub_col_against_stmt(q.full_shape, col.pub_col);
            } else {
                ARCHZKP_CHECK(!col.priv_col.is_virtual);
                validate_priv_col_against_stmt(q.full_shape, col.priv_col);
                if (col.has_second_priv) {
                    ARCHZKP_CHECK(!col.has_msb_pair && !col.priv_col2.is_virtual);
                    validate_priv_col_against_stmt(q.full_shape, col.priv_col2);
                }
                if (col.has_msb_pair) {
                    ARCHZKP_CHECK(!col.priv_col.is_ext && !q.full_shape.empty() && q.full_shape[0] == 2U);
                    ARCHZKP_CHECK(col.priv_col.kept_axes.size() == q.full_shape.size() - 1U);
                    for (size_t ax_i = 0; ax_i < col.priv_col.kept_axes.size(); ++ax_i) {
                        ARCHZKP_CHECK(col.priv_col.kept_axes[ax_i] == static_cast<uint32_t>(ax_i + 1U));
                    }
                }
            }
        }
        if (q.mu_is_public) {
            validate_pub_col_against_stmt(q.full_shape, q.mu_pub);
        } else {
            ARCHZKP_CHECK(!q.mu_priv.is_virtual);
            validate_priv_col_against_stmt(q.full_shape, q.mu_priv);
        }
    }
    ARCHZKP_CHECK(sum_query_rows < GOLDILOCKS_P);
    ARCHZKP_CHECK(tbl_rows <= kMaxLogUpTotalRows - sum_query_rows);

    for (const auto& col : table.cols) {
        if (col.is_public) {
            validate_pub_col_against_stmt(table.full_shape, col.pub_col);
        } else {
            ARCHZKP_CHECK(!col.priv_col.is_virtual);
            validate_priv_col_against_stmt(table.full_shape, col.priv_col);
            if (col.has_second_priv) {
                ARCHZKP_CHECK(!col.priv_col2.is_virtual);
                validate_priv_col_against_stmt(table.full_shape, col.priv_col2);
            }
        }
    }
    if (table.mult_is_public) {
        validate_pub_col_against_stmt(table.full_shape, table.mult_pub);
    } else {
        ARCHZKP_CHECK(!table.mult_priv.is_virtual);
        validate_priv_col_against_stmt(table.full_shape, table.mult_priv);
    }
}

}  // namespace

LogUpGkrProof prove_logup_gkr(std::string_view stmt_id,
                              std::span<const LogUpQuerySpec> queries,
                              const LogUpTableSpec& table,
                              ProverPcsSession& pcs,
                              Transcript& tr,
                              JaggedTreeClaimSink* jagged_sink) {
    validate_logup_specs(queries, table);
    const size_t K = queries.size();
    const size_t d_col = table.cols.size();

    const std::string sid(stmt_id);
    tr.absorb_bytes("lu/stmt", std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(sid.data()), sid.size()));
    tr.absorb_u64("lu/K", K);
    tr.absorb_u64("lu/d_col", d_col);
    for (size_t s = 0; s < K; ++s) queries[s].absorb_into(tr, "lu/q" + std::to_string(s));
    table.absorb_into(tr, "lu/tbl");
    absorb_logup_roots(tr, pcs, queries, table);

    // Squeeze tuple-packing challenges alpha_1..alpha_{d_col-1} and denominator shift gamma
    const auto alphas = (d_col > 1) ? tr.squeeze_ext_vec("lu/alphas", d_col - 1) : std::vector<ExtField>{};
    const ExtField gamma = tr.squeeze_ext("lu/gamma");

    // Pass 1 computes segment roots (A_s, B_s), retaining selected GPU trees or streamed upper layers.
    std::vector<ExtField> q_root_a(K), q_root_b(K);
#if defined(ARCHZKP_CUDA_ENABLED)
    // Automatically compact huge uncached host Fp columns (>= 2^26 elems) into u8 / u8_4k / u16 HBM3
    // (4x-8x smaller than raw Fp!) with per-segment lifecycle and rebuilt-aware eviction so giant
    // multi-segment lookups (e.g. 8B Setup su/lu_u16 W_lo 16 GiB + W_hi 8 GiB) never starve CudaLogUpGkrTree!
    cuda::ScopedGpuCompactFpCache compact_fp_cache;
    struct GiantCompactSpan {
        std::span<const Fp> span{};
        size_t first_use_step = 0ULL;
        size_t last_use_step = 0ULL;
        uint64_t est_bytes = 0ULL;
        uint32_t pinned_ref_count = 0U;
    };
    std::vector<GiantCompactSpan> giant_spans;
    std::vector<std::vector<size_t>> step_giant_ids(K + 1ULL);
    std::vector<std::vector<std::span<const Fp>>> step_all_fp_spans(K + 1ULL);

    if (pcs.prefer_cuda() && d_col <= 8U && is_cuda_available()) {
        auto register_giant_priv = [&](size_t step, const PcsColRef& ref) {
            if (ref.is_ext || ref.is_virtual || ref.is_single_elem) return;
            const auto& tree = pcs.tree(ref.tree_idx);
            if (tree.has_compact_source()) return;
            std::span<const Fp> sp{};
            if (jagged_sink != nullptr && ref.tree_idx == jagged_sink->tree_idx) {
                sp = jagged_sink->raw_slice_fp(ref.table_id);
            } else {
                if (tree.layout().is_ext) return;
                sp = table_span_fp(tree, ref.table_id);
            }
            if (!sp.empty()) {
                step_all_fp_spans[step].push_back(sp);
            }
            if (sp.size() < (1ULL << 26)) return;
            if (compact_fp_cache.is_cached_fp(sp)) return;

            size_t gid = giant_spans.size();
            for (size_t i = 0; i < giant_spans.size(); ++i) {
                if (giant_spans[i].span.data() == sp.data() && giant_spans[i].span.size() == sp.size()) {
                    gid = i;
                    break;
                }
            }
            if (gid == giant_spans.size()) {
                const uint64_t est_b = cuda::ScopedGpuCompactFpCache::estimate_compact_bytes(sp);
                if (est_b == 0ULL) return;
                giant_spans.push_back(GiantCompactSpan{sp, step, step, est_b, 0U});
            } else {
                giant_spans[gid].last_use_step = std::max(giant_spans[gid].last_use_step, step);
            }
            auto& ids = step_giant_ids[step];
            if (std::find(ids.begin(), ids.end(), gid) == ids.end()) {
                ids.push_back(gid);
            }
        };
        auto register_giant_col = [&](size_t step, const LookupAffineCol& lc) {
            if (!lc.is_public) {
                register_giant_priv(step, lc.priv_col);
                if (lc.has_second_priv) register_giant_priv(step, lc.priv_col2);
            }
        };
        for (size_t s = 0; s < K; ++s) {
            for (const auto& c : queries[s].cols) register_giant_col(s, c);
            if (!queries[s].mu_is_public) register_giant_priv(s, queries[s].mu_priv);
        }
        for (const auto& c : table.cols) register_giant_col(K, c);
        if (!table.mult_is_public) register_giant_priv(K, table.mult_priv);
    }

    auto spans_overlap = [](std::span<const Fp> a, std::span<const Fp> b) noexcept -> bool {
        if (a.empty() || b.empty()) return false;
        if (a.size() > (static_cast<size_t>(UINTPTR_MAX) / sizeof(Fp)) ||
            b.size() > (static_cast<size_t>(UINTPTR_MAX) / sizeof(Fp))) {
            return true;
        }
        const uintptr_t a_beg = reinterpret_cast<uintptr_t>(a.data());
        const uintptr_t b_beg = reinterpret_cast<uintptr_t>(b.data());
        const uintptr_t a_bytes = static_cast<uintptr_t>(a.size() * sizeof(Fp));
        const uintptr_t b_bytes = static_cast<uintptr_t>(b.size() * sizeof(Fp));
        const uintptr_t a_end = (a_beg <= UINTPTR_MAX - a_bytes) ? (a_beg + a_bytes) : UINTPTR_MAX;
        const uintptr_t b_end = (b_beg <= UINTPTR_MAX - b_bytes) ? (b_beg + b_bytes) : UINTPTR_MAX;
        return !(a_end <= b_beg || b_end <= a_beg);
    };
    for (size_t i = 0; i < giant_spans.size(); ++i) {
        for (size_t step = 0; step <= K; ++step) {
            for (const auto& sp : step_all_fp_spans[step]) {
                if (spans_overlap(giant_spans[i].span, sp)) {
                    giant_spans[i].last_use_step = std::max(giant_spans[i].last_use_step, step);
                }
            }
        }
    }

    auto step_uses_giant = [&](size_t step, size_t gid) noexcept -> bool {
        const auto& target = giant_spans[gid].span;
        for (size_t used_gid : step_giant_ids[step]) {
            if (used_gid == gid || spans_overlap(giant_spans[used_gid].span, target)) {
                return true;
            }
        }
        for (const auto& sp : step_all_fp_spans[step]) {
            if (spans_overlap(sp, target)) {
                return true;
            }
        }
        return false;
    };
    auto pin_step_giants = [&](size_t step) noexcept {
        for (size_t gid = 0; gid < giant_spans.size(); ++gid) {
            if (step_uses_giant(step, gid)) {
                ++giant_spans[gid].pinned_ref_count;
            }
        }
    };
    auto unpin_step_giants = [&](size_t step) noexcept {
        for (size_t gid = 0; gid < giant_spans.size(); ++gid) {
            if (step_uses_giant(step, gid) && giant_spans[gid].pinned_ref_count > 0U) {
                --giant_spans[gid].pinned_ref_count;
            }
        }
    };
    auto ensure_step_giants_pass1 = [&](size_t step) {
        constexpr uint64_t kPass1Headroom = 3ULL << 30;
        for (size_t gid : step_giant_ids[step]) {
            const auto& gs = giant_spans[gid];
            if (compact_fp_cache.is_cached_fp(gs.span)) continue;
            if (cuda::cuda_iop_effective_free_vram_bytes() < gs.est_bytes + kPass1Headroom) {
                for (size_t og = 0; og < giant_spans.size(); ++og) {
                    if (step_uses_giant(step, og) || giant_spans[og].pinned_ref_count > 0U) continue;
                    if (compact_fp_cache.owned_vram_bytes_for(giant_spans[og].span) > 0ULL) {
                        (void)compact_fp_cache.release_span(giant_spans[og].span);
                        if (cuda::cuda_iop_effective_free_vram_bytes() >= gs.est_bytes + kPass1Headroom) break;
                    }
                }
            }
            (void)compact_fp_cache.try_cache_compact_fp(gs.span, kPass1Headroom);
        }
    };
    auto release_expired_giants_after_step = [&](size_t step) {
        for (size_t gid = 0; gid < giant_spans.size(); ++gid) {
            if (step_uses_giant(step, gid) &&
                giant_spans[gid].last_use_step <= step &&
                giant_spans[gid].pinned_ref_count == 0U) {
                (void)compact_fp_cache.release_span(giant_spans[gid].span);
            }
        }
    };

    std::vector<cuda::CudaLogUpGkrUpperLayers> cached_upper(K + 1ULL);
    uint64_t upper_cache_budget = 4ULL << 30;
    auto reduce_gpu_root = [&](size_t step, const cuda::GpuLogUpSegmentSource& src, bool& pole_hit) {
        auto& upper = cached_upper[step];
        const auto root = cuda::cuda_logup_gkr_reduce_root_from_source(src, pole_hit, upper, upper_cache_budget);
        upper_cache_budget -= upper.size_bytes();
        return root;
    };
    auto select_proof_rebuilt = [&](size_t step, const cuda::GpuLogUpSegmentSource& src) {
        auto available = [&](size_t reclaim = 0) {
            return cuda::cuda_iop_effective_free_vram_bytes_with_reclaim(cached_upper[step].size_bytes() + reclaim);
        };
        auto future_upper_bytes = [&] {
            size_t bytes = 0;
            for (size_t i = step + 1; i <= K; ++i) bytes += cached_upper[i].size_bytes();
            return bytes;
        };
        auto evictable_giants = [&] {
            std::vector<std::pair<size_t, size_t>> out;
            for (size_t gid = 0; gid < giant_spans.size(); ++gid) {
                if (step_uses_giant(step, gid) || giant_spans[gid].pinned_ref_count > 0) continue;
                const size_t bytes = compact_fp_cache.owned_vram_bytes_for(giant_spans[gid].span);
                if (bytes != 0) out.emplace_back(bytes, gid);
            }
            std::sort(out.rbegin(), out.rend());
            return out;
        };

        for (size_t gid : step_giant_ids[step]) {
            const auto& gs = giant_spans[gid];
            if (compact_fp_cache.is_cached_fp(gs.span)) continue;
            // Admission models every occurrence (including subspans) as
            // cached, so its double-buffered strips are already reclaimed.
            const uint64_t headroom = cuda::cuda_logup_gkr_estimate_compacted_vram_bytes(
                src, cuda::CudaLogUpGkrTree::kMaxRebuilt, gs.span);
            auto fits = [&](uint64_t bytes) { return gs.est_bytes <= bytes && headroom <= bytes - gs.est_bytes; };
            if (!fits(available())) {
                const auto evictable = evictable_giants();
                size_t reclaim = future_upper_bytes();
                for (const auto& entry : evictable) reclaim += entry.first;
                if (!fits(available(reclaim))) continue;
                for (const auto& entry : evictable) {
                    if (fits(available())) break;
                    (void)compact_fp_cache.release_span(giant_spans[entry.second].span);
                }
                for (size_t future = K; future > step && !fits(available()); --future) {
                    cached_upper[future].reset();
                }
            }
            const uint64_t free_now = cuda::cuda_iop_effective_free_vram_bytes();
            const uint64_t post_reclaim = available();
            if (!fits(post_reclaim)) continue;
            if (gs.est_bytes <= free_now) {
                const uint64_t credit = post_reclaim - free_now;
                if (compact_fp_cache.try_cache_compact_fp(gs.span, headroom - std::min(headroom, credit))) continue;
            }
            // Free a retained upper slab before retrying an allocation that
            // cannot use the slab's credit until it is actually released.
            if (cached_upper[step].size_bytes() != 0) {
                cached_upper[step].reset();
                (void)compact_fp_cache.try_cache_compact_fp(gs.span, headroom);
            }
        }

        uint32_t rb = cuda::CudaLogUpGkrTree::select_rebuilt(src, available());
        const auto evictable = evictable_giants();
        size_t reclaim = future_upper_bytes();
        for (const auto& entry : evictable) reclaim += entry.first;
        const uint32_t best = cuda::CudaLogUpGkrTree::select_rebuilt(src, available(reclaim));
        if (best >= rb) return rb;
        for (const auto& entry : evictable) {
            (void)compact_fp_cache.release_span(giant_spans[entry.second].span);
            rb = cuda::CudaLogUpGkrTree::select_rebuilt(src, available());
            if (rb <= best) return rb;
        }
        for (size_t future = K; future > step && rb > best; --future) {
            if (cached_upper[future].size_bytes() != 0) {
                cached_upper[future].reset();
                rb = cuda::CudaLogUpGkrTree::select_rebuilt(src, available());
            }
        }
        return rb;
    };

    std::vector<std::unique_ptr<OwnedGpuLogUpSegment>> cached_q_segs(K);
    std::vector<std::unique_ptr<cuda::CudaLogUpGkrTree>> cached_q_trees(K);
    std::unique_ptr<OwnedGpuLogUpSegment> cached_t_seg;
    std::unique_ptr<cuda::CudaLogUpGkrTree> cached_t_tree;
    constexpr uint64_t kMaxMultiSegCacheBytes = 2ULL << 30;
    uint64_t cached_total_bytes = 0ULL;
    size_t cached_q_count = 0ULL;
#endif
    for (size_t s = 0; s < K; ++s) {
        ExtField ra = ExtField::zero();
        ExtField rb = ExtField::zero();
        bool used_gpu_root = false;
#if defined(ARCHZKP_CUDA_ENABLED)
        const uint32_t q_ell = queries[s].log2_rows();
        if (pcs.prefer_cuda() && queries[s].num_rows() >= 4096ULL && d_col <= 8U && is_cuda_available()) {
            ensure_step_giants_pass1(s);
            auto seg = build_gpu_query_segment(queries[s], alphas, gamma, pcs, jagged_sink);
            const uint64_t eff_free = cuda::cuda_iop_effective_free_vram_bytes();
            const uint64_t cache_budget = eff_free - std::min<uint64_t>(eff_free, 4ULL << 30);
            const uint32_t rb_cache = cuda::CudaLogUpGkrTree::select_rebuilt(seg.src, cache_budget);
            bool allow_cache_q = false;
            uint64_t est_q_bytes = 0ULL;
            if (q_ell >= 12U && rb_cache <= 1U) {
                est_q_bytes = cuda::CudaLogUpGkrTree::estimate_vram_bytes(seg.src, rb_cache);
                if (K == 1ULL) {
                    allow_cache_q = true;
                } else if (K <= 4ULL && est_q_bytes <= kMaxMultiSegCacheBytes &&
                           cached_total_bytes <= kMaxMultiSegCacheBytes - est_q_bytes) {
                    allow_cache_q = true;
                }
            }
            if (allow_cache_q) {
                cached_q_segs[s] = std::make_unique<OwnedGpuLogUpSegment>(std::move(seg));
                cached_q_trees[s] = std::make_unique<cuda::CudaLogUpGkrTree>(cached_q_segs[s]->src, sid, rb_cache);
                pin_step_giants(s);
                std::tie(ra, rb) = cached_q_trees[s]->root_values();
                cached_total_bytes += est_q_bytes;
                ++cached_q_count;
                used_gpu_root = true;
            } else if (cuda::cuda_logup_gkr_estimate_root_vram_bytes(seg.src) <= eff_free) {
                bool pole_hit = false;
                std::tie(ra, rb) = reduce_gpu_root(s, seg.src, pole_hit);
                if (pole_hit) {
                    throw LogUpPoleAbortError("LogUp-GKR query denominator pole (gamma == Q*_i) in " + sid);
                }
                used_gpu_root = true;
            }
        }
#endif
        if (!used_gpu_root) {
            std::vector<ExtField> p_leaf, q_leaf;
            materialize_logup_query_leaves(queries[s], alphas, gamma, pcs, sid, p_leaf, q_leaf, jagged_sink);
            std::tie(ra, rb) = reduce_gkr_root_only(std::move(p_leaf), std::move(q_leaf), false);
        }
        if (rb.is_zero()) {
            throw LogUpPoleAbortError("LogUp-GKR query root denominator B_Q == 0 in " + sid);
        }
        q_root_a[s] = ra;
        q_root_b[s] = rb;
    }

    ExtField a_t_root = ExtField::zero();
    ExtField b_t_root = ExtField::zero();
    {
        ExtField ta = ExtField::zero();
        ExtField tb = ExtField::zero();
        bool used_gpu_root = false;
#if defined(ARCHZKP_CUDA_ENABLED)
        const uint32_t t_ell = table.log2_rows();
        if (pcs.prefer_cuda() && table.num_rows() >= 4096ULL && d_col <= 8U && is_cuda_available()) {
            ensure_step_giants_pass1(K);
            auto seg = build_gpu_table_segment(table, alphas, gamma, pcs, jagged_sink);
            const uint64_t eff_free = cuda::cuda_iop_effective_free_vram_bytes();
            const uint64_t cache_budget = eff_free - std::min<uint64_t>(eff_free, 4ULL << 30);
            const uint32_t rb_cache = cuda::CudaLogUpGkrTree::select_rebuilt(seg.src, cache_budget);
            // Only cache table tree when all K query trees were also cached (avoids locking d_arena
            // during Pass-2 uncached query tree builds) and total extra cached bytes stay <= 2 GiB!
            const bool all_q_cached = (cached_q_count == K);
            bool allow_cache_t = false;
            if (all_q_cached && t_ell >= 12U && rb_cache <= 1U) {
                const uint64_t est_t_bytes = cuda::CudaLogUpGkrTree::estimate_vram_bytes(seg.src, rb_cache);
                if (K == 1ULL && est_t_bytes <= kMaxMultiSegCacheBytes) {
                    allow_cache_t = true;
                } else if (K <= 4ULL && est_t_bytes <= kMaxMultiSegCacheBytes &&
                           cached_total_bytes <= kMaxMultiSegCacheBytes - est_t_bytes) {
                    allow_cache_t = true;
                }
            }
            if (allow_cache_t) {
                cached_t_seg = std::make_unique<OwnedGpuLogUpSegment>(std::move(seg));
                cached_t_tree = std::make_unique<cuda::CudaLogUpGkrTree>(cached_t_seg->src, sid, rb_cache);
                pin_step_giants(K);
                std::tie(ta, tb) = cached_t_tree->root_values();
                used_gpu_root = true;
            } else if (cuda::cuda_logup_gkr_estimate_root_vram_bytes(seg.src) <= eff_free) {
                bool pole_hit = false;
                std::tie(ta, tb) = reduce_gpu_root(K, seg.src, pole_hit);
                if (pole_hit) {
                    throw LogUpPoleAbortError("LogUp-GKR table denominator pole (gamma == T*_j) in " + sid);
                }
                used_gpu_root = true;
            }
        }
#endif
        if (!used_gpu_root) {
            std::vector<ExtField> t_p_leaf, t_q_leaf;
            materialize_logup_table_leaves(table, alphas, gamma, pcs, sid, t_p_leaf, t_q_leaf, jagged_sink);
            std::tie(ta, tb) = reduce_gkr_root_only(std::move(t_p_leaf), std::move(t_q_leaf), false);
        }
        if (tb.is_zero()) {
            throw LogUpPoleAbortError("LogUp-GKR table root denominator B_T == 0 in " + sid);
        }
        a_t_root = ta;
        b_t_root = tb;
    }

    // Combine K query segment root fractions iteratively in ZK via 0-var degree-2 PSC Y gates!
    std::vector<ExtField> acc_a(K), acc_b(K);
    acc_a[0] = q_root_a[0];
    acc_b[0] = q_root_b[0];
    for (size_t s = 1; s < K; ++s) {
        acc_a[s] = acc_a[s - 1] * q_root_b[s] + q_root_a[s] * acc_b[s - 1];
        acc_b[s] = acc_b[s - 1] * q_root_b[s];
    }
    if (acc_b[K - 1].is_zero()) {
        throw LogUpPoleAbortError("LogUp-GKR combined query root denominator B_Q == 0 in " + sid);
    }

    // Check honest fractional identity A_Q * B_T + A_T * B_Q == 0 before proving
    if (!(acc_a[K - 1] * b_t_root + a_t_root * acc_b[K - 1]).is_zero()) {
        throw std::runtime_error("Honest LogUp-GKR prover fractional sum mismatch (A_Q*B_T + A_T*B_Q != 0) in " + sid);
    }

    LogUpGkrProof prf;
    // Step 1: 0-var PSC Y gate verifying A_Q_tot * B_T + A_T * B_Q_tot == 0
    std::array<PcsColRef, 4> root_vcols;
    for (int c = 0; c < 4; ++c) {
        root_vcols[c].label = "lu_r" + std::to_string(c);
        root_vcols[c].full_shape = {};
        root_vcols[c].is_ext = true;
        root_vcols[c].is_virtual = true;
    }
    PointwisePolyCallback zero_gate_poly;
    zero_gate_poly.degree = 2U;
    zero_gate_poly.priv_degree = 2U;
    zero_gate_poly.eval_ext = [](const ExtField* v, const ExtField*) -> ExtField {
        return v[0] * v[3] + v[2] * v[1];  // A_Q * B_T + A_T * B_Q
    };
    const std::array<ExtField, 1> aq_arr = {acc_a[K - 1]};
    const std::array<ExtField, 1> bq_arr = {acc_b[K - 1]};
    const std::array<ExtField, 1> at_arr = {a_t_root};
    const std::array<ExtField, 1> bt_arr = {b_t_root};
    const std::array<VirtualExtColData, 4> root_vdata = {
        VirtualExtColData{aq_arr}, VirtualExtColData{bq_arr},
        VirtualExtColData{at_arr}, VirtualExtColData{bt_arr},
    };
    auto [rz_prf, rz_out] = prove_gruen_zerocheck(
        sid + "/root_zero", ZeroCheckMode::EQ_EVAL, {}, root_vcols, {}, zero_gate_poly, pcs, tr, nullptr, {}, root_vdata);
    prf.root_zero_gate = std::move(rz_prf);

    // Step 1b (H-1b): Pre-beta-pinned degree-3 ZK nonzero gate proving B_Q != 0 AND B_T != 0!
    // All 3 inputs (B_Q, B_T, r_m = mask[s_rm]) are pinned to pre-beta PCS/mask commitments so no
    // post-beta adaptive choice of vhat can forge B_Q == 0 or B_T == 0.
    {
        const uint32_t s_rm = pcs.alloc_mask_slots(1);
        const ExtField r_m = pcs.get_mask_value(s_rm);
        if (r_m.is_zero()) {
            throw LogUpPoleAbortError("LogUp-GKR nonzero gate mask r_m == 0 in " + sid);
        }
        const ExtField z_nz = acc_b[K - 1] * b_t_root * r_m;
        ARCHZKP_CHECK(!z_nz.is_zero());
        prf.z_nz = z_nz;
        tr.absorb_ext(sid + "/root_nz/z", z_nz);

        std::array<PcsColRef, 3> nz_vcols;
        for (int c = 0; c < 3; ++c) {
            nz_vcols[c].label = "lu_nz" + std::to_string(c);
            nz_vcols[c].full_shape = {};
            nz_vcols[c].is_ext = true;
            nz_vcols[c].is_virtual = true;
        }
        PointwisePolyCallback nz_gate_poly;
        nz_gate_poly.degree = 3U;
        nz_gate_poly.priv_degree = 3U;
        nz_gate_poly.eval_ext = [z_nz](const ExtField* v, const ExtField*) -> ExtField {
            return v[0] * v[1] * v[2] - z_nz;
        };
        const std::array<ExtField, 1> rm_arr = {r_m};
        const std::array<VirtualExtColData, 3> nz_data = {
            VirtualExtColData{bq_arr}, VirtualExtColData{bt_arr}, VirtualExtColData{rm_arr}};
        auto [nz_prf, nz_out] = prove_gruen_zerocheck(
            sid + "/root_nz", ZeroCheckMode::EQ_EVAL, {}, nz_vcols, {}, nz_gate_poly, pcs, tr, nullptr, {}, nz_data);
        prf.root_nonzero_gate = std::move(nz_prf);

        LinearForm link_bq;
        link_bq.add_hidden(nz_out.end_refs[0], ExtField::one());
        link_bq.add_hidden(rz_out.end_refs[1], -ExtField::one());
        pcs.add_claim(std::move(link_bq));

        LinearForm link_bt;
        link_bt.add_hidden(nz_out.end_refs[1], ExtField::one());
        link_bt.add_hidden(rz_out.end_refs[3], -ExtField::one());
        pcs.add_claim(std::move(link_bt));

        LinearForm link_rm;
        link_rm.add_hidden(nz_out.end_refs[2], ExtField::one());
        link_rm.add_mask(s_rm, -ExtField::one());
        pcs.add_claim(std::move(link_rm));
    }

    LinearForm cur_acc_a, cur_acc_b, tbl_root_a, tbl_root_b;
    cur_acc_a.add_hidden(rz_out.end_refs[0], ExtField::one());
    cur_acc_b.add_hidden(rz_out.end_refs[1], ExtField::one());
    tbl_root_a.add_hidden(rz_out.end_refs[2], ExtField::one());
    tbl_root_b.add_hidden(rz_out.end_refs[3], ExtField::one());

    // Step 2: Unwind K - 1 root merge gates from s = K - 1 down to 1
    std::vector<LinearForm> seg_root_a(K), seg_root_b(K);
    if (K > 1) {
        prf.root_merge_gates.resize(K - 1);
        for (size_t us = K - 1; us >= 1; --us) {
            const std::string mpref = sid + "/rmerge" + std::to_string(us);
            const ExtField lam_m = tr.squeeze_ext(mpref + "/lam");
            LinearForm start_m = cur_acc_a;
            start_m.add_scaled(cur_acc_b, lam_m);

            PointwisePolyCallback mpoly;
            mpoly.degree = 2U;
            mpoly.priv_degree = 2U;
            mpoly.eval_ext = [lam_m](const ExtField* v, const ExtField*) -> ExtField {
                return (v[0] * v[3] + v[2] * v[1]) + lam_m * (v[1] * v[3]);
            };
            const std::array<ExtField, 1> p0a = {acc_a[us - 1]};
            const std::array<ExtField, 1> q0a = {acc_b[us - 1]};
            const std::array<ExtField, 1> p1a = {q_root_a[us]};
            const std::array<ExtField, 1> q1a = {q_root_b[us]};
            const std::array<VirtualExtColData, 4> mdata = {
                VirtualExtColData{p0a}, VirtualExtColData{q0a},
                VirtualExtColData{p1a}, VirtualExtColData{q1a},
            };
            auto [mp, mout] = prove_gruen_zerocheck(
                mpref, ZeroCheckMode::EQ_EVAL, {}, root_vcols, {}, mpoly, pcs, tr, &start_m, {}, mdata);
            prf.root_merge_gates[us - 1] = std::move(mp);

            cur_acc_a = LinearForm{};
            cur_acc_a.add_hidden(mout.end_refs[0], ExtField::one());
            cur_acc_b = LinearForm{};
            cur_acc_b.add_hidden(mout.end_refs[1], ExtField::one());
            seg_root_a[us] = LinearForm{};
            seg_root_a[us].add_hidden(mout.end_refs[2], ExtField::one());
            seg_root_b[us] = LinearForm{};
            seg_root_b[us].add_hidden(mout.end_refs[3], ExtField::one());
        }
    }
    seg_root_a[0] = std::move(cur_acc_a);
    seg_root_b[0] = std::move(cur_acc_b);

    // Step 3 (Pass 2 Streaming): Prove ONE Query GKR tree at a time (persistent HBM3 GPU tree when VRAM allows)!
    prf.query_trees.resize(K);
    for (size_t s = 0; s < K; ++s) {
        std::vector<ExtField> r_leaf;
        LinearForm cp_leaf, cq_leaf;
        bool used_gpu_tree = false;
        bool prefer_layer_cuda = pcs.prefer_cuda();
#if defined(ARCHZKP_CUDA_ENABLED)
        const uint32_t q_ell = queries[s].log2_rows();
        if (cached_q_trees[s] != nullptr) {
            prf.query_trees[s] = prove_single_gkr_tree_gpu(
                sid + "/q" + std::to_string(s), *cached_q_trees[s],
                std::move(seg_root_a[s]), std::move(seg_root_b[s]),
                pcs, tr, r_leaf, cp_leaf, cq_leaf);
            cached_q_trees[s].reset();
            cached_q_segs[s].reset();
            unpin_step_giants(s);
            used_gpu_tree = true;
        } else if (pcs.prefer_cuda() && q_ell >= 12U && d_col <= 8U && is_cuda_available()) {
            const auto seg = build_gpu_query_segment(queries[s], alphas, gamma, pcs, jagged_sink);
            const uint32_t rb = select_proof_rebuilt(s, seg.src);
            if (rb != UINT32_MAX) {
                cuda::CudaLogUpGkrTree gpu_tree(seg.src, sid, rb, cached_upper[s]);
                prf.query_trees[s] = prove_single_gkr_tree_gpu(
                    sid + "/q" + std::to_string(s), gpu_tree,
                    std::move(seg_root_a[s]), std::move(seg_root_b[s]),
                    pcs, tr, r_leaf, cp_leaf, cq_leaf);
                used_gpu_tree = true;
            } else {
                prefer_layer_cuda = false;
            }
        }
        cached_upper[s].reset();
        release_expired_giants_after_step(s);
#endif
        if (!used_gpu_tree) {
            std::vector<ExtField> p_leaf, q_leaf;
            materialize_logup_query_leaves(queries[s], alphas, gamma, pcs, sid, p_leaf, q_leaf, jagged_sink);
            std::vector<std::vector<ExtField>> layers_p, layers_q;
            build_gkr_fraction_layers(std::move(p_leaf), std::move(q_leaf), prefer_layer_cuda, layers_p, layers_q);
            prf.query_trees[s] = prove_single_gkr_tree(
                sid + "/q" + std::to_string(s), layers_p, layers_q,
                std::move(seg_root_a[s]), std::move(seg_root_b[s]),
                prefer_layer_cuda, pcs, tr, r_leaf, cp_leaf, cq_leaf);
        }

        // Claim P: cp_leaf - mu(r_leaf) == 0
        if (queries[s].mu_is_public) {
            cp_leaf.add_const(-queries[s].mu_pub.eval_at_point(r_leaf));
        } else {
            const auto sub_pt = queries[s].mu_priv.endpoint_sub_point(r_leaf);
            cp_leaf.add_table_eval(queries[s].mu_priv.tree_idx, queries[s].mu_priv.table_id, sub_pt, -ExtField::one());
        }
        add_claim_routed(pcs, jagged_sink, std::move(cp_leaf));

        // Claim Q: cq_leaf - gamma + col_0 + sum_c alpha_c * col_c == 0
        cq_leaf.add_const(-gamma);
        add_lookup_col_eval_to_claim(queries[s].cols[0], r_leaf, ExtField::one(), cq_leaf);
        for (size_t c = 1; c < d_col; ++c) {
            add_lookup_col_eval_to_claim(queries[s].cols[c], r_leaf, alphas[c - 1], cq_leaf);
        }
        add_claim_routed(pcs, jagged_sink, std::move(cq_leaf));
    }

    // Step 4: Prove Target Table GKR tree (persistent HBM3 GPU tree when VRAM allows)
    {
        std::vector<ExtField> r_leaf;
        LinearForm cp_leaf, cq_leaf;
        bool used_gpu_tree = false;
        bool prefer_layer_cuda = pcs.prefer_cuda();
#if defined(ARCHZKP_CUDA_ENABLED)
        const uint32_t t_ell = table.log2_rows();
        if (cached_t_tree != nullptr) {
            prf.table_tree = prove_single_gkr_tree_gpu(
                sid + "/tbl", *cached_t_tree,
                std::move(tbl_root_a), std::move(tbl_root_b),
                pcs, tr, r_leaf, cp_leaf, cq_leaf);
            cached_t_tree.reset();
            cached_t_seg.reset();
            unpin_step_giants(K);
            used_gpu_tree = true;
        } else if (pcs.prefer_cuda() && t_ell >= 12U && d_col <= 8U && is_cuda_available()) {
            const auto seg = build_gpu_table_segment(table, alphas, gamma, pcs, jagged_sink);
            const uint32_t rb = select_proof_rebuilt(K, seg.src);
            if (rb != UINT32_MAX) {
                cuda::CudaLogUpGkrTree gpu_tree(seg.src, sid, rb, cached_upper[K]);
                prf.table_tree = prove_single_gkr_tree_gpu(
                    sid + "/tbl", gpu_tree,
                    std::move(tbl_root_a), std::move(tbl_root_b),
                    pcs, tr, r_leaf, cp_leaf, cq_leaf);
                used_gpu_tree = true;
            } else {
                prefer_layer_cuda = false;
            }
        }
        cached_upper[K].reset();
        release_expired_giants_after_step(K);
#endif
        if (!used_gpu_tree) {
            std::vector<ExtField> t_p_leaf, t_q_leaf;
            materialize_logup_table_leaves(table, alphas, gamma, pcs, sid, t_p_leaf, t_q_leaf, jagged_sink);
            std::vector<std::vector<ExtField>> t_layers_p, t_layers_q;
            build_gkr_fraction_layers(std::move(t_p_leaf), std::move(t_q_leaf), prefer_layer_cuda, t_layers_p, t_layers_q);
            prf.table_tree = prove_single_gkr_tree(
                sid + "/tbl", t_layers_p, t_layers_q,
                std::move(tbl_root_a), std::move(tbl_root_b),
                prefer_layer_cuda, pcs, tr, r_leaf, cp_leaf, cq_leaf);
        }

        // Claim P: cp_leaf - (-mult(r_leaf)) == cp_leaf + mult(r_leaf) == 0
        if (table.mult_is_public) {
            cp_leaf.add_const(table.mult_pub.eval_at_point(r_leaf));
        } else {
            const auto sub_pt = table.mult_priv.endpoint_sub_point(r_leaf);
            cp_leaf.add_table_eval(table.mult_priv.tree_idx, table.mult_priv.table_id, sub_pt, ExtField::one());
        }
        add_claim_routed(pcs, jagged_sink, std::move(cp_leaf));

        // Claim Q: cq_leaf - gamma + col_0 + sum_c alpha_c * col_c == 0
        cq_leaf.add_const(-gamma);
        add_lookup_col_eval_to_claim(table.cols[0], r_leaf, ExtField::one(), cq_leaf);
        for (size_t c = 1; c < d_col; ++c) {
            add_lookup_col_eval_to_claim(table.cols[c], r_leaf, alphas[c - 1], cq_leaf);
        }
        add_claim_routed(pcs, jagged_sink, std::move(cq_leaf));
    }

    return prf;
}

void verify_logup_gkr(std::string_view stmt_id,
                      std::span<const LogUpQuerySpec> queries,
                      const LogUpTableSpec& table,
                      const LogUpGkrProof& proof,
                      VerifierPcsSession& pcs,
                      Transcript& tr,
                      JaggedTreeClaimSink* jagged_sink) {
    validate_logup_specs(queries, table);
    const size_t K = queries.size();
    const size_t d_col = table.cols.size();

    if (proof.root_merge_gates.size() != (K > 1 ? (K - 1) : 0) || proof.query_trees.size() != K) {
        throw std::runtime_error("Verifier: LogUpGkrProof segment count mismatch");
    }

    const std::string sid(stmt_id);
    tr.absorb_bytes("lu/stmt", std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(sid.data()), sid.size()));
    tr.absorb_u64("lu/K", K);
    tr.absorb_u64("lu/d_col", d_col);
    for (size_t s = 0; s < K; ++s) queries[s].absorb_into(tr, "lu/q" + std::to_string(s));
    table.absorb_into(tr, "lu/tbl");
    absorb_logup_roots(tr, pcs, queries, table);

    const auto alphas = (d_col > 1) ? tr.squeeze_ext_vec("lu/alphas", d_col - 1) : std::vector<ExtField>{};
    const ExtField gamma = tr.squeeze_ext("lu/gamma");

    std::array<PcsColRef, 4> root_vcols;
    for (int c = 0; c < 4; ++c) {
        root_vcols[c].label = "lu_r" + std::to_string(c);
        root_vcols[c].full_shape = {};
        root_vcols[c].is_ext = true;
        root_vcols[c].is_virtual = true;
    }
    PointwisePolyCallback zero_gate_poly;
    zero_gate_poly.degree = 2U;
    zero_gate_poly.priv_degree = 2U;
    zero_gate_poly.eval_ext = [](const ExtField* v, const ExtField*) -> ExtField {
        return v[0] * v[3] + v[2] * v[1];
    };
    const auto rz_out = verify_gruen_zerocheck(
        sid + "/root_zero", ZeroCheckMode::EQ_EVAL, {}, root_vcols, {}, zero_gate_poly,
        proof.root_zero_gate, pcs, tr, nullptr, {});

    // Verify Step 1b (H-1b): Pre-beta-pinned degree-3 ZK nonzero gate proving B_Q != 0 AND B_T != 0!
    {
        const uint32_t s_rm = pcs.alloc_mask_slots(1);
        if (proof.z_nz.is_zero()) {
            throw std::runtime_error("Verifier: LogUp-GKR nonzero gate scalar z_nz == 0 in " + sid);
        }
        const ExtField z_nz = proof.z_nz;
        tr.absorb_ext(sid + "/root_nz/z", z_nz);

        std::array<PcsColRef, 3> nz_vcols;
        for (int c = 0; c < 3; ++c) {
            nz_vcols[c].label = "lu_nz" + std::to_string(c);
            nz_vcols[c].full_shape = {};
            nz_vcols[c].is_ext = true;
            nz_vcols[c].is_virtual = true;
        }
        PointwisePolyCallback nz_gate_poly;
        nz_gate_poly.degree = 3U;
        nz_gate_poly.priv_degree = 3U;
        nz_gate_poly.eval_ext = [z_nz](const ExtField* v, const ExtField*) -> ExtField {
            return v[0] * v[1] * v[2] - z_nz;
        };
        const auto nz_out = verify_gruen_zerocheck(
            sid + "/root_nz", ZeroCheckMode::EQ_EVAL, {}, nz_vcols, {}, nz_gate_poly,
            proof.root_nonzero_gate, pcs, tr, nullptr, {});

        LinearForm link_bq;
        link_bq.add_hidden(nz_out.end_refs[0], ExtField::one());
        link_bq.add_hidden(rz_out.end_refs[1], -ExtField::one());
        pcs.add_claim(std::move(link_bq));

        LinearForm link_bt;
        link_bt.add_hidden(nz_out.end_refs[1], ExtField::one());
        link_bt.add_hidden(rz_out.end_refs[3], -ExtField::one());
        pcs.add_claim(std::move(link_bt));

        LinearForm link_rm;
        link_rm.add_hidden(nz_out.end_refs[2], ExtField::one());
        link_rm.add_mask(s_rm, -ExtField::one());
        pcs.add_claim(std::move(link_rm));
    }

    LinearForm cur_acc_a, cur_acc_b, tbl_root_a, tbl_root_b;
    cur_acc_a.add_hidden(rz_out.end_refs[0], ExtField::one());
    cur_acc_b.add_hidden(rz_out.end_refs[1], ExtField::one());
    tbl_root_a.add_hidden(rz_out.end_refs[2], ExtField::one());
    tbl_root_b.add_hidden(rz_out.end_refs[3], ExtField::one());

    std::vector<LinearForm> seg_root_a(K), seg_root_b(K);
    if (K > 1) {
        for (size_t us = K - 1; us >= 1; --us) {
            const std::string mpref = sid + "/rmerge" + std::to_string(us);
            const ExtField lam_m = tr.squeeze_ext(mpref + "/lam");
            LinearForm start_m = cur_acc_a;
            start_m.add_scaled(cur_acc_b, lam_m);

            PointwisePolyCallback mpoly;
            mpoly.degree = 2U;
            mpoly.priv_degree = 2U;
            mpoly.eval_ext = [lam_m](const ExtField* v, const ExtField*) -> ExtField {
                return (v[0] * v[3] + v[2] * v[1]) + lam_m * (v[1] * v[3]);
            };
            const auto mout = verify_gruen_zerocheck(
                mpref, ZeroCheckMode::EQ_EVAL, {}, root_vcols, {}, mpoly,
                proof.root_merge_gates[us - 1], pcs, tr, &start_m, {});

            cur_acc_a = LinearForm{};
            cur_acc_a.add_hidden(mout.end_refs[0], ExtField::one());
            cur_acc_b = LinearForm{};
            cur_acc_b.add_hidden(mout.end_refs[1], ExtField::one());
            seg_root_a[us] = LinearForm{};
            seg_root_a[us].add_hidden(mout.end_refs[2], ExtField::one());
            seg_root_b[us] = LinearForm{};
            seg_root_b[us].add_hidden(mout.end_refs[3], ExtField::one());
        }
    }
    seg_root_a[0] = std::move(cur_acc_a);
    seg_root_b[0] = std::move(cur_acc_b);

    for (size_t s = 0; s < K; ++s) {
        if (proof.query_trees[s].log2_size != queries[s].log2_rows()) {
            throw std::runtime_error("Verifier: LogUp-GKR query tree log2_size mismatch");
        }
        std::vector<ExtField> r_leaf;
        LinearForm cp_leaf, cq_leaf;
        verify_single_gkr_tree(sid + "/q" + std::to_string(s), proof.query_trees[s],
                               std::move(seg_root_a[s]), std::move(seg_root_b[s]),
                               pcs, tr, r_leaf, cp_leaf, cq_leaf);

        if (queries[s].mu_is_public) {
            cp_leaf.add_const(-queries[s].mu_pub.eval_at_point(r_leaf));
        } else {
            const auto sub_pt = queries[s].mu_priv.endpoint_sub_point(r_leaf);
            cp_leaf.add_table_eval(queries[s].mu_priv.tree_idx, queries[s].mu_priv.table_id, sub_pt, -ExtField::one());
        }
        add_claim_routed(pcs, jagged_sink, std::move(cp_leaf));

        cq_leaf.add_const(-gamma);
        add_lookup_col_eval_to_claim(queries[s].cols[0], r_leaf, ExtField::one(), cq_leaf);
        for (size_t c = 1; c < d_col; ++c) {
            add_lookup_col_eval_to_claim(queries[s].cols[c], r_leaf, alphas[c - 1], cq_leaf);
        }
        add_claim_routed(pcs, jagged_sink, std::move(cq_leaf));
    }

    if (proof.table_tree.log2_size != table.log2_rows()) {
        throw std::runtime_error("Verifier: LogUp-GKR table tree log2_size mismatch");
    }
    {
        std::vector<ExtField> r_leaf;
        LinearForm cp_leaf, cq_leaf;
        verify_single_gkr_tree(sid + "/tbl", proof.table_tree,
                               std::move(tbl_root_a), std::move(tbl_root_b),
                               pcs, tr, r_leaf, cp_leaf, cq_leaf);

        if (table.mult_is_public) {
            cp_leaf.add_const(table.mult_pub.eval_at_point(r_leaf));
        } else {
            const auto sub_pt = table.mult_priv.endpoint_sub_point(r_leaf);
            cp_leaf.add_table_eval(table.mult_priv.tree_idx, table.mult_priv.table_id, sub_pt, ExtField::one());
        }
        add_claim_routed(pcs, jagged_sink, std::move(cp_leaf));

        cq_leaf.add_const(-gamma);
        add_lookup_col_eval_to_claim(table.cols[0], r_leaf, ExtField::one(), cq_leaf);
        for (size_t c = 1; c < d_col; ++c) {
            add_lookup_col_eval_to_claim(table.cols[c], r_leaf, alphas[c - 1], cq_leaf);
        }
        add_claim_routed(pcs, jagged_sink, std::move(cq_leaf));
    }
}

// ============================================================================
// Single-Pass 1/2-Axis AuthFold & ZK_SumBridge
// ============================================================================

namespace {

void normalize_fold_and_kept_axes(std::span<const uint32_t> full_shape,
                                  std::span<const uint32_t> fold_axes,
                                  std::vector<uint32_t>& kept_axes_out,
                                  std::vector<uint32_t>& fold_shape_out,
                                  std::vector<uint32_t>& kept_shape_out) {
    ARCHZKP_CHECK(!full_shape.empty() && !fold_axes.empty());
    for (size_t i = 0; i < fold_axes.size(); ++i) {
        ARCHZKP_CHECK(fold_axes[i] < full_shape.size());
        if (i > 0) ARCHZKP_CHECK(fold_axes[i - 1] < fold_axes[i]);
    }
    kept_axes_out.clear();
    fold_shape_out.clear();
    kept_shape_out.clear();
    for (uint32_t ax = 0; ax < full_shape.size(); ++ax) {
        bool is_fold = false;
        for (uint32_t f : fold_axes) {
            if (f == ax) {
                is_fold = true;
                break;
            }
        }
        if (is_fold) {
            fold_shape_out.push_back(full_shape[ax]);
        } else {
            kept_axes_out.push_back(ax);
            kept_shape_out.push_back(full_shape[ax]);
        }
    }
}

std::vector<ExtField> interleave_auth_fold_point(std::span<const uint32_t> full_shape,
                                                 std::span<const uint32_t> kept_axes,
                                                 std::span<const uint32_t> fold_axes,
                                                 std::span<const uint32_t> kept_shape,
                                                 std::span<const uint32_t> fold_shape,
                                                 std::span<const ExtField> tau_kept,
                                                 std::span<const ExtField> alpha_fold) {
    const auto kept_pts = kept_shape.empty() ? std::vector<std::vector<ExtField>>{} : split_axis_points(tau_kept, kept_shape);
    const auto fold_pts = split_axis_points(alpha_fold, fold_shape);
    std::vector<std::vector<ExtField>> full_pts(full_shape.size());
    for (size_t i = 0; i < kept_axes.size(); ++i) full_pts[kept_axes[i]] = kept_pts[i];
    for (size_t i = 0; i < fold_axes.size(); ++i) full_pts[fold_axes[i]] = fold_pts[i];
    return join_axis_points(full_pts);
}

}  // namespace

std::vector<ExtField> compute_auth_fold_fp(std::span<const Fp> src_data,
                                           std::span<const uint32_t> full_shape,
                                           std::span<const uint32_t> fold_axes,
                                           std::span<const ExtField> alpha_fold) {
    std::vector<uint32_t> kept_axes, fold_shape, kept_shape;
    normalize_fold_and_kept_axes(full_shape, fold_axes, kept_axes, fold_shape, kept_shape);
    const uint64_t total_sz = product_shape(full_shape);
    const uint64_t fold_sz = product_shape(fold_shape);
    const uint64_t kept_sz = kept_shape.empty() ? 1ULL : product_shape(kept_shape);
    ARCHZKP_CHECK(src_data.size() == total_sz);
    ARCHZKP_CHECK(alpha_fold.size() == log2_exact_u64(fold_sz));

    const auto eq_fold = build_eq_table(alpha_fold);
    const uint64_t kept_mask = kept_axes.empty() ? 0ULL : compute_bit_dependency_mask(full_shape, kept_axes, false);
    const uint64_t fold_mask = compute_bit_dependency_mask(full_shape, fold_axes, false);

    std::vector<ExtField> out(static_cast<size_t>(kept_sz), ExtField::zero());
    if (kept_sz >= 64ULL && total_sz >= 16384ULL) {
        std::vector<uint64_t> fold_offs;
        if (fold_sz <= 65536ULL) {
            fold_offs.resize(static_cast<size_t>(fold_sz));
            for (uint64_t f = 0ULL; f < fold_sz; ++f) fold_offs[static_cast<size_t>(f)] = scatter_bits(f, fold_mask);
        }
#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
        for (int64_t ki = 0; ki < static_cast<int64_t>(kept_sz); ++ki) {
            const uint64_t k_bits = scatter_bits(static_cast<uint64_t>(ki), kept_mask);
            ExtField acc = ExtField::zero();
            if (!fold_offs.empty()) {
                for (uint64_t f = 0ULL; f < fold_sz; ++f) {
                    acc += eq_fold[static_cast<size_t>(f)] * src_data[static_cast<size_t>(k_bits | fold_offs[static_cast<size_t>(f)])];
                }
            } else {
                for (uint64_t f = 0ULL; f < fold_sz; ++f) {
                    acc += eq_fold[static_cast<size_t>(f)] * src_data[static_cast<size_t>(k_bits | scatter_bits(f, fold_mask))];
                }
            }
            out[static_cast<size_t>(ki)] = acc;
        }
        return out;
    }
    for (uint64_t idx = 0; idx < total_sz; ++idx) {
        const uint64_t k_idx = kept_axes.empty() ? 0ULL : compact_bits(idx, kept_mask);
        const uint64_t f_idx = compact_bits(idx, fold_mask);
        out[static_cast<size_t>(k_idx)] += eq_fold[static_cast<size_t>(f_idx)] * src_data[static_cast<size_t>(idx)];
    }
    return out;
}

std::vector<ExtField> compute_auth_fold_ext(std::span<const ExtField> src_data,
                                            std::span<const uint32_t> full_shape,
                                            std::span<const uint32_t> fold_axes,
                                            std::span<const ExtField> alpha_fold) {
    std::vector<uint32_t> kept_axes, fold_shape, kept_shape;
    normalize_fold_and_kept_axes(full_shape, fold_axes, kept_axes, fold_shape, kept_shape);
    const uint64_t total_sz = product_shape(full_shape);
    const uint64_t fold_sz = product_shape(fold_shape);
    const uint64_t kept_sz = kept_shape.empty() ? 1ULL : product_shape(kept_shape);
    ARCHZKP_CHECK(src_data.size() == total_sz);
    ARCHZKP_CHECK(alpha_fold.size() == log2_exact_u64(fold_sz));

    const auto eq_fold = build_eq_table(alpha_fold);
    const uint64_t kept_mask = kept_axes.empty() ? 0ULL : compute_bit_dependency_mask(full_shape, kept_axes, false);
    const uint64_t fold_mask = compute_bit_dependency_mask(full_shape, fold_axes, false);

    std::vector<ExtField> out(static_cast<size_t>(kept_sz), ExtField::zero());
    if (kept_sz >= 64ULL && total_sz >= 16384ULL) {
        std::vector<uint64_t> fold_offs;
        if (fold_sz <= 65536ULL) {
            fold_offs.resize(static_cast<size_t>(fold_sz));
            for (uint64_t f = 0ULL; f < fold_sz; ++f) fold_offs[static_cast<size_t>(f)] = scatter_bits(f, fold_mask);
        }
#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
        for (int64_t ki = 0; ki < static_cast<int64_t>(kept_sz); ++ki) {
            const uint64_t k_bits = scatter_bits(static_cast<uint64_t>(ki), kept_mask);
            ExtField acc = ExtField::zero();
            if (!fold_offs.empty()) {
                for (uint64_t f = 0ULL; f < fold_sz; ++f) {
                    acc += eq_fold[static_cast<size_t>(f)] * src_data[static_cast<size_t>(k_bits | fold_offs[static_cast<size_t>(f)])];
                }
            } else {
                for (uint64_t f = 0ULL; f < fold_sz; ++f) {
                    acc += eq_fold[static_cast<size_t>(f)] * src_data[static_cast<size_t>(k_bits | scatter_bits(f, fold_mask))];
                }
            }
            out[static_cast<size_t>(ki)] = acc;
        }
        return out;
    }
    for (uint64_t idx = 0; idx < total_sz; ++idx) {
        const uint64_t k_idx = kept_axes.empty() ? 0ULL : compact_bits(idx, kept_mask);
        const uint64_t f_idx = compact_bits(idx, fold_mask);
        out[static_cast<size_t>(k_idx)] += eq_fold[static_cast<size_t>(f_idx)] * src_data[static_cast<size_t>(idx)];
    }
    return out;
}

void prove_auth_fold(std::string_view stmt_id,
                     const PcsColRef& src_ref,
                     const PcsColRef& folded_ref,
                     std::span<const uint32_t> full_shape,
                     std::span<const uint32_t> fold_axes,
                     std::span<const ExtField> alpha_fold,
                     ProverPcsSession& pcs,
                     Transcript& tr,
                     JaggedTreeClaimSink* jagged_sink) {
    ARCHZKP_CHECK(!src_ref.is_virtual && !folded_ref.is_virtual);
    ARCHZKP_CHECK(!src_ref.is_single_elem && !folded_ref.is_single_elem);
    ARCHZKP_CHECK(src_ref.kept_axes.empty() && folded_ref.kept_axes.empty());
    std::vector<uint32_t> kept_axes, fold_shape, kept_shape;
    normalize_fold_and_kept_axes(full_shape, fold_axes, kept_axes, fold_shape, kept_shape);
    ARCHZKP_CHECK(std::equal(src_ref.full_shape.begin(), src_ref.full_shape.end(),
                             full_shape.begin(), full_shape.end()));
    ARCHZKP_CHECK(std::equal(folded_ref.full_shape.begin(), folded_ref.full_shape.end(),
                             kept_shape.begin(), kept_shape.end()));
    const uint32_t kept_bits = kept_shape.empty() ? 0U : log2_exact_u64(product_shape(kept_shape));
    ARCHZKP_CHECK(alpha_fold.size() == log2_exact_u64(product_shape(fold_shape)));

    const std::string sid(stmt_id);
    tr.absorb_bytes("af/stmt", std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(sid.data()), sid.size()));
    tr.absorb_u64("af/fndim", full_shape.size());
    for (size_t i = 0; i < full_shape.size(); ++i) tr.absorb_u64("af/fd" + std::to_string(i), full_shape[i]);
    src_ref.absorb_into(tr, "af/src");
    folded_ref.absorb_into(tr, "af/fld");
    tr.absorb_digest("af/src_root", pcs.tree(src_ref.tree_idx).root());
    tr.absorb_digest("af/fld_root", pcs.tree(folded_ref.tree_idx).root());
    tr.absorb_u64("af/nfold", fold_axes.size());
    for (size_t i = 0; i < fold_axes.size(); ++i) tr.absorb_u64("af/fax" + std::to_string(i), fold_axes[i]);
    tr.absorb_ext_vec("af/alpha", alpha_fold);

    const auto tau_kept = (kept_bits > 0U) ? tr.squeeze_ext_vec("af/tau_kept", kept_bits) : std::vector<ExtField>{};
    const auto p_full = interleave_auth_fold_point(full_shape, kept_axes, fold_axes, kept_shape, fold_shape,
                                                   tau_kept, alpha_fold);

    LinearForm cl;
    cl.add_table_eval(folded_ref.tree_idx, folded_ref.table_id, tau_kept, ExtField::one());
    cl.add_table_eval(src_ref.tree_idx, src_ref.table_id, p_full, -ExtField::one());
    add_claim_routed(pcs, jagged_sink, std::move(cl));
}

void verify_auth_fold(std::string_view stmt_id,
                      const PcsColRef& src_ref,
                      const PcsColRef& folded_ref,
                      std::span<const uint32_t> full_shape,
                      std::span<const uint32_t> fold_axes,
                      std::span<const ExtField> alpha_fold,
                      VerifierPcsSession& pcs,
                      Transcript& tr,
                      JaggedTreeClaimSink* jagged_sink) {
    ARCHZKP_CHECK(!src_ref.is_virtual && !folded_ref.is_virtual);
    ARCHZKP_CHECK(!src_ref.is_single_elem && !folded_ref.is_single_elem);
    ARCHZKP_CHECK(src_ref.kept_axes.empty() && folded_ref.kept_axes.empty());
    std::vector<uint32_t> kept_axes, fold_shape, kept_shape;
    normalize_fold_and_kept_axes(full_shape, fold_axes, kept_axes, fold_shape, kept_shape);
    ARCHZKP_CHECK(std::equal(src_ref.full_shape.begin(), src_ref.full_shape.end(),
                             full_shape.begin(), full_shape.end()));
    ARCHZKP_CHECK(std::equal(folded_ref.full_shape.begin(), folded_ref.full_shape.end(),
                             kept_shape.begin(), kept_shape.end()));
    const uint32_t kept_bits = kept_shape.empty() ? 0U : log2_exact_u64(product_shape(kept_shape));
    ARCHZKP_CHECK(alpha_fold.size() == log2_exact_u64(product_shape(fold_shape)));

    const std::string sid(stmt_id);
    tr.absorb_bytes("af/stmt", std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(sid.data()), sid.size()));
    tr.absorb_u64("af/fndim", full_shape.size());
    for (size_t i = 0; i < full_shape.size(); ++i) tr.absorb_u64("af/fd" + std::to_string(i), full_shape[i]);
    src_ref.absorb_into(tr, "af/src");
    folded_ref.absorb_into(tr, "af/fld");
    tr.absorb_digest("af/src_root", pcs.tree(src_ref.tree_idx).root);
    tr.absorb_digest("af/fld_root", pcs.tree(folded_ref.tree_idx).root);
    tr.absorb_u64("af/nfold", fold_axes.size());
    for (size_t i = 0; i < fold_axes.size(); ++i) tr.absorb_u64("af/fax" + std::to_string(i), fold_axes[i]);
    tr.absorb_ext_vec("af/alpha", alpha_fold);

    const auto tau_kept = (kept_bits > 0U) ? tr.squeeze_ext_vec("af/tau_kept", kept_bits) : std::vector<ExtField>{};
    const auto p_full = interleave_auth_fold_point(full_shape, kept_axes, fold_axes, kept_shape, fold_shape,
                                                   tau_kept, alpha_fold);

    LinearForm cl;
    cl.add_table_eval(folded_ref.tree_idx, folded_ref.table_id, tau_kept, ExtField::one());
    cl.add_table_eval(src_ref.tree_idx, src_ref.table_id, p_full, -ExtField::one());
    add_claim_routed(pcs, jagged_sink, std::move(cl));
}

void SumBridgeProof::serialize(BinaryWriter& w) const {
    write_ext_le(w, s_bridge_shown);
    lhs_proof.serialize(w);
    rhs_proof.serialize(w);
}

SumBridgeProof SumBridgeProof::deserialize(BinaryReader& r,
                                           uint32_t lhs_num_vars,
                                           uint32_t lhs_deg,
                                           uint32_t lhs_priv_deg,
                                           uint32_t lhs_n_end,
                                           uint32_t rhs_num_vars,
                                           uint32_t rhs_deg,
                                           uint32_t rhs_priv_deg,
                                           uint32_t rhs_n_end) {
    SumBridgeProof p;
    p.s_bridge_shown = read_ext_canonical(r);
    p.lhs_proof = ZeroCheckProof::deserialize(r, ZeroCheckMode::SUM, lhs_num_vars, lhs_deg, lhs_priv_deg, lhs_n_end);
    p.rhs_proof = ZeroCheckProof::deserialize(r, ZeroCheckMode::SUM, rhs_num_vars, rhs_deg, rhs_priv_deg, rhs_n_end);
    return p;
}

SumBridgeProof prove_sum_bridge(std::string_view stmt_id,
                                ExtField secret_common_sum,
                                std::span<const uint32_t> lhs_shape,
                                std::span<const PcsColRef> lhs_priv_cols,
                                std::span<const PublicCol> lhs_pub_cols,
                                const PointwisePolyCallback& lhs_poly,
                                std::span<const uint32_t> rhs_shape,
                                std::span<const PcsColRef> rhs_priv_cols,
                                std::span<const PublicCol> rhs_pub_cols,
                                const PointwisePolyCallback& rhs_poly,
                                ProverPcsSession& pcs,
                                Transcript& tr) {
    for (const auto& c : lhs_priv_cols) {
        ARCHZKP_CHECK(!c.is_virtual);
    }
    for (const auto& c : rhs_priv_cols) {
        ARCHZKP_CHECK(!c.is_virtual);
    }
    const std::string sid(stmt_id);
    tr.absorb_bytes("sb/stmt", std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(sid.data()), sid.size()));
    const HiddenScalarRef br_ref = pcs.mask_scalar(secret_common_sum, ExtField::one());
    tr.absorb_ext("sb/s_shown", br_ref.shown);

    LinearForm br_form;
    br_form.add_hidden(br_ref, ExtField::one());

    auto [lp, lout] = prove_gruen_zerocheck(sid + "/lhs", ZeroCheckMode::SUM, lhs_shape, lhs_priv_cols,
                                            lhs_pub_cols, lhs_poly, pcs, tr, &br_form);
    auto [rp, rout] = prove_gruen_zerocheck(sid + "/rhs", ZeroCheckMode::SUM, rhs_shape, rhs_priv_cols,
                                            rhs_pub_cols, rhs_poly, pcs, tr, &br_form);
    return SumBridgeProof{br_ref.shown, std::move(lp), std::move(rp)};
}

void verify_sum_bridge(std::string_view stmt_id,
                       std::span<const uint32_t> lhs_shape,
                       std::span<const PcsColRef> lhs_priv_cols,
                       std::span<const PublicCol> lhs_pub_cols,
                       const PointwisePolyCallback& lhs_poly,
                       std::span<const uint32_t> rhs_shape,
                       std::span<const PcsColRef> rhs_priv_cols,
                       std::span<const PublicCol> rhs_pub_cols,
                       const PointwisePolyCallback& rhs_poly,
                       const SumBridgeProof& proof,
                       VerifierPcsSession& pcs,
                       Transcript& tr) {
    for (const auto& c : lhs_priv_cols) {
        ARCHZKP_CHECK(!c.is_virtual);
    }
    for (const auto& c : rhs_priv_cols) {
        ARCHZKP_CHECK(!c.is_virtual);
    }
    const std::string sid(stmt_id);
    tr.absorb_bytes("sb/stmt", std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(sid.data()), sid.size()));
    const uint32_t br_slot = pcs.alloc_mask_slots(1);
    tr.absorb_ext("sb/s_shown", proof.s_bridge_shown);

    LinearForm br_form;
    br_form.add_hidden(HiddenScalarRef{br_slot, proof.s_bridge_shown, ExtField::one()}, ExtField::one());

    verify_gruen_zerocheck(sid + "/lhs", ZeroCheckMode::SUM, lhs_shape, lhs_priv_cols, lhs_pub_cols,
                           lhs_poly, proof.lhs_proof, pcs, tr, &br_form);
    verify_gruen_zerocheck(sid + "/rhs", ZeroCheckMode::SUM, rhs_shape, rhs_priv_cols, rhs_pub_cols,
                           rhs_poly, proof.rhs_proof, pcs, tr, &br_form);
}

// ============================================================================
// 6-Column Degree-3 SatRoundShift12 Gadget over T_u16
// ============================================================================

SatRoundShift12Witness generate_sat_round_shift12_witness(std::span<const int64_t> acc_signed) {
    const size_t n = acc_signed.size();
    SatRoundShift12Witness w;
    w.acc_fp.resize(n);
    w.y_lo.resize(n);
    w.y_hi.resize(n);
    w.r.resize(n);
    w.s.resize(n);
    w.d0.resize(n);
    w.d1.resize(n);
    w.d2.resize(n);
    w.y_clamped.resize(n);

    constexpr int64_t kMaxSupportedAcc = 1LL << 59;
    for (size_t i = 0; i < n; ++i) {
        const int64_t acc = acc_signed[i];
        if (acc < -kMaxSupportedAcc || acc > kMaxSupportedAcc) {
            throw std::invalid_argument("SatRoundShift12: accumulator magnitude exceeds +-2^59 safe bound");
        }
        w.acc_fp[i] = Fp::from_signed(acc);

        // Exact Euclidean division of (acc + 2048) by 4096:
        //   acc + 2048 == 4096 * q + r,  r in [0, 4095].
        const int64_t num = acc + Q12_HALF;
        const int64_t q = num >> Q12_SHIFT;
        const uint64_t r_val = static_cast<uint64_t>(num - (q << Q12_SHIFT));
        ARCHZKP_CHECK(r_val < 4096ULL);

        int64_t y_val = q;
        uint64_t s_val = 0ULL;
        uint64_t d_val = 0ULL;
        if (q > INT24_MAX) {
            y_val = INT24_MAX;
            s_val = 0ULL;
            d_val = static_cast<uint64_t>(q - INT24_MAX);
        } else if (q < INT24_MIN) {
            y_val = INT24_MIN;
            s_val = 1ULL;
            d_val = static_cast<uint64_t>(INT24_MIN - q);
        }
        ARCHZKP_CHECK(d_val < (1ULL << 48));

        const uint64_t y_u24 = static_cast<uint64_t>(y_val - INT24_MIN);  // in [0, 2^24 - 1]
        ARCHZKP_CHECK(y_u24 < (1ULL << 24));
        w.y_lo[i] = Fp::from_raw_unchecked(y_u24 & 0xFFFFULL);
        w.y_hi[i] = Fp::from_raw_unchecked(y_u24 >> 16);
        w.r[i] = Fp::from_raw_unchecked(r_val);
        w.s[i] = Fp::from_raw_unchecked(s_val);
        w.d0[i] = Fp::from_raw_unchecked(d_val & 0xFFFFULL);
        w.d1[i] = Fp::from_raw_unchecked((d_val >> 16) & 0xFFFFULL);
        w.d2[i] = Fp::from_raw_unchecked((d_val >> 32) & 0xFFFFULL);
        w.y_clamped[i] = static_cast<int32_t>(y_val);
        ARCHZKP_CHECK(w.y_clamped[i] == sat_round_shift12(acc));
    }
    return w;
}

PointwisePolyCallback make_sat_round_shift12_poly(ExtField eta) {
    const ExtField eta2 = eta * eta;
    const ExtField eta3 = eta2 * eta;

    static constexpr Fp kPow16 = Fp::from_raw_unchecked(1ULL << 16);
    static constexpr Fp kPow32 = Fp::from_raw_unchecked(1ULL << 32);
    static constexpr Fp kPow23 = Fp::from_raw_unchecked(1ULL << 23);
    static constexpr Fp kInt24Max = Fp::from_raw_unchecked((1ULL << 23) - 1ULL);
    static constexpr Fp kHalf = Fp::from_raw_unchecked(2048ULL);
    static constexpr Fp kOneQ12 = Fp::from_raw_unchecked(4096ULL);
    static constexpr Fp kOne = Fp::one();

    PointwisePolyCallback cb;
    cb.degree = 3U;
    cb.priv_degree = 3U;

    // Fast delayed-extension Round 0 evaluator (pure Fp inputs -> 4 Fp residuals -> 3 ExtField*Fp muls!)
    cb.eval_fp_to_ext = [eta, eta2, eta3](const Fp* p, const Fp*) -> ExtField {
        const Fp acc = p[0];
        const Fp y_lo = p[1];
        const Fp y_hi = p[2];
        const Fp r = p[3];
        const Fp s = p[4];
        const Fp d0 = p[5];
        const Fp d1 = p[6];
        const Fp d2 = p[7];

        const Fp one_minus_s = kOne - s;
        const Fp sign_1m2s = one_minus_s - s;  // 1 - 2*s
        const Fp y_u24 = y_lo + y_hi * kPow16;
        const Fp y = y_u24 - kPow23;
        const Fp d = d0 + d1 * kPow16 + d2 * kPow32;

        const Fp c1 = s * one_minus_s;
        const Fp c2 = acc + kHalf - (kOneQ12 * (y + sign_1m2s * d) + r);
        const Fp c3 = one_minus_s * d * (kInt24Max - y);
        const Fp c4 = s * d * y_u24;  // Note: y + 2^23 == y_u24 identically!

        return ExtField(c1) + eta * c2 + eta2 * c3 + eta3 * c4;
    };

    cb.eval_ext = [eta, eta2, eta3](const ExtField* p, const ExtField*) -> ExtField {
        const ExtField acc = p[0];
        const ExtField y_lo = p[1];
        const ExtField y_hi = p[2];
        const ExtField r = p[3];
        const ExtField s = p[4];
        const ExtField d0 = p[5];
        const ExtField d1 = p[6];
        const ExtField d2 = p[7];

        const ExtField one_minus_s = ExtField::one() - s;
        const ExtField sign_1m2s = one_minus_s - s;
        const ExtField y_u24 = y_lo + y_hi * kPow16;
        const ExtField y = y_u24 - ExtField(kPow23);
        const ExtField d = d0 + d1 * kPow16 + d2 * kPow32;

        const ExtField c1 = s * one_minus_s;
        const ExtField c2 = acc + ExtField(kHalf) - ((y + sign_1m2s * d) * kOneQ12 + r);
        const ExtField c3 = one_minus_s * d * (ExtField(kInt24Max) - y);
        const ExtField c4 = s * d * y_u24;

        return c1 + eta * c2 + eta2 * c3 + eta3 * c4;
    };

    // Compact GPU-resident RPN program for (((C4 * eta + C3) * eta + C2) * eta + C1), max stack depth = 4!
    static constexpr Fp kU24Max = Fp::from_raw_unchecked((1ULL << 24) - 1ULL);
    const Fp kNegPow23 = -kPow23;
    GpuPolyBuilder b;
    // tmp[0] = y_u24 = y_lo + 2^16 * y_hi
    b.load_priv(1).load_priv(2).scale_fp(kPow16).add().store_tmp(0);
    // tmp[1] = d = d0 + 2^16 * d1 + 2^32 * d2
    b.load_priv(5).load_priv(6).scale_fp(kPow16).add().load_priv(7).scale_fp(kPow32).add().store_tmp(1);
    // tmp[2] = 1 - s
    b.load_priv(4).one_minus().store_tmp(2);
    // C4 = s * d * y_u24
    b.load_priv(4).load_tmp(1).mul().load_tmp(0).mul();
    // C3 = (1 - s) * d * (2^24 - 1 - y_u24); acc = C4 * eta + C3
    b.load_tmp(2).load_tmp(1).mul().const_fp(kU24Max).load_tmp(0).sub().mul().horner_step(eta);
    // C2 = (acc + 2048) - (4096 * ((y_u24 - 2^23) + ((1 - s) - s) * d) + r); acc = acc * eta + C2
    b.load_priv(0).add_fp(kHalf)
        .load_tmp(0).add_fp(kNegPow23)
        .load_tmp(2).load_priv(4).sub().load_tmp(1).mul().add()
        .scale_fp(kOneQ12).load_priv(3).add().sub()
        .horner_step(eta);
    // C1 = s * (1 - s); acc = acc * eta + C1
    b.load_priv(4).load_tmp(2).mul().horner_step(eta);
    cb.gpu_prog = std::move(b).build();

    return cb;
}

std::vector<LogUpQuerySpec> make_sat_round_shift12_u16_queries(const SatRoundShift12Cols& cols,
                                                               std::string_view prefix) {
    const auto& shp = cols.acc.full_shape;
    const PublicCol one_mask = PublicCol::const_one(shp, "one");
    const std::string p(prefix);

    auto mk = [&](std::string name, const PcsColRef& col, uint64_t scale = 1ULL) -> LogUpQuerySpec {
        LogUpQuerySpec q;
        q.label = p + "/" + name;
        q.full_shape = shp;
        q.cols = {LookupAffineCol::from_priv(col, Fp::from_raw_unchecked(scale), Fp::zero())};
        q.mu_is_public = true;
        q.mu_pub = one_mask;
        return q;
    };

    // All 8 T_u16 range lookups (including BOTH y_hi AND 256*y_hi, and BOTH r AND 16*r,
    // strictly preventing modular-inverse wrap attacks like y_hi = (P + 255)/256!):
    return {
        mk("y_lo", cols.y_lo, 1ULL),
        mk("y_hi", cols.y_hi, 1ULL),
        mk("y_hi_x256", cols.y_hi, 256ULL),
        mk("r", cols.r, 1ULL),
        mk("r_x16", cols.r, 16ULL),
        mk("d0", cols.d0, 1ULL),
        mk("d1", cols.d1, 1ULL),
        mk("d2", cols.d2, 1ULL),
    };
}

void SatRoundShift12Proof::serialize(BinaryWriter& w) const {
    zc_proof.serialize(w);
    u16_proof.serialize(w);
}

SatRoundShift12Proof SatRoundShift12Proof::deserialize(BinaryReader& r, uint32_t log2_len) {
    SatRoundShift12Proof p;
    p.zc_proof = ZeroCheckProof::deserialize(r, ZeroCheckMode::POINTWISE, log2_len, 3U, 3U, 8U);
    const std::array<uint32_t, 8> q_logs = {
        log2_len, log2_len, log2_len, log2_len, log2_len, log2_len, log2_len, log2_len};
    p.u16_proof = LogUpGkrProof::deserialize(r, q_logs, 16U);
    return p;
}

namespace {

void validate_sat_round_shift12_cols(const SatRoundShift12Cols& cols,
                                     const PcsColRef& u16_mult_col) {
    ARCHZKP_CHECK(!cols.acc.full_shape.empty());
    (void)product_shape(cols.acc.full_shape);
    const auto priv_arr = cols.as_priv_array();
    for (const auto& c : priv_arr) {
        ARCHZKP_CHECK(!c.is_virtual);
        ARCHZKP_CHECK(!c.is_single_elem);
        ARCHZKP_CHECK(c.full_shape == cols.acc.full_shape);
        ARCHZKP_CHECK(c.kept_axes.empty());
    }
    ARCHZKP_CHECK(!u16_mult_col.is_virtual);
    ARCHZKP_CHECK(!u16_mult_col.is_single_elem);
    ARCHZKP_CHECK(u16_mult_col.full_shape == std::vector<uint32_t>{T_U16_SIZE});
    ARCHZKP_CHECK(u16_mult_col.kept_axes.empty());
}

}  // namespace

SatRoundShift12Proof prove_sat_round_shift12(std::string_view stmt_id,
                                             const SatRoundShift12Cols& cols,
                                             const PcsColRef& u16_mult_col,
                                             ProverPcsSession& pcs,
                                             Transcript& tr) {
    validate_sat_round_shift12_cols(cols, u16_mult_col);
    const std::string sid(stmt_id);
    const auto priv_arr = cols.as_priv_array();
    std::vector<uint32_t> tids;
    tids.reserve(10);
    for (const auto& c : priv_arr) {
        tids.push_back(c.tree_idx);
    }
    tids.push_back(u16_mult_col.tree_idx);
    absorb_tree_roots_sorted(tr, sid + "/comm", pcs, std::move(tids));

    const ExtField eta = tr.squeeze_ext(sid + "/eta");
    const auto poly = make_sat_round_shift12_poly(eta);

    auto [zp, zout] = prove_gruen_zerocheck(
        sid + "/zc", ZeroCheckMode::POINTWISE, cols.acc.full_shape, priv_arr, {}, poly, pcs, tr);

    const auto queries = make_sat_round_shift12_u16_queries(cols, sid + "/u16");
    LogUpTableSpec tbl;
    tbl.label = "T_u16";
    tbl.full_shape = {T_U16_SIZE};
    tbl.cols = {LookupAffineCol::from_pub(PublicCol::lut_u16())};
    tbl.mult_is_public = false;
    tbl.mult_priv = u16_mult_col;

    auto lp = prove_logup_gkr(sid + "/logup", queries, tbl, pcs, tr);
    return SatRoundShift12Proof{std::move(zp), std::move(lp)};
}

void verify_sat_round_shift12(std::string_view stmt_id,
                              const SatRoundShift12Cols& cols,
                              const PcsColRef& u16_mult_col,
                              const SatRoundShift12Proof& proof,
                              VerifierPcsSession& pcs,
                              Transcript& tr) {
    validate_sat_round_shift12_cols(cols, u16_mult_col);
    const std::string sid(stmt_id);
    const auto priv_arr = cols.as_priv_array();
    std::vector<uint32_t> tids;
    tids.reserve(10);
    for (const auto& c : priv_arr) {
        tids.push_back(c.tree_idx);
    }
    tids.push_back(u16_mult_col.tree_idx);
    absorb_tree_roots_sorted(tr, sid + "/comm", pcs, std::move(tids));

    const ExtField eta = tr.squeeze_ext(sid + "/eta");
    const auto poly = make_sat_round_shift12_poly(eta);

    verify_gruen_zerocheck(sid + "/zc", ZeroCheckMode::POINTWISE, cols.acc.full_shape, priv_arr, {},
                           poly, proof.zc_proof, pcs, tr);

    const auto queries = make_sat_round_shift12_u16_queries(cols, sid + "/u16");
    LogUpTableSpec tbl;
    tbl.label = "T_u16";
    tbl.full_shape = {T_U16_SIZE};
    tbl.cols = {LookupAffineCol::from_pub(PublicCol::lut_u16())};
    tbl.mult_is_public = false;
    tbl.mult_priv = u16_mult_col;

    verify_logup_gkr(sid + "/logup", queries, tbl, proof.u16_proof, pcs, tr);
}

// ============================================================================
// LogUp* (ePrint 2025/946) Pushforward Indexed Table Evaluation (ARCHZKP-PROD-V2)
// ============================================================================

std::vector<ExtField> compute_logup_star_pushforward(uint64_t table_size,
                                                     std::span<const LogUpStarPushforwardInput> inputs,
                                                     bool prefer_cuda) {
    ARCHZKP_CHECK(table_size >= 1ULL && is_pow2_u64(table_size) && table_size <= (1ULL << 30));
    std::vector<ExtField> m_push(static_cast<size_t>(table_size), ExtField::zero());

#if defined(ARCHZKP_CUDA_ENABLED)
    size_t total_n = 0ULL;
    for (const auto& inp : inputs) total_n += inp.idx1_fp.size();
    if (prefer_cuda && total_n >= 16384ULL && is_cuda_available() &&
        cuda::cuda_query_free_vram_bytes() >= (table_size * sizeof(ExtField) + (256ULL << 20))) {
        std::vector<std::vector<ExtField>> owned_eq_lo;
        std::vector<std::vector<ExtField>> owned_eq_hi;
        owned_eq_lo.reserve(inputs.size());
        owned_eq_hi.reserve(inputs.size());
        std::vector<cuda::GpuLogUpStarPushInput> gpu_inputs;
        gpu_inputs.reserve(inputs.size());
        for (const auto& inp : inputs) {
            const size_t n = inp.idx1_fp.size();
            if (n == 0ULL) continue;
            const bool has_idx2 = !inp.idx2_fp.empty();
            ARCHZKP_CHECK(!has_idx2 || inp.idx2_fp.size() == n);
            const uint32_t ell = static_cast<uint32_t>(inp.eval_point.size());
            ARCHZKP_CHECK(ell <= 56U && n <= (1ULL << ell));

            const uint32_t m_lo = ell / 2U;
            const uint32_t m_hi = ell - m_lo;
            owned_eq_lo.push_back(build_eq_table(inp.eval_point.first(m_lo)));
            owned_eq_hi.push_back(build_eq_table(inp.eval_point.subspan(m_lo, m_hi)));

            cuda::GpuLogUpStarPushInput gi{};
            gi.idx1_fp = inp.idx1_fp;
            gi.scale1 = inp.scale1;
            gi.shift = inp.shift;
            gi.idx2_fp = inp.idx2_fp;
            gi.scale2 = inp.scale2;
            gi.eq_lo = owned_eq_lo.back();
            gi.eq_hi = owned_eq_hi.back();
            gi.beta = inp.beta;
            gpu_inputs.push_back(gi);
        }
        cuda::cuda_logup_star_accumulate_pushforward_batch(gpu_inputs, m_push);
        return m_push;
    }
#else
    (void)prefer_cuda;
#endif

    for (const auto& inp : inputs) {
        const size_t n = inp.idx1_fp.size();
        if (n == 0ULL) continue;
        const bool has_idx2 = !inp.idx2_fp.empty();
        ARCHZKP_CHECK(!has_idx2 || inp.idx2_fp.size() == n);
        const uint32_t ell = static_cast<uint32_t>(inp.eval_point.size());
        ARCHZKP_CHECK(ell <= 56U && n <= (1ULL << ell));

        const uint32_t m_lo = ell / 2U;
        const uint32_t m_hi = ell - m_lo;
        const auto eq_lo = build_eq_table(inp.eval_point.first(m_lo));
        const auto eq_hi = build_eq_table(inp.eval_point.subspan(m_lo, m_hi));

        const size_t lo_mask = eq_lo.size() - 1ULL;
        const ExtField beta = inp.beta;
        const Fp sc1 = inp.scale1;
        const Fp sc2 = inp.scale2;
        const Fp sh = inp.shift;

#if defined(_OPENMP)
        const int max_t = std::min(omp_get_max_threads(), 8);
        if (n >= 262144ULL && max_t >= 2 && static_cast<uint64_t>(max_t) * table_size * sizeof(ExtField) <= (256ULL << 20)) {
            std::vector<std::vector<ExtField>> locals(static_cast<size_t>(max_t),
                                                      std::vector<ExtField>(static_cast<size_t>(table_size), ExtField::zero()));
            std::atomic<bool> oob{false};
#pragma omp parallel num_threads(max_t)
            {
                const int tid = omp_get_thread_num();
                auto& loc = locals[static_cast<size_t>(tid)];
#pragma omp for schedule(static)
                for (int64_t ii = 0; ii < static_cast<int64_t>(n); ++ii) {
                    const size_t i = static_cast<size_t>(ii);
                    Fp k_fp = inp.idx1_fp[i] * sc1 + sh;
                    if (has_idx2) k_fp += inp.idx2_fp[i] * sc2;
                    if (k_fp.v >= table_size) {
                        oob.store(true, std::memory_order_relaxed);
                        continue;
                    }
                    loc[static_cast<size_t>(k_fp.v)] += beta * (eq_lo[i & lo_mask] * eq_hi[i >> m_lo]);
                }
            }
            if (oob.load(std::memory_order_relaxed)) {
                throw std::invalid_argument("compute_logup_star_pushforward: lookup index out of table range");
            }
#pragma omp parallel for schedule(static)
            for (int64_t ki = 0; ki < static_cast<int64_t>(table_size); ++ki) {
                const size_t k = static_cast<size_t>(ki);
                ExtField acc = m_push[k];
                for (int t = 0; t < max_t; ++t) acc += locals[static_cast<size_t>(t)][k];
                m_push[k] = acc;
            }
            continue;
        }
#endif
        for (size_t i = 0; i < n; ++i) {
            Fp k_fp = inp.idx1_fp[i] * sc1 + sh;
            if (has_idx2) k_fp += inp.idx2_fp[i] * sc2;
            if (k_fp.v >= table_size) {
                throw std::invalid_argument("compute_logup_star_pushforward: lookup index out of table range");
            }
            m_push[static_cast<size_t>(k_fp.v)] += beta * (eq_lo[i & lo_mask] * eq_hi[i >> m_lo]);
        }
    }

    return m_push;
}

void LogUpStarProof::serialize(BinaryWriter& w) const {
    pushforward_gkr.serialize(w);
    eval_sc_proof.serialize(w);
}

LogUpStarProof LogUpStarProof::deserialize(BinaryReader& r,
                                           std::span<const uint32_t> query_log2_sizes,
                                           uint32_t table_log2_size) {
    LogUpStarProof prf;
    prf.pushforward_gkr = LogUpGkrProof::deserialize(r, query_log2_sizes, table_log2_size);
    prf.eval_sc_proof = ZeroCheckProof::deserialize(r, ZeroCheckMode::SUM, table_log2_size, 2U, 2U, 1U);
    return prf;
}

namespace {

void build_logup_star_components(std::string_view stmt_id,
                                 std::span<const LogUpStarQuerySpec> queries,
                                 std::span<const ExtField> betas,
                                 const PcsColRef& m_push_ref,
                                 const PublicCol& table_val_pub,
                                 Transcript& tr,
                                 std::vector<LogUpQuerySpec>& lu_queries_out,
                                 LogUpTableSpec& lu_table_out,
                                 LinearForm& target_form_out,
                                 PointwisePolyCallback& prod_cb_out) {
    ARCHZKP_CHECK(!queries.empty());
    size_t expected_betas = 0;
    for (const auto& qs : queries) expected_betas += qs.has_msb_pair ? 2ULL : 1ULL;
    ARCHZKP_CHECK(betas.size() == expected_betas);
    ARCHZKP_CHECK(!m_push_ref.is_virtual && m_push_ref.is_ext);
    ARCHZKP_CHECK(table_val_pub.kind != PublicColKind::UNINITIALIZED);
    ARCHZKP_CHECK(m_push_ref.full_shape == table_val_pub.full_shape);
    const uint64_t tbl_sz = product_shape(table_val_pub.full_shape);
    ARCHZKP_CHECK(tbl_sz >= 1ULL && is_pow2_u64(tbl_sz));

    const std::string sid(stmt_id);
    tr.absorb_bytes("lustar/stmt", std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(sid.data()), sid.size()));
    tr.absorb_u64("lustar/Q", queries.size());
    tr.absorb_ext_vec("lustar/betas", betas);
    m_push_ref.absorb_into(tr, "lustar/mpush");
    table_val_pub.absorb_into(tr, "lustar/tval");

    lu_queries_out.clear();
    lu_queries_out.reserve(queries.size());
    target_form_out = LinearForm{};

    size_t beta_cursor = 0;
    for (size_t s = 0; s < queries.size(); ++s) {
        const auto& qs = queries[s];
        const uint64_t q_dom = product_shape(qs.full_shape);
        tr.absorb_bytes("lustar/q" + std::to_string(s) + "/lbl",
                        std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(qs.label.data()), qs.label.size()));
        tr.absorb_ext_vec("lustar/q" + std::to_string(s) + "/pt", qs.eval_point);
        tr.absorb_ext("lustar/q" + std::to_string(s) + "/vhat", qs.claimed_val_ref.shown);
        tr.absorb_ext("lustar/q" + std::to_string(s) + "/vbeta", qs.claimed_val_ref.factor);

        LogUpQuerySpec lq;
        lq.label = qs.label;
        lq.full_shape = qs.full_shape;
        lq.cols = {qs.index_col};
        lq.mu_is_public = true;
        if (qs.has_msb_pair) {
            ARCHZKP_CHECK(!qs.full_shape.empty() && qs.full_shape[0] == 2U);
            ARCHZKP_CHECK(qs.eval_point.size() == log2_exact_u64(q_dom >> 1));
            const ExtField b0 = betas[beta_cursor++];
            const ExtField b1 = betas[beta_cursor++];
            tr.absorb_ext("lustar/q" + std::to_string(s) + "/pvhat", qs.pair_claimed_val_ref.shown);
            tr.absorb_ext("lustar/q" + std::to_string(s) + "/pvbeta", qs.pair_claimed_val_ref.factor);
            lq.mu_pub = PublicCol::scaled_eq_point_msb_pair(
                qs.full_shape, qs.eval_point, b0, b1, "lustar_eq_" + std::to_string(s));
            target_form_out.add_hidden(qs.claimed_val_ref, b0);
            target_form_out.add_hidden(qs.pair_claimed_val_ref, b1);
        } else {
            ARCHZKP_CHECK(qs.eval_point.size() == log2_exact_u64(q_dom));
            const ExtField b0 = betas[beta_cursor++];
            lq.mu_pub = PublicCol::scaled_eq_point(
                qs.full_shape, qs.eval_point, b0, {}, "lustar_eq_" + std::to_string(s));
            target_form_out.add_hidden(qs.claimed_val_ref, b0);
        }
        lu_queries_out.push_back(std::move(lq));
    }

    lu_table_out = LogUpTableSpec{};
    lu_table_out.label = sid + "/tbl";
    lu_table_out.full_shape = table_val_pub.full_shape;
    lu_table_out.cols = {LookupAffineCol::from_pub(PublicCol::physical_index(table_val_pub.full_shape, {}, "k_idx"))};
    lu_table_out.mult_is_public = false;
    lu_table_out.mult_priv = m_push_ref;

    prod_cb_out = PointwisePolyCallback{};
    prod_cb_out.degree = 2U;
    prod_cb_out.priv_degree = 2U;
    prod_cb_out.eval_ext = [](const ExtField* p, const ExtField* b) -> ExtField {
        return p[0] * b[0];
    };
    GpuPolyBuilder gb;
    gb.load_priv(0U).load_pub(0U).mul();
    prod_cb_out.gpu_prog = std::move(gb).build();
}

}  // namespace

LogUpStarProof prove_logup_star(std::string_view stmt_id,
                                std::span<const LogUpStarQuerySpec> queries,
                                std::span<const ExtField> betas,
                                const PcsColRef& m_push_ref,
                                const PublicCol& table_val_pub,
                                ProverPcsSession& pcs,
                                Transcript& tr,
                                JaggedTreeClaimSink* jagged_sink) {
    std::vector<LogUpQuerySpec> lu_queries;
    LogUpTableSpec lu_table;
    LinearForm target_form;
    PointwisePolyCallback prod_cb;
    build_logup_star_components(stmt_id, queries, betas, m_push_ref, table_val_pub, tr,
                                lu_queries, lu_table, target_form, prod_cb);

    const std::string sid(stmt_id);
    LogUpStarProof prf;
    prf.pushforward_gkr = prove_logup_gkr(sid + "/push", lu_queries, lu_table, pcs, tr, jagged_sink);
    const std::array<PcsColRef, 1> sc_priv = {m_push_ref};
    const std::array<PublicCol, 1> sc_pub = {table_val_pub};
    auto [sc_prf, sc_out] = prove_gruen_zerocheck(
        sid + "/eval", ZeroCheckMode::SUM, table_val_pub.full_shape,
        sc_priv, sc_pub, prod_cb, pcs, tr, &target_form, {}, {}, jagged_sink);
    (void)sc_out;
    prf.eval_sc_proof = std::move(sc_prf);
    return prf;
}

void verify_logup_star(std::string_view stmt_id,
                       std::span<const LogUpStarQuerySpec> queries,
                       std::span<const ExtField> betas,
                       const PcsColRef& m_push_ref,
                       const PublicCol& table_val_pub,
                       const LogUpStarProof& proof,
                       VerifierPcsSession& pcs,
                       Transcript& tr,
                       JaggedTreeClaimSink* jagged_sink) {
    std::vector<LogUpQuerySpec> lu_queries;
    LogUpTableSpec lu_table;
    LinearForm target_form;
    PointwisePolyCallback prod_cb;
    build_logup_star_components(stmt_id, queries, betas, m_push_ref, table_val_pub, tr,
                                lu_queries, lu_table, target_form, prod_cb);

    const std::string sid(stmt_id);
    verify_logup_gkr(sid + "/push", lu_queries, lu_table, proof.pushforward_gkr, pcs, tr, jagged_sink);
    const std::array<PcsColRef, 1> sc_priv = {m_push_ref};
    const std::array<PublicCol, 1> sc_pub = {table_val_pub};
    (void)verify_gruen_zerocheck(
        sid + "/eval", ZeroCheckMode::SUM, table_val_pub.full_shape,
        sc_priv, sc_pub, prod_cb, proof.eval_sc_proof, pcs, tr, &target_form, {}, jagged_sink);
}

// ============================================================================
// Public-Shape Jagged PCS Claim Collector & Dense Sum-Check Reduction (II.3)
// ============================================================================

std::vector<TableRegistration> build_jagged_row_block_registrations(uint64_t m_rows_packed,
                                                                    uint64_t k_data) {
    ARCHZKP_CHECK(m_rows_packed >= 1ULL && m_rows_packed <= (1ULL << 30));
    ARCHZKP_CHECK(k_data >= 1ULL && is_pow2_u64(k_data) && k_data <= (1ULL << 31));
    std::vector<TableRegistration> regs;
    for (int b = 30; b >= 0; --b) {
        if (((m_rows_packed >> b) & 1ULL) != 0ULL) {
            const uint32_t rows_blk = static_cast<uint32_t>(1ULL << b);
            regs.push_back(TableRegistration::make(
                "jagged_blk_" + std::to_string(b),
                {rows_blk, static_cast<uint32_t>(k_data)}));
        }
    }
    ARCHZKP_CHECK(!regs.empty());
    return regs;
}

void add_jagged_dense_eval_to_claim(uint32_t tree_idx,
                                    const JaggedPackPlan& plan,
                                    std::span<const ExtField> r_dense,
                                    ExtField coeff,
                                    LinearForm& cl) {
    ARCHZKP_CHECK(r_dense.size() == plan.log2_dense_domain);
    const auto r_col = r_dense.first(plan.log2_k_data);
    const auto r_row = r_dense.subspan(plan.log2_k_data, plan.log2_m_rows);

    uint32_t blk_idx = 0U;
    uint64_t row_cursor = 0ULL;
    for (int b = 30; b >= 0; --b) {
        if (((plan.m_rows_packed >> b) & 1ULL) == 0ULL) continue;
        const uint32_t ub = static_cast<uint32_t>(b);
        const uint64_t blk_rows = 1ULL << ub;
        ARCHZKP_CHECK((row_cursor & (blk_rows - 1ULL)) == 0ULL);
        const uint64_t prefix_val = row_cursor >> ub;
        const ExtField prefix_wt = (ub < plan.log2_m_rows)
                                       ? eq_at_index(r_row.subspan(ub), prefix_val)
                                       : ExtField::one();
        std::vector<ExtField> blk_pt;
        blk_pt.reserve(static_cast<size_t>(plan.log2_k_data) + ub);
        blk_pt.insert(blk_pt.end(), r_col.begin(), r_col.end());
        if (ub > 0U) {
            blk_pt.insert(blk_pt.end(), r_row.begin(), r_row.begin() + static_cast<ptrdiff_t>(ub));
        }
        cl.add_table_eval(tree_idx, blk_idx, std::move(blk_pt), coeff * prefix_wt);
        row_cursor += blk_rows;
        ++blk_idx;
    }
    ARCHZKP_CHECK(row_cursor == plan.m_rows_packed);
}

JaggedTreeClaimSink JaggedTreeClaimSink::create(uint32_t tree_idx,
                                                JaggedPackPlan plan,
                                                const JointMasterTree* prover_tree) {
    JaggedTreeClaimSink sink;
    sink.tree_idx = tree_idx;
    sink.plan = std::move(plan);
    sink.prover_tree = prover_tree;
    sink.logical_tables.reserve(sink.plan.slices.size() + 16U);
    for (const auto& sl : sink.plan.slices) {
        sink.logical_tables.push_back(JaggedLogicalEntry{
            sl.start_offset, sl.exact_elems, sl.log2_domain, 0ULL, 0ULL, 0U, 0U});
    }
    if (prover_tree != nullptr) {
        ARCHZKP_CHECK(!prover_tree->layout().is_ext);
        ARCHZKP_CHECK(prover_tree->layout().m_rows == sink.plan.m_rows_packed);
        ARCHZKP_CHECK(prover_tree->layout().k_data == sink.plan.k_data);
    }
    return sink;
}

void JaggedTreeClaimSink::set_2d_strided(uint32_t table_id,
                                         uint64_t num_rows_2d,
                                         uint64_t row_len_2d,
                                         uint32_t log2_col_2d) {
    ARCHZKP_CHECK(table_id < logical_tables.size());
    ARCHZKP_CHECK(num_rows_2d >= 1ULL && is_pow2_u64(num_rows_2d));
    ARCHZKP_CHECK(row_len_2d >= 1ULL && log2_col_2d <= 32U && row_len_2d <= (1ULL << log2_col_2d));
    auto& e = logical_tables[table_id];
    ARCHZKP_CHECK(num_rows_2d * row_len_2d == e.exact_elems);
    e.num_rows_2d = num_rows_2d;
    e.row_len_2d = row_len_2d;
    e.log2_col_2d = log2_col_2d;
    e.log2_domain_2d = log2_exact_u64(num_rows_2d) + log2_col_2d;
}

uint32_t JaggedTreeClaimSink::add_subslice_alias(uint32_t parent_table_id,
                                                 uint64_t sub_offset,
                                                 uint64_t sub_elems,
                                                 uint32_t sub_log2) {
    ARCHZKP_CHECK(parent_table_id < logical_tables.size());
    ARCHZKP_CHECK(sub_elems >= 1ULL && sub_elems <= (1ULL << sub_log2));
    const auto& par = logical_tables[parent_table_id];
    ARCHZKP_CHECK(sub_offset <= par.exact_elems && sub_elems <= par.exact_elems - sub_offset);
    const uint32_t id = static_cast<uint32_t>(logical_tables.size());
    logical_tables.push_back(JaggedLogicalEntry{
        par.start_offset + sub_offset, sub_elems, sub_log2, 0ULL, 0ULL, 0U, 0U});
    return id;
}

bool JaggedTreeClaimSink::try_intercept_claim(LinearForm& cl) {
    for (const auto& bm : cl.bilinear_terms) {
        ARCHZKP_CHECK(bm.tree_idx != tree_idx);
    }
    bool touches_jagged = false;
    for (const auto& tm : cl.table_terms) {
        if (tm.tree_idx == tree_idx) {
            touches_jagged = true;
            break;
        }
    }
    if (!touches_jagged) return false;

    JaggedBatchedClaim bc;
    bc.rhs_form.const_term = -cl.const_term;
    for (const auto& [slot, coeff] : cl.mask_terms) {
        bc.rhs_form.add_mask(slot, -coeff);
    }
    for (const auto& bm : cl.bilinear_terms) {
        bc.rhs_form.add_bilinear(bm.tree_idx, bm.q_row, bm.q_col, -bm.coeff);
    }
    for (auto& tm : cl.table_terms) {
        if (tm.tree_idx != tree_idx) {
            bc.rhs_form.add_table_eval(tm.tree_idx, tm.table_id, std::move(tm.point), -tm.coeff);
            continue;
        }
        ARCHZKP_CHECK(tm.table_id < logical_tables.size());
        const auto& e = logical_tables[tm.table_id];
        JaggedClaimTerm jt;
        jt.start_offset = e.start_offset;
        jt.exact_elems = e.exact_elems;
        jt.point = std::move(tm.point);
        jt.coeff = tm.coeff;
        if (e.num_rows_2d > 0ULL && e.row_len_2d < (1ULL << e.log2_col_2d) &&
            jt.point.size() == e.log2_domain_2d) {
            jt.log2_domain = e.log2_domain_2d;
            jt.num_rows_2d = e.num_rows_2d;
            jt.row_len_2d = e.row_len_2d;
            jt.log2_col_2d = e.log2_col_2d;
        } else {
            ARCHZKP_CHECK(jt.point.size() == e.log2_domain);
            jt.log2_domain = e.log2_domain;
        }
        bc.lhs_terms.push_back(std::move(jt));
    }
    ARCHZKP_CHECK(!bc.lhs_terms.empty());
    claims.push_back(std::move(bc));
    return true;
}

std::span<const Fp> JaggedTreeClaimSink::raw_slice_fp(uint32_t table_id) const {
    ARCHZKP_CHECK(prover_tree != nullptr && table_id < logical_tables.size());
    const auto& e = logical_tables[table_id];
    return prover_tree->try_dense_fp_range(static_cast<size_t>(e.start_offset), static_cast<size_t>(e.exact_elems));
}

namespace {

CompactFpRange jagged_range_fp(const JaggedLogicalEntry& entry, const CompactFpRowSource* source,
                               uint32_t expected_log2) {
    CompactFpRange range{source, static_cast<size_t>(entry.start_offset), static_cast<size_t>(entry.exact_elems)};
    if (entry.num_rows_2d > 0 && expected_log2 == entry.log2_domain_2d &&
        entry.row_len_2d < (1ULL << entry.log2_col_2d)) {
        range.row_elems = static_cast<size_t>(entry.row_len_2d);
        range.row_stride = size_t(1) << entry.log2_col_2d;
    }
    return range;
}

void read_jagged_padded_fp(const JaggedTreeClaimSink& sink, uint32_t table_id, uint32_t expected_log2,
                           std::span<Fp> dst) {
    const auto& entry = sink.logical_tables[table_id];
    const auto range = jagged_range_fp(entry, nullptr, expected_log2);
    if (range.row_stride == 0) {
        ARCHZKP_CHECK(range.elem_count <= dst.size());
        sink.read_slice_fp(table_id, 0, dst.first(range.elem_count));
        std::fill(dst.begin() + range.elem_count, dst.end(), Fp::zero());
        return;
    }
    ARCHZKP_CHECK(entry.num_rows_2d <= dst.size() / range.row_stride);
    // Read several contiguous physical rows together, including on device-only sources.
    const size_t stripe_rows = std::max<size_t>(1, (1ULL << 18) / range.row_elems);
    std::vector<Fp> stripe(std::min<size_t>(stripe_rows, entry.num_rows_2d) * range.row_elems);
    for (size_t r = 0; r < entry.num_rows_2d; r += stripe_rows) {
        const size_t take = std::min<size_t>(stripe_rows, entry.num_rows_2d - r);
        sink.read_slice_fp(table_id, r * range.row_elems, std::span<Fp>(stripe).first(take * range.row_elems));
        for (size_t i = 0; i < take; ++i) {
            auto row = dst.subspan((r + i) * range.row_stride, range.row_stride);
            std::copy_n(stripe.data() + i * range.row_elems, range.row_elems, row.data());
            std::fill(row.begin() + range.row_elems, row.end(), Fp::zero());
        }
    }
    std::fill(dst.begin() + entry.num_rows_2d * range.row_stride, dst.end(), Fp::zero());
}

}  // namespace

CompactFpRange JaggedTreeClaimSink::compact_slice_fp(uint32_t table_id, uint32_t expected_log2) const {
    ARCHZKP_CHECK(prover_tree != nullptr && table_id < logical_tables.size());
    const auto* source = prover_tree->compact_source();
    if (source == nullptr) return {};
    return jagged_range_fp(logical_tables[table_id], source, expected_log2);
}

void JaggedTreeClaimSink::read_slice_fp(uint32_t table_id, size_t local_offset, std::span<Fp> dst) const {
    ARCHZKP_CHECK(prover_tree != nullptr && table_id < logical_tables.size());
    const auto& e = logical_tables[table_id];
    ARCHZKP_CHECK(local_offset <= e.exact_elems && dst.size() <= e.exact_elems - local_offset);
    if (dst.empty()) return;
    size_t offset = static_cast<size_t>(e.start_offset) + local_offset;
    const auto dense = prover_tree->try_dense_fp_range(offset, dst.size());
    if (!dense.empty()) {
        std::copy(dense.begin(), dense.end(), dst.begin());
        return;
    }

    // The Jagged logical tables, including aliases, cut across PCS row blocks.
    const auto& layout = prover_tree->layout();
    const auto start = [&](const PackedTableEntry& t) { return t.row_start * layout.k_data + t.col_start; };
    auto block = std::upper_bound(layout.tables.begin(), layout.tables.end(), offset,
        [&](size_t off, const PackedTableEntry& t) { return off < start(t); });
    ARCHZKP_CHECK(block != layout.tables.begin());
    --block;
    while (!dst.empty()) {
        ARCHZKP_CHECK(block != layout.tables.end() && offset >= start(*block));
        const size_t within = offset - start(*block);
        ARCHZKP_CHECK(within < block->num_elems);
        const size_t take = std::min<size_t>(dst.size(), block->num_elems - within);
        prover_tree->read_table_fp_range(block->table_id, within, dst.first(take));
        offset += take;
        dst = dst.subspan(take);
        ++block;
    }
}

std::vector<Fp> JaggedTreeClaimSink::materialize_padded_fp(uint32_t table_id, uint32_t expected_log2) const {
    ARCHZKP_CHECK(prover_tree != nullptr && table_id < logical_tables.size());
    std::vector<Fp> out(size_t(1) << expected_log2);
    read_jagged_padded_fp(*this, table_id, expected_log2, out);
    return out;
}

AlignedFpBuffer JaggedTreeClaimSink::materialize_padded_fp_aligned(uint32_t table_id,
                                                                   uint32_t expected_log2) const {
    ARCHZKP_CHECK(prover_tree != nullptr && table_id < logical_tables.size());
    AlignedFpBuffer out(size_t(1) << expected_log2, /*zero_init_parallel=*/false);
    read_jagged_padded_fp(*this, table_id, expected_log2, out.span());
    return out;
}

ExtField JaggedTreeClaimSink::eval_logical_mle(uint32_t table_id, std::span<const ExtField> point) const {
    ARCHZKP_CHECK(prover_tree != nullptr && table_id < logical_tables.size());
    const auto& e = logical_tables[table_id];
    const auto raw = raw_slice_fp(table_id);

    auto eval_rows = [&](size_t offset, size_t count, std::span<const ExtField> eq_col,
                         std::span<const ExtField> eq_row) {
        const size_t cols = eq_col.size();
        const size_t full_rows = count / cols;
        const size_t tail = count % cols;
        const size_t stripe_rows = std::max<size_t>(1, (1ULL << 19) / cols);
        ExtField acc = ExtField::zero();
        std::vector<Fp> decoded;
        auto decode = [&](size_t pos, size_t len) -> std::span<const Fp> {
            if (!raw.empty()) return raw.subspan(pos, len);
            decoded.resize(len);
            read_slice_fp(table_id, pos, decoded);
            return decoded;
        };
        std::vector<ExtField> projections;
        for (size_t r = 0; r < full_rows; r += stripe_rows) {
            const size_t take = std::min(stripe_rows, full_rows - r);
            const size_t start = offset + r * cols;
            projections.resize(take);
            bool on_device = false;
#if defined(ARCHZKP_CUDA_ENABLED)
            if (const auto* source = prover_tree->compact_source(); source != nullptr && source->has_device_segments() &&
                take * cols >= 4096) {
                on_device = cuda::cuda_compact_fp_row_dots(*source, e.start_offset + start, cols, eq_col, projections);
            }
#endif
            if (!on_device) {
                const auto data = decode(start, take * cols);
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (take >= 4 && take * cols >= 16384)
#endif
                for (int64_t i = 0; i < static_cast<int64_t>(take); ++i) {
                    projections[i] = dot_ext_fp_local(eq_col, data.subspan(i * cols, cols));
                }
            }
            acc += ExtField::dot_n(eq_row.subspan(r, take), projections);
        }
        if (tail != 0) {
            acc += eq_row[full_rows] * dot_ext_fp_local(eq_col.first(tail), decode(offset + full_rows * cols, tail));
        }
        return acc;
    };

    if (e.num_rows_2d > 0 && e.row_len_2d < (1ULL << e.log2_col_2d) && point.size() == e.log2_domain_2d) {
        const auto eq_col = build_eq_prefix(point.first(e.log2_col_2d), e.row_len_2d);
        const auto eq_row = build_eq_prefix(point.subspan(e.log2_col_2d), e.num_rows_2d);
        return eval_rows(0, e.exact_elems, eq_col, eq_row);
    }
    ARCHZKP_CHECK(point.size() == e.log2_domain);
    size_t rem_bits = point.size();
    size_t slice_off = 0;
    while (rem_bits > 0) {
        const ExtField& bit_v = point[rem_bits - 1];
        if (bit_v.is_zero()) {
            --rem_bits;
        } else if (bit_v == ExtField::one()) {
            --rem_bits;
            slice_off += size_t(1) << rem_bits;
        } else {
            break;
        }
    }
    if (slice_off >= e.exact_elems) return ExtField::zero();
    const size_t eff_len = std::min<size_t>(size_t(1) << rem_bits, e.exact_elems - slice_off);
    const uint32_t m_lo = static_cast<uint32_t>(rem_bits / 2U);
    const size_t n_lo = size_t(1) << m_lo;
    const auto eq_col = build_eq_table(point.first(m_lo));
    const auto eq_row = build_eq_prefix(point.subspan(m_lo, rem_bits - m_lo), (eff_len + n_lo - 1) / n_lo);
    return eval_rows(slice_off, eff_len, eq_col, eq_row);
}

void JaggedReductionProof::serialize(BinaryWriter& w) const {
    dense_sc_proof.serialize(w);
}

JaggedReductionProof JaggedReductionProof::deserialize(BinaryReader& r, uint32_t ell_dense) {
    JaggedReductionProof prf;
    prf.dense_sc_proof = ZeroCheckProof::deserialize(r, ZeroCheckMode::SUM, ell_dense, 2U, 2U, 1U);
    return prf;
}

namespace {

template <typename SessionT>
void build_jagged_reduction_batch(std::string_view stmt_id,
                                  const JaggedTreeClaimSink& sink,
                                  const SessionT& pcs,
                                  Transcript& tr,
                                  LinearForm& start_form_out,
                                  std::vector<JaggedClaimTerm>& all_terms_out) {
    ARCHZKP_CHECK(!sink.claims.empty());
    const std::string sid(stmt_id);
    tr.absorb_bytes("jag/stmt", std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(sid.data()), sid.size()));
    tr.absorb_u64("jag/tree_idx", sink.tree_idx);
    tr.absorb_u64("jag/ell_dense", sink.plan.log2_dense_domain);
    tr.absorb_u64("jag/k_data", sink.plan.k_data);
    tr.absorb_u64("jag/total_packed", sink.plan.total_packed_elems);
    tr.absorb_u64("jag/m_rows_packed", sink.plan.m_rows_packed);
    tr.absorb_u64("jag/num_claims", sink.claims.size());

    std::vector<uint32_t> tids = {sink.tree_idx};
    for (const auto& cl : sink.claims) {
        for (const auto& tm : cl.rhs_form.table_terms) tids.push_back(tm.tree_idx);
        for (const auto& bm : cl.rhs_form.bilinear_terms) tids.push_back(bm.tree_idx);
    }
    absorb_tree_roots_sorted(tr, "jag/comm", pcs, std::move(tids));

    // Strict (C-1) transcript binding of every jagged LHS term & RHS LinearForm before squeezing jag/gamma!
    for (size_t ci = 0; ci < sink.claims.size(); ++ci) {
        const auto& cl = sink.claims[ci];
        const std::string cpre = "jag/c" + std::to_string(ci);
        tr.absorb_u64(cpre + "/n_lhs", cl.lhs_terms.size());
        for (size_t ti = 0; ti < cl.lhs_terms.size(); ++ti) {
            const auto& t = cl.lhs_terms[ti];
            const std::string tpre = cpre + "/l" + std::to_string(ti);
            tr.absorb_u64(tpre + "/start", t.start_offset);
            tr.absorb_u64(tpre + "/elems", t.exact_elems);
            tr.absorb_u64(tpre + "/l2d", t.log2_domain);
            tr.absorb_u64(tpre + "/nr2", t.num_rows_2d);
            tr.absorb_u64(tpre + "/rl2", t.row_len_2d);
            tr.absorb_u64(tpre + "/lc2", t.log2_col_2d);
            tr.absorb_u64(tpre + "/plen", t.point.size());
            for (size_t pi = 0; pi < t.point.size(); ++pi) {
                tr.absorb_ext(tpre + "/p", t.point[pi]);
            }
            tr.absorb_ext(tpre + "/coeff", t.coeff);
        }
        absorb_linear_form(tr, cpre + "/rhs", cl.rhs_form);
    }

    const ExtField gamma_jag = squeeze_ext_nonzero(tr, "jag/gamma");

    start_form_out = LinearForm{};
    all_terms_out.clear();
    ExtField gpow = ExtField::one();
    for (const auto& cl : sink.claims) {
        start_form_out.add_scaled(cl.rhs_form, gpow);
        for (const auto& t : cl.lhs_terms) {
            JaggedClaimTerm wt = t;
            wt.coeff *= gpow;
            all_terms_out.push_back(std::move(wt));
        }
        gpow *= gamma_jag;
    }
}

ExtField eval_jagged_batch_weights_at(std::span<const JaggedClaimTerm> terms,
                                      std::span<const ExtField> r_dense) {
    ExtField acc = ExtField::zero();
    for (const auto& t : terms) {
        if (t.num_rows_2d > 0ULL) {
            const auto r_col = std::span<const ExtField>(t.point).first(t.log2_col_2d);
            const auto r_row = std::span<const ExtField>(t.point).subspan(t.log2_col_2d);
            acc += t.coeff * eval_jagged_2d_strided_indicator(
                                 r_dense, t.start_offset, t.num_rows_2d, t.row_len_2d, r_row, r_col);
        } else {
            acc += t.coeff * eval_jagged_interval_eq(r_dense, t.start_offset, t.exact_elems, t.point);
        }
    }
    return acc;
}

void fill_jagged_weight_chunk(std::span<const JaggedClaimTerm> terms,
                              uint64_t chunk_start,
                              size_t chunk_len,
                              std::span<ExtField> w_out) {
    ARCHZKP_CHECK(w_out.size() == chunk_len);
    std::fill(w_out.begin(), w_out.end(), ExtField::zero());
    const uint64_t chunk_end = chunk_start + static_cast<uint64_t>(chunk_len);

    for (const auto& t : terms) {
        const uint64_t t_start = t.start_offset;
        const uint64_t t_end = t_start + t.exact_elems;
        if (t_end <= chunk_start || t_start >= chunk_end) continue;

        if (t.num_rows_2d == 0ULL) {
            uint32_t eff_ell = static_cast<uint32_t>(t.point.size());
            uint64_t y_base = 0ULL;
            while (eff_ell > 0U) {
                const ExtField& hi = t.point[eff_ell - 1U];
                if (hi.is_zero()) {
                    --eff_ell;
                } else if (hi == ExtField::one()) {
                    --eff_ell;
                    y_base |= (1ULL << eff_ell);
                } else {
                    break;
                }
            }
            if (y_base >= t.exact_elems) continue;
            const uint64_t eff_len = std::min<uint64_t>(1ULL << eff_ell, t.exact_elems - y_base);
            const uint64_t eff_start = t_start + y_base;
            const uint64_t eff_end = eff_start + eff_len;
            if (eff_end <= chunk_start || eff_start >= chunk_end) continue;

            const uint64_t u_lo = (chunk_start > eff_start) ? (chunk_start - eff_start) : 0ULL;
            const uint64_t u_hi = std::min<uint64_t>(eff_len, chunk_end - eff_start);
            const uint32_t m_lo = eff_ell / 2U;
            const uint32_t m_hi = eff_ell - m_lo;
            const auto eq_lo = build_eq_table(std::span<const ExtField>(t.point).first(m_lo));
            auto eq_hi = build_eq_table(std::span<const ExtField>(t.point).subspan(m_lo, m_hi));
            for (auto& eh : eq_hi) eh *= t.coeff;
            const uint64_t lo_mask = eq_lo.size() - 1ULL;
            const uint64_t count = u_hi - u_lo;
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (count >= 16384ULL)
#endif
            for (int64_t off = 0; off < static_cast<int64_t>(count); ++off) {
                const uint64_t u = u_lo + static_cast<uint64_t>(off);
                const ExtField eh = eq_hi[static_cast<size_t>(u >> m_lo)];
                if (!eh.is_zero()) {
                    const size_t dst = static_cast<size_t>((eff_start + u) - chunk_start);
                    w_out[dst] += eh * eq_lo[static_cast<size_t>(u & lo_mask)];
                }
            }
        } else {
            const auto r_col = std::span<const ExtField>(t.point).first(t.log2_col_2d);
            const auto r_row = std::span<const ExtField>(t.point).subspan(t.log2_col_2d);
            const auto eq_rows = build_eq_prefix(r_row, t.num_rows_2d);
            const uint32_t m_lo = t.log2_col_2d / 2U;
            const uint32_t m_hi = t.log2_col_2d - m_lo;
            const auto eq_clo = build_eq_table(r_col.first(m_lo));
            const auto eq_chi = build_eq_table(r_col.subspan(m_lo, m_hi));
            const uint64_t clo_mask = eq_clo.size() - 1ULL;

            for (uint64_t row = 0ULL; row < t.num_rows_2d; ++row) {
                const uint64_t r_start = t_start + row * t.row_len_2d;
                const uint64_t r_end = r_start + t.row_len_2d;
                if (r_end <= chunk_start || r_start >= chunk_end) continue;
                const uint64_t v_lo = (chunk_start > r_start) ? (chunk_start - r_start) : 0ULL;
                const uint64_t v_hi = std::min<uint64_t>(t.row_len_2d, chunk_end - r_start);
                const ExtField row_sc = t.coeff * eq_rows[static_cast<size_t>(row)];
                const uint64_t count = v_hi - v_lo;
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (count >= 16384ULL)
#endif
                for (int64_t off = 0; off < static_cast<int64_t>(count); ++off) {
                    const uint64_t v = v_lo + static_cast<uint64_t>(off);
                    const size_t dst = static_cast<size_t>((r_start + v) - chunk_start);
                    w_out[dst] += row_sc * (eq_clo[static_cast<size_t>(v & clo_mask)] *
                                            eq_chi[static_cast<size_t>(v >> m_lo)]);
                }
            }
        }
    }
}

void eval_jagged_round0_cpu(std::span<const Fp> d_fp,
                            std::span<const ExtField> w_ext,
                            std::array<ExtField, 3>& evals_out) {
    const size_t len = d_fp.size();
    const size_t pairs = (len + 1ULL) >> 1;
    ExtField f0 = ExtField::zero();
    ExtField f1 = ExtField::zero();
    ExtField f2 = ExtField::zero();

#if defined(_OPENMP)
    if (pairs >= 8192ULL) {
        const size_t n_blocks = 64ULL;
        const size_t blk_sz = (pairs + n_blocks - 1ULL) / n_blocks;
        std::vector<std::array<ExtField, 3>> parts(n_blocks, {ExtField::zero(), ExtField::zero(), ExtField::zero()});
#pragma omp parallel for schedule(static)
        for (int64_t bi = 0; bi < static_cast<int64_t>(n_blocks); ++bi) {
            const size_t b = static_cast<size_t>(bi);
            const size_t lo = b * blk_sz;
            const size_t hi = std::min(pairs, lo + blk_sz);
            ExtField a0 = ExtField::zero(), a1 = ExtField::zero(), a2 = ExtField::zero();
            for (size_t i = lo; i < hi; ++i) {
                const size_t i0 = 2ULL * i;
                const size_t i1 = i0 + 1ULL;
                const Fp d0 = d_fp[i0];
                const Fp d1 = (i1 < len) ? d_fp[i1] : Fp::zero();
                const Fp d2 = (d1 + d1) - d0;
                const ExtField w0 = w_ext[i0];
                const ExtField w1 = (i1 < len) ? w_ext[i1] : ExtField::zero();
                const ExtField w2 = (w1 + w1) - w0;
                a0 += w0 * d0;
                a1 += w1 * d1;
                a2 += w2 * d2;
            }
            parts[b] = {a0, a1, a2};
        }
        for (const auto& p : parts) {
            f0 += p[0];
            f1 += p[1];
            f2 += p[2];
        }
        evals_out = {f0, f1, f2};
        return;
    }
#endif
    for (size_t i = 0; i < pairs; ++i) {
        const size_t i0 = 2ULL * i;
        const size_t i1 = i0 + 1ULL;
        const Fp d0 = d_fp[i0];
        const Fp d1 = (i1 < len) ? d_fp[i1] : Fp::zero();
        const Fp d2 = (d1 + d1) - d0;
        const ExtField w0 = w_ext[i0];
        const ExtField w1 = (i1 < len) ? w_ext[i1] : ExtField::zero();
        const ExtField w2 = (w1 + w1) - w0;
        f0 += w0 * d0;
        f1 += w1 * d1;
        f2 += w2 * d2;
    }
    evals_out = {f0, f1, f2};
}

void fold_jagged_round0_cpu(std::span<const Fp> d_fp,
                            std::span<const ExtField> w_ext,
                            ExtField gamma0,
                            std::span<ExtField> d_out,
                            std::span<ExtField> w_out) {
    const size_t len = d_fp.size();
    const size_t pairs = (len + 1ULL) >> 1;
    ARCHZKP_CHECK(d_out.size() == pairs && w_out.size() == pairs);
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (pairs >= 8192ULL)
#endif
    for (int64_t ii = 0; ii < static_cast<int64_t>(pairs); ++ii) {
        const size_t i = static_cast<size_t>(ii);
        const size_t i0 = 2ULL * i;
        const size_t i1 = i0 + 1ULL;
        const Fp d0 = d_fp[i0];
        const Fp d1 = (i1 < len) ? d_fp[i1] : Fp::zero();
        const ExtField w0 = w_ext[i0];
        const ExtField w1 = (i1 < len) ? w_ext[i1] : ExtField::zero();
        d_out[i] = ExtField(d0) + gamma0 * (d1 - d0);
        w_out[i] = w0 + gamma0 * (w1 - w0);
    }
}

void eval_jagged_round_ext_cpu(std::span<const ExtField> d_ext,
                               std::span<const ExtField> w_ext,
                               std::array<ExtField, 3>& evals_out) {
    const size_t len = d_ext.size();
    const size_t pairs = (len + 1ULL) >> 1;
    ExtField f0 = ExtField::zero();
    ExtField f1 = ExtField::zero();
    ExtField f2 = ExtField::zero();

#if defined(_OPENMP)
    if (pairs >= 8192ULL) {
        const size_t n_blocks = 64ULL;
        const size_t blk_sz = (pairs + n_blocks - 1ULL) / n_blocks;
        std::vector<std::array<ExtField, 3>> parts(n_blocks, {ExtField::zero(), ExtField::zero(), ExtField::zero()});
#pragma omp parallel for schedule(static)
        for (int64_t bi = 0; bi < static_cast<int64_t>(n_blocks); ++bi) {
            const size_t b = static_cast<size_t>(bi);
            const size_t lo = b * blk_sz;
            const size_t hi = std::min(pairs, lo + blk_sz);
            ExtField a0 = ExtField::zero(), a1 = ExtField::zero(), a2 = ExtField::zero();
            for (size_t i = lo; i < hi; ++i) {
                const size_t i0 = 2ULL * i;
                const size_t i1 = i0 + 1ULL;
                const ExtField d0 = d_ext[i0];
                const ExtField d1 = (i1 < len) ? d_ext[i1] : ExtField::zero();
                const ExtField d2 = (d1 + d1) - d0;
                const ExtField w0 = w_ext[i0];
                const ExtField w1 = (i1 < len) ? w_ext[i1] : ExtField::zero();
                const ExtField w2 = (w1 + w1) - w0;
                a0 += d0 * w0;
                a1 += d1 * w1;
                a2 += d2 * w2;
            }
            parts[b] = {a0, a1, a2};
        }
        for (const auto& p : parts) {
            f0 += p[0];
            f1 += p[1];
            f2 += p[2];
        }
        evals_out = {f0, f1, f2};
        return;
    }
#endif
    for (size_t i = 0; i < pairs; ++i) {
        const size_t i0 = 2ULL * i;
        const size_t i1 = i0 + 1ULL;
        const ExtField d0 = d_ext[i0];
        const ExtField d1 = (i1 < len) ? d_ext[i1] : ExtField::zero();
        const ExtField d2 = (d1 + d1) - d0;
        const ExtField w0 = w_ext[i0];
        const ExtField w1 = (i1 < len) ? w_ext[i1] : ExtField::zero();
        const ExtField w2 = (w1 + w1) - w0;
        f0 += d0 * w0;
        f1 += d1 * w1;
        f2 += d2 * w2;
    }
    evals_out = {f0, f1, f2};
}

void fold_jagged_round_ext_cpu(std::span<const ExtField> d_ext,
                               std::span<const ExtField> w_ext,
                               ExtField gamma_r,
                               std::vector<ExtField>& d_nxt,
                               std::vector<ExtField>& w_nxt) {
    const size_t len = d_ext.size();
    const size_t pairs = (len + 1ULL) >> 1;
    d_nxt.resize(pairs);
    w_nxt.resize(pairs);
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (pairs >= 8192ULL)
#endif
    for (int64_t ii = 0; ii < static_cast<int64_t>(pairs); ++ii) {
        const size_t i = static_cast<size_t>(ii);
        const size_t i0 = 2ULL * i;
        const size_t i1 = i0 + 1ULL;
        const ExtField d0 = d_ext[i0];
        const ExtField d1 = (i1 < len) ? d_ext[i1] : ExtField::zero();
        const ExtField w0 = w_ext[i0];
        const ExtField w1 = (i1 < len) ? w_ext[i1] : ExtField::zero();
        d_nxt[i] = d0 + gamma_r * (d1 - d0);
        w_nxt[i] = w0 + gamma_r * (w1 - w0);
    }
}

void fold_jagged_stripe_cpu(std::span<const Fp> d_fp,
                            std::span<const ExtField> w_ext,
                            std::span<const ExtField> eq,
                            std::span<ExtField> d_out,
                            std::span<ExtField> w_out) {
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (d_fp.size() >= 16384ULL)
#endif
    for (int64_t j = 0; j < static_cast<int64_t>(d_out.size()); ++j) {
        const size_t i = static_cast<size_t>(j);
        const size_t base = i * eq.size();
        const size_t take = std::min(eq.size(), d_fp.size() - base);
        ExtField d = ExtField::zero();
        ExtField w = ExtField::zero();
        for (size_t b = 0; b < take; ++b) {
            d += eq[b] * d_fp[base + b];
            w += eq[b] * w_ext[base + b];
        }
        d_out[i] = d;
        w_out[i] = w;
    }
}

#if defined(ARCHZKP_CUDA_ENABLED)
cuda::GpuJaggedWeightPlan build_gpu_jagged_weight_plan(std::span<const JaggedClaimTerm> terms,
                                                       uint64_t n_pack) {
    cuda::GpuJaggedWeightPlan plan;
    for (const auto& t : terms) {
        if (t.coeff.is_zero() || t.exact_elems == 0ULL || t.start_offset >= n_pack) continue;
        if (t.num_rows_2d == 0ULL) {
            uint32_t eff_ell = static_cast<uint32_t>(t.point.size());
            uint64_t y_base = 0ULL;
            while (eff_ell > 0U) {
                const ExtField& hi = t.point[eff_ell - 1U];
                if (hi.is_zero()) {
                    --eff_ell;
                } else if (hi == ExtField::one()) {
                    --eff_ell;
                    y_base |= (1ULL << eff_ell);
                } else {
                    break;
                }
            }
            if (y_base >= t.exact_elems) continue;
            const uint64_t eff_start = t.start_offset + y_base;
            if (eff_start >= n_pack) continue;
            const uint64_t raw_eff_len = std::min<uint64_t>(1ULL << eff_ell, t.exact_elems - y_base);
            const uint64_t eff_len = std::min<uint64_t>(raw_eff_len, n_pack - eff_start);
            if (eff_len == 0ULL) continue;

            const uint32_t m_lo = eff_ell / 2U;
            const uint32_t m_hi = eff_ell - m_lo;
            const auto eq_lo = build_eq_table(std::span<const ExtField>(t.point).first(m_lo));
            auto eq_hi = build_eq_table(std::span<const ExtField>(t.point).subspan(m_lo, m_hi));
            for (auto& eh : eq_hi) eh *= t.coeff;

            cuda::GpuJaggedTerm1D gt{};
            gt.start_offset = eff_start;
            gt.len = eff_len;
            gt.eq_lo_off = plan.eq_slab.size();
            plan.eq_slab.insert(plan.eq_slab.end(), eq_lo.begin(), eq_lo.end());
            gt.eq_hi_off = plan.eq_slab.size();
            plan.eq_slab.insert(plan.eq_slab.end(), eq_hi.begin(), eq_hi.end());
            gt.lo_mask = eq_lo.size() - 1ULL;
            gt.m_lo = m_lo;
            plan.terms_1d.push_back(gt);
        } else {
            if (t.row_len_2d == 0ULL) continue;
            const auto r_col = std::span<const ExtField>(t.point).first(t.log2_col_2d);
            const auto r_row = std::span<const ExtField>(t.point).subspan(t.log2_col_2d);
            auto eq_rows = build_eq_prefix(r_row, t.num_rows_2d);
            for (auto& er : eq_rows) er *= t.coeff;
            const uint32_t m_lo = t.log2_col_2d / 2U;
            const uint32_t m_hi = t.log2_col_2d - m_lo;
            const auto eq_clo = build_eq_table(r_col.first(m_lo));
            const auto eq_chi = build_eq_table(r_col.subspan(m_lo, m_hi));

            cuda::GpuJaggedTerm2D gt{};
            gt.start_offset = t.start_offset;
            gt.num_rows_2d = t.num_rows_2d;
            gt.row_len_2d = t.row_len_2d;
            gt.eq_rows_off = plan.eq_slab.size();
            plan.eq_slab.insert(plan.eq_slab.end(), eq_rows.begin(), eq_rows.end());
            gt.eq_clo_off = plan.eq_slab.size();
            plan.eq_slab.insert(plan.eq_slab.end(), eq_clo.begin(), eq_clo.end());
            gt.eq_chi_off = plan.eq_slab.size();
            plan.eq_slab.insert(plan.eq_slab.end(), eq_chi.begin(), eq_chi.end());
            gt.clo_mask = eq_clo.size() - 1ULL;
            gt.m_lo = m_lo;
            plan.terms_2d.push_back(gt);
        }
    }
    return plan;
}
#endif

}  // namespace

JaggedReductionProof prove_jagged_reduction(std::string_view stmt_id,
                                            const JaggedTreeClaimSink& sink,
                                            ProverPcsSession& pcs,
                                            Transcript& tr) {
    ARCHZKP_CHECK(sink.prover_tree != nullptr);
    LinearForm start_form;
    std::vector<JaggedClaimTerm> all_terms;
    build_jagged_reduction_batch(stmt_id, sink, pcs, tr, start_form, all_terms);

    const uint32_t ell = sink.plan.log2_dense_domain;
    constexpr uint32_t kDeg = 2U;
    constexpr uint32_t kPrivDeg = 2U;
    constexpr uint32_t kNumEnd = 1U;

    const size_t u_slots_cnt = ZkHidingPoly::total_slots(ell, kDeg, kPrivDeg);
    const uint32_t u_slot_base = pcs.alloc_mask_slots(u_slots_cnt);
    const uint32_t end_slot_base = pcs.alloc_mask_slots(kNumEnd);

    ZkHidingPoly hpoly;
    hpoly.is_eq_mode = false;
    hpoly.num_vars = ell;
    hpoly.degree = kDeg;
    hpoly.priv_degree = kPrivDeg;
    hpoly.slot_base = u_slot_base;
    hpoly.m.resize(u_slots_cnt);
    for (size_t i = 0; i < u_slots_cnt; ++i) {
        hpoly.m[i] = pcs.get_mask_value(u_slot_base + static_cast<uint32_t>(i));
    }

    const ExtField pub_c = start_form.public_part();
    ExtField diff_pub_minus_c = ExtField::zero();
    for (const auto& [slot, coeff] : start_form.mask_terms) {
        diff_pub_minus_c -= coeff * pcs.get_mask_value(slot);
    }
    for (const auto& tm : start_form.table_terms) {
        ARCHZKP_CHECK(tm.tree_idx != sink.tree_idx);
        diff_pub_minus_c -= tm.coeff * pcs.tree(tm.tree_idx).eval_table_mle(tm.table_id, tm.point);
    }
    for (const auto& bm : start_form.bilinear_terms) {
        ARCHZKP_CHECK(bm.tree_idx != sink.tree_idx);
        diff_pub_minus_c -= bm.coeff * eval_bilinear_start(pcs.tree(bm.tree_idx), bm, pcs.prefer_cuda());
    }

    ZeroCheckProof prf;
    prf.mode = ZeroCheckMode::SUM;
    prf.num_vars = ell;
    prf.degree = kDeg;
    prf.priv_degree = kPrivDeg;
    prf.num_end_values = kNumEnd;
    prf.hs = hpoly.compute_hs({});
    prf.round_scalars.resize(static_cast<size_t>(ell) * kDeg);

    tr.absorb_ext("jag/hs", prf.hs);
    const ExtField eps = squeeze_ext_nonzero(tr, "jag/eps");
    ExtField cur = prf.hs + eps * pub_c;

    std::vector<ExtField> gammas(ell);
    ExtField prefix_u = ExtField::zero();
    ExtField prod_gamma = ExtField::one();

    auto finish_round = [&](uint32_t r, const std::array<ExtField, 3>& f_ev) -> ExtField {
        std::array<ExtField, 3> u_ev{};
        hpoly.plain_round_evals(r, prefix_u, u_ev);
        const ExtField shift_k = eps * diff_pub_minus_c * prod_gamma;
        const std::array<ExtField, 3> h_ev = {
            u_ev[0] + eps * f_ev[0],
            u_ev[1] + eps * f_ev[1] + shift_k,
            u_ev[2] + eps * f_ev[2] + (shift_k + shift_k),
        };
        if (h_ev[0] + h_ev[1] != cur) {
            throw std::runtime_error("Honest prover JaggedReduction Sum-Check witness violation in " +
                                     std::string(stmt_id));
        }
        prf.round_scalars[static_cast<size_t>(r) * 2ULL + 0ULL] = h_ev[0];
        prf.round_scalars[static_cast<size_t>(r) * 2ULL + 1ULL] = h_ev[2];
        tr.absorb_ext("jag/r" + std::to_string(r) + "_h0", h_ev[0]);
        tr.absorb_ext("jag/r" + std::to_string(r) + "_h2", h_ev[2]);
        const ExtField gr = tr.squeeze_ext("jag/g" + std::to_string(r));
        gammas[r] = gr;
        cur = eval_univariate_from_evals(h_ev, gr);
        prefix_u = prefix_u * gr + hpoly.eval_u_spatial_at(r, gr);
        prod_gamma *= gr;
        return gr;
    };

    const size_t n_pack = static_cast<size_t>(sink.plan.total_packed_elems);
    const auto* source = sink.prover_tree->compact_source();
    const auto d_dense_fp = sink.prover_tree->try_dense_fp_range(0, n_pack);
    ARCHZKP_CHECK(source != nullptr || d_dense_fp.size() == n_pack);
    auto read_stripe = [&](size_t off, size_t take, std::vector<Fp>& stripe) -> std::span<const Fp> {
        if (!d_dense_fp.empty()) return d_dense_fp.subspan(off, take);
        stripe.resize(take);
        source->read_fp(off, stripe);
        return stripe;
    };
    ExtField d_end = ExtField::zero();
    ExtField w_end = ExtField::zero();

    if (ell == 0U) {
        ARCHZKP_CHECK(n_pack == 1ULL);
        std::vector<Fp> stripe;
        d_end = ExtField(read_stripe(0, 1, stripe).front());
        w_end = eval_jagged_batch_weights_at(all_terms, {});
        ARCHZKP_CHECK(d_end * w_end == (pub_c - diff_pub_minus_c));
    } else {
        bool ran_full_gpu_jagged = false;
#if defined(ARCHZKP_CUDA_ENABLED)
        if (pcs.prefer_cuda() && n_pack >= 4096ULL && is_cuda_available()) {
            const auto gpu_plan = build_gpu_jagged_weight_plan(all_terms, static_cast<uint64_t>(n_pack));
            auto sess = source != nullptr
                ? cuda::CudaJaggedReductionSession::try_create(*source, n_pack, ell, gpu_plan)
                : cuda::CudaJaggedReductionSession::try_create(d_dense_fp, ell, gpu_plan);
            if (sess) {
                for (uint32_t r = 0U; r < ell; ++r) {
                    std::array<ExtField, 3> fr_ev{};
                    sess->eval_round(r, fr_ev);
                    const ExtField gr = finish_round(r, fr_ev);
                    sess->fold_round(r, gr);
                }
                std::tie(d_end, w_end) = sess->fetch_endpoints();
                ran_full_gpu_jagged = true;
            }
        }
#endif
        if (!ran_full_gpu_jagged) {
            constexpr size_t kFullMatCap = 1ULL << 25;
            const uint32_t first_resident = std::max(1U, static_cast<uint32_t>(std::bit_width((n_pack - 1) / kFullMatCap)));
            const size_t n_resident = ((n_pack - 1) >> first_resident) + 1;
            std::vector<ExtField> d_cur(n_resident);
            std::vector<ExtField> w_cur(n_resident);

            // The streamed stripes start on pairs of folded entries in every replay round.
            const size_t chunk_size = std::max(size_t(1) << 23, size_t(1) << first_resident);
#if defined(ARCHZKP_CUDA_ENABLED)
            const bool use_gpu_r0 =
                pcs.prefer_cuda() && n_pack >= 16384ULL && is_cuda_available() &&
                cuda::cuda_query_free_vram_bytes() >= (56ULL * static_cast<uint64_t>(chunk_size) + (256ULL << 20));
#endif

            if (n_pack <= kFullMatCap && !d_dense_fp.empty()) {
                std::vector<ExtField> w0(n_pack);
                fill_jagged_weight_chunk(all_terms, 0ULL, n_pack, w0);
                std::array<ExtField, 3> f0_ev = {ExtField::zero(), ExtField::zero(), ExtField::zero()};
#if defined(ARCHZKP_CUDA_ENABLED)
                if (use_gpu_r0 && cuda::cuda_query_free_vram_bytes() >=
                                      56ULL * static_cast<uint64_t>(n_pack) + (256ULL << 20)) {
                    cuda::cuda_jagged_sc_round0_eval_chunk(d_dense_fp, w0, f0_ev);
                    const ExtField g0 = finish_round(0U, f0_ev);
                    cuda::cuda_jagged_sc_fold0_chunk(d_dense_fp, w0, g0, d_cur, w_cur);
                } else
#endif
                {
                    eval_jagged_round0_cpu(d_dense_fp, w0, f0_ev);
                    const ExtField g0 = finish_round(0U, f0_ev);
                    fold_jagged_round0_cpu(d_dense_fp, w0, g0, d_cur, w_cur);
                }
            } else {
                std::vector<Fp> decoded;
                std::vector<ExtField> w_chunk(std::min(chunk_size, n_pack));
                auto for_each_stripe = [&](auto process) {
                    for (size_t off = 0; off < n_pack; off += chunk_size) {
                        const size_t take = std::min(chunk_size, n_pack - off);
                        const auto w_sp = std::span<ExtField>(w_chunk).first(take);
                        const auto d_sp = read_stripe(off, take, decoded);
                        fill_jagged_weight_chunk(all_terms, static_cast<uint64_t>(off), take, w_sp);
                        process(off, d_sp, w_sp);
                    }
                };

                std::array<ExtField, 3> f0_ev = {ExtField::zero(), ExtField::zero(), ExtField::zero()};
                for_each_stripe([&](size_t, std::span<const Fp> d_sp, std::span<const ExtField> w_sp) {
                    std::array<ExtField, 3> part{};
#if defined(ARCHZKP_CUDA_ENABLED)
                    if (use_gpu_r0) {
                        cuda::cuda_jagged_sc_round0_eval_chunk(d_sp, w_sp, part);
                    } else
#endif
                    {
                        eval_jagged_round0_cpu(d_sp, w_sp, part);
                    }
                    f0_ev[0] += part[0];
                    f0_ev[1] += part[1];
                    f0_ev[2] += part[2];
                });
                const ExtField g0 = finish_round(0U, f0_ev);
                if (first_resident == 1U) {
                    for_each_stripe([&](size_t off, std::span<const Fp> d_sp, std::span<const ExtField> w_sp) {
                        const size_t pair_take = (d_sp.size() + 1ULL) >> 1;
                        const auto d_out = std::span<ExtField>(d_cur).subspan(off >> 1, pair_take);
                        const auto w_out = std::span<ExtField>(w_cur).subspan(off >> 1, pair_take);
#if defined(ARCHZKP_CUDA_ENABLED)
                        if (use_gpu_r0) {
                            cuda::cuda_jagged_sc_fold0_chunk(d_sp, w_sp, g0, d_out, w_out);
                        } else
#endif
                        {
                            fold_jagged_round0_cpu(d_sp, w_sp, g0, d_out, w_out);
                        }
                    });
                } else {
                    // Replay only the prefix that cannot be kept in memory.
                    const size_t replay_len = (std::min(chunk_size, n_pack) + 1ULL) >> 1;
                    std::vector<ExtField> d_folded(replay_len);
                    std::vector<ExtField> w_folded(replay_len);
                    const auto gamma_span = std::span<const ExtField>(gammas);
                    for (uint32_t r = 1; r < first_resident; ++r) {
                        const auto eq = build_eq_table(gamma_span.first(r));
                        std::array<ExtField, 3> evals{};
                        for_each_stripe([&](size_t, std::span<const Fp> d_sp, std::span<const ExtField> w_sp) {
                            const size_t len = ((d_sp.size() - 1) >> r) + 1;
                            const auto d = std::span<ExtField>(d_folded).first(len);
                            const auto w = std::span<ExtField>(w_folded).first(len);
                            fold_jagged_stripe_cpu(d_sp, w_sp, eq, d, w);
                            std::array<ExtField, 3> part{};
                            eval_jagged_round_ext_cpu(d, w, part);
                            for (size_t j = 0; j < evals.size(); ++j) evals[j] += part[j];
                        });
                        finish_round(r, evals);
                    }
                    const auto eq = build_eq_table(gamma_span.first(first_resident));
                    for_each_stripe([&](size_t off, std::span<const Fp> d_sp, std::span<const ExtField> w_sp) {
                        const size_t base = off >> first_resident;
                        const size_t len = ((d_sp.size() - 1) >> first_resident) + 1;
                        fold_jagged_stripe_cpu(d_sp, w_sp, eq, std::span<ExtField>(d_cur).subspan(base, len),
                                               std::span<ExtField>(w_cur).subspan(base, len));
                    });
                }
            }

            bool ran_gpu_tail = false;
#if defined(ARCHZKP_CUDA_ENABLED)
            if (ell > first_resident && pcs.prefer_cuda() && d_cur.size() >= 4096ULL && is_cuda_available() &&
                cuda::cuda_query_free_vram_bytes() >= cuda::CudaJaggedSumCheckSession::estimate_vram_bytes(d_cur.size())) {
                cuda::CudaJaggedSumCheckSession sess(d_cur, w_cur);
                std::vector<ExtField>{}.swap(d_cur);
                std::vector<ExtField>{}.swap(w_cur);
                for (uint32_t r = first_resident; r < ell; ++r) {
                    std::array<ExtField, 3> fr_ev{};
                    sess.eval_round(fr_ev);
                    const ExtField gr = finish_round(r, fr_ev);
                    sess.fold_round(gr);
                }
                std::tie(d_end, w_end) = sess.fetch_endpoints();
                ran_gpu_tail = true;
            }
#endif
            if (!ran_gpu_tail) {
                std::vector<ExtField> d_nxt, w_nxt;
                for (uint32_t r = first_resident; r < ell; ++r) {
                    std::array<ExtField, 3> fr_ev{};
                    eval_jagged_round_ext_cpu(d_cur, w_cur, fr_ev);
                    const ExtField gr = finish_round(r, fr_ev);
                    fold_jagged_round_ext_cpu(d_cur, w_cur, gr, d_nxt, w_nxt);
                    d_cur.swap(d_nxt);
                    w_cur.swap(w_nxt);
                }
                ARCHZKP_CHECK(d_cur.size() == 1ULL && w_cur.size() == 1ULL);
                d_end = d_cur[0];
                w_end = w_cur[0];
            }
        }
    }

    // Cross-check exact O(C * ell) closed-form verifier indicator against folded W_dense endpoint!
    const ExtField w_end_verifier = eval_jagged_batch_weights_at(all_terms, gammas);
    ARCHZKP_CHECK(w_end == w_end_verifier);

    // PSC Y step (d_Y = 2, n_end = 1): P(Y) = (d_end + Y * delta0) * w_end
    const ExtField delta0 = pcs.get_mask_value(end_slot_base);
    prf.y_coeffs = {hpoly.u_y(1U) + eps * (delta0 * w_end), hpoly.u_y(2U)};
    tr.absorb_ext("jag/yq1", prf.y_coeffs[0]);
    tr.absorb_ext("jag/yq2", prf.y_coeffs[1]);

    const ExtField beta = squeeze_ext_nonzero(tr, "jag/beta");
    cur += prf.y_coeffs[0] * beta + prf.y_coeffs[1] * (beta * beta);

    const ExtField v_hat = d_end + beta * delta0;
    prf.end_values = {v_hat};
    tr.absorb_ext("jag/vhat0", v_hat);
    const ExtField s0_eval = v_hat * w_end;

    // Emit Claim 0: U(gammas, beta) - eps * prod_gamma * (start_form - pub_c) + eps * s0_eval - cur == 0
    LinearForm claim0;
    ZkHidingPoly::add_eval_to_claim(false, ell, kDeg, kPrivDeg, u_slot_base, gammas, beta, claim0);
    const ExtField scale = -(eps * prod_gamma);
    for (const auto& [slot, coeff] : start_form.mask_terms) {
        claim0.add_mask(slot, scale * coeff);
    }
    for (const auto& tm : start_form.table_terms) {
        claim0.add_table_eval(tm.tree_idx, tm.table_id, tm.point, scale * tm.coeff);
    }
    for (const auto& bm : start_form.bilinear_terms) {
        claim0.add_bilinear(bm.tree_idx, bm.q_row, bm.q_col, scale * bm.coeff);
    }
    claim0.add_const(eps * s0_eval - cur);
    pcs.add_claim(std::move(claim0));

    // Emit 1 single dense PCS claim on Tree `sink.tree_idx` (collapses ALL jagged claims into 1 TensorGroup!)
    LinearForm leaf_cl;
    add_jagged_dense_eval_to_claim(sink.tree_idx, sink.plan, gammas, ExtField::one(), leaf_cl);
    leaf_cl.add_mask(end_slot_base, beta);
    leaf_cl.add_const(-v_hat);
    pcs.add_claim(std::move(leaf_cl));

    return JaggedReductionProof{std::move(prf)};
}

void verify_jagged_reduction(std::string_view stmt_id,
                             const JaggedTreeClaimSink& sink,
                             const JaggedReductionProof& proof,
                             VerifierPcsSession& pcs,
                             Transcript& tr) {
    LinearForm start_form;
    std::vector<JaggedClaimTerm> all_terms;
    build_jagged_reduction_batch(stmt_id, sink, pcs, tr, start_form, all_terms);

    const uint32_t ell = sink.plan.log2_dense_domain;
    constexpr uint32_t kDeg = 2U;
    constexpr uint32_t kPrivDeg = 2U;
    constexpr uint32_t kNumEnd = 1U;
    const auto& prf = proof.dense_sc_proof;
    if (prf.mode != ZeroCheckMode::SUM || prf.num_vars != ell || prf.degree != kDeg ||
        prf.priv_degree != kPrivDeg || prf.num_end_values != kNumEnd) {
        throw std::runtime_error("Verifier: JaggedReductionProof header mismatch");
    }
    if (prf.round_scalars.size() != static_cast<size_t>(ell) * kDeg ||
        prf.y_coeffs.size() != kPrivDeg || prf.end_values.size() != kNumEnd) {
        throw std::runtime_error("Verifier: JaggedReductionProof vector length mismatch");
    }

    const size_t u_slots_cnt = ZkHidingPoly::total_slots(ell, kDeg, kPrivDeg);
    const uint32_t u_slot_base = pcs.alloc_mask_slots(u_slots_cnt);
    const uint32_t end_slot_base = pcs.alloc_mask_slots(kNumEnd);

    const ExtField pub_c = start_form.public_part();
    tr.absorb_ext("jag/hs", prf.hs);
    const ExtField eps = squeeze_ext_nonzero(tr, "jag/eps");
    ExtField cur = prf.hs + eps * pub_c;

    std::vector<ExtField> gammas(ell);
    ExtField prod_gamma = ExtField::one();
    StackLabel jlbl;
    for (uint32_t r = 0U; r < ell; ++r) {
        const ExtField h0 = prf.round_scalars[static_cast<size_t>(r) * 2ULL + 0ULL];
        const ExtField h2 = prf.round_scalars[static_cast<size_t>(r) * 2ULL + 1ULL];
        const std::array<ExtField, 3> h_ev = {h0, cur - h0, h2};
        jlbl.clear();
        jlbl.append("jag/r");
        jlbl.append_u64(r);
        jlbl.append("_h0");
        tr.absorb_ext(jlbl.view(), h0);
        jlbl.clear();
        jlbl.append("jag/r");
        jlbl.append_u64(r);
        jlbl.append("_h2");
        tr.absorb_ext(jlbl.view(), h2);
        jlbl.clear();
        jlbl.append("jag/g");
        jlbl.append_u64(r);
        const ExtField gr = tr.squeeze_ext(jlbl.view());
        gammas[r] = gr;
        cur = eval_univariate_from_evals(h_ev, gr);
        prod_gamma *= gr;
    }

    const ExtField w_end = eval_jagged_batch_weights_at(all_terms, gammas);

    tr.absorb_ext("jag/yq1", prf.y_coeffs[0]);
    tr.absorb_ext("jag/yq2", prf.y_coeffs[1]);
    const ExtField beta = squeeze_ext_nonzero(tr, "jag/beta");
    cur += prf.y_coeffs[0] * beta + prf.y_coeffs[1] * (beta * beta);

    const ExtField v_hat = prf.end_values[0];
    tr.absorb_ext("jag/vhat0", v_hat);
    const ExtField s0_eval = v_hat * w_end;

    LinearForm claim0;
    ZkHidingPoly::add_eval_to_claim(false, ell, kDeg, kPrivDeg, u_slot_base, gammas, beta, claim0);
    const ExtField scale = -(eps * prod_gamma);
    for (const auto& [slot, coeff] : start_form.mask_terms) {
        claim0.add_mask(slot, scale * coeff);
    }
    for (const auto& tm : start_form.table_terms) {
        claim0.add_table_eval(tm.tree_idx, tm.table_id, tm.point, scale * tm.coeff);
    }
    for (const auto& bm : start_form.bilinear_terms) {
        claim0.add_bilinear(bm.tree_idx, bm.q_row, bm.q_col, scale * bm.coeff);
    }
    claim0.add_const(eps * s0_eval - cur);
    pcs.add_claim(std::move(claim0));

    LinearForm leaf_cl;
    add_jagged_dense_eval_to_claim(sink.tree_idx, sink.plan, gammas, ExtField::one(), leaf_cl);
    leaf_cl.add_mask(end_slot_base, beta);
    leaf_cl.add_const(-v_hat);
    pcs.add_claim(std::move(leaf_cl));
}

#if defined(ARCHZKP_CUDA_ENABLED)
namespace cuda {

void parallel_host_memcpy_omp(void* dst, const void* src, size_t bytes) noexcept {
    if (bytes == 0ULL) return;
#if defined(_OPENMP)
    if (bytes >= (2ULL << 20)) {
        auto* d = static_cast<uint8_t*>(dst);
        const auto* s = static_cast<const uint8_t*>(src);
        constexpr size_t kChunk = 1ULL << 19;  // 512 KiB
        const size_t nchunks = (bytes + kChunk - 1ULL) / kChunk;
#pragma omp parallel for schedule(static)
        for (int64_t ci = 0; ci < static_cast<int64_t>(nchunks); ++ci) {
            const size_t off = static_cast<size_t>(ci) * kChunk;
            const size_t len = std::min(kChunk, bytes - off);
            std::memcpy(d + off, s + off, len);
        }
        return;
    }
#endif
    std::memcpy(dst, src, bytes);
}

bool parallel_pack_fp_to_u8_omp(uint8_t* dst, const Fp* src, size_t count) noexcept {
    static_assert(sizeof(Fp) == sizeof(uint64_t), "Fp must be 8 bytes");
    if (count == 0ULL) return true;
    std::atomic<bool> overflow{false};
    constexpr size_t kChunk = 1ULL << 16;
    const size_t nchunks = (count + kChunk - 1ULL) / kChunk;
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (count >= (1ULL << 18))
#endif
    for (int64_t ci = 0; ci < static_cast<int64_t>(nchunks); ++ci) {
        if (overflow.load(std::memory_order_relaxed)) continue;
        const size_t beg = static_cast<size_t>(ci) * kChunk;
        const size_t end = std::min(count, beg + kChunk);
        uint64_t or_all = 0ULL;
        size_t i = beg;
#if defined(__AVX512F__)
        __m512i or_vec = _mm512_setzero_si512();
        for (; i + 8ULL <= end; i += 8ULL) {
            const __m512i v = _mm512_loadu_si512(reinterpret_cast<const void*>(src + i));
            or_vec = _mm512_or_si512(or_vec, v);
            const __m128i packed = _mm512_cvtepi64_epi8(v);
            _mm_storel_epi64(reinterpret_cast<__m128i*>(dst + i), packed);
        }
        alignas(64) uint64_t lanes[8];
        _mm512_store_si512(reinterpret_cast<void*>(lanes), or_vec);
        or_all |= (lanes[0] | lanes[1] | lanes[2] | lanes[3] | lanes[4] | lanes[5] | lanes[6] | lanes[7]);
#endif
        for (; i < end; ++i) {
            const uint64_t v = src[i].v;
            or_all |= v;
            dst[i] = static_cast<uint8_t>(v);
        }
        if ((or_all & ~255ULL) != 0ULL) {
            overflow.store(true, std::memory_order_relaxed);
        }
    }
    return !overflow.load(std::memory_order_relaxed);
}

bool parallel_pack_fp_to_u8_4k_omp(uint8_t* dst, const Fp* src, size_t count) noexcept {
    static_assert(sizeof(Fp) == sizeof(uint64_t), "Fp must be 8 bytes");
    if (count == 0ULL) return true;
    std::atomic<bool> overflow{false};
    constexpr size_t kChunk = 1ULL << 16;
    const size_t nchunks = (count + kChunk - 1ULL) / kChunk;
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (count >= (1ULL << 18))
#endif
    for (int64_t ci = 0; ci < static_cast<int64_t>(nchunks); ++ci) {
        if (overflow.load(std::memory_order_relaxed)) continue;
        const size_t beg = static_cast<size_t>(ci) * kChunk;
        const size_t end = std::min(count, beg + kChunk);
        uint64_t or_all = 0ULL;
        size_t i = beg;
#if defined(__AVX512F__)
        __m512i or_vec = _mm512_setzero_si512();
        for (; i + 8ULL <= end; i += 8ULL) {
            const __m512i v = _mm512_loadu_si512(reinterpret_cast<const void*>(src + i));
            or_vec = _mm512_or_si512(or_vec, v);
            const __m128i packed = _mm512_cvtepi64_epi8(_mm512_srli_epi64(v, 12));
            _mm_storel_epi64(reinterpret_cast<__m128i*>(dst + i), packed);
        }
        alignas(64) uint64_t lanes[8];
        _mm512_store_si512(reinterpret_cast<void*>(lanes), or_vec);
        or_all |= (lanes[0] | lanes[1] | lanes[2] | lanes[3] | lanes[4] | lanes[5] | lanes[6] | lanes[7]);
#endif
        for (; i < end; ++i) {
            const uint64_t v = src[i].v;
            or_all |= v;
            dst[i] = static_cast<uint8_t>(v >> 12U);
        }
        if ((or_all & ~0xFF000ULL) != 0ULL) {
            overflow.store(true, std::memory_order_relaxed);
        }
    }
    return !overflow.load(std::memory_order_relaxed);
}

bool parallel_pack_fp_to_u16_omp(uint16_t* dst, const Fp* src, size_t count) noexcept {
    static_assert(sizeof(Fp) == sizeof(uint64_t), "Fp must be 8 bytes");
    if (count == 0ULL) return true;
    std::atomic<bool> overflow{false};
    constexpr size_t kChunk = 1ULL << 16;
    const size_t nchunks = (count + kChunk - 1ULL) / kChunk;
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (count >= (1ULL << 18))
#endif
    for (int64_t ci = 0; ci < static_cast<int64_t>(nchunks); ++ci) {
        if (overflow.load(std::memory_order_relaxed)) continue;
        const size_t beg = static_cast<size_t>(ci) * kChunk;
        const size_t end = std::min(count, beg + kChunk);
        uint64_t or_all = 0ULL;
        size_t i = beg;
#if defined(__AVX512F__)
        __m512i or_vec = _mm512_setzero_si512();
        for (; i + 8ULL <= end; i += 8ULL) {
            const __m512i v = _mm512_loadu_si512(reinterpret_cast<const void*>(src + i));
            or_vec = _mm512_or_si512(or_vec, v);
            const __m128i packed = _mm512_cvtepi64_epi16(v);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), packed);
        }
        alignas(64) uint64_t lanes[8];
        _mm512_store_si512(reinterpret_cast<void*>(lanes), or_vec);
        or_all |= (lanes[0] | lanes[1] | lanes[2] | lanes[3] | lanes[4] | lanes[5] | lanes[6] | lanes[7]);
#endif
        for (; i < end; ++i) {
            const uint64_t v = src[i].v;
            or_all |= v;
            dst[i] = static_cast<uint16_t>(v);
        }
        if ((or_all & ~65535ULL) != 0ULL) {
            overflow.store(true, std::memory_order_relaxed);
        }
    }
    return !overflow.load(std::memory_order_relaxed);
}

}  // namespace cuda
#endif

}  // namespace archzkp
