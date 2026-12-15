#pragma once

#include "archzkp/common/binary_io.hpp"
#include "archzkp/common/luts.hpp"
#include "archzkp/common/tier_config.hpp"
#include "archzkp/common/types.hpp"
#include "archzkp/crypto/crypto.hpp"
#include "archzkp/field/field.hpp"
#include "archzkp/pcs/pcs.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace archzkp {

// ============================================================================
// LSB-First Multilinear Algebra & Univariate Interpolation Helpers
// ============================================================================

// eq(a, b) = prod_r (a[r]*b[r] + (1 - a[r])*(1 - b[r]))
ExtField eq_at_points(std::span<const ExtField> a, std::span<const ExtField> b);

// eq(pt, bin_lsb(idx)) in O(pt.size()) multiplications
ExtField eq_at_index(std::span<const ExtField> pt, uint64_t idx);

// MLE of physical index column idx(x) = sum_r 2^r * x_r
ExtField linear_index_mle(std::span<const ExtField> pt);

// MLE of first-row indicator 1[x == 0] = prod_r (1 - pt[r])
ExtField first_row_indicator_mle(std::span<const ExtField> pt);

// O(log T) closed-form MLE of causal mask 1[t >= j] over (t, j) in {0,1}^l x {0,1}^l (LSB-first)
ExtField causal_ge_mle(std::span<const ExtField> pt_t, std::span<const ExtField> pt_j);

// Split / join LSB-first multi-axis C-order points (innermost axis = lowest bits).
std::vector<std::vector<ExtField>> split_axis_points(std::span<const ExtField> point,
                                                     std::span<const uint32_t> shape);
std::vector<ExtField> join_axis_points(std::span<const std::vector<ExtField>> axis_points);
std::vector<ExtField> slice_broadcast_point(std::span<const ExtField> full_point,
                                            std::span<const uint32_t> full_shape,
                                            std::span<const uint32_t> kept_axes);

// Compute 64-bit LSB-first bit-dependency mask (bit r == 1 iff column varies on bit r).
uint64_t compute_bit_dependency_mask(std::span<const uint32_t> full_shape,
                                     std::span<const uint32_t> kept_axes,
                                     bool is_const = false);

// Exact Lagrange evaluation of degree-d (d in {1, 2, 3}) univariate polynomial from values at {0..d}.
ExtField eval_univariate_from_evals(std::span<const ExtField> evals_0_to_d, ExtField x);

// Convert values at {0..d} (d in {1, 2, 3}) to monomial coefficients (c_0..c_d).
void evals_to_monomial_coeffs(std::span<const ExtField> evals_0_to_d,
                              std::span<ExtField> coeffs_out);

// ============================================================================
// Private (PCS or Virtual) and Authoritative Local Public Column Descriptors
// ============================================================================

struct PcsColRef {
    std::string label;
    uint32_t tree_idx = 0;
    uint32_t table_id = 0;
    std::vector<uint32_t> full_shape;
    std::vector<uint32_t> kept_axes;   // Empty (when !is_single_elem) => full domain (all axes)
    bool is_single_elem = false;       // 1-element constant broadcast across full_shape
    bool is_ext = false;
    bool is_virtual = false;           // In-memory GKR/virtual column (not PCS-backed)

    uint64_t domain_size() const;
    uint32_t num_vars() const;
    uint64_t bit_dep_mask() const;
    std::vector<ExtField> endpoint_sub_point(std::span<const ExtField> full_pt) const;
    void absorb_into(Transcript& tr, std::string_view prefix) const;
};

enum class PublicColKind : uint8_t {
    CONST_FP = 0,
    CONST_EXT = 1,
    PHYSICAL_INDEX = 2,
    FIRST_ROW = 3,
    EQ_POINT = 4,
    CAUSAL_GE = 5,
    LUT_U16 = 6,
    LUT_FN_VAL = 7,
    LUT_NORM_DIM = 8,
    LUT_NORM_SCALE = 9,
    EXPLICIT_FP = 10,
    UNINITIALIZED = 255,
};

struct PublicCol {
    PublicColKind kind = PublicColKind::UNINITIALIZED;
    std::string label;
    std::vector<uint32_t> full_shape;
    std::vector<uint32_t> kept_axes;   // Empty => full domain (unless CONST_*)
    Fp const_fp_val = Fp::zero();
    ExtField const_ext_val = ExtField::zero();
    std::vector<ExtField> target_point;
    std::vector<Fp> explicit_fp_data;

    static PublicCol const_one(std::vector<uint32_t> full_shape, std::string label = "one");
    static PublicCol const_fp(std::vector<uint32_t> full_shape, Fp val, std::string label = "const_fp");
    static PublicCol const_ext(std::vector<uint32_t> full_shape, ExtField val, std::string label = "const_ext");
    static PublicCol physical_index(std::vector<uint32_t> full_shape,
                                    std::vector<uint32_t> kept_axes = {},
                                    std::string label = "idx");
    static PublicCol first_row(std::vector<uint32_t> full_shape,
                               std::vector<uint32_t> kept_axes = {},
                               std::string label = "is_first");
    static PublicCol eq_point(std::vector<uint32_t> full_shape,
                              std::vector<ExtField> target_pt,
                              std::vector<uint32_t> kept_axes = {},
                              std::string label = "eq_pt");
    static PublicCol lut_u16();
    static PublicCol lut_fn_val();
    static PublicCol lut_norm_dim();
    static PublicCol lut_norm_scale();
    static PublicCol explicit_fp(std::string label,
                                 std::vector<uint32_t> full_shape,
                                 std::vector<Fp> data,
                                 std::vector<uint32_t> kept_axes = {});

    bool is_base_field() const noexcept {
        return kind != PublicColKind::UNINITIALIZED &&
               kind != PublicColKind::CONST_EXT &&
               kind != PublicColKind::EQ_POINT;
    }
    uint64_t sub_size() const;
    uint64_t bit_dep_mask() const;
    ExtField eval_at_point(std::span<const ExtField> full_pt) const;
    std::vector<Fp> materialize_sub_fp() const;
    std::vector<ExtField> materialize_sub_ext() const;
    void absorb_into(Transcript& tr, std::string_view prefix) const;
};

// ============================================================================
// Delayed-Extension Gruen ZeroCheck (Degree <= 3, Lazy Broadcast, h(1) Omitted)
// ============================================================================

enum class ZeroCheckMode : uint8_t {
    // Pointwise F(x) == 0 for all x in {0,1}^l (squeezes tau, runs Gruen equality Sum-Check).
    POINTWISE = 0,
    // Pure sum_{x in {0,1}^l} F(x) == start_form (runs plain Sum-Check with h(1) = cur - h(0) omitted).
    SUM = 1,
    // Caller-supplied equality point: sum_x eq(tau_given, x) * F(x) == start_form (Gruen equality Sum-Check).
    EQ_EVAL = 2,
};

enum class GpuPolyOp : uint8_t {
    LOAD_PRIV = 0,     // push priv[arg]
    LOAD_PUB = 1,      // push pub[arg]
    CONST_EXT = 2,     // push imm (ExtField)
    CONST_FP = 3,      // push ExtField(imm.c0)
    ADD = 4,           // pop b, pop a -> push a + b
    SUB = 5,           // pop b, pop a -> push a - b
    MUL = 6,           // pop b, pop a -> push a * b
    NEG = 7,           // pop a -> push -a
    DUP = 8,           // peek a -> push a
    SWAP = 9,          // pop b, pop a -> push b, push a
    SQUARE = 10,       // pop a -> push a * a
    ONE_MINUS = 11,    // pop a -> push 1 - a
    SCALE_FP = 12,     // pop a -> push a * imm.c0 (fast Fp scalar multiply)
    ADD_FP = 13,       // pop a -> push a + ExtField(imm.c0)
    HORNER_STEP = 14,  // pop rel, pop acc -> push acc * imm + rel
    STORE_TMP = 15,    // pop a -> tmp[arg] = a  (arg in 0..3)
    LOAD_TMP = 16,     // push tmp[arg]          (arg in 0..3)
};

struct GpuPolyInst {
    GpuPolyOp op = GpuPolyOp::ADD;
    uint32_t arg = 0U;
    ExtField imm = ExtField::zero();

    static GpuPolyInst load_priv(uint32_t idx) noexcept { return {GpuPolyOp::LOAD_PRIV, idx, ExtField::zero()}; }
    static GpuPolyInst load_pub(uint32_t idx) noexcept { return {GpuPolyOp::LOAD_PUB, idx, ExtField::zero()}; }
    static GpuPolyInst const_ext(ExtField v) noexcept { return {GpuPolyOp::CONST_EXT, 0U, v}; }
    static GpuPolyInst const_fp(Fp v) noexcept { return {GpuPolyOp::CONST_FP, 0U, ExtField(v)}; }
    static GpuPolyInst add() noexcept { return {GpuPolyOp::ADD, 0U, ExtField::zero()}; }
    static GpuPolyInst sub() noexcept { return {GpuPolyOp::SUB, 0U, ExtField::zero()}; }
    static GpuPolyInst mul() noexcept { return {GpuPolyOp::MUL, 0U, ExtField::zero()}; }
    static GpuPolyInst neg() noexcept { return {GpuPolyOp::NEG, 0U, ExtField::zero()}; }
    static GpuPolyInst dup() noexcept { return {GpuPolyOp::DUP, 0U, ExtField::zero()}; }
    static GpuPolyInst swap() noexcept { return {GpuPolyOp::SWAP, 0U, ExtField::zero()}; }
    static GpuPolyInst square() noexcept { return {GpuPolyOp::SQUARE, 0U, ExtField::zero()}; }
    static GpuPolyInst one_minus() noexcept { return {GpuPolyOp::ONE_MINUS, 0U, ExtField::zero()}; }
    static GpuPolyInst scale_fp(Fp s) noexcept { return {GpuPolyOp::SCALE_FP, 0U, ExtField(s)}; }
    static GpuPolyInst add_fp(Fp c) noexcept { return {GpuPolyOp::ADD_FP, 0U, ExtField(c)}; }
    static GpuPolyInst horner_step(ExtField eta) noexcept { return {GpuPolyOp::HORNER_STEP, 0U, eta}; }
    static GpuPolyInst store_tmp(uint32_t slot) noexcept { return {GpuPolyOp::STORE_TMP, slot, ExtField::zero()}; }
    static GpuPolyInst load_tmp(uint32_t slot) noexcept { return {GpuPolyOp::LOAD_TMP, slot, ExtField::zero()}; }
};

// Fluent builder for compact GPU RPN ZeroCheck programs (stack depth <= 8, tmp slots <= 4).
class GpuPolyBuilder {
public:
    GpuPolyBuilder& load_priv(uint32_t idx) { prog_.push_back(GpuPolyInst::load_priv(idx)); return *this; }
    GpuPolyBuilder& load_pub(uint32_t idx) { prog_.push_back(GpuPolyInst::load_pub(idx)); return *this; }
    GpuPolyBuilder& const_ext(ExtField v) { prog_.push_back(GpuPolyInst::const_ext(v)); return *this; }
    GpuPolyBuilder& const_fp(Fp v) { prog_.push_back(GpuPolyInst::const_fp(v)); return *this; }
    GpuPolyBuilder& add() { prog_.push_back(GpuPolyInst::add()); return *this; }
    GpuPolyBuilder& sub() { prog_.push_back(GpuPolyInst::sub()); return *this; }
    GpuPolyBuilder& mul() { prog_.push_back(GpuPolyInst::mul()); return *this; }
    GpuPolyBuilder& neg() { prog_.push_back(GpuPolyInst::neg()); return *this; }
    GpuPolyBuilder& dup() { prog_.push_back(GpuPolyInst::dup()); return *this; }
    GpuPolyBuilder& swap() { prog_.push_back(GpuPolyInst::swap()); return *this; }
    GpuPolyBuilder& square() { prog_.push_back(GpuPolyInst::square()); return *this; }
    GpuPolyBuilder& one_minus() { prog_.push_back(GpuPolyInst::one_minus()); return *this; }
    GpuPolyBuilder& scale_fp(Fp s) { prog_.push_back(GpuPolyInst::scale_fp(s)); return *this; }
    GpuPolyBuilder& add_fp(Fp c) { prog_.push_back(GpuPolyInst::add_fp(c)); return *this; }
    GpuPolyBuilder& horner_step(ExtField eta) { prog_.push_back(GpuPolyInst::horner_step(eta)); return *this; }
    GpuPolyBuilder& store_tmp(uint32_t slot) { prog_.push_back(GpuPolyInst::store_tmp(slot)); return *this; }
    GpuPolyBuilder& load_tmp(uint32_t slot) { prog_.push_back(GpuPolyInst::load_tmp(slot)); return *this; }
    std::vector<GpuPolyInst> build() && { return std::move(prog_); }
    const std::vector<GpuPolyInst>& prog() const noexcept { return prog_; }

private:
    std::vector<GpuPolyInst> prog_;
};

// Validate stack/index bounds of a GpuPolyInst program and evaluate on host for parity checks.
bool validate_gpu_poly_prog(std::span<const GpuPolyInst> prog,
                            size_t n_priv,
                            size_t n_pub,
                            uint32_t* max_stack_out = nullptr) noexcept;
ExtField eval_gpu_poly_prog_ext(std::span<const GpuPolyInst> prog,
                                const ExtField* priv,
                                const ExtField* pub);

struct PointwisePolyCallback {
    uint32_t degree = 1;       // Per-variable degree of F (1, 2, or 3)
    uint32_t priv_degree = 1;  // Total degree of F in private columns (0, 1, 2, or 3) for PSC Y

    // Optional fast pure-Fp evaluator (used in delayed-extension round 0 when all cols are Fp).
    std::function<Fp(const Fp* priv, const Fp* pub)> eval_fp;
    // Optional mixed Fp-input -> ExtField-output evaluator (e.g., eta-batched base-field gadgets!).
    std::function<ExtField(const Fp* priv, const Fp* pub)> eval_fp_to_ext;
    // General ExtField evaluator (used in folded ExtField rounds, PSC Y, and Verifier endpoint check).
    std::function<ExtField(const ExtField* priv, const ExtField* pub)> eval_ext;
    // Optional compact RPN bytecode enabling GPU-resident Gruen ZeroCheck execution (default empty).
    std::vector<GpuPolyInst> gpu_prog;
};

struct ZeroCheckProof {
    ZeroCheckMode mode = ZeroCheckMode::POINTWISE;
    uint32_t num_vars = 0;
    uint32_t degree = 1;
    uint32_t priv_degree = 1;
    uint32_t num_end_values = 0;

    ExtField hs = ExtField::zero();        // Hiding polynomial sum
    std::vector<ExtField> round_scalars;   // num_vars * degree scalars
                                           //   SUM mode: (h(0), h(2), [h(3)]) with h(1) = cur - h(0) omitted
                                           //   POINTWISE/EQ_EVAL: (g_1, ..., g_d) with g_0 omitted
    std::vector<ExtField> y_coeffs;        // priv_degree scalars (q_1 .. q_{d_Y}) for PSC Y
    std::vector<ExtField> end_values;      // num_end_values masked scalars v_hat_a = v_a + beta * mask[slot_a]

    static size_t exact_wire_bytes(uint32_t num_vars,
                                   uint32_t degree,
                                   uint32_t priv_degree,
                                   uint32_t num_end_values) noexcept {
        return 24ULL * (1ULL + static_cast<size_t>(num_vars) * static_cast<size_t>(degree) +
                        static_cast<size_t>(priv_degree) + static_cast<size_t>(num_end_values));
    }

    void serialize(BinaryWriter& w) const;
    static ZeroCheckProof deserialize(BinaryReader& r,
                                      ZeroCheckMode mode,
                                      uint32_t num_vars,
                                      uint32_t degree,
                                      uint32_t priv_degree,
                                      uint32_t num_end_values);
};

struct ZeroCheckOutput {
    std::vector<ExtField> endpoint;          // num_vars challenges gamma_0 .. gamma_{l-1}
    std::vector<HiddenScalarRef> end_refs;   // Masked end scalar refs (useful for virtual GKR layers)
};

// Prover-side input for a virtual (non-PCS) column (e.g. internal LogUp-GKR layer or base-field slice).
// Set `data` for ExtField virtual columns, or leave `data` empty and set `fp_data` for base-field virtual columns!
struct VirtualExtColData {
    std::span<const ExtField> data{};  // Length = sub-domain size matching PcsColRef::kept_axes
    std::span<const Fp> fp_data{};     // Optional base-field virtual data (zero host ExtField lift!)
};

// Prove arbitrary degree-<= 3 relation via Delayed-Extension Gruen ZeroCheck + ZK PSC Y blinding.
// For PCS-backed private columns, automatically appends leaf evaluation claims into `pcs`.
// For virtual private columns (`is_virtual == true`), passes their data in `virtual_cols` (same order
// as virtual entries in `priv_cols`) and returns their HiddenScalarRef handles in `ZeroCheckOutput`.
std::pair<ZeroCheckProof, ZeroCheckOutput> prove_gruen_zerocheck(
    std::string_view stmt_id,
    ZeroCheckMode mode,
    std::span<const uint32_t> full_shape,
    std::span<const PcsColRef> priv_cols,
    std::span<const PublicCol> pub_cols,
    const PointwisePolyCallback& poly,
    ProverPcsSession& pcs,
    Transcript& tr,
    const LinearForm* start_form_opt = nullptr,
    std::span<const ExtField> tau_given = {},
    std::span<const VirtualExtColData> virtual_cols = {});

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
    const LinearForm* start_form_opt = nullptr,
    std::span<const ExtField> tau_given = {});

// ============================================================================
// ZK-Masked LogUp-GKR + LogUp* Batched Small-Table Lookups (Zero Phase-2 NTTs!)
// ============================================================================

class LogUpPoleAbortError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

struct LookupAffineCol {
    bool is_public = false;
    PcsColRef priv_col{};
    PublicCol pub_col{};
    Fp scale = Fp::one();
    Fp shift = Fp::zero();

    static LookupAffineCol from_priv(PcsColRef col, Fp scale = Fp::one(), Fp shift = Fp::zero());
    static LookupAffineCol from_pub(PublicCol col, Fp scale = Fp::one(), Fp shift = Fp::zero());
    void absorb_into(Transcript& tr, std::string_view prefix) const;
};

// Specification of one query segment for ZK-Masked LogUp-GKR.
// Note: prove_logup_gkr / verify_logup_gkr verifies the weighted rational identity
//   sum_i mu_i / (gamma - Q*_i) == sum_t m_t / (gamma - T*_t).
// It does NOT internally constrain private query weights `mu_priv` to {0, 1}.
// Callers proving set membership with private `mu_priv` (`mu_is_public == false`)
// must constrain `mu_priv * (1 - mu_priv) == 0` via ZeroCheck (as Setup and
// Online already do).
struct LogUpQuerySpec {
    std::string label;
    std::vector<uint32_t> full_shape;
    std::vector<LookupAffineCol> cols;  // Tuple of d_col >= 1 columns
    bool mu_is_public = true;
    PublicCol mu_pub{};                 // Used when mu_is_public == true (must be explicitly initialized)
    PcsColRef mu_priv{};                // Used when mu_is_public == false (e.g. private 0/1 mask)

    uint64_t num_rows() const;
    uint32_t log2_rows() const;
    void absorb_into(Transcript& tr, std::string_view prefix) const;
};

struct LogUpTableSpec {
    std::string label;
    std::vector<uint32_t> full_shape;
    std::vector<LookupAffineCol> cols;  // d_col columns matching queries
    bool mult_is_public = false;
    PcsColRef mult_priv{};              // Committed multiplicity column m[0..L_T-1]
    PublicCol mult_pub{};               // Optional exact public multiplicities

    uint64_t num_rows() const;
    uint32_t log2_rows() const;
    void absorb_into(Transcript& tr, std::string_view prefix) const;
};

struct GkrTreeProof {
    uint32_t log2_size = 0;
    std::vector<ZeroCheckProof> layer_proofs;  // log2_size layers (k = 0 .. log2_size - 1)

    static size_t exact_wire_bytes(uint32_t log2_size) noexcept;
    void serialize(BinaryWriter& w) const;
    static GkrTreeProof deserialize(BinaryReader& r, uint32_t log2_size);
};

struct LogUpGkrProof {
    // K - 1 zero-variable degree-2 PSC Y fraction-addition gates combining K query roots
    std::vector<ZeroCheckProof> root_merge_gates;
    // 1 zero-variable degree-2 PSC Y gate verifying A_Q * B_T + A_T * B_Q == 0
    ZeroCheckProof root_zero_gate;
    // Pre-beta-pinned degree-3 ZK nonzero gate proving B_Q != 0 AND B_T != 0:
    //   z_nz = B_Q * B_T * mask[s_rm] != 0 (24B blinded scalar, absorbed pre-gate)
    //   root_nonzero_gate: v[0] * v[1] * v[2] - z_nz == 0 (ell=0, d=3, d_Y=3, n_end=3)
    //   with ALL THREE inputs pinned pre-beta: v[0]=B_Q, v[1]=B_T, v[2]=mask[s_rm].
    ExtField z_nz = ExtField::zero();
    ZeroCheckProof root_nonzero_gate;
    // K query binary fraction-addition GKR trees + 1 target table GKR tree
    std::vector<GkrTreeProof> query_trees;
    GkrTreeProof table_tree;

    static size_t exact_wire_bytes(std::span<const uint32_t> query_log2_sizes,
                                   uint32_t table_log2_size) noexcept;
    void serialize(BinaryWriter& w) const;
    static LogUpGkrProof deserialize(BinaryReader& r,
                                     std::span<const uint32_t> query_log2_sizes,
                                     uint32_t table_log2_size);
};

// Compute exact T_u16 multiplicity vector (length 65,536) across batched query value slices.
// Throws std::invalid_argument if any active value >= 65536.
std::vector<Fp> compute_u16_multiplicities(std::span<const std::span<const Fp>> query_values,
                                           std::span<const std::span<const Fp>> query_masks = {});

// Prove batched multi-segment lookup via ZK-Masked LogUp-GKR (zero reciprocal table commitments!).
// Explicitly guards against gamma == Q*_i or gamma == T*_j poles (throws LogUpPoleAbortError).
LogUpGkrProof prove_logup_gkr(std::string_view stmt_id,
                              std::span<const LogUpQuerySpec> queries,
                              const LogUpTableSpec& table,
                              ProverPcsSession& pcs,
                              Transcript& tr);

void verify_logup_gkr(std::string_view stmt_id,
                      std::span<const LogUpQuerySpec> queries,
                      const LogUpTableSpec& table,
                      const LogUpGkrProof& proof,
                      VerifierPcsSession& pcs,
                      Transcript& tr);

// ============================================================================
// Single-Pass 1-Axis & 2-Axis AuthFold and ZK_SumBridge
// ============================================================================

// Compute exact multilinear projection along 1 or more axes:
//   folded[kept] = sum_{fold} eq(alpha_fold, fold) * src[kept, fold].
std::vector<ExtField> compute_auth_fold_fp(std::span<const Fp> src_data,
                                           std::span<const uint32_t> full_shape,
                                           std::span<const uint32_t> fold_axes,
                                           std::span<const ExtField> alpha_fold);

std::vector<ExtField> compute_auth_fold_ext(std::span<const ExtField> src_data,
                                            std::span<const uint32_t> full_shape,
                                            std::span<const uint32_t> fold_axes,
                                            std::span<const ExtField> alpha_fold);

// Single-pass 1/2-axis AuthFold (0 bytes on wire, 0 Sum-Check rounds!):
// Requires `folded_ref` to be ALREADY committed & absorbed BEFORE calling!
// Squeezes tau_kept, interleaves (tau_kept, alpha_fold) -> p_full, and records linear claim:
//   eval(folded_ref, tau_kept) - eval(src_ref, p_full) == 0  in BAT-sigma.
void prove_auth_fold(std::string_view stmt_id,
                     const PcsColRef& src_ref,
                     const PcsColRef& folded_ref,
                     std::span<const uint32_t> full_shape,
                     std::span<const uint32_t> fold_axes,
                     std::span<const ExtField> alpha_fold,
                     ProverPcsSession& pcs,
                     Transcript& tr);

void verify_auth_fold(std::string_view stmt_id,
                      const PcsColRef& src_ref,
                      const PcsColRef& folded_ref,
                      std::span<const uint32_t> full_shape,
                      std::span<const uint32_t> fold_axes,
                      std::span<const ExtField> alpha_fold,
                      VerifierPcsSession& pcs,
                      Transcript& tr);

// ZK_SumBridge: proves sum_{x in L_1} F_1(x) == sum_{y in L_2} F_2(y) without revealing the common sum!
struct SumBridgeProof {
    ExtField s_bridge_shown = ExtField::zero();  // 24B masked scalar S_br + mask[slot]
    ZeroCheckProof lhs_proof;
    ZeroCheckProof rhs_proof;

    void serialize(BinaryWriter& w) const;
    static SumBridgeProof deserialize(BinaryReader& r,
                                      uint32_t lhs_num_vars,
                                      uint32_t lhs_deg,
                                      uint32_t lhs_priv_deg,
                                      uint32_t lhs_n_end,
                                      uint32_t rhs_num_vars,
                                      uint32_t rhs_deg,
                                      uint32_t rhs_priv_deg,
                                      uint32_t rhs_n_end);
};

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
                                Transcript& tr);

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
                       Transcript& tr);

// ============================================================================
// 6-Column Degree-3 SatRoundShift12 Gadget over T_u16
// ============================================================================

// Virtual clamped output y = y_lo + 2^16 * y_hi - 2^23 in [-2^23, 2^23 - 1].
// Slack d = d0 + 2^16 * d1 + 2^32 * d2 in [0, 2^48).
// Constraints (batched with eta into one degree-3 Gruen ZeroCheck):
//   C1: s * (1 - s) == 0
//   C2: acc + 2048 - (4096 * (y + (1 - 2*s) * d) + r) == 0
//   C3: (1 - s) * d * (2^23 - 1 - y) == 0
//   C4: s * d * (y + 2^23) == 0
// T_u16 range lookups (8 virtual queries into one batched LogUp-GKR against T_u16):
//   y_lo in u16, y_hi in u16, 256*y_hi in u16, r in u16, 16*r in u16, d0, d1, d2 in u16.
// Note: checking BOTH y_hi in u16 AND 256*y_hi in u16 (and r in u16 AND 16*r in u16)
// strictly prevents modular-inverse wrap attacks mod P!
struct SatRoundShift12Witness {
    std::vector<Fp> acc_fp;
    std::vector<Fp> y_lo;
    std::vector<Fp> y_hi;
    std::vector<Fp> r;
    std::vector<Fp> s;
    std::vector<Fp> d0;
    std::vector<Fp> d1;
    std::vector<Fp> d2;
    std::vector<int32_t> y_clamped;  // Matches sat_round_shift12(acc) identically
};

SatRoundShift12Witness generate_sat_round_shift12_witness(std::span<const int64_t> acc_signed);

struct SatRoundShift12Cols {
    PcsColRef acc;
    PcsColRef y_lo;
    PcsColRef y_hi;
    PcsColRef r;
    PcsColRef s;
    PcsColRef d0;
    PcsColRef d1;
    PcsColRef d2;

    std::array<PcsColRef, 8> as_priv_array() const {
        return {acc, y_lo, y_hi, r, s, d0, d1, d2};
    }
};

// Build degree-3 batched callback C1 + eta*C2 + eta^2*C3 + eta^3*C4 over [acc, y_lo, y_hi, r, s, d0, d1, d2].
PointwisePolyCallback make_sat_round_shift12_poly(ExtField eta);

// Emit all 8 T_u16 range lookup queries for SatRoundShift12Cols.
std::vector<LogUpQuerySpec> make_sat_round_shift12_u16_queries(const SatRoundShift12Cols& cols,
                                                               std::string_view prefix);

// Standalone prove/verify helpers for one SatRoundShift12 instance (with committed T_u16 mult col).
struct SatRoundShift12Proof {
    ZeroCheckProof zc_proof;
    LogUpGkrProof u16_proof;

    void serialize(BinaryWriter& w) const;
    static SatRoundShift12Proof deserialize(BinaryReader& r, uint32_t log2_len);
};

SatRoundShift12Proof prove_sat_round_shift12(std::string_view stmt_id,
                                             const SatRoundShift12Cols& cols,
                                             const PcsColRef& u16_mult_col,
                                             ProverPcsSession& pcs,
                                             Transcript& tr);

void verify_sat_round_shift12(std::string_view stmt_id,
                              const SatRoundShift12Cols& cols,
                              const PcsColRef& u16_mult_col,
                              const SatRoundShift12Proof& proof,
                              VerifierPcsSession& pcs,
                              Transcript& tr);

// ============================================================================
// CUDA Acceleration Entrypoints (implemented in src/cuda/iop.cu)
// ============================================================================

#if defined(ARCHZKP_CUDA_ENABLED)
namespace cuda {

// Fold a flat ExtField array of length 2*half along LSB: out[i] = in[2*i] + r * (in[2*i+1] - in[2*i]).
void cuda_fold_mle_ext(std::span<const ExtField> in_vals,
                       ExtField challenge,
                       std::span<ExtField> out_vals);

// Delayed-extension lift & fold from base-field Fp array of length 2*half to ExtField of length half.
void cuda_lift_fold_mle_fp(std::span<const Fp> in_vals,
                           ExtField challenge,
                           std::span<ExtField> out_vals);

// Compute one LogUp-GKR binary fraction-addition layer:
//   p_next[x] = p0[x]*q1[x] + p1[x]*q0[x],  q_next[x] = q0[x]*q1[x]
// where p0/p1 are halves [0..half) and [half..2*half).
void cuda_logup_gkr_reduce_layer(std::span<const ExtField> p_in,
                                 std::span<const ExtField> q_in,
                                 std::span<ExtField> p_out,
                                 std::span<ExtField> q_out);

// Compute Gruen equality Sum-Check round polynomial evals at {0, 1, 2} for a LogUp-GKR layer:
//   F(x) = (p0(x)*q1(x) + p1(x)*q0(x)) + lambda * (q0(x)*q1(x))
// weighted by eq_lo[x_lo] * eq_hi[x_hi].
void cuda_logup_gkr_round_evals(std::span<const ExtField> p0,
                                std::span<const ExtField> q0,
                                std::span<const ExtField> p1,
                                std::span<const ExtField> q1,
                                std::span<const ExtField> eq_lo,
                                std::span<const ExtField> eq_hi,
                                ExtField lambda_k,
                                std::array<ExtField, 3>& evals_out);

// OpenMP-accelerated host memcpy helper (implemented in src/cpu/iop.cpp for pinned staging).
void iop_host_parallel_memcpy(void* dst, const void* src, size_t bytes) noexcept;

// Release reusable GPU scratch arena & pinned staging held by iop.cu (call before PCS finalize).
void cuda_iop_release_scratch() noexcept;

// Query currently available VRAM including reusable IOP arena headroom.
uint64_t cuda_iop_effective_free_vram_bytes() noexcept;

// Scoped zero-copy HBM3e cache for committed JointMasterTree data_fp_ / data_ext_ buffers.
// Active ranges are automatically matched by host pointer in CudaZeroCheckSession and
// CudaLogUpGkrTree (zero H2D, zero cudaMalloc across all ZeroChecks & LogUp-GKRs!).
class ScopedGpuTreeDataCache {
public:
    ScopedGpuTreeDataCache() = default;
    ScopedGpuTreeDataCache(const ScopedGpuTreeDataCache&) = delete;
    ScopedGpuTreeDataCache& operator=(const ScopedGpuTreeDataCache&) = delete;
    ~ScopedGpuTreeDataCache();

    // Upload and register a host Fp/ExtField buffer if free VRAM >= bytes + min_headroom_bytes.
    bool try_cache_fp(std::span<const Fp> host_data, uint64_t min_headroom_bytes);
    bool try_cache_ext(std::span<const ExtField> host_data, uint64_t min_headroom_bytes);

    // Zero-copy register an already HBM3-resident JointMasterTree buffer (non-owning; 0 B PCIe, 0 B extra VRAM!).
    void register_external_fp(std::span<const Fp> host_data, const Fp* dev_ptr);
    void register_external_ext(std::span<const ExtField> host_data, const ExtField* dev_ptr);

    // Explicitly release all cached HBM3e allocations (also called automatically by destructor).
    void release() noexcept;

private:
    struct Impl;
    Impl* impl_ = nullptr;
};

// Host-side descriptor of one ZeroCheck column (Fp or ExtField) for GPU-resident ZeroCheck sessions.
struct GpuZeroCheckColInput {
    uint64_t bit_dep_mask = 0ULL;
    bool is_fp = false;
    std::span<const Fp> fp_data{};
    std::span<const ExtField> ext_data{};
    // Optional GPU-generated PublicCol::EQ_POINT (zero CPU build_eq_table, < 1 KB H2D!).
    bool is_gpu_eq_point = false;
    std::span<const ExtField> eq_target_point{};
};

// GPU-resident Gruen ZeroCheck session: keeps all private/public columns in HBM3 across rounds 0..ell-1
// with zero intermediate H2D/D2H round-trips and 0 B register spills on sm_90a!
class CudaZeroCheckSession {
public:
    static constexpr size_t kMaxPrivCols = 64;
    static constexpr size_t kMaxPubCols = 16;
    static constexpr size_t kMaxProgLen = 256;
    static constexpr uint32_t kMaxStreamRounds = 4U;

    // Query exact VRAM bytes required to host this session on GPU (including 256 MiB headroom).
    static uint64_t estimate_vram_bytes(uint32_t ell,
                                        std::span<const GpuZeroCheckColInput> priv_cols,
                                        std::span<const GpuZeroCheckColInput> pub_cols,
                                        uint32_t stream_rounds = 0U) noexcept;

    // Auto-select smallest stream_rounds in [0 .. kMaxStreamRounds] fitting in avail_vram_bytes
    // (returns UINT32_MAX if even kMaxStreamRounds exceeds avail_vram_bytes).
    static uint32_t select_stream_rounds(uint32_t ell,
                                         std::span<const GpuZeroCheckColInput> priv_cols,
                                         std::span<const GpuZeroCheckColInput> pub_cols,
                                         uint64_t avail_vram_bytes) noexcept;

    CudaZeroCheckSession(uint32_t ell,
                         uint32_t degree,
                         bool is_eq_mode,
                         std::span<const GpuZeroCheckColInput> priv_cols,
                         std::span<const GpuZeroCheckColInput> pub_cols,
                         std::span<const GpuPolyInst> prog,
                         std::span<const ExtField> tau = {},
                         uint32_t stream_rounds = 0U);
    CudaZeroCheckSession(const CudaZeroCheckSession&) = delete;
    CudaZeroCheckSession& operator=(const CudaZeroCheckSession&) = delete;
    ~CudaZeroCheckSession();

    uint32_t stream_rounds() const noexcept;

    // Evaluate round r (r in [0..ell-1]) sums f_ev[0..degree] on GPU.
    // For eq_mode, pass eq_lo & eq_hi (empty spans for SUM mode).
    void eval_round(uint32_t r,
                    std::span<const ExtField> eq_lo,
                    std::span<const ExtField> eq_hi,
                    std::array<ExtField, 4>& evals_out);

    // Evaluate round r generating Gruen split eq_lo / eq_hi directly on GPU from constructor `tau`.
    void eval_round_gpu_eq(uint32_t r, std::array<ExtField, 4>& evals_out);

    // Fold all active columns on GPU along round r's challenge gamma_r (lifting Fp -> ExtField on round 0).
    void fold_round(uint32_t r, ExtField gamma_r);

    // Download remaining active columns into host ExtField vectors for fast CPU tail rounds (rem <= 10).
    void download_state(std::vector<std::vector<ExtField>>& priv_ext_out,
                        std::vector<std::vector<ExtField>>& pub_ext_out);

    // Download the final length-1 scalar endpoint values after all ell rounds complete.
    void fetch_endpoints(std::span<ExtField> priv_end_out,
                         std::span<ExtField> pub_end_out);

private:
    struct Impl;
    Impl* impl_ = nullptr;
};

// Host-side descriptor of one affine lookup column for GPU LogUp-GKR leaf materialization.
struct GpuLogUpColSource {
    bool is_fp = true;
    uint64_t bit_dep_mask = 0ULL;
    Fp scale = Fp::one();
    Fp shift = Fp::zero();
    std::span<const Fp> fp_data{};
    std::span<const ExtField> ext_data{};
};

// Host-side descriptor of one LogUp query or table segment (zero host ExtField leaf allocation!).
struct GpuLogUpSegmentSource {
    uint64_t num_rows = 0ULL;
    bool negate_p = false;       // true for table (-mult), false for query (+mu)
    bool p_is_const_one = false; // true when mu is public constant 1 (unlocks unit-numerator leaf gate!)
    GpuLogUpColSource p_col{};   // ignored if p_is_const_one
    std::vector<GpuLogUpColSource> val_cols;
    std::span<const ExtField> alphas{};
    ExtField gamma = ExtField::zero();
};

// Pass-1 streaming GPU root reduction directly from raw source columns (0 host ExtField leaf RAM!).
// Sets pole_hit_out = true if any denominator (gamma - val_i) == 0.
std::pair<ExtField, ExtField> cuda_logup_gkr_reduce_root_from_source(const GpuLogUpSegmentSource& src,
                                                                     bool& pole_hit_out);

// Persistent-HBM3 GPU LogUp-GKR engine with dynamic FlashProve-style `rebuilt in [0 .. 4]`:
//   rebuilt = 0: stores layers 0..ell-1 in HBM3 (48*N slab), recomputes layer ell on the fly.
//   rebuilt = r: stores layers 0..ell-1-r in HBM3 ((48*N)>>r slab), recomputes bottom (r+1) layers on GPU
//   with multi-round Phase-B strip streaming so peak VRAM scales down to (48*N)>>r with 0 host ExtField RAM!
class CudaLogUpGkrTree {
public:
    static constexpr uint32_t kMaxRebuilt = 4U;

    // Estimate peak HBM3 VRAM bytes required for a tree of size 2^ell at `rebuilt` (including 768 MiB headroom).
    static uint64_t estimate_vram_bytes(uint32_t ell,
                                        bool is_unit_p = false,
                                        uint32_t rebuilt = 0U) noexcept;

    // Auto-select smallest rebuilt in [0 .. kMaxRebuilt] fitting in avail_vram_bytes
    // (returns UINT32_MAX if even kMaxRebuilt exceeds avail_vram_bytes).
    static uint32_t select_rebuilt(uint32_t ell,
                                   bool is_unit_p,
                                   uint64_t avail_vram_bytes) noexcept;

    // Build layers 0..(ell-1-rebuilt) directly on GPU from raw source columns.
    // Throws LogUpPoleAbortError if any denominator pole is detected.
    CudaLogUpGkrTree(const GpuLogUpSegmentSource& src,
                     std::string_view stmt_id,
                     uint32_t rebuilt = 0U);
    CudaLogUpGkrTree(const CudaLogUpGkrTree&) = delete;
    CudaLogUpGkrTree& operator=(const CudaLogUpGkrTree&) = delete;
    ~CudaLogUpGkrTree();

    uint32_t ell() const noexcept;
    uint32_t rebuilt() const noexcept;
    uint32_t slab_max_layer() const noexcept;
    uint32_t active_stream_rounds() const noexcept;

    // Read root fraction (A_root, B_root) directly from HBM3 layer 0 (eliminates redundant Pass-1 rebuild!).
    std::pair<ExtField, ExtField> root_values() const;

    // Download a small layer `layer_idx` (e.g. <= 2^12) to host vectors for small-k CPU path.
    void copy_layer_to_host(uint32_t layer_idx,
                            std::vector<ExtField>& p_out,
                            std::vector<ExtField>& q_out) const;

    // Begin proving layer k (k in [1 .. ell - 1]):
    //   - For k < ell - 1: binds layer k+1 already resident in GPU HBM3 (zero H2D!).
    //   - For k == ell - 1: frees upper slab and streams bottom layer from `src` on round 0!
    void begin_layer(uint32_t k);

    // Begin proving layer k and upload `r_cur` (length k) for zero-H2D GPU split-eq generation.
    void begin_layer_with_tau(uint32_t k, std::span<const ExtField> r_cur);

    // Evaluate round r (r in [0 .. k - 1]) of active layer k on GPU.
    void eval_layer_round(uint32_t r,
                          std::span<const ExtField> eq_lo,
                          std::span<const ExtField> eq_hi,
                          ExtField lambda_k,
                          std::array<ExtField, 3>& evals_out);

    // Evaluate round r generating split eq_lo / eq_hi directly on GPU from `begin_layer_with_tau`.
    void eval_layer_round_gpu_eq(uint32_t r,
                                 ExtField lambda_k,
                                 std::array<ExtField, 3>& evals_out);

    // Fold active layer k along round r's challenge gamma_r in HBM3 (zero D2H!).
    void fold_layer_round(uint32_t r, ExtField gamma_r);

    // Download current active layer buffers (len = cur_len) to host for fast CPU tail rounds.
    void download_active_layer(std::vector<ExtField>& p0_out,
                               std::vector<ExtField>& q0_out,
                               std::vector<ExtField>& p1_out,
                               std::vector<ExtField>& q1_out);

    // Download the 4 final scalars {p0[0], q0[0], p1[0], q1[0]} after all k rounds complete.
    std::array<ExtField, 4> finish_layer();

private:
    struct Impl;
    Impl* impl_ = nullptr;
};

// Standalone per-layer GPU-resident prover helper (used when full tree exceeds VRAM, but single layer fits!).
class CudaLogUpGkrLayerSession {
public:
    CudaLogUpGkrLayerSession(std::span<const ExtField> p0,
                             std::span<const ExtField> q0,
                             std::span<const ExtField> p1,
                             std::span<const ExtField> q1);
    CudaLogUpGkrLayerSession(const CudaLogUpGkrLayerSession&) = delete;
    CudaLogUpGkrLayerSession& operator=(const CudaLogUpGkrLayerSession&) = delete;
    ~CudaLogUpGkrLayerSession();

    void eval_round(std::span<const ExtField> eq_lo,
                    std::span<const ExtField> eq_hi,
                    ExtField lambda_k,
                    std::array<ExtField, 3>& evals_out);
    void fold_round(ExtField gamma_r);
    std::array<ExtField, 4> fetch_endpoints();

private:
    struct Impl;
    Impl* impl_ = nullptr;
};

}  // namespace cuda
#endif

}  // namespace archzkp
