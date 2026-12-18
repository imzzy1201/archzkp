#include "archzkp/protocol/protocol.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#if defined(_WIN32)
#include <cwctype>
#endif

#if defined(ARCHZKP_CUDA_ENABLED)
#include <cuda_runtime.h>
#endif

namespace {

void print_usage(const char* prog) {
    std::cerr
        << "Usage: " << prog << " --model <file.azkp_model> --tokenizer <file.azkp_tok>\n"
        << "       --replica-cm <replica.azkp_cm> --replica-vault <replica_vault_dir>\n"
        << "       --out-proof <infer.azkp_infer|batch.azkp_batch> [mode options]\n"
        << "  single-request mode (AZKPIN03):\n"
        << "    --prompt-ids <id0,id1,...> [--response-ids <id0,id1,...>]\n"
        << "    [--max-new-tokens <N>] [--nonce-hex <64-hex>] [--out-response <resp.txt>]\n"
        << "  batch mode (AZKPBT03):\n"
        << "    --batch-manifest <manifest.tsv>  (lines: <prompt_csv> <response_csv|AUTO|-> <max_new_tokens> <nonce_64hex>)\n"
        << "    OR --batch-repeat <B> --prompt-ids <id0,id1,...> [--response-ids <id0,id1,...>]\n"
        << "       [--max-new-tokens <N>] [--nonce-hex <base-64-hex>]\n"
        << "    [--out-response <resps.txt>] [--out-manifest <resolved_manifest.tsv>]\n"
        << "  common flags:\n"
        << "    [--regime ca|d3|johnson] [--pow-bits <N>] [--fast-test] [--verify]\n"
        << "    [--cpu-only] [--gpu-arena|--no-gpu-arena] [--seed-hex <64-hex>] [--session-seed-hex <64-hex>]\n";
}

struct GpuArenaScope {
    bool prev = archzkp::is_prover_gpu_arena_enabled();

    explicit GpuArenaScope(bool requested) noexcept {
        archzkp::set_prover_gpu_arena_enabled(requested);
    }

    ~GpuArenaScope() {
        archzkp::release_prover_gpu_arena();
        archzkp::set_prover_gpu_arena_enabled(prev);
    }
};

struct BatchManifestRow {
    std::vector<uint32_t> prompt;
    std::vector<uint32_t> response;
    bool auto_response = false;
    uint32_t max_new_tokens = 0U;
    archzkp::Digest256 client_nonce{};
};

archzkp::Digest256 derive_batch_repeat_nonce(const archzkp::Digest256& base_nonce, uint32_t idx) {
    archzkp::Blake3State st;
    st.init();
    constexpr char kTag[] = "AZKP_CLI_BATCH_REPEAT_NONCE_V3";
    st.update(std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(kTag), sizeof(kTag) - 1U));
    st.update(base_nonce);
    st.update_u32_le(idx);
    return st.finalize_256();
}

uint64_t parse_u64_strict(const std::string& s, const char* flag) {
    if (s.empty()) {
        throw std::invalid_argument(std::string("Invalid unsigned integer for ") + flag + ": " + s);
    }
    for (char c : s) {
        if (c < '0' || c > '9') {
            throw std::invalid_argument(std::string("Invalid unsigned integer for ") + flag + ": " + s);
        }
    }
    size_t pos = 0;
    const unsigned long long val = std::stoull(s, &pos, 10);
    if (pos != s.size()) {
        throw std::invalid_argument(std::string("Trailing characters in integer for ") + flag + ": " + s);
    }
    return static_cast<uint64_t>(val);
}

std::vector<uint32_t> parse_id_list(const std::string& csv, const char* flag) {
    if (csv.empty() || csv.front() == ',' || csv.back() == ',') {
        throw std::invalid_argument(std::string("Malformed token ID list for ") + flag + ": " + csv);
    }
    std::vector<uint32_t> out;
    std::stringstream ss(csv);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        if (tok.empty()) {
            throw std::invalid_argument(std::string("Empty element in token ID list for ") + flag + ": " + csv);
        }
        const uint64_t v = parse_u64_strict(tok, flag);
        if (v > 0xFFFFFFFFULL) {
            throw std::invalid_argument(std::string("Token ID exceeds uint32_t in ") + flag);
        }
        out.push_back(static_cast<uint32_t>(v));
    }
    if (out.empty()) {
        throw std::invalid_argument(std::string("Empty token ID list for ") + flag);
    }
    return out;
}

std::string format_id_list(const std::vector<uint32_t>& ids) {
    std::ostringstream oss;
    for (size_t i = 0; i < ids.size(); ++i) {
        if (i > 0) oss << ',';
        oss << ids[i];
    }
    return oss.str();
}

std::vector<BatchManifestRow> parse_batch_manifest(const std::string& path) {
    std::error_code ec;
    if (!std::filesystem::exists(path, ec) || ec) {
        throw std::invalid_argument("Batch manifest does not exist: " + path);
    }
    if (std::filesystem::is_directory(path, ec) && !ec) {
        throw std::invalid_argument("Batch manifest path is a directory: " + path);
    }
    std::ifstream ifs(path);
    if (!ifs) {
        throw std::runtime_error("Failed to open --batch-manifest: " + path);
    }

    std::vector<BatchManifestRow> rows;
    std::string raw_line;
    size_t line_no = 0;
    while (std::getline(ifs, raw_line)) {
        ++line_no;
        if (!raw_line.empty() && raw_line.back() == '\r') {
            raw_line.pop_back();
        }
        const size_t first = raw_line.find_first_not_of(" \t\v\f");
        if (first == std::string::npos || raw_line[first] == '#') {
            continue;
        }
        std::istringstream iss(raw_line.substr(first));
        std::vector<std::string> fields;
        std::string tok;
        while (iss >> tok) {
            fields.push_back(std::move(tok));
        }
        if (fields.size() != 4U) {
            throw std::invalid_argument(
                "Malformed --batch-manifest line " + std::to_string(line_no) +
                ": expected 4 fields (<prompt_csv> <response_csv|AUTO|-> <max_new_tokens> <nonce_64hex>), got " +
                std::to_string(fields.size()));
        }
        if (rows.size() >= archzkp::MAX_BATCH_INFER_SIZE) {
            throw std::invalid_argument(
                "Batch manifest exceeds MAX_BATCH_INFER_SIZE (" +
                std::to_string(archzkp::MAX_BATCH_INFER_SIZE) + ")");
        }

        BatchManifestRow row;
        row.prompt = parse_id_list(fields[0], "--batch-manifest prompt_csv");
        if (fields[1] == "AUTO" || fields[1] == "auto" || fields[1] == "-") {
            row.auto_response = true;
        } else {
            row.response = parse_id_list(fields[1], "--batch-manifest response_csv");
        }
        const uint64_t mnt = parse_u64_strict(fields[2], "--batch-manifest max_new_tokens");
        if (mnt == 0ULL || mnt > 0xFFFFFFFFULL) {
            throw std::invalid_argument(
                "Invalid max_new_tokens on --batch-manifest line " + std::to_string(line_no) +
                " (must be in [1, 2^32-1])");
        }
        row.max_new_tokens = static_cast<uint32_t>(mnt);
        row.client_nonce = archzkp::hex_to_digest256(fields[3]);
        rows.push_back(std::move(row));
    }

    if (rows.empty()) {
        throw std::invalid_argument("Batch manifest contains no request lines: " + path);
    }
    return rows;
}

std::filesystem::path normalize_cli_path(const std::string& raw) {
    std::error_code ec;
    const std::filesystem::path p(raw);
    std::filesystem::path abs_p = std::filesystem::absolute(p, ec);
    if (ec) {
        ec.clear();
        abs_p = p;
    }
    std::filesystem::path norm = std::filesystem::weakly_canonical(abs_p, ec);
    if (ec) {
        norm = abs_p.lexically_normal();
    }
    if (!norm.has_filename() && norm != norm.root_path()) {
        norm = norm.parent_path();
    }
    return norm;
}

bool cli_paths_equal_lex(const std::filesystem::path& a, const std::filesystem::path& b) {
    if (a == b) return true;
#if defined(_WIN32)
    const std::wstring wa = a.wstring();
    const std::wstring wb = b.wstring();
    if (wa.size() != wb.size()) return false;
    for (size_t i = 0; i < wa.size(); ++i) {
        if (std::towlower(static_cast<wint_t>(wa[i])) != std::towlower(static_cast<wint_t>(wb[i]))) {
            return false;
        }
    }
    return true;
#else
    return false;
#endif
}

bool cli_paths_alias(const std::filesystem::path& a_norm, const std::filesystem::path& b_norm) {
    if (cli_paths_equal_lex(a_norm, b_norm)) {
        return true;
    }
    std::error_code ec1, ec2, ec3;
    if (std::filesystem::exists(a_norm, ec1) && !ec1 && std::filesystem::exists(b_norm, ec2) && !ec2) {
        if (std::filesystem::equivalent(a_norm, b_norm, ec3) && !ec3) {
            return true;
        }
    }
    return false;
}

bool cli_path_in_or_equal_dir(const std::filesystem::path& file_norm, const std::filesystem::path& dir_norm) {
    std::filesystem::path cur = file_norm;
    while (true) {
        if (cli_paths_alias(cur, dir_norm)) {
            return true;
        }
        const std::filesystem::path parent = cur.parent_path();
        if (parent == cur || parent.empty()) {
            break;
        }
        cur = parent;
    }
    return false;
}

void validate_cli_io_paths(const std::vector<std::pair<const char*, std::string>>& inputs,
                           const std::vector<std::pair<const char*, std::string>>& outputs,
                           const std::vector<std::pair<const char*, std::string>>& vault_dirs) {
    std::vector<std::pair<const char*, std::filesystem::path>> in_norm, out_norm, dir_norm;
    in_norm.reserve(inputs.size());
    out_norm.reserve(outputs.size());
    dir_norm.reserve(vault_dirs.size());
    for (const auto& [flag, p] : inputs) in_norm.emplace_back(flag, normalize_cli_path(p));
    for (const auto& [flag, p] : outputs) out_norm.emplace_back(flag, normalize_cli_path(p));
    for (const auto& [flag, p] : vault_dirs) dir_norm.emplace_back(flag, normalize_cli_path(p));

    for (size_t i = 0; i < out_norm.size(); ++i) {
        std::error_code ec;
        if (std::filesystem::is_directory(out_norm[i].second, ec) && !ec) {
            throw std::invalid_argument(std::string("Output path ") + out_norm[i].first +
                                        " points to an existing directory");
        }
        for (size_t j = i + 1; j < out_norm.size(); ++j) {
            if (cli_paths_alias(out_norm[i].second, out_norm[j].second)) {
                throw std::invalid_argument(std::string("Output paths ") + out_norm[i].first +
                                            " and " + out_norm[j].first + " must be distinct");
            }
        }
    }
    for (const auto& [oflag, op] : out_norm) {
        for (const auto& [iflag, ip] : in_norm) {
            if (cli_paths_alias(op, ip)) {
                throw std::invalid_argument(std::string("Output path ") + oflag +
                                            " must not alias input file " + iflag);
            }
        }
        for (const auto& [dflag, dp] : dir_norm) {
            if (cli_path_in_or_equal_dir(op, dp)) {
                throw std::invalid_argument(std::string("Output path ") + oflag +
                                            " must not reside inside vault directory " + dflag);
            }
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    try {
        std::string model_path;
        std::string tok_path;
        std::string replica_cm_path;
        std::string replica_vault_dir;
        std::string prompt_csv;
        std::string response_csv;
        std::string batch_manifest_path;
        bool has_batch_repeat = false;
        uint32_t batch_repeat = 0U;
        std::string out_proof_path;
        std::string out_resp_path;
        std::string out_manifest_path;
        bool has_max_new = false;
        uint32_t max_new_tokens = 16U;
        bool has_nonce = false;
        archzkp::Digest256 client_nonce{};
        bool has_regime = false;
        std::string regime_str = "ca";
        bool has_pow_bits = false;
        uint32_t pow_bits = 28U;
        bool fast_test = false;
        bool do_verify = false;
        bool prefer_cuda = true;
        std::optional<bool> gpu_arena_opt;
        bool has_seed = false;
        bool has_session_seed = false;
        archzkp::Seed256 online_seed{};
        archzkp::Seed256 session_seed{};

        auto need_arg = [&](int& i, const char* flag) -> std::string {
            if (i + 1 >= argc) {
                throw std::invalid_argument(std::string("Missing value for ") + flag);
            }
            return std::string(argv[++i]);
        };

        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "-h" || arg == "--help") {
                print_usage(argv[0]);
                return 0;
            } else if (arg == "--model") {
                model_path = need_arg(i, "--model");
            } else if (arg == "--tokenizer") {
                tok_path = need_arg(i, "--tokenizer");
            } else if (arg == "--replica-cm") {
                replica_cm_path = need_arg(i, "--replica-cm");
            } else if (arg == "--replica-vault" || arg == "--vault-dir") {
                replica_vault_dir = need_arg(i, arg.c_str());
            } else if (arg == "--prompt-ids") {
                prompt_csv = need_arg(i, "--prompt-ids");
            } else if (arg == "--response-ids") {
                response_csv = need_arg(i, "--response-ids");
            } else if (arg == "--batch-manifest") {
                batch_manifest_path = need_arg(i, "--batch-manifest");
            } else if (arg == "--batch-repeat") {
                const uint64_t b = parse_u64_strict(need_arg(i, "--batch-repeat"), "--batch-repeat");
                if (b == 0ULL || b > archzkp::MAX_BATCH_INFER_SIZE) {
                    throw std::invalid_argument(
                        "--batch-repeat must be in [1, " +
                        std::to_string(archzkp::MAX_BATCH_INFER_SIZE) + "]");
                }
                batch_repeat = static_cast<uint32_t>(b);
                has_batch_repeat = true;
            } else if (arg == "--max-new-tokens") {
                const uint64_t v = parse_u64_strict(need_arg(i, "--max-new-tokens"), "--max-new-tokens");
                if (v == 0ULL || v > 0xFFFFFFFFULL) {
                    throw std::invalid_argument("--max-new-tokens must be in [1, 2^32-1]");
                }
                max_new_tokens = static_cast<uint32_t>(v);
                has_max_new = true;
            } else if (arg == "--nonce-hex") {
                client_nonce = archzkp::hex_to_digest256(need_arg(i, "--nonce-hex"));
                has_nonce = true;
            } else if (arg == "--out-proof") {
                out_proof_path = need_arg(i, "--out-proof");
            } else if (arg == "--out-response") {
                out_resp_path = need_arg(i, "--out-response");
            } else if (arg == "--out-manifest") {
                out_manifest_path = need_arg(i, "--out-manifest");
            } else if (arg == "--regime") {
                regime_str = need_arg(i, "--regime");
                has_regime = true;
            } else if (arg.rfind("--regime=", 0) == 0) {
                regime_str = arg.substr(9);
                has_regime = true;
            } else if (arg == "--pow-bits") {
                const uint64_t pb = parse_u64_strict(need_arg(i, "--pow-bits"), "--pow-bits");
                if (pb > 32ULL) throw std::invalid_argument("--pow-bits must be <= 32");
                pow_bits = static_cast<uint32_t>(pb);
                has_pow_bits = true;
            } else if (arg == "--fast-test") {
                fast_test = true;
            } else if (arg == "--verify") {
                do_verify = true;
            } else if (arg == "--cpu-only") {
                prefer_cuda = false;
            } else if (arg == "--gpu-arena") {
                gpu_arena_opt = true;
            } else if (arg == "--no-gpu-arena") {
                gpu_arena_opt = false;
            } else if (arg == "--seed-hex") {
                online_seed = archzkp::hex_to_digest256(need_arg(i, "--seed-hex"));
                has_seed = true;
            } else if (arg == "--session-seed-hex") {
                session_seed = archzkp::hex_to_digest256(need_arg(i, "--session-seed-hex"));
                has_session_seed = true;
            } else {
                throw std::invalid_argument("Unknown CLI argument: " + arg);
            }
        }

        const bool batch_mode = !batch_manifest_path.empty() || has_batch_repeat;
        if (!batch_manifest_path.empty() && has_batch_repeat) {
            throw std::invalid_argument("--batch-manifest and --batch-repeat are mutually exclusive");
        }
        if (!batch_manifest_path.empty() &&
            (!prompt_csv.empty() || !response_csv.empty() || has_max_new || has_nonce)) {
            throw std::invalid_argument(
                "--batch-manifest cannot be combined with --prompt-ids, --response-ids, --max-new-tokens, or --nonce-hex");
        }
        if (!batch_mode && !out_manifest_path.empty()) {
            throw std::invalid_argument(
                "--out-manifest is only valid in batch mode (--batch-manifest or --batch-repeat)");
        }

        if (model_path.empty() || tok_path.empty() || replica_cm_path.empty() ||
            replica_vault_dir.empty() || out_proof_path.empty() ||
            (batch_manifest_path.empty() && prompt_csv.empty())) {
            print_usage(argv[0]);
            return 2;
        }

        const GpuArenaScope arena_scope(
            gpu_arena_opt.value_or(archzkp::is_prover_gpu_arena_enabled()));

        {
            std::vector<std::pair<const char*, std::string>> inputs = {
                {"--model", model_path},
                {"--tokenizer", tok_path},
                {"--replica-cm", replica_cm_path},
            };
            if (!batch_manifest_path.empty()) {
                inputs.emplace_back("--batch-manifest", batch_manifest_path);
            }
            std::vector<std::pair<const char*, std::string>> outputs = {{"--out-proof", out_proof_path}};
            if (!out_resp_path.empty()) {
                outputs.emplace_back("--out-response", out_resp_path);
            }
            if (!out_manifest_path.empty()) {
                outputs.emplace_back("--out-manifest", out_manifest_path);
            }
            validate_cli_io_paths(inputs, outputs, {{"--replica-vault", replica_vault_dir}});
        }

        const auto tok = archzkp::TokenizerSpec::load_from_file(tok_path);
        const auto model = archzkp::StaticModelBundle::load_from_file(model_path, /*use_mmap=*/true);
        const auto replica_cm = archzkp::PublicStaticCommitment::load_from_file(replica_cm_path);

        const archzkp::SecurityRegime reg_enum =
            has_regime ? archzkp::parse_regime(regime_str) : replica_cm.regime;
        const uint32_t eff_pow = has_pow_bits ? pow_bits : replica_cm.pow_bits;
        const archzkp::RegimeParams regime =
            fast_test ? archzkp::RegimeParams::make_fast_test(reg_enum)
                      : archzkp::RegimeParams::make_production(reg_enum, eff_pow);

        // Pre-validate replica commitment, tokenizer, and vault bounds BEFORE any generation or file writes!
        replica_cm.validate();
        if (!replica_cm.is_replica) {
            throw std::invalid_argument(
                "archzkp_prove: direct online proving on sealed master C_{M,0} (!is_replica) is forbidden");
        }
        if (replica_cm.max_openings < 2ULL) {
            throw std::invalid_argument("archzkp_prove: replica_cm.max_openings must be >= 2");
        }
        if (replica_cm.tier_id != model.tier.tier_id) {
            throw std::invalid_argument("archzkp_prove: replica_cm tier_id mismatch with model");
        }
        if (replica_cm.regime != regime.regime || replica_cm.pow_bits != regime.pow_bits) {
            throw std::invalid_argument("archzkp_prove: replica_cm regime/pow_bits mismatch");
        }
        archzkp::authenticate_tokenizer_spec(tok, model.tier);
        if (!archzkp::constant_time_digest_eq(tok.tokenizer_digest, replica_cm.tokenizer_digest) ||
            !archzkp::constant_time_digest_eq(tok.tokenizer_digest, model.tokenizer_digest)) {
            throw std::invalid_argument("archzkp_prove: tokenizer_digest mismatch across tok/model/replica_cm");
        }
        archzkp::ModelVaultHeader vhdr;
        {
            const archzkp::ModelVault vault(replica_vault_dir);
            vhdr = vault.load();
            if (vhdr.max_queries == 0ULL || vhdr.max_queries == UINT64_MAX ||
                !archzkp::constant_time_digest_eq(vhdr.root, replica_cm.static_master_root) ||
                vhdr.tier_id != model.tier.tier_id || vhdr.regime != regime.regime ||
                vhdr.pow_bits != regime.pow_bits || replica_cm.max_openings != vhdr.max_queries + 1ULL) {
                throw std::runtime_error("archzkp_prove: replica vault header mismatch");
            }
            if (vhdr.used_queries >= vhdr.max_queries) {
                throw archzkp::QuotaExhaustedError("archzkp_prove: replica query quota exhausted");
            }
        }

        if (batch_mode) {
            std::vector<BatchManifestRow> rows;
            if (!batch_manifest_path.empty()) {
                rows = parse_batch_manifest(batch_manifest_path);
            } else {
                const auto base_prompt = parse_id_list(prompt_csv, "--prompt-ids");
                std::vector<uint32_t> base_response;
                bool base_auto = response_csv.empty();
                uint32_t eff_mnt = max_new_tokens;
                if (!base_auto) {
                    base_response = parse_id_list(response_csv, "--response-ids");
                    if (!has_max_new) {
                        eff_mnt = static_cast<uint32_t>(base_response.size());
                    }
                }
                const archzkp::Digest256 base_nonce =
                    has_nonce ? client_nonce : archzkp::generate_csprng_seed();
                rows.reserve(batch_repeat);
                for (uint32_t b = 0; b < batch_repeat; ++b) {
                    BatchManifestRow row;
                    row.prompt = base_prompt;
                    row.response = base_response;
                    row.auto_response = base_auto;
                    row.max_new_tokens = eff_mnt;
                    row.client_nonce = derive_batch_repeat_nonce(base_nonce, b);
                    rows.push_back(std::move(row));
                }
            }

            // Pre-validate every batch row's prompt & explicit response bounds before model/VM work.
            bool any_auto = false;
            uint32_t max_auto_len = 2U;
            uint32_t max_all_len = 2U;
            for (size_t b = 0; b < rows.size(); ++b) {
                const auto& row = rows[b];
                if (row.prompt.empty() || row.prompt.size() >= model.tier.T_max) {
                    throw std::invalid_argument(
                        "archzkp_prove: batch row " + std::to_string(b) +
                        " prompt length must be in [1, T_max - 1]");
                }
                for (uint32_t tid : row.prompt) {
                    if (tid >= tok.V_tok || tok.valid_vocab[tid] != 1U) {
                        throw std::invalid_argument(
                            "archzkp_prove: batch row " + std::to_string(b) + " has invalid prompt token ID");
                    }
                }
                if (row.auto_response) {
                    if (row.max_new_tokens < 1U) {
                        throw std::invalid_argument(
                            "archzkp_prove: batch row " + std::to_string(b) + " max_new_tokens must be >= 1");
                    }
                    any_auto = true;
                    const uint64_t avail =
                        static_cast<uint64_t>(model.tier.T_max) - static_cast<uint64_t>(row.prompt.size());
                    const uint32_t eff_max_new =
                        static_cast<uint32_t>(std::min<uint64_t>(row.max_new_tokens, avail));
                    const uint64_t need_len = std::max<uint64_t>(
                        2ULL, static_cast<uint64_t>(row.prompt.size()) + static_cast<uint64_t>(eff_max_new));
                    const uint32_t req_len = static_cast<uint32_t>(std::min<uint64_t>(
                        archzkp::next_pow2_u64(need_len), static_cast<uint64_t>(model.tier.T_max)));
                    if (req_len > max_auto_len) max_auto_len = req_len;
                    if (req_len > max_all_len) max_all_len = req_len;
                } else {
                    tok.validate_online_io(row.prompt, row.response, row.max_new_tokens, model.tier);
                    const auto sd = archzkp::SessionDims::compute(
                        static_cast<uint32_t>(row.prompt.size()),
                        static_cast<uint32_t>(row.response.size()),
                        model.tier.T_max);
                    if (sd.T > max_all_len) max_all_len = sd.T;
                }
            }

            // 1. Validate model bundle upfront before any VM or tree work.
            (void)model.validate_and_compute_static_digest(tok);

            // 2. Resolve any AUTO greedy responses BEFORE committing Tree 0 / running batch prover.
            //    When CUDA is used, reuse the SAME CudaVmEngine to materialize Wave 0's BatchWitnessBuses
            //    before destroying it, avoiding redundant 24 GiB weight H2D uploads while keeping zero VRAM
            //    overlap with Tree 0 commitment.
            std::vector<archzkp::BatchRequestSpec> requests;
            std::vector<archzkp::SessionDims> batch_sdims;
            std::vector<archzkp::BatchWitnessBus> precomputed_wave0;
            double cli_vm_witness_ms = 0.0;
            uint64_t total_tokens = 0ULL;
            uint64_t total_T = 0ULL;

            auto finalize_requests_and_sdims = [&]() {
                requests.clear();
                batch_sdims.clear();
                requests.reserve(rows.size());
                batch_sdims.reserve(rows.size());
                total_tokens = 0ULL;
                total_T = 0ULL;
                for (const auto& row : rows) {
                    tok.validate_online_io(row.prompt, row.response, row.max_new_tokens, model.tier);
                    const auto sdims = archzkp::SessionDims::compute(
                        static_cast<uint32_t>(row.prompt.size()),
                        static_cast<uint32_t>(row.response.size()),
                        model.tier.T_max);
                    total_tokens += static_cast<uint64_t>(row.prompt.size()) +
                                    static_cast<uint64_t>(row.response.size());
                    total_T += static_cast<uint64_t>(sdims.T);
                    batch_sdims.push_back(sdims);
                    archzkp::BatchRequestSpec req;
                    req.prompt = row.prompt;
                    req.response = row.response;
                    req.max_new_tokens = row.max_new_tokens;
                    req.client_nonce = row.client_nonce;
                    requests.push_back(std::move(req));
                }
            };

            if (any_auto) {
                std::unique_ptr<archzkp::CudaVmEngine> cuda_eng;
                uint32_t eng_max_len = 0U;
                const auto kmode = (model.tier.D == 128U)
                                       ? archzkp::CudaLinearKernelMode::PTX_IMMA_3X3
                                       : archzkp::CudaLinearKernelMode::DENSE_SCALAR;
                if (prefer_cuda && archzkp::cuda_vm_available()) {
                    if (archzkp::detail::cuda_vm_fits_free_vram(model, max_all_len)) {
                        eng_max_len = max_all_len;
                    } else if (archzkp::detail::cuda_vm_fits_free_vram(model, max_auto_len)) {
                        eng_max_len = max_auto_len;
                    }
                    if (eng_max_len > 0U) {
                        try {
                            cuda_eng = std::make_unique<archzkp::CudaVmEngine>(model, tok, eng_max_len);
                        } catch (const std::exception& ex) {
                            if (std::strstr(ex.what(), "cuda") == nullptr &&
                                std::strstr(ex.what(), "CUDA") == nullptr) {
                                throw;
                            }
#if defined(ARCHZKP_CUDA_ENABLED)
                            (void)cudaGetLastError();
#endif
                        }
                    }
                }

                auto run_greedy_one = [&](const std::vector<uint32_t>& p, uint32_t mnt) {
                    const uint64_t avail =
                        static_cast<uint64_t>(model.tier.T_max) - static_cast<uint64_t>(p.size());
                    const uint32_t eff_max_new =
                        static_cast<uint32_t>(std::min<uint64_t>(mnt, avail));
                    if (cuda_eng) {
                        try {
                            return cuda_eng
                                ->generate_greedy(p, eff_max_new, kmode, /*return_checked_logits=*/false)
                                .response_tokens;
                        } catch (const std::exception& ex) {
                            if (std::strstr(ex.what(), "cuda") == nullptr &&
                                std::strstr(ex.what(), "CUDA") == nullptr) {
                                throw;
                            }
#if defined(ARCHZKP_CUDA_ENABLED)
                            (void)cudaGetLastError();
#endif
                            cuda_eng.reset();
                        }
                    }
                    return archzkp::generate_greedy_cpu(model, tok, p, eff_max_new).response_tokens;
                };

                if (has_batch_repeat) {
                    const auto shared_resp = run_greedy_one(rows[0].prompt, rows[0].max_new_tokens);
                    for (auto& row : rows) {
                        row.response = shared_resp;
                        row.auto_response = false;
                    }
                } else {
                    for (auto& row : rows) {
                        if (row.auto_response) {
                            row.response = run_greedy_one(row.prompt, row.max_new_tokens);
                            row.auto_response = false;
                        }
                    }
                }

                finalize_requests_and_sdims();

                // Reuse the already-loaded CudaVmEngine for Wave 0 witness generation before destroying it!
                if (cuda_eng) {
                    const uint32_t w0_end = archzkp::detail::choose_batch_wave_end(
                        model.tier, tok, batch_sdims, 0U);
                    uint32_t w0_max_T = 2U;
                    for (uint32_t b = 0U; b < w0_end; ++b) {
                        if (batch_sdims[b].T > w0_max_T) w0_max_T = batch_sdims[b].T;
                    }
                    if (w0_end > 0U && w0_max_T <= eng_max_len) {
                        try {
                            const auto wt0 = std::chrono::steady_clock::now();
                            precomputed_wave0.reserve(w0_end);
                            for (uint32_t b = 0U; b < w0_end; ++b) {
                                precomputed_wave0.push_back(cuda_eng->run_batch_witness(
                                    requests[b].prompt, requests[b].response, requests[b].max_new_tokens,
                                    kmode, /*materialize_aux_tables=*/true, /*minimal_online_bus=*/true));
                            }
                            cli_vm_witness_ms = std::chrono::duration<double, std::milli>(
                                std::chrono::steady_clock::now() - wt0).count();
                        } catch (const std::exception& ex) {
                            if (std::strstr(ex.what(), "cuda") == nullptr &&
                                std::strstr(ex.what(), "CUDA") == nullptr) {
                                throw;
                            }
#if defined(ARCHZKP_CUDA_ENABLED)
                            (void)cudaGetLastError();
#endif
                            precomputed_wave0.clear();
                            cli_vm_witness_ms = 0.0;
                        }
                    }
                    cuda_eng.reset();
                }
            } else {
                finalize_requests_and_sdims();
            }

            if (!has_seed) online_seed = archzkp::generate_csprng_seed();
            if (!has_session_seed) session_seed = archzkp::generate_csprng_seed();

            const auto res = archzkp::prove_inference_batch(
                model, tok, replica_cm, replica_vault_dir, requests, regime,
                online_seed, session_seed, prefer_cuda, nullptr, {}, {},
                precomputed_wave0.empty() ? nullptr : &precomputed_wave0);
            const double eff_vm_ms = cli_vm_witness_ms + res.vm_witness_ms;

            res.proof.save_to_file(out_proof_path);
            if (!out_resp_path.empty()) {
                std::ofstream ofs(out_resp_path, std::ios::trunc);
                if (!ofs) throw std::runtime_error("Failed to open --out-response: " + out_resp_path);
                for (const auto& req : requests) {
                    ofs << format_id_list(req.response) << "\n";
                }
            }
            if (!out_manifest_path.empty()) {
                std::ofstream ofs(out_manifest_path, std::ios::trunc);
                if (!ofs) throw std::runtime_error("Failed to open --out-manifest: " + out_manifest_path);
                for (const auto& req : requests) {
                    ofs << format_id_list(req.prompt) << '\t'
                        << format_id_list(req.response) << '\t'
                        << req.max_new_tokens << '\t'
                        << archzkp::digest256_to_hex(req.client_nonce) << "\n";
                }
            }

            const double tok_per_s =
                (res.prove_ms > 0.0) ? (static_cast<double>(total_tokens) / (res.prove_ms * 1e-3)) : 0.0;
            const double avg_proof_bytes_per_req =
                static_cast<double>(res.proof_bytes) / static_cast<double>(requests.size());
            const auto rep_digest = replica_cm.commitment_digest();
            std::cout << std::fixed << std::setprecision(3)
                      << "[archzkp_prove] mode=batch tier=" << model.tier.tier_id
                      << " regime=" << archzkp::regime_to_string(regime.regime)
                      << " ood=" << regime.num_ood_samples
                      << " pow=" << regime.pow_bits
                      << " batch_size=" << requests.size()
                      << " total_tokens=" << total_tokens
                      << " total_T=" << total_T
                      << " query_index=" << res.query_index
                      << " proof_bytes=" << res.proof_bytes
                      << " avg_proof_bytes_per_req=" << avg_proof_bytes_per_req
                      << " vm_ms=" << eff_vm_ms
                      << " stage_a_ms=" << res.stage_a_ms
                      << " stage_b_ms=" << res.stage_b_ms
                      << " prove_ms=" << res.prove_ms
                      << " tok_per_s=" << tok_per_s << "\n"
                      << "  replica_digest=" << archzkp::digest256_to_hex(rep_digest) << "\n"
                      << "  metrics_json={\"batch_size\":" << requests.size()
                      << ",\"total_tokens\":" << total_tokens
                      << ",\"total_T\":" << total_T
                      << ",\"prove_ms\":" << res.prove_ms
                      << ",\"stage_a_ms\":" << res.stage_a_ms
                      << ",\"stage_b_ms\":" << res.stage_b_ms
                      << ",\"vm_witness_ms\":" << eff_vm_ms
                      << ",\"tok_per_s\":" << tok_per_s
                      << ",\"proof_bytes\":" << res.proof_bytes
                      << ",\"avg_proof_bytes_per_req\":" << avg_proof_bytes_per_req
                      << ",\"query_index\":" << res.query_index << "}\n";

            if (do_verify) {
                const auto t0 = std::chrono::steady_clock::now();
                archzkp::verify_inference_batch(
                    rep_digest, replica_cm, tok, requests, res.proof, regime);
                const auto t1 = std::chrono::steady_clock::now();
                const double v_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
                std::cout << "[archzkp_prove] self-verify batch PASS (" << v_ms << " ms)\n";
            }
            return 0;
        }

        const auto prompt = parse_id_list(prompt_csv, "--prompt-ids");
        if (prompt.empty() || prompt.size() >= model.tier.T_max) {
            throw std::invalid_argument("archzkp_prove: prompt length must be in [1, T_max - 1]");
        }
        for (uint32_t tid : prompt) {
            if (tid >= tok.V_tok || tok.valid_vocab[tid] != 1U) {
                throw std::invalid_argument("archzkp_prove: invalid prompt token ID");
            }
        }

        std::vector<uint32_t> response;
        if (!response_csv.empty()) {
            response = parse_id_list(response_csv, "--response-ids");
            if (!has_max_new) {
                max_new_tokens = static_cast<uint32_t>(response.size());
            }
            tok.validate_online_io(prompt, response, max_new_tokens, model.tier);
        }

        // 1. Validate model bundle upfront before any VM or tree work.
        (void)model.validate_and_compute_static_digest(tok);

        // 2. Run VM generation (if needed) + batch witness BEFORE committing Tree 0
        //    so CudaVmEngine never overlaps with Tree 0's Host/VRAM footprint, then release CudaVmEngine.
        archzkp::BatchWitnessBus bus;
        double vm_witness_ms_cli = 0.0;
        {
            const uint64_t avail = static_cast<uint64_t>(model.tier.T_max) - static_cast<uint64_t>(prompt.size());
            uint32_t eff_max_new = max_new_tokens;
            uint32_t max_len = 2U;
            if (response_csv.empty()) {
                if (max_new_tokens < 1U) {
                    throw std::invalid_argument("archzkp_prove: --max-new-tokens must be >= 1");
                }
                eff_max_new = static_cast<uint32_t>(std::min<uint64_t>(max_new_tokens, avail));
                const uint64_t need_len = std::max<uint64_t>(
                    2ULL, static_cast<uint64_t>(prompt.size()) + static_cast<uint64_t>(eff_max_new));
                max_len = static_cast<uint32_t>(
                    std::min<uint64_t>(archzkp::next_pow2_u64(need_len), static_cast<uint64_t>(model.tier.T_max)));
            } else {
                const auto sdims_pre = archzkp::SessionDims::compute(
                    static_cast<uint32_t>(prompt.size()), static_cast<uint32_t>(response.size()), model.tier.T_max);
                max_len = sdims_pre.T;
            }

            bool have_response = !response_csv.empty();
            bool have_bus = false;
            if (prefer_cuda && archzkp::cuda_vm_available() &&
                archzkp::detail::cuda_vm_fits_free_vram(model, max_len)) {
                try {
                    archzkp::CudaVmEngine eng(model, tok, max_len);
                    const auto kmode = (model.tier.D == 128U)
                                           ? archzkp::CudaLinearKernelMode::PTX_IMMA_3X3
                                           : archzkp::CudaLinearKernelMode::DENSE_SCALAR;
                    if (!have_response) {
                        const auto gen = eng.generate_greedy(prompt, eff_max_new, kmode, /*return_checked_logits=*/false);
                        response = gen.response_tokens;
                        have_response = true;
                    }
                    const auto t0 = std::chrono::steady_clock::now();
                    bus = eng.run_batch_witness(
                        prompt, response, max_new_tokens, kmode, /*materialize_aux_tables=*/true,
                        /*minimal_online_bus=*/true);
                    const auto t1 = std::chrono::steady_clock::now();
                    vm_witness_ms_cli = std::chrono::duration<double, std::milli>(t1 - t0).count();
                    have_bus = true;
                } catch (const std::exception& ex) {
                    if (std::strstr(ex.what(), "cuda") == nullptr && std::strstr(ex.what(), "CUDA") == nullptr) {
                        throw;
                    }
#if defined(ARCHZKP_CUDA_ENABLED)
                    (void)cudaGetLastError();
#endif
                }
            }
            if (!have_response) {
                const auto gen = archzkp::generate_greedy_cpu(model, tok, prompt, eff_max_new);
                response = gen.response_tokens;
                have_response = true;
            }
            if (!have_bus) {
                const auto t0 = std::chrono::steady_clock::now();
                bus = archzkp::run_batch_witness_cpu(model, tok, prompt, response, max_new_tokens, true);
                const auto t1 = std::chrono::steady_clock::now();
                vm_witness_ms_cli = std::chrono::duration<double, std::milli>(t1 - t0).count();
            }
        }

        if (!has_nonce) client_nonce = archzkp::generate_csprng_seed();
        if (!has_seed) online_seed = archzkp::generate_csprng_seed();
        if (!has_session_seed) session_seed = archzkp::generate_csprng_seed();

        const auto res = archzkp::prove_inference(
            model, tok, replica_cm, replica_vault_dir, prompt, response, max_new_tokens,
            client_nonce, regime, online_seed, session_seed, prefer_cuda, nullptr, &bus, &bus);
        const double eff_vm_ms = (res.vm_witness_ms > 0.0) ? res.vm_witness_ms : vm_witness_ms_cli;

        res.proof.save_to_file(out_proof_path);
        if (!out_resp_path.empty()) {
            std::ofstream ofs(out_resp_path, std::ios::trunc);
            if (!ofs) throw std::runtime_error("Failed to open --out-response: " + out_resp_path);
            ofs << format_id_list(response) << "\n";
        }

        const auto rep_digest = replica_cm.commitment_digest();
        std::cout << std::fixed << std::setprecision(3)
                  << "[archzkp_prove] tier=" << model.tier.tier_id
                  << " regime=" << archzkp::regime_to_string(regime.regime)
                  << " ood=" << regime.num_ood_samples
                  << " pow=" << regime.pow_bits
                  << " query_idx=" << res.query_index
                  << " prompt_len=" << prompt.size()
                  << " response_len=" << response.size()
                  << " proof_bytes=" << res.proof_bytes
                  << " (" << (static_cast<double>(res.proof_bytes) / (1024.0 * 1024.0)) << " MiB)"
                  << " vm_ms=" << eff_vm_ms
                  << " prove_ms=" << res.prove_ms << "\n"
                  << "  replica_digest=" << archzkp::digest256_to_hex(rep_digest) << "\n"
                  << "  client_nonce=" << archzkp::digest256_to_hex(client_nonce) << "\n"
                  << "  response_ids=" << format_id_list(response) << "\n";

        if (do_verify) {
            const auto t0 = std::chrono::steady_clock::now();
            archzkp::verify_inference(
                rep_digest, replica_cm, tok, prompt, response, max_new_tokens,
                client_nonce, res.proof, regime);
            const auto t1 = std::chrono::steady_clock::now();
            const double v_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            std::cout << "[archzkp_prove] self-verify PASS (" << v_ms << " ms)\n";
        }
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "[archzkp_prove] ERROR: " << ex.what() << "\n";
        return 1;
    }
}
