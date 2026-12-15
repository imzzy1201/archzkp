#include "archzkp/protocol/protocol.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#if defined(_WIN32)
#include <cwctype>
#endif

#if defined(__GLIBC__)
#include <malloc.h>
#endif

namespace {

void print_usage(const char* prog) {
    std::cerr
        << "Usage: " << prog << " --model <file.azkp_model> --tokenizer <file.azkp_tok>\n"
        << "       --replica-cm <replica.azkp_cm> --replica-vault <replica_vault_dir>\n"
        << "       --prompt-ids <id0,id1,...> [--response-ids <id0,id1,...>]\n"
        << "       [--max-new-tokens <N>] [--nonce-hex <64-hex>]\n"
        << "       --out-proof <infer.azkp_infer> [--out-response <resp.txt>]\n"
        << "       [--regime ca|d3|johnson] [--pow-bits <N>] [--fast-test] [--verify] [--cpu-only]\n"
        << "       [--seed-hex <64-hex>] [--session-seed-hex <64-hex>]\n";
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

uint64_t query_free_vram_bytes_cli() noexcept {
#if defined(ARCHZKP_CUDA_ENABLED)
    return static_cast<uint64_t>(archzkp::cuda::cuda_query_free_vram_bytes());
#else
    return 0ULL;
#endif
}

bool cuda_vm_fits_free_vram_cli(const archzkp::StaticModelBundle& model, uint32_t max_seq_len) noexcept {
    constexpr uint64_t kScratchBytes = 1024ULL * 1024ULL * 1024ULL;
    const uint64_t eff_len = std::max<uint64_t>(2ULL, std::min<uint64_t>(max_seq_len, model.tier.T_max));
    const uint64_t w_bytes = static_cast<uint64_t>(model.W_packed.size());
    const uint64_t s_rows = static_cast<uint64_t>(model.tier.S_cap) + 1ULL;
    const uint64_t row_bytes = eff_len * static_cast<uint64_t>(model.tier.D) * 4ULL;
    if (row_bytes > 0ULL && s_rows > (std::numeric_limits<uint64_t>::max() / row_bytes)) {
        return false;
    }
    const uint64_t x_bytes = s_rows * row_bytes;
    if (w_bytes > std::numeric_limits<uint64_t>::max() - x_bytes) {
        return false;
    }
    const uint64_t base_bytes = w_bytes + x_bytes;
    if (base_bytes > std::numeric_limits<uint64_t>::max() - kScratchBytes) {
        return false;
    }
    const uint64_t req_vram = base_bytes + kScratchBytes;
    const uint64_t free_vram = query_free_vram_bytes_cli();
    return free_vram >= req_vram;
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
        std::string out_proof_path;
        std::string out_resp_path;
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

        if (model_path.empty() || tok_path.empty() || replica_cm_path.empty() ||
            replica_vault_dir.empty() || prompt_csv.empty() || out_proof_path.empty()) {
            print_usage(argv[0]);
            return 2;
        }

        {
            std::vector<std::pair<const char*, std::string>> outputs = {{"--out-proof", out_proof_path}};
            if (!out_resp_path.empty()) {
                outputs.emplace_back("--out-response", out_resp_path);
            }
            validate_cli_io_paths(
                {{"--model", model_path}, {"--tokenizer", tok_path}, {"--replica-cm", replica_cm_path}},
                outputs,
                {{"--replica-vault", replica_vault_dir}});
        }

        const auto tok = archzkp::TokenizerSpec::load_from_file(tok_path);
        auto model = archzkp::StaticModelBundle::load_from_file(model_path);
        const auto replica_cm = archzkp::PublicStaticCommitment::load_from_file(replica_cm_path);
        const auto prompt = parse_id_list(prompt_csv, "--prompt-ids");

        const archzkp::SecurityRegime reg_enum =
            has_regime ? archzkp::parse_regime(regime_str) : replica_cm.regime;
        const uint32_t eff_pow = has_pow_bits ? pow_bits : replica_cm.pow_bits;
        const archzkp::RegimeParams regime =
            fast_test ? archzkp::RegimeParams::make_fast_test(reg_enum)
                      : archzkp::RegimeParams::make_production(reg_enum, eff_pow);

        // Pre-validate replica commitment, tokenizer, vault, and prompt bounds BEFORE any generation or file writes!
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
        model.validate(tok);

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
            if (prefer_cuda && archzkp::cuda_vm_available() && cuda_vm_fits_free_vram_cli(model, max_len)) {
                try {
                    archzkp::CudaVmEngine eng(model, tok, max_len);
                    const auto kmode = (model.tier.D == 128U)
                                           ? archzkp::CudaLinearKernelMode::PTX_IMMA_3X3
                                           : archzkp::CudaLinearKernelMode::DENSE_SCALAR;
                    if (!have_response) {
                        const auto gen = eng.generate_greedy(prompt, eff_max_new);
                        response = gen.response_tokens;
                        have_response = true;
                    }
                    tok.validate_online_io(prompt, response, max_new_tokens, model.tier);
                    const auto t0 = std::chrono::steady_clock::now();
                    bus = eng.run_batch_witness(prompt, response, max_new_tokens, kmode, true);
                    const auto t1 = std::chrono::steady_clock::now();
                    vm_witness_ms_cli = std::chrono::duration<double, std::milli>(t1 - t0).count();
                    have_bus = true;
                } catch (const std::exception& ex) {
                    if (std::strstr(ex.what(), "cuda") == nullptr && std::strstr(ex.what(), "CUDA") == nullptr) {
                        throw;
                    }
                }
            }
            if (!have_response) {
                const auto gen = archzkp::generate_greedy_cpu(model, tok, prompt, eff_max_new);
                response = gen.response_tokens;
                have_response = true;
            }
            if (!have_bus) {
                tok.validate_online_io(prompt, response, max_new_tokens, model.tier);
                const auto t0 = std::chrono::steady_clock::now();
                bus = archzkp::run_batch_witness_cpu(model, tok, prompt, response, max_new_tokens, true);
                const auto t1 = std::chrono::steady_clock::now();
                vm_witness_ms_cli = std::chrono::duration<double, std::milli>(t1 - t0).count();
            }
        }

        // 3. Reconstruct Tree 0 and authenticate BOTH root and static_ood_evals strictly BEFORE quota consumption!
        const auto static_tree = archzkp::commit_static_master_tree(
            model, vhdr.prf_seed, replica_cm.max_openings, regime, prefer_cuda);
        if (!archzkp::constant_time_digest_eq(static_tree.root(), replica_cm.static_master_root)) {
            throw std::runtime_error(
                "archzkp_prove: reconstructed static tree root does not match replica_cm.static_master_root "
                "(check model file and --fast-test / q_pcs regime parameters)");
        }
        if (static_tree.static_ood_evals() != replica_cm.static_ood_evals) {
            throw std::runtime_error(
                "archzkp_prove: reconstructed static tree static_ood_evals mismatch with replica_cm");
        }

        // 4. Immediately release model.W_packed (-24 GiB Host RAM on 8B!) now that VM & Tree 0 are complete.
        std::vector<uint8_t>{}.swap(model.W_packed);
#if defined(__GLIBC__)
        (void)malloc_trim(0);
#endif

        if (!has_nonce) client_nonce = archzkp::generate_csprng_seed();
        if (!has_seed) online_seed = archzkp::generate_csprng_seed();
        if (!has_session_seed) session_seed = archzkp::generate_csprng_seed();

        const auto res = archzkp::prove_inference(
            model, tok, replica_cm, replica_vault_dir, prompt, response, max_new_tokens,
            client_nonce, regime, online_seed, session_seed, prefer_cuda, &static_tree, &bus, &bus);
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
