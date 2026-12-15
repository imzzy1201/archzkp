#include "archzkp/pools/setup_link.hpp"

#include <chrono>
#include <cstdint>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#if defined(_WIN32)
#include <cwctype>
#endif

namespace {

void print_usage(const char* prog) {
    std::cerr
        << "Usage: " << prog << " --model <file.azkp_model> --master-cm <master.azkp_cm>\n"
        << "       --master-vault <master_vault_dir>\n"
        << "       --out-replica-cm <replica.azkp_cm> --out-proof <link.azkp_link>\n"
        << "       --replica-vault <replica_vault_dir>\n"
        << "       [--max-queries <N>] [--regime ca|d3|johnson] [--pow-bits <N>]\n"
        << "       [--fast-test] [--verify] [--cpu-only]\n"
        << "       [--seed-hex <64-hex>] [--session-seed-hex <64-hex>]\n";
}

uint64_t parse_u64_strict(const std::string& s, const char* flag) {
    if (s.empty()) {
        throw std::invalid_argument(std::string("Empty unsigned integer for ") + flag);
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

archzkp::Seed256 parse_hex_seed(const std::string& hex, const char* flag) {
    if (hex.size() != 64) {
        throw std::invalid_argument(std::string(flag) + " must be exactly 64 hex characters");
    }
    auto nibble = [&](char c) -> uint8_t {
        if (c >= '0' && c <= '9') return static_cast<uint8_t>(c - '0');
        if (c >= 'a' && c <= 'f') return static_cast<uint8_t>(10 + (c - 'a'));
        if (c >= 'A' && c <= 'F') return static_cast<uint8_t>(10 + (c - 'A'));
        throw std::invalid_argument(std::string("Invalid hex digit in ") + flag);
    };
    archzkp::Seed256 out{};
    for (size_t i = 0; i < 32; ++i) {
        out[i] = static_cast<uint8_t>((nibble(hex[2 * i]) << 4) | nibble(hex[2 * i + 1]));
    }
    return out;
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
    for (size_t i = 0; i < dir_norm.size(); ++i) {
        for (size_t j = i + 1; j < dir_norm.size(); ++j) {
            if (cli_paths_alias(dir_norm[i].second, dir_norm[j].second) ||
                cli_path_in_or_equal_dir(dir_norm[i].second, dir_norm[j].second) ||
                cli_path_in_or_equal_dir(dir_norm[j].second, dir_norm[i].second)) {
                throw std::invalid_argument(std::string("Vault directories ") + dir_norm[i].first +
                                            " and " + dir_norm[j].first + " must be disjoint");
            }
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    try {
        std::string model_path;
        std::string master_cm_path;
        std::string master_vault_dir;
        std::string out_replica_cm_path;
        std::string out_proof_path;
        std::string replica_vault_dir;
        bool has_max_queries = false;
        uint64_t max_queries = 0;
        bool has_regime = false;
        std::string regime_str = "ca";
        bool has_pow_bits = false;
        uint32_t pow_bits = 28;
        bool fast_test = false;
        bool do_verify = false;
        bool prefer_cuda = true;
        bool has_seed = false;
        bool has_session_seed = false;
        archzkp::Seed256 replica_seed{};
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
            } else if (arg == "--master-cm") {
                master_cm_path = need_arg(i, "--master-cm");
            } else if (arg == "--master-vault") {
                master_vault_dir = need_arg(i, "--master-vault");
            } else if (arg == "--out-replica-cm") {
                out_replica_cm_path = need_arg(i, "--out-replica-cm");
            } else if (arg == "--out-proof") {
                out_proof_path = need_arg(i, "--out-proof");
            } else if (arg == "--replica-vault") {
                replica_vault_dir = need_arg(i, "--replica-vault");
            } else if (arg == "--max-queries") {
                max_queries = parse_u64_strict(need_arg(i, "--max-queries"), "--max-queries");
                has_max_queries = true;
            } else if (arg == "--regime") {
                regime_str = need_arg(i, "--regime");
                has_regime = true;
            } else if (arg.rfind("--regime=", 0) == 0) {
                regime_str = arg.substr(9);
                has_regime = true;
            } else if (arg == "--pow-bits") {
                const uint64_t pb = parse_u64_strict(need_arg(i, "--pow-bits"), "--pow-bits");
                if (pb > 32ULL) {
                    throw std::invalid_argument("--pow-bits must be <= 32");
                }
                pow_bits = static_cast<uint32_t>(pb);
                has_pow_bits = true;
            } else if (arg == "--fast-test") {
                fast_test = true;
            } else if (arg == "--verify") {
                do_verify = true;
            } else if (arg == "--cpu-only") {
                prefer_cuda = false;
            } else if (arg == "--seed-hex") {
                replica_seed = parse_hex_seed(need_arg(i, "--seed-hex"), "--seed-hex");
                has_seed = true;
            } else if (arg == "--session-seed-hex") {
                session_seed = parse_hex_seed(need_arg(i, "--session-seed-hex"), "--session-seed-hex");
                has_session_seed = true;
            } else {
                throw std::invalid_argument("Unknown CLI argument: " + arg);
            }
        }

        if (model_path.empty() || master_cm_path.empty() || master_vault_dir.empty() ||
            out_replica_cm_path.empty() || out_proof_path.empty() || replica_vault_dir.empty()) {
            print_usage(argv[0]);
            return 2;
        }

        validate_cli_io_paths(
            {{"--model", model_path}, {"--master-cm", master_cm_path}},
            {{"--out-replica-cm", out_replica_cm_path}, {"--out-proof", out_proof_path}},
            {{"--master-vault", master_vault_dir}, {"--replica-vault", replica_vault_dir}});

        const auto master_cm = archzkp::PublicStaticCommitment::load_from_file(master_cm_path);
        auto model = archzkp::StaticModelBundle::load_from_file(model_path, /*use_mmap=*/true);

        if (!has_max_queries) {
            max_queries = static_cast<uint64_t>(model.tier.Q_rep_default);
        }
        const auto sec_reg = has_regime ? archzkp::parse_regime(regime_str) : master_cm.regime;
        const uint32_t eff_pow = has_pow_bits ? pow_bits : master_cm.pow_bits;
        const auto regime = fast_test ? archzkp::RegimeParams::make_fast_test(sec_reg)
                                      : archzkp::RegimeParams::make_production(sec_reg, eff_pow);

        if (!has_seed) {
            replica_seed = archzkp::generate_csprng_seed();
        }
        if (!has_session_seed) {
            session_seed = archzkp::generate_csprng_seed();
        }

        const auto t0 = std::chrono::steady_clock::now();
        const auto res = archzkp::prove_replica_link_consuming(
            std::move(model), master_cm, master_vault_dir, replica_vault_dir, max_queries,
            regime, replica_seed, session_seed, prefer_cuda);
        const auto t1 = std::chrono::steady_clock::now();
        const double prove_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

        archzkp::BinaryWriter cm_w;
        res.replica_cm.serialize(cm_w);
        cm_w.save_to_file(out_replica_cm_path);

        archzkp::BinaryWriter prf_w;
        res.proof.serialize(prf_w);
        prf_w.save_to_file(out_proof_path);

        std::cout << std::fixed << std::setprecision(2)
                  << "archzkp_link: OK\n"
                  << "  tier_id          = " << res.replica_cm.tier_id << "\n"
                  << "  regime           = " << archzkp::regime_to_string(regime.regime)
                  << " (q_pcs=" << regime.q_pcs << ", ood=" << regime.num_ood_samples
                  << ", pow_bits=" << regime.pow_bits << ")\n"
                  << "  master_link_idx  = " << res.master_link_index << "\n"
                  << "  replica_queries  = " << max_queries
                  << " (max_openings=" << res.replica_cm.max_openings << ")\n"
                  << "  |C_{M,j}|        = " << cm_w.size() << " B\n"
                  << "  |pi_link|        = " << prf_w.size() << " B\n"
                  << "  prove_ms         = " << prove_ms << " ms\n"
                  << "  replica_digest   = " << archzkp::digest256_to_hex(res.replica_digest) << "\n";

        if (do_verify) {
            const auto v0 = std::chrono::steady_clock::now();
            const auto loaded_rep_cm = archzkp::PublicStaticCommitment::load_from_file(out_replica_cm_path);
            const auto loaded_prf = archzkp::ReplicaLinkProof::load_from_file(
                out_proof_path, archzkp::TierConfig::get(master_cm.tier_id),
                master_cm.max_openings, loaded_rep_cm.max_openings, regime);
            const auto v_dig = archzkp::verify_replica_link(
                master_cm.commitment_digest(), master_cm, loaded_rep_cm, loaded_prf, regime);
            const auto v1 = std::chrono::steady_clock::now();
            const double verify_ms = std::chrono::duration<double, std::milli>(v1 - v0).count();
            ARCHZKP_CHECK(v_dig == res.replica_digest);
            std::cout << "  verify_link_ms   = " << verify_ms << " ms [VERIFIED]\n";
        }
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "archzkp_link error: " << ex.what() << "\n";
        return 1;
    }
}
