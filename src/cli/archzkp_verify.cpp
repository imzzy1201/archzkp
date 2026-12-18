#include "archzkp/protocol/protocol.hpp"

#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void print_usage(const char* prog) {
    std::cerr
        << "Usage: " << prog << " --mode setup|link|infer|full|batch|full-batch [options]\n"
        << "  setup mode:\n"
        << "    --master-cm <master.azkp_cm> --setup-proof <setup.azkp_setup>\n"
        << "    --tokenizer <file.azkp_tok> [--expected-digest-hex <64-hex>]\n"
        << "  link mode:\n"
        << "    --master-cm <master.azkp_cm> --replica-cm <replica.azkp_cm>\n"
        << "    --link-proof <link.azkp_link> --expected-digest-hex <master-64-hex>\n"
        << "  infer mode:\n"
        << "    --replica-cm <replica.azkp_cm> --infer-proof <infer.azkp_infer>\n"
        << "    --tokenizer <file.azkp_tok> --expected-digest-hex <replica-64-hex>\n"
        << "    --prompt-ids <id0,...> --response-ids <id0,...>\n"
        << "    --max-new-tokens <N> --nonce-hex <64-hex>\n"
        << "  full mode (verify_setup -> verify_replica_link -> verify_inference):\n"
        << "    --master-cm <master.azkp_cm> --setup-proof <setup.azkp_setup>\n"
        << "    --replica-cm <replica.azkp_cm> --link-proof <link.azkp_link>\n"
        << "    --infer-proof <infer.azkp_infer> --tokenizer <file.azkp_tok>\n"
        << "    --prompt-ids <id0,...> --response-ids <id0,...>\n"
        << "    --max-new-tokens <N> --nonce-hex <64-hex>\n"
        << "    [--expected-digest-hex <master-64-hex>]\n"
        << "  batch mode (verify_inference_batch on AZKPBT03):\n"
        << "    --replica-cm <replica.azkp_cm> --batch-proof <batch.azkp_batch> (or --proof <path>)\n"
        << "    --batch-manifest <manifest.tsv> --tokenizer <file.azkp_tok>\n"
        << "    --expected-digest-hex <replica-64-hex>\n"
        << "  full-batch mode (verify_setup -> verify_replica_link -> verify_inference_batch):\n"
        << "    --master-cm <master.azkp_cm> --setup-proof <setup.azkp_setup>\n"
        << "    --replica-cm <replica.azkp_cm> --link-proof <link.azkp_link>\n"
        << "    --batch-proof <batch.azkp_batch> (or --proof <path>)\n"
        << "    --batch-manifest <manifest.tsv> --tokenizer <file.azkp_tok>\n"
        << "    [--expected-digest-hex <master-64-hex>]\n"
        << "  common flags:\n"
        << "    [--regime ca|d3|johnson] [--pow-bits <N>] [--fast-test]\n";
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

std::vector<archzkp::BatchRequestSpec> load_batch_manifest(const std::string& path) {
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

    std::vector<archzkp::BatchRequestSpec> requests;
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
                ": expected 4 fields (<prompt_csv> <response_csv> <max_new_tokens> <nonce_64hex>), got " +
                std::to_string(fields.size()));
        }
        if (requests.size() >= archzkp::MAX_BATCH_INFER_SIZE) {
            throw std::invalid_argument(
                "Batch manifest exceeds MAX_BATCH_INFER_SIZE (" +
                std::to_string(archzkp::MAX_BATCH_INFER_SIZE) + ")");
        }
        if (fields[1] == "AUTO" || fields[1] == "auto" || fields[1] == "-") {
            throw std::invalid_argument(
                "Batch verify manifest line " + std::to_string(line_no) +
                " requires concrete response_csv (AUTO/- is not allowed during verification)");
        }

        archzkp::BatchRequestSpec req;
        req.prompt = parse_id_list(fields[0], "--batch-manifest prompt_csv");
        req.response = parse_id_list(fields[1], "--batch-manifest response_csv");
        const uint64_t mnt = parse_u64_strict(fields[2], "--batch-manifest max_new_tokens");
        if (mnt == 0ULL || mnt > 0xFFFFFFFFULL) {
            throw std::invalid_argument(
                "Invalid max_new_tokens on --batch-manifest line " + std::to_string(line_no) +
                " (must be in [1, 2^32-1])");
        }
        req.max_new_tokens = static_cast<uint32_t>(mnt);
        req.client_nonce = archzkp::hex_to_digest256(fields[3]);
        requests.push_back(std::move(req));
    }

    if (requests.empty()) {
        throw std::invalid_argument("Batch manifest contains no request lines: " + path);
    }
    return requests;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        std::string mode;
        std::string tok_path;
        std::string master_cm_path;
        std::string setup_proof_path;
        std::string replica_cm_path;
        std::string link_proof_path;
        std::string infer_proof_path;
        std::string batch_proof_path;
        std::string batch_manifest_path;
        std::string prompt_csv;
        std::string response_csv;
        bool has_max_new = false;
        uint32_t max_new_tokens = 0U;
        bool has_nonce = false;
        archzkp::Digest256 client_nonce{};
        bool has_expected_digest = false;
        archzkp::Digest256 expected_digest{};
        bool has_regime = false;
        std::string regime_str = "ca";
        bool has_pow_bits = false;
        uint32_t pow_bits = 28U;
        bool fast_test = false;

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
            } else if (arg == "--mode") {
                mode = need_arg(i, "--mode");
            } else if (arg.rfind("--mode=", 0) == 0) {
                mode = arg.substr(7);
            } else if (arg == "--tokenizer") {
                tok_path = need_arg(i, "--tokenizer");
            } else if (arg == "--master-cm") {
                master_cm_path = need_arg(i, "--master-cm");
            } else if (arg == "--setup-proof") {
                setup_proof_path = need_arg(i, "--setup-proof");
            } else if (arg == "--replica-cm") {
                replica_cm_path = need_arg(i, "--replica-cm");
            } else if (arg == "--link-proof") {
                link_proof_path = need_arg(i, "--link-proof");
            } else if (arg == "--infer-proof" || arg == "--proof") {
                infer_proof_path = need_arg(i, arg.c_str());
            } else if (arg == "--batch-proof") {
                batch_proof_path = need_arg(i, "--batch-proof");
            } else if (arg == "--batch-manifest") {
                batch_manifest_path = need_arg(i, "--batch-manifest");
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
            } else if (arg == "--expected-digest-hex") {
                expected_digest = archzkp::hex_to_digest256(need_arg(i, "--expected-digest-hex"));
                has_expected_digest = true;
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
            } else {
                throw std::invalid_argument("Unknown CLI argument: " + arg);
            }
        }

        if (mode != "setup" && mode != "link" && mode != "infer" && mode != "full" &&
            mode != "batch" && mode != "full-batch") {
            print_usage(argv[0]);
            return 2;
        }

        auto make_regime = [&](const archzkp::PublicStaticCommitment& cm) {
            const archzkp::SecurityRegime reg_enum =
                has_regime ? archzkp::parse_regime(regime_str) : cm.regime;
            if (!fast_test && !has_pow_bits && cm.pow_bits < 24U) {
                throw std::runtime_error(
                    "archzkp_verify: commitment uses reduced pow_bits < 24 (" +
                    std::to_string(cm.pow_bits) +
                    "); pass --pow-bits <N> or --fast-test explicitly to accept non-default PoW");
            }
            const uint32_t eff_pow = has_pow_bits ? pow_bits : cm.pow_bits;
            return fast_test ? archzkp::RegimeParams::make_fast_test(reg_enum)
                             : archzkp::RegimeParams::make_production(reg_enum, eff_pow);
        };

        std::cout << std::fixed << std::setprecision(3);

        if (mode == "setup") {
            if (master_cm_path.empty() || setup_proof_path.empty() || tok_path.empty()) {
                print_usage(argv[0]);
                return 2;
            }
            const auto master_cm = archzkp::PublicStaticCommitment::load_from_file(master_cm_path);
            const auto tok = archzkp::TokenizerSpec::load_from_file(tok_path);
            const auto tier = archzkp::TierConfig::get(master_cm.tier_id);
            const auto regime = make_regime(master_cm);
            const auto proof = archzkp::SetupProof::load_from_file(
                setup_proof_path, tier, master_cm.max_openings, regime);

            const auto t0 = std::chrono::steady_clock::now();
            const auto master_digest = archzkp::verify_setup(master_cm, tok, proof, regime);
            if (has_expected_digest && !archzkp::constant_time_digest_eq(master_digest, expected_digest)) {
                throw std::runtime_error("Verified master_digest does not match --expected-digest-hex");
            }
            const auto t1 = std::chrono::steady_clock::now();
            const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            std::cout << "[archzkp_verify] mode=setup PASS tier=" << tier.tier_id
                      << " regime=" << archzkp::regime_to_string(regime.regime)
                      << " pow_bits=" << regime.pow_bits
                      << " q_pcs=" << regime.q_pcs
                      << " verify_ms=" << ms
                      << " master_digest=" << archzkp::digest256_to_hex(master_digest) << "\n";
            return 0;
        }

        if (mode == "link") {
            if (master_cm_path.empty() || replica_cm_path.empty() ||
                link_proof_path.empty() || !has_expected_digest) {
                print_usage(argv[0]);
                return 2;
            }
            const auto master_cm = archzkp::PublicStaticCommitment::load_from_file(master_cm_path);
            const auto replica_cm = archzkp::PublicStaticCommitment::load_from_file(replica_cm_path);
            const auto tier = archzkp::TierConfig::get(master_cm.tier_id);
            const auto regime = make_regime(master_cm);
            const auto proof = archzkp::ReplicaLinkProof::load_from_file(
                link_proof_path, tier, master_cm.max_openings, replica_cm.max_openings, regime);

            const auto t0 = std::chrono::steady_clock::now();
            const auto rep_digest = archzkp::verify_replica_link(
                expected_digest, master_cm, replica_cm, proof, regime);
            const auto t1 = std::chrono::steady_clock::now();
            const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            std::cout << "[archzkp_verify] mode=link PASS tier=" << tier.tier_id
                      << " regime=" << archzkp::regime_to_string(regime.regime)
                      << " pow_bits=" << regime.pow_bits
                      << " q_pcs=" << regime.q_pcs
                      << " verify_ms=" << ms
                      << " replica_digest=" << archzkp::digest256_to_hex(rep_digest) << "\n";
            return 0;
        }

        if (mode == "infer") {
            if (replica_cm_path.empty() || infer_proof_path.empty() || tok_path.empty() ||
                !has_expected_digest || prompt_csv.empty() || response_csv.empty() ||
                !has_max_new || !has_nonce) {
                print_usage(argv[0]);
                return 2;
            }
            const auto replica_cm = archzkp::PublicStaticCommitment::load_from_file(replica_cm_path);
            const auto tok = archzkp::TokenizerSpec::load_from_file(tok_path);
            const auto tier = archzkp::TierConfig::get(replica_cm.tier_id);
            const auto regime = make_regime(replica_cm);
            const auto prompt = parse_id_list(prompt_csv, "--prompt-ids");
            const auto response = parse_id_list(response_csv, "--response-ids");
            const auto tok_dims = archzkp::TokenizerDims::from_v_tok(tok.V_tok, tok.D);
            const auto sdims = archzkp::SessionDims::compute(
                static_cast<uint32_t>(prompt.size()), static_cast<uint32_t>(response.size()), tier.T_max);
            const auto proof = archzkp::InferenceProof::load_from_file(
                infer_proof_path, tier, tok_dims, sdims, replica_cm.max_openings, regime);

            const auto t0 = std::chrono::steady_clock::now();
            archzkp::verify_inference(
                expected_digest, replica_cm, tok, prompt, response, max_new_tokens,
                client_nonce, proof, regime);
            const auto t1 = std::chrono::steady_clock::now();
            const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            const size_t sym_bytes = archzkp::compute_symbolic_inference_bytes(
                tier, tok_dims, sdims, replica_cm.max_openings, regime);
            std::cout << "[archzkp_verify] mode=infer PASS tier=" << tier.tier_id
                      << " regime=" << archzkp::regime_to_string(regime.regime)
                      << " pow_bits=" << regime.pow_bits
                      << " q_pcs=" << regime.q_pcs
                      << " proof_bytes=" << sym_bytes
                      << " verify_ms=" << ms << "\n";
            return 0;
        }

        if (mode == "batch") {
            const std::string& eff_batch_proof =
                !batch_proof_path.empty() ? batch_proof_path : infer_proof_path;
            if (replica_cm_path.empty() || eff_batch_proof.empty() || tok_path.empty() ||
                batch_manifest_path.empty() || !has_expected_digest) {
                print_usage(argv[0]);
                return 2;
            }
            const auto replica_cm = archzkp::PublicStaticCommitment::load_from_file(replica_cm_path);
            const auto tok = archzkp::TokenizerSpec::load_from_file(tok_path);
            const auto tier = archzkp::TierConfig::get(replica_cm.tier_id);
            const auto regime = make_regime(replica_cm);
            const auto requests = load_batch_manifest(batch_manifest_path);
            const auto tok_dims = archzkp::TokenizerDims::from_v_tok(tok.V_tok, tok.D);
            std::vector<archzkp::SessionDims> batch_sdims;
            batch_sdims.reserve(requests.size());
            for (const auto& req : requests) {
                batch_sdims.push_back(archzkp::SessionDims::compute(
                    static_cast<uint32_t>(req.prompt.size()),
                    static_cast<uint32_t>(req.response.size()),
                    tier.T_max));
            }
            const auto proof = archzkp::BatchInferenceProof::load_from_file(
                eff_batch_proof, tier, tok_dims, batch_sdims, replica_cm.max_openings, regime);

            const auto t0 = std::chrono::steady_clock::now();
            archzkp::verify_inference_batch(
                expected_digest, replica_cm, tok, requests, proof, regime);
            const auto t1 = std::chrono::steady_clock::now();
            const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            const size_t sym_bytes = archzkp::compute_symbolic_batch_inference_bytes(
                tier, tok_dims, batch_sdims, replica_cm.max_openings, regime);
            std::cout << "[archzkp_verify] mode=batch PASS tier=" << tier.tier_id
                      << " regime=" << archzkp::regime_to_string(regime.regime)
                      << " pow_bits=" << regime.pow_bits
                      << " q_pcs=" << regime.q_pcs
                      << " online_q_pcs=" << regime.online_q_pcs
                      << " batch_size=" << requests.size()
                      << " proof_bytes=" << sym_bytes
                      << " verify_ms=" << ms << "\n";
            return 0;
        }

        if (mode == "full-batch") {
            const std::string& eff_batch_proof =
                !batch_proof_path.empty() ? batch_proof_path : infer_proof_path;
            if (master_cm_path.empty() || setup_proof_path.empty() || replica_cm_path.empty() ||
                link_proof_path.empty() || eff_batch_proof.empty() || tok_path.empty() ||
                batch_manifest_path.empty()) {
                print_usage(argv[0]);
                return 2;
            }
            const auto master_cm = archzkp::PublicStaticCommitment::load_from_file(master_cm_path);
            const auto replica_cm = archzkp::PublicStaticCommitment::load_from_file(replica_cm_path);
            const auto tok = archzkp::TokenizerSpec::load_from_file(tok_path);
            const auto tier = archzkp::TierConfig::get(master_cm.tier_id);
            const auto regime = make_regime(master_cm);
            const auto requests = load_batch_manifest(batch_manifest_path);
            const auto tok_dims = archzkp::TokenizerDims::from_v_tok(tok.V_tok, tok.D);
            std::vector<archzkp::SessionDims> batch_sdims;
            batch_sdims.reserve(requests.size());
            for (const auto& req : requests) {
                batch_sdims.push_back(archzkp::SessionDims::compute(
                    static_cast<uint32_t>(req.prompt.size()),
                    static_cast<uint32_t>(req.response.size()),
                    tier.T_max));
            }

            const auto setup_proof = archzkp::SetupProof::load_from_file(
                setup_proof_path, tier, master_cm.max_openings, regime);
            const auto link_proof = archzkp::ReplicaLinkProof::load_from_file(
                link_proof_path, tier, master_cm.max_openings, replica_cm.max_openings, regime);
            const auto batch_proof = archzkp::BatchInferenceProof::load_from_file(
                eff_batch_proof, tier, tok_dims, batch_sdims, replica_cm.max_openings, regime);

            const auto t0 = std::chrono::steady_clock::now();
            const auto rep_digest = archzkp::verify_full_chain_batch(
                master_cm, setup_proof, replica_cm, link_proof, tok, requests,
                batch_proof, regime, has_expected_digest ? &expected_digest : nullptr);
            const auto t1 = std::chrono::steady_clock::now();
            const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            const size_t sym_bytes = archzkp::compute_symbolic_batch_inference_bytes(
                tier, tok_dims, batch_sdims, replica_cm.max_openings, regime);
            std::cout << "[archzkp_verify] mode=full-batch PASS tier=" << tier.tier_id
                      << " regime=" << archzkp::regime_to_string(regime.regime)
                      << " pow_bits=" << regime.pow_bits
                      << " q_pcs=" << regime.q_pcs
                      << " online_q_pcs=" << regime.online_q_pcs
                      << " batch_size=" << requests.size()
                      << " proof_bytes=" << sym_bytes
                      << " verify_ms=" << ms
                      << " replica_digest=" << archzkp::digest256_to_hex(rep_digest) << "\n";
            return 0;
        }

        // mode == "full"
        if (master_cm_path.empty() || setup_proof_path.empty() || replica_cm_path.empty() ||
            link_proof_path.empty() || infer_proof_path.empty() || tok_path.empty() ||
            prompt_csv.empty() || response_csv.empty() || !has_max_new || !has_nonce) {
            print_usage(argv[0]);
            return 2;
        }
        const auto master_cm = archzkp::PublicStaticCommitment::load_from_file(master_cm_path);
        const auto replica_cm = archzkp::PublicStaticCommitment::load_from_file(replica_cm_path);
        const auto tok = archzkp::TokenizerSpec::load_from_file(tok_path);
        const auto tier = archzkp::TierConfig::get(master_cm.tier_id);
        const auto regime = make_regime(master_cm);
        const auto prompt = parse_id_list(prompt_csv, "--prompt-ids");
        const auto response = parse_id_list(response_csv, "--response-ids");
        const auto tok_dims = archzkp::TokenizerDims::from_v_tok(tok.V_tok, tok.D);
        const auto sdims = archzkp::SessionDims::compute(
            static_cast<uint32_t>(prompt.size()), static_cast<uint32_t>(response.size()), tier.T_max);

        const auto setup_proof = archzkp::SetupProof::load_from_file(
            setup_proof_path, tier, master_cm.max_openings, regime);
        const auto link_proof = archzkp::ReplicaLinkProof::load_from_file(
            link_proof_path, tier, master_cm.max_openings, replica_cm.max_openings, regime);
        const auto infer_proof = archzkp::InferenceProof::load_from_file(
            infer_proof_path, tier, tok_dims, sdims, replica_cm.max_openings, regime);

        const auto t0 = std::chrono::steady_clock::now();
        const auto rep_digest = archzkp::verify_full_chain(
            master_cm, setup_proof, replica_cm, link_proof, tok, prompt, response,
            max_new_tokens, client_nonce, infer_proof, regime,
            has_expected_digest ? &expected_digest : nullptr);
        const auto t1 = std::chrono::steady_clock::now();
        const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        std::cout << "[archzkp_verify] mode=full PASS tier=" << tier.tier_id
                  << " regime=" << archzkp::regime_to_string(regime.regime)
                  << " pow_bits=" << regime.pow_bits
                  << " q_pcs=" << regime.q_pcs
                  << " verify_ms=" << ms
                  << " replica_digest=" << archzkp::digest256_to_hex(rep_digest) << "\n";
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "[archzkp_verify] FAIL: " << ex.what() << "\n";
        return 1;
    }
}
