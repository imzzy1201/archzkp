#include "archzkp/vm/vm.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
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
        << "Usage: " << prog << " --model <file.azkp_model> --tokenizer <file.azkp_tok>\n"
        << "       (--prompt-ids <id0,id1,...> | --prompt-file <path>)\n"
        << "       [--max-new-tokens <N>] [--backend imma|cuda|cpu]\n"
        << "       [--regime ca|d3|johnson] [--max-seq-len <N>] [--warmup <N>]\n"
        << "       [--async-job-json <path>] [--dump-witness-bin <path>]\n"
        << "       [--no-validate]\n";
}

uint32_t parse_u32_strict(const std::string& raw, const char* context) {
    if (raw.empty()) {
        throw std::invalid_argument(std::string("Empty unsigned integer for ") + context);
    }
    uint64_t val = 0ULL;
    for (char ch : raw) {
        if (ch < '0' || ch > '9') {
            throw std::invalid_argument(std::string("Invalid unsigned integer '") + raw + "' for " + context);
        }
        val = val * 10ULL + static_cast<uint64_t>(ch - '0');
        if (val > 0xFFFFFFFFULL) {
            throw std::invalid_argument(std::string("Unsigned 32-bit overflow '") + raw + "' for " + context);
        }
    }
    return static_cast<uint32_t>(val);
}

std::vector<uint32_t> parse_id_list(const std::string& raw) {
    // Strip optional outer whitespace and optional JSON array brackets [...]
    size_t b = 0;
    size_t e = raw.size();
    while (b < e && std::isspace(static_cast<unsigned char>(raw[b]))) ++b;
    while (e > b && std::isspace(static_cast<unsigned char>(raw[e - 1]))) --e;
    if (b < e && raw[b] == '[' && raw[e - 1] == ']') {
        ++b;
        --e;
    }

    std::vector<uint32_t> ids;
    std::string token;
    auto flush = [&]() {
        if (!token.empty()) {
            ids.push_back(parse_u32_strict(token, "--prompt-ids"));
            token.clear();
        }
    };
    for (size_t i = b; i < e; ++i) {
        const char ch = raw[i];
        if (ch == ',' || std::isspace(static_cast<unsigned char>(ch))) {
            flush();
        } else if (ch >= '0' && ch <= '9') {
            token.push_back(ch);
        } else {
            throw std::invalid_argument(
                std::string("Invalid character '") + ch + "' in token ID list (expected non-negative u32 IDs)");
        }
    }
    flush();
    return ids;
}

std::string json_escape(const std::string& s) {
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char uc : s) {
        if (uc == '\\') out += "\\\\";
        else if (uc == '"') out += "\\\"";
        else if (uc == '\b') out += "\\b";
        else if (uc == '\f') out += "\\f";
        else if (uc == '\n') out += "\\n";
        else if (uc == '\r') out += "\\r";
        else if (uc == '\t') out += "\\t";
        else if (uc < 0x20U) {
            out += "\\u00";
            out.push_back(kHex[(uc >> 4U) & 0x0FU]);
            out.push_back(kHex[uc & 0x0FU]);
        } else {
            out.push_back(static_cast<char>(uc));
        }
    }
    return out;
}

void write_witness_dump(
    const std::string& path,
    const archzkp::StaticModelBundle& model,
    const archzkp::TokenizerSpec& tok,
    const archzkp::BatchWitnessBus& bus) {
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs) {
        throw std::runtime_error("Failed to open witness dump file: " + path);
    }
    const uint32_t hdr[7] = {
        bus.T,
        model.tier.S_cap,
        model.tier.D,
        tok.V_pad,
        bus.P_len,
        bus.R_len,
        bus.has_aux_tables ? 1U : 0U,
    };
    ofs.write(reinterpret_cast<const char*>(hdr), sizeof(hdr));
    ofs.write(reinterpret_cast<const char*>(bus.X.data()),
              static_cast<std::streamsize>(bus.X.size() * sizeof(int32_t)));
    ofs.write(reinterpret_cast<const char*>(bus.Z_logit.data()),
              static_cast<std::streamsize>(bus.Z_logit.size() * sizeof(int32_t)));
    ofs.write(reinterpret_cast<const char*>(bus.delta_greedy.data()),
              static_cast<std::streamsize>(bus.delta_greedy.size() * sizeof(int64_t)));
    if (bus.has_aux_tables) {
        auto write_vec = [&](const auto& v) {
            const uint64_t n = static_cast<uint64_t>(v.size());
            ofs.write(reinterpret_cast<const char*>(&n), sizeof(n));
            if (n > 0) {
                ofs.write(reinterpret_cast<const char*>(v.data()),
                          static_cast<std::streamsize>(n * sizeof(v[0])));
            }
        };
        write_vec(bus.Y_emb);
        write_vec(bus.Acc_lin);
        write_vec(bus.Y_lin);
        write_vec(bus.Sigma_grp);
        write_vec(bus.r_inv);
        write_vec(bus.Y_norm);
        write_vec(bus.Y_rope);
        write_vec(bus.S_silu);
        write_vec(bus.Y_swiglu);
        write_vec(bus.S_qk);
        write_vec(bus.E_attn);
        write_vec(bus.O_attn);
    }
    if (!ofs) {
        throw std::runtime_error("Failed writing witness dump file: " + path);
    }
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

void validate_cli_io_paths(const std::vector<std::pair<const char*, std::string>>& inputs,
                           const std::vector<std::pair<const char*, std::string>>& outputs) {
    std::vector<std::pair<const char*, std::filesystem::path>> in_norm, out_norm;
    in_norm.reserve(inputs.size());
    out_norm.reserve(outputs.size());
    for (const auto& [flag, p] : inputs) in_norm.emplace_back(flag, normalize_cli_path(p));
    for (const auto& [flag, p] : outputs) out_norm.emplace_back(flag, normalize_cli_path(p));

    if (in_norm.size() >= 2 && cli_paths_alias(in_norm[0].second, in_norm[1].second)) {
        throw std::invalid_argument(std::string("Input paths ") + in_norm[0].first +
                                    " and " + in_norm[1].first + " must be distinct");
    }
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
    }
}

}  // namespace

int main(int argc, char** argv) {
    try {
        std::string model_path;
        std::string tok_path;
        std::string prompt_ids_str;
        std::string prompt_file;
        std::string backend = archzkp::cuda_vm_available() ? "imma" : "cpu";
        std::string regime_str = "ca";
        std::string async_job_json;
        std::string dump_witness_bin;
        uint32_t max_new_tokens = 16U;
        uint32_t max_seq_len = 0U;
        uint32_t warmup = 0U;
        bool do_validate = true;

        auto next_arg = [&](int& i, const char* flag) -> std::string {
            if (i + 1 >= argc) {
                throw std::invalid_argument(std::string("Missing value for ") + flag);
            }
            return std::string(argv[++i]);
        };

        for (int i = 1; i < argc; ++i) {
            std::string arg(argv[i]);
            auto split_eq = [&](const std::string& prefix, std::string& dst) -> bool {
                if (arg.rfind(prefix + "=", 0) == 0) {
                    dst = arg.substr(prefix.size() + 1);
                    return true;
                }
                return false;
            };
            std::string val;
            if (arg == "--help" || arg == "-h") {
                print_usage(argv[0]);
                return 0;
            } else if (arg == "--model") {
                model_path = next_arg(i, "--model");
            } else if (split_eq("--model", val)) {
                model_path = val;
            } else if (arg == "--tokenizer") {
                tok_path = next_arg(i, "--tokenizer");
            } else if (split_eq("--tokenizer", val)) {
                tok_path = val;
            } else if (arg == "--prompt-ids") {
                prompt_ids_str = next_arg(i, "--prompt-ids");
            } else if (split_eq("--prompt-ids", val)) {
                prompt_ids_str = val;
            } else if (arg == "--prompt-file") {
                prompt_file = next_arg(i, "--prompt-file");
            } else if (split_eq("--prompt-file", val)) {
                prompt_file = val;
            } else if (arg == "--max-new-tokens") {
                max_new_tokens = parse_u32_strict(next_arg(i, "--max-new-tokens"), "--max-new-tokens");
            } else if (split_eq("--max-new-tokens", val)) {
                max_new_tokens = parse_u32_strict(val, "--max-new-tokens");
            } else if (arg == "--backend") {
                backend = next_arg(i, "--backend");
            } else if (split_eq("--backend", val)) {
                backend = val;
            } else if (arg == "--regime") {
                regime_str = next_arg(i, "--regime");
            } else if (split_eq("--regime", val)) {
                regime_str = val;
            } else if (arg == "--max-seq-len") {
                max_seq_len = parse_u32_strict(next_arg(i, "--max-seq-len"), "--max-seq-len");
            } else if (split_eq("--max-seq-len", val)) {
                max_seq_len = parse_u32_strict(val, "--max-seq-len");
            } else if (arg == "--warmup") {
                warmup = parse_u32_strict(next_arg(i, "--warmup"), "--warmup");
            } else if (split_eq("--warmup", val)) {
                warmup = parse_u32_strict(val, "--warmup");
            } else if (arg == "--async-job-json") {
                async_job_json = next_arg(i, "--async-job-json");
            } else if (split_eq("--async-job-json", val)) {
                async_job_json = val;
            } else if (arg == "--dump-witness-bin") {
                dump_witness_bin = next_arg(i, "--dump-witness-bin");
            } else if (split_eq("--dump-witness-bin", val)) {
                dump_witness_bin = val;
            } else if (arg == "--no-validate") {
                do_validate = false;
            } else {
                throw std::invalid_argument("Unknown option: " + arg);
            }
        }

        if (model_path.empty() || tok_path.empty()) {
            print_usage(argv[0]);
            return 2;
        }
        if (prompt_ids_str.empty() && prompt_file.empty()) {
            print_usage(argv[0]);
            return 2;
        }
        {
            std::vector<std::pair<const char*, std::string>> inputs = {
                {"--model", model_path}, {"--tokenizer", tok_path}
            };
            if (!prompt_file.empty()) {
                inputs.emplace_back("--prompt-file", prompt_file);
            }
            std::vector<std::pair<const char*, std::string>> outputs;
            if (!dump_witness_bin.empty()) {
                outputs.emplace_back("--dump-witness-bin", dump_witness_bin);
            }
            if (!async_job_json.empty()) {
                outputs.emplace_back("--async-job-json", async_job_json);
            }
            validate_cli_io_paths(inputs, outputs);
        }
        if (!prompt_file.empty()) {
            std::ifstream pfs(prompt_file);
            if (!pfs) throw std::runtime_error("Failed to open prompt file: " + prompt_file);
            std::ostringstream ss;
            ss << pfs.rdbuf();
            prompt_ids_str = ss.str();
        }
        const std::vector<uint32_t> prompt = parse_id_list(prompt_ids_str);
        if (prompt.empty()) {
            throw std::invalid_argument("Parsed prompt token list is empty");
        }
        if (backend != "imma" && backend != "cuda" && backend != "cpu") {
            throw std::invalid_argument("Invalid --backend: " + backend + " (expected imma, cuda, or cpu)");
        }
        const archzkp::SecurityRegime parsed_regime = archzkp::parse_regime(regime_str);

        const auto t_load0 = std::chrono::steady_clock::now();
        const auto tok = archzkp::TokenizerSpec::load_from_file(tok_path);
        const auto model = archzkp::StaticModelBundle::load_from_file(model_path, /*use_mmap=*/true);
        if (do_validate) {
            model.validate(tok);
        } else {
            // Always validate structural/routing metadata (fast) even when skipping 24 GiB W int20 scan
            model.validate_metadata(tok);
        }
        const auto t_load1 = std::chrono::steady_clock::now();
        const double load_ms = std::chrono::duration<double, std::milli>(t_load1 - t_load0).count();

        archzkp::GenerationResult res;
        if (backend == "cpu") {
            for (uint32_t w = 0; w < warmup; ++w) {
                (void)archzkp::generate_greedy_cpu(model, tok, prompt, max_new_tokens);
            }
            res = archzkp::generate_greedy_cpu(model, tok, prompt, max_new_tokens);
            if (!dump_witness_bin.empty()) {
                const auto bus = archzkp::run_batch_witness_cpu(model, tok, prompt, res.response_tokens, max_new_tokens, true);
                write_witness_dump(dump_witness_bin, model, tok, bus);
            }
        } else {
            const uint64_t needed_seq64 = std::min<uint64_t>(
                static_cast<uint64_t>(prompt.size()) + static_cast<uint64_t>(max_new_tokens),
                static_cast<uint64_t>(model.tier.T_max));
            const uint64_t padded_t64 = archzkp::next_pow2_u64(needed_seq64 < 2ULL ? 2ULL : needed_seq64);
            const uint32_t padded_t = static_cast<uint32_t>(
                std::min<uint64_t>(padded_t64, static_cast<uint64_t>(model.tier.T_max)));
            const uint32_t engine_seq = (max_seq_len > 0U)
                                            ? std::min<uint32_t>(model.tier.T_max, std::max<uint32_t>(max_seq_len, padded_t))
                                            : std::min<uint32_t>(model.tier.T_max, std::max<uint32_t>(padded_t, 64U));
            const auto mode = (backend == "imma")
                                  ? archzkp::CudaLinearKernelMode::PTX_IMMA_3X3
                                  : archzkp::CudaLinearKernelMode::DENSE_SCALAR;
            archzkp::CudaVmEngine engine(model, tok, engine_seq);
            for (uint32_t w = 0; w < warmup; ++w) {
                (void)engine.generate_greedy(prompt, max_new_tokens, mode, /*return_checked_logits=*/false);
            }
            res = engine.generate_greedy(prompt, max_new_tokens, mode, /*return_checked_logits=*/false);
            if (!dump_witness_bin.empty()) {
                const auto bus = engine.run_batch_witness(prompt,
                                                          res.response_tokens, max_new_tokens, mode, true);
                write_witness_dump(dump_witness_bin, model, tok, bus);
            }
        }

        std::cout << "tier=" << model.tier.tier_id
                  << " backend=" << backend
                  << " load_ms=" << std::fixed << std::setprecision(2) << load_ms
                  << " prompt_len=" << prompt.size()
                  << " generated=" << res.response_tokens.size()
                  << " prefill_ms=" << res.prefill_ms
                  << " decode_ms=" << res.decode_ms
                  << " total_ms=" << res.total_ms
                  << " tok_per_sec=" << res.tokens_per_sec << "\n";
        std::cout << "response_ids=";
        for (size_t i = 0; i < res.response_tokens.size(); ++i) {
            if (i > 0) std::cout << ",";
            std::cout << res.response_tokens[i];
        }
        std::cout << "\n";

        if (!async_job_json.empty()) {
            std::ofstream jfs(async_job_json, std::ios::trunc);
            if (!jfs) {
                throw std::runtime_error("Failed to open async job JSON for writing: " + async_job_json);
            }
            jfs << "{\n"
                << "  \"protocol_version\": \"" << archzkp::PROTOCOL_VERSION << "\",\n"
                << "  \"tier_id\": \"" << model.tier.tier_id << "\",\n"
                << "  \"regime\": \"" << archzkp::regime_to_string(parsed_regime) << "\",\n"
                << "  \"backend\": \"" << backend << "\",\n"
                << "  \"model_path\": \"" << json_escape(model_path) << "\",\n"
                << "  \"tokenizer_path\": \"" << json_escape(tok_path) << "\",\n"
                << "  \"max_new_tokens\": " << max_new_tokens << ",\n"
                << "  \"prompt_ids\": [";
            for (size_t i = 0; i < prompt.size(); ++i) {
                if (i > 0) jfs << ", ";
                jfs << prompt[i];
            }
            jfs << "],\n  \"response_ids\": [";
            for (size_t i = 0; i < res.response_tokens.size(); ++i) {
                if (i > 0) jfs << ", ";
                jfs << res.response_tokens[i];
            }
            jfs << "],\n"
                << "  \"prefill_ms\": " << std::fixed << std::setprecision(4) << res.prefill_ms << ",\n"
                << "  \"decode_ms\": " << res.decode_ms << ",\n"
                << "  \"total_ms\": " << res.total_ms << ",\n"
                << "  \"tokens_per_sec\": " << res.tokens_per_sec << "\n"
                << "}\n";
        }
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "[ERROR] " << ex.what() << "\n";
        return 1;
    }
}
