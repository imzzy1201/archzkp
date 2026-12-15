#include "archzkp/vm/vm.hpp"
#include "archzkp/pools/setup_link.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstring>
#include <fstream>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <unordered_map>

#ifdef _OPENMP
#include <omp.h>
#endif

#if defined(__linux__)
#include <cerrno>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace archzkp {

namespace {

struct ValidatedWeightShards {
    const uint8_t* data;
    size_t size;
    std::vector<Digest256> digests;
};

struct WeightMappingDeleter {
    struct Cache {
        std::mutex mutex;
        std::shared_ptr<const ValidatedWeightShards> shards;
    };
    std::shared_ptr<Cache> cache = std::make_shared<Cache>();

    void operator()(StaticModelBundle::WPackedMmapBacking* mapping) const noexcept { delete mapping; }
};

WeightMappingDeleter::Cache* mapped_weight_cache(const StaticModelBundle& model) noexcept {
    if (!model.W_packed.empty()) return nullptr;
    const auto* owner = std::get_deleter<WeightMappingDeleter>(model.w_packed_mmap_);
    return owner ? owner->cache.get() : nullptr;
}

std::mutex& static_digest_mutex() {
    static std::mutex mutex;
    return mutex;
}

bool valid_packed_int20(const uint8_t* last) noexcept {
    const uint8_t high = *last;
    const bool sign_extended = (high <= 0x07) | (high >= 0xf8);
    const bool excluded_minimum = (high == 0xf8) & ((last[-2] | last[-1]) == 0);
    return sign_extended & !excluded_minimum;
}

// Self-contained RFC 7693 BLAKE2b-256 with 16-byte personalization (matches hashlib.blake2b(digest_size=32, person=...))
struct Blake2b256Person {
    uint64_t h[8];
    uint64_t t[2];
    uint8_t  buf[128];
    size_t   buflen;

    static constexpr uint64_t IV[8] = {
        0x6a09e667f3bcc908ULL, 0xbb67ae8584caa73bULL,
        0x3c6ef372fe94f82bULL, 0xa54ff53a5f1d36f1ULL,
        0x510e527fade682d1ULL, 0x9b05688c2b3e6c1fULL,
        0x1f83d9abfb41bd6bULL, 0x5be0cd19137e2179ULL,
    };

    static inline uint64_t rotr64(uint64_t w, unsigned c) noexcept {
        return (w >> c) | (w << (64U - c));
    }

    static inline uint64_t load64_le(const uint8_t* p) noexcept {
        uint64_t v = 0;
        for (int i = 0; i < 8; ++i) v |= static_cast<uint64_t>(p[i]) << (8 * i);
        return v;
    }

    static inline void store64_le(uint8_t* p, uint64_t v) noexcept {
        for (int i = 0; i < 8; ++i) p[i] = static_cast<uint8_t>((v >> (8 * i)) & 0xFFULL);
    }

    void init(const char* person, size_t person_len) noexcept {
        uint8_t p16[16];
        std::memset(p16, 0, sizeof(p16));
        const size_t n = std::min<size_t>(person_len, 16);
        if (n > 0) std::memcpy(p16, person, n);
        for (int i = 0; i < 8; ++i) h[i] = IV[i];
        h[0] ^= 0x01010020ULL;  // outlen=32, keylen=0, fanout=1, depth=1
        h[6] ^= load64_le(p16);
        h[7] ^= load64_le(p16 + 8);
        t[0] = 0;
        t[1] = 0;
        buflen = 0;
    }

    void compress(const uint8_t block[128], bool last) noexcept {
        static constexpr uint8_t SIGMA[12][16] = {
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
        uint64_t m[16];
        for (int i = 0; i < 16; ++i) m[i] = load64_le(block + i * 8);
        uint64_t v[16];
        for (int i = 0; i < 8; ++i) {
            v[i] = h[i];
            v[i + 8] = IV[i];
        }
        v[12] ^= t[0];
        v[13] ^= t[1];
        if (last) v[14] = ~v[14];

        auto G = [&](int r, int i, uint64_t& a, uint64_t& b, uint64_t& c, uint64_t& d) {
            a = a + b + m[SIGMA[r][2 * i]];
            d = rotr64(d ^ a, 32U);
            c = c + d;
            b = rotr64(b ^ c, 24U);
            a = a + b + m[SIGMA[r][2 * i + 1]];
            d = rotr64(d ^ a, 16U);
            c = c + d;
            b = rotr64(b ^ c, 63U);
        };
        for (int r = 0; r < 12; ++r) {
            G(r, 0, v[0], v[4], v[8], v[12]);
            G(r, 1, v[1], v[5], v[9], v[13]);
            G(r, 2, v[2], v[6], v[10], v[14]);
            G(r, 3, v[3], v[7], v[11], v[15]);
            G(r, 4, v[0], v[5], v[10], v[15]);
            G(r, 5, v[1], v[6], v[11], v[12]);
            G(r, 6, v[2], v[7], v[8], v[13]);
            G(r, 7, v[3], v[4], v[9], v[14]);
        }
        for (int i = 0; i < 8; ++i) h[i] ^= v[i] ^ v[i + 8];
    }

    void update(const uint8_t* data, size_t len) noexcept {
        size_t off = 0;
        while (off < len) {
            if (buflen == 128) {
                t[0] += 128ULL;
                if (t[0] < 128ULL) t[1] += 1ULL;
                compress(buf, false);
                buflen = 0;
            }
            const size_t take = std::min<size_t>(128 - buflen, len - off);
            std::memcpy(buf + buflen, data + off, take);
            buflen += take;
            off += take;
        }
    }

    Digest256 finalize() noexcept {
        t[0] += static_cast<uint64_t>(buflen);
        if (t[0] < static_cast<uint64_t>(buflen)) t[1] += 1ULL;
        if (buflen < 128) std::memset(buf + buflen, 0, 128 - buflen);
        compress(buf, true);
        Digest256 out{};
        for (int i = 0; i < 4; ++i) store64_le(out.data() + i * 8, h[i]);
        return out;
    }
};

void read_exact(std::ifstream& ifs, void* dst, size_t nbytes, const char* what) {
    if (nbytes == 0) return;
    ifs.read(reinterpret_cast<char*>(dst), static_cast<std::streamsize>(nbytes));
    if (!ifs || static_cast<size_t>(ifs.gcount()) != nbytes) {
        throw std::runtime_error(std::string("Unexpected EOF while reading ") + what);
    }
}

uint8_t read_u8_stream(std::ifstream& ifs, const char* what) {
    uint8_t v = 0;
    read_exact(ifs, &v, 1, what);
    return v;
}

uint32_t read_u32_le_stream(std::ifstream& ifs, const char* what) {
    uint8_t b[4];
    read_exact(ifs, b, 4, what);
    return static_cast<uint32_t>(b[0]) |
           (static_cast<uint32_t>(b[1]) << 8U) |
           (static_cast<uint32_t>(b[2]) << 16U) |
           (static_cast<uint32_t>(b[3]) << 24U);
}

uint64_t read_u64_le_stream(std::ifstream& ifs, const char* what) {
    uint8_t b[8];
    read_exact(ifs, b, 8, what);
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i) {
        v |= static_cast<uint64_t>(b[i]) << (8 * i);
    }
    return v;
}

std::string read_string_stream(std::ifstream& ifs, const char* what, size_t max_len = (1U << 20)) {
    const uint32_t n = read_u32_le_stream(ifs, what);
    if (n > max_len) {
        throw std::runtime_error(std::string("String length exceeds max for ") + what);
    }
    std::string s(n, '\0');
    if (n > 0) {
        read_exact(ifs, s.data(), n, what);
    }
    return s;
}

void read_table_header(
    std::ifstream& ifs,
    uint8_t expected_elem_code,
    uint64_t expected_num_elems,
    const std::string& name) {
    const uint8_t code = read_u8_stream(ifs, name.c_str());
    const uint64_t n = read_u64_le_stream(ifs, name.c_str());
    if (code != expected_elem_code) {
        throw std::runtime_error("Element code mismatch for table " + name);
    }
    if (n != expected_num_elems) {
        throw std::runtime_error("Element count mismatch for table " + name);
    }
}

void read_u32_table(std::ifstream& ifs, std::vector<uint32_t>& out, uint64_t n, const std::string& name) {
    read_table_header(ifs, AZKP_ELEM_U32_LE, n, name);
    out.resize(static_cast<size_t>(n));
    read_exact(ifs, out.data(), static_cast<size_t>(n) * sizeof(uint32_t), name.c_str());
}

void read_i32_table(std::ifstream& ifs, std::vector<int32_t>& out, uint64_t n, const std::string& name) {
    read_table_header(ifs, AZKP_ELEM_I32_LE, n, name);
    out.resize(static_cast<size_t>(n));
    read_exact(ifs, out.data(), static_cast<size_t>(n) * sizeof(int32_t), name.c_str());
}

void read_u64_table(std::ifstream& ifs, std::vector<uint64_t>& out, uint64_t n, const std::string& name) {
    read_table_header(ifs, AZKP_ELEM_U64_LE, n, name);
    out.resize(static_cast<size_t>(n));
    read_exact(ifs, out.data(), static_cast<size_t>(n) * sizeof(uint64_t), name.c_str());
}

void read_w_packed_table(
    std::ifstream& ifs,
    const std::string& path,
    StaticModelBundle& bundle,
    uint64_t n_elems,
    const std::string& name,
    bool use_mmap,
    uint64_t expected_file_size) {
    read_table_header(ifs, AZKP_ELEM_I24_PACKED3, n_elems, name);
    if (n_elems > static_cast<uint64_t>(std::numeric_limits<size_t>::max()) / 3ULL) {
        throw std::runtime_error("Table byte size overflow for " + name);
    }
    const size_t total_bytes = static_cast<size_t>(n_elems) * 3ULL;
    if (total_bytes == 0ULL) {
        bundle.W_packed.clear();
        bundle.w_packed_mmap_.reset();
        return;
    }
#if defined(__linux__)
    struct ScopedFd {
        int fd = -1;
        explicit ScopedFd(int f) noexcept : fd(f) {}
        ~ScopedFd() {
            if (fd >= 0) {
                ::close(fd);
            }
        }
        ScopedFd(const ScopedFd&) = delete;
        ScopedFd& operator=(const ScopedFd&) = delete;
        void close_now() noexcept {
            if (fd >= 0) {
                ::close(fd);
                fd = -1;
            }
        }
    };

    const std::streamoff raw_pos = ifs.tellg();
    if (raw_pos >= 0) {
        const uint64_t file_off = static_cast<uint64_t>(raw_pos);
        ScopedFd sfd(::open(path.c_str(), O_RDONLY));
        if (sfd.fd >= 0) {
            struct stat st{};
            if (::fstat(sfd.fd, &st) != 0 || st.st_size < 0) {
                throw std::runtime_error("Failed to stat table " + name + " from " + path);
            }
            const uint64_t st_size = static_cast<uint64_t>(st.st_size);
            if (st_size != expected_file_size) {
                throw std::runtime_error("File size changed while reading table " + name + " from " + path);
            }
            if (st_size < file_off || (st_size - file_off) < static_cast<uint64_t>(total_bytes)) {
                throw std::runtime_error("Unexpected EOF while reading table " + name + " from " + path);
            }
            if (use_mmap) {
                const long page_sz_raw = ::sysconf(_SC_PAGESIZE);
                const size_t page_sz = (page_sz_raw > 0) ? static_cast<size_t>(page_sz_raw) : 4096ULL;
                const uint64_t aligned_off = file_off & ~(static_cast<uint64_t>(page_sz) - 1ULL);
                const size_t delta = static_cast<size_t>(file_off - aligned_off);
                if (delta > std::numeric_limits<size_t>::max() - total_bytes) {
                    throw std::runtime_error("Mapping length overflow for table " + name + " from " + path);
                }
                const size_t map_len = delta + total_bytes;
                // Allocate RAII owner BEFORE ::mmap so std::bad_alloc can never leak a mapping.
                WeightMappingDeleter deleter;
                auto backing = std::shared_ptr<StaticModelBundle::WPackedMmapBacking>(
                    new StaticModelBundle::WPackedMmapBacking, std::move(deleter));
                void* map_base = ::mmap(
                    nullptr, map_len, PROT_READ, MAP_PRIVATE, sfd.fd, static_cast<off_t>(aligned_off));
                sfd.close_now();
                if (map_base != MAP_FAILED) {
                    backing->map_base = map_base;
                    backing->map_len = map_len;
                    backing->data_ptr = static_cast<const uint8_t*>(map_base) + delta;
                    backing->data_len = total_bytes;
                    (void)::madvise(map_base, map_len, MADV_SEQUENTIAL);
                    bundle.w_packed_mmap_ = std::move(backing);
                    bundle.W_packed.clear();
                    ifs.seekg(static_cast<std::streamoff>(file_off + total_bytes), std::ios::beg);
                    if (!ifs) {
                        throw std::runtime_error("Failed seeking past mmap W table in " + path);
                    }
                    return;
                }
            } else {
                (void)::posix_fadvise(
                    sfd.fd, static_cast<off_t>(file_off), static_cast<off_t>(total_bytes), POSIX_FADV_SEQUENTIAL);
                bundle.W_packed.resize(total_bytes);
                constexpr size_t kStripe = 64ULL * 1024ULL * 1024ULL;
                const size_t n_stripes = (total_bytes + kStripe - 1ULL) / kStripe;
                std::atomic<int> io_err{0};
                uint8_t* dst_base = bundle.W_packed.data();
                const int raw_fd = sfd.fd;
#ifdef _OPENMP
                const int max_t = omp_get_max_threads();
                const int n_threads = static_cast<int>(std::min<size_t>(
                    static_cast<size_t>(max_t > 0 ? max_t : 1),
                    std::min<size_t>(n_stripes, 16ULL)));
#pragma omp parallel for schedule(dynamic, 1) num_threads(n_threads) if (n_stripes > 1ULL && n_threads > 1)
#endif
                for (int64_t s_i = 0; s_i < static_cast<int64_t>(n_stripes); ++s_i) {
                    if (io_err.load(std::memory_order_relaxed) != 0) continue;
                    const size_t off = static_cast<size_t>(s_i) * kStripe;
                    const size_t want = std::min<size_t>(kStripe, total_bytes - off);
                    size_t got = 0;
                    while (got < want) {
                        const ssize_t rc = ::pread(
                            raw_fd, dst_base + off + got, want - got, static_cast<off_t>(file_off + off + got));
                        if (rc > 0) {
                            got += static_cast<size_t>(rc);
                        } else if (rc < 0 && errno == EINTR) {
                            continue;
                        } else {
                            io_err.store(1, std::memory_order_relaxed);
                            break;
                        }
                    }
                }
                sfd.close_now();
                if (io_err.load(std::memory_order_relaxed) != 0) {
                    throw std::runtime_error("Parallel pread failed while reading table " + name + " from " + path);
                }
                ifs.seekg(static_cast<std::streamoff>(file_off + total_bytes), std::ios::beg);
                if (!ifs) {
                    throw std::runtime_error("Failed seeking past W table in " + path);
                }
                return;
            }
        }
    }
#else
    (void)path;
    (void)use_mmap;
    (void)expected_file_size;
#endif
    bundle.W_packed.resize(total_bytes);
    // Stream in 64 MiB chunks to stay clean across 24 GiB 8B models
    const size_t chunk = 64ULL * 1024ULL * 1024ULL;
    size_t off = 0;
    while (off < total_bytes) {
        const size_t step = std::min(chunk, total_bytes - off);
        read_exact(ifs, bundle.W_packed.data() + off, step, name.c_str());
        off += step;
    }
}

void check_bool_vec(const std::vector<uint32_t>& v, const char* name) {
    for (uint32_t x : v) {
        if (x != 0U && x != 1U) {
            throw std::runtime_error(std::string("Non-boolean value in ") + name);
        }
    }
}

}  // namespace

// ============================================================================
// 1. TokenizerSpec
// ============================================================================

TokenizerSpec TokenizerSpec::load_from_file(const std::string& path) {
    const auto raw = BinaryReader::load_file_bounded(path, 64ULL * 1024ULL * 1024ULL);
    BinaryReader r(raw);
    r.expect_fixed_magic(AZKP_TOK_MAGIC);

    TokenizerSpec tok;
    tok.V_tok = r.read_u32_le();
    tok.D     = r.read_u32_le();
    tok.B_tok = r.read_u32_le();
    tok.B_V   = r.read_u32_le();
    tok.V_pad = r.read_u32_le();

    const auto dims = TokenizerDims::from_v_tok(tok.V_tok, tok.D);
    if (tok.V_tok < 2U || tok.B_tok != dims.B_tok || tok.B_V != dims.B_V || tok.V_pad != dims.V_pad) {
        throw std::runtime_error("Inconsistent TokenizerSpec dimensions in " + path);
    }

    auto valid_span = r.read_bytes(tok.V_pad);
    auto eos_span   = r.read_bytes(tok.V_pad);
    auto dig_span   = r.read_bytes(32);
    if (!r.eof()) {
        throw std::runtime_error("Trailing bytes in TokenizerSpec file: " + path);
    }

    tok.valid_vocab.assign(valid_span.begin(), valid_span.end());
    tok.is_eos.assign(eos_span.begin(), eos_span.end());
    std::memcpy(tok.tokenizer_digest.data(), dig_span.data(), 32);

    uint32_t n_valid = 0;
    uint32_t n_eos = 0;
    for (uint32_t i = 0; i < tok.V_pad; ++i) {
        const uint8_t vv = tok.valid_vocab[i];
        const uint8_t ee = tok.is_eos[i];
        if ((vv != 0U && vv != 1U) || (ee != 0U && ee != 1U)) {
            throw std::runtime_error("Non-boolean bitmap entry in TokenizerSpec");
        }
        if (i >= tok.V_tok && (vv != 0U || ee != 0U)) {
            throw std::runtime_error("Non-zero padding bitmap entry in TokenizerSpec");
        }
        if (ee == 1U && vv != 1U) {
            throw std::runtime_error("EOS token marked invalid in TokenizerSpec");
        }
        n_valid += vv;
        n_eos += ee;
    }
    if (n_eos == 0U || n_valid <= n_eos) {
        throw std::runtime_error("TokenizerSpec requires >= 1 EOS and >= 1 non-EOS valid token");
    }
    if (tok.compute_digest() != tok.tokenizer_digest) {
        throw std::runtime_error("TokenizerSpec digest mismatch in " + path);
    }
    return tok;
}

Digest256 TokenizerSpec::compute_digest() const {
    if (V_pad == 0U || (V_pad % 8U) != 0U || valid_vocab.size() != V_pad || is_eos.size() != V_pad) {
        throw std::runtime_error("Invalid TokenizerSpec sizes for compute_digest");
    }
    Blake2b256Person st;
    st.init("ARCHZKP_TOK_V1", 14);
    const uint64_t hdr[5] = {
        static_cast<uint64_t>(V_tok),
        static_cast<uint64_t>(D),
        static_cast<uint64_t>(B_tok),
        static_cast<uint64_t>(B_V),
        static_cast<uint64_t>(V_pad),
    };
    uint8_t le8[8];
    for (uint64_t v : hdr) {
        Blake2b256Person::store64_le(le8, v);
        st.update(le8, 8);
    }
    const size_t packed_bytes = static_cast<size_t>(V_pad) / 8ULL;
    std::vector<uint8_t> packed(packed_bytes);
    auto pack_bits_le = [&](const std::vector<uint8_t>& bits) {
        const uint8_t* p = bits.data();
        uint8_t bad = 0U;
        for (size_t bi = 0; bi < packed_bytes; ++bi) {
            const uint8_t b0 = p[8 * bi + 0], b1 = p[8 * bi + 1],
                          b2 = p[8 * bi + 2], b3 = p[8 * bi + 3],
                          b4 = p[8 * bi + 4], b5 = p[8 * bi + 5],
                          b6 = p[8 * bi + 6], b7 = p[8 * bi + 7];
            bad |= static_cast<uint8_t>((b0 | b1 | b2 | b3 | b4 | b5 | b6 | b7) & 0xFEU);
            packed[bi] = static_cast<uint8_t>(
                b0 | (b1 << 1U) | (b2 << 2U) | (b3 << 3U) |
                (b4 << 4U) | (b5 << 5U) | (b6 << 6U) | (b7 << 7U));
        }
        if (bad != 0U) {
            throw std::runtime_error("TokenizerSpec bitmap entry must be 0 or 1");
        }
        st.update(packed.data(), packed.size());
    };
    pack_bits_le(valid_vocab);
    pack_bits_le(is_eos);
    return st.finalize();
}

void TokenizerSpec::validate_for_tier(const TierConfig& tier) const {
    if (D != tier.D) {
        throw std::runtime_error("Tokenizer D does not match tier D");
    }
    const auto dims = TokenizerDims::from_v_tok(V_tok, D);
    if (V_tok < 2U || B_tok != dims.B_tok || B_V != dims.B_V || V_pad != dims.V_pad ||
        valid_vocab.size() != V_pad || is_eos.size() != V_pad) {
        throw std::runtime_error("Inconsistent TokenizerSpec dimensions");
    }
    if (!(tier.S_cap > 1U + B_V)) {
        throw std::runtime_error("Tier S_cap must exceed 1 + B_V");
    }
    if (!(B_tok < tier.R_cap)) {
        throw std::runtime_error("Tokenizer B_tok must be < tier R_cap");
    }
    if (compute_digest() != tokenizer_digest) {
        throw std::runtime_error("TokenizerSpec digest does not match tokenizer contents");
    }
}

void TokenizerSpec::validate_online_io(
    const std::vector<uint32_t>& prompt,
    const std::vector<uint32_t>& response,
    uint32_t max_new_tokens,
    const TierConfig& tier) const {
    validate_for_tier(tier);
    if (prompt.empty()) {
        throw std::invalid_argument("Prompt must be non-empty");
    }
    if (max_new_tokens < 1U) {
        throw std::invalid_argument("max_new_tokens must be >= 1");
    }
    const size_t p_len = prompt.size();
    const size_t r_len = response.size();
    if (r_len < 1U || r_len > max_new_tokens) {
        throw std::invalid_argument("Response length outside [1, max_new_tokens]");
    }
    if (p_len + r_len > tier.T_max) {
        throw std::invalid_argument("prompt_len + response_len exceeds tier T_max");
    }
    for (uint32_t tid : prompt) {
        if (tid >= V_tok || valid_vocab[tid] != 1U) {
            throw std::invalid_argument("Invalid prompt token ID");
        }
    }
    for (size_t i = 0; i < r_len; ++i) {
        const uint32_t tid = response[i];
        if (tid >= V_tok || valid_vocab[tid] != 1U) {
            throw std::invalid_argument("Invalid response token ID");
        }
        if (i + 1 < r_len && is_eos[tid] != 0U) {
            throw std::invalid_argument("Premature EOS token in response");
        }
    }
    const size_t eff_cap = std::min<size_t>(max_new_tokens, static_cast<size_t>(tier.T_max) - p_len);
    if (r_len < eff_cap && is_eos[response.back()] != 1U) {
        throw std::invalid_argument("Early stop response must terminate with EOS token");
    }
}

uint32_t TokenizerSpec::greedy_select_token(const int32_t* logits_v_pad) const {
    int64_t best_val = std::numeric_limits<int64_t>::min();
    uint32_t best_id = 0U;
    bool found = false;
    for (uint32_t v = 0; v < V_pad; ++v) {
        if (valid_vocab[v] == 1U) {
            const int64_t sc = static_cast<int64_t>(logits_v_pad[v]);
            if (!found || sc > best_val) {
                best_val = sc;
                best_id = v;
                found = true;
            }
        }
    }
    if (!found) {
        throw std::runtime_error("No valid vocabulary tokens in greedy_select_token");
    }
    return best_id;
}

// ============================================================================
// 2. StaticModelBundle Loading & Full Phase-1 Validation
// ============================================================================

StaticModelBundle StaticModelBundle::load_from_file(const std::string& path, bool use_mmap) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        throw std::runtime_error("Failed to open .azkp_model file: " + path);
    }
    const std::streamoff raw_file_size = ifs.tellg();
    if (raw_file_size < 48) {
        throw std::runtime_error("Truncated .azkp_model file: " + path);
    }
    const uint64_t file_size = static_cast<uint64_t>(raw_file_size);
    ifs.seekg(0, std::ios::beg);

    char magic[8];
    read_exact(ifs, magic, 8, "AZKPMDL1 magic");
    if (std::memcmp(magic, AZKP_MODEL_MAGIC, 8) != 0) {
        throw std::runtime_error("Invalid .azkp_model magic in " + path);
    }

    StaticModelBundle b;
    b.protocol_version = read_string_stream(ifs, "protocol_version");
    if (b.protocol_version != PROTOCOL_VERSION) {
        throw std::runtime_error("Unsupported protocol_version: " + b.protocol_version);
    }
    const std::string tier_id = read_string_stream(ifs, "tier_id");
    b.tier = TierConfig::get(tier_id);
    read_exact(ifs, b.tokenizer_digest.data(), 32, "tokenizer_digest");

    const auto schema = build_static_table_schema(b.tier);
    if (schema.size() != NUM_STATIC_TABLES) {
        throw std::runtime_error("Internal schema mismatch");
    }

    // Verify exact file byte size BEFORE allocating any giant W_packed buffer (prevents 24 GiB OOM DoS)
    const uint64_t header_pos = static_cast<uint64_t>(ifs.tellg());
    uint64_t expected_payload = 0ULL;
    for (const auto& desc : schema) {
        uint64_t elem_bytes = 4ULL;
        if (desc.name == "W") {
            elem_bytes = 3ULL;
        } else if (desc.name == "eps_scaled" || desc.name == "num_scale") {
            elem_bytes = 8ULL;
        }
        expected_payload += 9ULL + desc.num_elems * elem_bytes;
    }
    if (file_size < header_pos || (file_size - header_pos) != expected_payload) {
        throw std::runtime_error("Truncated or oversized .azkp_model payload in " + path);
    }

    // Read all 44 tables in exact build_static_table_schema(tier) order
    size_t idx = 0;
    auto expect_name = [&](const char* expected) -> uint64_t {
        if (schema[idx].name != expected) {
            throw std::runtime_error("Schema order mismatch at " + std::string(expected));
        }
        return schema[idx++].num_elems;
    };

    read_u32_table(ifs, b.active_drawer, expect_name("active_drawer"), "active_drawer");
    read_w_packed_table(ifs, path, b, expect_name("W"), "W", use_mmap, file_size);
    read_u32_table(ifs, b.is_real_emb, expect_name("is_real_emb"), "is_real_emb");
    read_u32_table(ifs, b.dst_emb, expect_name("dst_emb"), "dst_emb");
    read_u32_table(ifs, b.emb_base, expect_name("emb_base"), "emb_base");
    read_u32_table(ifs, b.is_real_mm, expect_name("is_real_mm"), "is_real_mm");
    read_u32_table(ifs, b.src_X, expect_name("src_X"), "src_X");
    read_u32_table(ifs, b.acc_slot, expect_name("acc_slot"), "acc_slot");
    read_u32_table(ifs, b.wid, expect_name("wid"), "wid");
    read_u32_table(ifs, b.is_real_lin, expect_name("is_real_lin"), "is_real_lin");
    read_u32_table(ifs, b.dst_lin, expect_name("dst_lin"), "dst_lin");
    read_u32_table(ifs, b.res_en, expect_name("res_en"), "res_en");
    read_u32_table(ifs, b.src_res, expect_name("src_res"), "src_res");
    read_u32_table(ifs, b.fanin_lin, expect_name("fanin_lin"), "fanin_lin");
    read_i32_table(ifs, b.beta, expect_name("beta"), "beta");
    read_u32_table(ifs, b.is_real_norm, expect_name("is_real_norm"), "is_real_norm");
    read_u32_table(ifs, b.src_norm, expect_name("src_norm"), "src_norm");
    read_u32_table(ifs, b.dst_norm, expect_name("dst_norm"), "dst_norm");
    read_u32_table(ifs, b.grp_id, expect_name("grp_id"), "grp_id");
    read_u32_table(ifs, b.valid_norm_col, expect_name("valid_norm_col"), "valid_norm_col");
    read_i32_table(ifs, b.gamma, expect_name("gamma"), "gamma");
    read_u32_table(ifs, b.b_grp, expect_name("b_grp"), "b_grp");
    read_u32_table(ifs, b.pivot_norm, expect_name("pivot_norm"), "pivot_norm");
    read_u32_table(ifs, b.count_norm, expect_name("count_norm"), "count_norm");
    read_u32_table(ifs, b.eff_dim, expect_name("eff_dim"), "eff_dim");
    read_u32_table(ifs, b.m_dim, expect_name("m_dim"), "m_dim");
    read_u64_table(ifs, b.eps_scaled, expect_name("eps_scaled"), "eps_scaled");
    read_u64_table(ifs, b.num_scale, expect_name("num_scale"), "num_scale");
    read_u32_table(ifs, b.is_real_rope, expect_name("is_real_rope"), "is_real_rope");
    read_u32_table(ifs, b.src_rope, expect_name("src_rope"), "src_rope");
    read_u32_table(ifs, b.dst_rope, expect_name("dst_rope"), "dst_rope");
    read_u32_table(ifs, b.rope_amp, expect_name("rope_amp"), "rope_amp");
    read_u32_table(ifs, b.Omega, expect_name("Omega"), "Omega");
    read_u32_table(ifs, b.is_real_swiglu, expect_name("is_real_swiglu"), "is_real_swiglu");
    read_u32_table(ifs, b.src_gate, expect_name("src_gate"), "src_gate");
    read_u32_table(ifs, b.src_up, expect_name("src_up"), "src_up");
    read_u32_table(ifs, b.dst_swiglu, expect_name("dst_swiglu"), "dst_swiglu");
    read_u32_table(ifs, b.is_real_attn, expect_name("is_real_attn"), "is_real_attn");
    read_u32_table(ifs, b.src_Q, expect_name("src_Q"), "src_Q");
    read_u32_table(ifs, b.src_K, expect_name("src_K"), "src_K");
    read_u32_table(ifs, b.src_V, expect_name("src_V"), "src_V");
    read_u32_table(ifs, b.dst_O, expect_name("dst_O"), "dst_O");
    read_u32_table(ifs, b.q_scale, expect_name("q_scale"), "q_scale");
    read_u32_table(ifs, b.W_swa, expect_name("W_swa"), "W_swa");

    if (idx != NUM_STATIC_TABLES) {
        throw std::runtime_error("Did not consume all 44 tables");
    }
    // Ensure no trailing garbage bytes
    char extra = 0;
    if (ifs.read(&extra, 1)) {
        throw std::runtime_error("Trailing bytes at end of .azkp_model: " + path);
    }
    return b;
}

void StaticModelBundle::validate_metadata(const TokenizerSpec& tok) const {
    tok.validate_for_tier(tier);
    if (tokenizer_digest != tok.tokenizer_digest) {
        throw std::runtime_error("Model tokenizer_digest does not match TokenizerSpec");
    }

    const uint32_t D = tier.D;
    ARCHZKP_CHECK(D == 16U || D == 128U);
    const auto& luts = PublicLuts::instance();

    // Check exact sizes of ALL 44 static tables BEFORE indexing into any vector
    const auto w_sp = w_packed_span();
    ARCHZKP_CHECK(active_drawer.size() == tier.S_cap);
    ARCHZKP_CHECK(w_sp.size() == static_cast<size_t>(tier.R_cap) * D * D * 3ULL);
    ARCHZKP_CHECK(is_real_emb.size() == tier.B_emb_max);
    ARCHZKP_CHECK(dst_emb.size() == tier.B_emb_max);
    ARCHZKP_CHECK(emb_base.size() == tier.B_emb_max);
    ARCHZKP_CHECK(is_real_mm.size() == tier.I_mm);
    ARCHZKP_CHECK(src_X.size() == tier.I_mm);
    ARCHZKP_CHECK(acc_slot.size() == tier.I_mm);
    ARCHZKP_CHECK(wid.size() == tier.I_mm);
    ARCHZKP_CHECK(is_real_lin.size() == tier.N_lin);
    ARCHZKP_CHECK(dst_lin.size() == tier.N_lin);
    ARCHZKP_CHECK(res_en.size() == tier.N_lin);
    ARCHZKP_CHECK(src_res.size() == tier.N_lin);
    ARCHZKP_CHECK(fanin_lin.size() == tier.N_lin);
    ARCHZKP_CHECK(beta.size() == static_cast<size_t>(tier.N_lin) * D);
    ARCHZKP_CHECK(is_real_norm.size() == tier.B_norm);
    ARCHZKP_CHECK(src_norm.size() == tier.B_norm);
    ARCHZKP_CHECK(dst_norm.size() == tier.B_norm);
    ARCHZKP_CHECK(grp_id.size() == tier.B_norm);
    ARCHZKP_CHECK(valid_norm_col.size() == static_cast<size_t>(tier.B_norm) * D);
    ARCHZKP_CHECK(gamma.size() == static_cast<size_t>(tier.B_norm) * D);
    ARCHZKP_CHECK(b_grp.size() == tier.G_norm);
    ARCHZKP_CHECK(pivot_norm.size() == tier.G_norm);
    ARCHZKP_CHECK(count_norm.size() == tier.G_norm);
    ARCHZKP_CHECK(eff_dim.size() == tier.G_norm);
    ARCHZKP_CHECK(m_dim.size() == tier.G_norm);
    ARCHZKP_CHECK(eps_scaled.size() == tier.G_norm);
    ARCHZKP_CHECK(num_scale.size() == tier.G_norm);
    ARCHZKP_CHECK(is_real_rope.size() == tier.B_rope);
    ARCHZKP_CHECK(src_rope.size() == tier.B_rope);
    ARCHZKP_CHECK(dst_rope.size() == tier.B_rope);
    ARCHZKP_CHECK(rope_amp.size() == tier.B_rope);
    ARCHZKP_CHECK(Omega.size() == static_cast<size_t>(tier.B_rope) * (D / 2U));
    ARCHZKP_CHECK(is_real_swiglu.size() == tier.B_swiglu);
    ARCHZKP_CHECK(src_gate.size() == tier.B_swiglu);
    ARCHZKP_CHECK(src_up.size() == tier.B_swiglu);
    ARCHZKP_CHECK(dst_swiglu.size() == tier.B_swiglu);
    ARCHZKP_CHECK(is_real_attn.size() == tier.B_attn);
    ARCHZKP_CHECK(src_Q.size() == tier.B_attn);
    ARCHZKP_CHECK(src_K.size() == tier.B_attn);
    ARCHZKP_CHECK(src_V.size() == tier.B_attn);
    ARCHZKP_CHECK(dst_O.size() == tier.B_attn);
    ARCHZKP_CHECK(q_scale.size() == tier.B_attn);
    ARCHZKP_CHECK(W_swa.size() == tier.B_attn);

    ARCHZKP_CHECK(active_drawer[0] == 1U);
    for (uint32_t b = 0; b < tok.B_V; ++b) {
        ARCHZKP_CHECK(active_drawer[tier.S_cap - tok.B_V + b] == 1U);
    }

    // W[0] must be identically zero
    const size_t tile_bytes = static_cast<size_t>(D) * D * 3ULL;
    for (size_t i = 0; i < tile_bytes; ++i) {
        ARCHZKP_CHECK(w_sp[i] == 0U);
    }

    check_bool_vec(active_drawer, "active_drawer");
    check_bool_vec(is_real_emb, "is_real_emb");
    check_bool_vec(is_real_mm, "is_real_mm");
    check_bool_vec(is_real_lin, "is_real_lin");
    check_bool_vec(res_en, "res_en");
    check_bool_vec(is_real_norm, "is_real_norm");
    check_bool_vec(valid_norm_col, "valid_norm_col");
    check_bool_vec(b_grp, "b_grp");
    check_bool_vec(is_real_rope, "is_real_rope");
    check_bool_vec(is_real_swiglu, "is_real_swiglu");
    check_bool_vec(is_real_attn, "is_real_attn");

    std::vector<uint32_t> write_hist(tier.S_cap, 0U);
    write_hist[0] = 1U;

    // EmbedPool checks
    for (uint32_t u = 0; u < tier.B_emb_max; ++u) {
        ARCHZKP_CHECK(dst_emb[u] >= 1U && dst_emb[u] < tier.S_cap);
        ARCHZKP_CHECK(emb_base[u] <= tier.R_cap - tok.B_tok);
        if (is_real_emb[u] == 0U) {
            ARCHZKP_CHECK(dst_emb[u] == 1U && emb_base[u] == 0U);
        } else {
            write_hist[dst_emb[u]] += 1U;
        }
    }

    // LinearPool slots & micro-ops
    std::vector<uint32_t> mm_counts(tier.N_lin, 0U);
    for (uint32_t u = 0; u < tier.N_lin; ++u) {
        ARCHZKP_CHECK(dst_lin[u] >= 1U && dst_lin[u] < tier.S_cap);
        ARCHZKP_CHECK(src_res[u] < dst_lin[u]);
        ARCHZKP_CHECK(fanin_lin[u] <= tier.F_max());
        if (res_en[u] == 0U) {
            ARCHZKP_CHECK(src_res[u] == 0U);
        } else {
            ARCHZKP_CHECK(active_drawer[src_res[u]] == 1U);
        }
        if (is_real_lin[u] == 0U) {
            ARCHZKP_CHECK(dst_lin[u] == 1U && res_en[u] == 0U && fanin_lin[u] == 0U);
            for (uint32_t c = 0; c < D; ++c) {
                ARCHZKP_CHECK(beta[static_cast<size_t>(u) * D + c] == 0);
            }
        } else {
            write_hist[dst_lin[u]] += 1U;
            for (uint32_t c = 0; c < D; ++c) {
                const int32_t bv = beta[static_cast<size_t>(u) * D + c];
                ARCHZKP_CHECK(bv >= INT24_MIN && bv <= INT24_MAX);
            }
        }
    }
    for (uint32_t i = 0; i < tier.I_mm; ++i) {
        ARCHZKP_CHECK(acc_slot[i] < tier.N_lin);
        ARCHZKP_CHECK(wid[i] < tier.R_cap);
        ARCHZKP_CHECK(src_X[i] < dst_lin[acc_slot[i]]);
        if (is_real_mm[i] == 0U) {
            ARCHZKP_CHECK(src_X[i] == 0U && acc_slot[i] == 0U && wid[i] == 0U);
        } else {
            ARCHZKP_CHECK(active_drawer[src_X[i]] == 1U);
            mm_counts[acc_slot[i]] += 1U;
        }
    }
    ARCHZKP_CHECK(mm_counts == fanin_lin);

    // RMSNorm groups & slots
    for (uint32_t g = 0; g < tier.G_norm; ++g) {
        ARCHZKP_CHECK(pivot_norm[g] >= 1U && pivot_norm[g] < tier.S_cap);
        ARCHZKP_CHECK(count_norm[g] <= tier.C_norm_max());
        ARCHZKP_CHECK(eff_dim[g] >= 1U && eff_dim[g] <= T_NORM_SCALE_MAX_DIM);
        ARCHZKP_CHECK(m_dim[g] == b_grp[g] * eff_dim[g]);
        ARCHZKP_CHECK(eps_scaled[g] >= 1ULL && eps_scaled[g] <= (1ULL << 36));
        ARCHZKP_CHECK(num_scale[g] == luts.lookup_norm_scale(eff_dim[g]));
        if (b_grp[g] == 0U) {
            ARCHZKP_CHECK(count_norm[g] == 0U && eff_dim[g] == 1U && pivot_norm[g] == 1U && eps_scaled[g] == 1ULL);
        }
    }
    std::vector<uint32_t> ns_counts(tier.G_norm, 0U);
    std::vector<uint32_t> col_counts(tier.G_norm, 0U);
    for (uint32_t u = 0; u < tier.B_norm; ++u) {
        ARCHZKP_CHECK(grp_id[u] < tier.G_norm);
        const uint32_t g = grp_id[u];
        ARCHZKP_CHECK(src_norm[u] < pivot_norm[g] && pivot_norm[g] <= dst_norm[u] && dst_norm[u] < tier.S_cap);
        if (is_real_norm[u] == 0U) {
            ARCHZKP_CHECK(b_grp[g] == 0U);
            ARCHZKP_CHECK(src_norm[u] == 0U && dst_norm[u] == 1U);
            for (uint32_t c = 0; c < D; ++c) {
                ARCHZKP_CHECK(valid_norm_col[static_cast<size_t>(u) * D + c] == 0U);
                ARCHZKP_CHECK(gamma[static_cast<size_t>(u) * D + c] == 0);
            }
        } else {
            ARCHZKP_CHECK(active_drawer[src_norm[u]] == 1U);
            ns_counts[g] += 1U;
            write_hist[dst_norm[u]] += 1U;
            for (uint32_t c = 0; c < D; ++c) {
                const uint32_t vc = valid_norm_col[static_cast<size_t>(u) * D + c];
                const int32_t gv = gamma[static_cast<size_t>(u) * D + c];
                ARCHZKP_CHECK(gv >= INT20_MIN && gv <= INT20_MAX);
                if (vc == 0U) {
                    ARCHZKP_CHECK(gv == 0);
                } else {
                    col_counts[g] += 1U;
                }
            }
        }
    }
    ARCHZKP_CHECK(ns_counts == count_norm);
    ARCHZKP_CHECK(col_counts == m_dim);

    // RoPE checks
    for (uint32_t u = 0; u < tier.B_rope; ++u) {
        ARCHZKP_CHECK(src_rope[u] < dst_rope[u] && dst_rope[u] < tier.S_cap);
        ARCHZKP_CHECK(rope_amp[u] < 65536U);
        if (is_real_rope[u] == 0U) {
            ARCHZKP_CHECK(src_rope[u] == 0U && dst_rope[u] == 1U && rope_amp[u] == 0U);
            for (uint32_t m = 0; m < D / 2U; ++m) {
                ARCHZKP_CHECK(Omega[static_cast<size_t>(u) * (D / 2U) + m] == 0U);
            }
        } else {
            ARCHZKP_CHECK(active_drawer[src_rope[u]] == 1U);
            write_hist[dst_rope[u]] += 1U;
        }
    }

    // SwiGLU checks
    for (uint32_t u = 0; u < tier.B_swiglu; ++u) {
        ARCHZKP_CHECK(src_gate[u] < dst_swiglu[u] && src_up[u] < dst_swiglu[u] && dst_swiglu[u] < tier.S_cap);
        if (is_real_swiglu[u] == 0U) {
            ARCHZKP_CHECK(src_gate[u] == 0U && src_up[u] == 0U && dst_swiglu[u] == 1U);
        } else {
            ARCHZKP_CHECK(active_drawer[src_gate[u]] == 1U && active_drawer[src_up[u]] == 1U);
            write_hist[dst_swiglu[u]] += 1U;
        }
    }

    // AttentionPool checks
    for (uint32_t h = 0; h < tier.B_attn; ++h) {
        ARCHZKP_CHECK(src_Q[h] < dst_O[h] && src_K[h] < dst_O[h] && src_V[h] < dst_O[h] && dst_O[h] < tier.S_cap);
        ARCHZKP_CHECK(q_scale[h] < 65536U);
        ARCHZKP_CHECK(W_swa[h] >= 1U && W_swa[h] <= tier.T_max);
        if (is_real_attn[h] == 0U) {
            ARCHZKP_CHECK(src_Q[h] == 0U && src_K[h] == 0U && src_V[h] == 0U && dst_O[h] == 1U &&
                          q_scale[h] == 0U && W_swa[h] == 1U);
        } else {
            ARCHZKP_CHECK(active_drawer[src_Q[h]] == 1U && active_drawer[src_K[h]] == 1U &&
                          active_drawer[src_V[h]] == 1U);
            write_hist[dst_O[h]] += 1U;
        }
    }

    // Rule 3: SSA unique writer onto active_drawer
    ARCHZKP_CHECK(write_hist == active_drawer);
}

void StaticModelBundle::validate(const TokenizerSpec& tok) const {
    validate_metadata(tok);
    // Check the signed 20-bit range with the excluded -2^19 endpoint.
    const uint32_t D = tier.D;
    const size_t total_w_elems = static_cast<size_t>(tier.R_cap) * D * D;
    const uint8_t* __restrict__ w_ptr = w_packed_span().data();
    uint8_t bad = 0U;
#ifdef _OPENMP
#pragma omp parallel for reduction(| : bad) schedule(static)
#endif
    for (int64_t i = 0; i < static_cast<int64_t>(total_w_elems); ++i) {
        bad |= static_cast<uint8_t>(!valid_packed_int20(w_ptr + static_cast<size_t>(i) * 3ULL + 2ULL));
    }
    ARCHZKP_CHECK(bad == 0U);
}

std::shared_ptr<const void> StaticModelBundle::w_packed_lifetime_owner() const {
    const auto weights = w_packed_span();
    if (weights.empty()) return {};
    if (W_packed.empty()) return {w_packed_mmap_, weights.data()};

    // W_packed is a public vector with value semantics. Retain a snapshot while
    // leaving its storage available to existing callers of the const bundle.
    auto owned = std::make_shared<const std::vector<uint8_t>>(weights.begin(), weights.end());
    return {owned, owned->data()};
}

namespace detail {

bool try_cached_static_model_digest(const StaticModelBundle& model, Digest256& digest) {
    auto* cache = mapped_weight_cache(model);
    if (!cache) return false;
    const auto weights = model.w_packed_span();
    std::shared_ptr<const ValidatedWeightShards> entry;
    {
        std::scoped_lock lock(static_digest_mutex(), cache->mutex);
        if (!model.has_canonical_static_digest || !cache->shards ||
            cache->shards->data != weights.data() || cache->shards->size != weights.size()) return false;
        entry = cache->shards;
    }
    // Copies of the bundle can share immutable weights and have different metadata.
    digest = canonical_static_model_digest_from_weight_shards(model, entry->digests);
    return true;
}

}  // namespace detail

Digest256 StaticModelBundle::validate_and_compute_static_digest(const TokenizerSpec& tok) const {
    validate_metadata(tok);
    Digest256 digest;
    if (detail::try_cached_static_model_digest(*this, digest)) {
        std::lock_guard lock(static_digest_mutex());
        cached_canonical_static_digest = digest;
        return digest;
    }
    {
        std::lock_guard lock(static_digest_mutex());
        has_canonical_static_digest = false;
    }

    const auto weights = w_packed_span();
    constexpr size_t kShardBytes = detail::kStaticWeightDigestShardBytes;
    const size_t count = weights.size() / kShardBytes + (weights.size() % kShardBytes != 0);
    std::vector<Digest256> shards(count);
    std::vector<uint8_t> invalid(count, 0);
    const auto hash_and_validate = [&](size_t shard) {
        const size_t start = shard * kShardBytes;
        const size_t end = start + std::min(kShardBytes, weights.size() - start);
        size_t last = start + (2 - start % 3);
        Blake3State hash;
        hash.init();
        uint8_t bad = 0;
        // Hash and check cache-sized pieces in order. Each weight belongs to
        // the shard containing its final byte, including weights crossing a boundary.
        constexpr size_t kPieceBytes = 16ULL << 10;
        for (size_t pos = start; pos < end;) {
            const size_t len = std::min(kPieceBytes, end - pos);
            hash.update(weights.subspan(pos, len));
            pos += len;
            for (; last < pos; last += 3) {
                bad |= static_cast<uint8_t>(!valid_packed_int20(weights.data() + last));
            }
        }
        invalid[shard] = bad;
        shards[shard] = hash.finalize_256();
    };
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (count > 1)
    for (int64_t shard = 0; shard < static_cast<int64_t>(count); ++shard) {
        hash_and_validate(static_cast<size_t>(shard));
    }
#else
    const size_t workers = std::min({count, size_t{32},
                                     static_cast<size_t>(std::max(1U, std::thread::hardware_concurrency()))});
    const auto run = [&](size_t worker) {
        for (size_t shard = worker; shard < count; shard += workers) hash_and_validate(shard);
    };
    {
        std::vector<std::jthread> threads;
        for (size_t worker = 1; worker < workers; ++worker) threads.emplace_back(run, worker);
        run(0);
    }
#endif
    ARCHZKP_CHECK(std::none_of(invalid.begin(), invalid.end(), [](uint8_t value) { return value != 0; }));

    digest = detail::canonical_static_model_digest_from_weight_shards(*this, shards);
    if (auto* cache = mapped_weight_cache(*this)) {
        auto entry = std::make_shared<const ValidatedWeightShards>(
            ValidatedWeightShards{weights.data(), weights.size(), std::move(shards)});
        std::scoped_lock lock(static_digest_mutex(), cache->mutex);
        cache->shards = std::move(entry);
        cached_canonical_static_digest = digest;
        has_canonical_static_digest = true;
    } else {
        std::lock_guard lock(static_digest_mutex());
        cached_canonical_static_digest = digest;
        has_canonical_static_digest = true;
    }
    return digest;
}

// ============================================================================
// 3. CompiledSchedule Builder (with Topological Wave Decomposition)
// ============================================================================

CompiledSchedule CompiledSchedule::build(const StaticModelBundle& m) {
    const auto& t = m.tier;
    ARCHZKP_CHECK(m.active_drawer.size() == t.S_cap);
    ARCHZKP_CHECK(m.is_real_emb.size() == t.B_emb_max && m.dst_emb.size() == t.B_emb_max);
    ARCHZKP_CHECK(m.is_real_lin.size() == t.N_lin && m.dst_lin.size() == t.N_lin &&
                  m.res_en.size() == t.N_lin && m.src_res.size() == t.N_lin);
    ARCHZKP_CHECK(m.is_real_mm.size() == t.I_mm && m.src_X.size() == t.I_mm &&
                  m.acc_slot.size() == t.I_mm && m.wid.size() == t.I_mm);
    ARCHZKP_CHECK(m.is_real_norm.size() == t.B_norm && m.src_norm.size() == t.B_norm &&
                  m.dst_norm.size() == t.B_norm && m.grp_id.size() == t.B_norm);
    ARCHZKP_CHECK(m.is_real_rope.size() == t.B_rope && m.src_rope.size() == t.B_rope &&
                  m.dst_rope.size() == t.B_rope);
    ARCHZKP_CHECK(m.is_real_swiglu.size() == t.B_swiglu && m.src_gate.size() == t.B_swiglu &&
                  m.src_up.size() == t.B_swiglu && m.dst_swiglu.size() == t.B_swiglu);
    ARCHZKP_CHECK(m.is_real_attn.size() == t.B_attn && m.src_Q.size() == t.B_attn &&
                  m.src_K.size() == t.B_attn && m.src_V.size() == t.B_attn && m.dst_O.size() == t.B_attn);

    CompiledSchedule sched;
    sched.op_kind_by_drawer.assign(t.S_cap, OpKind::NONE);
    sched.op_idx_by_drawer.assign(t.S_cap, 0U);

    for (uint32_t u = 0; u < t.B_emb_max; ++u) {
        if (m.is_real_emb[u] == 1U) {
            ARCHZKP_CHECK(m.dst_emb[u] >= 1U && m.dst_emb[u] < t.S_cap);
            sched.op_kind_by_drawer[m.dst_emb[u]] = OpKind::EMB;
            sched.op_idx_by_drawer[m.dst_emb[u]] = u;
        }
    }
    for (uint32_t u = 0; u < t.N_lin; ++u) {
        if (m.is_real_lin[u] == 1U) {
            ARCHZKP_CHECK(m.dst_lin[u] >= 1U && m.dst_lin[u] < t.S_cap);
            if (m.res_en[u] == 1U) ARCHZKP_CHECK(m.src_res[u] < m.dst_lin[u]);
            sched.op_kind_by_drawer[m.dst_lin[u]] = OpKind::LIN;
            sched.op_idx_by_drawer[m.dst_lin[u]] = u;
        }
    }
    for (uint32_t u = 0; u < t.B_norm; ++u) {
        if (m.is_real_norm[u] == 1U) {
            ARCHZKP_CHECK(m.dst_norm[u] >= 1U && m.dst_norm[u] < t.S_cap);
            ARCHZKP_CHECK(m.src_norm[u] < m.dst_norm[u] && m.grp_id[u] < t.G_norm);
            sched.op_kind_by_drawer[m.dst_norm[u]] = OpKind::NORM_SLOT;
            sched.op_idx_by_drawer[m.dst_norm[u]] = u;
        }
    }
    for (uint32_t u = 0; u < t.B_rope; ++u) {
        if (m.is_real_rope[u] == 1U) {
            ARCHZKP_CHECK(m.dst_rope[u] >= 1U && m.dst_rope[u] < t.S_cap);
            ARCHZKP_CHECK(m.src_rope[u] < m.dst_rope[u]);
            sched.op_kind_by_drawer[m.dst_rope[u]] = OpKind::ROPE;
            sched.op_idx_by_drawer[m.dst_rope[u]] = u;
        }
    }
    for (uint32_t u = 0; u < t.B_swiglu; ++u) {
        if (m.is_real_swiglu[u] == 1U) {
            ARCHZKP_CHECK(m.dst_swiglu[u] >= 1U && m.dst_swiglu[u] < t.S_cap);
            ARCHZKP_CHECK(m.src_gate[u] < m.dst_swiglu[u] && m.src_up[u] < m.dst_swiglu[u]);
            sched.op_kind_by_drawer[m.dst_swiglu[u]] = OpKind::SWIGLU;
            sched.op_idx_by_drawer[m.dst_swiglu[u]] = u;
        }
    }
    for (uint32_t h = 0; h < t.B_attn; ++h) {
        if (m.is_real_attn[h] == 1U) {
            ARCHZKP_CHECK(m.dst_O[h] >= 1U && m.dst_O[h] < t.S_cap);
            ARCHZKP_CHECK(m.src_Q[h] < m.dst_O[h] && m.src_K[h] < m.dst_O[h] && m.src_V[h] < m.dst_O[h]);
            sched.op_kind_by_drawer[m.dst_O[h]] = OpKind::ATTN;
            sched.op_idx_by_drawer[m.dst_O[h]] = h;
        }
    }

    for (uint32_t s = 1U; s < t.S_cap; ++s) {
        if (m.active_drawer[s] == 1U) {
            sched.ordered_active_drawers.push_back(s);
        }
    }

    // Build CSR for active LinearPool micro-ops
    sched.lin_mm_offsets.assign(t.N_lin + 1U, 0U);
    for (uint32_t i = 0; i < t.I_mm; ++i) {
        if (m.is_real_mm[i] == 1U) {
            ARCHZKP_CHECK(m.acc_slot[i] < t.N_lin && m.src_X[i] < t.S_cap && m.wid[i] < t.R_cap);
            sched.lin_mm_offsets[m.acc_slot[i] + 1U] += 1U;
        }
    }
    for (uint32_t u = 0; u < t.N_lin; ++u) {
        sched.lin_mm_offsets[u + 1U] += sched.lin_mm_offsets[u];
    }
    const uint32_t total_act_mm = sched.lin_mm_offsets[t.N_lin];
    sched.lin_mm_src_x.resize(total_act_mm);
    sched.lin_mm_wid.resize(total_act_mm);
    std::vector<uint32_t> mm_cur = sched.lin_mm_offsets;
    for (uint32_t i = 0; i < t.I_mm; ++i) {
        if (m.is_real_mm[i] == 1U) {
            const uint32_t u = m.acc_slot[i];
            const uint32_t pos = mm_cur[u]++;
            sched.lin_mm_src_x[pos] = m.src_X[i];
            sched.lin_mm_wid[pos] = m.wid[i];
        }
    }

    // Build CSR for active RMSNorm slots by group
    sched.norm_grp_offsets.assign(t.G_norm + 1U, 0U);
    for (uint32_t u = 0; u < t.B_norm; ++u) {
        if (m.is_real_norm[u] == 1U) {
            sched.norm_grp_offsets[m.grp_id[u] + 1U] += 1U;
        }
    }
    for (uint32_t g = 0; g < t.G_norm; ++g) {
        sched.norm_grp_offsets[g + 1U] += sched.norm_grp_offsets[g];
    }
    const uint32_t total_act_ns = sched.norm_grp_offsets[t.G_norm];
    sched.norm_grp_slots.resize(total_act_ns);
    std::vector<uint32_t> ns_cur = sched.norm_grp_offsets;
    for (uint32_t u = 0; u < t.B_norm; ++u) {
        if (m.is_real_norm[u] == 1U) {
            const uint32_t g = m.grp_id[u];
            sched.norm_grp_slots[ns_cur[g]++] = u;
        }
    }

    // Compute topological depth (wave assignment) strictly from static DAG edges
    std::vector<uint32_t> depth(t.S_cap, 0U);
    std::vector<uint32_t> grp_depth(t.G_norm, 0U);
    std::vector<uint8_t> grp_assigned(t.G_norm, 0U);
    uint32_t max_depth = 0U;

    for (uint32_t s : sched.ordered_active_drawers) {
        const OpKind kind = sched.op_kind_by_drawer[s];
        const uint32_t idx = sched.op_idx_by_drawer[s];
        uint32_t d = 1U;
        switch (kind) {
            case OpKind::EMB:
                d = 1U;
                break;
            case OpKind::LIN: {
                uint32_t dep = 0U;
                if (m.res_en[idx] == 1U) {
                    dep = std::max(dep, depth[m.src_res[idx]]);
                }
                for (uint32_t p = sched.lin_mm_offsets[idx]; p < sched.lin_mm_offsets[idx + 1U]; ++p) {
                    dep = std::max(dep, depth[sched.lin_mm_src_x[p]]);
                }
                d = dep + 1U;
                break;
            }
            case OpKind::NORM_SLOT: {
                const uint32_t g = m.grp_id[idx];
                if (!grp_assigned[g]) {
                    uint32_t dep = 0U;
                    for (uint32_t p = sched.norm_grp_offsets[g]; p < sched.norm_grp_offsets[g + 1U]; ++p) {
                        const uint32_t su = sched.norm_grp_slots[p];
                        dep = std::max(dep, depth[m.src_norm[su]]);
                    }
                    grp_depth[g] = dep + 1U;
                    grp_assigned[g] = 1U;
                }
                d = grp_depth[g];
                break;
            }
            case OpKind::ROPE:
                d = depth[m.src_rope[idx]] + 1U;
                break;
            case OpKind::SWIGLU:
                d = std::max(depth[m.src_gate[idx]], depth[m.src_up[idx]]) + 1U;
                break;
            case OpKind::ATTN:
                d = std::max({depth[m.src_Q[idx]], depth[m.src_K[idx]], depth[m.src_V[idx]]}) + 1U;
                break;
            default:
                throw std::runtime_error("Active drawer has no writer op");
        }
        depth[s] = d;
        if (d > max_depth) max_depth = d;
    }

    sched.waves.resize(max_depth);
    std::vector<uint8_t> grp_emitted(t.G_norm, 0U);
    for (uint32_t s : sched.ordered_active_drawers) {
        const uint32_t w = depth[s] - 1U;
        const OpKind kind = sched.op_kind_by_drawer[s];
        const uint32_t idx = sched.op_idx_by_drawer[s];
        auto& wave = sched.waves[w];
        switch (kind) {
            case OpKind::EMB:
                wave.emb_slots.push_back(idx);
                break;
            case OpKind::LIN:
                wave.lin_slots.push_back(idx);
                break;
            case OpKind::NORM_SLOT: {
                const uint32_t g = m.grp_id[idx];
                if (!grp_emitted[g]) {
                    wave.norm_groups.push_back(g);
                    grp_emitted[g] = 1U;
                }
                wave.norm_slots.push_back(idx);
                break;
            }
            case OpKind::ROPE:
                wave.rope_slots.push_back(idx);
                break;
            case OpKind::SWIGLU:
                wave.swiglu_slots.push_back(idx);
                break;
            case OpKind::ATTN:
                wave.attn_slots.push_back(idx);
                break;
            default:
                break;
        }
    }

    return sched;
}

// ============================================================================
// 4. CPU Reference Incremental VM & Batch Witness Runner
// ============================================================================

namespace {

class CpuIncrementalVm {
public:
    CpuIncrementalVm(
        const StaticModelBundle& model,
        const TokenizerSpec& tok,
        const CompiledSchedule& sched,
        uint32_t cap_t)
        : m_(model), tok_(tok), sched_(sched), luts_(PublicLuts::instance()), cap_t_(cap_t) {
        const uint32_t D = m_.tier.D;
        drawer_to_row_.assign(m_.tier.S_cap, -1);
        active_ids_.reserve(1 + sched_.ordered_active_drawers.size());
        active_ids_.push_back(0U);
        drawer_to_row_[0] = 0;
        for (uint32_t s : sched_.ordered_active_drawers) {
            drawer_to_row_[s] = static_cast<int32_t>(active_ids_.size());
            active_ids_.push_back(s);
        }
        alloc_t_ = std::min<uint32_t>(cap_t_, 64U);
        cache_.assign(static_cast<size_t>(active_ids_.size()) * alloc_t_ * D, 0);
        cur_t_ = 0U;
    }

    void step_token(uint32_t tok_id, std::vector<int32_t>& out_logits) {
        const uint32_t t = cur_t_;
        if (t >= cap_t_) {
            throw std::runtime_error("Sequence position exceeds VM capacity");
        }
        ensure_capacity(t + 1U);
        if (tok_id >= tok_.V_tok || tok_.valid_vocab[tok_id] != 1U) {
            throw std::invalid_argument("Invalid token ID in step_token");
        }
        const uint32_t D = m_.tier.D;
        const uint32_t q_tok = tok_id / D;
        const uint32_t r_tok = tok_id % D;

        std::vector<uint64_t> r_inv_cache(m_.tier.G_norm, 0ULL);

        for (const auto& wave : sched_.waves) {
            // Embed slots
            for (uint32_t u : wave.emb_slots) {
                const uint32_t wid_e = m_.emb_base[u] + q_tok;
                int32_t* dst = row_ptr(m_.dst_emb[u], t);
                const size_t base_off = (static_cast<size_t>(wid_e) * D * D + static_cast<size_t>(r_tok) * D) * 3ULL;
                const uint8_t* wptr = m_.w_packed_span().data() + base_off;
                for (uint32_t c = 0; c < D; ++c) {
                    dst[c] = unpack_i24_3bytes(wptr + c * 3ULL);
                }
            }

            // Linear slots (parallel over slots in the same wave)
            const int64_t n_lin_w = static_cast<int64_t>(wave.lin_slots.size());
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (n_lin_w >= 8)
#endif
            for (int64_t wi = 0; wi < n_lin_w; ++wi) {
                const uint32_t u = wave.lin_slots[static_cast<size_t>(wi)];
                int64_t acc[128];
                std::memset(acc, 0, sizeof(int64_t) * D);
                const uint32_t p0 = sched_.lin_mm_offsets[u];
                const uint32_t p1 = sched_.lin_mm_offsets[u + 1U];
                for (uint32_t p = p0; p < p1; ++p) {
                    const int32_t* x_row = row_ptr(sched_.lin_mm_src_x[p], t);
                    const uint8_t* w_tile = m_.w_packed_span().data() + static_cast<size_t>(sched_.lin_mm_wid[p]) * D * D * 3ULL;
                    for (uint32_t k = 0; k < D; ++k) {
                        const int64_t xk = static_cast<int64_t>(x_row[k]);
                        if (xk == 0) continue;
                        const uint8_t* wk = w_tile + static_cast<size_t>(k) * D * 3ULL;
                        for (uint32_t c = 0; c < D; ++c) {
                            acc[c] += xk * static_cast<int64_t>(unpack_i24_3bytes(wk + c * 3ULL));
                        }
                    }
                }
                int32_t* dst = row_ptr(m_.dst_lin[u], t);
                const int32_t* beta_u = m_.beta.data() + static_cast<size_t>(u) * D;
                const bool has_res = (m_.res_en[u] == 1U);
                const int32_t* res_row = has_res ? row_ptr(m_.src_res[u], t) : nullptr;
                for (uint32_t c = 0; c < D; ++c) {
                    int64_t z = static_cast<int64_t>(sat_round_shift12(acc[c])) + static_cast<int64_t>(beta_u[c]);
                    if (has_res) z += static_cast<int64_t>(res_row[c]);
                    dst[c] = static_cast<int32_t>(clamp_int24(z));
                }
            }

            // RMSNorm groups -> r_inv, then slots -> Y_norm
            for (uint32_t g : wave.norm_groups) {
                uint64_t sq_sum = m_.eps_scaled[g];
                const uint32_t p0 = sched_.norm_grp_offsets[g];
                const uint32_t p1 = sched_.norm_grp_offsets[g + 1U];
                for (uint32_t p = p0; p < p1; ++p) {
                    const uint32_t su = sched_.norm_grp_slots[p];
                    const int32_t* src = row_ptr(m_.src_norm[su], t);
                    const uint32_t* vcol = m_.valid_norm_col.data() + static_cast<size_t>(su) * D;
                    for (uint32_t c = 0; c < D; ++c) {
                        if (vcol[c] == 1U) {
                            const int64_t v = static_cast<int64_t>(src[c]);
                            sq_sum += static_cast<uint64_t>(v * v);
                        }
                    }
                }
                const uint64_t sigma = isqrt_u64(sq_sum);
                const uint64_t h_half = sigma >> 1ULL;
                r_inv_cache[g] = (m_.num_scale[g] + h_half) / sigma;
            }
            for (uint32_t u : wave.norm_slots) {
                const uint64_t r_inv_g = r_inv_cache[m_.grp_id[u]];
                const int32_t* src = row_ptr(m_.src_norm[u], t);
                const uint32_t* vcol = m_.valid_norm_col.data() + static_cast<size_t>(u) * D;
                const int32_t* gam = m_.gamma.data() + static_cast<size_t>(u) * D;
                int32_t* dst = row_ptr(m_.dst_norm[u], t);
                for (uint32_t c = 0; c < D; ++c) {
                    const int64_t u_eff = (vcol[c] == 1U) ? static_cast<int64_t>(src[c]) : 0LL;
                    const int32_t n_mid = sat_round_shift12(u_eff * static_cast<int64_t>(r_inv_g));
                    dst[c] = sat_round_shift12(static_cast<int64_t>(n_mid) * static_cast<int64_t>(gam[c]));
                }
            }

            // RoPE slots
            for (uint32_t u : wave.rope_slots) {
                const int32_t* src = row_ptr(m_.src_rope[u], t);
                int32_t* dst = row_ptr(m_.dst_rope[u], t);
                const uint32_t* om = m_.Omega.data() + static_cast<size_t>(u) * (D / 2U);
                const int64_t amp = static_cast<int64_t>(m_.rope_amp[u]);
                for (uint32_t m_i = 0; m_i < D / 2U; ++m_i) {
                    const uint64_t phase = static_cast<uint64_t>(t) * static_cast<uint64_t>(om[m_i]);
                    const uint32_t phi = static_cast<uint32_t>((phase >> 16ULL) & 0xFFFFULL);
                    const int32_t c_rot = sat_round_shift12(static_cast<int64_t>(luts_.lookup_cos(phi)) * amp);
                    const int32_t s_rot = sat_round_shift12(static_cast<int64_t>(luts_.lookup_sin(phi)) * amp);
                    const int64_t ue = static_cast<int64_t>(src[2U * m_i]);
                    const int64_t uo = static_cast<int64_t>(src[2U * m_i + 1U]);
                    dst[2U * m_i]      = sat_round_shift12(ue * c_rot - uo * s_rot);
                    dst[2U * m_i + 1U] = sat_round_shift12(ue * s_rot + uo * c_rot);
                }
            }

            // SwiGLU slots
            for (uint32_t u : wave.swiglu_slots) {
                const int32_t* ug = row_ptr(m_.src_gate[u], t);
                const int32_t* vu = row_ptr(m_.src_up[u], t);
                int32_t* dst = row_ptr(m_.dst_swiglu[u], t);
                for (uint32_t c = 0; c < D; ++c) {
                    const int32_t s_silu = luts_.lookup_silu(ug[c]);
                    dst[c] = sat_round_shift12(static_cast<int64_t>(s_silu) * static_cast<int64_t>(vu[c]));
                }
            }

            // Attention heads (parallel over heads in wave; oblivious full-causal 0..t scan regardless of private W_swa)
            const int64_t n_attn_w = static_cast<int64_t>(wave.attn_slots.size());
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (n_attn_w >= 4)
#endif
            for (int64_t ai = 0; ai < n_attn_w; ++ai) {
                const uint32_t h = wave.attn_slots[static_cast<size_t>(ai)];
                const int32_t* q_row = row_ptr(m_.src_Q[h], t);
                int32_t q_hat[128];
                const int64_t qs = static_cast<int64_t>(m_.q_scale[h]);
                for (uint32_t c = 0; c < D; ++c) {
                    q_hat[c] = sat_round_shift12(static_cast<int64_t>(q_row[c]) * qs);
                }
                const uint32_t w_swa = m_.W_swa[h];
                const uint32_t j_win_start = (t + 1U > w_swa) ? (t + 1U - w_swa) : 0U;
                const int32_t* k_base = drawer_base_ptr(m_.src_K[h]);
                const int32_t* v_base = drawer_base_ptr(m_.src_V[h]);

                std::vector<int64_t> scores(static_cast<size_t>(t) + 1ULL);
                int64_t m_max = std::numeric_limits<int64_t>::min();
                for (uint32_t j = 0U; j <= t; ++j) {
                    const int32_t* kj = k_base + static_cast<size_t>(j) * D;
                    int64_t dot = 0;
                    for (uint32_t c = 0; c < D; ++c) {
                        dot += static_cast<int64_t>(kj[c]) * static_cast<int64_t>(q_hat[c]);
                    }
                    const int64_t sc = (dot + Q12_HALF) >> Q12_SHIFT;
                    scores[j] = sc;
                    const bool in_win = (j >= j_win_start);
                    m_max = (in_win && sc > m_max) ? sc : m_max;
                }

                int64_t z_sum = 0;
                int64_t acc_v[128];
                std::memset(acc_v, 0, sizeof(int64_t) * D);
                for (uint32_t j = 0U; j <= t; ++j) {
                    const int64_t in_win = (j >= j_win_start) ? 1LL : 0LL;
                    const int64_t u_diff = in_win * (m_max - scores[j]);
                    const uint32_t b_big = (u_diff >= 65536LL) ? 1U : 0U;
                    const uint32_t u_idx = b_big ? 0U : static_cast<uint32_t>(u_diff);
                    const int64_t raw_ew = static_cast<int64_t>(luts_.lookup_exp18(static_cast<int32_t>(u_idx)));
                    const int64_t ew64 = in_win * static_cast<int64_t>(1U - b_big) * raw_ew;
                    z_sum += ew64;
                    const int32_t* vj = v_base + static_cast<size_t>(j) * D;
                    for (uint32_t c = 0; c < D; ++c) {
                        acc_v[c] += ew64 * static_cast<int64_t>(vj[c]);
                    }
                }
                int32_t* dst = row_ptr(m_.dst_O[h], t);
                const uint64_t denom = static_cast<uint64_t>(2LL * z_sum);
                const int64_t bias_z = ((1LL << 24) + 1LL) * z_sum;
                for (uint32_t c = 0; c < D; ++c) {
                    const uint64_t num = static_cast<uint64_t>(2LL * acc_v[c] + bias_z);
                    const uint64_t o_tilde = num / denom;
                    dst[c] = static_cast<int32_t>(static_cast<int64_t>(o_tilde) - (1LL << 23));
                }
            }
        }

        ++cur_t_;

        // Gather trailing B_V logit drawers
        out_logits.resize(tok_.V_pad);
        const uint32_t s_base = m_.tier.S_cap - tok_.B_V;
        for (uint32_t b = 0; b < tok_.B_V; ++b) {
            const int32_t* lrow = row_ptr(s_base + b, t);
            std::memcpy(out_logits.data() + static_cast<size_t>(b) * D, lrow, sizeof(int32_t) * D);
        }
    }

    void copy_active_bus_to_X(uint32_t T, UninitVector<int32_t>& X_out) const {
        const uint32_t D = m_.tier.D;
        X_out.assign(static_cast<size_t>(m_.tier.S_cap) * T * D, 0);
        for (uint32_t s : sched_.ordered_active_drawers) {
            const int32_t* src = drawer_base_ptr(s);
            int32_t* dst = X_out.data() + static_cast<size_t>(s) * T * D;
            std::memcpy(dst, src, static_cast<size_t>(T) * D * sizeof(int32_t));
        }
    }

private:
    void ensure_capacity(uint32_t needed) {
        if (needed <= alloc_t_) return;
        const uint32_t D = m_.tier.D;
        const uint32_t new_alloc = std::min<uint32_t>(cap_t_, std::max<uint32_t>(needed, alloc_t_ * 2U));
        std::vector<int32_t> grown(static_cast<size_t>(active_ids_.size()) * new_alloc * D, 0);
        if (cur_t_ > 0U) {
            for (size_t r = 0; r < active_ids_.size(); ++r) {
                std::memcpy(
                    grown.data() + r * new_alloc * D,
                    cache_.data() + r * alloc_t_ * D,
                    static_cast<size_t>(cur_t_) * D * sizeof(int32_t));
            }
        }
        cache_.swap(grown);
        alloc_t_ = new_alloc;
    }

    int32_t* drawer_base_ptr(uint32_t drawer_id) {
        const size_t r = static_cast<size_t>(drawer_to_row_[drawer_id]);
        return cache_.data() + r * alloc_t_ * m_.tier.D;
    }
    const int32_t* drawer_base_ptr(uint32_t drawer_id) const {
        const size_t r = static_cast<size_t>(drawer_to_row_[drawer_id]);
        return cache_.data() + r * alloc_t_ * m_.tier.D;
    }
    int32_t* row_ptr(uint32_t drawer_id, uint32_t t) {
        return drawer_base_ptr(drawer_id) + static_cast<size_t>(t) * m_.tier.D;
    }

    const StaticModelBundle& m_;
    const TokenizerSpec& tok_;
    const CompiledSchedule& sched_;
    const PublicLuts& luts_;
    uint32_t cap_t_;
    uint32_t alloc_t_;
    uint32_t cur_t_;
    std::vector<uint32_t> active_ids_;
    std::vector<int32_t> drawer_to_row_;
    std::vector<int32_t> cache_;
};

}  // namespace

GenerationResult generate_greedy_cpu(
    const StaticModelBundle& model,
    const TokenizerSpec& tok,
    const std::vector<uint32_t>& prompt,
    uint32_t max_new_tokens) {
    tok.validate_for_tier(model.tier);
    if (prompt.empty()) {
        throw std::invalid_argument("Prompt must be non-empty");
    }
    if (max_new_tokens < 1U) {
        throw std::invalid_argument("max_new_tokens must be >= 1");
    }
    if (prompt.size() >= model.tier.T_max) {
        throw std::invalid_argument("Prompt leaves zero generation budget under T_max");
    }
    const uint32_t eff_budget = std::min<uint32_t>(
        max_new_tokens, model.tier.T_max - static_cast<uint32_t>(prompt.size()));

    const auto sched = CompiledSchedule::build(model);
    CpuIncrementalVm vm(model, tok, sched, static_cast<uint32_t>(prompt.size()) + eff_budget);

    GenerationResult res;
    res.response_tokens.reserve(eff_budget);
    res.checked_logits.reserve(static_cast<size_t>(eff_budget) * tok.V_pad);

    std::vector<int32_t> cur_logits;
    const auto t_start = std::chrono::steady_clock::now();
    for (uint32_t tid : prompt) {
        vm.step_token(tid, cur_logits);
    }
    const auto t_prefill = std::chrono::steady_clock::now();

    for (uint32_t step = 0; step < eff_budget; ++step) {
        const uint32_t win_id = tok.greedy_select_token(cur_logits.data());
        res.response_tokens.push_back(win_id);
        res.checked_logits.insert(res.checked_logits.end(), cur_logits.begin(), cur_logits.end());
        if (tok.is_eos[win_id] == 1U || (step + 1U) >= eff_budget) {
            break;
        }
        vm.step_token(win_id, cur_logits);
    }
    const auto t_end = std::chrono::steady_clock::now();

    // Response bounds/EOS check (tok.validate_for_tier and prompt tokens already validated above)
    ARCHZKP_CHECK(!res.response_tokens.empty() && res.response_tokens.size() <= eff_budget);
    for (size_t i = 0; i < res.response_tokens.size(); ++i) {
        const uint32_t tid = res.response_tokens[i];
        ARCHZKP_CHECK(tid < tok.V_tok && tok.valid_vocab[tid] == 1U);
        if (i + 1 < res.response_tokens.size()) {
            ARCHZKP_CHECK(tok.is_eos[tid] == 0U);
        }
    }
    if (res.response_tokens.size() < eff_budget) {
        ARCHZKP_CHECK(tok.is_eos[res.response_tokens.back()] == 1U);
    }
    res.prefill_ms = std::chrono::duration<double, std::milli>(t_prefill - t_start).count();
    res.decode_ms = std::chrono::duration<double, std::milli>(t_end - t_prefill).count();
    res.total_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
    res.tokens_per_sec = (res.total_ms > 0.0)
                             ? (static_cast<double>(res.response_tokens.size()) * 1000.0 / res.total_ms)
                             : 0.0;
    return res;
}

BatchWitnessBus run_batch_witness_cpu(
    const StaticModelBundle& m,
    const TokenizerSpec& tok,
    const std::vector<uint32_t>& prompt,
    const std::vector<uint32_t>& response,
    uint32_t max_new_tokens,
    bool materialize_aux_tables) {
    tok.validate_online_io(prompt, response, max_new_tokens, m.tier);
    const auto& tier = m.tier;
    const uint32_t D = tier.D;
    const auto sdims = SessionDims::compute(
        static_cast<uint32_t>(prompt.size()), static_cast<uint32_t>(response.size()), tier.T_max);
    const uint32_t T = sdims.T;

    BatchWitnessBus bus;
    bus.T = T;
    bus.K_pad = sdims.K_pad;
    bus.P_len = sdims.prompt_len;
    bus.R_len = sdims.response_len;
    bus.has_aux_tables = materialize_aux_tables;

    const uint32_t x0 = prompt[0];
    bus.tok.assign(T, x0);
    for (uint32_t i = 0; i < sdims.prompt_len; ++i) {
        bus.tok[i] = prompt[i];
    }
    for (uint32_t i = 0; i + 1U < sdims.response_len; ++i) {
        bus.tok[sdims.prompt_len + i] = response[i];
    }
    bus.q_tok.resize(T);
    bus.r_tok.resize(T);
    for (uint32_t t = 0; t < T; ++t) {
        bus.q_tok[t] = bus.tok[t] / D;
        bus.r_tok[t] = bus.tok[t] % D;
    }
    bus.mu_chk.assign(T, 0U);
    bus.win.assign(T, x0);
    for (uint32_t i = 0; i < sdims.response_len; ++i) {
        const uint32_t pos = sdims.prompt_len - 1U + i;
        bus.mu_chk[pos] = 1U;
        bus.win[pos] = response[i];
    }

    const auto sched = CompiledSchedule::build(m);
    CpuIncrementalVm inc(m, tok, sched, T);
    std::vector<int32_t> tmp_logits;
    for (uint32_t t = 0; t < T; ++t) {
        inc.step_token(bus.tok[t], tmp_logits);
    }
    inc.copy_active_bus_to_X(T, bus.X);

    const auto& luts = PublicLuts::instance();

    // Step 1: EmbedPool & Greedy (active AND idle slots)
    bus.wid_emb.resize(static_cast<size_t>(tier.B_emb_max) * T);
    bus.Y_emb.resize(static_cast<size_t>(tier.B_emb_max) * T * D);
    for (uint32_t u = 0; u < tier.B_emb_max; ++u) {
        for (uint32_t t = 0; t < T; ++t) {
            const uint32_t w_e = m.emb_base[u] + m.is_real_emb[u] * bus.q_tok[t];
            bus.wid_emb[static_cast<size_t>(u) * T + t] = w_e;
            const size_t w_off = (static_cast<size_t>(w_e) * D * D + static_cast<size_t>(bus.r_tok[t]) * D) * 3ULL;
            int32_t* y_ptr = bus.Y_emb.data() + (static_cast<size_t>(u) * T + t) * D;
            const uint8_t* w_base = m.w_packed_span().data() + w_off;
            for (uint32_t c = 0; c < D; ++c) {
                y_ptr[c] = unpack_i24_3bytes(w_base + c * 3ULL);
            }
        }
    }

    bus.Z_logit.resize(static_cast<size_t>(T) * tok.V_pad);
    const uint32_t s_logit_base = tier.S_cap - tok.B_V;
    for (uint32_t t = 0; t < T; ++t) {
        for (uint32_t b = 0; b < tok.B_V; ++b) {
            const int32_t* src = bus.X.data() + (static_cast<size_t>(s_logit_base + b) * T + t) * D;
            std::memcpy(
                bus.Z_logit.data() + static_cast<size_t>(t) * tok.V_pad + static_cast<size_t>(b) * D,
                src,
                sizeof(int32_t) * D);
        }
    }
    bus.z_star.resize(T);
    bus.delta_greedy.resize(static_cast<size_t>(T) * tok.V_pad);
    for (uint32_t t = 0; t < T; ++t) {
        const int32_t zs = bus.Z_logit[static_cast<size_t>(t) * tok.V_pad + bus.win[t]];
        bus.z_star[t] = zs;
        for (uint32_t v = 0; v < tok.V_pad; ++v) {
            const int64_t m_chk = static_cast<int64_t>(bus.mu_chk[t]) * static_cast<int64_t>(tok.valid_vocab[v]);
            const int64_t i_tie = (v < bus.win[t]) ? 1LL : 0LL;
            const int64_t dg = m_chk * (static_cast<int64_t>(zs) -
                                        static_cast<int64_t>(bus.Z_logit[static_cast<size_t>(t) * tok.V_pad + v]) -
                                        i_tie);
            if (dg < 0LL) {
                throw std::runtime_error("Response violates greedy argmax/tie-break in run_batch_witness_cpu");
            }
            bus.delta_greedy[static_cast<size_t>(t) * tok.V_pad + v] = dg;
        }
    }

    if (!materialize_aux_tables) {
        return bus;
    }

    // Step 2: LinearPool (ALL N_lin slots, active & idle)
    const size_t lin_elems = static_cast<size_t>(tier.N_lin) * T * D;
    bus.Acc_lin.assign(lin_elems, 0LL);
    bus.Q_lin.resize(lin_elems);
    bus.Res_lin.resize(lin_elems);
    bus.Z_lin.resize(lin_elems);
    bus.Y_lin.resize(lin_elems);

#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int64_t u_i = 0; u_i < static_cast<int64_t>(tier.N_lin); ++u_i) {
        const uint32_t u = static_cast<uint32_t>(u_i);
        const uint32_t p0 = sched.lin_mm_offsets[u];
        const uint32_t p1 = sched.lin_mm_offsets[u + 1U];
        for (uint32_t t = 0; t < T; ++t) {
            int64_t* acc_u = bus.Acc_lin.data() + (static_cast<size_t>(u) * T + t) * D;
            for (uint32_t p = p0; p < p1; ++p) {
                const int32_t* x_row = bus.X.data() + (static_cast<size_t>(sched.lin_mm_src_x[p]) * T + t) * D;
                const uint8_t* w_tile = m.w_packed_span().data() + static_cast<size_t>(sched.lin_mm_wid[p]) * D * D * 3ULL;
                for (uint32_t k = 0; k < D; ++k) {
                    const int64_t xk = static_cast<int64_t>(x_row[k]);
                    const uint8_t* wk = w_tile + static_cast<size_t>(k) * D * 3ULL;
                    for (uint32_t c = 0; c < D; ++c) {
                        acc_u[c] += xk * static_cast<int64_t>(unpack_i24_3bytes(wk + c * 3ULL));
                    }
                }
            }
            const int32_t* res_src = bus.X.data() + (static_cast<size_t>(m.src_res[u]) * T + t) * D;
            const int32_t* beta_u = m.beta.data() + static_cast<size_t>(u) * D;
            const int64_t re = static_cast<int64_t>(m.res_en[u]);
            const size_t base = (static_cast<size_t>(u) * T + t) * D;
            for (uint32_t c = 0; c < D; ++c) {
                const int32_t q = sat_round_shift12(acc_u[c]);
                const int32_t rv = res_src[c];
                const int64_t z = static_cast<int64_t>(q) + static_cast<int64_t>(beta_u[c]) + re * static_cast<int64_t>(rv);
                bus.Q_lin[base + c] = q;
                bus.Res_lin[base + c] = rv;
                bus.Z_lin[base + c] = z;
                bus.Y_lin[base + c] = static_cast<int32_t>(clamp_int24(z));
            }
        }
    }

    // Step 3A: PointwisePool - RMSNorm (ALL B_norm slots & G_norm groups)
    const size_t norm_elems = static_cast<size_t>(tier.B_norm) * T * D;
    bus.U_norm.resize(norm_elems);
    bus.U_eff.resize(norm_elems);
    bus.sigma_part.assign(static_cast<size_t>(tier.B_norm) * T, 0ULL);
    bus.Sigma_grp.resize(static_cast<size_t>(tier.G_norm) * T);
    bus.sigma_grp.resize(static_cast<size_t>(tier.G_norm) * T);
    bus.h_half.resize(static_cast<size_t>(tier.G_norm) * T);
    bus.b_odd.resize(static_cast<size_t>(tier.G_norm) * T);
    bus.r_inv.resize(static_cast<size_t>(tier.G_norm) * T);
    bus.rem_inv.resize(static_cast<size_t>(tier.G_norm) * T);
    bus.r_slot.resize(static_cast<size_t>(tier.B_norm) * T);
    bus.N_mid.resize(norm_elems);
    bus.Y_norm.resize(norm_elems);

    for (uint32_t g = 0; g < tier.G_norm; ++g) {
        for (uint32_t t = 0; t < T; ++t) {
            bus.Sigma_grp[static_cast<size_t>(g) * T + t] = m.eps_scaled[g];
        }
    }
    for (uint32_t u = 0; u < tier.B_norm; ++u) {
        const uint32_t g = m.grp_id[u];
        const uint32_t* vcol = m.valid_norm_col.data() + static_cast<size_t>(u) * D;
        for (uint32_t t = 0; t < T; ++t) {
            const int32_t* src = bus.X.data() + (static_cast<size_t>(m.src_norm[u]) * T + t) * D;
            const size_t base = (static_cast<size_t>(u) * T + t) * D;
            uint64_t sp = 0ULL;
            for (uint32_t c = 0; c < D; ++c) {
                const int32_t un = src[c];
                const int32_t ue = (vcol[c] == 1U) ? un : 0;
                bus.U_norm[base + c] = un;
                bus.U_eff[base + c] = ue;
                sp += static_cast<uint64_t>(static_cast<int64_t>(ue) * static_cast<int64_t>(ue));
            }
            bus.sigma_part[static_cast<size_t>(u) * T + t] = sp;
            bus.Sigma_grp[static_cast<size_t>(g) * T + t] += sp;
        }
    }
    for (uint32_t g = 0; g < tier.G_norm; ++g) {
        for (uint32_t t = 0; t < T; ++t) {
            const size_t gi = static_cast<size_t>(g) * T + t;
            const uint64_t sig = isqrt_u64(bus.Sigma_grp[gi]);
            const uint64_t hh = sig >> 1ULL;
            const uint64_t bo = sig & 1ULL;
            const uint64_t num = m.num_scale[g] + hh;
            const uint64_t ri = num / sig;
            bus.sigma_grp[gi] = sig;
            bus.h_half[gi] = hh;
            bus.b_odd[gi] = bo;
            bus.r_inv[gi] = ri;
            bus.rem_inv[gi] = num - ri * sig;
        }
    }
    for (uint32_t u = 0; u < tier.B_norm; ++u) {
        const uint32_t g = m.grp_id[u];
        const int32_t* gam = m.gamma.data() + static_cast<size_t>(u) * D;
        for (uint32_t t = 0; t < T; ++t) {
            const uint64_t ri = bus.r_inv[static_cast<size_t>(g) * T + t];
            bus.r_slot[static_cast<size_t>(u) * T + t] = ri;
            const size_t base = (static_cast<size_t>(u) * T + t) * D;
            for (uint32_t c = 0; c < D; ++c) {
                const int32_t nm = sat_round_shift12(static_cast<int64_t>(bus.U_eff[base + c]) * static_cast<int64_t>(ri));
                bus.N_mid[base + c] = nm;
                bus.Y_norm[base + c] = sat_round_shift12(static_cast<int64_t>(nm) * static_cast<int64_t>(gam[c]));
            }
        }
    }

    // Step 3B: PointwisePool - RoPE (ALL B_rope slots)
    const size_t rope_elems = static_cast<size_t>(tier.B_rope) * T * D;
    const size_t rope_half = static_cast<size_t>(tier.B_rope) * T * (D / 2U);
    bus.U_rope.resize(rope_elems);
    bus.q_rot.resize(rope_half);
    bus.phi_rot.resize(rope_half);
    bus.lo_rot.resize(rope_half);
    bus.c_raw.resize(rope_half);
    bus.s_raw.resize(rope_half);
    bus.c_rot.resize(rope_half);
    bus.s_rot.resize(rope_half);
    bus.Y_rope.resize(rope_elems);

    for (uint32_t u = 0; u < tier.B_rope; ++u) {
        const uint32_t* om = m.Omega.data() + static_cast<size_t>(u) * (D / 2U);
        const int64_t amp = static_cast<int64_t>(m.rope_amp[u]);
        for (uint32_t t = 0; t < T; ++t) {
            const int32_t* src = bus.X.data() + (static_cast<size_t>(m.src_rope[u]) * T + t) * D;
            const size_t base_d = (static_cast<size_t>(u) * T + t) * D;
            const size_t base_h = (static_cast<size_t>(u) * T + t) * (D / 2U);
            std::memcpy(bus.U_rope.data() + base_d, src, sizeof(int32_t) * D);
            for (uint32_t mi = 0; mi < D / 2U; ++mi) {
                const uint64_t ph = static_cast<uint64_t>(t) * static_cast<uint64_t>(om[mi]);
                const uint32_t qr = static_cast<uint32_t>(ph >> 32ULL);
                const uint32_t pr = static_cast<uint32_t>((ph >> 16ULL) & 0xFFFFULL);
                const uint32_t lr = static_cast<uint32_t>(ph & 0xFFFFULL);
                const int32_t cr_raw = luts.lookup_cos(pr);
                const int32_t sr_raw = luts.lookup_sin(pr);
                const int32_t cr = sat_round_shift12(static_cast<int64_t>(cr_raw) * amp);
                const int32_t sr = sat_round_shift12(static_cast<int64_t>(sr_raw) * amp);
                bus.q_rot[base_h + mi] = qr;
                bus.phi_rot[base_h + mi] = pr;
                bus.lo_rot[base_h + mi] = lr;
                bus.c_raw[base_h + mi] = cr_raw;
                bus.s_raw[base_h + mi] = sr_raw;
                bus.c_rot[base_h + mi] = cr;
                bus.s_rot[base_h + mi] = sr;
                const int64_t ue = static_cast<int64_t>(src[2U * mi]);
                const int64_t uo = static_cast<int64_t>(src[2U * mi + 1U]);
                bus.Y_rope[base_d + 2U * mi]      = sat_round_shift12(ue * cr - uo * sr);
                bus.Y_rope[base_d + 2U * mi + 1U] = sat_round_shift12(ue * sr + uo * cr);
            }
        }
    }

    // Step 3C: PointwisePool - SwiGLU (ALL B_swiglu slots)
    const size_t swi_elems = static_cast<size_t>(tier.B_swiglu) * T * D;
    bus.U_gate.resize(swi_elems);
    bus.V_up.resize(swi_elems);
    bus.S_silu.resize(swi_elems);
    bus.Y_swiglu.resize(swi_elems);
    for (uint32_t u = 0; u < tier.B_swiglu; ++u) {
        for (uint32_t t = 0; t < T; ++t) {
            const int32_t* sg = bus.X.data() + (static_cast<size_t>(m.src_gate[u]) * T + t) * D;
            const int32_t* su = bus.X.data() + (static_cast<size_t>(m.src_up[u]) * T + t) * D;
            const size_t base = (static_cast<size_t>(u) * T + t) * D;
            for (uint32_t c = 0; c < D; ++c) {
                const int32_t gval = sg[c];
                const int32_t uval = su[c];
                const int32_t ss = luts.lookup_silu(gval);
                bus.U_gate[base + c] = gval;
                bus.V_up[base + c] = uval;
                bus.S_silu[base + c] = ss;
                bus.Y_swiglu[base + c] = sat_round_shift12(static_cast<int64_t>(ss) * static_cast<int64_t>(uval));
            }
        }
    }

    // Step 4: AttentionPool (ALL B_attn heads, active & idle)
    const size_t attn_td = static_cast<size_t>(tier.B_attn) * T * D;
    const size_t attn_tt = static_cast<size_t>(tier.B_attn) * T * T;
    const size_t attn_t  = static_cast<size_t>(tier.B_attn) * T;
    bus.Q_attn.resize(attn_td);
    bus.K_attn.resize(attn_td);
    bus.V_attn.resize(attn_td);
    bus.Q_hat.resize(attn_td);
    bus.M_win.resize(attn_tt);
    bus.b_out.resize(attn_tt);
    bus.d_in.resize(attn_tt);
    bus.d_out.resize(attn_tt);
    bus.S_qk.resize(attn_tt);
    bus.r_qk.resize(attn_tt);
    bus.m_max.resize(attn_t);
    bus.j_peak.resize(attn_t);
    bus.u_diff.resize(attn_tt);
    bus.b_big.resize(attn_tt);
    bus.u_idx.resize(attn_tt);
    bus.d_big.resize(attn_tt);
    bus.raw_exp.resize(attn_tt);
    bus.m_keep.resize(attn_tt);
    bus.E_attn.resize(attn_tt);
    bus.Z_attn.resize(attn_t);
    bus.Acc_attn.assign(attn_td, 0LL);
    bus.O_attn.resize(attn_td);
    bus.rem_attn.resize(attn_td);

#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int64_t h_i = 0; h_i < static_cast<int64_t>(tier.B_attn); ++h_i) {
        const uint32_t h = static_cast<uint32_t>(h_i);
        const int64_t qs = static_cast<int64_t>(m.q_scale[h]);
        const int64_t w_swa = static_cast<int64_t>(m.W_swa[h]);
        const size_t td_h = static_cast<size_t>(h) * T * D;
        const int32_t* q_src = bus.X.data() + static_cast<size_t>(m.src_Q[h]) * T * D;
        const int32_t* k_src = bus.X.data() + static_cast<size_t>(m.src_K[h]) * T * D;
        const int32_t* v_src = bus.X.data() + static_cast<size_t>(m.src_V[h]) * T * D;
        std::memcpy(bus.Q_attn.data() + td_h, q_src, static_cast<size_t>(T) * D * sizeof(int32_t));
        std::memcpy(bus.K_attn.data() + td_h, k_src, static_cast<size_t>(T) * D * sizeof(int32_t));
        std::memcpy(bus.V_attn.data() + td_h, v_src, static_cast<size_t>(T) * D * sizeof(int32_t));
        for (size_t i = 0; i < static_cast<size_t>(T) * D; ++i) {
            bus.Q_hat[td_h + i] = sat_round_shift12(static_cast<int64_t>(q_src[i]) * qs);
        }

        for (uint32_t t = 0; t < T; ++t) {
            const size_t ht = static_cast<size_t>(h) * T + t;
            const size_t tt_base = ht * T;
            const int32_t* qh_t = bus.Q_hat.data() + td_h + static_cast<size_t>(t) * D;
            int64_t best_sc = std::numeric_limits<int64_t>::min();
            uint32_t best_j = 0U;

            for (uint32_t j = 0; j < T; ++j) {
                const int64_t diff = static_cast<int64_t>(t) - static_cast<int64_t>(j);
                const uint32_t i_causal = (diff >= 0LL) ? 1U : 0U;
                const uint32_t m_win = (diff >= 0LL && diff < w_swa) ? 1U : 0U;
                const uint32_t b_out_v = i_causal - m_win;
                bus.M_win[tt_base + j] = m_win;
                bus.b_out[tt_base + j] = b_out_v;
                bus.d_in[tt_base + j] = m_win ? static_cast<uint32_t>(w_swa - 1LL - diff) : 0U;
                bus.d_out[tt_base + j] = b_out_v ? static_cast<uint32_t>(diff - w_swa) : 0U;

                const int32_t* k_j = k_src + static_cast<size_t>(j) * D;
                int64_t dot = 0;
                for (uint32_t c = 0; c < D; ++c) {
                    dot += static_cast<int64_t>(qh_t[c]) * static_cast<int64_t>(k_j[c]);
                }
                const int64_t s_qk = (dot + Q12_HALF) >> Q12_SHIFT;
                const int64_t r_qk = (dot + Q12_HALF) - (s_qk << Q12_SHIFT);
                bus.S_qk[tt_base + j] = s_qk;
                bus.r_qk[tt_base + j] = r_qk;
                if (m_win == 1U && s_qk > best_sc) {
                    best_sc = s_qk;
                    best_j = j;
                }
            }
            bus.m_max[ht] = best_sc;
            bus.j_peak[ht] = best_j;

            int64_t z_sum = 0LL;
            for (uint32_t j = 0; j < T; ++j) {
                const uint32_t m_win = bus.M_win[tt_base + j];
                const int64_t ud = m_win ? (best_sc - bus.S_qk[tt_base + j]) : 0LL;
                const uint32_t bb = (ud >= 65536LL) ? 1U : 0U;
                const uint32_t ui = bb ? 0U : static_cast<uint32_t>(ud);
                const int64_t db = bb ? (ud - 65536LL) : 0LL;
                const uint32_t rexp = static_cast<uint32_t>(luts.lookup_exp18(static_cast<int32_t>(ui)));
                const uint32_t mk = m_win * (1U - bb);
                const uint32_t ea = mk * rexp;
                bus.u_diff[tt_base + j] = ud;
                bus.b_big[tt_base + j] = bb;
                bus.u_idx[tt_base + j] = ui;
                bus.d_big[tt_base + j] = db;
                bus.raw_exp[tt_base + j] = rexp;
                bus.m_keep[tt_base + j] = mk;
                bus.E_attn[tt_base + j] = ea;
                z_sum += static_cast<int64_t>(ea);
            }
            bus.Z_attn[ht] = z_sum;

            int64_t* acc_t = bus.Acc_attn.data() + td_h + static_cast<size_t>(t) * D;
            for (uint32_t j = 0; j < T; ++j) {
                const int64_t ea = static_cast<int64_t>(bus.E_attn[tt_base + j]);
                const int32_t* v_j = v_src + static_cast<size_t>(j) * D;
                for (uint32_t c = 0; c < D; ++c) {
                    acc_t[c] += ea * static_cast<int64_t>(v_j[c]);
                }
            }
            const uint64_t denom = static_cast<uint64_t>(2LL * z_sum);
            const int64_t bias_z = ((1LL << 24) + 1LL) * z_sum;
            for (uint32_t c = 0; c < D; ++c) {
                const uint64_t num = static_cast<uint64_t>(2LL * acc_t[c] + bias_z);
                const uint64_t ot = num / denom;
                bus.rem_attn[td_h + static_cast<size_t>(t) * D + c] = num - denom * ot;
                bus.O_attn[td_h + static_cast<size_t>(t) * D + c] =
                    static_cast<int32_t>(static_cast<int64_t>(ot) - (1LL << 23));
            }
        }
    }

    // Consistency check: every active pool write matches X[dst] identically
    for (uint32_t u = 0; u < tier.B_emb_max; ++u) {
        if (m.is_real_emb[u] == 1U) {
            ARCHZKP_CHECK(std::memcmp(
                bus.Y_emb.data() + static_cast<size_t>(u) * T * D,
                bus.X.data() + static_cast<size_t>(m.dst_emb[u]) * T * D,
                static_cast<size_t>(T) * D * sizeof(int32_t)) == 0);
        }
    }
    for (uint32_t u = 0; u < tier.N_lin; ++u) {
        if (m.is_real_lin[u] == 1U) {
            ARCHZKP_CHECK(std::memcmp(
                bus.Y_lin.data() + static_cast<size_t>(u) * T * D,
                bus.X.data() + static_cast<size_t>(m.dst_lin[u]) * T * D,
                static_cast<size_t>(T) * D * sizeof(int32_t)) == 0);
        }
    }
    for (uint32_t u = 0; u < tier.B_norm; ++u) {
        if (m.is_real_norm[u] == 1U) {
            ARCHZKP_CHECK(std::memcmp(
                bus.Y_norm.data() + static_cast<size_t>(u) * T * D,
                bus.X.data() + static_cast<size_t>(m.dst_norm[u]) * T * D,
                static_cast<size_t>(T) * D * sizeof(int32_t)) == 0);
        }
    }
    for (uint32_t u = 0; u < tier.B_rope; ++u) {
        if (m.is_real_rope[u] == 1U) {
            ARCHZKP_CHECK(std::memcmp(
                bus.Y_rope.data() + static_cast<size_t>(u) * T * D,
                bus.X.data() + static_cast<size_t>(m.dst_rope[u]) * T * D,
                static_cast<size_t>(T) * D * sizeof(int32_t)) == 0);
        }
    }
    for (uint32_t u = 0; u < tier.B_swiglu; ++u) {
        if (m.is_real_swiglu[u] == 1U) {
            ARCHZKP_CHECK(std::memcmp(
                bus.Y_swiglu.data() + static_cast<size_t>(u) * T * D,
                bus.X.data() + static_cast<size_t>(m.dst_swiglu[u]) * T * D,
                static_cast<size_t>(T) * D * sizeof(int32_t)) == 0);
        }
    }
    for (uint32_t h = 0; h < tier.B_attn; ++h) {
        if (m.is_real_attn[h] == 1U) {
            ARCHZKP_CHECK(std::memcmp(
                bus.O_attn.data() + static_cast<size_t>(h) * T * D,
                bus.X.data() + static_cast<size_t>(m.dst_O[h]) * T * D,
                static_cast<size_t>(T) * D * sizeof(int32_t)) == 0);
        }
    }

    return bus;
}

#ifndef ARCHZKP_CUDA_ENABLED
bool cuda_vm_available() { return false; }

struct CudaVmEngine::Impl {};

CudaVmEngine::CudaVmEngine(const StaticModelBundle&, const TokenizerSpec&, uint32_t) {
    throw std::runtime_error("ArchZKP was built without CUDA support");
}

CudaVmEngine::~CudaVmEngine() = default;

GenerationResult CudaVmEngine::generate_greedy(
    const std::vector<uint32_t>&, uint32_t, CudaLinearKernelMode, bool) {
    throw std::runtime_error("ArchZKP was built without CUDA support");
}

BatchWitnessBus CudaVmEngine::run_batch_witness(
    const std::vector<uint32_t>&, const std::vector<uint32_t>&, uint32_t, CudaLinearKernelMode, bool, bool) {
    throw std::runtime_error("ArchZKP was built without CUDA support");
}

void CudaVmEngine::test_imma_gemm_exact(
    const int32_t*, const uint8_t*, int64_t*, uint32_t, uint32_t, uint32_t) {
    throw std::runtime_error("ArchZKP was built without CUDA support");
}
#endif

}  // namespace archzkp
