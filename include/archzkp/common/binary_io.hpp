#pragma once

#include "archzkp/common/tier_config.hpp"
#include "archzkp/common/types.hpp"

#include <cstring>
#include <fstream>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace archzkp {

// Bounds-checked canonical little-endian binary serializer
class BinaryWriter {
public:
    void reserve(size_t n) { buf_.reserve(n); }
    const std::vector<uint8_t>& data() const noexcept { return buf_; }
    size_t size() const noexcept { return buf_.size(); }

    void write_u8(uint8_t v) { buf_.push_back(v); }

    void write_u32_le(uint32_t v) {
        for (int i = 0; i < 4; ++i) {
            buf_.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xFFU));
        }
    }

    void write_u64_le(uint64_t v) {
        for (int i = 0; i < 8; ++i) {
            buf_.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xFFULL));
        }
    }

    void write_i32_le(int32_t v) { write_u32_le(static_cast<uint32_t>(v)); }
    void write_i64_le(int64_t v) { write_u64_le(static_cast<uint64_t>(v)); }

    void write_fp_raw(uint64_t canonical_fp) {
        if (canonical_fp >= GOLDILOCKS_P) {
            throw std::invalid_argument("BinaryWriter::write_fp_raw: non-canonical Goldilocks residue >= P");
        }
        write_u64_le(canonical_fp);
    }

    void write_bytes(std::span<const uint8_t> b) {
        buf_.insert(buf_.end(), b.begin(), b.end());
    }

    void write_fixed_magic(const char magic[8]) {
        buf_.insert(buf_.end(), reinterpret_cast<const uint8_t*>(magic),
                    reinterpret_cast<const uint8_t*>(magic) + 8);
    }

    void write_string(const std::string& s) {
        if (s.size() > 0xFFFFFFFFULL) {
            throw std::overflow_error("String too long for u32 length prefix");
        }
        write_u32_le(static_cast<uint32_t>(s.size()));
        buf_.insert(buf_.end(), s.begin(), s.end());
    }

    void save_to_file(const std::string& path) const {
        std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
        if (!ofs) {
            throw std::runtime_error("Failed to open file for writing: " + path);
        }
        ofs.write(reinterpret_cast<const char*>(buf_.data()), static_cast<std::streamsize>(buf_.size()));
        if (!ofs) {
            throw std::runtime_error("Failed while writing file: " + path);
        }
    }

private:
    std::vector<uint8_t> buf_;
};

// Bounds-checked canonical little-endian binary deserializer
class BinaryReader {
public:
    explicit BinaryReader(std::span<const uint8_t> buf) : buf_(buf), pos_(0) {}

    size_t pos() const noexcept { return pos_; }
    size_t remaining() const noexcept { return buf_.size() - pos_; }
    bool eof() const noexcept { return pos_ == buf_.size(); }

    uint8_t read_u8() {
        require(1);
        return buf_[pos_++];
    }

    uint32_t read_u32_le() {
        require(4);
        uint32_t v = 0;
        for (int i = 0; i < 4; ++i) {
            v |= static_cast<uint32_t>(buf_[pos_++]) << (8 * i);
        }
        return v;
    }

    uint64_t read_u64_le() {
        require(8);
        uint64_t v = 0;
        for (int i = 0; i < 8; ++i) {
            v |= static_cast<uint64_t>(buf_[pos_++]) << (8 * i);
        }
        return v;
    }

    int32_t read_i32_le() { return static_cast<int32_t>(read_u32_le()); }
    int64_t read_i64_le() { return static_cast<int64_t>(read_u64_le()); }

    // Canonical Goldilocks wire reader: rejects non-canonical u64 >= GOLDILOCKS_P
    uint64_t read_fp_raw() {
        const uint64_t v = read_u64_le();
        if (v >= GOLDILOCKS_P) {
            throw std::runtime_error("BinaryReader::read_fp_raw: non-canonical Goldilocks residue >= P");
        }
        return v;
    }

    std::span<const uint8_t> read_bytes(size_t n) {
        require(n);
        auto out = buf_.subspan(pos_, n);
        pos_ += n;
        return out;
    }

    void expect_fixed_magic(const char expected[8]) {
        auto s = read_bytes(8);
        if (std::memcmp(s.data(), expected, 8) != 0) {
            throw std::runtime_error("Invalid binary container magic header");
        }
    }

    std::string read_string(size_t max_len = (1U << 20)) {
        const uint32_t n = read_u32_le();
        if (n > max_len) {
            throw std::runtime_error("String length exceeds allowed maximum");
        }
        auto b = read_bytes(n);
        return std::string(reinterpret_cast<const char*>(b.data()), b.size());
    }

    static std::vector<uint8_t> load_file_exact(const std::string& path, size_t expected_bytes) {
        std::ifstream ifs(path, std::ios::binary);
        if (!ifs) {
            throw std::runtime_error("Failed to open file for reading: " + path);
        }
        ifs.seekg(0, std::ios::end);
        const auto pos = ifs.tellg();
        if (!ifs || pos < 0) {
            throw std::runtime_error("Failed to stat file size: " + path);
        }
        const uint64_t sz_u64 = static_cast<uint64_t>(pos);
        if (sz_u64 != static_cast<uint64_t>(expected_bytes)) {
            throw std::runtime_error("File byte size mismatch for " + path + ": got " +
                                     std::to_string(sz_u64) + ", expected exact " +
                                     std::to_string(expected_bytes));
        }
        std::vector<uint8_t> data(expected_bytes);
        ifs.seekg(0, std::ios::beg);
        if (!ifs) {
            throw std::runtime_error("Failed to seek file to beginning: " + path);
        }
        constexpr size_t kReadChunk = 64ULL * 1024ULL * 1024ULL;
        size_t off = 0;
        while (off < expected_bytes) {
            const size_t step = (expected_bytes - off < kReadChunk) ? (expected_bytes - off) : kReadChunk;
            ifs.read(reinterpret_cast<char*>(data.data() + off), static_cast<std::streamsize>(step));
            if (!ifs || static_cast<size_t>(ifs.gcount()) != step) {
                throw std::runtime_error("Failed while reading file: " + path);
            }
            off += step;
        }
        return data;
    }

    static std::vector<uint8_t> load_file_bounded(const std::string& path, size_t max_bytes) {
        std::ifstream ifs(path, std::ios::binary);
        if (!ifs) {
            throw std::runtime_error("Failed to open file for reading: " + path);
        }
        ifs.seekg(0, std::ios::end);
        const auto pos = ifs.tellg();
        if (!ifs || pos < 0) {
            throw std::runtime_error("Failed to stat file size: " + path);
        }
        const uint64_t sz_u64 = static_cast<uint64_t>(pos);
        if (sz_u64 > static_cast<uint64_t>(max_bytes) ||
            sz_u64 > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
            throw std::runtime_error("File byte size exceeds maximum allowed (" +
                                     std::to_string(sz_u64) + " > " + std::to_string(max_bytes) +
                                     "): " + path);
        }
        const size_t sz = static_cast<size_t>(sz_u64);
        std::vector<uint8_t> data(sz);
        ifs.seekg(0, std::ios::beg);
        if (!ifs) {
            throw std::runtime_error("Failed to seek file to beginning: " + path);
        }
        constexpr size_t kReadChunk = 64ULL * 1024ULL * 1024ULL;
        size_t off = 0;
        while (off < sz) {
            const size_t step = (sz - off < kReadChunk) ? (sz - off) : kReadChunk;
            ifs.read(reinterpret_cast<char*>(data.data() + off), static_cast<std::streamsize>(step));
            if (!ifs || static_cast<size_t>(ifs.gcount()) != step) {
                throw std::runtime_error("Failed while reading file: " + path);
            }
            off += step;
        }
        return data;
    }

    static std::vector<uint8_t> load_file(const std::string& path) {
        constexpr uint64_t kDefaultMaxBytes = (sizeof(size_t) >= 8)
                                                  ? (32ULL * 1024ULL * 1024ULL * 1024ULL)
                                                  : (1024ULL * 1024ULL * 1024ULL);
        return load_file_bounded(path, static_cast<size_t>(kDefaultMaxBytes));
    }

private:
    void require(size_t n) const {
        if (n > buf_.size() - pos_) {
            throw std::out_of_range("BinaryReader unexpected EOF");
        }
    }

    std::span<const uint8_t> buf_;
    size_t pos_;
};

// Canonical 44-table static bundle schema in C_M (depends ONLY on TierConfig)
struct StaticTableDesc {
    std::string name;
    std::vector<uint32_t> shape;
    uint64_t num_elems;
    bool is_signed;  // true for W, beta, gamma; false for unsigned routing indices/masks/scales
};

inline constexpr char AZKP_TOK_MAGIC[8]   = {'A', 'Z', 'K', 'P', 'T', 'O', 'K', '1'};
inline constexpr char AZKP_MODEL_MAGIC[8] = {'A', 'Z', 'K', 'P', 'M', 'D', 'L', '1'};

inline std::vector<StaticTableDesc> build_static_table_schema(const TierConfig& t) {
    const uint32_t D = t.D;
    auto mk = [](const char* name, std::initializer_list<uint32_t> shp, bool is_signed) {
        uint64_t prod = 1ULL;
        for (uint32_t dim : shp) prod *= static_cast<uint64_t>(dim);
        return StaticTableDesc{name, std::vector<uint32_t>(shp), prod, is_signed};
    };
    return {
        mk("active_drawer",  {t.S_cap},         false),
        mk("W",              {t.R_cap, D, D},   true),
        mk("is_real_emb",    {t.B_emb_max},     false),
        mk("dst_emb",        {t.B_emb_max},     false),
        mk("emb_base",       {t.B_emb_max},     false),
        mk("is_real_mm",     {t.I_mm},          false),
        mk("src_X",          {t.I_mm},          false),
        mk("acc_slot",       {t.I_mm},          false),
        mk("wid",            {t.I_mm},          false),
        mk("is_real_lin",    {t.N_lin},         false),
        mk("dst_lin",        {t.N_lin},         false),
        mk("res_en",         {t.N_lin},         false),
        mk("src_res",        {t.N_lin},         false),
        mk("fanin_lin",      {t.N_lin},         false),
        mk("beta",           {t.N_lin, D},      true),
        mk("is_real_norm",   {t.B_norm},        false),
        mk("src_norm",       {t.B_norm},        false),
        mk("dst_norm",       {t.B_norm},        false),
        mk("grp_id",         {t.B_norm},        false),
        mk("valid_norm_col", {t.B_norm, D},     false),
        mk("gamma",          {t.B_norm, D},     true),
        mk("b_grp",          {t.G_norm},        false),
        mk("pivot_norm",     {t.G_norm},        false),
        mk("count_norm",     {t.G_norm},        false),
        mk("eff_dim",        {t.G_norm},        false),
        mk("m_dim",          {t.G_norm},        false),
        mk("eps_scaled",     {t.G_norm},        false),
        mk("num_scale",      {t.G_norm},        false),
        mk("is_real_rope",   {t.B_rope},        false),
        mk("src_rope",       {t.B_rope},        false),
        mk("dst_rope",       {t.B_rope},        false),
        mk("rope_amp",       {t.B_rope},        false),
        mk("Omega",          {t.B_rope, D / 2}, false),
        mk("is_real_swiglu", {t.B_swiglu},      false),
        mk("src_gate",       {t.B_swiglu},      false),
        mk("src_up",         {t.B_swiglu},      false),
        mk("dst_swiglu",     {t.B_swiglu},      false),
        mk("is_real_attn",   {t.B_attn},        false),
        mk("src_Q",          {t.B_attn},        false),
        mk("src_K",          {t.B_attn},        false),
        mk("src_V",          {t.B_attn},        false),
        mk("dst_O",          {t.B_attn},        false),
        mk("q_scale",        {t.B_attn},        false),
        mk("W_swa",          {t.B_attn},        false),
    };
}

inline constexpr size_t NUM_STATIC_TABLES = 44;

}  // namespace archzkp
