#include "archzkp/common/binary_io.hpp"
#include "archzkp/common/tier_config.hpp"
#include "archzkp/common/types.hpp"
#include "archzkp/crypto/crypto.hpp"
#include "archzkp/field/field.hpp"
#include "archzkp/ntt/ntt.hpp"
#include "archzkp/pcs/pcs.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#if !defined(_WIN32)
#include <sys/stat.h>
#include <unistd.h>
#endif

#if defined(ARCHZKP_CUDA_ENABLED)
#include <cuda_runtime.h>
#endif

namespace {

using namespace archzkp;

Seed256 make_seed(uint8_t tag) {
    Seed256 s{};
    for (size_t i = 0; i < 32; ++i) {
        s[i] = static_cast<uint8_t>((tag * 37U + i * 13U + 7U) & 0xFFU);
    }
    return s;
}

std::vector<Fp> make_random_fp(uint64_t seed_id, size_t n) {
    const PrfDeriver prf(make_seed(static_cast<uint8_t>(seed_id & 0xFFU)));
    std::vector<Fp> out(n);
    prf.fill_fp_blinders(static_cast<uint32_t>(seed_id), 0ULL, out);
    return out;
}

template <typename Fn>
bool expect_throws(Fn&& fn) {
    try {
        fn();
        return false;
    } catch (const std::exception&) {
        return true;
    }
}

template <typename T>
void rs_encode_rows_folded_ref(std::span<const T> coeffs_kpoly,
                               size_t num_rows,
                               size_t k_msg,
                               size_t b_tail,
                               uint32_t rate_inv,
                               std::span<T> cw_out) {
    const size_t k_poly = k_msg + b_tail;
    const size_t n_code = k_msg * static_cast<size_t>(rate_inv);
    ARCHZKP_CHECK(coeffs_kpoly.size() == num_rows * k_poly);
    ARCHZKP_CHECK(cw_out.size() == num_rows * n_code);
    const uint32_t log_r = log2_exact_u64(rate_inv);
    const uint32_t log_n = log2_exact_u64(n_code);
    const Fp omega_r = (log_r > 0U) ? primitive_root_of_unity(log_r) : Fp::one();
    const Fp omega_n = (log_n > 0U) ? primitive_root_of_unity(log_n) : Fp::one();

    std::vector<T> buf(k_msg);
    for (size_t r = 0; r < num_rows; ++r) {
        const T* src = coeffs_kpoly.data() + r * k_poly;
        T* dst = cw_out.data() + r * n_code;
        for (uint32_t c = 0; c < rate_inv; ++c) {
            const Fp shift = omega_r.pow(c);
            const Fp coset_step = omega_n.pow(c);
            Fp cur = Fp::one();
            for (size_t i = 0; i < k_msg; ++i) {
                T v = src[i];
                if (i < b_tail) {
                    v += src[k_msg + i] * shift;
                }
                buf[i] = v * cur;
                cur *= coset_step;
            }
            if (k_msg > 1) {
                if constexpr (std::is_same_v<T, Fp>) {
                    ntt_forward_fp(buf);
                } else {
                    ntt_forward_ext(buf);
                }
            }
            for (size_t q = 0; q < k_msg; ++q) {
                dst[q * static_cast<size_t>(rate_inv) + c] = buf[q];
            }
        }
    }
}

void test_compact_fp_ranges_and_residency() {
    using Codec = CompactFpRowSource::Codec;
    const auto reg = RegimeParams::make_fast_test(SecurityRegime::JOHNSON_OOD);
    const std::array regs{TableRegistration::make("mixed", {2U, 128U})};
    const auto b_tail = reg.per_opening_blinding_slots() + 3ULL * reg.num_ood_samples;
    const auto layout = JointMatrixLayout::build(0, false, regs, 128, b_tail, reg, false, 0, true);
    const size_t total = layout.m_rows * layout.k_data;
    const std::array fp{Fp(17), Fp(23), Fp(66)};
    const std::array<uint8_t, 2> u8{37, 255};
    const std::array<uint32_t, 2> u32{60000, UINT32_MAX};
    const std::array<int32_t, 2> i32{INT32_MIN, 70};
    const std::array<uint8_t, 9> packed{0, 0, 0xf8, 0xff, 0xff, 7, 0xff, 0xff, 0xff};
    const auto bytes = [](const auto& values) {
        return std::span(reinterpret_cast<const uint8_t*>(values.data()), sizeof(values));
    };
    const std::vector<CompactFpRowSource::Segment> segments{
        {1, 2, Codec::FP64, bytes(fp).first(2 * sizeof(Fp))},
        {3, 1, Codec::FP64, bytes(fp).last(sizeof(Fp))},
        {5, 1, Codec::IMPLICIT_ZERO, {}},
        {7, 2, Codec::U8, bytes(u8)},
        {9, 2, Codec::U16, bytes(packed).subspan(1, 4)},
        {11, 2, Codec::U32, bytes(u32)},
        {13, 2, Codec::I32_MOD_P, bytes(i32)},
        {15, 3, Codec::PACKED_INT20_SIGNED, bytes(packed)},
        {18, 3, Codec::PACKED_INT20_BIAS_LO16, bytes(packed)},
        {127, 3, Codec::PACKED_INT20_BIAS_HI4, bytes(packed)},
    };
    std::vector<Fp> legacy(total, Fp(99));
    auto source = std::make_shared<CompactFpRowSource>(layout.m_rows, layout.k_data, segments,
                                                     std::vector<std::shared_ptr<const void>>{}, legacy);
    auto expect = std::vector<Fp>(total);
    std::copy(fp.begin(), fp.end(), expect.begin() + 1);
    expect[7] = Fp(37);
    expect[8] = Fp(255);
    for (size_t i = 0; i < 2; ++i) {
        uint16_t v;
        std::memcpy(&v, packed.data() + 1 + 2 * i, sizeof(v));
        expect[9 + i] = Fp(v);
        expect[11 + i] = Fp(u32[i]);
        expect[13 + i] = Fp::from_signed(i32[i]);
    }
    expect[15] = Fp::from_signed(-524288);
    expect[16] = Fp(524287);
    expect[17] = Fp::from_signed(-1);
    expect[19] = expect[20] = Fp(65535);
    expect[128] = Fp(15);
    expect[129] = Fp(7);

    ARCHZKP_CHECK(source->try_dense_fp_range(1, 2).data() == fp.data());
    for (auto [offset, count] : std::array<std::pair<size_t, size_t>, 10>{{
             {0, 1}, {1, 0}, {2, 2}, {5, 1}, {7, 2}, {11, 1}, {15, 1}, {127, 3},
             {total, 1}, {1, SIZE_MAX}}}) {
        ARCHZKP_CHECK(source->try_dense_fp_range(offset, count).empty());
    }
    std::vector<Fp> read(total, Fp(99));
    source->read_fp(0, read);
    ARCHZKP_CHECK(read == expect);
    source->read_fp(total, {});
    ARCHZKP_CHECK(expect_throws([&] { source->read_fp(total, std::span<Fp>(read).first(1)); }));

    const std::array<std::span<const Fp>, 1> data{expect};
    const auto seed = make_seed(43);
    const auto ref = JointMasterTree::commit_fp(layout, seed, data, false);
    auto compact = JointMasterTree::commit_fp_compact(layout, seed, source, false);
    ARCHZKP_CHECK(compact.root() == ref.root() && compact.static_ood_evals() == ref.static_ood_evals());
    ARCHZKP_CHECK(compact.try_dense_fp_range(7, 1).empty());
    ARCHZKP_CHECK(compact.try_dense_fp_range(3, 1).data() == fp.data() + 2);
    compact.read_table_fp_range(0, 124, std::span<Fp>(read).first(9));
    ARCHZKP_CHECK(std::equal(read.begin(), read.begin() + 9, expect.begin() + 124));
    ARCHZKP_CHECK(expect_throws([&] { compact.read_table_fp_range(0, SIZE_MAX, {}); }));
    ARCHZKP_CHECK(!compact.try_promote_compact_to_device(SIZE_MAX) && !source->has_device_segments());

#if defined(ARCHZKP_CUDA_ENABLED)
    if (is_cuda_available()) {
        Fp* d_out = nullptr;
        cudaStream_t stream = nullptr;
        ARCHZKP_CHECK(cudaMalloc(&d_out, read.size() * sizeof(Fp)) == cudaSuccess);
        ARCHZKP_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) == cudaSuccess);
        const auto check_device_decode = [&](const CompactFpRowSource& src) {
            const size_t count = read.size() - 1;
            ARCHZKP_CHECK(cuda::cuda_decode_compact_fp_range(src, 1, count, d_out, stream));
            ARCHZKP_CHECK(cudaStreamSynchronize(stream) == cudaSuccess);
            ARCHZKP_CHECK(cudaMemcpy(read.data(), d_out, count * sizeof(Fp), cudaMemcpyDeviceToHost) == cudaSuccess);
            ARCHZKP_CHECK(std::equal(read.begin(), read.begin() + count, expect.begin() + 1));
            ARCHZKP_CHECK(!cuda::cuda_decode_compact_fp_range(src, 1, SIZE_MAX, d_out, stream));
        };
        check_device_decode(*source);
        ARCHZKP_CHECK(source->try_promote_compact_range_to_device(15, 3, 0));
        const auto packed_residency = [&] {
            const auto snapshot = source->lock_device_segments_in_range(15, 3);
            ARCHZKP_CHECK(snapshot.segments().size() == 1 && snapshot.segments().front().device_bytes);
            return snapshot.segments().front();
        }();
        ARCHZKP_CHECK(compact.try_promote_compact_to_device(0) && source->has_device_segments());
        const auto promoted = [&] {
            const auto snapshot = source->lock_device_segments_in_range(0, total);
            return std::vector(snapshot.segments().begin(), snapshot.segments().end());
        }();
        const auto* d_packed = static_cast<const uint8_t*>(promoted[7].device_bytes);
        ARCHZKP_CHECK(d_packed == packed_residency.device_bytes && promoted[4].device_bytes == d_packed + 1 &&
                      promoted[8].device_bytes == d_packed && promoted[9].device_bytes == d_packed);
        for (size_t i : {4, 7, 8, 9}) ARCHZKP_CHECK(promoted[i].device_owner == packed_residency.device_owner);
        check_device_decode(*source);

        auto mixed_segments = std::vector(promoted.begin(), promoted.end());
        mixed_segments[0].bytes = {};
        mixed_segments[7].bytes = {};
        auto mixed = std::make_shared<CompactFpRowSource>(layout.m_rows, layout.k_data, std::move(mixed_segments));
        mixed->release_device_segments();
        ARCHZKP_CHECK(mixed->has_device_segments() && mixed->try_dense_fp_range(1, 1).empty());
        ARCHZKP_CHECK(!mixed->try_promote_compact_to_device(SIZE_MAX));
        const auto evicted = mixed->segments_in_range(0, total);
        ARCHZKP_CHECK(evicted[0].device_bytes == promoted[0].device_bytes && evicted[7].device_bytes == d_packed);
        ARCHZKP_CHECK(evicted[8].device_bytes == nullptr && !evicted[8].device_owner);
        check_device_decode(*mixed);
        mixed->read_fp(0, read);
        ARCHZKP_CHECK(read == expect);

        auto device_segments = std::vector(promoted.begin(), promoted.end());
        for (auto& segment : device_segments) segment.bytes = {};
        auto device_only = std::make_shared<CompactFpRowSource>(layout.m_rows, layout.k_data,
                                                               std::move(device_segments));
        compact.release_compact_device_cache();
        device_only->release_device_segments();
        ARCHZKP_CHECK(!source->has_device_segments() && device_only->has_device_segments());
        check_device_decode(*device_only);
        device_only->read_fp(0, read);
        ARCHZKP_CHECK(read == expect);
        const auto seed1 = make_seed(44);
        auto pair = JointMasterTree::commit_fp_compact_pair(layout, seed, layout, seed1, device_only, true);
        const auto gpu = JointMasterTree::commit_fp_compact(layout, seed, device_only, true);
        ARCHZKP_CHECK(gpu.root() == ref.root() && gpu.static_ood_evals() == ref.static_ood_evals());
        std::array<Fp, 17> slice;
        gpu.read_table_fp_range(0, 2, slice);
        ARCHZKP_CHECK(std::equal(slice.begin(), slice.end(), expect.begin() + 2));
        ARCHZKP_CHECK(pair.first.root() == ref.root() && pair.second.root() ==
                      JointMasterTree::commit_fp(layout, seed1, data, false).root());
        const std::array<uint64_t, 3> cols{0, 5, 29};
        CapMerkleOpening want_path, gpu_path;
        std::vector<Fp> want_cols, gpu_cols;
        std::vector<ExtField> ext_cols, mask_cols;
        ref.open_columns(cols, reg.cap_depth, want_path, want_cols, ext_cols, mask_cols, 0);
        gpu.open_columns(cols, reg.cap_depth, gpu_path, gpu_cols, ext_cols, mask_cols, 1);
        ARCHZKP_CHECK(want_cols == gpu_cols && want_path.sibling_hashes == gpu_path.sibling_hashes);
        ARCHZKP_CHECK(cudaStreamDestroy(stream) == cudaSuccess && cudaFree(d_out) == cudaSuccess);

        // Eviction must fence a nonblocking decoder stream and drop the last owner.
        // More than 64 descriptors exercise the device descriptor buffer as well.
        constexpr size_t segment_count = 80;
        constexpr size_t segment_elems = 1ULL << 14;
        constexpr size_t span_elems = segment_count * (segment_elems + 1);
        std::vector<uint32_t> packed_bulk(segment_count * segment_elems, 0x12345678U);
        const auto bytes_bulk = std::as_bytes(std::span(packed_bulk));
        std::vector<CompactFpRowSource::Segment> bulk_segments;
        for (size_t i = 0; i < segment_count; ++i) {
            const size_t off = i * segment_elems * sizeof(uint32_t);
            bulk_segments.push_back({i * (segment_elems + 1), segment_elems, Codec::U32,
                                     {reinterpret_cast<const uint8_t*>(bytes_bulk.data() + off),
                                      segment_elems * sizeof(uint32_t)}});
        }
        CompactFpRowSource bulk(1, span_elems, std::move(bulk_segments));
        ARCHZKP_CHECK(cudaMalloc(&d_out, span_elems * sizeof(Fp)) == cudaSuccess);
        ARCHZKP_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) == cudaSuccess);
        ARCHZKP_CHECK(bulk.try_promote_compact_to_device(0));
        std::weak_ptr<void> owner;
        {
            const auto snapshot = bulk.lock_device_segments_in_range(0, span_elems);
            owner = snapshot.segments().front().device_owner;
            ARCHZKP_CHECK(!owner.expired());
        }
        ARCHZKP_CHECK(cuda::cuda_decode_compact_fp_range(bulk, 0, span_elems, d_out, stream));
        // Queue an inline-descriptor decode too, which leaves no temporary cudaFree to fence it.
        constexpr size_t tail_offset = (segment_count - 2) * (segment_elems + 1);
        ARCHZKP_CHECK(cuda::cuda_decode_compact_fp_range(bulk, tail_offset, span_elems - tail_offset,
                                                        d_out + tail_offset, stream));
        const size_t free_resident = cuda::cuda_query_free_vram_bytes();
        std::thread eviction([&] { bulk.release_device_segments(); });
        eviction.join();
        ARCHZKP_CHECK(cudaStreamQuery(stream) == cudaSuccess && !bulk.has_device_segments() && owner.expired());
        ARCHZKP_CHECK(cuda::cuda_query_free_vram_bytes() > free_resident);
        const auto check_bulk = [&] {
            for (size_t i = 0; i < segment_count; ++i) {
                std::array<Fp, 2> pair;
                ARCHZKP_CHECK(cudaMemcpy(pair.data(), d_out + (i + 1) * (segment_elems + 1) - 2,
                                          sizeof(pair), cudaMemcpyDeviceToHost) == cudaSuccess);
                ARCHZKP_CHECK(pair[0] == Fp(packed_bulk[i * segment_elems]) && pair[1] == Fp::zero());
            }
        };
        check_bulk();

        // Queue host-backed decodes with distinct inputs on two streams before releasing scratch.
        for (size_t i = 0; i < segment_count; ++i) {
            std::fill_n(packed_bulk.data() + i * segment_elems, segment_elems, static_cast<uint32_t>(i + 1));
        }
        cudaStream_t alternate = nullptr;
        ARCHZKP_CHECK(cudaStreamCreateWithFlags(&alternate, cudaStreamNonBlocking) == cudaSuccess);
        constexpr size_t split = span_elems / 2;
        ARCHZKP_CHECK(cuda::cuda_decode_compact_fp_range(bulk, 0, split, d_out, stream));
        ARCHZKP_CHECK(cuda::cuda_decode_compact_fp_range(bulk, split, split, d_out + split, alternate));
        cuda::cuda_release_compact_decode_scratch();
        check_bulk();
        ARCHZKP_CHECK(cudaStreamDestroy(alternate) == cudaSuccess);
        ARCHZKP_CHECK(cudaStreamDestroy(stream) == cudaSuccess && cudaFree(d_out) == cudaSuccess);
    }
#endif
    std::cout << "  [OK] Compact PCS ranges, codecs, gaps and residency\n";
}

#if defined(ARCHZKP_CUDA_ENABLED)
void set_test_env(const char* name, const char* value) {
#if defined(_WIN32)
    ARCHZKP_CHECK(_putenv_s(name, value ? value : "") == 0);
#else
    ARCHZKP_CHECK((value ? setenv(name, value, 1) : unsetenv(name)) == 0);
#endif
}

void test_b0_opening_parity(bool capped) {
    const auto reg = RegimeParams::make_fast_test(SecurityRegime::JOHNSON_OOD);
    constexpr size_t kData = 8192;
    const std::array regs{TableRegistration::make("b0_opening", {2U, kData})};
    const auto lay = JointMatrixLayout::build(0, false, regs, kData, 128, reg, true, 128);
    constexpr size_t kTile = detail::HostMerkleTiles::kTileLeaves;
    ARCHZKP_CHECK(lay.n_code >= 2 * kTile);

    const Seed256 seed = make_seed(163);
    constexpr uint32_t kTreeTag = 0x20000000U;
    constexpr uint32_t kB0Stream = 0x10000000U;
    const PrfDeriver prf(seed);
    std::vector<ExtField> b1(lay.k_zk), b1_cw(lay.n_zk_code);
    for (size_t i = 0; i < b1.size(); ++i) b1[i] = prf.derive_ext_blinder(0x11000000U, i);
    rs_encode_rows_ext(b1, 1, lay.k_zk, lay.rate_inv, b1_cw, false);
    std::vector<ExtField> b0(lay.k_poly), b0_cw(lay.n_code);
    for (size_t i = 0; i < b0.size(); ++i) b0[i] = prf.derive_ext_blinder(kB0Stream, i);
    rs_encode_rows_folded_ref<ExtField>(b0, 1, lay.k_msg, lay.b_tail, lay.rate_inv, b0_cw);

    const char* host_env = std::getenv("ARCHZKP_PCS_B0_HOST_MIB");
    const std::optional<std::string> saved_limit = host_env ? std::optional<std::string>(host_env) : std::nullopt;
    set_test_env("ARCHZKP_PCS_B0_HOST_MIB", "128");
    {
        const std::array<uint64_t, 7> cols{0, lay.rate_inv - 1, lay.rate_inv, kTile - 1, kTile, lay.n_code - 1, kTile};
        std::array<Salt128, cols.size()> salts;
        std::array<Fp, cols.size()> xs;
        for (size_t i = 0; i < cols.size(); ++i) {
            salts[i] = prf.derive_column_salt(kTreeTag, cols[i]);
            xs[i] = ntt_domain_point(lay.n_code, cols[i]);
        }
        cuda::CudaCodeSwitchWorkspace full, tiled;
        cuda::GpuCommitResult full_result, tiled_result;
        ExtField dot;
        ARCHZKP_CHECK(full.init_tree_b0_and_q(lay, seed, kB0Stream, kTreeTag, b1_cw, {}, {}, true, full_result, dot));
        if (!capped) ARCHZKP_CHECK(full_result.gpu_tree_nodes && !full_result.host_merkle_tiles);
        ARCHZKP_CHECK(tiled.init_tree_b0_and_q(lay, seed, kB0Stream, kTreeTag, b1_cw, {}, {}, true, tiled_result, dot,
                                              UINT64_MAX));
        ARCHZKP_CHECK(tiled_result.host_merkle_tiles && !tiled_result.gpu_tree_nodes);
        ARCHZKP_CHECK(tiled_result.root == full_result.root);
        const auto expected = [&] {
            if (full_result.gpu_tree_nodes) {
                return cuda::cuda_extract_cap_merkle_opening_from_gpu_tree(
                    full_result.gpu_tree_nodes.get(), lay.n_code, reg.cap_depth, cols, salts);
            }
            ARCHZKP_CHECK(full_result.host_merkle_tiles);
            std::vector<Digest256> leaves(lay.n_code), nodes;
            for (size_t col = 0; col < leaves.size(); ++col) {
                const std::array values{b0_cw[col], b1_cw[col & (b1_cw.size() - 1)]};
                leaves[col] = hash_aux_tree_leaf_ext(kTreeTag, 2U, lay.n_code, col,
                                                     prf.derive_column_salt(kTreeTag, col), values);
            }
            build_merkle_tree_from_leaves(leaves, nodes, /*prefer_cuda=*/false);
            ARCHZKP_CHECK(nodes[1] == full_result.root);
            return extract_cap_merkle_opening(nodes, lay.n_code, reg.cap_depth, cols, salts);
        }();
        CapMerkleOpening sliced;
        ARCHZKP_CHECK(tiled.recompute_and_open_b0_merkle(kTreeTag, lay.k_zk, lay.rate_inv, seed, b1_cw,
                                                         reg.cap_depth, cols, salts, full_result.root, sliced));
        ARCHZKP_CHECK(sliced.cap_nodes == expected.cap_nodes && sliced.col_salts == expected.col_salts &&
                      sliced.sibling_hashes == expected.sibling_hashes);
        std::array<ExtField, cols.size()> opened;
        tiled.open_b0_columns(xs, opened);
        for (size_t i = 0; i < cols.size(); ++i) ARCHZKP_CHECK(opened[i] == b0_cw[cols[i]]);
    }

    // Explicitly exercise BOTH TreeKeep Half-Merkle and HostMerkleTiles fallback on CUDA (n_code = 2^22).
    if (!capped && cuda::cuda_query_free_vram_bytes() >= (2ULL << 30)) {
        constexpr size_t kHalfData = 524288;  // rate_inv=8 -> n_code = 2^22 (full=256 MiB, half=128 MiB)
        const std::array half_regs{TableRegistration::make("half_merkle_tbl", {2U, kHalfData})};
        const auto half_lay = JointMatrixLayout::build(1, false, half_regs, kHalfData, 64, reg, false, 0, false);
        ARCHZKP_CHECK(half_lay.n_code == (1ULL << 22) && half_lay.tree_depth == 22U);
        const uint64_t full_tree_bytes = 2ULL * half_lay.n_code * 32ULL;
        const uint64_t half_tree_bytes = half_lay.n_code * 32ULL;
        const uint64_t margin_bytes = 64ULL << 20;

        // 1. CudaCodeSwitchWorkspace B_0 commit: intermediate reserve -> Half-Merkle; tight reserve -> HostMerkleTiles
        {
            const uint64_t free_vram = static_cast<uint64_t>(cuda::cuda_query_free_vram_bytes());
            const uint64_t inter_reserve =
                (free_vram > full_tree_bytes) ? (free_vram - full_tree_bytes + margin_bytes) : 0ULL;
            const uint64_t tight_reserve =
                (free_vram > half_tree_bytes / 2ULL) ? (free_vram - half_tree_bytes / 2ULL) : UINT64_MAX;

            cuda::CudaCodeSwitchWorkspace half_ws, tight_ws;
            cuda::GpuCommitResult half_res, tight_res;
            ExtField dot_half, dot_tight;
            ARCHZKP_CHECK(half_ws.init_tree_b0_and_q(
                half_lay, seed, kB0Stream, kTreeTag, {}, {}, {}, true, half_res, dot_half, inter_reserve));
            ARCHZKP_CHECK(half_res.gpu_tree_nodes != nullptr && half_res.gpu_tree_is_half &&
                          !half_res.host_merkle_tiles);
            half_ws.release_all();
            half_res.gpu_tree_nodes.reset();

            ARCHZKP_CHECK(tight_ws.init_tree_b0_and_q(
                half_lay, seed, kB0Stream, kTreeTag, {}, {}, {}, true, tight_res, dot_tight, tight_reserve));
            ARCHZKP_CHECK(tight_res.host_merkle_tiles && !tight_res.gpu_tree_nodes && !tight_res.gpu_tree_is_half);
            ARCHZKP_CHECK(half_res.root == tight_res.root);
        }

        // 2. JointMasterTree::commit_fp_compact: Half-Merkle commit + open_columns + VerifierPcsSession + HostMerkleTiles fallback
        const uint64_t free_before_master = static_cast<uint64_t>(cuda::cuda_query_free_vram_bytes());
        if (free_before_master >= (26ULL << 30)) {
            auto half_data = std::make_shared<std::vector<Fp>>(make_random_fp(577, 2 * kHalfData));
            const auto half_bytes = std::span<const uint8_t>(
                reinterpret_cast<const uint8_t*>(half_data->data()), half_data->size() * sizeof(Fp));
            std::vector<CompactFpRowSource::Segment> segs{
                {0, half_data->size(), CompactFpRowSource::Codec::FP64, half_bytes}};
            auto src = std::make_shared<CompactFpRowSource>(
                half_lay.m_rows, half_lay.k_data, std::move(segs),
                std::vector<std::shared_ptr<const void>>{half_data}, *half_data);

            Digest256 half_root{};
            {
                const uint64_t inter_reserve = free_before_master - full_tree_bytes + margin_bytes;
                const auto half_tree = JointMasterTree::commit_fp_compact(half_lay, seed, src, true, inter_reserve);
                ARCHZKP_CHECK(half_tree.gpu_tree_is_half());
                half_root = half_tree.root();
                // M-2 guard: cap_layer / open_columns at cap_depth >= tree_depth must reject on half-tree
                ARCHZKP_CHECK(expect_throws([&]() { (void)half_tree.cap_layer(half_lay.tree_depth); }));

                // Full ProverPcsSession -> VerifierPcsSession round-trip exercising GPU Half-Merkle open_columns
                Transcript tr_p("M2_TREEKEEP_HALF_MERKLE");
                ProverPcsSession pcs_p(reg, make_seed(167), true);
                const uint32_t tid = pcs_p.register_tree(&half_tree, &tr_p);
                const auto pt = tr_p.squeeze_ext_vec("pt", half_lay.tables[0].log2_elems);
                const ExtField val = half_tree.eval_table_mle(0U, pt);
                pcs_p.add_open_public_claim(tid, 0U, pt, val);
                const auto prf = pcs_p.finalize_and_prove(tr_p);

                Transcript tr_v("M2_TREEKEEP_HALF_MERKLE");
                VerifierPcsSession pcs_v(reg);
                const uint32_t vtid = pcs_v.register_tree(half_tree.commitment(), &tr_v);
                const auto vpt = tr_v.squeeze_ext_vec("pt", half_lay.tables[0].log2_elems);
                pcs_v.add_open_public_claim(vtid, 0U, vpt, val);
                pcs_v.finalize_and_verify(prf, tr_v);
                ARCHZKP_CHECK(tr_v.state() == tr_p.state());
            }

            // Tight reserve leaves too little room even for Half-Merkle -> HostMerkleTiles fallback
            const uint64_t free_before_tight = static_cast<uint64_t>(cuda::cuda_query_free_vram_bytes());
            const uint64_t tight_reserve = free_before_tight - half_tree_bytes / 2ULL;
            const auto tight_tree = JointMasterTree::commit_fp_compact(half_lay, seed, src, true, tight_reserve);
            ARCHZKP_CHECK(!tight_tree.gpu_tree_is_half());
            ARCHZKP_CHECK(tight_tree.root() == half_root);
        }
    }

    const auto data = make_random_fp(566, 2 * kData);
    const std::array<std::span<const Fp>, 1> inputs{data};
    const auto tree = JointMasterTree::commit_fp(lay, seed, inputs, false);
    const auto prove = [&](bool gpu) {
        Transcript tr("M2_B0_OPENING_PARITY");
        ProverPcsSession pcs(reg, seed, gpu);
        const auto id = pcs.register_tree(&tree, &tr);
        const auto point = tr.squeeze_ext_vec("point", lay.tables[0].log2_elems);
        pcs.add_open_public_claim(id, 0, point, tree.eval_table_mle(0, point));
        BinaryWriter wire;
        pcs.finalize_and_prove(tr).serialize(wire);
        return std::make_pair(wire.data(), tr.state());
    };
    const auto reference = prove(false);
    ARCHZKP_CHECK(prove(true) == reference);
    if (capped) {
        set_test_env("ARCHZKP_PCS_B0_HOST_MIB", "0");
        ARCHZKP_CHECK(prove(true) == reference);
    }
    set_test_env("ARCHZKP_PCS_B0_HOST_MIB", saved_limit ? saved_limit->c_str() : nullptr);
    std::cout << "  [OK] b0 full heap, tiled retention and sliced opening parity\n";
}
#endif

// Compute matrix rank over F_P via Gaussian elimination (for Vandermonde blinding audit).
size_t matrix_rank_fp(std::vector<std::vector<Fp>> mat) {
    const size_t nrows = mat.size();
    if (nrows == 0) return 0;
    const size_t ncols = mat[0].size();
    size_t rank = 0;
    for (size_t col = 0; col < ncols && rank < nrows; ++col) {
        size_t pivot = rank;
        while (pivot < nrows && mat[pivot][col].is_zero()) ++pivot;
        if (pivot == nrows) continue;
        std::swap(mat[rank], mat[pivot]);
        const Fp inv_p = mat[rank][col].inv();
        for (size_t c = col; c < ncols; ++c) mat[rank][c] *= inv_p;
        for (size_t r = 0; r < nrows; ++r) {
            if (r == rank || mat[r][col].is_zero()) continue;
            const Fp factor = mat[r][col];
            for (size_t c = col; c < ncols; ++c) {
                mat[r][c] -= factor * mat[rank][c];
            }
        }
        ++rank;
    }
    return rank;
}

// Compute matrix rank over ExtField E = F_{P^3} via Gaussian elimination (for Johnson OOD blinding audit).
size_t matrix_rank_ext(std::vector<std::vector<ExtField>> mat) {
    const size_t nrows = mat.size();
    if (nrows == 0) return 0;
    const size_t ncols = mat[0].size();
    size_t rank = 0;
    for (size_t col = 0; col < ncols && rank < nrows; ++col) {
        size_t pivot = rank;
        while (pivot < nrows && mat[pivot][col].is_zero()) ++pivot;
        if (pivot == nrows) continue;
        std::swap(mat[rank], mat[pivot]);
        const ExtField inv_p = mat[rank][col].inv();
        for (size_t c = col; c < ncols; ++c) mat[rank][c] *= inv_p;
        for (size_t r = 0; r < nrows; ++r) {
            if (r == rank || mat[r][col].is_zero()) continue;
            const ExtField factor = mat[r][col];
            for (size_t c = col; c < ncols; ++c) {
                mat[r][c] -= factor * mat[rank][c];
            }
        }
        ++rank;
    }
    return rank;
}

void test_joint_packing_and_tensor_weights() {
    const auto reg = RegimeParams::make_fast_test(SecurityRegime::CA_D2);
    const std::vector<TableRegistration> regs = {
        TableRegistration::make("scalar_1", {}),
        TableRegistration::make("small_16", {16}),
        TableRegistration::make("med_64", {8, 8}),
        TableRegistration::make("exact_kdata", {16, 16}),
        TableRegistration::make("large_4rows", {4, 16, 16}),
    };
    const auto layout = JointMatrixLayout::build(
        /*tree_id=*/1, /*is_ext=*/false, regs, /*target_k_data=*/256,
        /*b_tail=*/64, reg, /*attach_periodic_mask=*/true, /*min_mask_slots=*/64);

    ARCHZKP_CHECK(layout.k_data == 256ULL);
    ARCHZKP_CHECK(layout.m_rows == 6ULL);  // row 0: 1+16+64, row 1: 256, rows 2..5: 1024
    ARCHZKP_CHECK(layout.k_msg == 512ULL); // >= k_zk=512 and >= 256+64
    ARCHZKP_CHECK(layout.n_code == 4096ULL);

    std::vector<std::vector<Fp>> owned;
    std::vector<std::span<const Fp>> spans;
    for (size_t i = 0; i < regs.size(); ++i) {
        owned.push_back(make_random_fp(10 + i, static_cast<size_t>(regs[i].num_elems)));
    }
    for (const auto& v : owned) spans.push_back(v);

    const auto tree = JointMasterTree::commit_fp(layout, make_seed(1), spans, /*prefer_cuda=*/false);
    Transcript tr("TEST_PACK");

    for (uint32_t tid = 0; tid < regs.size(); ++tid) {
        const auto pt = tr.squeeze_ext_vec("pt_" + std::to_string(tid), layout.tables[tid].log2_elems);
        const ExtField direct = tree.eval_table_mle(tid, pt);

        uint64_t row_start = 0;
        std::vector<ExtField> eq_row, col_pt;
        layout.table_point_to_tensor_weights(tid, pt, row_start, eq_row, col_pt);
        const auto eq_col = build_eq_table(col_pt);
        ARCHZKP_CHECK(eq_col.size() == layout.k_msg);
        // Verify tail coordinates are strictly zero!
        for (size_t c = static_cast<size_t>(layout.k_data); c < static_cast<size_t>(layout.k_msg); ++c) {
            ARCHZKP_CHECK(eq_col[c].is_zero());
        }

        ExtField via_mat = ExtField::zero();
        const auto coeffs = tree.coeffs_fp();
        ARCHZKP_CHECK(coeffs.size() == static_cast<size_t>(layout.m_rows * layout.k_poly));
        for (size_t r = 0; r < eq_row.size(); ++r) {
            ExtField row_ip = ExtField::zero();
            const size_t roff = static_cast<size_t>(row_start + r) * static_cast<size_t>(layout.k_poly);
            for (size_t c = 0; c < static_cast<size_t>(layout.k_msg); ++c) {
                row_ip += eq_col[c] * coeffs[roff + c];
            }
            via_mat += eq_row[r] * row_ip;
        }
        ARCHZKP_CHECK(direct == via_mat);
    }
    std::cout << "  [OK] Joint matrix flat-slice packing & tensor-weight inner product\n";
}

void test_recursive_codeswitch_and_tamper(SecurityRegime regime_kind, uint32_t pow_bits,
                                          uint64_t k_data, uint32_t expected_rounds,
                                          bool use_production_params) {
    RegimeParams reg = use_production_params
                           ? RegimeParams::make_production(regime_kind, pow_bits)
                           : RegimeParams::make_fast_test(regime_kind);
    if (!use_production_params) {
        reg.pow_bits = pow_bits;
    }

    const std::vector<TableRegistration> regs = {
        TableRegistration::make("tbl_big", {4, static_cast<uint32_t>(k_data)}),
        TableRegistration::make("tbl_mid", {static_cast<uint32_t>(k_data)}),
        TableRegistration::make("tbl_small", {64}),
        TableRegistration::make("tbl_tiny", {16}),
    };
    const uint64_t b_tail = static_cast<uint64_t>(reg.per_opening_blinding_slots()) + 32ULL;
    const auto layout = JointMatrixLayout::build(
        /*tree_id=*/7, /*is_ext=*/false, regs, k_data, b_tail, reg,
        /*attach_periodic_mask=*/true, /*min_mask_slots=*/128);

    const auto sched = compute_code_switch_schedule(layout, reg);
    ARCHZKP_CHECK(sched.size() == expected_rounds);

    std::vector<std::vector<Fp>> datas;
    std::vector<std::span<const Fp>> spans;
    for (size_t i = 0; i < regs.size(); ++i) {
        datas.push_back(make_random_fp(50 + i, static_cast<size_t>(regs[i].num_elems)));
    }
    for (const auto& d : datas) spans.push_back(d);

    const bool use_cuda = is_cuda_available();
    const auto tree = JointMasterTree::commit_fp(layout, make_seed(42), spans, use_cuda);
    const auto comm = tree.commitment();

    // Build honest BAT-sigma session with multiple table claims + masked scalar claims
    Transcript tr_p("M2_CS_TEST");
    ProverPcsSession pcs_p(reg, make_seed(99), use_cuda);
    const uint32_t tidx = pcs_p.register_tree(&tree, &tr_p);

    std::vector<std::vector<ExtField>> pts(regs.size());
    std::vector<ExtField> vals(regs.size());
    std::vector<HiddenScalarRef> masked_vals;
    for (uint32_t i = 0; i < regs.size(); ++i) {
        pts[i] = tr_p.squeeze_ext_vec("qpt_" + std::to_string(i), layout.tables[i].log2_elems);
        vals[i] = tree.eval_table_mle(i, pts[i]);
        if (i % 2 == 0) {
            pcs_p.add_open_public_claim(tidx, i, pts[i], vals[i]);
        } else {
            const auto hr = pcs_p.mask_scalar(vals[i], tr_p.squeeze_ext("fac_" + std::to_string(i)));
            masked_vals.push_back(hr);
            tr_p.absorb_ext("shown_" + std::to_string(i), hr.shown);
            LinearForm f;
            f.add_table_eval(tidx, i, pts[i], ExtField::one());
            f.add_hidden(hr, -ExtField::one());
            pcs_p.add_claim(std::move(f));
        }
    }

    const auto proof = pcs_p.finalize_and_prove(tr_p);

    // Deterministic wire serialization & exact byte-length verification
    BinaryWriter bw;
    proof.serialize(bw);
    const std::array<JointMatrixLayout, 1> lay_arr = {layout};
    const size_t expected_bytes = BatSigmaPcsProof::exact_wire_bytes(lay_arr, reg);
    ARCHZKP_CHECK(bw.size() == expected_bytes);

    BinaryReader br(bw.data());
    const auto parsed = BatSigmaPcsProof::deserialize(br, lay_arr, reg);
    ARCHZKP_CHECK(br.eof());
    ARCHZKP_CHECK(parsed.tree_proofs[0].ood_evals.size() == reg.num_ood_samples);

    // Helper to replay Verifier cleanly on a candidate proof
    auto run_verify = [&](const BatSigmaPcsProof& cand, ExtField val0_override, bool override_v0) {
        Transcript tr_v("M2_CS_TEST");
        VerifierPcsSession pcs_v(reg);
        const uint32_t v_tidx = pcs_v.register_tree(comm, &tr_v);
        size_t m_idx = 0;
        for (uint32_t i = 0; i < regs.size(); ++i) {
            const auto pt = tr_v.squeeze_ext_vec("qpt_" + std::to_string(i), layout.tables[i].log2_elems);
            if (i % 2 == 0) {
                const ExtField v_use = (override_v0 && i == 0) ? val0_override : vals[i];
                pcs_v.add_open_public_claim(v_tidx, i, pt, v_use);
            } else {
                const ExtField fac = tr_v.squeeze_ext("fac_" + std::to_string(i));
                const uint32_t slot = pcs_v.alloc_mask_slots(1);
                const HiddenScalarRef hr{slot, masked_vals[m_idx++].shown, fac};
                tr_v.absorb_ext("shown_" + std::to_string(i), hr.shown);
                LinearForm f;
                f.add_table_eval(v_tidx, i, pt, ExtField::one());
                f.add_hidden(hr, -ExtField::one());
                pcs_v.add_claim(std::move(f));
            }
        }
        pcs_v.finalize_and_verify(cand, tr_v);
        return tr_v.state();
    };

    const auto t0 = std::chrono::steady_clock::now();
    const Digest256 v_state = run_verify(parsed, ExtField::zero(), false);
    const auto t1 = std::chrono::steady_clock::now();
    const double verify_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    ARCHZKP_CHECK(v_state == tr_p.state());

    std::cout << "  [OK] Recursive Code-Switch (" << regime_to_string(regime_kind)
              << ", pow=" << reg.pow_bits << "b, q=" << reg.q_pcs
              << ", h=" << reg.cap_depth << ", ood=" << reg.num_ood_samples
              << ", K_msg=" << layout.k_msg << ", rounds=" << sched.size()
              << "): size=" << expected_bytes << " B, verify=" << verify_ms << " ms\n"
              << std::flush;

    // Adversarial Tamper Suite (run OOD, PoW, claim tamper on all; full suite on fast preset)
    ARCHZKP_CHECK(expect_throws([&]() { run_verify(parsed, vals[0] + ExtField::one(), true); }));
    if (reg.pow_bits >= 8U) {
        auto bad = parsed;
        bad.pow_nonce ^= 1ULL;
        ARCHZKP_CHECK(expect_throws([&]() { run_verify(bad, ExtField::zero(), false); }));
    }
    if (reg.num_ood_samples > 0U) {
        {
            auto bad = parsed;
            bad.tree_proofs[0].ood_evals[0] += ExtField::one();
            ARCHZKP_CHECK(expect_throws([&]() { run_verify(bad, ExtField::zero(), false); }));
        }
        {
            auto bad = parsed;
            bad.tree_proofs[0].ood_evals.clear();
            ARCHZKP_CHECK(expect_throws([&]() { run_verify(bad, ExtField::zero(), false); }));
        }
    }
    if (!use_production_params) {
        {
            auto bad = parsed;
            bad.tree_proofs[0].b0_root[0] ^= 0x01U;
            ARCHZKP_CHECK(expect_throws([&]() { run_verify(bad, ExtField::zero(), false); }));
        }
        {
            auto bad = parsed;
            bad.tau_init += ExtField::one();
            ARCHZKP_CHECK(expect_throws([&]() { run_verify(bad, ExtField::zero(), false); }));
        }
        {
            auto bad = parsed;
            bad.m_blind[0] += ExtField::one();
            ARCHZKP_CHECK(expect_throws([&]() { run_verify(bad, ExtField::zero(), false); }));
        }
        {
            auto bad = parsed;
            bad.tree_proofs[0].base_poly[0] += ExtField::one();
            ARCHZKP_CHECK(expect_throws([&]() { run_verify(bad, ExtField::zero(), false); }));
        }
        {
            auto bad = parsed;
            bad.tree_proofs[0].base_poly.push_back(ExtField::one());  // degree violation!
            ARCHZKP_CHECK(expect_throws([&]() { run_verify(bad, ExtField::zero(), false); }));
        }
        {
            auto bad = parsed;
            bad.tree_proofs[0].master_merkle.cap_nodes[0][0] ^= 0x01U;
            ARCHZKP_CHECK(expect_throws([&]() { run_verify(bad, ExtField::zero(), false); }));
        }
        {
            auto bad = parsed;
            bad.tree_proofs[0].master_merkle.sibling_hashes[0][0] ^= 0x01U;
            ARCHZKP_CHECK(expect_throws([&]() { run_verify(bad, ExtField::zero(), false); }));
        }
        {
            auto bad = parsed;
            bad.tree_proofs[0].master_merkle.col_salts[0][0] ^= 0x01U;
            ARCHZKP_CHECK(expect_throws([&]() { run_verify(bad, ExtField::zero(), false); }));
        }
        {
            auto bad = parsed;
            bad.tree_proofs[0].master_opened_fp[0] += Fp::one();
            ARCHZKP_CHECK(expect_throws([&]() { run_verify(bad, ExtField::zero(), false); }));
        }
        {
            auto bad = parsed;
            bad.tree_proofs[0].master_opened_periodic[0] += ExtField::one();
            ARCHZKP_CHECK(expect_throws([&]() { run_verify(bad, ExtField::zero(), false); }));
        }
        {
            auto bad = parsed;
            bad.tree_proofs[0].b0_opened[0] += ExtField::one();
            ARCHZKP_CHECK(expect_throws([&]() { run_verify(bad, ExtField::zero(), false); }));
        }
        {
            auto bad = parsed;
            bad.tree_proofs[0].b1_opened[0] += ExtField::one();
            ARCHZKP_CHECK(expect_throws([&]() { run_verify(bad, ExtField::zero(), false); }));
        }
        {
            auto bad = parsed;
            bad.tree_proofs[0].row_merge_sc.round_evals[0][0] += ExtField::one();
            ARCHZKP_CHECK(expect_throws([&]() { run_verify(bad, ExtField::zero(), false); }));
        }
        if (!parsed.tree_proofs[0].rounds.empty()) {
            {
                auto bad = parsed;
                bad.tree_proofs[0].rounds[0].tau_r += ExtField::one();
                ARCHZKP_CHECK(expect_throws([&]() { run_verify(bad, ExtField::zero(), false); }));
            }
            {
                auto bad = parsed;
                bad.tree_proofs[0].rounds[0].fold_sc_evals[0][0] += ExtField::one();
                ARCHZKP_CHECK(expect_throws([&]() { run_verify(bad, ExtField::zero(), false); }));
            }
            {
                auto bad = parsed;
                bad.tree_proofs[0].rounds[0].opened_cols[0] += ExtField::one();
                ARCHZKP_CHECK(expect_throws([&]() { run_verify(bad, ExtField::zero(), false); }));
            }
            {
                auto bad = parsed;
                bad.tree_proofs[0].rounds[0].merkle.cap_nodes[0][0] ^= 0x80U;
                ARCHZKP_CHECK(expect_throws([&]() { run_verify(bad, ExtField::zero(), false); }));
            }
        }
        // Non-canonical Fp limb injection in wire stream -> deserialization must reject!
        {
            std::vector<uint8_t> raw = bw.data();
            // First 8 bytes are tau_init.c0 -> overwrite with GOLDILOCKS_P!
            for (int i = 0; i < 8; ++i) {
                raw[static_cast<size_t>(i)] = static_cast<uint8_t>((GOLDILOCKS_P >> (8 * i)) & 0xFFULL);
            }
            ARCHZKP_CHECK(expect_throws([&]() {
                BinaryReader bad_r(raw);
                (void)BatSigmaPcsProof::deserialize(bad_r, lay_arr, reg);
            }));
        }
        std::cout << "  [OK] All adversarial tamper attacks rejected 100% (" << regime_to_string(regime_kind) << ")\n";
    }
}

void test_multi_tree_and_cpu_cuda_parity() {
    for (SecurityRegime rk : {SecurityRegime::CA_D2, SecurityRegime::STRICT_D3, SecurityRegime::JOHNSON_OOD}) {
        const auto reg = RegimeParams::make_fast_test(rk);
        const std::vector<TableRegistration> stat_regs = {
            TableRegistration::make("W_static", {4, 1024}),
            TableRegistration::make("beta_static", {256}),
        };
        const std::vector<TableRegistration> onl_regs = {
            TableRegistration::make("X_online", {2, 2048}),
            TableRegistration::make("Y_online", {512}),
        };
        const auto stat_lay = JointMatrixLayout::build(0, false, stat_regs, 1024, 128, reg, false);
        const auto onl_lay = JointMatrixLayout::build(1, false, onl_regs, 2048, 128, reg, true, 128);

        const auto w_dat = make_random_fp(101, 4096);
        const auto b_dat = make_random_fp(102, 256);
        const auto x_dat = make_random_fp(103, 4096);
        const auto y_dat = make_random_fp(104, 512);
        const std::array<std::span<const Fp>, 2> stat_spans = {w_dat, b_dat};
        const std::array<std::span<const Fp>, 2> onl_spans = {x_dat, y_dat};

        auto run_prover = [&](bool prefer_cuda) {
            const auto st_tree = JointMasterTree::commit_fp(stat_lay, make_seed(11), stat_spans, prefer_cuda);
            const auto on_tree = JointMasterTree::commit_fp(onl_lay, make_seed(22), onl_spans, prefer_cuda);

            Transcript tr("MULTI_TREE_PARITY");
            ProverPcsSession pcs(reg, make_seed(33), prefer_cuda);
            const uint32_t t0 = pcs.register_tree(&st_tree, &tr);
            const uint32_t t1 = pcs.register_tree(&on_tree, &tr);

            const auto p_w = tr.squeeze_ext_vec("pw", 12);
            const auto p_x = tr.squeeze_ext_vec("px", 12);
            const auto p_y = tr.squeeze_ext_vec("py", 9);

            const ExtField vw = st_tree.eval_table_mle(0, p_w);
            const ExtField vx = on_tree.eval_table_mle(0, p_x);
            const ExtField vy = on_tree.eval_table_mle(1, p_y);

            // Cross-tree linear claim: vw + 3*vx - 2*vy == hidden(slot)
            const ExtField combo = vw + vx * Fp::from_raw_unchecked(3ULL) - vy * Fp::from_raw_unchecked(2ULL);
            const auto hr = pcs.mask_scalar(combo, ExtField::one());
            tr.absorb_ext("combo_shown", hr.shown);

            LinearForm cl;
            cl.add_table_eval(t0, 0, p_w, ExtField::one());
            cl.add_table_eval(t1, 0, p_x, ExtField(Fp::from_raw_unchecked(3ULL)));
            cl.add_table_eval(t1, 1, p_y, -ExtField(Fp::from_raw_unchecked(2ULL)));
            cl.add_hidden(hr, -ExtField::one());
            pcs.add_claim(std::move(cl));

            const auto prf = pcs.finalize_and_prove(tr);
            BinaryWriter bw;
            prf.serialize(bw);
            return std::make_tuple(st_tree.commitment(), on_tree.commitment(), hr.shown, bw.data(), tr.state());
        };

        const auto [st_cpu, on_cpu, shown_cpu, bytes_cpu, state_cpu] = run_prover(false);

        const std::array<JointMatrixLayout, 2> lays = {stat_lay, onl_lay};
        ARCHZKP_CHECK(bytes_cpu.size() == BatSigmaPcsProof::exact_wire_bytes(lays, reg));
        BinaryReader br(bytes_cpu);
        const auto prf = BatSigmaPcsProof::deserialize(br, lays, reg);
        ARCHZKP_CHECK(br.eof());

        auto verify_multi = [&](const BatSigmaPcsProof& cand) {
            Transcript tr_v("MULTI_TREE_PARITY");
            VerifierPcsSession pcs_v(reg);
            const uint32_t t0 = pcs_v.register_tree(st_cpu, &tr_v);
            const uint32_t t1 = pcs_v.register_tree(on_cpu, &tr_v);
            const auto p_w = tr_v.squeeze_ext_vec("pw", 12);
            const auto p_x = tr_v.squeeze_ext_vec("px", 12);
            const auto p_y = tr_v.squeeze_ext_vec("py", 9);
            const uint32_t slot = pcs_v.alloc_mask_slots(1);
            tr_v.absorb_ext("combo_shown", shown_cpu);

            LinearForm cl;
            cl.add_table_eval(t0, 0, p_w, ExtField::one());
            cl.add_table_eval(t1, 0, p_x, ExtField(Fp::from_raw_unchecked(3ULL)));
            cl.add_table_eval(t1, 1, p_y, -ExtField(Fp::from_raw_unchecked(2ULL)));
            cl.add_hidden(HiddenScalarRef{slot, shown_cpu, ExtField::one()}, -ExtField::one());
            pcs_v.add_claim(std::move(cl));
            pcs_v.finalize_and_verify(cand, tr_v);
            return tr_v.state();
        };

        ARCHZKP_CHECK(verify_multi(prf) == state_cpu);

        // Multi-tree v0_claim & OOD tamper rejection
        {
            auto bad = prf;
            bad.tree_proofs[0].v0_claim += ExtField::one();
            ARCHZKP_CHECK(expect_throws([&]() { (void)verify_multi(bad); }));
        }
        if (reg.num_ood_samples > 0U) {
            for (size_t t = 0; t < 2; ++t) {
                auto bad = prf;
                bad.tree_proofs[t].ood_evals[0] += ExtField::one();
                ARCHZKP_CHECK(expect_throws([&]() { (void)verify_multi(bad); }));
            }
        }

        if (is_cuda_available()) {
            const auto [st_gpu, on_gpu, shown_gpu, bytes_gpu, state_gpu] = run_prover(true);
            ARCHZKP_CHECK(st_cpu.root == st_gpu.root);
            ARCHZKP_CHECK(on_cpu.root == on_gpu.root);
            ARCHZKP_CHECK(shown_cpu == shown_gpu);
            ARCHZKP_CHECK(bytes_cpu == bytes_gpu);
            ARCHZKP_CHECK(state_cpu == state_gpu);
            std::cout << "  [OK] Multi-tree BAT-sigma (" << regime_to_string(rk)
                      << ") & 100% bit-exact CPU == CUDA parity (" << bytes_cpu.size() << " B)\n";
        } else {
            std::cout << "  [OK] Multi-tree BAT-sigma (" << regime_to_string(rk)
                      << ") CPU verified (" << bytes_cpu.size()
                      << " B; CUDA device not present in this pure-CPU run)\n";
        }
    }
}

void test_vandermonde_blinding_rank_audit() {
    // Verify that for any q_pcs distinct opened columns (+ num_ood_samples OOD points), the Vandermonde
    // evaluation submatrix on BOTH the per-row blinding tail [k_data .. k_data + b_tail) AND the periodic mask tail
    // [k_zk - blinding_slots .. k_zk) has FULL RANK (zero linear leakage!).
    const auto reg = RegimeParams::make_fast_test(SecurityRegime::CA_D2);
    const uint32_t q = reg.q_pcs;  // 24
    const uint64_t k_data = 256;
    const uint64_t k_msg = 512;
    const uint64_t n_code = 8 * k_msg;

    Transcript tr("VANDERMONDE_AUDIT");
    const auto cols = tr.squeeze_distinct_indices("cols", n_code, q);

    // 1. Per-row blinding tail [k_data .. k_data + q)
    std::vector<std::vector<Fp>> v_row(q, std::vector<Fp>(q));
    for (uint32_t i = 0; i < q; ++i) {
        const Fp x = ntt_domain_point(n_code, cols[i]);
        Fp xpow = x.pow(k_data);
        for (uint32_t j = 0; j < q; ++j) {
            v_row[i][j] = xpow;
            xpow *= x;
        }
    }
    ARCHZKP_CHECK(matrix_rank_fp(v_row) == q);

    // 2. Periodic mask tail [k_zk - q .. k_zk) with distinct mod-n_zk columns
    const uint64_t k_zk = reg.periodic_mask_n_zk;
    const uint64_t n_zk = 8 * k_zk;
    const auto zk_cols = tr.squeeze_distinct_indices("zk_cols", n_zk, q);
    std::vector<std::vector<Fp>> v_zk(q, std::vector<Fp>(q));
    for (uint32_t i = 0; i < q; ++i) {
        const Fp y = ntt_domain_point(n_zk, zk_cols[i]);
        Fp ypow = y.pow(k_zk - q);
        for (uint32_t j = 0; j < q; ++j) {
            v_zk[i][j] = ypow;
            ypow *= y;
        }
    }
    ARCHZKP_CHECK(matrix_rank_fp(v_zk) == q);

    // 3. Johnson OOD (q_pcs in-domain + 1 OOD point in E \ D_{0,t}) full rank over E = F_{P^3}
    for (const RegimeParams& jh : {RegimeParams::make_fast_test(SecurityRegime::JOHNSON_OOD),
                                   RegimeParams::make_production(SecurityRegime::JOHNSON_OOD, 28U)}) {
        const uint32_t q_j = jh.q_pcs;
        const uint32_t b_j = jh.per_opening_blinding_slots();
        ARCHZKP_CHECK(b_j == q_j + jh.num_ood_samples);
        const uint64_t kd_j = 512ULL;
        const uint64_t km_j = 1024ULL;
        const uint64_t nc_j = 8ULL * km_j;
        const auto jcols = tr.squeeze_distinct_indices("jh_cols_" + std::to_string(b_j), nc_j, q_j);
        ExtField z_ood = tr.squeeze_ext("jh_zood_" + std::to_string(b_j));
        while (z_ood.c1.is_zero() && z_ood.c2.is_zero()) {
            z_ood = tr.squeeze_ext("jh_zood_retry");
        }
        std::vector<std::vector<ExtField>> v_ood(b_j, std::vector<ExtField>(b_j));
        for (uint32_t i = 0; i < q_j; ++i) {
            const ExtField x(ntt_domain_point(nc_j, jcols[i]));
            ExtField xpow = x.pow(kd_j);
            for (uint32_t j = 0; j < b_j; ++j) {
                v_ood[i][j] = xpow;
                xpow *= x;
            }
        }
        ExtField zpow = z_ood.pow(kd_j);
        for (uint32_t j = 0; j < b_j; ++j) {
            v_ood[q_j][j] = zpow;
            zpow *= z_ood;
        }
        ARCHZKP_CHECK(matrix_rank_ext(v_ood) == b_j);
    }

    // 4. Verify JointMatrixLayout blinding budget strictly requires q_pcs + num_ood_samples (80 static / 120 online for johnson V3 m=8)
    {
        const auto jh_prod = RegimeParams::make_production(SecurityRegime::JOHNSON_OOD, 28U);
        ARCHZKP_CHECK(jh_prod.rs_rate_inv == 8U && jh_prod.q_pcs == 79U &&
                      jh_prod.num_ood_samples == 1U && jh_prod.cap_depth == 6U);
        ARCHZKP_CHECK(jh_prod.online_rs_rate_inv == 4U && jh_prod.online_q_pcs == 119U &&
                      jh_prod.online_cap_depth == 6U);
        ARCHZKP_CHECK(jh_prod.per_opening_blinding_slots() == 80U);
        ARCHZKP_CHECK(jh_prod.per_opening_blinding_slots_for(true) == 120U);
        ARCHZKP_CHECK(RegimeParams::johnson_algebraic_soundness_bits_rho(1ULL << 32, 0.30) > 128.0);
        const std::vector<TableRegistration> jregs = {TableRegistration::make("jtbl", {4096})};
        // Static b_tail = 79 (< 80) MUST be rejected!
        ARCHZKP_CHECK(expect_throws([&]() {
            (void)JointMatrixLayout::build(0, false, jregs, 4096, 79, jh_prod, false);
        }));
        // Static b_tail = 80 succeeds with ZERO 2x doubling (k_msg == k_data == 4096)!
        const auto jlay = JointMatrixLayout::build(0, false, jregs, 4096, 80, jh_prod, true, 64);
        ARCHZKP_CHECK(jlay.max_usable_mask_slots(jh_prod) == jlay.k_zk - 80ULL);
        auto bad_jlay = jlay;
        bad_jlay.b_tail = 79ULL;
        bad_jlay.k_poly = bad_jlay.k_msg + bad_jlay.b_tail;
        ARCHZKP_CHECK(expect_throws([&]() { bad_jlay.validate(jh_prod); }));
        auto bad_zk = jlay;
        bad_zk.k_zk = 64ULL;
        bad_zk.n_zk_code = 64ULL * bad_zk.rate_inv;
        ARCHZKP_CHECK(expect_throws([&]() { bad_zk.validate(jh_prod); }));

        // Online rate_inv=4 requires b_tail >= 120 (119 + 1) and keeps k_msg == k_data == 4096!
        ARCHZKP_CHECK(expect_throws([&]() {
            (void)JointMatrixLayout::build(1, false, jregs, 4096, 119, jh_prod, false, 0, false, true);
        }));
        const auto onl_jlay = JointMatrixLayout::build(1, false, jregs, 4096, 120, jh_prod, false, 0, false, true);
        ARCHZKP_CHECK(onl_jlay.is_online_rate && onl_jlay.rate_inv == 4U &&
                      onl_jlay.k_msg == 4096ULL && onl_jlay.k_poly == 4216ULL && onl_jlay.n_code == 16384ULL);

        // 5. Exact Rank-(N+3) base-field Vandermonde + irreducible-cubic CRT rank check over F_P:
        //    N = 2 * 79 = 158 distinct domain points in D_0 subset F_P* PLUS 1 static OOD point
        //    z_static in F_{P^3} \ F_P (3 F_P-linear rows for c0, c1, c2) => exact rank 161 over F_P!
        const uint32_t N_dom = 2U * jh_prod.q_pcs;  // 158
        const uint32_t R_tot = N_dom + 3U;          // 161
        const uint64_t kd_s = 1024ULL;
        const uint64_t nc_s = 8ULL * 1024ULL;
        const auto s_cols = tr.squeeze_distinct_indices("static_crt_cols", nc_s, N_dom);
        ExtField z_st = tr.squeeze_ext("static_crt_z");
        while (z_st.c1.is_zero() && z_st.c2.is_zero()) {
            z_st = tr.squeeze_ext("static_crt_z_retry");
        }
        std::vector<std::vector<Fp>> v_crt(R_tot, std::vector<Fp>(R_tot));
        for (uint32_t i = 0; i < N_dom; ++i) {
            const Fp x = ntt_domain_point(nc_s, s_cols[i]);
            Fp xpow = x.pow(kd_s);
            for (uint32_t j = 0; j < R_tot; ++j) {
                v_crt[i][j] = xpow;
                xpow *= x;
            }
        }
        ExtField zpow = z_st.pow(kd_s);
        for (uint32_t j = 0; j < R_tot; ++j) {
            v_crt[N_dom + 0U][j] = zpow.c0;
            v_crt[N_dom + 1U][j] = zpow.c1;
            v_crt[N_dom + 2U][j] = zpow.c2;
            zpow *= z_st;
        }
        ARCHZKP_CHECK(matrix_rank_fp(v_crt) == R_tot);

        // Anchored layout strictly enforces b_tail >= per_opening + 3 * num_ood_samples (83 for johnson V3 m=8)
        ARCHZKP_CHECK(expect_throws([&]() {
            (void)JointMatrixLayout::build(0, false, jregs, 4096, 82, jh_prod, false, 0, /*has_static_ood_anchor=*/true);
        }));
        const auto slay =
            JointMatrixLayout::build(0, false, jregs, 4096, 83, jh_prod, false, 0, /*has_static_ood_anchor=*/true);
        ARCHZKP_CHECK(slay.has_static_ood_anchor && slay.k_msg == 4096ULL && slay.k_poly == 4179ULL);
        // CA_D2 (num_ood_samples == 0) must reject has_static_ood_anchor == true
        const auto ca_prod = RegimeParams::make_production(SecurityRegime::CA_D2, 28U);
        ARCHZKP_CHECK(expect_throws([&]() {
            (void)JointMatrixLayout::build(0, false, jregs, 4096, 256, ca_prod, false, 0, /*has_static_ood_anchor=*/true);
        }));
    }
    std::cout << "  [OK] Bounded-query Vandermonde blinding full-rank audit (ca=" << q << "/" << q
              << ", johnson=80/80 static & 120/120 online + static CRT F_P-rank 161/161 + strict b_tail>=83)\n";
}

void test_model_vault_atomic_quota_and_sealing() {
    const auto reg = RegimeParams::make_fast_test(SecurityRegime::CA_D2);
    const std::vector<TableRegistration> regs = {TableRegistration::make("W_tiny", {256})};
    const auto lay = JointMatrixLayout::build(0, false, regs, 256, 64, reg, false);
    const auto dat = make_random_fp(77, 256);
    const std::array<std::span<const Fp>, 1> sp = {dat};
    const auto tree = JointMasterTree::commit_fp(lay, make_seed(88), sp, false);

    const std::filesystem::path base_tmp =
        std::filesystem::temp_directory_path() /
        ("archzkp_vault_test_" + std::to_string(
#if !defined(_WIN32)
            static_cast<uint64_t>(::getpid())
#else
            12345ULL
#endif
        ) + "_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    std::filesystem::remove_all(base_tmp);
    std::filesystem::create_directories(base_tmp);

    // 1. Active replica vault with max_queries = 3
    {
        const std::string vdir = (base_tmp / "replica_0").string();
        ModelVault vault(vdir);
        ModelVaultHeader hdr;
        hdr.prf_seed = make_seed(88);
        hdr.tier_id = "TINY";
        hdr.regime = SecurityRegime::CA_D2;
        hdr.pow_bits = 28;
        hdr.used_queries = 0;
        hdr.max_queries = 3;
        hdr.cap_depth = reg.cap_depth;
        hdr.root = tree.root();
        hdr.cap_nodes = tree.cap_layer(reg.cap_depth);

        vault.create(hdr);

        // Refuse overwrite / quota reset!
        ARCHZKP_CHECK(expect_throws([&]() { vault.create(hdr); }));

#if !defined(_WIN32)
        struct stat st {};
        ARCHZKP_CHECK(::stat((vdir + "/vault_header.bin").c_str(), &st) == 0);
        ARCHZKP_CHECK((st.st_mode & 0777) == 0600);
        ARCHZKP_CHECK(::stat((vdir + "/quota_state.bin").c_str(), &st) == 0);
        ARCHZKP_CHECK((st.st_mode & 0777) == 0600);
#endif

        // Reload in fresh instance & verify pre-prove atomic quota consumption
        ModelVault reloaded(vdir);
        const auto loaded = reloaded.load();
        ARCHZKP_CHECK(loaded.prf_seed == hdr.prf_seed);
        ARCHZKP_CHECK(loaded.tier_id == "TINY");
        ARCHZKP_CHECK(loaded.root == tree.root());
        ARCHZKP_CHECK(loaded.used_queries == 0 && loaded.max_queries == 3);
        ARCHZKP_CHECK(!reloaded.is_sealed());

        ARCHZKP_CHECK(reloaded.consume_query_quota() == 0ULL);
        ARCHZKP_CHECK(reloaded.consume_query_quota() == 1ULL);
        ARCHZKP_CHECK(reloaded.consume_query_quota() == 2ULL);
        ARCHZKP_CHECK(reloaded.used_queries() == 3ULL);
        // 4th query MUST throw QuotaExhaustedError!
        bool got_quota_err = false;
        try {
            (void)reloaded.consume_query_quota();
        } catch (const QuotaExhaustedError&) {
            got_quota_err = true;
        }
        ARCHZKP_CHECK(got_quota_err);

        // M-4: Attempt to forge quota_state.bin (reset used_queries 3 -> 0) using only public root
        // with unkeyed BLAKE3-256 AND chmod 0600 -> MUST fail keyed MAC check!
        {
            BinaryWriter fw;
            const char magic[8] = {'A', 'Z', 'K', 'P', 'Q', 'T', 'A', '2'};
            fw.write_fixed_magic(magic);
            fw.write_u64_le(0ULL);
            fw.write_u64_le(3ULL);
            fw.write_bytes(tree.root());
            const Digest256 unkeyed_mac = blake3_256(fw.data());
            fw.write_bytes(unkeyed_mac);
            fw.save_to_file(vdir + "/quota_state.bin");
#if !defined(_WIN32)
            ::chmod((vdir + "/quota_state.bin").c_str(), 0600);
#endif
            ARCHZKP_CHECK(expect_throws([&]() { (void)reloaded.load(); }));
        }

        // Round-2 Audit: Pre-allocation exact-size checks on quota_state.bin (88B), vault_header.bin MAC & cap_depth!
        {
            const std::string qsz_dir = (base_tmp / "quota_size_test").string();
            ModelVault qv(qsz_dir);
            qv.create(hdr);
            // Tamper 1 bit of vault_header.bin keyed MAC -> MUST be rejected!
            {
                const std::string hmac_dir = (base_tmp / "hdr_mac_tamper_test").string();
                ModelVault hmv(hmac_dir);
                hmv.create(hdr);
                auto raw_h = BinaryReader::load_file_bounded(hmac_dir + "/vault_header.bin", 1024ULL * 1024ULL);
                raw_h.back() ^= 0x01U;
                BinaryWriter tw;
                tw.write_bytes(raw_h);
                tw.save_to_file(hmac_dir + "/vault_header.bin");
#if !defined(_WIN32)
                ::chmod((hmac_dir + "/vault_header.bin").c_str(), 0600);
#endif
                ARCHZKP_CHECK(expect_throws([&]() { (void)hmv.load(); }));
            }
            // Oversized quota_state.bin (89 bytes != 88) MUST be rejected before full decode
            {
                BinaryWriter bad_q;
                bad_q.write_bytes(std::vector<uint8_t>(89, 0xAAU));
                bad_q.save_to_file(qsz_dir + "/quota_state.bin");
#if !defined(_WIN32)
                ::chmod((qsz_dir + "/quota_state.bin").c_str(), 0600);
#endif
                ARCHZKP_CHECK(expect_throws([&]() { (void)qv.load(); }));
            }
            // Corrupted vault_header.bin claiming cap_depth = 20 on a short buffer MUST be rejected BEFORE resize!
            {
                const std::string hsz_dir = (base_tmp / "hdr_cap_mismatch_test").string();
                ModelVault hv(hsz_dir);
                hv.create(hdr);
                BinaryWriter bad_h;
                const char hmagic[8] = {'A', 'Z', 'K', 'P', 'V', 'L', 'T', '2'};
                bad_h.write_fixed_magic(hmagic);
                bad_h.write_bytes(hdr.prf_seed);
                bad_h.write_string("TINY");
                bad_h.write_u8(2U);  // Valid JOHNSON_OOD regime byte
                bad_h.write_u32_le(8U);
                bad_h.write_u64_le(3ULL);
                bad_h.write_u32_le(20U);  // Claims 2^20 cap nodes (32 MiB), but only 64 bytes follow!
                bad_h.write_bytes(hdr.root);
                bad_h.write_bytes(hdr.root);
                bad_h.save_to_file(hsz_dir + "/vault_header.bin");
#if !defined(_WIN32)
                ::chmod((hsz_dir + "/vault_header.bin").c_str(), 0600);
#endif
                bool got_len_err = false;
                try {
                    (void)hv.load();
                } catch (const std::runtime_error& ex) {
                    got_len_err = (std::string(ex.what()).find("length mismatch for cap_depth") != std::string::npos);
                }
                ARCHZKP_CHECK(got_len_err);
            }
            // Invalid SecurityRegime byte (3 > 2) MUST be rejected!
            {
                const std::string rbad_dir = (base_tmp / "hdr_bad_regime_test").string();
                ModelVault rbv(rbad_dir);
                rbv.create(hdr);
                BinaryWriter bad_r;
                const char hmagic[8] = {'A', 'Z', 'K', 'P', 'V', 'L', 'T', '2'};
                bad_r.write_fixed_magic(hmagic);
                bad_r.write_bytes(hdr.prf_seed);
                bad_r.write_string("TINY");
                bad_r.write_u8(3U);  // Invalid regime byte!
                bad_r.write_u32_le(8U);
                bad_r.write_u64_le(3ULL);
                bad_r.write_u32_le(hdr.cap_depth);
                bad_r.write_bytes(hdr.root);
                for (const auto& d : hdr.cap_nodes) bad_r.write_bytes(d);
                bad_r.write_bytes(hdr.root);
                bad_r.save_to_file(rbad_dir + "/vault_header.bin");
#if !defined(_WIN32)
                ::chmod((rbad_dir + "/vault_header.bin").c_str(), 0600);
#endif
                ARCHZKP_CHECK(expect_throws([&]() { (void)rbv.load(); }));
            }
        }

#if !defined(_WIN32)
        // M-4: World-readable 0644 vault_header.bin MUST be rejected!
        {
            const std::string pdir = (base_tmp / "perm_test").string();
            ModelVault pv(pdir);
            pv.create(hdr);
            ::chmod((pdir + "/vault_header.bin").c_str(), 0644);
            ARCHZKP_CHECK(expect_throws([&]() { (void)pv.load(); }));
        }
        // M-4: Symlink on .vault.lock MUST be refused (O_NOFOLLOW)!
        {
            const std::string sldir = (base_tmp / "symlink_test").string();
            ModelVault slv(sldir);
            slv.create(hdr);
            const std::string lockp = sldir + "/.vault.lock";
            const std::string targetp = (base_tmp / "decoy_target").string();
            BinaryWriter dw;
            dw.write_u64_le(42ULL);
            dw.save_to_file(targetp);
            ::unlink(lockp.c_str());
            ARCHZKP_CHECK(::symlink(targetp.c_str(), lockp.c_str()) == 0);
            ARCHZKP_CHECK(expect_throws([&]() { (void)slv.consume_query_quota(); }));
        }
        // #278-3: Group/world-accessible vault_dir (0777) and .vault.lock (0666) MUST be refused by load() & consume_query_quota()!
        {
            const std::string ddir = (base_tmp / "dir_perm_test").string();
            ModelVault dv(ddir);
            dv.create(hdr);
            ARCHZKP_CHECK(::chmod(ddir.c_str(), 0777) == 0);
            ARCHZKP_CHECK(expect_throws([&]() { (void)dv.load(); }));
            ARCHZKP_CHECK(expect_throws([&]() { (void)dv.consume_query_quota(); }));
            ARCHZKP_CHECK(::chmod(ddir.c_str(), 0700) == 0);
            // Restore 0700 -> works again; now chmod 0666 .vault.lock -> MUST fail both load() & consume_query_quota()!
            ARCHZKP_CHECK(dv.load().max_queries == 3ULL);
            ARCHZKP_CHECK(::chmod((ddir + "/.vault.lock").c_str(), 0666) == 0);
            ARCHZKP_CHECK(expect_throws([&]() { (void)dv.load(); }));
            ARCHZKP_CHECK(expect_throws([&]() { (void)dv.consume_query_quota(); }));
            ARCHZKP_CHECK(::chmod((ddir + "/.vault.lock").c_str(), 0600) == 0);
        }
#endif
    }

    // 2. Sealed master commitment C_{M,0} (max_queries == 0) + Johnson OOD regime persistence (u8 = 2)
    {
        const std::string sdir = (base_tmp / "sealed_master").string();
        ModelVault sv(sdir);
        ModelVaultHeader hdr;
        hdr.prf_seed = make_seed(91);
        hdr.tier_id = "1.5B";
        hdr.regime = SecurityRegime::STRICT_D3;
        hdr.pow_bits = 28;
        hdr.used_queries = 0;
        hdr.max_queries = 0;
        hdr.cap_depth = reg.cap_depth;
        hdr.root = tree.root();
        hdr.cap_nodes = tree.cap_layer(reg.cap_depth);
        sv.create(hdr);
        ARCHZKP_CHECK(sv.is_sealed());
        bool got_sealed_err = false;
        try {
            (void)sv.consume_query_quota();
        } catch (const QuotaExhaustedError&) {
            got_sealed_err = true;
        }
        ARCHZKP_CHECK(got_sealed_err);

        const std::string jdir = (base_tmp / "johnson_vault").string();
        ModelVault jv(jdir);
        ModelVaultHeader jhdr = hdr;
        jhdr.regime = SecurityRegime::JOHNSON_OOD;
        jhdr.cap_depth = 6U;
        jhdr.max_queries = 2ULL;
        jhdr.cap_nodes = tree.cap_layer(6U);
        jv.create(jhdr);
        const auto jloaded = jv.load();
        ARCHZKP_CHECK(jloaded.regime == SecurityRegime::JOHNSON_OOD);
        ARCHZKP_CHECK(jloaded.cap_depth == 6U);
        ARCHZKP_CHECK(jv.consume_query_quota() == 0ULL);
    }

    // 3. Concurrent multi-thread lock & atomic quota serialization (POSIX flock & Windows LockFileEx)
    {
        const std::string cdir = (base_tmp / "concurrent_vault").string();
        ModelVault cv(cdir);
        ModelVaultHeader hdr;
        hdr.prf_seed = make_seed(93);
        hdr.tier_id = "TINY";
        hdr.regime = SecurityRegime::CA_D2;
        hdr.pow_bits = 8;
        hdr.used_queries = 0;
        hdr.max_queries = 4;
        hdr.cap_depth = reg.cap_depth;
        hdr.root = tree.root();
        hdr.cap_nodes = tree.cap_layer(reg.cap_depth);
        cv.create(hdr);

        std::mutex mtx;
        std::vector<uint64_t> indices;
        std::vector<std::thread> workers;
        for (int t = 0; t < 4; ++t) {
            workers.emplace_back([&]() {
                ModelVault handle(cdir);
                for (int attempt = 0; attempt < 64; ++attempt) {
                    try {
                        const uint64_t idx = handle.consume_query_quota();
                        std::lock_guard<std::mutex> lk(mtx);
                        indices.push_back(idx);
                        return;
                    } catch (const QuotaExhaustedError&) {
                        return;
                    } catch (const std::runtime_error&) {
                        // On POSIX non-blocking flock contention, brief yield & retry
                        std::this_thread::sleep_for(std::chrono::milliseconds(2));
                    }
                }
            });
        }
        for (auto& th : workers) th.join();
        ARCHZKP_CHECK(indices.size() == 4U);
        std::set<uint64_t> uniq(indices.begin(), indices.end());
        ARCHZKP_CHECK(uniq == std::set<uint64_t>({0ULL, 1ULL, 2ULL, 3ULL}));
        ARCHZKP_CHECK(cv.used_queries() == 4ULL);
        ARCHZKP_CHECK(expect_throws([&]() { (void)cv.consume_query_quota(); }));
    }

    std::filesystem::remove_all(base_tmp);
    std::cout << "  [OK] 32B PRF Seed ModelVault (keyed MAC, POSIX/Win32 lock, atomic quota, sealed C_{M,0})\n";
}

void test_audit_regressions_m2() {
    const auto reg = RegimeParams::make_fast_test(SecurityRegime::CA_D2);
    const std::vector<TableRegistration> regs = {
        TableRegistration::make("t0", {256}),
        TableRegistration::make("t1", {256}),
    };
    const auto lay = JointMatrixLayout::build(0, false, regs, 256, 64, reg, true, 128);
    const auto d0 = make_random_fp(201, 256);
    const auto d1 = make_random_fp(202, 256);
    const std::array<std::span<const Fp>, 2> sp = {d0, d1};
    const auto tree = JointMasterTree::commit_fp(lay, make_seed(123), sp, false);

    // 1. C-1 Regression: 2-claim correlated BAT-sigma forgery MUST be rejected!
    {
        Transcript tr_pred("C1_REPRO");
        ProverPcsSession pcs_pred(reg, make_seed(124), false);
        const uint32_t t0 = pcs_pred.register_tree(&tree, &tr_pred);
        const auto p0 = tr_pred.squeeze_ext_vec("p0", 8);
        const auto p1 = tr_pred.squeeze_ext_vec("p1", 8);
        const ExtField true_v0 = tree.eval_table_mle(0, p0);
        const ExtField true_v1 = tree.eval_table_mle(1, p1);

        // Predict old pre-claim chi (without absorbing claims)
        Transcript tr_old = tr_pred;
        tr_old.absorb_u64("pcs/num_trees", 1);
        tr_old.absorb_u64("pcs/regime", static_cast<uint64_t>(reg.regime));
        tr_old.absorb_u64("pcs/q_pcs", reg.q_pcs);
        tr_old.absorb_u64("pcs/pow_bits", reg.pow_bits);
        tr_old.absorb_u64("pcs/num_ood", reg.num_ood_samples);
        tr_old.absorb_u64("pcs/num_claims", 2);
        lay.absorb_into(tr_old, "pcs/t0");
        tr_old.absorb_digest("pcs/t0/root", tree.root());
        const ExtField old_chi = tr_old.squeeze_ext("pcs/bat_sigma_chi");

        const ExtField delta(Fp::from_raw_unchecked(4919ULL));
        const ExtField forged_v0 = true_v0 + delta;
        const ExtField forged_v1 = true_v1 - delta * old_chi.inv();

        // Prover attempting correlated forgery fails immediately because claims are absorbed before chi!
        pcs_pred.add_open_public_claim(t0, 0, p0, forged_v0);
        pcs_pred.add_open_public_claim(t0, 1, p1, forged_v1);
        ARCHZKP_CHECK(expect_throws([&]() { (void)pcs_pred.finalize_and_prove(tr_pred); }));

        // Also build an honest proof and verify replaying it against forged (v0, v1) fails verifier!
        Transcript tr_hon("C1_REPRO");
        ProverPcsSession pcs_hon(reg, make_seed(124), false);
        const uint32_t th = pcs_hon.register_tree(&tree, &tr_hon);
        const auto hp0 = tr_hon.squeeze_ext_vec("p0", 8);
        const auto hp1 = tr_hon.squeeze_ext_vec("p1", 8);
        pcs_hon.add_open_public_claim(th, 0, hp0, true_v0);
        pcs_hon.add_open_public_claim(th, 1, hp1, true_v1);
        const auto hon_prf = pcs_hon.finalize_and_prove(tr_hon);

        ARCHZKP_CHECK(expect_throws([&]() {
            Transcript tr_v("C1_REPRO");
            VerifierPcsSession pcs_v(reg);
            const uint32_t tv = pcs_v.register_tree(tree.commitment(), &tr_v);
            const auto vp0 = tr_v.squeeze_ext_vec("p0", 8);
            const auto vp1 = tr_v.squeeze_ext_vec("p1", 8);
            pcs_v.add_open_public_claim(tv, 0, vp0, forged_v0);
            pcs_v.add_open_public_claim(tv, 1, vp1, forged_v1);
            pcs_v.finalize_and_verify(hon_prf, tr_v);
        }));

        // 2. H-2 Regression: empty col_salts & malformed depths MUST throw cleanly (0 OOB/UB!)
        {
            auto bad_salts = hon_prf;
            bad_salts.tree_proofs[0].master_merkle.col_salts.clear();
            ARCHZKP_CHECK(expect_throws([&]() {
                Transcript tr_v("C1_REPRO");
                VerifierPcsSession pcs_v(reg);
                const uint32_t tv = pcs_v.register_tree(tree.commitment(), &tr_v);
                const auto vp0 = tr_v.squeeze_ext_vec("p0", 8);
                const auto vp1 = tr_v.squeeze_ext_vec("p1", 8);
                pcs_v.add_open_public_claim(tv, 0, vp0, true_v0);
                pcs_v.add_open_public_claim(tv, 1, vp1, true_v1);
                pcs_v.finalize_and_verify(bad_salts, tr_v);
            }));
        }
        {
            CapMerkleOpening bogus;
            bogus.tree_depth = 65;
            bogus.cap_depth = 25;
            ARCHZKP_CHECK(!verify_cap_merkle_opening(tree.root(), bogus, {}, {}));
        }
        {
            auto bad_lay = lay;
            bad_lay.tables[0].row_start = bad_lay.m_rows + 100ULL;
            ARCHZKP_CHECK(expect_throws([&]() { bad_lay.validate(reg); }));
        }
        {
            auto bad_lay = lay;
            bad_lay.tables[0].col_start = 3ULL;
            ARCHZKP_CHECK(expect_throws([&]() { bad_lay.validate(reg); }));
        }
    }

    // 3. M-2 Regression: Ext-tree row blinders for tree_id = 0 vs tree_id = 65536 MUST be distinct!
    {
        const std::vector<TableRegistration> eregs = {TableRegistration::make("e0", {128})};
        const auto lay0 = JointMatrixLayout::build(0, true, eregs, 128, 64, reg, false);
        const auto lay64k = JointMatrixLayout::build(65536, true, eregs, 128, 64, reg, false);
        std::vector<ExtField> edata(128, ExtField::one());
        const std::array<std::span<const ExtField>, 1> esp = {edata};
        const auto et0 = JointMasterTree::commit_ext(lay0, make_seed(55), esp, false);
        const auto et64k = JointMasterTree::commit_ext(lay64k, make_seed(55), esp, false);
        ARCHZKP_CHECK(et0.coeffs_ext()[128] != et64k.coeffs_ext()[128]);
        ARCHZKP_CHECK(et0.root() != et64k.root());
    }

    // 4. M-5 Regression: User claim cannot alias internal RowMergeSumCheck mask slots!
    {
        Transcript tr_m5("M5_REPRO");
        ProverPcsSession pcs_m5(reg, make_seed(125), false);
        pcs_m5.register_tree(&tree, &tr_m5);
        LinearForm bad_cl;
        bad_cl.add_mask(pcs_m5.used_mask_slots(), ExtField::one());  // Unallocated / reserved for RowMerge!
        pcs_m5.add_claim(std::move(bad_cl));
        ARCHZKP_CHECK(expect_throws([&]() { (void)pcs_m5.finalize_and_prove(tr_m5); }));
    }

    // 5. Round-1 Audit Regression: Hedged PCS session_seed_ eliminates two-time-pad cancellation on m_blind!
    {
        const Seed256 repeated_sess_seed = make_seed(211);
        auto run_with_nonce = [&](uint64_t nonce_tag) {
            Transcript tr("PCS_HEDGE_TEST");
            tr.absorb_u64("client_nonce", nonce_tag);
            ProverPcsSession pcs(reg, repeated_sess_seed, false);
            const uint32_t t0 = pcs.register_tree(&tree, &tr);
            const auto pt = tr.squeeze_ext_vec("pt", 8);
            const ExtField val = tree.eval_table_mle(0, pt);
            const auto hr = pcs.mask_scalar(val, ExtField::one());
            tr.absorb_ext("shown", hr.shown);
            LinearForm cl;
            cl.add_table_eval(t0, 0, pt, ExtField::one());
            cl.add_hidden(hr, -ExtField::one());
            pcs.add_claim(std::move(cl));

            // Replay transcript to extract exact lambda_init used in m_blind = B_1 + lambda_init * M_short
            Transcript tr_copy = tr;
            const auto prf = pcs.finalize_and_prove(tr);

            // Verify proof passes VerifierPcsSession
            Transcript tr_v("PCS_HEDGE_TEST");
            tr_v.absorb_u64("client_nonce", nonce_tag);
            VerifierPcsSession vpcs(reg);
            const uint32_t vt0 = vpcs.register_tree(tree.commitment(), &tr_v);
            const auto vpt = tr_v.squeeze_ext_vec("pt", 8);
            const uint32_t vslot = vpcs.alloc_mask_slots(1);
            tr_v.absorb_ext("shown", hr.shown);
            LinearForm vcl;
            vcl.add_table_eval(vt0, 0, vpt, ExtField::one());
            vcl.add_hidden(HiddenScalarRef{vslot, hr.shown, ExtField::one()}, -ExtField::one());
            vpcs.add_claim(std::move(vcl));
            vpcs.finalize_and_verify(prf, tr_v);

            // Advance tr_copy through Step 0 & Step 1 & b0_root & tau_init to squeeze exact lambda_init
            tr_copy.absorb_u64("pcs/num_trees", 1);
            tr_copy.absorb_u64("pcs/regime", static_cast<uint64_t>(reg.regime));
            tr_copy.absorb_u64("pcs/q_pcs", reg.q_pcs);
            tr_copy.absorb_u64("pcs/online_rs_rate_inv", reg.online_rs_rate_inv);
            tr_copy.absorb_u64("pcs/online_q_pcs", reg.online_q_pcs);
            tr_copy.absorb_u64("pcs/pow_bits", reg.pow_bits);
            tr_copy.absorb_u64("pcs/num_ood", reg.num_ood_samples);
            tr_copy.absorb_u64("pcs/num_claims", 1);
            lay.absorb_into(tr_copy, "pcs/t0");
            tr_copy.absorb_digest("pcs/t0/root", tree.root());
            LinearForm cl_abs;
            cl_abs.add_table_eval(0, 0, pt, ExtField::one());
            cl_abs.add_hidden(hr, -ExtField::one());
            absorb_linear_form(tr_copy, "pcs/cl0", cl_abs);
            (void)tr_copy.squeeze_ext("pcs/bat_sigma_chi");
            tr_copy.absorb_ext("pcs/t0/rm_hs", prf.tree_proofs[0].row_merge_sc.hs);
            for (uint64_t att = 0;; ++att) {
                std::string lbl = "pcs/t0/rm_eps" + (att > 0 ? ("#" + std::to_string(att)) : std::string());
                if (!tr_copy.squeeze_ext(lbl).is_zero()) break;
            }
            for (uint32_t j = 0; j < lay.log2_m_rows; ++j) {
                tr_copy.absorb_ext("pcs/t0/rm_r" + std::to_string(j) + "_h0",
                                   prf.tree_proofs[0].row_merge_sc.round_evals[j][0]);
                tr_copy.absorb_ext("pcs/t0/rm_r" + std::to_string(j) + "_h2",
                                   prf.tree_proofs[0].row_merge_sc.round_evals[j][1]);
                (void)tr_copy.squeeze_ext("pcs/t0/rm_g" + std::to_string(j));
            }
            tr_copy.absorb_digest("pcs/t0/b0_root", prf.tree_proofs[0].b0_root);
            tr_copy.absorb_ext("pcs/tau_init", prf.tau_init);
            ExtField lam = ExtField::zero();
            for (uint64_t att = 0;; ++att) {
                std::string lbl = "pcs/lambda_init" + (att > 0 ? ("#" + std::to_string(att)) : std::string());
                lam = tr_copy.squeeze_ext(lbl);
                if (!lam.is_zero()) break;
            }
            return std::make_pair(prf, lam);
        };

        const auto [prf1, lam1] = run_with_nonce(1001ULL);
        const auto [prf2, lam2] = run_with_nonce(2002ULL);
        ARCHZKP_CHECK(lam1 != lam2);
        ARCHZKP_CHECK(prf1.tree_proofs[0].b0_root != prf2.tree_proofs[0].b0_root);

        // Two-time-pad extraction attempt: (m_blind_1 - m_blind_2) / (lam1 - lam2) MUST NOT equal M_short!
        const ExtField inv_dlam = (lam1 - lam2).inv();
        const auto m_short = tree.periodic_mask_coeffs();
        size_t mismatch_cnt = 0;
        for (size_t i = 0; i < m_short.size(); ++i) {
            const ExtField cand = (prf1.m_blind[i] - prf2.m_blind[i]) * inv_dlam;
            if (cand != m_short[i]) ++mismatch_cnt;
        }
        ARCHZKP_CHECK(mismatch_cnt == m_short.size());
    }

    // 6. CapMerkleOpening at cap_depth == 6 & 7 (both tree_depth >= h and tree_depth < h)
    {
        for (uint32_t cap_h : {6U, 7U}) {
            for (uint64_t n_code : {32ULL, 128ULL, 1024ULL}) {
                std::vector<Digest256> leaves(static_cast<size_t>(n_code));
                std::vector<Salt128> salts(static_cast<size_t>(n_code));
                const PrfDeriver prf(make_seed(222));
                for (uint64_t i = 0; i < n_code; ++i) {
                    salts[static_cast<size_t>(i)] = prf.derive_column_salt(99U, i);
                    leaves[static_cast<size_t>(i)] = blake3_merkle_leaf(salts[static_cast<size_t>(i)]);
                }
                std::vector<Digest256> nodes;
                build_merkle_tree_from_leaves(leaves, nodes, false);
                const std::vector<uint64_t> cols = {0ULL, n_code / 2ULL, n_code - 1ULL};
                const std::vector<Salt128> csalts = {
                    salts[0], salts[static_cast<size_t>(n_code / 2ULL)], salts[static_cast<size_t>(n_code - 1ULL)]};
                const std::vector<Digest256> cleaves = {
                    leaves[0], leaves[static_cast<size_t>(n_code / 2ULL)], leaves[static_cast<size_t>(n_code - 1ULL)]};
                const auto op = extract_cap_merkle_opening(nodes, n_code, /*requested_cap_depth=*/cap_h, cols, csalts);
                ARCHZKP_CHECK(verify_cap_merkle_opening(nodes[1], op, cols, cleaves));
            }
        }
    }

    std::cout << "  [OK] M2 audit regressions passed (C-1, H-2, M-2, M-4, M-5, hedged PCS two-time-pad, cap_depth=7)\n"
              << std::flush;
}

void test_streaming_1b_scale_on_h100() {
    // 1. Multi-chunk CPU == CUDA bit-exactness check (m_rows=33 with periodic mask -> exercises chunk boundaries)
    {
        const auto reg = RegimeParams::make_fast_test(SecurityRegime::CA_D2);
        const std::vector<TableRegistration> regs = {
            TableRegistration::make("big32", {32, 256}),
            TableRegistration::make("extra1", {256}),
        };
        const auto lay = JointMatrixLayout::build(3, false, regs, 256, 64, reg, true, 128);
        ARCHZKP_CHECK(lay.m_rows == 33ULL);
        const auto d0 = make_random_fp(301, 32 * 256);
        const auto d1 = make_random_fp(302, 256);
        const std::array<std::span<const Fp>, 2> sp = {d0, d1};
        const auto t_cpu = JointMasterTree::commit_fp(lay, make_seed(71), sp, false);
        // Verify leaf 0 matches direct single-pass hash_master_leaf_fp
        std::vector<uint64_t> c0 = {0ULL, 17ULL, 1023ULL};
        CapMerkleOpening mk;
        std::vector<Fp> fp_cols;
        std::vector<ExtField> ext_cols, pm_cols;
        t_cpu.open_columns(c0, reg.cap_depth, mk, fp_cols, ext_cols, pm_cols);
        std::vector<Digest256> leaves(c0.size());
        for (size_t k = 0; k < c0.size(); ++k) {
            leaves[k] = hash_master_leaf_fp(lay, c0[k], mk.col_salts[k], &pm_cols[k],
                                            std::span<const Fp>(fp_cols.data() + k * 33, 33));
        }
        ARCHZKP_CHECK(verify_cap_merkle_opening(t_cpu.root(), mk, c0, leaves));
        if (is_cuda_available()) {
            const auto t_gpu = JointMasterTree::commit_fp(lay, make_seed(71), sp, true);
            ARCHZKP_CHECK(t_cpu.root() == t_gpu.root());

#if defined(ARCHZKP_CUDA_ENABLED)
            // Multi-stripe CudaMasterLeafHasher (max_col_stripe = 64 << n_code = 4096) bit-exactness test
            // across multi-chunk streaming (5 rows + 16 rows + 12 rows = 33 rows) for BOTH Fp and ExtField!
            {
                const PrfDeriver prf(make_seed(71));
                std::vector<Salt128> salts(static_cast<size_t>(lay.n_code));
                for (uint64_t c = 0; c < lay.n_code; ++c) {
                    salts[static_cast<size_t>(c)] = prf.derive_column_salt(lay.tree_id, c);
                }
                std::vector<ExtField> pm_coeffs(static_cast<size_t>(lay.k_zk));
                for (uint64_t i = 0; i < lay.k_zk; ++i) {
                    pm_coeffs[static_cast<size_t>(i)] = prf.derive_ext_blinder(0x80000000U | lay.tree_id, i);
                }
                std::vector<ExtField> pm_cw(static_cast<size_t>(lay.n_zk_code));
                rs_encode_rows_ext(pm_coeffs, 1, static_cast<size_t>(lay.k_zk), lay.rate_inv, pm_cw, false);

                std::vector<Fp> full_coeffs(33ULL * lay.k_poly);
                for (uint64_t r = 0; r < 33ULL; ++r) {
                    t_cpu.materialize_row_fp(r, std::span<Fp>(full_coeffs.data() + r * lay.k_poly, lay.k_poly));
                }
                std::vector<Fp> full_cw(33ULL * lay.n_code);
                rs_encode_rows_folded_ref<Fp>(full_coeffs, 33, static_cast<size_t>(lay.k_msg),
                                              static_cast<size_t>(lay.b_tail), lay.rate_inv, full_cw);

                cuda::CudaMasterLeafHasher striped_fp(/*max_col_stripe=*/64ULL);
                std::vector<Digest256> striped_leaves(static_cast<size_t>(lay.n_code));
                // Chunk 0: 5 rows (88 + 5*8 = 128B exact block boundary!)
                striped_fp.hash_chunk_fp(
                    lay, 5ULL, true, false,
                    std::span<const Fp>(full_cw.data(), 5ULL * lay.n_code), pm_cw, salts, {});
                // Chunk 1: 16 rows (16*8 = 128B exact block boundary!)
                striped_fp.hash_chunk_fp(
                    lay, 16ULL, false, false,
                    std::span<const Fp>(full_cw.data() + 5ULL * lay.n_code, 16ULL * lay.n_code), {}, {}, {});
                // Chunk 2: remaining 12 rows
                striped_fp.hash_chunk_fp(
                    lay, 12ULL, false, true,
                    std::span<const Fp>(full_cw.data() + 21ULL * lay.n_code, 12ULL * lay.n_code), {}, {},
                    striped_leaves);

                std::vector<Digest256> striped_tree;
                build_merkle_tree_from_leaves(striped_leaves, striped_tree, false);
                ARCHZKP_CHECK(striped_tree[1] == t_cpu.root());

                // Also test ExtField multi-stripe + multi-chunk (7 rows + 16 rows + 10 rows = 33 rows)
                const auto lay_ext = JointMatrixLayout::build(4, true, regs, 256, 64, reg, true, 128);
                std::vector<ExtField> ed0(32 * 256), ed1(256);
                for (size_t i = 0; i < ed0.size(); ++i) ed0[i] = ExtField(d0[i], Fp(i + 1), Fp(i + 2));
                for (size_t i = 0; i < ed1.size(); ++i) ed1[i] = ExtField(d1[i], Fp(i + 3), Fp(i + 4));
                const std::array<std::span<const ExtField>, 2> esp = {ed0, ed1};
                const auto te_cpu = JointMasterTree::commit_ext(lay_ext, make_seed(72), esp, false);

                const PrfDeriver prf_e(make_seed(72));
                std::vector<Salt128> esalts(static_cast<size_t>(lay_ext.n_code));
                for (uint64_t c = 0; c < lay_ext.n_code; ++c) {
                    esalts[static_cast<size_t>(c)] = prf_e.derive_column_salt(lay_ext.tree_id, c);
                }
                std::vector<ExtField> epm_coeffs(static_cast<size_t>(lay_ext.k_zk));
                for (uint64_t i = 0; i < lay_ext.k_zk; ++i) {
                    epm_coeffs[static_cast<size_t>(i)] = prf_e.derive_ext_blinder(0x80000000U | lay_ext.tree_id, i);
                }
                std::vector<ExtField> epm_cw(static_cast<size_t>(lay_ext.n_zk_code));
                rs_encode_rows_ext(epm_coeffs, 1, static_cast<size_t>(lay_ext.k_zk), lay_ext.rate_inv, epm_cw, false);

                std::vector<ExtField> efull_coeffs(33ULL * lay_ext.k_poly);
                for (uint64_t r = 0; r < 33ULL; ++r) {
                    te_cpu.materialize_row_ext(r, std::span<ExtField>(efull_coeffs.data() + r * lay_ext.k_poly, lay_ext.k_poly));
                }
                std::vector<ExtField> efull_cw(33ULL * lay_ext.n_code);
                rs_encode_rows_folded_ref<ExtField>(efull_coeffs, 33, static_cast<size_t>(lay_ext.k_msg),
                                                    static_cast<size_t>(lay_ext.b_tail), lay_ext.rate_inv, efull_cw);

                cuda::CudaMasterLeafHasher striped_ext(/*max_col_stripe=*/64ULL);
                std::vector<Digest256> estriped_leaves(static_cast<size_t>(lay_ext.n_code));
                // Chunk 0: 7 rows (88 + 7*24 = 256B = 2 * 128B exact block boundary!)
                striped_ext.hash_chunk_ext(
                    lay_ext, 7ULL, true, false,
                    std::span<const ExtField>(efull_cw.data(), 7ULL * lay_ext.n_code), epm_cw, esalts, {});
                // Chunk 1: 16 rows (16*24 = 384B = 3 * 128B exact block boundary!)
                striped_ext.hash_chunk_ext(
                    lay_ext, 16ULL, false, false,
                    std::span<const ExtField>(efull_cw.data() + 7ULL * lay_ext.n_code, 16ULL * lay_ext.n_code),
                    {}, {}, {});
                // Chunk 2: remaining 10 rows
                striped_ext.hash_chunk_ext(
                    lay_ext, 10ULL, false, true,
                    std::span<const ExtField>(efull_cw.data() + 23ULL * lay_ext.n_code, 10ULL * lay_ext.n_code),
                    {}, {}, estriped_leaves);

                std::vector<Digest256> estriped_tree;
                build_merkle_tree_from_leaves(estriped_leaves, estriped_tree, false);
                ARCHZKP_CHECK(estriped_tree[1] == te_cpu.root());
                std::cout << "  [OK] Multi-stripe CudaMasterLeafHasher (stripe=64, 3 chunks, Fp & ExtField) == CPU bit-exact!\n";

                // Multi-chunk BLAKE3 CV-stack (> 1024 B leaf!) test for BOTH Fp (200 rows -> 1688B) and Ext (60 rows -> 1528B)
                {
                    const std::vector<TableRegistration> mc_fp_regs = {
                        TableRegistration::make("fp128", {128, 256}),
                        TableRegistration::make("fp64", {64, 256}),
                        TableRegistration::make("fp8", {8, 256}),
                    };
                    const auto lay_mcfp = JointMatrixLayout::build(5, false, mc_fp_regs, 256, 64, reg, true, 128);
                    ARCHZKP_CHECK(lay_mcfp.m_rows == 200ULL);
                    const auto mf0 = make_random_fp(311, 128 * 256);
                    const auto mf1 = make_random_fp(312, 64 * 256);
                    const auto mf2 = make_random_fp(313, 8 * 256);
                    const std::array<std::span<const Fp>, 3> mf_sp = {mf0, mf1, mf2};
                    const auto t_mcfp_cpu = JointMasterTree::commit_fp(lay_mcfp, make_seed(73), mf_sp, false);
                    const auto t_mcfp_gpu = JointMasterTree::commit_fp(lay_mcfp, make_seed(73), mf_sp, true);
                    ARCHZKP_CHECK(t_mcfp_cpu.root() == t_mcfp_gpu.root());

                    const PrfDeriver prf_mc(make_seed(73));
                    std::vector<Salt128> msalts(static_cast<size_t>(lay_mcfp.n_code));
                    for (uint64_t c = 0; c < lay_mcfp.n_code; ++c) msalts[c] = prf_mc.derive_column_salt(lay_mcfp.tree_id, c);
                    std::vector<ExtField> mpm(static_cast<size_t>(lay_mcfp.k_zk));
                    for (uint64_t i = 0; i < lay_mcfp.k_zk; ++i) mpm[i] = prf_mc.derive_ext_blinder(0x80000000U | lay_mcfp.tree_id, i);
                    std::vector<ExtField> mpm_cw(static_cast<size_t>(lay_mcfp.n_zk_code));
                    rs_encode_rows_ext(mpm, 1, static_cast<size_t>(lay_mcfp.k_zk), lay_mcfp.rate_inv, mpm_cw, false);
                    std::vector<Fp> mcoeffs(200ULL * lay_mcfp.k_poly);
                    for (uint64_t r = 0; r < 200ULL; ++r) {
                        t_mcfp_cpu.materialize_row_fp(r, std::span<Fp>(mcoeffs.data() + r * lay_mcfp.k_poly, lay_mcfp.k_poly));
                    }
                    std::vector<Fp> mcw(200ULL * lay_mcfp.n_code);
                    rs_encode_rows_folded_ref<Fp>(mcoeffs, 200, static_cast<size_t>(lay_mcfp.k_msg),
                                                  static_cast<size_t>(lay_mcfp.b_tail), lay_mcfp.rate_inv, mcw);

                    cuda::CudaMasterLeafHasher mc_fp_hasher(/*max_col_stripe=*/64ULL);
                    std::vector<Digest256> mc_fp_leaves(static_cast<size_t>(lay_mcfp.n_code));
                    // Chunk 0: 5 rows -> 88 + 40 = 128B; Chunk 1: 128 rows -> +1024B = 1152B (crosses 1024B boundary!); Chunk 2: 67 rows
                    mc_fp_hasher.hash_chunk_fp(lay_mcfp, 5ULL, true, false,
                                               std::span<const Fp>(mcw.data(), 5ULL * lay_mcfp.n_code), mpm_cw, msalts, {});
                    mc_fp_hasher.hash_chunk_fp(lay_mcfp, 128ULL, false, false,
                                               std::span<const Fp>(mcw.data() + 5ULL * lay_mcfp.n_code, 128ULL * lay_mcfp.n_code), {}, {}, {});
                    mc_fp_hasher.hash_chunk_fp(lay_mcfp, 67ULL, false, true,
                                               std::span<const Fp>(mcw.data() + 133ULL * lay_mcfp.n_code, 67ULL * lay_mcfp.n_code), {}, {}, mc_fp_leaves);
                    std::vector<Digest256> mc_fp_tree;
                    build_merkle_tree_from_leaves(mc_fp_leaves, mc_fp_tree, false);
                    ARCHZKP_CHECK(mc_fp_tree[1] == t_mcfp_cpu.root());

                    const std::vector<TableRegistration> mc_ext_regs = {
                        TableRegistration::make("ex32", {32, 256}),
                        TableRegistration::make("ex16", {16, 256}),
                        TableRegistration::make("ex8", {8, 256}),
                        TableRegistration::make("ex4", {4, 256}),
                    };
                    const auto lay_mcext = JointMatrixLayout::build(6, true, mc_ext_regs, 256, 64, reg, true, 128);
                    ARCHZKP_CHECK(lay_mcext.m_rows == 60ULL);
                    std::vector<ExtField> me0(32 * 256), me1(16 * 256), me2(8 * 256), me3(4 * 256);
                    for (size_t i = 0; i < me0.size(); ++i) me0[i] = ExtField(Fp(i + 1), Fp(i + 2), Fp(i + 3));
                    for (size_t i = 0; i < me1.size(); ++i) me1[i] = ExtField(Fp(i + 4), Fp(i + 5), Fp(i + 6));
                    for (size_t i = 0; i < me2.size(); ++i) me2[i] = ExtField(Fp(i + 7), Fp(i + 8), Fp(i + 9));
                    for (size_t i = 0; i < me3.size(); ++i) me3[i] = ExtField(Fp(i + 10), Fp(i + 11), Fp(i + 12));
                    const std::array<std::span<const ExtField>, 4> me_sp = {me0, me1, me2, me3};
                    const auto t_mcext_cpu = JointMasterTree::commit_ext(lay_mcext, make_seed(74), me_sp, false);
                    const auto t_mcext_gpu = JointMasterTree::commit_ext(lay_mcext, make_seed(74), me_sp, true);
                    ARCHZKP_CHECK(t_mcext_cpu.root() == t_mcext_gpu.root());

                    const PrfDeriver prf_mce(make_seed(74));
                    std::vector<Salt128> mesalts(static_cast<size_t>(lay_mcext.n_code));
                    for (uint64_t c = 0; c < lay_mcext.n_code; ++c) mesalts[c] = prf_mce.derive_column_salt(lay_mcext.tree_id, c);
                    std::vector<ExtField> mepm(static_cast<size_t>(lay_mcext.k_zk));
                    for (uint64_t i = 0; i < lay_mcext.k_zk; ++i) mepm[i] = prf_mce.derive_ext_blinder(0x80000000U | lay_mcext.tree_id, i);
                    std::vector<ExtField> mepm_cw(static_cast<size_t>(lay_mcext.n_zk_code));
                    rs_encode_rows_ext(mepm, 1, static_cast<size_t>(lay_mcext.k_zk), lay_mcext.rate_inv, mepm_cw, false);
                    std::vector<ExtField> mecoeffs(60ULL * lay_mcext.k_poly);
                    for (uint64_t r = 0; r < 60ULL; ++r) {
                        t_mcext_cpu.materialize_row_ext(r, std::span<ExtField>(mecoeffs.data() + r * lay_mcext.k_poly, lay_mcext.k_poly));
                    }
                    std::vector<ExtField> mecw(60ULL * lay_mcext.n_code);
                    rs_encode_rows_folded_ref<ExtField>(mecoeffs, 60, static_cast<size_t>(lay_mcext.k_msg),
                                                        static_cast<size_t>(lay_mcext.b_tail), lay_mcext.rate_inv, mecw);

                    cuda::CudaMasterLeafHasher mc_ext_hasher(/*max_col_stripe=*/64ULL);
                    std::vector<Digest256> mc_ext_leaves(static_cast<size_t>(lay_mcext.n_code));
                    // Chunk 0: 7 rows -> 88 + 168 = 256B; Chunk 1: 40 rows -> +960B = 1216B (crosses 1024B!); Chunk 2: 13 rows
                    mc_ext_hasher.hash_chunk_ext(lay_mcext, 7ULL, true, false,
                                                 std::span<const ExtField>(mecw.data(), 7ULL * lay_mcext.n_code), mepm_cw, mesalts, {});
                    mc_ext_hasher.hash_chunk_ext(lay_mcext, 40ULL, false, false,
                                                 std::span<const ExtField>(mecw.data() + 7ULL * lay_mcext.n_code, 40ULL * lay_mcext.n_code), {}, {}, {});
                    mc_ext_hasher.hash_chunk_ext(lay_mcext, 13ULL, false, true,
                                                 std::span<const ExtField>(mecw.data() + 47ULL * lay_mcext.n_code, 13ULL * lay_mcext.n_code), {}, {}, mc_ext_leaves);
                    std::vector<Digest256> mc_ext_tree;
                    build_merkle_tree_from_leaves(mc_ext_leaves, mc_ext_tree, false);
                    ARCHZKP_CHECK(mc_ext_tree[1] == t_mcext_cpu.root());
                    std::cout << "  [OK] Multi-chunk (>1024B BLAKE3 CV-stack) CudaMasterLeafHasher (200-row Fp & 60-row Ext) == CPU bit-exact!\n";
                }
            }
#endif
        }
    }

    // 2. 1B-scale streaming H100 VRAM & parity benchmark: m_rows = 256, k_data = 2^20, k_msg = 2^21, n_code = 2^24!
    // Monolithic codeword would be 256 * 2^24 * 8B = 32 GiB; streaming keeps VRAM < 6 GiB!
#if defined(ARCHZKP_CUDA_ENABLED)
    if (is_cuda_available()) {
        const auto reg = RegimeParams::make_fast_test(SecurityRegime::CA_D2);
        const uint64_t k_data = 1ULL << 20;  // 1M elements/row
        const std::vector<TableRegistration> regs = {
            TableRegistration::make("W_1b_slice", {256U, static_cast<uint32_t>(k_data)}),
        };
        const auto lay = JointMatrixLayout::build(9, false, regs, k_data, 64, reg, true, 512);
        ARCHZKP_CHECK(lay.m_rows == 256ULL && lay.k_msg == (1ULL << 20) && lay.n_code == (1ULL << 23));

        std::vector<Fp> big_data(256ULL * k_data);
        for (size_t i = 0; i < big_data.size(); ++i) {
            big_data[i] = Fp::from_raw_unchecked((static_cast<uint64_t>(i) * 6364136223846793005ULL + 1ULL) & 0xFFFFFFFFULL);
        }
        const std::array<std::span<const Fp>, 1> sp = {big_data};

        size_t free_before = 0, total_mem = 0;
        (void)cudaMemGetInfo(&free_before, &total_mem);
        const auto t0 = std::chrono::steady_clock::now();
        const auto tree = JointMasterTree::commit_fp(lay, make_seed(81), sp, /*prefer_cuda=*/true);
        const auto t1 = std::chrono::steady_clock::now();
        big_data.clear();
        big_data.shrink_to_fit();
        size_t free_after = 0;
        (void)cudaMemGetInfo(&free_after, &total_mem);

        // Verify uncached coeffs_fp_ & codeword_fp_ (zero monolithic 32 GiB allocation!)
        ARCHZKP_CHECK(tree.coeffs_fp().empty());
        ARCHZKP_CHECK(!tree.data_fp().empty());

        // Verify CPU == CUDA streaming combine_rows bit-exactness on 256 x 2^21!
        Transcript tr_w("STREAM_1B_COMBINE");
        const auto w_row = tr_w.squeeze_ext_vec("w", 256);
        const auto comb_gpu = tree.combine_rows(w_row, /*prefer_cuda=*/true);
        const auto comb_cpu = tree.combine_rows(w_row, /*prefer_cuda=*/false);
        ARCHZKP_CHECK(comb_gpu == comb_cpu);

        // Full end-to-end 3-round Code-Switch prove + verify on the 256 x 2^21 (n_code = 2^24) tree:
        // Compare production CA (q=128, h=7, ood=0) vs JOHNSON (q=75, h=6, ood=1) at pow_bits=28!
        for (SecurityRegime bench_rk : {SecurityRegime::CA_D2, SecurityRegime::JOHNSON_OOD}) {
            const auto breg = RegimeParams::make_production(bench_rk, 28U);
            const auto blay = JointMatrixLayout::build(
                9, false, regs, k_data, breg.per_opening_blinding_slots(), breg, true, 512);
            // Reuse big_data via fresh commit for exact production layout & timing comparison
            std::vector<Fp> bench_data(256ULL * k_data);
            for (size_t i = 0; i < bench_data.size(); ++i) {
                bench_data[i] = Fp::from_raw_unchecked(
                    (static_cast<uint64_t>(i) * 6364136223846793005ULL + 1ULL) & 0xFFFFFFFFULL);
            }
            const std::array<std::span<const Fp>, 1> bsp = {bench_data};
            const auto tc0 = std::chrono::steady_clock::now();
            const auto btree = JointMasterTree::commit_fp(blay, make_seed(81), bsp, /*prefer_cuda=*/true);
            const auto tc1 = std::chrono::steady_clock::now();
            bench_data.clear();
            bench_data.shrink_to_fit();

            const auto tp0 = std::chrono::steady_clock::now();
            Transcript tr_p("BENCH_1B_PCS");
            ProverPcsSession pcs_p(breg, make_seed(82), /*prefer_cuda=*/true);
            const uint32_t tidx = pcs_p.register_tree(&btree, &tr_p);
            const auto qpt = tr_p.squeeze_ext_vec("qpt", blay.tables[0].log2_elems);
            const ExtField val = btree.eval_table_mle(0, qpt);
            pcs_p.add_open_public_claim(tidx, 0, qpt, val);
            const auto prf = pcs_p.finalize_and_prove(tr_p);
            const auto tp1 = std::chrono::steady_clock::now();

            BinaryWriter bw;
            prf.serialize(bw);
            const std::array<JointMatrixLayout, 1> blay_arr = {blay};
            const size_t exp_bytes = BatSigmaPcsProof::exact_wire_bytes(blay_arr, breg);
            ARCHZKP_CHECK(bw.size() == exp_bytes);

            const auto tv0 = std::chrono::steady_clock::now();
            Transcript tr_v("BENCH_1B_PCS");
            VerifierPcsSession pcs_v(breg);
            const uint32_t vtidx = pcs_v.register_tree(btree.commitment(), &tr_v);
            const auto vpt = tr_v.squeeze_ext_vec("qpt", blay.tables[0].log2_elems);
            pcs_v.add_open_public_claim(vtidx, 0, vpt, val);
            pcs_v.finalize_and_verify(prf, tr_v);
            const auto tv1 = std::chrono::steady_clock::now();
            ARCHZKP_CHECK(tr_v.state() == tr_p.state());

            const double b_commit_s = std::chrono::duration<double>(tc1 - tc0).count();
            const double b_prove_ms = std::chrono::duration<double, std::milli>(tp1 - tp0).count();
            const double b_verify_ms = std::chrono::duration<double, std::milli>(tv1 - tv0).count();
            std::cout << "  [BENCH] 1B-scale H200 PCS (" << regime_to_string(bench_rk)
                      << ", pow=28b, q=" << breg.q_pcs << ", h=" << breg.cap_depth
                      << ", ood=" << breg.num_ood_samples
                      << "): proof=" << exp_bytes << " B ("
                      << (static_cast<double>(exp_bytes) / 1024.0) << " KiB), commit="
                      << b_commit_s << " s, prove=" << b_prove_ms << " ms, verify=" << b_verify_ms << " ms\n"
                      << std::flush;
        }

        const double commit_s = std::chrono::duration<double>(t1 - t0).count();
        const double used_after_gib = static_cast<double>(total_mem - free_after) / (1024.0 * 1024.0 * 1024.0);
        std::cout << "  [OK] 1B-scale H100 streaming PCS (256 x 2^21, n_code=2^24): commit=" << commit_s
                  << " s, resident_vram=" << used_after_gib << " GiB, combine_rows CPU==CUDA bit-exact!\n"
                  << std::flush;
    }
#endif
}

void test_johnson_ood_zero_round_base_case() {
    const auto reg = RegimeParams::make_fast_test(SecurityRegime::JOHNSON_OOD);
    const std::vector<TableRegistration> regs = {
        TableRegistration::make("small_base_a", {128}),
        TableRegistration::make("small_base_b", {64}),
    };
    const auto layout = JointMatrixLayout::build(
        /*tree_id=*/19, /*is_ext=*/false, regs, /*target_k_data=*/128,
        /*b_tail=*/32, reg, /*attach_periodic_mask=*/false);
    ARCHZKP_CHECK(layout.k_msg == 128ULL && layout.k_poly == 160ULL);
    ARCHZKP_CHECK(compute_code_switch_schedule(layout, reg).empty());

    const auto da = make_random_fp(401, 128);
    const auto db = make_random_fp(402, 64);
    const std::array<std::span<const Fp>, 2> spans = {da, db};
    const auto tree = JointMasterTree::commit_fp(layout, make_seed(19), spans, is_cuda_available());

    Transcript tr_p("M2_OOD_0ROUND");
    ProverPcsSession pcs_p(reg, make_seed(29), is_cuda_available());
    const uint32_t tidx = pcs_p.register_tree(&tree, &tr_p);
    const auto pta = tr_p.squeeze_ext_vec("pta", 7);
    const auto ptb = tr_p.squeeze_ext_vec("ptb", 6);
    const ExtField va = tree.eval_table_mle(0, pta);
    const ExtField vb = tree.eval_table_mle(1, ptb);
    pcs_p.add_open_public_claim(tidx, 0, pta, va);
    pcs_p.add_open_public_claim(tidx, 1, ptb, vb);
    const auto prf = pcs_p.finalize_and_prove(tr_p);

    BinaryWriter bw;
    prf.serialize(bw);
    const std::array<JointMatrixLayout, 1> lays = {layout};
    ARCHZKP_CHECK(bw.size() == BatSigmaPcsProof::exact_wire_bytes(lays, reg));
    BinaryReader br(bw.data());
    const auto parsed = BatSigmaPcsProof::deserialize(br, lays, reg);
    ARCHZKP_CHECK(br.eof() && parsed.tree_proofs[0].rounds.empty() && parsed.tree_proofs[0].ood_evals.size() == 1U);

    auto run_v = [&](const BatSigmaPcsProof& cand) {
        Transcript tr_v("M2_OOD_0ROUND");
        VerifierPcsSession pcs_v(reg);
        const uint32_t vt = pcs_v.register_tree(tree.commitment(), &tr_v);
        const auto vpa = tr_v.squeeze_ext_vec("pta", 7);
        const auto vpb = tr_v.squeeze_ext_vec("ptb", 6);
        pcs_v.add_open_public_claim(vt, 0, vpa, va);
        pcs_v.add_open_public_claim(vt, 1, vpb, vb);
        pcs_v.finalize_and_verify(cand, tr_v);
        return tr_v.state();
    };
    ARCHZKP_CHECK(run_v(parsed) == tr_p.state());
    auto bad = parsed;
    bad.tree_proofs[0].ood_evals[0] += ExtField::one();
    ARCHZKP_CHECK(expect_throws([&]() { (void)run_v(bad); }));
    std::cout << "  [OK] Johnson OOD 0-round base-case prove/verify & OOD tamper rejection (" << bw.size() << " B)\n";
}

// Explicit CRITICAL #B1 Regression: Commitment-Time Static OOD Anchor + Split-Brain Hybrid Merkle Tree Equivocation Attack!
void test_static_ood_anchor_and_split_brain_equivocation() {
    const auto reg = RegimeParams::make_fast_test(SecurityRegime::JOHNSON_OOD);

    // 1. Anchored 1-round CodeSwitch tree (m_rows=4, k_data=2048, b_tail=64, k_msg=4096) CPU == CUDA bit-exact parity
    //    plus tamper rejection on both b0_static_ood and static_ood_evals!
    {
        const std::vector<TableRegistration> regs = {
            TableRegistration::make("static_w0", {4U, 2048U}),
        };
        const auto lay = JointMatrixLayout::build(
            /*tree_id=*/0U, /*is_ext=*/false, regs, /*target_k_data=*/2048ULL,
            /*b_tail=*/64ULL, reg, /*attach_periodic_mask=*/false, /*min_mask_slots=*/0ULL,
            /*has_static_ood_anchor=*/true);
        ARCHZKP_CHECK(lay.has_static_ood_anchor && lay.m_rows == 4ULL && lay.k_msg == 2048ULL && lay.k_poly == 2112ULL);

        const auto w0 = make_random_fp(501, 4ULL * 2048ULL);
        const std::array<std::span<const Fp>, 1> sp = {w0};
        const auto tree_cpu = JointMasterTree::commit_fp(lay, make_seed(51), sp, false);
        ARCHZKP_CHECK(tree_cpu.static_ood_evals().size() == 4ULL);

        auto prove_anchored = [&](const JointMasterTree& tr_obj, bool prefer_cuda) {
            Transcript tr("M2_STATIC_OOD_ANCHOR");
            ProverPcsSession pcs(reg, make_seed(52), prefer_cuda);
            const uint32_t t0 = pcs.register_tree(&tr_obj, &tr);
            const auto pt = tr.squeeze_ext_vec("pt", lay.tables[0].log2_elems);
            const ExtField val = tr_obj.eval_table_mle(0U, pt);
            pcs.add_open_public_claim(t0, 0U, pt, val);
            const auto prf = pcs.finalize_and_prove(tr);
            BinaryWriter bw;
            prf.serialize(bw);
            const std::array<JointMatrixLayout, 1> lays = {lay};
            ARCHZKP_CHECK(bw.size() == BatSigmaPcsProof::exact_wire_bytes(lays, reg));
            return std::make_tuple(val, bw.data(), prf, tr.state());
        };

        const auto [val_cpu, bytes_cpu, prf_cpu, state_cpu] = prove_anchored(tree_cpu, false);
        ARCHZKP_CHECK(prf_cpu.tree_proofs[0].b0_static_ood.size() == 1U);

        // Verify wire round-trip
        {
            const std::array<JointMatrixLayout, 1> lays = {lay};
            BinaryReader br(bytes_cpu);
            const auto parsed = BatSigmaPcsProof::deserialize(br, lays, reg);
            ARCHZKP_CHECK(br.eof());
            ARCHZKP_CHECK(parsed.tree_proofs[0].b0_static_ood == prf_cpu.tree_proofs[0].b0_static_ood);
        }

        auto run_verify = [&](const MasterTreeCommitment& comm, const BatSigmaPcsProof& cand, ExtField claimed_v) {
            Transcript tr_v("M2_STATIC_OOD_ANCHOR");
            VerifierPcsSession vpcs(reg);
            const uint32_t vt = vpcs.register_tree(comm, &tr_v);
            const auto vpt = tr_v.squeeze_ext_vec("pt", lay.tables[0].log2_elems);
            vpcs.add_open_public_claim(vt, 0U, vpt, claimed_v);
            vpcs.finalize_and_verify(cand, tr_v);
            return tr_v.state();
        };

        ARCHZKP_CHECK(run_verify(tree_cpu.commitment(), prf_cpu, val_cpu) == state_cpu);

        // Tamper b0_static_ood -> MUST reject!
        {
            auto bad_prf = prf_cpu;
            bad_prf.tree_proofs[0].b0_static_ood[0] += ExtField::one();
            ARCHZKP_CHECK(expect_throws([&]() { (void)run_verify(tree_cpu.commitment(), bad_prf, val_cpu); }));
        }
        // Tamper static_ood_evals in commitment -> MUST reject!
        {
            auto bad_comm = tree_cpu.commitment();
            bad_comm.static_ood_evals[2] += ExtField::one();
            ARCHZKP_CHECK(expect_throws([&]() { (void)run_verify(bad_comm, prf_cpu, val_cpu); }));
        }

        if (is_cuda_available()) {
            const auto tree_gpu = JointMasterTree::commit_fp(lay, make_seed(51), sp, true);
            ARCHZKP_CHECK(tree_gpu.root() == tree_cpu.root());
            ARCHZKP_CHECK(tree_gpu.static_ood_evals() == tree_cpu.static_ood_evals());
            const auto [val_gpu, bytes_gpu, prf_gpu, state_gpu] = prove_anchored(tree_gpu, true);
            ARCHZKP_CHECK(val_gpu == val_cpu);
            ARCHZKP_CHECK(bytes_gpu == bytes_cpu);
            ARCHZKP_CHECK(state_gpu == state_cpu);
            ARCHZKP_CHECK(run_verify(tree_gpu.commitment(), prf_gpu, val_gpu) == state_gpu);
        }
    }

    // 2. Explicit Split-Brain Hybrid Merkle Tree Equivocation Attack:
    //    Construct a hybrid Merkle tree whose left half of columns [0 .. n_code/2) come from RS(A^(1))
    //    and right half [n_code/2 .. n_code) come from RS(A^(2)) (A^(1) != A^(2)), anchor
    //    static_ood_evals to A^(1) at z_static = derive_static_ood_point(layout, R_hybrid),
    //    and prove that opening A^(2) is deterministically rejected — even if EVERY queried Merkle
    //    opening path for A^(2) succeeds!
    {
        const std::vector<TableRegistration> regs = {
            TableRegistration::make("model_weights", {4U, 128U}),
        };
        const auto lay = JointMatrixLayout::build(
            /*tree_id=*/0U, /*is_ext=*/false, regs, /*target_k_data=*/128ULL,
            /*b_tail=*/64ULL, reg, /*attach_periodic_mask=*/false, /*min_mask_slots=*/0ULL,
            /*has_static_ood_anchor=*/true);
        ARCHZKP_CHECK(lay.m_rows == 4ULL && lay.k_msg == 128ULL && lay.k_poly == 192ULL && lay.n_code == 1024ULL);

        const auto model_a1 = make_random_fp(601, 4ULL * 128ULL);
        auto model_a2 = model_a1;
        model_a2[0] += Fp::from_raw_unchecked(1337ULL);   // Distinct malicious model A^(2) != A^(1)
        model_a2[257] += Fp::from_raw_unchecked(4242ULL);

        const Seed256 seed = make_seed(61);
        const std::array<std::span<const Fp>, 1> sp1 = {model_a1};
        const std::array<std::span<const Fp>, 1> sp2 = {model_a2};
        const auto tree1 = JointMasterTree::commit_fp(lay, seed, sp1, false);
        const auto tree2 = JointMasterTree::commit_fp(lay, seed, sp2, false);
        ARCHZKP_CHECK(tree1.root() != tree2.root());

        // RS-encode both A^(1) and A^(2) full coset-folded rows (length k_poly = k_msg + b_tail)
        const size_t m_rows = static_cast<size_t>(lay.m_rows);
        const size_t k_msg = static_cast<size_t>(lay.k_msg);
        const size_t b_tail = static_cast<size_t>(lay.b_tail);
        const size_t k_poly = static_cast<size_t>(lay.k_poly);
        const size_t n_code = static_cast<size_t>(lay.n_code);
        std::vector<Fp> coeffs1(m_rows * k_poly), coeffs2(m_rows * k_poly);
        for (size_t r = 0; r < m_rows; ++r) {
            tree1.materialize_row_fp(r, std::span<Fp>(coeffs1.data() + r * k_poly, k_poly));
            tree2.materialize_row_fp(r, std::span<Fp>(coeffs2.data() + r * k_poly, k_poly));
        }
        std::vector<Fp> cw1(m_rows * n_code), cw2(m_rows * n_code);
        rs_encode_rows_folded_ref<Fp>(coeffs1, m_rows, k_msg, b_tail, lay.rate_inv, cw1);
        rs_encode_rows_folded_ref<Fp>(coeffs2, m_rows, k_msg, b_tail, lay.rate_inv, cw2);

        // Build Split-Brain Hybrid Merkle Tree: left half from A^(1), right half from A^(2)!
        const PrfDeriver prf(seed);
        std::vector<Digest256> hybrid_nodes(2ULL * n_code);
        std::vector<Fp> col_buf(m_rows);
        for (size_t col = 0; col < n_code; ++col) {
            const auto& src_cw = (col < n_code / 2) ? cw1 : cw2;
            for (size_t r = 0; r < m_rows; ++r) {
                col_buf[r] = src_cw[r * n_code + col];
            }
            const Salt128 salt = prf.derive_column_salt(lay.tree_id, static_cast<uint64_t>(col));
            hybrid_nodes[n_code + col] = hash_master_leaf_fp(lay, static_cast<uint64_t>(col), salt, nullptr, col_buf);
        }
        for (size_t idx = n_code - 1; idx >= 1; --idx) {
            hybrid_nodes[idx] = blake3_merkle_node(hybrid_nodes[2 * idx], hybrid_nodes[2 * idx + 1]);
        }
        const Digest256 r_hybrid = hybrid_nodes[1];

        // Confirm hybrid Merkle tree verifies BOTH A^(1) columns on left half AND A^(2) columns on right half!
        {
            const std::array<uint64_t, 2> test_cols = {7ULL, n_code / 2ULL + 7ULL};
            std::array<Salt128, 2> test_salts = {
                prf.derive_column_salt(lay.tree_id, test_cols[0]),
                prf.derive_column_salt(lay.tree_id, test_cols[1]),
            };
            const auto op = extract_cap_merkle_opening(hybrid_nodes, n_code, reg.cap_depth, test_cols, test_salts);
            std::vector<Fp> c0(m_rows), c1(m_rows);
            for (size_t r = 0; r < m_rows; ++r) {
                c0[r] = cw1[r * n_code + test_cols[0]];
                c1[r] = cw2[r * n_code + test_cols[1]];
            }
            const std::array<Digest256, 2> leaves = {
                hash_master_leaf_fp(lay, test_cols[0], test_salts[0], nullptr, c0),
                hash_master_leaf_fp(lay, test_cols[1], test_salts[1], nullptr, c1),
            };
            ARCHZKP_CHECK(verify_cap_merkle_opening(r_hybrid, op, test_cols, leaves));
        }

        // Anchor static_ood_evals at z_static(lay, r_hybrid) to A^(1), and confirm A^(2) differs at z_static!
        const ExtField z_hybrid = derive_static_ood_point(lay, r_hybrid);
        ARCHZKP_CHECK(!z_hybrid.c1.is_zero() || !z_hybrid.c2.is_zero());
        auto eval_rows_at = [&](const std::vector<Fp>& coeffs, ExtField z) {
            std::vector<ExtField> out(m_rows);
            for (size_t r = 0; r < m_rows; ++r) {
                ExtField acc = ExtField::zero();
                for (int64_t c = static_cast<int64_t>(k_poly) - 1; c >= 0; --c) {
                    acc = acc * z + ExtField(coeffs[r * k_poly + static_cast<size_t>(c)]);
                }
                out[r] = acc;
            }
            return out;
        };
        const auto sood_a1_hybrid = eval_rows_at(coeffs1, z_hybrid);
        const auto sood_a2_hybrid = eval_rows_at(coeffs2, z_hybrid);
        ARCHZKP_CHECK(sood_a1_hybrid != sood_a2_hybrid);

        const MasterTreeCommitment comm_hybrid_anchored_to_a1{lay, r_hybrid, sood_a1_hybrid};

        // Attack A: Even with a 100% valid Merkle oracle for A^(2) (using tree2.root(), so EVERY column query
        //           passes Merkle verification for A^(2)!), anchoring static_ood_evals to A^(1) at z_static(tree2)
        //           deterministically rejects opening A^(2)!
        const ExtField z_t2 = derive_static_ood_point(lay, tree2.root());
        const auto sood_a1_at_t2 = eval_rows_at(coeffs1, z_t2);
        ARCHZKP_CHECK(sood_a1_at_t2 != tree2.static_ood_evals());
        const MasterTreeCommitment comm_t2_anchored_to_a1{lay, tree2.root(), sood_a1_at_t2};

        Transcript tr_a2("SPLIT_BRAIN_ATTACK");
        ProverPcsSession pcs_a2(reg, make_seed(62), false);
        const uint32_t t0 = pcs_a2.register_tree(&tree2, &tr_a2);
        const auto pt = tr_a2.squeeze_ext_vec("pt", lay.tables[0].log2_elems);
        const ExtField v2 = tree2.eval_table_mle(0U, pt);
        pcs_a2.add_open_public_claim(t0, 0U, pt, v2);
        const auto prf_a2 = pcs_a2.finalize_and_prove(tr_a2);

        // Sanity: honest A^(2) verifies against its OWN anchor tree2.static_ood_evals()
        {
            Transcript tr_ok("SPLIT_BRAIN_ATTACK");
            VerifierPcsSession v_ok(reg);
            const uint32_t vt = v_ok.register_tree(tree2.commitment(), &tr_ok);
            const auto vpt = tr_ok.squeeze_ext_vec("pt", lay.tables[0].log2_elems);
            v_ok.add_open_public_claim(vt, 0U, vpt, v2);
            v_ok.finalize_and_verify(prf_a2, tr_ok);
        }

        // Attack A1: Opening A^(2) against A^(1)-anchored commitment (same root as A^(2)) -> REJECTED!
        ARCHZKP_CHECK(expect_throws([&]() {
            Transcript tr_bad("SPLIT_BRAIN_ATTACK");
            VerifierPcsSession v_bad(reg);
            const uint32_t vt = v_bad.register_tree(comm_t2_anchored_to_a1, &tr_bad);
            const auto vpt = tr_bad.squeeze_ext_vec("pt", lay.tables[0].log2_elems);
            v_bad.add_open_public_claim(vt, 0U, vpt, v2);
            v_bad.finalize_and_verify(prf_a2, tr_bad);
        }));

        // Attack A2: Opening A^(2) against the Split-Brain Hybrid Merkle commitment (R_hybrid, A^(1)(z_hybrid)) -> REJECTED!
        ARCHZKP_CHECK(expect_throws([&]() {
            Transcript tr_bad("SPLIT_BRAIN_ATTACK");
            VerifierPcsSession v_bad(reg);
            const uint32_t vt = v_bad.register_tree(comm_hybrid_anchored_to_a1, &tr_bad);
            const auto vpt = tr_bad.squeeze_ext_vec("pt", lay.tables[0].log2_elems);
            v_bad.add_open_public_claim(vt, 0U, vpt, v2);
            v_bad.finalize_and_verify(prf_a2, tr_bad);
        }));

        // Attack B: Active malicious prover who builds a proof on A^(2) directly against `comm_hybrid_anchored_to_a1`
        //           transcript (matching R_hybrid & sood_a1_hybrid in Step 0, honest Step 1 Row-Merge on A^(2),
        //           honest B_0 & b0_static_ood = B_0(z_hybrid) in Step 2, honest u^(0) = B_0 + lam * w_R^T A^(2)
        //           in Step 3) -> MUST fail base_poly inner-product check at Step 3 BEFORE Step 4 Merkle checks!
        {
            // Run the exact verifier transcript on comm_hybrid_anchored_to_a1 with a forged b0_static_ood attempt too
            auto forged_prf = prf_a2;
            forged_prf.tree_proofs[0].b0_static_ood[0] += (sood_a2_hybrid[0] - sood_a1_hybrid[0]);
            bool rejected_step3 = false;
            try {
                Transcript tr_bad("SPLIT_BRAIN_ATTACK");
                VerifierPcsSession v_bad(reg);
                const uint32_t vt = v_bad.register_tree(comm_hybrid_anchored_to_a1, &tr_bad);
                const auto vpt = tr_bad.squeeze_ext_vec("pt", lay.tables[0].log2_elems);
                v_bad.add_open_public_claim(vt, 0U, vpt, v2);
                v_bad.finalize_and_verify(forged_prf, tr_bad);
            } catch (const std::runtime_error& ex) {
                rejected_step3 = (std::string(ex.what()).find("base_poly inner product") != std::string::npos);
            }
            ARCHZKP_CHECK(rejected_step3);
        }
    }

    std::cout << "  [OK] Commitment-time Static OOD Anchor parity + Split-Brain Hybrid Merkle Equivocation Attack REJECTED!\n";
}

void test_wave2_gpu_engines_parity() {
#if defined(ARCHZKP_CUDA_ENABLED)
    if (!is_cuda_available()) return;

    // 1. Hopper IMMA.16832 INT8 limb-sliced Vandermonde open_columns_fp bit-exact parity:
    //    Non-multiple-of-16 rows (m=33), extreme Goldilocks values (0, 1, P-1, 0x7F..7F, 0x80..00),
    //    both aligned (b_tail=384) and odd unaligned (b_tail=257) tails, across q in {17, 75, 128, 214}!
    {
        const uint64_t m_rows = 33ULL;
        const uint64_t k_data = 8192ULL;
        std::vector<Fp> data = make_random_fp(777, static_cast<size_t>(m_rows * k_data));
        data[0] = Fp::zero();
        data[1] = Fp::one();
        data[2] = Fp::from_raw_unchecked(GOLDILOCKS_P - 1ULL);
        data[3] = Fp::from_raw_unchecked(0x7F7F7F7F7F7F7F7FULL);
        data[4] = Fp::from_raw_unchecked(0x8000000000000000ULL);
        data[5] = Fp::from_raw_unchecked(0x7F7F7F7F7F7F7F80ULL);
        data[k_data - 1] = Fp::from_raw_unchecked(GOLDILOCKS_P - 1ULL);
        data[(m_rows - 1) * k_data + k_data - 1] = Fp::from_raw_unchecked(GOLDILOCKS_P - 2ULL);

        const Seed256 seed = make_seed(177);
        const PrfDeriver prf(seed);
        for (uint64_t b_tail : {384ULL, 257ULL}) {
            for (uint32_t q : {17U, 75U, 128U, 214U}) {
                const uint64_t n_code = 65536ULL;
                std::vector<Fp> xs(q);
                for (uint32_t k = 0; k < q; ++k) {
                    xs[k] = ntt_domain_point(n_code, (static_cast<uint64_t>(k) * 251ULL + 13ULL) % n_code);
                }
                std::vector<Fp> gpu_cols(static_cast<size_t>(q) * static_cast<size_t>(m_rows));
                cuda::cuda_open_columns_fp(seed, 42U, data, m_rows, k_data, b_tail, xs, gpu_cols);

                // Direct CPU Horner reference on every (row, query)
                for (uint64_t r = 0; r < m_rows; ++r) {
                    std::vector<Fp> full_row(static_cast<size_t>(k_data + b_tail));
                    std::memcpy(full_row.data(), data.data() + static_cast<size_t>(r * k_data),
                                static_cast<size_t>(k_data) * sizeof(Fp));
                    for (uint64_t j = 0; j < b_tail; ++j) {
                        full_row[static_cast<size_t>(k_data + j)] = prf.derive_fp_blinder(42U, r, j);
                    }
                    for (uint32_t k = 0; k < q; ++k) {
                        Fp acc = Fp::zero();
                        const Fp x = xs[k];
                        for (int64_t i = static_cast<int64_t>(full_row.size()) - 1; i >= 0; --i) {
                            acc = acc * x + full_row[static_cast<size_t>(i)];
                        }
                        ARCHZKP_CHECK(gpu_cols[static_cast<size_t>(k) * static_cast<size_t>(m_rows) +
                                               static_cast<size_t>(r)] == acc);
                    }
                }
            }
        }

        // The shared opening must preserve each column order, including duplicates.
        constexpr size_t kQueries = 75;
        std::array<Fp, kQueries> xs0, xs1;
        for (size_t k = 0; k < kQueries; ++k) {
            xs0[k] = ntt_domain_point(65536, (k % 57) * 251);
            xs1[k] = ntt_domain_point(65536, ((k + 20) % 67) * 251);
        }
        const auto seed1 = make_seed(178);
        std::vector<Fp> ref0(kQueries * m_rows), ref1(ref0.size()), dual0(ref0.size()), dual1(ref0.size());
        cuda::cuda_open_columns_fp(seed, 42, data, m_rows, k_data, 384, xs0, ref0);
        cuda::cuda_open_columns_fp(seed1, 43, data, m_rows, k_data, 257, xs1, ref1);
        const auto* bytes = reinterpret_cast<const uint8_t*>(data.data());
        const size_t split = data.size() / 2 + 1;
        using Codec = CompactFpRowSource::Codec;
        const CompactFpRowSource compact(m_rows, k_data, {
            {0, split, Codec::FP64, {bytes, split * sizeof(Fp)}},
            {split, data.size() - split, Codec::FP64, {bytes + split * sizeof(Fp), (data.size() - split) * sizeof(Fp)}},
        });
        ARCHZKP_CHECK(compact.try_promote_compact_to_device(0));
        cuda::cuda_open_columns_fp_dual(seed, 42, 384, xs0, dual0, seed1, 43, 257, xs1, dual1,
                                        {}, m_rows, k_data, nullptr, &compact);
        ARCHZKP_CHECK(dual0 == ref0 && dual1 == ref1);
        std::cout << "  [OK] Hopper IMMA.16832 open_columns_fp (m=33, b_tail=384/257, q=17/75/128/214) == CPU bit-exact!\n";
    }

    // 2. Full Wave-2 4-engine end-to-end CPU == CUDA 100% bit-exact proof parity across ALL 3 regimes
    //    (JOHNSON_OOD with GPU eval_u0_ood + add_ood_pin, CA_D2, STRICT_D3):
    //    - Tree 0: Fp uncached-on-GPU multi-chunk >1024B BLAKE3 CV-stack (m=129, k_data=65536, b_tail=384, k_msg=65536, k_poly=65920) ->
    //      exercises Zero-Bounce BLAKE3 commit (<6,128>) + Factored TensorRowDots + IMMA.16832 + GPU CodeSwitch + OOD!
    //    - Tree 1: ExtField periodic-mask (m=16, k_data=8192, b_tail=384, k_msg=8192, k_poly=8576) -> exercises
    //      Zero-Bounce Ext BLAKE3 commit + Factored Ext TensorRowDots + GPU CodeSwitch + B0/B1 + GPU OOD!
    for (SecurityRegime rk : {SecurityRegime::JOHNSON_OOD, SecurityRegime::CA_D2, SecurityRegime::STRICT_D3}) {
        const auto reg = RegimeParams::make_fast_test(rk);
        const std::vector<TableRegistration> fp_regs = {
            TableRegistration::make("W_big128", {128U, 65536U}),
            TableRegistration::make("W_tail1", {65536U}),
        };
        const std::vector<TableRegistration> ext_regs = {
            TableRegistration::make("E_big16", {16U, 8192U}),
        };
        const auto fp_lay = JointMatrixLayout::build(10, false, fp_regs, 65536ULL, 384ULL, reg, false);
        const auto ext_lay = JointMatrixLayout::build(11, true, ext_regs, 8192ULL, 384ULL, reg, true, 128ULL);
        ARCHZKP_CHECK(fp_lay.m_rows == 129ULL && fp_lay.k_msg == 65536ULL && fp_lay.k_poly == 65920ULL);
        ARCHZKP_CHECK(ext_lay.m_rows == 16ULL && ext_lay.k_msg == 8192ULL && ext_lay.k_poly == 8576ULL);

        const auto fp_d0 = make_random_fp(901, 128ULL * 65536ULL);
        const auto fp_d1 = make_random_fp(902, 65536ULL);
        const std::array<std::span<const Fp>, 2> fp_sp = {fp_d0, fp_d1};
        std::vector<ExtField> ext_d0(16ULL * 8192ULL);
        for (size_t i = 0; i < ext_d0.size(); ++i) {
            ext_d0[i] = ExtField(Fp::from_raw_unchecked((i * 1315423911ULL + 7ULL) % GOLDILOCKS_P),
                                 Fp::from_raw_unchecked((i * 2654435761ULL + 11ULL) % GOLDILOCKS_P),
                                 Fp::from_raw_unchecked((i * 97531ULL + 19ULL) % GOLDILOCKS_P));
        }
        const std::array<std::span<const ExtField>, 1> ext_sp = {ext_d0};

        auto run_wave2 = [&](bool prefer_cuda) {
            const auto t0_tree = JointMasterTree::commit_fp(fp_lay, make_seed(141), fp_sp, prefer_cuda);
            const auto t1_tree = JointMasterTree::commit_ext(ext_lay, make_seed(142), ext_sp, prefer_cuda);
            ARCHZKP_CHECK(!prefer_cuda || t0_tree.coeffs_fp().empty());
            Transcript tr(std::string("WAVE2_PARITY_") + regime_to_string(rk));
            ProverPcsSession pcs(reg, make_seed(143), prefer_cuda);
            const uint32_t tid0 = pcs.register_tree(&t0_tree, &tr);
            const uint32_t tid1 = pcs.register_tree(&t1_tree, &tr);

            const auto p0 = tr.squeeze_ext_vec("p0", fp_lay.tables[0].log2_elems);
            const auto p1 = tr.squeeze_ext_vec("p1", fp_lay.tables[1].log2_elems);
            const auto pe = tr.squeeze_ext_vec("pe", ext_lay.tables[0].log2_elems);
            const ExtField v0 = t0_tree.eval_table_mle(0, p0);
            const ExtField v1 = t0_tree.eval_table_mle(1, p1);
            const ExtField ve = t1_tree.eval_table_mle(0, pe);

            const ExtField combo = v0 + v1 * Fp::from_raw_unchecked(5ULL) + ve * Fp::from_raw_unchecked(7ULL);
            const auto hr = pcs.mask_scalar(combo, ExtField::one());
            tr.absorb_ext("combo_shown", hr.shown);

            LinearForm cl;
            cl.add_table_eval(tid0, 0, p0, ExtField::one());
            cl.add_table_eval(tid0, 1, p1, ExtField(Fp::from_raw_unchecked(5ULL)));
            cl.add_table_eval(tid1, 0, pe, ExtField(Fp::from_raw_unchecked(7ULL)));
            cl.add_hidden(hr, -ExtField::one());
            pcs.add_claim(std::move(cl));

            const auto prf = pcs.finalize_and_prove(tr);
            BinaryWriter bw;
            prf.serialize(bw);
            return std::make_tuple(t0_tree.commitment(), t1_tree.commitment(), hr.shown, bw.data(), tr.state());
        };

        const auto [c0_cpu, c1_cpu, shown_cpu, bytes_cpu, state_cpu] = run_wave2(false);
        const auto [c0_gpu, c1_gpu, shown_gpu, bytes_gpu, state_gpu] = run_wave2(true);

        ARCHZKP_CHECK(c0_cpu.root == c0_gpu.root);
        ARCHZKP_CHECK(c1_cpu.root == c1_gpu.root);
        ARCHZKP_CHECK(shown_cpu == shown_gpu);
        ARCHZKP_CHECK(bytes_cpu == bytes_gpu);
        ARCHZKP_CHECK(state_cpu == state_gpu);

        const std::array<JointMatrixLayout, 2> lays = {fp_lay, ext_lay};
        BinaryReader br(bytes_gpu);
        const auto parsed = BatSigmaPcsProof::deserialize(br, lays, reg);
        ARCHZKP_CHECK(br.eof());

        Transcript tr_v(std::string("WAVE2_PARITY_") + regime_to_string(rk));
        VerifierPcsSession pcs_v(reg);
        const uint32_t vt0 = pcs_v.register_tree(c0_gpu, &tr_v);
        const uint32_t vt1 = pcs_v.register_tree(c1_gpu, &tr_v);
        const auto vp0 = tr_v.squeeze_ext_vec("p0", fp_lay.tables[0].log2_elems);
        const auto vp1 = tr_v.squeeze_ext_vec("p1", fp_lay.tables[1].log2_elems);
        const auto vpe = tr_v.squeeze_ext_vec("pe", ext_lay.tables[0].log2_elems);
        const uint32_t vslot = pcs_v.alloc_mask_slots(1);
        tr_v.absorb_ext("combo_shown", shown_gpu);

        LinearForm vcl;
        vcl.add_table_eval(vt0, 0, vp0, ExtField::one());
        vcl.add_table_eval(vt0, 1, vp1, ExtField(Fp::from_raw_unchecked(5ULL)));
        vcl.add_table_eval(vt1, 0, vpe, ExtField(Fp::from_raw_unchecked(7ULL)));
        vcl.add_hidden(HiddenScalarRef{vslot, shown_gpu, ExtField::one()}, -ExtField::one());
        pcs_v.add_claim(std::move(vcl));
        pcs_v.finalize_and_verify(parsed, tr_v);
        ARCHZKP_CHECK(tr_v.state() == state_gpu);

        std::cout << "  [OK] Wave-2 4-engine full proof CPU == CUDA 100% bit-exact ("
                  << regime_to_string(rk) << ", ood=" << reg.num_ood_samples
                  << ", " << bytes_gpu.size() << " B)\n"
                  << std::flush;
    }
#endif
}

void test_wave4_hbm_pcs_parity() {
    // 1. Move-in commit_fp_owned / commit_ext_owned (std::vector&& and AlignedBuffer&&)
    //    + HBM3-resident device_data_{fp,ext}() + Static OOD anchor CPU == CUDA bit-exact parity.
    const auto reg = RegimeParams::make_fast_test(SecurityRegime::JOHNSON_OOD);
    const std::vector<TableRegistration> fp_regs = {
        TableRegistration::make("W_owned_main", {32U, 4096U}),
        TableRegistration::make("W_owned_tail", {4096U}),
    };
    const auto fp_lay = JointMatrixLayout::build(20, false, fp_regs, 4096ULL, 128ULL, reg, false, 0ULL,
                                                 /*has_static_ood_anchor=*/true);
    ARCHZKP_CHECK(fp_lay.m_rows == 33ULL && fp_lay.k_data == 4096ULL && fp_lay.k_msg == 4096ULL && fp_lay.k_poly == 4224ULL);

    const auto fp_d0 = make_random_fp(411, 32ULL * 4096ULL);
    const auto fp_d1 = make_random_fp(412, 4096ULL);
    const std::array<std::span<const Fp>, 2> fp_sp = {fp_d0, fp_d1};

    std::vector<Fp> packed_vec(static_cast<size_t>(fp_lay.m_rows * fp_lay.k_data), Fp::zero());
    std::memcpy(packed_vec.data(), fp_d0.data(), fp_d0.size() * sizeof(Fp));
    std::memcpy(packed_vec.data() + 32ULL * 4096ULL, fp_d1.data(), fp_d1.size() * sizeof(Fp));
    AlignedFpBuffer packed_aligned(packed_vec.size(), /*zero_init=*/false);
    std::memcpy(packed_aligned.data(), packed_vec.data(), packed_vec.size() * sizeof(Fp));

    const Seed256 seed_fp = make_seed(151);
    const auto t_ref_cpu = JointMasterTree::commit_fp(fp_lay, seed_fp, fp_sp, false);
    auto packed_vec_cpu = packed_vec;
    const auto t_own_vec_cpu = JointMasterTree::commit_fp_owned(fp_lay, seed_fp, std::move(packed_vec_cpu), false);
    AlignedFpBuffer packed_al_cpu(packed_vec.size(), false);
    std::memcpy(packed_al_cpu.data(), packed_vec.data(), packed_vec.size() * sizeof(Fp));
    const auto t_own_al_cpu = JointMasterTree::commit_fp_owned(fp_lay, seed_fp, std::move(packed_al_cpu), false);

    ARCHZKP_CHECK(t_ref_cpu.root() == t_own_vec_cpu.root());
    ARCHZKP_CHECK(t_ref_cpu.root() == t_own_al_cpu.root());
    ARCHZKP_CHECK(!t_ref_cpu.static_ood_evals().empty());
    ARCHZKP_CHECK(t_ref_cpu.static_ood_evals() == t_own_vec_cpu.static_ood_evals());
    ARCHZKP_CHECK(t_ref_cpu.static_ood_evals() == t_own_al_cpu.static_ood_evals());

    // ExtField commit_ext_owned parity
    const std::vector<TableRegistration> ext_regs = {TableRegistration::make("E_owned", {16U, 2048U})};
    const auto ext_lay = JointMatrixLayout::build(21, true, ext_regs, 2048ULL, 128ULL, reg, true, 128ULL);
    std::vector<ExtField> ext_packed(static_cast<size_t>(ext_lay.m_rows * ext_lay.k_data));
    for (size_t i = 0; i < ext_packed.size(); ++i) {
        ext_packed[i] = ExtField(Fp::from_raw_unchecked((i * 11400714819323198485ULL + 3ULL) % GOLDILOCKS_P),
                                 Fp::from_raw_unchecked((i * 2654435761ULL + 17ULL) % GOLDILOCKS_P),
                                 Fp::from_raw_unchecked((i * 65537ULL + 29ULL) % GOLDILOCKS_P));
    }
    const std::array<std::span<const ExtField>, 1> ext_sp = {ext_packed};
    const Seed256 seed_ext = make_seed(152);
    const auto te_ref_cpu = JointMasterTree::commit_ext(ext_lay, seed_ext, ext_sp, false);
    AlignedExtBuffer ext_al_cpu(ext_packed.size(), false);
    std::memcpy(ext_al_cpu.data(), ext_packed.data(), ext_packed.size() * sizeof(ExtField));
    const auto te_own_cpu = JointMasterTree::commit_ext_owned(ext_lay, seed_ext, std::move(ext_al_cpu), false);
    ARCHZKP_CHECK(te_ref_cpu.root() == te_own_cpu.root());

#if defined(ARCHZKP_CUDA_ENABLED)
    if (is_cuda_available()) {
        auto packed_vec_gpu = packed_vec;
        auto t_own_vec_gpu = JointMasterTree::commit_fp_owned(fp_lay, seed_fp, std::move(packed_vec_gpu), true);
        auto t_own_al_gpu = JointMasterTree::commit_fp_owned(fp_lay, seed_fp, std::move(packed_aligned), true);
        AlignedExtBuffer ext_al_gpu(ext_packed.size(), false);
        std::memcpy(ext_al_gpu.data(), ext_packed.data(), ext_packed.size() * sizeof(ExtField));
        auto te_own_gpu = JointMasterTree::commit_ext_owned(ext_lay, seed_ext, std::move(ext_al_gpu), true);

        ARCHZKP_CHECK(t_own_vec_gpu.root() == t_ref_cpu.root());
        ARCHZKP_CHECK(t_own_al_gpu.root() == t_ref_cpu.root());
        ARCHZKP_CHECK(te_own_gpu.root() == te_ref_cpu.root());
        ARCHZKP_CHECK(t_own_al_gpu.device_data_fp() != nullptr);
        ARCHZKP_CHECK(te_own_gpu.device_data_ext() != nullptr);
        ARCHZKP_CHECK(t_own_al_gpu.static_ood_evals() == t_ref_cpu.static_ood_evals());

        // Multi-query batched tensor_row_dots_fp (<4>, <2>, <1> groups + mixed offsets, host AND device ptr!)
        {
            Transcript tr_q("WAVE4_BATCH_ROWDOTS");
            std::vector<std::vector<ExtField>> r_cols;
            std::vector<size_t> col_offsets;
            std::vector<uint32_t> active_bits;
            // 7 queries sharing (col_offset=0, active_bits=12) -> exercises <4> + <2> + <1>
            for (int q = 0; q < 7; ++q) {
                col_offsets.push_back(0ULL);
                active_bits.push_back(12U);
                r_cols.push_back(tr_q.squeeze_ext_vec("q0_" + std::to_string(q), 12U));
            }
            // 3 queries sharing (col_offset=1024, active_bits=10) -> exercises <2> + <1>
            for (int q = 0; q < 3; ++q) {
                col_offsets.push_back(1024ULL);
                active_bits.push_back(10U);
                r_cols.push_back(tr_q.squeeze_ext_vec("q1_" + std::to_string(q), 10U));
            }
            const size_t nq = r_cols.size();
            std::vector<ExtField> out_host_path(nq * static_cast<size_t>(fp_lay.m_rows), ExtField::zero());
            std::vector<ExtField> out_dev_path(nq * static_cast<size_t>(fp_lay.m_rows), ExtField::zero());
            std::vector<cuda::TensorDotQuery> q_host(nq);
            std::vector<cuda::TensorDotQuery> q_dev(nq);
            for (size_t qi = 0; qi < nq; ++qi) {
                q_host[qi] = cuda::TensorDotQuery{
                    col_offsets[qi], active_bits[qi], r_cols[qi],
                    std::span<ExtField>(out_host_path.data() + qi * static_cast<size_t>(fp_lay.m_rows),
                                        static_cast<size_t>(fp_lay.m_rows))};
                q_dev[qi] = cuda::TensorDotQuery{
                    col_offsets[qi], active_bits[qi], r_cols[qi],
                    std::span<ExtField>(out_dev_path.data() + qi * static_cast<size_t>(fp_lay.m_rows),
                                        static_cast<size_t>(fp_lay.m_rows))};
            }
            cuda::cuda_matrix_row_dots_tensor_batch_fp(t_own_al_gpu.data_fp(), fp_lay.m_rows, fp_lay.k_data, q_host,
                                                       nullptr);
            cuda::cuda_matrix_row_dots_tensor_batch_fp(t_own_al_gpu.data_fp(), fp_lay.m_rows, fp_lay.k_data, q_dev,
                                                       t_own_al_gpu.device_data_fp());
            ARCHZKP_CHECK(out_host_path == out_dev_path);
            for (size_t qi = 0; qi < nq; ++qi) {
                std::vector<ExtField> w(1ULL << active_bits[qi], ExtField::zero());
                w[0] = ExtField::one();
                for (uint32_t b = 0; b < active_bits[qi]; ++b) {
                    const size_t half = 1ULL << b;
                    const ExtField rb = r_cols[qi][b];
                    const ExtField omrb = ExtField::one() - rb;
                    for (size_t i = 0; i < half; ++i) {
                        const ExtField prev = w[i];
                        w[i] = prev * omrb;
                        w[i + half] = prev * rb;
                    }
                }
                for (uint64_t r = 0; r < fp_lay.m_rows; ++r) {
                    ExtField ref = ExtField::zero();
                    const Fp* rowp = t_ref_cpu.data_fp().data() + r * fp_lay.k_data + col_offsets[qi];
                    for (size_t c = 0; c < w.size(); ++c) {
                        ref += w[c] * rowp[c];
                    }
                    ARCHZKP_CHECK(out_dev_path[qi * static_cast<size_t>(fp_lay.m_rows) + static_cast<size_t>(r)] == ref);
                }
            }
        }

        // Fused RS-encode coset kernel (skip_final_transpose=true & false, zero-tail active_len < k_msg) vs CPU
        // across BOTH single-level SMEM NTT (k_msg=4096) AND Four-Step transposed output (k_msg=65536)!
        for (size_t k_msg : {size_t{4096}, size_t{65536}}) {
            const size_t nrows = (k_msg == 4096) ? 5 : 2;
            const size_t active_len = (k_msg / 2) + 79;
            const uint32_t rate_inv = 8;
            const size_t n_code = k_msg * rate_inv;
            std::vector<Fp> msg_fp(nrows * k_msg, Fp::zero());
            const auto rnd = make_random_fp(419 + k_msg, nrows * active_len);
            for (size_t r = 0; r < nrows; ++r) {
                std::memcpy(msg_fp.data() + r * k_msg, rnd.data() + r * active_len, active_len * sizeof(Fp));
            }
            std::vector<Fp> cw_cpu(nrows * n_code);
            rs_encode_rows_fp(msg_fp, nrows, k_msg, rate_inv, cw_cpu, false);

            Fp* d_msg = nullptr;
            Fp* d_out = nullptr;
            Fp* d_tmp = nullptr;
            ARCHZKP_CHECK(cudaMalloc(&d_msg, msg_fp.size() * sizeof(Fp)) == cudaSuccess);
            ARCHZKP_CHECK(cudaMalloc(&d_out, nrows * k_msg * sizeof(Fp)) == cudaSuccess);
            ARCHZKP_CHECK(cudaMalloc(&d_tmp, nrows * k_msg * sizeof(Fp)) == cudaSuccess);
            ARCHZKP_CHECK(cudaMemcpy(d_msg, msg_fp.data(), msg_fp.size() * sizeof(Fp), cudaMemcpyHostToDevice) ==
                          cudaSuccess);

            std::vector<Fp> h_coset(nrows * k_msg);
            for (bool skip_tr : {false, true}) {
                for (uint32_t c = 0; c < rate_inv; ++c) {
                    uint32_t log_n1 = 0U;
                    uint32_t log_n2 = 0U;
                    cuda::cuda_rs_encode_cosets_device_fused_fp(d_msg, nrows, active_len, k_msg, rate_inv, c, 1U, d_out,
                                                                d_tmp, skip_tr, log_n1, log_n2, nullptr);
                    ARCHZKP_CHECK(cudaMemcpy(h_coset.data(), d_out, h_coset.size() * sizeof(Fp),
                                             cudaMemcpyDeviceToHost) == cudaSuccess);
                    if (skip_tr && k_msg == 65536) {
                        ARCHZKP_CHECK(log_n1 > 0U && log_n2 > 0U);
                    }
                    const uint64_t n1 = 1ULL << log_n1;
                    const uint64_t n2 = 1ULL << log_n2;
                    ARCHZKP_CHECK(n1 * n2 == k_msg);
                    for (size_t r = 0; r < nrows; ++r) {
                        for (uint64_t idx = 0; idx < k_msg; ++idx) {
                            const uint64_t q =
                                (log_n1 > 0U) ? (((idx & (n2 - 1ULL)) << log_n1) | (idx >> log_n2)) : idx;
                            const uint64_t col = q * static_cast<uint64_t>(rate_inv) + c;
                            ARCHZKP_CHECK(h_coset[r * k_msg + idx] == cw_cpu[r * n_code + col]);
                        }
                    }
                }
            }
            cudaFree(d_msg);
            cudaFree(d_out);
            cudaFree(d_tmp);
        }

        // Full end-to-end proof parity with HBM3-resident trees AND after release_device_data()!
        auto prove_with_trees = [&](const JointMasterTree& t0, const JointMasterTree& t1, bool prefer_cuda) {
            Transcript tr("WAVE4_END2END_HBM");
            ProverPcsSession pcs(reg, make_seed(153), prefer_cuda);
            const uint32_t id0 = pcs.register_tree(&t0, &tr);
            const uint32_t id1 = pcs.register_tree(&t1, &tr);
            const auto p0 = tr.squeeze_ext_vec("p0", fp_lay.tables[0].log2_elems);
            const auto p1 = tr.squeeze_ext_vec("p1", fp_lay.tables[1].log2_elems);
            const auto pe = tr.squeeze_ext_vec("pe", ext_lay.tables[0].log2_elems);
            const ExtField v0 = t0.eval_table_mle(0, p0);
            const ExtField v1 = t0.eval_table_mle(1, p1);
            const ExtField ve = t1.eval_table_mle(0, pe);
            const auto hr = pcs.mask_scalar(v0 + v1 + ve, ExtField::one());
            tr.absorb_ext("shown", hr.shown);
            LinearForm cl;
            cl.add_table_eval(id0, 0, p0, ExtField::one());
            cl.add_table_eval(id0, 1, p1, ExtField::one());
            cl.add_table_eval(id1, 0, pe, ExtField::one());
            cl.add_hidden(hr, -ExtField::one());
            pcs.add_claim(std::move(cl));
            const auto prf = pcs.finalize_and_prove(tr);
            BinaryWriter bw;
            prf.serialize(bw);
            return std::make_pair(bw.data(), tr.state());
        };

        const auto [bytes_cpu, state_cpu] = prove_with_trees(t_ref_cpu, te_ref_cpu, false);
        const auto [bytes_hbm, state_hbm] = prove_with_trees(t_own_al_gpu, te_own_gpu, true);
        ARCHZKP_CHECK(bytes_cpu == bytes_hbm);
        ARCHZKP_CHECK(state_cpu == state_hbm);

        t_own_al_gpu.release_device_data();
        te_own_gpu.release_device_data();
        ARCHZKP_CHECK(t_own_al_gpu.device_data_fp() == nullptr);
        ARCHZKP_CHECK(te_own_gpu.device_data_ext() == nullptr);
        const auto [bytes_rel, state_rel] = prove_with_trees(t_own_al_gpu, te_own_gpu, true);
        ARCHZKP_CHECK(bytes_cpu == bytes_rel);
        ARCHZKP_CHECK(state_cpu == state_rel);

        std::cout << "  [OK] Wave-4 HBM-resident PCS (commit_*_owned, static OOD, batched RowDots <4>/<2>/<1>, "
                     "fused RS-encode, release fallback) CPU == CUDA bit-exact!\n"
                  << std::flush;
    } else
#endif
    {
        std::cout << "  [OK] Wave-4 commit_*_owned CPU parity verified\n" << std::flush;
    }
}

void test_protocol_v3_coset_folding_and_layered_rates() {
    // 1. Protocol version, RegimeParams layered 1/8 static & 1/4 online rates, and GPU arena toggle API
    ARCHZKP_CHECK(std::string_view(PROTOCOL_VERSION) == "ARCHZKP-PROD-V3");
    {
        const auto p_j = RegimeParams::make_production(SecurityRegime::JOHNSON_OOD, 28U);
        ARCHZKP_CHECK(p_j.rs_rate_inv == 8U && p_j.q_pcs == 79U && p_j.cap_depth == 6U);
        ARCHZKP_CHECK(p_j.online_rs_rate_inv == 4U && p_j.online_q_pcs == 119U && p_j.online_cap_depth == 6U);
        ARCHZKP_CHECK(p_j.rate_inv_for(false) == 8U && p_j.rate_inv_for(true) == 4U);
        ARCHZKP_CHECK(p_j.q_pcs_for(false) == 79U && p_j.q_pcs_for(true) == 119U);
        ARCHZKP_CHECK(p_j.cap_depth_for(false) == 6U && p_j.cap_depth_for(true) == 6U);
        ARCHZKP_CHECK(p_j.per_opening_blinding_slots_for(false) == 80U);
        ARCHZKP_CHECK(p_j.per_opening_blinding_slots_for(true) == 120U);
        ARCHZKP_CHECK(p_j.q_pcs_for_rate(8U) == 79U && p_j.q_pcs_for_rate(4U) == 119U);
        ARCHZKP_CHECK(p_j.cap_depth_for_rate(8U) == 6U && p_j.cap_depth_for_rate(4U) == 6U);
        ARCHZKP_CHECK(RegimeParams::johnson_algebraic_soundness_bits_rho(1ULL << 32, 0.30) > 128.0);

        for (SecurityRegime rk : {SecurityRegime::CA_D2, SecurityRegime::STRICT_D3, SecurityRegime::JOHNSON_OOD}) {
            const auto rp = RegimeParams::make_production(rk, 28U);
            const double rho_onl = (static_cast<double>(rp.code_switch_base_limit) +
                                    static_cast<double>(rp.online_q_pcs + rp.num_ood_samples)) /
                                   (static_cast<double>(rp.online_rs_rate_inv) *
                                    static_cast<double>(rp.code_switch_base_limit));
            const double bits_onl =
                static_cast<double>(rp.online_q_pcs) *
                (-std::log2(1.0 - RegimeParams::proximity_delta_rho(rk, rho_onl)));
            ARCHZKP_CHECK(bits_onl >= static_cast<double>(rp.needed_col_bits()) - 1e-9);

            // L-1 invariant: NO production CodeSwitch fold round ever produces n_next < 4096!
            for (uint64_t km : {8192ULL, 16384ULL, 131072ULL, 2097152ULL, 33554432ULL}) {
                const auto sc = compute_code_switch_schedule(
                    km, rp.per_opening_blinding_slots_for(true), rp.online_rs_rate_inv, rp);
                for (const auto& st : sc) {
                    ARCHZKP_CHECK(st.n_next >= 4096ULL);
                }
            }
            ARCHZKP_CHECK(compute_code_switch_schedule(
                              8192ULL, rp.per_opening_blinding_slots_for(true), rp.online_rs_rate_inv, rp)
                              .empty());
        }

        const auto f_j = RegimeParams::make_fast_test(SecurityRegime::JOHNSON_OOD);
        ARCHZKP_CHECK(f_j.target_security_bits == 0U);
        ARCHZKP_CHECK(f_j.rs_rate_inv == 8U && f_j.q_pcs == 24U && f_j.cap_depth == 4U);
        ARCHZKP_CHECK(f_j.online_rs_rate_inv == 4U && f_j.online_q_pcs == 28U && f_j.online_cap_depth == 4U);

        // Exact fixed-point zero-doubling check on production online rate at k_data == 4096
        const std::vector<TableRegistration> r4k = {TableRegistration::make("onl_4k", {4U, 4096U})};
        const auto lay4k = JointMatrixLayout::build(
            1U, false, r4k, 4096ULL, p_j.per_opening_blinding_slots_for(true), p_j,
            /*attach_periodic_mask=*/false, 0ULL, false, /*use_online_rate=*/true);
        ARCHZKP_CHECK(lay4k.is_online_rate && lay4k.rate_inv == 4U);
        ARCHZKP_CHECK(lay4k.k_msg == 4096ULL && lay4k.k_poly == 4216ULL && lay4k.n_code == 16384ULL);

        // GPU Arena toggle & release API smoke test
        const bool prev_arena = is_gpu_arena_enabled();
        set_gpu_arena_enabled(true);
        ARCHZKP_CHECK(is_gpu_arena_enabled());
        release_gpu_arena();
        set_gpu_arena_enabled(false);
        ARCHZKP_CHECK(!is_gpu_arena_enabled());
        set_gpu_arena_enabled(prev_arena);
    }

    // 2. Fallback case b_tail > k_data (k_data=32, b_tail=64 -> k_msg=64 > k_data, k_poly=128)
    //    for both static rate=1/8 (anchored) and online rate=1/4 (Fp & ExtField)
    {
        const auto reg = RegimeParams::make_fast_test(SecurityRegime::JOHNSON_OOD);
        const std::vector<TableRegistration> regs = {TableRegistration::make("small_32", {4U, 32U})};
        for (bool use_online : {false, true}) {
            const bool anchored = !use_online;
            const auto lay_fp = JointMatrixLayout::build(
                use_online ? 11U : 10U, /*is_ext=*/false, regs, /*target_k_data=*/32ULL,
                /*b_tail=*/64ULL, reg, /*attach_periodic_mask=*/false, 0ULL, anchored, use_online);
            ARCHZKP_CHECK(lay_fp.k_data == 32ULL && lay_fp.b_tail == 64ULL);
            ARCHZKP_CHECK(lay_fp.k_msg == 64ULL && lay_fp.k_poly == 128ULL);
            ARCHZKP_CHECK(lay_fp.is_online_rate == use_online);
            ARCHZKP_CHECK(lay_fp.rate_inv == (use_online ? 4U : 8U));
            ARCHZKP_CHECK(lay_fp.n_code == lay_fp.k_msg * static_cast<uint64_t>(lay_fp.rate_inv));

            const auto dat_fp = make_random_fp(810 + (use_online ? 1 : 0), 4ULL * 32ULL);
            const std::array<std::span<const Fp>, 1> sp_fp = {dat_fp};
            const auto t_cpu = JointMasterTree::commit_fp(lay_fp, make_seed(81), sp_fp, false);

            Transcript tr_p("V3_BTAIL_GT_KDATA");
            ProverPcsSession pcs_p(reg, make_seed(82), false);
            const uint32_t tid = pcs_p.register_tree(&t_cpu, &tr_p);
            const auto pt = tr_p.squeeze_ext_vec("pt", lay_fp.tables[0].log2_elems);
            const ExtField val = t_cpu.eval_table_mle(0U, pt);
            pcs_p.add_open_public_claim(tid, 0U, pt, val);
            const auto prf = pcs_p.finalize_and_prove(tr_p);

            const std::array<JointMatrixLayout, 1> lays = {lay_fp};
            BinaryWriter bw;
            prf.serialize(bw);
            ARCHZKP_CHECK(bw.size() == BatSigmaPcsProof::exact_wire_bytes(lays, reg));
            BinaryReader br(bw.data());
            const auto parsed = BatSigmaPcsProof::deserialize(br, lays, reg);
            ARCHZKP_CHECK(br.eof());
            ARCHZKP_CHECK(parsed.tree_proofs[0].base_poly.size() == 128ULL);
            ARCHZKP_CHECK(parsed.tree_proofs[0].master_merkle.col_salts.size() == reg.q_pcs_for(use_online));

            Transcript tr_v("V3_BTAIL_GT_KDATA");
            VerifierPcsSession pcs_v(reg);
            const uint32_t vtid = pcs_v.register_tree(t_cpu.commitment(), &tr_v);
            const auto vpt = tr_v.squeeze_ext_vec("pt", lay_fp.tables[0].log2_elems);
            pcs_v.add_open_public_claim(vtid, 0U, vpt, val);
            pcs_v.finalize_and_verify(parsed, tr_v);
            ARCHZKP_CHECK(tr_v.state() == tr_p.state());

            // Tampering with final tail entry base_poly[127] MUST fail!
            auto bad = parsed;
            bad.tree_proofs[0].base_poly.back() += ExtField::one();
            ARCHZKP_CHECK(expect_throws([&]() {
                Transcript tr_b("V3_BTAIL_GT_KDATA");
                VerifierPcsSession pcs_b(reg);
                const uint32_t btid = pcs_b.register_tree(t_cpu.commitment(), &tr_b);
                const auto bpt = tr_b.squeeze_ext_vec("pt", lay_fp.tables[0].log2_elems);
                pcs_b.add_open_public_claim(btid, 0U, bpt, val);
                pcs_b.finalize_and_verify(bad, tr_b);
            }));

            if (is_cuda_available()) {
                const auto t_gpu = JointMasterTree::commit_fp(lay_fp, make_seed(81), sp_fp, true);
                ARCHZKP_CHECK(t_gpu.root() == t_cpu.root());
                ARCHZKP_CHECK(t_gpu.static_ood_evals() == t_cpu.static_ood_evals());
            }
        }

        // ExtField fallback with b_tail > k_data & online rate
        const auto lay_ext = JointMatrixLayout::build(
            12U, /*is_ext=*/true, regs, /*target_k_data=*/32ULL, /*b_tail=*/64ULL, reg,
            /*attach_periodic_mask=*/false, 0ULL, false, /*use_online_rate=*/true);
        ARCHZKP_CHECK(lay_ext.k_msg == 64ULL && lay_ext.k_poly == 128ULL && lay_ext.n_code == 256ULL);
        std::vector<ExtField> dat_ext(4ULL * 32ULL);
        for (size_t i = 0; i < dat_ext.size(); ++i) {
            dat_ext[i] = ExtField(Fp(i * 17ULL + 3ULL), Fp(i * 31ULL + 5ULL), Fp(i * 61ULL + 7ULL));
        }
        const std::array<std::span<const ExtField>, 1> sp_ext = {dat_ext};
        const auto te_cpu = JointMasterTree::commit_ext(lay_ext, make_seed(83), sp_ext, false);
        Transcript tr_pe("V3_BTAIL_GT_KDATA_EXT");
        ProverPcsSession pcs_pe(reg, make_seed(84), false);
        const uint32_t tide = pcs_pe.register_tree(&te_cpu, &tr_pe);
        const auto pte = tr_pe.squeeze_ext_vec("pt", lay_ext.tables[0].log2_elems);
        const ExtField vale = te_cpu.eval_table_mle(0U, pte);
        pcs_pe.add_open_public_claim(tide, 0U, pte, vale);
        const auto prfe = pcs_pe.finalize_and_prove(tr_pe);
        Transcript tr_ve("V3_BTAIL_GT_KDATA_EXT");
        VerifierPcsSession pcs_ve(reg);
        const uint32_t vtide = pcs_ve.register_tree(te_cpu.commitment(), &tr_ve);
        const auto vpte = tr_ve.squeeze_ext_vec("pt", lay_ext.tables[0].log2_elems);
        pcs_ve.add_open_public_claim(vtide, 0U, vpte, vale);
        pcs_ve.finalize_and_verify(prfe, tr_ve);
        ARCHZKP_CHECK(tr_ve.state() == tr_pe.state());
    }

    // 3. Mixed 4-tree ProverPcsSession / VerifierPcsSession across ALL 3 regimes:
    //    Tree 0: static rate=1/8 (has_static_ood_anchor in JOHNSON_OOD), Fp, 1-round fold
    //    Tree 1: online rate=1/4, Fp + periodic mask, 1-round fold
    //    Tree 2: online rate=1/4, ExtField, 1-round fold
    //    Tree 3: online rate=1/4, Fp, non-multiple-of-16 b_tail=33, 2-round fold (8192 -> 512 -> 32, l_base=33)
    for (SecurityRegime rk : {SecurityRegime::CA_D2, SecurityRegime::STRICT_D3, SecurityRegime::JOHNSON_OOD}) {
        const auto reg = RegimeParams::make_fast_test(rk);
        const bool is_johnson = (rk == SecurityRegime::JOHNSON_OOD);

        const std::vector<TableRegistration> r0 = {TableRegistration::make("T0_static_W", {4U, 4096U})};
        const std::vector<TableRegistration> r1 = {TableRegistration::make("T1_online_X", {2U, 4096U}),
                                                   TableRegistration::make("T1_online_S", {512U})};
        const std::vector<TableRegistration> r2 = {TableRegistration::make("T2_online_E", {4U, 1024U})};
        const std::vector<TableRegistration> r3 = {TableRegistration::make("T3_online_B", {2U, 8192U})};

        const auto lay0 = JointMatrixLayout::build(
            0U, false, r0, 4096ULL, 128ULL, reg, false, 0ULL, /*has_static_ood_anchor=*/is_johnson,
            /*use_online_rate=*/false);
        const auto lay1 = JointMatrixLayout::build(
            1U, false, r1, 4096ULL, 64ULL, reg, true, 128ULL, false, /*use_online_rate=*/true);
        const auto lay2 = JointMatrixLayout::build(
            2U, true, r2, 1024ULL, 48ULL, reg, false, 0ULL, false, /*use_online_rate=*/true);
        const auto lay3 = JointMatrixLayout::build(
            3U, false, r3, 8192ULL, 33ULL, reg, false, 0ULL, false, /*use_online_rate=*/true);

        // Verify ZERO 2x doubling and exact layered RS rates on all 4 trees!
        ARCHZKP_CHECK(!lay0.is_online_rate && lay0.rate_inv == 8U && lay0.k_msg == 4096ULL &&
                      lay0.k_poly == 4224ULL && lay0.n_code == 32768ULL);
        ARCHZKP_CHECK(lay1.is_online_rate && lay1.rate_inv == 4U && lay1.k_msg == 4096ULL &&
                      lay1.k_poly == 4160ULL && lay1.n_code == 16384ULL);
        ARCHZKP_CHECK(lay2.is_online_rate && lay2.rate_inv == 4U && lay2.k_msg == 1024ULL &&
                      lay2.k_poly == 1072ULL && lay2.n_code == 4096ULL);
        ARCHZKP_CHECK(lay3.is_online_rate && lay3.rate_inv == 4U && lay3.k_msg == 8192ULL &&
                      lay3.k_poly == 8225ULL && lay3.n_code == 32768ULL);

        const auto d0 = make_random_fp(820, 4ULL * 4096ULL);
        const auto d1a = make_random_fp(821, 2ULL * 4096ULL);
        const auto d1b = make_random_fp(822, 512ULL);
        std::vector<ExtField> d2(4ULL * 1024ULL);
        for (size_t i = 0; i < d2.size(); ++i) {
            d2[i] = ExtField(Fp((i * 1099511628211ULL + 11ULL) % GOLDILOCKS_P),
                             Fp((i * 2654435761ULL + 17ULL) % GOLDILOCKS_P),
                             Fp((i * 97531ULL + 23ULL) % GOLDILOCKS_P));
        }
        const auto d3 = make_random_fp(823, 2ULL * 8192ULL);

        const std::array<std::span<const Fp>, 1> sp0 = {d0};
        const std::array<std::span<const Fp>, 2> sp1 = {d1a, d1b};
        const std::array<std::span<const ExtField>, 1> sp2 = {d2};
        const std::array<std::span<const Fp>, 1> sp3 = {d3};

        const bool use_cuda = is_cuda_available();
        const auto t0 = JointMasterTree::commit_fp(lay0, make_seed(91), sp0, use_cuda);
        const auto t1 = JointMasterTree::commit_fp(lay1, make_seed(92), sp1, use_cuda);
        const auto t2 = JointMasterTree::commit_ext(lay2, make_seed(93), sp2, use_cuda);
        const auto t3 = JointMasterTree::commit_fp(lay3, make_seed(94), sp3, use_cuda);

        auto prove_4tree = [&](const JointMasterTree& m0, const JointMasterTree& m1,
                               const JointMasterTree& m2, const JointMasterTree& m3) {
            Transcript tr(std::string("V3_MIXED_4TREE_") + regime_to_string(rk));
            ProverPcsSession pcs(reg, make_seed(95), use_cuda);
            const uint32_t id0 = pcs.register_tree(&m0, &tr);
            const uint32_t id1 = pcs.register_tree(&m1, &tr);
            const uint32_t id2 = pcs.register_tree(&m2, &tr);
            const uint32_t id3 = pcs.register_tree(&m3, &tr);

            const auto p0 = tr.squeeze_ext_vec("p0", lay0.tables[0].log2_elems);
            const auto p1a = tr.squeeze_ext_vec("p1a", lay1.tables[0].log2_elems);
            const auto p1b = tr.squeeze_ext_vec("p1b", lay1.tables[1].log2_elems);
            const auto p2 = tr.squeeze_ext_vec("p2", lay2.tables[0].log2_elems);
            const auto p3 = tr.squeeze_ext_vec("p3", lay3.tables[0].log2_elems);

            const ExtField v0 = m0.eval_table_mle(0U, p0);
            const ExtField v1a = m1.eval_table_mle(0U, p1a);
            const ExtField v1b = m1.eval_table_mle(1U, p1b);
            const ExtField v2 = m2.eval_table_mle(0U, p2);
            const ExtField v3 = m3.eval_table_mle(0U, p3);

            const ExtField combo = v0 + v1a * Fp(3ULL) - v1b * Fp(5ULL) + v2 * Fp(7ULL) + v3 * Fp(11ULL);
            const auto hr = pcs.mask_scalar(combo, ExtField::one());
            tr.absorb_ext("combo_shown", hr.shown);

            LinearForm cl;
            cl.add_table_eval(id0, 0U, p0, ExtField::one());
            cl.add_table_eval(id1, 0U, p1a, ExtField(Fp(3ULL)));
            cl.add_table_eval(id1, 1U, p1b, -ExtField(Fp(5ULL)));
            cl.add_table_eval(id2, 0U, p2, ExtField(Fp(7ULL)));
            cl.add_table_eval(id3, 0U, p3, ExtField(Fp(11ULL)));
            cl.add_hidden(hr, -ExtField::one());
            pcs.add_claim(std::move(cl));

            const auto prf = pcs.finalize_and_prove(tr);
            return std::make_tuple(prf, hr.shown, tr.state());
        };

        const auto [prf, shown, p_state] = prove_4tree(t0, t1, t2, t3);

        const std::array<JointMatrixLayout, 4> lays = {lay0, lay1, lay2, lay3};
        BinaryWriter bw;
        prf.serialize(bw);
        ARCHZKP_CHECK(bw.size() == BatSigmaPcsProof::exact_wire_bytes(lays, reg));
        BinaryReader br(bw.data());
        const auto parsed = BatSigmaPcsProof::deserialize(br, lays, reg);
        ARCHZKP_CHECK(br.eof());

        // Check per-tree query counts and exact folded base_poly lengths (k_base + b_base)
        ARCHZKP_CHECK(parsed.tree_proofs[0].master_merkle.col_salts.size() == reg.q_pcs);
        ARCHZKP_CHECK(parsed.tree_proofs[1].master_merkle.col_salts.size() == reg.online_q_pcs);
        ARCHZKP_CHECK(parsed.tree_proofs[2].master_merkle.col_salts.size() == reg.online_q_pcs);
        ARCHZKP_CHECK(parsed.tree_proofs[3].master_merkle.col_salts.size() == reg.online_q_pcs);
        ARCHZKP_CHECK(parsed.tree_proofs[0].base_poly.size() == 256ULL + 8ULL);
        ARCHZKP_CHECK(parsed.tree_proofs[1].base_poly.size() == 256ULL + 4ULL);
        ARCHZKP_CHECK(parsed.tree_proofs[2].base_poly.size() == 64ULL + 3ULL);
        ARCHZKP_CHECK(parsed.tree_proofs[3].rounds.size() == 2U);
        ARCHZKP_CHECK(parsed.tree_proofs[3].base_poly.size() == 32ULL + 1ULL);

        auto verify_4tree = [&](const BatSigmaPcsProof& cand, ExtField cand_shown) {
            Transcript tr_v(std::string("V3_MIXED_4TREE_") + regime_to_string(rk));
            VerifierPcsSession pcs_v(reg);
            const uint32_t id0 = pcs_v.register_tree(t0.commitment(), &tr_v);
            const uint32_t id1 = pcs_v.register_tree(t1.commitment(), &tr_v);
            const uint32_t id2 = pcs_v.register_tree(t2.commitment(), &tr_v);
            const uint32_t id3 = pcs_v.register_tree(t3.commitment(), &tr_v);

            const auto p0 = tr_v.squeeze_ext_vec("p0", lay0.tables[0].log2_elems);
            const auto p1a = tr_v.squeeze_ext_vec("p1a", lay1.tables[0].log2_elems);
            const auto p1b = tr_v.squeeze_ext_vec("p1b", lay1.tables[1].log2_elems);
            const auto p2 = tr_v.squeeze_ext_vec("p2", lay2.tables[0].log2_elems);
            const auto p3 = tr_v.squeeze_ext_vec("p3", lay3.tables[0].log2_elems);

            const uint32_t slot = pcs_v.alloc_mask_slots(1U);
            tr_v.absorb_ext("combo_shown", cand_shown);

            LinearForm cl;
            cl.add_table_eval(id0, 0U, p0, ExtField::one());
            cl.add_table_eval(id1, 0U, p1a, ExtField(Fp(3ULL)));
            cl.add_table_eval(id1, 1U, p1b, -ExtField(Fp(5ULL)));
            cl.add_table_eval(id2, 0U, p2, ExtField(Fp(7ULL)));
            cl.add_table_eval(id3, 0U, p3, ExtField(Fp(11ULL)));
            cl.add_hidden(HiddenScalarRef{slot, cand_shown, ExtField::one()}, -ExtField::one());
            pcs_v.add_claim(std::move(cl));
            pcs_v.finalize_and_verify(cand, tr_v);
            return tr_v.state();
        };

        ARCHZKP_CHECK(verify_4tree(parsed, shown) == p_state);

        // 4. Explicit V3 Adversarial Tamper Suite on JOHNSON_OOD mixed 4-tree proof
        if (is_johnson) {
            // (a) Tamper a data coefficient (Tree 1 online) and try to verify against honest commitment
            {
                auto d1a_bad = d1a;
                d1a_bad[17] += Fp::one();
                const std::array<std::span<const Fp>, 2> sp1_bad = {d1a_bad, d1b};
                const auto t1_bad_data = JointMasterTree::commit_fp(lay1, make_seed(92), sp1_bad, use_cuda);
                const auto [prf_bad, shown_bad, st_bad] = prove_4tree(t0, t1_bad_data, t2, t3);
                (void)st_bad;
                ARCHZKP_CHECK(expect_throws([&]() { (void)verify_4tree(prf_bad, shown_bad); }));
            }
            // (b) Tamper tail blinder coefficients ONLY (identical data, different PRF seed on Tree 1 online)
            {
                const auto t1_bad_tail = JointMasterTree::commit_fp(lay1, make_seed(192), sp1, use_cuda);
                ARCHZKP_CHECK(t1_bad_tail.root() != t1.root());
                const auto [prf_bad, shown_bad, st_bad] = prove_4tree(t0, t1_bad_tail, t2, t3);
                (void)st_bad;
                ARCHZKP_CHECK(expect_throws([&]() { (void)verify_4tree(prf_bad, shown_bad); }));
            }
            // (c) Tamper final (l_base - 1)-th tail entry of base_poly on BOTH static Tree 0 & online Tree 3
            for (size_t ti : {size_t{0}, size_t{3}}) {
                auto bad = parsed;
                bad.tree_proofs[ti].base_poly.back() += ExtField::one();
                ARCHZKP_CHECK(expect_throws([&]() { (void)verify_4tree(bad, shown); }));
            }
            // (d) Tamper OOD evaluations (online ood_evals on Tree 0 & Tree 1, and b0_static_ood on Tree 0)
            {
                auto bad = parsed;
                bad.tree_proofs[0].ood_evals[0] += ExtField::one();
                ARCHZKP_CHECK(expect_throws([&]() { (void)verify_4tree(bad, shown); }));
            }
            {
                auto bad = parsed;
                bad.tree_proofs[1].ood_evals[0] += ExtField::one();
                ARCHZKP_CHECK(expect_throws([&]() { (void)verify_4tree(bad, shown); }));
            }
            {
                auto bad = parsed;
                bad.tree_proofs[0].b0_static_ood[0] += ExtField::one();
                ARCHZKP_CHECK(expect_throws([&]() { (void)verify_4tree(bad, shown); }));
            }
            // (e) Tamper Merkle sibling hashes (static master, online master, fold round, and B_0)
            {
                auto bad = parsed;
                bad.tree_proofs[0].master_merkle.sibling_hashes[0][0] ^= 0x01U;
                ARCHZKP_CHECK(expect_throws([&]() { (void)verify_4tree(bad, shown); }));
            }
            {
                auto bad = parsed;
                bad.tree_proofs[1].master_merkle.sibling_hashes[0][0] ^= 0x01U;
                ARCHZKP_CHECK(expect_throws([&]() { (void)verify_4tree(bad, shown); }));
            }
            {
                auto bad = parsed;
                bad.tree_proofs[3].rounds[0].merkle.sibling_hashes[0][0] ^= 0x01U;
                ARCHZKP_CHECK(expect_throws([&]() { (void)verify_4tree(bad, shown); }));
            }
            {
                auto bad = parsed;
                bad.tree_proofs[1].b0_merkle.sibling_hashes[0][0] ^= 0x01U;
                ARCHZKP_CHECK(expect_throws([&]() { (void)verify_4tree(bad, shown); }));
            }
        }
    }

    // 5. Production JOHNSON_OOD l_base == 4097 exact boundary test:
    //    k_data = 1048576 (2^20), b_tail = online per_opening_blinding_slots (~118..136, online rate 1/4) ->
    //    2-round fold 1048576 -> 65536 -> 4096 with b_tail -> <=9 -> 1, exact l_base == 4097!
    //    Verifies exact 4096-th (4097th element) tail entry base_poly[4096] is bound and tampering it throws!
    {
        const uint32_t prod_pow = is_cuda_available() ? 28U : 12U;
        const auto prod_reg = RegimeParams::make_production(SecurityRegime::JOHNSON_OOD, prod_pow);
        const uint64_t b_onl = static_cast<uint64_t>(prod_reg.per_opening_blinding_slots_for(true));
        ARCHZKP_CHECK(b_onl >= 100ULL && b_onl <= 256ULL);
        const std::vector<TableRegistration> r_big = {TableRegistration::make("prod_onl_1m", {2U, 1048576U})};
        const auto lay_big = JointMatrixLayout::build(
            1U, false, r_big, 1048576ULL, b_onl, prod_reg, false, 0ULL, false, /*use_online_rate=*/true);
        ARCHZKP_CHECK(lay_big.k_msg == 1048576ULL && lay_big.k_poly == 1048576ULL + b_onl &&
                      lay_big.n_code == 4194304ULL);
        const auto sched = compute_code_switch_schedule(lay_big, prod_reg);
        ARCHZKP_CHECK(sched.size() == 2U && sched.back().k_next == 4096ULL && sched.back().b_next == 1ULL &&
                      sched.back().l_next() == 4097ULL);

        const auto d_big = make_random_fp(830, 2ULL * 1048576ULL);
        const std::array<std::span<const Fp>, 1> sp_big = {d_big};
        const auto t_big = JointMasterTree::commit_fp(lay_big, make_seed(96), sp_big, is_cuda_available());

        Transcript tr_p("V3_PROD_4097");
        ProverPcsSession pcs_p(prod_reg, make_seed(97), is_cuda_available());
        const uint32_t tid = pcs_p.register_tree(&t_big, &tr_p);
        const auto pt = tr_p.squeeze_ext_vec("pt", lay_big.tables[0].log2_elems);
        const ExtField val = t_big.eval_table_mle(0U, pt);
        pcs_p.add_open_public_claim(tid, 0U, pt, val);
        const auto prf = pcs_p.finalize_and_prove(tr_p);

        ARCHZKP_CHECK(prf.tree_proofs[0].base_poly.size() == 4097ULL);
        ARCHZKP_CHECK(prf.tree_proofs[0].master_merkle.col_salts.size() == prod_reg.online_q_pcs);

        auto verify_big = [&](const BatSigmaPcsProof& cand) {
            Transcript tr_v("V3_PROD_4097");
            VerifierPcsSession pcs_v(prod_reg);
            const uint32_t vtid = pcs_v.register_tree(t_big.commitment(), &tr_v);
            const auto vpt = tr_v.squeeze_ext_vec("pt", lay_big.tables[0].log2_elems);
            pcs_v.add_open_public_claim(vtid, 0U, vpt, val);
            pcs_v.finalize_and_verify(cand, tr_v);
            return tr_v.state();
        };
        ARCHZKP_CHECK(verify_big(prf) == tr_p.state());

        // Tamper exact 4096-th (4097th element) tail entry of base_poly -> MUST throw!
        auto bad_4096 = prf;
        bad_4096.tree_proofs[0].base_poly[4096] += ExtField::one();
        ARCHZKP_CHECK(expect_throws([&]() { (void)verify_big(bad_4096); }));
    }

    std::cout << "  [OK] Protocol V3 coset-folded tail blinding, layered 1/8+1/4 rates, b_tail>k_data fallback, "
                 "l_base=4097 boundary, & tamper suite passed!\n"
              << std::flush;
}

}  // namespace

int main(int argc, char** argv) {
#if defined(ARCHZKP_CUDA_ENABLED)
    const bool capped = argc == 2 && std::string_view(argv[1]) == "--wave4-vram-cap";
    if (capped) {
        set_test_env("ARCHZKP_VRAM_CAP_MIB", "1536");
        ARCHZKP_CHECK(is_cuda_available());
        test_compact_fp_ranges_and_residency();
        test_b0_opening_parity(true);
        return 0;
    }
#else
    (void)argc;
    (void)argv;
#endif
    std::cout << "[RUN] test_m2_pcs_codeswitch (CUDA available=" << (is_cuda_available() ? "yes" : "no") << ")\n";

    test_compact_fp_ranges_and_residency();
#if defined(ARCHZKP_CUDA_ENABLED)
    if (is_cuda_available()) test_b0_opening_parity(false);
#endif
    test_joint_packing_and_tensor_weights();
    test_johnson_ood_zero_round_base_case();
    test_static_ood_anchor_and_split_brain_equivocation();

    // Fast test preset: 1-round on johnson + 2 rounds on ca, d3, johnson + full tamper suite
    test_recursive_codeswitch_and_tamper(SecurityRegime::JOHNSON_OOD, 8, 256, 1, false);
    test_recursive_codeswitch_and_tamper(SecurityRegime::CA_D2, 8, 8192, 2, false);
    test_recursive_codeswitch_and_tamper(SecurityRegime::STRICT_D3, 8, 8192, 2, false);
    test_recursive_codeswitch_and_tamper(SecurityRegime::JOHNSON_OOD, 8, 8192, 2, false);

    // 3-round recursive 16x Fold + Code-Switch test (K_msg = 131072 -> 8192 -> 512 -> 32)
    test_recursive_codeswitch_and_tamper(SecurityRegime::CA_D2, 10, 131072, 3, false);
    test_recursive_codeswitch_and_tamper(SecurityRegime::JOHNSON_OOD, 10, 131072, 3, false);

    // Production 128-bit regime presets (static 1/8 + online 1/4 layered rates)
    const uint32_t prod_pow = is_cuda_available() ? 28U : 16U;
    test_recursive_codeswitch_and_tamper(SecurityRegime::CA_D2, prod_pow, 32768, 1, true);
    test_recursive_codeswitch_and_tamper(SecurityRegime::STRICT_D3, prod_pow, 32768, 1, true);
    test_recursive_codeswitch_and_tamper(SecurityRegime::JOHNSON_OOD, prod_pow, 32768, 1, true);

    test_protocol_v3_coset_folding_and_layered_rates();
    test_multi_tree_and_cpu_cuda_parity();
    test_wave2_gpu_engines_parity();
    test_wave4_hbm_pcs_parity();
    test_vandermonde_blinding_rank_audit();
    test_model_vault_atomic_quota_and_sealing();
    test_audit_regressions_m2();
    test_streaming_1b_scale_on_h100();

    std::cout << "[PASS] test_m2_pcs_codeswitch\n";
    return 0;
}
